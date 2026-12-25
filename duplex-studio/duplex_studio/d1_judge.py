"""Local zero-token multimodal auto-scoring for Duplex Studio using `LiquidAI/d1-Omni-2B`.

Unlike generative LLM-as-a-Judge pipelines (external API dependency, autoregressive latency,
JSON parse failures), `LiquidAI/d1-Omni-2B` runs locally in a single forward pass with
zero generated tokens (`output_tokens = 0`), reading both 16 kHz clip audio and the
structured `lfm3-duplex-annotation-v1` state to output calibrated probabilities over a
fixed full-duplex rubric (`overall_quality`, `acoustic_clarity`, `transcript_alignment`,
`duplex_naturalness`, `predicted_family`, `training_ready`, `needs_human_fix`).

Scores are strictly advisory triage signals: they never override deterministic acoustic
QC blockers and never auto-accept or auto-reject clips without human review.
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid

from .audio import (
    ASSISTANT_SAMPLE_RATE,
    USER_SAMPLE_RATE,
    extract_clip_tracks,
    resample_mono,
    write_wav_pcm16,
)
from .compiler import evaluate_clip_qc, infer_primary_family
from .schema import (
    FAMILIES,
    PACKAGE_ROOT,
    REPO_ROOT,
    DuplexClip,
    StudioProject,
    utc_now_iso,
)

D1_RUBRIC_VERSION = "d1-duplex-rubric-v1"
D1_DEFAULT_MODEL_NAME = "d1-Omni-2B"
D1_MAX_AUDIO_SECONDS = 30.0

DEFAULT_VENV_PYTHON = REPO_ROOT / "artifacts" / "looplfm3" / ".venv" / "bin" / "python"

# Seven orthogonal System One questions read together in a single forward pass (set_size=16).
# Uses `score_readout="mean"` for smooth tie-free ranking in review queues.
RUBRIC_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "overall_quality": {
        "type": "score",
        "instructions": (
            "Rate the overall training quality of this annotated Chinese full-duplex speech clip "
            "(considering both the audio recording and the structured turn/transcript/event annotations)."
        ),
        "criteria": [
            "Unusable: severe audio corruption, silence/speech mismatch, missing/wrong transcripts, or broken labels",
            "Poor: major transcript errors, heavy crosstalk/clipping, or clearly wrong duplex interaction labeling",
            "Fair: partially usable after human editing; noticeable timing awkwardness, cut-off speech, or minor label errors",
            "Good: clear Chinese speech, accurate transcripts and boundaries, natural full-duplex timing ready for training",
            "Excellent: crisp natural full-duplex Chinese conversation with exact transcripts, punctuation, and event timing",
        ],
    },
    "acoustic_clarity": {
        "type": "score",
        "instructions": (
            "Rate the acoustic quality and intelligibility of the speech in the audio clip for speech model training."
        ),
        "criteria": [
            "Unintelligible, severely distorted, clipped, or corrupted audio",
            "Noisy, muffled, or degraded audio with distracting artifacts or crosstalk",
            "Acceptable clarity with mild room ambience or minor imperfections",
            "Clear, clean, natural-sounding speech suitable for training",
        ],
    },
    "transcript_alignment": {
        "type": "score",
        "instructions": (
            "How accurately and completely do the annotated Chinese user and assistant transcripts in the state "
            "match what is actually spoken in the audio clip?"
        ),
        "criteria": [
            "Severe mismatch: transcripts are missing, wrong language, or contradict the audio",
            "Major omissions, hallucinations, or obvious speaker-track attribution errors",
            "Mostly accurate with minor word errors, missing punctuation, or boundary slack",
            "Highly accurate and complete Chinese transcripts matching the audio and speakers",
        ],
    },
    "duplex_naturalness": {
        "type": "score",
        "instructions": (
            "How natural and coherent is the full-duplex conversational interaction (turn-taking pace, "
            "barge-in yielding, brief backchannels, side-talk ignoring, or idle waiting)?"
        ),
        "criteria": [
            "Broken or nonsensical turn structure, awkward collisions, or contradictory interaction",
            "Stiff, delayed, or awkwardly sliced turns that feel unnatural",
            "Reasonably natural conversational pacing with minor rough edges",
            "Fluid, realistic Chinese full-duplex interaction matching its intended behavior",
        ],
    },
    "predicted_family": {
        "type": "choice",
        "instructions": (
            "Which single full-duplex interaction family best describes this clip based on both audio and annotations?"
        ),
        "criteria": {
            "idle_wait": "Quiet room tone only with no user or assistant speech; assistant stays completely silent",
            "open_qa": "Standard user question or statement followed by a helpful assistant spoken answer without mid-sentence interruption",
            "barge_in": "User interrupts while the assistant is speaking and the assistant stops/yields to the user",
            "backchannel": "Assistant gives a very brief listening acknowledgement (e.g. 嗯/对/明白) while the user continues speaking",
            "side_talk": "Background or bystander speech not directed at the assistant; assistant stays silent or responds proactively after",
            "async_delegation": "Assistant triggers a background tool or async task while speaking and later receives partial/final external payloads",
            "compaction_resume": "Conversation resumes from a prior compacted memory summary prefix and recalls earlier context",
        },
    },
    "training_ready": {
        "type": "noul",
        "instructions": (
            "Is this annotated Chinese full-duplex clip clean, coherent, and accurately labeled enough to include "
            "directly in model training without major fixes?"
        ),
    },
    "needs_human_fix": {
        "type": "noul",
        "instructions": (
            "Does this clip show a noticeable defect (wrong family tag, wrong/incomplete transcript, bad cut, "
            "crosstalk, or unnatural turn boundary) that requires human editing or rejection?"
        ),
    },
}

DIMENSION_META: Dict[str, Tuple[str, int, float]] = {
    # key -> (zh_label, max_level, composite_weight)
    "overall_quality": ("综合质量", 4, 0.40),
    "acoustic_clarity": ("声学清晰度", 3, 0.20),
    "transcript_alignment": ("转写与音画一致", 3, 0.20),
    "duplex_naturalness": ("全双工自然度", 3, 0.20),
}

_CAPS_CACHE: Optional[Tuple[float, Dict[str, Any]]] = None
_PYTHON_OK_CACHE: Dict[str, bool] = {}


def _is_valid_d1_model_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "config.json").is_file()
        and (
            (path / "model.safetensors").is_file()
            or (path / "model.safetensors.index.json").is_file()
        )
    )


def resolve_d1_model_dir() -> Optional[Path]:
    """Locate local `LiquidAI/d1-Omni-2B` weights without hitting the network."""
    env_dir = os.environ.get("D1_OMNI_MODEL_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend(
        [
            Path.home() / "models" / "LiquidAI" / "d1-Omni-2B",
            REPO_ROOT / "models" / "d1-Omni-2B",
            REPO_ROOT / "models" / "LiquidAI" / "d1-Omni-2B",
        ]
    )
    for cand in candidates:
        if _is_valid_d1_model_dir(cand):
            return cand.resolve()

    hf_snapshots = Path.home() / ".cache" / "huggingface" / "hub" / "models--LiquidAI--d1-Omni-2B" / "snapshots"
    if hf_snapshots.is_dir():
        snaps = sorted((p for p in hf_snapshots.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
        for snap in snaps:
            if _is_valid_d1_model_dir(snap):
                return snap.resolve()
    return None


def _python_supports_d1(py_path: Path) -> bool:
    key = str(py_path)
    if key in _PYTHON_OK_CACHE:
        return _PYTHON_OK_CACHE[key]
    if not py_path.is_file():
        _PYTHON_OK_CACHE[key] = False
        return False
    probe = (
        "import importlib.util, transformers\n"
        "ok = importlib.util.find_spec('torch') is not None\n"
        "parts = [int(x) for x in transformers.__version__.split('.')[:2] if x.isdigit()]\n"
        "ok = ok and (len(parts) >= 2 and (parts[0] > 5 or (parts[0] == 5 and parts[1] >= 19)))\n"
        "print('OK' if ok else 'NO')\n"
    )
    try:
        proc = subprocess.run(
            [str(py_path), "-c", probe],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
        ok = proc.returncode == 0 and proc.stdout.strip().endswith("OK")
    except Exception:
        ok = False
    _PYTHON_OK_CACHE[key] = ok
    return ok


def resolve_d1_python() -> Optional[Path]:
    """Find a Python interpreter with `torch` + `transformers>=5.19` for `d1-Omni-2B`."""
    env_py = os.environ.get("D1_OMNI_PYTHON", "").strip()
    candidates: List[Path] = []
    if env_py:
        candidates.append(Path(env_py).expanduser())
    candidates.append(DEFAULT_VENV_PYTHON)
    candidates.append(Path(sys.executable))
    seen: set[str] = set()
    for cand in candidates:
        s = str(cand)
        if s in seen:
            continue
        seen.add(s)
        if _python_supports_d1(cand):
            return cand
    return None


def d1_omni_capabilities(*, force_refresh: bool = False) -> Dict[str, Any]:
    """Probe local `d1-Omni-2B` weights, Python runtime, and warm worker state."""
    global _CAPS_CACHE
    now = time.monotonic()
    if not force_refresh and _CAPS_CACHE is not None:
        ts, cached = _CAPS_CACHE
        if now - ts < 10.0:
            out = dict(cached)
            out["worker_running"] = _WORKER_SINGLETON.is_running()
            out["worker_device"] = _WORKER_SINGLETON.device
            out["worker_dtype"] = _WORKER_SINGLETON.dtype
            return out

    model_dir = resolve_d1_model_dir()
    py_path = resolve_d1_python()
    available = model_dir is not None and py_path is not None
    reason = ""
    if model_dir is None:
        reason = "未检测到本地权重（默认路径 ~/models/LiquidAI/d1-Omni-2B 或 D1_OMNI_MODEL_DIR）"
    elif py_path is None:
        reason = "未检测到含 torch 与 transformers>=5.19 的 Python 环境（默认 artifacts/looplfm3/.venv）"

    info: Dict[str, Any] = {
        "available": available,
        "model_name": model_dir.name if model_dir else D1_DEFAULT_MODEL_NAME,
        "model_path": str(model_dir) if model_dir else None,
        "python_path": str(py_path) if py_path else None,
        "rubric_version": D1_RUBRIC_VERSION,
        "worker_running": _WORKER_SINGLETON.is_running(),
        "worker_device": _WORKER_SINGLETON.device,
        "worker_dtype": _WORKER_SINGLETON.dtype,
        "reason": reason,
    }
    _CAPS_CACHE = (now, dict(info))
    return info


def is_d1_score_stale(project: StudioProject, clip: DuplexClip) -> bool:
    """Return True if the clip has a saved `d1_score` whose content hash no longer matches."""
    sc = clip.d1_score
    if not isinstance(sc, dict):
        return False
    recorded_sha = str(sc.get("content_sha") or "")
    if not recorded_sha:
        return True
    return recorded_sha != project._clip_content_hash(clip)


def build_d1_clip_state(
    project: StudioProject,
    clip: DuplexClip,
    *,
    qc: Optional[Dict[str, Any]] = None,
    audio_window_ms: Optional[Tuple[int, int, bool]] = None,
) -> Dict[str, Any]:
    """Build concise structured JSON state describing a `DuplexClip` for `d1-Omni-2B`."""
    rec = project.get_recording(clip.recording_id)
    qc_report = qc if qc is not None else evaluate_clip_qc(project, clip)
    declared_family = infer_primary_family(clip)

    spans_sorted = sorted(clip.track_spans, key=lambda s: (s.start_ms, s.end_ms, s.track))
    turns = [
        {
            "track": sp.track,
            "kind": sp.kind,
            "start_s": round(sp.start_ms / 1000.0, 2),
            "end_s": round(sp.end_ms / 1000.0, 2),
            "text": sp.text.strip(),
            "has_override": sp.audio_override is not None,
        }
        for sp in spans_sorted
    ]
    events_sorted = sorted(clip.events, key=lambda e: (e.time_ms, e.kind))
    events_list = [
        {
            "kind": ev.kind,
            "time_s": round(ev.time_ms / 1000.0, 2),
            "end_s": round(ev.end_ms / 1000.0, 2) if ev.end_ms is not None else None,
            "payload": ev.payload,
        }
        for ev in events_sorted
    ]
    compacted = [
        {
            "turns_summary": c.turns_summary.strip(),
            "tool_summary": c.tool_summary.strip(),
            "pending_tasks": c.pending_tasks,
            "required_recall_keywords": c.required_recall_keywords,
        }
        for c in clip.compacted_segments
    ]

    metrics = qc_report.get("metrics") or {}
    state: Dict[str, Any] = {
        "task": "Evaluate a Chinese full-duplex voice-assistant training clip (audio + annotation JSON).",
        "clip_id": clip.id,
        "title": clip.title,
        "declared_family": declared_family,
        "duration_s": round(clip.effective_duration_ms / 1000.0, 2),
        "channel_layout": rec.channel_layout,
        "acoustic_scene": rec.acoustic_scene,
        "leading_silence_s": round(float(metrics.get("leading_silence_ms", 0)) / 1000.0, 2),
        "mean_response_gap_ms": metrics.get("mean_response_gap_ms"),
        "qc_blocker_codes": [str(b.get("code", "")) for b in qc_report.get("blockers", [])],
        "qc_warning_codes": [str(w.get("code", "")) for w in qc_report.get("warnings", [])],
        "turns": turns,
        "events": events_list,
    }
    if compacted:
        state["compacted_memory"] = compacted
    if clip.mind_spans:
        state["mind_spans"] = [
            {
                "kind": m.kind,
                "start_s": round(m.start_ms / 1000.0, 2),
                "end_s": round(m.end_ms / 1000.0, 2),
                "content": m.content.strip(),
            }
            for m in sorted(clip.mind_spans, key=lambda x: (x.start_ms, x.end_ms))
        ]
    if audio_window_ms is not None:
        w0, w1, trunc = audio_window_ms
        state["attached_audio"] = {
            "format": "16kHz mono downmix of user + assistant tracks",
            "window_start_s": round(w0 / 1000.0, 2),
            "window_end_s": round(w1 / 1000.0, 2),
            "truncated": bool(trunc),
        }
    return state


def prepare_d1_audio_wav(
    project: StudioProject,
    clip: DuplexClip,
    out_wav: Path,
    *,
    max_seconds: float = D1_MAX_AUDIO_SECONDS,
) -> Tuple[int, int, bool]:
    """Render a 16 kHz 16-bit PCM mono mix WAV capped to `max_seconds` for `d1-Omni-2B`."""
    rec = project.get_recording(clip.recording_id)
    user_16k, asst_24k = extract_clip_tracks(project, clip)
    if rec.channel_layout == "mono" and not any(s.audio_override for s in clip.track_spans if s.track == "assistant"):
        mono = list(user_16k)
    else:
        asst_16k = resample_mono(asst_24k, ASSISTANT_SAMPLE_RATE, USER_SAMPLE_RATE)
        n = max(len(user_16k), len(asst_16k))
        mono = [0.0] * n
        for i in range(n):
            u = user_16k[i] if i < len(user_16k) else 0.0
            a = asst_16k[i] if i < len(asst_16k) else 0.0
            val = 0.55 * u + 0.55 * a
            if val > 0.98:
                val = 0.98
            elif val < -0.98:
                val = -0.98
            mono[i] = val

    max_samples = max(USER_SAMPLE_RATE, int(round(max_seconds * USER_SAMPLE_RATE)))
    total_samples = len(mono)
    truncated = total_samples > max_samples
    start_sample = 0
    end_sample = total_samples
    if truncated:
        # Center around the first active span or event when the clip exceeds 30s
        anchor_ms = 0
        if clip.track_spans:
            first_start = min(s.start_ms for s in clip.track_spans)
            anchor_ms = max(0, first_start - 1500)
        elif clip.events:
            anchor_ms = max(0, min(e.time_ms for e in clip.events) - 1500)
        start_sample = min(max(0, int(round(anchor_ms * USER_SAMPLE_RATE / 1000.0))), total_samples - max_samples)
        end_sample = start_sample + max_samples
        mono = mono[start_sample:end_sample]

    if not mono:
        mono = [0.0] * int(0.16 * USER_SAMPLE_RATE)
    write_wav_pcm16(out_wav, [mono], USER_SAMPLE_RATE)
    w0_ms = int(round(start_sample * 1000.0 / USER_SAMPLE_RATE))
    w1_ms = int(round(end_sample * 1000.0 / USER_SAMPLE_RATE))
    return w0_ms, w1_ms, truncated


def interpret_d1_answers(
    raw_answers: Dict[str, Any],
    *,
    declared_family: str,
    content_sha: str,
    model_name: str = D1_DEFAULT_MODEL_NAME,
    device: str = "unknown",
    dtype: str = "unknown",
    latency_ms: float = 0.0,
    input_tokens: int = 0,
    audio_mode: str = "mix_16k",
    audio_window_ms: Optional[Tuple[int, int, bool]] = None,
) -> Dict[str, Any]:
    """Convert raw `d1-Omni-2B` System One answers into Duplex Studio's canonical `d1_score` object."""
    dimensions: Dict[str, Dict[str, Any]] = {}
    weighted_sum = 0.0
    total_weight = 0.0

    for key, (zh_label, max_level, weight) in DIMENSION_META.items():
        ans = raw_answers.get(key) or {}
        raw_val = float(ans.get("score", 0.0))
        clamped = max(0.0, min(float(max_level), raw_val))
        score_100 = round((clamped / float(max_level)) * 100.0, 1)
        probs = {str(k): round(float(v), 4) for k, v in (ans.get("probabilities") or {}).items()}
        conf = round(float(ans.get("confidence", max(probs.values()) if probs else 0.0)), 4)
        dimensions[key] = {
            "label": zh_label,
            "raw_score": round(clamped, 3),
            "max_level": max_level,
            "score_100": score_100,
            "confidence": conf,
            "probabilities": probs,
        }
        weighted_sum += weight * score_100
        total_weight += weight

    composite_score = round(weighted_sum / max(total_weight, 1e-6), 1)

    pf_ans = raw_answers.get("predicted_family") or {}
    pf_choice = str(pf_ans.get("choice") or declared_family)
    if pf_choice not in FAMILIES:
        pf_choice = declared_family
    pf_probs = {str(k): round(float(v), 4) for k, v in (pf_ans.get("probabilities") or {}).items()}
    pf_conf = round(float(pf_ans.get("confidence", pf_probs.get(pf_choice, 0.0))), 4)
    family_mismatch = bool(pf_choice != declared_family and pf_conf >= 0.60)

    ready_ans = raw_answers.get("training_ready") or {}
    fix_ans = raw_answers.get("needs_human_fix") or {}
    training_ready_prob = round(max(0.0, min(1.0, float(ready_ans.get("noul", 0.5)))), 4)
    needs_fix_prob = round(max(0.0, min(1.0, float(fix_ans.get("noul", 0.5)))), 4)

    flags: List[Dict[str, str]] = []
    if family_mismatch:
        flags.append(
            {
                "code": "family_mismatch",
                "severity": "warning",
                "message": f"d1-Omni 判定交互家族更接近 {pf_choice}（置信度 {pf_conf * 100:.0f}%），与当前 {declared_family} 不一致",
            }
        )
    if dimensions["transcript_alignment"]["score_100"] < 55.0:
        flags.append(
            {
                "code": "low_transcript_alignment",
                "severity": "warning",
                "message": f"音画转写一致性偏低（{dimensions['transcript_alignment']['score_100']:.0f}/100），建议复听核对错漏字或声道归属",
            }
        )
    if dimensions["acoustic_clarity"]["score_100"] < 55.0:
        flags.append(
            {
                "code": "low_acoustic_clarity",
                "severity": "warning",
                "message": f"声学清晰度偏低（{dimensions['acoustic_clarity']['score_100']:.0f}/100），建议检查底噪、削波或串音",
            }
        )
    if dimensions["duplex_naturalness"]["score_100"] < 55.0:
        flags.append(
            {
                "code": "low_duplex_naturalness",
                "severity": "warning",
                "message": f"全双工轮次自然度偏低（{dimensions['duplex_naturalness']['score_100']:.0f}/100），建议核对切段边界与让话时机",
            }
        )
    if needs_fix_prob >= 0.65:
        flags.append(
            {
                "code": "needs_human_fix",
                "severity": "warning",
                "message": f"d1-Omni 建议人工复核修正（待修概率 {needs_fix_prob * 100:.0f}%）",
            }
        )

    if composite_score < 55.0 or needs_fix_prob >= 0.70 or training_ready_prob < 0.35:
        tier = "low"
    elif composite_score >= 75.0 and training_ready_prob >= 0.60 and needs_fix_prob < 0.45 and not family_mismatch:
        tier = "high"
    else:
        tier = "medium"

    out: Dict[str, Any] = {
        "rubric_version": D1_RUBRIC_VERSION,
        "model": model_name,
        "device": device,
        "dtype": dtype,
        "audio_mode": audio_mode,
        "composite_score": composite_score,
        "tier": tier,
        "training_ready_prob": training_ready_prob,
        "needs_fix_prob": needs_fix_prob,
        "declared_family": declared_family,
        "predicted_family": {
            "choice": pf_choice,
            "confidence": pf_conf,
            "probabilities": pf_probs,
        },
        "family_mismatch": family_mismatch,
        "dimensions": dimensions,
        "flags": flags,
        "content_sha": content_sha,
        "latency_ms": round(float(latency_ms), 1),
        "input_tokens": int(input_tokens),
        "output_tokens": 0,
        "scored_at": utc_now_iso(),
    }
    if audio_window_ms is not None:
        out["audio_window_ms"] = [int(audio_window_ms[0]), int(audio_window_ms[1])]
        out["audio_truncated"] = bool(audio_window_ms[2])
    return out


class D1OmniWorkerClient:
    """Thread-safe persistent subprocess client keeping `d1-Omni-2B` warm across calls."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._model_path: Optional[str] = None
        self.model_name: str = D1_DEFAULT_MODEL_NAME
        self.device: Optional[str] = None
        self.dtype: Optional[str] = None

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        model_dir = resolve_d1_model_dir()
        if model_dir is None:
            raise RuntimeError(
                "未检测到本地 LiquidAI/d1-Omni-2B 权重（请下载到 ~/models/LiquidAI/d1-Omni-2B 或设置 D1_OMNI_MODEL_DIR）。"
            )
        py_path = resolve_d1_python()
        if py_path is None:
            raise RuntimeError(
                "未检测到包含 torch 与 transformers>=5.19 的 Python 环境（默认 artifacts/looplfm3/.venv）。"
            )

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PACKAGE_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(PACKAGE_ROOT)
        cmd = [str(py_path), "-u", "-m", "duplex_studio.d1_worker", "--model", str(model_dir)]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            stderr_tail = (self._proc.stderr.read() if self._proc.stderr else "")[-1200:]
            self.shutdown()
            raise RuntimeError(f"d1-Omni-2B worker 启动失败：{stderr_tail or 'unexpected EOF'}")
        msg = json.loads(ready_line)
        if msg.get("event") != "ready":
            err = msg.get("error") or str(msg)
            self.shutdown()
            raise RuntimeError(f"d1-Omni-2B 加载失败：{err}")
        self._model_path = str(model_dir)
        self.model_name = str(msg.get("model") or model_dir.name)
        self.device = str(msg.get("device") or "unknown")
        self.dtype = str(msg.get("dtype") or "unknown")

    def call_score(
        self,
        state: Dict[str, Any],
        questions: Dict[str, Any],
        *,
        audio_paths: Sequence[str] = (),
        score_readout: str = "mean",
    ) -> Dict[str, Any]:
        with self._lock:
            self._ensure_started()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            req_id = uuid.uuid4().hex[:10]
            payload = {
                "id": req_id,
                "op": "score",
                "state": state,
                "questions": questions,
                "audio_paths": list(audio_paths),
                "score_readout": score_readout,
            }
            try:
                self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
                reply_line = self._proc.stdout.readline()
            except Exception as exc:
                self.shutdown()
                raise RuntimeError(f"d1-Omni-2B worker 通信中断：{exc}") from exc
            if not reply_line:
                stderr_tail = ""
                if self._proc.stderr is not None and self._proc.poll() is not None:
                    stderr_tail = self._proc.stderr.read()[-1000:]
                self.shutdown()
                raise RuntimeError(f"d1-Omni-2B worker 意外退出：{stderr_tail or 'EOF'}")
            reply = json.loads(reply_line)
            if not reply.get("ok"):
                raise RuntimeError(f"d1-Omni-2B 推理报错：{reply.get('error', 'unknown error')}")
            return {
                "answers": reply.get("answers", {}),
                "usage": reply.get("usage", {}),
                "latency_ms": float(reply.get("latency_ms", 0.0)),
                "model": self.model_name,
                "device": str(reply.get("device") or self.device or "unknown"),
                "dtype": str(reply.get("dtype") or self.dtype or "unknown"),
            }

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self.device = None
            self.dtype = None
            if proc is None:
                return
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({"id": "bye", "op": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=3.0)
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()


_WORKER_SINGLETON = D1OmniWorkerClient()
atexit.register(_WORKER_SINGLETON.shutdown)


def shutdown_d1_worker() -> None:
    _WORKER_SINGLETON.shutdown()


# Optional callable override type: (state, questions, audio_paths) -> raw worker reply dict
D1EvaluatorFn = Callable[[Dict[str, Any], Dict[str, Any], Sequence[str]], Dict[str, Any]]


def score_clip_with_d1(
    project: StudioProject,
    clip: DuplexClip,
    *,
    force: bool = False,
    include_audio: bool = True,
    evaluator: Optional[D1EvaluatorFn] = None,
) -> Dict[str, Any]:
    """Score a single `DuplexClip` with local `LiquidAI/d1-Omni-2B` and persist `clip.d1_score`."""
    content_sha = project._clip_content_hash(clip)
    if (
        not force
        and isinstance(clip.d1_score, dict)
        and clip.d1_score.get("content_sha") == content_sha
        and clip.d1_score.get("rubric_version") == D1_RUBRIC_VERSION
    ):
        return {"clip": clip.to_dict(), "d1_score": clip.d1_score, "skipped": True}

    qc = evaluate_clip_qc(project, clip)
    declared_family = infer_primary_family(clip)

    with tempfile.TemporaryDirectory(prefix="d1_omni_clip_") as td:
        audio_paths: List[str] = []
        audio_window_ms: Optional[Tuple[int, int, bool]] = None
        audio_mode = "text_only"
        if include_audio:
            wav_p = Path(td) / f"{clip.id}_mix16k.wav"
            audio_window_ms = prepare_d1_audio_wav(project, clip, wav_p)
            audio_paths.append(str(wav_p))
            audio_mode = "mix_16k"

        state = build_d1_clip_state(project, clip, qc=qc, audio_window_ms=audio_window_ms)
        if evaluator is not None:
            raw = evaluator(state, RUBRIC_QUESTIONS, audio_paths)
        else:
            raw = _WORKER_SINGLETON.call_score(state, RUBRIC_QUESTIONS, audio_paths=audio_paths, score_readout="mean")

    usage = raw.get("usage") or {}
    d1_score = interpret_d1_answers(
        raw.get("answers") or {},
        declared_family=declared_family,
        content_sha=content_sha,
        model_name=str(raw.get("model") or D1_DEFAULT_MODEL_NAME),
        device=str(raw.get("device") or "unknown"),
        dtype=str(raw.get("dtype") or "unknown"),
        latency_ms=float(raw.get("latency_ms", 0.0)),
        input_tokens=int(usage.get("input_tokens", 0)),
        audio_mode=audio_mode,
        audio_window_ms=audio_window_ms,
    )
    saved = project.save_clip_d1_score(clip.id, d1_score)
    return {"clip": saved.to_dict(), "d1_score": d1_score, "skipped": False}


def score_clips_batch_with_d1(
    project: StudioProject,
    clip_ids: Sequence[str],
    *,
    force: bool = False,
    include_audio: bool = True,
    evaluator: Optional[D1EvaluatorFn] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Score multiple clips sequentially over the warm persistent `d1-Omni-2B` worker."""
    ids = list(clip_ids)
    results: List[Dict[str, Any]] = []
    scored = 0
    skipped = 0
    errors: List[Dict[str, str]] = []
    scores_acc: List[float] = []

    for idx, cid in enumerate(ids):
        if cancel_check is not None and cancel_check():
            break
        clip = project.get_clip(cid)
        if progress_cb is not None:
            progress_cb(idx, len(ids), f"({idx + 1}/{len(ids)}) d1-Omni 评分「{clip.title}」…")
        try:
            res = score_clip_with_d1(
                project,
                clip,
                force=force,
                include_audio=include_audio,
                evaluator=evaluator,
            )
            sc = res["d1_score"]
            if res["skipped"]:
                skipped += 1
            else:
                scored += 1
            scores_acc.append(float(sc["composite_score"]))
            results.append(
                {
                    "clip_id": cid,
                    "title": clip.title,
                    "composite_score": sc["composite_score"],
                    "tier": sc["tier"],
                    "family_mismatch": sc["family_mismatch"],
                    "predicted_family": sc["predicted_family"]["choice"],
                    "latency_ms": sc["latency_ms"],
                    "skipped": res["skipped"],
                }
            )
        except Exception as exc:
            errors.append({"clip_id": cid, "title": clip.title, "error": str(exc)})
            # Fail fast on startup/environment errors instead of repeating N times
            if "未检测到" in str(exc) or "加载失败" in str(exc) or "启动失败" in str(exc):
                raise

    mean_score = round(sum(scores_acc) / len(scores_acc), 1) if scores_acc else None
    return {
        "total": len(ids),
        "scored": scored,
        "skipped": skipped,
        "errors": errors,
        "mean_score": mean_score,
        "items": results,
    }
