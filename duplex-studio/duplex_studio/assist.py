"""Local assisted annotation hooks: dual-track VAD, `r2t2` ASR draft, TTS override & LiquidCodec check.

All heavy external tools (`target/release/r2t2`, `target/release/breeze-tts`,
`artifacts/looplfm3/.venv/bin/python` with `LiquidCodec`) are probed cleanly at runtime so
pure-Python studio usage and unit tests never fail when models are absent.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
import uuid

from .audio import (
    ASSISTANT_SAMPLE_RATE,
    USER_SAMPLE_RATE,
    detect_vad_spans,
    extract_clip_tracks,
    resample_mono,
    rms_db,
    write_wav_pcm16,
)
from .schema import (
    REPO_ROOT,
    AudioOverride,
    DuplexClip,
    DuplexEvent,
    StudioProject,
    TrackSpan,
    make_id,
)

EXPERIMENTS_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
DEFAULT_R2T2_BIN = REPO_ROOT / "target" / "release" / "r2t2"
DEFAULT_R2T2_MODEL_DIR = REPO_ROOT / "models" / "Confucius4-R2T2"
DEFAULT_BREEZE_BIN = REPO_ROOT / "target" / "release" / "breeze-tts"
DEFAULT_BREEZE_MODEL_DIR = REPO_ROOT / "models" / "Breeze-TTS-2"
DEFAULT_VENV_PYTHON = REPO_ROOT / "artifacts" / "looplfm3" / ".venv" / "bin" / "python"
DEFAULT_LFM3_MODEL_DIR = Path(
    os.environ.get("LFM3_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B"))
).expanduser()
DEFAULT_OMNI_API_URL = os.environ.get("OMNI_API_URL", "http://127.0.0.1:8848").rstrip("/")

_OMNI_API_HEALTH_CACHE: Optional[Tuple[float, bool]] = None
_LOCAL_HTTP_OPENER = build_opener(ProxyHandler({}))


def _is_omni_api_warm() -> bool:
    """Fast cached check (<400 ms) for a running local `omni-api` warm Metal R2T2 server."""
    global _OMNI_API_HEALTH_CACHE
    now = time.monotonic()
    if _OMNI_API_HEALTH_CACHE is not None:
        ts, cached = _OMNI_API_HEALTH_CACHE
        if now - ts < 15.0:
            return cached
    ok = False
    try:
        req = Request(f"{DEFAULT_OMNI_API_URL}/health", method="GET")
        with _LOCAL_HTTP_OPENER.open(req, timeout=0.35) as resp:
            ok = resp.status == 200
    except Exception:
        ok = False
    _OMNI_API_HEALTH_CACHE = (now, ok)
    return ok


def _transcribe_wav_via_omni_api(wav_path: Path) -> Optional[str]:
    """Send WAV bytes to warm local `omni-api` `/v1/audio/transcriptions` (sub-second, avoids 8s reload)."""
    if not _is_omni_api_warm():
        return None
    boundary = f"----DuplexStudio{uuid.uuid4().hex}"
    wav_bytes = wav_path.read_bytes()
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"slice.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode("utf-8"),
        wav_bytes,
        f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nChinese\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)
    req = Request(
        f"{DEFAULT_OMNI_API_URL}/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with _LOCAL_HTTP_OPENER.open(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("text"), str):
                return payload["text"].strip()
    except (URLError, Exception):
        return None
    return None


def local_capabilities(project: Optional[StudioProject] = None) -> Dict[str, Any]:
    """Report which local acoustic/ASR/TTS/codec/d1-Omni/NAS-stream capabilities are ready."""
    from .d1_judge import d1_omni_capabilities
    from .schema import DEFAULT_STREAM_URL
    from .stream_source import probe_stream_source

    warm = _is_omni_api_warm()
    d1_caps = d1_omni_capabilities()
    stream_url = project.get_stream_url() if project is not None else DEFAULT_STREAM_URL
    stream_info = probe_stream_source(stream_url) if stream_url else {"ok": False, "url": ""}
    return {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "r2t2_asr": warm or (DEFAULT_R2T2_BIN.is_file() and DEFAULT_R2T2_MODEL_DIR.is_dir()),
        "omni_api_warm": warm,
        "breeze_tts": DEFAULT_BREEZE_BIN.is_file() and DEFAULT_BREEZE_MODEL_DIR.is_dir(),
        "lfm3_codec": DEFAULT_LFM3_MODEL_DIR.is_dir() and (DEFAULT_VENV_PYTHON.is_file() or _has_torch()),
        "lfm3_model_name": DEFAULT_LFM3_MODEL_DIR.name,
        "d1_omni": bool(d1_caps["available"]),
        "d1_omni_model": d1_caps["model_name"],
        "d1_omni_detail": d1_caps,
        "nas_stream": bool(stream_info.get("ok")),
        "nas_stream_url": stream_url,
        "nas_stream_items": int(stream_info.get("total_items", 0)),
        "nas_stream_hours": float(stream_info.get("total_duration_h", 0.0)),
    }


def _has_torch() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
    except Exception:
        return False


def transcribe_samples_r2t2(
    samples_16k: Sequence[float],
    *,
    r2t2_bin: Path = DEFAULT_R2T2_BIN,
    r2t2_model: Path = DEFAULT_R2T2_MODEL_DIR,
    backend: str = "metal",
) -> str:
    """Run local `target/release/r2t2` Chinese ASR on a 16 kHz mono float PCM slice."""
    if not samples_16k or len(samples_16k) < 1600:
        return ""

    with tempfile.TemporaryDirectory() as td:
        wav_p = Path(td) / "slice.wav"
        write_wav_pcm16(wav_p, [samples_16k], USER_SAMPLE_RATE)
        # Prefer warm local `omni-api` R2T2 worker when running (avoids 8-10s per-span weight reload)
        warm_txt = _transcribe_wav_via_omni_api(wav_p)
        if warm_txt is not None:
            return warm_txt
        if not r2t2_bin.is_file() or not r2t2_model.is_dir():
            raise FileNotFoundError("Local r2t2 binary or Confucius4-R2T2 model not found (and omni-api not running)")
        cmd = [
            str(r2t2_bin),
            "transcribe",
            "--backend",
            backend,
            "--model",
            str(r2t2_model),
            "--audio",
            str(wav_p),
            "--language",
            "Chinese",
        ]
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0:
            # Fallback to cpu backend if metal failed in a headless environment
            if backend == "metal":
                return transcribe_samples_r2t2(
                    samples_16k, r2t2_bin=r2t2_bin, r2t2_model=r2t2_model, backend="cpu"
                )
            raise RuntimeError(f"r2t2 failed (rc={proc.returncode}): {proc.stderr[-400:]}")
        lines: List[str] = []
        for line in proc.stdout.splitlines():
            s = line.strip()
            if not s or s.startswith(("Loading ", "Burn backend:", "Weights loaded", "audio=")):
                continue
            lines.append(s)
        return "".join(lines).strip()


def preannotate_clip(
    project: StudioProject,
    clip: DuplexClip,
    *,
    run_asr: bool = True,
    vad_threshold_db: float = -36.0,
    min_speech_ms: int = 160,
    min_silence_ms: int = 320,
    overwrite: bool = False,
    progress_cb: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run local dual-track energy VAD + candidate barge-in/backchannel detection + optional `r2t2` ASR."""
    rec = project.get_recording(clip.recording_id)
    user_16k, asst_24k = extract_clip_tracks(project, clip, apply_assistant_mask=False)
    caps = local_capabilities()
    asr_enabled = bool(run_asr and caps["r2t2_asr"])
    asr_errors: List[str] = []

    # Incremental ASR fill mode: when existing spans are already segmented (e.g., after VAD-only
    # or human boundary edits) and overwrite=False with ASR enabled, fill only empty span texts
    # without clobbering existing boundaries or concurrent human edits.
    if not overwrite and clip.track_spans and asr_enabled:
        empty_spans = [sp for sp in clip.track_spans if not sp.text.strip()]
        if empty_spans:
            asst_16k = resample_mono(asst_24k, ASSISTANT_SAMPLE_RATE, USER_SAMPLE_RATE)
            filled_texts: Dict[str, str] = {}
            total_asr = len(empty_spans)
            for idx, sp in enumerate(empty_spans):
                if cancel_check is not None and cancel_check():
                    return {
                        "clip": clip.to_dict(),
                        "cancelled": True,
                        "detected_user_spans": sum(1 for s in clip.track_spans if s.track == "user"),
                        "detected_assistant_spans": sum(1 for s in clip.track_spans if s.track == "assistant"),
                        "detected_barge_ins": sum(1 for e in clip.events if e.kind == "barge_in"),
                        "asr_used": asr_enabled,
                        "filled_empty_spans": 0,
                        "asr_errors": asr_errors,
                    }
                if progress_cb is not None:
                    lbl = "用户段" if sp.track == "user" else "助手段"
                    progress_cb(idx, total_asr, f"补全{lbl} {idx + 1}/{total_asr}")
                pcm16 = user_16k if sp.track == "user" else asst_16k
                i0 = max(0, int(round(sp.start_ms * USER_SAMPLE_RATE / 1000.0)))
                i1 = min(len(pcm16), int(round(sp.end_ms * USER_SAMPLE_RATE / 1000.0)))
                try:
                    txt = transcribe_samples_r2t2(pcm16[i0:i1])
                    if txt:
                        filled_texts[sp.id] = txt
                except Exception as exc:
                    asr_errors.append(f"{sp.track}[{sp.start_ms}-{sp.end_ms}]: {exc}")

            if cancel_check is not None and cancel_check():
                return {
                    "clip": clip.to_dict(),
                    "cancelled": True,
                    "detected_user_spans": sum(1 for s in clip.track_spans if s.track == "user"),
                    "detected_assistant_spans": sum(1 for s in clip.track_spans if s.track == "assistant"),
                    "detected_barge_ins": sum(1 for e in clip.events if e.kind == "barge_in"),
                    "asr_used": asr_enabled,
                    "filled_empty_spans": 0,
                    "asr_errors": asr_errors,
                }

            # Reload latest clip under lock so concurrent human edits to other spans are preserved
            with project._io_lock:
                fresh = project.get_clip(clip.id)
                applied = 0
                for sp in fresh.track_spans:
                    if sp.id in filled_texts and not sp.text.strip():
                        sp.text = filled_texts[sp.id]
                        sp.asr_draft = filled_texts[sp.id]
                        applied += 1
                if applied > 0:
                    project.save_clip(fresh, actor="agent:asr_fill", reason=f"fill_empty_asr:{applied}", force_revision=True)
            return {
                "clip": fresh.to_dict(),
                "detected_user_spans": sum(1 for s in fresh.track_spans if s.track == "user"),
                "detected_assistant_spans": sum(1 for s in fresh.track_spans if s.track == "assistant"),
                "detected_barge_ins": sum(1 for e in fresh.events if e.kind == "barge_in"),
                "asr_used": asr_enabled,
                "filled_empty_spans": applied,
                "asr_errors": asr_errors,
            }

    user_regions = detect_vad_spans(
        user_16k,
        USER_SAMPLE_RATE,
        threshold_db=vad_threshold_db,
        min_speech_ms=min_speech_ms,
        min_silence_ms=min_silence_ms,
    )
    asst_regions: List[Tuple[int, int]] = []
    if rec.channel_layout != "mono":
        asst_regions = detect_vad_spans(
            asst_24k,
            ASSISTANT_SAMPLE_RATE,
            threshold_db=vad_threshold_db,
            min_speech_ms=min_speech_ms,
            min_silence_ms=min_silence_ms,
        )

    # On dual-track recordings:
    # - User speaks while assistant track stays 100% silent -> candidate `side_talk`
    # - Brief (<= 1000 ms) user utterance strictly inside an ongoing assistant span where assistant
    #   continues >= 300 ms afterward without yielding -> candidate `user:backchannel` (negative barge-in example)
    default_user_kind = "side_talk" if (rec.channel_layout != "mono" and user_regions and not asst_regions) else "user_speech"

    total_asr = len(user_regions) + len(asst_regions)
    done_asr = 0
    new_spans: List[TrackSpan] = []
    user_kinds: List[str] = []
    for s_ms, e_ms in user_regions:
        if cancel_check is not None and cancel_check():
            break
        u_kind = default_user_kind
        if u_kind == "user_speech" and (e_ms - s_ms) <= 1000:
            inside_unyielded_asst = any(
                (a_s + 200 <= s_ms) and (e_ms <= a_e - 300)
                for a_s, a_e in asst_regions
            )
            if inside_unyielded_asst:
                u_kind = "backchannel"
        user_kinds.append(u_kind)
        draft_text = ""
        if asr_enabled:
            if progress_cb is not None:
                progress_cb(done_asr, total_asr, f"用户段 {done_asr + 1}/{total_asr}")
            i0 = int(round(s_ms * USER_SAMPLE_RATE / 1000.0))
            i1 = int(round(e_ms * USER_SAMPLE_RATE / 1000.0))
            try:
                draft_text = transcribe_samples_r2t2(user_16k[i0:i1])
            except Exception as exc:
                asr_errors.append(f"user[{s_ms}-{e_ms}]: {exc}")
        done_asr += 1
        new_spans.append(
            TrackSpan(
                id=make_id("sp"),
                track="user",
                kind=u_kind,
                start_ms=s_ms,
                end_ms=e_ms,
                text=draft_text,
                asr_draft=draft_text,
            )
        )

    asst_16k = resample_mono(asst_24k, ASSISTANT_SAMPLE_RATE, USER_SAMPLE_RATE) if asst_regions else []
    asst_kinds: List[str] = []
    for s_ms, e_ms in asst_regions:
        if cancel_check is not None and cancel_check():
            break
        # Classify brief (<=1350 ms) assistant utterance overlapping or flanked tightly by user speech as backchannel
        dur = e_ms - s_ms
        overlaps_user = any(u_s < e_ms and u_e > s_ms for u_s, u_e in user_regions)
        flanked_by_user = any(0 <= s_ms - u_e <= 600 for _, u_e in user_regions) and any(
            0 <= u_s - e_ms <= 600 for u_s, _ in user_regions
        )
        kind = "backchannel" if (dur <= 1350 and (overlaps_user or flanked_by_user)) else "speech"
        asst_kinds.append(kind)
        draft_text = ""
        if asr_enabled:
            if progress_cb is not None:
                progress_cb(done_asr, total_asr, f"助手段 {done_asr + 1}/{total_asr}")
            i0 = int(round(s_ms * USER_SAMPLE_RATE / 1000.0))
            i1 = int(round(e_ms * USER_SAMPLE_RATE / 1000.0))
            try:
                draft_text = transcribe_samples_r2t2(asst_16k[i0:i1])
            except Exception as exc:
                asr_errors.append(f"asst[{s_ms}-{e_ms}]: {exc}")
        done_asr += 1
        new_spans.append(
            TrackSpan(
                id=make_id("sp"),
                track="assistant",
                kind=kind,
                start_ms=s_ms,
                end_ms=e_ms,
                text=draft_text,
                asr_draft=draft_text,
            )
        )

    # Detect candidate barge-ins:
    # 1) Hard overlap: user cuts in while assistant is speaking and assistant yields <= 1.4s
    # 2) Tight cut-in: user jumps in <= 240 ms after a long assistant turn ends and assistant pivots later
    candidate_events: List[DuplexEvent] = []
    for idx_a, (a_s, a_e) in enumerate(asst_regions):
        if (a_e - a_s) <= 950 or (idx_a < len(asst_kinds) and asst_kinds[idx_a] == "backchannel"):
            continue
        has_later_asst = idx_a + 1 < len(asst_regions)
        for idx_u, (u_s, _u_e) in enumerate(user_regions):
            if idx_u < len(user_kinds) and user_kinds[idx_u] == "backchannel":
                continue
            hard_overlap = (a_s + 200 <= u_s < a_e) and ((a_e - u_s) <= 1400)
            tight_cutin = has_later_asst and (0 <= (u_s - a_e) <= 240)
            if hard_overlap or tight_cutin:
                yield_ms = max(u_s, a_e)
                pivot_ms = asst_regions[idx_a + 1][0] if has_later_asst else None
                candidate_events.append(
                    DuplexEvent(
                        id=make_id("ev"),
                        kind="barge_in",
                        time_ms=u_s,
                        end_ms=yield_ms,
                        payload={
                            "pivot_start_ms": pivot_ms,
                            "note": "VAD 自动检出候选打断（重叠）" if hard_overlap else "VAD 自动检出候选打断（紧贴切入）",
                        },
                    )
                )
                break

    if cancel_check is not None and cancel_check():
        return {
            "clip": clip.to_dict(),
            "cancelled": True,
            "detected_user_spans": 0,
            "detected_assistant_spans": 0,
            "detected_barge_ins": 0,
            "asr_used": asr_enabled,
            "asr_errors": asr_errors,
        }

    with project._io_lock:
        fresh = project.get_clip(clip.id)
        if overwrite or not fresh.track_spans:
            fresh.track_spans = new_spans
            if overwrite:
                fresh.events = [e for e in fresh.events if e.kind != "barge_in"] + candidate_events
            elif not fresh.events:
                fresh.events = candidate_events
        else:
            # Non-destructive merge: only add regions not colliding with existing spans on the same track
            for sp in new_spans:
                collides = any(
                    ex.track == sp.track and not (ex.end_ms <= sp.start_ms or ex.start_ms >= sp.end_ms)
                    for ex in fresh.track_spans
                )
                if not collides:
                    fresh.track_spans.append(sp)
            for ev in candidate_events:
                if not any(ex.kind == "barge_in" and abs(ex.time_ms - ev.time_ms) < 500 for ex in fresh.events):
                    fresh.events.append(ev)

        actor_name = "agent:vad_r2t2" if asr_enabled else "agent:vad_only"
        project.save_clip(fresh, actor=actor_name, reason="preannotate", force_revision=True)
    return {
        "clip": fresh.to_dict(),
        "detected_user_spans": len(user_regions),
        "detected_assistant_spans": len(asst_regions),
        "detected_barge_ins": len(candidate_events),
        "asr_used": asr_enabled,
        "asr_errors": asr_errors,
    }


def transcribe_single_span(
    project: StudioProject,
    clip: DuplexClip,
    span_id: str,
) -> Dict[str, Any]:
    """Re-run local `r2t2` Chinese ASR on a single edited `TrackSpan` slice (seconds, not minutes)."""
    target = next((s for s in clip.track_spans if s.id == span_id), None)
    if target is None:
        raise KeyError(f"TrackSpan not found: {span_id}")
    user_16k, asst_24k = extract_clip_tracks(project, clip, apply_assistant_mask=False)
    if target.track == "user":
        pcm16 = user_16k
    else:
        pcm16 = resample_mono(asst_24k, ASSISTANT_SAMPLE_RATE, USER_SAMPLE_RATE)
    i0 = max(0, int(round(target.start_ms * USER_SAMPLE_RATE / 1000.0)))
    i1 = min(len(pcm16), int(round(target.end_ms * USER_SAMPLE_RATE / 1000.0)))
    transcript = transcribe_samples_r2t2(pcm16[i0:i1])
    target.asr_draft = transcript
    if transcript:
        target.text = transcript
    project.save_clip(clip, actor="agent:r2t2_span", reason=f"transcribe_span:{span_id}")
    return {"clip": clip.to_dict(), "span_id": span_id, "transcript": transcript}


def synthesize_span_override(
    project: StudioProject,
    clip: DuplexClip,
    span_id: str,
    *,
    engine: str = "tts_breeze",
    text: Optional[str] = None,
) -> Dict[str, Any]:
    """Synthesize a clean 24 kHz WAV override for an assistant `TrackSpan` via local TTS."""
    target: Optional[TrackSpan] = next((s for s in clip.track_spans if s.id == span_id), None)
    if target is None:
        raise KeyError(f"TrackSpan not found: {span_id}")
    if target.track != "assistant":
        raise ValueError("Audio overrides are only supported on assistant track spans")

    spoken = (text if text is not None else target.text).strip()
    if not spoken:
        raise ValueError("请先填写该助手区间的中文文本再生成替换音频")

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        out_wav: Optional[Path] = None

        if engine == "tts_breeze":
            if not DEFAULT_BREEZE_BIN.is_file() or not DEFAULT_BREEZE_MODEL_DIR.is_dir():
                raise RuntimeError("本机未检测到 target/release/breeze-tts 或 models/Breeze-TTS-2")
            out_wav = tmp_dir / "breeze.wav"
            batch_file = tmp_dir / "batch.tsv"
            safe_spoken = " ".join(spoken.replace("\t", " ").splitlines()).strip()
            batch_file.write_text(f"{out_wav}\t{safe_spoken}\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    str(DEFAULT_BREEZE_BIN),
                    "batch",
                    "--backend",
                    "metal",
                    "--model",
                    str(DEFAULT_BREEZE_MODEL_DIR),
                    "--batch-file",
                    str(batch_file),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0 or not out_wav.is_file():
                raise RuntimeError(f"breeze-tts 合成失败: {proc.stderr[-400:]}")
        elif engine == "tts_lfm3":
            if not DEFAULT_LFM3_MODEL_DIR.is_dir() or not DEFAULT_VENV_PYTHON.is_file():
                raise RuntimeError("本机未检测到 LFM3-Omni-2B 或 artifacts/looplfm3/.venv")
            out_wav = tmp_dir / "lfm3.wav"
            code = (
                "import json, sys\n"
                f"sys.path.insert(0, {str(EXPERIMENTS_DUPLEX_DIR)!r})\n"
                "import local_hooks as LH\n"
                "req = json.loads(sys.stdin.read())\n"
                "synth = LH.Lfm3SelfTtsSynthesizer(model_dir=req['model_dir'])\n"
                "rec = synth.synthesize_one(req['text'])\n"
                "LH.decode_liquid_codec_to_wav(rec['frames'], out_wav=req['out_wav'], model_dir=req['model_dir'])\n"
            )
            proc = subprocess.run(
                [str(DEFAULT_VENV_PYTHON), "-c", code],
                input=json.dumps({"model_dir": str(DEFAULT_LFM3_MODEL_DIR), "text": spoken, "out_wav": str(out_wav)}),
                capture_output=True,
                text=True,
                timeout=240,
            )
            if proc.returncode != 0 or not out_wav.is_file():
                raise RuntimeError(f"LFM3 自声合成失败: {proc.stderr[-500:]}")
        else:
            raise ValueError(f"Unsupported TTS override engine: {engine!r}")

        rel_path = project.store_override_wav(clip.id, span_id, out_wav)
        target.audio_override = AudioOverride(kind=engine, rel_path=rel_path, source_text=spoken)
        if text is not None:
            target.text = spoken
        project.save_clip(clip, actor=f"agent:{engine}", reason=f"override:{span_id}")
        return {
            "clip": clip.to_dict(),
            "span_id": span_id,
            "override": target.audio_override.to_dict(),
        }


def run_codec_roundtrip_diagnostic(
    project: StudioProject,
    clip: DuplexClip,
) -> Dict[str, Any]:
    """Run real 12.5 Hz `LiquidCodec` encode->decode round-trip + optional `r2t2` ASR CER check."""
    caps = local_capabilities()
    if not caps["lfm3_codec"]:
        raise RuntimeError(
            "本机未就绪 LiquidCodec 环境（需要 /Users/goooice/models/LiquidAI/LFM3-Omni-2B 与 artifacts/looplfm3/.venv）。"
        )
    _, asst_24k = extract_clip_tracks(project, clip)
    asst_spans = [s for s in clip.track_spans if s.track == "assistant"]
    if not asst_spans:
        return {"clip_id": clip.id, "spans": [], "mean_cer": 0.0, "note": "该片段无助手发声区间。"}

    if str(EXPERIMENTS_DUPLEX_DIR) not in sys.path:
        sys.path.insert(0, str(EXPERIMENTS_DUPLEX_DIR))
    import eval_zh_duplex as EV  # type: ignore

    diag_dir = project.root / "overrides" / "_codec_diag"
    diag_dir.mkdir(parents=True, exist_ok=True)

    items = []
    with tempfile.TemporaryDirectory() as td:
        for sp in asst_spans:
            i0 = max(0, int(round(sp.start_ms * ASSISTANT_SAMPLE_RATE / 1000.0)))
            i1 = min(len(asst_24k), int(round(sp.end_ms * ASSISTANT_SAMPLE_RATE / 1000.0)))
            in_wav = Path(td) / f"{sp.id}_in.wav"
            out_wav = diag_dir / f"{clip.id}_{sp.id}_rt.wav"
            write_wav_pcm16(in_wav, [asst_24k[i0:i1]], ASSISTANT_SAMPLE_RATE)
            items.append({"span_id": sp.id, "text": sp.text, "in_wav": str(in_wav), "out_wav": str(out_wav)})

        code = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(EXPERIMENTS_DUPLEX_DIR)!r})\n"
            "import local_hooks as LH\n"
            "from synth_zh_duplex import write_wav_pcm16\n"
            "req = json.loads(sys.stdin.read())\n"
            "out = []\n"
            "for it in req['items']:\n"
            "    frames = LH.encode_wav_to_liquid_codec(it['in_wav'], model_dir=req['model_dir'], trim=False)\n"
            "    pcm24, sr = LH.decode_liquid_codec_to_wav(frames, model_dir=req['model_dir'])\n"
            "    write_wav_pcm16(it['out_wav'], pcm24, sample_rate=sr)\n"
            "    out.append({'span_id': it['span_id'], 'num_frames': len(frames), 'out_wav': it['out_wav']})\n"
            "print(json.dumps(out))\n"
        )
        py_exec = str(DEFAULT_VENV_PYTHON) if DEFAULT_VENV_PYTHON.is_file() else sys.executable
        proc = subprocess.run(
            [py_exec, "-c", code],
            input=json.dumps({"model_dir": str(DEFAULT_LFM3_MODEL_DIR), "items": items}),
            capture_output=True,
            text=True,
            timeout=240,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"LiquidCodec 往返诊断失败: {proc.stderr[-500:]}")
        rt_results = {r["span_id"]: r for r in json.loads(proc.stdout)}

    rows: List[Dict[str, Any]] = []
    cers: List[float] = []
    for sp in asst_spans:
        r = rt_results[sp.id]
        out_p = Path(r["out_wav"])
        asr_txt = ""
        cer: Optional[float] = None
        if caps["r2t2_asr"]:
            from .audio import read_wav_channels_f32

            chs, sr = read_wav_channels_f32(out_p)
            pcm16 = resample_mono(chs[0], sr, USER_SAMPLE_RATE)
            try:
                asr_txt = transcribe_samples_r2t2(pcm16)
                if sp.text.strip():
                    cer = round(EV.zh_cer(sp.text, asr_txt), 4)
                    cers.append(cer)
            except Exception as exc:
                asr_txt = f"(ASR 失败: {exc})"
        rows.append(
            {
                "span_id": sp.id,
                "text": sp.text,
                "num_frames": r["num_frames"],
                "duration_s": round(r["num_frames"] * 0.08, 2),
                "asr_transcript": asr_txt,
                "cer": cer,
                "roundtrip_rel_path": str(out_p.relative_to(project.root).as_posix()),
            }
        )
    return {
        "clip_id": clip.id,
        "spans": rows,
        "mean_cer": round(sum(cers) / len(cers), 4) if cers else None,
        "asr_checked": caps["r2t2_asr"],
    }
