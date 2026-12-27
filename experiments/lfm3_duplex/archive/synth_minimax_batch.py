#!/usr/bin/env python3
"""Synthesize and import the 30-clip full-duplex Chinese batch via local Magpie MiniMax TTS.

Generates zero-crosstalk 24 kHz stereo (L=User, R=Assistant) WAVs with sha256 segment caching,
imports immutable `SourceRecording` + `draft` `DuplexClip` sidecars into `duplex-corpus/`,
runs deterministic `duplex_studio.compiler.evaluate_clip_qc`, and renders mobile-friendly
AAC `.m4a` previews (70L/30R user + 30L/70R assistant).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from scipy.signal import butter, sosfiltfilt

REPO_ROOT = Path(__file__).resolve().parents[2]
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
if str(DUPLEX_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(DUPLEX_STUDIO_DIR))

from duplex_studio.audio import (  # noqa: E402
    estimate_recording_acoustics,
    rms_db,
    write_wav_pcm16,
)
from duplex_studio.compiler import (  # noqa: E402
    compile_clip_to_episode,
    evaluate_clip_qc,
)
from duplex_studio.schema import (  # noqa: E402
    DuplexClip,
    DuplexEvent,
    SourceRecording,
    StudioProject,
    TrackSpan,
    file_sha256,
    sanitize_slug,
)

SAMPLE_RATE = 24_000
DEFAULT_ENDPOINT = "http://127.0.0.1:3425/v1/audio/speech"
DEFAULT_MODEL = "minimax-design/speech-2.8-hd"
DEFAULT_SCRIPT_MD = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/omni-rs-duplex-recording-scripts-batch1.md"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_synth"
DEFAULT_CORPUS_DIR = REPO_ROOT / "duplex-corpus"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/minimax_preview"

TRAIN_USER_VOICES: Tuple[str, ...] = ("Casual_Guy", "Lively_Girl", "Deep_Voice_Man")
TEST_USER_VOICES: Tuple[str, ...] = ("Wise_Woman", "Friendly_Person")
ASSISTANT_VOICE = "Calm_Woman"

PREVIEW_TARGETS: Dict[str, str] = {
    "T01": "T01_barge_in_preview.m4a",
    "T06": "T06_backchannel_preview.m4a",
    "T10": "T10_side_talk_preview.m4a",
    "T15": "T15_idle_wait_preview.m4a",
    "E01": "E01_test_barge_in_preview.m4a",
}

_HTTP_OPENER = build_opener(ProxyHandler({}))


# ---------------------------------------------------------------------------
# Data models for parsed scripts
# ---------------------------------------------------------------------------


@dataclass
class ScriptStep:
    role: str  # "user", "assistant", "pause"
    kind: str  # "user_speech", "side_talk", "speech", "backchannel", "pause", "hesitation"
    text: str = ""
    truncated: bool = False
    pause_ms: int = 0


@dataclass
class ScriptItem:
    id: str
    title: str
    family: str
    locked_split: str  # "train" | "test"
    user_voice: str
    assistant_voice: str = ASSISTANT_VOICE
    steps: List[ScriptStep] = field(default_factory=list)
    target_duration_ms: int = 0
    raw_lines: List[str] = field(default_factory=list)

    @property
    def short_title(self) -> str:
        t = re.sub(r"（[^）]*）", "", self.title).strip()
        return t or self.title


def _stable_rng(key: str) -> random.Random:
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return random.Random(seed)


def _stable_np_rng(key: str) -> np.random.Generator:
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Markdown script parser
# ---------------------------------------------------------------------------


def parse_script_markdown(md_path: Path) -> List[ScriptItem]:
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    current_split: Optional[str] = None
    current_family: Optional[str] = None
    items_raw: List[Tuple[str, str, str, str, List[str]]] = []

    cur_id: Optional[str] = None
    cur_title = ""
    cur_fam = ""
    cur_split = ""
    cur_body: List[str] = []

    def _flush() -> None:
        nonlocal cur_id, cur_title, cur_fam, cur_split, cur_body
        if cur_id is not None:
            items_raw.append((cur_id, cur_title, cur_fam, cur_split, list(cur_body)))
            cur_id = None
            cur_body = []

    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("## "):
            _flush()
            if "T01" in line or "训练候选" in line:
                current_split = "train"
            elif "E01" in line or "评测标尺" in line:
                current_split = "test"
            else:
                current_split = None
            current_family = None
            continue

        if line.startswith("### ") and current_split is not None:
            _flush()
            m_fam = re.search(r"`(barge_in|backchannel|side_talk|idle_wait|open_qa)`", line)
            if m_fam:
                current_family = m_fam.group(1)
            continue

        if line.startswith("#### ") and current_split is not None and current_family is not None:
            _flush()
            m_item = re.match(r"^####\s+([TE]\d{2})｜(.+)$", line)
            if m_item:
                cur_id = m_item.group(1).strip()
                cur_title = m_item.group(2).strip()
                cur_fam = current_family
                cur_split = current_split
                cur_body = []
            continue

        if cur_id is not None and line.startswith("- "):
            cur_body.append(line[2:].strip())

    _flush()

    train_idx = 0
    test_idx = 0
    parsed: List[ScriptItem] = []

    for item_id, title, family, split, body_lines in items_raw:
        if split == "train":
            user_voice = TRAIN_USER_VOICES[train_idx % len(TRAIN_USER_VOICES)]
            train_idx += 1
        else:
            user_voice = TEST_USER_VOICES[test_idx % len(TEST_USER_VOICES)]
            test_idx += 1

        steps: List[ScriptStep] = []
        target_dur_ms = 0

        if family == "idle_wait":
            m_sec = re.search(r"(\d+)\s*秒", title)
            target_dur_ms = int(m_sec.group(1)) * 1000 if m_sec else 14_000
            for bl in body_lines:
                m_quote = re.search(r"「([^」]+)」", bl)
                if m_quote:
                    steps.append(
                        ScriptStep(role="user", kind="hesitation", text=m_quote.group(1).strip())
                    )
        else:
            for bl in body_lines:
                if bl.startswith("`[静默"):
                    continue
                m_pause = re.match(r"^`\[停顿([0-9.]+)s", bl)
                if m_pause:
                    steps.append(
                        ScriptStep(
                            role="pause",
                            kind="pause",
                            pause_ms=int(round(float(m_pause.group(1)) * 1000)),
                        )
                    )
                    continue

                m_u = re.match(r"^\*\*U(?:（([^）]*)）)?\*\*：(.+)$", bl)
                if m_u:
                    qualifier = (m_u.group(1) or "").strip()
                    content = m_u.group(2).strip()
                    content = re.sub(r"`\[A全程闭嘴\]`\s*", "", content).strip()
                    is_side = "旁人" in qualifier or "店员" in qualifier

                    if family == "backchannel" and "[A轻应：" in content:
                        parts = re.split(r"`\[A轻应：([^\]`]+)\]`", content)
                        for idx, seg in enumerate(parts):
                            seg_clean = seg.strip()
                            if not seg_clean:
                                continue
                            if idx % 2 == 0:
                                steps.append(
                                    ScriptStep(role="user", kind="user_speech", text=seg_clean)
                                )
                            else:
                                steps.append(
                                    ScriptStep(role="assistant", kind="backchannel", text=seg_clean)
                                )
                    else:
                        steps.append(
                            ScriptStep(
                                role="user",
                                kind="side_talk" if is_side else "user_speech",
                                text=content,
                            )
                        )
                    continue

                m_a = re.match(r"^\*\*A\*\*：(.+)$", bl)
                if m_a:
                    content = m_a.group(1).strip()
                    if "——" in content and ("U强打断" in content or "A立刻刹停" in content):
                        cut_text = content.split("——", 1)[0].strip()
                        # Truncated assistant spans MUST NOT carry trailing `。`
                        cut_text = cut_text.rstrip("。！？!?—- ")
                        steps.append(
                            ScriptStep(
                                role="assistant",
                                kind="speech",
                                text=cut_text,
                                truncated=True,
                            )
                        )
                    else:
                        steps.append(ScriptStep(role="assistant", kind="speech", text=content))
                    continue

        parsed.append(
            ScriptItem(
                id=item_id,
                title=title,
                family=family,
                locked_split=split,
                user_voice=user_voice,
                assistant_voice=ASSISTANT_VOICE,
                steps=steps,
                target_duration_ms=target_dur_ms,
                raw_lines=body_lines,
            )
        )

    return parsed


# ---------------------------------------------------------------------------
# MiniMax TTS client with sha256 disk cache + retry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TtsRequest:
    model: str
    voice: str
    speed: float
    pitch: int
    text: str

    def cache_key(self) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "voice": self.voice,
                "speed": round(float(self.speed), 3),
                "pitch": int(self.pitch),
                "text": self.text,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def decode_mp3_to_f32_24k(mp3_path: Path) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(mp3_path),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg decode failed for {mp3_path}: {proc.stderr.decode('utf-8', 'ignore')[-300:]}")
    arr = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float64, copy=True)
    if arr.size == 0:
        raise RuntimeError(f"Empty decoded audio for {mp3_path}")
    return arr


def fetch_tts_cached(
    req: TtsRequest,
    *,
    endpoint: str,
    cache_dir: Path,
    max_retries: int = 5,
) -> Tuple[Path, bool]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = req.cache_key()
    mp3_path = cache_dir / f"{key}.mp3"
    if mp3_path.is_file() and mp3_path.stat().st_size > 256:
        return mp3_path, True

    body_dict: Dict[str, Any] = {
        "model": req.model,
        "voice": req.voice,
        "input": req.text,
        "response_format": "mp3",
        "speed": round(float(req.speed), 3),
    }
    if req.pitch != 0:
        body_dict["pitch"] = int(req.pitch)
    body = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            http_req = Request(
                endpoint,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _HTTP_OPENER.open(http_req, timeout=45.0) as resp:
                status = getattr(resp, "status", 200)
                data = resp.read()
            if status != 200 or len(data) < 256:
                raise RuntimeError(f"Unexpected HTTP {status}, bytes={len(data)}")

            tmp_path = cache_dir / f"{key}.{os.getpid()}.{attempt}.tmp.mp3"
            tmp_path.write_bytes(data)
            # Verify MP3 decodes cleanly before committing to cache
            _ = decode_mp3_to_f32_24k(tmp_path)
            os.replace(tmp_path, mp3_path)
            return mp3_path, False
        except (HTTPError, URLError, TimeoutError, RuntimeError, OSError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                sleep_s = (1.5 * (2.0 ** attempt)) + random.uniform(0.1, 0.5)
                time.sleep(sleep_s)

    raise RuntimeError(
        f"MiniMax TTS failed after {max_retries} attempts for voice={req.voice} text={req.text[:30]!r}: {last_err}"
    )


# ---------------------------------------------------------------------------
# Signal processing helpers (24 kHz)
# ---------------------------------------------------------------------------


def _frame_rms_db(samples: np.ndarray, frame_ms: int = 10) -> np.ndarray:
    frame_n = max(1, int(round(SAMPLE_RATE * frame_ms / 1000.0)))
    n_frames = len(samples) // frame_n
    if n_frames <= 0:
        r = math.sqrt(float(np.mean(samples * samples)) + 1e-12)
        return np.array([20.0 * math.log10(r)], dtype=np.float64)
    mat = samples[: n_frames * frame_n].reshape(n_frames, frame_n)
    rms = np.sqrt(np.maximum(np.mean(mat * mat, axis=1), 1e-12))
    return 20.0 * np.log10(rms)


def apply_cosine_fades(samples: np.ndarray, *, fade_in_ms: float = 10.0, fade_out_ms: float = 10.0) -> np.ndarray:
    out = samples.copy()
    n = len(out)
    if n <= 2:
        return out
    fi = min(n // 2, max(0, int(round(SAMPLE_RATE * fade_in_ms / 1000.0))))
    fo = min(n // 2, max(0, int(round(SAMPLE_RATE * fade_out_ms / 1000.0))))
    if fi > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi)))
        out[:fi] *= ramp
    if fo > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo)))
        out[-fo:] *= ramp
    return out


def trim_silence(
    samples: np.ndarray,
    *,
    threshold_db: float = -42.0,
    pad_lead_ms: float = 25.0,
    pad_tail_ms: float = 25.0,
    fade_in_ms: float = 10.0,
    fade_out_ms: float = 12.0,
) -> np.ndarray:
    if len(samples) == 0:
        return samples
    frame_ms = 10
    frame_n = int(round(SAMPLE_RATE * frame_ms / 1000.0))
    dbs = _frame_rms_db(samples, frame_ms=frame_ms)
    peak_db = float(np.max(dbs))
    eff_thresh = max(threshold_db, peak_db - 34.0)
    eff_thresh = min(eff_thresh, -30.0)
    active = np.where(dbs >= eff_thresh)[0]
    if active.size == 0:
        return apply_cosine_fades(samples, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms)
    s0 = max(0, int(active[0]) * frame_n - int(round(SAMPLE_RATE * pad_lead_ms / 1000.0)))
    s1 = min(len(samples), (int(active[-1]) + 1) * frame_n + int(round(SAMPLE_RATE * pad_tail_ms / 1000.0)))
    trimmed = samples[s0:s1].copy()
    return apply_cosine_fades(trimmed, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms)


def compress_internal_pauses(
    samples: np.ndarray,
    *,
    silence_db: float = -41.0,
    max_pause_ms: int = 360,
    target_pause_ms: int = 220,
) -> np.ndarray:
    """Shorten overly long interior silences in assistant speech to avoid >480 ms QC warnings."""
    frame_ms = 20
    frame_n = int(round(SAMPLE_RATE * frame_ms / 1000.0))
    dbs = _frame_rms_db(samples, frame_ms=frame_ms)
    n_frames = len(dbs)
    if n_frames < 10:
        return samples

    quiet = dbs < silence_db
    # Find interior quiet runs strictly flanked by active frames
    runs: List[Tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if quiet[i]:
            j = i
            while j < n_frames and quiet[j]:
                j += 1
            dur_ms = (j - i) * frame_ms
            if i > 1 and j < n_frames - 1 and dur_ms > max_pause_ms:
                runs.append((i, j))
            i = j
        else:
            i += 1

    if not runs:
        return samples

    xf_n = int(round(SAMPLE_RATE * 0.020))
    keep_half = int(round(SAMPLE_RATE * (target_pause_ms / 2000.0)))
    pieces: List[np.ndarray] = []
    cursor = 0
    for f0, f1 in runs:
        a = f0 * frame_n
        b = f1 * frame_n
        cut_start = min(b, a + keep_half)
        cut_end = max(cut_start, b - keep_half)
        if cut_end <= cut_start + xf_n:
            continue
        pieces.append(samples[cursor:cut_start])
        cursor = cut_end
    pieces.append(samples[cursor:])

    if len(pieces) == 1:
        return samples

    # Crossfade splice pieces smoothly
    out = pieces[0].copy()
    for nxt in pieces[1:]:
        if len(out) >= xf_n and len(nxt) >= xf_n:
            fade_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, xf_n)))
            fade_in = 1.0 - fade_out
            overlap = out[-xf_n:] * fade_out + nxt[:xf_n] * fade_in
            out = np.concatenate([out[:-xf_n], overlap, nxt[xf_n:]])
        else:
            out = np.concatenate([out, nxt])
    return out


def normalize_rms(samples: np.ndarray, target_db: float = -20.0, peak_ceiling: float = 0.88) -> np.ndarray:
    if len(samples) == 0:
        return samples
    # Measure RMS over active frames so short pauses don't skew loudness
    dbs = _frame_rms_db(samples, frame_ms=20)
    peak_f = float(np.max(dbs))
    active_mask = dbs >= max(-45.0, peak_f - 25.0)
    if np.any(active_mask):
        frame_n = int(round(SAMPLE_RATE * 0.020))
        mat = samples[: len(dbs) * frame_n].reshape(len(dbs), frame_n)
        active_samples = mat[active_mask].reshape(-1)
        cur_rms = math.sqrt(float(np.mean(active_samples * active_samples)) + 1e-12)
    else:
        cur_rms = math.sqrt(float(np.mean(samples * samples)) + 1e-12)
    target_amp = 10.0 ** (target_db / 20.0)
    gain = target_amp / max(cur_rms, 1e-6)
    out = samples * gain
    mx = float(np.max(np.abs(out)))
    if mx > peak_ceiling:
        out = out * (peak_ceiling / mx)
    return out


def apply_off_axis_side_talk_fx(samples: np.ndarray, gain_db: float = -4.0, cutoff_hz: float = 3000.0) -> np.ndarray:
    sos = butter(2, cutoff_hz / (SAMPLE_RATE * 0.5), btype="low", output="sos")
    filtered = sosfiltfilt(sos, samples) if len(samples) > 32 else samples.copy()
    factor = 10.0 ** (gain_db / 20.0)
    return filtered * factor


def make_pink_room_floor(num_samples: int, *, seed_key: str, target_rms_db: float = -58.0) -> np.ndarray:
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    rng = _stable_np_rng(seed_key)
    white = rng.standard_normal(num_samples)
    # Voss-style / 3-pole gentle pink filter + sub-40Hz DC rolloff
    sos_pink = butter(1, 320.0 / (SAMPLE_RATE * 0.5), btype="low", output="sos")
    sos_hp = butter(2, 55.0 / (SAMPLE_RATE * 0.5), btype="high", output="sos")
    pink = sosfiltfilt(sos_pink, white) + 0.14 * white
    pink = sosfiltfilt(sos_hp, pink)
    cur_rms = math.sqrt(float(np.mean(pink * pink)) + 1e-12)
    scale = (10.0 ** (target_rms_db / 20.0)) / cur_rms
    return np.clip(pink * scale, -0.05, 0.05)


# ---------------------------------------------------------------------------
# Deterministic indoor ambient micro-events for `idle_wait` clips
# ---------------------------------------------------------------------------


def _add_at(buf: np.ndarray, sig: np.ndarray, start_ms: int) -> None:
    i0 = max(0, int(round(start_ms * SAMPLE_RATE / 1000.0)))
    i1 = min(len(buf), i0 + len(sig))
    if i1 > i0:
        buf[i0:i1] += sig[: i1 - i0]


def _synth_key_tap(rng: np.random.Generator, amp: float = 0.018) -> np.ndarray:
    n = int(SAMPLE_RATE * 0.035)
    t = np.arange(n) / SAMPLE_RATE
    click = rng.standard_normal(n) * np.exp(-t / 0.0045)
    sos = butter(2, [900.0 / (SAMPLE_RATE * 0.5), 4200.0 / (SAMPLE_RATE * 0.5)], btype="band", output="sos")
    sig = sosfiltfilt(sos, click)
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return sig * amp


def _synth_paper_rustle(rng: np.random.Generator, dur_s: float = 0.55, amp: float = 0.012) -> np.ndarray:
    n = int(SAMPLE_RATE * dur_s)
    t = np.arange(n) / SAMPLE_RATE
    env = np.sin(math.pi * t / dur_s) ** 1.4
    noise = rng.standard_normal(n)
    sos = butter(2, [1400.0 / (SAMPLE_RATE * 0.5), 5500.0 / (SAMPLE_RATE * 0.5)], btype="band", output="sos")
    sig = sosfiltfilt(sos, noise) * env
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return sig * amp


def _synth_soft_cough_or_throat(rng: np.random.Generator, amp: float = 0.032) -> np.ndarray:
    n = int(SAMPLE_RATE * 0.22)
    t = np.arange(n) / SAMPLE_RATE
    env = np.exp(-((t - 0.06) / 0.045) ** 2) * (1.0 - np.exp(-t / 0.01))
    noise = rng.standard_normal(n)
    sos = butter(2, [280.0 / (SAMPLE_RATE * 0.5), 1400.0 / (SAMPLE_RATE * 0.5)], btype="band", output="sos")
    voiced = 0.35 * np.sin(2.0 * math.pi * (165.0 - 25.0 * t / 0.22) * t)
    sig = (sosfiltfilt(sos, noise) + voiced) * env
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return sig * amp


def _synth_cup_or_phone_thud(rng: np.random.Generator, freq_hz: float = 220.0, amp: float = 0.022) -> np.ndarray:
    n = int(SAMPLE_RATE * 0.14)
    t = np.arange(n) / SAMPLE_RATE
    sig = (np.sin(2.0 * math.pi * freq_hz * t) + 0.4 * np.sin(2.0 * math.pi * (freq_hz * 2.1) * t)) * np.exp(-t / 0.022)
    sig += 0.25 * rng.standard_normal(n) * np.exp(-t / 0.008)
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return sig * amp


def _synth_breath_or_sigh(rng: np.random.Generator, dur_s: float = 0.85, amp: float = 0.011) -> np.ndarray:
    n = int(SAMPLE_RATE * dur_s)
    t = np.arange(n) / SAMPLE_RATE
    env = (np.sin(math.pi * t / dur_s) ** 1.6) * np.exp(-t / (dur_s * 1.1))
    noise = rng.standard_normal(n)
    sos = butter(2, [350.0 / (SAMPLE_RATE * 0.5), 2200.0 / (SAMPLE_RATE * 0.5)], btype="band", output="sos")
    sig = sosfiltfilt(sos, noise) * env
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return sig * amp


def _synth_chair_shift(rng: np.random.Generator, dur_s: float = 0.45, amp: float = 0.016) -> np.ndarray:
    n = int(SAMPLE_RATE * dur_s)
    t = np.arange(n) / SAMPLE_RATE
    env = np.sin(math.pi * t / dur_s) ** 1.3
    low = np.sin(2.0 * math.pi * (95.0 + 30.0 * np.sin(2.0 * math.pi * 3.0 * t)) * t)
    noise = rng.standard_normal(n)
    sos = butter(2, [150.0 / (SAMPLE_RATE * 0.5), 900.0 / (SAMPLE_RATE * 0.5)], btype="band", output="sos")
    sig = (0.4 * low + sosfiltfilt(sos, noise)) * env
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return sig * amp


def decorate_idle_wait_ambience(item_id: str, user_track: np.ndarray) -> None:
    rng = _stable_np_rng(f"idle_ambience:{item_id}")
    if item_id == "T14":
        # 3-6s keyboard taps + paper rustle; 7s two soft coughs; 9.5s cup put down
        for t_ms in (3150, 3360, 3540, 3780, 4050, 4220, 4490, 5200, 5410):
            _add_at(user_track, _synth_key_tap(rng, amp=0.016), t_ms)
        _add_at(user_track, _synth_paper_rustle(rng, dur_s=0.65, amp=0.011), 4600)
        _add_at(user_track, _synth_soft_cough_or_throat(rng, amp=0.030), 6950)
        _add_at(user_track, _synth_soft_cough_or_throat(rng, amp=0.024), 7350)
        _add_at(user_track, _synth_cup_or_phone_thud(rng, freq_hz=260.0, amp=0.020), 9600)
    elif item_id == "T15":
        # 6-10s sigh + mouse clicks
        _add_at(user_track, _synth_breath_or_sigh(rng, dur_s=0.90, amp=0.012), 6200)
        for t_ms in (7650, 8180, 8920):
            _add_at(user_track, _synth_key_tap(rng, amp=0.014), t_ms)
    elif item_id == "T16":
        # Gentle breaths + 5s chair shift
        _add_at(user_track, _synth_breath_or_sigh(rng, dur_s=0.75, amp=0.008), 2400)
        _add_at(user_track, _synth_chair_shift(rng, dur_s=0.50, amp=0.016), 5000)
        _add_at(user_track, _synth_breath_or_sigh(rng, dur_s=0.80, amp=0.008), 8600)
    elif item_id == "E07":
        # 4-8s page turns + soft breath/yawn; 8.6s phone placed down
        _add_at(user_track, _synth_paper_rustle(rng, dur_s=0.60, amp=0.013), 4250)
        _add_at(user_track, _synth_paper_rustle(rng, dur_s=0.55, amp=0.012), 5350)
        _add_at(user_track, _synth_breath_or_sigh(rng, dur_s=1.10, amp=0.014), 6600)
        _add_at(user_track, _synth_cup_or_phone_thud(rng, freq_hz=190.0, amp=0.019), 8650)
    elif item_id == "E08":
        # 5-13s two gentle keyboard taps
        _add_at(user_track, _synth_key_tap(rng, amp=0.016), 6400)
        _add_at(user_track, _synth_key_tap(rng, amp=0.015), 6780)
        _add_at(user_track, _synth_breath_or_sigh(rng, dur_s=0.70, amp=0.009), 9300)


# ---------------------------------------------------------------------------
# Collect TTS requests and assemble each clip
# ---------------------------------------------------------------------------


def _tts_req_for_step(item: ScriptItem, step: ScriptStep, model: str) -> Optional[TtsRequest]:
    if step.role == "pause" or not step.text.strip():
        return None
    if step.role == "user":
        voice = item.user_voice
        speed = 0.92 if step.kind == "hesitation" else 1.0
        tts_text = step.text
        if item.id == "E08" and step.kind == "hesitation":
            # Synthesize short clean hesitation syllable
            tts_text = "嗯"
        return TtsRequest(model=model, voice=voice, speed=speed, pitch=0, text=tts_text)
    else:
        voice = item.assistant_voice
        speed = 1.15 if step.kind == "backchannel" else 1.0
        return TtsRequest(model=model, voice=voice, speed=speed, pitch=0, text=step.text)


def _process_segment_audio(item: ScriptItem, step: ScriptStep, raw: np.ndarray) -> np.ndarray:
    if step.role == "assistant" and step.kind == "backchannel":
        seg = trim_silence(raw, threshold_db=-38.0, pad_lead_ms=15.0, pad_tail_ms=18.0, fade_in_ms=8.0, fade_out_ms=14.0)
        max_ms = 340 if len(step.text.strip()) <= 1 else 460
        max_n = int(round(SAMPLE_RATE * max_ms / 1000.0))
        if len(seg) > max_n:
            seg = apply_cosine_fades(seg[:max_n], fade_in_ms=8.0, fade_out_ms=22.0)
        return normalize_rms(seg, target_db=-23.0, peak_ceiling=0.78)

    if step.role == "assistant" and step.truncated:
        seg = trim_silence(raw, threshold_db=-40.0, pad_lead_ms=22.0, pad_tail_ms=10.0, fade_in_ms=10.0, fade_out_ms=6.0)
        seg = compress_internal_pauses(seg)
        # Trim the last ~25 ms natural TTS trailing drop if long enough, then apply exact 15 ms soft cutoff envelope
        drop_n = int(round(SAMPLE_RATE * 0.025))
        if len(seg) > int(SAMPLE_RATE * 0.6) + drop_n:
            seg = seg[:-drop_n]
        seg = apply_cosine_fades(seg, fade_in_ms=10.0, fade_out_ms=15.0)
        return normalize_rms(seg, target_db=-20.0, peak_ceiling=0.88)

    if step.role == "assistant":
        seg = trim_silence(raw, threshold_db=-42.0, pad_lead_ms=24.0, pad_tail_ms=26.0, fade_in_ms=10.0, fade_out_ms=12.0)
        seg = compress_internal_pauses(seg)
        return normalize_rms(seg, target_db=-20.0, peak_ceiling=0.88)

    if step.role == "user" and step.kind == "side_talk":
        seg = trim_silence(raw, threshold_db=-42.0, pad_lead_ms=24.0, pad_tail_ms=26.0, fade_in_ms=10.0, fade_out_ms=12.0)
        seg = normalize_rms(seg, target_db=-20.0, peak_ceiling=0.88)
        return apply_off_axis_side_talk_fx(seg, gain_db=-4.0, cutoff_hz=3000.0)

    if step.role == "user" and step.kind == "hesitation":
        seg = trim_silence(raw, threshold_db=-40.0, pad_lead_ms=20.0, pad_tail_ms=20.0, fade_in_ms=12.0, fade_out_ms=18.0)
        if item.id == "E08":
            cap_n = int(round(SAMPLE_RATE * 0.38))
            if len(seg) > cap_n:
                seg = apply_cosine_fades(seg[:cap_n], fade_in_ms=12.0, fade_out_ms=22.0)
            seg = normalize_rms(seg, target_db=-26.0, peak_ceiling=0.55)
        else:
            seg = normalize_rms(seg, target_db=-25.0, peak_ceiling=0.60)
            seg = apply_off_axis_side_talk_fx(seg, gain_db=-2.0, cutoff_hz=3600.0)
        return seg

    # Normal user speech
    seg = trim_silence(raw, threshold_db=-42.0, pad_lead_ms=24.0, pad_tail_ms=26.0, fade_in_ms=10.0, fade_out_ms=12.0)
    return normalize_rms(seg, target_db=-20.0, peak_ceiling=0.88)


@dataclass
class AssembledClip:
    item: ScriptItem
    wav_path: Path
    meta_path: Path
    duration_ms: int
    track_spans: List[TrackSpan]
    events: List[DuplexEvent]
    metrics: Dict[str, Any]


def assemble_clip(
    item: ScriptItem,
    tts_audio_by_key: Dict[str, np.ndarray],
    *,
    model: str,
    wavs_dir: Path,
) -> AssembledClip:
    rng = _stable_rng(f"timeline:{item.id}")
    placements: List[Tuple[str, int, np.ndarray, ScriptStep]] = []  # (track, start_ms, audio, step)
    spans: List[TrackSpan] = []
    events: List[DuplexEvent] = []
    span_idx = 0
    ev_idx = 0

    def _next_span_id(prefix: str) -> str:
        nonlocal span_idx
        span_idx += 1
        return f"sp_{item.id.lower()}_{prefix}{span_idx:02d}"

    def _next_ev_id() -> str:
        nonlocal ev_idx
        ev_idx += 1
        return f"ev_{item.id.lower()}_bi{ev_idx:02d}"

    def _get_proc(step: ScriptStep) -> np.ndarray:
        req = _tts_req_for_step(item, step, model)
        assert req is not None
        return _process_segment_audio(item, step, tts_audio_by_key[req.cache_key()])

    def _ms(seg: np.ndarray) -> int:
        return max(1, int(round(len(seg) * 1000.0 / float(SAMPLE_RATE))))

    if item.family == "idle_wait":
        total_ms = item.target_duration_ms
        for step in item.steps:
            seg = _get_proc(step)
            dur = _ms(seg)
            start_ms = 2000 if item.id == "T15" else 3000
            end_ms = start_ms + dur
            total_ms = max(total_ms, end_ms + 3000)
            placements.append(("user", start_ms, seg, step))
            spans.append(
                TrackSpan(
                    id=_next_span_id("u"),
                    track="user",
                    kind="side_talk",
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=step.text,
                    asr_draft=step.text,
                )
            )

    elif item.family == "barge_in":
        cursor_ms = 1500
        pending_barge_in: Optional[Dict[str, int]] = None
        last_asst_truncated_end: Optional[int] = None

        for idx, step in enumerate(item.steps):
            seg = _get_proc(step)
            dur = _ms(seg)
            if step.role == "user":
                if last_asst_truncated_end is not None:
                    # User barges in 240–300 ms BEFORE assistant stops -> exact 240–300 ms overlap & stop yield!
                    overlap_ms = rng.randint(245, 295)
                    start_ms = max(1500, last_asst_truncated_end - overlap_ms)
                    end_ms = start_ms + dur
                    pending_barge_in = {
                        "u_start": start_ms,
                        "a_stop": last_asst_truncated_end,
                        "overlap_ms": last_asst_truncated_end - start_ms,
                    }
                    last_asst_truncated_end = None
                    cursor_ms = end_ms
                else:
                    start_ms = cursor_ms
                    end_ms = start_ms + dur
                    cursor_ms = end_ms
                placements.append(("user", start_ms, seg, step))
                spans.append(
                    TrackSpan(
                        id=_next_span_id("u"),
                        track="user",
                        kind="user_speech",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=step.text,
                        asr_draft=step.text,
                    )
                )
            else:
                gap_ms = rng.randint(230, 290)
                start_ms = cursor_ms + gap_ms
                end_ms = start_ms + dur
                if pending_barge_in is not None:
                    events.append(
                        DuplexEvent(
                            id=_next_ev_id(),
                            kind="barge_in",
                            time_ms=pending_barge_in["u_start"],
                            end_ms=pending_barge_in["a_stop"],
                            payload={
                                "pivot_start_ms": start_ms,
                                "overlap_ms": pending_barge_in["overlap_ms"],
                                "yield_ms": pending_barge_in["a_stop"] - pending_barge_in["u_start"],
                                "source": "minimax-magpie-synth",
                            },
                        )
                    )
                    pending_barge_in = None
                placements.append(("assistant", start_ms, seg, step))
                spans.append(
                    TrackSpan(
                        id=_next_span_id("a"),
                        track="assistant",
                        kind="speech",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=step.text,
                        asr_draft=step.text,
                    )
                )
                cursor_ms = end_ms
                if step.truncated:
                    last_asst_truncated_end = end_ms

        total_ms = cursor_ms + 2000

    elif item.family == "backchannel":
        cursor_ms = 1500
        last_user_end = 1500
        last_asst_end = 0
        for step in item.steps:
            seg = _get_proc(step)
            dur = _ms(seg)
            if step.role == "user":
                if spans:
                    gap_ms = rng.randint(330, 390)
                    start_ms = last_user_end + gap_ms
                else:
                    start_ms = cursor_ms
                end_ms = start_ms + dur
                placements.append(("user", start_ms, seg, step))
                spans.append(
                    TrackSpan(
                        id=_next_span_id("u"),
                        track="user",
                        kind="user_speech",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=step.text,
                        asr_draft=step.text,
                    )
                )
                last_user_end = end_ms
                cursor_ms = max(cursor_ms, end_ms)
            elif step.kind == "backchannel":
                # Place short backchannel cleanly inside the user breath gap after last_user_end
                start_ms = max(last_asst_end + 40, last_user_end + rng.randint(55, 85))
                end_ms = start_ms + dur
                placements.append(("assistant", start_ms, seg, step))
                spans.append(
                    TrackSpan(
                        id=_next_span_id("a"),
                        track="assistant",
                        kind="backchannel",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=step.text,
                        asr_draft=step.text,
                    )
                )
                last_asst_end = end_ms
                cursor_ms = max(cursor_ms, end_ms)
            else:
                # Final assistant summary: 250–350 ms after final user speech
                gap_ms = rng.randint(260, 340)
                start_ms = max(last_asst_end + 80, last_user_end + gap_ms)
                end_ms = start_ms + dur
                placements.append(("assistant", start_ms, seg, step))
                spans.append(
                    TrackSpan(
                        id=_next_span_id("a"),
                        track="assistant",
                        kind="speech",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=step.text,
                        asr_draft=step.text,
                    )
                )
                last_asst_end = end_ms
                cursor_ms = max(cursor_ms, end_ms)

        total_ms = cursor_ms + 2000

    elif item.family == "side_talk":
        cursor_ms = 1500
        prev_role: Optional[str] = None
        pending_pause_ms: Optional[int] = None
        for step in item.steps:
            if step.role == "pause":
                pending_pause_ms = step.pause_ms
                continue
            seg = _get_proc(step)
            dur = _ms(seg)
            if pending_pause_ms is not None:
                start_ms = cursor_ms + pending_pause_ms
                pending_pause_ms = None
            elif prev_role is None:
                start_ms = cursor_ms
            elif prev_role == "user" and step.role == "assistant":
                start_ms = cursor_ms + rng.randint(230, 290)
            elif prev_role == "assistant" and step.kind == "side_talk":
                start_ms = cursor_ms + rng.randint(550, 680)
            else:
                start_ms = cursor_ms + rng.randint(450, 600)
            end_ms = start_ms + dur
            placements.append((step.role, start_ms, seg, step))
            spans.append(
                TrackSpan(
                    id=_next_span_id("u" if step.role == "user" else "a"),
                    track=step.role,
                    kind=step.kind,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=step.text,
                    asr_draft=step.text,
                )
            )
            cursor_ms = end_ms
            prev_role = step.role

        total_ms = cursor_ms + 2000

    else:  # open_qa
        cursor_ms = 1500
        prev_role = None
        for step in item.steps:
            seg = _get_proc(step)
            dur = _ms(seg)
            if prev_role is None:
                start_ms = cursor_ms
            elif prev_role == "user" and step.role == "assistant":
                start_ms = cursor_ms + rng.randint(210, 310)
            else:
                start_ms = cursor_ms + rng.randint(450, 560)
            end_ms = start_ms + dur
            placements.append((step.role, start_ms, seg, step))
            spans.append(
                TrackSpan(
                    id=_next_span_id("u" if step.role == "user" else "a"),
                    track=step.role,
                    kind=step.kind,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=step.text,
                    asr_draft=step.text,
                )
            )
            cursor_ms = end_ms
            prev_role = step.role

        total_ms = cursor_ms + 2000

    # Render exact 24 kHz stereo tracks (L=user, R=assistant)
    total_samples = int(round(total_ms * SAMPLE_RATE / 1000.0))
    room_db = -56.0 if item.family == "idle_wait" else -58.0
    user_buf = make_pink_room_floor(total_samples, seed_key=f"room:{item.id}", target_rms_db=room_db)
    asst_buf = np.zeros(total_samples, dtype=np.float64)  # Strict digital silence outside assistant spans

    if item.family == "idle_wait":
        decorate_idle_wait_ambience(item.id, user_buf)

    for track, start_ms, seg, _ in placements:
        i0 = int(round(start_ms * SAMPLE_RATE / 1000.0))
        i1 = min(total_samples, i0 + len(seg))
        if i1 <= i0:
            continue
        if track == "user":
            user_buf[i0:i1] += seg[: i1 - i0]
        else:
            asst_buf[i0:i1] += seg[: i1 - i0]

    # Soft peak guard against any clipping
    u_peak = float(np.max(np.abs(user_buf))) if len(user_buf) else 0.0
    a_peak = float(np.max(np.abs(asst_buf))) if len(asst_buf) else 0.0
    if u_peak > 0.94:
        user_buf *= 0.94 / u_peak
        u_peak = float(np.max(np.abs(user_buf)))
    if a_peak > 0.94:
        asst_buf *= 0.94 / a_peak
        a_peak = float(np.max(np.abs(asst_buf)))

    # Verify zero assistant energy outside assistant spans (strict zero crosstalk)
    asst_mask = np.zeros(total_samples, dtype=bool)
    for sp in spans:
        if sp.track == "assistant":
            s0 = max(0, int(round(sp.start_ms * SAMPLE_RATE / 1000.0)) - 120)
            s1 = min(total_samples, int(round(sp.end_ms * SAMPLE_RATE / 1000.0)) + 120)
            asst_mask[s0:s1] = True
    outside_asst = asst_buf[~asst_mask]
    outside_asst_peak = float(np.max(np.abs(outside_asst))) if outside_asst.size > 0 else 0.0
    assert outside_asst_peak == 0.0, f"{item.id}: assistant bleed detected outside spans ({outside_asst_peak})"

    wavs_dir.mkdir(parents=True, exist_ok=True)
    wav_name = f"{item.id}_{item.family}_{item.user_voice}_lr.wav"
    wav_path = wavs_dir / wav_name
    write_wav_pcm16(wav_path, [user_buf.tolist(), asst_buf.tolist()], SAMPLE_RATE)

    metrics = {
        "duration_ms": total_ms,
        "sample_rate": SAMPLE_RATE,
        "channels": 2,
        "user_peak": round(u_peak, 4),
        "assistant_peak": round(a_peak, 4),
        "user_rms_db": rms_db(user_buf.tolist()),
        "assistant_rms_db": rms_db(asst_buf.tolist()),
        "assistant_outside_spans_peak": outside_asst_peak,
        "clipped": bool(u_peak >= 0.99 or a_peak >= 0.99),
    }

    meta_path = wav_path.with_suffix(".json")
    meta_payload = {
        "id": item.id,
        "title": item.title,
        "family": item.family,
        "locked_split": item.locked_split,
        "model": model,
        "user_voice": item.user_voice,
        "assistant_voice": item.assistant_voice,
        "user_speaker_id": f"minimax_{item.user_voice}",
        "assistant_speaker_id": f"minimax_{item.assistant_voice}",
        "cluster_id": f"minimax_batch1_{item.id}",
        "wav_path": str(wav_path),
        "metrics": metrics,
        "track_spans": [s.to_dict() for s in spans],
        "events": [e.to_dict() for e in events],
    }
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return AssembledClip(
        item=item,
        wav_path=wav_path,
        meta_path=meta_path,
        duration_ms=total_ms,
        track_spans=spans,
        events=events,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Import into duplex-corpus + QC verification
# ---------------------------------------------------------------------------


def import_and_qc_clip(
    project: StudioProject,
    assembled: AssembledClip,
    *,
    model: str,
) -> Tuple[SourceRecording, DuplexClip, Dict[str, Any]]:
    item = assembled.item
    rec_id = f"rec_mmb1_{item.id.lower()}"
    clip_id = f"clip_mmb1_{item.id.lower()}"
    base_name = f"{item.id}_{item.family}_{item.short_title}"
    slug = sanitize_slug(base_name, fallback=rec_id)

    dst_wav = project.raw_audio_dir / f"{rec_id}_{slug}.wav"
    shutil.copy2(assembled.wav_path, dst_wav)

    # Measure acoustics on user track directly from synthesized WAV
    from duplex_studio.audio import read_wav_channels_f32

    chs, sr = read_wav_channels_f32(dst_wav)
    est_floor_db, est_snr_db, est_scene = estimate_recording_acoustics(chs[0], sr)

    rec = SourceRecording(
        id=rec_id,
        name=base_name,
        channel_layout="stereo_lr",
        primary_rel_path=str(dst_wav.relative_to(project.root).as_posix()),
        acoustic_scene=est_scene,
        noise_floor_dbfs=est_floor_db,
        snr_db=est_snr_db,
        swap_channels=False,
        sample_rate=sr,
        channels=len(chs),
        duration_ms=assembled.duration_ms,
        sha256=file_sha256(dst_wav),
        cluster_id=f"minimax_batch1_{item.id}",
        user_speaker_id=f"minimax_{item.user_voice}",
        assistant_speaker_id=f"minimax_{item.assistant_voice}",
        locked_split=item.locked_split,
        notes=(
            f"minimax-magpie-synth; model={model}; script={item.id}; family={item.family}; "
            f"user_voice={item.user_voice}; assistant_voice={item.assistant_voice}"
        ),
    )
    project.save_recording(rec)

    clip = DuplexClip(
        id=clip_id,
        title=f"{item.id}｜{item.title}",
        recording_id=rec.id,
        source_start_ms=0,
        source_end_ms=assembled.duration_ms,
        leading_noise_prepend_ms=0,
        leading_noise_mode="none",
        review_status="draft",  # STRICTLY draft, never silently reviewed
        locked_split=item.locked_split,
        topic=f"mmb1_{item.id}_{sanitize_slug(item.short_title)}",
        primary_family_override=item.family,
        track_spans=assembled.track_spans,
        events=assembled.events,
        notes=f"minimax-magpie-synth; script={item.id}; family={item.family}; split={item.locked_split}",
    )
    project.save_clip(clip, actor="agent:minimax_synth", reason="minimax_batch1_import")

    qc = evaluate_clip_qc(project, clip)
    # Also dry-run smoke compilation in memory to confirm lfm3-duplex-v1 contract integrity
    if qc["passed"]:
        compile_clip_to_episode(
            project,
            clip,
            split=item.locked_split,
            codec_mode="smoke",
            enforce_qc=True,
        )
    return rec, clip, qc


# ---------------------------------------------------------------------------
# Render mobile-friendly AAC .m4a previews (70L/30R User + 30L/70R Assistant)
# ---------------------------------------------------------------------------


def render_preview_m4a(stereo_lr_wav: Path, out_m4a: Path) -> Dict[str, Any]:
    from duplex_studio.audio import read_wav_channels_f32

    chs, sr = read_wav_channels_f32(stereo_lr_wav)
    u = np.asarray(chs[0], dtype=np.float64)
    a = np.asarray(chs[1], dtype=np.float64)
    left = 0.70 * u + 0.30 * a
    right = 0.30 * u + 0.70 * a
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-9)
    if peak > 0.94:
        scale = 0.94 / peak
        left *= scale
        right *= scale

    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp_wav = Path(td) / "mix.wav"
        write_wav_pcm16(tmp_wav, [left.tolist(), right.tolist()], sr)
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(tmp_wav),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(out_m4a),
        ]
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not out_m4a.is_file():
            raise RuntimeError(f"ffmpeg m4a encode failed for {out_m4a}: {proc.stderr[-300:]}")

    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=format_name,duration,size,bit_rate:stream=codec_name,sample_rate,channels,bit_rate",
        "-of",
        "json",
        str(out_m4a),
    ]
    probe = subprocess.run(probe_cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
    if probe.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {out_m4a}: {probe.stderr}")
    info = json.loads(probe.stdout)
    stream = (info.get("streams") or [{}])[0]
    fmt = info.get("format") or {}
    return {
        "path": str(out_m4a),
        "codec": stream.get("codec_name"),
        "sample_rate": int(stream.get("sample_rate", 0)),
        "channels": int(stream.get("channels", 0)),
        "duration_s": round(float(fmt.get("duration", 0.0)), 3),
        "bit_rate_kbps": round(int(fmt.get("bit_rate", 0)) / 1000.0, 1),
        "size_bytes": int(fmt.get("size", 0)),
    }


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize and import MiniMax full-duplex batch")
    parser.add_argument("--script-md", type=Path, default=DEFAULT_SCRIPT_MD)
    parser.add_argument("--endpoint", type=str, default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N scripts (smoke test)")
    parser.add_argument("--ids", type=str, default=None, help="Comma-separated script IDs (e.g. T01,T06)")
    parser.add_argument("--skip-import", action="store_true")
    parser.add_argument("--skip-previews", action="store_true")
    args = parser.parse_args(argv)

    concurrency = max(1, min(3, int(args.concurrency)))
    all_items = parse_script_markdown(args.script_md)
    if len(all_items) != 30:
        raise RuntimeError(f"Expected 30 scripts in {args.script_md}, parsed {len(all_items)}")

    items = list(all_items)
    if args.ids:
        wanted = {x.strip().upper() for x in args.ids.split(",") if x.strip()}
        items = [it for it in items if it.id.upper() in wanted]
    if args.limit is not None:
        items = items[: max(1, int(args.limit))]

    cache_dir = args.out_dir / "tts_cache"
    wavs_dir = args.out_dir / "wavs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate all unique TTS requests across selected items
    unique_reqs: Dict[str, TtsRequest] = {}
    for item in items:
        for step in item.steps:
            req = _tts_req_for_step(item, step, args.model)
            if req is not None:
                unique_reqs[req.cache_key()] = req

    print(
        f"[synth] scripts={len(items)} unique_tts_segments={len(unique_reqs)} "
        f"concurrency={concurrency} endpoint={args.endpoint}",
        flush=True,
    )

    t0 = time.time()
    mp3_by_key: Dict[str, Path] = {}
    cache_hits = 0
    fetched = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = {
            pool.submit(fetch_tts_cached, req, endpoint=args.endpoint, cache_dir=cache_dir): key
            for key, req in unique_reqs.items()
        }
        for fut in as_completed(futs):
            key = futs[fut]
            mp3_path, was_hit = fut.result()
            mp3_by_key[key] = mp3_path
            if was_hit:
                cache_hits += 1
            else:
                fetched += 1
            done = cache_hits + fetched
            if done % 10 == 0 or done == len(unique_reqs):
                print(
                    f"[tts] {done}/{len(unique_reqs)} ready (fetched={fetched}, cached={cache_hits}, "
                    f"elapsed={time.time() - t0:.1f}s)",
                    flush=True,
                )

    # Decode all needed MP3s to 24 kHz float64
    tts_audio_by_key: Dict[str, np.ndarray] = {
        key: decode_mp3_to_f32_24k(path) for key, path in mp3_by_key.items()
    }

    project = StudioProject(args.corpus_dir) if not args.skip_import else None
    results: List[Dict[str, Any]] = []
    previews: List[Dict[str, Any]] = []

    total_blockers = 0
    total_warnings = 0

    for item in items:
        assembled = assemble_clip(item, tts_audio_by_key, model=args.model, wavs_dir=wavs_dir)
        entry: Dict[str, Any] = {
            "id": item.id,
            "title": item.title,
            "family": item.family,
            "locked_split": item.locked_split,
            "user_voice": item.user_voice,
            "assistant_voice": item.assistant_voice,
            "wav_path": str(assembled.wav_path),
            "meta_path": str(assembled.meta_path),
            "metrics": assembled.metrics,
            "span_count": len(assembled.track_spans),
            "event_count": len(assembled.events),
        }

        if project is not None:
            rec, clip, qc = import_and_qc_clip(project, assembled, model=args.model)
            entry["recording_id"] = rec.id
            entry["clip_id"] = clip.id
            entry["review_status"] = clip.review_status
            entry["qc_passed"] = bool(qc["passed"])
            entry["qc_blockers"] = qc["blockers"]
            entry["qc_warnings"] = qc["warnings"]
            entry["qc_metrics"] = qc["metrics"]
            total_blockers += len(qc["blockers"])
            total_warnings += len(qc["warnings"])

        if not args.skip_previews and item.id in PREVIEW_TARGETS:
            out_m4a = args.preview_dir / PREVIEW_TARGETS[item.id]
            pinfo = render_preview_m4a(assembled.wav_path, out_m4a)
            pinfo["id"] = item.id
            pinfo["family"] = item.family
            pinfo["locked_split"] = item.locked_split
            previews.append(pinfo)

        results.append(entry)
        qc_tag = (
            f"QC={'PASS' if entry.get('qc_passed') else 'BLOCK'} "
            f"(b={len(entry.get('qc_blockers', []))}, w={len(entry.get('qc_warnings', []))})"
            if project is not None
            else "QC=skipped"
        )
        print(
            f"[clip] {item.id} ({item.locked_split}/{item.family}) voice={item.user_voice} "
            f"dur={assembled.duration_ms/1000:.2f}s peak=(U:{assembled.metrics['user_peak']:.2f}, "
            f"A:{assembled.metrics['assistant_peak']:.2f}) {qc_tag}",
            flush=True,
        )

    manifest = {
        "model": args.model,
        "endpoint": args.endpoint,
        "script_md": str(args.script_md),
        "processed_count": len(results),
        "tts_segments_total": len(unique_reqs),
        "tts_fetched": fetched,
        "tts_cached": cache_hits,
        "total_blockers": total_blockers,
        "total_warnings": total_warnings,
        "clips": results,
        "previews": previews,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[done] clips={len(results)} blockers={total_blockers} warnings={total_warnings} "
        f"previews={len(previews)} manifest={manifest_path}",
        flush=True,
    )
    return 0 if total_blockers == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
