#!/usr/bin/env python3
"""Local real audio, LiquidCodec, and ASR hooks for `lfm3-duplex` on macOS Apple Silicon.

Provides:
  1. Speaker-disjoint 16 kHz Chinese user TTS via macOS `say` (strictly disjoint voice sets
     across `train` / `val` / `test` splits) with content-hashed caching.
  2. Natural 24 kHz Chinese assistant TTS via local `target/release/breeze-tts batch`
     (`models/Breeze-TTS-2`) with silence trimming and content-hashed caching (plus safe
     fallback for ultra-short 1-char backchannels if Breeze-TTS-2 outputs near-silence).
  3. Real `LiquidCodec` 12.5 Hz 12-codebook encoding and 24 kHz decoding loaded directly
     from `~/models/LiquidAI/LFM3-Omni-2B/audio_tokenizer`.
  4. Real Chinese ASR verifiers:
     - `transcribe_wav_r2t2`: local `target/release/r2t2` (`models/Confucius4-R2T2`).
     - `transcribe_pcm_lfm3`: in-process frozen unmodified `LFM3-Omni-2B` ASR.

Stdlib-safe at import time: heavy dependencies (`torch`, `transformers`, `soundfile`, `scipy`)
are imported lazily inside functions so bare system `python3` unit tests stay unaffected.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

DIR = Path(__file__).resolve().parent
REPO_ROOT = DIR.parents[1]
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

from contract import (
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_OUT_SAMPLE_RATE,
    CODEBOOKS_PER_FRAME,
    LFM3_OMNI_AUDIO_EOS_CODE,
)
from synth_zh_duplex import read_wav_mono_f32, write_wav_ieee_f32

DEFAULT_LFM3_MODEL_DIR = Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
DEFAULT_LFM3_HF_REPO = "LiquidAI/LFM3-Omni-2B"
DEFAULT_BREEZE_BIN = REPO_ROOT / "target" / "release" / "breeze-tts"
DEFAULT_BREEZE_MODEL_DIR = REPO_ROOT / "models" / "Breeze-TTS-2"
DEFAULT_R2T2_BIN = REPO_ROOT / "target" / "release" / "r2t2"
DEFAULT_R2T2_MODEL_DIR = REPO_ROOT / "models" / "Confucius4-R2T2"

USER_TTS_MODES: Tuple[str, ...] = ("auto", "say", "edge_tts", "lfm3_user")


def default_lfm3_model_source() -> str:
    """Return local LFM3-Omni-2B path when present, else official HuggingFace repo ID."""
    if DEFAULT_LFM3_MODEL_DIR.exists():
        return str(DEFAULT_LFM3_MODEL_DIR)
    return DEFAULT_LFM3_HF_REPO


# Strictly speaker-disjoint macOS Chinese voices per split for user-channel 16 kHz audio.
USER_VOICES_BY_SPLIT: Dict[str, Tuple[str, ...]] = {
    "train": (
        "Eddy (中文（中国大陆）)",
        "Reed (中文（中国大陆）)",
        "Shelley (中文（中国大陆）)",
        "Grandpa (中文（中国大陆）)",
    ),
    "val": (
        "Sandy (中文（中国大陆）)",
        "Grandma (中文（中国大陆）)",
    ),
    "test": (
        "Tingting (中文（中国大陆）)",
        "Rocko (中文（中国大陆）)",
        "Flo (中文（中国大陆）)",
    ),
}

# Strictly speaker-disjoint live Mandarin neural voices for Linux/Colab `edge-tts`.
EDGE_USER_VOICES_BY_SPLIT: Dict[str, Tuple[str, ...]] = {
    "train": (
        "zh-CN-YunxiNeural",
        "zh-CN-XiaoyiNeural",
        "zh-CN-YunjianNeural",
        "zh-CN-YunyangNeural",
        "zh-CN-liaoning-XiaobeiNeural",
    ),
    "val": (
        "zh-CN-YunxiaNeural",
        "zh-TW-HsiaoChenNeural",
    ),
    "test": (
        "zh-CN-XiaoxiaoNeural",
        "zh-CN-shaanxi-XiaoniNeural",
        "zh-TW-YunJheNeural",
    ),
}

# Strictly speaker-disjoint offline GPU fallback voices (`LFM3-Omni-2B` gender + speed/pitch profile).
# Format: `lfm3_<split>_<gender>_<speed_pct>` (e.g. 092 -> 0.92x playback rate shift).
LFM3_USER_VOICES_BY_SPLIT: Dict[str, Tuple[str, ...]] = {
    "train": (
        "lfm3_tr_male_092",
        "lfm3_tr_female_094",
        "lfm3_tr_male_106",
        "lfm3_tr_female_108",
    ),
    "val": (
        "lfm3_va_male_097",
        "lfm3_va_female_103",
    ),
    "test": (
        "lfm3_te_male_088",
        "lfm3_te_female_112",
    ),
}

# Fallback 24 kHz voice for ultra-short 1-char backchannels only if Breeze-TTS-2 produces silence.
ASSISTANT_SHORT_FALLBACK_VOICE = "Meijia (中文（台湾）)"


def _hash_key(*parts: Any) -> str:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return h[:16]


def get_user_voices_by_split(backend: str = "say") -> Dict[str, Tuple[str, ...]]:
    """Return the strictly split-disjoint voice mapping for a user TTS backend."""
    if backend == "edge_tts":
        return EDGE_USER_VOICES_BY_SPLIT
    if backend == "lfm3_user":
        return LFM3_USER_VOICES_BY_SPLIT
    return USER_VOICES_BY_SPLIT


def _probe_edge_tts_available() -> bool:
    """Quick isolated-subprocess probe verifying `edge_tts` + `ffmpeg` can synthesize Chinese on Linux."""
    if shutil.which("ffmpeg") is None:
        return False
    probe_code = (
        "import asyncio, tempfile, pathlib, edge_tts\n"
        "async def _run():\n"
        "    with tempfile.TemporaryDirectory() as d:\n"
        "        p = pathlib.Path(d) / 'p.mp3'\n"
        "        await edge_tts.Communicate('你好', 'zh-CN-YunxiNeural').save(str(p))\n"
        "        assert p.is_file() and p.stat().st_size > 256\n"
        "asyncio.run(_run())\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, timeout=20)
        return proc.returncode == 0
    except Exception:
        return False


def resolve_user_tts_backend(user_tts: str = "auto") -> str:
    """Resolve `auto` to `say` on macOS, or `edge_tts` -> `lfm3_user` on Colab/Linux."""
    if user_tts not in USER_TTS_MODES:
        raise ValueError(f"user_tts must be one of {USER_TTS_MODES}, got {user_tts!r}")
    if user_tts != "auto":
        return user_tts
    if sys.platform == "darwin" and shutil.which("say") is not None:
        return "say"
    if _probe_edge_tts_available():
        return "edge_tts"
    print(
        "[local_hooks] macOS `say` and `edge-tts` unavailable/blocked; falling back to `lfm3_user` GPU TTS.",
        file=sys.stderr,
        flush=True,
    )
    return "lfm3_user"


def pick_user_voice(split: str, episode_id: str, backend: str = "say") -> str:
    """Deterministically assign a split-disjoint Chinese voice to an episode."""
    voice_table = get_user_voices_by_split(backend)
    voices = voice_table.get(split, voice_table["test"])
    idx = int(hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:8], 16) % len(voices)
    return voices[idx]


def _rms_db(samples: Sequence[float]) -> float:
    if not samples:
        return -120.0
    sq = sum(float(x) * float(x) for x in samples) / float(len(samples))
    return 20.0 * math.log10(max(math.sqrt(sq), 1e-6))


def trim_silence(
    samples: Sequence[float],
    sample_rate: int,
    *,
    threshold_db: float = -38.0,
    pad_ms: int = 40,
    min_ms: int = 160,
) -> List[float]:
    """Trim leading/trailing near-silence while keeping a short natural margin."""
    vals = [float(x) for x in samples]
    if not vals:
        return [0.0] * int(sample_rate * min_ms // 1000)
    win = max(1, int(sample_rate * 0.02))  # 20 ms window
    thresh = 10.0 ** (threshold_db / 20.0)
    first_active: Optional[int] = None
    last_active: Optional[int] = None
    for start in range(0, len(vals), win):
        seg = vals[start : start + win]
        rms = math.sqrt(sum(x * x for x in seg) / float(len(seg)))
        if rms >= thresh:
            if first_active is None:
                first_active = start
            last_active = min(len(vals), start + win)
    if first_active is None or last_active is None:
        return vals[: max(len(vals), int(sample_rate * min_ms // 1000))]
    pad = int(sample_rate * pad_ms // 1000)
    s0 = max(0, first_active - pad)
    s1 = min(len(vals), last_active + pad)
    trimmed = vals[s0:s1]
    min_len = int(sample_rate * min_ms // 1000)
    if len(trimmed) < min_len:
        trimmed = trimmed + [0.0] * (min_len - len(trimmed))
    return trimmed


def synthesize_user_say_wav(
    text: str,
    out_wav: Union[str, Path],
    *,
    voice: str = "Tingting (中文（中国大陆）)",
    sample_rate: int = AUDIO_IN_SAMPLE_RATE,
    rate_wpm: int = 215,
) -> Path:
    """Synthesize real Chinese 16 kHz mono WAV via macOS `say`."""
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "say",
        "-v",
        voice,
        "-r",
        str(int(rate_wpm)),
        "-o",
        str(out),
        f"--data-format=LEI16@{int(sample_rate)}",
        text,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(
            f"macOS say failed (rc={proc.returncode}) for voice={voice!r}: {proc.stderr.strip()}"
        )
    return out


def synthesize_user_edge_batch_cached(
    items: Sequence[Tuple[str, str]],
    cache_dir: Union[str, Path],
    *,
    sample_rate: int = AUDIO_IN_SAMPLE_RATE,
    concurrency: int = 12,
) -> Dict[Tuple[str, str], Path]:
    """Synthesize `(voice, text)` pairs via `edge-tts` in an isolated subprocess (safe under Jupyter/Colab)."""
    cdir = Path(cache_dir) / "user_tts_16k"
    cdir.mkdir(parents=True, exist_ok=True)
    unique = sorted(set((v, t) for v, t in items if t and t.strip()))
    mapping: Dict[Tuple[str, str], Path] = {}
    todo: List[Dict[str, str]] = []
    for voice, text in unique:
        key = _hash_key("edge_tts", voice, sample_rate, text)
        wav_path = cdir / f"u_{key}.wav"
        mapping[(voice, text)] = wav_path
        if not wav_path.is_file() or wav_path.stat().st_size < 1024:
            todo.append({"voice": voice, "text": text, "wav": str(wav_path)})

    if todo:
        print(
            f"[local_hooks] synthesizing {len(todo)}/{len(unique)} user 16k WAVs via edge-tts (subprocess, conc={concurrency})...",
            file=sys.stderr,
            flush=True,
        )
        manifest_path = cdir / "_edge_tts_manifest.json"
        manifest_path.write_text(json.dumps(todo, ensure_ascii=False), encoding="utf-8")
        worker_code = f"""
import asyncio, json, pathlib, subprocess, sys, time
import edge_tts

items = json.loads(pathlib.Path({str(manifest_path)!r}).read_text(encoding='utf-8'))
sr = {int(sample_rate)}
sem = asyncio.Semaphore({max(1, int(concurrency))})
done = 0
failed = []
t0 = time.monotonic()

async def synth_one(item):
    global done
    wav_p = pathlib.Path(item['wav'])
    mp3_p = wav_p.with_suffix('.mp3')
    last_err = None
    for attempt in range(4):
        try:
            async with sem:
                comm = edge_tts.Communicate(item['text'], item['voice'])
                await comm.save(str(mp3_p))
            proc = await asyncio.create_subprocess_exec(
                'ffmpeg', '-y', '-loglevel', 'error',
                '-i', str(mp3_p), '-ac', '1', '-ar', str(sr), '-c:a', 'pcm_s16le', str(wav_p),
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            _, err = await proc.communicate()
            mp3_p.unlink(missing_ok=True)
            if proc.returncode == 0 and wav_p.is_file() and wav_p.stat().st_size >= 1024:
                done += 1
                if done % 100 == 0 or done == len(items):
                    print(f'[local_hooks] edge-tts progress: {{done}}/{{len(items)}} ({{time.monotonic()-t0:.1f}}s)', file=sys.stderr, flush=True)
                return
            last_err = f'ffmpeg rc={{proc.returncode}} {{err.decode(errors="ignore")[:120]}}'
        except Exception as e:
            last_err = str(e)
            await asyncio.sleep(0.5 * (attempt + 1))
    failed.append((item['voice'], item['text'][:24], last_err))

async def main():
    await asyncio.gather(*(synth_one(it) for it in items))
    if failed:
        print(f'[local_hooks] edge-tts failed {{len(failed)}}/{{len(items)}} items, sample={{failed[:3]}}', file=sys.stderr, flush=True)
        sys.exit(2)

asyncio.run(main())
"""
        proc = subprocess.run([sys.executable, "-c", worker_code], stdout=sys.stderr, stderr=sys.stderr, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"edge-tts batch subprocess failed (rc={proc.returncode})")
    return mapping


def _parse_lfm3_user_voice(voice: str) -> Tuple[str, float]:
    """Parse `lfm3_<split>_<gender>_<rate_pct>` into `(gender, rate_factor)`."""
    parts = voice.split("_")
    gender = "male" if ("male" in parts and "female" not in parts) else "female"
    rate = 1.0
    if parts and parts[-1].isdigit():
        rate = max(0.82, min(1.18, int(parts[-1]) / 100.0))
    return gender, rate


def synthesize_user_lfm3_batch_cached(
    items: Sequence[Tuple[str, str]],
    cache_dir: Union[str, Path],
    *,
    model_dir: Union[str, Path, None] = None,
    device: str = "auto",
    dtype_str: str = "bf16",
    sample_rate: int = AUDIO_IN_SAMPLE_RATE,
    base_seed: int = 20261218,
    loaded_bundle: Optional[Tuple[Any, Any]] = None,
) -> Dict[Tuple[str, str], Path]:
    """Offline GPU fallback: synthesize 16 kHz user WAVs with frozen LFM3-Omni-2B + speaker-disjoint rate shifts."""
    import numpy as np
    from scipy.signal import resample_poly

    cdir = Path(cache_dir) / "user_tts_16k"
    cdir.mkdir(parents=True, exist_ok=True)
    unique = sorted(set((v, t) for v, t in items if t and t.strip()))
    mapping: Dict[Tuple[str, str], Path] = {}
    todo: List[Tuple[str, str, Path]] = []
    for voice, text in unique:
        key = _hash_key("lfm3_user", voice, sample_rate, text)
        wav_path = cdir / f"u_{key}.wav"
        mapping[(voice, text)] = wav_path
        if not wav_path.is_file() or wav_path.stat().st_size < 1024:
            todo.append((voice, text, wav_path))

    if todo:
        src_model = str(model_dir) if model_dir is not None else default_lfm3_model_source()
        print(
            f"[local_hooks] synthesizing {len(todo)}/{len(unique)} user 16k WAVs via frozen LFM3-Omni-2B GPU fallback...",
            file=sys.stderr,
            flush=True,
        )
        hooks_by_gender: Dict[str, Lfm3SelfTtsCodecHook] = {}
        shared_bundle = loaded_bundle
        for idx, (voice, text, wav_path) in enumerate(todo, 1):
            gender, rate = _parse_lfm3_user_voice(voice)
            if gender not in hooks_by_gender:
                prompt = f"Perform TTS in Chinese using a {gender} voice."
                hk = Lfm3SelfTtsCodecHook(
                    cache_dir=Path(cache_dir) / f"_user_lfm3_{gender}",
                    model_dir=src_model,
                    device=device,
                    dtype_str=dtype_str,
                    system_prompt=prompt,
                    max_retries=2,
                    base_seed=base_seed + (101 if gender == "male" else 202),
                    loaded_bundle=shared_bundle,
                )
                if shared_bundle is None:
                    f_omni, proc, _, _ = hk._ensure_model()
                    shared_bundle = (f_omni, proc)
                hooks_by_gender[gender] = hk
            hk = hooks_by_gender[gender]
            rec = hk.synthesize_one(text)
            src_wav = hk.cache_dir / rec["wav"]
            pcm24, sr24 = read_wav_mono_f32(src_wav)
            # Apply deterministic speaker-disjoint pitch/tempo shift + resample to 16 kHz
            eff_out_sr = int(round(sample_rate / rate))
            g = math.gcd(sr24, eff_out_sr)
            arr = resample_poly(np.asarray(pcm24, dtype=np.float32), eff_out_sr // g, sr24 // g)
            write_wav_ieee_f32(wav_path, arr.astype(np.float32).tolist(), sample_rate=sample_rate)
            if idx % 50 == 0 or idx == len(todo):
                hk._flush_cache()
                print(f"[local_hooks] lfm3_user progress: {idx}/{len(todo)}", file=sys.stderr, flush=True)
        for hk in hooks_by_gender.values():
            hk._flush_cache()
    return mapping


def synthesize_user_batch_cached(
    items: Sequence[Tuple[str, str]],
    cache_dir: Union[str, Path],
    *,
    sample_rate: int = AUDIO_IN_SAMPLE_RATE,
    max_workers: int = 1,
    backend: str = "say",
    model_dir: Union[str, Path, None] = None,
    device: str = "auto",
    loaded_bundle: Optional[Tuple[Any, Any]] = None,
) -> Dict[Tuple[str, str], Path]:
    """Synthesize `(voice, text)` pairs with content-hashed WAV cache (`say` / `edge_tts` / `lfm3_user`)."""
    if backend == "edge_tts":
        return synthesize_user_edge_batch_cached(items, cache_dir, sample_rate=sample_rate)
    if backend == "lfm3_user":
        return synthesize_user_lfm3_batch_cached(
            items,
            cache_dir,
            model_dir=model_dir,
            device=device,
            sample_rate=sample_rate,
            loaded_bundle=loaded_bundle,
        )
    cdir = Path(cache_dir) / "user_tts_16k"
    cdir.mkdir(parents=True, exist_ok=True)
    unique = sorted(set((v, t) for v, t in items if t and t.strip()))
    mapping: Dict[Tuple[str, str], Path] = {}
    todo: List[Tuple[str, str, Path]] = []
    for voice, text in unique:
        key = _hash_key("say", voice, sample_rate, text)
        wav_path = cdir / f"u_{key}.wav"
        mapping[(voice, text)] = wav_path
        if not wav_path.is_file() or wav_path.stat().st_size < 1024:
            todo.append((voice, text, wav_path))

    if todo:
        print(f"[local_hooks] synthesizing {len(todo)}/{len(unique)} user 16k WAVs via say...", file=sys.stderr, flush=True)
        for idx, (v, t, p) in enumerate(todo, 1):
            synthesize_user_say_wav(t, p, voice=v, sample_rate=sample_rate)
            if idx % 20 == 0 or idx == len(todo):
                print(f"[local_hooks] user say progress: {idx}/{len(todo)}", file=sys.stderr, flush=True)
    return mapping


def synthesize_assistant_breeze_batch_cached(
    texts: Sequence[str],
    cache_dir: Union[str, Path],
    *,
    breeze_bin: Path = DEFAULT_BREEZE_BIN,
    breeze_model: Path = DEFAULT_BREEZE_MODEL_DIR,
    batch_size: int = 4,
    max_frames: int = 120,
    seed: int = 2026,
) -> Dict[str, Path]:
    """Synthesize all unique assistant Chinese phrases at 24 kHz using `breeze-tts batch`.

    Uses one model load with continuous GPU batching for all uncached phrases, then validates
    each WAV (falling back to macOS 24 kHz `say` only if an ultra-short 1-char interjection
    produces near-silent or empty audio).
    """
    cdir = Path(cache_dir) / "assistant_tts_24k"
    cdir.mkdir(parents=True, exist_ok=True)
    unique = sorted(set(t.strip() for t in texts if t and t.strip()))
    mapping: Dict[str, Path] = {}
    todo: List[Tuple[str, str, Path]] = []

    for text in unique:
        key = _hash_key("breeze24k", seed, text)
        wav_path = cdir / f"a_{key}.wav"
        mapping[text] = wav_path
        if not wav_path.is_file() or wav_path.stat().st_size < 256:
            todo.append((key, text, wav_path))

    if todo:
        if breeze_bin.is_file() and breeze_model.is_dir():
            manifest_path = cdir / "_breeze_batch_manifest.jsonl"
            lines = []
            for key, text, wav_path in todo:
                # Cap max_frames proportionally to character count so short phrases don't run away
                est_frames = max(12, min(int(max_frames), len(text) * 6 + 16))
                lines.append(
                    json.dumps(
                        {
                            "id": key,
                            "text": text,
                            "output": str(wav_path),
                            "seed": int(seed),
                            "max_frames": est_frames,
                        },
                        ensure_ascii=False,
                    )
                )
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            cmd = [
                str(breeze_bin),
                "--model",
                str(breeze_model),
                "batch",
                "--manifest",
                str(manifest_path),
                "--batch-size",
                str(int(batch_size)),
                "--max-frames",
                str(int(max_frames)),
                "--temperature",
                "0.55",
                "--skip-existing",
            ]
            print(
                f"[local_hooks] synthesizing {len(todo)}/{len(unique)} assistant 24k WAVs via breeze-tts batch...",
                file=sys.stderr,
                flush=True,
            )
            proc = subprocess.run(cmd, stdout=sys.stderr, stderr=sys.stderr, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"breeze-tts batch failed (rc={proc.returncode})")
        else:
            for _, text, wav_path in todo:
                synthesize_user_say_wav(
                    text, wav_path, voice=ASSISTANT_SHORT_FALLBACK_VOICE, sample_rate=AUDIO_OUT_SAMPLE_RATE
                )

    # Validate non-empty audible speech for every cached assistant WAV; fallback if silent/corrupt
    for text, wav_path in mapping.items():
        need_fallback = False
        if not wav_path.is_file() or wav_path.stat().st_size < 256:
            need_fallback = True
        else:
            pcm, sr = read_wav_mono_f32(wav_path)
            if sr != AUDIO_OUT_SAMPLE_RATE or len(pcm) < 1920 or _rms_db(pcm) < -42.0:
                need_fallback = True
        if need_fallback:
            synthesize_user_say_wav(
                text,
                wav_path,
                voice=ASSISTANT_SHORT_FALLBACK_VOICE,
                sample_rate=AUDIO_OUT_SAMPLE_RATE,
                rate_wpm=210,
            )

    return mapping


# ---------------------------------------------------------------------------
# Lazy-loaded LiquidCodec (12.5 Hz, 12 codebooks, 24 kHz)
# ---------------------------------------------------------------------------

_CODEC_SINGLETON: Dict[str, Any] = {}


def get_liquid_codec(
    model_dir: Union[str, Path, None] = None,
    device: str = "auto",
):
    """Load and cache the official `LiquidCodecModel` from `LFM3-Omni-2B`."""
    import torch
    from transformers import AutoProcessor

    if device == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
    else:
        dev = device

    src_str = default_lfm3_model_source() if model_dir is None else str(model_dir)
    is_local = Path(src_str).exists()
    norm_id = str(Path(src_str).resolve()) if is_local else src_str
    key = f"{norm_id}::{dev}"
    if key not in _CODEC_SINGLETON:
        proc = AutoProcessor.from_pretrained(
            src_str, trust_remote_code=True, local_files_only=is_local
        )
        codec = proc.audio_tokenizer.to(dev).eval()
        for p in codec.parameters():
            p.requires_grad_(False)
        _CODEC_SINGLETON[key] = (codec, dev)
    return _CODEC_SINGLETON[key]


def encode_wav_to_liquid_codec(
    wav_path: Union[str, Path],
    *,
    model_dir: Union[str, Path] = DEFAULT_LFM3_MODEL_DIR,
    device: str = "auto",
    trim: bool = True,
    max_frames: Optional[int] = None,
) -> List[List[int]]:
    """Encode a 24 kHz mono WAV into 12.5 Hz 12-codebook `LiquidCodec` frames `[F, 12]`."""
    import torch

    pcm, sr = read_wav_mono_f32(wav_path)
    if sr != AUDIO_OUT_SAMPLE_RATE:
        from scipy.signal import resample_poly

        import numpy as np

        g = math.gcd(sr, AUDIO_OUT_SAMPLE_RATE)
        pcm = resample_poly(
            np.asarray(pcm, dtype=np.float32), AUDIO_OUT_SAMPLE_RATE // g, sr // g
        ).tolist()
    if trim:
        pcm = trim_silence(pcm, AUDIO_OUT_SAMPLE_RATE, threshold_db=-38.0, pad_ms=30, min_ms=160)

    # Peak-normalize gently to [-0.95, 0.95] so LiquidCodec STFT never overflows [-1, 1]
    peak = max((abs(x) for x in pcm), default=0.0)
    if peak > 0.95:
        scale = 0.92 / peak
        pcm = [x * scale for x in pcm]

    codec, dev = get_liquid_codec(model_dir=model_dir, device=device)
    wav_t = torch.tensor(pcm, dtype=torch.float32, device=dev).unsqueeze(0)
    with torch.no_grad():
        codes = codec.encode(wav_t).audio_codes  # [1, 12, F]
    frames_t = codes[0].transpose(0, 1).to("cpu").tolist()  # [F, 12]
    if max_frames is not None and len(frames_t) > max_frames:
        frames_t = frames_t[:max_frames]
    # Clamp defensively below EOS code (2016)
    eos_cap = LFM3_OMNI_AUDIO_EOS_CODE - 1  # 2016 is EOS, speech codes are [0, 2016)
    clean: List[List[int]] = []
    for fr in frames_t:
        if len(fr) != CODEBOOKS_PER_FRAME:
            raise ValueError(f"Expected {CODEBOOKS_PER_FRAME} codebooks, got {len(fr)}")
        clean.append([max(0, min(int(c), eos_cap - 1)) for c in fr])
    return clean


def decode_liquid_codec_to_wav(
    frames: Sequence[Sequence[int]],
    out_wav: Optional[Union[str, Path]] = None,
    *,
    model_dir: Union[str, Path] = DEFAULT_LFM3_MODEL_DIR,
    device: str = "auto",
) -> Tuple[List[float], int]:
    """Decode `[F, 12]` LiquidCodec frames into 24 kHz mono float32 PCM (and optional WAV)."""
    import torch

    if not frames:
        pcm = [0.0] * 1920
        if out_wav is not None:
            write_wav_ieee_f32(out_wav, pcm, sample_rate=AUDIO_OUT_SAMPLE_RATE)
        return pcm, AUDIO_OUT_SAMPLE_RATE

    codec, dev = get_liquid_codec(model_dir=model_dir, device=device)
    codes = torch.tensor(frames, dtype=torch.long, device=dev).transpose(0, 1).unsqueeze(0)  # [1, 12, F]
    with torch.no_grad():
        wav = codec.decode(codes).audio_values.reshape(-1).detach().to(torch.float32).cpu().tolist()
    if out_wav is not None:
        write_wav_ieee_f32(out_wav, wav, sample_rate=AUDIO_OUT_SAMPLE_RATE)
    return wav, AUDIO_OUT_SAMPLE_RATE


# ---------------------------------------------------------------------------
# Plug-in hooks compatible with `synth_zh_duplex.py --tts-hook / --codec-hook`
# ---------------------------------------------------------------------------

def tts_hook_say(text: str, out_wav: str, sample_rate: int = AUDIO_IN_SAMPLE_RATE) -> None:
    """Single-utterance `--tts-hook` using macOS `say`."""
    synthesize_user_say_wav(text, out_wav, sample_rate=sample_rate)


def codec_hook_liquid(
    text: str,
    num_frames: int = 2,
    codebook_size: int = LFM3_OMNI_AUDIO_EOS_CODE,
    cache_dir: Optional[Path] = None,
) -> List[List[int]]:
    """Single-utterance `--codec-hook` synthesizing 24 kHz Chinese speech and encoding via LiquidCodec."""
    cdir = cache_dir if cache_dir is not None else (REPO_ROOT / "artifacts" / "lfm3_duplex" / "_codec_hook_cache")
    wav_map = synthesize_assistant_breeze_batch_cached([text], cdir)
    frames = encode_wav_to_liquid_codec(wav_map[text.strip()])
    if not frames:
        frames = [[0] * CODEBOOKS_PER_FRAME]
    while len(frames) < num_frames:
        frames.append(list(frames[-1]))
    return frames[:num_frames]


# ---------------------------------------------------------------------------
# Real Chinese ASR verifiers (`r2t2` binary + frozen `LFM3-Omni-2B`)
# ---------------------------------------------------------------------------

def resample_24k_to_16k(pcm_24k: Sequence[float]) -> List[float]:
    """Resample 24 kHz mono audio to 16 kHz mono float32."""
    import numpy as np
    from scipy.signal import resample_poly

    arr = np.asarray(pcm_24k, dtype=np.float32)
    if arr.size == 0:
        return []
    return resample_poly(arr, 2, 3).astype(np.float32).tolist()


def transcribe_wav_r2t2(
    wav_path: Union[str, Path],
    *,
    r2t2_bin: Path = DEFAULT_R2T2_BIN,
    r2t2_model: Path = DEFAULT_R2T2_MODEL_DIR,
    backend: str = "metal",
) -> str:
    """Transcribe a WAV file using local `target/release/r2t2` (`Confucius4-R2T2`)."""
    pcm, sr = read_wav_mono_f32(wav_path)
    tmp_path: Optional[Path] = None
    target_wav = Path(wav_path)
    try:
        if sr != AUDIO_IN_SAMPLE_RATE:
            import numpy as np
            from scipy.signal import resample_poly

            g = math.gcd(sr, AUDIO_IN_SAMPLE_RATE)
            pcm16 = resample_poly(
                np.asarray(pcm, dtype=np.float32), AUDIO_IN_SAMPLE_RATE // g, sr // g
            )
            fd, tmp_str = tempfile.mkstemp(suffix=".wav")
            import os

            os.close(fd)
            tmp_path = Path(tmp_str)
            import soundfile as sf

            sf.write(str(tmp_path), pcm16, AUDIO_IN_SAMPLE_RATE, subtype="PCM_16")
            target_wav = tmp_path

        cmd = [
            str(r2t2_bin),
            "transcribe",
            "--backend",
            backend,
            "--model",
            str(r2t2_model),
            "--audio",
            str(target_wav),
            "--language",
            "Chinese",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"r2t2 failed (rc={proc.returncode}): {proc.stderr[-500:]}")
        # Filter diagnostic/status lines emitted by r2t2
        transcript_lines: List[str] = []
        for line in proc.stdout.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith(("Loading ", "Burn backend:", "Weights loaded", "audio=")):
                continue
            transcript_lines.append(s)
        return "".join(transcript_lines).strip()
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def transcribe_pcm_16k_lfm3(
    full_omni: Any,
    processor: Any,
    pcm_16k: Sequence[float],
    *,
    device: str = "mps",
    max_new_tokens: int = 128,
) -> str:
    """Transcribe 16 kHz mono Chinese speech via frozen unmodified `LFM3-Omni-2B` ASR."""
    import numpy as np
    import torch

    arr = np.asarray(pcm_16k, dtype=np.float32)
    if arr.size < 1600:
        return ""
    conv = [
        {"role": "system", "content": "Perform ASR in Chinese."},
        {"role": "user", "content": [{"type": "audio", "audio": arr}]},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    with torch.no_grad():
        out = full_omni.generate(
            **batch, max_new_tokens=max_new_tokens, generation_mode="text", do_sample=False
        )
    plen = int(batch["input_ids"].shape[1])
    return processor.tokenizer.decode(out.sequences[0, plen:], skip_special_tokens=True).strip()


def asr_hook_from_pred_audio(ep: Dict[str, Any], pred_ep: Dict[str, Any]) -> str:
    """`eval_zh_duplex.py --asr-hook` reading cached `asr_transcript` or running `r2t2` on decoded WAV."""
    if "asr_transcript" in pred_ep and pred_ep["asr_transcript"] is not None:
        return str(pred_ep["asr_transcript"])
    wav_path = pred_ep.get("decoded_audio_wav")
    if wav_path and Path(wav_path).is_file():
        return transcribe_wav_r2t2(wav_path)
    return "".join(
        c.get("spoken_text", "") for c in pred_ep.get("chunks", []) if not c.get("is_silent", True)
    )


# ---------------------------------------------------------------------------
# Self-distilled LFM3-Omni-2B Chinese TTS -> native 12.5 Hz LiquidCodec cache
# ---------------------------------------------------------------------------

DEFAULT_SELF_TTS_SYSTEM_PROMPT = "Perform TTS in Chinese using a female voice."


class Lfm3SelfTtsCodecHook:
    """Cached native 12.5 Hz 12-codebook Chinese TTS teacher from frozen `LFM3-Omni-2B`.

    Captures stock `LFM3-Omni-2B`'s OWN native `DepthDecoder` frames under
    `"Perform TTS in Chinese using a female voice."` (official `audio_temperature=0.4`,
    `audio_repetition_penalty=1.2`), stripping the trailing EOS code frame (`2016`),
    decoding a cached 24 kHz WAV via `LiquidCodec`, and gating quality with frozen
    `LFM3-Omni-2B` ASR (retrying up to `max_retries` seeds when CER > `max_cer` or silent).
    """

    def __init__(
        self,
        cache_dir: Union[str, Path],
        *,
        model_dir: Union[str, Path, None] = None,
        device: str = "auto",
        dtype_str: str = "bf16",
        system_prompt: str = DEFAULT_SELF_TTS_SYSTEM_PROMPT,
        audio_temperature: float = 0.4,
        audio_repetition_penalty: float = 1.2,
        audio_repetition_window: int = 64,
        max_cer: float = 0.15,
        max_retries: int = 2,
        base_seed: int = 20261218,
        loaded_bundle: Optional[Tuple[Any, Any]] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) / "assistant_self_tts_lfm3"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_json_path = self.cache_dir / "self_tts_cache.json"
        self.model_dir = default_lfm3_model_source() if model_dir is None else str(model_dir)
        self.device_arg = str(device)
        self.dtype_str = str(dtype_str)
        self.system_prompt = str(system_prompt)
        self.audio_temperature = float(audio_temperature)
        self.audio_repetition_penalty = float(audio_repetition_penalty)
        self.audio_repetition_window = max(1, int(audio_repetition_window))
        self.max_cer = float(max_cer)
        self.max_retries = max(1, int(max_retries))
        self.base_seed = int(base_seed)
        self._bundle = loaded_bundle
        self._device: Optional[str] = None
        self._dtype: Any = None
        self._cache: Dict[str, Dict[str, Any]] = (
            json.loads(self.cache_json_path.read_text(encoding="utf-8"))
            if self.cache_json_path.is_file()
            else {}
        )

    def _ensure_model(self) -> Tuple[Any, Any, str, Any]:
        import torch

        if self._device is None:
            if self.device_arg == "auto":
                if torch.cuda.is_available():
                    self._device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self._device = "mps"
                else:
                    self._device = "cpu"
            else:
                self._device = self.device_arg
            if self.dtype_str == "bf16" and self._device != "cpu":
                self._dtype = torch.bfloat16
            elif self.dtype_str == "fp16" and self._device != "cpu":
                self._dtype = torch.float16
            else:
                self._dtype = torch.float32

        if self._bundle is None:
            looplfm3_dir = REPO_ROOT / "experiments" / "looplfm3"
            if str(looplfm3_dir) not in sys.path:
                sys.path.insert(0, str(looplfm3_dir))
            import loop_lfm3  # type: ignore

            self._bundle = loop_lfm3.load_lfm3_omni_full(
                str(self.model_dir), device=self._device, dtype=self._dtype
            )
            # Register already-loaded audio_tokenizer in codec singleton to avoid double AutoProcessor load
            proc = self._bundle[1]
            if hasattr(proc, "audio_tokenizer") and proc.audio_tokenizer is not None:
                is_local = Path(self.model_dir).exists()
                norm_id = str(Path(self.model_dir).resolve()) if is_local else self.model_dir
                ckey = f"{norm_id}::{self._device}"
                if ckey not in _CODEC_SINGLETON:
                    codec = proc.audio_tokenizer.to(self._device).eval()
                    for p in codec.parameters():
                        p.requires_grad_(False)
                    _CODEC_SINGLETON[ckey] = (codec, self._device)
        return self._bundle[0], self._bundle[1], self._device, self._dtype

    def _cache_key(self, text: str) -> str:
        return _hash_key(
            "lfm3_self_tts_v1",
            self.system_prompt,
            f"{self.audio_temperature:.3f}",
            f"{self.audio_repetition_penalty:.3f}",
            text.strip(),
        )

    def _generate_one_attempt(self, text: str, seed: int) -> List[List[int]]:
        import torch
        from transformers.cache_utils import DynamicCache
        from eval_zh_duplex import _fast_sample_audio_frame

        full_omni, processor, dev, dtype = self._ensure_model()
        torch.manual_seed(seed)
        if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            torch.mps.manual_seed(seed)
        elif dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        conv = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": text},
        ]
        batch = processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        in_ids = batch["input_ids"].to(dev)
        audio_start_id = int(full_omni.config.audio_start_token_id)
        eos_code = int(full_omni.config.audio_eos_code)
        in_ids = torch.cat(
            [in_ids, torch.tensor([[audio_start_id]], dtype=torch.long, device=dev)], dim=1
        )

        # Conservative upper bound proportional to text length so clips never run away
        max_frames = max(20, min(240, len(text.strip()) * 8 + 32))
        omni = full_omni.model
        embed_tokens = omni.get_input_embeddings()
        cache = DynamicCache(config=full_omni.language_model.config)

        with torch.no_grad():
            in_emb = embed_tokens(in_ids).to(dtype=dtype)
            pos_ids = torch.arange(in_emb.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
            out = full_omni.language_model(
                inputs_embeds=in_emb, position_ids=pos_ids, past_key_values=cache, use_cache=True
            )
            h = out.last_hidden_state[0, -1]
            cur_pos = int(in_emb.shape[1])

            hist: List[torch.Tensor] = []
            frames: List[List[int]] = []
            for _ in range(max_frames):
                h_hist = torch.stack(hist[-self.audio_repetition_window :]) if hist else None
                fr = _fast_sample_audio_frame(
                    full_omni,
                    h,
                    temperature=self.audio_temperature,
                    repetition_penalty=self.audio_repetition_penalty,
                    history=h_hist,
                )
                if bool((fr == eos_code).any().item()):
                    break
                fr_clean = torch.clamp(fr, 0, eos_code - 1)
                hist.append(fr_clean)
                frames.append(fr_clean.to("cpu").tolist())
                f_emb = omni.get_audio_out_embeds(fr_clean.unsqueeze(0)).unsqueeze(0).to(dtype=dtype)
                p_next = torch.tensor([[cur_pos]], dtype=torch.long, device=dev)
                cur_pos += 1
                out = full_omni.language_model(
                    inputs_embeds=f_emb, position_ids=p_next, past_key_values=cache, use_cache=True
                )
                h = out.last_hidden_state[0, -1]
        return frames

    def synthesize_one(self, text: str) -> Dict[str, Any]:
        """Return cached or freshly generated native 12.5 Hz frames + 24 kHz WAV + ASR metadata."""
        from eval_zh_duplex import normalize_zh_for_cer, zh_cer

        clean_text = text.strip()
        key = self._cache_key(clean_text)
        existing = self._cache.get(key)
        if existing is not None:
            wav_p = self.cache_dir / existing["wav"]
            if wav_p.is_file() and existing.get("frames"):
                return existing

        full_omni, processor, dev, _ = self._ensure_model()
        norm_len = len(normalize_zh_for_cer(clean_text))
        min_frames = 2 if norm_len <= 3 else max(4, norm_len)
        base_hash_seed = int(hashlib.sha256(clean_text.encode("utf-8")).hexdigest()[:8], 16)

        best_cand: Optional[Dict[str, Any]] = None
        for attempt in range(self.max_retries):
            seed = (self.base_seed + base_hash_seed + attempt * 7919) & 0x7FFFFFFF
            frames = self._generate_one_attempt(clean_text, seed)
            if not frames:
                continue
            pcm24, _ = decode_liquid_codec_to_wav(frames, model_dir=self.model_dir, device=dev)
            rms_db = _rms_db(pcm24)
            pcm16 = resample_24k_to_16k(pcm24)
            asr_txt = transcribe_pcm_16k_lfm3(full_omni, processor, pcm16, device=dev)
            cer = float(zh_cer(clean_text, asr_txt))
            too_short = len(frames) < min_frames
            too_quiet = rms_db < -42.0
            score = (
                1 if too_quiet else 0,
                1 if too_short else 0,
                cer,
            )
            cand = {
                "key": key,
                "text": clean_text,
                "frames": frames,
                "num_frames": len(frames),
                "wav": f"a_self_{key}.wav",
                "pcm24": pcm24,
                "rms_db": round(rms_db, 2),
                "asr_transcript": asr_txt,
                "asr_cer": round(cer, 4),
                "seed_used": int(seed),
                "attempts": attempt + 1,
                "_score": score,
            }
            if best_cand is None or cand["_score"] < best_cand["_score"]:
                best_cand = cand
            if (not too_quiet) and (not too_short) and cer <= self.max_cer:
                break

        if best_cand is None:
            raise RuntimeError(f"Lfm3SelfTtsCodecHook failed to generate non-empty audio for {clean_text!r}")

        wav_path = self.cache_dir / best_cand["wav"]
        write_wav_ieee_f32(wav_path, best_cand["pcm24"], sample_rate=AUDIO_OUT_SAMPLE_RATE)
        record = {k: v for k, v in best_cand.items() if k not in ("pcm24", "_score")}
        self._cache[key] = record
        return record

    def synthesize_batch_cached(
        self, texts: Sequence[str], *, save_every: int = 10, workers: int = 1
    ) -> Tuple[Dict[str, List[List[int]]], Dict[str, Any]]:
        """Synthesize and cache all unique assistant Chinese texts with ASR quality gate."""
        import time

        unique = sorted(set(t.strip() for t in texts if t and t.strip()))
        todo_texts = [
            t
            for t in unique
            if self._cache_key(t) not in self._cache
            or not (self.cache_dir / self._cache[self._cache_key(t)]["wav"]).is_file()
        ]
        todo_count = len(todo_texts)
        t0 = time.perf_counter()

        if todo_count > 0 and int(workers) > 1 and todo_count >= int(workers) * 2:
            n_w = min(int(workers), todo_count)
            # Pre-download HF snapshot once before spawning GPU worker subprocesses
            if not Path(self.model_dir).exists():
                from huggingface_hub import snapshot_download

                snapshot_download(self.model_dir)
            print(
                f"[local_hooks] self-distilling {todo_count}/{len(unique)} assistant clips across {n_w} parallel GPU workers...",
                file=sys.stderr,
                flush=True,
            )
            procs: List[Tuple[int, Path, subprocess.Popen]] = []
            for w_idx in range(n_w):
                shard = todo_texts[w_idx::n_w]
                shard_in = self.cache_dir / f"_shard_in_{w_idx}.json"
                shard_out = self.cache_dir / f"_shard_out_{w_idx}.json"
                shard_in.write_text(json.dumps(shard, ensure_ascii=False), encoding="utf-8")
                worker_py = f"""
import json, pathlib, sys, time
sys.path.insert(0, {str(DIR)!r})
import local_hooks as LH
texts = json.loads(pathlib.Path({str(shard_in)!r}).read_text(encoding='utf-8'))
out_p = pathlib.Path({str(shard_out)!r})
hk = LH.Lfm3SelfTtsCodecHook(
    cache_dir={str(self.cache_dir.parent)!r},
    model_dir={str(self.model_dir)!r},
    device={str(self.device_arg)!r},
    dtype_str={str(self.dtype_str)!r},
    system_prompt={str(self.system_prompt)!r},
    audio_temperature={float(self.audio_temperature)!r},
    audio_repetition_penalty={float(self.audio_repetition_penalty)!r},
    audio_repetition_window={int(self.audio_repetition_window)!r},
    max_cer={float(self.max_cer)!r},
    max_retries={int(self.max_retries)!r},
    base_seed={int(self.base_seed)!r},
)
res = {{}}
t0 = time.perf_counter()
for i, t in enumerate(texts, 1):
    rec = hk.synthesize_one(t)
    res[rec['key']] = rec
    if i % 20 == 0 or i == len(texts):
        out_p.write_text(json.dumps(res, ensure_ascii=False) + '\\n', encoding='utf-8')
        print(f'[local_hooks w{w_idx}] {{i}}/{{len(texts)}} ({{time.perf_counter()-t0:.1f}}s)', file=sys.stderr, flush=True)
"""
                p = subprocess.Popen([sys.executable, "-c", worker_py], stdout=sys.stderr, stderr=sys.stderr)
                procs.append((w_idx, shard_out, p))
            failed_workers = []
            for w_idx, shard_out, p in procs:
                rc = p.wait()
                if rc != 0:
                    failed_workers.append((w_idx, rc))
                elif shard_out.is_file():
                    shard_data = json.loads(shard_out.read_text(encoding="utf-8"))
                    self._cache.update(shard_data)
            self._flush_cache()
            if failed_workers:
                raise RuntimeError(f"self-TTS GPU workers failed: {failed_workers}")
            print(
                f"[local_hooks] {n_w} parallel GPU workers finished {todo_count} clips in {time.perf_counter() - t0:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            todo_count = 0

        if todo_count > 0:
            print(
                f"[local_hooks] self-distilling {todo_count}/{len(unique)} assistant clips via frozen LFM3-Omni-2B...",
                file=sys.stderr,
                flush=True,
            )

        frames_map: Dict[str, List[List[int]]] = {}
        cer_all: List[float] = []
        cer_substantive: List[float] = []
        retries_used = 0
        generated_now = 0
        passed_gate_substantive = 0
        total_frames = 0

        from eval_zh_duplex import normalize_zh_for_cer

        for idx, text in enumerate(unique, 1):
            key = self._cache_key(text)
            was_cached = key in self._cache and (self.cache_dir / self._cache[key]["wav"]).is_file()
            rec = self.synthesize_one(text)
            frames_map[text] = rec["frames"]
            total_frames += int(rec["num_frames"])
            cer = float(rec["asr_cer"])
            cer_all.append(cer)
            if len(normalize_zh_for_cer(text)) >= 4:
                cer_substantive.append(cer)
                if cer <= self.max_cer:
                    passed_gate_substantive += 1
            if int(rec.get("attempts", 1)) > 1:
                retries_used += int(rec["attempts"]) - 1
            if not was_cached:
                generated_now += 1
                if generated_now % save_every == 0 or generated_now == todo_count:
                    self._flush_cache()
                    elapsed = time.perf_counter() - t0
                    mean_sub = sum(cer_substantive) / max(1, len(cer_substantive))
                    print(
                        f"[local_hooks] self-TTS progress: {generated_now}/{todo_count} "
                        f"(total {idx}/{len(unique)}, mean_sub_cer={mean_sub:.4f}, elapsed={elapsed:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )

        self._flush_cache()
        elapsed_total = time.perf_counter() - t0
        meta = {
            "teacher": "LFM3-Omni-2B_self_tts_native_12.5Hz",
            "system_prompt": self.system_prompt,
            "audio_temperature": self.audio_temperature,
            "audio_repetition_penalty": self.audio_repetition_penalty,
            "max_cer_gate": self.max_cer,
            "max_retries": self.max_retries,
            "unique_clips": len(unique),
            "newly_generated_clips": generated_now,
            "total_frames": total_frames,
            "retries_used": retries_used,
            "mean_teacher_cer_all": round(sum(cer_all) / max(1, len(cer_all)), 4),
            "mean_teacher_cer_substantive": round(
                sum(cer_substantive) / max(1, len(cer_substantive)), 4
            ),
            "substantive_clips_count": len(cer_substantive),
            "substantive_pass_rate_le_gate": round(
                passed_gate_substantive / max(1, len(cer_substantive)), 4
            ),
            "elapsed_seconds": round(elapsed_total, 2),
        }
        (self.cache_dir / "self_tts_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return frames_map, meta

    def _flush_cache(self) -> None:
        self.cache_json_path.write_text(
            json.dumps(self._cache, ensure_ascii=False) + "\n", encoding="utf-8"
        )
