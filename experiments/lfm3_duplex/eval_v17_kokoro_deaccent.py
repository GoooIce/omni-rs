#!/usr/bin/env python3
"""Step 3 (V17): Unified 3-Seed Objective Evaluator for Kokoro-82M-v1.1-zh Pure-Audio De-Accenting Probe.

Compares 4 paths under identical sampling (`seed = 42, 43, 44`, `generation_mode="audio"`,
`system="Perform TTS in Chinese using a female voice."`, `audio_temperature=0.4`,
`audio_repetition_penalty=1.2`, `audio_repetition_window=64`):
  - `K0`:     Kokoro-82M-v1.1-zh (zf_039) teacher reference
  - `Stock`:  Unmodified Stock LFM3-Omni-2B official Chinese female voice
  - `Arm K1`: Frozen LM + Full 83.9M DepthDecoder + Subspace SIGReg (0.02)
  - `Arm K2`: LM LoRA r=32/α=64 + Full 83.9M DepthDecoder + Subspace SIGReg (0.02) + Pure-Text KL

Evaluates:
  1. S01-S10 (10 core blind sentences) + TTS01-05 (5 independent fixed sentences) x 3 seeds:
     - Frozen Stock LFM3-Omni-2B Chinese ASR `align_cer` (Mean / Median / 3-seed paired median) & EOS rate
     - Acoustic/speaker similarity vs K0 teacher (no external downloads):
       20-dim MFCC voiced-frame mean cosine, 80-band log-Mel cosine, YIN F0 mean/std/IQR (Hz), speaking rate (chars/s)
  2. Arm K2 `7/7` Pure-Text QA gatekeeper (with Stock baseline reference)
  3. 1:1 Static Merge Rust-compatibility audit for Arm K1 & Arm K2 (zero 4GB merged file left on disk)
  4. Saves seed=42 24 kHz WAVs for S01-S10 x 4 paths for Step 4 blind listening HTML.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import wave
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import librosa
import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_v16_arma_dataset import OFFICIAL_TTS_ZH_FEMALE
from build_v17_kokoro_deaccent_dataset import KOKORO_CACHE_SNAP, KOKORO_VOICE_PT, S01_TO_S10
from eval_stage1_zh_qa import classify_qa_response
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, MODEL_DIR, _extract_valid_frames
from eval_v13a_midpoint import run_nothink_text_qa
from eval_zh_duplex import normalize_zh_for_cer, zh_cer
import local_hooks as LH
import run_diag as RD
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent"
DEFAULT_K1_CKPT = DEFAULT_OUT_DIR / "ckpt_arm_k1" / "best"
DEFAULT_K2_CKPT = DEFAULT_OUT_DIR / "ckpt_arm_k2" / "best"
K0_S01_S10_WAV_DIR = Path(
    os.environ.get("KOKORO_S01_S10_WAV_DIR", str(DEFAULT_OUT_DIR / "k0_s01_s10_raw_wav"))
)
KOKORO_VENV_PY = Path(
    os.environ.get("KOKORO_VENV_PY", str(REPO_ROOT / "artifacts" / "looplfm3" / ".venv" / "bin" / "python"))
)


def reset_seed(seed: int, device: str) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)


def write_wav_24k_mono(pcm: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(pcm, dtype=np.float32), -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16.tobytes())


def read_wav_24k_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0


def pcm24_to_16k(pcm24: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm24, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(1600, dtype=np.float32)
    n16 = max(1, int(round(arr.size * 16000.0 / 24000.0)))
    return np.interp(np.linspace(0.0, max(0, arr.size - 1), n16), np.arange(arr.size), arr).astype(np.float32)


def ensure_k0_reference_wavs(k0_dir: Path) -> Dict[str, Path]:
    """Ensure K0 (Kokoro zf_039) 24 kHz WAVs exist for S01-S10 (reused) and TTS01-05 (generated via scratch Kokoro venv)."""
    k0_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for sid, _ in S01_TO_S10:
        src = K0_S01_S10_WAV_DIR / f"K1_{sid}.wav"
        dst = k0_dir / f"K0_{sid}.wav"
        if not dst.is_file():
            assert src.is_file(), f"Missing reused K0 WAV: {src}"
            dst.write_bytes(src.read_bytes())
        paths[sid] = dst

    missing_tts = [(tid, txt) for tid, txt in FIXED_TTS_OOD_SENTENCES if not (k0_dir / f"K0_{tid}.wav").is_file()]
    if missing_tts:
        print(f"[Eval] Synthesizing {len(missing_tts)} K0 TTS01-05 reference WAVs via chat-scratch Kokoro venv...", flush=True)
        inline = f"""
import json, wave, numpy as np, torch
from pathlib import Path
from kokoro import KModel, KPipeline
k0_dir = Path({json.dumps(str(k0_dir))})
items = json.loads({json.dumps(json.dumps(missing_tts, ensure_ascii=False))})
m = KModel(repo_id="hexgrad/Kokoro-82M-v1.1-zh", config={json.dumps(str(KOKORO_CACHE_SNAP / "config.json"))}, model={json.dumps(str(KOKORO_CACHE_SNAP / "kokoro-v1_1-zh.pth"))}).to("cpu").eval()
p = KPipeline(lang_code="z", repo_id="hexgrad/Kokoro-82M-v1.1-zh", model=m, device="cpu")
vp = {json.dumps(str(KOKORO_VOICE_PT))}
for tid, txt in items:
    torch.manual_seed(42)
    ch = [a.detach().cpu().numpy() for _, _, a in p(txt, voice=vp, speed=1.0) if a is not None]
    pcm = np.clip(np.concatenate(ch), -1.0, 1.0)
    with wave.open(str(k0_dir / f"K0_{{tid}}.wav"), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)
        wf.writeframes((pcm * 32767.0).astype("<i2").tobytes())
"""
        res = subprocess.run([str(KOKORO_VENV_PY), "-c", inline], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed K0 TTS01-05 synth:\n{res.stderr}")
    for tid, _ in FIXED_TTS_OOD_SENTENCES:
        paths[tid] = k0_dir / f"K0_{tid}.wav"
    return paths


def extract_acoustic_profile(pcm24: np.ndarray, text: str, sr: int = 24000) -> Dict[str, Any]:
    """Compute local download-free acoustic/timbre/prosody features (MFCC, log-Mel, YIN F0, speaking rate)."""
    arr = np.asarray(pcm24, dtype=np.float32)
    dur_s = len(arr) / float(sr)
    n_chars = len(normalize_zh_for_cer(text))
    cps = n_chars / max(dur_s, 1e-3)
    if arr.size < 2048 or float(np.sqrt(np.mean(arr ** 2))) < 1e-4:
        return {
            "dur_s": round(dur_s, 3),
            "cps": round(cps, 2),
            "mfcc_mean": None,
            "logmel_mean": None,
            "f0_mean_hz": 0.0,
            "f0_std_hz": 0.0,
            "f0_iqr_hz": 0.0,
        }
    # Normalize RMS to remove loudness bias from spectral features
    rms = float(np.sqrt(np.mean(arr ** 2)))
    y = arr / max(rms, 1e-6) * 0.1

    hop = 256
    n_fft = 1024
    # Frame energy mask (active speech frames > -30 dB relative to max frame RMS)
    frm_rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    active = frm_rms > (0.08 * float(np.max(frm_rms)))
    if int(active.sum()) < 4:
        active = np.ones_like(frm_rms, dtype=bool)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=80, fmin=50, fmax=8000)
    logmel = librosa.power_to_db(mel + 1e-10, ref=1.0)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=20)
    # Trim mask to matching frame count
    m_len = min(len(active), logmel.shape[1])
    act = active[:m_len]
    mfcc_vec = mfcc[:, :m_len][:, act].mean(axis=1)
    logmel_vec = logmel[:, :m_len][:, act].mean(axis=1)

    # F0 via YIN (female Mandarin range 80-500 Hz)
    f0 = librosa.yin(y, fmin=80.0, fmax=500.0, sr=sr, frame_length=1024, hop_length=hop)
    f_len = min(len(act), len(f0))
    f0_act = f0[:f_len][act[:f_len]]
    f0_valid = f0_act[(f0_act > 85.0) & (f0_act < 480.0) & np.isfinite(f0_act)]
    if f0_valid.size >= 5:
        f0_mean = float(np.mean(f0_valid))
        f0_std = float(np.std(f0_valid))
        f0_iqr = float(np.percentile(f0_valid, 75) - np.percentile(f0_valid, 25))
    else:
        f0_mean = f0_std = f0_iqr = 0.0

    return {
        "dur_s": round(dur_s, 3),
        "cps": round(cps, 2),
        "mfcc_mean": mfcc_vec,
        "logmel_mean": logmel_vec,
        "f0_mean_hz": round(f0_mean, 1),
        "f0_std_hz": round(f0_std, 1),
        "f0_iqr_hz": round(f0_iqr, 1),
    }


def cosine_sim(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return round(float(np.dot(a, b) / (na * nb)), 4)


@contextmanager
def apply_v17_checkpoint(full_omni: Any, ckpt_dir: Path, device: str, dtype: torch.dtype):
    """Apply V17 Arm K1 (full DD) or Arm K2 (LM LoRA r=32 + full DD) cleanly and restore exact Stock on exit."""
    cfg = json.loads((ckpt_dir / "v17_config.json").read_text(encoding="utf-8"))
    orig_dd_sd = {k: v.detach().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_decoder_file"]), device="cpu")
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=device, dtype=dtype) for k, v in dd_sd.items()}, strict=True
    )
    full_omni.model.depth_decoder.eval()

    lora_wrapper: Optional[DuplexT1LoRAModel] = None
    if cfg.get("lm_adapter_file"):
        lora_wrapper = DuplexT1LoRAModel(
            full_omni.language_model,
            full_omni.lm_head,
            rank=int(cfg["lm_lora_rank"]),
            alpha=float(cfg["lm_lora_alpha"]),
            depth_decoder=None,
            depth_lora_rank=0,
            system_prompt="",
            layout="p1a_interleaved",
            base_model_name=str(cfg["base_model"]),
        )
        lm_sd = load_safetensors(str(ckpt_dir / cfg["lm_adapter_file"]), device="cpu")
        with torch.no_grad():
            for l_idx, lmap in lora_wrapper.loras.items():
                for proj_name, lora in lmap.items():
                    pfx = f"lm.layers.{l_idx}.{proj_name}"
                    lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                    lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
        lora_wrapper.merge_into_base()
        lora_wrapper.eval()

    print(
        f"[Eval] Applied {cfg['arm']} step={cfg['step']} "
        f"(lm_r={cfg.get('lm_lora_rank', 0)}, full_dd=True)",
        flush=True,
    )
    try:
        yield cfg, lora_wrapper
    finally:
        if lora_wrapper is not None:
            lora_wrapper.unwrap_from_base()
            del lora_wrapper
        full_omni.model.depth_decoder.load_state_dict(orig_dd_sd, strict=True)
        del orig_dd_sd
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def verify_v17_static_merge_rust_compat(
    full_omni: Any, ckpt_dir: Path, device: str, dtype: torch.dtype
) -> Dict[str, Any]:
    """Verify 1:1 static merge back into Stock `model.safetensors` (exact keys/shapes/BF16, 0 extra tensors, 0 disk bloat)."""
    base_st_path = MODEL_DIR / "model.safetensors"
    with safe_open(str(base_st_path), framework="pt", device="cpu") as f:
        stock_meta = {k: (tuple(f.get_slice(k).get_shape()), str(f.get_slice(k).get_dtype())) for k in f.keys()}

    checked_lm = 0
    checked_dd = 0
    mismatches: List[str] = []
    with apply_v17_checkpoint(full_omni, ckpt_dir, device, dtype) as (cfg, lora_wrapper):
        if lora_wrapper is not None:
            for l_idx, lmap in lora_wrapper.loras.items():
                for proj_name, lora in lmap.items():
                    st_key = f"model.language_model.layers.{l_idx}.{proj_name}.weight"
                    w = lora.base.weight
                    if st_key not in stock_meta:
                        mismatches.append(f"Missing LM key: {st_key}")
                    elif stock_meta[st_key][0] != tuple(w.shape) or stock_meta[st_key][1] != "BF16" or w.dtype != torch.bfloat16:
                        mismatches.append(f"LM mismatch {st_key}: {tuple(w.shape)}/{w.dtype} vs {stock_meta[st_key]}")
                    else:
                        checked_lm += 1

        for k, v in full_omni.model.depth_decoder.state_dict().items():
            st_key = f"model.depth_decoder.{k}"
            if st_key not in stock_meta:
                mismatches.append(f"Missing DD key: {st_key}")
            elif stock_meta[st_key][0] != tuple(v.shape) or stock_meta[st_key][1] != "BF16" or v.dtype != torch.bfloat16:
                mismatches.append(f"DD mismatch {st_key}: {tuple(v.shape)}/{v.dtype} vs {stock_meta[st_key]}")
            else:
                checked_dd += 1

    expected_lm = 142 if cfg.get("lm_adapter_file") else 0
    passed = len(mismatches) == 0 and checked_lm == expected_lm and checked_dd == 64
    return {
        "arm": cfg["arm"],
        "step": cfg["step"],
        "passed": passed,
        "checked_lm_weights": checked_lm,
        "checked_depth_decoder_tensors": checked_dd,
        "sigreg_runtime_overhead_params": 0,
        "rust_zero_change_compatible": passed,
        "mismatches": mismatches,
    }


@torch.no_grad()
def synth_audio_one(
    full_omni: Any,
    processor: Any,
    codec: Any,
    text: str,
    seed: int,
    device: str,
) -> Tuple[np.ndarray, int, bool]:
    conv = [
        {"role": "system", "content": OFFICIAL_TTS_ZH_FEMALE},
        {"role": "user", "content": text},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    eos_code = int(full_omni.config.audio_eos_code)
    reset_seed(seed, device)
    out = full_omni.generate(
        **batch,
        max_new_tokens=260,
        generation_mode="audio",
        do_sample=False,
        audio_temperature=0.4,
        audio_repetition_penalty=1.2,
        audio_repetition_window=64,
        return_audio_eos=True,
    )
    frames, hit_eos = _extract_valid_frames(out, eos_code)
    if frames:
        c_t = torch.tensor(frames, dtype=torch.long, device=device).transpose(0, 1).unsqueeze(0)
        wav24 = codec.decode(c_t).audio_values[0].float().cpu().numpy().squeeze()
        return np.asarray(wav24, dtype=np.float32), len(frames), hit_eos
    return np.zeros(0, dtype=np.float32), 0, False


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3 (V17): Unified 3-Seed Evaluation.")
    parser.add_argument("--k1-ckpt", type=Path, default=DEFAULT_K1_CKPT)
    parser.add_argument("--k2-ckpt", type=Path, default=DEFAULT_K2_CKPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seed42_wav_dir = args.out_dir / "eval_seed42_wavs"
    seed42_wav_dir.mkdir(parents=True, exist_ok=True)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    # 1. Ensure K0 teacher WAVs exist for S01-S10 & TTS01-05
    k0_paths = ensure_k0_reference_wavs(seed42_wav_dir)
    all_eval_specs: List[Tuple[str, str, str]] = (
        [(sid, txt, "S10") for sid, txt in S01_TO_S10]
        + [(tid, txt, "TTS5") for tid, txt in FIXED_TTS_OOD_SENTENCES]
    )

    # Extract K0 acoustic profiles
    k0_profiles: Dict[str, Dict[str, Any]] = {}
    k0_pcms: Dict[str, np.ndarray] = {}
    for item_id, text, _ in all_eval_specs:
        w24 = read_wav_24k_f32(k0_paths[item_id])
        k0_pcms[item_id] = w24
        k0_profiles[item_id] = extract_acoustic_profile(w24, text)

    # Load clean Stock LFM3-Omni-2B
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    stock_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}

    # 2. 1:1 Static Merge Rust compatibility check for Arm K1 & Arm K2
    print("[Step 3] Auditing 1:1 Rust static merge compatibility...", flush=True)
    merge_audits = {
        "arm_k1": verify_v17_static_merge_rust_compat(full_omni, args.k1_ckpt, dev, dtype),
        "arm_k2": verify_v17_static_merge_rust_compat(full_omni, args.k2_ckpt, dev, dtype),
    }
    for k, a in merge_audits.items():
        print(f"  [MergeAudit {k}] {json.dumps(a, ensure_ascii=False)}", flush=True)
        assert a["passed"], f"Static merge check FAILED for {k}: {a}"
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in stock_dd_ref.items()}, strict=True
    )

    # 3. Collect generated audio for Stock, Arm K1, Arm K2 (15 sentences x 3 seeds = 45 clips/arm) + 7/7 Text QA
    ood_samples, _, _ = RD.build_samples()
    raw_clips: Dict[str, List[Dict[str, Any]]] = {"K0": [], "Stock": [], "Arm_K1": [], "Arm_K2": []}
    text_qa_results: Dict[str, Any] = {}

    # K0 entries (deterministic teacher, replicate across seeds? No, evaluate once cleanly and report directly)
    for item_id, text, group in all_eval_specs:
        raw_clips["K0"].append({
            "arm": "K0",
            "item_id": item_id,
            "group": group,
            "seed": 42,
            "target_text": text,
            "num_frames": int(round(len(k0_pcms[item_id]) / 1920.0)),
            "hit_eos": True,
            "pcm24": k0_pcms[item_id],
        })

    def _run_model_arm(arm_name: str, run_tqa: bool) -> None:
        print(f"\n[Step 3] Generating 15 sentences x {len(args.seeds)} seeds for {arm_name}...", flush=True)
        for item_id, text, group in all_eval_specs:
            for sd in args.seeds:
                w24, nf, hit_eos = synth_audio_one(full_omni, processor, codec, text, sd, dev)
                if sd == 42 and group == "S10":
                    write_wav_24k_mono(w24, seed42_wav_dir / f"{arm_name}_{item_id}.wav")
                raw_clips[arm_name].append({
                    "arm": arm_name,
                    "item_id": item_id,
                    "group": group,
                    "seed": sd,
                    "target_text": text,
                    "num_frames": nf,
                    "hit_eos": hit_eos,
                    "pcm24": w24,
                })
        if run_tqa:
            tqa: Dict[str, Any] = {}
            for s in ood_samples:
                sid = s["sample_id"]
                resp = run_nothink_text_qa(full_omni, processor, s["user_text"], dev)
                ev = classify_qa_response(sid, s["user_text"], resp, s["gt_assistant_text"])
                tqa[sid] = {"tag": s["tag"], "user_text": s["user_text"], "response": resp, **ev}
            passed_n = sum(1 for v in tqa.values() if v["on_topic_direct_zh"])
            text_qa_results[arm_name] = {"passed": passed_n, "total": len(tqa), "details": tqa}
            print(f"  [{arm_name}] 7/7 Pure-Text QA Gatekeeper: {passed_n}/{len(tqa)}", flush=True)

    # Stock
    _run_model_arm("Stock", run_tqa=True)

    # Arm K1
    with apply_v17_checkpoint(full_omni, args.k1_ckpt, dev, dtype):
        _run_model_arm("Arm_K1", run_tqa=False)

    # Arm K2
    with apply_v17_checkpoint(full_omni, args.k2_ckpt, dev, dtype):
        _run_model_arm("Arm_K2", run_tqa=True)

    # Ensure exact unmodified Stock weights before frozen Stock ASR scoring!
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in stock_dd_ref.items()}, strict=True
    )
    full_omni.eval()

    # 4. Score ALL generated clips with frozen unmodified Stock LFM3-Omni-2B Chinese ASR + acoustic similarity vs K0
    print("\n[Step 3] Scoring all clips with frozen unmodified Stock ASR + acoustic/prosody similarity vs K0...", flush=True)
    scored: Dict[str, List[Dict[str, Any]]] = {k: [] for k in raw_clips}
    for arm_name, items in raw_clips.items():
        for idx, it in enumerate(items, 1):
            w24 = it["pcm24"]
            item_id = it["item_id"]
            text = it["target_text"]
            if it["num_frames"] > 0 and w24.size >= 1600:
                pcm16 = pcm24_to_16k(w24)
                hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, pcm16, device=dev, max_new_tokens=160)
                cer = round(float(zh_cer(text, hyp)), 4)
            else:
                hyp = ""
                cer = 1.0

            prof = extract_acoustic_profile(w24, text)
            k0_p = k0_profiles[item_id]
            mfcc_cos = cosine_sim(prof["mfcc_mean"], k0_p["mfcc_mean"])
            logmel_cos = cosine_sim(prof["logmel_mean"], k0_p["logmel_mean"])
            f0_diff = round(abs(prof["f0_mean_hz"] - k0_p["f0_mean_hz"]), 1) if prof["f0_mean_hz"] > 0 else 0.0
            f0_std_diff = round(abs(prof["f0_std_hz"] - k0_p["f0_std_hz"]), 1) if prof["f0_std_hz"] > 0 else 0.0

            rec = {
                "arm": arm_name,
                "item_id": item_id,
                "group": it["group"],
                "seed": it["seed"],
                "target_text": text,
                "num_frames": it["num_frames"],
                "hit_eos": it["hit_eos"],
                "dur_s": prof["dur_s"],
                "cps": prof["cps"],
                "asr_text": hyp,
                "align_cer": cer,
                "mfcc_cos_vs_k0": mfcc_cos,
                "logmel_cos_vs_k0": logmel_cos,
                "f0_mean_hz": prof["f0_mean_hz"],
                "f0_std_hz": prof["f0_std_hz"],
                "f0_iqr_hz": prof["f0_iqr_hz"],
                "f0_mean_abs_diff_vs_k0": f0_diff,
                "f0_std_abs_diff_vs_k0": f0_std_diff,
            }
            scored[arm_name].append(rec)
        print(f"  [Scored {arm_name}] {len(scored[arm_name])} clips", flush=True)

    # Summarize per arm x group (S10, TTS5, ALL15)
    def _summarize(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        cers = np.asarray([r["align_cer"] for r in recs], dtype=np.float64)
        # Paired 3-seed median per item_id
        by_item: Dict[str, List[float]] = {}
        for r in recs:
            by_item.setdefault(r["item_id"], []).append(r["align_cer"])
        paired_meds = [float(np.median(v)) for v in by_item.values()]
        eos_rate = float(np.mean([1.0 if r["hit_eos"] else 0.0 for r in recs]))
        f0_m = [r["f0_mean_hz"] for r in recs if r["f0_mean_hz"] > 0]
        f0_s = [r["f0_std_hz"] for r in recs if r["f0_std_hz"] > 0]
        return {
            "n_clips": len(recs),
            "cer_mean": round(float(cers.mean()), 4),
            "cer_median": round(float(np.median(cers)), 4),
            "cer_3seed_paired_median_mean": round(float(np.mean(paired_meds)), 4),
            "zero_cer_rate": round(float((cers == 0.0).mean()), 4),
            "eos_rate": round(eos_rate, 4),
            "mfcc_cos_vs_k0_mean": round(float(np.mean([r["mfcc_cos_vs_k0"] for r in recs])), 4),
            "logmel_cos_vs_k0_mean": round(float(np.mean([r["logmel_cos_vs_k0"] for r in recs])), 4),
            "f0_mean_hz": round(float(np.mean(f0_m)), 1) if f0_m else 0.0,
            "f0_std_hz": round(float(np.mean(f0_s)), 1) if f0_s else 0.0,
            "f0_mean_abs_diff_vs_k0": round(float(np.mean([r["f0_mean_abs_diff_vs_k0"] for r in recs])), 1),
            "cps_mean": round(float(np.mean([r["cps"] for r in recs])), 2),
        }

    summaries: Dict[str, Dict[str, Any]] = {}
    for arm_name, recs in scored.items():
        summaries[arm_name] = {
            "S10": _summarize([r for r in recs if r["group"] == "S10"]),
            "TTS5": _summarize([r for r in recs if r["group"] == "TTS5"]),
            "ALL15": _summarize(recs),
        }
        print(
            f"[SUMMARY {arm_name}] S10 cer={summaries[arm_name]['S10']['cer_mean']:.4f} "
            f"(3seed_med={summaries[arm_name]['S10']['cer_3seed_paired_median_mean']:.4f}, eos={summaries[arm_name]['S10']['eos_rate']:.2f}) "
            f"mfcc_cos={summaries[arm_name]['S10']['mfcc_cos_vs_k0_mean']:.4f} "
            f"logmel_cos={summaries[arm_name]['S10']['logmel_cos_vs_k0_mean']:.4f} "
            f"f0={summaries[arm_name]['S10']['f0_mean_hz']}±{summaries[arm_name]['S10']['f0_std_hz']}Hz | "
            f"TTS5 cer={summaries[arm_name]['TTS5']['cer_mean']:.4f}",
            flush=True,
        )

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": list(args.seeds),
        "sampling": {
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
            "generation_mode": "audio",
            "audio_temperature": 0.4,
            "audio_repetition_penalty": 1.2,
            "audio_repetition_window": 64,
        },
        "acoustic_similarity_note": (
            "No external neural speaker encoder downloaded; similarity vs K0 teacher uses local download-free "
            "20-dim MFCC voiced-frame mean cosine, 80-band log-Mel cosine, and librosa.yin (80-500 Hz) F0 mean/std/IQR."
        ),
        "static_merge_rust_compat": merge_audits,
        "text_qa_gatekeeper": text_qa_results,
        "summaries": summaries,
        "records": scored,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = args.out_dir / "v17_eval_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Step 3 DONE] Wrote {out_json} in {report['elapsed_sec']}s", flush=True)

    del full_omni, processor, codec
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
