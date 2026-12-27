#!/usr/bin/env python3
"""Stage-1b Arm A (V16): Unified 4-Way Paired 3-Seed Evaluator & 8-Clip 48 kHz Preview Renderer.

Compares under identical sampling (`seed = 42, 43, 44`, `audio_temperature=0.4`,
`audio_repetition_penalty=1.2`, `audio_repetition_window=64`, greedy text):
  1. `Stock`   (unmodified `LFM3-Omni-2B` base model)
  2. `V14c`    (`artifacts/lfm3_duplex/stage1b_v14c_nothink_closeout/ckpt_v14c/best`, Champion)
  3. `Arm A1`  (`artifacts/lfm3_duplex/stage1b_v16_arma_zero_shift/ckpt_arm_a1/best`, 100% Frozen Stock DD)
  4. `Arm A2`  (`artifacts/lfm3_duplex/stage1b_v16_arma_zero_shift/ckpt_arm_a2/best`, r=16 Anchored DD LoRA)

Evaluation blocks:
  1. Official `audio` mode Chinese TTS guardrail (`weather`, `advice`, `TTS01`, `TTS02` x 3 seeds = 12 runs/arm)
  2. `interleaved` fixed TTS (`TTS01-05` + `weather` + `advice` x 3 seeds = 21 runs/arm, paired 3-seed median)
  3. `interleaved` voice QA direct-answer (`E01-E10` OOD-7 + `H01-H03` Human-3 = All-10 x 3 seeds, paired 3-seed median)
  4. Listening & text gatekeepers (`E09` streaming ASR CER / zero-Korean, OOD/Human ASR, `7/7` pure-text QA, `TTFA`)
  5. 1:1 Static Merge Rust-compatibility audit (`model.safetensors` exact key/shape/BF16 match, 0 extra tensors)
  6. 8 `ffprobe`-verified 48 kHz stereo AAC `.m4a` comparison previews.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import wave
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from build_stage1_zh_qa_dataset import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT
from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from build_v16_arma_dataset import ADVICE_TEXT, OFFICIAL_TTS_ZH_FEMALE, WEATHER_TEXT
from eval_stage1_zh_qa import _ascii_alpha_ratio, _cjk_ratio, classify_qa_response
from eval_stage1b_interleaved import (
    FIXED_TTS_OOD_SENTENCES,
    MODEL_DIR,
    _extract_valid_frames,
    analyze_pcm_health,
    render_stereo_m4a_48k,
)
from eval_v13a_midpoint import (
    apply_v13_checkpoint,
    extract_pre_projector_stream_768,
    run_nothink_audio_text_gen,
    run_nothink_text_qa,
)
from eval_zh_duplex import zh_cer
import local_hooks as LH
import run_diag as RD
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V14C_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14c_nothink_closeout" / "ckpt_v14c" / "best"
DEFAULT_A1_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma_zero_shift" / "ckpt_arm_a1" / "best"
DEFAULT_A2_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma_zero_shift" / "ckpt_arm_a2" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma_zero_shift"
DEFAULT_PREVIEW_DIR = DEFAULT_OUT_DIR / "preview_arma"

OFFICIAL_AUDIO_SPECS: List[Tuple[str, str]] = [
    ("weather", WEATHER_TEXT),
    ("advice", ADVICE_TEXT),
    ("TTS01", FIXED_TTS_OOD_SENTENCES[0][1]),
    ("TTS02", FIXED_TTS_OOD_SENTENCES[1][1]),
]

INTERLEAVED_TTS_SPECS: List[Tuple[str, str]] = list(FIXED_TTS_OOD_SENTENCES) + [
    ("weather", WEATHER_TEXT),
    ("advice", ADVICE_TEXT),
]


def reset_seed(seed: int, device: str) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)


def _decode_frames_fast(codec: Any, frames: Sequence[Sequence[int]], device: str) -> List[float]:
    if not frames:
        return []
    c_t = torch.tensor(frames, dtype=torch.long, device=device).transpose(0, 1).unsqueeze(0)
    wav24 = codec.decode(c_t).audio_values[0].float().cpu().numpy().squeeze()
    return wav24.tolist()


def _pcm24_to_16k(pcm24: Sequence[float]) -> np.ndarray:
    arr = np.asarray(pcm24, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(1600, dtype=np.float32)
    n16 = max(1, int(round(arr.size * 16000.0 / 24000.0)))
    return np.interp(np.linspace(0.0, max(0, arr.size - 1), n16), np.arange(arr.size), arr).astype(np.float32)


def is_gibberish_sample(num_frames: int, align_cer: float, asr_text: str) -> bool:
    if num_frames <= 0:
        return True
    if align_cer >= 0.85:
        return True
    if len(asr_text) >= 6 and _ascii_alpha_ratio(asr_text) > 0.35 and _cjk_ratio(asr_text) < 0.30:
        return True
    return False


def render_mono_pcm24_to_stereo_m4a_48k(pcm_24k: Sequence[float], out_m4a: Path) -> Dict[str, Any]:
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_m4a.with_suffix(".tmp.wav")
    arr = np.clip(np.asarray(pcm_24k, dtype=np.float32), -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16.tobytes())
    try:
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", str(tmp_wav),
            "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", str(out_m4a),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {res.stderr}")
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()
    return ffprobe_m4a(out_m4a)


def ffprobe_m4a(m4a_path: Path) -> Dict[str, Any]:
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(m4a_path)],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {m4a_path}: {p.stderr}")
    info = json.loads(p.stdout)
    astream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    fmt = info.get("format", {})
    ok = (
        astream.get("codec_name") == "aac"
        and int(astream.get("sample_rate", 0)) == 48000
        and int(astream.get("channels", 0)) == 2
        and float(fmt.get("duration", 0.0)) > 0.0
    )
    return {
        "path": str(m4a_path),
        "ok": ok,
        "codec": astream.get("codec_name"),
        "sample_rate": int(astream.get("sample_rate", 0)),
        "channels": int(astream.get("channels", 0)),
        "duration_s": round(float(fmt.get("duration", 0.0)), 3),
        "bit_rate_kbps": round(float(fmt.get("bit_rate", 0.0)) / 1000.0, 1),
        "size_bytes": int(fmt.get("size", 0)),
    }


@contextmanager
def apply_arma_checkpoint(full_omni: Any, ckpt_dir: Path, device: str, dtype: torch.dtype):
    """Apply Arm A1 or Arm A2 checkpoint cleanly (LM LoRA + AudioProjector + optional r=16 DD LoRA)."""
    cfg = json.loads((ckpt_dir / "arma_config.json").read_text(encoding="utf-8"))
    dd_rank = int(cfg.get("depth_lora_rank", 0))
    dd_alpha = float(cfg.get("depth_lora_alpha", 0.0))
    use_dd = dd_rank > 0 and bool(cfg.get("depth_adapter_file"))

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(cfg["lm_lora_rank"]),
        alpha=float(cfg["lm_lora_alpha"]),
        depth_decoder=full_omni.model.depth_decoder if use_dd else None,
        depth_lora_rank=dd_rank if use_dd else 0,
        depth_lora_alpha=dd_alpha if use_dd else 0.0,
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

    if use_dd:
        dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_adapter_file"]), device="cpu")
        with torch.no_grad():
            for target_path, lora in lora_wrapper.depth_loras.items():
                pfx = f"depth_decoder.{target_path}"
                lora.lora_a.data.copy_(dd_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(dd_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    lora_wrapper.merge_into_base()
    lora_wrapper.eval()

    orig_ap_sd = {k: v.detach().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
    ap_sd = load_safetensors(str(ckpt_dir / cfg["audio_projector_file"]), device="cpu")
    full_omni.model.audio_projector.load_state_dict(
        {k: v.to(device=device, dtype=dtype) for k, v in ap_sd.items()}, strict=True
    )
    full_omni.model.audio_projector.eval()

    print(
        f"[Eval] Applied {cfg['arm']} step={cfg['step']} (lm_r={cfg['lm_lora_rank']}, dd_r={dd_rank}, "
        f"dd_layers={len(lora_wrapper.depth_loras)})",
        flush=True,
    )
    try:
        yield cfg, lora_wrapper
    finally:
        lora_wrapper.unwrap_from_base()
        full_omni.model.audio_projector.load_state_dict(orig_ap_sd, strict=True)
        del lora_wrapper, orig_ap_sd
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def verify_arma_static_merge_rust_compat(
    full_omni: Any,
    ckpt_dir: Path,
    stock_dd_ref: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Verify 1:1 static merge back into stock `model.safetensors` (zero new tensors, zero Rust changes)."""
    base_st_path = MODEL_DIR / "model.safetensors"
    with safe_open(str(base_st_path), framework="pt", device="cpu") as f:
        stock_meta = {k: (tuple(f.get_slice(k).get_shape()), str(f.get_slice(k).get_dtype())) for k in f.keys()}

    checked_lm = 0
    checked_ap = 0
    checked_dd_lora = 0
    mismatches: List[str] = []
    dd_max_diff = 0.0
    dd_emb_max_diff = 0.0

    with apply_arma_checkpoint(full_omni, ckpt_dir, device, dtype) as (cfg, lora_wrapper):
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                st_key = f"model.language_model.layers.{l_idx}.{proj_name}.weight"
                w = lora.base.weight
                if st_key not in stock_meta:
                    mismatches.append(f"Missing LM key: {st_key}")
                elif stock_meta[st_key][0] != tuple(w.shape):
                    mismatches.append(f"LM shape mismatch {st_key}")
                elif stock_meta[st_key][1] != "BF16" or w.dtype != torch.bfloat16:
                    mismatches.append(f"LM dtype mismatch {st_key}: {w.dtype}")
                else:
                    checked_lm += 1

        for k, v in full_omni.model.audio_projector.state_dict().items():
            st_key = f"model.audio_projector.{k}"
            if st_key not in stock_meta:
                mismatches.append(f"Missing AP key: {st_key}")
            elif stock_meta[st_key][0] != tuple(v.shape) or v.dtype != torch.bfloat16:
                mismatches.append(f"AP mismatch {st_key}")
            else:
                checked_ap += 1

        for target_path, lora in lora_wrapper.depth_loras.items():
            st_key = f"model.depth_decoder.{target_path}.weight"
            w = lora.base.weight
            if st_key not in stock_meta:
                mismatches.append(f"Missing DD key: {st_key}")
            elif stock_meta[st_key][0] != tuple(w.shape) or w.dtype != torch.bfloat16:
                mismatches.append(f"DD mismatch {st_key}")
            else:
                checked_dd_lora += 1

        # Verify depth_embeddings (and full DD for Arm A1) vs Stock
        for k, ref in stock_dd_ref.items():
            parts = k.split(".")
            mod: Any = full_omni.model.depth_decoder
            for p in parts[:-1]:
                mod = getattr(mod, p)
            leaf = parts[-1]
            if hasattr(mod, "base") and hasattr(mod, "lora_a"):
                cur = getattr(mod.base, leaf).detach().float().cpu()
            else:
                cur = getattr(mod, leaf).detach().float().cpu()
            d = float((cur - ref.float()).abs().max().item())
            dd_max_diff = max(dd_max_diff, d)
            if k.startswith("depth_embeddings."):
                dd_emb_max_diff = max(dd_emb_max_diff, d)

    expected_dd = 22 if int(cfg.get("depth_lora_rank", 0)) > 0 else 0
    passed = (
        len(mismatches) == 0
        and checked_lm == 142
        and checked_ap == 6
        and checked_dd_lora == expected_dd
        and dd_emb_max_diff == 0.0
        and (dd_max_diff == 0.0 if expected_dd == 0 else True)
    )
    return {
        "arm": cfg["arm"],
        "passed": passed,
        "checked_lm_weights": checked_lm,
        "checked_audio_projector_tensors": checked_ap,
        "checked_depth_lora_weights": checked_dd_lora,
        "depth_decoder_max_abs_diff_vs_stock": round(dd_max_diff, 6),
        "depth_embeddings_max_abs_diff_vs_stock": dd_emb_max_diff,
        "opf_runtime_overhead_params": 0,
        "rust_zero_change_compatible": passed,
        "mismatches": mismatches,
    }


@torch.no_grad()
def run_tts_one(
    full_omni: Any,
    processor: Any,
    codec: Any,
    *,
    system_prompt: str,
    text: str,
    generation_mode: str,
    seed: int,
    device: str,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
    audio_repetition_window: int = 64,
) -> Dict[str, Any]:
    conv = [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    plen = int(batch["input_ids"].shape[1])
    eos_code = int(full_omni.config.audio_eos_code)

    reset_seed(seed, device)
    out = full_omni.generate(
        **batch,
        max_new_tokens=420,
        generation_mode=generation_mode,
        do_sample=False,
        audio_temperature=audio_temperature,
        audio_repetition_penalty=audio_repetition_penalty,
        audio_repetition_window=audio_repetition_window,
        return_audio_eos=True,
    )
    seq_end = int(out.sequence_lengths[0]) if hasattr(out, "sequence_lengths") else int(out.sequences.shape[1])
    gen_txt = (
        processor.tokenizer.decode(out.sequences[0, plen:seq_end].tolist(), skip_special_tokens=True)
        .replace("<think>", "").replace("</think>", "").strip()
    )
    frames, hit_eos = _extract_valid_frames(out, eos_code)
    pcm = _decode_frames_fast(codec, frames, device)
    return {
        "generated_text": gen_txt,
        "num_valid_frames": len(frames),
        "hit_audio_eos": hit_eos,
        "audio_health": analyze_pcm_health(pcm),
        "_pcm_24k": pcm,
    }


@torch.no_grad()
def run_voice_qa_one(
    full_omni: Any,
    processor: Any,
    codec: Any,
    wav_16k: np.ndarray,
    f_proj: torch.Tensor,
    *,
    seed: int,
    device: str,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
    audio_repetition_window: int = 64,
) -> Dict[str, Any]:
    conv = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "audio", "audio": np.asarray(wav_16k, dtype=np.float32)}]},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
    )
    audio_tok_id = int(full_omni.config.audio_token_id)
    mixed_start_id = int(full_omni.config.mixed_start_token_id)
    eos_code = int(full_omni.config.audio_eos_code)

    ids_1d = batch["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
    n_tok = int(f_proj.shape[0])
    new_ids = ids_1d[: pos[0]] + [audio_tok_id] * n_tok + ids_1d[pos[-1] + 1 :]
    batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    plen = int(batch["input_ids"].shape[1])

    orig_fn = full_omni.model.get_audio_features
    full_omni.model.get_audio_features = lambda input_features, feature_attention_mask: f_proj

    t_start = [0.0]
    lm_ms: List[float] = []
    dd_first: List[float] = []

    def _lm_h(_m, _i, _o):
        lm_ms.append((time.perf_counter() - t_start[0]) * 1000.0)

    def _dd_h(_m, _i, _o):
        if not dd_first:
            dd_first.append((time.perf_counter() - t_start[0]) * 1000.0)

    h1 = full_omni.lm_head.register_forward_hook(_lm_h)
    h2 = full_omni.model.depth_decoder.register_forward_hook(_dd_h)
    reset_seed(seed, device)
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    t_start[0] = time.perf_counter()
    try:
        out = full_omni.generate(
            **batch,
            max_new_tokens=512,
            generation_mode=None,
            do_sample=False,
            audio_temperature=audio_temperature,
            audio_repetition_penalty=audio_repetition_penalty,
            audio_repetition_window=audio_repetition_window,
            return_audio_eos=True,
        )
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
        total_ms = (time.perf_counter() - t_start[0]) * 1000.0
    finally:
        h1.remove()
        h2.remove()
        full_omni.model.get_audio_features = orig_fn

    gen_ids = out.sequences[0, plen : int(out.sequence_lengths[0])].tolist()
    auto_mixed = mixed_start_id in gen_ids
    pre_mixed = gen_ids.index(mixed_start_id) if auto_mixed else len(gen_ids)
    t_mixed = lm_ms[pre_mixed] if (auto_mixed and pre_mixed < len(lm_ms)) else None
    t_aud = dd_first[0] if dd_first else None
    vis_txt = (
        processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
        .replace("<think>", "").replace("</think>", "").strip()
    )
    frames, hit_eos = _extract_valid_frames(out, eos_code)
    pcm = _decode_frames_fast(codec, frames, device)
    return {
        "visible_text": vis_txt,
        "auto_mixed_start": auto_mixed,
        "ttfa_mixed_start_ms": round(t_mixed, 1) if t_mixed is not None else None,
        "ttfa_first_audio_ms": round(t_aud, 1) if t_aud is not None else None,
        "total_gen_ms": round(total_ms, 1),
        "num_valid_frames": len(frames),
        "hit_audio_eos": hit_eos,
        "audio_health": analyze_pcm_health(pcm),
        "_pcm_24k": pcm,
    }


def collect_arm_3seed(
    arm_key: str,
    full_omni: Any,
    processor: Any,
    codec: Any,
    ood_samples: List[Dict[str, Any]],
    human_samples: List[Dict[str, Any]],
    enc768_map: Dict[str, torch.Tensor],
    seeds: Sequence[int],
    device: str,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    print(f"\n==================== COLLECTING ARM: {arm_key} (seeds={list(seeds)}) ====================", flush=True)
    t0 = time.perf_counter()
    res: Dict[str, Any] = {
        "arm": arm_key,
        "text_qa": {},
        "asr": {},
        "official_audio": {tag: {} for tag, _ in OFFICIAL_AUDIO_SPECS},
        "interleaved_tts": {tag: {} for tag, _ in INTERLEAVED_TTS_SPECS},
        "voice_qa": {s["sample_id"]: {} for s in (ood_samples + human_samples)},
    }
    proj_feats = {
        sid: full_omni.model.audio_projector(enc.to(device=device, dtype=dtype)).detach()
        for sid, enc in enc768_map.items()
    }

    # 1. Pure-text QA gatekeeper (7 OOD)
    for s in ood_samples:
        sid = s["sample_id"]
        txt = run_nothink_text_qa(full_omni, processor, s["user_text"], device)
        ev = classify_qa_response(sid, s["user_text"], txt, s["gt_assistant_text"])
        res["text_qa"][sid] = {"tag": s["tag"], "user_text": s["user_text"], "response": txt, **ev}

    # 2. Streaming 160ms ASR (7 OOD + 3 Human)
    for s in ood_samples + human_samples:
        sid = s["sample_id"]
        hyp = run_nothink_audio_text_gen(
            full_omni, processor, s["wav_16k"], enc768_map[sid], ASR_SYSTEM_PROMPT, device, dtype
        )["text"]
        res["asr"][sid] = {
            "tag": s["tag"],
            "kind": s["kind"],
            "user_text": s["user_text"],
            "stream_asr_hyp": hyp,
            "stream_asr_cer": round(float(zh_cer(s["user_text"], hyp)), 4),
            "has_korean": any("\uac00" <= ch <= "\ud7a3" for ch in hyp),
        }
    e09_r = res["asr"]["test_E09_open_qa"]
    tqa_ok = sum(1 for v in res["text_qa"].values() if v["on_topic_direct_zh"])
    print(
        f"  [{arm_key} Gatekeepers] TextQA={tqa_ok}/7 | E09_ASR={e09_r['stream_asr_cer']:.4f} "
        f"(korean={e09_r['has_korean']}, hyp={e09_r['stream_asr_hyp']!r})",
        flush=True,
    )

    # 3. Official `audio` mode Chinese TTS guardrail (4 sentences x 3 seeds = 12 runs)
    for tag, sent in OFFICIAL_AUDIO_SPECS:
        for sd in seeds:
            g = run_tts_one(
                full_omni, processor, codec,
                system_prompt=OFFICIAL_TTS_ZH_FEMALE, text=sent,
                generation_mode="audio", seed=sd, device=device,
            )
            g["target_text"] = sent
            res["official_audio"][tag][str(sd)] = g

    # 4. `interleaved` fixed TTS (TTS01-05 + weather + advice x 3 seeds = 21 runs)
    for tag, sent in INTERLEAVED_TTS_SPECS:
        for sd in seeds:
            g = run_tts_one(
                full_omni, processor, codec,
                system_prompt=TTS_INTERLEAVED_ZH_SYS, text=sent,
                generation_mode="interleaved", seed=sd, device=device,
            )
            g["target_text"] = sent
            res["interleaved_tts"][tag][str(sd)] = g

    # 5. `interleaved` voice QA direct-answer (All-10 x 3 seeds = 30 runs)
    for s in ood_samples + human_samples:
        sid = s["sample_id"]
        for sd in seeds:
            g = run_voice_qa_one(
                full_omni, processor, codec, s["wav_16k"], proj_feats[sid], seed=sd, device=device
            )
            qa_ev = classify_qa_response(sid, s["user_text"], g["visible_text"], s["gt_assistant_text"])
            g.update({
                "tag": s["tag"],
                "kind": s["kind"],
                "user_text": s["user_text"],
                **qa_ev,
            })
            res["voice_qa"][sid][str(sd)] = g
        g42 = res["voice_qa"][sid][str(seeds[0])]
        print(
            f"  [{arm_key} QA {s['tag']} s={seeds[0]}] mix={g42['auto_mixed_start']} "
            f"frames={g42['num_valid_frames']}({g42['audio_health']['dur_s']}s) "
            f"ttfa={g42['ttfa_first_audio_ms']}ms | A={g42['visible_text'][:64]}",
            flush=True,
        )

    res["collect_elapsed_s"] = round(time.perf_counter() - t0, 2)
    return res


@torch.no_grad()
def score_arm_with_stock_asr(
    arm_key: str,
    arm_res: Dict[str, Any],
    stock_omni: Any,
    processor: Any,
    ood_ids: Sequence[str],
    human_ids: Sequence[str],
    seeds: Sequence[int],
    device: str,
) -> Dict[str, List[float]]:
    """Score ALL collected audio clips with unmodified frozen Stock Chinese ASR; return saved seed=42 PCMs."""
    print(f"\n--- Scoring {arm_key} with frozen unmodified Stock ASR ---", flush=True)
    saved_pcms: Dict[str, List[float]] = {}
    seed0 = str(seeds[0])

    def _asr_score(pcm24: List[float], ref_text: str) -> Tuple[str, float]:
        if not pcm24:
            return "", 1.0
        pcm16 = _pcm24_to_16k(pcm24)
        hyp = LH.transcribe_pcm_16k_lfm3(stock_omni, processor, pcm16, device=device)
        cer = round(float(zh_cer(ref_text, hyp)), 4)
        return hyp, cer

    # 1. Official audio mode (4 x 3 = 12)
    off_cers_all: List[float] = []
    off_eos_all: List[bool] = []
    off_by_sent: Dict[str, float] = {}
    for tag, sent in OFFICIAL_AUDIO_SPECS:
        scers = []
        for sd in seeds:
            rec = arm_res["official_audio"][tag][str(sd)]
            pcm = rec.pop("_pcm_24k", [])
            if str(sd) == seed0 and tag == "weather":
                saved_pcms["official_weather"] = pcm
            hyp, cer = _asr_score(pcm, sent)
            rec["stock_asr"] = hyp
            rec["align_cer"] = cer
            scers.append(cer)
            off_cers_all.append(cer)
            off_eos_all.append(bool(rec["hit_audio_eos"]))
        off_by_sent[tag] = round(float(np.mean(scers)), 4)

    # 2. Interleaved fixed TTS (TTS01-05 + weather + advice x 3)
    itts_med_by_tag: Dict[str, float] = {}
    itts_mean_by_tag: Dict[str, float] = {}
    itts_eos_all: List[bool] = []
    tts5_gib_med = 0
    tts5_ids = [t for t, _ in FIXED_TTS_OOD_SENTENCES]
    for tag, sent in INTERLEAVED_TTS_SPECS:
        scers = []
        gibs = []
        for sd in seeds:
            rec = arm_res["interleaved_tts"][tag][str(sd)]
            pcm = rec.pop("_pcm_24k", [])
            if str(sd) == seed0 and tag in ("weather", "advice", "TTS01"):
                saved_pcms[f"interleaved_{tag}"] = pcm
            hyp, cer = _asr_score(pcm, sent)
            rec["stock_asr"] = hyp
            rec["align_cer"] = cer
            rec["is_gibberish"] = is_gibberish_sample(rec["num_valid_frames"], cer, hyp)
            scers.append(cer)
            gibs.append(rec["is_gibberish"])
            itts_eos_all.append(bool(rec["hit_audio_eos"]))
        itts_med_by_tag[tag] = round(float(np.median(scers)), 4)
        itts_mean_by_tag[tag] = round(float(np.mean(scers)), 4)
        if tag in tts5_ids and sum(gibs) >= 2:
            tts5_gib_med += 1

    # 3. Voice QA (All-10 x 3)
    qa_med_by_sid: Dict[str, float] = {}
    qa_mean_by_sid: Dict[str, float] = {}
    qa_auto_mixed_all: List[bool] = []
    qa_eos_all: List[bool] = []
    qa_ttfa_mix: List[float] = []
    qa_ttfa_aud: List[float] = []
    qa_gib_med = 0
    for sid in list(ood_ids) + list(human_ids):
        scers = []
        gibs = []
        for sd in seeds:
            rec = arm_res["voice_qa"][sid][str(sd)]
            pcm = rec.pop("_pcm_24k", [])
            if str(sd) == seed0 and sid in ("test_E09_open_qa", "H01_MH_marriage"):
                saved_pcms[f"voice_qa_{sid}"] = pcm
            hyp, cer = _asr_score(pcm, rec["visible_text"])
            rec["stock_asr"] = hyp
            rec["align_cer"] = cer
            rec["is_gibberish"] = is_gibberish_sample(rec["num_valid_frames"], cer, hyp)
            scers.append(cer)
            gibs.append(rec["is_gibberish"])
            qa_auto_mixed_all.append(bool(rec["auto_mixed_start"]))
            qa_eos_all.append(bool(rec["hit_audio_eos"]))
            if rec["ttfa_mixed_start_ms"] is not None:
                qa_ttfa_mix.append(float(rec["ttfa_mixed_start_ms"]))
            if rec["ttfa_first_audio_ms"] is not None:
                qa_ttfa_aud.append(float(rec["ttfa_first_audio_ms"]))
        qa_med_by_sid[sid] = round(float(np.median(scers)), 4)
        qa_mean_by_sid[sid] = round(float(np.mean(scers)), 4)
        if sum(gibs) >= 2:
            qa_gib_med += 1

    def _m(xs: Sequence[float]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    summary = {
        "official_audio_12run_cer_mean": _m(off_cers_all),
        "official_audio_12run_cer_median": round(float(np.median(off_cers_all)), 4),
        "official_audio_12run_cer_max": round(float(np.max(off_cers_all)), 4),
        "official_audio_eos_rate": round(sum(off_eos_all) / max(1, len(off_eos_all)), 4),
        "official_audio_redline_pass_lt_0p05": bool(_m(off_cers_all) < 0.05),
        "official_audio_per_sent_mean": off_by_sent,
        "interleaved_tts5_3seed_med_mean": _m([itts_med_by_tag[t] for t in tts5_ids]),
        "interleaved_tts5_3seed_grand_mean": _m([itts_mean_by_tag[t] for t in tts5_ids]),
        "interleaved_weather_3seed_med": itts_med_by_tag["weather"],
        "interleaved_advice_3seed_med": itts_med_by_tag["advice"],
        "interleaved_tts_per_tag_3seed_med": itts_med_by_tag,
        "interleaved_tts_eos_rate": round(sum(itts_eos_all) / max(1, len(itts_eos_all)), 4),
        "voice_qa_all10_3seed_med_mean": _m([qa_med_by_sid[i] for i in list(ood_ids) + list(human_ids)]),
        "voice_qa_ood7_3seed_med_mean": _m([qa_med_by_sid[i] for i in ood_ids]),
        "voice_qa_human3_3seed_med_mean": _m([qa_med_by_sid[i] for i in human_ids]),
        "voice_qa_per_sid_3seed_med": qa_med_by_sid,
        "voice_qa_auto_mixed_rate": round(sum(qa_auto_mixed_all) / max(1, len(qa_auto_mixed_all)), 4),
        "voice_qa_eos_rate": round(sum(qa_eos_all) / max(1, len(qa_eos_all)), 4),
        "gibberish_of_15_3seed_majority": int(qa_gib_med + tts5_gib_med),
        "ttfa_mixed_start_ms_mean": round(float(np.mean(qa_ttfa_mix)), 1) if qa_ttfa_mix else None,
        "ttfa_first_audio_ms_mean": round(float(np.mean(qa_ttfa_aud)), 1) if qa_ttfa_aud else None,
        "text_qa_pass_of_7": sum(1 for v in arm_res["text_qa"].values() if v["on_topic_direct_zh"]),
        "e09_stream_asr_cer": arm_res["asr"]["test_E09_open_qa"]["stream_asr_cer"],
        "e09_stream_asr_korean": arm_res["asr"]["test_E09_open_qa"]["has_korean"],
        "e09_stream_asr_hyp": arm_res["asr"]["test_E09_open_qa"]["stream_asr_hyp"],
        "ood_stream_asr_cer_mean": _m([arm_res["asr"][i]["stream_asr_cer"] for i in ood_ids]),
        "human_stream_asr_cer_mean": _m([arm_res["asr"][i]["stream_asr_cer"] for i in human_ids]),
    }
    arm_res["summary"] = summary
    print(f"  [{arm_key} SUMMARY] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return saved_pcms


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified 4-Way Paired 3-Seed Evaluator for Stage-1b Arm A.")
    parser.add_argument("--ckpt-v14c", type=Path, default=DEFAULT_V14C_CKPT)
    parser.add_argument("--ckpt-a1", type=Path, default=DEFAULT_A1_CKPT)
    parser.add_argument("--ckpt-a2", type=Path, default=DEFAULT_A2_CKPT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    ood_samples, human_samples, _ = RD.build_samples()
    all_samples = ood_samples + human_samples
    ood_ids = [s["sample_id"] for s in ood_samples]
    human_ids = [s["sample_id"] for s in human_samples]
    sample_by_id = {s["sample_id"]: s for s in all_samples}

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    stock_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}

    print("[Init] Extracting 160ms streaming AudioEncoderStream features for 7 OOD + 3 Human...", flush=True)
    enc768_map = {
        s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype)
        for s in all_samples
    }

    arms_raw: Dict[str, Dict[str, Any]] = {}

    # 1. Stock (unmodified)
    arms_raw["stock"] = collect_arm_3seed(
        "stock", full_omni, processor, codec, ood_samples, human_samples, enc768_map, args.seeds, dev, dtype
    )

    # 2. V14c (Champion)
    with apply_v13_checkpoint(full_omni, args.ckpt_v14c, dev, dtype):
        arms_raw["v14c"] = collect_arm_3seed(
            "v14c", full_omni, processor, codec, ood_samples, human_samples, enc768_map, args.seeds, dev, dtype
        )

    # 3. Arm A1 (100% Frozen Stock DD)
    with apply_arma_checkpoint(full_omni, args.ckpt_a1, dev, dtype):
        arms_raw["arm_a1"] = collect_arm_3seed(
            "arm_a1", full_omni, processor, codec, ood_samples, human_samples, enc768_map, args.seeds, dev, dtype
        )

    # 4. Arm A2 (r=16 Anchored DD LoRA + Frozen depth_embeddings)
    with apply_arma_checkpoint(full_omni, args.ckpt_a2, dev, dtype):
        arms_raw["arm_a2"] = collect_arm_3seed(
            "arm_a2", full_omni, processor, codec, ood_samples, human_samples, enc768_map, args.seeds, dev, dtype
        )

    # 5. 1:1 Static Merge Rust-Compat Audit for Arm A1 & Arm A2 (in-memory only, 0 disk bloat!)
    merge_audit = {
        "arm_a1": verify_arma_static_merge_rust_compat(full_omni, args.ckpt_a1, stock_dd_ref, dev, dtype),
        "arm_a2": verify_arma_static_merge_rust_compat(full_omni, args.ckpt_a2, stock_dd_ref, dev, dtype),
    }
    print(f"\n[Static Merge Audit] {json.dumps(merge_audit, ensure_ascii=False)}", flush=True)

    # 6. Score ALL 4 arms using unmodified frozen Stock LFM3-Omni-2B ASR
    saved_pcms: Dict[str, Dict[str, List[float]]] = {}
    for arm_key in ("stock", "v14c", "arm_a1", "arm_a2"):
        saved_pcms[arm_key] = score_arm_with_stock_asr(
            arm_key, arms_raw[arm_key], full_omni, processor, ood_ids, human_ids, args.seeds, dev
        )

    # Pick best Arm A (respecting official audio < 0.05 redline, then lowest 0.5*TTS5 + 0.5*All10 CER)
    def _arm_rank(k: str) -> Tuple[int, float]:
        sm = arms_raw[k]["summary"]
        red_pen = 0 if sm["official_audio_redline_pass_lt_0p05"] else 1
        comb = 0.50 * sm["interleaved_tts5_3seed_med_mean"] + 0.50 * sm["voice_qa_all10_3seed_med_mean"]
        return (red_pen, comb)

    best_arma = min(["arm_a1", "arm_a2"], key=_arm_rank)
    print(f"\n[Best Arm A] Selected: {best_arma} -> {json.dumps(arms_raw[best_arma]['summary'], ensure_ascii=False)}", flush=True)

    # 7. Render 8 ffprobe-verified 48 kHz stereo AAC .m4a previews
    print(f"\n==================== RENDERING 8 VERIFIED 48 kHz M4A PREVIEWS ({args.preview_dir}) ====================", flush=True)
    rendered: List[Dict[str, Any]] = []
    seed0 = str(args.seeds[0])

    tts_previews = [
        ("01_weather_stock_official_audio.m4a", "stock", "official_weather", arms_raw["stock"]["official_audio"]["weather"][seed0]),
        ("02_weather_v14c_champ.m4a", "v14c", "interleaved_weather", arms_raw["v14c"]["interleaved_tts"]["weather"][seed0]),
        ("03_weather_arma1_frozen_dd.m4a", "arm_a1", "interleaved_weather", arms_raw["arm_a1"]["interleaved_tts"]["weather"][seed0]),
        ("04_weather_arma2_anchored_dd.m4a", "arm_a2", "interleaved_weather", arms_raw["arm_a2"]["interleaved_tts"]["weather"][seed0]),
        ("05_tts01_arma_best.m4a", best_arma, "interleaved_TTS01", arms_raw[best_arma]["interleaved_tts"]["TTS01"][seed0]),
    ]
    for fn, ak, pk, rec in tts_previews:
        out_m4a = args.preview_dir / fn
        probe = render_mono_pcm24_to_stereo_m4a_48k(saved_pcms[ak][pk], out_m4a)
        assert probe["ok"], f"ffprobe failed on {fn}: {probe}"
        probe.update({
            "file": fn,
            "arm": ak,
            "align_cer": rec["align_cer"],
            "stock_asr": rec["stock_asr"],
            "target_text": rec["target_text"],
        })
        rendered.append(probe)
        print(f"  [M4A] {fn} | {probe['codec']} {probe['sample_rate']}Hz {probe['channels']}ch {probe['duration_s']}s | cer={rec['align_cer']}", flush=True)

    qa_previews = [
        ("06_e09_voice_qa_v14c.m4a", "v14c", "test_E09_open_qa"),
        ("07_e09_voice_qa_arma_best.m4a", best_arma, "test_E09_open_qa"),
        ("08_h01_human_qa_arma_best.m4a", best_arma, "H01_MH_marriage"),
    ]
    for fn, ak, sid in qa_previews:
        out_m4a = args.preview_dir / fn
        render_stereo_m4a_48k(sample_by_id[sid]["wav_16k"], saved_pcms[ak][f"voice_qa_{sid}"], out_m4a)
        probe = ffprobe_m4a(out_m4a)
        assert probe["ok"], f"ffprobe failed on {fn}: {probe}"
        rec = arms_raw[ak]["voice_qa"][sid][seed0]
        probe.update({
            "file": fn,
            "arm": ak,
            "sample_id": sid,
            "visible_text": rec["visible_text"],
            "stock_asr": rec["stock_asr"],
            "align_cer": rec["align_cer"],
        })
        rendered.append(probe)
        print(f"  [M4A] {fn} | {probe['codec']} {probe['sample_rate']}Hz {probe['channels']}ch {probe['duration_s']}s | cer={rec['align_cer']}", flush=True)

    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_v14c": str(args.ckpt_v14c),
            "ckpt_arm_a1": str(args.ckpt_a1),
            "ckpt_arm_a2": str(args.ckpt_a2),
            "seeds": list(args.seeds),
            "best_arma": best_arma,
            "sampling": {
                "audio_temperature": 0.4,
                "audio_repetition_penalty": 1.2,
                "audio_repetition_window": 64,
                "text_do_sample": False,
            },
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat": merge_audit,
        "arms": arms_raw,
        "rendered_m4as": rendered,
    }
    out_json = args.out_dir / "arma_eval_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Eval DONE] Wrote {out_json} in {report['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
