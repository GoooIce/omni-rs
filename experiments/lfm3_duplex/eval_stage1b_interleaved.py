#!/usr/bin/env python3
"""Unified Stage-1b evaluator: S1-C_base vs V11-B1 (LM LoRA) vs V11-B2 (LM+DepthDecoder LoRA).

Evaluates all models on locked OOD `E01-E10` (7 voiced) + 3 real human slices `H01-H03`
using `P1a` continuous 160 ms `AudioEncoderStream` features:
  1. End-to-end continuous 160 ms Chinese voice QA (`<think>` + interleaved text & 12-codebook audio):
     - Decodes 12-codebook frames via LiquidCodec (24 kHz)
     - Back-transcribes decoded WAV using clean unmodified Stock `LFM3-Omni-2B` ASR
     - Computes `speech_vs_text_align_cer`, English/gibberish speech rate, audio duration,
       audio EOS termination rate, and RMS/active-speech health
     - Logs full verbatim `<think>`, visible Chinese answer, and Stock ASR back-transcription
  2. Fixed-text Chinese TTS isolation test on 5 OOD Chinese sentences (`Stock` vs `V11-B1` vs `V11-B2`):
     - Mode A: Free-run interleaved TTS (`TTS_INTERLEAVED_ZH_SYS`, `generation_mode="interleaved"`)
     - Mode B: Text-forced interleaved acoustic probe (exact 6-token blocks of target Chinese text,
       free-run DepthDecoder 12-codebook audio generation) — decouples acoustics from text generation!
  3. Gatekeeper metrics:
     - Pure-text Chinese QA (`/7` OOD)
     - Continuous 160 ms streaming ASR CER (`E09` & non-`E09` 6-sample mean + `H01-H03`)
  4. Static merge & Rust compatibility verification against stock `model.safetensors` header.
  5. Mobile-playable 48 kHz stereo AAC `.m4a` previews (`128 kbps`, `+faststart`, `70L/30R` user
     + `30L/70R` assistant, verified via `ffprobe`).
"""

from __future__ import annotations
import os

import argparse
from collections import deque
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import wave
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
from scipy.signal import resample_poly
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_diag as RD
from eval_stage1_zh_qa import (
    ASR_SYSTEM_PROMPT,
    QA_SYSTEM_PROMPT,
    _ascii_alpha_ratio,
    _cjk_ratio,
    _split_think_answer,
    apply_stage1_checkpoint,
    classify_qa_response,
    run_audio_with_sep_probe,
)
from eval_zh_duplex import normalize_zh_for_cer, zh_cer
import local_hooks as LH
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

MODEL_DIR = Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
DEFAULT_S1C_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "p0_zh_qa_and_defrag_v11" / "ckpt_s1_c" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_depthdecoder_probe_v11"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage1b_preview"

TTS_INTERLEAVED_ZH_SYS = "请用自然清晰的中文逐字朗读以下内容。"

# 5 fixed OOD Chinese sentences (zero overlap with train.jsonl, E01-E10, or H01-H03)
FIXED_TTS_OOD_SENTENCES: List[Tuple[str, str]] = [
    ("TTS01", "明天上午九点半在会议室开会，请大家提前把项目进度整理好。"),
    ("TTS02", "外面风有点大，出门记得多穿一件外套，顺便把雨伞带上。"),
    ("TTS03", "这家面馆的牛肉面汤底很鲜，就是中午排队的人稍微有点多。"),
    ("TTS04", "周末打算去图书馆借两本历史书，下午再顺路买点新鲜水果。"),
    ("TTS05", "如果快递晚上七点前送到，麻烦直接放门口鞋柜上面就行，谢谢。"),
]


@contextmanager
def apply_stage1b_checkpoint(full_omni: Any, ckpt_dir: Path, device: str):
    """Temporarily merge lightweight Stage-1b LM LoRA (+ optional DepthDecoder LoRA) into stock model."""
    cfg = json.loads((ckpt_dir / "stage1b_config.json").read_text(encoding="utf-8"))
    depth_rank = int(cfg.get("depth_lora_rank", 0))
    depth_alpha = float(cfg.get("depth_lora_alpha", 0.0))

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(cfg["lm_lora_rank"]),
        alpha=float(cfg["lm_lora_alpha"]),
        depth_decoder=full_omni.model.depth_decoder if depth_rank > 0 else None,
        depth_lora_rank=depth_rank,
        depth_lora_alpha=depth_alpha,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(cfg["base_model"]),
    )

    sd = load_safetensors(str(ckpt_dir / cfg["weights_file"]), device="cpu")
    loaded_lm = 0
    loaded_dd = 0
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            pfx = f"lm.layers.{l_idx}.{proj_name}"
            ka, kb = f"{pfx}.lora_a", f"{pfx}.lora_b"
            assert ka in sd and kb in sd, f"Missing LM LoRA key {ka}/{kb}"
            lora.lora_a.data.copy_(sd[ka].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
            lora.lora_b.data.copy_(sd[kb].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
            loaded_lm += 1

    for target_path, lora in lora_wrapper.depth_loras.items():
        pfx = f"depth_decoder.{target_path}"
        ka, kb = f"{pfx}.lora_a", f"{pfx}.lora_b"
        assert ka in sd and kb in sd, f"Missing DepthDecoder LoRA key {ka}/{kb}"
        lora.lora_a.data.copy_(sd[ka].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
        lora.lora_b.data.copy_(sd[kb].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
        loaded_dd += 1

    lora_wrapper.merge_into_base()
    lora_wrapper.eval()
    print(
        f"[Eval] Applied Stage-1b {ckpt_dir.parent.name}/{ckpt_dir.name} ({cfg['arm']} step={cfg['step']}, "
        f"lm_layers={loaded_lm}, depth_layers={loaded_dd})",
        flush=True,
    )
    try:
        yield cfg, lora_wrapper
    finally:
        lora_wrapper.unwrap_from_base()
        del lora_wrapper
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def verify_static_merge_rust_compat(full_omni: Any, ckpt_dir: Path, device: str) -> Dict[str, Any]:
    """Verify V11-B2 LM + DepthDecoder LoRA merges statically into exact stock `model.safetensors` keys & shapes."""
    base_st_path = MODEL_DIR / "model.safetensors"
    with safe_open(str(base_st_path), framework="pt", device="cpu") as f:
        stock_shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}

    checked_lm: List[str] = []
    checked_dd: List[str] = []
    mismatches: List[str] = []

    with apply_stage1b_checkpoint(full_omni, ckpt_dir, device) as (cfg, lora_wrapper):
        # Verify merged state_dict keys & shapes match stock model.safetensors 1:1
        lm_sd = full_omni.language_model.state_dict()
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                st_key = f"model.language_model.layers.{l_idx}.{proj_name}.weight"
                local_key = f"layers.{l_idx}.{proj_name}.base.weight"
                w_shape = tuple(lora.base.weight.shape)
                if st_key not in stock_shapes:
                    mismatches.append(f"Missing LM key in stock safetensors: {st_key}")
                elif stock_shapes[st_key] != w_shape:
                    mismatches.append(f"Shape mismatch for {st_key}: {w_shape} vs {stock_shapes[st_key]}")
                else:
                    checked_lm.append(st_key)

        for target_path, lora in lora_wrapper.depth_loras.items():
            st_key = f"model.depth_decoder.{target_path}.weight"
            w_shape = tuple(lora.base.weight.shape)
            if st_key not in stock_shapes:
                mismatches.append(f"Missing DepthDecoder key in stock safetensors: {st_key}")
            elif stock_shapes[st_key] != w_shape:
                mismatches.append(f"Shape mismatch for {st_key}: {w_shape} vs {stock_shapes[st_key]}")
            else:
                checked_dd.append(st_key)

        # Verify numerical equivalence between merged weights and unmerged LoRA forward on DepthDecoder
        torch.manual_seed(42)
        test_h = torch.randn((4, int(full_omni.config.text_config.hidden_size)), device=device, dtype=torch.bfloat16)
        test_codes = torch.zeros((4, int(full_omni.config.num_codebooks)), device=device, dtype=torch.long)
        test_mask = torch.ones((4, int(full_omni.config.num_codebooks)), device=device, dtype=torch.bool)
        with torch.no_grad():
            out_merged = full_omni.model.depth_decoder(test_h, test_codes, test_mask).float()
            lora_wrapper.unmerge_from_base()
            out_unmerged = full_omni.model.depth_decoder(test_h, test_codes, test_mask).float()
            lora_wrapper.merge_into_base()
            dd_max_diff = float((out_merged - out_unmerged).abs().max().item())

    return {
        "passed": len(mismatches) == 0 and len(checked_lm) > 0 and len(checked_dd) > 0,
        "checked_lm_weights": len(checked_lm),
        "checked_depth_decoder_weights": len(checked_dd),
        "depth_decoder_keys": checked_dd,
        "mismatches": mismatches,
        "depth_decoder_merged_vs_unmerged_max_abs_diff": round(dd_max_diff, 5),
        "rust_zero_change_compatible": len(mismatches) == 0,
    }


def analyze_pcm_health(pcm_24k: Sequence[float]) -> Dict[str, Any]:
    """Compute duration, RMS dBFS, peak amplitude, and active speech frame ratio."""
    arr = np.asarray(pcm_24k, dtype=np.float32)
    if arr.size == 0:
        return {"dur_s": 0.0, "rms_dbfs": -120.0, "peak_amp": 0.0, "active_speech_ratio": 0.0}
    dur_s = round(arr.size / 24000.0, 2)
    rms = float(np.sqrt(np.mean(arr ** 2)))
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    peak = round(float(np.max(np.abs(arr))), 4)
    # 20 ms windows @ 24 kHz = 480 samples
    win = 480
    n_win = max(1, arr.size // win)
    thresh = 10.0 ** (-40.0 / 20.0)
    active = 0
    for i in range(n_win):
        seg = arr[i * win : (i + 1) * win]
        if float(np.sqrt(np.mean(seg ** 2))) >= thresh:
            active += 1
    return {
        "dur_s": dur_s,
        "rms_dbfs": rms_dbfs,
        "peak_amp": peak,
        "active_speech_ratio": round(active / float(n_win), 4),
    }


def _extract_valid_frames(out: Any, eos_code: int, num_codebooks: int = 12) -> Tuple[List[List[int]], bool]:
    n_frames = int(out.audio_lengths[0].item())
    frames: List[List[int]] = []
    hit_eos = False
    if n_frames > 0:
        codes_cf = out.audio_codes[0, :, :n_frames].detach().cpu().tolist()
        for f_idx in range(n_frames):
            fr = [int(codes_cf[cb][f_idx]) for cb in range(num_codebooks)]
            if any(c == eos_code or c < 0 for c in fr):
                hit_eos = True
                break
            frames.append(fr)
    return frames, hit_eos


@torch.no_grad()
def run_native_think_interleaved_qa(
    full_omni: Any,
    processor: Any,
    wav_16k: np.ndarray,
    f_stream: torch.Tensor,
    sys_prompt: str,
    device: str,
    *,
    force_mixed_after_think: bool = False,
    max_new_tokens: int = 640,
) -> Dict[str, Any]:
    """Run continuous 160 ms speech QA with `<think>` bridge + native interleaved speech output.

    - For `V11-B1` / `V11-B2` (`force_mixed_after_think=False`): runs with `enable_thinking=True`
      and `generation_mode=None` (inferred mode), so the model natively emits
      `<think>{user_text}</think><|mixed_start|>[interleaved text & 12-codebook audio]<|im_end|>`.
    - For `S1-C_base` (`force_mixed_after_think=True`): generates `<think>{user_text}</think>` first,
      then appends `<|mixed_start|>` and runs `generation_mode="interleaved"` so `S1-C_base` gets
      the exact same `<think>` anchor before frozen `DepthDecoder` speaks.
    """
    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "audio", "audio": np.asarray(wav_16k, dtype=np.float32)}]},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    audio_tok_id = int(full_omni.config.audio_token_id)
    mixed_start_id = int(full_omni.config.mixed_start_token_id)
    eos_code = int(full_omni.config.audio_eos_code)

    ids_1d = batch["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
    n_tok = int(f_stream.shape[0])
    new_ids = ids_1d[: pos[0]] + [audio_tok_id] * n_tok + ids_1d[pos[-1] + 1 :]
    batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}

    orig_fn = full_omni.model.get_audio_features
    feat_dev = f_stream.to(device=device)

    def _fake_get_audio_features(input_features, feature_attention_mask):
        return feat_dev

    full_omni.model.get_audio_features = _fake_get_audio_features
    try:
        if not force_mixed_after_think:
            torch.manual_seed(20261224)
            out = full_omni.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                generation_mode=None,
                do_sample=False,
                audio_temperature=0.4,
                audio_repetition_penalty=1.2,
                return_audio_eos=True,
            )
            plen = int(batch["input_ids"].shape[1])
            gen_ids = out.sequences[0, plen : int(out.sequence_lengths[0])].tolist()
            auto_mixed = mixed_start_id in gen_ids
            raw_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            think_txt, vis_txt = _split_think_answer(raw_text)
            frames, hit_eos = _extract_valid_frames(out, eos_code)
            return {
                "think_text": think_txt,
                "visible_text": vis_txt,
                "auto_mixed_start": auto_mixed,
                "num_valid_frames": len(frames),
                "hit_audio_eos": hit_eos,
                "frames": frames,
            }
        else:
            # Stage 1: generate <think>...</think> text with S1-C_base
            out_t = full_omni.generate(
                **batch,
                max_new_tokens=160,
                generation_mode="text",
                do_sample=False,
            )
            plen = int(batch["input_ids"].shape[1])
            raw_t = processor.tokenizer.decode(
                out_t.sequences[0, plen : int(out_t.sequence_lengths[0])], skip_special_tokens=True
            ).strip()
            think_txt, _ = _split_think_answer(raw_t)
            # Stage 2: append `{think_txt}</think>` and run generation_mode="interleaved" (appends <|mixed_start|>)
            think_ids = processor.tokenizer.encode(f"{think_txt}</think>", add_special_tokens=False)
            ids2 = new_ids + think_ids
            batch2 = dict(batch)
            batch2["input_ids"] = torch.tensor([ids2], dtype=torch.long, device=device)
            batch2["attention_mask"] = torch.ones_like(batch2["input_ids"])
            torch.manual_seed(20261224)
            out2 = full_omni.generate(
                **batch2,
                max_new_tokens=max_new_tokens,
                generation_mode="interleaved",
                do_sample=False,
                audio_temperature=0.4,
                audio_repetition_penalty=1.2,
                return_audio_eos=True,
            )
            plen2 = int(batch2["input_ids"].shape[1])
            gen_ids2 = out2.sequences[0, plen2 : int(out2.sequence_lengths[0])].tolist()
            vis_txt = processor.tokenizer.decode(gen_ids2, skip_special_tokens=True).strip()
            frames, hit_eos = _extract_valid_frames(out2, eos_code)
            return {
                "think_text": think_txt,
                "visible_text": vis_txt,
                "auto_mixed_start": False,
                "num_valid_frames": len(frames),
                "hit_audio_eos": hit_eos,
                "frames": frames,
            }
    finally:
        full_omni.model.get_audio_features = orig_fn


@torch.no_grad()
def run_fixed_tts_free(
    full_omni: Any,
    processor: Any,
    sentence: str,
    device: str,
    max_new_tokens: int = 380,
) -> Dict[str, Any]:
    """Mode A: Free-run interleaved TTS on a fixed OOD Chinese sentence."""
    conv = [
        {"role": "system", "content": TTS_INTERLEAVED_ZH_SYS},
        {"role": "user", "content": sentence},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    torch.manual_seed(20261224)
    out = full_omni.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        generation_mode="interleaved",
        do_sample=False,
        audio_temperature=0.4,
        audio_repetition_penalty=1.2,
        return_audio_eos=True,
    )
    plen = int(batch["input_ids"].shape[1])
    gen_ids = out.sequences[0, plen : int(out.sequence_lengths[0])].tolist()
    vis_txt = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    frames, hit_eos = _extract_valid_frames(out, int(full_omni.config.audio_eos_code))
    return {
        "target_text": sentence,
        "generated_text": vis_txt,
        "num_valid_frames": len(frames),
        "hit_audio_eos": hit_eos,
        "frames": frames,
    }


@torch.no_grad()
def run_fixed_tts_text_guided(
    full_omni: Any,
    processor: Any,
    sentence: str,
    device: str,
    max_audio_frames: int = 220,
) -> Dict[str, Any]:
    """Mode B: Text-guided interleaved acoustic probe.

    Feeds the EXACT target Chinese text tokens in native 6-token blocks (plus `<|text_end|>`)
    while letting `LM + DepthDecoder` freely sample every 12-codebook audio frame (`[12]` per block
    + trailing frames until `audio_eos_code = 2016`). Completely decouples acoustic pronunciation
    fidelity from text generation across `Stock` vs `V11-B1` vs `V11-B2`.
    """
    from transformers.cache_utils import DynamicCache

    cfg = full_omni.config
    n_text = int(cfg.interleaved_n_text)
    n_audio = int(cfg.interleaved_n_audio)
    eos_code = int(cfg.audio_eos_code)
    mixed_id = int(cfg.mixed_start_token_id)
    text_end_id = int(cfg.text_end_token_id)

    conv = [
        {"role": "system", "content": TTS_INTERLEAVED_ZH_SYS},
        {"role": "user", "content": sentence},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    prompt_ids = batch["input_ids"][0].tolist() + [mixed_id]
    target_toks = processor.tokenizer.encode(sentence, add_special_tokens=False)

    # Prefill prompt + <|mixed_start|>
    ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(ids_t)
    pos_ids = torch.arange(ids_t.shape[1], device=device, dtype=torch.long).unsqueeze(0)
    cache = DynamicCache(config=cfg.text_config)
    out = full_omni.model(
        input_ids=ids_t,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        use_cache=True,
        past_key_values=cache,
    )
    hidden = out.last_hidden_state[:, -1]
    cache = out.past_key_values
    embed_tokens = full_omni.get_input_embeddings()

    audio_history: deque = deque(maxlen=64)
    audio_warpers = full_omni._build_warpers(0.4, None)
    frames: List[List[int]] = []
    hit_eos = False

    def _step_embed(emb: torch.Tensor) -> None:
        nonlocal hidden, cache, attn_mask, pos_ids
        attn_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
        pos_ids = pos_ids[:, -1:] + 1
        o = full_omni.model.language_model(
            inputs_embeds=emb,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=cache,
            use_cache=True,
        )
        hidden = o.last_hidden_state[:, -1]
        cache = o.past_key_values

    torch.manual_seed(20261224)
    t_pos = 0
    while t_pos < len(target_toks):
        chunk = target_toks[t_pos : t_pos + n_text]
        t_pos += len(chunk)
        for tid in chunk:
            _step_embed(embed_tokens(torch.tensor([[tid]], dtype=torch.long, device=device)))
        if len(chunk) == n_text:
            for _ in range(n_audio):
                if len(frames) >= max_audio_frames:
                    break
                hist = torch.stack(tuple(audio_history)) if audio_history else None
                codes = full_omni.sample_audio_frame(
                    hidden[0], 0.4, None, 1.2, hist, audio_warpers
                )
                if bool((codes == eos_code).any()):
                    hit_eos = True
                    codes = torch.full_like(codes, eos_code)
                    _step_embed(full_omni.model.get_audio_out_embeds(codes[None]).unsqueeze(0))
                    break
                audio_history.append(codes)
                frames.append([int(c) for c in codes.detach().cpu().tolist()])
                _step_embed(full_omni.model.get_audio_out_embeds(codes[None]).unsqueeze(0))
            if hit_eos:
                break

    if not hit_eos:
        # Emit <|text_end|> and sample trailing audio frames until audio_eos
        _step_embed(embed_tokens(torch.tensor([[text_end_id]], dtype=torch.long, device=device)))
        while len(frames) < max_audio_frames:
            hist = torch.stack(tuple(audio_history)) if audio_history else None
            codes = full_omni.sample_audio_frame(
                hidden[0], 0.4, None, 1.2, hist, audio_warpers
            )
            if bool((codes == eos_code).any()):
                hit_eos = True
                break
            audio_history.append(codes)
            frames.append([int(c) for c in codes.detach().cpu().tolist()])
            _step_embed(full_omni.model.get_audio_out_embeds(codes[None]).unsqueeze(0))

    return {
        "target_text": sentence,
        "num_valid_frames": len(frames),
        "hit_audio_eos": hit_eos,
        "frames": frames,
    }


def render_stereo_m4a_48k(
    user_16k: np.ndarray,
    asst_24k: Sequence[float],
    out_m4a: Path,
) -> Dict[str, Any]:
    """Render mobile-playable 48 kHz stereo AAC .m4a (128 kbps, +faststart, 70L/30R user + 30L/70R asst)."""
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    user_48k = resample_poly(np.asarray(user_16k, dtype=np.float32), 3, 1).astype(np.float32)
    asst_48k = resample_poly(np.asarray(asst_24k, dtype=np.float32), 2, 1).astype(np.float32)

    gap = np.zeros(int(0.28 * 48000), dtype=np.float32)
    tail = np.zeros(int(0.32 * 48000), dtype=np.float32)

    def _norm(x: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
        if x.size == 0:
            return x
        rms = float(np.sqrt(np.mean(x ** 2)))
        if rms < 1e-5:
            return x
        y = x * min(4.0, target_rms / rms)
        pk = float(np.max(np.abs(y)))
        if pk > 0.92:
            y = y * (0.92 / pk)
        return y

    u_n = _norm(user_48k)
    a_n = _norm(asst_48k)
    total_len = len(u_n) + len(gap) + len(a_n) + len(tail)
    u_full = np.zeros(total_len, dtype=np.float32)
    a_full = np.zeros(total_len, dtype=np.float32)
    u_full[: len(u_n)] = u_n
    a_start = len(u_n) + len(gap)
    a_full[a_start : a_start + len(a_n)] = a_n

    # 70L/30R user + 30L/70R assistant
    left = 0.70 * u_full + 0.30 * a_full
    right = 0.30 * u_full + 0.70 * a_full
    peak = float(max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6))
    if peak > 0.94:
        s = 0.94 / peak
        left *= s
        right *= s

    stereo = np.stack([left, right], axis=-1).reshape(-1)
    tmp_wav = out_m4a.with_suffix(".tmp.wav")
    pcm16 = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(pcm16.tobytes())

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(tmp_wav),
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(out_m4a),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    try:
        tmp_wav.unlink()
    except OSError:
        pass
    if proc.returncode != 0 or not out_m4a.is_file():
        raise RuntimeError(f"ffmpeg 48k m4a failed: {proc.stderr.strip()}")

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size,bit_rate:stream=codec_name,channels,sample_rate",
            "-of",
            "json",
            str(out_m4a),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    probe_json = json.loads(probe.stdout) if probe.returncode == 0 else {}
    return {"path": str(out_m4a), "ffprobe": probe_json}


def collect_arm_outputs(
    arm_label: str,
    full_omni: Any,
    processor: Any,
    ood_samples: List[Dict[str, Any]],
    human_samples: List[Dict[str, Any]],
    stream_feats: Dict[str, torch.Tensor],
    dev: str,
    *,
    force_mixed_after_think: bool = False,
    run_full_qa_and_gatekeepers: bool = True,
) -> Dict[str, Any]:
    """Run generation & LiquidCodec decoding for one arm (Stock ASR runs afterwards on clean Stock!)."""
    print(f"\n==================== COLLECT: {arm_label} ====================", flush=True)
    all_samples = ood_samples + human_samples

    text_qa_res: Dict[str, Any] = {}
    asr_res: Dict[str, Any] = {}
    voice_qa_res: Dict[str, Any] = {}

    if run_full_qa_and_gatekeepers:
        # 1. Pure-text Chinese QA gatekeeper (/7 OOD)
        for s in ood_samples:
            sid = s["sample_id"]
            ans = RD.run_text_qa(full_omni, processor, s["user_text"], dev)
            ev = classify_qa_response(sid, s["user_text"], ans, s["gt_assistant_text"])
            text_qa_res[sid] = {"user_text": s["user_text"], "response": ans, **ev}
            print(f"  [TextQA {s['tag']}] hit={ev['on_topic_direct_zh']} -> {ans[:70]}", flush=True)

        # 2. Continuous 160 ms streaming ASR + End-to-end Voice QA
        for s in all_samples:
            sid = s["sample_id"]
            f_stream = stream_feats[sid]

            asr_stream = RD.run_audio_text_gen(
                full_omni, processor, s["wav_16k"], ASR_SYSTEM_PROMPT, dev, override_audio_features=f_stream
            )
            cer_s = round(zh_cer(s["user_text"], asr_stream), 4)
            asr_res[sid] = {
                "tag": s["tag"],
                "kind": s["kind"],
                "ref_text": s["user_text"],
                "stream_asr_hyp": asr_stream,
                "stream_asr_cer": cer_s,
            }

            gen = run_native_think_interleaved_qa(
                full_omni,
                processor,
                s["wav_16k"],
                f_stream,
                QA_SYSTEM_PROMPT,
                dev,
                force_mixed_after_think=force_mixed_after_think,
            )
            pcm_24k: List[float] = []
            if gen["frames"]:
                pcm_24k, _ = LH.decode_liquid_codec_to_wav(gen["frames"], model_dir=str(MODEL_DIR), device=dev)
            health = analyze_pcm_health(pcm_24k)
            qa_ev = classify_qa_response(sid, s["user_text"], gen["visible_text"], s.get("gt_assistant_text", ""))
            voice_qa_res[sid] = {
                "tag": s["tag"],
                "kind": s["kind"],
                "title": s.get("title", ""),
                "voice": s["voice"],
                "user_text": s["user_text"],
                "gt_assistant_text": s.get("gt_assistant_text", ""),
                "think_text": gen["think_text"],
                "visible_text": gen["visible_text"],
                "auto_mixed_start": gen["auto_mixed_start"],
                "num_valid_frames": gen["num_valid_frames"],
                "hit_audio_eos": gen["hit_audio_eos"],
                "audio_health": health,
                **qa_ev,
                "_pcm_24k": pcm_24k,
            }
            print(
                f"  [{s['tag']}] frames={gen['num_valid_frames']}({health['dur_s']}s, eos={gen['hit_audio_eos']}, "
                f"auto_mix={gen['auto_mixed_start']}) asr_cer={cer_s:.4f}\n"
                f"        <think>{gen['think_text']}</think>\n"
                f"        [ANS] {gen['visible_text']}",
                flush=True,
            )

    # 3. Fixed-text Chinese TTS Isolation Test (5 OOD sentences, Mode A free + Mode B text-guided)
    tts_free_res: Dict[str, Any] = {}
    tts_guided_res: Dict[str, Any] = {}
    for tid, sent in FIXED_TTS_OOD_SENTENCES:
        gf = run_fixed_tts_free(full_omni, processor, sent, dev)
        pcm_f: List[float] = []
        if gf["frames"]:
            pcm_f, _ = LH.decode_liquid_codec_to_wav(gf["frames"], model_dir=str(MODEL_DIR), device=dev)
        tts_free_res[tid] = {
            "target_text": sent,
            "generated_text": gf["generated_text"],
            "num_valid_frames": gf["num_valid_frames"],
            "hit_audio_eos": gf["hit_audio_eos"],
            "audio_health": analyze_pcm_health(pcm_f),
            "_pcm_24k": pcm_f,
        }

        gg = run_fixed_tts_text_guided(full_omni, processor, sent, dev)
        pcm_g: List[float] = []
        if gg["frames"]:
            pcm_g, _ = LH.decode_liquid_codec_to_wav(gg["frames"], model_dir=str(MODEL_DIR), device=dev)
        tts_guided_res[tid] = {
            "target_text": sent,
            "num_valid_frames": gg["num_valid_frames"],
            "hit_audio_eos": gg["hit_audio_eos"],
            "audio_health": analyze_pcm_health(pcm_g),
            "_pcm_24k": pcm_g,
        }
        print(
            f"  [TTS {tid}] free_frames={gf['num_valid_frames']}(eos={gf['hit_audio_eos']}) "
            f"guided_frames={gg['num_valid_frames']}(eos={gg['hit_audio_eos']}) free_txt={gf['generated_text'][:40]}",
            flush=True,
        )

    return {
        "text_qa": text_qa_res,
        "asr": asr_res,
        "voice_qa": voice_qa_res,
        "tts_free": tts_free_res,
        "tts_guided": tts_guided_res,
    }


def score_audio_with_stock_asr(
    arm_label: str,
    arm_data: Dict[str, Any],
    stock_omni: Any,
    processor: Any,
    ood_ids: List[str],
    human_ids: List[str],
    dev: str,
) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    """Run clean unmodified Stock LFM3-Omni ASR over all decoded WAVs and summarize metrics."""
    print(f"\n==================== STOCK ASR AUDIT: {arm_label} ====================", flush=True)
    saved_pcms: Dict[str, List[float]] = {}

    def _asr_and_align(pcm_24k: List[float], ref_text: str) -> Dict[str, Any]:
        if not pcm_24k or len(pcm_24k) < 1200:
            return {
                "decoded_audio_stock_asr": "",
                "speech_vs_text_align_cer": 1.0,
                "audio_asr_cjk_ratio": 0.0,
                "audio_asr_ascii_ratio": 0.0,
                "is_english_or_gibberish": True,
            }
        pcm_16k = np.asarray(LH.resample_24k_to_16k(pcm_24k), dtype=np.float32)
        hyp = RD.run_audio_text_gen(stock_omni, processor, pcm_16k, ASR_SYSTEM_PROMPT, dev)
        cer = round(zh_cer(ref_text, hyp), 4) if ref_text else 1.0
        cjk_r = round(_cjk_ratio(hyp), 4)
        asc_r = round(_ascii_alpha_ratio(hyp), 4)
        gib = bool((asc_r >= 0.35) or (cjk_r < 0.35) or (cer >= 0.65) or (len(normalize_zh_for_cer(hyp)) < 2))
        return {
            "decoded_audio_stock_asr": hyp,
            "speech_vs_text_align_cer": cer,
            "audio_asr_cjk_ratio": cjk_r,
            "audio_asr_ascii_ratio": asc_r,
            "is_english_or_gibberish": gib,
        }

    # 1. Voice QA samples
    for sid, rec in arm_data["voice_qa"].items():
        pcm = rec.pop("_pcm_24k")
        saved_pcms[sid] = pcm
        sc = _asr_and_align(pcm, rec["visible_text"])
        rec.update(sc)
        print(
            f"  [QA {rec['tag']}] align_cer={sc['speech_vs_text_align_cer']:.4f} gib={sc['is_english_or_gibberish']} "
            f"dur={rec['audio_health']['dur_s']}s\n"
            f"        TXT: {rec['visible_text']}\n"
            f"        ASR: {sc['decoded_audio_stock_asr']}",
            flush=True,
        )

    # 2. Fixed-text TTS Mode A (free-run) & Mode B (text-guided)
    for tid, rec in arm_data["tts_free"].items():
        pcm = rec.pop("_pcm_24k")
        sc_tgt = _asr_and_align(pcm, rec["target_text"])
        sc_gen = round(zh_cer(rec["generated_text"], sc_tgt["decoded_audio_stock_asr"]), 4) if rec["generated_text"] else 1.0
        rec.update(sc_tgt)
        rec["audio_vs_generated_text_cer"] = sc_gen
        rec["generated_vs_target_text_cer"] = round(zh_cer(rec["target_text"], rec["generated_text"]), 4)
        print(
            f"  [TTS-Free {tid}] align_cer_vs_target={sc_tgt['speech_vs_text_align_cer']:.4f} "
            f"vs_gen={sc_gen:.4f} | ASR={sc_tgt['decoded_audio_stock_asr']}",
            flush=True,
        )

    for tid, rec in arm_data["tts_guided"].items():
        pcm = rec.pop("_pcm_24k")
        sc_tgt = _asr_and_align(pcm, rec["target_text"])
        rec.update(sc_tgt)
        print(
            f"  [TTS-Guided {tid}] align_cer={sc_tgt['speech_vs_text_align_cer']:.4f} "
            f"dur={rec['audio_health']['dur_s']}s | ASR={sc_tgt['decoded_audio_stock_asr']}",
            flush=True,
        )

    def _mean(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    non_e09 = [i for i in ood_ids if i != "test_E09_open_qa"]
    all_qa_ids = ood_ids + human_ids
    vqa = arm_data["voice_qa"]
    tqa = arm_data["text_qa"]
    asr = arm_data["asr"]
    tids = [t for t, _ in FIXED_TTS_OOD_SENTENCES]

    summary: Dict[str, Any] = {
        "tts_free_align_cer_vs_target_mean": _mean([arm_data["tts_free"][t]["speech_vs_text_align_cer"] for t in tids]),
        "tts_free_align_cer_vs_gen_mean": _mean([arm_data["tts_free"][t]["audio_vs_generated_text_cer"] for t in tids]),
        "tts_free_gibberish_count": sum(1 for t in tids if arm_data["tts_free"][t]["is_english_or_gibberish"]),
        "tts_guided_align_cer_mean": _mean([arm_data["tts_guided"][t]["speech_vs_text_align_cer"] for t in tids]),
        "tts_guided_gibberish_count": sum(1 for t in tids if arm_data["tts_guided"][t]["is_english_or_gibberish"]),
        "tts_guided_eos_count": sum(1 for t in tids if arm_data["tts_guided"][t]["hit_audio_eos"]),
    }

    if vqa:
        summary.update({
            "ood_voice_qa_align_cer_mean": _mean([vqa[i]["speech_vs_text_align_cer"] for i in ood_ids]),
            "human_voice_qa_align_cer_mean": _mean([vqa[i]["speech_vs_text_align_cer"] for i in human_ids]),
            "all10_voice_qa_align_cer_mean": _mean([vqa[i]["speech_vs_text_align_cer"] for i in all_qa_ids]),
            "ood_voice_qa_gibberish_count": sum(1 for i in ood_ids if vqa[i]["is_english_or_gibberish"]),
            "all10_voice_qa_gibberish_count": sum(1 for i in all_qa_ids if vqa[i]["is_english_or_gibberish"]),
            "all10_auto_mixed_start_count": sum(1 for i in all_qa_ids if vqa[i]["auto_mixed_start"]),
            "all10_audio_eos_count": sum(1 for i in all_qa_ids if vqa[i]["hit_audio_eos"]),
            "all10_audio_dur_mean_s": _mean([vqa[i]["audio_health"]["dur_s"] for i in all_qa_ids]),
            "all10_active_speech_ratio_mean": _mean([vqa[i]["audio_health"]["active_speech_ratio"] for i in all_qa_ids]),
            "ood_rule_direct_zh": sum(1 for i in ood_ids if vqa[i]["on_topic_direct_zh"]),
            "human_rule_direct_zh": sum(1 for i in human_ids if vqa[i]["on_topic_direct_zh"]),
            "ood_asr_echo_count": sum(1 for i in ood_ids if vqa[i]["is_asr_echo"]),
            "ood_english_drift_count": sum(1 for i in ood_ids if vqa[i]["english_drift"]),
            "ood_tool_call_count": sum(1 for i in ood_ids if vqa[i]["has_tool_call"]),
            "text_qa_gatekeeper_direct_zh": sum(1 for i in ood_ids if tqa[i]["on_topic_direct_zh"]),
            "ood_stream_asr_cer_mean": _mean([asr[i]["stream_asr_cer"] for i in ood_ids]),
            "ood_stream_asr_cer_non_e09": _mean([asr[i]["stream_asr_cer"] for i in non_e09]),
            "e09_stream_asr_cer": asr["test_E09_open_qa"]["stream_asr_cer"],
            "e09_stream_asr_hyp": asr["test_E09_open_qa"]["stream_asr_hyp"],
            "human_stream_asr_cer_mean": _mean([asr[i]["stream_asr_cer"] for i in human_ids]),
        })

    arm_data["summary"] = summary
    print(f"  [SUMMARY {arm_label}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary, saved_pcms


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Stage-1b evaluator & m4a preview renderer.")
    parser.add_argument("--ckpt-s1c", type=Path, default=DEFAULT_S1C_CKPT)
    parser.add_argument("--ckpt-b1", type=Path, required=True)
    parser.add_argument("--ckpt-b2", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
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

    # Precompute 160 ms streaming features once (AudioEncoder + AudioProjector are frozen across all arms!)
    print("[Init] Extracting 160 ms continuous AudioEncoderStream features for 7 OOD + 3 human...", flush=True)
    stream_feats: Dict[str, torch.Tensor] = {}
    for s in all_samples:
        fi = RD.extract_full_and_stream_features(full_omni, processor, s["wav_16k"], dev, dtype)
        stream_feats[s["sample_id"]] = fi["f_stream_duplex"]

    # 1. Stock fixed-text TTS isolation baseline
    res_stock = collect_arm_outputs(
        "Stock (TTS isolation)",
        full_omni,
        processor,
        ood_samples,
        human_samples,
        stream_feats,
        dev,
        run_full_qa_and_gatekeepers=False,
    )

    # 2. S1-C_base (Stage-1 baseline with frozen DepthDecoder, no interleaved SFT)
    with apply_stage1_checkpoint(full_omni, args.ckpt_s1c, dev, dtype):
        res_s1c = collect_arm_outputs(
            "S1-C_base (No Interleaved SFT)",
            full_omni,
            processor,
            ood_samples,
            human_samples,
            stream_feats,
            dev,
            force_mixed_after_think=True,
            run_full_qa_and_gatekeepers=True,
        )

    # 3. V11-B1 (LM Interleaved LoRA only, frozen DepthDecoder)
    with apply_stage1b_checkpoint(full_omni, args.ckpt_b1, dev):
        res_b1 = collect_arm_outputs(
            "V11-B1 (LM_Interleaved_LoRA_only)",
            full_omni,
            processor,
            ood_samples,
            human_samples,
            stream_feats,
            dev,
            force_mixed_after_think=False,
            run_full_qa_and_gatekeepers=True,
        )

    # 4. V11-B2 (LM Interleaved LoRA + DepthDecoder LoRA)
    with apply_stage1b_checkpoint(full_omni, args.ckpt_b2, dev):
        res_b2 = collect_arm_outputs(
            "V11-B2 (LM + DepthDecoder LoRA)",
            full_omni,
            processor,
            ood_samples,
            human_samples,
            stream_feats,
            dev,
            force_mixed_after_think=False,
            run_full_qa_and_gatekeepers=True,
        )

    # 5. Static merge & Rust compatibility check on V11-B2
    print("\n==================== STATIC MERGE & RUST COMPAT CHECK (V11-B2) ====================", flush=True)
    merge_check = verify_static_merge_rust_compat(full_omni, args.ckpt_b2, dev)
    print(f"  [MergeCheck] {json.dumps(merge_check, ensure_ascii=False)}", flush=True)

    # 6. Clean Stock LFM3-Omni ASR scoring on ALL decoded WAVs (model is now 100% restored to clean Stock!)
    _, _ = score_audio_with_stock_asr("Stock", res_stock, full_omni, processor, ood_ids, human_ids, dev)
    _, pcms_s1c = score_audio_with_stock_asr("S1-C_base", res_s1c, full_omni, processor, ood_ids, human_ids, dev)
    sum_b1, pcms_b1 = score_audio_with_stock_asr("V11-B1", res_b1, full_omni, processor, ood_ids, human_ids, dev)
    sum_b2, pcms_b2 = score_audio_with_stock_asr("V11-B2", res_b2, full_omni, processor, ood_ids, human_ids, dev)

    # 7. Render 7 mobile-playable 48 kHz stereo AAC .m4a comparison files (ffprobe checked!)
    print("\n==================== RENDERING 48 kHz STEREO M4A PREVIEWS ====================", flush=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    # Pick 3 OOD samples (E03橘猫, E05牙医复诊, E10出国转机) for V11-B1 vs V11-B2 + 1 real human (H01 or H03) on best arm
    compare_ood = [
        ("test_E03_backchannel", "E03_cat"),
        ("test_E05_side_talk", "E05_dentist"),
        ("test_E10_open_qa", "E10_transit"),
    ]
    best_arm_key = (
        "v11_b2"
        if float(sum_b2["all10_voice_qa_align_cer_mean"]) <= float(sum_b1["all10_voice_qa_align_cer_mean"])
        else "v11_b1"
    )
    best_pcms = pcms_b2 if best_arm_key == "v11_b2" else pcms_b1
    best_res = res_b2 if best_arm_key == "v11_b2" else res_b1

    rendered_m4as: List[Dict[str, Any]] = []
    for sid, slug in compare_ood:
        s = sample_by_id[sid]
        for arm_tag, arm_pcms, arm_r in [("v11_b1", pcms_b1, res_b1), ("v11_b2", pcms_b2, res_b2)]:
            pcm = arm_pcms.get(sid, [])
            if not pcm:
                continue
            out_m4a = args.preview_dir / f"{slug}_{arm_tag}.m4a"
            meta = render_stereo_m4a_48k(s["wav_16k"], pcm, out_m4a)
            rec = arm_r["voice_qa"][sid]
            meta.update({
                "sample_id": sid,
                "arm": arm_tag,
                "user_text": s["user_text"],
                "visible_text": rec["visible_text"],
                "decoded_audio_stock_asr": rec["decoded_audio_stock_asr"],
                "speech_vs_text_align_cer": rec["speech_vs_text_align_cer"],
            })
            rendered_m4as.append(meta)
            st = meta["ffprobe"].get("streams", [{}])[0]
            fmt = meta["ffprobe"].get("format", {})
            print(
                f"  [M4A] {out_m4a.name} | codec={st.get('codec_name')} sr={st.get('sample_rate')} "
                f"ch={st.get('channels')} dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']}",
                flush=True,
            )

    # Render 1 real human sample on best arm (prefer H01_MH_marriage, fallback H03_SC_math)
    human_pick = "H01_MH_marriage" if best_pcms.get("H01_MH_marriage") else "H03_SC_math"
    if best_pcms.get(human_pick):
        s_h = sample_by_id[human_pick]
        h_slug = "H01_marriage" if human_pick == "H01_MH_marriage" else "H03_math"
        out_m4a = args.preview_dir / f"{h_slug}_{best_arm_key}.m4a"
        meta = render_stereo_m4a_48k(s_h["wav_16k"], best_pcms[human_pick], out_m4a)
        rec = best_res["voice_qa"][human_pick]
        meta.update({
            "sample_id": human_pick,
            "arm": best_arm_key,
            "user_text": s_h["user_text"],
            "visible_text": rec["visible_text"],
            "decoded_audio_stock_asr": rec["decoded_audio_stock_asr"],
            "speech_vs_text_align_cer": rec["speech_vs_text_align_cer"],
        })
        rendered_m4as.append(meta)
        st = meta["ffprobe"].get("streams", [{}])[0]
        fmt = meta["ffprobe"].get("format", {})
        print(
            f"  [M4A] {out_m4a.name} | codec={st.get('codec_name')} sr={st.get('sample_rate')} "
            f"ch={st.get('channels')} dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']}",
            flush=True,
        )

    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_s1c": str(args.ckpt_s1c),
            "ckpt_b1": str(args.ckpt_b1),
            "ckpt_b2": str(args.ckpt_b2),
            "best_arm_by_align_cer": best_arm_key,
            "device": dev,
            "dtype": str(dtype),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat": merge_check,
        "models": {
            "stock_tts_only": res_stock,
            "s1_c_base": res_s1c,
            "v11_b1": res_b1,
            "v11_b2": res_b2,
        },
        "rendered_m4as": rendered_m4as,
    }
    report_path = args.out_dir / "stage1b_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {report_path} in {report['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
