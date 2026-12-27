#!/usr/bin/env python3
"""Step 2 (V18b): Relaxed Stage 2b Interleaved Convergence Trainer (3,600 steps, full FP32 DepthDecoder).

Starting line:
  - Resumes directly from `V18` Stage 2a best checkpoint (`stage1b_v18_kokoro_duplex/ckpt_stage2a/best`):
      * `LM LoRA r=32, alpha=64` (already bridge-warmed 600 steps to V17 K2 manifold)
      * `AudioProjector` (V13a-v2, 100% FROZEN throughout)
      * `DepthDecoder` (exact `V17 Arm K2`, verified `max_abs_diff == 0.0` vs V17 K2)
  - Starting-line audit: `E09` streaming ASR zero Korean & `CER <= 0.25`.

Key V18b fixes over V18 Stage 2b:
  1. Unfreezes FULL 83.9M `DepthDecoder` (incl. `depth_embeddings`) in **FP32 master weights** (critical V17 fix
     preventing BF16 ULP rounding at lr ~1e-5..3e-5!):
      * 22 linear layers + norms: `dd_lr = 3.2e-5`
      * `depth_embeddings.*`: `emb_lr = 1.0e-5`
      * Explicit L2 origin anchor (`1.0e-3`) pulling ALL DepthDecoder tensors back toward **`V17 Arm K2`** (NOT Stock!)
  2. `LM LoRA r=32, alpha=64`: `lm_lr = 6.0e-5` (warmup 100, cosine), `Subspace SIGReg (0.02)` on LM->DD latents,
     `ListenerCrossModalOPFHead (0.25)`, Frozen-Stock pure-text KL (`0.85 KL + 0.15 CE`).
  3. High-diversity V18b corpus mix (ZERO Stock audio replay!):
      * `diverse_interleaved_tts`: 28% (doubled from V18 14%)
      * `dedup_open_sqa (22%) + base_sqa (10%)`: 32%
      * `kokoro_official_audio_tts`: 12%
      * `speech_asr (6% + 5% + 4%)`: 15%
      * `text_qa (Frozen-Stock KL)`: 10%
      * `human_nothink_mixed_bridge`: 3%
  4. Runs 3,600 steps (`grad_accum=4`), evaluating every 600 steps:
      * val losses (`val_sqa_audio`, `val_itts_audio`, `val_kokoro_audio`, `val_sqa_kl`, `val_asr_loss`)
      * 4-sent Kokoro `audio` guardrail (`CER < 0.05`, EOS 100%, MFCC/LogMel/F0 vs K0)
      * `TTS01-05` + `S01-S10` `interleaved` probe CER
     Final gatekeeper verifies `7/7` pure-text QA + `E09` zero-Korean streaming ASR.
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
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1_zh_qa_dataset import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT, _normalize_text
from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from build_v16_arma2_scaled_dataset import DEFAULT_CANARY_META, build_extended_leakage_guard
from build_v16_arma_dataset import OFFICIAL_TTS_ZH_FEMALE, check_text_leakage
from build_v17_kokoro_deaccent_dataset import S01_TO_S10
from duplex_jepa_opf import (
    DuplexOpfConfig,
    ListenerCrossModalOPFHead,
    extract_listener_16_states,
    forward_hidden_with_tap,
)
from eval_stage1_zh_qa import classify_qa_response
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, MODEL_DIR, _extract_valid_frames
from eval_v13a_midpoint import extract_pre_projector_stream_768, run_nothink_audio_text_gen, run_nothink_text_qa
from eval_v17_kokoro_deaccent import cosine_sim, extract_acoustic_profile
from eval_zh_duplex import normalize_zh_for_cer, zh_cer
import local_hooks as LH
import run_diag as RD
from train_stage1b_interleaved import _sha256_file
from train_v13a_listener import verify_audio_projector_stock_schema
from train_v13a_v2_distill import kl_distill_logits
from train_v16_arma import ArmAPromptBuilder, _depth_decoder_max_abs_diff
from train_v17_kokoro_deaccent import SubspaceSIGReg
from train_v18_kokoro_duplex import KOKORO_PROBE_4, ensure_k0_probe4_profiles
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V18_STAGE2A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18_kokoro_duplex" / "ckpt_stage2a" / "best"
DEFAULT_V13A_V2_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a_v2" / "best"
DEFAULT_V17_K2_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent" / "ckpt_arm_k2" / "best"
DEFAULT_V18B_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18b_kokoro_duplex" / "dataset"
DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18b_kokoro_duplex"

# Spec V18b mix:
#   diverse_interleaved_tts 28% + dedup_open_sqa 22% + base_sqa 10% (=32% SQA)
#   + kokoro_official_audio_tts 12% + speech_asr 15% (6+5+4) + text_qa 10% + human_nothink_mixed_bridge 3% = 100%
V18B_POOL_WEIGHTS: Dict[str, float] = {
    "diverse_interleaved_tts": 0.28,
    "open_sqa": 0.22,
    "base_sqa": 0.10,
    "kokoro_official_audio_tts": 0.12,
    "asr_base_minimax": 0.06,
    "asr_mm": 0.05,
    "asr_human": 0.04,
    "text_qa": 0.10,
    "human_nothink_mixed_bridge": 0.03,
}
assert abs(sum(V18B_POOL_WEIGHTS.values()) - 1.0) < 1e-6


@contextmanager
def temporary_bf16_depth_decoder(depth_decoder: nn.Module, dev: str, dtype: torch.dtype):
    """Temporarily cast FP32 master DepthDecoder weights to BF16 for fast generation probes,
    then restore exact FP32 master weights in-place (preserving AdamW Parameter identity)."""
    fp32_sd = {k: v.detach().cpu().clone() for k, v in depth_decoder.state_dict().items()}
    param_ids_before = [id(p) for p in depth_decoder.parameters()]
    depth_decoder.to(dtype=dtype)
    depth_decoder.eval()
    try:
        yield
    finally:
        depth_decoder.to(dtype=torch.float32)
        depth_decoder.load_state_dict(
            {k: v.to(device=dev, dtype=torch.float32) for k, v in fp32_sd.items()}, strict=True
        )
        param_ids_after = [id(p) for p in depth_decoder.parameters()]
        assert param_ids_before == param_ids_after, "DepthDecoder Parameter identity changed across BF16 cast!"
        del fp32_sd


def load_v18b_datasets(
    v18b_dataset_dir: Path,
    v13_dataset_dir: Path,
    base_dataset_dir: Path,
    canary_meta_path: Path,
    seed: int,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, Any]],
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    Dict[str, Any],
]:
    def _load(p: Path) -> List[Dict[str, Any]]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    sqa_train = _load(v18b_dataset_dir / "v18b_sqa_train.jsonl")
    sqa_val = _load(v18b_dataset_dir / "v18b_sqa_val.jsonl")
    tts_train = _load(v18b_dataset_dir / "v18b_tts_train.jsonl")
    tts_val = _load(v18b_dataset_dir / "v18b_tts_val.jsonl")

    mm_train = _load(v13_dataset_dir / "minimind_train.jsonl")
    hum_devnas = _load(v13_dataset_dir / "human_disjoint.jsonl")
    base_train = _load(base_dataset_dir / "train.jsonl")
    base_val = _load(base_dataset_dir / "val.jsonl")

    enc_cache: Dict[str, torch.Tensor] = {}
    enc_cache.update(torch.load(base_dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "minimind_5k_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "human_disjoint_enc_cache.pt", map_location="cpu", weights_only=True))

    # ONLY Kokoro zf_039 12-codebook targets — ZERO Stock audio targets!
    codec_cache: Dict[str, torch.Tensor] = torch.load(
        v18b_dataset_dir / "v18b_kokoro_codec_cache.pt", map_location="cpu", weights_only=True
    )

    exact_norms, banned_subs, bench_norms = build_extended_leakage_guard(canary_meta_path)
    for _, s_txt in S01_TO_S10:
        exact_norms.add(_normalize_text(s_txt))
        zt = normalize_zh_for_cer(s_txt)
        if len(zt) >= 7:
            bench_norms.append(zt)

    pools: Dict[str, List[Dict[str, Any]]] = {k: [] for k in V18B_POOL_WEIGHTS}
    human_pool: List[Dict[str, Any]] = []

    for r in sqa_train:
        row = {
            "id": r["id"],
            "task": "speech_qa_nothink",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": r["codec_id"],
            "source": r.get("source", r["kind"]),
        }
        if r["kind"] == "open_sqa":
            pools["open_sqa"].append(row)
        else:
            pools["base_sqa"].append(row)

        # Keep clean de-boilerplated SQA texts at 1x in kokoro audio anchor + text_qa
        pools["kokoro_official_audio_tts"].append({
            "id": f"katts_{r['id']}",
            "task": "official_audio_tts",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
            "asst_codec_id": r["codec_id"],
        })
        pools["text_qa"].append({
            "id": f"tqa_{r['id']}",
            "task": "text_qa",
            "clip_id": None,
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    # `diverse_interleaved_tts` pool is dominated by our new high-diversity non-boilerplate TTS
    # (devnas human dialogue + BZNSYP balanced Mandarin + non-boilerplate Stage-1/V11 + backchannels)
    for r in tts_train:
        reps = 2 if r.get("is_backchannel") else 1
        for rep_i in range(reps):
            pools["diverse_interleaved_tts"].append({
                "id": f"itts_{rep_i}_{r['id']}",
                "task": "zh_tts_interleaved",
                "clip_id": None,
                "user_text": r["assistant_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": TTS_INTERLEAVED_ZH_SYS,
                "asst_codec_id": r["codec_id"],
            })
            pools["kokoro_official_audio_tts"].append({
                "id": f"katts_{rep_i}_{r['id']}",
                "task": "official_audio_tts",
                "clip_id": None,
                "user_text": r["assistant_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
                "asst_codec_id": r["codec_id"],
            })

    # Also add ~350 de-boilerplated base_sqa / open_sqa answers to diverse_interleaved_tts (~10% of itts pool)
    rng_sub = random.Random(seed + 77)
    sqa_sample = list(sqa_train)
    rng_sub.shuffle(sqa_sample)
    for r in sqa_sample[:350]:
        pools["diverse_interleaved_tts"].append({
            "id": f"itts_sqa_{r['id']}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": r["codec_id"],
        })

    # ASR & text_qa guardrails (strictly filtered against all benchmarks + S01-S10)
    for r in mm_train:
        ut = str(r.get("user_text") or "")
        if check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is not None:
            continue
        pools["asr_mm"].append({
            "id": f"v18b_asr_{r['clip_id']}",
            "task": "speech_asr",
            "clip_id": r["clip_id"],
            "user_text": ut,
            "assistant_text": ut,
            "system_prompt": ASR_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    for r in hum_devnas:
        ut = str(r.get("user_text") or "")
        if check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is not None:
            continue
        hr = {
            "id": f"v18b_hasr_{r['clip_id']}",
            "task": "speech_asr",
            "clip_id": r["clip_id"],
            "user_text": ut,
            "assistant_text": ut,
            "system_prompt": ASR_SYSTEM_PROMPT,
            "asst_codec_id": None,
        }
        pools["asr_human"].append(hr)
        human_pool.append(hr)

    for r in base_train:
        t = str(r["task"])
        ut = str(r.get("user_text") or "")
        at = str(r.get("assistant_text") or "")
        if (
            check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is not None
            or check_text_leakage(at, exact_norms, banned_subs, bench_norms) is not None
        ):
            continue
        if t == "speech_asr":
            row = dict(r)
            if row.get("source") == "human_duplex_corpus_asr":
                pools["asr_human"].append(row)
                human_pool.append(row)
            else:
                pools["asr_base_minimax"].append(row)
        elif t == "text_qa":
            pools["text_qa"].append(dict(r))

    for hr in human_pool:
        pools["human_nothink_mixed_bridge"].append({
            "id": f"v18b_hbr_{hr['clip_id']}",
            "task": "human_nothink_mixed_bridge",
            "clip_id": hr["clip_id"],
            "user_text": hr["user_text"],
            "assistant_text": "",
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    # Held-out val set (40 SQA + 40 diverse TTS in both interleaved & kokoro audio + base ASR)
    val_rows: List[Dict[str, Any]] = []
    for r in sqa_val:
        val_rows.append({
            "id": r["id"],
            "task": "speech_qa_nothink",
            "val_group": "v18b_sqa",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": r["codec_id"],
        })
    for r in tts_val:
        val_rows.append({
            "id": f"val_itts_{r['id']}",
            "task": "zh_tts_interleaved",
            "val_group": "v18b_tts_interleaved",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": r["codec_id"],
        })
        val_rows.append({
            "id": f"val_katts_{r['id']}",
            "task": "official_audio_tts",
            "val_group": "v18b_kokoro_audio",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
            "asst_codec_id": r["codec_id"],
        })
    for r in base_val:
        if r.get("task") == "speech_asr":
            ut = str(r.get("user_text") or "")
            if check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is None:
                row = dict(r)
                row["val_group"] = "base_asr"
                val_rows.append(row)

    rng = random.Random(seed)
    for k in pools:
        rng.shuffle(pools[k])
    stats = {
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "val_counts": {vg: sum(1 for r in val_rows if r["val_group"] == vg) for vg in sorted(set(r["val_group"] for r in val_rows))},
        "sampling_weights": V18B_POOL_WEIGHTS,
    }
    return pools, val_rows, enc_cache, codec_cache, stats


def compute_v18b_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: ArmAPromptBuilder,
    sigreg_fn: SubspaceSIGReg,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float,
    eos_frame_weight: float,
    cb0_weight: float,
    sigreg_weight: float,
    kl_temp: float,
    sqa_kl_alpha: float,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]],
    lam_listener_opf: float,
    tap_layer_idx: int,
    rng_gen: Optional[torch.Generator] = None,
    update_opf_bank: bool = True,
) -> Dict[str, Any]:
    task = str(row["task"])
    embed_layer = full_omni.language_model.embed_tokens
    n_audio_in = 0
    enc_768: Optional[torch.Tensor] = None
    if row.get("clip_id"):
        enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        n_audio_in = int(enc_768.shape[0])

    asst_frames = codec_cache[str(row["asst_codec_id"])] if row.get("asst_codec_id") else None
    input_ids_list, labels_list, audio_in_start, prompt_end, audio_out_codes = builder.build_nothink_example(
        row, n_audio_in=n_audio_in, asst_frames=asst_frames
    )

    ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    labels_t = torch.tensor([labels_list], dtype=torch.long, device=device)

    with torch.no_grad():
        inputs_embeds = embed_layer(ids_t).clone()
        if enc_768 is not None and audio_in_start is not None:
            audio_in_embeds = full_omni.model.audio_projector(enc_768).to(dtype=inputs_embeds.dtype)
            inputs_embeds[0, audio_in_start : audio_in_start + n_audio_in] = audio_in_embeds
        if audio_out_codes is not None:
            codes_dev = audio_out_codes.to(device=device)
            audio_out_embeds = full_omni.model.get_audio_out_embeds(codes_dev).to(dtype=inputs_embeds.dtype)
            out_pos = (ids_t[0] == builder.audio_out_token_id).nonzero(as_tuple=False).squeeze(-1)
            inputs_embeds[0, out_pos] = audio_out_embeds
        else:
            codes_dev = None
            out_pos = None

    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    if listener_opf is not None and audio_in_start is not None:
        h_tap, hidden = forward_hidden_with_tap(
            lora_wrapper, inputs_embeds=inputs_embeds, attention_mask=attn_mask, tap_layer_idx=tap_layer_idx
        )
    else:
        h_tap = None
        hidden = lora_wrapper.forward_hidden(
            inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
        )

    shift_labels = labels_t[:, 1:]
    valid_mask = shift_labels[0] != -100
    sup_hidden = hidden[0, :-1][valid_mask]
    sup_targets = shift_labels[0][valid_mask]
    s_logits = full_omni.lm_head(sup_hidden).float()
    ce_loss = F.cross_entropy(s_logits, sup_targets)

    kl_loss_val: Optional[float] = None
    if task == "speech_qa_nothink" and sqa_kl_alpha > 0.0:
        ans_tok_ids = builder.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False)
        n_ans = len(ans_tok_ids)
        if n_ans > 0 and sup_targets.shape[0] >= (1 + n_ans):
            txt_p = builder._get_text_prompt_ids(str(row["system_prompt"]), str(row["user_text"]), enable_thinking=False)
            txt_plen = len(txt_p)
            txt_ids = torch.tensor([txt_p + ans_tok_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                t_emb = embed_layer(txt_ids)
                t_mask = torch.ones((1, txt_ids.shape[1]), dtype=torch.long, device=device)
                lora_wrapper._set_lora_enabled(False)
                h_t = lora_wrapper.forward_hidden(
                    inputs_embeds=t_emb, attention_mask=t_mask, past_key_values=None, use_checkpointing=False
                )
                t_logits = full_omni.lm_head(h_t[0, txt_plen - 1 : -1]).float()
                lora_wrapper._set_lora_enabled(True)
            kl_ans = kl_distill_logits(s_logits[1 : 1 + n_ans], t_logits, temperature=kl_temp)
            kl_loss_val = float(kl_ans.detach().item())
            text_loss = (1.0 - sqa_kl_alpha) * ce_loss + sqa_kl_alpha * kl_ans
        else:
            text_loss = ce_loss
    elif task == "text_qa":
        with torch.no_grad():
            lora_wrapper._set_lora_enabled(False)
            h_t = lora_wrapper.forward_hidden(
                inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
            )
            t_logits = full_omni.lm_head(h_t[0, :-1][valid_mask]).float()
            lora_wrapper._set_lora_enabled(True)
        kl_txt = kl_distill_logits(s_logits, t_logits, temperature=kl_temp)
        kl_loss_val = float(kl_txt.detach().item())
        text_loss = 0.85 * kl_txt + 0.15 * ce_loss
    elif task == "official_audio_tts":
        text_loss = 0.10 * ce_loss
    else:
        text_loss = ce_loss

    total_loss = text_loss
    audio_loss_val: Optional[float] = None
    sigreg_val: Optional[float] = None
    if codes_dev is not None and out_pos is not None and int(codes_dev.shape[0]) > 0:
        n_frames = int(codes_dev.shape[0])
        # DepthDecoder runs in FP32 master weights! Cast latents cleanly to FP32.
        dd_dtype = next(full_omni.model.depth_decoder.parameters()).dtype
        latents = hidden[0, out_pos - 1].to(dtype=dd_dtype)
        if rng_gen is not None:
            ratio = torch.rand((n_frames, 1), generator=rng_gen).to(device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), generator=rng_gen).to(device=device) < ratio
        else:
            ratio = torch.rand((n_frames, 1), device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), device=device) < ratio
        masked |= ~masked.any(-1, keepdim=True)
        is_eos_row = (codes_dev == builder.audio_eos_code).all(-1, keepdim=True)
        masked |= is_eos_row

        dd_logits = full_omni.model.depth_decoder(latents, codes_dev, masked)
        per_cb_loss = F.cross_entropy(dd_logits.transpose(1, 2).float(), codes_dev, reduction="none")
        cb_w = torch.ones((1, builder.num_codebooks), device=device, dtype=torch.float32)
        cb_w[0, 0] = float(cb0_weight)
        eos_w = torch.where(is_eos_row, float(eos_frame_weight), 1.0)
        weights = masked.float() * cb_w * eos_w
        audio_loss = (per_cb_loss * weights).sum() / weights.sum().clamp_min(1.0)
        audio_loss_val = float(audio_loss.detach().item())
        total_loss = total_loss + float(audio_loss_weight) * audio_loss

        if sigreg_weight > 0.0:
            sr = sigreg_fn(latents.float())
            sigreg_val = float(sr.detach().item())
            total_loss = total_loss + float(sigreg_weight) * sr

    if (
        listener_opf is not None
        and h_tap is not None
        and text_tgt_cache is not None
        and audio_in_start is not None
        and n_audio_in > 0
        and lam_listener_opf > 0.0
    ):
        key = (str(row["system_prompt"]), str(row["user_text"]))
        if key in text_tgt_cache:
            ctx_16, slot_ids = extract_listener_16_states(
                h_tap, hidden, audio_in_start, audio_in_start + n_audio_in, prompt_end, n_suffix_slots=7
            )
            tgt_16 = text_tgt_cache[key].to(device=device, dtype=torch.float32)
            l_out = listener_opf.compute_loss(ctx_16, tgt_16, slot_ids, update_bank=update_opf_bank)
            total_loss = total_loss + float(lam_listener_opf) * l_out["total"]

    return {
        "loss": total_loss,
        "text_loss": float(text_loss.detach().item()),
        "kl_loss": kl_loss_val,
        "audio_loss": audio_loss_val,
        "sigreg": sigreg_val,
    }


@torch.no_grad()
def evaluate_v18b_probes(
    full_omni: Any,
    processor: Any,
    lora_wrapper: DuplexT1LoRAModel,
    stock_ap_ref: Dict[str, torch.Tensor],
    v13_ap_ref: Dict[str, torch.Tensor],
    codec: Any,
    k0_profiles: Dict[str, Dict[str, Any]],
    device: str,
    dtype: torch.dtype,
    *,
    include_s10: bool = True,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run BOTH (a) 4-sent Kokoro pure `audio` guardrail AND (b) `TTS01-05` + `S01-S10` `interleaved` probes."""
    lora_wrapper.eval()
    full_omni.eval()
    eos_code = int(full_omni.config.audio_eos_code)

    with temporary_bf16_depth_decoder(full_omni.model.depth_decoder, device, dtype):
        # 1. 4-sent Kokoro pure `audio` guardrail
        aud_items = []
        for tag, sent in KOKORO_PROBE_4:
            conv = [{"role": "system", "content": OFFICIAL_TTS_ZH_FEMALE}, {"role": "user", "content": sent}]
            batch = processor.apply_chat_template(
                conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
            )
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            torch.manual_seed(seed)
            if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
                torch.mps.manual_seed(seed)
            out = full_omni.generate(
                **batch,
                max_new_tokens=220,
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
                n16 = max(1, int(round(len(wav24) * 16000.0 / 24000.0)))
                pcm16 = np.interp(np.linspace(0.0, max(0, len(wav24) - 1), n16), np.arange(len(wav24)), wav24).astype(np.float32)
            else:
                wav24 = np.zeros(0, dtype=np.float32)
                pcm16 = np.zeros(1600, dtype=np.float32)
            aud_items.append((tag, sent, wav24, pcm16, len(frames), hit_eos))

        # 2. Interleaved probes: TTS01-05 + (optionally) S01-S10
        int_specs: List[Tuple[str, str, str]] = [("TTS5", tid, s) for tid, s in FIXED_TTS_OOD_SENTENCES]
        if include_s10:
            int_specs.extend([("S10", sid, s) for sid, s in S01_TO_S10])
        int_items = []
        for grp, iid, sent in int_specs:
            conv = [{"role": "system", "content": TTS_INTERLEAVED_ZH_SYS}, {"role": "user", "content": sent}]
            batch = processor.apply_chat_template(
                conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
            )
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            torch.manual_seed(seed)
            if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
                torch.mps.manual_seed(seed)
            out = full_omni.generate(
                **batch,
                max_new_tokens=360,
                generation_mode="interleaved",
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
                n16 = max(1, int(round(len(wav24) * 16000.0 / 24000.0)))
                pcm16 = np.interp(np.linspace(0.0, max(0, len(wav24) - 1), n16), np.arange(len(wav24)), wav24).astype(np.float32)
            else:
                pcm16 = np.zeros(1600, dtype=np.float32)
            int_items.append((grp, iid, sent, pcm16, len(frames), hit_eos))

        # Score ALL items with frozen unmodified Stock ASR (disable LM LoRA + restore Stock AudioProjector temporarily)
        lora_wrapper._set_lora_enabled(False)
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=device, dtype=dtype) for k, v in stock_ap_ref.items()}, strict=True
        )
        try:
            a_cers, a_mfccs, a_logmels, a_f0s = [], [], [], []
            a_eos = 0
            per_a: Dict[str, Any] = {}
            for tag, sent, wav24, pcm16, nf, hit_eos in aud_items:
                hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, pcm16, device=device) if nf > 0 else ""
                cer = round(float(zh_cer(sent, hyp)), 4) if nf > 0 else 1.0
                prof = extract_acoustic_profile(wav24, sent)
                mc = cosine_sim(prof["mfcc_mean"], k0_profiles[tag]["mfcc_mean"])
                lmc = cosine_sim(prof["logmel_mean"], k0_profiles[tag]["logmel_mean"])
                a_cers.append(cer); a_mfccs.append(mc); a_logmels.append(lmc)
                if prof["f0_mean_hz"] > 0:
                    a_f0s.append(prof["f0_mean_hz"])
                if hit_eos:
                    a_eos += 1
                per_a[tag] = {"frames": nf, "hit_eos": hit_eos, "cer": cer, "mfcc_cos": mc, "logmel_cos": lmc, "f0_hz": prof["f0_mean_hz"], "asr": hyp}

            tts5_cers, s10_cers = [], []
            tts5_eos, s10_eos = 0, 0
            per_int: Dict[str, Any] = {}
            for grp, iid, sent, pcm16, nf, hit_eos in int_items:
                hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, pcm16, device=device) if nf > 0 else ""
                cer = round(float(zh_cer(sent, hyp)), 4) if nf > 0 else 1.0
                per_int[iid] = {"group": grp, "frames": nf, "hit_eos": hit_eos, "cer": cer, "asr": hyp}
                if grp == "TTS5":
                    tts5_cers.append(cer)
                    if hit_eos:
                        tts5_eos += 1
                else:
                    s10_cers.append(cer)
                    if hit_eos:
                        s10_eos += 1
        finally:
            full_omni.model.audio_projector.load_state_dict(
                {k: v.to(device=device, dtype=dtype) for k, v in v13_ap_ref.items()}, strict=True
            )
            lora_wrapper._set_lora_enabled(True)

    mean_a_cer = round(float(np.mean(a_cers)), 4)
    mean_mfcc = round(float(np.mean(a_mfccs)), 4)
    mean_logmel = round(float(np.mean(a_logmels)), 4)
    guard_m = {
        "kokoro_audio_4sent_cer_mean": mean_a_cer,
        "kokoro_audio_eos_rate": round(a_eos / max(1, len(aud_items)), 4),
        "mfcc_cos_vs_k0_mean": mean_mfcc,
        "logmel_cos_vs_k0_mean": mean_logmel,
        "f0_mean_hz": round(float(np.mean(a_f0s)), 1) if a_f0s else 0.0,
        "guardrail_pass": bool(mean_a_cer < 0.05 and a_eos == len(aud_items) and mean_mfcc >= 0.992 and mean_logmel >= 0.992),
        "per_sentence": per_a,
    }
    int_m = {
        "tts5_interleaved_cer_mean": round(float(np.mean(tts5_cers)), 4),
        "tts5_interleaved_cer_median": round(float(np.median(tts5_cers)), 4),
        "tts5_interleaved_eos_rate": round(tts5_eos / max(1, len(tts5_cers)), 4),
        "s10_interleaved_cer_mean": round(float(np.mean(s10_cers)), 4) if s10_cers else None,
        "s10_interleaved_cer_median": round(float(np.median(s10_cers)), 4) if s10_cers else None,
        "s10_interleaved_eos_rate": round(s10_eos / max(1, len(s10_cers)), 4) if s10_cers else None,
        "per_sentence": per_int,
    }
    return guard_m, int_m


@torch.no_grad()
def evaluate_v18b_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: ArmAPromptBuilder,
    sigreg_fn: SubspaceSIGReg,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float,
    eos_frame_weight: float,
    cb0_weight: float,
    sigreg_weight: float,
    kl_temp: float,
    sqa_kl_alpha: float,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]],
    lam_listener_opf: float,
    tap_layer_idx: int,
) -> Dict[str, float]:
    lora_wrapper.eval()
    full_omni.model.depth_decoder.eval()
    if listener_opf is not None:
        listener_opf.eval()
    gen = torch.Generator(device="cpu").manual_seed(987654321)
    sqa_a, sqa_kl, itts_a, katts_a, asr_t, srs = [], [], [], [], [], []
    for row in val_rows:
        out = compute_v18b_loss(
            full_omni, lora_wrapper, builder, sigreg_fn, row, enc_cache, codec_cache, device, dtype,
            audio_loss_weight=audio_loss_weight, eos_frame_weight=eos_frame_weight, cb0_weight=cb0_weight,
            sigreg_weight=sigreg_weight, kl_temp=kl_temp, sqa_kl_alpha=sqa_kl_alpha,
            listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
            lam_listener_opf=lam_listener_opf, tap_layer_idx=tap_layer_idx,
            rng_gen=gen, update_opf_bank=False,
        )
        vg = str(row["val_group"])
        if vg == "v18b_sqa":
            if out["audio_loss"] is not None: sqa_a.append(out["audio_loss"])
            if out["kl_loss"] is not None: sqa_kl.append(out["kl_loss"])
        elif vg == "v18b_tts_interleaved" and out["audio_loss"] is not None:
            itts_a.append(out["audio_loss"])
        elif vg == "v18b_kokoro_audio" and out["audio_loss"] is not None:
            katts_a.append(out["audio_loss"])
        elif vg == "base_asr":
            asr_t.append(out["text_loss"])
        if out["sigreg"] is not None:
            srs.append(out["sigreg"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_sqa, m_itts, m_katts, m_kl, m_asr = _m(sqa_a), _m(itts_a), _m(katts_a), _m(sqa_kl), _m(asr_t)
    sel = round(0.40 * m_sqa + 0.35 * m_itts + 0.10 * m_katts + 0.08 * m_kl + 0.07 * m_asr, 4)
    return {
        "val_sqa_audio": m_sqa,
        "val_itts_audio": m_itts,
        "val_kokoro_audio": m_katts,
        "val_sqa_kl": m_kl,
        "val_asr_loss": m_asr,
        "val_sigreg": _m(srs),
        "val_sel_score": sel,
    }


def save_v18b_checkpoint(
    out_dir: Path,
    *,
    stage: str,
    step: int,
    lora_wrapper: DuplexT1LoRAModel,
    audio_projector: nn.Module,
    depth_decoder: nn.Module,
    v17_dd_ref: Dict[str, torch.Tensor],
    metrics: Dict[str, Any],
    args_dict: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lm_tensors: Dict[str, torch.Tensor] = {}
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            pfx = f"lm.layers.{l_idx}.{proj_name}"
            lm_tensors[f"{pfx}.lora_a"] = lora.lora_a.detach().to("cpu", dtype=torch.float32).contiguous()
            lm_tensors[f"{pfx}.lora_b"] = lora.lora_b.detach().to("cpu", dtype=torch.float32).contiguous()
    lm_path = out_dir / "lm_adapter.safetensors"
    save_safetensors(lm_tensors, str(lm_path))

    ap_tensors = {k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in audio_projector.state_dict().items()}
    ap_path = out_dir / "audio_projector.safetensors"
    save_safetensors(ap_tensors, str(ap_path))

    # Save full DepthDecoder in clean BF16 matching Stock schema (64 tensors)
    dd_tensors = {k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in depth_decoder.state_dict().items()}
    assert set(dd_tensors.keys()) == set(v17_dd_ref.keys()), "DepthDecoder key mismatch!"
    dd_path = out_dir / "depth_decoder.safetensors"
    save_safetensors(dd_tensors, str(dd_path))

    dd_diff_v17 = max(float((dd_tensors[k].float() - v17_dd_ref[k].float()).abs().max().item()) for k in v17_dd_ref)
    dd_emb_diff_v17 = max(
        float((dd_tensors[k].float() - v17_dd_ref[k].float()).abs().max().item())
        for k in v17_dd_ref if k.startswith("depth_embeddings.")
    )

    cfg = {
        "format": "lfm3-v18b-kokoro-duplex-v1",
        "stage": stage,
        "step": int(step),
        "base_model": str(MODEL_DIR),
        "lm_lora_rank": int(lora_wrapper.rank),
        "lm_lora_alpha": float(lora_wrapper.alpha),
        "lm_adapter_file": "lm_adapter.safetensors",
        "lm_adapter_sha256": _sha256_file(lm_path),
        "lm_adapter_size_mb": round(lm_path.stat().st_size / (1024.0 * 1024.0), 2),
        "audio_projector_file": "audio_projector.safetensors",
        "audio_projector_sha256": _sha256_file(ap_path),
        "audio_projector_size_mb": round(ap_path.stat().st_size / (1024.0 * 1024.0), 2),
        "depth_decoder_file": "depth_decoder.safetensors",
        "depth_decoder_sha256": _sha256_file(dd_path),
        "depth_decoder_size_mb": round(dd_path.stat().st_size / (1024.0 * 1024.0), 2),
        "full_depth_decoder_unfrozen": True,
        "depth_embeddings_unfrozen": True,
        "dd_max_abs_diff_vs_v17_k2": round(dd_diff_v17, 6),
        "dd_emb_max_abs_diff_vs_v17_k2": round(dd_emb_diff_v17, 6),
        "stock_audio_replay_used": False,
        "metrics": metrics,
        "train_args": {k: (str(v) if isinstance(v, Path) else v) for k, v in args_dict.items()},
    }
    (out_dir / "v18b_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2 (V18b): Relaxed Stage 2b Interleaved Convergence Trainer (3,600 steps).")
    parser.add_argument("--v18-stage2a-ckpt", type=Path, default=DEFAULT_V18_STAGE2A_CKPT)
    parser.add_argument("--v13a-ckpt", type=Path, default=DEFAULT_V13A_V2_CKPT)
    parser.add_argument("--v17-k2-ckpt", type=Path, default=DEFAULT_V17_K2_CKPT)
    parser.add_argument("--v18b-dataset-dir", type=Path, default=DEFAULT_V18B_DATASET)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--canary-meta", type=Path, default=DEFAULT_CANARY_META)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lr", type=float, default=6.0e-5)
    parser.add_argument("--dd-lr", type=float, default=3.2e-5)
    parser.add_argument("--emb-lr", type=float, default=1.0e-5)
    parser.add_argument("--dd-l2-anchor", type=float, default=1.0e-3)
    parser.add_argument("--opf-lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=600)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--audio-loss-weight", type=float, default=1.0)
    parser.add_argument("--eos-frame-weight", type=float, default=0.50)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--sigreg-weight", type=float, default=0.02)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--sqa-kl-alpha", type=float, default=0.55)
    parser.add_argument("--lam-listener-opf", type=float, default=0.25)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.warmup_steps = 1
        args.eval_every = 2
        args.log_every = 1

    t_all = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)
    out_root = args.out_root / ("smoke" if args.smoke else "")
    out_root.mkdir(parents=True, exist_ok=True)

    # Verify V18b dataset hard gates passed before training!
    manifest_p = args.v18b_dataset_dir / "dataset_manifest.json"
    assert manifest_p.is_file(), f"Missing dataset_manifest.json at {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["hard_gates"]["ALL_GATES_PASSED"], f"Dataset hard gates failed: {manifest['hard_gates']}"
    print(f"[V18b Init] Dataset manifest gates ALL PASSED: {json.dumps(manifest['v18_vs_v18b_comparison'])}", flush=True)

    k0_profiles = ensure_k0_probe4_profiles(args.out_root / "k0_probe4_wavs")
    pools, val_rows, enc_cache, codec_cache, data_stats = load_v18b_datasets(
        args.v18b_dataset_dir, args.v13_dataset_dir, args.base_dataset_dir, args.canary_meta, args.seed
    )
    print(f"[V18b Init] Training pools: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    # ---------- Assemble Starting Line from V18 Stage 2a Best ----------
    s2a_cfg = json.loads((args.v18_stage2a_ckpt / "v18_config.json").read_text(encoding="utf-8"))
    v17_cfg = json.loads((args.v17_k2_ckpt / "v17_config.json").read_text(encoding="utf-8"))

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    stock_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    stock_ap_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}

    # 1) Load exact V17 Arm K2 DepthDecoder reference (origin for L2 anchor!) & Stage 2a DD
    v17_dd_ref = load_safetensors(str(args.v17_k2_ckpt / v17_cfg["depth_decoder_file"]), device="cpu")
    s2a_dd_sd = load_safetensors(str(args.v18_stage2a_ckpt / s2a_cfg["depth_decoder_file"]), device="cpu")
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in s2a_dd_sd.items()}, strict=True
    )
    diff_vs_stock = _depth_decoder_max_abs_diff(full_omni.model.depth_decoder, stock_dd_ref)
    diff_vs_v17 = _depth_decoder_max_abs_diff(full_omni.model.depth_decoder, v17_dd_ref)
    assert diff_vs_stock > 0.0 and diff_vs_v17 == 0.0, f"Stage 2a DD mismatch: vs_stock={diff_vs_stock}, vs_v17={diff_vs_v17}"

    # 2) Load & FREEZE V13a-v2 AudioProjector from Stage 2a
    ap_sd = load_safetensors(str(args.v18_stage2a_ckpt / s2a_cfg["audio_projector_file"]), device="cpu")
    full_omni.model.audio_projector.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in ap_sd.items()}, strict=True
    )
    full_omni.model.audio_projector.eval()
    for p in full_omni.model.audio_projector.parameters():
        p.requires_grad_(False)
    v13_ap_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
    assert verify_audio_projector_stock_schema(full_omni.model.audio_projector)["passed"]

    # 3) Mount LM LoRA r=32 warm-started from V18 Stage 2a best (NO DD LoRA; full DD is directly unfrozen in FP32!)
    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(s2a_cfg["lm_lora_rank"]),
        alpha=float(s2a_cfg["lm_lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    lm_2a_sd = load_safetensors(str(args.v18_stage2a_ckpt / s2a_cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_2a_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_2a_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    # Starting-line E09 streaming ASR audit (before FP32 DD cast)
    ood_samples, _, _ = RD.build_samples()
    e09_s = next(s for s in ood_samples if s["sample_id"] == "test_E09_open_qa")
    e09_enc768 = extract_pre_projector_stream_768(full_omni, processor, e09_s["wav_16k"], dev, dtype)
    e09_asr_0 = run_nothink_audio_text_gen(full_omni, processor, e09_s["wav_16k"], e09_enc768, ASR_SYSTEM_PROMPT, dev, dtype)["text"]
    e09_cer_0 = round(float(zh_cer(e09_s["user_text"], e09_asr_0)), 4)
    has_kr_0 = any("\uac00" <= ch <= "\ud7a3" for ch in e09_asr_0)
    print(
        f"[V18b Start Audit] Resumed V18 Stage2a best | DD vs_stock={diff_vs_stock:.4f} vs_v17={diff_vs_v17:.1f} | "
        f"E09 ASR cer={e09_cer_0:.4f} korean={has_kr_0} hyp={e09_asr_0!r}",
        flush=True,
    )
    assert not has_kr_0 and e09_cer_0 <= 0.25, f"Starting line E09 ASR failed: {e09_cer_0} / {e09_asr_0}"

    # 4) Cast FULL DepthDecoder to FP32 master weights & unfreeze ALL 64 tensors (2 groups: dd_main + dd_emb)!
    dd = full_omni.model.depth_decoder
    dd.to(dtype=torch.float32)
    dd_main_params: List[nn.Parameter] = []
    dd_emb_params: List[nn.Parameter] = []
    for name, p in dd.named_parameters():
        p.requires_grad_(True)
        if name.startswith("depth_embeddings."):
            dd_emb_params.append(p)
        else:
            dd_main_params.append(p)
    v17_dd_ref_dev = {name: v17_dd_ref[name].to(device=dev, dtype=torch.float32) for name, _ in dd.named_parameters()}
    n_dd_main = sum(p.numel() for p in dd_main_params)
    n_dd_emb = sum(p.numel() for p in dd_emb_params)
    print(
        f"[V18b Full FP32 DepthDecoder] Unfrozen dd_main={n_dd_main/1e6:.2f}M (lr={args.dd_lr:.1e}), "
        f"dd_emb={n_dd_emb/1e6:.2f}M (lr={args.emb_lr:.1e}), L2_to_V17_K2={args.dd_l2_anchor:.1e}",
        flush=True,
    )
    assert n_dd_main > 50_000_000 and n_dd_emb > 10_000_000

    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    builder = ArmAPromptBuilder(processor, full_omni.config)
    sigreg_fn = SubspaceSIGReg(num_slices=256, num_knots=17).to(dev)

    d_model = int(full_omni.config.text_config.hidden_size)
    opf_cfg = DuplexOpfConfig(
        state_dim=d_model, num_factors=args.opf_k, factor_dim=d_model // args.opf_k,
        tap_layer_idx=args.tap_layer_idx, qr_retraction_frequency=10,
        decorrelation_weight=0.15, bank_size=128, seed=args.seed,
    )
    listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    if (args.v13a_ckpt / "jepa_opf_listener.pt").is_file():
        saved_l = torch.load(args.v13a_ckpt / "jepa_opf_listener.pt", map_location="cpu", weights_only=True)
        listener_opf.load_state_dict(saved_l["listener_opf"], strict=True)
    cache_p = args.v13_dataset_dir / "stock_text_targets_v13a_L18_L24.pt"
    text_tgt_cache = torch.load(cache_p, map_location="cpu", weights_only=True) if cache_p.is_file() else {}

    lm_params = [p for lmap in lora_wrapper.loras.values() for l in lmap.values() for p in (l.lora_a, l.lora_b)]
    opf_params = [p for p in listener_opf.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
            {"params": dd_main_params, "lr": args.dd_lr, "weight_decay": 0.0, "name": "dd_main"},
            {"params": dd_emb_params, "lr": args.emb_lr, "weight_decay": 0.0, "name": "dd_emb"},
            {"params": opf_params, "lr": args.opf_lr, "weight_decay": 0.0, "name": "opf"},
        ]
    )
    all_trainable = lm_params + dd_main_params + dd_emb_params + opf_params

    def _lr_scale(step: int) -> float:
        if step <= args.warmup_steps:
            return max(0.05, float(step) / float(max(1, args.warmup_steps)))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    pool_names = list(V18B_POOL_WEIGHTS.keys())
    pool_probs = [V18B_POOL_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + 300)

    ckpt_root = out_root / "ckpt_v18b_final"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    best_dir = ckpt_root / "best"
    log_path = ckpt_root / "train_log.jsonl"
    best_score = float("inf")
    best_step = 0
    t0 = time.perf_counter()

    win_tot, win_aud, win_sr, win_kl, win_l2 = [], [], [], [], []
    print(f"\n==================== V18b STAGE 2b RELAXED INTERLEAVED TRAINING ({args.steps} STEPS) ====================", flush=True)
    for step in range(1, args.steps + 1):
        lora_wrapper.train()
        dd.train()
        listener_opf.train()
        sc = _lr_scale(step)
        for pg in optimizer.param_groups:
            if pg["name"] == "lm_lora":
                pg["lr"] = args.lm_lr * sc
            elif pg["name"] == "dd_main":
                pg["lr"] = args.dd_lr * sc
            elif pg["name"] == "dd_emb":
                pg["lr"] = args.emb_lr * sc
            else:
                pg["lr"] = args.opf_lr * sc

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            pname = rng.choices(pool_names, weights=pool_probs, k=1)[0]
            arr = pools[pname]
            row = arr[pool_cursors[pname] % len(arr)]
            pool_cursors[pname] += 1
            out = compute_v18b_loss(
                full_omni, lora_wrapper, builder, sigreg_fn, row, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight,
                cb0_weight=args.cb0_weight, sigreg_weight=args.sigreg_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
                update_opf_bank=True,
            )
            loss_micro = out["loss"] / float(args.grad_accum)
            loss_micro.backward()
            win_tot.append(float(out["loss"].detach().item()))
            if out["audio_loss"] is not None: win_aud.append(out["audio_loss"])
            if out["sigreg"] is not None: win_sr.append(out["sigreg"])
            if out["kl_loss"] is not None: win_kl.append(out["kl_loss"])

        # Explicit L2 origin anchor pulling FULL DepthDecoder back toward V17 Arm K2 (NOT Stock!)
        if args.dd_l2_anchor > 0.0:
            l2_terms = [(p - v17_dd_ref_dev[n]).pow(2).mean() for n, p in dd.named_parameters() if p.requires_grad]
            l2_reg = torch.stack(l2_terms).sum() * float(args.dd_l2_anchor)
            l2_reg.backward()
            win_l2.append(float(l2_reg.detach().item()))

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        listener_opf.after_optimizer_step(step)

        if step % args.log_every == 0 or step == 1:
            el = time.perf_counter() - t0
            print(
                f"  [V18b {step:04d}/{args.steps}] lm={args.lm_lr*sc:.2e} dd={args.dd_lr*sc:.2e} emb={args.emb_lr*sc:.2e} "
                f"tot={np.mean(win_tot):.4f} aud={np.mean(win_aud) if win_aud else 0:.4f} "
                f"sr={np.mean(win_sr) if win_sr else 0:.4f} kl={np.mean(win_kl) if win_kl else 0:.4f} "
                f"l2={np.mean(win_l2) if win_l2 else 0:.5f} ({el:.1f}s)",
                flush=True,
            )
            win_tot.clear(); win_aud.clear(); win_sr.clear(); win_kl.clear(); win_l2.clear()

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_v18b_val(
                full_omni, lora_wrapper, builder, sigreg_fn, val_rows, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight,
                cb0_weight=args.cb0_weight, sigreg_weight=args.sigreg_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
            )
            guard_m, int_m = evaluate_v18b_probes(
                full_omni, processor, lora_wrapper, stock_ap_ref, v13_ap_ref, codec, k0_profiles, dev, dtype,
                include_s10=(not args.smoke), seed=42,
            )
            rec = {
                "stage": "V18b_Stage2b",
                "step": step,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "val": val_m,
                "kokoro_audio_guardrail": guard_m,
                "interleaved_probe": int_m,
            }
            with log_path.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            s10_str = f" S10_int={int_m['s10_interleaved_cer_mean']:.4f}" if int_m["s10_interleaved_cer_mean"] is not None else ""
            print(
                f"  [V18b EVAL {step:04d}] val_sel={val_m['val_sel_score']:.4f} "
                f"(sqa={val_m['val_sqa_audio']:.4f} itts={val_m['val_itts_audio']:.4f} katts={val_m['val_kokoro_audio']:.4f} kl={val_m['val_sqa_kl']:.4f}) | "
                f"K0_aud: cer={guard_m['kokoro_audio_4sent_cer_mean']:.4f} mfcc={guard_m['mfcc_cos_vs_k0_mean']:.4f} "
                f"logmel={guard_m['logmel_cos_vs_k0_mean']:.4f} pass={guard_m['guardrail_pass']} | "
                f"TTS5_int={int_m['tts5_interleaved_cer_mean']:.4f}{s10_str}",
                flush=True,
            )

            # Selection objective: strictly prefer K0 audio guardrail pass, then joint val_sel + interleaved CER
            penalty = 0.0 if guard_m["guardrail_pass"] else (2.0 + max(0.0, guard_m["kokoro_audio_4sent_cer_mean"] - 0.05) * 10.0)
            s10_c = int_m["s10_interleaved_cer_mean"] if int_m["s10_interleaved_cer_mean"] is not None else int_m["tts5_interleaved_cer_mean"]
            cand_sc = val_m["val_sel_score"] + 0.40 * int_m["tts5_interleaved_cer_mean"] + 0.40 * s10_c + penalty
            if cand_sc < best_score:
                best_score = cand_sc
                best_step = step
                save_v18b_checkpoint(
                    best_dir,
                    stage="V18b_Stage2b",
                    step=step,
                    lora_wrapper=lora_wrapper,
                    audio_projector=full_omni.model.audio_projector,
                    depth_decoder=dd,
                    v17_dd_ref=v17_dd_ref,
                    metrics=rec,
                    args_dict=vars(args),
                )
                print(
                    f"    -> New V18b BEST at step {step} (cand_sc={cand_sc:.4f}, "
                    f"TTS5_int={int_m['tts5_interleaved_cer_mean']:.4f}{s10_str}, guard_pass={guard_m['guardrail_pass']})",
                    flush=True,
                )

    print(f"[V18b Stage2b DONE] best_step={best_step}, elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    # Final gatekeeper check on best checkpoint: 7/7 pure-text QA + E09 streaming ASR (zero Korean)
    if not args.smoke:
        print("\n==================== V18b FINAL GATEKEEPER CHECK (7/7 Text QA + E09 ASR) ====================", flush=True)
        lora_wrapper.unwrap_from_base()
        del lora_wrapper
        gc.collect()

        b_cfg = json.loads((best_dir / "v18b_config.json").read_text(encoding="utf-8"))
        dd.to(dtype=dtype)
        dd.load_state_dict(
            {k: v.to(device=dev, dtype=dtype) for k, v in load_safetensors(str(best_dir / b_cfg["depth_decoder_file"])).items()},
            strict=True,
        )
        lw_chk = DuplexT1LoRAModel(
            full_omni.language_model, full_omni.lm_head,
            rank=int(b_cfg["lm_lora_rank"]), alpha=float(b_cfg["lm_lora_alpha"]),
            depth_decoder=None, depth_lora_rank=0, system_prompt="", layout="p1a_interleaved", base_model_name=str(MODEL_DIR),
        )
        lm_f = load_safetensors(str(best_dir / b_cfg["lm_adapter_file"]), device="cpu")
        with torch.no_grad():
            for l_idx, lmap in lw_chk.loras.items():
                for proj_name, lora in lmap.items():
                    pfx = f"lm.layers.{l_idx}.{proj_name}"
                    lora.lora_a.data.copy_(lm_f[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                    lora.lora_b.data.copy_(lm_f[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
        lw_chk.merge_into_base()
        lw_chk.eval()

        tqa_pass = 0
        tqa_details = {}
        for s in ood_samples:
            resp = run_nothink_text_qa(full_omni, processor, s["user_text"], dev)
            ev = classify_qa_response(s["sample_id"], s["user_text"], resp, s["gt_assistant_text"])
            if ev["on_topic_direct_zh"]:
                tqa_pass += 1
            tqa_details[s["sample_id"]] = {"tag": s["tag"], "response": resp, **ev}

        e09_asr_f = run_nothink_audio_text_gen(full_omni, processor, e09_s["wav_16k"], e09_enc768, ASR_SYSTEM_PROMPT, dev, dtype)["text"]
        e09_cer_f = round(float(zh_cer(e09_s["user_text"], e09_asr_f)), 4)
        e09_kr_f = any("\uac00" <= ch <= "\ud7a3" for ch in e09_asr_f)
        gate_out = {
            "text_qa_passed": tqa_pass,
            "text_qa_total": len(ood_samples),
            "e09_stream_asr_cer": e09_cer_f,
            "e09_has_korean": e09_kr_f,
            "e09_asr_hyp": e09_asr_f,
            "text_qa_details": tqa_details,
        }
        (best_dir / "final_gatekeeper.json").write_text(json.dumps(gate_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[V18b Final Gatekeeper] TextQA={tqa_pass}/{len(ood_samples)} | E09 ASR cer={e09_cer_f:.4f} korean={e09_kr_f} hyp={e09_asr_f!r}",
            flush=True,
        )

    print(f"\n[V18b STEP 2 ALL DONE] total_sec={time.perf_counter() - t_all:.1f}s -> {best_dir}", flush=True)


if __name__ == "__main__":
    main()
