#!/usr/bin/env python3
"""Stage 13a (`V13a_listener`): Scaled 5.5k+ No-Think Chinese Listener + JEPA-Anything OPF.

Starts from clean stock `/Users/goooice/models/LiquidAI/LFM3-Omni-2B` with:
  - Fresh `LM LoRA` (`rank=32, alpha=64`, 32.21M trainable params) — zero residual `<think>` habit
  - Optional gentle `AudioProjector` tuning (`5.77M`, 6 tensors verified 1:1 with `model.safetensors`)
    so continuous 160 ms streaming Mandarin features align directly onto the Chinese text manifold
    and suppress cross-lingual phoneme confusion (`E09`)
  - Frozen `AudioEncoder` and frozen `DepthDecoder` (Stage 13a is pure listening & No-Think reasoning!)
  - Training-only `ListenerCrossModalOPFHead` (`K=8, r=256, d=2048`, 0 runtime params at export)
    aligning online continuous `<|audio|>` states (`L18` + `L24`) to precomputed frozen stock
    pure-text `sg(h_text)` states across ~6,100+ zero-leakage utterances.

Multi-task sampling mixture:
  - 60% `speech_qa_text` (No-Think continuous 160 ms Chinese speech -> direct Chinese text reply):
      85% `devnas` MiniMind-O (~5,500 pairs) + 15% existing zero-leakage MiniMax multi-voice (613 pairs)
  - 20% `speech_asr` (continuous 160 ms streaming Chinese ASR anchor):
      40% existing MiniMax multi-voice + 35% `devnas` MiniMind-O + 25% disjoint real humans
      (`duplex-corpus` 61 + `devnas` SmoothConv 120 + `devnas` MagicHub-ZH G0021-G0024 60)
  - 20% `text_qa` (pure-text Chinese QA replay, locking Text QA 7/7):
      60% `devnas` MiniMind-O + 40% existing `stage1b_scaled_v11` Chinese QA bank (325 pairs).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from build_stage1_zh_qa_dataset import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT
from duplex_jepa_opf import (
    DuplexOpfConfig,
    ListenerCrossModalOPFHead,
    extract_listener_16_states,
    forward_hidden_with_tap,
)
from train_stage1b_interleaved import MODEL_DIR, _sha256_file
from train_stage1b_v12_jepa import NoThinkPromptBuilder
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a"


def verify_audio_projector_stock_schema(audio_projector: nn.Module) -> Dict[str, Any]:
    """Verify AudioProjector state_dict matches stock `model.safetensors` 1:1 (6 tensors, BF16)."""
    base_st_path = MODEL_DIR / "model.safetensors"
    with safe_open(str(base_st_path), framework="pt", device="cpu") as f:
        stock_ap = {
            k.removeprefix("model.audio_projector."): (tuple(f.get_slice(k).get_shape()), str(f.get_slice(k).get_dtype()))
            for k in f.keys()
            if k.startswith("model.audio_projector.")
        }
    sd = audio_projector.state_dict()
    mismatches: List[str] = []
    total_params = 0
    for k, v in sd.items():
        total_params += int(v.numel())
        if k not in stock_ap:
            mismatches.append(f"Extra key: {k}")
        elif stock_ap[k][0] != tuple(v.shape):
            mismatches.append(f"Shape mismatch {k}: {tuple(v.shape)} vs {stock_ap[k][0]}")
        elif stock_ap[k][1] != "BF16":
            mismatches.append(f"Stock dtype not BF16: {k}={stock_ap[k][1]}")
    for k in stock_ap:
        if k not in sd:
            mismatches.append(f"Missing key: {k}")
    return {
        "passed": len(mismatches) == 0 and len(sd) == 6,
        "num_tensors": len(sd),
        "total_params": total_params,
        "mismatches": mismatches,
    }


def load_v13a_datasets(
    v13_dataset_dir: Path,
    base_dataset_dir: Path,
    seed: int,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load scaled V13 devnas dataset + existing zero-leakage base dataset with balanced sub-pools."""
    mm_train = [
        json.loads(l) for l in (v13_dataset_dir / "minimind_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    mm_val = [
        json.loads(l) for l in (v13_dataset_dir / "minimind_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    hum_devnas = [
        json.loads(l) for l in (v13_dataset_dir / "human_disjoint.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    base_train = [
        json.loads(l) for l in (base_dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    base_val = [
        json.loads(l) for l in (base_dataset_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]

    # Load all pre-projector [T, 768] bf16 caches
    enc_cache: Dict[str, torch.Tensor] = {}
    enc_cache.update(torch.load(base_dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "minimind_5k_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "human_disjoint_enc_cache.pt", map_location="cpu", weights_only=True))

    # Organize into explicit balanced sub-pools so no single source drowns out another:
    #   speech_qa_mm     (51% = 0.60 * 0.85)
    #   speech_qa_base   ( 9% = 0.60 * 0.15)
    #   asr_base_minimax ( 8% = 0.20 * 0.40)
    #   asr_mm           ( 7% = 0.20 * 0.35)
    #   asr_human        ( 5% = 0.20 * 0.25)
    #   text_qa_mm       (12% = 0.20 * 0.60)
    #   text_qa_base     ( 8% = 0.20 * 0.40)
    pools: Dict[str, List[Dict[str, Any]]] = {
        "speech_qa_mm": [],
        "speech_qa_base": [],
        "asr_base_minimax": [],
        "asr_mm": [],
        "asr_human": [],
        "text_qa_mm": [],
        "text_qa_base": [],
    }

    for r in mm_train:
        pools["speech_qa_mm"].append({
            "id": f"v13_sqa_{r['clip_id']}",
            "task": "speech_qa_text",
            "pool": "speech_qa_mm",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
        })
        pools["asr_mm"].append({
            "id": f"v13_asr_{r['clip_id']}",
            "task": "speech_asr",
            "pool": "asr_mm",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["user_text"],
            "system_prompt": ASR_SYSTEM_PROMPT,
        })
        pools["text_qa_mm"].append({
            "id": f"v13_tqa_{r['clip_id']}",
            "task": "text_qa",
            "pool": "text_qa_mm",
            "clip_id": None,
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
        })

    for r in hum_devnas:
        pools["asr_human"].append({
            "id": f"v13_hasr_{r['clip_id']}",
            "task": "speech_asr",
            "pool": "asr_human",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["user_text"],
            "system_prompt": ASR_SYSTEM_PROMPT,
        })

    for r in base_train:
        t = str(r["task"])
        if t == "speech_qa_interleaved":
            pools["speech_qa_base"].append({
                "id": f"v13_bsqa_{r['id']}",
                "task": "speech_qa_text",
                "pool": "speech_qa_base",
                "clip_id": r["clip_id"],
                "user_text": r["user_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": QA_SYSTEM_PROMPT,
            })
        elif t == "speech_asr":
            target_pool = "asr_human" if r.get("source") == "human_duplex_corpus_asr" else "asr_base_minimax"
            pools[target_pool].append({
                "id": f"v13_basr_{r['id']}",
                "task": "speech_asr",
                "pool": target_pool,
                "clip_id": r["clip_id"],
                "user_text": r["user_text"],
                "assistant_text": r["user_text"],
                "system_prompt": ASR_SYSTEM_PROMPT,
            })
        elif t == "text_qa":
            pools["text_qa_base"].append({
                "id": f"v13_btqa_{r['id']}",
                "task": "text_qa",
                "pool": "text_qa_base",
                "clip_id": None,
                "user_text": r["user_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": QA_SYSTEM_PROMPT,
            })

    # Held-out validation rows: 100 MiniMind speech QA + base speech QA & ASR
    val_rows: List[Dict[str, Any]] = []
    for r in mm_val:
        val_rows.append({
            "id": f"v13_val_mm_{r['clip_id']}",
            "task": "speech_qa_text",
            "val_group": "mm_sqa",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
        })
    for r in base_val:
        t = str(r["task"])
        if t == "speech_qa_interleaved":
            val_rows.append({
                "id": f"v13_val_bsqa_{r['id']}",
                "task": "speech_qa_text",
                "val_group": "base_sqa",
                "clip_id": r["clip_id"],
                "user_text": r["user_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": QA_SYSTEM_PROMPT,
            })
        elif t == "speech_asr":
            val_rows.append({
                "id": f"v13_val_basr_{r['id']}",
                "task": "speech_asr",
                "val_group": "base_asr",
                "clip_id": r["clip_id"],
                "user_text": r["user_text"],
                "assistant_text": r["user_text"],
                "system_prompt": ASR_SYSTEM_PROMPT,
            })

    rng = random.Random(seed)
    for k in pools:
        rng.shuffle(pools[k])

    stats = {
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "val_counts": {
            "mm_sqa": sum(1 for r in val_rows if r["val_group"] == "mm_sqa"),
            "base_sqa": sum(1 for r in val_rows if r["val_group"] == "base_sqa"),
            "base_asr": sum(1 for r in val_rows if r["val_group"] == "base_asr"),
        },
        "total_enc_clips": len(enc_cache),
    }
    return pools, val_rows, enc_cache, stats


POOL_SAMPLING_WEIGHTS: Dict[str, float] = {
    "speech_qa_mm": 0.51,      # 60% speech_qa_text total (85% devnas MiniMind + 15% MiniMax)
    "speech_qa_base": 0.09,
    "asr_base_minimax": 0.08,  # 20% speech_asr total (40% MiniMax + 35% MiniMind + 25% real human)
    "asr_mm": 0.07,
    "asr_human": 0.05,
    "text_qa_mm": 0.12,        # 20% text_qa total (60% MiniMind + 40% base Chinese QA bank)
    "text_qa_base": 0.08,
}


@torch.no_grad()
def get_or_precompute_stock_text_targets_cached(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    rows: Sequence[Dict[str, Any]],
    tap_layer_idx: int,
    cache_path: Path,
    device: str,
) -> Dict[Tuple[str, str], torch.Tensor]:
    """Load or compute frozen stock pure-text 16-slot OPF targets (persisted on disk for 13a + 13b reuse)."""
    cache: Dict[Tuple[str, str], torch.Tensor] = {}
    if cache_path.is_file():
        cache = torch.load(cache_path, map_location="cpu", weights_only=True)

    missing: List[Tuple[str, str]] = []
    seen = set(cache.keys())
    for r in rows:
        if r.get("clip_id") and r.get("user_text"):
            key = (str(r["system_prompt"]), str(r["user_text"]))
            if key not in seen:
                seen.add(key)
                missing.append(key)

    print(
        f"[OPF Text Targets] cached={len(cache)}, missing={len(missing)} (L{tap_layer_idx+1}+L24, 16 slots)",
        flush=True,
    )
    if not missing:
        return cache

    t0 = time.perf_counter()
    lora_wrapper._set_lora_enabled(False)
    lora_wrapper.eval()
    embed_layer = full_omni.language_model.embed_tokens

    for i, (sys_prompt, user_text) in enumerate(missing, 1):
        txt_ids = builder._get_text_prompt_ids(sys_prompt, user_text, enable_thinking=False)
        pre_len = builder.get_text_prefix_len(sys_prompt)
        prompt_end = len(txt_ids)
        content_end = max(pre_len + 1, prompt_end - 7)
        ids_t = torch.tensor([txt_ids], dtype=torch.long, device=device)
        embeds = embed_layer(ids_t)
        attn_mask = torch.ones((1, prompt_end), dtype=torch.long, device=device)
        h_tap, h_fin = forward_hidden_with_tap(
            lora_wrapper, inputs_embeds=embeds, attention_mask=attn_mask, tap_layer_idx=tap_layer_idx
        )
        states_16, _ = extract_listener_16_states(h_tap, h_fin, pre_len, content_end, prompt_end, n_suffix_slots=7)
        cache[(sys_prompt, user_text)] = states_16.detach().to(device="cpu", dtype=torch.bfloat16)
        if i % 500 == 0 or i == len(missing):
            el = time.perf_counter() - t0
            print(f"  [OPF Precompute] {i}/{len(missing)} ({el:.1f}s, {i/max(el,1e-3):.1f}/s)", flush=True)

    lora_wrapper._set_lora_enabled(True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cache_path.with_suffix(".pt.tmp")
    torch.save(cache, tmp_p)
    tmp_p.replace(cache_path)
    mem_mb = cache_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[OPF Text Targets] Saved {len(cache)} entries to {cache_path} ({mem_mb:.1f} MB).", flush=True)
    return cache


def compute_v13a_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    tune_audio_projector: bool,
    listener_opf: Optional[ListenerCrossModalOPFHead] = None,
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]] = None,
    lam_listener_opf: float = 0.30,
    tap_layer_idx: int = 17,
    update_opf_bank: bool = True,
) -> Dict[str, Any]:
    task = str(row["task"])
    sys_prompt = str(row["system_prompt"])
    embed_layer = full_omni.language_model.embed_tokens

    audio_in_start: Optional[int] = None
    n_audio_in = 0
    enc_768: Optional[torch.Tensor] = None

    if task in ("speech_qa_text", "speech_asr"):
        enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        n_audio_in = int(enc_768.shape[0])
        pre_ids, post_ids = builder._get_audio_shell(sys_prompt, enable_thinking=False)
        prompt_ids = pre_ids + [builder.audio_token_id] * n_audio_in + post_ids
        audio_in_start = len(pre_ids)
    elif task == "text_qa":
        prompt_ids = builder._get_text_prompt_ids(sys_prompt, str(row["user_text"]), enable_thinking=False)
    else:
        raise ValueError(f"Unsupported V13a task: {task!r}")

    prompt_end = len(prompt_ids)
    ans_ids = builder.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False) + [builder.im_end_id]
    input_ids_list = prompt_ids + ans_ids
    labels_list = [-100] * prompt_end + ans_ids

    ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    labels_t = torch.tensor([labels_list], dtype=torch.long, device=device)

    with torch.no_grad():
        base_embeds = embed_layer(ids_t)

    if enc_768 is not None and audio_in_start is not None:
        if tune_audio_projector:
            # Differentiable AudioProjector (fp32 master weights -> bf16 embeddings)
            audio_in_embeds = full_omni.model.audio_projector(enc_768.float()).to(dtype=base_embeds.dtype)
        else:
            with torch.no_grad():
                audio_in_embeds = full_omni.model.audio_projector(enc_768.to(dtype=dtype)).to(dtype=base_embeds.dtype)
        # Stitch without breaking autograd on audio_in_embeds
        inputs_embeds = torch.cat(
            [
                base_embeds[:, :audio_in_start, :],
                audio_in_embeds.unsqueeze(0),
                base_embeds[:, audio_in_start + n_audio_in :, :],
            ],
            dim=1,
        )
    else:
        inputs_embeds = base_embeds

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
    logits = full_omni.lm_head(sup_hidden).float()
    text_loss = F.cross_entropy(logits, sup_targets)
    total_loss = text_loss

    lst_opf_val: Optional[float] = None
    lst_opf_pred_val: Optional[float] = None
    lst_opf_orth_val: Optional[float] = None
    if (
        listener_opf is not None
        and h_tap is not None
        and text_tgt_cache is not None
        and audio_in_start is not None
        and n_audio_in > 0
        and lam_listener_opf > 0.0
    ):
        key = (sys_prompt, str(row["user_text"]))
        if key in text_tgt_cache:
            ctx_16, slot_ids = extract_listener_16_states(
                h_tap, hidden, audio_in_start, audio_in_start + n_audio_in, prompt_end, n_suffix_slots=7
            )
            tgt_16 = text_tgt_cache[key].to(device=device, dtype=torch.float32)
            l_out = listener_opf.compute_loss(ctx_16, tgt_16, slot_ids, update_bank=update_opf_bank)
            total_loss = total_loss + float(lam_listener_opf) * l_out["total"]
            lst_opf_val = float(l_out["total"].detach().item())
            lst_opf_pred_val = float(l_out["prediction"].detach().item())
            lst_opf_orth_val = float(l_out["orthogonality"].detach().item())

    return {
        "loss": total_loss,
        "text_loss": float(text_loss.detach().item()),
        "listener_opf_loss": lst_opf_val,
        "listener_opf_pred": lst_opf_pred_val,
        "listener_opf_orth": lst_opf_orth_val,
    }


@torch.no_grad()
def evaluate_v13a_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    tune_audio_projector: bool,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]],
    lam_listener_opf: float,
    tap_layer_idx: int,
) -> Dict[str, float]:
    lora_wrapper.eval()
    full_omni.model.audio_projector.eval()
    if listener_opf is not None:
        listener_opf.eval()

    mm_sqa, base_sqa, base_asr, lopf_p = [], [], [], []
    for row in val_rows:
        out = compute_v13a_loss(
            full_omni, lora_wrapper, builder, row, enc_cache, device, dtype,
            tune_audio_projector=tune_audio_projector,
            listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
            lam_listener_opf=lam_listener_opf, tap_layer_idx=tap_layer_idx,
            update_opf_bank=False,
        )
        g = str(row["val_group"])
        if g == "mm_sqa":
            mm_sqa.append(out["text_loss"])
        elif g == "base_sqa":
            base_sqa.append(out["text_loss"])
        elif g == "base_asr":
            base_asr.append(out["text_loss"])
        if out["listener_opf_pred"] is not None:
            lopf_p.append(out["listener_opf_pred"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_mm, m_bs, m_asr, m_opf = _m(mm_sqa), _m(base_sqa), _m(base_asr), _m(lopf_p)
    combined = round(0.45 * m_mm + 0.25 * m_bs + 0.30 * m_asr, 4)
    return {
        "val_mm_sqa_loss": m_mm,
        "val_base_sqa_loss": m_bs,
        "val_base_asr_loss": m_asr,
        "val_listener_opf_pred": m_opf,
        "val_combined_loss": combined,
    }


@torch.no_grad()
def audit_v13a_listener_opf(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    listener_opf: ListenerCrossModalOPFHead,
    tap_layer_idx: int,
    tune_audio_projector: bool,
    device: str,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    lora_wrapper.eval()
    listener_opf.eval()
    embed_layer = full_omni.language_model.embed_tokens
    all_16_list, summary_4_list = [], []

    for row in val_rows:
        if not row.get("clip_id"):
            continue
        enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        n_audio_in = int(enc_768.shape[0])
        pre_ids, post_ids = builder._get_audio_shell(str(row["system_prompt"]), enable_thinking=False)
        prompt_ids = pre_ids + [builder.audio_token_id] * n_audio_in + post_ids
        audio_in_start = len(pre_ids)
        prompt_end = len(prompt_ids)
        ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        embeds = embed_layer(ids_t).clone()
        ap_in = enc_768.float() if tune_audio_projector else enc_768
        embeds[0, audio_in_start : audio_in_start + n_audio_in] = full_omni.model.audio_projector(ap_in).to(dtype=embeds.dtype)
        attn_mask = torch.ones((1, prompt_end), dtype=torch.long, device=device)
        h_tap, hidden = forward_hidden_with_tap(
            lora_wrapper, inputs_embeds=embeds, attention_mask=attn_mask, tap_layer_idx=tap_layer_idx
        )
        ctx_16, _ = extract_listener_16_states(
            h_tap, hidden, audio_in_start, audio_in_start + n_audio_in, prompt_end, n_suffix_slots=7
        )
        all_16_list.append(ctx_16.float().cpu())
        # Utterance-level semantic states: [pool_L18, final_</think>_L18, pool_L24, final_</think>_L24]
        summary_4_list.append(ctx_16[[0, 7, 8, 15]].float().cpu())

    out: Dict[str, Any] = {}
    if all_16_list:
        out["all_16_slots"] = listener_opf.audit(torch.cat(all_16_list, dim=0).to(device))
    if summary_4_list:
        out["utterance_summary_4_slots"] = listener_opf.audit(torch.cat(summary_4_list, dim=0).to(device))
    return out


def save_v13a_checkpoint(
    out_dir: Path,
    lora_wrapper: DuplexT1LoRAModel,
    audio_projector: Optional[nn.Module],
    listener_opf: Optional[ListenerCrossModalOPFHead],
    *,
    step: int,
    metrics: Dict[str, Any],
    ap_schema: Optional[Dict[str, Any]],
    lm_param_cnt: int,
    opf_audit: Optional[Dict[str, Any]],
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

    ap_file: Optional[str] = None
    ap_sha: Optional[str] = None
    ap_mb: Optional[float] = None
    if audio_projector is not None:
        ap_tensors = {
            k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            for k, v in audio_projector.state_dict().items()
        }
        ap_path = out_dir / "audio_projector.safetensors"
        save_safetensors(ap_tensors, str(ap_path))
        ap_file = "audio_projector.safetensors"
        ap_sha = _sha256_file(ap_path)
        ap_mb = round(ap_path.stat().st_size / (1024.0 * 1024.0), 2)

    if listener_opf is not None:
        torch.save(
            {"listener_opf": {k: v.detach().cpu() for k, v in listener_opf.state_dict().items()}},
            out_dir / "jepa_opf_listener.pt",
        )

    cfg = {
        "format": "lfm3-v13-listener-v1",
        "arm": "v13a_listener",
        "base_model": str(MODEL_DIR),
        "lm_lora_rank": lora_wrapper.rank,
        "lm_lora_alpha": lora_wrapper.alpha,
        "lm_adapter_file": "lm_adapter.safetensors",
        "lm_adapter_sha256": _sha256_file(lm_path),
        "lm_adapter_size_mb": round(lm_path.stat().st_size / (1024.0 * 1024.0), 2),
        "lm_trainable_params": lm_param_cnt,
        "audio_projector_tuned": audio_projector is not None,
        "audio_projector_file": ap_file,
        "audio_projector_sha256": ap_sha,
        "audio_projector_size_mb": ap_mb,
        "audio_projector_schema_verified": bool(ap_schema["passed"]) if ap_schema else None,
        "audio_projector_params": int(ap_schema["total_params"]) if ap_schema else 0,
        "think_bridge": False,
        "use_jepa_opf": listener_opf is not None,
        "opf_runtime_overhead_params": 0,
        "step": int(step),
        "val_metrics": metrics,
        "opf_geometry_audit": opf_audit,
        "train_args": args_dict,
    }
    (out_dir / "v13_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 13a: Scaled V13a No-Think Chinese Listener + JEPA-Anything OPF.")
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lora-rank", type=int, default=32)
    parser.add_argument("--lm-lora-alpha", type=float, default=64.0)
    parser.add_argument("--lm-lr", type=float, default=1.0e-4)
    parser.add_argument("--tune-audio-projector", action="store_true", default=True)
    parser.add_argument("--no-tune-audio-projector", dest="tune_audio_projector", action="store_false")
    parser.add_argument("--proj-lr", type=float, default=1.5e-5)
    parser.add_argument("--use-jepa-opf", action="store_true", default=True)
    parser.add_argument("--opf-lr", type=float, default=5.0e-4)
    parser.add_argument("--lam-listener-opf", type=float, default=0.30)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--opf-decorr-weight", type=float, default=0.15)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1
        args.out_dir = args.out_dir.parent / "ckpt_v13a_smoke"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    pools, val_rows, enc_cache, data_stats = load_v13a_datasets(args.v13_dataset_dir, args.base_dataset_dir, args.seed)
    print(f"[V13a] Datasets loaded: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    # Fresh LM LoRA (rank=32/alpha=64) on clean stock LFM3-Omni-2B (zero residual <think> habit!)
    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=args.lm_lora_rank,
        alpha=args.lm_lora_alpha,
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )

    ap_schema: Optional[Dict[str, Any]] = None
    audio_projector = full_omni.model.audio_projector
    if args.tune_audio_projector:
        audio_projector.to(device=dev, dtype=torch.float32)
        for p in audio_projector.parameters():
            p.requires_grad_(True)
        ap_schema = verify_audio_projector_stock_schema(audio_projector)
        assert ap_schema["passed"], f"AudioProjector schema mismatch: {ap_schema}"
        print(f"[V13a] AudioProjector unfrozen (fp32 master, 1:1 verified): {ap_schema}", flush=True)

    builder = NoThinkPromptBuilder(processor, full_omni.config)

    listener_opf: Optional[ListenerCrossModalOPFHead] = None
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]] = None
    if args.use_jepa_opf:
        d_model = int(full_omni.config.text_config.hidden_size)
        opf_cfg = DuplexOpfConfig(
            state_dim=d_model,
            num_factors=args.opf_k,
            factor_dim=d_model // args.opf_k,
            tap_layer_idx=args.tap_layer_idx,
            decorrelation_weight=args.opf_decorr_weight,
            bank_size=128,
            seed=args.seed,
        )
        listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
        all_audio_rows = [r for k, rs in pools.items() if k != "text_qa_mm" and k != "text_qa_base" for r in rs] + val_rows
        if args.smoke:
            all_audio_rows = all_audio_rows[:40] + val_rows[:12]
            cache_p = args.out_dir / "smoke_text_targets.pt"
        else:
            cache_p = args.v13_dataset_dir / "stock_text_targets_v13a_L18_L24.pt"
        text_tgt_cache = get_or_precompute_stock_text_targets_cached(
            full_omni, lora_wrapper, builder, all_audio_rows, args.tap_layer_idx, cache_p, dev
        )
        opf_params = sum(p.numel() for p in listener_opf.parameters())
        print(
            f"[V13a] Listener JEPA-Anything OPF enabled: K={args.opf_k}, r={d_model // args.opf_k}, "
            f"aux_params={opf_params:,} (0 runtime params!), lam={args.lam_listener_opf}, decorr={args.opf_decorr_weight}",
            flush=True,
        )

    lm_params = [p for p in lora_wrapper.parameters() if p.requires_grad]
    lm_param_cnt = sum(p.numel() for p in lm_params)
    param_groups: List[Dict[str, Any]] = [
        {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
    ]
    if args.tune_audio_projector:
        ap_params = [p for p in audio_projector.parameters() if p.requires_grad]
        param_groups.append({"params": ap_params, "lr": args.proj_lr, "weight_decay": args.weight_decay, "name": "audio_projector"})
    if listener_opf is not None:
        opf_ps = [p for p in listener_opf.parameters() if p.requires_grad]
        param_groups.append({"params": opf_ps, "lr": args.opf_lr, "weight_decay": 0.0, "name": "listener_opf"})

    all_trainable = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups)
    print(
        f"[V13a] Optimizer ready: lm_lora={lm_param_cnt:,} (lr={args.lm_lr}), "
        f"audio_proj={ap_schema['total_params'] if ap_schema else 0:,} (lr={args.proj_lr if args.tune_audio_projector else 0}), "
        f"steps={args.steps}, grad_accum={args.grad_accum}",
        flush=True,
    )

    def _lr_scale(step: int) -> float:
        if step <= args.warmup_steps:
            return float(step) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Initial step=0 val check
    val_eval_rows = val_rows[:12] if args.smoke else val_rows
    val0 = evaluate_v13a_val(
        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, dev, dtype,
        tune_audio_projector=args.tune_audio_projector, listener_opf=listener_opf,
        text_tgt_cache=text_tgt_cache, lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
    )
    print(f"[V13a] step=0 val={json.dumps(val0, ensure_ascii=False)}", flush=True)
    best_val = float(val0["val_combined_loss"])
    best_step = 0
    best_metrics = dict(val0)

    # Balanced pool sampler
    pool_names = list(POOL_SAMPLING_WEIGHTS.keys())
    pool_probs = [POOL_SAMPLING_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + 13)

    def _next_row() -> Dict[str, Any]:
        pname = rng.choices(pool_names, weights=pool_probs, k=1)[0]
        arr = pools[pname]
        idx = pool_cursors[pname]
        if idx >= len(arr):
            rng.shuffle(arr)
            idx = 0
        row = arr[idx]
        pool_cursors[pname] = idx + 1
        return row

    history: List[Dict[str, Any]] = []
    win_txt, win_opf, win_orth = [], [], []
    t_train = time.perf_counter()

    for step in range(1, args.steps + 1):
        lora_wrapper.train()
        if args.tune_audio_projector:
            audio_projector.train()
        if listener_opf is not None:
            listener_opf.train()

        scale = _lr_scale(step)
        for g in optimizer.param_groups:
            if g["name"] == "lm_lora":
                g["lr"] = args.lm_lr * scale
            elif g["name"] == "audio_projector":
                g["lr"] = args.proj_lr * scale
            elif g["name"] == "listener_opf":
                g["lr"] = args.opf_lr * scale

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            row = _next_row()
            out = compute_v13a_loss(
                full_omni, lora_wrapper, builder, row, enc_cache, dev, dtype,
                tune_audio_projector=args.tune_audio_projector,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
                update_opf_bank=True,
            )
            (out["loss"] / float(args.grad_accum)).backward()
            win_txt.append(out["text_loss"])
            if out["listener_opf_pred"] is not None:
                win_opf.append(out["listener_opf_pred"])
            if out["listener_opf_orth"] is not None:
                win_orth.append(out["listener_opf_orth"])

        torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
        optimizer.step()
        if listener_opf is not None:
            listener_opf.after_optimizer_step(step)

        if step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t_train
            m_txt = sum(win_txt) / max(1, len(win_txt))
            m_opf = sum(win_opf) / max(1, len(win_opf)) if win_opf else 0.0
            m_orth = sum(win_orth) / max(1, len(win_orth)) if win_orth else 0.0
            print(
                f"  [V13a step {step:4d}/{args.steps}] txt={m_txt:.4f} lopf_pred={m_opf:.4f} "
                f"orth={m_orth:.6f} lr={optimizer.param_groups[0]['lr']:.2e} ({el:.1f}s, {step/max(el,1e-3):.2f} st/s)",
                flush=True,
            )
            history.append({"step": step, "train_txt": round(m_txt, 4), "train_lopf_pred": round(m_opf, 4), "orth": round(m_orth, 6)})
            win_txt.clear()
            win_opf.clear()
            win_orth.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_v13a_val(
                full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, dev, dtype,
                tune_audio_projector=args.tune_audio_projector, listener_opf=listener_opf,
                text_tgt_cache=text_tgt_cache, lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
            )
            print(f"  [V13a VAL step {step}] {json.dumps(vm, ensure_ascii=False)}", flush=True)
            history.append({"step": step, "val": vm})
            if float(vm["val_combined_loss"]) < best_val:
                best_val = float(vm["val_combined_loss"])
                best_step = step
                best_metrics = dict(vm)
                opf_aud = None
                if listener_opf is not None:
                    opf_aud = audit_v13a_listener_opf(
                        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, listener_opf,
                        args.tap_layer_idx, args.tune_audio_projector, dev, dtype,
                    )
                save_v13a_checkpoint(
                    args.out_dir / "best", lora_wrapper,
                    audio_projector if args.tune_audio_projector else None,
                    listener_opf, step=step, metrics=vm, ap_schema=ap_schema,
                    lm_param_cnt=lm_param_cnt, opf_audit=opf_aud,
                    args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                )
                print(f"  [V13a BEST] Saved new best at step {step} (val_combined={best_val:.4f})", flush=True)

    # Always save `last` as well
    last_aud = None
    if listener_opf is not None:
        last_aud = audit_v13a_listener_opf(
            full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, listener_opf,
            args.tap_layer_idx, args.tune_audio_projector, dev, dtype,
        )
    save_v13a_checkpoint(
        args.out_dir / "last", lora_wrapper,
        audio_projector if args.tune_audio_projector else None,
        listener_opf, step=args.steps, metrics=best_metrics, ap_schema=ap_schema,
        lm_param_cnt=lm_param_cnt, opf_audit=last_aud,
        args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    summary = {
        "best_step": best_step,
        "best_val": best_metrics,
        "data_stats": data_stats,
        "audio_projector_schema": ap_schema,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[V13a Done] best_step={best_step} best_val={best_metrics} elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
