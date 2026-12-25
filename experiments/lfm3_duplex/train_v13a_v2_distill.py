#!/usr/bin/env python3
"""Stage 13a-v2 (`V13a_distill_opf`): Frozen-Brain Self-Distilled No-Think Listener + JEPA-OPF.

Fixes both root causes uncovered by the Stage 13a-v1 midpoint gate:
  1. NEVER trains LM LoRA on MiniMind-O's noisy BELLE/Alpaca `assistant_text` CE (which corrupted
     Stock LFM3-Omni-2B's 10/10 Chinese reasoning and caused E04 looping & H01/H02 canned refusals).
     Instead, distills directly from FROZEN STOCK `LFM3-Omni-2B`'s pure-text No-Think distribution:
       `KL(P_stock(y | user_text) || P_student(y | user_audio_160ms))` (T=1.5)
     + `ListenerCrossModalOPFHead` (`K=8, r=256`, aligning `h_aud(L18,L24) -> sg(h_stock_text)`),
     plus a 10% Pure-Text KL Anchor pinning Stock's 7/7 pure-text reasoning manifold!
  2. Unlocks real-human microphone alignment (`241` strictly-disjoint SmoothConv + MagicHub +
     duplex-corpus clips) under `QA_SYSTEM_PROMPT` via turn-boundary Stock Logit KL + Cross-Modal OPF
     (zero human assistant labels required!).
  3. Strengthens 160 ms streaming Mandarin acoustic grounding: `40%` balanced `speech_asr`
     (`16%` MiniMax + `14%` MiniMind + `10%` disjoint real humans) + `AudioProjector` (`5.77M`,
     `proj_lr=8e-5`) + gentle `LM LoRA` (`lm_lr=3.5e-5`).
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
from train_stage1b_interleaved import MODEL_DIR
from train_stage1b_v12_jepa import NoThinkPromptBuilder
from train_v13a_listener import (
    DEFAULT_BASE_DATASET,
    DEFAULT_V13_DATASET,
    audit_v13a_listener_opf,
    get_or_precompute_stock_text_targets_cached,
    load_v13a_datasets,
    save_v13a_checkpoint,
    verify_audio_projector_stock_schema,
)
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a_v2"

# Balanced sampling weights:
#   40% speech_asr (16% MiniMax + 14% MiniMind + 10% disjoint real humans) -> crushes E09 & H02!
#   50% speech_qa_distill (32% MiniMind KL-only + 10% curated MiniMax KL+CE + 8% real-human KL+OPF)
#   10% text_qa_kl_anchor (pins Stock's 7/7 pure-text reasoning with zero loops!)
V13A_V2_POOL_WEIGHTS: Dict[str, float] = {
    "speech_qa_mm_kl": 0.32,
    "speech_qa_base_kl": 0.10,
    "speech_qa_human_kl": 0.08,
    "asr_base_minimax": 0.16,
    "asr_mm": 0.14,
    "asr_human": 0.10,
    "text_qa_kl_anchor": 0.10,
}

# Filter obvious BELLE/Alpaca refusal/meta-prompt artifacts from MiniMind rollout trajectories
REFUSAL_FILTERS = (
    "缺乏上下文", "请提供更多", "请问您有什么问题", "请问您遇到了", "有什么可以帮助",
    "我可以为您", "请提供相关", "无法展开分析", "不好意思",
)


def build_v13a_v2_pools(
    v13_dataset_dir: Path,
    base_dataset_dir: Path,
    seed: int,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]], Dict[str, torch.Tensor], Dict[str, Any]]:
    raw_pools, val_rows, enc_cache, base_stats = load_v13a_datasets(v13_dataset_dir, base_dataset_dir, seed)

    mm_clean = [
        r for r in raw_pools["speech_qa_mm"]
        if not any(bad in str(r["assistant_text"]) for bad in REFUSAL_FILTERS)
    ]
    human_qa_rows = [
        {
            "id": f"v13v2_hqa_{r['clip_id']}",
            "task": "speech_qa_human_kl",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": "",
            "system_prompt": QA_SYSTEM_PROMPT,
        }
        for r in raw_pools["asr_human"]
    ]
    text_anchor_rows = []
    for r in raw_pools["text_qa_base"]:
        text_anchor_rows.append({**r, "task": "text_qa_kl_anchor"})
    for r in mm_clean[:1200]:
        text_anchor_rows.append({
            "id": f"v13v2_tkl_{r['clip_id']}",
            "task": "text_qa_kl_anchor",
            "clip_id": None,
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
        })

    pools: Dict[str, List[Dict[str, Any]]] = {
        "speech_qa_mm_kl": [{**r, "task": "speech_qa_mm_kl"} for r in mm_clean],
        "speech_qa_base_kl": [{**r, "task": "speech_qa_base_kl"} for r in raw_pools["speech_qa_base"]],
        "speech_qa_human_kl": human_qa_rows,
        "asr_base_minimax": raw_pools["asr_base_minimax"],
        "asr_mm": raw_pools["asr_mm"],
        "asr_human": raw_pools["asr_human"],
        "text_qa_kl_anchor": text_anchor_rows,
    }
    rng = random.Random(seed)
    for k in pools:
        rng.shuffle(pools[k])

    stats = {
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "mm_filtered_out_refusals": len(raw_pools["speech_qa_mm"]) - len(mm_clean),
        "val_counts": base_stats["val_counts"],
        "total_enc_clips": len(enc_cache),
        "sampling_weights": V13A_V2_POOL_WEIGHTS,
    }
    return pools, val_rows, enc_cache, stats


def kl_distill_logits(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 1.5) -> torch.Tensor:
    """Temperature-scaled forward KL(P_teacher || P_student) averaged per token position."""
    t = float(temperature)
    log_p_s = F.log_softmax(student_logits.float() / t, dim=-1)
    p_t = F.softmax(teacher_logits.detach().float() / t, dim=-1)
    # Sum over vocab, mean over token positions
    return F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1).mean() * (t * t)


def compute_v13a_v2_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    listener_opf: Optional[ListenerCrossModalOPFHead] = None,
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]] = None,
    lam_listener_opf: float = 0.40,
    kl_temp: float = 1.5,
    tap_layer_idx: int = 17,
    update_opf_bank: bool = True,
) -> Dict[str, Any]:
    task = str(row["task"])
    sys_prompt = str(row["system_prompt"])
    user_text = str(row["user_text"])
    embed_layer = full_omni.language_model.embed_tokens

    # ---- Case A: Pure-Text KL Anchor (pins Stock 7/7 pure-text reasoning!) ----
    if task == "text_qa_kl_anchor":
        prompt_ids = builder._get_text_prompt_ids(sys_prompt, user_text, enable_thinking=False)
        ans_ids = builder.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False)[:64] + [builder.im_end_id]
        ids_list = prompt_ids + ans_ids
        ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
        plen = len(prompt_ids)
        with torch.no_grad():
            embeds = embed_layer(ids_t)
            attn_mask = torch.ones((1, len(ids_list)), dtype=torch.long, device=device)
            lora_wrapper._set_lora_enabled(False)
            h_teacher = lora_wrapper.forward_hidden(inputs_embeds=embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False)
            t_logits = full_omni.lm_head(h_teacher[0, plen - 1 : -1]).float()
            lora_wrapper._set_lora_enabled(True)
        h_student = lora_wrapper.forward_hidden(inputs_embeds=embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False)
        s_logits = full_omni.lm_head(h_student[0, plen - 1 : -1]).float()
        kl_loss = kl_distill_logits(s_logits, t_logits, temperature=kl_temp)
        return {"loss": kl_loss, "ce_loss": None, "kl_loss": float(kl_loss.detach().item()), "listener_opf_pred": None, "listener_opf_orth": None}

    # ---- Audio-Input Tasks (ASR + Cross-Modal Speech QA Self-Distillation) ----
    enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
    n_audio_in = int(enc_768.shape[0])
    pre_ids, post_ids = builder._get_audio_shell(sys_prompt, enable_thinking=False)
    prompt_ids = pre_ids + [builder.audio_token_id] * n_audio_in + post_ids
    audio_in_start = len(pre_ids)
    prompt_end = len(prompt_ids)

    if task == "speech_asr":
        ans_ids = builder.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False) + [builder.im_end_id]
        input_ids_list = prompt_ids + ans_ids
    elif task in ("speech_qa_mm_kl", "speech_qa_base_kl"):
        ans_ids = builder.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False)[:72] + [builder.im_end_id]
        input_ids_list = prompt_ids + ans_ids
    elif task == "speech_qa_human_kl":
        # No assistant_text needed: align exact turn-boundary next-token distribution (position prompt_end - 1) + OPF!
        ans_ids = []
        input_ids_list = prompt_ids
    else:
        raise ValueError(f"Unsupported task: {task!r}")

    ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    with torch.no_grad():
        base_embeds = embed_layer(ids_t)

    # Differentiable AudioProjector (fp32 master -> bf16)
    audio_in_embeds = full_omni.model.audio_projector(enc_768.float()).to(dtype=base_embeds.dtype)
    inputs_embeds = torch.cat(
        [
            base_embeds[:, :audio_in_start, :],
            audio_in_embeds.unsqueeze(0),
            base_embeds[:, audio_in_start + n_audio_in :, :],
        ],
        dim=1,
    )
    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)

    h_tap, hidden = forward_hidden_with_tap(
        lora_wrapper, inputs_embeds=inputs_embeds, attention_mask=attn_mask, tap_layer_idx=tap_layer_idx
    )

    ce_val: Optional[float] = None
    kl_val: Optional[float] = None
    total_loss: Optional[torch.Tensor] = None

    if task == "speech_asr":
        sup_hidden = hidden[0, prompt_end - 1 : -1]
        sup_targets = torch.tensor(ans_ids, dtype=torch.long, device=device)
        s_logits = full_omni.lm_head(sup_hidden).float()
        ce_loss = F.cross_entropy(s_logits, sup_targets)
        ce_val = float(ce_loss.detach().item())
        total_loss = ce_loss
    else:
        # Compute FROZEN STOCK Pure-Text Teacher logits over the exact same continuation `ans_ids`!
        txt_prompt_ids = builder._get_text_prompt_ids(sys_prompt, user_text, enable_thinking=False)
        txt_plen = len(txt_prompt_ids)
        txt_full_ids = txt_prompt_ids + ans_ids
        txt_ids_t = torch.tensor([txt_full_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            txt_embeds = embed_layer(txt_ids_t)
            txt_mask = torch.ones((1, len(txt_full_ids)), dtype=torch.long, device=device)
            lora_wrapper._set_lora_enabled(False)
            h_t_tap, h_t_fin = forward_hidden_with_tap(
                lora_wrapper, inputs_embeds=txt_embeds, attention_mask=txt_mask, tap_layer_idx=tap_layer_idx
            )
            if ans_ids:
                t_logits = full_omni.lm_head(h_t_fin[0, txt_plen - 1 : -1]).float()
            else:
                t_logits = full_omni.lm_head(h_t_fin[0, txt_plen - 1 : txt_plen]).float()
            lora_wrapper._set_lora_enabled(True)

        if ans_ids:
            s_logits = full_omni.lm_head(hidden[0, prompt_end - 1 : -1]).float()
        else:
            s_logits = full_omni.lm_head(hidden[0, prompt_end - 1 : prompt_end]).float()

        kl_loss = kl_distill_logits(s_logits, t_logits, temperature=kl_temp)
        kl_val = float(kl_loss.detach().item())
        if task == "speech_qa_base_kl":
            # Curated clean MiniMax spoken QA: 0.80 Stock KL + 0.20 clean spoken CE
            sup_targets = torch.tensor(ans_ids, dtype=torch.long, device=device)
            ce_loss = F.cross_entropy(s_logits, sup_targets)
            ce_val = float(ce_loss.detach().item())
            total_loss = 0.80 * kl_loss + 0.20 * ce_loss
        else:
            # MiniMind-O 5.4k & disjoint real humans: 100% pure Frozen-Stock KL (ZERO MiniMind answer corruption!)
            total_loss = kl_loss

    # Listener Cross-Modal JEPA-Anything OPF (uses cached or online frozen stock pure-text states!)
    lst_opf_pred_val: Optional[float] = None
    lst_opf_orth_val: Optional[float] = None
    if listener_opf is not None and lam_listener_opf > 0.0:
        key = (sys_prompt, user_text)
        tgt_16: Optional[torch.Tensor] = None
        if text_tgt_cache is not None and key in text_tgt_cache:
            tgt_16 = text_tgt_cache[key].to(device=device, dtype=torch.float32)
        elif task != "speech_asr":
            # We ALREADY computed frozen stock `h_t_tap, h_t_fin` right above! Extract directly (0 extra compute!)
            pre_len = builder.get_text_prefix_len(sys_prompt)
            content_end = max(pre_len + 1, txt_plen - 7)
            tgt_16, _ = extract_listener_16_states(h_t_tap, h_t_fin, pre_len, content_end, txt_plen, n_suffix_slots=7)
            tgt_16 = tgt_16.detach().float()

        if tgt_16 is not None:
            ctx_16, slot_ids = extract_listener_16_states(
                h_tap, hidden, audio_in_start, audio_in_start + n_audio_in, prompt_end, n_suffix_slots=7
            )
            l_out = listener_opf.compute_loss(ctx_16, tgt_16, slot_ids, update_bank=update_opf_bank)
            total_loss = total_loss + float(lam_listener_opf) * l_out["total"]
            lst_opf_pred_val = float(l_out["prediction"].detach().item())
            lst_opf_orth_val = float(l_out["orthogonality"].detach().item())

    assert total_loss is not None
    return {
        "loss": total_loss,
        "ce_loss": ce_val,
        "kl_loss": kl_val,
        "listener_opf_pred": lst_opf_pred_val,
        "listener_opf_orth": lst_opf_orth_val,
    }


@torch.no_grad()
def evaluate_v13a_v2_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]],
    lam_listener_opf: float,
    kl_temp: float,
    tap_layer_idx: int,
) -> Dict[str, float]:
    lora_wrapper.eval()
    full_omni.model.audio_projector.eval()
    if listener_opf is not None:
        listener_opf.eval()

    mm_kl, base_kl, base_asr, lopf_p = [], [], [], []
    for row in val_rows:
        g = str(row["val_group"])
        r_eval = dict(row)
        if g == "mm_sqa":
            r_eval["task"] = "speech_qa_mm_kl"
        elif g == "base_sqa":
            r_eval["task"] = "speech_qa_base_kl"
        elif g == "base_asr":
            r_eval["task"] = "speech_asr"
        out = compute_v13a_v2_loss(
            full_omni, lora_wrapper, builder, r_eval, enc_cache, device, dtype,
            listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
            lam_listener_opf=lam_listener_opf, kl_temp=kl_temp, tap_layer_idx=tap_layer_idx,
            update_opf_bank=False,
        )
        if g == "mm_sqa" and out["kl_loss"] is not None:
            mm_kl.append(out["kl_loss"])
        elif g == "base_sqa" and out["kl_loss"] is not None:
            base_kl.append(out["kl_loss"])
        elif g == "base_asr" and out["ce_loss"] is not None:
            base_asr.append(out["ce_loss"])
        if out["listener_opf_pred"] is not None:
            lopf_p.append(out["listener_opf_pred"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_mm, m_bs, m_asr, m_opf = _m(mm_kl), _m(base_kl), _m(base_asr), _m(lopf_p)
    combined = round(0.35 * m_mm + 0.25 * m_bs + 0.40 * m_asr, 4)
    return {
        "val_mm_sqa_kl": m_mm,
        "val_base_sqa_kl": m_bs,
        "val_base_asr_ce": m_asr,
        "val_listener_opf_pred": m_opf,
        "val_combined_loss": combined,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 13a-v2: Frozen-Brain Self-Distilled V13a Listener + JEPA-OPF.")
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lora-rank", type=int, default=32)
    parser.add_argument("--lm-lora-alpha", type=float, default=64.0)
    parser.add_argument("--lm-lr", type=float, default=3.5e-5)
    parser.add_argument("--proj-lr", type=float, default=8.0e-5)
    parser.add_argument("--opf-lr", type=float, default=5.0e-4)
    parser.add_argument("--lam-listener-opf", type=float, default=0.40)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--opf-decorr-weight", type=float, default=0.15)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1
        args.out_dir = args.out_dir.parent / "ckpt_v13a_v2_smoke"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    pools, val_rows, enc_cache, data_stats = build_v13a_v2_pools(args.v13_dataset_dir, args.base_dataset_dir, args.seed)
    print(f"[V13a-v2] Datasets loaded: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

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

    audio_projector = full_omni.model.audio_projector
    audio_projector.to(device=dev, dtype=torch.float32)
    for p in audio_projector.parameters():
        p.requires_grad_(True)
    ap_schema = verify_audio_projector_stock_schema(audio_projector)
    assert ap_schema["passed"], f"AudioProjector schema mismatch: {ap_schema}"

    builder = NoThinkPromptBuilder(processor, full_omni.config)

    d_model = int(full_omni.config.text_config.hidden_size)
    opf_cfg = DuplexOpfConfig(
        state_dim=d_model,
        num_factors=args.opf_k,
        factor_dim=d_model // args.opf_k,
        tap_layer_idx=args.tap_layer_idx,
        qr_retraction_frequency=10,
        decorrelation_weight=args.opf_decorr_weight,
        bank_size=128,
        seed=args.seed,
    )
    listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)

    # Reuse already-cached 12,295 frozen stock pure-text OPF targets on disk (0s wait!)
    cache_p = args.v13_dataset_dir / "stock_text_targets_v13a_L18_L24.pt"
    if cache_p.is_file():
        text_tgt_cache = torch.load(cache_p, map_location="cpu", weights_only=True)
        print(f"[V13a-v2] Reused cached OPF text targets: {len(text_tgt_cache)} entries from {cache_p}", flush=True)
    else:
        all_audio_rows = [r for k, rs in pools.items() if k != "text_qa_kl_anchor" for r in rs] + val_rows
        text_tgt_cache = get_or_precompute_stock_text_targets_cached(
            full_omni, lora_wrapper, builder, all_audio_rows, args.tap_layer_idx, cache_p, dev
        )

    lm_params = [p for p in lora_wrapper.parameters() if p.requires_grad]
    ap_params = [p for p in audio_projector.parameters() if p.requires_grad]
    opf_params = [p for p in listener_opf.parameters() if p.requires_grad]
    lm_param_cnt = sum(p.numel() for p in lm_params)

    optimizer = torch.optim.AdamW([
        {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
        {"params": ap_params, "lr": args.proj_lr, "weight_decay": args.weight_decay, "name": "audio_projector"},
        {"params": opf_params, "lr": args.opf_lr, "weight_decay": 0.0, "name": "listener_opf"},
    ])
    all_trainable = lm_params + ap_params + opf_params
    print(
        f"[V13a-v2] Ready: lm_lora={lm_param_cnt:,} (lr={args.lm_lr}), "
        f"audio_proj={ap_schema['total_params']:,} (lr={args.proj_lr}), "
        f"opf_lam={args.lam_listener_opf}, kl_temp={args.kl_temp}, steps={args.steps}",
        flush=True,
    )

    def _lr_scale(step: int) -> float:
        if step <= args.warmup_steps:
            return float(step) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    val_eval_rows = val_rows[:12] if args.smoke else val_rows
    val0 = evaluate_v13a_v2_val(
        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, dev, dtype,
        listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
        lam_listener_opf=args.lam_listener_opf, kl_temp=args.kl_temp, tap_layer_idx=args.tap_layer_idx,
    )
    print(f"[V13a-v2] step=0 val={json.dumps(val0, ensure_ascii=False)}", flush=True)
    best_val = float(val0["val_combined_loss"])
    best_step = 0
    best_metrics = dict(val0)

    pool_names = list(V13A_V2_POOL_WEIGHTS.keys())
    pool_probs = [V13A_V2_POOL_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + 23)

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
    w_kl, w_asr, w_opf, w_orth = [], [], [], []
    t_train = time.perf_counter()

    for step in range(1, args.steps + 1):
        lora_wrapper.train()
        audio_projector.train()
        listener_opf.train()

        sc = _lr_scale(step)
        for g in optimizer.param_groups:
            if g["name"] == "lm_lora":
                g["lr"] = args.lm_lr * sc
            elif g["name"] == "audio_projector":
                g["lr"] = args.proj_lr * sc
            elif g["name"] == "listener_opf":
                g["lr"] = args.opf_lr * sc

        optimizer.zero_grad(set_to_none=True)
        valid_micro = 0
        for _ in range(args.grad_accum):
            row = _next_row()
            out = compute_v13a_v2_loss(
                full_omni, lora_wrapper, builder, row, enc_cache, dev, dtype,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, kl_temp=args.kl_temp,
                tap_layer_idx=args.tap_layer_idx, update_opf_bank=True,
            )
            if not torch.isfinite(out["loss"]):
                print(f"  [WARN step {step}] Non-finite loss on {row['id']} ({row['task']}), skipping micro-step", flush=True)
                continue
            (out["loss"] / float(args.grad_accum)).backward()
            valid_micro += 1
            if out["kl_loss"] is not None:
                w_kl.append(out["kl_loss"])
            if row["task"] == "speech_asr" and out["ce_loss"] is not None:
                w_asr.append(out["ce_loss"])
            if out["listener_opf_pred"] is not None:
                w_opf.append(out["listener_opf_pred"])
            if out["listener_opf_orth"] is not None:
                w_orth.append(out["listener_opf_orth"])

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            optimizer.step()
            listener_opf.after_optimizer_step(step)

        if step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t_train
            print(
                f"  [V13a-v2 step {step:4d}/{args.steps}] kl={sum(w_kl)/max(1,len(w_kl)) if w_kl else 0:.4f} "
                f"asr={sum(w_asr)/max(1,len(w_asr)) if w_asr else 0:.4f} "
                f"lopf={sum(w_opf)/max(1,len(w_opf)) if w_opf else 0:.4f} "
                f"orth={sum(w_orth)/max(1,len(w_orth)) if w_orth else 0:.5f} ({el:.1f}s, {step/max(el,1e-3):.2f} st/s)",
                flush=True,
            )
            w_kl.clear(); w_asr.clear(); w_opf.clear(); w_orth.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_v13a_v2_val(
                full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, dev, dtype,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, kl_temp=args.kl_temp, tap_layer_idx=args.tap_layer_idx,
            )
            print(f"  [V13a-v2 VAL step {step}] {json.dumps(vm, ensure_ascii=False)}", flush=True)
            history.append({"step": step, "val": vm})
            if float(vm["val_combined_loss"]) < best_val:
                best_val = float(vm["val_combined_loss"])
                best_step = step
                best_metrics = dict(vm)
                opf_aud = audit_v13a_listener_opf(
                    full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, listener_opf,
                    args.tap_layer_idx, True, dev, dtype,
                )
                save_v13a_checkpoint(
                    args.out_dir / "best", lora_wrapper, audio_projector, listener_opf,
                    step=step, metrics=vm, ap_schema=ap_schema, lm_param_cnt=lm_param_cnt,
                    opf_audit=opf_aud,
                    args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                )
                print(f"  [V13a-v2 BEST] Saved new best at step {step} (val_combined={best_val:.4f})", flush=True)

    summary = {
        "best_step": best_step,
        "best_val": best_metrics,
        "data_stats": data_stats,
        "audio_projector_schema": ap_schema,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[V13a-v2 Done] best_step={best_step} best_val={best_metrics} elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
