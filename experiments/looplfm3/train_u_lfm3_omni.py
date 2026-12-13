"""Phase 1 Tier-1 Annealing Distillation Trainer for U-LFM3-Omni (`u-lfm3-v1`, ADR-0015).

Trains the 12/12 U-LFM3-Omni overlay over frozen `LFM3-Omni-2B`:
  - Smoothly anneals Decoder Cross-Global layers (`L14, L18, L22`, plus `L12, L16, L20` in
    `strict_cross`) from `alpha = 0.0` (exact stock self-attention) to `alpha = 1.0`
    (pure encoder-cut-plane Cross-Global with 802-tok / 37-tok bounded tail window).
  - Trains Encoder MoLA memory branches (`L2, L6, L10`) from zero-initialized `mem_gate`
    so `R >= 2` learns causal cross-pass gain while keeping `R = 1` lossless.
  - Enforces On-Policy full-trajectory top-k KL + one-sided premature-EOS guard +
    `DepthDecoder` 12-codebook KL + L23 hidden MSE using the same frozen `LFM3-Omni-2B`
    in single-copy VRAM (`model.forward_stock_teacher`).

Data sources (select one):
  1. `--v2-pools <path.pt>`: reuse cached real 5-modality `train_omni_loop_v2.py` pools.
  2. `--suite <dir>`: reuse `omni_suite.py` multimodal suite (`train.json`).
  3. `--pilot-local`: zero-download trilingual text + step-by-step reasoning + On-Policy
     retention + `DepthDecoder` speech trajectories for rapid local MPS/CUDA verification.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from eval_official_benchmarks import audio_to_16k_mono
from gate2_gsm8k import extract_gsm8k_pred
from loop_lfm3 import load_lfm3_omni_full
from omni_suite import SPEECH_OUT_TRAIN_TEXTS, TEXT_RET_TRAIN
from train_loop import chunked_sparse_kl, extract_topk_teacher
from train_omni_loop import (
    _eos_ids_from_omni,
    _suppress_ids_from_omni,
    build_speech_retention_trajectory,
    build_supervised_embeds,
    prepare_modal_prompt_embeds,
    speech_depth_retention_loss,
    supervised_ce_from_embeds,
)
from train_omni_loop_v2 import (
    build_audio_and_asr_pools,
    build_text_pools,
    build_vision_pools,
    encode_conv_embeds,
    full_trajectory_retention_loss,
)
from u_lfm3 import ULfm3Model, UMoltConfig, UMoltRuntimeOptions, chunked_lm_head_cross_entropy


# ---------------------------------------------------------------------------
# Alpha annealing schedule & optimizer groups
# ---------------------------------------------------------------------------


def compute_alpha(step: int, total_steps: int, *, alpha_start: float, alpha_end: float, warmup_frac: float) -> float:
    """Linear annealing from `alpha_start` to `alpha_end` over the first `warmup_frac` of steps."""
    if total_steps <= 1 or warmup_frac <= 0.0:
        return float(alpha_end)
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    t = min(1.0, max(0.0, float(step) / float(warmup_steps)))
    return float(alpha_start + (alpha_end - alpha_start) * t)


def resolve_stage_settings(args: argparse.Namespace) -> None:
    """Apply Stage-1a / Stage-1b defaults without clobbering explicit user flags."""
    if args.stage == "1a":
        # Stage-1a: pure lossless `alpha: 0 -> 1` consolidation across 5 modalities + speech DepthDecoder.
        # Keeps Encoder MoLA frozen (`mem_gate=0`) and runs fast `depth=1` Decoder-only backprop.
        args.freeze_mola = True
        if args.alpha_start is None:
            args.alpha_start = 0.0
        if args.alpha_end is None:
            args.alpha_end = 1.0
        if args.alpha_warmup_frac is None:
            args.alpha_warmup_frac = 0.45
        if args.train_depth is None:
            args.train_depth = 1
        if args.lam_sup_ce is None:
            args.lam_sup_ce = 0.0
        if args.lam_ret_r1 is None:
            args.lam_ret_r1 = 1.0
        if args.lam_ret_r2 is None:
            args.lam_ret_r2 = 0.0
    elif args.stage == "1b":
        # Stage-1b: causal multi-pass MoLA training at fixed `alpha = 1.0` with frozen Decoder so
        # `R = 1` stays bit-identical to Stage-1a and 100% of `R >= 2` lift must come from MoLA.
        if not args.unfreeze_decoder:
            args.freeze_decoder = True
        if args.alpha_start is None:
            args.alpha_start = 1.0
        if args.alpha_end is None:
            args.alpha_end = 1.0
        if args.alpha_warmup_frac is None:
            args.alpha_warmup_frac = 0.0
        if args.train_depth is None:
            args.train_depth = 2
        if args.lam_sup_ce is None:
            args.lam_sup_ce = 1.0
        if args.lam_ret_r1 is None:
            args.lam_ret_r1 = 0.0 if args.freeze_decoder else 1.0
        if args.lam_ret_r2 is None:
            args.lam_ret_r2 = 0.8
    elif args.stage == "1c":
        # Stage-1c: single-pass R=1 Prompt-Only Encoder FFN LoRA (zero MoLA, fixed alpha=1.0,
        # frozen Decoder by default) trained with full-modality + TTS retention and verified long-chain CoT.
        args.freeze_mola = True
        args.no_mola = True
        args.prompt_encoder_lora = True
        if not args.unfreeze_decoder:
            args.freeze_decoder = True
        if args.alpha_start is None:
            args.alpha_start = 1.0
        if args.alpha_end is None:
            args.alpha_end = 1.0
        if args.alpha_warmup_frac is None:
            args.alpha_warmup_frac = 0.0
        if args.train_depth is None:
            args.train_depth = 1
        if args.lam_sup_ce is None:
            args.lam_sup_ce = 0.8
        if args.lam_ret_r1 is None:
            args.lam_ret_r1 = 1.25
        if args.lam_ret_r2 is None:
            args.lam_ret_r2 = 0.0
    elif args.stage == "umolt":
        # Paper-faithful U-MoLT (`arXiv:2611.34923`): unified-softmax MoLA + shared Encoder LoRA +
        # Loop-Forcing multi-loop supervision + smooth `beta: 0.05 -> 1.0` memory-key annealing.
        if getattr(args, "mola_mode", None) is None:
            args.mola_mode = "unified"
        args.always_encoder_lora = True
        if getattr(args, "default_decode_schedule", "auto") == "auto":
            args.default_decode_schedule = "mol_hybrid_2"
        if args.alpha_start is None:
            args.alpha_start = 1.0 if getattr(args, "init_adapter", None) else 0.0
        if args.alpha_end is None:
            args.alpha_end = 1.0
        if args.alpha_warmup_frac is None:
            args.alpha_warmup_frac = 0.0 if args.alpha_start >= 1.0 else 0.35
        if getattr(args, "beta_start", None) is None:
            args.beta_start = 0.05
        if getattr(args, "beta_end", None) is None:
            args.beta_end = 1.0
        if getattr(args, "beta_warmup_frac", None) is None:
            args.beta_warmup_frac = 0.40
        if args.train_depth is None:
            args.train_depth = 3
        if args.lam_sup_ce is None:
            args.lam_sup_ce = 0.75
        if args.lam_ret_r1 is None:
            args.lam_ret_r1 = 1.0
        if args.lam_ret_r2 is None:
            args.lam_ret_r2 = 1.0
    else:
        if args.alpha_start is None:
            args.alpha_start = 0.0
        if args.alpha_end is None:
            args.alpha_end = 1.0
        if args.alpha_warmup_frac is None:
            args.alpha_warmup_frac = 0.45
        if args.train_depth is None:
            args.train_depth = 2
        if args.lam_sup_ce is None:
            args.lam_sup_ce = 0.6
        if args.lam_ret_r1 is None:
            args.lam_ret_r1 = 1.0
        if args.lam_ret_r2 is None:
            args.lam_ret_r2 = 0.5
    if getattr(args, "beta_start", None) is None:
        args.beta_start = 1.0
    if getattr(args, "beta_end", None) is None:
        args.beta_end = 1.0
    if getattr(args, "beta_warmup_frac", None) is None:
        args.beta_warmup_frac = 0.0


def apply_freeze_flags(
    model: ULfm3Model,
    *,
    freeze_mola: bool = False,
    freeze_encoder_lora: Optional[bool] = None,
    encoder_lora_start_layer: int = 0,
    freeze_cross: bool = False,
    freeze_decoder_lora: bool = False,
    freeze_decoder_op_lora: bool = False,
    freeze_decoder_ffn_lora: bool = False,
) -> Dict[str, int]:
    """Toggle `requires_grad` per overlay group and return active trainable parameter counts."""
    f_enc_lora = freeze_mola if freeze_encoder_lora is None else freeze_encoder_lora
    is_unified_mola = getattr(model.cfg, "mola_mode", "legacy_gated") == "unified"
    for mola in model.mola_branches.values():
        for name, p in mola.named_parameters():
            if is_unified_mola and name == "mem_gate":
                p.requires_grad_(False)
            else:
                p.requires_grad_(not freeze_mola)
    for l_str, lmap in model.encoder_ffn_loras.items():
        layer_frozen = f_enc_lora or (int(l_str) < int(encoder_lora_start_layer))
        for lora in lmap.values():
            lora.lora_a.requires_grad_(not layer_frozen)
            lora.lora_b.requires_grad_(not layer_frozen)
    for p in model.cross_overlays.parameters():
        p.requires_grad_(not freeze_cross)
    for lmap in model.decoder_loras.values():
        for proj_name, lora in lmap.items():
            is_ffn = proj_name.startswith("feed_forward.")
            frozen = freeze_decoder_lora or (freeze_decoder_ffn_lora if is_ffn else freeze_decoder_op_lora)
            lora.lora_a.requires_grad_(not frozen)
            lora.lora_b.requires_grad_(not frozen)
    lora_ids = {
        id(p)
        for group in (model.encoder_ffn_loras, model.decoder_loras)
        for lmap in group.values()
        for lora in lmap.values()
        for p in (lora.lora_a, lora.lora_b)
    }
    return {
        "active_mola": sum(p.numel() for p in model.mola_branches.parameters() if p.requires_grad),
        "active_encoder_lora": sum(
            p.numel()
            for lmap in model.encoder_ffn_loras.values()
            for lora in lmap.values()
            for p in (lora.lora_a, lora.lora_b)
            if p.requires_grad
        ),
        "active_cross": sum(p.numel() for p in model.cross_overlays.parameters() if p.requires_grad),
        "active_decoder_lora": sum(
            p.numel()
            for lmap in model.decoder_loras.values()
            for lora in lmap.values()
            for p in (lora.lora_a, lora.lora_b)
            if p.requires_grad
        ),
        "active_backbone": sum(p.numel() for p in model.backbone_trainable_parameters() if id(p) not in lora_ids),
    }


def decoder_hidden_alignment_loss(
    student_normed: torch.Tensor,
    teacher_normed: torch.Tensor,
    student_layers: Dict[int, torch.Tensor],
    teacher_layers: Dict[int, torch.Tensor],
    prompt_len: int,
    *,
    prompt_weight: float = 1.0,
    resp_weight: float = 2.0,
) -> torch.Tensor:
    """Scale-normalized Relative MSE + Cosine hidden alignment over `0..T` across Decoder anchor
    layers (L14/L18/L22) and final normed L23, balancing prompt and response means independently
    so short 1-2 token answers (MCQ / AudioQA) still receive full response-side supervision."""
    t_len = int(student_normed.shape[1])
    w0 = max(0, min(prompt_len - 1, t_len - 1))
    pw = float(prompt_weight)
    rw = float(resp_weight)
    denom = max(1e-6, pw + rw)

    def pair_loss(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        sf = s.float()
        tf = t.detach().float()
        diff_sq = (sf - tf).pow(2).mean(dim=-1)
        t_energy = tf.pow(2).mean(dim=-1).clamp_min(1e-4)
        tok_err = (diff_sq / t_energy) + (1.0 - F.cosine_similarity(sf, tf, dim=-1))
        resp_err = tok_err[:, w0:].mean()
        if w0 > 0 and pw > 0.0:
            prompt_err = tok_err[:, :w0].mean()
            return (pw * prompt_err + rw * resp_err) / denom
        return resp_err

    losses: List[torch.Tensor] = [pair_loss(student_normed, teacher_normed)]
    for l_idx in sorted(teacher_layers.keys()):
        if l_idx in student_layers:
            losses.append(pair_loss(student_layers[l_idx], teacher_layers[l_idx]))
    return sum(losses) / float(len(losses))


def build_optimizer(
    model: ULfm3Model,
    *,
    mola_gate_lr: float,
    mola_proj_lr: float,
    cross_lr: float,
    lora_lr: float,
    enc_lora_lr: Optional[float] = None,
    backbone_lr: float = 2e-5,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    mola_gates: List[torch.nn.Parameter] = []
    mola_projs: List[torch.nn.Parameter] = []
    for mola in model.mola_branches.values():
        if mola.mem_gate.requires_grad:
            mola_gates.append(mola.mem_gate)
        for p in (mola.mem_kv_norm, mola.mem_k_norm, mola.mem_k_proj.weight, mola.mem_v_proj.weight):
            if p.requires_grad:
                mola_projs.append(p)

    enc_lora_params: List[torch.nn.Parameter] = [
        p
        for lmap in model.encoder_ffn_loras.values()
        for lora in lmap.values()
        for p in (lora.lora_a, lora.lora_b)
        if p.requires_grad
    ]
    cross_params: List[torch.nn.Parameter] = [p for p in model.cross_overlays.parameters() if p.requires_grad]
    lora_params: List[torch.nn.Parameter] = [
        p
        for lmap in model.decoder_loras.values()
        for lora in lmap.values()
        for p in (lora.lora_a, lora.lora_b)
        if p.requires_grad
    ]
    overlay_ids = {id(p) for p in (mola_gates + mola_projs + enc_lora_params + cross_params + lora_params)}
    backbone_decay: List[torch.nn.Parameter] = []
    backbone_no_decay: List[torch.nn.Parameter] = []
    for p in model.backbone_trainable_parameters():
        if id(p) in overlay_ids:
            continue
        if p.ndim >= 2:
            backbone_decay.append(p)
        else:
            backbone_no_decay.append(p)

    groups = []
    if mola_gates:
        groups.append({"params": mola_gates, "lr": mola_gate_lr, "weight_decay": 0.0, "name": "mola_gate"})
    if mola_projs:
        groups.append({"params": mola_projs, "lr": mola_proj_lr, "weight_decay": weight_decay, "name": "mola_proj"})
    if enc_lora_params:
        groups.append(
            {
                "params": enc_lora_params,
                "lr": lora_lr if enc_lora_lr is None else enc_lora_lr,
                "weight_decay": weight_decay,
                "name": "encoder_lora",
            }
        )
    if cross_params:
        groups.append({"params": cross_params, "lr": cross_lr, "weight_decay": weight_decay, "name": "cross"})
    if lora_params:
        groups.append({"params": lora_params, "lr": lora_lr, "weight_decay": weight_decay, "name": "decoder_lora"})
    if backbone_decay:
        groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay, "name": "backbone"})
    if backbone_no_decay:
        groups.append(
            {"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0, "name": "backbone_no_decay"}
        )
    if not groups:
        raise ValueError("No trainable parameters left after applying freeze flags")
    all_cuda = all(p.is_cuda for g in groups for p in g["params"])
    if all_cuda:
        try:
            return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def supervised_ce_with_eos_guard(
    model: ULfm3Model,
    student_normed: torch.Tensor,
    t1_normed: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_len: int,
    eos_id: int,
    *,
    lam_eos_guard: float = 0.0,
    lam_sup_kl: float = 0.0,
    kl_anchor_normed: Optional[torch.Tensor] = None,
    chunk_ce_tokens: int = 1024,
) -> Tuple[torch.Tensor, float]:
    """Supervised answer CE + optional KL trust region + one-sided premature-EOS guard."""
    n_tgt = int(target_ids.shape[1])
    target_h = student_normed[:, prompt_len - 1 : prompt_len - 1 + n_tgt, :]
    use_chunked = (target_h.shape[0] * n_tgt) > int(chunk_ce_tokens)
    if use_chunked:
        loss = chunked_lm_head_cross_entropy(model, target_h, target_ids, chunk_tokens=int(chunk_ce_tokens))
        logits = None
    else:
        logits = model.project_logits(target_h).to(torch.float32)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1))
    if lam_sup_kl > 0.0:
        ref_h = t1_normed if kl_anchor_normed is None else kl_anchor_normed
        ref_slice = ref_h[:, prompt_len - 1 : prompt_len - 1 + n_tgt, :]
        with torch.no_grad():
            idx, lp = extract_topk_teacher(model, ref_slice)
        kl_tr = chunked_sparse_kl(model, target_h, idx, lp)
        loss = loss + lam_sup_kl * kl_tr
    if lam_eos_guard > 0.0 and n_tgt >= 4:
        if logits is not None:
            st_nonterm_lp = F.log_softmax(logits[:, :-1, :], dim=-1)[..., eos_id]
        else:
            # Compute EOS log-prob chunkwise to avoid materializing full [B, N, V] logits.
            st_eos_chunks: List[torch.Tensor] = []
            c_step = max(1, int(chunk_ce_tokens) // max(1, int(target_h.shape[0])))
            for s0 in range(0, n_tgt - 1, c_step):
                lg_c = model.project_logits(target_h[:, s0 : min(n_tgt - 1, s0 + c_step), :]).to(torch.float32)
                st_eos_chunks.append(F.log_softmax(lg_c, dim=-1)[..., eos_id])
            st_nonterm_lp = torch.cat(st_eos_chunks, dim=1)
        with torch.no_grad():
            t1_nonterm_h = t1_normed[:, prompt_len - 1 : prompt_len - 1 + n_tgt - 1, :]
            if (t1_nonterm_h.shape[0] * t1_nonterm_h.shape[1]) <= int(chunk_ce_tokens):
                t1_nonterm_lp = F.log_softmax(model.project_logits(t1_nonterm_h).to(torch.float32), dim=-1)[..., eos_id]
            else:
                t1_eos_chunks: List[torch.Tensor] = []
                c_step = max(1, int(chunk_ce_tokens) // max(1, int(t1_nonterm_h.shape[0])))
                for s0 in range(0, t1_nonterm_h.shape[1], c_step):
                    lg_t = model.project_logits(t1_nonterm_h[:, s0 : min(t1_nonterm_h.shape[1], s0 + c_step), :]).to(
                        torch.float32
                    )
                    t1_eos_chunks.append(F.log_softmax(lg_t, dim=-1)[..., eos_id])
                t1_nonterm_lp = torch.cat(t1_eos_chunks, dim=1)
        eos_pen = F.relu(st_nonterm_lp - t1_nonterm_lp).pow(2).mean()
        return loss + lam_eos_guard * eos_pen, float(eos_pen.item())
    return loss, 0.0


# ---------------------------------------------------------------------------
# Zero-download local pilot corpus (step-by-step reasoning + On-Policy ret + TTS)
# ---------------------------------------------------------------------------


def _make_step_by_step_state_problem(rng: random.Random, lang: str) -> Tuple[str, str]:
    """Generate a deterministic multi-step state-tracking problem with full step-by-step trace."""
    x = rng.randint(2, 12)
    y = rng.randint(2, 12)
    a = rng.randint(2, 7)
    b = rng.randint(2, 6)
    mod = rng.randint(5, 11)
    c = rng.randint(1, 8)

    x1 = x + a
    y1 = y + x1
    x2 = (x1 * b) % mod
    y2 = y1 - x2 + c

    if lang == "zh":
        prompt = (
            f"初始状态：x = {x}, y = {y}。\n"
            f"1. x = x + {a}\n"
            f"2. y = y + x\n"
            f"3. x = (x * {b}) % {mod}\n"
            f"4. y = y - x + {c}\n"
            "请逐步推导每一步后的状态，并在最后一行写 `#### <y>`。"
        )
        answer = (
            f"第1步：x = {x} + {a} = {x1}，y = {y}。\n"
            f"第2步：y = {y} + {x1} = {y1}，x = {x1}。\n"
            f"第3步：x = ({x1} * {b}) % {mod} = {x1 * b} % {mod} = {x2}。\n"
            f"第4步：y = {y1} - {x2} + {c} = {y2}。\n"
            f"#### {y2}"
        )
    elif lang == "ja":
        prompt = (
            f"初期状態: x = {x}, y = {y}。\n"
            f"1. x = x + {a}\n"
            f"2. y = y + x\n"
            f"3. x = (x * {b}) % {mod}\n"
            f"4. y = y - x + {c}\n"
            "各ステップを順に計算し、最後の行に `#### <y>` を書いてください。"
        )
        answer = (
            f"ステップ1: x = {x} + {a} = {x1}, y = {y}。\n"
            f"ステップ2: y = {y} + {x1} = {y1}, x = {x1}。\n"
            f"ステップ3: x = ({x1} * {b}) % {mod} = {x2}。\n"
            f"ステップ4: y = {y1} - {x2} + {c} = {y2}。\n"
            f"#### {y2}"
        )
    else:
        prompt = (
            f"Initial state: x = {x}, y = {y}.\n"
            f"1. x = x + {a}\n"
            f"2. y = y + x\n"
            f"3. x = (x * {b}) % {mod}\n"
            f"4. y = y - x + {c}\n"
            "Solve step by step and end your final answer with `#### <y>`."
        )
        answer = (
            f"Step 1: x = {x} + {a} = {x1}, y = {y}.\n"
            f"Step 2: y = {y} + {x1} = {y1}, x = {x1}.\n"
            f"Step 3: x = ({x1} * {b}) % {mod} = {x1 * b} % {mod} = {x2}.\n"
            f"Step 4: y = {y1} - {x2} + {c} = {y2}.\n"
            f"#### {y2}"
        )
    return prompt, answer


@torch.no_grad()
def build_pilot_local_pools(
    full_omni,
    processor,
    model: ULfm3Model,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    n_reason_train: int = 24,
    n_reason_val: int = 8,
    n_ret_per_lang: int = 4,
    n_speech_per_lang: int = 2,
    n_fleurs_per_lang: int = 6,
    n_gsm8k: int = 0,
    fleurs_dir: Optional[str] = None,
    gsm8k_json: Optional[str] = None,
    max_ret_tokens: int = 96,
    max_audio_frames: int = 48,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build local pilot pools (step-by-step reasoning + optional GSM8K + On-Policy text/ASR + TTS)."""
    rng = random.Random(seed)
    tokenizer = processor.tokenizer
    langs = ("zh", "en", "ja")
    rt_stock = UMoltRuntimeOptions(
        prefill_depth=1, text_decode_depth=1, cross_alpha=0.0, use_tail_skip=False, use_decoder_lora=False
    )

    sup_train: List[Dict[str, Any]] = []
    sup_val: List[Dict[str, Any]] = []
    ret_train: List[Dict[str, Any]] = []
    ret_val: List[Dict[str, Any]] = []

    # Optional real GSM8K train JSON with On-Policy T1 difficulty stratification
    if gsm8k_json and Path(gsm8k_json).is_file() and n_gsm8k > 0:
        rows = json.loads(Path(gsm8k_json).read_text(encoding="utf-8"))
        rng.shuffle(rows)
        n_right = 0
        n_wrong = 0
        for idx, r in enumerate(rows[:n_gsm8k]):
            q = str(r["question"]).strip()
            gold = str(r["gold"]).strip()
            ans = f"{str(r['reasoning']).strip()}\n#### {gold}"
            conv = [
                {"role": "system", "content": "Respond with text."},
                {"role": "user", "content": f"{q}\n\nSolve step by step and end your final answer with `#### <number>`."},
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            gen_ids = model.generate_greedy(
                prompt_embeds=embs,
                max_new_tokens=220,
                stop_token_ids=stop_ids,
                suppress_token_ids=suppress_ids,
                runtime=rt_stock,
            )
            t1_out = tokenizer.decode([t for t in gen_ids if t not in stop_ids], skip_special_tokens=True).strip()
            if extract_gsm8k_pred(t1_out) == gold and len(t1_out) >= 24:
                n_right += 1
                rec = {"source": "gsm8k_t1_right", "prompt_embeds": embs, "response": t1_out, "enforce_eos_guard": True}
                (ret_val if n_right % 6 == 0 else ret_train).append(rec)
            else:
                n_wrong += 1
                rec = {"source": "gsm8k_t1_wrong", "prompt_embeds": embs, "answer": ans}
                if n_wrong % 5 == 0:
                    sup_val.append(rec)
                else:
                    sup_train.extend([rec, rec])
        print(f"[u-lfm3] Local GSM8K T1 filter ({min(n_gsm8k, len(rows))}): right={n_right}, wrong={n_wrong}", flush=True)

    for split_list, count in ((sup_train, n_reason_train), (sup_val, n_reason_val)):
        for i in range(count):
            lang = langs[i % len(langs)]
            prompt, answer = _make_step_by_step_state_problem(rng, lang)
            conv = [
                {"role": "system", "content": "Respond with text."},
                {"role": "user", "content": prompt},
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            split_list.append({"source": f"pilot_reason_{lang}", "prompt_embeds": embs, "answer": answer})

    for lang in langs:
        prompts = list(TEXT_RET_TRAIN.get(lang, []))
        for idx, prompt in enumerate(prompts[: n_ret_per_lang + 1]):
            conv = [
                {"role": "system", "content": "Respond with text."},
                {"role": "user", "content": prompt},
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            gen_ids = model.generate_greedy(
                prompt_embeds=embs,
                max_new_tokens=max_ret_tokens,
                stop_token_ids=stop_ids,
                suppress_token_ids=suppress_ids,
                runtime=rt_stock,
            )
            trimmed = [t for t in gen_ids if t not in stop_ids]
            resp = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
            if not resp:
                continue
            rec = {
                "source": f"pilot_ret_{lang}",
                "prompt_embeds": embs,
                "response": resp,
                "enforce_eos_guard": True,
            }
            if idx == n_ret_per_lang:
                ret_val.append(rec)
            else:
                ret_train.append(rec)

    # Optional local real human FLEURS WAVs (On-Policy stock ASR trajectories, zero network)
    if fleurs_dir and Path(fleurs_dir).is_dir() and n_fleurs_per_lang > 0:
        fleurs_root = Path(fleurs_dir)
        fspecs = (
            ("en_us", "Perform ASR in English."),
            ("cmn_hans_cn", "Perform ASR in Chinese."),
            ("ja_jp", "Perform ASR in Japanese."),
        )
        n_asr_added = 0
        for fcode, sys_asr in fspecs:
            sub = fleurs_root / fcode
            if not sub.is_dir():
                continue
            wavs = sorted(sub.glob("*.wav"))
            rng.shuffle(wavs)
            for idx_w, wp in enumerate(wavs[: n_fleurs_per_lang + 1]):
                wav = audio_to_16k_mono(wp)
                conv_asr = [{"role": "system", "content": sys_asr}, {"role": "user", "content": [{"type": "audio", "audio": wav}]}]
                embs_asr, _ = encode_conv_embeds(full_omni, processor, conv_asr)
                gen_ids = model.generate_greedy(
                    prompt_embeds=embs_asr,
                    max_new_tokens=96,
                    stop_token_ids=stop_ids,
                    suppress_token_ids=suppress_ids,
                    runtime=rt_stock,
                )
                hyp = tokenizer.decode([t for t in gen_ids if t not in stop_ids], skip_special_tokens=True).strip()
                if not hyp:
                    continue
                rec = {
                    "source": f"fleurs_local_{fcode}",
                    "prompt_embeds": embs_asr,
                    "response": hyp,
                    "enforce_eos_guard": False,
                }
                if idx_w == n_fleurs_per_lang:
                    ret_val.append(rec)
                else:
                    ret_train.append(rec)
                n_asr_added += 1
        print(f"[u-lfm3] Added {n_asr_added} local real-speech FLEURS On-Policy ASR retention items", flush=True)

    lang_tts_sys = {
        "zh": "Perform TTS in Chinese using a female voice.",
        "en": "Perform TTS in American English using a female voice.",
        "ja": "Perform TTS in Japanese using a female voice.",
    }
    speech_train: List[Dict[str, Any]] = []
    speech_val: List[Dict[str, Any]] = []
    for lang in langs:
        sents = list(SPEECH_OUT_TRAIN_TEXTS.get(lang, []))
        for idx, text in enumerate(sents[: n_speech_per_lang + 1]):
            it = {
                "modality": "speech_out",
                "lang": lang,
                "mode": "audio",
                "system": lang_tts_sys[lang],
                "prompt": text,
            }
            traj = build_speech_retention_trajectory(full_omni, processor, it, max_audio_frames=max_audio_frames)
            if traj is None:
                continue
            if idx == n_speech_per_lang:
                speech_val.append(traj)
            else:
                speech_train.append(traj)

    return {
        "sup_train": sup_train,
        "sup_val": sup_val,
        "ret_train": ret_train,
        "ret_val": ret_val,
        "speech_train": speech_train,
        "speech_val": speech_val,
    }


class _StockT1Proxy:
    """Adapter exposing `generate_greedy` as exact frozen `LFM3-Omni-2B` for `train_omni_loop_v2` pool builders."""

    def __init__(self, model: ULfm3Model) -> None:
        self._model = model
        self._rt_stock = UMoltRuntimeOptions(
            prefill_depth=1, text_decode_depth=1, cross_alpha=0.0, use_tail_skip=False, use_decoder_lora=False
        )

    def generate_greedy(
        self,
        *,
        prompt_embeds: torch.Tensor,
        max_new_tokens: int,
        stop_token_ids: Sequence[int],
        suppress_token_ids: Sequence[int],
        runtime: Any = None,
    ) -> List[int]:
        return self._model.generate_greedy(
            prompt_embeds=prompt_embeds,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_token_ids,
            suppress_token_ids=suppress_token_ids,
            runtime=self._rt_stock,
        )


def _normalize_v2_raw_pools(raw: Dict[str, List[Dict[str, Any]]], seed: int = 42) -> Dict[str, Any]:
    """Convert raw `train_omni_loop_v2` pool dict into stratified U-LFM3 train/val pools."""
    rng = random.Random(seed)

    def split_pool(items: Sequence[Dict[str, Any]], val_cap: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        buf = list(items)
        rng.shuffle(buf)
        if not buf:
            return [], []
        n_val = min(val_cap, max(1, len(buf) // 12)) if len(buf) >= 6 else 0
        return buf[n_val:], buf[:n_val]

    text_cot_tr, text_cot_va = split_pool(raw.get("text_cot", []), 12)
    vis_sup_tr, vis_sup_va = split_pool(raw.get("vision_sup", []), 8)
    aud_sup_tr, aud_sup_va = split_pool(raw.get("audio_sup", []), 4)

    ret_long_tr, ret_long_va = split_pool(raw.get("ret_long", []), 8)
    ret_mcq_tr, ret_mcq_va = split_pool(raw.get("ret_mcq_direct", []), 6)
    ret_vis_tr, ret_vis_va = split_pool(raw.get("ret_vision", []), 6)
    ret_aud_tr, ret_aud_va = split_pool(raw.get("ret_audio_qa", []), 4)

    asr_norm = [
        {
            "source": r.get("source", "asr_real"),
            "prompt_embeds": r["prompt_embeds"],
            "response": r["reference"],
            "enforce_eos_guard": False,
        }
        for r in raw.get("ret_asr_real", [])
    ]
    ret_asr_tr, ret_asr_va = split_pool(asr_norm, 6)
    sp_tr, sp_va = split_pool(raw.get("speech_trajs", []), 4)

    return {
        "sup_train": text_cot_tr + vis_sup_tr + aud_sup_tr,
        "sup_by_mod": {"text_cot": text_cot_tr, "vision_sup": vis_sup_tr, "audio_sup": aud_sup_tr},
        "sup_val": text_cot_va + vis_sup_va + aud_sup_va,
        "ret_train": ret_long_tr + ret_mcq_tr + ret_vis_tr + ret_aud_tr + ret_asr_tr,
        "ret_text_train": ret_long_tr + ret_mcq_tr,
        "ret_mm_train": ret_vis_tr + ret_aud_tr,
        "ret_by_cat": {
            "long": list(ret_long_tr),
            "mcq": list(ret_mcq_tr),
            "vision": list(ret_vis_tr),
            "audio_qa": list(ret_aud_tr),
        },
        "ret_asr_train": ret_asr_tr,
        "ret_val": ret_long_va + ret_mcq_va + ret_vis_va + ret_aud_va + ret_asr_va,
        "speech_train": sp_tr,
        "speech_val": sp_va,
    }


def build_or_load_v2_pools(
    full_omni,
    processor,
    model: ULfm3Model,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    cache_dir: Path,
    dtype_tag: str,
    gsm8k_filter: int = 300,
    n_ret_open_per_lang: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build or reload incremental per-modality real 5-modality `v2` pools."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pool_pt = cache_dir / f"v2_s2_pools_{dtype_tag}_f{gsm8k_filter}.pt"
    if pool_pt.is_file():
        print(f"[u-lfm3] Loading cached full v2 pools from {pool_pt}", flush=True)
        raw = torch.load(pool_pt, map_location="cpu", weights_only=False)
        return _normalize_v2_raw_pools(raw, seed=seed)

    tb = time.time()
    proxy = _StockT1Proxy(model)

    text_pt = cache_dir / f"v2_s2_text_{dtype_tag}_f{gsm8k_filter}.pt"
    if text_pt.is_file():
        print(f"[u-lfm3] Loading cached v2 text pools from {text_pt}", flush=True)
        text_cot, ret_long, ret_mcq_direct = torch.load(text_pt, map_location="cpu", weights_only=False)
    else:
        text_cot, ret_long, ret_mcq_direct = build_text_pools(
            full_omni,
            processor,
            proxy,  # type: ignore[arg-type]
            stop_ids,
            suppress_ids,
            n_gsm8k_filter=gsm8k_filter,
            n_ret_open_per_lang=n_ret_open_per_lang,
            seed=seed,
        )
        torch.save((text_cot, ret_long, ret_mcq_direct), text_pt)
        print(f"[u-lfm3] Saved v2 text pool checkpoint to {text_pt}", flush=True)

    vision_pt = cache_dir / f"v2_s2_vision_{dtype_tag}.pt"
    if vision_pt.is_file():
        print(f"[u-lfm3] Loading cached v2 vision pools from {vision_pt}", flush=True)
        vision_sup, ret_vision = torch.load(vision_pt, map_location="cpu", weights_only=False)
    else:
        vision_sup, ret_vision = build_vision_pools(
            full_omni,
            processor,
            proxy,  # type: ignore[arg-type]
            stop_ids,
            suppress_ids,
            seed=seed,
        )
        torch.save((vision_sup, ret_vision), vision_pt)
        print(f"[u-lfm3] Saved v2 vision pool checkpoint to {vision_pt}", flush=True)

    audio_pt = cache_dir / f"v2_s2_audio_{dtype_tag}.pt"
    if audio_pt.is_file():
        print(f"[u-lfm3] Loading cached v2 audio pools from {audio_pt}", flush=True)
        audio_sup, ret_audio_qa, ret_asr_real, speech_trajs = torch.load(audio_pt, map_location="cpu", weights_only=False)
    else:
        audio_sup, ret_audio_qa, ret_asr_real, speech_trajs = build_audio_and_asr_pools(
            full_omni,
            processor,
            proxy,  # type: ignore[arg-type]
            stop_ids,
            suppress_ids,
            cache_dir,
            seed=seed,
        )
        torch.save((audio_sup, ret_audio_qa, ret_asr_real, speech_trajs), audio_pt)
        print(f"[u-lfm3] Saved v2 audio pool checkpoint to {audio_pt}", flush=True)

    raw = {
        "text_cot": text_cot,
        "vision_sup": vision_sup,
        "audio_sup": audio_sup,
        "ret_long": ret_long,
        "ret_mcq_direct": ret_mcq_direct,
        "ret_vision": ret_vision,
        "ret_audio_qa": ret_audio_qa,
        "ret_asr_real": ret_asr_real,
        "speech_trajs": speech_trajs,
    }
    torch.save(raw, pool_pt)
    print(f"[u-lfm3] Built & saved full v2 pools to {pool_pt} in {time.time() - tb:.1f}s", flush=True)
    return _normalize_v2_raw_pools(raw, seed=seed)


def _load_external_pools(
    full_omni,
    processor,
    *,
    v2_pools_path: Optional[str],
    suite_dir: Optional[str],
    seed: int = 42,
) -> Dict[str, Any]:
    if v2_pools_path:
        raw = torch.load(v2_pools_path, map_location="cpu", weights_only=False)
        return _normalize_v2_raw_pools(raw, seed=seed)

    assert suite_dir is not None
    suite_path = Path(suite_dir)
    train_items = json.loads((suite_path / "train.json").read_text())
    sup_all: List[Dict[str, Any]] = []
    ret_all: List[Dict[str, Any]] = []
    speech_all: List[Dict[str, Any]] = []
    for item in train_items:
        mod = str(item["modality"])
        if mod == "speech_out":
            traj = build_speech_retention_trajectory(full_omni, processor, item, max_audio_frames=64)
            if traj is not None:
                speech_all.append(traj)
            continue
        embs, _ = prepare_modal_prompt_embeds(full_omni, processor, item)
        if mod in ("text_ret", "audio_asr"):
            resp = str(item.get("reference") or item.get("answer") or "")
            ret_all.append(
                {"source": mod, "prompt_embeds": embs.to("cpu"), "response": resp, "enforce_eos_guard": False}
            )
        else:
            sup_all.append({"source": mod, "prompt_embeds": embs.to("cpu"), "answer": str(item["answer"])})
    n_sup_val = max(4, min(16, len(sup_all) // 10)) if sup_all else 0
    n_ret_val = max(2, min(12, len(ret_all) // 10)) if ret_all else 0
    n_sp_val = max(1, min(4, len(speech_all) // 5)) if speech_all else 0
    return {
        "sup_train": sup_all[n_sup_val:],
        "sup_val": sup_all[:n_sup_val],
        "ret_train": ret_all[n_ret_val:],
        "ret_val": ret_all[:n_ret_val],
        "speech_train": speech_all[n_sp_val:],
        "speech_val": speech_all[:n_sp_val],
    }


# ---------------------------------------------------------------------------
# Held-out Phase 1 gate diagnostics (R=1 retention, R=2 causal gain, tail skip)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_phase1_gates(
    full_omni,
    tokenizer,
    model: ULfm3Model,
    pools: Dict[str, List[Dict[str, Any]]],
    *,
    eos_id: int,
    device: str,
    alpha: float = 1.0,
    prompt_loop_only: bool = False,
    teacher_model: Optional[ULfm3Model] = None,
) -> Dict[str, Any]:
    model.eval()
    t_model = model if teacher_model is None else teacher_model
    ret_kl_r1: List[float] = []
    ret_kl_r2: List[float] = []
    ret_kl_by_cat: Dict[str, List[float]] = {}
    h23_mse_prompt: List[float] = []
    h23_mse_resp: List[float] = []
    for rec in pools["ret_val"]:
        pe = rec["prompt_embeds"].to(device=device)
        if rec.get("response"):
            full_e, _, p_len = build_supervised_embeds(full_omni, tokenizer, pe, str(rec["response"]), eos_id)
        else:
            full_e, p_len = pe, int(pe.shape[1])
        z1, t1_h = t_model.forward_stock_teacher(inputs_embeds=full_e)
        if model.cfg.prompt_encoder_lora:
            outs_r1, _ = model.forward_for_training(
                full_e,
                depth=1,
                alpha=alpha,
                deep_supervision=False,
                use_tail_skip=False,
                use_checkpointing=False,
                prompt_encoder_lora_len=p_len,
            )
            r1_h = outs_r1[0]
            r2_h = r1_h
        else:
            r1_h = model.forward_hidden(
                inputs_embeds=full_e,
                runtime=UMoltRuntimeOptions(prefill_depth=1, cross_alpha=alpha, use_tail_skip=False),
            )
            if prompt_loop_only:
                outs_r2, _ = model.forward_for_training(
                    full_e,
                    depth=2,
                    alpha=alpha,
                    deep_supervision=False,
                    use_tail_skip=False,
                    use_checkpointing=False,
                    cached_z1=z1,
                    loop_prefix_len=p_len,
                )
                r2_h = outs_r2[-1]
            else:
                r2_h = model.forward_hidden(
                    inputs_embeds=full_e,
                    runtime=UMoltRuntimeOptions(prefill_depth=2, cross_alpha=alpha, use_tail_skip=False),
                )
        w0 = max(0, p_len - 1)
        idx, lp = extract_topk_teacher(model, t1_h[:, w0:, :])
        kl1_val = float(chunked_sparse_kl(model, r1_h[:, w0:, :], idx, lp).item())
        ret_kl_r1.append(kl1_val)
        ret_kl_r2.append(float(chunked_sparse_kl(model, r2_h[:, w0:, :], idx, lp).item()))
        src = str(rec.get("source", ""))
        cat = (
            "asr"
            if ("fleurs" in src or "ls_" in src or "asr" in src)
            else (
                "mcq"
                if ("mmlu" in src or "arc" in src or "sciq" in src)
                else (
                    "vision"
                    if ("scienceqa" in src or "aokvqa" in src or "chartqa" in src)
                    else ("audio_qa" if ("clotho" in src or "esc50" in src) else "text_long")
                )
            )
        )
        ret_kl_by_cat.setdefault(cat, []).append(kl1_val)
        if w0 > 0:
            h23_mse_prompt.append(float((r1_h[:, :w0, :].float() - t1_h[:, :w0, :].float()).pow(2).mean().item()))
        h23_mse_resp.append(float((r1_h[:, w0:, :].float() - t1_h[:, w0:, :].float()).pow(2).mean().item()))

    sp_kl_r1: List[float] = []
    sp_mse_r1: List[float] = []
    for traj in pools.get("speech_val") or []:
        if str(traj.get("lang", "")) == "ja":
            continue
        fe = traj["embeds"].to(device=device)
        p_len = int(traj["prompt_len"])
        codes = traj["codes"]
        _, t1_h = t_model.forward_stock_teacher(inputs_embeds=fe)
        if model.cfg.prompt_encoder_lora:
            outs_sp, _ = model.forward_for_training(
                fe,
                depth=1,
                alpha=alpha,
                deep_supervision=False,
                use_tail_skip=False,
                use_checkpointing=False,
                prompt_encoder_lora_len=p_len,
            )
            r1_h = outs_sp[0]
        else:
            r1_h = model.forward_hidden(
                inputs_embeds=fe,
                runtime=UMoltRuntimeOptions(prefill_depth=1, cross_alpha=alpha, use_tail_skip=False),
            )
        kl_d, mse_d = speech_depth_retention_loss(full_omni, r1_h, t1_h, p_len, codes)
        sp_kl_r1.append(float(kl_d.item()))
        sp_mse_r1.append(float(mse_d.item()))

    ce_stock: List[float] = []
    ce_r1: List[float] = []
    ce_r2: List[float] = []
    ce_r2_ablate: List[float] = []
    sched_ce_lists: Dict[str, List[float]] = {
        k: [] for k in ("stock", "fixed_1", "fixed_2", "mol_hybrid_1", "mol_hybrid_2")
    }
    is_unified_eval = model.cfg.mola_mode == "unified" and len(model.mola_branches) > 0
    for rec in pools["sup_val"]:
        pe = rec["prompt_embeds"].to(device=device)
        fe, tgt, p_len = build_supervised_embeds(full_omni, tokenizer, pe, str(rec["answer"]), eos_id)
        z1, stock_h = t_model.forward_stock_teacher(inputs_embeds=fe)
        if is_unified_eval:
            sched_h = model.score_continuation_schedules(
                fe,
                prompt_len=p_len,
                schedules=("fixed_1", "fixed_2", "mol_hybrid_1", "mol_hybrid_2", "ablate_mem"),
                alpha=alpha,
                mola_beta=1.0,
                use_tail_skip=True,
            )
            n_tgt = int(tgt.shape[1])
            s_stock = float(supervised_ce_from_embeds(model, stock_h, tgt, p_len).item())
            sched_ce_lists["stock"].append(s_stock)
            for s_name in ("fixed_1", "fixed_2", "mol_hybrid_1", "mol_hybrid_2"):
                h_slice = sched_h[s_name][:, :n_tgt, :]
                logits_s = model.project_logits(h_slice).to(torch.float32)
                ce_s = float(F.cross_entropy(logits_s.reshape(-1, logits_s.shape[-1]), tgt.reshape(-1)).item())
                sched_ce_lists[s_name].append(ce_s)
            h_ab_slice = sched_h["ablate_mem"][:, :n_tgt, :]
            logits_ab = model.project_logits(h_ab_slice).to(torch.float32)
            ce_ab = float(F.cross_entropy(logits_ab.reshape(-1, logits_ab.shape[-1]), tgt.reshape(-1)).item())
            ce_stock.append(s_stock)
            ce_r1.append(sched_ce_lists["fixed_1"][-1])
            ce_r2.append(sched_ce_lists["mol_hybrid_2"][-1])
            ce_r2_ablate.append(ce_ab)
            continue
        if model.cfg.prompt_encoder_lora:
            # Compare R=1 without Encoder LoRA (Stage-1a baseline) vs single-pass R=1 with Prompt Encoder LoRA
            h_r1 = model.forward_hidden(
                inputs_embeds=fe,
                runtime=UMoltRuntimeOptions(
                    prefill_depth=1, cross_alpha=alpha, use_tail_skip=False, use_encoder_lora=False
                ),
            )
            outs_p, _ = model.forward_for_training(
                fe,
                depth=1,
                alpha=alpha,
                deep_supervision=False,
                use_tail_skip=False,
                use_checkpointing=False,
                prompt_encoder_lora_len=p_len,
            )
            h_r2 = outs_p[0]
            h_ab = h_r1
        else:
            h_r1 = model.forward_hidden(
                inputs_embeds=fe,
                runtime=UMoltRuntimeOptions(prefill_depth=1, cross_alpha=alpha, use_tail_skip=False),
            )
            if prompt_loop_only:
                outs_r2, _ = model.forward_for_training(
                    fe,
                    depth=2,
                    alpha=alpha,
                    deep_supervision=False,
                    use_tail_skip=False,
                    use_checkpointing=False,
                    cached_z1=z1,
                    loop_prefix_len=p_len,
                )
                outs_ab, _ = model.forward_for_training(
                    fe,
                    depth=2,
                    alpha=alpha,
                    deep_supervision=False,
                    use_tail_skip=False,
                    use_checkpointing=False,
                    ablate_memory=True,
                    cached_z1=z1,
                    loop_prefix_len=p_len,
                )
                h_r2 = outs_r2[-1]
                h_ab = outs_ab[-1]
            else:
                h_r2 = model.forward_hidden(
                    inputs_embeds=fe,
                    runtime=UMoltRuntimeOptions(prefill_depth=2, cross_alpha=alpha, use_tail_skip=False),
                )
                h_ab = model.forward_hidden(
                    inputs_embeds=fe,
                    runtime=UMoltRuntimeOptions(
                        prefill_depth=2, cross_alpha=alpha, use_tail_skip=False, ablate_memory=True
                    ),
                )
        ce_stock.append(float(supervised_ce_from_embeds(model, stock_h, tgt, p_len).item()))
        ce_r1.append(float(supervised_ce_from_embeds(model, h_r1, tgt, p_len).item()))
        ce_r2.append(float(supervised_ce_from_embeds(model, h_r2, tgt, p_len).item()))
        ce_r2_ablate.append(float(supervised_ce_from_embeds(model, h_ab, tgt, p_len).item()))

    # Verify tail-window exactness after weight updates on a synthetic long sequence (> tail_receptive_field)
    tail_seq_len = model.tail_receptive_field + 48
    probe_ids = torch.randint(10, 1000, (1, tail_seq_len), device=device)
    probe_depth = 1 if model.cfg.max_trained_depth == 1 else 2
    full_probe = model.forward_hidden(
        input_ids=probe_ids,
        runtime=UMoltRuntimeOptions(prefill_depth=probe_depth, cross_alpha=alpha, use_tail_skip=False),
    )
    skip_probe = model.forward_hidden(
        input_ids=probe_ids,
        runtime=UMoltRuntimeOptions(prefill_depth=probe_depth, cross_alpha=alpha, use_tail_skip=True),
        target_start=tail_seq_len - 4,
    )
    tail_skip_err = float((full_probe[:, -4:, :] - skip_probe).abs().max().item())
    tail_skip_cos = float(
        F.cosine_similarity(
            full_probe[:, -4:, :].float().reshape(-1, full_probe.shape[-1]),
            skip_probe.float().reshape(-1, skip_probe.shape[-1]),
            dim=-1,
        )
        .min()
        .item()
    )

    gate_stats = {
        f"L{k}": float(m.mem_gate.detach().abs().mean().item()) for k, m in model.mola_branches.items()
    }

    def avg(xs: Sequence[float]) -> Optional[float]:
        return (sum(xs) / len(xs)) if xs else None

    return {
        "eval_alpha": alpha,
        "ret_kl_r1_mean": avg(ret_kl_r1),
        "ret_kl_r2_mean": avg(ret_kl_r2),
        "ret_kl_r1_by_cat": {k: round(sum(v) / len(v), 5) for k, v in sorted(ret_kl_by_cat.items())},
        "h23_mse_prompt_mean": avg(h23_mse_prompt),
        "h23_mse_resp_mean": avg(h23_mse_resp),
        "speech_depth_kl_r1_mean": avg(sp_kl_r1),
        "speech_hidden_mse_r1_mean": avg(sp_mse_r1),
        "val_ce_stock_mean": avg(ce_stock),
        "val_ce_r1_mean": avg(ce_r1),
        "val_ce_r2_mean": avg(ce_r2),
        "val_ce_r2_ablate_mean": avg(ce_r2_ablate),
        "val_ce_r2_minus_r1": (
            (avg(ce_r2) - avg(ce_r1)) if (ce_r2 and ce_r1) else None  # type: ignore[operator]
        ),
        "val_ce_r2_minus_ablate": (
            (avg(ce_r2) - avg(ce_r2_ablate)) if (ce_r2 and ce_r2_ablate) else None  # type: ignore[operator]
        ),
        "tail_skip_max_abs_err": tail_skip_err,
        "tail_skip_min_cos_sim": tail_skip_cos,
        "mola_gate_abs_mean": gate_stats,
        "val_ce_by_schedule": (
            {k: round(sum(v) / len(v), 5) for k, v in sched_ce_lists.items() if v} if is_unified_eval else None
        ),
        "val_ppl_by_schedule": (
            {k: round(math.exp(min(20.0, sum(v) / len(v))), 4) for k, v in sched_ce_lists.items() if v}
            if is_unified_eval
            else None
        ),
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1 Tier-1 Annealing Distillation Trainer for U-LFM3-Omni")
    ap.add_argument("--model", default="LiquidAI/LFM3-Omni-2B")
    ap.add_argument("--output", required=True)
    ap.add_argument("--stage", choices=["custom", "1a", "1b", "1c", "umolt"], default="custom")
    ap.add_argument("--mola-mode", choices=["legacy_gated", "unified"], default=None)
    ap.add_argument("--mola-depth-source", choices=["own", "x_layer"], default="own")
    ap.add_argument("--encoder-lora-targets", choices=["ffn", "all"], default="ffn")
    ap.add_argument(
        "--default-decode-schedule",
        choices=["auto", "fixed", "mol", "mol_hybrid_1", "mol_hybrid_2"],
        default="auto",
    )
    ap.add_argument("--beta-start", type=float, default=None, help="Initial unified-MoLA memory blend beta in [0, 1]")
    ap.add_argument("--beta-end", type=float, default=None, help="Final unified-MoLA memory blend beta in [0, 1]")
    ap.add_argument("--beta-warmup-frac", type=float, default=None, help="Fraction of steps to anneal beta")
    ap.add_argument("--loop1-sup-weight", type=float, default=0.5, help="Loop-1 CE weight relative to feedback loops (0.5 -> 1:2 Loop Forcing)")
    ap.add_argument("--lam-contract", type=float, default=0.05, help="Cut-plane contraction weight between z^3 and detached z^2 when depth >= 3")
    ap.add_argument(
        "--mol-hybrid-chunk",
        type=int,
        default=0,
        help="When >0 in unified mode, train supervised continuations with chunked MoL-Hybrid BPTT (e.g. 12 or 16)",
    )
    ap.add_argument("--init-adapter", default=None, help="Warm-start u-lfm3-v1 adapter directory (e.g. Stage-1a -> 1b)")
    ap.add_argument("--v2-pools", default=None, help="Path to cached train_omni_loop_v2 pools .pt")
    ap.add_argument(
        "--sup-pools",
        default=None,
        help="Optional override .pt for verified long-chain sup pools (replaces v2 sup_train/val/sup_by_mod)",
    )
    ap.add_argument(
        "--merge-sup-pools",
        action="store_true",
        help="Append --sup-pools trajectories onto base v2 sup pools instead of replacing them",
    )
    ap.add_argument(
        "--prompt-loop-only",
        action="store_true",
        help="Asymmetric Prompt-Loop training: run Pass >= 2 ONLY on prompt 0..P-1 (matches prefill=2, decode=1)",
    )
    ap.add_argument("--mola-dropout", type=float, default=0.0, help="Training-only attention dropout on MoLA branches")
    ap.add_argument(
        "--lam-sup-kl",
        type=float,
        default=0.0,
        help="Trust-region sparse KL weight against frozen U_R1 on supervised trajectories",
    )
    ap.add_argument("--build-v2-pools", action="store_true", help="Build/reload full 5-modality v2 pools in --v2-cache-dir")
    ap.add_argument("--v2-cache-dir", default="/content/work/v2_cache")
    ap.add_argument("--v2-gsm8k-filter", type=int, default=300)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lam-asr-kl", type=float, default=0.65, help="Dedicated real human ASR KL weight")
    ap.add_argument("--suite", default=None, help="Path to omni_suite directory (with train.json)")
    ap.add_argument("--pilot-local", action="store_true", help="Build zero-download local pilot pools")
    ap.add_argument("--pool-cache", default=None, help="Optional .pt file to cache/reload encoded pilot pools")
    ap.add_argument("--pilot-fleurs-dir", default=None, help="Optional local FLEURS train dir (en_us/cmn_hans_cn/ja_jp)")
    ap.add_argument("--pilot-fleurs-per-lang", type=int, default=6)
    ap.add_argument("--pilot-gsm8k-json", default=None, help="Optional local gsm8k_train_400.json for T1-filtered CoT")
    ap.add_argument("--pilot-gsm8k-count", type=int, default=0)
    ap.add_argument("--pilot-ret-per-lang", type=int, default=6)
    ap.add_argument("--pilot-speech-per-lang", type=int, default=3)
    ap.add_argument("--decoder-mode", choices=["hybrid", "strict_cross"], default="hybrid")
    ap.add_argument("--decoder-lora-rank", type=int, default=8)
    ap.add_argument("--mola-causal-inclusive", action="store_true", help="Allow MoLA pass r>=2 to attend to j <= t (incl. current token z^(r-1)_t)")
    ap.add_argument("--no-mola", action="store_true", help="Drop MoLA side branches (mola_layers=(), single-pass R=1)")
    ap.add_argument("--prompt-encoder-lora", action="store_true", help="Single-pass R=1 prefill-only Encoder FFN LoRA")
    ap.add_argument("--always-encoder-lora", action="store_true", help="Single-pass R=1 always-on Encoder FFN LoRA (prefill + decode)")
    ap.add_argument("--encoder-ffn-lora-rank", type=int, default=0, help="Encoder FFN LoRA rank (0 disables)")
    ap.add_argument("--encoder-lora-start-layer", type=int, default=0, help="Freeze Encoder FFN LoRA below this layer index (e.g. 8 trains L8..11 only)")
    ap.add_argument("--enc-lora-lr", type=float, default=1e-4)
    ap.add_argument("--lam-sup-eos-guard", type=float, default=2.0, help="One-sided premature-EOS guard weight on supervised CoT")
    ap.add_argument("--train-depth", type=int, default=None, help="Max encoder passes during training (1, 2, or 3)")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--alpha-start", type=float, default=None)
    ap.add_argument("--alpha-end", type=float, default=None)
    ap.add_argument("--alpha-warmup-frac", type=float, default=None)
    ap.add_argument("--freeze-mola", action="store_true")
    ap.add_argument("--freeze-decoder", action="store_true", help="Freeze both cross_overlays and decoder_loras")
    ap.add_argument("--unfreeze-decoder", action="store_true", help="Override Stage-1b default decoder freeze")
    ap.add_argument("--freeze-cross", action="store_true")
    ap.add_argument("--freeze-decoder-lora", action="store_true")
    ap.add_argument("--freeze-decoder-op-lora", action="store_true", help="Freeze Decoder Conv/Attn LoRAs (FFN-only ablation)")
    ap.add_argument("--freeze-decoder-ffn-lora", action="store_true", help="Freeze Decoder FFN LoRAs (Op-only ablation)")
    ap.add_argument("--lam-hidden", type=float, default=0.0, help="Layer-wise Decoder hidden alignment weight (L14/18/22+L23 over 0..T)")
    ap.add_argument("--lam-hidden-end", type=float, default=None, help="Optional final lam_hidden after cosine decay (default: constant lam_hidden)")
    ap.add_argument("--lam-asr-hidden", type=float, default=None, help="Override hidden alignment weight on dedicated ASR slot")
    ap.add_argument("--hidden-prompt-weight", type=float, default=1.0)
    ap.add_argument("--hidden-resp-weight", type=float, default=2.0)
    ap.add_argument("--asr-every-micro", action="store_true", help="Run real human ASR retention slot on every micro-step")
    ap.add_argument("--stratified-ret", action="store_true", help="Cycle ret_by_cat (long/mcq/vision/audio_qa) 1:1:1:1 across micro-steps")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--mola-gate-lr", type=float, default=2e-3)
    ap.add_argument("--mola-proj-lr", type=float, default=3e-4)
    ap.add_argument("--cross-lr", type=float, default=2e-4)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--backbone-lr", type=float, default=2e-5, help="LR for unfrozen language_model.layers[0..23]")
    ap.add_argument("--fold-loras", action="store_true", help="Fold loaded Encoder/Decoder LoRAs into base nn.Linear weights")
    ap.add_argument(
        "--unfreeze-backbone",
        action="store_true",
        help="Unfreeze language_model.layers[0..23] + embedding_norm (keeps embed_tokens, lm_head, multimodal towers & dead L14/18/22 k/v frozen)",
    )
    ap.add_argument("--attn-backend", choices=["auto", "dense", "online_lse"], default="auto")
    ap.add_argument("--chunk-ce-tokens", type=int, default=1024, help="Token chunk size for memory-frugal lm_head CE")
    ap.add_argument("--lam-ret-r1", type=float, default=None, help="Retention KL weight for R=1 (alpha consolidation)")
    ap.add_argument("--lam-ret-r2", type=float, default=None, help="Retention KL weight for R>=2")
    ap.add_argument("--lam-eos-guard", type=float, default=1.5)
    ap.add_argument("--lam-speech-kl", type=float, default=0.0, help="Disabled by default (set >0 only for EN/ZH teacher-forced DepthDecoder guard)")
    ap.add_argument("--lam-speech-mse", type=float, default=0.0)
    ap.add_argument("--lam-sup-ce", type=float, default=None)
    ap.add_argument("--pilot-reason-train", type=int, default=24)
    ap.add_argument("--pilot-reason-val", type=int, default=8)
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    resolve_stage_settings(args)

    if not (args.v2_pools or args.build_v2_pools or args.suite or args.pilot_local or args.pool_cache):
        ap.error("Specify one of --v2-pools, --build-v2-pools, --suite, --pilot-local, or --pool-cache")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    t0 = time.time()
    full_omni, processor = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
    tokenizer = processor.tokenizer
    eos_id, stop_ids = _eos_ids_from_omni(full_omni, tokenizer)
    suppress_ids = _suppress_ids_from_omni(full_omni)

    tc = full_omni.model.language_model.config
    full_mola_layers = tuple(l for l in range(0, len(tc.layer_types) // 2) if list(tc.layer_types)[l] == "full_attention")
    had_missing_mola = False
    had_expanded_enc_lora = False
    if args.init_adapter:
        init_raw = json.loads((Path(args.init_adapter) / "umolt_config.json").read_text())
        cfg = UMoltConfig.from_dict(init_raw)
        if args.no_mola:
            cfg.mola_layers = ()
            cfg.default_prefill_depth = 1
            cfg.max_trained_depth = 1
        else:
            if len(cfg.mola_layers) == 0:
                cfg.mola_layers = full_mola_layers
                had_missing_mola = True
            cfg.default_prefill_depth = 2 if args.stage == "umolt" else max(cfg.default_prefill_depth, args.train_depth)
            cfg.max_trained_depth = max(cfg.max_trained_depth, args.train_depth)
        if args.mola_mode is not None:
            cfg.mola_mode = args.mola_mode
        cfg.mola_depth_source = args.mola_depth_source
        cfg.mola_beta = float(args.beta_end)
        if args.default_decode_schedule != "auto":
            cfg.default_decode_schedule = args.default_decode_schedule
        if args.mola_causal_inclusive:
            cfg.mola_causal_inclusive = True
        if args.encoder_ffn_lora_rank > 0 and cfg.encoder_ffn_lora_rank == 0:
            cfg.encoder_ffn_lora_rank = args.encoder_ffn_lora_rank
            cfg.encoder_ffn_lora_alpha = float(args.encoder_ffn_lora_rank * 2)
            had_expanded_enc_lora = True
        if args.encoder_lora_targets != cfg.encoder_lora_targets and (cfg.encoder_ffn_lora_rank > 0):
            cfg.encoder_lora_targets = args.encoder_lora_targets
            had_expanded_enc_lora = True
        if args.prompt_encoder_lora:
            cfg.prompt_encoder_lora = True
        if args.always_encoder_lora:
            cfg.always_encoder_lora = True
            cfg.prompt_encoder_lora = False
    else:
        cfg_overrides: Dict[str, Any] = {}
        if args.no_mola:
            cfg_overrides["mola_layers"] = ()
        cfg = UMoltConfig.from_text_config(
            tc,
            decoder_mode=args.decoder_mode,
            mola_mode=(args.mola_mode or "legacy_gated"),
            mola_depth_source=args.mola_depth_source,
            mola_beta=float(args.beta_end),
            default_decode_schedule=args.default_decode_schedule,
            default_prefill_depth=(1 if args.no_mola else (2 if args.stage == "umolt" else max(2, args.train_depth))),
            default_text_decode_depth=1,
            default_audio_decode_depth=1,
            max_trained_depth=(1 if args.no_mola else max(2, args.train_depth)),
            cross_alpha=args.alpha_start,
            decoder_lora_rank=args.decoder_lora_rank,
            decoder_lora_alpha=float(args.decoder_lora_rank * 2) if args.decoder_lora_rank > 0 else 0.0,
            mola_causal_inclusive=args.mola_causal_inclusive,
            encoder_ffn_lora_rank=args.encoder_ffn_lora_rank,
            encoder_ffn_lora_alpha=float(args.encoder_ffn_lora_rank * 2) if args.encoder_ffn_lora_rank > 0 else 0.0,
            encoder_lora_targets=args.encoder_lora_targets,
            prompt_encoder_lora=(args.prompt_encoder_lora and not args.always_encoder_lora),
            always_encoder_lora=args.always_encoder_lora,
            **cfg_overrides,
        )
    stock_teacher_model: Optional[ULfm3Model] = None
    if args.fold_loras or args.unfreeze_backbone:
        # Preserve an untouched frozen copy of the stock language_model before folding/unfreezing
        # so retention KL / hidden alignment never drifts with the student backbone.
        frozen_lm = copy.deepcopy(full_omni.model.language_model).eval()
        for p in frozen_lm.parameters():
            p.requires_grad_(False)
        stock_cfg = UMoltConfig.from_text_config(
            tc, mola_layers=(), cross_alpha=0.0, decoder_lora_rank=0, encoder_ffn_lora_rank=0
        )
        stock_teacher_model = ULfm3Model(frozen_lm, stock_cfg, lm_head=full_omni.lm_head).eval()

    model = ULfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head)
    model.set_attention_backend(args.attn_backend)
    if stock_teacher_model is not None:
        stock_teacher_model.set_attention_backend(args.attn_backend)
    if args.init_adapter:
        model.load_adapter_weights(
            args.init_adapter,
            allow_missing_encoder_lora=(had_expanded_enc_lora or args.encoder_ffn_lora_rank > 0),
            allow_missing_mola=had_missing_mola,
        )
        print(
            f"[u-lfm3] Warm-started weights from {args.init_adapter} "
            f"(mola_mode={cfg.mola_mode}, depth_src={cfg.mola_depth_source}, mola_layers={cfg.mola_layers}, "
            f"always_enc_lora={cfg.always_encoder_lora}, enc_targets={cfg.encoder_lora_targets}, "
            f"enc_lora_rank={cfg.encoder_ffn_lora_rank})",
            flush=True,
        )

    if args.fold_loras or args.unfreeze_backbone:
        if model.encoder_ffn_loras or model.decoder_loras:
            fold_info = model.fold_loras_into_backbone()
            print(f"[u-lfm3] Folded LoRAs into language_model.layers[0..23]: {fold_info}", flush=True)
    if args.unfreeze_backbone:
        unfreeze_info = model.unfreeze_language_backbone(full_omni=full_omni, freeze_dead_cross_kv=True)
        print(f"[u-lfm3] Unfroze language backbone (multimodal & embed/lm_head frozen): {unfreeze_info}", flush=True)

    freeze_cross = args.freeze_decoder or args.freeze_cross
    freeze_lora = args.freeze_decoder or args.freeze_decoder_lora
    decoder_trainable = (not (freeze_cross and freeze_lora)) or model.is_backbone_unfrozen
    freeze_enc_lora = (
        False if ((cfg.prompt_encoder_lora or cfg.always_encoder_lora) and cfg.encoder_ffn_lora_rank > 0) else args.freeze_mola
    )
    active_counts = apply_freeze_flags(
        model,
        freeze_mola=args.freeze_mola,
        freeze_encoder_lora=freeze_enc_lora,
        encoder_lora_start_layer=args.encoder_lora_start_layer,
        freeze_cross=freeze_cross,
        freeze_decoder_lora=freeze_lora,
        freeze_decoder_op_lora=args.freeze_decoder_op_lora,
        freeze_decoder_ffn_lora=args.freeze_decoder_ffn_lora,
    )
    r1_trainable = (
        decoder_trainable
        or model.is_backbone_unfrozen
        or ((cfg.prompt_encoder_lora or cfg.always_encoder_lora) and active_counts["active_encoder_lora"] > 0)
    )
    teacher_model = stock_teacher_model if stock_teacher_model is not None else model
    ps = model.parameter_summary()
    print(
        f"[u-lfm3] Stage={args.stage} Loaded LFM3-Omni-2B ({args.dtype} on {args.device}) in {time.time() - t0:.1f}s | "
        f"mode={cfg.decoder_mode} tail_rf={model.tail_receptive_field} depth={args.train_depth} "
        f"alpha={args.alpha_start}->{args.alpha_end} | active={active_counts}",
        flush=True,
    )

    pool_cache_path = Path(args.pool_cache) if args.pool_cache else None
    if args.build_v2_pools:
        pools = build_or_load_v2_pools(
            full_omni,
            processor,
            model,
            stop_ids,
            suppress_ids,
            cache_dir=Path(args.v2_cache_dir),
            dtype_tag=args.dtype,
            gsm8k_filter=args.v2_gsm8k_filter,
            seed=args.seed,
        )
    elif pool_cache_path is not None and pool_cache_path.is_file():
        print(f"[u-lfm3] Loading cached pools from {pool_cache_path}", flush=True)
        pools = torch.load(pool_cache_path, map_location="cpu", weights_only=False)
    elif args.pilot_local:
        pools = build_pilot_local_pools(
            full_omni,
            processor,
            model,
            stop_ids,
            suppress_ids,
            n_reason_train=args.pilot_reason_train,
            n_reason_val=args.pilot_reason_val,
            n_ret_per_lang=args.pilot_ret_per_lang,
            n_speech_per_lang=args.pilot_speech_per_lang,
            n_fleurs_per_lang=args.pilot_fleurs_per_lang,
            n_gsm8k=args.pilot_gsm8k_count,
            fleurs_dir=args.pilot_fleurs_dir,
            gsm8k_json=args.pilot_gsm8k_json,
            seed=args.seed,
        )
        if pool_cache_path is not None:
            pool_cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(pools, pool_cache_path)
            print(f"[u-lfm3] Saved pilot pools cache to {pool_cache_path}", flush=True)
    else:
        pools = _load_external_pools(
            full_omni, processor, v2_pools_path=args.v2_pools, suite_dir=args.suite, seed=args.seed
        )

    if args.sup_pools:
        sup_override = torch.load(args.sup_pools, map_location="cpu", weights_only=False)
        if args.merge_sup_pools:
            if "sup_train" in sup_override:
                pools["sup_train"] = list(pools.get("sup_train") or []) + list(sup_override["sup_train"])
            if "sup_val" in sup_override:
                pools["sup_val"] = list(pools.get("sup_val") or []) + list(sup_override["sup_val"])
            if "sup_by_mod" in sup_override and isinstance(sup_override["sup_by_mod"], dict):
                merged_mods = {k: list(v) for k, v in (pools.get("sup_by_mod") or {}).items()}
                for mk, mv in sup_override["sup_by_mod"].items():
                    merged_mods.setdefault(mk, []).extend(mv)
                pools["sup_by_mod"] = merged_mods
        else:
            for k in ("sup_train", "sup_val", "sup_by_mod"):
                if k in sup_override:
                    pools[k] = sup_override[k]
        if sup_override.get("ret_text_extra"):
            pools.setdefault("ret_text_train", []).extend(sup_override["ret_text_extra"])
            pools["ret_train"].extend(sup_override["ret_text_extra"])
            if "ret_by_cat" in pools:
                for rec in sup_override["ret_text_extra"]:
                    src = str(rec.get("source", ""))
                    bkt = "mcq" if ("arc" in src or "mmlu" in src or "sciq" in src) else "long"
                    pools["ret_by_cat"].setdefault(bkt, []).append(rec)
        if sup_override.get("ret_mm_extra"):
            pools.setdefault("ret_mm_train", []).extend(sup_override["ret_mm_extra"])
            pools["ret_train"].extend(sup_override["ret_mm_extra"])
            if "ret_by_cat" in pools:
                pools["ret_by_cat"].setdefault("vision", []).extend(sup_override["ret_mm_extra"])
        print(
            f"[u-lfm3] Loaded verified long-chain sup override from {args.sup_pools}: "
            f"sup_train={len(pools['sup_train'])} sup_val={len(pools['sup_val'])} "
            f"mods={ {k: len(v) for k, v in (pools.get('sup_by_mod') or {}).items()} }",
            flush=True,
        )

    if args.mola_dropout > 0.0:
        model.set_mola_dropout(args.mola_dropout)

    print(
        f"[u-lfm3] Pools: sup_train={len(pools['sup_train'])} sup_val={len(pools['sup_val'])} "
        f"ret_train={len(pools['ret_train'])} ret_asr={len(pools.get('ret_asr_train', []))} "
        f"ret_val={len(pools['ret_val'])} speech_train={len(pools['speech_train'])} speech_val={len(pools['speech_val'])}",
        flush=True,
    )

    opt = build_optimizer(
        model,
        mola_gate_lr=args.mola_gate_lr,
        mola_proj_lr=args.mola_proj_lr,
        cross_lr=args.cross_lr,
        lora_lr=args.lora_lr,
        enc_lora_lr=args.enc_lora_lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
    )
    use_ckpt = not args.no_checkpointing
    history: List[Dict[str, Any]] = []

    baseline_diag = evaluate_phase1_gates(
        full_omni,
        tokenizer,
        model,
        pools,
        eos_id=eos_id,
        device=args.device,
        alpha=1.0,
        prompt_loop_only=args.prompt_loop_only,
        teacher_model=teacher_model,
    )
    print(f"[u-lfm3] Pre-train (alpha=1.0 cold) diag: {json.dumps(baseline_diag)}", flush=True)

    # Stratified cursors for balanced multimodal + >802-tok long-context sampling
    sup_by_mod: Dict[str, List[Dict[str, Any]]] = pools.get("sup_by_mod") or {}
    sup_mod_choices: List[str] = []
    if sup_by_mod.get("long_ctx_gt802"):
        sup_mod_choices.extend(["long_ctx_gt802"] * 8)
    if sup_by_mod.get("text_cot"):
        sup_mod_choices.extend(["text_cot"] * (8 if sup_by_mod.get("long_ctx_gt802") else 10))
    if sup_by_mod.get("vision_sup"):
        sup_mod_choices.extend(["vision_sup"] * 6)
    if sup_by_mod.get("audio_sup"):
        sup_mod_choices.extend(["audio_sup"] * 6)
    if isinstance(pools.get("ret_by_cat"), dict):
        if sup_by_mod.get("long_ctx_gt802"):
            pools["ret_by_cat"].setdefault(
                "long_gt802",
                [
                    {
                        "source": r.get("source", "long_ctx_gt802"),
                        "prompt_embeds": r["prompt_embeds"],
                        "response": ("" if str(r.get("subtask", "")) == "L2_long_ledger" else r["answer"]),
                        "enforce_eos_guard": (str(r.get("subtask", "")) != "L2_long_ledger"),
                    }
                    for r in sup_by_mod["long_ctx_gt802"]
                ],
            )
        vid_sup_items = [
            {
                "source": r.get("source", "video_av"),
                "prompt_embeds": r["prompt_embeds"],
                "response": r["answer"],
                "enforce_eos_guard": True,
            }
            for r in (sup_by_mod.get("audio_sup") or [])
            if str(r.get("source", "")).startswith("video_av")
        ]
        if vid_sup_items:
            pools["ret_by_cat"].setdefault("audio_qa", []).extend(vid_sup_items)
    ret_text_pool: List[Dict[str, Any]] = pools.get("ret_text_train") or []
    ret_mm_pool: List[Dict[str, Any]] = pools.get("ret_mm_train") or []
    ret_asr_pool: List[Dict[str, Any]] = pools.get("ret_asr_train") or []
    ret_cat_order = [
        k for k in ("long_gt802", "long", "mcq", "vision", "audio_qa") if (pools.get("ret_by_cat") or {}).get(k)
    ]
    ret_pick_seq = 0

    def _pick_ret(micro_idx: int) -> Optional[Dict[str, Any]]:
        nonlocal ret_pick_seq
        if args.stratified_ret and ret_cat_order:
            cat_name = ret_cat_order[ret_pick_seq % len(ret_cat_order)]
            ret_pick_seq += 1
            return rng.choice(pools["ret_by_cat"][cat_name])
        if ret_text_pool and ret_mm_pool:
            return rng.choice(ret_text_pool if (micro_idx % 2 == 0) else ret_mm_pool)
        if pools["ret_train"]:
            return rng.choice(pools["ret_train"])
        return None

    def _pick_sup() -> Optional[Dict[str, Any]]:
        if sup_mod_choices:
            return rng.choice(sup_by_mod[rng.choice(sup_mod_choices)])
        if pools["sup_train"]:
            return rng.choice(pools["sup_train"])
        return None

    lr_warmup = min(20, max(1, args.steps // 10))
    hidden_anchor_layers = tuple(sorted(set(cfg.cross_global_layers))) if args.lam_hidden > 0.0 else None
    lam_asr_hidden = args.lam_hidden if args.lam_asr_hidden is None else float(args.lam_asr_hidden)
    train_t0 = time.time()
    for step in range(1, args.steps + 1):
        alpha = compute_alpha(
            step,
            args.steps,
            alpha_start=args.alpha_start,
            alpha_end=args.alpha_end,
            warmup_frac=args.alpha_warmup_frac,
        )
        cur_beta = compute_alpha(
            step,
            args.steps,
            alpha_start=args.beta_start,
            alpha_end=args.beta_end,
            warmup_frac=args.beta_warmup_frac,
        )
        # 5-10% linear warmup + cosine decay
        if step <= lr_warmup and args.steps > 10:
            lr_mult = float(step) / float(lr_warmup)
        else:
            prog = float(step - lr_warmup) / float(max(1, args.steps - lr_warmup))
            floor = float(args.min_lr_ratio)
            lr_mult = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        base_lrs = {
            "mola_gate": args.mola_gate_lr,
            "mola_proj": args.mola_proj_lr,
            "encoder_lora": args.enc_lora_lr,
            "cross": args.cross_lr,
            "decoder_lora": args.lora_lr,
            "backbone": args.backbone_lr,
            "backbone_no_decay": args.backbone_lr,
        }
        for pg in opt.param_groups:
            pg["lr"] = base_lrs[pg["name"]] * lr_mult

        if args.lam_hidden_end is not None and args.lam_hidden > 0.0:
            prog_h = float(step - 1) / float(max(1, args.steps - 1))
            cos_h = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog_h))))
            cur_lam_hidden = float(args.lam_hidden_end) + (float(args.lam_hidden) - float(args.lam_hidden_end)) * cos_h
        else:
            cur_lam_hidden = float(args.lam_hidden)

        model.train()
        opt.zero_grad(set_to_none=True)

        m_ret_r1: List[float] = []
        m_ret_r2: List[float] = []
        m_asr_kl: List[float] = []
        m_sp_kl: List[float] = []
        m_sup_ce: List[float] = []
        m_hid: List[float] = []

        for micro in range(args.grad_accum):
            total_loss = torch.zeros((), device=args.device, dtype=torch.float32)

            # 1. On-Policy full-trajectory text/vision/audio retention
            want_r1_ret = r1_trainable and (args.lam_ret_r1 > 0.0 or args.lam_hidden > 0.0)
            want_r2_ret = (args.train_depth >= 2) and (not args.freeze_mola) and args.lam_ret_r2 > 0.0
            rec_ret = _pick_ret(micro) if (want_r1_ret or want_r2_ret) else None
            if rec_ret is not None:
                pe = rec_ret["prompt_embeds"].to(device=args.device)
                if rec_ret.get("response"):
                    fe, _, p_len = build_supervised_embeds(full_omni, tokenizer, pe, str(rec_ret["response"]), eos_id)
                else:
                    fe, p_len = pe, int(pe.shape[1])
                if fe.shape[1] <= args.max_seq_len:
                    t_caps: Optional[Dict[int, torch.Tensor]] = {} if hidden_anchor_layers else None
                    s_caps: Optional[List[Dict[int, torch.Tensor]]] = [] if hidden_anchor_layers else None
                    z1, t1_h = teacher_model.forward_stock_teacher(
                        inputs_embeds=fe, capture_layers=hidden_anchor_layers, captured_out=t_caps
                    )
                    ret_depth = args.train_depth if want_r2_ret else 1
                    outs, _ = model.forward_for_training(
                        fe,
                        depth=ret_depth,
                        alpha=alpha,
                        mola_beta=cur_beta,
                        deep_supervision=want_r1_ret and want_r2_ret,
                        target_start=0,
                        use_tail_skip=False,
                        use_checkpointing=use_ckpt,
                        cached_z1=z1,
                        loop_prefix_len=(p_len if args.prompt_loop_only else None),
                        prompt_encoder_lora_len=(p_len if cfg.prompt_encoder_lora else None),
                        capture_layers=hidden_anchor_layers,
                        captured_list=s_caps,
                    )
                    if want_r1_ret:
                        if args.lam_ret_r1 > 0.0:
                            kl1, _ = full_trajectory_retention_loss(
                                model,
                                outs[0],
                                t1_h,
                                p_len,
                                eos_id,
                                enforce_eos_guard=bool(rec_ret.get("enforce_eos_guard", True)),
                                lam_eos_guard=args.lam_eos_guard,
                            )
                            total_loss = total_loss + args.lam_ret_r1 * kl1
                            m_ret_r1.append(float(kl1.detach().item()))
                        if cur_lam_hidden > 0.0 and t_caps is not None and s_caps:
                            hl = decoder_hidden_alignment_loss(
                                outs[0],
                                t1_h,
                                s_caps[0],
                                t_caps,
                                p_len,
                                prompt_weight=args.hidden_prompt_weight,
                                resp_weight=args.hidden_resp_weight,
                            )
                            total_loss = total_loss + cur_lam_hidden * hl
                            m_hid.append(float(hl.detach().item()))
                    if want_r2_ret:
                        fb_outs = outs[1:] if (want_r1_ret and len(outs) >= 2) else [outs[-1]]
                        kl_fb_terms = []
                        for fb_idx, fb_h in enumerate(fb_outs):
                            kl_f, _ = full_trajectory_retention_loss(
                                model,
                                fb_h,
                                t1_h,
                                p_len,
                                eos_id,
                                enforce_eos_guard=bool(rec_ret.get("enforce_eos_guard", True)),
                                lam_eos_guard=args.lam_eos_guard,
                            )
                            kl_fb_terms.append(kl_f)
                            if (
                                cfg.mola_mode == "unified"
                                and cur_lam_hidden > 0.0
                                and t_caps is not None
                                and s_caps is not None
                                and (1 + fb_idx) < len(s_caps)
                            ):
                                hl_fb = decoder_hidden_alignment_loss(
                                    fb_h,
                                    t1_h,
                                    s_caps[1 + fb_idx],
                                    t_caps,
                                    p_len,
                                    prompt_weight=args.hidden_prompt_weight,
                                    resp_weight=args.hidden_resp_weight,
                                )
                                total_loss = total_loss + (0.5 * cur_lam_hidden / len(fb_outs)) * hl_fb
                        kl2 = sum(kl_fb_terms) / float(len(kl_fb_terms))
                        total_loss = total_loss + args.lam_ret_r2 * kl2
                        m_ret_r2.append(float(kl2.detach().item()))

            # 2. Dedicated real human ASR retention slot (LibriSpeech + FLEURS EN/ZH/JA)
            asr_slot_active = args.asr_every_micro or (micro % 2 == 1)
            if ret_asr_pool and (want_r1_ret or want_r2_ret) and asr_slot_active and (args.lam_asr_kl > 0.0 or lam_asr_hidden > 0.0):
                rec_asr = rng.choice(ret_asr_pool)
                pe = rec_asr["prompt_embeds"].to(device=args.device)
                fe, _, p_len = build_supervised_embeds(full_omni, tokenizer, pe, str(rec_asr["response"]), eos_id)
                if fe.shape[1] <= args.max_seq_len:
                    t_caps_a: Optional[Dict[int, torch.Tensor]] = {} if (hidden_anchor_layers and lam_asr_hidden > 0.0) else None
                    s_caps_a: Optional[List[Dict[int, torch.Tensor]]] = [] if (hidden_anchor_layers and lam_asr_hidden > 0.0) else None
                    z1, t1_h = teacher_model.forward_stock_teacher(
                        inputs_embeds=fe, capture_layers=(hidden_anchor_layers if t_caps_a is not None else None), captured_out=t_caps_a
                    )
                    asr_depth = args.train_depth if want_r2_ret else 1
                    outs_asr, _ = model.forward_for_training(
                        fe,
                        depth=asr_depth,
                        alpha=alpha,
                        mola_beta=cur_beta,
                        deep_supervision=want_r1_ret and want_r2_ret,
                        target_start=0,
                        use_tail_skip=False,
                        use_checkpointing=use_ckpt,
                        cached_z1=z1,
                        loop_prefix_len=(p_len if args.prompt_loop_only else None),
                        prompt_encoder_lora_len=(p_len if cfg.prompt_encoder_lora else None),
                        capture_layers=(hidden_anchor_layers if s_caps_a is not None else None),
                        captured_list=s_caps_a,
                    )
                    if want_r1_ret:
                        if args.lam_asr_kl > 0.0:
                            kl_a1, _ = full_trajectory_retention_loss(
                                model, outs_asr[0], t1_h, p_len, eos_id, enforce_eos_guard=False
                            )
                            total_loss = total_loss + args.lam_asr_kl * kl_a1
                            m_asr_kl.append(float(kl_a1.detach().item()))
                        if lam_asr_hidden > 0.0 and t_caps_a is not None and s_caps_a:
                            hl_a = decoder_hidden_alignment_loss(
                                outs_asr[0],
                                t1_h,
                                s_caps_a[0],
                                t_caps_a,
                                p_len,
                                prompt_weight=args.hidden_prompt_weight,
                                resp_weight=args.hidden_resp_weight,
                            )
                            total_loss = total_loss + lam_asr_hidden * hl_a
                            m_hid.append(float(hl_a.detach().item()))
                    if want_r2_ret:
                        fb_asr = outs_asr[1:] if (want_r1_ret and len(outs_asr) >= 2) else [outs_asr[-1]]
                        kl_a_fb = sum(
                            full_trajectory_retention_loss(model, fb_h, t1_h, p_len, eos_id, enforce_eos_guard=False)[0]
                            for fb_h in fb_asr
                        ) / float(len(fb_asr))
                        total_loss = total_loss + args.lam_asr_kl * kl_a_fb
                        m_asr_kl.append(float(kl_a_fb.detach().item()))

            # 3. Optional EN/ZH Speech DepthDecoder 12-codebook KL (disabled by default; JA excluded)
            en_zh_speech = [t for t in (pools.get("speech_train") or []) if str(t.get("lang", "")) != "ja"]
            if (
                (args.lam_speech_kl > 0.0 or args.lam_speech_mse > 0.0)
                and (r1_trainable or want_r2_ret)
                and en_zh_speech
                and (micro % 2 == 0)
            ):
                traj = rng.choice(en_zh_speech)
                fe = traj["embeds"].to(device=args.device)
                p_len = int(traj["prompt_len"])
                codes = traj["codes"]
                z1, t1_h = teacher_model.forward_stock_teacher(inputs_embeds=fe)
                sp_depth = min(2, args.train_depth) if (cfg.mola_mode == "unified" and want_r2_ret) else 1
                outs_sp, _ = model.forward_for_training(
                    fe,
                    depth=sp_depth,
                    alpha=alpha,
                    mola_beta=cur_beta,
                    deep_supervision=(sp_depth >= 2),
                    target_start=0,
                    use_tail_skip=False,
                    use_checkpointing=use_ckpt,
                    cached_z1=z1,
                    prompt_encoder_lora_len=(p_len if cfg.prompt_encoder_lora else None),
                )
                kl_sp_list = []
                mse_sp_list = []
                for sp_h in outs_sp:
                    k_s, m_s = speech_depth_retention_loss(full_omni, sp_h, t1_h, p_len, codes)
                    kl_sp_list.append(k_s)
                    mse_sp_list.append(m_s)
                kl_sp = sum(kl_sp_list) / float(len(kl_sp_list))
                mse_sp = sum(mse_sp_list) / float(len(mse_sp_list))
                total_loss = total_loss + args.lam_speech_kl * kl_sp + args.lam_speech_mse * mse_sp
                m_sp_kl.append(float(kl_sp.detach().item()))

            # 4. Stratified supervised step-by-step reasoning CE + Loop Forcing (`arXiv:2611.34923` Eq. 8)
            if args.lam_sup_ce > 0.0:
                rec_sup = _pick_sup()
                if rec_sup is not None:
                    pe = rec_sup["prompt_embeds"].to(device=args.device)
                    fe, tgt, p_len = build_supervised_embeds(full_omni, tokenizer, pe, str(rec_sup["answer"]), eos_id)
                    if fe.shape[1] <= args.max_seq_len:
                        z1, t1_h = teacher_model.forward_stock_teacher(inputs_embeds=fe)
                        use_loop_forcing = (
                            cfg.mola_mode == "unified"
                            and args.train_depth >= 2
                            and r1_trainable
                            and float(args.loop1_sup_weight) > 0.0
                        )
                        want_contract = (
                            cfg.mola_mode == "unified"
                            and args.train_depth >= 3
                            and float(args.lam_contract) > 0.0
                            and int(args.mol_hybrid_chunk) <= 0
                        )
                        use_hyb_rollout = (
                            cfg.mola_mode == "unified"
                            and int(args.mol_hybrid_chunk) > 0
                            and args.train_depth >= 2
                            and p_len < fe.shape[1]
                        )
                        if use_hyb_rollout:
                            pref_k = 1 if cfg.default_decode_schedule == "mol_hybrid_1" else 2
                            # Exploit exact 802-tok Decoder tail skip on >900-tok prompts during training!
                            sup_t_start = max(0, p_len - 1) if (alpha >= 1.0 and p_len > model.tail_receptive_field + 32) else 0
                            outs_sup, out_offset = model.forward_mol_hybrid_for_training(
                                fe,
                                prompt_len=p_len,
                                alpha=alpha,
                                mola_beta=cur_beta,
                                chunk_size=int(args.mol_hybrid_chunk),
                                prefill_loops=pref_k,
                                deep_supervision=use_loop_forcing,
                                target_start=sup_t_start,
                                use_tail_skip=(sup_t_start > 0),
                                use_checkpointing=use_ckpt,
                            )
                            sup_cuts = []
                            eff_p_len = p_len - out_offset
                            eff_t1_h = t1_h[:, out_offset:, :] if out_offset > 0 else t1_h
                        else:
                            sup_res = model.forward_for_training(
                                fe,
                                depth=args.train_depth,
                                alpha=alpha,
                                mola_beta=cur_beta,
                                deep_supervision=use_loop_forcing,
                                target_start=0,
                                use_tail_skip=False,
                                use_checkpointing=use_ckpt,
                                cached_z1=z1,
                                loop_prefix_len=(p_len if args.prompt_loop_only else None),
                                prompt_encoder_lora_len=(p_len if cfg.prompt_encoder_lora else None),
                                return_cut_planes=want_contract,
                            )
                            if want_contract:
                                outs_sup, _, sup_cuts = sup_res
                            else:
                                outs_sup, _ = sup_res
                                sup_cuts = []
                            eff_p_len = p_len
                            eff_t1_h = t1_h
                        r1_anchor = None
                        if args.lam_sup_kl > 0.0 and args.train_depth >= 2 and cfg.mola_mode != "unified":
                            with torch.no_grad():
                                r1_anchor, _ = model._run_decoder_stateless(
                                    z1,
                                    alpha=alpha,
                                    target_start=0,
                                    use_tail_skip=False,
                                    use_decoder_lora=True,
                                    use_checkpointing=False,
                                )
                        eff_lam_sup_kl = (
                            0.0 if str(rec_sup.get("subtask", "")) == "L2_long_ledger" else float(args.lam_sup_kl)
                        )
                        if use_loop_forcing and len(outs_sup) >= 2:
                            weights_lf = [float(args.loop1_sup_weight)] + [1.0] * (len(outs_sup) - 1)
                            w_sum = sum(weights_lf)
                            ce_terms = []
                            for w_i, h_i in zip(weights_lf, outs_sup):
                                ce_i, _ = supervised_ce_with_eos_guard(
                                    model,
                                    h_i,
                                    eff_t1_h,
                                    tgt,
                                    eff_p_len,
                                    eos_id,
                                    lam_eos_guard=args.lam_sup_eos_guard,
                                    lam_sup_kl=eff_lam_sup_kl,
                                    kl_anchor_normed=r1_anchor,
                                    chunk_ce_tokens=args.chunk_ce_tokens,
                                )
                                ce_terms.append((w_i / w_sum) * ce_i)
                            ce_deep = sum(ce_terms)
                        else:
                            ce_deep, _ = supervised_ce_with_eos_guard(
                                model,
                                outs_sup[-1],
                                eff_t1_h,
                                tgt,
                                eff_p_len,
                                eos_id,
                                lam_eos_guard=args.lam_sup_eos_guard,
                                lam_sup_kl=eff_lam_sup_kl,
                                kl_anchor_normed=r1_anchor,
                                chunk_ce_tokens=args.chunk_ce_tokens,
                            )
                        total_loss = total_loss + args.lam_sup_ce * ce_deep
                        if want_contract and len(sup_cuts) >= 3:
                            z2_ref = sup_cuts[1].detach().float()
                            z3_cur = sup_cuts[2].float()
                            z2_energy = z2_ref.pow(2).mean(dim=-1).clamp_min(1e-4)
                            contract_loss = (
                                (z3_cur - z2_ref).pow(2).mean(dim=-1) / z2_energy
                                + (1.0 - F.cosine_similarity(z3_cur, z2_ref, dim=-1))
                            )[:, max(0, p_len - 1) :].mean()
                            total_loss = total_loss + float(args.lam_contract) * contract_loss
                        m_sup_ce.append(float(ce_deep.detach().item()))

            if total_loss.requires_grad and bool(torch.isfinite(total_loss).item()):
                scaled = total_loss / float(args.grad_accum)
                scaled.backward()

        trainable_active = [p for p in model.trainable_parameters() if p.requires_grad]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_active, 1.0).item())
        if math.isfinite(grad_norm):
            opt.step()

        row = {
            "step": step,
            "alpha": round(alpha, 4),
            "beta": round(cur_beta, 4),
            "ret_r1": round(sum(m_ret_r1) / max(1, len(m_ret_r1)), 4) if m_ret_r1 else None,
            "ret_r2": round(sum(m_ret_r2) / max(1, len(m_ret_r2)), 4) if m_ret_r2 else None,
            "asr_kl": round(sum(m_asr_kl) / max(1, len(m_asr_kl)), 4) if m_asr_kl else None,
            "hid": round(sum(m_hid) / max(1, len(m_hid)), 4) if m_hid else None,
            "sp_kl": round(sum(m_sp_kl) / max(1, len(m_sp_kl)), 4) if m_sp_kl else None,
            "sup_ce": round(sum(m_sup_ce) / max(1, len(m_sup_ce)), 4) if m_sup_ce else None,
            "grad_norm": round(grad_norm, 4),
            "elapsed_s": round(time.time() - train_t0, 1),
        }
        history.append(row)
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(
                f"[step {step:4d}/{args.steps}] alpha={row['alpha']:.3f} beta={row['beta']:.3f} "
                f"ret_r1={row['ret_r1']} ret_r2={row['ret_r2']} asr_kl={row['asr_kl']} hid={row['hid']} "
                f"sp_kl={row['sp_kl']} sup_ce={row['sup_ce']} gnorm={row['grad_norm']} ({row['elapsed_s']}s)",
                flush=True,
            )

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            model.cfg.mola_beta = float(cur_beta)
            if model.is_backbone_modified:
                model.save_unfrozen_checkpoint(
                    out_dir / f"step_{step}", cross_alpha=alpha, extra_meta={"step": step, "beta": cur_beta}
                )
            else:
                model.save_adapter(out_dir / f"step_{step}", cross_alpha=alpha, extra_meta={"step": step, "beta": cur_beta})

    model.cfg.mola_beta = float(args.beta_end)

    final_diag = evaluate_phase1_gates(
        full_omni,
        tokenizer,
        model,
        pools,
        eos_id=eos_id,
        device=args.device,
        alpha=args.alpha_end,
        prompt_loop_only=args.prompt_loop_only,
        teacher_model=teacher_model,
    )
    if model.is_backbone_modified:
        final_dir = model.save_unfrozen_checkpoint(
            out_dir / "final",
            cross_alpha=args.alpha_end,
            extra_meta={"steps": args.steps, "decoder_mode": cfg.decoder_mode, "final_diag": final_diag},
        )
    else:
        final_dir = model.save_adapter(
            out_dir / "final",
            cross_alpha=args.alpha_end,
            extra_meta={"steps": args.steps, "decoder_mode": cfg.decoder_mode, "final_diag": final_diag},
        )
    summary = {
        "config": cfg.__dict__,
        "parameter_summary": ps,
        "baseline_diag": baseline_diag,
        "final_diag": final_diag,
        "history": history,
    }
    (out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"[u-lfm3] Saved final adapter to {final_dir}", flush=True)
    print(f"[u-lfm3] Post-train (alpha={args.alpha_end}) diag: {json.dumps(final_diag)}", flush=True)


if __name__ == "__main__":
    main()
