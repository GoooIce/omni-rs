#!/usr/bin/env python3
"""Stage-1b scaled & rebalanced trainer (`V11-B3`: LM LoRA r=32 + DepthDecoder LoRA r=32).

Key upgrades over Stage-1b minimal probe (`V11-B2`):
  1. Scaled zero-leakage dataset (~3h+ single-voice `Calm_Woman` 12-codebook audio, 613 speech QA +
     621 high-phonetic-coverage TTS + 430 speech ASR [21.6%, incl. 61 disjoint human spans] + 325 text QA [16.3%]).
  2. Rebalanced audio/text loss ratio from ~5:1 down to ~1.5-2.0:1 (`audio_loss_weight=0.40`, `eos_frame_weight=1.0`,
     with gentle `cb0_weight=1.5` phonetic emphasis normalized inside audio_loss) so strong audio gradients
     never wash out `E09` Mandarin ASR or OOD QA fluency.
  3. Higher `DepthDecoder` LoRA capacity (`rank=32, alpha=64`, 2.20M params across 22 linear layers,
     100% 1:1 statically mergeable into stock `model.safetensors`, zero Rust changes) + gentler LM LR (`6e-5`)
     vs stronger DepthDecoder LR (`2.5e-4`).
  4. Detailed granular sub-loss telemetry: `text_loss`, `think_asr_loss`, `audio_cb0_loss`, `audio_cb1_11_loss`,
     and effective `audio_to_text_ratio`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from train_stage1b_interleaved import (
    DEFAULT_S1C_CKPT,
    MODEL_DIR,
    InterleavedPromptBuilder,
    _sha256_file,
    warm_start_lm_lora_from_s1c,
)
from train_zh_duplex import (
    DuplexT1LoRAModel,
    _import_loop_lfm3,
    _resolve_device,
    _resolve_dtype,
)

DEFAULT_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11"


def compute_v11b3_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: InterleavedPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float = 0.40,
    eos_frame_weight: float = 1.0,
    cb0_weight: float = 1.5,
    use_checkpointing: bool = False,
    rng_gen: Optional[torch.Generator] = None,
) -> Dict[str, Any]:
    """Compute rebalanced text CE + 12-codebook MaskGIT DepthDecoder CE with granular sub-loss telemetry."""
    embed_layer = full_omni.language_model.embed_tokens
    n_audio_in = 0
    enc_768: Optional[torch.Tensor] = None
    if row.get("clip_id"):
        enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        n_audio_in = int(enc_768.shape[0])

    asst_frames: Optional[torch.Tensor] = None
    if row.get("asst_codec_id"):
        asst_frames = codec_cache[str(row["asst_codec_id"])]

    input_ids_list, labels_list, audio_in_start, audio_out_codes = builder.build_example(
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
    hidden = lora_wrapper.forward_hidden(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        past_key_values=None,
        use_checkpointing=use_checkpointing,
    )

    # 1. Text CE loss + dedicated `think_asr_loss` slice monitoring
    shift_labels = labels_t[:, 1:]
    valid_mask = shift_labels[0] != -100
    n_valid = int(valid_mask.sum().item())
    assert n_valid > 0, f"No supervised text tokens for {row['id']}"
    sup_hidden = hidden[0, :-1][valid_mask]
    sup_targets = shift_labels[0][valid_mask]
    logits = full_omni.lm_head(sup_hidden).float()
    per_tok_loss = F.cross_entropy(logits, sup_targets, reduction="none")
    text_loss = per_tok_loss.mean()

    # Extract `<think>` ASR CE on `speech_qa_interleaved` (tokens before `<|mixed_start|>`)
    think_asr_loss_val: Optional[float] = None
    if row["task"] == "speech_qa_interleaved":
        mixed_matches = (sup_targets == builder.mixed_start_token_id).nonzero(as_tuple=False)
        if int(mixed_matches.numel()) > 0:
            m_idx = int(mixed_matches[0].item())
            if m_idx > 0:
                think_asr_loss_val = float(per_tok_loss[:m_idx].detach().mean().item())
    elif row["task"] == "speech_asr":
        think_asr_loss_val = float(text_loss.detach().item())

    # 2. Native 12-codebook MaskGIT DepthDecoder loss with `cb0` vs `cb1_11` breakdown
    audio_loss_val: Optional[float] = None
    audio_cb0_val: Optional[float] = None
    audio_cb1_11_val: Optional[float] = None
    n_audio_frames = 0

    if codes_dev is not None and out_pos is not None and int(codes_dev.shape[0]) > 0:
        n_audio_frames = int(codes_dev.shape[0])
        latents = hidden[0, out_pos - 1]  # [N_frames, 2048]
        if rng_gen is not None:
            ratio = torch.rand((n_audio_frames, 1), generator=rng_gen).to(device=device)
            masked = torch.rand((n_audio_frames, builder.num_codebooks), generator=rng_gen).to(device=device) < ratio
        else:
            ratio = torch.rand((n_audio_frames, 1), device=device)
            masked = torch.rand((n_audio_frames, builder.num_codebooks), device=device) < ratio
        masked |= ~masked.any(-1, keepdim=True)
        is_eos_row = (codes_dev == builder.audio_eos_code).all(-1, keepdim=True)
        masked |= is_eos_row

        dd_logits = full_omni.model.depth_decoder(latents, codes_dev, masked)  # [N_frames, 12, 2017]
        per_cb_loss = F.cross_entropy(dd_logits.transpose(1, 2).float(), codes_dev, reduction="none")  # [N_frames, 12]

        # Codebook weights: optional phonetic emphasis on cb0 (normalized by total weight sum)
        cb_w = torch.ones((1, builder.num_codebooks), device=device, dtype=torch.float32)
        cb_w[0, 0] = float(cb0_weight)
        eos_w = torch.where(is_eos_row, float(eos_frame_weight), 1.0)
        weights = masked.float() * cb_w * eos_w
        audio_loss = (per_cb_loss * weights).sum() / weights.sum().clamp_min(1.0)

        # Unweighted diagnostic sub-losses for clean telemetry
        m_f = masked.float()
        cb0_den = m_f[:, 0].sum().clamp_min(1.0)
        cb1_den = m_f[:, 1:].sum().clamp_min(1.0)
        audio_cb0_val = float((per_cb_loss[:, 0].detach() * m_f[:, 0]).sum().item() / cb0_den.item())
        audio_cb1_11_val = float((per_cb_loss[:, 1:].detach() * m_f[:, 1:]).sum().item() / cb1_den.item())
        audio_loss_val = float(audio_loss.detach().item())

        total_loss = text_loss + float(audio_loss_weight) * audio_loss
    else:
        total_loss = text_loss

    return {
        "loss": total_loss,
        "text_loss": float(text_loss.detach().item()),
        "think_asr_loss": think_asr_loss_val,
        "audio_loss": audio_loss_val,
        "audio_cb0_loss": audio_cb0_val,
        "audio_cb1_11_loss": audio_cb1_11_val,
        "n_audio_frames": n_audio_frames,
    }


@torch.no_grad()
def evaluate_v11b3_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: InterleavedPromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    audio_loss_weight: float,
    eos_frame_weight: float,
    cb0_weight: float,
) -> Dict[str, float]:
    lora_wrapper.eval()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(987654321)

    sqa_t, sqa_th, sqa_a, sqa_cb0, sqa_cb1 = [], [], [], [], []
    tts_t, tts_a, tts_cb0, tts_cb1 = [], [], [], []
    asr_t = []

    for row in val_rows:
        out = compute_v11b3_loss(
            full_omni,
            lora_wrapper,
            builder,
            row,
            enc_cache,
            codec_cache,
            device,
            dtype,
            audio_loss_weight=audio_loss_weight,
            eos_frame_weight=eos_frame_weight,
            cb0_weight=cb0_weight,
            use_checkpointing=False,
            rng_gen=gen,
        )
        t = str(row["task"])
        if t == "speech_qa_interleaved":
            sqa_t.append(out["text_loss"])
            if out["think_asr_loss"] is not None:
                sqa_th.append(out["think_asr_loss"])
            if out["audio_loss"] is not None:
                sqa_a.append(out["audio_loss"])
                sqa_cb0.append(out["audio_cb0_loss"])
                sqa_cb1.append(out["audio_cb1_11_loss"])
        elif t == "zh_tts_interleaved":
            tts_t.append(out["text_loss"])
            if out["audio_loss"] is not None:
                tts_a.append(out["audio_loss"])
                tts_cb0.append(out["audio_cb0_loss"])
                tts_cb1.append(out["audio_cb1_11_loss"])
        elif t == "speech_asr":
            asr_t.append(out["text_loss"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_sqa_a, m_tts_a = _m(sqa_a), _m(tts_a)
    m_sqa_t, m_asr_t = _m(sqa_t), _m(asr_t)
    # Balanced selection metric: audio clarity (QA + TTS) + text fluency + ASR protection
    combined = round(0.40 * m_sqa_a + 0.25 * m_tts_a + 0.20 * m_sqa_t + 0.15 * m_asr_t, 4)
    return {
        "val_sqa_audio_loss": m_sqa_a,
        "val_sqa_cb0_loss": _m(sqa_cb0),
        "val_sqa_cb1_11_loss": _m(sqa_cb1),
        "val_sqa_text_loss": m_sqa_t,
        "val_sqa_think_asr_loss": _m(sqa_th),
        "val_tts_audio_loss": m_tts_a,
        "val_tts_cb0_loss": _m(tts_cb0),
        "val_tts_cb1_11_loss": _m(tts_cb1),
        "val_tts_text_loss": _m(tts_t),
        "val_asr_loss": m_asr_t,
        "val_combined_loss": combined,
    }


def save_v11b3_checkpoint(
    out_dir: Path,
    lora_wrapper: DuplexT1LoRAModel,
    *,
    arm_name: str,
    step: int,
    metrics: Dict[str, Any],
    warm_info: Dict[str, Any],
    lm_param_cnt: int,
    depth_param_cnt: int,
    args_dict: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            pfx = f"lm.layers.{l_idx}.{proj_name}"
            tensors[f"{pfx}.lora_a"] = lora.lora_a.detach().to("cpu", dtype=torch.float32).contiguous()
            tensors[f"{pfx}.lora_b"] = lora.lora_b.detach().to("cpu", dtype=torch.float32).contiguous()
    for target_path, lora in lora_wrapper.depth_loras.items():
        pfx = f"depth_decoder.{target_path}"
        tensors[f"{pfx}.lora_a"] = lora.lora_a.detach().to("cpu", dtype=torch.float32).contiguous()
        tensors[f"{pfx}.lora_b"] = lora.lora_b.detach().to("cpu", dtype=torch.float32).contiguous()

    adapter_path = out_dir / "adapter.safetensors"
    save_safetensors(tensors, str(adapter_path))

    cfg = {
        "format": "lfm3-stage1b-interleaved-v1",
        "arm": arm_name,
        "base_model": str(MODEL_DIR),
        "warm_start": warm_info,
        "lm_lora_rank": lora_wrapper.rank,
        "lm_lora_alpha": lora_wrapper.alpha,
        "depth_lora_rank": lora_wrapper.depth_lora_rank,
        "depth_lora_alpha": lora_wrapper.depth_lora_alpha,
        "depth_lora_targets": sorted(lora_wrapper.depth_loras.keys()),
        "lm_trainable_params": lm_param_cnt,
        "depth_trainable_params": depth_param_cnt,
        "total_trainable_params": lm_param_cnt + depth_param_cnt,
        "think_bridge": True,
        "weights_file": "adapter.safetensors",
        "weights_sha256": _sha256_file(adapter_path),
        "weights_size_mb": round(adapter_path.stat().st_size / (1024.0 * 1024.0), 2),
        "step": int(step),
        "val_metrics": metrics,
        "train_args": args_dict,
    }
    (out_dir / "stage1b_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1b scaled & rebalanced V11-B3 trainer.")
    parser.add_argument("--arm", type=str, default="v11_b3")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--s1c-ckpt", type=Path, default=DEFAULT_S1C_CKPT)
    parser.add_argument("--resume-from", type=Path, default=None, help="Resume LM+DepthDecoder LoRA from a saved Stage-1b checkpoint dir")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-rank", type=int, default=32)
    parser.add_argument("--lm-alpha", type=float, default=64.0)
    parser.add_argument("--depth-rank", type=int, default=32)
    parser.add_argument("--depth-alpha", type=float, default=64.0)
    parser.add_argument("--lm-lr", type=float, default=6e-5)
    parser.add_argument("--depth-lr", type=float, default=2.5e-4)
    parser.add_argument("--audio-loss-weight", type=float, default=0.40)
    parser.add_argument("--eos-frame-weight", type=float, default=1.0)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--use-checkpointing", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="2-step smoke test mode")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1

    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / f"ckpt_{args.arm}{'_smoke' if args.smoke else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    train_rows = [
        json.loads(l) for l in (args.dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    val_rows = [
        json.loads(l) for l in (args.dataset_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    enc_cache: Dict[str, torch.Tensor] = torch.load(
        args.dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True
    )
    codec_cache: Dict[str, torch.Tensor] = torch.load(
        args.dataset_dir / "asst_codec_cache.pt", map_location="cpu", weights_only=True
    )

    print(
        f"[Stage1b:{args.arm}] device={dev} dtype={dtype} train={len(train_rows)} val={len(val_rows)} "
        f"steps={args.steps} grad_accum={args.grad_accum} lm_r={args.lm_rank} dd_r={args.depth_rank} "
        f"lm_lr={args.lm_lr} dd_lr={args.depth_lr} audio_w={args.audio_loss_weight} cb0_w={args.cb0_weight}",
        flush=True,
    )

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=args.lm_rank,
        alpha=args.lm_alpha,
        depth_decoder=full_omni.model.depth_decoder,
        depth_lora_rank=args.depth_rank,
        depth_lora_alpha=args.depth_alpha,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )

    start_step = 0
    if args.resume_from is not None:
        rcfg = json.loads((args.resume_from / "stage1b_config.json").read_text(encoding="utf-8"))
        rsd = load_safetensors(str(args.resume_from / rcfg["weights_file"]), device="cpu")
        with torch.no_grad():
            for l_idx, lmap in lora_wrapper.loras.items():
                for proj_name, lora in lmap.items():
                    pfx = f"lm.layers.{l_idx}.{proj_name}"
                    lora.lora_a.data.copy_(rsd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                    lora.lora_b.data.copy_(rsd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
            for target_path, lora in lora_wrapper.depth_loras.items():
                pfx = f"depth_decoder.{target_path}"
                lora.lora_a.data.copy_(rsd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(rsd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
        start_step = int(rcfg["step"])
        warm_info = rcfg.get("warm_start", {"resumed_from": str(args.resume_from)})
        print(f"[Stage1b:{args.arm}] Resumed cleanly from {args.resume_from} at step={start_step}", flush=True)
    else:
        warm_info = warm_start_lm_lora_from_s1c(lora_wrapper, args.s1c_ckpt)
        print(f"[Stage1b:{args.arm}] Warm-started from S1-C: {json.dumps(warm_info)}", flush=True)

    lm_params: List[nn.Parameter] = []
    for lmap in lora_wrapper.loras.values():
        for lora in lmap.values():
            lm_params.extend([lora.lora_a, lora.lora_b])
    depth_params: List[nn.Parameter] = []
    for lora in lora_wrapper.depth_loras.values():
        depth_params.extend([lora.lora_a, lora.lora_b])

    lm_param_cnt = sum(p.numel() for p in lm_params)
    depth_param_cnt = sum(p.numel() for p in depth_params)
    print(
        f"[Stage1b:{args.arm}] Trainable params: LM_LoRA={lm_param_cnt:,} | "
        f"DepthDecoder_LoRA={depth_param_cnt:,} ({len(lora_wrapper.depth_loras)} linear layers) | "
        f"Total={lm_param_cnt + depth_param_cnt:,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW([
        {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
        {"params": depth_params, "lr": args.depth_lr, "weight_decay": args.weight_decay, "name": "depth_lora"},
    ])
    all_trainable = lm_params + depth_params
    builder = InterleavedPromptBuilder(processor, full_omni.config)

    val_logs: List[Dict[str, Any]] = []
    val0 = evaluate_v11b3_val(
        full_omni,
        lora_wrapper,
        builder,
        val_rows,
        enc_cache,
        codec_cache,
        dev,
        dtype,
        args.audio_loss_weight,
        args.eos_frame_weight,
        args.cb0_weight,
    )
    val_logs.append({"step": start_step, **val0})
    print(f"[Stage1b:{args.arm}] step={start_step} {json.dumps(val0)}", flush=True)

    best_val = float(val0["val_combined_loss"])
    best_step = start_step
    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    total_examples_needed = args.steps * args.grad_accum
    schedule: List[Dict[str, Any]] = []
    rng_sched = random.Random(args.seed + 77)
    while len(schedule) < total_examples_needed:
        epoch_rows = list(train_rows)
        rng_sched.shuffle(epoch_rows)
        schedule.extend(epoch_rows)
    schedule = schedule[:total_examples_needed]

    def _lr_scale(step_idx: int) -> float:
        if step_idx <= args.warmup_steps:
            return float(step_idx) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    win_tot, win_txt, win_th, win_aud, win_cb0, win_cb1 = [], [], [], [], [], []
    train_logs: List[Dict[str, Any]] = []

    lora_wrapper.train()
    for step in range(start_step + 1, args.steps + 1):
        scale = _lr_scale(step)
        for pg in optimizer.param_groups:
            base_lr = args.depth_lr if pg["name"] == "depth_lora" else args.lm_lr
            pg["lr"] = base_lr * scale

        optimizer.zero_grad(set_to_none=True)
        step_tot = 0.0
        step_txt = 0.0
        s_th, s_aud, s_cb0, s_cb1 = [], [], [], []

        for g in range(args.grad_accum):
            row = schedule[(step - 1) * args.grad_accum + g]
            res = compute_v11b3_loss(
                full_omni,
                lora_wrapper,
                builder,
                row,
                enc_cache,
                codec_cache,
                dev,
                dtype,
                audio_loss_weight=args.audio_loss_weight,
                eos_frame_weight=args.eos_frame_weight,
                cb0_weight=args.cb0_weight,
                use_checkpointing=args.use_checkpointing,
            )
            (res["loss"] / float(args.grad_accum)).backward()
            step_tot += float(res["loss"].detach().item()) / float(args.grad_accum)
            step_txt += res["text_loss"] / float(args.grad_accum)
            if res["think_asr_loss"] is not None:
                s_th.append(res["think_asr_loss"])
            if res["audio_loss"] is not None:
                s_aud.append(res["audio_loss"])
                s_cb0.append(res["audio_cb0_loss"])
                s_cb1.append(res["audio_cb1_11_loss"])

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        optimizer.step()

        win_tot.append(step_tot)
        win_txt.append(step_txt)
        if s_th:
            win_th.append(sum(s_th) / len(s_th))
        if s_aud:
            win_aud.append(sum(s_aud) / len(s_aud))
            win_cb0.append(sum(s_cb0) / len(s_cb0))
            win_cb1.append(sum(s_cb1) / len(s_cb1))

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            elapsed = time.perf_counter() - t0
            m_tot = sum(win_tot) / len(win_tot)
            m_txt = sum(win_txt) / len(win_txt)
            m_th = sum(win_th) / len(win_th) if win_th else 0.0
            m_aud = sum(win_aud) / len(win_aud) if win_aud else 0.0
            m_cb0 = sum(win_cb0) / len(win_cb0) if win_cb0 else 0.0
            m_cb1 = sum(win_cb1) / len(win_cb1) if win_cb1 else 0.0
            eff_ratio = round((args.audio_loss_weight * m_aud) / max(m_txt, 1e-4), 2) if m_aud > 0 else 0.0
            rec = {
                "step": step,
                "train_total_loss": round(m_tot, 4),
                "train_text_loss": round(m_txt, 4),
                "train_think_asr_loss": round(m_th, 4),
                "train_audio_loss": round(m_aud, 4),
                "train_audio_cb0_loss": round(m_cb0, 4),
                "train_audio_cb1_11_loss": round(m_cb1, 4),
                "eff_audio_to_text_ratio": eff_ratio,
                "grad_norm": round(grad_norm, 4),
                "lm_lr": round(optimizer.param_groups[0]["lr"], 8),
                "depth_lr": round(optimizer.param_groups[1]["lr"], 8),
                "elapsed_sec": round(elapsed, 1),
            }
            train_logs.append(rec)
            print(
                f"[Stage1b:{args.arm}] step={step}/{args.steps} tot={m_tot:.4f} txt={m_txt:.4f} "
                f"think_asr={m_th:.4f} aud={m_aud:.4f}(cb0={m_cb0:.3f},cb1-11={m_cb1:.3f}) "
                f"a/t={eff_ratio:.2f} gnorm={grad_norm:.3f} ({elapsed:.1f}s)",
                flush=True,
            )
            win_tot.clear()
            win_txt.clear()
            win_th.clear()
            win_aud.clear()
            win_cb0.clear()
            win_cb1.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_v11b3_val(
                full_omni,
                lora_wrapper,
                builder,
                val_rows,
                enc_cache,
                codec_cache,
                dev,
                dtype,
                args.audio_loss_weight,
                args.eos_frame_weight,
                args.cb0_weight,
            )
            val_logs.append({"step": step, **vm})
            print(f"[Stage1b:{args.arm}] EVAL step={step} {json.dumps(vm)}", flush=True)
            if float(vm["val_combined_loss"]) < best_val:
                best_val = float(vm["val_combined_loss"])
                best_step = step
                save_v11b3_checkpoint(
                    out_dir / "best",
                    lora_wrapper,
                    arm_name=args.arm,
                    step=step,
                    metrics=vm,
                    warm_info=warm_info,
                    lm_param_cnt=lm_param_cnt,
                    depth_param_cnt=depth_param_cnt,
                    args_dict=args_dict,
                )
            lora_wrapper.train()

        if dev == "mps" and step % 50 == 0 and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    final_vm = val_logs[-1]
    save_v11b3_checkpoint(
        out_dir / "final",
        lora_wrapper,
        arm_name=args.arm,
        step=args.steps,
        metrics=final_vm,
        warm_info=warm_info,
        lm_param_cnt=lm_param_cnt,
        depth_param_cnt=depth_param_cnt,
        args_dict=args_dict,
    )
    if best_step == 0:
        save_v11b3_checkpoint(
            out_dir / "best",
            lora_wrapper,
            arm_name=args.arm,
            step=args.steps,
            metrics=final_vm,
            warm_info=warm_info,
            lm_param_cnt=lm_param_cnt,
            depth_param_cnt=depth_param_cnt,
            args_dict=args_dict,
        )
        best_step = args.steps

    summary = {
        "arm": args.arm,
        "best_step": best_step,
        "best_val_combined_loss": best_val,
        "lm_trainable_params": lm_param_cnt,
        "depth_trainable_params": depth_param_cnt,
        "total_trainable_params": lm_param_cnt + depth_param_cnt,
        "warm_start": warm_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "val_logs": val_logs,
        "train_logs": train_logs,
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[Stage1b:{args.arm}] DONE in {summary['elapsed_sec']}s | best_step={best_step} "
        f"best_val={best_val:.4f} | out={out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
