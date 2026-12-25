#!/usr/bin/env python3
"""Stage 4b (`V11-B4b`): Short-run low-LR joint polish + fix `H01` real-human `</think><|mixed_start|>` bridge.

Starts directly from `V11-B4a/best` (LM LoRA from `V11-B3/best` + full unfrozen `DepthDecoder` from `V11-B4a/best`):
  - Jointly fine-tunes LM LoRA (`rank=32/α=64`, 32.21M params, gentle `lm_lr=3e-5`) and FULL `DepthDecoder`
    (all 64 tensors, 83.90M params in fp32, gentle `depth_lr=6e-5`) over the complete 3.12h zero-leakage
    rebalanced dataset (`speech_asr >= 21%`, `text_qa >= 16%`, balanced audio:text ~`1.0:1`).
  - Adds 30 strictly-disjoint real human `human_think_mixed_bridge` examples (from the 61 disjoint
    `duplex-corpus` human clips, ZERO overlap with `H01-H03`!) supervising ONLY
    `<think>{human_transcript}</think><|mixed_start|>` under `QA_SYSTEM_PROMPT` to break the spurious
    shortcut `real_mic_audio -> skip <think> and <|mixed_start|>` without injecting mismatched answers.
  - Saves ONLY lightweight `lm_adapter.safetensors` (~123 MB) + `depth_decoder.safetensors` (~160 MB bf16)
    + `stage1b_v4_config.json`.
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
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from build_stage1_zh_qa_dataset import QA_SYSTEM_PROMPT
from train_stage1b_interleaved import InterleavedPromptBuilder, MODEL_DIR, _sha256_file
from train_stage1b_v11_b4a import verify_depth_decoder_stock_schema
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_B4A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4" / "ckpt_v11_b4a" / "best"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4"


def compute_v11b4b_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: InterleavedPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float = 0.30,
    eos_frame_weight: float = 1.0,
    cb0_weight: float = 1.5,
    rng_gen: Optional[torch.Generator] = None,
) -> Dict[str, Any]:
    """Compute balanced joint text CE + full fp32 DepthDecoder 12-codebook MaskGIT loss."""
    embed_layer = full_omni.language_model.embed_tokens
    task = str(row["task"])
    n_audio_in = 0
    enc_768: Optional[torch.Tensor] = None
    if row.get("clip_id"):
        enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        n_audio_in = int(enc_768.shape[0])

    if task == "human_think_mixed_bridge":
        # Supervise strictly `<think>{human_transcript}</think><|mixed_start|>` under QA_SYSTEM_PROMPT
        pre_ids, post_ids = builder._get_audio_shell(str(row["system_prompt"]), enable_thinking=True)
        prompt_ids = pre_ids + [builder.audio_token_id] * n_audio_in + post_ids
        target_ids = builder.tokenizer.encode(f"{row['user_text']}</think>", add_special_tokens=False) + [
            builder.mixed_start_token_id
        ]
        input_ids_list = prompt_ids + target_ids
        labels_list = [-100] * len(prompt_ids) + target_ids
        audio_in_start = len(pre_ids)
        audio_out_codes = None
    else:
        asst_frames = codec_cache[str(row["asst_codec_id"])] if row.get("asst_codec_id") else None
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
        inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
    )

    shift_labels = labels_t[:, 1:]
    valid_mask = shift_labels[0] != -100
    sup_hidden = hidden[0, :-1][valid_mask]
    sup_targets = shift_labels[0][valid_mask]
    logits = full_omni.lm_head(sup_hidden).float()
    per_tok_loss = F.cross_entropy(logits, sup_targets, reduction="none")
    text_loss = per_tok_loss.mean()

    think_asr_val: Optional[float] = None
    if task in ("speech_qa_interleaved", "human_think_mixed_bridge"):
        mm = (sup_targets == builder.mixed_start_token_id).nonzero(as_tuple=False)
        if int(mm.numel()) > 0 and int(mm[0].item()) > 0:
            think_asr_val = float(per_tok_loss[: int(mm[0].item())].detach().mean().item())
    elif task == "speech_asr":
        think_asr_val = float(text_loss.detach().item())

    audio_loss_val: Optional[float] = None
    cb0_val: Optional[float] = None
    cb1_val: Optional[float] = None
    if codes_dev is not None and out_pos is not None and int(codes_dev.shape[0]) > 0:
        n_frames = int(codes_dev.shape[0])
        # Cast preceding hidden states to fp32 matching fp32 DepthDecoder (differentiable back to bf16 LM!)
        latents_f32 = hidden[0, out_pos - 1].float()
        if rng_gen is not None:
            ratio = torch.rand((n_frames, 1), generator=rng_gen).to(device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), generator=rng_gen).to(device=device) < ratio
        else:
            ratio = torch.rand((n_frames, 1), device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), device=device) < ratio
        masked |= ~masked.any(-1, keepdim=True)
        is_eos_row = (codes_dev == builder.audio_eos_code).all(-1, keepdim=True)
        masked |= is_eos_row

        dd_logits = full_omni.model.depth_decoder(latents_f32, codes_dev, masked)
        per_cb_loss = F.cross_entropy(dd_logits.transpose(1, 2).float(), codes_dev, reduction="none")

        cb_w = torch.ones((1, builder.num_codebooks), device=device, dtype=torch.float32)
        cb_w[0, 0] = float(cb0_weight)
        eos_w = torch.where(is_eos_row, float(eos_frame_weight), 1.0)
        weights = masked.float() * cb_w * eos_w
        audio_loss = (per_cb_loss * weights).sum() / weights.sum().clamp_min(1.0)

        m_f = masked.float()
        cb0_val = float((per_cb_loss[:, 0].detach() * m_f[:, 0]).sum().item() / m_f[:, 0].sum().clamp_min(1.0).item())
        cb1_val = float((per_cb_loss[:, 1:].detach() * m_f[:, 1:]).sum().item() / m_f[:, 1:].sum().clamp_min(1.0).item())
        audio_loss_val = float(audio_loss.detach().item())
        total_loss = text_loss + float(audio_loss_weight) * audio_loss
    else:
        total_loss = text_loss

    return {
        "loss": total_loss,
        "text_loss": float(text_loss.detach().item()),
        "think_asr_loss": think_asr_val,
        "audio_loss": audio_loss_val,
        "audio_cb0_loss": cb0_val,
        "audio_cb1_11_loss": cb1_val,
    }


@torch.no_grad()
def evaluate_b4b_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: InterleavedPromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float,
    eos_frame_weight: float,
    cb0_weight: float,
) -> Dict[str, float]:
    lora_wrapper.eval()
    full_omni.model.depth_decoder.eval()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(987654321)

    sqa_t, sqa_th, sqa_a, sqa_c0, sqa_c1 = [], [], [], [], []
    tts_t, tts_a, tts_c0, tts_c1 = [], [], [], []
    asr_t = []

    for row in val_rows:
        out = compute_v11b4b_loss(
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
            rng_gen=gen,
        )
        t = str(row["task"])
        if t == "speech_qa_interleaved":
            sqa_t.append(out["text_loss"])
            if out["think_asr_loss"] is not None:
                sqa_th.append(out["think_asr_loss"])
            if out["audio_loss"] is not None:
                sqa_a.append(out["audio_loss"])
                sqa_c0.append(out["audio_cb0_loss"])
                sqa_c1.append(out["audio_cb1_11_loss"])
        elif t == "zh_tts_interleaved":
            tts_t.append(out["text_loss"])
            if out["audio_loss"] is not None:
                tts_a.append(out["audio_loss"])
                tts_c0.append(out["audio_cb0_loss"])
                tts_c1.append(out["audio_cb1_11_loss"])
        elif t == "speech_asr":
            asr_t.append(out["text_loss"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_sqa_a, m_tts_a = _m(sqa_a), _m(tts_a)
    m_sqa_t, m_asr_t = _m(sqa_t), _m(asr_t)
    combined = round(0.40 * m_sqa_a + 0.25 * m_tts_a + 0.20 * m_sqa_t + 0.15 * m_asr_t, 4)
    return {
        "val_sqa_audio_loss": m_sqa_a,
        "val_sqa_cb0_loss": _m(sqa_c0),
        "val_sqa_cb1_11_loss": _m(sqa_c1),
        "val_sqa_text_loss": m_sqa_t,
        "val_sqa_think_asr_loss": _m(sqa_th),
        "val_tts_audio_loss": m_tts_a,
        "val_tts_cb0_loss": _m(tts_c0),
        "val_tts_cb1_11_loss": _m(tts_c1),
        "val_tts_text_loss": _m(tts_t),
        "val_asr_loss": m_asr_t,
        "val_combined_loss": combined,
    }


def save_b4b_checkpoint(
    out_dir: Path,
    lora_wrapper: DuplexT1LoRAModel,
    depth_decoder: nn.Module,
    *,
    b4a_ckpt: Path,
    step: int,
    metrics: Dict[str, Any],
    schema_check: Dict[str, Any],
    lm_param_cnt: int,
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

    dd_tensors = {
        k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        for k, v in depth_decoder.state_dict().items()
    }
    dd_path = out_dir / "depth_decoder.safetensors"
    save_safetensors(dd_tensors, str(dd_path))

    cfg = {
        "format": "lfm3-stage1b-decoupled-v4",
        "arm": "v11_b4b",
        "base_model": str(MODEL_DIR),
        "warm_start_b4a": str(b4a_ckpt),
        "lm_lora_rank": lora_wrapper.rank,
        "lm_lora_alpha": lora_wrapper.alpha,
        "lm_adapter_file": "lm_adapter.safetensors",
        "lm_adapter_sha256": _sha256_file(lm_path),
        "lm_adapter_size_mb": round(lm_path.stat().st_size / (1024.0 * 1024.0), 2),
        "lm_trainable_params": lm_param_cnt,
        "depth_decoder_file": "depth_decoder.safetensors",
        "depth_decoder_sha256": _sha256_file(dd_path),
        "depth_decoder_size_mb": round(dd_path.stat().st_size / (1024.0 * 1024.0), 2),
        "depth_decoder_params": schema_check["total_params"],
        "depth_decoder_tensors": schema_check["num_tensors"],
        "depth_decoder_schema_verified": schema_check["passed"],
        "total_trainable_params": lm_param_cnt + schema_check["total_params"],
        "think_bridge": True,
        "step": int(step),
        "val_metrics": metrics,
        "train_args": args_dict,
    }
    (out_dir / "stage1b_v4_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4b (V11-B4b): Low-LR joint polish + H01 mixed_start fix.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--b4a-ckpt", type=Path, default=DEFAULT_B4A_CKPT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lr", type=float, default=3e-5)
    parser.add_argument("--depth-lr", type=float, default=6e-5)
    parser.add_argument("--audio-loss-weight", type=float, default=0.30)
    parser.add_argument("--eos-frame-weight", type=float, default=1.0)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--human-bridge-count", type=int, default=36)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=90)
    parser.add_argument("--log-every", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1

    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / f"ckpt_v11_b4b{'_smoke' if args.smoke else ''}")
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

    # Construct strictly-disjoint real human `<think>{transcript}</think><|mixed_start|>` bridge rows
    # from the 61 non-test `duplex-corpus` human clips already in `train.jsonl`!
    human_asr_rows = [r for r in train_rows if r.get("source") == "human_duplex_corpus_asr"]
    rng_hb = random.Random(args.seed + 13)
    rng_hb.shuffle(human_asr_rows)
    bridge_rows: List[Dict[str, Any]] = []
    for hr in human_asr_rows[: min(args.human_bridge_count, len(human_asr_rows))]:
        bridge_rows.append({
            "id": f"b4b_hbridge_{hr['clip_id']}",
            "task": "human_think_mixed_bridge",
            "clip_id": hr["clip_id"],
            "wav_path": hr["wav_path"],
            "voice": hr["voice"],
            "source": "human_duplex_corpus_think_mixed_bridge",
            "user_text": hr["user_text"],
            "assistant_text": "",
            "dur_s": hr["dur_s"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
            "asst_frames": 0,
            "asst_dur_s": 0.0,
        })
    train_rows = train_rows + bridge_rows
    print(
        f"[V11-B4b] Loaded {len(train_rows)} train rows (incl. {len(bridge_rows)} disjoint real-human "
        f"<think></think><|mixed_start|> bridge items), val={len(val_rows)}",
        flush=True,
    )

    # Load V11-B4a config & initialize LM LoRA from V11-B3/best + full DepthDecoder from V11-B4a/best
    b4a_cfg = json.loads((args.b4a_ckpt / "stage1b_v4_config.json").read_text(encoding="utf-8"))
    b3_ckpt = Path(b4a_cfg["lm_lora_source_ckpt"])
    b3_cfg = json.loads((b3_ckpt / "stage1b_config.json").read_text(encoding="utf-8"))

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(b3_cfg["lm_lora_rank"]),
        alpha=float(b3_cfg["lm_lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )

    # Load V11-B3/best LM LoRA weights
    b3_sd = load_safetensors(str(b3_ckpt / b3_cfg["weights_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(b3_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(b3_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    # Load V11-B4a/best full DepthDecoder weights and keep in fp32 for clean low-LR updates
    dd_sd = load_safetensors(str(args.b4a_ckpt / b4a_cfg["depth_decoder_file"]), device="cpu")
    depth_decoder = full_omni.model.depth_decoder
    depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_sd.items()}, strict=True)
    depth_decoder.to(device=dev, dtype=torch.float32)
    for p in depth_decoder.parameters():
        p.requires_grad_(True)

    schema_check = verify_depth_decoder_stock_schema(depth_decoder)
    assert schema_check["passed"], f"DepthDecoder schema check failed: {schema_check}"

    lm_params: List[nn.Parameter] = []
    for lmap in lora_wrapper.loras.values():
        for lora in lmap.values():
            lm_params.extend([lora.lora_a, lora.lora_b])
    dd_decay, dd_nodecay = [], []
    for n, p in depth_decoder.named_parameters():
        if p.ndim >= 2 and "embedding" not in n:
            dd_decay.append(p)
        else:
            dd_nodecay.append(p)

    lm_param_cnt = sum(p.numel() for p in lm_params)
    dd_param_cnt = schema_check["total_params"]
    print(
        f"[V11-B4b] Trainable params: LM_LoRA={lm_param_cnt:,} (lr={args.lm_lr}) | "
        f"Full_DepthDecoder={dd_param_cnt:,} (lr={args.depth_lr}) | audio_w={args.audio_loss_weight}",
        flush=True,
    )

    optimizer = torch.optim.AdamW([
        {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
        {"params": dd_decay, "lr": args.depth_lr, "weight_decay": args.weight_decay, "name": "dd_decay"},
        {"params": dd_nodecay, "lr": args.depth_lr, "weight_decay": 0.0, "name": "dd_nodecay"},
    ])
    all_trainable = lm_params + dd_decay + dd_nodecay
    builder = InterleavedPromptBuilder(processor, full_omni.config)

    val_logs: List[Dict[str, Any]] = []
    val0 = evaluate_b4b_val(
        full_omni,
        lora_wrapper,
        builder,
        val_rows,
        enc_cache,
        codec_cache,
        dev,
        dtype,
        audio_loss_weight=args.audio_loss_weight,
        eos_frame_weight=args.eos_frame_weight,
        cb0_weight=args.cb0_weight,
    )
    val_logs.append({"step": 0, **val0})
    print(f"[V11-B4b] step=0 (V11-B4a/best) {json.dumps(val0)}", flush=True)

    best_val = float(val0["val_combined_loss"])
    best_step = 0
    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    total_needed = args.steps * args.grad_accum
    schedule: List[Dict[str, Any]] = []
    rng_sched = random.Random(args.seed + 77)
    while len(schedule) < total_needed:
        ep = list(train_rows)
        rng_sched.shuffle(ep)
        schedule.extend(ep)
    schedule = schedule[:total_needed]

    def _lr_scale(step_idx: int) -> float:
        if step_idx <= args.warmup_steps:
            return float(step_idx) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    win_tot, win_txt, win_th, win_aud, win_c0, win_c1 = [], [], [], [], [], []
    train_logs: List[Dict[str, Any]] = []

    lora_wrapper.train()
    depth_decoder.train()
    for step in range(1, args.steps + 1):
        scale = _lr_scale(step)
        for pg in optimizer.param_groups:
            base_lr = args.lm_lr if pg["name"] == "lm_lora" else args.depth_lr
            pg["lr"] = base_lr * scale

        optimizer.zero_grad(set_to_none=True)
        step_tot, step_txt = 0.0, 0.0
        s_th, s_aud, s_c0, s_c1 = [], [], [], []

        for g in range(args.grad_accum):
            row = schedule[(step - 1) * args.grad_accum + g]
            res = compute_v11b4b_loss(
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
            )
            (res["loss"] / float(args.grad_accum)).backward()
            step_tot += float(res["loss"].detach().item()) / float(args.grad_accum)
            step_txt += res["text_loss"] / float(args.grad_accum)
            if res["think_asr_loss"] is not None:
                s_th.append(res["think_asr_loss"])
            if res["audio_loss"] is not None:
                s_aud.append(res["audio_loss"])
                s_c0.append(res["audio_cb0_loss"])
                s_c1.append(res["audio_cb1_11_loss"])

        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        optimizer.step()

        win_tot.append(step_tot)
        win_txt.append(step_txt)
        if s_th:
            win_th.append(sum(s_th) / len(s_th))
        if s_aud:
            win_aud.append(sum(s_aud) / len(s_aud))
            win_c0.append(sum(s_c0) / len(s_c0))
            win_c1.append(sum(s_c1) / len(s_c1))

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            el = time.perf_counter() - t0
            m_tot = sum(win_tot) / len(win_tot)
            m_txt = sum(win_txt) / len(win_txt)
            m_th = sum(win_th) / len(win_th) if win_th else 0.0
            m_aud = sum(win_aud) / len(win_aud) if win_aud else 0.0
            m_c0 = sum(win_c0) / len(win_c0) if win_c0 else 0.0
            m_c1 = sum(win_c1) / len(win_c1) if win_c1 else 0.0
            eff_r = round((args.audio_loss_weight * m_aud) / max(m_txt, 1e-4), 2) if m_aud > 0 else 0.0
            rec = {
                "step": step,
                "train_total_loss": round(m_tot, 4),
                "train_text_loss": round(m_txt, 4),
                "train_think_asr_loss": round(m_th, 4),
                "train_audio_loss": round(m_aud, 4),
                "train_cb0_loss": round(m_c0, 4),
                "train_cb1_11_loss": round(m_c1, 4),
                "eff_audio_to_text_ratio": eff_r,
                "grad_norm": round(gnorm, 4),
                "elapsed_sec": round(el, 1),
            }
            train_logs.append(rec)
            print(
                f"[V11-B4b] step={step}/{args.steps} tot={m_tot:.4f} txt={m_txt:.4f} think_asr={m_th:.4f} "
                f"aud={m_aud:.4f}(cb0={m_c0:.3f},cb1-11={m_c1:.3f}) a/t={eff_r:.2f} gnorm={gnorm:.3f} ({el:.1f}s)",
                flush=True,
            )
            win_tot.clear()
            win_txt.clear()
            win_th.clear()
            win_aud.clear()
            win_c0.clear()
            win_c1.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_b4b_val(
                full_omni,
                lora_wrapper,
                builder,
                val_rows,
                enc_cache,
                codec_cache,
                dev,
                dtype,
                audio_loss_weight=args.audio_loss_weight,
                eos_frame_weight=args.eos_frame_weight,
                cb0_weight=args.cb0_weight,
            )
            val_logs.append({"step": step, **vm})
            print(f"[V11-B4b] EVAL step={step} {json.dumps(vm)}", flush=True)
            if float(vm["val_combined_loss"]) < best_val:
                best_val = float(vm["val_combined_loss"])
                best_step = step
                save_b4b_checkpoint(
                    out_dir / "best",
                    lora_wrapper,
                    depth_decoder,
                    b4a_ckpt=args.b4a_ckpt,
                    step=step,
                    metrics=vm,
                    schema_check=schema_check,
                    lm_param_cnt=lm_param_cnt,
                    args_dict=args_dict,
                )
            lora_wrapper.train()
            depth_decoder.train()

        if dev == "mps" and step % 50 == 0 and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    save_b4b_checkpoint(
        out_dir / "final",
        lora_wrapper,
        depth_decoder,
        b4a_ckpt=args.b4a_ckpt,
        step=args.steps,
        metrics=val_logs[-1],
        schema_check=schema_check,
        lm_param_cnt=lm_param_cnt,
        args_dict=args_dict,
    )
    if best_step == 0:
        save_b4b_checkpoint(
            out_dir / "best",
            lora_wrapper,
            depth_decoder,
            b4a_ckpt=args.b4a_ckpt,
            step=args.steps,
            metrics=val_logs[-1],
            schema_check=schema_check,
            lm_param_cnt=lm_param_cnt,
            args_dict=args_dict,
        )
        best_step = args.steps

    summary = {
        "arm": "v11_b4b",
        "best_step": best_step,
        "best_val_combined_loss": best_val,
        "lm_trainable_params": lm_param_cnt,
        "depth_decoder_params": dd_param_cnt,
        "total_trainable_params": lm_param_cnt + dd_param_cnt,
        "human_bridge_count": len(bridge_rows),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "val_logs": val_logs,
        "train_logs": train_logs,
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[V11-B4b] DONE in {summary['elapsed_sec']}s | best_step={best_step} "
        f"best_val={best_val:.4f} | out={out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
