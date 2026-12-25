#!/usr/bin/env python3
"""Stage 4a (`V11-B4a`): Freeze LM completely, unfreeze FULL DepthDecoder (all 83.9M params incl. 24.8M depth_embeddings).

Zero new TTS synthesis: directly reuses the cached 3.12h zero-leakage dataset from
`artifacts/lfm3_duplex/stage1b_scaled_v11/dataset/` and warm-starts from `V11-B3/best`
(locking `E09 ASR = 0.1875`, `OOD QA 6/7`, `Text QA 7/7` mathematically at 0 LM gradient).

Fast mathematically-exact latent precomputation:
  - Runs ONE no-grad pass of frozen `V11-B3/best` LM over all 1,234 train + 32 val audio clips
    to cache exact preceding hidden states `latents [N_frames, 2048]` (bf16) and target 12-codebook
    frames `codes [N_frames, 12]` (int16).
  - Trains all 64 tensors (83,898,560 params) of `DepthDecoder` in `fp32` with full `audio_loss_weight=1.0`,
    `cb0_weight=1.5`, cosine LR, and periodic locked-val evaluation.
  - Exports ONLY lightweight `depth_decoder.safetensors` (bf16, ~160 MB) + `stage1b_v4_config.json`
    referencing `V11-B3/best` LM LoRA (never copies `model.safetensors`).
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
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from eval_stage1b_interleaved import apply_stage1b_checkpoint
from train_stage1b_interleaved import InterleavedPromptBuilder, MODEL_DIR, _sha256_file
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_B3_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "ckpt_v11_b3" / "best"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4"


@torch.no_grad()
def precompute_frozen_lm_latents(
    full_omni: Any,
    builder: InterleavedPromptBuilder,
    rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    label: str = "train",
) -> List[Dict[str, Any]]:
    """Run frozen LM once to collect exact `(latents [F, 2048] bf16, codes [F, 12] int16)` per audio clip."""
    embed_layer = full_omni.language_model.embed_tokens
    audio_rows = [r for r in rows if r.get("asst_codec_id")]
    t0 = time.perf_counter()
    items: List[Dict[str, Any]] = []

    for idx, row in enumerate(audio_rows, 1):
        n_audio_in = 0
        enc_768: Optional[torch.Tensor] = None
        if row.get("clip_id"):
            enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
            n_audio_in = int(enc_768.shape[0])

        asst_frames = codec_cache[str(row["asst_codec_id"])]
        input_ids_list, _, audio_in_start, audio_out_codes = builder.build_example(
            row, n_audio_in=n_audio_in, asst_frames=asst_frames
        )
        assert audio_out_codes is not None and int(audio_out_codes.shape[0]) > 0

        ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
        inputs_embeds = embed_layer(ids_t).clone()
        if enc_768 is not None and audio_in_start is not None:
            audio_in_embeds = full_omni.model.audio_projector(enc_768).to(dtype=inputs_embeds.dtype)
            inputs_embeds[0, audio_in_start : audio_in_start + n_audio_in] = audio_in_embeds
        codes_dev = audio_out_codes.to(device=device)
        audio_out_embeds = full_omni.model.get_audio_out_embeds(codes_dev).to(dtype=inputs_embeds.dtype)
        out_pos = (ids_t[0] == builder.audio_out_token_id).nonzero(as_tuple=False).squeeze(-1)
        inputs_embeds[0, out_pos] = audio_out_embeds

        attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
        pos_ids = torch.arange(inputs_embeds.shape[1], device=device, dtype=torch.long).unsqueeze(0)
        lm_out = full_omni.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=False,
        )
        hidden = lm_out.last_hidden_state  # [1, L, 2048]
        latents = hidden[0, out_pos - 1].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        items.append({
            "id": str(row["id"]),
            "task": str(row["task"]),
            "latents": latents,
            "codes": audio_out_codes.to(device="cpu", dtype=torch.int16).contiguous(),
        })
        if idx % 200 == 0 or idx == len(audio_rows):
            print(
                f"  [Precompute:{label}] {idx}/{len(audio_rows)} clips ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    total_frames = sum(int(x["codes"].shape[0]) for x in items)
    mem_mb = sum(x["latents"].numel() * 2 + x["codes"].numel() * 2 for x in items) / (1024.0 * 1024.0)
    print(
        f"[Precompute:{label}] Done: {len(items)} clips, {total_frames:,} frames, {mem_mb:.1f} MB CPU RAM "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return items


def depth_decoder_batch_loss(
    depth_decoder: nn.Module,
    latents_f32: torch.Tensor,
    codes_long: torch.Tensor,
    *,
    num_codebooks: int = 12,
    audio_eos_code: int = 2016,
    cb0_weight: float = 1.5,
    eos_frame_weight: float = 1.0,
    rng_gen: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, float, float, float]:
    """Exact MaskGIT 12-codebook loss on DepthDecoder (fp32)."""
    device = latents_f32.device
    n_frames = int(codes_long.shape[0])
    if rng_gen is not None:
        ratio = torch.rand((n_frames, 1), generator=rng_gen).to(device=device)
        masked = torch.rand((n_frames, num_codebooks), generator=rng_gen).to(device=device) < ratio
    else:
        ratio = torch.rand((n_frames, 1), device=device)
        masked = torch.rand((n_frames, num_codebooks), device=device) < ratio
    masked |= ~masked.any(-1, keepdim=True)
    is_eos_row = (codes_long == audio_eos_code).all(-1, keepdim=True)
    masked |= is_eos_row

    dd_logits = depth_decoder(latents_f32, codes_long, masked)  # [N_frames, 12, 2017]
    per_cb_loss = F.cross_entropy(dd_logits.transpose(1, 2).float(), codes_long, reduction="none")

    cb_w = torch.ones((1, num_codebooks), device=device, dtype=torch.float32)
    cb_w[0, 0] = float(cb0_weight)
    eos_w = torch.where(is_eos_row, float(eos_frame_weight), 1.0)
    weights = masked.float() * cb_w * eos_w
    loss = (per_cb_loss * weights).sum() / weights.sum().clamp_min(1.0)

    m_f = masked.float()
    cb0_val = float((per_cb_loss[:, 0].detach() * m_f[:, 0]).sum().item() / m_f[:, 0].sum().clamp_min(1.0).item())
    cb1_val = float((per_cb_loss[:, 1:].detach() * m_f[:, 1:]).sum().item() / m_f[:, 1:].sum().clamp_min(1.0).item())
    return loss, float(loss.detach().item()), cb0_val, cb1_val


@torch.no_grad()
def evaluate_b4a_val(
    depth_decoder: nn.Module,
    val_items: Sequence[Dict[str, Any]],
    device: str,
    *,
    cb0_weight: float,
    eos_frame_weight: float,
) -> Dict[str, float]:
    depth_decoder.eval()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(987654321)

    sqa_a, sqa_cb0, sqa_cb1 = [], [], []
    tts_a, tts_cb0, tts_cb1 = [], [], []
    for item in val_items:
        lat = item["latents"].to(device=device, dtype=torch.float32)
        cod = item["codes"].to(device=device, dtype=torch.long)
        _, al, c0, c1 = depth_decoder_batch_loss(
            depth_decoder, lat, cod, cb0_weight=cb0_weight, eos_frame_weight=eos_frame_weight, rng_gen=gen
        )
        if item["task"] == "speech_qa_interleaved":
            sqa_a.append(al)
            sqa_cb0.append(c0)
            sqa_cb1.append(c1)
        else:
            tts_a.append(al)
            tts_cb0.append(c0)
            tts_cb1.append(c1)

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_sqa, m_tts = _m(sqa_a), _m(tts_a)
    return {
        "val_sqa_audio_loss": m_sqa,
        "val_sqa_cb0_loss": _m(sqa_cb0),
        "val_sqa_cb1_11_loss": _m(sqa_cb1),
        "val_tts_audio_loss": m_tts,
        "val_tts_cb0_loss": _m(tts_cb0),
        "val_tts_cb1_11_loss": _m(tts_cb1),
        "val_combined_audio_loss": round(0.60 * m_sqa + 0.40 * m_tts, 4),
    }


def verify_depth_decoder_stock_schema(depth_decoder: nn.Module) -> Dict[str, Any]:
    """Verify every single tensor of full `depth_decoder` matches stock `model.safetensors` 1:1."""
    base_st = MODEL_DIR / "model.safetensors"
    with safe_open(str(base_st), framework="pt", device="cpu") as f:
        stock_dd = {
            k[len("model.depth_decoder.") :]: (tuple(f.get_slice(k).get_shape()), str(f.get_slice(k).get_dtype()))
            for k in f.keys()
            if k.startswith("model.depth_decoder.")
        }
    sd = depth_decoder.state_dict()
    mismatches: List[str] = []
    if set(sd.keys()) != set(stock_dd.keys()):
        mismatches.append(f"Key diff: extra={sorted(set(sd)-set(stock_dd))}, missing={sorted(set(stock_dd)-set(sd))}")
    for k, v in sd.items():
        if k in stock_dd and tuple(v.shape) != stock_dd[k][0]:
            mismatches.append(f"Shape mismatch on {k}: {tuple(v.shape)} vs {stock_dd[k][0]}")
    return {
        "passed": len(mismatches) == 0,
        "num_tensors": len(sd),
        "total_params": sum(int(v.numel()) for v in sd.values()),
        "mismatches": mismatches,
    }


def save_b4a_checkpoint(
    out_dir: Path,
    depth_decoder: nn.Module,
    *,
    b3_ckpt: Path,
    step: int,
    metrics: Dict[str, Any],
    schema_check: Dict[str, Any],
    args_dict: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dd_tensors = {
        k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        for k, v in depth_decoder.state_dict().items()
    }
    dd_path = out_dir / "depth_decoder.safetensors"
    save_safetensors(dd_tensors, str(dd_path))

    cfg = {
        "format": "lfm3-stage1b-decoupled-v4",
        "arm": "v11_b4a",
        "base_model": str(MODEL_DIR),
        "lm_lora_source_ckpt": str(b3_ckpt),
        "lm_adapter_file": None,  # reuses lm_lora_source_ckpt's LM LoRA weights (0 LM drift!)
        "depth_decoder_file": "depth_decoder.safetensors",
        "depth_decoder_sha256": _sha256_file(dd_path),
        "depth_decoder_size_mb": round(dd_path.stat().st_size / (1024.0 * 1024.0), 2),
        "depth_decoder_params": schema_check["total_params"],
        "depth_decoder_tensors": schema_check["num_tensors"],
        "depth_decoder_schema_verified": schema_check["passed"],
        "think_bridge": True,
        "step": int(step),
        "val_metrics": metrics,
        "train_args": args_dict,
    }
    (out_dir / "stage1b_v4_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4a (V11-B4a): Frozen LM + Full Unfrozen DepthDecoder.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--b3-ckpt", type=Path, default=DEFAULT_B3_CKPT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-clips", type=int, default=4)
    parser.add_argument("--depth-lr", type=float, default=3.5e-4)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--eos-frame-weight", type=float, default=1.2)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true", help="2-step smoke test mode")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1

    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / f"ckpt_v11_b4a{'_smoke' if args.smoke else ''}")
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
    if args.smoke:
        # In smoke test, precompute only 16 train + 8 val audio clips for instant verification
        train_rows = [r for r in train_rows if r.get("asst_codec_id")][:16]
        val_rows = [r for r in val_rows if r.get("asst_codec_id")][:8]

    enc_cache: Dict[str, torch.Tensor] = torch.load(
        args.dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True
    )
    codec_cache: Dict[str, torch.Tensor] = torch.load(
        args.dataset_dir / "asst_codec_cache.pt", map_location="cpu", weights_only=True
    )

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    for p in full_omni.parameters():
        p.requires_grad_(False)

    builder = InterleavedPromptBuilder(processor, full_omni.config)

    # Merge V11-B3/best (both LM LoRA + DepthDecoder LoRA), precompute frozen LM latents once,
    # then extract standalone merged `depth_decoder` for full fp32 fine-tuning!
    with apply_stage1b_checkpoint(full_omni, args.b3_ckpt, dev) as (_, lora_wrapper):
        train_items = precompute_frozen_lm_latents(
            full_omni, builder, train_rows, enc_cache, codec_cache, dev, dtype, label="train"
        )
        val_items = precompute_frozen_lm_latents(
            full_omni, builder, val_rows, enc_cache, codec_cache, dev, dtype, label="val"
        )
        # Clone exact merged V11-B3 DepthDecoder weights before context exit unwraps LoRA
        init_dd_sd = {}
        for k, v in full_omni.model.depth_decoder.state_dict().items():
            # Clean `.base.` keys produced by MergeableLoRALinear wrapper -> canonical stock key
            if ".lora_a" in k or ".lora_b" in k:
                continue
            clean_k = k.replace(".base.weight", ".weight").replace(".base.bias", ".bias")
            init_dd_sd[clean_k] = v.detach().clone()

    # Now `full_omni.model.depth_decoder` is unwrapped back to raw canonical `nn.Linear`s;
    # load the merged V11-B3 DepthDecoder weights and drop LM from GPU memory to maximize speed!
    depth_decoder = full_omni.model.depth_decoder
    depth_decoder.load_state_dict(init_dd_sd, strict=True)
    schema_check = verify_depth_decoder_stock_schema(depth_decoder)
    assert schema_check["passed"], f"DepthDecoder schema check failed: {schema_check}"
    print(
        f"[V11-B4a] Full DepthDecoder verified 1:1 with stock safetensors: "
        f"{schema_check['num_tensors']} tensors, {schema_check['total_params']:,} trainable params (100% unfrozen!)",
        flush=True,
    )

    # Detach depth_decoder cleanly & free 2B LM memory during Stage 4a!
    del full_omni
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    depth_decoder = depth_decoder.to(device=dev, dtype=torch.float32)
    for p in depth_decoder.parameters():
        p.requires_grad_(True)

    # Separate weight decay: apply decay to 2D weights, no decay on norms/biases/mask_embedding
    decay_params, no_decay_params = [], []
    for n, p in depth_decoder.named_parameters():
        if p.ndim >= 2 and "embedding" not in n:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": decay_params, "lr": args.depth_lr, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "lr": args.depth_lr, "weight_decay": 0.0},
    ])
    all_params = decay_params + no_decay_params

    val_logs: List[Dict[str, Any]] = []
    val0 = evaluate_b4a_val(
        depth_decoder, val_items, dev, cb0_weight=args.cb0_weight, eos_frame_weight=args.eos_frame_weight
    )
    val_logs.append({"step": 0, **val0})
    print(f"[V11-B4a] step=0 (exact V11-B3/best) {json.dumps(val0)}", flush=True)

    best_val = float(val0["val_combined_audio_loss"])
    best_step = 0
    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    # Build deterministic clip schedule
    total_clips_needed = args.steps * args.batch_clips
    schedule: List[Dict[str, Any]] = []
    rng_sched = random.Random(args.seed + 77)
    while len(schedule) < total_clips_needed:
        ep = list(train_items)
        rng_sched.shuffle(ep)
        schedule.extend(ep)
    schedule = schedule[:total_clips_needed]

    def _lr_scale(step_idx: int) -> float:
        if step_idx <= args.warmup_steps:
            return float(step_idx) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    win_a, win_c0, win_c1 = [], [], []
    train_logs: List[Dict[str, Any]] = []
    t_train = time.perf_counter()

    depth_decoder.train()
    for step in range(1, args.steps + 1):
        lr_now = args.depth_lr * _lr_scale(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        batch = schedule[(step - 1) * args.batch_clips : step * args.batch_clips]
        lat_cat = torch.cat([x["latents"] for x in batch], dim=0).to(device=dev, dtype=torch.float32)
        cod_cat = torch.cat([x["codes"] for x in batch], dim=0).to(device=dev, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)
        loss, al, c0, c1 = depth_decoder_batch_loss(
            depth_decoder,
            lat_cat,
            cod_cat,
            cb0_weight=args.cb0_weight,
            eos_frame_weight=args.eos_frame_weight,
        )
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
        optimizer.step()

        win_a.append(al)
        win_c0.append(c0)
        win_c1.append(c1)

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            el = time.perf_counter() - t_train
            rec = {
                "step": step,
                "train_audio_loss": round(sum(win_a) / len(win_a), 4),
                "train_cb0_loss": round(sum(win_c0) / len(win_c0), 4),
                "train_cb1_11_loss": round(sum(win_c1) / len(win_c1), 4),
                "grad_norm": round(gnorm, 4),
                "lr": round(lr_now, 7),
                "train_elapsed_sec": round(el, 1),
            }
            train_logs.append(rec)
            print(
                f"[V11-B4a] step={step}/{args.steps} aud={rec['train_audio_loss']:.4f} "
                f"(cb0={rec['train_cb0_loss']:.3f}, cb1-11={rec['train_cb1_11_loss']:.3f}) "
                f"gnorm={gnorm:.3f} lr={lr_now:.2e} ({el:.1f}s)",
                flush=True,
            )
            win_a.clear()
            win_c0.clear()
            win_c1.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_b4a_val(
                depth_decoder, val_items, dev, cb0_weight=args.cb0_weight, eos_frame_weight=args.eos_frame_weight
            )
            val_logs.append({"step": step, **vm})
            print(f"[V11-B4a] EVAL step={step} {json.dumps(vm)}", flush=True)
            if float(vm["val_combined_audio_loss"]) < best_val:
                best_val = float(vm["val_combined_audio_loss"])
                best_step = step
                save_b4a_checkpoint(
                    out_dir / "best",
                    depth_decoder,
                    b3_ckpt=args.b3_ckpt,
                    step=step,
                    metrics=vm,
                    schema_check=schema_check,
                    args_dict=args_dict,
                )
            depth_decoder.train()

    save_b4a_checkpoint(
        out_dir / "final",
        depth_decoder,
        b3_ckpt=args.b3_ckpt,
        step=args.steps,
        metrics=val_logs[-1],
        schema_check=schema_check,
        args_dict=args_dict,
    )
    if best_step == 0:
        save_b4a_checkpoint(
            out_dir / "best",
            depth_decoder,
            b3_ckpt=args.b3_ckpt,
            step=args.steps,
            metrics=val_logs[-1],
            schema_check=schema_check,
            args_dict=args_dict,
        )
        best_step = args.steps

    summary = {
        "arm": "v11_b4a",
        "best_step": best_step,
        "best_val_combined_audio_loss": best_val,
        "depth_decoder_params": schema_check["total_params"],
        "depth_decoder_tensors": schema_check["num_tensors"],
        "schema_check": schema_check,
        "train_clips": len(train_items),
        "val_clips": len(val_items),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "train_only_elapsed_sec": round(time.perf_counter() - t_train, 2),
        "val_logs": val_logs,
        "train_logs": train_logs,
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[V11-B4a] DONE in {summary['total_elapsed_sec']}s (train={summary['train_only_elapsed_sec']}s) | "
        f"best_step={best_step} best_val_audio={best_val:.4f} | out={out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
