#!/usr/bin/env python3
"""Stage 15b (`V15b`): 480-Step Entity+Intent 5-7 Token `<think>` Polish from `ckpt_v15/best`.

Zero new Magpie TTS calls! Replaces V15's heuristic `Head-4+Tail-4` keywords with Frozen-Stock
extracted Entity+Intent 5-7 token keywords (`entity_keywords.json`), keeping:
  - Warm-start from `ckpt_v15/best` (already at `All-10 QA 0.2016`, `Human-3 0.1111`, `TTS 0.1596`, `E02` fixed!)
  - 100% FROZEN `AudioProjector` (`5.77M`) + boosted `asr_base_minimax=11%` (`22%` total ASR) to keep `E09 <= 0.1875`
  - `eos_frame_weight=0.50`, `base_sqa=15%`, `text_qa=15%`, Frozen-Stock KL (`sqa_kl_alpha=0.55`),
    causal 14/16-slot Listener OPF + Speaker OPF (0 runtime params)
  - Gentle polish (`480` joint steps at `lm_lr=2.5e-5`, `depth_lr=1.8e-5`) + `120`-step frozen-LM
    `DepthDecoder` anneal (`anneal_depth_lr=1.8e-5`) to lock in V15's 0.16-0.20 clarity.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from safetensors.torch import load_file as load_safetensors
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from duplex_jepa_opf import DuplexOpfConfig, ListenerCrossModalOPFHead, SpeakerTemporalOPFHead
from train_stage1b_interleaved import MODEL_DIR
from train_stage1b_v11_b4a import verify_depth_decoder_stock_schema
from train_v13a_listener import verify_audio_projector_stock_schema
from train_v13b_voice import save_v13b_checkpoint
from train_v14b_kl_joint import DEFAULT_BASE_DATASET, DEFAULT_V13_DATASET, DEFAULT_V14_DATASET, load_v14b_datasets
from train_v15_short_think import (
    ShortThinkPromptBuilder,
    audit_v15_opf,
    compute_v15_loss,
    evaluate_v15_val,
)
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype
from v15_short_think_keywords import extract_short_think_keywords, summarize_token_lengths

DEFAULT_WARM_START = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15_short_think" / "ckpt_v15" / "best"
DEFAULT_KW_JSON = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15b_entity_think" / "entity_keywords.json"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15b_entity_think" / "ckpt_v15b"

V15B_POOL_WEIGHTS: Dict[str, float] = {
    "v14_open_sqa": 0.27,
    "base_sqa": 0.15,
    "v14_open_tts": 0.09,
    "base_tts": 0.08,
    "asr_base_minimax": 0.11,   # nudged 0.09 -> 0.11 to pull E09 back to <= 0.1875!
    "asr_mm": 0.06,
    "asr_human": 0.05,          # 22% total balanced speech_asr
    "text_qa_open": 0.09,
    "text_qa_base": 0.06,       # 15% total pure-text QA
    "human_short_think_bridge": 0.04,
}


def prepare_v15b_datasets(
    v14_dataset_dir: Path,
    v13_dataset_dir: Path,
    base_dataset_dir: Path,
    kw_json_path: Path,
    tokenizer: Any,
    seed: int,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, Any]],
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    Dict[str, Any],
]:
    kw_payload = json.loads(kw_json_path.read_text(encoding="utf-8"))
    kw_map: Dict[str, Dict[str, Any]] = kw_payload["keywords"]

    raw_pools, raw_val, enc_cache, codec_cache, _ = load_v14b_datasets(
        v14_dataset_dir, v13_dataset_dir, base_dataset_dir, seed
    )

    def _lookup_kw(u_text: str) -> Tuple[str, List[int]]:
        rec = kw_map.get(u_text)
        if rec is not None and rec.get("token_ids"):
            return str(rec["keyword"]), [int(x) for x in rec["token_ids"]]
        return extract_short_think_keywords(u_text, tokenizer, min_tokens=4, max_tokens=8)

    pools: Dict[str, List[Dict[str, Any]]] = {}
    think_stats: Dict[str, Any] = {}
    for k, rows in raw_pools.items():
        if k in ("v14_open_sqa", "base_sqa"):
            new_rows, lens = [], []
            for r in rows:
                nr = dict(r)
                nr["task"] = "speech_qa_short_think"
                kw_txt, kw_ids = _lookup_kw(str(nr["user_text"]))
                nr["short_think_text"] = kw_txt
                nr["short_think_ids"] = kw_ids
                lens.append(len(kw_ids))
                new_rows.append(nr)
            pools[k] = new_rows
            think_stats[k] = summarize_token_lengths(lens)
        elif k == "human_nothink_mixed_bridge":
            new_rows, lens = [], []
            for r in rows:
                nr = dict(r)
                nr["task"] = "human_short_think_bridge"
                kw_txt, kw_ids = _lookup_kw(str(nr["user_text"]))
                nr["short_think_text"] = kw_txt
                nr["short_think_ids"] = kw_ids
                lens.append(len(kw_ids))
                new_rows.append(nr)
            pools["human_short_think_bridge"] = new_rows
            think_stats["human_short_think_bridge"] = summarize_token_lengths(lens)
        else:
            pools[k] = rows

    val_rows: List[Dict[str, Any]] = []
    val_lens: List[int] = []
    for r in raw_val:
        nr = dict(r)
        if nr["task"] == "speech_qa_nothink":
            nr["task"] = "speech_qa_short_think"
            kw_txt, kw_ids = _lookup_kw(str(nr["user_text"]))
            nr["short_think_text"] = kw_txt
            nr["short_think_ids"] = kw_ids
            val_lens.append(len(kw_ids))
        val_rows.append(nr)
    think_stats["val_sqa"] = summarize_token_lengths(val_lens)

    all_lens = [
        len(r["short_think_ids"])
        for k in ("v14_open_sqa", "base_sqa", "human_short_think_bridge")
        for r in pools[k]
    ]
    think_stats["all_train_entity_think"] = summarize_token_lengths(all_lens)

    stats = {
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "val_total": len(val_rows),
        "sampling_weights": V15B_POOL_WEIGHTS,
        "entity_think_token_stats": think_stats,
        "kw_fallback_pct": kw_payload.get("fallback_pct"),
    }
    return pools, val_rows, enc_cache, codec_cache, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 15b (V15b): 480-Step Entity+Intent <think> Polish.")
    parser.add_argument("--warm-start", type=Path, default=DEFAULT_WARM_START)
    parser.add_argument("--kw-json", type=Path, default=DEFAULT_KW_JSON)
    parser.add_argument("--v14-dataset-dir", type=Path, default=DEFAULT_V14_DATASET)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--anneal-depth-steps", type=int, default=120)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lr", type=float, default=2.5e-5)
    parser.add_argument("--depth-lr", type=float, default=1.8e-5)
    parser.add_argument("--anneal-depth-lr", type=float, default=1.8e-5)
    parser.add_argument("--opf-lr", type=float, default=1.0e-4)
    parser.add_argument("--audio-loss-weight", type=float, default=0.80)
    parser.add_argument("--eos-frame-weight", type=float, default=0.50)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--sqa-kl-alpha", type=float, default=0.55)
    parser.add_argument("--lam-listener-opf", type=float, default=0.30)
    parser.add_argument("--lam-speaker-opf", type=float, default=0.10)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=160)
    parser.add_argument("--log-every", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20270121)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.anneal_depth_steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1
        args.out_dir = args.out_dir.parent / "ckpt_v15b_smoke"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    ws_cfg = json.loads((args.warm_start / "v13_config.json").read_text(encoding="utf-8"))
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    builder = ShortThinkPromptBuilder(processor, full_omni.config)
    pools, val_rows, enc_cache, codec_cache, data_stats = prepare_v15b_datasets(
        args.v14_dataset_dir, args.v13_dataset_dir, args.base_dataset_dir, args.kw_json, processor.tokenizer, args.seed
    )
    print(f"[V15b] Datasets & entity-think stats: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    # Load V15 LM LoRA
    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(ws_cfg["lm_lora_rank"]),
        alpha=float(ws_cfg["lm_lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    lm_sd = load_safetensors(str(args.warm_start / ws_cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    # Load & FREEZE AudioProjector
    ap_tuned = bool(ws_cfg.get("audio_projector_file"))
    ap_schema: Optional[Dict[str, Any]] = None
    if ap_tuned:
        ap_sd = load_safetensors(str(args.warm_start / ws_cfg["audio_projector_file"]), device="cpu")
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=dev, dtype=dtype) for k, v in ap_sd.items()}, strict=True
        )
        full_omni.model.audio_projector.eval()
        ap_schema = verify_audio_projector_stock_schema(full_omni.model.audio_projector)
        assert ap_schema["passed"]

    # Load V15 full 83.90M DepthDecoder in fp32 master weights
    dd_sd = load_safetensors(str(args.warm_start / ws_cfg["depth_decoder_file"]), device="cpu")
    depth_decoder = full_omni.model.depth_decoder
    depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_sd.items()}, strict=True)
    depth_decoder.to(device=dev, dtype=torch.float32)
    for p in depth_decoder.parameters():
        p.requires_grad_(True)
    dd_schema = verify_depth_decoder_stock_schema(depth_decoder)
    assert dd_schema["passed"]

    # Warm-start Listener + Speaker OPF from V15
    d_model = int(full_omni.config.text_config.hidden_size)
    opf_cfg = DuplexOpfConfig(
        state_dim=d_model, num_factors=args.opf_k, factor_dim=d_model // args.opf_k,
        tap_layer_idx=args.tap_layer_idx, qr_retraction_frequency=10,
        decorrelation_weight=0.15, bank_size=128, seed=args.seed,
    )
    listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    speaker_opf = SpeakerTemporalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    if (args.warm_start / "jepa_opf_heads.pt").is_file():
        sh = torch.load(args.warm_start / "jepa_opf_heads.pt", map_location="cpu", weights_only=True)
        listener_opf.load_state_dict(sh["listener_opf"], strict=True)
        speaker_opf.load_state_dict(sh["speaker_opf"], strict=True)

    text_tgt_cache = torch.load(
        args.v13_dataset_dir / "stock_text_targets_v13a_L18_L24.pt", map_location="cpu", weights_only=True
    )

    lm_params = [p for p in lora_wrapper.parameters() if p.requires_grad]
    dd_params = [p for p in depth_decoder.parameters() if p.requires_grad]
    opf_params = [p for p in listener_opf.parameters() if p.requires_grad] + [p for p in speaker_opf.parameters() if p.requires_grad]
    lm_param_cnt = sum(p.numel() for p in lm_params)

    optimizer = torch.optim.AdamW([
        {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
        {"params": dd_params, "lr": args.depth_lr, "weight_decay": args.weight_decay, "name": "depth_decoder"},
        {"params": opf_params, "lr": args.opf_lr, "weight_decay": 0.0, "name": "opf"},
    ])
    all_trainable = lm_params + dd_params + opf_params

    def _lr_scale(step: int, total: int, warmup: int) -> float:
        if step <= warmup:
            return float(step) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    val_eval_rows = val_rows[:12] if args.smoke else val_rows
    val0 = evaluate_v15_val(
        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
        audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
        kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
        listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
        lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
    )
    print(f"[V15b] step=0 val={json.dumps(val0, ensure_ascii=False)}", flush=True)
    best_val = float(val0["val_combined_loss"])
    best_step = 0
    best_metrics = dict(val0)

    pool_names = list(V15B_POOL_WEIGHTS.keys())
    pool_probs = [V15B_POOL_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + 53)

    def _next_row(subset_names: Optional[List[str]] = None) -> Dict[str, Any]:
        pname = rng.choices(pool_names, weights=pool_probs, k=1)[0] if subset_names is None else rng.choice(subset_names)
        arr = pools[pname]
        idx = pool_cursors[pname]
        if idx >= len(arr):
            rng.shuffle(arr)
            idx = 0
        row = arr[idx]
        pool_cursors[pname] = idx + 1
        return row

    def _save_v15b(sub_dir: Path, step_i: int, ann_i: int, vm: Dict[str, Any], opf_aud: Dict[str, Any]) -> None:
        save_v13b_checkpoint(
            sub_dir, lora_wrapper,
            full_omni.model.audio_projector if ap_tuned else None,
            depth_decoder, listener_opf, speaker_opf,
            v13a_ckpt=args.warm_start, dd_init_ckpt=args.warm_start,
            step=step_i, anneal_steps=ann_i, metrics=vm, ap_schema=ap_schema, dd_schema=dd_schema,
            lm_param_cnt=lm_param_cnt, opf_audit=opf_aud,
            args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )
        cfg_p = sub_dir / "v13_config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["arm"] = "v15b_entity_think_voice"
        cfg["think_bridge"] = True
        cfg["short_think_mode"] = True
        cfg["entity_think_token_stats"] = data_stats["entity_think_token_stats"]
        cfg_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    history: List[Dict[str, Any]] = [{"phase": "joint", "step": 0, "val": val0}]
    w_txt, w_thk, w_kl, w_aud, w_lopf = [], [], [], [], []
    t_train = time.perf_counter()

    # ---------- PHASE 1: Gentle 480-Step Entity-Think Polish ----------
    for step in range(1, args.steps + 1):
        lora_wrapper.train()
        depth_decoder.train()
        listener_opf.train()
        speaker_opf.train()

        sc = _lr_scale(step, args.steps, args.warmup_steps)
        for g in optimizer.param_groups:
            if g["name"] == "lm_lora":
                g["lr"] = args.lm_lr * sc
            elif g["name"] == "depth_decoder":
                g["lr"] = args.depth_lr * sc
            elif g["name"] == "opf":
                g["lr"] = args.opf_lr * sc

        optimizer.zero_grad(set_to_none=True)
        valid_micro = 0
        for _ in range(args.grad_accum):
            row = _next_row()
            out = compute_v15_loss(
                full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf,
                tap_layer_idx=args.tap_layer_idx, update_opf_bank=True, depth_only=False,
            )
            if not torch.isfinite(out["loss"]):
                continue
            (out["loss"] / float(args.grad_accum)).backward()
            valid_micro += 1
            w_txt.append(out["text_loss"])
            if out["think_loss"] is not None:
                w_thk.append(out["think_loss"])
            if out["kl_loss"] is not None:
                w_kl.append(out["kl_loss"])
            if out["audio_loss"] is not None:
                w_aud.append(out["audio_loss"])
            if out["listener_opf_pred"] is not None:
                w_lopf.append(out["listener_opf_pred"])

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            optimizer.step()
            listener_opf.after_optimizer_step(step)
            speaker_opf.after_optimizer_step(step)

        if step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t_train
            print(
                f"  [V15b-P1 step {step:3d}/{args.steps}] txt={sum(w_txt)/max(1,len(w_txt)):.4f} "
                f"thk={sum(w_thk)/max(1,len(w_thk)) if w_thk else 0:.4f} "
                f"kl={sum(w_kl)/max(1,len(w_kl)) if w_kl else 0:.4f} "
                f"aud={sum(w_aud)/max(1,len(w_aud)) if w_aud else 0:.4f} "
                f"lopf={sum(w_lopf)/max(1,len(w_lopf)) if w_lopf else 0:.4f} ({el:.1f}s)",
                flush=True,
            )
            w_txt.clear(); w_thk.clear(); w_kl.clear(); w_aud.clear(); w_lopf.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_v15_val(
                full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
            )
            print(f"  [V15b-P1 VAL step {step}] {json.dumps(vm, ensure_ascii=False)}", flush=True)
            history.append({"phase": "joint", "step": step, "val": vm})
            if float(vm["val_combined_loss"]) < best_val:
                best_val = float(vm["val_combined_loss"])
                best_step = step
                best_metrics = dict(vm)
                aud_opf = audit_v15_opf(
                    full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
                    listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
                )
                _save_v15b(args.out_dir / "best_joint", step, 0, vm, aud_opf)
                print(f"  [V15b-P1 BEST] Saved best_joint at step {step} (val_combined={best_val:.4f})", flush=True)

    # Restore best_joint before Phase 2 frozen-LM DepthDecoder anneal
    bj_dir = args.out_dir / "best_joint"
    if bj_dir.is_dir():
        lm_bj = load_safetensors(str(bj_dir / "lm_adapter.safetensors"), device="cpu")
        with torch.no_grad():
            for l_idx, lmap in lora_wrapper.loras.items():
                for proj_name, lora in lmap.items():
                    pfx = f"lm.layers.{l_idx}.{proj_name}"
                    lora.lora_a.data.copy_(lm_bj[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                    lora.lora_b.data.copy_(lm_bj[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
        dd_bj = load_safetensors(str(bj_dir / "depth_decoder.safetensors"), device="cpu")
        depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_bj.items()}, strict=True)

    # ---------- PHASE 2: 120-Step Frozen-LM DepthDecoder Anneal (locks 0.16-0.20 clarity!) ----------
    final_metrics = dict(best_metrics)
    if args.anneal_depth_steps > 0:
        print(
            f"\n[V15b-P2] Starting {args.anneal_depth_steps}-step FROZEN-LM DepthDecoder anneal (lr={args.anneal_depth_lr})...",
            flush=True,
        )
        for p in lora_wrapper.parameters():
            p.requires_grad_(False)
        lora_wrapper.eval()
        dd_opt = torch.optim.AdamW(dd_params, lr=args.anneal_depth_lr, weight_decay=args.weight_decay)
        best_aud_combo = (
            0.45 * best_metrics["val_open_sqa_audio_loss"]
            + 0.25 * best_metrics["val_base_sqa_audio_loss"]
            + 0.30 * best_metrics["val_base_tts_audio_loss"]
        )
        w_a2 = []
        t_p2 = time.perf_counter()

        for astep in range(1, args.anneal_depth_steps + 1):
            depth_decoder.train()
            sc2 = _lr_scale(astep, args.anneal_depth_steps, max(1, args.anneal_depth_steps // 10))
            for g in dd_opt.param_groups:
                g["lr"] = args.anneal_depth_lr * sc2
            dd_opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                row = _next_row(["v14_open_sqa", "base_sqa", "v14_open_tts", "base_tts"])
                out = compute_v15_loss(
                    full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=1.0, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                    update_opf_bank=False, depth_only=True,
                )
                (out["loss"] / float(args.grad_accum)).backward()
                w_a2.append(out["audio_loss"])
            torch.nn.utils.clip_grad_norm_(dd_params, max_norm=1.0)
            dd_opt.step()

            if astep % max(1, min(60, args.anneal_depth_steps)) == 0 or astep == args.anneal_depth_steps:
                vm2 = evaluate_v15_val(
                    full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                    kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                    listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                    lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
                )
                aud_combo = (
                    0.45 * vm2["val_open_sqa_audio_loss"]
                    + 0.25 * vm2["val_base_sqa_audio_loss"]
                    + 0.30 * vm2["val_base_tts_audio_loss"]
                )
                print(
                    f"  [V15b-P2 astep {astep:3d}/{args.anneal_depth_steps}] train_aud={sum(w_a2)/max(1,len(w_a2)):.4f} "
                    f"val_open_aud={vm2['val_open_sqa_audio_loss']:.4f} val_tts_aud={vm2['val_base_tts_audio_loss']:.4f} "
                    f"({time.perf_counter()-t_p2:.1f}s)",
                    flush=True,
                )
                w_a2.clear()
                history.append({"phase": "anneal_dd", "astep": astep, "val": vm2})
                if aud_combo <= best_aud_combo:
                    best_aud_combo = aud_combo
                    final_metrics = dict(vm2)
                    aud_opf = audit_v15_opf(
                        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
                        listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
                    )
                    _save_v15b(args.out_dir / "best", best_step, astep, vm2, aud_opf)
                    print(f"  [V15b-P2 BEST] Saved best at astep {astep} (aud_combo={aud_combo:.4f})", flush=True)

    if not (args.out_dir / "best" / "v13_config.json").is_file():
        aud_opf = audit_v15_opf(
            full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
            listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
        )
        _save_v15b(args.out_dir / "best", best_step, 0, best_metrics, aud_opf)

    summary = {
        "best_joint_step": best_step,
        "best_joint_val": best_metrics,
        "final_best_val": final_metrics,
        "data_stats": data_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[V15b Done] best_joint_step={best_step} final_val={final_metrics} elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
