#!/usr/bin/env python3
"""Decoupled 3-Phase Atomic Trainer for the RSI closed loop.

Executes atomic synchronized updates to prevent latent drift and catastrophic forgetting:
  - Phase A (Backbone Semantic/Auditory Update):
      Low-LR LM LoRA + JEPA-Anything Listener/Speaker OPF + Frozen-Stock KL self-distillation,
      with AudioProjector 100% FROZEN, mixing 34% RSI targeted hard cases + 66% stratified
      V14c anchor replay (`speech_asr >= 22%`, `text_qa >= 15%`).
  - Phase B (Frozen-LM `DepthDecoder` Re-alignment):
      Whenever Phase A runs (or Axis 3 triggers), freezes LM LoRA and anneals full 83.90M
      DepthDecoder (`eos_frame_weight=0.65`, `cb0_weight=1.5`) so voice synthesis stays
      100% aligned to the updated LM latent space with zero `align_cer` rebound and crisp EOS.
  - Static Merge & 1:1 Rust Verification:
      Merges 142 LM LoRA + 6 AudioProjector + 64 DepthDecoder into `candidate_merged_model/`
      with 665-tensor 1:1 key/shape/dtype verification and disk-space guardrail.
  - Phase C (Frozen-Backbone `P1aGatesV2` Retrain + `val`-Only Calibration):
      Re-extracts real continuous-stream LM hidden states `h_lm` on the UPDATED frozen
      candidate backbone (`291 base + RSI timing train + 20 val`), combines with post-projector
      `[L, 2048]` barge-in features, retrains `DuplexListenGateV2` + `BargeInGateV2(2048)`,
      calibrates thresholds strictly on `val.jsonl`, and exports `candidate_p1a_gates_v2_postproj.safetensors`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
RSI_DIR = Path(__file__).resolve().parent
for _p in (str(EXP_DUPLEX_DIR), str(DUPLEX_STUDIO_DIR), str(RSI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_stage1_zh_qa_dataset import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT
from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from duplex_jepa_opf import DuplexOpfConfig, ListenerCrossModalOPFHead, SpeakerTemporalOPFHead
from duplex_studio.audio import read_wav_channels_f32
from eval_v13a_midpoint import apply_v13_checkpoint, extract_pre_projector_stream_768
from p1a_duplex_gates import AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, count_parameters
from p1a_duplex_gates_v2 import (
    ACOUSTIC_FEAT_DIM_V2,
    CausalAcousticStateV2,
    P1aGateConfigV2,
    load_p1a_gates_v2_safetensors,
    save_p1a_gates_v2_safetensors,
)
from prepare_stage3_rust_assets import extract_postproj_barge_seqs, train_and_calibrate_postproj_barge
from rsi_ledger import (
    DEFAULT_BACKBONE_PHASE_B_EOS_WEIGHT,
    DEFAULT_BACKBONE_PHASE_B_STEPS,
    DEFAULT_BACKBONE_PHASE_B_TTS_RATIO,
    MODEL_DIR,
    READONLY_STAGE3_DIR,
    READONLY_V14C_CKPT,
    RSI_PHASE_A_POOL_WEIGHTS,
    assert_zero_leakage,
    build_phase_b_pool_weights,
    check_disk_space,
    resolve_phase_c_policy,
)
from train_p1a_gates import extract_split_features, load_jsonl
from train_p1a_gates_v2 import (
    DATASET_DIR as V10_TIMING_DATASET_DIR,
    calibrate_v2_strictly_on_val,
    train_listen_gate_v2,
)
from train_stage1b_v11_b4a import verify_depth_decoder_stock_schema
from train_stage1b_v12_jepa import NoThinkPromptBuilder
from train_v13a_listener import get_or_precompute_stock_text_targets_cached, verify_audio_projector_stock_schema
from train_v13b_voice import audit_v13b_opf, save_v13b_checkpoint
from train_v14b_kl_joint import (
    DEFAULT_BASE_DATASET,
    DEFAULT_V13_DATASET,
    DEFAULT_V14_DATASET,
    compute_v14b_loss,
    evaluate_v14b_val,
    load_v14b_datasets,
)
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

assert abs(sum(RSI_PHASE_A_POOL_WEIGHTS.values()) - 1.0) < 1e-6


def _lr_scale(step: int, total: int, warmup: int) -> float:
    if step <= warmup:
        return float(step) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def run_phase_a_and_b(
    warm_start_ckpt: Path,
    rsi_backbone_meta: Dict[str, Any],
    out_ckpt_dir: Path,
    *,
    run_phase_a: bool = True,
    run_phase_b: bool = True,
    phase_a_steps: int = 240,
    phase_b_steps: int = DEFAULT_BACKBONE_PHASE_B_STEPS,
    phase_b_tts_ratio: float = DEFAULT_BACKBONE_PHASE_B_TTS_RATIO,
    phase_b_eos_weight: float = DEFAULT_BACKBONE_PHASE_B_EOS_WEIGHT,
    grad_accum: int = 4,
    lm_lr: float = 2.2e-5,
    depth_lr: float = 2.8e-5,
    anneal_depth_lr: float = 2.5e-5,
    opf_lr: float = 1.2e-4,
    sqa_kl_alpha: float = 0.72,
    rsi_sqa_kl_alpha: float = 0.55,
    seed: int = 20261225,
    device: str = "mps",
) -> Dict[str, Any]:
    """Run Phase A (LM LoRA + OPF + Frozen-Stock KL, frozen AP) and Phase B (Frozen-LM DepthDecoder anneal)."""
    t0 = time.perf_counter()
    if not (0.10 <= float(phase_b_eos_weight) <= 2.0):
        raise ValueError(f"phase_b_eos_weight must be within [0.10, 2.0], got {phase_b_eos_weight}")
    out_ckpt_dir = Path(out_ckpt_dir)
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_ckpt_dir / "best"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)

    # 1. Load stratified V14c anchor replay pools + caches (read-only)
    pools, val_rows, enc_cache, codec_cache, raw_stats = load_v14b_datasets(
        DEFAULT_V14_DATASET, DEFAULT_V13_DATASET, DEFAULT_BASE_DATASET, seed
    )

    # 2. Load RSI targeted hard cases + caches and verify zero leakage
    rsi_rows_raw = [
        json.loads(l)
        for l in Path(rsi_backbone_meta["jsonl_path"]).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert_zero_leakage(rsi_rows_raw, context="trainer_phase_a_rsi_rows", allow_val_voices=False)
    rsi_enc = torch.load(rsi_backbone_meta["enc_cache_path"], map_location="cpu", weights_only=True)
    rsi_codec = torch.load(rsi_backbone_meta["codec_cache_path"], map_location="cpu", weights_only=True)
    enc_cache.update(rsi_enc)
    codec_cache.update(rsi_codec)

    pools["rsi_sqa"] = []
    pools["rsi_tts"] = []
    pools["rsi_asr"] = []
    pools["rsi_text_qa"] = []
    for r in rsi_rows_raw:
        pools["rsi_sqa"].append(dict(r))
        pools["rsi_tts"].append({
            "id": f"rsi_tts_{r['clip_id']}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": r["asst_codec_id"],
        })
        pools["rsi_asr"].append({
            "id": f"rsi_asr_{r['clip_id']}",
            "task": "speech_asr",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["user_text"],
            "system_prompt": ASR_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })
        pools["rsi_text_qa"].append({
            "id": f"rsi_tqa_{r['clip_id']}",
            "task": "text_qa",
            "clip_id": None,
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    # Compute active pool weights (gracefully renormalize if RSI pool empty)
    active_weights = {k: w for k, w in RSI_PHASE_A_POOL_WEIGHTS.items() if pools.get(k)}
    w_sum = sum(active_weights.values())
    active_weights = {k: w / w_sum for k, w in active_weights.items()}
    rsi_long_ctx_count = sum(1 for r in rsi_rows_raw if r.get("context_style") == "long_context_narrative")
    rsi_long_ctx_share = round(rsi_long_ctx_count / float(max(1, len(rsi_rows_raw))), 4)
    print(
        f"[Phase A/B] Loaded anchor + {len(rsi_rows_raw)} RSI hard cases "
        f"(long_context={rsi_long_ctx_count}/{len(rsi_rows_raw)} [{rsi_long_ctx_share:.1%}]) | "
        f"rsi_share={sum(v for k, v in active_weights.items() if k.startswith('rsi_')):.2f} | "
        f"asr_share={sum(v for k, v in active_weights.items() if 'asr' in k):.2f} | "
        f"text_qa_share={sum(v for k, v in active_weights.items() if 'text_qa' in k):.2f}",
        flush=True,
    )

    # 3. Load base model + warm-start champion checkpoint
    ws_cfg = json.loads((warm_start_ckpt / "v13_config.json").read_text(encoding="utf-8"))
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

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
    lm_sd = load_safetensors(str(warm_start_ckpt / ws_cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    # Load & FREEZE AudioProjector (5.77M) -> locks E09 acoustic projection
    ap_tuned = bool(ws_cfg.get("audio_projector_file"))
    ap_schema: Optional[Dict[str, Any]] = None
    if ap_tuned:
        ap_sd = load_safetensors(str(warm_start_ckpt / ws_cfg["audio_projector_file"]), device="cpu")
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=dev, dtype=dtype) for k, v in ap_sd.items()}, strict=True
        )
        full_omni.model.audio_projector.eval()
        for p in full_omni.model.audio_projector.parameters():
            p.requires_grad_(False)
        ap_schema = verify_audio_projector_stock_schema(full_omni.model.audio_projector)
        assert ap_schema["passed"]

    # Load full 83.90M DepthDecoder in fp32 master weights
    dd_sd = load_safetensors(str(warm_start_ckpt / ws_cfg["depth_decoder_file"]), device="cpu")
    depth_decoder = full_omni.model.depth_decoder
    depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_sd.items()}, strict=True)
    depth_decoder.to(device=dev, dtype=torch.float32)
    for p in depth_decoder.parameters():
        p.requires_grad_(True)
    dd_schema = verify_depth_decoder_stock_schema(depth_decoder)
    assert dd_schema["passed"]

    builder = NoThinkPromptBuilder(processor, full_omni.config)
    d_model = int(full_omni.config.text_config.hidden_size)
    tap_layer_idx = 17
    opf_cfg = DuplexOpfConfig(
        state_dim=d_model, num_factors=8, factor_dim=d_model // 8,
        tap_layer_idx=tap_layer_idx, qr_retraction_frequency=10,
        decorrelation_weight=0.15, bank_size=128, seed=seed,
    )
    listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    speaker_opf = SpeakerTemporalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    if (warm_start_ckpt / "jepa_opf_heads.pt").is_file():
        saved_heads = torch.load(warm_start_ckpt / "jepa_opf_heads.pt", map_location="cpu", weights_only=True)
        listener_opf.load_state_dict(saved_heads["listener_opf"], strict=True)
        speaker_opf.load_state_dict(saved_heads["speaker_opf"], strict=True)

    # Load cached stock OPF text targets (and compute tiny delta for new RSI texts!)
    cache_p = DEFAULT_V13_DATASET / "stock_text_targets_v13a_L18_L24.pt"
    text_tgt_cache: Dict[Any, torch.Tensor] = {}
    if cache_p.is_file():
        text_tgt_cache = torch.load(cache_p, map_location="cpu", weights_only=True)
    rsi_tgt_cache_p = out_ckpt_dir / "rsi_stock_text_targets.pt"
    rsi_tgt_cache = get_or_precompute_stock_text_targets_cached(
        full_omni, lora_wrapper, builder, pools["rsi_sqa"] + pools["rsi_asr"], tap_layer_idx, rsi_tgt_cache_p, dev
    )
    text_tgt_cache.update(rsi_tgt_cache)

    lm_params = [p for p in lora_wrapper.parameters() if p.requires_grad]
    dd_params = [p for p in depth_decoder.parameters() if p.requires_grad]
    opf_params = [p for p in listener_opf.parameters() if p.requires_grad] + [p for p in speaker_opf.parameters() if p.requires_grad]
    lm_param_cnt = sum(p.numel() for p in lm_params)

    # Build stratified fast val subset (up to 16 rows per val_group so ASR/TTS/SQA are all covered)
    by_vg: Dict[str, List[Dict[str, Any]]] = {}
    for vr in val_rows:
        by_vg.setdefault(str(vr.get("val_group", "other")), []).append(vr)
    val_eval_rows: List[Dict[str, Any]] = []
    for vg in sorted(by_vg.keys()):
        val_eval_rows.extend(by_vg[vg][:16])
    val0 = evaluate_v14b_val(
        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
        audio_loss_weight=0.80, eos_frame_weight=0.50, cb0_weight=1.5,
        kl_temp=1.5, sqa_kl_alpha=sqa_kl_alpha,
        listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
        lam_listener_opf=0.30, lam_speaker_opf=0.10, tap_layer_idx=tap_layer_idx,
    )
    print(f"[Phase A/B] step=0 val={json.dumps(val0, ensure_ascii=False)}", flush=True)

    pool_names = list(active_weights.keys())
    pool_probs = [active_weights[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(seed + 41)

    def _next_row(subset_names: Optional[List[str]] = None, subset_weights: Optional[List[float]] = None) -> Tuple[str, Dict[str, Any]]:
        if subset_names is None:
            pname = rng.choices(pool_names, weights=pool_probs, k=1)[0]
        elif subset_weights is not None:
            pname = rng.choices(subset_names, weights=subset_weights, k=1)[0]
        else:
            pname = rng.choice(subset_names)
        arr = pools[pname]
        idx = pool_cursors[pname]
        if idx >= len(arr):
            rng.shuffle(arr)
            idx = 0
        row = arr[idx]
        pool_cursors[pname] = idx + 1
        return pname, row

    best_val = float(val0["val_combined_loss"])
    best_step = 0
    best_metrics = dict(val0)
    history: List[Dict[str, Any]] = [{"phase": "init", "step": 0, "val": val0}]
    bj_dir = out_ckpt_dir / "best_joint"

    # ---------------- PHASE A: Low-LR LM LoRA + OPF + Frozen-Stock KL ----------------
    if run_phase_a and phase_a_steps > 0:
        print(
            f"\n[Phase A] Starting {phase_a_steps}-step RSI Backbone Update "
            f"(lm_lr={lm_lr:.2e}, depth_lr={depth_lr:.2e}, sqa_kl={sqa_kl_alpha:.2f}, rsi_kl={rsi_sqa_kl_alpha:.2f})...",
            flush=True,
        )
        optimizer = torch.optim.AdamW([
            {"params": lm_params, "lr": lm_lr, "weight_decay": 0.01, "name": "lm_lora"},
            {"params": dd_params, "lr": depth_lr, "weight_decay": 0.01, "name": "depth_decoder"},
            {"params": opf_params, "lr": opf_lr, "weight_decay": 0.0, "name": "opf"},
        ])
        all_trainable = lm_params + dd_params + opf_params
        eval_every = max(1, min(80, phase_a_steps // 2 or 1))
        log_every = max(1, min(40, phase_a_steps // 4 or 1))
        w_loss: List[float] = []
        w_rsi_ce: List[float] = []
        t_pa = time.perf_counter()

        for step in range(1, phase_a_steps + 1):
            lora_wrapper.train()
            depth_decoder.train()
            listener_opf.train()
            speaker_opf.train()
            sc = _lr_scale(step, phase_a_steps, max(1, min(25, phase_a_steps // 8)))
            optimizer.param_groups[0]["lr"] = lm_lr * sc
            optimizer.param_groups[1]["lr"] = depth_lr * sc
            optimizer.param_groups[2]["lr"] = opf_lr * sc
            optimizer.zero_grad(set_to_none=True)

            for _ in range(grad_accum):
                pname, row = _next_row()
                # Tightened Frozen-Stock KL anchor prevents short-answer CER outliers (e.g. E05)
                # while still transferring multi-constraint grounding on RSI hard cases.
                eff_kl_alpha = float(rsi_sqa_kl_alpha) if pname == "rsi_sqa" else float(sqa_kl_alpha)
                out = compute_v14b_loss(
                    full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=0.80, eos_frame_weight=0.50, cb0_weight=1.5,
                    kl_temp=1.5, sqa_kl_alpha=eff_kl_alpha,
                    listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                    lam_listener_opf=0.30, lam_speaker_opf=0.10, tap_layer_idx=tap_layer_idx,
                    update_opf_bank=True, depth_only=False,
                )
                (out["loss"] / float(grad_accum)).backward()
                w_loss.append(float(out["loss"].item()))
                if pname == "rsi_sqa":
                    w_rsi_ce.append(float(out.get("text_loss", 0.0)))

            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            optimizer.step()
            listener_opf.after_optimizer_step(step)
            speaker_opf.after_optimizer_step(step)

            if step % log_every == 0 or step == phase_a_steps:
                mean_l = sum(w_loss) / max(1, len(w_loss))
                mean_rsi = sum(w_rsi_ce) / max(1, len(w_rsi_ce)) if w_rsi_ce else 0.0
                print(
                    f"  [Phase A step {step:3d}/{phase_a_steps}] loss={mean_l:.4f} rsi_txt={mean_rsi:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} ({time.perf_counter()-t_pa:.1f}s)",
                    flush=True,
                )
                w_loss.clear()
                w_rsi_ce.clear()

            if step % eval_every == 0 or step == phase_a_steps:
                vm = evaluate_v14b_val(
                    full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=0.80, eos_frame_weight=0.50, cb0_weight=1.5,
                    kl_temp=1.5, sqa_kl_alpha=sqa_kl_alpha,
                    listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                    lam_listener_opf=0.30, lam_speaker_opf=0.10, tap_layer_idx=tap_layer_idx,
                )
                print(f"  [Phase A val @ {step}] {json.dumps(vm, ensure_ascii=False)}", flush=True)
                history.append({"phase": "phase_a", "step": step, "val": vm})
                # Keep tight anchor val tolerance (+0.020) to prevent short-answer CER drift.
                if float(vm["val_combined_loss"]) <= best_val + 0.020 or best_step == 0:
                    best_val = min(best_val, float(vm["val_combined_loss"]))
                    best_step = step
                    best_metrics = dict(vm)
                    aud_opf = audit_v13b_opf(
                        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
                        listener_opf, speaker_opf, tap_layer_idx, dev, dtype,
                    )
                    save_v13b_checkpoint(
                        bj_dir, lora_wrapper,
                        full_omni.model.audio_projector if ap_tuned else None,
                        depth_decoder, listener_opf, speaker_opf,
                        v13a_ckpt=warm_start_ckpt, dd_init_ckpt=warm_start_ckpt,
                        step=step, anneal_steps=0, metrics=vm, ap_schema=ap_schema, dd_schema=dd_schema,
                        lm_param_cnt=lm_param_cnt, opf_audit=aud_opf,
                        args_dict={
                            "phase": "phase_a",
                            "lm_lr": lm_lr,
                            "depth_lr": depth_lr,
                            "sqa_kl_alpha": sqa_kl_alpha,
                            "rsi_sqa_kl_alpha": rsi_sqa_kl_alpha,
                        },
                    )

        # Reload best Phase A checkpoint before Phase B
        if bj_dir.is_dir():
            lm_b = load_safetensors(str(bj_dir / "lm_adapter.safetensors"), device="cpu")
            with torch.no_grad():
                for l_idx, lmap in lora_wrapper.loras.items():
                    for proj_name, lora in lmap.items():
                        pfx = f"lm.layers.{l_idx}.{proj_name}"
                        lora.lora_a.data.copy_(lm_b[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                        lora.lora_b.data.copy_(lm_b[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
            dd_b = load_safetensors(str(bj_dir / "depth_decoder.safetensors"), device="cpu")
            depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_b.items()}, strict=True)

    # ---------------- PHASE B: Frozen-LM DepthDecoder Re-alignment ----------------
    final_metrics = dict(best_metrics)
    best_anneal_step = 0
    pb_weight_map: Dict[str, float] = {}
    pb_short_sqa_anchor_share = 0.0
    pb_new_hard_share = 0.0
    pb_anchor_tts_share = 0.0
    if run_phase_b and phase_b_steps > 0:
        avail_pb_pools = [
            k for k in ("rsi_sqa", "rsi_tts", "v14_open_sqa", "base_sqa", "v14_open_tts", "base_tts") if pools.get(k)
        ]
        pb_weight_map = build_phase_b_pool_weights(phase_b_tts_ratio, available_pools=avail_pb_pools)
        pb_pools = list(pb_weight_map.keys())
        pb_weights = [pb_weight_map[k] for k in pb_pools]
        pb_short_sqa_anchor_share = round(
            pb_weight_map.get("v14_open_sqa", 0.0) + pb_weight_map.get("base_sqa", 0.0), 4
        )
        pb_new_hard_share = round(
            pb_weight_map.get("rsi_sqa", 0.0) + pb_weight_map.get("rsi_tts", 0.0), 4
        )
        pb_anchor_tts_share = round(
            pb_weight_map.get("v14_open_tts", 0.0) + pb_weight_map.get("base_tts", 0.0), 4
        )
        print(
            f"\n[Phase B] Starting {phase_b_steps}-step FROZEN-LM DepthDecoder re-alignment "
            f"(0 LM drift, lr={anneal_depth_lr}, tts_ratio={phase_b_tts_ratio:.2f}, "
            f"short_sqa_anchor={pb_short_sqa_anchor_share:.2f}, new_hard={pb_new_hard_share:.2f}, "
            f"eos_w={phase_b_eos_weight:.2f}, weights={pb_weight_map})...",
            flush=True,
        )
        for p in lora_wrapper.parameters():
            p.requires_grad_(False)
        lora_wrapper.eval()
        dd_opt = torch.optim.AdamW(dd_params, lr=anneal_depth_lr, weight_decay=0.01)

        w_tts_val = min(0.50, max(0.30, float(phase_b_tts_ratio)))
        w_sqa_rem = 1.0 - w_tts_val
        w_open_val = w_sqa_rem * (0.45 / 0.70)
        w_base_val = w_sqa_rem * (0.25 / 0.70)

        # Match baseline aud_combo scale to `phase_b_eos_weight` so checkpoint selection is apples-to-apples
        pb_ref_metrics = best_metrics
        if abs(float(phase_b_eos_weight) - 0.50) > 1e-6:
            pb_ref_metrics = evaluate_v14b_val(
                full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=0.80, eos_frame_weight=float(phase_b_eos_weight), cb0_weight=1.5,
                kl_temp=1.5, sqa_kl_alpha=sqa_kl_alpha,
                listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=0.30, lam_speaker_opf=0.10, tap_layer_idx=tap_layer_idx,
            )
            print(
                f"  [Phase B val @ 0 (eos_w={phase_b_eos_weight:.2f})] {json.dumps(pb_ref_metrics, ensure_ascii=False)}",
                flush=True,
            )

        best_aud_combo = (
            w_open_val * pb_ref_metrics["val_open_sqa_audio_loss"]
            + w_base_val * pb_ref_metrics["val_base_sqa_audio_loss"]
            + w_tts_val * pb_ref_metrics["val_base_tts_audio_loss"]
        )
        anneal_eval_every = max(1, min(50, phase_b_steps))
        w_a2: List[float] = []
        t_pb = time.perf_counter()

        for astep in range(1, phase_b_steps + 1):
            depth_decoder.train()
            sc2 = _lr_scale(astep, phase_b_steps, max(1, phase_b_steps // 10))
            for g in dd_opt.param_groups:
                g["lr"] = anneal_depth_lr * sc2
            dd_opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                _, row = _next_row(pb_pools, pb_weights)
                out = compute_v14b_loss(
                    full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=1.0, eos_frame_weight=float(phase_b_eos_weight), cb0_weight=1.5,
                    update_opf_bank=False, depth_only=True,
                )
                (out["loss"] / float(grad_accum)).backward()
                w_a2.append(float(out["audio_loss"]))
            torch.nn.utils.clip_grad_norm_(dd_params, max_norm=1.0)
            dd_opt.step()

            if astep % anneal_eval_every == 0 or astep == phase_b_steps:
                vm2 = evaluate_v14b_val(
                    full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=0.80, eos_frame_weight=float(phase_b_eos_weight), cb0_weight=1.5,
                    kl_temp=1.5, sqa_kl_alpha=sqa_kl_alpha,
                    listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                    lam_listener_opf=0.30, lam_speaker_opf=0.10, tap_layer_idx=tap_layer_idx,
                )
                aud_combo = (
                    w_open_val * vm2["val_open_sqa_audio_loss"]
                    + w_base_val * vm2["val_base_sqa_audio_loss"]
                    + w_tts_val * vm2["val_base_tts_audio_loss"]
                )
                print(
                    f"  [Phase B astep {astep:3d}/{phase_b_steps}] train_aud={sum(w_a2)/max(1,len(w_a2)):.4f} "
                    f"aud_combo={aud_combo:.4f} (best={best_aud_combo:.4f}) "
                    f"val_tts={vm2['val_base_tts_audio_loss']:.4f} ({time.perf_counter()-t_pb:.1f}s)",
                    flush=True,
                )
                w_a2.clear()
                history.append({"phase": "phase_b", "astep": astep, "val": vm2})
                if aud_combo < best_aud_combo:
                    best_aud_combo = aud_combo
                    best_anneal_step = astep
                    final_metrics = dict(vm2)
                    aud_opf = audit_v13b_opf(
                        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
                        listener_opf, speaker_opf, tap_layer_idx, dev, dtype,
                    )
                    save_v13b_checkpoint(
                        best_dir, lora_wrapper,
                        full_omni.model.audio_projector if ap_tuned else None,
                        depth_decoder, listener_opf, speaker_opf,
                        v13a_ckpt=warm_start_ckpt, dd_init_ckpt=warm_start_ckpt,
                        step=best_step, anneal_steps=astep, metrics=vm2, ap_schema=ap_schema, dd_schema=dd_schema,
                        lm_param_cnt=lm_param_cnt, opf_audit=aud_opf,
                        args_dict={
                            "phase": "phase_b",
                            "anneal_depth_lr": anneal_depth_lr,
                            "phase_b_tts_ratio": round(float(phase_b_tts_ratio), 4),
                            "phase_b_eos_weight": round(float(phase_b_eos_weight), 4),
                        },
                    )

    # Ensure `best_dir` exists even if Phase B was skipped
    if not (best_dir / "v13_config.json").is_file():
        if bj_dir.is_dir():
            shutil.copytree(bj_dir, best_dir, dirs_exist_ok=True)
        else:
            aud_opf = audit_v13b_opf(
                full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
                listener_opf, speaker_opf, tap_layer_idx, dev, dtype,
            )
            save_v13b_checkpoint(
                best_dir, lora_wrapper,
                full_omni.model.audio_projector if ap_tuned else None,
                depth_decoder, listener_opf, speaker_opf,
                v13a_ckpt=warm_start_ckpt, dd_init_ckpt=warm_start_ckpt,
                step=best_step, anneal_steps=0, metrics=best_metrics, ap_schema=ap_schema, dd_schema=dd_schema,
                lm_param_cnt=lm_param_cnt, opf_audit=aud_opf,
                args_dict={"phase": "fallback"},
            )

    del full_omni, processor, lora_wrapper, depth_decoder, listener_opf, speaker_opf
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    summary = {
        "warm_start": str(warm_start_ckpt),
        "best_ckpt_dir": str(best_dir),
        "run_phase_a": run_phase_a,
        "run_phase_b": run_phase_b,
        "phase_a_steps": phase_a_steps,
        "phase_b_steps": phase_b_steps,
        "phase_b_tts_ratio": round(float(phase_b_tts_ratio), 4),
        "phase_b_eos_weight": round(float(phase_b_eos_weight), 4),
        "phase_b_pool_weights": pb_weight_map,
        "phase_b_short_sqa_anchor_share": pb_short_sqa_anchor_share,
        "phase_b_new_hard_share": pb_new_hard_share,
        "phase_b_anchor_tts_share": pb_anchor_tts_share,
        "lm_lr": lm_lr,
        "depth_lr": depth_lr,
        "anneal_depth_lr": anneal_depth_lr,
        "sqa_kl_alpha": sqa_kl_alpha,
        "rsi_sqa_kl_alpha": rsi_sqa_kl_alpha,
        "best_joint_step": best_step,
        "best_anneal_step": best_anneal_step,
        "val_step0": val0,
        "final_best_val": final_metrics,
        "rsi_hard_count": len(rsi_rows_raw),
        "rsi_long_context_count": rsi_long_ctx_count,
        "rsi_long_context_share": rsi_long_ctx_share,
        "pool_weights": active_weights,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (out_ckpt_dir / "phase_ab_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def export_static_merged_candidate(ckpt_dir: Path, out_model_dir: Path) -> Dict[str, Any]:
    """Static-merge `142 LM + 6 AudioProjector + 64 DepthDecoder` into `out_model_dir/model.safetensors` with 1:1 check."""
    out_model_dir = Path(out_model_dir)
    out_model_dir.mkdir(parents=True, exist_ok=True)
    free_gb = check_disk_space(min_free_gb=15.0, path=out_model_dir)

    for item in MODEL_DIR.iterdir():
        if item.name in ("model.safetensors", "__pycache__"):
            continue
        dst = out_model_dir / item.name
        if dst.is_symlink():
            dst.unlink()
        if not dst.exists():
            os.symlink(item.resolve(), dst)

    merged_path = out_model_dir / "model.safetensors"
    stock_path = MODEL_DIR / "model.safetensors"

    t0 = time.perf_counter()
    tensors = load_safetensors(str(stock_path), device="cpu")
    orig_keys = set(tensors.keys())

    cfg = json.loads((ckpt_dir / "v13_config.json").read_text(encoding="utf-8"))
    lm_sd = load_safetensors(str(ckpt_dir / cfg["lm_adapter_file"]), device="cpu")
    scale = float(cfg["lm_lora_alpha"]) / float(cfg["lm_lora_rank"])

    replaced_lm = 0
    for pfx in sorted({k.rsplit(".", 1)[0] for k in lm_sd.keys() if k.endswith(".lora_a")}):
        rest = pfx[len("lm."):]
        st_key = f"model.language_model.{rest}.weight"
        w_base = tensors[st_key]
        delta = (lm_sd[f"{pfx}.lora_b"].float() @ lm_sd[f"{pfx}.lora_a"].float()) * scale
        tensors[st_key] = (w_base.float() + delta).to(dtype=w_base.dtype).contiguous()
        replaced_lm += 1

    replaced_ap = 0
    if cfg.get("audio_projector_file"):
        ap_sd = load_safetensors(str(ckpt_dir / cfg["audio_projector_file"]), device="cpu")
        for k, v in ap_sd.items():
            st_key = f"model.audio_projector.{k}"
            tensors[st_key] = v.to(dtype=tensors[st_key].dtype).contiguous()
            replaced_ap += 1

    replaced_dd = 0
    if cfg.get("depth_decoder_file"):
        dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_decoder_file"]), device="cpu")
        for k, v in dd_sd.items():
            st_key = f"model.depth_decoder.{k}"
            tensors[st_key] = v.to(dtype=tensors[st_key].dtype).contiguous()
            replaced_dd += 1

    assert set(tensors.keys()) == orig_keys
    assert replaced_lm == 142 and replaced_ap == 6 and replaced_dd == 64, (
        f"Expected 142/6/64 replacements, got {replaced_lm}/{replaced_ap}/{replaced_dd}"
    )

    save_safetensors(tensors, str(merged_path), metadata={"format": "pt", "source": "rsi_static_merge"})
    del tensors

    # 1:1 verification against stock keys/shapes/dtypes
    with safe_open(str(stock_path), framework="pt", device="cpu") as sf, safe_open(str(merged_path), framework="pt", device="cpu") as mf:
        assert set(sf.keys()) == set(mf.keys())
        for k in sf.keys():
            assert sf.get_slice(k).get_shape() == mf.get_slice(k).get_shape(), f"Shape mismatch {k}"
            assert sf.get_slice(k).get_dtype() == mf.get_slice(k).get_dtype(), f"Dtype mismatch {k}"

    return {
        "merged_model_dir": str(out_model_dir),
        "merged_path": str(merged_path),
        "size_bytes": merged_path.stat().st_size,
        "tensor_count": len(orig_keys),
        "replaced_lm": replaced_lm,
        "replaced_ap": replaced_ap,
        "replaced_dd": replaced_dd,
        "free_gb_before": free_gb,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _attach_v2_acoustic_to_listen_seqs(
    listen_seqs: List[Dict[str, Any]],
    episodes: Sequence[Dict[str, Any]],
    dataset_dir: Path,
) -> List[Dict[str, Any]]:
    """Compute exact 14-dim `CausalAcousticStateV2` & `st_post_rel` metadata on extracted listen_seqs."""
    ep_map = {e["episode_id"]: e for e in episodes}
    by_ep: Dict[str, List[Dict[str, Any]]] = {}
    for s in listen_seqs:
        by_ep.setdefault(s["episode_id"], []).append(s)

    for eid, segs in by_ep.items():
        segs.sort(key=lambda x: x["seg_idx"])
        ep = ep_map[eid]
        chs, sr = read_wav_channels_f32(dataset_dir / ep["audio_in_wav"])
        assert sr == AUDIO_IN_SAMPLE_RATE
        wav = np.asarray(chs[0], dtype=np.float32)

        ann = ep.get("annotations", {})
        ua = set(int(c) for c in ann.get("user_active_chunks", []))
        bi_evs = list(ann.get("multi_events", {}).get("barge_ins", []))
        if not bi_evs and ann.get("barge_in_onset_chunk") is not None:
            bi_evs = [{"onset_chunk": int(ann["barge_in_onset_chunk"])}]
        bi_onsets = {int(ev["onset_chunk"]) for ev in bi_evs}

        ac = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
        for s in segs:
            seg_start = int(s["seg_start"])
            L = int(s["h_lm"].shape[0])
            ac.reset_turn(has_had_speech=(seg_start in bi_onsets))
            a2 = np.zeros((L, ACOUSTIC_FEAT_DIM_V2), dtype=np.float32)
            for k in range(L):
                c = seg_start + k
                sl = wav[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
                if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                    sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
                a2[k] = ac.step(sl)
            s["a_feat_v2"] = torch.from_numpy(a2)

            st_post_rel: List[int] = []
            if s.get("side_talk_rel"):
                st_end_rel = max(s["side_talk_rel"])
                if s["onset_chunk"] is None:
                    st_post_rel = list(range(st_end_rel + 1, L))
                else:
                    q_starts = [c for c in sorted(ua) if c > (seg_start + st_end_rel)]
                    q_start_rel = (q_starts[0] - seg_start) if q_starts else (int(s["onset_chunk"]) - seg_start)
                    st_post_rel = list(range(st_end_rel + 1, min(L, q_start_rel)))
            s["st_post_rel"] = st_post_rel
            s["is_st_then_onset"] = bool(
                s["family"] == "side_talk" and bool(s.get("side_talk_rel")) and s["onset_chunk"] is not None
            )
            hp_raw = ann.get("hesitation_pause_chunks", [])
            s["hesitation_pause_rel"] = [
                int(c) - seg_start for c in hp_raw if seg_start <= int(c) < seg_start + L
            ]
    return listen_seqs


def run_phase_c_gates_sync(
    backbone_ckpt_dir: Path,
    rsi_timing_meta: Optional[Dict[str, Any]],
    out_gates_dir: Path,
    *,
    backbone_changed: bool = True,
    warm_start_gates_path: Optional[Path] = None,
    freeze_barge_gate: Optional[bool] = None,
    listen_anchor_kd: Optional[float] = None,
    listen_epochs: int = 24,
    barge_epochs: int = 26,
    seed: int = 20261225,
    device: str = "mps",
) -> Dict[str, Any]:
    """Phase C: Re-extract features on frozen candidate backbone, retrain ListenV2 (+ optional frozen Champion BargeV2), val-calibrate."""
    t0 = time.perf_counter()
    out_gates_dir = Path(out_gates_dir)
    out_gates_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)

    # Load Champion gates upfront so we know whether BargeInGateV2 can be frozen & reused directly
    ws_listen_sd: Optional[Dict[str, torch.Tensor]] = None
    ws_barge_gate = None
    ws_cfg: Optional[P1aGateConfigV2] = None
    if warm_start_gates_path is not None and Path(warm_start_gates_path).is_file():
        ws_lg, ws_bg, ws_loaded_cfg = load_p1a_gates_v2_safetensors(
            Path(warm_start_gates_path), device="cpu", dtype=torch.float32
        )
        ws_listen_sd = {k: v.detach().cpu().clone() for k, v in ws_lg.state_dict().items()}
        ws_barge_gate = ws_bg
        ws_cfg = ws_loaded_cfg
        print(f"[Phase C] Loaded Champion warm-start gates: {warm_start_gates_path}", flush=True)

    policy = resolve_phase_c_policy(
        backbone_changed=backbone_changed,
        has_warm_start_gates=(ws_listen_sd is not None),
        freeze_barge_gate_override=freeze_barge_gate,
        listen_anchor_kd_override=listen_anchor_kd,
    )
    eff_freeze_barge = bool(policy["freeze_barge_gate"] and ws_barge_gate is not None and ws_cfg is not None)
    eff_anchor_kd = float(policy["listen_anchor_kd"])
    eff_anchor_kd_include_bc = bool(policy["listen_anchor_kd_include_bc"])
    eff_listen_lr = float(policy["listen_lr"])
    eff_listen_epochs = min(listen_epochs, int(policy["listen_max_epochs"]))
    rsi_ratio = float(policy["rsi_ratio"])

    base_train_eps = load_jsonl(V10_TIMING_DATASET_DIR / "train.jsonl")
    base_val_eps = load_jsonl(V10_TIMING_DATASET_DIR / "val.jsonl")
    # Pre-existing V10 train/val already passed Stage-2/3 leakage_audit.json; enforce voice & E01-E10 ID isolation
    for ep in base_train_eps + base_val_eps:
        v = str(ep.get("user_voice", ""))
        assert "Wise_Woman" not in v and "Friendly_Person" not in v, f"OOD voice leakage: {ep['episode_id']}"
        assert not str(ep.get("episode_id", "")).startswith("test_E"), f"OOD episode leakage: {ep['episode_id']}"

    rsi_timing_eps: List[Dict[str, Any]] = []
    rsi_timing_dir: Optional[Path] = None
    if rsi_timing_meta and Path(rsi_timing_meta["jsonl_path"]).is_file():
        rsi_timing_eps = load_jsonl(Path(rsi_timing_meta["jsonl_path"]))
        rsi_timing_dir = Path(rsi_timing_meta["dataset_dir"])
        assert_zero_leakage(rsi_timing_eps, context="phase_c_rsi_timing", allow_val_voices=False)

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    try:
        with apply_v13_checkpoint(full_omni, backbone_ckpt_dir, dev, dtype):
            # 1. Extract listen_seqs on UPDATED frozen backbone (291 base + 20 val + RSI timing)
            stage2_cache_p = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2_p1a_duplex_v14c" / "gate_feature_cache.pt"
            if (
                (not backbone_changed)
                and backbone_ckpt_dir.resolve() == READONLY_V14C_CKPT.resolve()
                and stage2_cache_p.is_file()
            ):
                print(f"[Phase C] Backbone unchanged (V14c anchor) -> reusing read-only Stage-2 base listen cache", flush=True)
                sc = torch.load(stage2_cache_p, map_location="cpu", weights_only=False)
                base_tr_listen = _attach_v2_acoustic_to_listen_seqs(sc["train"]["listen_seqs"], base_train_eps, V10_TIMING_DATASET_DIR)
                base_va_listen = _attach_v2_acoustic_to_listen_seqs(sc["val"]["listen_seqs"], base_val_eps, V10_TIMING_DATASET_DIR)
            else:
                print(f"[Phase C] Backbone updated -> re-extracting h_lm on {len(base_train_eps)} base train + {len(base_val_eps)} val eps...", flush=True)
                tr_feat = extract_split_features(base_train_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="base_train")
                va_feat = extract_split_features(base_val_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="base_val")
                base_tr_listen = _attach_v2_acoustic_to_listen_seqs(tr_feat["listen_seqs"], base_train_eps, V10_TIMING_DATASET_DIR)
                base_va_listen = _attach_v2_acoustic_to_listen_seqs(va_feat["listen_seqs"], base_val_eps, V10_TIMING_DATASET_DIR)

            # Extract RSI adversarial timing listen_seqs on UPDATED frozen backbone
            rsi_tr_listen: List[Dict[str, Any]] = []
            rsi_tr_barge: List[Dict[str, Any]] = []
            if rsi_timing_eps and rsi_timing_dir is not None:
                print(
                    f"[Phase C] Extracting h_lm"
                    f"{'' if eff_freeze_barge else ' & post-proj barge'} "
                    f"on {len(rsi_timing_eps)} RSI adversarial timing eps...",
                    flush=True,
                )
                rsi_feat = extract_split_features(rsi_timing_eps, rsi_timing_dir, full_omni, processor, device=dev, dtype=dtype, split_name="rsi_timing")
                rsi_tr_listen = _attach_v2_acoustic_to_listen_seqs(rsi_feat["listen_seqs"], rsi_timing_eps, rsi_timing_dir)
                if not eff_freeze_barge:
                    rsi_tr_barge = extract_postproj_barge_seqs(rsi_timing_eps, rsi_timing_dir, full_omni, processor, device=dev, dtype=dtype, split_name="rsi_timing")

            # 2. Post-projector [L, 2048] barge_seqs (AudioProjector is frozen -> reuse read-only Stage-3 cache if available)
            stage3_barge_p = READONLY_STAGE3_DIR / "barge_postproj_cache.pt"
            if stage3_barge_p.is_file():
                b_cache = torch.load(stage3_barge_p, map_location="cpu", weights_only=False)
                base_tr_barge = list(b_cache["train"])
                base_va_barge = list(b_cache["val"])
                print(f"[Phase C] Reused frozen-AP post-proj barge cache ({len(base_tr_barge)} train / {len(base_va_barge)} val)", flush=True)
            else:
                base_tr_barge = extract_postproj_barge_seqs(base_train_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="base_train")
                base_va_barge = extract_postproj_barge_seqs(base_val_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="base_val")
    finally:
        del full_omni, processor
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    mixed_tr_listen = list(base_tr_listen)
    if rsi_tr_listen:
        target_rsi = int(round(len(base_tr_listen) * rsi_ratio))
        reps = max(1, min(4, int(math.ceil(target_rsi / float(max(1, len(rsi_tr_listen)))))))
        mixed_tr_listen.extend((rsi_tr_listen * reps)[:target_rsi])

    mixed_tr_barge = list(base_tr_barge)
    if (not eff_freeze_barge) and rsi_tr_barge:
        target_rsi_b = int(round(len(base_tr_barge) * rsi_ratio))
        reps_b = max(1, min(4, int(math.ceil(target_rsi_b / float(max(1, len(rsi_tr_barge)))))))
        mixed_tr_barge.extend((rsi_tr_barge * reps_b)[:target_rsi_b])

    cfg = P1aGateConfigV2()
    cfg.enc_hidden_dim = 2048  # Rust Option B post-projector [L, 2048]

    print(
        f"\n[Phase C] Training DuplexListenGateV2 (warm_start={ws_listen_sd is not None}, lr={eff_listen_lr:.1e}, "
        f"ep={eff_listen_epochs}, anchor_kd={eff_anchor_kd:.2f}, kd_bc={eff_anchor_kd_include_bc}, "
        f"freeze_barge={eff_freeze_barge}, 2-seed val-only selection, {len(mixed_tr_listen)} train "
        f"[{len(base_tr_listen)} base + {len(mixed_tr_listen)-len(base_tr_listen)} RSI] / {len(base_va_listen)} val)...",
        flush=True,
    )
    best_listen_gate = None
    best_listen_hist: Dict[str, Any] = {}
    best_listen_val_score = -1e9
    for seed_off in (0, 101):
        cand_lg, cand_lh = train_listen_gate_v2(
            mixed_tr_listen,
            base_va_listen,
            cfg,
            device=dev,
            epochs=eff_listen_epochs,
            lr=eff_listen_lr,
            concat_prob=0.0,
            bc_pos_weight=23.0,
            init_state_dict=ws_listen_sd,
            anchor_kd_weight=eff_anchor_kd,
            anchor_kd_include_bc=eff_anchor_kd_include_bc,
            seed=seed + seed_off,
            smoke=False,
        )
        val_sc = float(cand_lh.get("best_val_sel_score", -1e9))
        print(f"  [Phase C ListenV2 seed={seed + seed_off}] best_val_sel_score={val_sc:.4f}", flush=True)
        if val_sc > best_listen_val_score:
            best_listen_val_score = val_sc
            best_listen_gate = cand_lg
            best_listen_hist = cand_lh
    assert best_listen_gate is not None
    listen_gate, listen_hist = best_listen_gate, best_listen_hist

    if eff_freeze_barge:
        assert ws_barge_gate is not None and ws_cfg is not None
        barge_gate = ws_barge_gate.to(device=dev, dtype=torch.float32)
        barge_gate.eval()
        for p in barge_gate.parameters():
            p.requires_grad_(False)
        cfg.tau_barge = float(ws_cfg.tau_barge)
        cfg.barge_confirm_chunks = int(ws_cfg.barge_confirm_chunks)
        cfg.barge_min_speaking_chunks = int(ws_cfg.barge_min_speaking_chunks)
        cfg.barge_min_snr_db = float(ws_cfg.barge_min_snr_db)
        cfg.barge_replay_chunks = int(ws_cfg.barge_replay_chunks)
        print(
            f"\n[Phase C] Reusing FROZEN Champion BargeInGateV2(2048) (zero retrain drift: "
            f"tau_barge={cfg.tau_barge}, confirm={cfg.barge_confirm_chunks}, snr>={cfg.barge_min_snr_db} dB).",
            flush=True,
        )
    else:
        print(
            f"\n[Phase C] Training Post-Projector BargeInGateV2(2048) ({len(mixed_tr_barge)} train / {len(base_va_barge)} val)...",
            flush=True,
        )
        barge_gate, _barge_hist = train_and_calibrate_postproj_barge(
            mixed_tr_barge,
            base_va_barge,
            cfg,
            device=dev,
            epochs=barge_epochs,
            seed=seed,
        )

    print("\n[Phase C] Calibrating thresholds strictly on val.jsonl (zero OOD contact)...", flush=True)
    cal = calibrate_v2_strictly_on_val(
        listen_gate,
        barge_gate,
        base_va_listen,
        base_va_barge,
        cfg,
        device=dev,
        freeze_barge_calibration=eff_freeze_barge,
    )

    out_gates_path = out_gates_dir / "candidate_p1a_gates_v2_postproj.safetensors"
    export_info = save_p1a_gates_v2_safetensors(out_gates_path, listen_gate, barge_gate, cfg, dtype=torch.float32)

    summary = {
        "gates_path": str(out_gates_path),
        "backbone_ckpt_dir": str(backbone_ckpt_dir),
        "backbone_changed": backbone_changed,
        "warm_start_gates_path": str(warm_start_gates_path) if warm_start_gates_path else None,
        "barge_gate_frozen_from_champion": eff_freeze_barge,
        "listen_anchor_kd_weight": eff_anchor_kd,
        "listen_anchor_kd_include_bc": eff_anchor_kd_include_bc,
        "train_listen_total": len(mixed_tr_listen),
        "train_listen_base": len(base_tr_listen),
        "train_listen_rsi_eff": len(mixed_tr_listen) - len(base_tr_listen),
        "train_barge_total": 0 if eff_freeze_barge else len(mixed_tr_barge),
        "val_listen_count": len(base_va_listen),
        "val_barge_count": len(base_va_barge),
        "export": export_info,
        "val_calibration": cal,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_gates_dir / "phase_c_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
