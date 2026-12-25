#!/usr/bin/env python3
"""Stage 14a (`V14a`): 100% Frozen `V13a-v2` LM + `AudioProjector`, Full `83.90M DepthDecoder` Alignment.

Trains ONLY the full `83.90M DepthDecoder` (all 64 tensors including `24.8M depth_embeddings`,
fp32 master weights, verified 1:1 with stock `model.safetensors`) on the combined ~7-8h single-voice
`Calm_Woman` 12-codebook corpus:
  - ~2,200 new open-domain Stock-distilled `Calm_Woman` speech QA pairs (`v14_open_train.jsonl`)
  - 613 existing zero-leakage `Calm_Woman` speech QA pairs (`stage1b_scaled_v11`)
  - ~2,820 combined `Calm_Woman` TTS anchors (621 high-phonetic + 2,200 Stock-distilled replies!)

LM LoRA & `AudioProjector` from `V13a-v2/best` are 100% frozen (`requires_grad=False`, `torch.no_grad()`
LM forward) -> mathematically 0 semantic drift and 0 `E09` ASR drift, while aligning `DepthDecoder`
directly onto `V13a-v2`'s exact open-domain `<|audio_out|>` latent manifold!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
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

from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from duplex_jepa_opf import DuplexOpfConfig, SpeakerTemporalOPFHead
from train_stage1b_interleaved import MODEL_DIR, _sha256_file
from train_stage1b_v11_b4a import verify_depth_decoder_stock_schema
from train_stage1b_v12_jepa import NoThinkPromptBuilder
from train_v13a_listener import verify_audio_projector_stock_schema
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V13A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a_v2" / "best"
DEFAULT_DD_INIT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_jepa_devnas_v12" / "ckpt_v12_b_nothink_opf" / "best"
DEFAULT_V14_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "dataset"
DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "ckpt_v14a"

V14A_POOL_WEIGHTS: Dict[str, float] = {
    "v14_open_sqa": 0.50,
    "base_sqa": 0.15,
    "v14_open_tts": 0.20,
    "base_tts": 0.15,
}


def load_v14a_audio_corpus(
    v14_dataset_dir: Path,
    v13_dataset_dir: Path,
    base_dataset_dir: Path,
    seed: int,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, Any]],
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    Dict[str, Any],
]:
    open_train = [
        json.loads(l) for l in (v14_dataset_dir / "v14_open_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    open_val = [
        json.loads(l) for l in (v14_dataset_dir / "v14_open_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    base_train = [
        json.loads(l) for l in (base_dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    base_val = [
        json.loads(l) for l in (base_dataset_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]

    enc_cache: Dict[str, torch.Tensor] = {}
    enc_cache.update(torch.load(base_dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "minimind_5k_enc_cache.pt", map_location="cpu", weights_only=True))

    codec_cache: Dict[str, torch.Tensor] = {}
    codec_cache.update(torch.load(base_dataset_dir / "asst_codec_cache.pt", map_location="cpu", weights_only=True))
    codec_cache.update(torch.load(v14_dataset_dir / "v14_asst_codec_cache.pt", map_location="cpu", weights_only=True))

    pools: Dict[str, List[Dict[str, Any]]] = {k: [] for k in V14A_POOL_WEIGHTS}

    for r in open_train:
        row = dict(r)
        row["task"] = "speech_qa_nothink"
        pools["v14_open_sqa"].append(row)
        # Dual-use every Stock-distilled Calm_Woman clip as a pure-text TTS anchor too!
        pools["v14_open_tts"].append({
            "id": f"v14_tts_{row['clip_id']}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "user_text": row["assistant_text"],
            "assistant_text": row["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": row["asst_codec_id"],
        })

    for r in base_train:
        row = dict(r)
        if row["task"] == "speech_qa_interleaved":
            row["task"] = "speech_qa_nothink"
            pools["base_sqa"].append(row)
        elif row["task"] == "zh_tts_interleaved":
            pools["base_tts"].append(row)

    val_rows: List[Dict[str, Any]] = []
    for r in open_val:
        row = dict(r)
        row["task"] = "speech_qa_nothink"
        row["val_group"] = "v14_open_sqa"
        val_rows.append(row)
    for r in base_val:
        row = dict(r)
        if row["task"] == "speech_qa_interleaved":
            row["task"] = "speech_qa_nothink"
            row["val_group"] = "base_sqa"
            val_rows.append(row)
        elif row["task"] == "zh_tts_interleaved":
            row["val_group"] = "base_tts"
            val_rows.append(row)

    rng = random.Random(seed)
    for k in pools:
        rng.shuffle(pools[k])

    stats = {
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "val_counts": {
            "v14_open_sqa": sum(1 for r in val_rows if r["val_group"] == "v14_open_sqa"),
            "base_sqa": sum(1 for r in val_rows if r["val_group"] == "base_sqa"),
            "base_tts": sum(1 for r in val_rows if r["val_group"] == "base_tts"),
        },
        "total_codec_clips": len(codec_cache),
        "sampling_weights": V14A_POOL_WEIGHTS,
    }
    return pools, val_rows, enc_cache, codec_cache, stats


def compute_v14a_depth_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    cb0_weight: float = 1.5,
    eos_frame_weight: float = 1.0,
    speaker_opf: Optional[SpeakerTemporalOPFHead] = None,
    lam_speaker_opf: float = 0.05,
    rng_gen: Optional[torch.Generator] = None,
) -> Dict[str, Any]:
    embed_layer = full_omni.language_model.embed_tokens
    n_audio_in = 0
    enc_768: Optional[torch.Tensor] = None
    if row.get("clip_id"):
        enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        n_audio_in = int(enc_768.shape[0])

    asst_frames = codec_cache[str(row["asst_codec_id"])]
    input_ids_list, _, audio_in_start, _, audio_out_codes = builder.build_nothink_example(
        row, n_audio_in=n_audio_in, asst_frames=asst_frames
    )
    assert audio_out_codes is not None and int(audio_out_codes.shape[0]) > 0

    ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    codes_dev = audio_out_codes.to(device=device)

    # 100% frozen LM + frozen AudioProjector forward under torch.no_grad()!
    with torch.no_grad():
        inputs_embeds = embed_layer(ids_t).clone()
        if enc_768 is not None and audio_in_start is not None:
            audio_in_embeds = full_omni.model.audio_projector(enc_768).to(dtype=inputs_embeds.dtype)
            inputs_embeds[0, audio_in_start : audio_in_start + n_audio_in] = audio_in_embeds
        out_pos = (ids_t[0] == builder.audio_out_token_id).nonzero(as_tuple=False).squeeze(-1)
        inputs_embeds[0, out_pos] = full_omni.model.get_audio_out_embeds(codes_dev).to(dtype=inputs_embeds.dtype)
        attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
        hidden = lora_wrapper.forward_hidden(
            inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
        )
        latents_f32 = hidden[0, out_pos - 1].detach().float()

    n_frames = int(codes_dev.shape[0])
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

    total_loss = audio_loss
    sopf_pred_val: Optional[float] = None
    if speaker_opf is not None and lam_speaker_opf > 0.0:
        s_out = speaker_opf.compute_loss(latents_f32)
        if s_out is not None:
            total_loss = total_loss + float(lam_speaker_opf) * s_out["total"]
            sopf_pred_val = float(s_out["prediction"].detach().item())

    return {
        "loss": total_loss,
        "audio_loss": float(audio_loss.detach().item()),
        "cb0_loss": cb0_val,
        "cb1_11_loss": cb1_val,
        "speaker_opf_pred": sopf_pred_val,
    }


@torch.no_grad()
def evaluate_v14a_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    cb0_weight: float,
    eos_frame_weight: float,
    speaker_opf: Optional[SpeakerTemporalOPFHead],
) -> Dict[str, float]:
    full_omni.model.depth_decoder.eval()
    if speaker_opf is not None:
        speaker_opf.eval()
    gen = torch.Generator(device="cpu").manual_seed(987654321)
    g_open, g_bsqa, g_btts, g_c0 = [], [], [], []
    for row in val_rows:
        out = compute_v14a_depth_loss(
            full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, device, dtype,
            cb0_weight=cb0_weight, eos_frame_weight=eos_frame_weight,
            speaker_opf=speaker_opf, lam_speaker_opf=0.0, rng_gen=gen,
        )
        vg = str(row["val_group"])
        if vg == "v14_open_sqa":
            g_open.append(out["audio_loss"])
        elif vg == "base_sqa":
            g_bsqa.append(out["audio_loss"])
        elif vg == "base_tts":
            g_btts.append(out["audio_loss"])
        g_c0.append(out["cb0_loss"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_open, m_bsqa, m_btts = _m(g_open), _m(g_bsqa), _m(g_btts)
    combined = round(0.45 * m_open + 0.25 * m_bsqa + 0.30 * m_btts, 4)
    return {
        "val_open_sqa_audio_loss": m_open,
        "val_base_sqa_audio_loss": m_bsqa,
        "val_base_tts_audio_loss": m_btts,
        "val_all_cb0_loss": _m(g_c0),
        "val_combined_audio_loss": combined,
    }


def save_v14a_checkpoint(
    out_dir: Path,
    v13a_ckpt: Path,
    dd_init_ckpt: Path,
    depth_decoder: nn.Module,
    speaker_opf: Optional[SpeakerTemporalOPFHead],
    *,
    v13a_cfg: Dict[str, Any],
    dd_schema: Dict[str, Any],
    step: int,
    metrics: Dict[str, Any],
    args_dict: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy frozen V13a-v2 LM adapter & AudioProjector so ckpt_v14a/best is 100% self-contained
    shutil.copy2(v13a_ckpt / v13a_cfg["lm_adapter_file"], out_dir / "lm_adapter.safetensors")
    ap_file = None
    if v13a_cfg.get("audio_projector_file"):
        shutil.copy2(v13a_ckpt / v13a_cfg["audio_projector_file"], out_dir / "audio_projector.safetensors")
        ap_file = "audio_projector.safetensors"
    if (v13a_ckpt / "jepa_opf_listener.pt").is_file():
        shutil.copy2(v13a_ckpt / "jepa_opf_listener.pt", out_dir / "jepa_opf_listener.pt")

    dd_tensors = {
        k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        for k, v in depth_decoder.state_dict().items()
    }
    dd_path = out_dir / "depth_decoder.safetensors"
    save_safetensors(dd_tensors, str(dd_path))

    if speaker_opf is not None:
        torch.save(
            {"speaker_opf": {k: v.detach().cpu() for k, v in speaker_opf.state_dict().items()}},
            out_dir / "jepa_opf_speaker.pt",
        )

    cfg = {
        "format": "lfm3-v14-route-a-v1",
        "arm": "v14a_frozen_lm_depth_align",
        "base_model": str(MODEL_DIR),
        "v13a_source_ckpt": str(v13a_ckpt),
        "depth_decoder_init_ckpt": str(dd_init_ckpt),
        "lm_lora_rank": int(v13a_cfg["lm_lora_rank"]),
        "lm_lora_alpha": float(v13a_cfg["lm_lora_alpha"]),
        "lm_adapter_file": "lm_adapter.safetensors",
        "lm_adapter_sha256": _sha256_file(out_dir / "lm_adapter.safetensors"),
        "lm_frozen_in_stage": True,
        "audio_projector_tuned": ap_file is not None,
        "audio_projector_file": ap_file,
        "audio_projector_params": int(v13a_cfg.get("audio_projector_params", 0)),
        "depth_decoder_file": "depth_decoder.safetensors",
        "depth_decoder_sha256": _sha256_file(dd_path),
        "depth_decoder_size_mb": round(dd_path.stat().st_size / (1024.0 * 1024.0), 2),
        "depth_decoder_params": int(dd_schema["total_params"]),
        "depth_decoder_tensors": int(dd_schema["num_tensors"]),
        "depth_decoder_schema_verified": bool(dd_schema["passed"]),
        "think_bridge": False,
        "use_jepa_opf": True,
        "opf_runtime_overhead_params": 0,
        "step": int(step),
        "val_metrics": metrics,
        "train_args": args_dict,
    }
    (out_dir / "v13_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 14a: Frozen V13a-v2 LM + Full 83.90M DepthDecoder alignment.")
    parser.add_argument("--v13a-ckpt", type=Path, default=DEFAULT_V13A_CKPT)
    parser.add_argument("--dd-init-ckpt", type=Path, default=DEFAULT_DD_INIT)
    parser.add_argument("--v14-dataset-dir", type=Path, default=DEFAULT_V14_DATASET)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--depth-lr", type=float, default=1.5e-4)
    parser.add_argument("--opf-lr", type=float, default=2.0e-4)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--eos-frame-weight", type=float, default=1.0)
    parser.add_argument("--lam-speaker-opf", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1
        args.out_dir = args.out_dir.parent / "ckpt_v14a_smoke"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    pools, val_rows, enc_cache, codec_cache, data_stats = load_v14a_audio_corpus(
        args.v14_dataset_dir, args.v13_dataset_dir, args.base_dataset_dir, args.seed
    )
    print(f"[V14a] Audio corpus loaded: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    v13a_cfg = json.loads((args.v13a_ckpt / "v13_config.json").read_text(encoding="utf-8"))
    dd_cfg_path = args.dd_init_ckpt / "stage1b_v4_config.json"
    if not dd_cfg_path.is_file():
        dd_cfg_path = args.dd_init_ckpt / "v13_config.json"
    dd_cfg = json.loads(dd_cfg_path.read_text(encoding="utf-8"))

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    # Load V13a-v2 LM LoRA & merge+freeze completely (zero LM drift!)
    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(v13a_cfg["lm_lora_rank"]),
        alpha=float(v13a_cfg["lm_lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    lm_sd = load_safetensors(str(args.v13a_ckpt / v13a_cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
    for p in lora_wrapper.parameters():
        p.requires_grad_(False)
    lora_wrapper.eval()

    # Load & freeze V13a-v2 AudioProjector
    if v13a_cfg.get("audio_projector_file"):
        ap_sd = load_safetensors(str(args.v13a_ckpt / v13a_cfg["audio_projector_file"]), device="cpu")
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=dev, dtype=dtype) for k, v in ap_sd.items()}, strict=True
        )
        full_omni.model.audio_projector.eval()
        assert verify_audio_projector_stock_schema(full_omni.model.audio_projector)["passed"]

    # Load & UNFREEZE full 83.90M DepthDecoder in fp32 master weights
    dd_sd = load_safetensors(str(args.dd_init_ckpt / dd_cfg["depth_decoder_file"]), device="cpu")
    depth_decoder = full_omni.model.depth_decoder
    depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_sd.items()}, strict=True)
    depth_decoder.to(device=dev, dtype=torch.float32)
    for p in depth_decoder.parameters():
        p.requires_grad_(True)
    dd_schema = verify_depth_decoder_stock_schema(depth_decoder)
    assert dd_schema["passed"], f"DepthDecoder schema mismatch: {dd_schema}"

    builder = NoThinkPromptBuilder(processor, full_omni.config)
    d_model = int(full_omni.config.text_config.hidden_size)
    opf_cfg = DuplexOpfConfig(
        state_dim=d_model, num_factors=8, factor_dim=d_model // 8,
        qr_retraction_frequency=10, decorrelation_weight=0.10, seed=args.seed,
    )
    speaker_opf = SpeakerTemporalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)

    dd_params = [p for p in depth_decoder.parameters() if p.requires_grad]
    sopf_params = [p for p in speaker_opf.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": dd_params, "lr": args.depth_lr, "weight_decay": args.weight_decay, "name": "depth_decoder"},
        {"params": sopf_params, "lr": args.opf_lr, "weight_decay": 0.0, "name": "speaker_opf"},
    ])
    print(
        f"[V14a] Frozen LM + Frozen AudioProjector | Trainable DepthDecoder={dd_schema['total_params']:,} "
        f"(64 tensors, lr={args.depth_lr}), steps={args.steps}",
        flush=True,
    )

    def _lr_scale(step: int) -> float:
        if step <= args.warmup_steps:
            return float(step) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    val_eval_rows = val_rows[:12] if args.smoke else val_rows
    val0 = evaluate_v14a_val(
        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
        cb0_weight=args.cb0_weight, eos_frame_weight=args.eos_frame_weight, speaker_opf=speaker_opf,
    )
    print(f"[V14a] step=0 val={json.dumps(val0, ensure_ascii=False)}", flush=True)
    best_val = float(val0["val_combined_audio_loss"])
    best_step = 0
    best_metrics = dict(val0)

    pool_names = list(V14A_POOL_WEIGHTS.keys())
    pool_probs = [V14A_POOL_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + 31)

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

    history: List[Dict[str, Any]] = [{"step": 0, "val": val0}]
    w_aud, w_c0, w_c1, w_sopf = [], [], [], []
    t_train = time.perf_counter()

    for step in range(1, args.steps + 1):
        depth_decoder.train()
        speaker_opf.train()
        sc = _lr_scale(step)
        for g in optimizer.param_groups:
            g["lr"] = (args.depth_lr if g["name"] == "depth_decoder" else args.opf_lr) * sc

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            row = _next_row()
            out = compute_v14a_depth_loss(
                full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                cb0_weight=args.cb0_weight, eos_frame_weight=args.eos_frame_weight,
                speaker_opf=speaker_opf, lam_speaker_opf=args.lam_speaker_opf,
            )
            (out["loss"] / float(args.grad_accum)).backward()
            w_aud.append(out["audio_loss"])
            w_c0.append(out["cb0_loss"])
            w_c1.append(out["cb1_11_loss"])
            if out["speaker_opf_pred"] is not None:
                w_sopf.append(out["speaker_opf_pred"])

        torch.nn.utils.clip_grad_norm_(dd_params + sopf_params, max_norm=1.0)
        optimizer.step()
        speaker_opf.after_optimizer_step(step)

        if step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t_train
            print(
                f"  [V14a step {step:4d}/{args.steps}] aud={sum(w_aud)/len(w_aud):.4f} "
                f"cb0={sum(w_c0)/len(w_c0):.4f} cb1_11={sum(w_c1)/len(w_c1):.4f} "
                f"sopf={sum(w_sopf)/max(1,len(w_sopf)):.4f} lr={optimizer.param_groups[0]['lr']:.2e} "
                f"({el:.1f}s, {step/max(el,1e-3):.2f} st/s)",
                flush=True,
            )
            w_aud.clear(); w_c0.clear(); w_c1.clear(); w_sopf.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_v14a_val(
                full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                cb0_weight=args.cb0_weight, eos_frame_weight=args.eos_frame_weight, speaker_opf=speaker_opf,
            )
            print(f"  [V14a VAL step {step}] {json.dumps(vm, ensure_ascii=False)}", flush=True)
            history.append({"step": step, "val": vm})
            if float(vm["val_combined_audio_loss"]) < best_val:
                best_val = float(vm["val_combined_audio_loss"])
                best_step = step
                best_metrics = dict(vm)
                save_v14a_checkpoint(
                    args.out_dir / "best", args.v13a_ckpt, args.dd_init_ckpt,
                    depth_decoder, speaker_opf, v13a_cfg=v13a_cfg, dd_schema=dd_schema,
                    step=step, metrics=vm,
                    args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                )
                print(f"  [V14a BEST] Saved new best at step {step} (val_combined_audio={best_val:.4f})", flush=True)

    summary = {
        "best_step": best_step,
        "best_val": best_metrics,
        "data_stats": data_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[V14a Done] best_step={best_step} best_val={best_metrics} elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
