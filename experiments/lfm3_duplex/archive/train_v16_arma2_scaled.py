#!/usr/bin/env python3
"""Stage-1b V16-ArmA2-Scaled: 3,000-step Arm A2 Training on 5-7.5h Stock Self-Distilled Corpus.

Starts strictly from the clean zero-drift starting line:
  - Unmodified Stock `LFM3-Omni-2B` `DepthDecoder` (`max_abs_diff == 0.0` verified!)
  - `V13a-v2` listening base (`LM LoRA` r=32/alpha=64 on 142 linear layers + FROZEN `AudioProjector` 5.77M)
  - 100% zero-voice-shift Stock official female self-distilled corpus (0 Magpie calls)

Fixed Arm A2 recipe:
  - LM LoRA r=32, alpha=64 (`lm_lr = 6.0e-5`, cosine with 100-step warmup, 3,000 steps)
  - DepthDecoder LoRA r=16, alpha=32 (22 linear layers ONLY, `depth_embeddings` 100% FROZEN,
    `depth_lr = 1.5e-5` = 0.25x `lm_lr`, explicit L2 origin anchor `5e-3`)
  - `audio_loss_weight = 1.0`, `cb0_weight = 1.5`, `eos_frame_weight = 0.50`
  - Frozen-Stock KL (`sqa_kl = 0.55`, `text_qa KL = 0.85`), Listener OPF (`lam = 0.25`, 0 runtime params)
  - 17% official `audio` mode Chinese TTS replay + 17% streaming Chinese ASR replay

Guardrails & Probes:
  - Every 500 steps: held-out val losses + 4-sentence official `audio` mode CER (`< 0.05` hard redline for `best`)
  - Every 1,000 steps (`1000 / 2000 / 3000`): diagnostic-only `TTS01-05` (`seed=42`, `interleaved`) convergence probe.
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
from safetensors.torch import load_file as load_safetensors
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1_zh_qa_dataset import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT
from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from build_v16_arma2_scaled_dataset import DEFAULT_CANARY_META, build_extended_leakage_guard
from build_v16_arma_dataset import OFFICIAL_TTS_ZH_FEMALE, check_text_leakage
from duplex_jepa_opf import DuplexOpfConfig, ListenerCrossModalOPFHead
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, MODEL_DIR, _extract_valid_frames
from eval_v13a_midpoint import extract_pre_projector_stream_768, run_nothink_audio_text_gen
from eval_zh_duplex import zh_cer
import local_hooks as LH
import run_diag as RD
from train_v13a_listener import verify_audio_projector_stock_schema
from train_v16_arma import (
    ArmAPromptBuilder,
    _depth_decoder_max_abs_diff,
    compute_arma_loss,
    evaluate_arma_val,
    evaluate_official_audio_redline,
    save_arma_checkpoint,
)
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V13A_V2_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a_v2" / "best"
DEFAULT_SCALED_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma2_scaled" / "dataset"
DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma2_scaled" / "ckpt_v16_scaled"

SCALED_POOL_WEIGHTS: Dict[str, float] = {
    "arma_open_sqa": 0.26,
    "arma_base_sqa": 0.11,
    "arma_tts_interleaved": 0.15,
    "arma_official_audio_tts": 0.17,
    "asr_base_minimax": 0.08,
    "asr_mm": 0.05,
    "asr_human": 0.04,
    "text_qa": 0.11,
    "human_nothink_mixed_bridge": 0.03,
}
assert abs(sum(SCALED_POOL_WEIGHTS.values()) - 1.0) < 1e-6


def load_scaled_arma_datasets(
    scaled_dataset_dir: Path,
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

    sqa_train = _load(scaled_dataset_dir / "arma_sqa_train.jsonl")
    sqa_val = _load(scaled_dataset_dir / "arma_sqa_val.jsonl")
    tts_train = _load(scaled_dataset_dir / "arma_tts_train.jsonl")
    tts_val = _load(scaled_dataset_dir / "arma_tts_val.jsonl")

    mm_train = _load(v13_dataset_dir / "minimind_train.jsonl")
    hum_devnas = _load(v13_dataset_dir / "human_disjoint.jsonl")
    base_train = _load(base_dataset_dir / "train.jsonl")
    base_val = _load(base_dataset_dir / "val.jsonl")

    enc_cache: Dict[str, torch.Tensor] = {}
    enc_cache.update(torch.load(base_dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "minimind_5k_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "human_disjoint_enc_cache.pt", map_location="cpu", weights_only=True))

    codec_cache: Dict[str, torch.Tensor] = torch.load(
        scaled_dataset_dir / "arma_stock_codec_cache.pt", map_location="cpu", weights_only=True
    )

    exact_norms, banned_subs, bench_norms = build_extended_leakage_guard(canary_meta_path)
    pools: Dict[str, List[Dict[str, Any]]] = {k: [] for k in SCALED_POOL_WEIGHTS}
    human_pool: List[Dict[str, Any]] = []

    for r in sqa_train:
        row = {
            "id": r["id"],
            "task": "speech_qa_nothink",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": r["stock_codec_id"],
            "source": r.get("source", r["kind"]),
        }
        if r["kind"] == "open_sqa":
            pools["arma_open_sqa"].append(row)
        else:
            pools["arma_base_sqa"].append(row)

        pools["arma_tts_interleaved"].append({
            "id": f"itts_{r['id']}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": r["stock_codec_id"],
        })
        pools["arma_official_audio_tts"].append({
            "id": f"oatts_{r['id']}",
            "task": "official_audio_tts",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
            "asst_codec_id": r["stock_codec_id"],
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

    for r in tts_train:
        # Up-weight dedicated phonetic & backchannel TTS 2x in interleaved & official audio pools
        for rep_i in range(2):
            pools["arma_tts_interleaved"].append({
                "id": f"itts_{rep_i}_{r['id']}",
                "task": "zh_tts_interleaved",
                "clip_id": None,
                "user_text": r["assistant_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": TTS_INTERLEAVED_ZH_SYS,
                "asst_codec_id": r["stock_codec_id"],
            })
            pools["arma_official_audio_tts"].append({
                "id": f"oatts_{rep_i}_{r['id']}",
                "task": "official_audio_tts",
                "clip_id": None,
                "user_text": r["assistant_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
                "asst_codec_id": r["stock_codec_id"],
            })

    for r in mm_train:
        ut = str(r.get("user_text") or "")
        if check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is not None:
            continue
        pools["asr_mm"].append({
            "id": f"v16s_asr_{r['clip_id']}",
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
            "id": f"v16s_hasr_{r['clip_id']}",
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
            "id": f"v16s_hbr_{hr['clip_id']}",
            "task": "human_nothink_mixed_bridge",
            "clip_id": hr["clip_id"],
            "user_text": hr["user_text"],
            "assistant_text": "",
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    val_rows: List[Dict[str, Any]] = []
    for r in sqa_val:
        val_rows.append({
            "id": r["id"],
            "task": "speech_qa_nothink",
            "val_group": "arma_sqa",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": r["stock_codec_id"],
        })
    for r in tts_val:
        val_rows.append({
            "id": f"val_itts_{r['id']}",
            "task": "zh_tts_interleaved",
            "val_group": "arma_tts_interleaved",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": r["stock_codec_id"],
        })
        val_rows.append({
            "id": f"val_oatts_{r['id']}",
            "task": "official_audio_tts",
            "val_group": "arma_official_audio",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
            "asst_codec_id": r["stock_codec_id"],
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
        "val_counts": {
            vg: sum(1 for r in val_rows if r["val_group"] == vg)
            for vg in sorted(set(r["val_group"] for r in val_rows))
        },
        "sampling_weights": SCALED_POOL_WEIGHTS,
    }
    return pools, val_rows, enc_cache, codec_cache, stats


@torch.no_grad()
def run_tts5_diagnostic_probe(
    full_omni: Any,
    processor: Any,
    lora_wrapper: DuplexT1LoRAModel,
    stock_ap_ref: Dict[str, torch.Tensor],
    v13_ap_ref: Dict[str, torch.Tensor],
    codec: Any,
    device: str,
    dtype: torch.dtype,
    seed: int = 42,
) -> Dict[str, Any]:
    """Diagnostic-only `TTS01-05` (`seed=42`, `interleaved`) convergence probe (NOT used for checkpoint selection)."""
    lora_wrapper.eval()
    full_omni.eval()
    eos_code = int(full_omni.config.audio_eos_code)

    items: List[Tuple[str, str, np.ndarray, int, bool]] = []
    for tid, sent in FIXED_TTS_OOD_SENTENCES:
        conv = [
            {"role": "system", "content": TTS_INTERLEAVED_ZH_SYS},
            {"role": "user", "content": sent},
        ]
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
        items.append((tid, sent, pcm16, len(frames), hit_eos))

    # Score via unmodified frozen Stock ASR
    lora_wrapper._set_lora_enabled(False)
    full_omni.model.audio_projector.load_state_dict(
        {k: v.to(device=device, dtype=dtype) for k, v in stock_ap_ref.items()}, strict=True
    )
    per_sent: Dict[str, Any] = {}
    cers: List[float] = []
    try:
        for tid, sent, pcm16, nf, hit_eos in items:
            hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, pcm16, device=device) if nf > 0 else ""
            cer = round(float(zh_cer(sent, hyp)), 4) if nf > 0 else 1.0
            cers.append(cer)
            per_sent[tid] = {"frames": nf, "hit_eos": hit_eos, "cer": cer, "asr": hyp}
    finally:
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=device, dtype=dtype) for k, v in v13_ap_ref.items()}, strict=True
        )
        lora_wrapper._set_lora_enabled(True)

    return {
        "tts5_seed42_cer_mean": round(float(np.mean(cers)), 4),
        "tts5_seed42_cer_median": round(float(np.median(cers)), 4),
        "per_sentence": per_sent,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1b V16-ArmA2-Scaled (3,000-step Arm A2 Trainer).")
    parser.add_argument("--v13a-ckpt", type=Path, default=DEFAULT_V13A_V2_CKPT)
    parser.add_argument("--scaled-dataset-dir", type=Path, default=DEFAULT_SCALED_DATASET)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--canary-meta", type=Path, default=DEFAULT_CANARY_META)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lr", type=float, default=6.0e-5)
    parser.add_argument("--depth-lr", type=float, default=1.5e-5)
    parser.add_argument("--depth-rank", type=int, default=16)
    parser.add_argument("--depth-alpha", type=float, default=32.0)
    parser.add_argument("--depth-l2-anchor", type=float, default=5e-3)
    parser.add_argument("--opf-lr", type=float, default=1.5e-4)
    parser.add_argument("--audio-loss-weight", type=float, default=1.0)
    parser.add_argument("--eos-frame-weight", type=float, default=0.50)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--sqa-kl-alpha", type=float, default=0.55)
    parser.add_argument("--lam-listener-opf", type=float, default=0.25)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--probe-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    pools, val_rows, enc_cache, codec_cache, data_stats = load_scaled_arma_datasets(
        args.scaled_dataset_dir, args.v13_dataset_dir, args.base_dataset_dir, args.canary_meta, args.seed
    )
    print(f"[V16-Scaled] Loaded datasets: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    v13_cfg = json.loads((args.v13a_ckpt / "v13_config.json").read_text(encoding="utf-8"))
    assert not v13_cfg.get("depth_decoder_file")

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    stock_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    stock_ap_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(v13_cfg["lm_lora_rank"]),
        alpha=float(v13_cfg["lm_lora_alpha"]),
        depth_decoder=full_omni.model.depth_decoder,
        depth_lora_rank=args.depth_rank,
        depth_lora_alpha=args.depth_alpha,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    lm_sd = load_safetensors(str(args.v13a_ckpt / v13_cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    ap_sd = load_safetensors(str(args.v13a_ckpt / v13_cfg["audio_projector_file"]), device="cpu")
    full_omni.model.audio_projector.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in ap_sd.items()}, strict=True
    )
    full_omni.model.audio_projector.eval()
    for p in full_omni.model.audio_projector.parameters():
        p.requires_grad_(False)
    v13_ap_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
    assert verify_audio_projector_stock_schema(full_omni.model.audio_projector)["passed"]

    dd_diff_0 = _depth_decoder_max_abs_diff(full_omni.model.depth_decoder, stock_dd_ref)
    dd_emb_trainable = sum(p.numel() for p in full_omni.model.depth_decoder.depth_embeddings.parameters() if p.requires_grad)
    dd_total_trainable = sum(p.numel() for p in full_omni.model.depth_decoder.parameters() if p.requires_grad)
    assert dd_diff_0 == 0.0 and dd_emb_trainable == 0 and len(lora_wrapper.depth_loras) == 22

    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    redline_0 = evaluate_official_audio_redline(
        full_omni, processor, lora_wrapper, stock_ap_ref, v13_ap_ref, codec, dev, dtype, seed=42
    )
    print(
        f"[V16-Scaled] Clean starting line verified: DD max_diff={dd_diff_0} | dd_trainable={dd_total_trainable:,} "
        f"(depth_embeddings=0) | official_4sent_cer={redline_0['official_audio_4sent_cer_mean']:.4f}",
        flush=True,
    )

    builder = ArmAPromptBuilder(processor, full_omni.config)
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

    lm_params: List[nn.Parameter] = [p for lmap in lora_wrapper.loras.values() for l in lmap.values() for p in (l.lora_a, l.lora_b)]
    dd_params: List[nn.Parameter] = [p for l in lora_wrapper.depth_loras.values() for p in (l.lora_a, l.lora_b)]
    opf_params = [p for p in listener_opf.parameters() if p.requires_grad]
    lm_param_cnt = sum(p.numel() for p in lm_params)
    dd_param_cnt = sum(p.numel() for p in dd_params)

    optimizer = torch.optim.AdamW([
        {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
        {"params": dd_params, "lr": args.depth_lr, "weight_decay": args.weight_decay, "name": "depth_lora"},
        {"params": opf_params, "lr": args.opf_lr, "weight_decay": 0.0, "name": "opf"},
    ])
    all_trainable = lm_params + dd_params + opf_params

    def _lr_scale(step: int, total: int, warmup: int) -> float:
        if step <= warmup:
            return float(step) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def _sel_score(vm: Dict[str, float]) -> float:
        return round(
            0.50 * vm["val_interleaved_sqa_audio"]
            + 0.30 * vm["val_interleaved_tts_audio"]
            + 0.10 * vm["val_sqa_kl"]
            + 0.10 * vm["val_asr_loss"],
            4,
        )

    val0 = evaluate_arma_val(
        full_omni, lora_wrapper, builder, val_rows, enc_cache, codec_cache, dev, dtype,
        audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
        kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
        listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
        lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
    )
    print(f"[V16-Scaled] step=0 val={json.dumps(val0, ensure_ascii=False)}", flush=True)

    best_score = float("inf")
    best_step = -1
    history: List[Dict[str, Any]] = [
        {"step": 0, "val": val0, "sel_score": _sel_score(val0), "official_audio_redline": redline_0}
    ]

    pool_names = list(SCALED_POOL_WEIGHTS.keys())
    pool_probs = [SCALED_POOL_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + 303)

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

    w_txt, w_kl, w_iaud, w_oaud, w_c0, w_ddl2 = [], [], [], [], [], []
    t_train = time.perf_counter()

    for step in range(1, args.steps + 1):
        lora_wrapper.train()
        full_omni.model.depth_decoder.train()
        listener_opf.train()

        sc = _lr_scale(step, args.steps, args.warmup_steps)
        for g in optimizer.param_groups:
            if g["name"] == "lm_lora":
                g["lr"] = args.lm_lr * sc
            elif g["name"] == "depth_lora":
                g["lr"] = args.depth_lr * sc
            elif g["name"] == "opf":
                g["lr"] = args.opf_lr * sc

        optimizer.zero_grad(set_to_none=True)
        valid_micro = 0
        for _ in range(args.grad_accum):
            row = _next_row()
            out = compute_arma_loss(
                full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
                update_opf_bank=True,
            )
            if not torch.isfinite(out["loss"]):
                continue
            (out["loss"] / float(args.grad_accum)).backward()
            valid_micro += 1
            w_txt.append(out["text_loss"])
            if out["kl_loss"] is not None:
                w_kl.append(out["kl_loss"])
            if out["audio_loss"] is not None:
                if row["task"] == "official_audio_tts":
                    w_oaud.append(out["audio_loss"])
                else:
                    w_iaud.append(out["audio_loss"])
                w_c0.append(out["audio_cb0_loss"])

        if args.depth_l2_anchor > 0.0 and valid_micro > 0:
            l2_reg = torch.zeros((), device=dev, dtype=torch.float32)
            for lora in lora_wrapper.depth_loras.values():
                delta = (lora.lora_b @ lora.lora_a) * lora.scale
                l2_reg = l2_reg + delta.pow(2).sum()
            (args.depth_l2_anchor * l2_reg).backward()
            w_ddl2.append(float(l2_reg.detach().item()))

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            optimizer.step()
            listener_opf.after_optimizer_step(step)

        if step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t_train
            print(
                f"  [V16-Scaled step {step:4d}/{args.steps}] lr_sc={sc:.3f} txt={sum(w_txt)/max(1,len(w_txt)):.4f} "
                f"kl={sum(w_kl)/max(1,len(w_kl)) if w_kl else 0:.4f} "
                f"iaud={sum(w_iaud)/max(1,len(w_iaud)) if w_iaud else 0:.4f} "
                f"oaud={sum(w_oaud)/max(1,len(w_oaud)) if w_oaud else 0:.4f} "
                f"cb0={sum(w_c0)/max(1,len(w_c0)) if w_c0 else 0:.4f} "
                f"ddl2={sum(w_ddl2)/max(1,len(w_ddl2)) if w_ddl2 else 0:.4f} ({el:.1f}s)",
                flush=True,
            )
            w_txt.clear(); w_kl.clear(); w_iaud.clear(); w_oaud.clear(); w_c0.clear(); w_ddl2.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_arma_val(
                full_omni, lora_wrapper, builder, val_rows, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
            )
            rl = evaluate_official_audio_redline(
                full_omni, processor, lora_wrapper, stock_ap_ref, v13_ap_ref, codec, dev, dtype, seed=42
            )
            dd_diff = _depth_decoder_max_abs_diff(full_omni.model.depth_decoder, stock_dd_ref)
            dd_emb_diff = _depth_decoder_max_abs_diff(
                full_omni.model.depth_decoder, stock_dd_ref, only_prefix="depth_embeddings."
            )
            assert dd_emb_diff == 0.0, f"depth_embeddings drifted! max_abs_diff={dd_emb_diff}"

            probe_tts5: Optional[Dict[str, Any]] = None
            if step % args.probe_every == 0 or step == args.steps:
                probe_tts5 = run_tts5_diagnostic_probe(
                    full_omni, processor, lora_wrapper, stock_ap_ref, v13_ap_ref, codec, dev, dtype, seed=42
                )

            sc_val = _sel_score(vm)
            probe_str = f" | diag_tts5_s42={probe_tts5['tts5_seed42_cer_mean']:.4f}" if probe_tts5 else ""
            print(
                f"  [V16-Scaled VAL step {step}] sel={sc_val:.4f} "
                f"sqa_a={vm['val_interleaved_sqa_audio']:.4f} itts_a={vm['val_interleaved_tts_audio']:.4f} "
                f"oaud={vm['val_official_audio']:.4f} kl={vm['val_sqa_kl']:.4f} asr={vm['val_asr_loss']:.4f} | "
                f"official_4sent_cer={rl['official_audio_4sent_cer_mean']:.4f} pass<0.05={rl['redline_pass_lt_0p05']} "
                f"dd_diff={dd_diff:.5f}{probe_str}",
                flush=True,
            )
            entry = {
                "step": step,
                "val": vm,
                "sel_score": sc_val,
                "official_audio_redline": rl,
                "dd_max_abs_diff": dd_diff,
                "dd_emb_max_abs_diff": dd_emb_diff,
            }
            if probe_tts5 is not None:
                entry["diagnostic_tts5_seed42"] = probe_tts5
            history.append(entry)

            if bool(rl["redline_pass_lt_0p05"]) and sc_val < best_score:
                best_score = sc_val
                best_step = step
                save_arma_checkpoint(
                    args.out_dir / "best", lora_wrapper, full_omni.model.audio_projector,
                    arm="v16_arma2_scaled", step=step, val_metrics=vm, redline_metrics=rl,
                    dd_max_diff=dd_diff, dd_emb_max_diff=dd_emb_diff,
                    lm_param_cnt=lm_param_cnt, dd_param_cnt=dd_param_cnt,
                    args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                )
                print(
                    f"  [V16-Scaled BEST] Saved best at step {step} (sel={best_score:.4f}, "
                    f"official_cer={rl['official_audio_4sent_cer_mean']:.4f})",
                    flush=True,
                )

            # Flush history incrementally at every eval point
            (args.out_dir / "train_history.json").write_text(
                json.dumps(
                    {
                        "arm": "v16_arma2_scaled",
                        "best_step": best_step,
                        "best_sel_score": best_score if best_step >= 0 else None,
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                        "data_stats": data_stats,
                        "history": history,
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )

    last_h = history[-1]
    save_arma_checkpoint(
        args.out_dir / "final", lora_wrapper, full_omni.model.audio_projector,
        arm="v16_arma2_scaled", step=args.steps, val_metrics=last_h["val"], redline_metrics=last_h["official_audio_redline"],
        dd_max_diff=float(last_h.get("dd_max_abs_diff", 0.0)),
        dd_emb_max_diff=float(last_h.get("dd_emb_max_abs_diff", 0.0)),
        lm_param_cnt=lm_param_cnt, dd_param_cnt=dd_param_cnt,
        args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    print(f"\n[V16-Scaled DONE] best_step={best_step} best_sel={best_score:.4f} elapsed={round(time.perf_counter()-t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
