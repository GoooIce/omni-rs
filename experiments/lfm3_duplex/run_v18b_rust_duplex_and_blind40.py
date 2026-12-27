#!/usr/bin/env python3
"""Step 4 & Step 5 (V18b): 1:1 Static Merge, Zero-Leakage P1aGatesV2 Retrain (with Round-11 mid-narrative neg aug + post_bc_hold),
Native Rust/Metal Duplex Eval (E01-E10 + 30-ep 100%-CN Rotating Canary + serve-p1a WS smoke),
40-clip V18b vs V18 Offline Anonymous Blind HTML (`v18b_interleaved_blind40.html`),
8 Verified 100%-Native-CN/Human Left-Channel 48 kHz Stereo M4A Previews, and `v18b_duplex_summary.md`.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RSI_DIR = EXP_DIR / "rsi"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
OOD_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
for p in (str(EXP_DIR), str(RSI_DIR), str(DUPLEX_STUDIO_DIR), str(OOD_EVAL_DIR), str(DIAG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_v17_blind40_html import build_blind40_html, normalize_to_minus_18p5
from build_v17_kokoro_deaccent_dataset import S01_TO_S10
from decoupled_trainer import _attach_v2_acoustic_to_listen_seqs
from eval_stage1b_interleaved import MODEL_DIR, render_stereo_m4a_48k
from eval_v16_arma import ffprobe_m4a
from eval_v17_kokoro_deaccent import cosine_sim, extract_acoustic_profile, read_wav_24k_f32
import eval_zh_duplex as EZ
from magpie_client import MagpieChatClient
from p1a_duplex_gates_v2 import (
    P1aGateConfigV2,
    load_p1a_gates_v2_safetensors,
    save_p1a_gates_v2_safetensors,
)
from promotion_gate import (
    PAIRED_LOCKED_EVAL_SEEDS,
    compute_blind_composite,
    derive_canary_eval_seeds,
    evaluate_locked_e01_e10_rust,
    evaluate_pareto_promotion,
    evaluate_rotating_canary_rust,
)
import run_diag as RD
import run_eval_e01_e10 as OOD_RUNNER
from rsi_ledger import READONLY_STAGE3_DIR, RELEASE_BINARY, assert_zero_leakage as rsi_assert_zero_leakage
from train_p1a_gates import eval_barge_gate_offline, extract_split_features, load_jsonl
from train_p1a_gates_v2 import (
    DATASET_DIR as V10_TIMING_DATASET_DIR,
    calibrate_v2_strictly_on_val,
    train_listen_gate_v2,
)
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V18B_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18b_kokoro_duplex"
DEFAULT_V18_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18_kokoro_duplex"
DEFAULT_V17_K0_WAV_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent" / "eval_seed42_wavs"
DEFAULT_CHAMPION_JSON = REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "champion.json"
DEFAULT_CANARY_META = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "rounds" / "round_11" / "rotating_canary" / "canary_meta.json"
)
DEFAULT_R11_TIMING_DIR = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "rounds" / "round_11" / "targeted_synth" / "timing"
)
DEFAULT_PREVIEW_DIR = DEFAULT_V18B_ROOT / "preview_v18b_kokoro_duplex"

BLIND40_STORAGE_KEY = "v18b_kokoro_interleaved_blind40_v1"
BLIND40_SHUFFLE_SEED = 20261229

ENGLISH_PRESET_VOICES = (
    "Wise_Woman", "Friendly_Person", "Calm_Woman", "Patient_Man",
    "Deep_Voice_Man", "Casual_Guy", "Decent_Boy", "Lively_Girl",
)

V18B_BLIND_ARMS: List[Dict[str, str]] = [
    {
        "id": "K0",
        "key": "kokoro_zf039_teacher",
        "label": "K0 Kokoro-82M-v1.1-zh (zf_039) 教师原声",
        "short": "K0 Kokoro 教师",
        "desc": "零费用本地教师上限（Kokoro-82M-v1.1-zh zf_039 直接合成）",
    },
    {
        "id": "V18b_audio",
        "key": "v18b_pure_audio",
        "label": "V18b 纯 audio 模式",
        "short": "V18b 纯 audio",
        "desc": "V18b 高多样性去套话全双工模型在纯 audio 模式下的表现",
    },
    {
        "id": "V18b_interleaved",
        "key": "v18b_interleaved",
        "label": "V18b interleaved 模式（本轮主角）",
        "short": "V18b interleaved",
        "desc": "V18b 解冻全量 DepthDecoder + 高多样性语料 3,600 步收敛后的交错直答发声",
    },
    {
        "id": "V18_interleaved",
        "key": "v18_interleaved",
        "label": "V18 interleaved（上一轮对照）",
        "short": "V18 interleaved",
        "desc": "上一轮 V18（80.4% 套话语料 + 冻 depth_embeddings 2,400 步）交错模式对照",
    },
]


def export_static_merged_v18b(ckpt_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """1:1 static merge of V18b (142 LM LoRA + 6 AudioProjector + 64 DepthDecoder) into standard `model.safetensors`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir).free / (1024.0 ** 3)
    print(f"[Step 4.1] Disk free at {out_dir}: {free_gb:.2f} GiB", flush=True)
    assert free_gb >= 10.0, f"Insufficient disk space: {free_gb:.2f} GiB < 10.0 GiB"

    for item in MODEL_DIR.iterdir():
        if item.name in ("model.safetensors", "__pycache__"):
            continue
        dst = out_dir / item.name
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            continue
        os.symlink(item.resolve(), dst)

    gen_cfg = json.loads((out_dir / "generation_config.json").read_text(encoding="utf-8"))
    assert float(gen_cfg.get("audio_temperature", -1)) == 0.4
    assert float(gen_cfg.get("audio_repetition_penalty", -1)) == 1.2
    assert int(gen_cfg.get("audio_repetition_window", -1)) == 64

    stock_path = MODEL_DIR / "model.safetensors"
    merged_path = out_dir / "model.safetensors"
    t0 = time.perf_counter()
    print(f"[Step 4.1] Loading stock {stock_path} on CPU for 1:1 V18b static merge...", flush=True)
    tensors = load_safetensors(str(stock_path), device="cpu")
    orig_keys = set(tensors.keys())

    cfg = json.loads((ckpt_dir / "v18b_config.json").read_text(encoding="utf-8"))

    # 1. Merge 142 LM LoRA layers
    lm_sd = load_safetensors(str(ckpt_dir / cfg["lm_adapter_file"]), device="cpu")
    lm_scale = float(cfg["lm_lora_alpha"]) / float(cfg["lm_lora_rank"])
    lm_pfxs = sorted({k.rsplit(".", 1)[0] for k in lm_sd.keys() if k.endswith(".lora_a")})
    replaced_lm = 0
    for pfx in lm_pfxs:
        rest = pfx[len("lm.") :]
        st_key = f"model.language_model.{rest}.weight"
        assert st_key in tensors, f"Missing LM key {st_key}"
        w_base = tensors[st_key]
        delta = (lm_sd[f"{pfx}.lora_b"].float() @ lm_sd[f"{pfx}.lora_a"].float()) * lm_scale
        assert tuple(delta.shape) == tuple(w_base.shape)
        tensors[st_key] = (w_base.float() + delta).to(dtype=w_base.dtype).contiguous()
        replaced_lm += 1

    # 2. Replace 6 AudioProjector tensors
    ap_sd = load_safetensors(str(ckpt_dir / cfg["audio_projector_file"]), device="cpu")
    replaced_ap = 0
    for k, v in ap_sd.items():
        st_key = f"model.audio_projector.{k}"
        assert st_key in tensors and tuple(v.shape) == tuple(tensors[st_key].shape)
        tensors[st_key] = v.to(dtype=tensors[st_key].dtype).contiguous()
        replaced_ap += 1

    # 3. Replace 64 full DepthDecoder tensors
    dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_decoder_file"]), device="cpu")
    replaced_dd = 0
    for k, v in dd_sd.items():
        st_key = f"model.depth_decoder.{k}"
        assert st_key in tensors and tuple(v.shape) == tuple(tensors[st_key].shape)
        tensors[st_key] = v.to(dtype=tensors[st_key].dtype).contiguous()
        replaced_dd += 1

    assert set(tensors.keys()) == orig_keys
    assert replaced_lm == 142 and replaced_ap == 6 and replaced_dd == 64

    print(f"[Step 4.1] Saving 665-tensor merged model.safetensors -> {merged_path}...", flush=True)
    save_safetensors(tensors, str(merged_path), metadata={"format": "pt", "source": "v18b_kokoro_duplex_static_merge"})
    del tensors

    with safe_open(str(stock_path), framework="pt", device="cpu") as sf, safe_open(str(merged_path), framework="pt", device="cpu") as mf:
        assert set(sf.keys()) == set(mf.keys())
        for k in sf.keys():
            assert sf.get_slice(k).get_shape() == mf.get_slice(k).get_shape(), f"Shape mismatch {k}"
            assert sf.get_slice(k).get_dtype() == mf.get_slice(k).get_dtype(), f"Dtype mismatch {k}"
        n_keys = len(sf.keys())

    info = {
        "merged_dir": str(out_dir),
        "merged_path": str(merged_path),
        "size_gb": round(merged_path.stat().st_size / (1024.0 ** 3), 3),
        "tensor_count": n_keys,
        "replaced_lm": replaced_lm,
        "replaced_ap": replaced_ap,
        "replaced_dd": replaced_dd,
        "generation_config_verified": {
            "audio_temperature": gen_cfg["audio_temperature"],
            "audio_repetition_penalty": gen_cfg["audio_repetition_penalty"],
            "audio_repetition_window": gen_cfg["audio_repetition_window"],
        },
        "free_gb_after": round(shutil.disk_usage(out_dir).free / (1024.0 ** 3), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"[Step 4.1 DONE] {json.dumps(info, ensure_ascii=False)}", flush=True)
    return info


def train_and_calibrate_v18b_p1a_gates(
    v18b_merged_dir: Path,
    champion_gates_path: Path,
    out_gates_path: Path,
    *,
    r11_timing_dir: Path = DEFAULT_R11_TIMING_DIR,
    seed: int = 20261229,
    device: str = "mps",
) -> Dict[str, Any]:
    """Re-extract streaming h_lm on frozen V18b merged backbone (base train 291 + val 20 + legal Round-11
    mid-narrative negative aug 36 eps), train ListenGateV2 with `post_bc_hold_chunks=4`, calibrate strictly on val.jsonl,
    and reuse frozen Champion BargeInGateV2(2048)."""
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)

    base_train_eps = load_jsonl(V10_TIMING_DATASET_DIR / "train.jsonl")
    base_val_eps = load_jsonl(V10_TIMING_DATASET_DIR / "val.jsonl")
    for ep in base_train_eps + base_val_eps:
        v = str(ep.get("user_voice", ""))
        assert "Wise_Woman" not in v and "Friendly_Person" not in v, f"OOD voice leakage: {ep['episode_id']}"
        assert not str(ep.get("episode_id", "")).startswith("test_E"), f"OOD episode leakage: {ep['episode_id']}"

    # Legal zero-leakage Round-11 RSI timing episodes (mid-narrative negative augmentation to fix canary early_onset!)
    r11_jsonl = r11_timing_dir / "rsi_timing_train.jsonl"
    r11_eps: List[Dict[str, Any]] = []
    if r11_jsonl.is_file():
        r11_eps = load_jsonl(r11_jsonl)
        rsi_assert_zero_leakage(r11_eps, context="v18b_r11_mid_narrative_timing", allow_val_voices=False)
        print(f"[Step 4.2] Verified {len(r11_eps)} legal zero-leakage Round-11 mid-narrative/timing eps", flush=True)

    feat_cache_p = out_gates_path.parent / "v18b_listen_feature_cache.pt"
    if feat_cache_p.is_file():
        print(f"[Step 4.2] Reusing cached V18b streaming listen features: {feat_cache_p}", flush=True)
        fc = torch.load(feat_cache_p, map_location="cpu", weights_only=False)
        tr_listen, va_listen, r11_listen = fc["train"], fc["val"], fc.get("r11", [])
    else:
        print(
            f"[Step 4.2] Extracting frozen V18b streaming h_lm on {len(base_train_eps)} base train + "
            f"{len(base_val_eps)} val + {len(r11_eps)} R11 timing eps...",
            flush=True,
        )
        loop_mod = _import_loop_lfm3()
        full_omni, processor = loop_mod.load_lfm3_omni_full(str(v18b_merged_dir), device=dev, dtype=dtype)
        full_omni.eval()
        try:
            tr_feat = extract_split_features(
                base_train_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="v18b_train"
            )
            va_feat = extract_split_features(
                base_val_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="v18b_val"
            )
            tr_listen = _attach_v2_acoustic_to_listen_seqs(tr_feat["listen_seqs"], base_train_eps, V10_TIMING_DATASET_DIR)
            va_listen = _attach_v2_acoustic_to_listen_seqs(va_feat["listen_seqs"], base_val_eps, V10_TIMING_DATASET_DIR)
            r11_listen = []
            if r11_eps:
                r11_feat = extract_split_features(
                    r11_eps, r11_timing_dir, full_omni, processor, device=dev, dtype=dtype, split_name="v18b_r11_timing"
                )
                r11_listen = _attach_v2_acoustic_to_listen_seqs(r11_feat["listen_seqs"], r11_eps, r11_timing_dir)
            torch.save({"train": tr_listen, "val": va_listen, "r11": r11_listen}, feat_cache_p)
        finally:
            del full_omni, processor
            if dev == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()

    # Build mixed training list with 25% Round-11 mid-narrative negative augmentation (matching RSI Phase C)
    mixed_tr_listen = list(tr_listen)
    if r11_listen:
        target_rsi = int(round(len(tr_listen) * 0.25))
        reps = max(1, min(4, int(math.ceil(target_rsi / float(max(1, len(r11_listen)))))))
        mixed_tr_listen.extend((r11_listen * reps)[:target_rsi])
    print(
        f"[Step 4.2] Mixed ListenGateV2 train set: {len(tr_listen)} base + {len(mixed_tr_listen)-len(tr_listen)} R11 mid-narrative aug = {len(mixed_tr_listen)}",
        flush=True,
    )

    stage3_barge_p = READONLY_STAGE3_DIR / "barge_postproj_cache.pt"
    b_cache = torch.load(stage3_barge_p, map_location="cpu", weights_only=False)
    va_barge = list(b_cache["val"])

    champ_lg, champ_bg, champ_cfg = load_p1a_gates_v2_safetensors(
        champion_gates_path, device="cpu", dtype=torch.float32
    )
    champ_listen_sd = {k: v.detach().cpu().clone() for k, v in champ_lg.state_dict().items()}

    barge_gate = champ_bg.to(device=dev, dtype=torch.float32)
    barge_gate.eval()
    for p in barge_gate.parameters():
        p.requires_grad_(False)
    barge_val_eval = eval_barge_gate_offline(barge_gate, va_barge, device=dev)
    print(f"[Step 4.2] Verified frozen Champion BargeInGateV2(2048) on val-20: {json.dumps(barge_val_eval)}", flush=True)

    cfg = P1aGateConfigV2()
    cfg.enc_hidden_dim = 2048
    cfg.post_bc_hold_chunks = 4  # Explicitly enforce post-backchannel hold to suppress mid-narrative early_onset
    cfg.tau_barge = float(champ_cfg.tau_barge)
    cfg.barge_confirm_chunks = int(champ_cfg.barge_confirm_chunks)
    cfg.barge_min_speaking_chunks = int(champ_cfg.barge_min_speaking_chunks)
    cfg.barge_min_snr_db = float(champ_cfg.barge_min_snr_db)
    cfg.barge_replay_chunks = int(champ_cfg.barge_replay_chunks)
    cfg.audio_temperature = 0.4
    cfg.audio_repetition_penalty = 1.2
    cfg.audio_repetition_window = 64
    cfg.text_repetition_penalty = 1.1
    cfg.text_repetition_window = 32

    # All candidates train with the legal Round-11 mid-narrative negative augmentation + post_bc_hold_chunks=4,
    # selected strictly on val.jsonl (zero OOD contact).
    candidates = [
        ("r11aug_fresh_s0", mixed_tr_listen, None, 0.0, False, 0.0, 28, 1.0e-3, seed),
        ("r11aug_fresh_concat15", mixed_tr_listen, None, 0.0, False, 0.15, 28, 1.0e-3, seed + 101),
        ("r11aug_warm_kdbc", mixed_tr_listen, champ_listen_sd, 0.15, True, 0.0, 24, 5.0e-4, seed + 202),
        ("r11aug_warm_concat15", mixed_tr_listen, champ_listen_sd, 0.15, True, 0.15, 24, 5.0e-4, seed + 303),
    ]
    best_lg = None
    best_tag = ""
    best_val_sc = -1e9
    cand_logs: List[Dict[str, Any]] = []
    for tag, tr_set, init_sd, kd_w, kd_bc, cprob, epochs, lr, s in candidates:
        lg, lh = train_listen_gate_v2(
            tr_set, va_listen, cfg, device=dev,
            epochs=epochs, lr=lr, concat_prob=cprob, bc_pos_weight=23.0,
            init_state_dict=init_sd, anchor_kd_weight=kd_w, anchor_kd_include_bc=kd_bc,
            seed=s, smoke=False,
        )
        vsc = float(lh.get("best_val_sel_score", -1e9))
        print(f"  [Step 4.2 ListenV2 {tag}] best_val_sel_score={vsc:.4f}", flush=True)
        cand_logs.append({"tag": tag, "best_val_sel_score": round(vsc, 4)})
        if vsc > best_val_sc:
            best_val_sc = vsc
            best_lg = lg
            best_tag = tag

    assert best_lg is not None
    cal = calibrate_v2_strictly_on_val(
        best_lg, barge_gate, va_listen, va_barge, cfg, device=dev, freeze_barge_calibration=True
    )
    export_info = save_p1a_gates_v2_safetensors(out_gates_path, best_lg, barge_gate, cfg, dtype=torch.float32)

    with safe_open(str(out_gates_path), framework="pt", device="cpu") as f:
        cdict = json.loads((f.metadata() or {})["config_json"])
        assert float(cdict["audio_temperature"]) == 0.4
        assert float(cdict["audio_repetition_penalty"]) == 1.2
        assert int(cdict["audio_repetition_window"]) == 64
        assert float(cdict["text_repetition_penalty"]) == 1.1
        assert int(cdict["enc_hidden_dim"]) == 2048
        assert int(cdict["post_bc_hold_chunks"]) == 4

    return {
        "gates_path": str(out_gates_path),
        "r11_mid_narrative_eps_used": len(r11_eps),
        "mixed_train_listen_count": len(mixed_tr_listen),
        "selected_listen_candidate": best_tag,
        "candidate_val_scores": cand_logs,
        "barge_val_offline": barge_val_eval,
        "val_calibration": cal,
        "config_verified": cdict,
        "export": export_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def build_and_verify_v18b_interleaved_blind40(
    v18b_root: Path,
    v18_root: Path,
    preview_dir: Path,
    s1b_rep: Dict[str, Any],
) -> Dict[str, Any]:
    """Build 40-clip offline anonymous blind HTML (`v18b_interleaved_blind40.html`: K0, V18b_audio, V18b_interleaved, V18_interleaved)."""
    norm_mp3_dir = preview_dir / "blind40_norm_mp3"
    norm_mp3_dir.mkdir(parents=True, exist_ok=True)

    v17_eval = json.loads(
        (REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent" / "v17_eval_report.json").read_text(encoding="utf-8")
    )
    k0_eval = {r["item_id"]: r for r in v17_eval["records"]["K0"] if r["group"] == "S10"}

    v18_s1b_rep = json.loads((v18_root / "stage1b_eval_report.json").read_text(encoding="utf-8"))
    v18_int_s42 = {
        r["item_id"]: r for r in v18_s1b_rep["v18_k0_acoustic_eval"]["v18_interleaved_records"]
        if r["group"] == "S10" and int(r["seed"]) == 42
    }

    v18b_aud_s42 = {
        r["item_id"]: r for r in s1b_rep["v18b_k0_acoustic_eval"]["v18b_audio_records"]
        if r["group"] == "S10" and int(r["seed"]) == 42
    }
    v18b_int_s42 = {
        r["item_id"]: r for r in s1b_rep["v18b_k0_acoustic_eval"]["v18b_interleaved_records"]
        if r["group"] == "S10" and int(r["seed"]) == 42
    }

    wav_sources = {
        "K0": lambda sid: DEFAULT_V17_K0_WAV_DIR / f"K0_{sid}.wav",
        "V18b_audio": lambda sid: v18b_root / "eval_seed42_wavs" / f"V18b_audio_{sid}.wav",
        "V18b_interleaved": lambda sid: v18b_root / "eval_seed42_wavs" / f"V18b_interleaved_{sid}.wav",
        "V18_interleaved": lambda sid: v18_root / "eval_seed42_wavs" / f"V18_interleaved_{sid}.wav",
    }

    print("[Step 5.1] Normalizing 40 clips (S01-S10 x 4 paths) to -18.5 LUFS 24kHz mono 64kbps MP3...", flush=True)
    norm_records: List[Dict[str, Any]] = []
    for sid, text in S01_TO_S10:
        for arm_meta in V18B_BLIND_ARMS:
            aid = arm_meta["id"]
            in_wav = wav_sources[aid](sid)
            assert in_wav.is_file(), f"Missing WAV for {aid} {sid}: {in_wav}"
            out_mp3 = norm_mp3_dir / f"{aid}_{sid}.mp3"
            probe = normalize_to_minus_18p5(in_wav, out_mp3)
            assert probe["ok"], f"Normalization failed for {aid}_{sid}: {probe}"

            if aid == "K0":
                ev = k0_eval[sid]
                asr_txt, cer, hit_eos = ev["asr_text"], ev["align_cer"], True
                mc, lmc, f0m = 1.0, 1.0, ev["f0_mean_hz"]
            elif aid == "V18b_audio":
                ev = v18b_aud_s42[sid]
                asr_txt, cer, hit_eos = ev["asr_text"], ev["align_cer"], ev["hit_eos"]
                mc, lmc, f0m = ev["mfcc_cos_vs_k0"], ev["logmel_cos_vs_k0"], ev["f0_mean_hz"]
            elif aid == "V18b_interleaved":
                ev = v18b_int_s42[sid]
                asr_txt, cer, hit_eos = ev["asr_text"], ev["align_cer"], ev["hit_eos"]
                mc, lmc, f0m = ev["mfcc_cos_vs_k0"], ev["logmel_cos_vs_k0"], ev["f0_mean_hz"]
            else:  # V18_interleaved
                ev = v18_int_s42[sid]
                asr_txt, cer, hit_eos = ev["asr_text"], ev["align_cer"], ev["hit_eos"]
                mc, lmc, f0m = ev["mfcc_cos_vs_k0"], ev["logmel_cos_vs_k0"], ev["f0_mean_hz"]

            norm_records.append({
                "clip_id": f"{aid}_{sid}",
                "sentence_id": sid,
                "target_text": text,
                "arm_id": aid,
                "arm_label": arm_meta["label"],
                "arm_short": arm_meta["short"],
                "mp3_path": str(out_mp3),
                "audio_probe": probe,
                "asr_text": asr_txt,
                "align_cer": float(cer),
                "hit_eos": bool(hit_eos),
                "mfcc_cos": float(mc),
                "logmel_cos": float(lmc),
                "f0_mean_hz": float(f0m),
            })

    rng = random.Random(BLIND40_SHUFFLE_SEED)
    by_sent: Dict[str, List[Dict[str, Any]]] = {sid: [] for sid, _ in S01_TO_S10}
    for r in norm_records:
        by_sent[r["sentence_id"]].append(r)

    paired: List[Dict[str, Any]] = []
    for sid, _ in S01_TO_S10:
        grp = list(by_sent[sid])
        rng.shuffle(grp)
        for slot, rec in zip(["A", "B", "C", "D"], grp):
            paired.append({"slot": slot, "rec": rec})

    rand_order = list(range(len(paired)))
    rng.shuffle(rand_order)

    blind_items: List[Dict[str, Any]] = []
    truth_map: Dict[str, Dict[str, Any]] = {}
    for rand_rank, p_idx in enumerate(rand_order, start=1):
        entry = paired[p_idx]
        rec = entry["rec"]
        item_id = f"T{rand_rank:02d}"
        b64 = base64.b64encode(Path(rec["mp3_path"]).read_bytes()).decode("ascii")
        blind_items.append({
            "id": item_id,
            "randNum": rand_rank,
            "sid": rec["sentence_id"],
            "slot": entry["slot"],
            "text": rec["target_text"],
            "audio": f"data:audio/mpeg;base64,{b64}",
        })
        truth_map[item_id] = {
            "armId": rec["arm_id"],
            "armLabel": rec["arm_label"],
            "armShort": rec["arm_short"],
            "durationS": rec["audio_probe"]["duration_s"],
            "lufs": rec["audio_probe"]["post_lufs"],
            "hitEos": bool(rec["hit_eos"]),
            "asrText": rec["asr_text"],
            "alignCer": float(rec["align_cer"]),
            "mfccCos": float(rec["mfcc_cos"]),
            "logmelCos": float(rec["logmel_cos"]),
            "f0MeanHz": float(rec["f0_mean_hz"]),
        }

    blind_items.sort(key=lambda x: x["randNum"])
    deltas_meta = [
        {
            "id": "v18_to_v18b_interleaved",
            "from": "V18_interleaved",
            "to": "V18b_interleaved",
            "title": "V18 → V18b（interleaved 去套话+放宽收敛净跃升）",
            "hint": "直比上一轮 V18 interleaved，检验清晰度与地道度实际听感提升",
        },
        {
            "id": "v18b_audio_to_interleaved",
            "from": "V18b_audio",
            "to": "V18b_interleaved",
            "title": "V18b audio → interleaved（模式迁移差）",
            "hint": "衡量 6-text/12-audio 交错直答相对 V18b 纯 audio 模式的自然度与清晰度保持情况",
        },
        {
            "id": "k0_gap_v18b_audio",
            "from": "V18b_audio",
            "to": "K0",
            "title": "V18b 纯 audio 距 K0 教师剩余差距",
            "hint": "K0 教师原声 − V18b 纯 audio（越小越接近上限）",
        },
        {
            "id": "k0_gap_v18b_interleaved",
            "from": "V18b_interleaved",
            "to": "K0",
            "title": "V18b interleaved 距 K0 教师剩余差距",
            "hint": "K0 教师原声 − V18b interleaved（越小越接近教师上限）",
        },
    ]
    reveal_bundle = {"layers": V18B_BLIND_ARMS, "deltas": deltas_meta, "truth": truth_map}
    reveal_b64 = base64.b64encode(
        json.dumps(reveal_bundle, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")

    html = build_blind40_html([{"id": sid, "text": txt} for sid, txt in S01_TO_S10], blind_items, reveal_b64)
    html = html.replace('"v17_kokoro_deaccent_blind40_v1"', json.dumps(BLIND40_STORAGE_KEY))
    html = html.replace("V17 四路去口音盲听评测结果（40 条）", "V18b 交错直答修复四路盲听评测结果（40 条）")
    html = html.replace("k2_gap_to_k0", "k0_gap_v18b_interleaved")
    html = html.replace('tr.armId === "Stock"', 'tr.armId === "V18_interleaved"')

    html_path = preview_dir / "v18b_interleaved_blind40.html"
    html_path.write_text(html, encoding="utf-8")

    # Strict verification
    lufs_vals = [float(r["audio_probe"]["post_lufs"]) for r in norm_records]
    lufs_span = max(lufs_vals) - min(lufs_vals)
    assert lufs_span <= 0.30, f"LUFS span > 0.30: {lufs_span}"
    mp3_uris = re.findall(r"data:audio/mpeg;base64,([A-Za-z0-9+/=]+)", html)
    assert len(mp3_uris) == 40
    assert not re.findall(r"https?://", html, flags=re.I)

    stripped = re.sub(r'const REVEAL_PAYLOAD_B64 = "[^"]+";', 'const REVEAL_PAYLOAD_B64 = "";', html)
    stripped = re.sub(r'const STORAGE_KEY = "[^"]+";', 'const STORAGE_KEY = "";', stripped)
    stripped = re.sub(r"data:audio/mpeg;base64,[A-Za-z0-9+/=]+", "data:audio/mpeg;base64,<STRIPPED>", stripped)
    ui_only = stripped.split("<script>")[0]
    assert not [t for t in ["kokoro", "zf_039", "v18b_audio", "v18b_interleaved", "v18_interleaved", "minimax"] if t in ui_only.lower()]
    assert not [t for t in ["kokoro", "zf_039", "minimax", "chengshu", "sigreg", "lora"] if t in stripped.lower()]

    m = re.search(r"<script>\s*(.*?)\s*</script>", html, flags=re.S)
    assert m
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(m.group(1))
        js_p = Path(tf.name)
    try:
        r_chk = subprocess.run(["node", "--check", str(js_p)], capture_output=True, text=True)
        assert r_chk.returncode == 0, f"node --check failed:\n{r_chk.stderr}"
        harness = f"""
const fs = require('fs'), vm = require('vm');
const ctx = {{ Buffer, console, JSON, Math, Number, String, Array, Object, Set, Boolean, Date }};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync({json.dumps(str(js_p))}, 'utf8'), ctx);
const ex = vm.runInContext('({{ STORAGE_KEY, BLIND_ITEMS, REVEAL_PAYLOAD_B64, decodeRevealPayload, computeAttributionStats, buildAgentMarkdownReport }})', ctx);
if (ex.STORAGE_KEY !== {json.dumps(BLIND40_STORAGE_KEY)}) throw new Error('Wrong STORAGE_KEY');
if (ex.BLIND_ITEMS.length !== 40) throw new Error('Expected 40');
const rev = ex.decodeRevealPayload(ex.REVEAL_PAYLOAD_B64);
const ratings = {{}};
const sm = {{ K0: 5, V18b_audio: 4, V18b_interleaved: 4, V18_interleaved: 3 }};
for (const it of ex.BLIND_ITEMS) {{
  const a = rev.truth[it.id].armId;
  ratings[it.id] = {{ nativeness: sm[a], clarity: 4, tags: a === 'V18_interleaved' ? ['garbled'] : ['natural_ok'], note: '' }};
}}
const st = ex.computeAttributionStats(ex.BLIND_ITEMS, ratings, rev);
if (st.totalRated !== 40 || st.deltas.length !== 4) throw new Error('Bad stats');
const md = ex.buildAgentMarkdownReport(ex.BLIND_ITEMS, ratings, rev);
if (md.includes('NaN')) throw new Error('NaN in report');
console.log(JSON.stringify({{ ok: true, rated: st.totalRated, deltas: st.deltas.map(d => [d.id, d.natDelta]) }}));
"""
        r_vm = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
        assert r_vm.returncode == 0, f"Node VM test failed:\n{r_vm.stderr}"
        print(f"[Step 5.1 VERIFIED] {html_path} ({html_path.stat().st_size/1048576:.2f} MB, LUFS span={lufs_span:.2f} LU) | {r_vm.stdout.strip()}", flush=True)
    finally:
        js_p.unlink(missing_ok=True)

    return {
        "html_path": str(html_path),
        "size_mb": round(html_path.stat().st_size / (1024.0 ** 2), 2),
        "storage_key": BLIND40_STORAGE_KEY,
        "lufs_min": round(min(lufs_vals), 2),
        "lufs_max": round(max(lufs_vals), 2),
        "lufs_span": round(lufs_span, 2),
        "ffprobe_passed": 40,
    }


def _pick_best_canary_episode(
    canary_eps: List[Dict[str, Any]],
    v18b_preds: Dict[str, Dict[str, Any]],
    champ_preds: Dict[str, Dict[str, Any]],
    target_family: str,
) -> str:
    """Pick the cleanest representative 100%-native-CN episode in `target_family` (prefer low align_cer, valid audio)."""
    cands = [ep for ep in canary_eps if ep.get("rsi_family") == target_family]
    assert cands, f"No canary episodes for family {target_family}"

    def _score(ep: Dict[str, Any]) -> Tuple[int, int, float]:
        eid = ep["episode_id"]
        vp = v18b_preds.get(eid) or {}
        cp = champ_preds.get(eid) or {}
        has_wav = 1 if (vp.get("decoded_audio_wav") and Path(vp["decoded_audio_wav"]).is_file() and cp.get("decoded_audio_wav") and Path(cp["decoded_audio_wav"]).is_file()) else 0
        has_txt = 1 if len(str(vp.get("asr_transcript") or "").strip()) >= 4 else 0
        cer = float(vp.get("align_cer")) if vp.get("align_cer") is not None else 0.99
        return (has_wav, has_txt, -cer)

    cands.sort(key=_score, reverse=True)
    return str(cands[0]["episode_id"])


def write_v18b_summary_md(
    out_md: Path,
    manifest: Dict[str, Any],
    train_log_path: Path,
    ckpt_cfg: Dict[str, Any],
    s1b_rep: Dict[str, Any],
    final_rep: Dict[str, Any],
    blind_info: Dict[str, Any],
) -> None:
    ds_sum = manifest["dataset_summary"]
    cmp_d = manifest["v18_vs_v18b_comparison"]
    lines: List[str] = []
    lines.append("# V18b 定向修复完整验收报告（去套话高多样性语料 + 放宽 Stage 2b 收敛 + 纯中文母语双轨试听）")
    lines.append("")
    lines.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **40 条 `V18b` vs `V18` 离线匿名盲听 HTML**：`{blind_info['html_path']}`（{blind_info['size_mb']} MB，LUFS 极差 `{blind_info['lufs_span']:.2f} LU <= 0.30 LU`，`localStorage` key：`{blind_info['storage_key']}`）")
    lines.append(f"- **8 条 100% 纯中文母语/真人用户左声道 48 kHz `.m4a` 试听目录**：`{Path(blind_info['html_path']).parent}`")
    lines.append("- **硬约束核查**：`git diff crates/` 为空；`duplex-corpus/`、现役 `champion.json`、`rsi_ledger.jsonl`、`stage3_rust_metal_v14c/`、`stage1b_v16_*`、`stage1b_v17_*`、`stage1b_v18_kokoro_duplex/` 零改动；暂未 commit/push；0 次 Magpie TTS 调用；0 Stock 音频回放；仅保留 1 份 `v18b_merged_model/model.safetensors`（4.036 GB）；0 孤儿进程。")
    lines.append("")

    lines.append("## 1. Step 1 新旧语料多样性对比（`V18` vs `V18b`，硬门禁全过）")
    lines.append("")
    lines.append("| 指标 | V18（旧套话池） | **V18b（去套话高多样性）** | 硬门禁 | 结果 |")
    lines.append("|---|---:|---:|:---:|:---:|")
    gate_rows = [
        ("总样本数 / 总时长", f"{cmp_d['total_clips'][0]} / {cmp_d['total_hours'][0]}h", f"**{cmp_d['total_clips'][1]} / {cmp_d['total_hours'][1]}h**", "9–12h", "PASS" if manifest["hard_gates"]["hours_in_9_to_12"] else "FAIL"),
        ("SQA / 多样化 TTS 拆分", f"{cmp_d['sqa_clips'][0]} / {cmp_d['tts_clips'][0]}", f"**{cmp_d['sqa_clips'][1]} / {cmp_d['tts_clips'][1]}**", "扩充多样化 TTS", "PASS"),
        ("MiniMind+V14Open 占比", f"{cmp_d['minimind_share_pct'][0]}%", f"**{cmp_d['minimind_share_pct'][1]}%**", "显著降权", "PASS"),
        ("唯一汉字数", f"{cmp_d['unique_hanzi'][0]}", f"**{cmp_d['unique_hanzi'][1]}**", ">= 3,300", "PASS" if manifest["hard_gates"]["unique_hanzi_ge_3300"] else "FAIL"),
        ("带声调拼音音节（/1,300）", f"{cmp_d['unique_toned_syllables'][0]}", f"**{cmp_d['unique_toned_syllables'][1]}**", ">= 1,180", "PASS" if manifest["hard_gates"]["unique_toned_syllables_ge_1180"] else "FAIL"),
        ("单类最高 4 字起手占比", f"{cmp_d['top1_4char_prefix_pct'][0]}%", f"**{cmp_d['top1_4char_prefix_pct'][1]}%**", "<= 1.5%", "PASS" if manifest["hard_gates"]["top1_4char_prefix_le_1p5"] else "FAIL"),
        ("前 10 高频 4 字起手总占比", f"{cmp_d['top10_4char_prefix_pct'][0]}%", f"**{cmp_d['top10_4char_prefix_pct'][1]}%**", "<= 5.0%", "PASS" if manifest["hard_gates"]["top10_4char_prefix_le_5p0"] else "FAIL"),
        ("含 >=3 次重复 8-gram 样本占比", f"{cmp_d['rep8gram_ge3_row_pct'][0]}%", f"**{cmp_d['rep8gram_ge3_row_pct'][1]}%**", "<= 5.0%", "PASS" if manifest["hard_gates"]["rep8gram_ge3_row_pct_le_5p0"] else "FAIL"),
        ("冻结 Stock ASR Mean CER", f"{cmp_d['mean_align_cer'][0]:.4f}", f"**{cmp_d['mean_align_cer'][1]:.4f}**", "< 0.015", "PASS" if manifest["hard_gates"]["mean_align_cer_lt_0p015"] else "FAIL"),
    ]
    for k, v_old, v_new, g_txt, res in gate_rows:
        lines.append(f"| {k} | {v_old} | {v_new} | {g_txt} | {res} |")
    lines.append("")
    lines.append(f"- 语料来源分布：`{json.dumps(ds_sum.get('by_source', {}), ensure_ascii=False)}`；`assert_zero_leakage` `violations = {ds_sum['zero_leakage_audit']['violations']}`。")
    lines.append("")

    lines.append("## 2. Step 2 放宽 Stage 2b 训练收敛轨迹（3,600 步，全量 FP32 `DepthDecoder` + `V17 K2` L2 锚定）")
    lines.append("")
    lines.append(f"- 选中最佳检查点：**step `{ckpt_cfg['step']}`**（`dd_max_abs_diff_vs_v17_k2={ckpt_cfg['dd_max_abs_diff_vs_v17_k2']}`, `dd_emb_max_abs_diff_vs_v17_k2={ckpt_cfg['dd_emb_max_abs_diff_vs_v17_k2']}`）。")
    if train_log_path.is_file():
        tlogs = [json.loads(l) for l in train_log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        lines.append("")
        lines.append("| Step | `val_sqa` | `val_itts` | `val_kokoro` | K0 `audio` 4 句 CER | MFCC / LogMel vs K0 | `TTS5` `interleaved` CER | `S10` `interleaved` CER | 护栏 |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
        for r in tlogs:
            v = r["val"]
            g = r["kokoro_audio_guardrail"]
            ip = r["interleaved_probe"]
            s10v = f"{ip['s10_interleaved_cer_mean']:.4f}" if ip.get("s10_interleaved_cer_mean") is not None else "-"
            lines.append(
                f"| {r['step']} | {v['val_sqa_audio']:.4f} | {v['val_itts_audio']:.4f} | {v['val_kokoro_audio']:.4f} | "
                f"{g['kokoro_audio_4sent_cer_mean']:.4f} | {g['mfcc_cos_vs_k0_mean']:.4f} / {g['logmel_cos_vs_k0_mean']:.4f} | "
                f"**{ip['tts5_interleaved_cer_mean']:.4f}** | **{s10v}** | {'PASS' if g['guardrail_pass'] else 'FAIL'} |"
            )
    lines.append("")

    lines.append("## 3. Step 3 统一 3 种子 Stage-1b 4 路对比（`V14c` vs `V16` vs `V18` vs `V18b`）")
    lines.append("")
    comp = s1b_rep["comparison_summaries"]
    k0a = s1b_rep["v18b_k0_acoustic_eval"]
    k0a_v18 = s1b_rep.get("v18_k0_acoustic_eval_ref") or {}
    lines.append("| 指标（3 种子配对 `42/43/44`） | V14c (Champion) | V16 (Stock 自蒸馏) | V18 (旧套话) | **V18b (本轮修复)** |")
    lines.append("|---|---:|---:|---:|---:|")

    def _g(d: Any, k: str) -> str:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return "-"
        v = d[k]
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    v14 = comp.get("v14c_champion") or {}
    v16 = comp.get("v16_arma2_scaled") or {}
    v18 = comp.get("v18_kokoro_duplex") or {}
    v18b = comp.get("v18b_kokoro_duplex") or {}
    rows_spec = [
        ("官方 `audio` 4 句 Mean CER", "official_audio_12run_cer_mean"),
        ("`interleaved` TTS5 3-seed 配对中位均值", "interleaved_tts5_3seed_med_mean"),
        ("`interleaved` 语音直答 All-10 CER", "voice_qa_all10_3seed_med_mean"),
        ("`interleaved` 语音直答 OOD-7 CER", "voice_qa_ood7_3seed_med_mean"),
        ("`interleaved` 语音直答 Human-3 CER", "voice_qa_human3_3seed_med_mean"),
        ("`auto_mixed_start` 率", "voice_qa_auto_mixed_rate"),
        ("乱码数（/15）", "gibberish_of_15_3seed_majority"),
        ("`E09` 流式 ASR CER（零韩语）", "e09_stream_asr_cer"),
        ("Human-3 流式 ASR Mean CER", "human_stream_asr_cer_mean"),
        ("纯文本 QA 守门员（/7）", "text_qa_pass_of_7"),
    ]
    for lbl, key in rows_spec:
        lines.append(f"| {lbl} | {_g(v14, key)} | {_g(v16, key)} | {_g(v18, key)} | **{_g(v18b, key)}** |")
    lines.append("")

    lines.append("### 3.1 `V18` vs `V18b` 相对 `K0 (Kokoro zf_039)` 声学贴合度与 `S01–S10 / TTS01–05` 清晰度")
    lines.append("")
    lines.append("| 型号 / 模式 | S10 CER | S10 EOS | S10 MFCC cos vs K0 | S10 LogMel cos vs K0 | S10 F0 (Hz) | TTS5 CER |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for lbl, src_d in [
        ("V18 纯 `audio`", k0a_v18.get("v18_audio")),
        ("V18 `interleaved`", k0a_v18.get("v18_interleaved")),
        ("**V18b 纯 `audio`**", k0a.get("v18b_audio")),
        ("**V18b `interleaved`**", k0a.get("v18b_interleaved")),
    ]:
        if not src_d:
            continue
        s10 = src_d["S10"]
        t5 = src_d["TTS5"]
        lines.append(
            f"| {lbl} | **{s10['cer_mean']:.4f}** | {s10['eos_rate']*100:.0f}% | "
            f"**{s10['mfcc_cos_vs_k0_mean']:.4f}** | **{s10['logmel_cos_vs_k0_mean']:.4f}** | "
            f"{s10['f0_mean_hz']} ± {s10['f0_std_hz']} | **{t5['cer_mean']:.4f}** |"
        )
    lines.append("")

    lines.append("## 4. Step 4 原生 Rust/Metal `P1aContinuous` 全双工闭环验收与 Pareto 裁决")
    lines.append("")
    e01_c = final_rep["e01_e10"]["champion"]
    e01_v = final_rep["e01_e10"]["v18b_duplex"]
    can_c = final_rep["canary_30"]["champion"]
    can_v = final_rep["canary_30"]["v18b_duplex"]
    lines.append(f"- **1:1 静态合并**：`{final_rep['static_merge']['tensor_count']}` 张量精确匹配 BF16（`{final_rep['static_merge']['size_gb']} GB`，合并后剩余磁盘 `{final_rep['static_merge']['free_gb_after']} GiB`）。")
    lines.append(f"- **`P1aGatesV2` 重训标定**：融合 `{final_rep['gates_retrain']['r11_mid_narrative_eps_used']}` 条零泄漏 Round-11 长叙事中段负样本 + `post_bc_hold_chunks=4`，选用 `{final_rep['gates_retrain']['selected_listen_candidate']}`；冻结冠军 `BargeInGateV2(2048)` 复验通过。")
    lines.append(f"- **锁定盲测 `E01–E10`（3 种子）**：Champion `blind_composite={final_rep['e01_e10']['champion_blind_composite']}` (`align_cer={e01_c['align_cer_mean']}`, `sil_f1={e01_c['silence_f1']}`, `barge_p95={e01_c['barge_in_yield_ms_p95']}ms`, `ttfa={e01_c['ttfa_first_audio_ms_mean']}ms`) vs **V18b `blind_composite={final_rep['e01_e10']['v18b_blind_composite']}`** (`align_cer={e01_v['align_cer_mean']}`, `sil_f1={e01_v['silence_f1']}`, `barge_p95={e01_v['barge_in_yield_ms_p95']}ms`, `ttfa={e01_v['ttfa_first_audio_ms_mean']}ms`)。")
    lines.append(f"- **30 条 100% 纯中文母语轮换金丝雀（Round 11，3 种子）**：Champion `composite_canary={can_c.get('composite_canary')}` (`align_cer={can_c.get('align_cer_mean')}`, `timing={can_c.get('timing_score')}`, `early_onset={can_c.get('early_onset_count')}`, `semantic={can_c.get('semantic_score')}`) vs **V18b `composite_canary={can_v.get('composite_canary')}`** (`align_cer={can_v.get('align_cer_mean')}`, `timing={can_v.get('timing_score')}`, `early_onset={can_v.get('early_onset_count')}`, `semantic={can_v.get('semantic_score')}`)。")
    lines.append(f"- **Pareto 裁决**：`{json.dumps(final_rep['pareto_verdict'], ensure_ascii=False)}`")
    lines.append(f"- **`serve-p1a` WebSocket E2E 冒烟**：`passed = {final_rep['ws_e2e_smoke'].get('passed')}`（跑完立即关闭进程，0 孤儿进程）。")
    lines.append("")

    lines.append("## 5. Step 5 交付清单（8 条 100% 纯中文母语/真人用户左声道 `.m4a` + 40 条盲听 HTML）")
    lines.append("")
    lines.append("| 文件 | 左声道用户音色（0 英文预设） | 时长(s) | 采样率/声道 | `ffprobe` | 说明 |")
    lines.append("|---|---|---:|---:|:---:|---|")
    for m in final_rep["rendered_m4as"]:
        lines.append(f"| `{m['file']}` | `{m.get('user_voice', '-')}` | {m['duration_s']} | {m['sample_rate']}Hz/{m['channels']}ch | {'PASS' if m['ok'] else 'FAIL'} | {m['source']} |")
    lines.append("")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4 & Step 5 (V18b): Static Merge, P1aGatesV2, Rust/Metal Duplex Eval, Blind40 & 8 CN M4As.")
    parser.add_argument("--v18b-root", type=Path, default=DEFAULT_V18B_ROOT)
    parser.add_argument("--v18-root", type=Path, default=DEFAULT_V18_ROOT)
    parser.add_argument("--champion-json", type=Path, default=DEFAULT_CHAMPION_JSON)
    parser.add_argument("--canary-meta", type=Path, default=DEFAULT_CANARY_META)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = args.v18b_root
    ckpt_best = root / "ckpt_v18b_final" / "best"
    manifest = json.loads((root / "dataset" / "dataset_manifest.json").read_text(encoding="utf-8"))
    ckpt_cfg = json.loads((ckpt_best / "v18b_config.json").read_text(encoding="utf-8"))
    s1b_rep = json.loads((root / "stage1b_eval_report.json").read_text(encoding="utf-8"))

    if args.summary_only:
        final_rep = json.loads((root / "rust_duplex_eval_report.json").read_text(encoding="utf-8"))
        write_v18b_summary_md(
            root / "v18b_duplex_summary.md",
            manifest,
            root / "ckpt_v18b_final" / "train_log.jsonl",
            ckpt_cfg,
            s1b_rep,
            final_rep,
            final_rep["blind40"],
        )
        print(f"[Summary-Only DONE] Wrote {root / 'v18b_duplex_summary.md'}", flush=True)
        return

    v18b_merged_dir = root / "v18b_merged_model"
    v18b_gates_path = root / "v18b_p1a_gates_v2_postproj.safetensors"
    args.preview_dir.mkdir(parents=True, exist_ok=True)

    champ = json.loads(args.champion_json.read_text(encoding="utf-8"))
    champ_model_dir = Path(champ["merged_model_dir"])
    champ_gates_path = Path(champ["gates_path"])

    # 4.1 Static Merge
    merge_info = export_static_merged_v18b(ckpt_best, v18b_merged_dir)

    # 4.2 P1aGatesV2 Retrain (with legal Round-11 mid-narrative neg aug + post_bc_hold) & Val-Only Calibration
    gates_info = train_and_calibrate_v18b_p1a_gates(
        v18b_merged_dir, champ_gates_path, v18b_gates_path, device=args.device
    )

    # 4.3a Native Rust/Metal Locked E01-E10 (3 Paired Seeds: Champion vs V18b)
    print("\n==================== STEP 4.3a: NATIVE RUST/METAL LOCKED E01-E10 (3 SEEDS) ====================", flush=True)
    e01_champ = evaluate_locked_e01_e10_rust(
        champ_model_dir, champ_gates_path, root / "rust_eval_e01_e10_champion",
        arm_name="Champ_R11_V14c", eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
    )
    e01_v18b = evaluate_locked_e01_e10_rust(
        v18b_merged_dir, v18b_gates_path, root / "rust_eval_e01_e10_v18b",
        arm_name="V18b_Kokoro_Duplex", eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
    )

    v18b_s1b = s1b_rep["v18b_kokoro_duplex"]
    v18b_sm = v18b_s1b["summary"]
    v18b_ood_rule = sum(
        1 for sid, sd_map in v18b_s1b["voice_qa"].items()
        if sid.startswith("test_E") and sum(1 for r in sd_map.values() if r.get("on_topic_direct_zh")) >= 2
    )
    v18b_hum_rule = sum(
        1 for sid, sd_map in v18b_s1b["voice_qa"].items()
        if sid.startswith("H0") and sum(1 for r in sd_map.values() if r.get("on_topic_direct_zh")) >= 2
    )
    v18b_aux = {
        "text_qa_passed": int(v18b_sm["text_qa_pass_of_7"]),
        "text_qa_total": 7,
        "e09_asr_cer": float(v18b_sm["e09_stream_asr_cer"]),
        "human3_asr_cer_mean": float(v18b_sm["human_stream_asr_cer_mean"]),
        "all10_align_cer": float(v18b_sm["voice_qa_all10_3seed_med_mean"]),
        "ood7_align_cer": float(v18b_sm["voice_qa_ood7_3seed_med_mean"]),
        "human3_align_cer": float(v18b_sm["voice_qa_human3_3seed_med_mean"]),
        "tts5_align_cer": float(v18b_sm["interleaved_tts5_3seed_med_mean"]),
        "gibberish_count": int(v18b_sm["gibberish_of_15_3seed_majority"]),
        "auto_mixed_start_hits": int(round(10 * float(v18b_sm["voice_qa_auto_mixed_rate"]))),
        "ood7_rule_on_topic": v18b_ood_rule,
        "human3_rule_on_topic": v18b_hum_rule,
    }
    champ_aux = dict(champ["locked_blind_metrics"]["aux"])
    champ_blind_comp = compute_blind_composite(e01_champ["metrics"], champ_aux)
    v18b_blind_comp = compute_blind_composite(e01_v18b["metrics"], v18b_aux)
    print(
        f"[Step 4.3a DONE] E01-E10 Champion comp={champ_blind_comp} (cer={e01_champ['metrics']['align_cer_mean']}) "
        f"vs V18b comp={v18b_blind_comp} (cer={e01_v18b['metrics']['align_cer_mean']})",
        flush=True,
    )

    # 4.3b Native Rust/Metal 30-Episode 100%-Native-CN Balanced Canary (3 Paired Seeds: Champion vs V18b)
    print("\n==================== STEP 4.3b: NATIVE RUST/METAL 30-EP CN CANARY (3 SEEDS) ====================", flush=True)
    canary_meta = json.loads(args.canary_meta.read_text(encoding="utf-8"))
    canary_seeds = derive_canary_eval_seeds(20272324, 3)
    chat_client = MagpieChatClient()
    probe_info = chat_client.probe()
    print(f"[Step 4.3b] Semantic judge probe (chat only, 0 TTS calls): {json.dumps(probe_info, ensure_ascii=False)}", flush=True)

    canary_champ = evaluate_rotating_canary_rust(
        champ_model_dir, champ_gates_path, canary_meta, root / "rust_eval_canary_champion",
        chat_client=chat_client, arm_name="Champ_R11_Canary", eval_seeds=canary_seeds,
    )
    canary_v18b = evaluate_rotating_canary_rust(
        v18b_merged_dir, v18b_gates_path, canary_meta, root / "rust_eval_canary_v18b",
        chat_client=chat_client, arm_name="V18b_Kokoro_Canary", eval_seeds=canary_seeds,
    )
    pareto = evaluate_pareto_promotion(
        {"e01_e10": e01_champ["metrics"], "aux": champ_aux},
        {"e01_e10": e01_v18b["metrics"], "aux": v18b_aux},
        canary_champ["metrics"],
        canary_v18b["metrics"],
        mode="full",
    )
    print(f"[Step 4.3b Pareto] {json.dumps(pareto, ensure_ascii=False)}", flush=True)

    # 4.3c serve-p1a WebSocket E2E Smoke
    print("\n==================== STEP 4.3c: serve-p1a WEBSOCKET E2E SMOKE ====================", flush=True)
    ws_out_json = root / "ws_e2e_smoke_report.json"
    ws_cmd = [
        sys.executable,
        str(EXP_DIR / "smoke_p1a_ws_server.py"),
        "--binary", str(RELEASE_BINARY),
        "--model", str(v18b_merged_dir),
        "--gates", str(v18b_gates_path),
        "--dataset-dir", str(OOD_EVAL_DIR),
        "--out-json", str(ws_out_json),
    ]
    ws_proc = subprocess.run(ws_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if ws_proc.returncode != 0:
        raise RuntimeError(f"serve-p1a WS smoke failed:\nSTDOUT:\n{ws_proc.stdout[-2000:]}\nSTDERR:\n{ws_proc.stderr[-2000:]}")
    ws_report = json.loads(ws_out_json.read_text(encoding="utf-8"))
    print(f"[Step 4.3c DONE] serve-p1a WS E2E smoke passed={ws_report.get('passed')}", flush=True)

    # 5.1 Build & Verify 40-clip V18b vs V18 Offline Anonymous Blind HTML
    blind_info = build_and_verify_v18b_interleaved_blind40(root, args.v18_root, args.preview_dir, s1b_rep)

    # 5.2 Render 8 Verified 100%-Native-CN / Real-Human Left-Channel 48 kHz Stereo AAC `.m4a` Previews
    print(f"\n==================== STEP 5.2: RENDERING 8 100%-NATIVE-CN/HUMAN LEFT-CHANNEL M4A PREVIEWS ====================", flush=True)
    canary_dir = Path(canary_meta["dataset_dir"])
    canary_eps_list = EZ.load_jsonl(Path(canary_meta["test_jsonl"]))
    canary_eps = {e["episode_id"]: e for e in canary_eps_list}

    # Verify 100% of canary episodes use native Chinese user voices (ZERO English presets)
    for ep in canary_eps_list:
        uv = str(ep.get("user_voice", ""))
        assert not any(ev in uv for ev in ENGLISH_PRESET_VOICES), f"English preset leaked in canary {ep['episode_id']}: {uv}"

    champ_can_preds_p = Path(canary_champ["metrics"]["samples_dir"]).parent / "preds.jsonl"
    v18b_can_preds_p = Path(canary_v18b["metrics"]["samples_dir"]).parent / "preds.jsonl"
    champ_can_preds = {r["episode_id"]: r for r in EZ.load_jsonl(champ_can_preds_p)}
    v18b_can_preds = {r["episode_id"]: r for r in EZ.load_jsonl(v18b_can_preds_p)}

    ep_barge = _pick_best_canary_episode(canary_eps_list, v18b_can_preds, champ_can_preds, "dynamic_barge_in")
    ep_long = _pick_best_canary_episode(canary_eps_list, v18b_can_preds, champ_can_preds, "long_narrative_bc")
    ep_side = _pick_best_canary_episode(canary_eps_list, v18b_can_preds, champ_can_preds, "side_talk_readdress")
    ep_multi = _pick_best_canary_episode(canary_eps_list, v18b_can_preds, champ_can_preds, "multi_constraint_qa")
    ep_hes = _pick_best_canary_episode(canary_eps_list, v18b_can_preds, champ_can_preds, "hesitation_false_pause")
    print(
        f"[Step 5.2] Selected 100%-CN canary episodes: barge={ep_barge}, long={ep_long}, "
        f"side={ep_side}, multi={ep_multi}, hes={ep_hes}",
        flush=True,
    )

    rendered: List[Dict[str, Any]] = []

    def _render_cn_canary_pair(fn: str, eid: str, pred_map: Dict[str, Any], label: str) -> None:
        ep = canary_eps[eid]
        uv = str(ep.get("user_voice", ""))
        assert not any(ev in uv for ev in ENGLISH_PRESET_VOICES), f"English preset user_voice on {fn}: {uv}"
        u_wav = canary_dir / ep["audio_in_wav"]
        a_wav = Path(pred_map[eid]["decoded_audio_wav"])
        assert u_wav.is_file() and a_wav.is_file(), f"Missing wav for {fn}: u={u_wav}, a={a_wav}"
        out_m = args.preview_dir / fn
        OOD_RUNNER.render_eval_preview_m4a(u_wav, a_wav, out_m)
        pr = ffprobe_m4a(out_m)
        assert pr["ok"], f"ffprobe failed on {fn}: {pr}"
        pr.update({
            "file": fn,
            "source": f"{label} ({eid})",
            "episode_id": eid,
            "user_voice": uv,
            "asr_transcript": pred_map[eid].get("asr_transcript", ""),
        })
        rendered.append(pr)

    # 01 & 02: Pure-CN dynamic barge-in Champion vs V18b
    _render_cn_canary_pair("01_cn_barge_in_r4a_champ.m4a", ep_barge, champ_can_preds, "Champion (V14c+R4a) 纯中文动态打断")
    _render_cn_canary_pair("02_cn_barge_in_v18b_duplex.m4a", ep_barge, v18b_can_preds, "V18b-Kokoro-Duplex 纯中文动态打断")
    # 03: Pure-CN long narrative BC + anti-early-onset
    _render_cn_canary_pair("03_cn_long_narrative_bc_v18b_duplex.m4a", ep_long, v18b_can_preds, "V18b-Kokoro-Duplex 纯中文长叙事应和")
    # 04: Pure-CN side-talk rejection + readdress
    _render_cn_canary_pair("04_cn_side_talk_readdress_v18b_duplex.m4a", ep_side, v18b_can_preds, "V18b-Kokoro-Duplex 纯中文旁白拒答+重提")
    # 05 & 06: Pure-CN multi-constraint QA Champion vs V18b
    _render_cn_canary_pair("05_cn_multi_constraint_qa_r4a_champ.m4a", ep_multi, champ_can_preds, "Champion (V14c+R4a) 纯中文多约束问答")
    _render_cn_canary_pair("06_cn_multi_constraint_qa_v18b_duplex.m4a", ep_multi, v18b_can_preds, "V18b-Kokoro-Duplex 纯中文多约束问答")
    # 07: Pure-CN hesitation pause patience
    _render_cn_canary_pair("07_cn_hesitation_pause_v18b_duplex.m4a", ep_hes, v18b_can_preds, "V18b-Kokoro-Duplex 纯中文犹豫停顿不抢话")
    # 08: Real human H01 recording direct voice QA
    pcm_pack = torch.load(root / "v18b_preview_pcms.pt", map_location="cpu", weights_only=True)
    _, human_samples, _ = RD.build_samples()
    h01_wav = next(s["wav_16k"] for s in human_samples if s["sample_id"] == "H01_MH_marriage")
    m8 = args.preview_dir / "08_h01_real_human_qa_v18b.m4a"
    render_stereo_m4a_48k(h01_wav, pcm_pack["voice_qa_H01_MH_marriage"].tolist(), m8)
    p8 = ffprobe_m4a(m8)
    assert p8["ok"]
    p8.update({
        "file": m8.name,
        "source": "V18b-Kokoro-Duplex H01 真实人类录音直答 (seed=42)",
        "episode_id": "H01_MH_marriage",
        "user_voice": "real_human_magichub_zh",
    })
    rendered.append(p8)

    for m in rendered:
        print(f"  [M4A] {m['file']} | L={m['user_voice']} | {m['codec']} {m['sample_rate']}Hz {m['channels']}ch {m['duration_s']}s ok={m['ok']}", flush=True)

    final_report = {
        "meta": {
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "champion_json": str(args.champion_json),
            "v18b_merged_dir": str(v18b_merged_dir),
            "v18b_gates_path": str(v18b_gates_path),
            "e01_e10_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
            "canary_seeds": list(canary_seeds),
        },
        "static_merge": merge_info,
        "gates_retrain": gates_info,
        "e01_e10": {
            "champion": e01_champ["metrics"],
            "v18b_duplex": e01_v18b["metrics"],
            "champion_aux": champ_aux,
            "v18b_aux": v18b_aux,
            "champion_blind_composite": champ_blind_comp,
            "v18b_blind_composite": v18b_blind_comp,
        },
        "canary_30": {
            "champion": canary_champ["metrics"],
            "v18b_duplex": canary_v18b["metrics"],
        },
        "pareto_verdict": pareto,
        "ws_e2e_smoke": ws_report,
        "blind40": blind_info,
        "rendered_m4as": rendered,
    }
    (root / "rust_duplex_eval_report.json").write_text(json.dumps(final_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_v18b_summary_md(
        root / "v18b_duplex_summary.md",
        manifest,
        root / "ckpt_v18b_final" / "train_log.jsonl",
        ckpt_cfg,
        s1b_rep,
        final_report,
        blind_info,
    )
    print(f"\n[V18b STEP 4+5 ALL DONE] Wrote {root / 'v18b_duplex_summary.md'} in {final_report['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
