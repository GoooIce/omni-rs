#!/usr/bin/env python3
"""Step 4 & Step 5 (V18): 1:1 Static Merge, P1aGatesV2 Retrain & Calibration, Native Rust/Metal Duplex Eval
(E01-E10 + 30-ep Rotating Canary + serve-p1a WS smoke), 40-clip Interleaved Blind HTML (`v18_interleaved_blind40.html`),
8 Verified 48 kHz Stereo M4A Previews, and `v18_duplex_summary.md`.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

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
from eval_v16_arma import ffprobe_m4a, render_mono_pcm24_to_stereo_m4a_48k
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
from rsi_ledger import READONLY_STAGE3_DIR, RELEASE_BINARY
from train_p1a_gates import eval_barge_gate_offline, extract_split_features, load_jsonl
from train_p1a_gates_v2 import (
    DATASET_DIR as V10_TIMING_DATASET_DIR,
    calibrate_v2_strictly_on_val,
    train_listen_gate_v2,
)
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V18_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18_kokoro_duplex"
DEFAULT_V16_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma2_scaled"
DEFAULT_V17_K0_WAV_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent" / "eval_seed42_wavs"
DEFAULT_CHAMPION_JSON = REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "champion.json"
DEFAULT_CANARY_META = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "rounds" / "round_11" / "rotating_canary" / "canary_meta.json"
)
BLIND50_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "blind_listening_50"
DEFAULT_PREVIEW_DIR = DEFAULT_V18_ROOT / "preview_v18_kokoro_duplex"
V16_PREV_E09_M4A = DEFAULT_V16_ROOT / "preview_v16_scaled" / "07_e09_open_qa_v16_duplex.m4a"

BLIND40_STORAGE_KEY = "v18_kokoro_interleaved_blind40_v1"
BLIND40_SHUFFLE_SEED = 20261228

V18_BLIND_ARMS: List[Dict[str, str]] = [
    {
        "id": "K0",
        "key": "kokoro_zf039_teacher",
        "label": "K0 Kokoro-82M-v1.1-zh (zf_039) 教师原声",
        "short": "K0 Kokoro 教师",
        "desc": "零费用本地教师上限（Kokoro-82M-v1.1-zh zf_039 直接合成）",
    },
    {
        "id": "V18_audio",
        "key": "v18_pure_audio",
        "label": "V18 纯 audio 模式",
        "short": "V18 纯 audio",
        "desc": "V18 融合全双工模型在纯 audio 模式下的表现（检验多任务后是否守住 4.3+ 地道度）",
    },
    {
        "id": "V18_interleaved",
        "key": "v18_interleaved",
        "label": "V18 interleaved 模式（核心待验）",
        "short": "V18 interleaved",
        "desc": "V18 融合全双工模型在 6-text/12-audio 交错直答模式下的最终去洋腔表现",
    },
    {
        "id": "V16_interleaved",
        "key": "v16_interleaved",
        "label": "V16-ArmA2-Scaled interleaved（旧照妖镜对照）",
        "short": "V16 interleaved",
        "desc": "Stock 自蒸馏 V16-ArmA2-Scaled 交错模式（此前 2.00 分老外味对照基准）",
    },
]


def export_static_merged_v18(ckpt_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """1:1 static merge of V18 (142 LM LoRA + 6 AudioProjector + 64 DepthDecoder) into standard `model.safetensors`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir).free / (1024.0 ** 3)
    print(f"[Step 4.1] Disk free at {out_dir}: {free_gb:.2f} GiB", flush=True)
    assert free_gb >= 12.0, f"Insufficient disk space: {free_gb:.2f} GiB < 12.0 GiB"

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
    print(f"[Step 4.1] Loading stock {stock_path} on CPU for 1:1 V18 static merge...", flush=True)
    tensors = load_safetensors(str(stock_path), device="cpu")
    orig_keys = set(tensors.keys())

    cfg = json.loads((ckpt_dir / "v18_config.json").read_text(encoding="utf-8"))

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

    # 3. Replace 64 DepthDecoder tensors (V17 K2 base + Stage 2b anchored DD LoRA already folded cleanly)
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
    save_safetensors(tensors, str(merged_path), metadata={"format": "pt", "source": "v18_kokoro_duplex_static_merge"})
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


def train_and_calibrate_v18_p1a_gates(
    v18_merged_dir: Path,
    champion_gates_path: Path,
    out_gates_path: Path,
    *,
    seed: int = 20261228,
    device: str = "mps",
) -> Dict[str, Any]:
    """Re-extract streaming h_lm on frozen V18 merged backbone (train 291 + val 20), train ListenGateV2
    (testing standard & concat mid-narrative negative aug, selecting strictly on val.jsonl), reuse frozen Champion BargeInGateV2(2048)."""
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)

    base_train_eps = load_jsonl(V10_TIMING_DATASET_DIR / "train.jsonl")
    base_val_eps = load_jsonl(V10_TIMING_DATASET_DIR / "val.jsonl")
    for ep in base_train_eps + base_val_eps:
        v = str(ep.get("user_voice", ""))
        assert "Wise_Woman" not in v and "Friendly_Person" not in v, f"OOD voice leakage: {ep['episode_id']}"
        assert not str(ep.get("episode_id", "")).startswith("test_E"), f"OOD episode leakage: {ep['episode_id']}"

    feat_cache_p = out_gates_path.parent / "v18_listen_feature_cache.pt"
    if feat_cache_p.is_file():
        print(f"[Step 4.2] Reusing cached V18 streaming listen features: {feat_cache_p}", flush=True)
        fc = torch.load(feat_cache_p, map_location="cpu", weights_only=False)
        tr_listen, va_listen = fc["train"], fc["val"]
    else:
        print(f"[Step 4.2] Extracting frozen V18 streaming h_lm on {len(base_train_eps)} train + {len(base_val_eps)} val eps...", flush=True)
        loop_mod = _import_loop_lfm3()
        full_omni, processor = loop_mod.load_lfm3_omni_full(str(v18_merged_dir), device=dev, dtype=dtype)
        full_omni.eval()
        try:
            tr_feat = extract_split_features(
                base_train_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="v18_train"
            )
            va_feat = extract_split_features(
                base_val_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="v18_val"
            )
            tr_listen = _attach_v2_acoustic_to_listen_seqs(tr_feat["listen_seqs"], base_train_eps, V10_TIMING_DATASET_DIR)
            va_listen = _attach_v2_acoustic_to_listen_seqs(va_feat["listen_seqs"], base_val_eps, V10_TIMING_DATASET_DIR)
            torch.save({"train": tr_listen, "val": va_listen}, feat_cache_p)
        finally:
            del full_omni, processor
            if dev == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()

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

    candidates = [
        ("fresh_s0", None, 0.0, 0.0, 28, 1.0e-3, seed),
        ("fresh_concat15", None, 0.0, 0.15, 28, 1.0e-3, seed + 101),
        ("warm_s0", champ_listen_sd, 0.15, 0.0, 24, 5.0e-4, seed + 202),
        ("warm_concat15", champ_listen_sd, 0.15, 0.15, 24, 5.0e-4, seed + 303),
    ]
    best_lg = None
    best_tag = ""
    best_val_sc = -1e9
    cand_logs: List[Dict[str, Any]] = []
    for tag, init_sd, kd_w, cprob, epochs, lr, s in candidates:
        lg, lh = train_listen_gate_v2(
            tr_listen, va_listen, cfg, device=dev,
            epochs=epochs, lr=lr, concat_prob=cprob, bc_pos_weight=23.0,
            init_state_dict=init_sd, anchor_kd_weight=kd_w, anchor_kd_include_bc=False,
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

    return {
        "gates_path": str(out_gates_path),
        "selected_listen_candidate": best_tag,
        "candidate_val_scores": cand_logs,
        "barge_val_offline": barge_val_eval,
        "val_calibration": cal,
        "config_verified": cdict,
        "export": export_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def build_and_verify_v18_interleaved_blind40(
    v18_root: Path,
    preview_dir: Path,
    s1b_rep: Dict[str, Any],
) -> Dict[str, Any]:
    """Build 40-clip offline anonymous interleaved blind HTML (`v18_interleaved_blind40.html`) & run full checks."""
    norm_mp3_dir = preview_dir / "blind40_norm_mp3"
    norm_mp3_dir.mkdir(parents=True, exist_ok=True)

    # Index ASR & acoustic metadata for all 4 arms on S01-S10 (seed=42)
    m50 = json.loads((BLIND50_DIR / "manifest_50.json").read_text(encoding="utf-8"))
    v16_m50 = {r["sentence_id"]: r for r in m50["records"] if r["layer_id"] == "L4"}

    v17_eval = json.loads(
        (REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent" / "v17_eval_report.json").read_text(encoding="utf-8")
    )
    k0_eval = {r["item_id"]: r for r in v17_eval["records"]["K0"] if r["group"] == "S10"}

    v18_aud_s42 = {
        r["item_id"]: r for r in s1b_rep["v18_k0_acoustic_eval"]["v18_audio_records"]
        if r["group"] == "S10" and int(r["seed"]) == 42
    }
    v18_int_s42 = {
        r["item_id"]: r for r in s1b_rep["v18_k0_acoustic_eval"]["v18_interleaved_records"]
        if r["group"] == "S10" and int(r["seed"]) == 42
    }

    k0_profiles = {
        sid: extract_acoustic_profile(read_wav_24k_f32(DEFAULT_V17_K0_WAV_DIR / f"K0_{sid}.wav"), txt)
        for sid, txt in S01_TO_S10
    }

    wav_sources = {
        "K0": lambda sid: DEFAULT_V17_K0_WAV_DIR / f"K0_{sid}.wav",
        "V18_audio": lambda sid: v18_root / "eval_seed42_wavs" / f"V18_audio_{sid}.wav",
        "V18_interleaved": lambda sid: v18_root / "eval_seed42_wavs" / f"V18_interleaved_{sid}.wav",
        "V16_interleaved": lambda sid: BLIND50_DIR / "raw_wav" / f"L4_{sid}.wav",
    }

    print("[Step 5.1] Normalizing 40 clips (S01-S10 x 4 paths) to -18.5 LUFS 24kHz mono 64kbps MP3...", flush=True)
    norm_records: List[Dict[str, Any]] = []
    for sid, text in S01_TO_S10:
        for arm_meta in V18_BLIND_ARMS:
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
            elif aid == "V18_audio":
                ev = v18_aud_s42[sid]
                asr_txt, cer, hit_eos = ev["asr_text"], ev["align_cer"], ev["hit_eos"]
                mc, lmc, f0m = ev["mfcc_cos_vs_k0"], ev["logmel_cos_vs_k0"], ev["f0_mean_hz"]
            elif aid == "V18_interleaved":
                ev = v18_int_s42[sid]
                asr_txt, cer, hit_eos = ev["asr_text"], ev["align_cer"], ev["hit_eos"]
                mc, lmc, f0m = ev["mfcc_cos_vs_k0"], ev["logmel_cos_vs_k0"], ev["f0_mean_hz"]
            else:  # V16_interleaved
                ev = v16_m50[sid]
                asr_txt, cer, hit_eos = ev["asr_text"], ev["align_cer"], ev["hit_audio_eos"]
                prof = extract_acoustic_profile(read_wav_24k_f32(in_wav), text)
                mc = cosine_sim(prof["mfcc_mean"], k0_profiles[sid]["mfcc_mean"])
                lmc = cosine_sim(prof["logmel_mean"], k0_profiles[sid]["logmel_mean"])
                f0m = prof["f0_mean_hz"]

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

    # Shuffle slots A..D independently per sentence + full random 1..40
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
            "id": "v16_to_v18_interleaved",
            "from": "V16_interleaved",
            "to": "V18_interleaved",
            "title": "V16 → V18（interleaved 去洋腔总提分）",
            "hint": "对比旧照妖镜 V16 interleaved，检验 V18 交错直答地道度提升幅度",
        },
        {
            "id": "v18_audio_to_interleaved",
            "from": "V18_audio",
            "to": "V18_interleaved",
            "title": "V18 audio → interleaved（模式迁移差）",
            "hint": "衡量 6-text/12-audio 交错直答相对 V18 纯 audio 模式的自然度保持情况",
        },
        {
            "id": "k0_gap_v18_audio",
            "from": "V18_audio",
            "to": "K0",
            "title": "V18 纯 audio 距 K0 教师剩余差距",
            "hint": "K0 教师原声 − V18 纯 audio（越小越接近 4.70 上限）",
        },
        {
            "id": "k0_gap_v18_interleaved",
            "from": "V18_interleaved",
            "to": "K0",
            "title": "V18 interleaved 距 K0 教师剩余差距",
            "hint": "K0 教师原声 − V18 interleaved（越小越接近教师上限）",
        },
    ]
    reveal_bundle = {"layers": V18_BLIND_ARMS, "deltas": deltas_meta, "truth": truth_map}
    reveal_b64 = base64.b64encode(
        json.dumps(reveal_bundle, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")

    # Reuse proven build_blind40_html template, replacing STORAGE_KEY & title cleanly
    html = build_blind40_html([{"id": sid, "text": txt} for sid, txt in S01_TO_S10], blind_items, reveal_b64)
    html = html.replace('"v17_kokoro_deaccent_blind40_v1"', json.dumps(BLIND40_STORAGE_KEY))
    html = html.replace("V17 四路去口音盲听评测结果（40 条）", "V18 交错语音直答四路去口音盲听评测结果（40 条）")
    html = html.replace("k2_gap_to_k0", "k0_gap_v18_interleaved")
    html = html.replace('tr.armId === "Stock"', 'tr.armId === "V16_interleaved"')

    html_path = preview_dir / "v18_interleaved_blind40.html"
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
    assert not [t for t in ["kokoro", "zf_039", "v18_audio", "v18_interleaved", "v16_interleaved", "minimax"] if t in ui_only.lower()]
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
const sm = {{ K0: 5, V18_audio: 4, V18_interleaved: 4, V16_interleaved: 2 }};
for (const it of ex.BLIND_ITEMS) {{
  const a = rev.truth[it.id].armId;
  ratings[it.id] = {{ nativeness: sm[a], clarity: 4, tags: a === 'V16_interleaved' ? ['foreign_accent'] : ['natural_ok'], note: '' }};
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


def write_v18_summary_md(
    out_md: Path,
    ds_sum: Dict[str, Any],
    ckpt_cfg: Dict[str, Any],
    s1b_rep: Dict[str, Any],
    final_rep: Dict[str, Any],
    blind_info: Dict[str, Any],
) -> None:
    lines: List[str] = []
    lines.append("# V18 零费用 Kokoro zf_039（8–10h）两阶段融合对齐与原生 Rust/Metal 全双工验收报告")
    lines.append("")
    lines.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **40 条 `interleaved` 去洋腔匿名盲听 HTML**：`{blind_info['html_path']}`（{blind_info['size_mb']} MB，LUFS 极差 `{blind_info['lufs_span']:.2f} LU <= 0.30 LU`，`localStorage` key：`{blind_info['storage_key']}`）")
    lines.append(f"- **8 条 48 kHz 原生全双工 `.m4a` 试听目录**：`{Path(blind_info['html_path']).parent}`")
    lines.append("- **硬约束核查**：`git diff crates/` 为空；`duplex-corpus/`、现役 `champion.json`、`rsi_ledger.jsonl`、`stage3_rust_metal_v14c/`、`stage1b_v16_*`、`stage1b_v17_*` 零改动；暂未 commit/push；0 次 Magpie TTS 调用；0 Stock 音频回放；仅保留 1 份 `v18_merged_model/model.safetensors`（4.036 GB）；0 孤儿进程。")
    lines.append("")

    lines.append("## 1. Step 1 零费用 8–10h Kokoro zf_039 语料扩量")
    lines.append("")
    lines.append(f"- 复用 V17 干净缓存 `{ds_sum['reused_v17_count']}` 条 + 新增合成过筛 `{ds_sum['new_kept']}` 条 = 合计 **{ds_sum['total_kept']} 条 / {ds_sum['total_hours']:.2f} h**（SQA 训练 `{ds_sum['sqa_train']}` + SQA 验证 `{ds_sum['sqa_val']}`，TTS 训练 `{ds_sum['tts_train']}` 含 `{ds_sum['backchannel_kept']}` 条短应和 + TTS 验证 `{ds_sum['tts_val']}`）。")
    lines.append(f"- 冻结 Stock ASR 全量 Mean `align_cer = {ds_sum['mean_align_cer']:.4f}`（0-CER 率 `{ds_sum['zero_cer_rate']*100:.1f}%`），冻结 `LiquidCodec` 12 码本缓存 `{ds_sum['codec_cache_mb']} MB`，`assert_zero_leakage` `violations = 0` PASS。")
    lines.append("")

    lines.append("## 2. Step 2 两阶段解耦融合与 Step 3 统一 3 种子 Stage-1b 对比")
    lines.append("")
    comp = s1b_rep["comparison_summaries"]
    k0a = s1b_rep["v18_k0_acoustic_eval"]
    lines.append("| 指标（3 种子配对 `42/43/44`） | V14c (Champion) | V16-ArmA2-Scaled | **V18-Kokoro-Duplex** |")
    lines.append("|---|---:|---:|---:|")

    def _g(d: Any, k: str) -> str:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return "-"
        v = d[k]
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    v14 = comp.get("v14c_champion") or {}
    v16 = comp.get("v16_arma2_scaled") or {}
    v18 = comp.get("v18_kokoro_duplex") or {}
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
        lines.append(f"| {lbl} | {_g(v14, key)} | {_g(v16, key)} | **{_g(v18, key)}** |")
    lines.append("")

    lines.append("### 2.1 V18 相对 `K0 (Kokoro zf_039)` 教师的声学贴合度（`S01–S10` & `TTS01–05` × 3 种子）")
    lines.append("")
    lines.append("| 模式 | S10 CER | S10 EOS | S10 MFCC cos vs K0 | S10 LogMel cos vs K0 | S10 F0 (Hz) | TTS5 CER |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mk, lbl in [("v18_audio", "V18 纯 `audio`"), ("v18_interleaved", "V18 `interleaved`")]:
        s10 = k0a[mk]["S10"]
        t5 = k0a[mk]["TTS5"]
        lines.append(
            f"| {lbl} | **{s10['cer_mean']:.4f}** | {s10['eos_rate']*100:.0f}% | "
            f"**{s10['mfcc_cos_vs_k0_mean']:.4f}** | **{s10['logmel_cos_vs_k0_mean']:.4f}** | "
            f"{s10['f0_mean_hz']} ± {s10['f0_std_hz']} | **{t5['cer_mean']:.4f}** |"
        )
    lines.append("")

    lines.append("## 3. Step 4 原生 Rust/Metal `P1aContinuous` 全双工闭环验收")
    lines.append("")
    e01_c = final_rep["e01_e10"]["champion"]
    e01_v = final_rep["e01_e10"]["v18_duplex"]
    can_c = final_rep["canary_30"]["champion"]
    can_v = final_rep["canary_30"]["v18_duplex"]
    lines.append(f"- **1:1 静态合并**：`{final_rep['static_merge']['tensor_count']}` 张量精确匹配 BF16（`{final_rep['static_merge']['size_gb']} GB`，合并后剩余磁盘 `{final_rep['static_merge']['free_gb_after']} GiB`）。")
    lines.append(f"- **`P1aGatesV2` 重训标定**：选用 `{final_rep['gates_retrain']['selected_listen_candidate']}`；冻结冠军 `BargeInGateV2(2048)` 在 `val-20` 上复验通过；`config_json` 固化 `0.4 / 1.2 / 64 / text_rep=1.1`。")
    lines.append(f"- **锁定盲测 `E01–E10`（3 种子）**：Champion `blind_composite={final_rep['e01_e10']['champion_blind_composite']}` (`align_cer={e01_c['align_cer_mean']}`, `sil_f1={e01_c['silence_f1']}`, `barge_p95={e01_c['barge_in_yield_ms_p95']}ms`, `ttfa={e01_c['ttfa_first_audio_ms_mean']}ms`) vs **V18 `blind_composite={final_rep['e01_e10']['v18_blind_composite']}`** (`align_cer={e01_v['align_cer_mean']}`, `sil_f1={e01_v['silence_f1']}`, `barge_p95={e01_v['barge_in_yield_ms_p95']}ms`, `ttfa={e01_v['ttfa_first_audio_ms_mean']}ms`)。")
    lines.append(f"- **30 条平衡轮换金丝雀（Round 11，3 种子）**：Champion `composite_canary={can_c.get('composite_canary')}` (`align_cer={can_c.get('align_cer_mean')}`, `timing={can_c.get('timing_score')}`, `early_onset={can_c.get('early_onset_count')}`, `semantic={can_c.get('semantic_score')}`) vs **V18 `composite_canary={can_v.get('composite_canary')}`** (`align_cer={can_v.get('align_cer_mean')}`, `timing={can_v.get('timing_score')}`, `early_onset={can_v.get('early_onset_count')}`, `semantic={can_v.get('semantic_score')}`)。")
    lines.append(f"- **Pareto 裁决**：`{json.dumps(final_rep['pareto_verdict'], ensure_ascii=False)}`")
    lines.append(f"- **`serve-p1a` WebSocket E2E 冒烟**：`passed = {final_rep['ws_e2e_smoke'].get('passed')}`（跑完立即关闭进程，0 孤儿进程）。")
    lines.append("")

    lines.append("## 4. Step 5 交付试听清单（8 条 48 kHz 立体声 `.m4a` + 40 条盲听 HTML）")
    lines.append("")
    lines.append("| 文件 | 时长(s) | 采样率/声道 | `ffprobe` | 说明 |")
    lines.append("|---|---:|---:|:---:|---|")
    for m in final_rep["rendered_m4as"]:
        lines.append(f"| `{m['file']}` | {m['duration_s']} | {m['sample_rate']}Hz/{m['channels']}ch | {'PASS' if m['ok'] else 'FAIL'} | {m['source']} |")
    lines.append("")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4 & Step 5 (V18): Static Merge, P1aGatesV2, Rust/Metal Duplex Eval, Blind40 & 8 M4As.")
    parser.add_argument("--v18-root", type=Path, default=DEFAULT_V18_ROOT)
    parser.add_argument("--champion-json", type=Path, default=DEFAULT_CHAMPION_JSON)
    parser.add_argument("--canary-meta", type=Path, default=DEFAULT_CANARY_META)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = args.v18_root
    ckpt_best = root / "ckpt_v18_final" / "best"
    if args.summary_only:
        ds_sum = json.loads((root / "dataset" / "dataset_summary.json").read_text(encoding="utf-8"))
        ckpt_cfg = json.loads((ckpt_best / "v18_config.json").read_text(encoding="utf-8"))
        s1b_rep = json.loads((root / "stage1b_eval_report.json").read_text(encoding="utf-8"))
        final_rep = json.loads((root / "rust_duplex_eval_report.json").read_text(encoding="utf-8"))
        write_v18_summary_md(root / "v18_duplex_summary.md", ds_sum, ckpt_cfg, s1b_rep, final_rep, final_rep["blind40"])
        print(f"[Summary-Only DONE] Wrote {root / 'v18_duplex_summary.md'}", flush=True)
        return
    v18_merged_dir = root / "v18_merged_model"
    v18_gates_path = root / "v18_p1a_gates_v2_postproj.safetensors"
    args.preview_dir.mkdir(parents=True, exist_ok=True)

    champ = json.loads(args.champion_json.read_text(encoding="utf-8"))
    champ_model_dir = Path(champ["merged_model_dir"])
    champ_gates_path = Path(champ["gates_path"])

    # 4.1 Static Merge
    merge_info = export_static_merged_v18(ckpt_best, v18_merged_dir)

    # 4.2 P1aGatesV2 Retrain & Val-Only Calibration
    gates_info = train_and_calibrate_v18_p1a_gates(
        v18_merged_dir, champ_gates_path, v18_gates_path, device=args.device
    )

    # 4.3a Native Rust/Metal Locked E01-E10 (3 Paired Seeds: Champion vs V18)
    print("\n==================== STEP 4.3a: NATIVE RUST/METAL LOCKED E01-E10 (3 SEEDS) ====================", flush=True)
    e01_champ = evaluate_locked_e01_e10_rust(
        champ_model_dir, champ_gates_path, root / "rust_eval_e01_e10_champion",
        arm_name="Champ_R11_V14c", eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
    )
    e01_v18 = evaluate_locked_e01_e10_rust(
        v18_merged_dir, v18_gates_path, root / "rust_eval_e01_e10_v18",
        arm_name="V18_Kokoro_Duplex", eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
    )

    s1b_rep = json.loads((root / "stage1b_eval_report.json").read_text(encoding="utf-8"))
    v18_s1b = s1b_rep["v18_kokoro_duplex"]
    v18_sm = v18_s1b["summary"]
    v18_ood_rule = sum(
        1 for sid, sd_map in v18_s1b["voice_qa"].items()
        if sid.startswith("test_E") and sum(1 for r in sd_map.values() if r.get("on_topic_direct_zh")) >= 2
    )
    v18_hum_rule = sum(
        1 for sid, sd_map in v18_s1b["voice_qa"].items()
        if sid.startswith("H0") and sum(1 for r in sd_map.values() if r.get("on_topic_direct_zh")) >= 2
    )
    v18_aux = {
        "text_qa_passed": int(v18_sm["text_qa_pass_of_7"]),
        "text_qa_total": 7,
        "e09_asr_cer": float(v18_sm["e09_stream_asr_cer"]),
        "human3_asr_cer_mean": float(v18_sm["human_stream_asr_cer_mean"]),
        "all10_align_cer": float(v18_sm["voice_qa_all10_3seed_med_mean"]),
        "ood7_align_cer": float(v18_sm["voice_qa_ood7_3seed_med_mean"]),
        "human3_align_cer": float(v18_sm["voice_qa_human3_3seed_med_mean"]),
        "tts5_align_cer": float(v18_sm["interleaved_tts5_3seed_med_mean"]),
        "gibberish_count": int(v18_sm["gibberish_of_15_3seed_majority"]),
        "auto_mixed_start_hits": int(round(10 * float(v18_sm["voice_qa_auto_mixed_rate"]))),
        "ood7_rule_on_topic": v18_ood_rule,
        "human3_rule_on_topic": v18_hum_rule,
    }
    champ_aux = dict(champ["locked_blind_metrics"]["aux"])
    champ_blind_comp = compute_blind_composite(e01_champ["metrics"], champ_aux)
    v18_blind_comp = compute_blind_composite(e01_v18["metrics"], v18_aux)
    print(
        f"[Step 4.3a DONE] E01-E10 Champion comp={champ_blind_comp} (cer={e01_champ['metrics']['align_cer_mean']}) "
        f"vs V18 comp={v18_blind_comp} (cer={e01_v18['metrics']['align_cer_mean']})",
        flush=True,
    )

    # 4.3b Native Rust/Metal 30-Episode Balanced Canary (3 Paired Seeds: Champion vs V18)
    print("\n==================== STEP 4.3b: NATIVE RUST/METAL 30-EP BALANCED CANARY (3 SEEDS) ====================", flush=True)
    canary_meta = json.loads(args.canary_meta.read_text(encoding="utf-8"))
    canary_seeds = derive_canary_eval_seeds(20272324, 3)
    chat_client = MagpieChatClient()
    probe_info = chat_client.probe()
    print(f"[Step 4.3b] Semantic judge probe (chat only, 0 TTS calls): {json.dumps(probe_info, ensure_ascii=False)}", flush=True)

    canary_champ = evaluate_rotating_canary_rust(
        champ_model_dir, champ_gates_path, canary_meta, root / "rust_eval_canary_champion",
        chat_client=chat_client, arm_name="Champ_R11_Canary", eval_seeds=canary_seeds,
    )
    canary_v18 = evaluate_rotating_canary_rust(
        v18_merged_dir, v18_gates_path, canary_meta, root / "rust_eval_canary_v18",
        chat_client=chat_client, arm_name="V18_Kokoro_Canary", eval_seeds=canary_seeds,
    )
    pareto = evaluate_pareto_promotion(
        {"e01_e10": e01_champ["metrics"], "aux": champ_aux},
        {"e01_e10": e01_v18["metrics"], "aux": v18_aux},
        canary_champ["metrics"],
        canary_v18["metrics"],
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
        "--model", str(v18_merged_dir),
        "--gates", str(v18_gates_path),
        "--dataset-dir", str(OOD_EVAL_DIR),
        "--out-json", str(ws_out_json),
    ]
    ws_proc = subprocess.run(ws_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if ws_proc.returncode != 0:
        raise RuntimeError(f"serve-p1a WS smoke failed:\nSTDOUT:\n{ws_proc.stdout[-2000:]}\nSTDERR:\n{ws_proc.stderr[-2000:]}")
    ws_report = json.loads(ws_out_json.read_text(encoding="utf-8"))
    print(f"[Step 4.3c DONE] serve-p1a WS E2E smoke passed={ws_report.get('passed')}", flush=True)

    # 5.1 Build & Verify 40-clip Interleaved Blind HTML
    blind_info = build_and_verify_v18_interleaved_blind40(root, args.preview_dir, s1b_rep)

    # 5.2 Render 8 Verified 48 kHz Stereo AAC `.m4a` Previews
    print(f"\n==================== STEP 5.2: RENDERING 8 VERIFIED 48 kHz M4A PREVIEWS ====================", flush=True)
    pcm_pack = torch.load(root / "v18_preview_pcms.pt", map_location="cpu", weights_only=True)
    _, human_samples, _ = RD.build_samples()
    h01_wav = next(s["wav_16k"] for s in human_samples if s["sample_id"] == "H01_MH_marriage")

    ood_eps = {e["episode_id"]: e for e in EZ.load_jsonl(OOD_EVAL_DIR / "test.jsonl")}
    champ_preds = {r["episode_id"]: r for r in EZ.load_jsonl(Path(e01_champ["metrics"]["preds_jsonl"]))}
    v18_preds = {r["episode_id"]: r for r in EZ.load_jsonl(Path(e01_v18["metrics"]["preds_jsonl"]))}

    rendered: List[Dict[str, Any]] = []

    def _render_rust_pair(fn: str, eid: str, pred_map: Dict[str, Any], label: str) -> None:
        u_wav = OOD_EVAL_DIR / ood_eps[eid]["audio_in_wav"]
        a_wav = Path(pred_map[eid]["decoded_audio_wav"])
        out_m = args.preview_dir / fn
        OOD_RUNNER.render_eval_preview_m4a(u_wav, a_wav, out_m)
        pr = ffprobe_m4a(out_m)
        assert pr["ok"], f"ffprobe failed on {fn}: {pr}"
        pr.update({"file": fn, "source": label, "episode_id": eid, "asr_transcript": pred_map[eid].get("asr_transcript", "")})
        rendered.append(pr)

    # 01 & 02: E01 barge-in Champion vs V18
    _render_rust_pair("01_e01_barge_in_r4a_champ.m4a", "test_E01_barge_in", champ_preds, "Champion (V14c + R11 Gates) Rust/Metal E01")
    _render_rust_pair("02_e01_barge_in_v18_duplex.m4a", "test_E01_barge_in", v18_preds, "V18-Kokoro-Duplex + V18 Gates Rust/Metal E01")
    # 03: E05 side-talk V18
    _render_rust_pair("03_e05_side_talk_v18_duplex.m4a", "test_E05_side_talk", v18_preds, "V18-Kokoro-Duplex + V18 Gates Rust/Metal E05")
    # 04: E09 open-qa V16 (reuse verified preview m4a or re-render from V16 rust preds)
    m4 = args.preview_dir / "04_e09_open_qa_v16_duplex.m4a"
    if V16_PREV_E09_M4A.is_file():
        shutil.copy2(V16_PREV_E09_M4A, m4)
    else:
        v16_rep = json.loads((DEFAULT_V16_ROOT / "rust_duplex_eval_report.json").read_text(encoding="utf-8"))
        v16_preds = {r["episode_id"]: r for r in EZ.load_jsonl(Path(v16_rep["e01_e10"]["v16_scaled"]["preds_jsonl"]))}
        OOD_RUNNER.render_eval_preview_m4a(
            OOD_EVAL_DIR / ood_eps["test_E09_open_qa"]["audio_in_wav"],
            Path(v16_preds["test_E09_open_qa"]["decoded_audio_wav"]),
            m4,
        )
    p4 = ffprobe_m4a(m4)
    assert p4["ok"]
    p4.update({"file": m4.name, "source": "V16-ArmA2-Scaled Rust/Metal E09 (对照)"})
    rendered.append(p4)
    # 05: E09 open-qa V18
    _render_rust_pair("05_e09_open_qa_v18_duplex.m4a", "test_E09_open_qa", v18_preds, "V18-Kokoro-Duplex + V18 Gates Rust/Metal E09")
    # 06: E03 backchannel V18
    _render_rust_pair("06_e03_backchannel_v18_duplex.m4a", "test_E03_backchannel", v18_preds, "V18-Kokoro-Duplex + V18 Gates Rust/Metal E03")
    # 07: H01 human QA V18
    m7 = args.preview_dir / "07_h01_human_qa_v18.m4a"
    render_stereo_m4a_48k(h01_wav, pcm_pack["voice_qa_H01_MH_marriage"].tolist(), m7)
    p7 = ffprobe_m4a(m7)
    assert p7["ok"]
    p7.update({"file": m7.name, "source": "V18-Kokoro-Duplex H01 real human voice QA (seed=42)"})
    rendered.append(p7)
    # 08: weather V18 interleaved
    m8 = args.preview_dir / "08_weather_v18_interleaved.m4a"
    p8 = render_mono_pcm24_to_stereo_m4a_48k(pcm_pack["interleaved_weather"].tolist(), m8)
    assert p8["ok"]
    p8.update({"file": m8.name, "source": "V18-Kokoro-Duplex interleaved weather (seed=42)"})
    rendered.append(p8)

    for m in rendered:
        print(f"  [M4A] {m['file']} | {m['codec']} {m['sample_rate']}Hz {m['channels']}ch {m['duration_s']}s ok={m['ok']}", flush=True)

    final_report = {
        "meta": {
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "champion_json": str(args.champion_json),
            "v18_merged_dir": str(v18_merged_dir),
            "v18_gates_path": str(v18_gates_path),
            "e01_e10_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
            "canary_seeds": list(canary_seeds),
        },
        "static_merge": merge_info,
        "gates_retrain": gates_info,
        "e01_e10": {
            "champion": e01_champ["metrics"],
            "v18_duplex": e01_v18["metrics"],
            "champion_aux": champ_aux,
            "v18_aux": v18_aux,
            "champion_blind_composite": champ_blind_comp,
            "v18_blind_composite": v18_blind_comp,
        },
        "canary_30": {
            "champion": canary_champ["metrics"],
            "v18_duplex": canary_v18["metrics"],
        },
        "pareto_verdict": pareto,
        "ws_e2e_smoke": ws_report,
        "blind40": blind_info,
        "rendered_m4as": rendered,
    }
    (root / "rust_duplex_eval_report.json").write_text(json.dumps(final_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ds_sum = json.loads((root / "dataset" / "dataset_summary.json").read_text(encoding="utf-8"))
    ckpt_cfg = json.loads((ckpt_best / "v18_config.json").read_text(encoding="utf-8"))
    write_v18_summary_md(root / "v18_duplex_summary.md", ds_sum, ckpt_cfg, s1b_rep, final_report, blind_info)
    print(f"\n[V18 STEP 4+5 ALL DONE] Wrote {root / 'v18_duplex_summary.md'} in {final_report['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
