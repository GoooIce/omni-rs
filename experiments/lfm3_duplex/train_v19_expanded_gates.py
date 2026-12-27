#!/usr/bin/env python3
"""Part B.2 (V19 M3 + Expanded Gates): Extract frozen V19 features on expanded 6-family corpus (~1000 train / 120 val),
retrain `DuplexListenGateV2`, compare frozen Champion vs retrained `BargeInGateV2(2048)` STRICTLY on `val_expanded`,
calibrate thresholds strictly on `val_expanded`, and export `v19_m3_expanded_p1a_gates_v2_postproj.safetensors`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RSI_DIR = EXP_DIR / "rsi"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(RSI_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_v19_chengshu_bilingual_dataset import resolve_device_auto
from decoupled_trainer import _attach_v2_acoustic_to_listen_seqs
from duplex_studio.audio import read_wav_channels_f32
from p1a_duplex_gates import AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, BargeInGate
from p1a_duplex_gates_v2 import (
    ACOUSTIC_FEAT_DIM_V2,
    CausalAcousticStateV2,
    P1aGateConfigV2,
    load_p1a_gates_v2_safetensors,
    save_p1a_gates_v2_safetensors,
)
from train_p1a_gates import eval_barge_gate_offline, extract_split_features, load_jsonl
from train_p1a_gates_v2 import (
    calibrate_v2_strictly_on_val,
    eval_listen_cached_v2,
    predict_listen_probs_v2,
    train_barge_gate_v2,
    train_listen_gate_v2,
)
from train_zh_duplex import _import_loop_lfm3, _resolve_dtype

V19_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v19_chengshu_bilingual"
EXPANDED_DIR = V19_ROOT / "expanded_gates"
V19_MERGED = V19_ROOT / "v19_merged_model"
CHAMPION_JSON = REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "champion.json"
OUT_GATES_PATH = V19_ROOT / "v19_m3_expanded_p1a_gates_v2_postproj.safetensors"


@torch.no_grad()
def attach_postproj_barge_features(
    barge_seqs: List[Dict[str, Any]],
    episodes: Sequence[Dict[str, Any]],
    dataset_dir: Path,
    ap_mod: torch.nn.Module,
    device: str,
    dtype: torch.dtype,
) -> List[Dict[str, Any]]:
    """Project `barge_seqs['e_enc']` from 768 -> 2048 via frozen V19 AudioProjector + attach 14-dim CausalAcousticStateV2."""
    ep_map = {e["episode_id"]: e for e in episodes}
    wav_cache: Dict[str, np.ndarray] = {}
    out: List[Dict[str, Any]] = []
    for s in barge_seqs:
        eid = s["episode_id"]
        if eid not in wav_cache:
            chs, sr = read_wav_channels_f32(dataset_dir / ep_map[eid]["audio_in_wav"])
            assert sr == AUDIO_IN_SAMPLE_RATE
            wav_cache[eid] = np.asarray(chs[0], dtype=np.float32)
        wav = wav_cache[eid]
        s_start = int(s["start_chunk"])
        e_768 = s["e_enc"].to(device=device, dtype=dtype)  # [L, 768]
        e_2048 = ap_mod(e_768.unsqueeze(0)).squeeze(0).to(device="cpu", dtype=torch.bfloat16)  # [L, 2048]
        L = int(e_2048.shape[0])

        ac_ep = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
        for c in range(max(1, min(s_start, 9))):
            sl = wav[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
            if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
            ac_ep.step(sl)
        ac_loc = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
        ac_loc.noise_floor_db = ac_ep.noise_floor_db
        a2 = np.zeros((L, ACOUSTIC_FEAT_DIM_V2), dtype=np.float32)
        for k in range(L):
            c = s_start + k
            sl = wav[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
            if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
            a2[k] = ac_loc.step(sl)

        ns = dict(s)
        ns["e_enc"] = e_2048
        ns["a_feat"] = torch.from_numpy(a2)
        ns["six_family"] = ep_map[eid].get("six_family", s.get("family"))
        out.append(ns)
    return out


def attach_six_family_and_hesitation(
    listen_seqs: List[Dict[str, Any]],
    episodes: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    ep_map = {e["episode_id"]: e for e in episodes}
    for s in listen_seqs:
        ep = ep_map[s["episode_id"]]
        s["six_family"] = ep.get("six_family", s.get("family"))
        hes = ep.get("annotations", {}).get("hesitation_pause_chunks", [])
        if hes:
            seg_start = int(s["seg_start"])
            L = int(s["h_lm"].shape[0])
            s["hesitation_pause_rel"] = [int(c) - seg_start for c in hes if 0 <= int(c) - seg_start < L]
        else:
            s.setdefault("hesitation_pause_rel", [])
    return listen_seqs


def per_six_family_val_report(
    listen_gate: torch.nn.Module,
    val_listen: Sequence[Dict[str, Any]],
    cfg: P1aGateConfigV2,
    device: str,
) -> Dict[str, Any]:
    cached = predict_listen_probs_v2(listen_gate, val_listen, device=device)
    by_fam: Dict[str, List[Tuple[Dict[str, Any], np.ndarray, np.ndarray]]] = {}
    for item in cached:
        by_fam.setdefault(str(item[0].get("six_family", item[0].get("family"))), []).append(item)

    rep: Dict[str, Any] = {}
    for fam, items in sorted(by_fam.items()):
        m = eval_listen_cached_v2(
            items,
            tau_speak=cfg.tau_speak,
            tau_speak_low=cfg.tau_speak_low,
            tau_speak_fast=cfg.tau_speak_fast,
            tau_speak_post_bc=cfg.tau_speak_post_bc,
            post_bc_min_silence=cfg.post_bc_min_silence_chunks,
            post_bc_hold=cfg.post_bc_hold_chunks,
            bc_cooldown=cfg.bc_cooldown_chunks,
            bc_min_turn=cfg.bc_min_turn_chunks,
            bc_min_silence=cfg.bc_min_silence_chunks,
            bc_max_silence=cfg.bc_max_silence_chunks,
        )
        rep[fam] = {
            "n_segs": len(items),
            "onset_hits": m["onset_hits"],
            "onset_tot": m["onset_tot"],
            "onset_recall": m["onset_recall"],
            "onset_early_fp": m["onset_early_fp"],
            "idle_fp_rate": m["idle_fp_rate"],
            "side_talk_fp_rate": m["side_talk_fp_rate"],
            "side_talk_post_fp_rate": m["side_talk_post_fp_rate"],
            "bc_span_hits": m["bc_span_hits"],
            "bc_span_tot": m["bc_span_tot"],
            "bc_span_recall": m["bc_span_recall"],
            "bc_fp_chunks": m["bc_fp_chunks"],
        }
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & calibrate P1aGatesV2 on expanded 6-family corpus using frozen V19.")
    parser.add_argument("--expanded-dir", type=Path, default=EXPANDED_DIR)
    parser.add_argument("--v19-merged-dir", type=Path, default=V19_MERGED)
    parser.add_argument("--champion-json", type=Path, default=CHAMPION_JSON)
    parser.add_argument("--out-gates", type=Path, default=OUT_GATES_PATH)
    parser.add_argument("--epochs-listen", type=int, default=26)
    parser.add_argument("--epochs-barge", type=int, default=26)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev = resolve_device_auto(args.device)
    dtype = _resolve_dtype("bf16", dev)

    tr_eps = load_jsonl(args.expanded_dir / "train_expanded.jsonl")
    va_eps = load_jsonl(args.expanded_dir / "val_expanded.jsonl")
    print(f"[TrainGates] Loaded expanded corpus: train={len(tr_eps)}, val={len(va_eps)}", flush=True)

    # 1. Extract or load frozen V19 features (h_lm + 2048-dim post-projector e_proj + 14-dim acoustic)
    feat_cache = args.expanded_dir / "v19_expanded_feature_cache.pt"
    if feat_cache.is_file():
        print(f"[TrainGates] Loading cached frozen V19 features from {feat_cache}...", flush=True)
        fc = torch.load(feat_cache, map_location="cpu", weights_only=False)
        tr_listen, va_listen = fc["tr_listen"], fc["va_listen"]
        tr_barge, va_barge = fc["tr_barge"], fc["va_barge"]
    else:
        print(f"[TrainGates] Extracting frozen V19 features on {dev} ({dtype}) for {len(tr_eps)} train + {len(va_eps)} val...", flush=True)
        loop_mod = _import_loop_lfm3()
        full_omni, processor = loop_mod.load_lfm3_omni_full(str(args.v19_merged_dir), device=dev, dtype=dtype)
        full_omni.eval()
        try:
            ap_mod = full_omni.model.audio_projector
            tr_feat = extract_split_features(tr_eps, args.expanded_dir, full_omni, processor, device=dev, dtype=dtype, split_name="v19_exp_train")
            va_feat = extract_split_features(va_eps, args.expanded_dir, full_omni, processor, device=dev, dtype=dtype, split_name="v19_exp_val")

            tr_listen = attach_six_family_and_hesitation(
                _attach_v2_acoustic_to_listen_seqs(tr_feat["listen_seqs"], tr_eps, args.expanded_dir), tr_eps
            )
            va_listen = attach_six_family_and_hesitation(
                _attach_v2_acoustic_to_listen_seqs(va_feat["listen_seqs"], va_eps, args.expanded_dir), va_eps
            )
            tr_barge = attach_postproj_barge_features(tr_feat["barge_seqs"], tr_eps, args.expanded_dir, ap_mod, dev, dtype)
            va_barge = attach_postproj_barge_features(va_feat["barge_seqs"], va_eps, args.expanded_dir, ap_mod, dev, dtype)

            torch.save(
                {"tr_listen": tr_listen, "va_listen": va_listen, "tr_barge": tr_barge, "va_barge": va_barge},
                feat_cache,
            )
            print(
                f"[TrainGates] Saved feature cache ({feat_cache.stat().st_size / 1e6:.1f} MB): "
                f"listen={len(tr_listen)}/{len(va_listen)}, barge={len(tr_barge)}/{len(va_barge)}",
                flush=True,
            )
        finally:
            del full_omni, processor
            gc.collect()
            if dev == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()

    # Load frozen Champion post-projector BargeInGateV2(2048) for apples-to-apples val_expanded comparison
    champ_meta = json.loads(args.champion_json.read_text(encoding="utf-8"))
    champ_gates_path = Path(champ_meta["gates_path"])
    _, champ_barge_gate, champ_cfg = load_p1a_gates_v2_safetensors(champ_gates_path, device=dev, dtype=torch.float32)
    assert int(champ_cfg.enc_hidden_dim) == 2048

    # 2. Train DuplexListenGateV2 on expanded ~1000-ep corpus, selecting strictly on val_expanded (120 eps)
    cfg = P1aGateConfigV2()
    cfg.enc_hidden_dim = 2048
    cfg.post_bc_hold_chunks = 4
    cfg.audio_temperature = 0.4
    cfg.audio_repetition_penalty = 1.2
    cfg.audio_repetition_window = 64
    cfg.text_repetition_penalty = 1.1

    print(
        f"\n[TrainGates] Training DuplexListenGateV2 ({len(tr_listen)} train / {len(va_listen)} val segs) on {dev}...",
        flush=True,
    )
    listen_gate, listen_hist = train_listen_gate_v2(
        tr_listen,
        va_listen,
        cfg,
        device=dev,
        epochs=args.epochs_listen,
        lr=1.0e-3,
        weight_decay=6e-2,
        concat_prob=0.25,
        bc_pos_weight=20.0,
        spk_pos_weight=6.5,
        seed=args.seed,
    )

    # 3. Compare frozen Champion BargeInGateV2(2048) vs freshly retrained BargeInGateV2(2048) STRICTLY on val_expanded!
    print(
        f"\n[TrainGates] Training candidate BargeInGateV2(2048) ({len(tr_barge)} train / {len(va_barge)} val spans)...",
        flush=True,
    )
    cand_barge_gate, barge_hist = train_barge_gate_v2(
        tr_barge,
        va_barge,
        cfg,
        device=dev,
        epochs=args.epochs_barge,
        lr=1.2e-3,
        weight_decay=2e-2,
        seed=args.seed,
    )

    # Calibrate BOTH options strictly on val_expanded (120 eps) and pick strictly by val_expanded barge score!
    cfg_frozen = P1aGateConfigV2(**cfg.to_dict())
    cfg_frozen.tau_barge = float(champ_cfg.tau_barge)
    cfg_frozen.barge_confirm_chunks = int(champ_cfg.barge_confirm_chunks)
    cfg_frozen.barge_min_speaking_chunks = int(champ_cfg.barge_min_speaking_chunks)
    cfg_frozen.barge_min_snr_db = float(champ_cfg.barge_min_snr_db)
    cfg_frozen.barge_replay_chunks = int(champ_cfg.barge_replay_chunks)

    cal_frozen = calibrate_v2_strictly_on_val(
        listen_gate, champ_barge_gate, va_listen, va_barge, cfg_frozen, device=dev, freeze_barge_calibration=True
    )
    cfg_retrain = P1aGateConfigV2(**cfg.to_dict())
    cal_retrain = calibrate_v2_strictly_on_val(
        listen_gate, cand_barge_gate, va_listen, va_barge, cfg_retrain, device=dev, freeze_barge_calibration=False
    )

    print(
        f"\n[TrainGates] BargeInGateV2(2048) val_expanded comparison:\n"
        f"  Frozen Champion: score={cal_frozen['barge_val_score']:.4f} metrics={cal_frozen['barge_val_metrics']}\n"
        f"  Retrained Exp  : score={cal_retrain['barge_val_score']:.4f} metrics={cal_retrain['barge_val_metrics']}",
        flush=True,
    )

    # Pick strictly by val_expanded score (require >= +0.01 margin to replace battle-tested frozen Champion barge gate)
    if cal_retrain["barge_val_score"] > cal_frozen["barge_val_score"] + 0.01:
        chosen_barge_tag = "retrained_expanded_barge_v2_2048"
        chosen_barge = cand_barge_gate
        chosen_cfg = cfg_retrain
        chosen_cal = cal_retrain
    else:
        chosen_barge_tag = "frozen_champion_barge_v2_2048"
        chosen_barge = champ_barge_gate
        chosen_cfg = cfg_frozen
        chosen_cal = cal_frozen

    # Lock generation & runtime invariants
    chosen_cfg.enc_hidden_dim = 2048
    chosen_cfg.audio_temperature = 0.4
    chosen_cfg.audio_repetition_penalty = 1.2
    chosen_cfg.audio_repetition_window = 64
    chosen_cfg.text_repetition_penalty = 1.1
    chosen_cfg.post_bc_hold_chunks = 4

    save_p1a_gates_v2_safetensors(args.out_gates, listen_gate, chosen_barge, chosen_cfg, dtype=torch.float32)
    fam_breakdown = per_six_family_val_report(listen_gate, va_listen, chosen_cfg, dev)

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "out_gates_path": str(args.out_gates),
        "train_episodes": len(tr_eps),
        "val_episodes": len(va_eps),
        "train_listen_segs": len(tr_listen),
        "val_listen_segs": len(va_listen),
        "train_barge_spans": len(tr_barge),
        "val_barge_spans": len(va_barge),
        "chosen_barge_gate": chosen_barge_tag,
        "barge_ab_val_expanded": {
            "frozen_champion": {"score": cal_frozen["barge_val_score"], "metrics": cal_frozen["barge_val_metrics"]},
            "retrained_expanded": {"score": cal_retrain["barge_val_score"], "metrics": cal_retrain["barge_val_metrics"]},
        },
        "listen_best_epoch": listen_hist["best_epoch"],
        "listen_best_val_sel_score": listen_hist["best_val_sel_score"],
        "val_calibration": chosen_cal,
        "val_six_family_breakdown": fam_breakdown,
    }
    rep_path = args.expanded_dir / "train_v19_expanded_gates_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== V19 EXPANDED GATES EXPORTED ===", flush=True)
    print(f"Saved: {args.out_gates} ({args.out_gates.stat().st_size / 1024:.1f} KB)", flush=True)
    print(f"Chosen BargeGate: {chosen_barge_tag}", flush=True)
    print(f"Calibrated cfg: tau_speak={chosen_cfg.tau_speak}, tau_speak_low={chosen_cfg.tau_speak_low}, tau_bc={chosen_cfg.tau_bc}, tau_barge={chosen_cfg.tau_barge}, post_bc_hold={chosen_cfg.post_bc_hold_chunks}", flush=True)
    print("6-Family val_expanded breakdown:", json.dumps(fam_breakdown, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
