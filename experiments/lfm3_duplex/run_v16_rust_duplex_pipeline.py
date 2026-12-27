#!/usr/bin/env python3
"""Step 4 & Step 5: V16-ArmA2-Scaled Static Merge, P1aGatesV2 Sync, Native Rust/Metal Duplex Eval & 8 M4A Previews.

Strict invariants:
  - ZERO modifications to `crates/lfm3-omni/`, `crates/lfm3-duplex/`, `duplex-corpus/`,
    `stage3_rust_metal_v14c/`, or `rsi_engine/champion.json` / `rsi_ledger.jsonl`.
  - ZERO OOD E01-E10 / H01-H03 / canary leakage into P1aGatesV2 training or calibration.
  - Exports ONE static-merged `v16_merged_model/model.safetensors` with 665-tensor 1:1 verification
    and `depth_embeddings max_abs_diff == 0.0`.
  - Retrains `DuplexListenGateV2` on frozen `v16_merged_model` (`train.jsonl` 291 eps), verifies &
    reuses frozen Champion `BargeInGateV2(2048)` on `val.jsonl` (20 eps), calibrates strictly on `val.jsonl`.
  - Runs compiled Release+Metal `./target/release/lfm3-duplex eval-p1a` side-by-side for Champion vs V16
    on locked `E01-E10` (3 paired seeds) AND 30-episode balanced rotating canary (3 paired seeds).
  - Runs `serve-p1a` WebSocket E2E smoke test with clean process teardown (0 orphan processes).
  - Renders 8 `ffprobe`-verified 48 kHz stereo AAC `.m4a` previews into `stage1b_v16_scaled_preview/`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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

from decoupled_trainer import _attach_v2_acoustic_to_listen_seqs
from eval_stage1b_interleaved import MODEL_DIR, render_stereo_m4a_48k
from eval_v16_arma import ffprobe_m4a, render_mono_pcm24_to_stereo_m4a_48k
import eval_zh_duplex as EZ
from magpie_client import MagpieChatClient
from p1a_duplex_gates import BargeInGate
from p1a_duplex_gates_v2 import (
    P1aGateConfigV2,
    load_p1a_gates_v2_safetensors,
    save_p1a_gates_v2_safetensors,
)
from prepare_stage3_rust_assets import extract_postproj_barge_seqs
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

DEFAULT_SCALED_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma2_scaled"
DEFAULT_CHAMPION_JSON = REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "champion.json"
DEFAULT_CANARY_META = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "rounds" / "round_11" / "rotating_canary" / "canary_meta.json"
)
DEFAULT_PREVIEW_DIR = DEFAULT_SCALED_ROOT / "preview_v16_scaled"
PREV_WEATHER_V14C_M4A = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma_zero_shift" / "preview_arma" / "02_weather_v14c_champ.m4a"
)


def export_static_merged_v16(ckpt_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """1:1 static merge of V16-ArmA2-Scaled (142 LM + 6 AP + 22 DD LoRA) into standard `model.safetensors`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir).free / (1024.0 ** 3)
    print(f"[Step 4.1] Disk free at {out_dir}: {free_gb:.2f} GiB", flush=True)
    assert free_gb >= 15.0, f"Insufficient disk space: {free_gb:.2f} GiB < 15.0 GiB"

    # Symlink config, tokenizer, audio_tokenizer, generation_config.json, etc.
    for item in MODEL_DIR.iterdir():
        if item.name in ("model.safetensors", "__pycache__"):
            continue
        dst = out_dir / item.name
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            continue
        os.symlink(item.resolve(), dst)

    # Verify generation_config.json locks 0.4 / 1.2 / 64
    gen_cfg = json.loads((out_dir / "generation_config.json").read_text(encoding="utf-8"))
    assert float(gen_cfg.get("audio_temperature", -1)) == 0.4
    assert float(gen_cfg.get("audio_repetition_penalty", -1)) == 1.2
    assert int(gen_cfg.get("audio_repetition_window", -1)) == 64

    stock_path = MODEL_DIR / "model.safetensors"
    merged_path = out_dir / "model.safetensors"

    t0 = time.perf_counter()
    print(f"[Step 4.1] Loading stock {stock_path} on CPU for 1:1 static merge...", flush=True)
    tensors = load_safetensors(str(stock_path), device="cpu")
    orig_keys = set(tensors.keys())
    dd_emb_refs = {k: v.clone() for k, v in tensors.items() if k.startswith("model.depth_decoder.depth_embeddings.")}

    cfg = json.loads((ckpt_dir / "arma_config.json").read_text(encoding="utf-8"))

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
        assert tuple(delta.shape) == tuple(w_base.shape), f"LM shape mismatch {st_key}"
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

    # 3. Merge 22 DepthDecoder LoRA layers (depth_embeddings UNTOUCHED!)
    dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_adapter_file"]), device="cpu")
    dd_scale = float(cfg["depth_lora_alpha"]) / float(cfg["depth_lora_rank"])
    dd_pfxs = sorted({k.rsplit(".", 1)[0] for k in dd_sd.keys() if k.endswith(".lora_a")})
    replaced_dd = 0
    dd_max_delta = 0.0
    for pfx in dd_pfxs:
        rest = pfx[len("depth_decoder.") :]
        st_key = f"model.depth_decoder.{rest}.weight"
        assert st_key in tensors, f"Missing DD key {st_key}"
        w_base = tensors[st_key]
        delta = (dd_sd[f"{pfx}.lora_b"].float() @ dd_sd[f"{pfx}.lora_a"].float()) * dd_scale
        assert tuple(delta.shape) == tuple(w_base.shape), f"DD shape mismatch {st_key}"
        dd_max_delta = max(dd_max_delta, float(delta.abs().max().item()))
        tensors[st_key] = (w_base.float() + delta).to(dtype=w_base.dtype).contiguous()
        replaced_dd += 1

    assert set(tensors.keys()) == orig_keys
    assert replaced_lm == 142 and replaced_ap == 6 and replaced_dd == 22, (
        f"Expected 142/6/22, got {replaced_lm}/{replaced_ap}/{replaced_dd}"
    )

    # Verify depth_embeddings max_abs_diff == 0.0
    dd_emb_diff = max(float((tensors[k].float() - ref.float()).abs().max().item()) for k, ref in dd_emb_refs.items())
    assert dd_emb_diff == 0.0, f"depth_embeddings drifted during static merge: {dd_emb_diff}"

    print(f"[Step 4.1] Saving 665-tensor merged model.safetensors -> {merged_path}...", flush=True)
    save_safetensors(tensors, str(merged_path), metadata={"format": "pt", "source": "v16_arma2_scaled_static_merge"})
    del tensors

    # Verify readback 1:1 against stock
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
        "replaced_dd_lora": replaced_dd,
        "dd_max_delta": round(dd_max_delta, 6),
        "depth_embeddings_max_abs_diff": dd_emb_diff,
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


def train_and_calibrate_v16_p1a_gates(
    v16_merged_dir: Path,
    champion_gates_path: Path,
    out_gates_path: Path,
    *,
    seed: int = 20261227,
    device: str = "mps",
) -> Dict[str, Any]:
    """Re-extract streaming h_lm on frozen V16 merged backbone (train 291 + val 20), train ListenGateV2, verify frozen Champion BargeInGateV2."""
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)

    base_train_eps = load_jsonl(V10_TIMING_DATASET_DIR / "train.jsonl")
    base_val_eps = load_jsonl(V10_TIMING_DATASET_DIR / "val.jsonl")
    for ep in base_train_eps + base_val_eps:
        v = str(ep.get("user_voice", ""))
        assert "Wise_Woman" not in v and "Friendly_Person" not in v, f"OOD voice leakage: {ep['episode_id']}"
        assert not str(ep.get("episode_id", "")).startswith("test_E"), f"OOD episode leakage: {ep['episode_id']}"

    feat_cache_p = out_gates_path.parent / "v16_listen_feature_cache.pt"
    if feat_cache_p.is_file():
        print(f"[Step 4.2] Reusing cached V16 streaming listen features: {feat_cache_p}", flush=True)
        fc = torch.load(feat_cache_p, map_location="cpu", weights_only=False)
        tr_listen, va_listen = fc["train"], fc["val"]
    else:
        print(
            f"[Step 4.2] Extracting frozen V16 streaming h_lm on {len(base_train_eps)} train + {len(base_val_eps)} val eps...",
            flush=True,
        )
        loop_mod = _import_loop_lfm3()
        full_omni, processor = loop_mod.load_lfm3_omni_full(str(v16_merged_dir), device=dev, dtype=dtype)
        full_omni.eval()
        try:
            tr_feat = extract_split_features(
                base_train_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="v16_train"
            )
            va_feat = extract_split_features(
                base_val_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="v16_val"
            )
            tr_listen = _attach_v2_acoustic_to_listen_seqs(tr_feat["listen_seqs"], base_train_eps, V10_TIMING_DATASET_DIR)
            va_listen = _attach_v2_acoustic_to_listen_seqs(va_feat["listen_seqs"], base_val_eps, V10_TIMING_DATASET_DIR)
            torch.save({"train": tr_listen, "val": va_listen}, feat_cache_p)
        finally:
            del full_omni, processor
            if dev == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()

    # Load frozen post-projector [L, 2048] barge cache (AudioProjector is 100% identical to V13a-v2!)
    stage3_barge_p = READONLY_STAGE3_DIR / "barge_postproj_cache.pt"
    assert stage3_barge_p.is_file(), f"Missing read-only post-proj barge cache at {stage3_barge_p}"
    b_cache = torch.load(stage3_barge_p, map_location="cpu", weights_only=False)
    va_barge = list(b_cache["val"])

    # Load Champion gates (for frozen BargeInGateV2(2048) + optional warm-start candidate for ListenGateV2)
    champ_lg, champ_bg, champ_cfg = load_p1a_gates_v2_safetensors(
        champion_gates_path, device="cpu", dtype=torch.float32
    )
    champ_listen_sd = {k: v.detach().cpu().clone() for k, v in champ_lg.state_dict().items()}

    # Verify frozen Champion BargeInGateV2(2048) offline on val-20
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
    # Lock exact generation params into config_json
    cfg.audio_temperature = 0.4
    cfg.audio_repetition_penalty = 1.2
    cfg.audio_repetition_window = 64
    cfg.text_repetition_penalty = 1.1
    cfg.text_repetition_window = 32

    # Train DuplexListenGateV2 across 2 fresh seeds + 2 warm-start seeds; select strictly on val.jsonl!
    candidates = [
        ("fresh_s0", None, 0.0, 28, 1.0e-3, seed),
        ("fresh_s1", None, 0.0, 28, 1.0e-3, seed + 101),
        ("warm_s0", champ_listen_sd, 0.15, 24, 5.0e-4, seed + 202),
        ("warm_s1", champ_listen_sd, 0.15, 24, 5.0e-4, seed + 303),
    ]
    best_lg = None
    best_tag = ""
    best_val_sc = -1e9
    cand_logs: List[Dict[str, Any]] = []
    for tag, init_sd, kd_w, epochs, lr, s in candidates:
        lg, lh = train_listen_gate_v2(
            tr_listen,
            va_listen,
            cfg,
            device=dev,
            epochs=epochs,
            lr=lr,
            concat_prob=0.0,
            bc_pos_weight=23.0,
            init_state_dict=init_sd,
            anchor_kd_weight=kd_w,
            anchor_kd_include_bc=False,
            seed=s,
            smoke=False,
        )
        vsc = float(lh.get("best_val_sel_score", -1e9))
        print(f"  [Step 4.2 ListenV2 {tag}] best_val_sel_score={vsc:.4f}", flush=True)
        cand_logs.append({"tag": tag, "best_val_sel_score": round(vsc, 4)})
        if vsc > best_val_sc:
            best_val_sc = vsc
            best_lg = lg
            best_tag = tag

    assert best_lg is not None
    print(f"[Step 4.2] Selected ListenGateV2 candidate={best_tag} (val_sel={best_val_sc:.4f}); calibrating strictly on val.jsonl...", flush=True)
    cal = calibrate_v2_strictly_on_val(
        best_lg,
        barge_gate,
        va_listen,
        va_barge,
        cfg,
        device=dev,
        freeze_barge_calibration=True,
    )
    export_info = save_p1a_gates_v2_safetensors(out_gates_path, best_lg, barge_gate, cfg, dtype=torch.float32)

    # Verify config_json metadata readback
    with safe_open(str(out_gates_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        cdict = json.loads(meta["config_json"])
        assert float(cdict["audio_temperature"]) == 0.4
        assert float(cdict["audio_repetition_penalty"]) == 1.2
        assert int(cdict["audio_repetition_window"]) == 64
        assert float(cdict["text_repetition_penalty"]) == 1.1
        assert int(cdict["enc_hidden_dim"]) == 2048

    summary = {
        "gates_path": str(out_gates_path),
        "selected_listen_candidate": best_tag,
        "candidate_val_scores": cand_logs,
        "barge_val_offline": barge_val_eval,
        "val_calibration": cal,
        "config_verified": cdict,
        "export": export_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"[Step 4.2 DONE] {json.dumps({'selected': best_tag, 'val_sel': best_val_sc, 'elapsed': summary['elapsed_sec']}, ensure_ascii=False)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4 & 5: V16-ArmA2-Scaled Static Merge, P1aGatesV2, Rust/Metal Duplex Eval & 8 Previews.")
    parser.add_argument("--scaled-root", type=Path, default=DEFAULT_SCALED_ROOT)
    parser.add_argument("--champion-json", type=Path, default=DEFAULT_CHAMPION_JSON)
    parser.add_argument("--canary-meta", type=Path, default=DEFAULT_CANARY_META)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = args.scaled_root
    ckpt_best = root / "ckpt_v16_scaled" / "best"
    v16_merged_dir = root / "v16_merged_model"
    v16_gates_path = root / "v16_p1a_gates_v2_postproj.safetensors"

    champ = json.loads(args.champion_json.read_text(encoding="utf-8"))
    champ_model_dir = Path(champ["merged_model_dir"])
    champ_gates_path = Path(champ["gates_path"])

    # ---------- 4.1 Static Merge ----------
    merge_info = export_static_merged_v16(ckpt_best, v16_merged_dir)

    # ---------- 4.2 P1aGatesV2 Retrain + Val-Only Calibration ----------
    gates_info = train_and_calibrate_v16_p1a_gates(
        v16_merged_dir, champ_gates_path, v16_gates_path, device=args.device
    )

    # ---------- 4.3a Native Rust/Metal Locked E01-E10 (3 Paired Seeds: Champion vs V16) ----------
    print("\n==================== STEP 4.3a: NATIVE RUST/METAL LOCKED E01-E10 (3 SEEDS) ====================", flush=True)
    e01_champ = evaluate_locked_e01_e10_rust(
        champ_model_dir,
        champ_gates_path,
        root / "rust_eval_e01_e10_champion",
        arm_name="Champ_R11_V14c",
        eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
    )
    e01_v16 = evaluate_locked_e01_e10_rust(
        v16_merged_dir,
        v16_gates_path,
        root / "rust_eval_e01_e10_v16",
        arm_name="V16_ArmA2_Scaled",
        eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
    )

    # Build comparable `aux` dicts for `compute_blind_composite`
    s1b_rep = json.loads((root / "stage1b_eval_report.json").read_text(encoding="utf-8"))
    v16_s1b = s1b_rep["v16_arma2_scaled"]
    v16_sm = v16_s1b["summary"]
    v16_ood_rule = sum(
        1 for sid, seeds_d in v16_s1b["voice_qa"].items()
        if sid.startswith("test_E") and sum(1 for r in seeds_d.values() if r.get("on_topic_direct_zh")) >= 2
    )
    v16_hum_rule = sum(
        1 for sid, seeds_d in v16_s1b["voice_qa"].items()
        if sid.startswith("H0") and sum(1 for r in seeds_d.values() if r.get("on_topic_direct_zh")) >= 2
    )
    v16_aux = {
        "text_qa_passed": int(v16_sm["text_qa_pass_of_7"]),
        "text_qa_total": 7,
        "e09_asr_cer": float(v16_sm["e09_stream_asr_cer"]),
        "human3_asr_cer_mean": float(v16_sm["human_stream_asr_cer_mean"]),
        "all10_align_cer": float(v16_sm["voice_qa_all10_3seed_med_mean"]),
        "ood7_align_cer": float(v16_sm["voice_qa_ood7_3seed_med_mean"]),
        "human3_align_cer": float(v16_sm["voice_qa_human3_3seed_med_mean"]),
        "tts5_align_cer": float(v16_sm["interleaved_tts5_3seed_med_mean"]),
        "gibberish_count": int(v16_sm["gibberish_of_15_3seed_majority"]),
        "auto_mixed_start_hits": int(round(10 * float(v16_sm["voice_qa_auto_mixed_rate"]))),
        "ood7_rule_on_topic": v16_ood_rule,
        "human3_rule_on_topic": v16_hum_rule,
    }
    champ_aux = dict(champ["locked_blind_metrics"]["aux"])
    champ_blind_comp = compute_blind_composite(e01_champ["metrics"], champ_aux)
    v16_blind_comp = compute_blind_composite(e01_v16["metrics"], v16_aux)
    print(
        f"[Step 4.3a DONE] E01-E10 Champion blind_composite={champ_blind_comp} (e01_cer={e01_champ['metrics']['align_cer_mean']}, "
        f"sil_f1={e01_champ['metrics']['silence_f1']}) vs V16 blind_composite={v16_blind_comp} "
        f"(e01_cer={e01_v16['metrics']['align_cer_mean']}, sil_f1={e01_v16['metrics']['silence_f1']})",
        flush=True,
    )

    # ---------- 4.3b Native Rust/Metal 30-Episode Balanced Canary (3 Paired Seeds: Champion vs V16) ----------
    print("\n==================== STEP 4.3b: NATIVE RUST/METAL 30-EP BALANCED CANARY (3 SEEDS) ====================", flush=True)
    canary_meta = json.loads(args.canary_meta.read_text(encoding="utf-8"))
    canary_seeds = derive_canary_eval_seeds(20272324, 3)
    chat_client = MagpieChatClient()
    probe_info = chat_client.probe()
    print(f"[Step 4.3b] Semantic judge probe (chat only, 0 TTS calls): {json.dumps(probe_info, ensure_ascii=False)}", flush=True)

    canary_champ = evaluate_rotating_canary_rust(
        champ_model_dir,
        champ_gates_path,
        canary_meta,
        root / "rust_eval_canary_champion",
        chat_client=chat_client,
        arm_name="Champ_R11_Canary",
        eval_seeds=canary_seeds,
    )
    canary_v16 = evaluate_rotating_canary_rust(
        v16_merged_dir,
        v16_gates_path,
        canary_meta,
        root / "rust_eval_canary_v16",
        chat_client=chat_client,
        arm_name="V16_Scaled_Canary",
        eval_seeds=canary_seeds,
    )

    pareto = evaluate_pareto_promotion(
        {"e01_e10": e01_champ["metrics"], "aux": champ_aux},
        {"e01_e10": e01_v16["metrics"], "aux": v16_aux},
        canary_champ["metrics"],
        canary_v16["metrics"],
        mode="full",
    )
    print(f"\n[Step 4.3b Pareto Verdict] {json.dumps(pareto, ensure_ascii=False)}", flush=True)

    # ---------- 4.3c Native Rust/Metal `serve-p1a` WebSocket E2E Smoke ----------
    print("\n==================== STEP 4.3c: NATIVE RUST/METAL serve-p1a WEBSOCKET E2E SMOKE ====================", flush=True)
    ws_out_json = root / "ws_e2e_smoke_report.json"
    ws_cmd = [
        sys.executable,
        str(EXP_DIR / "smoke_p1a_ws_server.py"),
        "--binary", str(RELEASE_BINARY),
        "--model", str(v16_merged_dir),
        "--gates", str(v16_gates_path),
        "--dataset-dir", str(OOD_EVAL_DIR),
        "--out-json", str(ws_out_json),
    ]
    ws_proc = subprocess.run(ws_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if ws_proc.returncode != 0:
        raise RuntimeError(f"serve-p1a WS smoke failed:\nSTDOUT:\n{ws_proc.stdout[-2000:]}\nSTDERR:\n{ws_proc.stderr[-2000:]}")
    ws_report = json.loads(ws_out_json.read_text(encoding="utf-8"))
    print(f"[Step 4.3c DONE] serve-p1a WS E2E smoke passed={ws_report.get('passed')}", flush=True)

    # ---------- Step 5: Render 8 Verified 48 kHz Stereo AAC `.m4a` Previews ----------
    print(f"\n==================== STEP 5: RENDERING 8 VERIFIED 48 kHz M4A PREVIEWS ({args.preview_dir}) ====================", flush=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    pcm_pack = torch.load(root / "v16_scaled_preview_pcms.pt", map_location="cpu", weights_only=True)
    _, human_samples, _ = RD.build_samples()
    h01_wav = next(s["wav_16k"] for s in human_samples if s["sample_id"] == "H01_MH_marriage")

    ood_eps = {e["episode_id"]: e for e in EZ.load_jsonl(OOD_EVAL_DIR / "test.jsonl")}
    champ_preds = {r["episode_id"]: r for r in EZ.load_jsonl(Path(e01_champ["metrics"]["preds_jsonl"]))}
    v16_preds = {r["episode_id"]: r for r in EZ.load_jsonl(Path(e01_v16["metrics"]["preds_jsonl"]))}

    rendered: List[Dict[str, Any]] = []

    # 1. 01_weather_v14c_champ.m4a
    m1 = args.preview_dir / "01_weather_v14c_champ.m4a"
    shutil.copy2(PREV_WEATHER_V14C_M4A, m1)
    p1 = ffprobe_m4a(m1)
    assert p1["ok"]
    p1.update({"file": m1.name, "source": "V14c interleaved weather (seed=42)"})
    rendered.append(p1)

    # 2. 02_weather_v16_scaled.m4a
    m2 = args.preview_dir / "02_weather_v16_scaled.m4a"
    p2 = render_mono_pcm24_to_stereo_m4a_48k(pcm_pack["interleaved_weather"].tolist(), m2)
    assert p2["ok"]
    p2.update({
        "file": m2.name,
        "source": "V16-ArmA2-Scaled interleaved weather (seed=42)",
        "align_cer": v16_s1b["interleaved_tts"]["weather"]["42"]["align_cer"],
        "stock_asr": v16_s1b["interleaved_tts"]["weather"]["42"]["stock_asr"],
    })
    rendered.append(p2)

    # 3. 03_tts01_v16_scaled.m4a
    m3 = args.preview_dir / "03_tts01_v16_scaled.m4a"
    p3 = render_mono_pcm24_to_stereo_m4a_48k(pcm_pack["interleaved_TTS01"].tolist(), m3)
    assert p3["ok"]
    p3.update({
        "file": m3.name,
        "source": "V16-ArmA2-Scaled interleaved TTS01 (seed=42)",
        "align_cer": v16_s1b["interleaved_tts"]["TTS01"]["42"]["align_cer"],
        "stock_asr": v16_s1b["interleaved_tts"]["TTS01"]["42"]["stock_asr"],
    })
    rendered.append(p3)

    # 4-7. Native Rust/Metal dual-track full-duplex previews
    rust_preview_specs = [
        ("04_e01_barge_in_r4a_champ.m4a", "test_E01_barge_in", champ_preds, "Champion (V14c + R11 Gates) Rust/Metal E01"),
        ("05_e01_barge_in_v16_duplex.m4a", "test_E01_barge_in", v16_preds, "V16-ArmA2-Scaled + V16 Gates Rust/Metal E01"),
        ("06_e05_side_talk_v16_duplex.m4a", "test_E05_side_talk", v16_preds, "V16-ArmA2-Scaled + V16 Gates Rust/Metal E05"),
        ("07_e09_open_qa_v16_duplex.m4a", "test_E09_open_qa", v16_preds, "V16-ArmA2-Scaled + V16 Gates Rust/Metal E09"),
    ]
    for fn, eid, pred_map, label in rust_preview_specs:
        user_wav = OOD_EVAL_DIR / ood_eps[eid]["audio_in_wav"]
        asst_wav = Path(pred_map[eid]["decoded_audio_wav"])
        out_m4a = args.preview_dir / fn
        OOD_RUNNER.render_eval_preview_m4a(user_wav, asst_wav, out_m4a)
        pr = ffprobe_m4a(out_m4a)
        assert pr["ok"], f"ffprobe failed on {fn}: {pr}"
        pr.update({
            "file": fn,
            "source": label,
            "episode_id": eid,
            "asr_transcript": pred_map[eid].get("asr_transcript", ""),
        })
        rendered.append(pr)

    # 8. 08_h01_human_qa_v16_scaled.m4a
    m8 = args.preview_dir / "08_h01_human_qa_v16_scaled.m4a"
    render_stereo_m4a_48k(h01_wav, pcm_pack["voice_qa_H01_MH_marriage"].tolist(), m8)
    p8 = ffprobe_m4a(m8)
    assert p8["ok"]
    p8.update({
        "file": m8.name,
        "source": "V16-ArmA2-Scaled H01 real human voice QA (seed=42)",
        "visible_text": v16_s1b["voice_qa"]["H01_MH_marriage"]["42"]["visible_text"],
        "stock_asr": v16_s1b["voice_qa"]["H01_MH_marriage"]["42"]["stock_asr"],
        "align_cer": v16_s1b["voice_qa"]["H01_MH_marriage"]["42"]["align_cer"],
    })
    rendered.append(p8)

    for m in rendered:
        print(
            f"  [M4A] {m['file']} | {m['codec']} {m['sample_rate']}Hz {m['channels']}ch "
            f"{m['duration_s']}s ({m['bit_rate_kbps']}k) ok={m['ok']}",
            flush=True,
        )

    final_report = {
        "meta": {
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "champion_json": str(args.champion_json),
            "champion_label": champ.get("label"),
            "champion_round_id": champ.get("round_id"),
            "v16_merged_dir": str(v16_merged_dir),
            "v16_gates_path": str(v16_gates_path),
            "e01_e10_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
            "canary_seeds": list(canary_seeds),
        },
        "static_merge": merge_info,
        "gates_retrain": gates_info,
        "e01_e10": {
            "champion": e01_champ["metrics"],
            "v16_scaled": e01_v16["metrics"],
            "champion_aux": champ_aux,
            "v16_aux": v16_aux,
            "champion_blind_composite": champ_blind_comp,
            "v16_blind_composite": v16_blind_comp,
            "champion_per_episode": e01_champ.get("per_episode", []),
            "v16_per_episode": e01_v16.get("per_episode", []),
        },
        "canary_30": {
            "champion": canary_champ["metrics"],
            "v16_scaled": canary_v16["metrics"],
        },
        "pareto_verdict": pareto,
        "ws_e2e_smoke": ws_report,
        "rendered_m4as": rendered,
    }
    out_json = root / "rust_duplex_eval_report.json"
    out_json.write_text(json.dumps(final_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Step 4+5 DONE] Wrote {out_json} in {final_report['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
