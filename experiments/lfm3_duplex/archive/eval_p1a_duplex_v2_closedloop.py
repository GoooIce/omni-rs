#!/usr/bin/env python3
"""Stage-2b Real 160 ms Python Full-Duplex Closed-Loop Evaluator (`V14c` Frozen + `P1a` Gates v2).

Evaluates frozen `V14c` (`ckpt_v14c/best`, static in-memory merge, zero 6.93 GB copy) +
lightweight `p1a_gates_v2.safetensors` (`DuplexListenGateV2` + `BargeInGateV2`) on all 30 episodes:
  - Locked blind OOD `E01-E10` (10 eps, unseen `Wise_Woman` / `Friendly_Person`)
  - Validation `val.jsonl` (20 eps, 4 unseen user voices)

Strictly apples-to-apples metric parity with historical `V10_D2` and `Stage-2 v1`
(`stage2_p1a_duplex_v14c/stage2_p1a_report.json`), plus 8 `ffprobe`-verified dual-track `.m4a`
mobile previews in:
  `~/Library/Application Support/orca/chat-scratch/eb3163b78e2daf94b3dfcf4579e7a423/stage2b_p1a_v2_preview/`.
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
OOD_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
V8_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v8_minimax_cured_eval"
V9_BENCH_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v9_minimax_fresh_benchmark"
V10_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v10_scale"
V10_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v10_combo_d2_d1" / "eval_report.json"
STAGE2_V1_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2_p1a_duplex_v14c" / "stage2_p1a_report.json"

for p in (str(EXP_DIR), str(DUPLEX_STUDIO_DIR), str(OOD_EVAL_DIR), str(V8_EVAL_DIR), str(V9_BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_zh_duplex as EZ
from eval_p1a_duplex_closedloop import run_p1a_split, score_split_with_stock_asr
from eval_v13 import verify_v13_static_merge_rust_compat
from eval_v13a_midpoint import apply_v13_checkpoint
import run_eval_e01_e10 as OOD_RUNNER
import run_v9_benchmark as V9BENCH
from p1a_duplex_gates import MODEL_DIR, V14C_CKPT_DIR
from p1a_duplex_gates_v2 import P1aDuplexEngineV2, load_p1a_gates_v2_safetensors
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2b_p1a_gate_polish"
DEFAULT_GATES_PATH = DEFAULT_OUT_DIR / "p1a_gates_v2.safetensors"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage2b_p1a_v2_preview"

PREVIEW_SPECS_V2: List[Tuple[str, str]] = [
    ("test_E01_barge_in", "E01_barge_in_v2.m4a"),
    ("test_E02_barge_in", "E02_barge_in_v2.m4a"),
    ("test_E03_backchannel", "E03_backchannel_v2.m4a"),
    ("test_E04_backchannel", "E04_backchannel_v2.m4a"),
    ("test_E05_side_talk", "E05_side_talk_v2.m4a"),
    ("test_E08_idle_wait", "E08_idle_wait_v2.m4a"),
    ("test_E09_open_qa", "E09_open_qa_v2.m4a"),
    ("test_E10_open_qa", "E10_open_qa_v2.m4a"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2b P1a v2 Full-Duplex Closed-Loop Evaluator on Frozen V14c.")
    parser.add_argument("--ckpt-v14c", type=Path, default=V14C_CKPT_DIR)
    parser.add_argument("--gates", type=Path, default=DEFAULT_GATES_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--skip-m4a", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    ood_episodes = EZ.load_jsonl(OOD_EVAL_DIR / "test.jsonl")
    val_episodes = EZ.load_jsonl(V10_DATASET_DIR / "val.jsonl")

    listen_gate, barge_gate, gate_cfg = load_p1a_gates_v2_safetensors(args.gates, device=dev, dtype=torch.float32)
    print(
        f"[Init] Loaded P1a v2 gates from {args.gates} | cfg={json.dumps(gate_cfg.to_dict(), ensure_ascii=False)}",
        flush=True,
    )

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    with apply_v13_checkpoint(full_omni, args.ckpt_v14c, dev, dtype):
        engine = P1aDuplexEngineV2(
            full_omni,
            processor,
            listen_gate,
            barge_gate,
            gate_cfg,
            device=dev,
            dtype=dtype,
        )
        print("[Warmup] Running MPS warmup...", flush=True)
        _ = engine._step_lm(engine.prefill_emb, DynamicCache(config=full_omni.language_model.config))

        print("\n==================== OOD E01-E10 CLOSED-LOOP V2 (10 eps) ====================", flush=True)
        ood_preds, ood_asr_wavs, ood_saved_wavs, ood_tel = run_p1a_split(
            engine, ood_episodes, OOD_EVAL_DIR, split_tag="ood_v2", out_dir=args.out_dir, save_wavs=True
        )

        if not args.skip_val:
            print("\n==================== VAL-20 CLOSED-LOOP V2 (20 eps) ====================", flush=True)
            val_preds, val_asr_wavs, val_saved_wavs, val_tel = run_p1a_split(
                engine, val_episodes, V10_DATASET_DIR, split_tag="val_v2", out_dir=args.out_dir, save_wavs=False
            )
        else:
            val_preds, val_asr_wavs, val_saved_wavs, val_tel = {}, {}, {}, {}

        del engine

    print("\n==================== RUST COMPAT & STATIC MERGE CHECK ====================", flush=True)
    merge_check = verify_v13_static_merge_rust_compat(full_omni, args.ckpt_v14c, dev, dtype)
    print(f"  [MergeCheck V14c] {json.dumps(merge_check, ensure_ascii=False)}", flush=True)

    print("\n==================== STOCK LFM3-OMNI ASR SCORING ====================", flush=True)
    ood_detailed = score_split_with_stock_asr(
        "ood_v2",
        ood_episodes,
        ood_preds,
        ood_asr_wavs,
        ood_saved_wavs,
        ood_tel,
        full_omni,
        processor,
        out_dir=args.out_dir,
        device=dev,
    )
    val_detailed = None
    if not args.skip_val:
        val_detailed = score_split_with_stock_asr(
            "val_v2",
            val_episodes,
            val_preds,
            val_asr_wavs,
            val_saved_wavs,
            val_tel,
            full_omni,
            processor,
            out_dir=args.out_dir,
            device=dev,
        )

    v10_report = json.loads(V10_REPORT_PATH.read_text(encoding="utf-8"))
    v10_base_arm = v10_report["all_arms"]["V10_base"]
    v10_d2_arm = v10_report["all_arms"]["V10_D2"]
    v10_d2_score = v10_report["all_scores"]["V10_D2"]

    stage2_v1_report = json.loads(STAGE2_V1_REPORT_PATH.read_text(encoding="utf-8"))

    p1a_v2_arm = {"ood_e01_e10": ood_detailed, "val_20": val_detailed}
    p1a_v2_score = V9BENCH.score_v9_arm(p1a_v2_arm, v10_base_arm)

    print("\n==================== OOD E01-E10 V2 VERBATIM TIMELINES ====================", flush=True)
    for row in ood_detailed["per_episode_full"]:
        eid = row["episode_id"]
        evs = ood_detailed["events_by_ep"].get(eid, [])
        ev_str = " | ".join(f"{e['event']}@{e['chunk']}({e['ms']}ms)" for e in evs)
        print(
            f"\n[{eid}] fam={row['family']} gt_spk={row['gt_spoken']} pred_spk={row['pred_spoken']} "
            f"fs={row['false_speak_chunks']}/{row['gt_silent']} exact_eos={row['exact_eos_ok']} "
            f"utt_eos={row['utt_end_eos_ok']} align_cer={row['speech_vs_text_align_cer']}\n"
            f"  EVENTS: {ev_str or '(none - pure silent listen)'}\n"
            f"  TXT   : {row['pred_text']}\n"
            f"  ASR   : {row['asr_transcript']}",
            flush=True,
        )

    rendered_m4as: List[Dict[str, Any]] = []
    if not args.skip_m4a:
        print("\n==================== RENDERING 8 MOBILE M4A PREVIEWS (V2) ====================", flush=True)
        ep_by_id = {e["episode_id"]: e for e in ood_episodes}
        row_by_id = {r["episode_id"]: r for r in ood_detailed["per_episode_full"]}
        for eid, fname in PREVIEW_SPECS_V2:
            user_wav = OOD_EVAL_DIR / ep_by_id[eid]["audio_in_wav"]
            asst_wav = Path(ood_saved_wavs[eid])
            out_m4a = args.preview_dir / fname
            meta = OOD_RUNNER.render_eval_preview_m4a(user_wav, asst_wav, out_m4a)
            r = row_by_id[eid]
            meta.update(
                {
                    "episode_id": eid,
                    "family": r["family"],
                    "pred_text": r["pred_text"],
                    "asr_transcript": r["asr_transcript"],
                    "speech_vs_text_align_cer": r["speech_vs_text_align_cer"],
                    "events": ood_detailed["events_by_ep"].get(eid, []),
                }
            )
            rendered_m4as.append(meta)
            print(
                f"  [M4A] {fname} | codec={meta['codec']} sr={meta['sample_rate']}Hz "
                f"ch={meta['channels']} dur={meta['duration_s']}s br={meta['bit_rate_kbps']}kbps "
                f"size={meta['size_bytes']/1024:.1f}KB",
                flush=True,
            )

    train_rep_path = args.out_dir / "p1a_gates_v2_train_report.json"
    gate_train_info = json.loads(train_rep_path.read_text(encoding="utf-8")) if train_rep_path.is_file() else {}

    report = {
        "meta": {
            "ckpt_v14c": str(args.ckpt_v14c),
            "gates_path": str(args.gates),
            "device": dev,
            "dtype": str(dtype),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
        "gate_config": gate_cfg.to_dict(),
        "gate_export_and_latency": {
            "export": gate_train_info.get("export"),
            "micro_latency_ms": gate_train_info.get("micro_latency_ms"),
            "val_offline_calibration": gate_train_info.get("val_calibration"),
        },
        "rust_compat_v14c_static_merge": merge_check,
        "p1a_v14c_v2": p1a_v2_arm,
        "p1a_v14c_v2_score": p1a_v2_score,
        "baselines_readonly": {
            "V10_base": v10_base_arm,
            "V10_D2": v10_d2_arm,
            "V10_D2_score": v10_d2_score,
            "Stage2_v1": stage2_v1_report["p1a_v14c"],
            "Stage2_v1_score": stage2_v1_report["p1a_v14c_score"],
        },
        "rendered_m4as": rendered_m4as,
    }
    rep_json = args.out_dir / "stage2b_report.json"
    rep_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[Done] Wrote {rep_json} | composite={p1a_v2_score} | elapsed={report['meta']['elapsed_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
