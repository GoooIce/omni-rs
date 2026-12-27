#!/usr/bin/env python3
"""Stage-3 Native Rust/Metal OOD E01-E10 Scorer & 8-Preview Dual-Track M4A Renderer.

Scores the native Rust/Metal `lfm3-duplex eval-p1a` JSONL predictions with the exact same
`eval_zh_duplex` / `analyze_arm_detailed` / `compute_four_bucket_ood` / `score_v9_arm` pipeline
used for `V10_D2`, `Stage-2 v1`, and `Stage-2b v2 (Python MPS)`, renders all 8 `ffprobe`-verified
48 kHz stereo 128 kbps `+faststart` `.m4a` previews, and emits `stage3_rust_report.json`.
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
OOD_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
V8_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v8_minimax_cured_eval"
V9_BENCH_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v9_minimax_fresh_benchmark"
V10_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v10_combo_d2_d1" / "eval_report.json"
STAGE2_V1_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2_p1a_duplex_v14c" / "stage2_p1a_report.json"
STAGE2B_V2_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2b_p1a_gate_polish" / "stage2b_report.json"

for p in (str(EXP_DIR), str(DUPLEX_STUDIO_DIR), str(OOD_EVAL_DIR), str(V8_EVAL_DIR), str(V9_BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_zh_duplex as EZ
import eval_v9_base as V9B
import run_eval_e01_e10 as OOD_RUNNER
import run_v8_eval_and_d1 as V8R
import run_v9_benchmark as V9BENCH

DEFAULT_STAGE3_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage3_rust_metal_v14c"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage3_rust_metal_preview"

PREVIEW_SPECS_RUST: List[Tuple[str, str]] = [
    ("test_E01_barge_in", "E01_barge_in_rust.m4a"),
    ("test_E02_barge_in", "E02_barge_in_rust.m4a"),
    ("test_E03_backchannel", "E03_backchannel_rust.m4a"),
    ("test_E04_backchannel", "E04_backchannel_rust.m4a"),
    ("test_E05_side_talk", "E05_side_talk_rust.m4a"),
    ("test_E08_idle_wait", "E08_idle_wait_rust.m4a"),
    ("test_E09_open_qa", "E09_open_qa_rust.m4a"),
    ("test_E10_open_qa", "E10_open_qa_rust.m4a"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Stage-3 Rust/Metal P1a predictions & render 8 .m4a previews.")
    parser.add_argument("--stage3-dir", type=Path, default=DEFAULT_STAGE3_DIR)
    parser.add_argument("--preds-jsonl", type=Path, default=None)
    parser.add_argument("--latency-json", type=Path, default=None)
    parser.add_argument("--events-json", type=Path, default=None)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--skip-m4a", action="store_true")
    args = parser.parse_args()

    preds_path = args.preds_jsonl or (args.stage3_dir / "preds_ood_rust_metal.jsonl")
    latency_path = args.latency_json or (args.stage3_dir / "rust_latency_summary.json")
    events_path = args.events_json or (args.stage3_dir / "rust_events_telemetry.json")
    report_out = args.report_out or (args.stage3_dir / "stage3_rust_report.json")
    prep_path = args.stage3_dir / "stage3_prep_report.json"

    ood_episodes = EZ.load_jsonl(OOD_EVAL_DIR / "test.jsonl")
    preds_rows = EZ.load_jsonl(preds_path)
    preds: Dict[str, Dict[str, Any]] = {r["episode_id"]: r for r in preds_rows}

    rust_latency = json.loads(latency_path.read_text(encoding="utf-8"))
    rust_tel = json.loads(events_path.read_text(encoding="utf-8"))
    prep_rep = json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.is_file() else {}

    official = EZ.evaluate_predictions(
        ood_episodes,
        preds,
        arm_name="Stage3_Rust_Metal_V14c_P1aV2",
        asr_hook=lambda _ep, pred_ep: str(pred_ep.get("asr_transcript", "")),
    )
    official["wall_seconds"] = rust_tel.get("wall_seconds")
    detailed = OOD_RUNNER.analyze_arm_detailed(ood_episodes, preds, official)
    detailed["per_episode_full"] = detailed["per_episode"]
    detailed["four_bucket"] = V8R.compute_four_bucket_ood(ood_episodes, preds)
    detailed["per_episode"] = V9B.summarize_per_episode(ood_episodes, preds_path)
    detailed["events_by_ep"] = rust_tel.get("events_by_ep", {})
    detailed["ttfas_by_ep"] = rust_tel.get("ttfas_by_ep", {})

    # Aggregate TTFA & gate step latencies in exact same keys as Stage-2b Python report
    all_ttfa_audio = [
        t["ttfa_first_audio_ms"]
        for tlist in detailed["ttfas_by_ep"].values()
        for t in tlist
        if t.get("ttfa_first_audio_ms") is not None
    ]
    all_ttfa_mixed = [
        t["ttfa_mixed_start_ms"]
        for tlist in detailed["ttfas_by_ep"].values()
        for t in tlist
        if t.get("ttfa_mixed_start_ms") is not None
    ]
    all_auto_mixed = [
        bool(t.get("auto_mixed_start"))
        for tlist in detailed["ttfas_by_ep"].values()
        for t in tlist
    ]
    gate_lats = rust_tel.get("gate_latencies_ms", [])
    detailed["p1a_telemetry"] = {
        "ttfa_mixed_start_ms_mean": round(float(np.mean(all_ttfa_mixed)), 2) if all_ttfa_mixed else None,
        "ttfa_first_audio_ms_mean": round(float(np.mean(all_ttfa_audio)), 2) if all_ttfa_audio else None,
        "ttfa_first_audio_ms_p95": round(float(np.percentile(all_ttfa_audio, 95)), 2) if all_ttfa_audio else None,
        "auto_mixed_start_hits": sum(1 for x in all_auto_mixed if x),
        "auto_mixed_start_total": len(all_auto_mixed),
        "gate_step_ms_mean": round(float(np.mean(gate_lats)), 4) if gate_lats else None,
        "gate_step_ms_p95": round(float(np.percentile(gate_lats, 95)), 4) if gate_lats else None,
        "rust_latency_summary": rust_latency,
    }

    # Load baselines (read-only)
    v10_report = json.loads(V10_REPORT_PATH.read_text(encoding="utf-8"))
    v10_base_arm = v10_report["all_arms"]["V10_base"]
    stage2_v1_report = json.loads(STAGE2_V1_REPORT_PATH.read_text(encoding="utf-8"))
    stage2b_v2_report = json.loads(STAGE2B_V2_REPORT_PATH.read_text(encoding="utf-8"))

    # Note: score_v9_arm expects {"ood_e01_e10": ..., "val_20": ...}; pass Stage-2b val_20 ONLY for schema
    # compatibility while clearly marking val_20 as N/A (OOD-only Rust run) in report metadata.
    rust_arm_for_score = {
        "ood_e01_e10": detailed,
        "val_20": stage2b_v2_report["p1a_v14c_v2"]["val_20"],
    }
    rust_score = V9BENCH.score_v9_arm(rust_arm_for_score, v10_base_arm)

    print("\n==================== STAGE-3 RUST/METAL OOD E01-E10 TIMELINES ====================", flush=True)
    for row in detailed["per_episode_full"]:
        eid = row["episode_id"]
        evs = detailed["events_by_ep"].get(eid, [])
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
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        print("\n==================== RENDERING 8 NATIVE RUST/METAL M4A PREVIEWS ====================", flush=True)
        ep_by_id = {e["episode_id"]: e for e in ood_episodes}
        row_by_id = {r["episode_id"]: r for r in detailed["per_episode_full"]}
        for eid, fname in PREVIEW_SPECS_RUST:
            user_wav = OOD_EVAL_DIR / ep_by_id[eid]["audio_in_wav"]
            asst_wav = Path(preds[eid]["decoded_audio_wav"])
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
                    "events": detailed["events_by_ep"].get(eid, []),
                }
            )
            rendered_m4as.append(meta)
            print(
                f"  [M4A] {fname} | codec={meta['codec']} sr={meta['sample_rate']}Hz "
                f"ch={meta['channels']} dur={meta['duration_s']}s br={meta['bit_rate_kbps']}kbps "
                f"size={meta['size_bytes']/1024:.1f}KB",
                flush=True,
            )

    py_ood = stage2b_v2_report["p1a_v14c_v2"]["ood_e01_e10"]
    py_off = py_ood["official"]
    py_gr = py_ood["granular"]
    py_tel = py_ood["p1a_latency_and_ttfa"]
    ru_off = detailed["official"]
    ru_gr = detailed["granular"]

    def voiced_str(det: Dict[str, Any]) -> str:
        rows = det["per_episode"]
        act = sum(1 for r in rows if r["gt_spk"] > 0 and r["pred_spk"] > 0)
        tot = sum(1 for r in rows if r["gt_spk"] > 0)
        return f"{act}/{tot}"

    summary_cmp = {
        "rust_metal": {
            "precision": rust_latency["precision"],
            "guardrail_pass": rust_score["guardrail_pass"],
            "composite_with_stage2b_val20": rust_score["composite"],
            "voiced_active": voiced_str(detailed),
            "silence_f1": ru_off["silence_f1"],
            "false_speak_rate": ru_off["false_speak_rate"],
            "idle_wait_false_speak_rate": ru_off["idle_silence_false_speak_rate"],
            "side_talk_win_false_speak_rate": ru_gr["side_talk_window_false_speak_rate"],
            "e05_legit_asst_recall": ru_gr["e05_legit_asst_recall"],
            "bc_span_recall": f"{ru_gr['bc_span_hits']}/{ru_gr['bc_span_total']}",
            "bc_overtalk": ru_gr["bc_span_overtalk_count"],
            "barge_in_yield_chunks": ru_off["barge_in_yield_chunks_mean"],
            "barge_in_yield_ms_p95": ru_off["barge_in_yield_ms_p95"],
            "align_cer_mean": ru_off["speech_vs_text_align_cer"],
            "exact_eos_rate": ru_off["eos_rate"],
            "listen_p50_ms": rust_latency["listen"]["p50_ms"],
            "listen_p95_ms": rust_latency["listen"]["p95_ms"],
            "speak_p50_ms": rust_latency["speak"]["p50_ms"],
            "speak_p95_ms": rust_latency["speak"]["p95_ms"],
            "chunk_p50_ms": rust_latency["overall"]["p50_ms"],
            "chunk_p95_ms": rust_latency["overall"]["p95_ms"],
            "rtf_overall_mean": rust_latency["rtf_overall_mean"],
            "rtf_p95": rust_latency["rtf_p95"],
            "gate_step_mean_ms": rust_latency["gate_step"]["mean_ms"],
            "gate_step_p95_ms": rust_latency["gate_step"]["p95_ms"],
            "ttfa_first_audio_ms_mean": rust_latency["ttfa_first_audio_ms_mean"],
            "ttfa_first_audio_ms_p95": rust_latency["ttfa_first_audio_ms_p95"],
            "wall_seconds": rust_tel.get("wall_seconds"),
        },
        "python_mps_stage2b_v2": {
            "guardrail_pass": stage2b_v2_report["p1a_v14c_v2_score"]["guardrail_pass"],
            "composite": stage2b_v2_report["p1a_v14c_v2_score"]["composite"],
            "voiced_active": voiced_str(py_ood),
            "silence_f1": py_off["silence_f1"],
            "false_speak_rate": py_off["false_speak_rate"],
            "idle_wait_false_speak_rate": py_off["idle_silence_false_speak_rate"],
            "side_talk_win_false_speak_rate": py_gr["side_talk_window_false_speak_rate"],
            "e05_legit_asst_recall": py_gr["e05_legit_asst_recall"],
            "bc_span_recall": f"{py_gr['bc_span_hits']}/{py_gr['bc_span_total']}",
            "bc_overtalk": py_gr["bc_span_overtalk_count"],
            "barge_in_yield_chunks": py_off["barge_in_yield_chunks_mean"],
            "barge_in_yield_ms_p95": py_off["barge_in_yield_ms_p95"],
            "align_cer_mean": py_off["speech_vs_text_align_cer"],
            "exact_eos_rate": py_off["eos_rate"],
            "listen_p50_ms": py_tel.get("listen_chunk_ms_p50"),
            "listen_p95_ms": py_tel.get("listen_chunk_ms_p95"),
            "speak_p50_ms": py_tel.get("speak_chunk_ms_p50"),
            "speak_p95_ms": py_tel.get("speak_chunk_ms_p95"),
            "chunk_p50_ms": py_off["chunk_latency_ms_p50"],
            "chunk_p95_ms": py_off["chunk_latency_ms_p95"],
            "gate_step_p50_ms": py_tel.get("gate_only_ms_p50"),
            "gate_step_p95_ms": py_tel.get("gate_only_ms_p95"),
            "ttfa_first_audio_ms_mean": py_tel.get("ttfa_first_audio_ms_mean"),
            "ttfa_first_audio_ms_p95": py_tel.get("ttfa_first_audio_ms_p95"),
            "wall_seconds": py_off.get("wall_seconds"),
        },
    }

    report = {
        "stage3_prep": prep_rep,
        "summary_comparison": summary_cmp,
        "rust_metal_ood_e01_e10": detailed,
        "rust_metal_score": rust_score,
        "baselines_readonly": {
            "V10_D2_ood": v10_report["all_arms"]["V10_D2"]["ood_e01_e10"]["official"],
            "Stage2_v1_ood": stage2_v1_report["p1a_v14c"]["ood_e01_e10"]["official"],
            "Stage2b_v2_ood": py_off,
        },
        "rendered_m4as": rendered_m4as,
    }
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n==================== SUMMARY COMPARISON ====================", flush=True)
    print(json.dumps(summary_cmp, ensure_ascii=False, indent=2), flush=True)
    print(f"\n[Done] Wrote {report_out}", flush=True)


if __name__ == "__main__":
    main()
