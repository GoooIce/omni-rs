#!/usr/bin/env python3
"""Stage-3 Native Rust/Metal OOD E01-E10 Scorer & 8-Preview Dual-Track M4A Renderer.

Scores the native Rust/Metal `lfm3-duplex eval-p1a` JSONL predictions through the tracked
`duplex_eval_scoring.evaluate_ood_arm` deep module, renders all 8 `ffprobe`-verified
48 kHz stereo 128 kbps `+faststart` `.m4a` previews, and emits `stage3_rust_report.json`.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
OOD_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
V10_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v10_combo_d2_d1" / "eval_report.json"
STAGE2_V1_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2_p1a_duplex_v14c" / "stage2_p1a_report.json"
STAGE2B_V2_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2b_p1a_gate_polish" / "stage2b_report.json"

for p in (str(EXP_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import duplex_eval_scoring as DES
import eval_zh_duplex as EZ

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


def _mean_or_none(values: Sequence[float], ndigits: int) -> Optional[float]:
    if not values:
        return None
    return round(sum(float(v) for v in values) / float(len(values)), ndigits)


def _p95_or_none(values: Sequence[float], ndigits: int) -> Optional[float]:
    if not values:
        return None
    return round(float(EZ.percentile([float(v) for v in values], 95.0)), ndigits)


def score_stage3_rust_run(
    *,
    ood_eval_dir: Path,
    preds_path: Path,
    latency_path: Path,
    events_path: Path,
    report_out: Path,
    prep_path: Optional[Path] = None,
    preview_dir: Optional[Path] = None,
    skip_m4a: bool = False,
    v10_report_path: Optional[Path] = V10_REPORT_PATH,
    stage2_v1_report_path: Optional[Path] = STAGE2_V1_REPORT_PATH,
    stage2b_v2_report_path: Optional[Path] = STAGE2B_V2_REPORT_PATH,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Score native Rust/Metal Stage-3 OOD predictions via `duplex_eval_scoring.evaluate_ood_arm`."""
    ood_episodes = EZ.load_jsonl(ood_eval_dir / "test.jsonl")
    preds_rows = EZ.load_jsonl(preds_path)
    preds: Dict[str, Dict[str, Any]] = {r["episode_id"]: r for r in preds_rows}

    rust_latency = json.loads(latency_path.read_text(encoding="utf-8"))
    rust_tel = json.loads(events_path.read_text(encoding="utf-8"))
    prep_rep = json.loads(prep_path.read_text(encoding="utf-8")) if (prep_path and prep_path.is_file()) else {}

    # Load optional read-only comparison baselines (pure data JSON files only)
    v10_report = (
        json.loads(v10_report_path.read_text(encoding="utf-8"))
        if (v10_report_path is not None and v10_report_path.is_file())
        else None
    )
    v10_base_arm = v10_report.get("all_arms", {}).get("V10_base") if isinstance(v10_report, dict) else None
    stage2_v1_report = (
        json.loads(stage2_v1_report_path.read_text(encoding="utf-8"))
        if (stage2_v1_report_path is not None and stage2_v1_report_path.is_file())
        else None
    )
    stage2b_v2_report = (
        json.loads(stage2b_v2_report_path.read_text(encoding="utf-8"))
        if (stage2b_v2_report_path is not None and stage2b_v2_report_path.is_file())
        else None
    )

    eval_res = DES.evaluate_ood_arm(
        ood_episodes,
        preds,
        arm_name="Stage3_Rust_Metal_V14c_P1aV2",
        wall_seconds=rust_tel.get("wall_seconds"),
        base_res=v10_base_arm,
    )
    detailed = eval_res["detailed"]
    rust_score = eval_res["score"]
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
        "ttfa_mixed_start_ms_mean": _mean_or_none(all_ttfa_mixed, 2),
        "ttfa_first_audio_ms_mean": _mean_or_none(all_ttfa_audio, 2),
        "ttfa_first_audio_ms_p95": _p95_or_none(all_ttfa_audio, 2),
        "auto_mixed_start_hits": sum(1 for x in all_auto_mixed if x),
        "auto_mixed_start_total": len(all_auto_mixed),
        "gate_step_ms_mean": _mean_or_none(gate_lats, 4),
        "gate_step_ms_p95": _p95_or_none(gate_lats, 4),
        "rust_latency_summary": rust_latency,
    }

    if not quiet:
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
    if not skip_m4a and preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        if not quiet:
            print("\n==================== RENDERING 8 NATIVE RUST/METAL M4A PREVIEWS ====================", flush=True)
        ep_by_id = {e["episode_id"]: e for e in ood_episodes}
        row_by_id = {r["episode_id"]: r for r in detailed["per_episode_full"]}
        for eid, fname in PREVIEW_SPECS_RUST:
            if eid not in ep_by_id or eid not in preds:
                continue
            user_wav = ood_eval_dir / ep_by_id[eid]["audio_in_wav"]
            asst_wav = Path(preds[eid]["decoded_audio_wav"])
            out_m4a = preview_dir / fname
            meta = DES.render_eval_preview_m4a(user_wav, asst_wav, out_m4a)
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
            if not quiet:
                print(
                    f"  [M4A] {fname} | codec={meta['codec']} sr={meta['sample_rate']}Hz "
                    f"ch={meta['channels']} dur={meta['duration_s']}s br={meta['bit_rate_kbps']}kbps "
                    f"size={meta['size_bytes']/1024:.1f}KB",
                    flush=True,
                )

    ru_off = detailed["official"]
    ru_gr = detailed["granular"]

    def voiced_str(det: Dict[str, Any]) -> str:
        rows = det["per_episode"]
        act = sum(1 for r in rows if r["gt_spk"] > 0 and r["pred_spk"] > 0)
        tot = sum(1 for r in rows if r["gt_spk"] > 0)
        return f"{act}/{tot}"

    summary_cmp: Dict[str, Any] = {
        "rust_metal": {
            "precision": rust_latency["precision"],
            "guardrail_pass": rust_score["guardrail_pass"],
            "composite_ood": rust_score["composite"],
            "ood_score": rust_score["ood_score"],
            "val_sil_f1": rust_score["val_sil_f1"],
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
    }

    baselines_readonly: Dict[str, Any] = {}
    if isinstance(v10_report, dict) and "V10_D2" in v10_report.get("all_arms", {}):
        baselines_readonly["V10_D2_ood"] = v10_report["all_arms"]["V10_D2"]["ood_e01_e10"]["official"]
    if isinstance(stage2_v1_report, dict) and "p1a_v14c" in stage2_v1_report:
        baselines_readonly["Stage2_v1_ood"] = stage2_v1_report["p1a_v14c"]["ood_e01_e10"]["official"]
    if isinstance(stage2b_v2_report, dict) and "p1a_v14c_v2" in stage2b_v2_report:
        py_ood = stage2b_v2_report["p1a_v14c_v2"]["ood_e01_e10"]
        py_off = py_ood["official"]
        py_gr = py_ood["granular"]
        py_tel = py_ood["p1a_latency_and_ttfa"]
        baselines_readonly["Stage2b_v2_ood"] = py_off
        summary_cmp["python_mps_stage2b_v2"] = {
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
        }

    report = {
        "stage3_prep": prep_rep,
        "summary_comparison": summary_cmp,
        "rust_metal_ood_e01_e10": detailed,
        "rust_metal_score": rust_score,
        "baselines_readonly": baselines_readonly,
        "rendered_m4as": rendered_m4as,
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not quiet:
        print("\n==================== SUMMARY COMPARISON ====================", flush=True)
        print(json.dumps(summary_cmp, ensure_ascii=False, indent=2), flush=True)
        print(f"\n[Done] Wrote {report_out}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Stage-3 Rust/Metal P1a predictions & render 8 .m4a previews.")
    parser.add_argument("--stage3-dir", type=Path, default=DEFAULT_STAGE3_DIR)
    parser.add_argument("--ood-eval-dir", type=Path, default=OOD_EVAL_DIR)
    parser.add_argument("--preds-jsonl", type=Path, default=None)
    parser.add_argument("--latency-json", type=Path, default=None)
    parser.add_argument("--events-json", type=Path, default=None)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--v10-report", type=Path, default=V10_REPORT_PATH)
    parser.add_argument("--stage2-v1-report", type=Path, default=STAGE2_V1_REPORT_PATH)
    parser.add_argument("--stage2b-v2-report", type=Path, default=STAGE2B_V2_REPORT_PATH)
    parser.add_argument("--skip-m4a", action="store_true")
    args = parser.parse_args()

    score_stage3_rust_run(
        ood_eval_dir=args.ood_eval_dir,
        preds_path=args.preds_jsonl or (args.stage3_dir / "preds_ood_rust_metal.jsonl"),
        latency_path=args.latency_json or (args.stage3_dir / "rust_latency_summary.json"),
        events_path=args.events_json or (args.stage3_dir / "rust_events_telemetry.json"),
        report_out=args.report_out or (args.stage3_dir / "stage3_rust_report.json"),
        prep_path=args.stage3_dir / "stage3_prep_report.json",
        preview_dir=args.preview_dir,
        skip_m4a=args.skip_m4a,
        v10_report_path=args.v10_report,
        stage2_v1_report_path=args.stage2_v1_report,
        stage2b_v2_report_path=args.stage2b_v2_report,
    )


if __name__ == "__main__":
    main()
