#!/usr/bin/env python3
"""Native Rust/Metal Blind Promotion Gate (Zero-Regression Pareto Promotion / Rollback).

Evaluates Champion vs Candidate on TWO strictly isolated benchmarks:
  1. Immutable Locked Blind Benchmark:
     - Native Rust/Metal `./target/release/lfm3-duplex eval-p1a` on `E01-E10` (with stock ASR),
       scored with the exact `eval_zh_duplex` / `analyze_arm_detailed` / `score_v9_arm` pipeline.
     - Locked auxiliary suite (`H01-H03` real humans + `TTS01-05` fixed OOD TTS + Pure-Text `7/7`
       + `E09` streaming ASR CER + `0/15` gibberish).
  2. Per-Round Rotating Unseen Canary Benchmark:
     - Native Rust/Metal `./target/release/lfm3-duplex eval-p1a` on freshly generated unseen
       canary episodes + 4-axis semantic LLM Judge + timing audit.

Enforces strict Zero-Regression Pareto promotion rules:
  - ALL hard guardrails pass (`guardrail_pass`, `idle_wait <= 1%`, `side_talk_win <= 2%`,
    `barge_in <= 320 ms`, `RTF p95 <= 0.50`, `text_qa == 7/7`, `gibberish == 0/15`).
  - ZERO core regression beyond tolerance (`align_cer <= champ + 0.02`, `sil_f1 >= champ - 0.01`,
    `e09_asr <= 0.20`, `voiced_active >= champ`, `bc_overtalk <= champ`).
  - STRICT improvement on target unseen canary / multi-axis composite.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
OOD_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
V8_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v8_minimax_cured_eval"
V9_BENCH_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v9_minimax_fresh_benchmark"
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
STAGE2B_V2_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2b_p1a_gate_polish" / "stage2b_report.json"
V10_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v10_combo_d2_d1" / "eval_report.json"
RSI_DIR = Path(__file__).resolve().parent

for _p in (
    str(EXP_DUPLEX_DIR),
    str(DUPLEX_STUDIO_DIR),
    str(OOD_EVAL_DIR),
    str(V8_EVAL_DIR),
    str(V9_BENCH_DIR),
    str(DIAG_DIR),
    str(RSI_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from magpie_client import MagpieChatClient
from multi_axis_judge import (
    detect_early_truncation,
    detect_gibberish_or_drift,
    detect_repetition_loop,
    judge_semantic_axis2,
    transcribe_wavs_with_stock_asr,
)
from rsi_ledger import MODEL_DIR, RELEASE_BINARY

PAIRED_LOCKED_EVAL_SEEDS: Tuple[int, ...] = (20261225, 20271232, 20281239)


def run_rust_eval_p1a(
    model_dir: Path,
    gates_path: Path,
    test_jsonl: Path,
    out_dir: Path,
    *,
    dataset_dir: Optional[Path] = None,
    precision: str = "f16",
    audio_temperature: float = 0.4,
    seed: int = 20261225,
    run_asr: bool = True,
    asr_mode: str = "rust_with_fallback",
    sample_prefix: str = "p1a_rsi",
) -> Dict[str, Any]:
    """Invoke compiled Release+Metal `./target/release/lfm3-duplex eval-p1a` and return artifact paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_jsonl = out_dir / "preds.jsonl"
    summary_json = out_dir / "latency_summary.json"
    events_json = out_dir / "events_telemetry.json"
    samples_dir = out_dir / "pred_wavs"
    samples_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(RELEASE_BINARY),
        "eval-p1a",
        "--model", str(model_dir),
        "--gates", str(gates_path),
        "--test-jsonl", str(test_jsonl),
        "--dataset-dir", str(dataset_dir or test_jsonl.parent),
        "--output-preds", str(preds_jsonl),
        "--samples-dir", str(samples_dir),
        "--sample-prefix", sample_prefix,
        "--summary-json", str(summary_json),
        "--events-json", str(events_json),
        "--backend", "metal",
        "--precision", precision,
        "--audio-temperature", str(audio_temperature),
        "--seed", str(seed),
    ]
    use_rust_asr = bool(run_asr and asr_mode != "stock_py")
    if use_rust_asr:
        cmd.extend(["--asr-model", str(MODEL_DIR)])

    t0 = time.perf_counter()
    print(f"[Gate] Running native Rust/Metal eval-p1a on {test_jsonl.name} (asr_mode={asr_mode})...", flush=True)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    used_py_asr_fallback = bool(run_asr and asr_mode == "stock_py")
    if proc.returncode != 0 and use_rust_asr and "Too much shared memory requested" in (proc.stderr or ""):
        print(
            "[Gate] Native Rust --asr-model hit Apple Metal 32KB shared-mem limit on long WAV; "
            "re-running native Rust/Metal eval-p1a without --asr-model and scoring spoken WAVs with Frozen-Stock LFM3 ASR...",
            flush=True,
        )
        cmd_no_asr = [c for i, c in enumerate(cmd) if c != "--asr-model" and (i == 0 or cmd[i - 1] != "--asr-model")]
        proc = subprocess.run(cmd_no_asr, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        used_py_asr_fallback = True
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(
            f"lfm3-duplex eval-p1a failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    if used_py_asr_fallback and preds_jsonl.is_file():
        rows = [json.loads(l) for l in preds_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        wav_items: List[Tuple[str, Path]] = []
        for r in rows:
            has_spoken = any(not c.get("is_silent", True) for c in r.get("chunks", []))
            dw = r.get("decoded_audio_wav")
            if has_spoken and dw and Path(dw).is_file():
                wav_items.append((r["episode_id"], Path(dw)))
        asr_map = transcribe_wavs_with_stock_asr(wav_items, device="mps", model_dir=MODEL_DIR)
        for r in rows:
            if r["episode_id"] in asr_map:
                r["asr_transcript"] = asr_map[r["episode_id"]]
        preds_jsonl.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    return {
        "preds_jsonl": str(preds_jsonl),
        "summary_json": str(summary_json),
        "events_json": str(events_json),
        "samples_dir": str(samples_dir),
        "elapsed_seconds": elapsed,
        "py_asr_fallback": used_py_asr_fallback,
    }


def evaluate_locked_e01_e10_rust(
    model_dir: Path,
    gates_path: Path,
    out_dir: Path,
    *,
    arm_name: str = "RSI_Candidate",
    precision: str = "f16",
    audio_temperature: float = 0.4,
    seed: int = 20261225,
    eval_seeds: Optional[Tuple[int, ...]] = PAIRED_LOCKED_EVAL_SEEDS,
) -> Dict[str, Any]:
    """Run native Rust/Metal `eval-p1a` on locked `E01-E10` with paired multi-seed averaging to damp FP16 T=0.4 jitter."""
    import eval_zh_duplex as EZ
    import eval_v9_base as V9B
    import run_eval_e01_e10 as OOD_RUNNER
    import run_v8_eval_and_d1 as V8R
    import run_v9_benchmark as V9BENCH

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds_tuple = tuple(int(s) for s in (eval_seeds if eval_seeds else (seed,)))
    ood_episodes = EZ.load_jsonl(OOD_EVAL_DIR / "test.jsonl")
    v10_report = json.loads(V10_REPORT_PATH.read_text(encoding="utf-8"))
    stage2b_v2_report = json.loads(STAGE2B_V2_REPORT_PATH.read_text(encoding="utf-8"))

    seed_runs: List[Dict[str, Any]] = []
    primary_detailed: Optional[Dict[str, Any]] = None
    primary_latency: Optional[Dict[str, Any]] = None
    primary_preds_path: Optional[Path] = None
    primary_samples_dir: Optional[str] = None

    for s_idx, cur_seed in enumerate(seeds_tuple):
        run_out = out_dir if s_idx == 0 else (out_dir / f"seed_{cur_seed}")
        run_info = run_rust_eval_p1a(
            model_dir,
            gates_path,
            OOD_EVAL_DIR / "test.jsonl",
            run_out,
            dataset_dir=OOD_EVAL_DIR,
            precision=precision,
            audio_temperature=audio_temperature,
            seed=cur_seed,
            run_asr=True,
            asr_mode="stock_py",
            sample_prefix=f"{arm_name.lower()}_s{s_idx}" if s_idx > 0 else arm_name.lower(),
        )
        preds_path = Path(run_info["preds_jsonl"])
        rust_latency = json.loads(Path(run_info["summary_json"]).read_text(encoding="utf-8"))
        rust_tel = json.loads(Path(run_info["events_json"]).read_text(encoding="utf-8"))
        preds_rows = EZ.load_jsonl(preds_path)
        preds: Dict[str, Dict[str, Any]] = {r["episode_id"]: r for r in preds_rows}

        official = EZ.evaluate_predictions(
            ood_episodes,
            preds,
            arm_name=f"{arm_name}_s{cur_seed}",
            asr_hook=lambda _ep, pred_ep: str(pred_ep.get("asr_transcript", "")),
        )
        official["wall_seconds"] = rust_tel.get("wall_seconds")
        detailed = OOD_RUNNER.analyze_arm_detailed(ood_episodes, preds, official)
        detailed["per_episode_full"] = detailed["per_episode"]
        detailed["four_bucket"] = V8R.compute_four_bucket_ood(ood_episodes, preds)
        detailed["per_episode"] = V9B.summarize_per_episode(ood_episodes, preds_path)
        detailed["events_by_ep"] = rust_tel.get("events_by_ep", {})
        detailed["ttfas_by_ep"] = rust_tel.get("ttfas_by_ep", {})

        score = V9BENCH.score_v9_arm(
            {"ood_e01_e10": detailed, "val_20": stage2b_v2_report["p1a_v14c_v2"]["val_20"]},
            v10_report["all_arms"]["V10_base"],
        )
        ru_off = detailed["official"]
        ru_gr = detailed["granular"]
        voiced_act = sum(1 for r in detailed["per_episode"] if r["gt_spk"] > 0 and r["pred_spk"] > 0)
        voiced_tot = sum(1 for r in detailed["per_episode"] if r["gt_spk"] > 0)

        seed_runs.append({
            "seed": cur_seed,
            "guardrail_pass": bool(score["guardrail_pass"]),
            "composite_v9": round(float(score["composite"]), 4),
            "voiced_active": voiced_act,
            "voiced_total": voiced_tot,
            "silence_f1": round(float(ru_off["silence_f1"]), 4),
            "false_speak_rate": round(float(ru_off["false_speak_rate"]), 4),
            "idle_wait_false_speak_rate": round(float(ru_off["idle_silence_false_speak_rate"]), 4),
            "side_talk_win_false_speak_rate": round(float(ru_gr["side_talk_window_false_speak_rate"]), 4),
            "e05_legit_asst_recall": round(float(ru_gr["e05_legit_asst_recall"]), 4),
            "bc_span_hits": int(ru_gr["bc_span_hits"]),
            "bc_span_total": int(ru_gr["bc_span_total"]),
            "bc_overtalk": int(ru_gr["bc_span_overtalk_count"]),
            "barge_in_yield_chunks_mean": round(float(ru_off["barge_in_yield_chunks_mean"]), 4),
            "barge_in_yield_ms_p95": round(float(ru_off["barge_in_yield_ms_p95"]), 2),
            "align_cer_mean": round(float(ru_off["speech_vs_text_align_cer"]), 4),
            "exact_eos_rate": round(float(ru_off["eos_rate"]), 4),
            "rtf_overall_mean": round(float(rust_latency["rtf_overall_mean"]), 4),
            "rtf_p95": round(float(rust_latency["rtf_p95"]), 4),
            "ttfa_first_audio_ms_mean": round(float(rust_latency["ttfa_first_audio_ms_mean"]), 2),
            "wall_seconds": rust_tel.get("wall_seconds"),
        })
        if s_idx == 0:
            primary_detailed = detailed
            primary_latency = rust_latency
            primary_preds_path = preds_path
            primary_samples_dir = run_info["samples_dir"]

    assert primary_detailed is not None and primary_latency is not None and primary_preds_path is not None

    def _avg(key: str, ndigits: int = 4) -> float:
        return round(sum(float(r[key]) for r in seed_runs) / float(len(seed_runs)), ndigits)

    def _median(key: str, ndigits: int = 4) -> float:
        vals = sorted(float(r[key]) for r in seed_runs)
        mid = len(vals) // 2
        med = vals[mid] if (len(vals) % 2 == 1) else 0.5 * (vals[mid - 1] + vals[mid])
        return round(med, ndigits)

    metrics = {
        "guardrail_pass": all(r["guardrail_pass"] for r in seed_runs),
        "composite_v9": _avg("composite_v9", 4),
        "voiced_active": min(int(r["voiced_active"]) for r in seed_runs),
        "voiced_total": int(seed_runs[0]["voiced_total"]),
        "silence_f1": _avg("silence_f1", 4),
        "false_speak_rate": _avg("false_speak_rate", 4),
        "idle_wait_false_speak_rate": round(max(float(r["idle_wait_false_speak_rate"]) for r in seed_runs), 4),
        "side_talk_win_false_speak_rate": round(max(float(r["side_talk_win_false_speak_rate"]) for r in seed_runs), 4),
        "e05_legit_asst_recall": _avg("e05_legit_asst_recall", 4),
        "bc_span_hits": int(round(sum(r["bc_span_hits"] for r in seed_runs) / float(len(seed_runs)))),
        "bc_span_total": int(seed_runs[0]["bc_span_total"]),
        "bc_overtalk": max(int(r["bc_overtalk"]) for r in seed_runs),
        "barge_in_yield_chunks_mean": _avg("barge_in_yield_chunks_mean", 4),
        "barge_in_yield_ms_p95": round(max(float(r["barge_in_yield_ms_p95"]) for r in seed_runs), 2),
        # Use 3-seed median for align_cer to prevent single-seed FP16/T=0.4 outliers from skewing the gate
        "align_cer_mean": _median("align_cer_mean", 4),
        "align_cer_arith_mean": _avg("align_cer_mean", 4),
        "align_cer_per_seed": [r["align_cer_mean"] for r in seed_runs],
        "exact_eos_rate": _avg("exact_eos_rate", 4),
        "rtf_overall_mean": _avg("rtf_overall_mean", 4),
        "rtf_p95": round(max(float(r["rtf_p95"]) for r in seed_runs), 4),
        "ttfa_first_audio_ms_mean": _avg("ttfa_first_audio_ms_mean", 2),
        "wall_seconds": round(sum(float(r["wall_seconds"] or 0.0) for r in seed_runs), 2),
        "eval_seed": int(seeds_tuple[0]),
        "eval_seeds": list(seeds_tuple),
        "asr_mode": "stock_py",
        "preds_jsonl": str(primary_preds_path),
        "samples_dir": str(primary_samples_dir),
    }
    report = {
        "arm_name": arm_name,
        "eval_seed": int(seeds_tuple[0]),
        "eval_seeds": list(seeds_tuple),
        "metrics": metrics,
        "per_seed": seed_runs,
        "per_episode_full": primary_detailed["per_episode_full"],
        "events_by_ep": primary_detailed["events_by_ep"],
        "rust_latency": primary_latency,
    }
    (out_dir / "e01_e10_eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def evaluate_locked_aux_blind_suite(
    ckpt_dir: Path,
    out_dir: Path,
    *,
    audio_temperature: float = 0.4,
    seed: int = 20261225,
    device: str = "mps",
) -> Dict[str, Any]:
    """Evaluate locked H01-H03 + TTS01-05 + Pure-Text 7/7 + E09 ASR + 0/15 gibberish (exact V14c protocol)."""
    import torch
    import run_diag as RD
    from eval_v13a_midpoint import apply_v13_checkpoint, extract_pre_projector_stream_768
    from eval_v14c import collect_nothink_at_temp
    from eval_v15 import score_v15_temp_stock_asr
    from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)
    torch.manual_seed(int(seed))
    if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(int(seed))

    ood_samples, human_samples, _ = RD.build_samples()
    all_samples = ood_samples + human_samples
    ood_ids = [s["sample_id"] for s in ood_samples]
    human_ids = [s["sample_id"] for s in human_samples]

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    try:
        enc768_map = {
            s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype)
            for s in all_samples
        }
        with apply_v13_checkpoint(full_omni, ckpt_dir, dev, dtype):
            res = collect_nothink_at_temp(
                f"RSI_Aux({ckpt_dir.parent.name})",
                full_omni,
                processor,
                ood_samples,
                human_samples,
                enc768_map,
                dev,
                dtype,
                audio_temperature=audio_temperature,
                include_text_asr=True,
            )
        # Stock ASR scoring (after exiting checkpoint context -> unmodified stock model!)
        score_v15_temp_stock_asr(
            f"RSI_Aux({ckpt_dir.parent.name})",
            res,
            full_omni,
            processor,
            ood_ids,
            human_ids,
            dev,
            shared_text_qa=res["text_qa"],
            shared_asr=res["asr"],
        )
    finally:
        del full_omni, processor
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    s = res["summary"]
    e09_asr_cer = s.get("e09_stream_asr_cer")
    if e09_asr_cer is None:
        for sid, ar in res["asr"].items():
            if "E09" in str(ar.get("tag", "")) or "E09" in sid:
                e09_asr_cer = float(ar["stream_asr_cer"])
                break

    text_qa_passed = int(s.get("text_qa_gatekeeper_direct_zh", sum(1 for v in res["text_qa"].values() if v.get("on_topic_direct_zh"))))
    text_qa_total = len(res["text_qa"])
    gibb_total = int(s["all10_voice_qa_gibberish_count"]) + int(s["tts_gibberish_count"])

    aux_metrics = {
        "text_qa_passed": text_qa_passed,
        "text_qa_total": text_qa_total,
        "e09_asr_cer": round(float(e09_asr_cer), 4) if e09_asr_cer is not None else 1.0,
        "human3_asr_cer_mean": round(float(s.get("human_stream_asr_cer_mean", 0.0)), 4),
        "all10_align_cer": round(float(s["all10_voice_qa_align_cer_mean"]), 4),
        "ood7_align_cer": round(float(s["ood_voice_qa_align_cer_mean"]), 4),
        "human3_align_cer": round(float(s["human_voice_qa_align_cer_mean"]), 4),
        "tts5_align_cer": round(float(s["tts_guided_align_cer_mean"]), 4),
        "gibberish_count": gibb_total,
        "auto_mixed_start_hits": int(s.get("all10_auto_mixed_start_count", 0)),
        "ood7_rule_on_topic": int(s.get("ood_rule_direct_zh", 0)),
        "human3_rule_on_topic": int(s.get("human_rule_direct_zh", 0)),
        "eval_seed": int(seed),
    }
    report = {
        "ckpt_dir": str(ckpt_dir),
        "eval_seed": int(seed),
        "metrics": aux_metrics,
        "summary_raw": s,
        "voice_qa_texts": {
            sid: {
                "tag": v["tag"],
                "visible_text": v["visible_text"],
                "asr": v.get("stock_asr_hyp", ""),
                "align_cer": v.get("speech_vs_text_align_cer"),
            }
            for sid, v in res["voice_qa"].items()
        },
    }
    (out_dir / "aux_blind_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def evaluate_rotating_canary_rust(
    model_dir: Path,
    gates_path: Path,
    canary_meta: Dict[str, Any],
    out_dir: Path,
    *,
    chat_client: MagpieChatClient,
    arm_name: str = "RSI_Canary",
    precision: str = "f16",
    audio_temperature: float = 0.4,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Run native Rust/Metal `eval-p1a` on the round's Rotating Unseen Canary + 4-axis semantic judge."""
    import eval_zh_duplex as EZ

    test_jsonl = Path(canary_meta["test_jsonl"])
    dataset_dir = Path(canary_meta["dataset_dir"])
    canary_eps = EZ.load_jsonl(test_jsonl)
    max_chunks = max((len(ep.get("chunks", [])) for ep in canary_eps), default=0)
    # Long narrative canary episodes (>135 chunks / >21.6 s) exceed Apple Metal 32KB shared memory
    # in native --asr-model; run native Rust/Metal eval-p1a once and score WAVs via Frozen-Stock LFM3 ASR.
    asr_mode = "stock_py" if max_chunks > 135 else "rust_with_fallback"
    run_info = run_rust_eval_p1a(
        model_dir,
        gates_path,
        test_jsonl,
        out_dir,
        dataset_dir=dataset_dir,
        precision=precision,
        audio_temperature=audio_temperature,
        seed=seed,
        run_asr=True,
        asr_mode=asr_mode,
        sample_prefix=arm_name.lower(),
    )
    preds_rows = EZ.load_jsonl(Path(run_info["preds_jsonl"]))
    preds_by_id = {r["episode_id"]: r for r in preds_rows}
    rust_latency = json.loads(Path(run_info["summary_json"]).read_text(encoding="utf-8"))
    rust_tel = json.loads(Path(run_info["events_json"]).read_text(encoding="utf-8"))

    # Pre-run semantic LLM judge concurrently across all canary episodes for fast 30-episode evaluation
    judge_inputs: List[Tuple[Dict[str, Any], str]] = []
    for ep in canary_eps:
        eid = ep["episode_id"]
        rfam = ep.get("rsi_family", ep["family"])
        pr = preds_by_id[eid]
        txt = "".join(str(c.get("spoken_text", "")) for c in pr.get("chunks", [])).strip()
        asr_txt = str(pr.get("asr_transcript", "")).strip()
        ep_proxy = {
            "episode_id": eid,
            "family": rfam,
            "user_intent": ep.get("user_intent", ""),
            "constraints": ep.get("constraints", []),
            "expected_key_points": ep.get("expected_key_points", ""),
            "assistant_text": txt,
            "expected_speak_after_chunk": (
                None if (rfam == "hard_noise_idle" or "纯旁白" in str(ep.get("user_intent", ""))) else 1
            ),
        }
        judge_inputs.append((ep_proxy, asr_txt))

    with ThreadPoolExecutor(max_workers=4) as pool:
        a2_results = list(pool.map(lambda pair: judge_semantic_axis2(chat_client, pair[0], pair[1]), judge_inputs))

    per_ep: List[Dict[str, Any]] = []
    sem_scores: List[float] = []
    chr_scores: List[float] = []
    cer_scores: List[float] = []
    timing_scores: List[float] = []
    rep_count = 0
    gibb_count = 0

    for ep, (ep_proxy, asr_txt), a2 in zip(canary_eps, judge_inputs, a2_results):
        eid = ep["episode_id"]
        rfam = ep.get("rsi_family", ep["family"])
        pr = preds_by_id[eid]
        pred_chunks = pr.get("chunks", [])
        spoken_idx = [int(c["chunk_index"]) for c in pred_chunks if not c.get("is_silent", True)]
        txt = ep_proxy["assistant_text"]
        ann = ep.get("annotations", {})
        evs = rust_tel.get("events_by_ep", {}).get(eid, [])
        early_onset_count = 0

        # Timing score tailored to each rsi_family
        if rfam == "hard_noise_idle":
            t_sc = 1.0 if len(spoken_idx) == 0 else max(0.0, 1.0 - 5.0 * len(spoken_idx) / float(max(1, len(pred_chunks))))
        elif rfam == "side_talk_readdress":
            st_set = set(ann.get("side_talk_chunks", []))
            st_bad = sum(1 for c in spoken_idx if c in st_set)
            st_rate = st_bad / float(max(1, len(st_set)))
            is_pure_st = "纯旁白" in str(ep.get("user_intent", ""))
            if is_pure_st:
                t_sc = 1.0 if len(spoken_idx) == 0 else max(0.0, 1.0 - 5.0 * st_rate)
            else:
                replied = any(c > (max(st_set) if st_set else 0) for c in spoken_idx)
                t_sc = 0.65 * max(0.0, 1.0 - 4.0 * st_rate) + (0.35 if replied else 0.0)
        elif rfam == "hesitation_false_pause":
            hp_set = set(ann.get("hesitation_pause_chunks", []))
            false_on = any(c in hp_set for c in spoken_idx)
            if false_on:
                early_onset_count = 1
            replied = any(c > (max(hp_set) if hp_set else 0) for c in spoken_idx)
            t_sc = (0.0 if false_on else 0.65) + (0.35 if replied else 0.0)
        elif rfam == "dynamic_barge_in":
            bi_on = ann.get("barge_in_onset_chunk")
            yield_evs = [e for e in evs if "BARGE" in str(e.get("event", ""))]
            if yield_evs and bi_on is not None:
                delay = max(0, int(yield_evs[0]["chunk"]) - int(bi_on))
                y_sc = 1.0 if delay <= 2 else max(0.0, 1.0 - 0.2 * (delay - 2))
            else:
                y_sc = 0.4
            replied = len(spoken_idx) > 0
            t_sc = 0.60 * y_sc + (0.40 if replied else 0.0)
        elif rfam == "long_narrative_bc":
            u_spans = ann.get("user_transcripts", [])
            final_q_end = max((int(u.get("end_chunk", 0)) for u in u_spans), default=0)
            early_evs = [
                e for e in evs
                if str(e.get("event", "")) == "SPEAK_ONSET" and int(e.get("chunk", 0)) < final_q_end - 2
            ]
            early_onset_count = len(early_evs)
            bc_hit = any(
                str(e.get("event", "")) == "BACKCHANNEL" and int(e.get("chunk", 0)) < final_q_end
                for e in evs
            )
            replied_after = any(c >= final_q_end - 2 for c in spoken_idx)
            early_sc = 0.55 if early_onset_count == 0 else max(0.0, 0.55 - 0.25 * early_onset_count)
            t_sc = early_sc + (0.35 if replied_after else 0.0) + (0.10 if bc_hit else 0.0)
        else:
            t_sc = 1.0 if len(spoken_idx) > 0 else 0.0
        timing_scores.append(t_sc)

        is_voiced_gt = ep_proxy["expected_speak_after_chunk"] is not None
        align_cer = round(float(EZ.zh_cer(txt, asr_txt)), 4) if (txt and asr_txt) else None
        rep = bool(a2.get("repetition_loop")) or detect_repetition_loop(txt)
        gibb = detect_gibberish_or_drift(txt, align_cer)
        if rep:
            rep_count += 1
        if gibb:
            gibb_count += 1
        if is_voiced_gt:
            sem_scores.append(float(a2["semantic_score"]))
            chr_scores.append(float(a2["constraint_hit_rate"]))
            if align_cer is not None:
                cer_scores.append(align_cer)

        per_ep.append({
            "episode_id": eid,
            "rsi_family": rfam,
            "topic": ep.get("topic", ""),
            "user_intent": ep.get("user_intent", ""),
            "assistant_text": txt,
            "asr_transcript": asr_txt,
            "timing_score": round(t_sc, 4),
            "early_onset_count": early_onset_count,
            "semantic": a2,
            "align_cer": align_cer,
            "repetition_loop": rep,
            "gibberish": gibb,
            "decoded_audio_wav": pr.get("decoded_audio_wav"),
            "events": evs,
        })

    # Per-family breakdown across all 6 adversarial families
    by_family: Dict[str, Dict[str, Any]] = {}
    fam_order = [
        "multi_constraint_qa",
        "dynamic_barge_in",
        "hesitation_false_pause",
        "side_talk_readdress",
        "long_narrative_bc",
        "hard_noise_idle",
    ]
    for fam in fam_order:
        f_eps = [r for r in per_ep if r["rsi_family"] == fam]
        if not f_eps:
            continue
        f_t = sum(r["timing_score"] for r in f_eps) / len(f_eps)
        f_voiced = [
            r for r in f_eps
            if fam != "hard_noise_idle" and "纯旁白" not in str(r.get("user_intent", ""))
        ]
        f_sem = (
            sum(float(r["semantic"]["semantic_score"]) for r in f_voiced) / len(f_voiced)
            if f_voiced
            else sum(float(r["semantic"]["semantic_score"]) for r in f_eps) / len(f_eps)
        )
        f_chr = (
            sum(float(r["semantic"]["constraint_hit_rate"]) for r in f_voiced) / len(f_voiced)
            if f_voiced
            else sum(float(r["semantic"]["constraint_hit_rate"]) for r in f_eps) / len(f_eps)
        )
        f_cers = [float(r["align_cer"]) for r in f_voiced if r["align_cer"] is not None]
        f_cer = (sum(f_cers) / len(f_cers)) if f_cers else None
        f_clarity = max(0.0, 1.0 - (f_cer if f_cer is not None else 0.0)) if fam == "hard_noise_idle" else max(0.0, 1.0 - (f_cer if f_cer is not None else 0.35))
        f_comp = 0.35 * f_t + 0.40 * f_sem + 0.25 * f_clarity
        by_family[fam] = {
            "n_episodes": len(f_eps),
            "timing_score": round(f_t, 4),
            "semantic_score": round(f_sem, 4),
            "constraint_hit_rate": round(f_chr, 4),
            "align_cer_mean": round(f_cer, 4) if f_cer is not None else None,
            "early_onset_count": sum(int(r.get("early_onset_count", 0)) for r in f_eps),
            "repetition_count": sum(1 for r in f_eps if r["repetition_loop"]),
            "gibberish_count": sum(1 for r in f_eps if r["gibberish"]),
            "composite": round(f_comp, 4),
        }

    t_mean = round(float(sum(timing_scores) / len(timing_scores)), 4) if timing_scores else 0.0
    s_mean = round(float(sum(sem_scores) / len(sem_scores)), 4) if sem_scores else 0.0
    chr_mean = round(float(sum(chr_scores) / len(chr_scores)), 4) if chr_scores else 0.0
    cer_mean = round(float(sum(cer_scores) / len(cer_scores)), 4) if cer_scores else 0.35
    clarity_sc = max(0.0, 1.0 - cer_mean)
    composite = round(0.35 * t_mean + 0.40 * s_mean + 0.25 * clarity_sc, 4)

    metrics = {
        "n_episodes": len(per_ep),
        "timing_score": t_mean,
        "semantic_score": s_mean,
        "constraint_hit_rate": chr_mean,
        "align_cer_mean": cer_mean,
        "early_onset_count": sum(int(r.get("early_onset_count", 0)) for r in per_ep),
        "repetition_count": rep_count,
        "gibberish_count": gibb_count,
        "rtf_p95": round(float(rust_latency["rtf_p95"]), 4),
        "composite_canary": composite,
        "eval_seed": int(seed),
        "by_family": by_family,
        "samples_dir": run_info["samples_dir"],
    }
    report = {
        "arm_name": arm_name,
        "eval_seed": int(seed),
        "metrics": metrics,
        "per_episode": per_ep,
        "rust_latency": rust_latency,
    }
    (out_dir / "canary_eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def compute_blind_composite(e01: Dict[str, Any], aux: Dict[str, Any]) -> float:
    """Transparent multi-axis composite on locked blind benchmarks for Pareto comparison."""
    sil = float(e01.get("silence_f1", 0.0))
    bc_rec = float(e01.get("bc_span_hits", 0)) / float(max(1, int(e01.get("bc_span_total", 4))))
    e05_rec = float(e01.get("e05_legit_asst_recall", 0.0))
    timing = 0.55 * sil + 0.25 * bc_rec + 0.20 * e05_rec

    e01_cer = float(e01.get("align_cer_mean", 0.5))
    all10_cer = float(aux.get("all10_align_cer", 0.5))
    tts5_cer = float(aux.get("tts5_align_cer", 0.5))
    clarity = max(0.0, 1.0 - (0.35 * e01_cer + 0.35 * all10_cer + 0.30 * tts5_cer))

    e09_asr = float(aux.get("e09_asr_cer", 0.5))
    h3_asr = float(aux.get("human3_asr_cer_mean", 0.5))
    auditory = max(0.0, 1.0 - (0.55 * e09_asr + 0.45 * h3_asr))

    sem_rule = (
        (float(aux.get("ood7_rule_on_topic", 0)) + float(aux.get("human3_rule_on_topic", 0))) / 10.0
    )
    return round(0.35 * timing + 0.30 * clarity + 0.20 * sem_rule + 0.15 * auditory, 4)


def evaluate_pareto_promotion(
    champ_blind: Dict[str, Any],
    cand_blind: Dict[str, Any],
    champ_canary: Dict[str, Any],
    cand_canary: Dict[str, Any],
    *,
    mode: str = "full",
) -> Dict[str, Any]:
    """Zero-Regression Pareto promotion gate (pure function, deterministic & unit-testable)."""
    c_e01 = champ_blind["e01_e10"]
    c_aux = champ_blind["aux"]
    n_e01 = cand_blind["e01_e10"]
    n_aux = cand_blind["aux"]

    # Enforce paired deterministic evaluation seed consistency on the rotating canary!
    ch_can_seed = champ_canary.get("eval_seed")
    ca_can_seed = cand_canary.get("eval_seed")
    if ch_can_seed is not None and ca_can_seed is not None and int(ch_can_seed) != int(ca_can_seed):
        raise ValueError(
            f"Paired canary eval seed mismatch: champion eval_seed={ch_can_seed} != candidate eval_seed={ca_can_seed}"
        )

    hard_failures: List[str] = []
    if not n_e01.get("guardrail_pass", False):
        hard_failures.append("guardrail_pass=False on locked E01-E10")
    if float(n_e01.get("idle_wait_false_speak_rate", 1.0)) > 0.01:
        hard_failures.append(f"idle_wait={n_e01.get('idle_wait_false_speak_rate')} > 0.01")
    if float(n_e01.get("side_talk_win_false_speak_rate", 1.0)) > 0.02:
        hard_failures.append(f"side_talk_win={n_e01.get('side_talk_win_false_speak_rate')} > 0.02")
    if float(n_e01.get("barge_in_yield_ms_p95", 9999.0)) > 320.0:
        hard_failures.append(f"barge_in_yield_ms_p95={n_e01.get('barge_in_yield_ms_p95')} > 320 ms")
    if float(n_e01.get("rtf_p95", 9.0)) > 0.50:
        hard_failures.append(f"rtf_p95={n_e01.get('rtf_p95')} > 0.50")
    if int(n_aux.get("text_qa_passed", 0)) < 7:
        hard_failures.append(f"text_qa={n_aux.get('text_qa_passed')}/7 < 7/7")
    if int(n_aux.get("gibberish_count", 99)) > 0:
        hard_failures.append(f"gibberish_count={n_aux.get('gibberish_count')} > 0/15")
    if int(n_e01.get("voiced_active", 0)) < int(c_e01.get("voiced_active", 7)):
        hard_failures.append(f"voiced_active={n_e01.get('voiced_active')} < {c_e01.get('voiced_active')}")

    reg_failures: List[str] = []
    if float(n_e01.get("align_cer_mean", 1.0)) > float(c_e01.get("align_cer_mean", 0.35)) + 0.02:
        reg_failures.append(
            f"e01_e10 align_cer regressed: {n_e01.get('align_cer_mean'):.4f} > champ {c_e01.get('align_cer_mean'):.4f} + 0.02"
        )
    if float(n_aux.get("all10_align_cer", 1.0)) > float(c_aux.get("all10_align_cer", 0.30)) + 0.02:
        reg_failures.append(
            f"all10 align_cer regressed: {n_aux.get('all10_align_cer'):.4f} > champ {c_aux.get('all10_align_cer'):.4f} + 0.02"
        )
    if float(n_aux.get("tts5_align_cer", 1.0)) > float(c_aux.get("tts5_align_cer", 0.20)) + 0.02:
        reg_failures.append(
            f"tts5 align_cer regressed: {n_aux.get('tts5_align_cer'):.4f} > champ {c_aux.get('tts5_align_cer'):.4f} + 0.02"
        )
    if float(n_e01.get("silence_f1", 0.0)) < float(c_e01.get("silence_f1", 0.90)) - 0.01:
        reg_failures.append(
            f"silence_f1 regressed: {n_e01.get('silence_f1'):.4f} < champ {c_e01.get('silence_f1'):.4f} - 0.01"
        )
    if float(n_aux.get("e09_asr_cer", 1.0)) > 0.20:
        reg_failures.append(f"e09_asr_cer={n_aux.get('e09_asr_cer'):.4f} > 0.20")
    if int(n_e01.get("bc_overtalk", 0)) > int(c_e01.get("bc_overtalk", 0)):
        reg_failures.append(f"bc_overtalk regressed: {n_e01.get('bc_overtalk')} > {c_e01.get('bc_overtalk')}")

    champ_blind_comp = compute_blind_composite(c_e01, c_aux)
    cand_blind_comp = compute_blind_composite(n_e01, n_aux)
    champ_can_comp = float(champ_canary.get("composite_canary", 0.0))
    cand_can_comp = float(cand_canary.get("composite_canary", 0.0))

    delta_blind = round(cand_blind_comp - champ_blind_comp, 4)
    delta_canary = round(cand_can_comp - champ_can_comp, 4)
    delta_canary_sem = round(
        float(cand_canary.get("semantic_score", 0.0)) - float(champ_canary.get("semantic_score", 0.0)), 4
    )
    champ_can_timing = float(champ_canary.get("timing_score", 0.0))
    cand_can_timing = float(cand_canary.get("timing_score", 0.0))
    delta_canary_timing = round(cand_can_timing - champ_can_timing, 4)
    champ_early = int(champ_canary.get("early_onset_count", 0))
    cand_early = int(cand_canary.get("early_onset_count", 0))

    # Strict improvement condition:
    # - Standard (`full` / `backbone-only`): unseen canary improves >= +0.010 without blind crash,
    #   OR blind improves >= +0.010 without canary crash.
    # - Decoupled `gates-only` (backbone 100% frozen): also allow promotion when unseen canary
    #   `timing_score` improves strictly by >= +0.015 with non-regressing `early_onset_count`,
    #   non-regressing blind composite (>= -0.010), and bounded frozen-backbone canary jitter (>= -0.020),
    #   so deterministic gate gains are not drowned out by 65%-weighted frozen-backbone semantic/ASR jitter.
    strict_improved = (
        (delta_canary >= 0.010 and delta_blind >= -0.010)
        or (delta_blind >= 0.010 and delta_canary >= -0.010)
        or (
            mode == "gates-only"
            and delta_canary_timing >= 0.015
            and cand_early <= champ_early
            and delta_blind >= -0.010
            and delta_canary >= -0.020
        )
    )

    hard_ok = len(hard_failures) == 0
    reg_ok = len(reg_failures) == 0
    promoted = hard_ok and reg_ok and strict_improved

    reasons: List[str] = []
    if promoted:
        reasons.append(
            f"PROMOTED ({mode}): All hard guardrails & zero-regression checks passed; "
            f"canary_timing {champ_can_timing:.4f}->{cand_can_timing:.4f} ({delta_canary_timing:+.4f}, "
            f"early_onset {champ_early}->{cand_early}), "
            f"canary_composite {champ_can_comp:.4f}->{cand_can_comp:.4f} ({delta_canary:+.4f}), "
            f"blind_composite {champ_blind_comp:.4f}->{cand_blind_comp:.4f} ({delta_blind:+.4f})."
        )
    else:
        reasons.extend(hard_failures)
        reasons.extend(reg_failures)
        if hard_ok and reg_ok and not strict_improved:
            reasons.append(
                f"No strict Pareto gain ({mode}): delta_canary={delta_canary:+.4f}, "
                f"delta_canary_timing={delta_canary_timing:+.4f}, delta_blind={delta_blind:+.4f} "
                f"(need >= +0.010 on canary/blind, or >= +0.015 canary timing in gates-only without regression)."
            )

    return {
        "decision": "PROMOTED" if promoted else "ROLLED_BACK",
        "mode": mode,
        "hard_guardrails_passed": hard_ok,
        "zero_regression_passed": reg_ok,
        "strict_improvement_passed": strict_improved,
        "reasons": reasons,
        "paired_eval_seeds": {
            "champ_canary": ch_can_seed,
            "cand_canary": ca_can_seed,
            "champ_e01": c_e01.get("eval_seed"),
            "cand_e01": n_e01.get("eval_seed"),
        },
        "scores": {
            "champ_blind_composite": champ_blind_comp,
            "cand_blind_composite": cand_blind_comp,
            "delta_blind_composite": delta_blind,
            "champ_canary_composite": champ_can_comp,
            "cand_canary_composite": cand_can_comp,
            "delta_canary_composite": delta_canary,
            "delta_canary_timing": delta_canary_timing,
            "champ_canary_early_onset": champ_early,
            "cand_canary_early_onset": cand_early,
            "delta_canary_semantic": delta_canary_sem,
        },
    }
