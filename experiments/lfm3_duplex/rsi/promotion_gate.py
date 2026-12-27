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
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import wave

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
    score_static_dynamic_barge_in_timing,
    summarize_judge_health,
    transcribe_wavs_with_stock_asr,
)
from rsi_ledger import BARGE_IN_SCORER_VERSION, DEFAULT_TEXT_REPETITION_PENALTY, MODEL_DIR, RELEASE_BINARY

PAIRED_LOCKED_EVAL_SEEDS: Tuple[int, ...] = (20261225, 20271232, 20281239)
PAIRED_EVAL_SEED_STRIDE: int = 10007


def derive_canary_eval_seeds(base_seed: int, n_seeds: int = 3) -> Tuple[int, ...]:
    """Derive deterministic paired multi-seed tuple for rotating canary evaluation (matching locked E01/aux stride)."""
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")
    base = int(base_seed)
    return tuple(base + idx * PAIRED_EVAL_SEED_STRIDE for idx in range(n_seeds))


def derive_item_eval_seed(item_id: str, base_seed: int) -> int:
    """Derive a cross-process deterministic 31-bit RNG seed for a specific `(item_id, base_seed)` pair."""
    digest = hashlib.sha256(f"{int(base_seed)}::{item_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def seed_eval_rng(seed: int, device: str = "cpu") -> int:
    """Deterministically reset Python, NumPy, PyTorch CPU, and MPS RNGs for paired per-item evaluation."""
    s = int(seed) & 0x7FFFFFFF
    random.seed(s)
    try:
        import numpy as np
        np.random.seed(s)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(s)
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            torch.mps.manual_seed(s)
    except ImportError:
        pass
    return s


def _median_float(values: Sequence[float]) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    mid = len(vals) // 2
    return vals[mid] if (len(vals) % 2 == 1) else 0.5 * (vals[mid - 1] + vals[mid])


def _write_pcm24k_wav(pcm_24k: Sequence[float], out_path: Path) -> None:
    import numpy as np

    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(pcm_24k, dtype=np.float32), -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16.tobytes())


def aggregate_paired_aux_seed_runs(
    seed_runs: Sequence[Dict[str, Any]],
    ood_ids: Sequence[str],
    human_ids: Sequence[str],
    tts_ids: Sequence[str],
    *,
    text_qa: Dict[str, Any],
    asr: Dict[str, Any],
    eval_seeds: Sequence[int],
) -> Dict[str, Any]:
    """Aggregate paired multi-seed locked aux runs using per-item 3-seed median CER.

    Hard guardrails stay strict:
      - `text_qa_passed` is checked identically (`7/7`).
      - Any empty-audio or English-drift failure on ANY seed counts as gibberish (`3/3` strict).
      - Persistent unintelligibility (`per-item median CER >= 0.70`) counts as gibberish.
      - Single-seed `T=0.4` CER outliers are denoised via per-item 3-seed median before group averaging.
    """
    if not seed_runs:
        raise ValueError("seed_runs must be non-empty")

    all_ids = list(ood_ids) + list(human_ids)
    n_seeds = len(seed_runs)

    def _mean(xs: Sequence[float]) -> float:
        return round(sum(float(x) for x in xs) / float(len(xs)), 4) if xs else 0.0

    def _is_empty_or_english(rec: Dict[str, Any]) -> bool:
        if "is_empty_or_english" in rec:
            return bool(rec["is_empty_or_english"])
        return bool(rec.get("is_english_or_gibberish", False)) and float(rec.get("speech_vs_text_align_cer", 1.0)) < 0.70

    def _median_run_index(recs: Sequence[Dict[str, Any]]) -> int:
        order = sorted(range(len(recs)), key=lambda idx: (float(recs[idx]["speech_vs_text_align_cer"]), idx))
        return order[len(order) // 2]

    per_item_voice_qa: Dict[str, Dict[str, Any]] = {}
    voice_qa_gibberish = 0
    ood_rule_on_topic = 0
    human_rule_on_topic = 0
    for sid in all_ids:
        recs = [run["voice_qa"][sid] for run in seed_runs]
        cers = [float(r["speech_vs_text_align_cer"]) for r in recs]
        med_cer = round(_median_float(cers), 4)
        med_idx = _median_run_index(recs)
        med_rec = recs[med_idx]
        item_gib = any(_is_empty_or_english(r) for r in recs) or (med_cer >= 0.70)
        if item_gib:
            voice_qa_gibberish += 1
        on_topic_votes = sum(1 for r in recs if bool(r.get("on_topic_direct_zh", False)))
        item_on_topic = (on_topic_votes * 2) >= n_seeds
        if sid in ood_ids and item_on_topic:
            ood_rule_on_topic += 1
        if sid in human_ids and item_on_topic:
            human_rule_on_topic += 1
        per_item_voice_qa[sid] = {
            "tag": med_rec.get("tag", sid),
            "kind": med_rec.get("kind", "ood" if sid in ood_ids else "human"),
            "visible_text": med_rec.get("visible_text", ""),
            "asr": med_rec.get("decoded_audio_stock_asr", med_rec.get("stock_asr_hyp", "")),
            "align_cer": med_cer,
            "align_cer_per_seed": [round(c, 4) for c in cers],
            "median_seed": int(eval_seeds[med_idx]),
            "on_topic_direct_zh": item_on_topic,
            "is_english_or_gibberish": item_gib,
        }

    per_item_tts: Dict[str, Dict[str, Any]] = {}
    tts_gibberish = 0
    for tid in tts_ids:
        recs = [run["tts_guided"][tid] for run in seed_runs]
        cers = [float(r["speech_vs_text_align_cer"]) for r in recs]
        med_cer = round(_median_float(cers), 4)
        med_idx = _median_run_index(recs)
        med_rec = recs[med_idx]
        item_gib = any(_is_empty_or_english(r) for r in recs) or (med_cer >= 0.70)
        if item_gib:
            tts_gibberish += 1
        per_item_tts[tid] = {
            "target_text": med_rec.get("target_text", ""),
            "asr": med_rec.get("decoded_audio_stock_asr", ""),
            "align_cer": med_cer,
            "align_cer_per_seed": [round(c, 4) for c in cers],
            "median_seed": int(eval_seeds[med_idx]),
            "median_seed_index": med_idx,
            "is_english_or_gibberish": item_gib,
        }

    all10_cer = _mean([per_item_voice_qa[sid]["align_cer"] for sid in all_ids])
    ood7_cer = _mean([per_item_voice_qa[sid]["align_cer"] for sid in ood_ids])
    human3_cer = _mean([per_item_voice_qa[sid]["align_cer"] for sid in human_ids])
    tts5_cer = _mean([per_item_tts[tid]["align_cer"] for tid in tts_ids])

    per_seed_summaries: List[Dict[str, Any]] = []
    for s_idx, run in enumerate(seed_runs):
        s_all10 = _mean([run["voice_qa"][sid]["speech_vs_text_align_cer"] for sid in all_ids])
        s_ood7 = _mean([run["voice_qa"][sid]["speech_vs_text_align_cer"] for sid in ood_ids])
        s_h3 = _mean([run["voice_qa"][sid]["speech_vs_text_align_cer"] for sid in human_ids])
        s_tts5 = _mean([run["tts_guided"][tid]["speech_vs_text_align_cer"] for tid in tts_ids])
        s_vqa_gib = sum(1 for sid in all_ids if bool(run["voice_qa"][sid].get("is_english_or_gibberish", False)))
        s_tts_gib = sum(1 for tid in tts_ids if bool(run["tts_guided"][tid].get("is_english_or_gibberish", False)))
        s_auto_mix = sum(1 for sid in all_ids if bool(run["voice_qa"][sid].get("auto_mixed_start", False)))
        per_seed_summaries.append({
            "seed": int(eval_seeds[s_idx]),
            "all10_align_cer": s_all10,
            "ood7_align_cer": s_ood7,
            "human3_align_cer": s_h3,
            "tts5_align_cer": s_tts5,
            "gibberish_count": int(s_vqa_gib + s_tts_gib),
            "auto_mixed_start_hits": int(s_auto_mix),
        })

    e09_asr_cer: Optional[float] = None
    if "test_E09_open_qa" in asr:
        e09_asr_cer = float(asr["test_E09_open_qa"]["stream_asr_cer"])
    else:
        for sid, ar in asr.items():
            if "E09" in str(ar.get("tag", "")) or "E09" in sid:
                e09_asr_cer = float(ar["stream_asr_cer"])
                break

    human_asr_cer = _mean([float(asr[sid]["stream_asr_cer"]) for sid in human_ids if sid in asr])
    text_qa_passed = sum(1 for v in text_qa.values() if bool(v.get("on_topic_direct_zh", False)))
    text_qa_total = len(text_qa)
    auto_mixed_min = min(r["auto_mixed_start_hits"] for r in per_seed_summaries)
    gibberish_total = int(voice_qa_gibberish + tts_gibberish)

    metrics = {
        "text_qa_passed": text_qa_passed,
        "text_qa_total": text_qa_total,
        "e09_asr_cer": round(float(e09_asr_cer), 4) if e09_asr_cer is not None else 1.0,
        "human3_asr_cer_mean": human_asr_cer,
        "all10_align_cer": all10_cer,
        "ood7_align_cer": ood7_cer,
        "human3_align_cer": human3_cer,
        "tts5_align_cer": tts5_cer,
        "all10_align_cer_per_seed": [r["all10_align_cer"] for r in per_seed_summaries],
        "human3_align_cer_per_seed": [r["human3_align_cer"] for r in per_seed_summaries],
        "tts5_align_cer_per_seed": [r["tts5_align_cer"] for r in per_seed_summaries],
        "gibberish_count": gibberish_total,
        "gibberish_per_seed": [r["gibberish_count"] for r in per_seed_summaries],
        "auto_mixed_start_hits": auto_mixed_min,
        "ood7_rule_on_topic": ood_rule_on_topic,
        "human3_rule_on_topic": human_rule_on_topic,
        "eval_seed": int(eval_seeds[0]),
        "eval_seeds": [int(s) for s in eval_seeds],
        "agg_mode": "per_item_median",
    }
    return {
        "metrics": metrics,
        "per_seed": per_seed_summaries,
        "voice_qa_texts": per_item_voice_qa,
        "tts_guided_texts": per_item_tts,
    }


def run_rust_eval_p1a(
    model_dir: Path,
    gates_path: Path,
    test_jsonl: Path,
    out_dir: Path,
    *,
    dataset_dir: Optional[Path] = None,
    precision: str = "f16",
    audio_temperature: float = 0.4,
    audio_rep_penalty: float = 1.2,
    audio_rep_window: int = 64,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    seed: int = 20261225,
    run_asr: bool = True,
    asr_mode: str = "rust_with_fallback",
    sample_prefix: str = "p1a_rsi",
    speak_mode: str = "interleaved",
    first_clause_max_chars: int = 16,
    clause_max_chars: int = 24,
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
        "--audio-rep-penalty", str(audio_rep_penalty),
        "--audio-rep-window", str(audio_rep_window),
        "--text-rep-penalty", str(text_repetition_penalty),
        "--speak-mode", str(speak_mode),
        "--first-clause-max-chars", str(first_clause_max_chars),
        "--clause-max-chars", str(clause_max_chars),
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
    audio_rep_penalty: float = 1.2,
    audio_rep_window: int = 64,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    seed: int = 20261225,
    eval_seeds: Optional[Tuple[int, ...]] = PAIRED_LOCKED_EVAL_SEEDS,
    speak_mode: str = "interleaved",
    first_clause_max_chars: int = 16,
    clause_max_chars: int = 24,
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
            audio_rep_penalty=audio_rep_penalty,
            audio_rep_window=audio_rep_window,
            text_repetition_penalty=text_repetition_penalty,
            seed=cur_seed,
            run_asr=True,
            asr_mode="stock_py",
            sample_prefix=f"{arm_name.lower()}_s{s_idx}" if s_idx > 0 else arm_name.lower(),
            speak_mode=speak_mode,
            first_clause_max_chars=first_clause_max_chars,
            clause_max_chars=clause_max_chars,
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
        "text_repetition_penalty": round(float(text_repetition_penalty), 4),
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


def _run_seeded_text_qa_nothink(
    full_omni: Any,
    processor: Any,
    user_text: str,
    sys_prompt: str,
    device: str,
    *,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    text_repetition_window: int = 32,
    max_new_tokens: int = 160,
) -> str:
    """Run deterministic No-Think pure-text QA with unified text repetition penalty."""
    import torch

    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_text},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    with torch.no_grad():
        out = full_omni.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            generation_mode="text",
            do_sample=False,
            repetition_penalty=float(text_repetition_penalty),
            text_repetition_window=int(text_repetition_window),
        )
    plen = int(batch["input_ids"].shape[1])
    seq = out.sequences[0, plen : int(out.sequence_lengths[0])]
    return processor.tokenizer.decode(seq, skip_special_tokens=True).replace("<think>", "").replace("</think>", "").strip()


def _run_seeded_voice_qa_nothink(
    full_omni: Any,
    processor: Any,
    wav_16k: Any,
    f_proj: Any,
    sys_prompt: str,
    device: str,
    *,
    item_seed: int,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    text_repetition_window: int = 32,
    max_new_tokens: int = 640,
) -> Dict[str, Any]:
    """Run single No-Think voice QA item with deterministic per-(item_id, seed) RNG reset."""
    import numpy as np
    import torch
    from eval_stage1b_interleaved import _extract_valid_frames

    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "audio", "audio": np.asarray(wav_16k, dtype=np.float32)}]},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    audio_tok_id = int(full_omni.config.audio_token_id)
    mixed_start_id = int(full_omni.config.mixed_start_token_id)
    audio_out_id = int(full_omni.config.audio_out_token_id)
    eos_code = int(full_omni.config.audio_eos_code)

    ids_1d = batch["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
    n_tok = int(f_proj.shape[0])
    new_ids = ids_1d[: pos[0]] + [audio_tok_id] * n_tok + ids_1d[pos[-1] + 1 :]
    batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    plen = int(batch["input_ids"].shape[1])

    orig_fn = full_omni.model.get_audio_features
    full_omni.model.get_audio_features = lambda input_features, feature_attention_mask: f_proj
    try:
        seed_eval_rng(item_seed, device)
        with torch.no_grad():
            out = full_omni.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                generation_mode=None,
                do_sample=False,
                repetition_penalty=float(text_repetition_penalty),
                text_repetition_window=int(text_repetition_window),
                audio_temperature=float(audio_temperature),
                audio_repetition_penalty=float(audio_repetition_penalty),
                return_audio_eos=True,
            )
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
    finally:
        full_omni.model.get_audio_features = orig_fn

    gen_ids = out.sequences[0, plen : int(out.sequence_lengths[0])].tolist()
    auto_mixed = mixed_start_id in gen_ids
    pre_mixed_tokens = gen_ids.index(mixed_start_id) if auto_mixed else len(gen_ids)
    tokens_before_first_audio = gen_ids.index(audio_out_id) if audio_out_id in gen_ids else len(gen_ids)
    raw_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    vis_txt = raw_text.replace("<think>", "").replace("</think>", "").strip()
    frames, hit_eos = _extract_valid_frames(out, eos_code)
    return {
        "visible_text": vis_txt,
        "auto_mixed_start": auto_mixed,
        "pre_mixed_tokens": int(pre_mixed_tokens),
        "tokens_before_first_audio": int(tokens_before_first_audio),
        "num_valid_frames": len(frames),
        "hit_audio_eos": hit_eos,
        "frames": frames,
    }


def _run_seeded_fixed_tts_guided(
    full_omni: Any,
    processor: Any,
    target_text: str,
    device: str,
    *,
    item_seed: int,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    text_repetition_window: int = 32,
) -> Dict[str, Any]:
    """Run single fixed OOD TTS item with deterministic per-(item_id, seed) RNG reset."""
    import torch
    from eval_stage1b_interleaved import TTS_INTERLEAVED_ZH_SYS, _extract_valid_frames

    conv = [
        {"role": "system", "content": TTS_INTERLEAVED_ZH_SYS},
        {"role": "user", "content": target_text},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    eos_code = int(full_omni.config.audio_eos_code)
    seed_eval_rng(item_seed, device)
    with torch.no_grad():
        out = full_omni.generate(
            **batch,
            max_new_tokens=512,
            generation_mode="interleaved",
            do_sample=False,
            repetition_penalty=float(text_repetition_penalty),
            text_repetition_window=int(text_repetition_window),
            audio_temperature=float(audio_temperature),
            audio_repetition_penalty=float(audio_repetition_penalty),
            return_audio_eos=True,
        )
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    frames, hit_eos = _extract_valid_frames(out, eos_code)
    return {"num_valid_frames": len(frames), "hit_audio_eos": hit_eos, "frames": frames}


def evaluate_locked_aux_blind_suite(
    ckpt_dir: Path,
    out_dir: Path,
    *,
    audio_temperature: float = 0.4,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    seed: int = 20261225,
    eval_seeds: Optional[Tuple[int, ...]] = PAIRED_LOCKED_EVAL_SEEDS,
    device: str = "mps",
) -> Dict[str, Any]:
    """Evaluate locked H01-H03 + TTS01-05 + Pure-Text 7/7 + E09 ASR + 0/15 gibberish with paired per-item 3-seed median."""
    import numpy as np
    import torch
    import local_hooks as LH
    import run_diag as RD
    from eval_stage1_zh_qa import (
        ASR_SYSTEM_PROMPT,
        QA_SYSTEM_PROMPT,
        _ascii_alpha_ratio,
        _cjk_ratio,
        classify_qa_response,
    )
    from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, analyze_pcm_health
    from eval_v13a_midpoint import (
        apply_v13_checkpoint,
        extract_pre_projector_stream_768,
        run_nothink_audio_text_gen,
        run_nothink_text_qa,
    )
    from eval_zh_duplex import zh_cer
    from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)
    seeds_tuple = tuple(int(s) for s in (eval_seeds if eval_seeds else (seed,)))

    ood_samples, human_samples, _ = RD.build_samples()
    all_samples = ood_samples + human_samples
    ood_ids = [s["sample_id"] for s in ood_samples]
    human_ids = [s["sample_id"] for s in human_samples]
    tts_ids = [tid for tid, _ in FIXED_TTS_OOD_SENTENCES]

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    text_qa_res: Dict[str, Any] = {}
    asr_res: Dict[str, Any] = {}
    seed_runs: List[Dict[str, Any]] = []
    tts_pcms_by_seed: List[Dict[str, List[float]]] = []
    try:
        enc768_map = {
            s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype)
            for s in all_samples
        }
        with apply_v13_checkpoint(full_omni, ckpt_dir, dev, dtype):
            proj_feats = {
                sid: full_omni.model.audio_projector(enc.to(device=dev, dtype=dtype)).detach()
                for sid, enc in enc768_map.items()
            }
            # 1. Greedy deterministic text QA (7/7) + 160 ms streaming ASR (evaluated once)
            for s in ood_samples:
                sid = s["sample_id"]
                seed_eval_rng(derive_item_eval_seed(f"text_qa:{sid}", seeds_tuple[0]), dev)
                txt = _run_seeded_text_qa_nothink(
                    full_omni,
                    processor,
                    s["user_text"],
                    QA_SYSTEM_PROMPT,
                    dev,
                    text_repetition_penalty=text_repetition_penalty,
                )
                ev = classify_qa_response(sid, s["user_text"], txt, s["gt_assistant_text"])
                text_qa_res[sid] = {"tag": s["tag"], "user_text": s["user_text"], "response": txt, **ev}
            for s in all_samples:
                sid = s["sample_id"]
                seed_eval_rng(derive_item_eval_seed(f"stream_asr:{sid}", seeds_tuple[0]), dev)
                hyp = run_nothink_audio_text_gen(
                    full_omni, processor, s["wav_16k"], enc768_map[sid], ASR_SYSTEM_PROMPT, dev, dtype
                )["text"]
                asr_res[sid] = {
                    "tag": s["tag"],
                    "kind": s["kind"],
                    "user_text": s["user_text"],
                    "stream_asr_hyp": hyp,
                    "stream_asr_cer": round(zh_cer(s["user_text"], hyp), 4),
                }

            # 2. Paired per-item multi-seed evaluation for sampled voice QA (All-10 / Human-3) & TTS01-05
            for cur_seed in seeds_tuple:
                print(
                    f"[AuxGate] Collecting RSI_Aux({ckpt_dir.parent.name}) paired seed={cur_seed} "
                    f"(T={audio_temperature}, text_rep={text_repetition_penalty})...",
                    flush=True,
                )
                run_vqa: Dict[str, Any] = {}
                run_tts: Dict[str, Any] = {}
                for s in all_samples:
                    sid = s["sample_id"]
                    item_seed = derive_item_eval_seed(f"voice_qa:{sid}", cur_seed)
                    gen = _run_seeded_voice_qa_nothink(
                        full_omni,
                        processor,
                        s["wav_16k"],
                        proj_feats[sid],
                        QA_SYSTEM_PROMPT,
                        dev,
                        item_seed=item_seed,
                        audio_temperature=audio_temperature,
                        text_repetition_penalty=text_repetition_penalty,
                    )
                    pcm: List[float] = []
                    if gen["frames"]:
                        pcm, _ = LH.decode_liquid_codec_to_wav(gen["frames"], model_dir=str(MODEL_DIR), device=dev)
                    health = analyze_pcm_health(pcm)
                    qa_ev = classify_qa_response(sid, s["user_text"], gen["visible_text"], s["gt_assistant_text"])
                    run_vqa[sid] = {
                        "tag": s["tag"],
                        "kind": s["kind"],
                        "user_text": s["user_text"],
                        "visible_text": gen["visible_text"],
                        "auto_mixed_start": gen["auto_mixed_start"],
                        "num_valid_frames": gen["num_valid_frames"],
                        "hit_audio_eos": gen["hit_audio_eos"],
                        "audio_health": health,
                        "item_seed": item_seed,
                        **qa_ev,
                        "_pcm_24k": pcm,
                    }

                for tid, sent in FIXED_TTS_OOD_SENTENCES:
                    item_seed = derive_item_eval_seed(f"tts_guided:{tid}", cur_seed)
                    gg = _run_seeded_fixed_tts_guided(
                        full_omni,
                        processor,
                        sent,
                        dev,
                        item_seed=item_seed,
                        audio_temperature=audio_temperature,
                        text_repetition_penalty=text_repetition_penalty,
                    )
                    pg = LH.decode_liquid_codec_to_wav(gg["frames"], model_dir=str(MODEL_DIR), device=dev)[0] if gg["frames"] else []
                    run_tts[tid] = {
                        "target_text": sent,
                        "num_valid_frames": gg["num_valid_frames"],
                        "hit_audio_eos": gg["hit_audio_eos"],
                        "audio_health": analyze_pcm_health(pg),
                        "item_seed": item_seed,
                        "_pcm_24k": pg,
                    }
                seed_runs.append({"seed": cur_seed, "voice_qa": run_vqa, "tts_guided": run_tts})

        # 3. Frozen-Stock LFM3 ASR scoring (after exiting checkpoint context -> unmodified stock model!)
        def _audit_pcm(pcm: List[float], ref: str) -> Dict[str, Any]:
            if not pcm or len(pcm) < 1200:
                return {
                    "decoded_audio_stock_asr": "",
                    "speech_vs_text_align_cer": 1.0,
                    "is_empty_or_english": True,
                    "is_english_or_gibberish": True,
                }
            hyp = RD.run_audio_text_gen(
                full_omni, processor, np.asarray(LH.resample_24k_to_16k(pcm), dtype=np.float32), ASR_SYSTEM_PROMPT, dev
            )
            cer = round(zh_cer(ref, hyp), 4) if ref else 1.0
            empty_or_eng = (len(hyp.strip()) < 3) or (_ascii_alpha_ratio(hyp) > 0.35 and _cjk_ratio(hyp) < 0.40)
            gib = empty_or_eng or (cer >= 0.70)
            return {
                "decoded_audio_stock_asr": hyp,
                "speech_vs_text_align_cer": cer,
                "is_empty_or_english": bool(empty_or_eng),
                "is_english_or_gibberish": bool(gib),
            }

        for run in seed_runs:
            for sid, rec in run["voice_qa"].items():
                pcm = rec.pop("_pcm_24k")
                rec.update(_audit_pcm(pcm, rec["visible_text"]))
            seed_tts_pcms: Dict[str, List[float]] = {}
            for tid, rec in run["tts_guided"].items():
                pcm = rec.pop("_pcm_24k")
                seed_tts_pcms[tid] = pcm
                rec.update(_audit_pcm(pcm, rec["target_text"]))
            tts_pcms_by_seed.append(seed_tts_pcms)
    finally:
        del full_omni, processor
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    agg = aggregate_paired_aux_seed_runs(
        seed_runs,
        ood_ids,
        human_ids,
        tts_ids,
        text_qa=text_qa_res,
        asr=asr_res,
        eval_seeds=seeds_tuple,
    )

    # Persist median-seed TTS WAVs for exact before/after audition previews
    tts_wavs_dir = out_dir / "tts_wavs"
    tts_wav_paths: Dict[str, str] = {}
    for tid in tts_ids:
        med_idx = int(agg["tts_guided_texts"][tid]["median_seed_index"])
        pcm = tts_pcms_by_seed[med_idx].get(tid, [])
        if pcm:
            wav_p = tts_wavs_dir / f"{tid}_median.wav"
            _write_pcm24k_wav(pcm, wav_p)
            tts_wav_paths[tid] = str(wav_p)
            agg["tts_guided_texts"][tid]["median_wav"] = str(wav_p)

    aux_metrics = agg["metrics"]
    aux_metrics["text_repetition_penalty"] = round(float(text_repetition_penalty), 4)
    print(f"  [SUMMARY PAIRED AUX {ckpt_dir.parent.name}] {json.dumps(aux_metrics, ensure_ascii=False)}", flush=True)
    report = {
        "ckpt_dir": str(ckpt_dir),
        "eval_seed": int(seeds_tuple[0]),
        "eval_seeds": list(seeds_tuple),
        "agg_mode": "per_item_median",
        "text_repetition_penalty": round(float(text_repetition_penalty), 4),
        "metrics": aux_metrics,
        "per_seed": agg["per_seed"],
        "voice_qa_texts": agg["voice_qa_texts"],
        "tts_guided_texts": agg["tts_guided_texts"],
        "tts_wavs": tts_wav_paths,
        "text_qa": text_qa_res,
        "asr": asr_res,
    }
    (out_dir / "aux_blind_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _summarize_canary_episode_list(
    per_ep: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Compute per-family breakdown and overall canary summary from per-episode scored records."""
    fam_order = [
        "multi_constraint_qa",
        "dynamic_barge_in",
        "hesitation_false_pause",
        "side_talk_readdress",
        "long_narrative_bc",
        "hard_noise_idle",
    ]
    by_family: Dict[str, Dict[str, Any]] = {}
    for fam in fam_order:
        f_eps = [r for r in per_ep if r["rsi_family"] == fam]
        if not f_eps:
            continue
        f_t = sum(float(r["timing_score"]) for r in f_eps) / len(f_eps)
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
        f_cers = [float(r["align_cer"]) for r in f_voiced if r.get("align_cer") is not None]
        f_cer = (sum(f_cers) / len(f_cers)) if f_cers else None
        f_clarity = (
            max(0.0, 1.0 - (f_cer if f_cer is not None else 0.0))
            if fam == "hard_noise_idle"
            else max(0.0, 1.0 - (f_cer if f_cer is not None else 0.35))
        )
        f_comp = 0.35 * f_t + 0.40 * f_sem + 0.25 * f_clarity
        by_family[fam] = {
            "n_episodes": len(f_eps),
            "timing_score": round(f_t, 4),
            "semantic_score": round(f_sem, 4),
            "constraint_hit_rate": round(f_chr, 4),
            "align_cer_mean": round(f_cer, 4) if f_cer is not None else None,
            "early_onset_count": sum(int(r.get("early_onset_count", 0)) for r in f_eps),
            "repetition_count": sum(1 for r in f_eps if bool(r.get("repetition_loop", False))),
            "gibberish_count": sum(1 for r in f_eps if bool(r.get("gibberish", False))),
            "composite": round(f_comp, 4),
        }

    timing_scores = [float(r["timing_score"]) for r in per_ep]
    voiced_eps = [
        r for r in per_ep
        if r["rsi_family"] != "hard_noise_idle" and "纯旁白" not in str(r.get("user_intent", ""))
    ]
    sem_scores = [float(r["semantic"]["semantic_score"]) for r in voiced_eps]
    chr_scores = [float(r["semantic"]["constraint_hit_rate"]) for r in voiced_eps]
    cer_scores = [float(r["align_cer"]) for r in voiced_eps if r.get("align_cer") is not None]

    t_mean = round(float(sum(timing_scores) / len(timing_scores)), 4) if timing_scores else 0.0
    s_mean = round(float(sum(sem_scores) / len(sem_scores)), 4) if sem_scores else 0.0
    chr_mean = round(float(sum(chr_scores) / len(chr_scores)), 4) if chr_scores else 0.0
    cer_mean = round(float(sum(cer_scores) / len(cer_scores)), 4) if cer_scores else 0.35
    clarity_sc = max(0.0, 1.0 - cer_mean)
    composite = round(0.35 * t_mean + 0.40 * s_mean + 0.25 * clarity_sc, 4)
    judge_health = summarize_judge_health(per_ep, emit_warning=False)
    overall = {
        "n_episodes": len(per_ep),
        "timing_score": t_mean,
        "semantic_score": s_mean,
        "constraint_hit_rate": chr_mean,
        "align_cer_mean": cer_mean,
        "early_onset_count": sum(int(r.get("early_onset_count", 0)) for r in per_ep),
        "repetition_count": sum(1 for r in per_ep if bool(r.get("repetition_loop", False))),
        "gibberish_count": sum(1 for r in per_ep if bool(r.get("gibberish", False))),
        "composite_canary": composite,
        **judge_health,
    }
    return by_family, overall


def aggregate_paired_canary_seed_runs(
    seed_runs: Sequence[Dict[str, Any]],
    eval_seeds: Sequence[int],
    *,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
) -> Dict[str, Any]:
    """Aggregate paired multi-seed rotating canary runs via per-episode 3-seed median.

    Matches `E01-E10` and `eval_aux` statistical rigor (denoising single-seed `T=0.4` jitter
    without relaxing any Pareto promotion threshold).
    """
    if not seed_runs:
        raise ValueError("seed_runs must be non-empty")
    if len(seed_runs) != len(eval_seeds):
        raise ValueError(f"seed_runs length {len(seed_runs)} != eval_seeds length {len(eval_seeds)}")

    n_seeds = len(seed_runs)
    ep_order = [r["episode_id"] for r in seed_runs[0]["per_episode"]]
    runs_by_id = [{r["episode_id"]: r for r in run["per_episode"]} for run in seed_runs]

    per_ep_merged: List[Dict[str, Any]] = []
    for eid in ep_order:
        recs = [m[eid] for m in runs_by_id]
        t_vals = [float(r["timing_score"]) for r in recs]
        med_t = round(_median_float(t_vals), 4)
        early_vals = [int(r.get("early_onset_count", 0)) for r in recs]
        med_early = int(round(_median_float(early_vals)))
        sem_vals = [float(r["semantic"]["semantic_score"]) for r in recs]
        med_sem = round(_median_float(sem_vals), 4)
        chr_vals = [float(r["semantic"]["constraint_hit_rate"]) for r in recs]
        med_chr = round(_median_float(chr_vals), 4)

        valid_cers = [float(r["align_cer"]) for r in recs if r.get("align_cer") is not None]
        med_cer: Optional[float] = round(_median_float(valid_cers), 4) if valid_cers else None

        rep_votes = sum(1 for r in recs if bool(r.get("repetition_loop", False)))
        gibb_votes = sum(1 for r in recs if bool(r.get("gibberish", False)))
        med_rep = (rep_votes * 2) >= n_seeds
        med_gibb = (gibb_votes * 2) >= n_seeds

        # Choose the representative seed run closest to the episode's median metrics (for WAV previews & text)
        def _rep_key(idx: int) -> Tuple[float, float, float, int]:
            r = recs[idx]
            cer_diff = abs(float(r["align_cer"]) - med_cer) if (med_cer is not None and r.get("align_cer") is not None) else 0.0
            sem_diff = abs(float(r["semantic"]["semantic_score"]) - med_sem)
            t_diff = abs(float(r["timing_score"]) - med_t)
            return (cer_diff, sem_diff, t_diff, idx)

        med_idx = min(range(n_seeds), key=_rep_key)
        rep_rec = recs[med_idx]
        merged_sem = dict(rep_rec["semantic"])
        merged_sem["semantic_score"] = med_sem
        merged_sem["constraint_hit_rate"] = med_chr
        merged_sem["repetition_loop"] = med_rep

        per_ep_merged.append({
            "episode_id": eid,
            "rsi_family": rep_rec["rsi_family"],
            "topic": rep_rec.get("topic", ""),
            "user_intent": rep_rec.get("user_intent", ""),
            "assistant_text": rep_rec.get("assistant_text", ""),
            "asr_transcript": rep_rec.get("asr_transcript", ""),
            "timing_score": med_t,
            "timing_score_per_seed": [round(x, 4) for x in t_vals],
            "early_onset_count": med_early,
            "semantic": merged_sem,
            "semantic_score_per_seed": [round(x, 4) for x in sem_vals],
            "align_cer": med_cer,
            "align_cer_per_seed": [round(float(r["align_cer"]), 4) if r.get("align_cer") is not None else None for r in recs],
            "repetition_loop": med_rep,
            "gibberish": med_gibb,
            "median_seed": int(eval_seeds[med_idx]),
            "decoded_audio_wav": rep_rec.get("decoded_audio_wav"),
            "events": rep_rec.get("events", []),
        })

    by_family, overall = _summarize_canary_episode_list(per_ep_merged)

    # Aggregate judge backend health across ALL seed runs so single-seed drift is never hidden by median selection
    all_seed_records = [rec for run in seed_runs for rec in run["per_episode"]]
    agg_judge_health = summarize_judge_health(all_seed_records, emit_warning=True)
    overall.update(agg_judge_health)

    per_seed_summaries: List[Dict[str, Any]] = []
    for s_idx, run in enumerate(seed_runs):
        _, s_over = _summarize_canary_episode_list(run["per_episode"])
        s_over["seed"] = int(eval_seeds[s_idx])
        s_over["rtf_p95"] = round(float(run.get("rust_latency", {}).get("rtf_p95", 0.0)), 4)
        per_seed_summaries.append(s_over)

    rtf_p95_max = round(max(float(r["rtf_p95"]) for r in per_seed_summaries), 4)
    metrics = {
        **overall,
        "rtf_p95": rtf_p95_max,
        "eval_seed": int(eval_seeds[0]),
        "eval_seeds": [int(s) for s in eval_seeds],
        "agg_mode": "per_item_median",
        "text_repetition_penalty": round(float(text_repetition_penalty), 4),
        "barge_in_scorer_version": BARGE_IN_SCORER_VERSION,
        "composite_canary_per_seed": [r["composite_canary"] for r in per_seed_summaries],
        "align_cer_per_seed": [r["align_cer_mean"] for r in per_seed_summaries],
        "timing_score_per_seed": [r["timing_score"] for r in per_seed_summaries],
        "semantic_score_per_seed": [r["semantic_score"] for r in per_seed_summaries],
        "by_family": by_family,
        "samples_dir": str(seed_runs[0].get("samples_dir", "")),
    }
    return {
        "metrics": metrics,
        "per_seed": per_seed_summaries,
        "per_episode": per_ep_merged,
    }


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
    audio_rep_penalty: float = 1.2,
    audio_rep_window: int = 64,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    seed: int = 20261225,
    eval_seeds: Optional[Sequence[int]] = None,
    speak_mode: str = "interleaved",
    first_clause_max_chars: int = 16,
    clause_max_chars: int = 24,
) -> Dict[str, Any]:
    """Run paired multi-seed native Rust/Metal `eval-p1a` on the Rotating Unseen Canary + 4-axis semantic judge."""
    import eval_zh_duplex as EZ

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_jsonl = Path(canary_meta["test_jsonl"])
    dataset_dir = Path(canary_meta["dataset_dir"])
    canary_eps = EZ.load_jsonl(test_jsonl)
    max_chunks = max((len(ep.get("chunks", [])) for ep in canary_eps), default=0)
    # Long narrative canary episodes (>135 chunks / >21.6 s) exceed Apple Metal 32KB shared memory
    # in native --asr-model; run native Rust/Metal eval-p1a once and score WAVs via Frozen-Stock LFM3 ASR.
    asr_mode = "stock_py" if max_chunks > 135 else "rust_with_fallback"
    seeds_tuple = tuple(int(s) for s in (eval_seeds if eval_seeds else derive_canary_eval_seeds(seed, 3)))

    # Cache semantic LLM judge calls across paired seeds when (episode_id, text, asr) is identical
    judge_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    seed_runs: List[Dict[str, Any]] = []
    primary_latency: Optional[Dict[str, Any]] = None

    for s_idx, cur_seed in enumerate(seeds_tuple):
        run_out = out_dir if s_idx == 0 else (out_dir / f"seed_{cur_seed}")
        run_info = run_rust_eval_p1a(
            model_dir,
            gates_path,
            test_jsonl,
            run_out,
            dataset_dir=dataset_dir,
            precision=precision,
            audio_temperature=audio_temperature,
            audio_rep_penalty=audio_rep_penalty,
            audio_rep_window=audio_rep_window,
            text_repetition_penalty=text_repetition_penalty,
            seed=cur_seed,
            run_asr=True,
            asr_mode=asr_mode,
            sample_prefix=f"{arm_name.lower()}_s{s_idx}" if s_idx > 0 else arm_name.lower(),
            speak_mode=speak_mode,
            first_clause_max_chars=first_clause_max_chars,
            clause_max_chars=clause_max_chars,
        )
        preds_rows = EZ.load_jsonl(Path(run_info["preds_jsonl"]))
        preds_by_id = {r["episode_id"]: r for r in preds_rows}
        rust_latency = json.loads(Path(run_info["summary_json"]).read_text(encoding="utf-8"))
        rust_tel = json.loads(Path(run_info["events_json"]).read_text(encoding="utf-8"))
        if s_idx == 0:
            primary_latency = rust_latency

        judge_inputs: List[Tuple[Dict[str, Any], str]] = []
        uncached_pairs: List[Tuple[Tuple[str, str, str], Dict[str, Any], str]] = []
        seen_uncached: set[Tuple[str, str, str]] = set()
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
            ck = (eid, txt, asr_txt)
            if ck not in judge_cache and ck not in seen_uncached:
                seen_uncached.add(ck)
                uncached_pairs.append((ck, ep_proxy, asr_txt))

        if uncached_pairs:
            with ThreadPoolExecutor(max_workers=4) as pool:
                fresh_results = list(
                    pool.map(lambda item: judge_semantic_axis2(chat_client, item[1], item[2]), uncached_pairs)
                )
            for (ck, _, _), res in zip(uncached_pairs, fresh_results):
                judge_cache[ck] = res

        a2_results = [
            judge_cache[(ep_proxy["episode_id"], ep_proxy["assistant_text"], asr_txt)]
            for ep_proxy, asr_txt in judge_inputs
        ]

        per_ep: List[Dict[str, Any]] = []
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
                u_spans = ann.get("user_transcripts", [])
                u2_end: Optional[int] = None
                if bi_on is not None and u_spans:
                    t2_ends = [
                        int(u.get("end_chunk", 0))
                        for u in u_spans
                        if int(u.get("start_chunk", 0)) >= int(bi_on) - 1
                    ]
                    if t2_ends:
                        u2_end = max(t2_ends)
                    else:
                        u2_end = max(int(u.get("end_chunk", 0)) for u in u_spans)
                bi_res = score_static_dynamic_barge_in_timing(
                    evs, spoken_idx, bi_on, u2_end=u2_end
                )
                t_sc = float(bi_res["timing_score"])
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

            align_cer = round(float(EZ.zh_cer(txt, asr_txt)), 4) if (txt and asr_txt) else None
            rep = bool(a2.get("repetition_loop")) or detect_repetition_loop(txt)
            gibb = detect_gibberish_or_drift(txt, align_cer)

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

        seed_runs.append({
            "seed": cur_seed,
            "per_episode": per_ep,
            "rust_latency": rust_latency,
            "samples_dir": run_info["samples_dir"],
        })

    agg = aggregate_paired_canary_seed_runs(
        seed_runs,
        seeds_tuple,
        text_repetition_penalty=text_repetition_penalty,
    )
    report = {
        "arm_name": arm_name,
        "eval_seed": int(seeds_tuple[0]),
        "eval_seeds": list(seeds_tuple),
        "agg_mode": "per_item_median",
        "text_repetition_penalty": round(float(text_repetition_penalty), 4),
        "barge_in_scorer_version": BARGE_IN_SCORER_VERSION,
        "metrics": agg["metrics"],
        "per_seed": agg["per_seed"],
        "per_episode": agg["per_episode"],
        "rust_latency": primary_latency or {},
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

    # Enforce paired deterministic evaluation seed consistency on the rotating canary & paired locked aux!
    ch_can_seed = champ_canary.get("eval_seed")
    ca_can_seed = cand_canary.get("eval_seed")
    if ch_can_seed is not None and ca_can_seed is not None and int(ch_can_seed) != int(ca_can_seed):
        raise ValueError(
            f"Paired canary eval seed mismatch: champion eval_seed={ch_can_seed} != candidate eval_seed={ca_can_seed}"
        )
    ch_can_seeds = champ_canary.get("eval_seeds")
    ca_can_seeds = cand_canary.get("eval_seeds")
    if ch_can_seeds is not None and ca_can_seeds is not None and [int(x) for x in ch_can_seeds] != [int(x) for x in ca_can_seeds]:
        raise ValueError(
            f"Paired canary eval_seeds mismatch: champion={ch_can_seeds} != candidate={ca_can_seeds}"
        )
    ch_aux_seeds = c_aux.get("eval_seeds")
    ca_aux_seeds = n_aux.get("eval_seeds")
    if ch_aux_seeds is not None and ca_aux_seeds is not None and [int(x) for x in ch_aux_seeds] != [int(x) for x in ca_aux_seeds]:
        raise ValueError(
            f"Paired locked aux eval_seeds mismatch: champion={ch_aux_seeds} != candidate={ca_aux_seeds}"
        )
    ch_bi_ver = champ_canary.get("barge_in_scorer_version")
    ca_bi_ver = cand_canary.get("barge_in_scorer_version")
    if ch_bi_ver is not None and ca_bi_ver is not None and str(ch_bi_ver) != str(ca_bi_ver):
        raise ValueError(
            f"Canary barge_in_scorer_version mismatch: champion={ch_bi_ver!r} != candidate={ca_bi_ver!r}"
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

    # Judge comparability & drift guard: never silently treat degraded/drifted semantic scores
    # as either a clean baseline/gain or a silent semantic regression.
    champ_dom_judge = champ_canary.get("dominant_judge_backend")
    cand_dom_judge = cand_canary.get("dominant_judge_backend")
    champ_sem_comp = champ_canary.get("semantic_score_comparable", True)
    cand_sem_comp = cand_canary.get("semantic_score_comparable", True)
    judge_drift_warnings: List[str] = []
    if (
        champ_dom_judge is not None
        and cand_dom_judge is not None
        and str(champ_dom_judge) != str(cand_dom_judge)
    ):
        judge_drift_warnings.append(
            f"JUDGE_DRIFT_WARNING: dominant_judge_backend mismatch "
            f"(champion={champ_dom_judge!r} != candidate={cand_dom_judge!r}); "
            "semantic_score delta is non-comparable."
        )
    if champ_sem_comp is False:
        judge_drift_warnings.append(
            "JUDGE_DRIFT_WARNING: champion canary semantic_score_comparable=False "
            "(fallback or low-tier judge); cannot use as clean semantic baseline."
        )
    if cand_sem_comp is False:
        judge_drift_warnings.append(
            "JUDGE_DRIFT_WARNING: candidate canary semantic_score_comparable=False "
            "(fallback or low-tier judge); cannot silently score semantic gain or regression."
        )
    for w in champ_canary.get("judge_drift_warnings") or []:
        if w not in judge_drift_warnings:
            judge_drift_warnings.append(str(w))
    for w in cand_canary.get("judge_drift_warnings") or []:
        if w not in judge_drift_warnings:
            judge_drift_warnings.append(str(w))

    semantic_score_comparable = (
        (champ_sem_comp is not False)
        and (cand_sem_comp is not False)
        and not (
            champ_dom_judge is not None
            and cand_dom_judge is not None
            and str(champ_dom_judge) != str(cand_dom_judge)
        )
    )
    if judge_drift_warnings:
        for w in judge_drift_warnings:
            print(f"[PromotionGate] {w}", flush=True)

    # Objective (judge-independent) canary score: timing + speech clarity (excluding drifted semantic_score).
    champ_obj_canary = round(
        0.58 * champ_can_timing + 0.42 * max(0.0, 1.0 - float(champ_canary.get("align_cer_mean", 0.35))),
        4,
    )
    cand_obj_canary = round(
        0.58 * cand_can_timing + 0.42 * max(0.0, 1.0 - float(cand_canary.get("align_cer_mean", 0.35))),
        4,
    )
    delta_canary_objective = round(cand_obj_canary - champ_obj_canary, 4)

    # Strict improvement condition:
    # - When semantic judge is comparable:
    #   * Standard (`full` / `backbone-only`): unseen canary improves >= +0.010 without blind crash,
    #     OR blind improves >= +0.010 without canary crash.
    #   * Decoupled `gates-only` (backbone 100% frozen): also allow promotion when unseen canary
    #     `timing_score` improves strictly by >= +0.015 with non-regressing `early_onset_count`,
    #     non-regressing blind composite (>= -0.010), and bounded frozen-backbone canary jitter (>= -0.020).
    # - When semantic judge is NOT comparable (backend drift or heuristic fallback > 10%):
    #   * Refuse to accept semantic_score / composite_canary alone as a clean baseline gain, AND
    #     refuse to let a drifted semantic drop masquerade as a silent regression on objective gains:
    #     only objective blind/timing gains (with non-regressing objective canary) are evaluated,
    #     while `semantic_score_comparable=False` and `JUDGE_DRIFT_WARNING` are surfaced loudly.
    if semantic_score_comparable:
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
    else:
        strict_improved = (
            (delta_blind >= 0.010 and delta_canary_objective >= -0.010)
            or (
                mode == "gates-only"
                and delta_canary_timing >= 0.015
                and cand_early <= champ_early
                and delta_blind >= -0.010
                and delta_canary_objective >= -0.010
            )
        )

    hard_ok = len(hard_failures) == 0
    reg_ok = len(reg_failures) == 0
    promoted = hard_ok and reg_ok and strict_improved

    reasons: List[str] = []
    if judge_drift_warnings:
        reasons.extend(judge_drift_warnings)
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
            if not semantic_score_comparable:
                reasons.append(
                    f"No objective Pareto gain under non-comparable judge ({mode}): "
                    f"delta_blind={delta_blind:+.4f}, delta_canary_timing={delta_canary_timing:+.4f}, "
                    f"delta_canary_objective={delta_canary_objective:+.4f} "
                    "(non-comparable semantic_score excluded from auto-promotion)."
                )
            else:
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
        "semantic_score_comparable": semantic_score_comparable,
        "judge_drift_warnings": judge_drift_warnings,
        "dominant_judge_backend": {
            "champion": champ_dom_judge,
            "candidate": cand_dom_judge,
        },
        "reasons": reasons,
        "paired_eval_seeds": {
            "champ_canary": ch_can_seed,
            "cand_canary": ca_can_seed,
            "champ_canary_seeds": ch_can_seeds,
            "cand_canary_seeds": ca_can_seeds,
            "champ_e01": c_e01.get("eval_seed"),
            "cand_e01": n_e01.get("eval_seed"),
            "champ_aux_seeds": ch_aux_seeds,
            "cand_aux_seeds": ca_aux_seeds,
        },
        "scores": {
            "champ_blind_composite": champ_blind_comp,
            "cand_blind_composite": cand_blind_comp,
            "delta_blind_composite": delta_blind,
            "champ_canary_composite": champ_can_comp,
            "cand_canary_composite": cand_can_comp,
            "delta_canary_composite": delta_canary,
            "delta_canary_objective": delta_canary_objective,
            "delta_canary_timing": delta_canary_timing,
            "champ_canary_early_onset": champ_early,
            "cand_canary_early_onset": cand_early,
            "delta_canary_semantic": delta_canary_sem,
        },
    }
