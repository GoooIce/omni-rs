#!/usr/bin/env python3
"""Pure in-memory Pareto promotion/rollback decision & multi-seed aggregation module.

Strictly zero-I/O deep module:
  - No subprocess, network, filesystem, or model-weight dependencies.
  - Centralizes hard guardrails, zero-regression tolerances, historical baseline
    regression guards, paired multi-seed aggregation (E01-E10, Aux, Rotating Canary),
    semantic judge drift / comparability checks, and multi-axis Pareto verdict logic.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from .p1a_run_spec import DEFAULT_TEXT_REPETITION_PENALTY
except ImportError:
    from p1a_run_spec import DEFAULT_TEXT_REPETITION_PENALTY

BARGE_IN_SCORER_VERSION = "v2_early_eos_fair"
PAIRED_LOCKED_EVAL_SEEDS: Tuple[int, ...] = (20261225, 20271232, 20281239)
PAIRED_EVAL_SEED_STRIDE: int = 10007
VOICED_HEURISTIC_FALLBACK_MAX_RATE: float = 0.10
LOW_TIER_JUDGE_MODELS: Tuple[str, ...] = ("auto/hy4-flash-free",)
WEIGHT_CHANGE_MODES: Tuple[str, ...] = ("full", "backbone-only")
AUTO_PROMOTABLE_MODES: Tuple[str, ...] = ("gates-only", "harness-only")

DECISION_PROMOTED: str = "PROMOTED"
DECISION_PENDING_HUMAN_SIGNOFF: str = "PENDING_HUMAN_SIGNOFF"
DECISION_ROLLED_BACK: str = "ROLLED_BACK"
VALID_PARETO_DECISIONS: Tuple[str, ...] = (
    DECISION_PROMOTED,
    DECISION_PENDING_HUMAN_SIGNOFF,
    DECISION_ROLLED_BACK,
)


@dataclass(frozen=True)
class ParetoThresholds:
    """Immutable threshold contract for hard guardrails, zero-regression, and Pareto promotion.

    Note: `THX-02` multimodal audio thresholds are single-sourced in
    `thx02_audio_gate.Thx02GateThresholds` and are NOT duplicated here.
    """

    # Hard guardrails (absolute ceilings/floors)
    max_idle_wait_false_speak_rate: float = 0.01
    max_side_talk_win_false_speak_rate: float = 0.02
    max_barge_in_yield_ms_p95: float = 320.0
    max_rtf_p95: float = 0.50
    max_ttfa_first_audio_ms_p95: float = 400.0
    min_text_qa_passed: int = 7
    max_gibberish_count: int = 0

    # Zero-regression tolerances vs champion (and historical anchors)
    max_align_cer_regression: float = 0.02
    max_silence_f1_regression: float = 0.01
    max_e09_asr_cer: float = 0.20
    max_ttfa_regression_ms: float = 50.0
    max_historical_blind_composite_drop: float = 0.010

    # Strict Pareto improvement thresholds
    min_strict_composite_gain: float = 0.010
    max_cross_suite_drop: float = 0.010
    min_gates_only_timing_gain: float = 0.015
    max_gates_only_canary_jitter: float = 0.020


DEFAULT_PARETO_THRESHOLDS = ParetoThresholds()


def derive_canary_eval_seeds(base_seed: int, n_seeds: int = 3) -> Tuple[int, ...]:
    """Derive deterministic paired multi-seed tuple for rotating canary evaluation."""
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")
    base = int(base_seed)
    return tuple(base + idx * PAIRED_EVAL_SEED_STRIDE for idx in range(n_seeds))


def derive_item_eval_seed(item_id: str, base_seed: int) -> int:
    """Derive a cross-process deterministic 31-bit RNG seed for a specific `(item_id, base_seed)` pair."""
    digest = hashlib.sha256(f"{int(base_seed)}::{item_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def median_float(values: Sequence[float]) -> float:
    """Compute the exact median of a sequence of numbers (returns 0.0 when empty)."""
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    mid = len(vals) // 2
    return vals[mid] if (len(vals) % 2 == 1) else 0.5 * (vals[mid - 1] + vals[mid])


def classify_judge_backend_tier(model_id: Optional[str]) -> str:
    """Classify a semantic judge backend ID into `standard`, `free_low_tier`, `heuristic`, or `unavailable`."""
    if not model_id:
        return "unavailable"
    mid = str(model_id).strip().lower()
    if not mid or mid in ("none", "unavailable"):
        return "unavailable"
    if mid == "heuristic":
        return "heuristic"
    if mid in LOW_TIER_JUDGE_MODELS or "free" in mid or mid.endswith("-lite") or mid.endswith("-nano"):
        return "free_low_tier"
    return "standard"


def summarize_judge_health(
    records: Sequence[Mapping[str, Any]],
    *,
    heuristic_fallback_threshold: float = VOICED_HEURISTIC_FALLBACK_MAX_RATE,
) -> Dict[str, Any]:
    """Single authoritative pure in-memory semantic judge backend distribution and drift audit.

    Accepts either `multi_axis_judge` records (`axis2` + `family`) or `promotion_gate`
    canary records (`semantic` + `rsi_family`). Non-voiced silence/pure-side-talk episodes
    are excluded from fallback-rate accounting because they legitimately use deterministic
    silence checks.
    """
    voiced_backends: List[str] = []
    for rec in records:
        fam = str(rec.get("rsi_family") or rec.get("family") or "")
        intent = str(rec.get("user_intent", ""))
        if fam == "hard_noise_idle" or (fam == "side_talk_readdress" and "纯旁白" in intent):
            continue
        sem = rec.get("semantic") if isinstance(rec.get("semantic"), Mapping) else rec.get("axis2")
        if not isinstance(sem, Mapping):
            continue
        backend = str(sem.get("judge_backend") or "unknown").strip() or "unknown"
        voiced_backends.append(backend)

    counts: Dict[str, int] = {}
    for b in voiced_backends:
        counts[b] = counts.get(b, 0) + 1

    n_voiced = len(voiced_backends)
    dominant = (
        sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if counts
        else "none"
    )
    heur_count = counts.get("heuristic", 0)
    heur_rate = round(heur_count / float(n_voiced), 4) if n_voiced > 0 else 0.0

    warnings: List[str] = []
    if n_voiced > 0 and heur_rate > heuristic_fallback_threshold:
        warnings.append(
            f"JUDGE_DRIFT_WARNING: voiced_heuristic_fallback_rate={heur_rate:.4f} "
            f"({heur_count}/{n_voiced}) exceeds {heuristic_fallback_threshold:.2f}; "
            "heuristic fallback polluted semantic_score."
        )

    low_tier_used = sorted(
        b for b in counts if classify_judge_backend_tier(b) == "free_low_tier"
    )
    if low_tier_used:
        warnings.append(
            f"JUDGE_DRIFT_WARNING: semantic judge drifted to free/low-tier backend(s) "
            f"{low_tier_used}; semantic_score is not comparable with standard-tier runs."
        )

    dom_tier = classify_judge_backend_tier(dominant) if n_voiced > 0 else "standard"
    if n_voiced > 0 and dom_tier == "heuristic" and not any("heuristic" in w for w in warnings):
        warnings.append(
            "JUDGE_DRIFT_WARNING: dominant_judge_backend is 'heuristic'; semantic_score is non-comparable."
        )

    comparable = (
        (heur_rate <= heuristic_fallback_threshold)
        and (not low_tier_used)
        and (dom_tier == "standard" if n_voiced > 0 else True)
    )

    return {
        "judge_backend_counts": counts,
        "dominant_judge_backend": dominant,
        "voiced_heuristic_fallback_count": heur_count,
        "voiced_heuristic_fallback_rate": heur_rate,
        "judge_drift_warnings": warnings,
        "semantic_score_comparable": comparable,
    }


def aggregate_paired_e01_seed_runs(
    seed_runs: Sequence[Mapping[str, Any]],
    eval_seeds: Sequence[int],
    *,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    asr_mode: str = "stock_py",
    primary_preds_path: str = "",
    primary_samples_dir: str = "",
) -> Dict[str, Any]:
    """Aggregate paired multi-seed locked E01-E10 metrics (strict worst-case guardrails + 3-seed median CER)."""
    if not seed_runs:
        raise ValueError("seed_runs must be non-empty")
    if len(seed_runs) != len(eval_seeds):
        raise ValueError(f"seed_runs length {len(seed_runs)} != eval_seeds length {len(eval_seeds)}")

    def _avg(key: str, ndigits: int = 4) -> float:
        return round(sum(float(r[key]) for r in seed_runs) / float(len(seed_runs)), ndigits)

    def _med(key: str, ndigits: int = 4) -> float:
        return round(median_float([float(r[key]) for r in seed_runs]), ndigits)

    return {
        "guardrail_pass": all(bool(r["guardrail_pass"]) for r in seed_runs),
        "composite_v9": _avg("composite_v9", 4),
        "voiced_active": min(int(r["voiced_active"]) for r in seed_runs),
        "voiced_total": int(seed_runs[0]["voiced_total"]),
        "silence_f1": _avg("silence_f1", 4),
        "false_speak_rate": _avg("false_speak_rate", 4),
        "idle_wait_false_speak_rate": round(max(float(r["idle_wait_false_speak_rate"]) for r in seed_runs), 4),
        "side_talk_win_false_speak_rate": round(max(float(r["side_talk_win_false_speak_rate"]) for r in seed_runs), 4),
        "e05_legit_asst_recall": _avg("e05_legit_asst_recall", 4),
        "bc_span_hits": int(round(sum(int(r["bc_span_hits"]) for r in seed_runs) / float(len(seed_runs)))),
        "bc_span_total": int(seed_runs[0]["bc_span_total"]),
        "bc_overtalk": max(int(r["bc_overtalk"]) for r in seed_runs),
        "barge_in_yield_chunks_mean": _avg("barge_in_yield_chunks_mean", 4),
        "barge_in_yield_ms_p95": round(max(float(r["barge_in_yield_ms_p95"]) for r in seed_runs), 2),
        # Use 3-seed median for align_cer to prevent single-seed FP16/T=0.4 outliers from skewing the gate
        "align_cer_mean": _med("align_cer_mean", 4),
        "align_cer_arith_mean": _avg("align_cer_mean", 4),
        "align_cer_per_seed": [round(float(r["align_cer_mean"]), 4) for r in seed_runs],
        "exact_eos_rate": _avg("exact_eos_rate", 4),
        "rtf_overall_mean": _avg("rtf_overall_mean", 4),
        "rtf_p95": round(max(float(r["rtf_p95"]) for r in seed_runs), 4),
        "ttfa_first_audio_ms_mean": _avg("ttfa_first_audio_ms_mean", 2),
        "ttfa_first_audio_ms_p95": round(
            max(
                float(r["ttfa_first_audio_ms_p95"])
                if r.get("ttfa_first_audio_ms_p95") is not None
                else float(r["ttfa_first_audio_ms_mean"])
                for r in seed_runs
            ),
            2,
        ),
        "wall_seconds": round(sum(float(r.get("wall_seconds") or 0.0) for r in seed_runs), 2),
        "eval_seed": int(eval_seeds[0]),
        "eval_seeds": [int(s) for s in eval_seeds],
        "text_repetition_penalty": round(float(text_repetition_penalty), 4),
        "asr_mode": str(asr_mode),
        "preds_jsonl": str(primary_preds_path),
        "samples_dir": str(primary_samples_dir),
    }


def aggregate_paired_aux_seed_runs(
    seed_runs: Sequence[Mapping[str, Any]],
    ood_ids: Sequence[str],
    human_ids: Sequence[str],
    tts_ids: Sequence[str],
    *,
    text_qa: Mapping[str, Any],
    asr: Mapping[str, Any],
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

    def _is_empty_or_english(rec: Mapping[str, Any]) -> bool:
        if "is_empty_or_english" in rec:
            return bool(rec["is_empty_or_english"])
        return bool(rec.get("is_english_or_gibberish", False)) and float(rec.get("speech_vs_text_align_cer", 1.0)) < 0.70

    def _median_run_index(recs: Sequence[Mapping[str, Any]]) -> int:
        order = sorted(range(len(recs)), key=lambda idx: (float(recs[idx]["speech_vs_text_align_cer"]), idx))
        return order[len(order) // 2]

    per_item_voice_qa: Dict[str, Dict[str, Any]] = {}
    voice_qa_gibberish = 0
    ood_rule_on_topic = 0
    human_rule_on_topic = 0
    for sid in all_ids:
        recs = [run["voice_qa"][sid] for run in seed_runs]
        cers = [float(r["speech_vs_text_align_cer"]) for r in recs]
        med_cer = round(median_float(cers), 4)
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
        med_cer = round(median_float(cers), 4)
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


def summarize_canary_episode_list(
    per_ep: Sequence[Mapping[str, Any]],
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
    judge_health = summarize_judge_health(per_ep)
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
    seed_runs: Sequence[Mapping[str, Any]],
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
        med_t = round(median_float(t_vals), 4)
        early_vals = [int(r.get("early_onset_count", 0)) for r in recs]
        med_early = int(round(median_float(early_vals)))
        sem_vals = [float(r["semantic"]["semantic_score"]) for r in recs]
        med_sem = round(median_float(sem_vals), 4)
        chr_vals = [float(r["semantic"]["constraint_hit_rate"]) for r in recs]
        med_chr = round(median_float(chr_vals), 4)

        valid_cers = [float(r["align_cer"]) for r in recs if r.get("align_cer") is not None]
        med_cer: Optional[float] = round(median_float(valid_cers), 4) if valid_cers else None

        rep_votes = sum(1 for r in recs if bool(r.get("repetition_loop", False)))
        gibb_votes = sum(1 for r in recs if bool(r.get("gibberish", False)))
        med_rep = (rep_votes * 2) >= n_seeds
        med_gibb = (gibb_votes * 2) >= n_seeds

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

    by_family, overall = summarize_canary_episode_list(per_ep_merged)

    # Aggregate judge backend health across ALL seed runs so single-seed drift is never hidden by median selection
    all_seed_records = [rec for run in seed_runs for rec in run["per_episode"]]
    agg_judge_health = summarize_judge_health(all_seed_records)
    overall.update(agg_judge_health)

    per_seed_summaries: List[Dict[str, Any]] = []
    for s_idx, run in enumerate(seed_runs):
        _, s_over = summarize_canary_episode_list(run["per_episode"])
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


def compute_blind_composite(e01: Mapping[str, Any], aux: Mapping[str, Any]) -> float:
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


_FLOAT_EPS = 1e-9


def _extract_optional_float(metrics: Mapping[str, Any], key: str) -> Optional[float]:
    val = metrics.get(key)
    if val is None:
        return None
    return float(val)


def check_hard_guardrails(
    cand_e01: Mapping[str, Any],
    cand_aux: Mapping[str, Any],
    champ_e01: Mapping[str, Any],
    *,
    thresholds: ParetoThresholds = DEFAULT_PARETO_THRESHOLDS,
) -> List[str]:
    """Evaluate absolute hard guardrails on the candidate locked blind metrics."""
    failures: List[str] = []
    if not cand_e01.get("guardrail_pass", False):
        failures.append("guardrail_pass=False on locked E01-E10")
    if float(cand_e01.get("idle_wait_false_speak_rate", 1.0)) > thresholds.max_idle_wait_false_speak_rate + _FLOAT_EPS:
        failures.append(
            f"idle_wait={cand_e01.get('idle_wait_false_speak_rate')} > {thresholds.max_idle_wait_false_speak_rate}"
        )
    if float(cand_e01.get("side_talk_win_false_speak_rate", 1.0)) > thresholds.max_side_talk_win_false_speak_rate + _FLOAT_EPS:
        failures.append(
            f"side_talk_win={cand_e01.get('side_talk_win_false_speak_rate')} > {thresholds.max_side_talk_win_false_speak_rate}"
        )
    if float(cand_e01.get("barge_in_yield_ms_p95", 9999.0)) > thresholds.max_barge_in_yield_ms_p95 + _FLOAT_EPS:
        failures.append(
            f"barge_in_yield_ms_p95={cand_e01.get('barge_in_yield_ms_p95')} > {int(thresholds.max_barge_in_yield_ms_p95)} ms"
        )
    if float(cand_e01.get("rtf_p95", 9.0)) > thresholds.max_rtf_p95 + _FLOAT_EPS:
        failures.append(f"rtf_p95={cand_e01.get('rtf_p95')} > {thresholds.max_rtf_p95:.2f}")
    cand_ttfa_p95 = _extract_optional_float(cand_e01, "ttfa_first_audio_ms_p95")
    if cand_ttfa_p95 is None:
        cand_ttfa_p95 = _extract_optional_float(cand_e01, "ttfa_first_audio_ms_mean")
    if cand_ttfa_p95 is not None and cand_ttfa_p95 > thresholds.max_ttfa_first_audio_ms_p95 + _FLOAT_EPS:
        failures.append(
            f"ttfa_first_audio_ms_p95={cand_ttfa_p95:.2f} > {thresholds.max_ttfa_first_audio_ms_p95:.1f} ms"
        )
    if int(cand_aux.get("text_qa_passed", 0)) < thresholds.min_text_qa_passed:
        failures.append(
            f"text_qa={cand_aux.get('text_qa_passed')}/{thresholds.min_text_qa_passed} "
            f"< {thresholds.min_text_qa_passed}/{thresholds.min_text_qa_passed}"
        )
    if int(cand_aux.get("gibberish_count", 99)) > thresholds.max_gibberish_count:
        failures.append(
            f"gibberish_count={cand_aux.get('gibberish_count')} > {thresholds.max_gibberish_count}/15"
        )
    if int(cand_e01.get("voiced_active", 0)) < int(champ_e01.get("voiced_active", 7)):
        failures.append(f"voiced_active={cand_e01.get('voiced_active')} < {champ_e01.get('voiced_active')}")
    return failures


def check_zero_regression(
    champ_e01: Mapping[str, Any],
    champ_aux: Mapping[str, Any],
    cand_e01: Mapping[str, Any],
    cand_aux: Mapping[str, Any],
    *,
    thresholds: ParetoThresholds = DEFAULT_PARETO_THRESHOLDS,
) -> List[str]:
    """Evaluate zero-regression tolerances on core blind metrics relative to the active champion."""
    tol_cer = thresholds.max_align_cer_regression
    tol_sil = thresholds.max_silence_f1_regression
    tol_ttfa = thresholds.max_ttfa_regression_ms
    failures: List[str] = []
    if float(cand_e01.get("align_cer_mean", 1.0)) > float(champ_e01.get("align_cer_mean", 0.35)) + tol_cer + _FLOAT_EPS:
        failures.append(
            f"e01_e10 align_cer regressed: {cand_e01.get('align_cer_mean'):.4f} > "
            f"champ {champ_e01.get('align_cer_mean'):.4f} + {tol_cer:.2f}"
        )
    if float(cand_aux.get("all10_align_cer", 1.0)) > float(champ_aux.get("all10_align_cer", 0.30)) + tol_cer + _FLOAT_EPS:
        failures.append(
            f"all10 align_cer regressed: {cand_aux.get('all10_align_cer'):.4f} > "
            f"champ {champ_aux.get('all10_align_cer'):.4f} + {tol_cer:.2f}"
        )
    if float(cand_aux.get("tts5_align_cer", 1.0)) > float(champ_aux.get("tts5_align_cer", 0.20)) + tol_cer + _FLOAT_EPS:
        failures.append(
            f"tts5 align_cer regressed: {cand_aux.get('tts5_align_cer'):.4f} > "
            f"champ {champ_aux.get('tts5_align_cer'):.4f} + {tol_cer:.2f}"
        )
    if float(cand_e01.get("silence_f1", 0.0)) < float(champ_e01.get("silence_f1", 0.90)) - tol_sil - _FLOAT_EPS:
        failures.append(
            f"silence_f1 regressed: {cand_e01.get('silence_f1'):.4f} < "
            f"champ {champ_e01.get('silence_f1'):.4f} - {tol_sil:.2f}"
        )
    if float(cand_aux.get("e09_asr_cer", 1.0)) > thresholds.max_e09_asr_cer + _FLOAT_EPS:
        failures.append(f"e09_asr_cer={cand_aux.get('e09_asr_cer'):.4f} > {thresholds.max_e09_asr_cer:.2f}")
    if int(cand_e01.get("bc_overtalk", 0)) > int(champ_e01.get("bc_overtalk", 0)):
        failures.append(f"bc_overtalk regressed: {cand_e01.get('bc_overtalk')} > {champ_e01.get('bc_overtalk')}")
    champ_ttfa_p95 = _extract_optional_float(champ_e01, "ttfa_first_audio_ms_p95")
    cand_ttfa_p95 = _extract_optional_float(cand_e01, "ttfa_first_audio_ms_p95")
    if (
        champ_ttfa_p95 is not None
        and cand_ttfa_p95 is not None
        and cand_ttfa_p95 > champ_ttfa_p95 + tol_ttfa + _FLOAT_EPS
    ):
        failures.append(
            f"ttfa_first_audio_ms_p95 regressed: {cand_ttfa_p95:.2f} > "
            f"champ {champ_ttfa_p95:.2f} + {tol_ttfa:.1f} ms"
        )
    champ_ttfa_mean = _extract_optional_float(champ_e01, "ttfa_first_audio_ms_mean")
    cand_ttfa_mean = _extract_optional_float(cand_e01, "ttfa_first_audio_ms_mean")
    if (
        champ_ttfa_mean is not None
        and cand_ttfa_mean is not None
        and cand_ttfa_mean > champ_ttfa_mean + tol_ttfa + _FLOAT_EPS
    ):
        failures.append(
            f"ttfa_first_audio_ms_mean regressed: {cand_ttfa_mean:.2f} > "
            f"champ {champ_ttfa_mean:.2f} + {tol_ttfa:.1f} ms"
        )
    return failures


def check_historical_regression(
    cand_blind: Mapping[str, Any],
    historical_baselines: Optional[Sequence[Mapping[str, Any]]],
    *,
    thresholds: ParetoThresholds = DEFAULT_PARETO_THRESHOLDS,
) -> List[str]:
    """Block cumulative multi-round drift relative to historical promoted anchors / Round-0 baselines.

    Each baseline entry may be either a blind-metrics dict (`{"e01_e10": ..., "aux": ...}`)
    or a champion/ledger record containing `"locked_blind_metrics"`.
    """
    if not historical_baselines:
        return []

    n_e01 = cand_blind["e01_e10"]
    n_aux = cand_blind["aux"]
    cand_comp = compute_blind_composite(n_e01, n_aux)
    tol_cer = thresholds.max_align_cer_regression
    tol_sil = thresholds.max_silence_f1_regression
    tol_ttfa = thresholds.max_ttfa_regression_ms
    tol_comp = thresholds.max_historical_blind_composite_drop

    failures: List[str] = []
    for idx, entry in enumerate(historical_baselines):
        if not isinstance(entry, Mapping):
            continue
        blind = entry.get("locked_blind_metrics") if "locked_blind_metrics" in entry else entry
        if not isinstance(blind, Mapping):
            continue
        h_e01 = blind.get("e01_e10")
        h_aux = blind.get("aux")
        if not isinstance(h_e01, Mapping) or not isinstance(h_aux, Mapping):
            continue

        label = str(entry.get("label") or f"history#{idx}")
        if "align_cer_mean" in h_e01 and float(n_e01.get("align_cer_mean", 1.0)) > float(h_e01["align_cer_mean"]) + tol_cer + _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: e01_e10 align_cer {n_e01.get('align_cer_mean'):.4f} > "
                f"{float(h_e01['align_cer_mean']):.4f} + {tol_cer:.2f}"
            )
        if "all10_align_cer" in h_aux and float(n_aux.get("all10_align_cer", 1.0)) > float(h_aux["all10_align_cer"]) + tol_cer + _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: all10 align_cer {n_aux.get('all10_align_cer'):.4f} > "
                f"{float(h_aux['all10_align_cer']):.4f} + {tol_cer:.2f}"
            )
        if "tts5_align_cer" in h_aux and float(n_aux.get("tts5_align_cer", 1.0)) > float(h_aux["tts5_align_cer"]) + tol_cer + _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: tts5 align_cer {n_aux.get('tts5_align_cer'):.4f} > "
                f"{float(h_aux['tts5_align_cer']):.4f} + {tol_cer:.2f}"
            )
        if "silence_f1" in h_e01 and float(n_e01.get("silence_f1", 0.0)) < float(h_e01["silence_f1"]) - tol_sil - _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: silence_f1 {n_e01.get('silence_f1'):.4f} < "
                f"{float(h_e01['silence_f1']):.4f} - {tol_sil:.2f}"
            )
        if "bc_overtalk" in h_e01 and int(n_e01.get("bc_overtalk", 0)) > int(h_e01["bc_overtalk"]):
            failures.append(
                f"historical regression vs {label}: bc_overtalk {n_e01.get('bc_overtalk')} > {int(h_e01['bc_overtalk'])}"
            )
        h_ttfa_p95 = _extract_optional_float(h_e01, "ttfa_first_audio_ms_p95")
        n_ttfa_p95 = _extract_optional_float(n_e01, "ttfa_first_audio_ms_p95")
        if (
            h_ttfa_p95 is not None
            and n_ttfa_p95 is not None
            and n_ttfa_p95 > h_ttfa_p95 + tol_ttfa + _FLOAT_EPS
        ):
            failures.append(
                f"historical regression vs {label}: ttfa_first_audio_ms_p95 {n_ttfa_p95:.2f} > "
                f"{h_ttfa_p95:.2f} + {tol_ttfa:.1f} ms"
            )
        h_ttfa_mean = _extract_optional_float(h_e01, "ttfa_first_audio_ms_mean")
        n_ttfa_mean = _extract_optional_float(n_e01, "ttfa_first_audio_ms_mean")
        if (
            h_ttfa_mean is not None
            and n_ttfa_mean is not None
            and n_ttfa_mean > h_ttfa_mean + tol_ttfa + _FLOAT_EPS
        ):
            failures.append(
                f"historical regression vs {label}: ttfa_first_audio_ms_mean {n_ttfa_mean:.2f} > "
                f"{h_ttfa_mean:.2f} + {tol_ttfa:.1f} ms"
            )
        hist_comp = compute_blind_composite(h_e01, h_aux)
        if cand_comp < hist_comp - tol_comp - _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: blind_composite {cand_comp:.4f} < "
                f"{hist_comp:.4f} - {tol_comp:.3f}"
            )
    return failures


def evaluate_judge_comparability(
    champ_canary: Mapping[str, Any],
    cand_canary: Mapping[str, Any],
) -> Tuple[bool, List[str]]:
    """Check whether semantic scores across champion and candidate canaries are comparable."""
    champ_dom_judge = champ_canary.get("dominant_judge_backend")
    cand_dom_judge = cand_canary.get("dominant_judge_backend")
    champ_sem_comp = champ_canary.get("semantic_score_comparable", True)
    cand_sem_comp = cand_canary.get("semantic_score_comparable", True)
    warnings: List[str] = []

    if (
        champ_dom_judge is not None
        and cand_dom_judge is not None
        and str(champ_dom_judge) != str(cand_dom_judge)
    ):
        warnings.append(
            f"JUDGE_DRIFT_WARNING: dominant_judge_backend mismatch "
            f"(champion={champ_dom_judge!r} != candidate={cand_dom_judge!r}); "
            "semantic_score delta is non-comparable."
        )
    if champ_sem_comp is False:
        warnings.append(
            "JUDGE_DRIFT_WARNING: champion canary semantic_score_comparable=False "
            "(fallback or low-tier judge); cannot use as clean semantic baseline."
        )
    if cand_sem_comp is False:
        warnings.append(
            "JUDGE_DRIFT_WARNING: candidate canary semantic_score_comparable=False "
            "(fallback or low-tier judge); cannot silently score semantic gain or regression."
        )
    for w in champ_canary.get("judge_drift_warnings") or []:
        ws = str(w)
        if ws not in warnings:
            warnings.append(ws)
    for w in cand_canary.get("judge_drift_warnings") or []:
        ws = str(w)
        if ws not in warnings:
            warnings.append(ws)

    comparable = (
        (champ_sem_comp is not False)
        and (cand_sem_comp is not False)
        and not (
            champ_dom_judge is not None
            and cand_dom_judge is not None
            and str(champ_dom_judge) != str(cand_dom_judge)
        )
    )
    return comparable, warnings


def _validate_paired_eval_metadata(
    champ_e01: Mapping[str, Any],
    champ_aux: Mapping[str, Any],
    cand_e01: Mapping[str, Any],
    cand_aux: Mapping[str, Any],
    champ_canary: Mapping[str, Any],
    cand_canary: Mapping[str, Any],
) -> None:
    ch_can_seed = champ_canary.get("eval_seed")
    ca_can_seed = cand_canary.get("eval_seed")
    if ch_can_seed is not None and ca_can_seed is not None and int(ch_can_seed) != int(ca_can_seed):
        raise ValueError(
            f"Paired canary eval seed mismatch: champion eval_seed={ch_can_seed} != candidate eval_seed={ca_can_seed}"
        )
    ch_can_seeds = champ_canary.get("eval_seeds")
    ca_can_seeds = cand_canary.get("eval_seeds")
    if (
        ch_can_seeds is not None
        and ca_can_seeds is not None
        and [int(x) for x in ch_can_seeds] != [int(x) for x in ca_can_seeds]
    ):
        raise ValueError(
            f"Paired canary eval_seeds mismatch: champion={ch_can_seeds} != candidate={ca_can_seeds}"
        )
    ch_aux_seeds = champ_aux.get("eval_seeds")
    ca_aux_seeds = cand_aux.get("eval_seeds")
    if (
        ch_aux_seeds is not None
        and ca_aux_seeds is not None
        and [int(x) for x in ch_aux_seeds] != [int(x) for x in ca_aux_seeds]
    ):
        raise ValueError(
            f"Paired locked aux eval_seeds mismatch: champion={ch_aux_seeds} != candidate={ca_aux_seeds}"
        )
    ch_e01_seeds = champ_e01.get("eval_seeds")
    ca_e01_seeds = cand_e01.get("eval_seeds")
    if (
        ch_e01_seeds is not None
        and ca_e01_seeds is not None
        and [int(x) for x in ch_e01_seeds] != [int(x) for x in ca_e01_seeds]
    ):
        raise ValueError(
            f"Paired locked E01-E10 eval_seeds mismatch: champion={ch_e01_seeds} != candidate={ca_e01_seeds}"
        )
    ch_bi_ver = champ_canary.get("barge_in_scorer_version")
    ca_bi_ver = cand_canary.get("barge_in_scorer_version")
    if ch_bi_ver is not None and ca_bi_ver is not None and str(ch_bi_ver) != str(ca_bi_ver):
        raise ValueError(
            f"Canary barge_in_scorer_version mismatch: champion={ch_bi_ver!r} != candidate={ca_bi_ver!r}"
        )


def check_acoustic_gate(
    acoustic_gate_report: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Consume authoritative DSP hard guardrails + debiased `THX-02` verdict (pure in-memory).

    Single-source contract: this function NEVER recomputes `THX-02` or DSP thresholds;
    it strictly consumes the authoritative `passed` / `comparable` / `status` / `reasons`
    emitted by `dsp_prosody_audit` and `thx02_audio_gate`.
    """
    if acoustic_gate_report is None:
        return {
            "evaluated": False,
            "passed": True,
            "dsp_passed": True,
            "thx02_passed": True,
            "thx02_comparable": True,
            "failures": [],
        }

    failures: List[str] = []
    dsp = acoustic_gate_report.get("dsp_guardrails")
    if dsp is None:
        dsp = acoustic_gate_report.get("dsp")
    dsp_passed = True
    if isinstance(dsp, Mapping):
        if not bool(dsp.get("passed", False)):
            dsp_passed = False
            dsp_errs = [str(x) for x in (dsp.get("failures") or []) if str(x).strip()]
            if dsp_errs:
                failures.extend(f"acoustic_dsp: {e}" for e in dsp_errs)
            else:
                failures.append("acoustic_dsp: DSP hard guardrails failed")

    thx = acoustic_gate_report.get("thx02_verdict")
    if thx is None:
        thx = acoustic_gate_report.get("thx02")
    thx_passed = True
    thx_comparable = True
    if isinstance(thx, Mapping):
        status = str(thx.get("status", "unavailable")).strip().lower()
        comparable = bool(thx.get("comparable", False)) and (status == "ok")
        thx_comparable = comparable
        if not comparable:
            thx_passed = False
            thx_reasons = [str(x) for x in (thx.get("reasons") or []) if str(x).strip()]
            if thx_reasons:
                failures.extend(f"acoustic_thx02: {r}" for r in thx_reasons)
            else:
                failures.append(f"acoustic_thx02: judge non-comparable (status={status!r})")
        elif not bool(thx.get("passed", False)):
            thx_passed = False
            thx_reasons = [str(x) for x in (thx.get("reasons") or []) if str(x).strip()]
            if thx_reasons:
                failures.extend(f"acoustic_thx02: {r}" for r in thx_reasons)
            else:
                failures.append("acoustic_thx02: authoritative THX-02 verdict passed=False")

    if not isinstance(dsp, Mapping) and not isinstance(thx, Mapping):
        top_comparable = bool(acoustic_gate_report.get("comparable", False))
        top_passed = bool(acoustic_gate_report.get("passed", False)) and top_comparable
        thx_comparable = top_comparable
        thx_passed = top_passed
        dsp_passed = top_passed
        if not top_passed:
            top_errs = [str(x) for x in (acoustic_gate_report.get("failures") or []) if str(x).strip()]
            if top_errs:
                failures.extend(top_errs)
            else:
                failures.append("acoustic_gate: unavailable or non-comparable acoustic gate report")
    else:
        if acoustic_gate_report.get("comparable") is False and thx_comparable:
            thx_comparable = False
            thx_passed = False
            top_errs = [str(x) for x in (acoustic_gate_report.get("failures") or []) if str(x).strip()]
            if top_errs:
                failures.extend(e for e in top_errs if e not in failures)
            else:
                failures.append("acoustic_gate: report marked comparable=False")
        if acoustic_gate_report.get("passed") is False and dsp_passed and thx_passed:
            thx_passed = False
            top_errs = [str(x) for x in (acoustic_gate_report.get("failures") or []) if str(x).strip()]
            if top_errs:
                failures.extend(e for e in top_errs if e not in failures)
            else:
                failures.append("acoustic_gate: report marked passed=False")

    return {
        "evaluated": True,
        "passed": dsp_passed and thx_passed and thx_comparable,
        "dsp_passed": dsp_passed,
        "thx02_passed": thx_passed,
        "thx02_comparable": thx_comparable,
        "failures": failures,
    }


def evaluate_pareto_promotion(
    champ_blind: Mapping[str, Any],
    cand_blind: Mapping[str, Any],
    champ_canary: Mapping[str, Any],
    cand_canary: Mapping[str, Any],
    *,
    mode: str = "full",
    historical_baselines: Optional[Sequence[Mapping[str, Any]]] = None,
    thresholds: ParetoThresholds = DEFAULT_PARETO_THRESHOLDS,
    acoustic_gate_report: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Zero-Regression Pareto promotion gate (pure in-memory function, deterministic & zero I/O).

    Three-state decision contract (anti-Goodhart):
      - `PROMOTED`: only for non-weight engineering modes (`gates-only`, `harness-only`)
        when all automated gates pass.
      - `PENDING_HUMAN_SIGNOFF`: for weight-changing modes (`full`, `backbone-only`, or
        any mode outside `AUTO_PROMOTABLE_MODES`) when all automated gates pass; callers
        MUST NOT overwrite `champion.json` or delete old champion weights before human signoff.
      - `ROLLED_BACK`: whenever any hard guardrail, zero-regression, historical baseline,
        acoustic DSP/`THX-02`, comparability, or strict Pareto gain check fails.
    """
    c_e01 = champ_blind["e01_e10"]
    c_aux = champ_blind["aux"]
    n_e01 = cand_blind["e01_e10"]
    n_aux = cand_blind["aux"]

    _validate_paired_eval_metadata(c_e01, c_aux, n_e01, n_aux, champ_canary, cand_canary)

    hard_failures = check_hard_guardrails(n_e01, n_aux, c_e01, thresholds=thresholds)
    reg_failures = check_zero_regression(c_e01, c_aux, n_e01, n_aux, thresholds=thresholds)
    hist_failures = check_historical_regression(cand_blind, historical_baselines, thresholds=thresholds)
    acoustic_res = check_acoustic_gate(acoustic_gate_report)
    acoustic_failures = acoustic_res["failures"]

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

    semantic_score_comparable, judge_drift_warnings = evaluate_judge_comparability(champ_canary, cand_canary)

    champ_obj_canary = round(
        0.58 * champ_can_timing + 0.42 * max(0.0, 1.0 - float(champ_canary.get("align_cer_mean", 0.35))),
        4,
    )
    cand_obj_canary = round(
        0.58 * cand_can_timing + 0.42 * max(0.0, 1.0 - float(cand_canary.get("align_cer_mean", 0.35))),
        4,
    )
    delta_canary_objective = round(cand_obj_canary - champ_obj_canary, 4)

    gain = thresholds.min_strict_composite_gain
    drop = thresholds.max_cross_suite_drop
    if semantic_score_comparable:
        strict_improved = (
            (delta_canary >= gain and delta_blind >= -drop)
            or (delta_blind >= gain and delta_canary >= -drop)
            or (
                mode == "gates-only"
                and delta_canary_timing >= thresholds.min_gates_only_timing_gain
                and cand_early <= champ_early
                and delta_blind >= -drop
                and delta_canary >= -thresholds.max_gates_only_canary_jitter
            )
        )
    else:
        strict_improved = (
            (delta_blind >= gain and delta_canary_objective >= -drop)
            or (
                mode == "gates-only"
                and delta_canary_timing >= thresholds.min_gates_only_timing_gain
                and cand_early <= champ_early
                and delta_blind >= -drop
                and delta_canary_objective >= -drop
            )
        )

    hard_ok = len(hard_failures) == 0
    hist_ok = len(hist_failures) == 0
    reg_ok = (len(reg_failures) == 0) and hist_ok
    acoustic_ok = bool(acoustic_res["passed"]) and bool(acoustic_res["thx02_comparable"])
    auto_gates_passed = hard_ok and reg_ok and acoustic_ok and strict_improved

    # Anti-Goodhart iron law (ADR-0009 & ADR-0020): DSP + THX-02 may auto-reject bad
    # candidates and auto-close non-weight engineering loops (`gates-only`, `harness-only`),
    # but backbone/acoustic weight swaps (`full`, `backbone-only`) MUST enter
    # `PENDING_HUMAN_SIGNOFF` and NEVER auto-promote via LLM/multimodal judges.
    is_weight_change_mode = (str(mode) in WEIGHT_CHANGE_MODES) or (str(mode) not in AUTO_PROMOTABLE_MODES)
    if not auto_gates_passed:
        decision = DECISION_ROLLED_BACK
    elif is_weight_change_mode:
        decision = DECISION_PENDING_HUMAN_SIGNOFF
    else:
        decision = DECISION_PROMOTED

    requires_human_blind_signoff = decision == DECISION_PENDING_HUMAN_SIGNOFF
    human_signoff_reason: Optional[str] = (
        f"Anti-Goodhart guardrail: mode='{mode}' modifies acoustic/backbone weights; "
        "automated DSP + THX-02 gate passed, but final champion swap requires "
        "8-10 item (~2 min) human A/B blind signoff."
        if requires_human_blind_signoff
        else None
    )

    reasons: List[str] = []
    if judge_drift_warnings:
        reasons.extend(judge_drift_warnings)
    if decision == DECISION_PROMOTED:
        reasons.append(
            f"PROMOTED ({mode}): All hard guardrails & zero-regression checks passed; "
            f"canary_timing {champ_can_timing:.4f}->{cand_can_timing:.4f} ({delta_canary_timing:+.4f}, "
            f"early_onset {champ_early}->{cand_early}), "
            f"canary_composite {champ_can_comp:.4f}->{cand_can_comp:.4f} ({delta_canary:+.4f}), "
            f"blind_composite {champ_blind_comp:.4f}->{cand_blind_comp:.4f} ({delta_blind:+.4f})."
        )
    elif decision == DECISION_PENDING_HUMAN_SIGNOFF:
        reasons.append(
            f"PENDING_HUMAN_SIGNOFF ({mode}): All automated hard guardrails, zero-regression, "
            f"and acoustic checks passed; canary_timing {champ_can_timing:.4f}->{cand_can_timing:.4f} "
            f"({delta_canary_timing:+.4f}, early_onset {champ_early}->{cand_early}), "
            f"canary_composite {champ_can_comp:.4f}->{cand_can_comp:.4f} ({delta_canary:+.4f}), "
            f"blind_composite {champ_blind_comp:.4f}->{cand_blind_comp:.4f} ({delta_blind:+.4f})."
        )
        if human_signoff_reason:
            reasons.append(human_signoff_reason)
    else:
        reasons.extend(hard_failures)
        reasons.extend(reg_failures)
        reasons.extend(hist_failures)
        reasons.extend(acoustic_failures)
        if hard_ok and reg_ok and acoustic_ok and not strict_improved:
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
                    f"(need >= +{gain:.3f} on canary/blind, or >= +{thresholds.min_gates_only_timing_gain:.3f} "
                    "canary timing in gates-only without regression)."
                )

    return {
        "decision": decision,
        "mode": mode,
        "hard_guardrails_passed": hard_ok,
        "zero_regression_passed": reg_ok,
        "historical_regression_passed": hist_ok,
        "acoustic_gate_evaluated": bool(acoustic_res["evaluated"]),
        "acoustic_gate_passed": acoustic_ok,
        "acoustic_gate_comparable": bool(acoustic_res["thx02_comparable"]),
        "strict_improvement_passed": strict_improved,
        "requires_human_blind_signoff": requires_human_blind_signoff,
        "human_signoff_reason": human_signoff_reason,
        "semantic_score_comparable": semantic_score_comparable,
        "judge_drift_warnings": judge_drift_warnings,
        "dominant_judge_backend": {
            "champion": champ_canary.get("dominant_judge_backend"),
            "candidate": cand_canary.get("dominant_judge_backend"),
        },
        "reasons": reasons,
        "paired_eval_seeds": {
            "champ_canary": champ_canary.get("eval_seed"),
            "cand_canary": cand_canary.get("eval_seed"),
            "champ_canary_seeds": champ_canary.get("eval_seeds"),
            "cand_canary_seeds": cand_canary.get("eval_seeds"),
            "champ_e01": c_e01.get("eval_seed"),
            "cand_e01": n_e01.get("eval_seed"),
            "champ_aux_seeds": c_aux.get("eval_seeds"),
            "cand_aux_seeds": n_aux.get("eval_seeds"),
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
