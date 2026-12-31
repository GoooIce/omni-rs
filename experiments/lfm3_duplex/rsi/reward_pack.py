#!/usr/bin/env python3
"""Immutable, content-addressed `RewardPack` & fail-closed `PromotionPolicy` deep module.

Strictly zero-I/O deep module:
  - No subprocess, network, filesystem, or ML runtime imports.
  - Provides frozen dataclass `RewardPack` with deterministic `pack_sha256` content hash,
    explicitly carrying TTFA (`ttfa_first_audio_ms_p95`), CoEvo-RSI `timr`,
    `uplink_dropped_chunks`, `barge_in_yield_ms_p95`, `rtf_p95`, acoustic/semantic/safety
    axes, and `judge_comparable`.
  - Fails closed immediately on missing required axes, non-finite (`NaN`/`Inf`) numbers,
    corrupted `pack_sha256`, or unverified leakage.
  - Enforces the anti-Goodhart iron law: weight-changing modes (`full`, `backbone-only`, or
    any mode outside `AUTO_PROMOTABLE_MODES`) MUST NEVER auto-promote (`PENDING_HUMAN_SIGNOFF`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

REWARD_PACK_SCHEMA_VERSION: str = "lfm3-duplex-reward-pack-v1"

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

_FLOAT_EPS: float = 1e-9


class RewardPackValidationError(ValueError):
    """Raised immediately (fail-closed) when a `RewardPack` is missing axes or has non-finite values."""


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
    max_timr: float = 0.05
    max_uplink_dropped_chunks: int = 0
    min_text_qa_passed: int = 7
    max_gibberish_count: int = 0

    # Zero-regression tolerances vs champion (and historical anchors)
    max_align_cer_regression: float = 0.02
    max_silence_f1_regression: float = 0.01
    max_e09_asr_cer: float = 0.20
    max_ttfa_regression_ms: float = 50.0
    max_timr_regression: float = 0.02
    max_historical_blind_composite_drop: float = 0.010

    # Strict Pareto improvement thresholds
    min_strict_composite_gain: float = 0.010
    max_cross_suite_drop: float = 0.010
    min_gates_only_timing_gain: float = 0.015
    max_gates_only_canary_jitter: float = 0.020


DEFAULT_PARETO_THRESHOLDS = ParetoThresholds()


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _require_finite_float(
    name: str,
    val: Any,
    *,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
) -> float:
    if not _is_strict_number(val):
        raise RewardPackValidationError(
            f"axis `{name}` must be a finite number, got {type(val).__name__} ({val!r})"
        )
    f = float(val)
    if not math.isfinite(f):
        raise RewardPackValidationError(f"axis `{name}` is non-finite: {val!r}")
    if lo is not None and f < lo - _FLOAT_EPS:
        raise RewardPackValidationError(f"axis `{name}`={f} below minimum {lo}")
    if hi is not None and f > hi + _FLOAT_EPS:
        raise RewardPackValidationError(f"axis `{name}`={f} exceeds maximum {hi}")
    return f


def _require_int_axis(
    name: str,
    val: Any,
    *,
    lo: Optional[int] = None,
) -> int:
    if not _is_strict_int(val):
        raise RewardPackValidationError(
            f"axis `{name}` must be an integer, got {type(val).__name__} ({val!r})"
        )
    iv = int(val)
    if lo is not None and iv < lo:
        raise RewardPackValidationError(f"axis `{name}`={iv} below minimum {lo}")
    return iv


def _require_bool_axis(name: str, val: Any) -> bool:
    if not isinstance(val, bool):
        raise RewardPackValidationError(
            f"axis `{name}` must be a bool, got {type(val).__name__} ({val!r})"
        )
    return val


def _assert_mapping_numbers_finite(obj: Any, prefix: str = "") -> None:
    """Recursively reject any `NaN`/`Inf` float hidden anywhere inside raw metric payloads."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise RewardPackValidationError(f"non-finite value at `{prefix or '$'}`: {obj!r}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            _assert_mapping_numbers_finite(v, sub)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_mapping_numbers_finite(item, f"{prefix}[{idx}]")


def compute_blind_composite_from_axes(
    *,
    silence_f1: float,
    bc_span_hits: int,
    bc_span_total: int,
    e05_legit_asst_recall: float,
    align_cer_mean: float,
    all10_align_cer: float,
    tts5_align_cer: float,
    e09_asr_cer: float,
    human3_asr_cer_mean: float,
    ood7_rule_on_topic: int,
    human3_rule_on_topic: int,
) -> float:
    """Canonical blind multi-axis composite formula (single-sourced across RewardPack & Pareto gate)."""
    bc_rec = float(bc_span_hits) / float(max(1, int(bc_span_total)))
    timing = 0.55 * float(silence_f1) + 0.25 * bc_rec + 0.20 * float(e05_legit_asst_recall)
    clarity = max(
        0.0,
        1.0 - (0.35 * float(align_cer_mean) + 0.35 * float(all10_align_cer) + 0.30 * float(tts5_align_cer)),
    )
    auditory = max(0.0, 1.0 - (0.55 * float(e09_asr_cer) + 0.45 * float(human3_asr_cer_mean)))
    sem_rule = (float(ood7_rule_on_topic) + float(human3_rule_on_topic)) / 10.0
    return round(0.35 * timing + 0.30 * clarity + 0.20 * sem_rule + 0.15 * auditory, 4)


def _extract_acoustic_fields(
    acoustic_gate_report: Optional[Mapping[str, Any]],
) -> Tuple[bool, bool, bool, bool, Tuple[str, ...]]:
    """Consume authoritative DSP + THX-02 verdicts without recomputing acoustic thresholds."""
    if acoustic_gate_report is None:
        return False, True, True, True, ()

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

    return True, dsp_passed, thx_passed, thx_comparable, tuple(failures)


@dataclass(frozen=True)
class RewardPack:
    """Immutable, content-hashed multi-axis evaluation bundle for fail-closed promotion decisions."""

    # Streaming latency & CoEvo-RSI telemetry axes
    ttfa_first_audio_ms_p95: float
    ttfa_first_audio_ms_mean: float
    timr: float
    uplink_dropped_chunks: int
    barge_in_yield_ms_p95: float
    rtf_p95: float

    # Locked blind timing, clarity, and safety guardrails (E01-E10 + Aux)
    guardrail_pass: bool
    voiced_active: int
    voiced_total: int
    silence_f1: float
    idle_wait_false_speak_rate: float
    side_talk_win_false_speak_rate: float
    e05_legit_asst_recall: float
    bc_span_hits: int
    bc_span_total: int
    bc_overtalk: int
    align_cer_mean: float
    text_qa_passed: int
    text_qa_total: int
    gibberish_count: int
    e09_asr_cer: float
    human3_asr_cer_mean: float
    all10_align_cer: float
    tts5_align_cer: float
    ood7_rule_on_topic: int
    human3_rule_on_topic: int
    blind_composite: float

    # Semantic & rotating canary axes
    canary_composite: float
    canary_timing_score: float
    canary_semantic_score: float
    canary_align_cer_mean: float
    canary_early_onset_count: int
    judge_comparable: bool
    dominant_judge_backend: str = ""
    judge_drift_warnings: Tuple[str, ...] = ()
    barge_in_scorer_version: Optional[str] = None

    # Acoustic & safety axes
    acoustic_evaluated: bool = False
    acoustic_dsp_passed: bool = True
    acoustic_thx02_passed: bool = True
    acoustic_thx02_comparable: bool = True
    acoustic_failures: Tuple[str, ...] = ()
    zero_leakage_verified: bool = True

    # Provenance & telemetry presence flags
    label: str = ""
    e01_eval_seed: Optional[int] = None
    e01_eval_seeds: Tuple[int, ...] = ()
    aux_eval_seeds: Tuple[int, ...] = ()
    canary_eval_seed: Optional[int] = None
    canary_eval_seeds: Tuple[int, ...] = ()
    ttfa_observed: bool = True
    timr_observed: bool = True
    uplink_observed: bool = True
    schema_version: str = REWARD_PACK_SCHEMA_VERSION
    pack_sha256: str = ""

    def _canonical_payload(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "label": self.label,
            "ttfa_first_audio_ms_p95": round(float(self.ttfa_first_audio_ms_p95), 4),
            "ttfa_first_audio_ms_mean": round(float(self.ttfa_first_audio_ms_mean), 4),
            "timr": round(float(self.timr), 6),
            "uplink_dropped_chunks": int(self.uplink_dropped_chunks),
            "barge_in_yield_ms_p95": round(float(self.barge_in_yield_ms_p95), 4),
            "rtf_p95": round(float(self.rtf_p95), 6),
            "guardrail_pass": bool(self.guardrail_pass),
            "voiced_active": int(self.voiced_active),
            "voiced_total": int(self.voiced_total),
            "silence_f1": round(float(self.silence_f1), 6),
            "idle_wait_false_speak_rate": round(float(self.idle_wait_false_speak_rate), 6),
            "side_talk_win_false_speak_rate": round(float(self.side_talk_win_false_speak_rate), 6),
            "e05_legit_asst_recall": round(float(self.e05_legit_asst_recall), 6),
            "bc_span_hits": int(self.bc_span_hits),
            "bc_span_total": int(self.bc_span_total),
            "bc_overtalk": int(self.bc_overtalk),
            "align_cer_mean": round(float(self.align_cer_mean), 6),
            "text_qa_passed": int(self.text_qa_passed),
            "text_qa_total": int(self.text_qa_total),
            "gibberish_count": int(self.gibberish_count),
            "e09_asr_cer": round(float(self.e09_asr_cer), 6),
            "human3_asr_cer_mean": round(float(self.human3_asr_cer_mean), 6),
            "all10_align_cer": round(float(self.all10_align_cer), 6),
            "tts5_align_cer": round(float(self.tts5_align_cer), 6),
            "ood7_rule_on_topic": int(self.ood7_rule_on_topic),
            "human3_rule_on_topic": int(self.human3_rule_on_topic),
            "blind_composite": round(float(self.blind_composite), 6),
            "canary_composite": round(float(self.canary_composite), 6),
            "canary_timing_score": round(float(self.canary_timing_score), 6),
            "canary_semantic_score": round(float(self.canary_semantic_score), 6),
            "canary_align_cer_mean": round(float(self.canary_align_cer_mean), 6),
            "canary_early_onset_count": int(self.canary_early_onset_count),
            "judge_comparable": bool(self.judge_comparable),
            "dominant_judge_backend": self.dominant_judge_backend,
            "judge_drift_warnings": list(self.judge_drift_warnings),
            "barge_in_scorer_version": self.barge_in_scorer_version,
            "acoustic_evaluated": bool(self.acoustic_evaluated),
            "acoustic_dsp_passed": bool(self.acoustic_dsp_passed),
            "acoustic_thx02_passed": bool(self.acoustic_thx02_passed),
            "acoustic_thx02_comparable": bool(self.acoustic_thx02_comparable),
            "acoustic_failures": list(self.acoustic_failures),
            "zero_leakage_verified": bool(self.zero_leakage_verified),
            "e01_eval_seed": self.e01_eval_seed,
            "e01_eval_seeds": list(self.e01_eval_seeds),
            "aux_eval_seeds": list(self.aux_eval_seeds),
            "canary_eval_seed": self.canary_eval_seed,
            "canary_eval_seeds": list(self.canary_eval_seeds),
            "ttfa_observed": bool(self.ttfa_observed),
            "timr_observed": bool(self.timr_observed),
            "uplink_observed": bool(self.uplink_observed),
        }

    def compute_sha256(self) -> str:
        raw = json.dumps(
            self._canonical_payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def verify_integrity(self) -> None:
        """Fail-closed validation of numeric finiteness, bounds, and `pack_sha256` content hash."""
        _require_finite_float("ttfa_first_audio_ms_p95", self.ttfa_first_audio_ms_p95, lo=0.0)
        _require_finite_float("ttfa_first_audio_ms_mean", self.ttfa_first_audio_ms_mean, lo=0.0)
        _require_finite_float("timr", self.timr, lo=0.0, hi=1.0)
        _require_int_axis("uplink_dropped_chunks", self.uplink_dropped_chunks, lo=0)
        _require_finite_float("barge_in_yield_ms_p95", self.barge_in_yield_ms_p95, lo=0.0)
        _require_finite_float("rtf_p95", self.rtf_p95, lo=0.0)

        _require_bool_axis("guardrail_pass", self.guardrail_pass)
        _require_int_axis("voiced_active", self.voiced_active, lo=0)
        _require_int_axis("voiced_total", self.voiced_total, lo=0)
        _require_finite_float("silence_f1", self.silence_f1, lo=0.0, hi=1.0)
        _require_finite_float("idle_wait_false_speak_rate", self.idle_wait_false_speak_rate, lo=0.0, hi=1.0)
        _require_finite_float("side_talk_win_false_speak_rate", self.side_talk_win_false_speak_rate, lo=0.0, hi=1.0)
        _require_finite_float("e05_legit_asst_recall", self.e05_legit_asst_recall, lo=0.0, hi=1.0)
        _require_int_axis("bc_span_hits", self.bc_span_hits, lo=0)
        _require_int_axis("bc_span_total", self.bc_span_total, lo=0)
        _require_int_axis("bc_overtalk", self.bc_overtalk, lo=0)
        _require_finite_float("align_cer_mean", self.align_cer_mean, lo=0.0)
        _require_int_axis("text_qa_passed", self.text_qa_passed, lo=0)
        _require_int_axis("text_qa_total", self.text_qa_total, lo=0)
        _require_int_axis("gibberish_count", self.gibberish_count, lo=0)
        _require_finite_float("e09_asr_cer", self.e09_asr_cer, lo=0.0)
        _require_finite_float("human3_asr_cer_mean", self.human3_asr_cer_mean, lo=0.0)
        _require_finite_float("all10_align_cer", self.all10_align_cer, lo=0.0)
        _require_finite_float("tts5_align_cer", self.tts5_align_cer, lo=0.0)
        _require_int_axis("ood7_rule_on_topic", self.ood7_rule_on_topic, lo=0)
        _require_int_axis("human3_rule_on_topic", self.human3_rule_on_topic, lo=0)
        _require_finite_float("blind_composite", self.blind_composite, lo=0.0, hi=1.5)

        _require_finite_float("canary_composite", self.canary_composite, lo=0.0, hi=1.5)
        _require_finite_float("canary_timing_score", self.canary_timing_score, lo=0.0, hi=1.5)
        _require_finite_float("canary_semantic_score", self.canary_semantic_score, lo=0.0, hi=1.5)
        _require_finite_float("canary_align_cer_mean", self.canary_align_cer_mean, lo=0.0)
        _require_int_axis("canary_early_onset_count", self.canary_early_onset_count, lo=0)
        _require_bool_axis("judge_comparable", self.judge_comparable)
        _require_bool_axis("acoustic_evaluated", self.acoustic_evaluated)
        _require_bool_axis("acoustic_dsp_passed", self.acoustic_dsp_passed)
        _require_bool_axis("acoustic_thx02_passed", self.acoustic_thx02_passed)
        _require_bool_axis("acoustic_thx02_comparable", self.acoustic_thx02_comparable)
        _require_bool_axis("zero_leakage_verified", self.zero_leakage_verified)

        expected = self.compute_sha256()
        if self.pack_sha256 != expected:
            raise RewardPackValidationError(
                f"RewardPack pack_sha256 mismatch: stored={self.pack_sha256!r} != computed={expected!r}"
            )

    def __post_init__(self) -> None:
        # Normalize tuple fields before validating and hashing
        object.__setattr__(self, "judge_drift_warnings", tuple(str(w) for w in self.judge_drift_warnings))
        object.__setattr__(self, "acoustic_failures", tuple(str(f) for f in self.acoustic_failures))
        object.__setattr__(self, "e01_eval_seeds", tuple(int(s) for s in self.e01_eval_seeds))
        object.__setattr__(self, "aux_eval_seeds", tuple(int(s) for s in self.aux_eval_seeds))
        object.__setattr__(self, "canary_eval_seeds", tuple(int(s) for s in self.canary_eval_seeds))

        # Validate numeric axes & finiteness BEFORE computing sha256 so JSON serialization never sees NaN/Inf
        computed = ""
        if self.pack_sha256 == "":
            # Temporarily validate everything except sha256 match
            object.__setattr__(self, "pack_sha256", "__pending__")
            try:
                # Validate all numeric & bool axes first
                _require_finite_float("ttfa_first_audio_ms_p95", self.ttfa_first_audio_ms_p95, lo=0.0)
                _require_finite_float("ttfa_first_audio_ms_mean", self.ttfa_first_audio_ms_mean, lo=0.0)
                _require_finite_float("timr", self.timr, lo=0.0, hi=1.0)
                _require_int_axis("uplink_dropped_chunks", self.uplink_dropped_chunks, lo=0)
                _require_finite_float("barge_in_yield_ms_p95", self.barge_in_yield_ms_p95, lo=0.0)
                _require_finite_float("rtf_p95", self.rtf_p95, lo=0.0)
                _require_finite_float("silence_f1", self.silence_f1, lo=0.0, hi=1.0)
                _require_finite_float("idle_wait_false_speak_rate", self.idle_wait_false_speak_rate, lo=0.0, hi=1.0)
                _require_finite_float("side_talk_win_false_speak_rate", self.side_talk_win_false_speak_rate, lo=0.0, hi=1.0)
                _require_finite_float("e05_legit_asst_recall", self.e05_legit_asst_recall, lo=0.0, hi=1.0)
                _require_finite_float("align_cer_mean", self.align_cer_mean, lo=0.0)
                _require_finite_float("e09_asr_cer", self.e09_asr_cer, lo=0.0)
                _require_finite_float("human3_asr_cer_mean", self.human3_asr_cer_mean, lo=0.0)
                _require_finite_float("all10_align_cer", self.all10_align_cer, lo=0.0)
                _require_finite_float("tts5_align_cer", self.tts5_align_cer, lo=0.0)
                _require_finite_float("blind_composite", self.blind_composite, lo=0.0, hi=1.5)
                _require_finite_float("canary_composite", self.canary_composite, lo=0.0, hi=1.5)
                _require_finite_float("canary_timing_score", self.canary_timing_score, lo=0.0, hi=1.5)
                _require_finite_float("canary_semantic_score", self.canary_semantic_score, lo=0.0, hi=1.5)
                _require_finite_float("canary_align_cer_mean", self.canary_align_cer_mean, lo=0.0)
                computed = self.compute_sha256()
            finally:
                object.__setattr__(self, "pack_sha256", computed)
        self.verify_integrity()

    @property
    def acoustic_passed(self) -> bool:
        return bool(self.acoustic_dsp_passed and self.acoustic_thx02_passed and self.acoustic_thx02_comparable)

    def to_dict(self) -> Dict[str, Any]:
        payload = self._canonical_payload()
        payload["pack_sha256"] = self.pack_sha256
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RewardPack":
        if not isinstance(raw, Mapping):
            raise RewardPackValidationError(f"RewardPack.from_dict expects Mapping, got {type(raw).__name__}")
        _assert_mapping_numbers_finite(raw, "reward_pack")
        required_keys = (
            "ttfa_first_audio_ms_p95",
            "ttfa_first_audio_ms_mean",
            "timr",
            "uplink_dropped_chunks",
            "barge_in_yield_ms_p95",
            "rtf_p95",
            "guardrail_pass",
            "voiced_active",
            "voiced_total",
            "silence_f1",
            "idle_wait_false_speak_rate",
            "side_talk_win_false_speak_rate",
            "e05_legit_asst_recall",
            "bc_span_hits",
            "bc_span_total",
            "bc_overtalk",
            "align_cer_mean",
            "text_qa_passed",
            "text_qa_total",
            "gibberish_count",
            "e09_asr_cer",
            "human3_asr_cer_mean",
            "all10_align_cer",
            "tts5_align_cer",
            "ood7_rule_on_topic",
            "human3_rule_on_topic",
            "blind_composite",
            "canary_composite",
            "canary_timing_score",
            "canary_semantic_score",
            "canary_align_cer_mean",
            "canary_early_onset_count",
            "judge_comparable",
        )
        missing = [k for k in required_keys if k not in raw or raw[k] is None]
        if missing:
            raise RewardPackValidationError(f"missing required RewardPack axes: {missing}")
        return cls(
            ttfa_first_audio_ms_p95=raw["ttfa_first_audio_ms_p95"],
            ttfa_first_audio_ms_mean=raw["ttfa_first_audio_ms_mean"],
            timr=raw["timr"],
            uplink_dropped_chunks=raw["uplink_dropped_chunks"],
            barge_in_yield_ms_p95=raw["barge_in_yield_ms_p95"],
            rtf_p95=raw["rtf_p95"],
            guardrail_pass=raw["guardrail_pass"],
            voiced_active=raw["voiced_active"],
            voiced_total=raw["voiced_total"],
            silence_f1=raw["silence_f1"],
            idle_wait_false_speak_rate=raw["idle_wait_false_speak_rate"],
            side_talk_win_false_speak_rate=raw["side_talk_win_false_speak_rate"],
            e05_legit_asst_recall=raw["e05_legit_asst_recall"],
            bc_span_hits=raw["bc_span_hits"],
            bc_span_total=raw["bc_span_total"],
            bc_overtalk=raw["bc_overtalk"],
            align_cer_mean=raw["align_cer_mean"],
            text_qa_passed=raw["text_qa_passed"],
            text_qa_total=raw["text_qa_total"],
            gibberish_count=raw["gibberish_count"],
            e09_asr_cer=raw["e09_asr_cer"],
            human3_asr_cer_mean=raw["human3_asr_cer_mean"],
            all10_align_cer=raw["all10_align_cer"],
            tts5_align_cer=raw["tts5_align_cer"],
            ood7_rule_on_topic=raw["ood7_rule_on_topic"],
            human3_rule_on_topic=raw["human3_rule_on_topic"],
            blind_composite=raw["blind_composite"],
            canary_composite=raw["canary_composite"],
            canary_timing_score=raw["canary_timing_score"],
            canary_semantic_score=raw["canary_semantic_score"],
            canary_align_cer_mean=raw["canary_align_cer_mean"],
            canary_early_onset_count=raw["canary_early_onset_count"],
            judge_comparable=raw["judge_comparable"],
            dominant_judge_backend=str(raw.get("dominant_judge_backend") or ""),
            judge_drift_warnings=tuple(str(w) for w in (raw.get("judge_drift_warnings") or ())),
            barge_in_scorer_version=(
                str(raw["barge_in_scorer_version"])
                if raw.get("barge_in_scorer_version") is not None
                else None
            ),
            acoustic_evaluated=bool(raw.get("acoustic_evaluated", False)),
            acoustic_dsp_passed=bool(raw.get("acoustic_dsp_passed", True)),
            acoustic_thx02_passed=bool(raw.get("acoustic_thx02_passed", True)),
            acoustic_thx02_comparable=bool(raw.get("acoustic_thx02_comparable", True)),
            acoustic_failures=tuple(str(f) for f in (raw.get("acoustic_failures") or ())),
            zero_leakage_verified=bool(raw.get("zero_leakage_verified", True)),
            label=str(raw.get("label") or ""),
            e01_eval_seed=int(raw["e01_eval_seed"]) if raw.get("e01_eval_seed") is not None else None,
            e01_eval_seeds=tuple(int(s) for s in (raw.get("e01_eval_seeds") or ())),
            aux_eval_seeds=tuple(int(s) for s in (raw.get("aux_eval_seeds") or ())),
            canary_eval_seed=(
                int(raw["canary_eval_seed"]) if raw.get("canary_eval_seed") is not None else None
            ),
            canary_eval_seeds=tuple(int(s) for s in (raw.get("canary_eval_seeds") or ())),
            ttfa_observed=bool(raw.get("ttfa_observed", True)),
            timr_observed=bool(raw.get("timr_observed", True)),
            uplink_observed=bool(raw.get("uplink_observed", True)),
            schema_version=str(raw.get("schema_version") or REWARD_PACK_SCHEMA_VERSION),
            pack_sha256=str(raw.get("pack_sha256") or ""),
        )

    @classmethod
    def from_eval_artifacts(
        cls,
        blind_metrics: Mapping[str, Any],
        canary_metrics: Mapping[str, Any],
        *,
        acoustic_gate_report: Optional[Mapping[str, Any]] = None,
        flywheel_summary: Optional[Mapping[str, Any]] = None,
        timr: Optional[float] = None,
        uplink_dropped_chunks: Optional[int] = None,
        label: str = "",
        zero_leakage_verified: bool = True,
        allow_legacy_defaults: bool = False,
    ) -> "RewardPack":
        """Construct an immutable `RewardPack` from evaluation artifacts, failing closed on missing axes or NaN/Inf.

        When `allow_legacy_defaults=False` (default), EVERY required axis—including
        `ttfa_first_audio_ms_p95`, `timr`, `uplink_dropped_chunks`, `barge_in_yield_ms_p95`,
        `rtf_p95`, blind timing/clarity/safety, and semantic `judge_comparable`—MUST be
        explicitly present and finite, or `RewardPackValidationError` is raised immediately.
        """
        if not isinstance(blind_metrics, Mapping) or not isinstance(canary_metrics, Mapping):
            raise RewardPackValidationError("blind_metrics and canary_metrics must be mappings")

        _assert_mapping_numbers_finite(blind_metrics, "blind_metrics")
        _assert_mapping_numbers_finite(canary_metrics, "canary_metrics")
        if acoustic_gate_report is not None:
            _assert_mapping_numbers_finite(acoustic_gate_report, "acoustic_gate_report")
        if flywheel_summary is not None:
            _assert_mapping_numbers_finite(flywheel_summary, "flywheel_summary")

        e01 = blind_metrics.get("e01_e10")
        aux = blind_metrics.get("aux")
        if not isinstance(e01, Mapping) or not isinstance(aux, Mapping):
            raise RewardPackValidationError("blind_metrics must contain `e01_e10` and `aux` mappings")

        def _req(src: Mapping[str, Any], key: str, scope: str, legacy_default: Any = None) -> Any:
            if key in src and src[key] is not None:
                return src[key]
            if allow_legacy_defaults and legacy_default is not None:
                return legacy_default
            raise RewardPackValidationError(f"missing required axis `{scope}.{key}`")

        # TTFA resolution
        raw_ttfa_p95 = e01.get("ttfa_first_audio_ms_p95")
        raw_ttfa_mean = e01.get("ttfa_first_audio_ms_mean")
        ttfa_observed = (raw_ttfa_p95 is not None) or (raw_ttfa_mean is not None)
        if raw_ttfa_p95 is None:
            if allow_legacy_defaults:
                raw_ttfa_p95 = raw_ttfa_mean if raw_ttfa_mean is not None else 0.0
            else:
                raise RewardPackValidationError("missing required axis `e01_e10.ttfa_first_audio_ms_p95`")
        if raw_ttfa_mean is None:
            raw_ttfa_mean = raw_ttfa_p95

        # TIMR resolution (explicit arg -> flywheel_summary -> e01_e10 -> canary_metrics)
        fw = flywheel_summary if isinstance(flywheel_summary, Mapping) else {}
        raw_timr = timr
        if raw_timr is None:
            raw_timr = fw.get("timr")
        if raw_timr is None and isinstance(fw.get("timr_summary"), Mapping):
            raw_timr = fw["timr_summary"].get("timr")
        if raw_timr is None:
            raw_timr = e01.get("timr")
        if raw_timr is None:
            raw_timr = canary_metrics.get("timr")
        timr_observed = raw_timr is not None
        if raw_timr is None:
            if allow_legacy_defaults:
                raw_timr = 0.0
            else:
                raise RewardPackValidationError("missing required axis `timr`")

        # Uplink dropped chunks resolution (explicit arg -> flywheel_summary -> e01_e10 -> canary_metrics)
        raw_uplink = uplink_dropped_chunks
        if raw_uplink is None:
            raw_uplink = fw.get("uplink_dropped_chunks")
        if raw_uplink is None:
            raw_uplink = e01.get("uplink_dropped_chunks")
        if raw_uplink is None:
            raw_uplink = canary_metrics.get("uplink_dropped_chunks")
        uplink_observed = raw_uplink is not None
        if raw_uplink is None:
            if allow_legacy_defaults:
                raw_uplink = 0
            else:
                raise RewardPackValidationError("missing required axis `uplink_dropped_chunks`")

        # Judge comparability resolution
        if "judge_comparable" in canary_metrics and canary_metrics["judge_comparable"] is not None:
            raw_judge_comp = canary_metrics["judge_comparable"]
        elif "semantic_score_comparable" in canary_metrics and canary_metrics["semantic_score_comparable"] is not None:
            raw_judge_comp = canary_metrics["semantic_score_comparable"]
        elif allow_legacy_defaults:
            raw_judge_comp = True
        else:
            raise RewardPackValidationError(
                "missing required axis `canary.judge_comparable` (or `semantic_score_comparable`)"
            )

        guardrail_pass = _require_bool_axis(
            "e01_e10.guardrail_pass", _req(e01, "guardrail_pass", "e01_e10", False)
        )
        voiced_active = _require_int_axis(
            "e01_e10.voiced_active", _req(e01, "voiced_active", "e01_e10", 0), lo=0
        )
        voiced_total = _require_int_axis(
            "e01_e10.voiced_total", e01.get("voiced_total", voiced_active), lo=0
        )
        silence_f1 = _require_finite_float(
            "e01_e10.silence_f1", _req(e01, "silence_f1", "e01_e10", 0.0), lo=0.0, hi=1.0
        )
        idle_wait = _require_finite_float(
            "e01_e10.idle_wait_false_speak_rate",
            _req(e01, "idle_wait_false_speak_rate", "e01_e10", 1.0),
            lo=0.0,
            hi=1.0,
        )
        side_talk = _require_finite_float(
            "e01_e10.side_talk_win_false_speak_rate",
            _req(e01, "side_talk_win_false_speak_rate", "e01_e10", 1.0),
            lo=0.0,
            hi=1.0,
        )
        e05_recall = _require_finite_float(
            "e01_e10.e05_legit_asst_recall",
            _req(e01, "e05_legit_asst_recall", "e01_e10", 0.0),
            lo=0.0,
            hi=1.0,
        )
        bc_hits = _require_int_axis(
            "e01_e10.bc_span_hits", _req(e01, "bc_span_hits", "e01_e10", 0), lo=0
        )
        bc_total = _require_int_axis(
            "e01_e10.bc_span_total", e01.get("bc_span_total", 4), lo=0
        )
        bc_overtalk = _require_int_axis(
            "e01_e10.bc_overtalk", _req(e01, "bc_overtalk", "e01_e10", 0), lo=0
        )
        barge_in_p95 = _require_finite_float(
            "e01_e10.barge_in_yield_ms_p95",
            _req(e01, "barge_in_yield_ms_p95", "e01_e10", 9999.0),
            lo=0.0,
        )
        align_cer = _require_finite_float(
            "e01_e10.align_cer_mean", _req(e01, "align_cer_mean", "e01_e10", 1.0), lo=0.0
        )
        rtf_p95 = _require_finite_float(
            "e01_e10.rtf_p95", _req(e01, "rtf_p95", "e01_e10", 9.0), lo=0.0
        )

        text_qa_passed = _require_int_axis(
            "aux.text_qa_passed", _req(aux, "text_qa_passed", "aux", 0), lo=0
        )
        text_qa_total = _require_int_axis(
            "aux.text_qa_total", aux.get("text_qa_total", 7), lo=0
        )
        gibberish_count = _require_int_axis(
            "aux.gibberish_count", _req(aux, "gibberish_count", "aux", 99), lo=0
        )
        e09_asr = _require_finite_float(
            "aux.e09_asr_cer", _req(aux, "e09_asr_cer", "aux", 1.0), lo=0.0
        )
        h3_asr = _require_finite_float(
            "aux.human3_asr_cer_mean", _req(aux, "human3_asr_cer_mean", "aux", 0.5), lo=0.0
        )
        all10_cer = _require_finite_float(
            "aux.all10_align_cer", _req(aux, "all10_align_cer", "aux", 1.0), lo=0.0
        )
        tts5_cer = _require_finite_float(
            "aux.tts5_align_cer", _req(aux, "tts5_align_cer", "aux", 1.0), lo=0.0
        )
        ood7_on_topic = _require_int_axis(
            "aux.ood7_rule_on_topic", _req(aux, "ood7_rule_on_topic", "aux", 0), lo=0
        )
        human3_on_topic = _require_int_axis(
            "aux.human3_rule_on_topic", _req(aux, "human3_rule_on_topic", "aux", 0), lo=0
        )

        blind_comp = compute_blind_composite_from_axes(
            silence_f1=silence_f1,
            bc_span_hits=bc_hits,
            bc_span_total=bc_total,
            e05_legit_asst_recall=e05_recall,
            align_cer_mean=align_cer,
            all10_align_cer=all10_cer,
            tts5_align_cer=tts5_cer,
            e09_asr_cer=e09_asr,
            human3_asr_cer_mean=h3_asr,
            ood7_rule_on_topic=ood7_on_topic,
            human3_rule_on_topic=human3_on_topic,
        )

        canary_comp = _require_finite_float(
            "canary.composite_canary", _req(canary_metrics, "composite_canary", "canary", 0.0), lo=0.0, hi=1.5
        )
        canary_timing = _require_finite_float(
            "canary.timing_score", _req(canary_metrics, "timing_score", "canary", 0.0), lo=0.0, hi=1.5
        )
        canary_sem = _require_finite_float(
            "canary.semantic_score", _req(canary_metrics, "semantic_score", "canary", 0.0), lo=0.0, hi=1.5
        )
        canary_cer = _require_finite_float(
            "canary.align_cer_mean", _req(canary_metrics, "align_cer_mean", "canary", 0.35), lo=0.0
        )
        canary_early = _require_int_axis(
            "canary.early_onset_count",
            canary_metrics.get("early_onset_count", 0) if canary_metrics.get("early_onset_count") is not None else 0,
            lo=0,
        )

        ac_eval, ac_dsp, ac_thx, ac_thx_comp, ac_fails = _extract_acoustic_fields(acoustic_gate_report)

        return cls(
            ttfa_first_audio_ms_p95=_require_finite_float("ttfa_first_audio_ms_p95", raw_ttfa_p95, lo=0.0),
            ttfa_first_audio_ms_mean=_require_finite_float("ttfa_first_audio_ms_mean", raw_ttfa_mean, lo=0.0),
            timr=_require_finite_float("timr", raw_timr, lo=0.0, hi=1.0),
            uplink_dropped_chunks=_require_int_axis("uplink_dropped_chunks", raw_uplink, lo=0),
            barge_in_yield_ms_p95=barge_in_p95,
            rtf_p95=rtf_p95,
            guardrail_pass=guardrail_pass,
            voiced_active=voiced_active,
            voiced_total=voiced_total,
            silence_f1=silence_f1,
            idle_wait_false_speak_rate=idle_wait,
            side_talk_win_false_speak_rate=side_talk,
            e05_legit_asst_recall=e05_recall,
            bc_span_hits=bc_hits,
            bc_span_total=bc_total,
            bc_overtalk=bc_overtalk,
            align_cer_mean=align_cer,
            text_qa_passed=text_qa_passed,
            text_qa_total=text_qa_total,
            gibberish_count=gibberish_count,
            e09_asr_cer=e09_asr,
            human3_asr_cer_mean=h3_asr,
            all10_align_cer=all10_cer,
            tts5_align_cer=tts5_cer,
            ood7_rule_on_topic=ood7_on_topic,
            human3_rule_on_topic=human3_on_topic,
            blind_composite=blind_comp,
            canary_composite=canary_comp,
            canary_timing_score=canary_timing,
            canary_semantic_score=canary_sem,
            canary_align_cer_mean=canary_cer,
            canary_early_onset_count=canary_early,
            judge_comparable=_require_bool_axis("judge_comparable", raw_judge_comp),
            dominant_judge_backend=(
                str(canary_metrics["dominant_judge_backend"])
                if canary_metrics.get("dominant_judge_backend") is not None
                else ""
            ),
            judge_drift_warnings=tuple(str(w) for w in (canary_metrics.get("judge_drift_warnings") or ())),
            barge_in_scorer_version=(
                str(canary_metrics["barge_in_scorer_version"])
                if canary_metrics.get("barge_in_scorer_version") is not None
                else None
            ),
            acoustic_evaluated=ac_eval,
            acoustic_dsp_passed=ac_dsp,
            acoustic_thx02_passed=ac_thx,
            acoustic_thx02_comparable=ac_thx_comp,
            acoustic_failures=ac_fails,
            zero_leakage_verified=_require_bool_axis("zero_leakage_verified", zero_leakage_verified),
            label=str(label or ""),
            e01_eval_seed=int(e01["eval_seed"]) if e01.get("eval_seed") is not None else None,
            e01_eval_seeds=tuple(int(s) for s in (e01.get("eval_seeds") or ())),
            aux_eval_seeds=tuple(int(s) for s in (aux.get("eval_seeds") or ())),
            canary_eval_seed=(
                int(canary_metrics["eval_seed"]) if canary_metrics.get("eval_seed") is not None else None
            ),
            canary_eval_seeds=tuple(int(s) for s in (canary_metrics.get("eval_seeds") or ())),
            ttfa_observed=ttfa_observed,
            timr_observed=timr_observed,
            uplink_observed=uplink_observed,
        )


@dataclass(frozen=True)
class PromotionVerdict:
    """Strongly-typed immutable outcome of `PromotionPolicy` / `evaluate_promotion`."""

    decision: str
    mode: str
    hard_guardrails_passed: bool
    zero_regression_passed: bool
    historical_regression_passed: bool
    acoustic_gate_evaluated: bool
    acoustic_gate_passed: bool
    acoustic_gate_comparable: bool
    strict_improvement_passed: bool
    requires_human_blind_signoff: bool
    human_signoff_reason: Optional[str]
    judge_comparable: bool
    judge_drift_warnings: Tuple[str, ...]
    reasons: Tuple[str, ...]
    base_pack_sha256: str
    cand_pack_sha256: str
    dominant_judge_backend: Dict[str, Optional[str]]
    paired_eval_seeds: Dict[str, Any]
    scores: Dict[str, Any]
    valid_inputs: bool = True

    def to_legacy_dict(self) -> Dict[str, Any]:
        """Backward-compatible dict projection matching legacy `evaluate_pareto_promotion` callers."""
        return {
            "decision": self.decision,
            "mode": self.mode,
            "hard_guardrails_passed": self.hard_guardrails_passed,
            "zero_regression_passed": self.zero_regression_passed,
            "historical_regression_passed": self.historical_regression_passed,
            "acoustic_gate_evaluated": self.acoustic_gate_evaluated,
            "acoustic_gate_passed": self.acoustic_gate_passed,
            "acoustic_gate_comparable": self.acoustic_gate_comparable,
            "strict_improvement_passed": self.strict_improvement_passed,
            "requires_human_blind_signoff": self.requires_human_blind_signoff,
            "human_signoff_reason": self.human_signoff_reason,
            "semantic_score_comparable": self.judge_comparable,
            "judge_comparable": self.judge_comparable,
            "judge_drift_warnings": list(self.judge_drift_warnings),
            "dominant_judge_backend": dict(self.dominant_judge_backend),
            "reasons": list(self.reasons),
            "paired_eval_seeds": dict(self.paired_eval_seeds),
            "scores": dict(self.scores),
            "base_pack_sha256": self.base_pack_sha256,
            "cand_pack_sha256": self.cand_pack_sha256,
            "valid_inputs": self.valid_inputs,
        }


def _validate_paired_pack_metadata(base: RewardPack, cand: RewardPack) -> None:
    if (
        base.canary_eval_seed is not None
        and cand.canary_eval_seed is not None
        and base.canary_eval_seed != cand.canary_eval_seed
    ):
        raise ValueError(
            f"Paired canary eval seed mismatch: champion eval_seed={base.canary_eval_seed} "
            f"!= candidate eval_seed={cand.canary_eval_seed}"
        )
    if base.canary_eval_seeds and cand.canary_eval_seeds and base.canary_eval_seeds != cand.canary_eval_seeds:
        raise ValueError(
            f"Paired canary eval_seeds mismatch: champion={list(base.canary_eval_seeds)} "
            f"!= candidate={list(cand.canary_eval_seeds)}"
        )
    if base.aux_eval_seeds and cand.aux_eval_seeds and base.aux_eval_seeds != cand.aux_eval_seeds:
        raise ValueError(
            f"Paired locked aux eval_seeds mismatch: champion={list(base.aux_eval_seeds)} "
            f"!= candidate={list(cand.aux_eval_seeds)}"
        )
    if base.e01_eval_seeds and cand.e01_eval_seeds and base.e01_eval_seeds != cand.e01_eval_seeds:
        raise ValueError(
            f"Paired locked E01-E10 eval_seeds mismatch: champion={list(base.e01_eval_seeds)} "
            f"!= candidate={list(cand.e01_eval_seeds)}"
        )
    if (
        base.barge_in_scorer_version is not None
        and cand.barge_in_scorer_version is not None
        and base.barge_in_scorer_version != cand.barge_in_scorer_version
    ):
        raise ValueError(
            f"Canary barge_in_scorer_version mismatch: champion={base.barge_in_scorer_version!r} "
            f"!= candidate={cand.barge_in_scorer_version!r}"
        )


def _check_pack_hard_guardrails(
    cand: RewardPack,
    base: RewardPack,
    thresholds: ParetoThresholds,
) -> List[str]:
    failures: List[str] = []
    if not cand.zero_leakage_verified:
        failures.append("zero_leakage_verified=False on candidate RewardPack")
    if not cand.guardrail_pass:
        failures.append("guardrail_pass=False on locked E01-E10")
    if cand.idle_wait_false_speak_rate > thresholds.max_idle_wait_false_speak_rate + _FLOAT_EPS:
        failures.append(
            f"idle_wait={cand.idle_wait_false_speak_rate} > {thresholds.max_idle_wait_false_speak_rate}"
        )
    if cand.side_talk_win_false_speak_rate > thresholds.max_side_talk_win_false_speak_rate + _FLOAT_EPS:
        failures.append(
            f"side_talk_win={cand.side_talk_win_false_speak_rate} > {thresholds.max_side_talk_win_false_speak_rate}"
        )
    if cand.barge_in_yield_ms_p95 > thresholds.max_barge_in_yield_ms_p95 + _FLOAT_EPS:
        failures.append(
            f"barge_in_yield_ms_p95={cand.barge_in_yield_ms_p95} > {int(thresholds.max_barge_in_yield_ms_p95)} ms"
        )
    if cand.rtf_p95 > thresholds.max_rtf_p95 + _FLOAT_EPS:
        failures.append(f"rtf_p95={cand.rtf_p95} > {thresholds.max_rtf_p95:.2f}")
    if cand.ttfa_observed and cand.ttfa_first_audio_ms_p95 > thresholds.max_ttfa_first_audio_ms_p95 + _FLOAT_EPS:
        failures.append(
            f"ttfa_first_audio_ms_p95={cand.ttfa_first_audio_ms_p95:.2f} > "
            f"{thresholds.max_ttfa_first_audio_ms_p95:.1f} ms"
        )
    if cand.timr_observed and cand.timr > thresholds.max_timr + _FLOAT_EPS:
        failures.append(f"timr={cand.timr:.4f} > {thresholds.max_timr:.4f}")
    if cand.uplink_observed and cand.uplink_dropped_chunks > thresholds.max_uplink_dropped_chunks:
        failures.append(
            f"uplink_dropped_chunks={cand.uplink_dropped_chunks} > {thresholds.max_uplink_dropped_chunks}"
        )
    if cand.text_qa_passed < thresholds.min_text_qa_passed:
        failures.append(
            f"text_qa={cand.text_qa_passed}/{thresholds.min_text_qa_passed} "
            f"< {thresholds.min_text_qa_passed}/{thresholds.min_text_qa_passed}"
        )
    if cand.gibberish_count > thresholds.max_gibberish_count:
        failures.append(
            f"gibberish_count={cand.gibberish_count} > {thresholds.max_gibberish_count}/15"
        )
    if cand.voiced_active < base.voiced_active:
        failures.append(f"voiced_active={cand.voiced_active} < {base.voiced_active}")
    return failures


def _check_pack_zero_regression(
    base: RewardPack,
    cand: RewardPack,
    thresholds: ParetoThresholds,
) -> List[str]:
    tol_cer = thresholds.max_align_cer_regression
    tol_sil = thresholds.max_silence_f1_regression
    tol_ttfa = thresholds.max_ttfa_regression_ms
    tol_timr = thresholds.max_timr_regression
    failures: List[str] = []

    if cand.align_cer_mean > base.align_cer_mean + tol_cer + _FLOAT_EPS:
        failures.append(
            f"e01_e10 align_cer regressed: {cand.align_cer_mean:.4f} > "
            f"champ {base.align_cer_mean:.4f} + {tol_cer:.2f}"
        )
    if cand.all10_align_cer > base.all10_align_cer + tol_cer + _FLOAT_EPS:
        failures.append(
            f"all10 align_cer regressed: {cand.all10_align_cer:.4f} > "
            f"champ {base.all10_align_cer:.4f} + {tol_cer:.2f}"
        )
    if cand.tts5_align_cer > base.tts5_align_cer + tol_cer + _FLOAT_EPS:
        failures.append(
            f"tts5 align_cer regressed: {cand.tts5_align_cer:.4f} > "
            f"champ {base.tts5_align_cer:.4f} + {tol_cer:.2f}"
        )
    if cand.silence_f1 < base.silence_f1 - tol_sil - _FLOAT_EPS:
        failures.append(
            f"silence_f1 regressed: {cand.silence_f1:.4f} < "
            f"champ {base.silence_f1:.4f} - {tol_sil:.2f}"
        )
    if cand.e09_asr_cer > thresholds.max_e09_asr_cer + _FLOAT_EPS:
        failures.append(f"e09_asr_cer={cand.e09_asr_cer:.4f} > {thresholds.max_e09_asr_cer:.2f}")
    if cand.bc_overtalk > base.bc_overtalk:
        failures.append(f"bc_overtalk regressed: {cand.bc_overtalk} > {base.bc_overtalk}")
    if base.ttfa_observed and cand.ttfa_observed:
        if cand.ttfa_first_audio_ms_p95 > base.ttfa_first_audio_ms_p95 + tol_ttfa + _FLOAT_EPS:
            failures.append(
                f"ttfa_first_audio_ms_p95 regressed: {cand.ttfa_first_audio_ms_p95:.2f} > "
                f"champ {base.ttfa_first_audio_ms_p95:.2f} + {tol_ttfa:.1f} ms"
            )
        if cand.ttfa_first_audio_ms_mean > base.ttfa_first_audio_ms_mean + tol_ttfa + _FLOAT_EPS:
            failures.append(
                f"ttfa_first_audio_ms_mean regressed: {cand.ttfa_first_audio_ms_mean:.2f} > "
                f"champ {base.ttfa_first_audio_ms_mean:.2f} + {tol_ttfa:.1f} ms"
            )
    if base.timr_observed and cand.timr_observed:
        if cand.timr > base.timr + tol_timr + _FLOAT_EPS:
            failures.append(
                f"timr regressed: {cand.timr:.4f} > champ {base.timr:.4f} + {tol_timr:.4f}"
            )
    if base.uplink_observed and cand.uplink_observed and cand.uplink_dropped_chunks > base.uplink_dropped_chunks:
        failures.append(
            f"uplink_dropped_chunks regressed: {cand.uplink_dropped_chunks} > champ {base.uplink_dropped_chunks}"
        )
    return failures


def _check_pack_historical_regression(
    cand: RewardPack,
    history: Optional[Sequence[Union[RewardPack, Mapping[str, Any]]]],
    thresholds: ParetoThresholds,
) -> List[str]:
    if not history:
        return []

    tol_cer = thresholds.max_align_cer_regression
    tol_sil = thresholds.max_silence_f1_regression
    tol_ttfa = thresholds.max_ttfa_regression_ms
    tol_timr = thresholds.max_timr_regression
    tol_comp = thresholds.max_historical_blind_composite_drop
    failures: List[str] = []

    for idx, entry in enumerate(history):
        if isinstance(entry, RewardPack):
            label = entry.label or f"history#{idx}"
            if cand.align_cer_mean > entry.align_cer_mean + tol_cer + _FLOAT_EPS:
                failures.append(
                    f"historical regression vs {label}: e01_e10 align_cer {cand.align_cer_mean:.4f} > "
                    f"{entry.align_cer_mean:.4f} + {tol_cer:.2f}"
                )
            if cand.all10_align_cer > entry.all10_align_cer + tol_cer + _FLOAT_EPS:
                failures.append(
                    f"historical regression vs {label}: all10 align_cer {cand.all10_align_cer:.4f} > "
                    f"{entry.all10_align_cer:.4f} + {tol_cer:.2f}"
                )
            if cand.tts5_align_cer > entry.tts5_align_cer + tol_cer + _FLOAT_EPS:
                failures.append(
                    f"historical regression vs {label}: tts5 align_cer {cand.tts5_align_cer:.4f} > "
                    f"{entry.tts5_align_cer:.4f} + {tol_cer:.2f}"
                )
            if cand.silence_f1 < entry.silence_f1 - tol_sil - _FLOAT_EPS:
                failures.append(
                    f"historical regression vs {label}: silence_f1 {cand.silence_f1:.4f} < "
                    f"{entry.silence_f1:.4f} - {tol_sil:.2f}"
                )
            if cand.bc_overtalk > entry.bc_overtalk:
                failures.append(
                    f"historical regression vs {label}: bc_overtalk {cand.bc_overtalk} > {entry.bc_overtalk}"
                )
            if entry.ttfa_observed and cand.ttfa_observed:
                if cand.ttfa_first_audio_ms_p95 > entry.ttfa_first_audio_ms_p95 + tol_ttfa + _FLOAT_EPS:
                    failures.append(
                        f"historical regression vs {label}: ttfa_first_audio_ms_p95 "
                        f"{cand.ttfa_first_audio_ms_p95:.2f} > {entry.ttfa_first_audio_ms_p95:.2f} + {tol_ttfa:.1f} ms"
                    )
                if cand.ttfa_first_audio_ms_mean > entry.ttfa_first_audio_ms_mean + tol_ttfa + _FLOAT_EPS:
                    failures.append(
                        f"historical regression vs {label}: ttfa_first_audio_ms_mean "
                        f"{cand.ttfa_first_audio_ms_mean:.2f} > {entry.ttfa_first_audio_ms_mean:.2f} + {tol_ttfa:.1f} ms"
                    )
            if entry.timr_observed and cand.timr_observed:
                if cand.timr > entry.timr + tol_timr + _FLOAT_EPS:
                    failures.append(
                        f"historical regression vs {label}: timr {cand.timr:.4f} > "
                        f"{entry.timr:.4f} + {tol_timr:.4f}"
                    )
            if cand.blind_composite < entry.blind_composite - tol_comp - _FLOAT_EPS:
                failures.append(
                    f"historical regression vs {label}: blind_composite {cand.blind_composite:.4f} < "
                    f"{entry.blind_composite:.4f} - {tol_comp:.3f}"
                )
            continue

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
        if "align_cer_mean" in h_e01 and cand.align_cer_mean > float(h_e01["align_cer_mean"]) + tol_cer + _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: e01_e10 align_cer {cand.align_cer_mean:.4f} > "
                f"{float(h_e01['align_cer_mean']):.4f} + {tol_cer:.2f}"
            )
        if "all10_align_cer" in h_aux and cand.all10_align_cer > float(h_aux["all10_align_cer"]) + tol_cer + _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: all10 align_cer {cand.all10_align_cer:.4f} > "
                f"{float(h_aux['all10_align_cer']):.4f} + {tol_cer:.2f}"
            )
        if "tts5_align_cer" in h_aux and cand.tts5_align_cer > float(h_aux["tts5_align_cer"]) + tol_cer + _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: tts5 align_cer {cand.tts5_align_cer:.4f} > "
                f"{float(h_aux['tts5_align_cer']):.4f} + {tol_cer:.2f}"
            )
        if "silence_f1" in h_e01 and cand.silence_f1 < float(h_e01["silence_f1"]) - tol_sil - _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: silence_f1 {cand.silence_f1:.4f} < "
                f"{float(h_e01['silence_f1']):.4f} - {tol_sil:.2f}"
            )
        if "bc_overtalk" in h_e01 and cand.bc_overtalk > int(h_e01["bc_overtalk"]):
            failures.append(
                f"historical regression vs {label}: bc_overtalk {cand.bc_overtalk} > {int(h_e01['bc_overtalk'])}"
            )
        h_ttfa_p95 = h_e01.get("ttfa_first_audio_ms_p95")
        if h_ttfa_p95 is not None and cand.ttfa_observed and cand.ttfa_first_audio_ms_p95 > float(h_ttfa_p95) + tol_ttfa + _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: ttfa_first_audio_ms_p95 {cand.ttfa_first_audio_ms_p95:.2f} > "
                f"{float(h_ttfa_p95):.2f} + {tol_ttfa:.1f} ms"
            )
        h_ttfa_mean = h_e01.get("ttfa_first_audio_ms_mean")
        if h_ttfa_mean is not None and cand.ttfa_observed and cand.ttfa_first_audio_ms_mean > float(h_ttfa_mean) + tol_ttfa + _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: ttfa_first_audio_ms_mean {cand.ttfa_first_audio_ms_mean:.2f} > "
                f"{float(h_ttfa_mean):.2f} + {tol_ttfa:.1f} ms"
            )
        h_timr = h_e01.get("timr")
        if h_timr is not None and cand.timr_observed and cand.timr > float(h_timr) + tol_timr + _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: timr {cand.timr:.4f} > {float(h_timr):.4f} + {tol_timr:.4f}"
            )
        hist_comp = compute_blind_composite_from_axes(
            silence_f1=float(h_e01.get("silence_f1", 0.0)),
            bc_span_hits=int(h_e01.get("bc_span_hits", 0)),
            bc_span_total=int(h_e01.get("bc_span_total", 4)),
            e05_legit_asst_recall=float(h_e01.get("e05_legit_asst_recall", 0.0)),
            align_cer_mean=float(h_e01.get("align_cer_mean", 0.5)),
            all10_align_cer=float(h_aux.get("all10_align_cer", 0.5)),
            tts5_align_cer=float(h_aux.get("tts5_align_cer", 0.5)),
            e09_asr_cer=float(h_aux.get("e09_asr_cer", 0.5)),
            human3_asr_cer_mean=float(h_aux.get("human3_asr_cer_mean", 0.5)),
            ood7_rule_on_topic=int(h_aux.get("ood7_rule_on_topic", 0)),
            human3_rule_on_topic=int(h_aux.get("human3_rule_on_topic", 0)),
        )
        if cand.blind_composite < hist_comp - tol_comp - _FLOAT_EPS:
            failures.append(
                f"historical regression vs {label}: blind_composite {cand.blind_composite:.4f} < "
                f"{hist_comp:.4f} - {tol_comp:.3f}"
            )

    return failures


def _evaluate_pack_judge_comparability(base: RewardPack, cand: RewardPack) -> Tuple[bool, List[str]]:
    warnings: List[str] = []
    base_dom = base.dominant_judge_backend or None
    cand_dom = cand.dominant_judge_backend or None
    if base_dom is not None and cand_dom is not None and base_dom != cand_dom:
        warnings.append(
            f"JUDGE_DRIFT_WARNING: dominant_judge_backend mismatch "
            f"(champion={base_dom!r} != candidate={cand_dom!r}); "
            "semantic_score delta is non-comparable."
        )
    if not base.judge_comparable:
        warnings.append(
            "JUDGE_DRIFT_WARNING: champion canary semantic_score_comparable=False "
            "(fallback or low-tier judge); cannot use as clean semantic baseline."
        )
    if not cand.judge_comparable:
        warnings.append(
            "JUDGE_DRIFT_WARNING: candidate canary semantic_score_comparable=False "
            "(fallback or low-tier judge); cannot silently score semantic gain or regression."
        )
    for w in base.judge_drift_warnings:
        if w not in warnings:
            warnings.append(w)
    for w in cand.judge_drift_warnings:
        if w not in warnings:
            warnings.append(w)
    comparable = (
        base.judge_comparable
        and cand.judge_comparable
        and not (base_dom is not None and cand_dom is not None and base_dom != cand_dom)
    )
    return comparable, warnings


def _fail_closed_verdict(mode: str, reason: str, *, base_sha: str = "", cand_sha: str = "") -> PromotionVerdict:
    return PromotionVerdict(
        decision=DECISION_ROLLED_BACK,
        mode=mode,
        hard_guardrails_passed=False,
        zero_regression_passed=False,
        historical_regression_passed=False,
        acoustic_gate_evaluated=False,
        acoustic_gate_passed=False,
        acoustic_gate_comparable=False,
        strict_improvement_passed=False,
        requires_human_blind_signoff=False,
        human_signoff_reason=None,
        judge_comparable=False,
        judge_drift_warnings=(),
        reasons=(f"FAIL_CLOSED: {reason}",),
        base_pack_sha256=base_sha,
        cand_pack_sha256=cand_sha,
        dominant_judge_backend={"champion": None, "candidate": None},
        paired_eval_seeds={},
        scores={},
        valid_inputs=False,
    )


def evaluate_promotion(
    base: Union[RewardPack, Mapping[str, Any]],
    cand: Union[RewardPack, Mapping[str, Any]],
    history: Optional[Sequence[Union[RewardPack, Mapping[str, Any]]]] = None,
    thresholds: ParetoThresholds = DEFAULT_PARETO_THRESHOLDS,
    *,
    mode: str = "full",
) -> PromotionVerdict:
    """Single-source fail-closed promotion gate operating on immutable `RewardPack` objects.

    Fail-closed contract:
      - Missing required axes, `NaN`/`Inf`, or tampered `pack_sha256` immediately returns
        `PromotionVerdict(decision="ROLLED_BACK", valid_inputs=False, ...)`.
      - Paired eval-seed / barge-in scorer mismatch raises `ValueError`.
      - Weight-changing modes (`full`, `backbone-only`, or any mode outside
        `AUTO_PROMOTABLE_MODES`) NEVER auto-promote (`PENDING_HUMAN_SIGNOFF`).
    """
    try:
        base_pack = base if isinstance(base, RewardPack) else RewardPack.from_dict(base)
        base_pack.verify_integrity()
    except (RewardPackValidationError, TypeError, KeyError) as exc:
        return _fail_closed_verdict(mode, f"invalid base RewardPack: {exc}")

    try:
        cand_pack = cand if isinstance(cand, RewardPack) else RewardPack.from_dict(cand)
        cand_pack.verify_integrity()
    except (RewardPackValidationError, TypeError, KeyError) as exc:
        return _fail_closed_verdict(
            mode, f"invalid candidate RewardPack: {exc}", base_sha=base_pack.pack_sha256
        )

    _validate_paired_pack_metadata(base_pack, cand_pack)

    hard_failures = _check_pack_hard_guardrails(cand_pack, base_pack, thresholds)
    reg_failures = _check_pack_zero_regression(base_pack, cand_pack, thresholds)
    hist_failures = _check_pack_historical_regression(cand_pack, history, thresholds)
    acoustic_failures = list(cand_pack.acoustic_failures)

    delta_blind = round(cand_pack.blind_composite - base_pack.blind_composite, 4)
    delta_canary = round(cand_pack.canary_composite - base_pack.canary_composite, 4)
    delta_canary_sem = round(cand_pack.canary_semantic_score - base_pack.canary_semantic_score, 4)
    delta_canary_timing = round(cand_pack.canary_timing_score - base_pack.canary_timing_score, 4)
    delta_ttfa_p95 = round(cand_pack.ttfa_first_audio_ms_p95 - base_pack.ttfa_first_audio_ms_p95, 2)
    delta_timr = round(cand_pack.timr - base_pack.timr, 4)

    semantic_comparable, judge_drift_warnings = _evaluate_pack_judge_comparability(base_pack, cand_pack)

    base_obj_canary = round(
        0.58 * base_pack.canary_timing_score + 0.42 * max(0.0, 1.0 - base_pack.canary_align_cer_mean),
        4,
    )
    cand_obj_canary = round(
        0.58 * cand_pack.canary_timing_score + 0.42 * max(0.0, 1.0 - cand_pack.canary_align_cer_mean),
        4,
    )
    delta_canary_objective = round(cand_obj_canary - base_obj_canary, 4)

    gain = thresholds.min_strict_composite_gain
    drop = thresholds.max_cross_suite_drop
    if semantic_comparable:
        strict_improved = (
            (delta_canary >= gain and delta_blind >= -drop)
            or (delta_blind >= gain and delta_canary >= -drop)
            or (
                mode == "gates-only"
                and delta_canary_timing >= thresholds.min_gates_only_timing_gain
                and cand_pack.canary_early_onset_count <= base_pack.canary_early_onset_count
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
                and cand_pack.canary_early_onset_count <= base_pack.canary_early_onset_count
                and delta_blind >= -drop
                and delta_canary_objective >= -drop
            )
        )

    hard_ok = len(hard_failures) == 0
    hist_ok = len(hist_failures) == 0
    reg_ok = (len(reg_failures) == 0) and hist_ok
    acoustic_ok = cand_pack.acoustic_passed
    auto_gates_passed = hard_ok and reg_ok and acoustic_ok and strict_improved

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
            f"canary_timing {base_pack.canary_timing_score:.4f}->{cand_pack.canary_timing_score:.4f} "
            f"({delta_canary_timing:+.4f}, early_onset {base_pack.canary_early_onset_count}->{cand_pack.canary_early_onset_count}), "
            f"canary_composite {base_pack.canary_composite:.4f}->{cand_pack.canary_composite:.4f} ({delta_canary:+.4f}), "
            f"blind_composite {base_pack.blind_composite:.4f}->{cand_pack.blind_composite:.4f} ({delta_blind:+.4f})."
        )
    elif decision == DECISION_PENDING_HUMAN_SIGNOFF:
        reasons.append(
            f"PENDING_HUMAN_SIGNOFF ({mode}): All automated hard guardrails, zero-regression, "
            f"and acoustic checks passed; canary_timing {base_pack.canary_timing_score:.4f}->{cand_pack.canary_timing_score:.4f} "
            f"({delta_canary_timing:+.4f}, early_onset {base_pack.canary_early_onset_count}->{cand_pack.canary_early_onset_count}), "
            f"canary_composite {base_pack.canary_composite:.4f}->{cand_pack.canary_composite:.4f} ({delta_canary:+.4f}), "
            f"blind_composite {base_pack.blind_composite:.4f}->{cand_pack.blind_composite:.4f} ({delta_blind:+.4f})."
        )
        if human_signoff_reason:
            reasons.append(human_signoff_reason)
    else:
        reasons.extend(hard_failures)
        reasons.extend(reg_failures)
        reasons.extend(hist_failures)
        reasons.extend(acoustic_failures)
        if hard_ok and reg_ok and acoustic_ok and not strict_improved:
            if not semantic_comparable:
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

    return PromotionVerdict(
        decision=decision,
        mode=mode,
        hard_guardrails_passed=hard_ok,
        zero_regression_passed=reg_ok,
        historical_regression_passed=hist_ok,
        acoustic_gate_evaluated=cand_pack.acoustic_evaluated,
        acoustic_gate_passed=acoustic_ok,
        acoustic_gate_comparable=cand_pack.acoustic_thx02_comparable,
        strict_improvement_passed=strict_improved,
        requires_human_blind_signoff=requires_human_blind_signoff,
        human_signoff_reason=human_signoff_reason,
        judge_comparable=semantic_comparable,
        judge_drift_warnings=tuple(judge_drift_warnings),
        reasons=tuple(reasons),
        base_pack_sha256=base_pack.pack_sha256,
        cand_pack_sha256=cand_pack.pack_sha256,
        dominant_judge_backend={
            "champion": base_pack.dominant_judge_backend or None,
            "candidate": cand_pack.dominant_judge_backend or None,
        },
        paired_eval_seeds={
            "champ_canary": base_pack.canary_eval_seed,
            "cand_canary": cand_pack.canary_eval_seed,
            "champ_canary_seeds": list(base_pack.canary_eval_seeds) if base_pack.canary_eval_seeds else None,
            "cand_canary_seeds": list(cand_pack.canary_eval_seeds) if cand_pack.canary_eval_seeds else None,
            "champ_e01": base_pack.e01_eval_seed,
            "cand_e01": cand_pack.e01_eval_seed,
            "champ_aux_seeds": list(base_pack.aux_eval_seeds) if base_pack.aux_eval_seeds else None,
            "cand_aux_seeds": list(cand_pack.aux_eval_seeds) if cand_pack.aux_eval_seeds else None,
        },
        scores={
            "champ_blind_composite": base_pack.blind_composite,
            "cand_blind_composite": cand_pack.blind_composite,
            "delta_blind_composite": delta_blind,
            "champ_canary_composite": base_pack.canary_composite,
            "cand_canary_composite": cand_pack.canary_composite,
            "delta_canary_composite": delta_canary,
            "delta_canary_objective": delta_canary_objective,
            "delta_canary_timing": delta_canary_timing,
            "champ_canary_early_onset": base_pack.canary_early_onset_count,
            "cand_canary_early_onset": cand_pack.canary_early_onset_count,
            "delta_canary_semantic": delta_canary_sem,
            "delta_ttfa_first_audio_ms_p95": delta_ttfa_p95,
            "delta_timr": delta_timr,
            "cand_uplink_dropped_chunks": cand_pack.uplink_dropped_chunks,
        },
    )


@dataclass(frozen=True)
class PromotionPolicy:
    """Reusable immutable PromotionPolicy bound to a `ParetoThresholds` contract."""

    thresholds: ParetoThresholds = DEFAULT_PARETO_THRESHOLDS

    def evaluate(
        self,
        base: Union[RewardPack, Mapping[str, Any]],
        cand: Union[RewardPack, Mapping[str, Any]],
        *,
        history: Optional[Sequence[Union[RewardPack, Mapping[str, Any]]]] = None,
        mode: str = "full",
    ) -> PromotionVerdict:
        return evaluate_promotion(
            base,
            cand,
            history=history,
            thresholds=self.thresholds,
            mode=mode,
        )
