#!/usr/bin/env python3
"""Evidence-gated, append-only Harnessing Experience Store for cross-round RSI learning (#151).

Implements Harness^2 Harnessing-level cross-round reflection and retrieval:
  1. Strict attribution taxonomy:
       - `helped`: isolated policy/training change with conclusive paired gain and zero regression.
       - `hurt`: isolated change with conclusive paired regression, guardrail violation, or acoustic failure.
       - `no_observed_effect`: isolated change with clean paired evaluation showing negligible/zero delta.
       - `confounded`: multi-variable confounded change or non-comparable / incomplete paired evidence.
  2. Strict evidence gate (`NO_ENTRY`):
       - Whenever attribution is `confounded` (multi-variable confounding, non-comparable judge/THX-02,
         missing paired seeds/metrics, or ambiguous causality), the reflector MUST emit `NO_ENTRY`
         and NEVER persist speculative guesses into `harnessing_experience.jsonl`.
  3. Mandatory blind-benchmark zero-leakage gate:
       - Every single entry written to the store (and every rendered prompt guidance string) MUST
         pass `rsi_ledger.assert_zero_leakage`, guaranteeing E01-E10 / H01-H03 / TTS01-05 / Text 7/7 /
         forbidden OOD voices never enter long-term experience.
  4. Cue & failure-cluster retrieval:
       - Feeds high-confidence `helped` lessons and `hurt` avoid zones (`avoid_paths`, `avoid_patch_signatures`,
         and sanitized `prompt_guidance`) back into `#149`/`#150` harness `Propose` and `targeted_synthesizer`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

try:
    from .rsi_ledger import DEFAULT_RSI_ROOT, LeakageError, assert_zero_leakage, now_iso
except ImportError:
    from rsi_ledger import DEFAULT_RSI_ROOT, LeakageError, assert_zero_leakage, now_iso


EXPERIENCE_SCHEMA_VERSION: str = "lfm3-duplex-harnessing-experience-v1"
EXPERIENCE_FILENAME: str = "harnessing_experience.jsonl"

ATTR_HELPED: str = "helped"
ATTR_HURT: str = "hurt"
ATTR_NO_OBSERVED_EFFECT: str = "no_observed_effect"
ATTR_CONFOUNDED: str = "confounded"
VALID_ATTRIBUTIONS: Tuple[str, ...] = (
    ATTR_HELPED,
    ATTR_HURT,
    ATTR_NO_OBSERVED_EFFECT,
    ATTR_CONFOUNDED,
)

OUTCOME_RECORDED: str = "RECORDED"
OUTCOME_NO_ENTRY: str = "NO_ENTRY"

DEFAULT_MIN_EVIDENCE_DELTA: float = 0.010
MAX_ISOLATED_POLICY_GROUPS: int = 2
_FLOAT_EPS: float = 1e-9


def _collect_strings(obj: Any, prefix: str = "") -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    if isinstance(obj, str):
        if obj.strip():
            out.append((prefix or "$", obj))
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_collect_strings(v, sub))
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for idx, item in enumerate(obj):
            out.extend(_collect_strings(item, f"{prefix}[{idx}]"))
    return out


def validate_experience_zero_leakage(
    payload: Any,
    *,
    context: str = "harnessing_experience",
    extra_forbidden_norms: Optional[Set[str]] = None,
) -> None:
    """Assert that NO string anywhere in an experience entry or guidance leaks locked blind data."""
    strings = _collect_strings(payload)
    if not strings:
        return
    probe_items = [{"id": txt, "text": txt, "user_voice": txt} for _, txt in strings]
    assert_zero_leakage(
        probe_items,
        context=context,
        allow_val_voices=False,
        extra_forbidden_norms=extra_forbidden_norms,
    )


def compute_patch_signature(changed_paths: Sequence[str], track: str = "") -> str:
    """Deterministic fingerprint of a candidate's mutated policy surface."""
    canon = {
        "track": str(track or ""),
        "changed_paths": sorted(str(p) for p in changed_paths if str(p).strip()),
    }
    raw = json.dumps(canon, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _extract_policy_groups(changed_paths: Sequence[str]) -> Tuple[str, ...]:
    groups: Set[str] = set()
    for p in changed_paths:
        top = str(p).split(".", 1)[0].strip()
        if top and top not in ("schema_version", "name", "description"):
            groups.add(top)
    return tuple(sorted(groups))


def _normalize_cues(raw_cues: Iterable[str]) -> Tuple[str, ...]:
    """Strip volatile counts like `(2)` from signal tokens so retrieval matches cleanly across rounds."""
    cleaned: Set[str] = set()
    for c in raw_cues:
        s = str(c or "").strip()
        if not s:
            continue
        if "(" in s and s.endswith(")"):
            s = s.split("(", 1)[0].strip()
        if s:
            cleaned.add(s)
    return tuple(sorted(cleaned))


def _extract_digest_cues(pain_signals: Mapping[str, Any]) -> Tuple[str, ...]:
    cues: List[str] = []
    for k, v in (pain_signals.get("preference_counts") or {}).items():
        if int(v or 0) > 0:
            cues.append(f"preference:{k}")
    for k, v in (pain_signals.get("prosody_tag_counts") or {}).items():
        if int(v or 0) > 0:
            cues.append(f"prosody:{k}")
    for k, v in (pain_signals.get("feedback_counts") or {}).items():
        if int(v or 0) > 0:
            cues.append(f"feedback:{k}")
    if int(pain_signals.get("route_misclassification_count") or 0) > 0:
        cues.append("route_misclassification")
    for k, v in (pain_signals.get("failure_kind_counts") or {}).items():
        if int(v or 0) > 0:
            cues.append(f"failure_kind:{k}")
    if pain_signals.get("mixed_en_tokens"):
        cues.append("pronunciation_entries")
    return _normalize_cues(cues)


@dataclass(frozen=True)
class HarnessingExperienceEntry:
    """One verified, zero-leakage append-only cross-round experience record."""

    entry_id: str
    timestamp_utc: str
    round_id: int
    mode: str
    track: str
    attribution: str
    confidence: str
    cues: Tuple[str, ...]
    failure_clusters: Tuple[str, ...]
    changed_paths: Tuple[str, ...]
    policy_groups: Tuple[str, ...]
    primary_delta: float
    evidence_summary: str
    recommended_action: str
    avoid_paths: Tuple[str, ...] = ()
    patch_signature: str = ""
    paired_seeds: Tuple[int, ...] = ()
    schema_version: str = EXPERIENCE_SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "entry_id": self.entry_id,
            "timestamp_utc": self.timestamp_utc,
            "round_id": int(self.round_id),
            "mode": self.mode,
            "track": self.track,
            "attribution": self.attribution,
            "confidence": self.confidence,
            "cues": list(self.cues),
            "failure_clusters": list(self.failure_clusters),
            "changed_paths": list(self.changed_paths),
            "policy_groups": list(self.policy_groups),
            "primary_delta": round(float(self.primary_delta), 4),
            "evidence_summary": self.evidence_summary,
            "recommended_action": self.recommended_action,
            "avoid_paths": list(self.avoid_paths),
            "patch_signature": self.patch_signature,
            "paired_seeds": [int(s) for s in self.paired_seeds],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "HarnessingExperienceEntry":
        attr = str(raw.get("attribution") or "")
        if attr not in VALID_ATTRIBUTIONS:
            raise ValueError(f"Invalid attribution {attr!r}; expected one of {VALID_ATTRIBUTIONS}")
        return cls(
            schema_version=str(raw.get("schema_version") or EXPERIENCE_SCHEMA_VERSION),
            entry_id=str(raw["entry_id"]),
            timestamp_utc=str(raw.get("timestamp_utc") or ""),
            round_id=int(raw.get("round_id", 0)),
            mode=str(raw.get("mode") or ""),
            track=str(raw.get("track") or ""),
            attribution=attr,
            confidence=str(raw.get("confidence") or "medium"),
            cues=tuple(str(x) for x in (raw.get("cues") or ())),
            failure_clusters=tuple(str(x) for x in (raw.get("failure_clusters") or ())),
            changed_paths=tuple(str(x) for x in (raw.get("changed_paths") or ())),
            policy_groups=tuple(str(x) for x in (raw.get("policy_groups") or ())),
            primary_delta=float(raw.get("primary_delta", 0.0)),
            evidence_summary=str(raw.get("evidence_summary") or ""),
            recommended_action=str(raw.get("recommended_action") or ""),
            avoid_paths=tuple(str(x) for x in (raw.get("avoid_paths") or ())),
            patch_signature=str(raw.get("patch_signature") or ""),
            paired_seeds=tuple(int(s) for s in (raw.get("paired_seeds") or ())),
        )


@dataclass(frozen=True)
class ReflectionItem:
    """Per-arm reflection decision (`RECORDED` with verified entry or `NO_ENTRY`)."""

    arm_name: str
    attribution: str
    outcome: str
    reason: str
    entry: Optional[HarnessingExperienceEntry] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "attribution": self.attribution,
            "outcome": self.outcome,
            "reason": self.reason,
            "entry_id": self.entry.entry_id if self.entry is not None else None,
        }


@dataclass(frozen=True)
class ReflectionSummary:
    """Structured outcome of reflecting over one RSI round."""

    round_id: int
    mode: str
    items: Tuple[ReflectionItem, ...]
    recorded_count: int
    no_entry_count: int
    attributions_by_label: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_id": self.round_id,
            "mode": self.mode,
            "recorded_count": self.recorded_count,
            "no_entry_count": self.no_entry_count,
            "attributions_by_label": dict(self.attributions_by_label),
            "items": [it.to_dict() for it in self.items],
        }


@dataclass(frozen=True)
class ExperienceRetrievalResult:
    """Sanitized historical guidance retrieved for active failure clusters & cues."""

    query_clusters: Tuple[str, ...]
    query_cues: Tuple[str, ...]
    helpful_lessons: Tuple[HarnessingExperienceEntry, ...]
    avoid_lessons: Tuple[HarnessingExperienceEntry, ...]
    no_effect_lessons: Tuple[HarnessingExperienceEntry, ...]
    avoid_paths: Tuple[str, ...]
    avoid_patch_signatures: Tuple[str, ...]
    prompt_guidance: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_clusters": list(self.query_clusters),
            "query_cues": list(self.query_cues),
            "helpful_count": len(self.helpful_lessons),
            "avoid_count": len(self.avoid_lessons),
            "no_effect_count": len(self.no_effect_lessons),
            "helpful_lessons": [e.to_dict() for e in self.helpful_lessons],
            "avoid_lessons": [e.to_dict() for e in self.avoid_lessons],
            "no_effect_lessons": [e.to_dict() for e in self.no_effect_lessons],
            "avoid_paths": list(self.avoid_paths),
            "avoid_patch_signatures": list(self.avoid_patch_signatures),
            "prompt_guidance": self.prompt_guidance,
        }


def _make_entry_id(round_id: int, mode: str, arm_name: str, patch_sig: str, attribution: str) -> str:
    raw = f"r{round_id}:{mode}:{arm_name}:{patch_sig}:{attribution}"
    return f"exp_r{round_id:02d}_{arm_name}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:8]}"


def reflect_harness_only_round(
    round_report: Mapping[str, Any],
    *,
    min_evidence_delta: float = DEFAULT_MIN_EVIDENCE_DELTA,
) -> List[ReflectionItem]:
    """Reflect over a `harness-only` round report or `ppc_step_record` with strict `NO_ENTRY` gating."""
    round_id = int(round_report.get("round_id", 0))
    step = round_report.get("ppc_step_record") if isinstance(round_report.get("ppc_step_record"), Mapping) else round_report
    cand_outcomes = step.get("candidate_outcomes") if isinstance(step.get("candidate_outcomes"), Mapping) else {}
    accepted_list = list(cand_outcomes.get("accepted_proposals") or (round_report.get("proposals_audit") or {}).get("accepted") or [])
    probe_comps = cand_outcomes.get("probe_comparisons") or round_report.get("probe_comparisons") or {}
    pain_signals = step.get("pain_signals") if isinstance(step.get("pain_signals"), Mapping) else {}
    paired_seeds = tuple(int(s) for s in (step.get("paired_seeds") or ()))

    accepted_by_track: Dict[str, Mapping[str, Any]] = {
        str(p.get("track")): p for p in accepted_list if isinstance(p, Mapping) and p.get("track")
    }
    base_digest_cues = _extract_digest_cues(pain_signals)
    raw_clusters = [
        str(c.get("cluster_id"))
        for c in (round_report.get("failure_clusters") or [])
        if isinstance(c, Mapping) and c.get("cluster_id")
    ]
    base_clusters = tuple(sorted(set(raw_clusters)))

    items: List[ReflectionItem] = []

    if not probe_comps:
        items.append(
            ReflectionItem(
                arm_name="none",
                attribution=ATTR_CONFOUNDED,
                outcome=OUTCOME_NO_ENTRY,
                reason="no paired probe comparisons available; refusing speculative entry",
                entry=None,
            )
        )
        return items

    for arm_name in ("invariant", "domain", "composed"):
        comp = probe_comps.get(arm_name)
        if not isinstance(comp, Mapping):
            continue

        # Multi-track composition is multi-variable by definition; attribute singles instead.
        if arm_name == "composed":
            items.append(
                ReflectionItem(
                    arm_name=arm_name,
                    attribution=ATTR_CONFOUNDED,
                    outcome=OUTCOME_NO_ENTRY,
                    reason="composed arm merges invariant+domain tracks simultaneously (multi-variable confounded -> NO_ENTRY)",
                    entry=None,
                )
            )
            continue

        prop = accepted_by_track.get(arm_name)
        changed_paths = tuple(str(p) for p in ((prop or {}).get("changed_paths") or ()))
        policy_groups = _extract_policy_groups(changed_paths)
        arm_cues = _normalize_cues(list((prop or {}).get("target_signals") or ()) + list(base_digest_cues))
        patch_sig = compute_patch_signature(changed_paths, track=arm_name)

        # Gate 1: Comparability & paired evidence completeness
        comparable = bool(comp.get("comparable", False))
        acoustic_info = comp.get("acoustic_gate") if isinstance(comp.get("acoustic_gate"), Mapping) else {}
        thx02_comparable = bool(acoustic_info.get("thx02_comparable", True))
        if not comparable or not thx02_comparable or not paired_seeds:
            items.append(
                ReflectionItem(
                    arm_name=arm_name,
                    attribution=ATTR_CONFOUNDED,
                    outcome=OUTCOME_NO_ENTRY,
                    reason=(
                        f"paired probe non-comparable or incomplete (comparable={comparable}, "
                        f"thx02_comparable={thx02_comparable}, seeds={len(paired_seeds)}) -> NO_ENTRY"
                    ),
                    entry=None,
                )
            )
            continue

        # Gate 2: Multi-variable confounding check on policy surface
        if len(policy_groups) > MAX_ISOLATED_POLICY_GROUPS:
            items.append(
                ReflectionItem(
                    arm_name=arm_name,
                    attribution=ATTR_CONFOUNDED,
                    outcome=OUTCOME_NO_ENTRY,
                    reason=(
                        f"patch mutates {len(policy_groups)} independent policy groups "
                        f"{list(policy_groups)} (> {MAX_ISOLATED_POLICY_GROUPS}); multi-variable confounded -> NO_ENTRY"
                    ),
                    entry=None,
                )
            )
            continue

        if not changed_paths:
            items.append(
                ReflectionItem(
                    arm_name=arm_name,
                    attribution=ATTR_CONFOUNDED,
                    outcome=OUTCOME_NO_ENTRY,
                    reason="missing changed_paths diff metadata for causal attribution -> NO_ENTRY",
                    entry=None,
                )
            )
            continue

        hard_ok = bool(comp.get("hard_guardrails_passed", True))
        zero_reg_ok = bool(comp.get("zero_regression_passed", True))
        acoustic_ok = bool(comp.get("acoustic_gate_passed", True))
        passed = bool(comp.get("passed", False))
        primary_delta = float(comp.get("primary_delta", 0.0))
        comp_reasons = "; ".join(str(r) for r in (comp.get("reasons") or ())[:3])

        # Classify isolated paired outcome
        if (not hard_ok) or (not zero_reg_ok) or (not acoustic_ok) or (primary_delta <= -min_evidence_delta + _FLOAT_EPS):
            attr = ATTR_HURT
            rec_action = (
                f"Avoid mutating {', '.join(changed_paths[:4])} when cues {list(arm_cues[:3])} appear: "
                f"caused verified regression/guardrail failure."
            )
            avoid = changed_paths
            confidence = "high"
        elif passed and primary_delta >= min_evidence_delta - _FLOAT_EPS:
            attr = ATTR_HELPED
            rec_action = (
                f"Reuse bounded {arm_name} policy adjustment on {', '.join(changed_paths[:4])} "
                f"when cues {list(arm_cues[:3])} appear (paired delta={primary_delta:+.4f})."
            )
            avoid = ()
            confidence = "high"
        elif hard_ok and zero_reg_ok and acoustic_ok and abs(primary_delta) < min_evidence_delta - _FLOAT_EPS:
            attr = ATTR_NO_OBSERVED_EFFECT
            rec_action = (
                f"Skip repeating no-op {arm_name} tweak on {', '.join(changed_paths[:4])} "
                f"for cues {list(arm_cues[:3])} (paired delta={primary_delta:+.4f}, zero effect)."
            )
            avoid = ()
            confidence = "medium"
        else:
            items.append(
                ReflectionItem(
                    arm_name=arm_name,
                    attribution=ATTR_CONFOUNDED,
                    outcome=OUTCOME_NO_ENTRY,
                    reason=(
                        f"inconclusive paired signal (passed={passed}, delta={primary_delta:+.4f}, "
                        f"hard_ok={hard_ok}, zero_reg={zero_reg_ok}, acoustic_ok={acoustic_ok}) -> NO_ENTRY"
                    ),
                    entry=None,
                )
            )
            continue

        entry = HarnessingExperienceEntry(
            entry_id=_make_entry_id(round_id, "harness-only", arm_name, patch_sig, attr),
            timestamp_utc=now_iso(),
            round_id=round_id,
            mode="harness-only",
            track=arm_name,
            attribution=attr,
            confidence=confidence,
            cues=arm_cues,
            failure_clusters=base_clusters,
            changed_paths=changed_paths,
            policy_groups=policy_groups,
            primary_delta=round(primary_delta, 4),
            evidence_summary=comp_reasons or f"paired {arm_name} probe delta={primary_delta:+.4f}",
            recommended_action=rec_action,
            avoid_paths=avoid,
            patch_signature=patch_sig,
            paired_seeds=paired_seeds,
        )
        items.append(
            ReflectionItem(
                arm_name=arm_name,
                attribution=attr,
                outcome=OUTCOME_RECORDED,
                reason=f"isolated paired {arm_name} evidence classified as {attr} (delta={primary_delta:+.4f})",
                entry=entry,
            )
        )

    return items


def reflect_weight_round(
    round_report: Mapping[str, Any],
    *,
    min_evidence_delta: float = DEFAULT_MIN_EVIDENCE_DELTA,
) -> List[ReflectionItem]:
    """Reflect over a weight-track RSI round (`gates-only`, `backbone-only`, `full`) with strict `NO_ENTRY` gating."""
    round_id = int(round_report.get("round_id", 0))
    mode = str(round_report.get("mode") or "full")
    decision = str(round_report.get("decision") or "")

    if decision in ("BUDGET_EXHAUSTED", "BASELINE_INIT", "HUMAN_APPROVED", "HUMAN_REJECTED"):
        return [
            ReflectionItem(
                arm_name=mode,
                attribution=ATTR_CONFOUNDED,
                outcome=OUTCOME_NO_ENTRY,
                reason=f"non-evaluative ledger event decision={decision!r} -> NO_ENTRY",
                entry=None,
            )
        ]

    verdict = round_report.get("verdict_details")
    if not isinstance(verdict, Mapping):
        return [
            ReflectionItem(
                arm_name=mode,
                attribution=ATTR_CONFOUNDED,
                outcome=OUTCOME_NO_ENTRY,
                reason="missing paired verdict_details -> NO_ENTRY",
                entry=None,
            )
        ]

    # Gate 1: Comparability (judge + THX-02 + paired seeds)
    acoustic = round_report.get("acoustic_gate") if isinstance(round_report.get("acoustic_gate"), Mapping) else {}
    judge_comparable = bool(verdict.get("judge_comparable", True))
    acoustic_comparable = bool(acoustic.get("comparable", verdict.get("acoustic_gate_comparable", True)))
    paired_seeds_obj = round_report.get("paired_eval_seeds") if isinstance(round_report.get("paired_eval_seeds"), Mapping) else {}
    canary_seeds = tuple(int(s) for s in (paired_seeds_obj.get("rotating_canary_seeds") or ()))

    if not judge_comparable or not acoustic_comparable or not canary_seeds:
        return [
            ReflectionItem(
                arm_name=mode,
                attribution=ATTR_CONFOUNDED,
                outcome=OUTCOME_NO_ENTRY,
                reason=(
                    f"non-comparable weight evaluation (judge_comparable={judge_comparable}, "
                    f"acoustic_comparable={acoustic_comparable}, seeds={len(canary_seeds)}) -> NO_ENTRY"
                ),
                entry=None,
            )
        ]

    # Gate 2: Multi-variable confounding check
    phases = [str(p) for p in (round_report.get("phases_triggered") or ())]
    backbone_changed = ("phase_a" in phases) or ("phase_b" in phases)
    phase_c_changed = "phase_c" in phases
    pc_policy = round_report.get("phase_c_policy") if isinstance(round_report.get("phase_c_policy"), Mapping) else {}
    barge_frozen = pc_policy.get("barge_gate_frozen_from_champion") is True

    if mode == "full" or (backbone_changed and phase_c_changed and not barge_frozen):
        return [
            ReflectionItem(
                arm_name=mode,
                attribution=ATTR_CONFOUNDED,
                outcome=OUTCOME_NO_ENTRY,
                reason=(
                    f"multi-variable weight round (mode={mode}, phases={phases}, barge_frozen={barge_frozen}) "
                    "mixes backbone and gate updates simultaneously -> NO_ENTRY"
                ),
                entry=None,
            )
        ]

    clusters = tuple(
        sorted({
            str(c.get("cluster_id"))
            for c in (round_report.get("failure_clusters") or [])
            if isinstance(c, Mapping) and c.get("cluster_id")
        })
    )
    cues = _normalize_cues([f"cluster:{cid}" for cid in clusters] + [f"mode:{mode}"])
    changed_paths = tuple(f"weight_phase:{p}" for p in sorted(set(phases))) or (f"weight_mode:{mode}",)
    policy_groups = (mode,)
    patch_sig = compute_patch_signature(changed_paths, track=mode)

    scores = verdict.get("scores") if isinstance(verdict.get("scores"), Mapping) else {}
    delta_can = float(scores.get("delta_canary_composite", 0.0))
    delta_blind = float(scores.get("delta_blind_composite", 0.0))
    delta_timing = float(scores.get("delta_canary_timing", 0.0))
    primary_delta = round(max(delta_can, delta_blind, delta_timing if mode == "gates-only" else -1e9), 4)
    min_delta_obs = min(delta_can, delta_blind)

    hard_ok = bool(verdict.get("hard_guardrails_passed", True))
    zero_reg_ok = bool(verdict.get("zero_regression_passed", True))
    hist_ok = bool(verdict.get("historical_regression_passed", True))
    acoustic_ok = bool(verdict.get("acoustic_gate_passed", True))
    reasons_text = "; ".join(str(r) for r in (round_report.get("decision_reasons") or verdict.get("reasons") or ())[:3])

    if (not hard_ok) or (not zero_reg_ok) or (not hist_ok) or (not acoustic_ok) or (min_delta_obs <= -min_evidence_delta + _FLOAT_EPS):
        attr = ATTR_HURT
        rec_action = (
            f"Avoid repeating {mode} config on clusters {list(clusters[:3])}: "
            f"verified guardrail/regression failure ({reasons_text[:120]})."
        )
        avoid = changed_paths
        confidence = "high"
    elif decision in ("PROMOTED", "PENDING_HUMAN_SIGNOFF") and primary_delta >= min_evidence_delta - _FLOAT_EPS:
        attr = ATTR_HELPED
        rec_action = (
            f"{mode} training improved clusters {list(clusters[:3])} "
            f"(delta_canary={delta_can:+.4f}, delta_blind={delta_blind:+.4f}) with zero regressions."
        )
        avoid = ()
        confidence = "high"
    elif hard_ok and zero_reg_ok and hist_ok and acoustic_ok and abs(primary_delta) < min_evidence_delta - _FLOAT_EPS:
        attr = ATTR_NO_OBSERVED_EFFECT
        rec_action = (
            f"{mode} produced no measurable paired gain on clusters {list(clusters[:3])} "
            f"(delta_canary={delta_can:+.4f}, delta_blind={delta_blind:+.4f}); adjust synthesis focus."
        )
        avoid = ()
        confidence = "medium"
    else:
        return [
            ReflectionItem(
                arm_name=mode,
                attribution=ATTR_CONFOUNDED,
                outcome=OUTCOME_NO_ENTRY,
                reason=f"inconclusive weight-round evidence (decision={decision}, delta={primary_delta:+.4f}) -> NO_ENTRY",
                entry=None,
            )
        ]

    entry = HarnessingExperienceEntry(
        entry_id=_make_entry_id(round_id, mode, mode, patch_sig, attr),
        timestamp_utc=now_iso(),
        round_id=round_id,
        mode=mode,
        track=mode,
        attribution=attr,
        confidence=confidence,
        cues=cues,
        failure_clusters=clusters,
        changed_paths=changed_paths,
        policy_groups=policy_groups,
        primary_delta=primary_delta,
        evidence_summary=reasons_text or f"weight round {mode} delta={primary_delta:+.4f}",
        recommended_action=rec_action,
        avoid_paths=avoid,
        patch_signature=patch_sig,
        paired_seeds=canary_seeds,
    )
    return [
        ReflectionItem(
            arm_name=mode,
            attribution=attr,
            outcome=OUTCOME_RECORDED,
            reason=f"isolated paired {mode} evidence classified as {attr} (delta={primary_delta:+.4f})",
            entry=entry,
        )
    ]


def reflect_round_attribution(
    round_report: Mapping[str, Any],
    *,
    min_evidence_delta: float = DEFAULT_MIN_EVIDENCE_DELTA,
) -> List[ReflectionItem]:
    """Dispatch reflection attribution for either `harness-only` or weight-track RSI rounds."""
    mode = str(round_report.get("mode") or "")
    if mode == "harness-only" or "ppc_step_record" in round_report or "candidate_outcomes" in round_report:
        return reflect_harness_only_round(round_report, min_evidence_delta=min_evidence_delta)
    return reflect_weight_round(round_report, min_evidence_delta=min_evidence_delta)


class HarnessingExperienceStore:
    """Append-only, zero-leakage-enforced Harnessing experience store indexed by clusters & cues."""

    def __init__(self, rsi_root_or_path: Path = DEFAULT_RSI_ROOT) -> None:
        p = Path(rsi_root_or_path)
        if p.suffix == ".jsonl":
            self._path = p
        else:
            self._path = p / EXPERIENCE_FILENAME

    @property
    def path(self) -> Path:
        return self._path

    def append(
        self,
        entry: HarnessingExperienceEntry,
        *,
        extra_forbidden_norms: Optional[Set[str]] = None,
    ) -> HarnessingExperienceEntry:
        """Strictly validate attribution gate + zero-leakage and append one record to JSONL."""
        if entry.attribution not in VALID_ATTRIBUTIONS:
            raise ValueError(f"Unsupported attribution: {entry.attribution!r}")
        if entry.attribution == ATTR_CONFOUNDED:
            raise ValueError(
                "Refusing to persist `confounded` attribution into HarnessingExperienceStore (must be NO_ENTRY)"
            )
        payload = entry.to_dict()
        validate_experience_zero_leakage(
            payload,
            context=f"harnessing_experience:{entry.entry_id}",
            extra_forbidden_norms=extra_forbidden_norms,
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return entry

    def read_all(self) -> List[HarnessingExperienceEntry]:
        """Load all append-only experience entries in chronological order."""
        if not self._path.is_file():
            return []
        entries: List[HarnessingExperienceEntry] = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            entries.append(HarnessingExperienceEntry.from_dict(json.loads(s)))
        return entries

    def reflect_and_record(
        self,
        round_report: Mapping[str, Any],
        *,
        min_evidence_delta: float = DEFAULT_MIN_EVIDENCE_DELTA,
        extra_forbidden_norms: Optional[Set[str]] = None,
    ) -> ReflectionSummary:
        """Run reflection attribution on a round report and persist only verified, leakage-free entries."""
        round_id = int(round_report.get("round_id", 0))
        mode = str(round_report.get("mode") or "harness-only")
        raw_items = reflect_round_attribution(round_report, min_evidence_delta=min_evidence_delta)

        final_items: List[ReflectionItem] = []
        counts: Dict[str, int] = {k: 0 for k in VALID_ATTRIBUTIONS}
        recorded = 0
        no_entry = 0

        for it in raw_items:
            counts[it.attribution] = counts.get(it.attribution, 0) + 1
            if it.outcome == OUTCOME_RECORDED and it.entry is not None:
                try:
                    self.append(it.entry, extra_forbidden_norms=extra_forbidden_norms)
                except LeakageError as exc:
                    final_items.append(
                        ReflectionItem(
                            arm_name=it.arm_name,
                            attribution=ATTR_CONFOUNDED,
                            outcome=OUTCOME_NO_ENTRY,
                            reason=f"blocked by blind-benchmark zero-leakage gate -> NO_ENTRY: {exc}",
                            entry=None,
                        )
                    )
                    counts[it.attribution] = max(0, counts.get(it.attribution, 1) - 1)
                    counts[ATTR_CONFOUNDED] = counts.get(ATTR_CONFOUNDED, 0) + 1
                    no_entry += 1
                else:
                    final_items.append(it)
                    recorded += 1
            else:
                final_items.append(it)
                no_entry += 1

        return ReflectionSummary(
            round_id=round_id,
            mode=mode,
            items=tuple(final_items),
            recorded_count=recorded,
            no_entry_count=no_entry,
            attributions_by_label=counts,
        )

    def retrieve(
        self,
        *,
        failure_clusters: Sequence[str] = (),
        cues: Sequence[str] = (),
        target_paths: Sequence[str] = (),
        max_per_category: int = 5,
    ) -> ExperienceRetrievalResult:
        """Retrieve high-confidence `helped`, `hurt`, and `no_observed_effect` lessons matching clusters/cues."""
        q_clusters = tuple(sorted({str(c).strip() for c in failure_clusters if str(c).strip()}))
        q_cues = _normalize_cues(cues)
        q_paths = {str(p).strip() for p in target_paths if str(p).strip()}
        q_cluster_set = set(q_clusters)
        q_cue_set = set(q_cues)

        all_entries = self.read_all()
        scored: List[Tuple[int, int, int, HarnessingExperienceEntry]] = []

        for idx, e in enumerate(all_entries):
            if e.attribution == ATTR_CONFOUNDED:
                continue
            overlap = 0
            if q_cluster_set:
                overlap += 3 * len(q_cluster_set & set(e.failure_clusters))
            if q_cue_set:
                overlap += 2 * len(q_cue_set & set(e.cues))
            if q_paths:
                overlap += 2 * len(q_paths & (set(e.changed_paths) | set(e.avoid_paths)))
            # If caller passed filters, require positive overlap; if no filters, return recent high-confidence entries.
            if (q_cluster_set or q_cue_set or q_paths) and overlap == 0:
                continue
            conf_rank = 2 if e.confidence == "high" else 1
            scored.append((overlap, conf_rank, idx, e))

        scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)

        helpful: List[HarnessingExperienceEntry] = []
        avoid: List[HarnessingExperienceEntry] = []
        no_effect: List[HarnessingExperienceEntry] = []

        for _, _, _, e in scored:
            if e.attribution == ATTR_HELPED and len(helpful) < max_per_category:
                helpful.append(e)
            elif e.attribution == ATTR_HURT and len(avoid) < max_per_category:
                avoid.append(e)
            elif e.attribution == ATTR_NO_OBSERVED_EFFECT and len(no_effect) < max_per_category:
                no_effect.append(e)

        avoid_paths_set: Set[str] = set()
        avoid_sigs_set: Set[str] = set()
        for e in avoid:
            avoid_paths_set.update(e.avoid_paths or e.changed_paths)
            if e.patch_signature:
                avoid_sigs_set.add(e.patch_signature)

        lines: List[str] = []
        if helpful:
            lines.append("历史已验证有效经验（优先复用）：")
            for e in helpful[:3]:
                lines.append(f"- [helped r{e.round_id}/{e.track}] {e.recommended_action}")
        if avoid:
            lines.append("历史已验证负向禁区（严禁重复）：")
            for e in avoid[:3]:
                lines.append(f"- [hurt r{e.round_id}/{e.track}] {e.recommended_action}")
        if no_effect:
            lines.append("历史无增益改动（避免无效重复）：")
            for e in no_effect[:2]:
                lines.append(f"- [no_observed_effect r{e.round_id}/{e.track}] {e.recommended_action}")
        guidance = "\n".join(lines)
        if guidance:
            validate_experience_zero_leakage(guidance, context="harnessing_experience_prompt_guidance")

        return ExperienceRetrievalResult(
            query_clusters=q_clusters,
            query_cues=q_cues,
            helpful_lessons=tuple(helpful),
            avoid_lessons=tuple(avoid),
            no_effect_lessons=tuple(no_effect),
            avoid_paths=tuple(sorted(avoid_paths_set)),
            avoid_patch_signatures=tuple(sorted(avoid_sigs_set)),
            prompt_guidance=guidance,
        )
