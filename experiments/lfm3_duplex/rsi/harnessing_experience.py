#!/usr/bin/env python3
"""Evidence-gated SIM + ReHarness + GUARD Soft-HURT Experience Store for cross-round RSI learning.

Upgrades `#151` Harnessing experience management into a three-pillar deep module:
  1. **SIM (Structured Root-Cause Index)**:
       - Indexes every experience entry under a canonical 7-tier failure root-cause taxonomy:
         `acoustic_frontend`, `gate_timing`, `tool_routing`, `clause_tts`, `backbone_asr`,
         `escalation_timeout`, `other`.
       - Preserves `edit_rationale`, `expected_effect`, `observed_effect`, and `eval_context`
         so retrieval can reason over *why* a change was tried and *what* actually happened.
  2. **ReHarness Grounded Backward Revision**:
       - Replaces pure append-only static rules with event-sourced grounded backward revision:
         when subsequent isolated trajectories provide new evidence about retrieved experiences,
         callers can `downweight`, `update`, or `supersede` prior entries while preserving an
         immutable, zero-leakage `ExperienceRevisionRecord` audit trail.
  3. **GUARD Soft-HURT Directional Regret Gate**:
       - Separates new regressions (`delta_hurt >= 0`) from unresolved target gaps
         (`delta_gap >= 0`) and aggregates weighted active historical soft-hurt penalties,
         blocking candidates whose net gain does not cover directional regret instead of
         relying on brittle binary permanent bans.
  4. **Ironclad Safety Invariants**:
       - `confounded -> NO_ENTRY` gate remains strictly enforced (`ATTR_CONFOUNDED` never persisted).
       - Blind-benchmark zero-leakage (`rsi_ledger.assert_zero_leakage`) is enforced on every
         entry, every revision audit record, and every rendered prompt guidance string.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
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


EXPERIENCE_SCHEMA_VERSION: str = "lfm3-duplex-harnessing-experience-v2"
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

# SIM 7-tier root-cause hierarchy
ROOT_CAUSE_ACOUSTIC_FRONTEND: str = "acoustic_frontend"
ROOT_CAUSE_GATE_TIMING: str = "gate_timing"
ROOT_CAUSE_TOOL_ROUTING: str = "tool_routing"
ROOT_CAUSE_CLAUSE_TTS: str = "clause_tts"
ROOT_CAUSE_BACKBONE_ASR: str = "backbone_asr"
ROOT_CAUSE_ESCALATION_TIMEOUT: str = "escalation_timeout"
ROOT_CAUSE_OTHER: str = "other"
VALID_ROOT_CAUSES: Tuple[str, ...] = (
    ROOT_CAUSE_ACOUSTIC_FRONTEND,
    ROOT_CAUSE_GATE_TIMING,
    ROOT_CAUSE_TOOL_ROUTING,
    ROOT_CAUSE_CLAUSE_TTS,
    ROOT_CAUSE_BACKBONE_ASR,
    ROOT_CAUSE_ESCALATION_TIMEOUT,
    ROOT_CAUSE_OTHER,
)

# ReHarness lifecycle states & actions
STATUS_ACTIVE: str = "active"
STATUS_DOWNWEIGHTED: str = "downweighted"
STATUS_SUPERSEDED: str = "superseded"
VALID_ENTRY_STATUSES: Tuple[str, ...] = (
    STATUS_ACTIVE,
    STATUS_DOWNWEIGHTED,
    STATUS_SUPERSEDED,
)

REVISION_DOWNWEIGHT: str = "downweight"
REVISION_UPDATE: str = "update"
REVISION_SUPERSEDE: str = "supersede"
VALID_REVISION_ACTIONS: Tuple[str, ...] = (
    REVISION_DOWNWEIGHT,
    REVISION_UPDATE,
    REVISION_SUPERSEDE,
)

# GUARD Soft-HURT verdicts
GUARD_ALLOW: str = "ALLOW"
GUARD_BLOCK_SOFT_HURT: str = "BLOCK_SOFT_HURT"
GUARD_BLOCK_HARD_GUARDRAIL: str = "BLOCK_HARD_GUARDRAIL"
GUARD_CONFOUNDED_NO_ENTRY: str = "CONFOUNDED_NO_ENTRY"

DEFAULT_MIN_EVIDENCE_DELTA: float = 0.010
MAX_ISOLATED_POLICY_GROUPS: int = 2
_FLOAT_EPS: float = 1e-9

# Deterministic keyword rules for SIM 7-tier root-cause classification (ordered by specificity)
_ROOT_CAUSE_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        ROOT_CAUSE_TOOL_ROUTING,
        (
            "tool_router",
            "route_misclassification",
            "custom_tool",
            "delegate_background",
            "tool_call",
            "tool_routing",
        ),
    ),
    (
        ROOT_CAUSE_ESCALATION_TIMEOUT,
        (
            "model_escalation",
            "escalation_timeout",
            "escalation",
            "context_classifier",
            "context_directives",
            "backend.",
            "timeout",
            "timr",
            "interface_mismatch",
        ),
    ),
    (
        ROOT_CAUSE_CLAUSE_TTS,
        (
            "clause_audio",
            "pronunciation",
            "fillers",
            "overlong_clause",
            "comma_pause",
            "sentence_pause",
            "pause_cv",
            "pacing",
            "ttfa",
            "clause_tts",
            "tts",
        ),
    ),
    (
        ROOT_CAUSE_ACOUSTIC_FRONTEND,
        (
            "acoustic_frontend",
            "acoustic_dsp",
            "acoustic_thx02",
            "thx02",
            "live_mic",
            "zero_gap",
            "seg_rms_std",
            "tail_cutoff",
            "clipping",
            "prosody:",
            "uplink_dropped",
            "snr",
        ),
    ),
    (
        ROOT_CAUSE_GATE_TIMING,
        (
            "gate_timing",
            "backchannel",
            "barge_in",
            "hesitation",
            "early_onset",
            "silence_f1",
            "false_speak",
            "side_talk",
            "gates-only",
            "phase_c",
            "floor_grab",
        ),
    ),
    (
        ROOT_CAUSE_BACKBONE_ASR,
        (
            "backbone_asr",
            "dialogue.",
            "align_cer",
            "asr_cer",
            "gibberish",
            "repetition",
            "multi_constraint",
            "phase_a",
            "phase_b",
            "backbone",
            "semantic",
            "preference:tone",
            "preference:conciseness",
        ),
    ),
)


def classify_root_cause(
    *,
    changed_paths: Sequence[str] = (),
    cues: Sequence[str] = (),
    failure_clusters: Sequence[str] = (),
    evidence_summary: str = "",
    explicit_root_cause: Optional[str] = None,
) -> str:
    """Deterministically map policy paths, cues, failure clusters, and evidence into the SIM 7-tier taxonomy."""
    if explicit_root_cause:
        cand = str(explicit_root_cause).strip().lower()
        if cand in VALID_ROOT_CAUSES:
            return cand
        raise ValueError(
            f"Invalid root_cause {explicit_root_cause!r}; expected one of {VALID_ROOT_CAUSES}"
        )

    tokens_ordered: List[str] = [
        *[str(p).lower() for p in changed_paths],
        *[str(c).lower() for c in failure_clusters],
        *[str(q).lower() for q in cues],
        str(evidence_summary or "").lower(),
    ]
    joined = " | ".join(t for t in tokens_ordered if t)
    if not joined:
        return ROOT_CAUSE_OTHER

    scores: Dict[str, int] = {}
    for root_cause, keywords in _ROOT_CAUSE_RULES:
        hits = 0
        for kw in keywords:
            if kw in joined:
                # Path/cluster exact match carries extra weight
                if any(kw in str(p).lower() for p in changed_paths):
                    hits += 3
                elif any(kw in str(c).lower() for c in failure_clusters):
                    hits += 2
                else:
                    hits += 1
        if hits > 0:
            scores[root_cause] = hits

    if not scores:
        return ROOT_CAUSE_OTHER
    # Highest score wins; ties broken by canonical _ROOT_CAUSE_RULES precedence
    precedence = {rc: idx for idx, (rc, _) in enumerate(_ROOT_CAUSE_RULES)}
    return max(scores.items(), key=lambda kv: (kv[1], -precedence[kv[0]]))[0]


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
    """Assert that NO string anywhere in an experience entry, revision, or guidance leaks locked blind data."""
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
    """One verified, zero-leakage SIM-indexed experience record supporting ReHarness & GUARD Soft-HURT."""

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
    # SIM root-cause index + rationale / expected-vs-observed / eval_context
    root_cause: str = ""
    edit_rationale: str = ""
    expected_effect: str = ""
    observed_effect: str = ""
    eval_context: Dict[str, Any] = field(default_factory=dict)
    # ReHarness revision lifecycle + GUARD Soft-HURT regret accounting
    status: str = STATUS_ACTIVE
    weight: float = 1.0
    superseded_by: Optional[str] = None
    revision_count: int = 0
    soft_hurt_penalty: float = 0.0
    delta_hurt: float = 0.0
    delta_gap: float = 0.0

    def __post_init__(self) -> None:
        if self.attribution not in VALID_ATTRIBUTIONS:
            raise ValueError(f"Invalid attribution {self.attribution!r}; expected one of {VALID_ATTRIBUTIONS}")
        if self.status not in VALID_ENTRY_STATUSES:
            raise ValueError(f"Invalid status {self.status!r}; expected one of {VALID_ENTRY_STATUSES}")
        resolved_rc = classify_root_cause(
            changed_paths=self.changed_paths,
            cues=self.cues,
            failure_clusters=self.failure_clusters,
            evidence_summary=self.evidence_summary,
            explicit_root_cause=self.root_cause or None,
        )
        object.__setattr__(self, "root_cause", resolved_rc)
        w = float(self.weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Entry weight must be finite >= 0.0, got {self.weight!r}")
        object.__setattr__(self, "weight", round(w, 4))
        dh = max(0.0, float(self.delta_hurt))
        dg = max(0.0, float(self.delta_gap))
        if not (math.isfinite(dh) and math.isfinite(dg)):
            raise ValueError("delta_hurt and delta_gap must be finite")
        object.__setattr__(self, "delta_hurt", round(dh, 4))
        object.__setattr__(self, "delta_gap", round(dg, 4))
        shp = float(self.soft_hurt_penalty)
        if not math.isfinite(shp) or shp < 0.0:
            raise ValueError(f"soft_hurt_penalty must be finite >= 0.0, got {self.soft_hurt_penalty!r}")
        if self.attribution == ATTR_HURT and shp == 0.0 and self.status != STATUS_SUPERSEDED:
            # Derive sensible default directional regret penalty from measured delta_hurt / primary_delta
            base_pen = dh if dh > 0.0 else max(DEFAULT_MIN_EVIDENCE_DELTA, abs(min(0.0, float(self.primary_delta))))
            shp = round(max(DEFAULT_MIN_EVIDENCE_DELTA, base_pen), 4)
        object.__setattr__(self, "soft_hurt_penalty", round(shp, 4))
        if not self.observed_effect:
            object.__setattr__(
                self,
                "observed_effect",
                f"{self.attribution} (primary_delta={float(self.primary_delta):+.4f}, "
                f"delta_hurt={dh:.4f}, delta_gap={dg:.4f})",
            )
        object.__setattr__(self, "eval_context", dict(self.eval_context))

    @property
    def is_superseded(self) -> bool:
        return self.status == STATUS_SUPERSEDED

    @property
    def effective_soft_hurt_penalty(self) -> float:
        if self.is_superseded or self.attribution != ATTR_HURT:
            return 0.0
        return round(self.soft_hurt_penalty * self.weight, 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_type": "entry",
            "schema_version": self.schema_version,
            "entry_id": self.entry_id,
            "timestamp_utc": self.timestamp_utc,
            "round_id": int(self.round_id),
            "mode": self.mode,
            "track": self.track,
            "attribution": self.attribution,
            "confidence": self.confidence,
            "root_cause": self.root_cause,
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
            "edit_rationale": self.edit_rationale,
            "expected_effect": self.expected_effect,
            "observed_effect": self.observed_effect,
            "eval_context": dict(self.eval_context),
            "status": self.status,
            "weight": round(float(self.weight), 4),
            "superseded_by": self.superseded_by,
            "revision_count": int(self.revision_count),
            "soft_hurt_penalty": round(float(self.soft_hurt_penalty), 4),
            "delta_hurt": round(float(self.delta_hurt), 4),
            "delta_gap": round(float(self.delta_gap), 4),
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
            root_cause=str(raw.get("root_cause") or ""),
            edit_rationale=str(raw.get("edit_rationale") or ""),
            expected_effect=str(raw.get("expected_effect") or ""),
            observed_effect=str(raw.get("observed_effect") or ""),
            eval_context=dict(raw.get("eval_context") or {}),
            status=str(raw.get("status") or STATUS_ACTIVE),
            weight=float(raw.get("weight", 1.0)),
            superseded_by=str(raw["superseded_by"]) if raw.get("superseded_by") else None,
            revision_count=int(raw.get("revision_count", 0)),
            soft_hurt_penalty=float(raw.get("soft_hurt_penalty", 0.0)),
            delta_hurt=float(raw.get("delta_hurt", 0.0)),
            delta_gap=float(raw.get("delta_gap", 0.0)),
        )


@dataclass(frozen=True)
class ExperienceRevisionRecord:
    """Immutable ReHarness backward-revision audit trail record grounded in new trajectory evidence."""

    revision_id: str
    timestamp_utc: str
    target_entry_id: str
    action: str  # "downweight" | "update" | "supersede"
    evidence_round_id: int
    evidence_source: str
    evidence_summary: str
    reason: str
    previous_weight: float
    new_weight: float
    previous_status: str
    new_status: str
    superseded_by: Optional[str] = None
    updated_fields: Dict[str, Any] = field(default_factory=dict)
    record_type: str = "revision"
    schema_version: str = EXPERIENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.action not in VALID_REVISION_ACTIONS:
            raise ValueError(
                f"Invalid revision action {self.action!r}; expected one of {VALID_REVISION_ACTIONS}"
            )
        if not str(self.evidence_source).strip():
            raise ValueError("ReHarness revision requires a non-empty grounded `evidence_source`")
        if not str(self.evidence_summary).strip():
            raise ValueError("ReHarness revision requires a non-empty grounded `evidence_summary`")
        object.__setattr__(self, "updated_fields", dict(self.updated_fields))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_type": "revision",
            "schema_version": self.schema_version,
            "revision_id": self.revision_id,
            "timestamp_utc": self.timestamp_utc,
            "target_entry_id": self.target_entry_id,
            "action": self.action,
            "evidence_round_id": int(self.evidence_round_id),
            "evidence_source": self.evidence_source,
            "evidence_summary": self.evidence_summary,
            "reason": self.reason,
            "previous_weight": round(float(self.previous_weight), 4),
            "new_weight": round(float(self.new_weight), 4),
            "previous_status": self.previous_status,
            "new_status": self.new_status,
            "superseded_by": self.superseded_by,
            "updated_fields": dict(self.updated_fields),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExperienceRevisionRecord":
        return cls(
            schema_version=str(raw.get("schema_version") or EXPERIENCE_SCHEMA_VERSION),
            revision_id=str(raw["revision_id"]),
            timestamp_utc=str(raw.get("timestamp_utc") or ""),
            target_entry_id=str(raw["target_entry_id"]),
            action=str(raw["action"]),
            evidence_round_id=int(raw.get("evidence_round_id", 0)),
            evidence_source=str(raw["evidence_source"]),
            evidence_summary=str(raw["evidence_summary"]),
            reason=str(raw.get("reason") or ""),
            previous_weight=float(raw.get("previous_weight", 1.0)),
            new_weight=float(raw.get("new_weight", 1.0)),
            previous_status=str(raw.get("previous_status") or STATUS_ACTIVE),
            new_status=str(raw.get("new_status") or STATUS_ACTIVE),
            superseded_by=str(raw["superseded_by"]) if raw.get("superseded_by") else None,
            updated_fields=dict(raw.get("updated_fields") or {}),
        )


def apply_revision_to_entry(
    entry: HarnessingExperienceEntry,
    revision: ExperienceRevisionRecord,
) -> HarnessingExperienceEntry:
    """Pure event-sourcing fold: apply one `ExperienceRevisionRecord` onto an experience entry."""
    updates: Dict[str, Any] = {
        "weight": round(float(revision.new_weight), 4),
        "status": revision.new_status,
        "superseded_by": revision.superseded_by if revision.superseded_by is not None else entry.superseded_by,
        "revision_count": entry.revision_count + 1,
    }
    uf = revision.updated_fields
    if "observed_effect" in uf and uf["observed_effect"]:
        updates["observed_effect"] = str(uf["observed_effect"])
    if "recommended_action" in uf and uf["recommended_action"]:
        updates["recommended_action"] = str(uf["recommended_action"])
    if "soft_hurt_penalty" in uf and uf["soft_hurt_penalty"] is not None:
        updates["soft_hurt_penalty"] = max(0.0, round(float(uf["soft_hurt_penalty"]), 4))
    elif revision.action == REVISION_SUPERSEDE:
        updates["soft_hurt_penalty"] = 0.0
    elif revision.action == REVISION_DOWNWEIGHT and entry.previous_weight_scale(revision) is not None:
        scale = entry.previous_weight_scale(revision)
        assert scale is not None
        updates["soft_hurt_penalty"] = round(entry.soft_hurt_penalty * scale, 4)
    if "eval_context" in uf and isinstance(uf["eval_context"], Mapping):
        merged_ctx = dict(entry.eval_context)
        merged_ctx.update(dict(uf["eval_context"]))
        updates["eval_context"] = merged_ctx
    return replace(entry, **updates)


# Attach helper method cleanly without polluting dataclass fields
def _entry_weight_scale(entry: HarnessingExperienceEntry, revision: ExperienceRevisionRecord) -> Optional[float]:
    if revision.previous_weight <= _FLOAT_EPS:
        return None
    return max(0.0, min(1.0, float(revision.new_weight) / float(revision.previous_weight)))


HarnessingExperienceEntry.previous_weight_scale = _entry_weight_scale  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# GUARD Soft-HURT directional regret gate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GuardSoftHurtPolicy:
    """Directional regret policy separating new regressions (`delta_hurt`) from unresolved gaps (`delta_gap`)."""

    regret_lambda: float = 2.0
    gap_weight: float = 0.25
    historical_penalty_weight: float = 0.50
    min_net_utility: float = 0.0
    max_single_axis_hurt: float = 0.030


DEFAULT_GUARD_SOFT_HURT_POLICY = GuardSoftHurtPolicy()


@dataclass(frozen=True)
class SoftHurtVerdict:
    """Structured GUARD Soft-HURT decision explaining directional gain vs regression regret vs unresolved gap."""

    allowed: bool
    verdict: str
    delta_gain: float
    delta_hurt: float
    delta_gap: float
    historical_soft_penalty: float
    effective_regret: float
    net_utility: float
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "verdict": self.verdict,
            "delta_gain": round(self.delta_gain, 4),
            "delta_hurt": round(self.delta_hurt, 4),
            "delta_gap": round(self.delta_gap, 4),
            "historical_soft_penalty": round(self.historical_soft_penalty, 4),
            "effective_regret": round(self.effective_regret, 4),
            "net_utility": round(self.net_utility, 4),
            "reasons": list(self.reasons),
        }


def compute_directional_regret_from_metrics(
    base_metrics: Mapping[str, float],
    cand_metrics: Mapping[str, float],
    *,
    lower_is_better: Sequence[str] = (
        "align_cer_mean",
        "all10_align_cer",
        "tts5_align_cer",
        "e09_asr_cer",
        "timr",
        "ttfa_first_audio_ms_p95",
        "barge_in_yield_ms_p95",
        "rtf_p95",
        "negative_barge_in_rate",
    ),
    target_goals: Optional[Mapping[str, float]] = None,
    metric_scales: Optional[Mapping[str, float]] = None,
) -> Tuple[float, float, float, float]:
    """Compute `(delta_gain, delta_hurt, delta_gap, max_axis_hurt)` from paired metric dicts.

    - `delta_gain`: total normalized improvement where candidate strictly beat base.
    - `delta_hurt`: total normalized NEW regression where candidate got strictly worse than base.
    - `delta_gap`: remaining shortfall to `target_goals` on axes that did NOT regress vs base
      (so unresolved gaps are never falsely conflated with new regressions!).
    """
    lib_set = {str(k).strip().lower() for k in lower_is_better}
    scales = dict(metric_scales or {})
    scales.setdefault("ttfa_first_audio_ms_p95", 1000.0)
    scales.setdefault("barge_in_yield_ms_p95", 1000.0)
    goals = dict(target_goals or {})

    total_gain = 0.0
    total_hurt = 0.0
    total_gap = 0.0
    max_axis_hurt = 0.0

    for k in sorted(set(base_metrics.keys()) & set(cand_metrics.keys())):
        bv = float(base_metrics[k])
        cv = float(cand_metrics[k])
        if not (math.isfinite(bv) and math.isfinite(cv)):
            raise ValueError(f"Non-finite metric `{k}` in directional regret calculation")
        scale = max(1e-6, float(scales.get(k, 1.0)))
        is_lower = k.strip().lower() in lib_set or k.strip().lower().endswith(("_cer", "_ms", "_rate", "_loss"))
        signed_delta = (bv - cv) / scale if is_lower else (cv - bv) / scale
        if signed_delta > _FLOAT_EPS:
            total_gain += signed_delta
        elif signed_delta < -_FLOAT_EPS:
            hurt = -signed_delta
            total_hurt += hurt
            max_axis_hurt = max(max_axis_hurt, hurt)

        if k in goals and signed_delta >= -_FLOAT_EPS:
            gv = float(goals[k])
            gap = ((cv - gv) / scale) if is_lower else ((gv - cv) / scale)
            if gap > _FLOAT_EPS:
                total_gap += gap

    return (
        round(total_gain, 4),
        round(total_hurt, 4),
        round(total_gap, 4),
        round(max_axis_hurt, 4),
    )


def evaluate_guard_soft_hurt(
    *,
    delta_gain: float,
    delta_hurt: float,
    delta_gap: float = 0.0,
    max_axis_hurt: Optional[float] = None,
    hard_guardrails_passed: bool = True,
    comparable: bool = True,
    changed_paths: Sequence[str] = (),
    root_cause: Optional[str] = None,
    experience_retrieval: Optional["ExperienceRetrievalResult"] = None,
    policy: GuardSoftHurtPolicy = DEFAULT_GUARD_SOFT_HURT_POLICY,
) -> SoftHurtVerdict:
    """Evaluate GUARD Soft-HURT directional regret gate.

    Blocks candidates when:
      1. Evaluation is non-comparable (`CONFOUNDED_NO_ENTRY`),
      2. Any hard guardrail failed (`BLOCK_HARD_GUARDRAIL`),
      3. Single-axis new regression exceeds `max_single_axis_hurt`, OR
      4. Net utility `delta_gain - (lambda * delta_hurt + gap_weight * delta_gap + hist_weight * hist_penalty)`
         fails to exceed `policy.min_net_utility`.

    Unlike brittle permanent hard-bans, a historically penalized path can recover when
    new evidence achieves net gain covering the weighted soft penalty OR when ReHarness
    downweights / supersedes the stale `hurt` experience.
    """
    dgain = float(delta_gain)
    dhurt = max(0.0, float(delta_hurt))
    dgap = max(0.0, float(delta_gap))
    if not (math.isfinite(dgain) and math.isfinite(dhurt) and math.isfinite(dgap)):
        return SoftHurtVerdict(
            allowed=False,
            verdict=GUARD_CONFOUNDED_NO_ENTRY,
            delta_gain=0.0,
            delta_hurt=0.0,
            delta_gap=0.0,
            historical_soft_penalty=0.0,
            effective_regret=0.0,
            net_utility=0.0,
            reasons=("non-finite delta_gain/delta_hurt/delta_gap -> fail-closed",),
        )

    if not comparable:
        return SoftHurtVerdict(
            allowed=False,
            verdict=GUARD_CONFOUNDED_NO_ENTRY,
            delta_gain=dgain,
            delta_hurt=dhurt,
            delta_gap=dgap,
            historical_soft_penalty=0.0,
            effective_regret=0.0,
            net_utility=0.0,
            reasons=("non-comparable paired evidence -> GUARD CONFOUNDED_NO_ENTRY",),
        )

    if not hard_guardrails_passed:
        return SoftHurtVerdict(
            allowed=False,
            verdict=GUARD_BLOCK_HARD_GUARDRAIL,
            delta_gain=dgain,
            delta_hurt=dhurt,
            delta_gap=dgap,
            historical_soft_penalty=0.0,
            effective_regret=round(policy.regret_lambda * dhurt, 4),
            net_utility=round(dgain - policy.regret_lambda * dhurt, 4),
            reasons=("hard guardrail failure supersedes Soft-HURT utility",),
        )

    # Compute weighted active historical soft-hurt prior for matching paths / root_cause
    hist_pen = 0.0
    if experience_retrieval is not None:
        path_penalties = [
            float(experience_retrieval.soft_hurt_penalties.get(p, 0.0))
            for p in changed_paths
            if p in experience_retrieval.soft_hurt_penalties
        ]
        if path_penalties:
            hist_pen = max(path_penalties)
        elif root_cause and root_cause in experience_retrieval.root_cause_soft_penalties:
            hist_pen = float(experience_retrieval.root_cause_soft_penalties[root_cause])

    eff_regret = round(
        policy.regret_lambda * dhurt
        + policy.gap_weight * dgap
        + policy.historical_penalty_weight * hist_pen,
        4,
    )
    net_utility = round(dgain - eff_regret, 4)
    worst_hurt = dhurt if max_axis_hurt is None else max(0.0, float(max_axis_hurt))

    reasons: List[str] = []
    if worst_hurt > policy.max_single_axis_hurt + _FLOAT_EPS:
        reasons.append(
            f"GUARD Soft-HURT blocked: single-axis new regression {worst_hurt:.4f} > "
            f"max_single_axis_hurt={policy.max_single_axis_hurt:.4f} (delta_gain={dgain:+.4f}, delta_gap={dgap:.4f})"
        )
        return SoftHurtVerdict(
            allowed=False,
            verdict=GUARD_BLOCK_SOFT_HURT,
            delta_gain=dgain,
            delta_hurt=dhurt,
            delta_gap=dgap,
            historical_soft_penalty=round(hist_pen, 4),
            effective_regret=eff_regret,
            net_utility=net_utility,
            reasons=tuple(reasons),
        )

    if net_utility <= policy.min_net_utility + _FLOAT_EPS:
        reasons.append(
            f"GUARD Soft-HURT blocked: net_utility={net_utility:+.4f} <= {policy.min_net_utility:.4f} "
            f"(delta_gain={dgain:+.4f}, delta_hurt={dhurt:.4f}, delta_gap={dgap:.4f}, "
            f"hist_penalty={hist_pen:.4f}, eff_regret={eff_regret:.4f})"
        )
        return SoftHurtVerdict(
            allowed=False,
            verdict=GUARD_BLOCK_SOFT_HURT,
            delta_gain=dgain,
            delta_hurt=dhurt,
            delta_gap=dgap,
            historical_soft_penalty=round(hist_pen, 4),
            effective_regret=eff_regret,
            net_utility=net_utility,
            reasons=tuple(reasons),
        )

    reasons.append(
        f"GUARD Soft-HURT allowed: net_utility={net_utility:+.4f} covers regret={eff_regret:.4f} "
        f"(delta_gain={dgain:+.4f}, delta_hurt={dhurt:.4f}, delta_gap={dgap:.4f}, hist_penalty={hist_pen:.4f})"
    )
    return SoftHurtVerdict(
        allowed=True,
        verdict=GUARD_ALLOW,
        delta_gain=dgain,
        delta_hurt=dhurt,
        delta_gap=dgap,
        historical_soft_penalty=round(hist_pen, 4),
        effective_regret=eff_regret,
        net_utility=net_utility,
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# Reflection structures & attribution functions
# ---------------------------------------------------------------------------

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
            "root_cause": self.entry.root_cause if self.entry is not None else None,
        }


@dataclass(frozen=True)
class ReflectionSummary:
    """Structured outcome of reflecting over one RSI round (including ReHarness revisions)."""

    round_id: int
    mode: str
    items: Tuple[ReflectionItem, ...]
    recorded_count: int
    no_entry_count: int
    attributions_by_label: Dict[str, int]
    revisions: Tuple[ExperienceRevisionRecord, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_id": self.round_id,
            "mode": self.mode,
            "recorded_count": self.recorded_count,
            "no_entry_count": self.no_entry_count,
            "attributions_by_label": dict(self.attributions_by_label),
            "items": [it.to_dict() for it in self.items],
            "revisions": [r.to_dict() for r in self.revisions],
        }


@dataclass(frozen=True)
class ExperienceRetrievalResult:
    """Sanitized SIM-indexed historical guidance retrieved for active root causes, clusters & cues."""

    query_clusters: Tuple[str, ...]
    query_cues: Tuple[str, ...]
    helpful_lessons: Tuple[HarnessingExperienceEntry, ...]
    avoid_lessons: Tuple[HarnessingExperienceEntry, ...]
    no_effect_lessons: Tuple[HarnessingExperienceEntry, ...]
    avoid_paths: Tuple[str, ...]
    avoid_patch_signatures: Tuple[str, ...]
    prompt_guidance: str
    query_root_causes: Tuple[str, ...] = ()
    root_cause_index: Dict[str, Tuple[HarnessingExperienceEntry, ...]] = field(default_factory=dict)
    soft_hurt_penalties: Dict[str, float] = field(default_factory=dict)
    root_cause_soft_penalties: Dict[str, float] = field(default_factory=dict)
    superseded_excluded_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_clusters": list(self.query_clusters),
            "query_cues": list(self.query_cues),
            "query_root_causes": list(self.query_root_causes),
            "helpful_count": len(self.helpful_lessons),
            "avoid_count": len(self.avoid_lessons),
            "no_effect_count": len(self.no_effect_lessons),
            "helpful_lessons": [e.to_dict() for e in self.helpful_lessons],
            "avoid_lessons": [e.to_dict() for e in self.avoid_lessons],
            "no_effect_lessons": [e.to_dict() for e in self.no_effect_lessons],
            "avoid_paths": list(self.avoid_paths),
            "avoid_patch_signatures": list(self.avoid_patch_signatures),
            "soft_hurt_penalties": dict(self.soft_hurt_penalties),
            "root_cause_soft_penalties": dict(self.root_cause_soft_penalties),
            "root_cause_counts": {k: len(v) for k, v in self.root_cause_index.items()},
            "superseded_excluded_count": self.superseded_excluded_count,
            "prompt_guidance": self.prompt_guidance,
        }


def _make_entry_id(round_id: int, mode: str, arm_name: str, patch_sig: str, attribution: str) -> str:
    raw = f"r{round_id}:{mode}:{arm_name}:{patch_sig}:{attribution}"
    return f"exp_r{round_id:02d}_{arm_name}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:8]}"


def _make_revision_id(target_entry_id: str, action: str, evidence_round_id: int, evidence_source: str, seq: int) -> str:
    raw = f"{target_entry_id}:{action}:r{evidence_round_id}:{evidence_source}:{seq}"
    return f"rev_r{evidence_round_id:02d}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:10]}"


def reflect_harness_only_round(
    round_report: Mapping[str, Any],
    *,
    min_evidence_delta: float = DEFAULT_MIN_EVIDENCE_DELTA,
) -> List[ReflectionItem]:
    """Reflect over a `harness-only` round report or `ppc_step_record` with strict `NO_ENTRY` gating & SIM tagging."""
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
        edit_rationale = str((prop or {}).get("rationale") or "")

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
        soft_hurt_info = comp.get("soft_hurt") if isinstance(comp.get("soft_hurt"), Mapping) else {}
        delta_hurt = float(soft_hurt_info.get("delta_hurt", max(0.0, -primary_delta)))
        delta_gap = float(soft_hurt_info.get("delta_gap", max(0.0, min_evidence_delta - max(0.0, primary_delta))))

        root_cause = classify_root_cause(
            changed_paths=changed_paths,
            cues=arm_cues,
            failure_clusters=base_clusters,
            evidence_summary=comp_reasons,
        )

        # Classify isolated paired outcome
        if (not hard_ok) or (not zero_reg_ok) or (not acoustic_ok) or (primary_delta <= -min_evidence_delta + _FLOAT_EPS):
            attr = ATTR_HURT
            rec_action = (
                f"Avoid mutating {', '.join(changed_paths[:4])} when cues {list(arm_cues[:3])} appear: "
                f"caused verified regression/guardrail failure."
            )
            avoid = changed_paths
            confidence = "high"
            soft_penalty = round(max(min_evidence_delta, delta_hurt, abs(min(0.0, primary_delta))), 4)
        elif passed and primary_delta >= min_evidence_delta - _FLOAT_EPS:
            attr = ATTR_HELPED
            rec_action = (
                f"Reuse bounded {arm_name} policy adjustment on {', '.join(changed_paths[:4])} "
                f"when cues {list(arm_cues[:3])} appear (paired delta={primary_delta:+.4f})."
            )
            avoid = ()
            confidence = "high"
            soft_penalty = 0.0
        elif hard_ok and zero_reg_ok and acoustic_ok and abs(primary_delta) < min_evidence_delta - _FLOAT_EPS:
            attr = ATTR_NO_OBSERVED_EFFECT
            rec_action = (
                f"Skip repeating no-op {arm_name} tweak on {', '.join(changed_paths[:4])} "
                f"for cues {list(arm_cues[:3])} (paired delta={primary_delta:+.4f}, zero effect)."
            )
            avoid = ()
            confidence = "medium"
            soft_penalty = 0.0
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

        expected_effect = (
            f"Improve {root_cause} on signals {list(arm_cues[:3])}"
            if arm_cues
            else f"Improve {root_cause} via {arm_name} policy overlay"
        )
        observed_effect = (
            f"{attr}: primary_delta={primary_delta:+.4f}, delta_hurt={delta_hurt:.4f}, "
            f"delta_gap={delta_gap:.4f}, hard_ok={hard_ok}, zero_reg={zero_reg_ok}, acoustic_ok={acoustic_ok}"
        )
        eval_ctx: Dict[str, Any] = {
            "evaluation_mode": str(comp.get("evaluation_mode") or "paired_probe"),
            "hard_guardrails_passed": hard_ok,
            "zero_regression_passed": zero_reg_ok,
            "acoustic_gate_passed": acoustic_ok,
            "base_pack_sha256": comp.get("base_pack_sha256"),
            "cand_pack_sha256": comp.get("cand_pack_sha256"),
            "delta_hurt": round(delta_hurt, 4),
            "delta_gap": round(delta_gap, 4),
        }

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
            root_cause=root_cause,
            edit_rationale=edit_rationale or f"proposed {arm_name} edit targeting {root_cause}",
            expected_effect=expected_effect,
            observed_effect=observed_effect,
            eval_context=eval_ctx,
            soft_hurt_penalty=soft_penalty,
            delta_hurt=delta_hurt,
            delta_gap=delta_gap,
        )
        items.append(
            ReflectionItem(
                arm_name=arm_name,
                attribution=attr,
                outcome=OUTCOME_RECORDED,
                reason=f"isolated paired {arm_name} evidence classified as {attr} (root_cause={root_cause}, delta={primary_delta:+.4f})",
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
    delta_hurt = round(max(0.0, -min_delta_obs), 4)
    delta_gap = round(max(0.0, min_evidence_delta - max(0.0, primary_delta)), 4)

    hard_ok = bool(verdict.get("hard_guardrails_passed", True))
    zero_reg_ok = bool(verdict.get("zero_regression_passed", True))
    hist_ok = bool(verdict.get("historical_regression_passed", True))
    acoustic_ok = bool(verdict.get("acoustic_gate_passed", True))
    reasons_text = "; ".join(str(r) for r in (round_report.get("decision_reasons") or verdict.get("reasons") or ())[:3])

    root_cause = classify_root_cause(
        changed_paths=changed_paths,
        cues=cues,
        failure_clusters=clusters,
        evidence_summary=reasons_text,
    )

    if (not hard_ok) or (not zero_reg_ok) or (not hist_ok) or (not acoustic_ok) or (min_delta_obs <= -min_evidence_delta + _FLOAT_EPS):
        attr = ATTR_HURT
        rec_action = (
            f"Avoid repeating {mode} config on clusters {list(clusters[:3])}: "
            f"verified guardrail/regression failure ({reasons_text[:120]})."
        )
        avoid = changed_paths
        confidence = "high"
        soft_penalty = round(max(min_evidence_delta, delta_hurt), 4)
    elif decision in ("PROMOTED", "PENDING_HUMAN_SIGNOFF") and primary_delta >= min_evidence_delta - _FLOAT_EPS:
        attr = ATTR_HELPED
        rec_action = (
            f"{mode} training improved clusters {list(clusters[:3])} "
            f"(delta_canary={delta_can:+.4f}, delta_blind={delta_blind:+.4f}) with zero regressions."
        )
        avoid = ()
        confidence = "high"
        soft_penalty = 0.0
    elif hard_ok and zero_reg_ok and hist_ok and acoustic_ok and abs(primary_delta) < min_evidence_delta - _FLOAT_EPS:
        attr = ATTR_NO_OBSERVED_EFFECT
        rec_action = (
            f"{mode} produced no measurable paired gain on clusters {list(clusters[:3])} "
            f"(delta_canary={delta_can:+.4f}, delta_blind={delta_blind:+.4f}); adjust synthesis focus."
        )
        avoid = ()
        confidence = "medium"
        soft_penalty = 0.0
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
        root_cause=root_cause,
        edit_rationale=f"weight-track {mode} targeting clusters {list(clusters[:3])}",
        expected_effect=f"Improve {root_cause} via {mode}",
        observed_effect=(
            f"{attr}: delta_canary={delta_can:+.4f}, delta_blind={delta_blind:+.4f}, "
            f"delta_hurt={delta_hurt:.4f}, delta_gap={delta_gap:.4f}"
        ),
        eval_context={
            "mode": mode,
            "decision": decision,
            "delta_canary": delta_can,
            "delta_blind": delta_blind,
            "delta_timing": delta_timing,
            "base_pack_sha256": verdict.get("base_pack_sha256"),
            "cand_pack_sha256": verdict.get("cand_pack_sha256"),
        },
        soft_hurt_penalty=soft_penalty,
        delta_hurt=delta_hurt,
        delta_gap=delta_gap,
    )
    return [
        ReflectionItem(
            arm_name=mode,
            attribution=attr,
            outcome=OUTCOME_RECORDED,
            reason=f"isolated paired {mode} evidence classified as {attr} (root_cause={root_cause}, delta={primary_delta:+.4f})",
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


# ---------------------------------------------------------------------------
# Pure state materialization & SIM retrieval core (shared by JSONL & InMemory stores)
# ---------------------------------------------------------------------------

def _materialize_entries(
    raw_entries: Sequence[HarnessingExperienceEntry],
    revisions: Sequence[ExperienceRevisionRecord],
    *,
    include_superseded: bool = False,
) -> List[HarnessingExperienceEntry]:
    by_id: Dict[str, HarnessingExperienceEntry] = {}
    order: List[str] = []
    for e in raw_entries:
        if e.entry_id not in by_id:
            order.append(e.entry_id)
        by_id[e.entry_id] = e
    for rev in revisions:
        cur = by_id.get(rev.target_entry_id)
        if cur is not None:
            by_id[rev.target_entry_id] = apply_revision_to_entry(cur, rev)
    out = [by_id[eid] for eid in order if eid in by_id]
    if not include_superseded:
        out = [e for e in out if not e.is_superseded]
    return out


def _retrieve_from_entries(
    all_entries_including_superseded: Sequence[HarnessingExperienceEntry],
    *,
    failure_clusters: Sequence[str] = (),
    cues: Sequence[str] = (),
    target_paths: Sequence[str] = (),
    root_causes: Sequence[str] = (),
    max_per_category: int = 5,
    include_superseded: bool = False,
    avoid_weight_threshold: float = 0.5,
) -> ExperienceRetrievalResult:
    q_clusters = tuple(sorted({str(c).strip() for c in failure_clusters if str(c).strip()}))
    q_cues = _normalize_cues(cues)
    q_paths = {str(p).strip() for p in target_paths if str(p).strip()}
    q_root_causes = tuple(sorted({str(rc).strip().lower() for rc in root_causes if str(rc).strip()}))
    q_cluster_set = set(q_clusters)
    q_cue_set = set(q_cues)
    q_rc_set = set(q_root_causes)
    has_filters = bool(q_cluster_set or q_cue_set or q_paths or q_rc_set)

    superseded_excluded = 0
    scored: List[Tuple[float, int, HarnessingExperienceEntry]] = []

    for idx, e in enumerate(all_entries_including_superseded):
        if e.attribution == ATTR_CONFOUNDED:
            continue
        if e.is_superseded and not include_superseded:
            superseded_excluded += 1
            continue

        overlap = 0
        if q_rc_set and e.root_cause in q_rc_set:
            overlap += 4
        if q_cluster_set:
            overlap += 3 * len(q_cluster_set & set(e.failure_clusters))
        if q_cue_set:
            overlap += 2 * len(q_cue_set & set(e.cues))
        if q_paths:
            overlap += 2 * len(q_paths & (set(e.changed_paths) | set(e.avoid_paths)))

        if has_filters and overlap == 0:
            continue

        conf_rank = 2.0 if e.confidence == "high" else 1.0
        # Weight-aware SIM ranking: ReHarness downweighted entries naturally sink below fresh entries
        score = (float(overlap) + 0.5 * conf_rank) * max(0.05, float(e.weight))
        scored.append((score, idx, e))

    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)

    helpful: List[HarnessingExperienceEntry] = []
    avoid: List[HarnessingExperienceEntry] = []
    no_effect: List[HarnessingExperienceEntry] = []

    for _, _, e in scored:
        if e.attribution == ATTR_HELPED and len(helpful) < max_per_category:
            helpful.append(e)
        elif e.attribution == ATTR_HURT and len(avoid) < max_per_category:
            avoid.append(e)
        elif e.attribution == ATTR_NO_OBSERVED_EFFECT and len(no_effect) < max_per_category:
            no_effect.append(e)

    avoid_paths_set: Set[str] = set()
    avoid_sigs_set: Set[str] = set()
    soft_hurt_penalties: Dict[str, float] = {}
    rc_soft_penalties: Dict[str, float] = {}

    for e in avoid:
        if e.is_superseded:
            continue
        eff_pen = e.effective_soft_hurt_penalty
        if eff_pen > 0.0:
            rc_soft_penalties[e.root_cause] = max(rc_soft_penalties.get(e.root_cause, 0.0), eff_pen)
            for p in (e.avoid_paths or e.changed_paths):
                soft_hurt_penalties[p] = max(soft_hurt_penalties.get(p, 0.0), eff_pen)
        # Only place active, sufficiently weighted `hurt` entries into hard avoid_paths
        if e.weight >= avoid_weight_threshold - _FLOAT_EPS:
            avoid_paths_set.update(e.avoid_paths or e.changed_paths)
            if e.patch_signature:
                avoid_sigs_set.add(e.patch_signature)

    rc_buckets: Dict[str, List[HarnessingExperienceEntry]] = {}
    for e in (*helpful, *avoid, *no_effect):
        rc_buckets.setdefault(e.root_cause, []).append(e)
    rc_index = {k: tuple(v) for k, v in sorted(rc_buckets.items())}

    lines: List[str] = []
    if helpful:
        lines.append("历史已验证有效经验（优先复用）：")
        for e in helpful[:3]:
            lines.append(
                f"- [helped r{e.round_id}/{e.track} rc={e.root_cause} w={e.weight:.2f}] {e.recommended_action}"
            )
    if avoid:
        lines.append("历史已验证负向禁区（严禁重复或需满足 Soft-HURT 净收益覆盖）：")
        for e in avoid[:3]:
            lines.append(
                f"- [hurt r{e.round_id}/{e.track} rc={e.root_cause} w={e.weight:.2f} pen={e.effective_soft_hurt_penalty:.3f}] "
                f"{e.recommended_action}"
            )
    if no_effect:
        lines.append("历史无增益改动（避免无效重复）：")
        for e in no_effect[:2]:
            lines.append(
                f"- [no_observed_effect r{e.round_id}/{e.track} rc={e.root_cause}] {e.recommended_action}"
            )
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
        query_root_causes=q_root_causes,
        root_cause_index=rc_index,
        soft_hurt_penalties=dict(sorted(soft_hurt_penalties.items())),
        root_cause_soft_penalties=dict(sorted(rc_soft_penalties.items())),
        superseded_excluded_count=superseded_excluded,
    )


class HarnessingExperienceStore:
    """Event-sourced, zero-leakage SIM + ReHarness experience store persisted in JSONL."""

    def __init__(self, rsi_root_or_path: Path = DEFAULT_RSI_ROOT) -> None:
        p = Path(rsi_root_or_path)
        if p.suffix == ".jsonl":
            self._path = p
        else:
            self._path = p / EXPERIENCE_FILENAME

    @property
    def path(self) -> Path:
        return self._path

    def _read_raw_log(self) -> Tuple[List[HarnessingExperienceEntry], List[ExperienceRevisionRecord]]:
        if not self._path.is_file():
            return [], []
        entries: List[HarnessingExperienceEntry] = []
        revisions: List[ExperienceRevisionRecord] = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            rtype = str(obj.get("record_type") or "entry")
            if rtype == "revision":
                revisions.append(ExperienceRevisionRecord.from_dict(obj))
            else:
                entries.append(HarnessingExperienceEntry.from_dict(obj))
        return entries, revisions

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

    def revise(
        self,
        target_entry_id: str,
        *,
        action: str,
        evidence_round_id: int,
        evidence_source: str,
        evidence_summary: str,
        reason: str,
        new_weight: Optional[float] = None,
        superseded_by: Optional[str] = None,
        observed_effect: Optional[str] = None,
        recommended_action: Optional[str] = None,
        soft_hurt_penalty: Optional[float] = None,
        eval_context_patch: Optional[Mapping[str, Any]] = None,
        extra_forbidden_norms: Optional[Set[str]] = None,
    ) -> Tuple[HarnessingExperienceEntry, ExperienceRevisionRecord]:
        """ReHarness grounded backward revision: append an immutable revision audit record."""
        if action not in VALID_REVISION_ACTIONS:
            raise ValueError(f"Invalid revision action {action!r}; expected one of {VALID_REVISION_ACTIONS}")
        all_eff = self.read_all(include_superseded=True)
        target_map = {e.entry_id: e for e in all_eff}
        if target_entry_id not in target_map:
            raise KeyError(f"Cannot revise unknown experience entry_id: {target_entry_id!r}")
        cur = target_map[target_entry_id]
        existing_revs = self.read_revision_audit()

        if action == REVISION_SUPERSEDE:
            resolved_status = STATUS_SUPERSEDED
            resolved_weight = 0.0
        elif action == REVISION_DOWNWEIGHT:
            resolved_status = STATUS_DOWNWEIGHTED
            resolved_weight = (
                round(max(0.0, float(new_weight)), 4)
                if new_weight is not None
                else round(max(0.05, cur.weight * 0.4), 4)
            )
        else:
            resolved_status = cur.status
            resolved_weight = round(max(0.0, float(new_weight)), 4) if new_weight is not None else cur.weight

        updated_fields: Dict[str, Any] = {}
        if observed_effect is not None:
            updated_fields["observed_effect"] = str(observed_effect)
        if recommended_action is not None:
            updated_fields["recommended_action"] = str(recommended_action)
        if soft_hurt_penalty is not None:
            updated_fields["soft_hurt_penalty"] = max(0.0, round(float(soft_hurt_penalty), 4))
        if eval_context_patch:
            updated_fields["eval_context"] = dict(eval_context_patch)

        rev = ExperienceRevisionRecord(
            revision_id=_make_revision_id(
                target_entry_id, action, evidence_round_id, evidence_source, len(existing_revs)
            ),
            timestamp_utc=now_iso(),
            target_entry_id=target_entry_id,
            action=action,
            evidence_round_id=int(evidence_round_id),
            evidence_source=str(evidence_source),
            evidence_summary=str(evidence_summary),
            reason=str(reason),
            previous_weight=cur.weight,
            new_weight=resolved_weight,
            previous_status=cur.status,
            new_status=resolved_status,
            superseded_by=superseded_by,
            updated_fields=updated_fields,
        )
        payload = rev.to_dict()
        validate_experience_zero_leakage(
            payload,
            context=f"harnessing_experience_revision:{rev.revision_id}",
            extra_forbidden_norms=extra_forbidden_norms,
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return apply_revision_to_entry(cur, rev), rev

    def read_all(self, *, include_superseded: bool = False) -> List[HarnessingExperienceEntry]:
        """Load effective experience entries after folding all ReHarness revision records."""
        raw_entries, revisions = self._read_raw_log()
        return _materialize_entries(raw_entries, revisions, include_superseded=include_superseded)

    def read_revision_audit(
        self,
        *,
        target_entry_id: Optional[str] = None,
    ) -> List[ExperienceRevisionRecord]:
        """Return the immutable ReHarness backward-revision audit log in chronological order."""
        _, revisions = self._read_raw_log()
        if target_entry_id is None:
            return revisions
        return [r for r in revisions if r.target_entry_id == target_entry_id]

    def index_by_root_cause(
        self,
        *,
        include_superseded: bool = False,
    ) -> Dict[str, List[HarnessingExperienceEntry]]:
        """Return SIM root-cause index mapping each active root_cause tier to its entries."""
        buckets: Dict[str, List[HarnessingExperienceEntry]] = {rc: [] for rc in VALID_ROOT_CAUSES}
        for e in self.read_all(include_superseded=include_superseded):
            buckets.setdefault(e.root_cause, []).append(e)
        return {k: v for k, v in buckets.items() if v}

    def reconcile_with_evidence(
        self,
        new_entry: HarnessingExperienceEntry,
        *,
        evidence_source: str,
        retrieved_entry_ids: Sequence[str] = (),
        extra_forbidden_norms: Optional[Set[str]] = None,
    ) -> List[ExperienceRevisionRecord]:
        """ReHarness automatic grounded reconciliation when new isolated evidence contradicts prior entries."""
        if new_entry.attribution == ATTR_CONFOUNDED:
            return []
        applied: List[ExperienceRevisionRecord] = []
        retrieved_set = set(retrieved_entry_ids)
        active = self.read_all(include_superseded=False)
        new_paths = set(new_entry.changed_paths)

        for prior in active:
            if prior.entry_id == new_entry.entry_id:
                continue
            same_surface = (
                (prior.patch_signature and prior.patch_signature == new_entry.patch_signature)
                or (bool(new_paths) and bool(new_paths & set(prior.changed_paths)) and prior.root_cause == new_entry.root_cause)
            )
            if not same_surface and prior.entry_id not in retrieved_set:
                continue
            if not same_surface:
                continue

            # Case 1: Old `hurt` entry contradicted by new isolated `helped` evidence -> supersede old hurt
            if prior.attribution == ATTR_HURT and new_entry.attribution == ATTR_HELPED:
                _, rev = self.revise(
                    prior.entry_id,
                    action=REVISION_SUPERSEDE,
                    evidence_round_id=new_entry.round_id,
                    evidence_source=evidence_source,
                    evidence_summary=new_entry.evidence_summary,
                    reason=(
                        f"Superseded stale hurt entry with grounded positive trajectory "
                        f"{new_entry.entry_id} (delta={new_entry.primary_delta:+.4f})"
                    ),
                    superseded_by=new_entry.entry_id,
                    extra_forbidden_norms=extra_forbidden_norms,
                )
                applied.append(rev)
            # Case 2: Old `helped` entry regressed under new isolated `hurt` evidence -> downweight old helped
            elif prior.attribution == ATTR_HELPED and new_entry.attribution == ATTR_HURT:
                _, rev = self.revise(
                    prior.entry_id,
                    action=REVISION_DOWNWEIGHT,
                    evidence_round_id=new_entry.round_id,
                    evidence_source=evidence_source,
                    evidence_summary=new_entry.evidence_summary,
                    reason=(
                        f"Downweighted prior helped entry after isolated regression in "
                        f"{new_entry.entry_id} (delta={new_entry.primary_delta:+.4f})"
                    ),
                    extra_forbidden_norms=extra_forbidden_norms,
                )
                applied.append(rev)
            # Case 3: Old `hurt` entry showed clean no-op -> downweight penalty instead of permanent ban
            elif prior.attribution == ATTR_HURT and new_entry.attribution == ATTR_NO_OBSERVED_EFFECT:
                _, rev = self.revise(
                    prior.entry_id,
                    action=REVISION_DOWNWEIGHT,
                    evidence_round_id=new_entry.round_id,
                    evidence_source=evidence_source,
                    evidence_summary=new_entry.evidence_summary,
                    reason=(
                        f"Downweighted prior hurt penalty after clean zero-regression trajectory "
                        f"{new_entry.entry_id}"
                    ),
                    extra_forbidden_norms=extra_forbidden_norms,
                )
                applied.append(rev)
        return applied

    def reflect_and_record(
        self,
        round_report: Mapping[str, Any],
        *,
        min_evidence_delta: float = DEFAULT_MIN_EVIDENCE_DELTA,
        extra_forbidden_norms: Optional[Set[str]] = None,
        retrieved_entry_ids: Sequence[str] = (),
        enable_reharness: bool = True,
    ) -> ReflectionSummary:
        """Run reflection attribution on a round report, persist verified entries, and apply ReHarness revisions."""
        round_id = int(round_report.get("round_id", 0))
        mode = str(round_report.get("mode") or "harness-only")
        raw_items = reflect_round_attribution(round_report, min_evidence_delta=min_evidence_delta)

        final_items: List[ReflectionItem] = []
        counts: Dict[str, int] = {k: 0 for k in VALID_ATTRIBUTIONS}
        recorded = 0
        no_entry = 0
        revisions: List[ExperienceRevisionRecord] = []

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
                    if enable_reharness:
                        revs = self.reconcile_with_evidence(
                            it.entry,
                            evidence_source=f"round_{round_id:02d}:{mode}:{it.arm_name}",
                            retrieved_entry_ids=retrieved_entry_ids,
                            extra_forbidden_norms=extra_forbidden_norms,
                        )
                        revisions.extend(revs)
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
            revisions=tuple(revisions),
        )

    def retrieve(
        self,
        *,
        failure_clusters: Sequence[str] = (),
        cues: Sequence[str] = (),
        target_paths: Sequence[str] = (),
        root_causes: Sequence[str] = (),
        max_per_category: int = 5,
        include_superseded: bool = False,
        avoid_weight_threshold: float = 0.5,
    ) -> ExperienceRetrievalResult:
        """Retrieve active SIM-indexed `helped`, `hurt`, and `no_observed_effect` lessons + Soft-HURT priors."""
        all_eff = self.read_all(include_superseded=True)
        return _retrieve_from_entries(
            all_eff,
            failure_clusters=failure_clusters,
            cues=cues,
            target_paths=target_paths,
            root_causes=root_causes,
            max_per_category=max_per_category,
            include_superseded=include_superseded,
            avoid_weight_threshold=avoid_weight_threshold,
        )
