#!/usr/bin/env python3
"""M6 `FlywheelEvolutionEngine` deep module with explicit Ports & Adapters.

Unifies daily flywheel ingestion, SIM root-cause attribution, Rust CLI single-source
harness validation, immutable `RewardPack` probing, `PromotionPolicy` + GUARD Soft-HURT
gating, and ReHarness grounded backward revision behind 3 crisp entry points:

  1. `ingest_and_attribute(...) -> FlywheelIngestionBundle`
  2. `run_harness_step(...) -> FlywheelStepOutcome`
  3. `reflect_and_commit(...) -> FlywheelCommitOutcome`

Explicit Ports & Adapters (>=2 real Adapters per seam):
  (a) `HarnessValidatorPort`:
        - `RustCliValidatorAdapter` (invokes `lfm3-duplex check-policy` & `replay-harness`
          for single-source Rust validation, with minimal structural Python fallback ONLY
          when no Rust binary is available)
        - `InMemoryValidatorFakeAdapter` (deterministic zero-subprocess test adapter)
  (b) `ProbeEvaluatorPort`:
        - `RealRewardPackProbeAdapter` (runs real evaluation callables or wraps a
          `HarnessProbePort` and emits strictly validated immutable `RewardPack`s)
        - `StubRewardPackProbeAdapter` (in-memory scripted `RewardPack` adapter)
  (c) `ProposerPort`:
        - `MagpieLlmProposerAdapter` (`CostBudgetLedger`-guarded LLM proposer)
        - `DeterministicRuleProposerAdapter` (zero-LLM deterministic rule proposer)
  (d) `ExperienceStorePort`:
        - `JsonlStoreAdapter` (event-sourced JSONL SIM + ReHarness store on disk)
        - `InMemoryStoreAdapter` (zero-I/O in-memory SIM + ReHarness store)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import tempfile
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
)

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

try:
    from .cost_budget import CostBudgetLedger
    from .daily_flywheel import consume_daily_flywheel
    from .harness_ppc import (
        DECISION_ADOPT_COMPOSED,
        DECISION_ADOPT_DOMAIN,
        DECISION_ADOPT_INVARIANT,
        DECISION_KEEP_BASE,
        EXECUTION_HARNESS_SCHEMA_VERSION,
        DeterministicRuleHarnessProposer,
        HarnessCandidateProposal,
        HarnessProbePort,
        HarnessProbeRequest,
        HarnessProposalBatch,
        MagpieHarnessProposer,
        PainPointDigest,
        PatchValidationResult,
        _build_step_record,
        _canonicalize_snapshot_inplace,
        _collect_patch_strings,
        _invoke_proposer,
        _merge_overlay_dicts,
        compute_harness_fingerprint,
        default_execution_harness_snapshot,
        diff_harness_snapshots,
        ingest_flywheel_pain_points,
        snapshot_to_rust_overlay,
        validate_harness_patch,
    )
    from .harnessing_experience import (
        ATTR_CONFOUNDED,
        ATTR_HELPED,
        ATTR_HURT,
        ATTR_NO_OBSERVED_EFFECT,
        DEFAULT_GUARD_SOFT_HURT_POLICY,
        DEFAULT_MIN_EVIDENCE_DELTA,
        EXPERIENCE_SCHEMA_VERSION,
        OUTCOME_NO_ENTRY,
        OUTCOME_RECORDED,
        REVISION_DOWNWEIGHT,
        REVISION_SUPERSEDE,
        STATUS_DOWNWEIGHTED,
        STATUS_SUPERSEDED,
        VALID_ATTRIBUTIONS,
        VALID_REVISION_ACTIONS,
        VALID_ROOT_CAUSES,
        ExperienceRetrievalResult,
        ExperienceRevisionRecord,
        GuardSoftHurtPolicy,
        HarnessingExperienceEntry,
        HarnessingExperienceStore,
        ReflectionItem,
        ReflectionSummary,
        SoftHurtVerdict,
        _extract_digest_cues,
        _make_revision_id,
        _materialize_entries,
        _retrieve_from_entries,
        apply_revision_to_entry,
        classify_root_cause,
        compute_directional_regret_from_metrics,
        evaluate_guard_soft_hurt,
        reflect_round_attribution,
        validate_experience_zero_leakage,
    )
    from .pareto_decision import PAIRED_LOCKED_EVAL_SEEDS
    from .reward_pack import (
        DECISION_PENDING_HUMAN_SIGNOFF,
        DECISION_PROMOTED,
        DECISION_ROLLED_BACK,
        DEFAULT_PARETO_THRESHOLDS,
        ParetoThresholds,
        PromotionVerdict,
        RewardPack,
        RewardPackValidationError,
        evaluate_promotion,
    )
    from .rsi_ledger import LeakageError, RELEASE_BINARY, assert_zero_leakage, now_iso
    from .rust_eval_runner import CommandExecutor, CommandResult, default_subprocess_executor
except ImportError:
    from cost_budget import CostBudgetLedger
    from daily_flywheel import consume_daily_flywheel
    from harness_ppc import (
        DECISION_ADOPT_COMPOSED,
        DECISION_ADOPT_DOMAIN,
        DECISION_ADOPT_INVARIANT,
        DECISION_KEEP_BASE,
        EXECUTION_HARNESS_SCHEMA_VERSION,
        DeterministicRuleHarnessProposer,
        HarnessCandidateProposal,
        HarnessProbePort,
        HarnessProbeRequest,
        HarnessProposalBatch,
        MagpieHarnessProposer,
        PainPointDigest,
        PatchValidationResult,
        _build_step_record,
        _canonicalize_snapshot_inplace,
        _collect_patch_strings,
        _invoke_proposer,
        _merge_overlay_dicts,
        compute_harness_fingerprint,
        default_execution_harness_snapshot,
        diff_harness_snapshots,
        ingest_flywheel_pain_points,
        snapshot_to_rust_overlay,
        validate_harness_patch,
    )
    from harnessing_experience import (
        ATTR_CONFOUNDED,
        ATTR_HELPED,
        ATTR_HURT,
        ATTR_NO_OBSERVED_EFFECT,
        DEFAULT_GUARD_SOFT_HURT_POLICY,
        DEFAULT_MIN_EVIDENCE_DELTA,
        EXPERIENCE_SCHEMA_VERSION,
        OUTCOME_NO_ENTRY,
        OUTCOME_RECORDED,
        REVISION_DOWNWEIGHT,
        REVISION_SUPERSEDE,
        STATUS_DOWNWEIGHTED,
        STATUS_SUPERSEDED,
        VALID_ATTRIBUTIONS,
        VALID_REVISION_ACTIONS,
        VALID_ROOT_CAUSES,
        ExperienceRetrievalResult,
        ExperienceRevisionRecord,
        GuardSoftHurtPolicy,
        HarnessingExperienceEntry,
        HarnessingExperienceStore,
        ReflectionItem,
        ReflectionSummary,
        SoftHurtVerdict,
        _extract_digest_cues,
        _make_revision_id,
        _materialize_entries,
        _retrieve_from_entries,
        apply_revision_to_entry,
        classify_root_cause,
        compute_directional_regret_from_metrics,
        evaluate_guard_soft_hurt,
        reflect_round_attribution,
        validate_experience_zero_leakage,
    )
    from pareto_decision import PAIRED_LOCKED_EVAL_SEEDS
    from reward_pack import (
        DECISION_PENDING_HUMAN_SIGNOFF,
        DECISION_PROMOTED,
        DECISION_ROLLED_BACK,
        DEFAULT_PARETO_THRESHOLDS,
        ParetoThresholds,
        PromotionVerdict,
        RewardPack,
        RewardPackValidationError,
        evaluate_promotion,
    )
    from rsi_ledger import LeakageError, RELEASE_BINARY, assert_zero_leakage, now_iso
    from rust_eval_runner import CommandExecutor, CommandResult, default_subprocess_executor


HARNESS_REPLAY_FORMAT: str = "lfm3-duplex-harness-replay-v1"
_FLOAT_EPS: float = 1e-9


# ---------------------------------------------------------------------------
# Port (a): HarnessValidatorPort + RustCliValidatorAdapter & InMemoryValidatorFakeAdapter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PolicyCheckResult:
    """Result of validating a front-model policy against Rust `lfm3-duplex check-policy`."""

    valid: bool
    source: str  # "rust_cli" | "python_fallback" | "in_memory_fake"
    policy: str = ""
    loop_depth: int = 1
    experimental_loop_active: bool = False
    error: Optional[str] = None


@dataclass(frozen=True)
class HarnessProfileCheckResult:
    """Result of validating an `ExecutionHarness` JSON profile against `lfm3-duplex check-policy --profile --json`."""

    valid: bool
    source: str  # "rust_cli" | "rust_cli_missing" | "python_fallback" | "in_memory_fake" | "zero_leakage_guard" | "structural_guard"
    profile: str = ""
    schema_version: Optional[int] = None
    name: Optional[str] = None
    fingerprint: Optional[str] = None
    short_fingerprint: Optional[str] = None
    pronunciation_entries: Optional[int] = None
    errors: Tuple[Dict[str, str], ...] = ()


class HarnessValidatorPort(Protocol):
    """Port for authoritative ExecutionHarness & FrontModelPolicy validation."""

    def validate_patch(
        self,
        patch: Any,
        *,
        base_snapshot: Optional[Mapping[str, Any]] = None,
        base_dir: Optional[Path] = None,
        replay_input: Optional[Path] = None,
        enforce_zero_leakage: bool = True,
    ) -> PatchValidationResult: ...

    def validate_front_model_policy(
        self,
        *,
        allow_experimental_loop: bool = False,
        max_loop_passes: int = 2,
        loop_depth: int = 1,
        loop_adapter_installed: bool = False,
    ) -> PolicyCheckResult: ...


class RustCliValidatorAdapter:
    """Single-source validator delegating to `lfm3-duplex check-policy` (`--profile`) & `replay-harness`.

    Invokes the Rust binary via an injectable `CommandExecutor` so Rust remains the single
    authoritative parser/validator for `RawExecutionHarnessOverlay`, `PronunciationTable`,
    and `FrontModelPolicy`. Falls back to minimal Python structural validation
    (`harness_ppc.validate_harness_patch`) ONLY when no Rust binary exists on disk and
    `allow_python_fallback=True`.
    """

    def __init__(
        self,
        *,
        binary: Path = RELEASE_BINARY,
        executor: Optional[CommandExecutor] = None,
        allow_python_fallback: bool = True,
        default_replay_input: Optional[Path] = None,
    ) -> None:
        self._binary = Path(binary)
        self._executor = executor
        self._allow_python_fallback = bool(allow_python_fallback)
        self._default_replay_input = Path(default_replay_input) if default_replay_input is not None else None
        self.last_validation_source: str = ""

    def _can_run_rust(self) -> bool:
        return self._executor is not None or self._binary.is_file()

    def _exec(self, cmd: Sequence[str]) -> CommandResult:
        fn = self._executor if self._executor is not None else default_subprocess_executor
        return fn(cmd)

    def validate_front_model_policy(
        self,
        *,
        allow_experimental_loop: bool = False,
        max_loop_passes: int = 2,
        loop_depth: int = 1,
        loop_adapter_installed: bool = False,
    ) -> PolicyCheckResult:
        if not self._can_run_rust():
            if not self._allow_python_fallback:
                return PolicyCheckResult(
                    valid=False,
                    source="rust_cli",
                    error=f"lfm3-duplex binary not found: {self._binary}",
                )
            # Minimal structural fallback when Rust binary is absent
            if not allow_experimental_loop and (loop_depth != 1 or loop_adapter_installed):
                return PolicyCheckResult(
                    valid=False,
                    source="python_fallback",
                    loop_depth=int(loop_depth),
                    error="SinglePassOnly policy rejects loop_depth != 1 or installed LoopAdapter",
                )
            if allow_experimental_loop and (max_loop_passes < 2 or loop_depth < 1 or loop_depth > max_loop_passes):
                return PolicyCheckResult(
                    valid=False,
                    source="python_fallback",
                    loop_depth=int(loop_depth),
                    error=f"ExperimentalLoop requires 1 <= loop_depth <= max_loop_passes ({max_loop_passes} >= 2)",
                )
            return PolicyCheckResult(
                valid=True,
                source="python_fallback",
                policy="ExperimentalLoop" if allow_experimental_loop else "SinglePassOnly",
                loop_depth=int(loop_depth),
                experimental_loop_active=bool(allow_experimental_loop and loop_depth > 1),
            )

        cmd: List[str] = [
            str(self._binary),
            "check-policy",
            "--json",
            "--max-loop-passes",
            str(int(max_loop_passes)),
            "--loop-depth",
            str(int(loop_depth)),
        ]
        if allow_experimental_loop:
            cmd.append("--allow-experimental-loop")
        if loop_adapter_installed:
            cmd.append("--loop-adapter-installed")

        res = self._exec(cmd)
        if res.returncode != 0:
            err_msg = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
            return PolicyCheckResult(
                valid=False,
                source="rust_cli",
                loop_depth=int(loop_depth),
                error=err_msg,
            )
        try:
            payload = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            return PolicyCheckResult(
                valid=False,
                source="rust_cli",
                loop_depth=int(loop_depth),
                error=f"invalid JSON from check-policy: {exc}",
            )
        return PolicyCheckResult(
            valid=True,
            source="rust_cli",
            policy=str(payload.get("policy") or ""),
            loop_depth=int(payload.get("loop_depth", loop_depth)),
            experimental_loop_active=bool(payload.get("experimental_loop_active", False)),
        )

    def validate_harness_profile(
        self,
        profile: Union[Path, str, Mapping[str, Any]],
        *,
        base_snapshot: Optional[Mapping[str, Any]] = None,
        base_dir: Optional[Path] = None,
        enforce_zero_leakage: bool = True,
    ) -> HarnessProfileCheckResult:
        """Validate an `ExecutionHarness` JSON profile file or overlay mapping via
        `lfm3-duplex check-policy --profile <path> --json` (zero weights, zero GPU).
        """
        is_mapping = isinstance(profile, Mapping)
        if not is_mapping and not isinstance(profile, (Path, str)):
            self.last_validation_source = "structural_guard"
            return HarnessProfileCheckResult(
                valid=False,
                source="structural_guard",
                errors=({"kind": "validation", "field": "$", "message": "profile must be a file path or JSON object"},),
            )

        parsed_for_guard: Optional[Mapping[str, Any]] = None
        profile_label = "<in-memory>"
        if is_mapping:
            parsed_for_guard = profile
        else:
            profile_path_obj = Path(profile)
            profile_label = str(profile_path_obj)
            if profile_path_obj.is_file():
                try:
                    raw_obj = json.loads(profile_path_obj.read_text(encoding="utf-8"))
                    if isinstance(raw_obj, Mapping):
                        parsed_for_guard = raw_obj
                except (OSError, json.JSONDecodeError):
                    parsed_for_guard = None

        if enforce_zero_leakage and parsed_for_guard is not None:
            leak_errors: List[Dict[str, str]] = []
            for field_path, text_val in _collect_patch_strings(parsed_for_guard):
                try:
                    assert_zero_leakage(
                        [{"text": text_val, "id": text_val}],
                        context=f"rust_cli_profile_validator:{field_path}",
                    )
                except LeakageError as exc:
                    leak_errors.append(
                        {"kind": "leakage_detected", "field": field_path, "message": str(exc)}
                    )
            if leak_errors:
                self.last_validation_source = "zero_leakage_guard"
                return HarnessProfileCheckResult(
                    valid=False,
                    source="zero_leakage_guard",
                    profile=profile_label,
                    errors=tuple(leak_errors),
                )

        if not self._can_run_rust():
            if not self._allow_python_fallback:
                self.last_validation_source = "rust_cli_missing"
                return HarnessProfileCheckResult(
                    valid=False,
                    source="rust_cli_missing",
                    profile=profile_label,
                    errors=(
                        {
                            "kind": "io",
                            "field": "profile",
                            "message": f"lfm3-duplex binary not found: {self._binary}",
                        },
                    ),
                )
            self.last_validation_source = "python_fallback"
            if is_mapping:
                fallback_payload = dict(profile)
            else:
                try:
                    raw_loaded = json.loads(Path(profile).read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    return HarnessProfileCheckResult(
                        valid=False,
                        source="python_fallback",
                        profile=profile_label,
                        errors=({"kind": "json_parse", "field": "profile", "message": str(exc)},),
                    )
                if not isinstance(raw_loaded, Mapping):
                    return HarnessProfileCheckResult(
                        valid=False,
                        source="python_fallback",
                        profile=profile_label,
                        errors=({"kind": "validation", "field": "$", "message": "profile must be a JSON object"},),
                    )
                fallback_payload = dict(raw_loaded)
            py_res = validate_harness_patch(
                fallback_payload,
                base_snapshot=base_snapshot,
                base_dir=base_dir,
                enforce_zero_leakage=enforce_zero_leakage,
            )
            if not py_res.valid:
                return HarnessProfileCheckResult(
                    valid=False,
                    source="python_fallback",
                    profile=profile_label,
                    errors=tuple(
                        {
                            "kind": str(e.get("code") or "validation"),
                            "field": str(e.get("field") or "$"),
                            "message": str(e.get("reason") or e),
                        }
                        for e in py_res.errors
                    ),
                )
            snap = py_res.resolved_snapshot or default_execution_harness_snapshot()
            pron_entries = snap.get("pronunciation") if isinstance(snap.get("pronunciation"), Mapping) else {}
            fp = py_res.fingerprint or compute_harness_fingerprint(snap)
            return HarnessProfileCheckResult(
                valid=True,
                source="python_fallback",
                profile=profile_label,
                schema_version=int(snap.get("schema_version", EXECUTION_HARNESS_SCHEMA_VERSION)),
                name=str(snap.get("name") or ""),
                fingerprint=fp,
                short_fingerprint=fp[:12] if fp else None,
                pronunciation_entries=len(pron_entries),
                errors=(),
            )

        self.last_validation_source = "rust_cli"
        if is_mapping:
            overlay_payload: Dict[str, Any] = copy.deepcopy(dict(profile))
            overlay_payload.setdefault("schema_version", EXECUTION_HARNESS_SCHEMA_VERSION)
            with tempfile.TemporaryDirectory(prefix="lfm3_check_policy_profile_") as td:
                cand_path = Path(td) / "candidate_profile.json"
                cand_path.write_text(
                    json.dumps(overlay_payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                cmd = [
                    str(self._binary),
                    "check-policy",
                    "--profile",
                    str(cand_path),
                    "--json",
                ]
                res = self._exec(cmd)
        else:
            cmd = [
                str(self._binary),
                "check-policy",
                "--profile",
                str(Path(profile)),
                "--json",
            ]
            res = self._exec(cmd)

        payload: Optional[Mapping[str, Any]] = None
        if res.stdout and res.stdout.strip():
            try:
                decoded = json.loads(res.stdout)
                if isinstance(decoded, Mapping):
                    payload = decoded
            except json.JSONDecodeError:
                payload = None

        if payload is None:
            err_msg = (
                res.stderr
                or res.stdout
                or f"check-policy --profile exited with rc={res.returncode}"
            ).strip()
            return HarnessProfileCheckResult(
                valid=False,
                source="rust_cli",
                profile=profile_label,
                errors=({"kind": "cli_error", "field": "profile", "message": err_msg[:500]},),
            )

        raw_errors = payload.get("errors") or []
        parsed_errors = tuple(
            {
                "kind": str(e.get("kind") or "validation"),
                "field": str(e.get("field") or "$"),
                "message": str(e.get("message") or e),
            }
            for e in raw_errors
            if isinstance(e, Mapping)
        )
        is_valid = bool(payload.get("valid", False)) and res.returncode == 0 and not parsed_errors
        if not is_valid and not parsed_errors:
            fallback_msg = (
                res.stderr
                or f"check-policy --profile returned valid={payload.get('valid')} rc={res.returncode}"
            ).strip()
            parsed_errors = ({"kind": "validation", "field": "profile", "message": fallback_msg[:500]},)

        raw_sv = payload.get("schema_version")
        raw_pe = payload.get("pronunciation_entries")
        fp_str = str(payload.get("fingerprint") or "").strip() or None
        short_fp_str = str(payload.get("short_fingerprint") or "").strip() or (fp_str[:12] if fp_str else None)
        return HarnessProfileCheckResult(
            valid=is_valid,
            source="rust_cli",
            profile=str(payload.get("profile") or profile_label),
            schema_version=int(raw_sv) if raw_sv is not None else None,
            name=str(payload["name"]) if payload.get("name") is not None else None,
            fingerprint=fp_str,
            short_fingerprint=short_fp_str,
            pronunciation_entries=int(raw_pe) if raw_pe is not None else None,
            errors=parsed_errors,
        )

    def validate_patch(
        self,
        patch: Any,
        *,
        base_snapshot: Optional[Mapping[str, Any]] = None,
        base_dir: Optional[Path] = None,
        replay_input: Optional[Path] = None,
        enforce_zero_leakage: bool = True,
    ) -> PatchValidationResult:
        if not isinstance(patch, Mapping):
            self.last_validation_source = "structural_guard"
            return PatchValidationResult(
                valid=False,
                patch={},
                errors=({"code": "invalid_type", "field": "$", "reason": "patch must be a JSON object"},),
                resolved_snapshot=None,
                fingerprint=None,
                changed_paths=(),
            )

        # Always enforce blind-benchmark zero-leakage BEFORE dispatching to Rust CLI
        if enforce_zero_leakage:
            leak_errors: List[Dict[str, str]] = []
            for field_path, text_val in _collect_patch_strings(patch):
                try:
                    assert_zero_leakage(
                        [{"text": text_val, "id": text_val}],
                        context=f"rust_cli_validator:{field_path}",
                    )
                except LeakageError as exc:
                    leak_errors.append(
                        {"code": "leakage_detected", "field": field_path, "reason": str(exc)}
                    )
            if leak_errors:
                self.last_validation_source = "zero_leakage_guard"
                return PatchValidationResult(
                    valid=False,
                    patch={},
                    errors=tuple(leak_errors),
                    resolved_snapshot=None,
                    fingerprint=None,
                    changed_paths=(),
                )

        if not self._can_run_rust():
            if not self._allow_python_fallback:
                self.last_validation_source = "rust_cli_missing"
                return PatchValidationResult(
                    valid=False,
                    patch={},
                    errors=(
                        {
                            "code": "rust_binary_missing",
                            "field": "$",
                            "reason": f"lfm3-duplex binary not found: {self._binary}",
                        },
                    ),
                    resolved_snapshot=None,
                    fingerprint=None,
                    changed_paths=(),
                )
            self.last_validation_source = "python_fallback"
            return validate_harness_patch(
                patch,
                base_snapshot=base_snapshot,
                base_dir=base_dir,
                enforce_zero_leakage=enforce_zero_leakage,
            )

        # Rust CLI authoritative path: materialize overlay JSON + invoke `lfm3-duplex replay-harness`
        self.last_validation_source = "rust_cli"
        base = (
            copy.deepcopy(dict(base_snapshot))
            if base_snapshot is not None
            else default_execution_harness_snapshot()
        )
        _canonicalize_snapshot_inplace(base)
        py_preview = validate_harness_patch(
            patch,
            base_snapshot=base,
            base_dir=base_dir,
            enforce_zero_leakage=False,
        )
        # Candidate overlay written to temp file (or base_dir temp file for relative *_file refs)
        cand_overlay: Dict[str, Any] = copy.deepcopy(dict(patch))
        cand_overlay.setdefault("schema_version", EXECUTION_HARNESS_SCHEMA_VERSION)
        base_overlay = snapshot_to_rust_overlay(base)

        effective_replay = replay_input or self._default_replay_input
        with tempfile.TemporaryDirectory(prefix="lfm3_rust_validate_") as td:
            td_path = Path(td)
            cand_path = td_path / "candidate_overlay.json"
            base_path = td_path / "base_overlay.json"
            cand_path.write_text(json.dumps(cand_overlay, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            base_path.write_text(json.dumps(base_overlay, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if effective_replay is None:
                events_path = td_path / "empty_events.jsonl"
                events_path.write_text("", encoding="utf-8")
                replay_arg = events_path
            else:
                replay_arg = Path(effective_replay)

            cmd = [
                str(self._binary),
                "replay-harness",
                "--input",
                str(replay_arg),
                "--base-harness",
                str(base_path),
                "--candidate-harness",
                str(cand_path),
            ]
            res = self._exec(cmd)

        if res.returncode != 0:
            err_text = (res.stderr or res.stdout or f"replay-harness exited with rc={res.returncode}").strip()
            return PatchValidationResult(
                valid=False,
                patch={},
                errors=({"code": "rust_validation_failed", "field": "$", "reason": err_text[:500]},),
                resolved_snapshot=None,
                fingerprint=None,
                changed_paths=(),
            )

        try:
            report = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            return PatchValidationResult(
                valid=False,
                patch={},
                errors=({"code": "rust_invalid_json", "field": "$", "reason": str(exc)},),
                resolved_snapshot=None,
                fingerprint=None,
                changed_paths=(),
            )

        if not isinstance(report, Mapping) or report.get("format") != HARNESS_REPLAY_FORMAT:
            return PatchValidationResult(
                valid=False,
                patch={},
                errors=(
                    {
                        "code": "rust_unexpected_format",
                        "field": "$",
                        "reason": f"expected format {HARNESS_REPLAY_FORMAT!r}, got {report.get('format') if isinstance(report, Mapping) else type(report).__name__!r}",
                    },
                ),
                resolved_snapshot=None,
                fingerprint=None,
                changed_paths=(),
            )

        violations = report.get("violations") or []
        if violations:
            v_errors = tuple(
                {
                    "code": "rust_replay_violation",
                    "field": str(v.get("kind") or "replay"),
                    "reason": f"turn={v.get('turn_id', '?')}: {v.get('detail') or v}",
                }
                for v in violations[:5]
                if isinstance(v, Mapping)
            ) or ({"code": "rust_replay_violation", "field": "replay", "reason": str(violations[0])},)
            return PatchValidationResult(
                valid=False,
                patch={},
                errors=v_errors,
                resolved_snapshot=None,
                fingerprint=None,
                changed_paths=(),
            )

        cand_identity = report.get("candidate_harness") if isinstance(report.get("candidate_harness"), Mapping) else {}
        rust_fp = str(cand_identity.get("fingerprint") or "").strip()
        resolved_snap = py_preview.resolved_snapshot if py_preview.resolved_snapshot is not None else base
        changed_paths = py_preview.changed_paths
        fingerprint = rust_fp or py_preview.fingerprint or compute_harness_fingerprint(resolved_snap)
        return PatchValidationResult(
            valid=True,
            patch=copy.deepcopy(dict(patch)),
            errors=(),
            resolved_snapshot=resolved_snap,
            fingerprint=fingerprint,
            changed_paths=changed_paths,
        )


class InMemoryValidatorFakeAdapter:
    """Zero-subprocess deterministic `HarnessValidatorPort` adapter for fast unit tests."""

    def __init__(
        self,
        *,
        reject_fields: Sequence[str] = (),
        policy_valid: bool = True,
        policy_error: Optional[str] = None,
        delegate_structural: bool = True,
    ) -> None:
        self._reject_fields = set(str(f) for f in reject_fields)
        self._policy_valid = bool(policy_valid)
        self._policy_error = policy_error
        self._delegate_structural = bool(delegate_structural)
        self.patch_calls: List[Dict[str, Any]] = []
        self.policy_calls: List[Dict[str, Any]] = []

    def validate_front_model_policy(
        self,
        *,
        allow_experimental_loop: bool = False,
        max_loop_passes: int = 2,
        loop_depth: int = 1,
        loop_adapter_installed: bool = False,
    ) -> PolicyCheckResult:
        self.policy_calls.append(
            {
                "allow_experimental_loop": allow_experimental_loop,
                "max_loop_passes": max_loop_passes,
                "loop_depth": loop_depth,
                "loop_adapter_installed": loop_adapter_installed,
            }
        )
        if not self._policy_valid:
            return PolicyCheckResult(
                valid=False,
                source="in_memory_fake",
                loop_depth=int(loop_depth),
                error=self._policy_error or "fake policy check rejected",
            )
        return PolicyCheckResult(
            valid=True,
            source="in_memory_fake",
            policy="ExperimentalLoop" if allow_experimental_loop else "SinglePassOnly",
            loop_depth=int(loop_depth),
            experimental_loop_active=bool(allow_experimental_loop and loop_depth > 1),
        )

    def validate_harness_profile(
        self,
        profile: Union[Path, str, Mapping[str, Any]],
        *,
        base_snapshot: Optional[Mapping[str, Any]] = None,
        base_dir: Optional[Path] = None,
        enforce_zero_leakage: bool = True,
    ) -> HarnessProfileCheckResult:
        if isinstance(profile, Mapping):
            payload = dict(profile)
            label = "<in-memory>"
        else:
            label = str(profile)
            try:
                loaded = json.loads(Path(profile).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return HarnessProfileCheckResult(
                    valid=False,
                    source="in_memory_fake",
                    profile=label,
                    errors=({"kind": "json_parse", "field": "profile", "message": str(exc)},),
                )
            if not isinstance(loaded, Mapping):
                return HarnessProfileCheckResult(
                    valid=False,
                    source="in_memory_fake",
                    profile=label,
                    errors=({"kind": "validation", "field": "$", "message": "profile must be a JSON object"},),
                )
            payload = dict(loaded)
        res = self.validate_patch(
            payload,
            base_snapshot=base_snapshot,
            base_dir=base_dir,
            enforce_zero_leakage=enforce_zero_leakage,
        )
        if not res.valid:
            return HarnessProfileCheckResult(
                valid=False,
                source="in_memory_fake",
                profile=label,
                errors=tuple(
                    {
                        "kind": str(e.get("code") or "validation"),
                        "field": str(e.get("field") or "$"),
                        "message": str(e.get("reason") or e),
                    }
                    for e in res.errors
                ),
            )
        snap = res.resolved_snapshot or default_execution_harness_snapshot()
        pron_entries = snap.get("pronunciation") if isinstance(snap.get("pronunciation"), Mapping) else {}
        fp = res.fingerprint or compute_harness_fingerprint(snap)
        return HarnessProfileCheckResult(
            valid=True,
            source="in_memory_fake",
            profile=label,
            schema_version=int(snap.get("schema_version", EXECUTION_HARNESS_SCHEMA_VERSION)),
            name=str(snap.get("name") or ""),
            fingerprint=fp,
            short_fingerprint=fp[:12] if fp else None,
            pronunciation_entries=len(pron_entries),
            errors=(),
        )

    def validate_patch(
        self,
        patch: Any,
        *,
        base_snapshot: Optional[Mapping[str, Any]] = None,
        base_dir: Optional[Path] = None,
        replay_input: Optional[Path] = None,
        enforce_zero_leakage: bool = True,
    ) -> PatchValidationResult:
        del replay_input
        self.patch_calls.append(copy.deepcopy(dict(patch)) if isinstance(patch, Mapping) else {"raw": patch})
        if self._delegate_structural:
            res = validate_harness_patch(
                patch,
                base_snapshot=base_snapshot,
                base_dir=base_dir,
                enforce_zero_leakage=enforce_zero_leakage,
            )
            if not res.valid:
                return res
            hit_rejected = [p for p in res.changed_paths if p in self._reject_fields]
            if hit_rejected:
                return PatchValidationResult(
                    valid=False,
                    patch={},
                    errors=tuple(
                        {"code": "fake_rejected", "field": p, "reason": f"blocked by InMemoryValidatorFakeAdapter: {p}"}
                        for p in hit_rejected
                    ),
                    resolved_snapshot=None,
                    fingerprint=None,
                    changed_paths=(),
                )
            return res

        base = (
            copy.deepcopy(dict(base_snapshot))
            if base_snapshot is not None
            else default_execution_harness_snapshot()
        )
        return PatchValidationResult(
            valid=True,
            patch=copy.deepcopy(dict(patch)) if isinstance(patch, Mapping) else {},
            errors=(),
            resolved_snapshot=base,
            fingerprint=compute_harness_fingerprint(base),
            changed_paths=tuple(sorted(str(k) for k in patch.keys())) if isinstance(patch, Mapping) else (),
        )


# ---------------------------------------------------------------------------
# Port (b): ProbeEvaluatorPort + RealRewardPackProbeAdapter & StubRewardPackProbeAdapter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProbeEvalRequest:
    """Immutable evaluation request passed across `ProbeEvaluatorPort`."""

    arm_name: str  # "base" | "invariant" | "domain" | "composed"
    harness_snapshot: Dict[str, Any]
    harness_overlay: Dict[str, Any]
    harness_fingerprint: str
    paired_seeds: Tuple[int, ...]
    digest_fingerprint: str
    mode: str = "harness-only"
    base_outcome: Optional["ProbeRewardOutcome"] = None


@dataclass(frozen=True)
class ProbeRewardOutcome:
    """Immutable probe evaluation result carrying a validated `RewardPack` (or fail-closed error)."""

    arm_name: str
    harness_fingerprint: str
    paired_seeds: Tuple[int, ...]
    reward_pack: Optional[RewardPack]
    comparable: bool = True
    failure_reasons: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "harness_fingerprint": self.harness_fingerprint,
            "paired_seeds": list(self.paired_seeds),
            "comparable": self.comparable,
            "pack_sha256": self.reward_pack.pack_sha256 if self.reward_pack is not None else None,
            "failure_reasons": list(self.failure_reasons),
        }


class ProbeEvaluatorPort(Protocol):
    """Port for running paired frozen-weight evaluation and emitting strongly-typed `RewardPack`s."""

    def evaluate(self, request: ProbeEvalRequest) -> ProbeRewardOutcome: ...


class RealRewardPackProbeAdapter:
    """Production `ProbeEvaluatorPort` adapter converting real eval reports into immutable `RewardPack`s.

    Accepts either:
      - `probe_port`: an existing `HarnessProbePort` (e.g. `TwoStageHarnessProbeAdapter`), OR
      - `eval_artifacts_fn(request) -> Mapping[str, Any]` returning `{blind_metrics, canary_metrics,
        acoustic_gate_report?, flywheel_summary?, timr?, uplink_dropped_chunks?}`.

    Strictly constructs `RewardPack.from_eval_artifacts(..., allow_legacy_defaults=False)`,
    failing closed immediately if any required axis is missing or non-finite.
    """

    def __init__(
        self,
        *,
        probe_port: Optional[HarnessProbePort] = None,
        eval_artifacts_fn: Optional[Callable[[ProbeEvalRequest], Mapping[str, Any]]] = None,
        default_flywheel_summary: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if probe_port is None and eval_artifacts_fn is None:
            raise ValueError("RealRewardPackProbeAdapter requires `probe_port` or `eval_artifacts_fn`")
        self._probe_port = probe_port
        self._eval_artifacts_fn = eval_artifacts_fn
        self._default_fw = dict(default_flywheel_summary) if default_flywheel_summary is not None else None
        self._base_legacy_probe: Optional[Any] = None

    def evaluate(self, request: ProbeEvalRequest) -> ProbeRewardOutcome:
        if self._eval_artifacts_fn is not None:
            raw = self._eval_artifacts_fn(request)
            blind = raw.get("blind_metrics") or raw.get("locked_blind_metrics")
            canary = raw.get("canary_metrics")
            acoustic = raw.get("acoustic_gate_report")
            fw_summary = raw.get("flywheel_summary") or self._default_fw
            timr_val = raw.get("timr")
            uplink_val = raw.get("uplink_dropped_chunks")
            comparable = bool(raw.get("comparable", True))
            extra_reasons = tuple(str(r) for r in (raw.get("failure_reasons") or ()))
            try:
                pack = RewardPack.from_eval_artifacts(
                    blind,  # type: ignore[arg-type]
                    canary,  # type: ignore[arg-type]
                    acoustic_gate_report=acoustic,
                    flywheel_summary=fw_summary,
                    timr=timr_val,
                    uplink_dropped_chunks=uplink_val,
                    label=f"{request.arm_name}:{request.harness_fingerprint[:10]}",
                    allow_legacy_defaults=False,
                )
            except (RewardPackValidationError, TypeError, KeyError) as exc:
                return ProbeRewardOutcome(
                    arm_name=request.arm_name,
                    harness_fingerprint=request.harness_fingerprint,
                    paired_seeds=request.paired_seeds,
                    reward_pack=None,
                    comparable=False,
                    failure_reasons=(f"RewardPack validation failed: {exc}", *extra_reasons),
                )
            return ProbeRewardOutcome(
                arm_name=request.arm_name,
                harness_fingerprint=request.harness_fingerprint,
                paired_seeds=request.paired_seeds,
                reward_pack=pack,
                comparable=comparable and pack.judge_comparable,
                failure_reasons=extra_reasons,
                metadata=dict(raw.get("metadata") or {}),
            )

        assert self._probe_port is not None
        legacy_req = HarnessProbeRequest(
            arm_name=request.arm_name,
            harness_snapshot=copy.deepcopy(request.harness_snapshot),
            harness_overlay=copy.deepcopy(request.harness_overlay),
            harness_fingerprint=request.harness_fingerprint,
            paired_seeds=request.paired_seeds,
            digest_fingerprint=request.digest_fingerprint,
            base_probe=self._base_legacy_probe if request.arm_name != "base" else None,
        )
        legacy_res = self._probe_port.probe(legacy_req)
        if request.arm_name == "base":
            self._base_legacy_probe = legacy_res
        if legacy_res.locked_blind_metrics is None or legacy_res.canary_metrics is None:
            return ProbeRewardOutcome(
                arm_name=request.arm_name,
                harness_fingerprint=request.harness_fingerprint,
                paired_seeds=legacy_res.paired_seeds,
                reward_pack=None,
                comparable=False,
                failure_reasons=(
                    *legacy_res.hard_guardrail_failures,
                    *legacy_res.incomparable_reasons,
                    "missing locked_blind_metrics or canary_metrics for RewardPack construction",
                ),
                metadata=dict(legacy_res.metadata),
            )
        try:
            pack = RewardPack.from_eval_artifacts(
                legacy_res.locked_blind_metrics,
                legacy_res.canary_metrics,
                acoustic_gate_report=legacy_res.acoustic_gate_report,
                flywheel_summary=self._default_fw,
                label=f"{request.arm_name}:{request.harness_fingerprint[:10]}",
                allow_legacy_defaults=False,
            )
        except (RewardPackValidationError, TypeError, KeyError) as exc:
            return ProbeRewardOutcome(
                arm_name=request.arm_name,
                harness_fingerprint=request.harness_fingerprint,
                paired_seeds=legacy_res.paired_seeds,
                reward_pack=None,
                comparable=False,
                failure_reasons=(
                    f"RewardPack validation failed: {exc}",
                    *legacy_res.hard_guardrail_failures,
                    *legacy_res.incomparable_reasons,
                ),
                metadata=dict(legacy_res.metadata),
            )
        return ProbeRewardOutcome(
            arm_name=request.arm_name,
            harness_fingerprint=request.harness_fingerprint,
            paired_seeds=legacy_res.paired_seeds,
            reward_pack=pack,
            comparable=bool(legacy_res.comparable),
            failure_reasons=tuple(legacy_res.hard_guardrail_failures) + tuple(legacy_res.incomparable_reasons),
            metadata=dict(legacy_res.metadata),
        )


class StubRewardPackProbeAdapter:
    """Deterministic zero-GPU `ProbeEvaluatorPort` adapter returning scripted `RewardPack`s."""

    def __init__(
        self,
        outcomes_by_arm: Union[
            Mapping[str, Union[RewardPack, ProbeRewardOutcome]],
            Callable[[ProbeEvalRequest], Union[RewardPack, ProbeRewardOutcome]],
        ],
    ) -> None:
        self._source = outcomes_by_arm
        self.requests: List[ProbeEvalRequest] = []

    def evaluate(self, request: ProbeEvalRequest) -> ProbeRewardOutcome:
        self.requests.append(request)
        if callable(self._source):
            res = self._source(request)
        else:
            if request.arm_name not in self._source:
                return ProbeRewardOutcome(
                    arm_name=request.arm_name,
                    harness_fingerprint=request.harness_fingerprint,
                    paired_seeds=request.paired_seeds,
                    reward_pack=None,
                    comparable=False,
                    failure_reasons=(f"no stub RewardPack configured for arm={request.arm_name!r}",),
                )
            res = self._source[request.arm_name]
        if isinstance(res, ProbeRewardOutcome):
            return res
        return ProbeRewardOutcome(
            arm_name=request.arm_name,
            harness_fingerprint=request.harness_fingerprint,
            paired_seeds=request.paired_seeds,
            reward_pack=res,
            comparable=True,
        )


# ---------------------------------------------------------------------------
# Port (c): ProposerPort + MagpieLlmProposerAdapter & DeterministicRuleProposerAdapter
# ---------------------------------------------------------------------------

class ProposerPort(Protocol):
    """Port for generating two-track (`invariant` / `domain`) ExecutionHarness candidate patches."""

    def propose(
        self,
        digest: PainPointDigest,
        base_snapshot: Mapping[str, Any],
        *,
        cost_budget: Optional[CostBudgetLedger] = None,
        experience_guidance: Optional[Any] = None,
    ) -> HarnessProposalBatch: ...


class DeterministicRuleProposerAdapter:
    """Zero-LLM deterministic `ProposerPort` adapter backed by `DeterministicRuleHarnessProposer`."""

    def __init__(self, inner: Optional[DeterministicRuleHarnessProposer] = None) -> None:
        self._inner = inner or DeterministicRuleHarnessProposer()

    def propose(
        self,
        digest: PainPointDigest,
        base_snapshot: Mapping[str, Any],
        *,
        cost_budget: Optional[CostBudgetLedger] = None,
        experience_guidance: Optional[Any] = None,
    ) -> HarnessProposalBatch:
        return self._inner.propose(
            digest,
            base_snapshot,
            cost_budget=cost_budget,
            experience_guidance=experience_guidance,
        )


class MagpieLlmProposerAdapter:
    """`CostBudgetLedger`-guarded Magpie LLM `ProposerPort` adapter with optional rule fallback."""

    def __init__(
        self,
        chat_client: Any,
        *,
        fallback_proposer: Optional[ProposerPort] = None,
        fallback_on_budget_exhausted: bool = False,
        max_tokens: int = 1200,
        temperature: float = 0.2,
    ) -> None:
        self._inner = MagpieHarnessProposer(
            chat_client,
            fallback_proposer=fallback_proposer,
            fallback_on_budget_exhausted=fallback_on_budget_exhausted,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def propose(
        self,
        digest: PainPointDigest,
        base_snapshot: Mapping[str, Any],
        *,
        cost_budget: Optional[CostBudgetLedger] = None,
        experience_guidance: Optional[Any] = None,
    ) -> HarnessProposalBatch:
        return self._inner.propose(
            digest,
            base_snapshot,
            cost_budget=cost_budget,
            experience_guidance=experience_guidance,
        )


# ---------------------------------------------------------------------------
# Port (d): ExperienceStorePort + JsonlStoreAdapter & InMemoryStoreAdapter
# ---------------------------------------------------------------------------

class ExperienceStorePort(Protocol):
    """Port for SIM-indexed, ReHarness-revisable, zero-leakage experience persistence & retrieval."""

    def append(
        self,
        entry: HarnessingExperienceEntry,
        *,
        extra_forbidden_norms: Optional[Set[str]] = None,
    ) -> HarnessingExperienceEntry: ...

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
    ) -> Tuple[HarnessingExperienceEntry, ExperienceRevisionRecord]: ...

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
    ) -> ExperienceRetrievalResult: ...

    def read_all(self, *, include_superseded: bool = False) -> List[HarnessingExperienceEntry]: ...

    def read_revision_audit(
        self, *, target_entry_id: Optional[str] = None
    ) -> List[ExperienceRevisionRecord]: ...

    def index_by_root_cause(
        self, *, include_superseded: bool = False
    ) -> Dict[str, List[HarnessingExperienceEntry]]: ...

    def reconcile_with_evidence(
        self,
        new_entry: HarnessingExperienceEntry,
        *,
        evidence_source: str,
        retrieved_entry_ids: Sequence[str] = (),
        extra_forbidden_norms: Optional[Set[str]] = None,
    ) -> List[ExperienceRevisionRecord]: ...


class JsonlStoreAdapter:
    """Disk-backed `ExperienceStorePort` adapter delegating to `HarnessingExperienceStore`."""

    def __init__(self, rsi_root_or_path: Path) -> None:
        self._store = HarnessingExperienceStore(rsi_root_or_path)

    @property
    def path(self) -> Path:
        return self._store.path

    def append(
        self,
        entry: HarnessingExperienceEntry,
        *,
        extra_forbidden_norms: Optional[Set[str]] = None,
    ) -> HarnessingExperienceEntry:
        return self._store.append(entry, extra_forbidden_norms=extra_forbidden_norms)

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
        return self._store.revise(
            target_entry_id,
            action=action,
            evidence_round_id=evidence_round_id,
            evidence_source=evidence_source,
            evidence_summary=evidence_summary,
            reason=reason,
            new_weight=new_weight,
            superseded_by=superseded_by,
            observed_effect=observed_effect,
            recommended_action=recommended_action,
            soft_hurt_penalty=soft_hurt_penalty,
            eval_context_patch=eval_context_patch,
            extra_forbidden_norms=extra_forbidden_norms,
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
        return self._store.retrieve(
            failure_clusters=failure_clusters,
            cues=cues,
            target_paths=target_paths,
            root_causes=root_causes,
            max_per_category=max_per_category,
            include_superseded=include_superseded,
            avoid_weight_threshold=avoid_weight_threshold,
        )

    def read_all(self, *, include_superseded: bool = False) -> List[HarnessingExperienceEntry]:
        return self._store.read_all(include_superseded=include_superseded)

    def read_revision_audit(
        self, *, target_entry_id: Optional[str] = None
    ) -> List[ExperienceRevisionRecord]:
        return self._store.read_revision_audit(target_entry_id=target_entry_id)

    def index_by_root_cause(
        self, *, include_superseded: bool = False
    ) -> Dict[str, List[HarnessingExperienceEntry]]:
        return self._store.index_by_root_cause(include_superseded=include_superseded)

    def reconcile_with_evidence(
        self,
        new_entry: HarnessingExperienceEntry,
        *,
        evidence_source: str,
        retrieved_entry_ids: Sequence[str] = (),
        extra_forbidden_norms: Optional[Set[str]] = None,
    ) -> List[ExperienceRevisionRecord]:
        return self._store.reconcile_with_evidence(
            new_entry,
            evidence_source=evidence_source,
            retrieved_entry_ids=retrieved_entry_ids,
            extra_forbidden_norms=extra_forbidden_norms,
        )


class InMemoryStoreAdapter:
    """Pure in-memory `ExperienceStorePort` adapter with identical SIM, ReHarness & zero-leakage semantics."""

    def __init__(self) -> None:
        self._raw_entries: List[HarnessingExperienceEntry] = []
        self._revisions: List[ExperienceRevisionRecord] = []

    def append(
        self,
        entry: HarnessingExperienceEntry,
        *,
        extra_forbidden_norms: Optional[Set[str]] = None,
    ) -> HarnessingExperienceEntry:
        if entry.attribution not in VALID_ATTRIBUTIONS:
            raise ValueError(f"Unsupported attribution: {entry.attribution!r}")
        if entry.attribution == ATTR_CONFOUNDED:
            raise ValueError(
                "Refusing to persist `confounded` attribution into InMemoryStoreAdapter (must be NO_ENTRY)"
            )
        validate_experience_zero_leakage(
            entry.to_dict(),
            context=f"in_memory_experience:{entry.entry_id}",
            extra_forbidden_norms=extra_forbidden_norms,
        )
        self._raw_entries.append(entry)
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
        if action not in VALID_REVISION_ACTIONS:
            raise ValueError(f"Invalid revision action {action!r}; expected one of {VALID_REVISION_ACTIONS}")
        target_map = {e.entry_id: e for e in self.read_all(include_superseded=True)}
        if target_entry_id not in target_map:
            raise KeyError(f"Cannot revise unknown experience entry_id: {target_entry_id!r}")
        cur = target_map[target_entry_id]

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
                target_entry_id, action, evidence_round_id, evidence_source, len(self._revisions)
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
        validate_experience_zero_leakage(
            rev.to_dict(),
            context=f"in_memory_experience_revision:{rev.revision_id}",
            extra_forbidden_norms=extra_forbidden_norms,
        )
        self._revisions.append(rev)
        return apply_revision_to_entry(cur, rev), rev

    def read_all(self, *, include_superseded: bool = False) -> List[HarnessingExperienceEntry]:
        return _materialize_entries(self._raw_entries, self._revisions, include_superseded=include_superseded)

    def read_revision_audit(
        self, *, target_entry_id: Optional[str] = None
    ) -> List[ExperienceRevisionRecord]:
        if target_entry_id is None:
            return list(self._revisions)
        return [r for r in self._revisions if r.target_entry_id == target_entry_id]

    def index_by_root_cause(
        self, *, include_superseded: bool = False
    ) -> Dict[str, List[HarnessingExperienceEntry]]:
        buckets: Dict[str, List[HarnessingExperienceEntry]] = {rc: [] for rc in VALID_ROOT_CAUSES}
        for e in self.read_all(include_superseded=include_superseded):
            buckets.setdefault(e.root_cause, []).append(e)
        return {k: v for k, v in buckets.items() if v}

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

    def reconcile_with_evidence(
        self,
        new_entry: HarnessingExperienceEntry,
        *,
        evidence_source: str,
        retrieved_entry_ids: Sequence[str] = (),
        extra_forbidden_norms: Optional[Set[str]] = None,
    ) -> List[ExperienceRevisionRecord]:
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
            if not same_surface:
                continue
            if prior.attribution == ATTR_HURT and new_entry.attribution == ATTR_HELPED:
                _, rev = self.revise(
                    prior.entry_id,
                    action=REVISION_SUPERSEDE,
                    evidence_round_id=new_entry.round_id,
                    evidence_source=evidence_source,
                    evidence_summary=new_entry.evidence_summary,
                    reason=f"Superseded stale hurt entry with positive trajectory {new_entry.entry_id}",
                    superseded_by=new_entry.entry_id,
                    extra_forbidden_norms=extra_forbidden_norms,
                )
                applied.append(rev)
            elif prior.attribution == ATTR_HELPED and new_entry.attribution == ATTR_HURT:
                _, rev = self.revise(
                    prior.entry_id,
                    action=REVISION_DOWNWEIGHT,
                    evidence_round_id=new_entry.round_id,
                    evidence_source=evidence_source,
                    evidence_summary=new_entry.evidence_summary,
                    reason=f"Downweighted prior helped entry after isolated regression {new_entry.entry_id}",
                    extra_forbidden_norms=extra_forbidden_norms,
                )
                applied.append(rev)
            elif prior.attribution == ATTR_HURT and new_entry.attribution == ATTR_NO_OBSERVED_EFFECT:
                _, rev = self.revise(
                    prior.entry_id,
                    action=REVISION_DOWNWEIGHT,
                    evidence_round_id=new_entry.round_id,
                    evidence_source=evidence_source,
                    evidence_summary=new_entry.evidence_summary,
                    reason=f"Downweighted prior hurt penalty after clean neutral trajectory {new_entry.entry_id}",
                    extra_forbidden_norms=extra_forbidden_norms,
                )
                applied.append(rev)
            elif prior.entry_id in retrieved_set and prior.attribution == ATTR_HURT and new_entry.attribution == ATTR_HELPED:
                _, rev = self.revise(
                    prior.entry_id,
                    action=REVISION_SUPERSEDE,
                    evidence_round_id=new_entry.round_id,
                    evidence_source=evidence_source,
                    evidence_summary=new_entry.evidence_summary,
                    reason=f"Superseded retrieved hurt entry via {new_entry.entry_id}",
                    superseded_by=new_entry.entry_id,
                    extra_forbidden_norms=extra_forbidden_norms,
                )
                applied.append(rev)
        return applied


# ---------------------------------------------------------------------------
# Engine Value Objects & 3-Entry Deep Module: FlywheelEvolutionEngine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FlywheelIngestionBundle:
    """Output of `FlywheelEvolutionEngine.ingest_and_attribute`."""

    digest: PainPointDigest
    timr: float
    uplink_dropped_chunks: int
    root_cause_counts: Dict[str, int]
    active_root_causes: Tuple[str, ...]
    cues: Tuple[str, ...]
    failure_clusters: Tuple[str, ...]
    retrieved_experience: ExperienceRetrievalResult
    consume_summary: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class FlywheelStepOutcome:
    """Output of `FlywheelEvolutionEngine.run_harness_step`."""

    decision: str
    adopted: bool
    selected_track: str
    mode: str
    base_fingerprint: str
    selected_fingerprint: str
    selected_patch: Dict[str, Any]
    selected_snapshot: Dict[str, Any]
    changed_paths: Tuple[str, ...]
    paired_seeds: Tuple[int, ...]
    base_pack: Optional[RewardPack]
    selected_pack: Optional[RewardPack]
    arm_packs: Dict[str, Optional[RewardPack]]
    arm_verdicts: Dict[str, PromotionVerdict]
    soft_hurt_verdicts: Dict[str, SoftHurtVerdict]
    proposals_audit: Dict[str, Any]
    probe_comparisons: Dict[str, Any]
    composition_audit: Dict[str, Any]
    retrieved_experience: ExperienceRetrievalResult
    policy_check: Optional[PolicyCheckResult]
    reasons: Tuple[str, ...]
    step_record: Dict[str, Any]


@dataclass(frozen=True)
class FlywheelCommitOutcome:
    """Output of `FlywheelEvolutionEngine.reflect_and_commit`."""

    round_id: int
    reflection_summary: ReflectionSummary
    committed_entry_ids: Tuple[str, ...]
    revisions_applied: Tuple[ExperienceRevisionRecord, ...]
    artifact_paths: Dict[str, str]


def _pack_to_regret_metrics(pack: RewardPack) -> Dict[str, float]:
    return {
        "blind_composite": pack.blind_composite,
        "canary_composite": pack.canary_composite,
        "canary_timing_score": pack.canary_timing_score,
        "canary_semantic_score": pack.canary_semantic_score,
        "silence_f1": pack.silence_f1,
        "align_cer_mean": pack.align_cer_mean,
        "all10_align_cer": pack.all10_align_cer,
        "tts5_align_cer": pack.tts5_align_cer,
        "timr": pack.timr,
        "ttfa_first_audio_ms_p95": pack.ttfa_first_audio_ms_p95,
    }


def _attribute_digest_root_causes(
    digest: PainPointDigest,
    *,
    timr: float = 0.0,
    uplink_dropped_chunks: int = 0,
) -> Dict[str, int]:
    counts: Dict[str, int] = {}

    def _bump(rc: str, n: int) -> None:
        if n > 0:
            counts[rc] = counts.get(rc, 0) + int(n)

    if timr > 0.0:
        _bump("escalation_timeout", 1)
    if uplink_dropped_chunks > 0:
        _bump("acoustic_frontend", uplink_dropped_chunks)

    for cat, n in digest.preference_counts.items():
        if n > 0:
            rc = classify_root_cause(cues=(f"preference:{cat}",))
            _bump(rc, n)
    for tag, n in digest.prosody_tag_counts.items():
        if n > 0:
            rc = classify_root_cause(cues=(f"prosody:{tag}",))
            _bump(rc, n)
    for fb, n in digest.feedback_counts.items():
        if n > 0 and fb != "explicit_micro_feedback":
            rc = classify_root_cause(cues=(f"feedback:{fb}",))
            _bump(rc, n)
    if digest.route_misclassification_count > 0:
        _bump("tool_routing", digest.route_misclassification_count)
    if digest.mixed_en_token_counts:
        _bump("clause_tts", sum(digest.mixed_en_token_counts.values()))
    for cl in digest.simulation_failure_clusters:
        rc = classify_root_cause(
            failure_clusters=(str(cl.get("cluster_id") or ""), str(cl.get("family") or "")),
            evidence_summary=str(cl.get("summary") or ""),
        )
        _bump(rc, int(cl.get("count", 1)))
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


class FlywheelEvolutionEngine:
    """Deep module orchestrating the offline full-duplex RSI flywheel across 4 explicit Ports."""

    def __init__(
        self,
        *,
        validator: HarnessValidatorPort,
        probe: ProbeEvaluatorPort,
        proposer: ProposerPort,
        experience_store: ExperienceStorePort,
        thresholds: ParetoThresholds = DEFAULT_PARETO_THRESHOLDS,
        soft_hurt_policy: GuardSoftHurtPolicy = DEFAULT_GUARD_SOFT_HURT_POLICY,
        enforce_zero_leakage: bool = True,
        attempt_composition: bool = True,
    ) -> None:
        self._validator = validator
        self._probe = probe
        self._proposer = proposer
        self._experience_store = experience_store
        self._thresholds = thresholds
        self._soft_hurt_policy = soft_hurt_policy
        self._enforce_zero_leakage = bool(enforce_zero_leakage)
        self._attempt_composition = bool(attempt_composition)

    # ------------------------------------------------------------------
    # Entry 1: ingest_and_attribute
    # ------------------------------------------------------------------
    def ingest_and_attribute(
        self,
        flywheel_source: Union[Path, PainPointDigest],
        *,
        simulation_failure_clusters: Optional[Sequence[Mapping[str, Any]]] = None,
        work_dir: Optional[Path] = None,
        strict_leakage: bool = False,
        consume_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> FlywheelIngestionBundle:
        """Ingest daily flywheel traces/digest, attribute SIM root causes, and retrieve experience priors."""
        consume_summary: Optional[Dict[str, Any]] = None
        if isinstance(flywheel_source, PainPointDigest):
            digest = flywheel_source
            if self._enforce_zero_leakage:
                probe_items = digest.to_leakage_probe_items()
                if probe_items:
                    assert_zero_leakage(probe_items, context="flywheel_engine_ingest")
        else:
            src = Path(flywheel_source)
            has_consumed = src.is_dir() and any(
                (src / f).is_file()
                for f in ("flywheel_summary.json", "preference_events.jsonl", "prosody_pain_points.jsonl")
            )
            if has_consumed:
                consumed_dir = src
                summary_path = src / "flywheel_summary.json"
                if summary_path.is_file():
                    consume_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            else:
                fw_root = src.parent if src.is_file() else src
                out_dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="flywheel_ingest_"))
                c_fn = consume_fn or consume_daily_flywheel
                consume_summary = c_fn(fw_root, out_dir, enforce_zero_leakage=self._enforce_zero_leakage)
                consumed_dir = out_dir

            digest = ingest_flywheel_pain_points(
                consumed_dir,
                simulation_failure_clusters=simulation_failure_clusters,
                enforce_zero_leakage=self._enforce_zero_leakage,
                strict_leakage=strict_leakage,
            )

        timr = 0.0
        uplink_dropped = 0
        if isinstance(consume_summary, Mapping):
            if consume_summary.get("timr") is not None:
                timr = float(consume_summary["timr"])
            elif isinstance(consume_summary.get("timr_summary"), Mapping):
                timr = float(consume_summary["timr_summary"].get("timr", 0.0))
            if consume_summary.get("uplink_dropped_chunks") is not None:
                uplink_dropped = max(0, int(consume_summary["uplink_dropped_chunks"]))

        rc_counts = _attribute_digest_root_causes(
            digest, timr=timr, uplink_dropped_chunks=uplink_dropped
        )
        active_rcs = tuple(rc_counts.keys())
        cues = _extract_digest_cues(
            {
                "preference_counts": digest.preference_counts,
                "prosody_tag_counts": digest.prosody_tag_counts,
                "feedback_counts": digest.feedback_counts,
                "route_misclassification_count": digest.route_misclassification_count,
                "failure_kind_counts": digest.failure_kind_counts,
                "mixed_en_tokens": list(digest.mixed_en_token_counts.keys()),
            }
        )
        clusters = tuple(
            sorted(
                {
                    str(c.get("cluster_id"))
                    for c in digest.simulation_failure_clusters
                    if isinstance(c, Mapping) and c.get("cluster_id")
                }
            )
        )
        retrieved = self._experience_store.retrieve(
            failure_clusters=clusters,
            cues=cues,
            root_causes=active_rcs,
        )
        return FlywheelIngestionBundle(
            digest=digest,
            timr=round(timr, 4),
            uplink_dropped_chunks=uplink_dropped,
            root_cause_counts=rc_counts,
            active_root_causes=active_rcs,
            cues=cues,
            failure_clusters=clusters,
            retrieved_experience=retrieved,
            consume_summary=consume_summary,
        )

    # ------------------------------------------------------------------
    # Entry 2: run_harness_step
    # ------------------------------------------------------------------
    def run_harness_step(
        self,
        bundle: FlywheelIngestionBundle,
        *,
        base_snapshot: Optional[Mapping[str, Any]] = None,
        mode: str = "harness-only",
        paired_seeds: Tuple[int, ...] = PAIRED_LOCKED_EVAL_SEEDS,
        historical_baselines: Optional[Sequence[Union[RewardPack, Mapping[str, Any]]]] = None,
        thresholds: Optional[ParetoThresholds] = None,
        soft_hurt_policy: Optional[GuardSoftHurtPolicy] = None,
        cost_budget: Optional[CostBudgetLedger] = None,
        base_dir: Optional[Path] = None,
        replay_input: Optional[Path] = None,
        front_model_policy_args: Optional[Mapping[str, Any]] = None,
    ) -> FlywheelStepOutcome:
        """Execute Propose -> Validate -> Probe (`RewardPack`) -> Promotion + GUARD Soft-HURT -> Compose."""
        eff_thresholds = thresholds or self._thresholds
        eff_guard = soft_hurt_policy or self._soft_hurt_policy
        base_snap = (
            copy.deepcopy(dict(base_snapshot))
            if base_snapshot is not None
            else default_execution_harness_snapshot()
        )
        _canonicalize_snapshot_inplace(base_snap)
        base_fp = compute_harness_fingerprint(base_snap)
        seeds_tuple = tuple(int(s) for s in paired_seeds)

        # Optional Rust check-policy pre-flight on front-model spec
        policy_check: Optional[PolicyCheckResult] = None
        if front_model_policy_args is not None:
            policy_check = self._validator.validate_front_model_policy(**dict(front_model_policy_args))
            if not policy_check.valid:
                return self._finalize_step(
                    decision=DECISION_KEEP_BASE,
                    selected_track="base",
                    mode=mode,
                    base_snap=base_snap,
                    selected_snap=base_snap,
                    base_fp=base_fp,
                    selected_fp=base_fp,
                    selected_patch={},
                    changed_paths=(),
                    paired_seeds=seeds_tuple,
                    bundle=bundle,
                    base_pack=None,
                    selected_pack=None,
                    arm_packs={},
                    arm_verdicts={},
                    soft_hurt_verdicts={},
                    proposals_audit={"proposer_name": "skipped", "budget_exhausted": False, "notes": [], "accepted": [], "rejected": []},
                    probe_comparisons={},
                    composition_audit={"attempted": False, "composable": False, "conflicts": [], "secondary_probe_passed": False},
                    policy_check=policy_check,
                    reasons=[f"KEEP_BASE: front-model check-policy failed: {policy_check.error}"],
                    cost_budget=cost_budget,
                )

        # 1. Propose two-track candidates via ProposerPort
        proposal_batch = _invoke_proposer(
            self._proposer,
            bundle.digest,
            copy.deepcopy(base_snap),
            cost_budget=cost_budget,
            experience_guidance=bundle.retrieved_experience,
        )

        # 2. Validate each proposed patch via HarnessValidatorPort (Rust CLI single source of truth)
        validated: Dict[str, Tuple[HarnessCandidateProposal, PatchValidationResult]] = {}
        accepted_audit: List[Dict[str, Any]] = []
        rejected_audit: List[Dict[str, Any]] = []

        for expected_track, prop in (
            ("invariant", proposal_batch.invariant),
            ("domain", proposal_batch.domain),
        ):
            if prop is None:
                continue
            val_res = self._validator.validate_patch(
                prop.patch,
                base_snapshot=base_snap,
                base_dir=base_dir,
                replay_input=replay_input,
                enforce_zero_leakage=self._enforce_zero_leakage,
            )
            if not val_res.valid:
                rejected_audit.append(
                    {
                        "track": expected_track,
                        "proposal_id": prop.proposal_id,
                        "source": prop.source,
                        "rationale": prop.rationale,
                        "errors": [dict(e) for e in val_res.errors],
                    }
                )
                continue
            if not val_res.changed_paths:
                rejected_audit.append(
                    {
                        "track": expected_track,
                        "proposal_id": prop.proposal_id,
                        "source": prop.source,
                        "rationale": prop.rationale,
                        "errors": [{"code": "empty_patch", "field": "$", "reason": "zero effective diff vs base"}],
                    }
                )
                continue
            validated[expected_track] = (prop, val_res)
            accepted_audit.append(
                {
                    "track": expected_track,
                    "proposal_id": prop.proposal_id,
                    "source": prop.source,
                    "rationale": prop.rationale,
                    "target_signals": list(prop.target_signals),
                    "changed_paths": list(val_res.changed_paths),
                    "fingerprint": val_res.fingerprint,
                }
            )

        proposals_audit: Dict[str, Any] = {
            "proposer_name": proposal_batch.proposer_name,
            "budget_exhausted": proposal_batch.budget_exhausted,
            "notes": list(proposal_batch.notes),
            "accepted": accepted_audit,
            "rejected": rejected_audit,
        }
        probe_comparisons: Dict[str, Any] = {}
        composition_audit: Dict[str, Any] = {
            "attempted": False,
            "composable": False,
            "conflicts": [],
            "secondary_probe_passed": False,
        }
        arm_packs: Dict[str, Optional[RewardPack]] = {}
        arm_verdicts: Dict[str, PromotionVerdict] = {}
        soft_hurt_verdicts: Dict[str, SoftHurtVerdict] = {}

        if not validated:
            reason = (
                f"KEEP_BASE: all {len(rejected_audit)} proposed patch(es) failed validation/leakage checks."
                if rejected_audit
                else (
                    "KEEP_BASE: proposer CostBudget exhausted."
                    if proposal_batch.budget_exhausted
                    else "KEEP_BASE: no actionable candidate patch proposed."
                )
            )
            return self._finalize_step(
                decision=DECISION_KEEP_BASE,
                selected_track="base",
                mode=mode,
                base_snap=base_snap,
                selected_snap=base_snap,
                base_fp=base_fp,
                selected_fp=base_fp,
                selected_patch={},
                changed_paths=(),
                paired_seeds=seeds_tuple,
                bundle=bundle,
                base_pack=None,
                selected_pack=None,
                arm_packs=arm_packs,
                arm_verdicts=arm_verdicts,
                soft_hurt_verdicts=soft_hurt_verdicts,
                proposals_audit=proposals_audit,
                probe_comparisons=probe_comparisons,
                composition_audit=composition_audit,
                policy_check=policy_check,
                reasons=[reason],
                cost_budget=cost_budget,
            )

        # 3. Probe base arm via ProbeEvaluatorPort -> immutable RewardPack
        base_req = ProbeEvalRequest(
            arm_name="base",
            harness_snapshot=copy.deepcopy(base_snap),
            harness_overlay={},
            harness_fingerprint=base_fp,
            paired_seeds=seeds_tuple,
            digest_fingerprint=bundle.digest.digest_fingerprint,
            mode=mode,
            base_outcome=None,
        )
        base_out = self._probe.evaluate(base_req)
        arm_packs["base"] = base_out.reward_pack
        probe_comparisons["base"] = base_out.to_summary_dict()

        if not base_out.comparable or base_out.reward_pack is None:
            return self._finalize_step(
                decision=DECISION_KEEP_BASE,
                selected_track="base",
                mode=mode,
                base_snap=base_snap,
                selected_snap=base_snap,
                base_fp=base_fp,
                selected_fp=base_fp,
                selected_patch={},
                changed_paths=(),
                paired_seeds=seeds_tuple,
                bundle=bundle,
                base_pack=base_out.reward_pack,
                selected_pack=base_out.reward_pack,
                arm_packs=arm_packs,
                arm_verdicts=arm_verdicts,
                soft_hurt_verdicts=soft_hurt_verdicts,
                proposals_audit=proposals_audit,
                probe_comparisons=probe_comparisons,
                composition_audit=composition_audit,
                policy_check=policy_check,
                reasons=[
                    "KEEP_BASE: base RewardPack missing or non-comparable: "
                    + "; ".join(base_out.failure_reasons or ("comparable=False",))
                ],
                cost_budget=cost_budget,
            )

        base_pack = base_out.reward_pack
        base_reg_metrics = _pack_to_regret_metrics(base_pack)

        def _score_arm(
            arm_name: str,
            val_res: PatchValidationResult,
        ) -> Tuple[bool, float, Optional[RewardPack]]:
            assert val_res.resolved_snapshot is not None and val_res.fingerprint is not None
            req = ProbeEvalRequest(
                arm_name=arm_name,
                harness_snapshot=copy.deepcopy(val_res.resolved_snapshot),
                harness_overlay=copy.deepcopy(val_res.patch),
                harness_fingerprint=val_res.fingerprint,
                paired_seeds=seeds_tuple,
                digest_fingerprint=bundle.digest.digest_fingerprint,
                mode=mode,
                base_outcome=base_out,
            )
            out = self._probe.evaluate(req)
            arm_packs[arm_name] = out.reward_pack

            if not out.comparable or out.reward_pack is None or out.paired_seeds != seeds_tuple:
                incomp_reasons = list(out.failure_reasons)
                if out.paired_seeds != seeds_tuple:
                    incomp_reasons.append(f"paired_seeds mismatch: {list(out.paired_seeds)} != {list(seeds_tuple)}")
                if not incomp_reasons:
                    incomp_reasons.append("candidate probe non-comparable or missing RewardPack")
                sh = evaluate_guard_soft_hurt(
                    delta_gain=0.0,
                    delta_hurt=0.0,
                    delta_gap=0.0,
                    comparable=False,
                    policy=eff_guard,
                )
                soft_hurt_verdicts[arm_name] = sh
                probe_comparisons[arm_name] = {
                    "arm_name": arm_name,
                    "evaluation_mode": "reward_pack_promotion",
                    "passed": False,
                    "comparable": False,
                    "hard_guardrails_passed": False,
                    "zero_regression_passed": False,
                    "acoustic_gate_passed": False,
                    "primary_delta": 0.0,
                    "rank_score": 0.0,
                    "soft_hurt": sh.to_dict(),
                    "reasons": incomp_reasons,
                }
                return False, 0.0, out.reward_pack

            cand_pack = out.reward_pack
            verdict = evaluate_promotion(
                base_pack,
                cand_pack,
                history=historical_baselines,
                thresholds=eff_thresholds,
                mode=mode,
            )
            arm_verdicts[arm_name] = verdict

            cand_reg_metrics = _pack_to_regret_metrics(cand_pack)
            delta_gain, delta_hurt, delta_gap, max_axis_hurt = compute_directional_regret_from_metrics(
                base_reg_metrics,
                cand_reg_metrics,
                target_goals={
                    "blind_composite": min(1.0, base_pack.blind_composite + eff_thresholds.min_strict_composite_gain),
                    "canary_composite": min(1.0, base_pack.canary_composite + eff_thresholds.min_strict_composite_gain),
                    "timr": 0.0,
                },
            )
            rc = classify_root_cause(changed_paths=val_res.changed_paths, cues=bundle.cues)
            sh = evaluate_guard_soft_hurt(
                delta_gain=delta_gain,
                delta_hurt=delta_hurt,
                delta_gap=delta_gap,
                max_axis_hurt=max_axis_hurt,
                hard_guardrails_passed=verdict.hard_guardrails_passed and not out.failure_reasons,
                comparable=verdict.valid_inputs and verdict.acoustic_gate_comparable,
                changed_paths=val_res.changed_paths,
                root_cause=rc,
                experience_retrieval=bundle.retrieved_experience,
                policy=eff_guard,
            )
            soft_hurt_verdicts[arm_name] = sh

            promo_ok = verdict.decision in (DECISION_PROMOTED, DECISION_PENDING_HUMAN_SIGNOFF)
            arm_passed = promo_ok and sh.allowed and (not out.failure_reasons)
            delta_can = float(verdict.scores.get("delta_canary_composite", 0.0))
            delta_blind = float(verdict.scores.get("delta_blind_composite", 0.0))
            primary_delta = round(max(delta_can, delta_blind), 4)
            rank_score = round(delta_can + delta_blind - sh.effective_regret, 4)
            combined_reasons = list(out.failure_reasons) + list(verdict.reasons)
            if not sh.allowed:
                combined_reasons.extend(sh.reasons)

            probe_comparisons[arm_name] = {
                "arm_name": arm_name,
                "evaluation_mode": "reward_pack_promotion",
                "passed": arm_passed,
                "comparable": verdict.valid_inputs and verdict.acoustic_gate_comparable,
                "hard_guardrails_passed": verdict.hard_guardrails_passed and not out.failure_reasons,
                "zero_regression_passed": verdict.zero_regression_passed and sh.allowed,
                "acoustic_gate_passed": verdict.acoustic_gate_passed,
                "strict_improvement_passed": verdict.strict_improvement_passed,
                "promotion_decision": verdict.decision,
                "requires_human_blind_signoff": verdict.requires_human_blind_signoff,
                "base_pack_sha256": base_pack.pack_sha256,
                "cand_pack_sha256": cand_pack.pack_sha256,
                "primary_delta": primary_delta,
                "rank_score": rank_score,
                "soft_hurt": sh.to_dict(),
                "acoustic_gate": {
                    "evaluated": verdict.acoustic_gate_evaluated,
                    "passed": verdict.acoustic_gate_passed,
                    "thx02_comparable": verdict.acoustic_gate_comparable,
                },
                "reasons": combined_reasons,
            }
            return arm_passed, rank_score, cand_pack

        passed_tracks: Dict[str, Tuple[PatchValidationResult, float, RewardPack]] = {}
        for track in ("invariant", "domain"):
            if track not in validated:
                continue
            _, val_res = validated[track]
            ok, rank_score, cand_pack = _score_arm(track, val_res)
            if ok and cand_pack is not None:
                passed_tracks[track] = (val_res, rank_score, cand_pack)

        reasons: List[str] = []

        # 4. Disjoint dual-track Compose verified by validator + secondary RewardPack probe
        if self._attempt_composition and "invariant" in passed_tracks and "domain" in passed_tracks:
            composition_audit["attempted"] = True
            inv_val, inv_rank, _ = passed_tracks["invariant"]
            dom_val, dom_rank, _ = passed_tracks["domain"]
            merged, conflicts = _merge_overlay_dicts(inv_val.patch, dom_val.patch)
            composition_audit["conflicts"] = list(conflicts)
            if not conflicts:
                c_val = self._validator.validate_patch(
                    merged,
                    base_snapshot=base_snap,
                    base_dir=base_dir,
                    replay_input=replay_input,
                    enforce_zero_leakage=self._enforce_zero_leakage,
                )
                composition_audit["composable"] = c_val.valid
                if not c_val.valid:
                    composition_audit["conflicts"] = [
                        f"{e['field']} ({e['code']}): {e['reason']}" for e in c_val.errors
                    ]
                else:
                    comp_ok, comp_rank, comp_pack = _score_arm("composed", c_val)
                    best_single = max(inv_rank, dom_rank)
                    if comp_ok and comp_pack is not None and comp_rank >= best_single - _FLOAT_EPS:
                        composition_audit["secondary_probe_passed"] = True
                        assert c_val.resolved_snapshot is not None and c_val.fingerprint is not None
                        verdict = arm_verdicts["composed"]
                        final_dec = (
                            DECISION_PENDING_HUMAN_SIGNOFF
                            if verdict.requires_human_blind_signoff
                            else DECISION_ADOPT_COMPOSED
                        )
                        reasons.append(
                            f"{final_dec}: disjoint invariant+domain merge passed RewardPack + GUARD Soft-HURT "
                            f"(rank_score={comp_rank:+.4f} >= best_single={best_single:+.4f})"
                        )
                        return self._finalize_step(
                            decision=final_dec,
                            selected_track="composed",
                            mode=mode,
                            base_snap=base_snap,
                            selected_snap=c_val.resolved_snapshot,
                            base_fp=base_fp,
                            selected_fp=c_val.fingerprint,
                            selected_patch=c_val.patch,
                            changed_paths=c_val.changed_paths,
                            paired_seeds=seeds_tuple,
                            bundle=bundle,
                            base_pack=base_pack,
                            selected_pack=comp_pack,
                            arm_packs=arm_packs,
                            arm_verdicts=arm_verdicts,
                            soft_hurt_verdicts=soft_hurt_verdicts,
                            proposals_audit=proposals_audit,
                            probe_comparisons=probe_comparisons,
                            composition_audit=composition_audit,
                            policy_check=policy_check,
                            reasons=reasons,
                            cost_budget=cost_budget,
                        )

        # 5. Select winning single track or honest KEEP_BASE
        if passed_tracks:
            def _key(item: Tuple[str, Tuple[PatchValidationResult, float, RewardPack]]) -> Tuple[float, int, int]:
                t_name, (v_res, r_score, _) = item
                return (r_score, -len(v_res.changed_paths), 1 if t_name == "invariant" else 0)

            win_track, (win_val, win_rank, win_pack) = max(passed_tracks.items(), key=_key)
            assert win_val.resolved_snapshot is not None and win_val.fingerprint is not None
            verdict = arm_verdicts[win_track]
            if verdict.requires_human_blind_signoff:
                final_dec = DECISION_PENDING_HUMAN_SIGNOFF
            else:
                final_dec = DECISION_ADOPT_INVARIANT if win_track == "invariant" else DECISION_ADOPT_DOMAIN
            reasons.append(
                f"{final_dec}: {win_track} verified via RewardPack + GUARD Soft-HURT "
                f"(rank_score={win_rank:+.4f}, pack={win_pack.pack_sha256[:12]})"
            )
            return self._finalize_step(
                decision=final_dec,
                selected_track=win_track,
                mode=mode,
                base_snap=base_snap,
                selected_snap=win_val.resolved_snapshot,
                base_fp=base_fp,
                selected_fp=win_val.fingerprint,
                selected_patch=win_val.patch,
                changed_paths=win_val.changed_paths,
                paired_seeds=seeds_tuple,
                bundle=bundle,
                base_pack=base_pack,
                selected_pack=win_pack,
                arm_packs=arm_packs,
                arm_verdicts=arm_verdicts,
                soft_hurt_verdicts=soft_hurt_verdicts,
                proposals_audit=proposals_audit,
                probe_comparisons=probe_comparisons,
                composition_audit=composition_audit,
                policy_check=policy_check,
                reasons=reasons,
                cost_budget=cost_budget,
            )

        for t in ("invariant", "domain"):
            if t in probe_comparisons:
                t_r = probe_comparisons[t].get("reasons") or []
                reasons.append(f"{t} rejected: " + "; ".join(str(x) for x in t_r[:3]))
        if not reasons:
            reasons.append("KEEP_BASE: no candidate passed RewardPack + GUARD Soft-HURT gates.")

        return self._finalize_step(
            decision=DECISION_KEEP_BASE,
            selected_track="base",
            mode=mode,
            base_snap=base_snap,
            selected_snap=base_snap,
            base_fp=base_fp,
            selected_fp=base_fp,
            selected_patch={},
            changed_paths=(),
            paired_seeds=seeds_tuple,
            bundle=bundle,
            base_pack=base_pack,
            selected_pack=base_pack,
            arm_packs=arm_packs,
            arm_verdicts=arm_verdicts,
            soft_hurt_verdicts=soft_hurt_verdicts,
            proposals_audit=proposals_audit,
            probe_comparisons=probe_comparisons,
            composition_audit=composition_audit,
            policy_check=policy_check,
            reasons=reasons,
            cost_budget=cost_budget,
        )

    def _finalize_step(
        self,
        *,
        decision: str,
        selected_track: str,
        mode: str,
        base_snap: Mapping[str, Any],
        selected_snap: Mapping[str, Any],
        base_fp: str,
        selected_fp: str,
        selected_patch: Mapping[str, Any],
        changed_paths: Tuple[str, ...],
        paired_seeds: Tuple[int, ...],
        bundle: FlywheelIngestionBundle,
        base_pack: Optional[RewardPack],
        selected_pack: Optional[RewardPack],
        arm_packs: Dict[str, Optional[RewardPack]],
        arm_verdicts: Dict[str, PromotionVerdict],
        soft_hurt_verdicts: Dict[str, SoftHurtVerdict],
        proposals_audit: Mapping[str, Any],
        probe_comparisons: Mapping[str, Any],
        composition_audit: Mapping[str, Any],
        policy_check: Optional[PolicyCheckResult],
        reasons: Sequence[str],
        cost_budget: Optional[CostBudgetLedger],
    ) -> FlywheelStepOutcome:
        budget_snap = cost_budget.snapshot() if cost_budget is not None else None
        step_record = _build_step_record(
            decision=decision,
            selected_track=selected_track,
            base_snapshot=base_snap,
            selected_snapshot=selected_snap,
            base_fingerprint=base_fp,
            selected_fingerprint=selected_fp,
            digest=bundle.digest,
            paired_seeds=paired_seeds,
            proposals_audit=proposals_audit,
            probe_comparisons=probe_comparisons,
            composition_audit=composition_audit,
            reasons=reasons,
            cost_budget_snapshot=budget_snap,
        )
        step_record["mode"] = mode
        step_record["base_pack_sha256"] = base_pack.pack_sha256 if base_pack is not None else None
        step_record["selected_pack_sha256"] = selected_pack.pack_sha256 if selected_pack is not None else None
        adopted = decision in (DECISION_ADOPT_INVARIANT, DECISION_ADOPT_DOMAIN, DECISION_ADOPT_COMPOSED)
        return FlywheelStepOutcome(
            decision=decision,
            adopted=adopted,
            selected_track=selected_track,
            mode=mode,
            base_fingerprint=base_fp,
            selected_fingerprint=selected_fp,
            selected_patch=copy.deepcopy(dict(selected_patch)),
            selected_snapshot=copy.deepcopy(dict(selected_snap)),
            changed_paths=changed_paths,
            paired_seeds=paired_seeds,
            base_pack=base_pack,
            selected_pack=selected_pack,
            arm_packs=dict(arm_packs),
            arm_verdicts=dict(arm_verdicts),
            soft_hurt_verdicts=dict(soft_hurt_verdicts),
            proposals_audit=copy.deepcopy(dict(proposals_audit)),
            probe_comparisons=copy.deepcopy(dict(probe_comparisons)),
            composition_audit=copy.deepcopy(dict(composition_audit)),
            retrieved_experience=bundle.retrieved_experience,
            policy_check=policy_check,
            reasons=tuple(reasons),
            step_record=step_record,
        )

    # ------------------------------------------------------------------
    # Entry 3: reflect_and_commit
    # ------------------------------------------------------------------
    def reflect_and_commit(
        self,
        step_outcome: FlywheelStepOutcome,
        *,
        round_id: int,
        out_dir: Optional[Path] = None,
        extra_forbidden_norms: Optional[Set[str]] = None,
        min_evidence_delta: float = DEFAULT_MIN_EVIDENCE_DELTA,
        enable_reharness: bool = True,
    ) -> FlywheelCommitOutcome:
        """Attribute isolated step outcomes into SIM store, run ReHarness backward revision, and persist artifacts."""
        round_report: Dict[str, Any] = {
            "round_id": int(round_id),
            "mode": "harness-only",
            "ppc_step_record": step_outcome.step_record,
            "proposals_audit": step_outcome.proposals_audit,
            "probe_comparisons": step_outcome.probe_comparisons,
            "failure_clusters": [
                {"cluster_id": cid} for cid in step_outcome.retrieved_experience.query_clusters
            ],
        }
        raw_items = reflect_round_attribution(round_report, min_evidence_delta=min_evidence_delta)
        retrieved_ids = tuple(
            e.entry_id
            for e in (
                *step_outcome.retrieved_experience.helpful_lessons,
                *step_outcome.retrieved_experience.avoid_lessons,
                *step_outcome.retrieved_experience.no_effect_lessons,
            )
        )

        final_items: List[ReflectionItem] = []
        counts: Dict[str, int] = {k: 0 for k in VALID_ATTRIBUTIONS}
        recorded = 0
        no_entry = 0
        committed_ids: List[str] = []
        revisions_applied: List[ExperienceRevisionRecord] = []

        for it in raw_items:
            counts[it.attribution] = counts.get(it.attribution, 0) + 1
            if it.outcome == OUTCOME_RECORDED and it.entry is not None:
                try:
                    self._experience_store.append(it.entry, extra_forbidden_norms=extra_forbidden_norms)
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
                    committed_ids.append(it.entry.entry_id)
                    recorded += 1
                    if enable_reharness:
                        revs = self._experience_store.reconcile_with_evidence(
                            it.entry,
                            evidence_source=f"flywheel_r{int(round_id):02d}:{it.arm_name}",
                            retrieved_entry_ids=retrieved_ids,
                            extra_forbidden_norms=extra_forbidden_norms,
                        )
                        revisions_applied.extend(revs)
            else:
                final_items.append(it)
                no_entry += 1

        summary = ReflectionSummary(
            round_id=int(round_id),
            mode=step_outcome.mode,
            items=tuple(final_items),
            recorded_count=recorded,
            no_entry_count=no_entry,
            attributions_by_label=counts,
            revisions=tuple(revisions_applied),
        )

        artifact_paths: Dict[str, str] = {}
        if out_dir is not None:
            target = Path(out_dir)
            target.mkdir(parents=True, exist_ok=True)
            rec_path = target / "flywheel_step_record.json"
            rec_path.write_text(
                json.dumps(step_outcome.step_record, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            artifact_paths["flywheel_step_record"] = str(rec_path)

            ref_path = target / "flywheel_reflection.json"
            ref_path.write_text(
                json.dumps(summary.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            artifact_paths["flywheel_reflection"] = str(ref_path)

            if step_outcome.adopted and step_outcome.selected_patch:
                ov_path = target / "adopted_harness_overlay.json"
                ov_payload = {
                    "schema_version": EXECUTION_HARNESS_SCHEMA_VERSION,
                    **copy.deepcopy(step_outcome.selected_patch),
                }
                ov_path.write_text(
                    json.dumps(ov_payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                artifact_paths["adopted_harness_overlay"] = str(ov_path)

        return FlywheelCommitOutcome(
            round_id=int(round_id),
            reflection_summary=summary,
            committed_entry_ids=tuple(committed_ids),
            revisions_applied=tuple(revisions_applied),
            artifact_paths=artifact_paths,
        )
