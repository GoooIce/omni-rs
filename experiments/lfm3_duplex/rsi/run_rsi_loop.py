#!/usr/bin/env python3
"""Master CLI Orchestrator for the Continuous Multi-Round Full-Duplex RSI Closed Loop.

Supports:
  - `--rounds N`: continuously run N self-improvement rounds with automatic promotion/rollback
  - `--mode full|gates-only|backbone-only|alternating|harness-only`: control phase routing
    (`alternating` runs odd sub-rounds as `gates-only` and even sub-rounds as tightened
    `backbone-only` on the latest champion; `harness-only` runs the offline frozen-weight
    Propose-Probe-Compose track with zero weight training or `model.safetensors` exports)
  - `--flywheel-dir PATH`: daily L1 flywheel directory (raw `events.jsonl` or consumed output) for `--mode harness-only`
  - `--sim-episodes K`: number of dynamic adversarial episodes per round (default 24)
  - `--canary-episodes M`: number of rotating unseen canary episodes per round (default 30, 6x5 balanced)
  - `--resume`: resume from `champion.json` & existing round artifacts
  - `--dry-run`: validate config, disk, Magpie, leakage guards, and champion registry without training
  - `--round0-only`: only register Round 0 baseline champion & exit

Example:
  artifacts/looplfm3/.venv/bin/python experiments/lfm3_duplex/rsi/run_rsi_loop.py --rounds 1 --sim-episodes 24
"""

from __future__ import annotations
import os

import argparse
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
OOD_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
RSI_DIR = Path(__file__).resolve().parent
for _p in (str(EXP_DUPLEX_DIR), str(RSI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cost_budget import CostBudgetExhaustedError, CostBudgetLedger
from daily_flywheel import consume_daily_flywheel
from harness_ppc import (
    DECISION_KEEP_BASE,
    DeterministicRuleHarnessProposer,
    EXECUTION_HARNESS_SCHEMA_VERSION,
    HarnessPpcConfig,
    HarnessPpcDecision,
    HarnessPpcEngine,
    HarnessProbePort,
    HarnessProbeRequest,
    HarnessProbeResult,
    HarnessProposerPort,
    MagpieHarnessProposer,
    compute_harness_fingerprint,
    default_execution_harness_snapshot,
    diff_harness_snapshots,
    ingest_flywheel_pain_points,
    load_harness_snapshot_from_file,
    snapshot_to_rust_overlay,
    validate_harness_patch,
)
from harnessing_experience import (
    HarnessingExperienceStore,
    _extract_digest_cues,
)
from magpie_client import MagpieChatClient, MagpieTtsClient
from multi_axis_judge import judge_simulation_suite
from pareto_decision import (
    DECISION_PENDING_HUMAN_SIGNOFF,
    DECISION_PROMOTED,
    DECISION_ROLLED_BACK,
)
from promotion_gate import (
    PAIRED_LOCKED_EVAL_SEEDS,
    compute_blind_composite,
    derive_canary_eval_seeds,
    evaluate_acoustic_promotion_gate,
    evaluate_locked_aux_blind_suite,
    evaluate_locked_e01_e10_rust,
    evaluate_pareto_promotion,
    evaluate_rotating_canary_rust,
)
from rust_eval_runner import CommandExecutor, default_subprocess_executor
from rsi_ledger import (
    BARGE_IN_SCORER_VERSION,
    DEFAULT_BACKBONE_LONG_CONTEXT_RATIO,
    DEFAULT_BACKBONE_LR_SCALE,
    DEFAULT_BACKBONE_PHASE_B_EOS_WEIGHT,
    DEFAULT_BACKBONE_PHASE_B_STEPS,
    DEFAULT_BACKBONE_PHASE_B_TTS_RATIO,
    DEFAULT_BACKBONE_RSI_KL_ALPHA,
    DEFAULT_BACKBONE_SQA_KL_ALPHA,
    DEFAULT_LONG_CONTEXT_MAX_DURATION_S,
    DEFAULT_LONG_CONTEXT_MIN_DURATION_S,
    DEFAULT_PHASE_C_BACKBONE_ANCHOR_KD,
    DEFAULT_RSI_ROOT,
    DEFAULT_TEXT_REPETITION_PENALTY,
    LOCKED_BLIND_EVAL_SEED,
    P1aRunSpec,
    READONLY_V14C_CKPT,
    READONLY_V14C_GATES,
    READONLY_V14C_MERGED,
    RELEASE_BINARY,
    append_ledger_entry,
    approve_pending_signoff,
    build_blind_audition_checklist,
    check_disk_space,
    cleanup_merged_model_weights,
    enforce_weight_budget,
    get_free_disk_gb,
    init_round0_champion,
    list_pending_signoffs,
    load_champion,
    load_historical_baselines,
    now_iso,
    read_ledger,
    reject_pending_signoff,
    resolve_backbone_hparams,
    resolve_champion_run_spec,
    resolve_round_mode,
    resolve_run_spec,
    save_champion,
    save_pending_signoff,
    summarize_past_pitfalls,
)

DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/rsi_round1_preview"


@dataclass
class RsiLoopAdapters:
    """Optional dependency-injection seam for zero-GPU end-to-end orchestration testing.

    Any unset field falls back lazily to the real production implementation (keeping
    heavy GPU/ML modules out of top-level stdlib imports for offline CLI & unit tests).
    """

    build_canary: Optional[Callable[..., Dict[str, Any]]] = None
    eval_canary: Optional[Callable[..., Dict[str, Any]]] = None
    run_sim: Optional[Callable[..., Dict[str, Any]]] = None
    judge_sim: Optional[Callable[..., Dict[str, Any]]] = None
    synth_backbone: Optional[Callable[..., Dict[str, Any]]] = None
    synth_timing: Optional[Callable[..., Dict[str, Any]]] = None
    train_phase_ab: Optional[Callable[..., Dict[str, Any]]] = None
    export_merged: Optional[Callable[..., Dict[str, Any]]] = None
    train_phase_c: Optional[Callable[..., Dict[str, Any]]] = None
    eval_e01: Optional[Callable[..., Dict[str, Any]]] = None
    eval_aux: Optional[Callable[..., Dict[str, Any]]] = None
    eval_acoustic_gate: Optional[Callable[..., Dict[str, Any]]] = None
    thx02_transport: Optional[Callable[..., Any]] = None
    render_previews: Optional[Callable[..., List[Dict[str, Any]]]] = None
    check_disk_space_fn: Optional[Callable[..., float]] = None
    replay_harness: Optional[Callable[..., Dict[str, Any]]] = None
    consume_flywheel: Optional[Callable[..., Dict[str, Any]]] = None
    harness_proposer: Optional[HarnessProposerPort] = None
    harness_probe: Optional[HarnessProbePort] = None


HARNESS_REPLAY_FORMAT = "lfm3-duplex-harness-replay-v1"
DEFAULT_KEEP_BASE_ESCALATION_THRESHOLD = 3


def run_replay_harness_cli(
    replay_input: Path,
    candidate_harness_path: Path,
    *,
    base_harness_path: Optional[Path] = None,
    out_path: Optional[Path] = None,
    binary: Path = RELEASE_BINARY,
    executor: Optional[CommandExecutor] = None,
) -> Dict[str, Any]:
    """Stage-1 zero-GPU pre-screen wrapper invoking `lfm3-duplex replay-harness` (#145)."""
    exec_fn = executor if executor is not None else default_subprocess_executor
    cmd: List[str] = [
        str(binary),
        "replay-harness",
        "--input",
        str(replay_input),
        "--candidate-harness",
        str(candidate_harness_path),
    ]
    if base_harness_path is not None:
        cmd.extend(["--base-harness", str(base_harness_path)])
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--output", str(out_path)])

    res = exec_fn(cmd)
    if res.returncode != 0:
        raise RuntimeError(
            f"lfm3-duplex replay-harness failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout[-800:]}\nSTDERR:\n{res.stderr[-800:]}"
        )
    if out_path is not None and out_path.is_file():
        report = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        report = json.loads(res.stdout)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not isinstance(report, Mapping) or report.get("format") != HARNESS_REPLAY_FORMAT:
        raise ValueError(
            f"Unexpected replay-harness report format: expected {HARNESS_REPLAY_FORMAT!r}, "
            f"got {report.get('format') if isinstance(report, Mapping) else type(report).__name__!r}"
        )
    return dict(report)


def _resolve_flywheel_inputs(
    flywheel_dir: Optional[Path],
    work_dir: Path,
    *,
    consume_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Tuple[Optional[Path], Optional[Path], Optional[Dict[str, Any]]]:
    """Resolve `(consumed_pain_dir, raw_replay_input, consume_summary)` from `--flywheel-dir`.

    Supports both:
      - Raw L1 `serve-p1a --flywheel-dir` directories (containing `events.jsonl`), which are
        consumed read-only into `work_dir / "flywheel_consumed"` for `ingest_flywheel_pain_points`
        while passing the raw `events.jsonl` path to `lfm3-duplex replay-harness`;
      - Pre-consumed `daily_flywheel.py` output directories (containing `flywheel_summary.json` /
        `preference_events.jsonl` / `prosody_pain_points.jsonl`), with optional sibling `events.jsonl`.
    """
    if flywheel_dir is None:
        return None, None, None

    src = Path(flywheel_dir)
    if not src.exists():
        raise FileNotFoundError(f"flywheel_dir does not exist: {src}")

    if src.is_file():
        # Direct events.jsonl file path
        raw_events = src
        consumed_dir = work_dir / "flywheel_consumed"
        c_fn = consume_fn or consume_daily_flywheel
        summary = c_fn(src.parent, consumed_dir)
        return consumed_dir, raw_events, summary

    has_consumed_artifacts = any(
        (src / fname).is_file()
        for fname in ("flywheel_summary.json", "preference_events.jsonl", "prosody_pain_points.jsonl")
    )
    raw_events_path = src / "events.jsonl"
    replay_input: Optional[Path] = raw_events_path if raw_events_path.is_file() else None

    if has_consumed_artifacts:
        summary_path = src / "flywheel_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
        if replay_input is None and isinstance(summary, Mapping) and summary.get("flywheel_dir"):
            linked_events = Path(str(summary["flywheel_dir"])) / "events.jsonl"
            if linked_events.is_file():
                replay_input = linked_events
        return src, replay_input, summary

    if replay_input is not None:
        consumed_dir = work_dir / "flywheel_consumed"
        c_fn = consume_fn or consume_daily_flywheel
        summary = c_fn(src, consumed_dir)
        return consumed_dir, replay_input, summary

    # Empty or custom directory without events.jsonl: let ingest handle gracefully
    return src, None, None


def assess_weight_track_escalation(
    rsi_root: Path,
    *,
    current_ppc_decision: str,
    current_proposals_audit: Mapping[str, Any],
    consecutive_threshold: int = DEFAULT_KEEP_BASE_ESCALATION_THRESHOLD,
) -> Dict[str, Any]:
    """Emit a diagnostic signal recommending the weight track after repeated `KEEP_BASE` or policy saturation."""
    rows = read_ledger(rsi_root)
    prior_keep_base_streak = 0
    for row in reversed(rows):
        if row.get("mode") != "harness-only":
            break
        if row.get("decision") == DECISION_KEEP_BASE or row.get("ppc_decision") == DECISION_KEEP_BASE:
            prior_keep_base_streak += 1
        else:
            break

    is_current_keep_base = current_ppc_decision == DECISION_KEEP_BASE
    streak = (prior_keep_base_streak + 1) if is_current_keep_base else 0

    accepted = list(current_proposals_audit.get("accepted") or [])
    rejected = list(current_proposals_audit.get("rejected") or [])
    all_empty_diff = bool(rejected) and all(
        all(e.get("code") == "empty_patch" for e in (r.get("errors") or []))
        for r in rejected
    )
    policy_saturated = is_current_keep_base and (not accepted) and (not rejected or all_empty_diff)

    reasons: List[str] = []
    if streak >= int(consecutive_threshold):
        reasons.append(
            f"consecutive harness-only KEEP_BASE streak reached {streak} "
            f"(>= threshold {int(consecutive_threshold)}); frozen-weight policy gains appear exhausted"
        )
    if policy_saturated:
        reasons.append(
            "harness policy proposals saturated (no new non-empty valid patch candidates left on current digest)"
        )
    recommend = bool(reasons)
    return {
        "recommend_weight_track": recommend,
        "consecutive_keep_base_rounds": streak,
        "threshold": int(consecutive_threshold),
        "policy_saturated": policy_saturated,
        "recommended_mode": "alternating" if recommend else None,
        "reasons": reasons,
    }


def _persist_versioned_harness_snapshot(
    rsi_root: Path,
    round_id: int,
    ppc_decision: HarnessPpcDecision,
    base_snapshot: Mapping[str, Any],
) -> Dict[str, Any]:
    """Persist reviewable, one-click rollback Execution Harness snapshot + overlay + diff under `rsi_root`."""
    short_fp = ppc_decision.selected_fingerprint[:12]
    ver_dir = rsi_root / "harness_profiles" / f"round_{round_id:02d}_{short_fp}"
    ver_dir.mkdir(parents=True, exist_ok=True)

    resolved_overlay = snapshot_to_rust_overlay(ppc_decision.selected_snapshot)
    resolved_overlay["name"] = f"rsi-round{round_id:02d}-{ppc_decision.selected_track}-{short_fp}"
    resolved_overlay["description"] = (
        f"Promoted by harness-only RSI round {round_id} ({ppc_decision.decision}, "
        f"changed_paths={len(ppc_decision.changed_paths)})"
    )
    profile_path = ver_dir / "harness_profile.json"
    profile_path.write_text(
        json.dumps(resolved_overlay, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    minimal_overlay = {
        "schema_version": EXECUTION_HARNESS_SCHEMA_VERSION,
        **ppc_decision.selected_patch,
    }
    overlay_path = ver_dir / "harness_overlay.json"
    overlay_path.write_text(
        json.dumps(minimal_overlay, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    diffs = list(diff_harness_snapshots(base_snapshot, ppc_decision.selected_snapshot))
    diff_summary = {
        "schema_version": "lfm3-duplex-harness-diff-v1",
        "round_id": round_id,
        "decision": ppc_decision.decision,
        "selected_track": ppc_decision.selected_track,
        "base_fingerprint": ppc_decision.base_fingerprint,
        "selected_fingerprint": ppc_decision.selected_fingerprint,
        "changed_path_count": len(diffs),
        "changed_paths": [d["path"] for d in diffs],
        "diffs": diffs,
    }
    diff_path = ver_dir / "harness_diff.json"
    diff_path.write_text(
        json.dumps(diff_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "version_dir": str(ver_dir.resolve()),
        "harness_profile_path": str(profile_path.resolve()),
        "harness_overlay_path": str(overlay_path.resolve()),
        "harness_diff_path": str(diff_path.resolve()),
        "diff_summary": diff_summary,
    }


class TwoStageHarnessProbeAdapter:
    """Fast-then-heavy `HarnessProbePort` wiring `#145` replay-harness -> `#148`/`#144` `RustEvalRunner` + `#147` acoustic gate.

    Stage 1 (zero-GPU offline pre-screen):
      Calls `lfm3-duplex replay-harness` (or injected `replay_harness` adapter) on candidate
      arms against the flywheel `events.jsonl`. Immediately rejects candidates with any safety
      violation (`violation_count > 0`) or zero behavioral diff across replayed turns
      (`turns_replayed > 0 and divergent_turns == 0`), skipping Stage 2 GPU/Metal eval.

    Stage 2 (paired real evaluation):
      Constructs a unified `#148` `P1aRunSpec` with `--harness-profile <arm_harness.json>`,
      runs paired 3-seed locked `E01-E10` + rotating unseen canary via `RustEvalRunner` (reusing
      frozen champion `aux` metrics), and executes the closed `#147` DSP + debiased `THX-02`
      acoustic promotion gate against the paired `base` arm WAVs.
    """

    def __init__(
        self,
        *,
        round_id: int,
        rsi_root: Path,
        round_dir: Path,
        champion: Mapping[str, Any],
        base_run_spec: P1aRunSpec,
        base_snapshot: Mapping[str, Any],
        replay_input: Optional[Path],
        canary_meta: Optional[Dict[str, Any]],
        canary_eval_seed: int,
        canary_eval_seeds: Tuple[int, ...],
        locked_eval_seed: int,
        chat_client: MagpieChatClient,
        eval_e01_fn: Callable[..., Dict[str, Any]],
        eval_canary_fn: Callable[..., Dict[str, Any]],
        eval_acoustic_fn: Callable[..., Dict[str, Any]],
        replay_harness_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        replay_binary: Path = RELEASE_BINARY,
        thx02_transport: Optional[Callable[..., Any]] = None,
        build_canary_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        canary_episodes: int = 30,
        tts_client: Any = None,
    ) -> None:
        self._round_id = int(round_id)
        self._rsi_root = Path(rsi_root)
        self._round_dir = Path(round_dir)
        self._champion = dict(champion)
        self._base_run_spec = base_run_spec
        self._base_snapshot = dict(base_snapshot)
        self._replay_input = Path(replay_input) if replay_input is not None else None
        self._canary_meta: Optional[Dict[str, Any]] = dict(canary_meta) if canary_meta is not None else None
        self._canary_eval_seed = int(canary_eval_seed)
        self._canary_eval_seeds = tuple(int(s) for s in canary_eval_seeds)
        self._locked_eval_seed = int(locked_eval_seed)
        self._chat_client = chat_client
        self._eval_e01_fn = eval_e01_fn
        self._eval_canary_fn = eval_canary_fn
        self._eval_acoustic_fn = eval_acoustic_fn
        self._replay_harness_fn = replay_harness_fn
        self._replay_binary = Path(replay_binary)
        self._thx02_transport = thx02_transport
        self._build_canary_fn = build_canary_fn
        self._canary_episodes = int(canary_episodes)
        self._tts_client = tts_client

        self._cand_dir = self._round_dir / "harness_candidates"
        self._cand_dir.mkdir(parents=True, exist_ok=True)
        self._base_harness_file: Optional[Path] = None
        if base_run_spec.harness_profile:
            hp_path = Path(str(base_run_spec.harness_profile))
            if hp_path.is_file():
                self._base_harness_file = hp_path
        if self._base_harness_file is None and compute_harness_fingerprint(base_snapshot) != compute_harness_fingerprint(
            default_execution_harness_snapshot()
        ):
            self._base_harness_file = self._write_arm_harness_file(
                "base", base_snapshot, compute_harness_fingerprint(base_snapshot)
            )

        self.stage1_reports: Dict[str, Dict[str, Any]] = {}
        self.stage2_invocations: List[str] = []
        self.arm_reports: Dict[str, Dict[str, Any]] = {}

    def _write_arm_harness_file(
        self,
        arm_name: str,
        snapshot: Mapping[str, Any],
        fingerprint: str,
    ) -> Path:
        out_path = self._cand_dir / f"{arm_name}_{fingerprint[:12]}.json"
        payload = snapshot_to_rust_overlay(snapshot)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return out_path

    def _run_stage1_replay(
        self,
        arm_name: str,
        cand_harness_path: Path,
    ) -> Optional[Dict[str, Any]]:
        if self._replay_input is None and self._replay_harness_fn is None:
            return None
        replay_target = self._replay_input if self._replay_input is not None else self._round_dir
        out_path = self._cand_dir / f"replay_{arm_name}.json"
        if self._replay_harness_fn is not None:
            rep = self._replay_harness_fn(
                replay_target,
                cand_harness_path,
                base_harness_path=self._base_harness_file,
                out_path=out_path,
            )
        else:
            if not self._replay_binary.is_file():
                raise FileNotFoundError(
                    f"lfm3-duplex binary not found for Stage-1 replay-harness pre-screen: {self._replay_binary}"
                )
            rep = run_replay_harness_cli(
                replay_target,
                cand_harness_path,
                base_harness_path=self._base_harness_file,
                out_path=out_path,
                binary=self._replay_binary,
            )
        self.stage1_reports[arm_name] = rep
        return rep

    def probe(self, request: HarnessProbeRequest) -> HarnessProbeResult:
        arm_name = request.arm_name
        arm_harness_path: Optional[Path]
        if arm_name == "base":
            arm_harness_path = self._base_harness_file
        else:
            arm_harness_path = self._write_arm_harness_file(
                arm_name, request.harness_snapshot, request.harness_fingerprint
            )

        # Stage 1: Zero-GPU offline replay-harness pre-screen on non-base candidate arms
        stage1_rep: Optional[Dict[str, Any]] = None
        if arm_name != "base" and arm_harness_path is not None:
            stage1_rep = self._run_stage1_replay(arm_name, arm_harness_path)
            if isinstance(stage1_rep, Mapping):
                summary = stage1_rep.get("summary") or {}
                violations = list(stage1_rep.get("violations") or [])
                violation_count = int(summary.get("violation_count", len(violations)))
                turns_replayed = int(stage1_rep.get("turns_replayed", 0))
                divergent_turns = int(summary.get("divergent_turns", 0))
                esc_prompt_changed = int(summary.get("escalation_prompt_changed_turns", 0))
                effective_diff_turns = max(divergent_turns, esc_prompt_changed)

                if violation_count > 0 or violations:
                    v_msgs = tuple(
                        f"replay_harness_violation[{v.get('kind', 'unknown')}]: "
                        f"turn={v.get('turn_id')} {v.get('detail', '')}".strip()
                        for v in violations[:5]
                    ) or (f"replay_harness_violation: violation_count={violation_count}",)
                    return HarnessProbeResult(
                        arm_name=arm_name,
                        harness_fingerprint=request.harness_fingerprint,
                        paired_seeds=request.paired_seeds,
                        comparable=True,
                        behavior_metrics={
                            "composite_score": 0.0,
                            "replay_divergent_turns": float(effective_diff_turns),
                            "replay_violation_count": float(max(violation_count, len(violations))),
                        },
                        hard_guardrail_failures=v_msgs,
                        traces=tuple(stage1_rep.get("turns") or ())[:20],
                        metadata={
                            "stage1_replay": stage1_rep,
                            "stage1_outcome": "rejected_violations",
                            "stage2_skipped": True,
                            "harness_profile_path": str(arm_harness_path),
                        },
                    )

                # Sections directly exercised by offline `replay-harness`
                overlay_keys = set((request.harness_overlay or {}).keys())
                replay_observable = bool(
                    overlay_keys & {"pronunciation", "clause_audio", "tool_router", "model_escalation"}
                ) or not overlay_keys
                if turns_replayed > 0 and effective_diff_turns == 0 and replay_observable:
                    return HarnessProbeResult(
                        arm_name=arm_name,
                        harness_fingerprint=request.harness_fingerprint,
                        paired_seeds=request.paired_seeds,
                        comparable=True,
                        behavior_metrics={
                            "composite_score": 0.0,
                            "replay_divergent_turns": 0.0,
                        },
                        traces=tuple(stage1_rep.get("turns") or ())[:20],
                        metadata={
                            "stage1_replay": stage1_rep,
                            "stage1_outcome": "rejected_zero_diff",
                            "stage2_skipped": True,
                            "harness_profile_path": str(arm_harness_path),
                        },
                    )

        # Stage 2: Unified P1aRunSpec -> native RustEvalRunner (paired locked E01-E10 + rotating canary)
        # + closed DSP & debiased THX-02 acoustic gate
        self.stage2_invocations.append(arm_name)
        arm_run_spec = resolve_run_spec(
            self._base_run_spec,
            harness_profile=(str(arm_harness_path) if arm_harness_path is not None else None),
        )
        champ_model_dir = Path(self._champion["merged_model_dir"])
        champ_gates_path = Path(self._champion["gates_path"])
        champ_aux_metrics = dict((self._champion.get("locked_blind_metrics") or {}).get("aux") or {})

        arm_e01_dir = self._round_dir / f"eval_e01_e10_harness_{arm_name}"
        arm_canary_dir = self._round_dir / f"eval_canary_harness_{arm_name}"

        e01_rep = self._eval_e01_fn(
            champ_model_dir,
            champ_gates_path,
            arm_e01_dir,
            run_spec=arm_run_spec,
            arm_name=f"R{self._round_id}_Harness_{arm_name}",
            seed=self._locked_eval_seed,
            eval_seeds=request.paired_seeds,
        )
        if self._canary_meta is None:
            b_fn = self._build_canary_fn or _lazy_import_ml_stage("user_simulator", "build_rotating_unseen_canary")
            self._canary_meta = b_fn(
                self._round_dir / "rotating_canary",
                chat_client=self._chat_client,
                tts_client=self._tts_client,
                round_id=self._round_id,
                n_episodes=self._canary_episodes,
                seed=self._canary_eval_seed,
            )

        canary_rep = self._eval_canary_fn(
            champ_model_dir,
            champ_gates_path,
            self._canary_meta,
            arm_canary_dir,
            chat_client=self._chat_client,
            run_spec=arm_run_spec,
            arm_name=f"R{self._round_id}_Harness_{arm_name}_Canary",
            seed=self._canary_eval_seed,
            eval_seeds=self._canary_eval_seeds,
        )

        locked_blind = {
            "e01_e10": e01_rep["metrics"],
            "aux": champ_aux_metrics,
            "blind_composite": compute_blind_composite(e01_rep["metrics"], champ_aux_metrics),
        }
        self.arm_reports[arm_name] = {
            "e01_rep": e01_rep,
            "canary_rep": canary_rep,
            "locked_blind_metrics": locked_blind,
            "harness_profile_path": str(arm_harness_path) if arm_harness_path is not None else None,
        }

        acoustic_report: Optional[Dict[str, Any]] = None
        acoustic_source = "not_applicable_base"
        if arm_name != "base" and request.base_probe is not None:
            base_arm_info = self.arm_reports.get("base") or {}
            base_blind = base_arm_info.get("locked_blind_metrics") or (request.base_probe.locked_blind_metrics or {})
            base_canary_rep = base_arm_info.get("canary_rep") or {"metrics": request.base_probe.canary_metrics or {}}
            cand_wav_dir, base_wav_dir, acoustic_source = _resolve_acoustic_wav_dirs(
                self._rsi_root,
                self._round_dir,
                base_blind,
                e01_rep,
                base_canary_rep,
                canary_rep,
            )
            acoustic_out = self._round_dir / f"acoustic_gate_harness_{arm_name}.json"
            texts_by_id: Dict[str, str] = {}
            for ep in canary_rep.get("per_episode", []) or []:
                if isinstance(ep, Mapping) and ep.get("episode_id") and ep.get("assistant_text"):
                    texts_by_id[str(ep["episode_id"])] = str(ep["assistant_text"])

            if cand_wav_dir is None or base_wav_dir is None or _count_paired_wavs(cand_wav_dir, base_wav_dir) == 0:
                acoustic_report = _make_unavailable_acoustic_report(
                    f"acoustic_gate_unavailable: missing paired harness WAVs "
                    f"(cand_dir={cand_wav_dir}, base_dir={base_wav_dir})",
                    cand_wav_dir=cand_wav_dir,
                    champ_wav_dir=base_wav_dir,
                    out_path=acoustic_out,
                )
            else:
                try:
                    acoustic_report = self._eval_acoustic_fn(
                        cand_wav_dir,
                        base_wav_dir,
                        texts_by_id=texts_by_id,
                        run_thx02=True,
                        thx02_transport=self._thx02_transport,
                        out_path=acoustic_out,
                    )
                except Exception as exc:
                    acoustic_report = _make_unavailable_acoustic_report(
                        f"acoustic_gate_unavailable: evaluator raised {type(exc).__name__}: {exc}",
                        cand_wav_dir=cand_wav_dir,
                        champ_wav_dir=base_wav_dir,
                        out_path=acoustic_out,
                    )

        replay_divergent = float((stage1_rep.get("summary") or {}).get("divergent_turns", 0)) if isinstance(stage1_rep, Mapping) else 0.0
        return HarnessProbeResult(
            arm_name=arm_name,
            harness_fingerprint=request.harness_fingerprint,
            paired_seeds=request.paired_seeds,
            comparable=True,
            locked_blind_metrics=locked_blind,
            canary_metrics=canary_rep["metrics"],
            behavior_metrics={
                "composite_score": 0.0,
                "replay_divergent_turns": replay_divergent,
            },
            acoustic_gate_report=acoustic_report,
            traces=tuple(stage1_rep.get("turns") or ())[:20] if isinstance(stage1_rep, Mapping) else (),
            metadata={
                "stage1_replay": stage1_rep,
                "stage1_outcome": "passed" if stage1_rep is not None else "skipped_no_replay_input",
                "stage2_skipped": False,
                "acoustic_source_suite": acoustic_source,
                "harness_profile_path": str(arm_harness_path) if arm_harness_path is not None else None,
            },
        )


def _resolve_active_base_harness(
    champ: Optional[Mapping[str, Any]],
    champ_run_spec: P1aRunSpec,
    *,
    harness_profile_override: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Load the active base `ExecutionHarness` snapshot and its file path (or built-in default)."""
    candidate_path: Optional[Path] = None
    if harness_profile_override is not None:
        candidate_path = Path(harness_profile_override)
    elif champ_run_spec.harness_profile:
        candidate_path = Path(str(champ_run_spec.harness_profile))
    elif champ and champ.get("harness_profile"):
        candidate_path = Path(str(champ["harness_profile"]))

    if candidate_path is not None:
        if not candidate_path.is_file():
            raise FileNotFoundError(f"Active harness_profile does not exist: {candidate_path}")
        return load_harness_snapshot_from_file(candidate_path), str(candidate_path.resolve())
    return default_execution_harness_snapshot(), None


def _run_harness_only_round_body(
    round_id: int,
    *,
    rsi_root: Path,
    round_dir: Path,
    t_round: float,
    chat_client: MagpieChatClient,
    tts_client: MagpieTtsClient,
    requested_mode: str,
    canary_episodes: int,
    run_spec: Optional[P1aRunSpec],
    precision: Optional[str],
    audio_temperature: Optional[float],
    text_repetition_penalty: Optional[float],
    seed: int,
    adapters: Optional[RsiLoopAdapters],
    eff_budget: Optional[CostBudgetLedger],
    flywheel_dir: Optional[Path],
    harness_profile_override: Optional[Path],
    harness_proposer_mode: str,
    harness_replay_binary: Path,
    keep_base_escalation_threshold: int,
    simulation_failure_clusters: Optional[Sequence[Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Execute one offline frozen-weight `--mode harness-only` round (#150).

    Strictly skips all PyTorch training, targeted synthesis, and 4.33 GB `model.safetensors`
    exports/deletions. Drives `#149` `HarnessPpcEngine` through the two-stage fast-then-heavy
    probe (`#145` zero-GPU `replay-harness` -> `#148`/`#144` `RustEvalRunner` + `#147` acoustic
    gate), persisting versioned Execution Harness snapshots and updating only the `harness_profile`
    pointer in `champion.json` upon adoption.
    """
    ad = adapters or RsiLoopAdapters()
    eval_e01_fn = ad.eval_e01 or evaluate_locked_e01_e10_rust
    eval_canary_fn = ad.eval_canary or evaluate_rotating_canary_rust
    eval_acoustic_fn = ad.eval_acoustic_gate or evaluate_acoustic_promotion_gate
    check_disk_fn = ad.check_disk_space_fn or check_disk_space

    champ = load_champion(rsi_root)
    assert champ is not None, "Round 0 champion must be initialized first."

    free_gb_start = check_disk_fn(min_free_gb=1.0, path=rsi_root)
    champ_run_spec = (
        resolve_run_spec(
            run_spec,
            precision=precision,
            audio_temperature=audio_temperature,
            text_rep_penalty=text_repetition_penalty,
        )
        if run_spec is not None
        else resolve_champion_run_spec(
            champ,
            precision=precision,
            audio_temperature=audio_temperature,
            text_rep_penalty=text_repetition_penalty,
        )
    )
    base_snapshot, base_harness_profile_path = _resolve_active_base_harness(
        champ,
        champ_run_spec,
        harness_profile_override=harness_profile_override,
    )
    if base_harness_profile_path is not None and champ_run_spec.harness_profile != base_harness_profile_path:
        champ_run_spec = resolve_run_spec(champ_run_spec, harness_profile=base_harness_profile_path)
    base_fp = compute_harness_fingerprint(base_snapshot)

    print(
        f"\n==================== RSI ROUND {round_id} START (mode=harness-only, weights_frozen=True, "
        f"champ={champ['label']}, base_harness={base_fp[:12]}, free={free_gb_start:.1f} GiB) ====================",
        flush=True,
    )

    consumed_dir, raw_replay_input, consume_summary = _resolve_flywheel_inputs(
        flywheel_dir,
        round_dir,
        consume_fn=ad.consume_flywheel,
    )
    if consumed_dir is None:
        if simulation_failure_clusters:
            consumed_dir = round_dir / "empty_flywheel"
            consumed_dir.mkdir(parents=True, exist_ok=True)
        else:
            raise ValueError(
                "harness-only mode requires `--flywheel-dir` (or `simulation_failure_clusters`)"
            )

    digest = ingest_flywheel_pain_points(
        consumed_dir,
        simulation_failure_clusters=simulation_failure_clusters,
        enforce_zero_leakage=True,
    )

    # Select proposer
    if ad.harness_proposer is not None:
        proposer: HarnessProposerPort = ad.harness_proposer
    elif harness_proposer_mode == "magpie":
        proposer = MagpieHarnessProposer(
            chat_client,
            fallback_proposer=DeterministicRuleHarnessProposer(),
            fallback_on_budget_exhausted=False,
        )
    else:
        proposer = DeterministicRuleHarnessProposer()

    # Deterministic paired evaluation seeds
    canary_eval_seed = int(seed + round_id * 1009)
    canary_eval_seeds = derive_canary_eval_seeds(canary_eval_seed, 3)
    locked_eval_seed = int(LOCKED_BLIND_EVAL_SEED)

    two_stage_probe: Optional[TwoStageHarnessProbeAdapter] = None
    if ad.harness_probe is not None:
        probe: HarnessProbePort = ad.harness_probe
    else:
        two_stage_probe = TwoStageHarnessProbeAdapter(
            round_id=round_id,
            rsi_root=rsi_root,
            round_dir=round_dir,
            champion=champ,
            base_run_spec=champ_run_spec,
            base_snapshot=base_snapshot,
            replay_input=raw_replay_input,
            canary_meta=None,
            canary_eval_seed=canary_eval_seed,
            canary_eval_seeds=canary_eval_seeds,
            locked_eval_seed=locked_eval_seed,
            chat_client=chat_client,
            eval_e01_fn=eval_e01_fn,
            eval_canary_fn=eval_canary_fn,
            eval_acoustic_fn=eval_acoustic_fn,
            replay_harness_fn=ad.replay_harness,
            replay_binary=harness_replay_binary,
            thx02_transport=ad.thx02_transport,
            build_canary_fn=ad.build_canary,
            canary_episodes=canary_episodes,
            tts_client=tts_client,
        )
        probe = two_stage_probe

    historical_baselines = load_historical_baselines(rsi_root)
    exp_store = HarnessingExperienceStore(rsi_root)
    digest_cues = _extract_digest_cues({
        "preference_counts": digest.preference_counts,
        "prosody_tag_counts": digest.prosody_tag_counts,
        "feedback_counts": digest.feedback_counts,
        "route_misclassification_count": digest.route_misclassification_count,
        "failure_kind_counts": digest.failure_kind_counts,
        "mixed_en_tokens": list(digest.mixed_en_token_counts.keys()),
    })
    digest_clusters = [
        str(c.get("cluster_id"))
        for c in (digest.simulation_failure_clusters or ())
        if isinstance(c, Mapping) and c.get("cluster_id")
    ]
    exp_guidance = exp_store.retrieve(failure_clusters=digest_clusters, cues=digest_cues)

    ppc_engine = HarnessPpcEngine(
        probe,
        proposer=proposer,
        config=HarnessPpcConfig(
            paired_seeds=PAIRED_LOCKED_EVAL_SEEDS,
            enforce_zero_leakage=True,
        ),
    )
    ppc_out_dir = round_dir / "ppc"
    ppc_decision = ppc_engine.run(
        digest=digest,
        base_snapshot=base_snapshot,
        historical_baselines=historical_baselines,
        cost_budget=eff_budget,
        experience_guidance=exp_guidance,
        out_dir=ppc_out_dir,
    )

    versioned_artifacts: Optional[Dict[str, Any]] = None
    harness_profile_after = base_harness_profile_path
    decision = DECISION_PROMOTED if ppc_decision.adopted else DECISION_KEEP_BASE

    if ppc_decision.adopted:
        versioned_artifacts = _persist_versioned_harness_snapshot(
            rsi_root, round_id, ppc_decision, base_snapshot
        )
        harness_profile_after = versioned_artifacts["harness_profile_path"]
        updated_spec = resolve_run_spec(champ_run_spec, harness_profile=harness_profile_after)
        inf_defaults = updated_spec.to_champion_inference_defaults()

        # Pull winning arm metrics if Stage 2 evaluated them, else preserve champion metrics verbatim
        win_arm = ppc_decision.selected_track
        win_arm_info = (two_stage_probe.arm_reports.get(win_arm) if two_stage_probe is not None else None) or {}
        new_locked_blind = win_arm_info.get("locked_blind_metrics") or champ.get("locked_blind_metrics")
        win_canary_rep = win_arm_info.get("canary_rep") or {}
        new_canary_metrics = win_canary_rep.get("metrics") or champ.get("last_canary_metrics") or {}

        history = list(champ.get("harness_history") or [])
        history.append({
            "round_id": round_id,
            "decision": ppc_decision.decision,
            "selected_track": ppc_decision.selected_track,
            "base_fingerprint": ppc_decision.base_fingerprint,
            "selected_fingerprint": ppc_decision.selected_fingerprint,
            "changed_paths": list(ppc_decision.changed_paths),
            "harness_profile": versioned_artifacts["harness_profile_path"],
            "harness_overlay": versioned_artifacts["harness_overlay_path"],
            "harness_diff": versioned_artifacts["harness_diff_path"],
            "updated_utc": now_iso(),
        })

        # Strictly preserve model weight paths (merged_model_dir / gates_path / ckpt_dir) untouched!
        new_champ = dict(champ)
        new_champ.update({
            "schema_version": champ.get("schema_version", "lfm3-duplex-rsi-champion-v1"),
            "round_id": round_id,
            "label": f"Round{round_id}_RSI_HarnessOnly_Promoted",
            "mode": "harness-only",
            "parent_champion": champ.get("label"),
            "updated_utc": now_iso(),
            "merged_model_dir": champ["merged_model_dir"],
            "gates_path": champ["gates_path"],
            "ckpt_dir": champ["ckpt_dir"],
            "readonly_anchor": champ.get("readonly_anchor", False),
            **inf_defaults,
            "inference_defaults": dict(inf_defaults),
            "harness_profile": harness_profile_after,
            "harness_fingerprint": ppc_decision.selected_fingerprint,
            "harness_overlay_path": versioned_artifacts["harness_overlay_path"],
            "harness_diff_path": versioned_artifacts["harness_diff_path"],
            "harness_history": history,
            "locked_blind_metrics": new_locked_blind,
            "last_canary_metrics": new_canary_metrics,
        })
        save_champion(new_champ, rsi_root)
    else:
        diff_summary = {
            "schema_version": "lfm3-duplex-harness-diff-v1",
            "round_id": round_id,
            "decision": ppc_decision.decision,
            "selected_track": "base",
            "base_fingerprint": ppc_decision.base_fingerprint,
            "selected_fingerprint": ppc_decision.base_fingerprint,
            "changed_path_count": 0,
            "changed_paths": [],
            "diffs": [],
        }
        versioned_artifacts = {
            "version_dir": None,
            "harness_profile_path": base_harness_profile_path,
            "harness_overlay_path": None,
            "harness_diff_path": None,
            "diff_summary": diff_summary,
        }

    weight_track_rec = assess_weight_track_escalation(
        rsi_root,
        current_ppc_decision=ppc_decision.decision,
        current_proposals_audit=ppc_decision.proposals_audit,
        consecutive_threshold=keep_base_escalation_threshold,
    )
    if weight_track_rec["recommend_weight_track"]:
        print(
            f"[Round {round_id} DIAGNOSTIC] Recommend switching to weight track "
            f"(mode={weight_track_rec['recommended_mode']}): {'; '.join(weight_track_rec['reasons'])}",
            flush=True,
        )

    print(
        f"\n[Round {round_id} HARNESS-ONLY VERDICT] {decision} (ppc={ppc_decision.decision}, "
        f"track={ppc_decision.selected_track}, fp={ppc_decision.base_fingerprint[:12]}->{ppc_decision.selected_fingerprint[:12]}): "
        f"{list(ppc_decision.reasons)}",
        flush=True,
    )

    stage1_summary: Dict[str, Any] = {}
    if two_stage_probe is not None:
        for arm_k, rep in two_stage_probe.stage1_reports.items():
            s = rep.get("summary") or {}
            stage1_summary[arm_k] = {
                "format": rep.get("format"),
                "turns_replayed": int(rep.get("turns_replayed", 0)),
                "divergent_turns": int(s.get("divergent_turns", 0)),
                "escalation_prompt_changed_turns": int(s.get("escalation_prompt_changed_turns", 0)),
                "zero_diff_turns": int(s.get("zero_diff_turns", 0)),
                "violation_count": int(s.get("violation_count", 0)),
                "pronunciation_changed_turns": int(s.get("pronunciation_changed_turns", 0)),
                "clause_split_changed_turns": int(s.get("clause_split_changed_turns", 0)),
            }

    ledger_entry: Dict[str, Any] = {
        "round_id": round_id,
        "label": f"Round{round_id}_HarnessOnly_{decision}",
        "track": "harness-only",
        "mode": "harness-only",
        "requested_mode": requested_mode,
        "weights_frozen": True,
        "decision": decision,
        "ppc_decision": ppc_decision.decision,
        "adopted": bool(ppc_decision.adopted),
        "selected_track": ppc_decision.selected_track,
        "decision_reasons": list(ppc_decision.reasons),
        "paired_eval_seeds": {
            "locked_blind": locked_eval_seed,
            "locked_blind_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
            "rotating_canary": canary_eval_seed,
            "rotating_canary_seeds": list(canary_eval_seeds),
        },
        "champion_before": champ["label"],
        "champion_unchanged": not bool(ppc_decision.adopted),
        "harness_profile_before": base_harness_profile_path,
        "harness_profile_after": harness_profile_after,
        "harness_fingerprint_before": ppc_decision.base_fingerprint,
        "harness_fingerprint_after": ppc_decision.selected_fingerprint,
        "harness_artifacts": {
            "version_dir": versioned_artifacts["version_dir"],
            "harness_profile_path": versioned_artifacts["harness_profile_path"],
            "harness_overlay_path": versioned_artifacts["harness_overlay_path"],
            "harness_diff_path": versioned_artifacts["harness_diff_path"],
            "ppc_dir": str(ppc_out_dir.resolve()),
        },
        "harness_diff": versioned_artifacts["diff_summary"],
        "flywheel_source": {
            "flywheel_dir": str(flywheel_dir) if flywheel_dir is not None else None,
            "consumed_dir": str(consumed_dir),
            "replay_input": str(raw_replay_input) if raw_replay_input is not None else None,
            "consume_summary": consume_summary,
            "digest_fingerprint": digest.digest_fingerprint,
            "total_signal_count": digest.total_signal_count,
            "leakage_blocked_count": digest.leakage_blocked_count,
        },
        "stage1_replay_prescreen": stage1_summary,
        "stage2_arms_evaluated": list(two_stage_probe.stage2_invocations) if two_stage_probe is not None else [],
        "proposals_audit": ppc_decision.proposals_audit,
        "probe_comparisons": ppc_decision.probe_comparisons,
        "composition_audit": ppc_decision.composition_audit,
        "ppc_step_record": ppc_decision.step_record,
        "weight_track_recommendation": weight_track_rec,
        "historical_regression": {
            "checked_anchors": [str(a.get("label")) for a in historical_baselines],
            "anchor_count": len(historical_baselines),
        },
        "human_signoff": {
            "required": False,
            "status": "NOT_REQUIRED_FROZEN_WEIGHTS",
            "pending_package_path": None,
            "blind_checklist_count": 0,
        },
        "phases_triggered": [],
        "cleanup": {"weights_untouched": True, "deleted_merged_weights": []},
        "cost_budget": eff_budget.snapshot() if eff_budget is not None else None,
        "experience_retrieval": {
            "query_clusters": list(exp_guidance.query_clusters),
            "query_cues": list(exp_guidance.query_cues),
            "helpful_count": len(exp_guidance.helpful_lessons),
            "avoid_count": len(exp_guidance.avoid_lessons),
            "no_effect_count": len(exp_guidance.no_effect_lessons),
            "avoid_paths": list(exp_guidance.avoid_paths),
        },
        "elapsed_seconds": round(time.perf_counter() - t_round, 2),
        "free_disk_gb": round(get_free_disk_gb(rsi_root), 2),
    }
    reflection = exp_store.reflect_and_record(ledger_entry)
    ledger_entry["experience_reflection"] = reflection.to_dict()
    append_ledger_entry(ledger_entry, rsi_root)
    (round_dir / "round_report.json").write_text(
        json.dumps(ledger_entry, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return ledger_entry


def _run_harness_only_dry_run(
    *,
    rsi_root: Path,
    flywheel_dir: Optional[Path],
    harness_profile_override: Optional[Path],
    harness_proposer_mode: str,
    harness_replay_binary: Path,
    planned_rounds: int,
    free_gb: float,
    probe_info: Mapping[str, Any],
    chat_client: MagpieChatClient,
    cost_budget: Optional[CostBudgetLedger],
) -> Dict[str, Any]:
    """Zero-GPU, side-effect-free `--mode harness-only --dry-run` validation & Stage-1 replay handshake."""
    champ = load_champion(rsi_root)
    champ_run_spec = resolve_champion_run_spec(champ) if champ is not None else resolve_run_spec(None)
    base_snapshot, base_harness_path = _resolve_active_base_harness(
        champ,
        champ_run_spec,
        harness_profile_override=harness_profile_override,
    )
    base_fp = compute_harness_fingerprint(base_snapshot)

    report: Dict[str, Any] = {
        "dry_run": True,
        "mode": "harness-only",
        "weights_frozen": True,
        "free_disk_gb": round(float(free_gb), 2),
        "magpie_chat": dict(probe_info),
        "champion_exists": champ is not None,
        "champion_label": champ["label"] if champ else None,
        "base_harness_profile": base_harness_path,
        "base_harness_fingerprint": base_fp,
        "replay_binary": str(harness_replay_binary),
        "replay_binary_exists": harness_replay_binary.is_file(),
        "flywheel_dir": str(flywheel_dir) if flywheel_dir is not None else None,
        "planned_rounds": int(planned_rounds),
    }

    exp_store = HarnessingExperienceStore(rsi_root)
    report["experience_store_entries"] = len(exp_store.read_all())

    if flywheel_dir is not None:
        with tempfile.TemporaryDirectory(prefix="harness_dry_run_") as tmp:
            work_dir = Path(tmp)
            consumed_dir, raw_replay_input, consume_summary = _resolve_flywheel_inputs(
                flywheel_dir, work_dir
            )
            assert consumed_dir is not None
            digest = ingest_flywheel_pain_points(consumed_dir, enforce_zero_leakage=True)
            digest_cues = _extract_digest_cues({
                "preference_counts": digest.preference_counts,
                "prosody_tag_counts": digest.prosody_tag_counts,
                "feedback_counts": digest.feedback_counts,
                "route_misclassification_count": digest.route_misclassification_count,
                "failure_kind_counts": digest.failure_kind_counts,
                "mixed_en_tokens": list(digest.mixed_en_token_counts.keys()),
            })
            exp_guidance = exp_store.retrieve(cues=digest_cues)
            report["experience_avoid_paths"] = list(exp_guidance.avoid_paths)
            proposer: HarnessProposerPort = (
                MagpieHarnessProposer(
                    chat_client,
                    fallback_proposer=DeterministicRuleHarnessProposer(),
                    fallback_on_budget_exhausted=False,
                )
                if harness_proposer_mode == "magpie"
                else DeterministicRuleHarnessProposer()
            )
            batch = proposer.propose(digest, base_snapshot, cost_budget=cost_budget, experience_guidance=exp_guidance)  # type: ignore[call-arg]
            proposals_preview: Dict[str, Any] = {}
            stage1_preview: Dict[str, Any] = {}
            base_file_for_replay: Optional[Path] = Path(base_harness_path) if base_harness_path else None

            for track_name, prop in (("invariant", batch.invariant), ("domain", batch.domain)):
                if prop is None:
                    continue
                val = validate_harness_patch(prop.patch, base_snapshot=base_snapshot, enforce_zero_leakage=True)
                proposals_preview[track_name] = {
                    "proposal_id": prop.proposal_id,
                    "valid": val.valid,
                    "changed_paths": list(val.changed_paths),
                    "fingerprint": val.fingerprint,
                    "errors": list(val.errors),
                }
                if (
                    val.valid
                    and val.resolved_snapshot is not None
                    and val.changed_paths
                    and raw_replay_input is not None
                    and harness_replay_binary.is_file()
                ):
                    cand_json = work_dir / f"cand_{track_name}.json"
                    cand_json.write_text(
                        json.dumps(snapshot_to_rust_overlay(val.resolved_snapshot), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    rep = run_replay_harness_cli(
                        raw_replay_input,
                        cand_json,
                        base_harness_path=base_file_for_replay,
                        binary=harness_replay_binary,
                    )
                    s = rep.get("summary") or {}
                    stage1_preview[track_name] = {
                        "format": rep.get("format"),
                        "turns_replayed": int(rep.get("turns_replayed", 0)),
                        "divergent_turns": int(s.get("divergent_turns", 0)),
                        "escalation_prompt_changed_turns": int(s.get("escalation_prompt_changed_turns", 0)),
                        "violation_count": int(s.get("violation_count", 0)),
                        "pronunciation_changed_turns": int(s.get("pronunciation_changed_turns", 0)),
                        "clause_split_changed_turns": int(s.get("clause_split_changed_turns", 0)),
                        "context_drift_turns": int(s.get("context_drift_turns", 0)),
                        "tool_router_changed_turns": int(s.get("tool_router_changed_turns", 0)),
                    }

            report["flywheel_preview"] = {
                "turns_assembled": digest.turns_assembled,
                "total_signal_count": digest.total_signal_count,
                "leakage_blocked_count": digest.leakage_blocked_count,
                "digest_fingerprint": digest.digest_fingerprint,
                "preference_counts": dict(digest.preference_counts),
                "prosody_tag_counts": dict(digest.prosody_tag_counts),
                "feedback_counts": dict(digest.feedback_counts),
                "consume_summary_present": consume_summary is not None,
                "replay_input": str(raw_replay_input) if raw_replay_input is not None else None,
            }
            report["proposals_preview"] = proposals_preview
            report["stage1_replay_preview"] = stage1_preview

    return report


def _lazy_import_ml_stage(module_name: str, attr_name: str) -> Callable[..., Any]:
    mod = __import__(module_name, fromlist=[attr_name])
    return getattr(mod, attr_name)


def _count_paired_wavs(cand_dir: Optional[Path], champ_dir: Optional[Path]) -> int:
    if cand_dir is None or champ_dir is None:
        return 0
    if not cand_dir.is_dir() or not champ_dir.is_dir():
        return 0
    champ_stems = {p.stem for p in champ_dir.glob("*.wav") if p.is_file()}
    if not champ_stems:
        return 0
    return sum(1 for p in cand_dir.glob("*.wav") if p.is_file() and p.stem in champ_stems)


def _resolve_acoustic_wav_dirs(
    rsi_root: Path,
    round_dir: Path,
    champ_blind_for_gate: Mapping[str, Any],
    cand_e01_rep: Mapping[str, Any],
    champ_canary_rep: Mapping[str, Any],
    cand_canary_rep: Mapping[str, Any],
) -> Tuple[Optional[Path], Optional[Path], str]:
    """Locate paired `(cand_wav_dir, champ_wav_dir)` for the acoustic promotion gate."""
    cand_e01_m = cand_e01_rep.get("metrics") if isinstance(cand_e01_rep, Mapping) else {}
    champ_e01_m = champ_blind_for_gate.get("e01_e10") if isinstance(champ_blind_for_gate, Mapping) else {}

    cand_e01_candidates: List[Path] = []
    if isinstance(cand_e01_m, Mapping) and cand_e01_m.get("samples_dir"):
        cand_e01_candidates.append(Path(str(cand_e01_m["samples_dir"])))
    cand_e01_candidates.append(round_dir / "eval_e01_e10_candidate" / "pred_wavs")

    champ_e01_candidates: List[Path] = []
    if isinstance(champ_e01_m, Mapping) and champ_e01_m.get("samples_dir"):
        champ_e01_candidates.append(Path(str(champ_e01_m["samples_dir"])))
    champ_e01_candidates.append(round_dir / "eval_e01_e10_champion" / "pred_wavs")
    champ_e01_candidates.append(rsi_root / "rounds" / "round_00_baseline" / "eval_e01_e10" / "pred_wavs")

    for c_dir in cand_e01_candidates:
        for ch_dir in champ_e01_candidates:
            if _count_paired_wavs(c_dir, ch_dir) > 0:
                return c_dir, ch_dir, "locked_blind_e01_e10"

    # Fallback to paired canary WAVs if E01 samples_dir has no paired WAVs
    cand_can_m = cand_canary_rep.get("metrics") if isinstance(cand_canary_rep, Mapping) else {}
    champ_can_m = champ_canary_rep.get("metrics") if isinstance(champ_canary_rep, Mapping) else {}
    c_can = Path(str(cand_can_m["samples_dir"])) if isinstance(cand_can_m, Mapping) and cand_can_m.get("samples_dir") else None
    ch_can = Path(str(champ_can_m["samples_dir"])) if isinstance(champ_can_m, Mapping) and champ_can_m.get("samples_dir") else None
    if _count_paired_wavs(c_can, ch_can) > 0:
        return c_can, ch_can, "rotating_canary"

    first_cand = next((p for p in cand_e01_candidates if p.is_dir()), None)
    first_champ = next((p for p in champ_e01_candidates if p.is_dir()), None)
    return first_cand, first_champ, "unavailable"


def _make_unavailable_acoustic_report(
    reason: str,
    *,
    cand_wav_dir: Optional[Path],
    champ_wav_dir: Optional[Path],
    out_path: Path,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "cand_wav_dir": str(cand_wav_dir) if cand_wav_dir is not None else None,
        "champ_wav_dir": str(champ_wav_dir) if champ_wav_dir is not None else None,
        "n_cand_wavs": 0,
        "n_paired_wavs": 0,
        "dsp_guardrails": {"passed": False, "failures": [reason]},
        "thx02_verdict": {
            "status": "unavailable",
            "comparable": False,
            "passed": False,
            "reasons": [reason],
        },
        "per_item_dsp": {},
        "passed": False,
        "comparable": False,
        "failures": [reason],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def ensure_round0_baseline(
    rsi_root: Path,
    *,
    run_spec: Optional[P1aRunSpec] = None,
    device: str = "mps",
    precision: Optional[str] = None,
    audio_temperature: Optional[float] = None,
    text_repetition_penalty: Optional[float] = None,
) -> Dict[str, Any]:
    """Run and register Round 0 (V14c + P1aGatesV2 postproj) locked blind metrics if not yet initialized."""
    existing = load_champion(rsi_root)
    if existing is not None:
        print(f"[Round 0] Reusing registered champion: {existing['label']} (round {existing['round_id']})", flush=True)
        return existing

    spec = resolve_run_spec(
        run_spec,
        precision=precision,
        audio_temperature=audio_temperature,
        text_rep_penalty=text_repetition_penalty,
    )
    r0_dir = rsi_root / "rounds" / "round_00_baseline"
    r0_dir.mkdir(parents=True, exist_ok=True)

    print("\n==================== ROUND 0: BASELINE CHAMPION REGISTRATION ====================", flush=True)
    e01_rep = evaluate_locked_e01_e10_rust(
        READONLY_V14C_MERGED,
        READONLY_V14C_GATES,
        r0_dir / "eval_e01_e10",
        run_spec=spec,
        arm_name="Round0_V14c_P1aV2",
        seed=LOCKED_BLIND_EVAL_SEED,
    )
    aux_rep = evaluate_locked_aux_blind_suite(
        READONLY_V14C_CKPT,
        r0_dir / "eval_aux",
        run_spec=spec,
        seed=LOCKED_BLIND_EVAL_SEED,
        eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
        device=device,
    )
    blind_metrics = {
        "e01_e10": e01_rep["metrics"],
        "aux": aux_rep["metrics"],
        "blind_composite": compute_blind_composite(e01_rep["metrics"], aux_rep["metrics"]),
    }
    champ = init_round0_champion(
        blind_metrics,
        rsi_root=rsi_root,
        merged_model_dir=READONLY_V14C_MERGED,
        gates_path=READONLY_V14C_GATES,
        ckpt_dir=READONLY_V14C_CKPT,
    )
    print(f"[Round 0] Champion registered: blind_composite={blind_metrics['blind_composite']}", flush=True)
    return champ


def render_before_after_previews(
    preview_dir: Path,
    r0_e01_samples_dir: Path,
    r1_e01_samples_dir: Path,
    canary_meta: Dict[str, Any],
    r0_canary_rep: Dict[str, Any],
    r1_canary_rep: Dict[str, Any],
    *,
    cand_tag: str = "r1_cand",
    ood_eval_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Render 8 mobile-playable 48 kHz stereo 128 kbps AAC `+faststart` `.m4a` clips comparing R0 vs Candidate."""
    import duplex_eval_scoring as DES
    import eval_zh_duplex as EZ

    preview_dir = Path(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    resolved_ood_dir = Path(ood_eval_dir) if ood_eval_dir is not None else OOD_EVAL_DIR
    rendered: List[Dict[str, Any]] = []

    ood_eps = {e["episode_id"]: e for e in EZ.load_jsonl(resolved_ood_dir / "test.jsonl")}
    r0_e01_preds = {r["episode_id"]: r for r in EZ.load_jsonl(r0_e01_samples_dir.parent / "preds.jsonl")}
    r1_e01_preds = {r["episode_id"]: r for r in EZ.load_jsonl(r1_e01_samples_dir.parent / "preds.jsonl")}

    # 1. Locked blind E04 (long narrative backchannel) & E05 (side_talk -> legit answer): R0 vs Cand
    e01_targets = [
        ("test_E04_backchannel", "E04_backchannel"),
        ("test_E05_side_talk", "E05_side_talk"),
    ]
    for eid, stem in e01_targets:
        u_wav = resolved_ood_dir / ood_eps[eid]["audio_in_wav"]
        for tag, preds_map in (("r0_champ", r0_e01_preds), (cand_tag, r1_e01_preds)):
            asst_wav = Path(preds_map[eid]["decoded_audio_wav"])
            out_m4a = preview_dir / f"{stem}_{tag}.m4a"
            meta = DES.render_eval_preview_m4a(u_wav, asst_wav, out_m4a)
            meta.update({
                "episode_id": eid,
                "arm": tag,
                "suite": "locked_blind",
                "pred_text": "".join(c.get("spoken_text", "") for c in preds_map[eid].get("chunks", [])),
                "asr_transcript": preds_map[eid].get("asr_transcript", ""),
            })
            rendered.append(meta)

    # 2. Rotating Unseen Canary representative pairs (long_narrative_bc + multi_constraint_qa): R0 vs Cand
    can_eps = {e["episode_id"]: e for e in EZ.load_jsonl(Path(canary_meta["test_jsonl"]))}
    can_dir = Path(canary_meta["dataset_dir"])
    r0_can_by_id = {r["episode_id"]: r for r in r0_canary_rep.get("per_episode", [])}
    r1_can_by_id = {r["episode_id"]: r for r in r1_canary_rep.get("per_episode", [])}

    for target_fam in ("long_narrative_bc", "multi_constraint_qa"):
        fam_candidates = [
            r["episode_id"]
            for r in r0_canary_rep.get("per_episode", [])
            if r.get("rsi_family") == target_fam
            and r.get("decoded_audio_wav")
            and r["episode_id"] in r1_can_by_id
            and r1_can_by_id[r["episode_id"]].get("decoded_audio_wav")
        ]
        if not fam_candidates:
            continue
        # Pick the episode with largest candidate gain (timing + semantic) for clearest before/after audition
        def _gain(cid: str) -> float:
            r0 = r0_can_by_id[cid]
            r1 = r1_can_by_id[cid]
            return (
                (float(r1.get("timing_score", 0.0)) - float(r0.get("timing_score", 0.0)))
                + (float(r1.get("semantic", {}).get("semantic_score", 0.0)) - float(r0.get("semantic", {}).get("semantic_score", 0.0)))
            )

        pick_cid = max(fam_candidates, key=_gain)
        if pick_cid in can_eps:
            u_wav = can_dir / can_eps[pick_cid]["audio_in_wav"]
            for tag, cmap in (("r0_champ", r0_can_by_id), (cand_tag, r1_can_by_id)):
                asst_wav = Path(cmap[pick_cid]["decoded_audio_wav"])
                out_m4a = preview_dir / f"canary_{target_fam}_{tag}.m4a"
                meta = DES.render_eval_preview_m4a(u_wav, asst_wav, out_m4a)
                meta.update({
                    "episode_id": pick_cid,
                    "arm": tag,
                    "suite": "rotating_unseen_canary",
                    "topic": can_eps[pick_cid].get("topic", ""),
                    "pred_text": cmap[pick_cid].get("assistant_text", ""),
                    "asr_transcript": cmap[pick_cid].get("asr_transcript", ""),
                })
                rendered.append(meta)

    (preview_dir / "preview_manifest.json").write_text(
        json.dumps(rendered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return rendered


def run_single_round(
    round_id: int,
    *,
    rsi_root: Path,
    chat_client: MagpieChatClient,
    tts_client: MagpieTtsClient,
    mode: str = "full",
    requested_mode: Optional[str] = None,
    sim_episodes: int = 24,
    canary_episodes: int = 30,
    backbone_synth_count: int = 140,
    timing_synth_count: int = 30,
    phase_a_steps: int = 240,
    phase_b_steps: Optional[int] = None,
    phase_b_tts_ratio_override: Optional[float] = None,
    phase_b_eos_weight_override: Optional[float] = None,
    backbone_long_context_ratio_override: Optional[float] = None,
    long_context_min_s: float = DEFAULT_LONG_CONTEXT_MIN_DURATION_S,
    long_context_max_s: float = DEFAULT_LONG_CONTEXT_MAX_DURATION_S,
    phase_c_epochs: int = 22,
    phase_c_anchor_kd_override: Optional[float] = None,
    freeze_barge_gate_override: Optional[bool] = None,
    lr_scale_override: Optional[float] = None,
    sqa_kl_alpha_override: Optional[float] = None,
    rsi_sqa_kl_alpha_override: Optional[float] = None,
    run_spec: Optional[P1aRunSpec] = None,
    device: str = "mps",
    precision: Optional[str] = None,
    audio_temperature: Optional[float] = None,
    text_repetition_penalty: Optional[float] = None,
    seed: int = 20261225,
    preview_dir: Optional[Path] = None,
    adapters: Optional[RsiLoopAdapters] = None,
    cost_budget: Optional[CostBudgetLedger] = None,
    flywheel_dir: Optional[Path] = None,
    harness_profile_override: Optional[Path] = None,
    harness_proposer_mode: str = "deterministic",
    harness_replay_binary: Path = RELEASE_BINARY,
    keep_base_escalation_threshold: int = DEFAULT_KEEP_BASE_ESCALATION_THRESHOLD,
    simulation_failure_clusters: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute one complete atomic RSI round with deterministic `CostBudget` stop-loss handling."""
    t_round = time.perf_counter()
    eff_budget = (
        cost_budget
        or getattr(chat_client, "cost_budget", None)
        or getattr(tts_client, "cost_budget", None)
    )
    round_dir = rsi_root / "rounds" / f"round_{round_id:02d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    try:
        if mode == "harness-only":
            return _run_harness_only_round_body(
                round_id,
                rsi_root=rsi_root,
                round_dir=round_dir,
                t_round=t_round,
                chat_client=chat_client,
                tts_client=tts_client,
                requested_mode=requested_mode or mode,
                canary_episodes=canary_episodes,
                run_spec=run_spec,
                precision=precision,
                audio_temperature=audio_temperature,
                text_repetition_penalty=text_repetition_penalty,
                seed=seed,
                adapters=adapters,
                eff_budget=eff_budget,
                flywheel_dir=flywheel_dir,
                harness_profile_override=harness_profile_override,
                harness_proposer_mode=harness_proposer_mode,
                harness_replay_binary=harness_replay_binary,
                keep_base_escalation_threshold=keep_base_escalation_threshold,
                simulation_failure_clusters=simulation_failure_clusters,
            )
        return _run_single_round_body(
            round_id,
            rsi_root=rsi_root,
            round_dir=round_dir,
            t_round=t_round,
            chat_client=chat_client,
            tts_client=tts_client,
            mode=mode,
            requested_mode=requested_mode,
            sim_episodes=sim_episodes,
            canary_episodes=canary_episodes,
            backbone_synth_count=backbone_synth_count,
            timing_synth_count=timing_synth_count,
            phase_a_steps=phase_a_steps,
            phase_b_steps=phase_b_steps,
            phase_b_tts_ratio_override=phase_b_tts_ratio_override,
            phase_b_eos_weight_override=phase_b_eos_weight_override,
            backbone_long_context_ratio_override=backbone_long_context_ratio_override,
            long_context_min_s=long_context_min_s,
            long_context_max_s=long_context_max_s,
            phase_c_epochs=phase_c_epochs,
            phase_c_anchor_kd_override=phase_c_anchor_kd_override,
            freeze_barge_gate_override=freeze_barge_gate_override,
            lr_scale_override=lr_scale_override,
            sqa_kl_alpha_override=sqa_kl_alpha_override,
            rsi_sqa_kl_alpha_override=rsi_sqa_kl_alpha_override,
            run_spec=run_spec,
            device=device,
            precision=precision,
            audio_temperature=audio_temperature,
            text_repetition_penalty=text_repetition_penalty,
            seed=seed,
            preview_dir=preview_dir,
            adapters=adapters,
            eff_budget=eff_budget,
        )
    except CostBudgetExhaustedError as exc:
        champ = load_champion(rsi_root)
        snap = eff_budget.snapshot() if eff_budget is not None else dict(exc.budget_snapshot)
        mode_tag = {
            "gates-only": "GatesOnly",
            "harness-only": "HarnessOnly",
            "backbone-only": "Backbone",
            "full": "Full",
        }.get(mode, mode)
        halted_entry: Dict[str, Any] = {
            "round_id": round_id,
            "label": f"Round{round_id}_{mode_tag}_BUDGET_EXHAUSTED",
            "mode": mode,
            "requested_mode": requested_mode or mode,
            "decision": "BUDGET_EXHAUSTED",
            "decision_reasons": [str(exc)],
            "budget_exhausted": True,
            "cost_budget": snap,
            "champion_before": champ["label"] if champ else None,
            "champion_unchanged": True,
            "elapsed_seconds": round(time.perf_counter() - t_round, 2),
            "free_disk_gb": round(get_free_disk_gb(rsi_root), 2),
        }
        append_ledger_entry(halted_entry, rsi_root)
        (round_dir / "round_report.json").write_text(
            json.dumps(halted_entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n[Round {round_id} HALTED] BUDGET_EXHAUSTED: {exc}", flush=True)
        return halted_entry


def _run_single_round_body(
    round_id: int,
    *,
    rsi_root: Path,
    round_dir: Path,
    t_round: float,
    chat_client: MagpieChatClient,
    tts_client: MagpieTtsClient,
    mode: str,
    requested_mode: Optional[str],
    sim_episodes: int,
    canary_episodes: int,
    backbone_synth_count: int,
    timing_synth_count: int,
    phase_a_steps: int,
    phase_b_steps: Optional[int],
    phase_b_tts_ratio_override: Optional[float],
    phase_b_eos_weight_override: Optional[float],
    backbone_long_context_ratio_override: Optional[float],
    long_context_min_s: float,
    long_context_max_s: float,
    phase_c_epochs: int,
    phase_c_anchor_kd_override: Optional[float],
    freeze_barge_gate_override: Optional[bool],
    lr_scale_override: Optional[float],
    sqa_kl_alpha_override: Optional[float],
    rsi_sqa_kl_alpha_override: Optional[float],
    run_spec: Optional[P1aRunSpec],
    device: str,
    precision: Optional[str],
    audio_temperature: Optional[float],
    text_repetition_penalty: Optional[float],
    seed: int,
    preview_dir: Optional[Path],
    adapters: Optional[RsiLoopAdapters],
    eff_budget: Optional[CostBudgetLedger],
) -> Dict[str, Any]:
    ad = adapters or RsiLoopAdapters()
    eval_canary_fn = ad.eval_canary or evaluate_rotating_canary_rust
    judge_sim_fn = ad.judge_sim or judge_simulation_suite
    eval_e01_fn = ad.eval_e01 or evaluate_locked_e01_e10_rust
    eval_aux_fn = ad.eval_aux or evaluate_locked_aux_blind_suite
    eval_acoustic_fn = ad.eval_acoustic_gate or evaluate_acoustic_promotion_gate
    render_previews_fn = ad.render_previews or render_before_after_previews
    check_disk_fn = ad.check_disk_space_fn or check_disk_space

    champ = load_champion(rsi_root)
    assert champ is not None, "Round 0 champion must be initialized first."

    champ_run_spec = (
        resolve_run_spec(
            run_spec,
            precision=precision,
            audio_temperature=audio_temperature,
            text_rep_penalty=text_repetition_penalty,
        )
        if run_spec is not None
        else resolve_champion_run_spec(
            champ,
            precision=precision,
            audio_temperature=audio_temperature,
            text_rep_penalty=text_repetition_penalty,
        )
    )

    pitfalls = summarize_past_pitfalls(rsi_root)
    hp = resolve_backbone_hparams(
        mode,
        pitfall_lr_scale=float(pitfalls["recommended_lr_scale"]),
        lr_scale_override=lr_scale_override,
        phase_b_steps_arg=phase_b_steps,
        phase_b_tts_ratio_override=phase_b_tts_ratio_override,
        phase_b_eos_weight_override=phase_b_eos_weight_override,
        long_context_ratio_override=backbone_long_context_ratio_override,
        sqa_kl_alpha_override=sqa_kl_alpha_override,
        rsi_sqa_kl_alpha_override=rsi_sqa_kl_alpha_override,
    )
    lr_scale = float(hp["lr_scale"])
    eff_phase_b_steps = int(hp["phase_b_steps"])
    eff_phase_b_tts_ratio = float(hp["phase_b_tts_ratio"])
    eff_phase_b_eos_weight = float(hp["phase_b_eos_weight"])
    eff_long_context_ratio = float(hp["long_context_ratio"])
    sqa_kl_alpha = float(hp["sqa_kl_alpha"])
    rsi_sqa_kl_alpha = float(hp["rsi_sqa_kl_alpha"])
    free_gb_start = check_disk_fn(min_free_gb=15.0, path=rsi_root)

    round_dir = rsi_root / "rounds" / f"round_{round_id:02d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"\n==================== RSI ROUND {round_id} START (mode={mode}, champ={champ['label']}, "
        f"free={free_gb_start:.1f} GiB, lr_scale={lr_scale:.2f}, kl={sqa_kl_alpha:.2f}/{rsi_sqa_kl_alpha:.2f}, "
        f"pb_steps={eff_phase_b_steps}, pb_tts={eff_phase_b_tts_ratio:.2f}, pb_eos={eff_phase_b_eos_weight:.2f}, "
        f"long_ctx={eff_long_context_ratio:.2f}, text_rep={champ_run_spec.text_rep_penalty:.2f}, "
        f"speak_mode={champ_run_spec.speak_mode}) ====================",
        flush=True,
    )

    champ_model_dir = Path(champ["merged_model_dir"])
    champ_gates_path = Path(champ["gates_path"])
    champ_ckpt_dir = Path(champ["ckpt_dir"])

    # Deterministic paired evaluation seeds shared identically by Champion & Candidate
    canary_eval_seed = int(seed + round_id * 1009)
    canary_eval_seeds = derive_canary_eval_seeds(canary_eval_seed, 3)
    locked_eval_seed = int(LOCKED_BLIND_EVAL_SEED)

    # 1. Build Round-specific Rotating Unseen Canary FIRST (so its texts are locked out of training synthesis!)
    canary_dir = round_dir / "rotating_canary"
    build_canary_fn = ad.build_canary or _lazy_import_ml_stage("user_simulator", "build_rotating_unseen_canary")
    canary_meta = build_canary_fn(
        canary_dir,
        chat_client=chat_client,
        tts_client=tts_client,
        round_id=round_id,
        n_episodes=canary_episodes,
        seed=canary_eval_seed,
    )
    canary_forbidden_norms: Set[str] = set(canary_meta.get("canary_norm_texts", []))

    # Evaluate current Champion on this round's Rotating Unseen Canary (paired 3-seed median!)
    champ_can_rep_path = round_dir / "eval_canary_champion" / "canary_eval_report.json"
    champ_canary_rep: Optional[Dict[str, Any]] = None
    if champ_can_rep_path.is_file():
        cached_can = json.loads(champ_can_rep_path.read_text(encoding="utf-8"))
        cached_m = cached_can.get("metrics", {})
        if (
            list(cached_m.get("eval_seeds") or []) == list(canary_eval_seeds)
            and cached_m.get("agg_mode") == "per_item_median"
            and cached_m.get("barge_in_scorer_version") == BARGE_IN_SCORER_VERSION
            and abs(float(cached_m.get("text_repetition_penalty", 1.0)) - champ_run_spec.text_rep_penalty) < 1e-4
        ):
            print(f"[Round {round_id}] Reusing existing paired 3-seed Champion canary eval {champ_can_rep_path}", flush=True)
            champ_canary_rep = cached_can
    if champ_canary_rep is None:
        print(
            f"\n[Round {round_id}] Scoring current Champion on Rotating Unseen Canary "
            f"({canary_episodes} eps, paired 3 seeds={list(canary_eval_seeds)}, text_rep={champ_run_spec.text_rep_penalty:.2f})...",
            flush=True,
        )
        champ_canary_rep = eval_canary_fn(
            champ_model_dir,
            champ_gates_path,
            canary_meta,
            round_dir / "eval_canary_champion",
            chat_client=chat_client,
            run_spec=champ_run_spec,
            arm_name=f"R{round_id}_Champ_Canary",
            seed=canary_eval_seed,
            eval_seeds=canary_eval_seeds,
        )

    # 2. Run live dynamic user simulation against Champion over native Rust/Metal `serve-p1a` WebSocket!
    sim_dir = round_dir / "sim_episodes"
    sim_json = sim_dir / "sim_trajectories.json"
    if sim_json.is_file():
        print(f"[Round {round_id}] Reusing existing simulation trajectories from {sim_json}", flush=True)
        sim_manifest = json.loads(sim_json.read_text(encoding="utf-8"))
    else:
        print(f"\n[Round {round_id}] Running {sim_episodes}-episode live WS dynamic simulation...", flush=True)
        run_sim_fn = ad.run_sim or _lazy_import_ml_stage("user_simulator", "run_simulation_suite")
        sim_manifest = run_sim_fn(
            champ_model_dir,
            champ_gates_path,
            sim_dir,
            chat_client=chat_client,
            tts_client=tts_client,
            run_spec=champ_run_spec,
            total_episodes=sim_episodes,
            round_id=round_id,
            seed=seed + round_id * 313,
            extra_forbidden_norms=canary_forbidden_norms,
        )

    # 3. 4-Axis Anti-Goodhart Judge & Failure Clustering
    judge_path = round_dir / "failure_clusters.json"
    if judge_path.is_file():
        print(f"[Round {round_id}] Reusing existing 4-axis judge report {judge_path}", flush=True)
        judge_rep = json.loads(judge_path.read_text(encoding="utf-8"))
    else:
        print(f"\n[Round {round_id}] Running 4-axis anti-Goodhart judge & failure clustering...", flush=True)
        judge_rep = judge_sim_fn(
            sim_manifest,
            chat_client=chat_client,
            out_dir=round_dir,
            device=device,
            run_stock_asr=True,
            mode=mode,
        )
    phases = judge_rep["phases_to_trigger"]
    clusters = judge_rep["failure_clusters"]
    print(f"[Round {round_id}] Failure clusters ({len(clusters)}): {[c['cluster_id'] for c in clusters[:5]]}", flush=True)
    print(f"[Round {round_id}] Phase routing: {json.dumps(phases, ensure_ascii=False)}", flush=True)

    # 4. Anti-Collapse Targeted Synthesis (zero leakage vs locked blind AND vs current round canary!)
    synth_dir = round_dir / "targeted_synth"
    backbone_meta: Optional[Dict[str, Any]] = None
    timing_meta: Optional[Dict[str, Any]] = None
    exp_store = HarnessingExperienceStore(rsi_root)
    exp_guidance = exp_store.retrieve(
        failure_clusters=[str(c.get("cluster_id")) for c in clusters if isinstance(c, Mapping) and c.get("cluster_id")],
        cues=[f"mode:{mode}"],
    )

    def _call_synth_with_optional_experience(fn: Callable[..., Dict[str, Any]], *args: Any, **kwargs: Any) -> Dict[str, Any]:
        try:
            sig = inspect.signature(fn)
            if "experience_guidance" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                kwargs["experience_guidance"] = exp_guidance
        except (TypeError, ValueError):
            pass
        return fn(*args, **kwargs)

    if phases["phase_a"] or phases["phase_b"]:
        synth_backbone_fn = ad.synth_backbone or _lazy_import_ml_stage("targeted_synthesizer", "synthesize_backbone_hard_cases")
        backbone_meta = _call_synth_with_optional_experience(
            synth_backbone_fn,
            synth_dir / "backbone",
            chat_client=chat_client,
            tts_client=tts_client,
            failure_clusters=clusters,
            target_count=backbone_synth_count,
            long_context_ratio=eff_long_context_ratio,
            long_context_min_s=long_context_min_s,
            long_context_max_s=long_context_max_s,
            round_id=round_id,
            seed=seed + round_id * 521,
            extra_forbidden_norms=canary_forbidden_norms,
            device=device,
        )
    if phases["phase_c"]:
        synth_timing_fn = ad.synth_timing or _lazy_import_ml_stage("targeted_synthesizer", "synthesize_timing_hard_cases")
        timing_meta = _call_synth_with_optional_experience(
            synth_timing_fn,
            synth_dir / "timing",
            chat_client=chat_client,
            tts_client=tts_client,
            failure_clusters=clusters,
            target_count=timing_synth_count,
            round_id=round_id,
            seed=seed + round_id * 613,
            extra_forbidden_norms=canary_forbidden_norms,
        )

    # 5. Decoupled 3-Phase Atomic Training
    train_dir = round_dir / "train"
    backbone_changed = bool(phases["phase_a"] or phases["phase_b"])
    cand_ckpt_dir = champ_ckpt_dir
    cand_merged_dir = champ_model_dir
    phase_ab_rep: Optional[Dict[str, Any]] = None
    merge_rep: Optional[Dict[str, Any]] = None

    if backbone_changed:
        assert backbone_meta is not None
        pab_summary_p = train_dir / "ckpt_backbone" / "phase_ab_summary.json"
        if pab_summary_p.is_file() and (train_dir / "ckpt_backbone" / "best" / "v13_config.json").is_file():
            print(f"[Round {round_id}] Reusing completed Phase A/B checkpoint from {pab_summary_p}", flush=True)
            phase_ab_rep = json.loads(pab_summary_p.read_text(encoding="utf-8"))
        else:
            train_phase_ab_fn = ad.train_phase_ab or _lazy_import_ml_stage("decoupled_trainer", "run_phase_a_and_b")
            phase_ab_rep = train_phase_ab_fn(
                champ_ckpt_dir,
                backbone_meta,
                train_dir / "ckpt_backbone",
                run_phase_a=bool(phases["phase_a"]),
                run_phase_b=bool(phases["phase_b"]),
                phase_a_steps=phase_a_steps,
                phase_b_steps=eff_phase_b_steps,
                phase_b_tts_ratio=eff_phase_b_tts_ratio,
                phase_b_eos_weight=eff_phase_b_eos_weight,
                lm_lr=2.2e-5 * lr_scale,
                depth_lr=2.8e-5 * lr_scale,
                anneal_depth_lr=2.5e-5 * lr_scale,
                sqa_kl_alpha=sqa_kl_alpha,
                rsi_sqa_kl_alpha=rsi_sqa_kl_alpha,
                seed=seed + round_id * 701,
                device=device,
            )
        cand_ckpt_dir = Path(phase_ab_rep["best_ckpt_dir"])
        cand_merged_dir = round_dir / "candidate_merged_model"
        if (cand_merged_dir / "model.safetensors").is_file() and (cand_merged_dir / "model.safetensors").stat().st_size > 4_000_000_000:
            print(f"[Round {round_id}] Reusing verified candidate merged model at {cand_merged_dir}", flush=True)
            merge_rep = {"reused": True, "merged_model_dir": str(cand_merged_dir)}
        else:
            export_merged_fn = ad.export_merged or _lazy_import_ml_stage("decoupled_trainer", "export_static_merged_candidate")
            merge_rep = export_merged_fn(cand_ckpt_dir, cand_merged_dir)

    cand_gates_path = champ_gates_path
    phase_c_rep: Optional[Dict[str, Any]] = None
    if phases["phase_c"]:
        pc_summary_p = train_dir / "gates_v2_postproj" / "phase_c_summary.json"
        pc_gates_p = train_dir / "gates_v2_postproj" / "candidate_p1a_gates_v2_postproj.safetensors"
        if pc_summary_p.is_file() and pc_gates_p.is_file():
            print(f"[Round {round_id}] Reusing completed Phase C gates from {pc_gates_p}", flush=True)
            phase_c_rep = json.loads(pc_summary_p.read_text(encoding="utf-8"))
        else:
            train_phase_c_fn = ad.train_phase_c or _lazy_import_ml_stage("decoupled_trainer", "run_phase_c_gates_sync")
            phase_c_rep = train_phase_c_fn(
                cand_ckpt_dir,
                timing_meta,
                train_dir / "gates_v2_postproj",
                backbone_changed=backbone_changed,
                warm_start_gates_path=champ_gates_path,
                freeze_barge_gate=freeze_barge_gate_override,
                listen_anchor_kd=phase_c_anchor_kd_override,
                listen_epochs=phase_c_epochs,
                barge_epochs=phase_c_epochs + 2,
                seed=seed + round_id * 809,
                device=device,
            )
        cand_gates_path = Path(phase_c_rep["gates_path"])

    # 6. Native Rust/Metal Blind Promotion Gate (Paired 3-seed Locked E01-E10 + Locked Aux + Paired 3-seed Rotating Canary)
    print(
        f"\n[Round {round_id}] Running Native Rust/Metal Blind Promotion Gate "
        f"(locked_seeds={list(PAIRED_LOCKED_EVAL_SEEDS)}, paired_canary_seeds={list(canary_eval_seeds)}, "
        f"text_rep={champ_run_spec.text_rep_penalty:.2f})...",
        flush=True,
    )
    # Pair Champion E01-E10 on the exact same compiled binary, text_rep & 3 deterministic seeds
    champ_e01_existing = champ["locked_blind_metrics"]["e01_e10"]
    champ_blind_for_gate = json.loads(json.dumps(champ["locked_blind_metrics"]))
    if (
        list(champ_e01_existing.get("eval_seeds") or []) != list(PAIRED_LOCKED_EVAL_SEEDS)
        or champ_e01_existing.get("asr_mode") != "stock_py"
        or abs(float(champ_e01_existing.get("text_repetition_penalty", -1.0)) - champ_run_spec.text_rep_penalty) > 1e-4
    ):
        champ_e01_rep_p = round_dir / "eval_e01_e10_champion" / "e01_e10_eval_report.json"
        if champ_e01_rep_p.is_file():
            champ_e01_rep = json.loads(champ_e01_rep_p.read_text(encoding="utf-8"))
        else:
            print(
                f"[Round {round_id}] Scoring current Champion ({champ['label']}) on paired 3-seed Locked E01-E10 "
                f"(text_rep={champ_run_spec.text_rep_penalty:.2f})...",
                flush=True,
            )
            champ_e01_rep = eval_e01_fn(
                champ_model_dir,
                champ_gates_path,
                round_dir / "eval_e01_e10_champion",
                run_spec=champ_run_spec,
                arm_name=f"R{round_id}_Champ",
                seed=locked_eval_seed,
                eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
            )
        champ_blind_for_gate["e01_e10"] = champ_e01_rep["metrics"]
        champ_blind_for_gate["blind_composite"] = compute_blind_composite(
            champ_blind_for_gate["e01_e10"], champ_blind_for_gate["aux"]
        )

    # Pair Champion locked aux on the exact same 3-seed per-item median + text_rep protocol
    champ_aux_existing = champ["locked_blind_metrics"]["aux"]
    if (
        list(champ_aux_existing.get("eval_seeds") or []) != list(PAIRED_LOCKED_EVAL_SEEDS)
        or champ_aux_existing.get("agg_mode") != "per_item_median"
        or abs(float(champ_aux_existing.get("text_repetition_penalty", 1.0)) - champ_run_spec.text_rep_penalty) > 1e-4
    ):
        champ_aux_rep_p = round_dir / "eval_aux_champion" / "aux_blind_report.json"
        if champ_aux_rep_p.is_file():
            champ_aux_rep = json.loads(champ_aux_rep_p.read_text(encoding="utf-8"))
        else:
            print(
                f"[Round {round_id}] Scoring current Champion ({champ['label']}) on paired 3-seed Locked Aux "
                f"(text_rep={champ_run_spec.text_rep_penalty:.2f})...",
                flush=True,
            )
            champ_aux_rep = eval_aux_fn(
                champ_ckpt_dir,
                round_dir / "eval_aux_champion",
                run_spec=champ_run_spec,
                seed=locked_eval_seed,
                eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
                device=device,
            )
        champ_blind_for_gate["aux"] = champ_aux_rep["metrics"]
        champ_blind_for_gate["blind_composite"] = compute_blind_composite(
            champ_blind_for_gate["e01_e10"], champ_blind_for_gate["aux"]
        )

    cand_e01_rep = eval_e01_fn(
        cand_merged_dir,
        cand_gates_path,
        round_dir / "eval_e01_e10_candidate",
        run_spec=champ_run_spec,
        arm_name=f"R{round_id}_Cand",
        seed=locked_eval_seed,
        eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
    )
    if backbone_changed:
        cand_aux_rep = eval_aux_fn(
            cand_ckpt_dir,
            round_dir / "eval_aux_candidate",
            run_spec=champ_run_spec,
            seed=locked_eval_seed,
            eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
            device=device,
        )
    else:
        # Backbone weights untouched -> aux metrics identical to paired champion
        cand_aux_rep = {"metrics": dict(champ_blind_for_gate["aux"]), "reused_from_champion": True}

    cand_canary_rep = eval_canary_fn(
        cand_merged_dir,
        cand_gates_path,
        canary_meta,
        round_dir / "eval_canary_candidate",
        chat_client=chat_client,
        run_spec=champ_run_spec,
        arm_name=f"R{round_id}_Cand_Canary",
        seed=canary_eval_seed,
        eval_seeds=canary_eval_seeds,
    )

    cand_blind_metrics = {
        "e01_e10": cand_e01_rep["metrics"],
        "aux": cand_aux_rep["metrics"],
        "blind_composite": compute_blind_composite(cand_e01_rep["metrics"], cand_aux_rep["metrics"]),
    }

    # 6b. Closed Acoustic Promotion Gate (DSP hard guardrails + debiased THX-02 pairwise judge)
    acoustic_report_path = round_dir / "acoustic_gate_report.json"
    cand_wav_dir, champ_wav_dir, acoustic_source_suite = _resolve_acoustic_wav_dirs(
        rsi_root,
        round_dir,
        champ_blind_for_gate,
        cand_e01_rep,
        champ_canary_rep,
        cand_canary_rep,
    )
    texts_by_id: Dict[str, str] = {}
    for ep in cand_canary_rep.get("per_episode", []) or []:
        if isinstance(ep, Mapping) and ep.get("episode_id") and ep.get("assistant_text"):
            texts_by_id[str(ep["episode_id"])] = str(ep["assistant_text"])

    if cand_wav_dir is None or champ_wav_dir is None or _count_paired_wavs(cand_wav_dir, champ_wav_dir) == 0:
        acoustic_gate_report = _make_unavailable_acoustic_report(
            f"acoustic_gate_unavailable: missing paired candidate/champion WAVs "
            f"(cand_dir={cand_wav_dir}, champ_dir={champ_wav_dir})",
            cand_wav_dir=cand_wav_dir,
            champ_wav_dir=champ_wav_dir,
            out_path=acoustic_report_path,
        )
    else:
        try:
            acoustic_gate_report = eval_acoustic_fn(
                cand_wav_dir,
                champ_wav_dir,
                texts_by_id=texts_by_id,
                run_thx02=True,
                thx02_transport=ad.thx02_transport,
                out_path=acoustic_report_path,
            )
        except Exception as exc:
            acoustic_gate_report = _make_unavailable_acoustic_report(
                f"acoustic_gate_unavailable: evaluator raised {type(exc).__name__}: {exc}",
                cand_wav_dir=cand_wav_dir,
                champ_wav_dir=champ_wav_dir,
                out_path=acoustic_report_path,
            )

    # 6c. Load historical anchor baselines from ledger (blocks multi-round creeping drift)
    historical_baselines = load_historical_baselines(rsi_root)

    verdict = evaluate_pareto_promotion(
        champ_blind_for_gate,
        cand_blind_metrics,
        champ_canary_rep["metrics"],
        cand_canary_rep["metrics"],
        mode=mode,
        historical_baselines=historical_baselines,
        acoustic_gate_report=acoustic_gate_report,
    )
    decision = verdict["decision"]
    print(f"\n[Round {round_id} VERDICT] {decision}: {verdict['reasons']}", flush=True)

    # 7. Render before/after mobile `.m4a` previews BEFORE cleanup (WAVs are small & preserved anyway)
    rendered_previews: List[Dict[str, Any]] = []
    if preview_dir is not None:
        r0_samples = champ_wav_dir if (champ_wav_dir is not None and champ_wav_dir.is_dir()) else (
            rsi_root / "rounds" / "round_00_baseline" / "eval_e01_e10" / "pred_wavs"
        )
        r1_samples = cand_wav_dir if (cand_wav_dir is not None and cand_wav_dir.is_dir()) else (
            round_dir / "eval_e01_e10_candidate" / "pred_wavs"
        )
        if r0_samples.is_dir() and r1_samples.is_dir():
            rendered_previews = render_previews_fn(
                preview_dir, r0_samples, r1_samples, canary_meta, champ_canary_rep, cand_canary_rep,
                cand_tag=f"r{round_id}_cand",
            )

    # 8. Strict Three-State Disposition: PROMOTED | PENDING_HUMAN_SIGNOFF | ROLLED_BACK
    cleanup_info: Dict[str, Any] = {}
    pending_package_path: Optional[Path] = None
    blind_checklist: Optional[Dict[str, Any]] = None
    mode_tag = {
        "gates-only": "GatesOnly",
        "harness-only": "HarnessOnly",
        "backbone-only": "Backbone",
        "full": "Full",
    }.get(mode, mode)
    acoustic_summary = {
        "source_suite": acoustic_source_suite,
        "report_path": str(acoustic_report_path.resolve()),
        "evaluated": bool(verdict["acoustic_gate_evaluated"]),
        "passed": bool(verdict["acoustic_gate_passed"]),
        "comparable": bool(verdict["acoustic_gate_comparable"]),
        "n_paired_wavs": int(acoustic_gate_report.get("n_paired_wavs", 0)),
        "dsp_passed": bool((acoustic_gate_report.get("dsp_guardrails") or {}).get("passed", False)),
        "thx02_status": (acoustic_gate_report.get("thx02_verdict") or {}).get("status"),
        "thx02_passed": bool((acoustic_gate_report.get("thx02_verdict") or {}).get("passed", False)),
        "failures": list(acoustic_gate_report.get("failures") or []),
    }
    historical_summary = {
        "checked_anchors": [str(a.get("label")) for a in historical_baselines],
        "anchor_count": len(historical_baselines),
        "passed": bool(verdict["historical_regression_passed"]),
    }

    if decision == DECISION_PROMOTED:
        old_merged = Path(champ["merged_model_dir"])
        inf_defaults = champ_run_spec.to_champion_inference_defaults()
        new_champ = {
            "schema_version": "lfm3-duplex-rsi-champion-v1",
            "round_id": round_id,
            "label": f"Round{round_id}_RSI_{mode_tag}_Promoted",
            "mode": mode,
            "parent_champion": champ.get("label"),
            "updated_utc": now_iso(),
            "merged_model_dir": str(cand_merged_dir.resolve()),
            "gates_path": str(cand_gates_path.resolve()),
            "ckpt_dir": str(cand_ckpt_dir.resolve()),
            "readonly_anchor": False,
            **inf_defaults,
            "inference_defaults": dict(inf_defaults),
            "locked_blind_metrics": cand_blind_metrics,
            "last_canary_metrics": cand_canary_rep["metrics"],
        }
        save_champion(new_champ, rsi_root)
        # Clean up superseded RSI merged model (never deletes readonly Stage-3 Round 0!)
        if old_merged.resolve() != cand_merged_dir.resolve():
            cleanup_info["superseded_cleanup"] = cleanup_merged_model_weights(old_merged)
        cleanup_info["budget_sweep"] = enforce_weight_budget(rsi_root, keep_model_dirs=[cand_merged_dir])
        human_signoff_summary: Dict[str, Any] = {
            "required": False,
            "status": "NOT_REQUIRED",
            "pending_package_path": None,
            "blind_checklist_count": 0,
        }
    elif decision == DECISION_PENDING_HUMAN_SIGNOFF:
        # Anti-Goodhart Iron Law: NEVER overwrite champion.json, NEVER delete old champion weights!
        blind_checklist = build_blind_audition_checklist(
            cand_wav_dir,
            champ_wav_dir,
            cand_canary_rep=cand_canary_rep,
            champ_canary_rep=champ_canary_rep,
            rendered_previews=rendered_previews,
            round_id=round_id,
            seed=canary_eval_seed,
        )
        pending_pkg = {
            "schema_version": "lfm3-duplex-rsi-pending-signoff-v1",
            "status": DECISION_PENDING_HUMAN_SIGNOFF,
            "round_id": round_id,
            "label": f"Round{round_id}_{mode_tag}_{DECISION_PENDING_HUMAN_SIGNOFF}",
            "mode": mode,
            "created_utc": now_iso(),
            "champion_before": {
                "round_id": champ.get("round_id"),
                "label": champ.get("label"),
                "merged_model_dir": champ.get("merged_model_dir"),
                "gates_path": champ.get("gates_path"),
                "ckpt_dir": champ.get("ckpt_dir"),
            },
            "candidate": {
                "merged_model_dir": str(cand_merged_dir.resolve()),
                "gates_path": str(cand_gates_path.resolve()),
                "ckpt_dir": str(cand_ckpt_dir.resolve()),
                "backbone_changed": backbone_changed,
                "run_spec": champ_run_spec.to_champion_inference_defaults(),
                "locked_blind_metrics": cand_blind_metrics,
                "canary_metrics": cand_canary_rep["metrics"],
            },
            "verdict": verdict,
            "acoustic_gate": acoustic_summary,
            "historical_regression": historical_summary,
            "blind_audition_checklist": blind_checklist,
            "human_signoff": {
                "status": "PENDING",
                "reviewer": None,
                "note": None,
                "decided_utc": None,
            },
        }
        pending_package_path = save_pending_signoff(
            pending_pkg, rsi_root, round_id=round_id, round_dir=round_dir
        )
        # Keep BOTH active champion weights AND pending candidate weights intact!
        cleanup_info["champion_preserved"] = True
        cleanup_info["budget_sweep"] = enforce_weight_budget(
            rsi_root, keep_model_dirs=[champ_model_dir, cand_merged_dir]
        )
        human_signoff_summary = {
            "required": True,
            "status": DECISION_PENDING_HUMAN_SIGNOFF,
            "pending_package_path": str(pending_package_path.resolve()),
            "blind_checklist_count": int(blind_checklist["available_item_count"]),
            "approve_command": f"python3 experiments/lfm3_duplex/rsi/run_rsi_loop.py --rsi-root {rsi_root} --approve-pending {round_id}",
            "reject_command": f"python3 experiments/lfm3_duplex/rsi/run_rsi_loop.py --rsi-root {rsi_root} --reject-pending {round_id}",
        }
    else:
        # Rollback: keep champion unchanged, immediately delete unpromoted candidate model.safetensors!
        if backbone_changed and cand_merged_dir.resolve() != champ_model_dir.resolve():
            cleanup_info["candidate_cleanup"] = cleanup_merged_model_weights(cand_merged_dir)
        cleanup_info["budget_sweep"] = enforce_weight_budget(rsi_root, keep_model_dirs=[champ_model_dir])
        human_signoff_summary = {
            "required": False,
            "status": "BLOCKED_BY_ROLLBACK",
            "pending_package_path": None,
            "blind_checklist_count": 0,
        }

    ledger_entry = {
        "round_id": round_id,
        "label": f"Round{round_id}_{mode_tag}_{decision}",
        "mode": mode,
        "requested_mode": requested_mode or mode,
        "training_hparams": hp,
        "paired_eval_seeds": {
            "locked_blind": locked_eval_seed,
            "rotating_canary": canary_eval_seed,
            "rotating_canary_seeds": list(canary_eval_seeds),
        },
        "text_repetition_penalty": round(float(champ_run_spec.text_rep_penalty), 4),
        "run_spec": champ_run_spec.to_champion_inference_defaults(),
        "decision": decision,
        "decision_reasons": verdict["reasons"],
        "verdict_details": verdict,
        "acoustic_gate": acoustic_summary,
        "historical_regression": historical_summary,
        "human_signoff": human_signoff_summary,
        "phases_triggered": [k for k in ("phase_a", "phase_b", "phase_c") if phases.get(k)],
        "phase_routing": phases,
        "sim_summary": judge_rep["summary"],
        "failure_clusters": [
            {"cluster_id": c["cluster_id"], "axis": c["axis"], "count": c["count"], "severity": c["severity"]}
            for c in clusters
        ],
        "synthesis_counts": {
            "backbone_hard": backbone_meta["count"] if backbone_meta else 0,
            "backbone_long_context": backbone_meta.get("long_context_count", 0) if backbone_meta else 0,
            "backbone_long_context_share": backbone_meta.get("long_context_share", 0.0) if backbone_meta else 0.0,
            "backbone_long_context_duration_s_stats": backbone_meta.get("long_context_duration_s_stats", {}) if backbone_meta else {},
            "backbone_long_context_duration_qc": backbone_meta.get("long_context_duration_qc", {}) if backbone_meta else {},
            "timing_hard": timing_meta["count"] if timing_meta else 0,
        },
        "phase_c_policy": {
            "barge_gate_frozen_from_champion": phase_c_rep.get("barge_gate_frozen_from_champion") if phase_c_rep else None,
            "listen_anchor_kd_weight": phase_c_rep.get("listen_anchor_kd_weight") if phase_c_rep else None,
            "listen_anchor_kd_include_bc": phase_c_rep.get("listen_anchor_kd_include_bc") if phase_c_rep else None,
        },
        "champion_before": champ["label"],
        "locked_blind_metrics_champion": champ_blind_for_gate,
        "locked_blind_metrics_candidate": cand_blind_metrics,
        "canary_metrics_champion": champ_canary_rep["metrics"],
        "canary_metrics_candidate": cand_canary_rep["metrics"],
        "cleanup": cleanup_info,
        "cost_budget": eff_budget.snapshot() if eff_budget is not None else None,
        "experience_retrieval": {
            "query_clusters": list(exp_guidance.query_clusters),
            "query_cues": list(exp_guidance.query_cues),
            "helpful_count": len(exp_guidance.helpful_lessons),
            "avoid_count": len(exp_guidance.avoid_lessons),
            "no_effect_count": len(exp_guidance.no_effect_lessons),
            "avoid_paths": list(exp_guidance.avoid_paths),
        },
        "rendered_previews": [p.get("path") for p in rendered_previews],
        "elapsed_seconds": round(time.perf_counter() - t_round, 2),
        "free_disk_gb": round(get_free_disk_gb(rsi_root), 2),
    }
    reflection = exp_store.reflect_and_record(ledger_entry)
    ledger_entry["experience_reflection"] = reflection.to_dict()
    append_ledger_entry(ledger_entry, rsi_root)
    (round_dir / "round_report.json").write_text(
        json.dumps(ledger_entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return ledger_entry


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Continuous Multi-Round Full-Duplex RSI Orchestrator")
    parser.add_argument("--rounds", type=int, default=1, help="Number of RSI rounds to run")
    parser.add_argument(
        "--mode",
        choices=["full", "gates-only", "backbone-only", "alternating", "harness-only"],
        default="alternating",
        help=(
            "Phase routing mode ('alternating': odd sub-round gates-only -> even sub-round tightened "
            "backbone-only; 'harness-only': offline frozen-weight Propose-Probe-Compose track)"
        ),
    )
    parser.add_argument(
        "--flywheel-dir",
        type=Path,
        default=None,
        help="Optional daily L1 flywheel directory (raw events.jsonl or consumed output) for --mode harness-only",
    )
    parser.add_argument(
        "--harness-profile",
        type=Path,
        default=None,
        help="Optional starting Execution Harness JSON profile override for --mode harness-only",
    )
    parser.add_argument(
        "--harness-proposer",
        choices=["deterministic", "magpie"],
        default="deterministic",
        help="Candidate patch proposer for --mode harness-only (default: deterministic zero-LLM rules)",
    )
    parser.add_argument(
        "--harness-replay-binary",
        type=Path,
        default=RELEASE_BINARY,
        help="Path to lfm3-duplex binary used for Stage-1 zero-GPU replay-harness pre-screening",
    )
    parser.add_argument(
        "--keep-base-escalation-threshold",
        type=int,
        default=DEFAULT_KEEP_BASE_ESCALATION_THRESHOLD,
        help="Consecutive harness-only KEEP_BASE rounds before emitting a weight-track escalation recommendation",
    )
    parser.add_argument(
        "--alternating-start",
        choices=["gates-only", "backbone-only"],
        default="gates-only",
        help="First sub-round mode when --mode alternating is active",
    )
    parser.add_argument("--sim-episodes", type=int, default=24)
    parser.add_argument("--canary-episodes", type=int, default=30)
    parser.add_argument("--backbone-synth", type=int, default=140)
    parser.add_argument("--timing-synth", type=int, default=36)
    parser.add_argument("--phase-a-steps", type=int, default=240)
    parser.add_argument(
        "--phase-b-steps",
        type=int,
        default=None,
        help=f"Optional override for Phase B frozen-LM DepthDecoder anneal steps (default: {DEFAULT_BACKBONE_PHASE_B_STEPS} in backbone-only, 220 in full)",
    )
    parser.add_argument(
        "--phase-b-tts-ratio",
        type=float,
        default=None,
        help=f"Optional override for Phase B anchor TTS ratio (v14_open_tts + base_tts, default: {DEFAULT_BACKBONE_PHASE_B_TTS_RATIO:.2f})",
    )
    parser.add_argument(
        "--phase-b-eos-weight",
        type=float,
        default=None,
        help=f"Optional override for Phase B DepthDecoder eos_frame_weight (default: {DEFAULT_BACKBONE_PHASE_B_EOS_WEIGHT:.2f})",
    )
    parser.add_argument(
        "--backbone-long-context-ratio",
        type=float,
        default=None,
        help=f"Optional override for long-context multi-clause QA share in backbone hard cases (default: {DEFAULT_BACKBONE_LONG_CONTEXT_RATIO:.2f}, >= 0.35)",
    )
    parser.add_argument(
        "--long-ctx-min-s",
        type=float,
        default=DEFAULT_LONG_CONTEXT_MIN_DURATION_S,
        help=f"Hard minimum synthesized duration (seconds) for long-context backbone QA (default: {DEFAULT_LONG_CONTEXT_MIN_DURATION_S:.1f})",
    )
    parser.add_argument(
        "--long-ctx-max-s",
        type=float,
        default=DEFAULT_LONG_CONTEXT_MAX_DURATION_S,
        help=f"Hard maximum synthesized duration (seconds) for long-context backbone QA (default: {DEFAULT_LONG_CONTEXT_MAX_DURATION_S:.1f})",
    )
    parser.add_argument("--phase-c-epochs", type=int, default=22)
    parser.add_argument(
        "--phase-c-anchor-kd",
        type=float,
        default=None,
        help=f"Optional override for Phase C ListenGateV2 Champion-Anchor KD weight (default: {DEFAULT_PHASE_C_BACKBONE_ANCHOR_KD:.2f} in backbone-only, 0.35 in gates-only)",
    )
    parser.add_argument(
        "--no-freeze-barge-gate",
        action="store_true",
        help="Retrain BargeInGateV2 from scratch even in backbone-only mode (default freezes & reuses Champion BargeInGateV2)",
    )
    parser.add_argument("--lr-scale", type=float, default=None, help="Optional override for backbone lr_scale")
    parser.add_argument("--sqa-kl-alpha", type=float, default=None, help="Optional override for replay Frozen-Stock KL alpha")
    parser.add_argument("--rsi-sqa-kl-alpha", type=float, default=None, help="Optional override for RSI hard-case KL alpha")
    parser.add_argument("--rsi-root", type=Path, default=DEFAULT_RSI_ROOT)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--no-preview", action="store_true", help="Skip rendering before/after preview .m4a clips")
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--precision", choices=["f16", "f32"], default="f16")
    parser.add_argument("--audio-temperature", type=float, default=0.4)
    parser.add_argument(
        "--text-rep-penalty",
        type=float,
        default=DEFAULT_TEXT_REPETITION_PENALTY,
        help=f"Unified text decoding repetition penalty for Rust eval-p1a/serve-p1a & Python aux eval (default: {DEFAULT_TEXT_REPETITION_PENALTY:.2f})",
    )
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--round0-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--approve-pending",
        type=str,
        default=None,
        help="Approve a PENDING_HUMAN_SIGNOFF round ID or package JSON path and atomically switch champion.json",
    )
    parser.add_argument(
        "--reject-pending",
        type=str,
        default=None,
        help="Reject a PENDING_HUMAN_SIGNOFF round ID or package JSON path and safely clean up candidate weights",
    )
    parser.add_argument(
        "--list-pending",
        action="store_true",
        help="List all PENDING_HUMAN_SIGNOFF packages under --rsi-root and exit",
    )
    parser.add_argument("--reviewer", type=str, default="human", help="Reviewer identity recorded on human signoff")
    parser.add_argument("--signoff-note", type=str, default="", help="Optional human blind audition note")
    parser.add_argument(
        "--budget-calls",
        type=int,
        default=None,
        help="Optional hard stop-loss cap on total external Magpie chat+TTS API calls (persisted at <rsi_root>/cost_budget.json)",
    )
    parser.add_argument(
        "--budget-tokens",
        type=int,
        default=None,
        help="Optional hard stop-loss cap on total external Magpie chat+TTS tokens (persisted at <rsi_root>/cost_budget.json)",
    )
    args = parser.parse_args(argv)

    if args.approve_pending and args.reject_pending:
        parser.error("--approve-pending and --reject-pending are mutually exclusive")

    if args.list_pending:
        print(json.dumps(list_pending_signoffs(args.rsi_root), ensure_ascii=False, indent=2))
        return 0

    if args.approve_pending:
        res = approve_pending_signoff(
            args.rsi_root,
            args.approve_pending,
            reviewer=args.reviewer,
            note=args.signoff_note,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.reject_pending:
        res = reject_pending_signoff(
            args.rsi_root,
            args.reject_pending,
            reviewer=args.reviewer,
            note=args.signoff_note,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    free_gb = check_disk_space(min_free_gb=15.0, path=args.rsi_root)
    cost_budget: Optional[CostBudgetLedger] = None
    if args.budget_calls is not None or args.budget_tokens is not None:
        cost_budget = CostBudgetLedger.load_or_create(
            args.rsi_root / "cost_budget.json",
            budget_calls=int(args.budget_calls if args.budget_calls is not None else 10_000_000),
            budget_tokens=int(args.budget_tokens if args.budget_tokens is not None else 1_000_000_000),
        )
    chat_client = MagpieChatClient(cost_budget=cost_budget)
    probe = chat_client.probe()
    tts_client = MagpieTtsClient(cache_dir=args.rsi_root / "tts_cache", cost_budget=cost_budget)

    print(
        f"[RSI Init] rsi_root={args.rsi_root} | free_disk={free_gb:.2f} GiB | "
        f"magpie_chat={json.dumps(probe, ensure_ascii=False)}",
        flush=True,
    )

    if args.dry_run:
        if args.mode == "harness-only":
            dry_rep = _run_harness_only_dry_run(
                rsi_root=args.rsi_root,
                flywheel_dir=args.flywheel_dir,
                harness_profile_override=args.harness_profile,
                harness_proposer_mode=args.harness_proposer,
                harness_replay_binary=args.harness_replay_binary,
                planned_rounds=args.rounds,
                free_gb=free_gb,
                probe_info=probe,
                chat_client=chat_client,
                cost_budget=cost_budget,
            )
            print(json.dumps(dry_rep, ensure_ascii=False, indent=2))
            return 0
        champ = load_champion(args.rsi_root)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "free_disk_gb": free_gb,
                    "magpie_chat": probe,
                    "champion_exists": champ is not None,
                    "champion_label": champ["label"] if champ else None,
                    "planned_rounds": args.rounds,
                    "mode": args.mode,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    champ = ensure_round0_baseline(
        args.rsi_root,
        device=args.device,
        precision=args.precision,
        audio_temperature=args.audio_temperature,
        text_repetition_penalty=args.text_rep_penalty,
    )
    if args.round0_only:
        return 0

    # Determine starting round_id
    start_round = int(champ.get("round_id", 0)) + 1 if args.resume else 1
    if args.resume:
        # Also advance past any already-recorded rolled-back rounds in ledger
        from rsi_ledger import read_ledger
        led = read_ledger(args.rsi_root)
        if led:
            max_r = max(int(r.get("round_id", 0)) for r in led)
            start_round = max(start_round, max_r + 1)

    for offset in range(args.rounds):
        rid = start_round + offset
        eff_mode = resolve_round_mode(args.mode, offset, alternating_start=args.alternating_start)
        res = run_single_round(
            rid,
            rsi_root=args.rsi_root,
            chat_client=chat_client,
            tts_client=tts_client,
            mode=eff_mode,
            requested_mode=args.mode,
            sim_episodes=args.sim_episodes,
            canary_episodes=args.canary_episodes,
            backbone_synth_count=args.backbone_synth,
            timing_synth_count=args.timing_synth,
            phase_a_steps=args.phase_a_steps,
            phase_b_steps=args.phase_b_steps,
            phase_b_tts_ratio_override=args.phase_b_tts_ratio,
            phase_b_eos_weight_override=args.phase_b_eos_weight,
            backbone_long_context_ratio_override=args.backbone_long_context_ratio,
            long_context_min_s=args.long_ctx_min_s,
            long_context_max_s=args.long_ctx_max_s,
            phase_c_epochs=args.phase_c_epochs,
            phase_c_anchor_kd_override=args.phase_c_anchor_kd,
            freeze_barge_gate_override=(False if args.no_freeze_barge_gate else None),
            lr_scale_override=args.lr_scale,
            sqa_kl_alpha_override=args.sqa_kl_alpha,
            rsi_sqa_kl_alpha_override=args.rsi_sqa_kl_alpha,
            device=args.device,
            precision=args.precision,
            audio_temperature=args.audio_temperature,
            text_repetition_penalty=args.text_rep_penalty,
            seed=args.seed,
            preview_dir=(None if args.no_preview else (args.preview_dir if offset == args.rounds - 1 else None)),
            cost_budget=cost_budget,
            flywheel_dir=args.flywheel_dir,
            harness_profile_override=args.harness_profile,
            harness_proposer_mode=args.harness_proposer,
            harness_replay_binary=args.harness_replay_binary,
            keep_base_escalation_threshold=args.keep_base_escalation_threshold,
        )
        if res.get("decision") == "BUDGET_EXHAUSTED":
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
