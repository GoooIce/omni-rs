#!/usr/bin/env python3
"""Interface-surface deterministic tests for M6 Python flywheel deep modules.

Covers (zero GPU, zero network, zero real subprocess):
  1. `RewardPack` + `PromotionPolicy` / `evaluate_promotion`:
     - Frozen immutability, deterministic `pack_sha256`, tamper detection, zero-I/O AST check
     - Fail-closed on missing required axes (`ttfa_first_audio_ms_p95`, `timr`, `uplink_dropped_chunks`,
       `judge_comparable`, etc.) and `NaN`/`Inf`
     - TTFA + TIMR + `uplink_dropped_chunks` hard guardrails, single-step & historical drift guards
     - Anti-Goodhart iron law: weight modes (`full`, `backbone-only`) never auto-PROMOTED (`PENDING_HUMAN_SIGNOFF`)
  2. `harnessing_experience` SIM + ReHarness + GUARD Soft-HURT:
     - 7-tier SIM root-cause classification & indexed retrieval with rationale / expected-vs-observed / eval_context
     - ReHarness grounded backward revision (`downweight`, `update`, `supersede`) + immutable audit trail
     - GUARD Soft-HURT separating `delta_hurt` vs `delta_gap`, blocking uncompensated regression,
       allowing net-gain recovery or ReHarness-decayed recovery
     - Strict blind-benchmark zero-leakage & `confounded -> NO_ENTRY` gates
  3. `FlywheelEvolutionEngine` 3-entry lifecycle (`ingest_and_attribute` / `run_harness_step` / `reflect_and_commit`)
     and all 4 Ports with >=2 real Adapters per seam, including `RustCliValidatorAdapter` (`check-policy` &
     `replay-harness`) CLI contract + fallback + zero-leakage.
  4. `VoiceMemStore` Left-Brain Schema-Entity + Right-Brain Persona recall:
     - JSONL persistence, bounded M3 `TurnPolicyHook` snippets (`<=4`, `<=160` chars), zero audio-stream
       intrusion, zero leakage, and `< 5 ms` in-memory retrieval at full capacity (512+512 entries).
"""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Sequence, Tuple
import unittest

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from cost_budget import CostBudgetLedger
from flywheel_engine import (
    DECISION_ADOPT_COMPOSED,
    DECISION_ADOPT_DOMAIN,
    DECISION_ADOPT_INVARIANT,
    DECISION_KEEP_BASE,
    HARNESS_REPLAY_FORMAT,
    DeterministicRuleProposerAdapter,
    FlywheelEvolutionEngine,
    HarnessProfileCheckResult,
    InMemoryStoreAdapter,
    InMemoryValidatorFakeAdapter,
    JsonlStoreAdapter,
    MagpieLlmProposerAdapter,
    ProbeEvalRequest,
    RealRewardPackProbeAdapter,
    RustCliValidatorAdapter,
    StubRewardPackProbeAdapter,
)
from harness_ppc import (
    HarnessCandidateProposal,
    HarnessProposalBatch,
    PainPointDigest,
    default_execution_harness_snapshot,
)
from harnessing_experience import (
    ATTR_CONFOUNDED,
    ATTR_HELPED,
    ATTR_HURT,
    ATTR_NO_OBSERVED_EFFECT,
    GUARD_ALLOW,
    GUARD_BLOCK_SOFT_HURT,
    GUARD_CONFOUNDED_NO_ENTRY,
    OUTCOME_NO_ENTRY,
    OUTCOME_RECORDED,
    REVISION_DOWNWEIGHT,
    REVISION_SUPERSEDE,
    REVISION_UPDATE,
    ROOT_CAUSE_ACOUSTIC_FRONTEND,
    ROOT_CAUSE_BACKBONE_ASR,
    ROOT_CAUSE_CLAUSE_TTS,
    ROOT_CAUSE_ESCALATION_TIMEOUT,
    ROOT_CAUSE_GATE_TIMING,
    ROOT_CAUSE_OTHER,
    ROOT_CAUSE_TOOL_ROUTING,
    STATUS_DOWNWEIGHTED,
    STATUS_SUPERSEDED,
    VALID_ROOT_CAUSES,
    GuardSoftHurtPolicy,
    HarnessingExperienceEntry,
    HarnessingExperienceStore,
    classify_root_cause,
    compute_directional_regret_from_metrics,
    compute_patch_signature,
    evaluate_guard_soft_hurt,
)
from pareto_decision import PAIRED_LOCKED_EVAL_SEEDS, evaluate_pareto_promotion
from promotion_gate import build_reward_pack_from_gate_reports
from reward_pack import (
    DECISION_PENDING_HUMAN_SIGNOFF,
    DECISION_PROMOTED,
    DECISION_ROLLED_BACK,
    ParetoThresholds,
    PromotionPolicy,
    RewardPack,
    RewardPackValidationError,
    evaluate_promotion,
)
from rsi_ledger import LeakageError
from rust_eval_runner import CommandResult
from voice_mem import (
    MAX_POLICY_AUGMENT_SNIPPETS,
    MAX_POLICY_SNIPPET_CHARS,
    VoiceMemStore,
)


def _make_eval_artifacts(
    *,
    ttfa_p95: float = 210.0,
    ttfa_mean: float = 145.0,
    timr: float = 0.01,
    uplink_dropped: int = 0,
    silence_f1: float = 0.94,
    align_cer: float = 0.20,
    all10_cer: float = 0.20,
    tts5_cer: float = 0.15,
    barge_in_p95: float = 180.0,
    rtf_p95: float = 0.28,
    canary_composite: float = 0.80,
    canary_timing: float = 0.84,
    canary_semantic: float = 0.78,
    canary_cer: float = 0.18,
    judge_comparable: bool = True,
    dominant_judge: str = "auto/deepseek-v4.1-flash",
    seeds: Tuple[int, ...] = PAIRED_LOCKED_EVAL_SEEDS,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    blind = {
        "e01_e10": {
            "guardrail_pass": True,
            "voiced_active": 7,
            "voiced_total": 7,
            "silence_f1": silence_f1,
            "idle_wait_false_speak_rate": 0.0,
            "side_talk_win_false_speak_rate": 0.0,
            "e05_legit_asst_recall": 0.90,
            "bc_span_hits": 4,
            "bc_span_total": 4,
            "bc_overtalk": 0,
            "barge_in_yield_ms_p95": barge_in_p95,
            "align_cer_mean": align_cer,
            "rtf_p95": rtf_p95,
            "ttfa_first_audio_ms_p95": ttfa_p95,
            "ttfa_first_audio_ms_mean": ttfa_mean,
            "eval_seed": seeds[0],
            "eval_seeds": list(seeds),
        },
        "aux": {
            "text_qa_passed": 7,
            "text_qa_total": 7,
            "gibberish_count": 0,
            "e09_asr_cer": 0.10,
            "human3_asr_cer_mean": 0.18,
            "all10_align_cer": all10_cer,
            "tts5_align_cer": tts5_cer,
            "ood7_rule_on_topic": 7,
            "human3_rule_on_topic": 3,
            "eval_seeds": list(seeds),
        },
    }
    canary = {
        "composite_canary": canary_composite,
        "timing_score": canary_timing,
        "semantic_score": canary_semantic,
        "align_cer_mean": canary_cer,
        "early_onset_count": 0,
        "judge_comparable": judge_comparable,
        "semantic_score_comparable": judge_comparable,
        "dominant_judge_backend": dominant_judge,
        "eval_seed": seeds[0],
        "eval_seeds": list(seeds),
    }
    acoustic = {
        "passed": True,
        "comparable": True,
        "dsp_guardrails": {"passed": True, "failures": []},
        "thx02_verdict": {"status": "ok", "comparable": True, "passed": True, "reasons": []},
    }
    flywheel_summary = {
        "timr": timr,
        "uplink_dropped_chunks": uplink_dropped,
    }
    return blind, canary, acoustic, flywheel_summary


def _make_pack(**kwargs: Any) -> RewardPack:
    label = kwargs.pop("label", "arm")
    blind, canary, acoustic, fw = _make_eval_artifacts(**kwargs)
    return RewardPack.from_eval_artifacts(
        blind,
        canary,
        acoustic_gate_report=acoustic,
        flywheel_summary=fw,
        label=label,
    )


def _make_digest_with_signals() -> PainPointDigest:
    return PainPointDigest(
        source_dir="/tmp/flywheel_out",
        turns_assembled=8,
        preference_counts={"pacing": 2, "tone": 2, "pronunciation": 1, "conciseness": 0},
        preference_samples={
            "pacing": ({"user_text": "语速慢一点", "matched_phrase": "语速慢一点"},),
            "tone": ({"user_text": "自然一点别像念稿", "matched_phrase": "自然一点"},),
            "pronunciation": ({"user_text": "把 CubeCL 读成丘布C L", "matched_phrase": "读成"},),
            "conciseness": (),
        },
        prosody_tag_counts={"zero_gap_splice": 1},
        mixed_en_token_counts={"Rust": 2, "API": 1},
        prosody_metric_stats={"zero_gap_count_total": 1.0},
        feedback_counts={
            "negative_barge_in": 0,
            "cooperative_overlap": 1,
            "backchannel_false_floor_grab": 0,
            "explicit_micro_feedback": 5,
            "route_misclassification_suspect": 2,
        },
        route_distribution={"front_direct": 5, "escalate_foreground": 3},
        route_misclassification_count=2,
        route_suspect_samples=({"resolved_route": "front_direct", "user_text": "帮我分析一下架构"},),
        simulation_failure_clusters=(),
        failure_kind_counts={"deterministic_error": 0, "silent_wrong_answer": 1},
        leakage_blocked_count=0,
        leakage_blocked_records=(),
        total_signal_count=8,
        digest_fingerprint="1234567890abcdef" * 4,
    )


# ---------------------------------------------------------------------------
# 1. RewardPack + PromotionPolicy interface tests
# ---------------------------------------------------------------------------

class TestRewardPackAndPromotionPolicy(unittest.TestCase):
    def test_reward_pack_is_pure_zero_io_frozen_and_content_hashed(self) -> None:
        # Pure zero-I/O AST invariant
        banned = {"os", "pathlib", "subprocess", "shutil", "tempfile", "torch", "numpy", "wave"}
        src = (RSI_DIR / "reward_pack.py").read_text(encoding="utf-8")
        tree = ast.parse(src, filename="reward_pack.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertNotIn(a.name.split(".", 1)[0], banned)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".", 1)[0], banned)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, {"open", "print"})

        p1 = _make_pack(label="base")
        p2 = _make_pack(label="base")
        self.assertEqual(p1.pack_sha256, p2.pack_sha256)
        self.assertEqual(len(p1.pack_sha256), 64)

        with self.assertRaises(FrozenInstanceError):
            p1.timr = 0.99  # type: ignore[misc]

        # Roundtrip + tamper detection
        d = p1.to_dict()
        self.assertEqual(RewardPack.from_dict(d), p1)
        d_tampered = dict(d, timr=0.50)  # stale pack_sha256
        with self.assertRaises(RewardPackValidationError):
            RewardPack.from_dict(d_tampered)

    def test_fail_closed_on_missing_required_axes_and_nan_inf(self) -> None:
        blind, canary, acoustic, fw = _make_eval_artifacts()

        # Missing TTFA
        b_no_ttfa = json.loads(json.dumps(blind))
        del b_no_ttfa["e01_e10"]["ttfa_first_audio_ms_p95"]
        with self.assertRaises(RewardPackValidationError):
            RewardPack.from_eval_artifacts(b_no_ttfa, canary, acoustic_gate_report=acoustic, flywheel_summary=fw)

        # Missing TIMR
        with self.assertRaises(RewardPackValidationError):
            RewardPack.from_eval_artifacts(
                blind, canary, acoustic_gate_report=acoustic, flywheel_summary={"uplink_dropped_chunks": 0}
            )

        # Missing uplink_dropped_chunks
        with self.assertRaises(RewardPackValidationError):
            RewardPack.from_eval_artifacts(
                blind, canary, acoustic_gate_report=acoustic, flywheel_summary={"timr": 0.01}
            )

        # Missing judge_comparable
        c_no_jc = dict(canary)
        del c_no_jc["judge_comparable"]
        del c_no_jc["semantic_score_comparable"]
        with self.assertRaises(RewardPackValidationError):
            RewardPack.from_eval_artifacts(blind, c_no_jc, acoustic_gate_report=acoustic, flywheel_summary=fw)

        # NaN and +Inf immediately fail-closed both in constructor & evaluate_promotion & legacy wrapper
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            b_bad = json.loads(json.dumps(blind))
            b_bad["e01_e10"]["ttfa_first_audio_ms_p95"] = bad_val
            with self.assertRaises(RewardPackValidationError):
                RewardPack.from_eval_artifacts(b_bad, canary, acoustic_gate_report=acoustic, flywheel_summary=fw)

            # Legacy dict wrapper also fails closed cleanly without promoting
            v_legacy = evaluate_pareto_promotion(blind, b_bad, canary, canary, mode="harness-only")
            self.assertEqual(v_legacy["decision"], DECISION_ROLLED_BACK)
            self.assertFalse(v_legacy["valid_inputs"])

        # Raw invalid dict passed directly into evaluate_promotion fails closed
        base_pack = _make_pack(label="base")
        v_bad = evaluate_promotion(base_pack, {"timr": float("nan")}, mode="harness-only")
        self.assertEqual(v_bad.decision, DECISION_ROLLED_BACK)
        self.assertFalse(v_bad.valid_inputs)

    def test_ttfa_timr_uplink_gates_and_weight_change_never_auto_promoted(self) -> None:
        base = _make_pack(label="champ", ttfa_p95=200.0, timr=0.01, uplink_dropped=0, canary_composite=0.80)
        cand_good = _make_pack(
            label="cand_good", ttfa_p95=215.0, timr=0.01, uplink_dropped=0, canary_composite=0.84
        )
        policy = PromotionPolicy(ParetoThresholds())

        # Non-weight harness-only & gates-only -> PROMOTED
        v_harness = policy.evaluate(base, cand_good, mode="harness-only")
        self.assertEqual(v_harness.decision, DECISION_PROMOTED)
        self.assertFalse(v_harness.requires_human_blind_signoff)
        self.assertEqual(v_harness.base_pack_sha256, base.pack_sha256)
        self.assertEqual(v_harness.cand_pack_sha256, cand_good.pack_sha256)

        # Weight-changing modes (`full`, `backbone-only`) MUST NEVER auto-promote
        for weight_mode in ("full", "backbone-only"):
            v_w = policy.evaluate(base, cand_good, mode=weight_mode)
            self.assertEqual(v_w.decision, DECISION_PENDING_HUMAN_SIGNOFF)
            self.assertTrue(v_w.requires_human_blind_signoff)

        # TIMR hard ceiling (> 0.05) -> ROLLED_BACK
        cand_high_timr = _make_pack(timr=0.08, canary_composite=0.88)
        v_timr = policy.evaluate(base, cand_high_timr, mode="harness-only")
        self.assertEqual(v_timr.decision, DECISION_ROLLED_BACK)
        self.assertFalse(v_timr.hard_guardrails_passed)

        # TIMR regression vs champion (> +0.02 even under 0.05 cap) -> ROLLED_BACK
        cand_reg_timr = _make_pack(timr=0.04, canary_composite=0.88)
        v_timr_reg = policy.evaluate(base, cand_reg_timr, mode="harness-only")
        self.assertEqual(v_timr_reg.decision, DECISION_ROLLED_BACK)
        self.assertTrue(v_timr_reg.hard_guardrails_passed)
        self.assertFalse(v_timr_reg.zero_regression_passed)

        # Uplink dropped chunks (> 0) -> ROLLED_BACK
        cand_drop = _make_pack(uplink_dropped=2, canary_composite=0.88)
        v_drop = policy.evaluate(base, cand_drop, mode="harness-only")
        self.assertEqual(v_drop.decision, DECISION_ROLLED_BACK)
        self.assertFalse(v_drop.hard_guardrails_passed)

        # Cumulative TTFA + TIMR drift blocked against RewardPack history anchor
        anchor = _make_pack(label="R0_Anchor", ttfa_p95=170.0, timr=0.005, canary_composite=0.78)
        drifted_champ = _make_pack(label="R1_Champ", ttfa_p95=205.0, timr=0.015, canary_composite=0.80)
        cand_creep = _make_pack(label="R2_Cand", ttfa_p95=230.0, timr=0.030, canary_composite=0.85)
        v_hist = policy.evaluate(drifted_champ, cand_creep, history=[anchor], mode="harness-only")
        self.assertEqual(v_hist.decision, DECISION_ROLLED_BACK)
        self.assertFalse(v_hist.historical_regression_passed)

        # promotion_gate helper builds identical RewardPack
        b, c, ac, fw = _make_eval_artifacts()
        built = build_reward_pack_from_gate_reports(
            b, {"metrics": c}, acoustic_gate_report=ac, flywheel_summary=fw, label="arm"
        )
        self.assertEqual(built.pack_sha256, _make_pack(label="arm").pack_sha256)


# ---------------------------------------------------------------------------
# 2. SIM + ReHarness + GUARD Soft-HURT tests
# ---------------------------------------------------------------------------

class TestSimReHarnessAndGuardSoftHurt(unittest.TestCase):
    def test_sim_7_tier_root_cause_indexing_and_retrieval(self) -> None:
        self.assertEqual(
            classify_root_cause(cues=("prosody:zero_gap_splice",)), ROOT_CAUSE_ACOUSTIC_FRONTEND
        )
        self.assertEqual(
            classify_root_cause(changed_paths=("backchannel.gain_db",)), ROOT_CAUSE_GATE_TIMING
        )
        self.assertEqual(
            classify_root_cause(changed_paths=("tool_router.front_direct_criterion",)), ROOT_CAUSE_TOOL_ROUTING
        )
        self.assertEqual(
            classify_root_cause(changed_paths=("clause_audio.comma_pause_ms",)), ROOT_CAUSE_CLAUSE_TTS
        )
        self.assertEqual(
            classify_root_cause(changed_paths=("dialogue.qa_system_prompt",)), ROOT_CAUSE_BACKBONE_ASR
        )
        self.assertEqual(
            classify_root_cause(changed_paths=("model_escalation.system_prompt",)), ROOT_CAUSE_ESCALATION_TIMEOUT
        )
        self.assertEqual(classify_root_cause(), ROOT_CAUSE_OTHER)
        self.assertEqual(len(VALID_ROOT_CAUSES), 7)

        with tempfile.TemporaryDirectory() as td:
            store = HarnessingExperienceStore(Path(td))
            e_tts = HarnessingExperienceEntry(
                entry_id="exp_tts_1",
                timestamp_utc="2026-12-31T00:00:00Z",
                round_id=1,
                mode="harness-only",
                track="domain",
                attribution=ATTR_HELPED,
                confidence="high",
                cues=("preference:pacing",),
                failure_clusters=(),
                changed_paths=("clause_audio.comma_pause_ms",),
                policy_groups=("clause_audio",),
                primary_delta=0.04,
                evidence_summary="improved pause smoothness",
                recommended_action="increase comma_pause_ms by 20ms",
                edit_rationale="user asked to slow down speech pacing",
                expected_effect="reduce pacing complaints and pause_cv",
                observed_effect="canary +0.0400 with zero TTFA regression",
                eval_context={"pack_sha256": "abc123", "ttfa_delta_ms": 4.0},
            )
            e_route = HarnessingExperienceEntry(
                entry_id="exp_route_1",
                timestamp_utc="2026-12-31T00:01:00Z",
                round_id=1,
                mode="harness-only",
                track="invariant",
                attribution=ATTR_HURT,
                confidence="high",
                cues=("route_misclassification",),
                failure_clusters=(),
                changed_paths=("tool_router.front_direct_criterion",),
                policy_groups=("tool_router",),
                primary_delta=-0.03,
                evidence_summary="over-escalated casual turns",
                recommended_action="avoid tightening front_direct criterion excessively",
                avoid_paths=("tool_router.front_direct_criterion",),
                edit_rationale="fix missed escalations",
                expected_effect="improve tool routing accuracy",
                delta_hurt=0.03,
            )
            store.append(e_tts)
            store.append(e_route)

            idx = store.index_by_root_cause()
            self.assertIn(ROOT_CAUSE_CLAUSE_TTS, idx)
            self.assertIn(ROOT_CAUSE_TOOL_ROUTING, idx)
            self.assertEqual(idx[ROOT_CAUSE_CLAUSE_TTS][0].edit_rationale, "user asked to slow down speech pacing")
            self.assertEqual(idx[ROOT_CAUSE_CLAUSE_TTS][0].eval_context["pack_sha256"], "abc123")

            # Query strictly by SIM root cause
            ret_tts = store.retrieve(root_causes=(ROOT_CAUSE_CLAUSE_TTS,))
            self.assertEqual(len(ret_tts.helpful_lessons), 1)
            self.assertEqual(ret_tts.helpful_lessons[0].entry_id, "exp_tts_1")
            self.assertEqual(len(ret_tts.avoid_lessons), 0)

    def test_reharness_grounded_backward_revision_and_immutable_audit_trail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = HarnessingExperienceStore(Path(td))
            sig = compute_patch_signature(["clause_audio.comma_pause_ms"], track="domain")
            old_hurt = HarnessingExperienceEntry(
                entry_id="exp_r01_hurt",
                timestamp_utc="2026-12-31T00:00:00Z",
                round_id=1,
                mode="harness-only",
                track="domain",
                attribution=ATTR_HURT,
                confidence="high",
                cues=("preference:pacing",),
                failure_clusters=(),
                changed_paths=("clause_audio.comma_pause_ms",),
                policy_groups=("clause_audio",),
                primary_delta=-0.025,
                evidence_summary="early pause bump hurt TTFA",
                recommended_action="avoid large comma_pause_ms jump",
                avoid_paths=("clause_audio.comma_pause_ms",),
                patch_signature=sig,
                soft_hurt_penalty=0.025,
            )
            store.append(old_hurt)

            # Ungrounded revision (empty evidence_source) must fail
            with self.assertRaises(ValueError):
                store.revise(
                    "exp_r01_hurt",
                    action=REVISION_DOWNWEIGHT,
                    evidence_round_id=2,
                    evidence_source="",
                    evidence_summary="some summary",
                    reason="ungrounded",
                )

            # Blind-benchmark leakage inside revision reason must fail
            with self.assertRaises(LeakageError):
                store.revise(
                    "exp_r01_hurt",
                    action=REVISION_UPDATE,
                    evidence_round_id=2,
                    evidence_source="round_02",
                    evidence_summary="成都飞深圳早班机表现好",
                    reason="leaked revision",
                )

            # 1. Downweight lowers weight + soft_hurt_penalty and drops out of hard avoid_paths (<0.5)
            eff_dw, rev_dw = store.revise(
                "exp_r01_hurt",
                action=REVISION_DOWNWEIGHT,
                evidence_round_id=2,
                evidence_source="round_02:probe_clean",
                evidence_summary="clean neutral paired probe after TTFA fix",
                reason="old hurt no longer reproduces under updated clause splitter",
                new_weight=0.35,
            )
            self.assertEqual(eff_dw.status, STATUS_DOWNWEIGHTED)
            self.assertAlmostEqual(eff_dw.weight, 0.35, places=4)
            self.assertEqual(eff_dw.revision_count, 1)
            ret_after_dw = store.retrieve(root_causes=(ROOT_CAUSE_CLAUSE_TTS,))
            self.assertEqual(ret_after_dw.avoid_paths, ())
            self.assertIn("clause_audio.comma_pause_ms", ret_after_dw.soft_hurt_penalties)
            self.assertLess(ret_after_dw.soft_hurt_penalties["clause_audio.comma_pause_ms"], 0.01)

            # 2. Supersede via new grounded positive evidence removes old hurt from active retrieval
            new_helped = HarnessingExperienceEntry(
                entry_id="exp_r03_helped",
                timestamp_utc="2026-12-31T00:05:00Z",
                round_id=3,
                mode="harness-only",
                track="domain",
                attribution=ATTR_HELPED,
                confidence="high",
                cues=("preference:pacing",),
                failure_clusters=(),
                changed_paths=("clause_audio.comma_pause_ms",),
                policy_groups=("clause_audio",),
                primary_delta=0.045,
                evidence_summary="verified +0.045 gain with zero TTFA/TIMR regression",
                recommended_action="bounded +20ms comma_pause_ms improves prosody",
                patch_signature=sig,
            )
            store.append(new_helped)
            revs = store.reconcile_with_evidence(new_helped, evidence_source="round_03:domain")
            self.assertEqual(len(revs), 1)
            self.assertEqual(revs[0].action, REVISION_SUPERSEDE)
            self.assertEqual(revs[0].superseded_by, "exp_r03_helped")

            active = store.read_all(include_superseded=False)
            self.assertEqual([e.entry_id for e in active], ["exp_r03_helped"])

            all_with_sup = {e.entry_id: e for e in store.read_all(include_superseded=True)}
            self.assertEqual(all_with_sup["exp_r01_hurt"].status, STATUS_SUPERSEDED)
            self.assertEqual(all_with_sup["exp_r01_hurt"].superseded_by, "exp_r03_helped")
            self.assertEqual(all_with_sup["exp_r01_hurt"].revision_count, 2)

            # Immutable revision audit log contains both revisions in exact chronological order
            audit = store.read_revision_audit(target_entry_id="exp_r01_hurt")
            self.assertEqual([r.action for r in audit], [REVISION_DOWNWEIGHT, REVISION_SUPERSEDE])
            self.assertEqual(audit[0].revision_id, rev_dw.revision_id)

    def test_guard_soft_hurt_distinguishes_hurt_vs_gap_and_replaces_brittle_permanent_ban(self) -> None:
        # 1. Pure unresolved gap (delta_hurt=0, delta_gap=0.04) with real positive gain -> ALLOWED
        d_gain, d_hurt, d_gap, max_h = compute_directional_regret_from_metrics(
            {"canary_composite": 0.70, "align_cer_mean": 0.25},
            {"canary_composite": 0.76, "align_cer_mean": 0.24},
            target_goals={"canary_composite": 0.85, "align_cer_mean": 0.20},
        )
        self.assertGreater(d_gain, 0.06)
        self.assertEqual(d_hurt, 0.0)
        self.assertGreater(d_gap, 0.0)
        v_gap_only = evaluate_guard_soft_hurt(
            delta_gain=d_gain, delta_hurt=d_hurt, delta_gap=d_gap, max_axis_hurt=max_h
        )
        self.assertTrue(v_gap_only.allowed)
        self.assertEqual(v_gap_only.verdict, GUARD_ALLOW)

        # 2. New regression whose weighted penalty exceeds gain -> BLOCK_SOFT_HURT
        v_blocked = evaluate_guard_soft_hurt(
            delta_gain=0.020,
            delta_hurt=0.015,  # 2.0 * 0.015 = 0.030 > 0.020 -> net_utility = -0.010
            delta_gap=0.0,
            policy=GuardSoftHurtPolicy(regret_lambda=2.0),
        )
        self.assertFalse(v_blocked.allowed)
        self.assertEqual(v_blocked.verdict, GUARD_BLOCK_SOFT_HURT)
        self.assertLess(v_blocked.net_utility, 0.0)

        # 3. Historical soft-hurt prior blocks marginal gain, but allows strong net gain (not a permanent ban!)
        mem_store = InMemoryStoreAdapter()
        mem_store.append(
            HarnessingExperienceEntry(
                entry_id="exp_hist_hurt",
                timestamp_utc="2026-12-31T00:00:00Z",
                round_id=1,
                mode="harness-only",
                track="domain",
                attribution=ATTR_HURT,
                confidence="high",
                cues=("preference:pacing",),
                failure_clusters=(),
                changed_paths=("clause_audio.comma_pause_ms",),
                policy_groups=("clause_audio",),
                primary_delta=-0.04,
                evidence_summary="prior regression",
                recommended_action="careful",
                avoid_paths=("clause_audio.comma_pause_ms",),
                soft_hurt_penalty=0.04,
            )
        )
        ret = mem_store.retrieve(root_causes=(ROOT_CAUSE_CLAUSE_TTS,))
        # Marginal gain (+0.015) fails to overcome 0.5 * 0.04 = 0.020 soft penalty
        v_marginal = evaluate_guard_soft_hurt(
            delta_gain=0.015,
            delta_hurt=0.0,
            changed_paths=("clause_audio.comma_pause_ms",),
            root_cause=ROOT_CAUSE_CLAUSE_TTS,
            experience_retrieval=ret,
        )
        self.assertFalse(v_marginal.allowed)
        # Strong net gain (+0.060) cleanly overcomes the soft penalty!
        v_strong = evaluate_guard_soft_hurt(
            delta_gain=0.060,
            delta_hurt=0.0,
            changed_paths=("clause_audio.comma_pause_ms",),
            root_cause=ROOT_CAUSE_CLAUSE_TTS,
            experience_retrieval=ret,
        )
        self.assertTrue(v_strong.allowed)

        # 4. Non-comparable -> CONFOUNDED_NO_ENTRY
        v_conf = evaluate_guard_soft_hurt(delta_gain=0.10, delta_hurt=0.0, comparable=False)
        self.assertFalse(v_conf.allowed)
        self.assertEqual(v_conf.verdict, GUARD_CONFOUNDED_NO_ENTRY)


# ---------------------------------------------------------------------------
# 3. FlywheelEvolutionEngine + Ports & Adapters tests
# ---------------------------------------------------------------------------

class TestFlywheelEvolutionEngineAndAdapters(unittest.TestCase):
    def test_rust_cli_validator_adapter_check_policy_and_replay_harness_contract(self) -> None:
        recorded_cmds: List[List[str]] = []

        def fake_exec(cmd: Sequence[str]) -> CommandResult:
            recorded_cmds.append(list(cmd))
            if "check-policy" in cmd:
                if "--loop-depth" in cmd and cmd[cmd.index("--loop-depth") + 1] == "3":
                    return CommandResult(returncode=1, stderr="lfm3-duplex error: loop_depth=3 exceeds SinglePassOnly")
                return CommandResult(
                    returncode=0,
                    stdout=json.dumps(
                        {"policy": "SinglePassOnly", "loop_depth": 1, "experimental_loop_active": False}
                    ),
                )
            if "replay-harness" in cmd:
                cand_path = Path(cmd[cmd.index("--candidate-harness") + 1])
                cand_obj = json.loads(cand_path.read_text(encoding="utf-8"))
                if cand_obj.get("clause_audio", {}).get("max_pause_ms", 0) > 600:
                    return CommandResult(returncode=1, stderr="lfm3-duplex error: max_pause_ms out of range")
                if cand_obj.get("dialogue", {}).get("qa_system_prompt") == "trigger_violation":
                    return CommandResult(
                        returncode=0,
                        stdout=json.dumps(
                            {
                                "format": HARNESS_REPLAY_FORMAT,
                                "version": 1,
                                "candidate_harness": {"fingerprint": "a" * 64},
                                "violations": [{"turn_id": 1, "kind": "overlong_clause", "detail": "len=62"}],
                            }
                        ),
                    )
                return CommandResult(
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "format": HARNESS_REPLAY_FORMAT,
                            "version": 1,
                            "candidate_harness": {"fingerprint": "b" * 64},
                            "violations": [],
                        }
                    ),
                )
            return CommandResult(returncode=1, stderr="unknown subcommand")

        adapter = RustCliValidatorAdapter(binary=Path("/fake/lfm3-duplex"), executor=fake_exec)

        # 1. check-policy OK & fail-closed
        ok_pol = adapter.validate_front_model_policy(loop_depth=1)
        self.assertTrue(ok_pol.valid)
        self.assertEqual(ok_pol.source, "rust_cli")
        self.assertIn("check-policy", recorded_cmds[-1])
        self.assertIn("--json", recorded_cmds[-1])

        bad_pol = adapter.validate_front_model_policy(loop_depth=3)
        self.assertFalse(bad_pol.valid)
        self.assertIn("SinglePassOnly", bad_pol.error or "")

        # 2. replay-harness valid patch adopts Rust fingerprint
        res_ok = adapter.validate_patch({"pronunciation": {"entries": {"Rust": "拉斯特"}}})
        self.assertTrue(res_ok.valid)
        self.assertEqual(res_ok.fingerprint, "b" * 64)
        self.assertEqual(adapter.last_validation_source, "rust_cli")
        self.assertIn("replay-harness", recorded_cmds[-1])

        # 3. replay-harness Rust validation error fails closed
        res_err = adapter.validate_patch({"clause_audio": {"max_pause_ms": 999}})
        self.assertFalse(res_err.valid)
        self.assertEqual(res_err.errors[0]["code"], "rust_validation_failed")

        # 4. replay-harness violation fails closed
        res_viol = adapter.validate_patch({"dialogue": {"qa_system_prompt": "trigger_violation"}})
        self.assertFalse(res_viol.valid)
        self.assertEqual(res_viol.errors[0]["code"], "rust_replay_violation")

        # 5. Blind-benchmark leakage is blocked BEFORE invoking Rust CLI
        n_before = len(recorded_cmds)
        res_leak = adapter.validate_patch({"dialogue": {"qa_system_prompt": "请回答成都飞深圳早班机"}})
        self.assertFalse(res_leak.valid)
        self.assertEqual(res_leak.errors[0]["code"], "leakage_detected")
        self.assertEqual(len(recorded_cmds), n_before)

        # 6. Absent Rust binary: fallback works when allowed, fails closed when disabled
        fallback_ad = RustCliValidatorAdapter(binary=Path("/nonexistent/lfm3-duplex"), allow_python_fallback=True)
        self.assertTrue(fallback_ad.validate_patch({"pronunciation": {"entries": {"Rust": "拉斯特"}}}).valid)
        self.assertEqual(fallback_ad.last_validation_source, "python_fallback")
        strict_ad = RustCliValidatorAdapter(binary=Path("/nonexistent/lfm3-duplex"), allow_python_fallback=False)
        self.assertFalse(strict_ad.validate_patch({"pronunciation": {"entries": {"Rust": "拉斯特"}}}).valid)

    def test_rust_cli_validator_adapter_check_policy_profile_json_contract(self) -> None:
        recorded_cmds: List[List[str]] = []

        def fake_exec(cmd: Sequence[str]) -> CommandResult:
            recorded_cmds.append(list(cmd))
            if "check-policy" in cmd and "--profile" in cmd and "--json" in cmd:
                profile_path = Path(cmd[cmd.index("--profile") + 1])
                raw = json.loads(profile_path.read_text(encoding="utf-8"))
                if raw.get("clause_audio", {}).get("max_pause_ms", 0) > 600:
                    return CommandResult(
                        returncode=1,
                        stdout=json.dumps(
                            {
                                "valid": False,
                                "ok": False,
                                "profile": str(profile_path),
                                "schema_version": None,
                                "name": None,
                                "fingerprint": None,
                                "short_fingerprint": None,
                                "pronunciation_entries": None,
                                "errors": [
                                    {
                                        "kind": "validation",
                                        "field": "clause_audio.max_pause_ms",
                                        "message": "invalid value 9999: expected value in [1, 600]",
                                    }
                                ],
                            }
                        ),
                    )
                pron = raw.get("pronunciation", {}).get("entries", {})
                return CommandResult(
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "valid": True,
                            "ok": True,
                            "profile": str(profile_path),
                            "schema_version": raw.get("schema_version", 1),
                            "name": "default",
                            "fingerprint": "c" * 64,
                            "short_fingerprint": "c" * 12,
                            "pronunciation_entries": len(pron),
                            "errors": [],
                        }
                    ),
                )
            return CommandResult(returncode=1, stderr="unexpected command")

        adapter = RustCliValidatorAdapter(binary=Path("/fake/lfm3-duplex"), executor=fake_exec)

        # 1. Valid overlay mapping invokes `check-policy --profile <tmp> --json`
        ok_map = adapter.validate_harness_profile({"pronunciation": {"entries": {"Rust": "拉斯特"}}})
        self.assertIsInstance(ok_map, HarnessProfileCheckResult)
        self.assertTrue(ok_map.valid)
        self.assertEqual(ok_map.source, "rust_cli")
        self.assertEqual(ok_map.fingerprint, "c" * 64)
        self.assertEqual(ok_map.short_fingerprint, "c" * 12)
        self.assertEqual(ok_map.pronunciation_entries, 1)
        self.assertEqual(ok_map.errors, ())
        self.assertIn("check-policy", recorded_cmds[-1])
        self.assertIn("--profile", recorded_cmds[-1])
        self.assertIn("--json", recorded_cmds[-1])

        # 2. Valid JSON file path passes exact path to `--profile`
        with tempfile.TemporaryDirectory() as td:
            prof_file = Path(td) / "valid_profile.json"
            prof_file.write_text(
                json.dumps({"schema_version": 1, "clause_audio": {"comma_pause_ms": 95}}),
                encoding="utf-8",
            )
            ok_file = adapter.validate_harness_profile(prof_file)
            self.assertTrue(ok_file.valid)
            self.assertEqual(recorded_cmds[-1][recorded_cmds[-1].index("--profile") + 1], str(prof_file))

            # 3. Invalid profile preserves structured Rust JSON errors even on rc=1
            bad_file = Path(td) / "invalid_profile.json"
            bad_file.write_text(
                json.dumps({"schema_version": 1, "clause_audio": {"max_pause_ms": 9999}}),
                encoding="utf-8",
            )
            bad_res = adapter.validate_harness_profile(bad_file)
            self.assertFalse(bad_res.valid)
            self.assertEqual(bad_res.source, "rust_cli")
            self.assertEqual(bad_res.errors[0]["kind"], "validation")
            self.assertEqual(bad_res.errors[0]["field"], "clause_audio.max_pause_ms")

            # 4. Blind-benchmark leakage is blocked BEFORE invoking Rust CLI
            n_before = len(recorded_cmds)
            leak_res = adapter.validate_harness_profile(
                {"dialogue": {"qa_system_prompt": "请回答成都飞深圳早班机"}}
            )
            self.assertFalse(leak_res.valid)
            self.assertEqual(leak_res.source, "zero_leakage_guard")
            self.assertEqual(leak_res.errors[0]["kind"], "leakage_detected")
            self.assertEqual(len(recorded_cmds), n_before)

        # 5. Absent Rust binary fallback vs strict fail-closed + fake adapter parity
        fallback_ad = RustCliValidatorAdapter(binary=Path("/nonexistent/lfm3-duplex"), allow_python_fallback=True)
        fb_ok = fallback_ad.validate_harness_profile({"pronunciation": {"entries": {"Rust": "拉斯特"}}})
        self.assertTrue(fb_ok.valid)
        self.assertEqual(fb_ok.source, "python_fallback")
        strict_ad = RustCliValidatorAdapter(binary=Path("/nonexistent/lfm3-duplex"), allow_python_fallback=False)
        st_bad = strict_ad.validate_harness_profile({"pronunciation": {"entries": {"Rust": "拉斯特"}}})
        self.assertFalse(st_bad.valid)
        self.assertEqual(st_bad.source, "rust_cli_missing")

        fake_ad = InMemoryValidatorFakeAdapter()
        fk_ok = fake_ad.validate_harness_profile({"pronunciation": {"entries": {"Rust": "拉斯特"}}})
        self.assertTrue(fk_ok.valid)
        self.assertEqual(fk_ok.source, "in_memory_fake")

    def test_three_entry_lifecycle_compose_reflect_reharness_and_all_ports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Verify both ExperienceStorePort adapters (`JsonlStoreAdapter` & `InMemoryStoreAdapter`)
            jsonl_store = JsonlStoreAdapter(root / "exp")
            validator = InMemoryValidatorFakeAdapter()
            proposer = DeterministicRuleProposerAdapter()

            base_pack = _make_pack(label="base", canary_composite=0.78, ttfa_p95=210.0, timr=0.01)
            inv_pack = _make_pack(label="inv", canary_composite=0.83, ttfa_p95=205.0, timr=0.008)
            dom_pack = _make_pack(label="dom", canary_composite=0.84, ttfa_p95=200.0, timr=0.009)
            comp_pack = _make_pack(label="comp", canary_composite=0.88, ttfa_p95=195.0, timr=0.005)

            probe = StubRewardPackProbeAdapter(
                {"base": base_pack, "invariant": inv_pack, "domain": dom_pack, "composed": comp_pack}
            )
            engine = FlywheelEvolutionEngine(
                validator=validator,
                probe=probe,
                proposer=proposer,
                experience_store=jsonl_store,
            )

            # Pre-seed an older `hurt` experience on `clause_audio.comma_pause_ms` with low weight
            # so ReHarness can supersede it after grounded positive Round-1 trajectory!
            old_sig = compute_patch_signature(
                ["clause_audio.comma_pause_ms", "clause_audio.edge_pad_ms", "clause_audio.fade_ms", "clause_audio.sentence_pause_ms"],
                track="domain",
            )
            jsonl_store.append(
                HarnessingExperienceEntry(
                    entry_id="exp_r00_stale_hurt",
                    timestamp_utc="2026-12-30T00:00:00Z",
                    round_id=0,
                    mode="harness-only",
                    track="domain",
                    attribution=ATTR_HURT,
                    confidence="high",
                    cues=("preference:pacing",),
                    failure_clusters=(),
                    changed_paths=("clause_audio.comma_pause_ms",),
                    policy_groups=("clause_audio",),
                    primary_delta=-0.02,
                    evidence_summary="stale pause regression",
                    recommended_action="avoid",
                    avoid_paths=("clause_audio.comma_pause_ms",),
                    patch_signature=old_sig,
                    weight=0.35,  # already downweighted -> allowed through Soft-HURT with strong gain
                    soft_hurt_penalty=0.02,
                )
            )

            # Entry 1: ingest_and_attribute
            digest = _make_digest_with_signals()
            bundle = engine.ingest_and_attribute(digest)
            self.assertIn(ROOT_CAUSE_TOOL_ROUTING, bundle.active_root_causes)
            self.assertIn(ROOT_CAUSE_CLAUSE_TTS, bundle.active_root_causes)

            # Entry 2: run_harness_step (adopts disjoint composed patch!)
            step = engine.run_harness_step(
                bundle,
                base_snapshot=default_execution_harness_snapshot(),
                front_model_policy_args={"loop_depth": 1},
            )
            self.assertEqual(step.decision, DECISION_ADOPT_COMPOSED)
            self.assertTrue(step.adopted)
            self.assertEqual(step.selected_track, "composed")
            self.assertIsNotNone(step.selected_pack)
            assert step.selected_pack is not None
            self.assertEqual(step.selected_pack.pack_sha256, comp_pack.pack_sha256)
            self.assertTrue(step.policy_check is not None and step.policy_check.valid)
            self.assertEqual(len(validator.policy_calls), 1)
            self.assertGreaterEqual(len(validator.patch_calls), 3)

            # Entry 3: reflect_and_commit (composed -> NO_ENTRY; singles recorded; stale hurt superseded!)
            commit = engine.reflect_and_commit(step, round_id=1, out_dir=root / "out")
            by_arm = {it.arm_name: it for it in commit.reflection_summary.items}
            self.assertEqual(by_arm["composed"].attribution, ATTR_CONFOUNDED)
            self.assertEqual(by_arm["composed"].outcome, OUTCOME_NO_ENTRY)
            self.assertEqual(by_arm["domain"].attribution, ATTR_HELPED)
            self.assertEqual(by_arm["domain"].outcome, OUTCOME_RECORDED)
            self.assertTrue(Path(commit.artifact_paths["adopted_harness_overlay"]).is_file())
            self.assertGreaterEqual(len(commit.revisions_applied), 1)
            self.assertEqual(commit.revisions_applied[0].action, REVISION_SUPERSEDE)
            self.assertEqual(commit.revisions_applied[0].target_entry_id, "exp_r00_stale_hurt")

    def test_real_reward_pack_probe_and_magpie_proposer_adapters_and_soft_hurt_block(self) -> None:
        # Exercise RealRewardPackProbeAdapter (including fail-closed on missing TIMR) + MagpieLlmProposerAdapter
        # + InMemoryStoreAdapter + GUARD Soft-HURT blocking a regression candidate
        mem_store = InMemoryStoreAdapter()
        budget = CostBudgetLedger.load_or_create(None, budget_calls=2, budget_tokens=50_000)

        def fake_llm(messages: Sequence[Mapping[str, str]], **kwargs: Any) -> Dict[str, Any]:
            del messages, kwargs
            return {
                "invariant": {
                    "rationale": "tighten routing criterion",
                    "target_signals": ["route_misclassification"],
                    "patch": {"tool_router": {"front_direct_criterion": "Only simple greetings."}},
                },
                "domain": {
                    "rationale": "add pronunciation",
                    "target_signals": ["mixed_zh_en"],
                    "patch": {"pronunciation": {"entries": {"CubeCL": "丘布C L"}}},
                },
            }

        proposer = MagpieLlmProposerAdapter(fake_llm)

        def eval_fn(req: ProbeEvalRequest) -> Dict[str, Any]:
            if req.arm_name == "base":
                b, c, ac, fw = _make_eval_artifacts(canary_composite=0.80, align_cer=0.20, timr=0.01)
                return {"blind_metrics": b, "canary_metrics": c, "acoustic_gate_report": ac, "flywheel_summary": fw}
            if req.arm_name == "invariant":
                # Gains +0.015 canary, but causes align_cer regression +0.018 (still within 0.02 Pareto tol)
                # -> GUARD Soft-HURT directional penalty (2.0 * 0.018 = 0.036 > 0.015) MUST block it!
                b, c, ac, fw = _make_eval_artifacts(canary_composite=0.815, align_cer=0.218, timr=0.01)
                return {"blind_metrics": b, "canary_metrics": c, "acoustic_gate_report": ac, "flywheel_summary": fw}
            # domain: clean gain with zero regressions
            b, c, ac, fw = _make_eval_artifacts(canary_composite=0.85, align_cer=0.19, timr=0.008)
            return {"blind_metrics": b, "canary_metrics": c, "acoustic_gate_report": ac, "flywheel_summary": fw}

        real_probe = RealRewardPackProbeAdapter(eval_artifacts_fn=eval_fn)
        engine = FlywheelEvolutionEngine(
            validator=InMemoryValidatorFakeAdapter(),
            probe=real_probe,
            proposer=proposer,
            experience_store=mem_store,
        )
        bundle = engine.ingest_and_attribute(_make_digest_with_signals())
        step = engine.run_harness_step(bundle, cost_budget=budget)
        self.assertEqual(budget.budget.spent_calls, 1)
        # Invariant blocked by GUARD Soft-HURT, domain cleanly adopted!
        self.assertFalse(step.soft_hurt_verdicts["invariant"].allowed)
        self.assertEqual(step.soft_hurt_verdicts["invariant"].verdict, GUARD_BLOCK_SOFT_HURT)
        self.assertTrue(step.soft_hurt_verdicts["domain"].allowed)
        self.assertEqual(step.decision, DECISION_ADOPT_DOMAIN)

        # RealRewardPackProbeAdapter fails closed when artifacts omit required TIMR axis
        bad_probe = RealRewardPackProbeAdapter(
            eval_artifacts_fn=lambda req: {
                "blind_metrics": _make_eval_artifacts()[0],
                "canary_metrics": _make_eval_artifacts()[1],
                "flywheel_summary": {},  # missing timr & uplink_dropped_chunks
            }
        )
        bad_out = bad_probe.evaluate(
            ProbeEvalRequest(
                arm_name="base",
                harness_snapshot=default_execution_harness_snapshot(),
                harness_overlay={},
                harness_fingerprint="0" * 64,
                paired_seeds=PAIRED_LOCKED_EVAL_SEEDS,
                digest_fingerprint="f" * 64,
            )
        )
        self.assertFalse(bad_out.comparable)
        self.assertIsNone(bad_out.reward_pack)


# ---------------------------------------------------------------------------
# 4. VoiceMemStore dual-hemisphere bounded <5 ms recall tests
# ---------------------------------------------------------------------------

class TestVoiceMemStore(unittest.TestCase):
    def test_dual_hemisphere_persistence_bounded_recall_and_zero_audio_intrusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store_path = Path(td) / "voicemem.jsonl"
            vm = VoiceMemStore(store_path)

            # Left brain: Schema-Entity personal facts (including upsert deduplication)
            vm.upsert_entity_fact(
                entity_type="project",
                entity_name="omni-rs",
                attribute="backend",
                value="Apple Metal CubeCL 推理框架",
                confidence=0.95,
                tags=("rust", "metal"),
            )
            vm.upsert_entity_fact(
                entity_type="project",
                entity_name="omni-rs",
                attribute="backend",
                value="Rust/Burn Metal 推理引擎",  # updates same natural key
                confidence=1.0,
                tags=("rust", "burn"),
            )
            vm.upsert_entity_fact(
                entity_type="device",
                entity_name="Mac Studio",
                attribute="memory",
                value="M3 Ultra 统一内存本地部署",
                confidence=0.9,
            )

            # Right brain: Persona preferences & pronunciation
            vm.upsert_persona_preference(
                category="pronunciation",
                key="CubeCL",
                preference="英文词 CubeCL 读作 丘布 C L",
                strength=1.5,
            )
            vm.upsert_persona_preference(
                category="conciseness",
                key="reply_style",
                preference="先给直接结论，口语简短不要念稿" + "，非常详细说明" * 30,  # deliberately over 160 chars
                strength=1.2,
            )
            self.assertEqual(vm.left_count, 2)
            self.assertEqual(vm.right_count, 2)

            # Reload from JSONL preserves deduplicated active state
            vm_reloaded = VoiceMemStore(store_path)
            self.assertEqual(vm_reloaded.left_count, 2)
            self.assertEqual(vm_reloaded.right_count, 2)

            recall = vm_reloaded.retrieve_top_k("omni-rs 的 CubeCL 后端怎么读", top_k=10)
            self.assertLessEqual(len(recall.snippets), MAX_POLICY_AUGMENT_SNIPPETS)
            self.assertGreaterEqual(len(recall.snippets), 2)
            for s in recall.snippets:
                self.assertLessEqual(len(s), MAX_POLICY_SNIPPET_CHARS)
            payload = recall.to_route_augment_payload()
            self.assertEqual(payload["max_snippets"], MAX_POLICY_AUGMENT_SNIPPETS)
            self.assertEqual(payload["max_snippet_chars"], MAX_POLICY_SNIPPET_CHARS)
            self.assertTrue(any("omni-rs" in s for s in recall.snippets))
            self.assertTrue(any("CubeCL" in s for s in recall.snippets))

            # Strictly refuses binary audio bytes (never intrudes on LISTENING audio stream)
            with self.assertRaises(TypeError):
                vm_reloaded.retrieve_top_k(b"\x00\x01\x02\x03")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                vm_reloaded.upsert_entity_fact(
                    entity_type="device",
                    entity_name="mic",
                    attribute="pcm",
                    value=bytearray(b"\x00\x01"),  # type: ignore[arg-type]
                )

            # Zero blind-benchmark leakage enforced on VoiceMem writes
            with self.assertRaises(LeakageError):
                vm_reloaded.upsert_entity_fact(
                    entity_type="schedule",
                    entity_name="航班",
                    attribute="route",
                    value="下周二成都飞深圳早班机",
                )

    def test_in_memory_recall_latency_under_5ms_at_full_bounded_capacity(self) -> None:
        vm = VoiceMemStore(path=None, enforce_zero_leakage=False, max_entries_per_hemisphere=512)
        for i in range(520):  # exceeds 512 to also verify bounded eviction
            vm.upsert_entity_fact(
                entity_type="project",
                entity_name=f"module_{i:03d}",
                attribute="owner",
                value=f"本地语音流水线模块编号 {i:03d} 负责路由与记忆",
                salience=1.0 if i < 510 else 1.8,
            )
            vm.upsert_persona_preference(
                category="style",
                key=f"pref_{i:03d}",
                preference=f"口语风格偏好序号 {i:03d} 保持自然简洁",
                strength=0.8 if i < 510 else 1.6,
            )

        self.assertEqual(vm.left_count, 512)
        self.assertEqual(vm.right_count, 512)

        # Warm one query then assert p95 latency across 20 queries is strictly < 5.0 ms
        vm.retrieve_top_k("module_515 路由与记忆偏好")
        latencies_ms: List[float] = []
        for idx in range(20):
            res = vm.retrieve_top_k(f"请查询 module_{500 + (idx % 18):03d} 的本地语音流水线偏好", top_k=4)
            latencies_ms.append(res.elapsed_ms)
            self.assertLessEqual(len(res.snippets), MAX_POLICY_AUGMENT_SNIPPETS)
            for s in res.snippets:
                self.assertLessEqual(len(s), MAX_POLICY_SNIPPET_CHARS)

        latencies_ms.sort()
        p95_ms = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
        self.assertLess(p95_ms, 5.0, f"VoiceMemStore p95 recall latency {p95_ms:.3f} ms >= 5.0 ms")


if __name__ == "__main__":
    unittest.main()
