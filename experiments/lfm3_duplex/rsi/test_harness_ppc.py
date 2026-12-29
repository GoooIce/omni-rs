#!/usr/bin/env python3
"""Pure in-memory unit tests for offline frozen-weight Propose-Probe-Compose deep module (#149).

Verifies all 6 acceptance scenarios with zero model weights, zero network access, and zero
dependency on `numpy` (100% pass under both bare `python3.11` and `python3` with numpy):
  1. Daily flywheel directory end-to-end ingestion + blind-benchmark zero-leakage quarantine.
  2. Strict `#143` Rust ExecutionHarness schema / range / path-traversal / leakage patch rejection.
  3. Single-track adoption (`ADOPT_INVARIANT` & `ADOPT_DOMAIN`) in both behavioral & full `#146` Pareto modes.
  4. Disjoint dual-track composition (`ADOPT_COMPOSED`) verified by secondary paired probe + fallback on conflict/regression.
  5. Automatic rejection on hard guardrail, DSP prosody, `THX-02` acoustic, or secondary metric regression.
  6. Honest `KEEP_BASE` on sub-threshold gain or non-comparable probes with complete `#151`-ready `step_record`,
     plus `#152` `CostBudgetLedger` enforcement on `MagpieHarnessProposer`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from cost_budget import CostBudgetLedger
from harness_ppc import (
    DECISION_ADOPT_COMPOSED,
    DECISION_ADOPT_DOMAIN,
    DECISION_ADOPT_INVARIANT,
    DECISION_KEEP_BASE,
    EXECUTION_HARNESS_SCHEMA_VERSION,
    FAILURE_KIND_DETERMINISTIC_ERROR,
    FAILURE_KIND_SILENT_WRONG_ANSWER,
    PPC_STEP_RECORD_SCHEMA_VERSION,
    DeterministicRuleHarnessProposer,
    HarnessCandidateProposal,
    HarnessPpcConfig,
    HarnessPpcEngine,
    HarnessProbeRequest,
    HarnessProbeResult,
    HarnessProposalBatch,
    MagpieHarnessProposer,
    PainPointDigest,
    compose_harness_patches,
    compute_harness_fingerprint,
    default_execution_harness_snapshot,
    ingest_flywheel_pain_points,
    run_ppc_step,
    validate_harness_patch,
)
from pareto_decision import PAIRED_LOCKED_EVAL_SEEDS
from rsi_ledger import LeakageError


# ---------------------------------------------------------------------------
# Pure in-memory test adapters (Proposer & Probe seams)
# ---------------------------------------------------------------------------

class StaticHarnessProposer:
    """In-memory proposer adapter emitting caller-defined invariant & domain patches."""

    def __init__(
        self,
        invariant_patch: Optional[Dict[str, Any]] = None,
        domain_patch: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._inv = invariant_patch
        self._dom = domain_patch

    def propose(
        self,
        digest: PainPointDigest,
        base_snapshot: Mapping[str, Any],
        *,
        cost_budget: Optional[CostBudgetLedger] = None,
    ) -> HarnessProposalBatch:
        del digest, base_snapshot, cost_budget
        inv_p = (
            HarnessCandidateProposal(
                track="invariant",
                proposal_id="static_inv",
                rationale="static invariant patch",
                target_signals=("test:invariant",),
                patch=dict(self._inv),
                source="static_test",
            )
            if self._inv is not None
            else None
        )
        dom_p = (
            HarnessCandidateProposal(
                track="domain",
                proposal_id="static_dom",
                rationale="static domain patch",
                target_signals=("test:domain",),
                patch=dict(self._dom),
                source="static_test",
            )
            if self._dom is not None
            else None
        )
        return HarnessProposalBatch(invariant=inv_p, domain=dom_p, proposer_name="static_test")


class RecordingProbeAdapter:
    """In-memory `HarnessProbePort` adapter recording every request and returning scripted results."""

    def __init__(
        self,
        handler: Callable[[HarnessProbeRequest], HarnessProbeResult],
    ) -> None:
        self._handler = handler
        self.requests: List[HarnessProbeRequest] = []

    def probe(self, request: HarnessProbeRequest) -> HarnessProbeResult:
        self.requests.append(request)
        return self._handler(request)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _make_flywheel_dir(root: Path, *, include_leakage: bool = False) -> Path:
    """Populate a realistic `daily_flywheel.py` output directory."""
    prefs: List[Dict[str, Any]] = [
        {
            "ts": "2026-12-29T10:00:01Z",
            "ws_epoch": 1,
            "turn_id": 2,
            "turn_epoch": 1,
            "category": "tone",
            "matched_phrase": "别像念稿",
            "user_text": "你别像念稿一样，口语一点说。",
            "prev_assistant_text": "综上所述，我们需要从三个方面分析这个问题。",
        },
        {
            "ts": "2026-12-29T10:01:02Z",
            "ws_epoch": 1,
            "turn_id": 3,
            "turn_epoch": 1,
            "category": "pacing",
            "matched_phrase": "慢点说",
            "user_text": "稍微慢点说，我刚没听清。",
            "prev_assistant_text": "好的我们来看下一步配置参数。",
        },
        {
            "ts": "2026-12-29T10:02:03Z",
            "ws_epoch": 1,
            "turn_id": 4,
            "turn_epoch": 1,
            "category": "pronunciation",
            "matched_phrase": "读错了",
            "user_text": "刚才读错了，CubeCL应该读成丘布C L。",
            "prev_assistant_text": "你可以使用 CubeCL 编译后端。",
        },
        {
            "ts": "2026-12-29T10:03:04Z",
            "ws_epoch": 1,
            "turn_id": 5,
            "turn_epoch": 1,
            "category": "conciseness",
            "matched_phrase": "直接给结论",
            "user_text": "直接给结论就行，别绕弯子。",
            "prev_assistant_text": "关于这个问题背景非常复杂，首先...",
        },
    ]
    prosody: List[Dict[str, Any]] = [
        {
            "wav_path": "audio/ws1_turn2_ep1_asst.wav",
            "ws_epoch": 1,
            "turn_id": 2,
            "turn_epoch": 1,
            "user_text": "帮我看看 Rust 和 API 的性能区别",
            "assistant_text": "Rust 的 API 零成本抽象在 GPU 上很稳。",
            "pain_tags": ["high_seg_rms_std", "zero_gap_splice", "mixed_zh_en"],
            "mixed_en_tokens": ["API", "GPU", "Rust"],
            "metrics": {
                "seg_rms_std_db": 7.8,
                "pause_cv": 0.92,
                "zero_gap_count": 2,
            },
        },
    ]
    dataset: List[Dict[str, Any]] = [
        {
            "ws_epoch": 1,
            "turn_id": 1,
            "turn_epoch": 1,
            "user_text": "帮我查一下今年清明节放几天假",
            "resolved_route": "front_direct",
            "sample_weight": 0.2,
            "is_negative_sample": True,
            "suspect_route_misclassification": True,
            "cooperative_overlap": False,
            "feedback_labels": ["route_misclassification_suspect"],
        },
        {
            "ws_epoch": 1,
            "turn_id": 6,
            "turn_epoch": 1,
            "user_text": "周末天气不错",
            "resolved_route": "front_direct",
            "sample_weight": 1.0,
            "is_negative_sample": False,
            "suspect_route_misclassification": False,
            "cooperative_overlap": False,
            "feedback_labels": [],
        },
    ]

    if include_leakage:
        # Inject locked blind-benchmark contamination across all 3 JSONL files
        prefs.append({
            "ts": "2026-12-29T10:09:00Z",
            "ws_epoch": 2,
            "turn_id": 1,
            "turn_epoch": 1,
            "category": "tone",
            "matched_phrase": "自然一点",
            "user_text": "成都飞深圳的早班机在双流还是天府，说自然一点。",
            "prev_assistant_text": "好的。",
        })
        prosody.append({
            "wav_path": "audio/ws2_turn2_ep1_asst.wav",
            "ws_epoch": 2,
            "turn_id": 2,
            "turn_epoch": 1,
            "user_text": "明天上午九点半在会议室开会，请大家提前把项目进度整理好。",
            "assistant_text": "明天上午九点半在会议室开会，请大家提前把项目进度整理好。",
            "pain_tags": ["high_seg_rms_std", "mixed_zh_en"],
            "mixed_en_tokens": ["SecretLeakToken"],
            "metrics": {"seg_rms_std_db": 9.9, "pause_cv": 1.5, "zero_gap_count": 5},
        })
        dataset.append({
            "ws_epoch": 2,
            "turn_id": 3,
            "turn_epoch": 1,
            "user_text": "小明和小红相向而行这道数学题怎么算",
            "resolved_route": "front_direct",
            "sample_weight": 0.2,
            "is_negative_sample": True,
            "suspect_route_misclassification": True,
            "cooperative_overlap": False,
            "feedback_labels": ["route_misclassification_suspect"],
        })

    summary = {
        "turns_assembled": 6,
        "feedback_counts": {
            "negative_barge_in": 2,
            "cooperative_overlap": 1,
            "backchannel_false_floor_grab": 1,
            "explicit_micro_feedback": 4,
            "route_misclassification_suspect": 1,
        },
        "difficulty_gate_route_distribution": {"front_direct": 2},
    }

    _write_jsonl(root / "preference_events.jsonl", prefs)
    _write_jsonl(root / "prosody_pain_points.jsonl", prosody)
    _write_jsonl(root / "difficulty_gate_dataset.jsonl", dataset)
    (root / "flywheel_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return root


def _make_locked_blind(
    *,
    align_cer: float = 0.20,
    silence_f1: float = 0.94,
    idle_wait: float = 0.0,
    side_talk: float = 0.0,
    barge_in_p95: float = 200.0,
    rtf_p95: float = 0.35,
    text_qa_passed: int = 7,
    gibberish_count: int = 0,
    voiced_active: int = 7,
    bc_overtalk: int = 0,
    seeds: Tuple[int, ...] = PAIRED_LOCKED_EVAL_SEEDS,
) -> Dict[str, Any]:
    return {
        "e01_e10": {
            "guardrail_pass": True,
            "voiced_active": voiced_active,
            "voiced_total": 7,
            "silence_f1": silence_f1,
            "idle_wait_false_speak_rate": idle_wait,
            "side_talk_win_false_speak_rate": side_talk,
            "e05_legit_asst_recall": 0.95,
            "bc_span_hits": 4,
            "bc_span_total": 4,
            "bc_overtalk": bc_overtalk,
            "barge_in_yield_ms_p95": barge_in_p95,
            "align_cer_mean": align_cer,
            "rtf_p95": rtf_p95,
            "eval_seed": seeds[0],
            "eval_seeds": list(seeds),
        },
        "aux": {
            "all10_align_cer": align_cer,
            "tts5_align_cer": max(0.05, align_cer - 0.05),
            "e09_asr_cer": 0.08,
            "human3_asr_cer_mean": 0.10,
            "ood7_rule_on_topic": 7,
            "human3_rule_on_topic": 3,
            "text_qa_passed": text_qa_passed,
            "gibberish_count": gibberish_count,
            "eval_seeds": list(seeds),
        },
    }


def _make_canary(
    *,
    composite: float = 0.80,
    timing: float = 0.82,
    semantic: float = 0.80,
    align_cer: float = 0.18,
    dominant_judge: str = "auto/deepseek-v4.1-flash",
    comparable: bool = True,
    seeds: Tuple[int, ...] = PAIRED_LOCKED_EVAL_SEEDS,
) -> Dict[str, Any]:
    return {
        "composite_canary": composite,
        "timing_score": timing,
        "semantic_score": semantic,
        "align_cer_mean": align_cer,
        "early_onset_count": 0,
        "dominant_judge_backend": dominant_judge,
        "semantic_score_comparable": comparable,
        "eval_seed": seeds[0],
        "eval_seeds": list(seeds),
    }


def _passing_acoustic_report() -> Dict[str, Any]:
    return {
        "passed": True,
        "comparable": True,
        "dsp_guardrails": {"passed": True, "failures": []},
        "thx02_verdict": {"status": "ok", "comparable": True, "passed": True, "reasons": []},
    }


# ---------------------------------------------------------------------------
# Scenario 1: Daily flywheel ingestion + zero-leakage quarantine
# ---------------------------------------------------------------------------

class TestFlywheelIngestionAndZeroLeakage(unittest.TestCase):
    def test_end_to_end_flywheel_ingestion_and_blind_leakage_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td), include_leakage=True)
            sim_clusters = [
                {
                    "cluster_id": "multi_constraint_miss",
                    "failure_kind": FAILURE_KIND_SILENT_WRONG_ANSWER,
                    "family": "multi_constraint_qa",
                    "count": 3,
                    "summary": "助手回答漏掉了两条预算和时长约束。",
                    "sample_utterances": ["帮我规划一个两小时的跑步训练方案。"],
                },
                {
                    "cluster_id": "test_E01",
                    "failure_kind": FAILURE_KIND_DETERMINISTIC_ERROR,
                    "family": "leaked_ood",
                    "count": 5,
                    "summary": "OOD leaked cluster",
                    "voice": "Wise_Woman",
                    "sample_utterances": ["成都飞深圳"],
                },
            ]
            digest = ingest_flywheel_pain_points(
                fw_dir,
                simulation_failure_clusters=sim_clusters,
                enforce_zero_leakage=True,
            )

            # All 4 leaked items (preference + prosody + dataset + simulation cluster) quarantined
            self.assertEqual(digest.leakage_blocked_count, 4)
            prompt_summary = digest.to_prompt_summary()
            for leaked_token in ("成都飞深圳", "双流", "会议室开会", "小明和小红", "SecretLeakToken", "Wise_Woman"):
                self.assertNotIn(leaked_token, prompt_summary)
                self.assertNotIn(leaked_token, json.dumps(digest.to_dict(), ensure_ascii=False))

            # Clean signals preserved accurately
            self.assertEqual(digest.preference_counts["tone"], 1)
            self.assertEqual(digest.preference_counts["pacing"], 1)
            self.assertEqual(digest.preference_counts["pronunciation"], 1)
            self.assertEqual(digest.preference_counts["conciseness"], 1)
            self.assertEqual(digest.prosody_tag_counts["zero_gap_splice"], 1)
            self.assertEqual(digest.prosody_tag_counts["high_seg_rms_std"], 1)
            self.assertIn("Rust", digest.mixed_en_token_counts)
            self.assertIn("API", digest.mixed_en_token_counts)
            self.assertEqual(digest.route_misclassification_count, 1)
            self.assertEqual(digest.failure_kind_counts[FAILURE_KIND_SILENT_WRONG_ANSWER], 3)
            self.assertEqual(digest.failure_kind_counts[FAILURE_KIND_DETERMINISTIC_ERROR], 0)

    def test_strict_leakage_raises_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td), include_leakage=True)
            with self.assertRaises(LeakageError):
                ingest_flywheel_pain_points(fw_dir, enforce_zero_leakage=True, strict_leakage=True)


# ---------------------------------------------------------------------------
# Scenario 2: Schema / bounds / path-traversal / leakage patch validation
# ---------------------------------------------------------------------------

class TestExecutionHarnessPatchValidation(unittest.TestCase):
    def test_default_snapshot_and_empty_overlay_valid(self) -> None:
        base = default_execution_harness_snapshot()
        res = validate_harness_patch({}, base_snapshot=base)
        self.assertTrue(res.valid)
        self.assertEqual(res.changed_paths, ())
        self.assertEqual(res.fingerprint, compute_harness_fingerprint(base))

    def test_rejects_unknown_fields_and_flat_pronunciation(self) -> None:
        res1 = validate_harness_patch({"unknown_top_key": 123})
        self.assertFalse(res1.valid)
        self.assertEqual(res1.errors[0]["code"], "unknown_field")

        # Rust RawPronunciationOverlay uses `entries` / `entries_file`, NOT flat keys
        res2 = validate_harness_patch({"pronunciation": {"Rust": "拉斯特"}})
        self.assertFalse(res2.valid)
        self.assertEqual(res2.errors[0]["code"], "unknown_field")

        res3 = validate_harness_patch({"pronunciation": {"entries": {"Rust": "拉斯特"}}})
        self.assertTrue(res3.valid)
        self.assertIn("pronunciation.Rust", res3.changed_paths)

    def test_rejects_out_of_range_and_cross_field_violations(self) -> None:
        bad_patches = [
            {"schema_version": 2},
            {"clause_audio": {"max_pause_ms": 999}},
            {"clause_audio": {"comma_pause_ms": 700}},
            {"clause_audio": {"first_clause_max_chars": 40, "clause_max_chars": 20}},
            {"clause_audio": {"prohibited_zh_single_char_suffixes": ["如果"]}},
            {"backchannel": {"gain_db": 12.0}},
            {"backchannel": {"phrases": []}},
            {"dialogue": {"qa_system_prompt": "   "}},
            {"model_escalation": {"context_classifier": {"low_energy_slow_max_rms_db": -15.0, "urgent_burst_min_rms_db": -20.0}}},
            {"model_escalation": {"context_classifier": {"low_energy_slow_max_cps": 7.0, "urgent_burst_min_cps": 6.5}}},
            {"clause_audio": {"comma_pause_ms": True}},  # bool must not pass as int
            {"backchannel": {"gain_db": float("nan")}},
        ]
        for idx, patch in enumerate(bad_patches):
            res = validate_harness_patch(patch)
            self.assertFalse(res.valid, f"expected bad_patches[{idx}]={patch!r} to fail validation")

    def test_rejects_path_traversal_absolute_path_and_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            confined = root / "harness_dir"
            confined.mkdir()
            outside = root / "secret.txt"
            outside.write_text("top secret prompt", encoding="utf-8")
            good_file = confined / "qa_prompt.txt"
            good_file.write_text("自然简短口语回复。", encoding="utf-8")
            link_escape = confined / "escape.txt"
            os.symlink(str(outside), str(link_escape))

            # 1. Parent traversal `..`
            r_dotdot = validate_harness_patch(
                {"dialogue": {"qa_system_prompt_file": "../secret.txt"}},
                base_dir=confined,
            )
            self.assertFalse(r_dotdot.valid)
            self.assertEqual(r_dotdot.errors[0]["code"], "path_traversal")

            # 2. Absolute path
            r_abs = validate_harness_patch(
                {"dialogue": {"qa_system_prompt_file": "/etc/passwd"}},
                base_dir=confined,
            )
            self.assertFalse(r_abs.valid)
            self.assertEqual(r_abs.errors[0]["code"], "path_traversal")

            # 3. Symlink escape
            r_sym = validate_harness_patch(
                {"dialogue": {"qa_system_prompt_file": "escape.txt"}},
                base_dir=confined,
            )
            self.assertFalse(r_sym.valid)
            self.assertEqual(r_sym.errors[0]["code"], "path_traversal")

            # 4. Ambiguous inline + file
            r_amb = validate_harness_patch(
                {
                    "dialogue": {
                        "qa_system_prompt": "inline prompt",
                        "qa_system_prompt_file": "qa_prompt.txt",
                    }
                },
                base_dir=confined,
            )
            self.assertFalse(r_amb.valid)
            self.assertEqual(r_amb.errors[0]["code"], "ambiguous_source")

            # 5. Valid confined relative file succeeds
            r_ok = validate_harness_patch(
                {"dialogue": {"qa_system_prompt_file": "qa_prompt.txt"}},
                base_dir=confined,
            )
            self.assertTrue(r_ok.valid)
            assert r_ok.resolved_snapshot is not None
            self.assertEqual(r_ok.resolved_snapshot["dialogue"]["qa_system_prompt"], "自然简短口语回复。")

    def test_rejects_blind_benchmark_leakage_inside_patch_and_skips_probe(self) -> None:
        leaked_proposer = StaticHarnessProposer(
            invariant_patch={
                "dialogue": {"qa_system_prompt": "遇到成都飞深圳早班机问题时请直接回答双流机场。"},
            },
            domain_patch={
                "clause_audio": {"max_pause_ms": 9999},  # also out of range
            },
        )
        probe = RecordingProbeAdapter(
            lambda req: HarnessProbeResult(
                arm_name=req.arm_name,
                harness_fingerprint=req.harness_fingerprint,
                paired_seeds=req.paired_seeds,
                behavior_metrics={"composite_score": 0.99},
            )
        )
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td))
            dec = run_ppc_step(probe, flywheel_out_dir=fw_dir, proposer=leaked_proposer)

        self.assertEqual(dec.decision, DECISION_KEEP_BASE)
        self.assertFalse(dec.adopted)
        self.assertEqual(len(probe.requests), 0, "invalid/leaked patches must never reach Probe")
        rej = dec.proposals_audit["rejected"]
        self.assertEqual(len(rej), 2)
        codes_by_track = {r["track"]: [e["code"] for e in r["errors"]] for r in rej}
        self.assertIn("leakage_detected", codes_by_track["invariant"])
        self.assertIn("out_of_range", codes_by_track["domain"])


# ---------------------------------------------------------------------------
# Scenario 3: Single-track adoption (invariant wins / domain wins + full Pareto)
# ---------------------------------------------------------------------------

class TestSingleTrackAdoption(unittest.TestCase):
    def test_invariant_only_adoption_in_full_pareto_harness_only_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td))
            base_blind = _make_locked_blind(align_cer=0.20, silence_f1=0.94)
            base_canary = _make_canary(composite=0.80, timing=0.82, semantic=0.80)

            def _probe_fn(req: HarnessProbeRequest) -> HarnessProbeResult:
                if req.arm_name == "base":
                    return HarnessProbeResult(
                        arm_name="base",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        locked_blind_metrics=base_blind,
                        canary_metrics=base_canary,
                    )
                if req.arm_name == "invariant":
                    return HarnessProbeResult(
                        arm_name="invariant",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        locked_blind_metrics=_make_locked_blind(align_cer=0.19, silence_f1=0.945),
                        canary_metrics=_make_canary(composite=0.84, timing=0.85, semantic=0.85),
                        acoustic_gate_report=_passing_acoustic_report(),
                    )
                # domain track shows no significant gain
                return HarnessProbeResult(
                    arm_name=req.arm_name,
                    harness_fingerprint=req.harness_fingerprint,
                    paired_seeds=req.paired_seeds,
                    locked_blind_metrics=base_blind,
                    canary_metrics=_make_canary(composite=0.803, timing=0.82, semantic=0.805),
                    acoustic_gate_report=_passing_acoustic_report(),
                )

            probe = RecordingProbeAdapter(_probe_fn)
            dec = run_ppc_step(probe, flywheel_out_dir=fw_dir)

            self.assertEqual(dec.decision, DECISION_ADOPT_INVARIANT)
            self.assertTrue(dec.adopted)
            self.assertEqual(dec.selected_track, "invariant")
            self.assertNotEqual(dec.selected_fingerprint, dec.base_fingerprint)
            self.assertIn("dialogue", dec.selected_patch)
            self.assertIn("tool_router", dec.selected_patch)
            self.assertNotIn("pronunciation", dec.selected_patch)
            self.assertEqual(
                dec.probe_comparisons["invariant"]["evaluation_mode"],
                "full_pareto_harness_only",
            )
            self.assertEqual(dec.step_record["schema_version"], PPC_STEP_RECORD_SCHEMA_VERSION)
            self.assertTrue(dec.step_record["weights_frozen"])

    def test_domain_only_adoption_and_artifact_overlay_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fw_dir = _make_flywheel_dir(root / "fw")
            out_dir = root / "ppc_out"

            def _probe_fn(req: HarnessProbeRequest) -> HarnessProbeResult:
                if req.arm_name == "base":
                    return HarnessProbeResult(
                        arm_name="base",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        behavior_metrics={
                            "composite_score": 0.78,
                            "pronunciation_hit_rate": 0.70,
                            "prosody_score": 0.76,
                        },
                    )
                if req.arm_name == "domain":
                    return HarnessProbeResult(
                        arm_name="domain",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        behavior_metrics={
                            "composite_score": 0.85,
                            "pronunciation_hit_rate": 0.96,
                            "prosody_score": 0.84,
                        },
                        acoustic_gate_report=_passing_acoustic_report(),
                    )
                return HarnessProbeResult(
                    arm_name=req.arm_name,
                    harness_fingerprint=req.harness_fingerprint,
                    paired_seeds=req.paired_seeds,
                    behavior_metrics={
                        "composite_score": 0.782,
                        "pronunciation_hit_rate": 0.70,
                        "prosody_score": 0.76,
                    },
                    acoustic_gate_report=_passing_acoustic_report(),
                )

            probe = RecordingProbeAdapter(_probe_fn)
            dec = run_ppc_step(probe, flywheel_out_dir=fw_dir, out_dir=out_dir)

            self.assertEqual(dec.decision, DECISION_ADOPT_DOMAIN)
            self.assertTrue(dec.adopted)
            self.assertEqual(dec.selected_track, "domain")
            self.assertIn("pronunciation", dec.selected_patch)
            entries = dec.selected_patch["pronunciation"]["entries"]
            self.assertEqual(entries["CubeCL"], "丘布C L")
            self.assertEqual(entries["Rust"], "拉斯特")
            self.assertEqual(entries["API"], "A P I")

            # Verify persisted overlay round-trips through strict `#143` validator
            overlay_path = out_dir / "adopted_harness_overlay.json"
            self.assertTrue(overlay_path.is_file())
            loaded_overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded_overlay["schema_version"], EXECUTION_HARNESS_SCHEMA_VERSION)
            recheck = validate_harness_patch(loaded_overlay)
            self.assertTrue(recheck.valid)
            self.assertEqual(recheck.fingerprint, dec.selected_fingerprint)


# ---------------------------------------------------------------------------
# Scenario 4: Complementary dual-track composition + secondary probe verification
# ---------------------------------------------------------------------------

class TestDualTrackComposition(unittest.TestCase):
    def test_disjoint_invariant_and_domain_compose_and_adopt_after_secondary_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td))

            def _probe_fn(req: HarnessProbeRequest) -> HarnessProbeResult:
                scores = {
                    "base": (0.76, 0.75, 0.74),
                    "invariant": (0.80, 0.84, 0.75),
                    "domain": (0.81, 0.76, 0.88),
                    "composed": (0.86, 0.85, 0.89),
                }
                comp, route, prosody = scores[req.arm_name]
                return HarnessProbeResult(
                    arm_name=req.arm_name,
                    harness_fingerprint=req.harness_fingerprint,
                    paired_seeds=req.paired_seeds,
                    behavior_metrics={
                        "composite_score": comp,
                        "route_accuracy": route,
                        "prosody_score": prosody,
                    },
                    acoustic_gate_report=_passing_acoustic_report() if req.arm_name != "base" else None,
                )

            probe = RecordingProbeAdapter(_probe_fn)
            dec = run_ppc_step(probe, flywheel_out_dir=fw_dir)

            self.assertEqual(dec.decision, DECISION_ADOPT_COMPOSED)
            self.assertTrue(dec.adopted)
            self.assertEqual(dec.selected_track, "composed")
            self.assertEqual([r.arm_name for r in probe.requests], ["base", "invariant", "domain", "composed"])
            # All 4 probes ran with identical paired seeds
            self.assertEqual({r.paired_seeds for r in probe.requests}, {PAIRED_LOCKED_EVAL_SEEDS})
            self.assertTrue(dec.composition_audit["attempted"])
            self.assertTrue(dec.composition_audit["composable"])
            self.assertTrue(dec.composition_audit["secondary_probe_passed"])
            # Both invariant and domain modifications exist in final snapshot
            self.assertIn("tool_router", dec.selected_patch)
            self.assertIn("pronunciation", dec.selected_patch)
            self.assertIn("clause_audio", dec.selected_patch)

    def test_composed_secondary_probe_regression_falls_back_to_best_single_track(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td))

            def _probe_fn(req: HarnessProbeRequest) -> HarnessProbeResult:
                if req.arm_name == "base":
                    return HarnessProbeResult(
                        arm_name="base",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        behavior_metrics={"composite_score": 0.76},
                    )
                if req.arm_name == "invariant":
                    return HarnessProbeResult(
                        arm_name="invariant",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        behavior_metrics={"composite_score": 0.80},
                        acoustic_gate_report=_passing_acoustic_report(),
                    )
                if req.arm_name == "domain":
                    return HarnessProbeResult(
                        arm_name="domain",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        behavior_metrics={"composite_score": 0.83},
                        acoustic_gate_report=_passing_acoustic_report(),
                    )
                # Composed fails DSP guardrail during secondary probe
                return HarnessProbeResult(
                    arm_name="composed",
                    harness_fingerprint=req.harness_fingerprint,
                    paired_seeds=req.paired_seeds,
                    behavior_metrics={"composite_score": 0.85},
                    acoustic_gate_report={
                        "passed": False,
                        "comparable": True,
                        "dsp_guardrails": {"passed": False, "failures": ["pause_cv spike on composed"]},
                        "thx02_verdict": {"status": "ok", "comparable": True, "passed": True, "reasons": []},
                    },
                )

            dec = run_ppc_step(RecordingProbeAdapter(_probe_fn), flywheel_out_dir=fw_dir)
            self.assertEqual(dec.decision, DECISION_ADOPT_DOMAIN)
            self.assertTrue(dec.composition_audit["attempted"])
            self.assertFalse(dec.composition_audit["secondary_probe_passed"])

    def test_conflicting_patches_skip_composition_and_pick_stronger_single(self) -> None:
        proposer = StaticHarnessProposer(
            invariant_patch={"clause_audio": {"comma_pause_ms": 130}},
            domain_patch={"clause_audio": {"comma_pause_ms": 160}},
        )
        comp = compose_harness_patches(
            {"clause_audio": {"comma_pause_ms": 130}},
            {"clause_audio": {"comma_pause_ms": 160}},
        )
        self.assertFalse(comp.composable)
        self.assertTrue(any("comma_pause_ms" in c for c in comp.conflicts))

        def _probe_fn(req: HarnessProbeRequest) -> HarnessProbeResult:
            val = {"base": 0.75, "invariant": 0.82, "domain": 0.79}[req.arm_name]
            return HarnessProbeResult(
                arm_name=req.arm_name,
                harness_fingerprint=req.harness_fingerprint,
                paired_seeds=req.paired_seeds,
                behavior_metrics={"composite_score": val},
                acoustic_gate_report=_passing_acoustic_report() if req.arm_name != "base" else None,
            )

        probe = RecordingProbeAdapter(_probe_fn)
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td))
            dec = run_ppc_step(probe, flywheel_out_dir=fw_dir, proposer=proposer)

        self.assertEqual(dec.decision, DECISION_ADOPT_INVARIANT)
        self.assertEqual([r.arm_name for r in probe.requests], ["base", "invariant", "domain"])
        self.assertTrue(dec.composition_audit["attempted"])
        self.assertFalse(dec.composition_audit["composable"])


# ---------------------------------------------------------------------------
# Scenario 5: Hard guardrail / DSP / THX-02 / metric regression auto-rejection
# ---------------------------------------------------------------------------

class TestRegressionAutoRejection(unittest.TestCase):
    def test_rejects_hard_guardrail_dsp_and_thx02_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td))

            def _probe_fn(req: HarnessProbeRequest) -> HarnessProbeResult:
                if req.arm_name == "base":
                    return HarnessProbeResult(
                        arm_name="base",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        behavior_metrics={"composite_score": 0.78, "negative_barge_in_rate": 0.05},
                    )
                if req.arm_name == "invariant":
                    # High composite score, but triggers hard guardrail violation
                    return HarnessProbeResult(
                        arm_name="invariant",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        behavior_metrics={"composite_score": 0.90, "negative_barge_in_rate": 0.04},
                        hard_guardrail_failures=("side_talk_win=0.05 > 0.02",),
                        acoustic_gate_report=_passing_acoustic_report(),
                    )
                # domain: high composite score, but fails THX-02 audio gate
                return HarnessProbeResult(
                    arm_name="domain",
                    harness_fingerprint=req.harness_fingerprint,
                    paired_seeds=req.paired_seeds,
                    behavior_metrics={"composite_score": 0.91, "negative_barge_in_rate": 0.04},
                    acoustic_gate_report={
                        "passed": False,
                        "comparable": True,
                        "dsp_guardrails": {"passed": True, "failures": []},
                        "thx02_verdict": {
                            "status": "ok",
                            "comparable": True,
                            "passed": False,
                            "reasons": ["THX-02 candidate win_rate 0.30 < 0.50"],
                        },
                    },
                )

            dec = run_ppc_step(RecordingProbeAdapter(_probe_fn), flywheel_out_dir=fw_dir)
            self.assertEqual(dec.decision, DECISION_KEEP_BASE)
            self.assertFalse(dec.adopted)
            self.assertFalse(dec.probe_comparisons["invariant"]["hard_guardrails_passed"])
            self.assertFalse(dec.probe_comparisons["domain"]["acoustic_gate_passed"])

    def test_rejects_secondary_lower_is_better_regression_and_non_comparable_thx02(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td))

            def _probe_fn(req: HarnessProbeRequest) -> HarnessProbeResult:
                if req.arm_name == "base":
                    return HarnessProbeResult(
                        arm_name="base",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        behavior_metrics={"composite_score": 0.78, "negative_barge_in_rate": 0.04},
                    )
                if req.arm_name == "invariant":
                    # Secondary lower-is-better metric regresses from 0.04 -> 0.12
                    return HarnessProbeResult(
                        arm_name="invariant",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        behavior_metrics={"composite_score": 0.86, "negative_barge_in_rate": 0.12},
                        acoustic_gate_report=_passing_acoustic_report(),
                    )
                # THX-02 unavailable -> comparable=False must block adoption
                return HarnessProbeResult(
                    arm_name="domain",
                    harness_fingerprint=req.harness_fingerprint,
                    paired_seeds=req.paired_seeds,
                    behavior_metrics={"composite_score": 0.86, "negative_barge_in_rate": 0.03},
                    acoustic_gate_report={
                        "passed": False,
                        "comparable": False,
                        "dsp_guardrails": {"passed": True, "failures": []},
                        "thx02_verdict": {
                            "status": "unavailable",
                            "comparable": False,
                            "passed": False,
                            "reasons": ["SystemOne offline"],
                        },
                    },
                )

            dec = run_ppc_step(RecordingProbeAdapter(_probe_fn), flywheel_out_dir=fw_dir)
            self.assertEqual(dec.decision, DECISION_KEEP_BASE)
            self.assertFalse(dec.probe_comparisons["invariant"]["zero_regression_passed"])
            self.assertFalse(dec.probe_comparisons["domain"]["comparable"])


# ---------------------------------------------------------------------------
# Scenario 6: Honest KEEP_BASE + evidence chain + CostBudget enforcement
# ---------------------------------------------------------------------------

class TestHonestKeepBaseAndCostBudget(unittest.TestCase):
    def test_honest_keep_base_on_no_significant_gain_preserves_full_step_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td))

            def _probe_fn(req: HarnessProbeRequest) -> HarnessProbeResult:
                # Sub-threshold gain (+0.004 < 0.010) on both candidates
                delta = 0.0 if req.arm_name == "base" else 0.004
                return HarnessProbeResult(
                    arm_name=req.arm_name,
                    harness_fingerprint=req.harness_fingerprint,
                    paired_seeds=req.paired_seeds,
                    behavior_metrics={"composite_score": 0.80 + delta},
                    acoustic_gate_report=_passing_acoustic_report() if req.arm_name != "base" else None,
                )

            dec = run_ppc_step(RecordingProbeAdapter(_probe_fn), flywheel_out_dir=fw_dir)
            self.assertEqual(dec.decision, DECISION_KEEP_BASE)
            self.assertFalse(dec.adopted)
            self.assertEqual(dec.selected_track, "base")
            self.assertEqual(dec.selected_fingerprint, dec.base_fingerprint)
            self.assertEqual(dec.selected_patch, {})
            self.assertEqual(dec.changed_paths, ())

            sr = dec.step_record
            self.assertEqual(sr["schema_version"], PPC_STEP_RECORD_SCHEMA_VERSION)
            self.assertEqual(sr["mode"], "harness-only")
            self.assertTrue(sr["weights_frozen"])
            self.assertEqual(sr["decision"], DECISION_KEEP_BASE)
            self.assertEqual(sr["selected_diff"], [])
            self.assertIn("invariant", sr["candidate_outcomes"]["probe_comparisons"])
            self.assertIn("domain", sr["candidate_outcomes"]["probe_comparisons"])
            self.assertGreaterEqual(len(sr["lessons"]), 2)

    def test_honest_keep_base_on_seed_mismatch_and_judge_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fw_dir = _make_flywheel_dir(Path(td))

            def _probe_fn(req: HarnessProbeRequest) -> HarnessProbeResult:
                if req.arm_name == "base":
                    return HarnessProbeResult(
                        arm_name="base",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=req.paired_seeds,
                        behavior_metrics={"composite_score": 0.78},
                        canary_metrics=_make_canary(composite=0.78, dominant_judge="auto/deepseek-v4.1-flash"),
                    )
                if req.arm_name == "invariant":
                    # Drifted seed -> non-comparable
                    return HarnessProbeResult(
                        arm_name="invariant",
                        harness_fingerprint=req.harness_fingerprint,
                        paired_seeds=(99999, 99998, 99997),
                        behavior_metrics={"composite_score": 0.92},
                        acoustic_gate_report=_passing_acoustic_report(),
                    )
                # Semantic judge drifted to low-tier backend -> non-comparable
                return HarnessProbeResult(
                    arm_name="domain",
                    harness_fingerprint=req.harness_fingerprint,
                    paired_seeds=req.paired_seeds,
                    behavior_metrics={"composite_score": 0.92},
                    canary_metrics=_make_canary(
                        composite=0.92,
                        dominant_judge="auto/hy4-flash-free",
                        comparable=False,
                    ),
                    acoustic_gate_report=_passing_acoustic_report(),
                )

            dec = run_ppc_step(RecordingProbeAdapter(_probe_fn), flywheel_out_dir=fw_dir)
            self.assertEqual(dec.decision, DECISION_KEEP_BASE)
            self.assertFalse(dec.probe_comparisons["invariant"]["comparable"])
            self.assertFalse(dec.probe_comparisons["domain"]["comparable"])

    def test_magpie_proposer_enforces_cost_budget_preflight_and_charge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fw_dir = _make_flywheel_dir(root / "fw")
            budget_path = root / "budget.json"
            calls_seen: List[int] = []

            def _fake_chat(messages: Sequence[Mapping[str, str]], **kwargs: Any) -> Dict[str, Any]:
                del messages, kwargs
                calls_seen.append(1)
                return {
                    "invariant": {
                        "rationale": "sharpen front direct criterion",
                        "target_signals": ["route_misclassification"],
                        "patch": {
                            "tool_router": {
                                "front_direct_criterion": "Simple greetings and short acknowledgements only."
                            }
                        },
                    },
                    "domain": {
                        "rationale": "add Rust pronunciation",
                        "target_signals": ["mixed_zh_en"],
                        "patch": {"pronunciation": {"entries": {"Rust": "拉斯特"}}},
                    },
                }

            # 1. Exhausted budget blocks BEFORE dispatching LLM call
            empty_ledger = CostBudgetLedger.load_or_create(budget_path, budget_calls=0, budget_tokens=0)
            proposer = MagpieHarnessProposer(_fake_chat, fallback_on_budget_exhausted=False)
            probe = RecordingProbeAdapter(
                lambda req: HarnessProbeResult(
                    arm_name=req.arm_name,
                    harness_fingerprint=req.harness_fingerprint,
                    paired_seeds=req.paired_seeds,
                    behavior_metrics={"composite_score": 0.90},
                )
            )
            dec_blocked = run_ppc_step(
                probe,
                flywheel_out_dir=fw_dir,
                proposer=proposer,
                cost_budget=empty_ledger,
            )
            self.assertEqual(len(calls_seen), 0, "exhausted CostBudget must block LLM before dispatch")
            self.assertEqual(dec_blocked.decision, DECISION_KEEP_BASE)
            self.assertTrue(dec_blocked.proposals_audit["budget_exhausted"])
            self.assertIsNotNone(dec_blocked.step_record["cost_budget"])

            # 2. Funded budget dispatches once, charges tokens/calls, and adopts winning patch
            funded_ledger = CostBudgetLedger.load_or_create(
                root / "funded_budget.json", budget_calls=2, budget_tokens=50_000
            )
            probe2 = RecordingProbeAdapter(
                lambda req: HarnessProbeResult(
                    arm_name=req.arm_name,
                    harness_fingerprint=req.harness_fingerprint,
                    paired_seeds=req.paired_seeds,
                    behavior_metrics={
                        "composite_score": {
                            "base": 0.78,
                            "invariant": 0.83,
                            "domain": 0.84,
                            "composed": 0.88,
                        }[req.arm_name]
                    },
                    acoustic_gate_report=_passing_acoustic_report() if req.arm_name != "base" else None,
                )
            )
            engine = HarnessPpcEngine(probe2, proposer=proposer, config=HarnessPpcConfig())
            dec_ok = engine.run(flywheel_out_dir=fw_dir, cost_budget=funded_ledger)
            self.assertEqual(len(calls_seen), 1)
            self.assertEqual(dec_ok.decision, DECISION_ADOPT_COMPOSED)
            self.assertEqual(funded_ledger.budget.spent_calls, 1)
            self.assertGreater(funded_ledger.budget.spent_tokens, 0)
            self.assertEqual(dec_ok.step_record["cost_budget"]["spent_calls"], 1)


if __name__ == "__main__":
    unittest.main()
