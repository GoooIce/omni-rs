#!/usr/bin/env python3
"""Unit & integration tests for the evidence-gated Harnessing Experience Store & single-source banned topics (#151).

Strictly zero-GPU, zero-network, zero-subprocess; passes in both bare stdlib Python 3.11
and numpy-enabled Python environments.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any, Dict

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from harness_ppc import (
    DeterministicRuleHarnessProposer,
    MagpieHarnessProposer,
    PainPointDigest,
    default_execution_harness_snapshot,
)
from harnessing_experience import (
    ATTR_CONFOUNDED,
    ATTR_HELPED,
    ATTR_HURT,
    ATTR_NO_OBSERVED_EFFECT,
    HarnessingExperienceEntry,
    HarnessingExperienceStore,
    OUTCOME_NO_ENTRY,
    OUTCOME_RECORDED,
    compute_patch_signature,
    reflect_round_attribution,
)
from pareto_decision import PAIRED_LOCKED_EVAL_SEEDS
from rsi_ledger import (
    BANNED_BLIND_TOPICS,
    LeakageError,
    append_ledger_entry,
    init_round0_champion,
    render_banned_blind_topics_prompt,
    summarize_past_pitfalls,
)
from run_rsi_loop import HARNESS_REPLAY_FORMAT, RsiLoopAdapters, run_single_round
from test_acoustic_gate import _synth_clean_multiclause, _write_wav
from test_run_rsi_loop import _DummyClient, _make_blind_metrics, _make_canary_report, _ok_thx02_transport


def _make_sample_digest() -> PainPointDigest:
    return PainPointDigest(
        source_dir="/tmp/fake_flywheel",
        turns_assembled=4,
        preference_counts={"pacing": 2, "tone": 1, "pronunciation": 1, "conciseness": 0},
        preference_samples={
            "pacing": ({"user_text": "语速慢一点", "matched_phrase": "语速慢一点"},),
            "tone": ({"user_text": "自然一点", "matched_phrase": "自然一点"},),
            "pronunciation": ({"user_text": "刚才读错了，把 CUDA 读成库达", "matched_phrase": "读错了"},),
            "conciseness": (),
        },
        prosody_tag_counts={},
        mixed_en_token_counts={},
        prosody_metric_stats={},
        feedback_counts={"explicit_micro_feedback": 3},
        route_distribution={"front_direct": 2, "escalate_foreground": 2},
        route_misclassification_count=0,
        route_suspect_samples=(),
        simulation_failure_clusters=(),
        failure_kind_counts={},
        leakage_blocked_count=0,
        leakage_blocked_records=(),
        total_signal_count=4,
        digest_fingerprint="abcdef1234567890" * 4,
    )


class TestHarnessingExperienceStore(unittest.TestCase):
    def test_four_attributions_and_strict_no_entry_evidence_gate(self) -> None:
        # Harness-only round containing:
        #   - `invariant`: isolated clean gain (+0.05) -> helped (RECORDED)
        #   - `domain`: isolated guardrail regression -> hurt (RECORDED)
        #   - `composed`: multi-track merge -> confounded (NO_ENTRY)
        round_report = {
            "round_id": 1,
            "mode": "harness-only",
            "ppc_step_record": {
                "paired_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
                "pain_signals": {
                    "preference_counts": {"tone": 1, "pacing": 1},
                    "prosody_tag_counts": {},
                    "feedback_counts": {},
                    "route_misclassification_count": 0,
                    "failure_kind_counts": {},
                },
                "candidate_outcomes": {
                    "accepted_proposals": [
                        {
                            "track": "invariant",
                            "target_signals": ["preference:tone(1)"],
                            "changed_paths": ["dialogue.qa_system_prompt"],
                        },
                        {
                            "track": "domain",
                            "target_signals": ["preference:pacing_slower(1)"],
                            "changed_paths": ["clause_audio.comma_pause_ms", "clause_audio.sentence_pause_ms"],
                        },
                    ],
                    "probe_comparisons": {
                        "invariant": {
                            "passed": True,
                            "comparable": True,
                            "hard_guardrails_passed": True,
                            "zero_regression_passed": True,
                            "acoustic_gate_passed": True,
                            "primary_delta": 0.05,
                            "reasons": ["strict improvement verified"],
                        },
                        "domain": {
                            "passed": False,
                            "comparable": True,
                            "hard_guardrails_passed": False,
                            "zero_regression_passed": True,
                            "acoustic_gate_passed": True,
                            "primary_delta": -0.02,
                            "reasons": ["replay_harness_violation[overlong_clause]"],
                        },
                        "composed": {
                            "passed": True,
                            "comparable": True,
                            "hard_guardrails_passed": True,
                            "zero_regression_passed": True,
                            "acoustic_gate_passed": True,
                            "primary_delta": 0.06,
                            "reasons": ["merged tracks"],
                        },
                    },
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            store = HarnessingExperienceStore(Path(td))
            summary = store.reflect_and_record(round_report)
            by_arm = {it.arm_name: it for it in summary.items}
            self.assertEqual(by_arm["invariant"].attribution, ATTR_HELPED)
            self.assertEqual(by_arm["invariant"].outcome, OUTCOME_RECORDED)
            self.assertEqual(by_arm["domain"].attribution, ATTR_HURT)
            self.assertEqual(by_arm["domain"].outcome, OUTCOME_RECORDED)
            self.assertEqual(by_arm["composed"].attribution, ATTR_CONFOUNDED)
            self.assertEqual(by_arm["composed"].outcome, OUTCOME_NO_ENTRY)
            self.assertEqual(summary.recorded_count, 2)
            self.assertEqual(summary.no_entry_count, 1)

            # Verify no_observed_effect attribution on clean flat paired run
            flat_report = {
                "round_id": 2,
                "mode": "harness-only",
                "ppc_step_record": {
                    "paired_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
                    "pain_signals": {"preference_counts": {"conciseness": 1}},
                    "candidate_outcomes": {
                        "accepted_proposals": [
                            {
                                "track": "invariant",
                                "target_signals": ["preference:conciseness(1)"],
                                "changed_paths": ["model_escalation.post_barge_in_directive"],
                            }
                        ],
                        "probe_comparisons": {
                            "invariant": {
                                "passed": False,
                                "comparable": True,
                                "hard_guardrails_passed": True,
                                "zero_regression_passed": True,
                                "acoustic_gate_passed": True,
                                "primary_delta": 0.002,
                                "reasons": ["no strict gain"],
                            }
                        },
                    },
                },
            }
            flat_summary = store.reflect_and_record(flat_report)
            self.assertEqual(flat_summary.items[0].attribution, ATTR_NO_OBSERVED_EFFECT)
            self.assertEqual(flat_summary.items[0].outcome, OUTCOME_RECORDED)
            self.assertEqual(len(store.read_all()), 3)

    def test_confounded_multivariable_and_non_comparable_force_no_entry(self) -> None:
        # Case A: Single harness patch mutating 3 independent policy groups -> confounded NO_ENTRY
        multi_group_report = {
            "round_id": 3,
            "mode": "harness-only",
            "ppc_step_record": {
                "paired_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
                "pain_signals": {},
                "candidate_outcomes": {
                    "accepted_proposals": [
                        {
                            "track": "invariant",
                            "target_signals": ["preference:tone(1)"],
                            "changed_paths": [
                                "dialogue.qa_system_prompt",
                                "model_escalation.system_prompt",
                                "tool_router.front_direct_criterion",
                            ],
                        }
                    ],
                    "probe_comparisons": {
                        "invariant": {
                            "passed": True,
                            "comparable": True,
                            "hard_guardrails_passed": True,
                            "zero_regression_passed": True,
                            "acoustic_gate_passed": True,
                            "primary_delta": 0.04,
                            "reasons": ["gain"],
                        }
                    },
                },
            },
        }
        # Case B: Non-comparable probe (THX-02 unavailable / judge drift) -> confounded NO_ENTRY
        non_comp_report = {
            "round_id": 4,
            "mode": "harness-only",
            "ppc_step_record": {
                "paired_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
                "pain_signals": {},
                "candidate_outcomes": {
                    "accepted_proposals": [
                        {
                            "track": "domain",
                            "target_signals": ["pronunciation_entries(1)"],
                            "changed_paths": ["pronunciation.CUDA"],
                        }
                    ],
                    "probe_comparisons": {
                        "domain": {
                            "passed": False,
                            "comparable": False,
                            "acoustic_gate": {"thx02_comparable": False},
                            "primary_delta": 0.0,
                            "reasons": ["thx02 unavailable"],
                        }
                    },
                },
            },
        }
        # Case C: Weight-track `full` mode mutating backbone + gates together -> confounded NO_ENTRY
        full_weight_report = {
            "round_id": 5,
            "mode": "full",
            "decision": "ROLLED_BACK",
            "phases_triggered": ["phase_a", "phase_b", "phase_c"],
            "paired_eval_seeds": {"rotating_canary_seeds": [1, 2, 3]},
            "verdict_details": {
                "judge_comparable": True,
                "acoustic_gate_comparable": True,
                "hard_guardrails_passed": False,
                "scores": {"delta_canary_composite": -0.04, "delta_blind_composite": -0.02},
            },
            "acoustic_gate": {"comparable": True, "passed": False},
        }
        # Case D: Isolated `gates-only` promotion -> helped (RECORDED)
        gates_only_report = {
            "round_id": 6,
            "mode": "gates-only",
            "decision": "PROMOTED",
            "phases_triggered": ["phase_c"],
            "failure_clusters": [{"cluster_id": "mid_narrative_early_onset"}],
            "paired_eval_seeds": {"rotating_canary_seeds": [1, 2, 3]},
            "verdict_details": {
                "judge_comparable": True,
                "acoustic_gate_comparable": True,
                "hard_guardrails_passed": True,
                "zero_regression_passed": True,
                "historical_regression_passed": True,
                "acoustic_gate_passed": True,
                "scores": {
                    "delta_canary_composite": 0.03,
                    "delta_blind_composite": 0.01,
                    "delta_canary_timing": 0.05,
                },
            },
            "acoustic_gate": {"comparable": True, "passed": True},
        }

        with tempfile.TemporaryDirectory() as td:
            store = HarnessingExperienceStore(Path(td))
            for rep in (multi_group_report, non_comp_report, full_weight_report):
                s = store.reflect_and_record(rep)
                self.assertEqual(s.recorded_count, 0)
                self.assertGreaterEqual(s.no_entry_count, 1)
                self.assertTrue(all(it.outcome == OUTCOME_NO_ENTRY and it.attribution == ATTR_CONFOUNDED for it in s.items))
            self.assertEqual(store.read_all(), [])

            # Direct append of confounded entry MUST raise ValueError
            conf_entry = HarnessingExperienceEntry(
                entry_id="bad_conf",
                timestamp_utc="2026-12-29T00:00:00Z",
                round_id=9,
                mode="full",
                track="full",
                attribution=ATTR_CONFOUNDED,
                confidence="low",
                cues=(),
                failure_clusters=(),
                changed_paths=(),
                policy_groups=(),
                primary_delta=0.0,
                evidence_summary="speculation",
                recommended_action="guess",
            )
            with self.assertRaises(ValueError):
                store.append(conf_entry)

            # Isolated gates-only round IS recorded cleanly
            s_ok = store.reflect_and_record(gates_only_report)
            self.assertEqual(s_ok.recorded_count, 1)
            self.assertEqual(s_ok.items[0].attribution, ATTR_HELPED)
            self.assertEqual(len(store.read_all()), 1)

    def test_zero_leakage_blocks_blind_benchmarks_from_entering_experience_store(self) -> None:
        leaked_samples = [
            "成都飞深圳早班机不要走天府",
            "关于老一辈结婚观念和火锅料",
            "明天上午九点半在会议室开会，请大家提前把项目进度整理好。",
            "voice=Wise_Woman caused drift",
            "test_E04 sample failed",
        ]
        with tempfile.TemporaryDirectory() as td:
            store = HarnessingExperienceStore(Path(td))
            for idx, bad_text in enumerate(leaked_samples):
                entry = HarnessingExperienceEntry(
                    entry_id=f"leak_{idx}",
                    timestamp_utc="2026-12-29T00:00:00Z",
                    round_id=1,
                    mode="harness-only",
                    track="domain",
                    attribution=ATTR_HURT,
                    confidence="high",
                    cues=("preference:tone",),
                    failure_clusters=("tone_drift",),
                    changed_paths=("dialogue.qa_system_prompt",),
                    policy_groups=("dialogue",),
                    primary_delta=-0.03,
                    evidence_summary=bad_text,
                    recommended_action="avoid",
                    avoid_paths=("dialogue.qa_system_prompt",),
                    patch_signature=compute_patch_signature(["dialogue.qa_system_prompt"], "domain"),
                )
                with self.assertRaises(LeakageError, msg=f"Failed to block leakage: {bad_text}"):
                    store.append(entry)
            self.assertEqual(store.read_all(), [])

    def test_experience_retrieval_prunes_harmful_paths_in_proposer_and_guides_llm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = HarnessingExperienceStore(Path(td))
            store.append(
                HarnessingExperienceEntry(
                    entry_id="hurt_pacing_r1",
                    timestamp_utc="2026-12-29T00:00:00Z",
                    round_id=1,
                    mode="harness-only",
                    track="domain",
                    attribution=ATTR_HURT,
                    confidence="high",
                    cues=("preference:pacing", "preference:pacing_slower"),
                    failure_clusters=(),
                    changed_paths=("clause_audio.comma_pause_ms", "clause_audio.sentence_pause_ms"),
                    policy_groups=("clause_audio",),
                    primary_delta=-0.04,
                    evidence_summary="widening comma/sentence pause hurt prosody pause_cv",
                    recommended_action="Do not widen clause_audio comma/sentence pauses on pacing cues.",
                    avoid_paths=("clause_audio.comma_pause_ms", "clause_audio.sentence_pause_ms"),
                    patch_signature=compute_patch_signature(
                        ["clause_audio.comma_pause_ms", "clause_audio.sentence_pause_ms"], "domain"
                    ),
                )
            )
            store.append(
                HarnessingExperienceEntry(
                    entry_id="helped_pron_r1",
                    timestamp_utc="2026-12-29T00:01:00Z",
                    round_id=1,
                    mode="harness-only",
                    track="domain",
                    attribution=ATTR_HELPED,
                    confidence="high",
                    cues=("pronunciation_entries", "preference:pronunciation"),
                    failure_clusters=(),
                    changed_paths=("pronunciation.CUDA",),
                    policy_groups=("pronunciation",),
                    primary_delta=0.05,
                    evidence_summary="explicit pronunciation entry reduced CER",
                    recommended_action="Keep explicit user pronunciation mappings.",
                    avoid_paths=(),
                    patch_signature=compute_patch_signature(["pronunciation.CUDA"], "domain"),
                )
            )

            guidance = store.retrieve(cues=["preference:pacing", "pronunciation_entries"])
            self.assertEqual(len(guidance.avoid_lessons), 1)
            self.assertEqual(len(guidance.helpful_lessons), 1)
            self.assertIn("clause_audio.comma_pause_ms", guidance.avoid_paths)
            self.assertIn("历史已验证有效经验", guidance.prompt_guidance)
            self.assertIn("历史已验证负向禁区", guidance.prompt_guidance)

            # DeterministicRuleHarnessProposer MUST prune proven-harmful clause_audio pauses
            # while keeping healthy pronunciation entries intact!
            digest = _make_sample_digest()
            base_snap = default_execution_harness_snapshot()
            det = DeterministicRuleHarnessProposer()
            batch_no_exp = det.propose(digest, base_snap)
            assert batch_no_exp.domain is not None
            self.assertIn("clause_audio", batch_no_exp.domain.patch)
            self.assertIn("pronunciation", batch_no_exp.domain.patch)

            batch_with_exp = det.propose(digest, base_snap, experience_guidance=guidance)
            assert batch_with_exp.domain is not None
            self.assertNotIn("clause_audio", batch_with_exp.domain.patch)
            self.assertIn("pronunciation", batch_with_exp.domain.patch)
            self.assertTrue(any("experience_avoid_pruned" in n for n in batch_with_exp.notes))

            # MagpieHarnessProposer MUST inject prompt_guidance into user prompt
            captured_messages: list[Any] = []

            def fake_llm(messages, **kwargs):
                captured_messages.extend(messages)
                return {"invariant": None, "domain": None}

            llm_prop = MagpieHarnessProposer(fake_llm)
            llm_prop.propose(digest, base_snap, experience_guidance=guidance)
            self.assertEqual(len(captured_messages), 2)
            self.assertIn("跨轮次 Harnessing 经验库检索结果", captured_messages[1]["content"])
            self.assertIn("历史已验证负向禁区", captured_messages[1]["content"])

    def test_cross_round_harness_only_learns_from_round1_violation_and_avoids_in_round2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rsi_root = root / "rsi_engine"
            r0_merged = root / "r0_merged"
            r0_merged.mkdir(parents=True)
            (r0_merged / "model.safetensors").write_bytes(b"WEIGHTS" * 16)
            r0_gates = root / "r0_gates.safetensors"
            r0_gates.write_bytes(b"GATES")
            r0_ckpt = root / "r0_ckpt"
            r0_ckpt.mkdir(parents=True)
            champ_wav_dir = rsi_root / "rounds" / "round_00_baseline" / "eval_e01_e10" / "pred_wavs"
            clean_pcm = _synth_clean_multiclause(sr=16000)
            for i in range(2):
                _write_wav(champ_wav_dir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)
            init_round0_champion(
                _make_blind_metrics(samples_dir=champ_wav_dir),
                rsi_root=rsi_root,
                merged_model_dir=r0_merged,
                gates_path=r0_gates,
                ckpt_dir=r0_ckpt,
            )

            fw_dir = root / "flywheel"
            fw_dir.mkdir(parents=True)
            events = [
                {
                    "ts_utc": "2026-12-29T10:00:00.000Z",
                    "ws_epoch": 1,
                    "event": "user_asr",
                    "data": {"turn_id": 1, "turn_epoch": 1, "text": "说话太正式了，自然一点，语速慢一点。", "audio_ms": 2000},
                },
                {
                    "ts_utc": "2026-12-29T10:00:02.000Z",
                    "ws_epoch": 1,
                    "event": "clause_emit",
                    "data": {"turn_id": 1, "turn_epoch": 1, "text": "好的，我会用自然轻松的口语回答。"},
                },
                {
                    "ts_utc": "2026-12-29T10:00:03.000Z",
                    "ws_epoch": 1,
                    "event": "speak_done",
                    "data": {"turn_id": 1, "turn_epoch": 1, "response_source": "front_direct"},
                },
            ]
            (fw_dir / "events.jsonl").write_text(
                "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8"
            )

            def fake_replay(replay_input, cand_path, *, base_harness_path=None, out_path=None):
                is_inv = Path(cand_path).name.startswith("invariant_")
                viols = (
                    [{"ws_epoch": 1, "turn_id": 1, "kind": "overlong_clause", "detail": "len=58"}]
                    if is_inv
                    else []
                )
                return {
                    "format": HARNESS_REPLAY_FORMAT,
                    "version": 1,
                    "input_path": str(replay_input),
                    "events_loaded": 3,
                    "turns_replayed": 1,
                    "base_harness": {"name": "base", "schema_version": 1, "fingerprint": "0" * 64},
                    "candidate_harness": {"name": "cand", "schema_version": 1, "fingerprint": "1" * 64},
                    "summary": {
                        "zero_diff_turns": 0,
                        "divergent_turns": 1,
                        "escalation_prompt_changed_turns": 1,
                        "violation_count": len(viols),
                        "violations_by_kind": {},
                    },
                    "violations": viols,
                    "turns": [],
                }

            def fake_e01(model_dir, gates_path, out_dir, **kwargs):
                wdir = Path(out_dir) / "pred_wavs"
                for i in range(2):
                    _write_wav(wdir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)
                return {"metrics": _make_blind_metrics(samples_dir=wdir)["e01_e10"]}

            def fake_canary(model_dir, gates_path, canary_meta, out_dir, **kwargs):
                return _make_canary_report(Path(out_dir), tuple(kwargs["eval_seeds"]), composite_canary=0.76)

            adapters = RsiLoopAdapters(
                build_canary=lambda d, **kw: {"dataset_dir": str(d), "test_jsonl": str(d / "test.jsonl"), "canary_norm_texts": []},
                eval_e01=fake_e01,
                eval_canary=fake_canary,
                replay_harness=fake_replay,
                thx02_transport=_ok_thx02_transport,
                check_disk_space_fn=lambda **kw: 100.0,
            )

            # Round 1: invariant hits Stage-1 violation -> experience store records `hurt` with avoid_paths
            r1 = run_single_round(
                1,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="harness-only",
                flywheel_dir=fw_dir,
                adapters=adapters,
            )
            self.assertGreaterEqual(r1["experience_reflection"]["recorded_count"], 1)
            store = HarnessingExperienceStore(rsi_root)
            hurt_entries = [e for e in store.read_all() if e.attribution == ATTR_HURT]
            self.assertEqual(len(hurt_entries), 1)
            self.assertIn("dialogue.qa_system_prompt", hurt_entries[0].avoid_paths)

            # Round 2: experience retrieval feeds avoid_paths back to Propose, pruning invariant!
            r2 = run_single_round(
                2,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="harness-only",
                flywheel_dir=fw_dir,
                adapters=adapters,
            )
            self.assertIn("dialogue.qa_system_prompt", r2["experience_retrieval"]["avoid_paths"])
            accepted_tracks_r2 = [p["track"] for p in r2["proposals_audit"]["accepted"]]
            self.assertNotIn("invariant", accepted_tracks_r2)

    def test_dead_field_removed_from_summarize_past_pitfalls_and_lr_scale_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            append_ledger_entry(
                {"round_id": 1, "mode": "full", "decision": "ROLLED_BACK", "decision_reasons": ["align_cer regressed"]},
                root,
            )
            pit = summarize_past_pitfalls(root)
            self.assertNotIn("recent_rollback_reasons", pit)
            self.assertEqual(pit["rollbacks"], 1)
            self.assertEqual(pit["backbone_instability_rollbacks"], 1)
            self.assertAlmostEqual(pit["recommended_lr_scale"], 0.7, places=4)

    def test_single_source_banned_blind_topics_consistency_and_no_hardcoded_copies(self) -> None:
        rendered = render_banned_blind_topics_prompt()
        self.assertTrue(rendered.startswith("绝对禁止涉及："))
        self.assertTrue(rendered.endswith("。"))
        for topic in BANNED_BLIND_TOPICS:
            self.assertIn(topic, rendered)
        # Key blind sets E01-E10, H01-H03, TTS01-05 must all be represented
        for must_have in ("成都飞深圳", "双流", "天府", "耶加雪菲", "结婚观念", "火锅料", "会议室", "牛肉面", "图书馆", "鞋柜"):
            self.assertIn(must_have, BANNED_BLIND_TOPICS)

        # Verify zero remaining hand-copied banned topic lists in targeted_synthesizer.py & user_simulator.py
        ts_src = (RSI_DIR / "targeted_synthesizer.py").read_text(encoding="utf-8")
        us_src = (RSI_DIR / "user_simulator.py").read_text(encoding="utf-8")
        self.assertIn("render_banned_blind_topics_prompt", ts_src)
        self.assertIn("render_banned_blind_topics_prompt", us_src)
        self.assertNotIn("成都飞深圳/双流/天府", ts_src)
        self.assertNotIn("绝不涉及机票/双流/天府", us_src)


if __name__ == "__main__":
    unittest.main()
