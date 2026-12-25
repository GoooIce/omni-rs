#!/usr/bin/env python3
"""Unit tests for the omni-rs full-duplex RSI engine.

Covers:
  1. Zero-leakage hard assertions (`assert_zero_leakage`) against E01-E10, H01-H03, TTS01-05, OOD voices, sessions.
  2. Zero-Regression Pareto promotion/rollback rules (`evaluate_pareto_promotion`).
  3. Champion registry, append-only ledger, pitfall LR scaling, and candidate weight disk reclamation.
  4. 4-axis timing scorer, failure clustering, and automatic A->B->C phase routing.
  5. Anti-forgetting replay mixing weight invariants (30-40% RSI, >= 20% ASR, >= 15% text_qa).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from multi_axis_judge import build_failure_clusters, detect_repetition_loop, score_axis1_episode
from promotion_gate import evaluate_pareto_promotion
from rsi_ledger import (
    READONLY_V14C_MERGED,
    RSI_PHASE_A_POOL_WEIGHTS,
    LeakageError,
    append_ledger_entry,
    assert_zero_leakage,
    cleanup_merged_model_weights,
    enforce_weight_budget,
    init_round0_champion,
    is_readonly_baseline_path,
    load_champion,
    read_ledger,
    summarize_past_pitfalls,
)
try:
    from targeted_synthesizer import FALLBACK_MULTI_CONSTRAINT_QA_PAIRS, is_clean_teacher_spoken_reply
    from user_simulator import FALLBACK_SCENARIO_BANK
    HAS_ML_DEPS = True
except ImportError:
    FALLBACK_MULTI_CONSTRAINT_QA_PAIRS = []
    FALLBACK_SCENARIO_BANK = {}
    is_clean_teacher_spoken_reply = None
    HAS_ML_DEPS = False


class TestZeroLeakageGuard(unittest.TestCase):
    @unittest.skipUnless(HAS_ML_DEPS, "Requires numpy/torch ML environment")
    def test_clean_fallback_banks_pass_zero_leakage(self) -> None:
        all_scenarios = [item for items in FALLBACK_SCENARIO_BANK.values() for item in items]
        res1 = assert_zero_leakage(all_scenarios, context="test_sim_bank", allow_val_voices=False)
        self.assertTrue(res1["passed"])

        qa_items = [{"user_text": u, "assistant_text": a} for u, a in FALLBACK_MULTI_CONSTRAINT_QA_PAIRS]
        res2 = assert_zero_leakage(qa_items, context="test_qa_bank", allow_val_voices=False)
        self.assertTrue(res2["passed"])
        for u, a in FALLBACK_MULTI_CONSTRAINT_QA_PAIRS:
            self.assertTrue(is_clean_teacher_spoken_reply(a, u), f"Fallback reply failed clean check: {a}")

    def test_rejects_ood_voices_and_val_voices(self) -> None:
        with self.assertRaises(LeakageError):
            assert_zero_leakage([{"user_voice": "Wise_Woman", "user_text": "今天天气怎么样"}], context="t1")
        with self.assertRaises(LeakageError):
            assert_zero_leakage([{"user_voice": "minimax_Friendly_Person", "user_text": "你好"}], context="t2")
        with self.assertRaises(LeakageError):
            assert_zero_leakage(
                [{"user_voice": "male-qn-daxuesheng", "user_text": "你好"}],
                context="t3",
                allow_val_voices=False,
            )
        # Val voices allowed for rotating canary ONLY
        res = assert_zero_leakage(
            [{"user_voice": "male-qn-daxuesheng", "user_text": "周末去郊区爬山带什么水杯好"}],
            context="t3_canary",
            allow_val_voices=True,
        )
        self.assertTrue(res["passed"])

    def test_rejects_locked_blind_substrings_and_exact_texts(self) -> None:
        bad_samples = [
            {"user_text": "帮我看看下周二成都飞深圳的早班机，尽量别去天府"},
            {"user_text": "冲锋衣脏了能不能直接扔洗衣机甩干？"},
            {"user_text": "手冲壶冲耶加雪菲为什么尾段发涩？"},
            {"user_text": "明天上午九点半在会议室开会，请大家提前把项目进度整理好。"},
            {"user_text": "家里买了火锅料想晚上煮点辣的"},
            {"episode_id": "test_E05_side_talk", "user_text": "你好"},
            {"speaker_id": "magichub_G0019_001", "user_text": "你好"},
            {"audio_in_wav": "artifacts/lfm3_duplex/minimax_batch1_eval_e01_e10/wavs/e01.wav"},
        ]
        for s in bad_samples:
            with self.assertRaises(LeakageError, msg=f"Failed to block leakage: {s}"):
                assert_zero_leakage([s], context="t_bad")

    def test_rejects_extra_forbidden_canary_overlap(self) -> None:
        canary_text = "我想在卧室放一台安静的加湿器预算三百以内"
        with self.assertRaises(LeakageError):
            assert_zero_leakage(
                [{"user_text": "我想在卧室放一台安静的加湿器，预算三百以内推荐哪个"}],
                context="t_canary_overlap",
                extra_forbidden_norms={canary_text},
            )


class TestParetoPromotionGate(unittest.TestCase):
    def _base_blind(self) -> dict:
        return {
            "e01_e10": {
                "guardrail_pass": True,
                "voiced_active": 7,
                "voiced_total": 7,
                "silence_f1": 0.9044,
                "idle_wait_false_speak_rate": 0.0,
                "side_talk_win_false_speak_rate": 0.0,
                "e05_legit_asst_recall": 0.467,
                "bc_span_hits": 3,
                "bc_span_total": 4,
                "bc_overtalk": 0,
                "barge_in_yield_ms_p95": 160.0,
                "align_cer_mean": 0.3334,
                "rtf_p95": 0.254,
            },
            "aux": {
                "text_qa_passed": 7,
                "text_qa_total": 7,
                "e09_asr_cer": 0.1875,
                "human3_asr_cer_mean": 0.3638,
                "all10_align_cer": 0.2579,
                "tts5_align_cer": 0.1828,
                "gibberish_count": 0,
                "ood7_rule_on_topic": 6,
                "human3_rule_on_topic": 3,
            },
        }

    def _base_canary(self) -> dict:
        return {
            "timing_score": 0.85,
            "semantic_score": 0.62,
            "align_cer_mean": 0.30,
            "composite_canary": 0.7205,
        }

    def test_promotes_on_clean_pareto_gain(self) -> None:
        ch_b = self._base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ca_b["e01_e10"]["align_cer_mean"] = 0.3100
        ca_b["aux"]["all10_align_cer"] = 0.2400

        ch_c = self._base_canary()
        ca_c = dict(ch_c, semantic_score=0.78, composite_canary=0.7900)

        v = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c)
        self.assertEqual(v["decision"], "PROMOTED")
        self.assertTrue(v["hard_guardrails_passed"])
        self.assertTrue(v["zero_regression_passed"])
        self.assertTrue(v["strict_improvement_passed"])

    def test_rolls_back_on_hard_guardrail_violation(self) -> None:
        ch_b = self._base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ca_b["aux"]["text_qa_passed"] = 6  # violated 7/7
        ch_c = self._base_canary()
        ca_c = dict(ch_c, composite_canary=0.85)

        v = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c)
        self.assertEqual(v["decision"], "ROLLED_BACK")
        self.assertFalse(v["hard_guardrails_passed"])

    def test_rolls_back_on_align_cer_regression(self) -> None:
        ch_b = self._base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ca_b["aux"]["all10_align_cer"] = 0.2950  # > 0.2579 + 0.02
        ch_c = self._base_canary()
        ca_c = dict(ch_c, composite_canary=0.80)

        v = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c)
        self.assertEqual(v["decision"], "ROLLED_BACK")
        self.assertFalse(v["zero_regression_passed"])

    def test_rolls_back_when_no_strict_improvement(self) -> None:
        ch_b = self._base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ch_c = self._base_canary()
        ca_c = dict(ch_c, composite_canary=0.7240)  # +0.0035 < 0.010 threshold

        v = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c)
        self.assertEqual(v["decision"], "ROLLED_BACK")
        self.assertFalse(v["strict_improvement_passed"])


class TestLedgerAndWeightCleanup(unittest.TestCase):
    def test_ledger_roundtrip_and_weight_budget_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "rsi_engine"
            champ = init_round0_champion(
                {"e01_e10": {"silence_f1": 0.9044}, "aux": {"text_qa_passed": 7}},
                rsi_root=root,
            )
            self.assertEqual(champ["round_id"], 0)
            loaded = load_champion(root)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["label"], "Round0_V14c_P1aV2_PostProj")

            # Simulate rolled-back candidate merged weight file and confirm deletion
            cand_dir = root / "rounds" / "round_01" / "candidate_merged_model"
            cand_dir.mkdir(parents=True, exist_ok=True)
            fake_w = cand_dir / "model.safetensors"
            fake_w.write_bytes(b"0" * 4096)
            self.assertTrue(fake_w.is_file())

            info = cleanup_merged_model_weights(cand_dir)
            self.assertTrue(info["deleted"])
            self.assertFalse(fake_w.is_file())

            # Read-only baseline protection MUST refuse deletion
            self.assertTrue(is_readonly_baseline_path(READONLY_V14C_MERGED))
            ro_info = cleanup_merged_model_weights(READONLY_V14C_MERGED)
            self.assertFalse(ro_info["deleted"])
            self.assertEqual(ro_info["reason"], "protected_readonly_baseline")

            # Enforce weight budget keeps champion + deletes stale candidate
            stale_dir = root / "rounds" / "round_02" / "candidate_merged_model"
            stale_dir.mkdir(parents=True, exist_ok=True)
            (stale_dir / "model.safetensors").write_bytes(b"1" * 2048)
            sweep = enforce_weight_budget(root, keep_model_dirs=[])
            self.assertEqual(len(sweep["deleted_merged_weights"]), 1)
            self.assertFalse((stale_dir / "model.safetensors").exists())

            # Append rollback entry and verify pitfall summary lowers LR scale
            append_ledger_entry({"round_id": 1, "decision": "ROLLED_BACK", "decision_reasons": ["align_cer regressed"]}, root)
            rows = read_ledger(root)
            self.assertEqual(len(rows), 2)
            pit = summarize_past_pitfalls(root)
            self.assertEqual(pit["rollbacks"], 1)
            self.assertLess(pit["recommended_lr_scale"], 1.0)


class TestJudgeAndReplayContract(unittest.TestCase):
    def test_replay_mix_invariants(self) -> None:
        self.assertAlmostEqual(sum(RSI_PHASE_A_POOL_WEIGHTS.values()), 1.0, places=6)
        rsi_share = sum(v for k, v in RSI_PHASE_A_POOL_WEIGHTS.items() if k.startswith("rsi_"))
        asr_share = sum(v for k, v in RSI_PHASE_A_POOL_WEIGHTS.items() if "asr" in k)
        tqa_share = sum(v for k, v in RSI_PHASE_A_POOL_WEIGHTS.items() if "text_qa" in k)
        self.assertGreaterEqual(rsi_share, 0.30)
        self.assertLessEqual(rsi_share, 0.40)
        self.assertGreaterEqual(asr_share, 0.20)
        self.assertGreaterEqual(tqa_share, 0.15)

    def test_repetition_detector_and_axis1_hesitation(self) -> None:
        self.assertTrue(detect_repetition_loop("提前预订酒店房间提前预订酒店房间提前预订酒店房间"))
        self.assertFalse(detect_repetition_loop("建议选择静音带定时功能的二十升除湿机，夜间开睡眠档更安静。"))

        ep_hes = {
            "family": "hesitation_false_pause",
            "n_chunks": 30,
            "hesitation_pause_chunks": [10, 11, 12, 13],
            "expected_speak_after_chunk": 20,
            "ttfas_ms": [120.0],
            "rtf_p95": 0.22,
            "chunk_logs": [
                {"chunk": c, "state": "SPEAKING" if c in (11, 21, 22) else "LISTENING"}
                for c in range(30)
            ],
        }
        a1 = score_axis1_episode(ep_hes)
        self.assertTrue(a1["hesitation_false_onset"])
        self.assertLess(a1["axis1_score"], 0.5)

    def test_failure_clustering_triggers_synced_phases(self) -> None:
        per_ep = [
            {
                "episode_id": "sim_01",
                "family": "multi_constraint_qa",
                "topic": "t",
                "user_intent": "q",
                "axis1": {"hesitation_false_onset": False, "side_talk_win_false_speak": None, "idle_wait_false_speak": None, "barge_in_yield_chunks": None, "bc_overtalk": 0, "bc_span_hits": 0, "bc_span_total": 0, "missed_expected_reply": False},
                "axis2": {"semantic_score": 0.4, "constraint_hit_rate": 0.33, "on_topic": False, "off_topic_diagnosis": "漏约束"},
                "axis3": {"align_cer": 0.20, "early_truncation": False, "gibberish": False, "repetition_loop": False},
                "axis4": {"user_asr_cer": 0.05},
            }
        ]
        summary = {
            "axis2_semantics": {"score": 0.4},
            "axis3_clarity": {"align_cer_mean": 0.20},
        }
        out = build_failure_clusters(per_ep, summary, mode="full")
        # Whenever Phase A triggers, Phase B (DepthDecoder) and Phase C (P1aGatesV2) MUST ALSO trigger!
        self.assertTrue(out["phases_to_trigger"]["phase_a"])
        self.assertTrue(out["phases_to_trigger"]["phase_b"])
        self.assertTrue(out["phases_to_trigger"]["phase_c"])


if __name__ == "__main__":
    unittest.main()
