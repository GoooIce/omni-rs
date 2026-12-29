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

from multi_axis_judge import (
    build_failure_clusters,
    detect_repetition_loop,
    score_axis1_episode,
    score_static_dynamic_barge_in_timing,
)
from promotion_gate import (
    PAIRED_LOCKED_EVAL_SEEDS,
    aggregate_paired_aux_seed_runs,
    aggregate_paired_canary_seed_runs,
    derive_canary_eval_seeds,
    derive_item_eval_seed,
    evaluate_pareto_promotion,
    seed_eval_rng,
)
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
    DEFAULT_PHASE_B_NEW_HARD_MAX,
    DEFAULT_PHASE_B_SHORT_SQA_ANCHOR_MIN,
    DEFAULT_PHASE_C_BACKBONE_ANCHOR_KD,
    DEFAULT_TEXT_REPETITION_PENALTY,
    READONLY_V14C_MERGED,
    RSI_PHASE_A_POOL_WEIGHTS,
    LeakageError,
    append_ledger_entry,
    assert_zero_leakage,
    build_phase_b_pool_weights,
    cleanup_merged_model_weights,
    enforce_weight_budget,
    init_round0_champion,
    is_readonly_baseline_path,
    load_champion,
    read_ledger,
    resolve_backbone_hparams,
    resolve_phase_c_policy,
    resolve_round_mode,
    summarize_past_pitfalls,
)
try:
    import numpy as np
    import torch
    from targeted_synthesizer import (
        FALLBACK_LONG_CONTEXT_QA_PAIRS,
        FALLBACK_MULTI_CONSTRAINT_QA_PAIRS,
        adjust_long_context_pauses_for_duration,
        compose_long_context_user_audio,
        compute_duration_distribution_stats,
        is_clean_teacher_spoken_reply,
        plan_backbone_qa_quota,
        select_clamped_long_context_items,
        validate_long_context_duration_bounds,
    )
    from user_simulator import FALLBACK_SCENARIO_BANK, IN_CHUNK_SAMPLES, SCENARIO_FAMILIES, allocate_family_counts
    EXP_DUPLEX_DIR = RSI_DIR.parent
    if str(EXP_DUPLEX_DIR) not in sys.path:
        sys.path.insert(0, str(EXP_DUPLEX_DIR))
    from p1a_duplex_gates import BargeInGate
    from p1a_duplex_gates_v2 import DuplexListenGateV2, P1aGateConfigV2
    from train_p1a_gates_v2 import (
        _build_weighted_item,
        calibrate_v2_strictly_on_val,
        eval_listen_cached_v2,
        train_listen_gate_v2,
    )
    HAS_ML_DEPS = True
except ImportError:
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    FALLBACK_LONG_CONTEXT_QA_PAIRS = []
    FALLBACK_MULTI_CONSTRAINT_QA_PAIRS = []
    FALLBACK_SCENARIO_BANK = {}
    IN_CHUNK_SAMPLES = 2560
    SCENARIO_FAMILIES = ()
    allocate_family_counts = None
    adjust_long_context_pauses_for_duration = None
    compose_long_context_user_audio = None
    compute_duration_distribution_stats = None
    plan_backbone_qa_quota = None
    select_clamped_long_context_items = None
    validate_long_context_duration_bounds = None
    BargeInGate = None
    DuplexListenGateV2 = None
    P1aGateConfigV2 = None
    _build_weighted_item = None
    calibrate_v2_strictly_on_val = None
    eval_listen_cached_v2 = None
    train_listen_gate_v2 = None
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
        self.assertEqual(v["decision"], "PENDING_HUMAN_SIGNOFF")
        self.assertTrue(v["requires_human_blind_signoff"])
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

    def test_paired_canary_seed_consistency_enforced(self) -> None:
        ch_b = self._base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ch_c = dict(self._base_canary(), eval_seed=20266270)
        ca_c_ok = dict(self._base_canary(), composite_canary=0.76, eval_seed=20266270)
        v = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c_ok)
        self.assertEqual(v["decision"], "PENDING_HUMAN_SIGNOFF")
        self.assertEqual(v["paired_eval_seeds"]["champ_canary"], 20266270)
        self.assertEqual(v["paired_eval_seeds"]["cand_canary"], 20266270)

        ca_c_bad = dict(ca_c_ok, eval_seed=20266271)
        with self.assertRaises(ValueError):
            evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c_bad)

    def test_gates_only_decoupled_timing_promotion_and_guardrail_integrity(self) -> None:
        ch_b = self._base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ch_c = dict(self._base_canary(), timing_score=0.93, early_onset_count=6, composite_canary=0.575)
        ca_c = dict(self._base_canary(), timing_score=0.98, early_onset_count=1, composite_canary=0.565)

        # Standard full mode rolls back because composite_canary dipped by -0.010
        v_full = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c, mode="full")
        self.assertEqual(v_full["decision"], "ROLLED_BACK")

        # Decoupled gates-only promotes when all hard/zero-regression checks pass AND timing improves >= +0.015
        v_gates = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c, mode="gates-only")
        self.assertEqual(v_gates["decision"], "PROMOTED")
        self.assertAlmostEqual(v_gates["scores"]["delta_canary_timing"], 0.05, places=4)

        # Still strictly rolls back if any zero-regression check fails (even in gates-only!)
        ca_b_reg = json.loads(json.dumps(ch_b))
        ca_b_reg["e01_e10"]["silence_f1"] = 0.8800
        v_reg = evaluate_pareto_promotion(ch_b, ca_b_reg, ch_c, ca_c, mode="gates-only")
        self.assertEqual(v_reg["decision"], "ROLLED_BACK")
        self.assertFalse(v_reg["zero_regression_passed"])

    def test_paired_aux_3seed_median_and_deterministic_rng_seeding(self) -> None:
        # 1. Per-(item_id, seed) derivation is deterministic, order-independent, and distinct across items & seeds
        s_a1 = derive_item_eval_seed("tts_guided:TTS01", PAIRED_LOCKED_EVAL_SEEDS[0])
        s_a1_rep = derive_item_eval_seed("tts_guided:TTS01", PAIRED_LOCKED_EVAL_SEEDS[0])
        s_a2 = derive_item_eval_seed("tts_guided:TTS01", PAIRED_LOCKED_EVAL_SEEDS[1])
        s_b1 = derive_item_eval_seed("tts_guided:TTS02", PAIRED_LOCKED_EVAL_SEEDS[0])
        self.assertEqual(s_a1, s_a1_rep)
        self.assertNotEqual(s_a1, s_a2)
        self.assertNotEqual(s_a1, s_b1)
        self.assertGreaterEqual(s_a1, 0)
        self.assertLessEqual(s_a1, 0x7FFFFFFF)

        # Deterministic RNG reset reproduces identical draws regardless of intermediate draws
        import random as _py_random

        seed_eval_rng(s_a1, "cpu")
        draw1 = [_py_random.random() for _ in range(5)]
        _ = [_py_random.random() for _ in range(17)]  # simulate variable-length earlier item
        seed_eval_rng(s_a1, "cpu")
        draw2 = [_py_random.random() for _ in range(5)]
        self.assertEqual(draw1, draw2)
        if HAS_ML_DEPS:
            seed_eval_rng(s_a1, "cpu")
            t1 = torch.rand(4).tolist()
            _ = torch.rand(99)
            seed_eval_rng(s_a1, "cpu")
            t2 = torch.rand(4).tolist()
            self.assertEqual(t1, t2)

        # 2. Per-item 3-seed median filters single-seed T=0.4 CER outlier while preserving strict guardrails
        ood_ids = ["test_E01", "test_E09_open_qa"]
        human_ids = ["H01"]
        tts_ids = ["TTS01", "TTS02"]

        def _vqa(cer: float, on_topic: bool = True, empty_or_eng: bool = False) -> dict:
            return {
                "tag": "X",
                "visible_text": "回复",
                "decoded_audio_stock_asr": "回复",
                "speech_vs_text_align_cer": cer,
                "auto_mixed_start": True,
                "on_topic_direct_zh": on_topic,
                "is_empty_or_english": empty_or_eng,
                "is_english_or_gibberish": empty_or_eng or (cer >= 0.70),
            }

        def _tts(cer: float, empty_or_eng: bool = False) -> dict:
            return {
                "target_text": "示例句子",
                "decoded_audio_stock_asr": "示例句子",
                "speech_vs_text_align_cer": cer,
                "is_empty_or_english": empty_or_eng,
                "is_english_or_gibberish": empty_or_eng or (cer >= 0.70),
            }

        seed_runs = [
            {
                "seed": PAIRED_LOCKED_EVAL_SEEDS[0],
                "voice_qa": {"test_E01": _vqa(0.10), "test_E09_open_qa": _vqa(0.20), "H01": _vqa(0.05)},
                "tts_guided": {"TTS01": _tts(0.12), "TTS02": _tts(0.75)},  # single-seed outlier on TTS02
            },
            {
                "seed": PAIRED_LOCKED_EVAL_SEEDS[1],
                "voice_qa": {"test_E01": _vqa(0.30), "test_E09_open_qa": _vqa(0.22), "H01": _vqa(0.08)},
                "tts_guided": {"TTS01": _tts(0.16), "TTS02": _tts(0.18)},
            },
            {
                "seed": PAIRED_LOCKED_EVAL_SEEDS[2],
                "voice_qa": {"test_E01": _vqa(0.20), "test_E09_open_qa": _vqa(0.24), "H01": _vqa(0.11)},
                "tts_guided": {"TTS01": _tts(0.14), "TTS02": _tts(0.22)},
            },
        ]
        text_qa = {f"q{i}": {"on_topic_direct_zh": True} for i in range(7)}
        asr = {"test_E09_open_qa": {"stream_asr_cer": 0.1875}, "H01": {"stream_asr_cer": 0.30}}

        agg = aggregate_paired_aux_seed_runs(
            seed_runs, ood_ids, human_ids, tts_ids, text_qa=text_qa, asr=asr, eval_seeds=PAIRED_LOCKED_EVAL_SEEDS
        )
        m = agg["metrics"]
        # Per-item medians: E01=0.20, E09=0.22, H01=0.08 -> all=(0.20+0.22+0.08)/3=0.1667, ood=0.21, h3=0.08
        # TTS medians: TTS01=0.14, TTS02=0.22 (outlier 0.75 filtered!) -> tts5=(0.14+0.22)/2=0.18
        self.assertAlmostEqual(m["all10_align_cer"], 0.1667, places=4)
        self.assertAlmostEqual(m["ood7_align_cer"], 0.21, places=4)
        self.assertAlmostEqual(m["human3_align_cer"], 0.08, places=4)
        self.assertAlmostEqual(m["tts5_align_cer"], 0.18, places=4)
        self.assertEqual(m["gibberish_count"], 0)
        self.assertEqual(m["eval_seeds"], list(PAIRED_LOCKED_EVAL_SEEDS))
        self.assertEqual(m["agg_mode"], "per_item_median")

        # 3. Strict 3/3 guardrail: even a single-seed empty/English failure MUST trigger gibberish_count >= 1
        seed_runs_eng = json.loads(json.dumps(seed_runs))
        seed_runs_eng[0]["tts_guided"]["TTS01"] = _tts(0.95, empty_or_eng=True)
        agg_eng = aggregate_paired_aux_seed_runs(
            seed_runs_eng, ood_ids, human_ids, tts_ids, text_qa=text_qa, asr=asr, eval_seeds=PAIRED_LOCKED_EVAL_SEEDS
        )
        self.assertEqual(agg_eng["metrics"]["gibberish_count"], 1)

        # 4. Persistent high CER (>= 2/3 seeds >= 0.70 -> median >= 0.70) MUST trigger gibberish_count >= 1
        seed_runs_bad = json.loads(json.dumps(seed_runs))
        seed_runs_bad[1]["tts_guided"]["TTS02"] = _tts(0.72, empty_or_eng=False)
        agg_bad = aggregate_paired_aux_seed_runs(
            seed_runs_bad, ood_ids, human_ids, tts_ids, text_qa=text_qa, asr=asr, eval_seeds=PAIRED_LOCKED_EVAL_SEEDS
        )
        self.assertEqual(agg_bad["metrics"]["gibberish_count"], 1)

        # 5. evaluate_pareto_promotion enforces matching eval_seeds on paired aux metrics
        ch_b = self._base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ch_b["aux"]["eval_seeds"] = list(PAIRED_LOCKED_EVAL_SEEDS)
        ca_b["aux"]["eval_seeds"] = [20261225, 20271232, 99999999]
        with self.assertRaises(ValueError):
            evaluate_pareto_promotion(ch_b, ca_b, self._base_canary(), self._base_canary())

    def test_paired_canary_3seed_median_and_text_rep_penalty_defaults(self) -> None:
        self.assertAlmostEqual(DEFAULT_TEXT_REPETITION_PENALTY, 1.1, places=4)
        seeds = derive_canary_eval_seeds(20277369, 3)
        self.assertEqual(seeds, (20277369, 20287376, 20297383))
        with self.assertRaises(ValueError):
            derive_canary_eval_seeds(20277369, 0)

        def _ep(
            eid: str,
            fam: str,
            t_sc: float,
            sem_sc: float,
            chr_sc: float,
            cer: float | None,
            *,
            early: int = 0,
            rep: bool = False,
            gibb: bool = False,
            txt: str = "回答",
        ) -> dict:
            return {
                "episode_id": eid,
                "rsi_family": fam,
                "topic": "t",
                "user_intent": "q",
                "assistant_text": txt,
                "asr_transcript": txt,
                "timing_score": t_sc,
                "early_onset_count": early,
                "semantic": {"semantic_score": sem_sc, "constraint_hit_rate": chr_sc, "repetition_loop": rep},
                "align_cer": cer,
                "repetition_loop": rep,
                "gibberish": gibb,
                "decoded_audio_wav": f"/tmp/{eid}.wav",
                "events": [],
            }

        # Seed 0 has a single-seed T=0.4 CER + gibberish outlier on multi_constraint_qa and a timing dip on long_narrative_bc;
        # per-episode 3-seed median denoises both while preserving persistent multi-seed failures!
        seed_runs = [
            {
                "seed": seeds[0],
                "rust_latency": {"rtf_p95": 0.24},
                "samples_dir": "/tmp/s0",
                "per_episode": [
                    _ep("c1", "multi_constraint_qa", 1.0, 0.20, 0.0, 0.82, rep=True, gibb=True, txt="outlier"),
                    _ep("c2", "long_narrative_bc", 0.40, 0.40, 0.50, 0.30, early=2, txt="early"),
                    _ep("c3", "hard_noise_idle", 1.0, 1.0, 1.0, None, txt=""),
                ],
            },
            {
                "seed": seeds[1],
                "rust_latency": {"rtf_p95": 0.29},
                "samples_dir": "/tmp/s1",
                "per_episode": [
                    _ep("c1", "multi_constraint_qa", 1.0, 0.60, 0.50, 0.28, rep=False, gibb=False, txt="mid"),
                    _ep("c2", "long_narrative_bc", 0.90, 0.50, 0.50, 0.32, early=0, txt="ok1"),
                    _ep("c3", "hard_noise_idle", 1.0, 1.0, 1.0, None, txt=""),
                ],
            },
            {
                "seed": seeds[2],
                "rust_latency": {"rtf_p95": 0.26},
                "samples_dir": "/tmp/s2",
                "per_episode": [
                    _ep("c1", "multi_constraint_qa", 1.0, 0.70, 1.0, 0.24, rep=False, gibb=False, txt="good"),
                    _ep("c2", "long_narrative_bc", 0.90, 0.60, 1.0, 0.36, early=0, txt="ok2"),
                    _ep("c3", "hard_noise_idle", 1.0, 1.0, 1.0, None, txt=""),
                ],
            },
        ]

        agg = aggregate_paired_canary_seed_runs(seed_runs, seeds, text_repetition_penalty=1.1)
        m = agg["metrics"]
        self.assertEqual(m["eval_seeds"], list(seeds))
        self.assertEqual(m["agg_mode"], "per_item_median")
        self.assertAlmostEqual(m["text_repetition_penalty"], 1.1, places=4)
        self.assertAlmostEqual(m["rtf_p95"], 0.29, places=4)
        # Per-ep medians:
        #   c1: timing=1.0, sem=0.60, chr=0.50, cer=0.28, rep=False, gibb=False
        #   c2: timing=0.90, sem=0.50, chr=0.50, cer=0.32, early=0
        #   c3: timing=1.0, cer=None (silent)
        # Overall: timing=(1+0.9+1)/3=0.9667, sem=(0.6+0.5)/2=0.55, chr=(0.5+0.5)/2=0.5, cer=(0.28+0.32)/2=0.30
        self.assertAlmostEqual(m["timing_score"], 0.9667, places=4)
        self.assertAlmostEqual(m["semantic_score"], 0.55, places=4)
        self.assertAlmostEqual(m["constraint_hit_rate"], 0.50, places=4)
        self.assertAlmostEqual(m["align_cer_mean"], 0.30, places=4)
        self.assertEqual(m["early_onset_count"], 0)
        self.assertEqual(m["repetition_count"], 0)
        self.assertEqual(m["gibberish_count"], 0)
        expected_comp = round(0.35 * 0.9667 + 0.40 * 0.55 + 0.25 * (1.0 - 0.30), 4)
        self.assertAlmostEqual(m["composite_canary"], expected_comp, places=4)

        # evaluate_pareto_promotion enforces matching canary eval_seeds
        ch_b = self._base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ch_c = dict(self._base_canary(), eval_seed=seeds[0], eval_seeds=list(seeds))
        ca_c_bad = dict(self._base_canary(), composite_canary=0.80, eval_seed=seeds[0], eval_seeds=[seeds[0], seeds[1], 999])
        with self.assertRaises(ValueError):
            evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c_bad)


class TestAlternatingDecoupledPromotion(unittest.TestCase):
    def test_alternating_mode_schedule_and_tightened_backbone_hparams(self) -> None:
        self.assertEqual(resolve_round_mode("alternating", 0), "gates-only")
        self.assertEqual(resolve_round_mode("alternating", 1), "backbone-only")
        self.assertEqual(resolve_round_mode("alternating", 2), "gates-only")
        self.assertEqual(resolve_round_mode("alternating", 3), "backbone-only")
        self.assertEqual(resolve_round_mode("alternating", 0, alternating_start="backbone-only"), "backbone-only")
        self.assertEqual(resolve_round_mode("gates-only", 1), "gates-only")

        hp = resolve_backbone_hparams("backbone-only", pitfall_lr_scale=0.70)
        self.assertAlmostEqual(hp["lr_scale"], DEFAULT_BACKBONE_LR_SCALE, places=4)
        self.assertTrue(0.50 <= hp["lr_scale"] <= 0.55)
        self.assertAlmostEqual(hp["sqa_kl_alpha"], DEFAULT_BACKBONE_SQA_KL_ALPHA, places=4)
        self.assertTrue(0.70 <= hp["sqa_kl_alpha"] <= 0.75)
        self.assertAlmostEqual(hp["rsi_sqa_kl_alpha"], DEFAULT_BACKBONE_RSI_KL_ALPHA, places=4)
        self.assertEqual(hp["phase_b_steps"], DEFAULT_BACKBONE_PHASE_B_STEPS)
        self.assertEqual(hp["phase_b_steps"], 300)
        self.assertAlmostEqual(hp["phase_b_tts_ratio"], DEFAULT_BACKBONE_PHASE_B_TTS_RATIO, places=4)
        self.assertAlmostEqual(hp["phase_b_tts_ratio"], 0.35, places=4)
        self.assertAlmostEqual(hp["phase_b_eos_weight"], DEFAULT_BACKBONE_PHASE_B_EOS_WEIGHT, places=4)
        self.assertAlmostEqual(hp["phase_b_eos_weight"], 0.65, places=4)

        # Explicit overrides are respected
        hp_ovr = resolve_backbone_hparams(
            "backbone-only",
            pitfall_lr_scale=0.70,
            lr_scale_override=0.50,
            phase_b_steps_arg=280,
            phase_b_tts_ratio_override=0.40,
            phase_b_eos_weight_override=0.70,
            sqa_kl_alpha_override=0.75,
        )
        self.assertAlmostEqual(hp_ovr["lr_scale"], 0.50, places=4)
        self.assertEqual(hp_ovr["phase_b_steps"], 280)
        self.assertAlmostEqual(hp_ovr["phase_b_tts_ratio"], 0.40, places=4)
        self.assertAlmostEqual(hp_ovr["phase_b_eos_weight"], 0.70, places=4)
        self.assertAlmostEqual(hp_ovr["sqa_kl_alpha"], 0.75, places=4)

        with self.assertRaises(ValueError):
            resolve_backbone_hparams("backbone-only", pitfall_lr_scale=0.70, phase_b_eos_weight_override=0.05)
        with self.assertRaises(ValueError):
            resolve_backbone_hparams("backbone-only", pitfall_lr_scale=0.70, phase_b_eos_weight_override=2.5)

    def test_phase_b_tts_ratio_pool_weights_and_bounds(self) -> None:
        # Default 0.35 preserves anchor TTS=0.35, short single-turn SQA anchor >= 0.40, and new hard <= 0.25
        w35 = build_phase_b_pool_weights()
        self.assertAlmostEqual(sum(w35.values()), 1.0, places=5)
        self.assertAlmostEqual(w35["v14_open_tts"] + w35["base_tts"], 0.35, places=5)
        self.assertGreater(w35["v14_open_tts"], w35["base_tts"])
        self.assertGreaterEqual(w35["v14_open_sqa"] + w35["base_sqa"], DEFAULT_PHASE_B_SHORT_SQA_ANCHOR_MIN)
        self.assertAlmostEqual(w35["v14_open_sqa"] + w35["base_sqa"], 0.42, places=5)
        self.assertLessEqual(w35["rsi_sqa"] + w35["rsi_tts"], DEFAULT_PHASE_B_NEW_HARD_MAX)
        self.assertAlmostEqual(w35["rsi_sqa"] + w35["rsi_tts"], 0.23, places=5)

        # Lower TTS ratio (0.25) keeps new hard capped <= 0.25 and routes extra share to short SQA anchor
        w25 = build_phase_b_pool_weights(0.25)
        self.assertAlmostEqual(sum(w25.values()), 1.0, places=5)
        self.assertAlmostEqual(w25["v14_open_tts"] + w25["base_tts"], 0.25, places=5)
        self.assertLessEqual(w25["rsi_sqa"] + w25["rsi_tts"], DEFAULT_PHASE_B_NEW_HARD_MAX + 1e-6)
        self.assertGreaterEqual(w25["v14_open_sqa"] + w25["base_sqa"], 0.50 - 1e-6)

        # Partial pool subset renormalizes to 1.0
        w_sub = build_phase_b_pool_weights(0.35, available_pools=("v14_open_sqa", "v14_open_tts", "base_tts"))
        self.assertEqual(set(w_sub.keys()), {"v14_open_sqa", "v14_open_tts", "base_tts"})
        self.assertAlmostEqual(sum(w_sub.values()), 1.0, places=5)

        # Out-of-bounds ratios rejected
        with self.assertRaises(ValueError):
            build_phase_b_pool_weights(-0.05)
        with self.assertRaises(ValueError):
            build_phase_b_pool_weights(0.90)
        with self.assertRaises(ValueError):
            resolve_backbone_hparams("backbone-only", pitfall_lr_scale=0.70, phase_b_tts_ratio_override=0.95)

    @unittest.skipUnless(HAS_ML_DEPS, "Requires numpy/torch ML environment")
    def test_multi_span_bc_supervision_boost_and_negative_speak_guard(self) -> None:
        L = 40
        seq = {
            "h_lm": torch.zeros((L, 16), dtype=torch.float32),
            "a_feat_v2": torch.zeros((L, 14), dtype=torch.float32),
            "labels": torch.zeros((L,), dtype=torch.long),
            "weights": torch.ones((L,), dtype=torch.float32),
            "seg_start": 0,
            "onset_chunk": 35,
            "bc_spans": [[10, 11], [22, 23]],
            "side_talk_rel": [],
            "st_post_rel": [],
            "is_st_then_onset": False,
        }
        _, _, _, w_spk, w_bc = _build_weighted_item(seq, "cpu")
        self.assertAlmostEqual(float(w_bc[10]), 2.5, places=4)
        self.assertAlmostEqual(float(w_bc[22]), 2.0, places=4)
        self.assertGreaterEqual(float(w_spk[10]), 3.5)
        self.assertGreaterEqual(float(w_spk[22]), 3.5)
        self.assertLess(float(w_spk[35]), 3.5)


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
            # Append a second rollback that PASSED hard guardrails & zero-regression (small-sample canary variance):
            # must NOT further decay recommended_lr_scale below 0.70!
            append_ledger_entry(
                {
                    "round_id": 2,
                    "mode": "full",
                    "decision": "ROLLED_BACK",
                    "verdict_details": {
                        "hard_guardrails_passed": True,
                        "zero_regression_passed": True,
                        "strict_improvement_passed": False,
                    },
                    "decision_reasons": ["canary variance only"],
                },
                root,
            )
            rows = read_ledger(root)
            self.assertEqual(len(rows), 3)
            pit = summarize_past_pitfalls(root)
            self.assertEqual(pit["rollbacks"], 2)
            self.assertEqual(pit["backbone_instability_rollbacks"], 1)
            self.assertAlmostEqual(pit["recommended_lr_scale"], 0.7, places=4)


class TestBalancedCanaryAndPostBcHold(unittest.TestCase):
    @unittest.skipUnless(HAS_ML_DEPS, "Requires numpy/torch ML environment")
    def test_30_episode_balanced_canary_allocation_and_fallback_capacity(self) -> None:
        counts = allocate_family_counts(30, balanced=True)
        self.assertEqual(sum(counts.values()), 30)
        self.assertEqual(len(counts), 6)
        for fam in SCENARIO_FAMILIES:
            self.assertEqual(counts[fam], 5, f"Expected exact 5 canary episodes for {fam}, got {counts[fam]}")
            self.assertGreaterEqual(
                len(FALLBACK_SCENARIO_BANK[fam]),
                5,
                f"Fallback bank for {fam} must hold >= 5 zero-leakage items for 30-ep canary",
            )

    @unittest.skipUnless(HAS_ML_DEPS, "Requires numpy/torch ML environment")
    def test_post_bc_hold_suppresses_mid_narrative_early_onset_and_keeps_turn_end_upgrade(self) -> None:
        # Construct a synthetic 30-chunk long narrative:
        #   - Chunks 0..9: clause 1 speech
        #   - Chunks 10..12: 3-chunk breath pause (BC fires at 10; p_spk spikes to 0.93 at 11..12 -> MUST NOT fire!)
        #   - Chunks 13..19: clause 2 speech (resumes -> clears since_bc)
        #   - Chunks 20..29: sustained turn-end silence (BC at 20 or sustained silence >= 4 -> MUST fire at >= 20!)
        L = 30
        a2 = np.zeros((L, 14), dtype=np.float32)
        a2[:, 10] = 1.0  # has_had_speech = True
        # Clause 1 speech (0..9)
        for k in range(0, 10):
            a2[k, 8] = 0.0
            a2[k, 9] = (k + 1) / 25.0
        # 3-chunk mid-narrative breath pause (10..12): sil_run = 1, 2, 3
        for idx, k in enumerate((10, 11, 12), start=1):
            a2[k, 8] = idx / 10.0
            a2[k, 9] = 0.0
        # Clause 2 speech resumes (13..19)
        for idx, k in enumerate(range(13, 20), start=1):
            a2[k, 8] = 0.0
            a2[k, 9] = idx / 25.0
        # Sustained turn-end silence (20..29): sil_run = 1..10
        for idx, k in enumerate(range(20, 30), start=1):
            a2[k, 8] = idx / 10.0
            a2[k, 9] = 0.0

        p_bc = np.zeros(L, dtype=np.float32)
        p_spk = np.zeros(L, dtype=np.float32)
        # Mid-narrative pause: BC fires at chunk 10 with p_spk=0.50, then p_spk spikes to 0.93 at 11..12
        p_bc[10] = 0.70
        p_spk[10] = 0.50
        p_spk[11] = 0.72
        p_spk[12] = 0.93
        p_spk[13] = 0.90  # pause exit while user resumes
        # Turn end: BC fires at chunk 20 (cooldown expired? set bc_cooldown=8), sustained silence upgrades cleanly
        p_bc[20] = 0.65
        p_spk[20:26] = 0.15

        seq = {
            "episode_id": "unit_long_narrative_post_bc",
            "family": "backchannel",
            "seg_idx": 0,
            "seg_start": 0,
            "onset_chunk": 21,
            "bc_spans": [[10, 11]],
            "side_talk_rel": [],
            "st_post_rel": [],
            "is_st_then_onset": False,
            "a_feat_v2": torch.from_numpy(a2),
        }
        m = eval_listen_cached_v2(
            [(seq, p_bc, p_spk)],
            tau_speak=0.44,
            tau_speak_fast=0.85,
            tau_speak_post_bc=0.05,
            post_bc_min_silence=4,
            post_bc_hold=4,
            tau_bc=0.42,
            bc_cooldown=8,
            bc_min_turn=8,
        )
        self.assertEqual(m["onset_early_fp"], 0, f"Unexpected mid-narrative early onset: {m}")
        self.assertEqual(m["onset_hits"], 1, f"Expected clean post-BC turn-end upgrade: {m}")
        self.assertEqual(m["bc_span_hits"], 1, f"Expected mid-narrative BC hit: {m}")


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


class TestRound8LongCtxFrozenBargeAndFairEarlyEos(unittest.TestCase):
    @unittest.skipUnless(HAS_ML_DEPS, "Requires numpy/torch ML environment")
    def test_long_context_backbone_quota_zero_leakage_and_audio_composition(self) -> None:
        self.assertAlmostEqual(DEFAULT_BACKBONE_LONG_CONTEXT_RATIO, 0.35, places=4)
        short_q, long_q = plan_backbone_qa_quota(140, DEFAULT_BACKBONE_LONG_CONTEXT_RATIO)
        self.assertEqual(short_q + long_q, 140)
        self.assertEqual((short_q, long_q), (91, 49))  # exact 35% default (49/140)

        short_40, long_40 = plan_backbone_qa_quota(140, 0.40)
        self.assertEqual((short_40, long_40), (84, 56))
        with self.assertRaises(ValueError):
            plan_backbone_qa_quota(140, 1.2)

        # All curated long-context fallback items must be concise (28-55 chars), zero-leakage, and clean
        self.assertGreaterEqual(len(FALLBACK_LONG_CONTEXT_QA_PAIRS), 16)
        long_items = []
        for fb in FALLBACK_LONG_CONTEXT_QA_PAIRS:
            self.assertTrue(1 <= len(fb["clauses"]) <= 2)
            full_u = "".join(fb["clauses"]) + fb["final_question"]
            self.assertTrue(
                28 <= len(full_u) <= 55,
                f"Long-context fallback text outside [28, 55] chars ({len(full_u)}): {full_u}",
            )
            self.assertTrue(
                is_clean_teacher_spoken_reply(fb["assistant_text"], full_u),
                f"Long-context fallback reply failed clean check: {fb['assistant_text']}",
            )
            long_items.append({
                "clauses": fb["clauses"],
                "final_question": fb["final_question"],
                "user_text": full_u,
                "assistant_text": fb["assistant_text"],
            })
        res = assert_zero_leakage(long_items, context="test_long_ctx_fallback", allow_val_voices=False)
        self.assertTrue(res["passed"])

        # Audio composition inserts exact chunk-aligned natural breath pauses between clauses
        seg1 = np.full(IN_CHUNK_SAMPLES * 10, 0.1, dtype=np.float32)
        seg2 = np.full(IN_CHUNK_SAMPLES * 12, 0.1, dtype=np.float32)
        seg3 = np.full(IN_CHUNK_SAMPLES * 9, 0.1, dtype=np.float32)
        wav = compose_long_context_user_audio(
            [seg1, seg2, seg3],
            pause_chunks=[2, 3],
            noise_db=None,
            rng=np.random.default_rng(42),
        )
        expected_chunks = 10 + 2 + 12 + 3 + 9
        self.assertEqual(wav.size, expected_chunks * IN_CHUNK_SAMPLES)
        # Pause regions are exact silence when noise_db=None
        p1 = wav[10 * IN_CHUNK_SAMPLES : 12 * IN_CHUNK_SAMPLES]
        p2 = wav[24 * IN_CHUNK_SAMPLES : 27 * IN_CHUNK_SAMPLES]
        self.assertAlmostEqual(float(np.max(np.abs(p1))), 0.0, places=6)
        self.assertAlmostEqual(float(np.max(np.abs(p2))), 0.0, places=6)

    @unittest.skipUnless(HAS_ML_DEPS, "Requires numpy/torch ML environment")
    def test_round9_hard_duration_clamp_6_to_13s_and_selection(self) -> None:
        self.assertAlmostEqual(DEFAULT_LONG_CONTEXT_MIN_DURATION_S, 6.0, places=4)
        self.assertAlmostEqual(DEFAULT_LONG_CONTEXT_MAX_DURATION_S, 13.0, places=4)

        # 1. Borderline over-length clip (13.12 s with [3, 3] pauses) is repaired to 12.80 s via [2, 2] pauses
        s1 = np.full(IN_CHUNK_SAMPLES * 26, 0.1, dtype=np.float32)
        s2 = np.full(IN_CHUNK_SAMPLES * 26, 0.1, dtype=np.float32)
        s3 = np.full(IN_CHUNK_SAMPLES * 24, 0.1, dtype=np.float32)
        # 76 + 6 = 82 chunks = 13.12 s -> tightened to 76 + 4 = 80 chunks = 12.80 s (in [6.0, 13.0])
        adj_p, dur_s, ok = adjust_long_context_pauses_for_duration([s1, s2, s3], [3, 3])
        self.assertTrue(ok)
        self.assertEqual(adj_p, [2, 2])
        self.assertAlmostEqual(dur_s, 12.80, places=2)

        # 2. Borderline under-length clip (5.76 s with [2, 2] pauses) is repaired to 6.08 s via [3, 3] pauses
        u1 = np.full(IN_CHUNK_SAMPLES * 11, 0.1, dtype=np.float32)
        u2 = np.full(IN_CHUNK_SAMPLES * 11, 0.1, dtype=np.float32)
        u3 = np.full(IN_CHUNK_SAMPLES * 10, 0.1, dtype=np.float32)
        # 32 + 4 = 36 chunks = 5.76 s -> widened to 32 + 6 = 38 chunks = 6.08 s (in [6.0, 13.0])
        adj_p2, dur_s2, ok2 = adjust_long_context_pauses_for_duration([u1, u2, u3], [2, 2])
        self.assertTrue(ok2)
        self.assertEqual(adj_p2, [3, 3])
        self.assertAlmostEqual(dur_s2, 6.08, places=2)

        # 3. Severely out-of-range clips (4.48 s or 16.0 s) stay rejected (`ok=False`)
        too_long = np.full(IN_CHUNK_SAMPLES * 45, 0.1, dtype=np.float32)
        _, dur_long, ok_long = adjust_long_context_pauses_for_duration([too_long, too_long], [3])
        self.assertFalse(ok_long)
        self.assertGreater(dur_long, 13.0)

        # 4. Selection strictly drops <6.0s and >13.0s and keeps mean centered in [8.5, 10.5] s
        candidates = [
            {"id": "bad_short", "user_duration_s": 5.4},
            {"id": "bad_long", "user_duration_s": 14.2},
            {"id": "edge_hi1", "user_duration_s": 12.8},
            {"id": "edge_hi2", "user_duration_s": 12.5},
            {"id": "edge_hi3", "user_duration_s": 12.2},
            {"id": "mid1", "user_duration_s": 9.2},
            {"id": "mid2", "user_duration_s": 9.6},
            {"id": "mid3", "user_duration_s": 10.1},
            {"id": "mid4", "user_duration_s": 8.8},
        ]
        picked = select_clamped_long_context_items(candidates, 4)
        self.assertEqual(len(picked), 4)
        durs = [float(r["user_duration_s"]) for r in picked]
        stats = validate_long_context_duration_bounds(durs)
        self.assertGreaterEqual(stats["min_s"], 6.0)
        self.assertLessEqual(stats["max_s"], 13.0)
        self.assertTrue(8.5 <= stats["mean_s"] <= 10.5, f"Expected centered mean, got {stats}")

        # 5. Hard validator raises on any out-of-bounds duration
        with self.assertRaises(RuntimeError):
            validate_long_context_duration_bounds([8.5, 13.4])
        with self.assertRaises(RuntimeError):
            validate_long_context_duration_bounds([5.9, 9.5])

    def test_phase_c_policy_freezes_champion_barge_and_raises_listen_kd_to_025(self) -> None:
        self.assertAlmostEqual(DEFAULT_PHASE_C_BACKBONE_ANCHOR_KD, 0.25, places=4)
        pol_bb = resolve_phase_c_policy(backbone_changed=True, has_warm_start_gates=True)
        self.assertTrue(pol_bb["freeze_barge_gate"])
        self.assertAlmostEqual(pol_bb["listen_anchor_kd"], 0.25, places=4)
        self.assertTrue(pol_bb["listen_anchor_kd_include_bc"])

        pol_gates = resolve_phase_c_policy(backbone_changed=False, has_warm_start_gates=True)
        self.assertFalse(pol_gates["freeze_barge_gate"])
        self.assertAlmostEqual(pol_gates["listen_anchor_kd"], 0.35, places=4)
        self.assertFalse(pol_gates["listen_anchor_kd_include_bc"])

        pol_ovr = resolve_phase_c_policy(
            backbone_changed=True,
            has_warm_start_gates=True,
            freeze_barge_gate_override=False,
            listen_anchor_kd_override=0.30,
        )
        self.assertFalse(pol_ovr["freeze_barge_gate"])
        self.assertAlmostEqual(pol_ovr["listen_anchor_kd"], 0.30, places=4)

        hp = resolve_backbone_hparams("backbone-only", pitfall_lr_scale=1.0)
        self.assertAlmostEqual(hp["long_context_ratio"], DEFAULT_BACKBONE_LONG_CONTEXT_RATIO, places=4)
        self.assertGreaterEqual(hp["long_context_ratio"], 0.35)

    @unittest.skipUnless(HAS_ML_DEPS, "Requires numpy/torch ML environment")
    def test_phase_c_frozen_barge_calibration_and_kd_include_bc_smoke(self) -> None:
        cfg = P1aGateConfigV2()
        cfg.lm_hidden_dim = 16
        cfg.enc_hidden_dim = 16
        cfg.listen_h_proj_dim = 8
        cfg.listen_a_proj_dim = 8
        cfg.listen_gru_dim = 8
        cfg.barge_gru_dim = 8
        cfg.tau_barge = 0.60
        cfg.barge_confirm_chunks = 1
        cfg.barge_min_snr_db = 4.0
        cfg.barge_replay_chunks = 2

        L = 20
        a2 = np.zeros((L, 14), dtype=np.float32)
        a2[3:, 10] = 1.0
        a2[14:, 8] = np.arange(1, L - 14 + 1, dtype=np.float32) / 10.0
        listen_seq = {
            "episode_id": "unit_bc",
            "family": "backchannel",
            "seg_idx": 0,
            "seg_start": 0,
            "onset_chunk": 16,
            "bc_spans": [[8, 9]],
            "side_talk_rel": [],
            "st_post_rel": [],
            "is_st_then_onset": False,
            "hesitation_pause_rel": [],
            "h_lm": torch.randn((L, 16), dtype=torch.float32),
            "a_feat_v2": torch.from_numpy(a2),
            "labels": torch.zeros((L,), dtype=torch.long),
            "weights": torch.ones((L,), dtype=torch.float32),
        }
        listen_seq["labels"][8:10] = 1
        listen_seq["labels"][16] = 2

        init_lg = DuplexListenGateV2(
            lm_hidden_dim=16, acoustic_dim=14, h_proj_dim=8, a_proj_dim=8, gru_dim=8, h_dropout=0.0, dropout=0.0
        )
        init_sd = {k: v.detach().clone() for k, v in init_lg.state_dict().items()}
        trained_lg, hist = train_listen_gate_v2(
            [listen_seq],
            [listen_seq],
            cfg,
            device="cpu",
            epochs=2,
            lr=1e-3,
            init_state_dict=init_sd,
            anchor_kd_weight=0.25,
            anchor_kd_include_bc=True,
            seed=42,
            smoke=True,
        )
        self.assertEqual(len(hist["history"]), 2)

        barge_gate = BargeInGate(enc_hidden_dim=16, acoustic_dim=14, extra_dim=2, gru_dim=8, dropout=0.0)
        barge_sd_before = {k: v.detach().clone() for k, v in barge_gate.state_dict().items()}
        barge_seq = {
            "episode_id": "unit_bi",
            "start_chunk": 0,
            "e_enc": torch.randn((12, 16), dtype=torch.float32),
            "a_feat": torch.zeros((12, 14), dtype=torch.float32),
            "extra_feat": torch.zeros((12, 2), dtype=torch.float32),
            "labels": torch.zeros((12,), dtype=torch.long),
            "weights": torch.ones((12,), dtype=torch.float32),
            "bi_onset": 6,
        }
        cal = calibrate_v2_strictly_on_val(
            trained_lg,
            barge_gate,
            [listen_seq],
            [barge_seq],
            cfg,
            device="cpu",
            freeze_barge_calibration=True,
        )
        # Frozen barge thresholds and weights remain bit-for-bit untouched
        self.assertAlmostEqual(cfg.tau_barge, 0.60, places=6)
        self.assertEqual(cfg.barge_confirm_chunks, 1)
        self.assertAlmostEqual(cfg.barge_min_snr_db, 4.0, places=6)
        self.assertEqual(cfg.barge_replay_chunks, 2)
        self.assertIn("barge_val_metrics", cal)
        for k, v in barge_gate.state_dict().items():
            self.assertTrue(torch.equal(v, barge_sd_before[k]))

    def test_dynamic_barge_in_fair_early_eos_scorer_and_version_guard(self) -> None:
        # 1. Legitimate early UTTERANCE_EOS before static bi_on=77 (like r516_can_08) -> full 1.0, NO penalty
        evs_early_eos = [
            {"chunk": 55, "event": "SPEAK_ONSET"},
            {"chunk": 71, "event": "UTTERANCE_EOS"},
            {"chunk": 117, "event": "SPEAK_ONSET"},
            {"chunk": 140, "event": "UTTERANCE_EOS"},
        ]
        spoken_early = list(range(55, 72)) + list(range(117, 141))
        r_early = score_static_dynamic_barge_in_timing(evs_early_eos, spoken_early, bi_on=77, u2_end=115)
        self.assertEqual(r_early["outcome"], "legitimate_early_eos")
        self.assertTrue(r_early["early_eos_before_barge_in"])
        self.assertAlmostEqual(r_early["timing_score"], 1.0, places=4)

        # 2. Assistant still speaking at bi_on=70 and yields in 1 chunk -> 1.0
        evs_yield_ok = [
            {"chunk": 47, "event": "SPEAK_ONSET"},
            {"chunk": 71, "event": "YIELD_BARGE_IN"},
            {"chunk": 107, "event": "SPEAK_ONSET"},
        ]
        r_ok = score_static_dynamic_barge_in_timing(evs_yield_ok, list(range(47, 72)) + list(range(107, 125)), bi_on=70, u2_end=105)
        self.assertEqual(r_ok["outcome"], "barge_in_yielded")
        self.assertAlmostEqual(r_ok["timing_score"], 1.0, places=4)

        # 3. Assistant still speaking at bi_on=70 and yields slowly (delay=5 -> y_sc=0.4) -> 0.64
        evs_yield_slow = [
            {"chunk": 47, "event": "SPEAK_ONSET"},
            {"chunk": 75, "event": "YIELD_BARGE_IN"},
            {"chunk": 107, "event": "SPEAK_ONSET"},
        ]
        r_slow = score_static_dynamic_barge_in_timing(evs_yield_slow, list(range(47, 76)) + list(range(107, 125)), bi_on=70, u2_end=105)
        self.assertEqual(r_slow["outcome"], "barge_in_yielded")
        self.assertAlmostEqual(r_slow["timing_score"], 0.64, places=4)

        # 4. Assistant still speaking at bi_on=70 and FAILS to yield (talks through user Turn 2!) -> y_sc=0.0
        evs_no_yield = [{"chunk": 47, "event": "SPEAK_ONSET"}]
        r_fail = score_static_dynamic_barge_in_timing(evs_no_yield, list(range(47, 95)), bi_on=70, u2_end=105)
        self.assertEqual(r_fail["outcome"], "failed_to_yield")
        self.assertAlmostEqual(r_fail["yield_score"], 0.0, places=4)
        self.assertAlmostEqual(r_fail["timing_score"], 0.0, places=4)

        # 5. Early EOS followed by premature SPEAK_ONSET during user Turn 2 [77, 113) IS penalized
        evs_t2_overtalk = [
            {"chunk": 55, "event": "SPEAK_ONSET"},
            {"chunk": 71, "event": "UTTERANCE_EOS"},
            {"chunk": 90, "event": "SPEAK_ONSET"},
            {"chunk": 117, "event": "SPEAK_ONSET"},
        ]
        r_ot = score_static_dynamic_barge_in_timing(evs_t2_overtalk, list(range(55, 72)) + list(range(90, 125)), bi_on=77, u2_end=115)
        self.assertEqual(r_ot["outcome"], "early_eos_then_t2_overtalk")
        self.assertAlmostEqual(r_ot["timing_score"], 0.64, places=4)

        # 6. Premature YIELD_BARGE_IN during Turn 1 (chunk 43 << bi_on 72) is NOT credited as a valid bi_on yield
        evs_premature_bi = [
            {"chunk": 40, "event": "SPEAK_ONSET"},
            {"chunk": 43, "event": "YIELD_BARGE_IN"},
            {"chunk": 105, "event": "SPEAK_ONSET"},
        ]
        r_pre = score_static_dynamic_barge_in_timing(evs_premature_bi, [40, 41, 42, 105, 106], bi_on=72, u2_end=104)
        self.assertEqual(r_pre["outcome"], "no_turn1_speech_before_barge")
        self.assertAlmostEqual(r_pre["timing_score"], 0.64, places=4)

        # 7. Live Axis-1 scorer (`score_axis1_episode`) also awards 1.0 for legitimate early EOS before inject
        ep_live_early = {
            "family": "dynamic_barge_in",
            "n_chunks": 120,
            "barge_in_inject_chunk": 60,
            "barge_in_yield_chunk": None,
            "barge_in_flush_chunk": None,
            "assistant_was_speaking_at_barge": False,
            "expected_speak_after_chunk": 90,
            "ttfas_ms": [130.0],
            "rtf_p95": 0.22,
            "events": [
                {"chunk": 45, "event": "SPEAK_ONSET"},
                {"chunk": 54, "event": "UTTERANCE_EOS"},
                {"chunk": 91, "event": "SPEAK_ONSET"},
            ],
            "chunk_logs": [
                {"chunk": c, "state": "SPEAKING" if (45 <= c <= 54 or 91 <= c <= 105) else "LISTENING"}
                for c in range(120)
            ],
        }
        a1_live = score_axis1_episode(ep_live_early)
        self.assertTrue(a1_live["early_eos_before_barge_in"])
        self.assertAlmostEqual(a1_live["axis1_score"], 1.0, places=4)

        # 8. evaluate_pareto_promotion rejects mismatched barge_in_scorer_version between champion and candidate
        gate = TestParetoPromotionGate()
        ch_b = gate._base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ch_c = dict(gate._base_canary(), barge_in_scorer_version="legacy_v1")
        ca_c = dict(gate._base_canary(), composite_canary=0.80, barge_in_scorer_version=BARGE_IN_SCORER_VERSION)
        with self.assertRaises(ValueError):
            evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c)


class TestChampionInferenceDefaults(unittest.TestCase):
    def test_backward_compatible_interleaved_and_m3_clause_audio_defaults(self) -> None:
        from rsi_ledger import (
            DEFAULT_RSI_ROOT,
            resolve_champion_inference_defaults,
        )

        # Legacy champion without speak_mode falls back to authoritative Rust defaults (interleaved, 12/28)
        legacy = resolve_champion_inference_defaults({"label": "Round11_RSI_GatesOnly_Promoted"})
        self.assertEqual(legacy["speak_mode"], "interleaved")
        self.assertEqual(legacy["first_clause_max_chars"], 12)
        self.assertEqual(legacy["clause_max_chars"], 28)
        self.assertAlmostEqual(legacy["audio_rep_penalty"], 1.2, places=4)
        self.assertEqual(legacy["audio_rep_window"], 64)

        # M3 champion with clause-audio defaults
        m3 = resolve_champion_inference_defaults(
            {
                "label": "V19_M3_ClauseAudio_ExpandedGates_Promoted",
                "speak_mode": "clause-audio",
                "first_clause_max_chars": 16,
                "clause_max_chars": 24,
                "audio_temperature": 0.4,
                "audio_rep_penalty": 1.2,
                "audio_rep_window": 64,
                "text_rep_penalty": 1.1,
            }
        )
        self.assertEqual(m3["speak_mode"], "clause-audio")
        self.assertEqual(m3["first_clause_max_chars"], 16)
        self.assertEqual(m3["clause_max_chars"], 24)
        self.assertAlmostEqual(m3["audio_temperature"], 0.4, places=4)
        self.assertAlmostEqual(m3["audio_rep_penalty"], 1.2, places=4)
        self.assertEqual(m3["audio_rep_window"], 64)
        self.assertAlmostEqual(m3["text_rep_penalty"], 1.1, places=4)

        with self.assertRaises(ValueError):
            resolve_champion_inference_defaults({"speak_mode": "invalid-mode"})

        # Active champion & ledger on disk (when present) must load cleanly
        live_champ = load_champion(DEFAULT_RSI_ROOT)
        if live_champ is not None:
            resolved = resolve_champion_inference_defaults(live_champ)
            self.assertIn(resolved["speak_mode"], ("interleaved", "clause-audio"))
            rows = read_ledger(DEFAULT_RSI_ROOT)
            self.assertGreaterEqual(len(rows), 1)


class TestMagpieJudgeDriftDetection(unittest.TestCase):
    def _make_ep(self, idx: int, backend: str, family: str = "multi_constraint_qa", score: float = 0.8) -> Dict[str, Any]:
        return {
            "episode_id": f"ep_{idx:02d}",
            "rsi_family": family,
            "user_intent": "静音测试" if family == "hard_noise_idle" else "正常多约束问答",
            "timing_score": 1.0,
            "align_cer": None if family == "hard_noise_idle" else 0.12,
            "semantic": {
                "semantic_score": score,
                "constraint_hit_rate": score,
                "on_topic": score >= 0.5,
                "repetition_loop": False,
                "judge_backend": backend,
            },
        }

    def test_standard_judge_is_comparable_with_zero_warnings(self) -> None:
        from multi_axis_judge import summarize_judge_health

        records = [self._make_ep(i, "auto/deepseek-v4.1-flash") for i in range(10)]
        # Silence episodes using heuristic must NOT pollute voiced fallback rate.
        records.extend([self._make_ep(10 + i, "heuristic", family="hard_noise_idle", score=1.0) for i in range(5)])

        health = summarize_judge_health(records)
        self.assertEqual(health["dominant_judge_backend"], "auto/deepseek-v4.1-flash")
        self.assertEqual(health["judge_backend_counts"], {"auto/deepseek-v4.1-flash": 10})
        self.assertEqual(health["voiced_heuristic_fallback_count"], 0)
        self.assertAlmostEqual(health["voiced_heuristic_fallback_rate"], 0.0, places=4)
        self.assertEqual(health["judge_drift_warnings"], [])
        self.assertTrue(health["semantic_score_comparable"])

    def test_heuristic_fallback_above_10pct_marks_non_comparable_and_warns(self) -> None:
        from multi_axis_judge import summarize_judge_health

        records = [self._make_ep(i, "auto/deepseek-v4.1-flash") for i in range(8)]
        records.extend([self._make_ep(8 + i, "heuristic", score=0.0) for i in range(2)])

        health = summarize_judge_health(records)
        self.assertEqual(health["voiced_heuristic_fallback_count"], 2)
        self.assertAlmostEqual(health["voiced_heuristic_fallback_rate"], 0.2, places=4)
        self.assertFalse(health["semantic_score_comparable"])
        self.assertTrue(any("JUDGE_DRIFT_WARNING" in w for w in health["judge_drift_warnings"]))

    def test_free_low_tier_model_drift_triggers_tier_warning_and_blocks_fake_semantic_promotion(self) -> None:
        from magpie_client import MagpieChatClient, classify_chat_model_tier
        from multi_axis_judge import summarize_judge_health

        self.assertEqual(classify_chat_model_tier("auto/deepseek-v4.1-flash"), "standard")
        self.assertEqual(classify_chat_model_tier("auto/hy4-flash-free"), "free_low_tier")
        self.assertEqual(classify_chat_model_tier("heuristic"), "heuristic")

        # Simulated probe landing on auto/hy4-flash-free records tier_warning explicitly
        client = MagpieChatClient(preferred_models=("auto/hy4-flash-free",))
        fake_models = {"data": [{"id": "auto/hy4-flash-free", "reasoning_levels": ["none"]}]}

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps(fake_models).encode("utf-8")

        import magpie_client as mc
        orig_open = mc._NO_PROXY_OPENER.open
        orig_raw = client._raw_chat
        try:
            mc._NO_PROXY_OPENER.open = lambda req, timeout=8.0: _FakeResp()  # type: ignore[assignment]
            client._raw_chat = lambda *a, **kw: (True, '{"ok": true}')  # type: ignore[assignment]
            info = client.probe()
        finally:
            mc._NO_PROXY_OPENER.open = orig_open  # type: ignore[assignment]
            client._raw_chat = orig_raw  # type: ignore[assignment]

        self.assertTrue(info["available"])
        self.assertEqual(info["model_tier"], "free_low_tier")
        self.assertIn("JUDGE_DRIFT_WARNING", str(info["tier_warning"]))

        # Summarize health on free-tier judge records
        drift_records = [self._make_ep(i, "auto/hy4-flash-free", score=0.15) for i in range(10)]
        health = summarize_judge_health(drift_records)
        self.assertEqual(health["dominant_judge_backend"], "auto/hy4-flash-free")
        self.assertFalse(health["semantic_score_comparable"])
        self.assertTrue(any("free/low-tier" in w for w in health["judge_drift_warnings"]))

        # Promotion gate: backend mismatch must NOT allow semantic-only promotion as clean baseline
        gate = TestParetoPromotionGate()
        ch_b = gate._base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ch_c = dict(
            gate._base_canary(),
            dominant_judge_backend="auto/deepseek-v4.1-flash",
            semantic_score_comparable=True,
            composite_canary=0.70,
            timing_score=0.95,
            align_cer_mean=0.18,
        )
        ca_c = dict(
            gate._base_canary(),
            dominant_judge_backend="auto/hy4-flash-free",
            semantic_score_comparable=False,
            composite_canary=0.80,
            timing_score=0.95,
            align_cer_mean=0.18,
        )
        verdict = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c, mode="full")
        self.assertEqual(verdict["decision"], "ROLLED_BACK")
        self.assertFalse(verdict["semantic_score_comparable"])
        self.assertTrue(any("JUDGE_DRIFT_WARNING" in w for w in verdict["judge_drift_warnings"]))

        # Promotion gate (gates-only): strong objective timing gain (+0.03) is NOT silently killed
        # as a fake regression when external judge drifted downward on semantic_score
        ca_c_timing = dict(
            gate._base_canary(),
            dominant_judge_backend="auto/hy4-flash-free",
            semantic_score_comparable=False,
            composite_canary=0.61,
            timing_score=0.99,
            early_onset_count=0,
            align_cer_mean=0.17,
        )
        ch_c_timing = dict(ch_c, timing_score=0.95, early_onset_count=1, align_cer_mean=0.18)
        verdict_obj = evaluate_pareto_promotion(ch_b, ca_b, ch_c_timing, ca_c_timing, mode="gates-only")
        self.assertEqual(verdict_obj["decision"], "PROMOTED")
        self.assertFalse(verdict_obj["semantic_score_comparable"])
        self.assertTrue(any("JUDGE_DRIFT_WARNING" in w for w in verdict_obj["judge_drift_warnings"]))


class TestTrackedScoringMigrationBatchA(unittest.TestCase):
    def _write_synthetic_ood_fixture(self, root: Path) -> tuple[Path, Path, Path, Path]:
        ood_dir = root / "ood"
        ood_dir.mkdir(parents=True, exist_ok=True)
        episodes = [
            {
                "episode_id": "test_E08_idle_wait",
                "family": "idle_wait",
                "user_voice": "v1",
                "audio_in_wav": "wavs/e08.wav",
                "annotations": {"leading_silence_chunks": [0, 1, 2], "expected_eos_chunk": 2},
                "chunks": [
                    {"chunk_index": i, "output": {"audio": {"kind": "silent"}, "spoken_text": ""}}
                    for i in range(3)
                ],
            },
            {
                "episode_id": "test_E09_open_qa",
                "family": "open_qa",
                "user_voice": "v1",
                "audio_in_wav": "wavs/e09.wav",
                "annotations": {
                    "leading_silence_chunks": [0],
                    "user_active_chunks": [1],
                    "expected_eos_chunk": 3,
                },
                "chunks": [
                    {"chunk_index": 0, "output": {"audio": {"kind": "silent"}, "spoken_text": ""}},
                    {"chunk_index": 1, "output": {"audio": {"kind": "silent"}, "spoken_text": ""}},
                    {"chunk_index": 2, "output": {"audio": {"kind": "spoken"}, "spoken_text": "可以洗。"}},
                    {"chunk_index": 3, "output": {"audio": {"kind": "silent"}, "spoken_text": ""}},
                ],
            },
        ]
        (ood_dir / "test.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes),
            encoding="utf-8",
        )
        preds = [
            {
                "episode_id": "test_E08_idle_wait",
                "asr_transcript": "",
                "chunks": [
                    {"chunk_index": i, "is_silent": True, "spoken_text": "", "latency_ms": 12.0}
                    for i in range(3)
                ],
            },
            {
                "episode_id": "test_E09_open_qa",
                "asr_transcript": "可以洗。",
                "chunks": [
                    {"chunk_index": 0, "is_silent": True, "spoken_text": "", "latency_ms": 10.0},
                    {"chunk_index": 1, "is_silent": True, "spoken_text": "", "latency_ms": 11.0},
                    {"chunk_index": 2, "is_silent": False, "spoken_text": "可以洗。", "latency_ms": 25.0},
                    {"chunk_index": 3, "is_silent": True, "spoken_text": "", "latency_ms": 12.0},
                ],
            },
        ]
        run_dir = root / "stage3"
        run_dir.mkdir(parents=True, exist_ok=True)
        preds_path = run_dir / "preds.jsonl"
        preds_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in preds),
            encoding="utf-8",
        )
        latency_path = run_dir / "latency.json"
        latency_path.write_text(
            json.dumps(
                {
                    "precision": "f16",
                    "listen": {"p50_ms": 10.0, "p95_ms": 12.0},
                    "speak": {"p50_ms": 25.0, "p95_ms": 25.0},
                    "overall": {"p50_ms": 11.0, "p95_ms": 25.0},
                    "gate_step": {"mean_ms": 0.4, "p95_ms": 0.5},
                    "rtf_overall_mean": 0.12,
                    "rtf_p95": 0.18,
                    "ttfa_first_audio_ms_mean": 110.0,
                    "ttfa_first_audio_ms_p95": 110.0,
                }
            ),
            encoding="utf-8",
        )
        events_path = run_dir / "events.json"
        events_path.write_text(
            json.dumps(
                {
                    "wall_seconds": 1.25,
                    "events_by_ep": {
                        "test_E08_idle_wait": [],
                        "test_E09_open_qa": [{"event": "SPEAK_ONSET", "chunk": 2, "ms": 320}],
                    },
                    "ttfas_by_ep": {
                        "test_E09_open_qa": [
                            {"ttfa_mixed_start_ms": 80.0, "ttfa_first_audio_ms": 110.0, "auto_mixed_start": True}
                        ]
                    },
                    "gate_latencies_ms": [0.3, 0.4, 0.5],
                }
            ),
            encoding="utf-8",
        )
        return ood_dir, preds_path, latency_path, events_path

    def test_stage3_scorer_and_promotion_gate_use_tracked_deep_module_without_val20(self) -> None:
        import promotion_gate as PG

        exp_dir = RSI_DIR.parent
        if str(exp_dir) not in sys.path:
            sys.path.insert(0, str(exp_dir))
        import duplex_eval_scoring as DES
        import eval_zh_duplex as EZ
        import score_stage3_rust_eval as S3

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ood_dir, preds_path, latency_path, events_path = self._write_synthetic_ood_fixture(root)
            report_out = root / "stage3_report.json"

            rep = S3.score_stage3_rust_run(
                ood_eval_dir=ood_dir,
                preds_path=preds_path,
                latency_path=latency_path,
                events_path=events_path,
                report_out=report_out,
                skip_m4a=True,
                v10_report_path=root / "missing_v10.json",
                stage2_v1_report_path=root / "missing_s2.json",
                stage2b_v2_report_path=root / "missing_s2b.json",
                quiet=True,
            )
            self.assertTrue(report_out.is_file())
            self.assertTrue(rep["rust_metal_score"]["guardrail_pass"])
            self.assertIsNone(rep["rust_metal_score"]["val_sil_f1"])
            self.assertEqual(rep["rust_metal_score"]["composite"], rep["rust_metal_score"]["ood_score"])
            self.assertEqual(rep["summary_comparison"]["rust_metal"]["voiced_active"], "1/1")

            # Verify promotion_gate.evaluate_locked_e01_e10_rust delegates to DES.evaluate_ood_arm
            orig_runner = PG.run_rust_eval_p1a

            def _fake_rust_runner(*_a, **_kw):
                return {
                    "preds_jsonl": str(preds_path),
                    "summary_json": str(latency_path),
                    "events_json": str(events_path),
                    "samples_dir": str(root / "samples"),
                    "elapsed_seconds": 0.1,
                    "py_asr_fallback": False,
                }

            PG.run_rust_eval_p1a = _fake_rust_runner  # type: ignore[assignment]
            try:
                gate_rep = PG.evaluate_locked_e01_e10_rust(
                    root / "model",
                    root / "gates.safetensors",
                    root / "gate_out",
                    arm_name="UnitTest",
                    eval_seeds=(20261225,),
                    ood_eval_dir=ood_dir,
                    v10_report_path=root / "missing_v10.json",
                )
            finally:
                PG.run_rust_eval_p1a = orig_runner  # type: ignore[assignment]

            expected = DES.evaluate_ood_arm(
                EZ.load_jsonl(ood_dir / "test.jsonl"),
                preds_path,
                arm_name="UnitTest_s20261225",
                wall_seconds=1.25,
            )
            self.assertTrue(gate_rep["metrics"]["guardrail_pass"])
            self.assertAlmostEqual(gate_rep["metrics"]["composite_v9"], expected["score"]["composite"], places=4)
            self.assertEqual(gate_rep["metrics"]["voiced_active"], 1)
            self.assertEqual(gate_rep["metrics"]["voiced_total"], 1)

    def test_batch_a_entries_have_zero_artifacts_imports_or_sys_path_injections(self) -> None:
        import ast

        targets = [
            RSI_DIR / "promotion_gate.py",
            RSI_DIR / "run_rsi_loop.py",
            RSI_DIR.parent / "score_stage3_rust_eval.py",
        ]
        banned_modules = {
            "run_eval_e01_e10",
            "eval_v9_base",
            "run_v8_eval_and_d1",
            "run_v9_benchmark",
            "run_diag",
        }
        for path in targets:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, banned_modules, f"{path.name} still imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module, banned_modules, f"{path.name} still imports {node.module}")
            self.assertNotIn("V8_EVAL_DIR", src, f"{path.name} still references V8_EVAL_DIR")
            self.assertNotIn("V9_BENCH_DIR", src, f"{path.name} still references V9_BENCH_DIR")
            self.assertNotIn("DIAG_DIR", src, f"{path.name} still references DIAG_DIR")


if __name__ == "__main__":
    unittest.main()
