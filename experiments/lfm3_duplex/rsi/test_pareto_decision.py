#!/usr/bin/env python3
"""Pure in-memory unit tests for `P1aRunSpec` and `pareto_decision` (refs #131).

Zero subprocess, zero network, zero disk weight, and zero GPU/ML dependencies.
"""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import sys
import unittest

RSI_DIR = Path(__file__).resolve().parent
EXP_DUPLEX_DIR = RSI_DIR.parent
for _p in (str(RSI_DIR), str(EXP_DUPLEX_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from p1a_run_spec import (
    DEFAULT_AUDIO_REPETITION_PENALTY,
    DEFAULT_AUDIO_REPETITION_WINDOW,
    DEFAULT_AUDIO_TEMPERATURE,
    DEFAULT_BACKEND,
    DEFAULT_CLAUSE_MAX_CHARS,
    DEFAULT_FIRST_CLAUSE_MAX_CHARS,
    DEFAULT_LIVE_MIC_CONDITIONER,
    DEFAULT_LOOP_DEPTH,
    DEFAULT_PRECISION,
    DEFAULT_SPEAK_MODE,
    DEFAULT_TEXT_REPETITION_PENALTY,
    P1aRunSpec,
    resolve_run_spec,
)
from p1a_ws_client import ServeP1aServer
from pareto_decision import (
    AUTO_PROMOTABLE_MODES,
    BARGE_IN_SCORER_VERSION,
    DECISION_PENDING_HUMAN_SIGNOFF,
    DECISION_PROMOTED,
    DECISION_ROLLED_BACK,
    PAIRED_LOCKED_EVAL_SEEDS,
    ParetoThresholds,
    WEIGHT_CHANGE_MODES,
    aggregate_paired_canary_seed_runs,
    aggregate_paired_e01_seed_runs,
    check_acoustic_gate,
    check_hard_guardrails,
    check_historical_regression,
    check_zero_regression,
    compute_blind_composite,
    derive_canary_eval_seeds,
    evaluate_judge_comparability,
    evaluate_pareto_promotion,
    summarize_judge_health,
)
from rsi_ledger import resolve_champion_inference_defaults, resolve_champion_run_spec


def _base_blind() -> dict:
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
            "align_cer_mean": 0.3000,
            "rtf_p95": 0.254,
            "eval_seed": PAIRED_LOCKED_EVAL_SEEDS[0],
            "eval_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
        },
        "aux": {
            "text_qa_passed": 7,
            "text_qa_total": 7,
            "e09_asr_cer": 0.1600,
            "human3_asr_cer_mean": 0.3400,
            "all10_align_cer": 0.2500,
            "tts5_align_cer": 0.1800,
            "gibberish_count": 0,
            "ood7_rule_on_topic": 6,
            "human3_rule_on_topic": 3,
            "eval_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
        },
    }


def _base_canary() -> dict:
    return {
        "timing_score": 0.8800,
        "semantic_score": 0.6500,
        "align_cer_mean": 0.2800,
        "early_onset_count": 2,
        "composite_canary": 0.7480,
        "dominant_judge_backend": "auto/deepseek-v4.1-flash",
        "semantic_score_comparable": True,
        "judge_drift_warnings": [],
        "barge_in_scorer_version": BARGE_IN_SCORER_VERSION,
        "eval_seed": 20270001,
        "eval_seeds": list(derive_canary_eval_seeds(20270001, 3)),
    }


class TestP1aRunSpec(unittest.TestCase):
    def test_immutability_and_defaults(self) -> None:
        spec = P1aRunSpec()
        self.assertEqual(spec.speak_mode, DEFAULT_SPEAK_MODE)
        self.assertEqual(spec.first_clause_max_chars, DEFAULT_FIRST_CLAUSE_MAX_CHARS)
        self.assertEqual(spec.clause_max_chars, DEFAULT_CLAUSE_MAX_CHARS)
        self.assertAlmostEqual(spec.audio_temperature, DEFAULT_AUDIO_TEMPERATURE, places=6)
        self.assertAlmostEqual(spec.audio_rep_penalty, DEFAULT_AUDIO_REPETITION_PENALTY, places=6)
        self.assertEqual(spec.audio_rep_window, DEFAULT_AUDIO_REPETITION_WINDOW)
        self.assertAlmostEqual(spec.text_rep_penalty, DEFAULT_TEXT_REPETITION_PENALTY, places=6)
        self.assertEqual(spec.backend, DEFAULT_BACKEND)
        self.assertEqual(spec.precision, DEFAULT_PRECISION)
        self.assertEqual(spec.loop_depth, DEFAULT_LOOP_DEPTH)
        self.assertEqual(spec.live_mic_conditioner, DEFAULT_LIVE_MIC_CONDITIONER)

        with self.assertRaises(FrozenInstanceError):
            spec.speak_mode = "clause-audio"  # type: ignore[misc]

    def test_legacy_champion_dict_backward_compatibility(self) -> None:
        # Round 0 / Round 11 champions omit speak_mode, backend, precision, loop_depth, live_mic_conditioner
        legacy_empty = P1aRunSpec.from_champion_dict(None)
        self.assertEqual(legacy_empty, P1aRunSpec())

        legacy_r11 = P1aRunSpec.from_champion_dict({"label": "Round11_RSI_GatesOnly_Promoted", "round_id": 11})
        self.assertEqual(legacy_r11.speak_mode, "interleaved")
        self.assertEqual(legacy_r11.first_clause_max_chars, 12)
        self.assertEqual(legacy_r11.clause_max_chars, 28)
        self.assertEqual(legacy_r11.backend, "auto")
        self.assertEqual(legacy_r11.precision, "f16")
        self.assertEqual(legacy_r11.loop_depth, 1)
        self.assertFalse(legacy_r11.allow_experimental_loop)
        self.assertEqual(legacy_r11.max_loop_passes, 2)
        self.assertEqual(legacy_r11.decision_base_url, "http://127.0.0.1:3425")
        self.assertEqual(legacy_r11.decision_model, "devnas/spark-nv35/nemotron-3.5-decision-8b")
        self.assertEqual(legacy_r11.tool_routing_mode, "unified-pre-speak")
        self.assertIsNone(legacy_r11.escalation_base_url)
        self.assertEqual(legacy_r11.escalation_model, "auto/deepseek-flash")
        self.assertEqual(legacy_r11.escalation_first_clause_timeout_ms, 6000)
        self.assertEqual(legacy_r11.escalation_total_timeout_ms, 30000)
        self.assertEqual(legacy_r11.escalation_max_chars, 450)
        self.assertFalse(legacy_r11.no_escalation_filler)
        self.assertIsNone(legacy_r11.bc_cooldown_chunks)
        self.assertTrue(legacy_r11.live_mic_conditioner)

        # Legacy text_repetition_penalty alias is also accepted
        legacy_alias = P1aRunSpec.from_champion_dict({"text_repetition_penalty": 1.15})
        self.assertAlmostEqual(legacy_alias.text_rep_penalty, 1.15, places=6)

    def test_m3_livemic_champion_precedence_and_overrides(self) -> None:
        champ = {
            "label": "V19_M3_ClauseAudio_LiveMic_Promoted",
            "speak_mode": "interleaved",
            "first_clause_max_chars": 12,
            "inference_defaults": {
                "speak_mode": "clause-audio",
                "first_clause_max_chars": 16,
                "clause_max_chars": 28,
                "audio_temperature": 0.35,
                "audio_rep_penalty": 1.25,
                "audio_rep_window": 48,
                "text_rep_penalty": 1.12,
                "backend": "metal",
                "precision": "f16",
                "loop_depth": 2,
                "live_mic_conditioner": False,
            },
        }
        spec = resolve_champion_run_spec(champ)
        # Nested inference_defaults wins over top-level keys
        self.assertEqual(spec.speak_mode, "clause-audio")
        self.assertEqual(spec.first_clause_max_chars, 16)
        self.assertEqual(spec.clause_max_chars, 28)
        self.assertAlmostEqual(spec.audio_temperature, 0.35, places=6)
        self.assertAlmostEqual(spec.audio_rep_penalty, 1.25, places=6)
        self.assertEqual(spec.audio_rep_window, 48)
        self.assertAlmostEqual(spec.text_rep_penalty, 1.12, places=6)
        self.assertEqual(spec.loop_depth, 2)
        self.assertFalse(spec.live_mic_conditioner)

        # resolve_champion_inference_defaults stays aligned with P1aRunSpec
        as_dict = resolve_champion_inference_defaults(champ)
        self.assertEqual(as_dict, spec.to_champion_inference_defaults())

        # Explicit overrides win over champion fields; None overrides are ignored
        overridden = resolve_champion_run_spec(
            champ,
            precision="f32",
            text_repetition_penalty=1.18,
            speak_mode=None,
        )
        self.assertEqual(overridden.speak_mode, "clause-audio")
        self.assertEqual(overridden.precision, "f32")
        self.assertAlmostEqual(overridden.text_rep_penalty, 1.18, places=6)

        resolved_default = resolve_run_spec(None, speak_mode="clause-audio")
        self.assertEqual(resolved_default.speak_mode, "clause-audio")
        self.assertEqual(resolved_default.precision, "f16")

    def test_validation_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            P1aRunSpec(speak_mode="bad-mode")
        with self.assertRaises(ValueError):
            P1aRunSpec(backend="cuda")
        with self.assertRaises(ValueError):
            P1aRunSpec(precision="bf16")
        with self.assertRaises(ValueError):
            P1aRunSpec(first_clause_max_chars=0)
        with self.assertRaises(ValueError):
            P1aRunSpec(clause_max_chars=0)
        with self.assertRaises(ValueError):
            P1aRunSpec(audio_temperature=-0.1)
        with self.assertRaises(ValueError):
            P1aRunSpec(audio_rep_penalty=0.0)
        with self.assertRaises(ValueError):
            P1aRunSpec(audio_rep_window=-1)
        with self.assertRaises(ValueError):
            P1aRunSpec(text_rep_penalty=0.0)
        with self.assertRaises(ValueError):
            P1aRunSpec(loop_depth=0)

    def test_cli_args_alignment_with_rust_eval_and_serve(self) -> None:
        spec = P1aRunSpec(
            speak_mode="clause-audio",
            first_clause_max_chars=12,
            clause_max_chars=28,
            audio_temperature=0.4,
            audio_rep_penalty=1.2,
            audio_rep_window=64,
            text_rep_penalty=1.1,
            backend="metal",
            precision="f16",
            loop_depth=1,
            live_mic_conditioner=False,
        )
        eval_args = spec.to_eval_cli_args(seed=20261225)
        self.assertEqual(
            eval_args,
            [
                "--backend", "metal",
                "--precision", "f16",
                "--audio-temperature", "0.4",
                "--audio-rep-penalty", "1.2",
                "--audio-rep-window", "64",
                "--text-rep-penalty", "1.1",
                "--speak-mode", "clause-audio",
                "--first-clause-max-chars", "12",
                "--clause-max-chars", "28",
                "--decision-base-url", "http://127.0.0.1:3425",
                "--decision-model", "devnas/spark-nv35/nemotron-3.5-decision-8b",
                "--tool-routing-mode", "unified-pre-speak",
                "--escalation-model", "auto/deepseek-flash",
                "--escalation-first-clause-timeout-ms", "6000",
                "--escalation-total-timeout-ms", "30000",
                "--escalation-max-chars", "450",
                "--seed", "20261225",
            ],
        )
        # Offline eval-p1a MUST never include live-mic flag or experimental loop flags for loop_depth=1
        self.assertNotIn("--no-live-mic-conditioner", eval_args)
        self.assertNotIn("--allow-experimental-loop", eval_args)
        self.assertNotIn("--escalation-base-url", eval_args)
        self.assertNotIn("--no-escalation-filler", eval_args)
        self.assertNotIn("--bc-cooldown-chunks", eval_args)

        serve_args = spec.to_serve_cli_args(seed=20261225)
        self.assertIn("--no-live-mic-conditioner", serve_args)
        self.assertNotIn("--allow-experimental-loop", serve_args)

        # Experimental loop_depth > 1 emits both Rust flags; live_mic_conditioner=True omits --no-live-mic-conditioner
        loop_spec = spec.with_overrides(loop_depth=2, live_mic_conditioner=True)
        loop_eval = loop_spec.to_eval_cli_args()
        self.assertIn("--allow-experimental-loop", loop_eval)
        self.assertIn("--max-loop-passes", loop_eval)
        self.assertEqual(loop_eval[loop_eval.index("--max-loop-passes") + 1], "2")
        self.assertNotIn("--seed", loop_eval)

        srv = ServeP1aServer(
            Path("m"),
            Path("g"),
            run_spec=spec.with_overrides(loop_depth=2, live_mic_conditioner=False),
            binary=Path("bin/lfm3-duplex"),
            port=12349,
            seed=77,
        )
        srv_cmd = srv.build_command()
        self.assertIn("serve-p1a", srv_cmd)
        self.assertIn("--speak-mode", srv_cmd)
        self.assertIn("clause-audio", srv_cmd)
        self.assertIn("--no-live-mic-conditioner", srv_cmd)
        self.assertIn("--allow-experimental-loop", srv_cmd)
        self.assertEqual(srv_cmd[srv_cmd.index("--max-loop-passes") + 1], "2")
        self.assertEqual(srv_cmd[srv_cmd.index("--seed") + 1], "77")


class TestPureMemoryParetoDecision(unittest.TestCase):
    def test_pure_memory_modules_have_zero_io_or_ml_imports(self) -> None:
        banned_imports = {
            "subprocess",
            "urllib",
            "socket",
            "http",
            "os",
            "pathlib",
            "shutil",
            "tempfile",
            "torch",
            "numpy",
            "wave",
        }
        for fname in ("p1a_run_spec.py", "reward_pack.py", "pareto_decision.py"):
            path = RSI_DIR / fname
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".", 1)[0]
                        self.assertNotIn(root_mod, banned_imports, f"{fname} must not import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_mod = node.module.split(".", 1)[0]
                    self.assertNotIn(root_mod, banned_imports, f"{fname} must not import from {node.module}")
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, {"open", "print"}, f"{fname} must remain pure zero-I/O")

    def test_hard_guardrails_boundary_failures_force_rollback(self) -> None:
        cases = [
            ("guardrail_pass", lambda b: b["e01_e10"].__setitem__("guardrail_pass", False)),
            ("idle_wait", lambda b: b["e01_e10"].__setitem__("idle_wait_false_speak_rate", 0.0101)),
            ("side_talk_win", lambda b: b["e01_e10"].__setitem__("side_talk_win_false_speak_rate", 0.0201)),
            ("barge_in_ms", lambda b: b["e01_e10"].__setitem__("barge_in_yield_ms_p95", 320.1)),
            ("rtf_p95", lambda b: b["e01_e10"].__setitem__("rtf_p95", 0.5001)),
            ("text_qa", lambda b: b["aux"].__setitem__("text_qa_passed", 6)),
            ("gibberish", lambda b: b["aux"].__setitem__("gibberish_count", 1)),
            ("voiced_active", lambda b: b["e01_e10"].__setitem__("voiced_active", 6)),
        ]
        ch_b = _base_blind()
        ch_c = _base_canary()
        ca_c = dict(ch_c, composite_canary=0.9000, timing_score=0.9900)
        for name, mutate in cases:
            ca_b = json.loads(json.dumps(ch_b))
            mutate(ca_b)
            verdict = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c)
            self.assertEqual(verdict["decision"], "ROLLED_BACK", f"case {name} should roll back")
            self.assertFalse(verdict["hard_guardrails_passed"], f"case {name} should fail hard guardrails")

        # Exact boundary ceilings pass hard guardrails
        ca_edge = json.loads(json.dumps(ch_b))
        ca_edge["e01_e10"]["idle_wait_false_speak_rate"] = 0.01
        ca_edge["e01_e10"]["side_talk_win_false_speak_rate"] = 0.02
        ca_edge["e01_e10"]["barge_in_yield_ms_p95"] = 320.0
        ca_edge["e01_e10"]["rtf_p95"] = 0.50
        self.assertEqual(check_hard_guardrails(ca_edge["e01_e10"], ca_edge["aux"], ch_b["e01_e10"]), [])

    def test_zero_regression_tolerance_failures_force_rollback(self) -> None:
        cases = [
            ("e01_cer", lambda b: b["e01_e10"].__setitem__("align_cer_mean", 0.3201)),
            ("all10_cer", lambda b: b["aux"].__setitem__("all10_align_cer", 0.2701)),
            ("tts5_cer", lambda b: b["aux"].__setitem__("tts5_align_cer", 0.2001)),
            ("silence_f1", lambda b: b["e01_e10"].__setitem__("silence_f1", 0.8943)),
            ("e09_asr", lambda b: b["aux"].__setitem__("e09_asr_cer", 0.2001)),
            ("bc_overtalk", lambda b: b["e01_e10"].__setitem__("bc_overtalk", 1)),
        ]
        ch_b = _base_blind()
        ch_c = _base_canary()
        ca_c = dict(ch_c, composite_canary=0.8800)
        for name, mutate in cases:
            ca_b = json.loads(json.dumps(ch_b))
            mutate(ca_b)
            verdict = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c)
            self.assertEqual(verdict["decision"], "ROLLED_BACK", f"case {name} should roll back")
            self.assertTrue(verdict["hard_guardrails_passed"], f"case {name} should still pass hard guardrails")
            self.assertFalse(verdict["zero_regression_passed"], f"case {name} should fail zero-regression")

        # Within tolerance (+0.020 CER, -0.010 silence_f1) passes zero-regression
        ca_tol = json.loads(json.dumps(ch_b))
        ca_tol["e01_e10"]["align_cer_mean"] = 0.3200
        ca_tol["aux"]["all10_align_cer"] = 0.2700
        ca_tol["aux"]["tts5_align_cer"] = 0.2000
        ca_tol["e01_e10"]["silence_f1"] = 0.8944
        ca_tol["aux"]["e09_asr_cer"] = 0.2000
        self.assertEqual(check_zero_regression(ch_b["e01_e10"], ch_b["aux"], ca_tol["e01_e10"], ca_tol["aux"]), [])

    def test_multi_axis_pareto_promotion_full_and_gates_only(self) -> None:
        ch_b = _base_blind()
        ch_c = _base_canary()

        # 1. Blind composite improves >= +0.010 with flat canary:
        #    full / backbone-only (weight-changing) -> PENDING_HUMAN_SIGNOFF (never auto-PROMOTED!)
        ca_b_gain = json.loads(json.dumps(ch_b))
        ca_b_gain["e01_e10"]["bc_span_hits"] = 4
        ca_b_gain["e01_e10"]["align_cer_mean"] = 0.2400
        ca_b_gain["aux"]["all10_align_cer"] = 0.2000
        for weight_mode in WEIGHT_CHANGE_MODES:
            v_blind = evaluate_pareto_promotion(ch_b, ca_b_gain, ch_c, dict(ch_c), mode=weight_mode)
            self.assertEqual(v_blind["decision"], DECISION_PENDING_HUMAN_SIGNOFF)
            self.assertTrue(v_blind["requires_human_blind_signoff"])
            self.assertGreaterEqual(v_blind["scores"]["delta_blind_composite"], 0.010)

        #    Non-weight modes (gates-only / harness-only) auto-promote to PROMOTED
        for auto_mode in AUTO_PROMOTABLE_MODES:
            v_auto = evaluate_pareto_promotion(ch_b, ca_b_gain, ch_c, dict(ch_c), mode=auto_mode)
            self.assertEqual(v_auto["decision"], DECISION_PROMOTED)
            self.assertFalse(v_auto["requires_human_blind_signoff"])

        # 2. Blind gain blocked if canary crashes > 0.010
        ca_c_crash = dict(ch_c, composite_canary=ch_c["composite_canary"] - 0.015)
        v_crash = evaluate_pareto_promotion(ch_b, ca_b_gain, ch_c, ca_c_crash, mode="full")
        self.assertEqual(v_crash["decision"], DECISION_ROLLED_BACK)
        self.assertFalse(v_crash["strict_improvement_passed"])

        # 3. Gates-only promotes on timing gain >= +0.015 without early_onset regression
        ca_c_timing = dict(ch_c, timing_score=0.9200, early_onset_count=1, composite_canary=ch_c["composite_canary"] - 0.015)
        v_g_ok = evaluate_pareto_promotion(ch_b, json.loads(json.dumps(ch_b)), ch_c, ca_c_timing, mode="gates-only")
        self.assertEqual(v_g_ok["decision"], DECISION_PROMOTED)
        self.assertFalse(v_g_ok["requires_human_blind_signoff"])

        # 4. Gates-only rejects timing gain if early_onset_count regressed
        ca_c_early_bad = dict(ca_c_timing, early_onset_count=3)
        v_g_bad = evaluate_pareto_promotion(ch_b, json.loads(json.dumps(ch_b)), ch_c, ca_c_early_bad, mode="gates-only")
        self.assertEqual(v_g_bad["decision"], DECISION_ROLLED_BACK)
        self.assertFalse(v_g_bad["strict_improvement_passed"])

    def test_single_source_thx02_and_judge_health_contracts(self) -> None:
        import multi_axis_judge
        import pareto_decision
        import promotion_gate
        import magpie_client

        # 1. Single-source judge health & tier classification (no duplicate copies)
        self.assertIs(multi_axis_judge.summarize_judge_health, pareto_decision.summarize_judge_health)
        self.assertIs(promotion_gate.summarize_judge_health, pareto_decision.summarize_judge_health)
        self.assertIs(magpie_client.classify_chat_model_tier, pareto_decision.classify_judge_backend_tier)
        self.assertFalse(hasattr(pareto_decision, "summarize_judge_health_records"))

        # Verify summarize_judge_health pure in-memory behavior on mixed records
        health_ok = summarize_judge_health([
            {"family": "multi_constraint_qa", "axis2": {"judge_backend": "auto/deepseek-v4.1-flash"}},
            {"family": "hard_noise_idle", "axis2": {"judge_backend": "heuristic"}},
        ])
        self.assertTrue(health_ok["semantic_score_comparable"])
        self.assertEqual(health_ok["dominant_judge_backend"], "auto/deepseek-v4.1-flash")

        # 2. ParetoThresholds MUST NOT duplicate THX-02 thresholds
        t = ParetoThresholds()
        for legacy_attr in ("max_acoustic_cont_drop", "max_acoustic_nat_drop", "min_acoustic_win_rate"):
            self.assertFalse(hasattr(t, legacy_attr), f"Duplicate THX-02 threshold {legacy_attr} must be removed")

        # 3. check_acoustic_gate consumes authoritative THX-02 passed/comparable verbatim (no secondary recompute)
        custom_pass_verdict = {
            "dsp_guardrails": {"passed": True, "failures": []},
            "thx02_verdict": {
                "status": "ok",
                "comparable": True,
                "passed": True,
                # Even if custom THX-02 thresholds allowed delta_cont=-0.25, pareto MUST trust authoritative verdict
                "delta_cont": -0.25,
                "cand_cont_win_rate": 0.35,
            },
        }
        res_pass = check_acoustic_gate(custom_pass_verdict)
        self.assertTrue(res_pass["passed"])
        self.assertTrue(res_pass["thx02_comparable"])

        custom_fail_verdict = {
            "dsp_guardrails": {"passed": True, "failures": []},
            "thx02_verdict": {
                "status": "ok",
                "comparable": True,
                "passed": False,
                "delta_cont": 0.0,
                "cand_cont_win_rate": 0.50,
                "reasons": ["thx02_custom_strict_threshold_failed"],
            },
        }
        res_fail = check_acoustic_gate(custom_fail_verdict)
        self.assertFalse(res_fail["passed"])
        self.assertTrue(any("thx02_custom_strict_threshold_failed" in f for f in res_fail["failures"]))

    def test_judge_drift_warning_and_non_comparable_guard(self) -> None:
        ch_b = _base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ch_c = _base_canary()
        ca_c_drifted = dict(
            ch_c,
            dominant_judge_backend="auto/hy4-flash-free",
            semantic_score_comparable=False,
            semantic_score=0.9500,
            composite_canary=0.8680,
        )
        comp, warns = evaluate_judge_comparability(ch_c, ca_c_drifted)
        self.assertFalse(comp)
        self.assertTrue(any("JUDGE_DRIFT_WARNING" in w for w in warns))

        # Semantic-only gain under drifted judge is blocked
        verdict = evaluate_pareto_promotion(ch_b, ca_b, ch_c, ca_c_drifted, mode="full")
        self.assertEqual(verdict["decision"], "ROLLED_BACK")
        self.assertFalse(verdict["semantic_score_comparable"])
        self.assertTrue(any("JUDGE_DRIFT_WARNING" in w for w in verdict["judge_drift_warnings"]))

        # Objective blind gain still passes automated gates (enters PENDING_HUMAN_SIGNOFF for full) with drift warning
        ca_b_obj = json.loads(json.dumps(ch_b))
        ca_b_obj["e01_e10"]["bc_span_hits"] = 4
        ca_b_obj["e01_e10"]["align_cer_mean"] = 0.2400
        ca_b_obj["aux"]["all10_align_cer"] = 0.2000
        verdict_obj = evaluate_pareto_promotion(ch_b, ca_b_obj, ch_c, ca_c_drifted, mode="full")
        self.assertEqual(verdict_obj["decision"], DECISION_PENDING_HUMAN_SIGNOFF)
        self.assertFalse(verdict_obj["semantic_score_comparable"])
        self.assertTrue(any("JUDGE_DRIFT_WARNING" in w for w in verdict_obj["reasons"]))

    def test_historical_regression_blocks_multi_round_creeping_drift(self) -> None:
        # Round 0 historical anchor has all10_align_cer=0.2500 and silence_f1=0.9100
        round0_anchor = {
            "label": "Round0_V14c_Anchor",
            "locked_blind_metrics": _base_blind(),
        }
        round0_anchor["locked_blind_metrics"]["e01_e10"]["silence_f1"] = 0.9100
        round0_anchor["locked_blind_metrics"]["aux"]["all10_align_cer"] = 0.2500

        # Active champion already drifted slightly (+0.015 CER, -0.006 silence_f1)
        champ_b = _base_blind()
        champ_b["e01_e10"]["silence_f1"] = 0.9040
        champ_b["aux"]["all10_align_cer"] = 0.2650

        # Candidate drifts another +0.012 CER (within +0.02 single-step vs champion: 0.2770 <= 0.2850),
        # but cumulatively +0.027 worse than Round0 anchor (0.2770 > 0.2500 + 0.0200)!
        cand_b = json.loads(json.dumps(champ_b))
        cand_b["aux"]["all10_align_cer"] = 0.2770
        ch_c = _base_canary()
        ca_c = dict(ch_c, composite_canary=0.8200)

        # Without historical baselines, single-step check would pass automated gates (PENDING_HUMAN_SIGNOFF for full)
        v_no_hist = evaluate_pareto_promotion(champ_b, cand_b, ch_c, ca_c)
        self.assertEqual(v_no_hist["decision"], DECISION_PENDING_HUMAN_SIGNOFF)
        self.assertTrue(v_no_hist["historical_regression_passed"])

        # With historical baseline anchor, cumulative drift is intercepted!
        hist_errs = check_historical_regression(cand_b, [round0_anchor])
        self.assertTrue(any("Round0_V14c_Anchor" in e and "all10 align_cer" in e for e in hist_errs))

        v_hist = evaluate_pareto_promotion(
            champ_b,
            cand_b,
            ch_c,
            ca_c,
            historical_baselines=[round0_anchor],
        )
        self.assertEqual(v_hist["decision"], "ROLLED_BACK")
        self.assertFalse(v_hist["historical_regression_passed"])
        self.assertFalse(v_hist["zero_regression_passed"])
        self.assertTrue(any("historical regression vs Round0_V14c_Anchor" in r for r in v_hist["reasons"]))

        # Historical silence_f1 cumulative drop is also intercepted
        cand_sil = json.loads(json.dumps(champ_b))
        cand_sil["e01_e10"]["silence_f1"] = 0.8960  # -0.008 vs champ (ok), -0.014 vs Round0 (blocked!)
        v_sil = evaluate_pareto_promotion(
            champ_b,
            cand_sil,
            ch_c,
            ca_c,
            historical_baselines=[round0_anchor],
        )
        self.assertEqual(v_sil["decision"], "ROLLED_BACK")
        self.assertFalse(v_sil["historical_regression_passed"])

    def test_aggregate_paired_e01_seed_runs_median_cer_and_worst_case_guardrails(self) -> None:
        seed_runs = [
            {
                "seed": PAIRED_LOCKED_EVAL_SEEDS[0],
                "guardrail_pass": True,
                "composite_v9": 0.84,
                "voiced_active": 7,
                "voiced_total": 7,
                "silence_f1": 0.92,
                "false_speak_rate": 0.01,
                "idle_wait_false_speak_rate": 0.0,
                "side_talk_win_false_speak_rate": 0.0,
                "e05_legit_asst_recall": 0.50,
                "bc_span_hits": 4,
                "bc_span_total": 4,
                "bc_overtalk": 0,
                "barge_in_yield_chunks_mean": 1.0,
                "barge_in_yield_ms_p95": 160.0,
                "align_cer_mean": 0.52,  # single-seed outlier
                "exact_eos_rate": 1.0,
                "rtf_overall_mean": 0.12,
                "rtf_p95": 0.21,
                "ttfa_first_audio_ms_mean": 220.0,
                "wall_seconds": 10.0,
            },
            {
                "seed": PAIRED_LOCKED_EVAL_SEEDS[1],
                "guardrail_pass": True,
                "composite_v9": 0.86,
                "voiced_active": 7,
                "voiced_total": 7,
                "silence_f1": 0.94,
                "false_speak_rate": 0.01,
                "idle_wait_false_speak_rate": 0.005,
                "side_talk_win_false_speak_rate": 0.01,
                "e05_legit_asst_recall": 0.50,
                "bc_span_hits": 4,
                "bc_span_total": 4,
                "bc_overtalk": 1,
                "barge_in_yield_chunks_mean": 1.0,
                "barge_in_yield_ms_p95": 240.0,
                "align_cer_mean": 0.14,
                "exact_eos_rate": 1.0,
                "rtf_overall_mean": 0.13,
                "rtf_p95": 0.27,
                "ttfa_first_audio_ms_mean": 230.0,
                "wall_seconds": 11.0,
            },
            {
                "seed": PAIRED_LOCKED_EVAL_SEEDS[2],
                "guardrail_pass": False,  # single seed guardrail fail must propagate
                "composite_v9": 0.85,
                "voiced_active": 6,
                "voiced_total": 7,
                "silence_f1": 0.93,
                "false_speak_rate": 0.01,
                "idle_wait_false_speak_rate": 0.0,
                "side_talk_win_false_speak_rate": 0.0,
                "e05_legit_asst_recall": 0.50,
                "bc_span_hits": 3,
                "bc_span_total": 4,
                "bc_overtalk": 0,
                "barge_in_yield_chunks_mean": 1.0,
                "barge_in_yield_ms_p95": 160.0,
                "align_cer_mean": 0.16,
                "exact_eos_rate": 1.0,
                "rtf_overall_mean": 0.14,
                "rtf_p95": 0.22,
                "ttfa_first_audio_ms_mean": 225.0,
                "wall_seconds": 12.0,
            },
        ]
        m = aggregate_paired_e01_seed_runs(
            seed_runs,
            PAIRED_LOCKED_EVAL_SEEDS,
            text_repetition_penalty=1.1,
            primary_preds_path="preds.jsonl",
            primary_samples_dir="samples",
        )
        # Median filters 0.52 outlier -> 0.16
        self.assertAlmostEqual(m["align_cer_mean"], 0.16, places=4)
        self.assertEqual(m["align_cer_per_seed"], [0.52, 0.14, 0.16])
        # Guardrails stay strict worst-case across all seeds
        self.assertFalse(m["guardrail_pass"])
        self.assertEqual(m["voiced_active"], 6)
        self.assertAlmostEqual(m["idle_wait_false_speak_rate"], 0.005, places=4)
        self.assertAlmostEqual(m["side_talk_win_false_speak_rate"], 0.01, places=4)
        self.assertEqual(m["bc_overtalk"], 1)
        self.assertAlmostEqual(m["barge_in_yield_ms_p95"], 240.0, places=2)
        self.assertAlmostEqual(m["rtf_p95"], 0.27, places=4)
        self.assertAlmostEqual(m["ttfa_first_audio_ms_mean"], 225.0, places=2)
        self.assertAlmostEqual(m["ttfa_first_audio_ms_p95"], 230.0, places=2)
        self.assertAlmostEqual(m["wall_seconds"], 33.0, places=2)

    def test_ttfa_hard_guardrail_zero_regression_and_historical_regression(self) -> None:
        thresholds = ParetoThresholds()
        # Healthy V14c / R20 empirical baselines (138-280 ms) MUST pass default TTFA gates cleanly.
        self.assertGreaterEqual(thresholds.max_ttfa_first_audio_ms_p95, 350.0)
        self.assertLessEqual(thresholds.max_ttfa_first_audio_ms_p95, 450.0)
        self.assertGreaterEqual(thresholds.max_ttfa_regression_ms, 40.0)
        self.assertLessEqual(thresholds.max_ttfa_regression_ms, 80.0)

        ch_b = _base_blind()
        ch_b["e01_e10"]["ttfa_first_audio_ms_mean"] = 140.0
        ch_b["e01_e10"]["ttfa_first_audio_ms_p95"] = 220.0
        ch_c = _base_canary()
        ca_c_gain = dict(ch_c, composite_canary=0.7900)

        # 1. Healthy V14c/R20 candidate within jitter (+20 ms) passes TTFA hard guardrail & regression
        ca_ok = json.loads(json.dumps(ch_b))
        ca_ok["e01_e10"]["ttfa_first_audio_ms_mean"] = 155.0
        ca_ok["e01_e10"]["ttfa_first_audio_ms_p95"] = 240.0
        self.assertEqual(check_hard_guardrails(ca_ok["e01_e10"], ca_ok["aux"], ch_b["e01_e10"]), [])
        self.assertEqual(
            check_zero_regression(ch_b["e01_e10"], ch_b["aux"], ca_ok["e01_e10"], ca_ok["aux"]),
            [],
        )
        v_ok = evaluate_pareto_promotion(ch_b, ca_ok, ch_c, ca_c_gain, mode="gates-only")
        self.assertEqual(v_ok["decision"], DECISION_PROMOTED)

        # 2. Absolute TTFA p95 ceiling exceeded (> max_ttfa_first_audio_ms_p95) -> hard guardrail ROLLED_BACK
        ca_cap = json.loads(json.dumps(ch_b))
        ca_cap["e01_e10"]["ttfa_first_audio_ms_mean"] = 310.0
        ca_cap["e01_e10"]["ttfa_first_audio_ms_p95"] = thresholds.max_ttfa_first_audio_ms_p95 + 15.0
        hard_errs = check_hard_guardrails(ca_cap["e01_e10"], ca_cap["aux"], ch_b["e01_e10"])
        self.assertTrue(any("ttfa_first_audio_ms_p95" in e for e in hard_errs))
        v_cap = evaluate_pareto_promotion(ch_b, ca_cap, ch_c, ca_c_gain, mode="gates-only")
        self.assertEqual(v_cap["decision"], DECISION_ROLLED_BACK)
        self.assertFalse(v_cap["hard_guardrails_passed"])

        # 3. Single-step TTFA regression vs champion (> max_ttfa_regression_ms, even if under hard cap)
        ca_reg = json.loads(json.dumps(ch_b))
        ca_reg["e01_e10"]["ttfa_first_audio_ms_mean"] = 160.0
        ca_reg["e01_e10"]["ttfa_first_audio_ms_p95"] = 220.0 + thresholds.max_ttfa_regression_ms + 10.0
        reg_errs = check_zero_regression(ch_b["e01_e10"], ch_b["aux"], ca_reg["e01_e10"], ca_reg["aux"])
        self.assertTrue(any("ttfa_first_audio_ms_p95 regressed" in e for e in reg_errs))
        v_reg = evaluate_pareto_promotion(ch_b, ca_reg, ch_c, ca_c_gain, mode="gates-only")
        self.assertEqual(v_reg["decision"], DECISION_ROLLED_BACK)
        self.assertTrue(v_reg["hard_guardrails_passed"])
        self.assertFalse(v_reg["zero_regression_passed"])

        # 4. Multi-round cumulative TTFA creeping drift blocked by check_historical_regression
        round0 = {"label": "Round0_V14c_Anchor", "locked_blind_metrics": json.loads(json.dumps(ch_b))}
        round0["locked_blind_metrics"]["e01_e10"]["ttfa_first_audio_ms_mean"] = 138.0
        round0["locked_blind_metrics"]["e01_e10"]["ttfa_first_audio_ms_p95"] = 190.0

        # Active champion already drifted +35 ms vs Round0 (within 50 ms)
        ch_drifted = json.loads(json.dumps(ch_b))
        ch_drifted["e01_e10"]["ttfa_first_audio_ms_mean"] = 168.0
        ch_drifted["e01_e10"]["ttfa_first_audio_ms_p95"] = 225.0

        # Candidate drifts another +30 ms vs champion (ok single-step), but +65 ms vs Round0 (blocked!)
        ca_creep = json.loads(json.dumps(ch_drifted))
        ca_creep["e01_e10"]["ttfa_first_audio_ms_mean"] = 185.0
        ca_creep["e01_e10"]["ttfa_first_audio_ms_p95"] = 255.0
        hist_errs = check_historical_regression(ca_creep, [round0])
        self.assertTrue(any("Round0_V14c_Anchor" in e and "ttfa_first_audio_ms_p95" in e for e in hist_errs))
        v_hist = evaluate_pareto_promotion(
            ch_drifted,
            ca_creep,
            ch_c,
            ca_c_gain,
            mode="gates-only",
            historical_baselines=[round0],
        )
        self.assertEqual(v_hist["decision"], DECISION_ROLLED_BACK)
        self.assertFalse(v_hist["historical_regression_passed"])
        self.assertFalse(v_hist["zero_regression_passed"])


if __name__ == "__main__":
    unittest.main()
