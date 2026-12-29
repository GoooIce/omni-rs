#!/usr/bin/env python3
"""Pure in-memory unit tests for DSP prosody audit, debiased THX-02 gate, and Pareto integration.

Zero network calls, zero subprocesses, zero GPU/model weights.
"""

from __future__ import annotations

from array import array
import base64
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest
import wave

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from dsp_prosody_audit import (
    AcousticAuditMetrics,
    audit_wav_prosody,
    evaluate_dsp_hard_guardrails,
    render_pairwise_spectrogram_png,
)
from pareto_decision import (
    BARGE_IN_SCORER_VERSION,
    PAIRED_LOCKED_EVAL_SEEDS,
    derive_canary_eval_seeds,
    evaluate_pareto_promotion,
)
from promotion_gate import evaluate_acoustic_promotion_gate
from thx02_audio_gate import (
    AudioPairInput,
    _assert_anonymous_payload,
    _decode_score_1_5,
    evaluate_thx02_audio_gate,
)


def _synth_voiced_segment(
    dur_s: float,
    sr: int = 24000,
    f0_start: float = 190.0,
    f0_end: float = 165.0,
    amp: float = 0.22,
    fade_ms: float = 20.0,
) -> list[float]:
    n = int(round(dur_s * sr))
    fn = min(n // 4, max(1, int(round(fade_ms * sr / 1000.0)))) if fade_ms > 0.0 else 0
    out: list[float] = []
    phase = 0.0
    two_pi_over_sr = 2.0 * math.pi / float(sr)
    denom = float(max(1, n - 1))
    for i in range(n):
        f = f0_start + (f0_end - f0_start) * (i / denom)
        phase += two_pi_over_sr * f
        sig = 0.65 * math.sin(phase) + 0.25 * math.sin(2.0 * phase) + 0.10 * math.sin(3.0 * phase)
        env = 1.0
        if fn > 0:
            if i < fn:
                env = i / float(fn)
            elif i >= n - fn:
                env = (n - 1 - i) / float(fn)
        out.append(amp * env * sig)
    return out


def _synth_breath_pause(dur_s: float, sr: int = 24000, noise_amp: float = 1e-4, seed: int = 7) -> list[float]:
    rng = random.Random(seed)
    n = int(round(dur_s * sr))
    return [rng.gauss(0.0, noise_amp) for _ in range(n)]


def _synth_clean_multiclause(
    sr: int = 24000,
    amps: tuple[float, ...] = (0.22, 0.21, 0.22),
    pauses_s: tuple[float, ...] = (0.14, 0.15),
    digital_zero_pauses: bool = False,
    tail_silence_s: float = 0.08,
) -> list[float]:
    out = _synth_breath_pause(0.04, sr=sr, seed=1)
    for i, a in enumerate(amps):
        out.extend(_synth_voiced_segment(0.42, sr=sr, f0_start=200.0, f0_end=165.0, amp=a))
        if i < len(pauses_s):
            if digital_zero_pauses:
                out.extend([0.0] * int(round(pauses_s[i] * sr)))
            else:
                out.extend(_synth_breath_pause(pauses_s[i], sr=sr, seed=10 + i))
    if tail_silence_s > 0.0:
        out.extend(_synth_breath_pause(tail_silence_s, sr=sr, noise_amp=5e-5, seed=99))
    return out


def _write_wav(path: Path, pcm: list[float], sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = array("h", (max(-32767, min(32767, int(round(max(-1.0, min(1.0, x)) * 32767.0)))) for x in pcm))
    if struct.pack("=h", 1) != struct.pack("<h", 1):
        pcm16.byteswap()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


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


class TestDspProsodyAudit(unittest.TestCase):
    def test_clean_wav_24k_and_16k_metrics_and_guardrails_pass(self) -> None:
        pcm24 = _synth_clean_multiclause(sr=24000)
        pcm16 = _synth_clean_multiclause(sr=16000)
        with tempfile.TemporaryDirectory() as td:
            p24 = _write_wav(Path(td) / "clean24.wav", pcm24, sr=24000)
            p16 = _write_wav(Path(td) / "clean16.wav", pcm16, sr=16000)
            m24 = audit_wav_prosody(p24, text="今天天气不错，我们下午一起去公园散步吧。")
            m16 = audit_wav_prosody(p16, text="今天天气不错，我们下午一起去公园散步吧。")

        for m in (m24, m16):
            self.assertIsInstance(m, AcousticAuditMetrics)
            self.assertGreater(m.dur_s, 1.4)
            self.assertIsNotNone(m.chars_per_sec)
            self.assertGreater(m.chars_per_sec or 0.0, 5.0)
            self.assertEqual(m.n_segs, 3)
            self.assertEqual(m.n_pauses, 2)
            self.assertEqual(m.zero_gap_count, 0)
            self.assertAlmostEqual(m.zero_gap_total_ms, 0.0, places=2)
            self.assertFalse(m.clipping)
            self.assertFalse(m.tail_cutoff)
            self.assertLess(m.tail_50ms_db, -45.0)
            self.assertLess(m.seg_rms_std_db, 0.6)
            self.assertGreater(m.f0_med_hz, 150.0)
            self.assertLess(m.f0_med_hz, 220.0)
            self.assertGreater(m.final_drop_ratio, 0.5)

        guard = evaluate_dsp_hard_guardrails([m24], [m16])
        self.assertTrue(guard["passed"], guard)
        self.assertEqual(guard["failures"], [])

    def test_guardrails_catch_clipping_tail_cutoff_zero_gaps_rms_drift_and_pause_cv(self) -> None:
        champ = audit_wav_prosody(_synth_clean_multiclause(sr=24000), sample_rate=24000)

        # 1. Clipping (peak >= 0.99)
        clipped_pcm = _synth_clean_multiclause(sr=24000)
        for idx in range(4000, 4020):
            clipped_pcm[idx] = 0.995
        m_clip = audit_wav_prosody(clipped_pcm, sample_rate=24000)
        self.assertTrue(m_clip.clipping)
        g_clip = evaluate_dsp_hard_guardrails([m_clip], [champ])
        self.assertFalse(g_clip["passed"])
        self.assertTrue(any("clipping" in f for f in g_clip["failures"]))

        # 2. Tail cutoff (> -45 dBFS in last 50ms)
        tail_pcm = _synth_clean_multiclause(sr=24000, tail_silence_s=0.0)
        # Replace final 60ms with full-level tone so tail_50ms_db >> -45 dBFS
        tail_pcm[-int(0.06 * 24000) :] = _synth_voiced_segment(0.06, sr=24000, amp=0.25, fade_ms=0.0)
        m_tail = audit_wav_prosody(tail_pcm, sample_rate=24000)
        self.assertTrue(m_tail.tail_cutoff)
        self.assertGreater(m_tail.tail_50ms_db, -45.0)
        g_tail = evaluate_dsp_hard_guardrails([m_tail], [champ])
        self.assertFalse(g_tail["passed"])
        self.assertTrue(any("tail_cutoff" in f for f in g_tail["failures"]))

        # 3. Digital zero-gap splice (>= 30ms exact zeros)
        zg_pcm = _synth_clean_multiclause(sr=24000, pauses_s=(0.08, 0.08), digital_zero_pauses=True)
        m_zg = audit_wav_prosody(zg_pcm, sample_rate=24000)
        self.assertEqual(m_zg.zero_gap_count, 2)
        self.assertGreater(m_zg.zero_gap_total_ms, 150.0)
        g_zg = evaluate_dsp_hard_guardrails([m_zg], [champ])
        self.assertFalse(g_zg["passed"])
        self.assertTrue(any("zero_gap" in f for f in g_zg["failures"]))

        # 4. Loudness drift across segments (seg_rms_std_db > 1.60 dB and > champ + 0.60 dB)
        drift_pcm = _synth_clean_multiclause(sr=24000, amps=(0.10, 0.35, 0.12))
        m_drift = audit_wav_prosody(drift_pcm, sample_rate=24000)
        self.assertGreater(m_drift.seg_rms_std_db, 1.60)
        g_drift = evaluate_dsp_hard_guardrails([m_drift], [champ])
        self.assertFalse(g_drift["passed"])
        self.assertTrue(any("seg_rms_std_db" in f for f in g_drift["failures"]))

        # 5. Severe pause CV fragmentation (> 0.60 and > champ + 0.20)
        frag_pcm = _synth_clean_multiclause(
            sr=24000,
            amps=(0.22, 0.22, 0.22, 0.22),
            pauses_s=(0.08, 0.65, 0.09),
        )
        m_frag = audit_wav_prosody(frag_pcm, sample_rate=24000)
        self.assertGreater(m_frag.pause_cv, 0.60)
        g_frag = evaluate_dsp_hard_guardrails([m_frag], [champ])
        self.assertFalse(g_frag["passed"])
        self.assertTrue(any("pause_cv" in f for f in g_frag["failures"]))

    def test_spectrogram_png_renderer_both_pil_and_stdlib_fallback(self) -> None:
        a = _synth_clean_multiclause(sr=24000)
        b = _synth_clean_multiclause(sr=24000, digital_zero_pauses=True)
        for force_stdlib in (False, True):
            uri = render_pairwise_spectrogram_png(
                a, b, sample_rate_a=24000, sample_rate_b=24000, width=240, row_height=64,
                force_stdlib_png=force_stdlib,
            )
            self.assertTrue(uri.startswith("data:image/png;base64,"))
            blob = base64.b64decode(uri.split(",", 1)[1])
            self.assertTrue(blob.startswith(b"\x89PNG\r\n\x1a\n"))
            # Parse PNG IHDR width/height directly
            w, h = struct.unpack(">II", blob[16:24])
            self.assertEqual(w, 240)
            self.assertEqual(h, 64 * 2 + 3)


class TestThx02AudioGate(unittest.TestCase):
    def test_score_zero_based_plus_one_calibration(self) -> None:
        self.assertAlmostEqual(_decode_score_1_5({"score": 0.0}, "q"), 1.0, places=6)
        self.assertAlmostEqual(_decode_score_1_5({"score": 2.5}, "q"), 3.5, places=6)
        self.assertAlmostEqual(_decode_score_1_5({"score": 4.0}, "q"), 5.0, places=6)
        # Probability expectation fallback when scalar `score` omitted
        prob_ans = {"probabilities": {"0": 0.0, "1": 0.0, "2": 0.5, "3": 0.5, "4": 0.0}}
        self.assertAlmostEqual(_decode_score_1_5(prob_ans, "q"), 3.5, places=6)

    def test_anonymity_guard_rejects_leaked_fields(self) -> None:
        with self.assertRaises(ValueError):
            _assert_anonymous_payload({"state": {"arm_name": "V19_Cand", "opt_1": {}}})
        with self.assertRaises(ValueError):
            _assert_anonymous_payload({"state": {"opt_1": {"ttfa_first_audio_ms": 180.0}}})

    def test_bidirectional_swap_debiasing_eliminates_position_bias(self) -> None:
        cand = _synth_clean_multiclause(sr=24000)
        champ = _synth_clean_multiclause(sr=24000, pauses_s=(0.16, 0.14))
        seen_payloads = []

        # Pathological 100% position-biased judge: ALWAYS picks opt_1 with high score regardless of audio
        def position_biased_transport(url: str, payload: dict, timeout_s: float):
            seen_payloads.append(payload)
            return (
                200,
                {
                    "model": "THX-02",
                    "latency_ms": 42.0,
                    "answers": {
                        "continuity_choice": {"choice": "opt_1", "probabilities": {"opt_1": 0.96, "opt_2": 0.04}},
                        "naturalness_choice": {"choice": "opt_1", "probabilities": {"opt_1": 0.92, "opt_2": 0.08}},
                        "opt_1_continuity": {"score": 3.8},  # 4.8 calibrated
                        "opt_2_continuity": {"score": 0.2},  # 1.2 calibrated
                        "opt_1_naturalness": {"score": 3.6},  # 4.6 calibrated
                        "opt_2_naturalness": {"score": 0.4},  # 1.4 calibrated
                    },
                },
                42.0,
            )

        verdict = evaluate_thx02_audio_gate(
            [AudioPairInput("p1", cand, champ, cand_sr=24000, champ_sr=24000)],
            transport=position_biased_transport,
        )
        self.assertEqual(len(seen_payloads), 2)  # mandatory forward + reverse
        # Verify anonymity across both requests (exclude opaque base64 PNG blob)
        for p in seen_payloads:
            sanitized = json.loads(json.dumps(p))
            sanitized["state"]["spectrogram"]["data"] = "<png>"
            raw_str = json.dumps(sanitized, ensure_ascii=False).lower()
            self.assertNotIn("candidate", raw_str)
            self.assertNotIn("champion", raw_str)
            self.assertNotIn("ttfa", raw_str)
            self.assertNotIn("rtf", raw_str)

        # Position bias must cancel EXACTLY to 0 delta, 3.0 mean, 0.50 tie win rate
        self.assertEqual(verdict.status, "ok")
        self.assertTrue(verdict.comparable)
        self.assertTrue(verdict.passed)
        self.assertAlmostEqual(verdict.cand_cont_mean, 3.0, places=4)
        self.assertAlmostEqual(verdict.champ_cont_mean, 3.0, places=4)
        self.assertAlmostEqual(verdict.delta_cont, 0.0, places=4)
        self.assertAlmostEqual(verdict.cand_cont_win_rate, 0.5, places=4)
        self.assertAlmostEqual(verdict.delta_nat, 0.0, places=4)
        self.assertAlmostEqual(verdict.cand_nat_win_rate, 0.5, places=4)

    def test_swap_invariance_and_unavailable_degraded_handling(self) -> None:
        good = _synth_clean_multiclause(sr=24000)
        bad = _synth_clean_multiclause(sr=24000, digital_zero_pauses=True)

        # Content-aware mock judge: scores by zero_gap_count in anonymous state
        def content_judge(url: str, payload: dict, timeout_s: float):
            z1 = payload["state"]["opt_1"]["zero_gap_count"]
            z2 = payload["state"]["opt_2"]["zero_gap_count"]
            s1 = 3.5 if z1 == 0 else 1.5  # 4.5 vs 2.5 after +1
            s2 = 3.5 if z2 == 0 else 1.5
            p1 = 0.85 if z1 < z2 else (0.15 if z1 > z2 else 0.50)
            return (
                200,
                {
                    "answers": {
                        "continuity_choice": {"choice": "opt_1" if p1 >= 0.5 else "opt_2", "probabilities": {"opt_1": p1, "opt_2": 1.0 - p1}},
                        "naturalness_choice": {"choice": "opt_1" if p1 >= 0.5 else "opt_2", "probabilities": {"opt_1": p1, "opt_2": 1.0 - p1}},
                        "opt_1_continuity": {"score": s1},
                        "opt_2_continuity": {"score": s2},
                        "opt_1_naturalness": {"score": s1 - 0.2},
                        "opt_2_naturalness": {"score": s2 - 0.2},
                    }
                },
                18.0,
            )

        v_ab = evaluate_thx02_audio_gate(
            [AudioPairInput("p1", good, bad, cand_sr=24000, champ_sr=24000)],
            transport=content_judge,
        )
        v_ba = evaluate_thx02_audio_gate(
            [AudioPairInput("p1", bad, good, cand_sr=24000, champ_sr=24000)],
            transport=content_judge,
        )
        self.assertTrue(v_ab.passed)
        self.assertFalse(v_ba.passed)
        self.assertAlmostEqual(v_ab.delta_cont, -v_ba.delta_cont, places=4)
        self.assertAlmostEqual(v_ab.cand_cont_mean, 4.5, places=4)
        self.assertAlmostEqual(v_ab.champ_cont_mean, 2.5, places=4)
        self.assertAlmostEqual(v_ab.cand_cont_win_rate, 1.0, places=4)
        self.assertAlmostEqual(v_ba.cand_cont_win_rate, 0.0, places=4)

        # Unavailable transport -> comparable=False, passed=False (never fabricate pass)
        def failing_transport(url: str, payload: dict, timeout_s: float):
            raise RuntimeError("connection refused")

        v_unavail = evaluate_thx02_audio_gate(
            [AudioPairInput("p1", good, bad, cand_sr=24000, champ_sr=24000)],
            transport=failing_transport,
        )
        self.assertEqual(v_unavail.status, "unavailable")
        self.assertFalse(v_unavail.comparable)
        self.assertFalse(v_unavail.passed)

        # Partial failure (2nd pair errors) -> status="degraded", comparable=False, passed=False
        call_n = {"n": 0}

        def flaky_transport(url: str, payload: dict, timeout_s: float):
            call_n["n"] += 1
            if call_n["n"] > 2:
                raise RuntimeError("timeout")
            return content_judge(url, payload, timeout_s)

        v_deg = evaluate_thx02_audio_gate(
            [
                AudioPairInput("p1", good, bad, cand_sr=24000, champ_sr=24000),
                AudioPairInput("p2", good, bad, cand_sr=24000, champ_sr=24000),
            ],
            transport=flaky_transport,
        )
        self.assertEqual(v_deg.status, "degraded")
        self.assertEqual(v_deg.n_pairs_valid, 1)
        self.assertFalse(v_deg.comparable)
        self.assertFalse(v_deg.passed)


class TestParetoAndPromotionGateAcousticIntegration(unittest.TestCase):
    def test_pareto_rejects_dsp_or_thx02_failure_and_enforces_human_signoff_by_mode(self) -> None:
        ch_b = _base_blind()
        ca_b = json.loads(json.dumps(ch_b))
        ca_b["e01_e10"]["bc_span_hits"] = 4
        ca_b["e01_e10"]["align_cer_mean"] = 0.2400
        ca_b["aux"]["all10_align_cer"] = 0.2000
        ch_c = _base_canary()
        ca_c = dict(ch_c, timing_score=0.9200, early_onset_count=1, composite_canary=0.7900)

        # 1. DSP hard guardrail failure -> REJECT
        v_dsp_fail = evaluate_pareto_promotion(
            ch_b, ca_b, ch_c, ca_c,
            mode="full",
            acoustic_gate_report={"dsp_guardrails": {"passed": False, "failures": ["dsp_clipping: 1/2"]}},
        )
        self.assertEqual(v_dsp_fail["decision"], "ROLLED_BACK")
        self.assertFalse(v_dsp_fail["acoustic_gate_passed"])
        self.assertFalse(v_dsp_fail["requires_human_blind_signoff"])

        # 2. THX-02 continuity regression -> REJECT
        v_thx_fail = evaluate_pareto_promotion(
            ch_b, ca_b, ch_c, ca_c,
            mode="full",
            acoustic_gate_report={
                "dsp_guardrails": {"passed": True, "failures": []},
                "thx02_verdict": {
                    "status": "ok",
                    "comparable": True,
                    "passed": False,
                    "delta_cont": -0.35,
                    "cand_cont_win_rate": 0.25,
                    "delta_nat": 0.05,
                    "cand_nat_win_rate": 0.55,
                },
            },
        )
        self.assertEqual(v_thx_fail["decision"], "ROLLED_BACK")
        self.assertFalse(v_thx_fail["acoustic_gate_passed"])

        # 3. THX-02 non-comparable -> REJECT (no silent pass)
        v_thx_uncomp = evaluate_pareto_promotion(
            ch_b, ca_b, ch_c, ca_c,
            mode="gates-only",
            acoustic_gate_report={
                "dsp_guardrails": {"passed": True, "failures": []},
                "thx02_verdict": {"status": "unavailable", "comparable": False, "passed": False, "reasons": ["down"]},
            },
        )
        self.assertEqual(v_thx_uncomp["decision"], "ROLLED_BACK")
        self.assertFalse(v_thx_uncomp["acoustic_gate_comparable"])

        # 4. Passing acoustic gate:
        passing_report = {
            "dsp_guardrails": {"passed": True, "failures": []},
            "thx02_verdict": {
                "status": "ok",
                "comparable": True,
                "passed": True,
                "delta_cont": 0.12,
                "cand_cont_win_rate": 0.65,
                "delta_nat": 0.08,
                "cand_nat_win_rate": 0.60,
            },
        }
        # Anti-Goodhart: full / backbone-only MUST enter PENDING_HUMAN_SIGNOFF (never auto-PROMOTED)
        for weight_mode in ("full", "backbone-only"):
            v_w = evaluate_pareto_promotion(
                ch_b, ca_b, ch_c, ca_c, mode=weight_mode, acoustic_gate_report=passing_report
            )
            self.assertEqual(v_w["decision"], "PENDING_HUMAN_SIGNOFF")
            self.assertTrue(v_w["acoustic_gate_passed"])
            self.assertTrue(v_w["requires_human_blind_signoff"], f"mode={weight_mode} must require signoff")
            self.assertIsNotNone(v_w["human_signoff_reason"])

        # Engineering / gates-only and harness-only can close automatically without human blind signoff
        for auto_mode in ("gates-only", "harness-only"):
            v_g = evaluate_pareto_promotion(
                ch_b, ca_b, ch_c, ca_c, mode=auto_mode, acoustic_gate_report=passing_report
            )
            self.assertEqual(v_g["decision"], "PROMOTED")
            self.assertTrue(v_g["acoustic_gate_passed"])
            self.assertFalse(v_g["requires_human_blind_signoff"])
            self.assertIsNone(v_g["human_signoff_reason"])

    def test_promotion_gate_directory_entry_end_to_end(self) -> None:
        clean = _synth_clean_multiclause(sr=24000)

        def ok_transport(url: str, payload: dict, timeout_s: float):
            return (
                200,
                {
                    "answers": {
                        "continuity_choice": {"choice": "opt_1", "probabilities": {"opt_1": 0.55, "opt_2": 0.45}},
                        "naturalness_choice": {"choice": "opt_1", "probabilities": {"opt_1": 0.52, "opt_2": 0.48}},
                        "opt_1_continuity": {"score": 3.2},
                        "opt_2_continuity": {"score": 3.1},
                        "opt_1_naturalness": {"score": 3.0},
                        "opt_2_naturalness": {"score": 3.0},
                    }
                },
                12.5,
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / "cand"
            champ_dir = root / "champ"
            _write_wav(cand_dir / "ep01.wav", clean, sr=24000)
            _write_wav(champ_dir / "ep01.wav", clean, sr=24000)
            out_json = root / "acoustic_gate_report.json"

            rep = evaluate_acoustic_promotion_gate(
                cand_dir,
                champ_dir,
                texts_by_id={"ep01": "今天测试跨句连贯性与自动声学门禁。"},
                thx02_transport=ok_transport,
                out_path=out_json,
            )
            self.assertTrue(rep["passed"])
            self.assertTrue(rep["comparable"])
            self.assertEqual(rep["n_paired_wavs"], 1)
            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(loaded["dsp_guardrails"]["passed"])
            self.assertTrue(loaded["thx02_verdict"]["passed"])

    def test_dsp_prosody_audit_supports_ieee_float32_wav_from_eval_p1a(self) -> None:
        clean = _synth_clean_multiclause(sr=24000)
        with tempfile.TemporaryDirectory() as td:
            f32_wav = Path(td) / "eval_p1a_f32.wav"
            data_bytes = struct.pack(f"<{len(clean)}f", *[float(x) for x in clean])
            header = struct.pack(
                "<4sI4s4sIHHIIHH4sI",
                b"RIFF",
                36 + len(data_bytes),
                b"WAVE",
                b"fmt ",
                16,
                3,  # WAVE_FORMAT_IEEE_FLOAT
                1,
                24000,
                24000 * 4,
                4,
                32,
                b"data",
                len(data_bytes),
            )
            f32_wav.write_bytes(header + data_bytes)
            m = audit_wav_prosody(f32_wav)
            self.assertGreater(m.dur_s, 1.0)
            self.assertEqual(m.zero_gap_count, 0)
            self.assertFalse(m.clipping)
            self.assertFalse(m.tail_cutoff)


if __name__ == "__main__":
    unittest.main()
