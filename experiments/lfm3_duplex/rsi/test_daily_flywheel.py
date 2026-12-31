#!/usr/bin/env python3
"""Offline unit tests for L1 daily flywheel consumer, feedback classifier & DifficultyGate exporter.

Zero network calls, zero subprocesses, zero third-party dependencies (runs cleanly on bare stdlib Python).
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

from daily_flywheel import (
    DEFAULT_PAIN_PAUSE_CV,
    DEFAULT_PAIN_SEG_RMS_STD_DB,
    assemble_flywheel_turns,
    classify_turn_feedback,
    consume_daily_flywheel,
    main as flywheel_cli_main,
)
from dsp_prosody_audit import DEFAULT_DSP_GUARDRAIL_THRESHOLDS
from test_acoustic_gate import _synth_clean_multiclause, _synth_voiced_segment, _write_wav


def _make_ht(dim: int = 2048, seed_val: float = 0.05) -> list[float]:
    return [round(seed_val + ((i % 17) - 8) * 0.001, 5) for i in range(dim)]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


class TestDailyFlywheelConsumer(unittest.TestCase):
    def test_end_to_end_turn_assembly_feedback_leakage_dedup_and_pain_points(self) -> None:
        events = [
            {"ts": "2026-12-29T10:00:00+00:00", "ws_epoch": 1, "event": "connected", "data": {"speak_mode": "clause-audio"}},
            # Turn 1: front_direct, long 3200ms playback interrupted with huge flush + next turn correction
            # -> negative_barge_in + route_misclassification_suspect
            {"ts": "2026-12-29T10:00:01+00:00", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                "turn_id": 1, "turn_epoch": 1, "user_text": "帮我算一下今年房贷利率差多少",
                "resolved_route": "front_direct", "raw_choice": "front_direct", "confidence": 0.61,
                "probabilities": {"front_direct": 0.61, "escalate_foreground": 0.39},
            }},
            {"ts": "2026-12-29T10:00:02+00:00", "ws_epoch": 1, "event": "clause_emit", "data": {
                "turn_id": 1, "clause_index": 1, "audio_ms": 1800, "text": "大概每年差一两千块钱吧，",
            }},
            {"ts": "2026-12-29T10:00:03+00:00", "ws_epoch": 1, "event": "clause_emit", "data": {
                "turn_id": 1, "clause_index": 2, "audio_ms": 1600, "text": "具体还要看银行的 API 接口和 LPR 报价。",
            }},
            {"ts": "2026-12-29T10:00:04+00:00", "ws_epoch": 1, "event": "barge_in", "data": {
                "turn_id": 1, "flush_playback": True, "flushed_samples": 24000, "turn_audio_ms": 3400,
            }},
            # Turn 2: explicit micro-feedback + correction ("不是，我问的是公积金，而且你慢点说，直接给结论")
            # followed by cooperative overlap on Turn 2!
            {"ts": "2026-12-29T10:00:05+00:00", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                "turn_id": 2, "turn_epoch": 2, "user_text": "不是，我问的是公积金，而且你慢点说，直接给结论",
                "resolved_route": "escalate_foreground", "raw_choice": "escalate_foreground", "confidence": 0.94,
                "probabilities": {"front_direct": 0.06, "escalate_foreground": 0.94},
            }},
            {"ts": "2026-12-29T10:00:05.500+00:00", "ws_epoch": 1, "event": "escalation_thinking_filler", "data": {
                "turn_epoch": 2, "text": "我来帮你算一下",
            }},
            {"ts": "2026-12-29T10:00:06+00:00", "ws_epoch": 1, "event": "clause_emit", "data": {
                "turn_id": 2, "clause_index": 1, "audio_ms": 1400, "text": "按最新利率算，三十年总共能省约六万块。",
            }},
            {"ts": "2026-12-29T10:00:07+00:00", "ws_epoch": 1, "event": "barge_in", "data": {
                "turn_id": 2, "flush_playback": True, "flushed_samples": 2400, "turn_audio_ms": 1400,
            }},
            # Turn 3: cooperative affirmative continuation ("对对，好的继续，然后呢")
            {"ts": "2026-12-29T10:00:07.500+00:00", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                "turn_id": 3, "turn_epoch": 3, "user_text": "对对，好的继续，然后呢",
                "resolved_route": "front_direct", "raw_choice": "front_direct", "confidence": 0.97,
                "probabilities": {"front_direct": 0.97, "escalate_foreground": 0.03},
            }},
            {"ts": "2026-12-29T10:00:08+00:00", "ws_epoch": 1, "event": "clause_emit", "data": {
                "turn_id": 3, "clause_index": 1, "audio_ms": 1100, "text": "接下来你需要准备身份证和贷款合同。",
            }},
            {"ts": "2026-12-29T10:00:09+00:00", "ws_epoch": 1, "event": "speak_done", "data": {
                "turn_id": 3, "reason": "UTTERANCE_EOS", "total_audio_ms": 1100,
            }},
            # Turn 4: backchannel false floor grab (backchannel fired, user stalls with "呃那个")
            {"ts": "2026-12-29T10:00:11+00:00", "ws_epoch": 1, "event": "backchannel", "data": {
                "chunk_index": 42, "p_bc": 0.81, "text": "嗯",
            }},
            {"ts": "2026-12-29T10:00:12+00:00", "ws_epoch": 1, "event": "user_asr", "data": {
                "turn_id": 4, "audio_ms": 650, "interrupted": True, "text": "呃那个",
            }},
            {"ts": "2026-12-29T10:00:12.200+00:00", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                "turn_id": 4, "turn_epoch": 4, "user_text": "呃那个",
                "resolved_route": "front_direct", "raw_choice": "front_direct", "confidence": 0.88,
                "probabilities": {"front_direct": 0.88, "escalate_foreground": 0.12},
            }},
            # Turn 5: duplicate user_text in same ws_epoch -> must be deduplicated out of dataset
            {"ts": "2026-12-29T10:00:15+00:00", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                "turn_id": 5, "turn_epoch": 5, "user_text": "对对，好的继续，然后呢！",
                "resolved_route": "front_direct", "raw_choice": "front_direct", "confidence": 0.96,
                "probabilities": {"front_direct": 0.96, "escalate_foreground": 0.04},
            }},
            # Turn 6: locked blind-benchmark leakage (E01-E10 / TTS01) -> MUST be blocked by leakage guard!
            {"ts": "2026-12-29T10:00:18+00:00", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                "turn_id": 6, "turn_epoch": 6, "user_text": "明天上午九点半在会议室开会，请大家提前把项目进度整理好。",
                "resolved_route": "front_direct", "raw_choice": "front_direct", "confidence": 0.95,
                "probabilities": {"front_direct": 0.95, "escalate_foreground": 0.05},
            }},
        ]

        route_features = [
            {
                "ts": "2026-12-29T10:00:01+00:00", "ws_epoch": 1, "turn_id": 1, "turn_epoch": 1,
                "user_text": "帮我算一下今年房贷利率差多少", "resolved_route": "front_direct",
                "probabilities": {"front_direct": 0.61, "escalate_foreground": 0.39}, "h_t": _make_ht(2048, 0.01),
            },
            {
                "ts": "2026-12-29T10:00:05+00:00", "ws_epoch": 1, "turn_id": 2, "turn_epoch": 2,
                "user_text": "不是，我问的是公积金，而且你慢点说，直接给结论", "resolved_route": "escalate_foreground",
                "probabilities": {"front_direct": 0.06, "escalate_foreground": 0.94}, "h_t": _make_ht(2048, 0.02),
            },
            {
                "ts": "2026-12-29T10:00:07.500+00:00", "ws_epoch": 1, "turn_id": 3, "turn_epoch": 3,
                "user_text": "对对，好的继续，然后呢", "resolved_route": "front_direct",
                "probabilities": {"front_direct": 0.97, "escalate_foreground": 0.03}, "h_t": _make_ht(2048, 0.03),
            },
            {
                "ts": "2026-12-29T10:00:12.200+00:00", "ws_epoch": 1, "turn_id": 4, "turn_epoch": 4,
                "user_text": "呃那个", "resolved_route": "front_direct",
                "probabilities": {"front_direct": 0.88, "escalate_foreground": 0.12}, "h_t": _make_ht(2048, 0.04),
            },
            {
                "ts": "2026-12-29T10:00:15+00:00", "ws_epoch": 1, "turn_id": 5, "turn_epoch": 5,
                "user_text": "对对，好的继续，然后呢！", "resolved_route": "front_direct",
                "probabilities": {"front_direct": 0.96, "escalate_foreground": 0.04}, "h_t": _make_ht(2048, 0.05),
            },
            {
                "ts": "2026-12-29T10:00:18+00:00", "ws_epoch": 1, "turn_id": 6, "turn_epoch": 6,
                "user_text": "明天上午九点半在会议室开会，请大家提前把项目进度整理好。", "resolved_route": "front_direct",
                "probabilities": {"front_direct": 0.95, "escalate_foreground": 0.05}, "h_t": _make_ht(2048, 0.06),
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fw_dir = root / "flywheel"
            out_dir = root / "out"
            _write_jsonl(fw_dir / "events.jsonl", events)
            _write_jsonl(fw_dir / "route_features.jsonl", route_features)

            # Audio files:
            # Turn 1 asst: zero-gap + high seg_rms_std + mixed Zh/En text ("API", "LPR") -> flagged
            bad_wav = _synth_clean_multiclause(sr=24000, amps=(0.10, 0.34, 0.11), digital_zero_pauses=True)
            _write_wav(fw_dir / "audio" / "ws1_turn1_ep1_asst.wav", bad_wav, sr=24000)

            # Turn 2 asst: tail cutoff -> flagged
            tail_wav = _synth_clean_multiclause(sr=24000, tail_silence_s=0.0)
            tail_n = int(0.06 * 24000)
            tail_wav[-tail_n:] = _synth_voiced_segment(0.06, sr=24000, amp=0.25, fade_ms=0.0)
            _write_wav(fw_dir / "audio" / "ws1_turn2_ep2_asst.wav", tail_wav, sr=24000)

            # Turn 3 asst: clean Chinese audio -> NOT flagged
            clean_wav = _synth_clean_multiclause(sr=24000)
            _write_wav(fw_dir / "audio" / "ws1_turn3_ep3_asst.wav", clean_wav, sr=24000)

            summary = consume_daily_flywheel(fw_dir, out_dir, expected_h_t_dim=2048)

            self.assertEqual(summary["turns_assembled"], 6)
            # Feedback counts
            fc = summary["feedback_counts"]
            self.assertEqual(fc["negative_barge_in"], 1)
            self.assertEqual(fc["cooperative_overlap"], 1)
            self.assertEqual(fc["backchannel_false_floor_grab"], 1)
            self.assertEqual(fc["explicit_micro_feedback"], 1)
            self.assertEqual(fc["route_misclassification_suspect"], 1)

            # Leakage & deduplication checks
            self.assertEqual(summary["leakage_blocked_count"], 1)
            self.assertEqual(summary["dedup_dropped"], 1)
            # 6 turns - 1 leaked - 1 duplicate = 4 exported DifficultyGate rows
            self.assertEqual(summary["difficulty_gate_exported"], 4)

            # Inspect DifficultyGate dataset rows
            ds_rows = [
                json.loads(line)
                for line in (out_dir / "difficulty_gate_dataset.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(ds_rows), 4)
            by_tid = {r["turn_id"]: r for r in ds_rows}
            # Turn 1: downweighted & flagged suspect_route_misclassification
            self.assertEqual(len(by_tid[1]["h_t"]), 2048)
            self.assertTrue(by_tid[1]["suspect_route_misclassification"])
            self.assertTrue(by_tid[1]["is_negative_sample"])
            self.assertLess(by_tid[1]["sample_weight"], 0.5)
            # Turn 2: cooperative overlap MUST NOT be marked negative or penalized!
            self.assertTrue(by_tid[2]["cooperative_overlap"])
            self.assertFalse(by_tid[2]["is_negative_sample"])
            self.assertAlmostEqual(by_tid[2]["sample_weight"], 1.0, places=4)
            # Turn 6 (TTS01 leaked text) must NOT exist in exported dataset
            self.assertNotIn(6, by_tid)

            # Inspect preference_events.jsonl (pacing + conciseness from Turn 2)
            prefs = [
                json.loads(line)
                for line in (out_dir / "preference_events.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            cats = {p["category"] for p in prefs}
            self.assertEqual(cats, {"pacing", "conciseness"})

            # Inspect prosody_pain_points.jsonl (Turn 1 and Turn 2 flagged; Turn 3 clean excluded)
            pains = [
                json.loads(line)
                for line in (out_dir / "prosody_pain_points.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(pains), 2)
            pain_by_tid = {p["turn_id"]: p for p in pains}
            self.assertIn("zero_gap_splice", pain_by_tid[1]["pain_tags"])
            self.assertIn("high_seg_rms_std", pain_by_tid[1]["pain_tags"])
            self.assertIn("mixed_zh_en", pain_by_tid[1]["pain_tags"])
            self.assertEqual(set(pain_by_tid[1]["mixed_en_tokens"]), {"API", "LPR"})
            self.assertIn("tail_cutoff", pain_by_tid[2]["pain_tags"])
            self.assertNotIn(3, pain_by_tid)

            # CLI entry smoke check
            cli_out = root / "cli_out"
            rc = flywheel_cli_main(["--flywheel-dir", str(fw_dir), "--out-dir", str(cli_out)])
            self.assertEqual(rc, 0)
            self.assertTrue((cli_out / "flywheel_summary.json").is_file())

    def test_external_speak_cancelled_and_pronunciation_micro_feedback(self) -> None:
        events = [
            {"ts": "2026-12-29T11:00:00+00:00", "ws_epoch": 2, "event": "unified_route_trace", "data": {
                "turn_id": 1, "turn_epoch": 10, "user_text": "介绍一下量子隧穿效应",
                "resolved_route": "escalate_foreground", "confidence": 0.99,
            }},
            {"ts": "2026-12-29T11:00:03+00:00", "ws_epoch": 2, "event": "external_speak_cancelled", "data": {
                "turn_epoch": 10, "source": "escalation", "spoken_prefix": "量子隧穿效应指的是微观粒子",
                "flushed_samples": 18000, "turn_audio_ms": 2800,
            }},
            {"ts": "2026-12-29T11:00:04+00:00", "ws_epoch": 2, "event": "unified_route_trace", "data": {
                "turn_id": 2, "turn_epoch": 11, "user_text": "你刚才那个字读错了，别那么正式",
                "resolved_route": "front_direct", "confidence": 0.91,
            }},
        ]
        turns = assemble_flywheel_turns(events, [])
        self.assertEqual(len(turns), 2)
        self.assertTrue(turns[0].external_speak_cancelled)
        self.assertEqual(turns[0].spoken_prefix, "量子隧穿效应指的是微观粒子")

        fb0 = classify_turn_feedback(turns[0])
        self.assertTrue(fb0.is_negative_barge_in)
        self.assertFalse(fb0.is_cooperative_overlap)

        fb1 = classify_turn_feedback(turns[1])
        self.assertIn("explicit_micro_feedback", fb1.labels)
        cats = {p["category"] for p in fb1.explicit_preferences}
        self.assertEqual(cats, {"pronunciation", "tone"})

    def test_rust_post_bump_barge_in_join_session_reset_and_audio_file_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fw_dir = Path(tmp) / "fw"
            audio_dir = fw_dir / "audio"
            audio_dir.mkdir(parents=True, exist_ok=True)
            out_dir = Path(tmp) / "out"

            # Clean WAV saved under post-bump epoch filename (ws1_turn1_ep2_asst.wav)
            barge_wav = audio_dir / "ws1_turn1_ep2_asst.wav"
            _write_wav(barge_wav, _synth_clean_multiclause(sr=24000), sr=24000)

            events = [
                {"ts": "2026-12-29T12:00:00.000Z", "ws_epoch": 1, "event": "user_asr", "data": {
                    "turn_id": 1, "turn_epoch": 1, "text": "帮我看看 git 分支怎么切",
                }},
                {"ts": "2026-12-29T12:00:00.100Z", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                    "turn_id": 1, "turn_epoch": 1, "user_text": "帮我看看 git 分支怎么切",
                    "resolved_route": "escalate_foreground", "confidence": 0.98,
                }},
                # Rust YIELD_BARGE_IN bumps turn_epoch 1 -> 2 while keeping turn_id = 1
                {"ts": "2026-12-29T12:00:01.300Z", "ws_epoch": 1, "event": "barge_in", "data": {
                    "turn_id": 1, "turn_epoch": 2, "flushed_samples": 18000,
                    "turn_audio_ms": 2800, "interrupted_source": "external_stream",
                    "spoken_prefix": "你可以先看下状态", "flush_playback": True,
                    "audio_file": "audio/ws1_turn1_ep2_asst.wav",
                }},
                {"ts": "2026-12-29T12:00:01.301Z", "ws_epoch": 1, "event": "external_speak_cancelled", "data": {
                    "turn_epoch": 1, "source": "model_escalation", "spoken_prefix": "你可以先看下状态",
                }},
                {"ts": "2026-12-29T12:00:02.000Z", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                    "turn_id": 2, "turn_epoch": 3, "user_text": "不对，停一下，先 stash",
                    "resolved_route": "escalate_foreground", "confidence": 0.99,
                }},
                {"ts": "2026-12-29T12:00:05.000Z", "ws_epoch": 1, "event": "session_reset", "data": {
                    "turn_epoch": 4,
                }},
                {"ts": "2026-12-29T12:00:06.000Z", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                    "turn_id": 1, "turn_epoch": 5, "user_text": "现在几点了",
                    "resolved_route": "tool:get_current_time", "confidence": 0.99,
                }},
            ]
            rf = [
                {"ts": "2026-12-29T12:00:00.100Z", "ws_epoch": 1, "turn_id": 1, "turn_epoch": 1,
                 "user_text": "帮我看看 git 分支怎么切", "resolved_route": "escalate_foreground",
                 "confidence": 0.98, "h_t": _make_ht(2048, 0.05)},
                {"ts": "2026-12-29T12:00:02.000Z", "ws_epoch": 1, "turn_id": 2, "turn_epoch": 3,
                 "user_text": "不对，停一下，先 stash", "resolved_route": "escalate_foreground",
                 "confidence": 0.99, "h_t": _make_ht(2048, 0.06)},
                {"ts": "2026-12-29T12:00:06.000Z", "ws_epoch": 1, "turn_id": 1, "turn_epoch": 5,
                 "user_text": "现在几点了", "resolved_route": "tool:get_current_time",
                 "confidence": 0.99, "h_t": _make_ht(2048, 0.07)},
            ]
            _write_jsonl(fw_dir / "events.jsonl", events)
            _write_jsonl(fw_dir / "route_features.jsonl", rf)

            turns = assemble_flywheel_turns(events, rf, audio_dir=audio_dir)
            self.assertEqual(len(turns), 3)
            self.assertTrue(turns[0].barge_in)
            self.assertEqual(turns[0].asst_wav_path, str(barge_wav))
            # Post-reset turn must NOT bleed into pre-reset turn's next_user_text
            self.assertIsNone(turns[1].next_user_text)
            self.assertIsNone(turns[2].prev_assistant_text)

            summary = consume_daily_flywheel(fw_dir, out_dir, expected_h_t_dim=2048)
            self.assertEqual(summary["turns_assembled"], 3)
            self.assertEqual(summary["difficulty_gate_exported"], 3)
            self.assertEqual(summary["feedback_counts"]["negative_barge_in"], 1)

    def test_prosody_pain_thresholds_single_sourced_from_dsp_guardrails(self) -> None:
        self.assertAlmostEqual(
            DEFAULT_PAIN_SEG_RMS_STD_DB,
            DEFAULT_DSP_GUARDRAIL_THRESHOLDS.max_seg_rms_std_db,
            places=6,
        )
        self.assertAlmostEqual(
            DEFAULT_PAIN_PAUSE_CV,
            DEFAULT_DSP_GUARDRAIL_THRESHOLDS.max_pause_cv,
            places=6,
        )

    def test_uplink_dropped_chunks_and_timr_aggregation_per_session_and_global(self) -> None:
        events = [
            # Session 1: 4 turns total (turns 1, 2, 3 from route_trace + turn 4 only failing XML parse)
            {"ts": "2026-12-31T10:00:00.000Z", "ws_epoch": 1, "event": "uplink_dropped_chunks", "data": {
                "turn_id": 0, "turn_epoch": 0, "dropped_chunks": 2, "session_dropped_chunks_total": 2,
            }},
            {"ts": "2026-12-31T10:00:01.000Z", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                "turn_id": 1, "turn_epoch": 1, "user_text": "今天天气怎么样",
                "resolved_route": "front_direct", "confidence": 0.95,
            }},
            {"ts": "2026-12-31T10:00:02.000Z", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                "turn_id": 2, "turn_epoch": 2, "user_text": "帮我查一下航班",
                "resolved_route": "front_direct", "confidence": 0.0,
                "fallback_reason": "systemone response missing answers.tool_choice",
            }},
            # Two mismatch events on the same Turn 2 -> counts as 1 mismatch turn, 2 mismatch events
            {"ts": "2026-12-31T10:00:02.010Z", "ws_epoch": 1, "event": "interface_mismatch", "data": {
                "turn_id": 2, "turn_epoch": 2,
                "mismatch_kind": "tool_router_parse_error", "detail_code": "missing_tool_choice",
            }},
            {"ts": "2026-12-31T10:00:02.050Z", "ws_epoch": 1, "event": "interface_mismatch", "data": {
                "turn_id": 2, "turn_epoch": 2,
                "mismatch_kind": "magpie_sse_parse_error", "detail_code": "sse_invalid_json",
            }},
            {"ts": "2026-12-31T10:00:03.000Z", "ws_epoch": 1, "event": "uplink_dropped_chunks", "data": {
                "turn_id": 2, "turn_epoch": 2, "dropped_chunks": 3, "session_dropped_chunks_total": 5,
            }},
            {"ts": "2026-12-31T10:00:04.000Z", "ws_epoch": 1, "event": "unified_route_trace", "data": {
                "turn_id": 3, "turn_epoch": 3, "user_text": "继续说下去",
                "resolved_route": "front_direct", "confidence": 0.97,
            }},
            # Turn 4 had only an XML parse failure (no route trace) -> still counted in total_turns & mismatch_turns
            {"ts": "2026-12-31T10:00:05.000Z", "ws_epoch": 1, "event": "interface_mismatch", "data": {
                "turn_id": 4, "turn_epoch": 4,
                "mismatch_kind": "tool_call_xml_parse_error", "detail_code": "missing_close_tag",
            }},
            # Session 2: 2 turns, 1 mismatch (unknown_tool_name), 1 dropped chunk
            {"ts": "2026-12-31T10:05:00.000Z", "ws_epoch": 2, "event": "unified_route_trace", "data": {
                "turn_id": 1, "turn_epoch": 1, "user_text": "打开客厅灯",
                "resolved_route": "front_direct", "confidence": 0.90,
            }},
            {"ts": "2026-12-31T10:05:00.100Z", "ws_epoch": 2, "event": "interface_mismatch", "data": {
                "turn_id": 1, "turn_epoch": 1,
                "mismatch_kind": "unknown_tool_name", "detail_code": "unregistered_tool",
            }},
            {"ts": "2026-12-31T10:05:02.000Z", "ws_epoch": 2, "event": "unified_route_trace", "data": {
                "turn_id": 2, "turn_epoch": 2, "user_text": "谢谢你",
                "resolved_route": "front_direct", "confidence": 0.99,
            }},
            {"ts": "2026-12-31T10:05:03.000Z", "ws_epoch": 2, "event": "uplink_dropped_chunks", "data": {
                "turn_id": 2, "turn_epoch": 2, "dropped_chunks": 1, "session_dropped_chunks_total": 1,
            }},
        ]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fw_dir = root / "fw"
            out_dir = root / "out"
            _write_jsonl(fw_dir / "events.jsonl", events)
            _write_jsonl(fw_dir / "route_features.jsonl", [])

            summary = consume_daily_flywheel(fw_dir, out_dir)
            self.assertEqual(summary["uplink_dropped_chunks"], 6)
            self.assertEqual(summary["uplink_dropped_events"], 3)
            self.assertEqual(summary["uplink_dropped_chunks_by_session"], {"1": 5, "2": 1})

            # Global TIMR: 3 mismatch turns (ws1:t2, ws1:t4, ws2:t1) / 6 total turns = 0.5
            self.assertAlmostEqual(summary["timr"], 0.5, places=4)
            ts = summary["timr_summary"]
            self.assertEqual(ts["total_turns"], 6)
            self.assertEqual(ts["interface_mismatch_turns"], 3)
            self.assertEqual(ts["interface_mismatch_events"], 4)
            self.assertEqual(
                ts["mismatch_kind_counts"],
                {
                    "magpie_sse_parse_error": 1,
                    "tool_call_xml_parse_error": 1,
                    "tool_router_parse_error": 1,
                    "unknown_tool_name": 1,
                },
            )
            self.assertEqual(ts["by_session"]["1"]["total_turns"], 4)
            self.assertEqual(ts["by_session"]["1"]["interface_mismatch_turns"], 2)
            self.assertEqual(ts["by_session"]["1"]["interface_mismatch_events"], 3)
            self.assertAlmostEqual(ts["by_session"]["1"]["timr"], 0.5, places=4)
            self.assertEqual(ts["by_session"]["2"]["total_turns"], 2)
            self.assertEqual(ts["by_session"]["2"]["interface_mismatch_turns"], 1)
            self.assertAlmostEqual(ts["by_session"]["2"]["timr"], 0.5, places=4)


if __name__ == "__main__":
    unittest.main()
