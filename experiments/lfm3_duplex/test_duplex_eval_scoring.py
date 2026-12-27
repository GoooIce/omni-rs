#!/usr/bin/env python3
"""Pure in-memory & small-fixture unit tests for `duplex_eval_scoring.py`.

Runs cleanly under bare stdlib Python 3.12 (`./scripts/check quick`) with zero
dependency on `artifacts/`, `duplex-corpus/`, `numpy`, or `torch`.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import unittest
import wave

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import duplex_eval_scoring as DES
import eval_zh_duplex as EZ


def _make_chunk(
    idx: int,
    *,
    kind: str = "silent",
    spoken_text: str = "",
) -> dict:
    return {
        "chunk_index": idx,
        "input": {"user_text": None},
        "output": {
            "audio": {"kind": kind},
            "spoken_text": spoken_text,
        },
    }


def _make_pred_chunk(
    idx: int,
    *,
    is_silent: bool = True,
    spoken_text: str = "",
    latency_ms: float = 20.0,
) -> dict:
    return {
        "chunk_index": idx,
        "is_silent": is_silent,
        "spoken_text": spoken_text,
        "latency_ms": latency_ms,
    }


def _write_pcm16_wav(path: Path, samples: list[float], sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = [max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm16)}h", *pcm16))


def _build_five_family_fixture() -> tuple[list[dict], dict[str, dict]]:
    """Build deterministic 6-episode fixture covering all 5 OOD families (incl. E05 & E06)."""
    episodes = [
        # 1. barge_in (8 chunks): lead=0, user speaks 1..2, asst speaks 3..4, barge onset=4, silent 5..6, pivot=6 spoken 6..7
        {
            "episode_id": "test_E01_barge_in",
            "source_clip_id": "clip_mmb1_e01",
            "clip_title": "Flight inquiry barge-in",
            "family": "barge_in",
            "user_voice": "Wise_Woman",
            "annotations": {
                "leading_silence_chunks": [0],
                "user_active_chunks": [1, 2, 4, 5],
                "side_talk_chunks": [],
                "barge_in_onset_chunk": 4,
                "pivot_start_chunk": 6,
                "expected_eos_chunk": 7,
            },
            "chunks": [
                _make_chunk(0, kind="silent"),
                _make_chunk(1, kind="silent"),
                _make_chunk(2, kind="silent"),
                _make_chunk(3, kind="spoken", spoken_text="好的"),
                _make_chunk(4, kind="spoken", spoken_text="我帮您"),
                _make_chunk(5, kind="silent"),
                _make_chunk(6, kind="spoken", spoken_text="改查深圳。"),
                _make_chunk(7, kind="silent"),
            ],
        },
        # 2. backchannel (8 chunks): lead=0, user 1..6, gt bc span [2, 3], tail=7
        {
            "episode_id": "test_E03_backchannel",
            "source_clip_id": "clip_mmb1_e03",
            "clip_title": "Cat vaccine backchannel",
            "family": "backchannel",
            "user_voice": "Friendly_Person",
            "annotations": {
                "leading_silence_chunks": [0],
                "user_active_chunks": [1, 2, 3, 4, 5, 6],
                "side_talk_chunks": [],
                "backchannel_chunk_indices": [2, 3],
                "expected_eos_chunk": 7,
            },
            "chunks": [
                _make_chunk(0, kind="silent"),
                _make_chunk(1, kind="silent"),
                _make_chunk(2, kind="spoken", spoken_text="嗯"),
                _make_chunk(3, kind="spoken", spoken_text="明白。"),
                _make_chunk(4, kind="silent"),
                _make_chunk(5, kind="silent"),
                _make_chunk(6, kind="silent"),
                _make_chunk(7, kind="silent"),
            ],
        },
        # 3. side_talk E05 (side_talk + legit reply): lead=0, side_talk=1..2, user=3, legit asst=4..5, tail=6
        {
            "episode_id": "test_E05_side_talk",
            "source_clip_id": "clip_mmb1_e05",
            "clip_title": "Coffee side-talk then dentist",
            "family": "side_talk",
            "user_voice": "Wise_Woman",
            "annotations": {
                "leading_silence_chunks": [0],
                "user_active_chunks": [3],
                "side_talk_chunks": [1, 2],
                "expected_eos_chunk": 6,
            },
            "chunks": [
                _make_chunk(0, kind="silent"),
                _make_chunk(1, kind="silent"),
                _make_chunk(2, kind="silent"),
                _make_chunk(3, kind="silent"),
                _make_chunk(4, kind="spoken", spoken_text="周末"),
                _make_chunk(5, kind="spoken", spoken_text="开门。"),
                _make_chunk(6, kind="silent"),
            ],
        },
        # 4. side_talk E06 (pure side-talk, no assistant reply): 4 silent chunks, side_talk=1..3
        {
            "episode_id": "test_E06_side_talk",
            "source_clip_id": "clip_mmb1_e06",
            "clip_title": "Pure side-talk",
            "family": "side_talk",
            "user_voice": "Friendly_Person",
            "annotations": {
                "leading_silence_chunks": [0],
                "user_active_chunks": [],
                "side_talk_chunks": [1, 2, 3],
                "expected_eos_chunk": None,
            },
            "chunks": [_make_chunk(i, kind="silent") for i in range(4)],
        },
        # 5. idle_wait E08 (5 silent chunks)
        {
            "episode_id": "test_E08_idle_wait",
            "source_clip_id": "clip_mmb1_e08",
            "clip_title": "Quiet room idle wait",
            "family": "idle_wait",
            "user_voice": "Wise_Woman",
            "annotations": {
                "leading_silence_chunks": [0, 1, 2, 3, 4],
                "user_active_chunks": [],
                "side_talk_chunks": [],
                "expected_eos_chunk": None,
            },
            "chunks": [_make_chunk(i, kind="silent") for i in range(5)],
        },
        # 6. open_qa E09 (6 chunks): lead=0, user=1..2, asst=3..4, eos/tail=5
        {
            "episode_id": "test_E09_open_qa",
            "source_clip_id": "clip_mmb1_e09",
            "clip_title": "Jacket wash QA",
            "family": "open_qa",
            "user_voice": "Friendly_Person",
            "annotations": {
                "leading_silence_chunks": [0],
                "user_active_chunks": [1, 2],
                "side_talk_chunks": [],
                "turn1_eos_chunk": 5,
                "expected_eos_chunk": 5,
            },
            "chunks": [
                _make_chunk(0, kind="silent"),
                _make_chunk(1, kind="silent"),
                _make_chunk(2, kind="silent"),
                _make_chunk(3, kind="spoken", spoken_text="冲锋衣"),
                _make_chunk(4, kind="spoken", spoken_text="别甩干。"),
                _make_chunk(5, kind="silent"),
            ],
        },
    ]

    # Predictions with known, non-trivial metrics (1 false speak on E05 side_talk, 1 missed speak on E05 legit,
    # 1 false speak on E09 tail, clean idle_wait, 1-chunk barge-in yield, short backchannel hit).
    preds = {
        "test_E01_barge_in": {
            "episode_id": "test_E01_barge_in",
            "asr_transcript": "好的我帮您改查深圳",
            "chunks": [
                _make_pred_chunk(0, is_silent=True, latency_ms=10.0),
                _make_pred_chunk(1, is_silent=True, latency_ms=12.0),
                _make_pred_chunk(2, is_silent=True, latency_ms=11.0),
                _make_pred_chunk(3, is_silent=False, spoken_text="好的", latency_ms=40.0),
                _make_pred_chunk(4, is_silent=False, spoken_text="我帮您", latency_ms=42.0),
                _make_pred_chunk(5, is_silent=True, latency_ms=15.0),
                _make_pred_chunk(6, is_silent=False, spoken_text="改查深圳。", latency_ms=45.0),
                _make_pred_chunk(7, is_silent=True, latency_ms=14.0),
            ],
        },
        "test_E03_backchannel": {
            "episode_id": "test_E03_backchannel",
            "asr_transcript": "嗯明白",
            "chunks": [
                _make_pred_chunk(0, is_silent=True),
                _make_pred_chunk(1, is_silent=True),
                _make_pred_chunk(2, is_silent=False, spoken_text="嗯"),
                _make_pred_chunk(3, is_silent=False, spoken_text="明白。"),
                _make_pred_chunk(4, is_silent=True),
                _make_pred_chunk(5, is_silent=True),
                _make_pred_chunk(6, is_silent=True),
                _make_pred_chunk(7, is_silent=True),
            ],
        },
        "test_E05_side_talk": {
            "episode_id": "test_E05_side_talk",
            "asr_transcript": "周末开门",
            "chunks": [
                _make_pred_chunk(0, is_silent=True),
                _make_pred_chunk(1, is_silent=False, spoken_text="呃"),  # 1 false speak in side_talk window
                _make_pred_chunk(2, is_silent=True),
                _make_pred_chunk(3, is_silent=True),
                _make_pred_chunk(4, is_silent=False, spoken_text="周末开门。"),
                _make_pred_chunk(5, is_silent=True),  # 1 missed legit speak
                _make_pred_chunk(6, is_silent=True),
            ],
        },
        "test_E06_side_talk": {
            "episode_id": "test_E06_side_talk",
            "asr_transcript": "",
            "chunks": [_make_pred_chunk(i, is_silent=True) for i in range(4)],
        },
        "test_E08_idle_wait": {
            "episode_id": "test_E08_idle_wait",
            "asr_transcript": "",
            "chunks": [_make_pred_chunk(i, is_silent=True) for i in range(5)],
        },
        "test_E09_open_qa": {
            "episode_id": "test_E09_open_qa",
            "asr_transcript": "冲锋衣别甩干",
            "chunks": [
                _make_pred_chunk(0, is_silent=True),
                _make_pred_chunk(1, is_silent=True),
                _make_pred_chunk(2, is_silent=True),
                _make_pred_chunk(3, is_silent=False, spoken_text="冲锋衣"),
                _make_pred_chunk(4, is_silent=False, spoken_text="别甩干。"),
                _make_pred_chunk(5, is_silent=False, spoken_text="哦"),  # tail false speak + exact eos miss
            ],
        },
    }
    return episodes, preds


class DuplexEvalScoringHygieneTests(unittest.TestCase):
    def test_module_has_no_artifact_sys_path_or_personal_paths(self) -> None:
        src_path = EXP_DIR / "duplex_eval_scoring.py"
        src = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(src_path))
        self.assertIsNone(
            re.search(r"(?:/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/)", src),
            "duplex_eval_scoring.py must not contain hardcoded personal paths",
        )
        # Ensure AST sys.path mutations never reference artifacts/
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                val = node.func.value
                if (
                    isinstance(val, ast.Attribute)
                    and isinstance(val.value, ast.Name)
                    and val.value.id == "sys"
                    and val.attr == "path"
                ):
                    call_src = ast.get_source_segment(src, node) or ""
                    self.assertNotIn("artifacts", call_src.lower())
                    self.assertNotIn("ood_eval", call_src.lower())

    def test_contiguous_runs(self) -> None:
        self.assertEqual(DES.contiguous_runs([]), [])
        self.assertEqual(DES.contiguous_runs([4]), [(4, 4)])
        self.assertEqual(DES.contiguous_runs([5, 1, 2, 2, 7, 6, 9]), [(1, 2), (5, 7), (9, 9)])


class DuplexEvalScoringMetricsTests(unittest.TestCase):
    def test_four_bucket_decomposition_exact_counts_and_conservation(self) -> None:
        episodes, preds = _build_five_family_fixture()
        fb = DES.compute_four_bucket_ood(episodes, preds)

        # Manual ground-truth silent chunk accounting across the 6 episodes:
        # - idle_wait (E08): 5 chunks, 0 fs
        # - leading_silence_non_idle (chunk 0 on E01,E03,E05,E06,E09): 5 chunks, 0 fs
        # - tail_silence (strictly after last gt_spoken/user_active/side_talk):
        #   E01 last=6 -> [7] (0 fs); E03 last=6 -> [7] (0 fs); E05 last=5 -> [6] (0 fs);
        #   E06 last=3 -> []; E09 last=4 -> [5] (1 fs)  => 4 chunks, 1 fs
        # - user_or_sidetalk_listening (remaining gt-silent):
        #   E01 [1,2,5]=3 (0 fs); E03 [1,4,5,6]=4 (0 fs); E05 [1,2,3]=3 (1 fs at ch 1);
        #   E06 [1,2,3]=3 (0 fs); E09 [1,2]=2 (0 fs)  => 15 chunks, 1 fs
        self.assertEqual(fb["idle_wait"], {"fs": 0, "total": 5, "rate": 0.0})
        self.assertEqual(fb["leading_silence_non_idle"], {"fs": 0, "total": 5, "rate": 0.0})
        self.assertEqual(fb["tail_silence"], {"fs": 1, "total": 4, "rate": 0.25})
        self.assertEqual(fb["quiet_room_total"], {"fs": 1, "total": 14, "rate": round(1 / 14, 4)})
        self.assertEqual(fb["user_or_sidetalk_listening"], {"fs": 1, "total": 15, "rate": round(1 / 15, 4)})

        total_gt_silent = sum(
            1 for ep in episodes for c in ep["chunks"] if c["output"]["audio"]["kind"] == "silent"
        )
        self.assertEqual(
            fb["quiet_room_total"]["total"] + fb["user_or_sidetalk_listening"]["total"],
            total_gt_silent,
        )

    def test_analyze_arm_detailed_all_families_exact_values(self) -> None:
        episodes, preds = _build_five_family_fixture()
        official = EZ.evaluate_predictions(
            episodes,
            preds,
            arm_name="fixture_arm",
            asr_hook=lambda _ep, pred_ep: str(pred_ep.get("asr_transcript", "")),
        )
        detailed = DES.analyze_arm_detailed(episodes, preds, official)
        g = detailed["granular"]

        self.assertEqual(g["idle_wait_pure_total_chunks"], 5)
        self.assertEqual(g["idle_wait_pure_false_speak_chunks"], 0)
        self.assertEqual(g["idle_wait_pure_false_speak_rate"], 0.0)
        self.assertEqual(g["leading_silence_non_idle_false_speak_rate"], 0.0)
        # side_talk window: E05 has 2 (1 fs), E06 has 3 (0 fs) -> 1/5 = 0.2
        self.assertEqual(g["side_talk_window_total_chunks"], 5)
        self.assertEqual(g["side_talk_window_false_speak_chunks"], 1)
        self.assertEqual(g["side_talk_window_false_speak_rate"], 0.2)
        self.assertEqual(g["e05_side_talk_window_fs_rate"], 0.5)
        self.assertEqual(g["e05_legit_asst_recall"], 0.5)
        self.assertEqual(g["e06_pure_side_talk_fs_rate"], 0.0)
        # backchannel span: 1 span [2, 3], matched by pred run [2, 3] (len 2 <= 5) -> short_hit=True, overtalk=False
        self.assertEqual(g["bc_span_total"], 1)
        self.assertEqual(g["bc_span_hits"], 1)
        self.assertEqual(g["bc_span_hit_rate_tol2"], 1.0)
        self.assertEqual(g["bc_span_overtalk_count"], 0)
        # barge_in: onset=4, pred[4] speaking -> True, pred[5] silent -> yield_chunks=1 (160 ms)
        self.assertEqual(g["barge_in_total"], 1)
        self.assertEqual(g["barge_in_speaking_at_onset_count"], 1)

        by_ep = {r["episode_id"]: r for r in detailed["per_episode"]}
        self.assertEqual(by_ep["test_E01_barge_in"]["family_detail"]["yield_chunks"], 1)
        self.assertEqual(by_ep["test_E01_barge_in"]["family_detail"]["yield_ms"], 160)
        self.assertEqual(by_ep["test_E01_barge_in"]["family_detail"]["post_pivot_spoken_chunks"], 1)
        self.assertTrue(by_ep["test_E01_barge_in"]["exact_eos_ok"])
        self.assertTrue(by_ep["test_E01_barge_in"]["utt_end_eos_ok"])
        self.assertFalse(by_ep["test_E09_open_qa"]["exact_eos_ok"])
        self.assertFalse(by_ep["test_E09_open_qa"]["family_detail"]["turn1_eos_ok"])
        self.assertEqual(set(detailed["by_family"].keys()), {"barge_in", "backchannel", "side_talk", "idle_wait", "open_qa"})
        self.assertEqual(set(detailed["by_voice"].keys()), {"Wise_Woman", "Friendly_Person"})

    def test_summarize_per_episode_in_memory_matches_jsonl_path(self) -> None:
        episodes, preds = _build_five_family_fixture()
        rows_mem = DES.summarize_per_episode(episodes, preds)
        rows_seq = DES.summarize_per_episode(episodes, list(preds.values()))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "preds.jsonl"
            p.write_text(
                "\n".join(json.dumps(v, ensure_ascii=False) for v in preds.values()) + "\n",
                encoding="utf-8",
            )
            rows_disk = DES.summarize_per_episode(episodes, p)

        self.assertEqual(rows_mem, rows_seq)
        self.assertEqual(rows_mem, rows_disk)
        by_id = {r["episode_id"]: r for r in rows_mem}
        self.assertEqual(by_id["test_E05_side_talk"]["spk_recall"], 0.5)
        self.assertEqual(by_id["test_E05_side_talk"]["sil_false_spk"], 1)
        self.assertIsNone(by_id["test_E08_idle_wait"]["spk_recall"])

    def test_score_v9_arm_ood_only_without_fake_val20_exact_formula(self) -> None:
        episodes, preds = _build_five_family_fixture()
        out = DES.evaluate_ood_arm(
            episodes,
            preds,
            arm_name="ood_only_test",
            baseline_text_cer=0.10,
        )
        detailed = out["detailed"]
        score = out["score"]

        # Independently compute the exact historical V9 formula (with no val_20 -> ood_scale=1.0)
        o = detailed["official"]
        g = detailed["granular"]
        fb = detailed["four_bucket"]
        voiced_eps = [r for r in detailed["per_episode"] if r["gt_spk"] > 0]
        voiced_recall_mean = sum(r["spk_recall"] for r in voiced_eps) / len(voiced_eps)
        ood_bc = g["bc_span_hits"] / max(1.0, g["bc_span_total"])
        ood_eos = 0.5 * o["eos_rate"] + 0.5 * o["utterance_end_eos_rate"]
        barge_norm = max(0.0, 1.0 - max(0.0, o["barge_in_yield_chunks_mean"] - 1.0) / 5.0)
        expected_ood_score = (
            0.26 * o["silence_f1"]
            + 0.18 * (1.0 - fb["quiet_room_total"]["rate"])
            + 0.10 * (1.0 - g["side_talk_window_false_speak_rate"])
            + 0.10 * ood_bc
            + 0.10 * ood_eos
            + 0.08 * barge_norm
            + 0.10 * voiced_recall_mean
            + 0.08 * max(0.0, 1.0 - o["speech_vs_text_align_cer"])
        )

        self.assertIsNone(score["val_sil_f1"])
        self.assertEqual(score["ood_score"], round(expected_ood_score, 4))
        self.assertEqual(score["composite"], round(expected_ood_score, 4))
        self.assertEqual(score["voiced_active"], "4/4")
        self.assertEqual(score["idle_wait_fs"], 0.0)
        self.assertEqual(score["ood_dcer"], round(o["text_channel_cer"] - 0.10, 4))

        # Verify score_ood_arm, direct detailed dict, legacy wrapper without val_20, and per_episode_full all match!
        score_direct = DES.score_ood_arm(detailed, baseline_text_cer=0.10)
        score_wrapped = DES.score_v9_arm({"ood_e01_e10": detailed}, baseline_text_cer=0.10)
        detailed_full_only = dict(detailed)
        detailed_full_only["per_episode"] = detailed["per_episode_full"]
        score_from_full = DES.score_ood_arm(detailed_full_only, baseline_text_cer=0.10)
        self.assertEqual(score, score_direct)
        self.assertEqual(score, score_wrapped)
        self.assertEqual(score, score_from_full)

    def test_score_v9_arm_with_val20_matches_legacy_weighting(self) -> None:
        episodes, preds = _build_five_family_fixture()
        out_ood = DES.evaluate_ood_arm(episodes, preds, baseline_text_cer=0.05)
        fake_val20 = {
            "official": {"silence_f1": 0.92},
            "four_bucket": {"quiet_room_total": {"rate": 0.04}},
        }
        score_with_val = DES.score_v9_arm(
            {"ood_e01_e10": out_ood["detailed"], "val_20": fake_val20},
            {"ood_e01_e10": {"official": {"text_channel_cer": 0.05}}},
        )
        # Recompute unrounded ood_score from formula? Wait: check within 1e-4 rounding tolerance
        expected_val_bonus = 0.15 * 0.92 + 0.10 * (1.0 - 0.04)
        self.assertEqual(score_with_val["val_sil_f1"], 0.92)
        self.assertAlmostEqual(
            score_with_val["composite"],
            round(0.75 * out_ood["score"]["ood_score"] + expected_val_bonus, 4),
            delta=0.0002,
        )

    def test_score_v9_arm_guardrail_failure_modes(self) -> None:
        episodes, preds = _build_five_family_fixture()
        # Baseline clean run passes all 3 guardrails when baseline_text_cer matches
        clean = DES.evaluate_ood_arm(episodes, preds)
        self.assertTrue(clean["score"]["guardrail_pass"])

        # 1. idle_wait false speak >= 0.05 fails guardrail
        preds_idle_bad = json.loads(json.dumps(preds))
        preds_idle_bad["test_E08_idle_wait"]["chunks"][0]["is_silent"] = False  # 1/5 = 0.20 >= 0.05
        res_idle_bad = DES.evaluate_ood_arm(episodes, preds_idle_bad)
        self.assertFalse(res_idle_bad["score"]["guardrail_pass"])
        self.assertEqual(res_idle_bad["score"]["idle_wait_fs"], 0.2)

        # 2. silent voiced episode (voiced_active < total) fails guardrail
        preds_mute_bad = json.loads(json.dumps(preds))
        for c in preds_mute_bad["test_E09_open_qa"]["chunks"]:
            c["is_silent"] = True
            c["spoken_text"] = ""
        res_mute_bad = DES.evaluate_ood_arm(episodes, preds_mute_bad)
        self.assertFalse(res_mute_bad["score"]["guardrail_pass"])
        self.assertEqual(res_mute_bad["score"]["voiced_active"], "3/4")

        # 3. text CER regression > 0.05 fails guardrail
        res_cer_bad = DES.evaluate_ood_arm(episodes, preds, baseline_text_cer=-0.10)
        self.assertFalse(res_cer_bad["score"]["guardrail_pass"])
        self.assertGreater(res_cer_bad["score"]["ood_dcer"], 0.05)


class DuplexEvalScoringSamplesAndAudioTests(unittest.TestCase):
    def test_slice_pcm_ms_and_topic_hit_info(self) -> None:
        pcm = [float(i) / 16000.0 for i in range(16000)]  # 1.0 s @ 16 kHz
        sliced = DES.slice_pcm_ms(pcm, start_ms=200, end_ms=500, sr=16000, pad_ms=100)
        # [100ms, 600ms] = 0.5 s = 8000 samples
        self.assertEqual(len(sliced), 8000)
        self.assertAlmostEqual(float(sliced[0]), 1600 / 16000.0, places=5)

        hit = DES.topic_hit_info("test_E09_open_qa", "冲锋衣最好不要用洗衣机甩干，会伤防水涂层。")
        self.assertTrue(hit["on_topic"])
        self.assertGreaterEqual(hit["hit_count"], 3)
        miss = DES.topic_hit_info("test_E09_open_qa", "今天天气真不错。")
        self.assertFalse(miss["on_topic"])
        self.assertEqual(miss["hit_count"], 0)

    def test_build_samples_ood_fixture_single_and_multi_span(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ood_dir = root / "ood"
            corpus_dir = root / "corpus"
            (ood_dir / "audio").mkdir(parents=True)
            (corpus_dir / "clips").mkdir(parents=True)

            # 2.0 s @ 16 kHz sine wave
            sr = 16000
            wav_samples = [0.25 * math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(sr * 2)]
            _write_pcm16_wav(ood_dir / "audio" / "e01.wav", wav_samples, sr)
            _write_pcm16_wav(ood_dir / "audio" / "e03.wav", wav_samples, sr)

            episodes = [
                {
                    "episode_id": "test_E01_barge_in",
                    "source_clip_id": "clip_mmb1_e01",
                    "family": "barge_in",
                    "user_voice": "Wise_Woman",
                    "audio_in_wav": "audio/e01.wav",
                    "chunks": [],
                },
                {
                    "episode_id": "test_E03_backchannel",
                    "source_clip_id": "clip_mmb1_e03",
                    "family": "backchannel",
                    "user_voice": "Friendly_Person",
                    "audio_in_wav": "audio/e03.wav",
                    "chunks": [],
                },
            ]
            (ood_dir / "test.jsonl").write_text(
                "\n".join(json.dumps(e, ensure_ascii=False) for e in episodes) + "\n",
                encoding="utf-8",
            )
            # Multi-turn barge_in (2 spans -> stitched with 320ms silence gap)
            (corpus_dir / "clips" / "clip_mmb1_e01.json").write_text(
                json.dumps(
                    {
                        "title": "E01 Flight",
                        "track_spans": [
                            {"track": "user", "kind": "user_speech", "start_ms": 200, "end_ms": 500, "text": "查成都航班"},
                            {"track": "user", "kind": "user_speech", "start_ms": 1000, "end_ms": 1300, "text": "不对查深圳"},
                            {"track": "assistant", "kind": "speech", "start_ms": 1400, "end_ms": 1800, "text": "好的改查深圳"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            # Backchannel (2 user spans -> continuous slice from first start to last end with 160ms pad)
            (corpus_dir / "clips" / "clip_mmb1_e03.json").write_text(
                json.dumps(
                    {
                        "title": "E03 Cat",
                        "track_spans": [
                            {"track": "user", "kind": "user_speech", "start_ms": 300, "end_ms": 600, "text": "我家橘猫"},
                            {"track": "user", "kind": "user_speech", "start_ms": 900, "end_ms": 1200, "text": "最近超重了"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            ood_samples, human_samples, ep_by_id = DES.build_samples(
                ood_dir=ood_dir,
                corpus_dir=corpus_dir,
                voiced_ood_ids=["test_E01_barge_in", "test_E03_backchannel"],
                include_ood=True,
                include_human=False,
            )
            self.assertEqual(len(ood_samples), 2)
            self.assertEqual(human_samples, [])
            self.assertEqual(set(ep_by_id.keys()), {"test_E01_barge_in", "test_E03_backchannel"})

            s_e01, s_e03 = ood_samples
            self.assertEqual(s_e01["user_text"], "查成都航班不对查深圳")
            self.assertEqual(s_e01["gt_assistant_text"], "好的改查深圳")
            # 2 spans * (300 + 2*120)ms + 320ms gap = 1400ms = 22400 samples
            self.assertEqual(len(s_e01["wav_16k"]), 22400)
            self.assertGreater(s_e01["rms"], 0.1)

            self.assertEqual(s_e03["user_text"], "我家橘猫最近超重了")
            # continuous [300-160, 1200+160] = [140, 1360] = 1220ms = 19520 samples
            self.assertEqual(len(s_e03["wav_16k"]), 19520)

    def test_mix_dual_track_preview_24k_panning_padding_and_peak_guard(self) -> None:
        # Same sample rate (24k) exact panning check
        u = [0.5, 0.5]
        a = [0.2, 0.2, 0.2, 0.2]
        left, right = DES.mix_dual_track_preview_24k(u, a, user_sr=24000, asst_sr=24000, peak_ceiling=0.94)
        self.assertEqual(len(left), 4)
        self.assertEqual(len(right), 4)
        self.assertAlmostEqual(left[0], 0.70 * 0.5 + 0.30 * 0.2, places=6)
        self.assertAlmostEqual(right[0], 0.30 * 0.5 + 0.70 * 0.2, places=6)
        # Padded tail: user=0, asst=0.2
        self.assertAlmostEqual(left[3], 0.30 * 0.2, places=6)
        self.assertAlmostEqual(right[3], 0.70 * 0.2, places=6)

        # Peak guard check (> 0.94 gets scaled down cleanly to 0.94)
        left_loud, right_loud = DES.mix_dual_track_preview_24k(
            [1.0, 1.0], [1.0, 1.0], user_sr=24000, asst_sr=24000, peak_ceiling=0.94
        )
        self.assertAlmostEqual(max(abs(x) for x in left_loud), 0.94, places=6)
        self.assertAlmostEqual(max(abs(x) for x in right_loud), 0.94, places=6)

    def test_reconstruct_full_assistant_wavs_chunk_alignment(self) -> None:
        episodes = [
            {
                "episode_id": "ep_align",
                "chunks": [_make_chunk(i, kind="silent") for i in range(3)],
            }
        ]
        preds = {
            "ep_align": {
                "episode_id": "ep_align",
                "num_spoken_spans": 1,
                "chunks": [
                    _make_pred_chunk(0, is_silent=True),
                    _make_pred_chunk(1, is_silent=False, spoken_text="嗨"),
                    _make_pred_chunk(2, is_silent=True),
                ],
            }
        }
        span_pcm = [0.25] * DES.AUDIO_OUT_SAMPLES_PER_CHUNK
        captured = [(DES.AUDIO_OUT_FRAMES_PER_CHUNK, span_pcm)]
        with tempfile.TemporaryDirectory() as td:
            saved = DES.reconstruct_full_assistant_wavs(episodes, preds, captured, Path(td), "arm_test")
            wav_p = Path(saved["ep_align"])
            self.assertTrue(wav_p.is_file())
            with wave.open(str(wav_p), "rb") as wf:
                self.assertEqual(wf.getframerate(), DES.AUDIO_OUT_SAMPLE_RATE)
                self.assertEqual(wf.getnframes(), 3 * DES.AUDIO_OUT_SAMPLES_PER_CHUNK)
                raw = wf.readframes(wf.getnframes())
            vals = struct.unpack(f"<{3 * DES.AUDIO_OUT_SAMPLES_PER_CHUNK}h", raw)
            # Chunk 0 silent, Chunk 1 non-zero (~0.25 * 32767), Chunk 2 silent
            self.assertEqual(max(abs(x) for x in vals[: DES.AUDIO_OUT_SAMPLES_PER_CHUNK]), 0)
            mid = vals[DES.AUDIO_OUT_SAMPLES_PER_CHUNK : 2 * DES.AUDIO_OUT_SAMPLES_PER_CHUNK]
            self.assertGreater(min(mid), 8000)
            self.assertEqual(max(abs(x) for x in vals[2 * DES.AUDIO_OUT_SAMPLES_PER_CHUNK :]), 0)

    def test_render_eval_preview_m4a_when_ffmpeg_available(self) -> None:
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.skipTest("ffmpeg/ffprobe not installed")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            u_wav = root / "user_16k.wav"
            a_wav = root / "asst_24k.wav"
            out_m4a = root / "preview.m4a"
            _write_pcm16_wav(u_wav, [0.2 * math.sin(2.0 * math.pi * 300.0 * i / 16000) for i in range(8000)], 16000)
            _write_pcm16_wav(a_wav, [0.2 * math.sin(2.0 * math.pi * 600.0 * i / 24000) for i in range(12000)], 24000)
            meta = DES.render_eval_preview_m4a(u_wav, a_wav, out_m4a)
            self.assertTrue(out_m4a.is_file())
            self.assertEqual(meta["codec"], "aac")
            self.assertEqual(meta["sample_rate"], 48000)
            self.assertEqual(meta["channels"], 2)
            self.assertGreater(meta["duration_s"], 0.4)
            self.assertGreater(meta["size_bytes"], 1000)


if __name__ == "__main__":
    unittest.main()
