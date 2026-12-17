"""TDD unit tests for causal REER pipeline, hard checks, DeepSeek fallback, progress summary, and CLI."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.lfm3_writer.cleaning import (  # noqa: E402
    CleanedChapter,
    winnow_shingle_hashes,
)
from experiments.lfm3_writer.cli import build_status_summary, main as cli_main  # noqa: E402
from experiments.lfm3_writer.leak_guard import LeakGuard  # noqa: E402
from experiments.lfm3_writer.nas_stream import (  # noqa: E402
    LocalFixtureReader,
    build_nas_ssh_command,
)
from experiments.lfm3_writer.reer import (  # noqa: E402
    DEFAULT_REER_MODEL,
    DEFAULT_REVIEW_FALLBACK_MODELS,
    ModelRefusalError,
    ModelRequestError,
    ReerPipeline,
    find_longest_contiguous_overlap,
    run_heterogeneous_review,
    validate_reer_chapter,
)
from experiments.lfm3_writer.schema import empty_state_card  # noqa: E402


def _make_chapter(idx: int, hero: str = "林渊", item: str = "青铜钥匙") -> CleanedChapter:
    paras = [
        f"第{idx}章初段，{hero}在青石镇长街边缘停住脚步，手里紧握着那枚冰冷的{item}，留神听着屋檐雨声。",
        f"街角茶铺刚熄了灯，掌柜周明从后门探出身子，低声提醒{hero}今夜巡逻比往常严密得多。",
        f"两人沿着窄巷绕过祠堂侧墙，在石阶缝隙里发现了新的泥印，似乎有人半刻钟前刚从这里离开。",
        f"临近子时，{hero}把{item}藏进衣袖，决定先回客栈整理线索，天亮后再去北门查证。",
    ]
    body = "\n".join(paras)
    return CleanedChapter(
        source_index=idx - 1,
        title=f"第{idx}章 夜探青石镇",
        chapter_num=idx,
        body=body,
        sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
    )


def _valid_reer_payload(ch_idx: int, prev_state: dict, hero: str = "林渊", item: str = "青铜钥匙") -> dict:
    next_state = {
        "characters": {
            hero: {
                "name": hero,
                "identity_role": "夜探调查者",
                "location": "青石镇客栈",
                "physical_mental": "警觉冷静",
                "possessions": [item],
                "knowledge": [f"第{ch_idx}章发现新泥印"],
                "goal": "天亮后查证北门线索",
                "relations": {"周明": "暗中相助"},
            }
        },
        "past_events": {
            **prev_state.get("past_events", {}),
            f"clue_ch{ch_idx}": f"第{ch_idx}章在祠堂侧墙找到新泥印",
        },
        "open_obligations": {
            "north_gate_check": "天亮后需前往北门核查踪迹",
        },
    }
    return {
        "beats": [
            {"summary": f"主角第{ch_idx}次夜查长街动静。", "para_start": 0, "para_end": 0},
            {"summary": "茶铺掌柜现身预警巡逻加强。", "para_start": 1, "para_end": 2},
            {"summary": "绕巷见新泥印后暂返客栈待明。", "para_start": 3, "para_end": 3},
        ],
        "next_state_card": next_state,
        "next_recap": f"前{ch_idx}章主角在青石镇查访并发现祠堂外的新泥印，准备次日赴北门核实。",
        "book_tags": {
            "genre": "悬疑推理",
            "pov": "第三人称有限",
            "tone": "克制悬疑",
            "book_setting": "悬疑古镇夜查故事，第三人称有限视角，节奏沉稳。",
        },
    }


class FakeChatClient:
    """Deterministic fake Magpie client recording all calls for causality and fallback assertions."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 3072,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        call_record = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        self.calls.append(call_record)
        return self.handler(call_record, len(self.calls))


class ReerValidationAndPipelineTests(unittest.TestCase):
    def test_validate_reer_chapter_rejects_12_char_prose_copy_and_ungrounded_entities(self):
        ch = _make_chapter(1)
        prev = empty_state_card()
        good = _valid_reer_payload(1, prev)
        res = validate_reer_chapter(
            beats=good["beats"],
            state_before=prev,
            state_after=good["next_state_card"],
            chapter_text=ch.body,
            num_paragraphs=4,
        )
        self.assertTrue(res["passed"])
        self.assertLess(res["max_beat_overlap"], 12)

        # 12+ char contiguous overlap from chapter prose must fail
        copied = _valid_reer_payload(1, prev)
        copied["beats"][0]["summary"] = "林渊在青石镇长街边缘停住脚步，手里紧握着那枚冰冷"
        self.assertGreaterEqual(find_longest_contiguous_overlap(copied["beats"][0]["summary"], ch.body), 12)
        bad_copy = validate_reer_chapter(
            beats=copied["beats"],
            state_before=prev,
            state_after=copied["next_state_card"],
            chapter_text=ch.body,
            num_paragraphs=4,
        )
        self.assertFalse(bad_copy["passed"])
        self.assertTrue(any("overlap" in e for e in bad_copy["errors"]))

        # Ungrounded new character not present in chapter prose must fail
        hallucinated = _valid_reer_payload(1, prev)
        hallucinated["next_state_card"]["characters"]["虚构剑仙"] = {
            "name": "虚构剑仙",
            "identity_role": "神秘人",
            "location": "天宫",
            "physical_mental": "平静",
            "possessions": [],
            "knowledge": [],
            "goal": "飞升",
            "relations": {},
        }
        bad_ent = validate_reer_chapter(
            beats=hallucinated["beats"],
            state_before=prev,
            state_after=hallucinated["next_state_card"],
            chapter_text=ch.body,
            num_paragraphs=4,
        )
        self.assertFalse(bad_ent["passed"])
        self.assertTrue(any("ungrounded" in e for e in bad_ent["errors"]))

    def test_pipeline_enforces_causality_retries_copy_and_persists_zero_prose(self):
        chapters = [_make_chapter(i) for i in range(1, 4)]
        ch_by_idx = {i: chapters[i - 1] for i in range(1, 4)}
        attempt_counter = {"ch1": 0}

        def handler(call: dict[str, Any], _call_num: int):
            self.assertEqual(call["model"], DEFAULT_REER_MODEL)
            self.assertGreaterEqual(call["max_tokens"], 2048)
            user_msg = call["messages"][1]["content"]
            # Identify which chapter is being processed
            for idx in (1, 2, 3):
                if f"第{idx}章初段" in user_msg:
                    # Causality check: chapter t+1 prose must NEVER appear in chapter t request
                    if idx < 3:
                        self.assertNotIn(f"第{idx + 1}章初段", user_msg)
                    if idx == 1:
                        attempt_counter["ch1"] += 1
                        if attempt_counter["ch1"] == 1:
                            # First attempt copies 14 chars verbatim -> must be rejected and retried
                            bad = _valid_reer_payload(1, empty_state_card())
                            bad["beats"][0]["summary"] = "林渊在青石镇长街边缘停住脚步，手里紧握着"
                            return bad, {"prompt_tokens": 200, "completion_tokens": 180}
                        self.assertIn("overlap", call["messages"][-1]["content"])
                        return _valid_reer_payload(1, empty_state_card()), {
                            "prompt_tokens": 200,
                            "completion_tokens": 200,
                        }
                    prev_st = _valid_reer_payload(idx - 1, empty_state_card())["next_state_card"]
                    return _valid_reer_payload(idx, prev_st), {
                        "prompt_tokens": 220,
                        "completion_tokens": 210,
                    }
            raise AssertionError("unexpected chapter prompt")

        client = FakeChatClient(handler)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "reer_cache"
            nas_mirror_dir = Path(tmp) / "nas_reer_cache"
            synced: list[str] = []

            def mirror_fn(rel_path: str, payload_bytes: bytes) -> None:
                dest = nas_mirror_dir / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload_bytes)
                synced.append(rel_path)

            pipe = ReerPipeline(
                client=client,
                local_cache_dir=cache_dir,
                nas_sync_fn=mirror_fn,
            )
            book_entry = {
                "book_id": "wdndev_book_01",
                "cluster_id": "web_cl_00001",
                "split": "train",
                "source": "wdndev",
                "shard": "data/webnovel_9.jsonl",
                "norm_title": "青石镇夜查",
                "track": "opening",
                "nsfw_source": False,
                "locator": {"kind": "wdndev_jsonl", "title": "青石镇夜查"},
            }
            outcome = pipe.run_book(book_entry, chapters)
            self.assertEqual(outcome["status"], "completed")
            self.assertEqual(attempt_counter["ch1"], 2)  # retried once on 12-char overlap
            self.assertEqual(len(outcome["chapters"]), 3)
            # Chapter 1 state_card_before is strictly empty (s_0 = empty set)
            self.assertEqual(outcome["chapters"][0]["state_card_before"], empty_state_card())
            # Chapter 2 state_card_before equals chapter 1 state_card_after
            self.assertEqual(
                outcome["chapters"][1]["state_card_before"],
                outcome["chapters"][0]["state_card_after"],
            )
            # Dual-write verified & zero prose on disk
            local_file = cache_dir / "train" / "wdndev_book_01.json"
            nas_file = nas_mirror_dir / "train" / "wdndev_book_01.json"
            self.assertTrue(local_file.is_file())
            self.assertTrue(nas_file.is_file())
            self.assertEqual(local_file.read_bytes(), nas_file.read_bytes())
            saved_text = local_file.read_text(encoding="utf-8")
            for ch in chapters:
                self.assertNotIn("留神听着屋檐雨声", saved_text)
                self.assertNotIn("低声提醒", saved_text)
                self.assertIn(ch.sha256, saved_text)

    def test_zmxieli_refusal_deterministically_skips_whole_book_and_tracks_refusal_rate(self):
        chapters = [_make_chapter(i) for i in range(1, 4)]

        def refusing_handler(call: dict[str, Any], call_num: int):
            if call_num == 2:
                raise ModelRefusalError("content_filter triggered on chapter 2")
            return _valid_reer_payload(1, empty_state_card()), {"prompt_tokens": 100, "completion_tokens": 100}

        client = FakeChatClient(refusing_handler)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "reer_cache"
            pipe = ReerPipeline(client=client, local_cache_dir=cache_dir)
            book_entry = {
                "book_id": "zmxieli_book_09",
                "cluster_id": "web_cl_00009",
                "split": "train",
                "source": "zmxieli",
                "shard": "data/train-00000-of-00083.parquet",
                "norm_title": "某禁忌书",
                "track": "opening",
                "nsfw_source": True,
                "locator": {"kind": "zmxieli_parquet", "row_id": 9},
            }
            outcome = pipe.run_book(book_entry, chapters)
            self.assertEqual(outcome["status"], "refused_skipped")
            self.assertEqual(outcome["refusal_chapter_slot"], 1)
            # No partial chapter cache left behind
            self.assertFalse((cache_dir / "train" / "zmxieli_book_09.json").exists())
            self.assertTrue((cache_dir / "refusals" / "zmxieli_book_09.json").is_file())

    def test_blind_holdout_writes_to_sealed_dir_and_is_excluded_from_readable_status_details(self):
        chapters = [_make_chapter(1)]
        client = FakeChatClient(
            lambda _c, _n: (_valid_reer_payload(1, empty_state_card()), {"prompt_tokens": 100, "completion_tokens": 100})
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = ReerPipeline(client=client, local_cache_dir=root / "reer_cache")
            entry = {
                "book_id": "jetaudio_blind_01",
                "cluster_id": "web_cl_00101",
                "split": "blind_holdout",
                "source": "jetaudio",
                "shard": "books/1-32.parquet",
                "norm_title": "绝密盲测小说",
                "track": "opening",
                "nsfw_source": False,
                "locator": {"kind": "jetaudio_parquet", "row_idx": 1},
            }
            outcome = pipe.run_book(entry, chapters, sealed=True)
            self.assertEqual(outcome["status"], "completed")
            self.assertTrue((root / "reer_cache" / "blind_holdout_sealed" / "jetaudio_blind_01.json").is_file())
            self.assertFalse((root / "reer_cache" / "blind_holdout" / "jetaudio_blind_01.json").exists())

            summary = build_status_summary(root)
            self.assertEqual(summary["cache_counts"]["blind_holdout_sealed"], 1)
            # Status summary must never expose blind book titles or state card contents
            self.assertNotIn("绝密盲测小说", json.dumps(summary, ensure_ascii=False))
            self.assertNotIn("青石镇客栈", json.dumps(summary, ensure_ascii=False))

    def test_heterogeneous_review_uses_deepseek_flash_primary_and_falls_back_on_error(self):
        self.assertEqual(DEFAULT_REVIEW_FALLBACK_MODELS[0], "deepseek/deepseek-flash")
        self.assertEqual(DEFAULT_REVIEW_FALLBACK_MODELS[1], "deepseek/deepseek-v4-pro")

        def fallback_handler(call: dict[str, Any], _n: int):
            if call["model"] == "deepseek/deepseek-flash":
                raise ModelRequestError("HTTP 503 primary deepseek-flash temporarily unavailable")
            return {
                "fatal_hallucination": False,
                "spoiler_leak": False,
                "brief_reason": "状态卡与推进节点均立足本章且无剧透。",
            }, {"prompt_tokens": 300, "completion_tokens": 80}

        client = FakeChatClient(fallback_handler)
        ch = _make_chapter(1)
        item = {
            "book_id": "wdndev_book_01",
            "source": "wdndev",
            "chapter_slot_idx": 0,
            "chapter_num": 1,
            "chapter_text": ch.body,
            "record": {
                "state_card_before": empty_state_card(),
                "recap_before": "",
                "beats": _valid_reer_payload(1, empty_state_card())["beats"],
                "state_card_after": _valid_reer_payload(1, empty_state_card())["next_state_card"],
            },
        }
        review = run_heterogeneous_review([item], client=client, models=DEFAULT_REVIEW_FALLBACK_MODELS)
        self.assertEqual(review["total_reviewed"], 1)
        self.assertEqual(review["fatal_or_spoiler_count"], 0)
        self.assertEqual(review["fallback_count"], 1)
        self.assertEqual(review["items"][0]["reviewer_model"], "deepseek/deepseek-v4-pro")
        self.assertTrue(review["items"][0]["fallback_used"])
        self.assertEqual(review["model_counts"]["deepseek/deepseek-v4-pro"], 1)

    def test_heterogeneous_review_rejects_string_booleans_and_triggers_fallback(self):
        def bad_bool_handler(call: dict[str, Any], _n: int):
            if call["model"] == "deepseek/deepseek-flash":
                return {"fatal_hallucination": "false", "spoiler_leak": False, "brief_reason": "bad type"}, {}
            return {"fatal_hallucination": False, "spoiler_leak": False, "brief_reason": "ok"}, {}

        client = FakeChatClient(bad_bool_handler)
        ch = _make_chapter(1)
        item = {
            "book_id": "wdndev_book_01",
            "source": "wdndev",
            "chapter_slot_idx": 0,
            "chapter_num": 1,
            "chapter_text": ch.body,
            "record": {
                "state_card_before": empty_state_card(),
                "recap_before": "",
                "beats": _valid_reer_payload(1, empty_state_card())["beats"],
                "state_card_after": _valid_reer_payload(1, empty_state_card())["next_state_card"],
            },
        }
        review = run_heterogeneous_review([item], client=client, models=DEFAULT_REVIEW_FALLBACK_MODELS)
        self.assertEqual(review["fallback_count"], 1)
        self.assertEqual(review["items"][0]["reviewer_model"], "deepseek/deepseek-v4-pro")

    def test_all_failed_book_is_marked_failed_and_not_written_to_completed_cache(self):
        client = FakeChatClient(lambda _c, _n: ({"invalid": True}, {}))
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "reer_cache"
            pipe = ReerPipeline(client=client, local_cache_dir=cache_dir, max_validation_retries=1)
            entry = {
                "book_id": "wdndev_all_fail",
                "cluster_id": "web_cl_99999",
                "split": "train",
                "source": "wdndev",
                "shard": "data/webnovel_9.jsonl",
                "norm_title": "失败测试书",
                "track": "opening",
                "nsfw_source": False,
                "locator": {},
            }
            outcome = pipe.run_book(entry, [_make_chapter(1)])
            self.assertEqual(outcome["status"], "failed")
            self.assertFalse((cache_dir / "train" / "wdndev_all_fail.json").exists())


class NasProtocolAndCliSmokeTests(unittest.TestCase):
    def test_nas_ssh_command_builder_uses_batch_mode_and_uv_pyarrow(self):
        cmd = build_nas_ssh_command("devnas", needs_pyarrow=True)
        self.assertEqual(cmd[0], "ssh")
        self.assertIn("BatchMode=yes", cmd)
        self.assertIn("devnas", cmd)
        self.assertTrue(any("pyarrow" in part for part in cmd))

    def test_remote_nas_driver_templates_parse_json_booleans_and_nulls_safely(self):
        import ast
        from experiments.lfm3_writer import nas_stream

        sample_cfg = {"nas_root": "/tmp", "book_entry": {"nsfw_source": False, "first_chapter_num": None}, "entries": []}
        for name in ("_REMOTE_SCAN_DRIVER", "_REMOTE_FETCH_DRIVER", "_REMOTE_FINGERPRINT_DRIVER"):
            tmpl = getattr(nas_stream, name)
            rendered = tmpl.replace("__CLEANING_SRC__", json.dumps("x = 1")).replace(
                "__CFG_JSON__", json.dumps(json.dumps(sample_cfg))
            )
            ast.parse(rendered, filename=name)
            self.assertIn("json.loads(", rendered)

    def test_sync_ssh_command_quotes_remote_python_argument(self):
        from experiments.lfm3_writer.nas_stream import NasCorpusReader

        reader = NasCorpusReader()
        cmd = reader.build_sync_ssh_command("train/book_01.json")
        self.assertEqual(cmd[0], "ssh")
        self.assertEqual(len(cmd), 7)
        self.assertTrue(cmd[-1].startswith("python3 -c "))
        self.assertIn("'", cmd[-1])
        with self.assertRaises(ValueError):
            reader.build_sync_ssh_command("../escape.json")

    def test_local_fixture_reader_and_status_cli_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "artifacts"
            out_dir.mkdir()
            (out_dir / "progress.json").write_text(
                json.dumps(
                    {
                        "phase": "pilot",
                        "updated_at": "2026-12-17T01:30:00Z",
                        "books_done": 3,
                        "books_total": 5,
                        "chapters_done": 30,
                        "chapters_total": 50,
                        "hard_pass_chapters": 30,
                        "hard_fail_chapters": 0,
                        "refused_books": 0,
                        "elapsed_sec": 45.0,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rc = cli_main(["status", "--artifacts-dir", str(out_dir), "--json"])
            self.assertEqual(rc, 0)

            # LocalFixtureReader streams chapters without copying prose to extra files
            fixture_books = {"book_a": [_make_chapter(1), _make_chapter(2)]}
            reader = LocalFixtureReader(fixture_books)
            fetched = reader.fetch_book_chapters({"book_id": "book_a", "chapter_sha256s": [c.sha256 for c in fixture_books["book_a"]]})
            self.assertEqual(len(fetched), 2)
            self.assertEqual(fetched[0].sha256, fixture_books["book_a"][0].sha256)


if __name__ == "__main__":
    unittest.main()
