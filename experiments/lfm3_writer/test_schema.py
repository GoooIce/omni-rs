"""TDD unit tests for Narrative state card, Chapter beats, continuation shell, and SH-PRM slicing."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.lfm3_writer.schema import (  # noqa: E402
    BOOK_SETTING_HEADER,
    CHAPTER_BEATS_HEADER,
    EOT_TOKEN,
    PREV_TAIL_HEADER,
    RECAP_HEADER,
    SOT_TOKEN,
    STATE_CARD_HEADER,
    SchemaValidationError,
    empty_state_card,
    parse_state_card_lines,
    render_continuation_prompt,
    render_state_card,
    slice_short_horizon,
    validate_beats,
    validate_state_card,
)


def _sample_card() -> dict:
    return {
        "characters": {
            "林渊": {
                "name": "林渊",
                "identity_role": "落魄书生",
                "location": "青石镇客栈",
                "physical_mental": "左臂擦伤、疲惫",
                "possessions": ["青铜钥匙", "破旧账本"],
                "knowledge": ["城主已失踪三日", "客栈掌柜知情"],
                "goal": "查明城主失踪真相",
                "relations": {"苏晴": "同行伙伴", "周掌柜": "戒备"},
            },
            "苏晴": {
                "name": "苏晴",
                "identity_role": "药铺学徒",
                "location": "青石镇客栈",
                "physical_mental": "镇定",
                "possessions": [],
                "knowledge": [],
                "goal": "找回失踪师兄",
                "relations": {"林渊": "合作"},
            },
        },
        "past_events": {
            "inn_ambush": "林渊在客栈二楼躲过黑衣人试探",
            "ledger_found": "二人在暗格中翻出残缺账本",
        },
        "open_obligations": {
            "missing_mayor": "青石镇城主失踪三日下落不明",
            "bronze_key_lock": "青铜钥匙对应的锁孔尚未找到",
        },
    }


class NarrativeStateCardTests(unittest.TestCase):
    def test_empty_state_card_validates_and_roundtrips_losslessly(self):
        card = empty_state_card()
        validate_state_card(card)
        rendered = render_state_card(card)
        self.assertNotIn("{", rendered)
        self.assertNotIn("}", rendered)
        parsed = parse_state_card_lines(rendered)
        self.assertEqual(parsed, card)

    def test_populated_state_card_roundtrips_with_delimiters_and_literal_wu(self):
        card = _sample_card()
        card["characters"]["林渊"]["possessions"] = ["无", "钥匙|甲", "符；乙=丙:丁"]
        card["characters"]["林渊"]["relations"] = {"周掌柜": "警惕:暗中观察；不可信"}
        card["past_events"]["special_note"] = "密信写有=号与|分隔"
        validate_state_card(card)

        rendered = render_state_card(card)
        self.assertIn("姓名=林渊", rendered)
        self.assertIn("【既定事实】", rendered)
        self.assertIn("【未结伏笔】", rendered)
        parsed = parse_state_card_lines(rendered)
        self.assertEqual(parsed, card)

    def test_rejects_additional_top_level_and_character_properties(self):
        bad_top = _sample_card()
        bad_top["extra_field"] = "forbidden"
        with self.assertRaises(SchemaValidationError):
            validate_state_card(bad_top)

        bad_char = _sample_card()
        bad_char["characters"]["林渊"]["cultivation_realm"] = "筑基期"
        with self.assertRaises(SchemaValidationError):
            validate_state_card(bad_char)

    def test_rejects_more_than_ten_active_characters_and_mismatched_key(self):
        too_many = empty_state_card()
        for i in range(11):
            name = f"角色{i}"
            too_many["characters"][name] = {
                "name": name,
                "identity_role": "路人",
                "location": "镇口",
                "physical_mental": "正常",
                "possessions": [],
                "knowledge": [],
                "goal": "离开",
                "relations": {},
            }
        with self.assertRaises(SchemaValidationError):
            validate_state_card(too_many)

        mismatch = _sample_card()
        mismatch["characters"]["林渊"]["name"] = "他人"
        with self.assertRaises(SchemaValidationError):
            validate_state_card(mismatch)

    def test_rejects_non_snake_case_event_or_obligation_keys(self):
        bad_event = _sample_card()
        bad_event["past_events"]["NotSnakeCase"] = "非法键"
        with self.assertRaises(SchemaValidationError):
            validate_state_card(bad_event)

        bad_ob = _sample_card()
        bad_ob["open_obligations"]["中文键"] = "非法键"
        with self.assertRaises(SchemaValidationError):
            validate_state_card(bad_ob)


class ChapterBeatsTests(unittest.TestCase):
    def test_validates_ordered_beats_within_180_chars_and_paragraph_bounds(self):
        beats = [
            {"summary": "主角夜探后院发现密道入口。", "para_start": 0, "para_end": 2},
            {"summary": "与巡夜护卫短暂周旋后脱身。", "para_start": 3, "para_end": 5},
            {"summary": "在密室找到残缺印信并留下悬念。", "para_start": 6, "para_end": 8},
        ]
        validate_beats(beats, num_paragraphs=9)

    def test_rejects_count_char_budget_extra_keys_and_non_monotonic_ranges(self):
        # Too few beats (<3)
        with self.assertRaises(SchemaValidationError):
            validate_beats(
                [
                    {"summary": "第一段。", "para_start": 0, "para_end": 1},
                    {"summary": "第二段。", "para_start": 2, "para_end": 3},
                ],
                num_paragraphs=4,
            )

        # Exceeds 180 total chars
        long_beats = [
            {"summary": "甲" * 70, "para_start": 0, "para_end": 1},
            {"summary": "乙" * 70, "para_start": 2, "para_end": 3},
            {"summary": "丙" * 50, "para_start": 4, "para_end": 5},
        ]
        with self.assertRaises(SchemaValidationError):
            validate_beats(long_beats, num_paragraphs=6)

        # Out of bounds or reversed range
        bad_range = [
            {"summary": "一", "para_start": 0, "para_end": 3},
            {"summary": "二", "para_start": 2, "para_end": 2},
            {"summary": "三", "para_start": 4, "para_end": 9},
        ]
        with self.assertRaises(SchemaValidationError):
            validate_beats(bad_range, num_paragraphs=6)

        # Additional property
        extra_key = [
            {"summary": "一", "para_start": 0, "para_end": 1, "quote": "原话"},
            {"summary": "二", "para_start": 2, "para_end": 3},
            {"summary": "三", "para_start": 4, "para_end": 5},
        ]
        with self.assertRaises(SchemaValidationError):
            validate_beats(extra_key, num_paragraphs=6)


class ContinuationPromptAndShortHorizonTests(unittest.TestCase):
    def test_continuation_prompt_uses_pure_chinese_shell_without_chatml_or_iscot(self):
        beats = [
            {"summary": "夜访药铺打听城主旧事。", "para_start": 0, "para_end": 2},
            {"summary": "发现药柜暗格藏有密信。", "para_start": 3, "para_end": 5},
            {"summary": "门外脚步逼近被迫撤离。", "para_start": 6, "para_end": 8},
        ]
        prompt = render_continuation_prompt(
            book_setting="题材：悬疑推理；人称：第三人称有限视角；基调：克制冷峻。",
            state_card=_sample_card(),
            recap="",
            prev_tail="",
            beats=beats,
            chapter_num=1,
            target_chars_min=2000,
            target_chars_max=3500,
        )
        self.assertTrue(prompt.startswith(SOT_TOKEN))
        self.assertEqual(SOT_TOKEN, "<|startoftext|>")
        self.assertEqual(EOT_TOKEN, "<|endoftext|>")
        for forbidden in (
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "<global_plan>",
            "<step_plan>",
            "<content>",
            "<reflection>",
            "<FINISHED>",
        ):
            self.assertNotIn(forbidden, prompt)

        # Exact block order
        positions = [
            prompt.index(BOOK_SETTING_HEADER),
            prompt.index(STATE_CARD_HEADER),
            prompt.index(RECAP_HEADER),
            prompt.index(PREV_TAIL_HEADER),
            prompt.index(CHAPTER_BEATS_HEADER),
            prompt.index("[第1章 正文]"),
        ]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("目标字数：2000–3500字", prompt)
        self.assertTrue(prompt.endswith("[第1章 正文]\n"))

    def test_short_horizon_slices_follow_paragraph_boundaries_and_map_beats(self):
        # 9 paragraphs x 350 chars = 3150 chars -> should partition cleanly into 3 slices of ~1050 chars each
        paragraphs = [f"第{i}段：" + ("风声掠过屋檐，" * 50) for i in range(9)]
        beats = [
            {"summary": "节点一", "para_start": 0, "para_end": 2},
            {"summary": "节点二", "para_start": 3, "para_end": 5},
            {"summary": "节点三", "para_start": 6, "para_end": 8},
        ]
        slices = slice_short_horizon(paragraphs, beats, min_chars=800, max_chars=1500)
        self.assertIn(len(slices), (2, 3))
        # Exact lossless coverage of all paragraphs
        self.assertEqual(slices[0].para_start, 0)
        self.assertEqual(slices[-1].para_end, len(paragraphs) - 1)
        for i in range(1, len(slices)):
            self.assertEqual(slices[i].para_start, slices[i - 1].para_end + 1)
            self.assertEqual(slices[i].prefix_para_end, slices[i - 1].para_end)
        self.assertIsNone(slices[0].prefix_para_end)
        for sl in slices:
            self.assertGreaterEqual(sl.char_count, 800)
            self.assertLessEqual(sl.char_count, 1500)
            self.assertGreaterEqual(len(sl.local_beats), 1)
        # Reassembling paragraphs reproduces the chapter byte-for-byte
        rebuilt = []
        for sl in slices:
            rebuilt.extend(paragraphs[sl.para_start : sl.para_end + 1])
        self.assertEqual(rebuilt, paragraphs)

    def test_short_horizon_slices_handle_few_very_long_paragraphs_without_assertion(self):
        # 2 giant paragraphs (2000 chars each = 4000 chars) -> min_k must clamp to len(paragraphs)=2
        paragraphs = ["甲" * 2000, "乙" * 2000]
        beats = [
            {"summary": "节点一", "para_start": 0, "para_end": 0},
            {"summary": "节点二", "para_start": 0, "para_end": 1},
            {"summary": "节点三", "para_start": 1, "para_end": 1},
        ]
        slices = slice_short_horizon(paragraphs, beats, min_chars=800, max_chars=1500)
        self.assertEqual(len(slices), 2)
        self.assertEqual((slices[0].para_start, slices[0].para_end), (0, 0))
        self.assertEqual((slices[1].para_start, slices[1].para_end), (1, 1))


if __name__ == "__main__":
    unittest.main()
