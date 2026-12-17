"""TDD unit tests for cleaning, Book-cluster split, Inputs fingerprint, and LeakGuard."""

from __future__ import annotations

import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.lfm3_writer.cleaning import (  # noqa: E402
    BookCandidate,
    clean_and_extract_chapters,
    cluster_and_split_books,
    compute_inputs_fingerprint,
    is_modern_vernacular,
    minhash_signature,
    normalize_title,
    winnow_shingle_hashes,
)
from experiments.lfm3_writer.leak_guard import (  # noqa: E402
    LeakGuard,
    LeakGuardError,
)


_SYNTH_PLACES = (
    "青石巷", "望江码头", "旧书局", "北城茶楼", "松林驿站", "红砖厂房", "河西集市", "钟楼广场",
    "东门药铺", "南山渡口", "灰墙医院", "铁桥尽头", "长街当铺", "风雪客栈", "古井院落", "竹林小筑",
)
_SYNTH_ACTIONS = (
    "慢慢推开木门", "低头翻看旧账本", "沿着湿滑石阶走下去", "抬眼望向灰暗天空",
    "把折叠纸条塞回口袋", "站在灯影里停顿片刻", "仔细核对门牌编号", "顺着走廊尽头听脚步声",
    "轻轻敲了三下柜台", "把油灯挪到桌子边缘", "转身朝巷口方向走去", "在雨檐下收起长伞",
)
_SYNTH_THOUGHTS = (
    "心里却怎么也静不下来，总觉得这件事情背后还藏着别的缘由。",
    "大家嘴上虽然都说已经结束，可每个人眼睛里都带着藏不住的戒备。",
    "时间拖得越久，留下的线索反而越是零碎，谁也没法轻易下结论。",
    "他早就听过类似的传闻，只是没想到今天竟然会轮到自己亲自面对。",
    "眼前的细节和昨夜听到的说法完全对不上，中间肯定漏了关键一环。",
    "她没有立刻回答，只是端起茶杯轻轻吹开热气，似乎在等对方先开口。",
)


def _make_vernacular_chapter(seed_tag: str, chap_idx: int, chars: int = 2200) -> str:
    # Seeded synthetic modern vernacular Chinese prose so distinct books have distinct shingles
    seed_int = int(hashlib.sha256(f"{seed_tag}:{chap_idx}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed_int)
    paras = []
    idx = 0
    while sum(len(p) for p in paras) < chars:
        p1 = rng.choice(_SYNTH_PLACES)
        p2 = rng.choice(_SYNTH_PLACES)
        a1 = rng.choice(_SYNTH_ACTIONS)
        a2 = rng.choice(_SYNTH_ACTIONS)
        t1 = rng.choice(_SYNTH_THOUGHTS)
        t2 = rng.choice(_SYNTH_THOUGHTS)
        num = rng.randrange(100, 9999)
        paras.append(
            f"第{chap_idx}回之{idx}（记号{seed_tag}_{num}）：那天傍晚，他在{p1}附近{a1}，又去{p2}{a2}。{t1}{t2}"
        )
        idx += 1
    return "\n".join(paras)


def _make_candidate(
    book_id: str,
    source: str,
    title: str,
    *,
    track: str = "opening",
    body_seed: str | None = None,
    proper_nouns: tuple[str, ...] = (),
    nsfw_source: bool = False,
) -> BookCandidate:
    tag = body_seed or book_id
    chapters_text = [_make_vernacular_chapter(tag, i + 1, chars=2000) for i in range(10)]
    joined = "\n".join(chapters_text)
    hashes = winnow_shingle_hashes(joined)
    mh = minhash_signature(joined)
    return BookCandidate(
        book_id=book_id,
        source=source,
        shard=f"{source}/shard0",
        raw_title=title,
        norm_title=normalize_title(title),
        track=track,
        first_chapter_num=1 if track == "opening" else 120,
        chapter_indices=list(range(10)),
        chapter_char_counts=[len(c) for c in chapters_text],
        chapter_sha256s=[f"{book_id}_sha_{i:02d}".ljust(64, "0")[:64] for i in range(10)],
        fffd_ratio=0.0,
        encoding="utf-8",
        nsfw_source=nsfw_source,
        minhash=mh,
        winnow_hashes=hashes,
        proper_nouns=list(proper_nouns),
    )


class CleaningTests(unittest.TestCase):
    def test_normalize_title_strips_brackets_author_edition_and_prefixes(self):
        self.assertEqual(normalize_title("《废土》（校对版全本）作者：黑天魔神"), "废土")
        self.assertEqual(normalize_title("070_青石客栈.txt"), "青石客栈")
        self.assertEqual(normalize_title("【完本】青石客栈（精校）"), "青石客栈")
        self.assertEqual(normalize_title("100_青石客栈"), "青石客栈")

    def test_rejects_high_fffd_and_classical_and_stage_script_text(self):
        # > 0.1% U+FFFD
        corrupted = ("这是正常的白话文句子，他在街上慢慢走着。" * 50) + ("\ufffd" * 5)
        res = clean_and_extract_chapters(corrupted, source="lainka0o0", raw_title="坏编码书")
        self.assertFalse(res.eligible)
        self.assertIn("fffd", res.reject_reason)

        # Classical Chinese
        classical = (
            "子曰：学而时习之，不亦说乎？有朋自远方来，不亦乐乎？"
            "夫君子之行，静以修身，俭以养德。非淡泊无以明志，非宁静无以致远。"
            "遂乃观其志，察其言，盖天下之理皆存于斯焉，岂可轻忽哉？"
        ) * 20
        self.assertFalse(is_modern_vernacular(classical))

        # Stage script
        script = "\n".join(
            [
                "甲：你为什么现在才来？",
                "乙：路上堵车了，我没办法。",
                "甲：把东西交出来吧。",
                "丙：先别急，听他说完。",
            ]
            * 40
        )
        self.assertFalse(is_modern_vernacular(script))

    def test_strips_front_matter_short_chapters_and_classifies_opening_vs_mid_book(self):
        parts = [
            "作品相关 设定说明\n" + _make_vernacular_chapter("fm1", 0, 1800),
            "楔子 雨夜\n" + _make_vernacular_chapter("fm2", 0, 1800),
            "上架感言\n" + "感谢各位读者支持，明天中午十二点正式上架，求首订求月票。" * 10,
            "第1章 初入青石镇\n" + _make_vernacular_chapter("open", 1, 2100),
            "第2章 碎章请假\n今天身体不适请假一天。",  # < 200 chars -> dropped
        ]
        for ch in range(2, 12):
            parts.append(f"第{ch}章 追踪第{ch}步\n" + _make_vernacular_chapter("open", ch, 2200))
        raw_text = "\n\n".join(parts)

        res = clean_and_extract_chapters(raw_text, source="lainka0o0", raw_title="青石镇迷案")
        self.assertTrue(res.eligible, msg=res.reject_reason)
        self.assertEqual(res.track, "opening")
        self.assertEqual(res.first_chapter_num, 1)
        self.assertEqual(len(res.selected_chapters), 10)
        self.assertTrue(all(len(c.body) >= 1500 for c in res.selected_chapters))

        # Mid-book chapters (starting at ch 119)
        mid_chapters = [
            (f"第{119 + i}章 途中风波", _make_vernacular_chapter("mid", 119 + i, 2300))
            for i in range(10)
        ]
        res_mid = clean_and_extract_chapters(
            mid_chapters, source="webnovelbench", raw_title="废土"
        )
        self.assertTrue(res_mid.eligible, msg=res_mid.reject_reason)
        self.assertEqual(res_mid.track, "mid_book")
        self.assertEqual(res_mid.first_chapter_num, 119)


class BookClusterSplitAndFingerprintTests(unittest.TestCase):
    def test_deduplicates_across_sources_by_title_and_body_shingles_and_enforces_quotas(self):
        sources = ["jetaudio", "wdndev", "zmxieli", "lainka0o0", "webnovelbench"]
        web_cands: list[BookCandidate] = []
        # 5 sources x 55 opening books + 10 mid_book each
        for s_idx, src in enumerate(sources):
            for i in range(55):
                bid = f"{src}_open_{i:03d}"
                web_cands.append(
                    _make_candidate(
                        bid,
                        src,
                        f"独特书名_{s_idx}_{i:03d}",
                        track="opening",
                        body_seed=f"unique_body_{s_idx}_{i:03d}",
                        nsfw_source=(src == "zmxieli"),
                    )
                )
            for i in range(10):
                bid = f"{src}_mid_{i:03d}"
                web_cands.append(
                    _make_candidate(
                        bid,
                        src,
                        f"中段书名_{s_idx}_{i:03d}",
                        track="mid_book",
                        body_seed=f"unique_mid_{s_idx}_{i:03d}",
                        nsfw_source=(src == "zmxieli"),
                    )
                )

        # Inject two tricky cross-source duplicates:
        # (a) Same normalized title with different wrappers across jetaudio and wdndev
        web_cands.append(
            _make_candidate(
                "wdndev_dup_title",
                "wdndev",
                "《独特书名_0_000》（精校版）作者：某人",
                track="opening",
                body_seed="different_body_same_title",
            )
        )
        # (b) Completely renamed title across lainka0o0 and zmxieli sharing identical prose body
        web_cands.append(
            _make_candidate(
                "zmxieli_dup_body",
                "zmxieli",
                "完全改名后的盗版壳",
                track="opening",
                body_seed="unique_body_3_001",
                nsfw_source=True,
            )
        )

        # Protection candidates: 35 qhchina + 35 shjwudp
        prot_cands: list[BookCandidate] = []
        for i in range(35):
            prot_cands.append(
                _make_candidate(
                    f"qhchina_{i:03d}",
                    "qhchina",
                    f"名著_{i:03d}",
                    track="opening",
                    body_seed=f"prot_qh_{i:03d}",
                )
            )
            prot_cands.append(
                _make_candidate(
                    f"shjwudp_{i:03d}",
                    "shjwudp",
                    f"近代白话_{i:03d}",
                    track="opening",
                    body_seed=f"prot_sh_{i:03d}",
                )
            )

        manifest1 = cluster_and_split_books(web_cands, prot_cands, seed=42)
        manifest2 = cluster_and_split_books(web_cands, prot_cands, seed=42)
        self.assertEqual(manifest1, manifest2)

        splits = manifest1["splits"]
        self.assertEqual(len(splits["train"]), 150)
        self.assertEqual(sum(1 for b in splits["train"] if b["track"] == "opening"), 120)
        self.assertEqual(sum(1 for b in splits["train"] if b["track"] == "mid_book"), 30)
        self.assertEqual(len(splits["val"]), 20)
        self.assertEqual(len(splits["dev_holdout"]), 20)
        self.assertEqual(len(splits["blind_holdout"]), 30)
        self.assertEqual(len(splits["prot_fit"]), 30)
        self.assertEqual(len(splits["prot_holdout"]), 30)

        # Strict opening-only on val / dev_holdout / blind_holdout
        for eval_split in ("val", "dev_holdout", "blind_holdout"):
            self.assertTrue(all(b["track"] == "opening" for b in splits[eval_split]))

        # Per-source cap <= 25% in every webnovel split
        for sp_name in ("train", "val", "dev_holdout", "blind_holdout"):
            rows = splits[sp_name]
            cap = int(len(rows) * 0.25)
            counts: dict[str, int] = {}
            for row in rows:
                counts[row["source"]] = counts.get(row["source"], 0) + 1
            for src, cnt in counts.items():
                self.assertLessEqual(cnt, cap, f"{sp_name} source {src} count {cnt} > cap {cap}")

        # Zero duplicate cluster spanning multiple splits (both title-dup and body-dup merged)
        self.assertGreaterEqual(manifest1["dedup_stats"]["webnovel_clusters_merged"], 2)
        all_cluster_ids = [b["cluster_id"] for sp in splits.values() for b in sp]
        self.assertEqual(len(all_cluster_ids), len(set(all_cluster_ids)))

        # Inputs fingerprint changes deterministically when model or manifest changes
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "model"
            mdir.mkdir()
            (mdir / "config.json").write_text('{"model_type":"lfm3"}', encoding="utf-8")
            (mdir / "tokenizer.json").write_text('{"version":"1"}', encoding="utf-8")
            fp1 = compute_inputs_fingerprint(mdir, manifest1)
            fp2 = compute_inputs_fingerprint(mdir, manifest1)
            self.assertEqual(fp1["digest"], fp2["digest"])
            (mdir / "config.json").write_text('{"model_type":"lfm3","changed":true}', encoding="utf-8")
            fp3 = compute_inputs_fingerprint(mdir, manifest1)
            self.assertNotEqual(fp1["digest"], fp3["digest"])

            # Missing or empty model_dir must fail loudly
            with self.assertRaises(FileNotFoundError):
                compute_inputs_fingerprint(Path(tmp) / "missing_model", manifest1)
            empty_dir = Path(tmp) / "empty_model"
            empty_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                compute_inputs_fingerprint(empty_dir, manifest1)


class LeakGuardTests(unittest.TestCase):
    def test_blocks_protected_ids_titles_proper_nouns_shingles_and_persists_zero_prose(self):
        train_prose = _make_vernacular_chapter("共用主角陆明在长安城行走", 1, 1800)
        hold_prose = (
            "深夜十一点，刑警陈墨寒推开望江旧医院三楼解剖室的铁门。"
            "走廊尽头的应急灯忽明忽暗，墙皮剥落处残留着一道极细的银色划痕，空气里飘着潮湿的消毒水气味。"
            "法医沈知微低头检查那枚刻着编号七零九的铜牌，声音压得很低，生怕惊动楼下值班室里的人。"
        ) * 10
        val_prose = (
            "大雪封山第三日，镖师顾长庚背着玄铁匣踏过断魂桥，桥下冰层发出清脆裂响。"
        ) * 15

        manifest = {
            "version": "corpus_manifest_v1",
            "splits": {
                "train": [
                    {
                        "book_id": "wdndev_train_001",
                        "cluster_id": "cl_train_1",
                        "source": "wdndev",
                        "norm_title": "长安夜行录",
                        "chapter_sha256s": ["a" * 64],
                        "duplicate_aliases": [],
                    }
                ],
                "val": [
                    {
                        "book_id": "jetaudio_val_001",
                        "cluster_id": "cl_val_1",
                        "source": "jetaudio",
                        "norm_title": "断魂桥雪夜",
                        "chapter_sha256s": ["b" * 64],
                        "duplicate_aliases": [{"book_id": "alias_val_99", "norm_title": "雪夜镖行"}],
                    }
                ],
                "blind_holdout": [
                    {
                        "book_id": "lainka0o0_blind_001",
                        "cluster_id": "cl_blind_1",
                        "source": "lainka0o0",
                        "norm_title": "望江旧医院档案",
                        "chapter_sha256s": ["c" * 64],
                        "duplicate_aliases": [],
                    }
                ],
                "dev_holdout": [],
                "prot_fit": [],
                "prot_holdout": [],
            },
        }
        fp_by_book = {
            "wdndev_train_001": {
                "proper_nouns": ["陆明", "长安城"],
                "winnow_hashes": winnow_shingle_hashes(train_prose),
            },
            "jetaudio_val_001": {
                "proper_nouns": ["顾长庚", "断魂桥", "陆明"],  # 陆明 shared with train -> allowed
                "winnow_hashes": winnow_shingle_hashes(val_prose),
            },
            "lainka0o0_blind_001": {
                "proper_nouns": ["陈墨寒", "沈知微"],
                "winnow_hashes": winnow_shingle_hashes(hold_prose),
            },
        }

        guard = LeakGuard.from_manifest_and_fingerprints(manifest, fp_by_book)

        with tempfile.TemporaryDirectory() as tmp:
            gpath = Path(tmp) / "leak_guard_v1.json"
            guard.save(gpath)
            raw_saved = gpath.read_text(encoding="utf-8")
            # Zero raw prose sentences persisted in guard file
            self.assertNotIn("推开望江旧医院三楼解剖室的铁门", raw_saved)
            self.assertNotIn("背着玄铁匣踏过断魂桥", raw_saved)
            loaded = LeakGuard.load(gpath)

        # Clean train text (including shared name 陆明) must pass
        loaded.verify_text("train_prompt", "陆明走进长安城西市，买了一盏油灯。")

        # Protected book_id & alias book_id blocked
        with self.assertRaises(LeakGuardError):
            loaded.verify_text("cand", "reference lainka0o0_blind_001 here")
        with self.assertRaises(LeakGuardError):
            loaded.verify_text("cand", "alias_val_99 leaked")

        # Protected normalized title & alias title blocked
        with self.assertRaises(LeakGuardError):
            loaded.verify_text("cand", "模仿《望江旧医院档案》的开篇写法")
        with self.assertRaises(LeakGuardError):
            loaded.verify_text("cand", "参考雪夜镖行设定")

        # Protected chapter SHA-256 blocked
        with self.assertRaises(LeakGuardError):
            loaded.verify_text("cand", "sha=" + ("c" * 64))

        # Protected distinctive proper noun blocked
        with self.assertRaises(LeakGuardError):
            loaded.verify_text("cand", "主角陈墨寒走进了房间")

        # Arbitrary 32-char contiguous substring from protected prose blocked by winnowed shingle hash
        sub32 = "走廊尽头的应急灯忽明忽暗，墙皮剥落处残留着一道极细的银色划痕，空气里飘着潮湿"
        self.assertIn(sub32, hold_prose)
        self.assertGreaterEqual(len(sub32), 32)
        self.assertNotIn("陈墨寒", sub32)
        self.assertNotIn("沈知微", sub32)
        self.assertNotIn("望江旧医院档案", sub32)
        with self.assertRaises(LeakGuardError):
            loaded.verify_text("cand", "前文铺垫：" + sub32 + "后续发展")


if __name__ == "__main__":
    unittest.main()
