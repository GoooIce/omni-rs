"""Corpus cleaning, vernacular filtering, Book-cluster split, and Inputs fingerprint (#113/#118).

Zero copyrighted prose is persisted by this module: chapters are processed in memory and reduced
to structural metadata, chapter SHA-256 digests, MinHash signatures, winnowed shingle hashes,
and distinctive proper nouns.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
from typing import Any, Mapping, Sequence

# --- Constants ---

MAX_FFFD_RATIO = 0.001  # <= 0.1%
MIN_CHAPTER_CHARS = 200
WEBNOVEL_CHAPTER_MEDIAN_MIN = 1500
WEBNOVEL_CHAPTER_MEDIAN_MAX = 5000
WEBNOVEL_CHAPTER_SOFT_MIN = 1000
WEBNOVEL_CHAPTER_SOFT_MAX = 6500
WEBNOVEL_MAJORITY_MIN_COUNT = 6  # >= 6 of 10 chapters inside [1500, 5000] (or soft range fallback)
REQUIRED_CONSECUTIVE_CHAPTERS = 10

WINNOW_K = 15
WINNOW_W = 14  # Guarantees catching any >= (k + w - 1) = 28 normalized chars (~32 raw chars)
MINHASH_NUM_PERMS = 64
MINHASH_BANDS = 16
MINHASH_ROWS_PER_BAND = 4
MINHASH_JACCARD_THRESHOLD = 0.25
_MERSENNE_PRIME = (1 << 61) - 1

DEFAULT_WEBNOVEL_QUOTAS = {
    "blind_holdout": {"total": 30, "opening": 30, "mid_book": 0},
    "dev_holdout": {"total": 20, "opening": 20, "mid_book": 0},
    "val": {"total": 20, "opening": 20, "mid_book": 0},
    "train": {"total": 150, "opening": 120, "mid_book": 30},
}
DEFAULT_PROTECTION_QUOTAS = {
    "prot_fit": 30,
    "prot_holdout": 30,
}

# Deterministic MinHash permutation coefficients
def _build_minhash_coeffs(num_perms: int) -> tuple[tuple[int, int], ...]:
    rng = random.Random(20261217)
    return tuple(
        (rng.randrange(1, _MERSENNE_PRIME), rng.randrange(0, _MERSENNE_PRIME))
        for _ in range(num_perms)
    )


_MINHASH_COEFFS = _build_minhash_coeffs(MINHASH_NUM_PERMS)

# --- Title normalization & Chinese numeral parsing ---

_EDITION_BRACKET_RE = re.compile(
    r"[（(\[【][^）)\]】]{0,30}(?:校对|精校|全本|完本|完结|未删减|无删减|整理|修订|TXT|txt|实体|出版|连载|番外)[^）)\]】]{0,20}[）)\]】]"
)
_AUTHOR_TAIL_RE = re.compile(r"(?:\s*作者\s*[:：]\s*.*$)")
_TITLE_PUNCT_RE = re.compile(r"[\s《》〈〉「」『』【】\[\]()（）·•・—\-_:：,，.。!！?？'\"“”‘’/\\~～]+")


def normalize_title(title: str) -> str:
    """Normalize a book title across heterogeneous corpus naming conventions."""
    s = title.strip()
    s = re.sub(r"\.(?:txt|json|epub|md)$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^\d+_+", "", s)
    s = _AUTHOR_TAIL_RE.sub("", s)
    s = _EDITION_BRACKET_RE.sub("", s)
    s = _TITLE_PUNCT_RE.sub("", s)
    return s.lower()


_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "壹": 1,
    "贰": 2,
    "叁": 3,
    "肆": 4,
    "伍": 5,
    "陆": 6,
    "柒": 7,
    "捌": 8,
    "玖": 9,
}
_CN_UNITS = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000, "万": 10000}


def parse_chinese_int(token: str) -> int | None:
    """Parse an Arabic or Chinese numeral string into a positive integer."""
    t = token.strip()
    if not t:
        return None
    if t.isdigit():
        return int(t)
    # Positional Chinese digits like 零零一 or 一二三
    if all(ch in _CN_DIGITS for ch in t):
        val = 0
        for ch in t:
            val = val * 10 + _CN_DIGITS[ch]
        return val
    total = 0
    section = 0
    num = 0
    for ch in t:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if unit == 10000:
                section = (section + (num if num else (1 if section == 0 else 0))) * unit
                total += section
                section = 0
                num = 0
            else:
                if num == 0 and unit == 10 and section == 0:
                    num = 1
                section += num * unit
                num = 0
        else:
            return None
    return total + section + num


# --- Chapter splitting & front-matter stripping ---

_CHAPTER_LINE_RE = re.compile(
    r"^(?:[ \t\u3000]*)(?:"
    r"【?第\s*([零〇一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟0-9]{1,9})\s*([章节回卷集部篇])】?"
    r"|Chapter[ \t]+([0-9]{1,6})"
    r")([^\n]{0,80})$",
    re.MULTILINE,
)

_FRONT_MATTER_HEADING_RE = re.compile(
    r"^(?:[ \t\u3000]*)(?:【?)(?:楔子|序章|序言|序幕|引子|前言|作品相关|上架感言|作者的话|作者感言|"
    r"人物设定|角色介绍|内容简介|简介|目录|完本感言|致谢|请假条|新书预告|卷首语|题记|背景设定|发书感言|单章)"
    r"(?:】?)(?:[\s:：\-—·].{0,40})?$"
)
_FRONT_MATTER_INLINE_RE = re.compile(
    r"(?:楔子|序章|序言|引子|前言|作品相关|上架感言|作者的话|作者感言|人物设定|角色介绍|"
    r"内容简介|完本感言|请假条|新书预告|单章|推书|求月票|求首订|设定集|世界观说明)"
)

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_MODERN_MARKERS = frozenset("的了是在我有他她你这那就都也还不说看去来着过吗呢吧啊个把被让给")
_CLASSICAL_MARKERS = frozenset("之乎者也矣焉哉曰夫盖乃遂岂汝吾尔卿朕")
_SCRIPT_LINE_RE = re.compile(r"^[\u4e00-\u9fff]{1,6}\s*[:：]\s*\S+")
_SHINGLE_KEEP_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")


def fffd_ratio(text: str) -> float:
    """Return fraction of U+FFFD replacement characters in text."""
    if not text:
        return 1.0
    return text.count("\ufffd") / len(text)


def decode_bytes_clean(raw: bytes) -> tuple[str | None, str]:
    """Decode raw bytes to UTF-8 text; returns (None, 'corrupt') on decode failure."""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            text = raw.decode(enc)
            return text, "utf-8" if enc.startswith("utf-8") else enc
        except UnicodeDecodeError:
            continue
    return None, "corrupt"


def is_modern_vernacular(text: str) -> bool:
    """Filter out classical Chinese, stage scripts, non-Chinese dumps, and garbled text."""
    stripped = "".join(text.split())
    if len(stripped) < MIN_CHAPTER_CHARS:
        return False
    cjk_chars = _CJK_CHAR_RE.findall(stripped)
    n_cjk = len(cjk_chars)
    if n_cjk / len(stripped) < 0.50:
        return False

    modern_cnt = sum(1 for c in cjk_chars if c in _MODERN_MARKERS)
    classical_cnt = sum(1 for c in cjk_chars if c in _CLASSICAL_MARKERS)
    modern_rate = modern_cnt / n_cjk
    classical_rate = classical_cnt / n_cjk

    if modern_rate < 0.030:
        return False
    if classical_rate > 0.035 and classical_rate >= modern_rate * 0.65:
        return False

    # Reject stage scripts / dialogue-label transcripts ("甲：...\n乙：...")
    non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(non_empty_lines) >= 8:
        script_lines = sum(1 for ln in non_empty_lines if _SCRIPT_LINE_RE.match(ln))
        if script_lines / len(non_empty_lines) > 0.35:
            return False
    return True


def _parse_chapter_num_from_title(title: str) -> int | None:
    m = _CHAPTER_LINE_RE.search(title.strip())
    if not m:
        return None
    if m.group(1) is not None:
        return parse_chinese_int(m.group(1))
    if m.group(3) is not None:
        return int(m.group(3))
    return None


def _is_front_matter_title(title: str) -> bool:
    t = title.strip()
    if not t:
        return False
    if _FRONT_MATTER_HEADING_RE.match(t):
        return True
    # Only flag inline front-matter keywords if it is NOT a regular numbered chapter (e.g. 第5章 序幕)
    if _parse_chapter_num_from_title(t) is None and _FRONT_MATTER_INLINE_RE.search(t):
        return True
    if "作品相关" in t or "上架感言" in t or "请假条" in t or "作者的话" in t:
        return True
    return False


def split_raw_text_to_chapters(text: str, *, max_chapters: int | None = None) -> list[tuple[str, str]]:
    """Split a raw single-file novel into (heading, body) pairs."""
    matches: list[re.Match[str]] = []
    limit = (max_chapters + 8) if max_chapters is not None else None
    for m in _CHAPTER_LINE_RE.finditer(text):
        matches.append(m)
        if limit is not None and len(matches) >= limit:
            break
    if len(matches) < 2:
        return []
    out: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        # Skip volume headers like 第一卷 when followed shortly by 第一章
        unit = m.group(2)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        heading = m.group(0).strip()
        body = text[m.end() : end].strip()
        if unit in ("卷", "部", "集") and len(body) < 400:
            continue
        out.append((heading, body))
        if max_chapters is not None and len(out) >= max_chapters:
            break
    return out


def split_paragraphs(chapter_text: str) -> list[str]:
    """Split unmodified chapter text into clean non-empty paragraphs."""
    return [ln.strip() for ln in chapter_text.splitlines() if ln.strip()]


@dataclass(frozen=True)
class CleanedChapter:
    """One cleaned chapter retained in memory during scanning/streaming (never persisted to disk)."""

    source_index: int
    title: str
    chapter_num: int | None
    body: str
    sha256: str


@dataclass(frozen=True)
class CleanedBookResult:
    eligible: bool
    reject_reason: str
    track: str  # "opening" | "mid_book" | "protection" | ""
    first_chapter_num: int | None
    fffd_rate: float
    selected_chapters: tuple[CleanedChapter, ...] = ()


def clean_and_extract_chapters(
    raw_input: str | Sequence[tuple[str, str]],
    *,
    source: str,
    raw_title: str,
    encoding: str = "utf-8",
    is_protection: bool = False,
    window_size: int = REQUIRED_CONSECUTIVE_CHAPTERS,
) -> CleanedBookResult:
    """Apply #113/#118 cleaning redlines and extract a clean 10-chapter window in RAM."""
    if encoding == "corrupt":
        return CleanedBookResult(False, "corrupt_encoding", "", None, 1.0)

    if isinstance(raw_input, str):
        rate = fffd_ratio(raw_input)
        if rate > MAX_FFFD_RATIO:
            return CleanedBookResult(False, f"fffd_ratio={rate:.4f}>0.001", "", None, rate)
        raw_chapters = split_raw_text_to_chapters(raw_input, max_chapters=window_size + 25)
        if not raw_chapters and is_protection:
            # Protection literary works (e.g. Republican-era novellas) may lack 第X章 headings
            if not is_modern_vernacular(raw_input):
                return CleanedBookResult(False, "non_vernacular", "", None, rate)
            paras = split_paragraphs(raw_input)
            chunks: list[tuple[str, str]] = []
            buf: list[str] = []
            buf_len = 0
            for p in paras:
                buf.append(p)
                buf_len += len(p)
                if buf_len >= 2500:
                    chunks.append((f"节选{len(chunks) + 1}", "\n".join(buf)))
                    buf, buf_len = [], 0
            if buf and buf_len >= MIN_CHAPTER_CHARS:
                chunks.append((f"节选{len(chunks) + 1}", "\n".join(buf)))
            if sum(len(b) for _, b in chunks) < 8000 or len(chunks) < 3:
                return CleanedBookResult(False, "protection_too_short", "", None, rate)
            selected = tuple(
                CleanedChapter(
                    source_index=idx,
                    title=t,
                    chapter_num=idx + 1,
                    body=b,
                    sha256=hashlib.sha256(b.encode("utf-8")).hexdigest(),
                )
                for idx, (t, b) in enumerate(chunks[:window_size])
            )
            return CleanedBookResult(True, "", "protection", 1, rate, selected)
    else:
        combined_len = sum(len(b) for _, b in raw_input)
        combined_fffd = sum(b.count("\ufffd") for _, b in raw_input)
        rate = (combined_fffd / combined_len) if combined_len > 0 else 1.0
        if rate > MAX_FFFD_RATIO:
            return CleanedBookResult(False, f"fffd_ratio={rate:.4f}>0.001", "", None, rate)
        raw_chapters = list(raw_input)

    if not raw_chapters:
        return CleanedBookResult(False, "no_chapters_detected", "", None, rate)

    cleaned: list[CleanedChapter] = []
    for src_idx, (title, body) in enumerate(raw_chapters):
        t = (title or "").strip()
        b = (body or "").strip()
        # Some structured sources (e.g. webnovelbench) embed chapter heading on line 0 of body
        if not t and b:
            first_line = b.splitlines()[0].strip()
            if _CHAPTER_LINE_RE.match(first_line) or _FRONT_MATTER_HEADING_RE.match(first_line):
                t = first_line
                b = "\n".join(b.splitlines()[1:]).strip()
        if _is_front_matter_title(t):
            continue
        if len(b) < MIN_CHAPTER_CHARS:
            continue
        if fffd_ratio(b) > MAX_FFFD_RATIO:
            continue
        ch_num = _parse_chapter_num_from_title(t)
        cleaned.append(
            CleanedChapter(
                source_index=src_idx,
                title=t,
                chapter_num=ch_num,
                body=b,
                sha256=hashlib.sha256(b.encode("utf-8")).hexdigest(),
            )
        )
        if len(cleaned) >= window_size + 3:
            break

    if is_protection:
        if len(cleaned) < 3:
            return CleanedBookResult(False, "protection_lt3_chapters", "", None, rate)
        win = cleaned[:window_size]
        sample_text = "\n".join(c.body for c in win[:5])
        if not is_modern_vernacular(sample_text):
            return CleanedBookResult(False, "non_vernacular", "", None, rate)
        return CleanedBookResult(True, "", "protection", win[0].chapter_num, rate, tuple(win))

    if len(cleaned) < window_size:
        return CleanedBookResult(False, f"chapters_lt_{window_size}({len(cleaned)})", "", None, rate)

    # Strip any leading unnumbered prologue-like chapters before chapter 1 if chapter 1 appears within first 3 items
    start_idx = 0
    for probe in range(min(3, len(cleaned) - window_size + 1)):
        if cleaned[probe].chapter_num == 1:
            start_idx = probe
            break

    win = cleaned[start_idx : start_idx + window_size]
    sample_text = "\n".join(c.body for c in win[:4])
    if not is_modern_vernacular(sample_text):
        return CleanedBookResult(False, "non_vernacular", "", None, rate)

    lens = [len(c.body) for c in win]
    med = statistics.median(lens)
    if not (WEBNOVEL_CHAPTER_MEDIAN_MIN <= med <= WEBNOVEL_CHAPTER_MEDIAN_MAX):
        return CleanedBookResult(False, f"median_chars_out_of_range({med:.0f})", "", None, rate)
    in_soft = sum(1 for ln in lens if WEBNOVEL_CHAPTER_SOFT_MIN <= ln <= WEBNOVEL_CHAPTER_SOFT_MAX)
    if in_soft < WEBNOVEL_MAJORITY_MIN_COUNT:
        return CleanedBookResult(False, f"too_many_outlier_chapters({in_soft}/{window_size})", "", None, rate)

    # Classify opening vs mid_book
    first_num = win[0].chapter_num
    is_opening = False
    if first_num == 1:
        # Confirm chapters advance sensibly without giant numbering corruption
        nums = [c.chapter_num for c in win if c.chapter_num is not None]
        if len(nums) >= 6 and max(nums) <= 25 and nums[-1] >= nums[0]:
            is_opening = True
        elif len(nums) < 6:
            is_opening = True
    track = "opening" if is_opening else "mid_book"
    return CleanedBookResult(True, "", track, first_num, rate, tuple(win))


# --- Non-prose fingerprints: Winnowing, MinHash, and Proper Nouns ---


def _normalize_for_shingles(text: str) -> str:
    return "".join(_SHINGLE_KEEP_RE.findall(text)).lower()


_MASK64 = (1 << 64) - 1
_ROLL_BASE = 1315423911


def _splitmix64(x: int) -> int:
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _rolling_kgram_hashes(norm: str, k: int) -> list[int]:
    """O(n) exact position-independent 64-bit k-gram hashes with zero substring allocations."""
    n = len(norm)
    if n < k:
        return []
    ords = [ord(c) for c in norm]
    base_k = pow(_ROLL_BASE, k, 1 << 64)
    h = 0
    for j in range(k):
        h = (h * _ROLL_BASE + ords[j]) & _MASK64
    out = [_splitmix64(h)]
    for i in range(k, n):
        h = (h * _ROLL_BASE + ords[i] - ords[i - k] * base_k) & _MASK64
        out.append(_splitmix64(h))
    return out


def winnow_shingle_hashes(
    text: str,
    *,
    k: int = WINNOW_K,
    w: int = WINNOW_W,
) -> list[str]:
    """Compute sorted deduplicated 64-bit hex winnowed fingerprints.

    Guarantees that any contiguous span of >= (k + w - 1) normalized characters shared between
    two texts produces at least one identical hash, while storing zero raw prose.
    """
    norm = _normalize_for_shingles(text)
    if len(norm) < k:
        return []
    hashes = _rolling_kgram_hashes(norm, k)
    if len(hashes) < w:
        return [f"{min(hashes):016x}"]

    # O(n) sliding-window minimum via monotonic deque
    dq: deque[tuple[int, int]] = deque()
    selected: set[int] = set()
    for idx, val in enumerate(hashes):
        while dq and dq[-1][0] >= val:
            dq.pop()
        dq.append((val, idx))
        if dq[0][1] <= idx - w:
            dq.popleft()
        if idx >= w - 1:
            selected.add(dq[0][0])
    return sorted(f"{h:016x}" for h in selected)


def minhash_signature(text: str, *, k: int = 16, stride: int = 8, max_norm_chars: int = 6000) -> list[int]:
    """Compute a 64-perm deterministic MinHash signature over normalized character k-shingles."""
    norm = _normalize_for_shingles(text)
    if len(norm) < k:
        return [0] * MINHASH_NUM_PERMS
    if len(norm) > max_norm_chars:
        # Sample 3 evenly spaced spans (head, mid, tail) so partial-overlap editions match
        chunk = max_norm_chars // 3
        mid = (len(norm) - chunk) // 2
        norm = norm[:chunk] + norm[mid : mid + chunk] + norm[-chunk:]
    raw_hashes = _rolling_kgram_hashes(norm, k)
    shingle_hashes = list({raw_hashes[i] % _MERSENNE_PRIME for i in range(0, len(raw_hashes), stride)})
    if not shingle_hashes:
        return [0] * MINHASH_NUM_PERMS
    return [min((a * h + b) % _MERSENNE_PRIME for h in shingle_hashes) for a, b in _MINHASH_COEFFS]


def minhash_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / len(sig_a)


_COMMON_SURNAMES = (
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章"
    "云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳酆鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常"
    "乐于时傅皮卞齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞"
    "熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍"
    "虞万支柯昝管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚程嵇邢滑裴陆荣翁"
    "荀羊於惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓牧隗山谷车侯宓蓬全郗班仰秋仲伊宫"
    "宁仇栾暴甘钭厉戎祖武符刘景詹束龙叶幸司韶郜黎蓟薄印宿白怀蒲邰从鄂索咸籍赖卓蔺屠蒙"
    "池乔阴郁胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍却璩桑桂濮牛寿通边扈燕冀郏浦尚农"
    "温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东"
    "欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾毋沙乜养鞠须丰巢关蒯相查后荆红"
    "游竺权逯盖益桓公上官欧阳夏侯诸葛闻人东方赫连皇甫尉迟公羊澹台公冶宗政濮阳淳于单于"
    "太叔申屠公孙仲孙轩辕令狐钟离宇文长孙慕容鲜于闾丘司徒司空亓官司寇呼延百里东郭南门"
)
_SURNAME_SET = frozenset(_COMMON_SURNAMES)
_NAME_CONTEXT_RE = re.compile(
    r"([\u4e00-\u9fff]{2,3})(?:说道|笑道|问道|冷笑|皱眉|点头|摇头|叹道|低声|转身|看向|看着|抬手|伸手|走上前|开口|沉声|一愣|心中)"
)
_PROPER_NOUN_STOPWORDS = frozenset(
    {
        "自己", "他们", "她们", "我们", "你们", "大家", "众人", "此时", "此刻", "这时", "那时",
        "忽然", "突然", "连忙", "赶紧", "微微", "轻轻", "慢慢", "缓缓", "默默", "悄悄", "立刻",
        "马上", "直接", "随后", "然后", "接着", "同时", "于是", "不过", "但是", "可是", "因为",
        "所以", "虽然", "如果", "只是", "还是", "已经", "没有", "不是", "就是", "可以", "应该",
        "知道", "看到", "听到", "想到", "觉得", "发现", "感觉", "心中", "心里", "眼中", "脸上",
        "手中", "手里", "身上", "脚下", "耳边", "眼前", "身边", "身后", "面前", "对面", "旁边",
        "对方", "两人", "二人", "三人", "几人", "有人", "无人", "一人", "那个", "这个", "什么",
        "怎么", "为何", "哪里", "这里", "那里", "一声", "一句", "一眼", "一下", "一边", "一面",
        "一个", "一次", "一片", "一阵", "男子", "女子", "少年", "少女", "青年", "老者", "老人",
        "中年", "黑衣", "白衣", "掌柜", "小二", "护卫", "侍卫", "弟子", "长老", "师兄", "师姐",
        "师父", "师尊", "大人", "公子", "小姐", "夫人", "老爷", "少爷", "姑娘", "前辈", "晚辈",
    }
)


def extract_proper_nouns(text: str, *, min_freq: int = 3, limit: int = 30) -> list[str]:
    """Extract recurring likely character/entity proper nouns without retaining prose."""
    counts: Counter[str] = Counter()
    for m in _NAME_CONTEXT_RE.finditer(text):
        cand = m.group(1)
        if cand in _PROPER_NOUN_STOPWORDS:
            continue
        if cand[0] in _SURNAME_SET:
            counts[cand] += 1
    return [name for name, cnt in counts.most_common(limit) if cnt >= min_freq]


# --- Book-cluster split & quota assignment ---


@dataclass
class BookCandidate:
    """Non-prose book descriptor produced by streaming NAS scan."""

    book_id: str
    source: str
    shard: str
    raw_title: str
    norm_title: str
    track: str  # "opening" | "mid_book" | "protection"
    first_chapter_num: int | None
    chapter_indices: list[int]
    chapter_char_counts: list[int]
    chapter_sha256s: list[str]
    fffd_ratio: float
    encoding: str
    nsfw_source: bool
    minhash: list[int] = field(default_factory=list)
    winnow_hashes: list[str] = field(default_factory=list)
    proper_nouns: list[str] = field(default_factory=list)
    locator: dict[str, Any] = field(default_factory=dict)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _cluster_candidates(candidates: Sequence[BookCandidate]) -> tuple[list[list[int]], dict[str, int]]:
    n = len(candidates)
    uf = _UnionFind(n)
    title_merges = 0
    sha_merges = 0
    shingle_merges = 0

    # 1. Exact normalized title match (len >= 2)
    by_title: dict[str, int] = {}
    for i, c in enumerate(candidates):
        if len(c.norm_title) >= 2:
            if c.norm_title in by_title:
                if uf.find(i) != uf.find(by_title[c.norm_title]):
                    uf.union(i, by_title[c.norm_title])
                    title_merges += 1
            else:
                by_title[c.norm_title] = i

    # 2. Exact chapter SHA-256 match
    by_sha: dict[str, int] = {}
    for i, c in enumerate(candidates):
        for sha in c.chapter_sha256s:
            if not sha:
                continue
            if sha in by_sha:
                if uf.find(i) != uf.find(by_sha[sha]):
                    uf.union(i, by_sha[sha])
                    sha_merges += 1
            else:
                by_sha[sha] = i

    # 3. LSH banded MinHash candidate pairs + exact MinHash Jaccard check
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for i, c in enumerate(candidates):
        if len(c.minhash) != MINHASH_NUM_PERMS:
            continue
        for band in range(MINHASH_BANDS):
            start = band * MINHASH_ROWS_PER_BAND
            key = (band, tuple(c.minhash[start : start + MINHASH_ROWS_PER_BAND]))
            buckets.setdefault(key, []).append(i)

    checked_pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2 or len(members) > 64:
            continue
        for idx_a in range(len(members)):
            a = members[idx_a]
            for idx_b in range(idx_a + 1, len(members)):
                b = members[idx_b]
                if uf.find(a) == uf.find(b):
                    continue
                pair = (a, b) if a < b else (b, a)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                if minhash_jaccard(candidates[a].minhash, candidates[b].minhash) >= MINHASH_JACCARD_THRESHOLD:
                    uf.union(a, b)
                    shingle_merges += 1

    grouped: dict[int, list[int]] = {}
    for i in range(n):
        grouped.setdefault(uf.find(i), []).append(i)
    clusters = [grouped[k] for k in sorted(grouped)]
    stats = {
        "input_books": n,
        "unique_clusters": len(clusters),
        "clusters_merged": n - len(clusters),
        "merged_by_title": title_merges,
        "merged_by_sha256": sha_merges,
        "merged_by_minhash": shingle_merges,
    }
    return clusters, stats


def _pick_cluster_representative(candidates: Sequence[BookCandidate], member_indices: Sequence[int]) -> BookCandidate:
    """Deterministically pick canonical representative for a book cluster."""
    def sort_key(idx: int) -> tuple:
        c = candidates[idx]
        med = statistics.median(c.chapter_char_counts) if c.chapter_char_counts else 0
        # Prefer opening over mid_book, lower fffd_ratio, median closest to 3000, deterministic book_id
        return (
            0 if c.track == "opening" else 1,
            round(c.fffd_ratio, 6),
            abs(med - 3000),
            c.book_id,
        )

    best_idx = min(member_indices, key=sort_key)
    return candidates[best_idx]


def _serialize_cluster_entry(
    cluster_id: str,
    rep: BookCandidate,
    members: Sequence[BookCandidate],
    split_name: str,
) -> dict[str, Any]:
    aliases = [
        {
            "book_id": m.book_id,
            "source": m.source,
            "norm_title": m.norm_title,
        }
        for m in sorted(members, key=lambda x: x.book_id)
        if m.book_id != rep.book_id
    ]
    return {
        "cluster_id": cluster_id,
        "split": split_name,
        "book_id": rep.book_id,
        "source": rep.source,
        "shard": rep.shard,
        "norm_title": rep.norm_title,
        "track": rep.track,
        "first_chapter_num": rep.first_chapter_num,
        "chapter_indices": list(rep.chapter_indices),
        "chapter_char_counts": list(rep.chapter_char_counts),
        "chapter_sha256s": list(rep.chapter_sha256s),
        "fffd_ratio": round(rep.fffd_ratio, 6),
        "encoding": rep.encoding,
        "nsfw_source": bool(rep.nsfw_source),
        "locator": dict(rep.locator),
        "duplicate_aliases": aliases,
    }


def _select_balanced_with_cap(
    pool_by_source: dict[str, list[tuple[str, BookCandidate, list[BookCandidate]]]],
    *,
    count: int,
    max_per_source: int,
    existing_source_counts: dict[str, int] | None = None,
) -> list[tuple[str, BookCandidate, list[BookCandidate]]]:
    """Round-robin balanced selection across sources respecting per-source cap."""
    selected: list[tuple[str, BookCandidate, list[BookCandidate]]] = []
    counts = dict(existing_source_counts or {})
    sources = sorted(pool_by_source.keys())

    while len(selected) < count:
        progressed = False
        # Order sources by current count ascending, then remaining supply descending for balanced spread
        ordered = sorted(
            sources,
            key=lambda s: (counts.get(s, 0), -len(pool_by_source[s]), s),
        )
        for src in ordered:
            if len(selected) >= count:
                break
            if counts.get(src, 0) >= max_per_source:
                continue
            if not pool_by_source[src]:
                continue
            selected.append(pool_by_source[src].pop(0))
            counts[src] = counts.get(src, 0) + 1
            progressed = True
        if not progressed:
            avail = {s: len(v) for s, v in pool_by_source.items()}
            raise ValueError(
                f"unable to satisfy quota={count} with max_per_source={max_per_source}; "
                f"selected={len(selected)}, counts={counts}, remaining={avail}"
            )
    return selected


def cluster_and_split_books(
    webnovel_candidates: Sequence[BookCandidate],
    protection_candidates: Sequence[BookCandidate],
    *,
    seed: int = 20261217,
    webnovel_quotas: Mapping[str, Mapping[str, int]] = DEFAULT_WEBNOVEL_QUOTAS,
    protection_quotas: Mapping[str, int] = DEFAULT_PROTECTION_QUOTAS,
    max_source_share: float = 0.25,
    source_files: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deduplicate across sources by Book-cluster split and freeze disjoint corpus_manifest_v1."""
    # Sort inputs deterministically before clustering so cluster IDs are order-independent
    web_sorted = sorted(webnovel_candidates, key=lambda c: (c.source, c.book_id))
    prot_sorted = sorted(protection_candidates, key=lambda c: (c.source, c.book_id))

    web_clusters_idx, web_dedup = _cluster_candidates(web_sorted)
    web_clusters: list[tuple[str, BookCandidate, list[BookCandidate]]] = []
    web_titles: set[str] = set()
    web_shas: set[str] = set()

    for idx, mem_idxs in enumerate(web_clusters_idx):
        members = [web_sorted[i] for i in mem_idxs]
        rep = _pick_cluster_representative(web_sorted, mem_idxs)
        cid = f"web_cl_{idx:05d}"
        web_clusters.append((cid, rep, members))
        for m in members:
            if len(m.norm_title) >= 2:
                web_titles.add(m.norm_title)
            web_shas.update(s for s in m.chapter_sha256s if s)

    # Deduplicate protection stream and drop any book overlapping webnovel pool
    prot_clusters_idx, prot_dedup = _cluster_candidates(prot_sorted)
    prot_clusters: list[tuple[str, BookCandidate, list[BookCandidate]]] = []
    prot_overlap_dropped = 0
    for idx, mem_idxs in enumerate(prot_clusters_idx):
        members = [prot_sorted[i] for i in mem_idxs]
        if any(
            (len(m.norm_title) >= 2 and m.norm_title in web_titles)
            or any(s in web_shas for s in m.chapter_sha256s)
            for m in members
        ):
            prot_overlap_dropped += 1
            continue
        rep = _pick_cluster_representative(prot_sorted, mem_idxs)
        prot_clusters.append((f"prot_cl_{idx:05d}", rep, members))

    rng = random.Random(seed)

    # Bucket webnovel clusters by track & source, shuffled deterministically
    opening_by_src: dict[str, list[tuple[str, BookCandidate, list[BookCandidate]]]] = {}
    mid_by_src: dict[str, list[tuple[str, BookCandidate, list[BookCandidate]]]] = {}
    for entry in web_clusters:
        rep = entry[1]
        if rep.track == "opening":
            opening_by_src.setdefault(rep.source, []).append(entry)
        elif rep.track == "mid_book":
            mid_by_src.setdefault(rep.source, []).append(entry)

    for bucket in (opening_by_src, mid_by_src):
        for src in sorted(bucket):
            rng.shuffle(bucket[src])

    splits: dict[str, list[dict[str, Any]]] = {}

    # Fill strict-opening evaluation splits first, then train (opening + mid_book)
    for split_name in ("blind_holdout", "dev_holdout", "val", "train"):
        q = webnovel_quotas[split_name]
        total = int(q["total"])
        n_open = int(q["opening"])
        n_mid = int(q["mid_book"])
        if n_open + n_mid != total:
            raise ValueError(f"split {split_name}: opening({n_open}) + mid_book({n_mid}) != total({total})")
        cap = int(total * max_source_share)

        chosen_open = _select_balanced_with_cap(opening_by_src, count=n_open, max_per_source=cap)
        src_counts: dict[str, int] = Counter(rep.source for _, rep, _ in chosen_open)
        chosen_mid: list[tuple[str, BookCandidate, list[BookCandidate]]] = []
        if n_mid > 0:
            chosen_mid = _select_balanced_with_cap(
                mid_by_src,
                count=n_mid,
                max_per_source=cap,
                existing_source_counts=src_counts,
            )

        rows = [
            _serialize_cluster_entry(cid, rep, mems, split_name)
            for cid, rep, mems in (chosen_open + chosen_mid)
        ]
        rows.sort(key=lambda r: (r["track"], r["source"], r["book_id"]))
        splits[split_name] = rows

    # Protection stream balanced across qhchina and shjwudp
    prot_by_src: dict[str, list[tuple[str, BookCandidate, list[BookCandidate]]]] = {}
    for entry in prot_clusters:
        prot_by_src.setdefault(entry[1].source, []).append(entry)
    for src in sorted(prot_by_src):
        rng.shuffle(prot_by_src[src])

    for prot_split in ("prot_holdout", "prot_fit"):
        q_total = int(protection_quotas[prot_split])
        # Balance across protection sources (cap = ceil(0.65 * total) so both qhchina & shjwudp contribute)
        prot_cap = max(q_total, 1) if len(prot_by_src) <= 1 else int(q_total * 0.65)
        chosen_prot = _select_balanced_with_cap(prot_by_src, count=q_total, max_per_source=prot_cap)
        rows = [
            _serialize_cluster_entry(cid, rep, mems, prot_split)
            for cid, rep, mems in chosen_prot
        ]
        rows.sort(key=lambda r: (r["source"], r["book_id"]))
        splits[prot_split] = rows

    split_summary = {}
    for sp, rows in splits.items():
        split_summary[sp] = {
            "total": len(rows),
            "by_source": dict(sorted(Counter(r["source"] for r in rows).items())),
            "by_track": dict(sorted(Counter(r["track"] for r in rows).items())),
            "nsfw_source_books": sum(1 for r in rows if r["nsfw_source"]),
        }

    return {
        "version": "corpus_manifest_v1",
        "seed": seed,
        "max_source_share": max_source_share,
        "source_files": dict(source_files or {}),
        "dedup_stats": {
            "webnovel_input_books": web_dedup["input_books"],
            "webnovel_unique_clusters": web_dedup["unique_clusters"],
            "webnovel_clusters_merged": web_dedup["clusters_merged"],
            "webnovel_merged_by_title": web_dedup["merged_by_title"],
            "webnovel_merged_by_sha256": web_dedup["merged_by_sha256"],
            "webnovel_merged_by_minhash": web_dedup["merged_by_minhash"],
            "protection_input_books": prot_dedup["input_books"],
            "protection_unique_clusters": len(prot_clusters),
            "protection_clusters_merged": prot_dedup["clusters_merged"],
            "protection_overlap_with_webnovel_dropped": prot_overlap_dropped,
        },
        "split_summary": split_summary,
        "splits": splits,
    }


# --- Inputs fingerprint (aligned with crates/omni-rsi/src/dual_loop/admission.rs) ---

_QUICK_HASH_WINDOW = 1024 * 1024


def fast_file_fingerprint(path: Path) -> str:
    """Fast deterministic file digest matching omni-rsi: full bytes <= 2 MiB, else len||head||tail."""
    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(size.to_bytes(8, "little"))
    with path.open("rb") as fh:
        if size <= _QUICK_HASH_WINDOW * 2:
            h.update(fh.read())
        else:
            h.update(fh.read(_QUICK_HASH_WINDOW))
            fh.seek(-_QUICK_HASH_WINDOW, 2)
            h.update(fh.read(_QUICK_HASH_WINDOW))
    return h.hexdigest()


def compute_inputs_fingerprint(
    model_dir: Path,
    manifest: Mapping[str, Any],
    *,
    extra_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute canonical Inputs fingerprint binding base model files and frozen corpus_manifest_v1."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"base model directory not found: {model_dir}")
    base_parts: dict[str, str] = {}
    for fname in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "model.safetensors",
    ):
        p = model_dir / fname
        if p.is_file():
            base_parts[fname] = fast_file_fingerprint(p)
    if "model.safetensors" not in base_parts:
        for shard in sorted(model_dir.glob("model-*.safetensors")):
            if shard.is_file():
                base_parts[shard.name] = fast_file_fingerprint(shard)
    if not base_parts:
        raise FileNotFoundError(f"no expected base checkpoint files found in {model_dir}")
    base_model_digest = hashlib.sha256(
        json.dumps(base_parts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    canonical_manifest = {
        "version": manifest.get("version"),
        "seed": manifest.get("seed"),
        "max_source_share": manifest.get("max_source_share"),
        "source_files": manifest.get("source_files", {}),
        "splits": {
            sp: [
                {
                    "cluster_id": r["cluster_id"],
                    "book_id": r["book_id"],
                    "source": r["source"],
                    "track": r["track"],
                    "chapter_sha256s": r["chapter_sha256s"],
                }
                for r in rows
            ]
            for sp, rows in sorted(manifest.get("splits", {}).items())
        },
    }
    dataset_manifest_digest = hashlib.sha256(
        json.dumps(canonical_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    config_digest = hashlib.sha256(
        json.dumps(extra_config or {}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    combined = {
        "base": base_model_digest,
        "dataset": dataset_manifest_digest,
        "config": config_digest,
    }
    digest = hashlib.sha256(
        json.dumps(combined, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "digest": digest,
        "base_model_digest": base_model_digest,
        "dataset_manifest_digest": dataset_manifest_digest,
        "config_digest": config_digest,
        "base_model_files": sorted(base_parts.keys()),
    }
