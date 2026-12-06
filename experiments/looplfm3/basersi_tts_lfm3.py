"""BaseRSI (ReGap + ReKey) for LoopLFM3-Omni TTS on Local Apple Silicon MPS / CUDA.

Extends BaseRSI (arXiv:2611.24578) to Text-to-Speech (`LFM3-Omni-2B` + `LoopLFM3 v2_stage1`, `T=2`):
  1. Compositional trilingual (EN / ZH / JA) Semiotic Text-Normalization (TN) TTS benchmark
     with strictly disjoint `fit` / `val` / `test` splits plus an unrouted Plain-Text TTS
     retention split (zero overlap in templates, entities, or numeric values).
  2. Closed-loop evaluation using frozen `LFM3-Omni` self-listening ASR (LiquidCodec 24 kHz ->
     16 kHz -> ASR) with canonical spoken-form WER/CER, raw WER/CER, numeric-slot exact match,
     and paired one-sided sign-flip + Holm-Bonferroni gating.
  3. Three head-to-head training-free BaseRSI internalization architectures:
       - Track 1 (`depth_decoder`): 3-layer `Lfm3OmniDepthDecoder` (`use_sandwich_norm=False`)
         sequential **IN-PLACE** SwiGLU neuron rewrite (`feed_forward.{w1, w3, w2}` — zero hooks,
         zero extra FLOPs), line-searched directly on exact 3-pass MaskGIT 12-codebook KL.
       - Track 2 (`lm_rekey`): 36-step unrolled `LoopLFM3 (T=2)` backbone `ReGap` + multi-round
         `ReKey` (`prelude_coda` and `unrolled_all`, post-`post_ffn_norm`), measuring exact
         12-codebook KL elimination, `site eta` (non-full-attn mixer fraction on 12-codebook KL),
         and held-out 12-codebook KL line search with plain-TTS drift guard.
       - Track 3 (`joint`): `LoopLFM3 LM ReKey` + residual `DepthDecoder` In-Place SwiGLU `ReKey`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from basersi_lfm3 import (
    LoopLfm3BaseRsiLab,
    ReKeyBank,
    _clear_device_cache,
    corpus_err_rate,
    fit_rekey_bank,
    holm_adjust,
    paired_sign_flip_p,
    row_in_fold,
)
from eval_official_benchmarks import asr_units_and_edits
from loop_lfm3 import LoopedLfm3Cache


# ---------------------------------------------------------------------------
# Deterministic spoken-number converters & canonical TTS evaluation normalizer
# ---------------------------------------------------------------------------

_EN_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_EN_MONTHS = [
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
_EN_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth",
    7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth",
    13: "thirteenth", 14: "fourteenth", 15: "fifteenth", 16: "sixteenth",
    17: "seventeenth", 18: "eighteenth", 19: "nineteenth", 20: "twentieth",
    21: "twenty-first", 22: "twenty-second", 23: "twenty-third", 24: "twenty-fourth",
    25: "twenty-fifth", 26: "twenty-sixth", 27: "twenty-seventh", 28: "twenty-eighth",
    29: "twenty-ninth", 30: "thirtieth", 31: "thirty-first",
}
_ZH_DIG = "零一二三四五六七八九"
_JA_DIG = "零一二三四五六七八九"


def int_to_en(n: int) -> str:
    if n < 0:
        return "minus " + int_to_en(-n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _EN_TENS[t] if r == 0 else f"{_EN_TENS[t]} {_EN_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_EN_ONES[h]} hundred" if r == 0 else f"{_EN_ONES[h]} hundred {int_to_en(r)}"
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return f"{int_to_en(th)} thousand" if r == 0 else f"{int_to_en(th)} thousand {int_to_en(r)}"
    return " ".join(_EN_ONES[int(c)] for c in str(n))


def dec_to_en(s: str) -> str:
    s = s.replace(",", "").strip()
    neg = s.startswith("-")
    pos = s.startswith("+")
    if neg or pos:
        s = s[1:]
    prefix = "minus " if neg else ("plus " if pos else "")
    if "." in s:
        a, b = s.split(".", 1)
        b_words = " ".join(_EN_ONES[int(c)] for c in b if c.isdigit())
        return f"{prefix}{int_to_en(int(a or '0'))} point {b_words}".strip()
    return f"{prefix}{int_to_en(int(s or '0'))}".strip()


def year_to_en(y: int) -> str:
    if 2000 <= y <= 2009:
        return f"two thousand {int_to_en(y - 2000)}" if y > 2000 else "two thousand"
    if 2010 <= y <= 2099:
        return f"twenty {int_to_en(y - 2000)}"
    return int_to_en(y)


def int_to_zh(n: int) -> str:
    if n < 0:
        return "负" + int_to_zh(-n)
    if n == 0:
        return "零"
    if n < 10:
        return _ZH_DIG[n]
    if n < 20:
        return "十" if n == 10 else "十" + _ZH_DIG[n - 10]
    if n < 100:
        t, r = divmod(n, 10)
        return _ZH_DIG[t] + "十" + (_ZH_DIG[r] if r else "")
    if n < 1000:
        h, r = divmod(n, 100)
        if r == 0:
            return _ZH_DIG[h] + "百"
        if r < 10:
            return _ZH_DIG[h] + "百零" + _ZH_DIG[r]
        if r < 20:
            return _ZH_DIG[h] + "百一十" + (_ZH_DIG[r - 10] if r > 10 else "")
        return _ZH_DIG[h] + "百" + int_to_zh(r)
    if n < 10000:
        th, r = divmod(n, 1000)
        if r == 0:
            return _ZH_DIG[th] + "千"
        if r < 100:
            return _ZH_DIG[th] + "千零" + int_to_zh(r)
        return _ZH_DIG[th] + "千" + int_to_zh(r)
    w, r = divmod(n, 10000)
    if r == 0:
        return int_to_zh(w) + "万"
    if r < 1000:
        return int_to_zh(w) + "万零" + int_to_zh(r)
    return int_to_zh(w) + "万" + int_to_zh(r)


def dec_to_zh(s: str, *, neg_word: str = "负") -> str:
    s = s.replace(",", "").strip()
    neg = s.startswith("-")
    pos = s.startswith("+")
    if neg or pos:
        s = s[1:]
    pref = neg_word if neg else ("正" if pos else "")
    if "." in s:
        a, b = s.split(".", 1)
        b_clean = b.rstrip("0") or "0"
        return pref + int_to_zh(int(a or "0")) + "点" + "".join(_ZH_DIG[int(c)] for c in b_clean if c.isdigit())
    return pref + int_to_zh(int(s or "0"))


def int_to_ja(n: int) -> str:
    """Natural Japanese kanji numeral for TTS spoken form (cleanly spoken by LFM3-Omni)."""
    if n == 0:
        return "ゼロ"
    if n < 0:
        return "マイナス" + int_to_ja(-n)
    parts: List[str] = []
    if n >= 10000:
        w, n = divmod(n, 10000)
        parts.append((int_to_ja(w) if w > 1 else "一") + "万")
    if n >= 1000:
        th, n = divmod(n, 1000)
        parts.append((_JA_DIG[th] if th > 1 else "") + "千")
    if n >= 100:
        h, n = divmod(n, 100)
        parts.append((_JA_DIG[h] if h > 1 else "") + "百")
    if n >= 10:
        t, n = divmod(n, 10)
        parts.append((_JA_DIG[t] if t > 1 else "") + "十")
    if n > 0:
        parts.append(_JA_DIG[n])
    return "".join(parts)


def dec_to_ja(s: str) -> str:
    s = s.replace(",", "").strip()
    neg = s.startswith("-")
    pos = s.startswith("+")
    if neg or pos:
        s = s[1:]
    pref = "マイナス" if neg else ("プラス" if pos else "")
    if "." in s:
        a, b = s.split(".", 1)
        b_clean = b.rstrip("0") or "0"
        return pref + int_to_ja(int(a or "0")) + "点" + "".join(_JA_DIG[int(c)] for c in b_clean if c.isdigit())
    return pref + int_to_ja(int(s or "0"))


def _kanji_num_to_int(tok: str) -> Optional[int]:
    """Parse a Japanese/Chinese kanji integer like '千五百' or '六十五' into an int."""
    if not tok:
        return None
    dmap = {"〇": 0, "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    umap = {"十": 10, "百": 100, "千": 1000}
    if all(c in dmap for c in tok):
        val = 0
        for c in tok:
            val = val * 10 + dmap[c]
        return val
    total = 0
    sec = 0
    num = 0
    has_any = False
    for c in tok:
        if c in dmap:
            num = dmap[c]
            has_any = True
        elif c in umap:
            u = umap[c]
            sec += (num if num != 0 else 1) * u
            num = 0
            has_any = True
        elif c == "万":
            sec += num
            total += (sec if sec != 0 else 1) * 10000
            sec = 0
            num = 0
            has_any = True
        else:
            return None
    return (total + sec + num) if has_any else None


def canonicalize_tts_text(text: str, lang: str) -> str:
    """Canonicalize both reference text and LFM3-Omni self-listening ASR hypothesis to a single comparable form.

    Resolves legitimate ASR ITN formatting differences (e.g., '$28.50' == 'twenty-eight dollars and fifty cents',
    'マイナス3.5度' == 'マイナス三点五度', '65%' == '六十五パーセント') without masking pronunciation errors.
    """
    s = unicodedata.normalize("NFKC", text).strip()

    if lang == "en":
        s = s.replace("°C", " degrees celsius ").replace("℃", " degrees celsius ")
        s = s.replace("°F", " degrees fahrenheit ")
        # Currency: $1,250.50 -> spoken dollars and cents
        def _repl_usd(m: re.Match[str]) -> str:
            whole = int(m.group(1).replace(",", ""))
            cents_s = m.group(2)
            out = f"{int_to_en(whole)} {'dollar' if whole == 1 else 'dollars'}"
            if cents_s and int(cents_s) > 0:
                c = int(cents_s)
                out += f" and {int_to_en(c)} {'cent' if c == 1 else 'cents'}"
            return f" {out} "

        s = re.sub(r"\$(\d[\d,]*)(?:\.(\d{2}))?", _repl_usd, s)
        # Signed / unsigned percentages
        s = re.sub(
            r"([+-]?\d[\d,]*(?:\.\d+)?)\s*%",
            lambda m: f" {dec_to_en(m.group(1))} percent ",
            s,
        )
        # ISO date YYYY-MM-DD
        def _repl_iso(m: re.Match[str]) -> str:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            m_name = _EN_MONTHS[mo] if 1 <= mo <= 12 else str(mo)
            d_name = _EN_ORDINALS.get(d, int_to_en(d))
            return f" {m_name} {d_name} {year_to_en(y)} "

        s = re.sub(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", _repl_iso, s)
        # Month DD, YYYY
        month_pat = "|".join(_EN_MONTHS[1:])
        s = re.sub(
            rf"\b({month_pat})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b",
            lambda m: f" {m.group(1)} {_EN_ORDINALS.get(int(m.group(2)), int_to_en(int(m.group(2))))} {year_to_en(int(m.group(3)))} ",
            s,
            flags=re.IGNORECASE,
        )
        # Time HH:MM (or ASR's HH.MM before UTC)
        def _repl_time(m: re.Match[str]) -> str:
            hh, mm = int(m.group(1)), int(m.group(2))
            if mm == 0:
                return f" {int_to_en(hh)} hundred "
            if mm < 10:
                return f" {int_to_en(hh)} oh {int_to_en(mm)} "
            return f" {int_to_en(hh)} {int_to_en(mm)} "

        s = re.sub(r"\b(\d{1,2}):(\d{2})\b", _repl_time, s)
        # Common units
        unit_map = [
            (r"(\d[\d,]*(?:\.\d+)?)\s*kg\b", "kilograms"),
            (r"(\d[\d,]*(?:\.\d+)?)\s*km\b", "kilometers"),
            (r"(\d[\d,]*(?:\.\d+)?)\s*ml\b", "milliliters"),
            (r"(\d[\d,]*(?:\.\d+)?)\s*m/s\b", "meters per second"),
            (r"(\d[\d,]*(?:\.\d+)?)\s*cm\b", "centimeters"),
            (r"(\d[\d,]*(?:\.\d+)?)\s*min\b", "minutes"),
        ]
        for pat, uword in unit_map:
            s = re.sub(pat, lambda m, u=uword: f" {dec_to_en(m.group(1))} {u} ", s, flags=re.IGNORECASE)
        # Abbreviations
        s = re.sub(r"\bDr\.?\s+", "doctor ", s, flags=re.IGNORECASE)
        s = re.sub(r"\bUTC\b", "u t c", s, flags=re.IGNORECASE)
        s = re.sub(r"\bCO2\b", "c o two", s, flags=re.IGNORECASE)
        s = re.sub(r"\bNo\.?\s*(\d+)", lambda m: f"number {int_to_en(int(m.group(1)))}", s, flags=re.IGNORECASE)
        s = re.sub(r"\bv(\d+\.\d+)\b", lambda m: f"version {dec_to_en(m.group(1))}", s, flags=re.IGNORECASE)
        # Remaining signed/decimal/integer numbers
        s = re.sub(r"(?<!\w)([+-]?\d[\d,]*(?:\.\d+)?)(?!\w)", lambda m: f" {dec_to_en(m.group(1))} ", s)
        s = s.lower().replace("-", " ")
        s = re.sub(r"[^\w\s]", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    if lang == "zh":
        # Expand any ITN symbols ASR may output back to spoken Mandarin
        s = s.replace("℃", "摄氏度").replace("°C", "摄氏度").replace("°c", "摄氏度")
        s = re.sub(
            r"([+-]?\d[\d,]*(?:\.\d+)?)\s*%",
            lambda m: ("正" if m.group(1).startswith("+") else ("负" if m.group(1).startswith("-") else ""))
            + "百分之"
            + dec_to_zh(m.group(1).lstrip("+-")),
            s,
        )
        s = re.sub(r"[￥¥]\s*(\d[\d,]*(?:\.\d+)?)元?", lambda m: dec_to_zh(m.group(1)) + "元", s)
        s = re.sub(
            r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?",
            lambda m: "".join(_ZH_DIG[int(c)] for c in m.group(1))
            + "年"
            + int_to_zh(int(m.group(2)))
            + "月"
            + int_to_zh(int(m.group(3)))
            + "日",
            s,
        )
        s = re.sub(
            r"(\d{1,2}):(\d{2})",
            lambda m: int_to_zh(int(m.group(1))) + "点" + (int_to_zh(int(m.group(2))) + "分" if int(m.group(2)) > 0 else "整"),
            s,
        )
        for pat, u in [
            (r"(\d[\d,]*(?:\.\d+)?)\s*kg\b", "千克"),
            (r"(\d[\d,]*(?:\.\d+)?)\s*km\b", "公里"),
            (r"(\d[\d,]*(?:\.\d+)?)\s*ml\b", "毫升"),
            (r"(\d[\d,]*(?:\.\d+)?)\s*m/s", "米每秒"),
            (r"(\d[\d,]*(?:\.\d+)?)\s*摄氏度", "摄氏度"),
        ]:
            s = re.sub(pat, lambda m, uw=u: dec_to_zh(m.group(1)) + uw, s, flags=re.IGNORECASE)
        s = re.sub(
            r"-(\d[\d,]*(?:\.\d+)?)(?=摄氏度|度)",
            lambda m: "零下" + dec_to_zh(m.group(1)),
            s,
        )
        s = re.sub(r"([+-]?\d[\d,]*(?:\.\d+)?)", lambda m: dec_to_zh(m.group(1)), s)
        # Normalize 零下 vs 负 before 摄氏度, and 两 vs 二
        s = s.replace("负", "零下") if "摄氏度" in s else s
        s = s.replace("两", "二")
        # Strip trailing zero after decimal point in spoken form (五零元 -> 五元)
        s = re.sub(r"点([一二三四五六七八九]+)零", r"点\1", s)
        s = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s)
        return s.lower()

    # Japanese: unify BOTH kanji spoken numbers AND ASR ITN digits into canonical Arabic-digit + standard unit form!
    s = s.replace(",", "")
    s = s.replace("℃", "度").replace("°C", "度").replace("°c", "度")
    s = s.replace("パーセント", "%").replace("キログラム", "kg").replace("キロメートル", "km")
    s = s.replace("ミリリットル", "ml").replace("メートル毎秒", "m/s").replace("センチ", "cm")
    s = s.replace("プラス", "+").replace("マイナス", "-")
    s = s.replace("ゼロ", "0")
    # Convert kanji decimals e.g. '二点五' -> '2.5'
    kchars = "〇零一二三四五六七八九十百千万"
    def _repl_ja_dec(m: re.Match[str]) -> str:
        a = _kanji_num_to_int(m.group(1))
        b = _kanji_num_to_int(m.group(2))
        if a is None or b is None:
            return m.group(0)
        return f"{a}.{b}"

    s = re.sub(rf"([{kchars}]+)点([{kchars}]+)", _repl_ja_dec, s)
    s = re.sub(
        rf"([{kchars}]+)",
        lambda m: str(_kanji_num_to_int(m.group(1))) if _kanji_num_to_int(m.group(1)) is not None else m.group(0),
        s,
    )
    # Normalize trailing .0 on decimals and HH:MM -> HH時MM分
    s = re.sub(r"(\d{1,2}):(\d{2})", lambda m: f"{int(m.group(1))}時{int(m.group(2))}分", s)
    s = re.sub(r"(\d+)\.(\d*?)0+(?!\d)", lambda m: m.group(1) if not m.group(2) else f"{m.group(1)}.{m.group(2)}", s)
    # Remove punctuation & spaces
    cleaned = [ch for ch in s.lower() if not unicodedata.category(ch).startswith(("P", "S", "Z")) or ch in "%.-+"]
    return "".join(cleaned)


def tts_canonical_err(spoken_ref: str, asr_hyp: str, lang: str) -> float:
    c_ref = canonicalize_tts_text(spoken_ref, lang)
    c_hyp = canonicalize_tts_text(asr_hyp, lang)
    e, u = asr_units_and_edits(c_ref, c_hyp, lang)
    return 100.0 * float(e) / float(max(1, u))


def tts_corpus_canonical_err(spoken_refs: Sequence[str], asr_hyps: Sequence[str], lang: str) -> float:
    c_refs = [canonicalize_tts_text(r, lang) for r in spoken_refs]
    c_hyps = [canonicalize_tts_text(h, lang) for h in asr_hyps]
    return corpus_err_rate(c_refs, c_hyps, lang)


def extract_numeric_tokens(text: str, lang: str) -> List[str]:
    """Extract canonical numeric values present in canonicalized text to compute slot-value accuracy."""
    c = canonicalize_tts_text(text, lang)
    if lang == "ja":
        return re.findall(r"-?\d+(?:\.\d+)?", c)
    if lang == "zh":
        # Extract contiguous Chinese numeral phrases
        return re.findall(r"(?:零下|正|负|百分之)?[零一二三四五六七八九十百千万点]+", c)
    # EN: extract contiguous English number-word spans
    num_w = (
        r"(?:minus|plus|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
        r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
        r"fifty|sixty|seventy|eighty|ninety|hundred|thousand|point|oh|"
        r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|"
        r"thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|"
        r"twentieth|thirtieth)"
    )
    return [m.strip() for m in re.findall(rf"\b{num_w}(?:\s+{num_w})*\b", c) if m.strip()]


def numeric_slot_match(spoken_ref: str, asr_hyp: str, lang: str) -> float:
    """Fraction of canonical reference numeric spans recovered verbatim in ASR hypothesis."""
    r_toks = extract_numeric_tokens(spoken_ref, lang)
    if not r_toks:
        return 1.0
    c_hyp = canonicalize_tts_text(asr_hyp, lang)
    hits = sum(1 for tok in r_toks if tok in c_hyp)
    return float(hits) / float(len(r_toks))


# ---------------------------------------------------------------------------
# Compositional Trilingual Semiotic TTS Benchmark (strictly disjoint splits)
# ---------------------------------------------------------------------------


def build_tts_benchmark(
    *,
    n_fit_per_lang: int = 12,
    n_val_per_lang: int = 5,
    n_test_per_lang: int = 8,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build strictly disjoint `fit`, `val`, `test`, `plain_val`, `plain_test` trilingual TTS splits.

    Each split uses completely disjoint sentence templates, subjects, and numeric values
    so generalization to unseen contexts and unseen numbers is measured cleanly.
    """
    sys_by_lang = {
        "en": "Perform TTS in English using a female voice.",
        "zh": "Perform TTS in Chinese using a female voice.",
        "ja": "Perform TTS in Japanese using a female voice.",
    }

    # --- EN split-disjoint templates & numeric pools ---
    en_specs = {
        "fit": [
            # (category, raw, spoken)
            ("weight_price", "The package weighs 2.5kg and costs $18.50.", "The package weighs two point five kilograms and costs eighteen dollars and fifty cents."),
            ("temp_humid", "Morning temperature is -4.5°C with 62% humidity.", "Morning temperature is minus four point five degrees Celsius with sixty-two percent humidity."),
            ("pct_unit", "Output rose +14.5% after adding 350ml of solution.", "Output rose plus fourteen point five percent after adding three hundred fifty milliliters of solution."),
            ("time_date", "The workshop starts on 2025-05-12 at 09:30 UTC.", "The workshop starts on May twelfth, twenty twenty-five at nine thirty U T C."),
            ("dist_speed", "The runner covered 11.4km against a 4.2m/s headwind.", "The runner covered eleven point four kilometers against a four point two meters per second headwind."),
            ("weight_price", "This toolbox weighs 6.8kg and retails for $145.20.", "This toolbox weighs six point eight kilograms and retails for one hundred forty-five dollars and twenty cents."),
            ("temp_humid", "Freezer readings dropped to -12.5°C at 45% humidity.", "Freezer readings dropped to minus twelve point five degrees Celsius at forty-five percent humidity."),
            ("pct_unit", "Sales grew +8.4% while bottle volume reached 750ml.", "Sales grew plus eight point four percent while bottle volume reached seven hundred fifty milliliters."),
            ("time_date", "Maintenance is scheduled for 2025-09-18 at 16:45 UTC.", "Maintenance is scheduled for September eighteenth, twenty twenty-five at sixteen forty-five U T C."),
            ("dist_speed", "The ferry crossed 18.6km at a breeze of 5.5m/s.", "The ferry crossed eighteen point six kilometers at a breeze of five point five meters per second."),
            ("weight_price", "Our luggage weighs 14.2kg and the fee is $64.80.", "Our luggage weighs fourteen point two kilograms and the fee is sixty-four dollars and eighty cents."),
            ("temp_humid", "Valley weather hit 27.6°C with 78% humidity.", "Valley weather hit twenty-seven point six degrees Celsius with seventy-eight percent humidity."),
            ("pct_unit", "Efficiency fell -3.2% across the 120ml test sample.", "Efficiency fell minus three point two percent across the one hundred twenty milliliters test sample."),
            ("time_date", "Flight boarding opens on 2025-11-24 at 11:15 UTC.", "Flight boarding opens on November twenty-fourth, twenty twenty-five at eleven fifteen U T C."),
            ("dist_speed", "The cyclists rode 24.5km under 3.8m/s winds.", "The cyclists rode twenty-four point five kilometers under three point eight meters per second winds."),
            ("weight_price", "A steel crate weighs 9.4kg and bills at $230.40.", "A steel crate weighs nine point four kilograms and bills at two hundred thirty dollars and forty cents."),
            ("temp_humid", "Cabin air stayed at 21.4°C and 54% humidity.", "Cabin air stayed at twenty-one point four degrees Celsius and fifty-four percent humidity."),
            ("pct_unit", "Revenue jumped +19.5% with 500ml refill packs.", "Revenue jumped plus nineteen point five percent with five hundred milliliters refill packs."),
        ],
        "val": [
            ("weight_price", "The parcel weighs 3.5kg and costs $28.50.", "The parcel weighs three point five kilograms and costs twenty-eight dollars and fifty cents."),
            ("temp_humid", "Mountain air reached -6.2°C with 71% humidity.", "Mountain air reached minus six point two degrees Celsius with seventy-one percent humidity."),
            ("pct_unit", "Demand climbed +11.8% using 420ml containers.", "Demand climbed plus eleven point eight percent using four hundred twenty milliliters containers."),
            ("time_date", "The briefing begins on 2026-02-14 at 13:20 UTC.", "The briefing begins on February fourteenth, twenty twenty-six at thirteen twenty U T C."),
            ("dist_speed", "The drone flew 15.2km into a 6.4m/s wind.", "The drone flew fifteen point two kilometers into a six point four meters per second wind."),
            ("weight_price", "That shipment weighs 7.5kg and totals $315.60.", "That shipment weighs seven point five kilograms and totals three hundred fifteen dollars and sixty cents."),
        ],
        "test": [
            ("weight_price", "The suitcase weighs 5.4kg and costs $82.40.", "The suitcase weighs five point four kilograms and costs eighty-two dollars and forty cents."),
            ("temp_humid", "Tonight the temperature hits -8.5°C with 68% humidity.", "Tonight the temperature hits minus eight point five degrees Celsius with sixty-eight percent humidity."),
            ("pct_unit", "Orders increased +16.4% for the 600ml flask.", "Orders increased plus sixteen point four percent for the six hundred milliliters flask."),
            ("time_date", "The invoice is due on 2026-03-15 at 14:30 UTC.", "The invoice is due on March fifteenth, twenty twenty-six at fourteen thirty U T C."),
            ("dist_speed", "The train trail spans 32.8km with 2.9m/s gusts.", "The train trail spans thirty-two point eight kilometers with two point nine meters per second gusts."),
            ("weight_price", "Each carton weighs 4.6kg and sells for $195.80.", "Each carton weighs four point six kilograms and sells for one hundred ninety-five dollars and eighty cents."),
            ("temp_humid", "Greenhouse sensors logged 29.2°C at 83% humidity.", "Greenhouse sensors logged twenty-nine point two degrees Celsius at eighty-three percent humidity."),
            ("pct_unit", "Waste dropped -5.6% in the 280ml batch.", "Waste dropped minus five point six percent in the two hundred eighty milliliters batch."),
            ("time_date", "System audit runs on 2026-07-22 at 18:10 UTC.", "System audit runs on July twenty-second, twenty twenty-six at eighteen ten U T C."),
            ("dist_speed", "The sailboat drifted 9.7km under 7.2m/s wind.", "The sailboat drifted nine point seven kilometers under seven point two meters per second wind."),
        ],
    }

    # --- ZH split-disjoint templates & numeric pools ---
    zh_specs = {
        "fit": [
            ("weight_price", "这个快递重2.5kg，运费￥18.50元。", "这个快递重二点五千克，运费十八点五元。"),
            ("temp_humid", "清晨气温-4.5℃，空气湿度62%。", "清晨气温零下四点五摄氏度，空气湿度百分之六十二。"),
            ("pct_unit", "销量同比上涨+14.5%，每瓶容量350ml。", "销量同比上涨正百分之十四点五，每瓶容量三百五十毫升。"),
            ("time_date", "会议将于2025年5月12日09:30开始。", "会议将于二零二五年五月十二日九点三十分开始。"),
            ("dist_speed", "骑行路线全长11.4km，阵风风速4.2m/s。", "骑行路线全长十一点四公里，阵风风速四点二米每秒。"),
            ("weight_price", "这台设备重6.8kg，售价￥145.20元。", "这台设备重六点八千克，售价一百四十五点二元。"),
            ("temp_humid", "冷库温度降至-12.5℃，相对湿度45%。", "冷库温度降至零下十二点五摄氏度，相对湿度百分之四十五。"),
            ("pct_unit", "产能提升+8.4%，试剂用量为750ml。", "产能提升正百分之八点四，试剂用量为七百五十毫升。"),
            ("time_date", "系统维护定在2025年9月18日16:45进行。", "系统维护定在二零二五年九月十八日十六点四十五分进行。"),
            ("dist_speed", "渡轮航程18.6km，海面风速5.5m/s。", "渡轮航程十八点六公里，海面风速五点五米每秒。"),
            ("weight_price", "托运行李重14.2kg，补交费用￥64.80元。", "托运行李重十四点二千克，补交费用六十四点八元。"),
            ("temp_humid", "山谷午后气温27.6℃，环境湿度78%。", "山谷午后气温二十七点六摄氏度，环境湿度百分之七十八。"),
            ("pct_unit", "能耗下降-3.2%，标准杯规格120ml。", "能耗下降负百分之三点二，标准杯规格一百二十毫升。"),
            ("time_date", "航班登机时间是2025年11月24日11:15。", "航班登机时间是二零二五年十一月二十四日十一点十五分。"),
            ("dist_speed", "马拉松赛段长24.5km，沿途风速3.8m/s。", "马拉松赛段长二十四点五公里，沿途风速三点八米每秒。"),
            ("weight_price", "金属工具箱重9.4kg，报价￥230.40元。", "金属工具箱重九点四千克，报价二百三十点四元。"),
            ("temp_humid", "室内恒温21.4℃，舒适湿度54%。", "室内恒温二十一点四摄氏度，舒适湿度百分之五十四。"),
            ("pct_unit", "订单暴涨+19.5%，家庭装净含量500ml。", "订单暴涨正百分之十九点五，家庭装净含量五百毫升。"),
        ],
        "val": [
            ("weight_price", "这个包裹重3.5kg，运费￥28.50元。", "这个包裹重三点五千克，运费二十八点五元。"),
            ("temp_humid", "山顶实测气温-6.2℃，实时湿度71%。", "山顶实测气温零下六点二摄氏度，实时湿度百分之七十一。"),
            ("pct_unit", "需求增长+11.8%，罐装容量420ml。", "需求增长正百分之十一点八，罐装容量四百二十毫升。"),
            ("time_date", "发布会安排在2026年2月14日13:20举行。", "发布会安排在二零二六年二月十四日十三点二十分举行。"),
            ("dist_speed", "无人机巡航15.2km，顶风风速6.4m/s。", "无人机巡航十五点二公里，顶风风速六点四米每秒。"),
            ("weight_price", "这批货箱重7.5kg，总计￥315.60元。", "这批货箱重七点五千克，总计三百一十五点六元。"),
        ],
        "test": [
            ("weight_price", "手提箱重量5.4kg，托运费￥82.40元。", "手提箱重量五点四千克，托运费八十二点四元。"),
            ("temp_humid", "今晚最低气温-8.5℃，空气湿度68%。", "今晚最低气温零下八点五摄氏度，空气湿度百分之六十八。"),
            ("pct_unit", "季度营收增长+16.4%，保温杯容量600ml。", "季度营收增长正百分之十六点四，保温杯容量六百毫升。"),
            ("time_date", "报销截止日期为2026年3月15日14:30。", "报销截止日期为二零二六年三月十五日十四点三十分。"),
            ("dist_speed", "徒步步道全长32.8km，山间风速2.9m/s。", "徒步步道全长三十二点八公里，山间风速二点九米每秒。"),
            ("weight_price", "每箱水果净重4.6kg，团购价￥195.80元。", "每箱水果净重四点六千克，团购价一百九十五点八元。"),
            ("temp_humid", "温室棚内温度29.2℃，监测湿度83%。", "温室棚内温度二十九点二摄氏度，监测湿度百分之八十三。"),
            ("pct_unit", "损耗率降低-5.6%，单瓶规格280ml。", "损耗率降低负百分之五点六，单瓶规格二百八十毫升。"),
            ("time_date", "安全巡检定于2026年7月22日18:10启动。", "安全巡检定于二零二六年七月二十二日十八点十分启动。"),
            ("dist_speed", "帆船航行距离9.7km，实时风速7.2m/s。", "帆船航行距离九点七公里，实时风速七点二米每秒。"),
        ],
    }

    # --- JA split-disjoint templates & numeric pools ---
    ja_specs = {
        "fit": [
            ("weight_price", "荷物の重さは2.5kgで、料金は1,500円です。", "荷物の重さは二点五キログラムで、料金は千五百円です。"),
            ("temp_humid", "今朝の気温は-4.5℃で、湿度は62%です。", "今朝の気温はマイナス四点五度で、湿度は六十二パーセントです。"),
            ("pct_unit", "売上は+14.5%増えて、容量は350mlです。", "売上はプラス十四点五パーセント増えて、容量は三百五十ミリリットルです。"),
            ("time_date", "会議は5月12日の09:30から始まります。", "会議は五月十二日の九時三十分から始まります。"),
            ("dist_speed", "コースの距離は11.4kmで、風速は4.2m/sです。", "コースの距離は十一点四キロメートルで、風速は四点二メートル毎秒です。"),
            ("weight_price", "この箱は6.8kgで、価格は2,400円です。", "この箱は六点八キログラムで、価格は二千四百円です。"),
            ("temp_humid", "冷凍庫は-12.5℃で、湿度は45%です。", "冷凍庫はマイナス十二点五度で、湿度は四十五パーセントです。"),
            ("pct_unit", "生産量は+8.4%伸びて、ボトルは750mlです。", "生産量はプラス八点四パーセント伸びて、ボトルは七百五十ミリリットルです。"),
            ("time_date", "点検は9月18日の16:45に予定しています。", "点検は九月十八日の十六時四十五分に予定しています。"),
            ("dist_speed", "船の航路は18.6kmで、風速は5.5m/sです。", "船の航路は十八点六キロメートルで、風速は五点五メートル毎秒です。"),
            ("weight_price", "手荷物は14.2kgで、手数料は3,200円です。", "手荷物は十四点二キログラムで、手数料は三千二百円です。"),
            ("temp_humid", "午後の気温は27.6℃で、湿度は78%です。", "午後の気温は二十七点六度で、湿度は七十八パーセントです。"),
            ("pct_unit", "消費量は-3.2%減って、カップは120mlです。", "消費量はマイナス三点二パーセント減って、カップは百二十ミリリットルです。"),
            ("time_date", "搭乗は11月24日の11:15に開始します。", "搭乗は十一月二十四日の十一時十五分に開始します。"),
            ("dist_speed", "自転車道は24.5kmで、風速は3.8m/sです。", "自転車道は二十四点五キロメートルで、風速は三点八メートル毎秒です。"),
            ("weight_price", "工具箱は9.4kgで、合計は4,800円です。", "工具箱は九点四キログラムで、合計は四千八百円です。"),
            ("temp_humid", "室温は21.4℃で、湿度は54%です。", "室温は二十一点四度で、湿度は五十四パーセントです。"),
            ("pct_unit", "注文は+19.5%増えて、容器は500mlです。", "注文はプラス十九点五パーセント増えて、容器は五百ミリリットルです。"),
        ],
        "val": [
            ("weight_price", "小包の重さは3.5kgで、送料は1,800円です。", "小包の重さは三点五キログラムで、送料は千八百円です。"),
            ("temp_humid", "山頂の気温は-6.2℃で、湿度は71%です。", "山頂の気温はマイナス六点二度で、湿度は七十一パーセントです。"),
            ("pct_unit", "需要は+11.8%伸びて、缶は420mlです。", "需要はプラス十一点八パーセント伸びて、缶は四百二十ミリリットルです。"),
            ("time_date", "説明会は2月14日の13:20に開かれます。", "説明会は二月十四日の十三時二十分に開かれます。"),
            ("dist_speed", "飛行距離は15.2kmで、風速は6.4m/sです。", "飛行距離は十五点二キロメートルで、風速は六点四メートル毎秒です。"),
            ("weight_price", "貨物の重さは7.5kgで、代金は5,600円です。", "貨物の重さは七点五キログラムで、代金は五千六百円です。"),
        ],
        "test": [
            ("weight_price", "スーツケースは5.4kgで、運賃は2,800円です。", "スーツケースは五点四キログラムで、運賃は二千八百円です。"),
            ("temp_humid", "今夜の気温は-8.5℃で、湿度は68%です。", "今夜の気温はマイナス八点五度で、湿度は六十八パーセントです。"),
            ("pct_unit", "受注は+16.4%増えて、水筒は600mlです。", "受注はプラス十六点四パーセント増えて、水筒は六百ミリリットルです。"),
            ("time_date", "締切は3月15日の14:30までです。", "締切は三月十五日の十四時三十分までです。"),
            ("dist_speed", "登山道は32.8kmで、風速は2.9m/sです。", "登山道は三十二点八キロメートルで、風速は二点九メートル毎秒です。"),
            ("weight_price", "果物箱は4.6kgで、値段は3,600円です。", "果物箱は四点六キログラムで、値段は三千六百円です。"),
            ("temp_humid", "温室の気温は29.2℃で、湿度は83%です。", "温室の気温は二十九点二度で、湿度は八十三パーセントです。"),
            ("pct_unit", "損失は-5.6%下がって、瓶は280mlです。", "損失はマイナス五点六パーセント下がって、瓶は二百八十ミリリットルです。"),
            ("time_date", "監査は7月22日の18:10に始まります。", "監査は七月二十二日の十八時十分に始まります。"),
            ("dist_speed", "ヨットの航程は9.7kmで、風速は7.2m/sです。", "ヨットの航程は九点七キロメートルで、風速は七点二メートル毎秒です。"),
        ],
    }

    plain_val_specs = {
        "en": [
            "The afternoon breeze feels pleasant along the quiet river park.",
            "Fresh coffee and warm bread filled the small corner bakery.",
        ],
        "zh": [
            "今天的天气非常晴朗，适合傍晚出门散步。",
            "清凉的微风吹过安静的湖面，让人心情舒畅。",
        ],
        "ja": [
            "静かな茶室で淹れたお茶がほのかに香ります。",
            "晴れた午後に川沿いの公園をゆっくり歩きました。",
        ],
    }
    plain_test_specs = {
        "en": [
            "Clear blue skies welcomed travelers arriving at the coastal station.",
            "Soft music played gently while everyone prepared the evening dinner.",
            "Autumn leaves drifted slowly across the stone bridge near campus.",
        ],
        "zh": [
            "窗外细雨绵绵，屋内灯光温暖而安静。",
            "我们在图书馆角落安静地阅读了一整个下午。",
            "清晨的阳光洒在青石小路上，空气格外清新。",
        ],
        "ja": [
            "朝の光が静かな庭の木々を優しく照らしています。",
            "海辺の小さな駅に穏やかな風が吹いていました。",
            "みんなで囲む温かい夕食の時間がとても楽しみです。",
        ],
    }

    all_by_lang = {"en": en_specs, "zh": zh_specs, "ja": ja_specs}
    limits = {"fit": n_fit_per_lang, "val": n_val_per_lang, "test": n_test_per_lang}
    out: Dict[str, List[Dict[str, Any]]] = {"fit": [], "val": [], "test": [], "plain_val": [], "plain_test": []}

    for split in ("fit", "val", "test"):
        for lang in ("en", "zh", "ja"):
            rows = all_by_lang[lang][split][: limits[split]]
            for idx, (cat, raw, spoken) in enumerate(rows):
                out[split].append(
                    {
                        "id": f"tts_{split}_{lang}_{idx:02d}_{cat}",
                        "split": split,
                        "lang": lang,
                        "category": cat,
                        "system": sys_by_lang[lang],
                        "raw": raw,
                        "spoken": spoken,
                    }
                )

    for split_name, spec_map in (("plain_val", plain_val_specs), ("plain_test", plain_test_specs)):
        for lang in ("en", "zh", "ja"):
            for idx, txt in enumerate(spec_map[lang]):
                out[split_name].append(
                    {
                        "id": f"tts_{split_name}_{lang}_{idx:02d}",
                        "split": split_name,
                        "lang": lang,
                        "category": "plain",
                        "system": sys_by_lang[lang],
                        "raw": txt,
                        "spoken": txt,
                    }
                )
    return out


# ---------------------------------------------------------------------------
# LoopLFM3 TTS Lab: Generation, Self-Listening ASR, 12-Codebook KL & ReGap
# ---------------------------------------------------------------------------


class LoopLfm3TtsLab:
    """TTS extension around `LoopLfm3BaseRsiLab` supporting DepthDecoder + Backbone LM BaseRSI."""

    def __init__(self, lab: LoopLfm3BaseRsiLab) -> None:
        self.lab = lab
        self.full_omni = lab.full_omni
        self.processor = lab.processor
        self.device = lab.device
        self.dtype = lab.dtype
        self.dd = self.full_omni.model.depth_decoder
        self.dd_layers = self.dd.model.layers
        self.n_dd_layers = len(self.dd_layers)
        self.dd_hidden = int(self.dd.hidden_size)
        self.dd_inter = int(self.dd_layers[0].feed_forward.w1.weight.shape[0])
        self.audio_start_id = int(self.full_omni.config.audio_start_token_id)
        self.audio_eos_code = int(self.full_omni.config.audio_eos_code)
        self.num_codebooks = int(self.full_omni.config.num_codebooks)
        self.start_emb = (
            self.full_omni.model.get_input_embeddings()(
                torch.tensor([[self.audio_start_id]], dtype=torch.long, device=self.device)
            )
            .detach()
            .to(dtype=self.dtype)
        )

    def make_tts_conv(self, text: str, system_prompt: str) -> List[Dict[str, Any]]:
        return [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}]

    def encode_tts(self, text: str, system_prompt: str) -> Dict[str, Any]:
        return self.lab.encode_conv(self.make_tts_conv(text, system_prompt))

    @torch.no_grad()
    def generate_tts(
        self,
        encoded: Dict[str, Any],
        *,
        max_frames: int = 160,
        rep_penalty: float = 1.15,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Autoregressive TTS generation through active LoopLFM3 backbone + active DepthDecoder."""
        p_embs = encoded["prompt_embeds"].to(device=self.device, dtype=self.dtype)
        init_embs = torch.cat([p_embs, self.start_emb], dim=1)
        cache = LoopedLfm3Cache(self.lab.model.text_config, self.lab.depth)
        h = self.lab._forward_unrolled_cached(init_embs, cache)[:, -1, :][0]

        torch.manual_seed(seed)
        if self.device == "mps" and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
        elif self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        frames: List[torch.Tensor] = []
        hit_eos = False
        for _ in range(max_frames):
            hist = torch.stack(frames[-64:]) if frames else None
            frame = self.full_omni.sample_audio_frame(
                h,
                temperature=0.0,
                top_k=None,
                repetition_penalty=rep_penalty,
                history=hist,
            )
            if bool((frame == self.audio_eos_code).any().item()):
                hit_eos = True
                break
            frames.append(frame)
            f_emb = self.full_omni.model.get_audio_out_embeds(frame.unsqueeze(0)).unsqueeze(0).to(dtype=self.dtype)
            h = self.lab._forward_unrolled_cached(f_emb, cache)[:, -1, :][0]

        eos_frame = torch.full((1, self.num_codebooks), self.audio_eos_code, dtype=torch.long)
        if not frames:
            codes_speech = torch.zeros((0, self.num_codebooks), dtype=torch.long)
            codes_with_eos = eos_frame
            wav_24k = np.zeros(2400, dtype=np.float32)
            wav_16k = np.zeros(1600, dtype=np.float32)
        else:
            codes_speech = torch.stack(frames, dim=0).cpu()
            codes_with_eos = torch.cat([codes_speech, eos_frame], dim=0) if hit_eos else codes_speech
            dec = self.processor.audio_tokenizer.decode(codes_speech.transpose(0, 1).unsqueeze(0)).audio_values
            wav_24k = dec.reshape(-1).detach().to(torch.float32).cpu().numpy()
            wav_16k = resample_poly(wav_24k, 2, 3).astype(np.float32)

        return {
            "codes_speech": codes_speech,
            "codes_with_eos": codes_with_eos,
            "n_frames": int(codes_speech.shape[0]),
            "hit_eos": hit_eos,
            "wav_24k": wav_24k,
            "wav_16k": wav_16k,
            "duration_sec": round(float(len(wav_24k)) / 24000.0, 2),
        }

    @torch.no_grad()
    def self_listen_asr(self, wav_16k: np.ndarray, lang: str, max_new_tokens: int = 128) -> str:
        """Run frozen unmodified LFM3-Omni ASR on synthesized audio (always bank-off, pure judge)."""
        prev_bank, prev_g = self.lab._active_bank, self.lab._active_gamma
        self.lab.set_bank(None, 0.0)
        try:
            asr_sys = {
                "en": "Perform ASR in English.",
                "zh": "Perform ASR in Chinese.",
                "ja": "Perform ASR in Japanese.",
            }[lang]
            conv = [{"role": "system", "content": asr_sys}, {"role": "user", "content": [{"type": "audio", "audio": wav_16k}]}]
            b = self.processor.apply_chat_template(
                conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
            )
            b = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in b.items()}
            out = self.full_omni.generate(**b, max_new_tokens=max_new_tokens, generation_mode="text", do_sample=False)
            plen = int(b["input_ids"].shape[1])
            return self.processor.tokenizer.decode(out.sequences[0, plen:], skip_special_tokens=True).strip()
        finally:
            self.lab.set_bank(prev_bank, prev_g)

    @torch.no_grad()
    def build_tts_ctx(self, encoded: Dict[str, Any], codes_with_eos: torch.Tensor) -> Dict[str, Any]:
        """Build teacher-forced full embedding sequence `[prompt, <|audio_start|>, codes[:-1]]`."""
        p_embs = encoded["prompt_embeds"].to(device=self.device, dtype=self.dtype)
        p_len = int(encoded["prompt_len"])
        f_tot = int(codes_with_eos.shape[0])
        assert f_tot >= 1
        if f_tot > 1:
            f_embs = (
                self.full_omni.model.get_audio_out_embeds(codes_with_eos[:-1].to(self.device))
                .unsqueeze(0)
                .to(dtype=self.dtype)
            )
            full_embs = torch.cat([p_embs, self.start_emb, f_embs], dim=1)
        else:
            full_embs = torch.cat([p_embs, self.start_emb], dim=1)
        pos_ids, pos_embs, masks = self.lab.model._build_step_context(full_embs, None, None)
        return {
            "h0": full_embs,
            "P": p_len,
            "T": int(full_embs.shape[1]),
            "F": f_tot,
            "codes": codes_with_eos,
            "pos_ids": pos_ids,
            "pos_embs": pos_embs,
            "masks": masks,
        }

    @staticmethod
    def maskgit_3pass_masks(n_frames: int, num_codebooks: int, device: str) -> List[torch.Tensor]:
        """Deterministic 3-pass MaskGIT masks matching LFM3-Omni's `maskgit_schedule = [4, 4, 4]`."""
        m0 = torch.ones((n_frames, num_codebooks), dtype=torch.bool, device=device)
        m1 = m0.clone()
        m1[:, :4] = False
        m2 = m0.clone()
        m2[:, :8] = False
        return [m0, m1, m2]

    @torch.no_grad()
    def depth_logp_3pass(
        self,
        h_frames: torch.Tensor,
        codes: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact FP32 log-softmax over all 24 masked MaskGIT codebook slots per frame (`[F, 24, V]`)."""
        f_len = int(h_frames.shape[0])
        codes_d = codes.to(self.device)
        masks = self.maskgit_3pass_masks(f_len, self.num_codebooks, self.device)
        # Pass 0 scores c0..c11 (12 slots), pass 1 scores c4..c11 (8 slots), pass 2 scores c8..c11 (4 slots)
        slices = (slice(0, 12), slice(4, 12), slice(8, 12))
        parts: List[torch.Tensor] = []
        for m, sl in zip(masks, slices):
            logits = self.dd(h_frames, codes_d, m).to(torch.float32)  # [F, 12, V]
            parts.append(F.log_softmax(logits[:, sl, :], dim=-1))
        return torch.cat(parts, dim=1)  # [F, 24, V]

    @staticmethod
    def kl_from_logps(lp_teacher: torch.Tensor, lp_student: torch.Tensor) -> float:
        return float((lp_teacher.exp() * (lp_teacher - lp_student)).sum(dim=-1).mean().item())

    @torch.no_grad()
    def backbone_frame_hidden(self, encoded: Dict[str, Any], codes_with_eos: torch.Tensor) -> torch.Tensor:
        """Return post-embedding_norm hidden states `[F, 2048]` predicting `codes_with_eos[0..F-1]`."""
        ctx = self.build_tts_ctx(encoded, codes_with_eos)
        normed = self.lab.forward_unrolled_full(ctx)
        return normed[0, ctx["P"] : ctx["P"] + ctx["F"], :]

    @torch.no_grad()
    def eval_lm_tts_kl(
        self,
        val_triples: Sequence[Tuple[Dict[str, Any], Dict[str, Any], torch.Tensor]],
        *,
        teacher_logps: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[float, List[torch.Tensor]]:
        """Mean exact 3-pass 12-codebook `DepthDecoder` KL between Teacher and current Student backbone."""
        cached: List[torch.Tensor] = list(teacher_logps) if teacher_logps is not None else []
        kls: List[float] = []
        for i, (enc_s, enc_t, codes) in enumerate(val_triples):
            if codes.shape[0] < 2:
                continue
            if teacher_logps is None:
                prev_b, prev_g = self.lab._active_bank, self.lab._active_gamma
                self.lab.set_bank(None, 0.0)
                ht = self.backbone_frame_hidden(enc_t, codes)
                lp_t = self.depth_logp_3pass(ht, codes).cpu()
                self.lab.set_bank(prev_b, prev_g)
                cached.append(lp_t)
            else:
                lp_t = cached[i]
            hs = self.backbone_frame_hidden(enc_s, codes)
            lp_s = self.depth_logp_3pass(hs, codes).cpu()
            kls.append(self.kl_from_logps(lp_t, lp_s))
        return (float(np.mean(kls)) if kls else float("inf")), cached

    # --- TTS Backbone ReGap Capture + 12-Codebook Exactness + Site Test ---

    @torch.no_grad()
    def capture_tts_lm_regap_one(
        self,
        enc_student: Dict[str, Any],
        enc_teacher: Dict[str, Any],
        codes_with_eos: torch.Tensor,
        *,
        target_steps: Sequence[int],
        check_exactness: bool = False,
    ) -> Dict[str, Any]:
        """Exact 36-step unrolled Teacher/Student `ReGap` on a teacher-forced TTS audio trajectory."""
        ctx_s = self.build_tts_ctx(enc_student, codes_with_eos)
        ctx_t = self.build_tts_ctx(enc_teacher, codes_with_eos)
        tail = min(self.lab.tail_positions, ctx_s["P"], ctx_t["P"])
        cut_s = ctx_s["P"] - tail
        cut_t = ctx_t["P"] - tail
        stream_len = ctx_s["T"] - cut_s
        assert stream_len == (ctx_t["T"] - cut_t), (stream_len, ctx_t["T"] - cut_t)

        def hybridize(hs: torch.Tensor, ht: torch.Tensor) -> torch.Tensor:
            return torch.cat([hs[:, :cut_s], ht[:, cut_t:]], dim=1)

        cfg = self.lab.model.cfg
        target_set = set(target_steps)
        h_s, h_t = ctx_s["h0"], ctx_t["h0"]
        h_sum_res = ctx_s["h0"] if check_exactness else None
        h_sum_pre = ctx_s["h0"] if check_exactness else None

        anchor_s = anchor_t = anchor_res = anchor_pre = None
        s_prev_s = s_prev_t = s_prev_res = s_prev_pre = None
        prev_s: List[torch.Tensor] = []
        prev_t: List[torch.Tensor] = []
        prev_res: List[torch.Tensor] = []
        prev_pre: List[torch.Tensor] = []
        curr_s: List[torch.Tensor] = []
        curr_t: List[torch.Tensor] = []
        curr_res: List[torch.Tensor] = []
        curr_pre: List[torch.Tensor] = []
        last_pass = -1

        U_map: Dict[int, np.ndarray] = {}
        J_map: Dict[int, np.ndarray] = {}
        cap_store: Dict[str, torch.Tensor] = {}

        def _cap(_s_idx: int, kind: str, tensor: torch.Tensor) -> None:
            if kind in ("mlpin", "ffn_pre"):
                cap_store[kind] = tensor[0, cut_s:].detach().to(torch.float32)

        for st in self.lab.steps:
            if st.stage == "core" and st.pass_idx != last_pass:
                if last_pass >= 0:
                    s_prev_s, s_prev_t = h_s, h_t
                    prev_s, prev_t = curr_s, curr_t
                    if check_exactness:
                        s_prev_res, s_prev_pre = h_sum_res, h_sum_pre
                        prev_res, prev_pre = curr_res, curr_pre
                curr_s, curr_t, curr_res, curr_pre = [], [], [], []
                last_pass = st.pass_idx

            need_p1 = st.stage == "core" and st.pass_idx >= 1
            anc_hyb = hybridize(anchor_s, anchor_t) if (need_p1 and st.core_offset == 0) else None
            sp_hyb = hybridize(s_prev_s, s_prev_t) if (need_p1 and st.core_offset == 0) else None
            po_hyb = hybridize(prev_s[st.core_offset], prev_t[st.core_offset]) if (need_p1 and cfg.use_cross_pass_mixer) else None
            po_s = prev_s[st.core_offset] if (need_p1 and cfg.use_cross_pass_mixer) else None
            po_t = prev_t[st.core_offset] if (need_p1 and cfg.use_cross_pass_mixer) else None

            h_hyb_in = hybridize(h_s, h_t)
            cap_store.clear()
            self.lab._cap_fn = _cap
            h_hyb_out = self.lab.run_single_step(st, h_hyb_in, ctx_s, anchor=anc_hyb, s_prev=sp_hyb, prev_layer_out=po_hyb)
            self.lab._cap_fn = None

            h_s = self.lab.run_single_step(st, h_s, ctx_s, anchor=anchor_s, s_prev=s_prev_s, prev_layer_out=po_s)
            h_t = self.lab.run_single_step(st, h_t, ctx_t, anchor=anchor_t, s_prev=s_prev_t, prev_layer_out=po_t)

            g_res = h_t[0, cut_t:].to(torch.float32) - h_hyb_out[0, cut_s:].to(torch.float32)
            layer = self.lab.layers[st.layer_idx]
            if layer.use_sandwich_norm:
                f_pre = cap_store["ffn_pre"]
                rms_f = torch.sqrt(torch.mean(f_pre * f_pre, dim=-1, keepdim=True) + float(layer.post_ffn_norm.variance_epsilon))
                w_post = layer.post_ffn_norm.weight.detach().to(device=f_pre.device, dtype=torch.float32)
                g_pre = rms_f * (g_res / w_post.clamp_min(1e-4))
            else:
                g_pre = g_res

            if st.step_idx in target_set:
                U_map[st.step_idx] = cap_store["mlpin"].cpu().numpy().astype(np.float16)
                J_map[st.step_idx] = g_res.cpu().numpy().astype(np.float16)

            if check_exactness:
                assert h_sum_res is not None and h_sum_pre is not None
                po_r = prev_res[st.core_offset] if (need_p1 and cfg.use_cross_pass_mixer) else None
                po_p = prev_pre[st.core_offset] if (need_p1 and cfg.use_cross_pass_mixer) else None
                h_sum_res = self.lab.run_single_step(st, h_sum_res, ctx_s, anchor=anchor_res, s_prev=s_prev_res, prev_layer_out=po_r)
                h_sum_res = torch.cat(
                    [h_sum_res[:, :cut_s], h_sum_res[:, cut_s:] + g_res.to(h_sum_res.dtype).unsqueeze(0)],
                    dim=1,
                )
                delta_full = torch.zeros((1, ctx_s["T"], self.lab.hidden), device=self.device, dtype=torch.float32)
                delta_full[0, cut_s:] = g_pre
                self.lab._patch_ffn_delta = {st.step_idx: delta_full}
                h_sum_pre = self.lab.run_single_step(st, h_sum_pre, ctx_s, anchor=anchor_pre, s_prev=s_prev_pre, prev_layer_out=po_p)
                self.lab._patch_ffn_delta = {}

            if st.stage == "prelude" and st.layer_idx == cfg.core_start - 1:
                anchor_s, anchor_t = h_s, h_t
                if check_exactness:
                    anchor_res, anchor_pre = h_sum_res, h_sum_pre
            if st.stage == "core" and self.lab.depth > 1 and cfg.use_cross_pass_mixer:
                curr_s.append(h_s)
                curr_t.append(h_t)
                if check_exactness:
                    assert h_sum_res is not None and h_sum_pre is not None
                    curr_res.append(h_sum_res)
                    curr_pre.append(h_sum_pre)

        exactness = None
        if check_exactness:
            assert h_sum_res is not None and h_sum_pre is not None
            nf_t = self.lab.lm.embedding_norm(h_t)[0, ctx_t["P"] : ctx_t["P"] + ctx_t["F"]]
            nf_s = self.lab.lm.embedding_norm(h_s)[0, ctx_s["P"] : ctx_s["P"] + ctx_s["F"]]
            nf_r = self.lab.lm.embedding_norm(h_sum_res)[0, ctx_s["P"] : ctx_s["P"] + ctx_s["F"]]
            nf_p = self.lab.lm.embedding_norm(h_sum_pre)[0, ctx_s["P"] : ctx_s["P"] + ctx_s["F"]]
            lp_t = self.depth_logp_3pass(nf_t, codes_with_eos)
            lp_s = self.depth_logp_3pass(nf_s, codes_with_eos)
            lp_r = self.depth_logp_3pass(nf_r, codes_with_eos)
            lp_p = self.depth_logp_3pass(nf_p, codes_with_eos)
            kl_b = self.kl_from_logps(lp_t, lp_s)
            kl_r = self.kl_from_logps(lp_t, lp_r)
            kl_p = self.kl_from_logps(lp_t, lp_p)
            exactness = {
                "without_gaps_max_abs": round(float((nf_s.float() - nf_t.float()).abs().max().item()), 5),
                "residual_exact_max_abs": round(float((nf_r.float() - nf_t.float()).abs().max().item()), 5),
                "sandwich_pre_norm_max_abs": round(float((nf_p.float() - nf_t.float()).abs().max().item()), 5),
                "kl12_student": round(kl_b, 5),
                "kl12_residual_exact": round(kl_r, 5),
                "kl12_sandwich_pre_norm": round(kl_p, 5),
                "kl12_reduction_residual_pct": round(100.0 * (1.0 - kl_r / max(kl_b, 1e-8)), 2),
                "kl12_reduction_sandwich_pre_pct": round(100.0 * (1.0 - kl_p / max(kl_b, 1e-8)), 2),
            }

        return {"U": U_map, "J": J_map, "tail": tail, "stream_len": stream_len, "exactness": exactness}

    @torch.no_grad()
    def capture_tts_lm_key_inputs(
        self,
        encoded: Dict[str, Any],
        codes_with_eos: torch.Tensor,
        *,
        target_steps: Sequence[int],
        routed: bool,
        max_ctx_pos: int = 32,
        seed: int = 42,
    ) -> Dict[str, Any]:
        ctx = self.build_tts_ctx(encoded, codes_with_eos)
        P, T = ctx["P"], ctx["T"]
        tail = min(self.lab.tail_positions, P)
        cut = P - tail
        rng = np.random.default_rng(seed)
        ctx_all = np.arange(0, cut)
        ctx_pick = np.sort(rng.choice(ctx_all, size=max_ctx_pos, replace=False)) if len(ctx_all) > max_ctx_pos else ctx_all
        stream_pick = np.arange(cut, T)
        chosen = np.concatenate([ctx_pick, stream_pick])
        cls = np.concatenate([
            np.zeros(len(ctx_pick), dtype=np.int32),
            np.full(len(stream_pick), 1 if routed else 2, dtype=np.int32),
        ])
        chosen_t = torch.tensor(chosen, dtype=torch.long, device=self.device)
        target_set = set(target_steps)
        X_map: Dict[int, np.ndarray] = {}

        def _cap(s_idx: int, kind: str, tensor: torch.Tensor) -> None:
            if kind == "mlpin" and s_idx in target_set:
                X_map[s_idx] = tensor[0, chosen_t].detach().to(torch.float32).cpu().numpy().astype(np.float16)

        self.lab._cap_fn = _cap
        try:
            self.lab.forward_unrolled_full(ctx)
        finally:
            self.lab._cap_fn = None
        return {"X": X_map, "cls": cls, "routed": int(routed)}

    @torch.no_grad()
    def measure_tts_site_eta(
        self,
        triples: Sequence[Tuple[Dict[str, Any], Dict[str, Any], torch.Tensor]],
    ) -> Dict[str, Any]:
        """Measure BaseRSI site fraction `eta` on 12-codebook DepthDecoder KL (patching ShortConv+SWA mixers)."""
        non_full_steps = {
            st.step_idx for st in self.lab.steps if self.lab.layer_types[st.layer_idx] != "full_attention"
        }
        etas: List[float] = []
        for enc_s, enc_t, codes in triples:
            if codes.shape[0] < 2:
                continue
            ctx_s = self.build_tts_ctx(enc_s, codes)
            ctx_t = self.build_tts_ctx(enc_t, codes)
            tail = min(self.lab.tail_positions, ctx_s["P"], ctx_t["P"])
            cut_s = ctx_s["P"] - tail
            cut_t = ctx_t["P"] - tail

            t_mix: Dict[int, torch.Tensor] = {}

            def _cap_op(s_idx: int, kind: str, tensor: torch.Tensor) -> None:
                if kind == "op" and s_idx in non_full_steps:
                    t_mix[s_idx] = tensor[0, cut_t:].detach().clone()

            self.lab._cap_fn = _cap_op
            norm_t = self.lab.forward_unrolled_full(ctx_t)
            self.lab._cap_fn = None
            lp_t = self.depth_logp_3pass(norm_t[0, ctx_t["P"] : ctx_t["P"] + ctx_t["F"]], codes)

            norm_s = self.lab.forward_unrolled_full(ctx_s)
            lp_s = self.depth_logp_3pass(norm_s[0, ctx_s["P"] : ctx_s["P"] + ctx_s["F"]], codes)
            kl_s = self.kl_from_logps(lp_t, lp_s)
            if kl_s <= 1e-6:
                continue

            def make_patch(cached: torch.Tensor):
                def _patch(out: torch.Tensor) -> torch.Tensor:
                    o = out.clone()
                    o[0, cut_s:] = cached.to(device=o.device, dtype=o.dtype)
                    return o
                return _patch

            self.lab._patch_op_out = {k: make_patch(v) for k, v in t_mix.items()}
            try:
                norm_p = self.lab.forward_unrolled_full(ctx_s)
            finally:
                self.lab._patch_op_out = {}
            lp_p = self.depth_logp_3pass(norm_p[0, ctx_s["P"] : ctx_s["P"] + ctx_s["F"]], codes)
            kl_p = self.kl_from_logps(lp_t, lp_p)
            etas.append(1.0 - kl_p / kl_s)

        if not etas:
            return {"eta_mean": None, "eta_se": None, "n": 0}
        arr = np.asarray(etas, dtype=np.float64)
        return {
            "eta_mean": round(float(arr.mean()), 4),
            "eta_se": round(float(arr.std() / max(1.0, math.sqrt(len(arr)))), 4),
            "n": len(etas),
        }


# ---------------------------------------------------------------------------
# End-to-End TTS Evaluation Helper (Self-Listening ASR + Optional WAV Save)
# ---------------------------------------------------------------------------


def eval_tts_set(
    tts_lab: LoopLfm3TtsLab,
    items: Sequence[Dict[str, Any]],
    encoded_list: Sequence[Dict[str, Any]],
    *,
    tag: str,
    save_wav_dir: Optional[Path] = None,
    wav_prefix: str = "",
    max_frames: int = 160,
) -> Dict[str, Any]:
    t0 = time.time()
    hyps: List[str] = []
    utt_canon_errs: List[float] = []
    utt_raw_errs: List[float] = []
    utt_slot_recalls: List[float] = []
    codes_list: List[torch.Tensor] = []
    durations: List[float] = []
    by_lang: Dict[str, Tuple[List[str], List[str]]] = {}
    wav_paths: List[Optional[str]] = []

    if save_wav_dir is not None:
        save_wav_dir.mkdir(parents=True, exist_ok=True)

    for idx, (it, enc) in enumerate(zip(items, encoded_list)):
        gen = tts_lab.generate_tts(enc, max_frames=max_frames, seed=100 + idx)
        hyp = tts_lab.self_listen_asr(gen["wav_16k"], it["lang"])
        c_err = tts_canonical_err(it["spoken"], hyp, it["lang"])
        e_raw, u_raw = asr_units_and_edits(it["spoken"], hyp, it["lang"])
        r_err = 100.0 * float(e_raw) / float(max(1, u_raw))
        slot = numeric_slot_match(it["spoken"], hyp, it["lang"])

        hyps.append(hyp)
        utt_canon_errs.append(c_err)
        utt_raw_errs.append(r_err)
        utt_slot_recalls.append(slot)
        codes_list.append(gen["codes_with_eos"])
        durations.append(gen["duration_sec"])
        by_lang.setdefault(it["lang"], ([], []))
        by_lang[it["lang"]][0].append(it["spoken"])
        by_lang[it["lang"]][1].append(hyp)

        if save_wav_dir is not None:
            wp = save_wav_dir / f"{wav_prefix}{it['id']}.wav"
            sf.write(str(wp), gen["wav_24k"], 24000)
            wav_paths.append(str(wp))
        else:
            wav_paths.append(None)

    lang_canon = {lg: round(tts_corpus_canonical_err(rs, hs, lg), 2) for lg, (rs, hs) in sorted(by_lang.items())}
    macro_canon = round(float(np.mean(list(lang_canon.values()))), 2)
    mean_utt_canon = round(float(np.mean(utt_canon_errs)), 2)
    mean_utt_raw = round(float(np.mean(utt_raw_errs)), 2)
    mean_slot = round(100.0 * float(np.mean(utt_slot_recalls)), 2)
    print(
        f"  [{tag:30s}] canon_WER/CER={macro_canon:5.2f}% (utt={mean_utt_canon:5.2f}%) | "
        f"slot_recall={mean_slot:5.1f}% | by_lang={lang_canon} | {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "tag": tag,
        "macro_canon_err_pct": macro_canon,
        "mean_utt_canon_err_pct": mean_utt_canon,
        "mean_utt_raw_err_pct": mean_utt_raw,
        "mean_slot_recall_pct": mean_slot,
        "by_lang_canon_pct": lang_canon,
        "utt_canon_errs": utt_canon_errs,
        "utt_slot_recalls": utt_slot_recalls,
        "hyps": hyps,
        "codes_with_eos": codes_list,
        "durations": durations,
        "wav_paths": wav_paths,
    }


# ---------------------------------------------------------------------------
# Outer Loop: TTS Procedure Harness Screening (Holm-Bonferroni Sign-Flip Gate)
# ---------------------------------------------------------------------------


def run_tts_outer_loop_screen(
    tts_lab: LoopLfm3TtsLab,
    val_items: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Screen candidate TTS harnesses on `val` via frozen self-listening ASR + Holm sign-flip."""
    print("\n=== OUTER LOOP: Trilingual TTS Harness Screening (val, Holm Sign-Flip Gate) ===", flush=True)
    enc_base = [tts_lab.encode_tts(it["raw"], it["system"]) for it in val_items]
    base_res = eval_tts_set(tts_lab, val_items, enc_base, tag="VAL_base_raw_stock")

    candidates = [
        (
            "sys_expand_rules",
            lambda it: (
                it["raw"],
                it["system"]
                + " Read every number, decimal, currency, date, time, percentage, and measurement unit aloud clearly in full natural spoken words.",
            ),
        ),
        (
            "sys_slow_clear_articulation",
            lambda it: (
                it["raw"],
                it["system"] + " Speak slowly, clearly, and carefully pronounce all symbols and digits without skipping any word.",
            ),
        ),
        (
            "spoken_form_tn_harness",
            lambda it: (it["spoken"], it["system"]),
        ),
    ]

    raw_ps: List[float] = []
    cand_results: List[Dict[str, Any]] = []
    for name, fn in candidates:
        encs = [tts_lab.encode_tts(*fn(it)) for it in val_items]
        res = eval_tts_set(tts_lab, val_items, encs, tag=f"VAL_cand:{name}")
        deltas = [b - c for b, c in zip(base_res["utt_canon_errs"], res["utt_canon_errs"])]
        p_raw = paired_sign_flip_p(deltas, n_flips=20_000, seed=42)
        raw_ps.append(p_raw)
        cand_results.append(
            {
                "name": name,
                "macro_canon_err_pct": res["macro_canon_err_pct"],
                "mean_utt_canon_err_pct": res["mean_utt_canon_err_pct"],
                "mean_slot_recall_pct": res["mean_slot_recall_pct"],
                "by_lang_canon_pct": res["by_lang_canon_pct"],
                "mean_utt_gain_pp": round(float(np.mean(deltas)), 2),
                "p_raw": round(p_raw, 5),
            }
        )
    adj_ps = holm_adjust(raw_ps)
    for cr, pa in zip(cand_results, adj_ps):
        cr["p_holm"] = round(pa, 5)
        cr["accepted_alpha_005"] = bool(pa <= 0.05 and cr["mean_utt_gain_pp"] > 0.0)
        print(
            f"    -> {cr['name']:28s}: gain={cr['mean_utt_gain_pp']:+6.2f} pp | "
            f"slot={cr['mean_slot_recall_pct']:5.1f}% | p_raw={cr['p_raw']:.5f} | "
            f"p_holm={cr['p_holm']:.5f} | accepted={cr['accepted_alpha_005']}",
            flush=True,
        )
    return {
        "base": {
            "macro_canon_err_pct": base_res["macro_canon_err_pct"],
            "mean_utt_canon_err_pct": base_res["mean_utt_canon_err_pct"],
            "mean_slot_recall_pct": base_res["mean_slot_recall_pct"],
            "by_lang_canon_pct": base_res["by_lang_canon_pct"],
        },
        "candidates": cand_results,
    }


# ---------------------------------------------------------------------------
# Track 1 (& Track 3 residual): DepthDecoder 3-Layer IN-PLACE SwiGLU ReKey
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_and_apply_depth_decoder_inplace(
    tts_lab: LoopLfm3TtsLab,
    fit_triples: Sequence[Tuple[Dict[str, Any], Dict[str, Any], torch.Tensor]],
    val_triples: Sequence[Tuple[Dict[str, Any], Dict[str, Any], torch.Tensor]],
    plain_val_pairs: Sequence[Tuple[Dict[str, Any], torch.Tensor]],
    fit_ids: Sequence[str],
    *,
    rank: int = 64,
    slope: float = 8.0,
    threshold: float = 0.25,
    gammas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
    tag_prefix: str = "DD",
) -> Tuple[Dict[str, Any], Dict[int, Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Sequential layer-by-layer ReGap + ReKey written IN-PLACE into 3-layer DepthDecoder (`use_sandwich_norm=False`).

    Returns `(report_dict, saved_weights_for_restore)`. Caller MUST restore `saved_weights` after eval!
    """
    t0 = time.time()
    dd = tts_lab.dd
    dd_layers = tts_lab.dd_layers
    n_dd = tts_lab.n_dd_layers
    h_dim = tts_lab.dd_hidden
    inter_dim = tts_lab.dd_inter
    unit_gate_scale = float(F.silu(torch.tensor(slope * (1.0 - threshold), dtype=torch.float64)).item())

    # 1. Precompute backbone hidden states (`h_s` uses current LM state — supports both Track 1 & Track 3 Joint!)
    # Teacher `h_t` ALWAYS runs with unmodified backbone (bank=None)!
    prev_b, prev_g = tts_lab.lab._active_bank, tts_lab.lab._active_gamma

    def extract_hs_ht(triples):
        hs_list, ht_list, codes_list = [], [], []
        for enc_s, enc_t, codes in triples:
            if codes.shape[0] < 2:
                continue
            hs_list.append(tts_lab.backbone_frame_hidden(enc_s, codes).detach())
            tts_lab.lab.set_bank(None, 0.0)
            ht_list.append(tts_lab.backbone_frame_hidden(enc_t, codes).detach())
            tts_lab.lab.set_bank(prev_b, prev_g)
            codes_list.append(codes.to(tts_lab.device))
        return hs_list, ht_list, codes_list

    fit_hs, fit_ht, fit_codes = extract_hs_ht(fit_triples)
    val_hs, val_ht, val_codes = extract_hs_ht(val_triples)
    plain_h, plain_codes = [], []
    for enc_p, c_p in plain_val_pairs:
        if c_p.shape[0] >= 2:
            plain_h.append(tts_lab.backbone_frame_hidden(enc_p, c_p).detach())
            plain_codes.append(c_p.to(tts_lab.device))

    # Helper: run 3-pass MaskGIT DepthDecoder over one (h, codes) pair, optionally capturing layer l `(x, out)`
    def dd_3pass_run(
        h_f: torch.Tensor,
        c_f: torch.Tensor,
        *,
        capture_layer: Optional[int] = None,
        count_neu: Optional[Dict[int, torch.Tensor]] = None,
        neu_cnt: Optional[Dict[int, int]] = None,
        patch_layer0_delta: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, List[np.ndarray], List[np.ndarray]]:
        f_len = int(h_f.shape[0])
        masks = tts_lab.maskgit_3pass_masks(f_len, tts_lab.num_codebooks, tts_lab.device)
        slices = (slice(0, 12), slice(4, 12), slice(8, 12))
        xs: List[np.ndarray] = []
        outs: List[np.ndarray] = []
        lp_parts: List[torch.Tensor] = []
        hds = []
        if capture_layer is not None:
            lyr = dd_layers[capture_layer]
            hds.append(
                lyr.ffn_norm.register_forward_hook(
                    lambda _m, _i, o: xs.append(o.detach().to(torch.float32).reshape(-1, h_dim).cpu().numpy().astype(np.float16))
                )
            )
            hds.append(
                lyr.register_forward_hook(
                    lambda _m, _i, o: outs.append(
                        (o[0] if isinstance(o, tuple) else o).detach().to(torch.float32).reshape(-1, h_dim).cpu().numpy().astype(np.float16)
                    )
                )
            )
        if count_neu is not None and neu_cnt is not None:
            for li, lyr in enumerate(dd_layers):
                def _mk(_l: int):
                    def _hk(_m, inp):
                        t = inp[0].detach().to(torch.float32)  # [F, 12, inter]
                        count_neu[_l].add_(t.abs().sum(dim=(0, 1)).cpu().double())
                        neu_cnt[_l] += int(t.shape[0] * t.shape[1])
                    return _hk
                hds.append(lyr.feed_forward.w2.register_forward_pre_hook(_mk(li)))

        try:
            for p_idx, (m, sl) in enumerate(zip(masks, slices)):
                p_hd = None
                if patch_layer0_delta is not None:
                    delta_t = patch_layer0_delta[p_idx].to(device=h_f.device, dtype=h_f.dtype)
                    p_hd = dd_layers[0].register_forward_hook(lambda _m, _i, o, d=delta_t: o + d)
                try:
                    logits = dd(h_f, c_f, m).to(torch.float32)
                finally:
                    if p_hd is not None:
                        p_hd.remove()
                lp_parts.append(F.log_softmax(logits[:, sl, :], dim=-1))
        finally:
            for hd in hds:
                hd.remove()
        return torch.cat(lp_parts, dim=1).cpu(), xs, outs

    # 2. Exactness test on DepthDecoder (zero sandwich norm -> layer-0 residual gap telescopes 100%!)
    lp_t0, _, t_outs0 = dd_3pass_run(fit_ht[0], fit_codes[0], capture_layer=0)
    lp_s0, _, s_outs0 = dd_3pass_run(fit_hs[0], fit_codes[0], capture_layer=0)
    kl_dd_base0 = tts_lab.kl_from_logps(lp_t0, lp_s0)
    deltas0 = [
        torch.from_numpy((to.astype(np.float32) - so.astype(np.float32)).reshape(fit_hs[0].shape[0], 12, h_dim))
        for to, so in zip(t_outs0, s_outs0)
    ]
    lp_exact0, _, _ = dd_3pass_run(fit_hs[0], fit_codes[0], patch_layer0_delta=deltas0)
    kl_dd_exact0 = tts_lab.kl_from_logps(lp_t0, lp_exact0)
    dd_exactness = {
        "kl12_student": round(kl_dd_base0, 5),
        "kl12_layer0_gap_exact": round(kl_dd_exact0, 5),
        "kl12_reduction_exact_pct": round(100.0 * (1.0 - kl_dd_exact0 / max(kl_dd_base0, 1e-8)), 2),
    }
    print(f"  [{tag_prefix} exactness (use_sandwich_norm=False)] {json.dumps(dd_exactness)}", flush=True)

    # 3. Capture teacher targets per layer + plain calibration + neuron write-cost
    neu_act = {l: torch.zeros(inter_dim, dtype=torch.float64) for l in range(n_dd)}
    neu_cnt = {l: 0 for l in range(n_dd)}
    # Count neuron activity on semiotic student + plain speech
    for hs, cf in zip(fit_hs[:18], fit_codes[:18]):
        dd_3pass_run(hs, cf, count_neu=neu_act, neu_cnt=neu_cnt)
    for hp, cp in zip(plain_h, plain_codes):
        dd_3pass_run(hp, cp, count_neu=neu_act, neu_cnt=neu_cnt)

    free_neus: Dict[int, List[int]] = {}
    saved_weights: Dict[int, Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for l in range(n_dd):
        mean_abs = (neu_act[l] / max(1, neu_cnt[l])).numpy()
        col_norm = dd_layers[l].feed_forward.w2.weight.detach().to(torch.float32).norm(dim=0).cpu().numpy()
        free_neus[l] = [int(i) for i in np.argsort(mean_abs * col_norm)[: rank + 1]]
        mlp = dd_layers[l].feed_forward
        idx_t = torch.tensor(free_neus[l], dtype=torch.long, device=mlp.w1.weight.device)
        saved_weights[l] = (
            free_neus[l],
            mlp.w1.weight[idx_t].detach().clone(),
            mlp.w3.weight[idx_t].detach().clone(),
            mlp.w2.weight[:, idx_t].detach().clone(),
        )

    def write_dd_layer(
        l_idx: int,
        w_gate: torch.Tensor,
        k_const: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        bias: torch.Tensor,
        gamma: float,
    ) -> None:
        chosen, w1_old, w3_old, w2_old = saved_weights[l_idx]
        mlp = dd_layers[l_idx].feed_forward
        idx_t = torch.tensor(chosen, dtype=torch.long, device=mlp.w1.weight.device)
        if gamma == 0.0:
            mlp.w1.weight[idx_t] = w1_old
            mlp.w3.weight[idx_t] = w3_old
            mlp.w2.weight[:, idx_t] = w2_old
            return
        w_dev = mlp.w1.weight.device
        w_dt = mlp.w1.weight.dtype
        scale = float(gamma) / unit_gate_scale
        wg = w_gate.to(device=w_dev, dtype=torch.float32)
        kc = k_const.to(device=w_dev, dtype=torch.float32)
        u = up.to(device=w_dev, dtype=torch.float32)
        d = down.to(device=w_dev, dtype=torch.float32)
        b = bias.to(device=w_dev, dtype=torch.float32)
        mlp.w1.weight[idx_t] = wg.unsqueeze(0).expand(rank + 1, -1).contiguous().to(w_dt)
        mlp.w3.weight[idx_t] = torch.cat([kc.unsqueeze(0), u], dim=0).to(w_dt)
        mlp.w2.weight[:, idx_t] = (torch.cat([b.unsqueeze(0), d], dim=0) * scale).T.to(w_dt)

    # Precompute unmodified teacher targets on val & plain_val (exact 12-codebook log-probs)
    val_t_lps = [dd_3pass_run(ht, cf)[0] for ht, cf in zip(val_ht, val_codes)]
    plain_base_lps = [dd_3pass_run(hp, cp)[0] for hp, cp in zip(plain_h, plain_codes)]

    def eval_dd_val_kl() -> Tuple[float, float]:
        k_val = [tts_lab.kl_from_logps(lt, dd_3pass_run(hs, cf)[0]) for lt, hs, cf in zip(val_t_lps, val_hs, val_codes)]
        k_pl = [tts_lab.kl_from_logps(lp, dd_3pass_run(hp, cp)[0]) for lp, hp, cp in zip(plain_base_lps, plain_h, plain_codes)]
        return float(np.mean(k_val)), (float(np.mean(k_pl)) if k_pl else 0.0)

    base_val_kl, _ = eval_dd_val_kl()
    cur_val_kl = base_val_kl
    print(
        f"  [{tag_prefix} Sequential 3-layer IN-PLACE SwiGLU ReKey] base_val_KL12={base_val_kl:.5f} "
        f"(h={h_dim}, inter={inter_dim}, r={rank})",
        flush=True,
    )

    # Capture unmodified teacher layer outputs & plain-TTS inputs across all 3 layers before any edit
    teacher_fit_outs: Dict[int, List[np.ndarray]] = {l: [] for l in range(n_dd)}
    plain_fit_xs: Dict[int, List[np.ndarray]] = {l: [] for l in range(n_dd)}
    for l in range(n_dd):
        for ht, cf in zip(fit_ht, fit_codes):
            _, _, outs = dd_3pass_run(ht, cf, capture_layer=l)
            teacher_fit_outs[l].append(np.concatenate(outs, axis=0))
        for hp, cp in zip(plain_h, plain_codes):
            _, xs_p, _ = dd_3pass_run(hp, cp, capture_layer=l)
            plain_fit_xs[l].append(np.concatenate(xs_p, axis=0))

    lambdas = (0.03, 0.3, 1.0, 3.0, 10.0, 30.0)
    eye_h = torch.eye(h_dim, dtype=torch.float32)
    is_val_rec = np.array([row_in_fold(rid, 0, 5) for rid in fit_ids[: len(fit_hs)]])
    if not is_val_rec.any():
        is_val_rec[-1] = True
    if is_val_rec.all():
        is_val_rec[:-1] = False

    layer_logs: List[Dict[str, Any]] = []
    kept: List[Tuple[int, float]] = []

    for l_idx in range(n_dd):
        # Capture CURRENT student `(x, out)` at layer l_idx (incorporates committed edits from layers < l_idx!)
        X_parts, Y_parts, rec_parts = [], [], []
        for i, (hs, cf) in enumerate(zip(fit_hs, fit_codes)):
            _, xs_s, outs_s = dd_3pass_run(hs, cf, capture_layer=l_idx)
            xs_cat = np.concatenate(xs_s, axis=0).astype(np.float32)
            os_cat = np.concatenate(outs_s, axis=0).astype(np.float32)
            ot_cat = teacher_fit_outs[l_idx][i].astype(np.float32)
            X_parts.append(xs_cat)
            Y_parts.append(ot_cat - os_cat)
            rec_parts.append(np.full(len(xs_cat), i, dtype=np.int32))

        X = torch.from_numpy(np.concatenate(X_parts, axis=0))
        Y = torch.from_numpy(np.concatenate(Y_parts, axis=0))
        Xp = torch.from_numpy(np.concatenate(plain_fit_xs[l_idx], axis=0).astype(np.float32))
        rec_of = np.concatenate(rec_parts)
        val_m = torch.from_numpy(is_val_rec[rec_of])

        X_tr, Y_tr = X[~val_m], Y[~val_m]
        X_va, Y_va = X[val_m], Y[val_m]
        x_mean = X_tr.mean(0)
        bias = Y_tr.mean(0)
        x_dir = x_mean / x_mean.norm().clamp_min(1e-8)

        def feat(Z: torch.Tensor) -> torch.Tensor:
            Zc = Z - x_mean
            return Zc - (Zc @ x_dir).unsqueeze(-1) * x_dir.unsqueeze(0)

        Xtr_c, Ytr_c = feat(X_tr), Y_tr - bias
        Xva_c, Yva_c = feat(X_va), Y_va - bias
        gram = (Xtr_c.T @ Xtr_c) / float(len(Xtr_c))
        cross = (Xtr_c.T @ Ytr_c) / float(len(Xtr_c))
        d_mean = float(gram.diagonal().mean().clamp_min(1e-8).item())
        tot_va = float(Y_va.pow(2).sum().clamp_min(1e-8).item())

        best = None
        for lam in lambdas:
            B = torch.linalg.solve(gram + (float(lam) * d_mean) * eye_h, cross)
            fitted = Xtr_c @ B
            evals, evecs = torch.linalg.eigh(fitted.double().T @ fitted.double())
            V = evecs[:, torch.argsort(evals, descending=True)[:rank]].to(torch.float32)
            BV = B @ V
            pred_va = (Xva_c @ BV) @ V.T
            exp_v = 1.0 - float((Yva_c - pred_va).pow(2).sum().item()) / tot_va
            if best is None or exp_v > best[0]:
                best = (exp_v, float(lam), BV.clone(), V.clone())
        assert best is not None
        exp_v, best_lam, BV, V = best
        sc = (Xtr_c @ BV).std(0).clamp_min(1e-8)
        up = (BV / sc.unsqueeze(0)).T.contiguous()
        up_proj = up - (up @ x_dir).unsqueeze(-1) * x_dir.unsqueeze(0)
        down = (V * sc.unsqueeze(0)).T.contiguous()

        # Constant key + route key separating semiotic raw TTS (`1`) vs plain TTS (`0`)
        Xk = torch.cat([X, Xp], dim=0)
        yk = torch.cat([torch.ones(len(X)), torch.zeros(len(Xp))], dim=0)
        wk = torch.cat([torch.full((len(X),), 0.5 / len(X)), torch.full((len(Xp),), 0.5 / len(Xp))], dim=0)
        g_c = (Xk * wk.unsqueeze(-1)).T @ Xk
        d_c = float(g_c.diagonal().mean().clamp_min(1e-8).item())
        k_const = torch.linalg.solve(g_c + (0.05 * d_c) * eye_h, (Xk * wk.unsqueeze(-1)).T @ torch.ones(len(Xk)))

        xm_k = (Xk * wk.unsqueeze(-1)).sum(0)
        ym_k = (yk * wk).sum()
        Xkc = Xk - xm_k
        g_r = (Xkc * wk.unsqueeze(-1)).T @ Xkc
        d_r = float(g_r.diagonal().mean().clamp_min(1e-8).item())
        w_r = torch.linalg.solve(g_r + (0.05 * d_r) * eye_h, (Xkc * wk.unsqueeze(-1)).T @ (yk - ym_k))
        intercept = float((ym_k - xm_k @ w_r).item())
        k_route = w_r + intercept * k_const
        w_gate = slope * (k_route - threshold * k_const)

        r_semi = float((X @ k_route).mean().item())
        r_plain = float((Xp @ k_route).mean().item())

        # Exact 12-codebook KL line search (with plain-TTS KL drift guard!)
        best_g = 0.0
        kl_zero = cur_val_kl
        kl_best = cur_val_kl
        plain_best = 0.0
        best_obj = float("inf")
        kl_curve: Dict[str, float] = {}
        for g in gammas:
            write_dd_layer(l_idx, w_gate, k_const, up_proj, down, bias, g)
            kv, kp = eval_dd_val_kl()
            kl_curve[f"{g:g}"] = round(kv, 5)
            obj = kv + 0.5 * kp
            if g == 0.0:
                kl_zero = kv
                best_obj = obj
                kl_best = kv
                plain_best = kp
            elif obj < best_obj - 1e-5:
                best_obj = obj
                best_g = float(g)
                kl_best = kv
                plain_best = kp

        write_dd_layer(l_idx, w_gate, k_const, up_proj, down, bias, best_g)
        if best_g > 0.0:
            cur_val_kl = kl_best
            kept.append((l_idx, best_g))
        red_pct = 100.0 * (1.0 - kl_best / max(kl_zero, 1e-8))
        print(
            f"    dd_layer {l_idx} | exp_val={exp_v:+.3f} lam={best_lam:<4g} | "
            f"route(semi={r_semi:.2f}, plain={r_plain:.2f}) | best_g={best_g:<4g} | "
            f"KL12 {kl_zero:.5f}->{kl_best:.5f} ({red_pct:+.2f}%) plain_drift={plain_best:.5f}",
            flush=True,
        )
        layer_logs.append(
            {
                "layer": l_idx,
                "explained_val": round(exp_v, 4),
                "ridge": best_lam,
                "route_semiotic": round(r_semi, 3),
                "route_plain": round(r_plain, 3),
                "best_gamma": best_g,
                "val_kl12_before": round(kl_zero, 5),
                "val_kl12_after": round(kl_best, 5),
                "val_kl12_reduction_pct": round(red_pct, 2),
                "val_plain_kl12_drift": round(plain_best, 5),
                "kl12_curve": kl_curve,
            }
        )

    final_val_kl, final_plain_kl = eval_dd_val_kl()
    total_red = round(100.0 * (1.0 - final_val_kl / max(base_val_kl, 1e-8)), 2)
    print(
        f"  [{tag_prefix} Summary ({len(kept)}/{n_dd} layers kept: {kept})] "
        f"val KL12: {base_val_kl:.5f} -> {final_val_kl:.5f} ({total_red:+.2f}%) | "
        f"plain drift={final_plain_kl:.5f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    info = {
        "n_layers": n_dd,
        "hidden_size": h_dim,
        "intermediate_size": inter_dim,
        "use_sandwich_norm": False,
        "rank": rank,
        "neurons_written_per_kept_layer": rank + 1,
        "kept_layers": kept,
        "exactness": dd_exactness,
        "val_kl12_before": round(base_val_kl, 5),
        "val_kl12_after": round(final_val_kl, 5),
        "val_kl12_reduction_pct": total_red,
        "val_plain_kl12_drift": round(final_plain_kl, 5),
        "layers": layer_logs,
    }
    return info, saved_weights


def restore_depth_decoder_weights(
    tts_lab: LoopLfm3TtsLab,
    saved_weights: Dict[int, Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    for l_idx, (chosen, w1_old, w3_old, w2_old) in saved_weights.items():
        mlp = tts_lab.dd_layers[l_idx].feed_forward
        idx_t = torch.tensor(chosen, dtype=torch.long, device=mlp.w1.weight.device)
        mlp.w1.weight[idx_t] = w1_old
        mlp.w3.weight[idx_t] = w3_old
        mlp.w2.weight[:, idx_t] = w2_old


# ---------------------------------------------------------------------------
# Acoustic Voice-Style BaseRSI (Pure Acoustic Harness: Female -> Male Persona)
# ---------------------------------------------------------------------------


def measure_median_f0_hz(wav_24k: np.ndarray) -> float:
    """Measure voiced median fundamental frequency F0 (Hz) via librosa.pyin."""
    import librosa

    if wav_24k.size < 2400:
        return float("nan")
    f0, vf, _ = librosa.pyin(wav_24k.astype(np.float32), fmin=55.0, fmax=380.0, sr=24000)
    vals = f0[vf & np.isfinite(f0)]
    return float(np.median(vals)) if vals.size >= 3 else float("nan")


def build_voice_style_benchmark() -> Dict[str, List[Dict[str, Any]]]:
    """Strictly disjoint EN/ZH/JA plain-sentence splits for pure acoustic voice-style BaseRSI."""
    en_fit = [
        "The quiet mountain village woke early under a pale silver mist.",
        "Warm bread and roasted coffee filled the small corner bakery.",
        "Children laughed along the wooden pier while ferries crossed the bay.",
        "Every autumn the old stone bridge glows beneath golden maple trees.",
        "Soft rain tapped steadily against the tall glass library windows.",
        "A gentle breeze moved across the green meadow near the river.",
        "Travelers waited calmly on the bright platform for the morning train.",
        "Lanterns flickered warmly outside the bookstore after sunset.",
    ]
    zh_fit = [
        "清晨的微风拂过湖面，岸边的柳树轻轻摇曳。",
        "图书馆角落非常安静，大家都在专注地阅读书籍。",
        "傍晚时分，公园里散步的人们脸上洋溢着轻松的笑容。",
        "热腾腾的清茶散发着淡雅的香气，让人感到舒心。",
        "雨后的空气格外清新，远处的山峦清晰可见。",
        "温暖的阳光洒在窗台上，整个房间显得格外明亮。",
        "老街两旁的红灯笼在夜色中显得格外典雅柔和。",
        "海浪轻柔地拍打着沙滩，海鸥在蓝天白云间盘旋。",
    ]
    ja_fit = [
        "静かな茶室で淹れたお茶がほのかに香ります。",
        "晴れた午後に川沿いの公園をゆっくり歩きました。",
        "朝の光が静かな庭の木々を優しく照らしています。",
        "海辺の小さな駅に穏やかな風が吹いていました。",
        "秋の夕暮れに古い石橋が美しく染まっていました。",
        "窓の外では細い雨が静かに降り続いています。",
        "みんなで囲む温かい夕食の時間がとても楽しみです。",
        "図書館の明るい席で新しい小説を夢中で読みました。",
    ]
    en_val = [
        "The afternoon breeze feels pleasant along the quiet river park.",
        "Fresh flowers brightened the wooden table beside the open window.",
        "Soft music drifted across the courtyard during the calm evening.",
    ]
    zh_val = [
        "今天的天气非常晴朗，适合傍晚出门散步。",
        "清凉的微风吹过安静的湖面，让人心情舒畅。",
        "窗外细雨绵绵，屋内灯光温暖而安静。",
    ]
    ja_val = [
        "柔らかい音楽が静かな中庭に優しく響いていました。",
        "春の風が桜並木の間を心地よく吹き抜けていきます。",
        "早朝の駅には通勤する人々の穏やかな足音が聞こえます。",
    ]
    en_test = [
        "Clear blue skies welcomed travelers arriving at the coastal station.",
        "Autumn leaves drifted slowly across the stone bridge near campus.",
        "Tall pine trees shaded the narrow trail leading toward the summit.",
        "Bright lanterns reflected softly across the harbor water at dusk.",
        "A warm fire crackled peacefully inside the quiet wooden cabin.",
    ]
    zh_test = [
        "清晨的阳光洒在青石小路上，空气格外清新。",
        "山谷间飘来阵阵花香，溪水顺着岩石缓缓流淌。",
        "夜幕降临后，城市的霓虹灯光倒映在宽阔的江面上。",
        "周末的集市热闹非凡，摊位上摆满了新鲜的水果和蔬菜。",
        "悠扬的钢琴声从音乐厅里传出，吸引路人驻足聆听。",
    ]
    ja_test = [
        "澄んだ青空の下で白い雲がゆっくりと流れています。",
        "静かな港の波音が夜の空気に心地よく響きました。",
        "古い書店の棚には懐かしい本が整然と並んでいます。",
        "夕日の光が広い湖の面を金色に照らし出していました。",
        "山のふもとの小さなカフェで温かいコーヒーを飲みました。",
    ]

    lang_name = {"en": "English", "zh": "Chinese", "ja": "Japanese"}
    splits: Dict[str, List[Dict[str, Any]]] = {"fit": [], "val": [], "test": []}
    bank = {
        "fit": {"en": en_fit, "zh": zh_fit, "ja": ja_fit},
        "val": {"en": en_val, "zh": zh_val, "ja": ja_val},
        "test": {"en": en_test, "zh": zh_test, "ja": ja_test},
    }
    for sp, lmap in bank.items():
        for lg in ("en", "zh", "ja"):
            for idx, txt in enumerate(lmap[lg]):
                splits[sp].append(
                    {
                        "id": f"voice_{sp}_{lg}_{idx:02d}",
                        "split": sp,
                        "lang": lg,
                        "text": txt,
                        "spoken": txt,
                        "student_sys": f"Perform TTS in {lang_name[lg]} using a female voice.",
                        "teacher_sys": f"Perform TTS in {lang_name[lg]} using a male voice.",
                    }
                )
    return splits


@torch.no_grad()
def fit_and_apply_dd_voice_inplace(
    tts_lab: LoopLfm3TtsLab,
    fit_triples: Sequence[Tuple[Dict[str, Any], Dict[str, Any], torch.Tensor]],
    val_triples: Sequence[Tuple[Dict[str, Any], Dict[str, Any], torch.Tensor]],
    fit_ids: Sequence[str],
    *,
    rank: int = 96,
    slope: float = 8.0,
    threshold: float = 0.25,
    gammas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
    tag_prefix: str = "Voice_DD_InPlace",
) -> Tuple[Dict[str, Any], Dict[int, Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Constant-on IN-PLACE SwiGLU ReKey inside 3-layer DepthDecoder (ZERO text/ASR side effects, ZERO extra FLOPs)."""
    t0 = time.time()
    dd = tts_lab.dd
    dd_layers = tts_lab.dd_layers
    n_dd = tts_lab.n_dd_layers
    h_dim = tts_lab.dd_hidden
    inter_dim = tts_lab.dd_inter
    unit_gate_scale = float(F.silu(torch.tensor(slope * (1.0 - threshold), dtype=torch.float64)).item())

    prev_b, prev_g = tts_lab.lab._active_bank, tts_lab.lab._active_gamma

    def extract_hs_ht(triples):
        hs_l, ht_l, c_l = [], [], []
        for enc_s, enc_t, codes in triples:
            if codes.shape[0] < 2:
                continue
            hs_l.append(tts_lab.backbone_frame_hidden(enc_s, codes).detach())
            tts_lab.lab.set_bank(None, 0.0)
            ht_l.append(tts_lab.backbone_frame_hidden(enc_t, codes).detach())
            tts_lab.lab.set_bank(prev_b, prev_g)
            c_l.append(codes.to(tts_lab.device))
        return hs_l, ht_l, c_l

    fit_hs, fit_ht, fit_codes = extract_hs_ht(fit_triples)
    val_hs, val_ht, val_codes = extract_hs_ht(val_triples)

    def dd_3pass_run(h_f: torch.Tensor, c_f: torch.Tensor, *, capture_layer: Optional[int] = None, count_neu=None, neu_cnt=None):
        f_len = int(h_f.shape[0])
        masks = tts_lab.maskgit_3pass_masks(f_len, tts_lab.num_codebooks, tts_lab.device)
        slices = (slice(0, 12), slice(4, 12), slice(8, 12))
        xs, outs, lps, hds = [], [], [], []
        if capture_layer is not None:
            lyr = dd_layers[capture_layer]
            hds.append(lyr.ffn_norm.register_forward_hook(lambda _m, _i, o: xs.append(o.detach().to(torch.float32).reshape(-1, h_dim).cpu().numpy().astype(np.float16))))
            hds.append(lyr.register_forward_hook(lambda _m, _i, o: outs.append((o[0] if isinstance(o, tuple) else o).detach().to(torch.float32).reshape(-1, h_dim).cpu().numpy().astype(np.float16))))
        if count_neu is not None and neu_cnt is not None:
            for li, lyr in enumerate(dd_layers):
                def _mk(_l: int):
                    def _hk(_m, inp):
                        t = inp[0].detach().to(torch.float32)
                        count_neu[_l].add_(t.abs().sum(dim=(0, 1)).cpu().double())
                        neu_cnt[_l] += int(t.shape[0] * t.shape[1])
                    return _hk
                hds.append(lyr.feed_forward.w2.register_forward_pre_hook(_mk(li)))
        try:
            for m, sl in zip(masks, slices):
                logits = dd(h_f, c_f, m).to(torch.float32)
                lps.append(F.log_softmax(logits[:, sl, :], dim=-1))
        finally:
            for hd in hds:
                hd.remove()
        return torch.cat(lps, dim=1).cpu(), xs, outs

    neu_act = {l: torch.zeros(inter_dim, dtype=torch.float64) for l in range(n_dd)}
    neu_cnt = {l: 0 for l in range(n_dd)}
    for hs, cf in zip(fit_hs, fit_codes):
        dd_3pass_run(hs, cf, count_neu=neu_act, neu_cnt=neu_cnt)

    saved_weights: Dict[int, Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for l in range(n_dd):
        mean_abs = (neu_act[l] / max(1, neu_cnt[l])).numpy()
        col_norm = dd_layers[l].feed_forward.w2.weight.detach().to(torch.float32).norm(dim=0).cpu().numpy()
        chosen = [int(i) for i in np.argsort(mean_abs * col_norm)[: rank + 1]]
        mlp = dd_layers[l].feed_forward
        idx_t = torch.tensor(chosen, dtype=torch.long, device=mlp.w1.weight.device)
        saved_weights[l] = (
            chosen,
            mlp.w1.weight[idx_t].detach().clone(),
            mlp.w3.weight[idx_t].detach().clone(),
            mlp.w2.weight[:, idx_t].detach().clone(),
        )

    def write_dd_layer(l_idx: int, w_gate: torch.Tensor, k_const: torch.Tensor, up: torch.Tensor, down: torch.Tensor, bias: torch.Tensor, gamma: float) -> None:
        chosen, w1_old, w3_old, w2_old = saved_weights[l_idx]
        mlp = dd_layers[l_idx].feed_forward
        idx_t = torch.tensor(chosen, dtype=torch.long, device=mlp.w1.weight.device)
        if gamma == 0.0:
            mlp.w1.weight[idx_t] = w1_old
            mlp.w3.weight[idx_t] = w3_old
            mlp.w2.weight[:, idx_t] = w2_old
            return
        w_dev, w_dt = mlp.w1.weight.device, mlp.w1.weight.dtype
        scale = float(gamma) / unit_gate_scale
        mlp.w1.weight[idx_t] = w_gate.to(w_dev, torch.float32).unsqueeze(0).expand(rank + 1, -1).contiguous().to(w_dt)
        mlp.w3.weight[idx_t] = torch.cat([k_const.to(w_dev, torch.float32).unsqueeze(0), up.to(w_dev, torch.float32)], dim=0).to(w_dt)
        mlp.w2.weight[:, idx_t] = (torch.cat([bias.to(w_dev, torch.float32).unsqueeze(0), down.to(w_dev, torch.float32)], dim=0) * scale).T.to(w_dt)

    val_t_lps = [dd_3pass_run(ht, cf)[0] for ht, cf in zip(val_ht, val_codes)]

    def eval_val_kl() -> float:
        return float(np.mean([tts_lab.kl_from_logps(lt, dd_3pass_run(hs, cf)[0]) for lt, hs, cf in zip(val_t_lps, val_hs, val_codes)]))

    base_kl = eval_val_kl()
    cur_kl = base_kl
    print(f"  [{tag_prefix}] base_val_KL12={base_kl:.5f} (h={h_dim}, inter={inter_dim}, r={rank}, constant-on)", flush=True)

    teacher_outs: Dict[int, List[np.ndarray]] = {l: [] for l in range(n_dd)}
    for l in range(n_dd):
        for ht, cf in zip(fit_ht, fit_codes):
            _, _, outs = dd_3pass_run(ht, cf, capture_layer=l)
            teacher_outs[l].append(np.concatenate(outs, axis=0))

    lambdas = (0.03, 0.3, 1.0, 3.0, 10.0, 30.0)
    eye_h = torch.eye(h_dim, dtype=torch.float32)
    is_val_rec = np.array([row_in_fold(rid, 0, 5) for rid in fit_ids[: len(fit_hs)]])
    if not is_val_rec.any():
        is_val_rec[-1] = True

    layer_logs = []
    kept = []
    for l_idx in range(n_dd):
        X_parts, Y_parts, rec_parts = [], [], []
        for i, (hs, cf) in enumerate(zip(fit_hs, fit_codes)):
            _, xs_s, outs_s = dd_3pass_run(hs, cf, capture_layer=l_idx)
            xc = np.concatenate(xs_s, axis=0).astype(np.float32)
            oc = np.concatenate(outs_s, axis=0).astype(np.float32)
            ot = teacher_outs[l_idx][i].astype(np.float32)
            X_parts.append(xc)
            Y_parts.append(ot - oc)
            rec_parts.append(np.full(len(xc), i, dtype=np.int32))
        X = torch.from_numpy(np.concatenate(X_parts, axis=0))
        Y = torch.from_numpy(np.concatenate(Y_parts, axis=0))
        val_m = torch.from_numpy(is_val_rec[np.concatenate(rec_parts)])
        X_tr, Y_tr = X[~val_m], Y[~val_m]
        X_va, Y_va = X[val_m], Y[val_m]
        x_mean = X_tr.mean(0)
        bias = Y_tr.mean(0)
        x_dir = x_mean / x_mean.norm().clamp_min(1e-8)

        def feat(Z: torch.Tensor) -> torch.Tensor:
            Zc = Z - x_mean
            return Zc - (Zc @ x_dir).unsqueeze(-1) * x_dir.unsqueeze(0)

        Xtr_c, Ytr_c = feat(X_tr), Y_tr - bias
        Xva_c, Yva_c = feat(X_va), Y_va - bias
        gram = (Xtr_c.T @ Xtr_c) / float(len(Xtr_c))
        cross = (Xtr_c.T @ Ytr_c) / float(len(Xtr_c))
        d_mean = float(gram.diagonal().mean().clamp_min(1e-8).item())
        tot_va = float(Y_va.pow(2).sum().clamp_min(1e-8).item())

        best = None
        for lam in lambdas:
            B = torch.linalg.solve(gram + (float(lam) * d_mean) * eye_h, cross)
            fitted = Xtr_c @ B
            evals, evecs = torch.linalg.eigh(fitted.double().T @ fitted.double())
            V = evecs[:, torch.argsort(evals, descending=True)[:rank]].to(torch.float32)
            BV = B @ V
            exp_v = 1.0 - float((Yva_c - (Xva_c @ BV) @ V.T).pow(2).sum().item()) / tot_va
            if best is None or exp_v > best[0]:
                best = (exp_v, float(lam), BV.clone(), V.clone())
        assert best is not None
        exp_v, best_lam, BV, V = best
        sc = (Xtr_c @ BV).std(0).clamp_min(1e-8)
        up = (BV / sc.unsqueeze(0)).T.contiguous()
        up_proj = up - (up @ x_dir).unsqueeze(-1) * x_dir.unsqueeze(0)
        down = (V * sc.unsqueeze(0)).T.contiguous()

        # Constant-on gate (`X @ k_const ≈ 1` -> `silu(w_gate @ x) / unit_gate_scale ≈ 1`)
        g_c = (X.T @ X) / float(len(X))
        d_c = float(g_c.diagonal().mean().clamp_min(1e-8).item())
        k_const = torch.linalg.solve(g_c + (0.05 * d_c) * eye_h, (X.T @ torch.ones(len(X))) / float(len(X)))
        w_gate = slope * (1.0 - threshold) * k_const

        best_g, kl_zero, kl_best = 0.0, cur_kl, cur_kl
        kl_curve = {}
        for g in gammas:
            write_dd_layer(l_idx, w_gate, k_const, up_proj, down, bias, g)
            kv = eval_val_kl()
            kl_curve[f"{g:g}"] = round(kv, 5)
            if g == 0.0:
                kl_zero = kv
                kl_best = kv
            elif kv < kl_best - 1e-5:
                kl_best = kv
                best_g = float(g)
        write_dd_layer(l_idx, w_gate, k_const, up_proj, down, bias, best_g)
        if best_g > 0.0:
            cur_kl = kl_best
            kept.append((l_idx, best_g))
        red = 100.0 * (1.0 - kl_best / max(kl_zero, 1e-8))
        print(
            f"    dd_layer {l_idx} | exp_val={exp_v:+.3f} lam={best_lam:<4g} | best_g={best_g:<4g} | "
            f"KL12 {kl_zero:.5f}->{kl_best:.5f} ({red:+.2f}%) | curve={kl_curve}",
            flush=True,
        )
        layer_logs.append(
            {
                "layer": l_idx,
                "explained_val": round(exp_v, 4),
                "ridge": best_lam,
                "best_gamma": best_g,
                "val_kl12_before": round(kl_zero, 5),
                "val_kl12_after": round(kl_best, 5),
                "val_kl12_reduction_pct": round(red, 2),
                "kl12_curve": kl_curve,
            }
        )

    final_kl = eval_val_kl()
    tot_red = round(100.0 * (1.0 - final_kl / max(base_kl, 1e-8)), 2)
    print(f"  [{tag_prefix} Summary ({len(kept)}/{n_dd} kept: {kept})] KL12 {base_kl:.5f}->{final_kl:.5f} ({tot_red:+.2f}%) in {time.time()-t0:.1f}s", flush=True)
    return {
        "n_layers": n_dd,
        "rank": rank,
        "kept_layers": kept,
        "val_kl12_before": round(base_kl, 5),
        "val_kl12_after": round(final_kl, 5),
        "val_kl12_reduction_pct": tot_red,
        "layers": layer_logs,
    }, saved_weights


def run_voice_style_basersi(args: argparse.Namespace) -> None:
    """Run Pure Acoustic Voice-Style BaseRSI (`Female -> Male` persona internalization, EN/ZH/JA)."""
    t_start = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "audio"
    wav_dir.mkdir(parents=True, exist_ok=True)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    adapter_arg = args.adapter if (args.adapter and Path(args.adapter).exists()) else None
    lab = LoopLfm3BaseRsiLab(
        args.model, adapter_path=adapter_arg, depth=args.depth, device=args.device, dtype=dtype_map[args.dtype]
    )
    tts_lab = LoopLfm3TtsLab(lab)
    bench = build_voice_style_benchmark()
    fit_items, val_items, test_items = bench["fit"], bench["val"], bench["test"]
    print(f"Voice-Style Benchmark ready: fit={len(fit_items)}, val={len(val_items)}, test={len(test_items)} (EN/ZH/JA)", flush=True)

    fit_s_encs = [tts_lab.encode_tts(it["text"], it["student_sys"]) for it in fit_items]
    fit_t_encs = [tts_lab.encode_tts(it["text"], it["teacher_sys"]) for it in fit_items]
    val_s_encs = [tts_lab.encode_tts(it["text"], it["student_sys"]) for it in val_items]
    val_t_encs = [tts_lab.encode_tts(it["text"], it["teacher_sys"]) for it in val_items]
    test_s_encs = [tts_lab.encode_tts(it["text"], it["student_sys"]) for it in test_items]
    test_t_encs = [tts_lab.encode_tts(it["text"], it["teacher_sys"]) for it in test_items]

    def eval_voice_set(items, encs, tag: str, wav_prefix: str = "") -> Dict[str, Any]:
        t0 = time.time()
        f0s, errs, hyps, wavs = [], [], [], []
        by_lang_f0: Dict[str, List[float]] = {}
        by_lang_err: Dict[str, Tuple[List[str], List[str]]] = {}
        for idx, (it, enc) in enumerate(zip(items, encs)):
            gen = tts_lab.generate_tts(enc, max_frames=120, seed=100 + idx)
            f0 = measure_median_f0_hz(gen["wav_24k"])
            hyp = tts_lab.self_listen_asr(gen["wav_16k"], it["lang"])
            err = tts_canonical_err(it["spoken"], hyp, it["lang"])
            f0s.append(f0)
            errs.append(err)
            hyps.append(hyp)
            by_lang_f0.setdefault(it["lang"], []).append(f0)
            by_lang_err.setdefault(it["lang"], ([], []))
            by_lang_err[it["lang"]][0].append(it["spoken"])
            by_lang_err[it["lang"]][1].append(hyp)
            wp = None
            if wav_prefix:
                p = wav_dir / f"{wav_prefix}{it['id']}.wav"
                sf.write(str(p), gen["wav_24k"], 24000)
                wp = str(p)
            wavs.append(wp)
        valid_f0 = [x for x in f0s if math.isfinite(x)]
        mean_f0 = round(float(np.mean(valid_f0)), 1) if valid_f0 else float("nan")
        lang_f0 = {lg: round(float(np.nanmean(vs)), 1) for lg, vs in sorted(by_lang_f0.items())}
        lang_err = {lg: round(tts_corpus_canonical_err(rs, hs, lg), 2) for lg, (rs, hs) in sorted(by_lang_err.items())}
        macro_err = round(float(np.mean(list(lang_err.values()))), 2)
        print(
            f"  [{tag:28s}] median_F0={mean_f0:5.1f} Hz {lang_f0} | WER/CER={macro_err:5.2f}% {lang_err} | {time.time()-t0:.1f}s",
            flush=True,
        )
        return {
            "tag": tag,
            "mean_f0_hz": mean_f0,
            "by_lang_f0_hz": lang_f0,
            "macro_err_pct": macro_err,
            "by_lang_err_pct": lang_err,
            "utt_f0s": f0s,
            "utt_errs": errs,
            "hyps": hyps,
            "wav_paths": wavs,
        }

    # 1. Held-out TEST Baselines
    print("\n--- Voice Step 1: Held-out TEST Baselines (Female Student vs Male Teacher) ---", flush=True)
    test_f_res = eval_voice_set(test_items, test_s_encs, "TEST_student_female", wav_prefix="female_")
    test_m_res = eval_voice_set(test_items, test_t_encs, "TEST_teacher_male", wav_prefix="male_")
    f0_gap = [f - m for f, m in zip(test_f_res["utt_f0s"], test_m_res["utt_f0s"]) if math.isfinite(f) and math.isfinite(m)]
    print(f"  [TEST F0 Gap] Female - Male = {np.mean(f0_gap):+.1f} Hz (sign-flip p={paired_sign_flip_p(f0_gap):.6f})", flush=True)

    # 2. Generate fit/val audio trajectories (Male Teacher + Female Student)
    print("\n--- Voice Step 2: Generate Fit/Val Trajectories ---", flush=True)
    t_g = time.time()
    fit_t_codes = [tts_lab.generate_tts(e, max_frames=110, seed=100 + i)["codes_with_eos"] for i, e in enumerate(fit_t_encs)]
    fit_s_codes = [tts_lab.generate_tts(e, max_frames=110, seed=100 + i)["codes_with_eos"] for i, e in enumerate(fit_s_encs)]
    val_t_codes = [tts_lab.generate_tts(e, max_frames=110, seed=200 + i)["codes_with_eos"] for i, e in enumerate(val_t_encs)]
    print(f"  Generated fit({len(fit_t_codes)}x2) + val({len(val_t_codes)}) trajectories in {time.time()-t_g:.1f}s", flush=True)

    fit_triples = [(fit_s_encs[i], fit_t_encs[i], fit_t_codes[i]) for i in range(len(fit_items))]
    val_triples = [(val_s_encs[i], val_t_encs[i], val_t_codes[i]) for i in range(len(val_items))]
    fit_ids = [it["id"] for it in fit_items]

    def _voice_summary(res: Dict[str, Any], label: str) -> Dict[str, Any]:
        # Positive delta = F0 shifted toward Male Teacher (downward from Female Student)
        f0_shifts = [f - e for f, e in zip(test_f_res["utt_f0s"], res["utt_f0s"]) if math.isfinite(f) and math.isfinite(e)]
        denom = float(np.mean(f0_gap)) if f0_gap else 1.0
        closure_pct = round(100.0 * float(np.mean(f0_shifts)) / max(denom, 1e-6), 1)
        p_f0 = paired_sign_flip_p(f0_shifts)
        print(
            f"  [{label:26s}] F0: {test_f_res['mean_f0_hz']:.1f} -> {res['mean_f0_hz']:.1f} Hz "
            f"(shift={np.mean(f0_shifts):+.1f} Hz, gap_closed={closure_pct:+.1f}%, p={p_f0:.6f}) | "
            f"ASR WER/CER: {test_f_res['macro_err_pct']:.2f}% -> {res['macro_err_pct']:.2f}%",
            flush=True,
        )
        return {
            "mean_f0_hz": res["mean_f0_hz"],
            "by_lang_f0_hz": res["by_lang_f0_hz"],
            "mean_f0_shift_hz": round(float(np.mean(f0_shifts)), 1),
            "f0_gap_closed_pct": closure_pct,
            "f0_sign_flip_p": round(p_f0, 6),
            "macro_err_pct": res["macro_err_pct"],
            "by_lang_err_pct": res["by_lang_err_pct"],
        }

    # 3. Track A: DepthDecoder 3-layer IN-PLACE SwiGLU ReKey (ZERO hooks, ZERO extra FLOPs, ZERO text/ASR drift!)
    print("\n=== VOICE TRACK A: DepthDecoder 3-Layer IN-PLACE SwiGLU ReKey ===", flush=True)
    dd_info, dd_saved = fit_and_apply_dd_voice_inplace(
        tts_lab, fit_triples, val_triples, fit_ids, rank=args.dd_rank, tag_prefix="Voice_DD_InPlace"
    )
    try:
        test_dd = eval_voice_set(test_items, test_s_encs, "TEST_voice_dd_inplace", wav_prefix="dd_inplace_")
        dd_eval = _voice_summary(test_dd, "Voice DD In-Place")
    finally:
        restore_depth_decoder_weights(tts_lab, dd_saved)

    # 4. Track B: LoopLFM3 Backbone LM ReKey (`prelude_coda` & `unrolled_all`, protecting general text QA!)
    lm_voice_reports: Dict[str, Any] = {}
    best_lm_info: Optional[Tuple[str, ReKeyBank, float, float, Dict[str, Any]]] = None
    for sc in [s.strip() for s in args.lm_scopes.split(",") if s.strip()]:
        bank, gamma, meta = fit_lm_tts_rekey(
            tts_lab,
            fit_items,
            fit_s_encs,
            fit_t_encs,
            fit_t_codes,
            fit_s_codes,
            val_triples,
            [],  # no plain-TTS drift penalty since ALL TTS utterances are target persona; general text is protected!
            scope=sc,
            rank=args.lm_rank,
            rounds=args.lm_rounds,
        )
        lab.set_bank(bank, gamma)
        try:
            test_lm = eval_voice_set(test_items, test_s_encs, f"TEST_voice_lm_{sc}(g={gamma:g})", wav_prefix=f"lm_{sc}_")
            lm_eval = _voice_summary(test_lm, f"Voice LM {sc}")
        finally:
            lab.set_bank(None, 0.0)
        lm_voice_reports[sc] = {**meta, "test_eval": lm_eval}
        kl_red = float(meta["rounds"][-1]["kl12_reduction_pct"])
        if best_lm_info is None or kl_red > best_lm_info[3]:
            best_lm_info = (sc, bank, gamma, kl_red, test_lm)

    # 5. Track C: Joint Best LM + Residual DepthDecoder IN-PLACE SwiGLU
    joint_block: Dict[str, Any] = {"skipped": "No LM scope selected gamma > 0"}
    test_joint = None
    if best_lm_info is not None and best_lm_info[2] > 0.0:
        b_sc, b_bank, b_g, _, _ = best_lm_info
        print(f"\n=== VOICE TRACK C: Joint LM ({b_sc}, g={b_g:g}) + Residual DepthDecoder IN-PLACE ===", flush=True)
        lab.set_bank(b_bank, b_g)
        j_dd_info, j_dd_saved = fit_and_apply_dd_voice_inplace(
            tts_lab, fit_triples, val_triples, fit_ids, rank=args.dd_rank, tag_prefix="Voice_Joint_DD"
        )
        try:
            test_joint = eval_voice_set(test_items, test_s_encs, "TEST_voice_joint", wav_prefix="joint_")
            j_eval = _voice_summary(test_joint, "Voice Joint LM+DD")
        finally:
            restore_depth_decoder_weights(tts_lab, j_dd_saved)
            lab.set_bank(None, 0.0)
        joint_block = {"base_lm_scope": b_sc, "base_lm_gamma": b_g, "residual_dd": j_dd_info, "test_eval": j_eval}

    samples = []
    for i, it in enumerate(test_items):
        row = {
            "id": it["id"],
            "lang": it["lang"],
            "text": it["text"],
            "female_f0": round(test_f_res["utt_f0s"][i], 1) if math.isfinite(test_f_res["utt_f0s"][i]) else None,
            "female_err": round(test_f_res["utt_errs"][i], 1),
            "female_asr": test_f_res["hyps"][i],
            "female_wav": test_f_res["wav_paths"][i],
            "male_f0": round(test_m_res["utt_f0s"][i], 1) if math.isfinite(test_m_res["utt_f0s"][i]) else None,
            "male_err": round(test_m_res["utt_errs"][i], 1),
            "male_asr": test_m_res["hyps"][i],
            "male_wav": test_m_res["wav_paths"][i],
            "dd_f0": round(test_dd["utt_f0s"][i], 1) if math.isfinite(test_dd["utt_f0s"][i]) else None,
            "dd_err": round(test_dd["utt_errs"][i], 1),
            "dd_asr": test_dd["hyps"][i],
            "dd_wav": test_dd["wav_paths"][i],
        }
        if best_lm_info is not None:
            t_lm = best_lm_info[4]
            row["lm_scope"] = best_lm_info[0]
            row["lm_f0"] = round(t_lm["utt_f0s"][i], 1) if math.isfinite(t_lm["utt_f0s"][i]) else None
            row["lm_err"] = round(t_lm["utt_errs"][i], 1)
            row["lm_asr"] = t_lm["hyps"][i]
            row["lm_wav"] = t_lm["wav_paths"][i]
        if test_joint is not None:
            row["joint_f0"] = round(test_joint["utt_f0s"][i], 1) if math.isfinite(test_joint["utt_f0s"][i]) else None
            row["joint_err"] = round(test_joint["utt_errs"][i], 1)
            row["joint_asr"] = test_joint["hyps"][i]
            row["joint_wav"] = test_joint["wav_paths"][i]
        samples.append(row)

    out_report = {
        "mode": "voice_style",
        "model": args.model,
        "adapter": adapter_arg,
        "depth": args.depth,
        "test_baselines": {
            "student_female": {"mean_f0_hz": test_f_res["mean_f0_hz"], "by_lang_f0_hz": test_f_res["by_lang_f0_hz"], "macro_err_pct": test_f_res["macro_err_pct"]},
            "teacher_male": {"mean_f0_hz": test_m_res["mean_f0_hz"], "by_lang_f0_hz": test_m_res["by_lang_f0_hz"], "macro_err_pct": test_m_res["macro_err_pct"]},
            "mean_f0_gap_hz": round(float(np.mean(f0_gap)), 1),
            "f0_gap_sign_flip_p": round(paired_sign_flip_p(f0_gap), 6),
        },
        "trackA_depth_decoder_inplace": {**dd_info, "test_eval": dd_eval},
        "trackB_lm_rekey": lm_voice_reports,
        "trackC_joint_lm_plus_dd": joint_block,
        "samples": samples,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    rp = out_dir / "voice_style_report.json"
    rp.write_text(json.dumps(out_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved BaseRSI Voice-Style report -> {rp} ({out_report['elapsed_sec']}s)", flush=True)


# ---------------------------------------------------------------------------
# Track 2: LoopLFM3 Backbone LM ReGap + Multi-Round ReKey (12-Codebook KL)
# ---------------------------------------------------------------------------


def filter_bank_positive_blocks(bank: ReKeyBank, min_exp: float = 0.02) -> Tuple[ReKeyBank, int]:
    """Return a filtered `ReKeyBank` keeping only steps with positive held-out variance explanation."""
    b_stats = bank.meta.get("blocks", {})
    kept_steps = [s for s in bank.step_indices if float(b_stats.get(str(s), {}).get("explained_val", -1.0)) >= min_exp]
    if not kept_steps:
        return bank, 0
    new_params = {s: bank.params[s] for s in kept_steps}
    new_meta = dict(bank.meta)
    new_meta["filtered_min_exp"] = min_exp
    new_meta["kept_step_count"] = len(kept_steps)
    return (
        ReKeyBank(
            step_indices=kept_steps,
            rank=bank.rank,
            slope=bank.slope,
            threshold=bank.threshold,
            unit_gate_scale=bank.unit_gate_scale,
            params=new_params,
            meta=new_meta,
        ),
        len(kept_steps),
    )


def fit_lm_tts_rekey(
    tts_lab: LoopLfm3TtsLab,
    fit_items: Sequence[Dict[str, Any]],
    fit_raw_encs: Sequence[Dict[str, Any]],
    fit_spoken_encs: Sequence[Dict[str, Any]],
    fit_teacher_codes: Sequence[torch.Tensor],
    fit_student_r0_codes: Sequence[torch.Tensor],
    val_triples: Sequence[Tuple[Dict[str, Any], Dict[str, Any], torch.Tensor]],
    plain_val_pairs: Sequence[Tuple[Dict[str, Any], torch.Tensor]],
    *,
    scope: str = "unrolled_all",
    rank: int = 48,
    rounds: int = 2,
    gammas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
) -> Tuple[ReKeyBank, float, Dict[str, Any]]:
    """Multi-round LoopLFM3 backbone ReGap + ReKey line-searched on exact 12-codebook DepthDecoder KL."""
    print(
        f"\n=== TRACK 2: LoopLFM3 Backbone LM TTS ReKey (scope={scope}, rank={rank}, rounds={rounds}) ===",
        flush=True,
    )
    target_steps = tts_lab.lab.step_indices_for_scope(scope)

    # 1. Exactness & Site Test (once, on all 36 unrolled steps!)
    all_steps = tts_lab.lab.step_indices_for_scope("unrolled_all")
    ex_idx = next(i for i, c in enumerate(fit_teacher_codes) if c.shape[0] >= 12)
    ex_rec = tts_lab.capture_tts_lm_regap_one(
        fit_raw_encs[ex_idx],
        fit_spoken_encs[ex_idx],
        fit_teacher_codes[ex_idx],
        target_steps=all_steps,
        check_exactness=True,
    )
    print(f"  [LM exactness (12-codebook KL)] {json.dumps(ex_rec['exactness'])}", flush=True)
    site_stats = tts_lab.measure_tts_site_eta(val_triples[: min(10, len(val_triples))])
    print(f"  [LM site test (12-codebook KL)] non-full-attn mixer fraction eta = {site_stats}", flush=True)

    # 2. Key inputs: routed = semiotic raw TTS stream; unrouted = plain TTS stream + general text
    key_records: List[Dict[str, Any]] = []
    for i in range(len(fit_items)):
        if fit_student_r0_codes[i].shape[0] >= 4:
            key_records.append(
                tts_lab.capture_tts_lm_key_inputs(
                    fit_raw_encs[i],
                    fit_student_r0_codes[i],
                    target_steps=target_steps,
                    routed=True,
                    seed=100 + i,
                )
            )
    for i, (enc_p, c_p) in enumerate(plain_val_pairs):
        if c_p.shape[0] >= 4:
            key_records.append(
                tts_lab.capture_tts_lm_key_inputs(
                    enc_p, c_p, target_steps=target_steps, routed=False, seed=400 + i
                )
            )
    # Also include 6 general-text unrouted conversations so text QA is never disturbed
    unrouted_txts = [
        "Explain briefly why the sky appears blue during the day.",
        "Solve step by step: Mia buys 6 bags of 7 apples and eats 4. How many remain?",
        "请用两句话解释光合作用的基本过程。",
        "日本の首都はどこですか。簡潔に答えてください。",
    ]
    for i, ptxt in enumerate(unrouted_txts):
        enc_u = tts_lab.lab.encode_conv([{"role": "system", "content": "Respond with text."}, {"role": "user", "content": ptxt}])
        _, gids = tts_lab.lab.generate_greedy(enc_u, max_new_tokens=48)
        if gids:
            key_records.append(
                tts_lab.lab.capture_key_inputs(enc_u, gids, target_steps=target_steps, routed=False, seed=700 + i)
            )

    # 3. Precompute plain-TTS reference 12-codebook log-probs for plain drift guard
    plain_ref_lps: List[torch.Tensor] = []
    tts_lab.lab.set_bank(None, 0.0)
    for enc_p, c_p in plain_val_pairs:
        hp = tts_lab.backbone_frame_hidden(enc_p, c_p)
        plain_ref_lps.append(tts_lab.depth_logp_3pass(hp, c_p).cpu())

    def eval_plain_kl_drift() -> float:
        drifts = []
        for lp_ref, (enc_p, c_p) in zip(plain_ref_lps, plain_val_pairs):
            hp = tts_lab.backbone_frame_hidden(enc_p, c_p)
            lp_cur = tts_lab.depth_logp_3pass(hp, c_p).cpu()
            drifts.append(tts_lab.kl_from_logps(lp_ref, lp_cur))
        return float(np.mean(drifts)) if drifts else 0.0

    # 4. Multi-round BaseRSI ReGap pooling + ReKey fitting + 12-codebook KL line search
    gap_pool: List[Dict[str, Any]] = []
    t_cap0 = time.time()
    for i, it in enumerate(fit_items):
        for src_tag, codes in (("teacher", fit_teacher_codes[i]), ("student_r0", fit_student_r0_codes[i])):
            if codes.shape[0] < 4:
                continue
            rec = tts_lab.capture_tts_lm_regap_one(
                fit_raw_encs[i],
                fit_spoken_encs[i],
                codes,
                target_steps=target_steps,
                check_exactness=False,
            )
            rec["row_id"] = it["id"]
            rec["round"] = 1
            rec["source"] = src_tag
            gap_pool.append(rec)
    print(f"  [round 1] Captured {len(gap_pool)} LM TTS ReGap trajectories in {time.time()-t_cap0:.1f}s", flush=True)

    teacher_val_lps: Optional[List[torch.Tensor]] = None
    best_bank: Optional[ReKeyBank] = None
    best_gamma = 0.0
    round_logs: List[Dict[str, Any]] = []

    for rd in range(1, rounds + 1):
        if rd > 1 and best_bank is not None and best_gamma > 0.0:
            tts_lab.lab.set_bank(best_bank, best_gamma)
            t_r = time.time()
            added = 0
            for i, it in enumerate(fit_items):
                gen = tts_lab.generate_tts(fit_raw_encs[i], max_frames=140, seed=100 + i)
                codes = gen["codes_with_eos"]
                if codes.shape[0] < 4:
                    continue
                tts_lab.lab.set_bank(None, 0.0)
                rec = tts_lab.capture_tts_lm_regap_one(
                    fit_raw_encs[i],
                    fit_spoken_encs[i],
                    codes,
                    target_steps=target_steps,
                    check_exactness=False,
                )
                tts_lab.lab.set_bank(best_bank, best_gamma)
                rec["row_id"] = it["id"]
                rec["round"] = rd
                rec["source"] = f"student_r{rd-1}"
                gap_pool.append(rec)
                added += 1
            tts_lab.lab.set_bank(None, 0.0)
            print(f"  [round {rd}] Added {added} edited-student TTS ReGap trajectories in {time.time()-t_r:.1f}s", flush=True)

        full_bank = fit_rekey_bank(gap_pool, key_records, target_steps, rank=rank, use_route_key=True)
        # Summarize explained_val by LoopLFM3 stage
        stage_exp: Dict[str, List[float]] = {}
        for s_idx in target_steps:
            st = tts_lab.lab.steps[s_idx]
            key_name = f"{st.stage}_p{st.pass_idx}" if st.stage == "core" else st.stage
            stage_exp.setdefault(key_name, []).append(float(full_bank.meta["blocks"][str(s_idx)]["explained_val"]))
        stage_summary = {k: round(float(np.mean(v)), 4) for k, v in stage_exp.items()}

        # Test both all-target-steps bank and positive-explained-only bank on 12-codebook KL!
        pos_bank, n_pos = filter_bank_positive_blocks(full_bank, min_exp=0.02)
        bank_variants = [("all", full_bank)]
        if 0 < n_pos < len(target_steps):
            bank_variants.append((f"pos_only({n_pos})", pos_bank))

        best_variant_name = "all"
        chosen_bank = full_bank
        chosen_g = 0.0
        best_obj = float("inf")
        kl_zero = float("inf")
        best_kl = float("inf")
        best_plain = 0.0
        best_curve: Dict[str, float] = {}

        for vname, vbank in bank_variants:
            curve: Dict[str, float] = {}
            for g in gammas:
                tts_lab.lab.set_bank(vbank, g)
                kv, teacher_val_lps = tts_lab.eval_lm_tts_kl(val_triples, teacher_logps=teacher_val_lps)
                kp = eval_plain_kl_drift() if g > 0.0 else 0.0
                curve[f"{g:g}"] = round(kv, 5)
                obj = kv + 0.5 * kp
                if g == 0.0 and vname == "all":
                    kl_zero = kv
                if obj < best_obj - 1e-5:
                    best_obj = obj
                    best_kl = kv
                    best_plain = kp
                    chosen_g = float(g)
                    chosen_bank = vbank
                    best_variant_name = vname
                    best_curve = curve
            tts_lab.lab.set_bank(None, 0.0)

        kl_red = round(100.0 * (1.0 - best_kl / max(kl_zero, 1e-8)), 2)
        print(
            f"  [round {rd}] variant={best_variant_name} best_g={chosen_g:g} | "
            f"KL12 {kl_zero:.5f}->{best_kl:.5f} ({kl_red:+.2f}%) plain_drift={best_plain:.5f} | "
            f"stage_exp={stage_summary} | curve={best_curve}",
            flush=True,
        )
        best_bank = chosen_bank
        best_gamma = chosen_g
        round_logs.append(
            {
                "round": rd,
                "pool_size": len(gap_pool),
                "mean_explained_val": full_bank.meta["mean_explained_val"],
                "stage_explained_val": stage_summary,
                "chosen_variant": best_variant_name,
                "best_gamma": chosen_g,
                "kl12_zero": round(kl_zero, 5),
                "kl12_best": round(best_kl, 5),
                "kl12_reduction_pct": kl_red,
                "plain_kl12_drift": round(best_plain, 5),
                "kl12_curve": best_curve,
            }
        )
        _clear_device_cache(tts_lab.device)

    assert best_bank is not None
    meta = {
        "scope": scope,
        "target_steps_count": len(target_steps),
        "kept_steps_count": len(best_bank.step_indices),
        "rank": rank,
        "exactness": ex_rec["exactness"],
        "site": site_stats,
        "rounds": round_logs,
        "best_gamma": best_gamma,
    }
    return best_bank, best_gamma, meta


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def _summarize_eval(res: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "macro_canon_err_pct": res["macro_canon_err_pct"],
        "mean_utt_canon_err_pct": res["mean_utt_canon_err_pct"],
        "mean_utt_raw_err_pct": res["mean_utt_raw_err_pct"],
        "mean_slot_recall_pct": res["mean_slot_recall_pct"],
        "by_lang_canon_pct": res["by_lang_canon_pct"],
    }


def _self_check_canonicalizer() -> None:
    """Verify canonicalizer collapses known-perfect ASR ITN outputs while preserving errors."""
    cases = [
        ("en", "The parcel weighs three point five kilograms and costs twenty-eight dollars and fifty cents.", "The parcel weighs 3.5 kilograms and costs $28.50.", 0.0, True),
        ("en", "The parcel weighs three point five kilograms and costs twenty-eight dollars and fifty cents.", "The parcel weighs 3.5 kilograms and costs.", 25.0, False),
        ("zh", "这个包裹重三点五千克，运费二十八点五元。", "这个包裹重三点五千克，运费二十八点五元。", 0.0, True),
        ("ja", "今日の気温はマイナス三点五度で、湿度は六十五パーセントです。", "今日の気温はマイナス3.5度で、湿度は65%です。", 0.0, True),
        ("ja", "荷物の重さは二点五キログラムで、料金は千五百円です。", "荷物の重さは2.5キログラムで、料金は1500円です。", 0.0, True),
    ]
    for lang, ref, hyp, thresh, expect_le in cases:
        err = tts_canonical_err(ref, hyp, lang)
        if expect_le:
            assert err <= thresh + 1e-6, (lang, err, canonicalize_tts_text(ref, lang), canonicalize_tts_text(hyp, lang))
        else:
            assert err >= thresh, (lang, err)


def main() -> None:
    _self_check_canonicalizer()

    ap = argparse.ArgumentParser(description="Local Apple M5 Max BaseRSI (ReGap + ReKey) for LoopLFM3-Omni TTS")
    ap.add_argument("--model", default=str(Path.home() / "models/LiquidAI/LFM3-Omni-2B"))
    ap.add_argument("--adapter", default="artifacts/looplfm3/v2_stage1/v2_stage1/final")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--n-fit-per-lang", type=int, default=12)
    ap.add_argument("--n-val-per-lang", type=int, default=5)
    ap.add_argument("--n-test-per-lang", type=int, default=8)
    ap.add_argument("--dd-rank", type=int, default=64)
    ap.add_argument("--lm-rank", type=int, default=48)
    ap.add_argument("--lm-rounds", type=int, default=2)
    ap.add_argument("--lm-scopes", default="prelude_coda,unrolled_all")
    ap.add_argument("--mode", choices=["semiotic", "voice_style"], default="semiotic")
    ap.add_argument("--skip-screen", action="store_true")
    ap.add_argument("--output-dir", default="artifacts/looplfm3/basersi_tts")
    args = ap.parse_args()

    if args.mode == "voice_style":
        run_voice_style_basersi(args)
        return

    t_start = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "audio"
    wav_dir.mkdir(parents=True, exist_ok=True)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    adapter_arg = args.adapter if (args.adapter and Path(args.adapter).exists()) else None
    lab = LoopLfm3BaseRsiLab(
        args.model,
        adapter_path=adapter_arg,
        depth=args.depth,
        device=args.device,
        dtype=dtype_map[args.dtype],
    )
    tts_lab = LoopLfm3TtsLab(lab)

    bench = build_tts_benchmark(
        n_fit_per_lang=args.n_fit_per_lang,
        n_val_per_lang=args.n_val_per_lang,
        n_test_per_lang=args.n_test_per_lang,
    )
    fit_items = bench["fit"]
    val_items = bench["val"]
    test_items = bench["test"]
    plain_val = bench["plain_val"]
    plain_test = bench["plain_test"]
    print(
        f"Benchmark ready: fit={len(fit_items)}, val={len(val_items)}, test={len(test_items)}, "
        f"plain_val={len(plain_val)}, plain_test={len(plain_test)} (EN/ZH/JA strictly disjoint)",
        flush=True,
    )

    report: Dict[str, Any] = {
        "model": args.model,
        "adapter": adapter_arg,
        "depth": args.depth,
        "device": args.device,
        "dtype": args.dtype,
        "counts": {k: len(v) for k, v in bench.items()},
    }

    # 1. Outer-Loop TTS Harness Screening
    if not args.skip_screen:
        report["outer_loop_screen"] = run_tts_outer_loop_screen(tts_lab, val_items)

    # 2. Encode all prompt pairs
    fit_raw_encs = [tts_lab.encode_tts(it["raw"], it["system"]) for it in fit_items]
    fit_spoken_encs = [tts_lab.encode_tts(it["spoken"], it["system"]) for it in fit_items]
    val_raw_encs = [tts_lab.encode_tts(it["raw"], it["system"]) for it in val_items]
    val_spoken_encs = [tts_lab.encode_tts(it["spoken"], it["system"]) for it in val_items]
    test_raw_encs = [tts_lab.encode_tts(it["raw"], it["system"]) for it in test_items]
    test_spoken_encs = [tts_lab.encode_tts(it["spoken"], it["system"]) for it in test_items]
    plain_val_encs = [tts_lab.encode_tts(it["raw"], it["system"]) for it in plain_val]
    plain_test_encs = [tts_lab.encode_tts(it["raw"], it["system"]) for it in plain_test]

    # 3. Held-out TEST Baselines (RAW Student vs NORM Spoken-Form Teacher + Plain Retention)
    print("\n--- Step 1: Held-out TEST Baselines (RAW Student vs NORM Teacher + Plain Retention) ---", flush=True)
    test_raw_res = eval_tts_set(tts_lab, test_items, test_raw_encs, tag="TEST_raw_student_base", save_wav_dir=wav_dir, wav_prefix="raw_")
    test_norm_res = eval_tts_set(tts_lab, test_items, test_spoken_encs, tag="TEST_norm_teacher", save_wav_dir=wav_dir, wav_prefix="norm_")
    plain_base_res = eval_tts_set(tts_lab, plain_test, plain_test_encs, tag="TEST_plain_base", save_wav_dir=wav_dir, wav_prefix="plain_base_")
    gap_deltas = [s - t for s, t in zip(test_raw_res["utt_canon_errs"], test_norm_res["utt_canon_errs"])]
    gap_p = paired_sign_flip_p(gap_deltas)
    print(
        f"  [TEST Teacher-Student TTS Gap] mean_utt={np.mean(gap_deltas):+.2f} pp (sign-flip p={gap_p:.6f}) | "
        f"slot_recall: {test_raw_res['mean_slot_recall_pct']:.1f}% -> {test_norm_res['mean_slot_recall_pct']:.1f}%",
        flush=True,
    )
    report["test_baselines"] = {
        "raw_student": _summarize_eval(test_raw_res),
        "norm_teacher": _summarize_eval(test_norm_res),
        "plain_retention": _summarize_eval(plain_base_res),
        "teacher_student_gap_pp": round(float(np.mean(gap_deltas)), 2),
        "teacher_student_gap_p": round(gap_p, 6),
    }

    # 4. Generate fit & val Teacher/Student trajectories (audio codes only — no ASR needed on fit!)
    print("\n--- Step 2: Generate Fit/Val Teacher & Student Audio Code Trajectories ---", flush=True)
    t_gen = time.time()
    fit_t_codes = [tts_lab.generate_tts(e, max_frames=140, seed=100 + i)["codes_with_eos"] for i, e in enumerate(fit_spoken_encs)]
    fit_s_codes = [tts_lab.generate_tts(e, max_frames=140, seed=100 + i)["codes_with_eos"] for i, e in enumerate(fit_raw_encs)]
    val_t_codes = [tts_lab.generate_tts(e, max_frames=140, seed=200 + i)["codes_with_eos"] for i, e in enumerate(val_spoken_encs)]
    plain_val_codes = [tts_lab.generate_tts(e, max_frames=120, seed=300 + i)["codes_with_eos"] for i, e in enumerate(plain_val_encs)]
    print(f"  Generated fit({len(fit_t_codes)}x2) + val({len(val_t_codes)}) + plain_val({len(plain_val_codes)}) trajectories in {time.time()-t_gen:.1f}s", flush=True)

    fit_triples_t = [(fit_raw_encs[i], fit_spoken_encs[i], fit_t_codes[i]) for i in range(len(fit_items))]
    val_triples = [(val_raw_encs[i], val_spoken_encs[i], val_t_codes[i]) for i in range(len(val_items))]
    plain_val_pairs = [(plain_val_encs[i], plain_val_codes[i]) for i in range(len(plain_val))]
    fit_ids = [it["id"] for it in fit_items]

    def _pack_test_eval(res_semi: Dict[str, Any], res_plain: Dict[str, Any], label: str) -> Dict[str, Any]:
        deltas = [b - e for b, e in zip(test_raw_res["utt_canon_errs"], res_semi["utt_canon_errs"])]
        p_imp = paired_sign_flip_p(deltas)
        p_deltas = [e - b for b, e in zip(plain_base_res["utt_canon_errs"], res_plain["utt_canon_errs"])]
        p_plain_reg = paired_sign_flip_p(p_deltas)
        print(
            f"  [{label:26s}] Semiotic WER/CER: {test_raw_res['macro_canon_err_pct']:.2f}% -> "
            f"{res_semi['macro_canon_err_pct']:.2f}% (utt gain={np.mean(deltas):+.2f} pp, p={p_imp:.5f}) | "
            f"slot={res_semi['mean_slot_recall_pct']:.1f}% | "
            f"Plain: {plain_base_res['macro_canon_err_pct']:.2f}% -> {res_plain['macro_canon_err_pct']:.2f}% (reg_p={p_plain_reg:.4f})",
            flush=True,
        )
        return {
            "semiotic": _summarize_eval(res_semi),
            "plain_retention": _summarize_eval(res_plain),
            "mean_utt_gain_pp": round(float(np.mean(deltas)), 2),
            "sign_flip_p": round(p_imp, 5),
            "plain_mean_reg_pp": round(float(np.mean(p_deltas)), 2),
            "plain_reg_p": round(p_plain_reg, 4),
        }

    # 5. TRACK 1: DepthDecoder 3-Layer IN-PLACE SwiGLU ReKey (ZERO hooks, ZERO extra FLOPs!)
    print("\n=== TRACK 1: DepthDecoder 3-Layer IN-PLACE SwiGLU ReKey (use_sandwich_norm=False) ===", flush=True)
    dd_info, dd_saved = fit_and_apply_depth_decoder_inplace(
        tts_lab,
        fit_triples_t,
        val_triples,
        plain_val_pairs,
        fit_ids,
        rank=args.dd_rank,
        tag_prefix="Track1_DD_InPlace",
    )
    try:
        test_dd_res = eval_tts_set(
            tts_lab, test_items, test_raw_encs, tag="TEST_dd_inplace", save_wav_dir=wav_dir, wav_prefix="dd_inplace_"
        )
        plain_dd_res = eval_tts_set(tts_lab, plain_test, plain_test_encs, tag="TEST_plain_dd_inplace")
        dd_test_summary = _pack_test_eval(test_dd_res, plain_dd_res, "Track1 DepthDecoder InPlace")
    finally:
        restore_depth_decoder_weights(tts_lab, dd_saved)
    report["track1_depth_decoder_inplace"] = {**dd_info, "test_eval": dd_test_summary}

    # 6. TRACK 2: LoopLFM3 Backbone LM ReKey (`prelude_coda` & `unrolled_all`)
    lm_reports: Dict[str, Any] = {}
    best_lm_tuple: Optional[Tuple[str, ReKeyBank, float, float]] = None  # (scope, bank, gamma, val_kl_red)
    best_lm_test_res: Optional[Dict[str, Any]] = None

    for sc in [s.strip() for s in args.lm_scopes.split(",") if s.strip()]:
        bank, gamma, meta = fit_lm_tts_rekey(
            tts_lab,
            fit_items,
            fit_raw_encs,
            fit_spoken_encs,
            fit_t_codes,
            fit_s_codes,
            val_triples,
            plain_val_pairs,
            scope=sc,
            rank=args.lm_rank,
            rounds=args.lm_rounds,
        )
        lab.set_bank(bank, gamma)
        try:
            test_lm_res = eval_tts_set(
                tts_lab, test_items, test_raw_encs, tag=f"TEST_lm_{sc}(g={gamma:g})", save_wav_dir=wav_dir, wav_prefix=f"lm_{sc}_"
            )
            plain_lm_res = eval_tts_set(tts_lab, plain_test, plain_test_encs, tag=f"TEST_plain_lm_{sc}")
            lm_test_summary = _pack_test_eval(test_lm_res, plain_lm_res, f"Track2 LM {sc}")
        finally:
            lab.set_bank(None, 0.0)
        lm_reports[sc] = {**meta, "test_eval": lm_test_summary}
        kl_red = float(meta["rounds"][-1]["kl12_reduction_pct"])
        if best_lm_tuple is None or kl_red > best_lm_tuple[3]:
            best_lm_tuple = (sc, bank, gamma, kl_red)
            best_lm_test_res = test_lm_res
    report["track2_lm_rekey"] = lm_reports

    # 7. TRACK 3: Joint LoopLFM3 LM ReKey + Residual DepthDecoder IN-PLACE SwiGLU ReKey
    joint_test_res: Optional[Dict[str, Any]] = None
    if best_lm_tuple is not None and best_lm_tuple[2] > 0.0:
        b_sc, b_bank, b_g, _ = best_lm_tuple
        print(
            f"\n=== TRACK 3: Joint LoopLFM3 LM ({b_sc}, g={b_g:g}) + Residual DepthDecoder IN-PLACE SwiGLU ===",
            flush=True,
        )
        lab.set_bank(b_bank, b_g)
        joint_dd_info, joint_dd_saved = fit_and_apply_depth_decoder_inplace(
            tts_lab,
            fit_triples_t,
            val_triples,
            plain_val_pairs,
            fit_ids,
            rank=args.dd_rank,
            tag_prefix="Track3_Joint_DD",
        )
        try:
            joint_test_res = eval_tts_set(
                tts_lab, test_items, test_raw_encs, tag="TEST_joint_lm_dd", save_wav_dir=wav_dir, wav_prefix="joint_"
            )
            plain_joint_res = eval_tts_set(tts_lab, plain_test, plain_test_encs, tag="TEST_plain_joint")
            joint_test_summary = _pack_test_eval(joint_test_res, plain_joint_res, "Track3 Joint LM+DD")
        finally:
            restore_depth_decoder_weights(tts_lab, joint_dd_saved)
            lab.set_bank(None, 0.0)
        report["track3_joint_lm_plus_dd"] = {
            "base_lm_scope": b_sc,
            "base_lm_gamma": b_g,
            "residual_dd": joint_dd_info,
            "test_eval": joint_test_summary,
        }
    else:
        report["track3_joint_lm_plus_dd"] = {"skipped": "No LM scope selected gamma > 0"}

    # 8. Save per-utterance sample comparison table (with WAV paths for HTML audio report!)
    sample_rows = []
    for i, it in enumerate(test_items):
        row = {
            "id": it["id"],
            "lang": it["lang"],
            "category": it["category"],
            "raw": it["raw"],
            "spoken": it["spoken"],
            "raw_asr": test_raw_res["hyps"][i],
            "raw_err": round(test_raw_res["utt_canon_errs"][i], 1),
            "raw_wav": test_raw_res["wav_paths"][i],
            "norm_asr": test_norm_res["hyps"][i],
            "norm_err": round(test_norm_res["utt_canon_errs"][i], 1),
            "norm_wav": test_norm_res["wav_paths"][i],
            "dd_asr": test_dd_res["hyps"][i],
            "dd_err": round(test_dd_res["utt_canon_errs"][i], 1),
            "dd_wav": test_dd_res["wav_paths"][i],
        }
        if best_lm_test_res is not None and best_lm_tuple is not None:
            row["lm_scope"] = best_lm_tuple[0]
            row["lm_asr"] = best_lm_test_res["hyps"][i]
            row["lm_err"] = round(best_lm_test_res["utt_canon_errs"][i], 1)
            row["lm_wav"] = best_lm_test_res["wav_paths"][i]
        if joint_test_res is not None:
            row["joint_asr"] = joint_test_res["hyps"][i]
            row["joint_err"] = round(joint_test_res["utt_canon_errs"][i], 1)
            row["joint_wav"] = joint_test_res["wav_paths"][i]
        sample_rows.append(row)

    plain_rows = [
        {
            "id": it["id"],
            "lang": it["lang"],
            "text": it["raw"],
            "base_asr": plain_base_res["hyps"][i],
            "base_err": round(plain_base_res["utt_canon_errs"][i], 1),
            "base_wav": plain_base_res["wav_paths"][i],
        }
        for i, it in enumerate(plain_test)
    ]

    report["samples"] = sample_rows
    report["plain_samples"] = plain_rows
    report["elapsed_sec"] = round(time.time() - t_start, 1)

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved BaseRSI TTS report -> {report_path} (total elapsed {report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
