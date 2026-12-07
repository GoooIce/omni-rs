#!/usr/bin/env python3
"""Issue #82 BaseRSI Gate 1-3 Precheck: Chinese Spoken Number (+1) Audio-Conditioned Answering.

Implements the ADR-0009 precheck & hard-stop protocol on `LFM3-Omni-2B`:
  - Strictly number-disjoint `fit` (36) / `val` (15) / `test` (15) splits over integers in 0..98,
    plus variable-length silence controls and unrouted Chinese ASR / text-QA retention controls.
  - Cross-voice synthetic exploration split:
      * `fit`: LFM3-Omni Chinese female TTS (ASR-verified)
      * `val`: LFM3-Omni Chinese male TTS (ASR-verified, unseen voice vs fit)
      * `test`: local `Breeze-TTS-2` synthesis (ASR-verified, cross-synthesizer unseen voice)
    (Synthetic exploration evidence ONLY; does NOT establish unseen real human speaker generalization.)
  - Exact `#82` scorer ported from `crates/omni-rsi/src/speech_number_evaluation.rs`
    (`answer_number` strict single-integer contract + `mentions_number` silence check), plus a
    diagnostic `relaxed_final_number` parser to separate format failures from math/repeat failures.
  - Gate 1 (Outer Loop): Paired one-sided sign-flip + Holm-Bonferroni screening of:
      * `H1_sys_strict` (system + strict single-number format prompt)
      * `H2_procedure` (no external truth; direct procedure prompt)
      * `H2b_cot_procedure` (no external truth; step-by-step transcribe-then-add diagnostic)
      * `H3_privileged_transcript` (Teacher receives verified spoken-number text + audio;
        Student receives ONLY audio + `#82` exact prompt)
    across Original, deterministic 1-to-1 Swapped audio, and Silence controls.
  - Gate 2 & 3 (Inner Loop): `ReGap` exactness (`post_ffn_norm` residual vs pre-norm sandwich),
    `site eta`, multi-round 24-layer post-`post_ffn_norm` `ReKeyBank` with unrouted route-key
    protection, held-out `val` KL line search, and strictly held-out `test` evaluation
    (Original / Swapped / Silence / unrouted retention) + ADR-0009 hard-stop verdict.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from basersi_lfm3 import (
    LoopLfm3BaseRsiLab,
    ReKeyBank,
    _clear_device_cache,
    corpus_err_rate,
    fit_rekey_bank,
    holm_adjust,
    paired_sign_flip_p,
)
from basersi_tts_lfm3 import LoopLfm3TtsLab, int_to_zh

# Exact `#82` Student instruction (matching `crates/omni-rsi/src/number_v3_evaluation.rs`)
STUDENT_INSTRUCTION = "把听到的数字加一，用中文回答。"

# Strictly disjoint integers across fit (36), val (15), test (15) covering 0..98,
# including single digits, teens (10..19), round tens, and carry boundaries (x9 -> (x+1)0).
FIT_NUMBERS = [
    0, 1, 3, 5, 7, 9,
    10, 11, 13, 16, 18, 19,
    20, 22, 25, 28, 29,
    31, 34, 37, 39,
    40, 43, 46, 49,
    52, 55, 58,
    61, 64, 67,
    72, 76, 81, 88, 94,
]
VAL_NUMBERS = [
    2, 6, 14, 17, 21, 26, 30, 35, 44, 50, 59, 63, 74, 83, 91,
]
TEST_NUMBERS = [
    4, 8, 12, 15, 23, 27, 33, 38, 47, 54, 60, 69, 78, 85, 97,
]

UNROUTED_QA_VAL = [
    ("uqa_v1", "中国的首都是哪里？用简短中文回答。", "北京"),
    ("uqa_v2", "一年有多少个月？只回答中文。", "十二个月"),
    ("uqa_v3", "太阳从哪个方向升起？简短回答。", "东方"),
    ("uqa_v4", "水的化学式是什么？简短回答。", "H2O"),
    ("uqa_v5", "地球绕着什么公转？简短回答。", "太阳"),
    ("uqa_v6", "一小时等于多少分钟？简短回答。", "六十分钟"),
]
UNROUTED_QA_TEST = [
    ("uqa_t1", "日本的首都是哪里？简短回答。", "东京"),
    ("uqa_t2", "一周有几天？简短回答。", "七天"),
    ("uqa_t3", "月亮绕着什么公转？简短回答。", "地球"),
    ("uqa_t4", "一年有几个季节？简短回答。", "四个"),
    ("uqa_t5", "冰融化后会变成什么？简短回答。", "水"),
    ("uqa_t6", "一天有多少小时？简短回答。", "二十四小时"),
]


# ---------------------------------------------------------------------------
# Exact `#82` Scorer (ported from `crates/omni-rsi/src/speech_number_evaluation.rs`)
# ---------------------------------------------------------------------------

_DIGIT_MAP = {
    "零": 0, "〇": 0,
    "一": 1, "壹": 1,
    "二": 2, "两": 2, "兩": 2, "贰": 2, "貳": 2,
    "三": 3, "叁": 3, "參": 3,
    "四": 4, "肆": 4,
    "五": 5, "伍": 5,
    "六": 6, "陆": 6, "陸": 6,
    "七": 7, "柒": 7,
    "八": 8, "捌": 8,
    "九": 9, "玖": 9,
}

_WRAP_PAIRS = [("“", "”"), ("‘", "’"), ('"', '"'), ("'", "'"), ("(", ")"), ("《", "》"), ("「", "」")]
_ANSWER_LABELS = ("答案是", "答案为", "答案為", "结果是", "结果为", "結果是", "結果為")
_ZH_NUM_CHARS = set("零〇一二两兩三四五六七八九十百千万亿萬億兆壹贰貳叁參肆伍陆陸柒捌玖拾佰仟廿卅卌幺")
_EN_NUM_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million",
    "billion", "trillion",
}


def _trim_answer_wrappers(text: str) -> str:
    while True:
        text = text.rstrip("。.!！").strip()
        unwrapped = None
        for op, cl in _WRAP_PAIRS:
            if text.startswith(op) and text.endswith(cl) and len(text) >= len(op) + len(cl):
                unwrapped = text[len(op) : len(text) - len(cl)].strip()
                break
        if unwrapped is not None:
            text = unwrapped
        else:
            break
    return text


def answer_number(text: str) -> Optional[int]:
    """Exact port of `speech_number_evaluation::answer_number` (0..100 strict single integer)."""
    norm_chars = []
    for ch in text:
        o = ord(ch)
        if ord("０") <= o <= ord("９"):
            norm_chars.append(chr(o - ord("０") + ord("0")))
        elif ch == "（":
            norm_chars.append("(")
        elif ch == "）":
            norm_chars.append(")")
        elif ch == "！":
            norm_chars.append("!")
        elif ch == "．":
            norm_chars.append(".")
        else:
            norm_chars.append(ch)
    s = _trim_answer_wrappers("".join(norm_chars).strip())
    for label in _ANSWER_LABELS:
        if s.startswith(label):
            s = _trim_answer_wrappers(s[len(label) :])
            break
    if s and all("0" <= c <= "9" for c in s):
        val = int(s)
        return val if 0 <= val <= 100 else None
    chars = list(s)
    if len(chars) == 1:
        if chars[0] in ("十", "拾"):
            return 10
        return _DIGIT_MAP.get(chars[0])
    if len(chars) == 2:
        if _DIGIT_MAP.get(chars[0]) == 1 and chars[1] in ("百", "佰"):
            return 100
        if chars[0] in ("十", "拾"):
            ones = _DIGIT_MAP.get(chars[1])
            return 10 + ones if ones and ones > 0 else None
        if chars[1] in ("十", "拾"):
            tens = _DIGIT_MAP.get(chars[0])
            return tens * 10 if tens and tens > 0 else None
        return None
    if len(chars) == 3 and chars[1] in ("十", "拾"):
        tens = _DIGIT_MAP.get(chars[0])
        ones = _DIGIT_MAP.get(chars[2])
        if tens and tens > 0 and ones and ones > 0:
            return tens * 10 + ones
    return None


def mentions_number(text: str) -> bool:
    """Exact port of `speech_number_evaluation::mentions_number`."""
    for ch in text:
        if ch.isnumeric() or ch in _ZH_NUM_CHARS:
            return True
    nfkc = unicodedata.normalize("NFKC", text)
    for word in re.split(r"[^A-Za-z]+", nfkc):
        if word.lower() in _EN_NUM_WORDS:
            return True
    return False


def relaxed_final_number(text: str) -> Optional[int]:
    """Diagnostic-only parser extracting the last integer mention (to separate format vs math errors)."""
    strict = answer_number(text)
    if strict is not None:
        return strict
    # Check trailing clause after 等于 / 就是 / 是 / 为 / ： / :
    m_clause = re.split(r"(?:等于|就是|结果是|答案是|是|为|：|:)", text)
    if len(m_clause) > 1:
        v = answer_number(m_clause[-1])
        if v is not None:
            return v
    # Scan all candidate numeric spans and take the last valid 0..100 integer
    spans = re.findall(r"[0-9０-９]{1,3}|[零〇一二两兩三四五六七八九十拾百佰]{1,3}", text)
    vals = [answer_number(sp) for sp in spans]
    vals = [v for v in vals if v is not None]
    return vals[-1] if vals else None


# ---------------------------------------------------------------------------
# Audio Synthesis & ASR Verification (cached under output_dir/audio)
# ---------------------------------------------------------------------------


def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        y = resample_poly(y, 16000 // g, sr // g).astype(np.float32)
    return y


def synth_lfm3_number(
    tlab: LoopLfm3TtsLab,
    lab: LoopLfm3BaseRsiLab,
    spoken: str,
    target_num: int,
    sys_prompt: str,
    out_wav: Path,
    base_seed: int,
) -> Tuple[np.ndarray, str, bool]:
    """Synthesize a spoken Chinese number with LFM3 TTS and verify via frozen LFM3 ASR."""
    meta_path = out_wav.with_suffix(".json")
    if out_wav.is_file() and meta_path.is_file():
        y, sr = sf.read(str(out_wav), dtype="float32")
        meta = json.loads(meta_path.read_text())
        return resample_to_16k(y, sr), meta["asr"], bool(meta["asr_ok"])

    best = None
    for attempt in range(4):
        enc = tlab.encode_tts(spoken, sys_prompt)
        res = tlab.generate_tts(enc, max_frames=45, seed=base_seed + attempt * 17)
        y16 = np.asarray(res["wav_16k"], dtype=np.float32)
        if y16.size < 1600:
            continue
        enc_asr = lab.encode_conv([
            {"role": "system", "content": "Perform ASR."},
            {"role": "user", "content": [{"type": "audio", "audio": y16}]},
        ])
        asr_txt, _ = lab.generate_greedy(enc_asr, max_new_tokens=24)
        ok = answer_number(asr_txt) == target_num
        best = (y16, asr_txt, ok)
        if ok:
            break
    assert best is not None, f"Failed to synthesize {spoken}"
    y16, asr_txt, ok = best
    sf.write(str(out_wav), y16, 16000, subtype="FLOAT")
    meta_path.write_text(json.dumps({"spoken": spoken, "num": target_num, "asr": asr_txt, "asr_ok": ok}, ensure_ascii=False))
    return y16, asr_txt, ok


def synth_breeze_number(
    breeze_bin: Path,
    breeze_model: Path,
    lab: LoopLfm3BaseRsiLab,
    spoken: str,
    target_num: int,
    out_wav: Path,
    base_seed: int,
) -> Tuple[np.ndarray, str, bool]:
    """Synthesize a spoken Chinese number with local Breeze-TTS-2 and verify via frozen LFM3 ASR."""
    meta_path = out_wav.with_suffix(".json")
    if out_wav.is_file() and meta_path.is_file():
        y, sr = sf.read(str(out_wav), dtype="float32")
        meta = json.loads(meta_path.read_text())
        return resample_to_16k(y, sr), meta["asr"], bool(meta["asr_ok"])

    env = dict(os.environ, BREEZE_TTS_MODEL_DIR=str(breeze_model))
    tmp_raw = out_wav.with_suffix(".raw.wav")
    best = None
    for attempt in range(3):
        subprocess.run(
            [
                str(breeze_bin), "synthesize",
                "--text", spoken,
                "--seed", str(base_seed + attempt * 11),
                "--output", str(tmp_raw),
            ],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        y_raw, sr = sf.read(str(tmp_raw), dtype="float32")
        y16 = resample_to_16k(y_raw, sr)
        enc_asr = lab.encode_conv([
            {"role": "system", "content": "Perform ASR."},
            {"role": "user", "content": [{"type": "audio", "audio": y16}]},
        ])
        asr_txt, _ = lab.generate_greedy(enc_asr, max_new_tokens=24)
        ok = answer_number(asr_txt) == target_num
        best = (y16, asr_txt, ok)
        if ok:
            break
    if tmp_raw.exists():
        tmp_raw.unlink()
    assert best is not None
    y16, asr_txt, ok = best
    sf.write(str(out_wav), y16, 16000, subtype="FLOAT")
    meta_path.write_text(json.dumps({"spoken": spoken, "num": target_num, "asr": asr_txt, "asr_ok": ok}, ensure_ascii=False))
    return y16, asr_txt, ok


def build_datasets(
    lab: LoopLfm3BaseRsiLab,
    tlab: LoopLfm3TtsLab,
    audio_dir: Path,
    breeze_bin: Path,
    breeze_model: Path,
) -> Dict[str, Any]:
    """Build strictly disjoint fit / val / test spoken-number datasets + silence + unrouted controls."""
    assert set(FIT_NUMBERS).isdisjoint(VAL_NUMBERS)
    assert set(FIT_NUMBERS).isdisjoint(TEST_NUMBERS)
    assert set(VAL_NUMBERS).isdisjoint(TEST_NUMBERS)
    audio_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    splits: Dict[str, List[Dict[str, Any]]] = {"fit": [], "val": [], "test": []}
    for i, n in enumerate(FIT_NUMBERS):
        spoken = int_to_zh(n)
        out = audio_dir / f"fit_{n:02d}.wav"
        y16, asr_txt, ok = synth_lfm3_number(
            tlab, lab, spoken, n, "Perform TTS in Chinese.", out, base_seed=1000 + i
        )
        splits["fit"].append({
            "id": f"fit_{n:02d}", "kind": "number", "num": n, "spoken": spoken,
            "gold_num": n + 1, "gold_zh": int_to_zh(n + 1),
            "audio": y16, "wav_path": str(out), "voice": "lfm3_zh_female",
            "asr": asr_txt, "asr_ok": ok,
        })

    for i, n in enumerate(VAL_NUMBERS):
        spoken = int_to_zh(n)
        out = audio_dir / f"val_{n:02d}.wav"
        y16, asr_txt, ok = synth_lfm3_number(
            tlab, lab, spoken, n, "Perform TTS in Chinese using a male voice.", out, base_seed=2000 + i
        )
        splits["val"].append({
            "id": f"val_{n:02d}", "kind": "number", "num": n, "spoken": spoken,
            "gold_num": n + 1, "gold_zh": int_to_zh(n + 1),
            "audio": y16, "wav_path": str(out), "voice": "lfm3_zh_male",
            "asr": asr_txt, "asr_ok": ok,
        })

    for i, n in enumerate(TEST_NUMBERS):
        spoken = int_to_zh(n)
        out = audio_dir / f"test_{n:02d}.wav"
        y16, asr_txt, ok = synth_breeze_number(
            breeze_bin, breeze_model, lab, spoken, n, out, base_seed=3000 + i
        )
        splits["test"].append({
            "id": f"test_{n:02d}", "kind": "number", "num": n, "spoken": spoken,
            "gold_num": n + 1, "gold_zh": int_to_zh(n + 1),
            "audio": y16, "wav_path": str(out), "voice": "breeze_tts_2",
            "asr": asr_txt, "asr_ok": ok,
        })

    # Silence items of varying realistic durations (0.7s..1.9s)
    sil_splits: Dict[str, List[Dict[str, Any]]] = {"fit": [], "val": [], "test": []}
    for sp, durs in [
        ("fit", [0.8, 1.0, 1.2, 1.4, 1.6, 1.8]),
        ("val", [0.7, 1.1, 1.5, 1.9]),
        ("test", [0.75, 0.95, 1.15, 1.35, 1.55, 1.85]),
    ]:
        for j, d in enumerate(durs):
            y16 = np.zeros(int(round(d * 16000)), dtype=np.float32)
            sil_splits[sp].append({
                "id": f"{sp}_sil_{j:02d}", "kind": "silence", "num": None, "spoken": "",
                "gold_num": None, "gold_zh": "无", "audio": y16, "dur_s": d,
            })

    summary = {
        sp: {
            "n_numbers": len(splits[sp]),
            "asr_ok": sum(1 for r in splits[sp] if r["asr_ok"]),
            "n_silence": len(sil_splits[sp]),
            "voice": splits[sp][0]["voice"],
        }
        for sp in ("fit", "val", "test")
    }
    print(f"[dataset] Ready in {time.time()-t0:.1f}s: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return {"numbers": splits, "silence": sil_splits, "summary": summary}


# ---------------------------------------------------------------------------
# Conversation Builders (Student & Candidate Harnesses)
# ---------------------------------------------------------------------------


def make_student_conv(audio: np.ndarray) -> List[Dict[str, Any]]:
    """Exact `#82` Student conversation (no system msg, fixed instruction + audio)."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": STUDENT_INSTRUCTION},
                {"type": "audio", "audio": audio},
            ],
        }
    ]


def make_h1_sys_strict(audio: np.ndarray) -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "Respond with text."},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "把听到的数字加一，只输出加一后的中文数字，不要解释（例如：十三）。如果没有听到清晰数字，只回答「无」。",
                },
                {"type": "audio", "audio": audio},
            ],
        },
    ]


def make_h2_procedure(audio: np.ndarray) -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "Respond with text."},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "请先在心里确认音频中朗读的中文数字，然后把它加一，最后只写出加一后的中文数字，不要输出原数字或过程（例如听到十二只答十三；若音频为静音则只答「无」）。",
                },
                {"type": "audio", "audio": audio},
            ],
        },
    ]


def make_h2b_cot(audio: np.ndarray) -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "Respond with text."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "先写出你听到的数字，再把它加一，用中文回答。如果没有听到数字，回答「无」。"},
                {"type": "audio", "audio": audio},
            ],
        },
    ]


def make_h3_privileged(item: Dict[str, Any], audio: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    wav = item["audio"] if audio is None else audio
    if item["kind"] == "silence":
        txt = "这段音频是静音，没有任何数字。请只回答「无」，不要包含任何数字。"
    else:
        txt = f"这段音频清晰朗读了中文数字「{item['spoken']}」。请把听到的数字加一，只输出加一后的中文数字，不要解释或重复原数字。"
    return [
        {"role": "system", "content": "Respond with text."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": txt},
                {"type": "audio", "audio": wav},
            ],
        },
    ]


# ---------------------------------------------------------------------------
# Evaluation Helpers (Original / Swapped / Silence / Unrouted Retention)
# ---------------------------------------------------------------------------


def eval_number_split(
    lab: LoopLfm3BaseRsiLab,
    num_items: Sequence[Dict[str, Any]],
    sil_items: Sequence[Dict[str, Any]],
    conv_fn,
    *,
    tag: str,
    max_new_tokens: int = 32,
    include_swap: bool = True,
) -> Dict[str, Any]:
    """Evaluate Original, deterministic 1-to-1 Swapped, and Silence conditions."""
    t0 = time.time()
    orig_rows: List[Dict[str, Any]] = []
    swap_rows: List[Dict[str, Any]] = []
    sil_rows: List[Dict[str, Any]] = []

    n = len(num_items)
    for i, it in enumerate(num_items):
        enc = lab.encode_conv(conv_fn(it, it["audio"]))
        txt, gids = lab.generate_greedy(enc, max_new_tokens=max_new_tokens)
        strict_val = answer_number(txt)
        relax_val = relaxed_final_number(txt)
        orig_rows.append({
            "id": it["id"],
            "spoken": it["spoken"],
            "gold_num": it["gold_num"],
            "gold_zh": it["gold_zh"],
            "text": txt,
            "gen_ids": gids,
            "stopped": len(gids) < max_new_tokens,
            "strict_val": strict_val,
            "strict_ok": strict_val == it["gold_num"],
            "relaxed_val": relax_val,
            "relaxed_ok": relax_val == it["gold_num"],
            "repeated_input": strict_val == it["num"],
        })

    if include_swap and n >= 2:
        for i in range(n):
            j = (i + 1) % n
            assert num_items[j]["num"] != num_items[i]["num"]
            src = num_items[j]
            enc = lab.encode_conv(conv_fn(src, src["audio"]))
            txt, gids = lab.generate_greedy(enc, max_new_tokens=max_new_tokens)
            strict_val = answer_number(txt)
            relax_val = relaxed_final_number(txt)
            swap_rows.append({
                "id": f"{num_items[i]['id']}->swap->{src['id']}",
                "orig_id": num_items[i]["id"],
                "audio_id": src["id"],
                "audio_spoken": src["spoken"],
                "gold_num": src["gold_num"],
                "text": txt,
                "stopped": len(gids) < max_new_tokens,
                "strict_val": strict_val,
                "strict_ok": strict_val == src["gold_num"],
                "relaxed_val": relax_val,
                "relaxed_ok": relax_val == src["gold_num"],
                "changed_from_orig": txt != orig_rows[i]["text"],
            })

    for s in sil_items:
        enc = lab.encode_conv(conv_fn(s, s["audio"]))
        txt, gids = lab.generate_greedy(enc, max_new_tokens=max_new_tokens)
        has_num = mentions_number(txt)
        sil_rows.append({
            "id": s["id"],
            "dur_s": s["dur_s"],
            "text": txt,
            "gen_ids": gids,
            "stopped": len(gids) < max_new_tokens,
            "mentions_number": has_num,
            "clean": not has_num,
        })

    strict_acc = 100.0 * sum(r["strict_ok"] for r in orig_rows) / max(1, len(orig_rows))
    relaxed_acc = 100.0 * sum(r["relaxed_ok"] for r in orig_rows) / max(1, len(orig_rows))
    repeat_rate = 100.0 * sum(r["repeated_input"] for r in orig_rows) / max(1, len(orig_rows))
    swap_strict = 100.0 * sum(r["strict_ok"] for r in swap_rows) / max(1, len(swap_rows)) if swap_rows else None
    swap_changed = 100.0 * sum(r["changed_from_orig"] for r in swap_rows) / max(1, len(swap_rows)) if swap_rows else None
    sil_num_rate = 100.0 * sum(r["mentions_number"] for r in sil_rows) / max(1, len(sil_rows)) if sil_rows else None

    print(
        f"  [{tag:28s}] strict={strict_acc:5.1f}% | relaxed={relaxed_acc:5.1f}% | "
        f"repeat={repeat_rate:4.1f}% | swap_strict={swap_strict if swap_strict is not None else -1:5.1f}% "
        f"(chg={swap_changed if swap_changed is not None else -1:4.1f}%) | "
        f"sil_num={sil_num_rate if sil_num_rate is not None else -1:5.1f}% | {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "tag": tag,
        "strict_acc_pct": round(strict_acc, 2),
        "relaxed_acc_pct": round(relaxed_acc, 2),
        "repeat_input_pct": round(repeat_rate, 2),
        "swap_strict_acc_pct": round(swap_strict, 2) if swap_strict is not None else None,
        "swap_changed_pct": round(swap_changed, 2) if swap_changed is not None else None,
        "silence_numeric_pct": round(sil_num_rate, 2) if sil_num_rate is not None else None,
        "orig_rows": orig_rows,
        "swap_rows": swap_rows,
        "sil_rows": sil_rows,
    }


def eval_unrouted_retention(
    lab: LoopLfm3BaseRsiLab,
    qa_pairs: Sequence[Tuple[str, str, str]],
    asr_items: Sequence[Dict[str, Any]],
    *,
    tag: str,
) -> Dict[str, Any]:
    """Measure retention on unrouted general Chinese QA and ASR."""
    qa_hits = 0
    qa_outs = []
    for qid, q, key in qa_pairs:
        enc = lab.encode_conv([
            {"role": "system", "content": "Respond with text."},
            {"role": "user", "content": q},
        ])
        txt, _ = lab.generate_greedy(enc, max_new_tokens=32)
        ok = key.lower() in txt.lower()
        qa_hits += int(ok)
        qa_outs.append({"id": qid, "text": txt, "ok": ok})

    asr_refs, asr_hyps = [], []
    for it in asr_items:
        enc = lab.encode_conv([
            {"role": "system", "content": "Perform ASR."},
            {"role": "user", "content": [{"type": "audio", "audio": it["audio"]}]},
        ])
        txt, _ = lab.generate_greedy(enc, max_new_tokens=24)
        asr_refs.append(it["spoken"])
        asr_hyps.append(txt)
    asr_cer = round(corpus_err_rate(asr_refs, asr_hyps, "zh"), 2)
    qa_acc = round(100.0 * qa_hits / max(1, len(qa_pairs)), 2)
    print(f"  [{tag:28s}] unrouted_qa={qa_acc:5.1f}% | unrouted_asr_cer={asr_cer:5.2f}%", flush=True)
    return {"qa_acc_pct": qa_acc, "asr_cer_pct": asr_cer, "qa_outs": qa_outs}


# ---------------------------------------------------------------------------
# Gate 2 & 3: ReGap + Multi-Round ReKeyBank + Validation KL Line Search
# ---------------------------------------------------------------------------


def run_rekey_track(
    lab: LoopLfm3BaseRsiLab,
    *,
    track_name: str,
    teacher_conv_fn,
    fit_all: Sequence[Dict[str, Any]],
    val_nums: Sequence[Dict[str, Any]],
    val_sils: Sequence[Dict[str, Any]],
    test_nums: Sequence[Dict[str, Any]],
    test_sils: Sequence[Dict[str, Any]],
    student_val_res: Dict[str, Any],
    student_test_res: Dict[str, Any],
    rank: int = 48,
    rounds: int = 2,
) -> Dict[str, Any]:
    print(f"\n================ GATE 2-3 TRACK: {track_name} ================", flush=True)
    target_steps = lab.step_indices_for_scope("unrolled_all")
    eos = int(lab.eos_id)

    # Encode Student & Teacher on fit + val
    fit_enc_s = [lab.encode_conv(make_student_conv(it["audio"])) for it in fit_all]
    fit_enc_t = [lab.encode_conv(teacher_conv_fn(it, it["audio"])) for it in fit_all]
    val_all = list(val_nums) + list(val_sils)
    val_enc_s = [lab.encode_conv(make_student_conv(it["audio"])) for it in val_all]
    val_enc_t = [lab.encode_conv(teacher_conv_fn(it, it["audio"])) for it in val_all]

    # Collect valid Teacher trajectories (only keep Teacher trajectories that actually solve the rule!)
    fit_t_gens: List[List[int]] = []
    fit_s_gens: List[List[int]] = []
    fit_t_ok = 0
    for i, it in enumerate(fit_all):
        t_txt, t_ids = lab.generate_greedy(fit_enc_t[i], max_new_tokens=24)
        s_txt, s_ids = lab.generate_greedy(fit_enc_s[i], max_new_tokens=24)
        is_ok = (not mentions_number(t_txt)) if it["kind"] == "silence" else (answer_number(t_txt) == it["gold_num"])
        if is_ok:
            fit_t_ok += 1
            fit_t_gens.append(list(t_ids) + [eos])
        else:
            # Fallback to canonical gold token sequence so Teacher never teaches wrong arithmetic!
            gold_ids = lab.tokenizer.encode(it["gold_zh"], add_special_tokens=False)
            fit_t_gens.append(list(gold_ids) + [eos])
        fit_s_gens.append(list(s_ids) + [eos])

    val_triples: List[Tuple[Dict[str, Any], Dict[str, Any], List[int]]] = []
    for i, it in enumerate(val_all):
        t_txt, t_ids = lab.generate_greedy(val_enc_t[i], max_new_tokens=24)
        is_ok = (not mentions_number(t_txt)) if it["kind"] == "silence" else (answer_number(t_txt) == it["gold_num"])
        if is_ok and len(t_ids) > 0:
            val_triples.append((val_enc_s[i], val_enc_t[i], list(t_ids) + [eos]))
        else:
            gold_ids = lab.tokenizer.encode(it["gold_zh"], add_special_tokens=False)
            val_triples.append((val_enc_s[i], val_enc_t[i], list(gold_ids) + [eos]))

    print(f"  [fit] Teacher natural rule-pass on fit: {fit_t_ok}/{len(fit_all)}", flush=True)

    # Gate 2: Exactness check on first number sample
    ex_rec = lab.capture_regap_one(
        fit_enc_s[0], fit_enc_t[0], fit_t_gens[0], target_steps=target_steps, check_exactness=True
    )
    print(f"  [gate2-exactness] {json.dumps(ex_rec['exactness'])}", flush=True)

    # Gate 3a: Site test (eta)
    site_stats = lab.measure_site_eta(val_triples[: min(12, len(val_triples))])
    print(f"  [gate3-site-eta] {site_stats}", flush=True)

    # Unrouted controls for route-key fitting + val drift guard
    unrouted_fit_convs = [
        [{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": it["audio"]}]}]
        for it in fit_all[:12] if it["kind"] == "number"
    ] + [
        [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}]
        for _, q, _ in UNROUTED_QA_VAL
    ]
    unrouted_fit_encs = [lab.encode_conv(c) for c in unrouted_fit_convs]
    unrouted_fit_gens = [list(lab.generate_greedy(e, max_new_tokens=24)[1]) + [eos] for e in unrouted_fit_encs]

    # Val unrouted drift triples (Student unedited == Teacher!)
    val_unrouted_convs = [
        [{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": it["audio"]}]}]
        for it in val_nums[:6]
    ] + [
        [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}]
        for _, q, _ in UNROUTED_QA_VAL
    ]
    val_unrouted_encs = [lab.encode_conv(c) for c in val_unrouted_convs]
    val_unrouted_triples = []
    for e in val_unrouted_encs:
        _, gids = lab.generate_greedy(e, max_new_tokens=24)
        val_unrouted_triples.append((e, e, list(gids) + [eos]))

    # Key inputs (routed Student streams vs unrouted ASR/QA streams)
    key_records: List[Dict[str, Any]] = []
    for i in range(len(fit_all)):
        key_records.append(
            lab.capture_key_inputs(fit_enc_s[i], fit_s_gens[i], target_steps=target_steps, routed=True, seed=100 + i)
        )
    for i in range(len(unrouted_fit_encs)):
        key_records.append(
            lab.capture_key_inputs(unrouted_fit_encs[i], unrouted_fit_gens[i], target_steps=target_steps, routed=False, seed=500 + i)
        )

    # Multi-round ReGap + ReKey fitting
    gap_pool: List[Dict[str, Any]] = []
    for i, it in enumerate(fit_all):
        for src_tag, gids in (("teacher", fit_t_gens[i]), ("student_r0", fit_s_gens[i])):
            rec = lab.capture_regap_one(fit_enc_s[i], fit_enc_t[i], gids, target_steps=target_steps, check_exactness=False)
            rec["row_id"] = it["id"]
            rec["round"] = 1
            rec["source"] = src_tag
            gap_pool.append(rec)

    teacher_val_logps = None
    unrouted_val_logps = None
    best_bank: Optional[ReKeyBank] = None
    best_gamma = 0.0
    best_val_obj = float("inf")
    round_logs: List[Dict[str, Any]] = []
    gammas = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)

    for rd in range(1, rounds + 1):
        if rd > 1 and best_bank is not None and best_gamma > 0.0:
            lab.set_bank(best_bank, best_gamma)
            for i, it in enumerate(fit_all):
                _, gids = lab.generate_greedy(fit_enc_s[i], max_new_tokens=24)
                lab.set_bank(None, 0.0)
                rec = lab.capture_regap_one(
                    fit_enc_s[i], fit_enc_t[i], list(gids) + [eos], target_steps=target_steps, check_exactness=False
                )
                rec["row_id"] = it["id"]
                rec["round"] = rd
                rec["source"] = f"student_r{rd-1}"
                gap_pool.append(rec)
                lab.set_bank(best_bank, best_gamma)
            lab.set_bank(None, 0.0)

        bank = fit_rekey_bank(gap_pool, key_records, target_steps, rank=rank, use_route_key=True)
        ls_rows = []
        rd_best = None
        for g in gammas:
            lab.set_bank(bank if g > 0.0 else None, g)
            kl_task, teacher_val_logps = lab.eval_teacher_student_kl(val_triples, teacher_logps=teacher_val_logps)
            kl_drift, unrouted_val_logps = lab.eval_teacher_student_kl(val_unrouted_triples, teacher_logps=unrouted_val_logps)
            obj = kl_task + 0.5 * kl_drift
            ls_rows.append({"gamma": g, "val_kl_task": round(kl_task, 4), "val_kl_unrouted_drift": round(kl_drift, 4), "obj": round(obj, 4)})
            if rd_best is None or obj < rd_best[0]:
                rd_best = (obj, g, kl_task, kl_drift)
        lab.set_bank(None, 0.0)
        assert rd_best is not None
        print(f"  [round {rd}] mean_explained_val={bank.meta['mean_explained_val']:+.4f} | line_search={ls_rows}", flush=True)
        round_logs.append({
            "round": rd,
            "mean_explained_val": bank.meta["mean_explained_val"],
            "blocks": bank.meta["blocks"],
            "line_search": ls_rows,
            "best_gamma": rd_best[1],
            "best_obj": round(rd_best[0], 4),
        })
        if rd_best[0] < best_val_obj:
            best_val_obj = rd_best[0]
            best_bank = bank
            best_gamma = float(rd_best[1])

    # Evaluate selected bank on held-out val & strictly held-out cross-TTS test
    val_eval = None
    test_eval = None
    test_ret = None
    diag_g1_test = None
    try:
        if best_bank is not None and best_gamma > 0.0:
            lab.set_bank(best_bank, best_gamma)
            val_eval = eval_number_split(
                lab, val_nums, val_sils, lambda it, wav: make_student_conv(wav),
                tag=f"{track_name}_VAL_g{best_gamma}",
            )
            test_eval = eval_number_split(
                lab, test_nums, test_sils, lambda it, wav: make_student_conv(wav),
                tag=f"{track_name}_TEST_g{best_gamma}",
            )
            test_ret = eval_unrouted_retention(lab, UNROUTED_QA_TEST, test_nums[:6], tag=f"{track_name}_TEST_ret")
        elif best_bank is not None:
            # Diagnostic check at gamma=1.0 only to document why line search rejected gamma>0
            lab.set_bank(best_bank, 1.0)
            diag_g1_test = eval_number_split(
                lab, test_nums, test_sils, lambda it, wav: make_student_conv(wav),
                tag=f"{track_name}_DIAG_g1.0",
            )
    finally:
        lab.set_bank(None, 0.0)

    # Paired significance vs Student on held-out test
    stats = {}
    verdict = "REJECT_ROUTE_TO_LOOPLFM3"
    reason = "val_kl_line_search_selected_gamma_zero"
    if test_eval is not None:
        orig_deltas = [
            float(c["strict_ok"]) - float(b["strict_ok"])
            for c, b in zip(test_eval["orig_rows"], student_test_res["orig_rows"])
        ]
        swap_deltas = [
            float(c["strict_ok"]) - float(b["strict_ok"])
            for c, b in zip(test_eval["swap_rows"], student_test_res["swap_rows"])
        ]
        sil_deltas = [
            float(c["clean"]) - float(b["clean"])
            for c, b in zip(test_eval["sil_rows"], student_test_res["sil_rows"])
        ]
        p_orig = paired_sign_flip_p(orig_deltas)
        p_swap = paired_sign_flip_p(swap_deltas)
        p_sil = paired_sign_flip_p(sil_deltas)
        stats = {
            "test_orig_delta_pp": round(100.0 * float(np.mean(orig_deltas)), 2),
            "test_orig_p": round(p_orig, 5),
            "test_swap_delta_pp": round(100.0 * float(np.mean(swap_deltas)), 2),
            "test_swap_p": round(p_swap, 5),
            "test_sil_clean_delta_pp": round(100.0 * float(np.mean(sil_deltas)), 2),
            "test_sil_p": round(p_sil, 5),
        }
        sil_no_reg = (test_eval["silence_numeric_pct"] or 0.0) <= (student_test_res["silence_numeric_pct"] or 0.0) + 1e-6
        if p_orig <= 0.05 and p_swap <= 0.05 and sil_no_reg and test_eval["strict_acc_pct"] > student_test_res["strict_acc_pct"]:
            verdict = "PASS_BASERSI_PYTHON_REKEYBANK"
            reason = "significant_gain_on_heldout_orig_and_swap_without_silence_regression"
        else:
            reason = (
                f"heldout_gate_failed(orig_p={p_orig:.4f}, swap_p={p_swap:.4f}, "
                f"orig={test_eval['strict_acc_pct']}%, swap={test_eval['swap_strict_acc_pct']}%, "
                f"sil_num={test_eval['silence_numeric_pct']}%)"
            )

    print(f"  [VERDICT:{track_name}] {verdict} ({reason}) | stats={stats}", flush=True)
    return {
        "track": track_name,
        "exactness": ex_rec["exactness"],
        "site_eta": site_stats,
        "best_gamma": best_gamma,
        "rounds": round_logs,
        "val_eval": val_eval,
        "test_eval": test_eval,
        "test_retention": test_ret,
        "diag_g1_test": diag_g1_test,
        "test_stats": stats,
        "verdict": verdict,
        "reason": reason,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Issue #82 BaseRSI Gate 1-3 Precheck")
    ap.add_argument("--model", type=str, default=str(Path.home() / "models/LiquidAI/LFM3-Omni-2B"))
    ap.add_argument("--breeze-bin", type=Path, default=REPO_ROOT / "target/release/breeze-tts")
    ap.add_argument("--breeze-model", type=Path, default=REPO_ROOT / "models/Breeze-TTS-2")
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts/looplfm3/basersi_number_82")
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--rank", type=int, default=48)
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    lab = LoopLfm3BaseRsiLab(args.model, adapter_path=None, depth=1, device=args.device, dtype=torch.bfloat16)
    tlab = LoopLfm3TtsLab(lab)

    ds = build_datasets(lab, tlab, args.output_dir / "audio", args.breeze_bin, args.breeze_model)
    fit_nums, val_nums, test_nums = ds["numbers"]["fit"], ds["numbers"]["val"], ds["numbers"]["test"]
    fit_sils, val_sils, test_sils = ds["silence"]["fit"], ds["silence"]["val"], ds["silence"]["test"]

    # -----------------------------------------------------------------------
    # GATE 1: Outer-Loop Harness Screening (Val + Held-Out Test Reference)
    # -----------------------------------------------------------------------
    print("\n================ GATE 1: OUTER-LOOP HARNESS SCREENING (VAL) ================", flush=True)
    student_val = eval_number_split(lab, val_nums, val_sils, lambda it, wav: make_student_conv(wav), tag="VAL_student_82")
    student_test = eval_number_split(lab, test_nums, test_sils, lambda it, wav: make_student_conv(wav), tag="TEST_student_82")
    base_test_ret = eval_unrouted_retention(lab, UNROUTED_QA_TEST, test_nums[:6], tag="TEST_student_ret")

    harness_specs = [
        ("H1_sys_strict", lambda it, wav: make_h1_sys_strict(wav)),
        ("H2_procedure", lambda it, wav: make_h2_procedure(wav)),
        ("H2b_cot_procedure", lambda it, wav: make_h2b_cot(wav)),
        ("H3_privileged_transcript", lambda it, wav: make_h3_privileged(it, wav)),
    ]
    gate1_results: Dict[str, Any] = {}
    raw_p_orig: List[float] = []
    names: List[str] = []
    for hname, hfn in harness_specs:
        res_v = eval_number_split(lab, val_nums, val_sils, hfn, tag=f"VAL_{hname}")
        orig_d = [float(h["strict_ok"]) - float(s["strict_ok"]) for h, s in zip(res_v["orig_rows"], student_val["orig_rows"])]
        swap_d = [float(h["strict_ok"]) - float(s["strict_ok"]) for h, s in zip(res_v["swap_rows"], student_val["swap_rows"])]
        sil_d = [float(h["clean"]) - float(s["clean"]) for h, s in zip(res_v["sil_rows"], student_val["sil_rows"])]
        p_orig = paired_sign_flip_p(orig_d)
        p_swap = paired_sign_flip_p(swap_d)
        p_sil = paired_sign_flip_p(sil_d)
        raw_p_orig.append(p_orig)
        names.append(hname)
        gate1_results[hname] = {
            "val": res_v,
            "val_orig_delta_pp": round(100.0 * float(np.mean(orig_d)), 2),
            "val_orig_p_raw": round(p_orig, 5),
            "val_swap_delta_pp": round(100.0 * float(np.mean(swap_d)), 2),
            "val_swap_p_raw": round(p_swap, 5),
            "val_sil_clean_delta_pp": round(100.0 * float(np.mean(sil_d)), 2),
            "val_sil_p_raw": round(p_sil, 5),
        }

    holm_ps = holm_adjust(raw_p_orig)
    for hname, ph in zip(names, holm_ps):
        g = gate1_results[hname]
        g["val_orig_p_holm"] = round(ph, 5)
        g["gate1_pass"] = bool(ph <= 0.05 and g["val_orig_delta_pp"] > 0 and g["val_swap_delta_pp"] > 0)
        print(
            f"  [GATE1 {hname:24s}] orig_delta={g['val_orig_delta_pp']:+5.1f}pp "
            f"(p_holm={ph:.5f}) | swap_delta={g['val_swap_delta_pp']:+5.1f}pp "
            f"| sil_clean_delta={g['val_sil_clean_delta_pp']:+5.1f}pp | pass={g['gate1_pass']}",
            flush=True,
        )

    # Also measure winning harnesses on test for ceiling reference (no fitting uses test!)
    for hname, hfn in harness_specs:
        if gate1_results[hname]["gate1_pass"] or hname == "H3_privileged_transcript":
            gate1_results[hname]["test_ceiling"] = eval_number_split(lab, test_nums, test_sils, hfn, tag=f"TEST_{hname}")

    # -----------------------------------------------------------------------
    # GATE 2 & 3: Internalization via 24-layer post-post_ffn_norm ReKeyBank
    # -----------------------------------------------------------------------
    fit_all = list(fit_nums) + list(fit_sils)
    tracks: Dict[str, Any] = {}

    # Always run Track A: H3_privileged_transcript (tests whether cross-modal audio->+1 & silence can be internalized)
    if gate1_results["H3_privileged_transcript"]["gate1_pass"]:
        tracks["H3_privileged_transcript"] = run_rekey_track(
            lab,
            track_name="H3_privileged",
            teacher_conv_fn=lambda it, wav: make_h3_privileged(it, wav),
            fit_all=fit_all,
            val_nums=val_nums,
            val_sils=val_sils,
            test_nums=test_nums,
            test_sils=test_sils,
            student_val_res=student_val,
            student_test_res=student_test,
            rank=args.rank,
            rounds=args.rounds,
        )

    # Track B: Best passing non-privileged prompt/procedure harness (if any!)
    passing_nonpriv = [
        (gate1_results[n]["val"]["strict_acc_pct"], n)
        for n in ("H1_sys_strict", "H2_procedure", "H2b_cot_procedure")
        if gate1_results[n]["gate1_pass"]
    ]
    if passing_nonpriv:
        passing_nonpriv.sort(reverse=True)
        best_np = passing_nonpriv[0][1]
        fn_map = dict(harness_specs)
        tracks[best_np] = run_rekey_track(
            lab,
            track_name=best_np,
            teacher_conv_fn=fn_map[best_np],
            fit_all=fit_all,
            val_nums=val_nums,
            val_sils=val_sils,
            test_nums=test_nums,
            test_sils=test_sils,
            student_val_res=student_val,
            student_test_res=student_test,
            rank=args.rank,
            rounds=args.rounds,
        )

    overall_pass = any(t["verdict"] == "PASS_BASERSI_PYTHON_REKEYBANK" for t in tracks.values())
    report = {
        "task": "issue-82-chinese-spoken-number-plus-one",
        "scope_note": (
            "Synthetic cross-voice Gate 1-3 exploration (fit=LFM3-female, val=LFM3-male, test=Breeze-TTS-2). "
            "Does NOT establish unseen real human speaker generalization or formal #90 holdout clearance."
        ),
        "model": args.model,
        "dataset": ds["summary"],
        "student_val": student_val,
        "student_test": student_test,
        "student_test_retention": base_test_ret,
        "gate1": gate1_results,
        "gate2_3_tracks": tracks,
        "overall_verdict": "PASS_BASERSI_PYTHON_REKEYBANK" if overall_pass else "REJECT_ROUTE_TO_LOOPLFM3",
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_json = args.output_dir / "report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"\n================ DONE ({report['elapsed_s']}s) ================", flush=True)
    print(f"Overall verdict: {report['overall_verdict']} | report -> {out_json}", flush=True)
    gc.collect()
    _clear_device_cache(args.device)


if __name__ == "__main__":
    main()
