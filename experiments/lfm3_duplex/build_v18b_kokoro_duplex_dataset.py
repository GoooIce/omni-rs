#!/usr/bin/env python3
"""Step 1 (V18b): De-boilerplated, high-diversity Chinese spoken corpus + 0-cost Kokoro zf_039 synthesis (9-12h).

Hard pre-training diversity gates (enforced on BOTH selected pool and final ASR-kept dataset,
logged in `dataset_manifest.json` with direct V18 vs V18b comparison):
  - Unique Hanzi >= 3,300 (vs V18 2,653)
  - Unique toned pinyin syllables (pypinyin Style.TONE3 incl. tone 5) >= 1,180 / 1,300 (vs V18 1,041)
  - Top-10 4-char opening prefix share <= 5.0% AND single 4-char prefix <= 1.5% (vs V18 19.1% / 8.71%)
  - Rows containing >= 3-occurrence 8-gram <= 5.0% (vs V18 22.5%)
  - Zero Magpie TTS calls, zero Stock audio targets, frozen Stock ASR filter <= 0.06 (Mean < 0.015),
    frozen LiquidCodec int16 12-codebook cache, 80 val clips (40 SQA + 40 diverse TTS),
    strict `assert_zero_leakage` (0 violations).

Two stages (same two-venv pattern as V17/V18, zero pollution to omni-rs .venv):
  1. `--stage select-and-synth` (run with chat-scratch Kokoro venv, which has kokoro + pypinyin):
     - Reuses clean non-boilerplate SQA/TTS clips from V18 (`v18_kokoro_codec_cache.pt`)
     - Streams strictly disjoint real-human Chinese spoken transcripts from `devnas` (SmoothConv + MagicHub G0021-G0024)
     - Streams text-only balanced Mandarin sentences from `yvonne66/BZNSYP_new` via HF datasets-server API (0 audio bytes!)
     - Greedily selects high-diversity sentences maximizing toned syllable & Hanzi coverage under strict 4-char prefix & 8-gram caps
     - Synthesizes ONLY new non-cached clips on MPS with Kokoro-82M-v1.1-zh (`zf_039`)
  2. `--stage asr-and-encode` (run with `artifacts/looplfm3/.venv/bin/python`):
     - Screens 100% of newly synthesized WAVs via batched frozen Stock LFM3-Omni-2B ASR (`align_cer <= 0.06`)
     - Encodes kept WAVs via frozen LiquidCodec (`int16` 12-codebook) and merges with reused V18 codecs
     - Splits 80 held-out val clips (40 SQA + 40 diverse TTS), verifies `assert_zero_leakage`, deletes `_tmp_wavs/`
  3. `--stage finalize-manifest` (run with chat-scratch Kokoro venv for exact `pypinyin` audit):
     - Re-computes all 4 diversity gates on the FINAL kept dataset, asserts every hard gate PASS,
       and writes `dataset_manifest.json` with V18 vs V18b comparison table.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from build_v17_kokoro_deaccent_dataset import (
    DEFAULT_BASE_DIR,
    DEFAULT_CANARY_META,
    DEFAULT_V13_DIR,
    DEFAULT_V14_DIR,
    KOKORO_CACHE_SNAP,
    KOKORO_VOICE_PT,
    OFFICIAL_TTS_ZH_FEMALE,
    S01_TO_S10,
    STOCK_MODEL_DIR,
    _batch_transcribe_16k,
    build_standalone_guard,
    check_standalone_leakage,
    clean_kokoro_text_ok,
    count_zh_chars,
    norm_zh,
    read_wav_24k_f32,
    write_wav_24k_mono,
)
from build_v18_kokoro_duplex_dataset import V18_BACKCHANNEL_PHRASES, _load_jsonl, build_sqa_lookup_maps

DEFAULT_V18_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18_kokoro_duplex" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18b_kokoro_duplex" / "dataset"

CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
PROSODY_TAG_RE = re.compile(r"#\d")
BOILERPLATE_PREFIXES = (
    "当然可以", "好的请问", "好的请告", "你好我可", "好的我可", "你好当然",
    "当然我会", "由于没有", "好的请给", "你好明天", "很高兴为", "当然没问",
    "好的没问", "您好请问", "你好请问", "好的请您", "我可以帮", "很抱歉我",
)

# Exact V18 baseline numbers from `v18_diversity_and_eval_audit.md` for manifest comparison
V18_AUDIT_BASELINE = {
    "total_clips": 3512,
    "total_hours": 8.59,
    "sqa_clips": 2807,
    "tts_clips": 705,
    "minimind_share_pct": 80.4,
    "unique_hanzi": 2653,
    "unique_toned_syllables": 1041,
    "unique_base_syllables": 391,
    "top1_4char_prefix_pct": 8.71,
    "top10_4char_prefix_pct": 19.1,
    "rep8gram_ge3_row_pct": 22.5,
}

# Hard V18b gates from spec
GATE_UNIQUE_HANZI = 3300
GATE_UNIQUE_TONED_SYLLABLES = 1180
GATE_SINGLE_4CHAR_PREFIX_PCT = 1.5
GATE_TOP10_4CHAR_PREFIX_PCT = 5.0
GATE_REP8GRAM_GE3_ROW_PCT = 5.0


def extract_cjk_only(text: str) -> str:
    return "".join(CJK_CHAR_RE.findall(text))


def get_ngrams(cjk: str, n: int = 8) -> Set[str]:
    if len(cjk) < n:
        return set()
    return {cjk[i : i + n] for i in range(len(cjk) - n + 1)}


def text_toned_syllables(text: str) -> Tuple[Set[str], Set[str]]:
    """Return (toned_syllables, base_syllables) using pypinyin Style.TONE3 with neutral_tone_with_five=True."""
    from pypinyin import Style, lazy_pinyin

    cjk = extract_cjk_only(text)
    if not cjk:
        return set(), set()
    pys = lazy_pinyin(cjk, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
    toned: Set[str] = set()
    base: Set[str] = set()
    for p in pys:
        p = p.strip().lower()
        if p and p[-1] in "12345" and p[:-1].isalpha():
            toned.add(p)
            base.add(p[:-1])
    return toned, base


def compute_diversity_metrics(texts: Sequence[str]) -> Dict[str, Any]:
    """Compute exact V18-audit-compatible diversity metrics over a list of texts."""
    n_rows = len(texts)
    hanzi_ctr: Counter[str] = Counter()
    toned_ctr: Counter[str] = Counter()
    base_ctr: Counter[str] = Counter()
    pref4_ctr: Counter[str] = Counter()
    ng8_ctr: Counter[str] = Counter()
    row_ng8s: List[Set[str]] = []
    char_lens: List[int] = []
    cjk_lens: List[int] = []

    from pypinyin import Style, lazy_pinyin

    for t in texts:
        char_lens.append(len(t))
        cjk = extract_cjk_only(t)
        cjk_lens.append(len(cjk))
        hanzi_ctr.update(cjk)
        if len(cjk) >= 4:
            pref4_ctr[cjk[:4]] += 1
        ngs = get_ngrams(cjk, 8)
        row_ng8s.append(ngs)
        for g in ngs:
            ng8_ctr[g] += 1
        if cjk:
            pys = lazy_pinyin(cjk, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
            for p in pys:
                p = p.strip().lower()
                if p and p[-1] in "12345" and p[:-1].isalpha():
                    toned_ctr[p] += 1
                    base_ctr[p[:-1]] += 1

    rep8_set = {g for g, c in ng8_ctr.items() if c >= 3}
    rep8_rows = sum(1 for ngs in row_ng8s if any(g in rep8_set for g in ngs))
    top10_pref4 = pref4_ctr.most_common(10)
    top10_cnt = sum(c for _, c in top10_pref4)
    top1_cnt = top10_pref4[0][1] if top10_pref4 else 0

    arr_c = np.asarray(char_lens, dtype=np.float64) if char_lens else np.zeros(1)
    arr_z = np.asarray(cjk_lens, dtype=np.float64) if cjk_lens else np.zeros(1)

    metrics = {
        "n_rows": n_rows,
        "total_hanzi": int(sum(hanzi_ctr.values())),
        "unique_hanzi": len(hanzi_ctr),
        "unique_toned_syllables": len(toned_ctr),
        "unique_base_syllables": len(base_ctr),
        "top1_4char_prefix": top10_pref4[0][0] if top10_pref4 else "",
        "top1_4char_prefix_count": int(top1_cnt),
        "top1_4char_prefix_pct": round(100.0 * top1_cnt / max(1, n_rows), 3),
        "top10_4char_prefix_count": int(top10_cnt),
        "top10_4char_prefix_pct": round(100.0 * top10_cnt / max(1, n_rows), 3),
        "top10_4char_prefixes": [[k, int(c), round(100.0 * c / max(1, n_rows), 3)] for k, c in top10_pref4],
        "rep8gram_ge3_unique": len(rep8_set),
        "rep8gram_ge3_rows": int(rep8_rows),
        "rep8gram_ge3_row_pct": round(100.0 * rep8_rows / max(1, n_rows), 3),
        "char_len_p10_p50_p90": [
            round(float(np.percentile(arr_c, 10)), 1),
            round(float(np.percentile(arr_c, 50)), 1),
            round(float(np.percentile(arr_c, 90)), 1),
        ],
        "cjk_len_p10_p50_p90": [
            round(float(np.percentile(arr_z, 10)), 1),
            round(float(np.percentile(arr_z, 50)), 1),
            round(float(np.percentile(arr_z, 90)), 1),
        ],
    }
    gates = {
        "unique_hanzi_ge_3300": metrics["unique_hanzi"] >= GATE_UNIQUE_HANZI,
        "unique_toned_syllables_ge_1180": metrics["unique_toned_syllables"] >= GATE_UNIQUE_TONED_SYLLABLES,
        "top1_4char_prefix_le_1p5": metrics["top1_4char_prefix_pct"] <= GATE_SINGLE_4CHAR_PREFIX_PCT,
        "top10_4char_prefix_le_5p0": metrics["top10_4char_prefix_pct"] <= GATE_TOP10_4CHAR_PREFIX_PCT,
        "rep8gram_ge3_row_pct_le_5p0": metrics["rep8gram_ge3_row_pct"] <= GATE_REP8GRAM_GE3_ROW_PCT,
    }
    gates["all_passed"] = all(gates.values())
    metrics["gates"] = gates
    return metrics


def fetch_devnas_human_transcripts(cache_path: Path, seed: int = 20261229) -> List[Dict[str, Any]]:
    """Stream strictly disjoint real-human Chinese spoken transcripts (TEXT ONLY, 0 audio bytes) from devnas."""
    if cache_path.is_file():
        rows = _load_jsonl(cache_path)
        if len(rows) >= 2000:
            print(f"[Source A devnas] Reused {len(rows)} cached human transcripts from {cache_path}", flush=True)
            return rows

    # Load all banned sessions (eval H01-H03, human_disjoint ASR clips, duplex-corpus human sessions)
    banned_sessions: Set[str] = {
        "A1012_S0006_0",
        "G0019",
        "G0020",
        "1768222170_J69W8eR90d",
        "1768400338_l2q9X4L17d",
    }
    # Also exclude exact sessions already used in v13 human_disjoint ASR so there is zero overlap
    for r in _load_jsonl(DEFAULT_V13_DIR / "human_disjoint.jsonl"):
        cid = str(r.get("clip_id", ""))
        m = re.search(r"v13_sc_([^_]+_[^_]+)_ch", cid)
        if m:
            banned_sessions.add(m.group(1))

    remote_py = f"""
import glob, json, os, re, random

SEED = {int(seed)}
BANNED_SESS = {json.dumps(sorted(banned_sessions), ensure_ascii=False)}
CJK_RE = re.compile(r"[\\u4e00-\\u9fff]")
FILLER_ONLY = re.compile(r"^[嗯啊哦噢哎唉嘿哈呃哼嗯嗯对对好的是的，。！？、\\s]+$")

def cjk_ratio(s):
    if not s: return 0.0
    return len(CJK_RE.findall(s)) / max(1, len(s))

out = []
seen = set()

# 1) SmoothConv 2ch complete real-human spoken turns
sc_dirs = [
    "/volume1/dataset/lfm3_duplex_raw/smoothconv/none_edu_20h_2ch",
    "/volume1/dataset/lfm3_duplex_raw/smoothconv/edu_20h_2ch",
    "/volume1/dataset/lfm3_duplex_raw/smoothconv/edu_10h_2ch",
]
sc_jsons = []
for sd in sc_dirs:
    sc_jsons.extend(glob.glob(os.path.join(sd, "**", "*.json"), recursive=True))
random.Random(SEED).shuffle(sc_jsons)

for jf in sc_jsons:
    if any(b in jf for b in BANNED_SESS):
        continue
    try:
        insts = json.load(open(jf, encoding="utf-8")).get("instances") or []
    except Exception:
        continue
    sess = os.path.basename(jf).replace(".json", "")
    per_file = 0
    for inst in insts:
        txt = str(inst.get("text") or "").strip()
        attrs = inst.get("attributes") or {{}}
        if attrs.get("turn") != "complete":
            continue
        if len(txt) < 14 or len(txt) > 64 or cjk_ratio(txt) < 0.80:
            continue
        if FILLER_ONLY.match(txt):
            continue
        if any(bad in txt for bad in ("[", "]", "*", "<", ">", "@", "#", "http", "嗯嗯嗯", "啊啊啊")):
            continue
        if txt[-1] not in "。！？":
            txt = txt.rstrip("，、；：") + "。"
        if txt in seen:
            continue
        seen.add(txt)
        out.append({{"text": txt, "source": "devnas_smoothconv_txt", "session": sess}})
        per_file += 1
        if per_file >= 12:
            break

# 2) MagicHub-ZH strictly disjoint speakers G0021, G0022, G0023, G0024
mh_txts = sorted(glob.glob("/volume1/dataset/lfm3_duplex_raw/magichub_zh/TXT/*.txt"))
for tfp in mh_txts:
    base = os.path.basename(tfp)
    if any(b in base for b in BANNED_SESS):
        continue
    if not any(spk in base for spk in ("G0021", "G0022", "G0023", "G0024")):
        continue
    with open(tfp, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\\n").split("\\t")
            if len(parts) < 4:
                continue
            spk, txt = parts[1].strip(), parts[3].strip()
            if spk not in ("G0021", "G0022", "G0023", "G0024"):
                continue
            if len(txt) < 14 or len(txt) > 64 or cjk_ratio(txt) < 0.80:
                continue
            if FILLER_ONLY.match(txt):
                continue
            if any(bad in txt for bad in ("[", "]", "*", "<", ">", "语音采集", "晴数智慧")):
                continue
            if txt[-1] not in "。！？":
                txt = txt.rstrip("，、；：") + "。"
            if txt in seen:
                continue
            seen.add(txt)
            out.append({{"text": txt, "source": f"devnas_magichub_txt_{{spk}}", "session": base[:-4]}})

print(json.dumps(out, ensure_ascii=False))
"""
    t0 = time.perf_counter()
    print("[Source A devnas] Streaming disjoint human dialogue transcripts (text only) via SSH...", flush=True)
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "devnas", "python3 -"],
        input=remote_py,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"devnas SSH transcript fetch failed:\n{res.stderr[:800]}")
    rows = json.loads(res.stdout)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"[Source A devnas] Fetched {len(rows)} disjoint human spoken sentences in {time.perf_counter()-t0:.1f}s", flush=True)
    return rows


def fetch_bznsyp_texts(cache_path: Path, target_rows: int = 6000) -> List[Dict[str, Any]]:
    """Fetch TEXT-ONLY balanced Mandarin rows from `yvonne66/BZNSYP_new` via HF datasets-server API (0 audio downloaded)."""
    if cache_path.is_file():
        rows = _load_jsonl(cache_path)
        if len(rows) >= min(target_rows, 4000):
            print(f"[Source B BZNSYP] Reused {len(rows)} cached text-only rows from {cache_path}", flush=True)
            return rows

    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    # Stride across all 10,000 rows so we sample the full phonetically balanced Baker corpus
    # (100 rows per request, step 150 -> ~67 requests covering 0..9999 = 6,700 rows)
    offsets = list(range(0, 10000, 150))
    print(f"[Source B BZNSYP] Fetching text-only rows from HF datasets-server ({len(offsets)} pages, 0 audio bytes)...", flush=True)
    for pi, off in enumerate(offsets, 1):
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset=yvonne66%2FBZNSYP_new&config=default&split=train&offset={off}&length=100"
        )
        ok = False
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "omni-rs-v18b-text-only/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for item in data.get("rows", []):
                    r = item.get("row") or {}
                    txt = PROSODY_TAG_RE.sub("", str(r.get("text") or "")).strip()
                    fn = str(r.get("file_name") or "")
                    if txt:
                        rows.append({"text": txt, "file_name": fn, "source": "bznsyp_text_only"})
                ok = True
                break
            except Exception as e:
                if attempt == 2:
                    print(f"  [Source B BZNSYP] Warning offset={off} failed: {e}", flush=True)
                time.sleep(0.8 * (attempt + 1))
        if pi % 20 == 0 or pi == len(offsets):
            print(f"  [Source B BZNSYP] page {pi}/{len(offsets)} | rows={len(rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if len(rows) >= target_rows:
            break

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"[Source B BZNSYP] Cached {len(rows)} text-only balanced Mandarin sentences in {time.perf_counter()-t0:.1f}s", flush=True)
    return rows


def build_diverse_v18b_pool(
    out_dir: Path,
    *,
    seed: int = 20261229,
    target_sqa: int = 1850,
    target_devnas_tts: int = 1250,
    target_bznsyp_tts: int = 1550,
    max_pref4_count: int = 14,
    max_ng8_count: int = 2,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Select strictly zero-leakage, de-boilerplated, high-diversity V18b corpus split into (reused_from_v18, new_to_synth)."""
    exact_norms, bench_norms = build_standalone_guard()
    sqa_by_norm, v14_all, base_tr, mm_tr, mm_va = build_sqa_lookup_maps()

    # Load ALL existing V18 clean cached clips so we reuse their verified 12-codebook tokens at 0 synth cost
    v18_all_rows = (
        _load_jsonl(DEFAULT_V18_DIR / "v18_sqa_train.jsonl")
        + _load_jsonl(DEFAULT_V18_DIR / "v18_sqa_val.jsonl")
        + _load_jsonl(DEFAULT_V18_DIR / "v18_tts_train.jsonl")
        + _load_jsonl(DEFAULT_V18_DIR / "v18_tts_val.jsonl")
    )
    v18_by_norm: Dict[str, Dict[str, Any]] = {}
    for r in v18_all_rows:
        nt = norm_zh(str(r.get("assistant_text") or ""))
        if nt and nt not in v18_by_norm:
            v18_by_norm[nt] = r
    print(f"[Pool V18b] Indexed {len(v18_by_norm)} existing clean V18 Kokoro zf_039 clips for 0-cost reuse", flush=True)

    # Stateful diversity tracker across ALL selected clips (reused + new)
    used_norms: Set[str] = set()
    pref4_ctr: Counter[str] = Counter()
    ng8_ctr: Counter[str] = Counter()
    hanzi_ctr: Counter[str] = Counter()
    toned_ctr: Counter[str] = Counter()

    reused_rows: List[Dict[str, Any]] = []
    new_rows: List[Dict[str, Any]] = []

    def _can_accept(
        ut: str,
        at: str,
        *,
        is_bc: bool = False,
        min_chars: int = 12,
        max_chars: int = 68,
        strict_pref_cap: Optional[int] = None,
    ) -> Optional[Tuple[str, str, Set[str], Set[str]]]:
        at = at.strip()
        ut = ut.strip() or at
        if is_bc:
            if not at or len(at) < 2 or len(at) > 24:
                return None
        else:
            if not clean_kokoro_text_ok(at, min_chars=min_chars, max_chars=max_chars):
                return None
        if check_standalone_leakage(at, exact_norms, bench_norms) is not None:
            return None
        if ut != at and check_standalone_leakage(ut, exact_norms, bench_norms) is not None:
            return None
        nt = norm_zh(at)
        if not nt or nt in used_norms:
            return None
        cjk = extract_cjk_only(at)
        if (not is_bc) and len(cjk) < 10:
            return None
        p4 = cjk[:4] if len(cjk) >= 4 else ""
        cap = strict_pref_cap if strict_pref_cap is not None else max_pref4_count
        if p4 and pref4_ctr[p4] >= cap:
            return None
        # Hard cap for known assistant boilerplate prefixes: max 6 per prefix across entire 4,800-clip dataset!
        if p4 in BOILERPLATE_PREFIXES and pref4_ctr[p4] >= 6:
            return None
        ngs = get_ngrams(cjk, 8)
        if any(ng8_ctr[g] >= max_ng8_count for g in ngs):
            return None
        toned, _ = text_toned_syllables(at)
        return nt, p4, ngs, toned

    def _commit(
        rec: Dict[str, Any],
        nt: str,
        p4: str,
        ngs: Set[str],
        toned: Set[str],
        is_reused: bool,
    ) -> None:
        used_norms.add(nt)
        if p4:
            pref4_ctr[p4] += 1
        for g in ngs:
            ng8_ctr[g] += 1
        cjk = extract_cjk_only(str(rec["assistant_text"]))
        hanzi_ctr.update(cjk)
        toned_ctr.update(toned)
        if is_reused:
            reused_rows.append(rec)
        else:
            new_rows.append(rec)

    def _make_record(
        ut: str,
        at: str,
        *,
        kind: str,
        clip_id: Optional[str],
        source: str,
        is_bc: bool = False,
    ) -> Tuple[Dict[str, Any], bool]:
        nt = norm_zh(at)
        v18_hit = v18_by_norm.get(nt)
        if v18_hit is not None:
            rec = dict(v18_hit)
            rec["kind"] = kind
            rec["clip_id"] = clip_id
            rec["user_text"] = ut
            rec["source"] = source
            rec["is_backchannel"] = is_bc
            rec["reused_from_v18"] = True
            return rec, True
        h = hashlib.sha1(f"v18bk|{kind}|{clip_id}|{at}".encode("utf-8")).hexdigest()[:12]
        return {
            "id": f"v18bk_{h}",
            "codec_id": f"kokoro_zf039_{h}",
            "kind": kind,
            "clip_id": clip_id,
            "source": source,
            "text": at,
            "user_text": ut,
            "assistant_text": at,
            "n_chars": count_zh_chars(at),
            "is_backchannel": is_bc,
            "reused_from_v18": False,
        }, False

    rng = random.Random(seed)

    # ------------------------------------------------------------------
    # 1. Backchannels (~25 natural Chinese short acknowledgments)
    # ------------------------------------------------------------------
    bc_kept = 0
    for ph in V18_BACKCHANNEL_PHRASES[:28]:
        chk = _can_accept(ph, ph, is_bc=True)
        if chk is None:
            continue
        rec, is_reused = _make_record(ph, ph, kind="tts", clip_id=None, source="v18b_backchannel", is_bc=True)
        _commit(rec, *chk, is_reused=is_reused)
        bc_kept += 1
        if bc_kept >= 25:
            break
    print(f"[Pool 1/5] Backchannels kept: {bc_kept}", flush=True)

    # ------------------------------------------------------------------
    # 2. De-boilerplated SQA (~1,850 clips with verified 160ms enc_cache)
    #    Priority: base_v11 speech_qa -> non-boilerplate V18 cached SQA -> non-boilerplate v14_open / minimind
    # ------------------------------------------------------------------
    sqa_cands: List[Tuple[int, str, str, str, str, str]] = []
    # (priority, kind, clip_id, ut, at, source) — lower priority = picked first!
    for r in base_tr:
        if r.get("task") == "speech_qa_interleaved" and r.get("clip_id") and r.get("assistant_text"):
            at = str(r["assistant_text"]).strip()
            in_v18 = 0 if norm_zh(at) in v18_by_norm else 1
            sqa_cands.append((in_v18, "base_sqa", str(r["clip_id"]), str(r.get("user_text") or ""), at, f"base_v11:{r.get('source', 'base_sqa')}"))

    for r in v14_all:
        if r.get("clip_id") and r.get("assistant_text"):
            at = str(r["assistant_text"]).strip()
            cjk = extract_cjk_only(at)
            is_bp = 1 if (len(cjk) >= 4 and cjk[:4] in BOILERPLATE_PREFIXES) else 0
            in_v18 = 0 if norm_zh(at) in v18_by_norm else 1
            sqa_cands.append((2 + is_bp * 4 + in_v18, "open_sqa", str(r["clip_id"]), str(r.get("user_text") or ""), at, f"v14_open:{r.get('source', 'open')}"))

    for r in mm_tr + mm_va:
        if r.get("clip_id") and r.get("assistant_text"):
            at = str(r["assistant_text"]).strip()
            cjk = extract_cjk_only(at)
            is_bp = 1 if (len(cjk) >= 4 and cjk[:4] in BOILERPLATE_PREFIXES) else 0
            in_v18 = 0 if norm_zh(at) in v18_by_norm else 1
            sqa_cands.append((3 + is_bp * 4 + in_v18, "open_sqa", str(r["clip_id"]), str(r.get("user_text") or ""), at, "v13_minimind:minimind_o"))

    # Shuffle within each priority tier, then sort by priority
    rng.shuffle(sqa_cands)
    sqa_cands.sort(key=lambda x: x[0])

    sqa_kept = 0
    for _, kind, cid, ut, at, src in sqa_cands:
        if sqa_kept >= target_sqa:
            break
        chk = _can_accept(ut, at, is_bc=False, min_chars=12, max_chars=66, strict_pref_cap=10)
        if chk is None:
            continue
        rec, is_reused = _make_record(ut, at, kind=kind, clip_id=cid, source=src, is_bc=False)
        _commit(rec, *chk, is_reused=is_reused)
        sqa_kept += 1
    print(
        f"[Pool 2/5] De-boilerplated SQA kept: {sqa_kept} (reused_from_v18={sum(1 for r in reused_rows if r['kind'] != 'tts')}, "
        f"hanzi={len(hanzi_ctr)}, toned={len(toned_ctr)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Clean non-boilerplate Stage-1/V11 TTS (reuse cached V18 high-coverage TTS first)
    # ------------------------------------------------------------------
    base_tts_cands: List[Tuple[int, str, str]] = []
    for r in base_tr:
        if r.get("task") in ("zh_tts_interleaved", "text_qa") and r.get("assistant_text"):
            at = str(r["assistant_text"]).strip()
            in_v18 = 0 if norm_zh(at) in v18_by_norm else 1
            base_tts_cands.append((in_v18, at, f"base_v11:{r.get('task')}"))
    for r in v18_all_rows:
        if r.get("kind") == "tts" and not r.get("is_backchannel") and not str(r.get("source", "")).startswith("v13_minimind"):
            base_tts_cands.append((0, str(r["assistant_text"]).strip(), str(r.get("source", "v18_tts"))))

    rng.shuffle(base_tts_cands)
    base_tts_cands.sort(key=lambda x: x[0])
    base_tts_kept = 0
    for _, at, src in base_tts_cands:
        chk = _can_accept(at, at, is_bc=False, min_chars=12, max_chars=68, strict_pref_cap=10)
        if chk is None:
            continue
        rec, is_reused = _make_record(at, at, kind="tts", clip_id=None, source=src, is_bc=False)
        _commit(rec, *chk, is_reused=is_reused)
        base_tts_kept += 1
    print(
        f"[Pool 3/5] Non-boilerplate Stage-1/V11 TTS kept: {base_tts_kept} "
        f"(hanzi={len(hanzi_ctr)}, toned={len(toned_ctr)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Source A: devnas disjoint real-human Chinese spoken dialogue transcripts
    #    (SmoothConv + MagicHub G0021-G0024) — greedily prefer novel Hanzi/syllables & varied 16-64 char lengths
    # ------------------------------------------------------------------
    devnas_raw = fetch_devnas_human_transcripts(out_dir / "devnas_human_transcripts_cache.jsonl", seed=seed)
    rng.shuffle(devnas_raw)
    devnas_valid: List[Tuple[str, str, str, str, Set[str], Set[str], Set[str]]] = []
    # Pre-filter valid candidates (text, source, nt, p4, ngs, toned, hanzi_set)
    seen_local: Set[str] = set()
    for r in devnas_raw:
        at = str(r["text"]).strip()
        nt = norm_zh(at)
        if not nt or nt in used_norms or nt in seen_local:
            continue
        if not clean_kokoro_text_ok(at, min_chars=14, max_chars=64):
            continue
        if check_standalone_leakage(at, exact_norms, bench_norms) is not None:
            continue
        cjk = extract_cjk_only(at)
        if len(cjk) < 12:
            continue
        seen_local.add(nt)
        toned, _ = text_toned_syllables(at)
        devnas_valid.append((at, str(r["source"]), nt, cjk[:4], get_ngrams(cjk, 8), toned, set(cjk)))

    print(f"[Pool 4/5] devnas valid human spoken candidates: {len(devnas_valid)}", flush=True)
    # Two-pass selection: first greedily pick high-novelty sentences (boost rare/unseen Hanzi & toned syllables + multi-clause 26-62 chars)
    devnas_kept = 0
    # Score batches greedily in chunks for speed & high coverage
    remaining_dev = list(devnas_valid)
    rng.shuffle(remaining_dev)
    # Limit pool to 8,000 for fast greedy ranking
    if len(remaining_dev) > 8000:
        remaining_dev = remaining_dev[:8000]

    while devnas_kept < target_devnas_tts and remaining_dev:
        # Rank current remaining candidates by marginal coverage gain (unseen toned * 8 + unseen hanzi * 4 + rare toned * 1.5 + length bonus)
        scored: List[Tuple[float, int]] = []
        for idx, (at, src, nt, p4, ngs, toned, hset) in enumerate(remaining_dev):
            if pref4_ctr[p4] >= 8 or any(ng8_ctr[g] >= max_ng8_count for g in ngs):
                continue
            unseen_t = sum(1 for t in toned if toned_ctr[t] == 0)
            rare_t = sum(1 for t in toned if 0 < toned_ctr[t] <= 3)
            unseen_h = sum(1 for h in hset if hanzi_ctr[h] == 0)
            rare_h = sum(1 for h in hset if 0 < hanzi_ctr[h] <= 3)
            len_bonus = 1.5 if 26 <= len(at) <= 58 else 0.3
            sc = unseen_t * 10.0 + unseen_h * 4.0 + rare_t * 1.5 + rare_h * 0.5 + len_bonus
            scored.append((sc, idx))
        if not scored:
            break
        scored.sort(key=lambda x: x[0], reverse=True)
        # Take top batch of 60 per greedy round so coverage updates dynamically
        picked_indices: Set[int] = set()
        batch_take = min(60, target_devnas_tts - devnas_kept)
        taken_now = 0
        for _, idx in scored:
            if taken_now >= batch_take:
                break
            at, src, nt, p4, ngs, toned, _ = remaining_dev[idx]
            if nt in used_norms or pref4_ctr[p4] >= 8 or any(ng8_ctr[g] >= max_ng8_count for g in ngs):
                picked_indices.add(idx)
                continue
            rec, is_reused = _make_record(at, at, kind="tts", clip_id=None, source=src, is_bc=False)
            _commit(rec, nt, p4, ngs, toned, is_reused=is_reused)
            picked_indices.add(idx)
            devnas_kept += 1
            taken_now += 1
        remaining_dev = [x for i, x in enumerate(remaining_dev) if i not in picked_indices]
        if taken_now == 0:
            break

    print(
        f"[Pool 4/5] devnas human TTS kept: {devnas_kept} (hanzi={len(hanzi_ctr)}, toned={len(toned_ctr)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. Source B: BZNSYP_new text-only balanced Mandarin sentences
    #    Greedily maximize unseen/rare toned pinyin syllables (~1,300) and unique Hanzi!
    # ------------------------------------------------------------------
    bz_raw = fetch_bznsyp_texts(out_dir / "bznsyp_text_cache.jsonl", target_rows=6700)
    bz_valid: List[Tuple[str, str, str, str, Set[str], Set[str], Set[str]]] = []
    seen_bz: Set[str] = set()
    for r in bz_raw:
        at = str(r["text"]).strip()
        if not at:
            continue
        if at[-1] not in "。！？":
            at = at + "。"
        nt = norm_zh(at)
        if not nt or nt in used_norms or nt in seen_bz:
            continue
        if not clean_kokoro_text_ok(at, min_chars=10, max_chars=64):
            continue
        if check_standalone_leakage(at, exact_norms, bench_norms) is not None:
            continue
        cjk = extract_cjk_only(at)
        if len(cjk) < 9:
            continue
        seen_bz.add(nt)
        toned, _ = text_toned_syllables(at)
        bz_valid.append((at, "bznsyp_text_only", nt, cjk[:4], get_ngrams(cjk, 8), toned, set(cjk)))

    print(f"[Pool 5/5] BZNSYP valid text-only candidates: {len(bz_valid)}", flush=True)
    bz_kept = 0
    remaining_bz = list(bz_valid)
    while bz_kept < target_bznsyp_tts and remaining_bz:
        scored = []
        for idx, (at, src, nt, p4, ngs, toned, hset) in enumerate(remaining_bz):
            if pref4_ctr[p4] >= 6 or any(ng8_ctr[g] >= max_ng8_count for g in ngs):
                continue
            unseen_t = sum(1 for t in toned if toned_ctr[t] == 0)
            rare_t = sum(1 for t in toned if 0 < toned_ctr[t] <= 3)
            unseen_h = sum(1 for h in hset if hanzi_ctr[h] == 0)
            rare_h = sum(1 for h in hset if 0 < hanzi_ctr[h] <= 3)
            len_bonus = 1.2 if 15 <= len(at) <= 45 else 0.2
            sc = unseen_t * 14.0 + unseen_h * 5.0 + rare_t * 2.0 + rare_h * 0.6 + len_bonus
            scored.append((sc, idx))
        if not scored:
            break
        scored.sort(key=lambda x: x[0], reverse=True)
        picked_indices = set()
        batch_take = min(50, target_bznsyp_tts - bz_kept)
        taken_now = 0
        for _, idx in scored:
            if taken_now >= batch_take:
                break
            at, src, nt, p4, ngs, toned, _ = remaining_bz[idx]
            if nt in used_norms or pref4_ctr[p4] >= 6 or any(ng8_ctr[g] >= max_ng8_count for g in ngs):
                picked_indices.add(idx)
                continue
            rec, is_reused = _make_record(at, at, kind="tts", clip_id=None, source=src, is_bc=False)
            _commit(rec, nt, p4, ngs, toned, is_reused=is_reused)
            picked_indices.add(idx)
            bz_kept += 1
            taken_now += 1
        remaining_bz = [x for i, x in enumerate(remaining_bz) if i not in picked_indices]
        if taken_now == 0:
            break

    print(
        f"[Pool 5/5] BZNSYP balanced TTS kept: {bz_kept} | TOTAL selected={len(reused_rows)+len(new_rows)} "
        f"(reused={len(reused_rows)}, new={len(new_rows)}, hanzi={len(hanzi_ctr)}, toned={len(toned_ctr)})",
        flush=True,
    )

    all_texts = [str(r["assistant_text"]) for r in reused_rows + new_rows]
    pre_div = compute_diversity_metrics(all_texts)
    print(f"[Pre-Synth Diversity Audit] {json.dumps(pre_div, ensure_ascii=False, indent=2)}", flush=True)
    assert pre_div["gates"]["all_passed"], f"Pre-synth diversity gates FAILED: {pre_div['gates']}"
    return reused_rows, new_rows


def stage_select_and_synth(args: argparse.Namespace) -> None:
    from kokoro import KModel, KPipeline

    out_dir: Path = args.out_dir
    wav_dir = out_dir / "_tmp_wavs"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    reused_jsonl = out_dir / "reused_v18_rows.jsonl"
    new_cands_jsonl = out_dir / "selected_new_candidates.jsonl"

    if reused_jsonl.is_file() and new_cands_jsonl.is_file() and not args.reselect:
        reused_rows = _load_jsonl(reused_jsonl)
        new_cands = _load_jsonl(new_cands_jsonl)
        print(f"[Stage 1A V18b] Loaded saved selection: reused={len(reused_rows)}, new={len(new_cands)}", flush=True)
    else:
        reused_rows, new_cands = build_diverse_v18b_pool(
            out_dir,
            seed=args.seed,
            target_sqa=args.target_sqa,
            target_devnas_tts=args.target_devnas_tts,
            target_bznsyp_tts=args.target_bznsyp_tts,
        )
        reused_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in reused_rows) + "\n", encoding="utf-8")
        new_cands_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in new_cands) + "\n", encoding="utf-8")

    reused_hrs = sum(int(r.get("asst_frames", 0)) for r in reused_rows) * 0.08 / 3600.0
    print(
        f"[Stage 1A V18b] Reused {len(reused_rows)} V18 clips ({reused_hrs:.3f}h), synthesizing {len(new_cands)} NEW clips on MPS...",
        flush=True,
    )

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    model = KModel(
        repo_id="hexgrad/Kokoro-82M-v1.1-zh",
        config=str(KOKORO_CACHE_SNAP / "config.json"),
        model=str(KOKORO_CACHE_SNAP / "kokoro-v1_1-zh.pth"),
    ).to(dev).eval()
    pipe = KPipeline(lang_code="z", repo_id="hexgrad/Kokoro-82M-v1.1-zh", model=model, device=dev)
    if new_cands:
        _ = list(pipe(new_cands[0]["text"], voice=str(KOKORO_VOICE_PT), speed=1.0))
    print(f"[Stage 1A V18b] Kokoro loaded on {dev} in {time.perf_counter() - t0:.2f}s", flush=True)

    synth_jsonl = out_dir / "new_synth_candidates.jsonl"
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if synth_jsonl.is_file():
        for l in synth_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_by_id[str(r["id"])] = r
        print(f"[Stage 1A V18b] Resumed {len(done_by_id)}/{len(new_cands)} synthesized clips", flush=True)

    ts_all = time.perf_counter()
    new_kept_dur_s = sum(float(r.get("dur_s", 0.0)) for r in done_by_id.values() if r.get("synth_ok"))
    new_kept_cnt = sum(1 for r in done_by_id.values() if r.get("synth_ok"))
    rejects: Counter[str] = Counter()

    with synth_jsonl.open("a", encoding="utf-8") as fout:
        for idx, c in enumerate(new_cands, 1):
            if c["id"] in done_by_id:
                continue
            text = c["text"]
            ps, _ = pipe.g2p(text)
            rec = dict(c)
            if "❓" in ps or not ps.strip():
                rec["synth_ok"] = False
                rec["reject_reason"] = "g2p_unk"
                rejects["g2p_unk"] += 1
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            torch.manual_seed(args.seed + idx)
            ts = time.perf_counter()
            chunks = []
            for _, _, audio in pipe(text, voice=str(KOKORO_VOICE_PT), speed=1.0):
                if audio is not None:
                    chunks.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32))
            gen_s = time.perf_counter() - ts
            pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            dur_s = len(pcm) / 24000.0
            n_chars = c["n_chars"]
            cps = n_chars / max(dur_s, 1e-3)
            rms = float(np.sqrt(np.mean(pcm ** 2))) if pcm.size else 0.0
            peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
            clip_frac = float(np.mean(np.abs(pcm) >= 0.99)) if pcm.size else 0.0

            is_bc = bool(c.get("is_backchannel", False))
            min_dur = 0.4 if is_bc else 1.0
            max_dur = 4.5 if is_bc else 14.0
            reason = None
            if pcm.size == 0 or not np.isfinite(pcm).all():
                reason = "nonfinite"
            elif dur_s < min_dur or dur_s > max_dur:
                reason = "bad_dur"
            elif (not is_bc) and (cps < 2.0 or cps > 5.8):
                reason = "bad_cps"
            elif rms < 1e-3 or peak < 0.02:
                reason = "silence"
            elif clip_frac >= 0.001:
                reason = "clipping"

            rec["dur_s"] = round(dur_s, 3)
            rec["chars_per_sec"] = round(cps, 2)
            rec["gen_s"] = round(gen_s, 4)
            rec["rms_dbfs"] = round(20.0 * math.log10(max(rms, 1e-9)), 2)
            rec["peak_dbfs"] = round(20.0 * math.log10(max(peak, 1e-9)), 2)
            rec["clip_frac"] = round(clip_frac, 6)

            if reason is not None:
                rec["synth_ok"] = False
                rec["reject_reason"] = reason
                rejects[reason] += 1
            else:
                wav_p = wav_dir / f"{c['id']}.wav"
                write_wav_24k_mono(pcm, wav_p)
                rec["synth_ok"] = True
                rec["reject_reason"] = None
                rec["wav_path"] = str(wav_p)
                new_kept_dur_s += dur_s
                new_kept_cnt += 1

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 300 == 0 or idx == len(new_cands):
                fout.flush()
                el = time.perf_counter() - ts_all
                print(
                    f"  [Stage 1A V18b] {idx}/{len(new_cands)} | new_kept={new_kept_cnt} (+{new_kept_dur_s/3600:.2f}h) "
                    f"total~={(reused_hrs + new_kept_dur_s/3600):.2f}h rejects={dict(rejects)} ({el:.1f}s)",
                    flush=True,
                )

    print(
        f"[Stage 1A V18b DONE] new_kept={new_kept_cnt} ({new_kept_dur_s/3600:.3f}h) + reused={len(reused_rows)} ({reused_hrs:.3f}h), "
        f"rejects={dict(rejects)}, elapsed={time.perf_counter() - ts_all:.1f}s",
        flush=True,
    )


def stage_asr_and_encode(args: argparse.Namespace) -> None:
    DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
    DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
    for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from build_stage1_zh_qa_dataset import _normalize_text
    from build_v16_arma2_scaled_dataset import build_extended_leakage_guard
    from build_v16_arma_dataset import assert_zero_leakage, check_text_leakage
    from eval_zh_duplex import normalize_zh_for_cer, zh_cer
    import local_hooks as LH
    from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

    out_dir: Path = args.out_dir
    exact_norms, banned_subs, bench_norms = build_extended_leakage_guard(DEFAULT_CANARY_META)
    for _, s_txt in S01_TO_S10:
        exact_norms.add(_normalize_text(s_txt))
        zt = normalize_zh_for_cer(s_txt)
        if len(zt) >= 7:
            bench_norms.append(zt)

    # Verify cached 160ms streaming enc_cache clip_ids
    enc_keys: Set[str] = set()
    for p in (
        DEFAULT_BASE_DIR / "stream_enc_cache.pt",
        DEFAULT_V13_DIR / "minimind_5k_enc_cache.pt",
        DEFAULT_V13_DIR / "human_disjoint_enc_cache.pt",
    ):
        if p.is_file():
            d = torch.load(p, map_location="cpu", weights_only=True)
            enc_keys.update(d.keys())
            del d
    print(f"[Stage 1B V18b] Verified {len(enc_keys)} cached 160ms streaming enc_cache clip_ids", flush=True)

    # Load reused V18 rows & codecs
    v18_reused_raw = _load_jsonl(out_dir / "reused_v18_rows.jsonl")
    v18_codec: Dict[str, torch.Tensor] = torch.load(
        DEFAULT_V18_DIR / "v18_kokoro_codec_cache.pt", map_location="cpu", weights_only=True
    )
    reused_rows: List[Dict[str, Any]] = []
    for r in v18_reused_raw:
        if (
            check_text_leakage(str(r.get("user_text") or ""), exact_norms, banned_subs, bench_norms) is not None
            or check_text_leakage(str(r.get("assistant_text") or ""), exact_norms, banned_subs, bench_norms) is not None
        ):
            continue
        if r.get("clip_id") and str(r["clip_id"]) not in enc_keys:
            r["clip_id"] = None
            r["kind"] = "tts"
            r["user_text"] = r["assistant_text"]
        assert str(r["codec_id"]) in v18_codec, f"Missing V18 codec_id {r['codec_id']}"
        reused_rows.append(r)

    # Load newly synthesized WAVs
    synth_raw = _load_jsonl(out_dir / "new_synth_candidates.jsonl")
    synth_ok_rows: List[Dict[str, Any]] = []
    dropped_leak = 0
    for r in synth_raw:
        if not (r.get("synth_ok") and r.get("wav_path") and Path(r["wav_path"]).is_file()):
            continue
        if (
            check_text_leakage(str(r.get("user_text") or ""), exact_norms, banned_subs, bench_norms) is not None
            or check_text_leakage(str(r.get("assistant_text") or ""), exact_norms, banned_subs, bench_norms) is not None
        ):
            dropped_leak += 1
            continue
        if r.get("clip_id") and str(r["clip_id"]) not in enc_keys:
            r["clip_id"] = None
            r["kind"] = "tts"
            r["user_text"] = r["assistant_text"]
        synth_ok_rows.append(r)

    print(
        f"[Stage 1B V18b] Reused={len(reused_rows)}, New synth_ok={len(synth_ok_rows)} (dropped_leak={dropped_leak})",
        flush=True,
    )
    assert_zero_leakage(reused_rows + synth_ok_rows, exact_norms, banned_subs, bench_norms)

    # Batched frozen Stock ASR + frozen LiquidCodec on ONLY new WAVs
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, proc = loop_mod.load_lfm3_omni_full(str(STOCK_MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token_id is None:
        proc.tokenizer.pad_token_id = proc.tokenizer.eos_token_id
    codec = proc.audio_tokenizer.to(dev)
    codec.eval()

    prog_jsonl = out_dir / "new_asr_encode_progress.jsonl"
    prog_codec_p = out_dir / "new_progress_codec_cache.pt"
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if prog_jsonl.is_file():
        for l in prog_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_by_id[str(r["id"])] = r
    new_codec: Dict[str, torch.Tensor] = (
        torch.load(prog_codec_p, map_location="cpu", weights_only=True) if prog_codec_p.is_file() else {}
    )

    todo = [r for r in synth_ok_rows if str(r["id"]) not in done_by_id]
    todo.sort(key=lambda r: float(r["dur_s"]))
    print(f"[Stage 1B V18b] Resumed {len(done_by_id)}/{len(synth_ok_rows)}, remaining={len(todo)}", flush=True)

    t0 = time.perf_counter()
    bs = args.asr_batch_size
    chunk_save = 96
    for super_start in range(0, len(todo), chunk_save):
        block = todo[super_start : super_start + chunk_save]
        new_recs: List[Dict[str, Any]] = []
        for b0 in range(0, len(block), bs):
            sub = block[b0 : b0 + bs]
            wavs24 = [read_wav_24k_f32(Path(r["wav_path"])) for r in sub]
            pcms16 = [
                np.interp(
                    np.linspace(0.0, max(0, len(w) - 1), max(1, int(round(len(w) * 16000.0 / 24000.0)))),
                    np.arange(len(w)),
                    w,
                ).astype(np.float32)
                for w in wavs24
            ]
            if len(sub) > 1 and bs > 1:
                hyps = _batch_transcribe_16k(full_omni, proc, pcms16, device=dev)
            else:
                hyps = [LH.transcribe_pcm_16k_lfm3(full_omni, proc, p, device=dev) for p in pcms16]

            for r, w24, hyp in zip(sub, wavs24, hyps):
                cer = round(float(zh_cer(r["assistant_text"], hyp)), 4)
                rec = dict(r)
                rec["stock_asr_hyp"] = hyp
                rec["stock_asr_cer"] = cer
                is_bc = bool(r.get("is_backchannel", False))
                cer_thr = 0.25 if (is_bc and len(normalize_zh_for_cer(r["assistant_text"])) <= 4) else args.max_cer
                if cer <= cer_thr:
                    peak = float(np.max(np.abs(w24)))
                    arr = (w24 * (0.92 / peak)) if peak > 0.95 else w24
                    codes = proc.encode_audio(arr)
                    codes_i16 = codes.contiguous().to(torch.int16)
                    n_frames = int(codes_i16.shape[0])
                    rec["asst_frames"] = n_frames
                    rec["asst_dur_s"] = round(n_frames * 0.08, 3)
                    rec["kept"] = True
                    new_codec[str(rec["codec_id"])] = codes_i16
                else:
                    rec["kept"] = False
                    rec["reject_reason"] = "high_cer"
                new_recs.append(rec)

        with prog_jsonl.open("a", encoding="utf-8") as fout:
            for rec in new_recs:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_by_id[str(rec["id"])] = rec
        tmp_pt = out_dir / "new_progress_codec_cache.pt.tmp"
        torch.save(new_codec, tmp_pt)
        tmp_pt.replace(prog_codec_p)

        kept_now = [r for r in done_by_id.values() if r.get("kept")]
        hrs_now = sum(int(r["asst_frames"]) for r in kept_now) * 0.08 / 3600.0
        mean_c = float(np.mean([r["stock_asr_cer"] for r in kept_now])) if kept_now else 0.0
        print(
            f"  [Stage 1B V18b] {min(super_start+chunk_save, len(todo))}/{len(todo)} | "
            f"new_kept={len(kept_now)}/{len(done_by_id)} (+{hrs_now:.2f}h, mean_cer={mean_c:.4f}) ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    del full_omni, proc, codec
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    kept_new = [r for r in done_by_id.values() if r.get("kept")]
    combined = reused_rows + kept_new
    final_leak = assert_zero_leakage(combined, exact_norms, banned_subs, bench_norms)

    all_codec: Dict[str, torch.Tensor] = {}
    for r in combined:
        cid = str(r["codec_id"])
        all_codec[cid] = v18_codec[cid] if r.get("reused_from_v18") else new_codec[cid]
        r.pop("wav_path", None)
        r["system_prompt"] = OFFICIAL_TTS_ZH_FEMALE

    # Split 80 validation clips (40 SQA + 40 diverse TTS stratified across devnas/bznsyp/base)
    rng = random.Random(args.seed + 2029)
    sqa_all = [r for r in combined if r["kind"] in ("open_sqa", "base_sqa")]
    tts_all = [r for r in combined if r["kind"] == "tts" and not r.get("is_backchannel")]
    bc_all = [r for r in combined if r.get("is_backchannel")]
    rng.shuffle(sqa_all)
    rng.shuffle(tts_all)

    sqa_val = sqa_all[:40]
    sqa_train = sqa_all[40:]
    # Stratified diverse TTS val: 16 devnas + 16 bznsyp + 8 base
    tts_dev = [r for r in tts_all if str(r.get("source", "")).startswith("devnas_")]
    tts_bz = [r for r in tts_all if str(r.get("source", "")) == "bznsyp_text_only"]
    tts_oth = [r for r in tts_all if r not in tts_dev and r not in tts_bz]
    tts_val = tts_dev[:16] + tts_bz[:16] + tts_oth[:8]
    val_ids = {r["id"] for r in tts_val}
    if len(tts_val) < 40:
        for r in tts_all:
            if r["id"] not in val_ids:
                tts_val.append(r)
                val_ids.add(r["id"])
                if len(tts_val) >= 40:
                    break
    tts_train = [r for r in tts_all if r["id"] not in val_ids] + bc_all

    def _dump(p: Path, rows: List[Dict[str, Any]]) -> None:
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _dump(out_dir / "v18b_sqa_train.jsonl", sqa_train)
    _dump(out_dir / "v18b_sqa_val.jsonl", sqa_val)
    _dump(out_dir / "v18b_tts_train.jsonl", tts_train)
    _dump(out_dir / "v18b_tts_val.jsonl", tts_val)

    final_pt = out_dir / "v18b_kokoro_codec_cache.pt"
    torch.save(all_codec, final_pt)

    total_frames = sum(int(r["asst_frames"]) for r in combined)
    total_hrs = total_frames * 0.08 / 3600.0
    cers = np.asarray([float(r["stock_asr_cer"]) for r in combined], dtype=np.float64)
    durs = np.asarray([float(r["asst_dur_s"]) for r in combined], dtype=np.float64)
    by_source = Counter(str(r.get("source", "unknown")).split(":")[0] for r in combined)
    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "voice": "Kokoro-82M-v1.1-zh (zf_039)",
        "magpie_calls": 0,
        "reused_v18_count": len(reused_rows),
        "new_synth_ok": len(synth_ok_rows),
        "new_kept": len(kept_new),
        "total_kept": len(combined),
        "sqa_train": len(sqa_train),
        "sqa_val": len(sqa_val),
        "tts_train": len(tts_train),
        "tts_val": len(tts_val),
        "backchannel_kept": len(bc_all),
        "by_kind": dict(Counter(r["kind"] for r in combined)),
        "by_source": dict(by_source),
        "total_frames": total_frames,
        "total_hours": round(total_hrs, 3),
        "mean_align_cer": round(float(cers.mean()), 4),
        "median_align_cer": round(float(np.median(cers)), 4),
        "zero_cer_rate": round(float((cers == 0.0).mean()), 4),
        "mean_dur_s": round(float(durs.mean()), 2),
        "codec_cache_mb": round(final_pt.stat().st_size / (1024.0 * 1024.0), 2),
        "zero_leakage_audit": final_leak,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Stage 1B V18b DONE] {json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)

    # Cleanup temp WAVs & progress codec cache immediately to protect disk
    wav_dir = out_dir / "_tmp_wavs"
    if wav_dir.is_dir() and not args.keep_tmp_wavs:
        shutil.rmtree(wav_dir)
        print(f"[Cleanup] Removed {wav_dir}", flush=True)
    if prog_codec_p.is_file():
        prog_codec_p.unlink()


def stage_finalize_manifest(args: argparse.Namespace) -> None:
    """Compute final pypinyin diversity audit on kept V18b dataset, assert ALL hard gates, write `dataset_manifest.json`."""
    out_dir: Path = args.out_dir
    ds_sum = json.loads((out_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    sqa_tr = _load_jsonl(out_dir / "v18b_sqa_train.jsonl")
    sqa_va = _load_jsonl(out_dir / "v18b_sqa_val.jsonl")
    tts_tr = _load_jsonl(out_dir / "v18b_tts_train.jsonl")
    tts_va = _load_jsonl(out_dir / "v18b_tts_val.jsonl")
    all_rows = sqa_tr + sqa_va + tts_tr + tts_va

    div_all = compute_diversity_metrics([str(r["assistant_text"]) for r in all_rows])
    div_tts = compute_diversity_metrics([str(r["assistant_text"]) for r in tts_tr + tts_va])
    div_sqa = compute_diversity_metrics([str(r["assistant_text"]) for r in sqa_tr + sqa_va])

    mm_cnt = sum(
        1 for r in all_rows
        if str(r.get("source", "")).startswith("v13_minimind") or str(r.get("source", "")).startswith("v14_open")
    )
    mm_share_pct = round(100.0 * mm_cnt / max(1, len(all_rows)), 2)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_summary": ds_sum,
        "minimind_and_v14open_share_pct": mm_share_pct,
        "diversity_all": div_all,
        "diversity_tts_only": div_tts,
        "diversity_sqa_only": div_sqa,
        "v18_vs_v18b_comparison": {
            "total_clips": [V18_AUDIT_BASELINE["total_clips"], ds_sum["total_kept"]],
            "total_hours": [V18_AUDIT_BASELINE["total_hours"], ds_sum["total_hours"]],
            "sqa_clips": [V18_AUDIT_BASELINE["sqa_clips"], ds_sum["sqa_train"] + ds_sum["sqa_val"]],
            "tts_clips": [V18_AUDIT_BASELINE["tts_clips"], ds_sum["tts_train"] + ds_sum["tts_val"]],
            "minimind_share_pct": [V18_AUDIT_BASELINE["minimind_share_pct"], mm_share_pct],
            "unique_hanzi": [V18_AUDIT_BASELINE["unique_hanzi"], div_all["unique_hanzi"]],
            "unique_toned_syllables": [V18_AUDIT_BASELINE["unique_toned_syllables"], div_all["unique_toned_syllables"]],
            "unique_base_syllables": [V18_AUDIT_BASELINE["unique_base_syllables"], div_all["unique_base_syllables"]],
            "top1_4char_prefix_pct": [V18_AUDIT_BASELINE["top1_4char_prefix_pct"], div_all["top1_4char_prefix_pct"]],
            "top10_4char_prefix_pct": [V18_AUDIT_BASELINE["top10_4char_prefix_pct"], div_all["top10_4char_prefix_pct"]],
            "rep8gram_ge3_row_pct": [V18_AUDIT_BASELINE["rep8gram_ge3_row_pct"], div_all["rep8gram_ge3_row_pct"]],
            "mean_align_cer": [0.0082, ds_sum["mean_align_cer"]],
        },
        "hard_gates": {
            **div_all["gates"],
            "hours_in_9_to_12": 9.0 <= float(ds_sum["total_hours"]) <= 12.5,
            "mean_align_cer_lt_0p015": float(ds_sum["mean_align_cer"]) < 0.015,
            "zero_leakage_passed": int(ds_sum["zero_leakage_audit"]["violations"]) == 0,
        },
    }
    manifest["hard_gates"]["ALL_GATES_PASSED"] = all(manifest["hard_gates"].values())
    out_p = out_dir / "dataset_manifest.json"
    out_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 1C V18b Manifest] Wrote {out_p}", flush=True)
    print(json.dumps(manifest["v18_vs_v18b_comparison"], ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(manifest["hard_gates"], ensure_ascii=False, indent=2), flush=True)
    assert manifest["hard_gates"]["ALL_GATES_PASSED"], f"V18b dataset hard gates FAILED: {manifest['hard_gates']}"


def stage_topup_synth(args: argparse.Namespace) -> None:
    """Fast 0-cost incremental top-up from already-cached BZNSYP + devnas transcripts to push unique Hanzi > 3,450."""
    from kokoro import KModel, KPipeline

    out_dir: Path = args.out_dir
    wav_dir = out_dir / "_tmp_topup_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    exact_norms, bench_norms = build_standalone_guard()
    existing_rows = (
        _load_jsonl(out_dir / "v18b_sqa_train.jsonl")
        + _load_jsonl(out_dir / "v18b_sqa_val.jsonl")
        + _load_jsonl(out_dir / "v18b_tts_train.jsonl")
        + _load_jsonl(out_dir / "v18b_tts_val.jsonl")
    )
    used_norms: Set[str] = {norm_zh(str(r["assistant_text"])) for r in existing_rows}
    pref4_ctr: Counter[str] = Counter()
    ng8_ctr: Counter[str] = Counter()
    hanzi_ctr: Counter[str] = Counter()
    toned_ctr: Counter[str] = Counter()
    for r in existing_rows:
        cjk = extract_cjk_only(str(r["assistant_text"]))
        hanzi_ctr.update(cjk)
        if len(cjk) >= 4:
            pref4_ctr[cjk[:4]] += 1
        for g in get_ngrams(cjk, 8):
            ng8_ctr[g] += 1
        t_set, _ = text_toned_syllables(str(r["assistant_text"]))
        toned_ctr.update(t_set)

    # Also skip anything already tried and rejected in stage 1A/1B
    tried_norms: Set[str] = set(used_norms)
    for fn in ("selected_new_candidates.jsonl", "new_synth_candidates.jsonl"):
        for r in _load_jsonl(out_dir / fn):
            tried_norms.add(norm_zh(str(r.get("assistant_text") or r.get("text") or "")))

    print(
        f"[Topup Synth] Existing kept={len(existing_rows)}, hanzi={len(hanzi_ctr)}, toned={len(toned_ctr)}, tried={len(tried_norms)}",
        flush=True,
    )

    # Scan cached BZNSYP + devnas for unused sentences containing UNSEEN Hanzi / toned syllables
    pool: List[Tuple[str, str, str, str, Set[str], Set[str], Set[str]]] = []
    seen_local: Set[str] = set()
    raw_sources = (
        [(str(r["text"]), "bznsyp_text_only") for r in _load_jsonl(out_dir / "bznsyp_text_cache.jsonl")]
        + [(str(r["text"]), str(r.get("source", "devnas_smoothconv_txt"))) for r in _load_jsonl(out_dir / "devnas_human_transcripts_cache.jsonl")]
    )
    for raw_t, src in raw_sources:
        at = PROSODY_TAG_RE.sub("", raw_t).strip()
        if not at:
            continue
        if at[-1] not in "。！？":
            at = at + "。"
        nt = norm_zh(at)
        if not nt or nt in tried_norms or nt in seen_local:
            continue
        if not clean_kokoro_text_ok(at, min_chars=10, max_chars=64):
            continue
        if check_standalone_leakage(at, exact_norms, bench_norms) is not None:
            continue
        cjk = extract_cjk_only(at)
        if len(cjk) < 9:
            continue
        p4 = cjk[:4]
        ngs = get_ngrams(cjk, 8)
        if pref4_ctr[p4] >= 6 or any(ng8_ctr[g] >= 2 for g in ngs):
            continue
        hset = set(cjk)
        if not any(hanzi_ctr[h] == 0 for h in hset):
            continue
        seen_local.add(nt)
        tset, _ = text_toned_syllables(at)
        pool.append((at, src, nt, p4, ngs, tset, hset))

    print(f"[Topup Synth] Unused cached candidates with >=1 unseen Hanzi: {len(pool)}", flush=True)

    # Greedily pick up to args.topup_count sentences maximizing unseen Hanzi (and unseen toned syllables)
    selected: List[Dict[str, Any]] = []
    remaining = list(pool)
    while len(selected) < args.topup_count and remaining:
        scored: List[Tuple[float, int]] = []
        for idx, (at, src, nt, p4, ngs, tset, hset) in enumerate(remaining):
            if pref4_ctr[p4] >= 6 or any(ng8_ctr[g] >= 2 for g in ngs):
                continue
            unseen_h = sum(1 for h in hset if hanzi_ctr[h] == 0)
            if unseen_h == 0:
                continue
            unseen_t = sum(1 for t in tset if toned_ctr[t] == 0)
            scored.append((unseen_h * 10.0 + unseen_t * 6.0, idx))
        if not scored:
            break
        scored.sort(key=lambda x: x[0], reverse=True)
        take = min(40, args.topup_count - len(selected))
        picked: Set[int] = set()
        got = 0
        for _, idx in scored:
            if got >= take:
                break
            at, src, nt, p4, ngs, tset, hset = remaining[idx]
            if pref4_ctr[p4] >= 6 or any(ng8_ctr[g] >= 2 for g in ngs):
                picked.add(idx)
                continue
            h = hashlib.sha1(f"v18bk_topup|{at}".encode("utf-8")).hexdigest()[:12]
            selected.append({
                "id": f"v18bk_tu_{h}",
                "codec_id": f"kokoro_zf039_tu_{h}",
                "kind": "tts",
                "clip_id": None,
                "source": src,
                "text": at,
                "user_text": at,
                "assistant_text": at,
                "n_chars": count_zh_chars(at),
                "is_backchannel": False,
                "reused_from_v18": False,
            })
            pref4_ctr[p4] += 1
            for g in ngs:
                ng8_ctr[g] += 1
            hanzi_ctr.update(hset)
            toned_ctr.update(tset)
            picked.add(idx)
            got += 1
        remaining = [x for i, x in enumerate(remaining) if i not in picked]
        if got == 0:
            break

    print(
        f"[Topup Synth] Selected {len(selected)} sentences -> projected hanzi={len(hanzi_ctr)}, toned={len(toned_ctr)}",
        flush=True,
    )

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = KModel(
        repo_id="hexgrad/Kokoro-82M-v1.1-zh",
        config=str(KOKORO_CACHE_SNAP / "config.json"),
        model=str(KOKORO_CACHE_SNAP / "kokoro-v1_1-zh.pth"),
    ).to(dev).eval()
    pipe = KPipeline(lang_code="z", repo_id="hexgrad/Kokoro-82M-v1.1-zh", model=model, device=dev)

    t0 = time.perf_counter()
    out_rows: List[Dict[str, Any]] = []
    kept_synth = 0
    for idx, c in enumerate(selected, 1):
        text = c["text"]
        ps, _ = pipe.g2p(text)
        rec = dict(c)
        if "❓" in ps or not ps.strip():
            rec["synth_ok"] = False
            rec["reject_reason"] = "g2p_unk"
            out_rows.append(rec)
            continue
        torch.manual_seed(args.seed + 50000 + idx)
        chunks = [
            a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a, dtype=np.float32)
            for _, _, a in pipe(text, voice=str(KOKORO_VOICE_PT), speed=1.0)
            if a is not None
        ]
        pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        dur_s = len(pcm) / 24000.0
        cps = c["n_chars"] / max(dur_s, 1e-3)
        rms = float(np.sqrt(np.mean(pcm ** 2))) if pcm.size else 0.0
        peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
        clip_frac = float(np.mean(np.abs(pcm) >= 0.99)) if pcm.size else 0.0
        reason = None
        if pcm.size == 0 or not np.isfinite(pcm).all():
            reason = "nonfinite"
        elif dur_s < 1.0 or dur_s > 14.0:
            reason = "bad_dur"
        elif cps < 2.0 or cps > 5.8:
            reason = "bad_cps"
        elif rms < 1e-3 or peak < 0.02:
            reason = "silence"
        elif clip_frac >= 0.001:
            reason = "clipping"
        rec["dur_s"] = round(dur_s, 3)
        rec["chars_per_sec"] = round(cps, 2)
        if reason is None:
            wp = wav_dir / f"{c['id']}.wav"
            write_wav_24k_mono(pcm, wp)
            rec["synth_ok"] = True
            rec["wav_path"] = str(wp)
            kept_synth += 1
        else:
            rec["synth_ok"] = False
            rec["reject_reason"] = reason
        out_rows.append(rec)

    (out_dir / "topup_synth_candidates.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8"
    )
    print(f"[Topup Synth DONE] synth_ok={kept_synth}/{len(selected)} in {time.perf_counter()-t0:.1f}s", flush=True)


def stage_topup_encode(args: argparse.Namespace) -> None:
    """Screen top-up WAVs with frozen Stock ASR <= 0.06, encode via frozen LiquidCodec, and merge into V18b dataset."""
    DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
    DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
    for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from build_stage1_zh_qa_dataset import _normalize_text
    from build_v16_arma2_scaled_dataset import build_extended_leakage_guard
    from build_v16_arma_dataset import assert_zero_leakage, check_text_leakage
    from eval_zh_duplex import normalize_zh_for_cer, zh_cer
    import local_hooks as LH
    from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

    out_dir: Path = args.out_dir
    exact_norms, banned_subs, bench_norms = build_extended_leakage_guard(DEFAULT_CANARY_META)
    for _, s_txt in S01_TO_S10:
        exact_norms.add(_normalize_text(s_txt))
        zt = normalize_zh_for_cer(s_txt)
        if len(zt) >= 7:
            bench_norms.append(zt)

    cands = [
        r for r in _load_jsonl(out_dir / "topup_synth_candidates.jsonl")
        if r.get("synth_ok") and r.get("wav_path") and Path(r["wav_path"]).is_file()
        and check_text_leakage(str(r["assistant_text"]), exact_norms, banned_subs, bench_norms) is None
    ]
    cands.sort(key=lambda r: float(r["dur_s"]))
    print(f"[Topup Encode] Screening {len(cands)} WAVs via batched frozen Stock ASR + LiquidCodec...", flush=True)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, proc = loop_mod.load_lfm3_omni_full(str(STOCK_MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token_id is None:
        proc.tokenizer.pad_token_id = proc.tokenizer.eos_token_id
    codec = proc.audio_tokenizer.to(dev)
    codec.eval()

    t0 = time.perf_counter()
    bs = args.asr_batch_size
    kept_topup: List[Dict[str, Any]] = []
    topup_codec: Dict[str, torch.Tensor] = {}

    for b0 in range(0, len(cands), bs):
        sub = cands[b0 : b0 + bs]
        wavs24 = [read_wav_24k_f32(Path(r["wav_path"])) for r in sub]
        pcms16 = [
            np.interp(
                np.linspace(0.0, max(0, len(w) - 1), max(1, int(round(len(w) * 16000.0 / 24000.0)))),
                np.arange(len(w)),
                w,
            ).astype(np.float32)
            for w in wavs24
        ]
        hyps = _batch_transcribe_16k(full_omni, proc, pcms16, device=dev) if len(sub) > 1 else [LH.transcribe_pcm_16k_lfm3(full_omni, proc, pcms16[0], device=dev)]
        for r, w24, hyp in zip(sub, wavs24, hyps):
            cer = round(float(zh_cer(r["assistant_text"], hyp)), 4)
            if cer <= args.max_cer:
                peak = float(np.max(np.abs(w24)))
                arr = (w24 * (0.92 / peak)) if peak > 0.95 else w24
                codes_i16 = proc.encode_audio(arr).contiguous().to(torch.int16)
                nf = int(codes_i16.shape[0])
                rec = dict(r)
                rec.pop("wav_path", None)
                rec["stock_asr_hyp"] = hyp
                rec["stock_asr_cer"] = cer
                rec["asst_frames"] = nf
                rec["asst_dur_s"] = round(nf * 0.08, 3)
                rec["kept"] = True
                rec["system_prompt"] = OFFICIAL_TTS_ZH_FEMALE
                kept_topup.append(rec)
                topup_codec[str(rec["codec_id"])] = codes_i16

    del full_omni, proc, codec
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    # Merge into existing V18b tts_train + codec cache + dataset_summary.json
    sqa_tr = _load_jsonl(out_dir / "v18b_sqa_train.jsonl")
    sqa_va = _load_jsonl(out_dir / "v18b_sqa_val.jsonl")
    tts_tr = _load_jsonl(out_dir / "v18b_tts_train.jsonl") + kept_topup
    tts_va = _load_jsonl(out_dir / "v18b_tts_val.jsonl")
    combined = sqa_tr + sqa_va + tts_tr + tts_va
    final_leak = assert_zero_leakage(combined, exact_norms, banned_subs, bench_norms)

    (out_dir / "v18b_tts_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in tts_tr) + "\n", encoding="utf-8"
    )
    final_pt = out_dir / "v18b_kokoro_codec_cache.pt"
    all_codec: Dict[str, torch.Tensor] = torch.load(final_pt, map_location="cpu", weights_only=True)
    all_codec.update(topup_codec)
    torch.save(all_codec, final_pt)

    total_frames = sum(int(r["asst_frames"]) for r in combined)
    total_hrs = total_frames * 0.08 / 3600.0
    cers = np.asarray([float(r["stock_asr_cer"]) for r in combined], dtype=np.float64)
    durs = np.asarray([float(r["asst_dur_s"]) for r in combined], dtype=np.float64)
    ds_sum = json.loads((out_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    ds_sum.update({
        "topup_kept": len(kept_topup),
        "total_kept": len(combined),
        "tts_train": len(tts_tr),
        "by_kind": dict(Counter(r["kind"] for r in combined)),
        "by_source": dict(Counter(str(r.get("source", "unknown")).split(":")[0] for r in combined)),
        "total_frames": total_frames,
        "total_hours": round(total_hrs, 3),
        "mean_align_cer": round(float(cers.mean()), 4),
        "median_align_cer": round(float(np.median(cers)), 4),
        "zero_cer_rate": round(float((cers == 0.0).mean()), 4),
        "mean_dur_s": round(float(durs.mean()), 2),
        "codec_cache_mb": round(final_pt.stat().st_size / (1024.0 * 1024.0), 2),
        "zero_leakage_audit": final_leak,
    })
    (out_dir / "dataset_summary.json").write_text(json.dumps(ds_sum, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    wav_dir = out_dir / "_tmp_topup_wavs"
    if wav_dir.is_dir():
        shutil.rmtree(wav_dir)
    print(
        f"[Topup Encode DONE] kept_topup={len(kept_topup)}/{len(cands)} -> total={len(combined)} ({total_hrs:.3f}h, mean_cer={ds_sum['mean_align_cer']:.4f}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1 (V18b): De-boilerplated high-diversity Kokoro zf_039 dataset builder.")
    parser.add_argument("--stage", choices=["select-and-synth", "asr-and-encode", "topup-synth", "topup-encode", "finalize-manifest"], required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--target-sqa", type=int, default=1850)
    parser.add_argument("--target-devnas-tts", type=int, default=1250)
    parser.add_argument("--target-bznsyp-tts", type=int, default=1550)
    parser.add_argument("--topup-count", type=int, default=420)
    parser.add_argument("--max-cer", type=float, default=0.06)
    parser.add_argument("--asr-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--reselect", action="store_true")
    parser.add_argument("--keep-tmp-wavs", action="store_true")
    args = parser.parse_args()
    if args.stage == "select-and-synth":
        stage_select_and_synth(args)
    elif args.stage == "asr-and-encode":
        stage_asr_and_encode(args)
    elif args.stage == "topup-synth":
        stage_topup_synth(args)
    elif args.stage == "topup-encode":
        stage_topup_encode(args)
    else:
        stage_finalize_manifest(args)


if __name__ == "__main__":
    main()
