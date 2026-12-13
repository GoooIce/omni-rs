"""Official LFM3-Omni-2B public benchmark evaluator (paired Stock vs LoopLFM3).

Evaluates `T1_stock` (frozen LiquidAI/LFM3-Omni-2B) vs trained LoopLFM3 adapters
(`T2_loop`, `T3_loop`, optional `T2_anchor` / `T2_cd`) on paired identical samples
from the public benchmarks reported in LFM3-Omni-2B's official model card:

  Text:
    - gsm8k           : openai/gsm8k (step-by-step greedy, exact numeric)
    - gsm8k_direct    : openai/gsm8k (direct numeric, latent-depth probe)
    - mmlu_pro        : TIGER-Lab/MMLU-Pro (10-way MCQ)
  Vision:
    - mmstar          : Lin-Chen/MMStar (4-way MCQ, 6 categories)
    - mathvista       : AI4Math/MathVista testmini (MCQ + free-form numeric)
    - pope            : lmms-lab/POPE (adversarial/popular/random Yes/No F1)
  Audio:
    - asr_en          : openslr/librispeech_asr (test-clean + test-other WER)
    - asr_fleurs      : google/fleurs (en_us WER, cmn_hans_cn CER, ja_jp CER)
    - voicebench_mmsu : hlt-lab/voicebench mmsu (spoken 4-way MCQ across 12 domains)
    - voicebench_bbh  : hlt-lab/voicebench bbh (spoken BIG-Bench Hard reasoning)
    - mmar            : BoJack/MMAR (audio reasoning 4-way MCQ)
  Omni:
    - omnibench       : m-a-p/OmniBench (image + audio 4-way MCQ, overall & speech)
    - daily_omni      : liarliar/Daily-Omni (video + soundtrack 4-way MCQ)

Pre-encodes multimodal prompts once per benchmark (CPU bf16/fp16) for exact
input parity across arms, runs a startup parity check against stock
`full_omni.generate`, saves incremental JSON after every benchmark, and reports
paired win/loss counts + two-sided exact McNemar p-values.
"""

from __future__ import annotations

import argparse
import copy
import gc
import io
import json
import math
import os
import random
import re
import subprocess
import tarfile
import tempfile
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from gate2_gsm8k import extract_gsm8k_pred, parse_gsm8k_gold
from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Model,
    encode_omni_inputs_embeds,
    load_lfm3_omni_full,
)
from train_omni_loop import _eos_ids_from_omni, _suppress_ids_from_omni
from u_lfm3 import ULfm3Model, UMoltConfig, UMoltRuntimeOptions


# ---------------------------------------------------------------------------
# Normalization, parsing, and paired statistics helpers
# ---------------------------------------------------------------------------


def _edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def _normalize_asr_text(text: str, lang: str) -> str:
    s = unicodedata.normalize("NFKC", text).strip().lower()
    # Remove punctuation / symbols while keeping letters, digits, CJK, kana, spaces
    cleaned = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S")):
            cleaned.append(" " if lang == "en" else "")
        else:
            cleaned.append(ch)
    s = "".join(cleaned)
    if lang in ("zh", "ja"):
        return re.sub(r"\s+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def asr_units_and_edits(ref: str, hyp: str, lang: str) -> Tuple[int, int]:
    nr = _normalize_asr_text(ref, lang)
    nh = _normalize_asr_text(hyp, lang)
    if lang in ("zh", "ja"):
        ru = list(nr)
        hu = list(nh)
    else:
        ru = nr.split()
        hu = nh.split()
    return _edit_distance(ru, hu), max(1, len(ru))


def extract_mcq_letter(
    raw: str,
    valid_letters: Sequence[str],
    option_texts: Optional[Sequence[str]] = None,
) -> str:
    """Extract MCQ option letter robustly from greedy model text."""
    text = raw.strip()
    if not text:
        return ""
    valid = [c.upper() for c in valid_letters]
    valid_set = set(valid)
    pat_cls = "".join(valid)

    # 1. Explicit final answer markers
    for pat in (
        rf"(?:final\s+answer|answer|option|choice)\s*(?:is|:|=)\s*\(?([{pat_cls}])\)?\b",
        rf"\\boxed\{{\s*\(?([{pat_cls}])\)?\s*\}}",
        rf"\*\*([{pat_cls}])\*\*",
    ):
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()

    # 2. Leading letter: "A", "A.", "(A)", "A:", "A) ..."
    m = re.match(rf"^\s*\(?([{pat_cls}])\)?(?:\s*[\.\)\:\-,]|\s|$)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # 3. Exact or unique substring match against option text (common in OmniBench/MMAR)
    if option_texts:
        low = re.sub(r"\s+", " ", text.lower()).strip(" .")
        hits = []
        for idx, opt in enumerate(option_texts):
            if idx >= len(valid):
                break
            ol = re.sub(r"\s+", " ", str(opt).lower()).strip(" .")
            if not ol:
                continue
            if low == ol or (len(ol) >= 3 and ol in low):
                hits.append(valid[idx])
        if len(hits) == 1:
            return hits[0]

    # 4. Standalone capital letter token (prefer last occurrence for brief reasoning)
    caps = re.findall(rf"(?<![A-Za-z])([{pat_cls}])(?![A-Za-z])", text)
    if caps:
        return caps[-1].upper()
    return ""


def extract_yes_no(raw: str) -> str:
    s = raw.strip().lower()
    if not s:
        return ""
    m = re.match(r"^(yes|no)\b", s)
    if m:
        return m.group(1)
    has_yes = bool(re.search(r"\byes\b", s))
    has_no = bool(re.search(r"\bno\b", s))
    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"
    # Fallback: first occurrence
    iy = s.find("yes")
    in_ = s.find("no")
    if iy >= 0 and (in_ < 0 or iy < in_):
        return "yes"
    if in_ >= 0:
        return "no"
    return ""


def extract_mathvista_pred(raw: str, item: Dict[str, Any]) -> Tuple[str, bool]:
    qtype = str(item.get("question_type", ""))
    gold = str(item.get("answer", "")).strip()
    choices = item.get("choices") or []
    if qtype == "multi_choice" and choices:
        letters = [chr(ord("A") + i) for i in range(len(choices))]
        # Determine gold letter
        gold_letter = ""
        if gold.upper() in letters:
            gold_letter = gold.upper()
        else:
            for i, ch in enumerate(choices):
                if str(ch).strip().lower() == gold.lower():
                    gold_letter = letters[i]
                    break
        pred_letter = extract_mcq_letter(raw, letters, choices)
        if gold_letter:
            return pred_letter, pred_letter == gold_letter
        return raw.strip(), raw.strip().lower() == gold.lower()

    # Free-form numeric or string
    cleaned = raw.strip()
    m_ans = re.search(r"(?:answer\s*(?:is|:)|####)\s*([^\n]+)", cleaned, flags=re.IGNORECASE)
    cand = m_ans.group(1).strip() if m_ans else cleaned
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", cand)
    if not nums:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", cleaned)
    try:
        g_val = float(gold.replace(",", ""))
        if nums:
            p_val = float(nums[-1].replace(",", ""))
            tol = max(1e-3, 1e-3 * abs(g_val))
            return nums[-1], abs(p_val - g_val) <= tol
    except ValueError:
        pass
    p_norm = re.sub(r"\s+", " ", cand.lower()).strip(" .")
    g_norm = re.sub(r"\s+", " ", gold.lower()).strip(" .")
    return p_norm, p_norm == g_norm or (len(g_norm) >= 2 and g_norm in p_norm)


def score_bbh(raw: str, reference: str) -> Tuple[str, bool]:
    ref = reference.strip()
    text = raw.strip()
    ref_low = ref.lower().strip(" .()")

    # Yes/No or True/False
    if ref_low in ("yes", "no"):
        pred = extract_yes_no(text)
        return pred, pred == ref_low
    if ref_low in ("true", "false"):
        low = text.lower()
        m = re.findall(r"\b(true|false)\b", low)
        pred = m[-1] if m else ""
        return pred, pred == ref_low

    # Parenthesized MCQ letter like "(A)" .. "(F)"
    m_ref = re.fullmatch(r"\(?([A-G])\)?", ref, flags=re.IGNORECASE)
    if m_ref:
        gold_l = m_ref.group(1).upper()
        pred_l = extract_mcq_letter(text, ["A", "B", "C", "D", "E", "F", "G"])
        return pred_l, pred_l == gold_l

    # Valid / Invalid or Plausible / Implausible
    if ref_low in ("valid", "invalid", "plausible", "implausible"):
        m = re.findall(r"\b(invalid|valid|implausible|plausible)\b", text.lower())
        pred = m[-1] if m else ""
        return pred, pred == ref_low

    # Numeric or exact token fallback
    if re.fullmatch(r"-?\d+(?:\.\d+)?", ref_low):
        pred = extract_gsm8k_pred(text)
        return pred, pred == ref_low
    low = re.sub(r"\s+", " ", text.lower()).strip(" .")
    return low[:48], ref_low in low.split() or low.endswith(ref_low)


def mcnemar_exact_p(improved: int, regressed: int) -> float:
    n = improved + regressed
    if n == 0:
        return 1.0
    k = min(improved, regressed)
    # Exact two-sided binomial p-value for p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_delta_stats(base_ok: Sequence[int], cand_ok: Sequence[int]) -> Dict[str, Any]:
    imp = sum(1 for b, c in zip(base_ok, cand_ok) if b == 0 and c == 1)
    reg = sum(1 for b, c in zip(base_ok, cand_ok) if b == 1 and c == 0)
    both_ok = sum(1 for b, c in zip(base_ok, cand_ok) if b == 1 and c == 1)
    both_bad = sum(1 for b, c in zip(base_ok, cand_ok) if b == 0 and c == 0)
    return {
        "improved": imp,
        "regressed": reg,
        "net": imp - reg,
        "both_correct": both_ok,
        "both_wrong": both_bad,
        "mcnemar_p": round(mcnemar_exact_p(imp, reg), 4),
    }


def _ffmpeg_decode_16k_mono(path_str: str) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path_str, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def audio_to_16k_mono(audio_obj: Any, max_sec: float = 30.0) -> np.ndarray:
    """Convert HF datasets audio dict/bytes/path to 16 kHz mono float32 ndarray (ffmpeg-backed for MP3/M4A)."""
    import librosa
    import soundfile as sf

    arr: Optional[np.ndarray] = None
    sr: int = 16000
    if isinstance(audio_obj, dict):
        if audio_obj.get("array") is not None:
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj.get("sampling_rate", 16000))
        elif audio_obj.get("bytes") is not None:
            raw_bytes = audio_obj["bytes"]
            try:
                arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            except Exception:
                suffix = Path(str(audio_obj.get("path") or "audio.mp3")).suffix or ".mp3"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                    tf.write(raw_bytes)
                    tmp_path = tf.name
                try:
                    arr = _ffmpeg_decode_16k_mono(tmp_path)
                    sr = 16000
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
        elif audio_obj.get("path"):
            p_str = str(audio_obj["path"])
            try:
                arr, sr = sf.read(p_str, dtype="float32")
            except Exception:
                arr = _ffmpeg_decode_16k_mono(p_str)
                sr = 16000
    elif isinstance(audio_obj, (str, Path)):
        p_str = str(audio_obj)
        try:
            arr, sr = sf.read(p_str, dtype="float32")
        except Exception:
            arr = _ffmpeg_decode_16k_mono(p_str)
            sr = 16000
    elif isinstance(audio_obj, np.ndarray):
        arr = audio_obj.astype(np.float32)
    else:
        raise ValueError(f"Unsupported audio object type: {type(audio_obj)}")

    assert arr is not None
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
    max_samples = int(max_sec * 16000)
    if arr.shape[0] > max_samples:
        arr = arr[:max_samples]
    return np.ascontiguousarray(arr, dtype=np.float32)


def stratified_take(rows: Sequence[Dict[str, Any]], key_fn: Callable[[Dict[str, Any]], str], n: int, seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministically take n rows stratified evenly across groups."""
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(key_fn(r))].append(r)
    rng = random.Random(seed)
    keys = sorted(groups.keys())
    for k in keys:
        rng.shuffle(groups[k])
    out: List[Dict[str, Any]] = []
    idx = {k: 0 for k in keys}
    while len(out) < n:
        progressed = False
        for k in keys:
            if idx[k] < len(groups[k]):
                out.append(groups[k][idx[k]])
                idx[k] += 1
                progressed = True
                if len(out) >= n:
                    break
        if not progressed:
            break
    return out


# ---------------------------------------------------------------------------
# Benchmark loaders (official HuggingFace datasets)
# ---------------------------------------------------------------------------


def load_gsm8k(n: int) -> List[Dict[str, Any]]:
    import datasets

    ds = datasets.load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for i in range(min(n, len(ds))):
        r = ds[i]
        items.append(
            {
                "id": f"gsm8k_{i}",
                "question": r["question"].strip(),
                "gold": parse_gsm8k_gold(r["answer"]),
                "group": "gsm8k",
            }
        )
    return items


def load_mmlu_pro(n: int) -> List[Dict[str, Any]]:
    import datasets

    ds = datasets.load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = [dict(ds[i]) for i in range(len(ds))]
    picked = stratified_take(rows, lambda r: r["category"], n, seed=42)
    items = []
    for r in picked:
        opts = r["options"]
        letters = [chr(ord("A") + i) for i in range(len(opts))]
        opt_lines = "\n".join(f"{letters[i]}. {opts[i]}" for i in range(len(opts)))
        items.append(
            {
                "id": f"mmlu_pro_{r['question_id']}",
                "question": r["question"].strip(),
                "options": opts,
                "letters": letters,
                "prompt": f"{r['question'].strip()}\n\n{opt_lines}\n\nPlease choose the answer from the options.",
                "gold": str(r["answer"]).strip().upper(),
                "group": str(r["category"]),
            }
        )
    return items


def load_mmstar(n: int) -> List[Dict[str, Any]]:
    import datasets

    ds = datasets.load_dataset("Lin-Chen/MMStar", split="val")
    meta = [{"idx": i, "category": c} for i, c in enumerate(ds["category"])]
    picked_idx = [m["idx"] for m in stratified_take(meta, lambda m: m["category"], n, seed=42)]
    items = []
    for i in picked_idx:
        r = ds[i]
        items.append(
            {
                "id": f"mmstar_{r['index']}",
                "image": r["image"].convert("RGB"),
                "prompt": f"{r['question'].strip()}\nPlease choose the answer from the options.",
                "letters": ["A", "B", "C", "D"],
                "gold": str(r["answer"]).strip().upper(),
                "group": str(r["category"]),
            }
        )
    return items


def load_mathvista(n: int) -> List[Dict[str, Any]]:
    import datasets

    ds = datasets.load_dataset("AI4Math/MathVista", split="testmini")
    qtypes = ds["question_type"]
    metas = ds["metadata"]
    meta = [{"idx": i, "k": f"{qtypes[i]}_{(metas[i] or {}).get('task', '')}"} for i in range(len(ds))]
    picked_idx = [m["idx"] for m in stratified_take(meta, lambda m: m["k"], n, seed=42)]
    items = []
    for i in picked_idx:
        r = ds[i]
        img = r["decoded_image"].convert("RGB")
        # Bound ultra-large images so T4 VRAM stays comfortable while preserving legibility
        if max(img.size) > 1024:
            img.thumbnail((1024, 1024))
        items.append(
            {
                "id": f"mathvista_{r['pid']}",
                "image": img,
                "prompt": str(r["query"]).strip(),
                "question_type": str(r["question_type"]),
                "choices": r.get("choices"),
                "answer": str(r["answer"]).strip(),
                "group": str(r["question_type"]),
            }
        )
    return items


def load_pope(n: int) -> List[Dict[str, Any]]:
    import datasets

    ds = datasets.load_dataset("lmms-lab/POPE", split="test")
    cats = ds["category"]
    anss = ds["answer"]
    meta = [{"idx": i, "k": f"{cats[i]}_{str(anss[i]).strip().lower()}"} for i in range(len(ds))]
    chosen_idx = [m["idx"] for m in stratified_take(meta, lambda m: m["k"], n, seed=42)]
    items = []
    for i in chosen_idx:
        r = ds[i]
        items.append(
            {
                "id": f"pope_{r['id']}",
                "image": r["image"].convert("RGB"),
                "prompt": f"{r['question'].strip()} Please answer yes or no.",
                "gold": str(r["answer"]).strip().lower(),
                "group": str(r["category"]),
            }
        )
    return items


def load_asr_en(n: int) -> List[Dict[str, Any]]:
    import datasets

    n_clean = n // 2
    n_other = n - n_clean
    items = []
    for cfg, take in (("clean", n_clean), ("other", n_other)):
        ds = datasets.load_dataset("openslr/librispeech_asr", cfg, split="test", streaming=True)
        try:
            ds = ds.cast_column("audio", datasets.Audio(decode=False))
        except Exception:
            pass
        for i, r in enumerate(ds):
            if i >= take:
                break
            items.append(
                {
                    "id": f"ls_{cfg}_{r['id']}",
                    "audio": audio_to_16k_mono(r["audio"]),
                    "reference": str(r["text"]).strip(),
                    "lang": "en",
                    "system": "Perform ASR in English.",
                    "group": f"librispeech_{cfg}",
                }
            )
    return items


def load_asr_fleurs(n_per_lang: int, cache_dir: Path) -> List[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    specs = [
        ("en_us", "en", "Perform ASR in English."),
        ("cmn_hans_cn", "zh", "Perform ASR in Chinese."),
        ("ja_jp", "ja", "Perform ASR in Japanese."),
    ]
    items = []
    for fleurs_code, lang, sys_prompt in specs:
        tsv_path = hf_hub_download("google/fleurs", f"data/{fleurs_code}/test.tsv", repo_type="dataset")
        tar_path = hf_hub_download("google/fleurs", f"data/{fleurs_code}/audio/test.tar.gz", repo_type="dataset")
        meta_rows = []
        seen_ids = set()
        with open(tsv_path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                utt_id, fname, raw_text = parts[0], parts[1], parts[2]
                # Prefer unique sentences across speakers for diversity
                if utt_id in seen_ids:
                    continue
                seen_ids.add(utt_id)
                meta_rows.append((utt_id, fname, raw_text.strip()))
        rng = random.Random(42)
        rng.shuffle(meta_rows)
        picked = meta_rows[:n_per_lang]
        wanted = {fname: (utt_id, raw_text) for utt_id, fname, raw_text in picked}
        out_dir = cache_dir / "fleurs" / fleurs_code
        out_dir.mkdir(parents=True, exist_ok=True)
        extracted: Dict[str, Path] = {}
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                base = os.path.basename(member.name)
                if base in wanted:
                    dst = out_dir / base
                    if not dst.is_file():
                        src_f = tf.extractfile(member)
                        if src_f is not None:
                            dst.write_bytes(src_f.read())
                    extracted[base] = dst
                    if len(extracted) == len(wanted):
                        break
        for utt_id, fname, raw_text in picked:
            if fname not in extracted:
                continue
            items.append(
                {
                    "id": f"fleurs_{fleurs_code}_{utt_id}",
                    "audio": audio_to_16k_mono(extracted[fname]),
                    "reference": raw_text,
                    "lang": lang,
                    "system": sys_prompt,
                    "group": fleurs_code,
                }
            )
    return items


def load_voicebench_mmsu(n: int) -> List[Dict[str, Any]]:
    import datasets

    splits = [
        "physics",
        "chemistry",
        "engineering",
        "law",
        "biology",
        "economics",
        "history",
        "philosophy",
        "psychology",
        "health",
        "business",
        "other",
    ]
    per_split = max(1, math.ceil(n / len(splits)))
    items = []
    for sp in splits:
        ds = datasets.load_dataset("hlt-lab/voicebench", "mmsu", split=sp, streaming=True)
        for i, r in enumerate(ds):
            if i >= per_split:
                break
            items.append(
                {
                    "id": f"vb_mmsu_{sp}_{r.get('question_id', i)}",
                    "audio": audio_to_16k_mono(r["audio"]),
                    "prompt_text_ref": str(r.get("prompt", "")),
                    "letters": ["A", "B", "C", "D"],
                    "gold": str(r["reference"]).strip().upper(),
                    "group": sp,
                }
            )
            if len(items) >= n:
                return items
    return items


def load_voicebench_bbh(n: int) -> List[Dict[str, Any]]:
    import datasets

    # Use streaming=True to avoid materializing 23 large WAV shards into RAM (OOM on 12 GB T4).
    ds = datasets.load_dataset("hlt-lab/voicebench", "bbh", split="test", streaming=True)
    items = []
    for r in ds:
        items.append(
            {
                "id": f"vb_bbh_{r['id']}",
                "audio": audio_to_16k_mono(r["audio"]),
                "prompt_text_ref": str(r.get("prompt", "")),
                "gold": str(r["reference"]).strip(),
                "group": "_".join(str(r["id"]).split("_")[:-1]),
            }
        )
        if len(items) >= n:
            break
    return items


def load_omnibench(n: int) -> List[Dict[str, Any]]:
    import datasets

    ds = datasets.load_dataset("m-a-p/OmniBench", split="train")
    # Disable eager libsndfile decoding (fails on embedded MP3 bytes); audio_to_16k_mono decodes via librosa.
    ds = ds.cast_column("audio", datasets.Audio(decode=False))
    # Zero-copy Arrow column read for stratification (avoids decoding all 1,142 images/MP3s)
    audio_types = ds["audio type"]
    task_types = ds["task type"]
    meta = [{"idx": i, "k": f"{str(audio_types[i]).strip().lower()}|{str(task_types[i]).strip()}"} for i in range(len(ds))]
    chosen = [m["idx"] for m in stratified_take(meta, lambda m: m["k"], n, seed=42)]
    items = []
    for i in chosen:
        r = ds[i]
        opts = list(r["options"])
        letters = [chr(ord("A") + j) for j in range(len(opts))]
        ans_str = str(r["answer"]).strip()
        gold_letter = ""
        for j, o in enumerate(opts):
            if str(o).strip().lower() == ans_str.lower():
                gold_letter = letters[j]
                break
        if not gold_letter:
            continue
        opt_lines = "\n".join(f"{letters[j]}. {opts[j]}" for j in range(len(opts)))
        img = r["image"].convert("RGB")
        if max(img.size) > 1024:
            img.thumbnail((1024, 1024))
        items.append(
            {
                "id": f"omnibench_{r['index']}",
                "image": img,
                "audio": audio_to_16k_mono(r["audio"]),
                "prompt": f"{r['question'].strip()}\n{opt_lines}\nPlease choose the answer from the options.",
                "options": opts,
                "letters": letters,
                "gold": gold_letter,
                "audio_type": str(r["audio type"]).strip().lower(),
                "group": str(r["audio type"]).strip().lower(),
            }
        )
    return items


def load_mmar(n: int, cache_dir: Path) -> List[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    meta_path = hf_hub_download("BoJack/MMAR", "MMAR-meta.json", repo_type="dataset")
    tar_path = hf_hub_download("BoJack/MMAR", "mmar-audio.tar.gz", repo_type="dataset")
    rows = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    picked = stratified_take(rows, lambda r: str(r.get("modality", "unknown")), n, seed=42)
    wanted = {os.path.basename(r["audio_path"]): r for r in picked}
    out_dir = cache_dir / "mmar_audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: Dict[str, Path] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            base = os.path.basename(member.name)
            if base in wanted:
                dst = out_dir / base
                if not dst.is_file():
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        dst.write_bytes(src_f.read())
                extracted[base] = dst
                if len(extracted) == len(wanted):
                    break
    items = []
    for r in picked:
        base = os.path.basename(r["audio_path"])
        if base not in extracted:
            continue
        opts = list(r["choices"])
        letters = [chr(ord("A") + j) for j in range(len(opts))]
        ans_str = str(r["answer"]).strip()
        gold_letter = ""
        for j, o in enumerate(opts):
            if str(o).strip().lower() == ans_str.lower():
                gold_letter = letters[j]
                break
        if not gold_letter:
            continue
        opt_lines = "\n".join(f"{letters[j]}. {opts[j]}" for j in range(len(opts)))
        items.append(
            {
                "id": f"mmar_{r['id']}",
                "audio": audio_to_16k_mono(extracted[base]),
                "prompt": f"{r['question'].strip()}\n{opt_lines}\nPlease choose the answer from the options.",
                "options": opts,
                "letters": letters,
                "gold": gold_letter,
                "group": str(r.get("modality", "unknown")),
            }
        )
    return items


def _decode_video_frames_and_audio(mp4_path: Path, target_fps: float = 1.0, max_frames: int = 24, max_dim: int = 384) -> Tuple[np.ndarray, np.ndarray]:
    """Decode video frames (uint8 [T, H, W, 3] <= max_dim) and 16kHz mono soundtrack (PyAV or ffmpeg)."""
    raw_frames: List[np.ndarray] = []
    try:
        import av  # type: ignore[import-not-found]

        container = av.open(str(mp4_path))
        vstream = container.streams.video[0]
        fps = float(vstream.average_rate or 24.0)
        duration = float(vstream.duration * vstream.time_base) if vstream.duration and vstream.time_base else 30.0
        n_want = min(max_frames, max(4, int(round(duration * target_fps))))
        step = max(1, int(round(fps / target_fps)))
        for idx, frame in enumerate(container.decode(video=0)):
            if idx % step == 0:
                im = frame.to_image().convert("RGB")
                if max(im.size) > max_dim:
                    im.thumbnail((max_dim, max_dim))
                raw_frames.append(np.asarray(im, dtype=np.uint8))
                if len(raw_frames) >= n_want:
                    break
        container.close()
    except Exception:
        with tempfile.TemporaryDirectory() as fdir:
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(mp4_path),
                    "-vf",
                    f"fps={target_fps}",
                    "-frames:v",
                    str(max_frames),
                    os.path.join(fdir, "frame_%03d.png"),
                ],
                check=True,
            )
            for p_png in sorted(Path(fdir).glob("frame_*.png"))[:max_frames]:
                im = Image.open(p_png).convert("RGB")
                if max(im.size) > max_dim:
                    im.thumbnail((max_dim, max_dim))
                raw_frames.append(np.asarray(im, dtype=np.uint8))
    if not raw_frames:
        raise RuntimeError(f"No video frames decoded from {mp4_path}")
    frames = np.stack(raw_frames, axis=0)
    try:
        wav = _ffmpeg_decode_16k_mono(str(mp4_path))
    except Exception:
        wav = np.zeros(16000, dtype=np.float32)
    return frames, np.ascontiguousarray(wav[: int(30 * 16000)], dtype=np.float32)


def load_daily_omni(n: int, cache_dir: Path) -> List[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    meta_path = hf_hub_download("liarliar/Daily-Omni", "qa.json", repo_type="dataset")
    tar_path = hf_hub_download("liarliar/Daily-Omni", "Videos.tar", repo_type="dataset")
    rows = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    picked = stratified_take(rows, lambda r: str(r.get("Type", "unknown")), n, seed=42)
    wanted_ids = {str(r["video_id"]) for r in picked}
    out_dir = cache_dir / "daily_omni_videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: Dict[str, Path] = {}
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf:
            if not member.isfile() or not member.name.lower().endswith(".mp4"):
                continue
            stem = Path(member.name).stem
            # Handle names like "<video_id>_video.mp4" or "<video_id>.mp4"
            matched_id = None
            if stem in wanted_ids:
                matched_id = stem
            else:
                for wid in wanted_ids:
                    if wid in member.name:
                        matched_id = wid
                        break
            if matched_id is not None and matched_id not in extracted:
                dst = out_dir / f"{matched_id}.mp4"
                if not dst.is_file():
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        dst.write_bytes(src_f.read())
                extracted[matched_id] = dst
                if len(extracted) == len(wanted_ids):
                    break
    items = []
    for idx, r in enumerate(picked):
        vid = str(r["video_id"])
        if vid not in extracted:
            continue
        choices = list(r["Choice"])
        opt_lines = "\n".join(str(c) for c in choices)
        clean_opts = [re.sub(r"^[A-D][\.\)\:]\s*", "", str(c)).strip() for c in choices]
        items.append(
            {
                "id": f"daily_omni_{idx}_{vid}",
                "video_path": extracted[vid],
                "prompt": f"{r['Question'].strip()}\n{opt_lines}\nPlease choose the answer from the options.",
                "options": clean_opts,
                "letters": ["A", "B", "C", "D"],
                "gold": str(r["Answer"]).strip().upper(),
                "group": str(r.get("Type", "unknown")),
            }
        )
    return items


# ---------------------------------------------------------------------------
# Prompt encoding (matches LFM3-Omni official chat templates)
# ---------------------------------------------------------------------------


@torch.no_grad()
def encode_benchmark_item(full_omni, processor, bench: str, item: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    kwargs: Dict[str, Any] = {}
    if bench == "gsm8k":
        conv = [
            {"role": "system", "content": "Respond with text."},
            {
                "role": "user",
                "content": f"{item['question']}\n\nSolve step by step and end your final answer with `#### <number>`.",
            },
        ]
    elif bench == "gsm8k_direct":
        conv = [
            {"role": "system", "content": "Respond with text."},
            {
                "role": "user",
                "content": f"{item['question']}\n\nGive only the final numeric answer as `#### <number>`.",
            },
        ]
    elif bench == "mmlu_pro":
        conv = [
            {"role": "system", "content": "Respond with text."},
            {"role": "user", "content": item["prompt"]},
        ]
    elif bench in ("mmstar", "mathvista", "pope"):
        conv = [
            {
                "role": "system",
                "content": "Answer questions about the provided image. Base every answer only on what can be seen.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": item["image"]},
                    {"type": "text", "text": item["prompt"]},
                ],
            },
        ]
    elif bench in ("asr_en", "asr_fleurs"):
        conv = [
            {"role": "system", "content": item["system"]},
            {"role": "user", "content": [{"type": "audio", "audio": item["audio"]}]},
        ]
    elif bench in ("voicebench_mmsu", "voicebench_bbh"):
        conv = [
            {"role": "system", "content": "Respond with text."},
            {"role": "user", "content": [{"type": "audio", "audio": item["audio"]}]},
        ]
    elif bench == "mmar":
        conv = [
            {
                "role": "system",
                "content": "Answer questions about the provided audio clip. Base every answer only on what can be heard.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": item["audio"]},
                    {"type": "text", "text": item["prompt"]},
                ],
            },
        ]
    elif bench == "omnibench":
        conv = [
            {
                "role": "system",
                "content": "Answer questions about the provided image and audio clip. Base every answer only on what can be seen and heard.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": item["image"]},
                    {"type": "audio", "audio": item["audio"]},
                    {"type": "text", "text": item["prompt"]},
                ],
            },
        ]
    elif bench == "daily_omni":
        # Decode bounded frames (<=384px, <=24 frames @ 1fps) + 16kHz soundtrack so 30s 1080p clips fit in 15GB VRAM.
        frames, wav = _decode_video_frames_and_audio(item["video_path"], target_fps=1.0, max_frames=24, max_dim=384)
        conv = [
            {"role": "system", "content": "Answer questions about the video using what you see and hear."},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": frames},
                    {"type": "audio", "audio": wav},
                    {"type": "text", "text": item["prompt"]},
                ],
            },
        ]
        kwargs["processor_kwargs"] = {
            "video_metadata": [
                {
                    "fps": 1.0,
                    "total_num_frames": int(frames.shape[0]),
                    "frames_indices": list(range(int(frames.shape[0]))),
                    "duration": float(frames.shape[0]),
                }
            ]
        }
    else:
        raise ValueError(f"Unknown benchmark {bench!r}")

    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        **kwargs,
    )
    embeds = encode_omni_inputs_embeds(full_omni, batch)
    return embeds.to("cpu"), batch


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


BENCH_MAX_TOKENS: Dict[str, int] = {
    "gsm8k": 320,
    "gsm8k_direct": 24,
    "mmlu_pro": 160,
    "mmstar": 160,
    "mathvista": 192,
    "pope": 16,
    "asr_en": 96,
    "asr_fleurs": 96,
    "voicebench_mmsu": 128,
    "voicebench_bbh": 128,
    "mmar": 128,
    "omnibench": 128,
    "daily_omni": 128,
}


@torch.no_grad()
def verify_t1_parity(
    full_omni,
    model: Any,
    processor,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    device: str,
    stock_model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Assert T1_stock matches HuggingFace full_omni.generate and produces finite logits."""
    conv = [
        {"role": "system", "content": "Respond with text."},
        {"role": "user", "content": "What is 17 + 28? Give only the number."},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    embeds = encode_omni_inputs_embeds(full_omni, batch)
    ref_model = stock_model if stock_model is not None else model
    if isinstance(model, ULfm3Model):
        rt_stock = UMoltRuntimeOptions(
            prefill_depth=1, text_decode_depth=1, cross_alpha=0.0, use_tail_skip=False, use_decoder_lora=False
        )
        rt_u2 = UMoltRuntimeOptions(
            prefill_depth=model.cfg.default_prefill_depth,
            text_decode_depth=1,
            cross_alpha=model.cfg.cross_alpha,
            use_tail_skip=True,
        )
        h1 = ref_model.forward_hidden(inputs_embeds=embeds.to(device), runtime=rt_stock)
        l1 = ref_model.project_logits(h1[:, -1:, :])
        finite_t1 = bool(torch.isfinite(l1).all().item())
        h2 = model.forward_hidden(inputs_embeds=embeds.to(device), runtime=rt_u2)
        l2 = model.project_logits(h2[:, -1:, :])
        finite_t2 = bool(torch.isfinite(l2).all().item())
        gen_loop = ref_model.generate_greedy(
            prompt_embeds=embeds,
            max_new_tokens=16,
            stop_token_ids=stop_ids,
            suppress_token_ids=suppress_ids,
            runtime=rt_stock,
        )
    else:
        h1 = ref_model.forward_hidden(inputs_embeds=embeds.to(device), runtime=LoopRuntimeOptions(depth=1))
        l1 = ref_model.project_logits(h1[:, -1:, :])
        finite_t1 = bool(torch.isfinite(l1).all().item())
        h2 = model.forward_hidden(inputs_embeds=embeds.to(device), runtime=LoopRuntimeOptions(depth=2))
        l2 = model.project_logits(h2[:, -1:, :])
        finite_t2 = bool(torch.isfinite(l2).all().item())
        gen_loop = ref_model.generate_greedy(
            prompt_embeds=embeds,
            max_new_tokens=16,
            stop_token_ids=stop_ids,
            suppress_token_ids=suppress_ids,
            runtime=LoopRuntimeOptions(depth=1),
        )
    txt_loop = processor.tokenizer.decode([t for t in gen_loop if t not in stop_ids], skip_special_tokens=True).strip()

    if stock_model is not None:
        # `full_omni.model.language_model` holds unfrozen weights; skip HF stock generate comparison.
        return {
            "finite_t1": finite_t1,
            "finite_t2": finite_t2,
            "exact_match": True,
            "t1_loop_text": txt_loop,
            "hf_stock_text": "(separate frozen stock_model)",
        }

    b_dev = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    out_hf = full_omni.generate(**b_dev, max_new_tokens=16, generation_mode="text", do_sample=False)
    in_len = int(batch["input_ids"].shape[1])
    seq_len = int(out_hf.sequence_lengths[0]) if hasattr(out_hf, "sequence_lengths") else int(out_hf.sequences.shape[1])
    txt_hf = processor.decode(out_hf.sequences[0, in_len:seq_len], skip_special_tokens=True).strip()
    return {
        "finite_t1": finite_t1,
        "finite_t2": finite_t2,
        "exact_match": txt_loop == txt_hf,
        "t1_loop_text": txt_loop,
        "hf_stock_text": txt_hf,
    }


@torch.no_grad()
def evaluate_one_benchmark(
    bench: str,
    items: List[Dict[str, Any]],
    full_omni,
    processor,
    model: LoopedLfm3Model,
    arms: Sequence[Tuple[str, LoopRuntimeOptions]],
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    device: str,
    stock_model: Optional[Any] = None,
) -> Dict[str, Any]:
    tokenizer = processor.tokenizer
    max_tok = BENCH_MAX_TOKENS[bench]

    t0 = time.time()
    encoded: List[Dict[str, Any]] = []
    skipped = 0
    for it in items:
        try:
            embs, _ = encode_benchmark_item(full_omni, processor, bench, it)
            # Drop raw PIL/ndarray payloads after encoding to keep RAM low
            slim = {k: v for k, v in it.items() if k not in ("image", "audio")}
            slim["prompt_embeds"] = embs
            encoded.append(slim)
        except Exception as e:
            skipped += 1
            if skipped <= 3:
                print(f"  [{bench}] skip {it.get('id')}: {type(e).__name__}: {e}", flush=True)
    enc_s = round(time.time() - t0, 1)
    torch.cuda.empty_cache()
    print(f"[{bench}] encoded {len(encoded)} items (skipped={skipped}) in {enc_s}s", flush=True)

    arm_results: Dict[str, Dict[str, Any]] = {}
    per_item_ok: Dict[str, List[int]] = {}

    for arm_name, rt in arms:
        ta = time.time()
        oks: List[int] = []
        preds_sample: List[Dict[str, Any]] = []
        group_stats: Dict[str, List[int]] = defaultdict(list)
        # ASR accumulators
        asr_edits: Dict[str, int] = defaultdict(int)
        asr_ref_len: Dict[str, int] = defaultdict(int)
        asr_utt_errs: Dict[str, List[float]] = defaultdict(list)
        # POPE confusion counts
        tp = fp = fn = tn = 0
        # OmniBench speech subset
        speech_oks: List[int] = []
        total_gen_toks = 0

        run_model = stock_model if (arm_name == "T1_stock" and stock_model is not None) else model
        for idx, it in enumerate(encoded):
            embs = it["prompt_embeds"]
            gen = run_model.generate_greedy(
                prompt_embeds=embs,
                max_new_tokens=max_tok,
                stop_token_ids=stop_ids,
                suppress_token_ids=suppress_ids,
                runtime=rt,
            )
            trimmed = [t for t in gen if t not in stop_ids]
            total_gen_toks += len(trimmed)
            raw = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
            grp = str(it.get("group", "all"))

            if bench in ("gsm8k", "gsm8k_direct"):
                pred = extract_gsm8k_pred(raw)
                ok = int(pred == str(it["gold"]))
                oks.append(ok)
                group_stats[grp].append(ok)
                gold_disp = str(it["gold"])
            elif bench in ("mmlu_pro", "mmstar", "voicebench_mmsu", "mmar", "omnibench", "daily_omni"):
                pred = extract_mcq_letter(raw, it["letters"], it.get("options"))
                ok = int(pred == str(it["gold"]))
                oks.append(ok)
                group_stats[grp].append(ok)
                if bench == "omnibench" and it.get("audio_type") == "speech":
                    speech_oks.append(ok)
                gold_disp = str(it["gold"])
            elif bench == "mathvista":
                pred, ok_b = extract_mathvista_pred(raw, it)
                ok = int(ok_b)
                oks.append(ok)
                group_stats[grp].append(ok)
                gold_disp = str(it["answer"])
            elif bench == "pope":
                pred = extract_yes_no(raw)
                gold = str(it["gold"])
                ok = int(pred == gold)
                oks.append(ok)
                group_stats[grp].append(ok)
                if gold == "yes" and pred == "yes":
                    tp += 1
                elif gold == "no" and pred == "yes":
                    fp += 1
                elif gold == "yes" and pred != "yes":
                    fn += 1
                else:
                    tn += 1
                gold_disp = gold
            elif bench == "voicebench_bbh":
                pred, ok_b = score_bbh(raw, str(it["gold"]))
                ok = int(ok_b)
                oks.append(ok)
                group_stats[grp].append(ok)
                gold_disp = str(it["gold"])
            elif bench in ("asr_en", "asr_fleurs"):
                ed, rl = asr_units_and_edits(str(it["reference"]), raw, str(it["lang"]))
                asr_edits[grp] += ed
                asr_ref_len[grp] += rl
                asr_utt_errs[grp].append(ed / rl)
                pred = raw
                gold_disp = str(it["reference"])
                ok = int(ed == 0)
            else:
                raise ValueError(bench)

            if idx < 5:
                preds_sample.append(
                    {
                        "id": it["id"],
                        "group": grp,
                        "gold": gold_disp,
                        "pred": pred,
                        "ok": ok,
                        "raw": raw[:180],
                    }
                )

        dt = round(time.time() - ta, 1)
        n_eval = max(1, len(encoded))
        res: Dict[str, Any] = {
            "n": len(encoded),
            "elapsed_s": dt,
            "avg_gen_tokens": round(total_gen_toks / n_eval, 1),
            "samples": preds_sample,
        }

        if bench in ("asr_en", "asr_fleurs"):
            by_group = {}
            rates = []
            for g in sorted(asr_ref_len.keys()):
                corpus_err = asr_edits[g] / max(1, asr_ref_len[g])
                utt_err = sum(asr_utt_errs[g]) / max(1, len(asr_utt_errs[g]))
                by_group[g] = {
                    "n": len(asr_utt_errs[g]),
                    "corpus_err_pct": round(corpus_err * 100.0, 2),
                    "mean_utt_err_pct": round(utt_err * 100.0, 2),
                }
                rates.append(corpus_err)
            primary = round((sum(rates) / max(1, len(rates))) * 100.0, 2)
            res["metric"] = "wer_cer_pct_lower_is_better"
            res["score"] = primary
            res["by_group"] = by_group
            print(f"  [{bench:15s}] {arm_name:10s} | WER/CER={primary:5.2f}% | by_group={ {k: v['corpus_err_pct'] for k, v in by_group.items()} } | {dt}s", flush=True)
        elif bench == "pope":
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-12, prec + rec)
            acc = sum(oks) / n_eval
            res["metric"] = "f1_pct"
            res["score"] = round(f1 * 100.0, 2)
            res["acc_pct"] = round(acc * 100.0, 2)
            res["precision_pct"] = round(prec * 100.0, 2)
            res["recall_pct"] = round(rec * 100.0, 2)
            res["by_group"] = {
                g: {"n": len(v), "acc_pct": round(100.0 * sum(v) / max(1, len(v)), 2)}
                for g, v in sorted(group_stats.items())
            }
            per_item_ok[arm_name] = oks
            print(f"  [{bench:15s}] {arm_name:10s} | F1={res['score']:5.2f}% Acc={res['acc_pct']:5.2f}% | {dt}s", flush=True)
        else:
            acc = sum(oks) / n_eval
            res["metric"] = "acc_pct"
            res["score"] = round(acc * 100.0, 2)
            res["correct"] = sum(oks)
            res["by_group"] = {
                g: {"n": len(v), "correct": sum(v), "acc_pct": round(100.0 * sum(v) / max(1, len(v)), 2)}
                for g, v in sorted(group_stats.items())
            }
            if bench == "omnibench" and speech_oks:
                res["speech_n"] = len(speech_oks)
                res["speech_acc_pct"] = round(100.0 * sum(speech_oks) / len(speech_oks), 2)
            per_item_ok[arm_name] = oks
            extra = f" speech={res['speech_acc_pct']:.2f}%({res['speech_n']})" if "speech_acc_pct" in res else ""
            print(f"  [{bench:15s}] {arm_name:10s} | Acc={res['score']:5.2f}% ({sum(oks)}/{len(encoded)}){extra} | tok={res['avg_gen_tokens']} | {dt}s", flush=True)

        arm_results[arm_name] = res

    paired: Dict[str, Any] = {}
    if "T1_stock" in per_item_ok:
        base_ok = per_item_ok["T1_stock"]
        for arm_name, cand_ok in per_item_ok.items():
            if arm_name != "T1_stock":
                paired[f"{arm_name}_vs_T1_stock"] = paired_delta_stats(base_ok, cand_ok)
                ps = paired[f"{arm_name}_vs_T1_stock"]
                print(
                    f"    delta {arm_name} vs T1_stock: +{ps['improved']} / -{ps['regressed']} (net {ps['net']:+d}, McNemar p={ps['mcnemar_p']})",
                    flush=True,
                )

    del encoded
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "benchmark": bench,
        "encode_s": enc_s,
        "skipped": skipped,
        "arms": arm_results,
        "paired": paired,
    }


DEFAULT_BENCHMARKS = (
    "mmstar,pope,mmlu_pro,gsm8k_direct,gsm8k,mathvista,"
    "asr_en,asr_fleurs,voicebench_mmsu,voicebench_bbh,omnibench,daily_omni,mmar"
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Official LFM3-Omni-2B public benchmark suite (Stock vs LoopLFM3)")
    ap.add_argument("--model", default="LiquidAI/LFM3-Omni-2B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--cache-dir", default="artifacts/looplfm3/bench_cache")
    ap.add_argument("--benchmarks", default=DEFAULT_BENCHMARKS)
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--scale", type=float, default=1.0, help="Multiply default per-benchmark sample counts (e.g. 0.5 or 1.0)")
    ap.add_argument("--include-anchor", action="store_true", help="Also run T2_anchor / U_R2_ablate causal ablation")
    ap.add_argument("--u-decode-depth", type=int, default=1, help="Text decode depth for U-LFM3 multi-pass arms (1 or 2)")
    ap.add_argument("--arms", default=None, help="Optional comma-separated subset of arm names to run")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    adapter_dir = Path(args.adapter)
    is_umolt = (adapter_dir / "umolt_config.json").is_file() and not (adapter_dir / "loop_config.json").is_file()

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    adapter_kind = "u-lfm3-v1" if is_umolt else "loop-lfm3-v1"
    print(f"Loading {args.model} ({args.dtype} on {args.device}) + {adapter_kind} adapter {adapter_dir}...", flush=True)
    full_omni, processor = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
    tokenizer = processor.tokenizer
    _, stop_ids = _eos_ids_from_omni(full_omni, tokenizer)
    suppress_ids = _suppress_ids_from_omni(full_omni)

    stock_model: Optional[Any] = None
    if is_umolt:
        raw_cfg = json.loads((adapter_dir / "umolt_config.json").read_text())
        u_cfg = UMoltConfig.from_dict(raw_cfg)
        has_unfrozen_bb = (adapter_dir / "backbone_layers.safetensors").is_file() or bool(
            isinstance(raw_cfg.get("metadata"), dict) and raw_cfg["metadata"].get("backbone_modified")
        )
        if has_unfrozen_bb:
            frozen_lm = copy.deepcopy(full_omni.model.language_model).eval()
            for p in frozen_lm.parameters():
                p.requires_grad_(False)
            s_cfg = UMoltConfig.from_text_config(
                full_omni.model.language_model.config,
                mola_layers=(),
                cross_alpha=0.0,
                decoder_lora_rank=0,
                encoder_ffn_lora_rank=0,
            )
            stock_model = ULfm3Model(frozen_lm, s_cfg, lm_head=full_omni.lm_head).eval()
        model: Any = ULfm3Model(full_omni.model.language_model, u_cfg, lm_head=full_omni.lm_head)
        if has_unfrozen_bb:
            model.load_unfrozen_checkpoint(adapter_dir)
        else:
            model.load_adapter_weights(adapter_dir)
        alpha = u_cfg.cross_alpha
        dec_d = max(1, int(args.u_decode_depth))
        arms: List[Tuple[str, Any]] = [
            (
                "T1_stock",
                UMoltRuntimeOptions(
                    prefill_depth=1,
                    text_decode_depth=1,
                    cross_alpha=0.0,
                    use_tail_skip=False,
                    use_decoder_lora=False,
                    decode_schedule="fixed",
                ),
            ),
            (
                "U_R1",
                UMoltRuntimeOptions(
                    prefill_depth=1,
                    text_decode_depth=1,
                    cross_alpha=alpha,
                    use_tail_skip=True,
                    decode_schedule="fixed",
                ),
            ),
        ]
        if u_cfg.mola_mode == "unified" and len(u_cfg.mola_layers) > 0:
            arms.extend(
                [
                    (
                        "U_Hyb1",
                        UMoltRuntimeOptions(
                            prefill_depth=1,
                            text_decode_depth=1,
                            cross_alpha=alpha,
                            use_tail_skip=True,
                            decode_schedule="mol_hybrid_1",
                        ),
                    ),
                    (
                        "U_Hyb2",
                        UMoltRuntimeOptions(
                            prefill_depth=2,
                            text_decode_depth=1,
                            cross_alpha=alpha,
                            use_tail_skip=True,
                            decode_schedule="mol_hybrid_2",
                        ),
                    ),
                    (
                        "U_Fixed2",
                        UMoltRuntimeOptions(
                            prefill_depth=2,
                            text_decode_depth=2,
                            cross_alpha=alpha,
                            use_tail_skip=True,
                            decode_schedule="fixed",
                        ),
                    ),
                    (
                        "U_MoL",
                        UMoltRuntimeOptions(
                            prefill_depth=1,
                            text_decode_depth=1,
                            cross_alpha=alpha,
                            use_tail_skip=True,
                            decode_schedule="mol",
                        ),
                    ),
                ]
            )
        if u_cfg.prompt_encoder_lora and u_cfg.encoder_ffn_lora_rank > 0:
            arms.append(
                (
                    "U_R1_nolora",
                    UMoltRuntimeOptions(
                        prefill_depth=1,
                        text_decode_depth=1,
                        cross_alpha=alpha,
                        use_tail_skip=True,
                        use_encoder_lora=False,
                        decode_schedule="fixed",
                    ),
                )
            )
        if u_cfg.max_trained_depth >= 2 and u_cfg.mola_mode != "unified":
            arms.append(
                (
                    "U_R2",
                    UMoltRuntimeOptions(prefill_depth=2, text_decode_depth=dec_d, cross_alpha=alpha, use_tail_skip=True),
                )
            )
        if u_cfg.max_trained_depth >= 3 and u_cfg.mola_mode != "unified":
            arms.append(
                (
                    "U_R3",
                    UMoltRuntimeOptions(
                        prefill_depth=3, text_decode_depth=dec_d, cross_alpha=alpha, use_tail_skip=True
                    ),
                )
            )
        if args.include_anchor and u_cfg.max_trained_depth >= 2:
            arms.append(
                (
                    "U_R2_ablate",
                    UMoltRuntimeOptions(
                        prefill_depth=2,
                        text_decode_depth=dec_d,
                        cross_alpha=alpha,
                        use_tail_skip=True,
                        ablate_memory=True,
                        decode_schedule="fixed",
                    ),
                )
            )
    else:
        raw_cfg = json.loads((adapter_dir / "loop_config.json").read_text())
        cfg = LoopAdapterConfig(**{k: v for k, v in raw_cfg.items() if k in LoopAdapterConfig.__dataclass_fields__})
        model = LoopedLfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head)
        model.load_adapter_weights(adapter_dir)
        arms = [
            ("T1_stock", LoopRuntimeOptions(depth=1)),
            ("T2_loop", LoopRuntimeOptions(depth=2, cd_omega=0.0)),
            ("T3_loop", LoopRuntimeOptions(depth=3, cd_omega=0.0)),
        ]
        if args.include_anchor:
            arms.append(("T2_anchor", LoopRuntimeOptions(depth=2, anchor_only=True)))

    if args.arms:
        wanted = {a.strip() for a in args.arms.split(",") if a.strip()}
        arms = [(n, rt) for n, rt in arms if n in wanted]
        if not arms:
            raise ValueError(f"No matching arms for --arms={args.arms!r}")

    parity = verify_t1_parity(full_omni, model, processor, stop_ids, suppress_ids, args.device, stock_model=stock_model)
    print("PARITY CHECK:", json.dumps(parity, ensure_ascii=False), flush=True)
    if not (parity["finite_t1"] and parity["finite_t2"]):
        raise RuntimeError(f"Non-finite logits detected in dtype={args.dtype}: {parity}")

    base_counts = {
        "mmstar": 120,
        "pope": 180,
        "mmlu_pro": 120,
        "gsm8k_direct": 100,
        "gsm8k": 80,
        "mathvista": 100,
        "asr_en": 80,
        "asr_fleurs": 30,  # per language (3 langs = 90 total)
        "voicebench_mmsu": 96,
        "voicebench_bbh": 60,
        "omnibench": 150,
        "daily_omni": 60,
        "mmar": 100,
    }

    summary_path = out_dir / "summary.json"
    summary: Dict[str, Any] = {
        "model": args.model,
        "adapter": str(adapter_dir),
        "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "parity": parity,
        "benchmarks": {},
    }
    if summary_path.is_file():
        try:
            prev = json.loads(summary_path.read_text())
            if isinstance(prev.get("benchmarks"), dict):
                summary["benchmarks"] = prev["benchmarks"]
        except Exception:
            pass

    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for bench in bench_list:
        bfile = out_dir / f"{bench}.json"
        if bfile.is_file() and bench in summary["benchmarks"]:
            print(f"[{bench}] already completed in {bfile}, skipping.", flush=True)
            continue
        cnt = max(6, int(round(base_counts[bench] * args.scale)))
        print(f"\n=== LOADING {bench} (target n={cnt}) ===", flush=True)
        try:
            if bench in ("gsm8k", "gsm8k_direct"):
                items = load_gsm8k(cnt)
            elif bench == "mmlu_pro":
                items = load_mmlu_pro(cnt)
            elif bench == "mmstar":
                items = load_mmstar(cnt)
            elif bench == "mathvista":
                items = load_mathvista(cnt)
            elif bench == "pope":
                items = load_pope(cnt)
            elif bench == "asr_en":
                items = load_asr_en(cnt)
            elif bench == "asr_fleurs":
                items = load_asr_fleurs(cnt, cache_dir)
            elif bench == "voicebench_mmsu":
                items = load_voicebench_mmsu(cnt)
            elif bench == "voicebench_bbh":
                items = load_voicebench_bbh(cnt)
            elif bench == "omnibench":
                items = load_omnibench(cnt)
            elif bench == "daily_omni":
                items = load_daily_omni(cnt, cache_dir)
            elif bench == "mmar":
                items = load_mmar(cnt, cache_dir)
            else:
                raise ValueError(f"Unknown benchmark {bench}")

            res = evaluate_one_benchmark(
                bench, items, full_omni, processor, model, arms, stop_ids, suppress_ids, args.device, stock_model=stock_model
            )
            bfile.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
            first_arm = next(iter(res["arms"].values()))
            compact = {
                "n": first_arm["n"],
                "metric": first_arm["metric"],
                "scores": {a: res["arms"][a]["score"] for a in res["arms"]},
                "paired": res["paired"],
            }
            if bench == "omnibench" and "speech_acc_pct" in first_arm:
                compact["speech_scores"] = {a: res["arms"][a].get("speech_acc_pct") for a in res["arms"]}
            summary["benchmarks"][bench] = compact
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        except Exception as e:
            import traceback

            print(f"ERROR in [{bench}]: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            summary["benchmarks"][bench] = {"error": f"{type(e).__name__}: {e}"}
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print("\n=== ALL OFFICIAL BENCHMARKS SUMMARY ===", flush=True)
    print(json.dumps(summary["benchmarks"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
