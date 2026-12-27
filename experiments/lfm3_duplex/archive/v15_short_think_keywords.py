#!/usr/bin/env python3
"""Deterministic 4-8 token Chinese core-keyword `<think>` constructor for V15 Route B.

Strips conversational fillers, polite prefixes, modal phrases, and trailing particles to keep
core entities + action/question intent, then enforces exact LFM3 tokenizer length `[4, 8]` tokens
(using Head-4 + Tail-4 preservation for long multi-clause / barge-in utterances so BOTH the main
topic and final pivot/question stay inside the 8-token budget!).
"""

from __future__ import annotations
import os

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Sequence, Tuple

# Multi-character conversational filler / polite / modal phrases to strip (ordered longest-first)
FILLER_PHRASES: Tuple[str, ...] = (
    "我想问一下", "请问一下", "帮我看看", "帮我查查", "帮我查一下", "你能告诉我", "你可以告诉我",
    "我想了解一下", "我想知道", "麻烦问一下", "请问你们", "请问您", "请问", "你好", "您好",
    "能不能直接", "可不可以直接", "是不是可以", "有没有什么", "有什么顺手的", "有什么办法",
    "有什么好的", "有什么推荐", "有什么区别", "有什么作用", "有什么影响", "有什么需要注意",
    "怎么回事", "怎么样", "怎么办", "为什么", "能不能", "可不可以", "是不是", "有没有",
    "可以吗", "行不行", "好不好", "管不管用", "够不够", "对不对", "正常吗", "合适吗",
    "尽量别太早", "我就问", "对了", "刚才", "其实", "就是说", "就是", "那个", "这个",
    "稍微有点", "有点儿", "一点儿", "那会儿", "的时候", "的话", "一下", "一点", "一些",
    "直接", "稍微", "特别", "非常", "比较", "真的", "确实", "一般", "通常", "大概", "可能",
    "最近", "今天", "刚才", "现在", "平时", "日常", "如果", "要是", "但是", "不过", "而且",
    "或者", "还是", "以及", "还有", "另外", "然后", "接着", "最后", "其实", "感觉", "觉得",
    "听说", "照着", "网上", "配方", "这块儿", "这边儿", "那边儿", "老是", "总是", "一直",
    "我要", "我家", "咱们", "我们", "你们", "他们", "自己", "别人", "大家",
)

PUNCT_RE = re.compile(r"(<[^>]+>|[，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]《》<>·—\-…\s]+)")
SINGLE_STOP_RE = re.compile(r"[的了呢啊吧吗呀嘛呗哦嗯唉哎哟哈就都还也很挺太在给把被和跟与或却再又才并]")


def extract_short_think_keywords(
    user_text: str,
    tokenizer: Any,
    *,
    min_tokens: int = 4,
    max_tokens: int = 8,
) -> Tuple[str, List[int]]:
    """Return `(keyword_text, token_ids)` strictly bounded to `[min_tokens, max_tokens]` when possible."""
    raw = str(user_text or "").strip()
    if not raw:
        ids = tokenizer.encode("中文问答", add_special_tokens=False)[:max_tokens]
        return tokenizer.decode(ids, skip_special_tokens=True), ids

    # Step 1: Remove punctuation -> clause list
    clauses = [c.strip() for c in PUNCT_RE.split(raw) if c.strip()]
    cleaned_clauses: List[str] = []
    for cl in clauses:
        s = cl
        for ph in FILLER_PHRASES:
            s = s.replace(ph, "")
        s = SINGLE_STOP_RE.sub("", s).strip()
        if s:
            cleaned_clauses.append(s)

    compact = "".join(cleaned_clauses)
    ids = tokenizer.encode(compact, add_special_tokens=False)

    # Step 2: If heavy stripping dropped below min_tokens, fall back to light stripping (multi-char fillers only)
    if len(ids) < min_tokens:
        light = PUNCT_RE.sub("", raw)
        for ph in FILLER_PHRASES:
            cand = light.replace(ph, "")
            if len(tokenizer.encode(cand, add_special_tokens=False)) >= min_tokens:
                light = cand
        ids = tokenizer.encode(light, add_special_tokens=False)

    # Step 3: If STILL < min_tokens (ultra-short raw utterance like "好的"), use punctuation-free raw text
    if len(ids) < min_tokens:
        ids = tokenizer.encode(PUNCT_RE.sub("", raw) or raw, add_special_tokens=False)

    # Step 4: Hard upper bound `max_tokens` (and trim >7 to 7 when >=12 to keep mean in 5-7 token sweet spot!)
    if len(ids) > max_tokens:
        eff_cap = max_tokens - 1 if (max_tokens >= 8 and len(ids) <= 13) else max_tokens
        head_n = eff_cap // 2
        tail_n = eff_cap - head_n
        ids = ids[:head_n] + ids[-tail_n:]

    kw_text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    # Re-encode once to guarantee exact token count <= max_tokens
    ids_final = tokenizer.encode(kw_text, add_special_tokens=False)
    if len(ids_final) > max_tokens:
        ids_final = ids_final[:max_tokens]
        kw_text = tokenizer.decode(ids_final, skip_special_tokens=True).strip()
    return kw_text, ids_final


def summarize_token_lengths(lengths: Sequence[int]) -> Dict[str, Any]:
    if not lengths:
        return {"count": 0}
    s = sorted(int(x) for x in lengths)
    n = len(s)
    return {
        "count": n,
        "min": s[0],
        "p25": s[int(0.25 * (n - 1))],
        "median": s[n // 2],
        "mean": round(sum(s) / n, 2),
        "p95": s[int(0.95 * (n - 1))],
        "max": s[-1],
        "pct_in_4_8": round(100.0 * sum(1 for x in s if 4 <= x <= 8) / n, 2),
    }


if __name__ == "__main__":
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")), trust_remote_code=True)
    tok = proc.tokenizer

    repo = Path(__file__).resolve().parents[2]
    open_rows = [json.loads(l) for l in (repo / "artifacts/lfm3_duplex/stage1b_v14_route_a/dataset/v14_open_train.jsonl").read_text().splitlines() if l.strip()]
    base_rows = [json.loads(l) for l in (repo / "artifacts/lfm3_duplex/stage1b_scaled_v11/dataset/train.jsonl").read_text().splitlines() if l.strip()]
    base_sqa = [r for r in base_rows if r["task"] == "speech_qa_interleaved"]
    hum_rows = [json.loads(l) for l in (repo / "artifacts/lfm3_duplex/stage1b_v13_devnas_scale/dataset/human_disjoint.jsonl").read_text().splitlines() if l.strip()]

    for name, rows in [("v14_open_train", open_rows), ("base_sqa", base_sqa), ("human_disjoint", hum_rows)]:
        lens = []
        samples = []
        for i, r in enumerate(rows):
            kw, ids = extract_short_think_keywords(r["user_text"], tok)
            lens.append(len(ids))
            if i < 5:
                samples.append((r["user_text"], kw, len(ids)))
        print(f"=== {name} === {summarize_token_lengths(lens)}")
        for u, kw, l in samples:
            print(f"  [{l}t] {u[:45]} -> <think>{kw}</think>")
