#!/usr/bin/env python3
"""Batch-extract genuine 5-7 token Entity+Intent `<think>` keywords via Frozen Stock `LFM3-Omni-2B`.

Strict zero-leakage:
  - Uses ONLY generic, unrelated Chinese few-shot examples (ZERO overlap with E01-E10, H01-H03, TTS01-TTS05).
  - Runs left-padded batched greedy generation (`batch_size=32`, `max_new_tokens=16`, `enable_thinking=False`)
    over all 3,054 train + 66 val user utterances (~1.5-2 min on MPS bf16).
  - Enforces hard tokenizer cap `<= 8` tokens (targeting mean 5-7 tokens), strips polite fillers/punctuation,
    compares against the old V15 `Head-4+Tail-4` heuristic on 20 random samples, and saves to
    `artifacts/lfm3_duplex/stage1b_v15b_entity_think/entity_keywords.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from train_stage1b_interleaved import MODEL_DIR
from train_v14b_kl_joint import DEFAULT_BASE_DATASET, DEFAULT_V13_DATASET, DEFAULT_V14_DATASET, load_v14b_datasets
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype
from v15_short_think_keywords import extract_short_think_keywords, summarize_token_lengths

DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15b_entity_think"

# Generic, strictly zero-leakage few-shot system prompt for 5-7 token Entity+Intent compression
KW_SYSTEM_PROMPT = (
    "你是一个极简中文意图提取器。把用户的口语输入压缩成4到8个字的核心实体和提问意图关键词短语。"
    "严格规则：1.只输出关键词本身，不加解释、不加标点、不加序号；2.严禁保留「请问、你好、帮我看看、对了、刚才、最近、今天、其实、能不能」等客套铺垫词；"
    "3.长句或有转折时必须保留核心对象、关键限定条件和最终疑问点。"
)

# 6 generic few-shot examples (zero overlap with E01-E10, H01-H03, TTS01-TTS05)
KW_FEWSHOT_TURNS: List[Tuple[str, str]] = [
    ("帮我看看明天坐高铁去杭州东站，不要太早，十点以后出发的有吗？别看虹桥，只要上海南站。", "上海南站去杭州十点后高铁"),
    ("家里买的新鲜草莓放冰箱第二天就发霉了，到底怎么洗和保存？", "草莓清洗防霉保存"),
    ("对了，刚才你说的那个健身房，周末晚上他们几点关门？", "健身房周末关门时间"),
    ("羽绒服脏了能不能直接放洗衣机脱水？", "羽绒服机洗脱水"),
    ("今天带宝宝去社区医院打流感疫苗，有点低烧能打吗？", "宝宝低烧打流感疫苗"),
    ("是，觉得平时花钱还是要精打细算，这点和年轻时候完全不同。", "花钱精打细算观念不同"),
]

CLEAN_PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]《》<>·—\-…\n\r\*#`]+")
LEADING_GARBAGE_PREFIXES = (
    "关键词", "核心词", "意图", "摘要", "输出", "答案", "回答",
    "帮我看看", "请问", "你好", "对了", "刚才", "最近", "今天", "其实",
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def postprocess_entity_keyword(
    raw_gen: str,
    user_text: str,
    tokenizer: Any,
    *,
    min_tokens: int = 3,
    max_tokens: int = 8,
) -> Tuple[str, List[int], bool]:
    """Clean Stock-generated keyword phrase and enforce hard `<= max_tokens`; return `(kw, ids, used_fallback)`."""
    s = str(raw_gen or "").strip().splitlines()[0].strip() if str(raw_gen or "").strip() else ""
    s = s.replace("<think>", "").replace("</think>", "")
    s = CLEAN_PUNCT_RE.sub("", s)
    for pfx in LEADING_GARBAGE_PREFIXES:
        if s.startswith(pfx) and len(s) > len(pfx) + 2:
            s = s[len(pfx) :]

    # Require mostly Chinese (or matching user text) and sane length
    cjk_r = len(CJK_RE.findall(s)) / max(1, len(s))
    ids = tokenizer.encode(s, add_special_tokens=False) if s else []
    if len(ids) < min_tokens or cjk_r < 0.65:
        fb_txt, fb_ids = extract_short_think_keywords(user_text, tokenizer, min_tokens=4, max_tokens=max_tokens)
        return fb_txt, fb_ids, True

    if len(ids) > max_tokens:
        ids = ids[:max_tokens]
        s = tokenizer.decode(ids, skip_special_tokens=True).strip()
        ids = tokenizer.encode(s, add_special_tokens=False)[:max_tokens]
        s = tokenizer.decode(ids, skip_special_tokens=True).strip()
    return s, ids, False


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-extract 5-7 token Entity+Intent keywords via Frozen Stock LFM3-Omni-2B.")
    parser.add_argument("--v14-dataset-dir", type=Path, default=DEFAULT_V14_DATASET)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20270120)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_pools, raw_val, _, _, _ = load_v14b_datasets(
        args.v14_dataset_dir, args.v13_dataset_dir, args.base_dataset_dir, args.seed
    )

    # Collect all unique user_text strings that need <think> keywords (open_sqa + base_sqa + human_bridge + val_sqa)
    group_map: Dict[str, List[str]] = {
        "v14_open_sqa": [str(r["user_text"]) for r in raw_pools["v14_open_sqa"]],
        "base_sqa": [str(r["user_text"]) for r in raw_pools["base_sqa"]],
        "human_bridge": [str(r["user_text"]) for r in raw_pools["human_nothink_mixed_bridge"]],
        "val_sqa": [str(r["user_text"]) for r in raw_val if r["task"] == "speech_qa_nothink"],
    }
    unique_texts: List[str] = []
    seen = set()
    for grp in ("base_sqa", "v14_open_sqa", "human_bridge", "val_sqa"):
        for ut in group_map[grp]:
            if ut not in seen:
                seen.add(ut)
                unique_texts.append(ut)

    print(f"[V15b KW] Extracting Entity+Intent keywords for {len(unique_texts)} unique utterances...", flush=True)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, proc = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    tok = proc.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Build static few-shot prefix conversation
    fewshot_msgs: List[Dict[str, str]] = [{"role": "system", "content": KW_SYSTEM_PROMPT}]
    for fu, fa in KW_FEWSHOT_TURNS:
        fewshot_msgs.append({"role": "user", "content": fu})
        fewshot_msgs.append({"role": "assistant", "content": fa})

    kw_map: Dict[str, Dict[str, Any]] = {}
    fb_count = 0
    t_gen = time.perf_counter()

    for b0 in range(0, len(unique_texts), args.batch_size):
        batch_u = unique_texts[b0 : b0 + args.batch_size]
        prompts = [
            proc.apply_chat_template(
                fewshot_msgs + [{"role": "user", "content": u}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=False,
            )
            for u in batch_u
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        plen = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            out = full_omni.generate(**enc, max_new_tokens=16, generation_mode="text", do_sample=False)
        for i, u in enumerate(batch_u):
            sl = int(out.sequence_lengths[i]) if hasattr(out, "sequence_lengths") else int(out.sequences.shape[1])
            raw_g = tok.decode(out.sequences[i, plen:sl], skip_special_tokens=True)
            kw_txt, kw_ids, used_fb = postprocess_entity_keyword(raw_g, u, tok, min_tokens=3, max_tokens=args.max_tokens)
            if used_fb:
                fb_count += 1
            kw_map[u] = {"keyword": kw_txt, "token_ids": kw_ids, "num_tokens": len(kw_ids), "fallback": used_fb}

        done = min(b0 + args.batch_size, len(unique_texts))
        if done % (args.batch_size * 10) == 0 or done == len(unique_texts):
            el = time.perf_counter() - t_gen
            print(f"  [V15b KW] {done}/{len(unique_texts)} ({el:.1f}s, {done/max(el,1e-3):.1f} u/s, fb={fb_count})", flush=True)

    # Summarize lengths per group & prepare 20 random before/after comparison samples
    stats_by_group: Dict[str, Any] = {}
    for grp, ulist in group_map.items():
        stats_by_group[grp] = summarize_token_lengths([kw_map[u]["num_tokens"] for u in ulist])
    all_train_lens = [kw_map[u]["num_tokens"] for grp in ("v14_open_sqa", "base_sqa", "human_bridge") for u in group_map[grp]]
    stats_by_group["all_train_entity_think"] = summarize_token_lengths(all_train_lens)

    rng = random.Random(args.seed)
    sample_pool = (
        rng.sample(group_map["base_sqa"], min(10, len(group_map["base_sqa"])))
        + rng.sample(group_map["v14_open_sqa"], min(7, len(group_map["v14_open_sqa"])))
        + rng.sample(group_map["human_bridge"], min(3, len(group_map["human_bridge"])))
    )
    comparisons: List[Dict[str, Any]] = []
    print("\n=== 20 RANDOM BEFORE/AFTER KEYWORD COMPARISONS (Old Head+Tail vs New Stock Entity+Intent) ===", flush=True)
    for u in sample_pool:
        old_kw, old_ids = extract_short_think_keywords(u, tok, min_tokens=4, max_tokens=8)
        new_rec = kw_map[u]
        comp = {
            "user_text": u,
            "old_v15_head_tail": old_kw,
            "old_tokens": len(old_ids),
            "new_v15b_entity_intent": new_rec["keyword"],
            "new_tokens": new_rec["num_tokens"],
            "fallback": new_rec["fallback"],
        }
        comparisons.append(comp)
        print(f"  Q  : {u[:65]}")
        print(f"  OLD({len(old_ids)}t): {old_kw}  -->  NEW({new_rec['num_tokens']}t): {new_rec['keyword']}", flush=True)

    out_payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_unique": len(unique_texts),
        "fallback_count": fb_count,
        "fallback_pct": round(100.0 * fb_count / max(1, len(unique_texts)), 2),
        "token_stats": stats_by_group,
        "sample_comparisons_20": comparisons,
        "keywords": kw_map,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = args.out_dir / "entity_keywords.json"
    out_json.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[V15b KW Done] stats={json.dumps(stats_by_group['all_train_entity_think'], ensure_ascii=False)} fb={fb_count} elapsed={out_payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
