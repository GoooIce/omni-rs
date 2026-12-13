"""Build v3 Verified Long-Chain On-Policy RFT + Local Multimodal Strong-Teacher Distillation Pools.

Fixes the off-policy terse-answer exposure-bias bottleneck identified in Stage-1b v1 & v2:
  1. Phase A (On-Policy `U_R1` Filtering + Parallel Best-of-K Rejection Sampling):
     - Runs frozen Stage-1a `U_R1` greedily on strictly disjoint `train` splits across
       Text (`GSM8K`, `MetaMathQA`, `ARC-Challenge`), Vision (`ChartQA`, `A-OKVQA`, `ScienceQA`),
       and Audio (`ClothoAQA val_filtered`, `FLEURS train` MCQ).
     - Greedy `U_R1`-right items go into `ret_text_extra` / `ret_mm_extra` (On-Policy retention).
     - Greedy `U_R1`-wrong items run parallel batched nucleus sampling (`B=K`, `T=0.7, top_p=0.9`)
       directly from `U_R1`, retaining strictly answer-verified natural long-chain traces in
       `LFM3-Omni-2B`'s own voice and length distribution.
  2. Phase B (Local Multimodal Strong Teacher `Gemma-4-12B-it + mmproj` via `llama-server`):
     - Releases MPS PyTorch memory, starts `llama-server` (`--reasoning-budget 0 -np 4`), and
       generates clean non-thinking step-by-step solutions ONLY for remaining `U_R1` hard misses
       that 0/K On-Policy rollouts solved.
     - Strictly verifies every teacher answer against ground truth; discards unverified or
       malformed outputs.

Zero eval leakage: uses ONLY `train` (and `ClothoAQA val_filtered`) splits strictly disjoint from
all benchmarks in `eval_official_benchmarks.py`.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import glob
import io
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official_benchmarks import audio_to_16k_mono, extract_mcq_letter
from gate2_gsm8k import extract_gsm8k_pred, split_gsm8k_cot
from loop_lfm3 import load_lfm3_omni_full
from train_omni_loop import _eos_ids_from_omni, _suppress_ids_from_omni
from train_omni_loop_v2 import encode_conv_embeds
from u_lfm3 import ULfm3Model, UMoltConfig, UMoltRuntimeOptions


# ---------------------------------------------------------------------------
# Strict answer verifiers (no noisy / unverified labels allowed into pool)
# ---------------------------------------------------------------------------


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _is_degenerate_trace(text: str, min_chars: int = 40, max_chars: int = 1600) -> bool:
    t = text.strip()
    if len(t) < min_chars or len(t) > max_chars:
        return True
    low = t.lower()
    if "<think>" in low or "</think>" in low or "<|thought|>" in low:
        return True
    # Reject severe line/ngram repetition loops
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) >= 6 and len(set(lines)) <= max(2, len(lines) // 3):
        return True
    words = t.split()
    if len(words) >= 30:
        grams = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
        if len(set(grams)) < len(grams) * 0.55:
            return True
    return False


def _norm_num_str(s: str) -> Optional[float]:
    cleaned = s.strip().replace(",", "").replace("$", "").replace("£", "").replace("€", "").strip()
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    try:
        v = float(cleaned)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def verify_chartqa_answer(output: str, gold: str) -> bool:
    gold_s = str(gold).strip()
    if not gold_s or not output.strip():
        return False
    # Extract after `Answer:` or `####` or last line
    cand = output.strip()
    m = re.findall(r"(?:Answer|Final Answer)\s*:\s*([^\n]+)", cand, flags=re.IGNORECASE)
    if m:
        pred = m[-1].strip().strip("*`.").strip()
    else:
        m2 = re.findall(r"####\s*([^\n]+)", cand)
        pred = m2[-1].strip().strip("*`.").strip() if m2 else cand.splitlines()[-1].strip().strip("*`.").strip()

    if pred.lower() == gold_s.lower():
        return True
    # Strip trailing unit word if gold is pure number
    g_num = _norm_num_str(gold_s)
    if g_num is not None:
        p_num = _norm_num_str(pred)
        if p_num is None:
            nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?", pred)
            p_num = _norm_num_str(nums[-1]) if nums else None
        if p_num is not None:
            tol = max(1e-3, abs(g_num) * 0.02)
            if abs(p_num - g_num) <= tol:
                return True
            # Handle percentage vs decimal (e.g. 0.45 vs 45%)
            if abs(p_num * 100.0 - g_num) <= tol or abs(p_num - g_num * 100.0) <= max(1e-3, abs(g_num * 100.0) * 0.02):
                return True
    return False


def verify_short_qa_answer(output: str, gold: str) -> bool:
    gold_l = _clean_text(gold).lower().strip(".")
    if not gold_l:
        return False
    m = re.findall(r"(?:Answer|Final Answer)\s*:\s*([^\n]+)", output, flags=re.IGNORECASE)
    tail = _clean_text(m[-1] if m else output.splitlines()[-1]).lower().strip("*`. ")
    if tail == gold_l:
        return True
    if gold_l in ("yes", "no"):
        first = re.split(r"[\s,.;:!?]+", tail)[0] if tail else ""
        return first == gold_l
    return bool(re.search(rf"\b{re.escape(gold_l)}\b", tail))


def _pick_best_verified_rollout(
    candidates: Sequence[str],
    verify_fn,
    *,
    min_chars: int = 45,
    target_chars: int = 420,
) -> Optional[str]:
    good = [c.strip() for c in candidates if (not _is_degenerate_trace(c, min_chars=min_chars)) and verify_fn(c)]
    if not good:
        return None
    # Prefer a natural medium-length trace close to LFM3's own CoT verbosity
    good.sort(key=lambda s: abs(len(s) - target_chars))
    return good[0]


# ---------------------------------------------------------------------------
# Phase A: On-Policy U_R1 Filtering + Parallel Best-of-K Rejection Sampling
# ---------------------------------------------------------------------------


@torch.no_grad()
def _u_r1_greedy(
    model: ULfm3Model,
    tokenizer,
    prompt_embeds: torch.Tensor,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    rt_r1: UMoltRuntimeOptions,
    max_new_tokens: int,
) -> str:
    ids = model.generate_greedy(
        prompt_embeds=prompt_embeds,
        max_new_tokens=max_new_tokens,
        stop_token_ids=stop_ids,
        suppress_token_ids=suppress_ids,
        runtime=rt_r1,
    )
    return tokenizer.decode([t for t in ids if t not in stop_ids], skip_special_tokens=True).strip()


@torch.no_grad()
def _u_r1_rft_batch(
    model: ULfm3Model,
    tokenizer,
    prompt_embeds: torch.Tensor,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    rt_r1: UMoltRuntimeOptions,
    *,
    num_samples: int,
    max_new_tokens: int,
    temperature: float = 0.72,
    top_p: float = 0.92,
) -> List[str]:
    seqs = model.generate_sampled_batch(
        prompt_embeds=prompt_embeds,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        stop_token_ids=stop_ids,
        suppress_token_ids=suppress_ids,
        runtime=rt_r1,
        temperature=temperature,
        top_p=top_p,
    )
    return [tokenizer.decode([t for t in s if t not in stop_ids], skip_special_tokens=True).strip() for s in seqs]


def build_text_rft_part(
    full_omni,
    processor,
    model: ULfm3Model,
    rt_r1: UMoltRuntimeOptions,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    n_gsm8k: int,
    n_metamath: int,
    n_arc: int,
    rft_k: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return `(text_sup_rft, ret_text_extra, hard_misses_text)`."""
    import datasets

    rng = random.Random(seed)
    tokenizer = processor.tokenizer
    sup_items: List[Dict[str, Any]] = []
    ret_extra: List[Dict[str, Any]] = []
    misses: List[Dict[str, Any]] = []

    # 1. GSM8K train (disjoint from test)
    ds_gsm = datasets.load_dataset("openai/gsm8k", "main", split="train")
    idx_gsm = list(range(len(ds_gsm)))
    rng.shuffle(idx_gsm)
    t0 = time.time()
    n_right = n_rft = n_miss = 0
    for j, idx in enumerate(idx_gsm[:n_gsm8k]):
        r = ds_gsm[idx]
        q = r["question"].strip()
        _, gold = split_gsm8k_cot(r["answer"])
        user_txt = f"{q}\n\nSolve step by step and end your final answer with `#### <number>`."
        conv = [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": user_txt}]
        embs, _ = encode_conv_embeds(full_omni, processor, conv)
        g_out = _u_r1_greedy(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, max_new_tokens=260)
        if extract_gsm8k_pred(g_out) == gold and len(g_out) >= 40:
            n_right += 1
            ret_extra.append({"source": "gsm8k_u_r1_right", "prompt_embeds": embs, "response": g_out, "enforce_eos_guard": True})
        else:
            cands = _u_r1_rft_batch(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, num_samples=rft_k, max_new_tokens=260)
            best = _pick_best_verified_rollout(cands, lambda s: extract_gsm8k_pred(s) == gold, min_chars=55, target_chars=480)
            if best is not None:
                n_rft += 1
                sup_items.append({"source": "gsm8k_rft_onpolicy", "prompt_embeds": embs, "answer": best})
            else:
                n_miss += 1
                misses.append(
                    {
                        "id": f"gsm8k_{idx}",
                        "mod": "text_cot",
                        "kind": "gsm8k",
                        "prompt_text": user_txt,
                        "gold": gold,
                        "prompt_embeds": embs,
                    }
                )
        if (j + 1) % 50 == 0 or (j + 1) == n_gsm8k:
            print(
                f"[v3-text] GSM8K {j+1}/{n_gsm8k}: right={n_right} rft={n_rft} miss={n_miss} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # 2. MetaMathQA train (numeric answer filtered)
    if n_metamath > 0:
        ds_mm = datasets.load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
        t1 = time.time()
        seen_mm = mm_right = mm_rft = mm_miss = 0
        for idx_m, r in enumerate(ds_mm):
            if seen_mm >= n_metamath:
                break
            q = str(r.get("query", "")).strip()
            resp = str(r.get("response", "")).strip()
            m_ans = re.search(r"The answer is:\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)", resp)
            if not m_ans or len(q) < 25 or len(q) > 650:
                continue
            gold = m_ans.group(1).replace(",", "")
            if not gold:
                continue
            user_txt = f"{q}\n\nSolve step by step and end your final answer with `#### <number>`."
            conv = [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": user_txt}]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            if embs.shape[1] > 420:
                continue
            seen_mm += 1
            g_out = _u_r1_greedy(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, max_new_tokens=260)
            if extract_gsm8k_pred(g_out) == gold and len(g_out) >= 40:
                mm_right += 1
                ret_extra.append({"source": "metamath_u_r1_right", "prompt_embeds": embs, "response": g_out, "enforce_eos_guard": True})
            else:
                cands = _u_r1_rft_batch(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, num_samples=rft_k, max_new_tokens=260)
                best = _pick_best_verified_rollout(cands, lambda s: extract_gsm8k_pred(s) == gold, min_chars=55, target_chars=480)
                if best is not None:
                    mm_rft += 1
                    sup_items.append({"source": "metamath_rft_onpolicy", "prompt_embeds": embs, "answer": best})
                else:
                    mm_miss += 1
                    misses.append(
                        {
                            "id": f"metamath_{idx_m}",
                            "mod": "text_cot",
                            "kind": "gsm8k",
                            "prompt_text": user_txt,
                            "gold": gold,
                            "prompt_embeds": embs,
                        }
                    )
            if seen_mm % 40 == 0 or seen_mm == n_metamath:
                print(
                    f"[v3-text] MetaMath {seen_mm}/{n_metamath}: right={mm_right} rft={mm_rft} miss={mm_miss} ({time.time()-t1:.1f}s)",
                    flush=True,
                )

    # 3. ARC-Challenge train (step-by-step MCQ reasoning)
    if n_arc > 0:
        ds_arc = datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
        arc_idx = list(range(len(ds_arc)))
        rng.shuffle(arc_idx)
        t2 = time.time()
        arc_seen = arc_right = arc_rft = arc_miss = 0
        for idx in arc_idx:
            if arc_seen >= n_arc:
                break
            r = ds_arc[idx]
            ch = r.get("choices") or {}
            texts = list(ch.get("text") or [])
            labels = [str(x).strip().upper() for x in (ch.get("label") or [])]
            gold_raw = str(r.get("answerKey", "")).strip().upper()
            if len(texts) < 4 or gold_raw not in labels:
                continue
            letters = [chr(ord("A") + j) for j in range(len(texts))]
            gold_letter = letters[labels.index(gold_raw)]
            opt_lines = "\n".join(f"{letters[j]}. {texts[j]}" for j in range(len(texts)))
            user_txt = (
                f"{str(r['question']).strip()}\n\n{opt_lines}\n\n"
                "Explain the reasoning step by step, then end with `Answer: <letter>`."
            )
            conv = [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": user_txt}]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            arc_seen += 1
            g_out = _u_r1_greedy(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, max_new_tokens=180)
            if g_out and extract_mcq_letter(g_out, letters, texts) == gold_letter and len(g_out) >= 35:
                arc_right += 1
                ret_extra.append({"source": "arc_u_r1_right", "prompt_embeds": embs, "response": g_out, "enforce_eos_guard": True})
            else:
                cands = _u_r1_rft_batch(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, num_samples=rft_k, max_new_tokens=180)
                best = _pick_best_verified_rollout(
                    cands,
                    lambda s, _lt=letters, _tx=texts, _g=gold_letter: extract_mcq_letter(s, _lt, _tx) == _g,
                    min_chars=45,
                    target_chars=340,
                )
                if best is not None:
                    arc_rft += 1
                    sup_items.append({"source": "arc_rft_onpolicy", "prompt_embeds": embs, "answer": best})
                else:
                    arc_miss += 1
                    misses.append(
                        {
                            "id": f"arc_{idx}",
                            "mod": "text_cot",
                            "kind": "mcq",
                            "prompt_text": user_txt,
                            "gold": gold_letter,
                            "letters": letters,
                            "choices": texts,
                            "prompt_embeds": embs,
                        }
                    )
            if arc_seen % 50 == 0 or arc_seen == n_arc:
                print(
                    f"[v3-text] ARC {arc_seen}/{n_arc}: right={arc_right} rft={arc_rft} miss={arc_miss} ({time.time()-t2:.1f}s)",
                    flush=True,
                )

    return sup_items, ret_extra, misses


def build_vision_rft_part(
    full_omni,
    processor,
    model: ULfm3Model,
    rt_r1: UMoltRuntimeOptions,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    miss_img_dir: Path,
    n_chartqa: int,
    n_aokvqa: int,
    n_sqa: int,
    rft_k: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return `(vision_sup_rft, ret_mm_extra, hard_misses_vision)`."""
    import datasets

    miss_img_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = processor.tokenizer
    sup_items: List[Dict[str, Any]] = []
    ret_extra: List[Dict[str, Any]] = []
    misses: List[Dict[str, Any]] = []
    sys_img = "Answer questions about the provided image. Base every answer only on what can be seen."

    def prep_img(im):
        rgb = im.convert("RGB")
        if max(rgb.size) > 768:
            rgb.thumbnail((768, 768))
        return rgb

    # 1. ChartQA train (visual math & charts -> MathVista)
    if n_chartqa > 0:
        ds_cqa = datasets.load_dataset("HuggingFaceM4/ChartQA", split="train", streaming=True)
        t0 = time.time()
        c_seen = c_right = c_rft = c_miss = 0
        for idx_c, r in enumerate(ds_cqa):
            if c_seen >= n_chartqa:
                break
            labels = r.get("label")
            gold = str(labels[0] if isinstance(labels, list) and labels else labels or "").strip()
            query = str(r.get("query", "")).strip()
            if not gold or not query or r.get("image") is None:
                continue
            im_rgb = prep_img(r["image"])
            user_txt = f"{query}\nSolve step by step based on the image, then end with `Answer: <value>`."
            conv = [
                {"role": "system", "content": sys_img},
                {"role": "user", "content": [{"type": "image", "image": im_rgb}, {"type": "text", "text": user_txt}]},
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            c_seen += 1
            g_out = _u_r1_greedy(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, max_new_tokens=180)
            if verify_chartqa_answer(g_out, gold) and len(g_out) >= 30:
                c_right += 1
                ret_extra.append({"source": "chartqa_u_r1_right", "prompt_embeds": embs, "response": g_out, "enforce_eos_guard": True})
            else:
                cands = _u_r1_rft_batch(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, num_samples=rft_k, max_new_tokens=180)
                best = _pick_best_verified_rollout(
                    cands, lambda s, _g=gold: verify_chartqa_answer(s, _g), min_chars=40, target_chars=320
                )
                if best is not None:
                    c_rft += 1
                    sup_items.append({"source": "chartqa_rft_onpolicy", "prompt_embeds": embs, "answer": best})
                else:
                    c_miss += 1
                    img_path = miss_img_dir / f"chartqa_{idx_c}.jpg"
                    im_rgb.save(img_path, format="JPEG", quality=88)
                    misses.append(
                        {
                            "id": f"chartqa_{idx_c}",
                            "mod": "vision_sup",
                            "kind": "chartqa",
                            "prompt_text": user_txt,
                            "gold": gold,
                            "image_path": str(img_path),
                            "prompt_embeds": embs,
                        }
                    )
            if c_seen % 40 == 0 or c_seen == n_chartqa:
                print(
                    f"[v3-vis] ChartQA {c_seen}/{n_chartqa}: right={c_right} rft={c_rft} miss={c_miss} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    # 2. A-OKVQA train (multimodal reasoning MCQ -> MMStar)
    if n_aokvqa > 0:
        ds_aok = datasets.load_dataset("HuggingFaceM4/A-OKVQA", split="train", streaming=True)
        t1 = time.time()
        a_seen = a_right = a_rft = a_miss = 0
        for idx_a, r in enumerate(ds_aok):
            if a_seen >= n_aokvqa:
                break
            if r.get("image") is None:
                continue
            choices = list(r["choices"])
            letters = [chr(ord("A") + i) for i in range(len(choices))]
            gold_letter = letters[int(r["correct_choice_idx"])]
            opt_lines = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(len(choices)))
            im_rgb = prep_img(r["image"])
            user_txt = (
                f"{str(r['question']).strip()}\n{opt_lines}\n"
                "Reason step by step based on the image, then end with `Answer: <letter>`."
            )
            conv = [
                {"role": "system", "content": sys_img},
                {"role": "user", "content": [{"type": "image", "image": im_rgb}, {"type": "text", "text": user_txt}]},
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            a_seen += 1
            g_out = _u_r1_greedy(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, max_new_tokens=160)
            if g_out and extract_mcq_letter(g_out, letters, choices) == gold_letter and len(g_out) >= 30:
                a_right += 1
                ret_extra.append({"source": "aokvqa_u_r1_right", "prompt_embeds": embs, "response": g_out, "enforce_eos_guard": True})
            else:
                cands = _u_r1_rft_batch(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, num_samples=rft_k, max_new_tokens=160)
                best = _pick_best_verified_rollout(
                    cands,
                    lambda s, _lt=letters, _ch=choices, _g=gold_letter: extract_mcq_letter(s, _lt, _ch) == _g,
                    min_chars=40,
                    target_chars=280,
                )
                if best is not None:
                    a_rft += 1
                    sup_items.append({"source": "aokvqa_rft_onpolicy", "prompt_embeds": embs, "answer": best})
                else:
                    a_miss += 1
                    img_path = miss_img_dir / f"aokvqa_{idx_a}.jpg"
                    im_rgb.save(img_path, format="JPEG", quality=88)
                    misses.append(
                        {
                            "id": f"aokvqa_{idx_a}",
                            "mod": "vision_sup",
                            "kind": "mcq",
                            "prompt_text": user_txt,
                            "gold": gold_letter,
                            "letters": letters,
                            "choices": choices,
                            "image_path": str(img_path),
                            "prompt_embeds": embs,
                        }
                    )
            if a_seen % 40 == 0 or a_seen == n_aokvqa:
                print(
                    f"[v3-vis] A-OKVQA {a_seen}/{n_aokvqa}: right={a_right} rft={a_rft} miss={a_miss} ({time.time()-t1:.1f}s)",
                    flush=True,
                )

    # 3. ScienceQA train (embedded PIL images, step-by-step visual reasoning)
    if n_sqa > 0:
        ds_sqa = datasets.load_dataset("derek-thomas/ScienceQA", split="train", streaming=True)
        t2 = time.time()
        s_seen = s_right = s_rft = s_miss = 0
        for idx_s, r in enumerate(ds_sqa):
            if s_seen >= n_sqa:
                break
            if r.get("image") is None:
                continue
            choices = list(r["choices"])
            letters = [chr(ord("A") + i) for i in range(len(choices))]
            gold_letter = letters[int(r["answer"])]
            opt_lines = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(len(choices)))
            hint = str(r.get("hint", "")).strip()
            q_body = f"{hint}\n{str(r['question']).strip()}" if hint else str(r["question"]).strip()
            im_rgb = prep_img(r["image"])
            user_txt = (
                f"{q_body}\n{opt_lines}\n"
                "Reason step by step based on the image, then end with `Answer: <letter>`."
            )
            conv = [
                {"role": "system", "content": sys_img},
                {"role": "user", "content": [{"type": "image", "image": im_rgb}, {"type": "text", "text": user_txt}]},
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            s_seen += 1
            g_out = _u_r1_greedy(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, max_new_tokens=160)
            if g_out and extract_mcq_letter(g_out, letters, choices) == gold_letter and len(g_out) >= 30:
                s_right += 1
                ret_extra.append({"source": "sqa_u_r1_right", "prompt_embeds": embs, "response": g_out, "enforce_eos_guard": True})
            else:
                cands = _u_r1_rft_batch(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, num_samples=rft_k, max_new_tokens=160)
                best = _pick_best_verified_rollout(
                    cands,
                    lambda s, _lt=letters, _ch=choices, _g=gold_letter: extract_mcq_letter(s, _lt, _ch) == _g,
                    min_chars=40,
                    target_chars=300,
                )
                if best is not None:
                    s_rft += 1
                    sup_items.append({"source": "sqa_rft_onpolicy", "prompt_embeds": embs, "answer": best})
                else:
                    s_miss += 1
                    img_path = miss_img_dir / f"sqa_{idx_s}.jpg"
                    im_rgb.save(img_path, format="JPEG", quality=88)
                    misses.append(
                        {
                            "id": f"sqa_{idx_s}",
                            "mod": "vision_sup",
                            "kind": "mcq",
                            "prompt_text": user_txt,
                            "gold": gold_letter,
                            "letters": letters,
                            "choices": choices,
                            "image_path": str(img_path),
                            "prompt_embeds": embs,
                        }
                    )
            if s_seen % 40 == 0 or s_seen == n_sqa:
                print(
                    f"[v3-vis] ScienceQA {s_seen}/{n_sqa}: right={s_right} rft={s_rft} miss={s_miss} ({time.time()-t2:.1f}s)",
                    flush=True,
                )

    return sup_items, ret_extra, misses


def build_audio_rft_part(
    full_omni,
    processor,
    model: ULfm3Model,
    rt_r1: UMoltRuntimeOptions,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    n_clotho: int,
    n_fleurs_mcq: int,
    rft_k: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return `(audio_sup_rft, ret_mm_extra)` using pure On-Policy `U_R1` RFT (no boilerplate)."""
    import datasets
    import numpy as np

    rng = random.Random(seed)
    tokenizer = processor.tokenizer
    sup_items: List[Dict[str, Any]] = []
    ret_extra: List[Dict[str, Any]] = []

    # 1. ClothoAQA `val_filtered` (strictly disjoint from eval benchmarks)
    if n_clotho > 0:
        t0 = time.time()
        try:
            ds_ca = datasets.load_dataset("lmms-lab-audio/ClothoAQA", split="val_filtered")
            idxs = list(range(len(ds_ca)))
            rng.shuffle(idxs)
            c_seen = c_right = c_rft = 0
            for idx in idxs:
                if c_seen >= n_clotho:
                    break
                r = ds_ca[idx]
                aud = r.get("audio")
                q = str(r.get("QuestionText") or r.get("question") or "").strip()
                ans = str(r.get("answer") or "").strip()
                if aud is None or not q or not ans:
                    continue
                arr = np.asarray(aud["array"], dtype=np.float32)
                sr = int(aud["sampling_rate"])
                if sr != 16000:
                    import librosa
                    arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
                if len(arr) < 4000 or len(arr) > 16000 * 25:
                    continue
                user_txt = f"{q}\nExplain briefly based on the audio, then end with `Answer: <answer>`."
                conv = [
                    {"role": "system", "content": "Listen carefully to the audio and answer the question accurately."},
                    {"role": "user", "content": [{"type": "audio", "audio": arr}, {"type": "text", "text": user_txt}]},
                ]
                embs, _ = encode_conv_embeds(full_omni, processor, conv)
                c_seen += 1
                g_out = _u_r1_greedy(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, max_new_tokens=96)
                if verify_short_qa_answer(g_out, ans) and len(g_out) >= 20:
                    c_right += 1
                    ret_extra.append({"source": "clothoaqa_u_r1_right", "prompt_embeds": embs, "response": g_out, "enforce_eos_guard": True})
                else:
                    cands = _u_r1_rft_batch(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, num_samples=rft_k, max_new_tokens=96)
                    best = _pick_best_verified_rollout(
                        cands, lambda s, _a=ans: verify_short_qa_answer(s, _a), min_chars=25, target_chars=160
                    )
                    if best is not None:
                        c_rft += 1
                        sup_items.append({"source": "clothoaqa_rft_onpolicy", "prompt_embeds": embs, "answer": best})
                if c_seen % 40 == 0 or c_seen == n_clotho:
                    print(f"[v3-aud] ClothoAQA {c_seen}/{n_clotho}: right={c_right} rft={c_rft} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as exc:
            print(f"[v3-aud] ClothoAQA skipped ({exc})", flush=True)

    # 2. Local FLEURS train 4-way content MCQ (pure On-Policy RFT in LFM3's natural voice)
    fleurs_root = Path("artifacts/looplfm3/v2_cache/fleurs_train")
    if n_fleurs_mcq > 0 and fleurs_root.is_dir():
        t1 = time.time()
        f_seen = f_right = f_rft = 0
        per_lang = max(1, n_fleurs_mcq // 3)
        for lang_code in ("en_us", "cmn_hans_cn", "ja_jp"):
            sub = fleurs_root / lang_code
            tsv = sub / "train.tsv"
            if not tsv.is_file():
                continue
            rows = []
            for ln in tsv.read_text().splitlines():
                parts = ln.split("\t")
                if len(parts) >= 3:
                    wp = sub / parts[1]
                    txt = parts[2].strip()
                    if wp.is_file() and 15 <= len(txt) <= 180:
                        rows.append((wp, txt))
            if len(rows) < 8:
                continue
            rng.shuffle(rows)
            all_txts = [t for _, t in rows]
            for wp, gold_txt in rows[:per_lang]:
                dists = rng.sample([t for t in all_txts if t != gold_txt], 3)
                opts = [gold_txt] + dists
                order = [0, 1, 2, 3]
                rng.shuffle(order)
                letters = ["A", "B", "C", "D"]
                gold_letter = letters[order.index(0)]
                opt_lines = "\n".join(f"{letters[j]}. {opts[order[j]]}" for j in range(4))
                wav = audio_to_16k_mono(wp)
                user_txt = f"Which statement best matches what is spoken in the audio?\n{opt_lines}\nExplain briefly and end with `Answer: <letter>`."
                conv = [
                    {"role": "system", "content": "Listen carefully to the audio and answer the question accurately."},
                    {"role": "user", "content": [{"type": "audio", "audio": wav}, {"type": "text", "text": user_txt}]},
                ]
                embs, _ = encode_conv_embeds(full_omni, processor, conv)
                f_seen += 1
                g_out = _u_r1_greedy(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, max_new_tokens=96)
                if g_out and extract_mcq_letter(g_out, letters, [opts[order[j]] for j in range(4)]) == gold_letter and len(g_out) >= 20:
                    f_right += 1
                    ret_extra.append({"source": f"fleurs_mcq_r1_{lang_code}", "prompt_embeds": embs, "response": g_out, "enforce_eos_guard": True})
                else:
                    cands = _u_r1_rft_batch(model, tokenizer, embs, stop_ids, suppress_ids, rt_r1, num_samples=rft_k, max_new_tokens=96)
                    ordered_opts = [opts[order[j]] for j in range(4)]
                    best = _pick_best_verified_rollout(
                        cands,
                        lambda s, _lt=letters, _op=ordered_opts, _g=gold_letter: extract_mcq_letter(s, _lt, _op) == _g,
                        min_chars=25,
                        target_chars=160,
                    )
                    if best is not None:
                        f_rft += 1
                        sup_items.append({"source": f"fleurs_mcq_rft_{lang_code}", "prompt_embeds": embs, "answer": best})
        print(f"[v3-aud] FLEURS MCQ {f_seen}: right={f_right} rft={f_rft} ({time.time()-t1:.1f}s)", flush=True)

    return sup_items, ret_extra


# ---------------------------------------------------------------------------
# Phase B: Local Strong Multimodal Teacher (Gemma-4-12B-it via llama-server)
# ---------------------------------------------------------------------------


def _find_gemma4_gguf() -> Tuple[str, str]:
    base = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-12B-it-qat-q4_0-gguf/snapshots"
    ggufs = sorted(glob.glob(str(base / "*/gemma-4-12b-it-qat-q4_0.gguf")))
    mmprojs = sorted(glob.glob(str(base / "*/mmproj-gemma-4-12b-it-qat-q4_0.gguf")))
    if not ggufs or not mmprojs:
        raise FileNotFoundError(f"Gemma-4-12B-it GGUF/mmproj not found under {base}")
    return ggufs[0], mmprojs[0]


def _query_teacher_one(port: int, miss: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    sys_msg = (
        "You are an accurate problem solver. Give a clear, concise step-by-step solution "
        "(3-6 short steps, ~60-180 words) in plain text without thinking tags, and end strictly "
        "in the requested final answer format."
    )
    if miss.get("image_path"):
        b64 = base64.b64encode(Path(miss["image_path"]).read_bytes()).decode("ascii")
        user_content: Any = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": miss["prompt_text"]},
        ]
    else:
        user_content = miss["prompt_text"]

    body = json.dumps(
        {
            "model": "gemma4-teacher",
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_content}],
            "max_tokens": 260,
            "temperature": 0.25,
            "top_p": 0.9,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.loads(r.read().decode())
        text = str(res["choices"][0]["message"].get("content") or "").strip()
    except Exception:
        return miss["id"], None

    if _is_degenerate_trace(text, min_chars=40, max_chars=1400):
        return miss["id"], None

    kind = miss["kind"]
    ok = False
    if kind == "gsm8k":
        ok = extract_gsm8k_pred(text) == miss["gold"]
    elif kind == "mcq":
        ok = extract_mcq_letter(text, miss["letters"], miss["choices"]) == miss["gold"]
    elif kind == "chartqa":
        ok = verify_chartqa_answer(text, miss["gold"])
    return miss["id"], (text if ok else None)


def distill_hard_misses_with_gemma4(misses: List[Dict[str, Any]], *, port: int = 18849, workers: int = 4) -> Dict[str, str]:
    if not misses:
        return {}
    gguf, mmproj = _find_gemma4_gguf()
    print(f"[v3-teacher] Starting Gemma-4-12B-it llama-server for {len(misses)} hard misses...", flush=True)
    proc = subprocess.Popen(
        [
            "llama-server",
            "-m",
            gguf,
            "--mmproj",
            mmproj,
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "-c",
            "8192",
            "-np",
            str(workers),
            "--reasoning-budget",
            "0",
            "-ngl",
            "99",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    verified: Dict[str, str] = {}
    t0 = time.time()
    try:
        ready = False
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("llama-server exited prematurely")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise TimeoutError("llama-server did not become healthy within 60s")
        print(f"[v3-teacher] Gemma-4-12B-it ready in {time.time()-t0:.1f}s; running {workers} workers...", flush=True)

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_query_teacher_one, port, m) for m in misses]
            for fut in as_completed(futs):
                mid, ans = fut.result()
                done += 1
                if ans is not None:
                    verified[mid] = ans
                if done % 25 == 0 or done == len(misses):
                    print(
                        f"[v3-teacher] Distilled {done}/{len(misses)} | verified={len(verified)} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    return verified


def main() -> None:
    ap = argparse.ArgumentParser(description="Build v3 Verified Long-Chain On-Policy RFT + Strong-Teacher Distillation Pools")
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage1a-adapter", required=True, help="Stage-1a u-lfm3-v1 adapter dir for On-Policy U_R1 sampling")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-gsm8k", type=int, default=300)
    ap.add_argument("--n-metamath", type=int, default=160)
    ap.add_argument("--n-arc", type=int, default=200)
    ap.add_argument("--n-chartqa", type=int, default=200)
    ap.add_argument("--n-aokvqa", type=int, default=160)
    ap.add_argument("--n-sqa", type=int, default=160)
    ap.add_argument("--n-clotho", type=int, default=120)
    ap.add_argument("--n-fleurs-mcq", type=int, default=90)
    ap.add_argument("--rft-k", type=int, default=6)
    ap.add_argument("--teacher-workers", type=int, default=4)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text_pt = out_dir / "v3_text_rft.pt"
    vis_pt = out_dir / "v3_vision_rft.pt"
    aud_pt = out_dir / "v3_audio_rft.pt"
    final_pt = out_dir / f"v3_long_chain_sup_{args.dtype}.pt"

    need_phase_a = not (text_pt.is_file() and vis_pt.is_file() and aud_pt.is_file())
    if need_phase_a:
        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        full_omni, processor = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype_map[args.dtype])
        raw_cfg = json.loads((Path(args.stage1a_adapter) / "umolt_config.json").read_text())
        u_cfg = UMoltConfig.from_dict(raw_cfg)
        model = ULfm3Model(full_omni.model.language_model, u_cfg, lm_head=full_omni.lm_head).eval()
        model.load_adapter_weights(args.stage1a_adapter)
        _, stop_ids = _eos_ids_from_omni(full_omni, processor.tokenizer)
        suppress_ids = _suppress_ids_from_omni(full_omni)
        rt_r1 = UMoltRuntimeOptions(prefill_depth=1, text_decode_depth=1, cross_alpha=u_cfg.cross_alpha, use_tail_skip=True)

        if text_pt.is_file():
            text_sup, ret_text_extra, text_misses = torch.load(text_pt, map_location="cpu", weights_only=False)
        else:
            text_sup, ret_text_extra, text_misses = build_text_rft_part(
                full_omni,
                processor,
                model,
                rt_r1,
                stop_ids,
                suppress_ids,
                n_gsm8k=args.n_gsm8k,
                n_metamath=args.n_metamath,
                n_arc=args.n_arc,
                rft_k=args.rft_k,
                seed=args.seed,
            )
            torch.save((text_sup, ret_text_extra, text_misses), text_pt)
            print(f"[v3] Saved {text_pt}: sup={len(text_sup)} ret={len(ret_text_extra)} miss={len(text_misses)}", flush=True)

        if vis_pt.is_file():
            vis_sup, ret_vis_extra, vis_misses = torch.load(vis_pt, map_location="cpu", weights_only=False)
        else:
            vis_sup, ret_vis_extra, vis_misses = build_vision_rft_part(
                full_omni,
                processor,
                model,
                rt_r1,
                stop_ids,
                suppress_ids,
                miss_img_dir=out_dir / "miss_imgs",
                n_chartqa=args.n_chartqa,
                n_aokvqa=args.n_aokvqa,
                n_sqa=args.n_sqa,
                rft_k=args.rft_k,
            )
            torch.save((vis_sup, ret_vis_extra, vis_misses), vis_pt)
            print(f"[v3] Saved {vis_pt}: sup={len(vis_sup)} ret={len(ret_vis_extra)} miss={len(vis_misses)}", flush=True)

        if aud_pt.is_file():
            aud_sup, ret_aud_extra = torch.load(aud_pt, map_location="cpu", weights_only=False)
        else:
            aud_sup, ret_aud_extra = build_audio_rft_part(
                full_omni,
                processor,
                model,
                rt_r1,
                stop_ids,
                suppress_ids,
                n_clotho=args.n_clotho,
                n_fleurs_mcq=args.n_fleurs_mcq,
                rft_k=args.rft_k,
                seed=args.seed,
            )
            torch.save((aud_sup, ret_aud_extra), aud_pt)
            print(f"[v3] Saved {aud_pt}: sup={len(aud_sup)} ret={len(ret_aud_extra)}", flush=True)

        # Free MPS GPU memory cleanly before launching Gemma-4-12B-it llama-server
        del model, full_omni, processor
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
    else:
        text_sup, ret_text_extra, text_misses = torch.load(text_pt, map_location="cpu", weights_only=False)
        vis_sup, ret_vis_extra, vis_misses = torch.load(vis_pt, map_location="cpu", weights_only=False)
        aud_sup, ret_aud_extra = torch.load(aud_pt, map_location="cpu", weights_only=False)

    # Phase B: Local Gemma-4-12B-it Multimodal Teacher on remaining hard misses
    all_misses = list(text_misses) + list(vis_misses)
    teacher_answers = distill_hard_misses_with_gemma4(all_misses, workers=args.teacher_workers)
    n_t_text = n_t_vis = 0
    for m in all_misses:
        ans = teacher_answers.get(m["id"])
        if ans is None:
            continue
        rec = {"source": f"{m['kind']}_gemma4_distill", "prompt_embeds": m["prompt_embeds"], "answer": ans}
        if m["mod"] == "text_cot":
            text_sup.append(rec)
            n_t_text += 1
        else:
            vis_sup.append(rec)
            n_t_vis += 1

    # Stratified train/val split (hold out ~8% per modality for Phase 1 val_ce diagnostics)
    rng = random.Random(args.seed + 7)

    def split_mod(items: List[Dict[str, Any]], val_cap: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        buf = list(items)
        rng.shuffle(buf)
        if len(buf) < 8:
            return buf, []
        nv = min(val_cap, max(2, len(buf) // 12))
        return buf[nv:], buf[:nv]

    text_tr, text_va = split_mod(text_sup, 16)
    vis_tr, vis_va = split_mod(vis_sup, 12)
    aud_tr, aud_va = split_mod(aud_sup, 6)

    pack = {
        "sup_train": text_tr + vis_tr + aud_tr,
        "sup_val": text_va + vis_va + aud_va,
        "sup_by_mod": {"text_cot": text_tr, "vision_sup": vis_tr, "audio_sup": aud_tr},
        "ret_text_extra": ret_text_extra,
        "ret_mm_extra": ret_vis_extra + ret_aud_extra,
        "stats": {
            "text_rft_and_teacher": len(text_sup),
            "text_teacher_added": n_t_text,
            "vision_rft_and_teacher": len(vis_sup),
            "vision_teacher_added": n_t_vis,
            "audio_rft": len(aud_sup),
            "ret_text_extra": len(ret_text_extra),
            "ret_mm_extra": len(ret_vis_extra) + len(ret_aud_extra),
        },
    }
    torch.save(pack, final_pt)
    import statistics

    for k, items in (("text_cot", text_tr), ("vision_sup", vis_tr), ("audio_sup", aud_tr)):
        lens = [len(x["answer"]) for x in items]
        med = int(statistics.median(lens)) if lens else 0
        print(f"[v3-final] {k:11s}: train={len(items):4d} med_chars={med}", flush=True)
    print(f"[v3-final] Saved {final_pt} | stats={json.dumps(pack['stats'])}", flush=True)


if __name__ == "__main__":
    main()
