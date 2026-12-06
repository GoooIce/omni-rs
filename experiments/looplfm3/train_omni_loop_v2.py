"""LoopLFM3 v2 All-Omni Trainer: Real Multimodal Reasoning + On-Policy Full-Trajectory Retention.

Addresses the 4 root causes identified by the 13-benchmark official evaluation of v1:
  1. Premature-EOS collapse on step-by-step tasks (GSM8K 67.5% -> 13.75%, MathVista free-form):
     - Supervises full natural step-by-step reasoning traces (`openai/gsm8k` train,
       `MetaMathQA`, `ScienceQA` solutions, `A-OKVQA` rationales) instead of bare integers.
     - Adds an explicit one-sided premature-EOS guard on non-terminal assistant positions
       of multi-token retention trajectories.
  2. Prompt-only `text_ret` KL in v1 (never constrained assistant continuations):
     - Pre-generates frozen `T1_stock` full continuations across long text/CoT, natural
       images, and real audio QA, and computes full-trajectory sparse top-k KL every step.
  3. On-policy `T1_stock` difficulty filtering:
     - Runs frozen `T1_stock` on `gsm8k train`: solved items feed `T1`'s own full solution
       into the long-text retention pool; failed items receive higher sampling weight in
       gold step-by-step CE so `T>=2` learns genuine error correction over `T1`.
  4. Synthetic audio/vision domain shift (FLEURS ZH/JA CER degradation):
     - Replaces gTTS ASR retention with real human speech from `openslr/librispeech_asr`
       (`train.100`/`train.500`) and `google/fleurs` (`train` split ONLY: EN/ZH/JA),
       and adds real audio reasoning (`ClothoAQA`, `ESC-50` 4-way MCQ, `FLEURS train` MCQ).

Strict leakage guard: ONLY uses `train` (or ClothoAQA `val_filtered`) splits disjoint
from all 13 official evaluation benchmarks in `eval_official_benchmarks.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from eval_official_benchmarks import audio_to_16k_mono, extract_mcq_letter
from gate2_gsm8k import extract_gsm8k_pred, split_gsm8k_cot
from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Model,
    encode_omni_inputs_embeds,
    load_lfm3_omni_full,
)
from omni_suite import (
    SPEECH_OUT_TRAIN_TEXTS,
    TEXT_RET_TRAIN,
)
from train_loop import chunked_sparse_kl, extract_topk_teacher
from train_omni_loop import (
    _eos_ids_from_omni,
    _suppress_ids_from_omni,
    build_speech_retention_trajectory,
    build_supervised_embeds,
    speech_depth_retention_loss,
    supervised_ce_from_embeds,
)


# ---------------------------------------------------------------------------
# Prompt encoding helper for general conversations
# ---------------------------------------------------------------------------


@torch.no_grad()
def encode_conv_embeds(full_omni, processor, conv: List[Dict[str, Any]]) -> Tuple[torch.Tensor, List[int]]:
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    embeds = encode_omni_inputs_embeds(full_omni, batch)
    ids = [int(x) for x in batch["input_ids"][0].tolist()]
    return embeds.to("cpu"), ids


@torch.no_grad()
def generate_t1_continuation(
    model: LoopedLfm3Model,
    tokenizer,
    prompt_embeds: torch.Tensor,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    max_new_tokens: int,
) -> str:
    gen = model.generate_greedy(
        prompt_embeds=prompt_embeds,
        max_new_tokens=max_new_tokens,
        stop_token_ids=stop_ids,
        suppress_token_ids=suppress_ids,
        runtime=LoopRuntimeOptions(depth=1),
    )
    trimmed = [t for t in gen if t not in stop_ids]
    return tokenizer.decode(trimmed, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Real train-only multimodal dataset builders (zero eval leakage)
# ---------------------------------------------------------------------------


def build_text_pools(
    full_omni,
    processor,
    model: LoopedLfm3Model,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    n_gsm8k_filter: int = 300,
    n_gsm8k_extra: int = 320,
    n_metamath: int = 220,
    n_sciq: int = 120,
    n_ret_open_per_lang: int = 12,
    n_ret_mmlu_aux: int = 100,
    n_ret_arc: int = 80,
    n_ret_sciq_10way: int = 80,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return `(text_cot_sup, ret_long_text, ret_mcq_direct)`.

    Stage-2 disentangles explicit step-by-step prompts (`Solve/Explain step by step...`) from
    direct-answer MCQ prompts (`Please choose the answer from the options.`), anchoring direct MCQ
    to frozen `T1_stock`'s crisp correct responses (`enforce_eos_guard=False`).
    """
    import datasets

    rng = random.Random(seed)
    tokenizer = processor.tokenizer
    text_cot: List[Dict[str, Any]] = []
    ret_long: List[Dict[str, Any]] = []
    ret_mcq_direct: List[Dict[str, Any]] = []

    # 1. GSM8K TRAIN with On-Policy T1_stock filtering
    ds_gsm = datasets.load_dataset("openai/gsm8k", "main", split="train")
    gsm_idx = list(range(len(ds_gsm)))
    rng.shuffle(gsm_idx)

    t0 = time.time()
    n_t1_right = 0
    n_t1_wrong = 0
    for i in gsm_idx[:n_gsm8k_filter]:
        r = ds_gsm[i]
        q = r["question"].strip()
        reasoning, gold = split_gsm8k_cot(r["answer"])
        gold_target = f"{reasoning}\n#### {gold}"
        conv = [
            {"role": "system", "content": "Respond with text."},
            {
                "role": "user",
                "content": f"{q}\n\nSolve step by step and end your final answer with `#### <number>`.",
            },
        ]
        embs, _ = encode_conv_embeds(full_omni, processor, conv)
        t1_out = generate_t1_continuation(model, tokenizer, embs, stop_ids, suppress_ids, max_new_tokens=260)
        pred = extract_gsm8k_pred(t1_out)
        if pred == gold and len(t1_out) >= 24:
            n_t1_right += 1
            ret_long.append(
                {
                    "source": "gsm8k_t1_right",
                    "prompt_embeds": embs,
                    "response": t1_out,
                    "enforce_eos_guard": True,
                }
            )
        else:
            n_t1_wrong += 1
            # 3x hard weight on real T1-failed GSM8K train problems with clean step-by-step gold solutions
            rec = {"source": "gsm8k_t1_wrong", "prompt_embeds": embs, "answer": gold_target}
            text_cot.extend([rec, rec, rec])

    print(
        f"[v2_s1] GSM8K train T1 filter ({n_gsm8k_filter} items) in {time.time()-t0:.1f}s: "
        f"T1_right->{n_t1_right} (retention), T1_wrong->{n_t1_wrong} (3x hard CE)",
        flush=True,
    )

    # Additional GSM8K train gold step-by-step solutions
    for i in gsm_idx[n_gsm8k_filter : n_gsm8k_filter + n_gsm8k_extra]:
        r = ds_gsm[i]
        reasoning, gold = split_gsm8k_cot(r["answer"])
        gold_target = f"{reasoning}\n#### {gold}"
        if len(tokenizer.encode(gold_target, add_special_tokens=False)) > 260:
            continue
        conv = [
            {"role": "system", "content": "Respond with text."},
            {
                "role": "user",
                "content": f"{r['question'].strip()}\n\nSolve step by step and end your final answer with `#### <number>`.",
            },
        ]
        embs, _ = encode_conv_embeds(full_omni, processor, conv)
        text_cot.append({"source": "gsm8k_train", "prompt_embeds": embs, "answer": gold_target})

    # 2. MetaMathQA concise multi-step reasoning
    ds_mm = datasets.load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
    added_mm = 0
    for r in ds_mm:
        resp = str(r["response"]).strip()
        if len(resp) < 40 or len(resp) > 900:
            continue
        if len(tokenizer.encode(resp, add_special_tokens=False)) > 240:
            continue
        conv = [
            {"role": "system", "content": "Respond with text."},
            {"role": "user", "content": f"{str(r['query']).strip()}\n\nSolve step by step."},
        ]
        embs, _ = encode_conv_embeds(full_omni, processor, conv)
        text_cot.append({"source": "metamath", "prompt_embeds": embs, "answer": resp})
        added_mm += 1
        if added_mm >= n_metamath:
            break

    # 3. SciQ train (100% WITH support rationale + Answer letter, explicit step-by-step prompt!)
    ds_sciq = datasets.load_dataset("allenai/sciq", split="train", streaming=True)
    added_sciq = 0
    sciq_tail_rows: List[Dict[str, Any]] = []
    for idx_sq, r in enumerate(ds_sciq):
        if added_sciq < n_sciq:
            sup = str(r.get("support", "")).strip()
            if 30 <= len(sup) <= 500:
                opts = [str(r["correct_answer"]), str(r["distractor1"]), str(r["distractor2"]), str(r["distractor3"])]
                order = list(range(4))
                rng.shuffle(order)
                letters = ["A", "B", "C", "D"]
                gold_letter = letters[order.index(0)]
                opt_lines = "\n".join(f"{letters[j]}. {opts[order[j]]}" for j in range(4))
                conv = [
                    {"role": "system", "content": "Respond with text."},
                    {
                        "role": "user",
                        "content": (
                            f"{str(r['question']).strip()}\n\n{opt_lines}\n\n"
                            "Explain the reasoning step by step, then choose the correct option letter."
                        ),
                    },
                ]
                embs, _ = encode_conv_embeds(full_omni, processor, conv)
                text_cot.append({"source": "sciq_cot", "prompt_embeds": embs, "answer": f"{sup}\nAnswer: {gold_letter}"})
                added_sciq += 1
        elif idx_sq >= 400:
            sciq_tail_rows.append(
                {
                    "question": str(r["question"]).strip(),
                    "correct": str(r["correct_answer"]).strip(),
                    "distractors": [
                        str(r["distractor1"]).strip(),
                        str(r["distractor2"]).strip(),
                        str(r["distractor3"]).strip(),
                    ],
                }
            )
            if len(sciq_tail_rows) >= max(240, n_ret_sciq_10way * 3):
                break

    # 4. Direct-answer MCQ On-Policy T1_stock KL retention (prevents CoT over-triggering on MMLU-Pro!)
    t1_mcq_t0 = time.time()
    n_mmlu_ok = 0
    try:
        ds_mmlu = datasets.load_dataset("cais/mmlu", "auxiliary_train", split="train", streaming=True)
        for idx_m, raw_r in enumerate(ds_mmlu):
            if idx_m >= n_ret_mmlu_aux * 3 or n_mmlu_ok >= n_ret_mmlu_aux:
                break
            r = raw_r.get("train", raw_r) if isinstance(raw_r, dict) else raw_r
            q = str(r.get("question", "")).strip()
            choices = list(r.get("choices") or [])
            if not q or len(choices) < 4:
                continue
            ans_idx = int(r["answer"])
            if not (0 <= ans_idx < len(choices)):
                continue
            letters = [chr(ord("A") + i) for i in range(len(choices))]
            gold_letter = letters[ans_idx]
            opt_lines = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(len(choices)))
            conv = [
                {"role": "system", "content": "Respond with text."},
                {"role": "user", "content": f"{q}\n\n{opt_lines}\n\nPlease choose the answer from the options."},
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            if embs.shape[1] > 768:
                continue
            t1_out = generate_t1_continuation(model, tokenizer, embs, stop_ids, suppress_ids, max_new_tokens=48)
            if t1_out and extract_mcq_letter(t1_out, letters, choices) == gold_letter:
                ret_mcq_direct.append(
                    {
                        "source": "mmlu_aux_t1_right",
                        "prompt_embeds": embs,
                        "response": t1_out,
                        "enforce_eos_guard": False,
                    }
                )
                n_mmlu_ok += 1
    except Exception as exc:
        print(f"[v2_s2] cais/mmlu auxiliary_train skipped ({exc}); using ARC + SciQ-10way", flush=True)

    # 4b. ARC-Challenge train direct MCQ T1_right retention
    n_arc_ok = 0
    try:
        ds_arc = datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
        arc_idx = list(range(len(ds_arc)))
        rng.shuffle(arc_idx)
        for i in arc_idx[: n_ret_arc * 3]:
            if n_arc_ok >= n_ret_arc:
                break
            r = ds_arc[i]
            ch = r.get("choices") or {}
            texts = list(ch.get("text") or [])
            labels = [str(x).strip().upper() for x in (ch.get("label") or [])]
            gold_raw = str(r.get("answerKey", "")).strip().upper()
            if len(texts) < 4 or gold_raw not in labels:
                continue
            letters = [chr(ord("A") + j) for j in range(len(texts))]
            gold_letter = letters[labels.index(gold_raw)]
            opt_lines = "\n".join(f"{letters[j]}. {texts[j]}" for j in range(len(texts)))
            conv = [
                {"role": "system", "content": "Respond with text."},
                {
                    "role": "user",
                    "content": f"{str(r['question']).strip()}\n\n{opt_lines}\n\nPlease choose the answer from the options.",
                },
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            t1_out = generate_t1_continuation(model, tokenizer, embs, stop_ids, suppress_ids, max_new_tokens=48)
            if t1_out and extract_mcq_letter(t1_out, letters, texts) == gold_letter:
                ret_mcq_direct.append(
                    {
                        "source": "arc_t1_right",
                        "prompt_embeds": embs,
                        "response": t1_out,
                        "enforce_eos_guard": False,
                    }
                )
                n_arc_ok += 1
    except Exception as exc:
        print(f"[v2_s2] ARC-Challenge retention skipped: {exc}", flush=True)

    # 4c. 10-way direct MCQ (A-J) from SciQ train tail -> matches MMLU-Pro 10-option layout cleanly
    n_sq10_ok = 0
    ans_bank = list({r["correct"] for r in sciq_tail_rows if r["correct"]})
    if len(ans_bank) >= 12:
        for r in sciq_tail_rows:
            if n_sq10_ok >= n_ret_sciq_10way:
                break
            base_opts = [r["correct"]] + [d for d in r["distractors"] if d and d != r["correct"]]
            seen_low = {x.lower() for x in base_opts}
            extra_pool = [a for a in ans_bank if a.lower() not in seen_low]
            if len(extra_pool) < 10 - len(base_opts):
                continue
            opts = base_opts + rng.sample(extra_pool, 10 - len(base_opts))
            order = list(range(len(opts)))
            rng.shuffle(order)
            letters = [chr(ord("A") + j) for j in range(len(opts))]
            gold_letter = letters[order.index(0)]
            opt_texts = [opts[order[j]] for j in range(len(opts))]
            opt_lines = "\n".join(f"{letters[j]}. {opt_texts[j]}" for j in range(len(opts)))
            conv = [
                {"role": "system", "content": "Respond with text."},
                {
                    "role": "user",
                    "content": f"{r['question']}\n\n{opt_lines}\n\nPlease choose the answer from the options.",
                },
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            t1_out = generate_t1_continuation(model, tokenizer, embs, stop_ids, suppress_ids, max_new_tokens=48)
            if t1_out and extract_mcq_letter(t1_out, letters, opt_texts) == gold_letter:
                ret_mcq_direct.append(
                    {
                        "source": "sciq10_t1_right",
                        "prompt_embeds": embs,
                        "response": t1_out,
                        "enforce_eos_guard": False,
                    }
                )
                n_sq10_ok += 1

    # 5. Diverse ZH/EN/JA open-ended prompts -> frozen T1_stock full responses for B1 retention
    t1_ret_t0 = time.time()
    for lang, prompts in TEXT_RET_TRAIN.items():
        for p in prompts[:n_ret_open_per_lang]:
            conv = [
                {"role": "system", "content": "Respond with text."},
                {"role": "user", "content": p},
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            t1_out = generate_t1_continuation(model, tokenizer, embs, stop_ids, suppress_ids, max_new_tokens=180)
            if len(t1_out) >= 12:
                ret_long.append(
                    {
                        "source": f"open_ret_{lang}",
                        "prompt_embeds": embs,
                        "response": t1_out,
                        "enforce_eos_guard": len(t1_out) >= 32,
                    }
                )
    print(
        f"[v2_s2] Built text_cot={len(text_cot)}, ret_long={len(ret_long)}, "
        f"ret_mcq_direct={len(ret_mcq_direct)} (mmlu={n_mmlu_ok}, arc={n_arc_ok}, sciq10={n_sq10_ok} in "
        f"{time.time()-t1_mcq_t0:.1f}s; open T1 gens in {time.time()-t1_ret_t0:.1f}s)",
        flush=True,
    )
    return text_cot, ret_long, ret_mcq_direct


def build_vision_pools(
    full_omni,
    processor,
    model: LoopedLfm3Model,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    n_sqa_filter: int = 120,
    n_sqa_extra: int = 100,
    n_aok_filter: int = 120,
    n_aok_extra: int = 100,
    n_chartqa_ret: int = 50,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return `(vision_sup, ret_vision)` with On-Policy T1 filtering & prompt disentanglement.

    - `T1_right` on `Please choose the answer from the options.` -> `ret_vision` KL (preserves crisp perception!)
    - `T1_wrong` (2x hard weight) + extra rationale items -> `vision_sup` under explicit step-by-step reasoning prompt
    - `ChartQA` -> On-Policy `T1` step-by-step KL (preserves MathVista free-form CoT)
    """
    import datasets

    tokenizer = processor.tokenizer
    vision_sup: List[Dict[str, Any]] = []
    ret_vision: List[Dict[str, Any]] = []
    sys_img = "Answer questions about the provided image. Base every answer only on what can be seen."

    def prep_img(im):
        rgb = im.convert("RGB")
        if max(rgb.size) > 768:
            rgb.thumbnail((768, 768))
        return rgb

    # 1. ScienceQA train (ONLY embedded PIL images WITH non-empty solution rationale!)
    ds_sqa = datasets.load_dataset("derek-thomas/ScienceQA", split="train", streaming=True)
    sqa_seen = 0
    sqa_t1_right = 0
    sqa_t1_wrong = 0
    for r in ds_sqa:
        if r.get("image") is None:
            continue
        sol = str(r.get("solution", "")).strip()
        if len(sol) < 25 or len(sol) > 500:
            continue
        choices = list(r["choices"])
        letters = [chr(ord("A") + i) for i in range(len(choices))]
        gold_letter = letters[int(r["answer"])]
        opt_lines = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(len(choices)))
        hint = str(r.get("hint", "")).strip()
        q_body = f"{hint}\n{r['question'].strip()}" if hint else r["question"].strip()
        im_rgb = prep_img(r["image"])

        if sqa_seen < n_sqa_filter:
            conv_dir = [
                {"role": "system", "content": sys_img},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im_rgb},
                        {"type": "text", "text": f"{q_body}\n{opt_lines}\nPlease choose the answer from the options."},
                    ],
                },
            ]
            embs_dir, _ = encode_conv_embeds(full_omni, processor, conv_dir)
            t1_out = generate_t1_continuation(model, tokenizer, embs_dir, stop_ids, suppress_ids, max_new_tokens=128)
            if t1_out and extract_mcq_letter(t1_out, letters, choices) == gold_letter:
                sqa_t1_right += 1
                ret_vision.append(
                    {
                        "source": "scienceqa_t1_right",
                        "prompt_embeds": embs_dir,
                        "response": t1_out,
                        "enforce_eos_guard": len(t1_out) >= 24,
                    }
                )
            else:
                sqa_t1_wrong += 1
                conv_cot = [
                    {"role": "system", "content": sys_img},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": im_rgb},
                            {
                                "type": "text",
                                "text": f"{q_body}\n{opt_lines}\nReason step by step based on the image, then choose the correct option.",
                            },
                        ],
                    },
                ]
                embs_cot, _ = encode_conv_embeds(full_omni, processor, conv_cot)
                rec = {"source": "scienceqa_t1_wrong", "prompt_embeds": embs_cot, "answer": f"{sol}\nAnswer: {gold_letter}"}
                vision_sup.extend([rec, rec])
        else:
            conv_cot = [
                {"role": "system", "content": sys_img},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im_rgb},
                        {
                            "type": "text",
                            "text": f"{q_body}\n{opt_lines}\nReason step by step based on the image, then choose the correct option.",
                        },
                    ],
                },
            ]
            embs_cot, _ = encode_conv_embeds(full_omni, processor, conv_cot)
            vision_sup.append({"source": "scienceqa_cot", "prompt_embeds": embs_cot, "answer": f"{sol}\nAnswer: {gold_letter}"})

        sqa_seen += 1
        if sqa_seen >= n_sqa_filter + n_sqa_extra:
            break

    # 2. A-OKVQA train (On-Policy T1 filter on first n_aok_filter + rationale CE under explicit CoT prompt)
    ds_aok = datasets.load_dataset("HuggingFaceM4/A-OKVQA", split="train", streaming=True)
    aok_seen = 0
    aok_t1_right = 0
    aok_t1_wrong = 0
    for r in ds_aok:
        rats = r.get("rationales") or []
        rat = str(rats[0]).strip() if rats else ""
        if len(rat) < 20:
            continue
        choices = list(r["choices"])
        letters = [chr(ord("A") + i) for i in range(len(choices))]
        gold_letter = letters[int(r["correct_choice_idx"])]
        opt_lines = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(len(choices)))
        im_rgb = prep_img(r["image"])

        if aok_seen < n_aok_filter:
            conv_dir = [
                {"role": "system", "content": sys_img},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im_rgb},
                        {"type": "text", "text": f"{r['question'].strip()}\n{opt_lines}\nPlease choose the answer from the options."},
                    ],
                },
            ]
            embs_dir, _ = encode_conv_embeds(full_omni, processor, conv_dir)
            t1_out = generate_t1_continuation(model, tokenizer, embs_dir, stop_ids, suppress_ids, max_new_tokens=96)
            if t1_out and extract_mcq_letter(t1_out, letters, choices) == gold_letter:
                aok_t1_right += 1
                ret_vision.append(
                    {
                        "source": "aokvqa_t1_right",
                        "prompt_embeds": embs_dir,
                        "response": t1_out,
                        "enforce_eos_guard": len(t1_out) >= 24,
                    }
                )
            else:
                aok_t1_wrong += 1
                conv_cot = [
                    {"role": "system", "content": sys_img},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": im_rgb},
                            {
                                "type": "text",
                                "text": f"{r['question'].strip()}\n{opt_lines}\nReason step by step based on the image, then choose the correct option.",
                            },
                        ],
                    },
                ]
                embs_cot, _ = encode_conv_embeds(full_omni, processor, conv_cot)
                rec = {"source": "aokvqa_t1_wrong", "prompt_embeds": embs_cot, "answer": f"{rat}\nAnswer: {gold_letter}"}
                vision_sup.extend([rec, rec])
        else:
            conv_cot = [
                {"role": "system", "content": sys_img},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im_rgb},
                        {
                            "type": "text",
                            "text": f"{r['question'].strip()}\n{opt_lines}\nReason step by step based on the image, then choose the correct option.",
                        },
                    ],
                },
            ]
            embs_cot, _ = encode_conv_embeds(full_omni, processor, conv_cot)
            vision_sup.append({"source": "aokvqa_cot", "prompt_embeds": embs_cot, "answer": f"{rat}\nAnswer: {gold_letter}"})

        aok_seen += 1
        if aok_seen >= n_aok_filter + n_aok_extra:
            break

    # 3. ChartQA train -> ONLY On-Policy T1 step-by-step visual reasoning KL (NO bare-number CE!)
    ds_cqa = datasets.load_dataset("HuggingFaceM4/ChartQA", split="train", streaming=True)
    added_cqa = 0
    for r in ds_cqa:
        conv = [
            {"role": "system", "content": sys_img},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": prep_img(r["image"])},
                    {"type": "text", "text": f"{str(r['query']).strip()}\nSolve step by step and give the final answer."},
                ],
            },
        ]
        embs, _ = encode_conv_embeds(full_omni, processor, conv)
        t1_out = generate_t1_continuation(model, tokenizer, embs, stop_ids, suppress_ids, max_new_tokens=160)
        if len(t1_out) >= 24:
            ret_vision.append(
                {
                    "source": "chartqa_t1_cot_ret",
                    "prompt_embeds": embs,
                    "response": t1_out,
                    "enforce_eos_guard": True,
                }
            )
            added_cqa += 1
            if added_cqa >= n_chartqa_ret:
                break

    print(
        f"[v2_s2] Built vision_sup={len(vision_sup)}, ret_vision={len(ret_vision)} "
        f"(sqa T1_ok={sqa_t1_right}/wrong={sqa_t1_wrong}, aok T1_ok={aok_t1_right}/wrong={aok_t1_wrong}, cqa={added_cqa})",
        flush=True,
    )
    return vision_sup, ret_vision


def build_audio_and_asr_pools(
    full_omni,
    processor,
    model: LoopedLfm3Model,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    cache_dir: Path,
    *,
    n_fleurs_per_lang: int = 60,
    n_ls_per_split: int = 30,
    n_ret_clotho: int = 55,
    n_ret_esc50: int = 100,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return `(audio_sup, ret_audio_qa, ret_asr_real, speech_trajs)`.

    Stage-2: full 50-class stratified ESC-50 (100 clips) + ClothoAQA (55 clips) into On-Policy T1 KL
    retention (preserving MMAR sound/music/scene), plus richer EN/ZH/JA FLEURS ASR retention (60/lang)
    and grounded speech-transcription MCQ (zero bare-letter CE).
    """
    import datasets
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    tokenizer = processor.tokenizer
    audio_sup: List[Dict[str, Any]] = []
    ret_audio_qa: List[Dict[str, Any]] = []
    ret_asr_real: List[Dict[str, Any]] = []
    sys_aud = "Answer questions about the provided audio clip. Base every answer only on what can be heard."

    # 1. ClothoAQA real environmental audio QA -> On-Policy T1 KL retention ONLY
    added_cl = 0
    for attempt in range(1, 4):
        try:
            ds_cl = datasets.load_dataset("lmms-lab-audio/ClothoAQA", split="clotho_aqa_val_filtered", streaming=True)
            for idx_cl, r in enumerate(ds_cl):
                if idx_cl < added_cl:
                    continue
                wav = audio_to_16k_mono(r["audio"])
                conv = [
                    {"role": "system", "content": sys_aud},
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": wav},
                            {"type": "text", "text": str(r["question"]).strip()},
                        ],
                    },
                ]
                embs, _ = encode_conv_embeds(full_omni, processor, conv)
                t1_out = generate_t1_continuation(model, tokenizer, embs, stop_ids, suppress_ids, max_new_tokens=64)
                if t1_out:
                    ret_audio_qa.append(
                        {
                            "source": "clotho_ret",
                            "prompt_embeds": embs,
                            "response": t1_out,
                            "enforce_eos_guard": len(t1_out) >= 24,
                        }
                    )
                    added_cl += 1
                    if added_cl >= n_ret_clotho:
                        break
            break
        except Exception as exc:
            print(f"[v2_s1] ClothoAQA stream attempt {attempt}/3 failed (added={added_cl}): {exc}", flush=True)
            if attempt < 3:
                time.sleep(3.0 * attempt)

    # 2. ESC-50 real environmental sounds (stratified across ALL 50 categories) -> On-Policy T1 KL retention ONLY
    ds_esc = datasets.load_dataset("ashraq/esc50", split="train")
    by_cat: Dict[str, List[int]] = {}
    for idx_e, cat_e in enumerate(ds_esc["category"]):
        by_cat.setdefault(str(cat_e), []).append(idx_e)
    all_cats = sorted(by_cat.keys())
    esc_picked: List[int] = []
    per_cat = max(1, math.ceil(n_ret_esc50 / max(1, len(all_cats))))
    for c in all_cats:
        idxs = list(by_cat[c])
        rng.shuffle(idxs)
        esc_picked.extend(idxs[:per_cat])
    rng.shuffle(esc_picked)
    for k_esc, i in enumerate(esc_picked[:n_ret_esc50]):
        r = ds_esc[i]
        cat = str(r["category"]).replace("_", " ")
        wav = audio_to_16k_mono(r["audio"])
        if k_esc % 3 == 0:
            # Open acoustic event description retention
            prompt_txt = "Describe the main sound event heard in this audio clip concisely."
        else:
            distractors = [c.replace("_", " ") for c in rng.sample([c for c in all_cats if c != r["category"]], 3)]
            opts = [cat] + distractors
            order = list(range(4))
            rng.shuffle(order)
            letters = ["A", "B", "C", "D"]
            opt_lines = "\n".join(f"{letters[j]}. {opts[order[j]]}" for j in range(4))
            prompt_txt = f"Which sound is heard in this audio clip?\n{opt_lines}\nPlease choose the answer from the options."
        conv = [
            {"role": "system", "content": sys_aud},
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": wav},
                    {"type": "text", "text": prompt_txt},
                ],
            },
        ]
        embs, _ = encode_conv_embeds(full_omni, processor, conv)
        t1_out = generate_t1_continuation(model, tokenizer, embs, stop_ids, suppress_ids, max_new_tokens=48)
        if t1_out:
            ret_audio_qa.append(
                {
                    "source": "esc50_ret_desc" if k_esc % 3 == 0 else "esc50_ret_mcq",
                    "prompt_embeds": embs,
                    "response": t1_out,
                    "enforce_eos_guard": False,
                }
            )

    # 3. Real human English ASR from LibriSpeech TRAIN splits
    for cfg, split in (("clean", "train.100"), ("other", "train.500")):
        ds_ls = datasets.load_dataset("openslr/librispeech_asr", cfg, split=split, streaming=True)
        for i, r in enumerate(ds_ls):
            if i >= n_ls_per_split:
                break
            wav = audio_to_16k_mono(r["audio"])
            conv = [
                {"role": "system", "content": "Perform ASR in English."},
                {"role": "user", "content": [{"type": "audio", "audio": wav}]},
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            ret_asr_real.append(
                {
                    "source": f"ls_{cfg}_train",
                    "prompt_embeds": embs,
                    "reference": str(r["text"]).strip(),
                }
            )

    # 4. Real human Multilingual ASR + Speech MCQ from FLEURS TRAIN split ONLY (never test!)
    fleurs_specs = [
        ("en_us", "Perform ASR in English."),
        ("cmn_hans_cn", "Perform ASR in Chinese."),
        ("ja_jp", "Perform ASR in Japanese."),
    ]
    for fcode, sys_asr in fleurs_specs:
        tsv_path = hf_hub_download("google/fleurs", f"data/{fcode}/train.tsv", repo_type="dataset")
        tar_path = hf_hub_download("google/fleurs", f"data/{fcode}/audio/train.tar.gz", repo_type="dataset")
        rows = []
        seen = set()
        with open(tsv_path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3 or parts[0] in seen:
                    continue
                seen.add(parts[0])
                rows.append((parts[0], parts[1], parts[2].strip()))
        rng.shuffle(rows)
        picked = rows[:n_fleurs_per_lang]
        wanted = {fname for _, fname, _ in picked}
        out_dir = cache_dir / "fleurs_train" / fcode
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
        all_texts = [txt for _, _, txt in picked]
        for idx_p, (_, fname, txt) in enumerate(picked):
            if fname not in extracted:
                continue
            wav = audio_to_16k_mono(extracted[fname])
            # Real human ASR retention
            conv_asr = [
                {"role": "system", "content": sys_asr},
                {"role": "user", "content": [{"type": "audio", "audio": wav}]},
            ]
            embs_asr, _ = encode_conv_embeds(full_omni, processor, conv_asr)
            ret_asr_real.append({"source": f"fleurs_train_{fcode}", "prompt_embeds": embs_asr, "reference": txt})

            # Grounded speech-content 4-way MCQ (first 25 per lang -> 75 trilingual items, zero bare-letter CE!)
            if idx_p < 25 and len(all_texts) >= 4:
                distractors = rng.sample([t for j, t in enumerate(all_texts) if j != idx_p], 3)
                opts = [txt] + distractors
                order = list(range(4))
                rng.shuffle(order)
                letters = ["A", "B", "C", "D"]
                gold_letter = letters[order.index(0)]
                opt_lines = "\n".join(f"{letters[j]}. {opts[order[j]]}" for j in range(4))
                conv_mcq = [
                    {"role": "system", "content": sys_aud},
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": wav},
                            {
                                "type": "text",
                                "text": (
                                    f"Which statement matches what is spoken in the audio?\n{opt_lines}\n"
                                    "First transcribe the key spoken phrase, then choose the correct option letter."
                                ),
                            },
                        ],
                    },
                ]
                embs_mcq, _ = encode_conv_embeds(full_omni, processor, conv_mcq)
                audio_sup.append(
                    {
                        "source": f"fleurs_mcq_{fcode}",
                        "prompt_embeds": embs_mcq,
                        "answer": f"Spoken: {txt}\nAnswer: {gold_letter}",
                    }
                )

    # 5. Speech output (TTS DepthDecoder) trajectories in ZH / EN / JA
    speech_trajs: List[Dict[str, Any]] = []
    lang_prompt_map = {
        "zh": "Perform TTS in Chinese using a female voice.",
        "en": "Perform TTS in American English using a female voice.",
        "ja": "Perform TTS in Japanese using a female voice.",
    }
    for lang, sentences in SPEECH_OUT_TRAIN_TEXTS.items():
        for text in sentences[:6]:
            it = {
                "modality": "speech_out",
                "lang": lang,
                "mode": "audio",
                "system": lang_prompt_map[lang],
                "prompt": text,
            }
            traj = build_speech_retention_trajectory(full_omni, processor, it, max_audio_frames=64)
            if traj is not None:
                speech_trajs.append(traj)

    print(
        f"[v2_data] Built audio_sup={len(audio_sup)}, ret_audio_qa={len(ret_audio_qa)}, "
        f"ret_asr_real={len(ret_asr_real)}, speech_trajs={len(speech_trajs)}",
        flush=True,
    )
    return audio_sup, ret_audio_qa, ret_asr_real, speech_trajs


# ---------------------------------------------------------------------------
# Full-trajectory On-Policy KL + One-Sided Premature-EOS Guard
# ---------------------------------------------------------------------------


def full_trajectory_retention_loss(
    model: LoopedLfm3Model,
    student_normed: torch.Tensor,
    t1_normed: torch.Tensor,
    p_len: int,
    eos_id: int,
    *,
    enforce_eos_guard: bool = True,
    lam_eos_guard: float = 1.5,
) -> Tuple[torch.Tensor, float]:
    """Sparse top-k KL over FULL assistant continuation + one-sided premature-EOS guard."""
    w_start = max(0, p_len - 1)
    t1_win = t1_normed[:, w_start:, :]
    st_win = student_normed[:, w_start:, :]
    r_idx, r_lp = extract_topk_teacher(model, t1_win)
    kl = chunked_sparse_kl(model, st_win, r_idx, r_lp)

    eos_pen_val = 0.0
    # Penalize student placing higher log-prob on eos_id than T1 at non-terminal response positions
    if enforce_eos_guard and st_win.shape[1] >= 12:
        st_nonterm = st_win[:, :-2, :]
        t1_nonterm = t1_win[:, :-2, :]
        st_logits = model.project_logits(st_nonterm).to(torch.float32)
        with torch.no_grad():
            t1_logits = model.project_logits(t1_nonterm).to(torch.float32)
            t1_eos_lp = F.log_softmax(t1_logits, dim=-1)[..., eos_id]
        st_eos_lp = F.log_softmax(st_logits, dim=-1)[..., eos_id]
        excess = F.relu(st_eos_lp - t1_eos_lp)
        eos_pen = excess.pow(2).mean()
        eos_pen_val = float(eos_pen.item())
        return kl + lam_eos_guard * eos_pen, eos_pen_val

    return kl, eos_pen_val


# ---------------------------------------------------------------------------
# Main v2 training loop
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="LoopLFM3 v2 Real All-Omni Trainer + JEPA-OPF")
    ap.add_argument("--model", default="LiquidAI/LFM3-Omni-2B")
    ap.add_argument("--output", required=True)
    ap.add_argument("--cache-dir", default="/content/v2_cache")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--grad-accum", type=int, default=6)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    # Architecture (matches loop-lfm3-v1 contract)
    ap.add_argument("--entry-rank", type=int, default=64)
    ap.add_argument("--mixer-rank", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--coda-lora-rank", type=int, default=4)
    ap.add_argument("--coda-lora-layers", type=int, default=2)
    # Optimizer (Stage-1 gentle refinement over 500 steps)
    ap.add_argument("--gate-lr", type=float, default=2e-3)
    ap.add_argument("--bridge-lr", type=float, default=3e-4)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    # Loss weights
    ap.add_argument("--lam-ret-kl", type=float, default=0.85, help="Full-trajectory On-Policy KL weight")
    ap.add_argument("--lam-eos-guard", type=float, default=2.00, help="One-sided premature-EOS guard weight")
    ap.add_argument("--lam-asr-kl", type=float, default=0.45, help="Real human EN/ZH/JA ASR KL weight")
    ap.add_argument("--lam-speech-kl", type=float, default=0.25)
    ap.add_argument("--lam-speech-mse", type=float, default=0.10)
    # JEPA-Anything OPF
    ap.add_argument("--jepa-opf", action="store_true")
    ap.add_argument("--lam-jepa", type=float, default=0.10)
    ap.add_argument("--jepa-k", type=int, default=8)
    ap.add_argument("--jepa-lr", type=float, default=4e-4)
    # Pool sizes (Stage-1 default: larger T1-filtered hard pool, zero bare-answer pollutants)
    ap.add_argument("--gsm8k-filter", type=int, default=300)
    ap.add_argument("--n-ret-open-per-lang", type=int, default=12)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    t0 = time.time()
    full_omni, processor = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
    tokenizer = processor.tokenizer
    eos_id, stop_ids = _eos_ids_from_omni(full_omni, tokenizer)
    suppress_ids = _suppress_ids_from_omni(full_omni)

    tc = full_omni.config.text_config
    cfg = LoopAdapterConfig(
        hidden_size=int(tc.hidden_size),
        intermediate_size=int(tc.intermediate_size),
        num_hidden_layers=int(tc.num_hidden_layers),
        core_start=6,
        core_end=18,
        default_passes=2,
        max_trained_passes=3,
        entry_rank=args.entry_rank,
        mixer_rank=args.mixer_rank,
        use_cross_pass_mixer=True,
        per_pass_conditioning=True,
        core_lora_rank=args.lora_rank,
        core_lora_alpha=float(args.lora_rank * 2),
        coda_lora_rank=args.coda_lora_rank,
        coda_lora_alpha=float(args.coda_lora_rank * 2),
        coda_lora_layers=args.coda_lora_layers,
        norm_eps=float(getattr(tc, "norm_eps", 1e-6)),
    )
    model = LoopedLfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head)
    n_trainable = sum(p.numel() for p in model.trainable_parameters())

    jepa_head = None
    jepa_cfg = None
    if args.jepa_opf:
        from dataclasses import asdict
        from jepa_opf import LoopJepaOpfConfig, LoopJepaOpfHead

        jepa_cfg = LoopJepaOpfConfig(
            state_dim=int(tc.hidden_size),
            num_factors=args.jepa_k,
            factor_dim=int(tc.hidden_size) // args.jepa_k,
            orthogonality_mode="qr",
            qr_retraction_frequency=8,
            seed=args.seed,
        )
        jepa_head = LoopJepaOpfHead(jepa_cfg).to(device=args.device, dtype=torch.float32)

    print(
        f"Loaded LFM3-Omni-2B ({args.dtype} on {args.device}) in {time.time()-t0:.1f}s | "
        f"trainable={n_trainable:,} | jepa_opf={args.jepa_opf}",
        flush=True,
    )

    # Build or reload cached Stage-2 v2 pools (per-modality incremental cache)
    pool_pt = cache_dir / f"v2_s2_pools_{args.dtype}_f{args.gsm8k_filter}.pt"
    if pool_pt.is_file():
        print(f"Loading cached v2 Stage-2 pools from {pool_pt}...", flush=True)
        pools = torch.load(pool_pt, map_location="cpu", weights_only=False)
    else:
        tb = time.time()
        text_pt = cache_dir / f"v2_s2_text_{args.dtype}_f{args.gsm8k_filter}.pt"
        if text_pt.is_file():
            print(f"Loading cached text pools from {text_pt}...", flush=True)
            text_cot, ret_long, ret_mcq_direct = torch.load(text_pt, map_location="cpu", weights_only=False)
        else:
            text_cot, ret_long, ret_mcq_direct = build_text_pools(
                full_omni,
                processor,
                model,
                stop_ids,
                suppress_ids,
                n_gsm8k_filter=args.gsm8k_filter,
                n_ret_open_per_lang=args.n_ret_open_per_lang,
                seed=args.seed,
            )
            torch.save((text_cot, ret_long, ret_mcq_direct), text_pt)
            print(f"Saved text pool checkpoint to {text_pt}", flush=True)

        vision_pt = cache_dir / f"v2_s2_vision_{args.dtype}.pt"
        if vision_pt.is_file():
            print(f"Loading cached vision pools from {vision_pt}...", flush=True)
            vision_sup, ret_vision = torch.load(vision_pt, map_location="cpu", weights_only=False)
        else:
            vision_sup, ret_vision = build_vision_pools(
                full_omni,
                processor,
                model,
                stop_ids,
                suppress_ids,
                seed=args.seed,
            )
            torch.save((vision_sup, ret_vision), vision_pt)
            print(f"Saved vision pool checkpoint to {vision_pt}", flush=True)

        audio_pt = cache_dir / f"v2_s2_audio_{args.dtype}.pt"
        if audio_pt.is_file():
            print(f"Loading cached audio pools from {audio_pt}...", flush=True)
            audio_sup, ret_audio_qa, ret_asr_real, speech_trajs = torch.load(
                audio_pt, map_location="cpu", weights_only=False
            )
        else:
            audio_sup, ret_audio_qa, ret_asr_real, speech_trajs = build_audio_and_asr_pools(
                full_omni,
                processor,
                model,
                stop_ids,
                suppress_ids,
                cache_dir,
                seed=args.seed,
            )
            torch.save((audio_sup, ret_audio_qa, ret_asr_real, speech_trajs), audio_pt)
            print(f"Saved audio pool checkpoint to {audio_pt}", flush=True)

        pools = {
            "text_cot": text_cot,
            "vision_sup": vision_sup,
            "audio_sup": audio_sup,
            "ret_long": ret_long,
            "ret_mcq_direct": ret_mcq_direct,
            "ret_vision": ret_vision,
            "ret_audio_qa": ret_audio_qa,
            "ret_asr_real": ret_asr_real,
            "speech_trajs": speech_trajs,
        }
        torch.save(pools, pool_pt)
        print(f"Saved cached v2 Stage-2 pools to {pool_pt} in {time.time()-tb:.1f}s", flush=True)

    # Shuffle all pools deterministically
    for k in pools:
        rng.shuffle(pools[k])
    print("Pool sizes:", {k: len(v) for k, v in pools.items()}, flush=True)

    # 5-group decoupled AdamW (plus JEPA groups)
    gate_nowd, bridge_wd, bridge_nowd, lora_wd, lora_nowd = [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name or "pass_delta" in name or "rem_delta" in name:
            (lora_wd if (p.ndim >= 2 and "lora_" in name) else lora_nowd).append(p)
        elif any(k in name for k in ("g_state", "g_mix", "gamma", "delta_kappa", "dkappa")):
            gate_nowd.append(p)
        elif p.ndim >= 2:
            bridge_wd.append(p)
        else:
            bridge_nowd.append(p)

    param_groups = [
        {"params": gate_nowd, "lr": args.gate_lr, "weight_decay": 0.0, "kind": "gate"},
        {"params": bridge_wd, "lr": args.bridge_lr, "weight_decay": 0.01, "kind": "bridge"},
        {"params": bridge_nowd, "lr": args.bridge_lr, "weight_decay": 0.0, "kind": "bridge"},
        {"params": lora_wd, "lr": args.lora_lr, "weight_decay": 0.01, "kind": "lora"},
        {"params": lora_nowd, "lr": args.lora_lr, "weight_decay": 0.0, "kind": "lora"},
    ]
    if jepa_head is not None:
        jepa_basis = [p for n, p in jepa_head.named_parameters() if "raw_basis" in n]
        jepa_pred_wd = [p for n, p in jepa_head.named_parameters() if "raw_basis" not in n and p.ndim >= 2]
        jepa_pred_nowd = [p for n, p in jepa_head.named_parameters() if "raw_basis" not in n and p.ndim < 2]
        param_groups.extend(
            [
                {"params": jepa_basis, "lr": args.jepa_lr * 0.25, "weight_decay": 0.0, "kind": "jepa_basis"},
                {"params": jepa_pred_wd, "lr": args.jepa_lr, "weight_decay": 0.01, "kind": "jepa"},
                {"params": jepa_pred_nowd, "lr": args.jepa_lr, "weight_decay": 0.0, "kind": "jepa"},
            ]
        )

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    all_trainable = list(model.trainable_parameters()) + (list(jepa_head.parameters()) if jepa_head is not None else [])

    warmup = max(15, args.steps // 10)

    def lr_scale(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    cursors = {k: 0 for k in pools}

    def next_item(key: str) -> Dict[str, Any]:
        pool = pools[key]
        idx = cursors[key] % len(pool)
        cursors[key] += 1
        return pool[idx]

    # Stage-2 clean reasoning mixture (explicit CoT prompts only; zero direct-MCQ format collision):
    # 50% text_cot (3x GSM8K T1_wrong + MetaMath + SciQ CoT), 40% vision_sup (2x T1_wrong + SQA/AOK CoT), 10% grounded audio
    sup_choices = ["text_cot"] * 10 + ["vision_sup"] * 8 + ["audio_sup"] * 2
    # Dual-slot retention every step (covers BOTH T=2 and T=3 every step across text + direct-MCQ + vision + audio!):
    ret_text_choices = ["ret_long"] * 11 + (["ret_mcq_direct"] * 9 if pools.get("ret_mcq_direct") else [])
    ret_mm_choices = ["ret_vision"] * 10 + (["ret_audio_qa"] * 10 if pools.get("ret_audio_qa") else [])

    skipped_nonfinite = 0
    history: List[Dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        sc = lr_scale(step - 1)
        for grp in optimizer.param_groups:
            k = grp["kind"]
            base = {
                "gate": args.gate_lr,
                "bridge": args.bridge_lr,
                "lora": args.lora_lr,
                "jepa_basis": args.jepa_lr * 0.25,
                "jepa": args.jepa_lr,
            }[k]
            grp["lr"] = base * sc
        optimizer.zero_grad(set_to_none=True)

        # Symmetric 50/50 depth sampling so T=2 and T=3 stabilize equally with deep supervision
        t_step = time.time()
        ce_sum = 0.0
        jepa_sum = 0.0
        jepa_n = 0
        rkl_val = 0.0
        eos_val = 0.0
        asr_val = 0.0
        spk_val = 0.0

        # 1. Supervised multimodal reasoning microbatches (+ JEPA-OPF on tail window)
        for mb_i in range(args.grad_accum):
            depth = 2 if (step + mb_i) % 2 == 0 else 3
            choice = rng.choice(sup_choices)
            it = next_item(choice)
            p_embs = it["prompt_embeds"].to(device=args.device, dtype=dtype)
            full_embs, tgt_ids, p_len = build_supervised_embeds(
                full_omni, tokenizer, p_embs, str(it["answer"]), eos_id
            )
            if full_embs.shape[1] > args.max_seq_len:
                continue
            stem = model.compute_stem(inputs_embeds=full_embs)
            if jepa_head is not None:
                outs, core_states = model.forward_from_stem(
                    stem,
                    depth=depth,
                    use_checkpointing=True,
                    deep_supervision=(depth >= 3),
                    return_core_states=True,
                )
            else:
                outs = model.forward_from_stem(
                    stem, depth=depth, use_checkpointing=True, deep_supervision=(depth >= 3)
                )
                core_states = []

            if len(outs) == 1:
                ce = supervised_ce_from_embeds(model, outs[0], tgt_ids, p_len)
            else:
                ce = 0.40 * supervised_ce_from_embeds(model, outs[0], tgt_ids, p_len) + 0.60 * supervised_ce_from_embeds(
                    model, outs[-1], tgt_ids, p_len
                )
            loss = ce
            if jepa_head is not None and core_states and args.lam_jepa > 0.0:
                cs = core_states[-1][:, -96:, :]
                s0 = stem["s0"][:, -96:, :]
                jres = jepa_head.compute_loss(cs, s0, pass_depth=depth)
                if jres is not None:
                    loss = loss + args.lam_jepa * jres["total"]
                    jepa_sum += float(jres["prediction"].item())
                    jepa_n += 1
            (loss / float(args.grad_accum)).backward()
            ce_sum += float(ce.item())

        # 2. EVERY STEP: Dual-Slot Full-Trajectory On-Policy Retention KL (anchors BOTH T=2 and T=3 every step!)
        depth_ret_a = 2 if step % 2 == 1 else 3
        depth_ret_b = 5 - depth_ret_a
        ret_slots = [
            (depth_ret_a, rng.choice(ret_text_choices)),
            (depth_ret_b, rng.choice(ret_mm_choices)),
        ]
        rkl_n = 0
        for d_ret, r_choice in ret_slots:
            rit = next_item(r_choice)
            rp_embs = rit["prompt_embeds"].to(device=args.device, dtype=dtype)
            rfull_embs, _, rp_len = build_supervised_embeds(
                full_omni, tokenizer, rp_embs, str(rit["response"]), eos_id
            )
            if rfull_embs.shape[1] <= args.max_seq_len:
                stem = model.compute_stem(inputs_embeds=rfull_embs)
                t1_n = stem["t1_normed"]
                out = model.forward_from_stem(stem, depth=d_ret, use_checkpointing=True)[-1]
                rkl, eos_p = full_trajectory_retention_loss(
                    model,
                    out,
                    t1_n,
                    rp_len,
                    eos_id,
                    enforce_eos_guard=bool(rit.get("enforce_eos_guard", True)),
                    lam_eos_guard=args.lam_eos_guard,
                )
                (args.lam_ret_kl * rkl).backward()
                rkl_val += float(rkl.item())
                eos_val = max(eos_val, eos_p)
                rkl_n += 1
        if rkl_n > 1:
            rkl_val /= float(rkl_n)

        # 3. EVERY STEP: Real Human Multilingual ASR KL (2/3) or Speech TTS DepthDecoder KL+MSE (1/3)
        depth_a = 3 if step % 2 == 1 else 2
        if step % 3 != 0 and pools["ret_asr_real"]:
            ait = next_item("ret_asr_real")
            ap_embs = ait["prompt_embeds"].to(device=args.device, dtype=dtype)
            afull_embs, _, ap_len = build_supervised_embeds(
                full_omni, tokenizer, ap_embs, str(ait["reference"]), eos_id
            )
            stem = model.compute_stem(inputs_embeds=afull_embs)
            t1_n = stem["t1_normed"]
            w_start = max(0, ap_len - 1)
            r_idx, r_lp = extract_topk_teacher(model, t1_n[:, w_start:, :])
            out = model.forward_from_stem(stem, depth=depth_a, use_checkpointing=True)[-1]
            akl = chunked_sparse_kl(model, out[:, w_start:, :], r_idx, r_lp)
            (args.lam_asr_kl * akl).backward()
            asr_val = float(akl.item())
        elif pools["speech_trajs"]:
            traj = next_item("speech_trajs")
            embs = traj["embeds"].to(device=args.device, dtype=dtype)
            codes = traj["codes"]
            p_len = int(traj["prompt_len"])
            stem = model.compute_stem(inputs_embeds=embs)
            t1_n = stem["t1_normed"]
            out = model.forward_from_stem(stem, depth=depth_a, use_checkpointing=True)[-1]
            kl_d, mse_h = speech_depth_retention_loss(full_omni, out, t1_n, p_len, codes)
            (args.lam_speech_kl * kl_d + args.lam_speech_mse * mse_h).backward()
            spk_val = float(kl_d.item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        if math.isfinite(gnorm):
            optimizer.step()
            if jepa_head is not None:
                jepa_head.after_optimizer_step(step)
        else:
            skipped_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)

        dt = time.time() - t_step
        if step == 1 or step % 10 == 0 or step == args.steps:
            gs = float(model.workspace_entry.g_state_base.detach().abs().mean().item())
            gam = sum(float(m.gamma.detach().abs().mean().item()) for m in model.core_mixers.values()) / max(
                1, len(model.core_mixers)
            )
            rec_log = {
                "step": step,
                "ce": round(ce_sum / args.grad_accum, 4),
                "rkl": round(rkl_val, 4),
                "eos_pen": round(eos_val, 4),
                "asr_kl": round(asr_val, 4),
                "spk_kl": round(spk_val, 4),
                "jepa": round(jepa_sum / max(1, jepa_n), 4),
                "gnorm": round(gnorm, 2) if math.isfinite(gnorm) else -1.0,
                "skipped_nan": skipped_nonfinite,
                "gs": round(gs, 4),
                "gam": round(gam, 4),
                "dt": round(dt, 2),
            }
            history.append(rec_log)
            print(
                f"step {step:4d}/{args.steps} | ce={rec_log['ce']:.4f} | rkl={rec_log['rkl']:.4f} "
                f"eos={rec_log['eos_pen']:.4f} asr={rec_log['asr_kl']:.4f} spk={rec_log['spk_kl']:.4f} "
                f"jepa={rec_log['jepa']:.4f} | gnorm={rec_log['gnorm']:.2f} nan_skip={skipped_nonfinite} | "
                f"|gs|={gs:.4f} |gam|={gam:.4f} | {dt:.2f}s",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            model.save_adapter(
                out_dir / f"ckpt_{step}",
                extra_meta={"step": step, "version": "v2", "jepa_opf": bool(args.jepa_opf)},
            )

    final_dir = out_dir / "final"
    model.save_adapter(final_dir, extra_meta={"step": args.steps, "version": "v2", "jepa_opf": bool(args.jepa_opf)})
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")
    if jepa_head is not None and jepa_cfg is not None:
        from dataclasses import asdict

        torch.save(jepa_head.state_dict(), final_dir / "jepa_opf_head.pt")
        (final_dir / "jepa_opf_config.json").write_text(json.dumps(asdict(jepa_cfg), indent=2) + "\n")
    print(f"v2 training complete (nan_skips={skipped_nonfinite}). Saved final adapter to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
