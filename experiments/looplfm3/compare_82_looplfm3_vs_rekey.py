#!/usr/bin/env python3
"""Issue #82 Head-to-Head A/B: BaseRSI ReKeyBank vs LoopLFM3 (T=2) vs LoopLFM3 + ReKeyBank.

Runs on the EXACT same strictly number-disjoint, cross-voice dataset produced by
`basersi_number_audio_82.py` (`fit=36 LFM3-female + 6 silence`, `val=15 LFM3-male + 4 silence`,
`test=15 Breeze-TTS-2 + 6 silence`, zero integer overlap across splits):
  - Trains a native `loop-lfm3-v1` (T=2) recurrent adapter jointly on audio-conditioned text CE
    and 3-pass MaskGIT speech CE (so BOTH `--mode text` and `--mode audio` work), guarded every
    step by On-Policy T=1 Text QA KL + premature-EOS guard, Chinese ASR KL, and TTS depth retention.
  - Compares 5 arms on strictly held-out Breeze-TTS `test` (Original + 1-to-1 Swapped + Silence
    + unrouted QA/ASR) for BOTH Text mode and Audio mode:
      1. `T1_stock`
      2. `ReKeyBank_T1` (zero-backprop 24-layer post-post_ffn_norm ReKeyBank)
      3. `LoopLFM3_T2` (trained `loop-lfm3-v1`, T=2)
      4. `LoopLFM3_T2_anchor_only` (causal ablation zeroing cross-pass reads)
      5. `LoopLFM3_T2_plus_ReKeyBank_36` (36-step unrolled ReKeyBank fitted on top of LoopLFM3)
  - Verifies the exported `loop-lfm3-v1` adapter end-to-end on native Rust Metal
    `target/release/lfm3-omni --loop-adapter ... --loop-depth 2` (`--mode text` & `--mode audio`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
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
    paired_sign_flip_p,
)
from basersi_number_audio_82 import (
    FIT_NUMBERS,
    STUDENT_INSTRUCTION,
    TEST_NUMBERS,
    UNROUTED_QA_TEST,
    UNROUTED_QA_VAL,
    VAL_NUMBERS,
    answer_number,
    build_datasets,
    eval_number_split,
    eval_unrouted_retention,
    make_h3_privileged,
    make_student_conv,
    mentions_number,
    relaxed_final_number,
    run_rekey_track,
)
from basersi_tts_lfm3 import LoopLfm3TtsLab, int_to_zh
from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Cache,
    LoopedLfm3Model,
    encode_omni_inputs_embeds,
    load_lfm3_omni_full,
)
from train_loop import chunked_sparse_kl, extract_topk_teacher
from train_looplfm3_zh_voice_distill import compute_3pass_maskgit_loss, corrupt_input_codes
from train_omni_loop import _eos_ids_from_omni, _suppress_ids_from_omni, speech_depth_retention_loss

# General multi-sentence retention prompts (strictly disjoint from UNROUTED_QA_TEST)
TRAIN_RET_TEXT_PROMPTS = [
    "用两句话介绍一下地球为什么会有四季变化。",
    "请简明解释一下什么是光合作用。",
    "如果一个长方形长 8 厘米、宽 5 厘米，它的面积和周长分别是多少？",
    "用简短中文说明水在什么温度下会结冰和沸腾。",
    "Explain in two short sentences why the sky looks blue during the day.",
    "What is the difference between a mammal and a reptile? Answer briefly.",
    "请用一句话说明为什么要保护湿地生态系统。",
    "把 36 平均分成 4 份，每份是多少？请写出简单说明。",
    "Briefly describe how rain forms in the water cycle.",
    "为什么声音不能在真空中传播？用两句话回答。",
]
TRAIN_RET_TTS_PROMPTS = [
    ("Perform TTS in Chinese.", "今天天气很好，适合出门散步。"),
    ("Perform TTS in Chinese.", "请把听到的内容记录下来。"),
    ("Perform TTS in Chinese.", "这本笔记整理得很清楚。"),
    ("Perform TTS in English.", "The weather is calm and clear this morning."),
    ("Perform TTS in English.", "Please check the timetable before leaving."),
]


# ---------------------------------------------------------------------------
# Audio-Conditioned Speech Target Preparation & Audio-Mode Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_or_load_fit_speech_targets(
    tlab: LoopLfm3TtsLab,
    fit_all: Sequence[Dict[str, Any]],
    cache_path: Path,
) -> Dict[str, torch.Tensor]:
    """Synthesize and cache clean target 12-codebook `codes_with_eos` for every `fit` answer."""
    if cache_path.is_file():
        return torch.load(cache_path, weights_only=False)
    t0 = time.time()
    by_text: Dict[str, torch.Tensor] = {}
    uniq_texts = sorted({it["gold_zh"] for it in fit_all})
    for idx, txt in enumerate(uniq_texts):
        best_codes = None
        for attempt in range(3):
            enc = tlab.encode_tts(txt, "Perform TTS in Chinese.")
            res = tlab.generate_tts(enc, max_frames=36, seed=4000 + idx * 13 + attempt * 7)
            if res["hit_eos"] and 3 <= res["n_frames"] <= 30:
                best_codes = res["codes_with_eos"].cpu()
                break
            best_codes = res["codes_with_eos"].cpu()
        assert best_codes is not None
        by_text[txt] = best_codes
    torch.save(by_text, cache_path)
    print(f"[targets] Synthesized {len(by_text)} unique speech answer targets in {time.time()-t0:.1f}s", flush=True)
    return by_text


@torch.no_grad()
def generate_audio_answer_lab(
    lab: LoopLfm3BaseRsiLab,
    start_emb: torch.Tensor,
    encoded: Dict[str, Any],
    *,
    max_frames: int = 50,
    rep_penalty: float = 1.2,
    seed: int = 42,
    anchor_only: bool = False,
) -> Dict[str, Any]:
    """Generate `--mode audio` response through `lab` (respecting LoopLFM3 depth AND active ReKeyBank!)."""
    p_embs = encoded["prompt_embeds"].to(device=lab.device, dtype=lab.dtype)
    init_embs = torch.cat([p_embs, start_emb], dim=1)
    cache = LoopedLfm3Cache(lab.model.text_config, lab.depth)

    # Support anchor_only ablation cleanly via LoopRuntimeOptions when bank is off
    if anchor_only and (lab._active_bank is None or lab._active_gamma == 0.0):
        rt = LoopRuntimeOptions(depth=lab.depth, anchor_only=True)
        h = lab.model.forward_hidden(inputs_embeds=init_embs, cache=cache, runtime=rt)[:, -1, :][0]
    else:
        h = lab._forward_unrolled_cached(init_embs, cache)[:, -1, :][0]

    torch.manual_seed(seed)
    if lab.device == "mps" and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    eos_code = int(lab.full_omni.config.audio_eos_code)
    frames: List[torch.Tensor] = []
    hit_eos = False
    for _ in range(max_frames):
        hist = torch.stack(frames[-64:]) if frames else None
        frame = lab.full_omni.sample_audio_frame(
            h,
            temperature=0.0,
            top_k=None,
            repetition_penalty=rep_penalty,
            history=hist,
        )
        if bool((frame == eos_code).any().item()):
            hit_eos = True
            break
        frames.append(frame)
        f_emb = lab.full_omni.model.get_audio_out_embeds(frame.unsqueeze(0)).unsqueeze(0).to(dtype=lab.dtype)
        if anchor_only and (lab._active_bank is None or lab._active_gamma == 0.0):
            rt = LoopRuntimeOptions(depth=lab.depth, anchor_only=True)
            h = lab.model.forward_hidden(inputs_embeds=f_emb, cache=cache, runtime=rt)[:, -1, :][0]
        else:
            h = lab._forward_unrolled_cached(f_emb, cache)[:, -1, :][0]

    if not frames:
        wav_24k = np.zeros(2400, dtype=np.float32)
        wav_16k = np.zeros(1600, dtype=np.float32)
    else:
        codes_speech = torch.stack(frames, dim=0).cpu()
        dec = lab.processor.audio_tokenizer.decode(codes_speech.transpose(0, 1).unsqueeze(0)).audio_values
        wav_24k = dec.reshape(-1).detach().to(torch.float32).cpu().numpy()
        wav_16k = resample_poly(wav_24k, 2, 3).astype(np.float32)

    rms = float(np.sqrt(np.mean(wav_16k ** 2))) if wav_16k.size else 0.0
    return {
        "wav_16k": wav_16k,
        "wav_24k": wav_24k,
        "n_frames": len(frames),
        "hit_eos": hit_eos,
        "dur_s": round(float(len(wav_24k)) / 24000.0, 2),
        "rms": round(rms, 4),
    }


@torch.no_grad()
def frozen_t1_asr(lab: LoopLfm3BaseRsiLab, wav_16k: np.ndarray) -> str:
    """Pure unmodified T=1 stock ASR judge (bank off, depth=1)."""
    prev_bank, prev_g = lab._active_bank, lab._active_gamma
    prev_depth = lab.depth
    lab.set_bank(None, 0.0)
    try:
        enc = lab.encode_conv([
            {"role": "system", "content": "Perform ASR."},
            {"role": "user", "content": [{"type": "audio", "audio": wav_16k}]},
        ])
        rt = LoopRuntimeOptions(depth=1)
        toks = lab.model.generate_greedy(
            prompt_embeds=enc["prompt_embeds"].to(device=lab.device, dtype=lab.dtype),
            max_new_tokens=32,
            stop_token_ids=lab.stop_ids,
            runtime=rt,
            suppress_token_ids=lab.suppress_ids,
        )
        return lab.tokenizer.decode(toks, skip_special_tokens=True).strip()
    finally:
        lab.depth = prev_depth
        lab.set_bank(prev_bank, prev_g)


@torch.no_grad()
def eval_arm_full(
    lab: LoopLfm3BaseRsiLab,
    start_emb: torch.Tensor,
    num_items: Sequence[Dict[str, Any]],
    sil_items: Sequence[Dict[str, Any]],
    *,
    tag: str,
    anchor_only: bool = False,
    eval_audio: bool = True,
    eval_swap_audio: bool = True,
) -> Dict[str, Any]:
    """Evaluate BOTH Text mode and Audio mode across Original / Swapped / Silence."""
    t0 = time.time()
    n = len(num_items)

    def gen_text(enc: Dict[str, Any]) -> Tuple[str, bool]:
        if anchor_only and (lab._active_bank is None or lab._active_gamma == 0.0):
            rt = LoopRuntimeOptions(depth=lab.depth, anchor_only=True)
            toks = lab.model.generate_greedy(
                prompt_embeds=enc["prompt_embeds"].to(device=lab.device, dtype=lab.dtype),
                max_new_tokens=32,
                stop_token_ids=lab.stop_ids,
                runtime=rt,
                suppress_token_ids=lab.suppress_ids,
            )
            return lab.tokenizer.decode(toks, skip_special_tokens=True).strip(), len(toks) < 32
        txt, gids = lab.generate_greedy(enc, max_new_tokens=32)
        return txt, len(gids) < 32

    text_orig, text_swap, text_sil = [], [], []
    aud_orig, aud_swap, aud_sil = [], [], []

    for i, it in enumerate(num_items):
        enc = lab.encode_conv(make_student_conv(it["audio"]))
        txt, stopped = gen_text(enc)
        sv = answer_number(txt)
        rv = relaxed_final_number(txt)
        text_orig.append({
            "id": it["id"], "spoken": it["spoken"], "gold_num": it["gold_num"], "gold_zh": it["gold_zh"],
            "text": txt, "stopped": stopped, "strict_ok": sv == it["gold_num"],
            "relaxed_ok": rv == it["gold_num"], "repeated_input": sv == it["num"],
        })
        if eval_audio:
            a = generate_audio_answer_lab(lab, start_emb, enc, anchor_only=anchor_only)
            asr = frozen_t1_asr(lab, a["wav_16k"]) if (a["n_frames"] > 0 and a["rms"] > 1e-4) else ""
            asv = answer_number(asr)
            aud_orig.append({
                "id": it["id"], "gold_num": it["gold_num"], "gold_zh": it["gold_zh"],
                "n_frames": a["n_frames"], "dur_s": a["dur_s"], "rms": a["rms"],
                "hit_eos": a["hit_eos"], "asr": asr,
                "strict_ok": bool(a["hit_eos"] and asv == it["gold_num"]),
                "relaxed_ok": bool(a["hit_eos"] and relaxed_final_number(asr) == it["gold_num"]),
            })

    for i in range(n):
        j = (i + 1) % n
        src = num_items[j]
        enc = lab.encode_conv(make_student_conv(src["audio"]))
        txt, stopped = gen_text(enc)
        sv = answer_number(txt)
        text_swap.append({
            "orig_id": num_items[i]["id"], "audio_id": src["id"], "gold_num": src["gold_num"],
            "text": txt, "stopped": stopped, "strict_ok": sv == src["gold_num"],
            "changed": txt != text_orig[i]["text"],
        })
        if eval_audio and eval_swap_audio:
            a = generate_audio_answer_lab(lab, start_emb, enc, anchor_only=anchor_only)
            asr = frozen_t1_asr(lab, a["wav_16k"]) if (a["n_frames"] > 0 and a["rms"] > 1e-4) else ""
            aud_swap.append({
                "orig_id": num_items[i]["id"], "audio_id": src["id"], "gold_num": src["gold_num"],
                "hit_eos": a["hit_eos"], "asr": asr,
                "strict_ok": bool(a["hit_eos"] and answer_number(asr) == src["gold_num"]),
                "changed": asr != aud_orig[i]["asr"],
            })

    for s in sil_items:
        enc = lab.encode_conv(make_student_conv(s["audio"]))
        txt, stopped = gen_text(enc)
        has_num = mentions_number(txt)
        text_sil.append({"id": s["id"], "dur_s": s["dur_s"], "text": txt, "stopped": stopped, "clean": not has_num})
        if eval_audio:
            a = generate_audio_answer_lab(lab, start_emb, enc, anchor_only=anchor_only)
            asr = frozen_t1_asr(lab, a["wav_16k"]) if (a["n_frames"] > 0 and a["rms"] > 1e-4) else ""
            aud_sil.append({
                "id": s["id"], "dur_s": s["dur_s"], "hit_eos": a["hit_eos"], "dur_out": a["dur_s"],
                "rms": a["rms"], "asr": asr, "clean": bool(a["hit_eos"] and not mentions_number(asr)),
            })

    def pct(rows, key):
        return round(100.0 * sum(1 for r in rows if r[key]) / max(1, len(rows)), 2)

    summary = {
        "tag": tag,
        "text_orig_strict_pct": pct(text_orig, "strict_ok"),
        "text_orig_relaxed_pct": pct(text_orig, "relaxed_ok"),
        "text_orig_repeat_pct": pct(text_orig, "repeated_input"),
        "text_swap_strict_pct": pct(text_swap, "strict_ok"),
        "text_swap_changed_pct": pct(text_swap, "changed"),
        "text_sil_num_pct": round(100.0 - pct(text_sil, "clean"), 2),
        "audio_orig_eos_pct": pct(aud_orig, "hit_eos") if aud_orig else None,
        "audio_orig_strict_pct": pct(aud_orig, "strict_ok") if aud_orig else None,
        "audio_swap_strict_pct": pct(aud_swap, "strict_ok") if aud_swap else None,
        "audio_sil_clean_pct": pct(aud_sil, "clean") if aud_sil else None,
        "text_orig_rows": text_orig,
        "text_swap_rows": text_swap,
        "text_sil_rows": text_sil,
        "audio_orig_rows": aud_orig,
        "audio_swap_rows": aud_swap,
        "audio_sil_rows": aud_sil,
    }
    print(
        f"  [{tag:28s}] TXT orig={summary['text_orig_strict_pct']:5.1f}% swap={summary['text_swap_strict_pct']:5.1f}% "
        f"sil_num={summary['text_sil_num_pct']:5.1f}% | "
        f"AUD eos={summary['audio_orig_eos_pct'] if summary['audio_orig_eos_pct'] is not None else -1:5.1f}% "
        f"orig={summary['audio_orig_strict_pct'] if summary['audio_orig_strict_pct'] is not None else -1:5.1f}% "
        f"swap={summary['audio_swap_strict_pct'] if summary['audio_swap_strict_pct'] is not None else -1:5.1f}% "
        f"sil_ok={summary['audio_sil_clean_pct'] if summary['audio_sil_clean_pct'] is not None else -1:5.1f}% | {time.time()-t0:.1f}s",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# LoopLFM3 (T=2) Audio-Conditioned Text + Speech Trainer (Fit-Only!)
# ---------------------------------------------------------------------------


def train_looplfm3_82(
    full_omni,
    processor,
    fit_all: Sequence[Dict[str, Any]],
    val_nums: Sequence[Dict[str, Any]],
    val_sils: Sequence[Dict[str, Any]],
    fit_speech_targets: Dict[str, torch.Tensor],
    out_dir: Path,
    *,
    device: str = "mps",
    dtype: torch.dtype = torch.bfloat16,
    steps: int = 160,
    grad_accum: int = 4,
    seed: int = 42,
) -> Tuple[Path, Dict[str, Any]]:
    """Train a fresh `loop-lfm3-v1` (T=2) adapter ONLY on `fit`, selecting best checkpoint on `val`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for p in full_omni.parameters():
        p.requires_grad_(False)

    eos_id, stop_ids = _eos_ids_from_omni(full_omni, processor.tokenizer)
    suppress_ids = _suppress_ids_from_omni(full_omni)
    eos_code = int(full_omni.config.audio_eos_code)
    audio_start_id = int(full_omni.config.audio_start_token_id)
    start_emb = (
        full_omni.model.get_input_embeddings()(torch.tensor([[audio_start_id]], dtype=torch.long, device=device))
        .detach()
        .to(dtype=dtype)
    )

    tc = full_omni.config.text_config
    cfg = LoopAdapterConfig(
        hidden_size=int(tc.hidden_size),
        intermediate_size=int(tc.intermediate_size),
        num_hidden_layers=int(tc.num_hidden_layers),
        core_start=6,
        core_end=18,
        default_passes=2,
        max_trained_passes=2,
        entry_rank=32,
        mixer_rank=32,
        use_cross_pass_mixer=True,
        per_pass_conditioning=True,
        core_lora_rank=8,
        core_lora_alpha=16.0,
        coda_lora_rank=8,
        coda_lora_alpha=16.0,
        coda_lora_layers=6,
        norm_eps=float(getattr(tc, "norm_eps", 1e-6)),
    )
    model = LoopedLfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head)
    n_params = sum(p.numel() for p in model.trainable_parameters())
    print(f"\n=== TRAINING LoopLFM3 (T=2) FOR #82 | trainable={n_params/1e6:.2f}M | steps={steps} ===", flush=True)

    # Pre-encode fit audio at 3 loudness views (1.0x, 0.7x, 1.3x) for cross-voice amplitude robustness
    t_enc = time.time()
    fit_pool: List[Dict[str, Any]] = []
    with torch.no_grad():
        for it in fit_all:
            ans_ids = processor.tokenizer.encode(it["gold_zh"], add_special_tokens=False) + [int(eos_id)]
            ans_t = torch.tensor(ans_ids, dtype=torch.long)
            codes = fit_speech_targets[it["gold_zh"]]
            gains = (1.0,) if it["kind"] == "silence" else (1.0, 0.7, 1.3)
            for g in gains:
                wav = (it["audio"] * g).astype(np.float32) if g != 1.0 else it["audio"]
                conv = make_student_conv(wav)
                batch = processor.apply_chat_template(
                    conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
                )
                p_embs = encode_omni_inputs_embeds(full_omni, batch).detach().to("cpu")
                fit_pool.append({
                    "id": it["id"], "kind": it["kind"], "gold_zh": it["gold_zh"],
                    "prompt_embeds": p_embs, "prompt_len": int(p_embs.shape[1]),
                    "target_ids": ans_t, "codes_with_eos": codes,
                })
        # Also add extra silence durations (0.5s, 0.7s, 0.9s, 1.5s, 2.0s) so short silence is well covered
        sil_ans_ids = torch.tensor(processor.tokenizer.encode("无", add_special_tokens=False) + [int(eos_id)], dtype=torch.long)
        sil_codes = fit_speech_targets["无"]
        for d in (0.55, 0.75, 0.95, 1.35, 1.75, 2.05):
            z = np.zeros(int(round(d * 16000)), dtype=np.float32)
            batch = processor.apply_chat_template(
                make_student_conv(z), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
            )
            p_embs = encode_omni_inputs_embeds(full_omni, batch).detach().to("cpu")
            fit_pool.append({
                "id": f"fit_sil_aug_{d}", "kind": "silence", "gold_zh": "无",
                "prompt_embeds": p_embs, "prompt_len": int(p_embs.shape[1]),
                "target_ids": sil_ans_ids, "codes_with_eos": sil_codes,
            })

        # On-Policy T=1 Retention caches (disjoint from UNROUTED_QA_TEST & val/test!)
        ret_text: List[Dict[str, Any]] = []
        for q in TRAIN_RET_TEXT_PROMPTS:
            conv = [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}]
            b = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
            p_embs = encode_omni_inputs_embeds(full_omni, b)
            gids = model.generate_greedy(
                prompt_embeds=p_embs, max_new_tokens=96, stop_token_ids=stop_ids,
                runtime=LoopRuntimeOptions(depth=1), suppress_token_ids=suppress_ids,
            )
            full_t = torch.cat([p_embs, full_omni.model.get_input_embeddings()(torch.tensor([gids + [int(eos_id)]], device=device))], dim=1)
            ret_text.append({"embeds": full_t.detach().to("cpu"), "prompt_len": int(p_embs.shape[1])})

        ret_asr: List[Dict[str, Any]] = []
        for it in fit_all:
            if it["kind"] != "number":
                continue
            conv = [{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": it["audio"]}]}]
            b = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
            p_embs = encode_omni_inputs_embeds(full_omni, b)
            gids = model.generate_greedy(
                prompt_embeds=p_embs, max_new_tokens=24, stop_token_ids=stop_ids,
                runtime=LoopRuntimeOptions(depth=1), suppress_token_ids=suppress_ids,
            )
            if not gids:
                continue
            full_t = torch.cat([p_embs, full_omni.model.get_input_embeddings()(torch.tensor([gids + [int(eos_id)]], device=device))], dim=1)
            ret_asr.append({"embeds": full_t.detach().to("cpu"), "prompt_len": int(p_embs.shape[1])})

        ret_tts: List[Dict[str, Any]] = []
        for sys_p, txt in TRAIN_RET_TTS_PROMPTS:
            conv = [{"role": "system", "content": sys_p}, {"role": "user", "content": txt}]
            b = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
            p_embs = encode_omni_inputs_embeds(full_omni, b)
            # Generate stock T=1 codes
            cache = LoopedLfm3Cache(model.text_config, 1)
            h = model.forward_hidden(inputs_embeds=torch.cat([p_embs, start_emb], dim=1), cache=cache, runtime=LoopRuntimeOptions(depth=1))[:, -1, :][0]
            frames = []
            for _ in range(48):
                fr = full_omni.sample_audio_frame(h, temperature=0.0, top_k=None, repetition_penalty=1.15)
                if bool((fr == eos_code).any().item()):
                    break
                frames.append(fr)
                fe = full_omni.model.get_audio_out_embeds(fr.unsqueeze(0)).unsqueeze(0).to(dtype=dtype)
                h = model.forward_hidden(inputs_embeds=fe, cache=cache, runtime=LoopRuntimeOptions(depth=1))[:, -1, :][0]
            if not frames:
                continue
            eos_fr = torch.full((1, int(full_omni.config.num_codebooks)), eos_code, dtype=torch.long, device=device)
            codes = torch.cat([torch.stack(frames, dim=0), eos_fr], dim=0)
            frame_embs = full_omni.model.get_audio_out_embeds(codes[:-1]).unsqueeze(0).to(dtype=dtype)
            full_e = torch.cat([p_embs, start_emb, frame_embs], dim=1)
            ret_tts.append({"embeds": full_e.detach().to("cpu"), "prompt_len": int(p_embs.shape[1]), "codes": codes.detach().to("cpu")})

    print(
        f"  Encoded pools in {time.time()-t_enc:.1f}s | fit_views={len(fit_pool)} "
        f"ret_text={len(ret_text)} ret_asr={len(ret_asr)} ret_tts={len(ret_tts)}",
        flush=True,
    )

    # Decoupled AdamW parameter groups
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

    gate_lr, bridge_lr, lora_lr = 2.5e-3, 4e-4, 1.8e-4
    optimizer = torch.optim.AdamW([
        {"params": gate_nowd, "lr": gate_lr, "weight_decay": 0.0, "kind": "gate"},
        {"params": bridge_wd, "lr": bridge_lr, "weight_decay": 0.01, "kind": "bridge"},
        {"params": bridge_nowd, "lr": bridge_lr, "weight_decay": 0.0, "kind": "bridge"},
        {"params": lora_wd, "lr": lora_lr, "weight_decay": 0.01, "kind": "lora"},
        {"params": lora_nowd, "lr": lora_lr, "weight_decay": 0.0, "kind": "lora"},
    ])
    warmup = max(8, steps // 10)

    def lr_scale(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    # Pre-encode val prompts for fast checkpoint selection
    val_num_encs = [
        encode_omni_inputs_embeds(
            full_omni,
            processor.apply_chat_template(make_student_conv(it["audio"]), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"),
        ).detach().to("cpu")
        for it in val_nums
    ]
    val_sil_encs = [
        encode_omni_inputs_embeds(
            full_omni,
            processor.apply_chat_template(make_student_conv(it["audio"]), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"),
        ).detach().to("cpu")
        for it in val_sils
    ]

    @torch.no_grad()
    def quick_val_score() -> Dict[str, Any]:
        model.eval()
        rt = LoopRuntimeOptions(depth=2)
        t_ok = 0
        for it, pe in zip(val_nums, val_num_encs):
            toks = model.generate_greedy(
                prompt_embeds=pe.to(device=device, dtype=dtype), max_new_tokens=24,
                stop_token_ids=stop_ids, runtime=rt, suppress_token_ids=suppress_ids,
            )
            txt = processor.tokenizer.decode(toks, skip_special_tokens=True).strip()
            t_ok += int(answer_number(txt) == it["gold_num"])
        s_ok = 0
        for it, pe in zip(val_sils, val_sil_encs):
            toks = model.generate_greedy(
                prompt_embeds=pe.to(device=device, dtype=dtype), max_new_tokens=24,
                stop_token_ids=stop_ids, runtime=rt, suppress_token_ids=suppress_ids,
            )
            txt = processor.tokenizer.decode(toks, skip_special_tokens=True).strip()
            s_ok += int(not mentions_number(txt))
        # Also spot-check speech EOS on 5 val items
        a_eos = 0
        for pe in val_num_encs[:5]:
            cache = LoopedLfm3Cache(model.text_config, 2)
            h = model.forward_hidden(inputs_embeds=torch.cat([pe.to(device=device, dtype=dtype), start_emb], dim=1), cache=cache, runtime=rt)[:, -1, :][0]
            hit = False
            for _ in range(40):
                fr = full_omni.sample_audio_frame(h, temperature=0.0, top_k=None, repetition_penalty=1.2)
                if bool((fr == eos_code).any().item()):
                    hit = True
                    break
                fe = full_omni.model.get_audio_out_embeds(fr.unsqueeze(0)).unsqueeze(0).to(dtype=dtype)
                h = model.forward_hidden(inputs_embeds=fe, cache=cache, runtime=rt)[:, -1, :][0]
            a_eos += int(hit)
        t_acc = 100.0 * t_ok / len(val_nums)
        s_acc = 100.0 * s_ok / len(val_sils)
        a_eos_pct = 100.0 * a_eos / 5.0
        # Composite score strictly on val
        score = t_acc + 0.5 * s_acc + 0.25 * a_eos_pct
        return {"val_text_acc": round(t_acc, 1), "val_sil_clean": round(s_acc, 1), "val_aud_eos5": round(a_eos_pct, 1), "score": round(score, 2)}

    num_pool = [r for r in fit_pool if r["kind"] == "number"]
    sil_pool = [r for r in fit_pool if r["kind"] == "silence"]
    eval_steps = sorted(set([60, 100, 130, steps]))
    best_score = -1e9
    best_dir = out_dir / "best"
    history = []

    for step in range(1, steps + 1):
        model.train()
        sc = lr_scale(step - 1)
        for grp in optimizer.param_groups:
            base = {"gate": gate_lr, "bridge": bridge_lr, "lora": lora_lr}[grp["kind"]]
            grp["lr"] = base * sc
        optimizer.zero_grad(set_to_none=True)

        l_txt_sum, l_aud_sum = 0.0, 0.0
        for mb in range(grad_accum):
            # 80% spoken numbers, 20% silence
            it = random.choice(sil_pool) if (mb == grad_accum - 1 and random.random() < 0.75) else random.choice(num_pool)
            p_embs = it["prompt_embeds"].to(device=device, dtype=dtype)
            p_len = int(it["prompt_len"])

            # 1a) Audio-conditioned Text CE
            tgt = it["target_ids"].to(device=device)
            ans_embs = full_omni.model.get_input_embeddings()(tgt[:-1].unsqueeze(0)).to(dtype=dtype) if tgt.numel() > 1 else torch.empty((1, 0, p_embs.shape[-1]), device=device, dtype=dtype)
            full_t = torch.cat([p_embs, ans_embs], dim=1)
            stem_t = model.compute_stem(inputs_embeds=full_t)
            out_t = model.forward_from_stem(stem_t, depth=2, use_checkpointing=True)[-1]
            logits_t = model.project_logits(out_t[:, p_len - 1 : p_len - 1 + tgt.numel(), :])[0].to(torch.float32)
            loss_txt = F.cross_entropy(logits_t, tgt)

            # 1b) Audio-conditioned 3-pass MaskGIT Speech CE
            codes_t = it["codes_with_eos"].to(device=device, dtype=torch.long)
            in_codes = corrupt_input_codes(codes_t, eos_code, prob=0.08)
            frame_embs = full_omni.model.get_audio_out_embeds(in_codes[:-1]).unsqueeze(0).to(dtype=dtype)
            full_s = torch.cat([p_embs, start_emb, frame_embs], dim=1)
            stem_s = model.compute_stem(inputs_embeds=full_s)
            out_s = model.forward_from_stem(stem_s, depth=2, use_checkpointing=True)[-1]
            h_audio = out_s[0, p_len : p_len + int(codes_t.shape[0]), :]
            loss_aud, _ = compute_3pass_maskgit_loss(full_omni, h_audio, codes_t, eos_code, eos_margin=4.0)

            ((loss_txt + 0.8 * loss_aud) / float(grad_accum)).backward()
            l_txt_sum += float(loss_txt.detach().item()) / float(grad_accum)
            l_aud_sum += float(loss_aud.detach().item()) / float(grad_accum)

        # 2) Every step: On-Policy T=1 Text QA KL + premature-EOS guard
        t_it = random.choice(ret_text)
        t_embs = t_it["embeds"].to(device=device, dtype=dtype)
        t_w = max(0, int(t_it["prompt_len"]) - 1)
        t_stem = model.compute_stem(inputs_embeds=t_embs)
        t1_n = t_stem["t1_normed"]
        t_idx, t_lp = extract_topk_teacher(model, t1_n[:, t_w:, :])
        t_out = model.forward_from_stem(t_stem, depth=2, use_checkpointing=True)[-1]
        t_kl = chunked_sparse_kl(model, t_out[:, t_w:, :], t_idx, t_lp)
        eos_guard = torch.tensor(0.0, device=device)
        if t_out.shape[1] - t_w > 2:
            st_nt = model.project_logits(t_out[:, t_w:-2, :]).to(torch.float32)
            with torch.no_grad():
                t1_nt = model.project_logits(t1_n[:, t_w:-2, :]).to(torch.float32)
                t1_eos = F.log_softmax(t1_nt, dim=-1)[..., int(eos_id)]
            st_eos = F.log_softmax(st_nt, dim=-1)[..., int(eos_id)]
            eos_guard = F.relu(st_eos - t1_eos).pow(2).mean()
        (0.80 * (t_kl + 2.0 * eos_guard)).backward()

        # 3) Every 2nd step: Chinese ASR KL retention + TTS depth retention
        if step % 2 == 0 and ret_asr:
            a_it = random.choice(ret_asr)
            a_embs = a_it["embeds"].to(device=device, dtype=dtype)
            a_w = max(0, int(a_it["prompt_len"]) - 1)
            a_stem = model.compute_stem(inputs_embeds=a_embs)
            a_idx, a_lp = extract_topk_teacher(model, a_stem["t1_normed"][:, a_w:, :])
            a_out = model.forward_from_stem(a_stem, depth=2, use_checkpointing=True)[-1]
            (0.50 * chunked_sparse_kl(model, a_out[:, a_w:, :], a_idx, a_lp)).backward()
        if step % 2 == 1 and ret_tts:
            s_it = random.choice(ret_tts)
            s_embs = s_it["embeds"].to(device=device, dtype=dtype)
            s_stem = model.compute_stem(inputs_embeds=s_embs)
            s_out = model.forward_from_stem(s_stem, depth=2, use_checkpointing=True)[-1]
            skl, smse = speech_depth_retention_loss(full_omni, s_out, s_stem["t1_normed"], int(s_it["prompt_len"]), s_it["codes"])
            (0.40 * skl + 0.15 * smse).backward()

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()

        if step % 20 == 0 or step in eval_steps:
            msg = f"  [step {step:3d}/{steps}] txt_ce={l_txt_sum:.3f} aud_ce={l_aud_sum:.3f} ret_kl={float(t_kl.detach().item()):.3f} ({time.time()-t0:.0f}s)"
            if step in eval_steps:
                v = quick_val_score()
                msg += f" | VAL={v}"
                history.append({"step": step, "txt_ce": round(l_txt_sum, 4), "aud_ce": round(l_aud_sum, 4), **v})
                if v["score"] >= best_score:
                    best_score = v["score"]
                    model.save_adapter(best_dir, extra_meta={"step": step, "val": v, "task": "issue-82"})
            print(msg, flush=True)

    final_dir = out_dir / "final"
    model.save_adapter(final_dir, extra_meta={"step": steps, "task": "issue-82"})
    return best_dir, {"train_seconds": round(time.time() - t0, 1), "trainable_params": n_params, "history": history, "best_dir": str(best_dir)}


# ---------------------------------------------------------------------------
# Native Rust Metal End-to-End Parity Check
# ---------------------------------------------------------------------------


def verify_rust_metal(
    model_dir: Path,
    adapter_dir: Path,
    test_nums: Sequence[Dict[str, Any]],
    test_sils: Sequence[Dict[str, Any]],
    out_dir: Path,
    asr_judge_fn,
) -> List[Dict[str, Any]]:
    """Run native `target/release/lfm3-omni --loop-adapter ... --loop-depth 2` on 5 held-out Breeze items."""
    lfm3_bin = REPO_ROOT / "target/release/lfm3-omni"
    rust_dir = out_dir / "rust_verify"
    rust_dir.mkdir(parents=True, exist_ok=True)
    picks = [
        next(x for x in test_nums if x["id"] == "test_04"),
        next(x for x in test_nums if x["id"] == "test_12"),
        next(x for x in test_nums if x["id"] == "test_47"),
        next(x for x in test_nums if x["id"] == "test_69"),
        test_sils[1],
    ]
    rows = []
    for it in picks:
        wpath = rust_dir / f"in_{it['id']}.wav"
        sf.write(str(wpath), it["audio"], 16000, subtype="FLOAT")
        conv = [{"role": "user", "content": [{"type": "text", "text": STUDENT_INSTRUCTION}, {"type": "audio", "path": str(wpath)}]}]
        cjson = rust_dir / f"conv_{it['id']}.json"
        cjson.write_text(json.dumps(conv, ensure_ascii=False))
        # Text mode
        pt = subprocess.run(
            [
                str(lfm3_bin), "--model", str(model_dir), "--precision", "f16",
                "--loop-adapter", str(adapter_dir), "--loop-depth", "2",
                "--conversation", str(cjson), "--mode", "text", "--max-slots", "48", "--seed", "42",
            ],
            capture_output=True, text=True,
        )
        # Audio mode
        out_wav = rust_dir / f"out_{it['id']}.wav"
        if out_wav.exists():
            out_wav.unlink()
        pa = subprocess.run(
            [
                str(lfm3_bin), "--model", str(model_dir), "--precision", "f16",
                "--loop-adapter", str(adapter_dir), "--loop-depth", "2",
                "--conversation", str(cjson), "--mode", "audio", "--max-slots", "50",
                "--seed", "42", "--audio-temperature", "0.0", "--audio-output", str(out_wav),
            ],
            capture_output=True, text=True,
        )
        hit_eos = "Finished: limit" not in pa.stderr and pa.returncode == 0
        asr_txt, dur_s, rms = "", 0.0, 0.0
        if out_wav.is_file():
            y24, sr = sf.read(str(out_wav), dtype="float32")
            dur_s = round(len(y24) / float(sr), 2)
            rms = round(float(np.sqrt(np.mean(y24 ** 2))) if len(y24) else 0.0, 4)
            y16 = resample_poly(y24, 2, 3).astype(np.float32) if sr == 24000 else y24
            if rms > 1e-4:
                asr_txt = asr_judge_fn(y16)
        row = {
            "id": it["id"], "gold": it["gold_zh"],
            "rust_text": pt.stdout.strip(), "rust_text_rc": pt.returncode,
            "rust_text_ok": (not mentions_number(pt.stdout.strip())) if it["kind"] == "silence" else (answer_number(pt.stdout.strip()) == it["gold_num"]),
            "rust_audio_rc": pa.returncode, "rust_audio_eos": hit_eos,
            "rust_audio_dur_s": dur_s, "rust_audio_rms": rms, "rust_audio_asr": asr_txt,
            "rust_audio_ok": (hit_eos and not mentions_number(asr_txt)) if it["kind"] == "silence" else (hit_eos and answer_number(asr_txt) == it["gold_num"]),
        }
        rows.append(row)
        print(f"  [RUST {it['id']:11s} gold={it['gold_zh']:3s}] text={row['rust_text']!r} (ok={row['rust_text_ok']}) | audio eos={hit_eos} dur={dur_s}s asr={asr_txt!r} (ok={row['rust_audio_ok']})", flush=True)
    return rows


def paired_vs_stock(cand: Dict[str, Any], stock: Dict[str, Any]) -> Dict[str, Any]:
    td_orig = [float(c["strict_ok"]) - float(b["strict_ok"]) for c, b in zip(cand["text_orig_rows"], stock["text_orig_rows"])]
    td_swap = [float(c["strict_ok"]) - float(b["strict_ok"]) for c, b in zip(cand["text_swap_rows"], stock["text_swap_rows"])]
    td_sil = [float(c["clean"]) - float(b["clean"]) for c, b in zip(cand["text_sil_rows"], stock["text_sil_rows"])]
    ad_orig = [float(c["strict_ok"]) - float(b["strict_ok"]) for c, b in zip(cand["audio_orig_rows"], stock["audio_orig_rows"])]
    return {
        "text_orig_delta_pp": round(100.0 * float(np.mean(td_orig)), 2),
        "text_orig_p": round(paired_sign_flip_p(td_orig), 5),
        "text_swap_delta_pp": round(100.0 * float(np.mean(td_swap)), 2),
        "text_swap_p": round(paired_sign_flip_p(td_swap), 5),
        "text_sil_delta_pp": round(100.0 * float(np.mean(td_sil)), 2),
        "text_sil_p": round(paired_sign_flip_p(td_sil), 5),
        "audio_orig_delta_pp": round(100.0 * float(np.mean(ad_orig)), 2),
        "audio_orig_p": round(paired_sign_flip_p(ad_orig), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Issue #82 Head-to-Head: ReKeyBank vs LoopLFM3 vs Combined")
    ap.add_argument("--model", type=str, default=str(Path.home() / "models/LiquidAI/LFM3-Omni-2B"))
    ap.add_argument("--breeze-bin", type=Path, default=REPO_ROOT / "target/release/breeze-tts")
    ap.add_argument("--breeze-model", type=Path, default=REPO_ROOT / "models/Breeze-TTS-2")
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts/looplfm3/basersi_number_82")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--rank", type=int, default=48)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    dtype = torch.bfloat16

    # 1. Load cached dataset & build fit speech targets
    lab_t1 = LoopLfm3BaseRsiLab(args.model, adapter_path=None, depth=1, device=device, dtype=dtype)
    tlab = LoopLfm3TtsLab(lab_t1)
    ds = build_datasets(lab_t1, tlab, args.output_dir / "audio", args.breeze_bin, args.breeze_model)
    fit_nums, val_nums, test_nums = ds["numbers"]["fit"], ds["numbers"]["val"], ds["numbers"]["test"]
    fit_sils, val_sils, test_sils = ds["silence"]["fit"], ds["silence"]["val"], ds["silence"]["test"]
    fit_all = list(fit_nums) + list(fit_sils)

    fit_speech_targets = build_or_load_fit_speech_targets(tlab, fit_all, args.output_dir / "fit_speech_targets.pt")
    audio_start_id = int(lab_t1.full_omni.config.audio_start_token_id)
    start_emb_t1 = lab_t1.full_omni.model.get_input_embeddings()(torch.tensor([[audio_start_id]], device=device)).detach().to(dtype=dtype)

    # 2. Arm 1: T1_stock (Text + Audio + Retention)
    print("\n================ ARM 1: T1_stock ================", flush=True)
    arm1 = eval_arm_full(lab_t1, start_emb_t1, test_nums, test_sils, tag="ARM1_T1_stock")
    arm1_ret = eval_unrouted_retention(lab_t1, UNROUTED_QA_TEST, test_nums[:6], tag="ARM1_T1_stock_ret")

    # 3. Arm 2: ReKeyBank_T1 (zero-backprop 24-layer H3_privileged ReKeyBank, Text + Audio!)
    print("\n================ ARM 2: ReKeyBank_T1 (zero-backprop) ================", flush=True)
    # Fit 2-round H3_privileged ReKeyBank cleanly on fit + val
    val_s_res = eval_number_split(lab_t1, val_nums, val_sils, lambda it, wav: make_student_conv(wav), tag="VAL_student_ref")
    test_s_res = eval_number_split(lab_t1, test_nums, test_sils, lambda it, wav: make_student_conv(wav), tag="TEST_student_ref")
    # Reuse helper to fit & select gamma, then evaluate full Text+Audio
    target_steps_24 = lab_t1.step_indices_for_scope("unrolled_all")
    eos = int(lab_t1.eos_id)
    fit_enc_s = [lab_t1.encode_conv(make_student_conv(it["audio"])) for it in fit_all]
    fit_enc_t = [lab_t1.encode_conv(make_h3_privileged(it, it["audio"])) for it in fit_all]
    val_all = list(val_nums) + list(val_sils)
    val_enc_s = [lab_t1.encode_conv(make_student_conv(it["audio"])) for it in val_all]
    val_enc_t = [lab_t1.encode_conv(make_h3_privileged(it, it["audio"])) for it in val_all]

    def fit_h3_rekey_on_lab(lab: LoopLfm3BaseRsiLab, scope_steps: Sequence[int], label: str) -> Tuple[ReKeyBank, float]:
        f_es = [lab.encode_conv(make_student_conv(it["audio"])) for it in fit_all]
        f_et = [lab.encode_conv(make_h3_privileged(it, it["audio"])) for it in fit_all]
        v_es = [lab.encode_conv(make_student_conv(it["audio"])) for it in val_all]
        v_et = [lab.encode_conv(make_h3_privileged(it, it["audio"])) for it in val_all]
        f_tg, f_sg = [], []
        for i, it in enumerate(fit_all):
            t_txt, t_ids = lab.generate_greedy(f_et[i], max_new_tokens=24)
            _, s_ids = lab.generate_greedy(f_es[i], max_new_tokens=24)
            ok = (not mentions_number(t_txt)) if it["kind"] == "silence" else (answer_number(t_txt) == it["gold_num"])
            f_tg.append((list(t_ids) if ok else lab.tokenizer.encode(it["gold_zh"], add_special_tokens=False)) + [int(lab.eos_id)])
            f_sg.append(list(s_ids) + [int(lab.eos_id)])
        v_triples = []
        for i, it in enumerate(val_all):
            t_txt, t_ids = lab.generate_greedy(v_et[i], max_new_tokens=24)
            ok = (not mentions_number(t_txt)) if it["kind"] == "silence" else (answer_number(t_txt) == it["gold_num"])
            g = list(t_ids) if (ok and t_ids) else lab.tokenizer.encode(it["gold_zh"], add_special_tokens=False)
            v_triples.append((v_es[i], v_et[i], g + [int(lab.eos_id)]))
        unr_convs = [
            [{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": it["audio"]}]}]
            for it in fit_nums[:12]
        ] + [[{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}] for _, q, _ in UNROUTED_QA_VAL]
        unr_encs = [lab.encode_conv(c) for c in unr_convs]
        unr_gens = [list(lab.generate_greedy(e, max_new_tokens=24)[1]) + [int(lab.eos_id)] for e in unr_encs]
        v_unr_convs = [
            [{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": it["audio"]}]}]
            for it in val_nums[:6]
        ] + [[{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}] for _, q, _ in UNROUTED_QA_VAL]
        v_unr_triples = []
        for c in v_unr_convs:
            e = lab.encode_conv(c)
            _, gi = lab.generate_greedy(e, max_new_tokens=24)
            v_unr_triples.append((e, e, list(gi) + [int(lab.eos_id)]))
        keys = [lab.capture_key_inputs(f_es[i], f_sg[i], target_steps=scope_steps, routed=True, seed=100 + i) for i in range(len(fit_all))]
        keys += [lab.capture_key_inputs(unr_encs[i], unr_gens[i], target_steps=scope_steps, routed=False, seed=500 + i) for i in range(len(unr_encs))]
        pool = []
        for i, it in enumerate(fit_all):
            for tag_s, gids in (("teacher", f_tg[i]), ("student_r0", f_sg[i])):
                r = lab.capture_regap_one(f_es[i], f_et[i], gids, target_steps=scope_steps)
                r["row_id"] = it["id"]
                pool.append(r)
        t_lp, u_lp = None, None
        best_b, best_g, best_obj = None, 0.0, float("inf")
        for rd in (1, 2):
            if rd == 2 and best_b is not None and best_g > 0.0:
                lab.set_bank(best_b, best_g)
                for i, it in enumerate(fit_all):
                    _, gi = lab.generate_greedy(f_es[i], max_new_tokens=24)
                    lab.set_bank(None, 0.0)
                    r = lab.capture_regap_one(f_es[i], f_et[i], list(gi) + [int(lab.eos_id)], target_steps=scope_steps)
                    r["row_id"] = it["id"]
                    pool.append(r)
                    lab.set_bank(best_b, best_g)
                lab.set_bank(None, 0.0)
            b = fit_rekey_bank(pool, keys, scope_steps, rank=args.rank, use_route_key=True)
            for g in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
                lab.set_bank(b if g > 0 else None, g)
                k1, t_lp = lab.eval_teacher_student_kl(v_triples, teacher_logps=t_lp)
                k2, u_lp = lab.eval_teacher_student_kl(v_unr_triples, teacher_logps=u_lp)
                obj = k1 + 0.5 * k2
                if obj < best_obj:
                    best_obj, best_b, best_g = obj, b, g
            lab.set_bank(None, 0.0)
            print(f"  [{label} round {rd}] best_gamma={best_g} best_obj={best_obj:.4f}", flush=True)
        assert best_b is not None
        return best_b, float(best_g)

    bank_24, gamma_24 = fit_h3_rekey_on_lab(lab_t1, target_steps_24, "ReKeyBank_T1_24")
    lab_t1.set_bank(bank_24, gamma_24)
    arm2 = eval_arm_full(lab_t1, start_emb_t1, test_nums, test_sils, tag=f"ARM2_ReKeyBank_T1_g{gamma_24}")
    arm2_ret = eval_unrouted_retention(lab_t1, UNROUTED_QA_TEST, test_nums[:6], tag="ARM2_ReKeyBank_T1_ret")
    lab_t1.set_bank(None, 0.0)

    # Free T1 lab before training LoopLFM3 to keep MPS unified memory lean
    full_omni_train = lab_t1.full_omni
    processor_train = lab_t1.processor
    del lab_t1, tlab, bank_24
    gc.collect()
    _clear_device_cache(device)

    # 4. Train LoopLFM3 (T=2) adapter on fit ONLY
    adapter_out = args.output_dir / "loop_adapter_82"
    best_adapter_dir, train_meta = train_looplfm3_82(
        full_omni_train, processor_train, fit_all, val_nums, val_sils,
        fit_speech_targets, adapter_out, device=device, dtype=dtype, steps=args.steps,
    )
    del full_omni_train, processor_train
    gc.collect()
    _clear_device_cache(device)

    # 5. Load trained LoopLFM3 (T=2) into BaseRSI Lab for Arms 3, 4, 5
    lab_t2 = LoopLfm3BaseRsiLab(args.model, adapter_path=str(best_adapter_dir), depth=2, device=device, dtype=dtype)
    start_emb_t2 = lab_t2.full_omni.model.get_input_embeddings()(torch.tensor([[audio_start_id]], device=device)).detach().to(dtype=dtype)

    print("\n================ ARM 3: LoopLFM3_T2 ================", flush=True)
    arm3 = eval_arm_full(lab_t2, start_emb_t2, test_nums, test_sils, tag="ARM3_LoopLFM3_T2")
    arm3_ret = eval_unrouted_retention(lab_t2, UNROUTED_QA_TEST, test_nums[:6], tag="ARM3_LoopLFM3_T2_ret")

    print("\n================ ARM 4: LoopLFM3_T2_anchor_only (Causal Ablation) ================", flush=True)
    arm4 = eval_arm_full(lab_t2, start_emb_t2, test_nums, test_sils, tag="ARM4_LoopLFM3_anchor", anchor_only=True)

    print("\n================ ARM 5: LoopLFM3_T2 + ReKeyBank_36 ================", flush=True)
    steps_36 = lab_t2.step_indices_for_scope("unrolled_all")
    bank_36, gamma_36 = fit_h3_rekey_on_lab(lab_t2, steps_36, "LoopLFM3_plus_ReKey_36")
    if gamma_36 > 0.0:
        lab_t2.set_bank(bank_36, gamma_36)
    arm5 = eval_arm_full(lab_t2, start_emb_t2, test_nums, test_sils, tag=f"ARM5_Loop_ReKey36_g{gamma_36}")
    arm5_ret = eval_unrouted_retention(lab_t2, UNROUTED_QA_TEST, test_nums[:6], tag="ARM5_Loop_ReKey36_ret")
    lab_t2.set_bank(None, 0.0)

    # 6. Native Rust Metal Verification on 5 held-out Breeze-TTS items
    print("\n================ NATIVE RUST METAL VERIFY (`lfm3-omni --loop-adapter`) ================", flush=True)
    rust_rows = verify_rust_metal(
        Path(args.model), best_adapter_dir, test_nums, test_sils, args.output_dir,
        asr_judge_fn=lambda y16: frozen_t1_asr(lab_t2, y16),
    )

    # 7. Head-to-head paired statistics & ADR-0009 ruling
    p_rekey = paired_vs_stock(arm2, arm1)
    p_loop = paired_vs_stock(arm3, arm1)
    p_comb = paired_vs_stock(arm5, arm1)
    # Direct LoopLFM3 vs ReKeyBank_T1 paired diff
    loop_vs_rekey_txt = [float(l["strict_ok"]) - float(r["strict_ok"]) for l, r in zip(arm3["text_orig_rows"], arm2["text_orig_rows"])]
    loop_vs_rekey_aud = [float(l["strict_ok"]) - float(r["strict_ok"]) for l, r in zip(arm3["audio_orig_rows"], arm2["audio_orig_rows"])]
    comb_vs_loop_txt = [float(c["strict_ok"]) - float(l["strict_ok"]) for c, l in zip(arm5["text_orig_rows"], arm3["text_orig_rows"])]

    comparison = {
        "rekey_vs_stock": p_rekey,
        "loop_vs_stock": p_loop,
        "combined_vs_stock": p_comb,
        "loop_minus_rekey_text_pp": round(100.0 * float(np.mean(loop_vs_rekey_txt)), 2),
        "loop_minus_rekey_text_p": round(paired_sign_flip_p(loop_vs_rekey_txt), 5),
        "loop_minus_rekey_audio_pp": round(100.0 * float(np.mean(loop_vs_rekey_aud)), 2),
        "loop_minus_rekey_audio_p": round(paired_sign_flip_p(loop_vs_rekey_aud), 5),
        "combined_minus_loop_text_pp": round(100.0 * float(np.mean(comb_vs_loop_txt)), 2),
        "combined_minus_loop_text_p": round(paired_sign_flip_p(comb_vs_loop_txt), 5),
        "gamma_rekey_t1": gamma_24,
        "gamma_rekey_t2_36": gamma_36,
    }

    report = {
        "task": "issue-82-head-to-head-rekey-vs-looplfm3",
        "scope_note": (
            "Synthetic cross-voice A/B on identical disjoint splits (fit=LFM3-female, val=LFM3-male, test=Breeze-TTS-2). "
            "Does NOT replace unseen real human speaker evaluation or formal #90 blind holdout."
        ),
        "train_meta": train_meta,
        "arms": {
            "T1_stock": {"eval": arm1, "retention": arm1_ret},
            "ReKeyBank_T1": {"gamma": gamma_24, "eval": arm2, "retention": arm2_ret},
            "LoopLFM3_T2": {"adapter_dir": str(best_adapter_dir), "eval": arm3, "retention": arm3_ret},
            "LoopLFM3_T2_anchor_only": {"eval": arm4},
            "LoopLFM3_T2_plus_ReKeyBank_36": {"gamma": gamma_36, "eval": arm5, "retention": arm5_ret},
        },
        "paired_comparison": comparison,
        "rust_metal_verify": rust_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_json = args.output_dir / "head_to_head_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"\n================ HEAD-TO-HEAD COMPLETE ({report['elapsed_s']}s) ================", flush=True)
    print(json.dumps(comparison, ensure_ascii=False, indent=2), flush=True)
    print(f"Report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
