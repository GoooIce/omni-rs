#!/usr/bin/env python3
"""Step 2 (V18): Two-Stage Decoupled Fusion Trainer (V17 Arm K2 Acoustic Base + V13a-v2 Listening Base).

Starting line (strictly verified):
  - Base: unmodified Stock `LFM3-Omni-2B`
  - `DepthDecoder` (83.9M, 64 tensors): replaced with `V17 Arm K2` best weights (4.30 native Mandarin base!)
  - `AudioProjector` (5.77M, 6 tensors): loaded from `V13a-v2` best and 100% FROZEN throughout
  - `LM LoRA` (r=32, alpha=64, 142 linear layers): warm-started from `V13a-v2` listening base
  - Starting-line audit: `E09` streaming ASR == 0.1250 (0 Korean), DD diff vs V17 K2 == 0.0, vs Stock > 0.0

ZERO Stock audio replay! All speech targets & anchors come strictly from 8-10h Kokoro zf_039 (V18 dataset).

Two stages (total 3,000 steps, grad_accum=4):
  - Stage 2a (600 steps, bridge warmup):
      * 100% FROZEN `V17 K2 DepthDecoder` (0 trainable DD params) + FROZEN `AudioProjector`
      * Trains `LM LoRA r=32` (`lm_lr = 6.0e-5`, warmup 60, cosine) + `Subspace SIGReg (0.02)` on LM->DD latents
        + `ListenerCrossModalOPFHead (0.25)` + Frozen-Stock pure-text KL (`13%` text QA, `0.85 KL + 0.15 CE`)
  - Stage 2b (2,400 steps, joint refinement from Stage 2a best):
      * Keeps `LM LoRA r=32` (`lm_lr = 5.0e-5`, warmup 80, cosine) + `Subspace SIGReg (0.02)` + `ListenerOPF (0.25)`
      * Unfreezes `r=32, alpha=64` LoRA on the 22 `DepthDecoder` linear layers on top of `V17 K2` (`dd_lr = 1.2e-5`),
        with `V17 K2` `depth_embeddings` 100% FROZEN and explicit L2 anchor (`5e-3`) pulling DD LoRA back to V17 K2 origin!
      * Dual guardrails every 500 steps: Kokoro-style `audio` mode 4-sent CER < 0.05 & MFCC/LogMel cos vs K0 >= 0.994;
        diagnostic `TTS01-05` interleaved probe every 1,000 steps.
      * Final checkpoint verifies 7/7 pure-text QA + E09 streaming ASR (0 Korean), saving compact
        `lm_adapter.safetensors`, `audio_projector.safetensors`, and `depth_decoder.safetensors` (V17 K2 + merged DD LoRA).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1_zh_qa_dataset import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT, _normalize_text
from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from build_v16_arma2_scaled_dataset import DEFAULT_CANARY_META, build_extended_leakage_guard
from build_v16_arma_dataset import ADVICE_TEXT, OFFICIAL_TTS_ZH_FEMALE, WEATHER_TEXT, check_text_leakage
from build_v17_kokoro_deaccent_dataset import KOKORO_CACHE_SNAP, KOKORO_VOICE_PT, S01_TO_S10
from duplex_jepa_opf import (
    DuplexOpfConfig,
    ListenerCrossModalOPFHead,
    extract_listener_16_states,
    forward_hidden_with_tap,
)
from eval_stage1_zh_qa import classify_qa_response
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, MODEL_DIR, _extract_valid_frames
from eval_v13a_midpoint import extract_pre_projector_stream_768, run_nothink_audio_text_gen, run_nothink_text_qa
from eval_v17_kokoro_deaccent import (
    KOKORO_VENV_PY,
    cosine_sim,
    extract_acoustic_profile,
    read_wav_24k_f32,
)
from eval_zh_duplex import normalize_zh_for_cer, zh_cer
import local_hooks as LH
import run_diag as RD
from train_stage1b_interleaved import _sha256_file
from train_v13a_listener import verify_audio_projector_stock_schema
from train_v13a_v2_distill import kl_distill_logits
from train_v16_arma import ArmAPromptBuilder, _depth_decoder_max_abs_diff
from train_v17_kokoro_deaccent import SubspaceSIGReg
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V13A_V2_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a_v2" / "best"
DEFAULT_V17_K2_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent" / "ckpt_arm_k2" / "best"
DEFAULT_V18_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18_kokoro_duplex" / "dataset"
DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18_kokoro_duplex"

# Spec mix: open_sqa 26% + base_sqa 12% + interleaved_tts 14% + kokoro_official_audio_tts 16%
#         + speech_asr 16% (7+5+4) + text_qa 13% + human_nothink_mixed_bridge 3% = 100%
V18_POOL_WEIGHTS: Dict[str, float] = {
    "open_sqa": 0.26,
    "base_sqa": 0.12,
    "interleaved_tts": 0.14,
    "kokoro_official_audio_tts": 0.16,
    "asr_base_minimax": 0.07,
    "asr_mm": 0.05,
    "asr_human": 0.04,
    "text_qa": 0.13,
    "human_nothink_mixed_bridge": 0.03,
}
assert abs(sum(V18_POOL_WEIGHTS.values()) - 1.0) < 1e-6

KOKORO_PROBE_4: List[Tuple[str, str]] = [
    ("weather", WEATHER_TEXT),
    ("advice", ADVICE_TEXT),
    ("TTS01", FIXED_TTS_OOD_SENTENCES[0][1]),
    ("TTS02", FIXED_TTS_OOD_SENTENCES[1][1]),
]


def ensure_k0_probe4_profiles(cache_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Ensure K0 (Kokoro zf_039) reference acoustic profiles exist for the 4 training guardrail sentences."""
    import subprocess

    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [(t, s) for t, s in KOKORO_PROBE_4 if not (cache_dir / f"K0_{t}.wav").is_file()]
    if missing:
        code = f"""
import json, wave, numpy as np, torch
from pathlib import Path
from kokoro import KModel, KPipeline
d = Path({json.dumps(str(cache_dir))})
items = json.loads({json.dumps(json.dumps(missing, ensure_ascii=False))})
m = KModel(repo_id="hexgrad/Kokoro-82M-v1.1-zh", config={json.dumps(str(KOKORO_CACHE_SNAP / "config.json"))}, model={json.dumps(str(KOKORO_CACHE_SNAP / "kokoro-v1_1-zh.pth"))}).to("cpu").eval()
p = KPipeline(lang_code="z", repo_id="hexgrad/Kokoro-82M-v1.1-zh", model=m, device="cpu")
vp = {json.dumps(str(KOKORO_VOICE_PT))}
for tag, txt in items:
    torch.manual_seed(42)
    ch = [a.detach().cpu().numpy() for _, _, a in p(txt, voice=vp, speed=1.0) if a is not None]
    pcm = np.clip(np.concatenate(ch), -1.0, 1.0)
    with wave.open(str(d / f"K0_{{tag}}.wav"), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)
        wf.writeframes((pcm * 32767.0).astype("<i2").tobytes())
"""
        res = subprocess.run([str(KOKORO_VENV_PY), "-c", code], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed K0 probe4 synth:\n{res.stderr}")
    return {t: extract_acoustic_profile(read_wav_24k_f32(cache_dir / f"K0_{t}.wav"), s) for t, s in KOKORO_PROBE_4}


def load_v18_datasets(
    v18_dataset_dir: Path,
    v13_dataset_dir: Path,
    base_dataset_dir: Path,
    canary_meta_path: Path,
    seed: int,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, Any]],
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    Dict[str, Any],
]:
    def _load(p: Path) -> List[Dict[str, Any]]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    sqa_train = _load(v18_dataset_dir / "v18_sqa_train.jsonl")
    sqa_val = _load(v18_dataset_dir / "v18_sqa_val.jsonl")
    tts_train = _load(v18_dataset_dir / "v18_tts_train.jsonl")
    tts_val = _load(v18_dataset_dir / "v18_tts_val.jsonl")

    mm_train = _load(v13_dataset_dir / "minimind_train.jsonl")
    hum_devnas = _load(v13_dataset_dir / "human_disjoint.jsonl")
    base_train = _load(base_dataset_dir / "train.jsonl")
    base_val = _load(base_dataset_dir / "val.jsonl")

    enc_cache: Dict[str, torch.Tensor] = {}
    enc_cache.update(torch.load(base_dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "minimind_5k_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "human_disjoint_enc_cache.pt", map_location="cpu", weights_only=True))

    # ONLY Kokoro zf_039 12-codebook targets — ZERO Stock audio targets!
    codec_cache: Dict[str, torch.Tensor] = torch.load(
        v18_dataset_dir / "v18_kokoro_codec_cache.pt", map_location="cpu", weights_only=True
    )

    exact_norms, banned_subs, bench_norms = build_extended_leakage_guard(canary_meta_path)
    for _, s_txt in S01_TO_S10:
        exact_norms.add(_normalize_text(s_txt))
        zt = normalize_zh_for_cer(s_txt)
        if len(zt) >= 7:
            bench_norms.append(zt)

    pools: Dict[str, List[Dict[str, Any]]] = {k: [] for k in V18_POOL_WEIGHTS}
    human_pool: List[Dict[str, Any]] = []

    for r in sqa_train:
        row = {
            "id": r["id"],
            "task": "speech_qa_nothink",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": r["codec_id"],
            "source": r.get("source", r["kind"]),
        }
        if r["kind"] == "open_sqa":
            pools["open_sqa"].append(row)
        else:
            pools["base_sqa"].append(row)

        pools["interleaved_tts"].append({
            "id": f"itts_{r['id']}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": r["codec_id"],
        })
        pools["kokoro_official_audio_tts"].append({
            "id": f"katts_{r['id']}",
            "task": "official_audio_tts",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
            "asst_codec_id": r["codec_id"],
        })
        pools["text_qa"].append({
            "id": f"tqa_{r['id']}",
            "task": "text_qa",
            "clip_id": None,
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    for r in tts_train:
        reps = 3 if r.get("is_backchannel") else 2
        for rep_i in range(reps):
            pools["interleaved_tts"].append({
                "id": f"itts_{rep_i}_{r['id']}",
                "task": "zh_tts_interleaved",
                "clip_id": None,
                "user_text": r["assistant_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": TTS_INTERLEAVED_ZH_SYS,
                "asst_codec_id": r["codec_id"],
            })
            pools["kokoro_official_audio_tts"].append({
                "id": f"katts_{rep_i}_{r['id']}",
                "task": "official_audio_tts",
                "clip_id": None,
                "user_text": r["assistant_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
                "asst_codec_id": r["codec_id"],
            })

    # ASR & text_qa guardrails (strictly filtered against all benchmarks + S01-S10)
    for r in mm_train:
        ut = str(r.get("user_text") or "")
        if check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is not None:
            continue
        pools["asr_mm"].append({
            "id": f"v18_asr_{r['clip_id']}",
            "task": "speech_asr",
            "clip_id": r["clip_id"],
            "user_text": ut,
            "assistant_text": ut,
            "system_prompt": ASR_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    for r in hum_devnas:
        ut = str(r.get("user_text") or "")
        if check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is not None:
            continue
        hr = {
            "id": f"v18_hasr_{r['clip_id']}",
            "task": "speech_asr",
            "clip_id": r["clip_id"],
            "user_text": ut,
            "assistant_text": ut,
            "system_prompt": ASR_SYSTEM_PROMPT,
            "asst_codec_id": None,
        }
        pools["asr_human"].append(hr)
        human_pool.append(hr)

    for r in base_train:
        t = str(r["task"])
        ut = str(r.get("user_text") or "")
        at = str(r.get("assistant_text") or "")
        if (
            check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is not None
            or check_text_leakage(at, exact_norms, banned_subs, bench_norms) is not None
        ):
            continue
        if t == "speech_asr":
            row = dict(r)
            if row.get("source") == "human_duplex_corpus_asr":
                pools["asr_human"].append(row)
                human_pool.append(row)
            else:
                pools["asr_base_minimax"].append(row)
        elif t == "text_qa":
            pools["text_qa"].append(dict(r))

    for hr in human_pool:
        pools["human_nothink_mixed_bridge"].append({
            "id": f"v18_hbr_{hr['clip_id']}",
            "task": "human_nothink_mixed_bridge",
            "clip_id": hr["clip_id"],
            "user_text": hr["user_text"],
            "assistant_text": "",
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    # Held-out val set (40 SQA + 40 TTS in both interleaved & kokoro audio + base ASR)
    val_rows: List[Dict[str, Any]] = []
    for r in sqa_val:
        val_rows.append({
            "id": r["id"],
            "task": "speech_qa_nothink",
            "val_group": "v18_sqa",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": r["codec_id"],
        })
    for r in tts_val:
        val_rows.append({
            "id": f"val_itts_{r['id']}",
            "task": "zh_tts_interleaved",
            "val_group": "v18_tts_interleaved",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": r["codec_id"],
        })
        val_rows.append({
            "id": f"val_katts_{r['id']}",
            "task": "official_audio_tts",
            "val_group": "v18_kokoro_audio",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
            "asst_codec_id": r["codec_id"],
        })
    for r in base_val:
        if r.get("task") == "speech_asr":
            ut = str(r.get("user_text") or "")
            if check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is None:
                row = dict(r)
                row["val_group"] = "base_asr"
                val_rows.append(row)

    rng = random.Random(seed)
    for k in pools:
        rng.shuffle(pools[k])
    stats = {
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "val_counts": {vg: sum(1 for r in val_rows if r["val_group"] == vg) for vg in sorted(set(r["val_group"] for r in val_rows))},
        "sampling_weights": V18_POOL_WEIGHTS,
    }
    return pools, val_rows, enc_cache, codec_cache, stats


def compute_v18_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: ArmAPromptBuilder,
    sigreg_fn: SubspaceSIGReg,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float,
    eos_frame_weight: float,
    cb0_weight: float,
    sigreg_weight: float,
    kl_temp: float,
    sqa_kl_alpha: float,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]],
    lam_listener_opf: float,
    tap_layer_idx: int,
    rng_gen: Optional[torch.Generator] = None,
    update_opf_bank: bool = True,
) -> Dict[str, Any]:
    task = str(row["task"])
    embed_layer = full_omni.language_model.embed_tokens
    n_audio_in = 0
    enc_768: Optional[torch.Tensor] = None
    if row.get("clip_id"):
        enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        n_audio_in = int(enc_768.shape[0])

    asst_frames = codec_cache[str(row["asst_codec_id"])] if row.get("asst_codec_id") else None
    input_ids_list, labels_list, audio_in_start, prompt_end, audio_out_codes = builder.build_nothink_example(
        row, n_audio_in=n_audio_in, asst_frames=asst_frames
    )

    ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    labels_t = torch.tensor([labels_list], dtype=torch.long, device=device)

    with torch.no_grad():
        inputs_embeds = embed_layer(ids_t).clone()
        if enc_768 is not None and audio_in_start is not None:
            audio_in_embeds = full_omni.model.audio_projector(enc_768).to(dtype=inputs_embeds.dtype)
            inputs_embeds[0, audio_in_start : audio_in_start + n_audio_in] = audio_in_embeds
        if audio_out_codes is not None:
            codes_dev = audio_out_codes.to(device=device)
            audio_out_embeds = full_omni.model.get_audio_out_embeds(codes_dev).to(dtype=inputs_embeds.dtype)
            out_pos = (ids_t[0] == builder.audio_out_token_id).nonzero(as_tuple=False).squeeze(-1)
            inputs_embeds[0, out_pos] = audio_out_embeds
        else:
            codes_dev = None
            out_pos = None

    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    if listener_opf is not None and audio_in_start is not None:
        h_tap, hidden = forward_hidden_with_tap(
            lora_wrapper, inputs_embeds=inputs_embeds, attention_mask=attn_mask, tap_layer_idx=tap_layer_idx
        )
    else:
        h_tap = None
        hidden = lora_wrapper.forward_hidden(
            inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
        )

    shift_labels = labels_t[:, 1:]
    valid_mask = shift_labels[0] != -100
    sup_hidden = hidden[0, :-1][valid_mask]
    sup_targets = shift_labels[0][valid_mask]
    s_logits = full_omni.lm_head(sup_hidden).float()
    ce_loss = F.cross_entropy(s_logits, sup_targets)

    kl_loss_val: Optional[float] = None
    if task == "speech_qa_nothink" and sqa_kl_alpha > 0.0:
        ans_tok_ids = builder.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False)
        n_ans = len(ans_tok_ids)
        if n_ans > 0 and sup_targets.shape[0] >= (1 + n_ans):
            txt_p = builder._get_text_prompt_ids(str(row["system_prompt"]), str(row["user_text"]), enable_thinking=False)
            txt_plen = len(txt_p)
            txt_ids = torch.tensor([txt_p + ans_tok_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                t_emb = embed_layer(txt_ids)
                t_mask = torch.ones((1, txt_ids.shape[1]), dtype=torch.long, device=device)
                lora_wrapper._set_lora_enabled(False)
                h_t = lora_wrapper.forward_hidden(
                    inputs_embeds=t_emb, attention_mask=t_mask, past_key_values=None, use_checkpointing=False
                )
                t_logits = full_omni.lm_head(h_t[0, txt_plen - 1 : -1]).float()
                lora_wrapper._set_lora_enabled(True)
            kl_ans = kl_distill_logits(s_logits[1 : 1 + n_ans], t_logits, temperature=kl_temp)
            kl_loss_val = float(kl_ans.detach().item())
            text_loss = (1.0 - sqa_kl_alpha) * ce_loss + sqa_kl_alpha * kl_ans
        else:
            text_loss = ce_loss
    elif task == "text_qa":
        with torch.no_grad():
            lora_wrapper._set_lora_enabled(False)
            h_t = lora_wrapper.forward_hidden(
                inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
            )
            t_logits = full_omni.lm_head(h_t[0, :-1][valid_mask]).float()
            lora_wrapper._set_lora_enabled(True)
        kl_txt = kl_distill_logits(s_logits, t_logits, temperature=kl_temp)
        kl_loss_val = float(kl_txt.detach().item())
        text_loss = 0.85 * kl_txt + 0.15 * ce_loss
    elif task == "official_audio_tts":
        text_loss = 0.10 * ce_loss
    else:
        text_loss = ce_loss

    total_loss = text_loss
    audio_loss_val: Optional[float] = None
    sigreg_val: Optional[float] = None
    if codes_dev is not None and out_pos is not None and int(codes_dev.shape[0]) > 0:
        n_frames = int(codes_dev.shape[0])
        latents = hidden[0, out_pos - 1].to(dtype=dtype)
        if rng_gen is not None:
            ratio = torch.rand((n_frames, 1), generator=rng_gen).to(device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), generator=rng_gen).to(device=device) < ratio
        else:
            ratio = torch.rand((n_frames, 1), device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), device=device) < ratio
        masked |= ~masked.any(-1, keepdim=True)
        is_eos_row = (codes_dev == builder.audio_eos_code).all(-1, keepdim=True)
        masked |= is_eos_row

        dd_logits = full_omni.model.depth_decoder(latents, codes_dev, masked)
        per_cb_loss = F.cross_entropy(dd_logits.transpose(1, 2).float(), codes_dev, reduction="none")
        cb_w = torch.ones((1, builder.num_codebooks), device=device, dtype=torch.float32)
        cb_w[0, 0] = float(cb0_weight)
        eos_w = torch.where(is_eos_row, float(eos_frame_weight), 1.0)
        weights = masked.float() * cb_w * eos_w
        audio_loss = (per_cb_loss * weights).sum() / weights.sum().clamp_min(1.0)
        audio_loss_val = float(audio_loss.detach().item())
        total_loss = total_loss + float(audio_loss_weight) * audio_loss

        if sigreg_weight > 0.0:
            sr = sigreg_fn(latents)
            sigreg_val = float(sr.detach().item())
            total_loss = total_loss + float(sigreg_weight) * sr

    if (
        listener_opf is not None
        and h_tap is not None
        and text_tgt_cache is not None
        and audio_in_start is not None
        and n_audio_in > 0
        and lam_listener_opf > 0.0
    ):
        key = (str(row["system_prompt"]), str(row["user_text"]))
        if key in text_tgt_cache:
            ctx_16, slot_ids = extract_listener_16_states(
                h_tap, hidden, audio_in_start, audio_in_start + n_audio_in, prompt_end, n_suffix_slots=7
            )
            tgt_16 = text_tgt_cache[key].to(device=device, dtype=torch.float32)
            l_out = listener_opf.compute_loss(ctx_16, tgt_16, slot_ids, update_bank=update_opf_bank)
            total_loss = total_loss + float(lam_listener_opf) * l_out["total"]

    return {
        "loss": total_loss,
        "text_loss": float(text_loss.detach().item()),
        "kl_loss": kl_loss_val,
        "audio_loss": audio_loss_val,
        "sigreg": sigreg_val,
    }


@torch.no_grad()
def evaluate_kokoro_audio_guardrail(
    full_omni: Any,
    processor: Any,
    lora_wrapper: DuplexT1LoRAModel,
    stock_ap_ref: Dict[str, torch.Tensor],
    v13_ap_ref: Dict[str, torch.Tensor],
    codec: Any,
    k0_profiles: Dict[str, Dict[str, Any]],
    device: str,
    dtype: torch.dtype,
    seed: int = 42,
) -> Dict[str, Any]:
    """4-sentence Kokoro-style pure `audio` mode guardrail: CER < 0.05, EOS 100%, MFCC/LogMel cos vs K0 >= 0.994."""
    lora_wrapper.eval()
    full_omni.eval()
    eos_code = int(full_omni.config.audio_eos_code)

    items: List[Tuple[str, str, np.ndarray, np.ndarray, int, bool]] = []
    for tag, sent in KOKORO_PROBE_4:
        conv = [{"role": "system", "content": OFFICIAL_TTS_ZH_FEMALE}, {"role": "user", "content": sent}]
        batch = processor.apply_chat_template(
            conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
        )
        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
        torch.manual_seed(seed)
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            torch.mps.manual_seed(seed)
        out = full_omni.generate(
            **batch,
            max_new_tokens=220,
            generation_mode="audio",
            do_sample=False,
            audio_temperature=0.4,
            audio_repetition_penalty=1.2,
            audio_repetition_window=64,
            return_audio_eos=True,
        )
        frames, hit_eos = _extract_valid_frames(out, eos_code)
        if frames:
            c_t = torch.tensor(frames, dtype=torch.long, device=device).transpose(0, 1).unsqueeze(0)
            wav24 = codec.decode(c_t).audio_values[0].float().cpu().numpy().squeeze()
            n16 = max(1, int(round(len(wav24) * 16000.0 / 24000.0)))
            pcm16 = np.interp(np.linspace(0.0, max(0, len(wav24) - 1), n16), np.arange(len(wav24)), wav24).astype(np.float32)
        else:
            wav24 = np.zeros(0, dtype=np.float32)
            pcm16 = np.zeros(1600, dtype=np.float32)
        items.append((tag, sent, wav24, pcm16, len(frames), hit_eos))

    # Score with FROZEN UNMODIFIED Stock ASR (disable LM LoRA + restore Stock AudioProjector temporarily)
    lora_wrapper._set_lora_enabled(False)
    full_omni.model.audio_projector.load_state_dict(
        {k: v.to(device=device, dtype=dtype) for k, v in stock_ap_ref.items()}, strict=True
    )
    cers, mfccs, logmels = [], [], []
    eos_ok = 0
    per_sent: Dict[str, Any] = {}
    try:
        for tag, sent, wav24, pcm16, nf, hit_eos in items:
            hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, pcm16, device=device) if nf > 0 else ""
            cer = round(float(zh_cer(sent, hyp)), 4) if nf > 0 else 1.0
            prof = extract_acoustic_profile(wav24, sent)
            mc = cosine_sim(prof["mfcc_mean"], k0_profiles[tag]["mfcc_mean"])
            lmc = cosine_sim(prof["logmel_mean"], k0_profiles[tag]["logmel_mean"])
            cers.append(cer); mfccs.append(mc); logmels.append(lmc)
            if hit_eos:
                eos_ok += 1
            per_sent[tag] = {"frames": nf, "hit_eos": hit_eos, "cer": cer, "mfcc_cos": mc, "logmel_cos": lmc, "asr": hyp}
    finally:
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=device, dtype=dtype) for k, v in v13_ap_ref.items()}, strict=True
        )
        lora_wrapper._set_lora_enabled(True)

    mean_cer = round(float(np.mean(cers)), 4)
    mean_mfcc = round(float(np.mean(mfccs)), 4)
    mean_logmel = round(float(np.mean(logmels)), 4)
    return {
        "kokoro_audio_4sent_cer_mean": mean_cer,
        "kokoro_audio_eos_rate": round(eos_ok / max(1, len(items)), 4),
        "mfcc_cos_vs_k0_mean": mean_mfcc,
        "logmel_cos_vs_k0_mean": mean_logmel,
        "guardrail_pass": bool(mean_cer < 0.05 and eos_ok == len(items) and mean_mfcc >= 0.994 and mean_logmel >= 0.994),
        "per_sentence": per_sent,
    }


@torch.no_grad()
def evaluate_tts5_interleaved_probe(
    full_omni: Any,
    processor: Any,
    lora_wrapper: DuplexT1LoRAModel,
    stock_ap_ref: Dict[str, torch.Tensor],
    v13_ap_ref: Dict[str, torch.Tensor],
    codec: Any,
    device: str,
    dtype: torch.dtype,
    seed: int = 42,
) -> Dict[str, Any]:
    lora_wrapper.eval()
    full_omni.eval()
    eos_code = int(full_omni.config.audio_eos_code)
    items = []
    for tid, sent in FIXED_TTS_OOD_SENTENCES:
        conv = [{"role": "system", "content": TTS_INTERLEAVED_ZH_SYS}, {"role": "user", "content": sent}]
        batch = processor.apply_chat_template(
            conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
        )
        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
        torch.manual_seed(seed)
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            torch.mps.manual_seed(seed)
        out = full_omni.generate(
            **batch,
            max_new_tokens=360,
            generation_mode="interleaved",
            do_sample=False,
            audio_temperature=0.4,
            audio_repetition_penalty=1.2,
            audio_repetition_window=64,
            return_audio_eos=True,
        )
        frames, hit_eos = _extract_valid_frames(out, eos_code)
        if frames:
            c_t = torch.tensor(frames, dtype=torch.long, device=device).transpose(0, 1).unsqueeze(0)
            wav24 = codec.decode(c_t).audio_values[0].float().cpu().numpy().squeeze()
            n16 = max(1, int(round(len(wav24) * 16000.0 / 24000.0)))
            pcm16 = np.interp(np.linspace(0.0, max(0, len(wav24) - 1), n16), np.arange(len(wav24)), wav24).astype(np.float32)
        else:
            pcm16 = np.zeros(1600, dtype=np.float32)
        items.append((tid, sent, pcm16, len(frames), hit_eos))

    lora_wrapper._set_lora_enabled(False)
    full_omni.model.audio_projector.load_state_dict(
        {k: v.to(device=device, dtype=dtype) for k, v in stock_ap_ref.items()}, strict=True
    )
    cers = []
    eos_ok = 0
    try:
        for tid, sent, pcm16, nf, hit_eos in items:
            hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, pcm16, device=device) if nf > 0 else ""
            cers.append(round(float(zh_cer(sent, hyp)), 4) if nf > 0 else 1.0)
            if hit_eos:
                eos_ok += 1
    finally:
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=device, dtype=dtype) for k, v in v13_ap_ref.items()}, strict=True
        )
        lora_wrapper._set_lora_enabled(True)

    return {
        "tts5_interleaved_cer_mean": round(float(np.mean(cers)), 4),
        "tts5_interleaved_cer_median": round(float(np.median(cers)), 4),
        "tts5_interleaved_eos_rate": round(eos_ok / max(1, len(items)), 4),
    }


@torch.no_grad()
def evaluate_v18_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: ArmAPromptBuilder,
    sigreg_fn: SubspaceSIGReg,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float,
    eos_frame_weight: float,
    cb0_weight: float,
    sigreg_weight: float,
    kl_temp: float,
    sqa_kl_alpha: float,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]],
    lam_listener_opf: float,
    tap_layer_idx: int,
) -> Dict[str, float]:
    lora_wrapper.eval()
    full_omni.model.depth_decoder.eval()
    if listener_opf is not None:
        listener_opf.eval()
    gen = torch.Generator(device="cpu").manual_seed(987654321)
    sqa_a, sqa_kl, itts_a, katts_a, asr_t, srs = [], [], [], [], [], []
    for row in val_rows:
        out = compute_v18_loss(
            full_omni, lora_wrapper, builder, sigreg_fn, row, enc_cache, codec_cache, device, dtype,
            audio_loss_weight=audio_loss_weight, eos_frame_weight=eos_frame_weight, cb0_weight=cb0_weight,
            sigreg_weight=sigreg_weight, kl_temp=kl_temp, sqa_kl_alpha=sqa_kl_alpha,
            listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
            lam_listener_opf=lam_listener_opf, tap_layer_idx=tap_layer_idx,
            rng_gen=gen, update_opf_bank=False,
        )
        vg = str(row["val_group"])
        if vg == "v18_sqa":
            if out["audio_loss"] is not None: sqa_a.append(out["audio_loss"])
            if out["kl_loss"] is not None: sqa_kl.append(out["kl_loss"])
        elif vg == "v18_tts_interleaved" and out["audio_loss"] is not None:
            itts_a.append(out["audio_loss"])
        elif vg == "v18_kokoro_audio" and out["audio_loss"] is not None:
            katts_a.append(out["audio_loss"])
        elif vg == "base_asr":
            asr_t.append(out["text_loss"])
        if out["sigreg"] is not None:
            srs.append(out["sigreg"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_sqa, m_itts, m_katts, m_kl, m_asr = _m(sqa_a), _m(itts_a), _m(katts_a), _m(sqa_kl), _m(asr_t)
    sel = round(0.45 * m_sqa + 0.30 * m_itts + 0.10 * m_katts + 0.08 * m_kl + 0.07 * m_asr, 4)
    return {
        "val_sqa_audio": m_sqa,
        "val_itts_audio": m_itts,
        "val_kokoro_audio": m_katts,
        "val_sqa_kl": m_kl,
        "val_asr_loss": m_asr,
        "val_sigreg": _m(srs),
        "val_sel_score": sel,
    }


def extract_merged_dd_state_dict(depth_decoder: nn.Module, v17_dd_ref: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Extract clean 64-tensor BF16 DepthDecoder state dict (folding any active DD LoRA deltas into V17 K2 base)."""
    merged: Dict[str, torch.Tensor] = {}
    for k, ref in v17_dd_ref.items():
        parts = k.split(".")
        mod: Any = depth_decoder
        for p in parts[:-1]:
            mod = getattr(mod, p)
        leaf = parts[-1]
        if hasattr(mod, "base") and hasattr(mod, "lora_a"):
            if leaf == "weight":
                w = mod.base.weight.detach().float().cpu()
                if not mod._merged and mod._enabled:
                    delta = (mod.lora_b.detach().float().cpu() @ mod.lora_a.detach().float().cpu()) * mod.scale
                    w = w + delta
                merged[k] = w.to(dtype=torch.bfloat16).contiguous()
            else:
                merged[k] = getattr(mod.base, leaf).detach().to("cpu", dtype=torch.bfloat16).contiguous()
        else:
            merged[k] = getattr(mod, leaf).detach().to("cpu", dtype=torch.bfloat16).contiguous()
    return merged


def save_v18_checkpoint(
    out_dir: Path,
    *,
    stage: str,
    step: int,
    lora_wrapper: DuplexT1LoRAModel,
    audio_projector: nn.Module,
    depth_decoder: nn.Module,
    v17_dd_ref: Dict[str, torch.Tensor],
    metrics: Dict[str, Any],
    args_dict: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lm_tensors: Dict[str, torch.Tensor] = {}
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            pfx = f"lm.layers.{l_idx}.{proj_name}"
            lm_tensors[f"{pfx}.lora_a"] = lora.lora_a.detach().to("cpu", dtype=torch.float32).contiguous()
            lm_tensors[f"{pfx}.lora_b"] = lora.lora_b.detach().to("cpu", dtype=torch.float32).contiguous()
    lm_path = out_dir / "lm_adapter.safetensors"
    save_safetensors(lm_tensors, str(lm_path))

    ap_tensors = {k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in audio_projector.state_dict().items()}
    ap_path = out_dir / "audio_projector.safetensors"
    save_safetensors(ap_tensors, str(ap_path))

    dd_tensors = extract_merged_dd_state_dict(depth_decoder, v17_dd_ref)
    dd_path = out_dir / "depth_decoder.safetensors"
    save_safetensors(dd_tensors, str(dd_path))

    dd_diff_v17 = max(float((dd_tensors[k].float() - v17_dd_ref[k].float()).abs().max().item()) for k in v17_dd_ref)
    dd_emb_diff_v17 = max(
        float((dd_tensors[k].float() - v17_dd_ref[k].float()).abs().max().item())
        for k in v17_dd_ref if k.startswith("depth_embeddings.")
    )

    cfg = {
        "format": "lfm3-v18-kokoro-duplex-v1",
        "stage": stage,
        "step": int(step),
        "base_model": str(MODEL_DIR),
        "lm_lora_rank": int(lora_wrapper.rank),
        "lm_lora_alpha": float(lora_wrapper.alpha),
        "lm_adapter_file": "lm_adapter.safetensors",
        "lm_adapter_sha256": _sha256_file(lm_path),
        "lm_adapter_size_mb": round(lm_path.stat().st_size / (1024.0 * 1024.0), 2),
        "audio_projector_file": "audio_projector.safetensors",
        "audio_projector_sha256": _sha256_file(ap_path),
        "audio_projector_size_mb": round(ap_path.stat().st_size / (1024.0 * 1024.0), 2),
        "depth_decoder_file": "depth_decoder.safetensors",
        "depth_decoder_sha256": _sha256_file(dd_path),
        "depth_decoder_size_mb": round(dd_path.stat().st_size / (1024.0 * 1024.0), 2),
        "depth_lora_rank_stage": int(lora_wrapper.depth_lora_rank),
        "dd_max_abs_diff_vs_v17_k2": round(dd_diff_v17, 6),
        "dd_emb_max_abs_diff_vs_v17_k2": round(dd_emb_diff_v17, 6),
        "stock_audio_replay_used": False,
        "metrics": metrics,
        "train_args": {k: (str(v) if isinstance(v, Path) else v) for k, v in args_dict.items()},
    }
    (out_dir / "v18_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_stage(
    *,
    stage_name: str,
    steps: int,
    lm_lr: float,
    dd_lr: float,
    dd_rank: int,
    dd_alpha: float,
    dd_l2_anchor: float,
    warmup_steps: int,
    eval_every: int,
    probe_every: int,
    log_every: int,
    full_omni: Any,
    processor: Any,
    codec: Any,
    lora_wrapper: DuplexT1LoRAModel,
    listener_opf: ListenerCrossModalOPFHead,
    builder: ArmAPromptBuilder,
    sigreg_fn: SubspaceSIGReg,
    pools: Dict[str, List[Dict[str, Any]]],
    val_rows: List[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    text_tgt_cache: Dict[Tuple[str, str], torch.Tensor],
    stock_ap_ref: Dict[str, torch.Tensor],
    v13_ap_ref: Dict[str, torch.Tensor],
    v17_dd_ref: Dict[str, torch.Tensor],
    k0_profiles: Dict[str, Dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
    dev: str,
    dtype: torch.dtype,
    seed_offset: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    lm_params = [p for lmap in lora_wrapper.loras.values() for l in lmap.values() for p in (l.lora_a, l.lora_b)]
    dd_params = [p for l in lora_wrapper.depth_loras.values() for p in (l.lora_a, l.lora_b)]
    opf_params = [p for p in listener_opf.parameters() if p.requires_grad]

    param_groups = [
        {"params": lm_params, "lr": lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
        {"params": opf_params, "lr": args.opf_lr, "weight_decay": 0.0, "name": "opf"},
    ]
    if dd_params:
        param_groups.append({"params": dd_params, "lr": dd_lr, "weight_decay": args.weight_decay, "name": "depth_lora"})
    optimizer = torch.optim.AdamW(param_groups)
    all_trainable = lm_params + dd_params + opf_params

    def _lr_scale(step: int) -> float:
        if step <= warmup_steps:
            return max(0.05, float(step) / float(max(1, warmup_steps)))
        prog = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    pool_names = list(V18_POOL_WEIGHTS.keys())
    pool_probs = [V18_POOL_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + seed_offset)

    log_path = out_dir / "train_log.jsonl"
    best_score = float("inf")
    best_step = 0
    best_dir = out_dir / "best"
    t0 = time.perf_counter()

    win_tot, win_aud, win_sr, win_kl = [], [], [], []
    for step in range(1, steps + 1):
        lora_wrapper.train()
        full_omni.model.depth_decoder.train(bool(dd_params))
        listener_opf.train()
        sc = _lr_scale(step)
        for pg in optimizer.param_groups:
            if pg["name"] == "lm_lora":
                pg["lr"] = lm_lr * sc
            elif pg["name"] == "depth_lora":
                pg["lr"] = dd_lr * sc
            else:
                pg["lr"] = args.opf_lr * sc

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            pname = rng.choices(pool_names, weights=pool_probs, k=1)[0]
            arr = pools[pname]
            row = arr[pool_cursors[pname] % len(arr)]
            pool_cursors[pname] += 1
            out = compute_v18_loss(
                full_omni, lora_wrapper, builder, sigreg_fn, row, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight,
                cb0_weight=args.cb0_weight, sigreg_weight=args.sigreg_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
                update_opf_bank=True,
            )
            loss_micro = out["loss"] / float(args.grad_accum)
            loss_micro.backward()
            win_tot.append(float(out["loss"].detach().item()))
            if out["audio_loss"] is not None: win_aud.append(out["audio_loss"])
            if out["sigreg"] is not None: win_sr.append(out["sigreg"])
            if out["kl_loss"] is not None: win_kl.append(out["kl_loss"])

        # Explicit L2 anchor pulling Stage 2b DD LoRA back to V17 K2 origin (0 delta)!
        if dd_params and dd_l2_anchor > 0.0:
            l2_reg = sum((p.float().pow(2).mean() for p in dd_params)) * float(dd_l2_anchor)
            l2_reg.backward()

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        listener_opf.after_optimizer_step(step)

        if step % log_every == 0 or step == 1:
            el = time.perf_counter() - t0
            print(
                f"  [{stage_name} {step:04d}/{steps}] lm_lr={lm_lr*sc:.2e} dd_lr={dd_lr*sc:.2e} "
                f"tot={np.mean(win_tot):.4f} aud={np.mean(win_aud) if win_aud else 0:.4f} "
                f"sr={np.mean(win_sr) if win_sr else 0:.4f} kl={np.mean(win_kl) if win_kl else 0:.4f} ({el:.1f}s)",
                flush=True,
            )
            win_tot.clear(); win_aud.clear(); win_sr.clear(); win_kl.clear()

        if step % eval_every == 0 or step == steps:
            val_m = evaluate_v18_val(
                full_omni, lora_wrapper, builder, sigreg_fn, val_rows, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight,
                cb0_weight=args.cb0_weight, sigreg_weight=args.sigreg_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
            )
            guard_m = evaluate_kokoro_audio_guardrail(
                full_omni, processor, lora_wrapper, stock_ap_ref, v13_ap_ref, codec, k0_profiles, dev, dtype, seed=42
            )
            tts5_m = None
            if (probe_every > 0 and step % probe_every == 0) or step == steps:
                tts5_m = evaluate_tts5_interleaved_probe(
                    full_omni, processor, lora_wrapper, stock_ap_ref, v13_ap_ref, codec, dev, dtype, seed=42
                )
            rec = {
                "stage": stage_name,
                "step": step,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "val": val_m,
                "kokoro_audio_guardrail": guard_m,
                "tts5_interleaved_probe": tts5_m,
            }
            with log_path.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"  [{stage_name} EVAL {step:04d}] val_sel={val_m['val_sel_score']:.4f} "
                f"(sqa={val_m['val_sqa_audio']:.4f} itts={val_m['val_itts_audio']:.4f} katts={val_m['val_kokoro_audio']:.4f} kl={val_m['val_sqa_kl']:.4f}) | "
                f"K0_guard: cer={guard_m['kokoro_audio_4sent_cer_mean']:.4f} mfcc={guard_m['mfcc_cos_vs_k0_mean']:.4f} "
                f"logmel={guard_m['logmel_cos_vs_k0_mean']:.4f} pass={guard_m['guardrail_pass']}"
                + (f" | TTS5_interleaved={tts5_m['tts5_interleaved_cer_mean']:.4f}" if tts5_m else ""),
                flush=True,
            )
            # Selection score: prefer guardrail pass (cer < 0.05 & mfcc/logmel >= 0.994), then lowest val_sel_score
            penalty = 0.0 if guard_m["guardrail_pass"] else (2.0 + max(0.0, guard_m["kokoro_audio_4sent_cer_mean"] - 0.05) * 10.0)
            cand_sc = val_m["val_sel_score"] + penalty
            if cand_sc < best_score:
                best_score = cand_sc
                best_step = step
                save_v18_checkpoint(
                    best_dir,
                    stage=stage_name,
                    step=step,
                    lora_wrapper=lora_wrapper,
                    audio_projector=full_omni.model.audio_projector,
                    depth_decoder=full_omni.model.depth_decoder,
                    v17_dd_ref=v17_dd_ref,
                    metrics=rec,
                    args_dict=vars(args),
                )
                print(f"    -> New {stage_name} BEST at step {step} (val_sel={val_m['val_sel_score']:.4f}, guard_pass={guard_m['guardrail_pass']})", flush=True)

    print(f"[{stage_name} DONE] best_step={best_step}, elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    return best_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2 (V18): Two-Stage Fusion Trainer (Stage 2a 600 + Stage 2b 2400).")
    parser.add_argument("--v13a-ckpt", type=Path, default=DEFAULT_V13A_V2_CKPT)
    parser.add_argument("--v17-k2-ckpt", type=Path, default=DEFAULT_V17_K2_CKPT)
    parser.add_argument("--v18-dataset-dir", type=Path, default=DEFAULT_V18_DATASET)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--canary-meta", type=Path, default=DEFAULT_CANARY_META)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--stage2a-steps", type=int, default=600)
    parser.add_argument("--stage2b-steps", type=int, default=2400)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lr-2a", type=float, default=6.0e-5)
    parser.add_argument("--lm-lr-2b", type=float, default=5.0e-5)
    parser.add_argument("--dd-lr-2b", type=float, default=1.2e-5)
    parser.add_argument("--dd-rank-2b", type=int, default=32)
    parser.add_argument("--dd-alpha-2b", type=float, default=64.0)
    parser.add_argument("--dd-l2-anchor", type=float, default=5e-3)
    parser.add_argument("--opf-lr", type=float, default=1.5e-4)
    parser.add_argument("--audio-loss-weight", type=float, default=1.0)
    parser.add_argument("--eos-frame-weight", type=float, default=0.50)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--sigreg-weight", type=float, default=0.02)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--sqa-kl-alpha", type=float, default=0.55)
    parser.add_argument("--lam-listener-opf", type=float, default=0.25)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.stage2a_steps = 2
        args.stage2b_steps = 2

    t_all = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)
    out_root = args.out_root / ("smoke" if args.smoke else "")
    out_root.mkdir(parents=True, exist_ok=True)

    k0_profiles = ensure_k0_probe4_profiles(args.out_root / "k0_probe4_wavs")
    pools, val_rows, enc_cache, codec_cache, data_stats = load_v18_datasets(
        args.v18_dataset_dir, args.v13_dataset_dir, args.base_dataset_dir, args.canary_meta, args.seed
    )
    print(f"[V18 Init] Datasets: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    # ---------- Assemble Starting Line ----------
    v13_cfg = json.loads((args.v13a_ckpt / "v13_config.json").read_text(encoding="utf-8"))
    v17_cfg = json.loads((args.v17_k2_ckpt / "v17_config.json").read_text(encoding="utf-8"))

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    stock_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    stock_ap_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}

    # 1) Load V17 Arm K2 full DepthDecoder (4.30 native Mandarin acoustic base!)
    v17_dd_sd = load_safetensors(str(args.v17_k2_ckpt / v17_cfg["depth_decoder_file"]), device="cpu")
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in v17_dd_sd.items()}, strict=True
    )
    v17_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    diff_vs_stock = _depth_decoder_max_abs_diff(full_omni.model.depth_decoder, stock_dd_ref)
    diff_vs_v17 = _depth_decoder_max_abs_diff(full_omni.model.depth_decoder, v17_dd_ref)
    assert diff_vs_stock > 0.0 and diff_vs_v17 == 0.0, f"Bad V17 DD init: vs_stock={diff_vs_stock}, vs_v17={diff_vs_v17}"

    # 2) Load & FREEZE V13a-v2 AudioProjector
    ap_sd = load_safetensors(str(args.v13a_ckpt / v13_cfg["audio_projector_file"]), device="cpu")
    full_omni.model.audio_projector.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in ap_sd.items()}, strict=True
    )
    full_omni.model.audio_projector.eval()
    for p in full_omni.model.audio_projector.parameters():
        p.requires_grad_(False)
    v13_ap_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
    assert verify_audio_projector_stock_schema(full_omni.model.audio_projector)["passed"]

    # 3) Mount LM LoRA r=32 initialized from V13a-v2 (Stage 2a: DD 100% FROZEN!)
    lora_2a = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(v13_cfg["lm_lora_rank"]),
        alpha=float(v13_cfg["lm_lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    lm_sd = load_safetensors(str(args.v13a_ckpt / v13_cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_2a.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    # Starting-line E09 streaming ASR audit
    ood_samples, _, _ = RD.build_samples()
    e09_s = next(s for s in ood_samples if s["sample_id"] == "test_E09_open_qa")
    e09_enc768 = extract_pre_projector_stream_768(full_omni, processor, e09_s["wav_16k"], dev, dtype)
    e09_asr_0 = run_nothink_audio_text_gen(full_omni, processor, e09_s["wav_16k"], e09_enc768, ASR_SYSTEM_PROMPT, dev, dtype)["text"]
    e09_cer_0 = round(float(zh_cer(e09_s["user_text"], e09_asr_0)), 4)
    has_kr_0 = any("\uac00" <= ch <= "\ud7a3" for ch in e09_asr_0)
    print(
        f"[V18 Start Audit] DD vs_stock={diff_vs_stock:.4f} vs_v17={diff_vs_v17:.1f} | "
        f"E09 ASR cer={e09_cer_0:.4f} korean={has_kr_0} hyp={e09_asr_0!r}",
        flush=True,
    )
    assert not has_kr_0 and e09_cer_0 <= 0.25, f"Starting line E09 ASR failed: {e09_cer_0} / {e09_asr_0}"

    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    builder = ArmAPromptBuilder(processor, full_omni.config)
    sigreg_fn = SubspaceSIGReg(num_slices=256, num_knots=17).to(dev)

    d_model = int(full_omni.config.text_config.hidden_size)
    opf_cfg = DuplexOpfConfig(
        state_dim=d_model, num_factors=args.opf_k, factor_dim=d_model // args.opf_k,
        tap_layer_idx=args.tap_layer_idx, qr_retraction_frequency=10,
        decorrelation_weight=0.15, bank_size=128, seed=args.seed,
    )
    listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    if (args.v13a_ckpt / "jepa_opf_listener.pt").is_file():
        saved_l = torch.load(args.v13a_ckpt / "jepa_opf_listener.pt", map_location="cpu", weights_only=True)
        listener_opf.load_state_dict(saved_l["listener_opf"], strict=True)
    cache_p = args.v13_dataset_dir / "stock_text_targets_v13a_L18_L24.pt"
    text_tgt_cache = torch.load(cache_p, map_location="cpu", weights_only=True) if cache_p.is_file() else {}

    # ---------- Stage 2a: 600-step Bridge Warmup (V17 K2 DD 100% FROZEN) ----------
    print("\n==================== STAGE 2a: BRIDGE WARMUP (V17 K2 DD 100% FROZEN) ====================", flush=True)
    best_2a_dir = run_stage(
        stage_name="Stage2a",
        steps=args.stage2a_steps,
        lm_lr=args.lm_lr_2a,
        dd_lr=0.0,
        dd_rank=0,
        dd_alpha=0.0,
        dd_l2_anchor=0.0,
        warmup_steps=1 if args.smoke else 60,
        eval_every=2 if args.smoke else 300,
        probe_every=2 if args.smoke else 600,
        log_every=1 if args.smoke else 100,
        full_omni=full_omni,
        processor=processor,
        codec=codec,
        lora_wrapper=lora_2a,
        listener_opf=listener_opf,
        builder=builder,
        sigreg_fn=sigreg_fn,
        pools=pools,
        val_rows=val_rows,
        enc_cache=enc_cache,
        codec_cache=codec_cache,
        text_tgt_cache=text_tgt_cache,
        stock_ap_ref=stock_ap_ref,
        v13_ap_ref=v13_ap_ref,
        v17_dd_ref=v17_dd_ref,
        k0_profiles=k0_profiles,
        out_dir=out_root / "ckpt_stage2a",
        args=args,
        dev=dev,
        dtype=dtype,
        seed_offset=100,
    )

    # Unwrap Stage 2a LM LoRA cleanly and re-wrap with Stage 2a best LM LoRA + Stage 2b r=32 DD LoRA anchored to V17 K2!
    lora_2a.unwrap_from_base()
    del lora_2a
    gc.collect()

    print("\n==================== STAGE 2b: JOINT REFINEMENT (V17 K2 DD r=32 LoRA + L2 ANCHOR) ====================", flush=True)
    # Restore exact V17 K2 DD base before wrapping DD LoRA (guarantees exact V17 K2 origin)
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in v17_dd_ref.items()}, strict=True
    )
    lora_2b = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(v13_cfg["lm_lora_rank"]),
        alpha=float(v13_cfg["lm_lora_alpha"]),
        depth_decoder=full_omni.model.depth_decoder,
        depth_lora_rank=args.dd_rank_2b,
        depth_lora_alpha=args.dd_alpha_2b,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    lm_2a_sd = load_safetensors(str(best_2a_dir / "lm_adapter.safetensors"), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_2b.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_2a_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_2a_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
    dd_emb_tr = sum(p.numel() for p in full_omni.model.depth_decoder.depth_embeddings.parameters() if p.requires_grad)
    assert dd_emb_tr == 0 and len(lora_2b.depth_loras) == 22, f"Expected 22 DD LoRA layers & frozen depth_embeddings, got {len(lora_2b.depth_loras)}/{dd_emb_tr}"

    best_2b_dir = run_stage(
        stage_name="Stage2b",
        steps=args.stage2b_steps,
        lm_lr=args.lm_lr_2b,
        dd_lr=args.dd_lr_2b,
        dd_rank=args.dd_rank_2b,
        dd_alpha=args.dd_alpha_2b,
        dd_l2_anchor=args.dd_l2_anchor,
        warmup_steps=1 if args.smoke else 80,
        eval_every=2 if args.smoke else 500,
        probe_every=2 if args.smoke else 1000,
        log_every=1 if args.smoke else 100,
        full_omni=full_omni,
        processor=processor,
        codec=codec,
        lora_wrapper=lora_2b,
        listener_opf=listener_opf,
        builder=builder,
        sigreg_fn=sigreg_fn,
        pools=pools,
        val_rows=val_rows,
        enc_cache=enc_cache,
        codec_cache=codec_cache,
        text_tgt_cache=text_tgt_cache,
        stock_ap_ref=stock_ap_ref,
        v13_ap_ref=v13_ap_ref,
        v17_dd_ref=v17_dd_ref,
        k0_profiles=k0_profiles,
        out_dir=out_root / "ckpt_v18_final",
        args=args,
        dev=dev,
        dtype=dtype,
        seed_offset=200,
    )

    # Final gatekeeper check on Stage 2b best: 7/7 pure-text QA + E09 streaming ASR (zero Korean)
    if not args.smoke:
        print("\n==================== FINAL GATEKEEPER CHECK (7/7 Text QA + E09 ASR) ====================", flush=True)
        lora_2b.unwrap_from_base()
        del lora_2b
        gc.collect()
        # Reload exact best_2b checkpoint
        b_cfg = json.loads((best_2b_dir / "v18_config.json").read_text(encoding="utf-8"))
        full_omni.model.depth_decoder.load_state_dict(
            {k: v.to(device=dev, dtype=dtype) for k, v in load_safetensors(str(best_2b_dir / b_cfg["depth_decoder_file"])).items()},
            strict=True,
        )
        lw_chk = DuplexT1LoRAModel(
            full_omni.language_model, full_omni.lm_head,
            rank=int(b_cfg["lm_lora_rank"]), alpha=float(b_cfg["lm_lora_alpha"]),
            depth_decoder=None, depth_lora_rank=0, system_prompt="", layout="p1a_interleaved", base_model_name=str(MODEL_DIR),
        )
        lm_f = load_safetensors(str(best_2b_dir / b_cfg["lm_adapter_file"]), device="cpu")
        with torch.no_grad():
            for l_idx, lmap in lw_chk.loras.items():
                for proj_name, lora in lmap.items():
                    pfx = f"lm.layers.{l_idx}.{proj_name}"
                    lora.lora_a.data.copy_(lm_f[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                    lora.lora_b.data.copy_(lm_f[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
        lw_chk.merge_into_base()
        lw_chk.eval()

        tqa_pass = 0
        tqa_details = {}
        for s in ood_samples:
            resp = run_nothink_text_qa(full_omni, processor, s["user_text"], dev)
            ev = classify_qa_response(s["sample_id"], s["user_text"], resp, s["gt_assistant_text"])
            if ev["on_topic_direct_zh"]:
                tqa_pass += 1
            tqa_details[s["sample_id"]] = {"tag": s["tag"], "response": resp, **ev}

        e09_asr_f = run_nothink_audio_text_gen(full_omni, processor, e09_s["wav_16k"], e09_enc768, ASR_SYSTEM_PROMPT, dev, dtype)["text"]
        e09_cer_f = round(float(zh_cer(e09_s["user_text"], e09_asr_f)), 4)
        e09_kr_f = any("\uac00" <= ch <= "\ud7a3" for ch in e09_asr_f)
        gate_out = {
            "text_qa_passed": tqa_pass,
            "text_qa_total": len(ood_samples),
            "e09_stream_asr_cer": e09_cer_f,
            "e09_has_korean": e09_kr_f,
            "e09_asr_hyp": e09_asr_f,
            "text_qa_details": tqa_details,
        }
        (best_2b_dir / "final_gatekeeper.json").write_text(json.dumps(gate_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[V18 Final Gatekeeper] TextQA={tqa_pass}/{len(ood_samples)} | E09 ASR cer={e09_cer_f:.4f} korean={e09_kr_f} hyp={e09_asr_f!r}",
            flush=True,
        )

    print(f"\n[V18 STEP 2 ALL DONE] total_sec={time.perf_counter() - t_all:.1f}s -> {best_2b_dir}", flush=True)


if __name__ == "__main__":
    main()
