#!/usr/bin/env python3
"""Train a native `loop-lfm3-v1` recurrent adapter (T=2) on the pure single-speaker
Breeze-TTS-2 + real user-voice Chinese speech distillation corpus.

Why LoopLFM3 (`T=2`) instead of plain base-weight LoRA:
  - Prelude (`L0..5`) + Core Pass 0 (`L6..17`) run 100% FROZEN (`compute_stem`), anchoring
    the text-to-audio alignment cursor and keeping `T=1` mathematically untouched.
  - Pass 1 (`WorkspaceEntry` + 12 `CrossPassMixer` + `Core LoRA all_linear` incl. ShortConv)
    + all 6 Coda layers (`L18..23`, `Coda LoRA all_linear`) refine the acoustic hidden state `h`
    across 36 effective layers while `DepthDecoder` stays 100% frozen.
  - Trains with the exact LoopLFM3 v2 training recipe:
      1. 5-group decoupled AdamW (gate / bridge / lora / aux horizon predictor) + cosine warmup.
      2. Exact 3-pass MaskGIT speech CE (matching inference `sample_audio_frame` passes 1/2/3)
         + Pass-1 onset anti-EOS margin guard (frames 0..3) + 8% input-code noise.
      3. Latent future-horizon predictive factorization (self-contained OPF-style anti-collapse:
         predicts frozen Pass-0 `stem["s0"]` at horizons Δ∈{1,2,4} + unit-RMS variance floor)
         to prevent vowel-hold stalls.
      4. Every-step On-Policy `T=1` retention:
         - EN TTS `speech_depth_retention_loss` (DepthDecoder KL + hidden MSE)
         - Text QA full-trajectory sparse top-k KL + one-sided premature-EOS guard
         - Real user ZH ASR sparse top-k KL
  - Dual-prompt anchoring (50% `Perform TTS in Chinese.` clean Mandarin Pass-0 +
    50% `Perform TTS in Chinese using a male voice.`), evaluated independently on disjoint `val9`
    at `temp=0.0` (strict greedy zero-stall check) so we can directly A/B both anchors.
  - Exports a pure `loop-lfm3-v1` adapter (`adapter.safetensors` + `loop_config.json`) directly
    compatible with native Rust Metal `target/release/lfm3-omni --loop-adapter <dir> --loop-depth 2`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_zh_myvoice_dataset import BREEZE_DIR, DATASET_DIR, REAL_VERIFIED_TEXT, VAL_REAL_IDS, encode_wav_to_codes
from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Cache,
    LoopedLfm3Model,
    encode_omni_inputs_embeds,
    load_lfm3_omni_full,
)
from prepare_v10_breeze_pack import MALE_SYS, SR, V9_DATA_DIR, V10_DIR, V10_WAV_DIR, align_with_stock_onset
from train_loop import chunked_sparse_kl, extract_topk_teacher
from train_omni_loop import _eos_ids_from_omni, speech_depth_retention_loss
from zh_voice_probe import MODEL_DIR, VOICE_DIR, cos_sim, extract_voice_features, run_lfm3_asr, zh_cer

PLAIN_SYS = "Perform TTS in Chinese."
LOOP_PACK_PATH = V10_DIR / "clean_v11_loop_pack.pt"
LOOP_OUT_DIR = VOICE_DIR / "train_v11_loop_distill"


def corrupt_input_codes(codes: torch.Tensor, eos_code: int, prob: float = 0.12) -> torch.Tensor:
    """Noisy teacher forcing: randomly perturb `prob` fraction of non-EOS codebook entries fed into LM."""
    if prob <= 0.0 or codes.shape[0] <= 1:
        return codes
    noisy = codes.clone()
    n_speech = codes.shape[0] - 1
    mask = torch.rand((n_speech, codes.shape[1]), device=codes.device) < prob
    rand_codes = torch.randint(0, eos_code, (n_speech, codes.shape[1]), device=codes.device, dtype=codes.dtype)
    noisy[:n_speech] = torch.where(mask, rand_codes, noisy[:n_speech])
    return noisy


def compress_internal_pauses(
    y: np.ndarray,
    *,
    sr: int = SR,
    frame_len: int = 1920,
    max_pause_frames: int = 3,
    reject_over_frames: int = 20,
) -> Tuple[Optional[np.ndarray], int]:
    """Compress any internal silence run (> max_pause_frames) smoothly to max_pause_frames; reject extreme glitches."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y_trim, _ = librosa.effects.trim(y, top_db=30)
    if len(y_trim) < frame_len * 2:
        return y_trim, 0
    act_rms_db = 20.0 * np.log10(max(float(np.sqrt(np.mean(y_trim**2))), 1e-8))
    rel_sil_db = act_rms_db - 18.0
    nf = len(y_trim) // frame_len
    is_sil = [
        20.0 * np.log10(max(float(np.sqrt(np.mean(y_trim[k * frame_len : (k + 1) * frame_len] ** 2))), 1e-8)) < rel_sil_db
        for k in range(nf)
    ]
    longest = cur = 0
    for s in is_sil:
        cur = cur + 1 if s else 0
        longest = max(longest, cur)
    if longest > reject_over_frames:
        return None, longest
    if longest <= max_pause_frames:
        return y_trim, longest
    keep_chunks: List[np.ndarray] = []
    i = 0
    while i < nf:
        j = i
        if not is_sil[i]:
            while j < nf and not is_sil[j]:
                j += 1
            keep_chunks.append(y_trim[i * frame_len : j * frame_len])
        else:
            while j < nf and is_sil[j]:
                j += 1
            keep_chunks.append(y_trim[i * frame_len : (i + min(j - i, max_pause_frames)) * frame_len])
        i = j
    tail = y_trim[nf * frame_len :]
    if len(tail) > 0:
        keep_chunks.append(tail)
    xf = int(0.012 * sr)
    out = keep_chunks[0].copy()
    for ch in keep_chunks[1:]:
        if len(out) > xf and len(ch) > xf:
            w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32)))
            out = np.concatenate([out[:-xf], out[-xf:] * (1.0 - w) + ch[:xf] * w, ch[xf:]])
        else:
            out = np.concatenate([out, ch])
    return out.astype(np.float32), longest


class SpeechLatentHorizonHead(nn.Module):
    """Self-contained OPF-style causal latent horizon predictor + variance floor.

    Predicts frozen Pass-0 core states `stem["s0"]` at future speech-frame horizons `Δ∈{1,2,4}`
    from Pass-1 core states `h_core`, preventing representation collapse and vowel-hold stalls.
    """

    def __init__(self, hidden_size: int = 2048, bottleneck: int = 256, horizons: Tuple[int, ...] = (1, 2, 4)) -> None:
        super().__init__()
        self.horizons = horizons
        self.preds = nn.ModuleDict(
            {
                str(d): nn.Sequential(
                    nn.Linear(hidden_size, bottleneck),
                    nn.LayerNorm(bottleneck),
                    nn.SiLU(),
                    nn.Linear(bottleneck, hidden_size),
                )
                for d in horizons
            }
        )
        for seq in self.preds.values():
            nn.init.normal_(seq[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(seq[-1].bias)

    @staticmethod
    def _unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.to(torch.float32)
        return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)

    def compute_loss(self, core_state: torch.Tensor, s0: torch.Tensor, start_idx: int) -> Optional[torch.Tensor]:
        # Slice to speech segment `[start_idx:]` where frame dynamics live
        z_ctx = self._unit_rms(core_state[0, start_idx:, :])  # [T, H]
        z_tgt = self._unit_rms(s0[0, start_idx:, :]).detach()
        t_len = int(z_ctx.shape[0])
        if t_len < max(self.horizons) + 4:
            return None
        pred_losses = []
        for d in self.horizons:
            p = self.preds[str(d)](z_ctx[:-d])
            pred_losses.append(F.mse_loss(p, z_tgt[d:]))
        pred_loss = sum(pred_losses) / float(len(pred_losses))
        # Temporal variance floor across speech frames (prevents constant/looping hidden states)
        frame_std = torch.sqrt(z_ctx.var(dim=0, unbiased=False) + 1e-5)
        var_loss = F.relu(0.35 - frame_std).pow(2).mean()
        return pred_loss + 0.5 * var_loss


def build_or_load_clean_loop_pack(full_omni, processor, device: str) -> Dict[str, Any]:
    """Build (or load cached) clean-pause, tempo-checked single-speaker Breeze + real pack."""
    if LOOP_PACK_PATH.is_file():
        print(f"Loading cached clean-pause Loop pack from {LOOP_PACK_PATH}", flush=True)
        return torch.load(LOOP_PACK_PATH, weights_only=False)

    t0 = time.time()
    v10_pack = torch.load(V10_DIR / "clean_v10_pack.pt", weights_only=False)
    stock_onset = sf.read(V9_DATA_DIR / "stock_onset_3f.wav", dtype="float32")[0]
    codec = processor.audio_tokenizer.to(device).eval()
    eos_code = int(full_omni.config.audio_eos_code)

    clean_breeze: List[Dict[str, Any]] = []
    dropped_glitch = 0
    dropped_rate = 0
    compressed_n = 0
    for r in v10_pack["distill_kept"]:
        wav_path = (BREEZE_DIR / f"{r['id']}.wav") if r.get("source") == "breeze_v1" else (V10_WAV_DIR / f"{r['id']}.wav")
        if not wav_path.is_file():
            continue
        y, sr = sf.read(wav_path, dtype="float32")
        if sr != SR:
            y = resample_poly(y, SR, sr).astype(np.float32)
        y_clean, longest = compress_internal_pauses(y, max_pause_frames=3, reject_over_frames=20)
        if y_clean is None:
            dropped_glitch += 1
            continue
        if longest > 3:
            compressed_n += 1
        nch = sum(1 for c in r["text"] if "\u4e00" <= c <= "\u9fff")
        dur_s = len(y_clean) / float(SR)
        rate = nch / max(dur_s, 1e-3)
        if nch >= 4 and (rate < 2.2 or rate > 5.6):
            dropped_rate += 1
            continue
        y_aligned = align_with_stock_onset(y_clean, stock_onset, target_rms_db=-23.0)
        codes = encode_wav_to_codes(codec, y_aligned, eos_code, device)
        clean_breeze.append(
            {
                "id": r["id"],
                "text": r["text"],
                "codes_with_eos": codes,
                "n_frames": int(codes.shape[0]),
                "rate_cps": round(rate, 2),
            }
        )

    clean_real: List[Dict[str, Any]] = []
    for r in v10_pack["train_real"]:
        wav_path = VOICE_DIR / f"wav24k/{r['id']}.wav"
        y, sr = sf.read(wav_path, dtype="float32")
        if sr != SR:
            y = resample_poly(y, SR, sr).astype(np.float32)
        y_clean, _ = compress_internal_pauses(y, max_pause_frames=3, reject_over_frames=999)
        assert y_clean is not None
        y_aligned = align_with_stock_onset(y_clean, stock_onset, target_rms_db=-23.0)
        codes = encode_wav_to_codes(codec, y_aligned, eos_code, device)
        clean_real.append(
            {
                "id": r["id"],
                "text": r["text"],
                "codes_with_eos": codes,
                "n_frames": int(codes.shape[0]),
            }
        )

    pack = {
        "user_centroid": v10_pack["user_centroid"],
        "val_real": v10_pack["val_real"],
        "train_real": clean_real,
        "distill_kept": clean_breeze,
        "stats": {
            "dropped_glitch": dropped_glitch,
            "dropped_rate": dropped_rate,
            "compressed_pause": compressed_n,
            "kept_breeze": len(clean_breeze),
            "kept_real": len(clean_real),
        },
    }
    torch.save(pack, LOOP_PACK_PATH)
    print(
        f"Built clean-pause Loop pack in {time.time()-t0:.1f}s: "
        f"breeze={len(clean_breeze)} (dropped_glitch={dropped_glitch}, dropped_rate={dropped_rate}, "
        f"compressed={compressed_n}), real={len(clean_real)}",
        flush=True,
    )
    return pack


@torch.no_grad()
def encode_tts_prompt(full_omni, processor, text: str, sys_prompt: str) -> torch.Tensor:
    conv = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": text}]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    return encode_omni_inputs_embeds(full_omni, batch).to("cpu")


@torch.no_grad()
def build_tts_loop_item(
    full_omni,
    processor,
    text: str,
    codes_with_eos: torch.Tensor,
    sys_prompt: str,
    start_emb_cpu: torch.Tensor,
) -> Dict[str, Any]:
    p_embs = encode_tts_prompt(full_omni, processor, text, sys_prompt)
    return {
        "text": text,
        "sys": sys_prompt,
        "prompt_embeds": p_embs,
        "prompt_len": int(p_embs.shape[1]),
        "codes_with_eos": codes_with_eos.to("cpu"),
    }


@torch.no_grad()
def build_speech_embeds_from_item(
    full_omni,
    item: Dict[str, Any],
    start_emb: torch.Tensor,
    eos_code: int,
    device: str,
    dtype: torch.dtype,
    *,
    code_noise_prob: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    p_embs = item["prompt_embeds"].to(device=device, dtype=dtype)
    codes_t = item["codes_with_eos"].to(device=device, dtype=torch.long)
    in_codes = corrupt_input_codes(codes_t, eos_code, prob=code_noise_prob) if code_noise_prob > 0 else codes_t
    frame_embs = full_omni.model.get_audio_out_embeds(in_codes[:-1]).unsqueeze(0).to(dtype=dtype)
    full_embs = torch.cat([p_embs, start_emb, frame_embs], dim=1)
    return full_embs, codes_t, int(item["prompt_len"])


def compute_3pass_maskgit_loss(
    full_omni,
    h_audio: torch.Tensor,
    codes_t: torch.Tensor,
    eos_code: int,
    *,
    eos_margin: float = 4.5,
    eos_pen_weight: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """Exact 3-pass MaskGIT CE matching `sample_audio_frame` + Pass-1 onset anti-EOS guard."""
    dd = full_omni.model.depth_decoder
    f_tot, n_cb = codes_t.shape
    dev = codes_t.device

    # Pass 1: all 12 codebooks masked (scores c0..c11; dominates pitch/prosody/phoneme & EOS)
    m1 = torch.ones((f_tot, n_cb), dtype=torch.bool, device=dev)
    lg1 = dd(h_audio, codes_t, m1).to(torch.float32)
    ce1 = F.cross_entropy(lg1.transpose(1, 2), codes_t, reduction="none")
    # Emphasize c0..c3 (coarse acoustic/prosody) + final EOS frame across all codebooks
    w1 = torch.ones((f_tot, n_cb), dtype=torch.float32, device=dev)
    w1[:, :4] = 1.6
    w1[-1, :] = 2.0
    loss1 = (ce1 * w1).sum() / w1.sum()

    # Pass 2: c4..c11 masked (given c0..c3)
    m2 = torch.zeros((f_tot, n_cb), dtype=torch.bool, device=dev)
    m2[:, 4:] = True
    m2[-1, :] = True
    lg2 = dd(h_audio, codes_t, m2).to(torch.float32)
    ce2 = F.cross_entropy(lg2[:, 4:, :].transpose(1, 2), codes_t[:, 4:], reduction="mean")

    # Pass 3: c8..c11 masked (given c0..c7)
    m3 = torch.zeros((f_tot, n_cb), dtype=torch.bool, device=dev)
    m3[:, 8:] = True
    m3[-1, :] = True
    lg3 = dd(h_audio, codes_t, m3).to(torch.float32)
    ce3 = F.cross_entropy(lg3[:, 8:, :].transpose(1, 2), codes_t[:, 8:], reduction="mean")

    # Pass-1 onset anti-early-EOS margin ONLY on frames 0..3 (never suppresses final EOS!)
    n_on = min(4, max(1, f_tot - 1))
    max_speech = lg1[:n_on, :, :eos_code].max(dim=-1).values
    eos_logit = lg1[:n_on, :, eos_code]
    eos_pen = F.relu(eos_logit - (max_speech - eos_margin)).pow(2).mean()

    total = 0.50 * loss1 + 0.30 * ce2 + 0.20 * ce3 + eos_pen_weight * eos_pen
    return total, float(eos_pen.detach().item())


@torch.no_grad()
def build_retention_caches(
    full_omni,
    processor,
    model: LoopedLfm3Model,
    old_pack: Dict[str, Any],
    train_real: List[Dict[str, Any]],
    start_emb: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> Dict[str, List[Dict[str, Any]]]:
    """Precompute frozen `T=1` on-policy trajectories for EN TTS, Text QA, and real ZH ASR."""
    omni = full_omni.model
    # 1. EN TTS retention trajectories (exact T=1 stock codes)
    en_ret: List[Dict[str, Any]] = []
    for it in old_pack["en_tts_ret"]:
        p_embs = encode_tts_prompt(full_omni, processor, it["text"], it["system"]).to(device=device, dtype=dtype)
        codes = it["codes_with_eos"].to(device=device, dtype=torch.long)
        frame_embs = omni.get_audio_out_embeds(codes[:-1]).unsqueeze(0).to(dtype=dtype)
        full_embs = torch.cat([p_embs, start_emb, frame_embs], dim=1)
        en_ret.append(
            {
                "embeds": full_embs.to("cpu"),
                "prompt_len": int(p_embs.shape[1]),
                "codes": codes.to("cpu"),
            }
        )

    # 2. Text QA retention trajectories (from old_pack text_ret, prompt + T=1 response)
    text_ret: List[Dict[str, Any]] = []
    for it in old_pack["text_ret"]:
        full_ids = it["full_ids"].to(device=device, dtype=torch.long)
        if full_ids.ndim == 1:
            full_ids = full_ids.unsqueeze(0)
        embs = omni.get_input_embeddings()(full_ids).detach().to("cpu")
        text_ret.append({"embeds": embs, "prompt_len": int(it["prompt_len"])})

    # 3. Real user Chinese ASR retention trajectories
    asr_ret: List[Dict[str, Any]] = []
    for r in train_real:
        w16_p = VOICE_DIR / f"wav16k/{r['id']}.wav"
        if not w16_p.is_file():
            continue
        w16, _ = sf.read(w16_p, dtype="float32")
        conv = [
            {"role": "system", "content": "Perform ASR in Chinese."},
            {"role": "user", "content": [{"type": "audio", "audio": w16}]},
        ]
        b_p = processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        p_len = int(b_p["input_ids"].shape[1])
        conv_full = conv + [{"role": "assistant", "content": r["text"]}]
        b_f = processor.apply_chat_template(
            conv_full, add_generation_prompt=False, tokenize=True, return_dict=True, return_tensors="pt"
        )
        embs = encode_omni_inputs_embeds(full_omni, b_f).to("cpu")
        asr_ret.append({"embeds": embs, "prompt_len": p_len})

    return {"en_ret": en_ret, "text_ret": text_ret, "asr_ret": asr_ret}


@torch.no_grad()
def generate_loop_tts(
    full_omni,
    processor,
    model: LoopedLfm3Model,
    text: str,
    sys_prompt: str,
    start_emb: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    *,
    depth: int = 2,
    temperature: float = 0.0,
    rep_penalty: float = 1.2,
    max_frames: int = 135,
    seed: int = 0,
) -> Dict[str, Any]:
    p_embs = encode_tts_prompt(full_omni, processor, text, sys_prompt).to(device=device, dtype=dtype)
    init_embs = torch.cat([p_embs, start_emb], dim=1)
    cache = LoopedLfm3Cache(model.text_config, depth)
    rt = LoopRuntimeOptions(depth=depth)
    h = model.forward_hidden(inputs_embeds=init_embs, cache=cache, runtime=rt)[:, -1, :][0]

    torch.manual_seed(seed)
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    eos_code = int(full_omni.config.audio_eos_code)
    frames: List[torch.Tensor] = []
    hit_eos = False
    for _ in range(max_frames):
        hist = torch.stack(frames[-64:]) if frames else None
        frame = full_omni.sample_audio_frame(
            h,
            temperature=temperature,
            top_k=50 if temperature > 0.0 else None,
            repetition_penalty=rep_penalty,
            history=hist,
        )
        if bool((frame == eos_code).any().item()):
            hit_eos = True
            break
        frames.append(frame)
        f_emb = full_omni.model.get_audio_out_embeds(frame.unsqueeze(0)).unsqueeze(0).to(dtype=dtype)
        h = model.forward_hidden(inputs_embeds=f_emb, cache=cache, runtime=rt)[:, -1, :][0]

    if not frames:
        wav_24k = np.zeros(2400, dtype=np.float32)
    else:
        codes_speech = torch.stack(frames, dim=0).cpu()
        dec = processor.audio_tokenizer.decode(codes_speech.transpose(0, 1).unsqueeze(0)).audio_values
        wav_24k = dec.reshape(-1).detach().to(torch.float32).cpu().numpy()
    return {
        "wav": wav_24k,
        "n_frames": len(frames),
        "ended_eos": hit_eos,
        "dur_sec": round(len(wav_24k) / 24000.0, 2),
    }


@torch.no_grad()
def eval_loop_val_set(
    full_omni,
    processor,
    model: LoopedLfm3Model,
    val_items: Sequence[Dict[str, Any]],
    sys_prompt: str,
    user_centroid: np.ndarray,
    start_emb: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    *,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    model.eval()
    f0s, coss, cers = [], [], []
    eos_n = 0
    stalls = 0
    rows = []
    for idx, it in enumerate(val_items):
        n_zh = max(1, sum(1 for c in it["text"] if "\u4e00" <= c <= "\u9fff"))
        max_f = min(135, max(45, int(n_zh * 6.5) + 18))
        g = generate_loop_tts(
            full_omni,
            processor,
            model,
            it["text"],
            sys_prompt,
            start_emb,
            device,
            dtype,
            depth=2,
            temperature=temperature,
            rep_penalty=1.2,
            max_frames=max_f,
            seed=100 + idx,
        )
        feat = extract_voice_features(g["wav"], 24000)
        cos = float(cos_sim(feat["mfcc_vec"], user_centroid))
        # Use frozen stock T=1 full_omni ASR judge
        model._set_core_lora_context(False)
        model._set_coda_lora_context(False)
        hyp = run_lfm3_asr(full_omni, processor, g["wav"], device)
        cer = zh_cer(it["text"], hyp) * 100.0
        stalled = (not g["ended_eos"]) or (g["n_frames"] == 0) or (cer > 35.0)
        if g["ended_eos"]:
            eos_n += 1
        if stalled:
            stalls += 1
        if feat["f0_hz"] > 0:
            f0s.append(feat["f0_hz"])
        coss.append(cos)
        cers.append(cer)
        rows.append(
            {
                "id": it["id"],
                "f0": feat["f0_hz"],
                "cos": round(cos, 4),
                "cer": round(cer, 2),
                "eos": g["ended_eos"],
                "nf": g["n_frames"],
                "asr": hyp,
            }
        )

    mean_f0 = round(float(np.mean(f0s)), 1) if f0s else 0.0
    mean_cos = round(float(np.mean(coss)), 4)
    mean_cer = round(float(np.mean(cers)), 2)
    eos_pct = round(100.0 * eos_n / max(1, len(val_items)), 1)
    score = (
        3.5 * mean_cos
        - 6.0 * (mean_cer / 100.0)
        - 2.5 * stalls
        + 2.0 * (eos_pct / 100.0)
        - 1.5 * (abs(mean_f0 - 125.8) / 100.0)
    )
    return {
        "sys": sys_prompt,
        "temp": temperature,
        "mean_f0_hz": mean_f0,
        "mean_cos_user": mean_cos,
        "mean_cer_pct": mean_cer,
        "eos_pct": eos_pct,
        "stalls": stalls,
        "score": round(score, 4),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train LoopLFM3 (T=2) adapter on distilled Chinese user-voice corpus")
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--entry-rank", type=int, default=64)
    ap.add_argument("--mixer-rank", type=int, default=64)
    ap.add_argument("--core-lora-rank", type=int, default=16)
    ap.add_argument("--coda-lora-rank", type=int, default=16)
    ap.add_argument("--coda-lora-layers", type=int, default=6)
    ap.add_argument("--gate-lr", type=float, default=2e-3)
    ap.add_argument("--bridge-lr", type=float, default=3e-4)
    ap.add_argument("--lora-lr", type=float, default=1.2e-4)
    ap.add_argument("--aux-lr", type=float, default=4e-4)
    ap.add_argument("--lam-aux", type=float, default=0.08)
    ap.add_argument("--lam-en-kl", type=float, default=0.80)
    ap.add_argument("--lam-en-mse", type=float, default=0.25)
    ap.add_argument("--lam-text-kl", type=float, default=0.60)
    ap.add_argument("--lam-asr-kl", type=float, default=0.40)
    ap.add_argument("--lam-eos-guard", type=float, default=1.50)
    ap.add_argument("--out-dir", type=Path, default=LOOP_OUT_DIR)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16
    t0 = time.time()

    full_omni, processor = load_lfm3_omni_full(str(MODEL_DIR), device=device, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)
    processor.audio_tokenizer.to(device).eval()
    for p in processor.audio_tokenizer.parameters():
        p.requires_grad_(False)

    eos_id, _ = _eos_ids_from_omni(full_omni, processor.tokenizer)
    eos_code = int(full_omni.config.audio_eos_code)
    audio_start_id = int(full_omni.config.audio_start_token_id)
    start_emb = (
        full_omni.model.get_input_embeddings()(
            torch.tensor([[audio_start_id]], dtype=torch.long, device=device)
        )
        .detach()
        .to(dtype=dtype)
    )

    pack = build_or_load_clean_loop_pack(full_omni, processor, device)
    old_pack = torch.load(DATASET_DIR / "dataset_pack.pt", weights_only=False)
    user_centroid = pack["user_centroid"]

    tc = full_omni.config.text_config
    cfg = LoopAdapterConfig(
        hidden_size=int(tc.hidden_size),
        intermediate_size=int(tc.intermediate_size),
        num_hidden_layers=int(tc.num_hidden_layers),
        core_start=6,
        core_end=18,
        default_passes=2,
        max_trained_passes=2,
        entry_rank=args.entry_rank,
        mixer_rank=args.mixer_rank,
        use_cross_pass_mixer=True,
        per_pass_conditioning=True,
        core_lora_rank=args.core_lora_rank,
        core_lora_alpha=float(args.core_lora_rank * 2),
        coda_lora_rank=args.coda_lora_rank,
        coda_lora_alpha=float(args.coda_lora_rank * 2),
        coda_lora_layers=args.coda_lora_layers,
        norm_eps=float(getattr(tc, "norm_eps", 1e-6)),
    )
    model = LoopedLfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head)
    aux_head = SpeechLatentHorizonHead(hidden_size=int(tc.hidden_size), bottleneck=256).to(
        device=device, dtype=torch.float32
    )
    n_adapter = sum(p.numel() for p in model.trainable_parameters())
    print(
        f"=== LoopLFM3 (T=2) ZH VOICE DISTILLATION ===\n"
        f"  adapter_trainable={n_adapter/1e6:.2f}M (loop-lfm3-v1, base 2B + DepthDecoder 100% FROZEN)\n"
        f"  core_r={args.core_lora_rank}, coda_r={args.coda_lora_rank} (L18..{17+args.coda_lora_layers}), "
        f"entry_r={args.entry_rank}, mixer_r={args.mixer_rank}\n"
        f"  breeze_clean={len(pack['distill_kept'])}, real={len(pack['train_real'])}, steps={args.steps}",
        flush=True,
    )

    # Pre-encode prompts for BOTH anchors (50% PLAIN_SYS clean Mandarin Pass-0 + 50% MALE_SYS)
    t_enc = time.time()
    pool_breeze_plain = [
        build_tts_loop_item(full_omni, processor, r["text"], r["codes_with_eos"], PLAIN_SYS, start_emb.cpu())
        for r in pack["distill_kept"]
    ]
    pool_breeze_male = [
        build_tts_loop_item(full_omni, processor, r["text"], r["codes_with_eos"], MALE_SYS, start_emb.cpu())
        for r in pack["distill_kept"]
    ]
    pool_real_plain = [
        build_tts_loop_item(full_omni, processor, r["text"], r["codes_with_eos"], PLAIN_SYS, start_emb.cpu())
        for r in pack["train_real"]
    ]
    pool_real_male = [
        build_tts_loop_item(full_omni, processor, r["text"], r["codes_with_eos"], MALE_SYS, start_emb.cpu())
        for r in pack["train_real"]
    ]
    ret = build_retention_caches(full_omni, processor, model, old_pack, pack["train_real"], start_emb, device, dtype)
    print(
        f"  Encoded pools in {time.time()-t_enc:.1f}s | en_ret={len(ret['en_ret'])} "
        f"text_ret={len(ret['text_ret'])} asr_ret={len(ret['asr_ret'])}",
        flush=True,
    )

    val_items = [{"id": r["id"], "text": r["text"]} for r in pack["val_real"]] + [
        {"id": "val_ex_01", "text": "雨后初晴的午后，微风轻轻吹过安静的阳台。"},
        {"id": "val_ex_02", "text": "这碗刚煮好的热汤散发着清淡的香味，趁热喝刚刚好。"},
        {"id": "val_ex_03", "text": "路口转角那家老书店今天刚到了一批新书。"},
        {"id": "val_sh_01", "text": "明天下雨。"},
        {"id": "val_sh_02", "text": "三个小时。"},
    ]

    # 5-group decoupled AdamW (exact train_omni_loop_v2 recipe)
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

    aux_wd = [p for p in aux_head.parameters() if p.ndim >= 2]
    aux_nowd = [p for p in aux_head.parameters() if p.ndim < 2]
    param_groups = [
        {"params": gate_nowd, "lr": args.gate_lr, "weight_decay": 0.0, "kind": "gate"},
        {"params": bridge_wd, "lr": args.bridge_lr, "weight_decay": 0.01, "kind": "bridge"},
        {"params": bridge_nowd, "lr": args.bridge_lr, "weight_decay": 0.0, "kind": "bridge"},
        {"params": lora_wd, "lr": args.lora_lr, "weight_decay": 0.01, "kind": "lora"},
        {"params": lora_nowd, "lr": args.lora_lr, "weight_decay": 0.0, "kind": "lora"},
        {"params": aux_wd, "lr": args.aux_lr, "weight_decay": 0.01, "kind": "aux"},
        {"params": aux_nowd, "lr": args.aux_lr, "weight_decay": 0.0, "kind": "aux"},
    ]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    all_trainable = list(model.trainable_parameters()) + list(aux_head.parameters())

    warmup = max(20, args.steps // 10)

    def lr_scale(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, args.steps - warmup))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    b_deck: List[int] = []

    def next_breeze_idx() -> int:
        nonlocal b_deck
        if not b_deck:
            b_deck = list(range(len(pool_breeze_plain)))
            random.shuffle(b_deck)
        return b_deck.pop()

    eval_steps = sorted(set([80, 140, 200, 260, args.steps]))
    history: List[Dict[str, Any]] = []
    best_sc = -1e9
    best_info: Optional[Dict[str, Any]] = None

    for step in range(1, args.steps + 1):
        model.train()
        aux_head.train()
        sc = lr_scale(step - 1)
        for grp in optimizer.param_groups:
            base = {
                "gate": args.gate_lr,
                "bridge": args.bridge_lr,
                "lora": args.lora_lr,
                "aux": args.aux_lr,
            }[grp["kind"]]
            grp["lr"] = base * sc
        optimizer.zero_grad(set_to_none=True)

        tts_sum = 0.0
        aux_sum = 0.0
        eos_p_sum = 0.0

        # 1. Target Chinese speech distillation (85% clean-pause Breeze + 15% real; 50/50 PLAIN/MALE anchor)
        for mb_i in range(args.grad_accum):
            use_plain = ((step + mb_i) % 2 == 0)
            if random.random() < 0.15:
                it = random.choice(pool_real_plain if use_plain else pool_real_male)
            else:
                idx = next_breeze_idx()
                it = pool_breeze_plain[idx] if use_plain else pool_breeze_male[idx]

            full_embs, codes_t, p_len = build_speech_embeds_from_item(
                full_omni, it, start_emb, eos_code, device, dtype, code_noise_prob=0.08
            )
            stem = model.compute_stem(inputs_embeds=full_embs)
            outs, core_states = model.forward_from_stem(
                stem, depth=2, use_checkpointing=True, return_core_states=True
            )
            h_audio = outs[-1][0, p_len : p_len + int(codes_t.shape[0]), :]
            l_tts, ep = compute_3pass_maskgit_loss(full_omni, h_audio, codes_t, eos_code)
            loss = l_tts
            if args.lam_aux > 0.0 and core_states:
                l_aux = aux_head.compute_loss(core_states[-1], stem["s0"], p_len)
                if l_aux is not None:
                    loss = loss + args.lam_aux * l_aux
                    aux_sum += float(l_aux.detach().item())
            (loss / float(args.grad_accum)).backward()
            tts_sum += float(l_tts.detach().item()) / float(args.grad_accum)
            eos_p_sum += ep / float(args.grad_accum)

        # 2. EVERY STEP: On-Policy T=1 EN TTS DepthDecoder KL + hidden MSE retention
        en_it = random.choice(ret["en_ret"])
        en_embs = en_it["embeds"].to(device=device, dtype=dtype)
        en_stem = model.compute_stem(inputs_embeds=en_embs)
        en_out = model.forward_from_stem(en_stem, depth=2, use_checkpointing=True)[-1]
        en_kl, en_mse = speech_depth_retention_loss(
            full_omni, en_out, en_stem["t1_normed"], int(en_it["prompt_len"]), en_it["codes"]
        )
        (args.lam_en_kl * en_kl + args.lam_en_mse * en_mse).backward()

        # 3. EVERY STEP: On-Policy T=1 Text QA sparse top-k KL + premature-EOS guard
        t_it = random.choice(ret["text_ret"])
        t_embs = t_it["embeds"].to(device=device, dtype=dtype)
        t_plen = int(t_it["prompt_len"])
        t_stem = model.compute_stem(inputs_embeds=t_embs)
        t1_n = t_stem["t1_normed"]
        w_start = max(0, t_plen - 1)
        t_idx, t_lp = extract_topk_teacher(model, t1_n[:, w_start:, :])
        t_out = model.forward_from_stem(t_stem, depth=2, use_checkpointing=True)[-1]
        t_kl = chunked_sparse_kl(model, t_out[:, w_start:, :], t_idx, t_lp)
        # One-sided premature-EOS guard on non-terminal assistant positions
        eos_guard_loss = torch.tensor(0.0, device=device)
        if t_out.shape[1] - w_start > 2:
            st_nonterm = model.project_logits(t_out[:, w_start:-2, :]).to(torch.float32)
            with torch.no_grad():
                t1_nonterm = model.project_logits(t1_n[:, w_start:-2, :]).to(torch.float32)
                t1_eos = F.log_softmax(t1_nonterm, dim=-1)[..., eos_id]
            st_eos = F.log_softmax(st_nonterm, dim=-1)[..., eos_id]
            eos_guard_loss = F.relu(st_eos - t1_eos).pow(2).mean()
        (args.lam_text_kl * (t_kl + args.lam_eos_guard * eos_guard_loss)).backward()

        # 4. Every 2nd step: Real user ZH ASR sparse top-k KL retention
        asr_kl_val = 0.0
        if step % 2 == 0 and ret["asr_ret"]:
            a_it = random.choice(ret["asr_ret"])
            a_embs = a_it["embeds"].to(device=device, dtype=dtype)
            a_plen = int(a_it["prompt_len"])
            a_stem = model.compute_stem(inputs_embeds=a_embs)
            a_w = max(0, a_plen - 1)
            a_idx, a_lp = extract_topk_teacher(model, a_stem["t1_normed"][:, a_w:, :])
            a_out = model.forward_from_stem(a_stem, depth=2, use_checkpointing=True)[-1]
            a_kl = chunked_sparse_kl(model, a_out[:, a_w:, :], a_idx, a_lp)
            (args.lam_asr_kl * a_kl).backward()
            asr_kl_val = float(a_kl.detach().item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        if math.isfinite(gnorm):
            optimizer.step()

        if step == 1 or step % 20 == 0:
            g_entry = float(model.workspace_entry.g_state[0].detach().item()) if hasattr(model.workspace_entry, "g_state") else 0.0
            print(
                f"step {step:3d}/{args.steps} | tts={tts_sum:.3f} aux={aux_sum/args.grad_accum:.3f} "
                f"en_kl={float(en_kl.item()):.3f} t_kl={float(t_kl.item()):.3f} asr_kl={asr_kl_val:.3f} "
                f"gn={gnorm:.2f} lr_sc={sc:.2f} | {time.time()-t0:.0f}s",
                flush=True,
            )

        if step in eval_steps:
            ckpt_dir = args.out_dir / f"step_{step:03d}"
            model.save_adapter(ckpt_dir, extra_meta={"step": step, "task": "zh_voice_distill_v11_loop"})
            vm_plain = eval_loop_val_set(
                full_omni, processor, model, val_items, PLAIN_SYS, user_centroid, start_emb, device, dtype, temperature=0.0
            )
            vm_male = eval_loop_val_set(
                full_omni, processor, model, val_items, MALE_SYS, user_centroid, start_emb, device, dtype, temperature=0.0
            )
            print(
                f"  [VAL step {step:3d} temp=0.0]\n"
                f"    PLAIN ('Perform TTS in Chinese.'): F0={vm_plain['mean_f0_hz']:5.1f}Hz cos={vm_plain['mean_cos_user']:.4f} "
                f"CER={vm_plain['mean_cer_pct']:5.2f}% eos={vm_plain['eos_pct']:5.1f}% stalls={vm_plain['stalls']} score={vm_plain['score']:.4f}\n"
                f"    MALE  ('...using a male voice.'):  F0={vm_male['mean_f0_hz']:5.1f}Hz cos={vm_male['mean_cos_user']:.4f} "
                f"CER={vm_male['mean_cer_pct']:5.2f}% eos={vm_male['eos_pct']:5.1f}% stalls={vm_male['stalls']} score={vm_male['score']:.4f}",
                flush=True,
            )
            rec = {"step": step, "ckpt": str(ckpt_dir), "plain": vm_plain, "male": vm_male}
            history.append(rec)
            top_here = vm_plain if vm_plain["score"] >= vm_male["score"] else vm_male
            top_anchor = "plain" if vm_plain["score"] >= vm_male["score"] else "male"
            if top_here["score"] > best_sc:
                best_sc = top_here["score"]
                best_info = {"step": step, "anchor": top_anchor, "ckpt": str(ckpt_dir), "metrics": top_here}
                model.save_adapter(
                    args.out_dir / "best",
                    extra_meta={"step": step, "best_anchor": top_anchor, "score": best_sc, "task": "zh_voice_distill_v11_loop"},
                )

    summary = {
        "best": best_info,
        "history": [
            {
                "step": h["step"],
                "ckpt": h["ckpt"],
                "plain": {k: v for k, v in h["plain"].items() if k != "rows"},
                "male": {k: v for k, v in h["male"].items() if k != "rows"},
            }
            for h in history
        ],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nDONE in {time.time()-t0:.1f}s | best={best_info}", flush=True)


if __name__ == "__main__":
    main()
