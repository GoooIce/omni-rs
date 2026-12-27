#!/usr/bin/env python3
"""Step 2 (V17): Controlled Pure-Audio De-Accenting Dual-Arm Trainer (Arm K1 vs Arm K2).

Starts strictly from clean unmodified Stock `LFM3-Omni-2B` (AudioEncoder, AudioProjector,
LiquidCodec 100% FROZEN; ZERO Stock audio replay!).
Uses official Liquid AI `audio` mode prompt & supervision (`audio-new-voice.md`):
  system = "Perform TTS in Chinese using a female voice."
  assistant = "<|audio_start|><|audio_out|>*(T+1)<|im_end|>\n"
  prompt fully masked (-100), explicit supervision on final EOS_CODE frame + `<|im_end|>\n`.

Two strictly controlled arms on identical 4-5h Kokoro-82M-v1.1-zh (zf_039) 12-codebook corpus:
  - `arm_k1` (Frozen LM + Full 83.9M DepthDecoder + Subspace SIGReg 0.02):
      * `language_model` 100% FROZEN (0 trainable params).
      * Full `DepthDecoder` (83.9M params, all 64 tensors incl. `depth_embeddings` & 22 linear layers) unfrozen.
      * Subspace SIGReg (`weight = 0.02`) on `depth_decoder.depth_linear(latents)` conditioning interface.
      * Because LM + `codebook_embedding` are 100% frozen, precomputes exact frozen LM `latents` once
        for bit-exact fast DepthDecoder training!
  - `arm_k2` (LM LoRA r=32/α=64 + Full 83.9M DepthDecoder + Subspace SIGReg 0.02 + Pure-Text KL):
      * `LM LoRA r=32, alpha=64` (142 linear layers, `lm_lr = 1.0e-4`) + full 83.9M `DepthDecoder` (`dd_lr = 1.0e-4`).
      * Subspace SIGReg (`weight = 0.02`) directly on LM->DepthDecoder conditioning `latents` `[N, 2048]`.
      * Mixes 12% pure-text QA with Frozen-Stock pure-text KL (`0.85 KL + 0.15 CE`, T=1.5) to protect 7/7 text QA.
      * ZERO Stock audio replay!

Saves ONLY compact checkpoints (`depth_decoder.safetensors` ~168 MB BF16, plus `lm_adapter.safetensors` ~45 MB
for Arm K2) — 1:1 Rust static-merge compatible, zero 4GB weight bloat.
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
from safetensors.torch import save_file as save_safetensors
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

from build_stage1_zh_qa_dataset import QA_SYSTEM_PROMPT, _normalize_text
from build_v16_arma2_scaled_dataset import DEFAULT_CANARY_META, build_extended_leakage_guard
from build_v16_arma_dataset import ADVICE_TEXT, OFFICIAL_TTS_ZH_FEMALE, WEATHER_TEXT, check_text_leakage
from build_v17_kokoro_deaccent_dataset import S01_TO_S10
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, MODEL_DIR, _extract_valid_frames
from eval_zh_duplex import normalize_zh_for_cer, zh_cer
import local_hooks as LH
from train_stage1b_interleaved import _sha256_file
from train_v13a_v2_distill import kl_distill_logits
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_V14_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "dataset"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent"

PROBE_4_SENTENCES: List[Tuple[str, str]] = [
    ("weather", WEATHER_TEXT),
    ("advice", ADVICE_TEXT),
    ("TTS01", FIXED_TTS_OOD_SENTENCES[0][1]),
    ("TTS02", FIXED_TTS_OOD_SENTENCES[1][1]),
]


class SubspaceSIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization (Epps-Pulley CF test on random 1D subspace projections).

    Applies per-token unit-RMS normalization first so pretrained LFM3 hidden-state global scale
    is preserved while strictly penalizing low-rank / subspace collapse and non-Gaussian anisotropy.
    Zero trainable parameters; zero runtime overhead.
    """

    def __init__(self, num_slices: int = 256, num_knots: int = 17, t_max: float = 3.0) -> None:
        super().__init__()
        self.num_slices = int(num_slices)
        t = torch.linspace(0.0, float(t_max), int(num_knots), dtype=torch.float32)
        dt = float(t_max) / max(1, int(num_knots) - 1)
        weights = torch.full((int(num_knots),), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        phi = torch.exp(-0.5 * (t ** 2))
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("w", weights * phi, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: [N, D] conditioning hidden states."""
        if z.ndim != 2 or z.shape[0] < 4:
            return z.sum() * 0.0
        zf = z.to(torch.float32)
        # Unit-RMS per token: preserves pretrained global scale while enforcing isotropic N(0, I) across D
        rms = torch.sqrt(zf.square().mean(dim=-1, keepdim=True) + 1e-6)
        zn = zf / rms
        d = int(zn.shape[1])
        # Random unit-norm projection directions A: [D, M]
        proj = torch.randn((d, self.num_slices), device=zn.device, dtype=torch.float32)
        proj = F.normalize(proj, dim=0, eps=1e-8)
        u = zn @ proj  # [N, M]
        # Characteristic function evaluation at knots t: [N, M, K]
        ut = u.unsqueeze(-1) * self.t.to(device=zn.device)
        ec_re = torch.cos(ut).mean(dim=0)  # [M, K]
        ec_im = torch.sin(ut).mean(dim=0)  # [M, K]
        phi = self.phi.to(device=zn.device)
        w = self.w.to(device=zn.device)
        err = ((ec_re - phi) ** 2 + ec_im ** 2) * w
        # Scale-normalized Epps-Pulley statistic (mean over slices)
        return err.sum(dim=-1).mean()


def compute_effective_rank(x: torch.Tensor, eps: float = 1e-8) -> float:
    if x.ndim != 2 or x.shape[0] < 2:
        return 0.0
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    p = (s ** 2) / (s ** 2).sum().clamp_min(eps)
    p = p.clamp_min(eps)
    return float(torch.exp(-(p * p.log()).sum()).item())


class PureAudioPromptBuilder:
    """Official Liquid AI `audio-new-voice.md` pure `audio` mode + pure-text QA sequence builder."""

    def __init__(self, processor: Any, config: Any) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.audio_out_token = str(processor.audio_out_token)
        self.audio_out_token_id = int(config.audio_out_token_id)
        self.audio_start_token_id = int(config.audio_start_token_id)
        self.audio_eos_code = int(config.audio_eos_code)
        self.num_codebooks = int(config.num_codebooks)
        self.pad_token_id = int(
            self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        )
        # Verify exact `<|im_end|>\n` token IDs
        self.end_turn_ids: List[int] = self.tokenizer("<|im_end|>\n", add_special_tokens=False)["input_ids"]
        assert len(self.end_turn_ids) >= 1, "Failed to tokenize <|im_end|>\\n"
        self._prompt_cache: Dict[Tuple[str, str], List[int]] = {}

    def get_prompt_ids(self, system_prompt: str, user_text: str) -> List[int]:
        key = (system_prompt, user_text)
        cached = self._prompt_cache.get(key)
        if cached is not None:
            return cached
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        prompt_str = self.processor.apply_chat_template(
            conv, add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        ids = self.tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        self._prompt_cache[key] = ids
        return ids

    def build_audio_example(self, text: str, frames_f12: torch.Tensor) -> Tuple[List[int], List[int], torch.Tensor]:
        """Official `audio-new-voice.md` sequence: prompt + <|audio_start|> + <|audio_out|>*(T+1) + <|im_end|>\\n."""
        prompt_ids = self.get_prompt_ids(OFFICIAL_TTS_ZH_FEMALE, text)
        eos_row = torch.full((1, self.num_codebooks), self.audio_eos_code, dtype=torch.long)
        codes_t = torch.cat([frames_f12.to(torch.long), eos_row], dim=0)
        n_total = int(codes_t.shape[0])
        answer_ids = [self.audio_start_token_id] + [self.audio_out_token_id] * n_total + self.end_turn_ids
        answer_labels = [-100] + [-100] * n_total + list(self.end_turn_ids)
        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_labels
        return input_ids, labels, codes_t

    def build_text_qa_example(self, user_text: str, assistant_text: str) -> Tuple[List[int], List[int]]:
        prompt_ids = self.get_prompt_ids(QA_SYSTEM_PROMPT, user_text)
        ans_ids = self.tokenizer(assistant_text + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        return prompt_ids + ans_ids, [-100] * len(prompt_ids) + list(ans_ids)


def load_text_qa_pool(base_dir: Path, v14_dir: Path, seed: int) -> List[Dict[str, str]]:
    """Load strictly zero-leakage Chinese pure-text QA pairs for Arm K2 Frozen-Stock KL guardrail."""
    exact_norms, banned_subs, bench_norms = build_extended_leakage_guard(DEFAULT_CANARY_META)
    for _, s_txt in S01_TO_S10:
        exact_norms.add(_normalize_text(s_txt))
        zt = normalize_zh_for_cer(s_txt)
        if len(zt) >= 7:
            bench_norms.append(zt)

    def _load(p: Path) -> List[Dict[str, Any]]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []

    out: List[Dict[str, str]] = []
    seen = set()
    for src in (_load(base_dir / "train.jsonl"), _load(v14_dir / "v14_open_train.jsonl")):
        for r in src:
            ut = str(r.get("user_text") or "").strip()
            at = str(r.get("assistant_text") or "").strip()
            if not ut or not at or len(ut) < 4 or len(at) < 8 or len(at) > 120:
                continue
            if r.get("task") == "speech_asr" or ut == at:
                continue
            if check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is not None:
                continue
            if check_text_leakage(at, exact_norms, banned_subs, bench_norms) is not None:
                continue
            key = (_normalize_text(ut), _normalize_text(at))
            if key in seen:
                continue
            seen.add(key)
            out.append({"user_text": ut, "assistant_text": at})

    rng = random.Random(seed)
    rng.shuffle(out)
    return out


def compute_dd_masked_loss(
    depth_decoder: nn.Module,
    latents: torch.Tensor,
    codes: torch.Tensor,
    *,
    eos_code: int,
    num_codebooks: int,
    cb0_weight: float = 1.0,
    rng_gen: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Official LFM3 DepthDecoder masked codebook CE + EOS frame supervision, returning (loss, depth_cond, cb0_loss)."""
    n_frames = int(codes.shape[0])
    device = codes.device
    if rng_gen is not None:
        ratio = torch.rand((n_frames, 1), generator=rng_gen).to(device=device)
        masked = torch.rand((n_frames, num_codebooks), generator=rng_gen).to(device=device) < ratio
    else:
        ratio = torch.rand((n_frames, 1), device=device)
        masked = torch.rand((n_frames, num_codebooks), device=device) < ratio
    masked |= ~masked.any(-1, keepdim=True)
    is_eos_row = (codes == eos_code).all(-1, keepdim=True)
    masked |= is_eos_row

    # Expose conditioning interface `depth_linear(latents)` cleanly (exact same op as `depth_decoder.forward`)
    depth_in_proj = depth_decoder.depth_linear(latents).unflatten(-1, (depth_decoder.num_codebooks, depth_decoder.hidden_size))
    code_embeds = depth_decoder.embed_codes(codes)
    depth_in = depth_in_proj + torch.where(masked[..., None], depth_decoder.mask_embedding.to(code_embeds.dtype), code_embeds)
    depth_out = depth_decoder.trunk(depth_in)
    logits = torch.stack(
        [emb.logits(depth_out[:, idx]) for idx, emb in enumerate(depth_decoder.depth_embeddings)], dim=1
    )

    per_cb = F.cross_entropy(logits.transpose(1, 2).float(), codes, reduction="none")
    if cb0_weight != 1.0:
        cb_w = torch.ones((1, num_codebooks), device=device, dtype=torch.float32)
        cb_w[0, 0] = float(cb0_weight)
        w = masked.float() * cb_w
        loss = (per_cb * w).sum() / w.sum().clamp_min(1.0)
    else:
        loss = (per_cb * masked.float()).sum() / masked.float().sum().clamp_min(1.0)

    m_f = masked.float()
    cb0_val = float((per_cb[:, 0].detach() * m_f[:, 0]).sum().item() / m_f[:, 0].sum().clamp_min(1.0).item())
    # Per-frame conditioning vector [N, depth_hidden] for Arm K1 SIGReg
    depth_cond = depth_in_proj.mean(dim=1)
    return loss, depth_cond, cb0_val


@torch.no_grad()
def evaluate_4sent_probe(
    full_omni: Any,
    processor: Any,
    codec: Any,
    lora_wrapper: Optional[DuplexT1LoRAModel],
    device: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate 4 fixed sentences in pure `audio` mode (with BF16 DepthDecoder matching saved checkpoint)
    and score strictly with FROZEN Stock ASR."""
    full_omni.eval()
    if lora_wrapper is not None:
        lora_wrapper.eval()

    dd = full_omni.model.depth_decoder
    orig_dd_dtype = next(dd.parameters()).dtype
    saved_fp32_dd: Optional[Dict[str, torch.Tensor]] = None
    if orig_dd_dtype != torch.bfloat16:
        saved_fp32_dd = {k: v.detach().cpu().clone() for k, v in dd.state_dict().items()}
        dd.to(dtype=torch.bfloat16)

    eos_code = int(full_omni.config.audio_eos_code)
    items: List[Tuple[str, str, np.ndarray, int, bool]] = []
    try:
        for tag, sent in PROBE_4_SENTENCES:
            conv = [
                {"role": "system", "content": OFFICIAL_TTS_ZH_FEMALE},
                {"role": "user", "content": sent},
            ]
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
                pcm16 = np.zeros(1600, dtype=np.float32)
            items.append((tag, sent, pcm16, len(frames), hit_eos))

        # Score with FROZEN UNMODIFIED Stock ASR (disable LM LoRA if present; AudioEncoder/Projector are already 100% frozen Stock!)
        if lora_wrapper is not None:
            lora_wrapper._set_lora_enabled(False)
        cers: List[float] = []
        eos_ok = 0
        per_sent: Dict[str, Any] = {}
        try:
            for tag, sent, pcm16, nf, hit_eos in items:
                hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, pcm16, device=device) if nf > 0 else ""
                cer = round(float(zh_cer(sent, hyp)), 4) if nf > 0 else 1.0
                cers.append(cer)
                if hit_eos:
                    eos_ok += 1
                per_sent[tag] = {"frames": nf, "hit_eos": hit_eos, "cer": cer, "asr": hyp}
        finally:
            if lora_wrapper is not None:
                lora_wrapper._set_lora_enabled(True)
    finally:
        if saved_fp32_dd is not None:
            dd.to(dtype=orig_dd_dtype)
            dd.load_state_dict({k: v.to(device=device, dtype=orig_dd_dtype) for k, v in saved_fp32_dd.items()}, strict=True)
            del saved_fp32_dd

    mean_cer = round(float(np.mean(cers)), 4)
    return {
        "probe_4sent_cer_mean": mean_cer,
        "probe_4sent_cer_median": round(float(np.median(cers)), 4),
        "probe_4sent_eos_rate": round(eos_ok / max(1, len(items)), 4),
        "cer_pass_lt_0p05": bool(mean_cer < 0.05 and eos_ok == len(items)),
        "per_sentence": per_sent,
    }


def save_v17_checkpoint(
    out_dir: Path,
    *,
    arm: str,
    step: int,
    depth_decoder: nn.Module,
    lora_wrapper: Optional[DuplexT1LoRAModel],
    metrics: Dict[str, Any],
    args_dict: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dd_tensors = {
        k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous()
        for k, v in depth_decoder.state_dict().items()
    }
    dd_path = out_dir / "depth_decoder.safetensors"
    save_safetensors(dd_tensors, str(dd_path))

    lm_file: Optional[str] = None
    lm_sha: Optional[str] = None
    lm_mb = 0.0
    lm_rank = 0
    lm_alpha = 0.0
    if lora_wrapper is not None:
        lm_tensors: Dict[str, torch.Tensor] = {}
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lm_tensors[f"{pfx}.lora_a"] = lora.lora_a.detach().to("cpu", dtype=torch.float32).contiguous()
                lm_tensors[f"{pfx}.lora_b"] = lora.lora_b.detach().to("cpu", dtype=torch.float32).contiguous()
        lm_path = out_dir / "lm_adapter.safetensors"
        save_safetensors(lm_tensors, str(lm_path))
        lm_file = "lm_adapter.safetensors"
        lm_sha = _sha256_file(lm_path)
        lm_mb = round(lm_path.stat().st_size / (1024.0 * 1024.0), 2)
        lm_rank = int(lora_wrapper.rank)
        lm_alpha = float(lora_wrapper.alpha)

    cfg = {
        "format": "lfm3-v17-kokoro-deaccent-v1",
        "arm": arm,
        "base_model": str(MODEL_DIR),
        "step": int(step),
        "lm_lora_rank": lm_rank,
        "lm_lora_alpha": lm_alpha,
        "lm_adapter_file": lm_file,
        "lm_adapter_sha256": lm_sha,
        "lm_adapter_size_mb": lm_mb,
        "depth_decoder_full_tuned": True,
        "depth_decoder_file": "depth_decoder.safetensors",
        "depth_decoder_sha256": _sha256_file(dd_path),
        "depth_decoder_size_mb": round(dd_path.stat().st_size / (1024.0 * 1024.0), 2),
        "audio_encoder_frozen": True,
        "audio_projector_frozen": True,
        "liquidcodec_frozen": True,
        "stock_audio_replay_used": False,
        "metrics": metrics,
        "train_args": {k: (str(v) if isinstance(v, Path) else v) for k, v in args_dict.items()},
    }
    (out_dir / "v17_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cosine_lr_scale(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if step <= warmup_steps:
        return max(0.05, float(step) / max(1, warmup_steps))
    prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, prog))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def precompute_frozen_lm_latents(
    full_omni: Any,
    builder: PureAudioPromptBuilder,
    rows: Sequence[Dict[str, Any]],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    batch_size: int = 8,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Precompute exact frozen Stock LM `latents` [T+1, 2048] bf16 on CPU for Arm K1 (bit-exact)."""
    full_omni.eval()
    embed_layer = full_omni.language_model.embed_tokens
    pad_id = builder.pad_token_id
    out_map: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    # Sort by sequence length for minimal padding waste
    prepared = []
    for r in rows:
        cid = str(r["codec_id"])
        ids, _, codes_t = builder.build_audio_example(str(r["assistant_text"]), codec_cache[cid])
        prepared.append((str(r["id"]), ids, codes_t))
    prepared.sort(key=lambda x: len(x[1]))

    t0 = time.perf_counter()
    for b0 in range(0, len(prepared), batch_size):
        chunk = prepared[b0 : b0 + batch_size]
        max_len = max(len(x[1]) for x in chunk)
        bsz = len(chunk)
        ids_mat = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        mask_mat = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for i, (_, ids, _) in enumerate(chunk):
            ids_mat[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask_mat[i, : len(ids)] = 1

        inputs_embeds = embed_layer(ids_mat).clone()
        out_pos_list: List[torch.Tensor] = []
        for i, (_, _, codes_t) in enumerate(chunk):
            codes_dev = codes_t.to(device=device)
            a_emb = full_omni.model.get_audio_out_embeds(codes_dev).to(dtype=inputs_embeds.dtype)
            pos = (ids_mat[i] == builder.audio_out_token_id).nonzero(as_tuple=False).squeeze(-1)
            inputs_embeds[i, pos] = a_emb
            out_pos_list.append(pos)

        lm_out = full_omni.language_model(
            inputs_embeds=inputs_embeds, attention_mask=mask_mat, use_cache=False
        )
        hidden = lm_out.last_hidden_state
        for i, (rid, _, codes_t) in enumerate(chunk):
            pos = out_pos_list[i]
            lat = hidden[i, pos - 1].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            out_map[rid] = (lat, codes_t.to(torch.int16).contiguous())

    print(
        f"[Arm K1 Precompute] Cached {len(out_map)} exact frozen Stock LM latent sequences in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out_map


def run_arm_k1(
    args: argparse.Namespace,
    full_omni: Any,
    processor: Any,
    codec: Any,
    builder: PureAudioPromptBuilder,
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    codec_cache: Dict[str, torch.Tensor],
    dev: str,
    dtype: torch.dtype,
    out_dir: Path,
) -> None:
    """Arm K1: 100% Frozen LM + Full 83.9M DepthDecoder + Subspace SIGReg (0.02)."""
    # Verify LM 100% frozen, full DepthDecoder unfrozen
    for p in full_omni.parameters():
        p.requires_grad_(False)
    for p in full_omni.model.depth_decoder.parameters():
        p.requires_grad_(True)

    lm_trainable = sum(p.numel() for p in full_omni.language_model.parameters() if p.requires_grad)
    dd_trainable = sum(p.numel() for p in full_omni.model.depth_decoder.parameters() if p.requires_grad)
    assert lm_trainable == 0, f"Arm K1 LM must have 0 trainable params, got {lm_trainable}"
    assert dd_trainable > 80_000_000, f"Arm K1 must unfreeze full DepthDecoder, got {dd_trainable}"
    print(f"[Arm K1] Verified: lm_trainable={lm_trainable}, dd_trainable={dd_trainable:,}", flush=True)

    # Precompute exact frozen LM hidden latents for train & val
    all_latents = precompute_frozen_lm_latents(
        full_omni, builder, train_rows + val_rows, codec_cache, dev, dtype, batch_size=8
    )

    sigreg_fn = SubspaceSIGReg(num_slices=256, num_knots=17).to(dev)
    dd = full_omni.model.depth_decoder
    # Keep DepthDecoder master weights in FP32 during training (avoids BF16 ULP truncation at lr ~5e-5)
    dd.float()
    optimizer = torch.optim.AdamW(dd.parameters(), lr=args.dd_lr, weight_decay=args.weight_decay)

    @torch.no_grad()
    def eval_val_k1() -> Dict[str, float]:
        dd.eval()
        gen = torch.Generator(device="cpu").manual_seed(987654321)
        a_losses, cb0s, srs = [], [], []
        cond_samples = []
        for r in val_rows:
            lat_cpu, codes_cpu = all_latents[str(r["id"])]
            lat = lat_cpu.to(device=dev, dtype=torch.float32)
            codes = codes_cpu.to(device=dev, dtype=torch.long)
            al, dcond, cb0 = compute_dd_masked_loss(
                dd, lat, codes, eos_code=builder.audio_eos_code, num_codebooks=builder.num_codebooks, rng_gen=gen
            )
            sr = float(sigreg_fn(dcond).item())
            a_losses.append(float(al.item()))
            cb0s.append(cb0)
            srs.append(sr)
            if len(cond_samples) < 12:
                cond_samples.append(dcond[::4].detach().cpu())
        erank = compute_effective_rank(torch.cat(cond_samples, dim=0)) if cond_samples else 0.0
        return {
            "val_audio_loss": round(float(np.mean(a_losses)), 4),
            "val_cb0_loss": round(float(np.mean(cb0s)), 4),
            "val_sigreg": round(float(np.mean(srs)), 4),
            "val_cond_erank": round(erank, 2),
        }

    # Step 0 baseline audit
    val0 = eval_val_k1()
    probe0 = evaluate_4sent_probe(full_omni, processor, codec, None, dev, seed=42)
    print(f"[Arm K1 Step 0] val={val0} | probe_cer={probe0['probe_4sent_cer_mean']:.4f} eos={probe0['probe_4sent_eos_rate']}", flush=True)

    train_ids = [str(r["id"]) for r in train_rows]
    rng = random.Random(args.seed)
    log_path = out_dir / "train_log.jsonl"
    best_score = float("inf")
    best_step = 0
    t_train = time.perf_counter()

    win_a, win_cb0, win_sr = [], [], []
    eff_bs = args.eff_batch_size  # 8

    for step in range(1, args.steps + 1):
        dd.train()
        lr_scale = cosine_lr_scale(step, args.warmup_steps, args.steps)
        cur_lr = args.dd_lr * lr_scale
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        # Concatenate eff_bs utterances along frame dimension for fast single-pass DepthDecoder update!
        batch_rids = [train_ids[rng.randrange(len(train_ids))] for _ in range(eff_bs)]
        lats = torch.cat([all_latents[rid][0] for rid in batch_rids], dim=0).to(device=dev, dtype=torch.float32)
        codes = torch.cat([all_latents[rid][1] for rid in batch_rids], dim=0).to(device=dev, dtype=torch.long)

        audio_loss, depth_cond, cb0_val = compute_dd_masked_loss(
            dd, lats, codes, eos_code=builder.audio_eos_code, num_codebooks=builder.num_codebooks
        )
        sr_loss = sigreg_fn(depth_cond)
        total_loss = audio_loss + float(args.sigreg_weight) * sr_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(dd.parameters(), 1.0)
        optimizer.step()

        win_a.append(float(audio_loss.detach().item()))
        win_cb0.append(cb0_val)
        win_sr.append(float(sr_loss.detach().item()))

        if step % args.log_every == 0 or step == 1:
            el = time.perf_counter() - t_train
            print(
                f"  [Arm K1 step {step:04d}/{args.steps}] lr={cur_lr:.2e} "
                f"audio={np.mean(win_a):.4f} cb0={np.mean(win_cb0):.4f} sigreg={np.mean(win_sr):.4f} ({el:.1f}s)",
                flush=True,
            )
            win_a.clear(); win_cb0.clear(); win_sr.clear()

        if step % args.eval_every == 0 or step == args.steps:
            val_m = eval_val_k1()
            probe_m = evaluate_4sent_probe(full_omni, processor, codec, None, dev, seed=42)
            rec = {
                "step": step,
                "lr": round(cur_lr, 8),
                "elapsed_sec": round(time.perf_counter() - t_train, 1),
                **val_m,
                "probe_4sent_cer_mean": probe_m["probe_4sent_cer_mean"],
                "probe_4sent_eos_rate": probe_m["probe_4sent_eos_rate"],
                "cer_pass_lt_0p05": probe_m["cer_pass_lt_0p05"],
            }
            with log_path.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"  [Arm K1 EVAL {step:04d}] val_audio={val_m['val_audio_loss']:.4f} val_cb0={val_m['val_cb0_loss']:.4f} "
                f"sigreg={val_m['val_sigreg']:.4f} erank={val_m['val_cond_erank']:.1f} | "
                f"probe_cer={probe_m['probe_4sent_cer_mean']:.4f} eos={probe_m['probe_4sent_eos_rate']:.2f}",
                flush=True,
            )
            # Save best checkpoint (prefer CER < 0.05 & EOS 100%, lowest val_audio_loss)
            cand_score = val_m["val_audio_loss"] + (0.0 if probe_m["cer_pass_lt_0p05"] else 10.0 + probe_m["probe_4sent_cer_mean"])
            if cand_score < best_score:
                best_score = cand_score
                best_step = step
                save_v17_checkpoint(
                    out_dir / "best",
                    arm="arm_k1",
                    step=step,
                    depth_decoder=dd,
                    lora_wrapper=None,
                    metrics={"val": val_m, "probe_4sent": probe_m, "step0_val": val0, "step0_probe": probe0},
                    args_dict=vars(args),
                )
                print(f"    -> New Arm K1 BEST at step {step} (val_audio={val_m['val_audio_loss']:.4f}, probe_cer={probe_m['probe_4sent_cer_mean']:.4f})", flush=True)

    print(f"[Arm K1 DONE] best_step={best_step}, total_sec={time.perf_counter() - t_train:.1f}s", flush=True)


def run_arm_k2(
    args: argparse.Namespace,
    full_omni: Any,
    processor: Any,
    codec: Any,
    builder: PureAudioPromptBuilder,
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    codec_cache: Dict[str, torch.Tensor],
    text_qa_pool: List[Dict[str, str]],
    dev: str,
    dtype: torch.dtype,
    out_dir: Path,
) -> None:
    """Arm K2: LM LoRA r=32/α=64 + Full 83.9M DepthDecoder + Subspace SIGReg (0.02) + 12% Pure-Text KL."""
    for p in full_omni.parameters():
        p.requires_grad_(False)

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=args.lm_rank,
        alpha=args.lm_alpha,
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    dd = full_omni.model.depth_decoder
    # Keep DepthDecoder master weights in FP32 during training (avoids BF16 ULP truncation at lr ~5e-5)
    dd.float()
    for p in dd.parameters():
        p.requires_grad_(True)

    lm_params = [p for lmap in lora_wrapper.loras.values() for lora in lmap.values() for p in (lora.lora_a, lora.lora_b)]
    dd_params = [p for p in dd.parameters() if p.requires_grad]
    lm_cnt = sum(p.numel() for p in lm_params)
    dd_cnt = sum(p.numel() for p in dd_params)
    print(
        f"[Arm K2] Verified: lm_lora_layers={sum(len(m) for m in lora_wrapper.loras.values())} "
        f"(lm_trainable={lm_cnt:,}), dd_trainable={dd_cnt:,}, text_qa_pool={len(text_qa_pool)}",
        flush=True,
    )

    sigreg_fn = SubspaceSIGReg(num_slices=256, num_knots=17).to(dev)
    optimizer = torch.optim.AdamW(
        [
            {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm"},
            {"params": dd_params, "lr": args.dd_lr, "weight_decay": args.weight_decay, "name": "dd"},
        ]
    )
    embed_layer = full_omni.language_model.embed_tokens
    pad_id = builder.pad_token_id

    def forward_audio_microbatch(batch_rows: List[Dict[str, Any]], rng_gen: Optional[torch.Generator] = None) -> Dict[str, Any]:
        seqs = [builder.build_audio_example(str(r["assistant_text"]), codec_cache[str(r["codec_id"])]) for r in batch_rows]
        max_len = max(len(x[0]) for x in seqs)
        bsz = len(seqs)
        ids_mat = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=dev)
        lab_mat = torch.full((bsz, max_len), -100, dtype=torch.long, device=dev)
        mask_mat = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
        for i, (ids, labs, _) in enumerate(seqs):
            ids_mat[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            lab_mat[i, : len(labs)] = torch.tensor(labs, dtype=torch.long, device=dev)
            mask_mat[i, : len(ids)] = 1

        with torch.no_grad():
            inputs_embeds = embed_layer(ids_mat).clone()
            codes_all_list: List[torch.Tensor] = []
            pos_pairs: List[Tuple[int, torch.Tensor]] = []
            for i, (_, _, codes_t) in enumerate(seqs):
                c_dev = codes_t.to(device=dev)
                a_emb = full_omni.model.get_audio_out_embeds(c_dev).to(dtype=inputs_embeds.dtype)
                pos = (ids_mat[i] == builder.audio_out_token_id).nonzero(as_tuple=False).squeeze(-1)
                inputs_embeds[i, pos] = a_emb
                codes_all_list.append(c_dev)
                pos_pairs.append((i, pos))

        hidden = lora_wrapper.forward_hidden(
            inputs_embeds=inputs_embeds, attention_mask=mask_mat, past_key_values=None, use_checkpointing=False
        )
        # Gather LM -> DepthDecoder conditioning latents (cast to FP32 for FP32 DepthDecoder master weights)
        lat_list = [hidden[i, pos - 1] for i, pos in pos_pairs]
        latents = torch.cat(lat_list, dim=0).to(dtype=torch.float32)
        codes_all = torch.cat(codes_all_list, dim=0)

        # Official audio loss
        audio_loss, _, cb0_val = compute_dd_masked_loss(
            dd, latents, codes_all, eos_code=builder.audio_eos_code, num_codebooks=builder.num_codebooks, rng_gen=rng_gen
        )
        # Text end-of-turn loss (`<|im_end|>\n`), weighted naturally as in LFM3 combined_loss
        shift_labels = lab_mat[:, 1:]
        valid = shift_labels != -100
        if bool(valid.any().item()):
            sup_h = hidden[:, :-1][valid]
            sup_t = shift_labels[valid]
            t_logits = full_omni.lm_head(sup_h).float()
            text_eot_loss = F.cross_entropy(t_logits, sup_t)
            n_txt = float(sup_t.numel())
        else:
            text_eot_loss = audio_loss * 0.0
            n_txt = 0.0

        n_aud = float(codes_all.shape[0])
        combined = (n_txt * text_eot_loss + n_aud * audio_loss) / max(1.0, n_txt + n_aud)

        # Subspace SIGReg directly on LM -> DepthDecoder conditioning hidden states `latents`
        sr_loss = sigreg_fn(latents)
        total = combined + float(args.sigreg_weight) * sr_loss
        return {
            "loss": total,
            "audio_loss": float(audio_loss.detach().item()),
            "cb0_loss": cb0_val,
            "text_eot_loss": float(text_eot_loss.detach().item()),
            "sigreg": float(sr_loss.detach().item()),
            "latents_detached": latents.detach(),
        }

    def forward_text_kl_sample(qa_row: Dict[str, str]) -> Dict[str, Any]:
        ids, labs = builder.build_text_qa_example(qa_row["user_text"], qa_row["assistant_text"])
        ids_t = torch.tensor([ids], dtype=torch.long, device=dev)
        labs_t = torch.tensor([labs], dtype=torch.long, device=dev)
        mask_t = torch.ones_like(ids_t)
        with torch.no_grad():
            inputs_embeds = embed_layer(ids_t)
            lora_wrapper._set_lora_enabled(False)
            h_teacher = lora_wrapper.forward_hidden(
                inputs_embeds=inputs_embeds, attention_mask=mask_t, past_key_values=None, use_checkpointing=False
            )
            shift_labs = labs_t[:, 1:]
            valid = shift_labs[0] != -100
            t_logits = full_omni.lm_head(h_teacher[0, :-1][valid]).float()
            lora_wrapper._set_lora_enabled(True)

        h_student = lora_wrapper.forward_hidden(
            inputs_embeds=inputs_embeds, attention_mask=mask_t, past_key_values=None, use_checkpointing=False
        )
        s_logits = full_omni.lm_head(h_student[0, :-1][valid]).float()
        ce = F.cross_entropy(s_logits, shift_labs[0][valid])
        kl = kl_distill_logits(s_logits, t_logits, temperature=args.kl_temp)
        loss = 0.85 * kl + 0.15 * ce
        return {"loss": loss, "kl": float(kl.detach().item()), "ce": float(ce.detach().item())}

    val_qa_subset = text_qa_pool[:24]
    train_qa_pool = text_qa_pool[24:]

    @torch.no_grad()
    def eval_val_k2() -> Dict[str, float]:
        lora_wrapper.eval()
        dd.eval()
        gen = torch.Generator(device="cpu").manual_seed(987654321)
        a_losses, cb0s, srs, kls = [], [], [], []
        lat_samples = []
        for i in range(0, len(val_rows), 2):
            out = forward_audio_microbatch(val_rows[i : i + 2], rng_gen=gen)
            a_losses.append(out["audio_loss"])
            cb0s.append(out["cb0_loss"])
            srs.append(out["sigreg"])
            if len(lat_samples) < 10:
                lat_samples.append(out["latents_detached"][::4].cpu())
        for qa in val_qa_subset[:12]:
            q_out = forward_text_kl_sample(qa)
            kls.append(q_out["kl"])
        erank = compute_effective_rank(torch.cat(lat_samples, dim=0)) if lat_samples else 0.0
        return {
            "val_audio_loss": round(float(np.mean(a_losses)), 4),
            "val_cb0_loss": round(float(np.mean(cb0s)), 4),
            "val_sigreg": round(float(np.mean(srs)), 4),
            "val_text_kl": round(float(np.mean(kls)), 4) if kls else 0.0,
            "val_latent_erank": round(erank, 2),
        }

    # Step 0 audit
    val0 = eval_val_k2()
    probe0 = evaluate_4sent_probe(full_omni, processor, codec, lora_wrapper, dev, seed=42)
    print(f"[Arm K2 Step 0] val={val0} | probe_cer={probe0['probe_4sent_cer_mean']:.4f} eos={probe0['probe_4sent_eos_rate']}", flush=True)

    rng = random.Random(args.seed + 17)
    log_path = out_dir / "train_log.jsonl"
    best_score = float("inf")
    best_step = 0
    t_train = time.perf_counter()

    # Effective batch = 8: 7 audio examples (microbatches of size 2, 2, 2, 1) + 1 pure-text KL example (12.5% pure-text KL!)
    # Exact 12.5% text QA KL guardrail, 87.5% Kokoro zf_039 pure-audio TTS, ZERO Stock audio replay!
    win_a, win_cb0, win_sr, win_kl = [], [], [], []
    n_audio_per_step = max(1, args.eff_batch_size - 1)  # 7 audio + 1 text QA = 8 (12.5% text QA)
    mb_size = args.micro_batch_size  # 2

    for step in range(1, args.steps + 1):
        lora_wrapper.train()
        dd.train()
        lr_scale = cosine_lr_scale(step, args.warmup_steps, args.steps)
        cur_lm_lr = args.lm_lr * lr_scale
        cur_dd_lr = args.dd_lr * lr_scale
        optimizer.param_groups[0]["lr"] = cur_lm_lr
        optimizer.param_groups[1]["lr"] = cur_dd_lr

        optimizer.zero_grad(set_to_none=True)
        # 1) Audio microbatches (total n_audio_per_step = 7)
        aud_batch = [train_rows[rng.randrange(len(train_rows))] for _ in range(n_audio_per_step)]
        for m0 in range(0, len(aud_batch), mb_size):
            sub = aud_batch[m0 : m0 + mb_size]
            out = forward_audio_microbatch(sub)
            scaled = out["loss"] * (float(len(sub)) / float(args.eff_batch_size))
            scaled.backward()
            win_a.append(out["audio_loss"])
            win_cb0.append(out["cb0_loss"])
            win_sr.append(out["sigreg"])

        # 2) Pure-text QA Frozen-Stock KL guardrail (1 of 8 = 12.5%)
        qa = train_qa_pool[rng.randrange(len(train_qa_pool))]
        q_out = forward_text_kl_sample(qa)
        (q_out["loss"] * (1.0 / float(args.eff_batch_size))).backward()
        win_kl.append(q_out["kl"])

        torch.nn.utils.clip_grad_norm_(lm_params + dd_params, 1.0)
        optimizer.step()

        if step % args.log_every == 0 or step == 1:
            el = time.perf_counter() - t_train
            print(
                f"  [Arm K2 step {step:04d}/{args.steps}] lm_lr={cur_lm_lr:.2e} dd_lr={cur_dd_lr:.2e} "
                f"audio={np.mean(win_a):.4f} cb0={np.mean(win_cb0):.4f} sigreg={np.mean(win_sr):.4f} "
                f"txt_kl={np.mean(win_kl):.4f} ({el:.1f}s)",
                flush=True,
            )
            win_a.clear(); win_cb0.clear(); win_sr.clear(); win_kl.clear()

        if step % args.eval_every == 0 or step == args.steps:
            val_m = eval_val_k2()
            probe_m = evaluate_4sent_probe(full_omni, processor, codec, lora_wrapper, dev, seed=42)
            rec = {
                "step": step,
                "lm_lr": round(cur_lm_lr, 8),
                "dd_lr": round(cur_dd_lr, 8),
                "elapsed_sec": round(time.perf_counter() - t_train, 1),
                **val_m,
                "probe_4sent_cer_mean": probe_m["probe_4sent_cer_mean"],
                "probe_4sent_eos_rate": probe_m["probe_4sent_eos_rate"],
                "cer_pass_lt_0p05": probe_m["cer_pass_lt_0p05"],
            }
            with log_path.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"  [Arm K2 EVAL {step:04d}] val_audio={val_m['val_audio_loss']:.4f} val_cb0={val_m['val_cb0_loss']:.4f} "
                f"sigreg={val_m['val_sigreg']:.4f} txt_kl={val_m['val_text_kl']:.4f} erank={val_m['val_latent_erank']:.1f} | "
                f"probe_cer={probe_m['probe_4sent_cer_mean']:.4f} eos={probe_m['probe_4sent_eos_rate']:.2f}",
                flush=True,
            )
            cand_score = val_m["val_audio_loss"] + (0.0 if probe_m["cer_pass_lt_0p05"] else 10.0 + probe_m["probe_4sent_cer_mean"])
            if cand_score < best_score:
                best_score = cand_score
                best_step = step
                save_v17_checkpoint(
                    out_dir / "best",
                    arm="arm_k2",
                    step=step,
                    depth_decoder=dd,
                    lora_wrapper=lora_wrapper,
                    metrics={"val": val_m, "probe_4sent": probe_m, "step0_val": val0, "step0_probe": probe0},
                    args_dict=vars(args),
                )
                print(f"    -> New Arm K2 BEST at step {step} (val_audio={val_m['val_audio_loss']:.4f}, probe_cer={probe_m['probe_4sent_cer_mean']:.4f})", flush=True)

    print(f"[Arm K2 DONE] best_step={best_step}, total_sec={time.perf_counter() - t_train:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2 (V17): Controlled Pure-Audio De-Accenting Dual-Arm Trainer.")
    parser.add_argument("--arm", choices=["arm_k1", "arm_k2"], required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--eff-batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--lm-rank", type=int, default=32)
    parser.add_argument("--lm-alpha", type=float, default=64.0)
    parser.add_argument("--lm-lr", type=float, default=1.0e-4)
    parser.add_argument("--dd-lr", type=float, default=None)
    parser.add_argument("--sigreg-weight", type=float, default=0.02)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.dd_lr is None:
        args.dd_lr = 6.0e-5 if args.arm == "arm_k1" else 5.0e-5
    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1

    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / f"ckpt_{args.arm}{'_smoke' if args.smoke else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    def _load(p: Path) -> List[Dict[str, Any]]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    train_rows = _load(args.dataset_dir / "train_audio.jsonl")
    val_rows = _load(args.dataset_dir / "val_audio.jsonl")
    codec_cache = torch.load(args.dataset_dir / "kokoro_codec_cache.pt", map_location="cpu", weights_only=True)
    print(f"[{args.arm}] Loaded dataset: train={len(train_rows)}, val={len(val_rows)}, codecs={len(codec_cache)}", flush=True)

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    builder = PureAudioPromptBuilder(processor, full_omni.config)

    if args.arm == "arm_k1":
        run_arm_k1(args, full_omni, processor, codec, builder, train_rows, val_rows, codec_cache, dev, dtype, out_dir)
    else:
        text_qa_pool = load_text_qa_pool(DEFAULT_BASE_DATASET, DEFAULT_V14_DATASET, args.seed)
        run_arm_k2(args, full_omni, processor, codec, builder, train_rows, val_rows, codec_cache, text_qa_pool, dev, dtype, out_dir)

    del full_omni, processor, codec
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
