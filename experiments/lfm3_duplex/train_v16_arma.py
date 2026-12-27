#!/usr/bin/env python3
"""Stage-1b Arm A (V16): Controlled Zero-Voice-Shift Lower-Bound Trainer (Arm A1 vs Arm A2).

Starts strictly from the clean zero-drift starting line:
  - Unmodified Stock `LFM3-Omni-2B` `DepthDecoder` (`max_abs_diff == 0.0` verified!)
  - `V13a-v2` listening base (`LM LoRA` r=32/alpha=64 on 142 linear layers + FROZEN `AudioProjector` 5.77M)
  - 100% zero-voice-shift Stock official female self-distilled 12-codebook corpus (0 Magpie calls)

Two strictly controlled parallel arms (identical data, sampling, seed, steps, LM LR):
  - `arm_a1`: 100% FROZEN Stock `DepthDecoder` (0 trainable DD params, `depth_lora_rank=0`).
  - `arm_a2`: Lightweight anchored `DepthDecoder` LoRA (`r=16, alpha=32` on 22 linear layers ONLY,
              100% FROZEN `depth_embeddings`, `depth_lr = 0.25 * lm_lr`, explicit L2 origin anchor)
              + 16% official `audio` mode Chinese TTS replay + `< 0.05` CER redline selection gate.

Saves ONLY compact LoRA/projector deltas (`lm_adapter.safetensors`, `audio_projector.safetensors`,
and `depth_adapter.safetensors` for Arm A2) — zero 4GB weight bloat, 100% 1:1 Rust-merge compatible.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from build_stage1_zh_qa_dataset import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT
from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from build_v16_arma_dataset import (
    ADVICE_TEXT,
    OFFICIAL_TTS_ZH_FEMALE,
    WEATHER_TEXT,
    build_leakage_guard,
    check_text_leakage,
)
from duplex_jepa_opf import (
    DuplexOpfConfig,
    ListenerCrossModalOPFHead,
    extract_listener_16_states,
    forward_hidden_with_tap,
)
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, MODEL_DIR, _extract_valid_frames
from eval_v13a_midpoint import extract_pre_projector_stream_768, run_nothink_audio_text_gen
from eval_zh_duplex import zh_cer
import local_hooks as LH
import run_diag as RD
from train_stage1b_interleaved import _sha256_file
from train_stage1b_v12_jepa import NoThinkPromptBuilder
from train_v13a_listener import verify_audio_projector_stock_schema
from train_v13a_v2_distill import kl_distill_logits
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V13A_V2_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a_v2" / "best"
DEFAULT_ARMA_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma_zero_shift" / "dataset"
DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma_zero_shift"

OFFICIAL_REDLINE_SENTENCES: List[Tuple[str, str]] = [
    ("weather", WEATHER_TEXT),
    ("advice", ADVICE_TEXT),
    ("TTS01", FIXED_TTS_OOD_SENTENCES[0][1]),
    ("TTS02", FIXED_TTS_OOD_SENTENCES[1][1]),
]

ARMA_POOL_WEIGHTS: Dict[str, float] = {
    "arma_open_sqa": 0.24,
    "arma_base_sqa": 0.12,
    "arma_tts_interleaved": 0.16,
    "arma_official_audio_tts": 0.16,
    "asr_base_minimax": 0.08,
    "asr_mm": 0.05,
    "asr_human": 0.04,
    "text_qa": 0.12,
    "human_nothink_mixed_bridge": 0.03,
}


class ArmAPromptBuilder(NoThinkPromptBuilder):
    """Extends `NoThinkPromptBuilder` with official `audio` mode TTS replay (`<|audio_start|>`)."""

    def __init__(self, processor: Any, config: Any) -> None:
        super().__init__(processor, config)
        self.audio_start_token_id = int(config.audio_start_token_id)

    def build_nothink_example(
        self,
        row: Dict[str, Any],
        n_audio_in: int = 0,
        asst_frames: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], List[int], Optional[int], int, Optional[torch.Tensor]]:
        task = str(row["task"])
        if task == "official_audio_tts":
            assert asst_frames is not None
            prompt_ids = self._get_text_prompt_ids(
                str(row["system_prompt"]), str(row["user_text"]), enable_thinking=False
            )
            n_frames = int(asst_frames.shape[0])
            eos_row = torch.full((1, self.num_codebooks), self.audio_eos_code, dtype=torch.long)
            codes_t = torch.cat([asst_frames.to(torch.long), eos_row], dim=0)
            tail_ids = [self.audio_start_token_id] + [self.audio_out_token_id] * (n_frames + 1) + [self.im_end_id]
            tail_labels = [-100] + [-100] * (n_frames + 1) + [self.im_end_id]
            return prompt_ids + tail_ids, [-100] * len(prompt_ids) + tail_labels, None, len(prompt_ids), codes_t
        return super().build_nothink_example(row, n_audio_in=n_audio_in, asst_frames=asst_frames)


def load_arma_datasets(
    arma_dataset_dir: Path,
    v13_dataset_dir: Path,
    base_dataset_dir: Path,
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

    sqa_train = _load(arma_dataset_dir / "arma_sqa_train.jsonl")
    sqa_val = _load(arma_dataset_dir / "arma_sqa_val.jsonl")
    tts_train = _load(arma_dataset_dir / "arma_tts_train.jsonl")
    tts_val = _load(arma_dataset_dir / "arma_tts_val.jsonl")

    mm_train = _load(v13_dataset_dir / "minimind_train.jsonl")
    hum_devnas = _load(v13_dataset_dir / "human_disjoint.jsonl")
    base_train = _load(base_dataset_dir / "train.jsonl")
    base_val = _load(base_dataset_dir / "val.jsonl")

    enc_cache: Dict[str, torch.Tensor] = {}
    enc_cache.update(torch.load(base_dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "minimind_5k_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "human_disjoint_enc_cache.pt", map_location="cpu", weights_only=True))

    # ONLY Stock self-distilled official Chinese female codes — ZERO Magpie/Calm_Woman codes!
    codec_cache: Dict[str, torch.Tensor] = torch.load(
        arma_dataset_dir / "arma_stock_codec_cache.pt", map_location="cpu", weights_only=True
    )

    exact_norms, banned_subs, bench_norms = build_leakage_guard()
    pools: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ARMA_POOL_WEIGHTS}
    human_pool: List[Dict[str, Any]] = []

    for r in sqa_train:
        row = {
            "id": r["id"],
            "task": "speech_qa_nothink",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": r["stock_codec_id"],
            "source": r.get("source", r["kind"]),
        }
        if r["kind"] == "open_sqa":
            pools["arma_open_sqa"].append(row)
        else:
            pools["arma_base_sqa"].append(row)

        # Also add as interleaved TTS + official audio replay + text_qa
        pools["arma_tts_interleaved"].append({
            "id": f"itts_{r['id']}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": r["stock_codec_id"],
        })
        pools["arma_official_audio_tts"].append({
            "id": f"oatts_{r['id']}",
            "task": "official_audio_tts",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
            "asst_codec_id": r["stock_codec_id"],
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
        pools["arma_tts_interleaved"].append({
            "id": f"itts_{r['id']}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": r["stock_codec_id"],
        })
        # Double-weight dedicated diverse TTS sentences in official audio replay too
        for rep_i in range(2):
            pools["arma_official_audio_tts"].append({
                "id": f"oatts_{rep_i}_{r['id']}",
                "task": "official_audio_tts",
                "clip_id": None,
                "user_text": r["assistant_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
                "asst_codec_id": r["stock_codec_id"],
            })

    # ASR & text_qa replay (strictly filtered against baseline weather/advice + E01-10 + H01-03 + TTS01-05)
    for r in mm_train:
        ut = str(r.get("user_text") or "")
        if check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is not None:
            continue
        pools["asr_mm"].append({
            "id": f"arma_asr_{r['clip_id']}",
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
            "id": f"arma_hasr_{r['clip_id']}",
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
            "id": f"arma_hbr_{hr['clip_id']}",
            "task": "human_nothink_mixed_bridge",
            "clip_id": hr["clip_id"],
            "user_text": hr["user_text"],
            "assistant_text": "",
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    # Held-out validation set (all using Stock self-distilled codes!)
    val_rows: List[Dict[str, Any]] = []
    for r in sqa_val:
        val_rows.append({
            "id": r["id"],
            "task": "speech_qa_nothink",
            "val_group": "arma_sqa",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": r["stock_codec_id"],
        })
    for r in tts_val:
        val_rows.append({
            "id": f"val_itts_{r['id']}",
            "task": "zh_tts_interleaved",
            "val_group": "arma_tts_interleaved",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": r["stock_codec_id"],
        })
        val_rows.append({
            "id": f"val_oatts_{r['id']}",
            "task": "official_audio_tts",
            "val_group": "arma_official_audio",
            "clip_id": None,
            "user_text": r["assistant_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE,
            "asst_codec_id": r["stock_codec_id"],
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
        "val_counts": {
            vg: sum(1 for r in val_rows if r["val_group"] == vg)
            for vg in sorted(set(r["val_group"] for r in val_rows))
        },
        "sampling_weights": ARMA_POOL_WEIGHTS,
    }
    return pools, val_rows, enc_cache, codec_cache, stats


def _depth_decoder_max_abs_diff(
    depth_decoder: nn.Module,
    stock_dd_ref: Dict[str, torch.Tensor],
    *,
    only_prefix: Optional[str] = None,
) -> float:
    max_d = 0.0
    for k, ref in stock_dd_ref.items():
        if only_prefix is not None and not k.startswith(only_prefix):
            continue
        # Handle MergeableLoRALinear wrappers if present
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
            else:
                w = getattr(mod.base, leaf).detach().float().cpu()
        else:
            w = getattr(mod, leaf).detach().float().cpu()
        d = float((w - ref.float()).abs().max().item())
        if d > max_d:
            max_d = d
    return max_d


def compute_arma_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: ArmAPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float,
    eos_frame_weight: float,
    cb0_weight: float,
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
        # Only `<|im_end|>` has a text label; keep light weight so speech codes dominate
        text_loss = 0.10 * ce_loss
    else:
        text_loss = ce_loss

    text_loss_val = float(text_loss.detach().item())
    total_loss = text_loss

    audio_loss_val: Optional[float] = None
    cb0_val: Optional[float] = None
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

        m_f = masked.float()
        cb0_val = float((per_cb_loss[:, 0].detach() * m_f[:, 0]).sum().item() / m_f[:, 0].sum().clamp_min(1.0).item())
        audio_loss_val = float(audio_loss.detach().item())
        total_loss = total_loss + float(audio_loss_weight) * audio_loss

    lst_opf_pred_val: Optional[float] = None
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
            lst_opf_pred_val = float(l_out["prediction"].detach().item())

    return {
        "loss": total_loss,
        "text_loss": text_loss_val,
        "kl_loss": kl_loss_val,
        "audio_loss": audio_loss_val,
        "audio_cb0_loss": cb0_val,
        "listener_opf_pred": lst_opf_pred_val,
    }


@torch.no_grad()
def evaluate_official_audio_redline(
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
    """Run 4-sentence official `audio` mode TTS check and score via frozen unmodified Stock ASR."""
    lora_wrapper.eval()
    full_omni.eval()
    eos_code = int(full_omni.config.audio_eos_code)

    pcm16_items: List[Tuple[str, str, np.ndarray, int, bool]] = []
    for tag, sent in OFFICIAL_REDLINE_SENTENCES:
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
            pcm16 = np.interp(
                np.linspace(0.0, max(0, len(wav24) - 1), n16),
                np.arange(len(wav24)),
                wav24,
            ).astype(np.float32)
        else:
            pcm16 = np.zeros(1600, dtype=np.float32)
        pcm16_items.append((tag, sent, pcm16, len(frames), hit_eos))

    # Score strictly with FROZEN UNMODIFIED Stock ASR (disable LoRA + temporarily restore Stock AudioProjector!)
    lora_wrapper._set_lora_enabled(False)
    full_omni.model.audio_projector.load_state_dict(
        {k: v.to(device=device, dtype=dtype) for k, v in stock_ap_ref.items()}, strict=True
    )
    per_sent: Dict[str, Any] = {}
    cers: List[float] = []
    eos_ok = 0
    try:
        for tag, sent, pcm16, nf, hit_eos in pcm16_items:
            hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, pcm16, device=device) if nf > 0 else ""
            cer = round(float(zh_cer(sent, hyp)), 4) if nf > 0 else 1.0
            cers.append(cer)
            if hit_eos:
                eos_ok += 1
            per_sent[tag] = {"frames": nf, "hit_eos": hit_eos, "cer": cer, "asr": hyp}
    finally:
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=device, dtype=dtype) for k, v in v13_ap_ref.items()}, strict=True
        )
        lora_wrapper._set_lora_enabled(True)

    mean_cer = round(float(np.mean(cers)), 4)
    return {
        "official_audio_4sent_cer_mean": mean_cer,
        "official_audio_4sent_cer_median": round(float(np.median(cers)), 4),
        "official_audio_eos_rate": round(eos_ok / max(1, len(pcm16_items)), 4),
        "redline_pass_lt_0p05": bool(mean_cer < 0.05 and eos_ok == len(pcm16_items)),
        "per_sentence": per_sent,
    }


@torch.no_grad()
def evaluate_arma_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: ArmAPromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float,
    eos_frame_weight: float,
    cb0_weight: float,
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
    sqa_a, sqa_kl, itts_a, oatts_a, asr_t, lopf_p = [], [], [], [], [], []
    for row in val_rows:
        out = compute_arma_loss(
            full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, device, dtype,
            audio_loss_weight=audio_loss_weight, eos_frame_weight=eos_frame_weight, cb0_weight=cb0_weight,
            kl_temp=kl_temp, sqa_kl_alpha=sqa_kl_alpha,
            listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
            lam_listener_opf=lam_listener_opf, tap_layer_idx=tap_layer_idx,
            rng_gen=gen, update_opf_bank=False,
        )
        vg = str(row["val_group"])
        if vg == "arma_sqa":
            if out["audio_loss"] is not None:
                sqa_a.append(out["audio_loss"])
            if out["kl_loss"] is not None:
                sqa_kl.append(out["kl_loss"])
        elif vg == "arma_tts_interleaved" and out["audio_loss"] is not None:
            itts_a.append(out["audio_loss"])
        elif vg == "arma_official_audio" and out["audio_loss"] is not None:
            oatts_a.append(out["audio_loss"])
        elif vg == "base_asr":
            asr_t.append(out["text_loss"])
        if out["listener_opf_pred"] is not None:
            lopf_p.append(out["listener_opf_pred"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_sqa, m_kl, m_itts, m_oatts, m_asr = _m(sqa_a), _m(sqa_kl), _m(itts_a), _m(oatts_a), _m(asr_t)
    combined = round(0.40 * m_sqa + 0.25 * m_itts + 0.15 * m_oatts + 0.10 * m_kl + 0.10 * m_asr, 4)
    return {
        "val_interleaved_sqa_audio": m_sqa,
        "val_interleaved_tts_audio": m_itts,
        "val_official_audio": m_oatts,
        "val_sqa_kl": m_kl,
        "val_asr_loss": m_asr,
        "val_listener_opf": _m(lopf_p),
        "val_combined_loss": combined,
    }


def save_arma_checkpoint(
    out_dir: Path,
    lora_wrapper: DuplexT1LoRAModel,
    audio_projector: nn.Module,
    *,
    arm: str,
    step: int,
    val_metrics: Dict[str, Any],
    redline_metrics: Dict[str, Any],
    dd_max_diff: float,
    dd_emb_max_diff: float,
    lm_param_cnt: int,
    dd_param_cnt: int,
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

    dd_adapter_file: Optional[str] = None
    dd_adapter_sha: Optional[str] = None
    dd_adapter_mb = 0.0
    if lora_wrapper.depth_loras:
        dd_tensors: Dict[str, torch.Tensor] = {}
        for target_path, lora in lora_wrapper.depth_loras.items():
            pfx = f"depth_decoder.{target_path}"
            dd_tensors[f"{pfx}.lora_a"] = lora.lora_a.detach().to("cpu", dtype=torch.float32).contiguous()
            dd_tensors[f"{pfx}.lora_b"] = lora.lora_b.detach().to("cpu", dtype=torch.float32).contiguous()
        dd_path = out_dir / "depth_adapter.safetensors"
        save_safetensors(dd_tensors, str(dd_path))
        dd_adapter_file = "depth_adapter.safetensors"
        dd_adapter_sha = _sha256_file(dd_path)
        dd_adapter_mb = round(dd_path.stat().st_size / (1024.0 * 1024.0), 2)

    cfg = {
        "format": "lfm3-v16-arma-v1",
        "arm": arm,
        "base_model": str(MODEL_DIR),
        "lm_lora_rank": lora_wrapper.rank,
        "lm_lora_alpha": lora_wrapper.alpha,
        "lm_adapter_file": "lm_adapter.safetensors",
        "lm_adapter_sha256": _sha256_file(lm_path),
        "lm_adapter_size_mb": round(lm_path.stat().st_size / (1024.0 * 1024.0), 2),
        "lm_trainable_params": lm_param_cnt,
        "audio_projector_tuned": True,
        "audio_projector_frozen_during_arma": True,
        "audio_projector_file": "audio_projector.safetensors",
        "audio_projector_sha256": _sha256_file(ap_path),
        "audio_projector_size_mb": round(ap_path.stat().st_size / (1024.0 * 1024.0), 2),
        "depth_lora_rank": lora_wrapper.depth_lora_rank,
        "depth_lora_alpha": lora_wrapper.depth_lora_alpha,
        "depth_lora_targets": sorted(lora_wrapper.depth_loras.keys()),
        "depth_adapter_file": dd_adapter_file,
        "depth_adapter_sha256": dd_adapter_sha,
        "depth_adapter_size_mb": dd_adapter_mb,
        "depth_trainable_params": dd_param_cnt,
        "depth_embeddings_frozen": True,
        "depth_decoder_max_abs_diff_vs_stock": dd_max_diff,
        "depth_embeddings_max_abs_diff_vs_stock": dd_emb_max_diff,
        "opf_runtime_overhead_params": 0,
        "think_bridge": False,
        "step": int(step),
        "val_metrics": val_metrics,
        "official_audio_redline": redline_metrics,
        "train_args": args_dict,
    }
    (out_dir / "arma_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1b Arm A (V16): Arm A1 (Frozen DD) vs Arm A2 (r=16 Anchored DD LoRA).")
    parser.add_argument("--arm", choices=["arm_a1", "arm_a2"], required=True)
    parser.add_argument("--v13a-ckpt", type=Path, default=DEFAULT_V13A_V2_CKPT)
    parser.add_argument("--arma-dataset-dir", type=Path, default=DEFAULT_ARMA_DATASET)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lr", type=float, default=6.0e-5)
    parser.add_argument("--depth-lr", type=float, default=1.5e-5)
    parser.add_argument("--depth-rank", type=int, default=16)
    parser.add_argument("--depth-alpha", type=float, default=32.0)
    parser.add_argument("--depth-l2-anchor", type=float, default=5e-3)
    parser.add_argument("--opf-lr", type=float, default=1.5e-4)
    parser.add_argument("--audio-loss-weight", type=float, default=1.0)
    parser.add_argument("--eos-frame-weight", type=float, default=0.50)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--sqa-kl-alpha", type=float, default=0.55)
    parser.add_argument("--lam-listener-opf", type=float, default=0.25)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=180)
    parser.add_argument("--log-every", type=int, default=45)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1

    use_dd_lora = args.arm == "arm_a2"
    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / f"ckpt_{args.arm}{'_smoke' if args.smoke else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    pools, val_rows, enc_cache, codec_cache, data_stats = load_arma_datasets(
        args.arma_dataset_dir, args.v13_dataset_dir, args.base_dataset_dir, args.seed
    )
    print(f"[{args.arm}] Loaded datasets: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    # ---------- Step 2: Load Clean Stock Model + Verify Zero-Drift DepthDecoder ----------
    v13_cfg = json.loads((args.v13a_ckpt / "v13_config.json").read_text(encoding="utf-8"))
    assert not v13_cfg.get("depth_decoder_file"), "V13a-v2 unexpectedly contains a depth_decoder_file!"

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    stock_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    stock_ap_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}

    # Mount V13a-v2 LM LoRA + (for Arm A2) r=16 DepthDecoder LoRA (depth_embeddings 100% FROZEN!)
    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(v13_cfg["lm_lora_rank"]),
        alpha=float(v13_cfg["lm_lora_alpha"]),
        depth_decoder=full_omni.model.depth_decoder if use_dd_lora else None,
        depth_lora_rank=args.depth_rank if use_dd_lora else 0,
        depth_lora_alpha=args.depth_alpha if use_dd_lora else 0.0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    lm_sd = load_safetensors(str(args.v13a_ckpt / v13_cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    # Mount & FREEZE V13a-v2 AudioProjector
    ap_sd = load_safetensors(str(args.v13a_ckpt / v13_cfg["audio_projector_file"]), device="cpu")
    full_omni.model.audio_projector.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in ap_sd.items()}, strict=True
    )
    full_omni.model.audio_projector.eval()
    for p in full_omni.model.audio_projector.parameters():
        p.requires_grad_(False)
    v13_ap_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
    ap_schema = verify_audio_projector_stock_schema(full_omni.model.audio_projector)
    assert ap_schema["passed"]

    # Hard assertion: DepthDecoder zero-drift at step 0 + depth_embeddings 0 trainable params!
    dd_diff_0 = _depth_decoder_max_abs_diff(full_omni.model.depth_decoder, stock_dd_ref)
    dd_emb_trainable = sum(p.numel() for p in full_omni.model.depth_decoder.depth_embeddings.parameters() if p.requires_grad)
    dd_total_trainable = sum(p.numel() for p in full_omni.model.depth_decoder.parameters() if p.requires_grad)
    assert dd_diff_0 == 0.0, f"DepthDecoder not zero-drift at start! max_abs_diff={dd_diff_0}"
    assert dd_emb_trainable == 0, f"depth_embeddings must be 100% frozen! got {dd_emb_trainable} trainable"
    if not use_dd_lora:
        assert dd_total_trainable == 0, f"Arm A1 DepthDecoder must have 0 trainable params! got {dd_total_trainable}"
    else:
        assert len(lora_wrapper.depth_loras) == 22, f"Expected 22 DD LoRA layers, got {len(lora_wrapper.depth_loras)}"

    print(
        f"[{args.arm}] Starting-line verified: DD max_abs_diff={dd_diff_0:.1f} | "
        f"dd_trainable={dd_total_trainable:,} (depth_embeddings_trainable={dd_emb_trainable}) | "
        f"lm_layers={sum(len(m) for m in lora_wrapper.loras.values())} | dd_lora_layers={len(lora_wrapper.depth_loras)}",
        flush=True,
    )

    # Starting-line Step-2 smoke: 4-sent official audio CER + E09 streaming ASR (zero Korean)
    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    redline_0 = evaluate_official_audio_redline(
        full_omni, processor, lora_wrapper, stock_ap_ref, v13_ap_ref, codec, dev, dtype, seed=42
    )
    # E09 streaming ASR check
    ood_samples, _, _ = RD.build_samples()
    e09_s = next(s for s in ood_samples if s["sample_id"] == "test_E09_open_qa")
    e09_enc768 = extract_pre_projector_stream_768(full_omni, processor, e09_s["wav_16k"], dev, dtype)
    e09_asr_0 = run_nothink_audio_text_gen(
        full_omni, processor, e09_s["wav_16k"], e09_enc768, ASR_SYSTEM_PROMPT, dev, dtype
    )["text"]
    e09_cer_0 = round(float(zh_cer(e09_s["user_text"], e09_asr_0)), 4)
    has_korean_0 = any("\uac00" <= ch <= "\ud7a3" for ch in e09_asr_0)
    starting_audit = {
        "arm": args.arm,
        "v13a_v2_ckpt": str(args.v13a_ckpt),
        "depth_decoder_max_abs_diff_vs_stock": dd_diff_0,
        "depth_decoder_trainable_params": dd_total_trainable,
        "depth_embeddings_trainable_params": dd_emb_trainable,
        "official_audio_redline_step0": redline_0,
        "e09_stream_asr_step0": {"cer": e09_cer_0, "hyp": e09_asr_0, "has_korean": has_korean_0},
    }
    (out_dir / "starting_line_audit.json").write_text(
        json.dumps(starting_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[{args.arm} Step-2 Audit] official_audio_cer={redline_0['official_audio_4sent_cer_mean']:.4f} "
        f"(pass<0.05={redline_0['redline_pass_lt_0p05']}) | E09 ASR cer={e09_cer_0:.4f} korean={has_korean_0} hyp={e09_asr_0!r}",
        flush=True,
    )

    # ---------- Setup OPF + Optimizer ----------
    builder = ArmAPromptBuilder(processor, full_omni.config)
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
        print(f"[{args.arm}] Warm-started Listener OPF from {args.v13a_ckpt / 'jepa_opf_listener.pt'}", flush=True)

    cache_p = args.v13_dataset_dir / "stock_text_targets_v13a_L18_L24.pt"
    text_tgt_cache = torch.load(cache_p, map_location="cpu", weights_only=True) if cache_p.is_file() else {}
    print(f"[{args.arm}] Reused cached OPF text targets: {len(text_tgt_cache)} entries", flush=True)

    lm_params: List[nn.Parameter] = []
    for lmap in lora_wrapper.loras.values():
        for lora in lmap.values():
            lm_params.extend([lora.lora_a, lora.lora_b])
    dd_params: List[nn.Parameter] = []
    for lora in lora_wrapper.depth_loras.values():
        dd_params.extend([lora.lora_a, lora.lora_b])
    opf_params = [p for p in listener_opf.parameters() if p.requires_grad]

    lm_param_cnt = sum(p.numel() for p in lm_params)
    dd_param_cnt = sum(p.numel() for p in dd_params)
    assert dd_param_cnt == dd_total_trainable

    param_groups = [
        {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
        {"params": opf_params, "lr": args.opf_lr, "weight_decay": 0.0, "name": "opf"},
    ]
    if dd_params:
        param_groups.append(
            {"params": dd_params, "lr": args.depth_lr, "weight_decay": args.weight_decay, "name": "depth_lora"}
        )
    optimizer = torch.optim.AdamW(param_groups)
    all_trainable = lm_params + dd_params + opf_params

    def _lr_scale(step: int, total: int, warmup: int) -> float:
        if step <= warmup:
            return float(step) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    val_eval_rows = val_rows[:12] if args.smoke else val_rows
    val0 = evaluate_arma_val(
        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
        audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
        kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
        listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
        lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
    )
    print(f"[{args.arm}] step=0 val={json.dumps(val0, ensure_ascii=False)}", flush=True)

    # Selection metric prioritizes interleaved audio loss + KL guard, strictly gated by official_audio < 0.05 redline!
    def _sel_score(vm: Dict[str, float]) -> float:
        return round(
            0.50 * vm["val_interleaved_sqa_audio"]
            + 0.30 * vm["val_interleaved_tts_audio"]
            + 0.10 * vm["val_sqa_kl"]
            + 0.10 * vm["val_asr_loss"],
            4,
        )

    best_score = float("inf")
    best_step = -1
    history: List[Dict[str, Any]] = [
        {"step": 0, "val": val0, "sel_score": _sel_score(val0), "official_audio_redline": redline_0}
    ]

    pool_names = list(ARMA_POOL_WEIGHTS.keys())
    pool_probs = [ARMA_POOL_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + 101)

    def _next_row() -> Dict[str, Any]:
        pname = rng.choices(pool_names, weights=pool_probs, k=1)[0]
        arr = pools[pname]
        idx = pool_cursors[pname]
        if idx >= len(arr):
            rng.shuffle(arr)
            idx = 0
        row = arr[idx]
        pool_cursors[pname] = idx + 1
        return row

    w_txt, w_kl, w_iaud, w_oaud, w_c0, w_lopf, w_ddl2 = [], [], [], [], [], [], []
    t_train = time.perf_counter()

    for step in range(1, args.steps + 1):
        lora_wrapper.train()
        full_omni.model.depth_decoder.train() if use_dd_lora else full_omni.model.depth_decoder.eval()
        listener_opf.train()

        sc = _lr_scale(step, args.steps, args.warmup_steps)
        for g in optimizer.param_groups:
            if g["name"] == "lm_lora":
                g["lr"] = args.lm_lr * sc
            elif g["name"] == "depth_lora":
                g["lr"] = args.depth_lr * sc
            elif g["name"] == "opf":
                g["lr"] = args.opf_lr * sc

        optimizer.zero_grad(set_to_none=True)
        valid_micro = 0
        for _ in range(args.grad_accum):
            row = _next_row()
            out = compute_arma_loss(
                full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
                update_opf_bank=True,
            )
            if not torch.isfinite(out["loss"]):
                continue
            loss_step = out["loss"] / float(args.grad_accum)
            loss_step.backward()
            valid_micro += 1
            w_txt.append(out["text_loss"])
            if out["kl_loss"] is not None:
                w_kl.append(out["kl_loss"])
            if out["audio_loss"] is not None:
                if row["task"] == "official_audio_tts":
                    w_oaud.append(out["audio_loss"])
                else:
                    w_iaud.append(out["audio_loss"])
                w_c0.append(out["audio_cb0_loss"])
            if out["listener_opf_pred"] is not None:
                w_lopf.append(out["listener_opf_pred"])

        # Explicit L2 origin anchor on Arm A2 DepthDecoder LoRA delta
        if use_dd_lora and args.depth_l2_anchor > 0.0 and valid_micro > 0:
            l2_reg = torch.zeros((), device=dev, dtype=torch.float32)
            for lora in lora_wrapper.depth_loras.values():
                delta = (lora.lora_b @ lora.lora_a) * lora.scale
                l2_reg = l2_reg + delta.pow(2).sum()
            (args.depth_l2_anchor * l2_reg).backward()
            w_ddl2.append(float(l2_reg.detach().item()))

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            optimizer.step()
            listener_opf.after_optimizer_step(step)

        if step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t_train
            print(
                f"  [{args.arm} step {step:4d}/{args.steps}] txt={sum(w_txt)/max(1,len(w_txt)):.4f} "
                f"kl={sum(w_kl)/max(1,len(w_kl)) if w_kl else 0:.4f} "
                f"iaud={sum(w_iaud)/max(1,len(w_iaud)) if w_iaud else 0:.4f} "
                f"oaud={sum(w_oaud)/max(1,len(w_oaud)) if w_oaud else 0:.4f} "
                f"cb0={sum(w_c0)/max(1,len(w_c0)) if w_c0 else 0:.4f} "
                f"ddl2={sum(w_ddl2)/max(1,len(w_ddl2)) if w_ddl2 else 0:.4f} ({el:.1f}s)",
                flush=True,
            )
            w_txt.clear(); w_kl.clear(); w_iaud.clear(); w_oaud.clear(); w_c0.clear(); w_lopf.clear(); w_ddl2.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_arma_val(
                full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, tap_layer_idx=args.tap_layer_idx,
            )
            rl = evaluate_official_audio_redline(
                full_omni, processor, lora_wrapper, stock_ap_ref, v13_ap_ref, codec, dev, dtype, seed=42
            )
            dd_diff = _depth_decoder_max_abs_diff(full_omni.model.depth_decoder, stock_dd_ref)
            dd_emb_diff = _depth_decoder_max_abs_diff(
                full_omni.model.depth_decoder, stock_dd_ref, only_prefix="depth_embeddings."
            )
            assert dd_emb_diff == 0.0, f"depth_embeddings drifted! max_abs_diff={dd_emb_diff}"
            if not use_dd_lora:
                assert dd_diff == 0.0, f"Arm A1 DepthDecoder drifted! max_abs_diff={dd_diff}"

            sc_val = _sel_score(vm)
            print(
                f"  [{args.arm} VAL step {step}] sel={sc_val:.4f} "
                f"sqa_a={vm['val_interleaved_sqa_audio']:.4f} itts_a={vm['val_interleaved_tts_audio']:.4f} "
                f"oaud={vm['val_official_audio']:.4f} kl={vm['val_sqa_kl']:.4f} asr={vm['val_asr_loss']:.4f} | "
                f"official_4sent_cer={rl['official_audio_4sent_cer_mean']:.4f} pass<0.05={rl['redline_pass_lt_0p05']} "
                f"dd_max_diff={dd_diff:.5f}",
                flush=True,
            )
            history.append({
                "step": step,
                "val": vm,
                "sel_score": sc_val,
                "official_audio_redline": rl,
                "dd_max_abs_diff": dd_diff,
                "dd_emb_max_abs_diff": dd_emb_diff,
            })

            # Save best strictly honoring `< 0.05` official audio redline (with fallback only if smoke)
            eligible = bool(rl["redline_pass_lt_0p05"]) or args.smoke
            if eligible and sc_val < best_score:
                best_score = sc_val
                best_step = step
                save_arma_checkpoint(
                    out_dir / "best", lora_wrapper, full_omni.model.audio_projector,
                    arm=args.arm, step=step, val_metrics=vm, redline_metrics=rl,
                    dd_max_diff=dd_diff, dd_emb_max_diff=dd_emb_diff,
                    lm_param_cnt=lm_param_cnt, dd_param_cnt=dd_param_cnt,
                    args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                )
                print(
                    f"  [{args.arm} BEST] Saved best at step {step} (sel={best_score:.4f}, "
                    f"official_cer={rl['official_audio_4sent_cer_mean']:.4f})",
                    flush=True,
                )

    # Always save final checkpoint for transparency
    last_h = history[-1]
    save_arma_checkpoint(
        out_dir / "final", lora_wrapper, full_omni.model.audio_projector,
        arm=args.arm, step=args.steps, val_metrics=last_h["val"], redline_metrics=last_h["official_audio_redline"],
        dd_max_diff=float(last_h.get("dd_max_abs_diff", 0.0)),
        dd_emb_max_diff=float(last_h.get("dd_emb_max_abs_diff", 0.0)),
        lm_param_cnt=lm_param_cnt, dd_param_cnt=dd_param_cnt,
        args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    if best_step < 0:
        print(f"[{args.arm} WARN] No checkpoint passed <0.05 redline; copying final to best for audit.", flush=True)
        save_arma_checkpoint(
            out_dir / "best", lora_wrapper, full_omni.model.audio_projector,
            arm=args.arm, step=args.steps, val_metrics=last_h["val"], redline_metrics=last_h["official_audio_redline"],
            dd_max_diff=float(last_h.get("dd_max_abs_diff", 0.0)),
            dd_emb_max_diff=float(last_h.get("dd_emb_max_abs_diff", 0.0)),
            lm_param_cnt=lm_param_cnt, dd_param_cnt=dd_param_cnt,
            args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )

    summary = {
        "arm": args.arm,
        "best_step": best_step,
        "best_sel_score": best_score if best_step >= 0 else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "data_stats": data_stats,
        "starting_audit": starting_audit,
        "history": history,
    }
    (out_dir / "train_history.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[{args.arm} DONE] best_step={best_step} elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
