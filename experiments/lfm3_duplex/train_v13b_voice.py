#!/usr/bin/env python3
"""Stage 13b (`V13b_voice`): No-Think Single-Speaker Voice Alignment + Optional Frozen-LM DepthDecoder Anneal.

Combines:
  - Stage 13a `V13a_listener/best` (`lm_adapter.safetensors` + tuned `audio_projector.safetensors`
    [frozen in 13b to lock 160 ms Mandarin alignment & E09 robustness!] + `jepa_opf_listener.pt`)
  - Best pre-trained full `83.90M` `DepthDecoder` (`depth_decoder.safetensors` from `V11-B4a/best`
    or `V12-B/best`, chosen via zero-shot splice evaluation)

Training protocol:
  Phase 1 — Low-LR No-Think Joint Alignment (`--steps 550`, `lm_lr=2.0e-5`, `depth_lr=2.0e-5`):
    - 25% `speech_qa_nothink`: cached 3.12h single-speaker `Calm_Woman` 12-codebook interleaved QA
    - 18% `zh_tts_interleaved`: cached `Calm_Woman` 12-codebook interleaved TTS anchors
    - 20% `devnas_speech_qa_mixed_prefix`: Stage 13a 5.5k MiniMind-O replay supervising exact
      `<|mixed_start|> + first 6 text tokens` (zero conflict with 6:12 interleaved format!) +
      Listener Cross-Modal OPF
    - 20% `speech_asr`: balanced MiniMax + MiniMind + disjoint real humans (locks E09 & human ASR)
    - 14% `text_qa`: MiniMind + base Chinese QA (locks Text QA 7/7)
    -  3% `human_nothink_mixed_bridge`: disjoint real humans -> `<|mixed_start|>`
    - Training-only Listener + Speaker JEPA-Anything OPF (0 runtime params at export!)

  Phase 2 (Optional `--anneal-depth-steps 160`) — Frozen-LM `DepthDecoder` Anneal:
    - Freezes LM LoRA & AudioProjector completely (0 semantic/ASR drift!) and anneals full
      `83.90M DepthDecoder` (`1.5e-5 -> 1.5e-6`) on `Calm_Woman` 12-codebook speech QA + TTS
      conditioning latents from the final Phase-1 LM.

Exports `lm_adapter.safetensors`, `audio_projector.safetensors`, `depth_decoder.safetensors`,
and `v13_config.json` (100% 1:1 compatible with stock `model.safetensors`, 0 OPF runtime params).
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
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from build_stage1_zh_qa_dataset import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT
from duplex_jepa_opf import (
    DuplexOpfConfig,
    ListenerCrossModalOPFHead,
    SpeakerTemporalOPFHead,
    extract_listener_16_states,
    forward_hidden_with_tap,
)
from train_stage1b_interleaved import MODEL_DIR, _sha256_file
from train_stage1b_v11_b4a import verify_depth_decoder_stock_schema
from train_stage1b_v12_jepa import NoThinkPromptBuilder
from train_v13a_listener import (
    get_or_precompute_stock_text_targets_cached,
    verify_audio_projector_stock_schema,
)
from train_v13a_v2_distill import REFUSAL_FILTERS, kl_distill_logits
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V13A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a" / "best"
DEFAULT_DD_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4" / "ckpt_v11_b4a" / "best"
DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13b"

V13B_POOL_WEIGHTS: Dict[str, float] = {
    "speech_qa_nothink": 0.25,
    "zh_tts_interleaved": 0.18,
    "devnas_sqa_prefix": 0.20,
    "asr_base_minimax": 0.08,
    "asr_mm": 0.07,
    "asr_human": 0.05,
    "text_qa_mm": 0.08,
    "text_qa_base": 0.06,
    "human_nothink_mixed_bridge": 0.03,
}


def load_v13b_datasets(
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
    mm_train = [
        json.loads(l) for l in (v13_dataset_dir / "minimind_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    mm_val = [
        json.loads(l) for l in (v13_dataset_dir / "minimind_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    hum_devnas = [
        json.loads(l) for l in (v13_dataset_dir / "human_disjoint.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    base_train = [
        json.loads(l) for l in (base_dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    base_val = [
        json.loads(l) for l in (base_dataset_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]

    enc_cache: Dict[str, torch.Tensor] = {}
    enc_cache.update(torch.load(base_dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "minimind_5k_enc_cache.pt", map_location="cpu", weights_only=True))
    enc_cache.update(torch.load(v13_dataset_dir / "human_disjoint_enc_cache.pt", map_location="cpu", weights_only=True))
    codec_cache: Dict[str, torch.Tensor] = torch.load(
        base_dataset_dir / "asst_codec_cache.pt", map_location="cpu", weights_only=True
    )

    pools: Dict[str, List[Dict[str, Any]]] = {k: [] for k in V13B_POOL_WEIGHTS}
    human_pool: List[Dict[str, Any]] = []

    for r in mm_train:
        if not any(bad in str(r["assistant_text"]) for bad in REFUSAL_FILTERS):
            pools["devnas_sqa_prefix"].append({
                "id": f"v13b_pfx_{r['clip_id']}",
                "task": "devnas_sqa_prefix",
                "clip_id": r["clip_id"],
                "user_text": r["user_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": QA_SYSTEM_PROMPT,
                "asst_codec_id": None,
            })
            pools["text_qa_mm"].append({
                "id": f"v13b_tqa_{r['clip_id']}",
                "task": "text_qa",
                "clip_id": None,
                "user_text": r["user_text"],
                "assistant_text": r["assistant_text"],
                "system_prompt": QA_SYSTEM_PROMPT,
                "asst_codec_id": None,
            })
        pools["asr_mm"].append({
            "id": f"v13b_asr_{r['clip_id']}",
            "task": "speech_asr",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["user_text"],
            "system_prompt": ASR_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    for r in hum_devnas:
        row_h = {
            "id": f"v13b_hasr_{r['clip_id']}",
            "task": "speech_asr",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["user_text"],
            "system_prompt": ASR_SYSTEM_PROMPT,
            "asst_codec_id": None,
        }
        pools["asr_human"].append(row_h)
        human_pool.append(row_h)

    for r in base_train:
        row = dict(r)
        t = str(row["task"])
        if t == "speech_qa_interleaved":
            row["task"] = "speech_qa_nothink"
            pools["speech_qa_nothink"].append(row)
        elif t == "zh_tts_interleaved":
            pools["zh_tts_interleaved"].append(row)
        elif t == "speech_asr":
            if row.get("source") == "human_duplex_corpus_asr":
                pools["asr_human"].append(row)
                human_pool.append(row)
            else:
                pools["asr_base_minimax"].append(row)
        elif t == "text_qa":
            pools["text_qa_base"].append(row)

    for hr in human_pool:
        pools["human_nothink_mixed_bridge"].append({
            "id": f"v13b_hbr_{hr['clip_id']}",
            "task": "human_nothink_mixed_bridge",
            "clip_id": hr["clip_id"],
            "user_text": hr["user_text"],
            "assistant_text": "",
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    # Val rows: 48 base_val (speech_qa_nothink, zh_tts_interleaved, speech_asr) + 50 mm_val (devnas_sqa_prefix)
    val_rows: List[Dict[str, Any]] = []
    for r in base_val:
        row = dict(r)
        if row["task"] == "speech_qa_interleaved":
            row["task"] = "speech_qa_nothink"
        val_rows.append(row)
    for r in mm_val[:50]:
        val_rows.append({
            "id": f"v13b_val_pfx_{r['clip_id']}",
            "task": "devnas_sqa_prefix",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    rng = random.Random(seed)
    for k in pools:
        rng.shuffle(pools[k])

    stats = {
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "val_total": len(val_rows),
        "sampling_weights": V13B_POOL_WEIGHTS,
    }
    return pools, val_rows, enc_cache, codec_cache, stats


def compute_v13b_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float = 0.40,
    eos_frame_weight: float = 1.0,
    cb0_weight: float = 1.5,
    listener_opf: Optional[ListenerCrossModalOPFHead] = None,
    speaker_opf: Optional[SpeakerTemporalOPFHead] = None,
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]] = None,
    lam_listener_opf: float = 0.25,
    lam_speaker_opf: float = 0.10,
    tap_layer_idx: int = 17,
    rng_gen: Optional[torch.Generator] = None,
    update_opf_bank: bool = True,
    depth_only: bool = False,
) -> Dict[str, Any]:
    task = str(row["task"])
    embed_layer = full_omni.language_model.embed_tokens
    n_audio_in = 0
    enc_768: Optional[torch.Tensor] = None
    if row.get("clip_id"):
        enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        n_audio_in = int(enc_768.shape[0])

    if task == "devnas_sqa_prefix":
        pre_ids, post_ids = builder._get_audio_shell(str(row["system_prompt"]), enable_thinking=False)
        prompt_ids = pre_ids + [builder.audio_token_id] * n_audio_in + post_ids
        ans_toks = builder.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False)
        # Exact first burst of LFM3 6:12 interleaved format: <|mixed_start|> + first 6 text tokens!
        prefix_target = [builder.mixed_start_token_id] + ans_toks[: builder.n_text]
        input_ids_list = prompt_ids + prefix_target
        labels_list = [-100] * len(prompt_ids) + prefix_target
        audio_in_start: Optional[int] = len(pre_ids)
        prompt_end = len(prompt_ids)
        audio_out_codes: Optional[torch.Tensor] = None
    else:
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
    if depth_only:
        with torch.no_grad():
            hidden = lora_wrapper.forward_hidden(
                inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
            )
        h_tap = None
    elif listener_opf is not None and audio_in_start is not None:
        h_tap, hidden = forward_hidden_with_tap(
            lora_wrapper, inputs_embeds=inputs_embeds, attention_mask=attn_mask, tap_layer_idx=tap_layer_idx
        )
    else:
        h_tap = None
        hidden = lora_wrapper.forward_hidden(
            inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
        )

    text_loss_val = 0.0
    total_loss: Optional[torch.Tensor] = None
    if not depth_only:
        shift_labels = labels_t[:, 1:]
        valid_mask = shift_labels[0] != -100
        sup_hidden = hidden[0, :-1][valid_mask]
        sup_targets = shift_labels[0][valid_mask]
        logits = full_omni.lm_head(sup_hidden).float()

        if task == "devnas_sqa_prefix":
            # Exact CE on `<|mixed_start|>` (pos 0) + Frozen-Stock Pure-Text KL on the 6 opening tokens!
            # Prevents MiniMind answer-style drift while locking 10/10 auto_mixed_start + Stock semantics!
            mixed_ce = F.cross_entropy(logits[:1], sup_targets[:1])
            ans_prefix_ids = sup_targets[1:].tolist()
            if ans_prefix_ids:
                txt_p = builder._get_text_prompt_ids(str(row["system_prompt"]), str(row["user_text"]), enable_thinking=False)
                txt_plen = len(txt_p)
                txt_ids = torch.tensor([txt_p + ans_prefix_ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    t_emb = embed_layer(txt_ids)
                    t_mask = torch.ones((1, txt_ids.shape[1]), dtype=torch.long, device=device)
                    lora_wrapper._set_lora_enabled(False)
                    h_t = lora_wrapper.forward_hidden(inputs_embeds=t_emb, attention_mask=t_mask, past_key_values=None, use_checkpointing=False)
                    t_logits = full_omni.lm_head(h_t[0, txt_plen - 1 : -1]).float()
                    lora_wrapper._set_lora_enabled(True)
                kl_pfx = kl_distill_logits(logits[1:], t_logits, temperature=1.5)
                text_loss = 0.35 * mixed_ce + 0.65 * kl_pfx
            else:
                text_loss = mixed_ce
        elif task == "text_qa":
            # Frozen-Stock Pure-Text KL anchor (locks Pure-Text QA 7/7 with zero repetition loops!)
            with torch.no_grad():
                lora_wrapper._set_lora_enabled(False)
                h_t = lora_wrapper.forward_hidden(inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False)
                t_logits = full_omni.lm_head(h_t[0, :-1][valid_mask]).float()
                lora_wrapper._set_lora_enabled(True)
            text_loss = 0.85 * kl_distill_logits(logits, t_logits, temperature=1.5) + 0.15 * F.cross_entropy(logits, sup_targets)
        else:
            text_loss = F.cross_entropy(logits, sup_targets)

        text_loss_val = float(text_loss.detach().item())
        total_loss = text_loss

    audio_loss_val: Optional[float] = None
    cb0_val: Optional[float] = None
    spk_opf_pred_val: Optional[float] = None
    if codes_dev is not None and out_pos is not None and int(codes_dev.shape[0]) > 0:
        n_frames = int(codes_dev.shape[0])
        latents_f32 = hidden[0, out_pos - 1].float()
        if depth_only:
            latents_f32 = latents_f32.detach()
        if rng_gen is not None:
            ratio = torch.rand((n_frames, 1), generator=rng_gen).to(device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), generator=rng_gen).to(device=device) < ratio
        else:
            ratio = torch.rand((n_frames, 1), device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), device=device) < ratio
        masked |= ~masked.any(-1, keepdim=True)
        is_eos_row = (codes_dev == builder.audio_eos_code).all(-1, keepdim=True)
        masked |= is_eos_row

        dd_logits = full_omni.model.depth_decoder(latents_f32, codes_dev, masked)
        per_cb_loss = F.cross_entropy(dd_logits.transpose(1, 2).float(), codes_dev, reduction="none")
        cb_w = torch.ones((1, builder.num_codebooks), device=device, dtype=torch.float32)
        cb_w[0, 0] = float(cb0_weight)
        eos_w = torch.where(is_eos_row, float(eos_frame_weight), 1.0)
        weights = masked.float() * cb_w * eos_w
        audio_loss = (per_cb_loss * weights).sum() / weights.sum().clamp_min(1.0)

        m_f = masked.float()
        cb0_val = float((per_cb_loss[:, 0].detach() * m_f[:, 0]).sum().item() / m_f[:, 0].sum().clamp_min(1.0).item())
        audio_loss_val = float(audio_loss.detach().item())
        total_loss = audio_loss if total_loss is None else (total_loss + float(audio_loss_weight) * audio_loss)

        if not depth_only and speaker_opf is not None and lam_speaker_opf > 0.0:
            s_out = speaker_opf.compute_loss(latents_f32)
            if s_out is not None:
                total_loss = total_loss + float(lam_speaker_opf) * s_out["total"]
                spk_opf_pred_val = float(s_out["prediction"].detach().item())

    lst_opf_pred_val: Optional[float] = None
    if (
        not depth_only
        and listener_opf is not None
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

    assert total_loss is not None
    return {
        "loss": total_loss,
        "text_loss": text_loss_val,
        "audio_loss": audio_loss_val,
        "audio_cb0_loss": cb0_val,
        "listener_opf_pred": lst_opf_pred_val,
        "speaker_opf_pred": spk_opf_pred_val,
    }


@torch.no_grad()
def evaluate_v13b_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float,
    eos_frame_weight: float,
    cb0_weight: float,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    speaker_opf: Optional[SpeakerTemporalOPFHead],
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]],
    lam_listener_opf: float,
    lam_speaker_opf: float,
    tap_layer_idx: int,
) -> Dict[str, float]:
    lora_wrapper.eval()
    full_omni.model.depth_decoder.eval()
    if listener_opf is not None:
        listener_opf.eval()
    if speaker_opf is not None:
        speaker_opf.eval()

    gen = torch.Generator(device="cpu").manual_seed(987654321)
    sqa_t, sqa_a, sqa_c0 = [], [], []
    tts_a, tts_c0 = [], []
    pfx_t, asr_t, lopf_p, sopf_p = [], [], [], []

    for row in val_rows:
        out = compute_v13b_loss(
            full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, device, dtype,
            audio_loss_weight=audio_loss_weight, eos_frame_weight=eos_frame_weight, cb0_weight=cb0_weight,
            listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
            lam_listener_opf=lam_listener_opf, lam_speaker_opf=lam_speaker_opf,
            tap_layer_idx=tap_layer_idx, rng_gen=gen, update_opf_bank=False, depth_only=False,
        )
        t = str(row["task"])
        if t == "speech_qa_nothink":
            sqa_t.append(out["text_loss"])
            if out["audio_loss"] is not None:
                sqa_a.append(out["audio_loss"])
                sqa_c0.append(out["audio_cb0_loss"])
        elif t == "zh_tts_interleaved":
            if out["audio_loss"] is not None:
                tts_a.append(out["audio_loss"])
                tts_c0.append(out["audio_cb0_loss"])
        elif t == "devnas_sqa_prefix":
            pfx_t.append(out["text_loss"])
        elif t == "speech_asr":
            asr_t.append(out["text_loss"])
        if out["listener_opf_pred"] is not None:
            lopf_p.append(out["listener_opf_pred"])
        if out["speaker_opf_pred"] is not None:
            sopf_p.append(out["speaker_opf_pred"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_sqa_a, m_tts_a, m_sqa_t, m_pfx_t, m_asr_t = _m(sqa_a), _m(tts_a), _m(sqa_t), _m(pfx_t), _m(asr_t)
    combined = round(0.30 * m_sqa_a + 0.25 * m_tts_a + 0.15 * m_sqa_t + 0.15 * m_pfx_t + 0.15 * m_asr_t, 4)
    return {
        "val_sqa_audio_loss": m_sqa_a,
        "val_sqa_cb0_loss": _m(sqa_c0),
        "val_tts_audio_loss": m_tts_a,
        "val_tts_cb0_loss": _m(tts_c0),
        "val_sqa_text_loss": m_sqa_t,
        "val_devnas_prefix_loss": m_pfx_t,
        "val_asr_loss": m_asr_t,
        "val_listener_opf_pred": _m(lopf_p),
        "val_speaker_opf_pred": _m(sopf_p),
        "val_combined_loss": combined,
    }


@torch.no_grad()
def audit_v13b_opf(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    listener_opf: ListenerCrossModalOPFHead,
    speaker_opf: SpeakerTemporalOPFHead,
    tap_layer_idx: int,
    device: str,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    lora_wrapper.eval()
    listener_opf.eval()
    speaker_opf.eval()
    embed_layer = full_omni.language_model.embed_tokens
    lst_16, lst_sum4, spk_states = [], [], []

    for row in val_rows:
        n_audio_in = 0
        enc_768 = None
        if row.get("clip_id"):
            enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
            n_audio_in = int(enc_768.shape[0])
        task = str(row["task"])
        if task == "devnas_sqa_prefix":
            pre_ids, post_ids = builder._get_audio_shell(str(row["system_prompt"]), enable_thinking=False)
            input_ids_list = pre_ids + [builder.audio_token_id] * n_audio_in + post_ids
            audio_in_start, prompt_end, audio_out_codes = len(pre_ids), len(input_ids_list), None
        else:
            asst_frames = codec_cache[str(row["asst_codec_id"])] if row.get("asst_codec_id") else None
            input_ids_list, _, audio_in_start, prompt_end, audio_out_codes = builder.build_nothink_example(
                row, n_audio_in=n_audio_in, asst_frames=asst_frames
            )
        ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
        embeds = embed_layer(ids_t).clone()
        if enc_768 is not None and audio_in_start is not None:
            embeds[0, audio_in_start : audio_in_start + n_audio_in] = full_omni.model.audio_projector(enc_768).to(
                dtype=embeds.dtype
            )
        out_pos = None
        if audio_out_codes is not None:
            codes_dev = audio_out_codes.to(device=device)
            out_pos = (ids_t[0] == builder.audio_out_token_id).nonzero(as_tuple=False).squeeze(-1)
            embeds[0, out_pos] = full_omni.model.get_audio_out_embeds(codes_dev).to(dtype=embeds.dtype)
        attn_mask = torch.ones((1, embeds.shape[1]), dtype=torch.long, device=device)
        h_tap, hidden = forward_hidden_with_tap(
            lora_wrapper, inputs_embeds=embeds, attention_mask=attn_mask, tap_layer_idx=tap_layer_idx
        )
        if audio_in_start is not None and n_audio_in > 0:
            ctx_16, _ = extract_listener_16_states(
                h_tap, hidden, audio_in_start, audio_in_start + n_audio_in, prompt_end, n_suffix_slots=7
            )
            lst_16.append(ctx_16.float().cpu())
            lst_sum4.append(ctx_16[[0, 7, 8, 15]].float().cpu())
        if out_pos is not None and int(out_pos.numel()) > 0:
            spk_states.append(hidden[0, out_pos - 1].float().cpu())

    res: Dict[str, Any] = {}
    if lst_16:
        res["listener_opf_all16"] = listener_opf.audit(torch.cat(lst_16, dim=0).to(device))
        res["listener_opf_summary4"] = listener_opf.audit(torch.cat(lst_sum4, dim=0).to(device))
    if spk_states:
        all_spk = torch.cat(spk_states, dim=0)
        if all_spk.shape[0] > 1024:
            idx = torch.linspace(0, all_spk.shape[0] - 1, steps=1024).long()
            all_spk = all_spk[idx]
        res["speaker_opf"] = speaker_opf.audit(all_spk.to(device))
    return res


def save_v13b_checkpoint(
    out_dir: Path,
    lora_wrapper: DuplexT1LoRAModel,
    audio_projector: Optional[nn.Module],
    depth_decoder: nn.Module,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    speaker_opf: Optional[SpeakerTemporalOPFHead],
    *,
    v13a_ckpt: Path,
    dd_init_ckpt: Path,
    step: int,
    anneal_steps: int,
    metrics: Dict[str, Any],
    ap_schema: Optional[Dict[str, Any]],
    dd_schema: Dict[str, Any],
    lm_param_cnt: int,
    opf_audit: Optional[Dict[str, Any]],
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

    ap_file: Optional[str] = None
    ap_sha: Optional[str] = None
    if audio_projector is not None:
        ap_tensors = {
            k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            for k, v in audio_projector.state_dict().items()
        }
        ap_path = out_dir / "audio_projector.safetensors"
        save_safetensors(ap_tensors, str(ap_path))
        ap_file = "audio_projector.safetensors"
        ap_sha = _sha256_file(ap_path)

    dd_tensors = {
        k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        for k, v in depth_decoder.state_dict().items()
    }
    dd_path = out_dir / "depth_decoder.safetensors"
    save_safetensors(dd_tensors, str(dd_path))

    if listener_opf is not None and speaker_opf is not None:
        torch.save(
            {
                "listener_opf": {k: v.detach().cpu() for k, v in listener_opf.state_dict().items()},
                "speaker_opf": {k: v.detach().cpu() for k, v in speaker_opf.state_dict().items()},
            },
            out_dir / "jepa_opf_heads.pt",
        )

    cfg = {
        "format": "lfm3-v13-voice-v1",
        "arm": "v13b_voice",
        "base_model": str(MODEL_DIR),
        "v13a_source_ckpt": str(v13a_ckpt),
        "depth_decoder_init_ckpt": str(dd_init_ckpt),
        "lm_lora_rank": lora_wrapper.rank,
        "lm_lora_alpha": lora_wrapper.alpha,
        "lm_adapter_file": "lm_adapter.safetensors",
        "lm_adapter_sha256": _sha256_file(lm_path),
        "lm_adapter_size_mb": round(lm_path.stat().st_size / (1024.0 * 1024.0), 2),
        "lm_trainable_params": lm_param_cnt,
        "audio_projector_tuned": audio_projector is not None,
        "audio_projector_file": ap_file,
        "audio_projector_sha256": ap_sha,
        "audio_projector_params": int(ap_schema["total_params"]) if ap_schema else 0,
        "depth_decoder_file": "depth_decoder.safetensors",
        "depth_decoder_sha256": _sha256_file(dd_path),
        "depth_decoder_size_mb": round(dd_path.stat().st_size / (1024.0 * 1024.0), 2),
        "depth_decoder_params": int(dd_schema["total_params"]),
        "depth_decoder_tensors": int(dd_schema["num_tensors"]),
        "depth_decoder_schema_verified": bool(dd_schema["passed"]),
        "think_bridge": False,
        "use_jepa_opf": listener_opf is not None,
        "opf_runtime_overhead_params": 0,
        "step": int(step),
        "anneal_depth_steps": int(anneal_steps),
        "val_metrics": metrics,
        "opf_geometry_audit": opf_audit,
        "train_args": args_dict,
    }
    (out_dir / "v13_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 13b: V13b No-Think Single-Speaker Voice Alignment.")
    parser.add_argument("--v13a-ckpt", type=Path, default=DEFAULT_V13A_CKPT)
    parser.add_argument("--depth-decoder-ckpt", type=Path, default=DEFAULT_DD_CKPT)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=int, default=550)
    parser.add_argument("--anneal-depth-steps", type=int, default=160)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lr", type=float, default=2.0e-5)
    parser.add_argument("--depth-lr", type=float, default=2.0e-5)
    parser.add_argument("--anneal-depth-lr", type=float, default=1.5e-5)
    parser.add_argument("--opf-lr", type=float, default=3.0e-4)
    parser.add_argument("--audio-loss-weight", type=float, default=0.40)
    parser.add_argument("--eos-frame-weight", type=float, default=1.0)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--lam-listener-opf", type=float, default=0.25)
    parser.add_argument("--lam-speaker-opf", type=float, default=0.10)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.anneal_depth_steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1
        args.out_dir = args.out_dir.parent / "ckpt_v13b_smoke"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    pools, val_rows, enc_cache, codec_cache, data_stats = load_v13b_datasets(
        args.v13_dataset_dir, args.base_dataset_dir, args.seed
    )
    print(f"[V13b] Unified datasets loaded: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    v13a_cfg = json.loads((args.v13a_ckpt / "v13_config.json").read_text(encoding="utf-8"))
    dd_cfg_path = args.depth_decoder_ckpt / "stage1b_v4_config.json"
    if not dd_cfg_path.is_file():
        dd_cfg_path = args.depth_decoder_ckpt / "v13_config.json"
    dd_cfg = json.loads(dd_cfg_path.read_text(encoding="utf-8"))

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    # Load V13a LM LoRA
    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(v13a_cfg["lm_lora_rank"]),
        alpha=float(v13a_cfg["lm_lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    lm_sd = load_safetensors(str(args.v13a_ckpt / v13a_cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    # Load V13a AudioProjector (kept FROZEN in 13b to lock 160 ms Mandarin alignment & E09!)
    ap_tuned = bool(v13a_cfg.get("audio_projector_file"))
    ap_schema: Optional[Dict[str, Any]] = None
    if ap_tuned:
        ap_sd = load_safetensors(str(args.v13a_ckpt / v13a_cfg["audio_projector_file"]), device="cpu")
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=dev, dtype=dtype) for k, v in ap_sd.items()}, strict=True
        )
        full_omni.model.audio_projector.eval()
        ap_schema = verify_audio_projector_stock_schema(full_omni.model.audio_projector)
        assert ap_schema["passed"]
        print(f"[V13b] Loaded & froze V13a AudioProjector ({ap_schema['total_params']:,} params).", flush=True)

    # Load full 83.90M DepthDecoder in fp32 master weights
    dd_sd = load_safetensors(str(args.depth_decoder_ckpt / dd_cfg["depth_decoder_file"]), device="cpu")
    depth_decoder = full_omni.model.depth_decoder
    depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_sd.items()}, strict=True)
    depth_decoder.to(device=dev, dtype=torch.float32)
    for p in depth_decoder.parameters():
        p.requires_grad_(True)
    dd_schema = verify_depth_decoder_stock_schema(depth_decoder)
    assert dd_schema["passed"], f"DepthDecoder schema mismatch: {dd_schema}"

    builder = NoThinkPromptBuilder(processor, full_omni.config)

    # Load trained V13a Listener OPF + fresh Speaker OPF
    d_model = int(full_omni.config.text_config.hidden_size)
    opf_cfg = DuplexOpfConfig(
        state_dim=d_model,
        num_factors=args.opf_k,
        factor_dim=d_model // args.opf_k,
        tap_layer_idx=args.tap_layer_idx,
        qr_retraction_frequency=10,
        decorrelation_weight=0.15,
        bank_size=128,
        seed=args.seed,
    )
    listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    v13a_opf_path = args.v13a_ckpt / "jepa_opf_listener.pt"
    if v13a_opf_path.is_file():
        saved_opf = torch.load(v13a_opf_path, map_location="cpu", weights_only=True)
        listener_opf.load_state_dict(saved_opf["listener_opf"], strict=True)
        print(f"[V13b] Warm-started Listener OPF from {v13a_opf_path}", flush=True)
    speaker_opf = SpeakerTemporalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)

    # Reuse cached stock pure-text OPF targets from V13a!
    all_audio_rows = [r for k, rs in pools.items() if "text_qa" not in k and "tts" not in k for r in rs] + val_rows
    cache_p = (
        args.out_dir / "smoke_text_targets.pt"
        if args.smoke
        else args.v13_dataset_dir / "stock_text_targets_v13a_L18_L24.pt"
    )
    if args.smoke:
        all_audio_rows = all_audio_rows[:30] + val_rows[:12]
    text_tgt_cache = get_or_precompute_stock_text_targets_cached(
        full_omni, lora_wrapper, builder, all_audio_rows, args.tap_layer_idx, cache_p, dev
    )

    lm_params = [p for p in lora_wrapper.parameters() if p.requires_grad]
    dd_params = [p for p in depth_decoder.parameters() if p.requires_grad]
    opf_params = [p for p in listener_opf.parameters() if p.requires_grad] + [p for p in speaker_opf.parameters() if p.requires_grad]
    lm_param_cnt = sum(p.numel() for p in lm_params)

    optimizer = torch.optim.AdamW([
        {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
        {"params": dd_params, "lr": args.depth_lr, "weight_decay": args.weight_decay, "name": "depth_decoder"},
        {"params": opf_params, "lr": args.opf_lr, "weight_decay": 0.0, "name": "opf"},
    ])
    all_trainable = lm_params + dd_params + opf_params

    def _lr_scale(step: int, total: int, warmup: int) -> float:
        if step <= warmup:
            return float(step) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    val_eval_rows = val_rows[:12] if args.smoke else val_rows
    val0 = evaluate_v13b_val(
        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
        audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
        listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
        lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
    )
    print(f"[V13b] step=0 val={json.dumps(val0, ensure_ascii=False)}", flush=True)
    best_val = float(val0["val_combined_loss"])
    best_step = 0
    best_metrics = dict(val0)

    pool_names = list(V13B_POOL_WEIGHTS.keys())
    pool_probs = [V13B_POOL_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + 19)

    def _next_row(subset_names: Optional[List[str]] = None) -> Dict[str, Any]:
        if subset_names is None:
            pname = rng.choices(pool_names, weights=pool_probs, k=1)[0]
        else:
            pname = rng.choice(subset_names)
        arr = pools[pname]
        idx = pool_cursors[pname]
        if idx >= len(arr):
            rng.shuffle(arr)
            idx = 0
        row = arr[idx]
        pool_cursors[pname] = idx + 1
        return row

    history: List[Dict[str, Any]] = []
    w_txt, w_aud, w_cb0, w_lopf, w_sopf = [], [], [], [], []
    t_train = time.perf_counter()

    # ---------- PHASE 1: Low-LR No-Think Joint Alignment ----------
    for step in range(1, args.steps + 1):
        lora_wrapper.train()
        depth_decoder.train()
        listener_opf.train()
        speaker_opf.train()

        sc = _lr_scale(step, args.steps, args.warmup_steps)
        for g in optimizer.param_groups:
            if g["name"] == "lm_lora":
                g["lr"] = args.lm_lr * sc
            elif g["name"] == "depth_decoder":
                g["lr"] = args.depth_lr * sc
            elif g["name"] == "opf":
                g["lr"] = args.opf_lr * sc

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            row = _next_row()
            out = compute_v13b_loss(
                full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf,
                tap_layer_idx=args.tap_layer_idx, update_opf_bank=True, depth_only=False,
            )
            (out["loss"] / float(args.grad_accum)).backward()
            w_txt.append(out["text_loss"])
            if out["audio_loss"] is not None:
                w_aud.append(out["audio_loss"])
                w_cb0.append(out["audio_cb0_loss"])
            if out["listener_opf_pred"] is not None:
                w_lopf.append(out["listener_opf_pred"])
            if out["speaker_opf_pred"] is not None:
                w_sopf.append(out["speaker_opf_pred"])

        torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
        optimizer.step()
        listener_opf.after_optimizer_step(step)
        speaker_opf.after_optimizer_step(step)

        if step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t_train
            print(
                f"  [V13b-P1 step {step:4d}/{args.steps}] txt={sum(w_txt)/max(1,len(w_txt)):.4f} "
                f"aud={sum(w_aud)/max(1,len(w_aud)) if w_aud else 0:.4f} "
                f"cb0={sum(w_cb0)/max(1,len(w_cb0)) if w_cb0 else 0:.4f} "
                f"lopf={sum(w_lopf)/max(1,len(w_lopf)) if w_lopf else 0:.4f} "
                f"sopf={sum(w_sopf)/max(1,len(w_sopf)) if w_sopf else 0:.4f} ({el:.1f}s)",
                flush=True,
            )
            w_txt.clear(); w_aud.clear(); w_cb0.clear(); w_lopf.clear(); w_sopf.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_v13b_val(
                full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
            )
            print(f"  [V13b-P1 VAL step {step}] {json.dumps(vm, ensure_ascii=False)}", flush=True)
            history.append({"phase": "joint", "step": step, "val": vm})
            if float(vm["val_combined_loss"]) < best_val:
                best_val = float(vm["val_combined_loss"])
                best_step = step
                best_metrics = dict(vm)
                aud_opf = audit_v13b_opf(
                    full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
                    listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
                )
                save_v13b_checkpoint(
                    args.out_dir / "best_joint", lora_wrapper,
                    full_omni.model.audio_projector if ap_tuned else None,
                    depth_decoder, listener_opf, speaker_opf,
                    v13a_ckpt=args.v13a_ckpt, dd_init_ckpt=args.depth_decoder_ckpt,
                    step=step, anneal_steps=0, metrics=vm, ap_schema=ap_schema, dd_schema=dd_schema,
                    lm_param_cnt=lm_param_cnt, opf_audit=aud_opf,
                    args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                )
                print(f"  [V13b-P1 BEST] Saved best_joint at step {step} (val_combined={best_val:.4f})", flush=True)

    # Restore best_joint weights before Phase 2 frozen-LM DepthDecoder anneal
    bj_dir = args.out_dir / "best_joint"
    if bj_dir.is_dir():
        lm_bj = load_safetensors(str(bj_dir / "lm_adapter.safetensors"), device="cpu")
        with torch.no_grad():
            for l_idx, lmap in lora_wrapper.loras.items():
                for proj_name, lora in lmap.items():
                    pfx = f"lm.layers.{l_idx}.{proj_name}"
                    lora.lora_a.data.copy_(lm_bj[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                    lora.lora_b.data.copy_(lm_bj[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
        dd_bj = load_safetensors(str(bj_dir / "depth_decoder.safetensors"), device="cpu")
        depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_bj.items()}, strict=True)

    # ---------- PHASE 2: Optional Frozen-LM DepthDecoder Anneal (0 LM drift!) ----------
    final_metrics = dict(best_metrics)
    if args.anneal_depth_steps > 0:
        print(
            f"\n[V13b-P2] Starting {args.anneal_depth_steps}-step FROZEN-LM DepthDecoder anneal "
            f"(0 LM drift, lr={args.anneal_depth_lr})...",
            flush=True,
        )
        for p in lora_wrapper.parameters():
            p.requires_grad_(False)
        lora_wrapper.eval()
        dd_opt = torch.optim.AdamW(dd_params, lr=args.anneal_depth_lr, weight_decay=args.weight_decay)
        best_aud_val = 0.5 * best_metrics["val_sqa_audio_loss"] + 0.5 * best_metrics["val_tts_audio_loss"]
        w_a2, w_c2 = [], []
        t_p2 = time.perf_counter()

        for astep in range(1, args.anneal_depth_steps + 1):
            depth_decoder.train()
            sc2 = _lr_scale(astep, args.anneal_depth_steps, max(1, args.anneal_depth_steps // 10))
            for g in dd_opt.param_groups:
                g["lr"] = args.anneal_depth_lr * sc2
            dd_opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                row = _next_row(["speech_qa_nothink", "zh_tts_interleaved"])
                out = compute_v13b_loss(
                    full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=1.0, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                    update_opf_bank=False, depth_only=True,
                )
                (out["loss"] / float(args.grad_accum)).backward()
                w_a2.append(out["audio_loss"])
                w_c2.append(out["audio_cb0_loss"])
            torch.nn.utils.clip_grad_norm_(dd_params, max_norm=1.0)
            dd_opt.step()

            if astep % max(1, min(40, args.anneal_depth_steps)) == 0 or astep == args.anneal_depth_steps:
                vm2 = evaluate_v13b_val(
                    full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                    listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                    lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
                )
                aud_combo = 0.5 * vm2["val_sqa_audio_loss"] + 0.5 * vm2["val_tts_audio_loss"]
                print(
                    f"  [V13b-P2 astep {astep:3d}/{args.anneal_depth_steps}] train_aud={sum(w_a2)/max(1,len(w_a2)):.4f} "
                    f"val_sqa_aud={vm2['val_sqa_audio_loss']:.4f} val_tts_aud={vm2['val_tts_audio_loss']:.4f} "
                    f"({time.perf_counter()-t_p2:.1f}s)",
                    flush=True,
                )
                w_a2.clear(); w_c2.clear()
                history.append({"phase": "anneal_dd", "astep": astep, "val": vm2})
                if aud_combo <= best_aud_val:
                    best_aud_val = aud_combo
                    final_metrics = dict(vm2)
                    aud_opf = audit_v13b_opf(
                        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
                        listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
                    )
                    save_v13b_checkpoint(
                        args.out_dir / "best", lora_wrapper,
                        full_omni.model.audio_projector if ap_tuned else None,
                        depth_decoder, listener_opf, speaker_opf,
                        v13a_ckpt=args.v13a_ckpt, dd_init_ckpt=args.depth_decoder_ckpt,
                        step=best_step, anneal_steps=astep, metrics=vm2, ap_schema=ap_schema, dd_schema=dd_schema,
                        lm_param_cnt=lm_param_cnt, opf_audit=aud_opf,
                        args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    )
                    print(f"  [V13b-P2 BEST] Saved best at astep {astep} (aud_combo={aud_combo:.4f})", flush=True)

    # Ensure `best` always exists (fall back to `best_joint` if anneal didn't beat it)
    if not (args.out_dir / "best" / "v13_config.json").is_file():
        aud_opf = audit_v13b_opf(
            full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
            listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
        )
        save_v13b_checkpoint(
            args.out_dir / "best", lora_wrapper,
            full_omni.model.audio_projector if ap_tuned else None,
            depth_decoder, listener_opf, speaker_opf,
            v13a_ckpt=args.v13a_ckpt, dd_init_ckpt=args.depth_decoder_ckpt,
            step=best_step, anneal_steps=0, metrics=best_metrics, ap_schema=ap_schema, dd_schema=dd_schema,
            lm_param_cnt=lm_param_cnt, opf_audit=aud_opf,
            args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )

    summary = {
        "best_joint_step": best_step,
        "best_joint_val": best_metrics,
        "final_best_val": final_metrics,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[V13b Done] best_joint_step={best_step} final_val={final_metrics} elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
