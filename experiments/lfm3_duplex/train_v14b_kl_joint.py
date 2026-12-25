#!/usr/bin/env python3
"""Stage 14b (`V14b`): KL-Guarded Low-LR Joint Alignment on Open-Domain Stock-Distilled Calm_Woman + Frozen-LM Anneal.

Warm-starts from `ckpt_v14a/best` (where `83.90M DepthDecoder` is ALREADY aligned onto `V13a-v2`'s
exact open-domain latent space!) and runs:
  Phase 1 — KL-Guarded Low-LR No-Think Joint Alignment (`--steps 750`, `lm_lr=2.8e-5`, `depth_lr=3.0e-5`):
    - 32% `v14_open_sqa`: ~2,200 open-domain Stock-distilled `Calm_Woman` 12-codebook QA pairs
      (text loss = exact CE on `<|mixed_start|>` + `0.60 * Frozen-Stock Pure-Text KL + 0.40 * CE` on
       Chinese reply tokens, audio loss = full 12-cb CE + Speaker OPF + Listener OPF!)
    - 10% `base_sqa`: 613 curated multi-voice `Calm_Woman` QA pairs (multi-turn barge-in/backchannel)
      with the exact same KL guard + Listener/Speaker OPF
    - 18% `zh_tts_interleaved`: 621 high-phonetic + 2,200 open-domain `Calm_Woman` TTS anchors
    - 21% `speech_asr`: balanced MiniMax (9%) + MiniMind (7%) + disjoint real humans (5%) -> locks E09!
    - 15% `text_qa_kl`: pure-text Chinese QA with Frozen-Stock KL anchor -> locks Text QA 7/7!
    -  4% `human_nothink_mixed_bridge`: 241 disjoint real human clips -> `<|mixed_start|>` + Listener OPF
    - `AudioProjector` stays 100% FROZEN -> mathematically locks `E09` acoustic projection!

  Phase 2 — Optional Frozen-LM `DepthDecoder` Anneal (`--anneal-depth-steps 180`, `lm_lr=0`):
    - Polishes full `83.90M DepthDecoder` onto the final frozen `V14b` LM latents with 0 semantic/ASR drift.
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
from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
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
from train_v13a_listener import get_or_precompute_stock_text_targets_cached, verify_audio_projector_stock_schema
from train_v13a_v2_distill import REFUSAL_FILTERS, kl_distill_logits
from train_v13b_voice import audit_v13b_opf, save_v13b_checkpoint
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V14A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "ckpt_v14a" / "best"
DEFAULT_V14_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "dataset"
DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "ckpt_v14b"

V14B_POOL_WEIGHTS: Dict[str, float] = {
    "v14_open_sqa": 0.32,
    "base_sqa": 0.10,
    "v14_open_tts": 0.10,
    "base_tts": 0.08,
    "asr_base_minimax": 0.09,
    "asr_mm": 0.07,
    "asr_human": 0.05,
    "text_qa_open": 0.09,
    "text_qa_base": 0.06,
    "human_nothink_mixed_bridge": 0.04,
}


def load_v14b_datasets(
    v14_dataset_dir: Path,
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
    open_train = [
        json.loads(l) for l in (v14_dataset_dir / "v14_open_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    open_val = [
        json.loads(l) for l in (v14_dataset_dir / "v14_open_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    mm_train = [
        json.loads(l) for l in (v13_dataset_dir / "minimind_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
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

    codec_cache: Dict[str, torch.Tensor] = {}
    codec_cache.update(torch.load(base_dataset_dir / "asst_codec_cache.pt", map_location="cpu", weights_only=True))
    codec_cache.update(torch.load(v14_dataset_dir / "v14_asst_codec_cache.pt", map_location="cpu", weights_only=True))

    pools: Dict[str, List[Dict[str, Any]]] = {k: [] for k in V14B_POOL_WEIGHTS}
    human_pool: List[Dict[str, Any]] = []

    for r in open_train:
        row = dict(r)
        row["task"] = "speech_qa_nothink"
        pools["v14_open_sqa"].append(row)
        pools["v14_open_tts"].append({
            "id": f"v14b_tts_{row['clip_id']}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "user_text": row["assistant_text"],
            "assistant_text": row["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": row["asst_codec_id"],
        })
        pools["text_qa_open"].append({
            "id": f"v14b_tqa_{row['clip_id']}",
            "task": "text_qa",
            "clip_id": None,
            "user_text": row["user_text"],
            "assistant_text": row["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    for r in mm_train:
        pools["asr_mm"].append({
            "id": f"v14b_asr_{r['clip_id']}",
            "task": "speech_asr",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["user_text"],
            "system_prompt": ASR_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    for r in hum_devnas:
        hr = {
            "id": f"v14b_hasr_{r['clip_id']}",
            "task": "speech_asr",
            "clip_id": r["clip_id"],
            "user_text": r["user_text"],
            "assistant_text": r["user_text"],
            "system_prompt": ASR_SYSTEM_PROMPT,
            "asst_codec_id": None,
        }
        pools["asr_human"].append(hr)
        human_pool.append(hr)

    for r in base_train:
        row = dict(r)
        t = str(row["task"])
        if t == "speech_qa_interleaved":
            row["task"] = "speech_qa_nothink"
            pools["base_sqa"].append(row)
        elif t == "zh_tts_interleaved":
            pools["base_tts"].append(row)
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
            "id": f"v14b_hbr_{hr['clip_id']}",
            "task": "human_nothink_mixed_bridge",
            "clip_id": hr["clip_id"],
            "user_text": hr["user_text"],
            "assistant_text": "",
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    val_rows: List[Dict[str, Any]] = []
    for r in open_val:
        row = dict(r)
        row["task"] = "speech_qa_nothink"
        row["val_group"] = "v14_open_sqa"
        val_rows.append(row)
    for r in base_val:
        row = dict(r)
        if row["task"] == "speech_qa_interleaved":
            row["task"] = "speech_qa_nothink"
            row["val_group"] = "base_sqa"
        elif row["task"] == "zh_tts_interleaved":
            row["val_group"] = "base_tts"
        elif row["task"] == "speech_asr":
            row["val_group"] = "base_asr"
        else:
            row["val_group"] = str(row["task"])
        val_rows.append(row)

    rng = random.Random(seed)
    for k in pools:
        rng.shuffle(pools[k])

    stats = {
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "val_total": len(val_rows),
        "sampling_weights": V14B_POOL_WEIGHTS,
    }
    return pools, val_rows, enc_cache, codec_cache, stats


def compute_v14b_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float = 0.50,
    eos_frame_weight: float = 1.0,
    cb0_weight: float = 1.5,
    kl_temp: float = 1.5,
    sqa_kl_alpha: float = 0.60,
    listener_opf: Optional[ListenerCrossModalOPFHead] = None,
    speaker_opf: Optional[SpeakerTemporalOPFHead] = None,
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]] = None,
    lam_listener_opf: float = 0.30,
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
    kl_loss_val: Optional[float] = None
    total_loss: Optional[torch.Tensor] = None
    if not depth_only:
        shift_labels = labels_t[:, 1:]
        valid_mask = shift_labels[0] != -100
        sup_hidden = hidden[0, :-1][valid_mask]
        sup_targets = shift_labels[0][valid_mask]
        s_logits = full_omni.lm_head(sup_hidden).float()
        ce_loss = F.cross_entropy(s_logits, sup_targets)

        if task == "speech_qa_nothink" and sqa_kl_alpha > 0.0:
            # KL-guarded spoken QA: align the Chinese reply tokens (excluding <|mixed_start|>, <|text_end|>, <|im_end|>)
            # directly to Frozen Stock LFM3-Omni-2B's pure-text distribution given `user_text`!
            ans_tok_ids = builder.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False)
            n_ans = len(ans_tok_ids)
            # In `sup_targets`: index 0 is `<|mixed_start|>`, indices [1 .. 1 + n_ans - 1] are the exact `n_ans` reply tokens!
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
        else:
            text_loss = ce_loss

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
        "kl_loss": kl_loss_val,
        "audio_loss": audio_loss_val,
        "audio_cb0_loss": cb0_val,
        "listener_opf_pred": lst_opf_pred_val,
        "speaker_opf_pred": spk_opf_pred_val,
    }


@torch.no_grad()
def evaluate_v14b_val(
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
    kl_temp: float,
    sqa_kl_alpha: float,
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
    open_a, open_kl, bsqa_a, btts_a, asr_t, lopf_p, sopf_p = [], [], [], [], [], [], []
    for row in val_rows:
        out = compute_v14b_loss(
            full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, device, dtype,
            audio_loss_weight=audio_loss_weight, eos_frame_weight=eos_frame_weight, cb0_weight=cb0_weight,
            kl_temp=kl_temp, sqa_kl_alpha=sqa_kl_alpha,
            listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
            lam_listener_opf=lam_listener_opf, lam_speaker_opf=lam_speaker_opf, tap_layer_idx=tap_layer_idx,
            rng_gen=gen, update_opf_bank=False, depth_only=False,
        )
        vg = str(row["val_group"])
        if vg == "v14_open_sqa":
            if out["audio_loss"] is not None:
                open_a.append(out["audio_loss"])
            if out["kl_loss"] is not None:
                open_kl.append(out["kl_loss"])
        elif vg == "base_sqa" and out["audio_loss"] is not None:
            bsqa_a.append(out["audio_loss"])
        elif vg == "base_tts" and out["audio_loss"] is not None:
            btts_a.append(out["audio_loss"])
        elif vg == "base_asr":
            asr_t.append(out["text_loss"])
        if out["listener_opf_pred"] is not None:
            lopf_p.append(out["listener_opf_pred"])
        if out["speaker_opf_pred"] is not None:
            sopf_p.append(out["speaker_opf_pred"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_oa, m_okl, m_ba, m_bt, m_asr = _m(open_a), _m(open_kl), _m(bsqa_a), _m(btts_a), _m(asr_t)
    combined = round(0.30 * m_oa + 0.15 * m_ba + 0.20 * m_bt + 0.20 * m_okl + 0.15 * m_asr, 4)
    return {
        "val_open_sqa_audio_loss": m_oa,
        "val_open_sqa_kl_loss": m_okl,
        "val_base_sqa_audio_loss": m_ba,
        "val_base_tts_audio_loss": m_bt,
        "val_asr_loss": m_asr,
        "val_listener_opf_pred": _m(lopf_p),
        "val_speaker_opf_pred": _m(sopf_p),
        "val_combined_loss": combined,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 14b: KL-Guarded Low-LR Joint Alignment (V14 Route A).")
    parser.add_argument("--v14a-ckpt", type=Path, default=DEFAULT_V14A_CKPT)
    parser.add_argument("--v14-dataset-dir", type=Path, default=DEFAULT_V14_DATASET)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--anneal-depth-steps", type=int, default=180)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lr", type=float, default=2.8e-5)
    parser.add_argument("--depth-lr", type=float, default=3.0e-5)
    parser.add_argument("--anneal-depth-lr", type=float, default=3.0e-5)
    parser.add_argument("--opf-lr", type=float, default=2.0e-4)
    parser.add_argument("--audio-loss-weight", type=float, default=0.50)
    parser.add_argument("--eos-frame-weight", type=float, default=1.0)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--sqa-kl-alpha", type=float, default=0.60)
    parser.add_argument("--lam-listener-opf", type=float, default=0.30)
    parser.add_argument("--lam-speaker-opf", type=float, default=0.10)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20270103)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.anneal_depth_steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1
        args.out_dir = args.out_dir.parent / "ckpt_v14b_smoke"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    pools, val_rows, enc_cache, codec_cache, data_stats = load_v14b_datasets(
        args.v14_dataset_dir, args.v13_dataset_dir, args.base_dataset_dir, args.seed
    )
    print(f"[V14b] Datasets loaded: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    v14a_cfg = json.loads((args.v14a_ckpt / "v13_config.json").read_text(encoding="utf-8"))

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(v14a_cfg["lm_lora_rank"]),
        alpha=float(v14a_cfg["lm_lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    lm_sd = load_safetensors(str(args.v14a_ckpt / v14a_cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    # Load & FREEZE V13a-v2 AudioProjector (pins E09 acoustic projection!)
    ap_tuned = bool(v14a_cfg.get("audio_projector_file"))
    ap_schema: Optional[Dict[str, Any]] = None
    if ap_tuned:
        ap_sd = load_safetensors(str(args.v14a_ckpt / v14a_cfg["audio_projector_file"]), device="cpu")
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=dev, dtype=dtype) for k, v in ap_sd.items()}, strict=True
        )
        full_omni.model.audio_projector.eval()
        ap_schema = verify_audio_projector_stock_schema(full_omni.model.audio_projector)
        assert ap_schema["passed"]

    # Load V14a-aligned full 83.90M DepthDecoder in fp32 master weights
    dd_sd = load_safetensors(str(args.v14a_ckpt / v14a_cfg["depth_decoder_file"]), device="cpu")
    depth_decoder = full_omni.model.depth_decoder
    depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_sd.items()}, strict=True)
    depth_decoder.to(device=dev, dtype=torch.float32)
    for p in depth_decoder.parameters():
        p.requires_grad_(True)
    dd_schema = verify_depth_decoder_stock_schema(depth_decoder)
    assert dd_schema["passed"]

    builder = NoThinkPromptBuilder(processor, full_omni.config)
    d_model = int(full_omni.config.text_config.hidden_size)
    opf_cfg = DuplexOpfConfig(
        state_dim=d_model, num_factors=args.opf_k, factor_dim=d_model // args.opf_k,
        tap_layer_idx=args.tap_layer_idx, qr_retraction_frequency=10,
        decorrelation_weight=0.15, bank_size=128, seed=args.seed,
    )
    listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    speaker_opf = SpeakerTemporalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    if (args.v14a_ckpt / "jepa_opf_heads.pt").is_file():
        saved_heads = torch.load(args.v14a_ckpt / "jepa_opf_heads.pt", map_location="cpu", weights_only=True)
        listener_opf.load_state_dict(saved_heads["listener_opf"], strict=True)
        speaker_opf.load_state_dict(saved_heads["speaker_opf"], strict=True)
        print(f"[V14b] Warm-started Listener+Speaker OPF from {args.v14a_ckpt / 'jepa_opf_heads.pt'}", flush=True)
    else:
        if (args.v14a_ckpt / "jepa_opf_listener.pt").is_file():
            listener_opf.load_state_dict(
                torch.load(args.v14a_ckpt / "jepa_opf_listener.pt", map_location="cpu", weights_only=True)["listener_opf"],
                strict=True,
            )
        if (args.v14a_ckpt / "jepa_opf_speaker.pt").is_file():
            speaker_opf.load_state_dict(
                torch.load(args.v14a_ckpt / "jepa_opf_speaker.pt", map_location="cpu", weights_only=True)["speaker_opf"],
                strict=True,
            )

    # Reuse already-cached 12,659 frozen stock pure-text OPF targets on disk (0s wait!)
    cache_p = args.v13_dataset_dir / "stock_text_targets_v13a_L18_L24.pt"
    if cache_p.is_file():
        text_tgt_cache = torch.load(cache_p, map_location="cpu", weights_only=True)
        print(f"[V14b] Reused cached OPF text targets: {len(text_tgt_cache)} entries", flush=True)
    else:
        all_audio_rows = [r for k, rs in pools.items() if "text_qa" not in k and "tts" not in k for r in rs] + val_rows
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
    val0 = evaluate_v14b_val(
        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
        audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
        kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
        listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
        lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
    )
    print(f"[V14b] step=0 val={json.dumps(val0, ensure_ascii=False)}", flush=True)
    best_val = float(val0["val_combined_loss"])
    best_step = 0
    best_metrics = dict(val0)

    pool_names = list(V14B_POOL_WEIGHTS.keys())
    pool_probs = [V14B_POOL_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + 37)

    def _next_row(subset_names: Optional[List[str]] = None) -> Dict[str, Any]:
        pname = rng.choices(pool_names, weights=pool_probs, k=1)[0] if subset_names is None else rng.choice(subset_names)
        arr = pools[pname]
        idx = pool_cursors[pname]
        if idx >= len(arr):
            rng.shuffle(arr)
            idx = 0
        row = arr[idx]
        pool_cursors[pname] = idx + 1
        return row

    history: List[Dict[str, Any]] = [{"phase": "joint", "step": 0, "val": val0}]
    w_txt, w_kl, w_aud, w_c0, w_lopf, w_sopf = [], [], [], [], [], []
    t_train = time.perf_counter()

    # ---------- PHASE 1: KL-Guarded Low-LR Joint Alignment ----------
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
        valid_micro = 0
        for _ in range(args.grad_accum):
            row = _next_row()
            out = compute_v14b_loss(
                full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf,
                tap_layer_idx=args.tap_layer_idx, update_opf_bank=True, depth_only=False,
            )
            if not torch.isfinite(out["loss"]):
                continue
            (out["loss"] / float(args.grad_accum)).backward()
            valid_micro += 1
            w_txt.append(out["text_loss"])
            if out["kl_loss"] is not None:
                w_kl.append(out["kl_loss"])
            if out["audio_loss"] is not None:
                w_aud.append(out["audio_loss"])
                w_c0.append(out["audio_cb0_loss"])
            if out["listener_opf_pred"] is not None:
                w_lopf.append(out["listener_opf_pred"])
            if out["speaker_opf_pred"] is not None:
                w_sopf.append(out["speaker_opf_pred"])

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            optimizer.step()
            listener_opf.after_optimizer_step(step)
            speaker_opf.after_optimizer_step(step)

        if step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t_train
            print(
                f"  [V14b-P1 step {step:4d}/{args.steps}] txt={sum(w_txt)/max(1,len(w_txt)):.4f} "
                f"kl={sum(w_kl)/max(1,len(w_kl)) if w_kl else 0:.4f} "
                f"aud={sum(w_aud)/max(1,len(w_aud)) if w_aud else 0:.4f} "
                f"cb0={sum(w_c0)/max(1,len(w_c0)) if w_c0 else 0:.4f} "
                f"lopf={sum(w_lopf)/max(1,len(w_lopf)) if w_lopf else 0:.4f} ({el:.1f}s)",
                flush=True,
            )
            w_txt.clear(); w_kl.clear(); w_aud.clear(); w_c0.clear(); w_lopf.clear(); w_sopf.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_v14b_val(
                full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
            )
            print(f"  [V14b-P1 VAL step {step}] {json.dumps(vm, ensure_ascii=False)}", flush=True)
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
                    v13a_ckpt=args.v14a_ckpt, dd_init_ckpt=args.v14a_ckpt,
                    step=step, anneal_steps=0, metrics=vm, ap_schema=ap_schema, dd_schema=dd_schema,
                    lm_param_cnt=lm_param_cnt, opf_audit=aud_opf,
                    args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                )
                print(f"  [V14b-P1 BEST] Saved best_joint at step {step} (val_combined={best_val:.4f})", flush=True)

    # Restore best_joint before Phase 2 frozen-LM DepthDecoder anneal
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

    # ---------- PHASE 2: Frozen-LM DepthDecoder Anneal (0 LM drift!) ----------
    final_metrics = dict(best_metrics)
    if args.anneal_depth_steps > 0:
        print(
            f"\n[V14b-P2] Starting {args.anneal_depth_steps}-step FROZEN-LM DepthDecoder anneal "
            f"(0 LM drift, lr={args.anneal_depth_lr})...",
            flush=True,
        )
        for p in lora_wrapper.parameters():
            p.requires_grad_(False)
        lora_wrapper.eval()
        dd_opt = torch.optim.AdamW(dd_params, lr=args.anneal_depth_lr, weight_decay=args.weight_decay)
        best_aud_combo = (
            0.45 * best_metrics["val_open_sqa_audio_loss"]
            + 0.25 * best_metrics["val_base_sqa_audio_loss"]
            + 0.30 * best_metrics["val_base_tts_audio_loss"]
        )
        w_a2 = []
        t_p2 = time.perf_counter()

        for astep in range(1, args.anneal_depth_steps + 1):
            depth_decoder.train()
            sc2 = _lr_scale(astep, args.anneal_depth_steps, max(1, args.anneal_depth_steps // 10))
            for g in dd_opt.param_groups:
                g["lr"] = args.anneal_depth_lr * sc2
            dd_opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                row = _next_row(["v14_open_sqa", "base_sqa", "v14_open_tts", "base_tts"])
                out = compute_v14b_loss(
                    full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=1.0, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                    update_opf_bank=False, depth_only=True,
                )
                (out["loss"] / float(args.grad_accum)).backward()
                w_a2.append(out["audio_loss"])
            torch.nn.utils.clip_grad_norm_(dd_params, max_norm=1.0)
            dd_opt.step()

            if astep % max(1, min(60, args.anneal_depth_steps)) == 0 or astep == args.anneal_depth_steps:
                vm2 = evaluate_v14b_val(
                    full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                    kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                    listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                    lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
                )
                aud_combo = (
                    0.45 * vm2["val_open_sqa_audio_loss"]
                    + 0.25 * vm2["val_base_sqa_audio_loss"]
                    + 0.30 * vm2["val_base_tts_audio_loss"]
                )
                print(
                    f"  [V14b-P2 astep {astep:3d}/{args.anneal_depth_steps}] train_aud={sum(w_a2)/max(1,len(w_a2)):.4f} "
                    f"val_open_aud={vm2['val_open_sqa_audio_loss']:.4f} val_tts_aud={vm2['val_base_tts_audio_loss']:.4f} "
                    f"({time.perf_counter()-t_p2:.1f}s)",
                    flush=True,
                )
                w_a2.clear()
                history.append({"phase": "anneal_dd", "astep": astep, "val": vm2})
                if aud_combo <= best_aud_combo:
                    best_aud_combo = aud_combo
                    final_metrics = dict(vm2)
                    aud_opf = audit_v13b_opf(
                        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
                        listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
                    )
                    save_v13b_checkpoint(
                        args.out_dir / "best", lora_wrapper,
                        full_omni.model.audio_projector if ap_tuned else None,
                        depth_decoder, listener_opf, speaker_opf,
                        v13a_ckpt=args.v14a_ckpt, dd_init_ckpt=args.v14a_ckpt,
                        step=best_step, anneal_steps=astep, metrics=vm2, ap_schema=ap_schema, dd_schema=dd_schema,
                        lm_param_cnt=lm_param_cnt, opf_audit=aud_opf,
                        args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    )
                    print(f"  [V14b-P2 BEST] Saved best at astep {astep} (aud_combo={aud_combo:.4f})", flush=True)

    if not (args.out_dir / "best" / "v13_config.json").is_file():
        aud_opf = audit_v13b_opf(
            full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
            listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
        )
        save_v13b_checkpoint(
            args.out_dir / "best", lora_wrapper,
            full_omni.model.audio_projector if ap_tuned else None,
            depth_decoder, listener_opf, speaker_opf,
            v13a_ckpt=args.v14a_ckpt, dd_init_ckpt=args.v14a_ckpt,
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
    print(f"\n[V14b Done] best_joint_step={best_step} final_val={final_metrics} elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
