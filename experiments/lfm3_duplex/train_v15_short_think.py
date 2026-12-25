#!/usr/bin/env python3
"""Stage 15 (`V15` Route B): 4-8 Token Ultra-Short Keyword `<think>` + `V14c` Voice Convergence Fixes.

Zero new Magpie TTS calls! 100% reuses the 8.06h zero-leakage open-domain `Calm_Woman` 12-codebook
corpus (`stage1b_v14_route_a` + `stage1b_scaled_v11`) + `devnas` 5,580 features + 241 disjoint real humans.

Warm-starts from `ckpt_v14b_final/best` (already at `val_open_sqa_audio=4.7166`, `E09=0.1875` zero Korean,
`7/7` Text QA) and applies:
  1. Ultra-short deterministic 4-8 token keyword `<think>...</think>` before `<|mixed_start|>` on
     all spoken QA & disjoint real-human bridge rows (mean ~6-7 tokens, max 8 tokens -> ~190-240 ms TTFA!).
  2. `V14c` voice convergence fixes: `eos_frame_weight=0.5` (eliminates `E02` premature 2.24s EOS),
     `base_sqa=15%` (restores `E01` multi-turn barge-in), `1,100` joint steps (`audio_loss_weight=0.80`)
     + `220` frozen-LM `DepthDecoder` anneal steps (`eos_frame_weight=0.5`, 0 LM drift).
  3. Full semantic & ASR guards: Frozen-Stock pure-text KL (`kl_temp=1.5`) on visible answer tokens
     after `</think><|mixed_start|>` AND on `text_qa` (`15%`), Listener (exact causal 14/16-slot) &
     Speaker `JEPA-Anything` OPF (0 runtime params), `speech_asr=21%`, and 100% FROZEN `AudioProjector`.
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
from safetensors.torch import load_file as load_safetensors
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
from train_stage1b_interleaved import MODEL_DIR
from train_stage1b_v11_b4a import verify_depth_decoder_stock_schema
from train_stage1b_v12_jepa import NoThinkPromptBuilder
from train_v13a_listener import verify_audio_projector_stock_schema
from train_v13a_v2_distill import kl_distill_logits
from train_v13b_voice import save_v13b_checkpoint
from train_v14b_kl_joint import DEFAULT_BASE_DATASET, DEFAULT_V13_DATASET, DEFAULT_V14_DATASET, load_v14b_datasets
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype
from v15_short_think_keywords import extract_short_think_keywords, summarize_token_lengths

DEFAULT_WARM_START = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "ckpt_v14b_final" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15_short_think" / "ckpt_v15"

# Exact causal 14-slot index mask matching `enable_thinking=True` (6 suffix tokens ending at `<think>`)
# inside the cached 16-slot `enable_thinking=False` tensor `[pool, s0..s6] x {L18, L24}`!
CAUSAL_14_IDX = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]

V15_POOL_WEIGHTS: Dict[str, float] = {
    "v14_open_sqa": 0.28,
    "base_sqa": 0.15,              # boosted 10% -> 15% to restore E01 multi-turn barge-in!
    "v14_open_tts": 0.09,
    "base_tts": 0.08,
    "asr_base_minimax": 0.09,      # 21% total balanced speech_asr
    "asr_mm": 0.07,
    "asr_human": 0.05,
    "text_qa_open": 0.09,          # 15% total pure-text QA
    "text_qa_base": 0.06,
    "human_short_think_bridge": 0.04,
}


class ShortThinkPromptBuilder(NoThinkPromptBuilder):
    """Builds 4-8 token keyword `<think>kw</think><|mixed_start|>...` sequences for V15."""

    def __init__(self, processor: Any, config: Any) -> None:
        super().__init__(processor, config)
        vocab = self.tokenizer.get_vocab()
        self.think_end_id = int(vocab["</think>"])

    def build_v15_example(
        self,
        row: Dict[str, Any],
        n_audio_in: int = 0,
        asst_frames: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], List[int], Optional[int], int, bool, int, Optional[torch.Tensor]]:
        """Return `(input_ids, labels, audio_in_start, prompt_end, is_think_prompt, think_prefix_len, audio_out_codes)`."""
        task = str(row["task"])
        sys_prompt = str(row["system_prompt"])

        if task == "speech_qa_short_think":
            assert asst_frames is not None
            pre_ids, post_ids = self._get_audio_shell(sys_prompt, enable_thinking=True)
            prompt_ids = pre_ids + [self.audio_token_id] * n_audio_in + post_ids
            kw_ids = list(row["short_think_ids"])
            think_ids = kw_ids + [self.think_end_id]
            tail_ids, tail_labels, codes_t = self.build_interleaved_tail(str(row["assistant_text"]), asst_frames)
            input_ids = prompt_ids + think_ids + tail_ids
            labels = [-100] * len(prompt_ids) + think_ids + tail_labels
            return input_ids, labels, len(pre_ids), len(prompt_ids), True, len(think_ids), codes_t

        if task == "human_short_think_bridge":
            pre_ids, post_ids = self._get_audio_shell(sys_prompt, enable_thinking=True)
            prompt_ids = pre_ids + [self.audio_token_id] * n_audio_in + post_ids
            kw_ids = list(row["short_think_ids"])
            target_ids = kw_ids + [self.think_end_id, self.mixed_start_token_id]
            return (
                prompt_ids + target_ids,
                [-100] * len(prompt_ids) + target_ids,
                len(pre_ids),
                len(prompt_ids),
                True,
                len(kw_ids) + 1,
                None,
            )

        # Clean No-Think format for zh_tts_interleaved, text_qa, and speech_asr
        ids, labs, a_start, p_end, codes_t = self.build_nothink_example(
            row, n_audio_in=n_audio_in, asst_frames=asst_frames
        )
        return ids, labs, a_start, p_end, False, 0, codes_t


def prepare_v15_datasets(
    v14_dataset_dir: Path,
    v13_dataset_dir: Path,
    base_dataset_dir: Path,
    tokenizer: Any,
    seed: int,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, Any]],
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    Dict[str, Any],
]:
    raw_pools, raw_val, enc_cache, codec_cache, base_stats = load_v14b_datasets(
        v14_dataset_dir, v13_dataset_dir, base_dataset_dir, seed
    )

    pools: Dict[str, List[Dict[str, Any]]] = {}
    think_len_stats: Dict[str, Any] = {}

    for k, rows in raw_pools.items():
        if k in ("v14_open_sqa", "base_sqa"):
            new_rows, lens = [], []
            for r in rows:
                nr = dict(r)
                nr["task"] = "speech_qa_short_think"
                kw_txt, kw_ids = extract_short_think_keywords(str(nr["user_text"]), tokenizer, min_tokens=4, max_tokens=8)
                nr["short_think_text"] = kw_txt
                nr["short_think_ids"] = kw_ids
                lens.append(len(kw_ids))
                new_rows.append(nr)
            pools[k] = new_rows
            think_len_stats[k] = summarize_token_lengths(lens)
        elif k == "human_nothink_mixed_bridge":
            new_rows, lens = [], []
            for r in rows:
                nr = dict(r)
                nr["task"] = "human_short_think_bridge"
                kw_txt, kw_ids = extract_short_think_keywords(str(nr["user_text"]), tokenizer, min_tokens=4, max_tokens=8)
                nr["short_think_text"] = kw_txt
                nr["short_think_ids"] = kw_ids
                lens.append(len(kw_ids))
                new_rows.append(nr)
            pools["human_short_think_bridge"] = new_rows
            think_len_stats["human_short_think_bridge"] = summarize_token_lengths(lens)
        else:
            pools[k] = rows

    val_rows: List[Dict[str, Any]] = []
    val_lens: List[int] = []
    for r in raw_val:
        nr = dict(r)
        if nr["task"] == "speech_qa_nothink":
            nr["task"] = "speech_qa_short_think"
            kw_txt, kw_ids = extract_short_think_keywords(str(nr["user_text"]), tokenizer, min_tokens=4, max_tokens=8)
            nr["short_think_text"] = kw_txt
            nr["short_think_ids"] = kw_ids
            val_lens.append(len(kw_ids))
        val_rows.append(nr)
    think_len_stats["val_sqa"] = summarize_token_lengths(val_lens)

    all_train_lens = [
        len(r["short_think_ids"])
        for k in ("v14_open_sqa", "base_sqa", "human_short_think_bridge")
        for r in pools[k]
    ]
    think_len_stats["all_train_short_think"] = summarize_token_lengths(all_train_lens)

    stats = {
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "val_total": len(val_rows),
        "sampling_weights": V15_POOL_WEIGHTS,
        "short_think_token_stats": think_len_stats,
    }
    return pools, val_rows, enc_cache, codec_cache, stats


def compute_v15_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: ShortThinkPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float = 0.80,
    eos_frame_weight: float = 0.50,
    cb0_weight: float = 1.5,
    kl_temp: float = 1.5,
    sqa_kl_alpha: float = 0.55,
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
    (
        input_ids_list,
        labels_list,
        audio_in_start,
        prompt_end,
        is_think_prompt,
        think_prefix_len,
        audio_out_codes,
    ) = builder.build_v15_example(row, n_audio_in=n_audio_in, asst_frames=asst_frames)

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
    think_loss_val: Optional[float] = None
    kl_loss_val: Optional[float] = None
    total_loss: Optional[torch.Tensor] = None

    if not depth_only:
        shift_labels = labels_t[:, 1:]
        valid_mask = shift_labels[0] != -100
        sup_hidden = hidden[0, :-1][valid_mask]
        sup_targets = shift_labels[0][valid_mask]
        s_logits = full_omni.lm_head(sup_hidden).float()
        ce_loss = F.cross_entropy(s_logits, sup_targets)

        if task == "speech_qa_short_think" and sqa_kl_alpha > 0.0:
            # In `sup_targets`:
            #   [0 .. think_prefix_len - 1]  = 4-8 keyword tokens + </think>
            #   [think_prefix_len]           = <|mixed_start|>
            #   [think_prefix_len + 1 .. +n] = visible Chinese answer tokens
            think_ce = F.cross_entropy(s_logits[:think_prefix_len], sup_targets[:think_prefix_len])
            think_loss_val = float(think_ce.detach().item())
            ans_start = think_prefix_len + 1
            ans_tok_ids = builder.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False)
            n_ans = len(ans_tok_ids)
            if n_ans > 0 and sup_targets.shape[0] >= (ans_start + n_ans):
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
                kl_ans = kl_distill_logits(s_logits[ans_start : ans_start + n_ans], t_logits, temperature=kl_temp)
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
            tgt_full = text_tgt_cache[key].to(device=device, dtype=torch.float32)
            if is_think_prompt:
                # 6 exact suffix tokens ending at `<think>` -> matches causal 14-slot slice of cached 16-slot tensor!
                ctx_14, _ = extract_listener_16_states(
                    h_tap, hidden, audio_in_start, audio_in_start + n_audio_in, prompt_end, n_suffix_slots=6
                )
                slot_ids_14 = torch.tensor(CAUSAL_14_IDX, device=device, dtype=torch.long)
                tgt_14 = tgt_full[CAUSAL_14_IDX]
                l_out = listener_opf.compute_loss(ctx_14, tgt_14, slot_ids_14, update_bank=update_opf_bank)
            else:
                ctx_16, slot_ids_16 = extract_listener_16_states(
                    h_tap, hidden, audio_in_start, audio_in_start + n_audio_in, prompt_end, n_suffix_slots=7
                )
                l_out = listener_opf.compute_loss(ctx_16, tgt_full, slot_ids_16, update_bank=update_opf_bank)
            total_loss = total_loss + float(lam_listener_opf) * l_out["total"]
            lst_opf_pred_val = float(l_out["prediction"].detach().item())

    assert total_loss is not None
    return {
        "loss": total_loss,
        "text_loss": text_loss_val,
        "think_loss": think_loss_val,
        "kl_loss": kl_loss_val,
        "audio_loss": audio_loss_val,
        "audio_cb0_loss": cb0_val,
        "listener_opf_pred": lst_opf_pred_val,
        "speaker_opf_pred": spk_opf_pred_val,
    }


@torch.no_grad()
def evaluate_v15_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: ShortThinkPromptBuilder,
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
    open_a, open_kl, open_thk, bsqa_a, btts_a, asr_t, lopf_p, sopf_p = [], [], [], [], [], [], [], []
    for row in val_rows:
        out = compute_v15_loss(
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
            if out["think_loss"] is not None:
                open_thk.append(out["think_loss"])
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

    m_oa, m_okl, m_thk, m_ba, m_bt, m_asr = _m(open_a), _m(open_kl), _m(open_thk), _m(bsqa_a), _m(btts_a), _m(asr_t)
    combined = round(0.28 * m_oa + 0.14 * m_ba + 0.18 * m_bt + 0.18 * m_okl + 0.10 * m_thk + 0.12 * m_asr, 4)
    return {
        "val_open_sqa_audio_loss": m_oa,
        "val_open_sqa_kl_loss": m_okl,
        "val_short_think_ce_loss": m_thk,
        "val_base_sqa_audio_loss": m_ba,
        "val_base_tts_audio_loss": m_bt,
        "val_asr_loss": m_asr,
        "val_listener_opf_pred": _m(lopf_p),
        "val_speaker_opf_pred": _m(sopf_p),
        "val_combined_loss": combined,
    }


@torch.no_grad()
def audit_v15_opf(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: ShortThinkPromptBuilder,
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
    lst_all, lst_sum, spk_states = [], [], []

    for row in val_rows:
        n_audio_in = 0
        enc_768 = None
        if row.get("clip_id"):
            enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
            n_audio_in = int(enc_768.shape[0])
        asst_frames = codec_cache[str(row["asst_codec_id"])] if row.get("asst_codec_id") else None
        input_ids_list, _, audio_in_start, prompt_end, is_think_p, _, audio_out_codes = builder.build_v15_example(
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
            nsuf = 6 if is_think_p else 7
            ctx, _ = extract_listener_16_states(
                h_tap, hidden, audio_in_start, audio_in_start + n_audio_in, prompt_end, n_suffix_slots=nsuf
            )
            lst_all.append(ctx.float().cpu())
            n_half = nsuf + 1
            lst_sum.append(ctx[[0, n_half - 1, n_half, 2 * n_half - 1]].float().cpu())
        if out_pos is not None and int(out_pos.numel()) > 0:
            spk_states.append(hidden[0, out_pos - 1].float().cpu())

    res: Dict[str, Any] = {}
    if lst_all:
        res["listener_opf_all_slots"] = listener_opf.audit(torch.cat(lst_all, dim=0).to(device))
        res["listener_opf_summary4"] = listener_opf.audit(torch.cat(lst_sum, dim=0).to(device))
    if spk_states:
        all_spk = torch.cat(spk_states, dim=0)
        if all_spk.shape[0] > 1024:
            idx = torch.linspace(0, all_spk.shape[0] - 1, steps=1024).long()
            all_spk = all_spk[idx]
        res["speaker_opf"] = speaker_opf.audit(all_spk.to(device))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 15 (V15 Route B): 4-8 Token Short-Think + V14c Voice Fixes.")
    parser.add_argument("--warm-start", type=Path, default=DEFAULT_WARM_START)
    parser.add_argument("--v14-dataset-dir", type=Path, default=DEFAULT_V14_DATASET)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--anneal-depth-steps", type=int, default=220)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lr", type=float, default=3.5e-5)
    parser.add_argument("--depth-lr", type=float, default=3.5e-5)
    parser.add_argument("--anneal-depth-lr", type=float, default=3.0e-5)
    parser.add_argument("--opf-lr", type=float, default=1.5e-4)
    parser.add_argument("--audio-loss-weight", type=float, default=0.80)
    parser.add_argument("--eos-frame-weight", type=float, default=0.50)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--sqa-kl-alpha", type=float, default=0.55)
    parser.add_argument("--lam-listener-opf", type=float, default=0.30)
    parser.add_argument("--lam-speaker-opf", type=float, default=0.10)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=220)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20270115)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.anneal_depth_steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1
        args.out_dir = args.out_dir.parent / "ckpt_v15_smoke"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    ws_cfg = json.loads((args.warm_start / "v13_config.json").read_text(encoding="utf-8"))
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    builder = ShortThinkPromptBuilder(processor, full_omni.config)
    pools, val_rows, enc_cache, codec_cache, data_stats = prepare_v15_datasets(
        args.v14_dataset_dir, args.v13_dataset_dir, args.base_dataset_dir, processor.tokenizer, args.seed
    )
    print(f"[V15] Datasets & short-think stats: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    # Load V14b LM LoRA
    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(ws_cfg["lm_lora_rank"]),
        alpha=float(ws_cfg["lm_lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )
    lm_sd = load_safetensors(str(args.warm_start / ws_cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

    # Load & FREEZE V13a-v2 AudioProjector (pins E09 <= 0.1875 zero Korean!)
    ap_tuned = bool(ws_cfg.get("audio_projector_file"))
    ap_schema: Optional[Dict[str, Any]] = None
    if ap_tuned:
        ap_sd = load_safetensors(str(args.warm_start / ws_cfg["audio_projector_file"]), device="cpu")
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=dev, dtype=dtype) for k, v in ap_sd.items()}, strict=True
        )
        full_omni.model.audio_projector.eval()
        ap_schema = verify_audio_projector_stock_schema(full_omni.model.audio_projector)
        assert ap_schema["passed"]

    # Load V14b full 83.90M DepthDecoder in fp32 master weights
    dd_sd = load_safetensors(str(args.warm_start / ws_cfg["depth_decoder_file"]), device="cpu")
    depth_decoder = full_omni.model.depth_decoder
    depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_sd.items()}, strict=True)
    depth_decoder.to(device=dev, dtype=torch.float32)
    for p in depth_decoder.parameters():
        p.requires_grad_(True)
    dd_schema = verify_depth_decoder_stock_schema(depth_decoder)
    assert dd_schema["passed"]

    # Warm-start Listener + Speaker OPF from V14b
    d_model = int(full_omni.config.text_config.hidden_size)
    opf_cfg = DuplexOpfConfig(
        state_dim=d_model, num_factors=args.opf_k, factor_dim=d_model // args.opf_k,
        tap_layer_idx=args.tap_layer_idx, qr_retraction_frequency=10,
        decorrelation_weight=0.15, bank_size=128, seed=args.seed,
    )
    listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    speaker_opf = SpeakerTemporalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    if (args.warm_start / "jepa_opf_heads.pt").is_file():
        sh = torch.load(args.warm_start / "jepa_opf_heads.pt", map_location="cpu", weights_only=True)
        listener_opf.load_state_dict(sh["listener_opf"], strict=True)
        speaker_opf.load_state_dict(sh["speaker_opf"], strict=True)
        print(f"[V15] Warm-started Listener+Speaker OPF from {args.warm_start / 'jepa_opf_heads.pt'}", flush=True)

    text_tgt_cache = torch.load(
        args.v13_dataset_dir / "stock_text_targets_v13a_L18_L24.pt", map_location="cpu", weights_only=True
    )
    print(f"[V15] Reused cached OPF text targets: {len(text_tgt_cache)} entries (causal 14/16-slot)", flush=True)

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
    val0 = evaluate_v15_val(
        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
        audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
        kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
        listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
        lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
    )
    print(f"[V15] step=0 val={json.dumps(val0, ensure_ascii=False)}", flush=True)
    best_val = float(val0["val_combined_loss"])
    best_step = 0
    best_metrics = dict(val0)

    pool_names = list(V15_POOL_WEIGHTS.keys())
    pool_probs = [V15_POOL_WEIGHTS[k] for k in pool_names]
    pool_cursors = {k: 0 for k in pool_names}
    rng = random.Random(args.seed + 41)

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

    def _save_v15(sub_dir: Path, step_i: int, ann_i: int, vm: Dict[str, Any], opf_aud: Dict[str, Any]) -> None:
        save_v13b_checkpoint(
            sub_dir, lora_wrapper,
            full_omni.model.audio_projector if ap_tuned else None,
            depth_decoder, listener_opf, speaker_opf,
            v13a_ckpt=args.warm_start, dd_init_ckpt=args.warm_start,
            step=step_i, anneal_steps=ann_i, metrics=vm, ap_schema=ap_schema, dd_schema=dd_schema,
            lm_param_cnt=lm_param_cnt, opf_audit=opf_aud,
            args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )
        # Stamp V15 short-think metadata cleanly into v13_config.json
        cfg_p = sub_dir / "v13_config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["arm"] = "v15_short_think_voice"
        cfg["think_bridge"] = True
        cfg["short_think_mode"] = True
        cfg["short_think_token_stats"] = data_stats["short_think_token_stats"]
        cfg_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    history: List[Dict[str, Any]] = [{"phase": "joint", "step": 0, "val": val0}]
    w_txt, w_thk, w_kl, w_aud, w_c0, w_lopf = [], [], [], [], [], []
    t_train = time.perf_counter()

    # ---------- PHASE 1: Short-Think + V14c Joint Convergence ----------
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
            out = compute_v15_loss(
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
            if out["think_loss"] is not None:
                w_thk.append(out["think_loss"])
            if out["kl_loss"] is not None:
                w_kl.append(out["kl_loss"])
            if out["audio_loss"] is not None:
                w_aud.append(out["audio_loss"])
                w_c0.append(out["audio_cb0_loss"])
            if out["listener_opf_pred"] is not None:
                w_lopf.append(out["listener_opf_pred"])

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            optimizer.step()
            listener_opf.after_optimizer_step(step)
            speaker_opf.after_optimizer_step(step)

        if step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t_train
            print(
                f"  [V15-P1 step {step:4d}/{args.steps}] txt={sum(w_txt)/max(1,len(w_txt)):.4f} "
                f"thk={sum(w_thk)/max(1,len(w_thk)) if w_thk else 0:.4f} "
                f"kl={sum(w_kl)/max(1,len(w_kl)) if w_kl else 0:.4f} "
                f"aud={sum(w_aud)/max(1,len(w_aud)) if w_aud else 0:.4f} "
                f"cb0={sum(w_c0)/max(1,len(w_c0)) if w_c0 else 0:.4f} "
                f"lopf={sum(w_lopf)/max(1,len(w_lopf)) if w_lopf else 0:.4f} ({el:.1f}s)",
                flush=True,
            )
            w_txt.clear(); w_thk.clear(); w_kl.clear(); w_aud.clear(); w_c0.clear(); w_lopf.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_v15_val(
                full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
            )
            print(f"  [V15-P1 VAL step {step}] {json.dumps(vm, ensure_ascii=False)}", flush=True)
            history.append({"phase": "joint", "step": step, "val": vm})
            if float(vm["val_combined_loss"]) < best_val:
                best_val = float(vm["val_combined_loss"])
                best_step = step
                best_metrics = dict(vm)
                aud_opf = audit_v15_opf(
                    full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
                    listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
                )
                _save_v15(args.out_dir / "best_joint", step, 0, vm, aud_opf)
                print(f"  [V15-P1 BEST] Saved best_joint at step {step} (val_combined={best_val:.4f})", flush=True)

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
            f"\n[V15-P2] Starting {args.anneal_depth_steps}-step FROZEN-LM DepthDecoder anneal "
            f"(eos_frame_weight={args.eos_frame_weight}, lr={args.anneal_depth_lr})...",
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
                out = compute_v15_loss(
                    full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                    audio_loss_weight=1.0, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
                    update_opf_bank=False, depth_only=True,
                )
                (out["loss"] / float(args.grad_accum)).backward()
                w_a2.append(out["audio_loss"])
            torch.nn.utils.clip_grad_norm_(dd_params, max_norm=1.0)
            dd_opt.step()

            if astep % max(1, min(55, args.anneal_depth_steps)) == 0 or astep == args.anneal_depth_steps:
                vm2 = evaluate_v15_val(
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
                    f"  [V15-P2 astep {astep:3d}/{args.anneal_depth_steps}] train_aud={sum(w_a2)/max(1,len(w_a2)):.4f} "
                    f"val_open_aud={vm2['val_open_sqa_audio_loss']:.4f} val_tts_aud={vm2['val_base_tts_audio_loss']:.4f} "
                    f"({time.perf_counter()-t_p2:.1f}s)",
                    flush=True,
                )
                w_a2.clear()
                history.append({"phase": "anneal_dd", "astep": astep, "val": vm2})
                if aud_combo <= best_aud_combo:
                    best_aud_combo = aud_combo
                    final_metrics = dict(vm2)
                    aud_opf = audit_v15_opf(
                        full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
                        listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
                    )
                    _save_v15(args.out_dir / "best", best_step, astep, vm2, aud_opf)
                    print(f"  [V15-P2 BEST] Saved best at astep {astep} (aud_combo={aud_combo:.4f})", flush=True)

    if not (args.out_dir / "best" / "v13_config.json").is_file():
        aud_opf = audit_v15_opf(
            full_omni, lora_wrapper, builder, val_eval_rows, enc_cache, codec_cache,
            listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
        )
        _save_v15(args.out_dir / "best", best_step, 0, best_metrics, aud_opf)

    summary = {
        "best_joint_step": best_step,
        "best_joint_val": best_metrics,
        "final_best_val": final_metrics,
        "data_stats": data_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[V15 Done] best_joint_step={best_step} final_val={final_metrics} elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
