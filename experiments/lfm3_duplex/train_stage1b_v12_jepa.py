#!/usr/bin/env python3
"""Stage-1b V12 controlled ablation: `V12-A` (No-Think) vs `V12-B` (No-Think + JEPA-Anything OPF).

Warm-starts identically from `V11-B4b/best` (LM LoRA rank=32/alpha=64 = 32.21M params + full
`DepthDecoder` 64 tensors = 83.90M params in fp32) over the exact same zero-leakage dataset
(cached 3.12h single-speaker `Calm_Woman` + lightweight `devnas` listening pack from
`minimind/omni/sft_a2a.parquet` and disjoint `smoothconv` 48kHz->16kHz real-human slices):

  - `V12-A` (`--arm v12_a_nothink`):
      Drops `<think>...</think>` completely (`enable_thinking=False`); continuous 160 ms audio
      goes directly into `<|mixed_start|>[6 text][12 audio_out]...<|im_end|>`.
  - `V12-B` (`--arm v12_b_nothink_opf --use-jepa-opf`):
      Identical data stream, seed, steps, LR, and base losses, plus training-only JEPA-Anything OPF
      (arXiv:2609.20800):
        1. `ListenerCrossModalOPFHead` (`K=8, r=256, d=2048`): aligns continuous 160 ms speech
           states at `L18` + `L24` (mean-pooled user span + exact 7-token turn-boundary suffix)
           to precomputed frozen stock pure-text `sg(h_text)` states.
        2. `SpeakerTemporalOPFHead` (`K=8, r=256, d=2048`): predicts future `Δ ∈ {1, 2, 4}`
           `<|audio_out|>` LM conditioning latents feeding `DepthDecoder`.

At export time, OPF heads are saved separately (`jepa_opf_heads.pt`) for audit only and omitted
from the runtime weights (`lm_adapter.safetensors` + `depth_decoder.safetensors`), preserving 1:1
static merge compatibility with stock `model.safetensors` and zero Rust crate changes.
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
from train_stage1b_interleaved import InterleavedPromptBuilder, MODEL_DIR, _sha256_file
from train_stage1b_v11_b4a import verify_depth_decoder_stock_schema
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_DEVNAS_PACK = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_jepa_devnas_v12" / "devnas_pack"
DEFAULT_WARM_START = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4" / "ckpt_v11_b4b" / "best"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_jepa_devnas_v12"

TASK_SAMPLING_WEIGHTS: Dict[str, float] = {
    "speech_qa_nothink": 0.36,
    "zh_tts_interleaved": 0.24,
    "speech_asr": 0.20,
    "text_qa": 0.15,
    "human_nothink_mixed_bridge": 0.05,
}


class NoThinkPromptBuilder(InterleavedPromptBuilder):
    """Exact No-Think (`enable_thinking=False`) prompt builder with prefix/suffix index tracking."""

    def __init__(self, processor: Any, config: Any) -> None:
        super().__init__(processor, config)
        self._text_prefix_len_cache: Dict[str, int] = {}

    def get_text_prefix_len(self, system_prompt: str) -> int:
        if system_prompt not in self._text_prefix_len_cache:
            empty_ids = self._get_text_prompt_ids(system_prompt, "", enable_thinking=False)
            # Last 7 tokens are [<|im_end|>, \n, <|im_start|>, assistant, \n, <think>, </think>]
            self._text_prefix_len_cache[system_prompt] = len(empty_ids) - 7
        return self._text_prefix_len_cache[system_prompt]

    def build_nothink_example(
        self,
        row: Dict[str, Any],
        n_audio_in: int = 0,
        asst_frames: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], List[int], Optional[int], int, Optional[torch.Tensor]]:
        """Return `(input_ids, labels, audio_in_start, prompt_end_len, audio_out_codes)`."""
        task = str(row["task"])
        sys_prompt = str(row["system_prompt"])

        if task == "speech_qa_nothink":
            assert asst_frames is not None
            pre_ids, post_ids = self._get_audio_shell(sys_prompt, enable_thinking=False)
            prompt_ids = pre_ids + [self.audio_token_id] * n_audio_in + post_ids
            tail_ids, tail_labels, codes_t = self.build_interleaved_tail(str(row["assistant_text"]), asst_frames)
            input_ids = prompt_ids + tail_ids
            labels = [-100] * len(prompt_ids) + tail_labels
            return input_ids, labels, len(pre_ids), len(prompt_ids), codes_t

        if task == "human_nothink_mixed_bridge":
            pre_ids, post_ids = self._get_audio_shell(sys_prompt, enable_thinking=False)
            prompt_ids = pre_ids + [self.audio_token_id] * n_audio_in + post_ids
            target_ids = [self.mixed_start_token_id]
            return prompt_ids + target_ids, [-100] * len(prompt_ids) + target_ids, len(pre_ids), len(prompt_ids), None

        if task == "zh_tts_interleaved":
            assert asst_frames is not None
            prompt_ids = self._get_text_prompt_ids(sys_prompt, str(row["user_text"]), enable_thinking=False)
            tail_ids, tail_labels, codes_t = self.build_interleaved_tail(str(row["assistant_text"]), asst_frames)
            return prompt_ids + tail_ids, [-100] * len(prompt_ids) + tail_labels, None, len(prompt_ids), codes_t

        if task == "text_qa":
            prompt_ids = self._get_text_prompt_ids(sys_prompt, str(row["user_text"]), enable_thinking=False)
            ans_ids = self.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False) + [self.im_end_id]
            return prompt_ids + ans_ids, [-100] * len(prompt_ids) + ans_ids, None, len(prompt_ids), None

        if task == "speech_asr":
            pre_ids, post_ids = self._get_audio_shell(sys_prompt, enable_thinking=False)
            prompt_ids = pre_ids + [self.audio_token_id] * n_audio_in + post_ids
            ans_ids = self.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False) + [self.im_end_id]
            return prompt_ids + ans_ids, [-100] * len(prompt_ids) + ans_ids, len(pre_ids), len(prompt_ids), None

        raise ValueError(f"Unsupported task: {task!r}")


def load_unified_v12_data(
    base_dataset_dir: Path,
    devnas_pack_dir: Optional[Path],
    seed: int,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]], Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Merge cached 3.12h single-speaker dataset + optional devnas listening pack (strictly identical for A/B)."""
    base_train = [
        json.loads(l) for l in (base_dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    base_val = [
        json.loads(l) for l in (base_dataset_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    enc_cache: Dict[str, torch.Tensor] = torch.load(
        base_dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True
    )
    codec_cache: Dict[str, torch.Tensor] = torch.load(
        base_dataset_dir / "asst_codec_cache.pt", map_location="cpu", weights_only=True
    )

    by_task: Dict[str, List[Dict[str, Any]]] = {k: [] for k in TASK_SAMPLING_WEIGHTS}
    human_pool: List[Dict[str, Any]] = []

    for r in base_train:
        row = dict(r)
        if row["task"] == "speech_qa_interleaved":
            row["task"] = "speech_qa_nothink"
        by_task[row["task"]].append(row)
        if row.get("source") == "human_duplex_corpus_asr":
            human_pool.append(row)

    val_rows: List[Dict[str, Any]] = []
    for r in base_val:
        row = dict(r)
        if row["task"] == "speech_qa_interleaved":
            row["task"] = "speech_qa_nothink"
        val_rows.append(row)

    devnas_stats = {"enabled": False, "minimind_rows": 0, "smoothconv_rows": 0}
    if devnas_pack_dir is not None and (devnas_pack_dir / "devnas_listening_rows.jsonl").is_file():
        dn_enc: Dict[str, torch.Tensor] = torch.load(
            devnas_pack_dir / "devnas_stream_enc_cache.pt", map_location="cpu", weights_only=True
        )
        enc_cache.update(dn_enc)
        dn_rows = [
            json.loads(l)
            for l in (devnas_pack_dir / "devnas_listening_rows.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        mm_cnt, sc_cnt = 0, 0
        for dr in dn_rows:
            src = dr["source"]
            if src == "devnas_minimind_a2a_zh":
                mm_cnt += 1
                # 1) Add user MP3 + exact transcript to speech_asr (+ Cross-Modal OPF in V12-B!)
                by_task["speech_asr"].append({
                    "id": f"dn_asr_{dr['clip_id']}",
                    "task": "speech_asr",
                    "clip_id": dr["clip_id"],
                    "wav_path": dr["wav_path"],
                    "voice": dr["voice"],
                    "source": src,
                    "user_text": dr["user_text"],
                    "assistant_text": dr["user_text"],
                    "dur_s": dr["dur_s"],
                    "system_prompt": ASR_SYSTEM_PROMPT,
                    "asst_codec_id": None,
                })
                # 2) Add clean general Chinese Q&A pair to text_qa replay (prevents lexical wear)
                by_task["text_qa"].append({
                    "id": f"dn_tqa_{dr['clip_id']}",
                    "task": "text_qa",
                    "clip_id": None,
                    "wav_path": None,
                    "voice": "text_only",
                    "source": src,
                    "user_text": dr["user_text"],
                    "assistant_text": dr["assistant_text"],
                    "dur_s": 0.0,
                    "system_prompt": QA_SYSTEM_PROMPT,
                    "asst_codec_id": None,
                })
            elif src == "devnas_smoothconv_human_zh":
                sc_cnt += 1
                asr_row = {
                    "id": f"dn_sc_asr_{dr['clip_id']}",
                    "task": "speech_asr",
                    "clip_id": dr["clip_id"],
                    "wav_path": dr["wav_path"],
                    "voice": dr["voice"],
                    "source": src,
                    "user_text": dr["user_text"],
                    "assistant_text": dr["user_text"],
                    "dur_s": dr["dur_s"],
                    "system_prompt": ASR_SYSTEM_PROMPT,
                    "asst_codec_id": None,
                }
                by_task["speech_asr"].append(asr_row)
                human_pool.append(asr_row)
        devnas_stats = {"enabled": True, "minimind_rows": mm_cnt, "smoothconv_rows": sc_cnt}

    # Build disjoint real-human No-Think `<|mixed_start|>` bridge rows (both duplex-corpus & devnas SmoothConv)
    for hr in human_pool:
        by_task["human_nothink_mixed_bridge"].append({
            "id": f"v12_hbridge_{hr['clip_id']}",
            "task": "human_nothink_mixed_bridge",
            "clip_id": hr["clip_id"],
            "wav_path": hr["wav_path"],
            "voice": hr["voice"],
            "source": f"{hr['source']}_nothink_bridge",
            "user_text": hr["user_text"],
            "assistant_text": "",
            "dur_s": hr["dur_s"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": None,
        })

    rng = random.Random(seed)
    for k in by_task:
        rng.shuffle(by_task[k])

    stats = {
        "train_counts_by_task": {k: len(v) for k, v in by_task.items()},
        "val_total": len(val_rows),
        "devnas_pack": devnas_stats,
        "sampling_weights": TASK_SAMPLING_WEIGHTS,
    }
    return by_task, val_rows, enc_cache, codec_cache, stats


@torch.no_grad()
def precompute_stock_text_targets(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    rows: Sequence[Dict[str, Any]],
    tap_layer_idx: int,
    device: str,
    dtype: torch.dtype,
) -> Dict[Tuple[str, str], torch.Tensor]:
    """Precompute frozen STOCK `LFM3-Omni-2B` pure-text 16-vector targets `(L18 + L24)` on CPU."""
    unique_pairs: List[Tuple[str, str]] = []
    seen = set()
    for r in rows:
        if r.get("clip_id") and r.get("user_text"):
            key = (str(r["system_prompt"]), str(r["user_text"]))
            if key not in seen:
                seen.add(key)
                unique_pairs.append(key)

    print(
        f"[OPF Precompute] Computing frozen stock text targets (L{tap_layer_idx+1}+L24, 16 slots) "
        f"for {len(unique_pairs)} unique speech-text pairs...",
        flush=True,
    )
    t0 = time.perf_counter()
    lora_wrapper._set_lora_enabled(False)
    lora_wrapper.eval()
    embed_layer = full_omni.language_model.embed_tokens
    cache: Dict[Tuple[str, str], torch.Tensor] = {}

    for i, (sys_prompt, user_text) in enumerate(unique_pairs):
        txt_ids = builder._get_text_prompt_ids(sys_prompt, user_text, enable_thinking=False)
        pre_len = builder.get_text_prefix_len(sys_prompt)
        prompt_end = len(txt_ids)
        content_end = max(pre_len + 1, prompt_end - 7)
        ids_t = torch.tensor([txt_ids], dtype=torch.long, device=device)
        embeds = embed_layer(ids_t)
        attn_mask = torch.ones((1, prompt_end), dtype=torch.long, device=device)
        h_tap, h_fin = forward_hidden_with_tap(
            lora_wrapper, inputs_embeds=embeds, attention_mask=attn_mask, tap_layer_idx=tap_layer_idx
        )
        states_16, _ = extract_listener_16_states(h_tap, h_fin, pre_len, content_end, prompt_end, n_suffix_slots=7)
        cache[(sys_prompt, user_text)] = states_16.detach().to(device="cpu", dtype=torch.bfloat16)
        if (i + 1) % 300 == 0 or (i + 1) == len(unique_pairs):
            print(f"  [OPF Precompute] {i+1}/{len(unique_pairs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    lora_wrapper._set_lora_enabled(True)
    mem_mb = sum(t.numel() * t.element_size() for t in cache.values()) / (1024.0 * 1024.0)
    print(f"[OPF Precompute] Done in {time.perf_counter() - t0:.1f}s ({mem_mb:.1f} MB CPU RAM).", flush=True)
    return cache


def compute_v12_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: NoThinkPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float = 0.35,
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
) -> Dict[str, Any]:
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
            if enc_768.shape[-1] == inputs_embeds.shape[-1]:
                audio_in_embeds = enc_768.to(dtype=inputs_embeds.dtype)
            else:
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
    if listener_opf is not None:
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
    logits = full_omni.lm_head(sup_hidden).float()
    text_loss = F.cross_entropy(logits, sup_targets)
    total_loss = text_loss

    audio_loss_val: Optional[float] = None
    cb0_val: Optional[float] = None
    cb1_val: Optional[float] = None
    spk_opf_val: Optional[float] = None
    spk_opf_pred_val: Optional[float] = None
    if codes_dev is not None and out_pos is not None and int(codes_dev.shape[0]) > 0:
        n_frames = int(codes_dev.shape[0])
        latents_f32 = hidden[0, out_pos - 1].float()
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
        cb1_val = float((per_cb_loss[:, 1:].detach() * m_f[:, 1:]).sum().item() / m_f[:, 1:].sum().clamp_min(1.0).item())
        audio_loss_val = float(audio_loss.detach().item())
        total_loss = total_loss + float(audio_loss_weight) * audio_loss

        if speaker_opf is not None and lam_speaker_opf > 0.0:
            s_out = speaker_opf.compute_loss(latents_f32)
            if s_out is not None:
                total_loss = total_loss + float(lam_speaker_opf) * s_out["total"]
                spk_opf_val = float(s_out["total"].detach().item())
                spk_opf_pred_val = float(s_out["prediction"].detach().item())

    lst_opf_val: Optional[float] = None
    lst_opf_pred_val: Optional[float] = None
    lst_opf_orth_val: Optional[float] = None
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
            lst_opf_val = float(l_out["total"].detach().item())
            lst_opf_pred_val = float(l_out["prediction"].detach().item())
            lst_opf_orth_val = float(l_out["orthogonality"].detach().item())

    return {
        "loss": total_loss,
        "text_loss": float(text_loss.detach().item()),
        "audio_loss": audio_loss_val,
        "audio_cb0_loss": cb0_val,
        "audio_cb1_11_loss": cb1_val,
        "listener_opf_loss": lst_opf_val,
        "listener_opf_pred": lst_opf_pred_val,
        "listener_opf_orth": lst_opf_orth_val,
        "speaker_opf_loss": spk_opf_val,
        "speaker_opf_pred": spk_opf_pred_val,
    }


@torch.no_grad()
def evaluate_v12_val(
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
    listener_opf: Optional[ListenerCrossModalOPFHead] = None,
    speaker_opf: Optional[SpeakerTemporalOPFHead] = None,
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]] = None,
    lam_listener_opf: float = 0.25,
    lam_speaker_opf: float = 0.10,
    tap_layer_idx: int = 17,
) -> Dict[str, float]:
    lora_wrapper.eval()
    full_omni.model.depth_decoder.eval()
    if listener_opf is not None:
        listener_opf.eval()
    if speaker_opf is not None:
        speaker_opf.eval()

    gen = torch.Generator(device="cpu").manual_seed(987654321)
    sqa_t, sqa_a, sqa_c0 = [], [], []
    tts_t, tts_a, tts_c0 = [], [], []
    asr_t, lopf_p, sopf_p = [], [], []

    for row in val_rows:
        out = compute_v12_loss(
            full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, device, dtype,
            audio_loss_weight=audio_loss_weight, eos_frame_weight=eos_frame_weight, cb0_weight=cb0_weight,
            listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
            lam_listener_opf=lam_listener_opf, lam_speaker_opf=lam_speaker_opf,
            tap_layer_idx=tap_layer_idx, rng_gen=gen, update_opf_bank=False,
        )
        t = str(row["task"])
        if t == "speech_qa_nothink":
            sqa_t.append(out["text_loss"])
            if out["audio_loss"] is not None:
                sqa_a.append(out["audio_loss"])
                sqa_c0.append(out["audio_cb0_loss"])
        elif t == "zh_tts_interleaved":
            tts_t.append(out["text_loss"])
            if out["audio_loss"] is not None:
                tts_a.append(out["audio_loss"])
                tts_c0.append(out["audio_cb0_loss"])
        elif t == "speech_asr":
            asr_t.append(out["text_loss"])
        if out["listener_opf_pred"] is not None:
            lopf_p.append(out["listener_opf_pred"])
        if out["speaker_opf_pred"] is not None:
            sopf_p.append(out["speaker_opf_pred"])

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_sqa_a, m_tts_a, m_sqa_t, m_asr_t = _m(sqa_a), _m(tts_a), _m(sqa_t), _m(asr_t)
    combined = round(0.35 * m_sqa_a + 0.25 * m_tts_a + 0.25 * m_sqa_t + 0.15 * m_asr_t, 4)
    return {
        "val_sqa_audio_loss": m_sqa_a,
        "val_sqa_cb0_loss": _m(sqa_c0),
        "val_sqa_text_loss": m_sqa_t,
        "val_tts_audio_loss": m_tts_a,
        "val_tts_cb0_loss": _m(tts_c0),
        "val_asr_loss": m_asr_t,
        "val_listener_opf_pred": _m(lopf_p),
        "val_speaker_opf_pred": _m(sopf_p),
        "val_combined_loss": combined,
    }


@torch.no_grad()
def run_opf_geometry_audit(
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
    """Deterministic JEPA-Anything OPF geometry & effective rank audit on held-out validation rows."""
    lora_wrapper.eval()
    listener_opf.eval()
    speaker_opf.eval()
    embed_layer = full_omni.language_model.embed_tokens
    lst_states, spk_states = [], []

    for row in val_rows:
        n_audio_in = 0
        enc_768 = None
        if row.get("clip_id"):
            enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
            n_audio_in = int(enc_768.shape[0])
        asst_frames = codec_cache[str(row["asst_codec_id"])] if row.get("asst_codec_id") else None
        input_ids_list, _, audio_in_start, prompt_end, audio_out_codes = builder.build_nothink_example(
            row, n_audio_in=n_audio_in, asst_frames=asst_frames
        )
        ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
        embeds = embed_layer(ids_t).clone()
        if enc_768 is not None and audio_in_start is not None:
            if enc_768.shape[-1] == embeds.shape[-1]:
                embeds[0, audio_in_start : audio_in_start + n_audio_in] = enc_768.to(dtype=embeds.dtype)
            else:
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
            lst_states.append(ctx_16.float().cpu())
        if out_pos is not None and int(out_pos.numel()) > 0:
            spk_states.append(hidden[0, out_pos - 1].float().cpu())

    res: Dict[str, Any] = {}
    if lst_states:
        all_lst = torch.cat(lst_states, dim=0).to(device=device)
        res["listener_opf"] = listener_opf.audit(all_lst)
    if spk_states:
        all_spk = torch.cat(spk_states, dim=0)
        if all_spk.shape[0] > 1024:
            idx = torch.linspace(0, all_spk.shape[0] - 1, steps=1024).long()
            all_spk = all_spk[idx]
        res["speaker_opf"] = speaker_opf.audit(all_spk.to(device=device))
    return res


def save_v12_checkpoint(
    out_dir: Path,
    arm: str,
    lora_wrapper: DuplexT1LoRAModel,
    depth_decoder: nn.Module,
    *,
    warm_start: Path,
    step: int,
    metrics: Dict[str, Any],
    schema_check: Dict[str, Any],
    lm_param_cnt: int,
    use_jepa_opf: bool,
    args_dict: Dict[str, Any],
    listener_opf: Optional[ListenerCrossModalOPFHead] = None,
    speaker_opf: Optional[SpeakerTemporalOPFHead] = None,
    opf_audit: Optional[Dict[str, Any]] = None,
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

    dd_tensors = {
        k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        for k, v in depth_decoder.state_dict().items()
    }
    dd_path = out_dir / "depth_decoder.safetensors"
    save_safetensors(dd_tensors, str(dd_path))

    if use_jepa_opf and listener_opf is not None and speaker_opf is not None:
        torch.save(
            {
                "listener_opf": {k: v.detach().cpu() for k, v in listener_opf.state_dict().items()},
                "speaker_opf": {k: v.detach().cpu() for k, v in speaker_opf.state_dict().items()},
            },
            out_dir / "jepa_opf_heads.pt",
        )

    cfg = {
        "format": "lfm3-stage1b-decoupled-v4",
        "arm": arm,
        "base_model": str(MODEL_DIR),
        "warm_start_ckpt": str(warm_start),
        "lm_lora_rank": lora_wrapper.rank,
        "lm_lora_alpha": lora_wrapper.alpha,
        "lm_adapter_file": "lm_adapter.safetensors",
        "lm_adapter_sha256": _sha256_file(lm_path),
        "lm_adapter_size_mb": round(lm_path.stat().st_size / (1024.0 * 1024.0), 2),
        "lm_trainable_params": lm_param_cnt,
        "depth_decoder_file": "depth_decoder.safetensors",
        "depth_decoder_sha256": _sha256_file(dd_path),
        "depth_decoder_size_mb": round(dd_path.stat().st_size / (1024.0 * 1024.0), 2),
        "depth_decoder_params": schema_check["total_params"],
        "depth_decoder_tensors": schema_check["num_tensors"],
        "depth_decoder_schema_verified": schema_check["passed"],
        "think_bridge": False,
        "use_jepa_opf": bool(use_jepa_opf),
        "opf_runtime_overhead_params": 0,
        "step": int(step),
        "val_metrics": metrics,
        "opf_geometry_audit": opf_audit,
        "train_args": args_dict,
    }
    (out_dir / "stage1b_v4_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1b V12: No-Think vs No-Think + JEPA-Anything OPF.")
    parser.add_argument("--arm", type=str, required=True, choices=["v12_a_nothink", "v12_b_nothink_opf"])
    parser.add_argument("--use-jepa-opf", action="store_true")
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--devnas-pack-dir", type=Path, default=DEFAULT_DEVNAS_PACK)
    parser.add_argument("--warm-start", type=Path, default=DEFAULT_WARM_START)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-lr", type=float, default=4e-5)
    parser.add_argument("--depth-lr", type=float, default=1.5e-5)
    parser.add_argument("--opf-lr", type=float, default=5e-4)
    parser.add_argument("--audio-loss-weight", type=float, default=0.35)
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
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.arm == "v12_b_nothink_opf":
        args.use_jepa_opf = True
    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1

    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / f"ckpt_{args.arm}{'_smoke' if args.smoke else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    by_task, val_rows, enc_cache, codec_cache, data_stats = load_unified_v12_data(
        args.base_dataset_dir, args.devnas_pack_dir, seed=args.seed
    )
    print(f"[{args.arm}] Unified data loaded: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    ws_cfg = json.loads((args.warm_start / "stage1b_v4_config.json").read_text(encoding="utf-8"))
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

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

    dd_sd = load_safetensors(str(args.warm_start / ws_cfg["depth_decoder_file"]), device="cpu")
    depth_decoder = full_omni.model.depth_decoder
    depth_decoder.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in dd_sd.items()}, strict=True)
    depth_decoder.to(device=dev, dtype=torch.float32)
    for p in depth_decoder.parameters():
        p.requires_grad_(True)

    schema_check = verify_depth_decoder_stock_schema(depth_decoder)
    assert schema_check["passed"], f"DepthDecoder schema mismatch: {schema_check}"

    builder = NoThinkPromptBuilder(processor, full_omni.config)

    listener_opf: Optional[ListenerCrossModalOPFHead] = None
    speaker_opf: Optional[SpeakerTemporalOPFHead] = None
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]] = None
    if args.use_jepa_opf:
        d_model = int(full_omni.config.text_config.hidden_size)
        opf_cfg = DuplexOpfConfig(
            state_dim=d_model,
            num_factors=args.opf_k,
            factor_dim=d_model // args.opf_k,
            tap_layer_idx=args.tap_layer_idx,
            seed=args.seed,
        )
        listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
        speaker_opf = SpeakerTemporalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
        all_rows_for_precomp = [r for rows in by_task.values() for r in rows] + val_rows
        if args.smoke:
            all_rows_for_precomp = all_rows_for_precomp[:40] + val_rows
        text_tgt_cache = precompute_stock_text_targets(
            full_omni, lora_wrapper, builder, all_rows_for_precomp, args.tap_layer_idx, dev, dtype
        )
        opf_params = sum(p.numel() for p in listener_opf.parameters()) + sum(p.numel() for p in speaker_opf.parameters())
        print(
            f"[{args.arm}] JEPA-Anything OPF enabled: K={args.opf_k}, r={d_model // args.opf_k}, "
            f"aux_params={opf_params:,} (0 runtime params!), lam_listener={args.lam_listener_opf}, "
            f"lam_speaker={args.lam_speaker_opf}",
            flush=True,
        )

    # Parameter groups
    lm_params: List[nn.Parameter] = []
    for lmap in lora_wrapper.loras.values():
        for lora in lmap.values():
            lm_params.extend([lora.lora_a, lora.lora_b])
    dd_decay, dd_nodecay = [], []
    for n, p in depth_decoder.named_parameters():
        if p.ndim >= 2 and "embedding" not in n:
            dd_decay.append(p)
        else:
            dd_nodecay.append(p)

    param_groups = [
        {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"},
        {"params": dd_decay, "lr": args.depth_lr, "weight_decay": args.weight_decay, "name": "dd_decay"},
        {"params": dd_nodecay, "lr": args.depth_lr, "weight_decay": 0.0, "name": "dd_nodecay"},
    ]
    all_trainable: List[nn.Parameter] = list(lm_params) + dd_decay + dd_nodecay
    if listener_opf is not None and speaker_opf is not None:
        opf_basis, opf_pred_wd, opf_pred_nowd = [], [], []
        for head in (listener_opf, speaker_opf):
            for n, p in head.named_parameters():
                if "raw_basis" in n:
                    opf_basis.append(p)
                elif p.ndim >= 2 and "emb" not in n:
                    opf_pred_wd.append(p)
                else:
                    opf_pred_nowd.append(p)
        param_groups.extend([
            {"params": opf_basis, "lr": args.opf_lr * 0.25, "weight_decay": 0.0, "name": "opf_basis"},
            {"params": opf_pred_wd, "lr": args.opf_lr, "weight_decay": 0.01, "name": "opf_pred_wd"},
            {"params": opf_pred_nowd, "lr": args.opf_lr, "weight_decay": 0.0, "name": "opf_pred_nowd"},
        ])
        all_trainable.extend(opf_basis + opf_pred_wd + opf_pred_nowd)

    lm_param_cnt = sum(p.numel() for p in lm_params)
    optimizer = torch.optim.AdamW(param_groups)

    def _lr_mult(step: int) -> float:
        if step <= args.warmup_steps:
            return max(0.05, float(step) / float(max(1, args.warmup_steps)))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    base_lrs = [g["lr"] for g in optimizer.param_groups]

    # Pre-generate deterministic identical micro-step sample schedule for fair V12-A vs V12-B A/B
    task_names = list(TASK_SAMPLING_WEIGHTS.keys())
    task_probs = [TASK_SAMPLING_WEIGHTS[k] for k in task_names]
    sched_rng = random.Random(args.seed + 777)
    cursors = {k: 0 for k in task_names}
    schedule: List[Dict[str, Any]] = []
    total_micros = args.steps * args.grad_accum
    for _ in range(total_micros):
        tname = sched_rng.choices(task_names, weights=task_probs, k=1)[0]
        pool = by_task[tname]
        idx = cursors[tname]
        if idx >= len(pool):
            sched_rng.shuffle(pool)
            idx = 0
        schedule.append(pool[idx])
        cursors[tname] = idx + 1

    # Step-0 baseline validation
    val0 = evaluate_v12_val(
        full_omni, lora_wrapper, builder, val_rows, enc_cache, codec_cache, dev, dtype,
        audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight, cb0_weight=args.cb0_weight,
        listener_opf=listener_opf, speaker_opf=speaker_opf, text_tgt_cache=text_tgt_cache,
        lam_listener_opf=args.lam_listener_opf, lam_speaker_opf=args.lam_speaker_opf,
        tap_layer_idx=args.tap_layer_idx,
    )
    print(f"[{args.arm} Val step=0] {json.dumps(val0, ensure_ascii=False)}", flush=True)

    best_val = float("inf")
    best_step = 0
    val_logs: List[Dict[str, Any]] = [{"step": 0, **val0}]
    train_logs: List[Dict[str, Any]] = []

    micro_idx = 0
    t_train = time.perf_counter()
    for step in range(1, args.steps + 1):
        lora_wrapper.train()
        depth_decoder.train()
        if listener_opf is not None:
            listener_opf.train()
        if speaker_opf is not None:
            speaker_opf.train()

        mult = _lr_mult(step)
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * mult
        optimizer.zero_grad(set_to_none=True)

        step_tot, step_txt, step_aud, step_lopf, step_sopf = [], [], [], [], []
        for _ in range(args.grad_accum):
            row = schedule[micro_idx]
            micro_idx += 1
            out = compute_v12_loss(
                full_omni, lora_wrapper, builder, row, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight,
                cb0_weight=args.cb0_weight, listener_opf=listener_opf, speaker_opf=speaker_opf,
                text_tgt_cache=text_tgt_cache, lam_listener_opf=args.lam_listener_opf,
                lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
            )
            (out["loss"] / float(args.grad_accum)).backward()
            step_tot.append(float(out["loss"].detach().item()))
            step_txt.append(out["text_loss"])
            if out["audio_loss"] is not None:
                step_aud.append(out["audio_loss"])
            if out["listener_opf_pred"] is not None:
                step_lopf.append(out["listener_opf_pred"])
            if out["speaker_opf_pred"] is not None:
                step_sopf.append(out["speaker_opf_pred"])

        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0).item())
        optimizer.step()
        if listener_opf is not None:
            listener_opf.after_optimizer_step(step)
        if speaker_opf is not None:
            speaker_opf.after_optimizer_step(step)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            rec = {
                "step": step,
                "train_total": round(sum(step_tot) / len(step_tot), 4),
                "train_text": round(sum(step_txt) / len(step_txt), 4),
                "train_audio": round(sum(step_aud) / len(step_aud), 4) if step_aud else None,
                "train_lopf_pred": round(sum(step_lopf) / len(step_lopf), 4) if step_lopf else None,
                "train_sopf_pred": round(sum(step_sopf) / len(step_sopf), 4) if step_sopf else None,
                "grad_norm": round(gnorm, 4),
                "lr_mult": round(mult, 4),
                "elapsed_sec": round(time.perf_counter() - t_train, 1),
            }
            train_logs.append(rec)
            print(f"  [{args.arm} step={step}/{args.steps}] {json.dumps(rec, ensure_ascii=False)}", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_v12_val(
                full_omni, lora_wrapper, builder, val_rows, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight,
                cb0_weight=args.cb0_weight, listener_opf=listener_opf, speaker_opf=speaker_opf,
                text_tgt_cache=text_tgt_cache, lam_listener_opf=args.lam_listener_opf,
                lam_speaker_opf=args.lam_speaker_opf, tap_layer_idx=args.tap_layer_idx,
            )
            val_logs.append({"step": step, **vm})
            print(f"[{args.arm} Val step={step}] {json.dumps(vm, ensure_ascii=False)}", flush=True)
            if vm["val_combined_loss"] < best_val:
                best_val = vm["val_combined_loss"]
                best_step = step
                audit = (
                    run_opf_geometry_audit(
                        full_omni, lora_wrapper, builder, val_rows, enc_cache, codec_cache,
                        listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
                    )
                    if (args.use_jepa_opf and listener_opf is not None and speaker_opf is not None)
                    else None
                )
                save_v12_checkpoint(
                    out_dir / "best", args.arm, lora_wrapper, depth_decoder,
                    warm_start=args.warm_start, step=step, metrics=vm, schema_check=schema_check,
                    lm_param_cnt=lm_param_cnt, use_jepa_opf=args.use_jepa_opf,
                    args_dict={k: str(v) for k, v in vars(args).items()},
                    listener_opf=listener_opf, speaker_opf=speaker_opf, opf_audit=audit,
                )
                print(f"  -> Saved NEW BEST checkpoint at step={step} (val_combined={best_val:.4f})", flush=True)

    # Always also save final checkpoint if different from best
    final_audit = (
        run_opf_geometry_audit(
            full_omni, lora_wrapper, builder, val_rows, enc_cache, codec_cache,
            listener_opf, speaker_opf, args.tap_layer_idx, dev, dtype,
        )
        if (args.use_jepa_opf and listener_opf is not None and speaker_opf is not None)
        else None
    )
    if final_audit is not None:
        print(f"[{args.arm} Final OPF Geometry Audit] {json.dumps(final_audit, ensure_ascii=False)}", flush=True)

    summary = {
        "arm": args.arm,
        "use_jepa_opf": bool(args.use_jepa_opf),
        "best_step": best_step,
        "best_val_combined_loss": best_val,
        "lm_trainable_params": lm_param_cnt,
        "depth_decoder_params": schema_check["total_params"],
        "data_stats": data_stats,
        "opf_geometry_audit": final_audit,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "train_elapsed_sec": round(time.perf_counter() - t_train, 2),
        "val_logs": val_logs,
        "train_logs": train_logs,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Done {args.arm}] best_step={best_step} best_val={best_val:.4f} elapsed={summary['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
