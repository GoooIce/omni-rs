#!/usr/bin/env python3
"""Stage-1b minimal probe trainer: interleaved Chinese speech supervision (V11-B1 vs V11-B2).

Warm-starts cleanly from Stage-1 `S1-C` (`ckpt_s1_c/best`, rank=16 -> embedded losslessly into
rank=32/alpha=64 LM LoRA relative to clean stock `~/models/LiquidAI/LFM3-Omni-2B`,
ZERO `v6` weights/data, ZERO old KL lock).

Two controlled ablation arms (identical data, seed, order, steps, LM LR):
  - `v11_b1` (`LM_Interleaved_LoRA_only`): LM rank=32 LoRA only; `DepthDecoder` 100% frozen
    (12-codebook MaskGIT audio CE loss backpropagates through frozen `DepthDecoder` into LM).
  - `v11_b2` (`LM_Interleaved_LoRA + DepthDecoder_LoRA`): Same LM rank=32 LoRA + lightweight
    mergeable LoRA (rank=16, alpha=32, 22 linear layers, 1.10M params) on `DepthDecoder`.

Saves ONLY lightweight LoRA deltas (`adapter.safetensors` + `stage1b_config.json`) that merge
statically back into stock `model.safetensors` with zero shape changes and zero Rust changes.
"""

from __future__ import annotations
import os

import argparse
import hashlib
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

from train_zh_duplex import (
    DuplexT1LoRAModel,
    _import_loop_lfm3,
    _resolve_device,
    _resolve_dtype,
)

MODEL_DIR = Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
DEFAULT_S1C_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "p0_zh_qa_and_defrag_v11" / "ckpt_s1_c" / "best"
DEFAULT_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_depthdecoder_probe_v11" / "dataset"
DEFAULT_ENC_CACHE = REPO_ROOT / "artifacts" / "lfm3_duplex" / "p0_zh_qa_and_defrag_v11" / "dataset" / "stream_enc_cache.pt"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_depthdecoder_probe_v11"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class InterleavedPromptBuilder:
    """Builds exact LFM3-Omni native token IDs & 12-codebook interleaved sequences."""

    def __init__(self, processor: Any, config: Any) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.config = config
        self.audio_token_id = int(config.audio_token_id)
        self.audio_out_token_id = int(config.audio_out_token_id)
        self.mixed_start_token_id = int(config.mixed_start_token_id)
        self.text_end_token_id = int(config.text_end_token_id)
        self.audio_eos_code = int(config.audio_eos_code)
        self.num_codebooks = int(config.num_codebooks)
        self.n_text = int(config.interleaved_n_text)
        self.n_audio = int(config.interleaved_n_audio)
        vocab = self.tokenizer.get_vocab()
        self.im_end_id = int(vocab["<|im_end|>"])
        self._audio_shell_cache: Dict[Tuple[str, bool], Tuple[List[int], List[int]]] = {}

    def _get_audio_shell(self, system_prompt: str, enable_thinking: bool) -> Tuple[List[int], List[int]]:
        key = (system_prompt, bool(enable_thinking))
        if key in self._audio_shell_cache:
            return self._audio_shell_cache[key]
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [{"type": "audio", "audio": np.zeros(1600, dtype=np.float32)}]},
        ]
        batch = self.processor.apply_chat_template(
            conv,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        ids = batch["input_ids"][0].tolist()
        pos = [i for i, t in enumerate(ids) if t == self.audio_token_id]
        assert len(pos) > 0, "Expected <|audio|> placeholder in chat template"
        shell = (ids[: pos[0]], ids[pos[-1] + 1 :])
        self._audio_shell_cache[key] = shell
        return shell

    def _get_text_prompt_ids(self, system_prompt: str, user_text: str, enable_thinking: bool = False) -> List[int]:
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        batch = self.processor.apply_chat_template(
            conv,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        return batch["input_ids"][0].tolist()

    def build_interleaved_tail(
        self, assistant_text: str, frames_f12: torch.Tensor
    ) -> Tuple[List[int], List[int], torch.Tensor]:
        """Build exact LFM3-Omni native interleaved tokens & audio frames:

        `<|mixed_start|> [6 text] [12 <|audio_out|>] ... [rem text] <|text_end|> [tail <|audio_out|>] [eos <|audio_out|>] <|im_end|>`
        """
        text_ids = self.tokenizer.encode(assistant_text, add_special_tokens=False)
        n_frames = int(frames_f12.shape[0])
        frames_list = frames_f12.to(torch.long).tolist()
        eos_frame = [self.audio_eos_code] * self.num_codebooks

        seq_ids: List[int] = [self.mixed_start_token_id]
        seq_labels: List[int] = [self.mixed_start_token_id]
        used_frames: List[List[int]] = []

        t_pos = 0
        f_pos = 0
        n_toks = len(text_ids)

        while t_pos < n_toks:
            rem_t = n_toks - t_pos
            if rem_t >= self.n_text and (f_pos + self.n_audio) <= n_frames:
                chunk_t = text_ids[t_pos : t_pos + self.n_text]
                seq_ids.extend(chunk_t)
                seq_labels.extend(chunk_t)
                t_pos += self.n_text

                chunk_f = frames_list[f_pos : f_pos + self.n_audio]
                seq_ids.extend([self.audio_out_token_id] * len(chunk_f))
                seq_labels.extend([-100] * len(chunk_f))
                used_frames.extend(chunk_f)
                f_pos += len(chunk_f)
            elif rem_t < self.n_text:
                chunk_t = text_ids[t_pos:]
                seq_ids.extend(chunk_t)
                seq_labels.extend(chunk_t)
                t_pos = n_toks
                seq_ids.append(self.text_end_token_id)
                seq_labels.append(self.text_end_token_id)
                break
            else:
                # Defensive fallback if an ultra-fast clip has fewer frames than 12*(n_toks//6):
                # emit remaining text + <|text_end|> without exceeding audio budget.
                chunk_t = text_ids[t_pos:]
                seq_ids.extend(chunk_t)
                seq_labels.extend(chunk_t)
                t_pos = n_toks
                seq_ids.append(self.text_end_token_id)
                seq_labels.append(self.text_end_token_id)
                break
        else:
            # Exact multiple of 6 text tokens: emit <|text_end|> at start of next text slot
            seq_ids.append(self.text_end_token_id)
            seq_labels.append(self.text_end_token_id)

        # Remaining audio frames + terminal audio_eos frame
        tail_frames = frames_list[f_pos:] + [eos_frame]
        seq_ids.extend([self.audio_out_token_id] * len(tail_frames))
        seq_labels.extend([-100] * len(tail_frames))
        used_frames.extend(tail_frames)

        # Final turn stop token `<|im_end|>`
        seq_ids.append(self.im_end_id)
        seq_labels.append(self.im_end_id)

        codes_t = torch.tensor(used_frames, dtype=torch.long)  # [N_out_frames, 12]
        assert sum(1 for x in seq_ids if x == self.audio_out_token_id) == int(codes_t.shape[0])
        return seq_ids, seq_labels, codes_t

    def build_example(
        self,
        row: Dict[str, Any],
        n_audio_in: int = 0,
        asst_frames: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], List[int], Optional[int], Optional[torch.Tensor]]:
        """Return `(input_ids, labels, audio_in_start_pos, audio_out_codes)`."""
        task = str(row["task"])
        sys_prompt = str(row["system_prompt"])

        if task == "speech_qa_interleaved":
            assert asst_frames is not None
            pre_ids, post_ids = self._get_audio_shell(sys_prompt, enable_thinking=True)
            prompt_ids = pre_ids + [self.audio_token_id] * n_audio_in + post_ids
            think_ids = self.tokenizer.encode(f"{row['user_text']}</think>", add_special_tokens=False)
            tail_ids, tail_labels, codes_t = self.build_interleaved_tail(str(row["assistant_text"]), asst_frames)
            input_ids = prompt_ids + think_ids + tail_ids
            labels = [-100] * len(prompt_ids) + think_ids + tail_labels
            return input_ids, labels, len(pre_ids), codes_t

        if task == "zh_tts_interleaved":
            assert asst_frames is not None
            prompt_ids = self._get_text_prompt_ids(sys_prompt, str(row["user_text"]), enable_thinking=False)
            tail_ids, tail_labels, codes_t = self.build_interleaved_tail(str(row["assistant_text"]), asst_frames)
            input_ids = prompt_ids + tail_ids
            labels = [-100] * len(prompt_ids) + tail_labels
            return input_ids, labels, None, codes_t

        if task == "text_qa":
            prompt_ids = self._get_text_prompt_ids(sys_prompt, str(row["user_text"]), enable_thinking=False)
            ans_ids = self.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False) + [self.im_end_id]
            input_ids = prompt_ids + ans_ids
            labels = [-100] * len(prompt_ids) + ans_ids
            return input_ids, labels, None, None

        if task == "speech_asr":
            pre_ids, post_ids = self._get_audio_shell(sys_prompt, enable_thinking=False)
            prompt_ids = pre_ids + [self.audio_token_id] * n_audio_in + post_ids
            ans_ids = self.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False) + [self.im_end_id]
            input_ids = prompt_ids + ans_ids
            labels = [-100] * len(prompt_ids) + ans_ids
            return input_ids, labels, len(pre_ids), None

        raise ValueError(f"Unsupported task: {task!r}")


def warm_start_lm_lora_from_s1c(
    lora_wrapper: DuplexT1LoRAModel,
    s1c_ckpt_dir: Path,
) -> Dict[str, Any]:
    """Losslessly embed S1-C rank=16/alpha=32 LM LoRA into rank=32/alpha=64 LM LoRA.

    Because `alpha_s1c / rank_s1c == alpha_s1b / rank_s1b == 2.0`, placing `(A_16, B_16)` into
    slots `0..16` and keeping `B[:, 16:] == 0` reproduces `S1-C` identically at step 0 while
    providing 16 fresh ranks for interleaved acoustic alignment and exporting a single
    self-contained adapter relative to stock `LFM3-Omni-2B`.
    """
    cfg = json.loads((s1c_ckpt_dir / "stage1_config.json").read_text(encoding="utf-8"))
    r_src = int(cfg["lora_rank"])
    a_src = float(cfg["lora_alpha"])
    scale_src = a_src / float(r_src)
    scale_dst = lora_wrapper.alpha / float(lora_wrapper.rank)
    assert lora_wrapper.rank >= r_src, f"Target rank {lora_wrapper.rank} < source rank {r_src}"

    sd = load_safetensors(str(s1c_ckpt_dir / cfg["weights_file"]), device="cpu")
    loaded = 0
    max_diff = 0.0
    ratio_scale = scale_src / scale_dst

    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                ka, kb = f"{pfx}.lora_a", f"{pfx}.lora_b"
                assert ka in sd and kb in sd, f"Missing S1-C weight {ka}/{kb}"
                ta = sd[ka].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype)
                tb = sd[kb].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype)
                lora.lora_a.data[:r_src, :].copy_(ta)
                lora.lora_b.data[:, :r_src].copy_(tb * ratio_scale)
                if lora_wrapper.rank > r_src:
                    lora.lora_b.data[:, r_src:].zero_()
                # Spot check exact equivalence on layer 0
                if l_idx == 0:
                    d_src = (tb @ ta) * scale_src
                    d_dst = (lora.lora_b.data @ lora.lora_a.data) * scale_dst
                    max_diff = max(max_diff, float((d_src - d_dst).abs().max().item()))
                loaded += 1

    return {
        "source_ckpt": str(s1c_ckpt_dir),
        "source_rank": r_src,
        "source_alpha": a_src,
        "target_rank": lora_wrapper.rank,
        "target_alpha": lora_wrapper.alpha,
        "layers_loaded": loaded,
        "step0_delta_max_abs_diff": max_diff,
    }


def compute_stage1b_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: InterleavedPromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float = 1.0,
    eos_frame_weight: float = 2.0,
    use_checkpointing: bool = False,
    rng_gen: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, float, float, int]:
    """Compute exact native text CE + 12-codebook MaskGIT DepthDecoder CE loss."""
    embed_layer = full_omni.language_model.embed_tokens
    n_audio_in = 0
    enc_768: Optional[torch.Tensor] = None
    if row.get("clip_id"):
        enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        n_audio_in = int(enc_768.shape[0])

    asst_frames: Optional[torch.Tensor] = None
    if row.get("asst_codec_id"):
        asst_frames = codec_cache[str(row["asst_codec_id"])]

    input_ids_list, labels_list, audio_in_start, audio_out_codes = builder.build_example(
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
    hidden = lora_wrapper.forward_hidden(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        past_key_values=None,
        use_checkpointing=use_checkpointing,
    )

    # 1. Supervised text CE loss (includes <think>, <|mixed_start|>, text tokens, <|text_end|>, <|im_end|>)
    shift_labels = labels_t[:, 1:]
    valid_mask = shift_labels[0] != -100
    n_valid = int(valid_mask.sum().item())
    assert n_valid > 0, f"No supervised text tokens for {row['id']}"
    sup_hidden = hidden[0, :-1][valid_mask]
    sup_targets = shift_labels[0][valid_mask]
    logits = full_omni.lm_head(sup_hidden).float()
    text_loss = F.cross_entropy(logits, sup_targets, reduction="mean")

    # 2. Native 12-codebook MaskGIT DepthDecoder loss (exact match to modeling_lfm3_omni.py:audio_loss)
    audio_loss_val = 0.0
    n_audio_frames = 0
    if codes_dev is not None and out_pos is not None and int(codes_dev.shape[0]) > 0:
        n_audio_frames = int(codes_dev.shape[0])
        latents = hidden[0, out_pos - 1]  # [N_frames, 2048], hidden state immediately preceding each <|audio_out|>
        if rng_gen is not None:
            # Generate deterministic MaskGIT mask on CPU then transfer (MPS generator compatibility)
            ratio = torch.rand((n_audio_frames, 1), generator=rng_gen).to(device=device)
            masked = (torch.rand((n_audio_frames, builder.num_codebooks), generator=rng_gen).to(device=device) < ratio)
        else:
            ratio = torch.rand((n_audio_frames, 1), device=device)
            masked = torch.rand((n_audio_frames, builder.num_codebooks), device=device) < ratio
        masked |= ~masked.any(-1, keepdim=True)
        is_eos_row = (codes_dev == builder.audio_eos_code).all(-1, keepdim=True)
        masked |= is_eos_row

        dd_logits = full_omni.model.depth_decoder(latents, codes_dev, masked)  # [N_frames, 12, 2017]
        per_cb_loss = F.cross_entropy(dd_logits.transpose(1, 2).float(), codes_dev, reduction="none")
        weights = masked.float() * torch.where(is_eos_row, float(eos_frame_weight), 1.0)
        audio_loss = (per_cb_loss * weights).sum() / weights.sum().clamp_min(1.0)
        audio_loss_val = float(audio_loss.item())
        total_loss = text_loss + float(audio_loss_weight) * audio_loss
    else:
        total_loss = text_loss

    return total_loss, float(text_loss.item()), audio_loss_val, n_audio_frames


@torch.no_grad()
def evaluate_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: InterleavedPromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    audio_loss_weight: float,
    eos_frame_weight: float,
) -> Dict[str, float]:
    lora_wrapper.eval()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(987654321)

    sqa_t, sqa_a = [], []
    tts_t, tts_a = [], []
    asr_t = []

    for row in val_rows:
        _, tl, al, _ = compute_stage1b_loss(
            full_omni,
            lora_wrapper,
            builder,
            row,
            enc_cache,
            codec_cache,
            device,
            dtype,
            audio_loss_weight=audio_loss_weight,
            eos_frame_weight=eos_frame_weight,
            use_checkpointing=False,
            rng_gen=gen,
        )
        t = str(row["task"])
        if t == "speech_qa_interleaved":
            sqa_t.append(tl)
            sqa_a.append(al)
        elif t == "zh_tts_interleaved":
            tts_t.append(tl)
            tts_a.append(al)
        elif t == "speech_asr":
            asr_t.append(tl)

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    m_sqa_t, m_sqa_a = _m(sqa_t), _m(sqa_a)
    m_tts_t, m_tts_a = _m(tts_t), _m(tts_a)
    m_asr_t = _m(asr_t)
    # Selection objective: prioritizes clean Chinese audio codes (QA + TTS) while guarding QA text & ASR
    combined = round(0.45 * m_sqa_a + 0.25 * m_tts_a + 0.20 * m_sqa_t + 0.10 * m_asr_t, 4)
    return {
        "val_sqa_audio_loss": m_sqa_a,
        "val_sqa_text_loss": m_sqa_t,
        "val_tts_audio_loss": m_tts_a,
        "val_tts_text_loss": m_tts_t,
        "val_asr_loss": m_asr_t,
        "val_combined_loss": combined,
    }


def save_stage1b_checkpoint(
    out_dir: Path,
    lora_wrapper: DuplexT1LoRAModel,
    *,
    arm_name: str,
    step: int,
    metrics: Dict[str, Any],
    warm_info: Dict[str, Any],
    lm_param_cnt: int,
    depth_param_cnt: int,
    args_dict: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            pfx = f"lm.layers.{l_idx}.{proj_name}"
            tensors[f"{pfx}.lora_a"] = lora.lora_a.detach().to("cpu", dtype=torch.float32).contiguous()
            tensors[f"{pfx}.lora_b"] = lora.lora_b.detach().to("cpu", dtype=torch.float32).contiguous()
    for target_path, lora in lora_wrapper.depth_loras.items():
        pfx = f"depth_decoder.{target_path}"
        tensors[f"{pfx}.lora_a"] = lora.lora_a.detach().to("cpu", dtype=torch.float32).contiguous()
        tensors[f"{pfx}.lora_b"] = lora.lora_b.detach().to("cpu", dtype=torch.float32).contiguous()

    adapter_path = out_dir / "adapter.safetensors"
    save_safetensors(tensors, str(adapter_path))

    cfg = {
        "format": "lfm3-stage1b-interleaved-v1",
        "arm": arm_name,
        "base_model": str(MODEL_DIR),
        "warm_start": warm_info,
        "lm_lora_rank": lora_wrapper.rank,
        "lm_lora_alpha": lora_wrapper.alpha,
        "depth_lora_rank": lora_wrapper.depth_lora_rank,
        "depth_lora_alpha": lora_wrapper.depth_lora_alpha,
        "depth_lora_targets": sorted(lora_wrapper.depth_loras.keys()),
        "lm_trainable_params": lm_param_cnt,
        "depth_trainable_params": depth_param_cnt,
        "total_trainable_params": lm_param_cnt + depth_param_cnt,
        "think_bridge": True,
        "weights_file": "adapter.safetensors",
        "weights_sha256": _sha256_file(adapter_path),
        "weights_size_mb": round(adapter_path.stat().st_size / (1024.0 * 1024.0), 2),
        "step": int(step),
        "val_metrics": metrics,
        "train_args": args_dict,
    }
    (out_dir / "stage1b_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1b interleaved Chinese voice probe trainer.")
    parser.add_argument("--arm", choices=["v11_b1", "v11_b2"], required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--enc-cache", type=Path, default=DEFAULT_ENC_CACHE)
    parser.add_argument("--s1c-ckpt", type=Path, default=DEFAULT_S1C_CKPT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lm-rank", type=int, default=32)
    parser.add_argument("--lm-alpha", type=float, default=64.0)
    parser.add_argument("--depth-rank", type=int, default=16)
    parser.add_argument("--depth-alpha", type=float, default=32.0)
    parser.add_argument("--lm-lr", type=float, default=8e-5)
    parser.add_argument("--depth-lr", type=float, default=2e-4)
    parser.add_argument("--audio-loss-weight", type=float, default=1.0)
    parser.add_argument("--eos-frame-weight", type=float, default=2.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=75)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--use-checkpointing", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="2-step smoke test mode")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1

    use_depth_lora = args.arm == "v11_b2"
    depth_rank = args.depth_rank if use_depth_lora else 0
    depth_alpha = args.depth_alpha if use_depth_lora else 0.0

    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / f"ckpt_{args.arm}{'_smoke' if args.smoke else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    train_rows = [
        json.loads(l) for l in (args.dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    val_rows = [
        json.loads(l) for l in (args.dataset_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    enc_cache: Dict[str, torch.Tensor] = torch.load(args.enc_cache, map_location="cpu", weights_only=True)
    codec_cache: Dict[str, torch.Tensor] = torch.load(
        args.dataset_dir / "asst_codec_cache.pt", map_location="cpu", weights_only=True
    )

    print(
        f"[Stage1b:{args.arm}] device={dev} dtype={dtype} train={len(train_rows)} val={len(val_rows)} "
        f"steps={args.steps} grad_accum={args.grad_accum} lm_rank={args.lm_rank} depth_rank={depth_rank}",
        flush=True,
    )

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=args.lm_rank,
        alpha=args.lm_alpha,
        depth_decoder=full_omni.model.depth_decoder if use_depth_lora else None,
        depth_lora_rank=depth_rank,
        depth_lora_alpha=depth_alpha,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(MODEL_DIR),
    )

    # Lossless warm-start from S1-C best checkpoint
    warm_info = warm_start_lm_lora_from_s1c(lora_wrapper, args.s1c_ckpt)
    print(f"[Stage1b:{args.arm}] Warm-started from S1-C: {json.dumps(warm_info)}", flush=True)

    lm_params: List[nn.Parameter] = []
    for lmap in lora_wrapper.loras.values():
        for lora in lmap.values():
            lm_params.extend([lora.lora_a, lora.lora_b])
    depth_params: List[nn.Parameter] = []
    for lora in lora_wrapper.depth_loras.values():
        depth_params.extend([lora.lora_a, lora.lora_b])

    lm_param_cnt = sum(p.numel() for p in lm_params)
    depth_param_cnt = sum(p.numel() for p in depth_params)
    print(
        f"[Stage1b:{args.arm}] Trainable params: LM_LoRA={lm_param_cnt:,} | "
        f"DepthDecoder_LoRA={depth_param_cnt:,} ({len(lora_wrapper.depth_loras)} linear layers) | "
        f"Total={lm_param_cnt + depth_param_cnt:,}",
        flush=True,
    )

    param_groups: List[Dict[str, Any]] = [
        {"params": lm_params, "lr": args.lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"}
    ]
    if depth_params:
        param_groups.append(
            {"params": depth_params, "lr": args.depth_lr, "weight_decay": args.weight_decay, "name": "depth_lora"}
        )

    optimizer = torch.optim.AdamW(param_groups)
    all_trainable = lm_params + depth_params
    builder = InterleavedPromptBuilder(processor, full_omni.config)

    # Step-0 baseline val evaluation
    val_logs: List[Dict[str, Any]] = []
    val0 = evaluate_val(
        full_omni,
        lora_wrapper,
        builder,
        val_rows,
        enc_cache,
        codec_cache,
        dev,
        dtype,
        args.audio_loss_weight,
        args.eos_frame_weight,
    )
    val_logs.append({"step": 0, **val0})
    print(f"[Stage1b:{args.arm}] step=0 {json.dumps(val0)}", flush=True)

    best_val = float(val0["val_combined_loss"])
    best_step = 0
    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    # Build deterministic sample schedule (identical across V11-B1 and V11-B2!)
    total_examples_needed = args.steps * args.grad_accum
    schedule: List[Dict[str, Any]] = []
    rng_sched = random.Random(args.seed + 77)
    while len(schedule) < total_examples_needed:
        epoch_rows = list(train_rows)
        rng_sched.shuffle(epoch_rows)
        schedule.extend(epoch_rows)
    schedule = schedule[:total_examples_needed]

    def _lr_scale(step_idx: int) -> float:
        if step_idx <= args.warmup_steps:
            return float(step_idx) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    win_tot, win_txt, win_aud = [], [], []
    train_logs: List[Dict[str, Any]] = []

    lora_wrapper.train()
    for step in range(1, args.steps + 1):
        scale = _lr_scale(step)
        for pg in optimizer.param_groups:
            base_lr = args.depth_lr if pg["name"] == "depth_lora" else args.lm_lr
            pg["lr"] = base_lr * scale

        optimizer.zero_grad(set_to_none=True)
        step_tot = 0.0
        step_txt = 0.0
        step_aud_list: List[float] = []

        for g in range(args.grad_accum):
            row = schedule[(step - 1) * args.grad_accum + g]
            loss, tl, al, nf = compute_stage1b_loss(
                full_omni,
                lora_wrapper,
                builder,
                row,
                enc_cache,
                codec_cache,
                dev,
                dtype,
                audio_loss_weight=args.audio_loss_weight,
                eos_frame_weight=args.eos_frame_weight,
                use_checkpointing=args.use_checkpointing,
            )
            (loss / float(args.grad_accum)).backward()
            step_tot += float(loss.item()) / float(args.grad_accum)
            step_txt += tl / float(args.grad_accum)
            if nf > 0:
                step_aud_list.append(al)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        optimizer.step()

        win_tot.append(step_tot)
        win_txt.append(step_txt)
        if step_aud_list:
            win_aud.append(sum(step_aud_list) / len(step_aud_list))

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            elapsed = time.perf_counter() - t0
            m_tot = sum(win_tot) / len(win_tot)
            m_txt = sum(win_txt) / len(win_txt)
            m_aud = sum(win_aud) / len(win_aud) if win_aud else 0.0
            rec = {
                "step": step,
                "train_total_loss": round(m_tot, 4),
                "train_text_loss": round(m_txt, 4),
                "train_audio_loss": round(m_aud, 4),
                "grad_norm": round(grad_norm, 4),
                "lm_lr": round(optimizer.param_groups[0]["lr"], 8),
                "elapsed_sec": round(elapsed, 1),
            }
            train_logs.append(rec)
            print(
                f"[Stage1b:{args.arm}] step={step}/{args.steps} tot={m_tot:.4f} txt={m_txt:.4f} "
                f"aud={m_aud:.4f} gnorm={grad_norm:.3f} lr={rec['lm_lr']:.2e} ({elapsed:.1f}s)",
                flush=True,
            )
            win_tot.clear()
            win_txt.clear()
            win_aud.clear()

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_val(
                full_omni,
                lora_wrapper,
                builder,
                val_rows,
                enc_cache,
                codec_cache,
                dev,
                dtype,
                args.audio_loss_weight,
                args.eos_frame_weight,
            )
            val_logs.append({"step": step, **vm})
            print(f"[Stage1b:{args.arm}] EVAL step={step} {json.dumps(vm)}", flush=True)
            if float(vm["val_combined_loss"]) < best_val:
                best_val = float(vm["val_combined_loss"])
                best_step = step
                save_stage1b_checkpoint(
                    out_dir / "best",
                    lora_wrapper,
                    arm_name=args.arm,
                    step=step,
                    metrics=vm,
                    warm_info=warm_info,
                    lm_param_cnt=lm_param_cnt,
                    depth_param_cnt=depth_param_cnt,
                    args_dict=args_dict,
                )
            lora_wrapper.train()

        if dev == "mps" and step % 50 == 0 and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    # Save final checkpoint
    final_vm = val_logs[-1]
    save_stage1b_checkpoint(
        out_dir / "final",
        lora_wrapper,
        arm_name=args.arm,
        step=args.steps,
        metrics=final_vm,
        warm_info=warm_info,
        lm_param_cnt=lm_param_cnt,
        depth_param_cnt=depth_param_cnt,
        args_dict=args_dict,
    )
    if best_step == 0:
        save_stage1b_checkpoint(
            out_dir / "best",
            lora_wrapper,
            arm_name=args.arm,
            step=args.steps,
            metrics=final_vm,
            warm_info=warm_info,
            lm_param_cnt=lm_param_cnt,
            depth_param_cnt=depth_param_cnt,
            args_dict=args_dict,
        )
        best_step = args.steps

    summary = {
        "arm": args.arm,
        "best_step": best_step,
        "best_val_combined_loss": best_val,
        "lm_trainable_params": lm_param_cnt,
        "depth_trainable_params": depth_param_cnt,
        "total_trainable_params": lm_param_cnt + depth_param_cnt,
        "warm_start": warm_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "val_logs": val_logs,
        "train_logs": train_logs,
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[Stage1b:{args.arm}] DONE in {summary['elapsed_sec']}s | best_step={best_step} "
        f"best_val={best_val:.4f} | out={out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
