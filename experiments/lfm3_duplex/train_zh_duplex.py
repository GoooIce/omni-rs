#!/usr/bin/env python3
"""Gate 1 single-GPU trainer for ADR-0017 Chinese 160 ms full-duplex `lfm3-duplex-v1`.

Supports paired A/B training over the exact same frozen `LFM3-Omni-2B` backbone and
zero-leakage Chinese duplex corpus (`synth_zh_duplex.py`):
  - Arm A (`--arm t1_lora`, default): single-pass `T=1` 24-layer mergeable LoRA
    (ADR-0017 production architecture; supports `--init-adapter` from a `T=1` Chinese
    dialogue LoRA such as `v10`; exports `duplex_adapter_config.json` + mergeable
    `adapter.safetensors`).
  - Arm B (`--arm loop_t2`, experimental opt-in): reuses `experiments/looplfm3/loop_lfm3.py`
    (`loop-lfm3-v1`, `T=2`) with `--loop-scope full|sparse_control` for paired A/B
    comparison against Arm A. Exports `loop_config.json` + `duplex_adapter_config.json`
    + `adapter.safetensors`.

Freezes `AudioEncoder`, `LiquidCodec`, `DepthDecoder`, `embed_tokens`, `lm_head`, and base
`language_model` weights. Jointly optimizes:
  1. Duplex control & synchronized Chinese spoken-text CE (`control_text_ce`),
  2. Explicit silence-vs-speech decision CE at every `<|duplex_out|>` boundary (`silence_decision_loss`),
  3. 12-codebook `DepthDecoder` speech CE/KL strictly on spoken chunks — 100% masked out
     (skipped with zero gradient) on `<|duplex_silent|>` chunks (`depth_speech_loss`),
  4. Optional `T=1` retention KL anchor (`retention_kl`).

Includes `--dry-run-synthetic` using a tiny LFM3-compatible PyTorch backbone so both
Arm A and Arm B can be end-to-end verified without loading the 2B checkpoint.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = DIR.parent
LOOPLFM3_DIR = EXPERIMENTS_DIR / "looplfm3"
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

from contract import (
    AUDIO_OUT_FRAMES_PER_CHUNK,
    CODEBOOKS_PER_FRAME,
    DEFAULT_CODEBOOK_SIZE,
    FORMAT_NAME,
    FORMAT_VERSION,
    DuplexChunk,
    DuplexContract,
    DuplexControlTokens,
    render_chunk_control_sequence,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None

CONV_LORA_PROJS: Tuple[str, ...] = ("conv.in_proj", "conv.out_proj")
ATTN_LORA_PROJS: Tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
FFN_LORA_PROJS: Tuple[str, ...] = (
    "feed_forward.w1",
    "feed_forward.w2",
    "feed_forward.w3",
)


DEFAULT_REAL_SYSTEM_PROMPT: str = "Respond in interleaved text and audio. 中文全双工实时语音对话。"
TOKEN_LAYOUT_MODES: Tuple[str, ...] = ("v3", "v4_compact", "v6_onset_only")
_SENTENCE_END_PUNCT = frozenset("。！？!?")


@dataclass
class DuplexAdapterConfig:
    """Exported `duplex_adapter_config.json` contract for Arm A (`t1_lora`) and Arm B (`loop_t2`)."""

    format: str = FORMAT_NAME
    version: int = FORMAT_VERSION
    arm: str = "t1_lora"
    loop_depth: int = 1
    experimental_loop: bool = False
    mergeable: bool = True
    loop_scope: str = "none"
    layout: str = "v3"
    base_model: str = "LiquidAI/LFM3-Omni-2B"
    hidden_size: int = 2048
    num_hidden_layers: int = 24
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "all_linear"
    depth_lora_rank: int = 0
    depth_lora_alpha: float = 0.0
    system_prompt: str = ""
    weights_file: str = "adapter.safetensors"
    weights_sha256: str = ""
    loop_config_file: Optional[str] = None
    init_adapter: Optional[str] = None
    control_tokens: Optional[Dict[str, str]] = None

    def validate(self) -> None:
        if self.format != FORMAT_NAME or self.version != FORMAT_VERSION:
            raise ValueError(f"Unsupported duplex adapter format {self.format!r} v{self.version}")
        if self.arm == "t1_lora":
            if self.loop_depth != 1 or self.experimental_loop:
                raise ValueError("Arm A (t1_lora) must have loop_depth=1 and experimental_loop=False")
        elif self.arm == "loop_t2":
            if self.loop_depth < 2 or not self.experimental_loop:
                raise ValueError("Arm B (loop_t2) must have loop_depth>=2 and experimental_loop=True")
            if self.loop_scope not in ("full", "sparse_control"):
                raise ValueError(f"Invalid loop_scope {self.loop_scope!r}")
        else:
            raise ValueError(f"Unknown arm {self.arm!r}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_episodes_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load duplex episodes from a JSONL file."""
    episodes: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                episodes.append(json.loads(raw))
    return episodes


def _layer_proj_names(layer_type: str) -> Tuple[str, ...]:
    if layer_type == "conv":
        return CONV_LORA_PROJS + FFN_LORA_PROJS
    return ATTN_LORA_PROJS + FFN_LORA_PROJS


def compute_post_sentence_end_mask(episode: Dict[str, Any]) -> List[int]:
    """Mark chunks after each spoken span's final sentence-ending punctuation (`。`/`！`/`？`) burst.

    For every contiguous spoken span whose last non-empty `spoken_text` burst ends with
    sentence-final punctuation (`。！？!?`):
      - All subsequent spoken tail chunks (`speech_cont`) in that span get `1`,
      - The immediately following silent EOS transition chunk (if silent) gets `1`.
    Chunks before or on the final punctuation burst, and spans without sentence-ending
    punctuation (e.g. mid-sentence barge-in cutoffs), stay `0`.
    """
    chunks = episode.get("chunks", [])
    n = len(chunks)
    mask = [0] * n
    i = 0
    while i < n:
        if chunks[i].get("output", {}).get("audio", {}).get("kind") == "silent":
            i += 1
            continue
        span_start = i
        while i < n and chunks[i].get("output", {}).get("audio", {}).get("kind") != "silent":
            i += 1
        span_end = i - 1
        last_txt_pos: Optional[int] = None
        for p in range(span_end, span_start - 1, -1):
            st = str(chunks[p].get("output", {}).get("spoken_text", "") or "").rstrip()
            if st:
                last_txt_pos = p
                break
        if last_txt_pos is not None:
            last_st = str(chunks[last_txt_pos].get("output", {}).get("spoken_text", "") or "").rstrip()
            if last_st and last_st[-1] in _SENTENCE_END_PUNCT:
                for p in range(last_txt_pos + 1, span_end + 1):
                    mask[p] = 1
                if i < n and chunks[i].get("output", {}).get("audio", {}).get("kind") == "silent":
                    mask[i] = 1
    return mask


def compute_rare_event_chunk_weights(
    episode: Dict[str, Any], rare_event_weight: float = 6.0
) -> List[float]:
    """Return per-chunk loss weights boosting rare duplex control & transition events.

    Boosts ONLY:
      1. `backchannel` spoken onset chunks AND their immediately following yield-to-silent chunk,
      2. `barge_in` yield onset chunks (first 1-3 silent chunks after user barge-in) + pivot start,
      3. `background_action` (`<|tool_call_start|>`) trigger chunks + `partial/final` arrival bursts,
      4. `<|duplex_silent|>` EOS transition chunks (`expected_eos_chunk`, `turn1_eos_chunk`, and
         silent span-end transition chunks after `。` — NEVER post-`。` `speech_cont` spoken tail chunks!),
      5. `idle_wait` silence chunks.
    """
    chunks = episode.get("chunks", [])
    w_rare = float(rare_event_weight)
    if w_rare <= 1.0:
        return [1.0] * len(chunks)

    ann = episode.get("annotations", {})
    family = episode.get("family", "")
    post_eos_mask = compute_post_sentence_end_mask(episode)

    boosted_indices = set()
    # 1. Backchannel spoken chunks + immediate yield-to-silent chunk
    bc_indices = {int(i) for i in ann.get("backchannel_chunk_indices", [])}
    for idx in bc_indices:
        boosted_indices.add(idx)
        boosted_indices.add(idx + 1)

    # 2. Barge-in yield onset chunks (first 1-3 silent chunks after user cut-in) + pivot start
    if family == "barge_in":
        for idx in ann.get("yield_silent_chunks", [])[:3]:
            boosted_indices.add(int(idx))
        if "assistant_yield_chunk" in ann:
            boosted_indices.add(int(ann["assistant_yield_chunk"]))
        if "pivot_start_chunk" in ann:
            boosted_indices.add(int(ann["pivot_start_chunk"]))

    # 3. Background action trigger chunks + async payload arrival onset chunks
    if "delegation_emit_chunk" in ann:
        boosted_indices.add(int(ann["delegation_emit_chunk"]))
    if "partial_arrival_chunk" in ann:
        boosted_indices.add(int(ann["partial_arrival_chunk"]))
    if "final_arrival_chunk" in ann:
        boosted_indices.add(int(ann["final_arrival_chunk"]))

    # 4. Turn-end `<|duplex_silent|>` EOS transition chunks ONLY (v7b fix: do NOT boost post-`。`
    #    `speech_cont` spoken tail chunks so mid-sentence `speech_text_decision_weight` stays balanced!).
    if ann.get("expected_eos_chunk") is not None:
        boosted_indices.add(int(ann["expected_eos_chunk"]))
    if ann.get("turn1_eos_chunk") is not None:
        boosted_indices.add(int(ann["turn1_eos_chunk"]))

    weights: List[float] = []
    for pos_i, ch_dict in enumerate(chunks):
        c_idx = int(ch_dict["chunk_index"])
        is_silent = ch_dict.get("output", {}).get("audio", {}).get("kind") == "silent"
        has_action = bool(ch_dict.get("output", {}).get("background_actions"))
        has_payload = bool(ch_dict.get("input", {}).get("external_payloads"))
        # Only boost the `<|duplex_silent|>` EOS transition chunk after `。`, NOT spoken `speech_cont` tail
        is_post_eos_silent = bool(post_eos_mask[pos_i]) and is_silent
        is_idle_wait_silent = (family == "idle_wait") and is_silent
        if c_idx in boosted_indices or has_action or has_payload or is_post_eos_silent or is_idle_wait_silent:
            weights.append(w_rare)
        else:
            weights.append(1.0)
    return weights


# ---------------------------------------------------------------------------
# Pure-Python deterministic lightweight tokenizer for synthetic dry-run mode
# ---------------------------------------------------------------------------

class SyntheticDuplexTokenizer:
    """Deterministic byte/control-token tokenizer for weight-free synthetic dry-run tests."""

    def __init__(self, tokens: Optional[DuplexControlTokens] = None, vocab_size: int = 256) -> None:
        self.control_tokens = tokens if tokens is not None else DuplexControlTokens()
        self.vocab_size = max(vocab_size, 64)
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        next_id = 4
        for tok in self.control_tokens.all_tokens():
            self.token_to_id[tok] = next_id
            self.id_to_token[next_id] = tok
            next_id += 1
        self._text_offset = next_id
        self._text_span = self.vocab_size - self._text_offset

    @property
    def silent_token_id(self) -> int:
        return self.token_to_id[self.control_tokens.silent_output]

    @property
    def speech_token_id(self) -> int:
        return self.token_to_id[self.control_tokens.speech_start]

    @property
    def output_start_id(self) -> int:
        return self.token_to_id[self.control_tokens.output_start]

    @property
    def bg_action_id(self) -> int:
        return self.token_to_id[self.control_tokens.background_action_start]

    def encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        ids: List[int] = []
        for ch in text:
            code = ord(ch)
            ids.append(self._text_offset + (code % self._text_span))
        return ids

    def encode_episode(
        self,
        episode: Dict[str, Any],
        codebook_size: int = DEFAULT_CODEBOOK_SIZE,
        rare_event_weight: float = 1.0,
    ) -> Dict[str, Any]:
        """Encode an episode into token IDs, supervision masks, decision indices, and speech targets."""
        tok = self.control_tokens
        input_ids: List[int] = [self.bos_id]
        labels: List[int] = [-100]
        label_weights: List[float] = [0.0]
        control_mask: List[int] = [0]

        decision_positions: List[int] = []
        decision_is_silent: List[int] = []
        decision_weights: List[float] = []
        spoken_hidden_positions: List[int] = []
        chunk_spoken_mask: List[int] = []
        chunk_target_codes: List[List[List[int]]] = []
        chunk_weights = compute_rare_event_chunk_weights(episode, rare_event_weight=rare_event_weight)

        # Optional compacted prefix (context only, unmasked labels=-100)
        for seg in episode.get("compacted_segments", []):
            prefix_ids = [self.token_to_id[tok.compacted_summary_start]] + self.encode_text(
                seg.get("rendered_summary", "")
            )
            input_ids.extend(prefix_ids)
            labels.extend([-100] * len(prefix_ids))
            label_weights.extend([0.0] * len(prefix_ids))
            control_mask.extend([0] * len(prefix_ids))

        for ch_w, ch_dict in zip(chunk_weights, episode["chunks"]):
            ch = DuplexChunk.from_dict(ch_dict)
            # Input side (context -> label = -100)
            in_ids = [
                self.token_to_id[tok.chunk_start],
                self.token_to_id[tok.input_start],
                self.token_to_id[tok.audio_in_placeholder],
                self.token_to_id[tok.audio_in_placeholder],
            ]
            if ch.input.user_text:
                in_ids.append(self.token_to_id[tok.user_text_start])
                in_ids.extend(self.encode_text(ch.input.user_text))
            if ch.input.context_text:
                in_ids.append(self.token_to_id[tok.context_text_start])
                in_ids.extend(self.encode_text(ch.input.context_text))
            for payload in ch.input.external_payloads:
                ptok = (
                    tok.external_partial_start
                    if payload.status.value == "partial"
                    else tok.external_final_start
                )
                in_ids.append(self.token_to_id[ptok])
                in_ids.extend(self.encode_text(f"[{payload.task_id}] {payload.content}"))
            in_ids.append(self.token_to_id[tok.output_start])

            input_ids.extend(in_ids)
            labels.extend([-100] * len(in_ids))
            label_weights.extend([0.0] * len(in_ids))
            control_mask.extend([0] * (len(in_ids) - 1) + [1])

            # Decision position: the `<|duplex_out|>` token predicts `<|duplex_silent|>` or `<|duplex_speech|>`
            decision_pos = len(input_ids) - 1
            is_silent = ch.output.audio.is_silent()
            decision_positions.append(decision_pos)
            decision_is_silent.append(1 if is_silent else 0)
            decision_weights.append(float(ch_w))

            # Output side (supervised!)
            out_ids: List[int] = []
            out_ctrl: List[int] = []
            if is_silent:
                out_ids.append(self.silent_token_id)
                out_ctrl.append(1)
                spoken_hidden_positions.append(decision_pos)
                chunk_spoken_mask.append(0)
                chunk_target_codes.append([[0] * CODEBOOKS_PER_FRAME for _ in range(AUDIO_OUT_FRAMES_PER_CHUNK)])
            else:
                out_ids.append(self.speech_token_id)
                out_ctrl.append(1)
                spoken_pos = len(input_ids)  # position of `<|duplex_speech|>` token
                spoken_hidden_positions.append(spoken_pos)
                spoken_toks = self.encode_text(ch.output.spoken_text)
                out_ids.extend(spoken_toks)
                out_ctrl.extend([0] * len(spoken_toks))
                chunk_spoken_mask.append(1)
                assert ch.output.audio.frames is not None
                chunk_target_codes.append(
                    [[int(c) % codebook_size for c in frame.codes] for frame in ch.output.audio.frames]
                )

            for action in ch.output.background_actions:
                out_ids.append(self.bg_action_id)
                out_ctrl.append(1)
                summary_toks = self.encode_text(action.compact_summary())
                out_ids.extend(summary_toks)
                out_ctrl.extend([1] * len(summary_toks))

            out_ids.append(self.token_to_id[tok.chunk_end])
            out_ctrl.append(0)

            input_ids.extend(out_ids)
            labels.extend(out_ids)
            label_weights.extend([float(ch_w)] * len(out_ids))
            control_mask.extend(out_ctrl)

        return {
            "episode_id": episode["episode_id"],
            "family": episode["family"],
            "input_ids": input_ids,
            "labels": labels,
            "label_weights": label_weights,
            "control_mask": control_mask,
            "decision_positions": decision_positions,
            "decision_is_silent": decision_is_silent,
            "decision_weights": decision_weights,
            "spoken_hidden_positions": spoken_hidden_positions,
            "chunk_spoken_mask": chunk_spoken_mask,
            "chunk_target_codes": chunk_target_codes,
        }


# Verified orthogonal trained special tokens inside frozen LFM3-Omni-2B embed_tokens/lm_head
# (pairwise max cosine similarity <= 0.32; avoids untrained duplicate slots 125033+ with sim=0.9987).
REAL_LFM3_CONTROL_TOKEN_MAP: Dict[str, str] = {
    "chunk_start": "<|mixed_start|>",
    "chunk_end": "<|mixed_end|>",
    "input_start": "<|im_start|>",
    "output_start": "<|im_end|>",
    "audio_in_placeholder": "<|audio|>",
    "user_text_start": "<|vision_start|>",
    "context_text_start": "<tools>",
    "compacted_summary_start": "</tools>",
    "external_partial_start": "<tool_response>",
    "external_final_start": "</tool_response>",
    "silent_output": "<|text_end|>",
    "speech_start": "<|vision_end|>",
    "background_action_start": "<|tool_call_start|>",
}


class RealLfm3DuplexTokenizer:
    """Real HuggingFace `LFM3-Omni-2B` tokenizer wired to frozen orthogonal control tokens.

    Preserves LFM3-Omni's native multimodal anchors:
      - `<|audio|>` (`audio_token_id=125031`): replaced in-place by real `AudioEncoder` embeddings.
      - `<|audio_start|>` (`audio_start_token_id=125012`): primes `DepthDecoder` before frame 0.
      - `<|audio_out|>` (`audio_out_token_id=125032`): replaced in-place by `get_audio_out_embeds`.
    """

    def __init__(
        self,
        hf_tokenizer: Any,
        omni_config: Any,
        tokens: Optional[DuplexControlTokens] = None,
        *,
        system_prompt: str = "",
        layout: str = "v3",
    ) -> None:
        if layout not in TOKEN_LAYOUT_MODES:
            raise ValueError(f"layout must be one of {TOKEN_LAYOUT_MODES}, got {layout!r}")
        self.hf_tokenizer = hf_tokenizer
        self.control_tokens = tokens if tokens is not None else DuplexControlTokens()
        self.system_prompt = str(system_prompt or "")
        self.layout = str(layout)
        vocab = hf_tokenizer.get_vocab()
        self.token_to_id: Dict[str, int] = {}
        for field_name, native_tok in REAL_LFM3_CONTROL_TOKEN_MAP.items():
            if native_tok not in vocab:
                raise KeyError(f"Expected native LFM3 token {native_tok!r} for {field_name} in tokenizer vocab")
            canon_str = getattr(self.control_tokens, field_name)
            self.token_to_id[canon_str] = int(vocab[native_tok])

        self.bos_id = int(getattr(omni_config.text_config, "bos_token_id", vocab.get("<|startoftext|>", 124894)))
        self.audio_in_id = int(omni_config.audio_token_id)
        self.audio_start_id = int(omni_config.audio_start_token_id)
        self.audio_out_id = int(omni_config.audio_out_token_id)
        self.audio_eos_code = int(omni_config.audio_eos_code)
        self.codebook_size = int(omni_config.codebook_size)
        # In `v4_compact` / `v6_onset_only`, `<|mixed_start|>` and `<|vision_end|>` form an unambiguous
        # 3-way decision with `<|text_end|>` (silent / spoken-with-text-burst / spoken-continuation).
        # In `v6_onset_only`, `<|mixed_end|>` (unused as a chunk wrapper in compact layouts; orthogonal
        # in frozen LFM3-Omni embeddings, max |cos_sim| <= 0.30) terminates mid-span phrase bursts
        # WITHOUT firing `<|audio_start|>`, reserving `<|audio_start|>` strictly for span onset.
        self.speech_text_token_id = int(vocab["<|mixed_start|>"])
        self.speech_cont_token_id = int(vocab["<|vision_end|>"])
        self.mid_text_end_token_id = int(vocab["<|mixed_end|>"])
        self.placeholder_ids = [
            int(getattr(omni_config, k))
            for k in ("audio_token_id", "audio_out_token_id", "image_token_id", "video_token_id")
            if getattr(omni_config, k, None) is not None
        ]

    @property
    def silent_token_id(self) -> int:
        return self.token_to_id[self.control_tokens.silent_output]

    @property
    def speech_token_id(self) -> int:
        return self.token_to_id[self.control_tokens.speech_start]

    @property
    def output_start_id(self) -> int:
        return self.token_to_id[self.control_tokens.output_start]

    @property
    def bg_action_id(self) -> int:
        return self.token_to_id[self.control_tokens.background_action_start]

    @property
    def chunk_start_id(self) -> int:
        return self.token_to_id[self.control_tokens.chunk_start]

    @property
    def chunk_end_id(self) -> int:
        return self.token_to_id[self.control_tokens.chunk_end]

    @property
    def input_start_id(self) -> int:
        return self.token_to_id[self.control_tokens.input_start]

    def encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        return [int(t) for t in self.hf_tokenizer.encode(text, add_special_tokens=False)]

    def decode_text(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        return str(self.hf_tokenizer.decode(list(token_ids), skip_special_tokens=True))

    def encode_compacted_prefix(self, episode: Dict[str, Any]) -> List[int]:
        tok = self.control_tokens
        ids: List[int] = [self.bos_id]
        if self.system_prompt:
            ids.extend(self.encode_text(self.system_prompt))
        for seg in episode.get("compacted_segments", []):
            ids.append(self.token_to_id[tok.compacted_summary_start])
            ids.extend(self.encode_text(seg.get("rendered_summary", "")))
        return ids

    def encode_chunk_input_ids(self, ch: DuplexChunk) -> Tuple[List[int], List[int]]:
        """Encode one 160 ms chunk's input tokens and return (ids, relative_audio_in_positions)."""
        tok = self.control_tokens
        if self.layout in ("v4_compact", "v6_onset_only"):
            in_ids = [
                self.input_start_id,
                self.audio_in_id,
                self.audio_in_id,
            ]
            rel_audio_pos = [1, 2]
        else:
            in_ids = [
                self.chunk_start_id,
                self.input_start_id,
                self.audio_in_id,
                self.audio_in_id,
            ]
            rel_audio_pos = [2, 3]
        if ch.input.user_text:
            in_ids.append(self.token_to_id[tok.user_text_start])
            in_ids.extend(self.encode_text(ch.input.user_text))
        if ch.input.context_text:
            in_ids.append(self.token_to_id[tok.context_text_start])
            in_ids.extend(self.encode_text(ch.input.context_text))
        for payload in ch.input.external_payloads:
            ptok = (
                tok.external_partial_start
                if payload.status.value == "partial"
                else tok.external_final_start
            )
            in_ids.append(self.token_to_id[ptok])
            in_ids.extend(self.encode_text(f"[{payload.task_id}] {payload.content}"))
        in_ids.append(self.output_start_id)
        return in_ids, rel_audio_pos

    def encode_episode(
        self,
        episode: Dict[str, Any],
        codebook_size: Optional[int] = None,
        rare_event_weight: float = 1.0,
    ) -> Dict[str, Any]:
        """Encode a full episode with real LFM3 tokens, audio_in slots, and 2-frame audio_out slots."""
        cb_cap = self.audio_eos_code if codebook_size is None else min(int(codebook_size), self.audio_eos_code)
        prefix_ids = self.encode_compacted_prefix(episode)
        input_ids: List[int] = list(prefix_ids)
        labels: List[int] = [-100] * len(prefix_ids)
        label_weights: List[float] = [0.0] * len(prefix_ids)
        control_mask: List[int] = [0] * len(prefix_ids)

        audio_in_positions: List[int] = []
        audio_out_positions: List[int] = []
        audio_out_codes: List[List[int]] = []

        decision_positions: List[int] = []
        decision_is_silent: List[int] = []
        decision_targets: List[int] = []
        decision_weights: List[float] = []
        spoken_hidden_positions: List[int] = []
        spoken_frame_hidden_positions: List[List[int]] = []
        chunk_spoken_mask: List[int] = []
        chunk_target_codes: List[List[List[int]]] = []
        chunk_weights = compute_rare_event_chunk_weights(episode, rare_event_weight=rare_event_weight)
        post_sentence_end_mask = compute_post_sentence_end_mask(episode)
        is_compact = self.layout in ("v4_compact", "v6_onset_only")
        is_v6 = self.layout == "v6_onset_only"

        prev_ch_w = 1.0
        prev_was_spoken = False
        for c_i, (ch_w, ch_dict) in enumerate(zip(chunk_weights, episode["chunks"])):
            ch = DuplexChunk.from_dict(ch_dict)
            base_pos = len(input_ids)
            in_ids, rel_audio_pos = self.encode_chunk_input_ids(ch)
            audio_in_positions.extend(base_pos + p for p in rel_audio_pos)

            input_ids.extend(in_ids)
            if is_compact and c_i > 0:
                # Supervise `<|im_start|>` at chunk boundaries (0 extra tokens): acts as the exact
                # negative class vs `<|tool_call_start|>` AND terminates background action summaries.
                labels.extend([self.input_start_id] + [-100] * (len(in_ids) - 1))
                label_weights.extend([float(prev_ch_w)] + [0.0] * (len(in_ids) - 1))
                control_mask.extend([1] + [0] * max(0, len(in_ids) - 2) + [1])
            else:
                labels.extend([-100] * len(in_ids))
                label_weights.extend([0.0] * len(in_ids))
                control_mask.extend([0] * (len(in_ids) - 1) + [1])

            decision_pos = len(input_ids) - 1
            is_silent = ch.output.audio.is_silent()
            has_text = bool(ch.output.spoken_text)
            decision_positions.append(decision_pos)
            decision_is_silent.append(1 if is_silent else 0)
            if is_compact:
                decision_targets.append(0 if is_silent else (1 if has_text else 2))
            else:
                decision_targets.append(0 if is_silent else 1)
            decision_weights.append(float(ch_w))

            out_ids: List[int] = []
            out_labels: List[int] = []
            out_weights: List[float] = []
            out_ctrl: List[int] = []

            if is_silent:
                out_ids.append(self.silent_token_id)
                out_labels.append(self.silent_token_id)
                out_weights.append(float(ch_w))
                out_ctrl.append(1)
                spoken_hidden_positions.append(decision_pos)
                spoken_frame_hidden_positions.append([decision_pos, decision_pos])
                chunk_spoken_mask.append(0)
                chunk_target_codes.append([[0] * CODEBOOKS_PER_FRAME for _ in range(AUDIO_OUT_FRAMES_PER_CHUNK)])
                prev_was_spoken = False
            elif is_compact and not has_text:
                # Compact spoken continuation: `<|duplex_speech_cont|>` -> 2 audio frames directly!
                # Zero `<|audio_start|>` reset, keeping prev `frame[0]` and `frame[1]` inside ShortConv(k=7).
                out_ids.append(self.speech_cont_token_id)
                out_labels.append(self.speech_cont_token_id)
                out_weights.append(float(ch_w))
                out_ctrl.append(1)
                spoken_pos = len(input_ids)
                spoken_hidden_positions.append(spoken_pos)
                pos_pred_f0 = len(input_ids) + len(out_ids) - 1

                assert ch.output.audio.frames is not None and len(ch.output.audio.frames) == AUDIO_OUT_FRAMES_PER_CHUNK
                clean_frames: List[List[int]] = []
                frame_pred_positions: List[int] = []
                for f_idx, frame in enumerate(ch.output.audio.frames):
                    pred_pos = pos_pred_f0 if f_idx == 0 else (len(input_ids) + len(out_ids) - 1)
                    frame_pred_positions.append(pred_pos)
                    codes_f = [max(0, min(int(c), cb_cap - 1)) for c in frame.codes]
                    clean_frames.append(codes_f)
                    slot_pos = len(input_ids) + len(out_ids)
                    audio_out_positions.append(slot_pos)
                    audio_out_codes.append(codes_f)
                    out_ids.append(self.audio_out_id)
                    out_labels.append(-100)
                    out_weights.append(0.0)
                    out_ctrl.append(0)

                spoken_frame_hidden_positions.append(frame_pred_positions)
                chunk_spoken_mask.append(1)
                chunk_target_codes.append(clean_frames)
                prev_was_spoken = True
            else:
                dec_tok = self.speech_text_token_id if is_compact else self.speech_token_id
                out_ids.append(dec_tok)
                out_labels.append(dec_tok)
                out_weights.append(float(ch_w))
                out_ctrl.append(1)
                spoken_pos = len(input_ids)
                spoken_hidden_positions.append(spoken_pos)

                if ch.output.spoken_text:
                    st_ids = self.encode_text(ch.output.spoken_text)
                    out_ids.extend(st_ids)
                    out_labels.extend(st_ids)
                    out_weights.extend([float(ch_w)] * len(st_ids))
                    out_ctrl.extend([0] * len(st_ids))

                # Text-to-audio transition delimiter before 2 `<|audio_out|>` frame slots (160 ms):
                # In `v6_onset_only`, `<|audio_start|>` fires STRICTLY on span onset (`not prev_was_spoken`),
                # while mid-span phrase bursts close with orthogonal `<|mixed_end|>` so DepthDecoder is
                # never reset to utterance-onset prosody mid-sentence (aligned to LFM3-Omni interleaved mode).
                text_end_delim = (
                    self.mid_text_end_token_id if (is_v6 and prev_was_spoken) else self.audio_start_id
                )
                out_ids.append(text_end_delim)
                out_labels.append(text_end_delim)
                out_weights.append(float(ch_w))
                out_ctrl.append(1)
                pos_pred_f0 = len(input_ids) + len(out_ids) - 1

                assert ch.output.audio.frames is not None and len(ch.output.audio.frames) == AUDIO_OUT_FRAMES_PER_CHUNK
                clean_frames = []
                frame_pred_positions = []
                for f_idx, frame in enumerate(ch.output.audio.frames):
                    pred_pos = pos_pred_f0 if f_idx == 0 else (len(input_ids) + len(out_ids) - 1)
                    frame_pred_positions.append(pred_pos)
                    codes_f = [max(0, min(int(c), cb_cap - 1)) for c in frame.codes]
                    clean_frames.append(codes_f)
                    slot_pos = len(input_ids) + len(out_ids)
                    audio_out_positions.append(slot_pos)
                    audio_out_codes.append(codes_f)
                    out_ids.append(self.audio_out_id)
                    out_labels.append(-100)  # DepthDecoder supervises speech codes, not lm_head
                    out_weights.append(0.0)
                    out_ctrl.append(0)

                spoken_frame_hidden_positions.append(frame_pred_positions)
                chunk_spoken_mask.append(1)
                chunk_target_codes.append(clean_frames)
                prev_was_spoken = True

            for action in ch.output.background_actions:
                # Boost rare `<|duplex_bg_action|>` trigger token extra (3x chunk weight) and
                # its compact action payload (2x chunk weight in compact layouts, 1.5x in v3) so
                # `tool[...]` vs `delegate[...]` kind tokens are learned crisply.
                act_trigger_w = float(ch_w) * (3.0 if rare_event_weight > 1.0 else 1.0)
                act_body_w = float(ch_w) * ((2.0 if is_compact else 1.5) if rare_event_weight > 1.0 else 1.0)
                out_ids.append(self.bg_action_id)
                out_labels.append(self.bg_action_id)
                out_weights.append(act_trigger_w)
                out_ctrl.append(1)
                summary_toks = self.encode_text(action.compact_summary())
                out_ids.extend(summary_toks)
                out_labels.extend(summary_toks)
                out_weights.extend([act_body_w] * len(summary_toks))
                out_ctrl.extend([1] * len(summary_toks))

            if not is_compact:
                out_ids.append(self.chunk_end_id)
                out_labels.append(self.chunk_end_id)
                out_weights.append(float(ch_w))
                out_ctrl.append(1)

            input_ids.extend(out_ids)
            labels.extend(out_labels)
            label_weights.extend(out_weights)
            control_mask.extend(out_ctrl)
            prev_ch_w = float(ch_w)

        return {
            "episode_id": episode["episode_id"],
            "family": episode["family"],
            "layout": self.layout,
            "audio_in_wav": episode.get("audio_in_wav"),
            "input_ids": input_ids,
            "labels": labels,
            "label_weights": label_weights,
            "control_mask": control_mask,
            "audio_in_positions": audio_in_positions,
            "audio_out_positions": audio_out_positions,
            "audio_out_codes": audio_out_codes,
            "decision_positions": decision_positions,
            "decision_is_silent": decision_is_silent,
            "decision_targets": decision_targets,
            "decision_weights": decision_weights,
            "post_sentence_end_mask": post_sentence_end_mask,
            "spoken_hidden_positions": spoken_hidden_positions,
            "spoken_frame_hidden_positions": spoken_frame_hidden_positions,
            "chunk_spoken_mask": chunk_spoken_mask,
            "chunk_target_codes": chunk_target_codes,
        }


# ---------------------------------------------------------------------------
# PyTorch runtime & A/B arm implementations (only loaded when torch is present)
# ---------------------------------------------------------------------------

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    if HAS_SAFETENSORS:
        from safetensors.torch import load_file as load_safetensors
        from safetensors.torch import save_file as save_safetensors

    def _get_subattr(module: nn.Module, dotted: str) -> Tuple[nn.Module, str, nn.Module]:
        parts = dotted.split(".")
        owner = module
        for p in parts[:-1]:
            owner = getattr(owner, p)
        return owner, parts[-1], getattr(owner, parts[-1])

    class MergeableLoRALinear(nn.Module):
        """Single-pass `T=1` mergeable LoRA wrapper over a frozen `nn.Linear`."""

        def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.in_features = base.in_features
            self.out_features = base.out_features
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scale = float(alpha) / float(rank)
            self.lora_a = nn.Parameter(
                torch.randn(rank, self.in_features, dtype=torch.float32)
                * (1.0 / math.sqrt(self.in_features))
            )
            self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32))
            self._merged = False
            self._enabled = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.base(x)
            if self._merged or not self._enabled:
                return y
            xf = x.to(torch.float32)
            delta = F.linear(F.linear(xf, self.lora_a), self.lora_b) * self.scale
            return y + delta.to(y.dtype)

        @torch.no_grad()
        def merge_into_base(self) -> None:
            """Fold `scale * lora_b @ lora_a` directly into `base.weight` for zero-overhead T=1."""
            if self._merged:
                return
            delta = (self.lora_b @ self.lora_a) * self.scale
            self.base.weight.add_(delta.to(dtype=self.base.weight.dtype, device=self.base.weight.device))
            self._merged = True

        @torch.no_grad()
        def unmerge_from_base(self) -> None:
            if not self._merged:
                return
            delta = (self.lora_b @ self.lora_a) * self.scale
            self.base.weight.sub_(delta.to(dtype=self.base.weight.dtype, device=self.base.weight.device))
            self._merged = False

    def _discover_depth_lora_targets(depth_decoder: nn.Module) -> List[str]:
        """Return dotted paths of mergeable linear projections inside `DepthDecoder`."""
        targets: List[str] = []
        if hasattr(depth_decoder, "depth_linear") and isinstance(
            getattr(depth_decoder, "depth_linear"), (nn.Linear, MergeableLoRALinear)
        ):
            targets.append("depth_linear")
        if hasattr(depth_decoder, "model") and hasattr(depth_decoder.model, "layers"):
            layer_types = getattr(
                getattr(depth_decoder.model, "config", None),
                "layer_types",
                ["full_attention"] * len(depth_decoder.model.layers),
            )
            for l_idx in range(len(depth_decoder.model.layers)):
                ltype = layer_types[l_idx] if l_idx < len(layer_types) else "full_attention"
                for proj_name in _layer_proj_names(ltype):
                    targets.append(f"model.layers.{l_idx}.{proj_name}")
        elif hasattr(depth_decoder, "proj") and isinstance(
            getattr(depth_decoder, "proj"), (nn.Linear, MergeableLoRALinear)
        ):
            targets.append("proj")
        return targets

    class DuplexT1LoRAModel(nn.Module):
        """Arm A (ADR-0017 default): single-pass `T=1` all-layer mergeable LoRA over frozen LFM3.

        Optionally attaches mergeable LoRA to `DepthDecoder`'s linear projections when
        `depth_lora_rank > 0` (merges cleanly into base weights at load time for zero runtime penalty).
        """

        def __init__(
            self,
            language_model: nn.Module,
            lm_head: Optional[nn.Module],
            *,
            rank: int = 16,
            alpha: float = 32.0,
            depth_decoder: Optional[nn.Module] = None,
            depth_lora_rank: int = 0,
            depth_lora_alpha: Optional[float] = None,
            system_prompt: str = "",
            layout: str = "v3",
            base_model_name: str = "LiquidAI/LFM3-Omni-2B",
            init_adapter: Optional[str] = None,
        ) -> None:
            super().__init__()
            self.language_model = language_model
            self.lm_head = lm_head
            self.depth_decoder = depth_decoder
            self.text_config = language_model.config
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.depth_lora_rank = int(depth_lora_rank)
            if self.depth_lora_rank > 0:
                self.depth_lora_alpha = (
                    float(depth_lora_alpha)
                    if (depth_lora_alpha is not None and float(depth_lora_alpha) > 0.0)
                    else float(2.0 * self.depth_lora_rank)
                )
            else:
                self.depth_lora_alpha = 0.0
            self.system_prompt = str(system_prompt or "")
            self.layout = str(layout or "v3")
            self.base_model_name = base_model_name
            self.init_adapter = init_adapter

            for p in self.language_model.parameters():
                p.requires_grad_(False)
            if self.lm_head is not None:
                for p in self.lm_head.parameters():
                    p.requires_grad_(False)
            if self.depth_decoder is not None:
                for p in self.depth_decoder.parameters():
                    p.requires_grad_(False)

            device = next(self.language_model.parameters()).device
            self.loras: Dict[int, Dict[str, MergeableLoRALinear]] = {}
            num_layers = int(self.text_config.num_hidden_layers)
            for l in range(num_layers):
                layer = self.language_model.layers[l]
                ltype = self.text_config.layer_types[l]
                layer_map: Dict[str, MergeableLoRALinear] = {}
                for proj_name in _layer_proj_names(ltype):
                    owner, attr, mod = _get_subattr(layer, proj_name)
                    base = mod.base if isinstance(mod, MergeableLoRALinear) else mod
                    wrapped = MergeableLoRALinear(base, rank=self.rank, alpha=self.alpha).to(device=device)
                    setattr(owner, attr, wrapped)
                    layer_map[proj_name] = wrapped
                self.loras[l] = layer_map

            self.depth_loras: Dict[str, MergeableLoRALinear] = {}
            if self.depth_decoder is not None and self.depth_lora_rank > 0:
                dd_device = next(self.depth_decoder.parameters()).device
                for target_path in _discover_depth_lora_targets(self.depth_decoder):
                    owner, attr, mod = _get_subattr(self.depth_decoder, target_path)
                    base = mod.base if isinstance(mod, MergeableLoRALinear) else mod
                    wrapped = MergeableLoRALinear(
                        base, rank=self.depth_lora_rank, alpha=self.depth_lora_alpha
                    ).to(device=dd_device)
                    setattr(owner, attr, wrapped)
                    self.depth_loras[target_path] = wrapped

            if init_adapter:
                self.load_adapter_weights(init_adapter)

        def trainable_parameters(self) -> List[nn.Parameter]:
            params: List[nn.Parameter] = []
            for lmap in self.loras.values():
                for lora in lmap.values():
                    params.append(lora.lora_a)
                    params.append(lora.lora_b)
            for lora in self.depth_loras.values():
                params.append(lora.lora_a)
                params.append(lora.lora_b)
            return params

        def _set_lora_enabled(self, enabled: bool) -> None:
            for lmap in self.loras.values():
                for lora in lmap.values():
                    lora._enabled = bool(enabled)
            for lora in self.depth_loras.values():
                lora._enabled = bool(enabled)

        def forward_hidden(
            self,
            input_ids: Optional[torch.Tensor] = None,
            *,
            inputs_embeds: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_values: Any = None,
            use_checkpointing: bool = False,
        ) -> torch.Tensor:
            if inputs_embeds is None:
                assert input_ids is not None
                x = self.language_model.embed_tokens(input_ids)
            else:
                x = inputs_embeds
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            seq_len = x.shape[1]
            position_ids = (
                torch.arange(seq_len, device=x.device, dtype=torch.long) + past_seen
            ).unsqueeze(0)
            masks = self.language_model.create_masks_for_generate(
                config=self.text_config,
                inputs_embeds=x,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
            pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            for ltype in self.language_model.rotary_emb.layer_types:
                pos_embs[ltype] = self.language_model.rotary_emb(x, position_ids, layer_type=ltype)

            for l in range(int(self.text_config.num_hidden_layers)):
                layer = self.language_model.layers[l]
                ltype = self.text_config.layer_types[l]
                if use_checkpointing and past_key_values is None:
                    def _layer_fn(inp: torch.Tensor, _layer: nn.Module = layer, _lt: str = ltype) -> torch.Tensor:
                        return _layer(
                            inp,
                            position_embeddings=pos_embs.get(_lt),
                            attention_mask=masks.get(_lt),
                            position_ids=position_ids,
                            past_key_values=None,
                        )

                    x = grad_checkpoint(_layer_fn, x, use_reentrant=False)
                else:
                    x = layer(
                        x,
                        position_embeddings=pos_embs.get(ltype),
                        attention_mask=masks.get(ltype),
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                    )
            return self.language_model.embedding_norm(x)

        @torch.no_grad()
        def forward_stock_hidden(
            self,
            input_ids: Optional[torch.Tensor] = None,
            *,
            inputs_embeds: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            """Compute frozen `T=1` stock hidden states (for retention KL anchor)."""
            prev_states: List[Tuple[MergeableLoRALinear, bool]] = []
            for lmap in self.loras.values():
                for lora in lmap.values():
                    prev_states.append((lora, lora._enabled))
                    lora._enabled = False
            try:
                return self.forward_hidden(input_ids=input_ids, inputs_embeds=inputs_embeds).detach()
            finally:
                for lora, prev in prev_states:
                    lora._enabled = prev

        def project_logits(self, normed_hidden: torch.Tensor) -> torch.Tensor:
            if self.lm_head is not None:
                return self.lm_head(normed_hidden)
            return F.linear(normed_hidden, self.language_model.embed_tokens.weight)

        def merge_into_base(self) -> None:
            for lmap in self.loras.values():
                for lora in lmap.values():
                    lora.merge_into_base()
            for lora in self.depth_loras.values():
                lora.merge_into_base()

        def unmerge_from_base(self) -> None:
            for lmap in self.loras.values():
                for lora in lmap.values():
                    lora.unmerge_from_base()
            for lora in self.depth_loras.values():
                lora.unmerge_from_base()

        def unwrap_from_base(self) -> None:
            """Unmerge and restore all wrapped LM and DepthDecoder modules back to raw `nn.Linear`."""
            self.unmerge_from_base()
            for l, lmap in self.loras.items():
                layer = self.language_model.layers[l]
                for proj_name, wrapped in lmap.items():
                    owner, attr, _ = _get_subattr(layer, proj_name)
                    setattr(owner, attr, wrapped.base)
            if self.depth_decoder is not None:
                for target_path, wrapped in self.depth_loras.items():
                    owner, attr, _ = _get_subattr(self.depth_decoder, target_path)
                    setattr(owner, attr, wrapped.base)

        def export_state_dict(self) -> Dict[str, torch.Tensor]:
            sd: Dict[str, torch.Tensor] = {}
            for l, lmap in self.loras.items():
                for proj_name, lora in lmap.items():
                    pfx = f"layers.{l}.{proj_name}"
                    sd[f"{pfx}.lora_a"] = lora.lora_a.detach().to(device="cpu", dtype=torch.float32).contiguous()
                    sd[f"{pfx}.lora_b"] = lora.lora_b.detach().to(device="cpu", dtype=torch.float32).contiguous()
            for target_path, lora in self.depth_loras.items():
                pfx = f"depth_decoder.{target_path}"
                sd[f"{pfx}.lora_a"] = lora.lora_a.detach().to(device="cpu", dtype=torch.float32).contiguous()
                sd[f"{pfx}.lora_b"] = lora.lora_b.detach().to(device="cpu", dtype=torch.float32).contiguous()
            return sd

        def load_state_dict_tensors(self, sd: Dict[str, torch.Tensor]) -> int:
            device = next(self.language_model.parameters()).device
            loaded = 0
            for l, lmap in self.loras.items():
                for proj_name, lora in lmap.items():
                    candidates_a = (
                        f"layers.{l}.{proj_name}.lora_a",
                        f"model.language_model.layers.{l}.{proj_name}.lora_A",
                        f"base_model.model.language_model.layers.{l}.{proj_name}.lora_A.weight",
                        f"base_model.model.layers.{l}.{proj_name}.lora_A.weight",
                    )
                    candidates_b = (
                        f"layers.{l}.{proj_name}.lora_b",
                        f"model.language_model.layers.{l}.{proj_name}.lora_B",
                        f"base_model.model.language_model.layers.{l}.{proj_name}.lora_B.weight",
                        f"base_model.model.layers.{l}.{proj_name}.lora_B.weight",
                    )
                    ka = next((k for k in candidates_a if k in sd), None)
                    kb = next((k for k in candidates_b if k in sd), None)
                    if ka is not None and kb is not None:
                        ta, tb = sd[ka], sd[kb]
                        if tuple(ta.shape) == tuple(lora.lora_a.shape) and tuple(tb.shape) == tuple(lora.lora_b.shape):
                            with torch.no_grad():
                                lora.lora_a.copy_(ta.to(device=device, dtype=torch.float32))
                                lora.lora_b.copy_(tb.to(device=device, dtype=torch.float32))
                            loaded += 1
            if self.depth_decoder is not None and self.depth_loras:
                dd_device = next(self.depth_decoder.parameters()).device
                for target_path, lora in self.depth_loras.items():
                    candidates_a = (
                        f"depth_decoder.{target_path}.lora_a",
                        f"model.depth_decoder.{target_path}.lora_A",
                    )
                    candidates_b = (
                        f"depth_decoder.{target_path}.lora_b",
                        f"model.depth_decoder.{target_path}.lora_B",
                    )
                    ka = next((k for k in candidates_a if k in sd), None)
                    kb = next((k for k in candidates_b if k in sd), None)
                    if ka is not None and kb is not None:
                        ta, tb = sd[ka], sd[kb]
                        if tuple(ta.shape) == tuple(lora.lora_a.shape) and tuple(tb.shape) == tuple(lora.lora_b.shape):
                            with torch.no_grad():
                                lora.lora_a.copy_(ta.to(device=dd_device, dtype=torch.float32))
                                lora.lora_b.copy_(tb.to(device=dd_device, dtype=torch.float32))
                            loaded += 1
            return loaded

        def load_adapter_weights(self, adapter_path: Union[str, Path]) -> int:
            if not HAS_SAFETENSORS:
                raise RuntimeError("safetensors is required to load adapter weights")
            p = Path(adapter_path)
            if p.is_dir():
                w_path = p / "adapter.safetensors"
                if not w_path.is_file():
                    w_path = p / "adapter_model.safetensors"
            else:
                w_path = p
            sd = load_safetensors(str(w_path))
            return self.load_state_dict_tensors(sd)

        def save_adapter(
            self, out_dir: Union[str, Path], contract: DuplexContract
        ) -> DuplexAdapterConfig:
            if not HAS_SAFETENSORS:
                raise RuntimeError("safetensors is required to export adapter weights")
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            weights_path = out / "adapter.safetensors"
            save_safetensors(self.export_state_dict(), str(weights_path))
            sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
            cfg = DuplexAdapterConfig(
                arm="t1_lora",
                loop_depth=1,
                experimental_loop=False,
                mergeable=True,
                loop_scope="none",
                layout=self.layout,
                base_model=self.base_model_name,
                hidden_size=int(self.text_config.hidden_size),
                num_hidden_layers=int(self.text_config.num_hidden_layers),
                lora_rank=self.rank,
                lora_alpha=self.alpha,
                depth_lora_rank=self.depth_lora_rank if self.depth_loras else 0,
                depth_lora_alpha=self.depth_lora_alpha if self.depth_loras else 0.0,
                system_prompt=self.system_prompt,
                weights_file="adapter.safetensors",
                weights_sha256=sha,
                loop_config_file=None,
                init_adapter=self.init_adapter,
                control_tokens=contract.control_tokens.to_dict(),
            )
            cfg.validate()
            (out / "duplex_adapter_config.json").write_text(
                json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            contract.write_json_file(out / "contract.json")
            return cfg

    # -----------------------------------------------------------------------
    # Tiny LFM3-compatible synthetic backbone for `--dry-run-synthetic`
    # -----------------------------------------------------------------------

    class _SyntheticConfig:
        def __init__(
            self,
            hidden_size: int = 64,
            intermediate_size: int = 128,
            num_hidden_layers: int = 4,
            vocab_size: int = 256,
            codebook_size: int = 64,
        ) -> None:
            self.hidden_size = hidden_size
            self.intermediate_size = intermediate_size
            self.num_hidden_layers = num_hidden_layers
            self.vocab_size = vocab_size
            self.codebook_size = codebook_size
            self.layer_types = [
                "conv" if (i % 2 == 0) else "full_attention" for i in range(num_hidden_layers)
            ]

    class _SyntheticConvBlock(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.in_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out_proj(F.silu(self.in_proj(x)))

    class _SyntheticAttnBlock(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.scale = 1.0 / math.sqrt(hidden_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            seq_len = x.shape[1]
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            causal = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=scores.dtype),
                diagonal=1,
            )
            attn = torch.softmax(scores + causal, dim=-1)
            return self.o_proj(torch.matmul(attn, v))

    class _SyntheticFFN(nn.Module):
        def __init__(self, hidden_size: int, intermediate_size: int) -> None:
            super().__init__()
            self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)
            self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class _SyntheticLayer(nn.Module):
        def __init__(self, hidden_size: int, intermediate_size: int, layer_type: str) -> None:
            super().__init__()
            self.layer_type = layer_type
            self.norm1 = nn.LayerNorm(hidden_size)
            self.norm2 = nn.LayerNorm(hidden_size)
            if layer_type == "conv":
                self.conv = _SyntheticConvBlock(hidden_size)
            else:
                self.self_attn = _SyntheticAttnBlock(hidden_size)
            self.feed_forward = _SyntheticFFN(hidden_size, intermediate_size)

        def forward(
            self,
            x: torch.Tensor,
            *,
            position_embeddings: Any = None,
            attention_mask: Any = None,
            position_ids: Any = None,
            past_key_values: Any = None,
        ) -> torch.Tensor:
            h = self.norm1(x)
            if self.layer_type == "conv":
                x = x + self.conv(h)
            else:
                x = x + self.self_attn(h)
            return x + self.feed_forward(self.norm2(x))

    class _SyntheticRotaryEmb(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.layer_types = ["full_attention"]
            self.hidden_size = hidden_size

        def forward(
            self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str = "full_attention"
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            cos = torch.ones_like(x)
            sin = torch.zeros_like(x)
            return cos, sin

    class SyntheticLanguageModel(nn.Module):
        """Drop-in minimal LFM3 language_model matching `LoopedLfm3Model` and `DuplexT1LoRAModel`."""

        def __init__(self, config: _SyntheticConfig) -> None:
            super().__init__()
            self.config = config
            self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
            self.layers = nn.ModuleList(
                [
                    _SyntheticLayer(config.hidden_size, config.intermediate_size, ltype)
                    for ltype in config.layer_types
                ]
            )
            self.embedding_norm = nn.LayerNorm(config.hidden_size)
            self.rotary_emb = _SyntheticRotaryEmb(config.hidden_size)

        def create_masks_for_generate(
            self,
            *,
            config: Any,
            inputs_embeds: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            past_key_values: Any,
            position_ids: torch.Tensor,
        ) -> Dict[str, Optional[torch.Tensor]]:
            return {"conv": None, "full_attention": None}

    class SyntheticDepthDecoder(nn.Module):
        """Frozen 12-codebook x 2-frame DepthDecoder stub for synthetic dry-run tests."""

        def __init__(self, hidden_size: int, codebook_size: int) -> None:
            super().__init__()
            self.codebook_size = codebook_size
            self.proj = nn.Linear(
                hidden_size,
                AUDIO_OUT_FRAMES_PER_CHUNK * CODEBOOKS_PER_FRAME * codebook_size,
                bias=False,
            )

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            # hidden: [N_chunks, H] -> [N_chunks, 2, 12, codebook_size]
            logits = self.proj(hidden)
            return logits.view(
                hidden.shape[0],
                AUDIO_OUT_FRAMES_PER_CHUNK,
                CODEBOOKS_PER_FRAME,
                self.codebook_size,
            )

    class SyntheticLfm3Omni(nn.Module):
        """Complete frozen synthetic LFM3-Omni stub (AudioEncoder + Codec + DepthDecoder + LM)."""

        def __init__(self, config: Optional[_SyntheticConfig] = None) -> None:
            super().__init__()
            self.config = config if config is not None else _SyntheticConfig()
            self.audio_encoder = nn.Linear(16, self.config.hidden_size)
            self.codec = nn.Linear(self.config.hidden_size, 16)
            self.language_model = SyntheticLanguageModel(self.config)
            self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
            self.depth_decoder = SyntheticDepthDecoder(self.config.hidden_size, self.config.codebook_size)
            for p in self.parameters():
                p.requires_grad_(False)

    # -----------------------------------------------------------------------
    # Joint Duplex Loss with exact `<|duplex_silent|>` DepthDecoder masking
    # -----------------------------------------------------------------------

    def compute_duplex_losses(
        *,
        normed_hidden: torch.Tensor,
        lm_logits: torch.Tensor,
        labels: torch.Tensor,
        decision_positions: Sequence[int],
        decision_is_silent: Sequence[int],
        silent_token_id: int,
        speech_token_id: int,
        spoken_hidden_positions: Sequence[int],
        chunk_spoken_mask: Sequence[int],
        chunk_target_codes: torch.Tensor,
        depth_decoder: Optional[nn.Module] = None,
        spoken_frame_hidden_positions: Optional[Sequence[Sequence[int]]] = None,
        label_weights: Optional[Sequence[float]] = None,
        decision_weights: Optional[Sequence[float]] = None,
        decision_targets: Optional[Sequence[int]] = None,
        decision_token_ids: Optional[Sequence[int]] = None,
        speech_text_decision_weight: float = 1.0,
        post_sentence_end_mask: Optional[Sequence[int]] = None,
        stock_logits: Optional[torch.Tensor] = None,
        lam_control: float = 1.0,
        lam_silence: float = 1.5,
        lam_speech: float = 1.0,
        lam_retention: float = 0.1,
    ) -> Dict[str, torch.Tensor]:
        """Compute joint duplex loss with strict zero-gradient masking on silent chunks.

        - `control_text_ce`: causal next-token CE over supervised output tokens (`labels != -100`),
          optionally weighted per token by `label_weights` (rare-event weighting).
        - `silence_decision_loss`: explicit 2-way CE over `[silent_token_id, speech_token_id]`
          at every chunk's `<|duplex_out|>` decision step, optionally weighted by `decision_weights`.
        - `depth_speech_loss`: 12-codebook x 2-frame DepthDecoder CE evaluated ONLY on chunks
          where `chunk_spoken_mask[i] == 1`. Chunks where `chunk_spoken_mask[i] == 0`
          (`<|duplex_silent|>`) are NEVER passed through `depth_decoder` and contribute
          exact `0.0` loss and `0.0` gradient! Supports both `SyntheticDepthDecoder` and
          real `Lfm3OmniDepthDecoder` (native MaskGIT 12-codebook CE).
        - `retention_kl`: optional per-token mean KL(stock || model) anchor.
        """
        device = lm_logits.device
        logits_f32 = lm_logits.to(torch.float32)

        # 1. Causal LM CE on output tokens (optionally rare-event weighted)
        shift_logits = logits_f32[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        valid_mask = shift_labels != -100
        if valid_mask.any():
            if label_weights is not None:
                per_tok = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="none",
                )
                shift_w = torch.tensor(list(label_weights)[1:], dtype=torch.float32, device=device)
                shift_w = torch.where(valid_mask.view(-1), shift_w, torch.zeros_like(shift_w))
                control_text_ce = (per_tok * shift_w).sum() / shift_w.sum().clamp_min(1e-6)
            else:
                control_text_ce = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
        else:
            control_text_ce = torch.zeros((), device=device, dtype=torch.float32)

        # 2. Explicit 2-way (v3) or 3-way (v4_compact) decision loss at `<|duplex_out|>` positions
        if decision_positions:
            pos_t = torch.tensor(list(decision_positions), dtype=torch.long, device=device)
            is_three_way = False
            if decision_token_ids is not None and decision_targets is not None:
                tok_ids_list = [int(t) for t in decision_token_ids]
                is_three_way = len(tok_ids_list) == 3
                dec_logits = logits_f32[0, pos_t][:, tok_ids_list]  # [C, K]
                dec_targets = torch.tensor(
                    [int(t) for t in decision_targets],
                    dtype=torch.long,
                    device=device,
                )
            else:
                dec_logits = logits_f32[0, pos_t][:, [silent_token_id, speech_token_id]]  # [C, 2]
                # Target: 0 = silent, 1 = spoken
                dec_targets = torch.tensor(
                    [0 if s == 1 else 1 for s in decision_is_silent],
                    dtype=torch.long,
                    device=device,
                )
            st_w = float(speech_text_decision_weight)
            use_weighted = (decision_weights is not None) or (is_three_way and st_w != 1.0)
            if use_weighted:
                if decision_weights is not None:
                    dec_w = torch.tensor(list(decision_weights), dtype=torch.float32, device=device)
                else:
                    dec_w = torch.ones_like(dec_targets, dtype=torch.float32)
                if is_three_way and st_w != 1.0:
                    if post_sentence_end_mask is not None and len(post_sentence_end_mask) == len(dec_targets):
                        post_eos_t = torch.tensor(
                            [bool(int(m)) for m in post_sentence_end_mask],
                            dtype=torch.bool,
                            device=device,
                        )
                        apply_st = (dec_targets == 1) & (~post_eos_t)
                    else:
                        apply_st = dec_targets == 1
                    class_mult = torch.where(
                        apply_st,
                        torch.full_like(dec_w, st_w),
                        torch.ones_like(dec_w),
                    )
                    dec_w = dec_w * class_mult
                per_dec = F.cross_entropy(dec_logits, dec_targets, reduction="none")
                silence_decision_loss = (per_dec * dec_w).sum() / dec_w.sum().clamp_min(1e-6)
            else:
                silence_decision_loss = F.cross_entropy(dec_logits, dec_targets)
        else:
            silence_decision_loss = torch.zeros((), device=device, dtype=torch.float32)

        # 3. DepthDecoder 12-codebook loss STRICTLY on spoken chunks (100% skipped on silent!)
        spoken_indices = [i for i, m in enumerate(chunk_spoken_mask) if int(m) == 1]
        if depth_decoder is not None and spoken_indices:
            spoken_codes = chunk_target_codes[spoken_indices].to(device=device, dtype=torch.long)
            # Always query base weight dtype (never float32 LoRA adapter params)
            dd_first = getattr(depth_decoder, "depth_linear", None) or getattr(depth_decoder, "proj", None)
            if isinstance(dd_first, MergeableLoRALinear):
                dd_dtype = dd_first.base.weight.dtype
            elif dd_first is not None:
                dd_dtype = dd_first.weight.dtype
            else:
                dd_dtype = next(depth_decoder.parameters()).dtype
            if isinstance(depth_decoder, SyntheticDepthDecoder) or spoken_frame_hidden_positions is None:
                hid_pos = torch.tensor(
                    [spoken_hidden_positions[i] for i in spoken_indices],
                    dtype=torch.long,
                    device=device,
                )
                spoken_h = normed_hidden[0, hid_pos, :]  # [N_spoken, H]
                depth_logits = depth_decoder(spoken_h.to(dd_dtype)).to(torch.float32)
                depth_speech_loss = F.cross_entropy(
                    depth_logits.reshape(-1, depth_logits.shape[-1]),
                    spoken_codes.reshape(-1),
                )
            else:
                # Real `Lfm3OmniDepthDecoder`: native MaskGIT masked 12-codebook CE
                flat_pos = [
                    int(pos)
                    for i in spoken_indices
                    for pos in spoken_frame_hidden_positions[i]
                ]
                hid_pos = torch.tensor(flat_pos, dtype=torch.long, device=device)
                latents = normed_hidden[0, hid_pos, :].to(dd_dtype)  # [2*N_spoken, H]
                codes_flat = spoken_codes.reshape(-1, CODEBOOKS_PER_FRAME)  # [2*N_spoken, 12]
                ratio = torch.rand(codes_flat.shape[0], 1, device=device)
                masked = torch.rand(codes_flat.shape, device=device) < ratio
                masked = masked | (~masked.any(dim=-1, keepdim=True))
                depth_logits = depth_decoder(latents, codes_flat, masked)  # [2*N_spoken, 12, cb_size]
                per_cb = F.cross_entropy(
                    depth_logits.transpose(1, 2).to(torch.float32),
                    codes_flat,
                    reduction="none",
                )
                depth_speech_loss = (per_cb * masked.to(torch.float32)).sum() / masked.sum().clamp_min(1)
        else:
            depth_speech_loss = torch.zeros((), device=device, dtype=torch.float32)

        # 4. Optional T=1 retention KL anchor (per-token mean KL)
        if stock_logits is not None and lam_retention > 0.0:
            v_dim = logits_f32.shape[-1]
            p_teacher = F.softmax(stock_logits.to(torch.float32).detach().view(-1, v_dim), dim=-1)
            log_p_student = F.log_softmax(logits_f32.view(-1, v_dim), dim=-1)
            retention_kl = F.kl_div(log_p_student, p_teacher, reduction="batchmean")
        else:
            retention_kl = torch.zeros((), device=device, dtype=torch.float32)

        total = (
            float(lam_control) * control_text_ce
            + float(lam_silence) * silence_decision_loss
            + float(lam_speech) * depth_speech_loss
            + float(lam_retention) * retention_kl
        )
        return {
            "total": total,
            "control_text_ce": control_text_ce.detach(),
            "silence_decision_loss": silence_decision_loss.detach(),
            "depth_speech_loss": depth_speech_loss.detach(),
            "retention_kl": retention_kl.detach(),
            "spoken_chunks_scored": torch.tensor(len(spoken_indices), device=device),
            "silent_chunks_skipped": torch.tensor(
                len(chunk_spoken_mask) - len(spoken_indices), device=device
            ),
        }

    @torch.no_grad()
    def build_real_episode_embeds(
        full_omni: nn.Module,
        processor: Any,
        sample: Dict[str, Any],
        dataset_dir: Path,
        device: str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build real multimodal `inputs_embeds` with `AudioEncoder` + `codebook_embedding` (no dummy zeros)."""
        from synth_zh_duplex import read_wav_mono_f32

        omni = full_omni.model
        input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
        embeds = omni.get_input_embeddings()(input_ids).to(dtype=dtype)

        # 1. Inject real 12.5 Hz AudioEncoder embeddings into every `<|audio|>` slot
        audio_in_pos = sample.get("audio_in_positions", [])
        if audio_in_pos:
            wav_rel = sample.get("audio_in_wav")
            if not wav_rel:
                raise ValueError(
                    f"Episode {sample['episode_id']} is missing `audio_in_wav` required for real AudioEncoder input"
                )
            wav_path = dataset_dir / wav_rel
            pcm, sr = read_wav_mono_f32(wav_path)
            bf = processor.feature_extractor(pcm, sampling_rate=sr, return_tensors="pt")
            afeats = omni.get_audio_features(
                bf["input_features"].to(device=device),
                bf["feature_attention_mask"].to(device=device),
            ).to(device=device, dtype=dtype)  # [N_audio_tok, H]
            need = len(audio_in_pos)
            if afeats.shape[0] < need:
                pad = afeats[-1:].expand(need - afeats.shape[0], -1)
                afeats = torch.cat([afeats, pad], dim=0)
            elif afeats.shape[0] > need:
                afeats = afeats[:need]
            pos_t = torch.tensor(audio_in_pos, dtype=torch.long, device=device)
            embeds[0, pos_t, :] = afeats

        # 2. Inject real `LiquidCodec` codebook embeddings into every `<|audio_out|>` slot
        audio_out_pos = sample.get("audio_out_positions", [])
        audio_out_codes = sample.get("audio_out_codes", [])
        if audio_out_pos:
            codes_t = torch.tensor(audio_out_codes, dtype=torch.long, device=device)
            ao_embs = omni.get_audio_out_embeds(codes_t).to(device=device, dtype=dtype)
            pos_t = torch.tensor(audio_out_pos, dtype=torch.long, device=device)
            embeds[0, pos_t, :] = ao_embs

        return embeds.detach().to(device="cpu")

    def _import_loop_lfm3():
        if str(LOOPLFM3_DIR) not in sys.path:
            sys.path.insert(0, str(LOOPLFM3_DIR))
        import loop_lfm3  # type: ignore

        return loop_lfm3

    def _resolve_device(device_arg: str) -> str:
        if device_arg != "auto":
            return device_arg
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(dtype_arg: str, device: str) -> torch.dtype:
        if dtype_arg == "bf16":
            return torch.bfloat16 if device != "cpu" else torch.float32
        if dtype_arg == "fp16":
            return torch.float16 if device != "cpu" else torch.float32
        return torch.float32

    def _verify_frozen_components(
        full_omni: nn.Module, *, allow_depth_lora: bool = False
    ) -> Dict[str, int]:
        """Assert AudioEncoder, AudioProjector, Codec, and base DepthDecoder remain 100% frozen."""
        counts: Dict[str, int] = {}
        root = getattr(full_omni, "model", full_omni)
        for attr in ("audio_encoder", "audio_projector", "codec", "depth_decoder", "codebook_embedding"):
            mod = getattr(full_omni, attr, None)
            if mod is None:
                mod = getattr(root, attr, None)
            if mod is not None:
                if attr == "depth_decoder" and allow_depth_lora:
                    bad_trainable = [
                        n
                        for n, p in mod.named_parameters()
                        if p.requires_grad and not (n.endswith(".lora_a") or n.endswith(".lora_b"))
                    ]
                    if bad_trainable:
                        raise RuntimeError(
                            f"Expected only LoRA params trainable in depth_decoder, found: {bad_trainable[:5]}"
                        )
                    counts[attr] = sum(p.numel() for p in mod.parameters() if not p.requires_grad)
                else:
                    trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
                    if trainable != 0:
                        raise RuntimeError(f"Expected {attr} to be frozen, found {trainable} trainable params")
                    counts[attr] = sum(p.numel() for p in mod.parameters())
        return counts

    def _forward_sample_losses(
        *,
        args: argparse.Namespace,
        model: nn.Module,
        tokenizer: Any,
        depth_decoder: Optional[nn.Module],
        sample: Dict[str, Any],
        device: str,
        dtype: torch.dtype,
        use_checkpointing: bool,
        speech_text_decision_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
        labels = torch.tensor([sample["labels"]], dtype=torch.long, device=device)
        chunk_target_codes = torch.tensor(sample["chunk_target_codes"], dtype=torch.long, device=device)
        inputs_embeds = (
            sample["cached_inputs_embeds"].to(device=device, dtype=dtype)
            if "cached_inputs_embeds" in sample
            else None
        )

        if args.arm == "t1_lora":
            normed_hidden = model.forward_hidden(
                input_ids=None if inputs_embeds is not None else input_ids,
                inputs_embeds=inputs_embeds,
                use_checkpointing=use_checkpointing,
            )
            lm_logits = model.project_logits(normed_hidden)
            stock_logits = (
                model.project_logits(
                    model.forward_stock_hidden(
                        input_ids=None if inputs_embeds is not None else input_ids,
                        inputs_embeds=inputs_embeds,
                    )
                )
                if args.lam_retention > 0.0
                else None
            )
        else:
            stem = model.compute_stem(
                input_ids=None if inputs_embeds is not None else input_ids,
                inputs_embeds=inputs_embeds,
            )
            t2_outputs = model.forward_from_stem(
                stem,
                depth=2,
                use_checkpointing=use_checkpointing,
                deep_supervision=False,
            )
            t2_hidden = t2_outputs[-1]
            if args.loop_scope == "sparse_control":
                ctrl_mask = torch.tensor(
                    sample["control_mask"], dtype=torch.bool, device=device
                ).view(1, -1, 1)
                t1_hidden = stem["t1_normed"].to(t2_hidden.dtype)
                normed_hidden = torch.where(ctrl_mask, t2_hidden, t1_hidden)
            else:
                normed_hidden = t2_hidden
            lm_logits = model.project_logits(normed_hidden)
            stock_logits = (
                model.project_logits(stem["t1_normed"])
                if args.lam_retention > 0.0
                else None
            )

        dec_tok_ids = (
            [tokenizer.silent_token_id, tokenizer.speech_text_token_id, tokenizer.speech_cont_token_id]
            if getattr(tokenizer, "layout", "v3") in ("v4_compact", "v6_onset_only")
            else None
        )
        return compute_duplex_losses(
            normed_hidden=normed_hidden,
            lm_logits=lm_logits,
            labels=labels,
            decision_positions=sample["decision_positions"],
            decision_is_silent=sample["decision_is_silent"],
            silent_token_id=tokenizer.silent_token_id,
            speech_token_id=tokenizer.speech_token_id,
            spoken_hidden_positions=sample["spoken_hidden_positions"],
            spoken_frame_hidden_positions=sample.get("spoken_frame_hidden_positions"),
            label_weights=sample.get("label_weights"),
            decision_weights=sample.get("decision_weights"),
            decision_targets=sample.get("decision_targets") if dec_tok_ids is not None else None,
            decision_token_ids=dec_tok_ids,
            speech_text_decision_weight=float(speech_text_decision_weight),
            post_sentence_end_mask=sample.get("post_sentence_end_mask"),
            chunk_spoken_mask=sample["chunk_spoken_mask"],
            chunk_target_codes=chunk_target_codes,
            depth_decoder=depth_decoder,
            stock_logits=stock_logits,
            lam_control=args.lam_control,
            lam_silence=args.lam_silence,
            lam_speech=args.lam_speech,
            lam_retention=args.lam_retention,
        )

    def run_training(args: argparse.Namespace) -> Dict[str, Any]:
        """Run Gate 1 training for Arm A (`t1_lora`) or Arm B (`loop_t2`)."""
        random.seed(args.seed)
        torch.manual_seed(args.seed)

        dataset_dir = Path(args.dataset)
        contract = DuplexContract.from_json_file(dataset_dir / "contract.json")
        train_episodes = load_episodes_jsonl(dataset_dir / "train.jsonl")
        val_path = dataset_dir / "val.jsonl"
        val_episodes = load_episodes_jsonl(val_path) if val_path.is_file() else []
        if not train_episodes:
            raise ValueError(f"No training episodes found in {dataset_dir / 'train.jsonl'}")

        device = _resolve_device(args.device)
        dtype = _resolve_dtype(args.dtype, device)
        processor = None
        depth_lora_rank = int(getattr(args, "depth_lora_rank", 0))
        depth_lora_alpha = float(getattr(args, "depth_lora_alpha", 0.0))
        rare_event_weight = float(getattr(args, "rare_event_weight", 6.0))
        speech_text_decision_weight = float(getattr(args, "speech_text_decision_weight", 1.0))
        layout = str(getattr(args, "layout", "v3"))
        if layout not in TOKEN_LAYOUT_MODES:
            raise ValueError(f"layout must be one of {TOKEN_LAYOUT_MODES}, got {layout!r}")
        raw_sys_prompt = getattr(args, "system_prompt", None)
        if raw_sys_prompt is None:
            system_prompt = "" if args.dry_run_synthetic else DEFAULT_REAL_SYSTEM_PROMPT
        else:
            system_prompt = str(raw_sys_prompt)

        if args.dry_run_synthetic:
            synth_cfg = _SyntheticConfig(
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=4,
                vocab_size=256,
                codebook_size=64,
            )
            full_omni: nn.Module = SyntheticLfm3Omni(synth_cfg).to(device=device, dtype=dtype)
            language_model = full_omni.language_model
            lm_head = full_omni.lm_head
            depth_decoder: Optional[nn.Module] = full_omni.depth_decoder
            tokenizer: Any = SyntheticDuplexTokenizer(contract.control_tokens, vocab_size=synth_cfg.vocab_size)
            codebook_size = synth_cfg.codebook_size
            base_model_name = "synthetic-lfm3-omni-tiny"
        else:
            loop_mod = _import_loop_lfm3()
            full_omni, processor = loop_mod.load_lfm3_omni_full(
                args.model, device=device, dtype=dtype
            )
            language_model = full_omni.language_model
            lm_head = getattr(full_omni, "lm_head", None)
            depth_decoder = getattr(full_omni, "depth_decoder", None)
            if depth_decoder is None:
                depth_decoder = getattr(getattr(full_omni, "model", None), "depth_decoder", None)
            tokenizer = RealLfm3DuplexTokenizer(
                processor.tokenizer,
                full_omni.config,
                contract.control_tokens,
                system_prompt=system_prompt,
                layout=layout,
            )
            codebook_size = int(getattr(full_omni.config, "audio_eos_code", contract.codebook_size))
            base_model_name = str(args.model)

        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.arm == "t1_lora":
            model: nn.Module = DuplexT1LoRAModel(
                language_model,
                lm_head,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                depth_decoder=depth_decoder,
                depth_lora_rank=depth_lora_rank,
                depth_lora_alpha=depth_lora_alpha if depth_lora_alpha > 0.0 else None,
                system_prompt=system_prompt,
                layout=layout,
                base_model_name=base_model_name,
                init_adapter=args.init_adapter,
            )
            trainable_params = model.trainable_parameters()
            loop_cfg_obj = None
        elif args.arm == "loop_t2":
            loop_mod = _import_loop_lfm3()
            cfg_lm = language_model.config
            n_layers = int(cfg_lm.num_hidden_layers)
            h_dim = int(cfg_lm.hidden_size)
            inter_dim = int(getattr(cfg_lm, "intermediate_size", h_dim * 2))
            core_start = max(1, n_layers // 4)
            core_end = min(n_layers - 1, (3 * n_layers) // 4)
            coda_layers = max(1, min(2, n_layers - core_end))
            loop_cfg_obj = loop_mod.LoopAdapterConfig(
                hidden_size=h_dim,
                intermediate_size=inter_dim,
                num_hidden_layers=n_layers,
                core_start=core_start,
                core_end=core_end,
                default_passes=2,
                max_trained_passes=2,
                entry_rank=min(64, max(8, h_dim // 4)),
                mixer_rank=min(64, max(8, h_dim // 4)),
                core_lora_rank=min(args.lora_rank, max(4, h_dim // 8)),
                core_lora_alpha=float(args.lora_alpha),
                coda_lora_rank=min(max(4, args.lora_rank // 2), max(4, h_dim // 8)),
                coda_lora_alpha=float(args.lora_alpha) * 0.5,
                coda_lora_layers=coda_layers,
            )
            model = loop_mod.LoopedLfm3Model(
                language_model,
                loop_cfg_obj,
                lm_head=lm_head,
                bridge_b_init=0.01,
            )
            if args.init_adapter:
                model.load_adapter_weights(args.init_adapter)
            trainable_params = model.trainable_parameters()
        else:
            raise ValueError(f"Unsupported arm {args.arm!r}")

        allow_dd_lora = args.arm == "t1_lora" and depth_lora_rank > 0
        frozen_counts = _verify_frozen_components(full_omni, allow_depth_lora=allow_dd_lora)
        trainable_count = sum(p.numel() for p in trainable_params)
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

        encoded_train = [
            tokenizer.encode_episode(ep, codebook_size=codebook_size, rare_event_weight=rare_event_weight)
            for ep in train_episodes
        ]
        # Keep val loss unweighted (1.0) so val metrics stay directly comparable across experiments
        encoded_val = [
            tokenizer.encode_episode(ep, codebook_size=codebook_size, rare_event_weight=1.0)
            for ep in val_episodes
        ]
        if not args.dry_run_synthetic:
            assert processor is not None
            t_emb0 = time.monotonic()
            for idx_e, s in enumerate(encoded_train, 1):
                s["cached_inputs_embeds"] = build_real_episode_embeds(
                    full_omni, processor, s, dataset_dir, device, dtype
                )
                if idx_e % 100 == 0 or idx_e == len(encoded_train):
                    print(
                        f"[embeds] train {idx_e}/{len(encoded_train)} ({time.monotonic() - t_emb0:.1f}s)",
                        flush=True,
                    )
            for idx_e, s in enumerate(encoded_val, 1):
                s["cached_inputs_embeds"] = build_real_episode_embeds(
                    full_omni, processor, s, dataset_dir, device, dtype
                )
            print(
                f"[embeds] val {len(encoded_val)}/{len(encoded_val)} done ({time.monotonic() - t_emb0:.1f}s)",
                flush=True,
            )

        # Deterministic shuffled training order cycling across epochs
        rng = random.Random(args.seed)
        order: List[int] = []
        while len(order) < args.steps * args.grad_accum + len(encoded_train):
            epoch_idx = list(range(len(encoded_train)))
            rng.shuffle(epoch_idx)
            order.extend(epoch_idx)

        step_logs: List[Dict[str, Any]] = []
        val_logs: List[Dict[str, Any]] = []
        best_val_loss = float("inf")
        best_val_step: Optional[int] = None
        best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        t0 = time.monotonic()

        @torch.no_grad()
        def eval_val_loss(step_num: int) -> Optional[Dict[str, Any]]:
            if not encoded_val:
                return None
            model.eval()
            cpu_rng_state = torch.get_rng_state()
            mps_rng_state = (
                torch.mps.get_rng_state()
                if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state")
                else None
            )
            cuda_rng_state = (
                torch.cuda.get_rng_state_all()
                if device.startswith("cuda") and torch.cuda.is_available()
                else None
            )
            try:
                # Deterministic MaskGIT masks during validation so val_total_loss is directly comparable
                torch.manual_seed(args.seed + 99991)
                if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
                    torch.mps.manual_seed(args.seed + 99991)
                elif device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.manual_seed_all(args.seed + 99991)
                tot = c_ce = s_ce = d_ce = r_kl = 0.0
                for vs in encoded_val:
                    vl = _forward_sample_losses(
                        args=args,
                        model=model,
                        tokenizer=tokenizer,
                        depth_decoder=depth_decoder,
                        sample=vs,
                        device=device,
                        dtype=dtype,
                        use_checkpointing=False,
                        speech_text_decision_weight=1.0,
                    )
                    tot += float(vl["total"].item())
                    c_ce += float(vl["control_text_ce"].item())
                    s_ce += float(vl["silence_decision_loss"].item())
                    d_ce += float(vl["depth_speech_loss"].item())
                    r_kl += float(vl["retention_kl"].item())
            finally:
                torch.set_rng_state(cpu_rng_state)
                if mps_rng_state is not None:
                    torch.mps.set_rng_state(mps_rng_state)
                if cuda_rng_state is not None:
                    torch.cuda.set_rng_state_all(cuda_rng_state)
                model.train()
            n = float(len(encoded_val))
            rec = {
                "step": step_num,
                "val_total_loss": round(tot / n, 6),
                "val_control_text_ce": round(c_ce / n, 6),
                "val_silence_decision_loss": round(s_ce / n, 6),
                "val_depth_speech_loss": round(d_ce / n, 6),
                "val_retention_kl": round(r_kl / n, 6),
            }
            val_logs.append(rec)
            return rec

        if args.val_every > 0 and not args.dry_run_synthetic and encoded_val:
            v0 = eval_val_loss(0)
            if v0 is not None:
                print(f"[step 0] {json.dumps(v0)}", flush=True)

        optimizer.zero_grad(set_to_none=True)
        model.train()
        for step in range(1, args.steps + 1):
            # Cosine LR decay with 10% linear warmup
            warmup = max(1, args.steps // 10)
            if step <= warmup:
                lr_mult = float(step) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, args.steps - warmup))
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr * lr_mult

            acc_loss = 0.0
            acc_ctrl = 0.0
            acc_sil = 0.0
            acc_dep = 0.0
            acc_kl = 0.0
            last_parts: Dict[str, Any] = {}
            for acc_i in range(args.grad_accum):
                sample = encoded_train[order[(step - 1) * args.grad_accum + acc_i]]
                losses = _forward_sample_losses(
                    args=args,
                    model=model,
                    tokenizer=tokenizer,
                    depth_decoder=depth_decoder,
                    sample=sample,
                    device=device,
                    dtype=dtype,
                    use_checkpointing=not args.dry_run_synthetic,
                    speech_text_decision_weight=speech_text_decision_weight,
                )
                scaled_loss = losses["total"] / float(args.grad_accum)
                scaled_loss.backward()
                inv_ga = 1.0 / float(args.grad_accum)
                acc_loss += float(losses["total"].item()) * inv_ga
                acc_ctrl += float(losses["control_text_ce"].item()) * inv_ga
                acc_sil += float(losses["silence_decision_loss"].item()) * inv_ga
                acc_dep += float(losses["depth_speech_loss"].item()) * inv_ga
                acc_kl += float(losses["retention_kl"].item()) * inv_ga
                last_parts = {
                    "control_text_ce": round(acc_ctrl, 6),
                    "silence_decision_loss": round(acc_sil, 6),
                    "depth_speech_loss": round(acc_dep, 6),
                    "retention_kl": round(acc_kl, 6),
                    "spoken_chunks_scored": int(losses["spoken_chunks_scored"].item()),
                    "silent_chunks_skipped": int(losses["silent_chunks_skipped"].item()),
                }

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            rec = {"step": step, "lr": round(args.lr * lr_mult, 8), "total_loss": round(acc_loss, 6), **last_parts}
            step_logs.append(rec)

            if not args.dry_run_synthetic and (step == 1 or step % 10 == 0 or step == args.steps):
                print(
                    f"[{args.arm}/dd{depth_lora_rank} step {step}/{args.steps}] "
                    f"loss={rec['total_loss']:.4f} ctrl={rec['control_text_ce']:.4f} "
                    f"sil={rec['silence_decision_loss']:.4f} depth={rec['depth_speech_loss']:.4f} "
                    f"kl={rec['retention_kl']:.4f} elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )
            if args.val_every > 0 and not args.dry_run_synthetic and encoded_val and (step % args.val_every == 0 or step == args.steps):
                vr = eval_val_loss(step)
                if vr is not None:
                    is_best = vr["val_total_loss"] < best_val_loss
                    if is_best:
                        best_val_loss = vr["val_total_loss"]
                        best_val_step = step
                        if args.arm == "t1_lora":
                            best_state_dict = {
                                k: v.clone() for k, v in model.export_state_dict().items()
                            }
                            if not getattr(args, "no_save_best_val", False):
                                model.save_adapter(out_dir, contract)
                    tag = " *BEST*" if is_best else ""
                    print(f"[val step {step}]{tag} {json.dumps(vr)}", flush=True)

        elapsed_s = round(time.monotonic() - t0, 3)

        # Export checkpoint artifacts (restore best-val weights when tracked for t1_lora)
        if args.arm == "t1_lora":
            if best_state_dict is not None and not getattr(args, "no_save_best_val", False):
                model.load_state_dict_tensors(best_state_dict)
            adapter_cfg = model.save_adapter(out_dir, contract)
        else:
            model.save_adapter(
                out_dir,
                extra_meta={
                    "duplex_format": FORMAT_NAME,
                    "arm": "loop_t2",
                    "loop_scope": args.loop_scope,
                    "experimental_loop": True,
                },
            )
            loop_cfg_raw = json.loads((out_dir / "loop_config.json").read_text(encoding="utf-8"))
            adapter_cfg = DuplexAdapterConfig(
                arm="loop_t2",
                loop_depth=2,
                experimental_loop=True,
                mergeable=False,
                loop_scope=args.loop_scope,
                layout=layout,
                base_model=base_model_name,
                hidden_size=int(language_model.config.hidden_size),
                num_hidden_layers=int(language_model.config.num_hidden_layers),
                lora_rank=int(loop_cfg_obj.core_lora_rank),
                lora_alpha=float(loop_cfg_obj.core_lora_alpha),
                system_prompt=system_prompt,
                weights_file=loop_cfg_raw.get("weights_file", "adapter.safetensors"),
                weights_sha256=loop_cfg_raw.get("weights_sha256", ""),
                loop_config_file="loop_config.json",
                init_adapter=args.init_adapter,
                control_tokens=contract.control_tokens.to_dict(),
            )
            adapter_cfg.validate()
            (out_dir / "duplex_adapter_config.json").write_text(
                json.dumps(adapter_cfg.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            exp_contract = DuplexContract.experimental_loop(loop_depth=2)
            exp_contract.write_json_file(out_dir / "contract.json", allow_experimental_loop=True)

        summary = {
            "format": FORMAT_NAME,
            "arm": args.arm,
            "loop_scope": args.loop_scope if args.arm == "loop_t2" else "none",
            "layout": layout,
            "dry_run_synthetic": bool(args.dry_run_synthetic),
            "device": device,
            "dtype": args.dtype,
            "steps": args.steps,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "rare_event_weight": rare_event_weight,
            "speech_text_decision_weight": speech_text_decision_weight,
            "depth_lora_rank": depth_lora_rank if allow_dd_lora else 0,
            "depth_lora_alpha": adapter_cfg.depth_lora_alpha,
            "system_prompt": system_prompt,
            "best_val_step": best_val_step,
            "best_val_loss": None if best_val_step is None else round(best_val_loss, 6),
            "trainable_params": trainable_count,
            "frozen_component_params": frozen_counts,
            "elapsed_seconds": elapsed_s,
            "initial_loss": step_logs[0]["total_loss"],
            "final_loss": step_logs[-1]["total_loss"],
            "val_logs": val_logs,
            "adapter_config": adapter_cfg.to_dict(),
            "step_logs": step_logs,
        }
        (out_dir / "train_metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        compact_summary = {k: v for k, v in summary.items() if k != "step_logs"}
        (out_dir / "train_summary.json").write_text(
            json.dumps(compact_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        choices=("t1_lora", "loop_t2"),
        default="t1_lora",
        help="Arm A: single-pass T=1 mergeable LoRA (default). Arm B: experimental Loop adapter T=2.",
    )
    parser.add_argument(
        "--loop-scope",
        choices=("full", "sparse_control"),
        default="full",
        help="For --arm loop_t2: run T=2 on full chunk sequence or only on chunk control/decision positions.",
    )
    parser.add_argument(
        "--layout",
        choices=TOKEN_LAYOUT_MODES,
        default="v3",
        help="Chunk token layout (`v6_onset_only` span-onset-only <|audio_start|>; `v4_compact` ShortConv(k=7) compact; `v3` legacy).",
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset dir produced by synth_zh_duplex.py")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for adapter checkpoint")
    parser.add_argument("--model", type=str, default="LiquidAI/LFM3-Omni-2B")
    parser.add_argument("--init-adapter", type=str, default=None, help="Optional initial T=1 LoRA (e.g. v10) or loop adapter")
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Use tiny dummy PyTorch backbone (no 2B weights)")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--val-every", type=int, default=20, help="Evaluate val.jsonl loss every N steps (0 disables)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument(
        "--depth-lora-rank",
        type=int,
        default=0,
        help="Optional mergeable LoRA rank on DepthDecoder linear layers (0 = frozen DepthDecoder).",
    )
    parser.add_argument(
        "--depth-lora-alpha",
        type=float,
        default=0.0,
        help="Optional DepthDecoder LoRA alpha (0 = 2 * depth_lora_rank).",
    )
    parser.add_argument(
        "--rare-event-weight",
        type=float,
        default=6.0,
        help="Decision & control/text CE weight multiplier on backchannel, barge-in yield, bg-action, and EOS chunks.",
    )
    parser.add_argument(
        "--speech-text-decision-weight",
        type=float,
        default=1.0,
        help="Class multiplier for `speech_text` (class 1) inside v4_compact 3-way decision loss (e.g. 2.0 to prevent speech_cont addiction).",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Optional episode system prompt prefix (default concise Chinese duplex prompt for real training).",
    )
    parser.add_argument(
        "--no-save-best-val",
        action="store_true",
        help="Export final step weights instead of restoring lowest val_total_loss checkpoint.",
    )
    parser.add_argument("--lam-control", type=float, default=1.0)
    parser.add_argument("--lam-silence", type=float, default=1.5)
    parser.add_argument("--lam-speech", type=float, default=1.0)
    parser.add_argument("--lam-retention", type=float, default=0.1)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=20261218)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not HAS_TORCH:
        raise SystemExit("PyTorch is required to run train_zh_duplex.py (install torch + safetensors).")
    summary = run_training(args)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "step_logs"},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
