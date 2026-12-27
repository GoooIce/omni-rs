#!/usr/bin/env python3
"""Stage-2 P1a Full-Duplex Gates (`DuplexListenGate`, `BargeInGate`) & 160 ms Closed-Loop Engine.

Implements the exact `P1a` protocol from `defrag_protocol_design.md`:
  - `LISTENING` state: 100% continuous 160 ms `<|audio|>` embeddings (2 tokens/chunk, ZERO control
    tokens inserted into the main KV-cache), preserving 13x `ShortConv(k=7)` & 5x `sliding_attention(256)`
    continuity identically to `V14c` Stage-1b pretraining.
  - `DuplexListenGate`: ultra-lightweight strictly causal O(1) streaming head
    (`RMSNorm(2048) + causal_acoustic(12) -> Linear(2060->96) -> SiLU -> LN -> GRU(96) -> Linear(96->3)`)
    predicting `{0: SILENT_LISTEN, 1: BACKCHANNEL, 2: SPEAK_ONSET}` (~256K params, <0.1 ms/chunk).
  - `BACKCHANNEL`: zero-KV-pollution side-chain short acknowledgement synthesized ONCE at startup
    by frozen `V14c` itself (no external TTS, zero breakpoints in user's continuous `<|audio|>` KV-cache).
  - `SPEAKING` state: native `V14c` interleaved decoding (`6 text / 12 audio`, `audio_temperature=0.4`,
    `audio_repetition_penalty=1.2`, optional `text_repetition_penalty=1.1`), paced at 2 frames/160 ms chunk.
  - `BargeInGate`: ultra-lightweight strictly causal O(1) streaming head running in parallel on user's
    160 ms `AudioEncoderStream` output (`RMSNorm(768) + causal_acoustic(12) + elapsed(2) -> Linear(782->64)
    -> SiLU -> LN -> GRU(64) -> Linear(64->2)`, ~76K params), with a 3-chunk `pending_user_audio` ring
    buffer for lossless replay of interrupted user onset words when yielding.
"""

from __future__ import annotations
import os

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
V14C_CKPT_DIR = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14c_nothink_closeout" / "ckpt_v14c" / "best"
)

AUDIO_IN_SAMPLE_RATE = 16000
AUDIO_IN_SAMPLES_PER_CHUNK = 2560  # 160 ms at 16 kHz
AUDIO_OUT_SAMPLE_RATE = 24000
AUDIO_OUT_FRAMES_PER_CHUNK = 2     # 12.5 Hz -> 2 frames per 160 ms
AUDIO_OUT_SAMPLES_PER_CHUNK = 3840 # 160 ms at 24 kHz
CHUNK_MS = 160

# Action labels
LISTEN_SILENT = 0
LISTEN_BACKCHANNEL = 1
LISTEN_SPEAK_ONSET = 2

BARGE_CONTINUE = 0
BARGE_YIELD = 1

ACOUSTIC_FEAT_DIM = 12
BARGE_EXTRA_DIM = 2

QA_SYSTEM_PROMPT = "你是一个乐于助人的中文语音助手，请用简洁自然的口语化中文直接回答用户的问题。"
TTS_INTERLEAVED_ZH_SYS = "请用自然清晰的中文逐字朗读以下内容。"


@dataclass
class P1aGateConfig:
    """Architecture + calibrated inference thresholds for `P1a` gates (calibrated on `val.jsonl` ONLY)."""

    lm_hidden_dim: int = 2048
    enc_hidden_dim: int = 768
    acoustic_dim: int = ACOUSTIC_FEAT_DIM
    listen_gru_dim: int = 96
    barge_gru_dim: int = 64
    dropout: float = 0.15

    # Calibrated on val.jsonl (strictly never tuned on E01-E10)
    tau_speak: float = 0.45
    tau_speak_low: float = 0.32
    tau_speak_fast: float = 0.75
    speak_confirm_chunks: int = 2
    speak_min_speech_chunks: int = 2
    tau_bc: float = 0.55
    bc_cooldown_chunks: int = 16
    bc_min_speech_chunks: int = 8
    bc_emit_chunks: int = 1  # 1 chunk (160 ms) crisp side-chain backchannel
    tau_barge: float = 0.55
    barge_confirm_chunks: int = 2
    barge_min_speaking_chunks: int = 3
    barge_replay_chunks: int = 2
    barge_min_snr_db: float = 6.0

    # V14c locked generation hyperparameters
    audio_temperature: float = 0.4
    audio_repetition_penalty: float = 1.2
    audio_repetition_window: int = 64
    text_repetition_penalty: float = 1.1
    text_repetition_window: int = 32
    max_asst_audio_frames_per_turn: int = 220  # 17.6 s safety cap per turn
    idle_compact_silent_chunks: int = 160      # ~25.6 s pure silence sliding reset

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "P1aGateConfig":
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class CausalAcousticState:
    """Strictly causal per-160 ms acoustic & adaptive-noise-floor feature extractor (zero lookahead)."""

    def __init__(self, sample_rate: int = AUDIO_IN_SAMPLE_RATE) -> None:
        self.sr = int(sample_rate)
        self.reset_episode()

    def reset_episode(self) -> None:
        self.noise_floor_db: Optional[float] = None
        self.prev_rms_db: float = -80.0
        self.reset_turn(has_had_speech=False)

    def reset_turn(self, *, has_had_speech: bool = False) -> None:
        self.silence_run: int = 0
        self.speech_run: int = 0
        self.total_speech_chunks_in_turn: int = 2 if has_had_speech else 0
        self.has_had_speech: bool = bool(has_had_speech)
        self.turn_chunks: int = 0
        self.last_snr_db: float = 0.0

    def step(self, pcm_16k: Sequence[float]) -> np.ndarray:
        """Compute causal 12-dim acoustic feature vector from a single 160 ms PCM slice."""
        arr = np.asarray(pcm_16k, dtype=np.float32)
        if arr.size == 0:
            arr = np.zeros(AUDIO_IN_SAMPLES_PER_CHUNK, dtype=np.float32)

        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        peak = float(np.max(np.abs(arr)) + 1e-12)
        rms_db = max(-85.0, min(0.0, 20.0 * math.log10(rms)))
        peak_db = max(-85.0, min(0.0, 20.0 * math.log10(peak)))

        # Zero-crossing rate
        if arr.size > 1:
            zcr = float(np.mean((arr[:-1] * arr[1:]) < 0.0))
        else:
            zcr = 0.0

        # Spectral band energy ratios (strictly within this 160 ms chunk)
        spec = np.abs(np.fft.rfft(arr * np.hanning(arr.size))) ** 2
        freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(self.sr))
        tot_e = float(np.sum(spec) + 1e-12)
        low_r = float(np.sum(spec[(freqs >= 80.0) & (freqs < 300.0)]) / tot_e)
        mid_r = float(np.sum(spec[(freqs >= 300.0) & (freqs < 3400.0)]) / tot_e)
        high_r = float(np.sum(spec[freqs >= 3400.0]) / tot_e)

        # Causal adaptive noise-floor tracking: fast track downward, very slow track upward when quiet
        if self.noise_floor_db is None:
            self.noise_floor_db = min(rms_db, -38.0)
        else:
            if rms_db < self.noise_floor_db:
                self.noise_floor_db = 0.65 * self.noise_floor_db + 0.35 * rms_db
            elif rms_db < self.noise_floor_db + 6.0:
                self.noise_floor_db = 0.96 * self.noise_floor_db + 0.04 * rms_db
            self.noise_floor_db = max(-85.0, min(-36.0, self.noise_floor_db))

        delta_rms = max(-40.0, min(40.0, rms_db - self.prev_rms_db))
        snr_db = max(-10.0, min(50.0, rms_db - self.noise_floor_db))
        self.last_snr_db = snr_db

        # Causal voice-activity heuristic (only for auxiliary counter features; gate decides!)
        is_voice_like = (rms_db > -44.0) and (snr_db > 8.0) and (mid_r > 0.25)
        if is_voice_like:
            self.speech_run += 1
            self.silence_run = 0
            self.total_speech_chunks_in_turn += 1
            if self.total_speech_chunks_in_turn >= 2:
                self.has_had_speech = True
        else:
            self.silence_run += 1
            if self.silence_run >= 2:
                self.speech_run = 0

        self.turn_chunks += 1
        self.prev_rms_db = rms_db

        return np.array(
            [
                (rms_db + 60.0) / 30.0,
                (peak_db + 50.0) / 30.0,
                zcr * 5.0,
                low_r,
                mid_r,
                high_r,
                delta_rms / 20.0,
                snr_db / 25.0,
                min(self.silence_run / 10.0, 3.0),
                min(self.speech_run / 25.0, 3.0),
                1.0 if self.has_had_speech else 0.0,
                min(self.turn_chunks / 50.0, 3.0),
            ],
            dtype=np.float32,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(orig_dtype) * self.weight


class DuplexListenGate(nn.Module):
    """Strictly causal O(1) streaming listen gate: `{SILENT_LISTEN, BACKCHANNEL, SPEAK_ONSET}`."""

    def __init__(
        self,
        lm_hidden_dim: int = 2048,
        acoustic_dim: int = ACOUSTIC_FEAT_DIM,
        gru_dim: int = 96,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.lm_hidden_dim = int(lm_hidden_dim)
        self.acoustic_dim = int(acoustic_dim)
        self.gru_dim = int(gru_dim)

        self.h_norm = RMSNorm(lm_hidden_dim)
        self.in_proj = nn.Linear(lm_hidden_dim + acoustic_dim, gru_dim)
        self.in_ln = nn.LayerNorm(gru_dim)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(gru_dim, gru_dim, num_layers=1, batch_first=True)
        self.out_ln = nn.LayerNorm(gru_dim)
        self.head = nn.Linear(gru_dim, 3)

    def forward(
        self,
        h_lm: torch.Tensor,
        a_feat: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward for `[B, T, 2048]` & `[B, T, 12]` (or single-step `[1, 1, ...]`)."""
        x = torch.cat([self.h_norm(h_lm), a_feat], dim=-1)
        x = self.in_ln(F.silu(self.in_proj(x)))
        x = self.drop(x)
        gru_out, new_state = self.gru(x, state)
        y = self.out_ln(gru_out + x)
        logits = self.head(y)
        return logits, new_state

    @torch.no_grad()
    def step(
        self,
        h_lm_vec: torch.Tensor,
        a_vec: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, new_state = self.forward(
            h_lm_vec.view(1, 1, -1), a_vec.view(1, 1, -1), state
        )
        return logits[0, 0], new_state


class BargeInGate(nn.Module):
    """Strictly causal O(1) streaming barge-in gate: `{CONTINUE_SPEAK, YIELD_BARGE_IN}`."""

    def __init__(
        self,
        enc_hidden_dim: int = 768,
        acoustic_dim: int = ACOUSTIC_FEAT_DIM,
        extra_dim: int = BARGE_EXTRA_DIM,
        gru_dim: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.enc_hidden_dim = int(enc_hidden_dim)
        self.acoustic_dim = int(acoustic_dim)
        self.extra_dim = int(extra_dim)
        self.gru_dim = int(gru_dim)

        self.e_norm = RMSNorm(enc_hidden_dim)
        self.in_proj = nn.Linear(enc_hidden_dim + acoustic_dim + extra_dim, gru_dim)
        self.in_ln = nn.LayerNorm(gru_dim)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(gru_dim, gru_dim, num_layers=1, batch_first=True)
        self.out_ln = nn.LayerNorm(gru_dim)
        self.head = nn.Linear(gru_dim, 2)

    def forward(
        self,
        e_enc: torch.Tensor,
        a_feat: torch.Tensor,
        extra_feat: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([self.e_norm(e_enc), a_feat, extra_feat], dim=-1)
        x = self.in_ln(F.silu(self.in_proj(x)))
        x = self.drop(x)
        gru_out, new_state = self.gru(x, state)
        y = self.out_ln(gru_out + x)
        logits = self.head(y)
        return logits, new_state

    @torch.no_grad()
    def step(
        self,
        e_enc_vec: torch.Tensor,
        a_vec: torch.Tensor,
        extra_vec: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, new_state = self.forward(
            e_enc_vec.view(1, 1, -1),
            a_vec.view(1, 1, -1),
            extra_vec.view(1, 1, -1),
            state,
        )
        return logits[0, 0], new_state


def count_parameters(mod: nn.Module) -> int:
    return sum(int(p.numel()) for p in mod.parameters())


def save_p1a_gates_safetensors(
    path: Path,
    listen_gate: DuplexListenGate,
    barge_gate: BargeInGate,
    cfg: P1aGateConfig,
    *,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """Export both gates into a single lightweight `p1a_gates.safetensors` (+ JSON metadata)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for k, v in listen_gate.state_dict().items():
        tensors[f"listen_gate.{k}"] = v.detach().to(device="cpu", dtype=dtype).contiguous()
    for k, v in barge_gate.state_dict().items():
        tensors[f"barge_in_gate.{k}"] = v.detach().to(device="cpu", dtype=dtype).contiguous()

    meta = {
        "format": "lfm3-duplex-p1a-gates-v1",
        "config_json": json.dumps(cfg.to_dict(), ensure_ascii=False),
        "listen_gate_params": str(count_parameters(listen_gate)),
        "barge_in_gate_params": str(count_parameters(barge_gate)),
        "total_params": str(count_parameters(listen_gate) + count_parameters(barge_gate)),
    }
    save_safetensors(tensors, str(path), metadata=meta)
    cfg_path = path.with_name("p1a_gates_config.json")
    cfg_path.write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    size_bytes = path.stat().st_size
    return {
        "path": str(path),
        "config_path": str(cfg_path),
        "size_bytes": int(size_bytes),
        "size_kb": round(size_bytes / 1024.0, 2),
        "tensor_count": len(tensors),
        "listen_gate_params": count_parameters(listen_gate),
        "barge_in_gate_params": count_parameters(barge_gate),
        "total_params": count_parameters(listen_gate) + count_parameters(barge_gate),
        "tensor_manifest": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()},
    }


def load_p1a_gates_safetensors(
    path: Path,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[DuplexListenGate, BargeInGate, P1aGateConfig]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if "config_json" in meta:
        cfg = P1aGateConfig.from_dict(json.loads(meta["config_json"]))
    else:
        cfg_path = path.with_name("p1a_gates_config.json")
        cfg = P1aGateConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))

    sd = load_safetensors(str(path), device="cpu")
    listen_sd = {k[len("listen_gate."):]: v.to(device=device, dtype=dtype) for k, v in sd.items() if k.startswith("listen_gate.")}
    barge_sd = {k[len("barge_in_gate."):]: v.to(device=device, dtype=dtype) for k, v in sd.items() if k.startswith("barge_in_gate.")}

    listen_gate = DuplexListenGate(
        lm_hidden_dim=cfg.lm_hidden_dim,
        acoustic_dim=cfg.acoustic_dim,
        gru_dim=cfg.listen_gru_dim,
        dropout=0.0,
    ).to(device=device, dtype=dtype)
    listen_gate.load_state_dict(listen_sd, strict=True)
    listen_gate.eval()

    barge_gate = BargeInGate(
        enc_hidden_dim=cfg.enc_hidden_dim,
        acoustic_dim=cfg.acoustic_dim,
        extra_dim=BARGE_EXTRA_DIM,
        gru_dim=cfg.barge_gru_dim,
        dropout=0.0,
    ).to(device=device, dtype=dtype)
    barge_gate.load_state_dict(barge_sd, strict=True)
    barge_gate.eval()

    return listen_gate, barge_gate, cfg


def build_p1a_template_ids(processor: Any, sys_prompt: str = QA_SYSTEM_PROMPT) -> Dict[str, List[int]]:
    """Derive exact V14c No-Think P1a prefix/transition token IDs directly from `apply_chat_template`."""
    conv1 = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "audio", "audio": np.zeros(16000, dtype=np.float32)}]},
    ]
    b1 = processor.apply_chat_template(
        conv1, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
    )
    ids1 = b1["input_ids"][0].tolist()
    audio_id = int(processor.tokenizer.convert_tokens_to_ids("<|audio|>"))
    pos1 = [i for i, t in enumerate(ids1) if t == audio_id]
    prefill_ids = ids1[: pos1[0]]      # <|startoftext|><|im_start|>system\n...<|im_end|>\n<|im_start|>user\n<|vision_start|>
    speak_open_ids = ids1[pos1[-1] + 1 :]  # <|vision_end|><|im_end|>\n<|im_start|>assistant\n<think></think>

    # Reopen user turn after assistant `<|im_end|>`: "\n<|im_start|>user\n<|vision_start|>"
    conv2 = conv1 + [
        {"role": "assistant", "content": "好"},
        {"role": "user", "content": [{"type": "audio", "audio": np.zeros(16000, dtype=np.float32)}]},
    ]
    b2 = processor.apply_chat_template(
        conv2, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
    )
    ids2 = b2["input_ids"][0].tolist()
    im_end_id = int(processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    p1_after_audio = pos1[-1] + 1
    p2_first_audio = [i for i in range(p1_after_audio, len(ids2)) if ids2[i] == audio_id][0]
    # Find `<|im_end|>` closing the assistant turn ("好<|im_end|>\n<|im_start|>user\n<|vision_start|>")
    asst_im_end = [i for i in range(p1_after_audio, p2_first_audio) if ids2[i] == im_end_id][-1]
    reopen_after_im_end_ids = ids2[asst_im_end + 1 : p2_first_audio]  # \n<|im_start|>user\n<|vision_start|>
    close_and_reopen_user_ids = [im_end_id] + reopen_after_im_end_ids  # <|im_end|>\n<|im_start|>user\n<|vision_start|>

    return {
        "prefill_ids": prefill_ids,
        "speak_open_ids": speak_open_ids,
        "reopen_after_im_end_ids": reopen_after_im_end_ids,
        "close_and_reopen_user_ids": close_and_reopen_user_ids,
    }


def _sync_device(dev: str) -> None:
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    elif dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _sample_text_token_greedy_rep(
    logits: torch.Tensor,
    *,
    suppress_ids: Sequence[int],
    repetition_penalty: float = 1.1,
    history_ids: Optional[Sequence[int]] = None,
) -> int:
    scores = logits.float().clone()
    if repetition_penalty != 1.0 and history_ids:
        uniq = torch.tensor(sorted(set(int(x) for x in history_ids)), dtype=torch.long, device=scores.device)
        vals = scores.index_select(0, uniq)
        vals = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
        scores.index_copy_(0, uniq, vals)
    if suppress_ids:
        scores[list(suppress_ids)] = float("-inf")
    return int(torch.argmax(scores).item())


class P1aDuplexEngine:
    """Real 160 ms step-by-step Python P1a full-duplex closed-loop engine on frozen `V14c`."""

    def __init__(
        self,
        full_omni: Any,
        processor: Any,
        listen_gate: DuplexListenGate,
        barge_gate: BargeInGate,
        cfg: P1aGateConfig,
        *,
        device: str = "mps",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.full_omni = full_omni
        self.omni = full_omni.model
        self.lm = full_omni.language_model
        self.lm_head = full_omni.lm_head
        self.embed_tokens = full_omni.get_input_embeddings()
        self.processor = processor
        self.fe = processor.feature_extractor
        self.ae = full_omni.model.audio_encoder
        self.ap = full_omni.model.audio_projector

        self.listen_gate = listen_gate.to(device=device, dtype=torch.float32).eval()
        self.barge_gate = barge_gate.to(device=device, dtype=torch.float32).eval()
        self.cfg = cfg
        self.dev = device
        self.dtype = dtype

        self.enc_dim = int(full_omni.config.audio_encoder_config.hidden_size)
        self.hidden_dim = int(full_omni.config.text_config.hidden_size)
        self.eos_code = int(full_omni.config.audio_eos_code)
        self.mixed_start_id = int(full_omni.config.mixed_start_token_id)
        self.audio_start_id = int(full_omni.config.audio_start_token_id)
        self.text_end_id = int(full_omni.config.text_end_token_id)
        self.interleaved_n_text = int(full_omni.config.interleaved_n_text)
        self.interleaved_n_audio = int(full_omni.config.interleaved_n_audio)

        eos_ids_cfg = full_omni.config.text_config.eos_token_id
        self.eos_token_ids = (
            set(eos_ids_cfg) if isinstance(eos_ids_cfg, (list, tuple)) else {int(eos_ids_cfg)}
        )
        self.im_end_id = int(processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.eos_token_ids.add(self.im_end_id)

        self.placeholder_ids = [
            int(full_omni.config.audio_token_id),
            int(full_omni.config.audio_out_token_id),
            int(full_omni.config.image_token_id),
            int(full_omni.config.video_token_id),
        ]

        tids = build_p1a_template_ids(processor, QA_SYSTEM_PROMPT)
        self.prefill_ids = tids["prefill_ids"]
        self.speak_open_ids = tids["speak_open_ids"]
        self.reopen_after_im_end_ids = tids["reopen_after_im_end_ids"]
        self.close_and_reopen_user_ids = tids["close_and_reopen_user_ids"]

        # Pre-cache token embedding tensors on device
        with torch.no_grad():
            self.prefill_emb = self._embed_ids(self.prefill_ids)
            self.speak_open_emb = self._embed_ids(self.speak_open_ids)
            self.reopen_after_im_end_emb = self._embed_ids(self.reopen_after_im_end_ids)
            self.close_and_reopen_user_emb = self._embed_ids(self.close_and_reopen_user_ids)
            self.text_end_emb = self._embed_ids([self.text_end_id])
            self.mixed_start_emb = self._embed_ids([self.mixed_start_id])

        # Synthesize crisp side-chain backchannel frames ONCE using frozen V14c itself (zero external TTS)
        self.bc_clips: List[Tuple[str, List[torch.Tensor]]] = self._prepare_v14c_sidechain_backchannels()

    @torch.no_grad()
    def _embed_ids(self, ids: Sequence[int]) -> torch.Tensor:
        t = torch.tensor([list(ids)], dtype=torch.long, device=self.dev)
        return self.embed_tokens(t).to(dtype=self.dtype)

    @torch.no_grad()
    def _step_lm(self, inputs_embeds: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        past_seen = cache.get_seq_length()
        seq_len = int(inputs_embeds.shape[1])
        position_ids = (torch.arange(seq_len, device=self.dev, dtype=torch.long) + past_seen).unsqueeze(0)
        out = self.lm(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
        )
        return out.last_hidden_state

    @torch.no_grad()
    def _prepare_v14c_sidechain_backchannels(self) -> List[Tuple[str, List[torch.Tensor]]]:
        """Generate natural side-chain backchannel LiquidCodec frames using frozen V14c itself."""
        clips: List[Tuple[str, List[torch.Tensor]]] = []
        n_frames = max(2, int(self.cfg.bc_emit_chunks) * AUDIO_OUT_FRAMES_PER_CHUNK)
        for text in ("嗯", "对"):
            conv = [
                {"role": "system", "content": TTS_INTERLEAVED_ZH_SYS},
                {"role": "user", "content": text},
            ]
            batch = self.processor.apply_chat_template(
                conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
            )
            batch = {k: v.to(self.dev) if hasattr(v, "to") else v for k, v in batch.items()}
            torch.manual_seed(20261225)
            out = self.full_omni.generate(
                **batch,
                max_new_tokens=64,
                generation_mode="interleaved",
                do_sample=False,
                audio_temperature=float(self.cfg.audio_temperature),
                audio_repetition_penalty=float(self.cfg.audio_repetition_penalty),
                return_audio_eos=True,
            )
            valid: List[torch.Tensor] = []
            if getattr(out, "audio_codes", None) is not None and len(out.audio_codes) > 0:
                ac = out.audio_codes[0] if isinstance(out.audio_codes, list) else out.audio_codes
                if isinstance(ac, torch.Tensor) and ac.ndim == 2:
                    for row in ac:
                        if bool((row == self.eos_code).any()):
                            break
                        valid.append(torch.clamp(row.to(device=self.dev, dtype=torch.long), 0, self.eos_code - 1))
            if len(valid) >= n_frames:
                # Take the energetic core frames (skip potential initial 1-frame silence if longer)
                start = 1 if len(valid) >= n_frames + 2 else 0
                frames = valid[start : start + n_frames]
            elif valid:
                frames = valid + [valid[-1]] * (n_frames - len(valid))
            else:
                frames = [torch.zeros((int(self.full_omni.config.num_codebooks),), dtype=torch.long, device=self.dev)] * n_frames
            clips.append((text, frames))
        return clips

    @torch.no_grad()
    def run_episode(
        self,
        ep: Dict[str, Any],
        wav_16k: Sequence[float],
        *,
        seed: int = 20261225,
    ) -> Dict[str, Any]:
        """Run true 160 ms chunk-by-chunk P1a full-duplex closed-loop inference on one episode."""
        from eval_zh_duplex import _fast_sample_audio_frame

        torch.manual_seed(int(seed))
        if self.dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            torch.mps.manual_seed(int(seed))

        full_pcm = np.asarray(wav_16k, dtype=np.float32)
        n_chunks = len(ep["chunks"])

        # Initialize KV-cache with exact V14c No-Think system + user audio opening
        cache = DynamicCache(config=self.lm.config)
        _ = self._step_lm(self.prefill_emb, cache)

        # Prime streaming AudioEncoder with 80 ms silence -> exact 2 causal tokens per 160 ms chunk
        feat_cache = None
        enc_cache = None
        prime_bf, feat_cache = self.fe.stream(
            [0.0] * 1280, feat_cache, is_final=False, sampling_rate=AUDIO_IN_SAMPLE_RATE
        )
        if prime_bf["input_features"].shape[-1] > 0:
            _, enc_cache = self.ae.stream(prime_bf["input_features"].to(self.dev), enc_cache, is_final=False)

        last_enc_768 = torch.zeros((1, 2, self.enc_dim), device=self.dev, dtype=self.dtype)
        last_proj_2048 = torch.zeros((1, 2, self.hidden_dim), device=self.dev, dtype=self.dtype)

        ac_state = CausalAcousticState(AUDIO_IN_SAMPLE_RATE)
        listen_gru_state: Optional[torch.Tensor] = None
        barge_gru_state: Optional[torch.Tensor] = None

        mode = "LISTENING"
        pending_user_audio: Deque[torch.Tensor] = deque(maxlen=3)
        pending_user_enc: Deque[torch.Tensor] = deque(maxlen=3)
        pending_user_ac: Deque[np.ndarray] = deque(maxlen=3)

        # Listening gate hysteresis & cooldown counters
        speak_streak = 0
        bc_cooldown = 0
        bc_pending_chunks_left = 0
        bc_pending_frames: List[torch.Tensor] = []
        bc_pending_text = ""
        bc_clip_cursor = 0
        pure_silent_listen_chunks = 0

        # Speaking state (native V14c interleaved decoder state)
        speaking_elapsed_chunks = 0
        barge_streak = 0
        h_asst_last: Optional[torch.Tensor] = None
        il_mode = "TEXT"  # "TEXT" -> "INTERLEAVED" (or "AUDIO")
        il_speaking = False
        il_text_done = False
        il_slots_left = self.interleaved_n_text
        il_turn_frames = 0
        text_history: Deque[int] = deque(maxlen=int(self.cfg.text_repetition_window))
        audio_history: Deque[torch.Tensor] = deque(maxlen=int(self.cfg.audio_repetition_window))

        # Output segments & telemetry
        ep_segments: List[Tuple[str, Any]] = []
        pred_chunks: List[Dict[str, Any]] = []
        events: List[Dict[str, Any]] = []
        turn_ttfas: List[Dict[str, Any]] = []
        gate_latencies_ms: List[float] = []
        total_audio_frames = 0

        for c_pos, ch_dict in enumerate(ep["chunks"]):
            c_idx = int(ch_dict["chunk_index"])
            s0 = c_pos * AUDIO_IN_SAMPLES_PER_CHUNK
            s1 = s0 + AUDIO_IN_SAMPLES_PER_CHUNK
            pcm_slice = full_pcm[s0:s1]
            if pcm_slice.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                pcm_slice = np.pad(pcm_slice, (0, AUDIO_IN_SAMPLES_PER_CHUNK - pcm_slice.size))

            _sync_device(self.dev)
            t_chunk0 = time.perf_counter()

            # 1. Always advance causal 160 ms user AudioEncoderStream + acoustic stats
            is_last = c_pos == (n_chunks - 1)
            mbf, feat_cache = self.fe.stream(
                pcm_slice.tolist(), feat_cache, is_final=is_last, sampling_rate=AUDIO_IN_SAMPLE_RATE
            )
            if mbf["input_features"].shape[-1] > 0:
                a_enc, enc_cache = self.ae.stream(
                    mbf["input_features"].to(self.dev), enc_cache, is_final=is_last
                )
                a_enc = a_enc.to(device=self.dev, dtype=self.dtype)
                if a_enc.shape[1] >= 2:
                    cur_enc = a_enc[:, :2, :]
                elif a_enc.shape[1] == 1:
                    cur_enc = torch.cat([last_enc_768[:, -1:, :], a_enc], dim=1)
                else:
                    cur_enc = last_enc_768
            else:
                cur_enc = last_enc_768
            last_enc_768 = cur_enc
            cur_proj = self.ap(cur_enc).to(dtype=self.dtype)
            last_proj_2048 = cur_proj

            a_np = ac_state.step(pcm_slice)
            a_t = torch.from_numpy(a_np).to(device=self.dev, dtype=torch.float32)

            is_silent = True
            decision_kind = "silent"
            pred_text = ""
            chunk_frames: List[torch.Tensor] = []

            if mode == "LISTENING":
                # P1a core invariant: append 2 continuous <|audio|> embeddings directly, ZERO control tokens!
                h_seq = self._step_lm(cur_proj, cache)
                h_last = h_seq[0, -1].to(dtype=torch.float32)

                # Track long pure silence for O(1) sliding compaction hook
                if not ac_state.has_had_speech and ac_state.last_snr_db < 6.0:
                    pure_silent_listen_chunks += 1
                else:
                    pure_silent_listen_chunks = 0

                if (
                    pure_silent_listen_chunks >= int(self.cfg.idle_compact_silent_chunks)
                    and bc_pending_chunks_left == 0
                ):
                    # Rebuild clean listening cache keeping last 2s context in O(1) memory
                    cache = DynamicCache(config=self.lm.config)
                    _ = self._step_lm(self.prefill_emb, cache)
                    pure_silent_listen_chunks = 0
                    listen_gru_state = None
                    events.append({"chunk": c_idx, "ms": c_idx * CHUNK_MS, "event": "IDLE_COMPACT_RESET"})

                # Run causal DuplexListenGate (<0.1 ms)
                t_g0 = time.perf_counter()
                l_logits, listen_gru_state = self.listen_gate.step(h_last, a_t, listen_gru_state)
                l_probs = F.softmax(l_logits, dim=-1)
                p_sil = float(l_probs[LISTEN_SILENT].item())
                p_bc = float(l_probs[LISTEN_BACKCHANNEL].item())
                p_spk = float(l_probs[LISTEN_SPEAK_ONSET].item())
                gate_latencies_ms.append((time.perf_counter() - t_g0) * 1000.0)

                if bc_cooldown > 0:
                    bc_cooldown -= 1

                # Two-tier hysteresis for SPEAK_ONSET (requires observed user speech in this turn):
                # high confidence fires immediately in 1 chunk; medium confidence confirms in 2 chunks.
                can_speak = ac_state.total_speech_chunks_in_turn >= int(self.cfg.speak_min_speech_chunks)
                if can_speak and p_spk >= float(self.cfg.tau_speak_fast):
                    speak_streak = int(self.cfg.speak_confirm_chunks)
                elif can_speak and p_spk >= float(self.cfg.tau_speak):
                    speak_streak += 1
                elif can_speak and speak_streak > 0 and p_spk >= float(self.cfg.tau_speak_low):
                    speak_streak += 1
                else:
                    speak_streak = 0

                if speak_streak >= int(self.cfg.speak_confirm_chunks):
                    # Trigger SPEAK_ONSET -> cleanly close user audio turn ONCE and open V14c assistant turn!
                    bc_pending_chunks_left = 0
                    bc_pending_frames = []
                    speak_streak = 0
                    mode = "SPEAKING"
                    speaking_elapsed_chunks = 0
                    barge_streak = 0
                    barge_gru_state = None
                    pending_user_audio.clear()
                    pending_user_enc.clear()
                    pending_user_ac.clear()
                    text_history.clear()
                    audio_history.clear()
                    il_mode = "TEXT"
                    il_speaking = False
                    il_text_done = False
                    il_slots_left = self.interleaved_n_text
                    il_turn_frames = 0

                    t_onset0 = time.perf_counter()
                    h_open = self._step_lm(self.speak_open_emb, cache)
                    h_asst_last = h_open[0, -1]
                    events.append(
                        {
                            "chunk": c_idx,
                            "ms": c_idx * CHUNK_MS,
                            "event": "SPEAK_ONSET",
                            "p_spk": round(p_spk, 4),
                            "p_bc": round(p_bc, 4),
                        }
                    )

                    # Immediately produce chunk c's text burst + first 2 audio frames (real-time TTFA!)
                    (
                        pred_text,
                        chunk_frames,
                        h_asst_last,
                        il_mode,
                        il_speaking,
                        il_text_done,
                        il_slots_left,
                        turn_done,
                        ttfa_info,
                    ) = self._advance_speaking_chunk(
                        cache=cache,
                        h_last=h_asst_last,
                        il_mode=il_mode,
                        il_speaking=il_speaking,
                        il_text_done=il_text_done,
                        il_slots_left=il_slots_left,
                        text_history=text_history,
                        audio_history=audio_history,
                        max_frames_left=int(self.cfg.max_asst_audio_frames_per_turn) - il_turn_frames,
                        measure_ttfa_t0=t_onset0,
                    )
                    il_turn_frames += len(chunk_frames)
                    if ttfa_info is not None:
                        ttfa_info["chunk"] = c_idx
                        turn_ttfas.append(ttfa_info)

                    if chunk_frames or pred_text:
                        is_silent = False
                        decision_kind = "speech_text" if pred_text else "speech_cont"
                    speaking_elapsed_chunks += 1

                    if turn_done or il_turn_frames >= int(self.cfg.max_asst_audio_frames_per_turn):
                        # Short utterance finished within this chunk -> cleanly reopen user stream
                        _ = self._step_lm(
                            self.reopen_after_im_end_emb if turn_done else self.close_and_reopen_user_emb,
                            cache,
                        )
                        mode = "LISTENING"
                        listen_gru_state = None
                        ac_state.reset_turn(has_had_speech=False)
                        events.append({"chunk": c_idx, "ms": c_idx * CHUNK_MS, "event": "UTTERANCE_EOS"})

                elif bc_pending_chunks_left > 0:
                    # Continue emitting multi-chunk side-chain backchannel (ZERO main KV-cache touch!)
                    is_silent = False
                    decision_kind = "backchannel"
                    take = min(AUDIO_OUT_FRAMES_PER_CHUNK, len(bc_pending_frames))
                    chunk_frames = bc_pending_frames[:take]
                    bc_pending_frames = bc_pending_frames[take:]
                    bc_pending_chunks_left -= 1
                    pred_text = ""

                elif (
                    bc_cooldown == 0
                    and ac_state.total_speech_chunks_in_turn >= int(self.cfg.bc_min_speech_chunks)
                    and p_bc >= float(self.cfg.tau_bc)
                ):
                    # Zero-KV-pollution side-chain BACKCHANNEL!
                    bc_text, bc_frames_all = self.bc_clips[bc_clip_cursor % len(self.bc_clips)]
                    bc_clip_cursor += 1
                    bc_cooldown = int(self.cfg.bc_cooldown_chunks)
                    is_silent = False
                    decision_kind = "backchannel"
                    pred_text = bc_text
                    chunk_frames = list(bc_frames_all[:AUDIO_OUT_FRAMES_PER_CHUNK])
                    rem = list(bc_frames_all[AUDIO_OUT_FRAMES_PER_CHUNK:])
                    bc_pending_frames = rem
                    bc_pending_chunks_left = max(0, (len(rem) + AUDIO_OUT_FRAMES_PER_CHUNK - 1) // AUDIO_OUT_FRAMES_PER_CHUNK)
                    events.append(
                        {
                            "chunk": c_idx,
                            "ms": c_idx * CHUNK_MS,
                            "event": "BACKCHANNEL",
                            "text": bc_text,
                            "p_bc": round(p_bc, 4),
                            "kv_polluted": False,
                        }
                    )
                else:
                    # Pure SILENT_LISTEN: 0 lm_head, 0 DepthDecoder, 3840 zero PCM samples!
                    is_silent = True
                    decision_kind = "silent"

            else:
                # SPEAKING state: buffer user audio in 3-chunk ring buffer & monitor BargeInGate!
                pending_user_audio.append(cur_proj)
                pending_user_enc.append(cur_enc)
                pending_user_ac.append(a_np)

                e_mean = cur_enc[0].mean(dim=0).to(dtype=torch.float32)  # [768]
                extra_t = torch.tensor(
                    [
                        min(speaking_elapsed_chunks / 40.0, 3.0),
                        1.0 if speaking_elapsed_chunks >= int(self.cfg.barge_min_speaking_chunks) else 0.0,
                    ],
                    device=self.dev,
                    dtype=torch.float32,
                )

                t_g0 = time.perf_counter()
                b_logits, barge_gru_state = self.barge_gate.step(e_mean, a_t, extra_t, barge_gru_state)
                b_probs = F.softmax(b_logits, dim=-1)
                p_barge = float(b_probs[BARGE_YIELD].item())
                gate_latencies_ms.append((time.perf_counter() - t_g0) * 1000.0)

                can_barge = (
                    speaking_elapsed_chunks >= int(self.cfg.barge_min_speaking_chunks)
                    and ac_state.last_snr_db >= float(self.cfg.barge_min_snr_db)
                )
                if can_barge and p_barge >= float(self.cfg.tau_barge):
                    barge_streak += 1
                else:
                    barge_streak = 0

                if barge_streak >= int(self.cfg.barge_confirm_chunks):
                    # YIELD_BARGE_IN: stop speaking IMMEDIATELY, close assistant turn cleanly,
                    # reopen user continuous stream, and LOSSLESSLY REPLAY buffered user onset chunks!
                    is_silent = True
                    decision_kind = "barge_in_yield"
                    pred_text = ""
                    chunk_frames = []

                    if not il_text_done:
                        _ = self._step_lm(self.text_end_emb, cache)
                    _ = self._step_lm(self.close_and_reopen_user_emb, cache)

                    # Replay last `barge_replay_chunks` buffered user audio chunks losslessly into KV-cache!
                    replay_n = min(len(pending_user_audio), int(self.cfg.barge_replay_chunks))
                    replay_list = list(pending_user_audio)[-replay_n:]
                    replay_ac_list = list(pending_user_ac)[-replay_n:]
                    listen_gru_state = None
                    ac_state.reset_turn(has_had_speech=True)
                    for r_emb, r_ac in zip(replay_list, replay_ac_list):
                        h_r = self._step_lm(r_emb, cache)
                        _, listen_gru_state = self.listen_gate.step(
                            h_r[0, -1].to(dtype=torch.float32),
                            torch.from_numpy(r_ac).to(device=self.dev, dtype=torch.float32),
                            listen_gru_state,
                        )

                    mode = "LISTENING"
                    speaking_elapsed_chunks = 0
                    barge_streak = 0
                    speak_streak = 0
                    barge_gru_state = None
                    pending_user_audio.clear()
                    pending_user_enc.clear()
                    pending_user_ac.clear()
                    events.append(
                        {
                            "chunk": c_idx,
                            "ms": c_idx * CHUNK_MS,
                            "event": "YIELD_BARGE_IN",
                            "p_barge": round(p_barge, 4),
                            "replayed_chunks": replay_n,
                        }
                    )
                else:
                    # CONTINUE_SPEAK: emit next 2 audio frames (plus 6 text tokens every 6th chunk)
                    assert h_asst_last is not None
                    (
                        pred_text,
                        chunk_frames,
                        h_asst_last,
                        il_mode,
                        il_speaking,
                        il_text_done,
                        il_slots_left,
                        turn_done,
                        _,
                    ) = self._advance_speaking_chunk(
                        cache=cache,
                        h_last=h_asst_last,
                        il_mode=il_mode,
                        il_speaking=il_speaking,
                        il_text_done=il_text_done,
                        il_slots_left=il_slots_left,
                        text_history=text_history,
                        audio_history=audio_history,
                        max_frames_left=int(self.cfg.max_asst_audio_frames_per_turn) - il_turn_frames,
                        measure_ttfa_t0=None,
                    )
                    il_turn_frames += len(chunk_frames)
                    if chunk_frames or pred_text:
                        is_silent = False
                        decision_kind = "speech_text" if pred_text else "speech_cont"
                    else:
                        is_silent = True
                        decision_kind = "silent"
                    speaking_elapsed_chunks += 1

                    if turn_done or il_turn_frames >= int(self.cfg.max_asst_audio_frames_per_turn):
                        _ = self._step_lm(
                            self.reopen_after_im_end_emb if turn_done else self.close_and_reopen_user_emb,
                            cache,
                        )
                        mode = "LISTENING"
                        speaking_elapsed_chunks = 0
                        barge_streak = 0
                        speak_streak = 0
                        listen_gru_state = None
                        barge_gru_state = None
                        pending_user_audio.clear()
                        pending_user_enc.clear()
                        pending_user_ac.clear()
                        ac_state.reset_turn(has_had_speech=False)
                        events.append(
                            {
                                "chunk": c_idx,
                                "ms": c_idx * CHUNK_MS,
                                "event": "UTTERANCE_EOS" if turn_done else "UTTERANCE_MAXLEN_STOP",
                                "turn_frames": il_turn_frames,
                            }
                        )

            # Record audio timeline segments (strictly 2 frames / 3840 samples per 160 ms chunk!)
            if not is_silent and chunk_frames:
                # Pad 1-frame final EOS tail chunk to 2 frames cleanly or keep exact frame count?
                # Keep exact frames for LiquidCodec, track exact chunk alignment in timeline!
                if not ep_segments or ep_segments[-1][0] != "spoken":
                    ep_segments.append(("spoken", []))
                ep_segments[-1][1].extend(chunk_frames)
                total_audio_frames += len(chunk_frames)
            else:
                if ep_segments and ep_segments[-1][0] == "silent":
                    ep_segments[-1] = ("silent", int(ep_segments[-1][1]) + 1)
                else:
                    ep_segments.append(("silent", 1))

            _sync_device(self.dev)
            chunk_ms = (time.perf_counter() - t_chunk0) * 1000.0

            pred_chunks.append(
                {
                    "chunk_index": c_idx,
                    "is_silent": bool(is_silent),
                    "decision_kind": decision_kind,
                    "spoken_text": pred_text,
                    "background_actions": [],
                    "latency_ms": round(chunk_ms, 3),
                }
            )

        return {
            "episode_id": ep["episode_id"],
            "chunks": pred_chunks,
            "segments": ep_segments,
            "events": events,
            "turn_ttfas": turn_ttfas,
            "gate_latencies_ms": gate_latencies_ms,
            "num_decoded_audio_frames": total_audio_frames,
        }

    @torch.no_grad()
    def _advance_speaking_chunk(
        self,
        *,
        cache: DynamicCache,
        h_last: torch.Tensor,
        il_mode: str,
        il_speaking: bool,
        il_text_done: bool,
        il_slots_left: int,
        text_history: Deque[int],
        audio_history: Deque[torch.Tensor],
        max_frames_left: int,
        measure_ttfa_t0: Optional[float],
    ) -> Tuple[str, List[torch.Tensor], torch.Tensor, str, bool, bool, int, bool, Optional[Dict[str, Any]]]:
        """Advance native V14c interleaved generation for exactly 1 chunk (up to 2 audio frames)."""
        from eval_zh_duplex import _fast_sample_audio_frame

        gen_text_ids: List[int] = []
        chunk_frames: List[torch.Tensor] = []
        turn_done = False
        ttfa_mixed_ms: Optional[float] = None
        ttfa_first_audio_ms: Optional[float] = None
        auto_mixed = False
        max_steps_guard = 32  # Prevent runaway text-only loops inside one chunk

        steps = 0
        while len(chunk_frames) < AUDIO_OUT_FRAMES_PER_CHUNK and len(chunk_frames) < max_frames_left and steps < max_steps_guard:
            steps += 1
            in_audio_slot = (il_mode == "AUDIO") or (il_mode == "INTERLEAVED" and il_speaking)
            if in_audio_slot:
                hist = torch.stack(tuple(audio_history)) if audio_history else None
                codes = _fast_sample_audio_frame(
                    self.full_omni,
                    h_last,
                    temperature=float(self.cfg.audio_temperature),
                    repetition_penalty=float(self.cfg.audio_repetition_penalty),
                    history=hist,
                )
                is_eos = bool((codes == self.eos_code).any())
                if is_eos:
                    codes_eos = torch.full_like(codes, self.eos_code)
                    f_emb = self.omni.get_audio_out_embeds(codes_eos.unsqueeze(0)).unsqueeze(0).to(dtype=self.dtype)
                    h_last = self._step_lm(f_emb, cache)[0, -1]
                    il_mode = "TEXT"
                    il_speaking = False
                    # Consume trailing `<|im_end|>` so KV-cache is cleanly closed
                    t_logits = self.lm_head(h_last)
                    tid = _sample_text_token_greedy_rep(
                        t_logits,
                        suppress_ids=self.placeholder_ids,
                        repetition_penalty=1.0,
                        history_ids=None,
                    )
                    if tid in self.eos_token_ids:
                        h_last = self._step_lm(self._embed_ids([tid]), cache)[0, -1]
                    else:
                        h_last = self._step_lm(self._embed_ids([self.im_end_id]), cache)[0, -1]
                    turn_done = True
                    break
                else:
                    if measure_ttfa_t0 is not None and ttfa_first_audio_ms is None:
                        _sync_device(self.dev)
                        ttfa_first_audio_ms = round((time.perf_counter() - measure_ttfa_t0) * 1000.0, 1)
                    audio_history.append(codes)
                    chunk_frames.append(codes)
                    f_emb = self.omni.get_audio_out_embeds(codes.unsqueeze(0)).unsqueeze(0).to(dtype=self.dtype)
                    h_last = self._step_lm(f_emb, cache)[0, -1]
                    if il_mode == "INTERLEAVED" and not il_text_done:
                        il_slots_left -= 1
                        if il_slots_left == 0:
                            il_speaking = False
                            il_slots_left = self.interleaved_n_text
            else:
                t_logits = self.lm_head(h_last)
                tid = _sample_text_token_greedy_rep(
                    t_logits,
                    suppress_ids=self.placeholder_ids,
                    repetition_penalty=float(self.cfg.text_repetition_penalty),
                    history_ids=list(text_history),
                )
                text_history.append(tid)
                h_last = self._step_lm(self._embed_ids([tid]), cache)[0, -1]

                if tid == self.text_end_id:
                    if il_mode == "INTERLEAVED":
                        il_text_done = True
                        il_speaking = True
                    else:
                        # Text-only finish -> close with `<|im_end|>`
                        h_last = self._step_lm(self._embed_ids([self.im_end_id]), cache)[0, -1]
                        turn_done = True
                        break
                elif tid in self.eos_token_ids:
                    turn_done = True
                    break
                elif il_mode == "INTERLEAVED":
                    gen_text_ids.append(tid)
                    if not il_text_done:
                        il_slots_left -= 1
                        if il_slots_left == 0:
                            il_speaking = True
                            il_slots_left = self.interleaved_n_audio
                elif tid == self.mixed_start_id:
                    auto_mixed = True
                    if measure_ttfa_t0 is not None and ttfa_mixed_ms is None:
                        _sync_device(self.dev)
                        ttfa_mixed_ms = round((time.perf_counter() - measure_ttfa_t0) * 1000.0, 1)
                    il_mode = "INTERLEAVED"
                    il_speaking = False
                    il_text_done = False
                    il_slots_left = self.interleaved_n_text
                elif tid == self.audio_start_id:
                    il_mode = "AUDIO"
                    il_speaking = True
                else:
                    # Fallback: if model emitted a visible text token before `<|mixed_start|>`
                    gen_text_ids.append(tid)
                    if steps >= 2 and il_mode == "TEXT":
                        # Force enter interleaved so speech output never silently drops
                        h_last = self._step_lm(self.mixed_start_emb, cache)[0, -1]
                        il_mode = "INTERLEAVED"
                        il_speaking = False
                        il_text_done = False
                        il_slots_left = self.interleaved_n_text

        pred_text = self.processor.tokenizer.decode(gen_text_ids, skip_special_tokens=True) if gen_text_ids else ""
        pred_text = pred_text.replace("<think>", "").replace("</think>", "")
        ttfa_info = (
            {
                "auto_mixed_start": auto_mixed,
                "ttfa_mixed_start_ms": ttfa_mixed_ms,
                "ttfa_first_audio_ms": ttfa_first_audio_ms,
            }
            if measure_ttfa_t0 is not None
            else None
        )
        return (
            pred_text,
            chunk_frames,
            h_last,
            il_mode,
            il_speaking,
            il_text_done,
            il_slots_left,
            turn_done,
            ttfa_info,
        )
