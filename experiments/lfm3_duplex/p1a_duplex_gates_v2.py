#!/usr/bin/env python3
"""Stage-2b P1a Full-Duplex Gates v2 (`DuplexListenGateV2`, `BargeInGateV2`) & 160 ms Closed-Loop Engine.

Upgrades Stage-2 v1 while preserving 100% strict causality, frozen `V14c`, `<1.0 MB` weight budget,
`<0.1 ms/step` MPS latency, and 1:1 Rust `crates/lfm3-duplex` friendliness:
  1. `CausalAcousticStateV2` (14-dim):
     - Fixes v1's 32.4% loud-speech false-silence bug (`mid_r > 0.25` -> `(low_r + mid_r) > 0.35`,
       including Mandarin fundamental/F1 80-300 Hz).
     - Adds 2 strictly causal micro-pause features: `dip_from_speech` (`(rms_db - speech_rms_ema)/25`)
       and `prev_speech_run / 25.0` (preserves pre-pause continuous speech duration across 1-2 chunk dips).
  2. `DuplexListenGateV2` (~135K params, 48% smaller than v1):
     - Balanced dual-branch LayerNorm fusion (`h_proj(2048->48)+LN` + `a_proj(14->32)+LN`) so 2048-dim
       `RMSNorm(h_lm)` (L2 norm 45.25) no longer drowns 14-dim acoustic micro-pause features (L2 norm 2.5).
     - Direct acoustic shortcut into the final linear head (`cat[gru_out+skip, a_emb] -> 2`) for zero-inertia
       micro-pause backchannel sensitivity and fast post-side-talk turn-end recovery.
     - Decoupled 2-head Bernoulli logits (`[p_bc, p_spk] = sigmoid(logits)`) so `BACKCHANNEL` never steals
       softmax probability mass from `SPEAK_ONSET`.
  3. Clean 1:1 Rust-friendly state-machine coupling:
     - Independent `BACKCHANNEL` and `SPEAK_ONSET` cooldowns (zero post-BC lock on `SPEAK_ONSET`).
     - Post-BC turn-end upgrade: if `BACKCHANNEL` fired and user does NOT resume speech (`silence_run >= 3`
       within `post_bc_window_chunks`), relax `SPEAK_ONSET` threshold to `tau_speak_post_bc` so a pause-edge
       backchannel cleanly upgrades into a full answer turn.
     - Backchannel eligibility requires `silence_run <= bc_max_silence_chunks` (only emit at live narrative
       micro-pauses, never deep into dead silence).
"""

from __future__ import annotations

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

from p1a_duplex_gates import (
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_IN_SAMPLES_PER_CHUNK,
    AUDIO_OUT_FRAMES_PER_CHUNK,
    AUDIO_OUT_SAMPLE_RATE,
    AUDIO_OUT_SAMPLES_PER_CHUNK,
    BARGE_CONTINUE,
    BARGE_EXTRA_DIM,
    BARGE_YIELD,
    CHUNK_MS,
    LISTEN_BACKCHANNEL,
    LISTEN_SILENT,
    LISTEN_SPEAK_ONSET,
    MODEL_DIR,
    QA_SYSTEM_PROMPT,
    TTS_INTERLEAVED_ZH_SYS,
    V14C_CKPT_DIR,
    BargeInGate,
    P1aDuplexEngine,
    RMSNorm,
    _sample_text_token_greedy_rep,
    _sync_device,
    build_p1a_template_ids,
    count_parameters,
)

ACOUSTIC_FEAT_DIM_V2 = 14
LISTEN_BC_HEAD_IDX = 0
LISTEN_SPK_HEAD_IDX = 1


@dataclass
class P1aGateConfigV2:
    """Architecture + val-only calibrated inference thresholds for `P1a` gates v2."""

    lm_hidden_dim: int = 2048
    enc_hidden_dim: int = 768
    acoustic_dim: int = ACOUSTIC_FEAT_DIM_V2
    listen_h_proj_dim: int = 48
    listen_a_proj_dim: int = 32
    listen_gru_dim: int = 64
    barge_gru_dim: int = 64
    h_dropout: float = 0.40
    dropout: float = 0.25

    # Calibrated STRICTLY on val.jsonl (never tuned on E01-E10)
    tau_speak: float = 0.48
    tau_speak_low: float = 0.33
    tau_speak_fast: float = 0.85
    tau_speak_post_bc: float = 0.05
    post_bc_min_silence_chunks: int = 4
    post_bc_hold_chunks: int = 4
    post_bc_window_chunks: int = 8
    speak_confirm_chunks: int = 2
    speak_min_speech_chunks: int = 2

    tau_bc: float = 0.44
    bc_cooldown_chunks: int = 14
    bc_min_turn_chunks: int = 8
    bc_min_silence_chunks: int = 1
    bc_max_silence_chunks: int = 3
    bc_emit_chunks: int = 1

    tau_barge: float = 0.65
    barge_confirm_chunks: int = 1
    barge_min_speaking_chunks: int = 3
    barge_replay_chunks: int = 2
    barge_min_snr_db: float = 4.0

    # V14c locked generation hyperparameters (unchanged from Stage-2)
    audio_temperature: float = 0.4
    audio_repetition_penalty: float = 1.2
    audio_repetition_window: int = 64
    text_repetition_penalty: float = 1.1
    text_repetition_window: int = 32
    max_asst_audio_frames_per_turn: int = 220
    idle_compact_silent_chunks: int = 160

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "P1aGateConfigV2":
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class CausalAcousticStateV2:
    """Strictly causal 14-dim per-160 ms acoustic feature extractor (zero lookahead, 1:1 Rust portable)."""

    def __init__(self, sample_rate: int = AUDIO_IN_SAMPLE_RATE) -> None:
        self.sr = int(sample_rate)
        self.reset_episode()

    def reset_episode(self) -> None:
        self.noise_floor_db: Optional[float] = None
        self.prev_rms_db: float = -80.0
        self.speech_rms_ema: float = -28.0
        self.reset_turn(has_had_speech=False)

    def reset_turn(self, *, has_had_speech: bool = False) -> None:
        self.silence_run: int = 0
        self.speech_run: int = 0
        self.prev_speech_run: int = 0
        self.total_speech_chunks_in_turn: int = 2 if has_had_speech else 0
        self.has_had_speech: bool = bool(has_had_speech)
        self.turn_chunks: int = 0
        self.last_snr_db: float = 0.0
        self.speech_rms_ema = -28.0

    def step(self, pcm_16k: Sequence[float]) -> np.ndarray:
        """Compute causal 14-dim acoustic feature vector from a single 160 ms PCM slice."""
        arr = np.asarray(pcm_16k, dtype=np.float32)
        if arr.size == 0:
            arr = np.zeros(AUDIO_IN_SAMPLES_PER_CHUNK, dtype=np.float32)

        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        peak = float(np.max(np.abs(arr)) + 1e-12)
        rms_db = max(-85.0, min(0.0, 20.0 * math.log10(rms)))
        peak_db = max(-85.0, min(0.0, 20.0 * math.log10(peak)))
        zcr = float(np.mean((arr[:-1] * arr[1:]) < 0.0)) if arr.size > 1 else 0.0

        spec = np.abs(np.fft.rfft(arr * np.hanning(arr.size))) ** 2
        freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(self.sr))
        tot_e = float(np.sum(spec) + 1e-12)
        low_r = float(np.sum(spec[(freqs >= 80.0) & (freqs < 300.0)]) / tot_e)
        mid_r = float(np.sum(spec[(freqs >= 300.0) & (freqs < 3400.0)]) / tot_e)
        high_r = float(np.sum(spec[freqs >= 3400.0]) / tot_e)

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

        # Voice-band VAD covering F0/F1 (80-300 Hz) + formants (300-3400 Hz)
        is_voice_like = (rms_db > -44.0) and (snr_db > 8.0) and ((low_r + mid_r) > 0.35)
        if is_voice_like:
            self.speech_run += 1
            self.prev_speech_run = self.speech_run
            self.silence_run = 0
            self.total_speech_chunks_in_turn += 1
            if self.total_speech_chunks_in_turn >= 2:
                self.has_had_speech = True
            self.speech_rms_ema = 0.85 * self.speech_rms_ema + 0.15 * rms_db
        else:
            self.silence_run += 1
            if self.silence_run >= 2:
                self.speech_run = 0

        dip_from_speech = max(-2.0, min(1.0, (rms_db - self.speech_rms_ema) / 25.0))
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
                min(self.turn_chunks / 25.0, 1.0),
                dip_from_speech,
                min(self.prev_speech_run / 25.0, 3.0),
            ],
            dtype=np.float32,
        )


class DuplexListenGateV2(nn.Module):
    """Strictly causal O(1) dual-branch listen gate outputting decoupled `[logit_bc, logit_spk]`."""

    def __init__(
        self,
        lm_hidden_dim: int = 2048,
        acoustic_dim: int = ACOUSTIC_FEAT_DIM_V2,
        h_proj_dim: int = 48,
        a_proj_dim: int = 32,
        gru_dim: int = 64,
        h_dropout: float = 0.45,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.lm_hidden_dim = int(lm_hidden_dim)
        self.acoustic_dim = int(acoustic_dim)
        self.h_proj_dim = int(h_proj_dim)
        self.a_proj_dim = int(a_proj_dim)
        self.gru_dim = int(gru_dim)

        self.h_norm = RMSNorm(lm_hidden_dim)
        self.h_drop = nn.Dropout(h_dropout)
        self.h_proj = nn.Linear(lm_hidden_dim, h_proj_dim)
        self.h_ln = nn.LayerNorm(h_proj_dim)

        self.a_proj = nn.Linear(acoustic_dim, a_proj_dim)
        self.a_ln = nn.LayerNorm(a_proj_dim)

        in_dim = h_proj_dim + a_proj_dim
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(in_dim, gru_dim, num_layers=1, batch_first=True)
        self.skip_proj = nn.Linear(in_dim, gru_dim)
        self.out_ln = nn.LayerNorm(gru_dim)
        self.head = nn.Linear(gru_dim + a_proj_dim, 2)  # [logit_bc, logit_spk]

    def forward(
        self,
        h_lm: torch.Tensor,
        a_feat: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        reset_at: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_emb = self.h_ln(F.silu(self.h_proj(self.h_drop(self.h_norm(h_lm)))))
        a_emb = self.a_ln(F.silu(self.a_proj(a_feat)))
        x = self.drop(torch.cat([h_emb, a_emb], dim=-1))
        if reset_at is not None and 0 < reset_at < x.shape[1]:
            g1, _ = self.gru(x[:, :reset_at], state)
            g2, new_state = self.gru(x[:, reset_at:], None)
            gru_out = torch.cat([g1, g2], dim=1)
        else:
            gru_out, new_state = self.gru(x, state)
        y = self.out_ln(gru_out + self.skip_proj(x))
        logits = self.head(torch.cat([y, a_emb], dim=-1))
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


def save_p1a_gates_v2_safetensors(
    path: Path,
    listen_gate: DuplexListenGateV2,
    barge_gate: BargeInGate,
    cfg: P1aGateConfigV2,
    *,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """Export v2 gates into a single lightweight `p1a_gates_v2.safetensors` (+ JSON metadata)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for k, v in listen_gate.state_dict().items():
        tensors[f"listen_gate.{k}"] = v.detach().to(device="cpu", dtype=dtype).contiguous()
    for k, v in barge_gate.state_dict().items():
        tensors[f"barge_in_gate.{k}"] = v.detach().to(device="cpu", dtype=dtype).contiguous()

    meta = {
        "format": "lfm3-duplex-p1a-gates-v2",
        "config_json": json.dumps(cfg.to_dict(), ensure_ascii=False),
        "listen_gate_params": str(count_parameters(listen_gate)),
        "barge_in_gate_params": str(count_parameters(barge_gate)),
        "total_params": str(count_parameters(listen_gate) + count_parameters(barge_gate)),
    }
    save_safetensors(tensors, str(path), metadata=meta)
    cfg_path = path.with_name("p1a_gates_v2_config.json")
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


def load_p1a_gates_v2_safetensors(
    path: Path,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[DuplexListenGateV2, BargeInGate, P1aGateConfigV2]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if "config_json" in meta:
        cfg = P1aGateConfigV2.from_dict(json.loads(meta["config_json"]))
    else:
        cfg_path = path.with_name("p1a_gates_v2_config.json")
        cfg = P1aGateConfigV2.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))

    sd = load_safetensors(str(path), device="cpu")
    listen_sd = {
        k[len("listen_gate."):]: v.to(device=device, dtype=dtype)
        for k, v in sd.items()
        if k.startswith("listen_gate.")
    }
    barge_sd = {
        k[len("barge_in_gate."):]: v.to(device=device, dtype=dtype)
        for k, v in sd.items()
        if k.startswith("barge_in_gate.")
    }

    listen_gate = DuplexListenGateV2(
        lm_hidden_dim=cfg.lm_hidden_dim,
        acoustic_dim=cfg.acoustic_dim,
        h_proj_dim=cfg.listen_h_proj_dim,
        a_proj_dim=cfg.listen_a_proj_dim,
        gru_dim=cfg.listen_gru_dim,
        h_dropout=0.0,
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


class P1aDuplexEngineV2(P1aDuplexEngine):
    """Real 160 ms step-by-step Python P1a v2 closed-loop engine on frozen `V14c`."""

    def __init__(
        self,
        full_omni: Any,
        processor: Any,
        listen_gate: DuplexListenGateV2,
        barge_gate: BargeInGate,
        cfg: P1aGateConfigV2,
        *,
        device: str = "mps",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__(
            full_omni,
            processor,
            listen_gate,  # type: ignore[arg-type]
            barge_gate,
            cfg,          # type: ignore[arg-type]
            device=device,
            dtype=dtype,
        )
        self.cfg_v2: P1aGateConfigV2 = cfg

    @torch.no_grad()
    def run_episode(
        self,
        ep: Dict[str, Any],
        wav_16k: Sequence[float],
        *,
        seed: int = 20261225,
    ) -> Dict[str, Any]:
        """Run true 160 ms chunk-by-chunk P1a v2 full-duplex closed-loop inference."""
        torch.manual_seed(int(seed))
        if self.dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            torch.mps.manual_seed(int(seed))

        full_pcm = np.asarray(wav_16k, dtype=np.float32)
        n_chunks = len(ep["chunks"])

        cache = DynamicCache(config=self.lm.config)
        _ = self._step_lm(self.prefill_emb, cache)

        feat_cache = None
        enc_cache = None
        prime_bf, feat_cache = self.fe.stream(
            [0.0] * 1280, feat_cache, is_final=False, sampling_rate=AUDIO_IN_SAMPLE_RATE
        )
        if prime_bf["input_features"].shape[-1] > 0:
            _, enc_cache = self.ae.stream(prime_bf["input_features"].to(self.dev), enc_cache, is_final=False)

        last_enc_768 = torch.zeros((1, 2, self.enc_dim), device=self.dev, dtype=self.dtype)

        ac_state = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
        listen_gru_state: Optional[torch.Tensor] = None
        barge_gru_state: Optional[torch.Tensor] = None

        mode = "LISTENING"
        pending_user_audio: Deque[torch.Tensor] = deque(maxlen=3)
        pending_user_enc: Deque[torch.Tensor] = deque(maxlen=3)
        pending_user_ac: Deque[np.ndarray] = deque(maxlen=3)

        # Listening gate hysteresis, decoupled BC cooldown, and post-BC turn-end tracker
        speak_streak = 0
        bc_cooldown = 0
        since_bc: Optional[int] = None
        prev_silence_run = 0
        bc_pending_chunks_left = 0
        bc_pending_frames: List[torch.Tensor] = []
        bc_clip_cursor = 0
        pure_silent_listen_chunks = 0

        # Speaking state (exact V14c native interleaved)
        speaking_elapsed_chunks = 0
        barge_streak = 0
        h_asst_last: Optional[torch.Tensor] = None
        il_mode = "TEXT"
        il_speaking = False
        il_text_done = False
        il_slots_left = self.interleaved_n_text
        il_turn_frames = 0
        text_history: Deque[int] = deque(maxlen=int(self.cfg_v2.text_repetition_window))
        audio_history: Deque[torch.Tensor] = deque(maxlen=int(self.cfg_v2.audio_repetition_window))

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

            # 1. Always advance causal 160 ms user AudioEncoderStream + 14-dim acoustic stats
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

            a_np = ac_state.step(pcm_slice)
            a_t = torch.from_numpy(a_np).to(device=self.dev, dtype=torch.float32)

            is_silent = True
            decision_kind = "silent"
            pred_text = ""
            chunk_frames: List[torch.Tensor] = []

            if mode == "LISTENING":
                h_seq = self._step_lm(cur_proj, cache)
                h_last = h_seq[0, -1].to(dtype=torch.float32)

                if not ac_state.has_had_speech and ac_state.last_snr_db < 6.0:
                    pure_silent_listen_chunks += 1
                else:
                    pure_silent_listen_chunks = 0

                if (
                    pure_silent_listen_chunks >= int(self.cfg_v2.idle_compact_silent_chunks)
                    and bc_pending_chunks_left == 0
                ):
                    cache = DynamicCache(config=self.lm.config)
                    _ = self._step_lm(self.prefill_emb, cache)
                    pure_silent_listen_chunks = 0
                    listen_gru_state = None
                    since_bc = None
                    events.append({"chunk": c_idx, "ms": c_idx * CHUNK_MS, "event": "IDLE_COMPACT_RESET"})

                t_g0 = time.perf_counter()
                l_logits, listen_gru_state = self.listen_gate.step(h_last, a_t, listen_gru_state)
                l_probs = torch.sigmoid(l_logits)
                p_bc = float(l_probs[LISTEN_BC_HEAD_IDX].item())
                p_spk = float(l_probs[LISTEN_SPK_HEAD_IDX].item())
                gate_latencies_ms.append((time.perf_counter() - t_g0) * 1000.0)

                if bc_cooldown > 0:
                    bc_cooldown -= 1

                # Advance post-BC tracker: resets immediately if user resumes speaking!
                if since_bc is not None:
                    since_bc += 1
                    if ac_state.speech_run >= 2 or since_bc > int(self.cfg_v2.post_bc_window_chunks) + 2:
                        since_bc = None

                # Post-BC grace hold: prevent premature mid-narrative SPEAK_ONSET during short
                # 1-3 chunk breath pauses immediately after BACKCHANNEL, while still allowing
                # sustained-silence (>= post_bc_min_silence_chunks) turn-end upgrade!
                post_bc_hold = (
                    since_bc is not None
                    and 1 <= since_bc <= int(self.cfg_v2.post_bc_hold_chunks)
                    and ac_state.silence_run < int(self.cfg_v2.post_bc_min_silence_chunks)
                )

                # Clean post-BC sustained-silence turn-end upgrade (no post-BC lock on SPEAK_ONSET!)
                post_bc_upgrade = (
                    since_bc is not None
                    and 2 <= since_bc <= int(self.cfg_v2.post_bc_window_chunks)
                    and ac_state.silence_run >= int(self.cfg_v2.post_bc_min_silence_chunks)
                )
                eff_tau = (
                    min(float(self.cfg_v2.tau_speak), float(self.cfg_v2.tau_speak_post_bc))
                    if post_bc_upgrade
                    else float(self.cfg_v2.tau_speak)
                )
                eff_low = (
                    min(float(self.cfg_v2.tau_speak_low), float(self.cfg_v2.tau_speak_post_bc) * 0.8)
                    if post_bc_upgrade
                    else float(self.cfg_v2.tau_speak_low)
                )

                can_speak = (
                    (not post_bc_hold)
                    and ac_state.has_had_speech
                    and (ac_state.total_speech_chunks_in_turn >= int(self.cfg_v2.speak_min_speech_chunks))
                )
                if can_speak and p_spk >= float(self.cfg_v2.tau_speak_fast):
                    speak_streak = int(self.cfg_v2.speak_confirm_chunks)
                elif can_speak and p_spk >= eff_tau:
                    speak_streak += 1
                elif can_speak and speak_streak > 0 and p_spk >= eff_low:
                    speak_streak += 1
                else:
                    speak_streak = 0

                near_pause = (
                    int(self.cfg_v2.bc_min_silence_chunks) <= ac_state.silence_run <= int(self.cfg_v2.bc_max_silence_chunks)
                ) or (
                    ac_state.silence_run == 0
                    and int(self.cfg_v2.bc_min_silence_chunks) <= prev_silence_run <= int(self.cfg_v2.bc_max_silence_chunks)
                )

                if speak_streak >= int(self.cfg_v2.speak_confirm_chunks):
                    bc_pending_chunks_left = 0
                    bc_pending_frames = []
                    speak_streak = 0
                    since_bc = None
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
                            "post_bc_upgrade": bool(post_bc_upgrade),
                        }
                    )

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
                        max_frames_left=int(self.cfg_v2.max_asst_audio_frames_per_turn) - il_turn_frames,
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

                    if turn_done or il_turn_frames >= int(self.cfg_v2.max_asst_audio_frames_per_turn):
                        _ = self._step_lm(
                            self.reopen_after_im_end_emb if turn_done else self.close_and_reopen_user_emb,
                            cache,
                        )
                        mode = "LISTENING"
                        listen_gru_state = None
                        since_bc = None
                        ac_state.reset_turn(has_had_speech=False)
                        events.append({"chunk": c_idx, "ms": c_idx * CHUNK_MS, "event": "UTTERANCE_EOS"})

                elif bc_pending_chunks_left > 0:
                    is_silent = False
                    decision_kind = "backchannel"
                    take = min(AUDIO_OUT_FRAMES_PER_CHUNK, len(bc_pending_frames))
                    chunk_frames = bc_pending_frames[:take]
                    bc_pending_frames = bc_pending_frames[take:]
                    bc_pending_chunks_left -= 1
                    pred_text = ""

                elif (
                    bc_cooldown == 0
                    and ac_state.has_had_speech
                    and ac_state.turn_chunks >= int(self.cfg_v2.bc_min_turn_chunks)
                    and near_pause
                    and p_bc >= float(self.cfg_v2.tau_bc)
                ):
                    bc_text, bc_frames_all = self.bc_clips[bc_clip_cursor % len(self.bc_clips)]
                    bc_clip_cursor += 1
                    bc_cooldown = int(self.cfg_v2.bc_cooldown_chunks)
                    since_bc = 0
                    speak_streak = 0
                    is_silent = False
                    decision_kind = "backchannel"
                    pred_text = bc_text
                    chunk_frames = list(bc_frames_all[:AUDIO_OUT_FRAMES_PER_CHUNK])
                    rem = list(bc_frames_all[AUDIO_OUT_FRAMES_PER_CHUNK:])
                    bc_pending_frames = rem
                    bc_pending_chunks_left = max(
                        0, (len(rem) + AUDIO_OUT_FRAMES_PER_CHUNK - 1) // AUDIO_OUT_FRAMES_PER_CHUNK
                    )
                    events.append(
                        {
                            "chunk": c_idx,
                            "ms": c_idx * CHUNK_MS,
                            "event": "BACKCHANNEL",
                            "text": bc_text,
                            "p_bc": round(p_bc, 4),
                            "p_spk": round(p_spk, 4),
                            "kv_polluted": False,
                        }
                    )
                else:
                    is_silent = True
                    decision_kind = "silent"

                prev_silence_run = ac_state.silence_run

            else:
                # SPEAKING state: ring buffer + parallel BargeInGate
                pending_user_audio.append(cur_proj)
                pending_user_enc.append(cur_enc)
                pending_user_ac.append(a_np)

                e_src = cur_proj if self.barge_gate.enc_hidden_dim == self.hidden_dim else cur_enc
                e_mean = e_src[0].mean(dim=0).to(dtype=torch.float32)
                extra_t = torch.tensor(
                    [
                        min(speaking_elapsed_chunks / 40.0, 3.0),
                        1.0 if speaking_elapsed_chunks >= int(self.cfg_v2.barge_min_speaking_chunks) else 0.0,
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
                    speaking_elapsed_chunks >= int(self.cfg_v2.barge_min_speaking_chunks)
                    and ac_state.last_snr_db >= float(self.cfg_v2.barge_min_snr_db)
                )
                if can_barge and p_barge >= float(self.cfg_v2.tau_barge):
                    barge_streak += 1
                else:
                    barge_streak = 0

                if barge_streak >= int(self.cfg_v2.barge_confirm_chunks):
                    is_silent = True
                    decision_kind = "barge_in_yield"
                    pred_text = ""
                    chunk_frames = []

                    if not il_text_done:
                        _ = self._step_lm(self.text_end_emb, cache)
                    _ = self._step_lm(self.close_and_reopen_user_emb, cache)

                    replay_n = min(len(pending_user_audio), int(self.cfg_v2.barge_replay_chunks))
                    replay_list = list(pending_user_audio)[-replay_n:]
                    replay_ac_list = list(pending_user_ac)[-replay_n:]
                    listen_gru_state = None
                    since_bc = None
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
                    prev_silence_run = 0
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
                        max_frames_left=int(self.cfg_v2.max_asst_audio_frames_per_turn) - il_turn_frames,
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

                    if turn_done or il_turn_frames >= int(self.cfg_v2.max_asst_audio_frames_per_turn):
                        _ = self._step_lm(
                            self.reopen_after_im_end_emb if turn_done else self.close_and_reopen_user_emb,
                            cache,
                        )
                        mode = "LISTENING"
                        speaking_elapsed_chunks = 0
                        barge_streak = 0
                        speak_streak = 0
                        since_bc = None
                        prev_silence_run = 0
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

            if not is_silent and chunk_frames:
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
