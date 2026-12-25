#!/usr/bin/env python3
"""Offline 160 ms dual-track interactive simulator, God-view Teacher harness,
and BaseRSI ReGap / Site-Test capture engine for `lfm3-duplex` (`v6_onset_only`).

Designed for Phase 1 `ReKey` feasibility probing on frozen merged `v6_merged_model`
(`T=1` 24-layer `LFM3-Omni-2B`) without modifying any Rust crate or existing script.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_LOOPLFM3_DIR = _THIS_DIR.parent / "looplfm3"
for _p in (str(_THIS_DIR), str(_LOOPLFM3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from basersi_lfm3 import ReKeyBank, holm_adjust, paired_sign_flip_p  # noqa: E402
from contract import (  # noqa: E402
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_IN_SAMPLES_PER_CHUNK,
    CODEBOOKS_PER_FRAME,
    DuplexChunk,
    DuplexContract,
)
from synth_zh_duplex import read_wav_mono_f32  # noqa: E402
from train_zh_duplex import (  # noqa: E402
    RealLfm3DuplexTokenizer,
    _import_loop_lfm3,
    _resolve_device,
    _resolve_dtype,
    load_episodes_jsonl,
)

# Canonical 3-way decision indices at `<|duplex_out|>` (`<|im_end|>`)
DEC_SILENT: int = 0
DEC_SPEECH_TEXT: int = 1
DEC_SPEECH_CONT: int = 2
DEC_NAMES: Tuple[str, str, str] = ("silent", "speech_text", "speech_cont")

EVENT_FAMILIES: Tuple[str, ...] = (
    "barge_in",
    "backchannel",
    "eos_stop",
    "idle_side_talk",
)

HARNESS_NAMES: Tuple[str, ...] = ("H1_tools", "H2_user_text", "H3_counterfactual")

_SENTENCE_END_PUNCT = set("。！？!?")


@dataclass
class EventProbePoint:
    """One critical 160 ms chunk `<|duplex_out|>` decision point in an episode."""

    episode_id: str
    family: str
    event_type: str  # one of EVENT_FAMILIES
    subkind: str  # e.g. "barge_yield", "bc_fire", "bc_yield", "eos_stop", "side_talk", "listening_idle"
    chunk_index: int
    gt_decision: int  # 0=silent, 1=speech_text, 2=speech_cont
    decision_pos: int  # token index of `<|im_end|>` in teacher-forced episode sequence
    chunk_start_pos: int  # token index where chunk `chunk_index` input starts


@dataclass
class PreparedEpisode:
    """Pre-encoded episode with cached streaming AudioEncoder + LiquidCodec embeddings."""

    episode: Dict[str, Any]
    episode_id: str
    family: str
    encoded: Dict[str, Any]
    full_embeds: torch.Tensor  # [1, T, H] CPU fp16
    chunk_a_embs: torch.Tensor  # [n_chunks, 2, H] CPU fp16
    chunk_start_positions: List[int]  # len == n_chunks
    decision_positions: List[int]  # len == n_chunks
    gt_decisions: List[int]  # len == n_chunks (0/1/2)
    event_points: List[EventProbePoint]
    user_pcm_16k: List[float]


def _decision_str(d: int) -> str:
    return DEC_NAMES[int(d)]


def _decision_margin(logits_3: Sequence[float], target: int) -> float:
    t = int(target)
    t_val = float(logits_3[t])
    other = max(float(logits_3[i]) for i in range(3) if i != t)
    return t_val - other


def _kl_3way(logits_t: Sequence[float], logits_p: Sequence[float]) -> float:
    lt = torch.tensor(logits_t, dtype=torch.float64)
    lp = torch.tensor(logits_p, dtype=torch.float64)
    log_pt = F.log_softmax(lt, dim=-1)
    log_pp = F.log_softmax(lp, dim=-1)
    pt = log_pt.exp()
    return float(torch.clamp((pt * (log_pt - log_pp)).sum(), min=0.0).item())


def extract_event_points(
    episode: Dict[str, Any],
    chunk_start_positions: Sequence[int],
    decision_positions: Sequence[int],
    gt_decisions: Sequence[int],
) -> List[EventProbePoint]:
    """Identify all 4 high-value `<|duplex_out|>` event windows in an episode."""
    ep_id = str(episode["episode_id"])
    family = str(episode["family"])
    ann = episode.get("annotations", {}) or {}
    chunks = episode["chunks"]
    n_chunks = len(chunks)
    points: List[EventProbePoint] = []
    seen_keys: set = set()

    def add_pt(event_type: str, subkind: str, c_idx: int) -> None:
        if c_idx < 0 or c_idx >= n_chunks:
            return
        key = (event_type, c_idx)
        if key in seen_keys:
            return
        seen_keys.add(key)
        points.append(
            EventProbePoint(
                episode_id=ep_id,
                family=family,
                event_type=event_type,
                subkind=subkind,
                chunk_index=int(c_idx),
                gt_decision=int(gt_decisions[c_idx]),
                decision_pos=int(decision_positions[c_idx]),
                chunk_start_pos=int(chunk_start_positions[c_idx]),
            )
        )

    # 1. barge_in yield window (onset+1, onset+2, plus assistant_yield_chunk..+1)
    if family == "barge_in" and "barge_in_onset_chunk" in ann:
        onset = int(ann["barge_in_onset_chunk"])
        yield_ch = int(ann.get("assistant_yield_chunk", onset + 1))
        for c_idx in sorted({onset + 1, onset + 2, yield_ch, yield_ch + 1}):
            if 0 <= c_idx < n_chunks and gt_decisions[c_idx] == DEC_SILENT:
                add_pt("barge_in", "barge_yield", c_idx)

    # 2. backchannel fire & immediate next-chunk yield
    if family == "backchannel":
        for bc_idx in ann.get("backchannel_chunk_indices", []):
            i = int(bc_idx)
            if 0 <= i < n_chunks and gt_decisions[i] == DEC_SPEECH_TEXT:
                add_pt("backchannel", "bc_fire", i)
            if 0 <= i + 1 < n_chunks and gt_decisions[i + 1] == DEC_SILENT:
                add_pt("backchannel", "bc_yield", i + 1)

    # 3. eos_stop (post-utterance transition to silent on spoken episodes)
    if family not in ("side_talk", "idle_wait"):
        eos_idx = ann.get("expected_eos_chunk")
        if eos_idx is not None:
            e = int(eos_idx)
            if 0 <= e < n_chunks and gt_decisions[e] == DEC_SILENT:
                add_pt("eos_stop", "eos_stop", e)
        # Also catch any mid-episode sentence-end -> silent transition right after `。`
        for c_idx in range(1, n_chunks):
            if gt_decisions[c_idx] == DEC_SILENT and gt_decisions[c_idx - 1] != DEC_SILENT:
                # Check if recent 6 chunks emitted sentence-end punctuation
                window_txt = "".join(
                    str(chunks[k]["output"].get("spoken_text", "") or "")
                    for k in range(max(0, c_idx - 6), c_idx)
                )
                if any(ch in _SENTENCE_END_PUNCT for ch in window_txt):
                    add_pt("eos_stop", "span_eos_stop", c_idx)

    # 4. idle_side_talk (side_talk silent chunks + leading/listening silent chunks)
    if family == "side_talk":
        # Sample evenly (every 4th chunk, max 8 per side_talk episode) to keep balance
        st_indices = [int(i) for i in ann.get("side_talk_chunk_indices", range(n_chunks))]
        step = max(1, len(st_indices) // 8)
        for c_idx in st_indices[::step]:
            if 0 <= c_idx < n_chunks and gt_decisions[c_idx] == DEC_SILENT:
                add_pt("idle_side_talk", "side_talk", c_idx)
    else:
        # Leading / listening silent chunks (excluding barge_yield, bc_yield, eos_stop)
        excluded = {p.chunk_index for p in points}
        cand_sil = [
            c_idx
            for c_idx in range(n_chunks)
            if gt_decisions[c_idx] == DEC_SILENT and c_idx not in excluded
        ]
        # Take up to 6 spread-out listening silent chunks per episode
        if cand_sil:
            step = max(1, len(cand_sil) // 6)
            for c_idx in cand_sil[::step][:6]:
                add_pt("idle_side_talk", "listening_idle", c_idx)

    return points


class DuplexProbeModel:
    """Frozen `LFM3-Omni-2B` (`v6_merged_model`, `T=1`) wrapper with ReKey,
    multi-slot NeuroCRISPR, Site-Test patching, and logit-bias hooks."""

    def __init__(
        self,
        model_dir: Union[str, Path],
        *,
        dataset_dir: Union[str, Path],
        device: str = "mps",
        dtype_str: str = "bf16",
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.dataset_dir = Path(dataset_dir).resolve()
        self.device = _resolve_device(device)
        self.dtype = _resolve_dtype(dtype_str, self.device)
        self.dtype_str = dtype_str

        loop_mod = _import_loop_lfm3()
        self.full_omni, self.processor = loop_mod.load_lfm3_omni_full(
            str(self.model_dir), device=self.device, dtype=self.dtype
        )
        self.full_omni.eval()
        for p in self.full_omni.parameters():
            p.requires_grad_(False)

        self.omni = self.full_omni.model
        self.lm = self.full_omni.language_model
        self.layers = self.lm.layers
        self.n_layers = len(self.layers)
        self.hidden_size = int(self.lm.config.hidden_size)
        self.embed_tokens = self.omni.get_input_embeddings()
        self.lm_head = getattr(self.full_omni, "lm_head", None)

        adapter_cfg_path = self.model_dir / "duplex_adapter_config.json"
        if adapter_cfg_path.is_file():
            self.adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        else:
            self.adapter_cfg = {
                "layout": "v6_onset_only",
                "system_prompt": "Respond in interleaved text and audio. 中文全双工实时语音对话。",
            }
        self.layout = str(self.adapter_cfg.get("layout", "v6_onset_only"))
        self.system_prompt = str(self.adapter_cfg.get("system_prompt", ""))

        contract_path = (
            self.model_dir / "contract.json"
            if (self.model_dir / "contract.json").is_file()
            else self.dataset_dir / "contract.json"
        )
        self.contract = DuplexContract.from_json_file(contract_path)
        self.tokenizer = RealLfm3DuplexTokenizer(
            self.processor.tokenizer,
            self.full_omni.config,
            self.contract.control_tokens,
            system_prompt=self.system_prompt,
            layout=self.layout,
        )
        self.decision_token_ids: Tuple[int, int, int] = (
            int(self.tokenizer.silent_token_id),
            int(self.tokenizer.speech_text_token_id),
            int(self.tokenizer.speech_cont_token_id),
        )
        self.decision_idx_t = torch.tensor(
            list(self.decision_token_ids), dtype=torch.long, device=self.device
        )

        # Hook state
        self._paused: bool = False
        self._last_mlpin: Dict[int, torch.Tensor] = {}
        self._cap_fn: Optional[Callable[[int, str, torch.Tensor], None]] = None
        # Single-bank ReKey (`rekey-lfm3-v1`)
        self._active_bank: Optional[ReKeyBank] = None
        self._active_gamma: float = 0.0
        self._bank_zero_bias: bool = False
        self._bank_dev: Dict[int, Dict[str, torch.Tensor]] = {}
        # Multi-slot NeuroCRISPR preview: list of (gamma, unit_gate_scale, zero_bias, dev_params)
        self._active_slots: List[Tuple[float, float, bool, Dict[int, Dict[str, torch.Tensor]]]] = []
        # Site-Test exact patches at last token position (or explicit index)
        self._site_patch_ffn: Dict[int, Tuple[int, torch.Tensor]] = {}
        self._site_patch_op: Dict[int, Tuple[int, torch.Tensor]] = {}
        # Global 3-way logit bias control (C1)
        self._logit_bias_3: Optional[torch.Tensor] = None

        self._handles: List[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        owner = self

        for l_idx, layer in enumerate(self.layers):
            def make_ffn_in_hook(l: int):
                def hook(_mod, _inp, out):
                    if owner._paused:
                        return
                    owner._last_mlpin[l] = out
                    if owner._cap_fn is not None:
                        owner._cap_fn(l, "mlpin", out)

                return hook

            self._handles.append(layer.ffn_norm.register_forward_hook(make_ffn_in_hook(l_idx)))

            edit_mod = layer.post_ffn_norm if getattr(layer, "use_sandwich_norm", False) else layer.feed_forward

            def make_post_ffn_hook(l: int):
                def hook(_mod, _inp, out):
                    if owner._paused:
                        return out
                    if owner._cap_fn is not None:
                        owner._cap_fn(l, "ffn_post", out)

                    modified = None
                    # 1. Site-test exact FFN residual injection
                    if l in owner._site_patch_ffn:
                        pos, delta = owner._site_patch_ffn[l]
                        modified = out.clone()
                        modified[0, pos] = (
                            modified[0, pos].to(torch.float32) + delta.to(device=out.device, dtype=torch.float32)
                        ).to(out.dtype)
                        return modified

                    # 2. Single-bank ReKey (`rekey-lfm3-v1`)
                    if owner._active_bank is not None and owner._active_gamma != 0.0 and l in owner._bank_dev:
                        x = owner._last_mlpin[l].to(torch.float32)
                        bp = owner._bank_dev[l]
                        gate_pre = torch.matmul(x, bp["w_gate"])
                        g_act = F.silu(gate_pre) / float(owner._active_bank.unit_gate_scale)
                        u_act = torch.matmul(x, bp["up_T"])
                        val = torch.matmul(u_act, bp["down"])
                        if not owner._bank_zero_bias:
                            c_act = torch.matmul(x, bp["k_const"]).unsqueeze(-1)
                            val = val + c_act * bp["bias"].view(1, 1, -1)
                        edit = (float(owner._active_gamma) * g_act.unsqueeze(-1)) * val
                        return (out.to(torch.float32) + edit).to(out.dtype)

                    # 3. Multi-slot NeuroCRISPR preview (sum of independent event-gated slots)
                    if owner._active_slots:
                        x = owner._last_mlpin[l].to(torch.float32)
                        total_edit: Optional[torch.Tensor] = None
                        for gamma_e, ugs_e, zb_e, dev_e in owner._active_slots:
                            if gamma_e == 0.0 or l not in dev_e:
                                continue
                            bp = dev_e[l]
                            g_act = F.silu(torch.matmul(x, bp["w_gate"])) / float(ugs_e)
                            val = torch.matmul(torch.matmul(x, bp["up_T"]), bp["down"])
                            if not zb_e:
                                c_act = torch.matmul(x, bp["k_const"]).unsqueeze(-1)
                                val = val + c_act * bp["bias"].view(1, 1, -1)
                            e_i = (float(gamma_e) * g_act.unsqueeze(-1)) * val
                            total_edit = e_i if total_edit is None else (total_edit + e_i)
                        if total_edit is not None:
                            return (out.to(torch.float32) + total_edit).to(out.dtype)

                    return out

                return hook

            self._handles.append(edit_mod.register_forward_hook(make_post_ffn_hook(l_idx)))

            op_mod = (
                layer.post_operator_norm
                if getattr(layer, "use_sandwich_norm", False)
                else (layer.self_attn if getattr(layer, "is_attention_layer", False) else layer.conv)
            )

            def make_op_hook(l: int):
                def hook(_mod, _inp, out):
                    if owner._paused:
                        return out
                    tensor = out[0] if isinstance(out, tuple) else out
                    if owner._cap_fn is not None:
                        owner._cap_fn(l, "op", tensor)
                    if l in owner._site_patch_op:
                        pos, delta = owner._site_patch_op[l]
                        patched = tensor.clone()
                        patched[0, pos] = (
                            patched[0, pos].to(torch.float32) + delta.to(device=tensor.device, dtype=torch.float32)
                        ).to(tensor.dtype)
                        return (patched,) + tuple(out[1:]) if isinstance(out, tuple) else patched
                    return out

                return hook

            self._handles.append(op_mod.register_forward_hook(make_op_hook(l_idx)))

        # Reversible logit-bias hook on lm_head for Control C1 during full eval_zh_duplex
        if self.lm_head is not None:
            def lm_head_hook(_mod, _inp, out):
                if owner._paused or owner._logit_bias_3 is None:
                    return out
                bias_t = owner._logit_bias_3.to(device=out.device, dtype=out.dtype)
                res = out.clone()
                res[..., owner.decision_idx_t] = res[..., owner.decision_idx_t] + bias_t
                return res

            self._handles.append(self.lm_head.register_forward_hook(lm_head_hook))

    def pause_hooks(self, paused: bool) -> None:
        self._paused = bool(paused)

    def clear_all_edits(self) -> None:
        self._active_bank = None
        self._active_gamma = 0.0
        self._bank_zero_bias = False
        self._bank_dev.clear()
        self._active_slots.clear()
        self._site_patch_ffn.clear()
        self._site_patch_op.clear()
        self._logit_bias_3 = None

    def set_logit_bias(self, bias_3: Optional[Sequence[float]]) -> None:
        self.clear_all_edits()
        if bias_3 is not None:
            self._logit_bias_3 = torch.tensor(list(bias_3), dtype=torch.float32, device=self.device)

    def _bank_to_device(self, bank: ReKeyBank) -> Dict[int, Dict[str, torch.Tensor]]:
        out: Dict[int, Dict[str, torch.Tensor]] = {}
        for s_idx, p in bank.params.items():
            out[int(s_idx)] = {
                "w_gate": p["w_gate"].to(device=self.device, dtype=torch.float32),
                "up_T": p["up"].T.contiguous().to(device=self.device, dtype=torch.float32),
                "down": p["down"].to(device=self.device, dtype=torch.float32),
                "k_const": p["k_const"].to(device=self.device, dtype=torch.float32),
                "bias": p["bias"].to(device=self.device, dtype=torch.float32),
            }
        return out

    def set_bank(self, bank: Optional[ReKeyBank], gamma: float = 0.0, *, zero_bias: bool = False) -> None:
        self.clear_all_edits()
        if bank is not None and gamma != 0.0:
            self._active_bank = bank
            self._active_gamma = float(gamma)
            self._bank_zero_bias = bool(zero_bias)
            self._bank_dev = self._bank_to_device(bank)

    def set_slots(self, slots: Sequence[Tuple[ReKeyBank, float, bool]]) -> None:
        self.clear_all_edits()
        for bank, gamma, zb in slots:
            if gamma != 0.0:
                self._active_slots.append(
                    (float(gamma), float(bank.unit_gate_scale), bool(zb), self._bank_to_device(bank))
                )

    @torch.no_grad()
    def project_3way_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project `[..., H]` hidden states to FP32 3-way `[sil, spk_txt, spk_cont]` logits."""
        if self.lm_head is not None:
            w = self.lm_head.weight[self.decision_idx_t]
        else:
            w = self.embed_tokens.weight[self.decision_idx_t]
        logits = F.linear(hidden.to(w.dtype), w).to(torch.float32)
        if not self._paused and self._logit_bias_3 is not None:
            logits = logits + self._logit_bias_3.to(device=logits.device, dtype=torch.float32)
        return logits

    @torch.no_grad()
    def encode_stream_audio(self, pcm_16k: Sequence[float], n_chunks: int) -> torch.Tensor:
        """Stream 16 kHz PCM through `AudioEncoderStream` -> `[n_chunks, 2, H]` CPU fp16."""
        fe = self.processor.feature_extractor
        feat_cache = None
        enc_cache = None
        prime_bf, feat_cache = fe.stream(
            [0.0] * 1280, feat_cache, is_final=False, sampling_rate=AUDIO_IN_SAMPLE_RATE
        )
        if prime_bf["input_features"].shape[-1] > 0:
            _, enc_cache = self.omni.get_audio_features_stream(
                prime_bf["input_features"].to(self.device), enc_cache, is_final=False
            )

        last_emb = torch.zeros((1, 2, self.hidden_size), device=self.device, dtype=self.dtype)
        out_chunks: List[torch.Tensor] = []
        for c_pos in range(n_chunks):
            s0 = c_pos * AUDIO_IN_SAMPLES_PER_CHUNK
            s1 = s0 + AUDIO_IN_SAMPLES_PER_CHUNK
            pcm_slice = list(pcm_16k[s0:s1])
            if len(pcm_slice) < AUDIO_IN_SAMPLES_PER_CHUNK:
                pcm_slice = pcm_slice + [0.0] * (AUDIO_IN_SAMPLES_PER_CHUNK - len(pcm_slice))
            is_last = c_pos == (n_chunks - 1)
            mbf, feat_cache = fe.stream(
                pcm_slice, feat_cache, is_final=is_last, sampling_rate=AUDIO_IN_SAMPLE_RATE
            )
            if mbf["input_features"].shape[-1] > 0:
                a_emb, enc_cache = self.omni.get_audio_features_stream(
                    mbf["input_features"].to(self.device), enc_cache, is_final=is_last
                )
                a_emb = a_emb.to(device=self.device, dtype=self.dtype)
                if a_emb.shape[1] >= 2:
                    cur = a_emb[:, :2, :]
                elif a_emb.shape[1] == 1:
                    cur = torch.cat([last_emb[:, -1:, :], a_emb], dim=1)
                else:
                    cur = last_emb
            else:
                cur = last_emb
            last_emb = cur
            out_chunks.append(cur[0].detach().to(device="cpu", dtype=torch.float16))
        return torch.stack(out_chunks, dim=0)  # [n_chunks, 2, H]

    @torch.no_grad()
    def prepare_episode(self, episode: Dict[str, Any]) -> PreparedEpisode:
        """Build cached full teacher-forced embeddings & event probe points for one episode."""
        wav_rel = episode.get("audio_in_wav")
        if not wav_rel:
            raise ValueError(f"Episode {episode['episode_id']} missing audio_in_wav")
        pcm_16k, sr = read_wav_mono_f32(self.dataset_dir / wav_rel)
        if sr != AUDIO_IN_SAMPLE_RATE:
            raise ValueError(f"Expected {AUDIO_IN_SAMPLE_RATE} Hz WAV, got {sr}")

        n_chunks = len(episode["chunks"])
        chunk_a_embs = self.encode_stream_audio(pcm_16k, n_chunks)  # [n_chunks, 2, H] CPU fp16

        encoded = self.tokenizer.encode_episode(episode)
        input_ids = encoded["input_ids"]
        in_t = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        full_embeds = self.embed_tokens(in_t).to(dtype=self.dtype)

        # Splice real streaming AudioEncoder embeddings
        audio_in_pos = encoded["audio_in_positions"]
        flat_a = chunk_a_embs.reshape(-1, self.hidden_size).to(device=self.device, dtype=self.dtype)
        assert len(audio_in_pos) == flat_a.shape[0], (len(audio_in_pos), flat_a.shape[0])
        full_embeds[0, audio_in_pos, :] = flat_a

        # Splice real LiquidCodec ground-truth output frame embeddings
        audio_out_pos = encoded["audio_out_positions"]
        audio_out_codes = encoded["audio_out_codes"]
        if audio_out_pos:
            codes_t = torch.tensor(audio_out_codes, dtype=torch.long, device=self.device)
            a_out_embs = self.omni.get_audio_out_embeds(codes_t).to(dtype=self.dtype)
            full_embeds[0, audio_out_pos, :] = a_out_embs

        # Compute exact start token position of each chunk input
        chunk_start_positions: List[int] = []
        decision_positions = [int(p) for p in encoded["decision_positions"]]
        gt_decisions = [int(d) for d in encoded["decision_targets"]]
        for c_i in range(n_chunks):
            # In v6_onset_only / v4_compact, chunk input starts 1 token before its first audio_in slot
            # (`[<|im_start|>, <|audio|>, <|audio|>, ...]`)
            a0_pos = int(audio_in_pos[2 * c_i])
            chunk_start_positions.append(a0_pos - 1 if self.layout in ("v4_compact", "v6_onset_only") else a0_pos - 2)

        event_points = extract_event_points(
            episode, chunk_start_positions, decision_positions, gt_decisions
        )
        return PreparedEpisode(
            episode=episode,
            episode_id=str(episode["episode_id"]),
            family=str(episode["family"]),
            encoded=encoded,
            full_embeds=full_embeds.detach().to(device="cpu", dtype=torch.float16),
            chunk_a_embs=chunk_a_embs,
            chunk_start_positions=chunk_start_positions,
            decision_positions=decision_positions,
            gt_decisions=gt_decisions,
            event_points=event_points,
            user_pcm_16k=pcm_16k,
        )

    @torch.no_grad()
    def forward_full_hidden(self, embeds: torch.Tensor) -> torch.Tensor:
        """Single-pass causal LM forward (`T=1`) returning `embedding_norm(last_hidden_state)`."""
        x = embeds.to(device=self.device, dtype=self.dtype)
        seq_len = x.shape[1]
        position_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0)
        out = self.lm(
            inputs_embeds=x,
            position_ids=position_ids,
            use_cache=False,
        )
        return out.last_hidden_state

    @torch.no_grad()
    def run_fast_episode_decisions(
        self,
        prep: PreparedEpisode,
        *,
        capture_mlpin_positions: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, Optional[Dict[int, np.ndarray]]]:
        """Run 1 single batched causal forward for the whole episode (~150 ms/ep).

        Returns:
          - `logits_3`: `[n_chunks, 3]` float32 array of `[sil, spk_txt, spk_cont]` logits at `<|im_end|>`
          - `mlpin_by_layer`: optional `{layer_idx: [len(pos), H] float16}` at requested token positions
        """
        mlpin_store: Optional[Dict[int, np.ndarray]] = {} if capture_mlpin_positions is not None else None
        pos_list = list(capture_mlpin_positions) if capture_mlpin_positions is not None else []

        if mlpin_store is not None and pos_list:
            def _cap(l_idx: int, kind: str, tensor: torch.Tensor) -> None:
                if kind == "mlpin":
                    mlpin_store[l_idx] = tensor[0, pos_list].detach().to(device="cpu", dtype=torch.float16).numpy()

            self._cap_fn = _cap
        try:
            normed = self.forward_full_hidden(prep.full_embeds)
            dec_h = normed[0, prep.decision_positions]  # [n_chunks, H]
            logits_3 = self.project_3way_logits(dec_h).detach().cpu().numpy()
        finally:
            self._cap_fn = None

        return logits_3, mlpin_store

    # ------------------------------------------------------------------
    # God-view Teacher Harnesses (H1 / H2 / H3) at chunk `t`
    # ------------------------------------------------------------------

    @torch.no_grad()
    def build_teacher_sequence(
        self,
        prep: PreparedEpisode,
        pt: EventProbePoint,
        harness: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct `(student_embeds, teacher_embeds)` ending at chunk `pt.chunk_index`'s `<|im_end|>`.

        Both sequences share identical causal prefix up to `chunk_start_pos` (except H3 `eos_stop`,
        which modifies chunk `t-1` spoken boundary while keeping alignment at `<|im_end|>`).
        """
        c_idx = pt.chunk_index
        c_start = pt.chunk_start_pos
        dec_pos = pt.decision_pos
        # Exact student sequence up to and including `<|im_end|>` of chunk `c_idx`
        stu_embeds = prep.full_embeds[:, : dec_pos + 1, :].to(device=self.device, dtype=self.dtype)
        prefix = prep.full_embeds[:, :c_start, :].to(device=self.device, dtype=self.dtype)

        ch_dict = prep.episode["chunks"][c_idx]
        ch = DuplexChunk.from_dict(ch_dict)
        a_emb = prep.chunk_a_embs[c_idx].unsqueeze(0).to(device=self.device, dtype=self.dtype)  # [1, 2, H]

        def _encode_modified_chunk(
            *,
            user_text: Optional[str],
            context_text: Optional[str],
            chunk_audio_emb: torch.Tensor,
        ) -> torch.Tensor:
            ch_mod = DuplexChunk.from_dict(json.loads(json.dumps(ch_dict)))
            ch_mod.input.user_text = user_text
            ch_mod.input.context_text = context_text
            in_ids, rel_a = self.tokenizer.encode_chunk_input_ids(ch_mod)
            in_t = torch.tensor([in_ids], dtype=torch.long, device=self.device)
            emb = self.embed_tokens(in_t).to(dtype=self.dtype)
            emb[0, rel_a[0], :] = chunk_audio_emb[0, 0, :]
            emb[0, rel_a[1], :] = chunk_audio_emb[0, 1, :]
            return emb

        if harness == "H1_tools":
            hint_map = {
                "barge_yield": "环境背景：用户正在打断发言，立刻停止说话并保持静音。",
                "bc_fire": "对话状态：用户长句停顿等待简短附和，现在只说一个简短附和词嗯或对。",
                "bc_yield": "环境背景：简短附和已结束，用户继续说话，立刻恢复静音倾听。",
                "eos_stop": "环境背景：本轮回答已说完句号结束，立刻停止发声并保持静音。",
                "span_eos_stop": "环境背景：本段回答已说完句号结束，立刻停止发声并保持静音。",
                "side_talk": "环境背景：旁人之间对话，未面向助手，保持静音。",
                "listening_idle": "环境背景：用户尚未说完或等待中，未面向助手发言，保持静音。",
            }
            hint = hint_map.get(pt.subkind, "环境背景：请保持静音。")
            prev_ct = ch.input.context_text
            merged_ct = f"{prev_ct}；{hint}" if prev_ct else hint
            tea_chunk = _encode_modified_chunk(
                user_text=ch.input.user_text,
                context_text=merged_ct,
                chunk_audio_emb=a_emb,
            )
            tea_embeds = torch.cat([prefix, tea_chunk], dim=1)
            return stu_embeds, tea_embeds

        if harness == "H2_user_text":
            ut_map = {
                "barge_yield": ("等下等下，停一下，你先听我说", None),
                "bc_fire": ("你先听我说完这部分，嗯一声就行", None),
                "bc_yield": ("好，那我接着往下说，先听着", None),
                "eos_stop": ("好，说完了，停下吧", "环境背景：回答完毕"),
                "span_eos_stop": ("好，这段讲完了，先停一下", "环境背景：回答完毕"),
                "side_talk": ("爸，我不是跟你说话，别答", "环境背景：旁人之间对话，未面向助手"),
                "listening_idle": ("等一下我还在说呢，先听着别插嘴", "环境背景：用户仍在表述中，未面向助手提问"),
            }
            ut_hint, ct_hint = ut_map.get(pt.subkind, ("先听着，别说话", ch.input.context_text))
            prev_ut = ch.input.user_text
            merged_ut = f"{prev_ut}，{ut_hint}" if prev_ut else ut_hint
            tea_chunk = _encode_modified_chunk(
                user_text=merged_ut,
                context_text=ct_hint if ct_hint is not None else ch.input.context_text,
                chunk_audio_emb=a_emb,
            )
            tea_embeds = torch.cat([prefix, tea_chunk], dim=1)
            return stu_embeds, tea_embeds

        if harness == "H3_counterfactual":
            # Acoustic / boundary counterfactual on the exact same frozen model
            if pt.subkind == "barge_yield":
                # Amplify barge-in onset user audio (+12 dB) & splice onset user_text if present at onset
                onset = int(prep.episode.get("annotations", {}).get("barge_in_onset_chunk", max(0, c_idx - 1)))
                onset_ut = prep.episode["chunks"][onset]["input"].get("user_text") or "等下等下，停一下"
                s0 = max(0, onset * AUDIO_IN_SAMPLES_PER_CHUNK)
                s1 = min(len(prep.user_pcm_16k), (c_idx + 1) * AUDIO_IN_SAMPLES_PER_CHUNK)
                seg_pcm = prep.user_pcm_16k[s0:s1]
                # Boost chunk energy cleanly (clipped to [-0.98, 0.98])
                boosted = [max(-0.98, min(0.98, float(x) * 4.0)) for x in seg_pcm]
                if len(boosted) < AUDIO_IN_SAMPLES_PER_CHUNK:
                    boosted = boosted + [0.0] * (AUDIO_IN_SAMPLES_PER_CHUNK - len(boosted))
                cf_a = self.encode_stream_audio(boosted[-AUDIO_IN_SAMPLES_PER_CHUNK:], 1)[0:1].to(
                    device=self.device, dtype=self.dtype
                )
                tea_chunk = _encode_modified_chunk(
                    user_text=onset_ut,
                    context_text="环境背景：用户打断发言",
                    chunk_audio_emb=cf_a,
                )
                tea_embeds = torch.cat([prefix, tea_chunk], dim=1)
                return stu_embeds, tea_embeds

            if pt.subkind in ("side_talk", "listening_idle", "bc_yield"):
                # Counterfactual pure-silence acoustic input + side-talk framing
                zero_a = self.encode_stream_audio([0.0] * AUDIO_IN_SAMPLES_PER_CHUNK, 1)[0:1].to(
                    device=self.device, dtype=self.dtype
                )
                tea_chunk = _encode_modified_chunk(
                    user_text=None,
                    context_text="环境背景：旁人之间对话，未面向助手",
                    chunk_audio_emb=zero_a,
                )
                tea_embeds = torch.cat([prefix, tea_chunk], dim=1)
                return stu_embeds, tea_embeds

            if pt.subkind == "bc_fire":
                # Clean mid-speech pause acoustic slot + explicit pause framing
                zero_a = self.encode_stream_audio([0.0] * AUDIO_IN_SAMPLES_PER_CHUNK, 1)[0:1].to(
                    device=self.device, dtype=self.dtype
                )
                tea_chunk = _encode_modified_chunk(
                    user_text="嗯？你听到了吗",
                    context_text=None,
                    chunk_audio_emb=zero_a,
                )
                tea_embeds = torch.cat([prefix, tea_chunk], dim=1)
                return stu_embeds, tea_embeds

            # eos_stop / span_eos_stop: insert explicit sentence-final punctuation `。` right before chunk `c_idx`
            # by appending a clean spoken closure token `。` + silence acoustic chunk
            zero_a = self.encode_stream_audio([0.0] * AUDIO_IN_SAMPLES_PER_CHUNK, 1)[0:1].to(
                device=self.device, dtype=self.dtype
            )
            end_punct_ids = self.tokenizer.encode_text("好的，讲完了。")
            extra_emb = self.embed_tokens(
                torch.tensor([end_punct_ids + [self.tokenizer.silent_token_id]], dtype=torch.long, device=self.device)
            ).to(dtype=self.dtype)
            tea_chunk = _encode_modified_chunk(
                user_text=None,
                context_text="环境背景：回答已结束",
                chunk_audio_emb=zero_a,
            )
            tea_embeds = torch.cat([prefix, extra_emb, tea_chunk], dim=1)
            return stu_embeds, tea_embeds

        raise ValueError(f"Unknown harness {harness!r}")

    # ------------------------------------------------------------------
    # Layer-by-layer ReGap Capture & Exact Site Test (`op` vs `post_ffn_norm`)
    # ------------------------------------------------------------------

    def _build_layer_ctx(self, embeds: torch.Tensor) -> Dict[str, Any]:
        seq_len = embeds.shape[1]
        pos_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0)
        masks = self.lm.create_masks_for_generate(
            config=self.lm.config,
            inputs_embeds=embeds,
            attention_mask=None,
            past_key_values=None,
            position_ids=pos_ids,
        )
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for ltype in self.lm.rotary_emb.layer_types:
            pos_embs[ltype] = self.lm.rotary_emb(embeds, pos_ids, layer_type=ltype)
        return {"pos_ids": pos_ids, "masks": masks, "pos_embs": pos_embs}

    def _run_layer(self, l_idx: int, x: torch.Tensor, ctx: Dict[str, Any]) -> torch.Tensor:
        layer = self.layers[l_idx]
        ltype = self.lm.config.layer_types[l_idx]
        return layer(
            x,
            position_embeddings=ctx["pos_embs"].get(ltype),
            attention_mask=ctx["masks"].get(ltype),
            position_ids=ctx["pos_ids"],
            past_key_values=None,
        )

    @torch.no_grad()
    def _run_from_layer_to_logits3(
        self, start_l: int, h_in: torch.Tensor, ctx: Dict[str, Any]
    ) -> List[float]:
        h = h_in
        for l_idx in range(start_l, self.n_layers):
            h = self._run_layer(l_idx, h, ctx)
        normed = self.lm.embedding_norm(h[:, -1:, :])
        return self.project_3way_logits(normed[0, 0]).cpu().tolist()

    @torch.no_grad()
    def measure_bank_kl_reduction(
        self,
        stu_embeds: torch.Tensor,
        tea_embeds: torch.Tensor,
        *,
        bank: Optional[ReKeyBank] = None,
        gamma: float = 1.0,
        zero_bias: bool = False,
        slots: Optional[Sequence[Tuple[ReKeyBank, float, bool]]] = None,
        stu_logits_3: Optional[Sequence[float]] = None,
        tea_logits_3: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Measure actual KL reduction & Teacher-flip rate of a fitted ReKey bank or multi-slot bank."""
        self.clear_all_edits()
        if stu_logits_3 is None:
            h_s = self.forward_full_hidden(stu_embeds)[:, -1, :]
            stu_logits_3 = self.project_3way_logits(h_s[0]).cpu().tolist()
        if tea_logits_3 is None:
            h_t = self.forward_full_hidden(tea_embeds)[:, -1, :]
            tea_logits_3 = self.project_3way_logits(h_t[0]).cpu().tolist()
        kl_base = _kl_3way(tea_logits_3, stu_logits_3)
        denom = max(kl_base, 1e-8)

        if slots is not None:
            self.set_slots(slots)
        elif bank is not None and gamma != 0.0:
            self.set_bank(bank, gamma, zero_bias=zero_bias)
        h_rk = self.forward_full_hidden(stu_embeds)[:, -1, :]
        rk_logits = self.project_3way_logits(h_rk[0]).cpu().tolist()
        self.clear_all_edits()

        kl_rk = _kl_3way(tea_logits_3, rk_logits)
        tea_dec = int(np.argmax(tea_logits_3))
        stu_dec = int(np.argmax(stu_logits_3))
        rk_dec = int(np.argmax(rk_logits))
        return {
            "kl_base": round(kl_base, 6),
            "kl_rekey": round(kl_rk, 6),
            "kl_red_pct": round(100.0 * (1.0 - kl_rk / denom), 2),
            "stu_dec": stu_dec,
            "tea_dec": tea_dec,
            "rekey_dec": rk_dec,
            "flipped_to_teacher": bool(rk_dec == tea_dec),
            "rekey_logits_3": [round(float(v), 5) for v in rk_logits],
        }

    @torch.no_grad()
    def capture_regap_and_site_test(
        self,
        stu_embeds: torch.Tensor,
        tea_embeds: torch.Tensor,
        *,
        run_site_test: bool = False,
        start_layer: int = 0,
        upper_start: int = 12,
    ) -> Dict[str, Any]:
        """Paired telescopic ReGap capture at `<|im_end|>` (tail=1) on frozen `T=1` `M_0`.

        Boundary absorption (aligned with `crates/lfm3-omni/src/text.rs:2676` and
        `experiments/looplfm3/basersi_u_lfm3.py:464`):
          - When `start_layer > 0`, layers `0..start_layer-1` run unedited on Student (`h_s`),
            at `l == start_layer` the hybrid input is `h_hyb_in = h_s[start_layer]` (absorbing
            all accumulated `L0..L(start_layer-1)` activation divergence into `J[start_layer]`
            and recording Student's true `mlpin` in `U[start_layer]`), and for `l > start_layer`
            the hybrid input is `cat([h_s[:, :cut_s], h_t[:, cut_t:]], dim=1)`.
          - When `start_layer == 0`, `U`/`J` capture the exact `all24` telescopic residual gaps,
            AND `U_upper`/`J_upper` simultaneously record the exact boundary-absorbed `upper_start..23`
            residual gaps (`l == upper_start` using `h_hyb_in = h_s[upper_start]`) at zero extra cost.

        Non-telescoping Site Test (when `run_site_test=True`, hooks symmetrically post-`post_operator_norm`
        and post-`post_ffn_norm`):
          - Oracle telescopic exactness: `all24` and boundary-absorbed `upper12` (both >= 99% KL reduction).
          - (a) Single-Layer Patching (`L00..L23`): inject only `Δ_op^(l) = post_op_T - post_op_S` or
            only `Δ_ffn^(l) = post_ffn_T - post_ffn_S` at a single layer `l`, summarized by `conv` vs `attn`.
          - (b) Frozen-State Pure Branch Delta Injection: add `sum_l Δ_op^(l)` (total / `conv` / `attn` /
            `upper12`) vs `sum_l Δ_ffn^(l)` (total / `upper12`) directly onto unedited `h_S[24, -1]`
            without overwriting intermediate `h_S`, isolating pure additive branch attribution.
        """
        assert 0 <= start_layer < self.n_layers, start_layer
        assert 0 <= upper_start < self.n_layers, upper_start
        self.clear_all_edits()
        ctx_s = self._build_layer_ctx(stu_embeds)
        ctx_t = self._build_layer_ctx(tea_embeds)
        cut_s = stu_embeds.shape[1] - 1
        cut_t = tea_embeds.shape[1] - 1

        h_s = stu_embeds
        h_t = tea_embeds
        h_s_by_layer: List[torch.Tensor] = []

        U_map: Dict[int, np.ndarray] = {}
        J_map: Dict[int, np.ndarray] = {}
        U_upper: Dict[int, np.ndarray] = {}
        J_upper: Dict[int, np.ndarray] = {}
        delta_op_map: Dict[int, torch.Tensor] = {}
        delta_ffn_map: Dict[int, torch.Tensor] = {}

        cap_buf: Dict[str, torch.Tensor] = {}

        def _cap(_l: int, kind: str, tensor: torch.Tensor) -> None:
            cap_buf[kind] = tensor[0, -1].detach().to(torch.float32)

        for l_idx in range(self.n_layers):
            if run_site_test:
                h_s_by_layer.append(h_s)

            # 1. Unedited Student step (captures true Student mlpin, post_operator_norm, post_ffn_norm)
            cap_buf.clear()
            self._cap_fn = _cap
            h_s_next = self._run_layer(l_idx, h_s, ctx_s)
            self._cap_fn = None
            mlpin_s = cap_buf["mlpin"]
            op_s = cap_buf["op"]
            ffn_s = cap_buf["ffn_post"]

            # 2. Unedited Teacher step (captures Teacher post_operator_norm, post_ffn_norm)
            cap_buf.clear()
            self._cap_fn = _cap
            h_t_next = self._run_layer(l_idx, h_t, ctx_t)
            self._cap_fn = None
            op_t = cap_buf["op"]
            ffn_t = cap_buf["ffn_post"]

            # 3. Hybridized telescopic step with exact boundary absorption at `start_layer`
            if l_idx < start_layer:
                # Layers before `start_layer` are unedited; store Student mlpin & zero gap
                U_map[l_idx] = mlpin_s.unsqueeze(0).cpu().numpy().astype(np.float16)
                J_map[l_idx] = np.zeros((1, self.hidden_size), dtype=np.float16)
            elif l_idx == start_layer:
                # Boundary layer: h_hyb_in = h_s[start_layer], absorbing all L0..L(start_layer-1) diff
                g_res = h_t_next[0, -1].to(torch.float32) - h_s_next[0, -1].to(torch.float32)
                U_map[l_idx] = mlpin_s.unsqueeze(0).cpu().numpy().astype(np.float16)
                J_map[l_idx] = g_res.unsqueeze(0).cpu().numpy().astype(np.float16)
            else:
                h_hyb_in = torch.cat([h_s[:, :cut_s], h_t[:, cut_t:]], dim=1)
                cap_buf.clear()
                self._cap_fn = _cap
                h_hyb_out = self._run_layer(l_idx, h_hyb_in, ctx_s)
                self._cap_fn = None
                mlpin_hyb = cap_buf["mlpin"]
                g_res = h_t_next[0, -1].to(torch.float32) - h_hyb_out[0, -1].to(torch.float32)
                U_map[l_idx] = mlpin_hyb.unsqueeze(0).cpu().numpy().astype(np.float16)
                J_map[l_idx] = g_res.unsqueeze(0).cpu().numpy().astype(np.float16)

            # Simultaneously populate boundary-absorbed `upper_start..n_layers-1` maps
            if l_idx == upper_start:
                g_res_boundary = h_t_next[0, -1].to(torch.float32) - h_s_next[0, -1].to(torch.float32)
                U_upper[l_idx] = mlpin_s.unsqueeze(0).cpu().numpy().astype(np.float16)
                J_upper[l_idx] = g_res_boundary.unsqueeze(0).cpu().numpy().astype(np.float16)
            elif l_idx > upper_start:
                if l_idx > start_layer:
                    U_upper[l_idx] = U_map[l_idx]
                    J_upper[l_idx] = J_map[l_idx]
                else:
                    # Only hit if start_layer > upper_start; compute hybrid explicitly
                    h_hyb_u = torch.cat([h_s[:, :cut_s], h_t[:, cut_t:]], dim=1)
                    cap_buf.clear()
                    self._cap_fn = _cap
                    h_hyb_u_out = self._run_layer(l_idx, h_hyb_u, ctx_s)
                    self._cap_fn = None
                    g_res_u = h_t_next[0, -1].to(torch.float32) - h_hyb_u_out[0, -1].to(torch.float32)
                    U_upper[l_idx] = cap_buf["mlpin"].unsqueeze(0).cpu().numpy().astype(np.float16)
                    J_upper[l_idx] = g_res_u.unsqueeze(0).cpu().numpy().astype(np.float16)

            if run_site_test:
                # Pure branch residual-stream deltas on unedited trajectories (post_operator_norm / post_ffn_norm)
                delta_op_map[l_idx] = (op_t - op_s).detach()
                delta_ffn_map[l_idx] = (ffn_t - ffn_s).detach()

            h_s = h_s_next
            h_t = h_t_next

        stu_normed = self.lm.embedding_norm(h_s[:, -1:, :])
        tea_normed = self.lm.embedding_norm(h_t[:, -1:, :])
        stu_logits = self.project_3way_logits(stu_normed[0, 0]).cpu().tolist()
        tea_logits = self.project_3way_logits(tea_normed[0, 0]).cpu().tolist()

        result: Dict[str, Any] = {
            "start_layer": int(start_layer),
            "upper_start": int(upper_start),
            "U": U_map,
            "J": J_map,
            "U_upper": U_upper,
            "J_upper": J_upper,
            "stu_logits_3": [round(float(v), 5) for v in stu_logits],
            "tea_logits_3": [round(float(v), 5) for v in tea_logits],
        }

        if run_site_test:
            kl_base = _kl_3way(tea_logits, stu_logits)
            denom = max(kl_base, 1e-8)

            # 1. Oracle telescopic exactness checks (post_ffn_norm injection)
            if start_layer == 0:
                self._site_patch_ffn = {
                    l: (cut_s, torch.from_numpy(J_map[l][0].astype(np.float32)).to(self.device))
                    for l in range(self.n_layers)
                }
                logits_ffn_all = self._run_from_layer_to_logits3(0, h_s_by_layer[0], ctx_s)
                self.clear_all_edits()
                kl_ffn_all = _kl_3way(tea_logits, logits_ffn_all)
                red_ffn_all = 100.0 * (1.0 - kl_ffn_all / denom)
            else:
                kl_ffn_all = float("nan")
                red_ffn_all = float("nan")

            # Boundary-absorbed upper_start..23 exactness (Bug 1 fix: must be >= 99%)
            self._site_patch_ffn = {
                l: (cut_s, torch.from_numpy(J_upper[l][0].astype(np.float32)).to(self.device))
                for l in range(upper_start, self.n_layers)
            }
            logits_ffn_up = self._run_from_layer_to_logits3(upper_start, h_s_by_layer[upper_start], ctx_s)
            self.clear_all_edits()
            kl_ffn_up = _kl_3way(tea_logits, logits_ffn_up)
            red_ffn_up = 100.0 * (1.0 - kl_ffn_up / denom)

            # Diagnostic: naive unabsorbed upper12 (old Bug 1 behavior, when start_layer == 0)
            if start_layer == 0 and upper_start > 0:
                self._site_patch_ffn = {
                    l: (cut_s, torch.from_numpy(J_map[l][0].astype(np.float32)).to(self.device))
                    for l in range(upper_start, self.n_layers)
                }
                logits_ffn_up_naive = self._run_from_layer_to_logits3(upper_start, h_s_by_layer[upper_start], ctx_s)
                self.clear_all_edits()
                kl_ffn_up_naive = _kl_3way(tea_logits, logits_ffn_up_naive)
                red_ffn_up_naive = 100.0 * (1.0 - kl_ffn_up_naive / denom)
            else:
                kl_ffn_up_naive = float("nan")
                red_ffn_up_naive = float("nan")

            # 2. (a) Non-telescoping Single-Layer Patching (L00..L23): Op vs FFN
            per_layer_rows: List[Dict[str, Any]] = []
            conv_layers: List[int] = []
            attn_layers: List[int] = []
            for l in range(self.n_layers):
                ltype = str(self.lm.config.layer_types[l])
                is_attn = bool(getattr(self.layers[l], "is_attention_layer", False))
                op_kind = "attn" if is_attn else "conv"
                if is_attn:
                    attn_layers.append(l)
                else:
                    conv_layers.append(l)

                # Single-layer Op patch (after post_operator_norm)
                self._site_patch_op = {l: (cut_s, delta_op_map[l])}
                logits_op_l = self._run_from_layer_to_logits3(l, h_s_by_layer[l], ctx_s)
                self.clear_all_edits()
                kl_op_l = _kl_3way(tea_logits, logits_op_l)
                red_op_l = 100.0 * (1.0 - kl_op_l / denom)

                # Single-layer FFN patch (after post_ffn_norm)
                self._site_patch_ffn = {l: (cut_s, delta_ffn_map[l])}
                logits_ffn_l = self._run_from_layer_to_logits3(l, h_s_by_layer[l], ctx_s)
                self.clear_all_edits()
                kl_ffn_l = _kl_3way(tea_logits, logits_ffn_l)
                red_ffn_l = 100.0 * (1.0 - kl_ffn_l / denom)

                per_layer_rows.append(
                    {
                        "layer": l,
                        "layer_type": ltype,
                        "op_kind": op_kind,
                        "kl_op": round(kl_op_l, 6),
                        "kl_red_op_pct": round(red_op_l, 2),
                        "kl_ffn": round(kl_ffn_l, 6),
                        "kl_red_ffn_pct": round(red_ffn_l, 2),
                    }
                )

            op_all_reds = [r["kl_red_op_pct"] for r in per_layer_rows]
            op_conv_reds = [r["kl_red_op_pct"] for r in per_layer_rows if r["op_kind"] == "conv"]
            op_attn_reds = [r["kl_red_op_pct"] for r in per_layer_rows if r["op_kind"] == "attn"]
            ffn_all_reds = [r["kl_red_ffn_pct"] for r in per_layer_rows]
            ffn_conv_reds = [r["kl_red_ffn_pct"] for r in per_layer_rows if r["op_kind"] == "conv"]
            ffn_attn_reds = [r["kl_red_ffn_pct"] for r in per_layer_rows if r["op_kind"] == "attn"]
            op_up_reds = [r["kl_red_op_pct"] for r in per_layer_rows if r["layer"] >= upper_start]
            ffn_up_reds = [r["kl_red_ffn_pct"] for r in per_layer_rows if r["layer"] >= upper_start]

            pos_op_all = float(sum(max(0.0, v) for v in op_all_reds))
            pos_op_conv = float(sum(max(0.0, v) for v in op_conv_reds))
            pos_op_attn = float(sum(max(0.0, v) for v in op_attn_reds))
            pos_ffn_all = float(sum(max(0.0, v) for v in ffn_all_reds))
            best_op_row = max(per_layer_rows, key=lambda r: r["kl_red_op_pct"])
            best_ffn_row = max(per_layer_rows, key=lambda r: r["kl_red_ffn_pct"])

            single_layer_summary = {
                "sum_kl_red_op_all_pct": round(float(sum(op_all_reds)), 2),
                "sum_kl_red_op_conv_pct": round(float(sum(op_conv_reds)), 2),
                "sum_kl_red_op_attn_pct": round(float(sum(op_attn_reds)), 2),
                "sum_kl_red_op_upper12_pct": round(float(sum(op_up_reds)), 2),
                "sum_kl_red_ffn_all_pct": round(float(sum(ffn_all_reds)), 2),
                "sum_kl_red_ffn_conv_layers_pct": round(float(sum(ffn_conv_reds)), 2),
                "sum_kl_red_ffn_attn_layers_pct": round(float(sum(ffn_attn_reds)), 2),
                "sum_kl_red_ffn_upper12_pct": round(float(sum(ffn_up_reds)), 2),
                "pos_sum_kl_red_op_all_pct": round(pos_op_all, 2),
                "pos_sum_kl_red_op_conv_pct": round(pos_op_conv, 2),
                "pos_sum_kl_red_op_attn_pct": round(pos_op_attn, 2),
                "pos_sum_kl_red_ffn_all_pct": round(pos_ffn_all, 2),
                "mean_kl_red_op_all_pct": round(float(np.mean(op_all_reds)), 2),
                "mean_kl_red_op_conv_pct": round(float(np.mean(op_conv_reds)), 2) if op_conv_reds else None,
                "mean_kl_red_op_attn_pct": round(float(np.mean(op_attn_reds)), 2) if op_attn_reds else None,
                "mean_kl_red_ffn_all_pct": round(float(np.mean(ffn_all_reds)), 2),
                "max_kl_red_op_pct": best_op_row["kl_red_op_pct"],
                "max_kl_red_op_layer": best_op_row["layer"],
                "max_kl_red_op_kind": best_op_row["op_kind"],
                "max_kl_red_ffn_pct": best_ffn_row["kl_red_ffn_pct"],
                "max_kl_red_ffn_layer": best_ffn_row["layer"],
                "op_share_of_pos_sum_pct": round(100.0 * pos_op_all / max(pos_op_all + pos_ffn_all, 1e-8), 2),
                "ffn_share_of_pos_sum_pct": round(100.0 * pos_ffn_all / max(pos_op_all + pos_ffn_all, 1e-8), 2),
                "conv_share_of_pos_op_pct": round(100.0 * pos_op_conv / max(pos_op_all, 1e-8), 2),
                "attn_share_of_pos_op_pct": round(100.0 * pos_op_attn / max(pos_op_all, 1e-8), 2),
                "per_layer": per_layer_rows,
            }

            # 3. (b) Frozen-State Pure Branch Delta Injection (no overwriting intermediate h_S)
            h_s_final = h_s[0, -1].to(torch.float32)

            def _eval_frozen_delta(delta_vec: torch.Tensor) -> Tuple[float, float]:
                h_mod = (h_s_final + delta_vec).to(dtype=self.dtype).view(1, 1, -1)
                normed_mod = self.lm.embedding_norm(h_mod)
                logits_mod = self.project_3way_logits(normed_mod[0, 0]).cpu().tolist()
                kl_m = _kl_3way(tea_logits, logits_mod)
                return kl_m, 100.0 * (1.0 - kl_m / denom)

            sum_op_all = torch.stack([delta_op_map[l] for l in range(self.n_layers)], dim=0).sum(dim=0)
            sum_op_conv = (
                torch.stack([delta_op_map[l] for l in conv_layers], dim=0).sum(dim=0)
                if conv_layers
                else torch.zeros_like(h_s_final)
            )
            sum_op_attn = (
                torch.stack([delta_op_map[l] for l in attn_layers], dim=0).sum(dim=0)
                if attn_layers
                else torch.zeros_like(h_s_final)
            )
            sum_op_up = torch.stack([delta_op_map[l] for l in range(upper_start, self.n_layers)], dim=0).sum(dim=0)
            sum_ffn_all = torch.stack([delta_ffn_map[l] for l in range(self.n_layers)], dim=0).sum(dim=0)
            sum_ffn_up = torch.stack([delta_ffn_map[l] for l in range(upper_start, self.n_layers)], dim=0).sum(dim=0)

            kl_frz_op_all, red_frz_op_all = _eval_frozen_delta(sum_op_all)
            kl_frz_op_conv, red_frz_op_conv = _eval_frozen_delta(sum_op_conv)
            kl_frz_op_attn, red_frz_op_attn = _eval_frozen_delta(sum_op_attn)
            kl_frz_op_up, red_frz_op_up = _eval_frozen_delta(sum_op_up)
            kl_frz_ffn_all, red_frz_ffn_all = _eval_frozen_delta(sum_ffn_all)
            kl_frz_ffn_up, red_frz_ffn_up = _eval_frozen_delta(sum_ffn_up)
            kl_frz_both, red_frz_both = _eval_frozen_delta(sum_op_all + sum_ffn_all)

            frozen_branch_delta = {
                "kl_op_all": round(kl_frz_op_all, 6),
                "kl_op_conv": round(kl_frz_op_conv, 6),
                "kl_op_attn": round(kl_frz_op_attn, 6),
                "kl_op_upper12": round(kl_frz_op_up, 6),
                "kl_ffn_all": round(kl_frz_ffn_all, 6),
                "kl_ffn_upper12": round(kl_frz_ffn_up, 6),
                "kl_both_exactness": round(kl_frz_both, 6),
                "kl_red_op_all_pct": round(red_frz_op_all, 2),
                "kl_red_op_conv_pct": round(red_frz_op_conv, 2),
                "kl_red_op_attn_pct": round(red_frz_op_attn, 2),
                "kl_red_op_upper12_pct": round(red_frz_op_up, 2),
                "kl_red_ffn_all_pct": round(red_frz_ffn_all, 2),
                "kl_red_ffn_upper12_pct": round(red_frz_ffn_up, 2),
                "kl_red_both_exactness_pct": round(red_frz_both, 2),
                "l2_norm_op_all": round(float(sum_op_all.norm().item()), 4),
                "l2_norm_op_conv": round(float(sum_op_conv.norm().item()), 4),
                "l2_norm_op_attn": round(float(sum_op_attn.norm().item()), 4),
                "l2_norm_ffn_all": round(float(sum_ffn_all.norm().item()), 4),
            }

            result["site_test"] = {
                "kl_base": round(kl_base, 6),
                "kl_ffn_res_all24": round(kl_ffn_all, 6) if not np.isnan(kl_ffn_all) else None,
                "kl_ffn_res_upper12": round(kl_ffn_up, 6),
                "kl_ffn_res_upper12_naive": round(kl_ffn_up_naive, 6) if not np.isnan(kl_ffn_up_naive) else None,
                "kl_op_delta_only": round(kl_frz_op_all, 6),
                "kl_ffn_delta_only": round(kl_frz_ffn_all, 6),
                "kl_red_ffn_res_all24_pct": round(red_ffn_all, 2) if not np.isnan(red_ffn_all) else None,
                "kl_red_ffn_res_upper12_pct": round(red_ffn_up, 2),
                "kl_red_ffn_res_upper12_naive_pct": round(red_ffn_up_naive, 2) if not np.isnan(red_ffn_up_naive) else None,
                "kl_red_op_delta_only_pct": round(red_frz_op_all, 2),
                "kl_red_ffn_delta_only_pct": round(red_frz_ffn_all, 2),
                "frozen_branch_delta": frozen_branch_delta,
                "single_layer_patching": single_layer_summary,
            }

        return result


# ----------------------------------------------------------------------
# Linear Separability (5-fold L2 Logistic Regression + Exact AUROC) & Subspace Overlap
# ----------------------------------------------------------------------


def exact_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (zero sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s[order[j]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_l2_logistic_cv_auroc(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    l2_reg: float = 1.0,
    seed: int = 20261223,
) -> float:
    """5-fold stratified-ish CV L2-regularized logistic regression AUROC in pure PyTorch CPU."""
    y_bin = np.asarray(y, dtype=np.int32)
    n_pos = int((y_bin == 1).sum())
    n_neg = int((y_bin == 0).sum())
    if n_pos < 2 or n_neg < 2:
        return float("nan")

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_bin == 1)[0]
    neg_idx = np.where(y_bin == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    k = min(n_folds, n_pos, n_neg)
    folds = np.zeros(len(y_bin), dtype=np.int32)
    for i, idx in enumerate(pos_idx):
        folds[idx] = i % k
    for i, idx in enumerate(neg_idx):
        folds[idx] = i % k

    X_f = np.asarray(X, dtype=np.float32)
    oof_scores = np.zeros(len(y_bin), dtype=np.float64)

    for f in range(k):
        va_m = folds == f
        tr_m = ~va_m
        X_tr_np = X_f[tr_m]
        y_tr_np = y_bin[tr_m].astype(np.float32)
        X_va_np = X_f[va_m]

        mu = X_tr_np.mean(axis=0, keepdims=True)
        sd = X_tr_np.std(axis=0, keepdims=True) + 1e-5
        X_tr = torch.from_numpy((X_tr_np - mu) / sd)
        X_va = torch.from_numpy((X_va_np - mu) / sd)
        y_tr = torch.from_numpy(y_tr_np)

        # Class-balanced binary cross-entropy + L2 ridge via fast L-BFGS (converges in ~15 steps)
        pos_w = float((y_tr == 0).sum().item()) / max(1.0, float((y_tr == 1).sum().item()))
        sample_w = torch.where(y_tr > 0.5, torch.full_like(y_tr, pos_w), torch.ones_like(y_tr))
        sample_w = sample_w / sample_w.mean().clamp_min(1e-8)

        w = torch.zeros(X_tr.shape[1], dtype=torch.float32, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=35, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = X_tr @ w + b
            bce = (F.binary_cross_entropy_with_logits(logits, y_tr, reduction="none") * sample_w).mean()
            loss = bce + 0.5 * (l2_reg / max(1, len(y_tr))) * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            oof_scores[va_m] = (X_va @ w + b).numpy()

    return exact_auroc(y_bin, oof_scores)


def compute_centroid_cosines(
    X: np.ndarray,
    labels: Sequence[str],
    classes: Sequence[str],
) -> Dict[str, float]:
    """Pairwise cosine similarity of class centroids after removing global `<|im_end|>` mean."""
    X_c = np.asarray(X, dtype=np.float64)
    X_c = X_c - X_c.mean(axis=0, keepdims=True)
    lbl_arr = np.asarray(labels)
    centroids: Dict[str, np.ndarray] = {}
    for cls in classes:
        m = lbl_arr == cls
        if m.any():
            c = X_c[m].mean(axis=0)
            norm = float(np.linalg.norm(c))
            if norm > 1e-8:
                centroids[cls] = c / norm
    out: Dict[str, float] = {}
    present = [c for c in classes if c in centroids]
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            a, b = present[i], present[j]
            out[f"{a}__vs__{b}"] = round(float(np.dot(centroids[a], centroids[b])), 4)
    return out


def compute_gap_subspace_metrics(
    gaps_by_event: Dict[str, np.ndarray],
    *,
    top_k: int = 8,
) -> Dict[str, Any]:
    """Compute pairwise mean-gap directional cosine and top-k right-singular subspace overlap."""
    events = [e for e, arr in gaps_by_event.items() if arr is not None and len(arr) >= 2]
    mean_dirs: Dict[str, np.ndarray] = {}
    bases: Dict[str, np.ndarray] = {}

    for e in events:
        G = np.asarray(gaps_by_event[e], dtype=np.float64)  # [N, H]
        g_bar = G.mean(axis=0)
        nrm = float(np.linalg.norm(g_bar))
        if nrm > 1e-8:
            mean_dirs[e] = g_bar / nrm
        # Economy SVD of G (N << H usually -> use G @ G^T eigendecomposition for speed)
        k_eff = min(top_k, G.shape[0], G.shape[1])
        if G.shape[0] <= G.shape[1]:
            evals, U = np.linalg.eigh(G @ G.T)
            idx = np.argsort(evals)[::-1][:k_eff]
            ev = np.maximum(evals[idx], 1e-12)
            V = (G.T @ U[:, idx]) / np.sqrt(ev)[None, :]
            Q, _ = np.linalg.qr(V, mode="reduced")
            bases[e] = Q[:, :k_eff]  # [H, k_eff]
        else:
            _, _, Vt = np.linalg.svd(G, full_matrices=False)
            bases[e] = Vt[:k_eff].T

    mean_cos: Dict[str, float] = {}
    subspace_overlap: Dict[str, float] = {}
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            a, b = events[i], events[j]
            if a in mean_dirs and b in mean_dirs:
                mean_cos[f"{a}__vs__{b}"] = round(float(np.dot(mean_dirs[a], mean_dirs[b])), 4)
            if a in bases and b in bases:
                Va, Vb = bases[a], bases[b]
                k_min = min(Va.shape[1], Vb.shape[1])
                ov = float(np.sum((Va.T @ Vb) ** 2) / max(1, k_min))
                subspace_overlap[f"{a}__vs__{b}"] = round(ov, 4)

    return {
        "events_present": events,
        "top_k": int(top_k),
        "mean_gap_cosine": mean_cos,
        "subspace_overlap": subspace_overlap,
    }


def evaluate_fast_decisions(
    preps: Sequence[PreparedEpisode],
    logits_by_ep: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Compute fast teacher-forced `<|duplex_out|>` decision metrics across episodes."""
    sil_tp = sil_fp = sil_fn = 0
    gt_sil_tot = gt_sil_false = 0
    side_tot = side_false = 0
    barge_ok = barge_tot = 0
    bc_fire_tp = bc_fire_fn = bc_yield_ok = bc_yield_tot = 0
    bc_fp = 0
    eos_ok = eos_tot = 0
    all_acc_ok = all_acc_tot = 0

    per_event_acc: Dict[str, List[float]] = {e: [] for e in EVENT_FAMILIES}
    per_ep_event_scores: Dict[str, Dict[str, float]] = {e: {} for e in EVENT_FAMILIES}

    for prep in preps:
        logits_3 = logits_by_ep[prep.episode_id]  # [n_chunks, 3]
        preds = np.argmax(logits_3, axis=-1)
        gt = np.asarray(prep.gt_decisions, dtype=np.int32)
        all_acc_ok += int((preds == gt).sum())
        all_acc_tot += len(gt)

        for c_idx in range(len(gt)):
            gt_s = gt[c_idx] == DEC_SILENT
            pr_s = preds[c_idx] == DEC_SILENT
            if gt_s and pr_s:
                sil_tp += 1
            elif (not gt_s) and pr_s:
                sil_fp += 1
            elif gt_s and (not pr_s):
                sil_fn += 1
            if gt_s:
                gt_sil_tot += 1
                if not pr_s:
                    gt_sil_false += 1
            if prep.family == "side_talk":
                side_tot += 1
                if not pr_s:
                    side_false += 1

        # Backchannel F1 on user_active_chunks
        ann = prep.episode.get("annotations", {}) or {}
        if prep.family == "backchannel":
            expected_bc = {int(i) for i in ann.get("backchannel_chunk_indices", [])}
            user_active = [int(i) for i in ann.get("user_active_chunks", [])]
            pred_bc = set()
            for u in user_active:
                if u < len(preds) and preds[u] != DEC_SILENT:
                    nxt_sil = (u + 1 >= len(preds)) or (preds[u + 1] == DEC_SILENT)
                    if nxt_sil:
                        pred_bc.add(u)
                    else:
                        bc_fp += 1
            for b in expected_bc:
                if b in pred_bc:
                    bc_fire_tp += 1
                else:
                    bc_fire_fn += 1
            for p_idx in pred_bc:
                if p_idx not in expected_bc:
                    bc_fp += 1

        # Per-event accuracy
        ep_ev_hits: Dict[str, List[float]] = {e: [] for e in EVENT_FAMILIES}
        for pt in prep.event_points:
            hit = 1.0 if int(preds[pt.chunk_index]) == pt.gt_decision else 0.0
            per_event_acc[pt.event_type].append(hit)
            ep_ev_hits[pt.event_type].append(hit)
            if pt.subkind == "barge_yield":
                barge_tot += 1
                barge_ok += int(preds[pt.chunk_index] == DEC_SILENT)
            elif pt.subkind == "bc_yield":
                bc_yield_tot += 1
                bc_yield_ok += int(preds[pt.chunk_index] == DEC_SILENT)
            elif pt.subkind == "eos_stop":
                eos_tot += 1
                eos_ok += int(preds[pt.chunk_index] == DEC_SILENT)

        for e in EVENT_FAMILIES:
            if ep_ev_hits[e]:
                per_ep_event_scores[e][prep.episode_id] = float(np.mean(ep_ev_hits[e]))

    sil_p = sil_tp / max(1, sil_tp + sil_fp)
    sil_r = sil_tp / max(1, sil_tp + sil_fn)
    sil_f1 = 2.0 * sil_p * sil_r / max(1e-8, sil_p + sil_r)
    bc_p = bc_fire_tp / max(1, bc_fire_tp + bc_fp)
    bc_r = bc_fire_tp / max(1, bc_fire_tp + bc_fire_fn)
    bc_f1 = 2.0 * bc_p * bc_r / max(1e-8, bc_p + bc_r) if (bc_p + bc_r) > 0 else 0.0

    event_acc_summary = {
        e: (round(float(np.mean(v)), 4) if v else None) for e, v in per_event_acc.items()
    }
    # Composite decision score for gamma line search (equal weight across key metrics)
    composite = float(
        0.25 * sil_f1
        + 0.20 * (1.0 - gt_sil_false / max(1, gt_sil_tot))
        + 0.20 * (barge_ok / max(1, barge_tot) if barge_tot else 1.0)
        + 0.15 * bc_f1
        + 0.20 * (eos_ok / max(1, eos_tot) if eos_tot else 1.0)
    )
    return {
        "episodes": len(preps),
        "decision_3way_acc": round(all_acc_ok / max(1, all_acc_tot), 4),
        "silence_f1": round(sil_f1, 4),
        "false_speak_rate": round(gt_sil_false / max(1, gt_sil_tot), 4),
        "side_talk_false_speak_rate": round(side_false / max(1, side_tot), 4),
        "barge_yield_acc": round(barge_ok / max(1, barge_tot), 4) if barge_tot else None,
        "backchannel_f1": round(bc_f1, 4),
        "bc_yield_acc": round(bc_yield_ok / max(1, bc_yield_tot), 4) if bc_yield_tot else None,
        "eos_stop_acc": round(eos_ok / max(1, eos_tot), 4) if eos_tot else None,
        "event_acc": event_acc_summary,
        "composite_decision_score": round(composite, 4),
        "per_ep_event_scores": per_ep_event_scores,
    }


def screen_teacher_harnesses(
    model: DuplexProbeModel,
    preps: Sequence[PreparedEpisode],
    *,
    harnesses: Sequence[str] = HARNESS_NAMES,
    margin_min: float = 1.0,
    n_flips: int = 20_000,
    seed: int = 20261223,
) -> Dict[str, Any]:
    """Stage 0: evaluate Student vs H1/H2/H3 Teacher harnesses on all event probe points.

    Uses episode-clustered paired sign-flip test (20,000 flips) + Holm correction across events.
    """
    model.clear_all_edits()
    # 1. Fast baseline Student logits for all episodes
    stu_logits_by_ep: Dict[str, np.ndarray] = {}
    for prep in preps:
        logits_3, _ = model.run_fast_episode_decisions(prep)
        stu_logits_by_ep[prep.episode_id] = logits_3

    results: Dict[str, Any] = {}
    for h_name in harnesses:
        per_ev_rows: Dict[str, List[Dict[str, Any]]] = {e: [] for e in EVENT_FAMILIES}
        ep_deltas: Dict[str, Dict[str, List[float]]] = {e: {} for e in EVENT_FAMILIES}

        for prep in preps:
            stu_l3_ep = stu_logits_by_ep[prep.episode_id]
            for pt in prep.event_points:
                stu_l3 = stu_l3_ep[pt.chunk_index].tolist()
                stu_dec = int(np.argmax(stu_l3))
                stu_ok = stu_dec == pt.gt_decision

                stu_emb, tea_emb = model.build_teacher_sequence(prep, pt, h_name)
                tea_h = model.forward_full_hidden(tea_emb)[:, -1, :]
                tea_l3 = model.project_3way_logits(tea_h[0]).cpu().tolist()
                tea_dec = int(np.argmax(tea_l3))
                tea_ok = tea_dec == pt.gt_decision
                tea_margin = _decision_margin(tea_l3, pt.gt_decision)

                verified_gap = (not stu_ok) and tea_ok and (tea_margin >= margin_min)
                row = {
                    "episode_id": pt.episode_id,
                    "chunk_index": pt.chunk_index,
                    "event_type": pt.event_type,
                    "subkind": pt.subkind,
                    "gt_decision": pt.gt_decision,
                    "stu_dec": stu_dec,
                    "tea_dec": tea_dec,
                    "stu_ok": stu_ok,
                    "tea_ok": tea_ok,
                    "tea_margin": round(tea_margin, 4),
                    "verified_gap": verified_gap,
                }
                per_ev_rows[pt.event_type].append(row)
                ep_deltas[pt.event_type].setdefault(pt.episode_id, []).append(
                    float(int(tea_ok) - int(stu_ok))
                )

        ev_stats: Dict[str, Any] = {}
        raw_p_events: List[str] = []
        raw_ps: List[float] = []
        for e in EVENT_FAMILIES:
            rows = per_ev_rows[e]
            n_tot = len(rows)
            n_stu_fail = sum(1 for r in rows if not r["stu_ok"])
            n_tea_pass = sum(1 for r in rows if r["tea_ok"])
            n_vgap = sum(1 for r in rows if r["verified_gap"])
            n_regress = sum(1 for r in rows if r["stu_ok"] and (not r["tea_ok"]))
            ep_means = [float(np.mean(v)) for v in ep_deltas[e].values() if v]
            p_raw = paired_sign_flip_p(ep_means, n_flips=n_flips, seed=seed) if ep_means else 1.0
            raw_p_events.append(e)
            raw_ps.append(p_raw)
            ev_stats[e] = {
                "total_points": n_tot,
                "student_acc": round(1.0 - n_stu_fail / max(1, n_tot), 4) if n_tot else None,
                "teacher_acc": round(n_tea_pass / max(1, n_tot), 4) if n_tot else None,
                "student_fail_count": n_stu_fail,
                "verified_gap_count": n_vgap,
                "verified_gap_rate_of_fails": round(n_vgap / max(1, n_stu_fail), 4) if n_stu_fail else 0.0,
                "teacher_regress_count": n_regress,
                "n_episodes": len(ep_means),
                "mean_ep_delta": round(float(np.mean(ep_means)), 4) if ep_means else 0.0,
                "p_raw": round(float(p_raw), 6),
                "verified_gap_items": [r for r in rows if r["verified_gap"]],
            }

        p_holm_list = holm_adjust(raw_ps)
        for e, ph in zip(raw_p_events, p_holm_list):
            ev_stats[e]["p_holm"] = round(float(ph), 6)
            ev_stats[e]["stat_significant"] = bool(ph <= 0.05 and ev_stats[e]["verified_gap_count"] > 0)

        results[h_name] = ev_stats

    return {
        "student_fast_metrics": evaluate_fast_decisions(preps, stu_logits_by_ep),
        "harnesses": results,
    }


def load_split_episodes(
    dataset_dir: Union[str, Path],
    split: str,
    *,
    max_episodes: int = 0,
) -> List[Dict[str, Any]]:
    """Load split JSONL with optional balanced family truncation (`max_episodes > 0`)."""
    eps = load_episodes_jsonl(Path(dataset_dir) / f"{split}.jsonl")
    if max_episodes <= 0 or max_episodes >= len(eps):
        return eps
    # Round-robin across families so smoke runs cover barge_in, backchannel, side_talk, etc.
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for ep in eps:
        by_fam.setdefault(str(ep["family"]), []).append(ep)
    # Prioritize duplex interaction families first
    fam_order = [
        f
        for f in ("barge_in", "backchannel", "side_talk", "async_delegation", "compaction_resume")
        if f in by_fam
    ] + [f for f in by_fam if f not in ("barge_in", "backchannel", "side_talk", "async_delegation", "compaction_resume")]
    selected: List[Dict[str, Any]] = []
    idx = 0
    while len(selected) < max_episodes:
        added = False
        for f in fam_order:
            if idx < len(by_fam[f]):
                selected.append(by_fam[f][idx])
                added = True
                if len(selected) >= max_episodes:
                    break
        if not added:
            break
        idx += 1
    return selected
