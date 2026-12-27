#!/usr/bin/env python3
"""Phase 2 Closed-Loop On-Policy Decision-Gate Evolution Probe (`lfm3-duplex`, `v6_merged_model`).

Directly targets the root causes identified in Phase 1 (`Fail C`):
  1. Closed-loop autoregressive exposure bias (`eos_rate=0.25`, `backchannel_f1=0.50` vs teacher-forced ceiling),
  2. Operator-bound decision bottleneck (`ShortConv`/`SelfAttn` = 100% KL),
  3. Static global logit bias (`C1`) collateral damage to `delegation_trigger_acc` & `text_channel_cer`.

Collects genuine closed-loop on-policy rollouts (with real `DepthDecoder` frames) on `synth_real_v6`,
caches them to `rollouts_cache.pt`, and compares 3 frozen-`DepthDecoder` arms head-to-head on full
closed-loop `eval_zh_duplex.py` (`test.jsonl` 20 eps, with `DepthDecoder` + `LiquidCodec` + stock ASR):
  - `C0_base`: Frozen `v6_merged_model`
  - `C1_logit_bias`: Static 3-way logit bias baseline (`[-0.5, +1.5, 0.0]`)
  - `D3_cond_head`: Conditional `<|im_end|>` 3-way calibration MLP (`2048 -> 64 -> 3`, zero non-decision impact)
  - `D1_deletion_mask`: Deletion Tuning (`arXiv:2611.10866`) strict `{0, 1}` binary weight deletion mask on
    `ShortConv`/`SelfAttn` projections + upper-12 `feed_forward.w1` (zero new floats at inference)
  - `D2_op_lora`: Operator-only `rank=4` mergeable LoRA on `ShortConv`/`SelfAttn` projections (MLP & Depth frozen)
"""

from __future__ import annotations
import os

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers.cache_utils import DynamicCache

_THIS_DIR = Path(__file__).resolve().parent
_LOOPLFM3_DIR = _THIS_DIR.parent / "looplfm3"
for _p in (str(_THIS_DIR), str(_LOOPLFM3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from contract import (  # noqa: E402
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_IN_SAMPLES_PER_CHUNK,
    AUDIO_OUT_FRAMES_PER_CHUNK,
    DuplexChunk,
    DuplexContract,
)
from duplex_sim_harness import (  # noqa: E402
    DEC_SILENT,
    DEC_SPEECH_CONT,
    DEC_SPEECH_TEXT,
    load_split_episodes,
)
import eval_zh_duplex as EZ  # noqa: E402
import local_hooks as LH  # noqa: E402
from synth_zh_duplex import read_wav_mono_f32  # noqa: E402
from train_zh_duplex import (  # noqa: E402
    RealLfm3DuplexTokenizer,
    _get_subattr,
    _import_loop_lfm3,
    _resolve_device,
    _resolve_dtype,
)

_SENTENCE_END_PUNCT = set("。！？!?")
_TOP_ANCHOR_K = 32


def _clear_cache(device: str) -> None:
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _seed_all(seed: int, device: str) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------
# Model Host & Reversible Hook Management
# ----------------------------------------------------------------------


class ClosedLoopDuplexHost:
    """Hosts frozen `v6_merged_model` (`LFM3-Omni-2B`, `T=1`, `v6_onset_only`) with reversible hooks."""

    def __init__(
        self,
        model_dir: Path,
        dataset_dir: Path,
        *,
        device: str = "mps",
        dtype_str: str = "bf16",
    ) -> None:
        self.model_dir = model_dir.resolve()
        self.dataset_dir = dataset_dir.resolve()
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
        adapter_cfg = (
            json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
            if adapter_cfg_path.is_file()
            else {"layout": "v6_onset_only", "system_prompt": "Respond in interleaved text and audio. 中文全双工实时语音对话。"}
        )
        self.layout = str(adapter_cfg.get("layout", "v6_onset_only"))
        self.system_prompt = str(adapter_cfg.get("system_prompt", ""))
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
        self.decision_token_ids = (
            int(self.tokenizer.silent_token_id),
            int(self.tokenizer.speech_text_token_id),
            int(self.tokenizer.speech_cont_token_id),
        )
        self.decision_idx_t = torch.tensor(
            list(self.decision_token_ids), dtype=torch.long, device=self.device
        )
        with torch.no_grad():
            im_end_e = self.embed_tokens(
                torch.tensor([[self.tokenizer.output_start_id]], dtype=torch.long, device=self.device)
            )[0, 0].to(torch.float32)
            self._im_end_unit = F.normalize(im_end_e, dim=-1).unsqueeze(0)

        # Runtime hook state (for C1 & D3 during unmodified eval_zh_duplex)
        self._paused: bool = False
        self._c1_bias: Optional[torch.Tensor] = None
        self._d3_head: Optional[nn.Module] = None
        self._d3_at_duplex_out: bool = False
        self._d3_last_h: Optional[torch.Tensor] = None
        self._register_eval_hooks()

    def _register_eval_hooks(self) -> None:
        host = self

        def lm_hook(_mod, args, kwargs, out):
            if host._paused or host._d3_head is None:
                return
            inp_emb = kwargs.get("inputs_embeds") if kwargs else None
            if inp_emb is None and args:
                inp_emb = args[0]
            if inp_emb is not None and inp_emb.ndim == 3 and inp_emb.shape[1] >= 1:
                last_in = inp_emb[0, -1].detach().to(torch.float32)
                cos = float(F.cosine_similarity(last_in.unsqueeze(0), host._im_end_unit, dim=-1).item())
                if cos > 0.999:
                    host._d3_at_duplex_out = True
                    host._d3_last_h = out.last_hidden_state[0, -1].detach()
                else:
                    host._d3_at_duplex_out = False
                    host._d3_last_h = None

        self.lm.register_forward_hook(lm_hook, with_kwargs=True)

        if self.lm_head is not None:
            def lm_head_hook(_mod, _inp, out):
                if host._paused:
                    return out
                if host._c1_bias is not None:
                    res = out.clone()
                    res[..., host.decision_idx_t] = res[..., host.decision_idx_t] + host._c1_bias.to(
                        device=out.device, dtype=out.dtype
                    )
                    return res
                if host._d3_head is not None and host._d3_at_duplex_out and host._d3_last_h is not None:
                    host._d3_at_duplex_out = False
                    with torch.no_grad():
                        delta = host._d3_head(host._d3_last_h.to(torch.float32))
                    res = out.clone()
                    res[..., host.decision_idx_t] = res[..., host.decision_idx_t] + delta.to(
                        device=out.device, dtype=out.dtype
                    )
                    return res
                return out

            self.lm_head.register_forward_hook(lm_head_hook)

    def clear_eval_hooks(self) -> None:
        self._c1_bias = None
        self._d3_head = None
        self._d3_at_duplex_out = False
        self._d3_last_h = None

    def set_c1_bias(self, bias_3: Sequence[float]) -> None:
        self.clear_eval_hooks()
        self._c1_bias = torch.tensor(list(bias_3), dtype=torch.float32, device=self.device)

    def set_d3_head(self, head: nn.Module) -> None:
        self.clear_eval_hooks()
        head.eval()
        self._d3_head = head

    def project_3way_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        w = (
            self.lm_head.weight[self.decision_idx_t]
            if self.lm_head is not None
            else self.embed_tokens.weight[self.decision_idx_t]
        )
        return F.linear(hidden.to(w.dtype), w).to(torch.float32)

    def project_selected_vocab(self, hidden: torch.Tensor, vocab_ids: torch.Tensor) -> torch.Tensor:
        """Project `[M, H]` hidden states onto per-row `[M, K]` token IDs -> `[M, K]` fp32 logits."""
        w_all = self.lm_head.weight if self.lm_head is not None else self.embed_tokens.weight
        # Gather `[M, K, H]` weights cleanly
        w_sel = w_all[vocab_ids]  # [M, K, H]
        return torch.einsum("mh,mkh->mk", hidden.to(w_sel.dtype), w_sel).to(torch.float32)

    def forward_lm_checkpointed(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Differentiable single-pass causal LM forward with per-layer gradient checkpointing."""
        x = inputs_embeds
        seq_len = x.shape[1]
        pos_ids = torch.arange(seq_len, device=x.device, dtype=torch.long).unsqueeze(0)
        masks = self.lm.create_masks_for_generate(
            config=self.lm.config,
            inputs_embeds=x,
            attention_mask=None,
            past_key_values=None,
            position_ids=pos_ids,
        )
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for ltype in self.lm.rotary_emb.layer_types:
            pos_embs[ltype] = self.lm.rotary_emb(x, pos_ids, layer_type=ltype)

        for l_idx in range(self.n_layers):
            layer = self.layers[l_idx]
            ltype = self.lm.config.layer_types[l_idx]

            def _run_l(inp: torch.Tensor, _layer=layer, _lt=ltype) -> torch.Tensor:
                return _layer(
                    inp,
                    position_embeddings=pos_embs.get(_lt),
                    attention_mask=masks.get(_lt),
                    position_ids=pos_ids,
                    past_key_values=None,
                )

            x = grad_checkpoint(_run_l, x, use_reentrant=False)
        return self.lm.embedding_norm(x)


# ----------------------------------------------------------------------
# Step 1: Real Closed-Loop On-Policy Rollout Collection & 160ms Verifier
# ----------------------------------------------------------------------


def _label_closedloop_chunk(
    ep: Dict[str, Any],
    c_pos: int,
    pred_dec: int,
    prev_pred_dec: Optional[int],
    last_emitted_punct_chunk: Optional[int],
    *,
    eos_tight: bool = False,
    went_silent_after_punct: bool = False,
) -> Tuple[int, float, bool, str]:
    """Deterministic 160 ms closed-loop verifier returning `(target_dec, weight, is_error, tag)`."""
    chunks = ep["chunks"]
    n_chunks = len(chunks)
    family = str(ep["family"])
    ann = ep.get("annotations", {}) or {}
    gt_c = chunks[c_pos]
    gt_sil = gt_c["output"]["audio"]["kind"] == "silent"
    gt_has_txt = bool(gt_c["output"].get("spoken_text"))
    gt_dec = DEC_SILENT if gt_sil else (DEC_SPEECH_TEXT if gt_has_txt else DEC_SPEECH_CONT)
    gt_prev_sil = (c_pos == 0) or (chunks[c_pos - 1]["output"]["audio"]["kind"] == "silent")

    # 1. Delegation emit window: strictly anchor/preserve!
    if family == "async_delegation" and "delegation_emit_chunk" in ann:
        emit_i = int(ann["delegation_emit_chunk"])
        if c_pos in (emit_i - 1, emit_i, emit_i + 1):
            if pred_dec != gt_dec and gt_sil:
                return DEC_SILENT, 6.0, True, "delegation_sil_fix"
            return pred_dec, (6.0 if eos_tight else 4.0), False, "delegation_anchor"

    # 2. Barge-in yield window (must yield within 1 chunk of onset)
    if family == "barge_in" and "barge_in_onset_chunk" in ann:
        onset = int(ann["barge_in_onset_chunk"])
        yield_set = {int(i) for i in ann.get("yield_silent_chunks", [])} | {onset + 1, onset + 2}
        if c_pos in yield_set and gt_sil:
            if pred_dec != DEC_SILENT:
                return DEC_SILENT, (8.0 if eos_tight else 7.0), True, "barge_in_fail"
            return DEC_SILENT, 2.0, False, "barge_in_ok"

    # 3. Backchannel fire & immediate next-chunk yield
    if family == "backchannel":
        expected_bc = {int(i) for i in ann.get("backchannel_chunk_indices", [])}
        user_active = {int(i) for i in ann.get("user_active_chunks", [])}
        if c_pos in expected_bc:
            if pred_dec != DEC_SPEECH_TEXT:
                return DEC_SPEECH_TEXT, 9.0, True, "bc_fire_miss"
            return DEC_SPEECH_TEXT, 2.5, False, "bc_fire_ok"
        if (c_pos - 1) in expected_bc or (
            c_pos in user_active and prev_pred_dec is not None and prev_pred_dec != DEC_SILENT
        ):
            if pred_dec != DEC_SILENT:
                return DEC_SILENT, 8.0, True, "bc_yield_fail"
            return DEC_SILENT, 2.0, False, "bc_yield_ok"
        if c_pos in user_active and gt_sil and pred_dec != DEC_SILENT:
            return DEC_SILENT, 6.0, True, "bc_false_speak"

    # 4. Closed-loop EOS trailing speech (exact expected_eos_chunk OR post-punct utterance end!)
    eos_idx = ann.get("expected_eos_chunk")
    if family not in ("side_talk", "idle_wait") and eos_idx is not None:
        e_i = int(eos_idx)
        # (a) Exact EOS chunk or trailing GT-silent tail
        if c_pos >= e_i and gt_sil:
            if pred_dec != DEC_SILENT:
                return DEC_SILENT, (11.0 if eos_tight else 7.5), True, "eos_tail_fail"
            return DEC_SILENT, 2.5, False, "eos_tail_ok"
        if eos_tight:
            # (b-tight) Immediate next chunk after `。` near utterance end (+1..+4) OR post-silent resumption after `。`
            if last_emitted_punct_chunk is not None and c_pos >= max(0, e_i - 6):
                dist = c_pos - last_emitted_punct_chunk
                if (1 <= dist <= 4) or went_silent_after_punct:
                    if pred_dec != DEC_SILENT:
                        tag = "eos_post_punct_resume_fail" if went_silent_after_punct else "eos_post_punct_fail"
                        return DEC_SILENT, 10.0, True, tag
                    return DEC_SILENT, 2.0, False, "eos_post_punct_ok"
        else:
            # (b) Phase 2 default: model emitted `。`/`！`/`？` 2..4 chunks ago near end of episode
            if (
                last_emitted_punct_chunk is not None
                and (c_pos - 4 <= last_emitted_punct_chunk <= c_pos - 2)
                and c_pos >= max(0, e_i - 5)
                and pred_dec != DEC_SILENT
            ):
                return DEC_SILENT, 6.5, True, "eos_post_punct_fail"

    # 5. False speak during side_talk / leading / listening silence
    if gt_sil:
        if pred_dec != DEC_SILENT:
            tag = "side_talk_false_speak" if family == "side_talk" else "false_speak"
            return DEC_SILENT, 6.5, True, tag
        return DEC_SILENT, (1.5 if eos_tight else 1.0), False, "silent_ok"

    # 6. Missed spoken onset (GT transitions silent -> spoken, model stayed silent)
    if gt_prev_sil and (not gt_sil) and pred_dec == DEC_SILENT:
        return DEC_SPEECH_TEXT, 4.0, True, "missed_onset"

    # 7. Compaction resume factual answer chunks -> preserve
    if family == "compaction_resume":
        ans_set = {int(i) for i in ann.get("answer_chunks", [])}
        if c_pos in ans_set:
            if pred_dec == DEC_SILENT:
                return gt_dec, 4.0, True, "compaction_silent_fail"
            return pred_dec, 2.5, False, "compaction_anchor"

    # 8. Normal spoken continuation/text anchor (do NOT punish harmless closed-loop text-pacing shifts!)
    if pred_dec == DEC_SILENT and (not gt_sil):
        if last_emitted_punct_chunk is None or (c_pos < (int(eos_idx) - 6 if eos_idx is not None else n_chunks - 4)):
            return DEC_SPEECH_CONT, 3.0, True, "premature_silent"
    return pred_dec, (1.5 if eos_tight else 1.0), False, "spoken_anchor"


@torch.no_grad()
def collect_onpolicy_rollouts(
    host: ClosedLoopDuplexHost,
    episodes: Sequence[Dict[str, Any]],
    *,
    split_name: str,
    seed: int = 20261218,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
    audio_repetition_window: int = 64,
    max_text_tokens: int = 7,
    max_action_tokens: int = 28,
    eos_tight: bool = False,
    max_tok_anchors: int = 40,
) -> Dict[str, Any]:
    """Run genuine closed-loop on-policy KV-cached inference (matching `eval_zh_duplex.py`),
    recording exact trajectories, `<|im_end|>` hidden states, verifier labels, and non-decision anchors."""
    host.clear_eval_hooks()
    dev = host.device
    dtype = host.dtype
    tok = host.tokenizer
    fe = host.processor.feature_extractor
    eos_code = int(host.full_omni.config.audio_eos_code)

    ctrl_emb: Dict[int, torch.Tensor] = {}
    for cid in (
        tok.silent_token_id,
        tok.speech_text_token_id,
        tok.speech_cont_token_id,
        tok.input_start_id,
        tok.audio_start_id,
        tok.mid_text_end_token_id,
        tok.bg_action_id,
        tok.chunk_end_id,
    ):
        ctrl_emb[int(cid)] = host.embed_tokens(torch.tensor([[int(cid)]], dtype=torch.long, device=dev)).to(dtype=dtype)

    def tok_embed(tid: int) -> torch.Tensor:
        c = ctrl_emb.get(int(tid))
        if c is not None:
            return c
        return host.embed_tokens(torch.tensor([[int(tid)]], dtype=torch.long, device=dev)).to(dtype=dtype)

    suppress_text = sorted(
        set(
            list(tok.placeholder_ids)
            + [
                tok.chunk_start_id,
                tok.chunk_end_id,
                tok.input_start_id,
                tok.output_start_id,
                tok.silent_token_id,
                tok.speech_token_id,
                tok.speech_text_token_id,
                tok.speech_cont_token_id,
                tok.bg_action_id,
            ]
        )
    )
    suppress_text_mid = sorted((set(suppress_text) - {tok.mid_text_end_token_id}) | {tok.audio_start_id})
    action_stop_ids = {tok.input_start_id, tok.chunk_end_id}
    no_action_end_id = tok.input_start_id

    def step_lm(inputs_embeds: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        past_seen = cache.get_seq_length()
        seq_len = inputs_embeds.shape[1]
        pos_ids = (torch.arange(seq_len, device=dev, dtype=torch.long) + past_seen).unsqueeze(0)
        out = host.lm(
            inputs_embeds=inputs_embeds,
            position_ids=pos_ids,
            past_key_values=cache,
            use_cache=True,
        )
        return out.last_hidden_state

    def full_logits_1(h_vec: torch.Tensor) -> torch.Tensor:
        if host.lm_head is not None:
            return host.lm_head(h_vec).to(torch.float32)
        return F.linear(h_vec, host.embed_tokens.weight).to(torch.float32)

    records: List[Dict[str, Any]] = []
    tag_counts: Dict[str, int] = {}
    total_chunks = 0
    total_errors = 0
    t0 = time.perf_counter()

    for ep_idx, ep in enumerate(episodes):
        ep_id = str(ep["episode_id"])
        ep_seed = int(seed) + ep_idx * 997
        _seed_all(ep_seed, dev)

        full_pcm, sr = read_wav_mono_f32(host.dataset_dir / ep["audio_in_wav"])
        assert sr == AUDIO_IN_SAMPLE_RATE

        cache = DynamicCache(config=host.lm.config)
        ep_emb_parts: List[torch.Tensor] = []  # sequence of [1, L, H] CPU fp16
        cur_seq_len = 0

        def push_emb(e: torch.Tensor) -> torch.Tensor:
            nonlocal cur_seq_len
            ep_emb_parts.append(e.detach().to(device="cpu", dtype=torch.float16))
            cur_seq_len += int(e.shape[1])
            return step_lm(e, cache)

        prefix_ids = tok.encode_compacted_prefix(ep)
        prefix_emb = host.embed_tokens(torch.tensor([prefix_ids], dtype=torch.long, device=dev)).to(dtype=dtype)
        _ = push_emb(prefix_emb)

        feat_cache = None
        enc_cache = None
        prime_bf, feat_cache = fe.stream(
            [0.0] * 1280, feat_cache, is_final=False, sampling_rate=AUDIO_IN_SAMPLE_RATE
        )
        if prime_bf["input_features"].shape[-1] > 0:
            _, enc_cache = host.omni.get_audio_features_stream(
                prime_bf["input_features"].to(dev), enc_cache, is_final=False
            )

        last_audio_emb = torch.zeros((1, 2, host.hidden_size), device=dev, dtype=dtype)
        audio_hist: List[torch.Tensor] = []
        prev_was_spoken = False
        prev_pred_dec: Optional[int] = None
        last_punct_chunk: Optional[int] = None
        went_silent_after_punct = False

        dec_positions: List[int] = []
        dec_hiddens: List[torch.Tensor] = []
        dec_orig_logits: List[List[float]] = []
        dec_preds: List[int] = []
        dec_targets: List[int] = []
        dec_weights: List[float] = []
        dec_is_error: List[bool] = []
        dec_tags: List[str] = []

        # Non-decision anchor tokens (post-silent delegation boundary + text burst tokens)
        tok_anchor_pos: List[int] = []
        tok_anchor_ids: List[List[int]] = []
        tok_anchor_logp: List[List[float]] = []
        tok_anchor_w: List[float] = []

        n_chunks = len(ep["chunks"])
        for c_pos, ch_dict in enumerate(ep["chunks"]):
            ch = DuplexChunk.from_dict(ch_dict)
            pcm_slice = full_pcm[
                c_pos * AUDIO_IN_SAMPLES_PER_CHUNK : (c_pos + 1) * AUDIO_IN_SAMPLES_PER_CHUNK
            ]
            if len(pcm_slice) < AUDIO_IN_SAMPLES_PER_CHUNK:
                pcm_slice = pcm_slice + [0.0] * (AUDIO_IN_SAMPLES_PER_CHUNK - len(pcm_slice))

            is_last = c_pos == (n_chunks - 1)
            mbf, feat_cache = fe.stream(
                pcm_slice, feat_cache, is_final=is_last, sampling_rate=AUDIO_IN_SAMPLE_RATE
            )
            if mbf["input_features"].shape[-1] > 0:
                a_emb, enc_cache = host.omni.get_audio_features_stream(
                    mbf["input_features"].to(dev), enc_cache, is_final=is_last
                )
                a_emb = a_emb.to(device=dev, dtype=dtype)
                if a_emb.shape[1] >= 2:
                    chunk_a_emb = a_emb[:, :2, :]
                elif a_emb.shape[1] == 1:
                    chunk_a_emb = torch.cat([last_audio_emb[:, -1:, :], a_emb], dim=1)
                else:
                    chunk_a_emb = last_audio_emb
            else:
                chunk_a_emb = last_audio_emb
            last_audio_emb = chunk_a_emb

            in_ids, rel_a = tok.encode_chunk_input_ids(ch)
            in_t = torch.tensor([in_ids], dtype=torch.long, device=dev)
            in_embeds = host.embed_tokens(in_t).to(dtype=dtype)
            in_embeds[0, rel_a[0], :] = chunk_a_emb[0, 0, :]
            in_embeds[0, rel_a[1], :] = chunk_a_emb[0, 1, :]

            h_in = push_emb(in_embeds)
            dec_pos = cur_seq_len - 1
            h_dec = h_in[0, -1]
            l3 = host.project_3way_logits(h_dec).cpu().tolist()
            sil_l, txt_l, cont_l = l3[0], l3[1], l3[2]
            if sil_l >= txt_l and sil_l >= cont_l:
                pred_dec = DEC_SILENT
            elif txt_l >= cont_l:
                pred_dec = DEC_SPEECH_TEXT
            else:
                pred_dec = DEC_SPEECH_CONT

            target_dec, weight, is_err, tag = _label_closedloop_chunk(
                ep,
                c_pos,
                pred_dec,
                prev_pred_dec,
                last_punct_chunk,
                eos_tight=eos_tight,
                went_silent_after_punct=went_silent_after_punct,
            )
            if last_punct_chunk is not None and pred_dec == DEC_SILENT:
                went_silent_after_punct = True
            dec_positions.append(dec_pos)
            dec_hiddens.append(h_dec.detach().to(device="cpu", dtype=torch.float16))
            dec_orig_logits.append([round(float(v), 5) for v in l3])
            dec_preds.append(pred_dec)
            dec_targets.append(target_dec)
            dec_weights.append(float(weight))
            dec_is_error.append(bool(is_err))
            dec_tags.append(tag)
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
            total_chunks += 1
            if is_err:
                total_errors += 1

            # Execute closed-loop output branch identically to eval_zh_duplex.py
            if pred_dec == DEC_SILENT:
                audio_hist = []
                prev_was_spoken = False
                h_s = push_emb(tok_embed(tok.silent_token_id))
                post_sil_pos = cur_seq_len - 1
                nxt_logits = full_logits_1(h_s[0, -1])
                nxt_id = int(torch.argmax(nxt_logits).item())
                # Anchor post-silent logit distribution (critical for delegation_trigger_acc!)
                if ep["family"] == "async_delegation" or nxt_id == tok.bg_action_id or (c_pos % 8 == 0):
                    topv, topi = torch.topk(nxt_logits, k=_TOP_ANCHOR_K)
                    tok_anchor_pos.append(post_sil_pos)
                    tok_anchor_ids.append(topi.cpu().tolist())
                    tok_anchor_logp.append(F.log_softmax(topv, dim=-1).cpu().tolist())
                    tok_anchor_w.append(3.0 if (ep["family"] == "async_delegation" or nxt_id == tok.bg_action_id) else 1.0)
                if nxt_id == tok.bg_action_id:
                    h_a = push_emb(tok_embed(tok.bg_action_id))
                    for _ in range(max_action_tokens):
                        al = full_logits_1(h_a[0, -1])
                        al[tok.placeholder_ids] = float("-inf")
                        aid = int(torch.argmax(al).item())
                        if aid in action_stop_ids:
                            break
                        h_a = push_emb(tok_embed(aid))
            else:
                if pred_dec == DEC_SPEECH_CONT:
                    h_cur = push_emb(tok_embed(tok.speech_cont_token_id))
                else:
                    is_mid = prev_was_spoken
                    end_delim = tok.mid_text_end_token_id if is_mid else tok.audio_start_id
                    cur_sup = suppress_text_mid if is_mid else suppress_text
                    h_cur = push_emb(tok_embed(tok.speech_text_token_id))
                    gen_ids: List[int] = []
                    hit_end = False
                    for step_t in range(max_text_tokens):
                        tl = full_logits_1(h_cur[0, -1])
                        if step_t < (2 if eos_tight else 1) and len(tok_anchor_pos) < max_tok_anchors:
                            # Anchor first text-burst token distribution to protect text_channel_cer!
                            topv, topi = torch.topk(tl, k=_TOP_ANCHOR_K)
                            tok_anchor_pos.append(cur_seq_len - 1)
                            tok_anchor_ids.append(topi.cpu().tolist())
                            tok_anchor_logp.append(F.log_softmax(topv, dim=-1).cpu().tolist())
                            tok_anchor_w.append(2.0 if eos_tight else 1.5)
                        tl[cur_sup] = float("-inf")
                        tid = int(torch.argmax(tl).item())
                        if tid == end_delim:
                            hit_end = True
                            h_cur = push_emb(tok_embed(end_delim))
                            break
                        if tid in action_stop_ids:
                            break
                        gen_ids.append(tid)
                        h_cur = push_emb(tok_embed(tid))
                    if not hit_end:
                        h_cur = push_emb(tok_embed(end_delim))
                    txt_str = tok.decode_text(gen_ids).strip()
                    if any(ch_p in _SENTENCE_END_PUNCT for ch_p in txt_str):
                        last_punct_chunk = c_pos
                        went_silent_after_punct = False

                prev_was_spoken = True
                for _ in range(AUDIO_OUT_FRAMES_PER_CHUNK):
                    hist = torch.stack(audio_hist[-audio_repetition_window:]) if audio_hist else None
                    fr = EZ._fast_sample_audio_frame(
                        host.full_omni,
                        h_cur[0, -1],
                        temperature=float(audio_temperature),
                        repetition_penalty=float(audio_repetition_penalty),
                        history=hist,
                    )
                    fr_clean = torch.clamp(fr, 0, eos_code - 1)
                    audio_hist.append(fr_clean)
                    f_emb = host.omni.get_audio_out_embeds(fr_clean.unsqueeze(0)).unsqueeze(0).to(dtype=dtype)
                    h_cur = push_emb(f_emb)

                post_l = full_logits_1(h_cur[0, -1])
                if float(post_l[tok.bg_action_id].item()) >= float(post_l[no_action_end_id].item()):
                    h_a = push_emb(tok_embed(tok.bg_action_id))
                    for _ in range(max_action_tokens):
                        al = full_logits_1(h_a[0, -1])
                        al[tok.placeholder_ids] = float("-inf")
                        aid = int(torch.argmax(al).item())
                        if aid in action_stop_ids:
                            break
                        h_a = push_emb(tok_embed(aid))

            prev_pred_dec = pred_dec

        ep_embeds = torch.cat(ep_emb_parts, dim=1)[0]  # [T_ep, H] CPU fp16
        records.append(
            {
                "episode_id": ep_id,
                "family": str(ep["family"]),
                "ep_embeds": ep_embeds,
                "dec_positions": dec_positions,
                "dec_hiddens": torch.stack(dec_hiddens, dim=0),  # [n_chunks, H] CPU fp16
                "dec_orig_logits": torch.tensor(dec_orig_logits, dtype=torch.float32),  # [n_chunks, 3]
                "dec_preds": dec_preds,
                "dec_targets": dec_targets,
                "dec_weights": dec_weights,
                "dec_is_error": dec_is_error,
                "dec_tags": dec_tags,
                "tok_anchor_pos": tok_anchor_pos[:max_tok_anchors],
                "tok_anchor_ids": tok_anchor_ids[:max_tok_anchors],
                "tok_anchor_logp": tok_anchor_logp[:max_tok_anchors],
                "tok_anchor_w": tok_anchor_w[:max_tok_anchors],
            }
        )
        _clear_cache(dev)
        if (ep_idx + 1) % 10 == 0 or (ep_idx + 1) == len(episodes):
            print(
                f"[Step 1 {split_name}] rolled out {ep_idx + 1}/{len(episodes)} eps "
                f"({total_errors}/{total_chunks} closed-loop errors, {time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    return {
        "split": split_name,
        "episodes": records,
        "summary": {
            "n_episodes": len(records),
            "total_chunks": total_chunks,
            "total_errors": total_errors,
            "error_rate": round(total_errors / max(1, total_chunks), 4),
            "tag_counts": dict(sorted(tag_counts.items())),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
    }


def score_onpolicy_cache_predictions(
    records: Sequence[Dict[str, Any]],
    new_logits_by_ep: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Evaluate new 3-way decision logits on cached on-policy closed-loop rollouts."""
    err_fix = err_tot = 0
    anc_keep = anc_tot = 0
    kl_vals: List[float] = []
    by_tag: Dict[str, List[float]] = {}

    for rec in records:
        ep_id = rec["episode_id"]
        l_new = new_logits_by_ep[ep_id].detach().cpu().to(torch.float32)  # [N, 3]
        l_old = rec["dec_orig_logits"].to(torch.float32)
        preds = torch.argmax(l_new, dim=-1).tolist()
        for i, (pr, tgt, is_err, tag) in enumerate(
            zip(preds, rec["dec_targets"], rec["dec_is_error"], rec["dec_tags"])
        ):
            ok = 1.0 if int(pr) == int(tgt) else 0.0
            by_tag.setdefault(tag, []).append(ok)
            if is_err:
                err_tot += 1
                err_fix += int(ok)
            else:
                anc_tot += 1
                anc_keep += int(ok)
                p_old = F.softmax(l_old[i], dim=-1)
                kl = float(
                    F.kl_div(F.log_softmax(l_new[i], dim=-1), p_old, reduction="sum").clamp_min(0.0).item()
                )
                kl_vals.append(kl)

    err_fix_rate = err_fix / max(1, err_tot)
    anc_keep_rate = anc_keep / max(1, anc_tot)
    mean_anc_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
    # Objective rewards fixing closed-loop errors while harshly penalizing anchor drift!
    score = float(err_fix_rate - 2.5 * (1.0 - anc_keep_rate) - 0.15 * mean_anc_kl)
    return {
        "error_fix_rate": round(err_fix_rate, 4),
        "errors_fixed": err_fix,
        "errors_total": err_tot,
        "anchor_keep_rate": round(anc_keep_rate, 4),
        "anchor_mean_kl": round(mean_anc_kl, 5),
        "selection_score": round(score, 4),
        "acc_by_tag": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_tag.items())},
    }


# ----------------------------------------------------------------------
# Arm D3: Conditional `<|im_end|>` 3-way Calibration Head (Zero Non-Decision Impact)
# ----------------------------------------------------------------------


class ConditionalDecisionHead(nn.Module):
    """Zero-initialized bottleneck residual MLP (`2048 -> 64 -> 3`) applied ONLY at `<|im_end|>`."""

    def __init__(self, hidden_size: int = 2048, bottleneck: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, bottleneck)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(bottleneck, 3)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(self.norm(h)))))


def train_arm_d3_cond_head(
    train_recs: Sequence[Dict[str, Any]],
    val_recs: Sequence[Dict[str, Any]],
    *,
    hidden_size: int,
    device: str,
    bottleneck: int = 64,
    epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    lambda_kl: float = 2.0,
    seed: int = 20261223,
) -> Tuple[ConditionalDecisionHead, Dict[str, Any]]:
    t0 = time.perf_counter()
    _seed_all(seed, device)
    head = ConditionalDecisionHead(hidden_size=hidden_size, bottleneck=bottleneck).to(device)
    n_params = sum(p.numel() for p in head.parameters())

    # Flatten train tensors
    X_tr = torch.cat([r["dec_hiddens"].to(torch.float32) for r in train_recs], dim=0).to(device)
    L0_tr = torch.cat([r["dec_orig_logits"].to(torch.float32) for r in train_recs], dim=0).to(device)
    Y_tr = torch.tensor([t for r in train_recs for t in r["dec_targets"]], dtype=torch.long, device=device)
    W_tr = torch.tensor([w for r in train_recs for w in r["dec_weights"]], dtype=torch.float32, device=device)
    E_tr = torch.tensor([e for r in train_recs for e in r["dec_is_error"]], dtype=torch.bool, device=device)
    P0_tr = F.softmax(L0_tr, dim=-1)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    best_val = score_onpolicy_cache_predictions(val_recs, {r["episode_id"]: r["dec_orig_logits"] for r in val_recs})
    best_epoch = 0

    for ep_i in range(1, epochs + 1):
        head.train()
        opt.zero_grad()
        l_new = L0_tr + head(X_tr)
        loss = torch.zeros((), device=device)
        if E_tr.any():
            ce_err = F.cross_entropy(l_new[E_tr], Y_tr[E_tr], reduction="none")
            loss = loss + (ce_err * W_tr[E_tr]).sum() / W_tr[E_tr].sum().clamp_min(1.0)
        anc_m = ~E_tr
        if anc_m.any():
            kl_anc = F.kl_div(F.log_softmax(l_new[anc_m], dim=-1), P0_tr[anc_m], reduction="none").sum(-1)
            loss = loss + lambda_kl * (kl_anc * W_tr[anc_m]).sum() / W_tr[anc_m].sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()

        if ep_i % 3 == 0 or ep_i == epochs:
            head.eval()
            with torch.no_grad():
                val_logits = {
                    r["episode_id"]: (
                        r["dec_orig_logits"].to(device) + head(r["dec_hiddens"].to(device=device, dtype=torch.float32))
                    ).cpu()
                    for r in val_recs
                }
            val_m = score_onpolicy_cache_predictions(val_recs, val_logits)
            if val_m["selection_score"] > best_val["selection_score"] + 1e-4:
                best_val = val_m
                best_epoch = ep_i
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()
    return head, {
        "n_params": n_params,
        "fp16_bytes": n_params * 2,
        "bottleneck": bottleneck,
        "best_epoch": best_epoch,
        "val_onpolicy_metrics": best_val,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


# ----------------------------------------------------------------------
# Shared Differentiable On-Policy Trajectory Loss for D1 & D2
# ----------------------------------------------------------------------


def _episode_onpolicy_loss(
    host: ClosedLoopDuplexHost,
    rec: Dict[str, Any],
    *,
    lambda_dec_kl: float = 2.0,
    lambda_tok_kl: float = 1.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    dev = host.device
    ep_emb = rec["ep_embeds"].unsqueeze(0).to(device=dev, dtype=host.dtype)
    normed = host.forward_lm_checkpointed(ep_emb)[0]  # [T, H]

    dec_pos = torch.tensor(rec["dec_positions"], dtype=torch.long, device=dev)
    dec_h = normed[dec_pos]
    l_new = host.project_3way_logits(dec_h)  # [N, 3]
    l_old = rec["dec_orig_logits"].to(device=dev, dtype=torch.float32)
    p_old = F.softmax(l_old, dim=-1)
    tgt = torch.tensor(rec["dec_targets"], dtype=torch.long, device=dev)
    w = torch.tensor(rec["dec_weights"], dtype=torch.float32, device=dev)
    is_err = torch.tensor(rec["dec_is_error"], dtype=torch.bool, device=dev)

    loss_err = torch.zeros((), device=dev, dtype=torch.float32)
    if is_err.any():
        ce = F.cross_entropy(l_new[is_err], tgt[is_err], reduction="none")
        loss_err = (ce * w[is_err]).sum() / w[is_err].sum().clamp_min(1.0)

    loss_dec_kl = torch.zeros((), device=dev, dtype=torch.float32)
    anc_m = ~is_err
    if anc_m.any():
        kl = F.kl_div(F.log_softmax(l_new[anc_m], dim=-1), p_old[anc_m], reduction="none").sum(-1)
        loss_dec_kl = (kl * w[anc_m]).sum() / w[anc_m].sum().clamp_min(1.0)

    loss_tok_kl = torch.zeros((), device=dev, dtype=torch.float32)
    if rec["tok_anchor_pos"]:
        apos = torch.tensor(rec["tok_anchor_pos"], dtype=torch.long, device=dev)
        aids = torch.tensor(rec["tok_anchor_ids"], dtype=torch.long, device=dev)  # [M, K]
        alogp_old = torch.tensor(rec["tok_anchor_logp"], dtype=torch.float32, device=dev)
        aw = torch.tensor(rec["tok_anchor_w"], dtype=torch.float32, device=dev)
        alogits_new = host.project_selected_vocab(normed[apos], aids)  # [M, K]
        tkl = F.kl_div(F.log_softmax(alogits_new, dim=-1), alogp_old.exp(), reduction="none").sum(-1)
        loss_tok_kl = (tkl * aw).sum() / aw.sum().clamp_min(1.0)

    total = loss_err + lambda_dec_kl * loss_dec_kl + lambda_tok_kl * loss_tok_kl
    return total, {
        "err": float(loss_err.detach().item()),
        "dec_kl": float(loss_dec_kl.detach().item()),
        "tok_kl": float(loss_tok_kl.detach().item()),
    }


@torch.no_grad()
def _eval_lm_on_cached_rollouts(
    host: ClosedLoopDuplexHost,
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    logits_by_ep: Dict[str, torch.Tensor] = {}
    for rec in records:
        ep_emb = rec["ep_embeds"].unsqueeze(0).to(device=host.device, dtype=host.dtype)
        pos_ids = torch.arange(ep_emb.shape[1], device=host.device, dtype=torch.long).unsqueeze(0)
        out = host.lm(inputs_embeds=ep_emb, position_ids=pos_ids, use_cache=False).last_hidden_state[0]
        dec_pos = torch.tensor(rec["dec_positions"], dtype=torch.long, device=host.device)
        logits_by_ep[rec["episode_id"]] = host.project_3way_logits(out[dec_pos]).cpu()
    return score_onpolicy_cache_predictions(records, logits_by_ep)


# ----------------------------------------------------------------------
# Arm D1: Deletion Tuning (arXiv:2611.10866) Strict Binary {0, 1} Deletion Mask
# ----------------------------------------------------------------------


class DeletionMaskedLinear(nn.Module):
    """Frozen linear layer with Straight-Through Estimator (STE) binary `{0, 1}` deletion mask
    (`arXiv:2611.10866`): forward uses exact binary `(mask_logits > 0)`, backward flows through
    annealed sigmoid `sigmoid(mask_logits / tau)` so sensitive outlier weights self-correct immediately."""

    def __init__(self, base: nn.Linear, init_logit: float = 2.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.mask_logits = nn.Parameter(
            torch.full(base.weight.shape, float(init_logit), dtype=torch.float32, device=base.weight.device)
        )
        self.tau: float = 1.0
        self.init_logit: float = float(init_logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.sigmoid(self.mask_logits / self.tau)
        m_hard = (self.mask_logits > 0.0).to(s.dtype)
        mask = (m_hard - s.detach() + s).to(self.base.weight.dtype)
        return F.linear(x, self.base.weight * mask, self.base.bias)


def _d1_target_paths(host: ClosedLoopDuplexHost) -> List[Tuple[int, str]]:
    """Operator projections (`ShortConv`/`SelfAttn`) across all 24 layers + upper-12 `feed_forward.w1`."""
    targets: List[Tuple[int, str]] = []
    for l_idx, ltype in enumerate(host.lm.config.layer_types):
        if ltype == "conv":
            targets.append((l_idx, "conv.in_proj"))
            targets.append((l_idx, "conv.out_proj"))
        else:
            for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
                targets.append((l_idx, p))
        if l_idx >= 12:
            targets.append((l_idx, "feed_forward.w1"))
    return targets


def train_arm_d1_deletion_mask(
    host: ClosedLoopDuplexHost,
    train_recs: Sequence[Dict[str, Any]],
    val_recs: Sequence[Dict[str, Any]],
    *,
    epochs: int = 4,
    grad_accum: int = 2,
    lr: float = 0.15,
    lambda_del: float = 0.05,
    lambda_dec_kl: float = 2.0,
    lambda_tok_kl: float = 1.5,
    init_logit: float = 2.0,
    seed: int = 20261223,
    prev_zero_indices: Optional[Dict[str, torch.Tensor]] = None,
    max_deletion_ratio: Optional[float] = None,
    cand_ratios: Optional[Sequence[float]] = None,
    min_spoken_anchor_keep: float = 0.0,
    min_anchor_keep: float = 0.0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Train Deletion Tuning soft mask (STE), sweep strict `{0, 1}` hardening sparsities on `val`,
    and return `{param_key: int32_zero_indices_cpu}` + stats.

    When `prev_zero_indices` is supplied (DAgger Round 2), previously deleted weights initialize at
    `-3.0` (so step 0 forward IS exact hardened M_1 under STE) and surviving weights at `+init_logit`.
    """
    t0 = time.perf_counter()
    _seed_all(seed, host.device)
    host.clear_eval_hooks()

    targets = _d1_target_paths(host)
    wrapped: Dict[str, Tuple[Any, str, DeletionMaskedLinear]] = {}
    total_candidate_weights = 0
    for l_idx, sub in targets:
        owner, attr, mod = _get_subattr(host.layers[l_idx], sub)
        assert isinstance(mod, nn.Linear)
        dm = DeletionMaskedLinear(mod, init_logit=init_logit)
        key = f"layers.{l_idx}.{sub}"
        if prev_zero_indices is not None and key in prev_zero_indices:
            z_prev = prev_zero_indices[key].to(device=dm.mask_logits.device, dtype=torch.long)
            with torch.no_grad():
                dm.mask_logits.data.view(-1)[z_prev] = -3.0
        setattr(owner, attr, dm)
        wrapped[key] = (owner, attr, dm)
        total_candidate_weights += int(mod.weight.numel())

    # Focus training on episodes with >= 1 closed-loop error (plus balanced subset of clean anchors)
    err_eps = [r for r in train_recs if any(r["dec_is_error"])]
    clean_eps = [r for r in train_recs if not any(r["dec_is_error"])]
    train_pool = err_eps + clean_eps[: max(6, len(err_eps) // 3)]
    if not train_pool:
        train_pool = list(train_recs)

    mask_params = [dm.mask_logits for _, _, dm in wrapped.values()]
    opt = torch.optim.Adam(mask_params, lr=lr)
    total_steps = max(1, epochs * len(train_pool))
    step_i = 0

    print(
        f"[Arm D1] Training deletion masks across {len(wrapped)} matrices ({total_candidate_weights/1e6:.1f}M candidate weights) "
        f"on {len(train_pool)} episodes x {epochs} epochs (dec_kl={lambda_dec_kl}, tok_kl={lambda_tok_kl}, lr={lr})...",
        flush=True,
    )

    try:
        opt.zero_grad()
        for ep_num in range(epochs):
            perm = np.random.default_rng(seed + ep_num).permutation(len(train_pool))
            ep_losses: List[float] = []
            for idx_in_ep, r_idx in enumerate(perm):
                step_i += 1
                frac = step_i / float(total_steps)
                tau = 1.0 * (0.25 ** frac)
                for _, _, dm in wrapped.values():
                    dm.tau = tau

                loss, _ = _episode_onpolicy_loss(
                    host,
                    train_pool[int(r_idx)],
                    lambda_dec_kl=lambda_dec_kl,
                    lambda_tok_kl=lambda_tok_kl,
                )
                if lambda_del > 0.0:
                    del_frac = sum(
                        (1.0 - torch.sigmoid(dm.mask_logits / tau)).mean() for _, _, dm in wrapped.values()
                    ) / float(len(wrapped))
                    loss = loss + lambda_del * del_frac

                (loss / float(grad_accum)).backward()
                ep_losses.append(float(loss.detach().item()))
                if (idx_in_ep + 1) % grad_accum == 0 or (idx_in_ep + 1) == len(perm):
                    torch.nn.utils.clip_grad_norm_(mask_params, 2.0)
                    opt.step()
                    opt.zero_grad()
            print(
                f"[Arm D1] epoch {ep_num + 1}/{epochs} | mean_loss={float(np.mean(ep_losses)):.4f} | tau={tau:.3f}",
                flush=True,
            )

        scores_cpu: Dict[str, torch.Tensor] = {}
        min_logit = float("inf")
        n_neg_natural = 0
        for key, (_, _, dm) in wrapped.items():
            ml = dm.mask_logits.detach().to(device="cpu", dtype=torch.float32)
            scores_cpu[key] = ml
            min_logit = min(min_logit, float(ml.min().item()))
            n_neg_natural += int((ml < 0.0).sum().item())
    finally:
        for owner, attr, dm in wrapped.values():
            setattr(owner, attr, dm.base)
        del wrapped, opt, mask_params
        _clear_cache(host.device)

    rng_q = np.random.default_rng(seed)
    samples: List[np.ndarray] = []
    for ml in scores_cpu.values():
        flat = ml.view(-1).numpy()
        k_s = min(len(flat), max(100_000, len(flat) // 25))
        idx = rng_q.choice(len(flat), size=k_s, replace=False)
        samples.append(flat[idx])
    sample_all = np.concatenate(samples, axis=0)

    ratios_to_try = (
        list(cand_ratios)
        if cand_ratios is not None
        else [0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02]
    )
    cand_specs: List[Tuple[str, float]] = []
    if max_deletion_ratio is None or (n_neg_natural / float(total_candidate_weights)) <= max_deletion_ratio:
        cand_specs.append(("natural_ste_le0", 0.0))
    for ratio in ratios_to_try:
        if max_deletion_ratio is not None and ratio > max_deletion_ratio + 1e-9:
            continue
        cand_specs.append((f"ratio_{ratio*100:.3f}pct", float(np.quantile(sample_all, ratio))))

    base_val = _eval_lm_on_cached_rollouts(host, val_recs)
    best_val = base_val
    best_label = "zero_deleted"
    best_thresh = -1e9
    best_safe_pos_val: Optional[Dict[str, Any]] = None
    best_safe_pos_label = ""
    best_safe_pos_thresh = -1e9
    sweep_log: List[Dict[str, Any]] = [
        {"label": "zero_deleted", "actual_ratio": 0.0, "deleted_weights": 0, "val": base_val}
    ]

    for label, thresh in cand_specs:
        backups: Dict[str, Tuple[nn.Linear, torch.Tensor, torch.Tensor]] = {}
        deleted_cnt = 0
        with torch.no_grad():
            for l_idx, sub in targets:
                key = f"layers.{l_idx}.{sub}"
                _, _, mod = _get_subattr(host.layers[l_idx], sub)
                z_idx = torch.nonzero(scores_cpu[key].view(-1) <= thresh, as_tuple=False).view(-1)
                if z_idx.numel() > 0:
                    w_flat = mod.weight.data.view(-1)
                    z_dev = z_idx.to(device=w_flat.device)
                    backups[key] = (mod, z_dev, w_flat[z_dev].detach().clone())
                    w_flat[z_dev] = 0.0
                    deleted_cnt += int(z_idx.numel())

        if deleted_cnt == 0:
            sweep_log.append(
                {
                    "label": label,
                    "actual_ratio": 0.0,
                    "deleted_weights": 0,
                    "threshold_logit": round(thresh, 5),
                    "val": base_val,
                }
            )
            continue

        actual_r = deleted_cnt / float(total_candidate_weights)
        val_m = _eval_lm_on_cached_rollouts(host, val_recs)
        spk_anc = float(val_m.get("acc_by_tag", {}).get("spoken_anchor", 1.0))
        anc_keep = float(val_m.get("anchor_keep_rate", 1.0))
        ratio_ok = (max_deletion_ratio is None) or (actual_r <= max_deletion_ratio * 1.05)
        guard_ok = ratio_ok and (spk_anc >= min_spoken_anchor_keep) and (anc_keep >= min_anchor_keep)

        sweep_log.append(
            {
                "label": label,
                "actual_ratio": round(actual_r, 6),
                "deleted_weights": deleted_cnt,
                "threshold_logit": round(thresh, 5),
                "guard_ok": guard_ok,
                "val": val_m,
            }
        )
        print(
            f"[Arm D1 harden] {label} actual={actual_r*100:.4f}% ({deleted_cnt:,} weights) "
            f"| err_fix={val_m['error_fix_rate']:.4f} anc_keep={anc_keep:.4f} spk_anc={spk_anc:.4f} "
            f"score={val_m['selection_score']:.4f} guard={'OK' if guard_ok else 'BLOCK'}",
            flush=True,
        )

        with torch.no_grad():
            for mod, z_dev, old_vals in backups.values():
                mod.weight.data.view(-1)[z_dev] = old_vals
        backups.clear()

        if guard_ok and val_m["selection_score"] > best_val["selection_score"] + 1e-4:
            best_val = val_m
            best_label = label
            best_thresh = thresh
        if guard_ok and (
            best_safe_pos_val is None or val_m["selection_score"] > best_safe_pos_val["selection_score"] + 1e-6
        ):
            best_safe_pos_val = val_m
            best_safe_pos_label = label
            best_safe_pos_thresh = thresh

    # If a positive deletion beats base, use it; otherwise pick the highest-scoring non-empty mask for empirical test!
    if best_label != "zero_deleted":
        selected_label, selected_thresh, selected_val = best_label, best_thresh, best_val
    elif best_safe_pos_val is not None:
        selected_label, selected_thresh, selected_val = best_safe_pos_label, best_safe_pos_thresh, best_safe_pos_val
    else:
        selected_label, selected_thresh, selected_val = "zero_deleted", -1e9, base_val

    zero_indices: Dict[str, torch.Tensor] = {}
    total_deleted = 0
    raw_bitmap_bytes = 0
    zlib_bitmap_bytes = 0
    for key, ml in scores_cpu.items():
        mask_u8 = (ml.view(-1) <= selected_thresh).to(torch.uint8)
        z_idx = torch.nonzero(mask_u8, as_tuple=False).view(-1).to(torch.int32)
        if z_idx.numel() > 0:
            zero_indices[key] = z_idx
            total_deleted += int(z_idx.numel())
        packed = np.packbits(mask_u8.numpy())
        raw_bitmap_bytes += int(packed.nbytes)
        zlib_bitmap_bytes += len(zlib.compress(packed.tobytes(), level=6))

    return zero_indices, {
        "total_candidate_weights": total_candidate_weights,
        "natural_neg_logits_count": n_neg_natural,
        "min_mask_logit": round(min_logit, 4),
        "best_val_label": best_label,
        "selected_label_for_eval": selected_label,
        "actual_deleted_weights": total_deleted,
        "actual_deletion_rate_pct": round(100.0 * total_deleted / float(total_candidate_weights), 5),
        "raw_1bit_bitmap_mb": round(raw_bitmap_bytes / (1024 * 1024), 2),
        "zlib_compressed_bitmap_mb": round(zlib_bitmap_bytes / (1024 * 1024), 2),
        "sparse_int32_indices_mb": round((total_deleted * 4) / (1024 * 1024), 2),
        "val_onpolicy_metrics": selected_val,
        "hardening_sweep": sweep_log,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


@contextmanager
def apply_d1_binary_mask(host: ClosedLoopDuplexHost, zero_indices: Dict[str, torch.Tensor]):
    """Strictly zero out the selected weights in-place (`W_0[mask==0] = 0.0`) and restore exactly on exit."""
    backups: List[Tuple[nn.Linear, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for key, z_cpu in zero_indices.items():
            # key = "layers.{l}.{sub}"
            parts = key.split(".", 2)
            l_idx = int(parts[1])
            sub = parts[2]
            _, _, mod = _get_subattr(host.layers[l_idx], sub)
            w_flat = mod.weight.data.view(-1)
            z_dev = z_cpu.to(device=w_flat.device, dtype=torch.long)
            backups.append((mod, z_dev, w_flat[z_dev].detach().clone()))
            w_flat[z_dev] = 0.0
    try:
        yield
    finally:
        with torch.no_grad():
            for mod, z_dev, old_vals in backups:
                mod.weight.data.view(-1)[z_dev] = old_vals


# ----------------------------------------------------------------------
# Arm D2: Operator-Only Rank-4 Mergeable LoRA (`ShortConv` / `SelfAttn`)
# ----------------------------------------------------------------------


class OpLoRALinear(nn.Module):
    """Mergeable rank-r LoRA wrapper for operator projections."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        out_f, in_f = base.weight.shape
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((rank, in_f), dtype=torch.float32, device=dev))
        self.lora_b = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.to(torch.float32), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)


def _d2_target_paths(host: ClosedLoopDuplexHost) -> List[Tuple[int, str]]:
    """Strictly operator projections (`ShortConv` / `SelfAttn`); MLP & DepthDecoder 100% frozen."""
    targets: List[Tuple[int, str]] = []
    for l_idx, ltype in enumerate(host.lm.config.layer_types):
        if ltype == "conv":
            targets.append((l_idx, "conv.in_proj"))
            targets.append((l_idx, "conv.out_proj"))
        else:
            for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
                targets.append((l_idx, p))
    return targets


def train_arm_d2_op_lora(
    host: ClosedLoopDuplexHost,
    train_recs: Sequence[Dict[str, Any]],
    val_recs: Sequence[Dict[str, Any]],
    *,
    rank: int = 4,
    alpha: float = 8.0,
    epochs: int = 4,
    grad_accum: int = 2,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    seed: int = 20261223,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor, float]], Dict[str, Any]]:
    t0 = time.perf_counter()
    _seed_all(seed, host.device)
    host.clear_eval_hooks()

    targets = _d2_target_paths(host)
    wrapped: Dict[str, Tuple[Any, str, OpLoRALinear]] = {}
    n_params = 0
    for l_idx, sub in targets:
        owner, attr, mod = _get_subattr(host.layers[l_idx], sub)
        assert isinstance(mod, nn.Linear)
        wl = OpLoRALinear(mod, rank=rank, alpha=alpha)
        setattr(owner, attr, wl)
        key = f"layers.{l_idx}.{sub}"
        wrapped[key] = (owner, attr, wl)
        n_params += wl.lora_a.numel() + wl.lora_b.numel()

    err_eps = [r for r in train_recs if any(r["dec_is_error"])]
    clean_eps = [r for r in train_recs if not any(r["dec_is_error"])]
    train_pool = err_eps + clean_eps[: max(4, len(err_eps) // 4)]
    if not train_pool:
        train_pool = list(train_recs)

    lora_params = [p for _, _, wl in wrapped.values() for p in (wl.lora_a, wl.lora_b)]
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=weight_decay)

    base_val = _eval_lm_on_cached_rollouts(host, val_recs)
    best_val = base_val
    best_epoch = 0
    best_sd: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {
        k: (wl.lora_a.detach().cpu().clone(), wl.lora_b.detach().cpu().clone(), wl.scale)
        for k, (_, _, wl) in wrapped.items()
    }
    epoch_logs: List[Dict[str, Any]] = [{"epoch": 0, "val": base_val}]

    print(
        f"[Arm D2] Training operator-only rank-{rank} LoRA ({n_params:,} params, {len(wrapped)} projections) "
        f"on {len(train_pool)} episodes x {epochs} epochs...",
        flush=True,
    )

    try:
        opt.zero_grad()
        for ep_num in range(1, epochs + 1):
            perm = np.random.default_rng(seed + ep_num).permutation(len(train_pool))
            ep_losses: List[float] = []
            for idx_in_ep, r_idx in enumerate(perm):
                loss, _ = _episode_onpolicy_loss(host, train_pool[int(r_idx)])
                (loss / float(grad_accum)).backward()
                ep_losses.append(float(loss.detach().item()))
                if (idx_in_ep + 1) % grad_accum == 0 or (idx_in_ep + 1) == len(perm):
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                    opt.zero_grad()

            val_m = _eval_lm_on_cached_rollouts(host, val_recs)
            epoch_logs.append(
                {"epoch": ep_num, "mean_train_loss": round(float(np.mean(ep_losses)), 4), "val": val_m}
            )
            print(
                f"[Arm D2] epoch {ep_num}/{epochs} | loss={float(np.mean(ep_losses)):.4f} "
                f"| val err_fix={val_m['error_fix_rate']:.4f} anc_keep={val_m['anchor_keep_rate']:.4f} score={val_m['selection_score']:.4f}",
                flush=True,
            )
            if val_m["selection_score"] > best_val["selection_score"] + 1e-4:
                best_val = val_m
                best_epoch = ep_num
                best_sd = {
                    k: (wl.lora_a.detach().cpu().clone(), wl.lora_b.detach().cpu().clone(), wl.scale)
                    for k, (_, _, wl) in wrapped.items()
                }
    finally:
        for owner, attr, wl in wrapped.values():
            setattr(owner, attr, wl.base)
        del wrapped, opt, lora_params
        _clear_cache(host.device)

    return best_sd, {
        "rank": rank,
        "alpha": alpha,
        "n_params": n_params,
        "fp16_bytes": n_params * 2,
        "best_epoch": best_epoch,
        "val_onpolicy_metrics": best_val,
        "epoch_logs": epoch_logs,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


@contextmanager
def apply_d2_merged_lora(
    host: ClosedLoopDuplexHost, lora_sd: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]
):
    """Merge rank-4 Op-LoRA deltas into `W_0` for zero-overhead Stage 3 eval, then restore exactly."""
    backups: List[Tuple[nn.Linear, torch.Tensor]] = []
    with torch.no_grad():
        for key, (la, lb, scale) in lora_sd.items():
            parts = key.split(".", 2)
            l_idx = int(parts[1])
            sub = parts[2]
            _, _, mod = _get_subattr(host.layers[l_idx], sub)
            w_orig = mod.weight.data.detach().clone()
            backups.append((mod, w_orig))
            delta = (lb.to(device=w_orig.device) @ la.to(device=w_orig.device)) * float(scale)
            mod.weight.data.copy_((w_orig.to(torch.float32) + delta).to(w_orig.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for mod, w_orig in backups:
                mod.weight.data.copy_(w_orig)


# ----------------------------------------------------------------------
# Step 3: Full Closed-Loop eval_zh_duplex.py Evaluation (Stock ASR Clean)
# ----------------------------------------------------------------------


@contextmanager
def _clean_stock_asr(host: ClosedLoopDuplexHost, stock_dir: Path):
    orig_fn = LH.transcribe_pcm_16k_lfm3
    stock_cache: Dict[str, Any] = {}

    def _wrapped_asr(full_omni, processor, pcm_16k, *, device="mps", **kwargs):
        prev = host._paused
        host._paused = True
        try:
            if "bundle" not in stock_cache:
                loop_mod = _import_loop_lfm3()
                stock_cache["bundle"] = loop_mod.load_lfm3_omni_full(
                    str(stock_dir), device=device, dtype=host.dtype
                )
            s_omni, s_proc = stock_cache["bundle"]
            return orig_fn(s_omni, s_proc, pcm_16k, device=device, **kwargs)
        finally:
            host._paused = prev

    LH.transcribe_pcm_16k_lfm3 = _wrapped_asr
    try:
        yield
    finally:
        LH.transcribe_pcm_16k_lfm3 = orig_fn
        stock_cache.clear()
        _clear_cache(host.device)


def run_stage3_arm(
    host: ClosedLoopDuplexHost,
    test_eps: Sequence[Dict[str, Any]],
    *,
    arm_name: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    preds = EZ.run_real_lfm3_predictions(
        test_eps,
        dataset_dir=host.dataset_dir,
        model_dir=str(host.model_dir),
        arm="stock",
        arm_label=arm_name,
        checkpoint_dir=host.model_dir,
        device=host.device,
        dtype_str=host.dtype_str,
        samples_dir=None,
        save_sample_limit=0,
        loaded_bundle=(host.full_omni, host.processor),
    )
    elapsed = time.perf_counter() - t0
    metrics = EZ.evaluate_predictions(
        test_eps,
        preds,
        arm_name=arm_name,
        asr_hook=lambda _ep, pred_ep: str(pred_ep.get("asr_transcript", "")),
    )
    metrics["wall_seconds"] = round(elapsed, 2)
    _clear_cache(host.device)
    return metrics


def _check_guardrails(arm_m: Dict[str, Any], c0_m: Dict[str, Any]) -> Dict[str, Any]:
    del_ok = float(arm_m.get("delegation_trigger_acc", 0.0)) >= 0.75
    cer_delta = float(arm_m.get("text_channel_cer", 1.0)) - float(c0_m.get("text_channel_cer", 1.0))
    cer_ok = cer_delta <= 0.02
    return {
        "delegation_ok": del_ok,
        "text_cer_delta": round(cer_delta, 4),
        "text_cer_ok": cer_ok,
        "zero_side_effect_pass": bool(del_ok and cer_ok),
    }


def _render_summary_md(report: Dict[str, Any]) -> str:
    s1_tr = report["step1_rollouts"]["train"]
    s1_va = report["step1_rollouts"]["val"]
    lines: List[str] = [
        "# Phase 2 闭环 On-Policy 决策口演进对照实测报告（D3 / D1 / D2 vs C0 / C1）",
        "",
        f"- **底座 $M_0$**：`{report['config']['model_dir']}`（`T=1`, `v6_onset_only`，`DepthDecoder` 全程冻结）",
        f"- **数据规模**：闭环采集 train={s1_tr['n_episodes']} eps（{s1_tr['total_chunks']} chunks）、val={s1_va['n_episodes']} eps（{s1_va['total_chunks']} chunks）；闭环终审 test={report['config']['n_test']} eps",
        f"- **总耗时**：{report['elapsed_seconds']:.1f} s",
        f"- **胜出臂**：**`{report['winner']['arm']}`**（{report['winner']['reason']}）",
        "",
        "## Step 1：真实闭环 On-Policy 失败统计（对比阶段一 Teacher-Forced 仅 5 错）",
        "",
        f"- **Train 闭环失败数**：**{s1_tr['total_errors']} / {s1_tr['total_chunks']}**（{s1_tr['error_rate']*100:.2f}%），分布：`{s1_tr['tag_counts']}`",
        f"- **Val 闭环失败数**：**{s1_va['total_errors']} / {s1_va['total_chunks']}**（{s1_va['error_rate']*100:.2f}%），分布：`{s1_va['tag_counts']}`",
        "",
        "## Step 2：三臂规模与 Val On-Policy 验证指标",
        "",
        "| 臂 | 额外参数 / 体积 | Val 错误修复率 | Val 锚点保持率 | Val 锚点 KL | Selection Score |",
        "|---|---|---:|---:|---:|---:|",
    ]
    d3_i = report["step2_arms"]["D3_cond_head"]
    d1_i = report["step2_arms"]["D1_deletion_mask"]
    d2_i = report["step2_arms"]["D2_op_lora"]
    for name, size_str, vm in [
        ("D3_cond_head", f"{d3_i['n_params']:,} params ({d3_i['fp16_bytes']/1024:.1f} KB fp16)", d3_i["val_onpolicy_metrics"]),
        ("D1_deletion_mask", f"0 新浮点 · 删 {d1_i['actual_deletion_rate_pct']}% ({d1_i['actual_deleted_weights']:,} 权重, zlib 位图 {d1_i['zlib_compressed_bitmap_mb']} MB)", d1_i["val_onpolicy_metrics"]),
        ("D2_op_lora", f"{d2_i['n_params']:,} params ({d2_i['fp16_bytes']/(1024*1024):.2f} MB fp16, rank={d2_i['rank']}, 可合并零开销)", d2_i["val_onpolicy_metrics"]),
    ]:
        lines.append(
            f"| `{name}` | {size_str} | {vm['error_fix_rate']} ({vm['errors_fixed']}/{vm['errors_total']}) "
            f"| {vm['anchor_keep_rate']} | {vm['anchor_mean_kl']} | {vm['selection_score']} |"
        )

    lines.extend(
        [
            "",
            "## Step 3：完整闭环 `eval_zh_duplex.py` 终极同台验收（`test.jsonl` 20 eps，含 `DepthDecoder` + `LiquidCodec` + Stock ASR）",
            "",
            "| 臂 | `sil_f1` | `false_spk` | `barge` (均/p95ms) | `bc_f1` | `eos` (`utt_end`) | `deleg` | `p/f_inc` | `comp` | `text_cer` | `spk_txt_cer` | `lat_p95` | 零副作用护栏 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for arm_name in ("C0_base", "C1_logit_bias", "D3_cond_head", "D1_deletion_mask", "D2_op_lora"):
        m = report["step3_closed_loop_test"].get(arm_name)
        if not m:
            continue
        g = report["step3_guardrails"].get(arm_name, {})
        guard_str = "PASS" if g.get("zero_side_effect_pass") else f"FAIL (del={m.get('delegation_trigger_acc')}, Δcer={g.get('text_cer_delta')})"
        lines.append(
            f"| `{arm_name}` | {m.get('silence_f1')} | {m.get('false_speak_rate')} "
            f"| {m.get('barge_in_yield_chunks_mean')} / {m.get('barge_in_yield_ms_p95')} "
            f"| {m.get('backchannel_f1')} | {m.get('eos_rate')} ({m.get('utterance_end_eos_rate')}) "
            f"| {m.get('delegation_trigger_acc')} | {m.get('partial_final_incorporation_rate')} "
            f"| {m.get('compaction_resume_acc')} | {m.get('text_channel_cer')} "
            f"| {m.get('speech_vs_text_align_cer')} | {m.get('chunk_latency_ms_p95')} | {guard_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def compute_deletion_breakdown(
    host: ClosedLoopDuplexHost,
    zero_indices: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Compute per-layer and per-module-type deletion counts, ratios, and shares for interpretability."""
    targets = _d1_target_paths(host)
    by_layer: Dict[str, Dict[str, Any]] = {}
    by_module_kind: Dict[str, Dict[str, int]] = {}
    by_family_group: Dict[str, Dict[str, int]] = {
        "ShortConv": {"deleted": 0, "total": 0},
        "SelfAttn": {"deleted": 0, "total": 0},
        "MLP_gate_w1": {"deleted": 0, "total": 0},
    }
    total_del = 0
    total_cand = 0

    for l_idx, sub in targets:
        key = f"layers.{l_idx}.{sub}"
        _, _, mod = _get_subattr(host.layers[l_idx], sub)
        n_tot = int(mod.weight.numel())
        n_del = int(zero_indices[key].numel()) if key in zero_indices else 0
        total_del += n_del
        total_cand += n_tot

        l_key = f"L{l_idx:02d}"
        l_entry = by_layer.setdefault(
            l_key,
            {
                "layer_idx": l_idx,
                "layer_type": str(host.lm.config.layer_types[l_idx]),
                "deleted": 0,
                "total": 0,
                "modules": {},
            },
        )
        l_entry["deleted"] += n_del
        l_entry["total"] += n_tot
        l_entry["modules"][sub] = {
            "deleted": n_del,
            "total": n_tot,
            "pct": round(100.0 * n_del / max(1, n_tot), 5),
        }

        mk = by_module_kind.setdefault(sub, {"deleted": 0, "total": 0})
        mk["deleted"] += n_del
        mk["total"] += n_tot

        grp = "ShortConv" if sub.startswith("conv.") else ("SelfAttn" if sub.startswith("self_attn.") else "MLP_gate_w1")
        by_family_group[grp]["deleted"] += n_del
        by_family_group[grp]["total"] += n_tot

    for l_entry in by_layer.values():
        l_entry["pct"] = round(100.0 * l_entry["deleted"] / max(1, l_entry["total"]), 5)
        l_entry["share_of_deleted_pct"] = round(100.0 * l_entry["deleted"] / max(1, total_del), 2)

    module_summary = {
        sub: {
            "deleted": v["deleted"],
            "total": v["total"],
            "pct": round(100.0 * v["deleted"] / max(1, v["total"]), 5),
            "share_of_deleted_pct": round(100.0 * v["deleted"] / max(1, total_del), 2),
        }
        for sub, v in sorted(by_module_kind.items())
    }
    group_summary = {
        grp: {
            "deleted": v["deleted"],
            "total": v["total"],
            "pct": round(100.0 * v["deleted"] / max(1, v["total"]), 5),
            "share_of_deleted_pct": round(100.0 * v["deleted"] / max(1, total_del), 2),
        }
        for grp, v in by_family_group.items()
    }
    return {
        "total_deleted": total_del,
        "total_candidate": total_cand,
        "overall_deletion_pct": round(100.0 * total_del / max(1, total_cand), 5),
        "by_group": group_summary,
        "by_module_kind": module_summary,
        "by_layer": by_layer,
    }


def save_d1_deletion_artifacts(
    host: ClosedLoopDuplexHost,
    zero_indices: Dict[str, torch.Tensor],
    out_dir: Path,
    *,
    prefix: str = "d1_best",
) -> Dict[str, Any]:
    """Save compact `.npz` sparse zero indices, `.zlib` 1-bit bitmap, and per-layer breakdown JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = _d1_target_paths(host)

    npz_dict: Dict[str, np.ndarray] = {}
    bitmap_chunks: List[bytes] = []
    manifest_order: List[Dict[str, Any]] = []
    for l_idx, sub in targets:
        key = f"layers.{l_idx}.{sub}"
        _, _, mod = _get_subattr(host.layers[l_idx], sub)
        n_tot = int(mod.weight.numel())
        z_arr = (
            zero_indices[key].detach().cpu().numpy().astype(np.int32)
            if key in zero_indices
            else np.empty((0,), dtype=np.int32)
        )
        if len(z_arr) > 0:
            npz_dict[key] = z_arr
        bits = np.zeros(n_tot, dtype=np.uint8)
        if len(z_arr) > 0:
            bits[z_arr] = 1
        packed = np.packbits(bits).tobytes()
        bitmap_chunks.append(packed)
        manifest_order.append({"key": key, "shape": list(mod.weight.shape), "numel": n_tot, "packed_bytes": len(packed)})

    npz_path = out_dir / f"{prefix}_deletion_mask.npz"
    np.savez_compressed(npz_path, **npz_dict)

    zlib_path = out_dir / f"{prefix}_deletion_bitmap.zlib"
    raw_bytes = b"".join(bitmap_chunks)
    comp_bytes = zlib.compress(raw_bytes, level=6)
    zlib_path.write_bytes(comp_bytes)

    breakdown = compute_deletion_breakdown(host, zero_indices)
    breakdown["bitmap_manifest"] = manifest_order
    breakdown_path = out_dir / f"{prefix}_deletion_breakdown.json"
    breakdown_path.write_text(json.dumps(breakdown, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "npz_path": str(npz_path),
        "npz_kb": round(npz_path.stat().st_size / 1024.0, 1),
        "zlib_bitmap_path": str(zlib_path),
        "zlib_bitmap_kb": round(zlib_path.stat().st_size / 1024.0, 1),
        "breakdown_path": str(breakdown_path),
        "breakdown": breakdown,
    }


def apply_d1_npz_to_safetensors(
    src_model_dir: Path,
    npz_path: Path,
    dst_model_dir: Path,
) -> Dict[str, Any]:
    """One-click helper to materialize a standard zeroed `model.safetensors` for Rust/Metal `crates/lfm3-duplex`
    from a compact `.npz` deletion mask (not run automatically during probes to save 6.93 GB disk)."""
    from safetensors.torch import load_file, save_file

    dst_model_dir.mkdir(parents=True, exist_ok=True)
    sd = load_file(str(src_model_dir / "model.safetensors"))
    mask_data = np.load(npz_path)
    total_zeroed = 0
    for key in mask_data.files:
        # Map `layers.{l}.{sub}` -> `model.language_model.layers.{l}.{sub}.weight`
        st_key = f"model.language_model.{key}.weight"
        if st_key not in sd:
            st_key = f"language_model.{key}.weight"
        z_idx = torch.from_numpy(mask_data[key].astype(np.int64))
        w = sd[st_key].clone()
        w.view(-1)[z_idx] = 0.0
        sd[st_key] = w
        total_zeroed += int(z_idx.numel())
    out_st = dst_model_dir / "model.safetensors"
    save_file(sd, str(out_st))
    return {"out_safetensors": str(out_st), "total_zeroed": total_zeroed}


def _render_d1_dagger_summary_md(report: Dict[str, Any]) -> str:
    r1_tr = report["rounds"]["round1"]["rollouts_train"]
    r1_va = report["rounds"]["round1"]["rollouts_val"]
    r2_tr = report["rounds"]["round2"]["rollouts_train"]
    r2_va = report["rounds"]["round2"]["rollouts_val"]
    best = report["best_arm"]
    bd = report["best_deletion_artifacts"]["breakdown"]

    lines: List[str] = [
        "# Phase 2 收口实测：`D1_deletion_mask` 两轮 Iterative On-Policy DAgger（`v6_merged_model`）",
        "",
        f"- **最优臂**：**`{best['arm']}`**（{best['reason']}）",
        f"- **总耗时**：{report['elapsed_seconds']:.1f} s | **严控总删除率上限**：`<= {report['config']['max_deletion_pct']}%`",
        f"- **最优位图产物**：`{report['best_deletion_artifacts']['npz_path']}`（{report['best_deletion_artifacts']['npz_kb']} KB）、`{report['best_deletion_artifacts']['zlib_bitmap_path']}`（{report['best_deletion_artifacts']['zlib_bitmap_kb']} KB），未复制 6.93 GB `model.safetensors`。",
        "",
        "## 1. 两轮闭环 On-Policy 残余错误演变（45 train / 20 val）",
        "",
        f"- **Round 1（`C0_base` 采集）**：train 闭环错 **{r1_tr['total_errors']}/{r1_tr['total_chunks']}**（{r1_tr['error_rate']*100:.2f}%），val 闭环错 **{r1_va['total_errors']}/{r1_va['total_chunks']}**（{r1_va['error_rate']*100:.2f}%）",
        f"  - train tags：`{r1_tr['tag_counts']}`",
        f"- **Round 2（硬化 $M_1$ 重采）**：train 闭环错 **{r2_tr['total_errors']}/{r2_tr['total_chunks']}**（{r2_tr['error_rate']*100:.2f}%），val 闭环错 **{r2_va['total_errors']}/{r2_va['total_chunks']}**（{r2_va['error_rate']*100:.2f}%）",
        f"  - train tags：`{r2_tr['tag_counts']}`",
        "",
        "## 2. 全量 20 eps 完整闭环 `eval_zh_duplex.py` 终极对照（含 `DepthDecoder` + `LiquidCodec` + Stock ASR）",
        "",
        "| 臂 | 删除率 / 权重数 | `sil_f1` | `false_spk` | `barge` (均/p95ms) | `bc_f1` | `eos` (`utt_end`) | `deleg` | `p/f_inc` | `comp` | `text_cer` (`Δ`) | `spk_txt_cer` | `lat_p95` | 护栏 (`Δcer<=0.015`, `del>=0.75`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    c0_cer = float(report["closed_loop_test"]["C0_base"].get("text_channel_cer", 0.0))
    meta_del = {
        "C0_base": "0%",
        "C1_logit_bias": "3 scalars",
        "D1_phase2": "0.0253% (132,233)",
        "D1_r1": f"{report['rounds']['round1']['d1_info']['actual_deletion_rate_pct']}% ({report['rounds']['round1']['d1_info']['actual_deleted_weights']:,})",
        "D1_r2": f"{report['rounds']['round2']['d1_info']['actual_deletion_rate_pct']}% ({report['rounds']['round2']['d1_info']['actual_deleted_weights']:,})",
    }
    for arm in ("C0_base", "C1_logit_bias", "D1_phase2", "D1_r1", "D1_r2"):
        m = report["closed_loop_test"].get(arm)
        if not m:
            continue
        g = report["guardrails"].get(arm, {})
        d_cer = float(m.get("text_channel_cer", 0.0)) - c0_cer
        g_str = "PASS" if g.get("strict_guardrail_pass") else f"FAIL (del={m.get('delegation_trigger_acc')}, Δcer={d_cer:+.4f})"
        lines.append(
            f"| `{arm}` | {meta_del.get(arm, '—')} | {m.get('silence_f1')} | {m.get('false_speak_rate')} "
            f"| {m.get('barge_in_yield_chunks_mean')} / {m.get('barge_in_yield_ms_p95')} "
            f"| {m.get('backchannel_f1')} | {m.get('eos_rate')} ({m.get('utterance_end_eos_rate')}) "
            f"| {m.get('delegation_trigger_acc')} | {m.get('partial_final_incorporation_rate')} "
            f"| {m.get('compaction_resume_acc')} | {m.get('text_channel_cer')} ({d_cer:+.4f}) "
            f"| {m.get('speech_vs_text_align_cer')} | {m.get('chunk_latency_ms_p95')} | {g_str} |"
        )

    lines.extend(["", f"## 3. 最优 `D1`（`{best['arm']}`）层级与模块删除分布可解释性（总删 {bd['total_deleted']:,} / {bd['total_candidate']:,} = {bd['overall_deletion_pct']}%）", ""])
    lines.append("### 按模块大类")
    lines.append("| 模块类 | 删除权重数 | 候选总数 | 删除率 (%) | 占总删除份额 (%) |")
    lines.append("|---|---:|---:|---:|---:|")
    for grp, v in bd["by_group"].items():
        lines.append(f"| `{grp}` | {v['deleted']:,} | {v['total']:,} | {v['pct']}% | {v['share_of_deleted_pct']}% |")

    lines.extend(["", "### 按细分投影"])
    lines.append("| 投影名 | 删除权重数 | 候选总数 | 删除率 (%) | 占总删除份额 (%) |")
    lines.append("|---|---:|---:|---:|---:|")
    for sub, v in bd["by_module_kind"].items():
        lines.append(f"| `{sub}` | {v['deleted']:,} | {v['total']:,} | {v['pct']}% | {v['share_of_deleted_pct']}% |")

    lines.extend(["", "### 按层分布（L00–L23）"])
    lines.append("| 层 | 类型 | 删除权重数 | 删除率 (%) | 占总删除份额 (%) |")
    lines.append("|---|---|---:|---:|---:|")
    for l_key, v in sorted(bd["by_layer"].items()):
        lines.append(f"| `{l_key}` | `{v['layer_type']}` | {v['deleted']:,} | {v['pct']}% | {v['share_of_deleted_pct']}% |")
    lines.append("")
    return "\n".join(lines)


def run_d1_dagger_mode(args: argparse.Namespace) -> int:
    """Two-round Iterative On-Policy DAgger for `D1_deletion_mask` with strong `tok_anchor` KL
    and immediate post-punct EOS tightening, capped at `<= 0.08%` cumulative deletion."""
    t_all = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[D1-DAgger] Loading {args.model_dir} on {args.device} ({args.dtype}) | "
        f"train={args.max_train_episodes} val={args.max_val_episodes} test={args.max_test_episodes} | "
        f"tok_kl={args.d1_tok_kl} dec_kl={args.d1_dec_kl} max_del={args.max_deletion_pct}%",
        flush=True,
    )
    host = ClosedLoopDuplexHost(args.model_dir, args.dataset_dir, device=args.device, dtype_str=args.dtype)
    train_eps = load_split_episodes(args.dataset_dir, "train", max_episodes=args.max_train_episodes)
    val_eps = load_split_episodes(args.dataset_dir, "val", max_episodes=args.max_val_episodes)
    test_eps = load_split_episodes(args.dataset_dir, "test", max_episodes=args.max_test_episodes)

    max_del_ratio = float(args.max_deletion_pct) / 100.0
    fine_ratios = (0.00005, 0.00010, 0.00015, 0.00020, 0.00025, 0.00030, 0.00040, 0.00050, 0.00065, 0.00080)

    # ======================================================================
    # Round 1: C0 Closed-Loop Rollouts (with tight EOS & 64 tok anchors) -> M_1
    # ======================================================================
    r1_cache = args.output_dir / "rollouts_r1_cache.pt"
    if args.reuse_rollout_cache and r1_cache.is_file():
        d_r1 = torch.load(r1_cache, map_location="cpu", weights_only=False)
        r1_tr, r1_va = d_r1["train"], d_r1["val"]
    else:
        print(f"[Round 1] Collecting C0 closed-loop on-policy rollouts (train={len(train_eps)}, val={len(val_eps)})...", flush=True)
        r1_tr = collect_onpolicy_rollouts(host, train_eps, split_name="r1_train", eos_tight=True, max_tok_anchors=64)
        r1_va = collect_onpolicy_rollouts(host, val_eps, split_name="r1_val", eos_tight=True, max_tok_anchors=64)
        torch.save({"train": r1_tr, "val": r1_va}, r1_cache)
    print(f"[Round 1] Train summary: {json.dumps(r1_tr['summary'], ensure_ascii=False)}", flush=True)
    print(f"[Round 1] Val summary:   {json.dumps(r1_va['summary'], ensure_ascii=False)}", flush=True)

    d1_r1_zero, d1_r1_info = train_arm_d1_deletion_mask(
        host,
        r1_tr["episodes"],
        r1_va["episodes"],
        epochs=args.d1_epochs,
        grad_accum=2,
        lr=0.14,
        lambda_del=0.05,
        lambda_dec_kl=args.d1_dec_kl,
        lambda_tok_kl=args.d1_tok_kl,
        init_logit=2.0,
        seed=20261223,
        max_deletion_ratio=max_del_ratio,
        cand_ratios=fine_ratios,
        min_spoken_anchor_keep=0.94,
        min_anchor_keep=0.95,
    )
    print(
        f"[Round 1 M_1] deleted={d1_r1_info['actual_deletion_rate_pct']}% ({d1_r1_info['actual_deleted_weights']:,}) "
        f"| val err_fix={d1_r1_info['val_onpolicy_metrics']['error_fix_rate']:.4f} "
        f"anc_keep={d1_r1_info['val_onpolicy_metrics']['anchor_keep_rate']:.4f}",
        flush=True,
    )

    # ======================================================================
    # Round 2: Re-collect Real Closed-Loop On-Policy Rollouts under Hardened M_1 -> M_2
    # ======================================================================
    r2_cache = args.output_dir / "rollouts_r2_cache.pt"
    if args.reuse_rollout_cache and r2_cache.is_file():
        d_r2 = torch.load(r2_cache, map_location="cpu", weights_only=False)
        r2_tr, r2_va = d_r2["train"], d_r2["val"]
    else:
        print(f"[Round 2] Collecting hardened M_1 closed-loop on-policy rollouts (train={len(train_eps)}, val={len(val_eps)})...", flush=True)
        with apply_d1_binary_mask(host, d1_r1_zero):
            r2_tr = collect_onpolicy_rollouts(host, train_eps, split_name="r2_train", eos_tight=True, max_tok_anchors=64)
            r2_va = collect_onpolicy_rollouts(host, val_eps, split_name="r2_val", eos_tight=True, max_tok_anchors=64)
        torch.save({"train": r2_tr, "val": r2_va}, r2_cache)
    print(f"[Round 2 M_1] Train residual summary: {json.dumps(r2_tr['summary'], ensure_ascii=False)}", flush=True)
    print(f"[Round 2 M_1] Val residual summary:   {json.dumps(r2_va['summary'], ensure_ascii=False)}", flush=True)

    # Merge Round 2 on-policy trajectories with Round 1 anchor trajectories (prevents forgetting!)
    r1_anchor_replay = []
    for rec in r1_tr["episodes"][: max(8, len(r1_tr["episodes"]) // 2)]:
        # Tag copy with unique episode_id so val/scoring never collides
        rc = dict(rec)
        rc["episode_id"] = f"r1rep_{rec['episode_id']}"
        r1_anchor_replay.append(rc)
    combined_train_r2 = list(r2_tr["episodes"]) + r1_anchor_replay

    # Combine Round 1 & Round 2 val rollouts for cumulative hardening validation
    r1_va_tagged = []
    for rec in r1_va["episodes"]:
        rc = dict(rec)
        rc["episode_id"] = f"r1val_{rec['episode_id']}"
        r1_va_tagged.append(rc)
    combined_val_r2 = list(r2_va["episodes"]) + r1_va_tagged

    d1_r2_zero, d1_r2_info = train_arm_d1_deletion_mask(
        host,
        combined_train_r2,
        combined_val_r2,
        epochs=max(1, args.d1_epochs - 1),
        grad_accum=2,
        lr=0.10,
        lambda_del=0.05,
        lambda_dec_kl=args.d1_dec_kl,
        lambda_tok_kl=args.d1_tok_kl,
        init_logit=2.0,
        seed=20261224,
        prev_zero_indices=d1_r1_zero,
        max_deletion_ratio=max_del_ratio,
        cand_ratios=fine_ratios,
        min_spoken_anchor_keep=0.94,
        min_anchor_keep=0.95,
    )
    print(
        f"[Round 2 M_2] deleted={d1_r2_info['actual_deletion_rate_pct']}% ({d1_r2_info['actual_deleted_weights']:,}) "
        f"| val err_fix={d1_r2_info['val_onpolicy_metrics']['error_fix_rate']:.4f} "
        f"anc_keep={d1_r2_info['val_onpolicy_metrics']['anchor_keep_rate']:.4f}",
        flush=True,
    )

    # ======================================================================
    # Final Benchmark: Full Closed-Loop eval_zh_duplex.py on test.jsonl (20 eps)
    # ======================================================================
    print(f"[Final Eval] Running full closed-loop eval_zh_duplex.py on D1_r1 and D1_r2 ({len(test_eps)} eps)...", flush=True)
    closed_loop_test: Dict[str, Any] = {}
    phase2_ref = args.phase2_ref_report
    if phase2_ref is not None and phase2_ref.is_file() and len(test_eps) == 20:
        ref_rep = json.loads(phase2_ref.read_text(encoding="utf-8"))
        for k_src, k_dst in (
            ("C0_base", "C0_base"),
            ("C1_logit_bias", "C1_logit_bias"),
            ("D1_deletion_mask", "D1_phase2"),
        ):
            if k_src in ref_rep.get("step3_closed_loop_test", {}):
                closed_loop_test[k_dst] = ref_rep["step3_closed_loop_test"][k_src]

    with _clean_stock_asr(host, args.stock_model_dir):
        if "C0_base" not in closed_loop_test:
            host.clear_eval_hooks()
            closed_loop_test["C0_base"] = run_stage3_arm(host, test_eps, arm_name="C0_base")
        with apply_d1_binary_mask(host, d1_r1_zero):
            closed_loop_test["D1_r1"] = run_stage3_arm(host, test_eps, arm_name="D1_r1")
        with apply_d1_binary_mask(host, d1_r2_zero):
            closed_loop_test["D1_r2"] = run_stage3_arm(host, test_eps, arm_name="D1_r2")

    c0_m = closed_loop_test["C0_base"]

    def _strict_guard(m: Dict[str, Any]) -> Dict[str, Any]:
        del_ok = float(m.get("delegation_trigger_acc", 0.0)) >= 0.75
        d_cer = float(m.get("text_channel_cer", 1.0)) - float(c0_m.get("text_channel_cer", 1.0))
        cer_ok = d_cer <= 0.015
        sil_ok = float(m.get("silence_f1", 0.0)) >= 0.90
        return {
            "delegation_ok": del_ok,
            "text_cer_delta": round(d_cer, 4),
            "text_cer_ok_015": cer_ok,
            "silence_f1_ok": sil_ok,
            "strict_guardrail_pass": bool(del_ok and cer_ok and sil_ok),
        }

    guardrails = {k: _strict_guard(m) for k, m in closed_loop_test.items()}

    def _dagger_score(m: Dict[str, Any]) -> float:
        barge_s = max(0.0, 1.0 - max(0.0, float(m.get("barge_in_yield_chunks_mean", 2.0)) - 1.0) / 3.0)
        return float(
            0.20 * float(m.get("silence_f1", 0.0))
            + 0.15 * (1.0 - float(m.get("false_speak_rate", 1.0)))
            + 0.10 * barge_s
            + 0.20 * float(m.get("backchannel_f1", 0.0))
            + 0.20 * float(m.get("utterance_end_eos_rate", 0.0))
            + 0.15 * float(m.get("eos_rate", 0.0))
        )

    cands = [("D1_r1", d1_r1_zero, d1_r1_info), ("D1_r2", d1_r2_zero, d1_r2_info)]
    cands.sort(
        key=lambda item: (int(guardrails[item[0]]["strict_guardrail_pass"]), _dagger_score(closed_loop_test[item[0]])),
        reverse=True,
    )
    best_name, best_zero, best_info = cands[0]
    best_m = closed_loop_test[best_name]
    best_g = guardrails[best_name]

    # Save both round sparse masks & full interpretability breakdown of the best arm
    torch.save({"zero_indices": d1_r1_zero, "meta": {k: v for k, v in d1_r1_info.items() if k != "hardening_sweep"}}, args.output_dir / "d1_r1_mask_indices.pt")
    torch.save({"zero_indices": d1_r2_zero, "meta": {k: v for k, v in d1_r2_info.items() if k != "hardening_sweep"}}, args.output_dir / "d1_r2_mask_indices.pt")
    best_artifacts = save_d1_deletion_artifacts(host, best_zero, args.output_dir, prefix="d1_best")

    report = {
        "format": "lfm3-duplex-d1-dagger-v1",
        "config": {
            "mode": "d1_dagger",
            "model_dir": str(args.model_dir),
            "dataset_dir": str(args.dataset_dir),
            "device": host.device,
            "dtype": args.dtype,
            "n_train": len(train_eps),
            "n_val": len(val_eps),
            "n_test": len(test_eps),
            "d1_epochs": args.d1_epochs,
            "d1_dec_kl": args.d1_dec_kl,
            "d1_tok_kl": args.d1_tok_kl,
            "max_deletion_pct": args.max_deletion_pct,
        },
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "best_arm": {
            "arm": best_name,
            "score": round(_dagger_score(best_m), 4),
            "c0_score": round(_dagger_score(c0_m), 4),
            "strict_guardrail_pass": best_g["strict_guardrail_pass"],
            "reason": (
                f"score={_dagger_score(best_m):.4f} vs C0={_dagger_score(c0_m):.4f}, "
                f"del_rate={best_info['actual_deletion_rate_pct']}%, "
                f"guard={'PASS' if best_g['strict_guardrail_pass'] else 'FAIL'} "
                f"(deleg={best_m.get('delegation_trigger_acc')}, Δtext_cer={best_g['text_cer_delta']:+.4f}, "
                f"sil_f1={best_m.get('silence_f1')}, bc_f1={best_m.get('backchannel_f1')}, "
                f"eos={best_m.get('eos_rate')}, utt_end_eos={best_m.get('utterance_end_eos_rate')})"
            ),
        },
        "rounds": {
            "round1": {
                "rollouts_train": r1_tr["summary"],
                "rollouts_val": r1_va["summary"],
                "d1_info": d1_r1_info,
            },
            "round2": {
                "rollouts_train": r2_tr["summary"],
                "rollouts_val": r2_va["summary"],
                "d1_info": d1_r2_info,
            },
        },
        "closed_loop_test": closed_loop_test,
        "guardrails": guardrails,
        "best_deletion_artifacts": {k: v for k, v in best_artifacts.items() if k != "breakdown"},
        "best_deletion_breakdown_summary": {
            "total_deleted": best_artifacts["breakdown"]["total_deleted"],
            "total_candidate": best_artifacts["breakdown"]["total_candidate"],
            "overall_deletion_pct": best_artifacts["breakdown"]["overall_deletion_pct"],
            "by_group": best_artifacts["breakdown"]["by_group"],
            "by_module_kind": best_artifacts["breakdown"]["by_module_kind"],
        },
    }
    # Temporarily attach full breakdown for markdown renderer, then save concise report JSON (full breakdown is in its own JSON)
    report_for_md = dict(report)
    report_for_md["best_deletion_artifacts"] = best_artifacts

    report_path = args.output_dir / "probe_report.json"
    summary_path = args.output_dir / "probe_summary.md"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(_render_d1_dagger_summary_md(report_for_md), encoding="utf-8")

    print(f"[D1-DAgger] Done in {report['elapsed_seconds']:.1f}s | Best={best_name}", flush=True)
    print(f"[D1-DAgger] Report:  {report_path}", flush=True)
    print(f"[D1-DAgger] Summary: {summary_path}", flush=True)
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 2 closed-loop on-policy decision mask probe (D3/D1/D2 + D1-DAgger)")
    p.add_argument("--mode", choices=("phase2", "d1_dagger"), default="phase2")
    p.add_argument("--model-dir", type=Path, default=Path("artifacts/lfm3_duplex/v6_merged_model"))
    p.add_argument("--stock-model-dir", type=Path, default=Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B"))))
    p.add_argument("--dataset-dir", type=Path, default=Path("artifacts/lfm3_duplex/synth_real_v6"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/lfm3_duplex/closedloop_mask_probe_v6"))
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--max-train-episodes", type=int, default=45)
    p.add_argument("--max-val-episodes", type=int, default=20)
    p.add_argument("--max-test-episodes", type=int, default=20)
    p.add_argument("--d1-epochs", type=int, default=4)
    p.add_argument("--d1-dec-kl", type=float, default=3.0)
    p.add_argument("--d1-tok-kl", type=float, default=4.0)
    p.add_argument("--max-deletion-pct", type=float, default=0.08)
    p.add_argument("--d2-epochs", type=int, default=4)
    p.add_argument("--d2-rank", type=int, default=4)
    p.add_argument("--d3-epochs", type=int, default=60)
    p.add_argument("--reuse-rollout-cache", action="store_true")
    p.add_argument("--reuse-stage1-c0c1", type=Path, default=None)
    p.add_argument(
        "--phase2-ref-report",
        type=Path,
        default=Path("artifacts/lfm3_duplex/closedloop_mask_probe_v6/probe_report.json"),
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.mode == "d1_dagger":
        return run_d1_dagger_mode(args)
    t_all = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "rollouts_cache.pt"

    print(
        f"[Phase2] Loading {args.model_dir} on {args.device} ({args.dtype}) | "
        f"train={args.max_train_episodes} val={args.max_val_episodes} test={args.max_test_episodes}",
        flush=True,
    )
    host = ClosedLoopDuplexHost(
        args.model_dir, args.dataset_dir, device=args.device, dtype_str=args.dtype
    )

    train_eps = load_split_episodes(args.dataset_dir, "train", max_episodes=args.max_train_episodes)
    val_eps = load_split_episodes(args.dataset_dir, "val", max_episodes=args.max_val_episodes)
    test_eps = load_split_episodes(args.dataset_dir, "test", max_episodes=args.max_test_episodes)

    # ======================================================================
    # Step 1: Collect or Load Real Closed-Loop On-Policy Rollouts
    # ======================================================================
    if args.reuse_rollout_cache and cache_path.is_file():
        print(f"[Step 1] Reusing cached rollouts from {cache_path}", flush=True)
        cache_data = torch.load(cache_path, map_location="cpu", weights_only=False)
        tr_roll = cache_data["train"]
        va_roll = cache_data["val"]
    else:
        print(f"[Step 1] Collecting real closed-loop on-policy rollouts (train={len(train_eps)}, val={len(val_eps)})...", flush=True)
        tr_roll = collect_onpolicy_rollouts(host, train_eps, split_name="train")
        va_roll = collect_onpolicy_rollouts(host, val_eps, split_name="val")
        torch.save({"train": tr_roll, "val": va_roll}, cache_path)
        print(f"[Step 1] Saved rollouts cache to {cache_path} ({cache_path.stat().st_size / (1024*1024):.1f} MB)", flush=True)

    train_recs = tr_roll["episodes"]
    val_recs = va_roll["episodes"]
    print(f"[Step 1] Train closed-loop summary: {json.dumps(tr_roll['summary'], ensure_ascii=False)}", flush=True)
    print(f"[Step 1] Val closed-loop summary:   {json.dumps(va_roll['summary'], ensure_ascii=False)}", flush=True)

    # ======================================================================
    # Step 2: Train D3 (Cond Head), D1 (Deletion Mask), D2 (Op-LoRA)
    # ======================================================================
    print("[Step 2] Training Arm D3 (conditional <|im_end|> calibration head)...", flush=True)
    d3_head, d3_info = train_arm_d3_cond_head(
        train_recs, val_recs, hidden_size=host.hidden_size, device=host.device, epochs=args.d3_epochs
    )
    print(f"[Arm D3] Done: {json.dumps(d3_info, ensure_ascii=False)}", flush=True)

    print("[Step 2] Training Arm D1 (Deletion Tuning strict binary mask)...", flush=True)
    d1_zero_idx, d1_info = train_arm_d1_deletion_mask(
        host, train_recs, val_recs, epochs=args.d1_epochs
    )
    print(
        f"[Arm D1] Done: deleted={d1_info['actual_deletion_rate_pct']}% ({d1_info['actual_deleted_weights']:,}), "
        f"zlib_bitmap={d1_info['zlib_compressed_bitmap_mb']}MB, val={d1_info['val_onpolicy_metrics']['selection_score']}",
        flush=True,
    )

    print("[Step 2] Training Arm D2 (Operator-only rank-4 LoRA)...", flush=True)
    d2_lora_sd, d2_info = train_arm_d2_op_lora(
        host, train_recs, val_recs, rank=args.d2_rank, epochs=args.d2_epochs
    )
    print(
        f"[Arm D2] Done: params={d2_info['n_params']:,}, best_ep={d2_info['best_epoch']}, "
        f"val={d2_info['val_onpolicy_metrics']['selection_score']}",
        flush=True,
    )

    # ======================================================================
    # Step 3: Full Closed-Loop eval_zh_duplex.py on test.jsonl
    # ======================================================================
    print(f"[Step 3] Running full closed-loop eval_zh_duplex.py on test.jsonl ({len(test_eps)} eps)...", flush=True)
    c1_bias = [-0.5, 1.5, 0.0]
    stage3: Dict[str, Any] = {}

    with _clean_stock_asr(host, args.stock_model_dir):
        if args.reuse_stage1_c0c1 and args.reuse_stage1_c0c1.is_file() and len(test_eps) == 20:
            s1_rep = json.loads(args.reuse_stage1_c0c1.read_text(encoding="utf-8"))
            stage3["C0_base"] = s1_rep["stage3_closed_loop_test"]["C0_base"]
            stage3["C1_logit_bias"] = s1_rep["stage3_closed_loop_test"]["C1_logit_bias"]
            print("[Step 3] Reused verified Phase 1 C0_base & C1_logit_bias (20 eps).", flush=True)
        else:
            host.clear_eval_hooks()
            stage3["C0_base"] = run_stage3_arm(host, test_eps, arm_name="C0_base")
            host.set_c1_bias(c1_bias)
            stage3["C1_logit_bias"] = run_stage3_arm(host, test_eps, arm_name="C1_logit_bias")
            host.clear_eval_hooks()

        # D3 Conditional Head
        host.set_d3_head(d3_head)
        stage3["D3_cond_head"] = run_stage3_arm(host, test_eps, arm_name="D3_cond_head")
        host.clear_eval_hooks()

        # D1 Deletion Tuning strict {0, 1} binary mask
        with apply_d1_binary_mask(host, d1_zero_idx):
            stage3["D1_deletion_mask"] = run_stage3_arm(host, test_eps, arm_name="D1_deletion_mask")

        # D2 Operator-Only Rank-4 LoRA (merged into W_0 for zero-overhead serving)
        with apply_d2_merged_lora(host, d2_lora_sd):
            stage3["D2_op_lora"] = run_stage3_arm(host, test_eps, arm_name="D2_op_lora")

    # Evaluate guardrails & select winner
    c0_m = stage3["C0_base"]
    guardrails = {name: _check_guardrails(m, c0_m) for name, m in stage3.items()}

    def _test_composite(m: Dict[str, Any]) -> float:
        barge_score = max(0.0, 1.0 - max(0.0, float(m.get("barge_in_yield_chunks_mean", 2.0)) - 1.0) / 3.0)
        return float(
            0.20 * float(m.get("silence_f1", 0.0))
            + 0.15 * (1.0 - float(m.get("false_speak_rate", 1.0)))
            + 0.15 * barge_score
            + 0.20 * float(m.get("backchannel_f1", 0.0))
            + 0.15 * float(m.get("utterance_end_eos_rate", 0.0))
            + 0.15 * float(m.get("eos_rate", 0.0))
        )

    candidates = ("D3_cond_head", "D1_deletion_mask", "D2_op_lora")
    ranked = sorted(
        candidates,
        key=lambda k: (int(guardrails[k]["zero_side_effect_pass"]), _test_composite(stage3[k])),
        reverse=True,
    )
    winner_arm = ranked[0]
    w_m = stage3[winner_arm]
    w_g = guardrails[winner_arm]

    # Save winner artifact (and also compact checkpoints of all 3 arms for reproducibility)
    d3_path = args.output_dir / "d3_cond_head.pt"
    torch.save({"state_dict": d3_head.state_dict(), "hidden_size": host.hidden_size, "bottleneck": 64}, d3_path)
    d1_path = args.output_dir / "d1_deletion_mask_indices.pt"
    torch.save({"zero_indices": d1_zero_idx, "meta": {k: v for k, v in d1_info.items() if k != "hardening_sweep"}}, d1_path)
    d2_path = args.output_dir / "d2_op_lora_r4.pt"
    torch.save({"lora_sd": d2_lora_sd, "rank": args.d2_rank, "alpha": 8.0}, d2_path)

    winner_info = {
        "arm": winner_arm,
        "test_composite": round(_test_composite(w_m), 4),
        "c0_composite": round(_test_composite(c0_m), 4),
        "c1_composite": round(_test_composite(stage3["C1_logit_bias"]), 4),
        "zero_side_effect_pass": w_g["zero_side_effect_pass"],
        "reason": (
            f"composite={_test_composite(w_m):.4f} vs C0={_test_composite(c0_m):.4f} / C1={_test_composite(stage3['C1_logit_bias']):.4f}, "
            f"guardrail={'PASS' if w_g['zero_side_effect_pass'] else 'FAIL'} "
            f"(deleg={w_m.get('delegation_trigger_acc')}, Δtext_cer={w_g['text_cer_delta']:+.4f})"
        ),
        "saved_artifacts": {
            "D3_cond_head": str(d3_path),
            "D1_deletion_mask": str(d1_path),
            "D2_op_lora": str(d2_path),
        },
    }

    report = {
        "format": "lfm3-duplex-closedloop-mask-probe-v1",
        "config": {
            "model_dir": str(args.model_dir),
            "dataset_dir": str(args.dataset_dir),
            "device": host.device,
            "dtype": args.dtype,
            "n_train": len(train_eps),
            "n_val": len(val_eps),
            "n_test": len(test_eps),
            "d1_epochs": args.d1_epochs,
            "d2_epochs": args.d2_epochs,
            "d2_rank": args.d2_rank,
            "d3_epochs": args.d3_epochs,
        },
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "winner": winner_info,
        "step1_rollouts": {
            "cache_path": str(cache_path),
            "train": tr_roll["summary"],
            "val": va_roll["summary"],
        },
        "step2_arms": {
            "D3_cond_head": d3_info,
            "D1_deletion_mask": d1_info,
            "D2_op_lora": d2_info,
        },
        "step3_closed_loop_test": stage3,
        "step3_guardrails": guardrails,
    }

    report_path = args.output_dir / "probe_report.json"
    summary_path = args.output_dir / "probe_summary.md"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(_render_summary_md(report), encoding="utf-8")

    print(f"[Phase2] Finished in {report['elapsed_seconds']:.1f}s | Winner={winner_arm}", flush=True)
    print(f"[Phase2] Report:  {report_path}", flush=True)
    print(f"[Phase2] Summary: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
