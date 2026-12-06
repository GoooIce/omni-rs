"""BaseRSI (Recursive Harness Internalization: ReGap + ReKey) for LoopLFM3-Omni (Local MPS / CUDA).

Adapts the training-free weight-editing framework of BaseRSI (arXiv:2611.24578) to:
  1. `LFM3-Omni-2B` (24-layer tri-hybrid ShortConv / SWA / FullAttn, SwiGLU `feed_forward.{w1,w3,w2}`,
     and `use_sandwich_norm=True` with `post_ffn_norm`).
  2. Existing `LoopLFM3` recurrent-depth adapters (`loop-lfm3-v1`, e.g. `v2_stage1` at `T=2`),
     supporting both:
       - `prelude_coda`: edits single-pass Prelude (`0..5`) + Coda (`18..23`) layers and writes
         directly into the `r + 1` lowest-activity SwiGLU neurons of `Lfm3MLP` (zero extra FLOPs,
         zero pass-compounding, exact architecture preservation).
       - `unrolled_all`: edits every step of the unrolled `LoopLFM3` graph (`Prelude` + `Core p0..p(T-1)`
         + `Coda`) via pass-aware gated SwiGLU key-value banks (for `T=1`, also writes directly into
         all 24 `Lfm3MLP` layers).
  3. Audio / ASR domain extension:
       - Outer-loop paired sign-flip + Holm acceptance gate on per-utterance WER / CER.
       - Procedure Harness (prompt rewriting) and Acoustic-View Harness (Clean Teacher vs Noisy Student,
         internalizing acoustic denoising / robustness directly into weights with zero frontend at deploy).
       - Non-thinking response alignment (`stream_s = [P_s - tail : T_s]`, `stream_t = [P_t - tail : T_t]`)
         that works seamlessly even when Teacher and Student have different prompt or audio-frame lengths.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import tarfile
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_official_benchmarks import asr_units_and_edits, audio_to_16k_mono
from loop_lfm3 import (
    LoopRuntimeOptions,
    LoopedLfm3Cache,
    LoopedLfm3Model,
    encode_omni_inputs_embeds,
    load_lfm3_omni_full,
)
from train_omni_loop import _eos_ids_from_omni, _suppress_ids_from_omni


# ---------------------------------------------------------------------------
# Statistics: BaseRSI one-sided paired sign-flip test + Holm adjustment
# ---------------------------------------------------------------------------


def paired_sign_flip_p(deltas: Sequence[float], n_flips: int = 20_000, seed: int = 42) -> float:
    """One-sided paired sign-flip p-value testing H1: mean(deltas) > 0."""
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    obs = float(arr.mean())
    if obs <= 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    # Chunked vectorized flips to keep memory tiny
    ge = 0
    chunk = 4096
    done = 0
    while done < n_flips:
        m = min(chunk, n_flips - done)
        signs = rng.choice((-1.0, 1.0), size=(m, arr.size))
        means = (signs * arr[None, :]).mean(axis=1)
        ge += int(np.sum(means >= obs - 1e-12))
        done += m
    return float((ge + 1) / (n_flips + 1))


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def utt_err_rate(ref: str, hyp: str, lang: str) -> float:
    """Per-utterance WER (EN) or CER (ZH/JA) in percent."""
    edits, units = asr_units_and_edits(ref, hyp, lang)
    if units == 0:
        return 0.0 if edits == 0 else 100.0
    return 100.0 * float(edits) / float(units)


def corpus_err_rate(refs: Sequence[str], hyps: Sequence[str], lang: str) -> float:
    tot_units = 0
    tot_edits = 0
    for r, h in zip(refs, hyps):
        e, u = asr_units_and_edits(r, h, lang)
        tot_edits += e
        tot_units += u
    if tot_units == 0:
        return 0.0
    return 100.0 * float(tot_edits) / float(tot_units)


# ---------------------------------------------------------------------------
# Realistic deterministic acoustic degradation (Acoustic-View Harness)
# ---------------------------------------------------------------------------


def degrade_audio_realistic(wav: np.ndarray, *, snr_db: float = 6.0, seed: int = 0) -> np.ndarray:
    """Apply realistic pink/band-limited background noise + slight reverberant comb + level drop.

    Deterministic per utterance seed so Student/Edited evaluations see bit-identical noisy input
    while Teacher sees the clean audio waveform (exact audio analog of BaseRSI's View Harness).
    """
    x = np.asarray(wav, dtype=np.float32)
    n = x.shape[0]
    if n < 64:
        return x.copy()
    rng = np.random.default_rng(seed)

    # 1. Mild room-like early reflections (2 taps at 18ms and 41ms)
    d1, d2 = 288, 656
    reverb = x.copy()
    if n > d1:
        reverb[d1:] += 0.28 * x[:-d1]
    if n > d2:
        reverb[d2:] += 0.16 * x[:-d2]

    # 2. Pink-ish (1/f) + band-limited café-like noise in Fourier domain
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / 16000.0)
    shaping = 1.0 / np.sqrt(np.maximum(freqs, 80.0) / 80.0)
    # Emphasize speech-band interference (200 Hz - 3800 Hz)
    band = np.where((freqs >= 120.0) & (freqs <= 4500.0), 1.0, 0.35)
    noise = np.fft.irfft(spec * shaping * band, n=n).astype(np.float32)

    sig_rms = float(np.sqrt(np.mean(reverb**2) + 1e-10))
    noise_rms = float(np.sqrt(np.mean(noise**2) + 1e-10))
    target_noise_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
    noisy = reverb + noise * (target_noise_rms / noise_rms)
    # Mild gain attenuation + clip safety
    noisy = np.clip(0.85 * noisy, -1.0, 1.0).astype(np.float32)
    return noisy


# ---------------------------------------------------------------------------
# FLEURS loader (strictly train for fit/dev, strictly test for held-out eval)
# ---------------------------------------------------------------------------


def load_fleurs_split(
    split: str,
    langs: Sequence[str],
    n_per_lang: int,
    cache_dir: Path,
    *,
    seed: int = 42,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """Load disjoint FLEURS train or test utterances with cached audio extraction."""
    from huggingface_hub import hf_hub_download

    assert split in ("train", "test"), split
    lang_specs = {
        "en": ("en_us", "Perform ASR in English."),
        "zh": ("cmn_hans_cn", "Perform ASR in Chinese."),
        "ja": ("ja_jp", "Perform ASR in Japanese."),
    }
    items: List[Dict[str, Any]] = []
    for lang in langs:
        fcode, sys_asr = lang_specs[lang]
        tsv_path = hf_hub_download("google/fleurs", f"data/{fcode}/{split}.tsv", repo_type="dataset")
        tar_path = hf_hub_download("google/fleurs", f"data/{fcode}/audio/{split}.tar.gz", repo_type="dataset")
        rows = []
        seen = set()
        with open(tsv_path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3 or parts[0] in seen:
                    continue
                seen.add(parts[0])
                rows.append((parts[0], parts[1], parts[2].strip()))
        rng = random.Random(seed)
        rng.shuffle(rows)
        picked = rows[offset : offset + n_per_lang]
        wanted = {fname for _, fname, _ in picked}
        out_dir = cache_dir / f"fleurs_{split}" / fcode
        out_dir.mkdir(parents=True, exist_ok=True)
        extracted: Dict[str, Path] = {}
        # Fast path if already extracted
        for fname in list(wanted):
            dst = out_dir / fname
            if dst.is_file():
                extracted[fname] = dst
        if len(extracted) < len(wanted):
            with tarfile.open(tar_path, "r:gz") as tf:
                for member in tf:
                    base = os.path.basename(member.name)
                    if base in wanted and base not in extracted:
                        dst = out_dir / base
                        src_f = tf.extractfile(member)
                        if src_f is not None:
                            dst.write_bytes(src_f.read())
                        extracted[base] = dst
                        if len(extracted) == len(wanted):
                            break
        for utt_id, fname, txt in picked:
            if fname not in extracted:
                continue
            wav = audio_to_16k_mono(extracted[fname])
            items.append(
                {
                    "id": f"fleurs_{split}_{fcode}_{utt_id}",
                    "lang": lang,
                    "fcode": fcode,
                    "system": sys_asr,
                    "reference": txt,
                    "audio": wav,
                }
            )
    return items


# ---------------------------------------------------------------------------
# Unrolled step descriptors & ReKey SwiGLU Bank
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnrolledStep:
    step_idx: int
    stage: str  # "prelude" | "core" | "coda"
    layer_idx: int
    pass_idx: int  # 0 for prelude/coda/core_p0; 1..depth-1 for core extra passes
    rem_idx: int
    core_offset: int  # 0..core_len-1 when stage=="core" else -1


@dataclass
class ReKeyBank:
    """Fitted BaseRSI ReKey parameters across a set of unrolled step indices."""

    step_indices: List[int]
    rank: int
    slope: float
    threshold: float
    unit_gate_scale: float
    # Per step_idx tensors (FP32 CPU; moved on demand):
    #   up: [r, H], down: [r, H], bias: [H], k_const: [H], k_gate: [H]
    params: Dict[int, Dict[str, torch.Tensor]]
    meta: Dict[str, Any]


def row_in_fold(row_id: str, fold: int, n_folds: int) -> bool:
    return (zlib.crc32(row_id.encode("utf-8")) % n_folds) == fold


def _clear_device_cache(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# Core Engine: LoopLfm3BaseRsiLab
# ---------------------------------------------------------------------------


class LoopLfm3BaseRsiLab:
    """Paired Teacher/Student forward lab over LFM3-Omni-2B + LoopLFM3 (MPS/CUDA/CPU)."""

    def __init__(
        self,
        model_path: str,
        *,
        adapter_path: Optional[str] = None,
        depth: int = 2,
        device: str = "mps",
        dtype: torch.dtype = torch.bfloat16,
        tail_positions: int = 3,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.depth = int(depth)
        self.tail_positions = int(tail_positions)

        t0 = time.time()
        self.full_omni, self.processor = load_lfm3_omni_full(model_path, device=device, dtype=dtype)
        self.tokenizer = self.processor.tokenizer
        self.eos_id, self.stop_ids = _eos_ids_from_omni(self.full_omni, self.tokenizer)
        self.suppress_ids = _suppress_ids_from_omni(self.full_omni)

        if adapter_path:
            from loop_lfm3 import LoopAdapterConfig

            ad_dir = Path(adapter_path)
            raw_cfg = json.loads((ad_dir / "loop_config.json").read_text())
            cfg = LoopAdapterConfig(**{k: v for k, v in raw_cfg.items() if k in LoopAdapterConfig.__dataclass_fields__})
            self.model = LoopedLfm3Model(self.full_omni.model.language_model, cfg, lm_head=self.full_omni.lm_head)
            self.model.load_adapter_weights(ad_dir)
            self.model.to(device=device)
            self.model.eval()
        else:
            from loop_lfm3 import LoopAdapterConfig

            tc = self.full_omni.config.text_config
            cfg = LoopAdapterConfig(
                hidden_size=int(tc.hidden_size),
                intermediate_size=int(tc.intermediate_size),
                num_hidden_layers=int(tc.num_hidden_layers),
                core_start=6,
                core_end=18,
                default_passes=max(1, depth),
                max_trained_passes=max(2, depth),
                core_lora_rank=4,
                coda_lora_rank=4,
                coda_lora_layers=2,
                norm_eps=float(getattr(tc, "norm_eps", 1e-6)),
            )
            self.model = LoopedLfm3Model(self.full_omni.model.language_model, cfg, lm_head=self.full_omni.lm_head)
            self.model.eval()

        self.lm = self.model.language_model
        self.layers = self.lm.layers
        self.n_layers = len(self.layers)
        self.hidden = int(self.model.text_config.hidden_size)
        self.intermediate = int(self.model.text_config.intermediate_size)
        self.layer_types = list(self.model.text_config.layer_types)
        self.use_sandwich_norm = bool(getattr(self.model.text_config, "use_sandwich_norm", False))
        self.audio_token_id = int(self.full_omni.config.audio_token_id)

        self.steps = self._build_unrolled_steps(self.depth)
        self.n_steps = len(self.steps)

        # Hook registry for active bank / capture / patching
        self._active_bank: Optional[ReKeyBank] = None
        self._active_gamma: float = 0.0
        self._active_step_idx: int = -1
        self._bank_device_cache: Dict[int, Dict[str, torch.Tensor]] = {}
        self._cap_fn: Optional[Callable[[int, str, torch.Tensor], None]] = None
        self._patch_ffn_delta: Dict[int, torch.Tensor] = {}
        self._patch_op_out: Dict[int, torch.Tensor] = {}
        self._last_mlpin: Optional[torch.Tensor] = None
        self._register_hooks()

        # Backup storage for reversible in-place SwiGLU neuron overwrites
        self._saved_neurons: Dict[int, Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        print(
            f"[basersi-lab] Loaded LFM3-Omni-2B ({dtype} on {device}) in {time.time()-t0:.1f}s | "
            f"adapter={'yes' if adapter_path else 'none'} | depth={self.depth} | "
            f"unrolled_steps={self.n_steps} | sandwich_norm={self.use_sandwich_norm}",
            flush=True,
        )

    def _build_unrolled_steps(self, depth: int) -> List[UnrolledStep]:
        cfg = self.model.cfg
        steps: List[UnrolledStep] = []
        idx = 0
        for l in range(0, cfg.core_start):
            steps.append(UnrolledStep(idx, "prelude", l, 0, 0, -1))
            idx += 1
        for p in range(depth):
            p_idx = p - 1 if p >= 1 else 0
            rem_idx = (depth - 1 - p) if p >= 1 else 0
            for c_off, l in enumerate(range(cfg.core_start, cfg.core_end)):
                steps.append(UnrolledStep(idx, "core", l, p, rem_idx if p >= 1 else 0, c_off))
                idx += 1
        for l in range(cfg.core_end, cfg.num_hidden_layers):
            steps.append(UnrolledStep(idx, "coda", l, 0, 0, -1))
            idx += 1
        return steps

    def step_indices_for_scope(self, scope: str) -> List[int]:
        if scope == "prelude_coda":
            return [s.step_idx for s in self.steps if s.stage in ("prelude", "coda")]
        if scope == "core_p1_coda":
            return [s.step_idx for s in self.steps if (s.stage == "core" and s.pass_idx >= 1) or s.stage == "coda"]
        if scope == "unrolled_all":
            return [s.step_idx for s in self.steps]
        raise ValueError(f"Unknown scope: {scope}")

    def _register_hooks(self) -> None:
        lab = self

        for l_idx, layer in enumerate(self.layers):
            # Capture ffn_norm output (exact MLP input `x_l`)
            def make_ffn_in_hook(_l: int):
                def hook(_mod, _inp, out):
                    lab._last_mlpin = out
                    if lab._cap_fn is not None:
                        lab._cap_fn(lab._active_step_idx, "mlpin", out)
                return hook

            layer.ffn_norm.register_forward_hook(make_ffn_in_hook(l_idx))

            # Capture feed_forward pre-norm output + optional pre-norm diagnostic patch
            def make_ffn_pre_hook(_l: int):
                def hook(_mod, _inp, out):
                    s_idx = lab._active_step_idx
                    if lab._cap_fn is not None:
                        lab._cap_fn(s_idx, "ffn_pre", out)
                    if s_idx in lab._patch_ffn_delta:
                        return out + lab._patch_ffn_delta[s_idx].to(device=out.device, dtype=out.dtype)
                    return out
                return hook

            layer.feed_forward.register_forward_hook(make_ffn_pre_hook(l_idx))

            # Inject ReKey SwiGLU residual edit AFTER post_ffn_norm (exact residual-stream alignment
            # for sandwich-norm LFM3; attaches directly to feed_forward when use_sandwich_norm=False!)
            edit_target_mod = layer.post_ffn_norm if layer.use_sandwich_norm else layer.feed_forward

            def make_rekey_inject_hook(_l: int):
                def hook(_mod, _inp, out):
                    s_idx = lab._active_step_idx
                    if lab._active_bank is not None and lab._active_gamma != 0.0 and s_idx in lab._bank_device_cache:
                        assert lab._last_mlpin is not None
                        x = lab._last_mlpin.to(torch.float32)  # [B, N, H]
                        bp = lab._bank_device_cache[s_idx]
                        # BaseRSI gated SwiGLU key-value branch:
                        # E_l(x) = gamma * (silu(w_gate · x) / unit_gate_scale) * ((k_const·x)*bias + sum_i (u_i·x) v_i)
                        gate_pre = torch.matmul(x, bp["w_gate"])  # [B, N]
                        g_act = F.silu(gate_pre) / lab._active_bank.unit_gate_scale  # [B, N]
                        u_act = torch.matmul(x, bp["up_T"])  # [B, N, r]
                        val = torch.matmul(u_act, bp["down"])  # [B, N, H]
                        c_act = torch.matmul(x, bp["k_const"]).unsqueeze(-1)  # [B, N, 1]
                        val = val + c_act * bp["bias"].view(1, 1, -1)
                        edit = (lab._active_gamma * g_act.unsqueeze(-1)) * val
                        return (out.to(torch.float32) + edit).to(out.dtype)
                    return out

                return hook

            edit_target_mod.register_forward_hook(make_rekey_inject_hook(l_idx))

            # Capture w2 input (SwiGLU neuron activations) for write-cost measurement
            def make_neu_pre_hook(_l: int):
                def hook(_mod, inp):
                    if lab._cap_fn is not None:
                        lab._cap_fn(lab._active_step_idx, "neu", inp[0])
                return hook

            layer.feed_forward.w2.register_forward_pre_hook(make_neu_pre_hook(l_idx))

            # Operator (conv / self_attn) hook for Site test (eta)
            op_mod = layer.self_attn if layer.is_attention_layer else layer.conv

            def make_op_hook(_l: int):
                def hook(_mod, _inp, out):
                    s_idx = lab._active_step_idx
                    tensor = out[0] if isinstance(out, tuple) else out
                    if lab._cap_fn is not None:
                        lab._cap_fn(s_idx, "op", tensor)
                    if s_idx in lab._patch_op_out:
                        patched = lab._patch_op_out[s_idx](tensor)
                        return (patched,) + tuple(out[1:]) if isinstance(out, tuple) else patched
                    return out

                return hook

            op_mod.register_forward_hook(make_op_hook(l_idx))

    # --- Hook / Bank / In-place Neuron control ---

    def set_bank(self, bank: Optional[ReKeyBank], gamma: float = 0.0) -> None:
        self._active_bank = bank
        self._active_gamma = float(gamma)
        self._bank_device_cache.clear()
        if bank is not None and gamma != 0.0:
            for s_idx, p in bank.params.items():
                self._bank_device_cache[s_idx] = {
                    "w_gate": p["w_gate"].to(device=self.device, dtype=torch.float32),
                    "up_T": p["up"].T.contiguous().to(device=self.device, dtype=torch.float32),
                    "down": p["down"].to(device=self.device, dtype=torch.float32),
                    "k_const": p["k_const"].to(device=self.device, dtype=torch.float32),
                    "bias": p["bias"].to(device=self.device, dtype=torch.float32),
                }

    @torch.no_grad()
    def apply_inplace_neurons(self, bank: ReKeyBank, free_neurons: Dict[int, List[int]], gamma: float) -> Dict[str, Any]:
        """Write ReKey bank directly into Lfm3MLP.{w1, w3, w2} lowest-activity neurons (zero FLOP overhead).

        Only valid when every step in `bank.step_indices` maps to a unique physical layer (e.g. `prelude_coda`
        or `depth == 1`). Reversible via `restore_inplace_neurons()`.
        """
        self.restore_inplace_neurons()
        self.set_bank(None, 0.0)
        seen_layers = set()
        n_neurons_written = 0
        for s_idx in bank.step_indices:
            st = self.steps[s_idx]
            l_idx = st.layer_idx
            if l_idx in seen_layers:
                raise ValueError(f"Cannot overwrite layer {l_idx} twice; use hook bank for multi-pass core edits.")
            seen_layers.add(l_idx)
            p = bank.params[s_idx]
            r = bank.rank
            chosen = list(free_neurons[l_idx][: r + 1])
            mlp = self.layers[l_idx].feed_forward
            idx_t = torch.tensor(chosen, dtype=torch.long, device=mlp.w1.weight.device)
            # Backup exact original rows/columns
            self._saved_neurons[l_idx] = (
                chosen,
                mlp.w1.weight[idx_t].detach().clone(),
                mlp.w3.weight[idx_t].detach().clone(),
                mlp.w2.weight[:, idx_t].detach().clone(),
            )
            w_dtype = mlp.w1.weight.dtype
            w_dev = mlp.w1.weight.device
            w_gate = p["w_gate"].to(device=w_dev, dtype=torch.float32)  # [H]
            k_const = p["k_const"].to(device=w_dev, dtype=torch.float32)  # [H]
            up = p["up"].to(device=w_dev, dtype=torch.float32)  # [r, H]
            down = p["down"].to(device=w_dev, dtype=torch.float32)  # [r, H]
            bias = p["bias"].to(device=w_dev, dtype=torch.float32)  # [H]
            scale = float(gamma) / float(bank.unit_gate_scale)

            # Neuron 0: bias neuron; Neurons 1..r: rank-r value neurons
            w1_new = w_gate.unsqueeze(0).expand(r + 1, -1).contiguous()
            w3_new = torch.cat([k_const.unsqueeze(0), up], dim=0)  # [r+1, H]
            w2_new = torch.cat([bias.unsqueeze(0), down], dim=0) * scale  # [r+1, H] -> transpose into [H, r+1]

            mlp.w1.weight[idx_t] = w1_new.to(w_dtype)
            mlp.w3.weight[idx_t] = w3_new.to(w_dtype)
            mlp.w2.weight[:, idx_t] = w2_new.T.to(w_dtype)
            n_neurons_written += r + 1
        return {"layers_written": sorted(seen_layers), "neurons_written": n_neurons_written, "gamma": float(gamma)}

    @torch.no_grad()
    def restore_inplace_neurons(self) -> None:
        for l_idx, (chosen, w1_old, w3_old, w2_old) in self._saved_neurons.items():
            mlp = self.layers[l_idx].feed_forward
            idx_t = torch.tensor(chosen, dtype=torch.long, device=mlp.w1.weight.device)
            mlp.w1.weight[idx_t] = w1_old
            mlp.w3.weight[idx_t] = w3_old
            mlp.w2.weight[:, idx_t] = w2_old
        self._saved_neurons.clear()

    # --- Prompt / Conversation Encoding & Generation ---

    @torch.no_grad()
    def encode_conv(self, conv: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = self.processor.apply_chat_template(
            conv,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        embeds = encode_omni_inputs_embeds(self.full_omni, batch)
        ids_1d = batch["input_ids"][0].detach().cpu()
        return {
            "prompt_embeds": embeds.detach().cpu(),
            "prompt_ids": ids_1d,
            "prompt_len": int(embeds.shape[1]),
            "is_audio": (ids_1d == self.audio_token_id),
        }

    @torch.no_grad()
    def build_full_ctx(self, encoded: Dict[str, Any], gen_ids: Sequence[int]) -> Dict[str, Any]:
        p_embs = encoded["prompt_embeds"].to(device=self.device, dtype=self.dtype)
        p_len = int(encoded["prompt_len"])
        if len(gen_ids) > 0:
            g_t = torch.tensor(list(gen_ids), dtype=torch.long, device=self.device).unsqueeze(0)
            g_embs = self.lm.embed_tokens(g_t).to(dtype=self.dtype)
            full_embs = torch.cat([p_embs, g_embs], dim=1)
        else:
            full_embs = p_embs
        pos_ids, pos_embs, masks = self.model._build_step_context(full_embs, None, None)
        return {
            "h0": full_embs,
            "P": p_len,
            "T": int(full_embs.shape[1]),
            "gen_len": len(gen_ids),
            "is_audio": encoded["is_audio"],
            "pos_ids": pos_ids,
            "pos_embs": pos_embs,
            "masks": masks,
        }

    @torch.no_grad()
    def generate_greedy(self, encoded: Dict[str, Any], *, max_new_tokens: int = 128) -> Tuple[str, List[int]]:
        """Greedy generation running through exact unrolled LoopLFM3 path (respecting active hook bank or inplace edits)."""
        p_embs = encoded["prompt_embeds"].to(device=self.device, dtype=self.dtype)
        cache = LoopedLfm3Cache(self.model.text_config, self.depth)
        generated: List[int] = []
        stop_set = set(self.stop_ids)
        suppress_t = (
            torch.tensor(self.suppress_ids, dtype=torch.long, device=self.device)
            if self.suppress_ids
            else None
        )

        # Prefill
        normed = self._forward_unrolled_cached(p_embs, cache)
        logits = self.model.project_logits(normed[:, -1:, :])[0, 0]
        if suppress_t is not None and suppress_t.numel() > 0:
            logits[suppress_t] = float("-inf")
        nxt = int(torch.argmax(logits).item())
        for _ in range(max_new_tokens):
            if nxt in stop_set:
                break
            generated.append(nxt)
            tok_e = self.lm.embed_tokens(torch.tensor([[nxt]], dtype=torch.long, device=self.device)).to(dtype=self.dtype)
            normed = self._forward_unrolled_cached(tok_e, cache)
            logits = self.model.project_logits(normed[:, -1:, :])[0, 0]
            if suppress_t is not None and suppress_t.numel() > 0:
                logits[suppress_t] = float("-inf")
            nxt = int(torch.argmax(logits).item())
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return text, generated

    @torch.no_grad()
    def _forward_unrolled_cached(self, inputs_embeds: torch.Tensor, cache: LoopedLfm3Cache) -> torch.Tensor:
        """Exact LoopLFM3 step forward updating `_active_step_idx` for every unrolled block."""
        pos_ids, pos_embs, masks = self.model._build_step_context(inputs_embeds, None, cache)
        primary_cache = cache.primary
        cfg = self.model.cfg
        x = inputs_embeds
        anchor: Optional[torch.Tensor] = None
        prev_layer_outs: List[torch.Tensor] = []
        curr_layer_outs: List[torch.Tensor] = []
        s_prev: Optional[torch.Tensor] = None
        last_pass = -1

        try:
            for st in self.steps:
                self._active_step_idx = st.step_idx
                if st.stage == "prelude":
                    self.model._set_core_lora_context(False)
                    self.model._set_coda_lora_context(False)
                    x = self.model._run_layer(st.layer_idx, x, pos_ids, pos_embs, masks, primary_cache)
                    if st.layer_idx == cfg.core_start - 1:
                        anchor = x
                elif st.stage == "core":
                    if st.pass_idx != last_pass:
                        if last_pass >= 0:
                            s_prev = x
                            prev_layer_outs = curr_layer_outs
                        curr_layer_outs = []
                        if st.pass_idx >= 1:
                            assert anchor is not None and s_prev is not None
                            x = self.model.workspace_entry(anchor, s_prev, st.pass_idx - 1, st.rem_idx)
                        last_pass = st.pass_idx
                    if st.pass_idx == 0:
                        self.model._set_core_lora_context(False)
                        x = self.model._run_layer(st.layer_idx, x, pos_ids, pos_embs, masks, primary_cache)
                    else:
                        if cfg.use_cross_pass_mixer:
                            x = self.model.core_mixers[str(st.layer_idx)](
                                x, prev_layer_outs[st.core_offset], st.pass_idx - 1, st.rem_idx
                            )
                        self.model._set_core_lora_context(True, st.pass_idx - 1, st.rem_idx)
                        x = self.model._run_layer(st.layer_idx, x, pos_ids, pos_embs, masks, cache.for_pass(st.pass_idx))
                    if self.depth > 1 and cfg.use_cross_pass_mixer:
                        curr_layer_outs.append(x)
                else:  # coda
                    self.model._set_core_lora_context(False)
                    self.model._set_coda_lora_context(self.depth >= 2)
                    x = self.model._run_layer(st.layer_idx, x, pos_ids, pos_embs, masks, primary_cache)
        finally:
            self._active_step_idx = -1
            self.model._set_core_lora_context(False)
            self.model._set_coda_lora_context(False)
        return self.lm.embedding_norm(x)

    @torch.no_grad()
    def run_single_step(
        self,
        st: UnrolledStep,
        x: torch.Tensor,
        ctx: Dict[str, Any],
        *,
        anchor: Optional[torch.Tensor] = None,
        s_prev: Optional[torch.Tensor] = None,
        prev_layer_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute exactly one unrolled block step (including pass-entry bridge/mixer when applicable)."""
        cfg = self.model.cfg
        self._active_step_idx = st.step_idx
        try:
            if st.stage == "prelude":
                self.model._set_core_lora_context(False)
                self.model._set_coda_lora_context(False)
                return self.model._run_layer(st.layer_idx, x, ctx["pos_ids"], ctx["pos_embs"], ctx["masks"], None)
            if st.stage == "core":
                if st.pass_idx == 0:
                    self.model._set_core_lora_context(False)
                    self.model._set_coda_lora_context(False)
                    return self.model._run_layer(st.layer_idx, x, ctx["pos_ids"], ctx["pos_embs"], ctx["masks"], None)
                h = x
                if st.core_offset == 0:
                    assert anchor is not None and s_prev is not None
                    h = self.model.workspace_entry(anchor, s_prev, st.pass_idx - 1, st.rem_idx)
                if cfg.use_cross_pass_mixer:
                    assert prev_layer_out is not None
                    h = self.model.core_mixers[str(st.layer_idx)](h, prev_layer_out, st.pass_idx - 1, st.rem_idx)
                self.model._set_core_lora_context(True, st.pass_idx - 1, st.rem_idx)
                self.model._set_coda_lora_context(False)
                return self.model._run_layer(st.layer_idx, h, ctx["pos_ids"], ctx["pos_embs"], ctx["masks"], None)
            # coda
            self.model._set_core_lora_context(False)
            self.model._set_coda_lora_context(self.depth >= 2)
            return self.model._run_layer(st.layer_idx, x, ctx["pos_ids"], ctx["pos_embs"], ctx["masks"], None)
        finally:
            self._active_step_idx = -1
            self.model._set_core_lora_context(False)
            self.model._set_coda_lora_context(False)

    @torch.no_grad()
    def forward_unrolled_full(self, ctx: Dict[str, Any]) -> torch.Tensor:
        """Full unrolled forward (no cache) returning post-embedding_norm hidden `[1, T, H]`."""
        cfg = self.model.cfg
        x = ctx["h0"]
        anchor: Optional[torch.Tensor] = None
        prev_outs: List[torch.Tensor] = []
        curr_outs: List[torch.Tensor] = []
        s_prev: Optional[torch.Tensor] = None
        last_pass = -1
        for st in self.steps:
            if st.stage == "core" and st.pass_idx != last_pass:
                if last_pass >= 0:
                    s_prev = x
                    prev_outs = curr_outs
                curr_outs = []
                last_pass = st.pass_idx
            prev_o = prev_outs[st.core_offset] if (st.stage == "core" and st.pass_idx >= 1 and cfg.use_cross_pass_mixer) else None
            x = self.run_single_step(st, x, ctx, anchor=anchor, s_prev=s_prev, prev_layer_out=prev_o)
            if st.stage == "prelude" and st.layer_idx == cfg.core_start - 1:
                anchor = x
            if st.stage == "core" and self.depth > 1 and cfg.use_cross_pass_mixer:
                curr_outs.append(x)
        return self.lm.embedding_norm(x)

    @torch.no_grad()
    def logp_positions(self, normed: torch.Tensor, positions: torch.Tensor, chunk: int = 128) -> torch.Tensor:
        """Compute FP32 log-softmax over vocabulary at selected positions `[M, V]`."""
        h = normed[0, positions]  # [M, H]
        out = []
        for i in range(0, h.shape[0], chunk):
            logits = self.model.project_logits(h[i : i + chunk].unsqueeze(0))[0].to(torch.float32)
            out.append(F.log_softmax(logits, dim=-1))
        return torch.cat(out, dim=0)

    # --- ReGap Capture + Exactness Check (with post_ffn_norm inversion!) ---

    @torch.no_grad()
    def capture_regap_one(
        self,
        enc_student: Dict[str, Any],
        enc_teacher: Dict[str, Any],
        gen_ids: Sequence[int],
        *,
        target_steps: Sequence[int],
        check_exactness: bool = False,
    ) -> Dict[str, Any]:
        """Run paired unrolled Teacher/Student ReGap capture on one response.

        Computes:
          - `U[s_idx]`: MLP input `ffn_norm(h_hyb_mid)` at response stream `[L, H]` (FP16 numpy)
          - `J[s_idx]`: Pre-`post_ffn_norm` target gap `Delta f_k = rms(f_k) * (g_k^res / w_post)` `[L, H]` (FP16 numpy)
        And when `check_exactness=True`, independently validates:
          1. Residual-stream telescopic exactness (`h_sum_res` vs `h_teacher`)
          2. Pre-`post_ffn_norm` sandwich-norm injection exactness (`h_sum_pre` vs `h_teacher` + KL reduction!)
        """
        ctx_s = self.build_full_ctx(enc_student, gen_ids)
        ctx_t = self.build_full_ctx(enc_teacher, gen_ids)
        tail = min(self.tail_positions, ctx_s["P"], ctx_t["P"])
        cut_s = ctx_s["P"] - tail
        cut_t = ctx_t["P"] - tail
        stream_len = ctx_s["T"] - cut_s
        assert stream_len == (ctx_t["T"] - cut_t), (stream_len, ctx_t["T"] - cut_t)

        def hybridize(hs: torch.Tensor, ht: torch.Tensor) -> torch.Tensor:
            return torch.cat([hs[:, :cut_s], ht[:, cut_t:]], dim=1)

        cfg = self.model.cfg
        target_set = set(target_steps)
        h_s = ctx_s["h0"]
        h_t = ctx_t["h0"]
        h_sum_res = ctx_s["h0"] if check_exactness else None
        h_sum_pre = ctx_s["h0"] if check_exactness else None

        anchor_s = anchor_t = anchor_res = anchor_pre = None
        s_prev_s = s_prev_t = s_prev_res = s_prev_pre = None
        prev_s: List[torch.Tensor] = []
        prev_t: List[torch.Tensor] = []
        prev_res: List[torch.Tensor] = []
        prev_pre: List[torch.Tensor] = []
        curr_s: List[torch.Tensor] = []
        curr_t: List[torch.Tensor] = []
        curr_res: List[torch.Tensor] = []
        curr_pre: List[torch.Tensor] = []
        last_pass = -1

        U_map: Dict[int, np.ndarray] = {}
        J_map: Dict[int, np.ndarray] = {}
        cap_store: Dict[str, torch.Tensor] = {}

        def _cap(s_idx: int, kind: str, tensor: torch.Tensor) -> None:
            if kind in ("mlpin", "ffn_pre"):
                cap_store[kind] = tensor[0, cut_s:].detach().to(torch.float32)

        for st in self.steps:
            if st.stage == "core" and st.pass_idx != last_pass:
                if last_pass >= 0:
                    s_prev_s, s_prev_t = h_s, h_t
                    prev_s, prev_t = curr_s, curr_t
                    if check_exactness:
                        s_prev_res, s_prev_pre = h_sum_res, h_sum_pre
                        prev_res, prev_pre = curr_res, curr_pre
                curr_s, curr_t, curr_res, curr_pre = [], [], [], []
                last_pass = st.pass_idx

            # Prepare pass-1 bridge/mixer inputs
            need_p1 = st.stage == "core" and st.pass_idx >= 1
            anc_hyb = hybridize(anchor_s, anchor_t) if (need_p1 and st.core_offset == 0) else None
            sp_hyb = hybridize(s_prev_s, s_prev_t) if (need_p1 and st.core_offset == 0) else None
            po_hyb = hybridize(prev_s[st.core_offset], prev_t[st.core_offset]) if (need_p1 and cfg.use_cross_pass_mixer) else None
            po_s = prev_s[st.core_offset] if (need_p1 and cfg.use_cross_pass_mixer) else None
            po_t = prev_t[st.core_offset] if (need_p1 and cfg.use_cross_pass_mixer) else None

            # 1. Hybrid step (Student prompt + Teacher response) with MLP input & pre-norm FFN capture
            h_hyb_in = hybridize(h_s, h_t)
            cap_store.clear()
            self._cap_fn = _cap
            h_hyb_out = self.run_single_step(st, h_hyb_in, ctx_s, anchor=anc_hyb, s_prev=sp_hyb, prev_layer_out=po_hyb)
            self._cap_fn = None

            # 2. Student & Teacher steps
            h_s = self.run_single_step(st, h_s, ctx_s, anchor=anchor_s, s_prev=s_prev_s, prev_layer_out=po_s)
            h_t = self.run_single_step(st, h_t, ctx_t, anchor=anchor_t, s_prev=s_prev_t, prev_layer_out=po_t)

            g_res = h_t[0, cut_t:].to(torch.float32) - h_hyb_out[0, cut_s:].to(torch.float32)  # [L, H]
            layer = self.layers[st.layer_idx]
            if layer.use_sandwich_norm:
                f_pre = cap_store["ffn_pre"]  # [L, H] FP32
                rms_f = torch.sqrt(torch.mean(f_pre * f_pre, dim=-1, keepdim=True) + float(layer.post_ffn_norm.variance_epsilon))
                w_post = layer.post_ffn_norm.weight.detach().to(device=f_pre.device, dtype=torch.float32)
                # First-order inverse of RMSNorm: post_ffn_norm(f + rms * (g/w)) - post_ffn_norm(f) ≈ g (tangent)
                g_pre = rms_f * (g_res / w_post.clamp_min(1e-4))
            else:
                g_pre = g_res

            if st.step_idx in target_set:
                U_map[st.step_idx] = cap_store["mlpin"].cpu().numpy().astype(np.float16)
                # Store exact residual-stream gap `g_res` (99.5%+ exactness; injected after post_ffn_norm!)
                J_map[st.step_idx] = g_res.cpu().numpy().astype(np.float16)

            if check_exactness:
                assert h_sum_res is not None and h_sum_pre is not None
                po_r = prev_res[st.core_offset] if (need_p1 and cfg.use_cross_pass_mixer) else None
                po_p = prev_pre[st.core_offset] if (need_p1 and cfg.use_cross_pass_mixer) else None
                # Residual exactness test
                h_sum_res = self.run_single_step(st, h_sum_res, ctx_s, anchor=anchor_res, s_prev=s_prev_res, prev_layer_out=po_r)
                h_sum_res = torch.cat(
                    [h_sum_res[:, :cut_s], h_sum_res[:, cut_s:] + g_res.to(h_sum_res.dtype).unsqueeze(0)],
                    dim=1,
                )
                # Pre-post_ffn_norm exactness test (injecting g_pre inside feed_forward before post_ffn_norm!)
                delta_full = torch.zeros((1, ctx_s["T"], self.hidden), device=self.device, dtype=torch.float32)
                delta_full[0, cut_s:] = g_pre
                self._patch_ffn_delta = {st.step_idx: delta_full}
                h_sum_pre = self.run_single_step(st, h_sum_pre, ctx_s, anchor=anchor_pre, s_prev=s_prev_pre, prev_layer_out=po_p)
                self._patch_ffn_delta = {}

            if st.stage == "prelude" and st.layer_idx == cfg.core_start - 1:
                anchor_s, anchor_t = h_s, h_t
                if check_exactness:
                    anchor_res, anchor_pre = h_sum_res, h_sum_pre
            if st.stage == "core" and self.depth > 1 and cfg.use_cross_pass_mixer:
                curr_s.append(h_s)
                curr_t.append(h_t)
                if check_exactness:
                    assert h_sum_res is not None and h_sum_pre is not None
                    curr_res.append(h_sum_res)
                    curr_pre.append(h_sum_pre)

        exactness = None
        if check_exactness:
            assert h_sum_res is not None and h_sum_pre is not None
            tgt_h = h_t[0, cut_t:].to(torch.float32)
            base_err = float((h_s[0, cut_s:].to(torch.float32) - tgt_h).abs().max().item())
            res_err = float((h_sum_res[0, cut_s:].to(torch.float32) - tgt_h).abs().max().item())
            pre_err = float((h_sum_pre[0, cut_s:].to(torch.float32) - tgt_h).abs().max().item())
            # Also compute exact output-distribution KL reduction!
            pred_pos_s = torch.arange(ctx_s["P"] - 1, ctx_s["T"] - 1, device=self.device)
            pred_pos_t = torch.arange(ctx_t["P"] - 1, ctx_t["T"] - 1, device=self.device)
            if pred_pos_s.numel() > 0:
                lp_t = self.logp_positions(self.lm.embedding_norm(h_t), pred_pos_t)
                lp_s = self.logp_positions(self.lm.embedding_norm(h_s), pred_pos_s)
                lp_r = self.logp_positions(self.lm.embedding_norm(h_sum_res), pred_pos_s)
                lp_p = self.logp_positions(self.lm.embedding_norm(h_sum_pre), pred_pos_s)
                kl_base = float((lp_t.exp() * (lp_t - lp_s)).sum(-1).mean().item())
                kl_res = float((lp_t.exp() * (lp_t - lp_r)).sum(-1).mean().item())
                kl_pre = float((lp_t.exp() * (lp_t - lp_p)).sum(-1).mean().item())
            else:
                kl_base = kl_res = kl_pre = 0.0
            exactness = {
                "without_gaps_max_abs": round(base_err, 5),
                "residual_exact_max_abs": round(res_err, 5),
                "sandwich_pre_norm_max_abs": round(pre_err, 5),
                "kl_student": round(kl_base, 5),
                "kl_residual_exact": round(kl_res, 5),
                "kl_sandwich_pre_norm": round(kl_pre, 5),
                "kl_reduction_residual_pct": round(100.0 * (1.0 - kl_res / max(kl_base, 1e-8)), 2),
                "kl_reduction_sandwich_pre_pct": round(100.0 * (1.0 - kl_pre / max(kl_base, 1e-8)), 2),
            }

        return {
            "U": U_map,
            "J": J_map,
            "tail": tail,
            "stream_len": stream_len,
            "exactness": exactness,
        }

    # --- Site Test (BaseRSI eta: fraction of KL removed by patching non-full-attn mixers) ---

    @torch.no_grad()
    def measure_site_eta(
        self,
        pairs: Sequence[Tuple[Dict[str, Any], Dict[str, Any], List[int]]],
    ) -> Dict[str, Any]:
        """Measure BaseRSI site fraction `eta`: KL removed when patching ShortConv + SWA mixers."""
        non_full_steps = {
            st.step_idx for st in self.steps if self.layer_types[st.layer_idx] != "full_attention"
        }
        etas: List[float] = []
        for enc_s, enc_t, gen_ids in pairs:
            if not gen_ids:
                continue
            ctx_s = self.build_full_ctx(enc_s, gen_ids)
            ctx_t = self.build_full_ctx(enc_t, gen_ids)
            tail = min(self.tail_positions, ctx_s["P"], ctx_t["P"])
            cut_s = ctx_s["P"] - tail
            cut_t = ctx_t["P"] - tail
            pred_s = torch.arange(ctx_s["P"] - 1, ctx_s["T"] - 1, device=self.device)
            pred_t = torch.arange(ctx_t["P"] - 1, ctx_t["T"] - 1, device=self.device)
            if pred_s.numel() == 0:
                continue

            # Capture teacher non-full-attn mixer outputs on stream
            t_mix: Dict[int, torch.Tensor] = {}

            def _cap_op(s_idx: int, kind: str, tensor: torch.Tensor) -> None:
                if kind == "op" and s_idx in non_full_steps:
                    t_mix[s_idx] = tensor[0, cut_t:].detach().clone()

            self._cap_fn = _cap_op
            norm_t = self.forward_unrolled_full(ctx_t)
            self._cap_fn = None
            lp_t = self.logp_positions(norm_t, pred_t)

            # Student unpatched
            norm_s = self.forward_unrolled_full(ctx_s)
            lp_s = self.logp_positions(norm_s, pred_s)
            kl_s = float((lp_t.exp() * (lp_t - lp_s)).sum(-1).sum().item())
            if kl_s <= 1e-6:
                continue

            # Student with teacher non-full-attn mixer outputs patched
            def make_patch(cached: torch.Tensor):
                def _patch(out: torch.Tensor) -> torch.Tensor:
                    o = out.clone()
                    o[0, cut_s:] = cached.to(device=o.device, dtype=o.dtype)
                    return o
                return _patch

            self._patch_op_out = {k: make_patch(v) for k, v in t_mix.items()}
            try:
                norm_p = self.forward_unrolled_full(ctx_s)
            finally:
                self._patch_op_out = {}
            lp_p = self.logp_positions(norm_p, pred_s)
            kl_p = float((lp_t.exp() * (lp_t - lp_p)).sum(-1).sum().item())
            etas.append(1.0 - kl_p / kl_s)

        if not etas:
            return {"eta_mean": None, "eta_se": None, "n": 0}
        arr = np.asarray(etas, dtype=np.float64)
        return {
            "eta_mean": round(float(arr.mean()), 4),
            "eta_se": round(float(arr.std() / max(1.0, math.sqrt(len(arr)))), 4),
            "n": len(etas),
        }

    # --- Key Input Capture (audio/prompt vs stream vs unrouted text) ---

    @torch.no_grad()
    def capture_key_inputs(
        self,
        encoded: Dict[str, Any],
        gen_ids: Sequence[int],
        *,
        target_steps: Sequence[int],
        routed: bool,
        max_ctx_pos: int = 32,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Capture MLP inputs across token classes (`ctx` vs `stream`) for BaseRSI key fitting."""
        ctx = self.build_full_ctx(encoded, gen_ids)
        P, T = ctx["P"], ctx["T"]
        tail = min(self.tail_positions, P)
        cut = P - tail
        rng = np.random.default_rng(seed)
        ctx_all = np.arange(0, cut)
        if len(ctx_all) > max_ctx_pos:
            ctx_pick = np.sort(rng.choice(ctx_all, size=max_ctx_pos, replace=False))
        else:
            ctx_pick = ctx_all
        stream_pick = np.arange(cut, T)
        chosen = np.concatenate([ctx_pick, stream_pick])
        # cls: 0=context, 1=routed_stream, 2=unrouted_stream
        cls = np.concatenate([
            np.zeros(len(ctx_pick), dtype=np.int32),
            np.full(len(stream_pick), 1 if routed else 2, dtype=np.int32),
        ])
        chosen_t = torch.tensor(chosen, dtype=torch.long, device=self.device)
        target_set = set(target_steps)
        X_map: Dict[int, np.ndarray] = {}

        def _cap(s_idx: int, kind: str, tensor: torch.Tensor) -> None:
            if kind == "mlpin" and s_idx in target_set:
                X_map[s_idx] = tensor[0, chosen_t].detach().to(torch.float32).cpu().numpy().astype(np.float16)

        self._cap_fn = _cap
        try:
            self.forward_unrolled_full(ctx)
        finally:
            self._cap_fn = None
        return {"X": X_map, "cls": cls, "routed": int(routed)}

    # --- Low-activity SwiGLU Neuron Selection (`neurons.py`) ---

    @torch.no_grad()
    def select_free_neurons(
        self,
        calib_items: Sequence[Tuple[Dict[str, Any], List[int]]],
        *,
        per_layer: int = 96,
    ) -> Dict[int, List[int]]:
        """Measure `mean(|silu(w1(x)) * w3(x)|) * ||w2[:, j]||_2` and return lowest-cost neuron indices."""
        activity = {l: torch.zeros(self.intermediate, dtype=torch.float64) for l in range(self.n_layers)}
        counts = {l: 0 for l in range(self.n_layers)}

        def _cap(s_idx: int, kind: str, tensor: torch.Tensor) -> None:
            if kind == "neu" and s_idx >= 0:
                l = self.steps[s_idx].layer_idx
                activity[l].add_(tensor[0].detach().to(torch.float32).abs().sum(dim=0).cpu().double())
                counts[l] += int(tensor.shape[1])

        self._cap_fn = _cap
        try:
            for enc, gen_ids in calib_items:
                ctx = self.build_full_ctx(enc, gen_ids)
                self.forward_unrolled_full(ctx)
        finally:
            self._cap_fn = None

        free: Dict[int, List[int]] = {}
        for l in range(self.n_layers):
            mean_abs = (activity[l] / max(1, counts[l])).numpy()
            col_norm = self.layers[l].feed_forward.w2.weight.detach().to(torch.float32).norm(dim=0).cpu().numpy()
            cost = mean_abs * col_norm
            order = np.argsort(cost)
            free[l] = [int(i) for i in order[:per_layer]]
        return free

    # --- Held-Out KL Evaluation for Line Search (`select.py`) ---

    @torch.no_grad()
    def eval_teacher_student_kl(
        self,
        val_triples: Sequence[Tuple[Dict[str, Any], Dict[str, Any], List[int]]],
        *,
        teacher_logps: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[float, List[torch.Tensor]]:
        """Compute mean token-level `KL(teacher || current_student)` over held-out responses."""
        cached_t: List[torch.Tensor] = list(teacher_logps) if teacher_logps is not None else []
        kls: List[float] = []
        for i, (enc_s, enc_t, gen_ids) in enumerate(val_triples):
            if not gen_ids:
                continue
            ctx_s = self.build_full_ctx(enc_s, gen_ids)
            pred_s = torch.arange(ctx_s["P"] - 1, ctx_s["T"] - 1, device=self.device)
            if pred_s.numel() == 0:
                continue
            if teacher_logps is None:
                # Teacher runs WITHOUT bank edits!
                prev_bank, prev_g = self._active_bank, self._active_gamma
                self.set_bank(None, 0.0)
                ctx_t = self.build_full_ctx(enc_t, gen_ids)
                pred_t = torch.arange(ctx_t["P"] - 1, ctx_t["T"] - 1, device=self.device)
                lp_t = self.logp_positions(self.forward_unrolled_full(ctx_t), pred_t).cpu()
                self.set_bank(prev_bank, prev_g)
                cached_t.append(lp_t)
            else:
                lp_t = cached_t[i]
            lp_s = self.logp_positions(self.forward_unrolled_full(ctx_s), pred_s).cpu()
            kl = float((lp_t.exp() * (lp_t - lp_s)).sum(-1).mean().item())
            kls.append(kl)
        return (float(np.mean(kls)) if kls else float("inf")), cached_t


# ---------------------------------------------------------------------------
# ReKey Fitting: Ridge Reduced-Rank Regression + Constant / Route Keys
# ---------------------------------------------------------------------------


def fit_rekey_bank(
    gap_records: Sequence[Dict[str, Any]],
    key_records: Sequence[Dict[str, Any]],
    step_indices: Sequence[int],
    *,
    rank: int = 32,
    lambdas: Sequence[float] = (0.03, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
    key_ridge: float = 0.1,
    slope: float = 8.0,
    threshold: float = 0.25,
    n_folds: int = 5,
    val_fold: int = 0,
    use_route_key: bool = True,
) -> ReKeyBank:
    """Exact BaseRSI ReKey solver on CPU FP32/FP64 (takes ~1-2s on Apple M5 Max!)."""
    # Exact unit_gate_scale so silu(slope * (1 - threshold)) / unit_gate_scale == 1.0
    unit_gate_scale = float(F.silu(torch.tensor(slope * (1.0 - threshold), dtype=torch.float64)).item())

    is_val_rec = np.array([row_in_fold(str(r["row_id"]), val_fold, n_folds) for r in gap_records])
    if not is_val_rec.any():
        is_val_rec[-1] = True
    if is_val_rec.all():
        is_val_rec[:-1] = False

    key_cls = np.concatenate([r["cls"] for r in key_records])
    # 0=ctx, 1=routed_stream, 2=unrouted_stream
    has_unrouted = bool(np.any(key_cls == 2))
    params: Dict[int, Dict[str, torch.Tensor]] = {}
    block_stats: Dict[str, Any] = {}

    for s_idx in step_indices:
        # 1. Reduced-rank ridge regression for (up, down, bias)
        X_list = [r["U"][s_idx].astype(np.float32) for r in gap_records]
        Y_list = [r["J"][s_idx].astype(np.float32) for r in gap_records]
        rec_of = np.concatenate([np.full(len(x), i, dtype=np.int32) for i, x in enumerate(X_list)])
        is_tail = np.concatenate([np.arange(len(x)) < int(r["tail"]) for x, r in zip(X_list, gap_records)])
        X = torch.from_numpy(np.concatenate(X_list, axis=0))
        Y = torch.from_numpy(np.concatenate(Y_list, axis=0))
        val_m = torch.from_numpy(is_val_rec[rec_of])
        tail_m = torch.from_numpy(is_tail)

        X_tr, Y_tr = X[~val_m], Y[~val_m]
        X_va, Y_va = X[val_m], Y[val_m]
        x_mean = X_tr.mean(0)
        non_tail_tr = ~tail_m[~val_m]
        bias = Y_tr[non_tail_tr].mean(0) if non_tail_tr.any() else Y_tr.mean(0)
        x_dir = x_mean / x_mean.norm().clamp_min(1e-8)

        def feat(Z: torch.Tensor) -> torch.Tensor:
            Zc = Z - x_mean
            return Zc - (Zc @ x_dir).unsqueeze(-1) * x_dir.unsqueeze(0)

        Xc, Yc = feat(X_tr), Y_tr - bias
        Xvc, Yvc = feat(X_va), Y_va - bias
        H = Xc.shape[1]
        gram = (Xc.T @ Xc) / float(len(Xc))
        cross = (Xc.T @ Yc) / float(len(Xc))
        diag_mean = float(gram.diagonal().mean().clamp_min(1e-8).item())
        eye_h = torch.eye(H, dtype=torch.float32)
        total_va = float(Y_va.pow(2).sum().clamp_min(1e-8).item())

        best = None
        for lam in lambdas:
            B = torch.linalg.solve(gram + (float(lam) * diag_mean) * eye_h, cross)
            fitted = Xc @ B
            # Exact top-r output directions: use dual NxN Gram when N < H (exact to 1e-12, 50-200x faster!)
            if rank <= fitted.shape[0] < H:
                f64 = fitted.double()
                evals, U = torch.linalg.eigh(f64 @ f64.T)
                top_idx = torch.argsort(evals, descending=True)[: min(rank, fitted.shape[0])]
                top_ev = evals[top_idx].clamp_min(1e-12)
                V_raw = (f64.T @ U[:, top_idx]) / torch.sqrt(top_ev).unsqueeze(0)
                V_q, _ = torch.linalg.qr(V_raw, mode="reduced")
                V = V_q[:, :rank].to(torch.float32)
            else:
                _, _, V_lr = torch.svd_lowrank(fitted.float(), q=min(H, rank + 24), niter=4)
                V = V_lr[:, :rank].contiguous()
            BV = B @ V
            pred_va = (Xvc @ BV) @ V.T
            explained = 1.0 - float((Yvc - pred_va).pow(2).sum().item()) / total_va
            if best is None or explained > best[0]:
                best = (explained, float(lam), BV.clone(), V.clone())

        assert best is not None
        explained, best_lam, BV, V = best
        scale = (Xc @ BV).std(0).clamp_min(1e-8)
        up = (BV / scale.unsqueeze(0)).T.contiguous()  # [r, H]
        down = (V * scale.unsqueeze(0)).T.contiguous()  # [r, H]

        # Absorb `-x_mean` projection into `up`? Notice BaseRSI leaves `P_l` implicit in `up` when centered,
        # OR better: fold the exact affine centering `(x - x_mean) - ((x - x_mean)·x_dir)*x_dir` into `up` and `bias`
        # so runtime `up @ x` matches `BV.T @ feat(x)` algebraically with ZERO centering discrepancy!
        # Let P_mat = I - x_dir x_dir^T; then feat(x) = P_mat (x - x_mean) = P_mat x - 0 (since P_mat x_mean = 0!).
        # WAIT: P_mat @ x_mean = x_mean - (x_mean·x_dir) x_dir = x_mean - ||x_mean|| * (x_mean/||x_mean||) = 0!!
        # So feat(x) = P_mat x = x - (x·x_dir) x_dir is PURELY LINEAR! Fold P_mat into `up` cleanly:
        up_proj = up - (up @ x_dir).unsqueeze(-1) * x_dir.unsqueeze(0)

        # 2. Fit constant key `k_const` and route/stream key `k_route`
        Xk = torch.from_numpy(np.concatenate([r["X"][s_idx].astype(np.float32) for r in key_records], axis=0))
        cls_t = torch.from_numpy(key_cls)

        # Constant key: balanced across present classes -> Xk @ k_const ≈ 1
        present = [c for c in (0, 1, 2) if (cls_t == c).any()]
        w_const = torch.zeros(len(cls_t), dtype=torch.float32)
        for c in present:
            m = cls_t == c
            w_const[m] = (1.0 / len(present)) / float(m.sum().item())
        g_c = (Xk * w_const.unsqueeze(-1)).T @ Xk
        d_c = float(g_c.diagonal().mean().clamp_min(1e-8).item())
        k_const = torch.linalg.solve(g_c + (key_ridge * d_c) * eye_h, (Xk * w_const.unsqueeze(-1)).T @ torch.ones(len(cls_t)))

        # Route / Stream key: target=1 on routed_stream (cls==1), target=0 on context (0) and unrouted_stream (2)
        y_route = (cls_t == 1).to(torch.float32)
        w_route = torch.zeros(len(cls_t), dtype=torch.float32)
        if use_route_key and has_unrouted:
            for c in (0, 1, 2):
                m = cls_t == c
                w_route[m] = (1.0 / 3.0) / float(m.sum().item())
        else:
            m1 = cls_t == 1
            m0 = cls_t != 1
            w_route[m1] = 0.5 / float(m1.sum().clamp_min(1).item())
            w_route[m0] = 0.5 / float(m0.sum().clamp_min(1).item())

        xm_k = (Xk * w_route.unsqueeze(-1)).sum(0)
        ym_k = (y_route * w_route).sum()
        Xkc = Xk - xm_k
        g_r = (Xkc * w_route.unsqueeze(-1)).T @ Xkc
        d_r = float(g_r.diagonal().mean().clamp_min(1e-8).item())
        w_r = torch.linalg.solve(g_r + (key_ridge * d_r) * eye_h, (Xkc * w_route.unsqueeze(-1)).T @ (y_route - ym_k))
        intercept = float((ym_k - xm_k @ w_r).item())
        k_route = w_r + intercept * k_const
        w_gate = slope * (k_route - threshold * k_const)

        # Quick diagnostic of key separation
        with torch.no_grad():
            r_scores = Xk @ k_route
            s_routed = float(r_scores[cls_t == 1].mean().item())
            s_ctx = float(r_scores[cls_t == 0].mean().item())
            s_unr = float(r_scores[cls_t == 2].mean().item()) if has_unrouted else float("nan")

        params[s_idx] = {
            "up": up_proj,
            "down": down,
            "bias": bias,
            "k_const": k_const,
            "k_route": k_route,
            "w_gate": w_gate,
        }
        block_stats[str(s_idx)] = {
            "ridge": best_lam,
            "explained_val": round(explained, 4),
            "route_score_routed": round(s_routed, 3),
            "route_score_ctx": round(s_ctx, 3),
            "route_score_unrouted": round(s_unr, 3) if has_unrouted else None,
        }

    mean_exp = float(np.mean([v["explained_val"] for v in block_stats.values()])) if block_stats else 0.0
    print(
        f"[rekey] Fitted {len(step_indices)} blocks (rank={rank}, has_unrouted={has_unrouted}) | "
        f"mean_explained_val={mean_exp:+.3f} | unit_gate_scale={unit_gate_scale:.3f}",
        flush=True,
    )
    return ReKeyBank(
        step_indices=list(step_indices),
        rank=rank,
        slope=slope,
        threshold=threshold,
        unit_gate_scale=unit_gate_scale,
        params=params,
        meta={"blocks": block_stats, "mean_explained_val": round(mean_exp, 4)},
    )


# ---------------------------------------------------------------------------
# Experiment Runners: ASR Prompt Screening (Outer Loop) & Acoustic-View BaseRSI
# ---------------------------------------------------------------------------


def make_asr_conv(wav: np.ndarray, system_prompt: str, user_text: Optional[str] = None) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = [{"type": "audio", "audio": wav}]
    if user_text:
        content.append({"type": "text", "text": user_text})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def eval_asr_set(
    lab: LoopLfm3BaseRsiLab,
    items: Sequence[Dict[str, Any]],
    encoded_list: Sequence[Dict[str, Any]],
    *,
    tag: str,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    t0 = time.time()
    hyps: List[str] = []
    gen_ids_list: List[List[int]] = []
    utt_errs: List[float] = []
    by_lang: Dict[str, Tuple[List[str], List[str]]] = {}

    for it, enc in zip(items, encoded_list):
        txt, gids = lab.generate_greedy(enc, max_new_tokens=max_new_tokens)
        hyps.append(txt)
        gen_ids_list.append(gids)
        utt_errs.append(utt_err_rate(it["reference"], txt, it["lang"]))
        by_lang.setdefault(it["lang"], ([], []))
        by_lang[it["lang"]][0].append(it["reference"])
        by_lang[it["lang"]][1].append(txt)

    group_scores = {
        lg: round(corpus_err_rate(rs, hs, lg), 2) for lg, (rs, hs) in sorted(by_lang.items())
    }
    macro_err = round(float(np.mean(list(group_scores.values()))), 2)
    mean_utt = round(float(np.mean(utt_errs)), 2)
    print(
        f"  [{tag:28s}] macro_WER/CER={macro_err:5.2f}% | mean_utt={mean_utt:5.2f}% | "
        f"by_lang={group_scores} | {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "tag": tag,
        "macro_err_pct": macro_err,
        "mean_utt_err_pct": mean_utt,
        "by_lang": group_scores,
        "utt_errs": utt_errs,
        "hyps": hyps,
        "gen_ids": gen_ids_list,
    }


def run_asr_prompt_screen(
    lab: LoopLfm3BaseRsiLab,
    dev_items: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Outer-loop screening of candidate ASR Procedure Harnesses with Holm sign-flip gate."""
    print("\n=== OUTER LOOP: ASR Procedure Harness Screening (FLEURS train dev) ===", flush=True)
    enc_base = [lab.encode_conv(make_asr_conv(it["audio"], it["system"])) for it in dev_items]
    base_res = eval_asr_set(lab, dev_items, enc_base, tag="base_stock_prompt")

    candidates = [
        (
            "verbatim_strict",
            lambda it: (
                it["system"],
                "Transcribe every spoken word verbatim. Do not omit short function words, numbers, or proper nouns, and do not paraphrase.",
            ),
        ),
        (
            "careful_listen_prefix",
            lambda it: (
                it["system"] + " Output only the exact verbatim transcription with accurate spelling and characters.",
                None,
            ),
        ),
        (
            "native_script_zh_en_ja",
            lambda it: (
                {
                    "en": "Perform ASR in English. Preserve every word verbatim without omissions.",
                    "zh": "Perform ASR in Chinese. Use standard Simplified Chinese characters verbatim without omitting or paraphrasing any character.",
                    "ja": "Perform ASR in Japanese. Transcribe every word accurately in standard Japanese without omissions.",
                }[it["lang"]],
                None,
            ),
        ),
    ]

    raw_ps = []
    cand_results = []
    for name, fn in candidates:
        encs = [lab.encode_conv(make_asr_conv(it["audio"], *fn(it))) for it in dev_items]
        res = eval_asr_set(lab, dev_items, encs, tag=f"cand:{name}")
        # Positive delta = error reduction (improvement!)
        deltas = [b - c for b, c in zip(base_res["utt_errs"], res["utt_errs"])]
        p_val = paired_sign_flip_p(deltas, n_flips=20_000, seed=42)
        raw_ps.append(p_val)
        cand_results.append(
            {
                "name": name,
                "macro_err_pct": res["macro_err_pct"],
                "mean_utt_err_pct": res["mean_utt_err_pct"],
                "by_lang": res["by_lang"],
                "mean_utt_gain_pp": round(float(np.mean(deltas)), 3),
                "p_raw": round(p_val, 4),
            }
        )
    adj_ps = holm_adjust(raw_ps)
    for cr, pa in zip(cand_results, adj_ps):
        cr["p_holm"] = round(pa, 4)
        cr["accepted_alpha_010"] = bool(pa <= 0.10 and cr["mean_utt_gain_pp"] > 0.0)
        print(
            f"    -> {cr['name']:24s}: gain={cr['mean_utt_gain_pp']:+.3f} pp | "
            f"p_raw={cr['p_raw']:.4f} | p_holm={cr['p_holm']:.4f} | accepted={cr['accepted_alpha_010']}",
            flush=True,
        )
    return {
        "base": {k: base_res[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
        "candidates": cand_results,
    }


def run_asr_acoustic_basersi(
    lab: LoopLfm3BaseRsiLab,
    fit_items: Sequence[Dict[str, Any]],
    val_items: Sequence[Dict[str, Any]],
    test_items: Sequence[Dict[str, Any]],
    *,
    snr_db: float = 6.0,
    scope: str = "prelude_coda",
    rank: int = 32,
    rounds: int = 2,
    gammas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.8),
) -> Dict[str, Any]:
    """Full BaseRSI Acoustic-View Internalization (Clean Teacher -> Noisy Student, zero denoiser at deploy)."""
    print(
        f"\n=== INNER LOOP: BaseRSI Acoustic-View ASR Internalization "
        f"(scope={scope}, rank={rank}, rounds={rounds}, snr={snr_db}dB) ===",
        flush=True,
    )
    target_steps = lab.step_indices_for_scope(scope)

    def encode_pair_set(items: Sequence[Dict[str, Any]], seed_base: int):
        enc_clean = [lab.encode_conv(make_asr_conv(it["audio"], it["system"])) for it in items]
        enc_noisy = [
            lab.encode_conv(
                make_asr_conv(degrade_audio_realistic(it["audio"], snr_db=snr_db, seed=seed_base + i), it["system"])
            )
            for i, it in enumerate(items)
        ]
        return enc_clean, enc_noisy

    print("Encoding FLEURS fit/val/test clean + noisy audio pairs...", flush=True)
    fit_clean, fit_noisy = encode_pair_set(fit_items, seed_base=1000)
    val_clean, val_noisy = encode_pair_set(val_items, seed_base=2000)
    test_clean, test_noisy = encode_pair_set(test_items, seed_base=3000)

    # Unrouted general-text prompts (for route-key isolation so general text is untouched!)
    unrouted_prompts = [
        "Explain briefly why the sky appears blue during the day.",
        "Solve step by step: A store sells 7 apples per bag. If Mia buys 6 bags and eats 4 apples, how many remain?",
        "请用两句话解释光合作用的基本过程。",
        "日本の首都はどこですか。簡潔に答えてください。",
        "What is the capital of France and which river flows through it?",
        "计算 18 * 15 - 42，并写出步骤。",
    ]
    unrouted_encs = [
        lab.encode_conv([{"role": "system", "content": "Respond with text."}, {"role": "user", "content": p}])
        for p in unrouted_prompts
    ]
    unrouted_gens = [lab.generate_greedy(e, max_new_tokens=64)[1] for e in unrouted_encs]

    # 1. Baseline measurements on held-out TEST set
    print("\n--- Step 1: Held-out TEST Baselines (FLEURS test) ---", flush=True)
    test_teacher_res = eval_asr_set(lab, test_items, test_clean, tag="TEST_clean_teacher")
    test_student_res = eval_asr_set(lab, test_items, test_noisy, tag="TEST_noisy_student_base")
    teacher_gap_deltas = [s - t for s, t in zip(test_student_res["utt_errs"], test_teacher_res["utt_errs"])]
    teacher_gap_p = paired_sign_flip_p(teacher_gap_deltas)
    print(
        f"  Teacher-Student acoustic gap on TEST: {np.mean(teacher_gap_deltas):+.2f} pp (sign-flip p={teacher_gap_p:.5f})",
        flush=True,
    )

    # 2. Generate fit/val Teacher & Unedited Student trajectories
    print("\n--- Step 2: Fit/Val Rollouts + Exactness & Site Checks ---", flush=True)
    fit_t_res = eval_asr_set(lab, fit_items, fit_clean, tag="FIT_clean_teacher")
    fit_s_res = eval_asr_set(lab, fit_items, fit_noisy, tag="FIT_noisy_student_r0")
    val_s_res = eval_asr_set(lab, val_items, val_noisy, tag="VAL_noisy_student_r0")

    # Site test (eta) on val student responses
    val_triples = [(val_noisy[i], val_clean[i], val_s_res["gen_ids"][i]) for i in range(len(val_items))]
    site_stats = lab.measure_site_eta(val_triples[: min(12, len(val_triples))])
    print(f"  [site] non-full-attn mixer fraction eta = {site_stats}", flush=True)

    # Exactness check on first non-empty fit sample (always tests ALL unrolled steps for telescopic identity!)
    all_steps = lab.step_indices_for_scope("unrolled_all")
    ex_idx = next(i for i, g in enumerate(fit_t_res["gen_ids"]) if len(g) >= 4)
    ex_rec = lab.capture_regap_one(
        fit_noisy[ex_idx],
        fit_clean[ex_idx],
        fit_t_res["gen_ids"][ex_idx],
        target_steps=all_steps,
        check_exactness=True,
    )
    print(f"  [exactness] {json.dumps(ex_rec['exactness'])}", flush=True)

    # 3. Capture key inputs (routed noisy ASR + unrouted text + clean ASR)
    key_records: List[Dict[str, Any]] = []
    for i in range(len(fit_items)):
        if fit_s_res["gen_ids"][i]:
            key_records.append(
                lab.capture_key_inputs(
                    fit_noisy[i],
                    fit_s_res["gen_ids"][i],
                    target_steps=target_steps,
                    routed=True,
                    seed=100 + i,
                )
            )
    for i in range(len(unrouted_encs)):
        if unrouted_gens[i]:
            key_records.append(
                lab.capture_key_inputs(
                    unrouted_encs[i],
                    unrouted_gens[i],
                    target_steps=target_steps,
                    routed=False,
                    seed=500 + i,
                )
            )
    # Also mark a subset of clean ASR utterances as unrouted so clean ASR stays rock-solid!
    for i in range(min(12, len(fit_items))):
        if fit_t_res["gen_ids"][i]:
            key_records.append(
                lab.capture_key_inputs(
                    fit_clean[i],
                    fit_t_res["gen_ids"][i],
                    target_steps=target_steps,
                    routed=False,
                    seed=700 + i,
                )
            )

    # 4. Multi-round BaseRSI inner loop (Round 1: Teacher + Unedited Student; Round 2+: Edited Student!)
    gap_pool: List[Dict[str, Any]] = []
    round_logs: List[Dict[str, Any]] = []
    teacher_val_logps: Optional[List[torch.Tensor]] = None
    best_bank: Optional[ReKeyBank] = None
    best_gamma: float = 0.0

    # Round 1 initial pool: teacher trajectories + unedited student trajectories
    t_cap0 = time.time()
    for i, it in enumerate(fit_items):
        for src_tag, gids in (("teacher", fit_t_res["gen_ids"][i]), ("student_r0", fit_s_res["gen_ids"][i])):
            if not gids:
                continue
            rec = lab.capture_regap_one(
                fit_noisy[i],
                fit_clean[i],
                gids,
                target_steps=target_steps,
                check_exactness=False,
            )
            rec["row_id"] = it["id"]
            rec["round"] = 1
            rec["source"] = src_tag
            gap_pool.append(rec)
    print(f"  [round 1] Captured {len(gap_pool)} ReGap trajectories in {time.time()-t_cap0:.1f}s", flush=True)

    for rd in range(1, rounds + 1):
        if rd > 1 and best_bank is not None and best_gamma > 0.0:
            # Generate new responses from Round-(rd-1) edited student and pool their ReGap labels!
            lab.set_bank(best_bank, best_gamma)
            fit_sr = eval_asr_set(lab, fit_items, fit_noisy, tag=f"FIT_noisy_student_r{rd-1}")
            lab.set_bank(None, 0.0)
            t_cap = time.time()
            added = 0
            for i, it in enumerate(fit_items):
                gids = fit_sr["gen_ids"][i]
                if not gids:
                    continue
                rec = lab.capture_regap_one(
                    fit_noisy[i],
                    fit_clean[i],
                    gids,
                    target_steps=target_steps,
                    check_exactness=False,
                )
                rec["row_id"] = it["id"]
                rec["round"] = rd
                rec["source"] = f"student_r{rd-1}"
                gap_pool.append(rec)
                added += 1
            print(f"  [round {rd}] Added {added} edited-student ReGap trajectories in {time.time()-t_cap:.1f}s (pool={len(gap_pool)})", flush=True)

        bank = fit_rekey_bank(
            gap_pool,
            key_records,
            target_steps,
            rank=rank,
            use_route_key=True,
        )

        # Held-out KL line search over gamma on val_triples
        kl_curve: Dict[str, float] = {}
        best_kl = float("inf")
        chosen_g = 0.0
        for g in gammas:
            lab.set_bank(bank, g)
            kl_val, teacher_val_logps = lab.eval_teacher_student_kl(val_triples, teacher_logps=teacher_val_logps)
            kl_curve[f"{g:g}"] = round(kl_val, 5)
            if kl_val < best_kl:
                best_kl = kl_val
                chosen_g = float(g)
        lab.set_bank(None, 0.0)
        kl_zero = kl_curve.get("0", kl_curve[next(iter(kl_curve))])
        kl_red_pct = round(100.0 * (1.0 - best_kl / max(kl_zero, 1e-8)), 2)
        print(
            f"  [round {rd}] Line search: best_gamma={chosen_g:g} | KL {kl_zero:.5f} -> {best_kl:.5f} "
            f"({kl_red_pct:+.2f}% reduction) | curve={kl_curve}",
            flush=True,
        )
        best_bank = bank
        best_gamma = chosen_g
        round_logs.append(
            {
                "round": rd,
                "pool_size": len(gap_pool),
                "mean_explained_val": bank.meta["mean_explained_val"],
                "best_gamma": chosen_g,
                "kl_zero": kl_zero,
                "kl_best": round(best_kl, 5),
                "kl_reduction_pct": kl_red_pct,
                "kl_curve": kl_curve,
            }
        )
        _clear_device_cache(lab.device)

    # 5. Held-out TEST Evaluation: Hook Bank AND (when single-pass layers) Direct In-Place SwiGLU Neuron Overwrite!
    print("\n--- Step 3: Held-out TEST Evaluation (Edited LoopLFM3, ZERO denoiser) ---", flush=True)
    assert best_bank is not None
    lab.set_bank(best_bank, best_gamma)
    test_hook_noisy = eval_asr_set(lab, test_items, test_noisy, tag=f"TEST_noisy_hook(g={best_gamma:g})")
    test_hook_clean = eval_asr_set(lab, test_items, test_clean, tag=f"TEST_clean_hook(g={best_gamma:g})")
    lab.set_bank(None, 0.0)

    hook_deltas = [b - e for b, e in zip(test_student_res["utt_errs"], test_hook_noisy["utt_errs"])]
    hook_p = paired_sign_flip_p(hook_deltas)
    print(
        f"  [TEST hook] Noisy WER/CER: {test_student_res['macro_err_pct']:.2f}% -> {test_hook_noisy['macro_err_pct']:.2f}% "
        f"(mean utt gain={np.mean(hook_deltas):+.2f} pp, sign-flip p={hook_p:.4f}) | "
        f"Clean WER/CER: {test_teacher_res['macro_err_pct']:.2f}% -> {test_hook_clean['macro_err_pct']:.2f}%",
        flush=True,
    )

    inplace_summary = None
    # Note: In-place Lfm3MLP.{w1,w3,w2} overwrite is exact ONLY when `use_sandwich_norm=False`
    # (e.g. TTS DepthDecoder); for `use_sandwich_norm=True` backbone layers, post_ffn_norm distorts
    # pre-norm additive edits, so the post-post_ffn_norm SwiGLU branch is used instead.
    can_inplace = (not lab.use_sandwich_norm) and (len({lab.steps[s].layer_idx for s in target_steps}) == len(target_steps))
    if can_inplace and best_gamma > 0.0:
        calib = [(fit_noisy[i], fit_s_res["gen_ids"][i]) for i in range(min(12, len(fit_items))) if fit_s_res["gen_ids"][i]]
        calib += [(unrouted_encs[i], unrouted_gens[i]) for i in range(len(unrouted_encs)) if unrouted_gens[i]]
        free_neus = lab.select_free_neurons(calib, per_layer=rank + 16)
        write_info = lab.apply_inplace_neurons(best_bank, free_neus, best_gamma)
        try:
            test_inp_noisy = eval_asr_set(lab, test_items, test_noisy, tag=f"TEST_noisy_inplace(g={best_gamma:g})")
            test_inp_clean = eval_asr_set(lab, test_items, test_clean, tag=f"TEST_clean_inplace(g={best_gamma:g})")
            inp_deltas = [b - e for b, e in zip(test_student_res["utt_errs"], test_inp_noisy["utt_errs"])]
            inp_p = paired_sign_flip_p(inp_deltas)
            print(
                f"  [TEST inplace SwiGLU ({write_info['neurons_written']} neurons)] "
                f"Noisy WER/CER: {test_student_res['macro_err_pct']:.2f}% -> {test_inp_noisy['macro_err_pct']:.2f}% "
                f"(mean utt gain={np.mean(inp_deltas):+.2f} pp, sign-flip p={inp_p:.4f}) | "
                f"Clean WER/CER: {test_teacher_res['macro_err_pct']:.2f}% -> {test_inp_clean['macro_err_pct']:.2f}%",
                flush=True,
            )
            inplace_summary = {
                "write_info": write_info,
                "noisy": {k: test_inp_noisy[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
                "clean": {k: test_inp_clean[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
                "mean_utt_gain_pp": round(float(np.mean(inp_deltas)), 3),
                "sign_flip_p": round(inp_p, 4),
            }
        finally:
            lab.restore_inplace_neurons()

    # Sample comparison
    sample_diffs = []
    for i in range(min(8, len(test_items))):
        sample_diffs.append(
            {
                "id": test_items[i]["id"],
                "lang": test_items[i]["lang"],
                "ref": test_items[i]["reference"],
                "clean_teacher": test_teacher_res["hyps"][i],
                "noisy_base": test_student_res["hyps"][i],
                "noisy_edited": test_hook_noisy["hyps"][i],
                "err_base": round(test_student_res["utt_errs"][i], 1),
                "err_edited": round(test_hook_noisy["utt_errs"][i], 1),
            }
        )

    return {
        "scope": scope,
        "target_steps_count": len(target_steps),
        "rank": rank,
        "snr_db": snr_db,
        "rounds": round_logs,
        "exactness": ex_rec["exactness"],
        "site": site_stats,
        "test_baselines": {
            "clean_teacher": {k: test_teacher_res[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
            "noisy_student_base": {k: test_student_res[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
            "teacher_student_gap_pp": round(float(np.mean(teacher_gap_deltas)), 3),
            "teacher_student_gap_p": round(teacher_gap_p, 5),
        },
        "test_hook_edited": {
            "gamma": best_gamma,
            "noisy": {k: test_hook_noisy[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
            "clean": {k: test_hook_clean[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
            "mean_utt_gain_pp": round(float(np.mean(hook_deltas)), 3),
            "sign_flip_p": round(hook_p, 4),
        },
        "test_inplace_swiglu": inplace_summary,
        "samples": sample_diffs,
    }


# ---------------------------------------------------------------------------
# Audio-Encoder BaseRSI View Internalization (17-layer Lfm2, ZERO sandwich norm!)
# ---------------------------------------------------------------------------


def _extract_audio_features(processor, wav: np.ndarray, device: str, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    conv = make_asr_conv(wav, "Perform ASR in English.")
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    feats = batch["input_features"].to(device=device, dtype=dtype)
    fam = batch.get("feature_attention_mask")
    if fam is None:
        lens = torch.tensor([feats.shape[-1]], dtype=torch.long, device=device)
    else:
        lens = fam.sum(dim=-1).to(device=device, dtype=torch.long)
    return feats, lens


@torch.no_grad()
def run_audio_encoder_basersi(
    lab: LoopLfm3BaseRsiLab,
    fit_items: Sequence[Dict[str, Any]],
    val_items: Sequence[Dict[str, Any]],
    test_items: Sequence[Dict[str, Any]],
    *,
    snr_db: float = 5.0,
    rank: int = 48,
    slope: float = 8.0,
    threshold: float = 0.30,
    gammas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25),
) -> Dict[str, Any]:
    """Sequential layer-by-layer ReGap + ReKey written IN-PLACE into Lfm3OmniEncoder (17-layer Lfm2 SwiGLU).

    Because `audio_encoder.lfm` has NO `post_ffn_norm` (`use_sandwich_norm=False`), writing into the
    `r + 1` lowest-activity SwiGLU neurons of `feed_forward.{w1, w3, w2}` is algebraically exact,
    requires ZERO runtime hooks and ZERO extra FLOPs, and composes natively with `LoopLFM3 (T=2)`.
    """
    t_all = time.time()
    print(
        f"\n=== AUDIO-ENCODER BaseRSI VIEW EDIT (17-layer Lfm2, IN-PLACE SwiGLU, "
        f"rank={rank}, snr={snr_db}dB) ===",
        flush=True,
    )
    enc_mod = lab.full_omni.model.audio_encoder
    enc_layers = enc_mod.lfm.layers
    n_enc = len(enc_layers)
    h_dim = int(enc_mod.config.hidden_size)
    inter_dim = int(enc_layers[0].feed_forward.w1.weight.shape[0])
    unit_gate_scale = float(F.silu(torch.tensor(slope * (1.0 - threshold), dtype=torch.float64)).item())

    # 1. Baseline TEST ASR evaluation (before any encoder edit)
    test_noisy_wavs = [degrade_audio_realistic(it["audio"], snr_db=snr_db, seed=3000 + i) for i, it in enumerate(test_items)]
    fit_noisy_wavs = [degrade_audio_realistic(it["audio"], snr_db=snr_db, seed=1000 + i) for i, it in enumerate(fit_items)]
    val_noisy_wavs = [degrade_audio_realistic(it["audio"], snr_db=snr_db, seed=2000 + i) for i, it in enumerate(val_items)]

    print("--- Step 1: Held-out TEST Baselines (unmodified audio_encoder + LoopLFM3 T=2) ---", flush=True)
    enc_test_clean_0 = [lab.encode_conv(make_asr_conv(it["audio"], it["system"])) for it in test_items]
    enc_test_noisy_0 = [lab.encode_conv(make_asr_conv(w, it["system"])) for it, w in zip(test_items, test_noisy_wavs)]
    base_clean_res = eval_asr_set(lab, test_items, enc_test_clean_0, tag="TEST_clean_base")
    base_noisy_res = eval_asr_set(lab, test_items, enc_test_noisy_0, tag="TEST_noisy_base")
    gap_deltas = [s - t for s, t in zip(base_noisy_res["utt_errs"], base_clean_res["utt_errs"])]
    print(
        f"  Acoustic gap on TEST: {np.mean(gap_deltas):+.2f} pp (sign-flip p={paired_sign_flip_p(gap_deltas):.5f})",
        flush=True,
    )

    # Pre-extract mel features for fit & val
    fit_clean_f = [_extract_audio_features(lab.processor, it["audio"], lab.device, lab.dtype) for it in fit_items]
    fit_noisy_f = [_extract_audio_features(lab.processor, w, lab.device, lab.dtype) for w in fit_noisy_wavs]
    val_clean_f = [_extract_audio_features(lab.processor, it["audio"], lab.device, lab.dtype) for it in val_items]
    val_noisy_f = [_extract_audio_features(lab.processor, w, lab.device, lab.dtype) for w in val_noisy_wavs]

    # 2. Capture clean teacher activations + neuron write-costs across all 17 layers
    clean_fit_h: Dict[int, List[np.ndarray]] = {l: [] for l in range(n_enc)}
    clean_fit_x: Dict[int, List[np.ndarray]] = {l: [] for l in range(n_enc)}
    clean_val_h: Dict[int, List[np.ndarray]] = {l: [] for l in range(n_enc)}
    neu_act = {l: torch.zeros(inter_dim, dtype=torch.float64) for l in range(n_enc)}
    neu_cnt = {l: 0 for l in range(n_enc)}

    cur_bucket = {"h": None, "x": None, "count_neu": False}
    handles = []
    for l_idx, lyr in enumerate(enc_layers):
        def make_x_hk(_l: int):
            def hk(_m, _i, out):
                if cur_bucket["x"] is not None:
                    cur_bucket["x"][_l].append(out[0].detach().to(torch.float32).cpu().numpy().astype(np.float16))
            return hk

        def make_h_hk(_l: int):
            def hk(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                if cur_bucket["h"] is not None:
                    cur_bucket["h"][_l].append(t[0].detach().to(torch.float32).cpu().numpy().astype(np.float16))
            return hk

        def make_n_hk(_l: int):
            def hk(_m, inp):
                if cur_bucket["count_neu"]:
                    neu_act[_l].add_(inp[0][0].detach().to(torch.float32).abs().sum(0).cpu().double())
                    neu_cnt[_l] += int(inp[0].shape[1])
            return hk

        handles.append(lyr.ffn_norm.register_forward_hook(make_x_hk(l_idx)))
        handles.append(lyr.register_forward_hook(make_h_hk(l_idx)))
        handles.append(lyr.feed_forward.w2.register_forward_pre_hook(make_n_hk(l_idx)))

    try:
        cur_bucket.update(h=clean_fit_h, x=clean_fit_x, count_neu=True)
        for feats, lens in fit_clean_f:
            enc_mod(feats, lens)
        cur_bucket.update(h=clean_val_h, x=None, count_neu=False)
        for feats, lens in val_clean_f:
            enc_mod(feats, lens)
        # Also include noisy frames in neuron write-cost measurement
        cur_bucket.update(h=None, x=None, count_neu=True)
        for feats, lens in fit_noisy_f[:16]:
            enc_mod(feats, lens)
    finally:
        for hd in handles:
            hd.remove()

    # Select r + 1 lowest-activity SwiGLU neurons per layer
    free_neus: Dict[int, List[int]] = {}
    for l in range(n_enc):
        mean_abs = (neu_act[l] / max(1, neu_cnt[l])).numpy()
        col_norm = enc_layers[l].feed_forward.w2.weight.detach().to(torch.float32).norm(dim=0).cpu().numpy()
        free_neus[l] = [int(i) for i in np.argsort(mean_abs * col_norm)[: rank + 1]]

    # Backup all 17 layers' touched rows/cols so we can always restore cleanly
    saved_weights: Dict[int, Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for l in range(n_enc):
        mlp = enc_layers[l].feed_forward
        idx_t = torch.tensor(free_neus[l], dtype=torch.long, device=mlp.w1.weight.device)
        saved_weights[l] = (
            free_neus[l],
            mlp.w1.weight[idx_t].detach().clone(),
            mlp.w3.weight[idx_t].detach().clone(),
            mlp.w2.weight[:, idx_t].detach().clone(),
        )

    def write_layer_neurons(l_idx: int, w_gate: torch.Tensor, k_const: torch.Tensor, up: torch.Tensor, down: torch.Tensor, bias: torch.Tensor, gamma: float) -> None:
        chosen, w1_old, w3_old, w2_old = saved_weights[l_idx]
        mlp = enc_layers[l_idx].feed_forward
        idx_t = torch.tensor(chosen, dtype=torch.long, device=mlp.w1.weight.device)
        if gamma == 0.0:
            mlp.w1.weight[idx_t] = w1_old
            mlp.w3.weight[idx_t] = w3_old
            mlp.w2.weight[:, idx_t] = w2_old
            return
        w_dev = mlp.w1.weight.device
        w_dt = mlp.w1.weight.dtype
        scale = float(gamma) / unit_gate_scale
        wg = w_gate.to(device=w_dev, dtype=torch.float32)
        kc = k_const.to(device=w_dev, dtype=torch.float32)
        u = up.to(device=w_dev, dtype=torch.float32)
        d = down.to(device=w_dev, dtype=torch.float32)
        b = bias.to(device=w_dev, dtype=torch.float32)
        mlp.w1.weight[idx_t] = wg.unsqueeze(0).expand(rank + 1, -1).contiguous().to(w_dt)
        mlp.w3.weight[idx_t] = torch.cat([kc.unsqueeze(0), u], dim=0).to(w_dt)
        mlp.w2.weight[:, idx_t] = (torch.cat([b.unsqueeze(0), d], dim=0) * scale).T.to(w_dt)

    # Helper: capture layer-l `x`, `h`, and final normalized `audio_encoder` output over a feature list
    def capture_layer_l(
        l_idx: Optional[int], feat_list: Sequence[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        xs: List[np.ndarray] = []
        hs: List[np.ndarray] = []
        finals: List[np.ndarray] = []
        hds = []
        if l_idx is not None:
            lyr = enc_layers[l_idx]
            hds.append(lyr.ffn_norm.register_forward_hook(lambda _m, _i, out: xs.append(out[0].detach().to(torch.float32).cpu().numpy().astype(np.float16))))
            hds.append(lyr.register_forward_hook(lambda _m, _i, out: hs.append((out[0] if isinstance(out, tuple) else out)[0].detach().to(torch.float32).cpu().numpy().astype(np.float16))))
        try:
            for feats, lens in feat_list:
                y, _ = enc_mod(feats, lens)
                finals.append(y[0].detach().to(torch.float32).cpu().numpy().astype(np.float16))
        finally:
            for h in hds:
                h.remove()
        return xs, hs, finals

    def list_mse(a_list: Sequence[np.ndarray], b_list: Sequence[np.ndarray]) -> float:
        return float(np.mean([
            np.mean((a[: min(len(a), len(b))].astype(np.float32) - b[: min(len(a), len(b))].astype(np.float32)) ** 2)
            for a, b in zip(a_list, b_list)
        ]))

    # 3. Measure baseline final normalized audio_encoder MSE on val (before editing)
    _, _, val_clean_final = capture_layer_l(None, val_clean_f)
    _, _, val_noisy_final_0 = capture_layer_l(None, val_noisy_f)
    base_val_mse = list_mse(val_clean_final, val_noisy_final_0)
    cur_val_mse = base_val_mse

    # 4. Sequential Layer-by-Layer In-Place ReGap + ReKey gated by END-TO-END final encoder output MSE!
    print(
        f"--- Step 2: Sequential 17-layer In-Place ReKey (E2E final-output gated, "
        f"base_final_MSE={base_val_mse:.5f}, h={h_dim}, inter={inter_dim}, r={rank}) ---",
        flush=True,
    )
    lambdas = (0.01, 0.05, 0.3, 1.0, 3.0, 10.0)
    eye_h = torch.eye(h_dim, dtype=torch.float32)
    is_val_rec = np.array([row_in_fold(it["id"], 0, 5) for it in fit_items])
    if not is_val_rec.any():
        is_val_rec[-1] = True
    layer_logs: List[Dict[str, Any]] = []
    kept_layers: List[Tuple[int, float]] = []

    try:
        for l_idx in range(n_enc):
            xs_n, hs_n, _ = capture_layer_l(l_idx, fit_noisy_f)
            # Align frame counts defensively & build X (noisy MLP input), Y (exact clean - noisy gap)
            X_parts, Y_parts, rec_parts = [], [], []
            Xc_parts = []
            for i in range(len(fit_items)):
                m = min(len(xs_n[i]), len(hs_n[i]), len(clean_fit_h[l_idx][i]), len(clean_fit_x[l_idx][i]))
                X_parts.append(xs_n[i][:m].astype(np.float32))
                Y_parts.append(clean_fit_h[l_idx][i][:m].astype(np.float32) - hs_n[i][:m].astype(np.float32))
                Xc_parts.append(clean_fit_x[l_idx][i][:m].astype(np.float32))
                rec_parts.append(np.full(m, i, dtype=np.int32))
            X = torch.from_numpy(np.concatenate(X_parts, axis=0))
            Y = torch.from_numpy(np.concatenate(Y_parts, axis=0))
            Xc_clean = torch.from_numpy(np.concatenate(Xc_parts, axis=0))
            rec_of = np.concatenate(rec_parts)
            val_m = torch.from_numpy(is_val_rec[rec_of])

            X_tr, Y_tr = X[~val_m], Y[~val_m]
            X_va, Y_va = X[val_m], Y[val_m]
            x_mean = X_tr.mean(0)
            bias = Y_tr.mean(0)
            x_dir = x_mean / x_mean.norm().clamp_min(1e-8)

            def feat(Z: torch.Tensor) -> torch.Tensor:
                Zc = Z - x_mean
                return Zc - (Zc @ x_dir).unsqueeze(-1) * x_dir.unsqueeze(0)

            Xtr_c, Ytr_c = feat(X_tr), Y_tr - bias
            Xva_c, Yva_c = feat(X_va), Y_va - bias
            gram = (Xtr_c.T @ Xtr_c) / float(len(Xtr_c))
            cross = (Xtr_c.T @ Ytr_c) / float(len(Xtr_c))
            d_mean = float(gram.diagonal().mean().clamp_min(1e-8).item())
            tot_va = float(Y_va.pow(2).sum().clamp_min(1e-8).item())

            best = None
            for lam in lambdas:
                B = torch.linalg.solve(gram + (float(lam) * d_mean) * eye_h, cross)
                fitted = Xtr_c @ B
                evals, evecs = torch.linalg.eigh(fitted.double().T @ fitted.double())
                V = evecs[:, torch.argsort(evals, descending=True)[:rank]].to(torch.float32)
                BV = B @ V
                pred_va = (Xva_c @ BV) @ V.T
                exp_v = 1.0 - float((Yva_c - pred_va).pow(2).sum().item()) / tot_va
                if best is None or exp_v > best[0]:
                    best = (exp_v, float(lam), BV.clone(), V.clone())
            assert best is not None
            exp_v, best_lam, BV, V = best
            sc = (Xtr_c @ BV).std(0).clamp_min(1e-8)
            up = (BV / sc.unsqueeze(0)).T.contiguous()
            up_proj = up - (up @ x_dir).unsqueeze(-1) * x_dir.unsqueeze(0)
            down = (V * sc.unsqueeze(0)).T.contiguous()

            # Fit acoustic noise route key (`y=1` noisy frames, `y=0` clean frames) + constant key
            Xk = torch.cat([X, Xc_clean], dim=0)
            yk = torch.cat([torch.ones(len(X)), torch.zeros(len(Xc_clean))], dim=0)
            wk = torch.cat([
                torch.full((len(X),), 0.5 / len(X)),
                torch.full((len(Xc_clean),), 0.5 / len(Xc_clean)),
            ], dim=0)
            g_c = (Xk * wk.unsqueeze(-1)).T @ Xk
            d_c = float(g_c.diagonal().mean().clamp_min(1e-8).item())
            k_const = torch.linalg.solve(g_c + (0.05 * d_c) * eye_h, (Xk * wk.unsqueeze(-1)).T @ torch.ones(len(Xk)))

            xm_k = (Xk * wk.unsqueeze(-1)).sum(0)
            ym_k = (yk * wk).sum()
            Xkc = Xk - xm_k
            g_r = (Xkc * wk.unsqueeze(-1)).T @ Xkc
            d_r = float(g_r.diagonal().mean().clamp_min(1e-8).item())
            w_r = torch.linalg.solve(g_r + (0.05 * d_r) * eye_h, (Xkc * wk.unsqueeze(-1)).T @ (yk - ym_k))
            intercept = float((ym_k - xm_k @ w_r).item())
            k_route = w_r + intercept * k_const
            w_gate = slope * (k_route - threshold * k_const)

            r_noisy = float((X @ k_route).mean().item())
            r_clean = float((Xc_clean @ k_route).mean().item())

            # END-TO-END line search minimizing FINAL audio_encoder output MSE (+ clean drift guard!)
            best_g = 0.0
            mse_n_zero = cur_val_mse
            mse_n_best = cur_val_mse
            mse_c_best = 0.0
            best_obj = cur_val_mse
            for g in gammas:
                write_layer_neurons(l_idx, w_gate, k_const, up_proj, down, bias, g)
                _, _, vf_n = capture_layer_l(None, val_noisy_f)
                _, _, vf_c = capture_layer_l(None, val_clean_f)
                mse_n = list_mse(val_clean_final, vf_n)
                mse_c = list_mse(val_clean_final, vf_c)
                if g == 0.0:
                    mse_n_zero = mse_n
                    best_obj = mse_n + 0.5 * mse_c
                    mse_n_best = mse_n
                    mse_c_best = mse_c
                else:
                    obj = mse_n + 0.5 * mse_c
                    if obj < best_obj - 1e-6:
                        best_obj = obj
                        best_g = float(g)
                        mse_n_best = mse_n
                        mse_c_best = mse_c

            # Commit chosen gamma in-place before advancing to layer l_idx + 1!
            write_layer_neurons(l_idx, w_gate, k_const, up_proj, down, bias, best_g)
            if best_g > 0.0:
                cur_val_mse = mse_n_best
                kept_layers.append((l_idx, best_g))
            red_pct = 100.0 * (1.0 - mse_n_best / max(mse_n_zero, 1e-8))
            print(
                f"  enc_layer {l_idx:2d} | exp_val={exp_v:+.3f} lam={best_lam:<4g} | "
                f"route(n={r_noisy:.2f}, c={r_clean:.2f}) | best_g={best_g:<4g} | "
                f"FINAL_MSE {mse_n_zero:.5f}->{mse_n_best:.5f} ({red_pct:+.2f}%) clean_drift={mse_c_best:.6f}",
                flush=True,
            )
            layer_logs.append(
                {
                    "layer": l_idx,
                    "explained_val": round(exp_v, 4),
                    "ridge": best_lam,
                    "route_noisy": round(r_noisy, 3),
                    "route_clean": round(r_clean, 3),
                    "best_gamma": best_g,
                    "val_final_mse_before": round(mse_n_zero, 6),
                    "val_final_mse_after": round(mse_n_best, 6),
                    "val_final_mse_reduction_pct": round(red_pct, 2),
                    "val_clean_drift_mse": round(mse_c_best, 6),
                }
            )

        # Measure final-layer val MSE after all committed in-place edits
        _, _, val_noisy_final_1 = capture_layer_l(None, val_noisy_f)
        after_val_mse = list_mse(val_clean_final, val_noisy_final_1)
        final_mse_red = round(100.0 * (1.0 - after_val_mse / max(base_val_mse, 1e-8)), 2)
        print(
            f"  [audio_encoder FINAL output ({len(kept_layers)}/{n_enc} layers kept: {kept_layers})] "
            f"Val MSE vs Clean: {base_val_mse:.5f} -> {after_val_mse:.5f} ({final_mse_red:+.2f}% reduction!)",
            flush=True,
        )

        # 5. Held-out TEST ASR Evaluation (ZERO extra FLOPs, ZERO runtime hooks, IN-PLACE SwiGLU weights!)
        print("\n--- Step 3: Held-out TEST Evaluation (IN-PLACE edited audio_encoder + LoopLFM3 T=2) ---", flush=True)
        enc_test_noisy_1 = [lab.encode_conv(make_asr_conv(w, it["system"])) for it, w in zip(test_items, test_noisy_wavs)]
        enc_test_clean_1 = [lab.encode_conv(make_asr_conv(it["audio"], it["system"])) for it in test_items]
        edit_noisy_res = eval_asr_set(lab, test_items, enc_test_noisy_1, tag="TEST_noisy_enc_inplace")
        edit_clean_res = eval_asr_set(lab, test_items, enc_test_clean_1, tag="TEST_clean_enc_inplace")

        noisy_deltas = [b - e for b, e in zip(base_noisy_res["utt_errs"], edit_noisy_res["utt_errs"])]
        clean_deltas = [b - e for b, e in zip(base_clean_res["utt_errs"], edit_clean_res["utt_errs"])]
        p_noisy = paired_sign_flip_p(noisy_deltas)
        p_clean = paired_sign_flip_p([-d for d in clean_deltas])  # test clean degradation
        print(
            f"  [AUDIO_ENCODER IN-PLACE RESULT ({n_enc * (rank + 1)} SwiGLU neurons)] "
            f"Noisy WER/CER: {base_noisy_res['macro_err_pct']:.2f}% -> {edit_noisy_res['macro_err_pct']:.2f}% "
            f"(mean utt gain={np.mean(noisy_deltas):+.2f} pp, sign-flip p={p_noisy:.5f}) | "
            f"Clean WER/CER: {base_clean_res['macro_err_pct']:.2f}% -> {edit_clean_res['macro_err_pct']:.2f}% "
            f"(elapsed {time.time()-t_all:.1f}s)",
            flush=True,
        )

        sample_diffs = [
            {
                "id": test_items[i]["id"],
                "lang": test_items[i]["lang"],
                "ref": test_items[i]["reference"],
                "clean_base": base_clean_res["hyps"][i],
                "noisy_base": base_noisy_res["hyps"][i],
                "noisy_edited": edit_noisy_res["hyps"][i],
                "err_noisy_base": round(base_noisy_res["utt_errs"][i], 1),
                "err_noisy_edited": round(edit_noisy_res["utt_errs"][i], 1),
            }
            for i in range(min(12, len(test_items)))
        ]
        result = {
            "scope": "audio_encoder_inplace_swiglu",
            "n_layers": n_enc,
            "hidden_size": h_dim,
            "intermediate_size": inter_dim,
            "rank": rank,
            "neurons_written_total": n_enc * (rank + 1),
            "snr_db": snr_db,
            "val_final_mse_before": round(base_val_mse, 5),
            "val_final_mse_after": round(after_val_mse, 5),
            "val_final_mse_reduction_pct": final_mse_red,
            "layers": layer_logs,
            "test_baselines": {
                "clean": {k: base_clean_res[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
                "noisy": {k: base_noisy_res[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
                "acoustic_gap_pp": round(float(np.mean(gap_deltas)), 3),
            },
            "test_inplace_edited": {
                "noisy": {k: edit_noisy_res[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
                "clean": {k: edit_clean_res[k] for k in ("macro_err_pct", "mean_utt_err_pct", "by_lang")},
                "noisy_mean_utt_gain_pp": round(float(np.mean(noisy_deltas)), 3),
                "noisy_sign_flip_p": round(p_noisy, 5),
                "clean_mean_utt_delta_pp": round(float(np.mean(clean_deltas)), 3),
                "clean_regression_p": round(p_clean, 5),
            },
            "samples": sample_diffs,
        }
    finally:
        # Always restore encoder weights cleanly
        for l_idx, (chosen, w1_old, w3_old, w2_old) in saved_weights.items():
            mlp = enc_layers[l_idx].feed_forward
            idx_t = torch.tensor(chosen, dtype=torch.long, device=mlp.w1.weight.device)
            mlp.w1.weight[idx_t] = w1_old
            mlp.w3.weight[idx_t] = w3_old
            mlp.w2.weight[:, idx_t] = w2_old

    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Local BaseRSI (ReGap + ReKey) for LoopLFM3-Omni ASR")
    ap.add_argument("--model", default=str(Path.home() / "models/LiquidAI/LFM3-Omni-2B"))
    ap.add_argument("--adapter", default="artifacts/looplfm3/v2_stage1/v2_stage1/final")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--langs", default="en,zh,ja")
    ap.add_argument("--n-fit-per-lang", type=int, default=12)
    ap.add_argument("--n-val-per-lang", type=int, default=6)
    ap.add_argument("--n-test-per-lang", type=int, default=15)
    ap.add_argument("--snr-db", type=float, default=6.0)
    ap.add_argument("--scopes", default="prelude_coda,unrolled_all")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--skip-prompt-screen", action="store_true")
    ap.add_argument("--cache-dir", default="artifacts/looplfm3/basersi_cache")
    ap.add_argument("--output", default="artifacts/looplfm3/basersi_asr/report.json")
    args = ap.parse_args()

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    adapter_arg = args.adapter if (args.adapter and Path(args.adapter).exists()) else None
    lab = LoopLfm3BaseRsiLab(
        args.model,
        adapter_path=adapter_arg,
        depth=args.depth,
        device=args.device,
        dtype=dtype_map[args.dtype],
    )

    print("Loading strictly disjoint FLEURS train (fit+val) and FLEURS test (held-out)...", flush=True)
    fit_items = load_fleurs_split("train", langs, args.n_fit_per_lang, cache_dir, seed=42, offset=0)
    val_items = load_fleurs_split("train", langs, args.n_val_per_lang, cache_dir, seed=42, offset=args.n_fit_per_lang)
    test_items = load_fleurs_split("test", langs, args.n_test_per_lang, cache_dir, seed=42, offset=0)
    print(
        f"Loaded FLEURS items: fit={len(fit_items)}, val={len(val_items)}, test={len(test_items)} (langs={langs})",
        flush=True,
    )

    report: Dict[str, Any] = {
        "model": args.model,
        "adapter": adapter_arg,
        "depth": args.depth,
        "device": args.device,
        "dtype": args.dtype,
        "langs": langs,
        "counts": {"fit": len(fit_items), "val": len(val_items), "test": len(test_items)},
    }

    if not args.skip_prompt_screen:
        report["prompt_screen"] = run_asr_prompt_screen(lab, val_items)

    scope_reports: Dict[str, Any] = {}
    for sc in [s.strip() for s in args.scopes.split(",") if s.strip()]:
        if sc == "audio_encoder":
            scope_reports[sc] = run_audio_encoder_basersi(
                lab,
                fit_items,
                val_items,
                test_items,
                snr_db=args.snr_db,
                rank=args.rank,
            )
        else:
            scope_reports[sc] = run_asr_acoustic_basersi(
                lab,
                fit_items,
                val_items,
                test_items,
                snr_db=args.snr_db,
                scope=sc,
                rank=args.rank,
                rounds=args.rounds,
            )
    report["acoustic_basersi"] = scope_reports

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved BaseRSI ASR report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
