"""Looped LFM3 (LoopLFM3) recurrent-depth adapter over a frozen LFM3 backbone.

Implements the cross-language `loop-lfm3-v1` contract (ADR-0008):
- Prelude layers `0..core_start` run once (frozen, stock).
- Recurrent core layers `core_start..core_end` run `T` passes:
  - Pass `p = 0`: stock frozen layers (no LoRA, no CrossPassMixer), preserving
    exact `T = 1` identity and enabling a detached stem during training.
  - Passes `p >= 1`: `WorkspaceEntry` (zero-init full-width anchor-grounded
    RMS-matched interpolation + low-rank delta), optional per-layer
    `CrossPassMixer`, and `(pass_idx, rem_idx)`-conditioned Core LoRA, each
    using its own isolated per-pass `DynamicCache` (Conv + SWA + FullAttn).
- Optional inference-time `LoopCD-Hidden` extrapolation right before Coda.
- Coda layers `core_end..num_layers` run once (with Coda LoRA iff `T >= 2`).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers.cache_utils import DynamicCache

FORMAT_NAME = "loop-lfm3-v1"
FORMAT_VERSION = 1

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


def _rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    return (xf * inv_rms) * weight.to(torch.float32)


def loop_cd_hidden(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """LoopCD-Hidden: extrapolate final pass away from ref and rescale RMS in FP32."""
    if omega == 0.0:
        return final
    mf = final.to(torch.float32)
    rf = ref.to(torch.float32)
    pushed = mf + float(omega) * (mf - rf)
    out = pushed * (_rms(mf, eps) / _rms(pushed, eps))
    return out.to(final.dtype)


@dataclass
class LoopAdapterConfig:
    format: str = FORMAT_NAME
    version: int = FORMAT_VERSION
    base_model_type: str = "lfm3_omni"
    hidden_size: int = 2048
    intermediate_size: int = 7680
    num_hidden_layers: int = 24
    core_start: int = 6
    core_end: int = 18
    default_passes: int = 2
    max_trained_passes: int = 3
    entry_rank: int = 64
    mixer_rank: int = 64
    use_cross_pass_mixer: bool = True
    per_pass_conditioning: bool = True
    core_lora_rank: int = 16
    core_lora_alpha: float = 32.0
    coda_lora_rank: int = 8
    coda_lora_alpha: float = 16.0
    coda_lora_layers: int = 6
    lora_targets: str = "all_linear"
    norm_eps: float = 1e-6
    default_cd_omega: float = 0.0
    default_cd_ref: str = "prev"
    weights_file: str = "adapter.safetensors"
    weights_sha256: str = ""

    def validate(self) -> None:
        if self.format != FORMAT_NAME or self.version != FORMAT_VERSION:
            raise ValueError(f"Unsupported loop adapter format: {self.format} v{self.version}")
        if not (0 < self.core_start < self.core_end < self.num_hidden_layers):
            raise ValueError(
                f"Require 0 < core_start < core_end < {self.num_hidden_layers}, "
                f"got {self.core_start}..{self.core_end}"
            )
        if self.max_trained_passes < 2:
            raise ValueError("max_trained_passes must be >= 2")
        if self.default_passes < 1:
            raise ValueError("default_passes must be >= 1")
        if self.entry_rank == 0 or self.entry_rank > self.hidden_size:
            raise ValueError("invalid entry_rank")
        if self.use_cross_pass_mixer and (self.mixer_rank == 0 or self.mixer_rank > self.hidden_size):
            raise ValueError("invalid mixer_rank")
        if self.coda_lora_layers > (self.num_hidden_layers - self.core_end):
            raise ValueError("coda_lora_layers exceeds coda length")
        if self.default_cd_ref not in ("prev", "first"):
            raise ValueError(f"invalid default_cd_ref: {self.default_cd_ref!r}")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0.0:
            raise ValueError("invalid norm_eps")

    @property
    def max_extra_passes(self) -> int:
        return (self.max_trained_passes - 1) if self.per_pass_conditioning else 0

    @property
    def core_len(self) -> int:
        return self.core_end - self.core_start


@dataclass
class LoopRuntimeOptions:
    depth: int = 2
    cd_omega: float = 0.0
    cd_ref: str = "prev"
    anchor_only: bool = False


class LoopLoRALinear(nn.Module):
    """Frozen linear layer with optional pass-conditioned FP32 LoRA delta."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        max_extra_passes: int = 0,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.max_extra_passes = max_extra_passes

        a = torch.randn(rank, self.in_features, dtype=torch.float32) * (1.0 / math.sqrt(self.in_features))
        b = torch.zeros(self.out_features, rank, dtype=torch.float32)
        self.lora_a = nn.Parameter(a)
        self.lora_b = nn.Parameter(b)
        if max_extra_passes > 0:
            self.pass_delta: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(max_extra_passes, rank, dtype=torch.float32)
            )
            self.rem_delta: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(max_extra_passes, rank, dtype=torch.float32)
            )
        else:
            self.register_parameter("pass_delta", None)
            self.register_parameter("rem_delta", None)

        self._active: bool = False
        self._p_idx: Optional[int] = None
        self._rem_idx: Optional[int] = None

    def set_context(self, active: bool, p_idx: Optional[int] = None, rem_idx: Optional[int] = None) -> None:
        self._active = active
        self._p_idx = p_idx
        self._rem_idx = rem_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self._active:
            return y
        xf = x.to(torch.float32)
        h = F.linear(xf, self.lora_a)
        if (
            self.pass_delta is not None
            and self.rem_delta is not None
            and self._p_idx is not None
            and self._rem_idx is not None
        ):
            cap = self.max_extra_passes - 1
            pi = max(0, min(self._p_idx, cap))
            ri = max(0, min(self._rem_idx, cap))
            gate = 1.0 + self.pass_delta[pi] + self.rem_delta[ri]
            h = h * gate
        delta = F.linear(h, self.lora_b) * self.scale
        return y + delta.to(y.dtype)


class WorkspaceEntry(nn.Module):
    """Zero-initialized anchor-grounded entry boundary for pass p >= 1."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        max_extra_passes: int,
        eps: float = 1e-6,
        b_init_std: float = 1e-3,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.max_extra_passes = max_extra_passes
        self.eps = eps

        self.norm_s = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.norm_a = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.entry_a = nn.Parameter(
            torch.randn(rank, 2 * hidden_size, dtype=torch.float32) * (1.0 / math.sqrt(2 * hidden_size))
        )
        self.entry_b = nn.Parameter(torch.randn(hidden_size, rank, dtype=torch.float32) * b_init_std)
        self.g_state_base = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        if max_extra_passes > 0:
            self.g_state_pass: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32)
            )
            self.g_state_rem: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32)
            )
            self.g_mix_pass: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32)
            )
            self.g_mix_rem: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32)
            )
        else:
            self.register_parameter("g_state_pass", None)
            self.register_parameter("g_state_rem", None)
            self.register_parameter("g_mix_pass", None)
            self.register_parameter("g_mix_rem", None)

    def forward(
        self,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
        p_idx: int,
        rem_idx: int,
        anchor_only: bool = False,
    ) -> torch.Tensor:
        af = anchor.to(torch.float32)
        sf = s_prev.to(torch.float32)
        ns = _rms_norm_fp32(sf, self.norm_s, self.eps)
        na = _rms_norm_fp32(af, self.norm_a, self.eps)
        s_hat = ns * (_rms(af, self.eps) / _rms(ns, self.eps))

        if anchor_only:
            pair = torch.cat((torch.zeros_like(ns), na), dim=-1)
        else:
            pair = torch.cat((ns, na), dim=-1)
        delta = F.linear(F.linear(pair, self.entry_a), self.entry_b)

        gs = self.g_state_base
        gm = self.g_mix_base
        if self.max_extra_passes > 0:
            cap = self.max_extra_passes - 1
            pi = max(0, min(p_idx, cap))
            ri = max(0, min(rem_idx, cap))
            assert self.g_state_pass is not None and self.g_state_rem is not None
            assert self.g_mix_pass is not None and self.g_mix_rem is not None
            gs = gs + self.g_state_pass[pi] + self.g_state_rem[ri]
            gm = gm + self.g_mix_pass[pi] + self.g_mix_rem[ri]

        if anchor_only:
            out = af + gm * delta
        else:
            out = af + torch.tanh(gs) * (s_hat - af) + gm * delta
        return out.to(anchor.dtype)


class CrossPassMixer(nn.Module):
    """Zero-initialized per-layer cross-pass residual mixer from previous pass."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        max_extra_passes: int,
        eps: float = 1e-6,
        b_init_std: float = 1e-3,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.max_extra_passes = max_extra_passes
        self.eps = eps

        self.norm = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.mix_a = nn.Parameter(
            torch.randn(rank, hidden_size, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size))
        )
        self.mix_b = nn.Parameter(torch.randn(hidden_size, rank, dtype=torch.float32) * b_init_std)
        self.gamma = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.delta_kappa = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        if max_extra_passes > 0:
            self.gamma_pass: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32)
            )
            self.gamma_rem: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32)
            )
            self.dkappa_pass: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32)
            )
            self.dkappa_rem: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32)
            )
        else:
            self.register_parameter("gamma_pass", None)
            self.register_parameter("gamma_rem", None)
            self.register_parameter("dkappa_pass", None)
            self.register_parameter("dkappa_rem", None)

    def forward(
        self,
        x: torch.Tensor,
        m_prev: torch.Tensor,
        p_idx: int,
        rem_idx: int,
        anchor_only: bool = False,
    ) -> torch.Tensor:
        xf = x.to(torch.float32)
        g = self.gamma
        dk = self.delta_kappa
        if self.max_extra_passes > 0:
            cap = self.max_extra_passes - 1
            pi = max(0, min(p_idx, cap))
            ri = max(0, min(rem_idx, cap))
            assert self.gamma_pass is not None and self.gamma_rem is not None
            assert self.dkappa_pass is not None and self.dkappa_rem is not None
            g = g + self.gamma_pass[pi] + self.gamma_rem[ri]
            dk = dk + self.dkappa_pass[pi] + self.dkappa_rem[ri]

        if anchor_only:
            out = xf + dk * xf
        else:
            u = _rms_norm_fp32(m_prev, self.norm, self.eps)
            delta = F.linear(F.linear(u, self.mix_a), self.mix_b)
            out = xf + dk * xf + g * delta
        return out.to(x.dtype)


class LoopedLfm3Cache:
    """Isolated per-pass DynamicCache set for LFM3 tri-hybrid layers."""

    def __init__(self, text_config, depth: int) -> None:
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.text_config = text_config
        self.depth = depth
        self.pass_caches: List[DynamicCache] = [DynamicCache(config=text_config) for _ in range(depth)]

    def get_seq_length(self) -> int:
        return int(self.pass_caches[0].get_seq_length())

    @property
    def primary(self) -> DynamicCache:
        return self.pass_caches[0]

    def for_pass(self, pass_idx: int) -> DynamicCache:
        return self.pass_caches[pass_idx]


def _get_subattr(module: nn.Module, dotted: str) -> Tuple[nn.Module, str, nn.Module]:
    parts = dotted.split(".")
    owner = module
    for p in parts[:-1]:
        owner = getattr(owner, p)
    return owner, parts[-1], getattr(owner, parts[-1])


def _layer_proj_names(layer_type: str) -> Tuple[str, ...]:
    if layer_type == "conv":
        return CONV_LORA_PROJS + FFN_LORA_PROJS
    return ATTN_LORA_PROJS + FFN_LORA_PROJS


class LoopedLfm3Model(nn.Module):
    """Wraps a frozen Lfm3Model (or Lfm3OmniForConditionalGeneration.language_model)."""

    def __init__(
        self,
        language_model: nn.Module,
        cfg: LoopAdapterConfig,
        lm_head: Optional[nn.Module] = None,
        bridge_b_init: float = 1e-3,
    ) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.language_model = language_model
        self.text_config = language_model.config
        self.lm_head = lm_head

        if self.text_config.hidden_size != cfg.hidden_size:
            raise ValueError(
                f"hidden_size mismatch: model={self.text_config.hidden_size} cfg={cfg.hidden_size}"
            )
        if self.text_config.num_hidden_layers != cfg.num_hidden_layers:
            raise ValueError(
                f"num_hidden_layers mismatch: model={self.text_config.num_hidden_layers} cfg={cfg.num_hidden_layers}"
            )

        for p in self.language_model.parameters():
            p.requires_grad_(False)
        if self.lm_head is not None:
            for p in self.lm_head.parameters():
                p.requires_grad_(False)

        device = next(self.language_model.parameters()).device
        max_extra = cfg.max_extra_passes

        self.workspace_entry = WorkspaceEntry(
            cfg.hidden_size, cfg.entry_rank, max_extra, eps=cfg.norm_eps, b_init_std=bridge_b_init
        ).to(device=device)

        self.core_mixers = nn.ModuleDict()
        if cfg.use_cross_pass_mixer:
            for l in range(cfg.core_start, cfg.core_end):
                self.core_mixers[str(l)] = CrossPassMixer(
                    cfg.hidden_size, cfg.mixer_rank, max_extra, eps=cfg.norm_eps, b_init_std=bridge_b_init
                ).to(device=device)

        self.core_loras: Dict[int, Dict[str, LoopLoRALinear]] = {}
        self.coda_loras: Dict[int, Dict[str, LoopLoRALinear]] = {}

        if cfg.core_lora_rank > 0:
            for l in range(cfg.core_start, cfg.core_end):
                layer = self.language_model.layers[l]
                ltype = self.text_config.layer_types[l]
                layer_map: Dict[str, LoopLoRALinear] = {}
                for proj_name in _layer_proj_names(ltype):
                    owner, attr, mod = _get_subattr(layer, proj_name)
                    base = mod.base if isinstance(mod, LoopLoRALinear) else mod
                    wrapped = LoopLoRALinear(
                        base, cfg.core_lora_rank, cfg.core_lora_alpha, max_extra_passes=max_extra
                    ).to(device=device)
                    setattr(owner, attr, wrapped)
                    layer_map[proj_name] = wrapped
                self.core_loras[l] = layer_map

        if cfg.coda_lora_rank > 0 and cfg.coda_lora_layers > 0:
            for l in range(cfg.core_end, cfg.core_end + cfg.coda_lora_layers):
                layer = self.language_model.layers[l]
                ltype = self.text_config.layer_types[l]
                layer_map = {}
                for proj_name in _layer_proj_names(ltype):
                    owner, attr, mod = _get_subattr(layer, proj_name)
                    base = mod.base if isinstance(mod, LoopLoRALinear) else mod
                    wrapped = LoopLoRALinear(
                        base, cfg.coda_lora_rank, cfg.coda_lora_alpha, max_extra_passes=0
                    ).to(device=device)
                    setattr(owner, attr, wrapped)
                    layer_map[proj_name] = wrapped
                self.coda_loras[l] = layer_map

        self._create_masks_fn = self._resolve_mask_builder()

    def _resolve_mask_builder(self):
        return self.language_model.create_masks_for_generate

    def make_cache(self, depth: Optional[int] = None) -> LoopedLfm3Cache:
        return LoopedLfm3Cache(self.text_config, self.cfg.default_passes if depth is None else depth)

    def _set_core_lora_context(self, active: bool, p_idx: Optional[int] = None, rem_idx: Optional[int] = None) -> None:
        for lmap in self.core_loras.values():
            for lora in lmap.values():
                lora.set_context(active, p_idx, rem_idx)

    def _set_coda_lora_context(self, active: bool) -> None:
        for lmap in self.coda_loras.values():
            for lora in lmap.values():
                lora.set_context(active, None, None)

    def trainable_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = list(self.workspace_entry.parameters())
        params.extend(self.core_mixers.parameters())
        for lmap in self.core_loras.values():
            for lora in lmap.values():
                for name, p in lora.named_parameters(recurse=False):
                    if p.requires_grad:
                        params.append(p)
        for lmap in self.coda_loras.values():
            for lora in lmap.values():
                for name, p in lora.named_parameters(recurse=False):
                    if p.requires_grad:
                        params.append(p)
        return params

    def project_logits(self, normed_hidden: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(normed_hidden)
        return F.linear(normed_hidden, self.language_model.embed_tokens.weight)

    def _build_step_context(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        cache: Optional[LoopedLfm3Cache],
    ) -> Tuple[torch.Tensor, Dict[str, Tuple[torch.Tensor, torch.Tensor]], Dict[str, Optional[torch.Tensor]]]:
        past_seen = cache.get_seq_length() if cache is not None else 0
        seq_len = inputs_embeds.shape[1]
        position_ids = (
            torch.arange(seq_len, device=inputs_embeds.device, dtype=torch.long) + past_seen
        ).unsqueeze(0)
        primary_cache = cache.primary if cache is not None else None
        masks = self._create_masks_fn(
            config=self.text_config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=primary_cache,
            position_ids=position_ids,
        )
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for ltype in self.language_model.rotary_emb.layer_types:
            pos_embs[ltype] = self.language_model.rotary_emb(inputs_embeds, position_ids, layer_type=ltype)
        return position_ids, pos_embs, masks

    def _run_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        masks: Dict[str, Optional[torch.Tensor]],
        layer_cache: Optional[DynamicCache],
    ) -> torch.Tensor:
        layer = self.language_model.layers[layer_idx]
        ltype = self.text_config.layer_types[layer_idx]
        return layer(
            x,
            position_embeddings=pos_embs.get(ltype),
            attention_mask=masks.get(ltype),
            position_ids=position_ids,
            past_key_values=layer_cache,
        )

    def forward_hidden(
        self,
        input_ids: Optional[torch.Tensor] = None,
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[LoopedLfm3Cache] = None,
        runtime: Optional[LoopRuntimeOptions] = None,
    ) -> torch.Tensor:
        """Full forward returning post-final_norm hidden states `[B, N, H]`."""
        rt = runtime or LoopRuntimeOptions(
            depth=self.cfg.default_passes,
            cd_omega=self.cfg.default_cd_omega,
            cd_ref=self.cfg.default_cd_ref,
            anchor_only=False,
        )
        if rt.depth < 1:
            raise ValueError(f"depth must be >= 1, got {rt.depth}")
        if cache is not None and cache.depth < rt.depth:
            raise ValueError(f"cache depth {cache.depth} < runtime depth {rt.depth}")

        if inputs_embeds is None:
            assert input_ids is not None
            x = self.language_model.embed_tokens(input_ids)
        else:
            x = inputs_embeds

        position_ids, pos_embs, masks = self._build_step_context(x, attention_mask, cache)
        primary_cache = cache.primary if cache is not None else None

        # 1. Prelude (stock, frozen)
        self._set_core_lora_context(False)
        self._set_coda_lora_context(False)
        for l in range(0, self.cfg.core_start):
            x = self._run_layer(l, x, position_ids, pos_embs, masks, primary_cache)
        anchor = x

        # 2. Core pass 0 (stock, frozen)
        prev_layer_outs: List[torch.Tensor] = []
        for l in range(self.cfg.core_start, self.cfg.core_end):
            x = self._run_layer(l, x, position_ids, pos_embs, masks, primary_cache)
            if rt.depth > 1 and self.cfg.use_cross_pass_mixer:
                prev_layer_outs.append(x)
        s_first = x
        s_prev = x
        s_prev_prev = x

        # 3. Core passes p = 1..T-1
        for p in range(1, rt.depth):
            p_idx = p - 1
            rem_idx = rt.depth - 1 - p
            x = self.workspace_entry(anchor, s_prev, p_idx, rem_idx, anchor_only=rt.anchor_only)
            self._set_core_lora_context(True, p_idx, rem_idx)
            pass_cache = cache.for_pass(p) if cache is not None else None
            curr_layer_outs: List[torch.Tensor] = []
            for idx, l in enumerate(range(self.cfg.core_start, self.cfg.core_end)):
                if self.cfg.use_cross_pass_mixer:
                    mixer = self.core_mixers[str(l)]
                    x = mixer(x, prev_layer_outs[idx], p_idx, rem_idx, anchor_only=rt.anchor_only)
                x = self._run_layer(l, x, position_ids, pos_embs, masks, pass_cache)
                if self.cfg.use_cross_pass_mixer:
                    curr_layer_outs.append(x)
            s_prev_prev = s_prev
            s_prev = x
            prev_layer_outs = curr_layer_outs

        self._set_core_lora_context(False)

        # 4. LoopCD-Hidden right before Coda
        if rt.depth >= 2 and rt.cd_omega != 0.0:
            ref = s_first if rt.cd_ref == "first" else s_prev_prev
            x = loop_cd_hidden(s_prev, ref, rt.cd_omega, eps=self.cfg.norm_eps)
        else:
            x = s_prev

        # 5. Coda (Coda LoRA active iff T >= 2)
        self._set_coda_lora_context(rt.depth >= 2)
        for l in range(self.cfg.core_end, self.cfg.num_hidden_layers):
            x = self._run_layer(l, x, position_ids, pos_embs, masks, primary_cache)
        self._set_coda_lora_context(False)

        return self.language_model.embedding_norm(x)

    @torch.no_grad()
    def compute_stem(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Run frozen Prelude + Core pass 0 + stock Coda (T=1 reference) with no grad."""
        self._set_core_lora_context(False)
        self._set_coda_lora_context(False)

        if inputs_embeds is None:
            assert input_ids is not None
            x = self.language_model.embed_tokens(input_ids)
        else:
            x = inputs_embeds
        position_ids, pos_embs, masks = self._build_step_context(x, attention_mask, None)

        for l in range(0, self.cfg.core_start):
            x = self._run_layer(l, x, position_ids, pos_embs, masks, None)
        anchor = x.detach()

        layer_outs_0: List[torch.Tensor] = []
        for l in range(self.cfg.core_start, self.cfg.core_end):
            x = self._run_layer(l, x, position_ids, pos_embs, masks, None)
            if self.cfg.use_cross_pass_mixer:
                layer_outs_0.append(x.detach())
        s_0 = x.detach()

        # Also compute T=1 stock final hidden state for KL retention without re-running stem.
        c = s_0
        for l in range(self.cfg.core_end, self.cfg.num_hidden_layers):
            c = self._run_layer(l, c, position_ids, pos_embs, masks, None)
        t1_normed = self.language_model.embedding_norm(c).detach()

        return {
            "anchor": anchor,
            "s0": s_0,
            "layer_outs_0": layer_outs_0,
            "t1_normed": t1_normed,
            "position_ids": position_ids,
            "pos_embs": pos_embs,
            "masks": masks,
        }

    def forward_from_stem(
        self,
        stem: Dict[str, object],
        *,
        depth: int,
        use_checkpointing: bool = True,
        deep_supervision: bool = False,
        anchor_only: bool = False,
        return_core_states: bool = False,
    ) -> Union[List[torch.Tensor], Tuple[List[torch.Tensor], List[torch.Tensor]]]:
        """Run differentiable Core passes `1..depth-1` + Coda from a frozen stem.

        Returns a list of post-final_norm hidden states `[B, N, H]`:
        - If `deep_supervision=False`: `[normed_final]` (length 1).
        - If `deep_supervision=True`: `[normed_pass_1, ..., normed_pass_{depth-1}]`.
        - If `return_core_states=True`: returns `(outputs, core_states)` where
          `core_states` holds the pre-Coda recurrent core output `[B, N, H]` for
          each returned pass (used by JEPA-Anything OPF latent world-model training).
        """
        if depth < 2:
            raise ValueError("forward_from_stem requires depth >= 2")

        anchor: torch.Tensor = stem["anchor"]  # type: ignore[assignment]
        s_prev: torch.Tensor = stem["s0"]  # type: ignore[assignment]
        prev_layer_outs: List[torch.Tensor] = list(stem["layer_outs_0"])  # type: ignore[arg-type]
        position_ids: torch.Tensor = stem["position_ids"]  # type: ignore[assignment]
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = stem["pos_embs"]  # type: ignore[assignment]
        masks: Dict[str, Optional[torch.Tensor]] = stem["masks"]  # type: ignore[assignment]

        def run_coda(h: torch.Tensor) -> torch.Tensor:
            for l in range(self.cfg.core_end, self.cfg.num_hidden_layers):
                if use_checkpointing:
                    def _coda_fn(inp: torch.Tensor, _l: int = l) -> torch.Tensor:
                        self._set_coda_lora_context(True)
                        return self._run_layer(_l, inp, position_ids, pos_embs, masks, None)

                    h = grad_checkpoint(_coda_fn, h, use_reentrant=False)
                else:
                    self._set_coda_lora_context(True)
                    h = self._run_layer(l, h, position_ids, pos_embs, masks, None)
            self._set_coda_lora_context(False)
            return self.language_model.embedding_norm(h)

        outputs: List[torch.Tensor] = []
        core_states: List[torch.Tensor] = []
        for p in range(1, depth):
            p_idx = p - 1
            rem_idx = depth - 1 - p
            x = self.workspace_entry(anchor, s_prev, p_idx, rem_idx, anchor_only=anchor_only)
            curr_layer_outs: List[torch.Tensor] = []
            for idx, l in enumerate(range(self.cfg.core_start, self.cfg.core_end)):
                if self.cfg.use_cross_pass_mixer:
                    m_prev = prev_layer_outs[idx]
                    mixer = self.core_mixers[str(l)]
                    if use_checkpointing:
                        def _core_fn(
                            inp: torch.Tensor,
                            mp: torch.Tensor,
                            _l: int = l,
                            _m: CrossPassMixer = mixer,
                            _pi: int = p_idx,
                            _ri: int = rem_idx,
                        ) -> torch.Tensor:
                            self._set_core_lora_context(True, _pi, _ri)
                            mixed = _m(inp, mp, _pi, _ri, anchor_only=anchor_only)
                            return self._run_layer(_l, mixed, position_ids, pos_embs, masks, None)

                        x = grad_checkpoint(_core_fn, x, m_prev, use_reentrant=False)
                    else:
                        self._set_core_lora_context(True, p_idx, rem_idx)
                        x = mixer(x, m_prev, p_idx, rem_idx, anchor_only=anchor_only)
                        x = self._run_layer(l, x, position_ids, pos_embs, masks, None)
                    curr_layer_outs.append(x)
                else:
                    if use_checkpointing:
                        def _core_only_fn(
                            inp: torch.Tensor,
                            _l: int = l,
                            _pi: int = p_idx,
                            _ri: int = rem_idx,
                        ) -> torch.Tensor:
                            self._set_core_lora_context(True, _pi, _ri)
                            return self._run_layer(_l, inp, position_ids, pos_embs, masks, None)

                        x = grad_checkpoint(_core_only_fn, x, use_reentrant=False)
                    else:
                        self._set_core_lora_context(True, p_idx, rem_idx)
                        x = self._run_layer(l, x, position_ids, pos_embs, masks, None)

            self._set_core_lora_context(False)
            s_prev = x
            prev_layer_outs = curr_layer_outs
            if deep_supervision or p == depth - 1:
                outputs.append(run_coda(s_prev))
                if return_core_states:
                    core_states.append(s_prev)

        if return_core_states:
            return outputs, core_states
        return outputs

    def export_state_dict(self) -> Dict[str, torch.Tensor]:
        """Collect all adapter tensors in canonical FP32 CPU safetensors layout."""
        sd: Dict[str, torch.Tensor] = {}

        def put(name: str, t: torch.Tensor) -> None:
            sd[name] = t.detach().to(device="cpu", dtype=torch.float32).contiguous()

        we = self.workspace_entry
        put("workspace_entry.norm_s.weight", we.norm_s)
        put("workspace_entry.norm_a.weight", we.norm_a)
        put("workspace_entry.entry_a", we.entry_a)
        put("workspace_entry.entry_b", we.entry_b)
        put("workspace_entry.g_state_base", we.g_state_base)
        put("workspace_entry.g_mix_base", we.g_mix_base)
        if self.cfg.per_pass_conditioning:
            assert we.g_state_pass is not None and we.g_state_rem is not None
            assert we.g_mix_pass is not None and we.g_mix_rem is not None
            put("workspace_entry.g_state_pass", we.g_state_pass)
            put("workspace_entry.g_state_rem", we.g_state_rem)
            put("workspace_entry.g_mix_pass", we.g_mix_pass)
            put("workspace_entry.g_mix_rem", we.g_mix_rem)

        if self.cfg.use_cross_pass_mixer:
            for l in range(self.cfg.core_start, self.cfg.core_end):
                m: CrossPassMixer = self.core_mixers[str(l)]  # type: ignore[assignment]
                pfx = f"core.layers.{l}.mixer"
                put(f"{pfx}.norm.weight", m.norm)
                put(f"{pfx}.mix_a", m.mix_a)
                put(f"{pfx}.mix_b", m.mix_b)
                put(f"{pfx}.gamma", m.gamma)
                put(f"{pfx}.delta_kappa", m.delta_kappa)
                if self.cfg.per_pass_conditioning:
                    assert m.gamma_pass is not None and m.gamma_rem is not None
                    assert m.dkappa_pass is not None and m.dkappa_rem is not None
                    put(f"{pfx}.gamma_pass", m.gamma_pass)
                    put(f"{pfx}.gamma_rem", m.gamma_rem)
                    put(f"{pfx}.dkappa_pass", m.dkappa_pass)
                    put(f"{pfx}.dkappa_rem", m.dkappa_rem)

        for l, lmap in self.core_loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"core.layers.{l}.{proj_name}"
                put(f"{pfx}.lora_a", lora.lora_a)
                put(f"{pfx}.lora_b", lora.lora_b)
                if self.cfg.per_pass_conditioning:
                    assert lora.pass_delta is not None and lora.rem_delta is not None
                    put(f"{pfx}.pass_delta", lora.pass_delta)
                    put(f"{pfx}.rem_delta", lora.rem_delta)

        for l, lmap in self.coda_loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"coda.layers.{l}.{proj_name}"
                put(f"{pfx}.lora_a", lora.lora_a)
                put(f"{pfx}.lora_b", lora.lora_b)

        return sd

    def save_adapter(self, out_dir: Path | str, extra_meta: Optional[Dict[str, object]] = None) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        weights_path = out / self.cfg.weights_file
        sd = self.export_state_dict()
        save_safetensors(sd, str(weights_path))
        digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        cfg_dict = asdict(self.cfg)
        cfg_dict["weights_sha256"] = digest
        if extra_meta:
            cfg_dict["metadata"] = extra_meta
        (out / "loop_config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")
        return out

    def load_adapter_weights(self, adapter_dir: Path | str) -> None:
        ad = Path(adapter_dir)
        raw_cfg = json.loads((ad / "loop_config.json").read_text())
        w_name = raw_cfg.get("weights_file", "adapter.safetensors")
        weights_path = ad / w_name
        expected_sha = raw_cfg.get("weights_sha256", "")
        device = next(self.language_model.parameters()).device
        if w_name == "model.safetensors":
            from safetensors import safe_open

            # Stream only loop adapter tensors from a bundled single-file model.safetensors
            with safe_open(str(weights_path), framework="pt", device="cpu") as f:
                avail = set(f.keys())
                sd = {
                    k: f.get_tensor(k)
                    for k in avail
                    if k.startswith(("workspace_entry.", "core.layers.", "coda.layers."))
                }
        else:
            if expected_sha:
                got_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
                if got_sha != expected_sha:
                    raise ValueError(f"weights_sha256 mismatch: expected {expected_sha}, got {got_sha}")
            sd = load_safetensors(str(weights_path))

        def copy_param(param: nn.Parameter, key: str) -> None:
            if key not in sd:
                raise KeyError(f"Missing tensor {key} in {weights_path}")
            t = sd[key]
            if tuple(t.shape) != tuple(param.shape):
                raise ValueError(f"Shape mismatch for {key}: {tuple(t.shape)} vs {tuple(param.shape)}")
            with torch.no_grad():
                param.copy_(t.to(device=device, dtype=torch.float32))

        we = self.workspace_entry
        copy_param(we.norm_s, "workspace_entry.norm_s.weight")
        copy_param(we.norm_a, "workspace_entry.norm_a.weight")
        copy_param(we.entry_a, "workspace_entry.entry_a")
        copy_param(we.entry_b, "workspace_entry.entry_b")
        copy_param(we.g_state_base, "workspace_entry.g_state_base")
        copy_param(we.g_mix_base, "workspace_entry.g_mix_base")
        if self.cfg.per_pass_conditioning:
            assert we.g_state_pass is not None and we.g_state_rem is not None
            assert we.g_mix_pass is not None and we.g_mix_rem is not None
            copy_param(we.g_state_pass, "workspace_entry.g_state_pass")
            copy_param(we.g_state_rem, "workspace_entry.g_state_rem")
            copy_param(we.g_mix_pass, "workspace_entry.g_mix_pass")
            copy_param(we.g_mix_rem, "workspace_entry.g_mix_rem")

        if self.cfg.use_cross_pass_mixer:
            for l in range(self.cfg.core_start, self.cfg.core_end):
                m: CrossPassMixer = self.core_mixers[str(l)]  # type: ignore[assignment]
                pfx = f"core.layers.{l}.mixer"
                copy_param(m.norm, f"{pfx}.norm.weight")
                copy_param(m.mix_a, f"{pfx}.mix_a")
                copy_param(m.mix_b, f"{pfx}.mix_b")
                copy_param(m.gamma, f"{pfx}.gamma")
                copy_param(m.delta_kappa, f"{pfx}.delta_kappa")
                if self.cfg.per_pass_conditioning:
                    assert m.gamma_pass is not None and m.gamma_rem is not None
                    assert m.dkappa_pass is not None and m.dkappa_rem is not None
                    copy_param(m.gamma_pass, f"{pfx}.gamma_pass")
                    copy_param(m.gamma_rem, f"{pfx}.gamma_rem")
                    copy_param(m.dkappa_pass, f"{pfx}.dkappa_pass")
                    copy_param(m.dkappa_rem, f"{pfx}.dkappa_rem")

        for l, lmap in self.core_loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"core.layers.{l}.{proj_name}"
                copy_param(lora.lora_a, f"{pfx}.lora_a")
                copy_param(lora.lora_b, f"{pfx}.lora_b")
                if self.cfg.per_pass_conditioning:
                    assert lora.pass_delta is not None and lora.rem_delta is not None
                    copy_param(lora.pass_delta, f"{pfx}.pass_delta")
                    copy_param(lora.rem_delta, f"{pfx}.rem_delta")

        for l, lmap in self.coda_loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"coda.layers.{l}.{proj_name}"
                copy_param(lora.lora_a, f"{pfx}.lora_a")
                copy_param(lora.lora_b, f"{pfx}.lora_b")

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: Optional[Sequence[int]] = None,
        *,
        prompt_embeds: Optional[torch.Tensor] = None,
        max_new_tokens: int,
        stop_token_ids: Sequence[int],
        runtime: LoopRuntimeOptions,
        suppress_token_ids: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Incremental greedy decode with per-pass isolated hybrid cache (text or multimodal embeds)."""
        device = next(self.language_model.parameters()).device
        cache = self.make_cache(depth=runtime.depth)
        stop_set = set(int(t) for t in stop_token_ids)
        suppress = list(suppress_token_ids) if suppress_token_ids else []
        if prompt_embeds is not None:
            hidden = self.forward_hidden(inputs_embeds=prompt_embeds.to(device=device), cache=cache, runtime=runtime)
        else:
            assert prompt_ids is not None
            ids_t = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
            hidden = self.forward_hidden(ids_t, cache=cache, runtime=runtime)
        generated: List[int] = []
        for _ in range(max_new_tokens):
            logits = self.project_logits(hidden[:, -1:, :])[0, 0].to(torch.float32)
            if suppress:
                logits[suppress] = float("-inf")
            next_id = int(torch.argmax(logits).item())
            generated.append(next_id)
            if next_id in stop_set:
                break
            next_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
            hidden = self.forward_hidden(next_t, cache=cache, runtime=runtime)
        return generated


def load_lfm3_omni_full(
    model_dir: Path | str,
    *,
    device: str = "mps",
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "eager",
):
    """Load complete frozen LFM3-Omni-2B (vision, audio encoder, depth decoder, codec, processor)."""
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    src_str = str(model_dir)
    is_local = Path(src_str).exists()
    processor = AutoProcessor.from_pretrained(src_str, trust_remote_code=True, local_files_only=is_local)
    full = AutoModelForMultimodalLM.from_pretrained(
        src_str,
        trust_remote_code=True,
        local_files_only=is_local,
        dtype=dtype,
        attn_implementation=attn_implementation,
    ).to(device=device).eval()
    for p in full.parameters():
        p.requires_grad_(False)
    return full, processor


@torch.no_grad()
def encode_omni_inputs_embeds(full_omni, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Run frozen Lfm3OmniModel encoders to merge text/image/video/audio/audio_out into inputs_embeds."""
    omni = full_omni.model
    device = next(omni.parameters()).device
    input_ids = batch["input_ids"].to(device=device)
    inputs_embeds = omni.get_input_embeddings()(input_ids)

    pixel_values = batch.get("pixel_values")
    image_grid_thw = batch.get("image_grid_thw")
    if pixel_values is not None and image_grid_thw is not None:
        feats = omni.get_image_features(
            pixel_values.to(device=device, dtype=inputs_embeds.dtype),
            image_grid_thw.to(device=device),
        ).to(inputs_embeds)
        mask = omni.get_placeholder_mask(input_ids, inputs_embeds, omni.config.image_token_id, feats.shape[0])
        inputs_embeds = inputs_embeds.masked_scatter(mask, feats)

    pv_vid = batch.get("pixel_values_videos")
    vid_thw = batch.get("video_grid_thw")
    if pv_vid is not None and vid_thw is not None:
        feats = omni.get_video_features(
            pv_vid.to(device=device, dtype=inputs_embeds.dtype),
            vid_thw.to(device=device),
        ).to(inputs_embeds)
        mask = omni.get_placeholder_mask(input_ids, inputs_embeds, omni.config.video_token_id, feats.shape[0])
        inputs_embeds = inputs_embeds.masked_scatter(mask, feats)

    input_features = batch.get("input_features")
    if input_features is not None:
        fam = batch.get("feature_attention_mask")
        if fam is None:
            fam = torch.ones(input_features.shape[0], input_features.shape[-1], dtype=torch.bool, device=device)
        else:
            fam = fam.to(device=device)
        afeats = omni.get_audio_features(input_features.to(device=device), fam).to(
            inputs_embeds.device, inputs_embeds.dtype
        )
        amask = omni.get_placeholder_mask(input_ids, inputs_embeds, omni.config.audio_token_id, afeats.shape[0])
        inputs_embeds = inputs_embeds.masked_scatter(amask, afeats)

    audio_out_codes = batch.get("audio_out_codes")
    if audio_out_codes is not None:
        aoe = omni.get_audio_out_embeds(audio_out_codes.to(device=device)).to(
            inputs_embeds.device, inputs_embeds.dtype
        )
        aomask = omni.get_placeholder_mask(input_ids, inputs_embeds, omni.config.audio_out_token_id, aoe.shape[0])
        inputs_embeds = inputs_embeds.masked_scatter(aomask, aoe)

    return inputs_embeds.detach()


def load_lfm3_language_model(
    model_dir: Path | str,
    *,
    device: str = "mps",
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "eager",
):
    """Load local LFM3-Omni-2B language backbone + tokenizer without vision/audio overhead in forward."""
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    src = Path(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=True, local_files_only=True)
    full = AutoModelForMultimodalLM.from_pretrained(
        src,
        trust_remote_code=True,
        local_files_only=True,
        dtype=dtype,
        attn_implementation=attn_implementation,
    )
    language_model = full.language_model.to(device=device).eval()
    lm_head = getattr(full, "lm_head", None)
    if lm_head is not None:
        lm_head = lm_head.to(device=device).eval()
    # Drop unused multimodal encoders from memory during pure-text training/eval.
    del full
    return language_model, lm_head, tokenizer
