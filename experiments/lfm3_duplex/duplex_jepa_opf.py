#!/usr/bin/env python3
"""JEPA-Anything Orthogonal Predictive Factorization (OPF, arXiv:2609.20800) heads for LFM3-Duplex V12.

Implements two zero-inference-overhead (training & audit only) OPF modules using `jepa_anything_core`:
  1. `ListenerCrossModalOPFHead`:
     - Online context `z_c`: continuous 160 ms `<|audio|>` user prompt states at mid-high layer (`L18`)
       and final layer (`L24`), tapped at the exact 7-token turn-boundary suffix
       `[<|im_end|>, \n, <|im_start|>, assistant, \n, <think>, </think>]` + mean-pooled user span
       (8 aligned slots × 2 layers = 16 aligned vectors per utterance).
     - Stop-gradient target `z_t = sg(h_text)`: precomputed frozen stock `LFM3-Omni-2B` pure Chinese
       text prompt hidden states at the exact same 16 `(layer, slot)` coordinates!
     - Uses a small detached FIFO bank (`bank_size=48`) for stable cross-utterance variance/activity
       & factor decorrelation statistics even at batch_size=1.
     - Physical goal: pull continuous 160 ms Chinese speech directly onto the stock `7/7` text
       reasoning manifold so `<think>...</think>` can be dropped without losing OOD semantics.
  2. `SpeakerTemporalOPFHead`:
     - Online context `z_c`: `<|audio_out|>` LM conditioning latents at frame `t` (feeding `DepthDecoder`).
     - Stop-gradient target `z_t = sg(latents[t + Δ])` for causal future horizons `Δ ∈ {1, 2, 4}`
       frames (80 ms / 160 ms / 320 ms).
     - Physical goal: orthogonally factorize coarse phonetic/tonal trajectories vs fine prosodic/timbre
       factors along the spoken audio conditioning sequence.

Both heads are discarded at export time: runtime checkpoints (`lm_adapter.safetensors` +
`depth_decoder.safetensors`) contain zero OPF parameters and merge 1:1 into stock `model.safetensors`
with zero Rust crate changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_anything_core.audit import audit_opf_geometry
from jepa_anything_core.losses import (
    factor_decorrelation_loss,
    jepa_anything_objective,
)
from jepa_anything_core.opf import (
    OrthogonalityMode,
    OrthogonalFactorProjection,
)


def unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free per-token unit RMS normalization in FP32."""
    xf = x.to(torch.float32)
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


class DedicatedFactorPredictor(nn.Module):
    """Dedicated nonlinear predictor `q_k` for one orthogonal subspace `P_k`."""

    def __init__(self, state_dim: int, factor_dim: int, cond_dim: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim + cond_dim, bottleneck)
        self.norm = nn.LayerNorm(bottleneck)
        self.fc2 = nn.Linear(bottleneck, factor_dim)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z_ctx: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm(self.fc1(torch.cat([z_ctx, cond], dim=-1))))
        return self.fc2(h)


def _make_orthogonal_projection(
    state_dim: int,
    num_factors: int,
    factor_dim: int,
    orthogonality_mode: OrthogonalityMode,
    qr_retraction_frequency: int,
    seed: int,
) -> OrthogonalFactorProjection:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw_mat = torch.empty(state_dim, state_dim, dtype=torch.float64)
    nn.init.orthogonal_(raw_mat, generator=gen)
    raw_init = raw_mat.to(dtype=torch.float32).reshape(num_factors, factor_dim, state_dim)
    if orthogonality_mode == "qr_retraction":
        return OrthogonalFactorProjection(
            state_dim=state_dim,
            num_factors=num_factors,
            factor_dim=factor_dim,
            learnable=True,
            initial_basis=raw_init,
            orthogonality_mode="qr_retraction",
            qr_retraction_frequency=qr_retraction_frequency,
        )
    return OrthogonalFactorProjection(
        state_dim=state_dim,
        num_factors=num_factors,
        factor_dim=factor_dim,
        learnable=True,
        initial_basis=raw_init,
        orthogonality_mode=orthogonality_mode,
    )


def compute_effective_rank(x: torch.Tensor, eps: float = 1e-8) -> float:
    """Roy-Vetterli exponential-entropy effective rank of a 2D representation matrix [N, D]."""
    if x.ndim != 2 or x.shape[0] < 2:
        return 0.0
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    p = (s ** 2) / (s ** 2).sum().clamp_min(eps)
    p = p.clamp_min(eps)
    ent = -(p * p.log()).sum()
    return float(torch.exp(ent).item())


@dataclass(frozen=True)
class DuplexOpfConfig:
    state_dim: int = 2048
    num_factors: int = 8
    factor_dim: int = 256
    cond_dim: int = 64
    predictor_bottleneck: int = 128
    tap_layer_idx: int = 17  # 0-indexed L18 of 24-layer LFM3 backbone
    n_suffix_slots: int = 7  # exact [<|im_end|>, \n, <|im_start|>, assistant, \n, <think>, </think>]
    speaker_horizons: Tuple[int, ...] = (1, 2, 4)
    max_pairs_per_horizon: int = 36
    orthogonality_mode: OrthogonalityMode = "qr_retraction"
    qr_retraction_frequency: int = 25
    orthogonality_weight: float = 1e-3
    factor_activity_weight: float = 0.25
    encoder_variance_weight: float = 0.25
    decorrelation_weight: float = 0.05
    factor_min_std: float = 0.20
    encoder_min_std: float = 0.20
    bank_size: int = 64
    seed: int = 20261228


class ListenerCrossModalOPFHead(nn.Module):
    """Cross-modal OPF aligning continuous 160 ms speech states to frozen stock pure-text states."""

    def __init__(self, cfg: DuplexOpfConfig) -> None:
        super().__init__()
        assert cfg.num_factors * cfg.factor_dim == cfg.state_dim
        self.cfg = cfg
        self.projection = _make_orthogonal_projection(
            cfg.state_dim,
            cfg.num_factors,
            cfg.factor_dim,
            cfg.orthogonality_mode,
            cfg.qr_retraction_frequency,
            cfg.seed,
        )
        # 2 layers (L18, L24) x (n_suffix_slots + 1 pooled user span) = 16 condition IDs
        self.n_slots = cfg.n_suffix_slots + 1
        self.slot_emb = nn.Embedding(2 * self.n_slots, cfg.cond_dim)
        self.factor_predictors = nn.ModuleList([
            DedicatedFactorPredictor(cfg.state_dim, cfg.factor_dim, cfg.cond_dim, bottleneck=cfg.predictor_bottleneck)
            for _ in range(cfg.num_factors)
        ])
        self.register_buffer("ctx_bank", torch.zeros(0, cfg.state_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("tgt_bank", torch.zeros(0, cfg.state_dim, dtype=torch.float32), persistent=False)

    def predict_factors(self, z_ctx: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        cond = self.slot_emb(slot_ids)
        base_factors = self.projection.decompose(z_ctx)
        deltas = torch.stack([pred(z_ctx, cond) for pred in self.factor_predictors], dim=1)
        return base_factors + deltas

    def compute_loss(
        self,
        ctx_states: torch.Tensor,  # [M, d], differentiable (M = 16)
        tgt_states: torch.Tensor,  # [M, d], frozen stock pure-text target
        slot_ids: torch.Tensor,    # [M]
        *,
        update_bank: bool = True,
    ) -> Dict[str, torch.Tensor]:
        z_ctx = unit_rms_norm(ctx_states)
        z_tgt = unit_rms_norm(tgt_states).detach()

        target_factors = self.projection.decompose(z_tgt)
        predicted_factors = self.predict_factors(z_ctx, slot_ids)

        # Combine current differentiable tokens with detached recent bank for stable variance/decorr stats
        if self.ctx_bank.shape[0] > 0:
            bank_ctx = self.ctx_bank.to(device=z_ctx.device, dtype=z_ctx.dtype)
            bank_tgt = self.tgt_bank.to(device=z_tgt.device, dtype=z_tgt.dtype)
            z_ctx_stat = torch.cat([z_ctx, bank_ctx], dim=0)
            tgt_factors_stat = torch.cat([target_factors, self.projection.decompose(bank_tgt)], dim=0)
        else:
            z_ctx_stat = z_ctx
            tgt_factors_stat = target_factors

        # Exact JEPA-Anything 4-term objective (prediction strictly on current sample, variance/act on stat pool)
        pred_loss = F.mse_loss(predicted_factors, target_factors)
        obj_stat = jepa_anything_objective(
            predicted_factors=predicted_factors,
            target_factors=target_factors,
            analysis_basis=self.projection.analysis_basis(),
            context_states=z_ctx_stat,
            orthogonality_weight=self.cfg.orthogonality_weight,
            factor_activity_weight=0.0,  # computed below on stat pool
            encoder_variance_weight=self.cfg.encoder_variance_weight,
            factor_min_std=self.cfg.factor_min_std,
            encoder_min_std=self.cfg.encoder_min_std,
        )
        # Factor activity hinge on full stat pool
        f_std = torch.sqrt(tgt_factors_stat.var(dim=0, unbiased=False) + 1e-4)
        factor_act = F.relu(self.cfg.factor_min_std - f_std).mean()
        decorr = factor_decorrelation_loss(tgt_factors_stat, normalize=True)

        total = (
            pred_loss
            + self.cfg.orthogonality_weight * obj_stat.orthogonality
            + self.cfg.factor_activity_weight * factor_act
            + self.cfg.encoder_variance_weight * obj_stat.encoder_variance
            + self.cfg.decorrelation_weight * decorr
        )

        if update_bank and self.training:
            with torch.no_grad():
                # Keep 1 pooled + 1 boundary vector per sample in FIFO bank so bank spans many utterances
                keep_idx = torch.tensor([0, self.n_slots - 1, self.n_slots, 2 * self.n_slots - 1], device=z_ctx.device)
                keep_idx = keep_idx[keep_idx < z_ctx.shape[0]]
                new_ctx = torch.cat([self.ctx_bank.to(z_ctx.device), z_ctx[keep_idx].detach()], dim=0)
                new_tgt = torch.cat([self.tgt_bank.to(z_tgt.device), z_tgt[keep_idx].detach()], dim=0)
                if new_ctx.shape[0] > self.cfg.bank_size:
                    new_ctx = new_ctx[-self.cfg.bank_size :]
                    new_tgt = new_tgt[-self.cfg.bank_size :]
                self.ctx_bank = new_ctx
                self.tgt_bank = new_tgt

        return {
            "total": total,
            "prediction": pred_loss,
            "orthogonality": obj_stat.orthogonality,
            "factor_activity": factor_act,
            "encoder_variance": obj_stat.encoder_variance,
            "decorrelation": decorr,
        }

    def after_optimizer_step(self, step: int) -> bool:
        try:
            return self.projection.after_optimizer_step(step)
        except torch._C._LinAlgError:
            # LAPACK fp32 gesdd can fail to converge when raw_basis is already nearly exact orthogonal
            # (2,048 repeated singular values ~= 1.0); perform exact fp64 QR retraction on CPU instead.
            with torch.no_grad():
                w = self.projection.raw_basis.detach().cpu().to(dtype=torch.float64)
                flat = w.reshape(self.cfg.state_dim, self.cfg.state_dim)
                q, r = torch.linalg.qr(flat.T, mode="reduced")
                signs = torch.sign(torch.diag(r))
                signs = torch.where(signs == 0, torch.ones_like(signs), signs)
                q = (q * signs.unsqueeze(0)).T.reshape_as(w)
                self.projection.raw_basis.copy_(q.to(device=self.projection.raw_basis.device, dtype=self.projection.raw_basis.dtype))
            return True

    @torch.no_grad()
    def audit(self, heldout_states: torch.Tensor) -> Dict[str, Any]:
        orig_dev = next(self.projection.parameters()).device
        self.projection.to("cpu")
        try:
            z = unit_rms_norm(heldout_states.detach().to("cpu")).to(dtype=torch.float32)
            rep = audit_opf_geometry(
                self.projection,
                z,
                min_standard_deviation=0.10,
                max_cross_factor_correlation=0.25,
            ).to_dict()
            rep["effective_rank_input"] = round(compute_effective_rank(z), 2)
            factors = self.projection.decompose(z).reshape(z.shape[0], -1)
            rep["effective_rank_factors"] = round(compute_effective_rank(factors), 2)
            rep["n_audited_states"] = int(z.shape[0])
            if isinstance(rep.get("factors"), dict):
                rep["factors"].pop("coordinate_standard_deviations", None)
                if isinstance(rep["factors"].get("inactive_coordinates"), list):
                    rep["factors"]["inactive_coordinates_count"] = len(rep["factors"].pop("inactive_coordinates"))
            return rep
        finally:
            self.projection.to(orig_dev)


class SpeakerTemporalOPFHead(nn.Module):
    """Causal multi-horizon temporal OPF over `<|audio_out|>` LM conditioning latents."""

    def __init__(self, cfg: DuplexOpfConfig) -> None:
        super().__init__()
        assert cfg.num_factors * cfg.factor_dim == cfg.state_dim
        self.cfg = cfg
        self.projection = _make_orthogonal_projection(
            cfg.state_dim,
            cfg.num_factors,
            cfg.factor_dim,
            cfg.orthogonality_mode,
            cfg.qr_retraction_frequency,
            cfg.seed + 101,
        )
        self.horizon_emb = nn.Embedding(len(cfg.speaker_horizons), cfg.cond_dim)
        self.factor_predictors = nn.ModuleList([
            DedicatedFactorPredictor(cfg.state_dim, cfg.factor_dim, cfg.cond_dim, bottleneck=cfg.predictor_bottleneck)
            for _ in range(cfg.num_factors)
        ])

    def predict_factors(self, z_ctx: torch.Tensor, h_indices: torch.Tensor) -> torch.Tensor:
        cond = self.horizon_emb(h_indices)
        base_factors = self.projection.decompose(z_ctx)
        deltas = torch.stack([pred(z_ctx, cond) for pred in self.factor_predictors], dim=1)
        return base_factors + deltas

    def compute_loss(self, audio_out_latents: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
        """Compute temporal OPF over `[N_frames, d]` conditioning latents feeding DepthDecoder."""
        n_frames = int(audio_out_latents.shape[0])
        if n_frames < 6:
            return None
        device = audio_out_latents.device
        ctx_chunks, tgt_chunks, h_chunks = [], [], []
        for h_idx, delta in enumerate(self.cfg.speaker_horizons):
            max_c = n_frames - delta
            if max_c <= 2:
                continue
            n_pick = min(max_c, self.cfg.max_pairs_per_horizon)
            if n_pick == max_c:
                idx = torch.arange(max_c, device=device, dtype=torch.long)
            else:
                idx = torch.linspace(0, max_c - 1, steps=n_pick, device=device).round().long().unique(sorted=True)
            ctx_chunks.append(audio_out_latents[idx])
            tgt_chunks.append(audio_out_latents[idx + delta].detach())
            h_chunks.append(torch.full((idx.shape[0],), h_idx, device=device, dtype=torch.long))
        if not ctx_chunks:
            return None

        z_ctx = unit_rms_norm(torch.cat(ctx_chunks, dim=0))
        z_tgt = unit_rms_norm(torch.cat(tgt_chunks, dim=0)).detach()
        h_indices = torch.cat(h_chunks, dim=0)

        target_factors = self.projection.decompose(z_tgt)
        predicted_factors = self.predict_factors(z_ctx, h_indices)
        obj = jepa_anything_objective(
            predicted_factors=predicted_factors,
            target_factors=target_factors,
            analysis_basis=self.projection.analysis_basis(),
            context_states=z_ctx,
            orthogonality_weight=self.cfg.orthogonality_weight,
            factor_activity_weight=self.cfg.factor_activity_weight,
            encoder_variance_weight=self.cfg.encoder_variance_weight,
            factor_min_std=self.cfg.factor_min_std,
            encoder_min_std=self.cfg.encoder_min_std,
        )
        decorr = factor_decorrelation_loss(target_factors, normalize=True)
        total = obj.total + self.cfg.decorrelation_weight * decorr
        return {
            "total": total,
            "prediction": obj.prediction,
            "orthogonality": obj.orthogonality,
            "factor_activity": obj.factor_activity,
            "encoder_variance": obj.encoder_variance,
            "decorrelation": decorr,
        }

    def after_optimizer_step(self, step: int) -> bool:
        try:
            return self.projection.after_optimizer_step(step)
        except torch._C._LinAlgError:
            # LAPACK fp32 gesdd can fail to converge when raw_basis is already nearly exact orthogonal
            # (2,048 repeated singular values ~= 1.0); perform exact fp64 QR retraction on CPU instead.
            with torch.no_grad():
                w = self.projection.raw_basis.detach().cpu().to(dtype=torch.float64)
                flat = w.reshape(self.cfg.state_dim, self.cfg.state_dim)
                q, r = torch.linalg.qr(flat.T, mode="reduced")
                signs = torch.sign(torch.diag(r))
                signs = torch.where(signs == 0, torch.ones_like(signs), signs)
                q = (q * signs.unsqueeze(0)).T.reshape_as(w)
                self.projection.raw_basis.copy_(q.to(device=self.projection.raw_basis.device, dtype=self.projection.raw_basis.dtype))
            return True

    @torch.no_grad()
    def audit(self, heldout_states: torch.Tensor) -> Dict[str, Any]:
        orig_dev = next(self.projection.parameters()).device
        self.projection.to("cpu")
        try:
            z = unit_rms_norm(heldout_states.detach().to("cpu")).to(dtype=torch.float32)
            rep = audit_opf_geometry(
                self.projection,
                z,
                min_standard_deviation=0.10,
                max_cross_factor_correlation=0.25,
            ).to_dict()
            rep["effective_rank_input"] = round(compute_effective_rank(z), 2)
            factors = self.projection.decompose(z).reshape(z.shape[0], -1)
            rep["effective_rank_factors"] = round(compute_effective_rank(factors), 2)
            rep["n_audited_states"] = int(z.shape[0])
            if isinstance(rep.get("factors"), dict):
                rep["factors"].pop("coordinate_standard_deviations", None)
                if isinstance(rep["factors"].get("inactive_coordinates"), list):
                    rep["factors"]["inactive_coordinates_count"] = len(rep["factors"].pop("inactive_coordinates"))
            return rep
        finally:
            self.projection.to(orig_dev)


def forward_hidden_with_tap(
    lora_wrapper: Any,
    *,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    tap_layer_idx: int = 17,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run LFM3 LM returning `(h_tap_mid, h_final_normed)` in a single differentiable pass."""
    lm = lora_wrapper.language_model
    tc = lora_wrapper.text_config
    x = inputs_embeds
    seq_len = x.shape[1]
    position_ids = torch.arange(seq_len, device=x.device, dtype=torch.long).unsqueeze(0)
    masks = lm.create_masks_for_generate(
        config=tc,
        inputs_embeds=x,
        attention_mask=attention_mask,
        past_key_values=None,
        position_ids=position_ids,
    )
    pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for ltype in lm.rotary_emb.layer_types:
        pos_embs[ltype] = lm.rotary_emb(x, position_ids, layer_type=ltype)

    h_tap: Optional[torch.Tensor] = None
    for l in range(int(tc.num_hidden_layers)):
        layer = lm.layers[l]
        ltype = tc.layer_types[l]
        x = layer(
            x,
            position_embeddings=pos_embs.get(ltype),
            attention_mask=masks.get(ltype),
            position_ids=position_ids,
            past_key_values=None,
        )
        if l == tap_layer_idx:
            h_tap = x
    h_final = lm.embedding_norm(x)
    assert h_tap is not None
    return h_tap, h_final


def extract_listener_16_states(
    h_tap: torch.Tensor,      # [1, L, d]
    h_final: torch.Tensor,    # [1, L, d]
    content_start: int,
    content_end: int,
    prompt_end: int,
    n_suffix_slots: int = 7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract 16 aligned states: (mean-pooled user span + 7 exact suffix boundary tokens) x {L18, L24}."""
    suf_start = prompt_end - n_suffix_slots
    assert suf_start >= content_end and content_end > content_start
    pool_tap = h_tap[0, content_start:content_end].mean(dim=0, keepdim=True)
    suf_tap = h_tap[0, suf_start:prompt_end]
    pool_fin = h_final[0, content_start:content_end].mean(dim=0, keepdim=True)
    suf_fin = h_final[0, suf_start:prompt_end]
    states = torch.cat([pool_tap, suf_tap, pool_fin, suf_fin], dim=0)  # [16, d]
    slot_ids = torch.arange(states.shape[0], device=states.device, dtype=torch.long)
    return states, slot_ids
