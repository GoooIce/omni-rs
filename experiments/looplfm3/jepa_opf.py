"""JEPA-Anything Orthogonal Predictive Factorization (OPF) world-model head for LoopLFM3.

Applies `Gen-Verse/JEPA-Anything` (`jepa_anything_core`) directly to LoopLFM3's
recurrent core latent state (`d = 2048`, `K = 8` anonymous predictive coordinates
`pc_000..pc_007`, `r = 256`, `K * r = d`):

- Online context encoder: LoopLFM3 recurrent core output `h_core^{(p)}` at pass `p >= 1`
  (gradients flow directly into `WorkspaceEntry`, `CrossPassMixer`, and Core LoRA).
- Stop-gradient target encoder: frozen stock LFM3-Omni-2B pass-0 core state `stem["s0"]`
  at unobserved future causal horizons `Δ ∈ {1, 2, 4}` within the same instance.
- Dedicated complementary factor predictors: `K` separate horizon- and pass-conditioned
  predictors producing `(K, r)` factor coordinates, synthesized back to a complete
  `d`-dimensional latent state via Moore-Penrose pseudoinverse `compose_state`.
- Exact 4-term `jepa_anything_objective` (`factor_prediction_loss`,
  `projector_orthogonality_loss`, `factor_activity_loss`, `encoder_variance_loss`) plus
  optional `factor_decorrelation_loss` and deterministic `audit_opf_geometry` verification.

This module is training/audit-only; exported `loop-lfm3-v1` adapters stay 100%
wire-compatible with Rust/Burn Metal inference (`crates/lfm3-omni`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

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
    compose_state,
)


def unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free per-token unit RMS normalization in FP32.

    Normalizes hidden states across all 5 Omni modalities (text, image patches,
    audio frames, video frames, speech codebook frames) onto a common O(1)
    coordinate scale for OPF geometry and coordinate-wise activity floors.
    """
    xf = x.to(torch.float32)
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


class DedicatedFactorPredictor(nn.Module):
    """Single predictive pathway for one anonymous OPF coordinate block `pc_k`."""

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


@dataclass(frozen=True)
class LoopJepaOpfConfig:
    state_dim: int = 2048
    num_factors: int = 8
    factor_dim: int = 256
    cond_dim: int = 64
    predictor_bottleneck: int = 128
    horizons: Tuple[int, ...] = (1, 2, 4)
    max_pairs_per_horizon: int = 48
    orthogonality_mode: OrthogonalityMode = "qr_init"
    qr_retraction_frequency: int = 25
    orthogonality_weight: float = 1e-3
    factor_activity_weight: float = 0.5
    encoder_variance_weight: float = 0.5
    decorrelation_weight: float = 0.05
    factor_min_std: float = 0.20
    encoder_min_std: float = 0.20
    seed: int = 42

    def coordinate_ids(self) -> List[str]:
        return [f"pc_{k:03d}" for k in range(self.num_factors)]


class LoopJepaOpfHead(nn.Module):
    """Complete JEPA-Anything OPF auxiliary world-model head for LoopLFM3."""

    def __init__(self, cfg: LoopJepaOpfConfig) -> None:
        super().__init__()
        if cfg.num_factors * cfg.factor_dim != cfg.state_dim:
            raise ValueError(
                f"Complete OPF contract requires K*r == d ({cfg.num_factors}*{cfg.factor_dim} != {cfg.state_dim})"
            )
        self.cfg = cfg

        gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        # Initialize via float64 orthogonal matrix so rank == state_dim (cond == 1.0)
        # even at d=2048, avoiding FP32 matrix_rank default-tolerance false positives.
        raw_mat = torch.empty(cfg.state_dim, cfg.state_dim, dtype=torch.float64)
        nn.init.orthogonal_(raw_mat, generator=gen)
        raw_init = raw_mat.to(dtype=torch.float32).reshape(cfg.num_factors, cfg.factor_dim, cfg.state_dim)
        init_mode: OrthogonalityMode = cfg.orthogonality_mode
        if init_mode == "soft_gram":
            self.projection = OrthogonalFactorProjection(
                state_dim=cfg.state_dim,
                num_factors=cfg.num_factors,
                factor_dim=cfg.factor_dim,
                learnable=True,
                initial_basis=raw_init,
                orthogonality_mode="soft_gram",
            )
        elif init_mode == "qr_retraction":
            self.projection = OrthogonalFactorProjection(
                state_dim=cfg.state_dim,
                num_factors=cfg.num_factors,
                factor_dim=cfg.factor_dim,
                learnable=True,
                initial_basis=raw_init,
                orthogonality_mode="qr_retraction",
                qr_retraction_frequency=cfg.qr_retraction_frequency,
            )
        else:
            self.projection = OrthogonalFactorProjection(
                state_dim=cfg.state_dim,
                num_factors=cfg.num_factors,
                factor_dim=cfg.factor_dim,
                learnable=True,
                initial_basis=raw_init,
                orthogonality_mode="qr_init",
            )

        self.horizon_emb = nn.Embedding(len(cfg.horizons), cfg.cond_dim)
        self.pass_emb = nn.Embedding(4, cfg.cond_dim)
        self.factor_predictors = nn.ModuleList(
            [
                DedicatedFactorPredictor(
                    cfg.state_dim, cfg.factor_dim, cfg.cond_dim, bottleneck=cfg.predictor_bottleneck
                )
                for _ in range(cfg.num_factors)
            ]
        )

    def sample_causal_pairs(
        self,
        ctx_core: torch.Tensor,
        tgt_stock: torch.Tensor,
        *,
        pass_depth: int,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Extract strictly causal `(context[c], target[c + Δ])` pairs within one sequence.

        Args:
            ctx_core: `[1, N, d]` recurrent pass `p >= 1` hidden state (differentiable).
            tgt_stock: `[1, N, d]` frozen pass-0 stock core state (stop-gradient target).
            pass_depth: integer pass count `>= 2` (mapped to pass index `min(pass_depth - 1, 3)`).
        """
        seq_len = int(ctx_core.shape[1])
        device = ctx_core.device
        ctx_chunks: List[torch.Tensor] = []
        tgt_chunks: List[torch.Tensor] = []
        h_chunks: List[torch.Tensor] = []

        for h_idx, delta in enumerate(self.cfg.horizons):
            max_c = seq_len - delta
            if max_c <= 2:
                continue
            n_pick = min(max_c, self.cfg.max_pairs_per_horizon)
            if n_pick == max_c:
                idx = torch.arange(max_c, device=device, dtype=torch.long)
            else:
                idx = torch.linspace(0, max_c - 1, steps=n_pick, device=device).round().long().unique(sorted=True)
            ctx_chunks.append(ctx_core[0, idx, :])
            tgt_chunks.append(tgt_stock[0, idx + delta, :].detach())
            h_chunks.append(torch.full((idx.shape[0],), h_idx, device=device, dtype=torch.long))

        if not ctx_chunks:
            return None

        ctx_samples = torch.cat(ctx_chunks, dim=0)
        tgt_samples = torch.cat(tgt_chunks, dim=0)
        h_indices = torch.cat(h_chunks, dim=0)
        p_idx = max(0, min(pass_depth - 1, 3))
        p_indices = torch.full_like(h_indices, p_idx)
        return ctx_samples, tgt_samples, h_indices, p_indices

    def predict_factors(
        self,
        z_ctx: torch.Tensor,
        h_indices: torch.Tensor,
        p_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Predict `(M, K, r)` factor coordinates through `K` dedicated factor pathways."""
        cond = self.horizon_emb(h_indices) + self.pass_emb(p_indices)
        # Residual transition in OPF coordinate space: predicted u_k = current u_k + delta_k(z_ctx, horizon, pass)
        base_factors = self.projection.decompose(z_ctx)
        deltas = torch.stack([pred(z_ctx, cond) for pred in self.factor_predictors], dim=1)
        return base_factors + deltas

    def synthesize_state(self, predicted_factors: torch.Tensor) -> torch.Tensor:
        """Complete-state synthesis via Moore-Penrose pseudoinverse `(P^T)^dagger`."""
        return compose_state(predicted_factors, self.projection.analysis_basis())

    def compute_loss(
        self,
        ctx_core: torch.Tensor,
        tgt_stock: torch.Tensor,
        *,
        pass_depth: int,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Compute the 4-term `jepa_anything_objective` + optional statistical decorrelation."""
        sampled = self.sample_causal_pairs(ctx_core, tgt_stock, pass_depth=pass_depth)
        if sampled is None:
            return None
        ctx_samples, tgt_samples, h_indices, p_indices = sampled
        z_ctx = unit_rms_norm(ctx_samples)
        z_tgt = unit_rms_norm(tgt_samples).detach()

        # Stop-grad on target encoder output, keep grad into projection.raw_basis per jepa_anything_core contract.
        target_factors = self.projection.decompose(z_tgt)
        predicted_factors = self.predict_factors(z_ctx, h_indices, p_indices)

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
            "n_pairs": torch.tensor(int(z_ctx.shape[0]), device=z_ctx.device),
        }

    def after_optimizer_step(self, step: int) -> bool:
        return self.projection.after_optimizer_step(step)

    @torch.no_grad()
    def audit_representation(
        self,
        heldout_states: torch.Tensor,
        *,
        min_standard_deviation: float = 0.1,
        max_cross_factor_correlation: float = 0.2,
    ) -> Dict[str, object]:
        """Run deterministic `jepa_anything_core.audit.audit_opf_geometry` on held-out states."""
        z = unit_rms_norm(heldout_states).to(dtype=torch.float32)
        report = audit_opf_geometry(
            self.projection,
            z,
            min_standard_deviation=min_standard_deviation,
            max_cross_factor_correlation=max_cross_factor_correlation,
        )
        out = report.to_dict()
        out["coordinate_ids"] = self.cfg.coordinate_ids()
        out["n_audited_tokens"] = int(z.shape[0])
        return out

    @torch.no_grad()
    def eval_multi_horizon_rollout(
        self,
        seq_pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        *,
        pass_depth: int,
    ) -> Dict[str, object]:
        """Evaluate per-horizon factor MSE and Moore-Penrose synthesized state MSE."""
        device = next(self.parameters()).device
        per_h_factor_mse: Dict[int, List[float]] = {h: [] for h in self.cfg.horizons}
        per_h_state_mse: Dict[int, List[float]] = {h: [] for h in self.cfg.horizons}
        p_idx = max(0, min(pass_depth - 1, 3))

        basis = self.projection.analysis_basis()
        flat = basis.reshape(self.cfg.state_dim, self.cfg.state_dim)
        work = flat.float() if flat.dtype in (torch.float16, torch.bfloat16) else flat
        # Precompute Moore-Penrose pseudoinverse once (mathematically identical to compose_state).
        synthesis = torch.linalg.pinv(work).to(dtype=basis.dtype)

        for ctx_core, tgt_stock in seq_pairs:
            seq_len = int(ctx_core.shape[1])
            for h_idx, delta in enumerate(self.cfg.horizons):
                max_c = seq_len - delta
                if max_c <= 2:
                    continue
                n_pick = min(max_c, self.cfg.max_pairs_per_horizon)
                idx = torch.linspace(0, max_c - 1, steps=n_pick, device=device).round().long().unique(sorted=True)
                z_ctx = unit_rms_norm(ctx_core[0, idx, :].to(device))
                z_tgt = unit_rms_norm(tgt_stock[0, idx + delta, :].to(device))
                h_t = torch.full((z_ctx.shape[0],), h_idx, device=device, dtype=torch.long)
                p_t = torch.full((z_ctx.shape[0],), p_idx, device=device, dtype=torch.long)

                tgt_f = self.projection.decompose(z_tgt)
                pred_f = self.predict_factors(z_ctx, h_t, p_t)
                syn_state = torch.einsum("...a,da->...d", pred_f.flatten(start_dim=-2), synthesis)

                per_h_factor_mse[delta].append(float((pred_f - tgt_f).square().mean().item()))
                per_h_state_mse[delta].append(float((syn_state - z_tgt).square().mean().item()))

        return {
            f"h{h}": {
                "n_seqs": len(per_h_factor_mse[h]),
                "factor_mse": sum(per_h_factor_mse[h]) / max(1, len(per_h_factor_mse[h])),
                "synthesized_state_mse": sum(per_h_state_mse[h]) / max(1, len(per_h_state_mse[h])),
            }
            for h in self.cfg.horizons
        }
