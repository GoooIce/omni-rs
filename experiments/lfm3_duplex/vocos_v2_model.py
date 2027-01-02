#!/usr/bin/env python3
"""Self-contained inference-only 60.31M Causal Vocos iSTFT V2 (`HOP=240`, `100 Hz`, 8:1 aligned to LFM3 12.5 Hz h_t).

Matches the exact parameter names, shapes, and streaming causal math of
`artifacts/colab_runs/vocos_v2_60m/vocos_v2_60m_model.py` (`60,309,763` inference params)
with zero training/librosa/discriminator dependencies so `best_post_gan.safetensors` loads
directly with `strict=True` after stripping any optional `aux_*` training keys.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SR: int = 24000
HOP: int = 240       # 100 Hz = 10 ms/frame (exact 8:1 with 12.5 Hz LFM3 h_t)
SUB: int = 120       # 200 Hz = 5 ms subframe (4x overlap with WIN=480)
WIN: int = 480       # 20 ms Hann window
NFFT: int = 1024     # 513 frequency bins
BINS: int = NFFT // 2 + 1

AUX_HEAD_PREFIXES: Tuple[str, ...] = ("aux_pinyin_ctc_head.", "aux_f0_vuv_head.")


def cola_window_scale(win: int = WIN, sub: int = SUB) -> float:
    """Exact COLA scale for periodic Hann(win) at stride `sub` (0.5 for win=480, sub=120)."""
    w = torch.hann_window(int(win), periodic=True, dtype=torch.float64)
    overlap = int(win) // int(sub)
    acc = torch.zeros(int(sub), dtype=torch.float64)
    for k in range(overlap):
        acc += w[k * int(sub) : (k + 1) * int(sub)]
    return float(1.0 / acc.mean().item())


def strip_aux_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip training-only auxiliary head keys (`aux_pinyin_ctc_head.*`, `aux_f0_vuv_head.*`)."""
    return {k: v for k, v in state_dict.items() if not k.startswith(AUX_HEAD_PREFIXES)}


class FrameRMSNorm(nn.Module):
    """Per-frame RMSNorm over channel dimension `(B, C, T)` — zero cross-time stats."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight[None, :, None] + self.bias[None, :, None]


class CausalConv1d(nn.Module):
    """1D convolution with strictly left-only causal padding and exact streaming cache."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.pad_left = (self.kernel_size - 1) * self.dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            groups=groups,
            bias=bias,
        )

    def forward(
        self, x: torch.Tensor, cache: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.pad_left == 0:
            return self.conv(x), cache
        if cache is None:
            x_pad = F.pad(x, (self.pad_left, 0))
            return self.conv(x_pad), None
        x_cat = torch.cat([cache.to(dtype=x.dtype), x], dim=2)
        out = self.conv(x_cat)
        new_cache = x_cat[:, :, -self.pad_left :].detach()
        return out, new_cache


class CausalGatedResBlockV2(nn.Module):
    """Strictly causal depthwise-separable + SiLU-gated residual block with LayerScale."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        dilation: int = 1,
        dropout: float = 0.0,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = FrameRMSNorm(channels)
        self.dw = CausalConv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
        )
        self.pw_gate = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.pw_out = nn.Conv1d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1), float(layer_scale_init)))
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        nn.init.normal_(self.pw_out.weight, std=0.02 / math.sqrt(channels))
        nn.init.zeros_(self.pw_out.bias)

    def forward(
        self, x: torch.Tensor, cache: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.norm(x)
        h, new_cache = self.dw(h, cache=cache)
        a, b = self.pw_gate(h).chunk(2, dim=1)
        h = F.silu(a) * torch.sigmoid(b)
        h = self.drop(h)
        return x + self.gamma * self.pw_out(h), new_cache


class CausalSubPixelUpsample2x(nn.Module):
    """Strictly causal 2x upsampler: expands each frame t into `[2t, 2t+1]` with zero lookahead."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.proj = nn.Conv1d(in_ch, out_ch * 2, kernel_size=1)
        self.out_ch = int(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, t = x.shape
        y = self.proj(x)
        y = y.view(b, 2, self.out_ch, t).permute(0, 2, 3, 1).reshape(b, self.out_ch, 2 * t)
        return F.silu(y)


class CausalIstftOla(nn.Module):
    """Exact-COLA strictly causal streaming iSTFT OLA (`SUB=120, WIN=480, NFFT=1024`)."""

    def __init__(self, win: int = WIN, sub: int = SUB, nfft: int = NFFT) -> None:
        super().__init__()
        self.win_len = int(win)
        self.sub = int(sub)
        self.nfft = int(nfft)
        self.tail_len = self.win_len - self.sub  # 360 samples = 15 ms
        self.causal_delay = self.win_len // 2    # 240 samples = 10 ms
        self.slice_start = (self.nfft - self.win_len) // 2  # 272
        self.slice_end = self.slice_start + self.win_len    # 752
        scale = cola_window_scale(self.win_len, self.sub)
        self.register_buffer(
            "win",
            torch.hann_window(self.win_len, periodic=True, dtype=torch.float32) * float(scale),
            persistent=False,
        )

    def _spec_to_frames(
        self, log_mag: torch.Tensor, raw_cos: torch.Tensor, raw_sin: torch.Tensor
    ) -> torch.Tensor:
        lm = log_mag.to(torch.float32).clamp(-12.0, 6.0)
        mag = torch.exp(lm)
        rc = raw_cos.to(torch.float32)
        rs = raw_sin.to(torch.float32)
        inv_norm = torch.rsqrt(rc * rc + rs * rs + 1e-7)
        spec = torch.complex(mag * (rc * inv_norm), mag * (rs * inv_norm))
        td = torch.fft.irfft(spec, n=self.nfft)
        win = self.win.to(device=td.device, dtype=torch.float32)
        return td[..., self.slice_start : self.slice_end] * win

    def forward_step(
        self,
        log_mag: torch.Tensor,
        raw_cos: torch.Tensor,
        raw_sin: torch.Tensor,
        ola_tail: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev_type = log_mag.device.type if log_mag.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            _, m, _ = log_mag.shape
            frames = self._spec_to_frames(log_mag, raw_cos, raw_sin)
            n = m * self.sub
            total_len = (m - 1) * self.sub + self.win_len
            out = F.fold(
                frames.transpose(1, 2),
                (1, total_len),
                (1, self.win_len),
                stride=(1, self.sub),
            )[:, 0, 0]
            if ola_tail is not None:
                tail = ola_tail.to(device=out.device, dtype=torch.float32)
                out = torch.cat([out[:, : self.tail_len] + tail, out[:, self.tail_len :]], dim=1)
            return out[:, :n], out[:, n:]


@dataclass(frozen=True)
class CausalVocosV2Config:
    arm: str = "vocos_v2_60m"
    in_dim: int = 2048
    d0: int = 1280
    d1: int = 1024
    d2: int = 768
    d3: int = 640
    d_sub: int = 512
    n_blocks: Tuple[int, int, int, int, int] = (4, 4, 5, 6, 3)
    kernels: Tuple[int, int, int, int, int] = (3, 5, 7, 7, 7)
    hop: int = HOP
    sub: int = SUB
    win: int = WIN
    nfft: int = NFFT
    sr: int = SR
    dropout: float = 0.0

    @property
    def bins(self) -> int:
        return self.nfft // 2 + 1

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["n_blocks"] = list(self.n_blocks)
        d["kernels"] = list(self.kernels)
        return d


class CausalVocosIstftHeadV2(nn.Module):
    """60.31M Strictly Causal Vocos iSTFT V2 (`12.5 Hz -> 100 Hz -> 200 Hz`, `HOP=240`)."""

    def __init__(self, cfg: CausalVocosV2Config = CausalVocosV2Config()) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_norm = nn.LayerNorm(cfg.in_dim)
        self.in_proj = nn.Linear(cfg.in_dim, cfg.d0)

        def _stage(ch: int, n_blk: int, k: int, dils: Tuple[int, ...]) -> nn.ModuleList:
            return nn.ModuleList(
                [
                    CausalGatedResBlockV2(
                        ch,
                        kernel_size=k,
                        dilation=dils[i % len(dils)],
                        dropout=cfg.dropout,
                    )
                    for i in range(n_blk)
                ]
            )

        self.stage0 = _stage(cfg.d0, cfg.n_blocks[0], cfg.kernels[0], (1, 2, 4, 1))
        self.up1 = CausalSubPixelUpsample2x(cfg.d0, cfg.d1)
        self.stage1 = _stage(cfg.d1, cfg.n_blocks[1], cfg.kernels[1], (1, 2, 4, 8))
        self.up2 = CausalSubPixelUpsample2x(cfg.d1, cfg.d2)
        self.stage2 = _stage(cfg.d2, cfg.n_blocks[2], cfg.kernels[2], (1, 2, 4, 8, 1))
        self.up3 = CausalSubPixelUpsample2x(cfg.d2, cfg.d3)
        self.stage3 = _stage(cfg.d3, cfg.n_blocks[3], cfg.kernels[3], (1, 2, 4, 8, 1, 2))
        self.norm_100hz = FrameRMSNorm(cfg.d3)

        self.sub_up = CausalSubPixelUpsample2x(cfg.d3, cfg.d_sub)
        self.stage_sub = _stage(cfg.d_sub, cfg.n_blocks[4], cfg.kernels[4], (1, 2, 4))
        self.sub_norm = FrameRMSNorm(cfg.d_sub)
        self.spec_head = nn.Conv1d(cfg.d_sub, 3 * cfg.bins, kernel_size=1)
        with torch.no_grad():
            self.spec_head.weight.mul_(0.3)
            self.spec_head.bias[: cfg.bins].fill_(-3.5)
            self.spec_head.bias[cfg.bins :].zero_()

        self.istft = CausalIstftOla(win=cfg.win, sub=cfg.sub, nfft=cfg.nfft)
        self.causal_delay = self.istft.causal_delay

        self._all_blocks: List[CausalGatedResBlockV2] = (
            list(self.stage0)
            + list(self.stage1)
            + list(self.stage2)
            + list(self.stage3)
            + list(self.stage_sub)
        )

    def num_inference_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_100hz(
        self, h_12_5hz: torch.Tensor, caches: Optional[List[torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], int]:
        x = F.silu(self.in_proj(self.in_norm(h_12_5hz))).transpose(1, 2)
        new_caches: Optional[List[torch.Tensor]] = [] if caches is not None else None
        idx = 0
        for stage, up in (
            (self.stage0, self.up1),
            (self.stage1, self.up2),
            (self.stage2, self.up3),
            (self.stage3, None),
        ):
            for blk in stage:
                c = None if caches is None else caches[idx]
                x, nc = blk(x, cache=c)
                if new_caches is not None:
                    new_caches.append(nc)
                idx += 1
            if up is not None:
                x = up(x)
        return self.norm_100hz(x), new_caches, idx

    def _run_all(
        self, h_12_5hz: torch.Tensor, caches: Optional[List[torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[torch.Tensor]]]:
        feat_100hz, new_caches, idx = self.encode_100hz(h_12_5hz, caches=caches)
        s = self.sub_up(feat_100hz)
        for blk in self.stage_sub:
            c = None if caches is None else caches[idx]
            s, nc = blk(s, cache=c)
            if new_caches is not None:
                new_caches.append(nc)
            idx += 1
        return feat_100hz, self.sub_norm(s), new_caches

    def forward(self, h_12_5hz: torch.Tensor) -> Dict[str, torch.Tensor]:
        _, sub_feat, _ = self._run_all(h_12_5hz)
        raw = self.spec_head(sub_feat).transpose(1, 2)
        log_mag, raw_cos, raw_sin = raw.split(self.cfg.bins, dim=-1)
        wav, _ = self.istft.forward_step(log_mag, raw_cos, raw_sin, ola_tail=None)
        return {
            "wav": wav,
            "log_mag": log_mag,
            "raw_cos": raw_cos,
            "raw_sin": raw_sin,
        }

    @torch.no_grad()
    def init_stream_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, Any]:
        dev = next(self.parameters()).device if device is None else device
        caches = [
            torch.zeros(
                batch_size,
                blk.dw.conv.in_channels,
                blk.dw.pad_left,
                device=dev,
                dtype=dtype,
            )
            for blk in self._all_blocks
        ]
        return {
            "caches": caches,
            "ola_tail": torch.zeros(
                batch_size, self.istft.tail_len, device=dev, dtype=torch.float32
            ),
            "started": False,
        }

    @torch.no_grad()
    def stream_step(
        self, h_chunk: torch.Tensor, state: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        _, sub_feat, new_caches = self._run_all(h_chunk, caches=state["caches"])
        raw = self.spec_head(sub_feat).transpose(1, 2)
        log_mag, raw_cos, raw_sin = raw.split(self.cfg.bins, dim=-1)
        wav, new_tail = self.istft.forward_step(
            log_mag, raw_cos, raw_sin, ola_tail=state["ola_tail"]
        )
        return wav, {"caches": new_caches, "ola_tail": new_tail, "started": True}

    @torch.no_grad()
    def finalize_stream(self, state: Dict[str, Any]) -> torch.Tensor:
        if not state.get("started", True):
            return state["ola_tail"][:, :0].to(torch.float32)
        return state["ola_tail"][:, : self.causal_delay].to(torch.float32)


def load_vocos_v2_safetensors(
    weights_path: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    cfg: CausalVocosV2Config = CausalVocosV2Config(),
) -> CausalVocosIstftHeadV2:
    """Load `best_post_gan.safetensors` strictly into `CausalVocosIstftHeadV2`."""
    from safetensors.torch import load_file

    raw_sd = load_file(str(weights_path), device="cpu")
    clean_sd = strip_aux_state_dict(raw_sd)
    model = CausalVocosIstftHeadV2(cfg)
    model.load_state_dict(clean_sd, strict=True)
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model
