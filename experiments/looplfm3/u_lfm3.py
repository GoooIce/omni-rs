"""U-LFM3-Omni (U-MoLT 12/12 Encoder-Decoder split + annealing) over frozen LFM3-Omni-2B.

Implements the `u-lfm3-v1` experimental architecture contract (ADR-0015):
- Splits LFM3's 24-layer Tri-Hybrid language backbone (`L0..23`) symmetrically at `L11 | L12`:
  * Encoder (`L0..11`: 7 ShortConv + 2 SWA + 3 MoLA Global at `L2, L6, L10`):
    - Loops `r = 1..R`, restarting each pass from the same fused multimodal `inputs_embeds`
      (text + vision + audio + video + speech codebook embeddings).
    - Resets ShortConv (`k=7`) and SWA (`W=256`) state between passes.
    - On passes `r >= 2`, MoLA layers add a zero-initialized per-head gated memory branch
      attending strictly to the prefix `z^(r-1)_(<t)` from the previous pass.
  * Decoder (`L12..23`: 6 ShortConv + 3 SWA + 3 Cross-Global at `L14, L18, L22`, non-recurrent):
    - Supports smooth cross-attention annealing `alpha in [0, 1]`:
      * `alpha = 0.0` matches the stock frozen `LFM3-Omni-2B` layer-for-layer.
      * `alpha = 1.0` reads K/V exclusively from the encoder cut plane `z^R`, bounding
        decoder local receptive field to `6*6 + 3*255 = 801` past tokens (802-token tail
        in hybrid mode; 36 past / 37-token tail in optional `strict_cross` mode).
    - Supports lazy tail-window materialization (`decoder_pos`) for long-context prefill,
      multi-turn conversations, and chunked live-PCM streaming.
    - Supports decoupled depths (`prefill_depth`, `text_decode_depth`, `audio_decode_depth`)
      so high-rate 12.5 Hz speech frames can stay at `R = 1` (`12 KiB/tok` FP16 global KV).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch.utils.checkpoint import checkpoint as grad_checkpoint

FORMAT_NAME = "u-lfm3-v1"
FORMAT_VERSION = 1

DECODER_CONV_LORA_PROJS: Tuple[str, ...] = ("conv.in_proj", "conv.out_proj")
DECODER_ATTN_LORA_PROJS: Tuple[str, ...] = ("self_attn.q_proj", "self_attn.o_proj")
DECODER_FFN_LORA_PROJS: Tuple[str, ...] = ("feed_forward.w1", "feed_forward.w2", "feed_forward.w3")
DEAD_CROSS_SELF_KV_ATTRS: Tuple[str, ...] = ("k_proj", "v_proj", "k_norm")

_FLEX_SWA_MASK_CACHE: Dict[Tuple[int, int, int, str], Any] = {}
_COMPILED_FLEX_ATTN: Any = None
_FLEX_ATTN_CHECKED: bool = False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _get_compiled_flex_attention():
    """Lazily compile PyTorch `flex_attention` on CUDA when available (cached globally)."""
    global _COMPILED_FLEX_ATTN, _FLEX_ATTN_CHECKED
    if not _FLEX_ATTN_CHECKED:
        _FLEX_ATTN_CHECKED = True
        try:
            from torch.nn.attention.flex_attention import flex_attention

            _COMPILED_FLEX_ATTN = torch.compile(flex_attention, dynamic=True)
        except Exception:
            _COMPILED_FLEX_ATTN = None
    return _COMPILED_FLEX_ATTN


def _get_swa_block_mask(n_q: int, n_k: int, window: int, device: torch.device):
    key = (n_q, n_k, window, str(device))
    bm = _FLEX_SWA_MASK_CACHE.get(key)
    if bm is None:
        from torch.nn.attention.flex_attention import create_block_mask

        def _swa_mask(_b, _h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < window)

        bm = create_block_mask(_swa_mask, B=None, H=None, Q_LEN=n_q, KV_LEN=n_k, device=device, _compile=False)
        if len(_FLEX_SWA_MASK_CACHE) >= 8:
            _FLEX_SWA_MASK_CACHE.clear()
        _FLEX_SWA_MASK_CACHE[key] = bm
    return bm


def _build_strict_prefix_blocks(
    n_q: int,
    t_seq: int,
    q_start: int,
) -> List[Tuple[int, int, int, int, bool]]:
    """Decompose strict-prefix mask `0 <= j < min(q_start + i, t_seq)` into disjoint standard blocks.

    Each tuple `(q_lo, q_hi, k_lo, k_hi, is_causal)` represents a dense unmasked (`is_causal=False`)
    or square lower-triangular (`is_causal=True`, `q_hi - q_lo == k_hi - k_lo >= 1`) attention block.
    Every row inside every block has at least one valid key (never all-`-inf`).
    """
    if n_q <= 0 or t_seq <= 0:
        return []
    blocks: List[Tuple[int, int, int, int, bool]] = []
    if q_start == 0:
        if n_q <= 1:
            return blocks
        c_len = min(t_seq, n_q - 1)
        blocks.append((1, 1 + c_len, 0, c_len, True))
        if 1 + c_len < n_q:
            blocks.append((1 + c_len, n_q, 0, c_len, False))
        return blocks

    pre_len = min(t_seq, q_start)
    if pre_len > 0:
        blocks.append((0, n_q, 0, pre_len, False))
    if t_seq > q_start and n_q > 1:
        rem_k = t_seq - q_start
        c_len = min(rem_k, n_q - 1)
        blocks.append((1, 1 + c_len, q_start, q_start + c_len, True))
        if 1 + c_len < n_q:
            blocks.append((1 + c_len, n_q, q_start, q_start + c_len, False))
    return blocks


def _can_use_cuda_fa2_lse(q: torch.Tensor) -> bool:
    return (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] <= 256
        and (q.shape[-1] % 8 == 0)
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention_backward")
    )


def _can_use_cuda_eff_fp32_lse(q: torch.Tensor) -> bool:
    return (
        q.is_cuda
        and q.dtype == torch.float32
        and hasattr(torch.ops.aten, "_scaled_dot_product_efficient_attention")
        and hasattr(torch.ops.aten, "_scaled_dot_product_efficient_attention_backward")
    )


def _tiled_seq_attn_fwd_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    scaling: float,
    block_k: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(N) tiled online-LSE attention forward in FP32 (CPU/MPS/fallback; never materializes [N, T])."""
    b, hq, n_q, d = q.shape
    n_k = k.shape[2]
    device = q.device
    qf = q.float()
    kf = k.float()
    vf = v.float()

    lse = torch.full((b, hq, n_q), float("-inf"), device=device, dtype=torch.float32)
    out = torch.zeros((b, hq, n_q, d), device=device, dtype=torch.float32)
    q_idx = torch.arange(n_q, device=device, dtype=torch.long)[:, None] if is_causal else None

    for j0 in range(0, n_k, block_k):
        j1 = min(n_k, j0 + block_k)
        s = torch.matmul(qf, kf[:, :, j0:j1, :].transpose(-2, -1)) * scaling
        if is_causal:
            assert q_idx is not None
            k_idx = torch.arange(j0, j1, device=device, dtype=torch.long)[None, :]
            valid = k_idx <= q_idx
            has_any = valid.any(dim=-1)  # [N_q]
            safe_valid = valid | ((~has_any[:, None]) & (k_idx == j0))
            s = s.masked_fill(~safe_valid[None, None, :, :], float("-inf"))
            tile_lse = torch.logsumexp(s, dim=-1)
            tile_lse = tile_lse.masked_fill(~has_any[None, None, :], float("-inf"))
            p_tile = torch.softmax(s, dim=-1) * has_any[None, None, :, None].float()
        else:
            tile_lse = torch.logsumexp(s, dim=-1)
            p_tile = torch.softmax(s, dim=-1)
        tile_out = torch.matmul(p_tile, vf[:, :, j0:j1, :])

        new_lse = torch.logaddexp(lse, tile_lse)
        # Avoid `(-inf) - (-inf) = NaN` on rows not yet reached in earlier causal tiles.
        lse_valid = torch.isfinite(lse)
        tile_valid = torch.isfinite(tile_lse)
        w_old = torch.where(lse_valid, torch.exp(torch.where(lse_valid, lse - new_lse, torch.zeros_like(lse))), torch.zeros_like(lse))
        w_new = torch.where(
            tile_valid, torch.exp(torch.where(tile_valid, tile_lse - new_lse, torch.zeros_like(tile_lse))), torch.zeros_like(tile_lse)
        )
        out = out * w_old.unsqueeze(-1) + tile_out * w_new.unsqueeze(-1)
        lse = new_lse
    return out, lse


def _tiled_seq_attn_bwd_lse(
    g: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out_all_fp32: torch.Tensor,
    lse_all_fp32: torch.Tensor,
    is_causal: bool,
    scaling: float,
    block_k: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(N) tiled online-LSE backward using combined `(out_all, lse_all)`."""
    n_q = q.shape[2]
    n_k = k.shape[2]
    device = q.device
    gf = g.float()
    qf = q.float()
    kf = k.float()
    vf = v.float()
    delta = (gf * out_all_fp32).sum(dim=-1, keepdim=True)  # [B, Hq, N_q, 1]

    dq = torch.zeros_like(qf)
    dk = torch.zeros_like(kf)
    dv = torch.zeros_like(vf)
    q_idx = torch.arange(n_q, device=device, dtype=torch.long)[:, None] if is_causal else None

    for j0 in range(0, n_k, block_k):
        j1 = min(n_k, j0 + block_k)
        kj = kf[:, :, j0:j1, :]
        vj = vf[:, :, j0:j1, :]
        s = torch.matmul(qf, kj.transpose(-2, -1)) * scaling
        if is_causal:
            assert q_idx is not None
            k_idx = torch.arange(j0, j1, device=device, dtype=torch.long)[None, :]
            valid = (k_idx <= q_idx)[None, None, :, :]
            p = torch.where(valid, torch.exp(torch.where(valid, s - lse_all_fp32.unsqueeze(-1), torch.zeros_like(s))), torch.zeros_like(s))
        else:
            p = torch.exp(s - lse_all_fp32.unsqueeze(-1))
        dv[:, :, j0:j1, :] = torch.matmul(p.transpose(-2, -1), gf)
        dp = torch.matmul(gf, vj.transpose(-2, -1))
        ds = p * (dp - delta)
        dq = dq + torch.matmul(ds, kj) * scaling
        dk[:, :, j0:j1, :] = torch.matmul(ds.transpose(-2, -1), qf) * scaling
    return dq, dk, dv


class _UnifiedOnlineLSEAttnFn(torch.autograd.Function):
    """Exact O(N)-memory online-LSE single-Softmax attention over disjoint sequence blocks + optional depth KVs.

    Forward merges each sequence block's `(out_b, lse_b)` with the depth KV's `(out_d, lse_d)`
    in FP32 via exact log-sum-exp online combination. Backward passes the COMBINED `(out_all, lse_all)`
    directly into FlashAttention-2 (CUDA BF16/FP16), Memory-Efficient Attention (CUDA FP32), or
    tiled O(N) backward (CPU/MPS), recovering 100% exact single-Softmax gradients with zero O(N^2) matrix.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k_seq: torch.Tensor,
        v_seq: torch.Tensor,
        k_depth: Optional[torch.Tensor],
        v_depth: Optional[torch.Tensor],
        blocks: Tuple[Tuple[int, int, int, int, bool], ...],
        num_kv_groups: int,
        scaling: float,
    ) -> torch.Tensor:
        b, hq, n_q, d = q.shape
        device = q.device
        has_depth = k_depth is not None and v_depth is not None

        if has_depth:
            # k_depth, v_depth: [B, Hkv, N, K, D]
            kd_rep = _repeat_kv(k_depth.flatten(2, 3), num_kv_groups).view(b, hq, n_q, -1, d)
            vd_rep = _repeat_kv(v_depth.flatten(2, 3), num_kv_groups).view(b, hq, n_q, -1, d)
            s_depth = (q.float().unsqueeze(-2) * kd_rep.float()).sum(dim=-1) * scaling  # [B, Hq, N, K]
            lse_all = torch.logsumexp(s_depth, dim=-1)  # [B, Hq, N]
            p_d_local = torch.softmax(s_depth, dim=-1)
            out_all = (p_d_local.unsqueeze(-1) * vd_rep.float()).sum(dim=-2)  # [B, Hq, N, D]
        else:
            s_depth = None
            lse_all = torch.full((b, hq, n_q), float("-inf"), device=device, dtype=torch.float32)
            out_all = torch.zeros((b, hq, n_q, d), device=device, dtype=torch.float32)

        use_fa2 = _can_use_cuda_fa2_lse(q)
        use_eff = (not use_fa2) and _can_use_cuda_eff_fp32_lse(q)
        kernel_kind = "fa2" if use_fa2 else ("eff" if use_eff else "tiled")

        aux_list: List[Any] = []
        for q_lo, q_hi, k_lo, k_hi, is_causal in blocks:
            qb = q[:, :, q_lo:q_hi, :].contiguous()
            kb = _repeat_kv(k_seq[:, :, k_lo:k_hi, :], num_kv_groups).contiguous()
            vb = _repeat_kv(v_seq[:, :, k_lo:k_hi, :], num_kv_groups).contiguous()
            nq_b = q_hi - q_lo

            if kernel_kind == "fa2":
                out_b, lse_raw, cum_q, cum_k, max_q, max_k, rng_state, unused, _ = (
                    torch.ops.aten._scaled_dot_product_flash_attention(
                        qb, kb, vb, dropout_p=0.0, is_causal=is_causal, return_debug_mask=False, scale=scaling
                    )
                )
                lse_b = lse_raw[..., :nq_b].float()
                aux_list.append((lse_raw, cum_q, cum_k, max_q, max_k, rng_state, unused))
            elif kernel_kind == "eff":
                out_b, lse_raw, philox_seed, philox_offset = torch.ops.aten._scaled_dot_product_efficient_attention(
                    qb,
                    kb,
                    vb,
                    attn_bias=None,
                    compute_log_sumexp=True,
                    dropout_p=0.0,
                    is_causal=is_causal,
                    scale=scaling,
                )
                lse_b = lse_raw[..., :nq_b].float()
                aux_list.append((lse_raw, philox_seed, philox_offset))
            else:
                out_b, lse_b = _tiled_seq_attn_fwd_lse(qb, kb, vb, is_causal=is_causal, scaling=scaling)
                aux_list.append(None)

            lse_cur = lse_all[:, :, q_lo:q_hi]
            out_cur = out_all[:, :, q_lo:q_hi, :]
            cur_valid = torch.isfinite(lse_cur)
            if bool(cur_valid.all().item()):
                lse_new = torch.logaddexp(lse_cur, lse_b)
                w_cur = torch.sigmoid(lse_cur - lse_b).unsqueeze(-1)
                w_b = torch.sigmoid(lse_b - lse_cur).unsqueeze(-1)
                out_all[:, :, q_lo:q_hi, :] = w_cur * out_cur + w_b * out_b.float()
                lse_all[:, :, q_lo:q_hi] = lse_new
            else:
                lse_new = torch.logaddexp(lse_cur, lse_b)
                w_cur = torch.where(
                    cur_valid,
                    torch.exp(torch.where(cur_valid, lse_cur - lse_new, torch.zeros_like(lse_cur))),
                    torch.zeros_like(lse_cur),
                )
                w_b = torch.exp(lse_b - lse_new)
                out_all[:, :, q_lo:q_hi, :] = w_cur.unsqueeze(-1) * out_cur + w_b.unsqueeze(-1) * out_b.float()
                lse_all[:, :, q_lo:q_hi] = lse_new

        out_cast = out_all.to(q.dtype)
        ctx.blocks = blocks
        ctx.num_kv_groups = num_kv_groups
        ctx.scaling = scaling
        ctx.kernel_kind = kernel_kind
        ctx.has_depth = has_depth
        ctx.aux_list = aux_list
        if has_depth:
            assert k_depth is not None and v_depth is not None and s_depth is not None
            ctx.save_for_backward(q, k_seq, v_seq, out_cast, lse_all, k_depth, v_depth, s_depth)
        else:
            ctx.save_for_backward(q, k_seq, v_seq, out_cast, lse_all)
        return out_cast

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        q, k_seq, v_seq, out_cast, lse_all = saved[:5]
        blocks = ctx.blocks
        num_kv_groups = ctx.num_kv_groups
        scaling = ctx.scaling
        kernel_kind = ctx.kernel_kind
        has_depth = ctx.has_depth
        aux_list = ctx.aux_list
        b, hq, n_q, d = q.shape
        h_kv = k_seq.shape[1]

        g_contig = grad_out.to(q.dtype).contiguous()
        out_all_fp32 = out_cast.float()
        dq_acc = torch.zeros((b, hq, n_q, d), device=q.device, dtype=torch.float32)
        dk_seq_acc = torch.zeros_like(k_seq, dtype=torch.float32)
        dv_seq_acc = torch.zeros_like(v_seq, dtype=torch.float32)

        dk_depth_out: Optional[torch.Tensor] = None
        dv_depth_out: Optional[torch.Tensor] = None

        if has_depth:
            k_depth, v_depth, s_depth = saved[5:8]
            k_cnt = k_depth.shape[3]
            kd_rep = _repeat_kv(k_depth.flatten(2, 3), num_kv_groups).view(b, hq, n_q, k_cnt, d)
            vd_rep = _repeat_kv(v_depth.flatten(2, 3), num_kv_groups).view(b, hq, n_q, k_cnt, d)
            gf = g_contig.float()
            delta = (gf * out_all_fp32).sum(dim=-1, keepdim=True)  # [B, Hq, N, 1]
            p_d = torch.exp(s_depth - lse_all.unsqueeze(-1))  # [B, Hq, N, K]
            dvd_rep = p_d.unsqueeze(-1) * gf.unsqueeze(-2)
            dp_d = (gf.unsqueeze(-2) * vd_rep.float()).sum(dim=-1)
            ds_d = p_d * (dp_d - delta)
            dq_acc = dq_acc + (ds_d.unsqueeze(-1) * kd_rep.float()).sum(dim=-2) * scaling
            dkd_rep = ds_d.unsqueeze(-1) * q.float().unsqueeze(-2) * scaling
            if num_kv_groups > 1:
                dk_depth_out = dkd_rep.view(b, h_kv, num_kv_groups, n_q, k_cnt, d).sum(dim=2).to(k_depth.dtype)
                dv_depth_out = dvd_rep.view(b, h_kv, num_kv_groups, n_q, k_cnt, d).sum(dim=2).to(v_depth.dtype)
            else:
                dk_depth_out = dkd_rep.to(k_depth.dtype)
                dv_depth_out = dvd_rep.to(v_depth.dtype)

        for (q_lo, q_hi, k_lo, k_hi, is_causal), aux in zip(blocks, aux_list):
            gb = g_contig[:, :, q_lo:q_hi, :].contiguous()
            qb = q[:, :, q_lo:q_hi, :].contiguous()
            kb = _repeat_kv(k_seq[:, :, k_lo:k_hi, :], num_kv_groups).contiguous()
            vb = _repeat_kv(v_seq[:, :, k_lo:k_hi, :], num_kv_groups).contiguous()
            out_b = out_cast[:, :, q_lo:q_hi, :].contiguous()
            lse_b_slice = lse_all[:, :, q_lo:q_hi]
            nq_b = q_hi - q_lo

            if kernel_kind == "fa2":
                lse_raw, cum_q, cum_k, max_q, max_k, rng_state, unused = aux
                lse_bwd = lse_raw.clone()
                lse_bwd[..., :nq_b] = lse_b_slice.to(lse_raw.dtype)
                dq_b, dk_b, dv_b = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                    gb, qb, kb, vb, out_b, lse_bwd, cum_q, cum_k, max_q, max_k, 0.0, is_causal, rng_state, unused, scale=scaling
                )
            elif kernel_kind == "eff":
                lse_raw, philox_seed, philox_offset = aux
                lse_bwd = lse_raw.clone()
                lse_bwd[..., :nq_b] = lse_b_slice.to(lse_raw.dtype)
                dq_b, dk_b, dv_b, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
                    gb,
                    qb,
                    kb,
                    vb,
                    None,
                    out_b,
                    lse_bwd,
                    philox_seed,
                    philox_offset,
                    0.0,
                    [True, True, True, False],
                    is_causal,
                    scale=scaling,
                )
            else:
                dq_b, dk_b, dv_b = _tiled_seq_attn_bwd_lse(
                    gb,
                    qb,
                    kb,
                    vb,
                    out_all_fp32[:, :, q_lo:q_hi, :],
                    lse_b_slice,
                    is_causal=is_causal,
                    scaling=scaling,
                )

            dq_acc[:, :, q_lo:q_hi, :] += dq_b.float()
            if num_kv_groups > 1:
                dk_seq_acc[:, :, k_lo:k_hi, :] += dk_b.float().view(b, h_kv, num_kv_groups, k_hi - k_lo, d).sum(dim=2)
                dv_seq_acc[:, :, k_lo:k_hi, :] += dv_b.float().view(b, h_kv, num_kv_groups, k_hi - k_lo, d).sum(dim=2)
            else:
                dk_seq_acc[:, :, k_lo:k_hi, :] += dk_b.float()
                dv_seq_acc[:, :, k_lo:k_hi, :] += dv_b.float()

        dq_out = dq_acc.to(q.dtype) if ctx.needs_input_grad[0] else None
        dk_seq_out = dk_seq_acc.to(k_seq.dtype) if ctx.needs_input_grad[1] else None
        dv_seq_out = dv_seq_acc.to(v_seq.dtype) if ctx.needs_input_grad[2] else None
        if not ctx.needs_input_grad[3]:
            dk_depth_out = None
        if not ctx.needs_input_grad[4]:
            dv_depth_out = None
        return dq_out, dk_seq_out, dv_seq_out, dk_depth_out, dv_depth_out, None, None, None


def chunked_lm_head_cross_entropy(
    model: "ULfm3Model",
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_tokens: int = 1024,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Memory-frugal exact cross-entropy over `lm_head` without materializing `[B*N, V]` logits.

    Peak logit memory is bounded to `O(chunk_tokens * vocab_size)` (`~256 MiB` at `chunk_tokens=1024`,
    `vocab_size=65536`) while producing bit-equivalent loss and gradients vs full-sequence CE.
    """
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    n_tok = int(t_flat.shape[0])
    if n_tok == 0:
        return hidden.sum().float() * 0.0
    valid_count = (t_flat != ignore_index).sum()
    if int(valid_count.item()) == 0:
        return hidden.sum().float() * 0.0

    w_lm = model.lm_head.weight if model.lm_head is not None else model.language_model.embed_tokens.weight
    b_lm = getattr(model.lm_head, "bias", None) if model.lm_head is not None else None
    c_size = max(1, int(chunk_tokens))

    if n_tok <= c_size:
        logits = F.linear(h_flat, w_lm, b_lm).float()
        return F.cross_entropy(logits, t_flat, ignore_index=ignore_index, reduction="sum") / valid_count.float()

    total_nll = torch.zeros((), device=hidden.device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and (h_flat.requires_grad or w_lm.requires_grad)
    for start in range(0, n_tok, c_size):
        end = min(n_tok, start + c_size)
        h_c = h_flat[start:end]
        t_c = t_flat[start:end]

        def _chunk_loss(hc: torch.Tensor, w: torch.Tensor, tc: torch.Tensor = t_c) -> torch.Tensor:
            lg = F.linear(hc, w, b_lm).float()
            return F.cross_entropy(lg, tc, ignore_index=ignore_index, reduction="sum")

        if use_ckpt:
            total_nll = total_nll + grad_checkpoint(_chunk_loss, h_c, w_lm, use_reentrant=False)
        else:
            total_nll = total_nll + _chunk_loss(h_c, w_lm)
    return total_nll / valid_count.float()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply split-half RoPE in FP32 to `[B, H, N, D]` using `cos/sin: [B, N, D]`."""
    c = cos.unsqueeze(1).float()
    s = sin.unsqueeze(1).float()
    xf = x.float()
    return ((xf * c) + (_rotate_half(xf) * s)).to(x.dtype)


def _repeat_kv(kv: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return kv
    b, h_kv, n, d = kv.shape
    return kv[:, :, None, :, :].expand(b, h_kv, n_rep, n, d).reshape(b, h_kv * n_rep, n, d)


def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def _get_subattr(module: nn.Module, dotted: str) -> Tuple[nn.Module, str, nn.Module]:
    parts = dotted.split(".")
    owner = module
    for p in parts[:-1]:
        owner = getattr(owner, p)
    return owner, parts[-1], getattr(owner, parts[-1])


@dataclass
class UMoltConfig:
    format: str = FORMAT_NAME
    version: int = FORMAT_VERSION
    base_model_type: str = "lfm3_omni"
    hidden_size: int = 2048
    intermediate_size: int = 7680
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    conv_cache_length: int = 7
    sliding_window: int = 256
    norm_eps: float = 1e-5
    split_layer: int = 12
    mola_layers: Tuple[int, ...] = (2, 6, 10)
    cross_global_layers: Tuple[int, ...] = (14, 18, 22)
    cross_swa_layers: Tuple[int, ...] = (12, 16, 20)
    decoder_mode: str = "hybrid"  # "hybrid" (801 past / 802 tail) | "strict_cross" (36 past / 37 tail)
    default_prefill_depth: int = 2
    default_text_decode_depth: int = 1
    default_audio_decode_depth: int = 1
    max_trained_depth: int = 3
    cross_alpha: float = 1.0
    decoder_lora_rank: int = 8
    decoder_lora_alpha: float = 16.0
    mola_causal_inclusive: bool = False  # False: strict prefix j < t | True: causal inclusive j <= t
    encoder_ffn_lora_rank: int = 0  # Encoder LoRA rank (0 disables; field name kept for v1 compat)
    encoder_ffn_lora_alpha: float = 0.0
    encoder_lora_targets: str = "ffn"  # "ffn" | "all" (conv + self_attn q/o + ffn on L0..split-1)
    prompt_encoder_lora: bool = False  # True: single-pass R=1 prefill-only Encoder LoRA (off on decode)
    always_encoder_lora: bool = False  # True: always-on shared Encoder LoRA across all passes & decode
    mola_mode: str = "legacy_gated"  # "legacy_gated" | "unified" (arXiv:2611.34923 Eq. 5 single-softmax MoLA)
    mola_depth_source: str = "own"  # "own" (own KV at j=t) | "x_layer" (MoLA layers <= l at j=t)
    mola_beta: float = 1.0  # [0, 1] prefix memory blend during unified-MoLA annealing
    default_decode_schedule: str = "auto"  # "auto" | "fixed" | "mol" | "mol_hybrid_1" | "mol_hybrid_2"
    weights_file: str = "umolt_adapter.safetensors"
    weights_sha256: str = ""

    def validate(self, layer_types: Optional[Sequence[str]] = None) -> None:
        if self.format != FORMAT_NAME or self.version != FORMAT_VERSION:
            raise ValueError(f"Unsupported U-LFM3 format: {self.format} v{self.version}")
        if self.decoder_mode not in ("hybrid", "strict_cross"):
            raise ValueError(f"decoder_mode must be 'hybrid' or 'strict_cross', got {self.decoder_mode!r}")
        if self.mola_mode not in ("legacy_gated", "unified"):
            raise ValueError(f"mola_mode must be 'legacy_gated' or 'unified', got {self.mola_mode!r}")
        if self.mola_depth_source not in ("own", "x_layer"):
            raise ValueError(f"mola_depth_source must be 'own' or 'x_layer', got {self.mola_depth_source!r}")
        if not (0.0 <= self.mola_beta <= 1.0) or not math.isfinite(self.mola_beta):
            raise ValueError(f"mola_beta must be in [0, 1], got {self.mola_beta}")
        if self.encoder_lora_targets not in ("ffn", "all"):
            raise ValueError(f"encoder_lora_targets must be 'ffn' or 'all', got {self.encoder_lora_targets!r}")
        if self.default_decode_schedule not in ("auto", "fixed", "mol", "mol_hybrid_1", "mol_hybrid_2"):
            raise ValueError(f"Invalid default_decode_schedule {self.default_decode_schedule!r}")
        if not (0 < self.split_layer < self.num_hidden_layers):
            raise ValueError(f"Invalid split_layer {self.split_layer} for {self.num_hidden_layers} layers")
        if not (0.0 <= self.cross_alpha <= 1.0) or not math.isfinite(self.cross_alpha):
            raise ValueError(f"cross_alpha must be in [0, 1], got {self.cross_alpha}")
        if self.default_prefill_depth < 1 or self.default_text_decode_depth < 1 or self.default_audio_decode_depth < 1:
            raise ValueError("All default depths must be >= 1")
        if self.max_trained_depth < 1:
            raise ValueError("max_trained_depth must be >= 1")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.decoder_lora_rank < 0 or self.decoder_lora_rank > self.hidden_size:
            raise ValueError("Invalid decoder_lora_rank")
        if self.encoder_ffn_lora_rank < 0 or self.encoder_ffn_lora_rank > self.hidden_size:
            raise ValueError("Invalid encoder_ffn_lora_rank")
        if any(not (0 <= l < self.split_layer) for l in self.mola_layers):
            raise ValueError(f"mola_layers {self.mola_layers} must lie inside Encoder 0..{self.split_layer - 1}")
        if any(not (self.split_layer <= l < self.num_hidden_layers) for l in self.cross_global_layers):
            raise ValueError(
                f"cross_global_layers {self.cross_global_layers} must lie inside Decoder "
                f"{self.split_layer}..{self.num_hidden_layers - 1}"
            )
        if self.decoder_mode == "strict_cross":
            if any(not (self.split_layer <= l < self.num_hidden_layers) for l in self.cross_swa_layers):
                raise ValueError("cross_swa_layers must lie inside Decoder")
        if layer_types is not None:
            if len(layer_types) != self.num_hidden_layers:
                raise ValueError("layer_types length mismatch")
            for l in self.mola_layers:
                if layer_types[l] != "full_attention":
                    raise ValueError(f"MoLA layer L{l} must be full_attention, got {layer_types[l]!r}")
            for l in self.cross_global_layers:
                if layer_types[l] != "full_attention":
                    raise ValueError(f"Cross-Global layer L{l} must be full_attention, got {layer_types[l]!r}")
            if self.decoder_mode == "strict_cross":
                for l in self.cross_swa_layers:
                    if layer_types[l] != "sliding_attention":
                        raise ValueError(f"Cross-SWA layer L{l} must be sliding_attention, got {layer_types[l]!r}")

    def active_cross_layers(self) -> Tuple[int, ...]:
        if self.decoder_mode == "strict_cross":
            return tuple(sorted(set(self.cross_global_layers) | set(self.cross_swa_layers)))
        return tuple(sorted(set(self.cross_global_layers)))

    def tail_receptive_field(self, layer_types: Sequence[str]) -> int:
        """Exact number of past positions needed before `target_start` for bit-exact decoder outputs."""
        cross_set = set(self.active_cross_layers())
        past = 0
        for l in range(self.split_layer, self.num_hidden_layers):
            ltype = layer_types[l]
            if ltype == "conv":
                past += self.conv_cache_length - 1
            elif ltype == "sliding_attention":
                if l not in cross_set:
                    past += self.sliding_window - 1
            elif ltype == "full_attention":
                if l not in cross_set:
                    raise ValueError(f"Non-cross full_attention at decoder L{l} has unbounded receptive field")
        return past

    @classmethod
    def from_text_config(cls, text_config, **overrides) -> "UMoltConfig":
        layer_types = list(text_config.layer_types)
        split = overrides.pop("split_layer", len(layer_types) // 2)
        mola = overrides.pop("mola_layers", tuple(l for l in range(0, split) if layer_types[l] == "full_attention"))
        cross_g = overrides.pop(
            "cross_global_layers", tuple(l for l in range(split, len(layer_types)) if layer_types[l] == "full_attention")
        )
        cross_s = overrides.pop(
            "cross_swa_layers", tuple(l for l in range(split, len(layer_types)) if layer_types[l] == "sliding_attention")
        )
        cfg = cls(
            hidden_size=int(text_config.hidden_size),
            intermediate_size=int(text_config.intermediate_size),
            num_hidden_layers=int(text_config.num_hidden_layers),
            num_attention_heads=int(text_config.num_attention_heads),
            num_key_value_heads=int(text_config.num_key_value_heads),
            head_dim=int(getattr(text_config, "head_dim", text_config.hidden_size // text_config.num_attention_heads)),
            conv_cache_length=int(getattr(text_config, "conv_L_cache", 7)),
            sliding_window=int(getattr(text_config, "sliding_window", 256)),
            norm_eps=float(getattr(text_config, "norm_eps", 1e-5)),
            split_layer=split,
            mola_layers=mola,
            cross_global_layers=cross_g,
            cross_swa_layers=cross_s,
            **overrides,
        )
        cfg.validate(layer_types)
        return cfg

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "UMoltConfig":
        data = dict(raw)
        data.pop("metadata", None)
        for key in ("mola_layers", "cross_global_layers", "cross_swa_layers"):
            if key in data and isinstance(data[key], list):
                data[key] = tuple(int(x) for x in data[key])
        return cls(**data)  # type: ignore[arg-type]


@dataclass
class UMoltRuntimeOptions:
    prefill_depth: int = 2
    text_decode_depth: int = 1
    audio_decode_depth: int = 1
    cross_alpha: Optional[float] = None
    use_tail_skip: bool = True
    ablate_memory: bool = False
    use_decoder_lora: bool = True
    use_encoder_lora: Optional[bool] = None  # None -> auto (cfg.prompt_encoder_lora on prefill, False on decode)
    decode_schedule: str = "auto"  # "auto" | "fixed" | "mol" | "mol_hybrid_1" | "mol_hybrid_2"
    mola_beta: Optional[float] = None  # None -> cfg.mola_beta


class SimpleLoRALinear(nn.Module):
    """Frozen linear layer with switchable zero-initialized FP32 LoRA overlay."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.lora_a = nn.Parameter(
            torch.randn(rank, self.in_features, dtype=torch.float32) * (1.0 / math.sqrt(self.in_features))
        )
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32))
        self._active: bool = False
        self._prefix_len: Optional[int] = None

    def set_active(self, active: bool, prefix_len: Optional[int] = None) -> None:
        self._active = active
        self._prefix_len = prefix_len if active else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self._active:
            return y
        if self._prefix_len is not None:
            plen = min(int(self._prefix_len), x.shape[1])
            if plen <= 0:
                return y
            if plen < x.shape[1]:
                xp = x[:, :plen, :].float()
                delta_p = F.linear(F.linear(xp, self.lora_a), self.lora_b) * self.scale
                return torch.cat([y[:, :plen, :] + delta_p.to(y.dtype), y[:, plen:, :]], dim=1)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return y + delta.to(y.dtype)


class MoLAMemoryBranch(nn.Module):
    """Memory-over-Loop Attention (MoLA) side branch for Encoder Global GQA layers (`L2/L6/L10`).

    Reads the strict prefix `z^(r-1)_(<t)` from the previous encoder pass using dedicated
    `mem_kv_norm`, `mem_k_proj`, `mem_v_proj`, `mem_k_norm` and a zero-initialized per-head
    `mem_gate`, ensuring zero drift at initialization for both `R = 1` and `R >= 2`.
    """

    def __init__(self, base_layer: nn.Module, cfg: UMoltConfig) -> None:
        super().__init__()
        attn = base_layer.self_attn
        kv_w = cfg.num_key_value_heads * cfg.head_dim
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.norm_eps = cfg.norm_eps

        self.mem_kv_norm = nn.Parameter(base_layer.operator_norm.weight.detach().float().clone())
        self.mem_k_norm = nn.Parameter(attn.k_norm.weight.detach().float().clone())
        self.mem_k_proj = nn.Linear(cfg.hidden_size, kv_w, bias=False, dtype=torch.float32)
        self.mem_v_proj = nn.Linear(cfg.hidden_size, kv_w, bias=False, dtype=torch.float32)
        with torch.no_grad():
            self.mem_k_proj.weight.copy_(attn.k_proj.weight.detach().float())
            if cfg.mola_mode == "unified":
                # Exact pretrained V-subspace initialization so beta: 0 -> 1 anneals smoothly
                # from stock local attention without a random value-space discontinuity.
                self.mem_v_proj.weight.copy_(attn.v_proj.weight.detach().float())
            else:
                # Legacy dual-softmax mode: small non-zero V init paired with zero-init `mem_gate`.
                nn.init.normal_(self.mem_v_proj.weight, mean=0.0, std=0.02)
        self.mem_gate = nn.Parameter(torch.zeros(cfg.num_attention_heads, dtype=torch.float32))
        if cfg.mola_mode == "unified":
            self.mem_gate.requires_grad_(False)
        self.attn_dropout: float = 0.0
        self.attn_backend: str = "auto"  # "auto" | "dense" | "online_lse"

    def project_kv(
        self,
        mem_z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project `mem_z: [B, M, H]` into RoPE-applied `(k_mem, v_mem)` of `[B, Hkv, M, D]`."""
        b, m, _ = mem_z.shape
        normed = _rms_norm_fp32(mem_z, self.mem_kv_norm, self.norm_eps).float()
        k = F.linear(normed, self.mem_k_proj.weight).view(b, m, self.num_kv_heads, self.head_dim)
        k = _rms_norm_fp32(k, self.mem_k_norm, self.norm_eps).transpose(1, 2)
        k = _apply_rope_single(k, cos, sin).to(mem_z.dtype)
        v = F.linear(normed, self.mem_v_proj.weight).view(b, m, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return k, v.to(mem_z.dtype)

    def attend_strict_prefix(
        self,
        q: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        q_start: int,
        *,
        causal_inclusive: bool = False,
    ) -> torch.Tensor:
        """Compute gated memory attention (`k_pos < q_pos` or `k_pos <= q_pos`) in `[B, N, Hq, D]`."""
        b, hq, n, d = q.shape
        total_k = k_mem.shape[2]
        device = q.device

        k_rep = _repeat_kv(k_mem, self.num_kv_groups)
        v_rep = _repeat_kv(v_mem, self.num_kv_groups)
        scores = torch.matmul(q.float(), k_rep.float().transpose(2, 3)) * self.scaling

        q_pos = torch.arange(q_start, q_start + n, device=device, dtype=torch.long)[:, None]
        k_pos = torch.arange(0, total_k, device=device, dtype=torch.long)[None, :]
        if causal_inclusive:
            valid = k_pos <= q_pos
            scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
            weights = torch.softmax(scores, dim=-1)
        else:
            valid = k_pos < q_pos
            has_prefix = q_pos > 0
            # Keep `q_pos == 0` softmax numerically well-defined so gradients never produce NaN.
            safe_valid = valid | ((~has_prefix) & (k_pos == 0))
            scores = scores.masked_fill(~safe_valid[None, None, :, :], float("-inf"))
            weights = torch.softmax(scores, dim=-1) * has_prefix[None, None, :, :].float()
        if self.training and self.attn_dropout > 0.0:
            weights = F.dropout(weights, p=self.attn_dropout, training=True)
        mem_out = torch.matmul(weights.to(v_rep.dtype), v_rep).transpose(1, 2)  # [B, N, Hq, D]
        gate = torch.tanh(self.mem_gate).to(mem_out.dtype).view(1, 1, hq, 1)
        return mem_out * gate

    def attend_unified(
        self,
        q: torch.Tensor,
        k_seq: torch.Tensor,
        v_seq: torch.Tensor,
        depth_kvs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        q_start: int,
        *,
        backend: Optional[str] = None,
    ) -> torch.Tensor:
        """Paper-faithful single-Softmax MoLA (`arXiv:2611.34923` Eqs. 2-5) in `[B, N, Hq, D]`.

        Concatenates strict-prefix sequence memory `j < t` (`k_seq, v_seq`) with current-loop
        local Depth KV `D_cur` at `j = t` (`depth_kvs`, aligned per query position) inside ONE
        Softmax without any loop gate. Because `depth_kvs` is non-empty (`K >= 1`), `t = 0` always
        has finite logits at `j = 0` and never produces all-`-inf` rows or NaN gradients.

        Supports `backend="online_lse"` (O(N)-memory FlashAttention-2 / Efficient / tiled online LSE),
        `backend="dense"` (explicit FP32 score reference), or `backend="auto"` (selects `online_lse`
        automatically on CUDA or when `max(N, T_seq) >= 256` with `attn_dropout == 0`).
        """
        if not depth_kvs:
            raise ValueError("attend_unified requires at least one current-loop depth KV at j=t")
        n = q.shape[2]
        t_seq = k_seq.shape[2]
        device = q.device
        eff_backend = self.attn_backend if backend is None else backend
        if eff_backend not in ("auto", "dense", "online_lse"):
            raise ValueError(f"Unknown attend_unified backend {eff_backend!r}")

        use_online_lse = (
            (not (self.training and self.attn_dropout > 0.0))
            and (
                eff_backend == "online_lse"
                or (eff_backend == "auto" and (q.is_cuda or max(n, t_seq) >= 256))
            )
        )
        if use_online_lse:
            blocks = tuple(_build_strict_prefix_blocks(n, t_seq, q_start))
            if not blocks:
                s_d_list: List[torch.Tensor] = []
                v_d_list: List[torch.Tensor] = []
                for k_d, v_d in depth_kvs:
                    kd_rep = _repeat_kv(k_d, self.num_kv_groups)
                    vd_rep = _repeat_kv(v_d, self.num_kv_groups)
                    s_d_list.append((q.float() * kd_rep.float()).sum(dim=-1, keepdim=True) * self.scaling)
                    v_d_list.append(vd_rep)
                depth_scores = torch.cat(s_d_list, dim=-1)
                depth_vals = torch.stack(v_d_list, dim=-2)
                w_depth = torch.softmax(depth_scores, dim=-1)
                out_depth = (w_depth.to(depth_vals.dtype).unsqueeze(-1) * depth_vals).sum(dim=-2)
                return out_depth.transpose(1, 2).contiguous()

            k_depth = torch.stack([kd for kd, _ in depth_kvs], dim=3).to(q.dtype)  # [B, Hkv, N, K, D]
            v_depth = torch.stack([vd for _, vd in depth_kvs], dim=3).to(q.dtype)
            out = _UnifiedOnlineLSEAttnFn.apply(
                q,
                k_seq.to(q.dtype),
                v_seq.to(q.dtype),
                k_depth,
                v_depth,
                blocks,
                self.num_kv_groups,
                self.scaling,
            )
            return out.transpose(1, 2).contiguous()

        s_d_list = []
        v_d_list = []
        for k_d, v_d in depth_kvs:
            kd_rep = _repeat_kv(k_d, self.num_kv_groups)  # [B, Hq, N, D]
            vd_rep = _repeat_kv(v_d, self.num_kv_groups)  # [B, Hq, N, D]
            s_d = (q.float() * kd_rep.float()).sum(dim=-1, keepdim=True) * self.scaling  # [B, Hq, N, 1]
            s_d_list.append(s_d)
            v_d_list.append(vd_rep)

        depth_scores = torch.cat(s_d_list, dim=-1)  # [B, Hq, N, K]
        depth_vals = torch.stack(v_d_list, dim=-2)  # [B, Hq, N, K, D]

        if t_seq == 0:
            w_depth = torch.softmax(depth_scores, dim=-1)
            if self.training and self.attn_dropout > 0.0:
                w_depth = F.dropout(w_depth, p=self.attn_dropout, training=True)
            out_depth = (w_depth.to(depth_vals.dtype).unsqueeze(-1) * depth_vals).sum(dim=-2)
            return out_depth.transpose(1, 2).contiguous()

        k_seq_rep = _repeat_kv(k_seq, self.num_kv_groups)  # [B, Hq, T_seq, D]
        v_seq_rep = _repeat_kv(v_seq, self.num_kv_groups)  # [B, Hq, T_seq, D]
        seq_scores = torch.matmul(q.float(), k_seq_rep.float().transpose(2, 3)) * self.scaling

        q_pos = torch.arange(q_start, q_start + n, device=device, dtype=torch.long)[:, None]
        k_pos = torch.arange(0, t_seq, device=device, dtype=torch.long)[None, :]
        valid_seq = k_pos < q_pos
        seq_scores = seq_scores.masked_fill(~valid_seq[None, None, :, :], float("-inf"))

        all_scores = torch.cat([seq_scores, depth_scores], dim=-1)  # [B, Hq, N, T_seq + K]
        all_weights = torch.softmax(all_scores, dim=-1)
        if self.training and self.attn_dropout > 0.0:
            all_weights = F.dropout(all_weights, p=self.attn_dropout, training=True)
        all_weights_cast = all_weights.to(v_seq_rep.dtype)
        w_seq = all_weights_cast[..., :t_seq]
        w_depth = all_weights_cast[..., t_seq:]
        out_seq = torch.matmul(w_seq, v_seq_rep)
        out_depth = (w_depth.unsqueeze(-1) * depth_vals).sum(dim=-2)
        return (out_seq + out_depth).transpose(1, 2).contiguous()


class CrossAttentionOverlay(nn.Module):
    """Trainable Cross-KV overlay for Decoder Global (`L14/18/22`) and optional Cross-SWA layers.

    Initialized directly from the frozen base layer's `operator_norm`, `k_proj`, `v_proj`, and
    `k_norm`, enabling smooth annealing `alpha: 0 -> 1` from stock self-attention to pure
    encoder-cut-plane cross-attention without modifying frozen base weights.
    """

    def __init__(self, base_layer: nn.Module, cfg: UMoltConfig, window: Optional[int]) -> None:
        super().__init__()
        attn = base_layer.self_attn
        kv_w = cfg.num_key_value_heads * cfg.head_dim
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.norm_eps = cfg.norm_eps
        self.window = window

        self.cross_kv_norm = nn.Parameter(base_layer.operator_norm.weight.detach().float().clone())
        self.cross_k_norm = nn.Parameter(attn.k_norm.weight.detach().float().clone())
        self.cross_k_proj = nn.Linear(cfg.hidden_size, kv_w, bias=False, dtype=torch.float32)
        self.cross_v_proj = nn.Linear(cfg.hidden_size, kv_w, bias=False, dtype=torch.float32)
        with torch.no_grad():
            self.cross_k_proj.weight.copy_(attn.k_proj.weight.detach().float())
            self.cross_v_proj.weight.copy_(attn.v_proj.weight.detach().float())

    def project_kv(
        self,
        z_enc: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, m, _ = z_enc.shape
        normed = _rms_norm_fp32(z_enc, self.cross_kv_norm, self.norm_eps).float()
        k = F.linear(normed, self.cross_k_proj.weight).view(b, m, self.num_kv_heads, self.head_dim)
        k = _rms_norm_fp32(k, self.cross_k_norm, self.norm_eps).transpose(1, 2)
        k = _apply_rope_single(k, cos, sin).to(z_enc.dtype)
        v = F.linear(normed, self.cross_v_proj.weight).view(b, m, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return k, v.to(z_enc.dtype)


class _PassHybridState:
    """Plain tensor cache for one Encoder loop pass (`L0..split-1`) or Decoder (`split..L-1`)."""

    def __init__(self, *, keep_grad: bool = False) -> None:
        self.keep_grad: bool = keep_grad
        self.conv_states: Dict[int, torch.Tensor] = {}
        self.self_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.mem_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def maybe_detach(self, t: torch.Tensor) -> torch.Tensor:
        return t if self.keep_grad else t.detach()

    def clear(self) -> None:
        self.conv_states.clear()
        self.self_kv.clear()
        self.mem_kv.clear()


class UMoltCache:
    """Explicit incremental + lazy-tail-materialization cache for U-LFM3-Omni.

    Tracks:
    - `total_len`: total tokens already encoded through the Encoder (`0..total_len-1`).
    - `decoder_pos`: how far Decoder local Conv/SWA states have been materialized (`<= total_len`).
    - `enc_passes`: per-pass Encoder states (`0..max_depth-1`), preserving per-pass Conv/SWA/Self-KV
      and strict-prefix MoLA Memory-KV across chunks and decode steps.
    - `z_enc`: concatenated final cut-plane embeddings `[B, total_len, H]`.
    - `cross_kv`: cached projected `(K, V)` per Decoder Cross layer (`[B, Hkv, total_len, D]`).
    - `dec_local`: Decoder local Conv/SWA state at `decoder_pos` (reset cleanly when skipping > tail).
    """

    def __init__(self, max_depth: int) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        self.max_depth = max_depth
        self.total_len: int = 0
        self.decoder_pos: int = 0
        self.enc_passes: List[_PassHybridState] = [_PassHybridState() for _ in range(max_depth)]
        self.mol_state: _PassHybridState = _PassHybridState()
        self.mol_prefilled: bool = False
        self.z_enc: Optional[torch.Tensor] = None
        self.cross_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.dec_local: _PassHybridState = _PassHybridState()
        self.decoder_skipped_tokens: int = 0

    def get_seq_length(self) -> int:
        return self.total_len

    def clear(self) -> None:
        self.total_len = 0
        self.decoder_pos = 0
        for p in self.enc_passes:
            p.clear()
        self.mol_state.clear()
        self.mol_prefilled = False
        self.z_enc = None
        self.cross_kv.clear()
        self.dec_local.clear()
        self.decoder_skipped_tokens = 0


def _causal_or_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_kv_groups: int,
    scaling: float,
    q_start: int,
    k_start: int,
    window: Optional[int],
    backend: str = "auto",
) -> torch.Tensor:
    """Causal (and optional sliding-window) GQA returning `[B, N_q, Hq, D]`.

    Uses O(N) FlashAttention / SDPA / `flex_attention` (or multi-block online-LSE for tail-skipped
    Cross-Global) on CUDA or when `backend='online_lse'`, and falls back to exact FP32 dense scores
    for small CPU/MPS tensors or `backend='dense'`.
    """
    n_q = q.shape[2]
    n_k = k.shape[2]
    device = q.device

    use_fast = backend == "online_lse" or (backend == "auto" and q.is_cuda)
    if use_fast:
        # 1. Full causal or window-contained square self-attention -> native Flash SDPA
        if q_start == k_start and n_q == n_k and (window is None or n_k <= window):
            try:
                out = F.scaled_dot_product_attention(
                    q, k.to(q.dtype), v.to(q.dtype), is_causal=True, scale=scaling, enable_gqa=(num_kv_groups > 1)
                )
                return out.transpose(1, 2).contiguous()
            except TypeError:
                k_rep = _repeat_kv(k.to(q.dtype), num_kv_groups)
                v_rep = _repeat_kv(v.to(q.dtype), num_kv_groups)
                out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True, scale=scaling)
                return out.transpose(1, 2).contiguous()

        # 2. Single-token incremental decode where all keys are in causal/window range -> unmasked SDPA
        if (
            n_q == 1
            and (k_start + n_k - 1) <= q_start
            and (window is None or k_start > (q_start - window))
        ):
            try:
                out = F.scaled_dot_product_attention(
                    q, k.to(q.dtype), v.to(q.dtype), is_causal=False, scale=scaling, enable_gqa=(num_kv_groups > 1)
                )
                return out.transpose(1, 2).contiguous()
            except TypeError:
                k_rep = _repeat_kv(k.to(q.dtype), num_kv_groups)
                v_rep = _repeat_kv(v.to(q.dtype), num_kv_groups)
                out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False, scale=scaling)
                return out.transpose(1, 2).contiguous()

        # 3. Tail-skipped Cross-Global (`window is None`, `q_start > k_start`, `k_start + n_k >= q_start + n_q`):
        #    prefix `[k_start..q_start)` (full) + current `[q_start..q_start+n_q)` (square causal) via online LSE!
        if window is None and q_start > k_start and (k_start + n_k) >= (q_start + n_q):
            pre_len = q_start - k_start
            blocks = (
                (0, n_q, 0, pre_len, False),
                (0, n_q, pre_len, pre_len + n_q, True),
            )
            out = _UnifiedOnlineLSEAttnFn.apply(
                q, k.to(q.dtype), v.to(q.dtype), None, None, blocks, num_kv_groups, scaling
            )
            return out.transpose(1, 2).contiguous()

        # 4. Long sliding-window self-attention (`n_k > window`) on CUDA:
        #    - Fixed 256-aligned lengths (e.g. packed 2048/4096) -> cached `flex_attention` (compiles once).
        #    - Variable multimodal/long-ctx lengths -> `F.scaled_dot_product_attention` with boolean SWA mask
        #      (prevents Dynamo/Inductor recompiling a fresh Triton graph for every distinct length & leaking host RAM).
        if (
            window is not None
            and q.is_cuda
            and q_start == k_start
            and n_q == n_k
            and q.shape[-1] >= 16
        ):
            if n_q >= 1024 and (n_q % 256 == 0):
                flex_fn = _get_compiled_flex_attention()
                if flex_fn is not None:
                    bm = _get_swa_block_mask(n_q, n_k, int(window), device)
                    out = flex_fn(
                        q,
                        k.to(q.dtype),
                        v.to(q.dtype),
                        block_mask=bm,
                        scale=scaling,
                        enable_gqa=(num_kv_groups > 1),
                    )
                    return out.transpose(1, 2).contiguous()
            q_pos = torch.arange(q_start, q_start + n_q, device=device, dtype=torch.long)[:, None]
            k_pos = torch.arange(k_start, k_start + n_k, device=device, dtype=torch.long)[None, :]
            swa_valid = (k_pos <= q_pos) & (k_pos > (q_pos - window))
            out = F.scaled_dot_product_attention(
                q,
                k.to(q.dtype),
                v.to(q.dtype),
                attn_mask=swa_valid[None, None, :, :],
                scale=scaling,
                enable_gqa=(num_kv_groups > 1),
            )
            return out.transpose(1, 2).contiguous()

    k_rep = _repeat_kv(k, num_kv_groups)
    v_rep = _repeat_kv(v, num_kv_groups)
    scores = torch.matmul(q.float(), k_rep.float().transpose(2, 3)) * scaling

    q_pos = torch.arange(q_start, q_start + n_q, device=device, dtype=torch.long)[:, None]
    k_pos = torch.arange(k_start, k_start + n_k, device=device, dtype=torch.long)[None, :]
    valid = k_pos <= q_pos
    if window is not None:
        valid = valid & (k_pos > (q_pos - window))

    scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
    weights = torch.softmax(scores, dim=-1).to(v_rep.dtype)
    return torch.matmul(weights, v_rep).transpose(1, 2).contiguous()


class ULfm3Model(nn.Module):
    """Wraps a frozen LFM3-Omni language backbone into the 12/12 U-LFM3-Omni topology."""

    def __init__(
        self,
        language_model: nn.Module,
        cfg: UMoltConfig,
        lm_head: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.language_model = language_model
        self.text_config = language_model.config
        self.lm_head = lm_head
        self.layer_types: Tuple[str, ...] = tuple(self.text_config.layer_types)
        cfg.validate(self.layer_types)
        self.cfg = cfg
        self.tail_receptive_field: int = cfg.tail_receptive_field(self.layer_types)
        self._backbone_modified: bool = False
        self._backbone_unfrozen: bool = False
        self._attn_backend: str = "auto"

        for p in self.language_model.parameters():
            p.requires_grad_(False)
        if self.lm_head is not None:
            for p in self.lm_head.parameters():
                p.requires_grad_(False)

        device = next(self.language_model.parameters()).device

        self.mola_branches = nn.ModuleDict()
        for l in cfg.mola_layers:
            self.mola_branches[str(l)] = MoLAMemoryBranch(self.language_model.layers[l], cfg).to(device=device)

        self.cross_overlays = nn.ModuleDict()
        for l in cfg.active_cross_layers():
            win = cfg.sliding_window if self.layer_types[l] == "sliding_attention" else None
            self.cross_overlays[str(l)] = CrossAttentionOverlay(self.language_model.layers[l], cfg, window=win).to(
                device=device
            )

        self.encoder_ffn_loras: Dict[int, Dict[str, SimpleLoRALinear]] = {}
        if cfg.encoder_ffn_lora_rank > 0:
            enc_alpha = cfg.encoder_ffn_lora_alpha if cfg.encoder_ffn_lora_alpha > 0.0 else float(cfg.encoder_ffn_lora_rank * 2)
            for l in range(0, cfg.split_layer):
                layer = self.language_model.layers[l]
                ltype = self.layer_types[l]
                if cfg.encoder_lora_targets == "all":
                    enc_projs = (
                        DECODER_CONV_LORA_PROJS + DECODER_FFN_LORA_PROJS
                        if ltype == "conv"
                        else DECODER_ATTN_LORA_PROJS + DECODER_FFN_LORA_PROJS
                    )
                else:
                    enc_projs = DECODER_FFN_LORA_PROJS
                lmap: Dict[str, SimpleLoRALinear] = {}
                for proj_name in enc_projs:
                    owner, attr, mod = _get_subattr(layer, proj_name)
                    base = mod.base if isinstance(mod, SimpleLoRALinear) else mod
                    wrapped = SimpleLoRALinear(base, cfg.encoder_ffn_lora_rank, enc_alpha).to(device=device)
                    setattr(owner, attr, wrapped)
                    lmap[proj_name] = wrapped
                self.encoder_ffn_loras[l] = lmap

        self.decoder_loras: Dict[int, Dict[str, SimpleLoRALinear]] = {}
        if cfg.decoder_lora_rank > 0:
            for l in range(cfg.split_layer, cfg.num_hidden_layers):
                layer = self.language_model.layers[l]
                ltype = self.layer_types[l]
                projs = (
                    DECODER_CONV_LORA_PROJS + DECODER_FFN_LORA_PROJS
                    if ltype == "conv"
                    else DECODER_ATTN_LORA_PROJS + DECODER_FFN_LORA_PROJS
                )
                lmap = {}
                for proj_name in projs:
                    owner, attr, mod = _get_subattr(layer, proj_name)
                    base = mod.base if isinstance(mod, SimpleLoRALinear) else mod
                    wrapped = SimpleLoRALinear(base, cfg.decoder_lora_rank, cfg.decoder_lora_alpha).to(device=device)
                    setattr(owner, attr, wrapped)
                    lmap[proj_name] = wrapped
                self.decoder_loras[l] = lmap

    def _set_encoder_lora_active(self, active: bool, prefix_len: Optional[int] = None) -> None:
        for lmap in self.encoder_ffn_loras.values():
            for lora in lmap.values():
                lora.set_active(active, prefix_len=prefix_len)

    def _set_decoder_lora_active(self, active: bool) -> None:
        for lmap in self.decoder_loras.values():
            for lora in lmap.values():
                lora.set_active(active)

    def _default_runtime(self) -> UMoltRuntimeOptions:
        return UMoltRuntimeOptions(
            prefill_depth=self.cfg.default_prefill_depth,
            text_decode_depth=self.cfg.default_text_decode_depth,
            audio_decode_depth=self.cfg.default_audio_decode_depth,
            cross_alpha=self.cfg.cross_alpha,
            decode_schedule=self.cfg.default_decode_schedule,
            mola_beta=self.cfg.mola_beta,
        )

    def _resolve_schedule(self, rt: UMoltRuntimeOptions, alpha: float) -> str:
        if alpha == 0.0 and not rt.use_decoder_lora:
            return "fixed"
        sched = rt.decode_schedule
        if sched == "auto":
            if (
                not rt.ablate_memory
                and self.cfg.default_decode_schedule in ("mol", "mol_hybrid_1", "mol_hybrid_2")
                and rt.prefill_depth == self.cfg.default_prefill_depth
                and rt.text_decode_depth == self.cfg.default_text_decode_depth
            ):
                sched = self.cfg.default_decode_schedule
            else:
                sched = "fixed"
        if sched not in ("fixed", "mol", "mol_hybrid_1", "mol_hybrid_2"):
            raise ValueError(f"Unknown decode_schedule {sched!r}")
        if sched in ("mol", "mol_hybrid_1", "mol_hybrid_2") and (
            self.cfg.mola_mode != "unified" or len(self.cfg.mola_layers) == 0
        ):
            raise ValueError(f"decode_schedule={sched!r} requires mola_mode='unified' with non-empty mola_layers")
        return sched

    def _resolve_mola_beta(
        self,
        rt: Optional[UMoltRuntimeOptions] = None,
        override: Optional[float] = None,
    ) -> float:
        if override is not None:
            return float(override)
        if rt is not None and rt.mola_beta is not None:
            return float(rt.mola_beta)
        return float(self.cfg.mola_beta)

    def _required_cache_depth(self, rt: UMoltRuntimeOptions) -> int:
        alpha = self.cfg.cross_alpha if rt.cross_alpha is None else float(rt.cross_alpha)
        sched = self._resolve_schedule(rt, alpha)
        if sched == "mol_hybrid_2":
            return max(2, rt.prefill_depth, rt.text_decode_depth, rt.audio_decode_depth)
        return max(1, rt.prefill_depth, rt.text_decode_depth, rt.audio_decode_depth)

    def make_cache(self, max_depth: Optional[int] = None) -> UMoltCache:
        base_d = 2 if self.cfg.default_decode_schedule == "mol_hybrid_2" else 1
        d = max(
            base_d,
            self.cfg.default_prefill_depth,
            self.cfg.default_text_decode_depth,
            self.cfg.default_audio_decode_depth,
        )
        return UMoltCache(max_depth=d if max_depth is None else max_depth)

    @property
    def is_backbone_modified(self) -> bool:
        return self._backbone_modified

    @property
    def is_backbone_unfrozen(self) -> bool:
        return self._backbone_unfrozen

    def set_attention_backend(self, backend: str) -> None:
        """Select attention execution path (`'auto' | 'dense' | 'online_lse'`) across all layers."""
        if backend not in ("auto", "dense", "online_lse"):
            raise ValueError(f"Unknown attention backend {backend!r}")
        self._attn_backend = backend
        for mola in self.mola_branches.values():
            mola.attn_backend = backend  # type: ignore[attr-defined]

    def fold_loras_into_backbone(
        self,
        *,
        allow_conditional_encoder_lora: bool = False,
    ) -> Dict[str, Any]:
        """Fold `encoder_ffn_loras` (L0..split-1) and `decoder_loras` (Lsplit..L-1) into base `nn.Linear`s.

        Computes `W <- (W.float() + scale * (B.float() @ A.float())).to(W.dtype)` in place,
        unwraps all `SimpleLoRALinear` modules so forward/backward runs single dense matmuls,
        and resets LoRA fields in `self.cfg`.
        """
        if self.encoder_ffn_loras and not self.cfg.always_encoder_lora and not allow_conditional_encoder_lora:
            raise ValueError(
                "Refusing to fold conditional (pass>=2 or prefill-only) encoder LoRAs into shared base weights "
                "without allow_conditional_encoder_lora=True; start from an always_encoder_lora=True checkpoint "
                "(such as E4 or V4)."
            )

        folded_enc = 0
        folded_dec = 0
        max_delta = 0.0

        for l_idx, lmap in list(self.encoder_ffn_loras.items()):
            layer = self.language_model.layers[l_idx]
            for proj_name, lora in lmap.items():
                owner, attr, _ = _get_subattr(layer, proj_name)
                base = lora.base
                with torch.no_grad():
                    delta = (lora.lora_b.detach().float() @ lora.lora_a.detach().float()) * lora.scale
                    d_abs = float(delta.abs().max().item()) if delta.numel() > 0 else 0.0
                    if d_abs > max_delta:
                        max_delta = d_abs
                    merged = base.weight.detach().float() + delta.to(device=base.weight.device, dtype=torch.float32)
                    base.weight.copy_(merged.to(dtype=base.weight.dtype))
                setattr(owner, attr, base)
                folded_enc += 1

        for l_idx, lmap in list(self.decoder_loras.items()):
            layer = self.language_model.layers[l_idx]
            for proj_name, lora in lmap.items():
                owner, attr, _ = _get_subattr(layer, proj_name)
                base = lora.base
                with torch.no_grad():
                    delta = (lora.lora_b.detach().float() @ lora.lora_a.detach().float()) * lora.scale
                    d_abs = float(delta.abs().max().item()) if delta.numel() > 0 else 0.0
                    if d_abs > max_delta:
                        max_delta = d_abs
                    merged = base.weight.detach().float() + delta.to(device=base.weight.device, dtype=torch.float32)
                    base.weight.copy_(merged.to(dtype=base.weight.dtype))
                setattr(owner, attr, base)
                folded_dec += 1

        self.encoder_ffn_loras.clear()
        self.decoder_loras.clear()
        self.cfg.encoder_ffn_lora_rank = 0
        self.cfg.encoder_ffn_lora_alpha = 0.0
        self.cfg.prompt_encoder_lora = False
        self.cfg.always_encoder_lora = False
        self.cfg.decoder_lora_rank = 0
        self.cfg.decoder_lora_alpha = 0.0

        if folded_enc > 0 or folded_dec > 0:
            self._backbone_modified = True
        return {
            "folded_encoder_modules": folded_enc,
            "folded_decoder_modules": folded_dec,
            "max_abs_weight_delta": max_delta,
        }

    def unfreeze_language_backbone(
        self,
        *,
        full_omni: Optional[nn.Module] = None,
        freeze_dead_cross_kv: bool = True,
        unfreeze_embedding_norm: bool = True,
    ) -> Dict[str, int]:
        """Unfreeze `language_model.layers[0..L-1]` + `embedding_norm` + overlays for mid-training.

        Hard multimodal boundary invariants:
        - Keeps `embed_tokens`, `lm_head`, and ALL non-language-backbone modules of `full_omni`
          (`vision_tower`, `audio_tower`, multimodal projectors, `depth_decoder`, etc.) FROZEN.
        - Keeps dead `self_attn.{k_proj, v_proj, k_norm}` at `active_cross_layers()` (L14/18/22)
          FROZEN when `freeze_dead_cross_kv=True` (unused once `cross_alpha == 1.0`).
        - Keeps `mola.mem_gate` FROZEN when `cfg.mola_mode == "unified"`.
        """
        if self.encoder_ffn_loras or self.decoder_loras:
            raise RuntimeError(
                "Call fold_loras_into_backbone() before unfreeze_language_backbone() so dense layers "
                "are not doubly parameterized by LoRA wrappers."
            )

        # 1. Freeze entire outer multimodal model (if supplied) plus embedding / lm_head boundaries
        if full_omni is not None:
            for p in full_omni.parameters():
                p.requires_grad_(False)
        for p in self.language_model.parameters():
            p.requires_grad_(False)
        if self.lm_head is not None:
            for p in self.lm_head.parameters():
                p.requires_grad_(False)

        # 2. Unfreeze language_model.layers[0..num_hidden_layers-1]
        for l_idx in range(self.cfg.num_hidden_layers):
            for p in self.language_model.layers[l_idx].parameters():
                p.requires_grad_(True)

        # 3. Re-freeze dead self_attn.{k_proj, v_proj, k_norm} at Cross-Global layers (L14/18/22)
        dead_kv_params = 0
        if freeze_dead_cross_kv:
            for l_idx in self.cfg.active_cross_layers():
                attn = self.language_model.layers[l_idx].self_attn
                for attr_name in DEAD_CROSS_SELF_KV_ATTRS:
                    sub = getattr(attn, attr_name, None)
                    if sub is not None:
                        for p in sub.parameters():
                            p.requires_grad_(False)
                            dead_kv_params += p.numel()

        # 4. Unfreeze final RMSNorm (`embedding_norm`)
        if unfreeze_embedding_norm and hasattr(self.language_model, "embedding_norm"):
            for p in self.language_model.embedding_norm.parameters():
                p.requires_grad_(True)

        # 5. Re-assert frozen `embed_tokens` and `lm_head` (in case weights are tied)
        for p in self.language_model.embed_tokens.parameters():
            p.requires_grad_(False)
        if self.lm_head is not None:
            for p in self.lm_head.parameters():
                p.requires_grad_(False)

        # 6. Enable MoLA branches (excluding unused `mem_gate` in unified mode) and Cross overlays
        is_unified = self.cfg.mola_mode == "unified"
        for mola in self.mola_branches.values():
            for name, p in mola.named_parameters():
                p.requires_grad_(not (is_unified and name == "mem_gate"))
        for p in self.cross_overlays.parameters():
            p.requires_grad_(True)

        # 7. Hard invariant check: zero trainable params in embed_tokens, lm_head, or multimodal towers
        if any(p.requires_grad for p in self.language_model.embed_tokens.parameters()):
            raise AssertionError("embed_tokens must remain frozen during backbone unfreeze")
        if self.lm_head is not None and any(p.requires_grad for p in self.lm_head.parameters()):
            raise AssertionError("lm_head must remain frozen during backbone unfreeze")

        frozen_mm_params = 0
        if full_omni is not None:
            lm_param_ids = {id(p) for p in self.language_model.parameters()}
            lm_head_ids = {id(p) for p in self.lm_head.parameters()} if self.lm_head is not None else set()
            overlay_ids = {id(p) for p in self.mola_branches.parameters()} | {id(p) for p in self.cross_overlays.parameters()}
            allowed_ids = lm_param_ids | lm_head_ids | overlay_ids
            for p in full_omni.parameters():
                if id(p) not in allowed_ids:
                    if p.requires_grad:
                        raise AssertionError("Non-language multimodal parameter leaked requires_grad=True")
                    frozen_mm_params += p.numel()

        self._backbone_unfrozen = True
        self._backbone_modified = True

        backbone_active = sum(p.numel() for p in self.backbone_trainable_parameters())
        mola_active = sum(p.numel() for p in self.mola_branches.parameters() if p.requires_grad)
        cross_active = sum(p.numel() for p in self.cross_overlays.parameters() if p.requires_grad)
        embed_head_ids: Dict[int, nn.Parameter] = {id(p): p for p in self.language_model.embed_tokens.parameters()}
        if self.lm_head is not None:
            for p in self.lm_head.parameters():
                embed_head_ids[id(p)] = p
        frozen_embed_head = sum(p.numel() for p in embed_head_ids.values())
        return {
            "unfrozen_backbone_params": backbone_active,
            "frozen_dead_cross_kv_params": dead_kv_params,
            "frozen_embed_and_lm_head_params": frozen_embed_head,
            "frozen_multimodal_params": frozen_mm_params,
            "active_mola_params": mola_active,
            "active_cross_params": cross_active,
            "total_trainable_params": backbone_active + mola_active + cross_active,
        }

    def backbone_trainable_parameters(self) -> List[nn.Parameter]:
        """Return trainable parameters inside `language_model.layers` and `embedding_norm` (deduplicated)."""
        seen: set[int] = set()
        out: List[nn.Parameter] = []
        for l_idx in range(self.cfg.num_hidden_layers):
            for p in self.language_model.layers[l_idx].parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        if hasattr(self.language_model, "embedding_norm"):
            for p in self.language_model.embedding_norm.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out

    def trainable_parameters(self) -> List[nn.Parameter]:
        seen: set[int] = set()
        params: List[nn.Parameter] = []

        def _add(p: nn.Parameter) -> None:
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)

        for p in self.mola_branches.parameters():
            _add(p)
        for lmap in self.encoder_ffn_loras.values():
            for lora in lmap.values():
                _add(lora.lora_a)
                _add(lora.lora_b)
        for p in self.cross_overlays.parameters():
            _add(p)
        for lmap in self.decoder_loras.values():
            for lora in lmap.values():
                _add(lora.lora_a)
                _add(lora.lora_b)
        for p in self.backbone_trainable_parameters():
            _add(p)
        return params

    def parameter_summary(self) -> Dict[str, int]:
        mola_n = sum(p.numel() for p in self.mola_branches.parameters())
        enc_lora_n = sum(
            lora.lora_a.numel() + lora.lora_b.numel()
            for lmap in self.encoder_ffn_loras.values()
            for lora in lmap.values()
        )
        cross_n = sum(p.numel() for p in self.cross_overlays.parameters())
        lora_n = sum(
            lora.lora_a.numel() + lora.lora_b.numel()
            for lmap in self.decoder_loras.values()
            for lora in lmap.values()
        )
        # Exclude any LoRA parameters already counted above when summarizing unfrozen backbone params
        lora_ids = {
            id(p)
            for group in (self.encoder_ffn_loras, self.decoder_loras)
            for lmap in group.values()
            for lora in lmap.values()
            for p in (lora.lora_a, lora.lora_b)
        }
        backbone_n = sum(p.numel() for p in self.backbone_trainable_parameters() if id(p) not in lora_ids)
        return {
            "mola_params": mola_n,
            "encoder_ffn_lora_params": enc_lora_n,
            "cross_overlay_params": cross_n,
            "decoder_lora_params": lora_n,
            "backbone_trainable_params": backbone_n,
            "total_trainable_params": mola_n + enc_lora_n + cross_n + lora_n + backbone_n,
        }

    def project_logits(self, normed_hidden: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(normed_hidden)
        return F.linear(normed_hidden, self.language_model.embed_tokens.weight)

    def _rope_for_positions(
        self,
        ref_tensor: torch.Tensor,
        start_pos: int,
        length: int,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        pos_ids = torch.arange(start_pos, start_pos + length, device=ref_tensor.device, dtype=torch.long).unsqueeze(0)
        out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for ltype in self.language_model.rotary_emb.layer_types:
            out[ltype] = self.language_model.rotary_emb(ref_tensor, pos_ids, layer_type=ltype)
        return out

    def _run_short_conv(
        self,
        layer_idx: int,
        x_normed: torch.Tensor,
        state_bag: Optional[_PassHybridState],
    ) -> torch.Tensor:
        conv_mod = self.language_model.layers[layer_idx].conv
        k_size = conv_mod.conv_kernel_size
        context = k_size - 1
        bcx = conv_mod.in_proj(x_normed).transpose(-1, -2)  # [B, 3*H, N]
        b_gate, c_gate, v_val = bcx.chunk(3, dim=-2)
        bx = b_gate * v_val  # [B, H, N]

        if context > 0:
            if state_bag is not None and layer_idx in state_bag.conv_states:
                hist = state_bag.conv_states[layer_idx]
            else:
                hist = torch.zeros(bx.shape[0], bx.shape[1], context, device=bx.device, dtype=bx.dtype)
            padded = torch.cat([hist, bx], dim=-1)
            if state_bag is not None:
                state_bag.conv_states[layer_idx] = state_bag.maybe_detach(padded[:, :, -context:])
        else:
            padded = bx

        weight = conv_mod.conv.weight
        bias = conv_mod.conv.bias
        conv_dtype = (
            bx.dtype
            if (torch.is_autocast_enabled() and bx.dtype in (torch.bfloat16, torch.float16))
            else weight.dtype
        )
        conv_out = F.conv1d(
            padded.to(conv_dtype),
            weight=weight.to(conv_dtype),
            bias=(bias.to(conv_dtype) if bias is not None else None),
            padding=0,
            groups=bx.shape[1],
        ).to(bx.dtype)
        y = (c_gate * conv_out).transpose(-1, -2).contiguous()
        return conv_mod.out_proj(y)

    def _run_encoder_attention(
        self,
        layer_idx: int,
        x_normed: torch.Tensor,
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        q_start: int,
        state_bag: Optional[_PassHybridState],
        mem_z_new: Optional[torch.Tensor],
        ablate_memory: bool,
        *,
        is_feedback_pass: bool = False,
        mola_beta: float = 1.0,
        cur_mola_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        layer = self.language_model.layers[layer_idx]
        attn = layer.self_attn
        ltype = self.layer_types[layer_idx]
        cos, sin = pos_embs[ltype]
        b, n, _ = x_normed.shape
        head_dim = attn.head_dim

        q = attn.q_norm(attn.q_proj(x_normed).view(b, n, -1, head_dim)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(x_normed).view(b, n, -1, head_dim)).transpose(1, 2)
        v = attn.v_proj(x_normed).view(b, n, -1, head_dim).transpose(1, 2)
        q = _apply_rope_single(q, cos, sin)
        k = _apply_rope_single(k, cos, sin)

        key = str(layer_idx)
        is_mola_layer = key in self.mola_branches
        if is_mola_layer and cur_mola_kv is not None:
            cur_mola_kv[layer_idx] = (k, v)

        use_unified_mola = (
            self.cfg.mola_mode == "unified"
            and is_feedback_pass
            and not ablate_memory
            and is_mola_layer
        )

        if use_unified_mola:
            mola: MoLAMemoryBranch = self.mola_branches[key]  # type: ignore[assignment]
            k_all = k
            v_all = v
            if mola_beta < 1.0 and state_bag is not None:
                if layer_idx in state_bag.self_kv:
                    pk, pv = state_bag.self_kv[layer_idx]
                    k_all = torch.cat([pk, k], dim=2)
                    v_all = torch.cat([pv, v], dim=2)
                state_bag.self_kv[layer_idx] = (state_bag.maybe_detach(k_all), state_bag.maybe_detach(v_all))

            if mem_z_new is not None:
                km_new, vm_new = mola.project_kv(mem_z_new, cos, sin)
                if state_bag is not None:
                    if layer_idx in state_bag.mem_kv:
                        pkm, pvm = state_bag.mem_kv[layer_idx]
                        k_mem = torch.cat([pkm, km_new], dim=2)
                        v_mem = torch.cat([pvm, vm_new], dim=2)
                    else:
                        k_mem, v_mem = km_new, vm_new
                    state_bag.mem_kv[layer_idx] = (state_bag.maybe_detach(k_mem), state_bag.maybe_detach(v_mem))
                else:
                    k_mem, v_mem = km_new, vm_new
            else:
                if state_bag is not None and layer_idx in state_bag.mem_kv:
                    k_mem, v_mem = state_bag.mem_kv[layer_idx]
                else:
                    k_mem = k[:, :, :0, :]
                    v_mem = v[:, :, :0, :]

            t_mem = k_mem.shape[2]
            if mola_beta >= 1.0 or t_mem == 0:
                k_seq, v_seq = k_mem, v_mem
            else:
                k_seq = (1.0 - mola_beta) * k_all[:, :, :t_mem, :] + mola_beta * k_mem
                v_seq = (1.0 - mola_beta) * v_all[:, :, :t_mem, :] + mola_beta * v_mem

            if self.cfg.mola_depth_source == "x_layer" and cur_mola_kv is not None:
                depth_kvs = [
                    cur_mola_kv[m_l]
                    for m_l in self.cfg.mola_layers
                    if m_l <= layer_idx and m_l in cur_mola_kv
                ]
            else:
                depth_kvs = [(k, v)]

            attended = mola.attend_unified(q, k_seq, v_seq, depth_kvs, q_start=q_start)
        else:
            if state_bag is not None:
                if layer_idx in state_bag.self_kv:
                    pk, pv = state_bag.self_kv[layer_idx]
                    k_all = torch.cat([pk, k], dim=2)
                    v_all = torch.cat([pv, v], dim=2)
                else:
                    k_all, v_all = k, v
                if attn.sliding_window is not None:
                    keep = attn.sliding_window - 1
                    state_bag.self_kv[layer_idx] = (
                        state_bag.maybe_detach(k_all[:, :, -keep:]),
                        state_bag.maybe_detach(v_all[:, :, -keep:]),
                    )
                else:
                    state_bag.self_kv[layer_idx] = (state_bag.maybe_detach(k_all), state_bag.maybe_detach(v_all))
                k_start = q_start + n - k_all.shape[2]
            else:
                k_all, v_all = k, v
                k_start = q_start

            attended = _causal_or_window_attention(
                q,
                k_all,
                v_all,
                num_kv_groups=attn.num_key_value_groups,
                scaling=attn.scaling,
                q_start=q_start,
                k_start=k_start,
                window=attn.sliding_window,
                backend=self._attn_backend,
            )

            # Legacy dual-softmax gated MoLA branch on pass >= 1 (backward compatibility)
            if self.cfg.mola_mode == "legacy_gated" and mem_z_new is not None and not ablate_memory and is_mola_layer:
                mola = self.mola_branches[key]  # type: ignore[assignment]
                km_new, vm_new = mola.project_kv(mem_z_new, cos, sin)
                if state_bag is not None:
                    if layer_idx in state_bag.mem_kv:
                        pkm, pvm = state_bag.mem_kv[layer_idx]
                        k_mem = torch.cat([pkm, km_new], dim=2)
                        v_mem = torch.cat([pvm, vm_new], dim=2)
                    else:
                        k_mem, v_mem = km_new, vm_new
                    state_bag.mem_kv[layer_idx] = (k_mem.detach(), v_mem.detach())
                else:
                    k_mem, v_mem = km_new, vm_new
                attended = attended + mola.attend_strict_prefix(
                    q, k_mem, v_mem, q_start=q_start, causal_inclusive=self.cfg.mola_causal_inclusive
                )

        gate = torch.sigmoid(attn.gate_proj(x_normed)).unsqueeze(-1)
        out = (attended * gate).reshape(b, n, -1).contiguous()
        return attn.o_proj(out)

    def _run_decoder_attention(
        self,
        layer_idx: int,
        x_normed: torch.Tensor,
        pos_embs_q: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        q_start: int,
        dec_state: Optional[_PassHybridState],
        alpha: float,
        z_enc_full: Optional[torch.Tensor],
        pos_embs_z: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
        cross_kv_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    ) -> torch.Tensor:
        layer = self.language_model.layers[layer_idx]
        attn = layer.self_attn
        ltype = self.layer_types[layer_idx]
        cos_q, sin_q = pos_embs_q[ltype]
        b, n_q, _ = x_normed.shape
        head_dim = attn.head_dim

        q = attn.q_norm(attn.q_proj(x_normed).view(b, n_q, -1, head_dim)).transpose(1, 2)
        q = _apply_rope_single(q, cos_q, sin_q)

        key = str(layer_idx)
        is_cross = key in self.cross_overlays and alpha > 0.0

        if not is_cross:
            # Pure stock self-attention (either non-cross SWA or alpha == 0.0)
            k = attn.k_norm(attn.k_proj(x_normed).view(b, n_q, -1, head_dim)).transpose(1, 2)
            v = attn.v_proj(x_normed).view(b, n_q, -1, head_dim).transpose(1, 2)
            k = _apply_rope_single(k, cos_q, sin_q)
            if dec_state is not None:
                if layer_idx in dec_state.self_kv:
                    pk, pv = dec_state.self_kv[layer_idx]
                    k_all = torch.cat([pk, k], dim=2)
                    v_all = torch.cat([pv, v], dim=2)
                else:
                    k_all, v_all = k, v
                if attn.sliding_window is not None:
                    keep = attn.sliding_window - 1
                    dec_state.self_kv[layer_idx] = (k_all[:, :, -keep:].detach(), v_all[:, :, -keep:].detach())
                else:
                    dec_state.self_kv[layer_idx] = (k_all.detach(), v_all.detach())
                k_start = q_start + n_q - k_all.shape[2]
            else:
                k_all, v_all = k, v
                k_start = q_start
            attended = _causal_or_window_attention(
                q,
                k_all,
                v_all,
                num_kv_groups=attn.num_key_value_groups,
                scaling=attn.scaling,
                q_start=q_start,
                k_start=k_start,
                window=attn.sliding_window,
                backend=self._attn_backend,
            )
        elif alpha >= 1.0:
            # Pure Cross-Global (or Cross-SWA in strict_cross): K/V read exclusively from z^R
            overlay: CrossAttentionOverlay = self.cross_overlays[key]  # type: ignore[assignment]
            if cross_kv_cache is not None and layer_idx in cross_kv_cache:
                k_cross, v_cross = cross_kv_cache[layer_idx]
            else:
                assert z_enc_full is not None and pos_embs_z is not None
                cos_z, sin_z = pos_embs_z[ltype]
                k_cross, v_cross = overlay.project_kv(z_enc_full, cos_z, sin_z)
            attended = _causal_or_window_attention(
                q,
                k_cross,
                v_cross,
                num_kv_groups=attn.num_key_value_groups,
                scaling=attn.scaling,
                q_start=q_start,
                k_start=0,
                window=overlay.window,
                backend=self._attn_backend,
            )
        else:
            # Soft annealing `0 < alpha < 1`: requires aligned self and cross streams (no tail skip)
            overlay = self.cross_overlays[key]  # type: ignore[assignment]
            k_self = attn.k_norm(attn.k_proj(x_normed).view(b, n_q, -1, head_dim)).transpose(1, 2)
            v_self = attn.v_proj(x_normed).view(b, n_q, -1, head_dim).transpose(1, 2)
            k_self = _apply_rope_single(k_self, cos_q, sin_q)

            if cross_kv_cache is not None and layer_idx in cross_kv_cache:
                k_cross_all, v_cross_all = cross_kv_cache[layer_idx]
            else:
                assert z_enc_full is not None and pos_embs_z is not None
                cos_z, sin_z = pos_embs_z[ltype]
                k_cross_all, v_cross_all = overlay.project_kv(z_enc_full, cos_z, sin_z)

            if dec_state is not None:
                if layer_idx in dec_state.self_kv:
                    pk, pv = dec_state.self_kv[layer_idx]
                    k_self_all = torch.cat([pk, k_self], dim=2)
                    v_self_all = torch.cat([pv, v_self], dim=2)
                else:
                    k_self_all, v_self_all = k_self, v_self
                if attn.sliding_window is not None:
                    keep = attn.sliding_window - 1
                    dec_state.self_kv[layer_idx] = (
                        k_self_all[:, :, -keep:].detach(),
                        v_self_all[:, :, -keep:].detach(),
                    )
                else:
                    dec_state.self_kv[layer_idx] = (k_self_all.detach(), v_self_all.detach())
                k_start = q_start + n_q - k_self_all.shape[2]
                k_cross_aligned = k_cross_all[:, :, k_start : q_start + n_q, :]
                v_cross_aligned = v_cross_all[:, :, k_start : q_start + n_q, :]
            else:
                k_self_all, v_self_all = k_self, v_self
                k_start = q_start
                k_cross_aligned = k_cross_all[:, :, q_start : q_start + n_q, :]
                v_cross_aligned = v_cross_all[:, :, q_start : q_start + n_q, :]

            k_mix = (1.0 - alpha) * k_self_all + alpha * k_cross_aligned
            v_mix = (1.0 - alpha) * v_self_all + alpha * v_cross_aligned
            attended = _causal_or_window_attention(
                q,
                k_mix,
                v_mix,
                num_kv_groups=attn.num_key_value_groups,
                scaling=attn.scaling,
                q_start=q_start,
                k_start=k_start,
                window=attn.sliding_window,
                backend=self._attn_backend,
            )

        gate = torch.sigmoid(attn.gate_proj(x_normed)).unsqueeze(-1)
        out = (attended * gate).reshape(b, n_q, -1).contiguous()
        return attn.o_proj(out)

    def _run_layer_block(
        self,
        layer_idx: int,
        x: torch.Tensor,
        op_out: torch.Tensor,
    ) -> torch.Tensor:
        layer = self.language_model.layers[layer_idx]
        if layer.use_sandwich_norm:
            op_out = layer.post_operator_norm(op_out)
        h = x + op_out
        ffn_out = layer.feed_forward(layer.ffn_norm(h))
        if layer.use_sandwich_norm:
            ffn_out = layer.post_ffn_norm(ffn_out)
        return h + ffn_out

    def _run_encoder_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        q_start: int,
        state_bag: Optional[_PassHybridState],
        mem_z_new: Optional[torch.Tensor],
        ablate_memory: bool,
        *,
        is_feedback_pass: bool = False,
        mola_beta: float = 1.0,
        cur_mola_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        layer = self.language_model.layers[layer_idx]
        normed = layer.operator_norm(x)
        if self.layer_types[layer_idx] == "conv":
            op_out = self._run_short_conv(layer_idx, normed, state_bag)
        else:
            op_out = self._run_encoder_attention(
                layer_idx,
                normed,
                pos_embs,
                q_start,
                state_bag,
                mem_z_new,
                ablate_memory,
                is_feedback_pass=is_feedback_pass,
                mola_beta=mola_beta,
                cur_mola_kv=cur_mola_kv,
            )
        return self._run_layer_block(layer_idx, x, op_out)

    def _run_single_encoder_pass(
        self,
        x_in: torch.Tensor,
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        *,
        q_start: int,
        state_bag: Optional[_PassHybridState],
        pass_mem: Optional[torch.Tensor],
        is_feedback_pass: bool,
        mola_beta: float,
        ablate_memory: bool,
        use_enc_lora: bool,
        enc_lora_plen: Optional[int] = None,
    ) -> torch.Tensor:
        x = x_in
        cur_mola_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._set_encoder_lora_active(use_enc_lora, prefix_len=enc_lora_plen)
        try:
            for l in range(0, self.cfg.split_layer):
                x = self._run_encoder_layer(
                    l,
                    x,
                    pos_embs,
                    q_start,
                    state_bag,
                    pass_mem,
                    ablate_memory,
                    is_feedback_pass=is_feedback_pass,
                    mola_beta=mola_beta,
                    cur_mola_kv=cur_mola_kv,
                )
        finally:
            self._set_encoder_lora_active(False)
        return x

    def _append_mola_mem_kv(
        self,
        mol_bag: _PassHybridState,
        z_chunk: torch.Tensor,
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        for l_str, mola in self.mola_branches.items():
            l_idx = int(l_str)
            cos_m, sin_m = pos_embs[self.layer_types[l_idx]]
            km_new, vm_new = mola.project_kv(z_chunk, cos_m, sin_m)
            km_store = mol_bag.maybe_detach(km_new)
            vm_store = mol_bag.maybe_detach(vm_new)
            if l_idx in mol_bag.mem_kv:
                pkm, pvm = mol_bag.mem_kv[l_idx]
                mol_bag.mem_kv[l_idx] = (torch.cat([pkm, km_store], dim=2), torch.cat([pvm, vm_store], dim=2))
            else:
                mol_bag.mem_kv[l_idx] = (km_store, vm_store)

    def _run_decoder_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        pos_embs_q: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        q_start: int,
        dec_state: Optional[_PassHybridState],
        alpha: float,
        z_enc_full: Optional[torch.Tensor],
        pos_embs_z: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
        cross_kv_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    ) -> torch.Tensor:
        layer = self.language_model.layers[layer_idx]
        normed = layer.operator_norm(x)
        if self.layer_types[layer_idx] == "conv":
            op_out = self._run_short_conv(layer_idx, normed, dec_state)
        else:
            op_out = self._run_decoder_attention(
                layer_idx,
                normed,
                pos_embs_q,
                q_start,
                dec_state,
                alpha,
                z_enc_full,
                pos_embs_z,
                cross_kv_cache,
            )
        return self._run_layer_block(layer_idx, x, op_out)

    def encode_chunk(
        self,
        inputs_embeds: torch.Tensor,
        *,
        depth: int,
        cache: Optional[UMoltCache] = None,
        ablate_memory: bool = False,
        return_all_passes: bool = False,
        use_checkpointing: bool = False,
        use_prompt_encoder_lora: bool = False,
        schedule: str = "fixed",
        is_prefill: bool = True,
        mola_beta: Optional[float] = None,
        project_cross_kv: bool = True,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run Encoder (`L0..split-1`) under `fixed`, `mol`, `mol_hybrid_1`, or `mol_hybrid_2`.

        Returns `(z_final_chunk, all_pass_chunks)`.
        """
        beta_val = self._resolve_mola_beta(None, override=mola_beta)
        q_start = cache.total_len if cache is not None else 0
        n = inputs_embeds.shape[1]

        if schedule in ("mol", "mol_hybrid_1", "mol_hybrid_2"):
            if self.cfg.mola_mode != "unified" or len(self.cfg.mola_layers) == 0:
                raise ValueError(f"schedule={schedule!r} requires mola_mode='unified' with non-empty mola_layers")

        all_z: List[torch.Tensor] = []

        if schedule == "mol" or (
            schedule in ("mol_hybrid_1", "mol_hybrid_2")
            and (not is_prefill or (cache is not None and cache.mol_prefilled))
        ):
            # Single-traversal recursive feedback F_t (`arXiv:2611.34923` Eqs. 9-10):
            # processes each token with 1 Encoder traversal over `mol_state`, then commits
            # `project_kv(z_t)` into `mol_state.mem_kv` for all subsequent steps.
            mol_bag = cache.mol_state if cache is not None else _PassHybridState()
            if cache is not None and schedule in ("mol_hybrid_1", "mol_hybrid_2") and not cache.mol_prefilled:
                cache.mol_prefilled = True
                if beta_val >= 1.0:
                    for p_bag in cache.enc_passes:
                        p_bag.clear()
            use_enc_lora = bool(self.encoder_ffn_loras) and (
                use_prompt_encoder_lora or self.cfg.always_encoder_lora
            )
            z_tokens: List[torch.Tensor] = []
            for step in range(n):
                t_pos = q_start + step
                x_tok = inputs_embeds[:, step : step + 1, :]
                pos_tok = self._rope_for_positions(x_tok, t_pos, 1)
                z_tok = self._run_single_encoder_pass(
                    x_tok,
                    pos_tok,
                    q_start=t_pos,
                    state_bag=mol_bag,
                    pass_mem=None,
                    is_feedback_pass=True,
                    mola_beta=beta_val,
                    ablate_memory=ablate_memory,
                    use_enc_lora=use_enc_lora,
                )
                if not ablate_memory:
                    self._append_mola_mem_kv(mol_bag, z_tok, pos_tok)
                z_tokens.append(z_tok)
            z_final = z_tokens[0] if n == 1 else torch.cat(z_tokens, dim=1)
            all_z.append(z_final)
            pos_embs = self._rope_for_positions(inputs_embeds, q_start, n) if (cache is not None and project_cross_kv) else {}
        else:
            eff_depth = (
                1
                if schedule == "mol_hybrid_1"
                else (2 if schedule == "mol_hybrid_2" else depth)
            )
            if eff_depth < 1:
                raise ValueError(f"depth must be >= 1, got {eff_depth}")
            if cache is not None and eff_depth > cache.max_depth:
                raise ValueError(f"depth {eff_depth} exceeds cache.max_depth {cache.max_depth}")

            pos_embs = self._rope_for_positions(inputs_embeds, q_start, n)
            mem_z_prev: Optional[torch.Tensor] = None
            for p in range(eff_depth):
                x = inputs_embeds  # Restart every pass from fused `e(x_t)` (no residual carry)
                state_bag = cache.enc_passes[p] if cache is not None else None
                pass_mem = mem_z_prev if p >= 1 else None
                is_fb = p >= 1
                use_enc_lora = bool(self.encoder_ffn_loras) and ((p >= 1) or (p == 0 and use_prompt_encoder_lora))
                if use_checkpointing and p >= 1 and state_bag is None and pass_mem is not None:
                    def _enc_pass_fn(
                        inp: torch.Tensor,
                        mz: torch.Tensor,
                        _elora: bool = use_enc_lora,
                        _fb: bool = is_fb,
                    ) -> torch.Tensor:
                        return self._run_single_encoder_pass(
                            inp,
                            pos_embs,
                            q_start=q_start,
                            state_bag=None,
                            pass_mem=mz,
                            is_feedback_pass=_fb,
                            mola_beta=beta_val,
                            ablate_memory=ablate_memory,
                            use_enc_lora=_elora,
                        )

                    x = grad_checkpoint(_enc_pass_fn, x, pass_mem, use_reentrant=False)
                else:
                    x = self._run_single_encoder_pass(
                        x,
                        pos_embs,
                        q_start=q_start,
                        state_bag=state_bag,
                        pass_mem=pass_mem,
                        is_feedback_pass=is_fb,
                        mola_beta=beta_val,
                        ablate_memory=ablate_memory,
                        use_enc_lora=use_enc_lora,
                    )
                mem_z_prev = x
                if return_all_passes or p == eff_depth - 1:
                    all_z.append(x)

            z_final = mem_z_prev
            assert z_final is not None

            if cache is not None and schedule in ("mol_hybrid_1", "mol_hybrid_2"):
                # Populate `mol_state` from Loop-k (`k = eff_depth`): freeze Loop-k local Conv/SWA
                # states on `< P` and project prompt memory KV from `z^{(k)}_{<P}` (Eq. 10).
                src_bag = cache.enc_passes[eff_depth - 1]
                mola_set = set(self.cfg.mola_layers)
                cache.mol_state.conv_states = {l_i: t.clone() for l_i, t in src_bag.conv_states.items()}
                cache.mol_state.self_kv = {
                    l_i: (kv[0].clone(), kv[1].clone())
                    for l_i, kv in src_bag.self_kv.items()
                    if (beta_val < 1.0 or l_i not in mola_set)
                }
                if not ablate_memory:
                    self._append_mola_mem_kv(cache.mol_state, z_final, pos_embs)

        if cache is not None:
            cache.z_enc = z_final.detach() if cache.z_enc is None else torch.cat([cache.z_enc, z_final.detach()], dim=1)
            if project_cross_kv:
                for l_str, overlay in self.cross_overlays.items():
                    l_idx = int(l_str)
                    ltype = self.layer_types[l_idx]
                    cos_z, sin_z = pos_embs[ltype]
                    kc_new, vc_new = overlay.project_kv(z_final, cos_z, sin_z)
                    if l_idx in cache.cross_kv:
                        pkc, pvc = cache.cross_kv[l_idx]
                        cache.cross_kv[l_idx] = (
                            torch.cat([pkc, kc_new.detach()], dim=2),
                            torch.cat([pvc, vc_new.detach()], dim=2),
                        )
                    else:
                        cache.cross_kv[l_idx] = (kc_new.detach(), vc_new.detach())
            cache.total_len += n

        return z_final, all_z

    def materialize_decoder(
        self,
        cache: UMoltCache,
        *,
        target_start: Optional[int] = None,
        alpha: float = 1.0,
        use_tail_skip: bool = True,
        use_decoder_lora: bool = True,
    ) -> torch.Tensor:
        """Materialize Decoder outputs on `[target_start .. cache.total_len)` with lazy tail skip.

        When `alpha == 1.0` and `use_tail_skip=True`, any unmaterialized prefix earlier than
        `needed_start = max(0, target_start - tail_receptive_field)` is mathematically skipped
        without losing exactness on `[target_start .. cache.total_len)` or future decode steps.
        """
        assert cache.z_enc is not None and cache.total_len > 0
        total_len = cache.total_len
        t_start = (total_len - 1) if target_start is None else max(0, min(target_start, total_len - 1))

        can_skip = use_tail_skip and alpha >= 1.0
        needed_start = max(0, t_start - self.tail_receptive_field) if can_skip else 0

        if cache.decoder_pos < needed_start:
            # Skip prefix `[cache.decoder_pos .. needed_start)` and cleanly reset local Conv/SWA
            cache.decoder_skipped_tokens += needed_start - cache.decoder_pos
            cache.dec_local.clear()
            run_start = needed_start
        elif cache.decoder_pos < total_len:
            run_start = cache.decoder_pos
        else:
            raise RuntimeError("Decoder is already materialized up to cache.total_len")

        x = cache.z_enc[:, run_start:total_len, :]
        run_len = total_len - run_start
        pos_embs_q = self._rope_for_positions(x, run_start, run_len)

        self._set_decoder_lora_active(use_decoder_lora)
        try:
            for l in range(self.cfg.split_layer, self.cfg.num_hidden_layers):
                x = self._run_decoder_layer(
                    l,
                    x,
                    pos_embs_q,
                    q_start=run_start,
                    dec_state=cache.dec_local,
                    alpha=alpha,
                    z_enc_full=None,
                    pos_embs_z=None,
                    cross_kv_cache=cache.cross_kv,
                )
        finally:
            self._set_decoder_lora_active(False)

        cache.decoder_pos = total_len
        normed = self.language_model.embedding_norm(x)
        if t_start > run_start:
            return normed[:, t_start - run_start :, :]
        return normed

    def _run_decoder_stateless(
        self,
        z_enc: torch.Tensor,
        *,
        alpha: float,
        target_start: int = 0,
        use_tail_skip: bool = True,
        use_decoder_lora: bool = True,
        use_checkpointing: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
        captured_out: Optional[Dict[int, torch.Tensor]] = None,
        detach_captured: bool = False,
    ) -> Tuple[torch.Tensor, int]:
        """Run stateless Decoder (training or uncached eval), returning `(normed_hidden, dec_start)`."""
        total_len = z_enc.shape[1]
        can_skip = use_tail_skip and alpha >= 1.0 and target_start > 0
        dec_start = max(0, target_start - self.tail_receptive_field) if can_skip else 0
        cap_set = set(capture_layers) if (capture_layers and captured_out is not None) else set()

        pos_embs_z = self._rope_for_positions(z_enc, 0, total_len)
        x = z_enc[:, dec_start:total_len, :]
        pos_embs_q = (
            pos_embs_z if dec_start == 0 else self._rope_for_positions(x, dec_start, total_len - dec_start)
        )

        if use_checkpointing:
            for l in range(self.cfg.split_layer, self.cfg.num_hidden_layers):
                def _dec_fn(
                    inp: torch.Tensor,
                    zf: torch.Tensor,
                    _l: int = l,
                    _lora: bool = use_decoder_lora,
                ) -> torch.Tensor:
                    self._set_decoder_lora_active(_lora)
                    try:
                        return self._run_decoder_layer(
                            _l,
                            inp,
                            pos_embs_q,
                            q_start=dec_start,
                            dec_state=None,
                            alpha=alpha,
                            z_enc_full=zf,
                            pos_embs_z=pos_embs_z,
                            cross_kv_cache=None,
                        )
                    finally:
                        self._set_decoder_lora_active(False)

                x = grad_checkpoint(_dec_fn, x, z_enc, use_reentrant=False)
                if l in cap_set and captured_out is not None:
                    captured_out[l] = x.detach() if detach_captured else x
        else:
            self._set_decoder_lora_active(use_decoder_lora)
            try:
                for l in range(self.cfg.split_layer, self.cfg.num_hidden_layers):
                    x = self._run_decoder_layer(
                        l,
                        x,
                        pos_embs_q,
                        q_start=dec_start,
                        dec_state=None,
                        alpha=alpha,
                        z_enc_full=z_enc,
                        pos_embs_z=pos_embs_z,
                        cross_kv_cache=None,
                    )
                    if l in cap_set and captured_out is not None:
                        captured_out[l] = x.detach() if detach_captured else x
            finally:
                self._set_decoder_lora_active(False)

        return self.language_model.embedding_norm(x), dec_start

    @torch.no_grad()
    def forward_stock_teacher(
        self,
        input_ids: Optional[torch.Tensor] = None,
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
        capture_layers: Optional[Sequence[int]] = None,
        captured_out: Optional[Dict[int, torch.Tensor]] = None,
        allow_modified_backbone: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run exact frozen stock `LFM3-Omni-2B` (`alpha=0, R=1, no LoRA`) in the same VRAM.

        Returns `(stock_z1, stock_normed_hidden)`. Refuses to run silently once `language_model`
        weights have been modified (folded/unfrozen) unless `allow_modified_backbone=True`.
        """
        if self._backbone_modified and not allow_modified_backbone:
            raise RuntimeError(
                "forward_stock_teacher() requires an unmodified frozen stock language_model; "
                "this model has folded LoRAs or an unfrozen backbone. Keep a separate frozen "
                "stock teacher for distillation."
            )
        x = self.language_model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        assert x is not None
        z1, _ = self.encode_chunk(x, depth=1, cache=None, ablate_memory=True)
        normed, _ = self._run_decoder_stateless(
            z1,
            alpha=0.0,
            target_start=0,
            use_tail_skip=False,
            use_decoder_lora=False,
            use_checkpointing=False,
            capture_layers=capture_layers,
            captured_out=captured_out,
            detach_captured=True,
        )
        return z1.detach(), normed.detach()

    def forward_hidden(
        self,
        input_ids: Optional[torch.Tensor] = None,
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
        cache: Optional[UMoltCache] = None,
        runtime: Optional[UMoltRuntimeOptions] = None,
        step_kind: str = "auto",  # "auto" | "prefill" | "text_decode" | "audio_decode"
        target_start: Optional[int] = None,
    ) -> torch.Tensor:
        """Full or incremental U-LFM3-Omni forward returning post-final_norm hidden states `[B, N_out, H]`."""
        rt = runtime or self._default_runtime()
        alpha = self.cfg.cross_alpha if rt.cross_alpha is None else float(rt.cross_alpha)
        sched = self._resolve_schedule(rt, alpha)
        beta_val = self._resolve_mola_beta(rt)
        x = self.language_model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        assert x is not None

        if step_kind == "auto":
            is_prefill = (cache is None) or (cache.total_len == 0) or (x.shape[1] > 1)
            depth = rt.prefill_depth if is_prefill else rt.text_decode_depth
        elif step_kind == "prefill":
            is_prefill = True
            depth = rt.prefill_depth
        elif step_kind == "text_decode":
            is_prefill = False
            depth = rt.text_decode_depth
        elif step_kind == "audio_decode":
            is_prefill = False
            depth = rt.audio_decode_depth
        else:
            raise ValueError(f"Unknown step_kind {step_kind!r}")

        use_p_enc_lora = (
            bool(rt.use_encoder_lora)
            if rt.use_encoder_lora is not None
            else (
                (self.cfg.always_encoder_lora or (self.cfg.prompt_encoder_lora and is_prefill))
                and bool(self.encoder_ffn_loras)
                and rt.use_decoder_lora
                and alpha > 0.0
            )
        )

        if cache is not None:
            prev_len = cache.total_len
            self.encode_chunk(
                x,
                depth=depth,
                cache=cache,
                ablate_memory=rt.ablate_memory,
                use_prompt_encoder_lora=use_p_enc_lora,
                schedule=sched,
                is_prefill=is_prefill,
                mola_beta=beta_val,
            )
            t_start = prev_len if target_start is None else target_start
            if rt.use_tail_skip and alpha >= 1.0 and target_start is None and x.shape[1] > 1:
                # Prefill callers typically only need the last prompt position to emit the first token;
                # pass explicit `target_start=0` when full prompt hidden states are needed.
                t_start = cache.total_len - 1
            return self.materialize_decoder(
                cache,
                target_start=t_start,
                alpha=alpha,
                use_tail_skip=rt.use_tail_skip,
                use_decoder_lora=rt.use_decoder_lora,
            )

        z_final, _ = self.encode_chunk(
            x,
            depth=depth,
            cache=None,
            ablate_memory=rt.ablate_memory,
            use_prompt_encoder_lora=use_p_enc_lora,
            schedule=sched,
            is_prefill=True,
            mola_beta=beta_val,
        )
        t_start = 0 if target_start is None else target_start
        normed, dec_start = self._run_decoder_stateless(
            z_final,
            alpha=alpha,
            target_start=t_start,
            use_tail_skip=rt.use_tail_skip,
            use_decoder_lora=rt.use_decoder_lora,
            use_checkpointing=False,
        )
        if t_start > dec_start:
            return normed[:, t_start - dec_start :, :]
        return normed

    def set_mola_dropout(self, p: float) -> None:
        """Set training-only attention dropout probability on MoLA branches (inactive in eval)."""
        p_val = float(p)
        for mola in self.mola_branches.values():
            mola.attn_dropout = p_val  # type: ignore[attr-defined]

    def forward_for_training(
        self,
        inputs_embeds: torch.Tensor,
        *,
        depth: int,
        alpha: float,
        mola_beta: Optional[float] = None,
        deep_supervision: bool = True,
        target_start: int = 0,
        use_tail_skip: bool = True,
        use_checkpointing: bool = True,
        ablate_memory: bool = False,
        cached_z1: Optional[torch.Tensor] = None,
        loop_prefix_len: Optional[int] = None,
        prompt_encoder_lora_len: Optional[int] = None,
        capture_layers: Optional[Sequence[int]] = None,
        captured_list: Optional[List[Dict[int, torch.Tensor]]] = None,
        return_cut_planes: bool = False,
    ):
        """Differentiable training forward returning `([normed_pass_1, ...], target_start)`
        (or `([normed_pass_1, ...], target_start, all_z)` when `return_cut_planes=True`).
        """
        beta_val = self._resolve_mola_beta(None, override=mola_beta)
        total_len = inputs_embeds.shape[1]
        loop_len = total_len if loop_prefix_len is None else min(total_len, max(1, int(loop_prefix_len)))
        pos_embs = self._rope_for_positions(inputs_embeds, 0, total_len)
        pos_embs_loop = (
            pos_embs
            if loop_len == total_len
            else self._rope_for_positions(inputs_embeds[:, :loop_len, :], 0, loop_len)
        )

        p0_always_enc = bool(self.cfg.always_encoder_lora and self.encoder_ffn_loras)
        p0_lora_len = (
            min(total_len, max(0, int(prompt_encoder_lora_len)))
            if (not p0_always_enc and prompt_encoder_lora_len is not None and bool(self.encoder_ffn_loras))
            else None
        )

        all_z: List[torch.Tensor] = []
        z1_full: Optional[torch.Tensor] = None
        if cached_z1 is not None and p0_lora_len is None and not p0_always_enc and not self._backbone_unfrozen:
            z1_full = cached_z1
            z_prev = cached_z1
            if deep_supervision or depth == 1:
                all_z.append(z_prev)
            start_pass = 1
        else:
            z_prev = inputs_embeds
            start_pass = 0

        for p in range(start_pass, depth):
            if p == 0:
                x = inputs_embeds
                p_pos = pos_embs
                pass_mem = None
                is_fb = False
                use_enc_lora = p0_always_enc or (p0_lora_len is not None)
                enc_lora_plen = None if p0_always_enc else p0_lora_len
            else:
                x = inputs_embeds[:, :loop_len, :]
                p_pos = pos_embs_loop
                pass_mem = z_prev[:, :loop_len, :]
                is_fb = True
                use_enc_lora = bool(self.encoder_ffn_loras)
                enc_lora_plen = None

            if use_checkpointing and (p >= 1 or use_enc_lora or self._backbone_unfrozen):
                if pass_mem is not None:
                    def _pass_fn(
                        inp: torch.Tensor,
                        mz: torch.Tensor,
                        _elora: bool = use_enc_lora,
                        _plen: Optional[int] = enc_lora_plen,
                        _ppos: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = p_pos,
                        _fb: bool = is_fb,
                    ) -> torch.Tensor:
                        return self._run_single_encoder_pass(
                            inp,
                            _ppos,
                            q_start=0,
                            state_bag=None,
                            pass_mem=mz,
                            is_feedback_pass=_fb,
                            mola_beta=beta_val,
                            ablate_memory=ablate_memory,
                            use_enc_lora=_elora,
                            enc_lora_plen=_plen,
                        )

                    x = grad_checkpoint(_pass_fn, x, pass_mem, use_reentrant=False)
                else:
                    def _pass_fn_p0(
                        inp: torch.Tensor,
                        _elora: bool = use_enc_lora,
                        _plen: Optional[int] = enc_lora_plen,
                        _ppos: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = p_pos,
                    ) -> torch.Tensor:
                        return self._run_single_encoder_pass(
                            inp,
                            _ppos,
                            q_start=0,
                            state_bag=None,
                            pass_mem=None,
                            is_feedback_pass=False,
                            mola_beta=beta_val,
                            ablate_memory=ablate_memory,
                            use_enc_lora=_elora,
                            enc_lora_plen=_plen,
                        )

                    x = grad_checkpoint(_pass_fn_p0, x, use_reentrant=False)
            else:
                x = self._run_single_encoder_pass(
                    x,
                    p_pos,
                    q_start=0,
                    state_bag=None,
                    pass_mem=pass_mem,
                    is_feedback_pass=is_fb,
                    mola_beta=beta_val,
                    ablate_memory=ablate_memory,
                    use_enc_lora=use_enc_lora,
                    enc_lora_plen=enc_lora_plen,
                )

            if p == 0:
                z1_full = x
            z_prev = x
            if deep_supervision or p == depth - 1:
                if p >= 1 and loop_len < total_len:
                    assert z1_full is not None
                    all_z.append(torch.cat([z_prev, z1_full[:, loop_len:, :]], dim=1))
                else:
                    all_z.append(z_prev)

        outputs: List[torch.Tensor] = []
        for z in all_z:
            cap_dict: Optional[Dict[int, torch.Tensor]] = {} if (capture_layers and captured_list is not None) else None
            normed, dec_start = self._run_decoder_stateless(
                z,
                alpha=alpha,
                target_start=target_start,
                use_tail_skip=use_tail_skip,
                use_decoder_lora=True,
                use_checkpointing=use_checkpointing,
                capture_layers=capture_layers,
                captured_out=cap_dict,
                detach_captured=False,
            )
            if target_start > dec_start:
                normed = normed[:, target_start - dec_start :, :]
                if cap_dict is not None:
                    for k_l in list(cap_dict.keys()):
                        cap_dict[k_l] = cap_dict[k_l][:, target_start - dec_start :, :]
            if cap_dict is not None and captured_list is not None:
                captured_list.append(cap_dict)
            outputs.append(normed)
        if return_cut_planes:
            return outputs, target_start, all_z
        return outputs, target_start

    def forward_mol_hybrid_for_training(
        self,
        inputs_embeds: torch.Tensor,
        *,
        prompt_len: int,
        alpha: float,
        mola_beta: Optional[float] = None,
        chunk_size: int = 16,
        prefill_loops: int = 2,
        deep_supervision: bool = True,
        target_start: int = 0,
        use_tail_skip: bool = True,
        use_checkpointing: bool = True,
        capture_layers: Optional[Sequence[int]] = None,
        captured_list: Optional[List[Dict[int, torch.Tensor]]] = None,
    ) -> Tuple[List[torch.Tensor], int]:
        """Differentiable chunked `MoL-Hybrid` BPTT rollout training (`arXiv:2611.34923` Eq. 10).

        Unrolls `prefill_loops` (`1` or `2`) on `0..P-1`, then rolls out recursive feedback `F`
        across continuation `[P..T)` in chunks of `chunk_size` (`chunk_size=1` is exact token-by-token
        `MoL-Hybrid`; `chunk_size=8..16` reaches recursive depth `2 + (T - P) / C` across `pos_48_plus`
        with full autograd into `MoLA` and `Encoder LoRA` at `1x` continuation Encoder FLOPs).
        """
        if self.cfg.mola_mode != "unified" or len(self.cfg.mola_layers) == 0:
            raise ValueError("forward_mol_hybrid_for_training requires mola_mode='unified' with non-empty mola_layers")
        if prefill_loops not in (1, 2):
            raise ValueError(f"prefill_loops must be 1 or 2, got {prefill_loops}")

        total_len = inputs_embeds.shape[1]
        p_len = min(total_len - 1, max(1, int(prompt_len)))
        c_size = max(1, int(chunk_size))
        beta_val = self._resolve_mola_beta(None, override=mola_beta)
        use_enc_lora = bool(self.cfg.always_encoder_lora and self.encoder_ffn_loras)
        mola_set = set(self.cfg.mola_layers)

        # 1. Parallel Loop-1 over [0..T) for Loop-Forcing anchor & intra-chunk prefix memory
        pos_full = self._rope_for_positions(inputs_embeds, 0, total_len)
        if use_checkpointing and (use_enc_lora or self._backbone_unfrozen):
            def _p0_full(inp: torch.Tensor) -> torch.Tensor:
                return self._run_single_encoder_pass(
                    inp,
                    pos_full,
                    q_start=0,
                    state_bag=None,
                    pass_mem=None,
                    is_feedback_pass=False,
                    mola_beta=beta_val,
                    ablate_memory=False,
                    use_enc_lora=use_enc_lora,
                )

            z1_full = grad_checkpoint(_p0_full, inputs_embeds, use_reentrant=False)
        else:
            z1_full = self._run_single_encoder_pass(
                inputs_embeds,
                pos_full,
                q_start=0,
                state_bag=None,
                pass_mem=None,
                is_feedback_pass=False,
                mola_beta=beta_val,
                ablate_memory=False,
                use_enc_lora=use_enc_lora,
            )

        # 2. Differentiable Loop-k prompt prefill on [0..P) populating `hyb_bag`
        x_prompt = inputs_embeds[:, :p_len, :]
        pos_prompt = self._rope_for_positions(x_prompt, 0, p_len)
        hyb_bag = _PassHybridState(keep_grad=True)
        if prefill_loops == 1:
            z_prompt = self._run_single_encoder_pass(
                x_prompt,
                pos_prompt,
                q_start=0,
                state_bag=hyb_bag,
                pass_mem=None,
                is_feedback_pass=False,
                mola_beta=beta_val,
                ablate_memory=False,
                use_enc_lora=use_enc_lora,
            )
        else:
            z_prompt = self._run_single_encoder_pass(
                x_prompt,
                pos_prompt,
                q_start=0,
                state_bag=hyb_bag,
                pass_mem=z1_full[:, :p_len, :],
                is_feedback_pass=True,
                mola_beta=beta_val,
                ablate_memory=False,
                use_enc_lora=use_enc_lora,
            )
        hyb_bag.mem_kv.clear()
        if beta_val >= 1.0:
            hyb_bag.self_kv = {l_i: kv for l_i, kv in hyb_bag.self_kv.items() if l_i not in mola_set}
        self._append_mola_mem_kv(hyb_bag, z_prompt, pos_prompt)

        # 3. Chunked recursive feedback F over [P..T)
        z_cont_list: List[torch.Tensor] = []
        for c_start in range(p_len, total_len, c_size):
            c_end = min(total_len, c_start + c_size)
            c_len = c_end - c_start
            x_c = inputs_embeds[:, c_start:c_end, :]
            pos_c = self._rope_for_positions(x_c, c_start, c_len)
            prev_mem = dict(hyb_bag.mem_kv)
            intra_mem = None if c_len == 1 else z1_full[:, c_start:c_end, :]
            z_c = self._run_single_encoder_pass(
                x_c,
                pos_c,
                q_start=c_start,
                state_bag=hyb_bag,
                pass_mem=intra_mem,
                is_feedback_pass=True,
                mola_beta=beta_val,
                ablate_memory=False,
                use_enc_lora=use_enc_lora,
            )
            hyb_bag.mem_kv = prev_mem
            self._append_mola_mem_kv(hyb_bag, z_c, pos_c)
            z_cont_list.append(z_c)

        z_hyb_full = torch.cat([z_prompt, *z_cont_list], dim=1)
        all_z = [z1_full, z_hyb_full] if deep_supervision else [z_hyb_full]

        outputs: List[torch.Tensor] = []
        for z in all_z:
            cap_dict: Optional[Dict[int, torch.Tensor]] = {} if (capture_layers and captured_list is not None) else None
            normed, dec_start = self._run_decoder_stateless(
                z,
                alpha=alpha,
                target_start=target_start,
                use_tail_skip=use_tail_skip,
                use_decoder_lora=True,
                use_checkpointing=use_checkpointing,
                capture_layers=capture_layers,
                captured_out=cap_dict,
                detach_captured=False,
            )
            if target_start > dec_start:
                normed = normed[:, target_start - dec_start :, :]
                if cap_dict is not None:
                    for k_l in list(cap_dict.keys()):
                        cap_dict[k_l] = cap_dict[k_l][:, target_start - dec_start :, :]
            if cap_dict is not None and captured_list is not None:
                captured_list.append(cap_dict)
            outputs.append(normed)
        return outputs, target_start

    @torch.no_grad()
    def score_continuation_schedules(
        self,
        inputs_embeds: torch.Tensor,
        *,
        prompt_len: int,
        schedules: Sequence[str] = ("fixed_1", "fixed_2", "mol", "mol_hybrid_1", "mol_hybrid_2"),
        alpha: Optional[float] = None,
        mola_beta: Optional[float] = None,
        use_tail_skip: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate Table-6 matched continuation post-norm hidden states `[B, T - (P - 1), H]`.

        Position `0` in each returned tensor corresponds to `prompt_len - 1` (predicting token `P`),
        up to `T - 2` (predicting token `T - 1`). Exploits Proposition 2 (strictly causal non-looped
        Decoder) so every schedule's Decoder pass runs in parallel with exact step-by-step parity.
        """
        total_len = inputs_embeds.shape[1]
        if not (1 <= prompt_len < total_len):
            raise ValueError(f"prompt_len={prompt_len} must satisfy 1 <= P < T={total_len}")
        alpha_val = self.cfg.cross_alpha if alpha is None else float(alpha)
        beta_val = self._resolve_mola_beta(None, override=mola_beta)
        use_enc_lora = bool(self.cfg.always_encoder_lora and self.encoder_ffn_loras and alpha_val > 0.0)
        t_start = prompt_len - 1

        out: Dict[str, torch.Tensor] = {}
        z1_cached: Optional[torch.Tensor] = None
        for sched in schedules:
            if sched == "stock":
                _, h_stock = self.forward_stock_teacher(inputs_embeds=inputs_embeds)
                out[sched] = h_stock[:, t_start:, :]
                continue
            elif sched == "fixed_1":
                if z1_cached is None:
                    z1_cached, _ = self.encode_chunk(
                        inputs_embeds,
                        depth=1,
                        cache=None,
                        use_prompt_encoder_lora=use_enc_lora,
                        schedule="fixed",
                        mola_beta=beta_val,
                    )
                z_s = z1_cached
            elif sched == "fixed_2":
                _, z_passes = self.encode_chunk(
                    inputs_embeds,
                    depth=2,
                    cache=None,
                    return_all_passes=True,
                    use_prompt_encoder_lora=use_enc_lora,
                    schedule="fixed",
                    mola_beta=beta_val,
                )
                z1_cached = z_passes[0]
                z_s = z_passes[-1]
            elif sched == "fixed_3":
                z_s, _ = self.encode_chunk(
                    inputs_embeds,
                    depth=3,
                    cache=None,
                    use_prompt_encoder_lora=use_enc_lora,
                    schedule="fixed",
                    mola_beta=beta_val,
                )
            elif sched == "ablate_mem":
                z_s, _ = self.encode_chunk(
                    inputs_embeds,
                    depth=2,
                    cache=None,
                    ablate_memory=True,
                    use_prompt_encoder_lora=use_enc_lora,
                    schedule="fixed",
                    mola_beta=beta_val,
                )
            elif sched == "mol":
                z_s, _ = self.encode_chunk(
                    inputs_embeds,
                    depth=1,
                    cache=None,
                    use_prompt_encoder_lora=use_enc_lora,
                    schedule="mol",
                    mola_beta=beta_val,
                )
            elif sched in ("mol_hybrid_1", "mol_hybrid_2"):
                k_pref = 1 if sched == "mol_hybrid_1" else 2
                c_hyb = self.make_cache(max_depth=max(2, k_pref))
                self.encode_chunk(
                    inputs_embeds[:, :prompt_len, :],
                    depth=k_pref,
                    cache=c_hyb,
                    use_prompt_encoder_lora=use_enc_lora,
                    schedule=sched,
                    is_prefill=True,
                    mola_beta=beta_val,
                    project_cross_kv=False,
                )
                self.encode_chunk(
                    inputs_embeds[:, prompt_len:, :],
                    depth=1,
                    cache=c_hyb,
                    use_prompt_encoder_lora=use_enc_lora,
                    schedule=sched,
                    is_prefill=False,
                    mola_beta=beta_val,
                    project_cross_kv=False,
                )
                assert c_hyb.z_enc is not None
                z_s = c_hyb.z_enc
            else:
                raise ValueError(f"Unknown continuation schedule {sched!r}")

            normed, dec_start = self._run_decoder_stateless(
                z_s,
                alpha=alpha_val,
                target_start=t_start,
                use_tail_skip=use_tail_skip,
                use_decoder_lora=True,
                use_checkpointing=False,
            )
            out[sched] = normed[:, t_start - dec_start :, :] if t_start > dec_start else normed
        return out

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: Optional[Sequence[int]] = None,
        *,
        prompt_embeds: Optional[torch.Tensor] = None,
        max_new_tokens: int,
        stop_token_ids: Sequence[int],
        runtime: Optional[UMoltRuntimeOptions] = None,
        suppress_token_ids: Optional[Sequence[int]] = None,
    ) -> List[int]:
        rt = runtime or self._default_runtime()
        device = next(self.language_model.parameters()).device
        cache = self.make_cache(max_depth=self._required_cache_depth(rt))
        stop_set = {int(t) for t in stop_token_ids}
        suppress = list(suppress_token_ids) if suppress_token_ids else []

        if prompt_embeds is not None:
            hidden = self.forward_hidden(
                inputs_embeds=prompt_embeds.to(device=device),
                cache=cache,
                runtime=rt,
                step_kind="prefill",
            )
        else:
            assert prompt_ids is not None
            ids_t = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
            hidden = self.forward_hidden(ids_t, cache=cache, runtime=rt, step_kind="prefill")

        generated: List[int] = []
        for _ in range(max_new_tokens):
            logits = self.project_logits(hidden[:, -1:, :])[0, 0].float()
            if suppress:
                logits[suppress] = float("-inf")
            next_id = int(torch.argmax(logits).item())
            generated.append(next_id)
            if next_id in stop_set:
                break
            next_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
            hidden = self.forward_hidden(next_t, cache=cache, runtime=rt, step_kind="text_decode")
        return generated

    @torch.no_grad()
    def generate_sampled_batch(
        self,
        *,
        prompt_embeds: torch.Tensor,
        num_samples: int,
        max_new_tokens: int,
        stop_token_ids: Sequence[int],
        runtime: Optional[UMoltRuntimeOptions] = None,
        suppress_token_ids: Optional[Sequence[int]] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        generator: Optional[torch.Generator] = None,
    ) -> List[List[int]]:
        """Parallel batched nucleus sampling (`B = num_samples`) from one prompt for fast On-Policy RFT."""
        if num_samples < 1:
            return []
        rt = runtime or self._default_runtime()
        device = next(self.language_model.parameters()).device
        cache = self.make_cache(max_depth=self._required_cache_depth(rt))
        stop_set = {int(t) for t in stop_token_ids}
        pad_id = int(next(iter(stop_set))) if stop_set else 0
        suppress = list(suppress_token_ids) if suppress_token_ids else []

        pe = prompt_embeds.to(device=device)
        if pe.shape[0] == 1 and num_samples > 1:
            pe = pe.expand(num_samples, -1, -1).contiguous()
        hidden = self.forward_hidden(inputs_embeds=pe, cache=cache, runtime=rt, step_kind="prefill")

        seqs: List[List[int]] = [[] for _ in range(num_samples)]
        finished = [False] * num_samples
        inv_temp = 1.0 / max(1e-4, float(temperature))

        for _ in range(max_new_tokens):
            logits = self.project_logits(hidden[:, -1:, :])[:, 0, :].float()  # [K, V]
            if suppress:
                logits[:, suppress] = float("-inf")
            if temperature <= 1e-4:
                next_ids = torch.argmax(logits, dim=-1).tolist()
            else:
                scaled = logits * inv_temp
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs_s = torch.softmax(sorted_logits, dim=-1)
                    cum_probs = torch.cumsum(probs_s, dim=-1)
                    remove = (cum_probs - probs_s) > top_p
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    probs_s = torch.softmax(sorted_logits, dim=-1)
                    picked_s = torch.multinomial(probs_s, num_samples=1, generator=generator)
                    next_ids = sorted_idx.gather(-1, picked_s).squeeze(-1).tolist()
                else:
                    probs = torch.softmax(scaled, dim=-1)
                    next_ids = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1).tolist()

            feed_ids: List[int] = []
            for i in range(num_samples):
                if finished[i]:
                    feed_ids.append(pad_id)
                else:
                    tid = int(next_ids[i])
                    seqs[i].append(tid)
                    if tid in stop_set:
                        finished[i] = True
                    feed_ids.append(tid)
            if all(finished):
                break
            next_t = torch.tensor(feed_ids, dtype=torch.long, device=device).unsqueeze(1)
            hidden = self.forward_hidden(next_t, cache=cache, runtime=rt, step_kind="text_decode")
        return seqs

    def export_state_dict(self) -> Dict[str, torch.Tensor]:
        """Export all U-LFM3 overlay tensors in canonical FP32 CPU safetensors layout."""
        sd: Dict[str, torch.Tensor] = {}

        def put(name: str, t: torch.Tensor) -> None:
            sd[name] = t.detach().to(device="cpu", dtype=torch.float32).contiguous()

        for l_str, mola in self.mola_branches.items():
            pfx = f"encoder.layers.{l_str}.mola"
            put(f"{pfx}.mem_kv_norm.weight", mola.mem_kv_norm)
            put(f"{pfx}.mem_k_norm.weight", mola.mem_k_norm)
            put(f"{pfx}.mem_k_proj.weight", mola.mem_k_proj.weight)
            put(f"{pfx}.mem_v_proj.weight", mola.mem_v_proj.weight)
            put(f"{pfx}.mem_gate", mola.mem_gate)

        for l, lmap in self.encoder_ffn_loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"encoder.layers.{l}.{proj_name}"
                put(f"{pfx}.lora_a", lora.lora_a)
                put(f"{pfx}.lora_b", lora.lora_b)

        for l_str, overlay in self.cross_overlays.items():
            pfx = f"decoder.layers.{l_str}.cross"
            put(f"{pfx}.cross_kv_norm.weight", overlay.cross_kv_norm)
            put(f"{pfx}.cross_k_norm.weight", overlay.cross_k_norm)
            put(f"{pfx}.cross_k_proj.weight", overlay.cross_k_proj.weight)
            put(f"{pfx}.cross_v_proj.weight", overlay.cross_v_proj.weight)

        for l, lmap in self.decoder_loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"decoder.layers.{l}.{proj_name}"
                put(f"{pfx}.lora_a", lora.lora_a)
                put(f"{pfx}.lora_b", lora.lora_b)

        return sd

    def save_adapter(
        self,
        out_dir: Path | str,
        *,
        cross_alpha: Optional[float] = None,
        extra_meta: Optional[Dict[str, object]] = None,
    ) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if cross_alpha is not None:
            self.cfg.cross_alpha = float(cross_alpha)
        weights_path = out / self.cfg.weights_file
        weights_tmp = out / f".{self.cfg.weights_file}.tmp"
        sd = self.export_state_dict()
        for name, tensor in sd.items():
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"Non-finite tensor in U-LFM3 adapter export: {name}")
        save_safetensors(sd, str(weights_tmp))
        weights_tmp.replace(weights_path)
        del sd
        digest = _sha256_file(weights_path)
        self.cfg.weights_sha256 = digest
        cfg_dict = asdict(self.cfg)
        for key in ("mola_layers", "cross_global_layers", "cross_swa_layers"):
            cfg_dict[key] = list(cfg_dict[key])
        if extra_meta:
            cfg_dict["metadata"] = extra_meta
        cfg_tmp = out / ".umolt_config.json.tmp"
        cfg_tmp.write_text(json.dumps(cfg_dict, indent=2) + "\n")
        cfg_tmp.replace(out / "umolt_config.json")
        return out

    def load_adapter_weights(
        self,
        adapter_dir: Path | str,
        *,
        allow_missing_encoder_lora: bool = False,
        allow_missing_mola: bool = False,
    ) -> Dict[str, object]:
        ad = Path(adapter_dir)
        raw_cfg = json.loads((ad / "umolt_config.json").read_text())
        loaded_cfg = UMoltConfig.from_dict(raw_cfg)
        loaded_cfg.validate(self.layer_types)
        w_path = ad / loaded_cfg.weights_file
        if loaded_cfg.weights_sha256:
            got_sha = _sha256_file(w_path)
            if got_sha != loaded_cfg.weights_sha256:
                raise ValueError(f"weights_sha256 mismatch: expected {loaded_cfg.weights_sha256}, got {got_sha}")
        sd = load_safetensors(str(w_path))
        device = next(self.language_model.parameters()).device

        def copy_param(param: nn.Parameter, key: str) -> None:
            if key not in sd:
                raise KeyError(f"Missing tensor {key} in {w_path}")
            t = sd[key]
            if tuple(t.shape) != tuple(param.shape):
                raise ValueError(f"Shape mismatch for {key}: {tuple(t.shape)} vs {tuple(param.shape)}")
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Non-finite value in {key}")
            with torch.no_grad():
                param.copy_(t.to(device=device, dtype=torch.float32))

        for l_str, mola in self.mola_branches.items():
            pfx = f"encoder.layers.{l_str}.mola"
            if allow_missing_mola and f"{pfx}.mem_kv_norm.weight" not in sd:
                continue
            copy_param(mola.mem_kv_norm, f"{pfx}.mem_kv_norm.weight")
            copy_param(mola.mem_k_norm, f"{pfx}.mem_k_norm.weight")
            copy_param(mola.mem_k_proj.weight, f"{pfx}.mem_k_proj.weight")
            copy_param(mola.mem_v_proj.weight, f"{pfx}.mem_v_proj.weight")
            if f"{pfx}.mem_gate" in sd:
                copy_param(mola.mem_gate, f"{pfx}.mem_gate")

        for l, lmap in self.encoder_ffn_loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"encoder.layers.{l}.{proj_name}"
                if allow_missing_encoder_lora and f"{pfx}.lora_a" not in sd:
                    continue
                copy_param(lora.lora_a, f"{pfx}.lora_a")
                copy_param(lora.lora_b, f"{pfx}.lora_b")

        for l_str, overlay in self.cross_overlays.items():
            pfx = f"decoder.layers.{l_str}.cross"
            copy_param(overlay.cross_kv_norm, f"{pfx}.cross_kv_norm.weight")
            copy_param(overlay.cross_k_norm, f"{pfx}.cross_k_norm.weight")
            copy_param(overlay.cross_k_proj.weight, f"{pfx}.cross_k_proj.weight")
            copy_param(overlay.cross_v_proj.weight, f"{pfx}.cross_v_proj.weight")

        for l, lmap in self.decoder_loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"decoder.layers.{l}.{proj_name}"
                copy_param(lora.lora_a, f"{pfx}.lora_a")
                copy_param(lora.lora_b, f"{pfx}.lora_b")

        self.cfg.cross_alpha = loaded_cfg.cross_alpha
        self.cfg.weights_sha256 = loaded_cfg.weights_sha256
        return raw_cfg

    def save_unfrozen_checkpoint(
        self,
        out_dir: Path | str,
        *,
        cross_alpha: Optional[float] = None,
        extra_meta: Optional[Dict[str, object]] = None,
        backbone_dtype: Optional[torch.dtype] = None,
    ) -> Path:
        """Save unfrozen language backbone (`layers[0..L-1]` + `embedding_norm`) + `u-lfm3-v1` overlay.

        Writes `backbone_layers.safetensors` alongside `umolt_adapter.safetensors` and `umolt_config.json`,
        recording the backbone SHA-256 in `metadata` while keeping `umolt_config.json` backward compatible.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        bb_sd: Dict[str, torch.Tensor] = {}
        for l_idx in range(self.cfg.num_hidden_layers):
            for name, p in self.language_model.layers[l_idx].named_parameters():
                t = p.detach().to(device="cpu", dtype=(backbone_dtype or p.dtype)).contiguous()
                if not bool(torch.isfinite(t).all().item()):
                    raise ValueError(f"Non-finite backbone tensor: layers.{l_idx}.{name}")
                bb_sd[f"layers.{l_idx}.{name}"] = t
        if hasattr(self.language_model, "embedding_norm"):
            for name, p in self.language_model.embedding_norm.named_parameters():
                t = p.detach().to(device="cpu", dtype=(backbone_dtype or p.dtype)).contiguous()
                if not bool(torch.isfinite(t).all().item()):
                    raise ValueError(f"Non-finite backbone tensor: embedding_norm.{name}")
                bb_sd[f"embedding_norm.{name}"] = t

        bb_file = "backbone_layers.safetensors"
        bb_path = out / bb_file
        bb_tmp = out / f".{bb_file}.tmp"
        save_safetensors(bb_sd, str(bb_tmp))
        del bb_sd
        bb_sha = _sha256_file(bb_tmp)
        bb_tmp.replace(bb_path)

        meta = dict(extra_meta) if extra_meta else {}
        meta["backbone_modified"] = True
        meta["backbone_weights_file"] = bb_file
        meta["backbone_weights_sha256"] = bb_sha
        return self.save_adapter(out, cross_alpha=cross_alpha, extra_meta=meta)

    def load_unfrozen_checkpoint(
        self,
        ckpt_dir: Path | str,
        *,
        allow_missing_encoder_lora: bool = False,
        allow_missing_mola: bool = False,
    ) -> Dict[str, object]:
        """Reload both `backbone_layers.safetensors` and `umolt_adapter.safetensors` with SHA-256 checks."""
        cd = Path(ckpt_dir)
        raw_cfg = self.load_adapter_weights(
            cd,
            allow_missing_encoder_lora=allow_missing_encoder_lora,
            allow_missing_mola=allow_missing_mola,
        )
        meta = raw_cfg.get("metadata") if isinstance(raw_cfg, dict) else None
        bb_file = str(meta.get("backbone_weights_file", "backbone_layers.safetensors")) if isinstance(meta, dict) else "backbone_layers.safetensors"
        bb_path = cd / bb_file
        if not bb_path.is_file():
            raise FileNotFoundError(f"Missing unfrozen backbone weights {bb_path}")
        if isinstance(meta, dict) and meta.get("backbone_weights_sha256"):
            got_sha = _sha256_file(bb_path)
            exp_sha = str(meta["backbone_weights_sha256"])
            if got_sha != exp_sha:
                raise ValueError(f"backbone_weights_sha256 mismatch: expected {exp_sha}, got {got_sha}")

        bb_sd = load_safetensors(str(bb_path))
        with torch.no_grad():
            for l_idx in range(self.cfg.num_hidden_layers):
                for name, p in self.language_model.layers[l_idx].named_parameters():
                    key = f"layers.{l_idx}.{name}"
                    if key not in bb_sd:
                        raise KeyError(f"Missing backbone tensor {key} in {bb_path}")
                    t = bb_sd[key]
                    if tuple(t.shape) != tuple(p.shape):
                        raise ValueError(f"Shape mismatch for {key}: {tuple(t.shape)} vs {tuple(p.shape)}")
                    p.copy_(t.to(device=p.device, dtype=p.dtype))
            if hasattr(self.language_model, "embedding_norm"):
                for name, p in self.language_model.embedding_norm.named_parameters():
                    key = f"embedding_norm.{name}"
                    if key in bb_sd:
                        p.copy_(bb_sd[key].to(device=p.device, dtype=p.dtype))
        self._backbone_modified = True
        return raw_cfg
