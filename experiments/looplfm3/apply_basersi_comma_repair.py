#!/usr/bin/env python3
"""Routed In-Place DepthDecoder SwiGLU BaseRSI for LoopLFM3 Comma/Pause Stall Repair.

Zero-training, zero-hook, zero-extra-FLOP weight edit directly packable into the single
bundled `model.safetensors` for native Rust Metal (`target/release/lfm3-omni`).

Mechanism (following `docs/looplfm3-customization-cookbook.md` Sections 3 & 4):
  - `Lfm3OmniDepthDecoder` has `use_sandwich_norm = False`, so rewriting the `rank + 1`
    least-active SwiGLU neurons (`w1`, `w3`, `w2`) in-place is algebraically exact.
  - Class 1 (`routed = 1.0`): pure internal low-energy pause frames from disjoint
    `clean_v11_loop_pack.pt` training comma clips (NO voiced post-pause leakage).
    Teacher = frozen `T = 1` stock cursor (which never stalls at commas).
  - Class 2 (`routed = 0.0`): interior voiced speech frames from the same training clips,
    protected by a sharp SwiGLU route gate (`slope = 14.0, threshold = 0.50`, voiced p95 ~ 0.24)
    and `voiced_weight * voiced_drift` penalty in the held-out validation KL line search.
  - Layers where validation KL line search chooses `gamma = 0.0` are left untouched.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from loop_lfm3 import LoopAdapterConfig, LoopedLfm3Model, load_lfm3_omni_full
from pack_bundled_looplfm3 import pack_bundled_looplfm3
from prepare_v10_breeze_pack import V10_DIR
from train_looplfm3_zh_voice_distill import PLAIN_SYS, encode_tts_prompt


@torch.no_grad()
def frame_rms_db(audio_tokenizer: Any, codes_sp: torch.Tensor, device: str) -> np.ndarray:
    n_f = int(codes_sp.shape[0])
    if n_f == 0:
        return np.zeros(0, dtype=np.float32)
    wav = (
        audio_tokenizer.decode(codes_sp.to(device).transpose(0, 1).unsqueeze(0))
        .audio_values.reshape(-1)
        .float()
        .cpu()
        .numpy()
    )
    hop = max(1, len(wav) // n_f)
    return np.array(
        [
            20.0 * math.log10(float(np.sqrt(np.mean(wav[i * hop : min(len(wav), (i + 1) * hop)] ** 2))) + 1e-7)
            for i in range(n_f)
        ],
        dtype=np.float32,
    )


def kl_lps(lt: torch.Tensor, ls: torch.Tensor) -> float:
    return float((lt.exp() * (lt - ls)).sum(dim=-1).mean().item())


def fit_and_apply_dd_comma_basersi(
    base_model_dir: Path,
    loop_adapter_dir: Path,
    pack_path: Path,
    *,
    device: str = "mps",
    rank: int = 96,
    slope: float = 14.0,
    threshold: float = 0.50,
    voiced_weight: float = 5.0,
    max_layers: int = 3,
    n_fit_clips: int = 36,
    n_total_clips: int = 64,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    t0 = time.time()
    dtype = torch.bfloat16
    full_omni, proc = load_lfm3_omni_full(str(base_model_dir), device=device, dtype=dtype)
    proc.audio_tokenizer.to(device).eval()

    raw_cfg = json.loads((loop_adapter_dir / "loop_config.json").read_text())
    cfg = LoopAdapterConfig(**{k: v for k, v in raw_cfg.items() if k in LoopAdapterConfig.__dataclass_fields__})
    model = LoopedLfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head)
    model.load_adapter_weights(loop_adapter_dir)
    model.eval()

    n_cb = int(full_omni.config.num_codebooks)
    start_emb = (
        full_omni.model.get_input_embeddings()(
            torch.tensor([[int(full_omni.config.audio_start_token_id)]], device=device)
        )
        .detach()
        .to(dtype)
    )

    dd = full_omni.model.depth_decoder
    dd_layers = dd.model.layers
    h_dim = int(dd.hidden_size)
    inter_dim = int(dd_layers[0].feed_forward.w1.weight.shape[0])

    pack = torch.load(pack_path, weights_only=False)
    comma_pool = [r for r in pack["distill_kept"] if "，" in r["text"]][:n_total_clips]
    fit_ids = {r["id"] for r in comma_pool[:n_fit_clips]}

    records: List[Dict[str, Any]] = []
    for r in comma_pool:
        codes_sp = r["codes_with_eos"][:-1]
        rms = frame_rms_db(proc.audio_tokenizer, codes_sp, device)
        n_f = len(rms)
        if n_f < 14:
            continue
        v_hi = float(np.percentile(rms[4 : n_f - 4], 80))
        p_thr = min(-29.0, v_hi - 17.0)
        v_thr = v_hi - 10.0
        p_idx = [i for i in range(5, n_f - 5) if rms[i] < p_thr]
        v_idx = [i for i in range(4, n_f - 3) if rms[i] > v_thr and all(abs(i - p) > 1 for p in p_idx)]
        if len(p_idx) >= 2 and len(v_idx) >= 8:
            records.append(
                {
                    "id": r["id"],
                    "text": r["text"],
                    "codes": r["codes_with_eos"],
                    "p_idx": p_idx,
                    "v_idx": v_idx,
                }
            )

    fit_recs = [r for r in records if r["id"] in fit_ids]
    val_recs = [r for r in records if r["id"] not in fit_ids]
    print(f"[BaseRSI-DD] Pure-pause pool: fit={len(fit_recs)}, val={len(val_recs)}", flush=True)

    @torch.no_grad()
    def get_h_t2_and_t1(item: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_embs = encode_tts_prompt(full_omni, proc, item["text"], PLAIN_SYS).to(device=device, dtype=dtype)
        codes = item["codes"].to(device=device, dtype=torch.long)
        frame_embs = full_omni.model.get_audio_out_embeds(codes[:-1]).unsqueeze(0).to(dtype=dtype)
        full_embs = torch.cat([p_embs, start_emb, frame_embs], dim=1)
        p_len = int(p_embs.shape[1])
        stem = model.compute_stem(inputs_embeds=full_embs)
        h_t1 = stem["t1_normed"][0, p_len : p_len + codes.shape[0], :].detach()
        h_t2 = model.forward_from_stem(stem, depth=2, use_checkpointing=False)[-1][
            0, p_len : p_len + codes.shape[0], :
        ].detach()
        return h_t2, h_t1, codes

    @torch.no_grad()
    def dd_run_subset(
        h_f: torch.Tensor,
        c_f: torch.Tensor,
        frame_idxs: List[int],
        *,
        capture_layer: Optional[int] = None,
        count_neu: Optional[Dict[int, torch.Tensor]] = None,
        neu_cnt: Optional[Dict[int, int]] = None,
    ):
        idx_t = torch.tensor(frame_idxs, dtype=torch.long, device=device)
        hs = h_f[idx_t]
        cs = c_f[idx_t]
        f_len = int(hs.shape[0])
        m1 = torch.ones((f_len, n_cb), dtype=torch.bool, device=device)
        m2 = torch.zeros((f_len, n_cb), dtype=torch.bool, device=device)
        m2[:, 4:] = True
        m3 = torch.zeros((f_len, n_cb), dtype=torch.bool, device=device)
        m3[:, 8:] = True
        xs, outs, lps, hds = [], [], [], []
        if capture_layer is not None:
            lyr = dd_layers[capture_layer]
            hds.append(
                lyr.ffn_norm.register_forward_hook(
                    lambda _m, _i, o: xs.append(o.detach().float().reshape(-1, h_dim).cpu().numpy().astype(np.float16))
                )
            )
            hds.append(
                lyr.register_forward_hook(
                    lambda _m, _i, o: outs.append(
                        (o[0] if isinstance(o, tuple) else o).detach().float().reshape(-1, h_dim).cpu().numpy().astype(np.float16)
                    )
                )
            )
        if count_neu is not None and neu_cnt is not None:
            for li, lyr in enumerate(dd_layers):
                def _mk(_l: int):
                    def _hk(_m, inp):
                        t = inp[0].detach().float()
                        count_neu[_l].add_(t.abs().sum(dim=(0, 1)).cpu().double())
                        neu_cnt[_l] += int(t.shape[0] * t.shape[1])
                    return _hk
                hds.append(lyr.feed_forward.w2.register_forward_pre_hook(_mk(li)))
        try:
            for m, sl in zip((m1, m2, m3), (slice(0, 12), slice(4, 12), slice(8, 12))):
                lg = dd(hs, cs, m).float()
                lps.append(F.log_softmax(lg[:, sl, :], dim=-1))
        finally:
            for hd in hds:
                hd.remove()
        return torch.cat(lps, dim=1).cpu(), xs, outs

    cache_h = {r["id"]: get_h_t2_and_t1(r) for r in [*fit_recs, *val_recs]}

    orig_state = {
        l: (
            dd_layers[l].feed_forward.w1.weight.detach().clone(),
            dd_layers[l].feed_forward.w3.weight.detach().clone(),
            dd_layers[l].feed_forward.w2.weight.detach().clone(),
        )
        for l in range(len(dd_layers))
    }

    # Profile least-active neurons on voiced speech
    neu_act = {l: torch.zeros(inter_dim, dtype=torch.float64) for l in range(len(dd_layers))}
    neu_cnt = {l: 0 for l in range(len(dd_layers))}
    for r in fit_recs:
        ht2, _, cs = cache_h[r["id"]]
        dd_run_subset(ht2, cs, r["v_idx"][:16], count_neu=neu_act, neu_cnt=neu_cnt)

    neu_order = {}
    for l in range(len(dd_layers)):
        mean_abs = (neu_act[l] / max(1, neu_cnt[l])).numpy()
        col_norm = dd_layers[l].feed_forward.w2.weight.detach().float().norm(dim=0).cpu().numpy()
        neu_order[l] = [int(i) for i in np.argsort(mean_abs * col_norm)]

    unit_gate_scale = float(F.silu(torch.tensor(slope * (1.0 - threshold), dtype=torch.float64)).item())

    val_pause_t_lps = [dd_run_subset(cache_h[r["id"]][1], cache_h[r["id"]][2], r["p_idx"])[0] for r in val_recs]
    val_voiced_s_lps = [dd_run_subset(cache_h[r["id"]][0], cache_h[r["id"]][2], r["v_idx"][:16])[0] for r in val_recs]

    def eval_val() -> Tuple[float, float]:
        kp = float(
            np.mean(
                [
                    kl_lps(lt, dd_run_subset(cache_h[r["id"]][0], cache_h[r["id"]][2], r["p_idx"])[0])
                    for lt, r in zip(val_pause_t_lps, val_recs)
                ]
            )
        )
        kv = float(
            np.mean(
                [
                    kl_lps(ls0, dd_run_subset(cache_h[r["id"]][0], cache_h[r["id"]][2], r["v_idx"][:16])[0])
                    for ls0, r in zip(val_voiced_s_lps, val_recs)
                ]
            )
        )
        return kp, kv

    base_kp, _ = eval_val()
    n_layers_edit = min(max_layers, len(dd_layers))
    teacher_outs = {l: [] for l in range(n_layers_edit)}
    for l in range(n_layers_edit):
        for r in fit_recs:
            _, ht1, cs = cache_h[r["id"]]
            _, _, outs_t = dd_run_subset(ht1, cs, r["p_idx"], capture_layer=l)
            teacher_outs[l].append(np.concatenate(outs_t, axis=0))

    eye_h = torch.eye(h_dim, dtype=torch.float32)
    lambdas = (0.03, 0.3, 1.0, 3.0, 10.0, 30.0)
    gammas = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)

    def write_layer(
        l_idx: int,
        chosen: List[int],
        w_gate: torch.Tensor,
        k_const: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        bias: torch.Tensor,
        gamma: float,
    ) -> None:
        mlp = dd_layers[l_idx].feed_forward
        idx_t = torch.tensor(chosen, dtype=torch.long, device=mlp.w1.weight.device)
        if gamma == 0.0:
            w1_o, w3_o, w2_o = orig_state[l_idx]
            mlp.w1.weight[idx_t] = w1_o[idx_t]
            mlp.w3.weight[idx_t] = w3_o[idx_t]
            mlp.w2.weight[:, idx_t] = w2_o[:, idx_t]
            return
        dev_w, dt_w = mlp.w1.weight.device, mlp.w1.weight.dtype
        scale = float(gamma) / unit_gate_scale
        mlp.w1.weight[idx_t] = w_gate.to(dev_w, torch.float32).unsqueeze(0).expand(rank + 1, -1).contiguous().to(dt_w)
        mlp.w3.weight[idx_t] = torch.cat(
            [k_const.to(dev_w, torch.float32).unsqueeze(0), up.to(dev_w, torch.float32)], dim=0
        ).to(dt_w)
        mlp.w2.weight[:, idx_t] = (
            torch.cat([bias.to(dev_w, torch.float32).unsqueeze(0), down.to(dev_w, torch.float32)], dim=0) * scale
        ).T.to(dt_w)

    kept: List[Tuple[int, float]] = []
    layer_logs: List[Dict[str, Any]] = []
    for l_idx in range(n_layers_edit):
        chosen = neu_order[l_idx][: rank + 1]
        Xp_l, Yp_l, Xv_l, rec_l = [], [], [], []
        for i, r in enumerate(fit_recs):
            ht2, _, cs = cache_h[r["id"]]
            _, xs_p, os_p = dd_run_subset(ht2, cs, r["p_idx"], capture_layer=l_idx)
            _, xs_v, _ = dd_run_subset(ht2, cs, r["v_idx"][:16], capture_layer=l_idx)
            xp = np.concatenate(xs_p, axis=0).astype(np.float32)
            op = np.concatenate(os_p, axis=0).astype(np.float32)
            ot = teacher_outs[l_idx][i].astype(np.float32)
            Xp_l.append(xp)
            Yp_l.append(ot - op)
            Xv_l.append(np.concatenate(xs_v, axis=0).astype(np.float32))
            rec_l.append(np.full(len(xp), i, dtype=np.int32))

        X = torch.from_numpy(np.concatenate(Xp_l, axis=0))
        Y = torch.from_numpy(np.concatenate(Yp_l, axis=0))
        Xv = torch.from_numpy(np.concatenate(Xv_l, axis=0))
        rec_arr = np.concatenate(rec_l)
        val_m = torch.from_numpy((rec_arr % 5) == 0)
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
            exp_v = 1.0 - float((Yva_c - (Xva_c @ BV) @ V.T).pow(2).sum().item()) / tot_va
            if best is None or exp_v > best[0]:
                best = (exp_v, float(lam), BV.clone(), V.clone())
        exp_v, best_lam, BV, V = best
        sc = (Xtr_c @ BV).std(0).clamp_min(1e-8)
        up = (BV / sc.unsqueeze(0)).T.contiguous()
        up_proj = up - (up @ x_dir).unsqueeze(-1) * x_dir.unsqueeze(0)
        down = (V * sc.unsqueeze(0)).T.contiguous()

        Xk = torch.cat([X, Xv], dim=0)
        yk = torch.cat([torch.ones(len(X)), torch.zeros(len(Xv))], dim=0)
        wk = torch.cat([torch.full((len(X),), 0.5 / len(X)), torch.full((len(Xv),), 0.5 / len(Xv))], dim=0)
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

        rp_m = float((X @ k_route).mean().item())
        rv_scores = (Xv @ k_route).numpy()
        rv_m, rv_p95 = float(rv_scores.mean()), float(np.percentile(rv_scores, 95))

        best_g, best_obj, kp_b, kv_b = 0.0, float("inf"), 0.0, 0.0
        for g in gammas:
            write_layer(l_idx, chosen, w_gate, k_const, up_proj, down, bias, g)
            kp, kv = eval_val()
            obj = kp + voiced_weight * kv
            if g == 0.0 or obj < best_obj - 1e-5:
                best_obj = obj
                best_g = float(g)
                kp_b, kv_b = kp, kv
        write_layer(l_idx, chosen, w_gate, k_const, up_proj, down, bias, best_g)
        if best_g > 0.0:
            kept.append((l_idx, best_g))
        layer_logs.append(
            {
                "layer": l_idx,
                "exp_val": round(exp_v, 3),
                "lam": best_lam,
                "route_pause": round(rp_m, 3),
                "route_voiced": round(rv_m, 3),
                "route_voiced_p95": round(rv_p95, 3),
                "best_g": best_g,
                "val_pKL": round(kp_b, 4),
                "val_vDrift": round(kv_b, 4),
            }
        )
        print(
            f"  L{l_idx} | exp={exp_v:+.3f} | route(p={rp_m:.2f}, v={rv_m:.2f}, v95={rv_p95:.2f}) | best_g={best_g} | pKL={kp_b:.4f} (base {base_kp:.4f}) vDrift={kv_b:.4f}",
            flush=True,
        )

    final_kp, final_kv = eval_val()
    kl_red = 100.0 * (base_kp - final_kp) / max(1e-8, base_kp)
    overrides: Dict[str, torch.Tensor] = {}
    for l_idx, _g in kept:
        mlp = dd_layers[l_idx].feed_forward
        for pname in ("w1", "w3", "w2"):
            key = f"model.depth_decoder.model.layers.{l_idx}.feed_forward.{pname}.weight"
            overrides[key] = getattr(mlp, pname).weight.detach().cpu().clone()

    meta = {
        "basersi_comma_repair": {
            "method": "routed_inplace_depth_decoder_swiglu",
            "rank": rank,
            "slope": slope,
            "threshold": threshold,
            "voiced_weight": voiced_weight,
            "kept_layers": kept,
            "val_pause_kl_base": round(base_kp, 4),
            "val_pause_kl_after": round(final_kp, 4),
            "val_pause_kl_reduction_pct": round(kl_red, 2),
            "val_voiced_drift": round(final_kv, 4),
            "layers": layer_logs,
            "fit_elapsed_s": round(time.time() - t0, 1),
        }
    }
    print(
        f"[BaseRSI-DD] Done in {time.time()-t0:.1f}s | kept={kept} | pKL={base_kp:.4f}->{final_kp:.4f} (-{kl_red:.1f}%) | vDrift={final_kv:.4f}",
        flush=True,
    )
    return overrides, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply Routed DepthDecoder SwiGLU BaseRSI comma repair and pack single-weight LoopLFM3 bundle")
    ap.add_argument("--base-model", type=Path, default=Path.home() / "models/LiquidAI/LFM3-Omni-2B")
    ap.add_argument("--loop-adapter", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=V10_DIR / "clean_v11_loop_pack.pt")
    ap.add_argument("--rank", type=int, default=96)
    ap.add_argument("--slope", type=float, default=14.0)
    ap.add_argument("--threshold", type=float, default=0.50)
    ap.add_argument("--voiced-weight", type=float, default=5.0)
    ap.add_argument("--max-layers", type=int, default=3)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    overrides, meta = fit_and_apply_dd_comma_basersi(
        args.base_model,
        args.loop_adapter,
        args.pack,
        device=args.device,
        rank=args.rank,
        slope=args.slope,
        threshold=args.threshold,
        voiced_weight=args.voiced_weight,
        max_layers=args.max_layers,
    )
    if not overrides:
        raise RuntimeError("BaseRSI validation gate selected zero layers (best_g=0 everywhere); refusing to pack.")

    pack_bundled_looplfm3(
        args.base_model,
        args.loop_adapter,
        args.out_dir,
        weight_overrides=overrides,
        extra_metadata=meta,
    )


if __name__ == "__main__":
    main()
