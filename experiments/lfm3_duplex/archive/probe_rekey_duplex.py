#!/usr/bin/env python3
"""End-to-end BaseRSI `ReKey` feasibility probe at `<|duplex_out|>` (`<|im_end|>`)
for `lfm3-duplex` (`v6_merged_model`, `T=1`).

Executes Stage 0 (Teacher harness screen + `x_mlpin` linear separability + Site Test),
Stage 1 (single-event `ReKey` R0 x 4 + cross-event interference matrix + residual-gap
cosine & top-8 subspace overlap), Stage 2 (C0 baseline vs C1 3-way logit bias vs
R1 joint `rekey-lfm3-v1` [bias on/off] vs R2 multi-slot event-gated NeuroCRISPR preview),
and Stage 3 (full closed-loop `eval_zh_duplex.py` with `DepthDecoder` + `LiquidCodec`
+ stock `LFM3-Omni-2B` ASR on `synth_real_v6/test.jsonl`), writing `probe_report.json`,
`probe_summary.md`, and (if Pass A) `rekey_bank_v1/`.
"""

from __future__ import annotations
import os

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors.torch import save_file as save_safetensors
import torch

_THIS_DIR = Path(__file__).resolve().parent
_LOOPLFM3_DIR = _THIS_DIR.parent / "looplfm3"
for _p in (str(_THIS_DIR), str(_LOOPLFM3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from basersi_lfm3 import ReKeyBank, fit_rekey_bank  # noqa: E402
from duplex_sim_harness import (  # noqa: E402
    DEC_SILENT,
    DEC_SPEECH_CONT,
    DEC_SPEECH_TEXT,
    EVENT_FAMILIES,
    HARNESS_NAMES,
    DuplexProbeModel,
    EventProbePoint,
    PreparedEpisode,
    compute_centroid_cosines,
    compute_gap_subspace_metrics,
    evaluate_fast_decisions,
    fit_l2_logistic_cv_auroc,
    load_split_episodes,
    screen_teacher_harnesses,
)
import eval_zh_duplex as EZ  # noqa: E402
import local_hooks as LH  # noqa: E402
from train_zh_duplex import _import_loop_lfm3  # noqa: E402


def export_rekey_bank_v1(
    bank: ReKeyBank,
    out_dir: Path,
    *,
    gamma: float,
    hidden_size: int,
    num_hidden_layers: int,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Export a fitted `ReKeyBank` in standard `rekey-lfm3-v1` Rust-compatible format (`loop_depth=1`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    steps_meta: List[Dict[str, Any]] = []
    for s_idx in sorted(bank.step_indices):
        bp = bank.params[s_idx]
        p = f"steps.{s_idx}"
        tensors[f"{p}.up"] = bp["up"].detach().cpu().to(torch.float32).contiguous()
        tensors[f"{p}.down"] = bp["down"].detach().cpu().to(torch.float32).contiguous()
        tensors[f"{p}.bias"] = bp["bias"].detach().cpu().to(torch.float32).contiguous()
        tensors[f"{p}.k_const"] = bp["k_const"].detach().cpu().to(torch.float32).contiguous()
        tensors[f"{p}.k_route"] = bp["k_route"].detach().cpu().to(torch.float32).contiguous()
        tensors[f"{p}.w_gate"] = bp["w_gate"].detach().cpu().to(torch.float32).contiguous()
        steps_meta.append({
            "step_idx": int(s_idx),
            "stage": "coda",
            "layer_idx": int(s_idx),
            "pass_idx": 0,
            "core_offset": -1,
        })

    weights_path = out_dir / "rekey.safetensors"
    save_safetensors(tensors, str(weights_path))
    sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    cfg = {
        "format": "rekey-lfm3-v1",
        "version": 1,
        "base_model_type": "lfm3_omni",
        "hidden_size": int(hidden_size),
        "num_hidden_layers": int(num_hidden_layers),
        "core_start": 0,
        "core_end": 0,
        "loop_depth": 1,
        "rank": int(bank.rank),
        "slope": float(bank.slope),
        "threshold": float(bank.threshold),
        "unit_gate_scale": float(bank.unit_gate_scale),
        "gamma": float(gamma),
        "steps": steps_meta,
        "weights_file": "rekey.safetensors",
        "weights_sha256": sha,
        "metadata": metadata,
    }
    (out_dir / "rekey_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
    return cfg


def _clear_cache(device: str) -> None:
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _select_best_harness_per_event(
    stage0_train: Dict[str, Any],
    stage0_val: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Pick the strongest Teacher harness per event using train+val Verified gap counts & Holm p."""
    chosen: Dict[str, Dict[str, Any]] = {}
    for ev in EVENT_FAMILIES:
        best_h: Optional[str] = None
        best_key: Tuple[int, int, float, int] = (-1, -1, -1.0, -1)
        for h_name in HARNESS_NAMES:
            tr_e = stage0_train["harnesses"][h_name][ev]
            va_e = stage0_val["harnesses"][h_name][ev]
            sig = int(bool(tr_e["stat_significant"]))
            tr_vg = int(tr_e["verified_gap_count"])
            va_vg = int(va_e["verified_gap_count"])
            delta = float(tr_e["mean_ep_delta"])
            key = (sig, tr_vg, delta, va_vg)
            if key > best_key:
                best_key = key
                best_h = h_name
        assert best_h is not None
        tr_e = stage0_train["harnesses"][best_h][ev]
        va_e = stage0_val["harnesses"][best_h][ev]
        chosen[ev] = {
            "harness": best_h,
            "train_verified_gaps": int(tr_e["verified_gap_count"]),
            "train_student_fails": int(tr_e["student_fail_count"]),
            "train_p_holm": float(tr_e["p_holm"]),
            "train_significant": bool(tr_e["stat_significant"]),
            "val_verified_gaps": int(va_e["verified_gap_count"]),
            "val_p_holm": float(va_e["p_holm"]),
            "val_significant": bool(va_e["stat_significant"]),
        }
    return chosen


def _collect_mlpin_separability(
    model: DuplexProbeModel,
    preps: Sequence[PreparedEpisode],
    probe_layers: Sequence[int],
) -> Dict[str, Any]:
    """Collect `<|im_end|>` `x_mlpin` across all event points and compute 5-fold L2 AUROC & centroid cosines."""
    model.clear_all_edits()
    feats_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in probe_layers}
    labels: List[str] = []

    for prep in preps:
        if not prep.event_points:
            continue
        pos = [pt.decision_pos for pt in prep.event_points]
        _, mlpin_map = model.run_fast_episode_decisions(prep, capture_mlpin_positions=pos)
        assert mlpin_map is not None
        for l in probe_layers:
            feats_by_layer[l].append(mlpin_map[l])
        labels.extend(pt.event_type for pt in prep.event_points)

    lbl_arr = np.asarray(labels)
    counts = {ev: int((lbl_arr == ev).sum()) for ev in EVENT_FAMILIES}
    per_layer: Dict[str, Any] = {}
    best_upper_mean_auroc = 0.0

    for l in probe_layers:
        if not feats_by_layer[l]:
            continue
        X = np.concatenate(feats_by_layer[l], axis=0)
        auroc_by_ev: Dict[str, Optional[float]] = {}
        vals: List[float] = []
        for ev in EVENT_FAMILIES:
            y = (lbl_arr == ev).astype(np.int32)
            auc = fit_l2_logistic_cv_auroc(X, y)
            if np.isfinite(auc):
                auroc_by_ev[ev] = round(float(auc), 4)
                vals.append(float(auc))
            else:
                auroc_by_ev[ev] = None
        mean_auc = round(float(np.mean(vals)), 4) if vals else 0.0
        if l >= 12 and mean_auc > best_upper_mean_auroc:
            best_upper_mean_auroc = mean_auc
        cosines = compute_centroid_cosines(X, labels, EVENT_FAMILIES)
        per_layer[f"L{l}"] = {
            "mean_auroc": mean_auc,
            "auroc_by_event": auroc_by_ev,
            "centroid_cosines": cosines,
        }

    return {
        "total_points": len(labels),
        "counts_by_event": counts,
        "best_upper12_mean_auroc": round(best_upper_mean_auroc, 4),
        "per_layer": per_layer,
    }


def _build_regap_and_key_pools(
    model: DuplexProbeModel,
    train_preps: Sequence[PreparedEpisode],
    chosen_harnesses: Dict[str, Dict[str, Any]],
    stage0_train: Dict[str, Any],
    *,
    max_site_tests_per_event: int = 8,
    max_gaps_per_event: int = 64,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    Dict[str, List[Dict[str, Any]]],
    Dict[str, Any],
    Dict[int, Dict[str, np.ndarray]],
]:
    """Capture telescopic ReGap records, Site Test diagnostics, and 3-class routing key records."""
    model.clear_all_edits()
    prep_by_id = {p.episode_id: p for p in train_preps}

    # First collect context (cls=0) and Student-correct `<|im_end|>` (cls=2) activations across train_preps
    ctx_acts_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in range(model.n_layers)}
    ok_dec_acts_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in range(model.n_layers)}
    ok_dec_events: List[str] = []

    for prep in train_preps:
        n_tok = prep.full_embeds.shape[1]
        # Sample up to 6 non-decision context tokens + all decision positions
        dec_set = set(prep.decision_positions)
        ctx_cand = [i for i in range(1, n_tok) if i not in dec_set]
        ctx_step = max(1, len(ctx_cand) // 6)
        ctx_pos = ctx_cand[::ctx_step][:6]
        all_pos = ctx_pos + list(prep.decision_positions)
        logits_3, mlpin_map = model.run_fast_episode_decisions(prep, capture_mlpin_positions=all_pos)
        assert mlpin_map is not None
        preds = np.argmax(logits_3, axis=-1)
        n_ctx = len(ctx_pos)
        # Map chunk index -> event type if any
        pt_ev_by_chunk = {pt.chunk_index: pt.event_type for pt in prep.event_points}
        ok_rel_indices: List[int] = []
        for c_i, pr in enumerate(preds):
            if int(pr) == prep.gt_decisions[c_i]:
                ok_rel_indices.append(n_ctx + c_i)
                ok_dec_events.append(pt_ev_by_chunk.get(c_i, "normal_ok"))
        # Subsample ok_rel_indices to at most 12 per episode to keep key fitting balanced & fast
        if len(ok_rel_indices) > 12:
            stride = max(1, len(ok_rel_indices) // 12)
            ok_rel_indices = ok_rel_indices[::stride][:12]
        for l in range(model.n_layers):
            if n_ctx > 0:
                ctx_acts_by_layer[l].append(mlpin_map[l][:n_ctx])
            if ok_rel_indices:
                ok_dec_acts_by_layer[l].append(mlpin_map[l][ok_rel_indices])

    # Capture ReGap + Site Test for every Verified gap (and fallback top-margin Student fails if < 4 vgaps)
    gap_records_by_event: Dict[str, List[Dict[str, Any]]] = {e: [] for e in EVENT_FAMILIES}
    site_test_by_event: Dict[str, List[Dict[str, Any]]] = {e: [] for e in EVENT_FAMILIES}
    gaps_by_layer_event: Dict[int, Dict[str, List[np.ndarray]]] = {
        l: {e: [] for e in EVENT_FAMILIES} for l in range(model.n_layers)
    }

    for ev in EVENT_FAMILIES:
        h_name = chosen_harnesses[ev]["harness"]
        vgap_items = list(stage0_train["harnesses"][h_name][ev]["verified_gap_items"])
        if len(vgap_items) > max_gaps_per_event:
            stride = max(1, len(vgap_items) // max_gaps_per_event)
            vgap_items = vgap_items[::stride][:max_gaps_per_event]

        for idx, item in enumerate(vgap_items):
            prep = prep_by_id[item["episode_id"]]
            pt = next(
                p for p in prep.event_points if p.chunk_index == int(item["chunk_index"]) and p.event_type == ev
            )
            stu_emb, tea_emb = model.build_teacher_sequence(prep, pt, h_name)
            do_site = idx < max_site_tests_per_event
            cap = model.capture_regap_and_site_test(stu_emb, tea_emb, run_site_test=do_site)
            gap_records_by_event[ev].append(
                {
                    "row_id": f"{pt.episode_id}#c{pt.chunk_index}#{ev}",
                    "episode_id": pt.episode_id,
                    "event_type": ev,
                    "tail": 0,  # single decision token -> include in bias estimate!
                    "U": cap["U"],
                    "J": cap["J"],
                }
            )
            for l in range(model.n_layers):
                gaps_by_layer_event[l][ev].append(cap["J"][l])
            if do_site and "site_test" in cap:
                site_test_by_event[ev].append(cap["site_test"])

    # Build event-specific key_records:
    #   cls=0: context tokens
    #   cls=1: this event's Verified gap `<|im_end|>` activations
    #   cls=2: Student-correct `<|im_end|>` activations + OTHER events' Verified gap `<|im_end|>` activations!
    ctx_cat = {
        l: np.concatenate(ctx_acts_by_layer[l], axis=0)
        for l in range(model.n_layers)
        if ctx_acts_by_layer[l]
    }
    ok_cat = {
        l: np.concatenate(ok_dec_acts_by_layer[l], axis=0)
        for l in range(model.n_layers)
        if ok_dec_acts_by_layer[l]
    }

    key_records_by_event: Dict[str, List[Dict[str, Any]]] = {}
    for ev in EVENT_FAMILIES:
        ev_recs = gap_records_by_event[ev]
        if not ev_recs:
            key_records_by_event[ev] = []
            continue
        other_recs = [r for e2, lst in gap_records_by_event.items() if e2 != ev for r in lst]
        X_map: Dict[int, np.ndarray] = {}
        cls_parts: List[np.ndarray] = []
        n_ctx = len(ctx_cat[0])
        n_pos = len(ev_recs)
        n_ok = len(ok_cat[0])
        n_other = len(other_recs)
        cls_parts.append(np.zeros(n_ctx, dtype=np.int32))
        cls_parts.append(np.ones(n_pos, dtype=np.int32))
        cls_parts.append(np.full(n_ok + n_other, 2, dtype=np.int32))
        cls_vec = np.concatenate(cls_parts, axis=0)
        for l in range(model.n_layers):
            parts = [
                ctx_cat[l],
                np.concatenate([r["U"][l] for r in ev_recs], axis=0),
                ok_cat[l],
            ]
            if other_recs:
                parts.append(np.concatenate([r["U"][l] for r in other_recs], axis=0))
            X_map[l] = np.concatenate(parts, axis=0)
        key_records_by_event[ev] = [{"X": X_map, "cls": cls_vec}]

    # Aggregate Site Test summary
    site_summary: Dict[str, Any] = {}
    for ev, rows in site_test_by_event.items():
        if not rows:
            site_summary[ev] = {"count": 0}
            continue
        site_summary[ev] = {
            "count": len(rows),
            "mean_kl_base": round(float(np.mean([r["kl_base"] for r in rows])), 4),
            "mean_kl_red_ffn_res_all24_pct": round(float(np.mean([r["kl_red_ffn_res_all24_pct"] for r in rows])), 2),
            "mean_kl_red_ffn_res_upper12_pct": round(float(np.mean([r["kl_red_ffn_res_upper12_pct"] for r in rows])), 2),
            "mean_kl_red_op_delta_only_pct": round(float(np.mean([r["kl_red_op_delta_only_pct"] for r in rows])), 2),
            "mean_kl_red_ffn_delta_only_pct": round(float(np.mean([r["kl_red_ffn_delta_only_pct"] for r in rows])), 2),
        }

    # Stack gaps per layer per event for subspace diagnostics
    gaps_stacked: Dict[int, Dict[str, np.ndarray]] = {}
    for l in (6, 12, 16, 20, 23):
        if l < model.n_layers:
            gaps_stacked[l] = {
                ev: np.concatenate(gaps_by_layer_event[l][ev], axis=0)
                for ev in EVENT_FAMILIES
                if gaps_by_layer_event[l][ev]
            }

    return gap_records_by_event, key_records_by_event, site_summary, gaps_stacked


def _eval_fast_split(
    model: DuplexProbeModel,
    preps: Sequence[PreparedEpisode],
) -> Dict[str, Any]:
    logits_by_ep: Dict[str, np.ndarray] = {}
    for prep in preps:
        l3, _ = model.run_fast_episode_decisions(prep)
        logits_by_ep[prep.episode_id] = l3
    return evaluate_fast_decisions(preps, logits_by_ep)


def _line_search_bank(
    model: DuplexProbeModel,
    val_preps: Sequence[PreparedEpisode],
    bank: ReKeyBank,
    *,
    gammas: Sequence[float] = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5),
    zero_bias: bool = False,
    target_event: Optional[str] = None,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    """Grid line search over scalar `gamma` on `val_preps`."""
    best_gamma = 0.0
    best_score = -1e9
    best_metrics: Dict[str, Any] = {}
    trace: List[Dict[str, Any]] = []

    for g in gammas:
        if g == 0.0:
            model.clear_all_edits()
        else:
            model.set_bank(bank, g, zero_bias=zero_bias)
        m = _eval_fast_split(model, val_preps)
        if target_event is not None and m["event_acc"].get(target_event) is not None:
            # Target event accuracy with mild penalty if false_speak_rate rises > 0.06
            pen = max(0.0, float(m["false_speak_rate"]) - 0.06) * 2.0
            score = float(m["event_acc"][target_event]) + 0.15 * float(m["composite_decision_score"]) - pen
        else:
            score = float(m["composite_decision_score"])
        trace.append(
            {
                "gamma": float(g),
                "score": round(score, 4),
                "composite": m["composite_decision_score"],
                "silence_f1": m["silence_f1"],
                "false_speak_rate": m["false_speak_rate"],
                "backchannel_f1": m["backchannel_f1"],
                "barge_yield_acc": m["barge_yield_acc"],
                "eos_stop_acc": m["eos_stop_acc"],
                "event_acc": m["event_acc"],
            }
        )
        if score > best_score + 1e-6:
            best_score = score
            best_gamma = float(g)
            best_metrics = m

    model.clear_all_edits()
    return best_gamma, best_metrics, trace


def _fit_control_c1_logit_bias(
    model: DuplexProbeModel,
    val_preps: Sequence[PreparedEpisode],
) -> Tuple[List[float], Dict[str, Any]]:
    """Control C1: fit global 3-way logit bias `delta_b in R^3` on `val_preps` (zero input dependence)."""
    model.clear_all_edits()
    base_logits = {p.episode_id: model.run_fast_episode_decisions(p)[0] for p in val_preps}

    best_bias = [0.0, 0.0, 0.0]
    best_metrics = evaluate_fast_decisions(val_preps, base_logits)
    best_score = float(best_metrics["composite_decision_score"])

    grid_sil = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    grid_txt = (-1.5, -0.5, 0.0, 0.5, 1.0, 1.5, 2.5)
    for b_sil in grid_sil:
        for b_txt in grid_txt:
            bias = np.array([b_sil, b_txt, 0.0], dtype=np.float32)
            shifted = {ep_id: arr + bias[None, :] for ep_id, arr in base_logits.items()}
            m = evaluate_fast_decisions(val_preps, shifted)
            sc = float(m["composite_decision_score"])
            if sc > best_score + 1e-6:
                best_score = sc
                best_bias = [float(b_sil), float(b_txt), 0.0]
                best_metrics = m

    return best_bias, best_metrics


@contextmanager
def _clean_stock_asr_context(probe_model: DuplexProbeModel, stock_dir: Path):
    """Temporarily route `local_hooks.transcribe_pcm_16k_lfm3` to clean stock `LFM3-Omni-2B`
    with all probe hooks paused, without modifying `eval_zh_duplex.py` or `local_hooks.py`."""
    orig_fn = LH.transcribe_pcm_16k_lfm3
    stock_cache: Dict[str, Any] = {}

    def _wrapped_asr(full_omni, processor, pcm_16k, *, device="mps", **kwargs):
        prev_paused = probe_model._paused
        probe_model.pause_hooks(True)
        try:
            if "bundle" not in stock_cache:
                loop_mod = _import_loop_lfm3()
                stock_cache["bundle"] = loop_mod.load_lfm3_omni_full(
                    str(stock_dir), device=device, dtype=probe_model.dtype
                )
            s_omni, s_proc = stock_cache["bundle"]
            return orig_fn(s_omni, s_proc, pcm_16k, device=device, **kwargs)
        finally:
            probe_model.pause_hooks(prev_paused)

    LH.transcribe_pcm_16k_lfm3 = _wrapped_asr
    try:
        yield
    finally:
        LH.transcribe_pcm_16k_lfm3 = orig_fn
        stock_cache.clear()
        _clear_cache(probe_model.device)


def _run_stage3_closed_loop(
    probe_model: DuplexProbeModel,
    test_eps: Sequence[Dict[str, Any]],
    *,
    dataset_dir: Path,
    model_dir: Path,
    stock_model_dir: Path,
    arms_to_run: Sequence[Tuple[str, Callable[[], None]]],
) -> Dict[str, Any]:
    """Run full closed-loop `eval_zh_duplex.py` (DepthDecoder + LiquidCodec + stock ASR) on `test.jsonl`."""
    out: Dict[str, Any] = {}
    with _clean_stock_asr_context(probe_model, stock_model_dir):
        for arm_name, setup_fn in arms_to_run:
            probe_model.clear_all_edits()
            setup_fn()
            t0 = time.perf_counter()
            try:
                preds = EZ.run_real_lfm3_predictions(
                    test_eps,
                    dataset_dir=dataset_dir,
                    model_dir=str(model_dir),
                    arm="stock",
                    arm_label=arm_name,
                    checkpoint_dir=model_dir,
                    device=probe_model.device,
                    dtype_str=probe_model.dtype_str,
                    samples_dir=None,
                    save_sample_limit=0,
                    loaded_bundle=(probe_model.full_omni, probe_model.processor),
                )
                elapsed = time.perf_counter() - t0
                metrics = EZ.evaluate_predictions(
                    test_eps,
                    preds,
                    arm_name=arm_name,
                    asr_hook=lambda _ep, pred_ep: str(pred_ep.get("asr_transcript", "")),
                )
                metrics["wall_seconds"] = round(elapsed, 2)
                out[arm_name] = metrics
            except Exception as exc:
                out[arm_name] = {
                    "arm": arm_name,
                    "error": f"{type(exc).__name__}: {exc}",
                    "wall_seconds": round(time.perf_counter() - t0, 2),
                }
            finally:
                probe_model.clear_all_edits()
                _clear_cache(probe_model.device)
    return out


def _decide_go_no_go(
    chosen_harnesses: Dict[str, Dict[str, Any]],
    sep_diag: Dict[str, Any],
    site_summary: Dict[str, Any],
    stage1: Dict[str, Any],
    stage2: Dict[str, Any],
    stage3: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply the exact Pass A / Pass B / Fail C decision tree from the probe design."""
    sig_events = [
        ev for ev, info in chosen_harnesses.items() if info["train_significant"] and info["train_verified_gaps"] >= 5
    ]
    upper_auroc = float(sep_diag.get("best_upper12_mean_auroc", 0.0))

    site_vals = [
        v["mean_kl_red_ffn_res_upper12_pct"]
        for v in site_summary.values()
        if isinstance(v, dict) and v.get("count", 0) > 0
    ]
    mean_site_upper12 = float(np.mean(site_vals)) if site_vals else 0.0

    # Check Stage 3 closed-loop metrics if present
    c0 = stage3.get("C0_base", {})
    c1 = stage3.get("C1_logit_bias", {})
    r1 = stage3.get("R1_joint_rekey", {})
    r2 = stage3.get("R2_multislot_rekey", {})

    reasons: List[str] = []
    if len(sig_events) == 0:
        reasons.append("Stage 0: no event achieved Holm p <= 0.05 with >= 5 Verified gaps under H1/H2/H3.")
        return {
            "verdict": "Fail C",
            "route": "Deletion Tuning / GRPO mask on <|duplex_out|>",
            "reasons": reasons,
            "sig_events": sig_events,
            "best_upper12_mean_auroc": upper_auroc,
            "mean_site_upper12_kl_red_pct": round(mean_site_upper12, 2),
        }

    # Check R1 joint closed-loop improvement over BOTH C0 and C1
    r1_val_gamma = float(stage2.get("R1_joint_bias_on", {}).get("best_gamma", 0.0))
    r1_zb_gamma = float(stage2.get("R1_joint_bias_off", {}).get("best_gamma", 0.0))
    r1_active_gamma = max(r1_val_gamma, r1_zb_gamma)

    if r1 and c0 and c1 and r1_active_gamma > 0.0:
        eos_gain = float(r1.get("eos_rate", 0.0)) - max(float(c0.get("eos_rate", 0.0)), float(c1.get("eos_rate", 0.0)))
        bc_gain = float(r1.get("backchannel_f1", 0.0)) - max(
            float(c0.get("backchannel_f1", 0.0)), float(c1.get("backchannel_f1", 0.0))
        )
        barge_drop = min(
            float(c0.get("barge_in_yield_chunks_mean", 9.0)),
            float(c1.get("barge_in_yield_chunks_mean", 9.0)),
        ) - float(r1.get("barge_in_yield_chunks_mean", 9.0))
        fs_ok = float(r1.get("false_speak_rate", 1.0)) <= 0.05
        cer_delta = float(r1.get("text_channel_cer", 1.0)) - float(c0.get("text_channel_cer", 1.0))
        lat_delta = float(r1.get("chunk_latency_ms_p95", 0.0)) - float(c0.get("chunk_latency_ms_p95", 0.0))
        hit_target = (eos_gain >= 0.25) or (bc_gain >= 0.15) or (barge_drop >= 0.30)
        if len(sig_events) >= 2 and hit_target and fs_ok and cer_delta <= 0.02 and lat_delta < 3.0:
            reasons.append(
                f"R1 joint ReKey beat C0 & C1 on closed-loop test (eos_gain={eos_gain:+.3f}, "
                f"bc_gain={bc_gain:+.3f}, barge_drop={barge_drop:+.3f}, false_speak={r1.get('false_speak_rate')}, "
                f"text_cer_delta={cer_delta:+.4f}, lat_p95_delta={lat_delta:+.2f}ms)."
            )
            return {
                "verdict": "Pass A",
                "route": "Wire standard single-bank rekey-lfm3-v1 into crates/lfm3-duplex",
                "reasons": reasons,
                "sig_events": sig_events,
                "best_upper12_mean_auroc": upper_auroc,
                "mean_site_upper12_kl_red_pct": round(mean_site_upper12, 2),
            }

    # Check Pass B: site overlap detected & R2 multi-slot recovers single-event gains
    single_pos = [
        ev
        for ev, info in stage1.get("single_event_banks", {}).items()
        if float(info.get("best_gamma", 0.0)) > 0.0 and float(info.get("delta_self_val", 0.0)) >= 0.05
    ]
    r2_val_comp = float(stage2.get("R2_multislot", {}).get("val_metrics", {}).get("composite_decision_score", 0.0))
    r1_val_comp = max(
        float(stage2.get("R1_joint_bias_on", {}).get("val_metrics", {}).get("composite_decision_score", 0.0)),
        float(stage2.get("R1_joint_bias_off", {}).get("val_metrics", {}).get("composite_decision_score", 0.0)),
    )
    c0_val_comp = float(stage2.get("C0_base", {}).get("val_metrics", {}).get("composite_decision_score", 0.0))
    c1_val_comp = float(stage2.get("C1_logit_bias", {}).get("val_metrics", {}).get("composite_decision_score", 0.0))

    r2_beats_all_val = (r2_val_comp > max(c0_val_comp, c1_val_comp) + 0.01) and (r2_val_comp > r1_val_comp + 0.005)
    r2_closed_gain = False
    if r2 and c0 and c1:
        r2_eos_g = float(r2.get("eos_rate", 0.0)) - max(float(c0.get("eos_rate", 0.0)), float(c1.get("eos_rate", 0.0)))
        r2_bc_g = float(r2.get("backchannel_f1", 0.0)) - max(
            float(c0.get("backchannel_f1", 0.0)), float(c1.get("backchannel_f1", 0.0))
        )
        r2_barge_d = min(
            float(c0.get("barge_in_yield_chunks_mean", 9.0)),
            float(c1.get("barge_in_yield_chunks_mean", 9.0)),
        ) - float(r2.get("barge_in_yield_chunks_mean", 9.0))
        r2_closed_gain = (r2_eos_g >= 0.15) or (r2_bc_g >= 0.10) or (r2_barge_d >= 0.25)

    if len(single_pos) >= 1 and upper_auroc >= 0.85 and mean_site_upper12 >= 50.0 and (r2_beats_all_val or r2_closed_gain):
        reasons.append(
            f"Single-event ReKey worked on {single_pos} with strong mlpin separability (AUROC={upper_auroc:.3f}) "
            f"and upper-12 Site Test ({mean_site_upper12:.1f}%), while joint R1 suffered interference and R2 multi-slot recovered gain."
        )
        return {
            "verdict": "Pass B",
            "route": "Upgrade rekey-lfm3-v1 to NeuroCRISPR multi-slot event-gated residual banks",
            "reasons": reasons,
            "sig_events": sig_events,
            "single_event_positive": single_pos,
            "best_upper12_mean_auroc": upper_auroc,
            "mean_site_upper12_kl_red_pct": round(mean_site_upper12, 2),
        }

    # Otherwise Fail C: explain exact failure mode
    if mean_site_upper12 < 40.0:
        reasons.append(f"Upper-12 post_ffn_norm Site Test KL reduction too low ({mean_site_upper12:.1f}% < 40%).")
    if upper_auroc < 0.70:
        reasons.append(f"mlpin linear separability at <|im_end|> too weak (AUROC={upper_auroc:.3f} < 0.70).")
    if not single_pos:
        reasons.append("Single-event ReKey failed to yield >= +5pp val gain with gamma > 0.")
    if r1_active_gamma == 0.0:
        reasons.append("Joint ReKey line search selected gamma = 0 on validation set.")
    if not reasons:
        reasons.append(
            "Joint and multi-slot ReKey failed to outperform C0 + C1 global logit-bias control under closed-loop test."
        )
    return {
        "verdict": "Fail C",
        "route": "Deletion Tuning / GRPO mask on <|duplex_out|> (ShortConv/SelfAttn LoRA, frozen DepthDecoder)",
        "reasons": reasons,
        "sig_events": sig_events,
        "single_event_positive": single_pos,
        "best_upper12_mean_auroc": upper_auroc,
        "mean_site_upper12_kl_red_pct": round(mean_site_upper12, 2),
    }


def _render_summary_md(report: Dict[str, Any]) -> str:
    v = report["verdict"]
    lines: List[str] = [
        "# `lfm3-duplex` `<|duplex_out|>` BaseRSI `ReKey` 可行性探针实测报告",
        "",
        f"- **最终判定**：**`{v['verdict']}`** → `{v['route']}`",
        f"- **底座 $M_0$**：`{report['config']['model_dir']}`（`T=1`, `v6_onset_only`）",
        f"- **数据集**：`{report['config']['dataset_dir']}`（train={report['config']['n_train']}, val={report['config']['n_val']}, test={report['config']['n_test']}）",
        f"- **耗时**：{report['elapsed_seconds']:.1f} s",
        "",
        "### 判定依据",
    ]
    for r in v.get("reasons", []):
        lines.append(f"- {r}")

    lines.extend(["", "## Stage 0：同底座 Teacher Harness 筛选（H1 / H2 / H3）与 Site Test", ""])
    lines.append("| 事件 | 最优 Harness | Train Fails | Train VGap | Train `p_holm` | Val VGap | All24 残差精确度 | Upper12 FFN KL降幅 | Pure Op KL降幅 | Pure FFN KL降幅 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ev in EVENT_FAMILIES:
        ch = report["stage0"]["chosen_harnesses"][ev]
        st = report["stage0"]["site_test"].get(ev, {})
        lines.append(
            f"| `{ev}` | `{ch['harness']}` | {ch['train_student_fails']} | {ch['train_verified_gaps']} "
            f"| {ch['train_p_holm']:.4f} | {ch['val_verified_gaps']} "
            f"| {st.get('mean_kl_red_ffn_res_all24_pct', '—')}% "
            f"| {st.get('mean_kl_red_ffn_res_upper12_pct', '—')}% "
            f"| {st.get('mean_kl_red_op_delta_only_pct', '—')}% "
            f"| {st.get('mean_kl_red_ffn_delta_only_pct', '—')}% |"
        )

    sep = report["stage0"]["mlpin_separability"]
    lines.extend(
        [
            "",
            f"- **`<|im_end|>` `x_mlpin` 5 折 L2 线性可分性**：高层（L12–23）最优平均 AUROC = **{sep['best_upper12_mean_auroc']}**（样本数 {sep['counts_by_event']}）。",
        ]
    )

    lines.extend(["", "## Stage 1：单事件 `ReKey` 与跨事件干涉矩阵（`val`）", ""])
    lines.append("| 单事件银行 $B_i$ | Best $\\gamma$ | Val 自事件 $\\Delta$ | 干涉 `barge_in` | 干涉 `backchannel` | 干涉 `eos_stop` | 干涉 `idle_side_talk` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    imat = report["stage1"].get("interference_matrix", {})
    for ev in EVENT_FAMILIES:
        sb = report["stage1"]["single_event_banks"].get(ev, {})
        row = imat.get(ev, {})
        lines.append(
            f"| `{ev}` | {sb.get('best_gamma', 0.0)} | {sb.get('delta_self_val', '—')} "
            + " ".join(f"| {row.get(e2, '—')}" for e2 in EVENT_FAMILIES)
            + " |"
        )

    lines.extend(["", "## Stage 2：快速决策对比（`val.jsonl`）", ""])
    lines.append("| 臂 | Best $\\gamma$ / Bias | Composite | `silence_f1` | `false_speak` | `barge_yield` | `bc_f1` | `eos_stop` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for arm_key in ("C0_base", "C1_logit_bias", "R1_joint_bias_on", "R1_joint_bias_off", "R2_multislot"):
        info = report["stage2"].get(arm_key)
        if not info:
            continue
        m = info["val_metrics"]
        param = info.get("best_gamma", info.get("bias_3", info.get("slot_gammas", "—")))
        lines.append(
            f"| `{arm_key}` | `{param}` | {m['composite_decision_score']} | {m['silence_f1']} "
            f"| {m['false_speak_rate']} | {m['barge_yield_acc']} | {m['backchannel_f1']} | {m['eos_stop_acc']} |"
        )

    lines.extend(["", "## Stage 3：完整闭环 `eval_zh_duplex.py` 实测（`test.jsonl`，含 `DepthDecoder` + `LiquidCodec` + Stock ASR）", ""])
    lines.append("| 臂 | `silence_f1` | `false_speak` | `barge_mean` / `p95(ms)` | `bc_f1` | `eos_rate` | `text_cer` | `speech_vs_text_cer` | `lat_p95(ms)` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm_name, m in report.get("stage3_closed_loop_test", {}).items():
        lines.append(
            f"| `{arm_name}` | {m.get('silence_f1')} | {m.get('false_speak_rate')} "
            f"| {m.get('barge_in_yield_chunks_mean')} / {m.get('barge_in_yield_ms_p95')} "
            f"| {m.get('backchannel_f1')} | {m.get('eos_rate')} | {m.get('text_channel_cer')} "
            f"| {m.get('speech_vs_text_align_cer')} | {m.get('chunk_latency_ms_p95')} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BaseRSI ReKey feasibility probe for lfm3-duplex <|duplex_out|>")
    p.add_argument("--model-dir", type=Path, default=Path("artifacts/lfm3_duplex/v6_merged_model"))
    p.add_argument("--stock-model-dir", type=Path, default=Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B"))))
    p.add_argument("--dataset-dir", type=Path, default=Path("artifacts/lfm3_duplex/synth_real_v6"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/lfm3_duplex/rekey_probe_v6"))
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--layer-scope", choices=("upper12", "all24"), default="upper12")
    p.add_argument("--max-episodes", type=int, default=0, help="If >0, cap train/val/test episodes for smoke test")
    p.add_argument("--skip-stage3", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[probe] Loading {args.model_dir} on {args.device} ({args.dtype}) | max_episodes={args.max_episodes}",
        flush=True,
    )
    model = DuplexProbeModel(
        args.model_dir,
        dataset_dir=args.dataset_dir,
        device=args.device,
        dtype_str=args.dtype,
    )
    step_indices = list(range(12, model.n_layers)) if args.layer_scope == "upper12" else list(range(model.n_layers))

    train_eps = load_split_episodes(args.dataset_dir, "train", max_episodes=args.max_episodes)
    val_eps = load_split_episodes(args.dataset_dir, "val", max_episodes=args.max_episodes)
    test_eps = load_split_episodes(args.dataset_dir, "test", max_episodes=args.max_episodes)
    print(f"[probe] Preparing episodes: train={len(train_eps)}, val={len(val_eps)}, test={len(test_eps)}", flush=True)

    train_preps = [model.prepare_episode(ep) for ep in train_eps]
    val_preps = [model.prepare_episode(ep) for ep in val_eps]
    _clear_cache(model.device)

    # ======================================================================
    # Stage 0: Teacher Harness Screen (H1/H2/H3) + mlpin Separability + Site Test
    # ======================================================================
    print("[Stage 0] Screening Teacher harnesses (H1/H2/H3) on train & val...", flush=True)
    stage0_train = screen_teacher_harnesses(model, train_preps)
    stage0_val = screen_teacher_harnesses(model, val_preps)
    chosen_harnesses = _select_best_harness_per_event(stage0_train, stage0_val)
    print("[Stage 0] Chosen harnesses:", json.dumps(chosen_harnesses, ensure_ascii=False), flush=True)

    probe_layers = [0, 6, 12, 16, 20, 23]
    print("[Stage 0] Measuring <|im_end|> x_mlpin 5-fold L2 linear separability...", flush=True)
    sep_diag = _collect_mlpin_separability(model, train_preps + val_preps, probe_layers)

    print("[Stage 0/1] Capturing telescopic ReGap & Site Test on train Verified gaps...", flush=True)
    gap_by_ev, key_by_ev, site_summary, gaps_stacked = _build_regap_and_key_pools(
        model, train_preps, chosen_harnesses, stage0_train
    )

    subspace_by_layer = {
        f"L{l}": compute_gap_subspace_metrics(ev_map, top_k=8)
        for l, ev_map in gaps_stacked.items()
    }

    # ======================================================================
    # Stage 1: Single-Event ReKey (R0 x 4) & Cross-Event Interference Matrix
    # ======================================================================
    print("[Stage 1] Fitting single-event ReKey banks & interference matrix...", flush=True)
    model.clear_all_edits()
    val_c0 = _eval_fast_split(model, val_preps)
    single_banks: Dict[str, ReKeyBank] = {}
    single_info: Dict[str, Any] = {}
    interference_matrix: Dict[str, Dict[str, Optional[float]]] = {}

    for ev in EVENT_FAMILIES:
        g_recs = gap_by_ev[ev]
        k_recs = key_by_ev[ev]
        if len(g_recs) < 2 or not k_recs:
            single_info[ev] = {
                "n_gaps": len(g_recs),
                "fitted": False,
                "best_gamma": 0.0,
                "delta_self_val": 0.0,
            }
            interference_matrix[ev] = {e2: None for e2 in EVENT_FAMILIES}
            continue
        n_f = min(5, len(g_recs))
        n_tr_est = max(2, len(g_recs) - max(1, (len(g_recs) + n_f - 1) // n_f))
        r_eff = min(int(args.rank), max(1, n_tr_est - 1))
        bank_ev = fit_rekey_bank(
            g_recs,
            k_recs,
            step_indices,
            rank=r_eff,
            n_folds=n_f,
            use_route_key=True,
        )
        single_banks[ev] = bank_ev
        best_g, best_m, trace = _line_search_bank(model, val_preps, bank_ev, target_event=ev)
        base_self = val_c0["event_acc"].get(ev)
        cand_self = best_m["event_acc"].get(ev) if best_m else base_self
        delta_self = round(float(cand_self) - float(base_self), 4) if (base_self is not None and cand_self is not None) else 0.0
        single_info[ev] = {
            "n_gaps": len(g_recs),
            "rank_used": r_eff,
            "fitted": True,
            "mean_explained_val": bank_ev.meta.get("mean_explained_val"),
            "best_gamma": best_g,
            "delta_self_val": delta_self,
            "val_metrics": {k: v for k, v in best_m.items() if k != "per_ep_event_scores"},
            "gamma_trace": trace,
        }
        row_i: Dict[str, Optional[float]] = {}
        for e2 in EVENT_FAMILIES:
            b2 = val_c0["event_acc"].get(e2)
            c2 = best_m["event_acc"].get(e2) if best_m else b2
            row_i[e2] = round(float(c2) - float(b2), 4) if (b2 is not None and c2 is not None) else None
        interference_matrix[ev] = row_i

    # ======================================================================
    # Stage 2: C0 vs C1 (Logit Bias) vs R1 (Joint ReKey bias on/off) vs R2 (Multi-Slot)
    # ======================================================================
    print("[Stage 2] Running C0, C1 (logit bias), R1 (joint ReKey), R2 (multi-slot NeuroCRISPR)...", flush=True)
    c1_bias, val_c1 = _fit_control_c1_logit_bias(model, val_preps)

    all_gap_recs = [r for ev in EVENT_FAMILIES for r in gap_by_ev[ev]]
    joint_bank: Optional[ReKeyBank] = None
    r1_on_info: Dict[str, Any] = {"fitted": False, "best_gamma": 0.0, "val_metrics": {k: v for k, v in val_c0.items() if k != "per_ep_event_scores"}}
    r1_off_info: Dict[str, Any] = {"fitted": False, "best_gamma": 0.0, "val_metrics": {k: v for k, v in val_c0.items() if k != "per_ep_event_scores"}}

    if len(all_gap_recs) >= 2:
        # Joint key_records: cls=0 ctx, cls=1 ALL Verified-gap `<|im_end|>`, cls=2 Student-correct `<|im_end|>`
        # Reuse ctx & ok activations from any populated key_by_ev entry
        sample_ev = next((ev for ev in EVENT_FAMILIES if key_by_ev[ev]), None)
        if sample_ev is not None:
            ref_kr = key_by_ev[sample_ev][0]
            ref_cls = ref_kr["cls"]
            ctx_mask = ref_cls == 0
            # Reconstruct exact ok_dec mask (exclude other_recs appended at the end)
            other_cnt = sum(len(gap_by_ev[e2]) for e2 in EVENT_FAMILIES if e2 != sample_ev)
            ok_idx = np.where(ref_cls == 2)[0]
            if other_cnt > 0:
                ok_idx = ok_idx[:-other_cnt]
            X_joint: Dict[int, np.ndarray] = {}
            for l in range(model.n_layers):
                X_joint[l] = np.concatenate(
                    [
                        ref_kr["X"][l][ctx_mask],
                        np.concatenate([r["U"][l] for r in all_gap_recs], axis=0),
                        ref_kr["X"][l][ok_idx],
                    ],
                    axis=0,
                )
            cls_joint = np.concatenate(
                [
                    np.zeros(int(ctx_mask.sum()), dtype=np.int32),
                    np.ones(len(all_gap_recs), dtype=np.int32),
                    np.full(len(ok_idx), 2, dtype=np.int32),
                ]
            )
            n_f = min(5, len(all_gap_recs))
            n_tr_est = max(2, len(all_gap_recs) - max(1, (len(all_gap_recs) + n_f - 1) // n_f))
            r_eff = min(int(args.rank), max(1, n_tr_est - 1))
            joint_bank = fit_rekey_bank(
                all_gap_recs,
                [{"X": X_joint, "cls": cls_joint}],
                step_indices,
                rank=r_eff,
                n_folds=n_f,
                use_route_key=True,
            )
            g_on, m_on, tr_on = _line_search_bank(model, val_preps, joint_bank, zero_bias=False)
            g_off, m_off, tr_off = _line_search_bank(model, val_preps, joint_bank, zero_bias=True)
            r1_on_info = {
                "fitted": True,
                "n_gaps": len(all_gap_recs),
                "rank_used": r_eff,
                "mean_explained_val": joint_bank.meta.get("mean_explained_val"),
                "best_gamma": g_on,
                "val_metrics": {k: v for k, v in m_on.items() if k != "per_ep_event_scores"},
                "gamma_trace": tr_on,
            }
            r1_off_info = {
                "fitted": True,
                "n_gaps": len(all_gap_recs),
                "rank_used": r_eff,
                "best_gamma": g_off,
                "val_metrics": {k: v for k, v in m_off.items() if k != "per_ep_event_scores"},
                "gamma_trace": tr_off,
            }

    # R2: Multi-slot independent event-gated ReKey (NeuroCRISPR preview)
    # Use each event's best single-event gamma, plus global scale sweep alpha in {0.0, 0.5, 0.75, 1.0, 1.25}
    base_slot_gammas = {
        ev: float(single_info[ev]["best_gamma"])
        for ev in EVENT_FAMILIES
        if ev in single_banks and float(single_info[ev]["best_gamma"]) > 0.0
    }
    best_r2_alpha = 0.0
    best_r2_metrics = val_c0
    r2_trace: List[Dict[str, Any]] = []
    if base_slot_gammas:
        for alpha in (0.0, 0.5, 0.75, 1.0, 1.25):
            if alpha == 0.0:
                model.clear_all_edits()
            else:
                slots = [(single_banks[ev], g * alpha, False) for ev, g in base_slot_gammas.items()]
                model.set_slots(slots)
            m_r2 = _eval_fast_split(model, val_preps)
            r2_trace.append(
                {
                    "alpha": alpha,
                    "composite": m_r2["composite_decision_score"],
                    "silence_f1": m_r2["silence_f1"],
                    "false_speak_rate": m_r2["false_speak_rate"],
                    "backchannel_f1": m_r2["backchannel_f1"],
                    "barge_yield_acc": m_r2["barge_yield_acc"],
                    "eos_stop_acc": m_r2["eos_stop_acc"],
                }
            )
            if float(m_r2["composite_decision_score"]) > float(best_r2_metrics["composite_decision_score"]) + 1e-6:
                best_r2_alpha = alpha
                best_r2_metrics = m_r2
        model.clear_all_edits()

    r2_slot_gammas = {ev: round(g * best_r2_alpha, 4) for ev, g in base_slot_gammas.items()}
    stage2 = {
        "C0_base": {"val_metrics": {k: v for k, v in val_c0.items() if k != "per_ep_event_scores"}},
        "C1_logit_bias": {
            "bias_3": c1_bias,
            "val_metrics": {k: v for k, v in val_c1.items() if k != "per_ep_event_scores"},
        },
        "R1_joint_bias_on": r1_on_info,
        "R1_joint_bias_off": r1_off_info,
        "R2_multislot": {
            "base_slot_gammas": base_slot_gammas,
            "best_alpha": best_r2_alpha,
            "slot_gammas": r2_slot_gammas,
            "val_metrics": {k: v for k, v in best_r2_metrics.items() if k != "per_ep_event_scores"},
            "alpha_trace": r2_trace,
        },
    }

    # ======================================================================
    # Stage 3: Full Closed-Loop eval_zh_duplex on test.jsonl (DepthDecoder + LiquidCodec + Stock ASR)
    # ======================================================================
    stage3: Dict[str, Any] = {}
    if not args.skip_stage3:
        print(f"[Stage 3] Running full closed-loop eval_zh_duplex on test.jsonl ({len(test_eps)} eps)...", flush=True)
        arms_stage3: List[Tuple[str, Any]] = [
            ("C0_base", lambda: model.clear_all_edits()),
            ("C1_logit_bias", lambda: model.set_logit_bias(c1_bias)),
        ]
        # Pick better R1 (bias on vs off)
        r1_use_zb = (
            float(r1_off_info["val_metrics"]["composite_decision_score"])
            > float(r1_on_info["val_metrics"]["composite_decision_score"])
        )
        r1_best_g = float(r1_off_info["best_gamma"] if r1_use_zb else r1_on_info["best_gamma"])
        if joint_bank is not None and r1_best_g > 0.0:
            arms_stage3.append(
                ("R1_joint_rekey", lambda b=joint_bank, g=r1_best_g, zb=r1_use_zb: model.set_bank(b, g, zero_bias=zb))
            )
        elif joint_bank is not None:
            # Even when gamma*=0 on val, test gamma=0.1 diagnostically to observe true closed-loop behavior
            arms_stage3.append(
                ("R1_joint_rekey_diag_g01", lambda b=joint_bank: model.set_bank(b, 0.1, zero_bias=False))
            )
        if r2_slot_gammas and best_r2_alpha > 0.0:
            slots_final = [(single_banks[ev], g, False) for ev, g in r2_slot_gammas.items() if g > 0.0]
            arms_stage3.append(("R2_multislot_rekey", lambda s=slots_final: model.set_slots(s)))

        stage3 = _run_stage3_closed_loop(
            model,
            test_eps,
            dataset_dir=args.dataset_dir,
            model_dir=args.model_dir,
            stock_model_dir=args.stock_model_dir,
            arms_to_run=arms_stage3,
        )

    # ======================================================================
    # Verdict & Artifact Export
    # ======================================================================
    stage1_out = {
        "single_event_banks": single_info,
        "interference_matrix": interference_matrix,
        "gap_subspace_by_layer": subspace_by_layer,
    }
    verdict = _decide_go_no_go(chosen_harnesses, sep_diag, site_summary, stage1_out, stage2, stage3)

    # Strip verbose item lists from stage0 before JSON dump (keep counts & stats clean)
    def _compact_s0(s0: Dict[str, Any]) -> Dict[str, Any]:
        h_clean = {}
        for hn, ev_map in s0["harnesses"].items():
            h_clean[hn] = {
                ev: {k: v for k, v in info.items() if k != "verified_gap_items"}
                for ev, info in ev_map.items()
            }
        return {
            "student_fast_metrics": {
                k: v for k, v in s0["student_fast_metrics"].items() if k != "per_ep_event_scores"
            },
            "harnesses": h_clean,
        }

    exported_bank_dir: Optional[str] = None
    if verdict["verdict"] == "Pass A" and joint_bank is not None:
        r1_use_zb = (
            float(r1_off_info["val_metrics"]["composite_decision_score"])
            > float(r1_on_info["val_metrics"]["composite_decision_score"])
        )
        g_exp = float(r1_off_info["best_gamma"] if r1_use_zb else r1_on_info["best_gamma"])
        if g_exp > 0.0:
            bank_out = args.output_dir / "rekey_bank_v1"
            export_rekey_bank_v1(
                joint_bank,
                bank_out,
                gamma=g_exp,
                hidden_size=model.hidden_size,
                num_hidden_layers=model.n_layers,
                metadata={
                    "source": "probe_rekey_duplex.py",
                    "base_model": str(args.model_dir),
                    "layer_scope": args.layer_scope,
                    "zero_bias": r1_use_zb,
                },
            )
            exported_bank_dir = str(bank_out)

    report = {
        "format": "lfm3-duplex-rekey-probe-v1",
        "config": {
            "model_dir": str(args.model_dir),
            "dataset_dir": str(args.dataset_dir),
            "device": model.device,
            "dtype": args.dtype,
            "rank": int(args.rank),
            "layer_scope": args.layer_scope,
            "step_indices": step_indices,
            "max_episodes": int(args.max_episodes),
            "n_train": len(train_eps),
            "n_val": len(val_eps),
            "n_test": len(test_eps),
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "verdict": verdict,
        "exported_rekey_bank_v1": exported_bank_dir,
        "stage0": {
            "train": _compact_s0(stage0_train),
            "val": _compact_s0(stage0_val),
            "chosen_harnesses": chosen_harnesses,
            "mlpin_separability": sep_diag,
            "site_test": site_summary,
        },
        "stage1": stage1_out,
        "stage2": stage2,
        "stage3_closed_loop_test": stage3,
    }

    report_path = args.output_dir / "probe_report.json"
    summary_path = args.output_dir / "probe_summary.md"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(_render_summary_md(report), encoding="utf-8")

    print(f"[probe] Done in {report['elapsed_seconds']:.1f}s | verdict={verdict['verdict']}", flush=True)
    print(f"[probe] Report:  {report_path}", flush=True)
    print(f"[probe] Summary: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
