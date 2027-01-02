#!/usr/bin/env python3
"""Offline Apple M5 Max MPS (bf16) Calibration & A/B Evaluation for Seam C (`VisualGroundingHarness`).

Runs against Stage 2B merged LFM3-VL-2B (`/Users/goooice/code/omni-rs/artifacts/colab_runs/round1_v20_vl/merged_stage2b_vl`)
and the P1 20-trajectory (81-step) GUI grounding dataset (`/Users/goooice/code/omni-rs/artifacts/route_b_gui/dataset/manifest.json`):

1. RoPE + GQA Decode-Only Attention Hook Numerical Parity Test vs reference `eager` attention (`< 1e-3`).
2. Prefill Latency Delta Check (hook OFF vs hook ON, proving `sdpa` stays unbroken).
3. Full 20-Trajectory (81-Step) A/B Eval at both `1024x768` and `640x480`:
   - Baseline (`attention_gate_enabled=False`, zero hook)
   - Seam C (`attention_gate_enabled=True`, decode-only GQA hook + bounded `<=1` pre-warmed crop)
4. Saves raw JSON + summary Markdown to untracked `artifacts/route_b_gui/seam_c_attention_gate_eval.{json,md}`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import visual_grounding as vg  # noqa: E402

MAIN_REPO_ROOT = Path("/Users/goooice/code/omni-rs")
DEFAULT_STAGE2B_MODEL = MAIN_REPO_ROOT / "artifacts" / "colab_runs" / "round1_v20_vl" / "merged_stage2b_vl"
DEFAULT_MANIFEST = MAIN_REPO_ROOT / "artifacts" / "route_b_gui" / "dataset" / "manifest.json"
DEFAULT_OUT_JSON = MAIN_REPO_ROOT / "artifacts" / "route_b_gui" / "seam_c_attention_gate_eval.json"
DEFAULT_OUT_MD = MAIN_REPO_ROOT / "artifacts" / "route_b_gui" / "seam_c_attention_gate_eval.md"

W_REF, H_REF = 1024, 768


def _norm_to_px_ref(pt_norm: list[float]) -> tuple[float, float]:
    return (pt_norm[0] * W_REF / 1000.0, pt_norm[1] * H_REF / 1000.0)


def _point_in_bbox(px: float, py: float, bbox: list[int]) -> bool:
    return bbox[0] <= px <= bbox[2] and bbox[1] <= py <= bbox[3]


def _dist_to_bbox_center(px: float, py: float, bbox: list[int]) -> float:
    return math.hypot(px - (bbox[0] + bbox[2]) / 2.0, py - (bbox[1] + bbox[3]) / 2.0)


def _dist_to_bbox_edge(px: float, py: float, bbox: list[int]) -> float:
    dx = max(bbox[0] - px, 0.0, px - bbox[2])
    dy = max(bbox[1] - py, 0.0, py - bbox[3])
    return math.hypot(dx, dy)


def score_step(step: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
    exp_act = step["expected_action"]
    pred_act = parsed.get("action")
    strict_json = bool(parsed.get("format_valid") and parsed.get("parse_pass") == "strict_json")
    format_valid = bool(parsed.get("format_valid"))
    action_match = pred_act == exp_act
    exact_hit = False
    point_px = None
    in_bbox = None
    hit_distractor = False
    center_err_px = None
    edge_err_px = None
    failure_reason = None

    if not format_valid:
        failure_reason = "format_invalid"
    elif not action_match:
        failure_reason = f"wrong_action:{pred_act}_vs_{exp_act}"
    elif exp_act == "click":
        pt = parsed["point_norm"]
        px, py = _norm_to_px_ref(pt)
        point_px = [round(px, 1), round(py, 1)]
        bbox = step["target_bbox_px"]
        in_bbox = _point_in_bbox(px, py, bbox)
        center_err_px = round(_dist_to_bbox_center(px, py, bbox), 1)
        edge_err_px = round(_dist_to_bbox_edge(px, py, bbox), 1)
        if step.get("distractor_bbox_px") is not None:
            hit_distractor = _point_in_bbox(px, py, step["distractor_bbox_px"])
        exact_hit = bool(in_bbox)
        if not exact_hit:
            if hit_distractor:
                failure_reason = "distractor_trap"
            elif edge_err_px <= 40.0:
                failure_reason = "coord_offset_near"
            else:
                failure_reason = "coord_offset_far"
    elif exp_act == "type":
        exp_t = (step.get("expected_text") or "").strip().lower()
        pred_t = (parsed.get("text") or "").strip().lower()
        exact_hit = (pred_t == exp_t) or (exp_t in pred_t)
        if not exact_hit:
            failure_reason = "type_text_mismatch"
    elif exp_act == "scroll":
        exp_d = (step.get("expected_direction") or "down").lower()
        exact_hit = parsed.get("direction") == exp_d
        if not exact_hit:
            failure_reason = "scroll_dir_mismatch"
    elif exp_act == "done":
        exact_hit = True

    return {
        "step_id": step["step_id"],
        "expected_action": exp_act,
        "pred_action": pred_act,
        "strict_json_valid": strict_json,
        "format_valid": format_valid,
        "action_match": action_match,
        "exact_hit": exact_hit,
        "point_norm": parsed.get("point_norm"),
        "point_px": point_px,
        "in_bbox": in_bbox,
        "center_err_px": center_err_px,
        "edge_err_px": edge_err_px,
        "hit_distractor": hit_distractor,
        "is_correction": bool(step.get("is_correction", False)),
        "failure_reason": failure_reason,
    }


def run_rope_gqa_parity_test(predictor: vg.Lfm3VlPredictor, sample_step: dict[str, Any]) -> dict[str, Any]:
    """Verifies decode-only GQA QxK hook against reference `eager` attention (`< 1e-3` max abs diff)."""
    import torch

    model = predictor._model
    proc = predictor._proc
    tok = predictor._tok
    assert model is not None and proc is not None and tok is not None

    img = Image.open(sample_step["image_path"]).convert("RGB")
    cpu_inputs, dev_inputs = predictor.prepare_inputs(
        img, sample_step["instruction"], [], (1024, 768)
    )
    in_len = int(cpu_inputs["input_ids"].shape[1])
    img_tok_id = int(getattr(model.config, "image_token_id", vg.DEFAULT_IMAGE_TOKEN_ID))
    text_cfg = model.config.text_config
    orig_attn_impl = text_cfg._attn_implementation

    # 1. Production path: SDPA + decode-only GQA hook (CPU inputs -> zero MPS .item() syncs)
    hook_sdpa = vg._DecodeGqaAttentionHook(
        model, cpu_inputs["input_ids"], cpu_inputs.get("image_grid_thw"), torch, image_token_id=img_tok_id
    )
    with torch.no_grad(), hook_sdpa:
        out_ids = model.generate(**dev_inputs, max_new_tokens=16, do_sample=False)
    sdpa_vis = hook_sdpa.finalize_raw_layer_vis()  # [L, T_dec, N_vis]
    assert sdpa_vis is not None, "hook failed to capture decode attention under sdpa"

    # 2. Exact same-pass RoPE/GQA parity: attach hook directly during reference `eager` pass
    #    (isolating RoPE + q_norm + GQA math from cross-kernel bf16 SDPA-vs-eager hidden drift)
    gen_ids = out_ids[0, in_len:]
    target_layers = hook_sdpa.target_layers
    vis_start, vis_end = hook_sdpa._vis_start, hook_sdpa._vis_end
    attn_layer_indices = [i for i, t in enumerate(text_cfg.layer_types) if t != "conv"]
    attn_ordinal = {layer_idx: attn_layer_indices.index(layer_idx) for layer_idx in target_layers}
    eager_layers: list[list[np.ndarray]] = [[] for _ in target_layers]
    hook_eager = vg._DecodeGqaAttentionHook(
        model, cpu_inputs["input_ids"], cpu_inputs.get("image_grid_thw"), torch, image_token_id=img_tok_id
    )

    try:
        text_cfg._attn_implementation = "eager"
        with torch.no_grad(), hook_eager:
            pre_out = model(**dev_inputs, use_cache=True, output_attentions=False)
            pkv = pre_out.past_key_values
            t_dec = sdpa_vis.shape[1]
            for s in range(t_dec):
                step_id = gen_ids[s : s + 1].unsqueeze(0)
                dec_out = model(
                    input_ids=step_id,
                    past_key_values=pkv,
                    use_cache=True,
                    output_attentions=True,
                )
                pkv = dec_out.past_key_values
                assert len(dec_out.attentions) == len(attn_layer_indices), (
                    f"expected {len(attn_layer_indices)} attention tensors, got {len(dec_out.attentions)}"
                )
                for li, layer_idx in enumerate(target_layers):
                    w = dec_out.attentions[attn_ordinal[layer_idx]][0, :, -1, vis_start:vis_end].float().mean(dim=0)
                    eager_layers[li].append(w.detach().cpu().numpy())
    finally:
        text_cfg._attn_implementation = orig_attn_impl

    hook_same_vis = hook_eager.finalize_raw_layer_vis()
    assert hook_same_vis is not None
    eager_vis = np.stack([np.stack(rows, axis=0) for rows in eager_layers], axis=0)  # [L, T_dec, N_vis]
    same_diff = np.abs(hook_same_vis - eager_vis)
    max_abs_diff = float(same_diff.max())
    mean_abs_diff = float(same_diff.mean())
    rt_max_abs_diff = float(np.abs(hook_same_vis.sum(axis=-1) - eager_vis.sum(axis=-1)).max())

    cross_diff = np.abs(sdpa_vis - eager_vis)
    return {
        "sample_step_id": sample_step["step_id"],
        "sdpa_impl_verified": orig_attn_impl,
        "target_layers": list(target_layers),
        "num_decode_steps": int(sdpa_vis.shape[1]),
        "num_vis_tokens": int(sdpa_vis.shape[2]),
        "generated_text": '{"action":"' + tok.decode(gen_ids, skip_special_tokens=True).strip(),
        "max_abs_diff_vis_weights": round(max_abs_diff, 6),
        "mean_abs_diff_vis_weights": round(mean_abs_diff, 7),
        "max_abs_diff_r_t": round(rt_max_abs_diff, 6),
        "cross_kernel_sdpa_vs_eager_mean_diff": round(float(cross_diff.mean()), 7),
        "cross_kernel_sdpa_vs_eager_max_diff": round(float(cross_diff.max()), 6),
        "parity_pass_lt_1e3": bool(max_abs_diff < 1e-3 and rt_max_abs_diff < 1e-3),
    }


def run_prefill_latency_delta(predictor: vg.Lfm3VlPredictor, sample_step: dict[str, Any], n_iters: int = 8) -> dict[str, Any]:
    """Measures pure prefill forward latency with hook OFF vs hook ON (proves sdpa unbroken)."""
    import torch

    model = predictor._model
    proc = predictor._proc
    assert model is not None and proc is not None
    out: dict[str, Any] = {}

    for res in ((640, 480), (1024, 768)):
        img = Image.open(sample_step["image_path"]).convert("RGB")
        cpu_inputs, dev_inputs = predictor.prepare_inputs(img, sample_step["instruction"], [], res)
        img_tok_id = int(getattr(model.config, "image_token_id", vg.DEFAULT_IMAGE_TOKEN_ID))

        # Warmup 2 iterations
        with torch.no_grad():
            for _ in range(2):
                model(**dev_inputs, use_cache=True)
        predictor._sync()

        off_ms: list[float] = []
        on_ms: list[float] = []
        with torch.no_grad():
            for _ in range(n_iters):
                predictor._sync()
                t0 = time.perf_counter()
                model(**dev_inputs, use_cache=True)
                predictor._sync()
                off_ms.append((time.perf_counter() - t0) * 1000.0)

                hook = vg._DecodeGqaAttentionHook(
                    model, cpu_inputs["input_ids"], cpu_inputs.get("image_grid_thw"), torch, image_token_id=img_tok_id
                )
                predictor._sync()
                t1 = time.perf_counter()
                with hook:
                    model(**dev_inputs, use_cache=True)
                predictor._sync()
                on_ms.append((time.perf_counter() - t1) * 1000.0)

        med_off = round(float(np.median(off_ms)), 2)
        med_on = round(float(np.median(on_ms)), 2)
        out[f"{res[0]}x{res[1]}"] = {
            "prefill_off_median_ms": med_off,
            "prefill_on_median_ms": med_on,
            "prefill_delta_ms": round(med_on - med_off, 2),
        }
    return out


def eval_arm_with_harness(
    arm_name: str,
    predictor: vg.Lfm3VlPredictor,
    manifest: dict[str, Any],
    *,
    resolution: tuple[int, int],
    policy: vg.GroundingPolicy,
    capture_attention_override: Optional[bool] = None,
) -> dict[str, Any]:
    """Runs all 20 trajectories (81 steps) through `VisualGroundingHarness.propose_step`."""
    print(f"\n========== {arm_name} (res={resolution}, gate={policy.attention_gate_enabled}) ==========", flush=True)

    traj_records: list[dict[str, Any]] = []
    for tr in manifest["trajectories"]:
        step_recs: list[dict[str, Any]] = []
        for st in tr["steps"]:
            img = Image.open(st["image_path"]).convert("RGB")
            screen = vg.ReplayScreenAdapter(frames=[img])
            # Wrap predictor if we want hook-only telemetry without gate triggering
            harness = vg.VisualGroundingHarness(predictor, screen, policy)
            state = vg.GroundingState()
            state._step_history = list(st.get("history") or [])

            # Route ALL arms (including baseline_* with attention_gate_enabled=False) through
            # `VisualGroundingHarness.propose_step` (no direct predictor bypass or private calls).
            # Only `--calibrate-only` uses `capture_attention_override=True` with gate disabled.
            if capture_attention_override is True and not policy.attention_gate_enabled:
                pred = predictor.predict_with_attention(
                    img,
                    st["instruction"],
                    state._step_history,
                    resolution,
                    capture_attention=True,
                )
                parsed = vg.parse_gui_action(pred.raw_text)
                pt = tuple(parsed["point_norm"]) if parsed.get("point_norm") else None
                tel = pred.attention
                attn_dict = {
                    "visual_ratio": tel.visual_ratio if tel else None,
                    "peak_norm": list(tel.peak_norm) if tel else None,
                    "bbox_norm": list(tel.bbox_norm) if tel else None,
                    "divergence_norm": (
                        round(math.hypot(pt[0] - tel.peak_norm[0], pt[1] - tel.peak_norm[1]), 2)
                        if (tel and pt)
                        else None
                    ),
                    "target_patch_mass": (
                        vg.compute_target_patch_mass(tel, pt, policy.patch_radius_norm) if (tel and pt) else None
                    ),
                    "gate_triggered": False,
                    "crop_regrounded": False,
                    "crop_window": None,
                    "crop_resolution": None,
                    "trigger_reason": None,
                    "hook_overhead_ms": tel.hook_overhead_ms if tel else 0.0,
                }
                infer_ms = pred.elapsed_ms
                generate_ms = pred.generate_ms if pred.generate_ms is not None else pred.elapsed_ms
                raw_out = pred.raw_text
            else:
                req = vg.StepRequest(
                    session_id=f"eval-{tr['trajectory_id']}",
                    step_index=st["step_index"],
                    goal=st["instruction"],
                )
                prop = harness.propose_step(req, state)
                parsed = prop.action if prop.action is not None else vg.parse_gui_action(prop.raw_output)
                attn_dict = prop.attention.to_trace_dict()
                infer_ms = prop.infer_ms
                generate_ms = prop.generate_ms
                raw_out = prop.raw_output

            ev = score_step(st, parsed)
            ev["latency_ms"] = infer_ms
            ev["generate_ms"] = generate_ms
            ev["raw_output"] = raw_out
            ev["instruction"] = st["instruction"]
            ev["target_key"] = st["target_key"]
            ev["attention"] = attn_dict
            step_recs.append(ev)

        all_hit = all(s["exact_hit"] for s in step_recs)
        traj_records.append(
            {
                "trajectory_id": tr["trajectory_id"],
                "lang_group": tr["lang_group"],
                "app": tr["app"],
                "title": tr["title"],
                "all_steps_hit": all_hit,
                "steps_hit": sum(1 for s in step_recs if s["exact_hit"]),
                "num_steps": len(step_recs),
                "steps": step_recs,
            }
        )
        print(
            f"  [{tr['trajectory_id']} {tr['lang_group']:11s}] "
            f"{sum(s['exact_hit'] for s in step_recs)}/{len(step_recs)} "
            f"{'PASS' if all_hit else 'FAIL'}",
            flush=True,
        )

    all_steps = [s for tr in traj_records for s in tr["steps"]]
    click_steps = [s for s in all_steps if s["expected_action"] == "click"]
    corr_steps = [s for s in all_steps if s["is_correction"]]
    center_errs = [s["center_err_px"] for s in click_steps if s["center_err_px"] is not None]
    latencies = [s["latency_ms"] for s in all_steps]
    gen_latencies = [s["generate_ms"] for s in all_steps]
    hook_ms = [
        s["attention"]["hook_overhead_ms"]
        for s in all_steps
        if s["attention"]["visual_ratio"] is not None
    ]
    triggered = [s for s in all_steps if s["attention"]["gate_triggered"]]
    regrounded = [s for s in all_steps if s["attention"]["crop_regrounded"]]
    fail_counts = Counter(s["failure_reason"] for s in all_steps if not s["exact_hit"])

    def rate(items: list[Any], fn: Any) -> float:
        return round(100.0 * sum(1 for x in items if fn(x)) / len(items), 2) if items else 0.0

    # Attention telemetry distributions over click steps
    click_rt = [
        s["attention"]["visual_ratio"]
        for s in click_steps
        if s["attention"]["visual_ratio"] is not None
    ]
    click_div = [
        s["attention"]["divergence_norm"]
        for s in click_steps
        if s["attention"]["divergence_norm"] is not None
    ]
    click_mass = [
        s["attention"]["target_patch_mass"]
        for s in click_steps
        if s["attention"]["target_patch_mass"] is not None
    ]

    def _quantiles(vals: list[float]) -> dict[str, Optional[float]]:
        if not vals:
            return {}
        arr = np.array(vals, dtype=np.float64)
        return {
            "min": round(float(arr.min()), 5),
            "p05": round(float(np.percentile(arr, 5)), 5),
            "p10": round(float(np.percentile(arr, 10)), 5),
            "median": round(float(np.median(arr)), 5),
            "p90": round(float(np.percentile(arr, 90)), 5),
            "p95": round(float(np.percentile(arr, 95)), 5),
            "max": round(float(arr.max()), 5),
        }

    failed_details = [
        {
            "step_id": s["step_id"],
            "failure_reason": s["failure_reason"],
            "point_px": s["point_px"],
            "center_err_px": s["center_err_px"],
            "attention": s["attention"],
        }
        for s in all_steps
        if not s["exact_hit"]
    ]

    summary = {
        "total_trajectories": len(traj_records),
        "total_steps": len(all_steps),
        "strict_json_valid_pct": rate(all_steps, lambda s: s["strict_json_valid"]),
        "format_valid_pct": rate(all_steps, lambda s: s["format_valid"]),
        "step_exact_hit_pct": rate(all_steps, lambda s: s["exact_hit"]),
        "step_exact_hits": sum(1 for s in all_steps if s["exact_hit"]),
        "click_count": len(click_steps),
        "click_point_in_bbox_pct": rate(click_steps, lambda s: bool(s["in_bbox"])),
        "click_point_in_bbox_hits": sum(1 for s in click_steps if bool(s["in_bbox"])),
        "click_center_err_median_px": round(float(np.median(center_errs)), 2) if center_errs else None,
        "click_center_err_mean_px": round(float(np.mean(center_errs)), 2) if center_errs else None,
        "trajectory_e2e_pct": rate(traj_records, lambda tr: tr["all_steps_hit"]),
        "trajectory_e2e_hits": sum(1 for tr in traj_records if tr["all_steps_hit"]),
        "correction_count": len(corr_steps),
        "correction_hits": sum(1 for s in corr_steps if s["exact_hit"]),
        "correction_hit_pct": rate(corr_steps, lambda s: s["exact_hit"]),
        "correction_distractor_trap_count": sum(1 for s in corr_steps if s["hit_distractor"]),
        "gate_trigger_count": len(triggered),
        "gate_trigger_rate_pct": round(100.0 * len(triggered) / len(all_steps), 2),
        "crop_regrounded_count": len(regrounded),
        "hook_overhead_median_ms": round(float(np.median(hook_ms)), 3) if hook_ms else 0.0,
        "hook_overhead_p95_ms": round(float(np.percentile(hook_ms, 95)), 3) if hook_ms else 0.0,
        "generate_latency_median_ms": round(float(np.median(gen_latencies)), 2),
        "generate_latency_p95_ms": round(float(np.percentile(gen_latencies, 95)), 2),
        "step_latency_median_ms": round(float(np.median(latencies)), 2),
        "step_latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "failure_breakdown": dict(fail_counts),
        "failed_steps": failed_details,
        "telemetry_distributions_click": {
            "visual_ratio": _quantiles(click_rt),
            "divergence_norm": _quantiles(click_div),
            "target_patch_mass": _quantiles(click_mass),
        },
    }
    print(f"  ==> {arm_name} SUMMARY: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return {
        "arm_name": arm_name,
        "resolution": list(resolution),
        "summary": summary,
        "trajectories": traj_records,
    }


def write_markdown_report(results: dict[str, Any], out_md: Path) -> None:
    p = results["parity_test"]
    prefill = results["prefill_delta"]
    arms = results["arms"]

    lines = [
        "# Seam C — Hybrid `VisualGroundingHarness` Apple M5 Max MPS Evaluation",
        "",
        f"- **Timestamp (UTC)**: `{results['timestamp_utc']}`",
        f"- **Model**: `{results['model_dir']}` (`bf16` on Apple M5 Max MPS)",
        f"- **Dataset**: `{results['manifest_path']}` (20 trajectories / 81 steps, 61 clicks, 6 verbal corrections)",
        f"- **Calibrated Policy**: `attn_ratio_min={results['policy']['attn_ratio_min']}`, "
        f"`attn_ratio_abort={results['policy']['attn_ratio_abort']}`, "
        f"`attn_divergence_max={results['policy']['attn_divergence_max']}`, "
        f"`min_target_patch_mass={results['policy']['min_target_patch_mass']}`",
        "",
        "## 1. Decode-Only GQA Attention Hook Parity & Prefill Overhead",
        "",
        f"- `config._attn_implementation`: `{p['sdpa_impl_verified']}` (untouched during prefill & decode)",
        f"- Target `full_attention` layers: `{p['target_layers']}`",
        f"- Same-pass exact RoPE/GQA parity (`hook-on-eager` vs reference `eager` visual weights): max abs diff **`{p['max_abs_diff_vis_weights']}`** (`< 1e-3`: **{p['parity_pass_lt_1e3']}**), mean abs diff `{p['mean_abs_diff_vis_weights']}`, `r_t` max abs diff **`{p['max_abs_diff_r_t']}`**",
        f"- Cross-kernel bf16 check (`sdpa` hook vs separate `eager` pass): mean abs diff `{p['cross_kernel_sdpa_vs_eager_mean_diff']}`, max abs diff `{p['cross_kernel_sdpa_vs_eager_max_diff']}`",
        f"- Prefill median latency delta (`640×480`): `{prefill['640x480']['prefill_off_median_ms']} ms` → `{prefill['640x480']['prefill_on_median_ms']} ms` (**`{prefill['640x480']['prefill_delta_ms']:+.2f} ms`**)",
        f"- Prefill median latency delta (`1024×768`): `{prefill['1024x768']['prefill_off_median_ms']} ms` → `{prefill['1024x768']['prefill_on_median_ms']} ms` (**`{prefill['1024x768']['prefill_delta_ms']:+.2f} ms`**)",
        "",
        "## 2. 20-Trajectory (81-Step) Apple M5 Max MPS A/B Table",
        "",
        "Note: `Step Latency` is honest end-to-end `infer_ms` including both `model.generate()` (`Generate med/p95`) and `hook.build_telemetry()` (`Hook med/p95`).",
        "",
        "| Arm | Strict JSON | 20-Traj E2E | Click BBox | Median / Mean px Err | Correction (Traps) | Trigger Rate | Hook med / p95 (ms) | Generate med / p95 (ms) | Total Step med / p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("baseline_1024x768", "seam_c_1024x768", "baseline_640x480", "seam_c_640x480"):
        if key not in arms:
            continue
        s = arms[key]["summary"]
        lines.append(
            f"| `{key}` | {s['strict_json_valid_pct']:.2f}% | "
            f"**{s['trajectory_e2e_pct']:.1f}%** ({s['trajectory_e2e_hits']}/20) | "
            f"{s['click_point_in_bbox_pct']:.2f}% ({s['click_point_in_bbox_hits']}/{s['click_count']}) | "
            f"{s['click_center_err_median_px']} / {s['click_center_err_mean_px']} px | "
            f"{s['correction_hits']}/{s['correction_count']} ({s['correction_distractor_trap_count']}) | "
            f"{s['gate_trigger_rate_pct']:.2f}% ({s['gate_trigger_count']}/81) | "
            f"{s['hook_overhead_median_ms']:.3f} / {s['hook_overhead_p95_ms']:.3f} ms | "
            f"{s['generate_latency_median_ms']:.2f} / {s['generate_latency_p95_ms']:.2f} ms | "
            f"{s['step_latency_median_ms']:.2f} / {s['step_latency_p95_ms']:.2f} ms |"
        )
    lines.append("")
    lines.append("## 3. Calibrated Real-Hardware Telemetry Distributions (Click Steps)")
    lines.append("")
    for key in ("seam_c_1024x768", "seam_c_640x480"):
        if key not in arms:
            continue
        dist = arms[key]["summary"]["telemetry_distributions_click"]
        lines.append(f"### `{key}`")
        lines.append(f"- `visual_ratio` ($r_t$): `{dist['visual_ratio']}`")
        lines.append(f"- `divergence_norm`: `{dist['divergence_norm']}`")
        lines.append(f"- `target_patch_mass`: `{dist['target_patch_mass']}`")
        lines.append(f"- Residual failures: `{arms[key]['summary']['failed_steps']}`")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Seam C Apple M5 Max MPS parity + 20-trajectory A/B eval.")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_STAGE2B_MODEL)
    ap.add_argument("--omni-dir", type=Path, default=Path(vg.DEFAULT_OMNI_MODEL_DIR))
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Run parity + prefill delta + hook-only 81-step telemetry distribution sweep to calibrate thresholds.",
    )
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    predictor = vg.Lfm3VlPredictor(str(args.model_dir), str(args.omni_dir), device="mps")
    warm = predictor.ensure_loaded()
    print(f"Warmup complete: {warm}", flush=True)

    sample_step = manifest["trajectories"][0]["steps"][2]  # zh_01_s3 click
    parity = run_rope_gqa_parity_test(predictor, sample_step)
    print(f"\n[PARITY TEST] {json.dumps(parity, ensure_ascii=False)}", flush=True)
    if not parity["parity_pass_lt_1e3"]:
        raise RuntimeError(f"Attention hook parity FAILED (> 1e-3): {parity}")

    prefill_delta = run_prefill_latency_delta(predictor, sample_step)
    print(f"\n[PREFILL DELTA] {json.dumps(prefill_delta, ensure_ascii=False)}", flush=True)

    arms: dict[str, Any] = {}
    if args.calibrate_only:
        for res in ((1024, 768), (640, 480)):
            tag = f"calibrate_{res[0]}x{res[1]}"
            pol = vg.GroundingPolicy(
                default_res=res,
                escalation_res=res,
                crop_res=res,
                attention_gate_enabled=False,
                preview_dir=None,
            )
            arms[tag] = eval_arm_with_harness(
                tag, predictor, manifest, resolution=res, policy=pol, capture_attention_override=True
            )
        print("\nCalibration sweep complete.", flush=True)
        return 0

    default_pol = vg.GroundingPolicy()
    for res in ((1024, 768), (640, 480)):
        base_pol = vg.GroundingPolicy(
            default_res=res,
            escalation_res=res,
            crop_res=res,
            attention_gate_enabled=False,
            preview_dir=None,
        )
        seam_pol = vg.GroundingPolicy(
            default_res=res,
            escalation_res=res,
            crop_res=res,
            attention_gate_enabled=True,
            attn_ratio_min=default_pol.attn_ratio_min,
            attn_ratio_abort=default_pol.attn_ratio_abort,
            attn_divergence_max=default_pol.attn_divergence_max,
            min_target_patch_mass=default_pol.min_target_patch_mass,
            patch_radius_norm=default_pol.patch_radius_norm,
            crop_span_norm=default_pol.crop_span_norm,
            max_crop_retries=default_pol.max_crop_retries,
            preview_dir=None,
        )
        arms[f"baseline_{res[0]}x{res[1]}"] = eval_arm_with_harness(
            f"baseline_{res[0]}x{res[1]}",
            predictor,
            manifest,
            resolution=res,
            policy=base_pol,
        )
        arms[f"seam_c_{res[0]}x{res[1]}"] = eval_arm_with_harness(
            f"seam_c_{res[0]}x{res[1]}",
            predictor,
            manifest,
            resolution=res,
            policy=seam_pol,
        )

    results = {
        "schema_version": "seam-c-attention-gate-eval-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(args.model_dir),
        "manifest_path": str(args.manifest),
        "warmup": {
            "load_ms": warm.load_ms,
            "warmup_ms": warm.warmup_ms,
            "attention_layers": list(warm.attention_layers),
        },
        "policy": {
            "attn_ratio_min": default_pol.attn_ratio_min,
            "attn_ratio_abort": default_pol.attn_ratio_abort,
            "attn_divergence_max": default_pol.attn_divergence_max,
            "min_target_patch_mass": default_pol.min_target_patch_mass,
            "patch_radius_norm": default_pol.patch_radius_norm,
            "crop_span_norm": default_pol.crop_span_norm,
            "max_crop_retries": default_pol.max_crop_retries,
        },
        "parity_test": parity,
        "prefill_delta": prefill_delta,
        "arms": arms,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(results, args.out_md)
    print(f"\nSaved JSON to {args.out_json} and Markdown to {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
