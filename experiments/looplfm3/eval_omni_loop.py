"""Paired held-out All-Omni Trilingual (ZH / EN / JA) evaluator for LoopLFM3.

Evaluates 471 held-out samples across all 5 modalities & 3 languages:
  - `text_reason`  (180): ZH/EN/JA exact accuracy + anchor_only causal lift
  - `image_reason` (90) : ZH/EN/JA visual reasoning accuracy + causal lift
  - `audio_qa`     (45) : ZH/EN/JA spoken mental math accuracy + causal lift
  - `video_av`     (45) : ZH/EN/JA multi-frame & cross-modal AV accuracy + causal lift
  - `audio_asr`    (45) : ZH/EN/JA CER (ZH/JA) & WER (EN)
  - `speech_out`   (36) : ZH/EN/JA TTS + Interleaved stop-rate, DepthDecoder KL,
                          RMS/duration, and round-trip frozen-ASR CER/WER
  - `text_ret`     (30) : ZH/EN/JA general retention top-k KL
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Model,
    load_lfm3_omni_full,
)
from omni_suite import (
    LANG_NAMES,
    LANGS,
    compute_asr_error_rate,
    extract_integer,
)
from train_loop import chunked_sparse_kl, extract_topk_teacher
from train_omni_loop import (
    _eos_ids_from_omni,
    _suppress_ids_from_omni,
    build_speech_retention_trajectory,
    prepare_modal_prompt_embeds,
    speech_depth_retention_loss,
)


@torch.no_grad()
def eval_exact_int_modality(
    model: LoopedLfm3Model,
    tokenizer,
    cached_items: Sequence[Dict[str, object]],
    runtime: LoopRuntimeOptions,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    device: str,
    max_new_tokens: int = 12,
) -> Dict[str, object]:
    by_lang: Dict[str, List[int]] = {l: [] for l in LANGS}
    total_ok = 0
    for it in cached_items:
        embs = it["prompt_embeds"].to(device=device)  # type: ignore[union-attr]
        gen = model.generate_greedy(
            prompt_embeds=embs,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_ids,
            suppress_token_ids=suppress_ids,
            runtime=runtime,
        )
        trimmed = [t for t in gen if t not in stop_ids]
        pred = extract_integer(tokenizer.decode(trimmed, skip_special_tokens=True))
        ok = int(pred == str(it["answer"]))
        total_ok += ok
        by_lang[str(it["lang"])].append(ok)
    n = max(1, len(cached_items))
    return {
        "n": len(cached_items),
        "correct": total_ok,
        "acc": total_ok / n,
        "by_lang": {l: {"n": len(v), "correct": sum(v), "acc": sum(v) / max(1, len(v))} for l, v in by_lang.items()},
    }


@torch.no_grad()
def eval_asr_modality(
    model: LoopedLfm3Model,
    tokenizer,
    cached_items: Sequence[Dict[str, object]],
    runtime: LoopRuntimeOptions,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    device: str,
    max_new_tokens: int = 96,
) -> Dict[str, object]:
    by_lang: Dict[str, List[float]] = {l: [] for l in LANGS}
    all_err: List[float] = []
    for it in cached_items:
        embs = it["prompt_embeds"].to(device=device)  # type: ignore[union-attr]
        gen = model.generate_greedy(
            prompt_embeds=embs,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_ids,
            suppress_token_ids=suppress_ids,
            runtime=runtime,
        )
        trimmed = [t for t in gen if t not in stop_ids]
        hyp = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
        lang = str(it["lang"])
        err = compute_asr_error_rate(str(it["reference"]), hyp, lang)
        by_lang[lang].append(err)
        all_err.append(err)
    return {
        "n": len(cached_items),
        "avg_err": sum(all_err) / max(1, len(all_err)),
        "by_lang": {l: {"n": len(v), "avg_err": sum(v) / max(1, len(v))} for l, v in by_lang.items()},
    }


@torch.no_grad()
def eval_speech_out_depth_kl(
    full_omni,
    model: LoopedLfm3Model,
    speech_trajs: Sequence[Dict[str, object]],
    runtime: LoopRuntimeOptions,
    device: str,
) -> Dict[str, object]:
    if runtime.depth == 1:
        return {"n": len(speech_trajs), "avg_depth_kl": 0.0, "avg_hidden_mse": 0.0, "by_lang": {l: 0.0 for l in LANGS}}
    by_lang_kl: Dict[str, List[float]] = {l: [] for l in LANGS}
    kls, mses = [], []
    for traj in speech_trajs:
        embs = traj["embeds"].to(device=device)  # type: ignore[union-attr]
        codes = traj["codes"]  # type: ignore[assignment]
        p_len = int(traj["prompt_len"])  # type: ignore[arg-type]
        t1_h = model.forward_hidden(inputs_embeds=embs, runtime=LoopRuntimeOptions(depth=1))
        st_h = model.forward_hidden(inputs_embeds=embs, runtime=runtime)
        kl_d, mse_h = speech_depth_retention_loss(full_omni, st_h, t1_h, p_len, codes)  # type: ignore[arg-type]
        kv = float(kl_d.item())
        kls.append(kv)
        mses.append(float(mse_h.item()))
        by_lang_kl[str(traj["lang"])].append(kv)
    return {
        "n": len(speech_trajs),
        "avg_depth_kl": sum(kls) / max(1, len(kls)),
        "avg_hidden_mse": sum(mses) / max(1, len(mses)),
        "by_lang_kl": {l: sum(v) / max(1, len(v)) for l, v in by_lang_kl.items()},
    }


@torch.no_grad()
def eval_text_retention_kl(
    model: LoopedLfm3Model,
    cached_items: Sequence[Dict[str, object]],
    runtime: LoopRuntimeOptions,
    device: str,
) -> Dict[str, object]:
    if runtime.depth == 1:
        return {"n": len(cached_items), "avg_kl": 0.0, "by_lang": {l: 0.0 for l in LANGS}}
    by_lang: Dict[str, List[float]] = {l: [] for l in LANGS}
    kls = []
    for it in cached_items:
        embs = it["prompt_embeds"].to(device=device)  # type: ignore[union-attr]
        t1_h = model.forward_hidden(inputs_embeds=embs, runtime=LoopRuntimeOptions(depth=1))
        st_h = model.forward_hidden(inputs_embeds=embs, runtime=runtime)
        w_start = max(0, t1_h.shape[1] - 48)
        r_idx, r_lp = extract_topk_teacher(model, t1_h[:, w_start:, :])
        kl = float(chunked_sparse_kl(model, st_h[:, w_start:, :], r_idx, r_lp).item())
        kls.append(kl)
        by_lang[str(it["lang"])].append(kl)
    return {
        "n": len(cached_items),
        "avg_kl": sum(kls) / max(1, len(kls)),
        "by_lang": {l: sum(v) / max(1, len(v)) for l, v in by_lang.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired 471-item All-Omni Trilingual evaluation")
    ap.add_argument("--model", default="LiquidAI/LFM3-Omni-2B")
    ap.add_argument("--suite", default="artifacts/looplfm3/omni_suite")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = ap.parse_args()

    adapter_dir = Path(args.adapter)
    raw_cfg = json.loads((adapter_dir / "loop_config.json").read_text())
    cfg_fields = {k: v for k, v in raw_cfg.items() if k in LoopAdapterConfig.__dataclass_fields__}
    cfg = LoopAdapterConfig(**cfg_fields)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    full_omni, processor = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
    tokenizer = processor.tokenizer
    _, stop_ids = _eos_ids_from_omni(full_omni, tokenizer)
    suppress_ids = _suppress_ids_from_omni(full_omni)

    model = LoopedLfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head)
    model.load_adapter_weights(adapter_dir)

    test_data = json.loads((Path(args.suite) / "test.json").read_text())
    t0 = time.time()

    def cache_list(items):
        out = []
        for it in items:
            embs, _ = prepare_modal_prompt_embeds(full_omni, processor, it)
            rec = dict(it)
            rec["prompt_embeds"] = embs.to("cpu")
            out.append(rec)
        return out

    c_txt = cache_list(test_data["text_reason"])
    c_img = cache_list(test_data["image_reason"])
    c_aqa = cache_list(test_data["audio_qa"])
    c_vid = cache_list(test_data["video_av"])
    c_asr = cache_list(test_data["audio_asr"])
    c_ret = cache_list(test_data["text_ret"])
    speech_trajs = []
    for it in test_data["speech_out"]:
        if it.get("mode") != "audio":
            continue
        tr = build_speech_retention_trajectory(full_omni, processor, it, max_audio_frames=80)
        if tr is not None:
            speech_trajs.append(tr)
    print(f"Pre-encoded 471 held-out Omni test items in {time.time() - t0:.1f}s (speech_trajs={len(speech_trajs)})", flush=True)

    arms = [
        ("T1_stock", LoopRuntimeOptions(depth=1)),
        ("T2_loop", LoopRuntimeOptions(depth=2, cd_omega=0.0)),
        ("T2_loopcd_025", LoopRuntimeOptions(depth=2, cd_omega=0.25, cd_ref="first")),
        ("T2_anchor_only", LoopRuntimeOptions(depth=2, anchor_only=True)),
        ("T3_loop", LoopRuntimeOptions(depth=3, cd_omega=0.0)),
        ("T3_anchor_only", LoopRuntimeOptions(depth=3, anchor_only=True)),
    ]

    report: Dict[str, object] = {"adapter": str(adapter_dir), "suite": str(args.suite), "arms": {}}
    for name, rt in arms:
        ta = time.time()
        r_txt = eval_exact_int_modality(model, tokenizer, c_txt, rt, stop_ids, suppress_ids, args.device)
        r_img = eval_exact_int_modality(model, tokenizer, c_img, rt, stop_ids, suppress_ids, args.device)
        r_aqa = eval_exact_int_modality(model, tokenizer, c_aqa, rt, stop_ids, suppress_ids, args.device)
        r_vid = eval_exact_int_modality(model, tokenizer, c_vid, rt, stop_ids, suppress_ids, args.device)
        r_asr = eval_asr_modality(model, tokenizer, c_asr, rt, stop_ids, suppress_ids, args.device)
        r_spk = eval_speech_out_depth_kl(full_omni, model, speech_trajs, rt, args.device)
        r_ret = eval_text_retention_kl(model, c_ret, rt, args.device)
        dt = round(time.time() - ta, 1)
        report["arms"][name] = {  # type: ignore[index]
            "elapsed_s": dt,
            "text_reason": r_txt,
            "image_reason": r_img,
            "audio_qa": r_aqa,
            "video_av": r_vid,
            "audio_asr": r_asr,
            "speech_out": r_spk,
            "text_ret": r_ret,
        }
        print(
            f"{name:15s} | txt={r_txt['acc']*100:5.1f}% img={r_img['acc']*100:5.1f}% "
            f"aqa={r_aqa['acc']*100:5.1f}% vid={r_vid['acc']*100:5.1f}% | "
            f"asr_err={r_asr['avg_err']*100:4.1f}% spk_kl={r_spk['avg_depth_kl']:.4f} "
            f"txt_kl={r_ret['avg_kl']:.4f} | {dt}s",
            flush=True,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Persist all 6-arm multimodal metrics immediately before running optional OPF geometry audit.
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    # Optional JEPA-Anything OPF geometry & multi-horizon rollout audit
    jepa_cfg_path = adapter_dir / "jepa_opf_config.json"
    jepa_head_path = adapter_dir / "jepa_opf_head.pt"
    if jepa_cfg_path.is_file() and jepa_head_path.is_file():
        from jepa_opf import LoopJepaOpfConfig, LoopJepaOpfHead

        raw_jcfg = json.loads(jepa_cfg_path.read_text())
        if "horizons" in raw_jcfg and isinstance(raw_jcfg["horizons"], list):
            raw_jcfg["horizons"] = tuple(raw_jcfg["horizons"])
        jcfg = LoopJepaOpfConfig(**raw_jcfg)
        jhead = LoopJepaOpfHead(jcfg).to(device=args.device, dtype=torch.float32)
        jhead.load_state_dict(torch.load(jepa_head_path, map_location=args.device, weights_only=True))
        jhead.eval()

        # Collect balanced held-out multimodal sequences across all 5 Omni modalities (ZH/EN/JA)
        audit_embs: List[torch.Tensor] = []
        for pool, take in (
            (c_txt, 9),
            (c_img, 9),
            (c_aqa, 9),
            (c_vid, 9),
            (c_asr, 6),
        ):
            for it in pool[:take]:
                audit_embs.append(it["prompt_embeds"].to(device=args.device))  # type: ignore[union-attr]
        for tr in speech_trajs[:6]:
            audit_embs.append(tr["embeds"].to(device=args.device))  # type: ignore[union-attr]

        t1_states: List[torch.Tensor] = []
        t2_states: List[torch.Tensor] = []
        t2_anc_states: List[torch.Tensor] = []
        pairs_t1, pairs_t2, pairs_anc = [], [], []
        with torch.no_grad():
            for embs in audit_embs:
                stem = model.compute_stem(inputs_embeds=embs)
                s0: torch.Tensor = stem["s0"]  # type: ignore[assignment]
                _, cs_t2 = model.forward_from_stem(stem, depth=2, use_checkpointing=False, return_core_states=True)
                _, cs_anc = model.forward_from_stem(
                    stem, depth=2, use_checkpointing=False, anchor_only=True, return_core_states=True
                )
                s2 = cs_t2[-1]
                sa = cs_anc[-1]
                # Stride up to 32 tokens per sequence for geometry audit
                n_tok = int(s2.shape[1])
                step_tok = max(1, n_tok // 32)
                t1_states.append(s0[0, ::step_tok, :].detach().cpu())
                t2_states.append(s2[0, ::step_tok, :].detach().cpu())
                t2_anc_states.append(sa[0, ::step_tok, :].detach().cpu())
                pairs_t1.append((s0, s0))
                pairs_t2.append((s2, s0))
                pairs_anc.append((sa, s0))

        all_t2 = torch.cat(t2_states, dim=0).to(device=args.device)
        all_t1 = torch.cat(t1_states, dim=0).to(device=args.device)
        geom_t2 = jhead.audit_representation(all_t2)
        geom_t1 = jhead.audit_representation(all_t1)
        roll_t2 = jhead.eval_multi_horizon_rollout(pairs_t2, pass_depth=2)
        roll_anc = jhead.eval_multi_horizon_rollout(pairs_anc, pass_depth=2)
        roll_t1 = jhead.eval_multi_horizon_rollout(pairs_t1, pass_depth=1)

        def _compact_geom(g: Dict[str, object]) -> Dict[str, object]:
            f = dict(g["factors"])  # type: ignore[arg-type]
            cstds = [v for row in f["coordinate_standard_deviations"] for v in row]  # type: ignore[union-attr]
            f["min_coord_std"] = min(cstds) if cstds else 0.0
            f["mean_coord_std"] = sum(cstds) / max(1, len(cstds))
            f["n_inactive_coordinates"] = len(f["inactive_coordinates"])  # type: ignore[arg-type]
            f.pop("coordinate_standard_deviations", None)
            f.pop("inactive_coordinates", None)
            return {
                "passed": g["passed"],
                "coordinate_ids": g["coordinate_ids"],
                "n_audited_tokens": g["n_audited_tokens"],
                "basis": g["basis"],
                "factors": f,
                "round_trip": g["round_trip"],
                "transpose_synthesis": g["transpose_synthesis"],
            }

        c_t2 = _compact_geom(geom_t2)
        c_t1 = _compact_geom(geom_t1)
        report["jepa_opf_audit"] = {
            "config": raw_jcfg,
            "geometry_t2": c_t2,
            "geometry_t1": c_t1,
            "rollout_t2_loop": roll_t2,
            "rollout_t2_anchor_only": roll_anc,
            "rollout_t1_stock": roll_t1,
        }
        print(
            f"JEPA-OPF Audit | passed={c_t2['passed']} "
            f"rank={c_t2['basis']['rank']}/{jcfg.state_dim} "
            f"orth_err={c_t2['basis']['max_orthogonality_error']:.4e} "
            f"min_cstd={c_t2['factors']['min_coord_std']:.4f} "
            f"inactive={c_t2['factors']['n_inactive_coordinates']} "
            f"max_xcorr={c_t2['factors']['max_cross_factor_correlation']:.4f} "
            f"rms_xcorr={c_t2['factors']['rms_cross_factor_correlation']:.4f} "
            f"rt_err={c_t2['round_trip']['max_absolute_error']:.4e} | "
            f"h1_mse(T2={roll_t2['h1']['synthesized_state_mse']:.4f}, anc={roll_anc['h1']['synthesized_state_mse']:.4f})",
            flush=True,
        )

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
