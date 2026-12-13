"""End-to-end held-out Speech (TTS + ASR) & Local GSM8K evaluator for U-LFM3-Omni (`u-lfm3-v1`).

Evaluates paired arms (`T1_stock`, `U_R1`, `U_R2`, optional `U_R2_ablate`) across:
  1. Trilingual TTS synthesis (`DepthDecoder` + `LiquidCodec` 24 kHz):
     - Teacher-forced 12-codebook `DepthDecoder` KL & L23 hidden MSE vs `T1_stock`.
     - Autoregressive speech generation (`audio_decode_depth=1` for `U_*` per ADR-0015):
       EOS stop-rate, frame duration ratio, waveform RMS, and round-trip frozen-stock ASR CER/WER.
  2. Local held-out real human ASR (`fleurs_test` WAVs, offline-capable):
     - Measures paired transcript agreement vs `T1_stock` (plus corpus WER/CER when TSV transcripts exist).
  3. Local held-out GSM8K (`gsm8k_test_30.json`, offline-capable):
     - Exact numeric accuracy + paired win/loss counts + causal `U_R2` vs `U_R1` & `U_R2_ablate` lift.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly
import torch

from eval_official_benchmarks import asr_units_and_edits, audio_to_16k_mono, paired_delta_stats
from gate2_gsm8k import extract_gsm8k_pred
from loop_lfm3 import load_lfm3_omni_full
from omni_suite import SPEECH_OUT_TEST_TEXTS
from train_omni_loop import (
    _eos_ids_from_omni,
    _suppress_ids_from_omni,
    build_speech_retention_trajectory,
    speech_depth_retention_loss,
)
from train_omni_loop_v2 import encode_conv_embeds
from u_lfm3 import ULfm3Model, UMoltConfig, UMoltRuntimeOptions


LANG_TTS_SYS = {
    "zh": "Perform TTS in Chinese using a female voice.",
    "en": "Perform TTS in American English using a female voice.",
    "ja": "Perform TTS in Japanese using a female voice.",
}
LANG_ASR_SYS = {
    "zh": "Perform ASR in Chinese.",
    "en": "Perform ASR in English.",
    "ja": "Perform ASR in Japanese.",
}


@torch.no_grad()
def generate_u_tts(
    full_omni,
    processor,
    model: ULfm3Model,
    prompt_embeds: torch.Tensor,
    runtime: UMoltRuntimeOptions,
    *,
    device: str,
    dtype: torch.dtype,
    max_frames: int = 120,
    rep_penalty: float = 1.15,
    seed: int = 0,
) -> Dict[str, Any]:
    """Autoregressive TTS generation through `ULfm3Model` + frozen `DepthDecoder` + `LiquidCodec`."""
    omni = full_omni.model
    audio_start_id = int(full_omni.config.audio_start_token_id)
    audio_eos_code = int(full_omni.config.audio_eos_code)
    num_codebooks = int(full_omni.config.num_codebooks)

    start_emb = omni.get_input_embeddings()(torch.tensor([[audio_start_id]], dtype=torch.long, device=device)).to(dtype)
    init_embs = torch.cat([prompt_embeds.to(device=device, dtype=dtype), start_emb], dim=1)
    cache = model.make_cache(max_depth=model._required_cache_depth(runtime))
    h = model.forward_hidden(inputs_embeds=init_embs, cache=cache, runtime=runtime, step_kind="prefill")[:, -1, :][0]

    torch.manual_seed(seed)
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    frames: List[torch.Tensor] = []
    hit_eos = False
    for _ in range(max_frames):
        hist = torch.stack(frames[-64:]) if frames else None
        frame = full_omni.sample_audio_frame(
            h,
            temperature=0.0,
            top_k=None,
            repetition_penalty=rep_penalty,
            history=hist,
        )
        if bool((frame == audio_eos_code).any().item()):
            hit_eos = True
            break
        frames.append(frame)
        f_emb = omni.get_audio_out_embeds(frame.unsqueeze(0)).unsqueeze(0).to(device=device, dtype=dtype)
        h = model.forward_hidden(inputs_embeds=f_emb, cache=cache, runtime=runtime, step_kind="audio_decode")[:, -1, :][0]

    if not frames:
        wav_24k = np.zeros(2400, dtype=np.float32)
        wav_16k = np.zeros(1600, dtype=np.float32)
        n_frames = 0
    else:
        codes_speech = torch.stack(frames, dim=0)
        dec = processor.audio_tokenizer.decode(codes_speech.transpose(0, 1).unsqueeze(0)).audio_values
        wav_24k = dec.reshape(-1).detach().float().cpu().numpy()
        wav_16k = resample_poly(wav_24k, 2, 3).astype(np.float32)
        n_frames = int(codes_speech.shape[0])

    rms = float(np.sqrt(np.mean(wav_24k.astype(np.float64) ** 2) + 1e-12))
    return {
        "n_frames": n_frames,
        "hit_eos": hit_eos,
        "duration_sec": round(float(len(wav_24k)) / 24000.0, 2),
        "rms": round(rms, 4),
        "wav_16k": wav_16k,
    }


@torch.no_grad()
def frozen_stock_asr(
    full_omni,
    processor,
    model: ULfm3Model,
    wav_16k: np.ndarray,
    lang: str,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    max_new_tokens: int = 96,
) -> str:
    """Transcribe audio using exact frozen stock `LFM3-Omni-2B` (`alpha=0, R=1, no LoRA`)."""
    rt_stock = UMoltRuntimeOptions(
        prefill_depth=1, text_decode_depth=1, cross_alpha=0.0, use_tail_skip=False, use_decoder_lora=False
    )
    conv = [{"role": "system", "content": LANG_ASR_SYS[lang]}, {"role": "user", "content": [{"type": "audio", "audio": wav_16k}]}]
    embs, _ = encode_conv_embeds(full_omni, processor, conv)
    gen = model.generate_greedy(
        prompt_embeds=embs,
        max_new_tokens=max_new_tokens,
        stop_token_ids=stop_ids,
        suppress_token_ids=suppress_ids,
        runtime=rt_stock,
    )
    return processor.tokenizer.decode([t for t in gen if t not in stop_ids], skip_special_tokens=True).strip()


@torch.no_grad()
def evaluate_tts_suite(
    full_omni,
    processor,
    model: ULfm3Model,
    arms: Sequence[Tuple[str, UMoltRuntimeOptions]],
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    device: str,
    dtype: torch.dtype,
    n_per_lang: int = 3,
    max_frames: int = 120,
) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    for lang in ("zh", "en", "ja"):
        for idx, text in enumerate(SPEECH_OUT_TEST_TEXTS[lang][:n_per_lang]):
            conv = [{"role": "system", "content": LANG_TTS_SYS[lang]}, {"role": "user", "content": text}]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            traj = build_speech_retention_trajectory(
                full_omni,
                processor,
                {"modality": "speech_out", "lang": lang, "mode": "audio", "system": LANG_TTS_SYS[lang], "prompt": text},
                max_audio_frames=max_frames,
            )
            items.append({"id": f"tts_{lang}_{idx}", "lang": lang, "text": text, "prompt_embeds": embs, "traj": traj})

    arm_reports: Dict[str, Any] = {}
    for arm_name, rt in arms:
        t0 = time.time()
        kl_list: List[float] = []
        mse_list: List[float] = []
        stop_hits = 0
        durations: List[float] = []
        rms_vals: List[float] = []
        edits_by_lang = {"zh": [0, 0], "en": [0, 0], "ja": [0, 0]}
        samples: List[Dict[str, Any]] = []

        for idx, it in enumerate(items):
            if it["traj"] is not None:
                fe = it["traj"]["embeds"].to(device=device)
                p_len = int(it["traj"]["prompt_len"])
                codes = it["traj"]["codes"]
                _, t1_h = model.forward_stock_teacher(inputs_embeds=fe)
                arm_h = model.forward_hidden(
                    inputs_embeds=fe,
                    runtime=UMoltRuntimeOptions(
                        prefill_depth=rt.prefill_depth,
                        cross_alpha=rt.cross_alpha,
                        use_tail_skip=False,
                        ablate_memory=rt.ablate_memory,
                        use_decoder_lora=rt.use_decoder_lora,
                    ),
                )
                kl_d, mse_d = speech_depth_retention_loss(full_omni, arm_h, t1_h, p_len, codes)
                kl_list.append(float(kl_d.item()))
                mse_list.append(float(mse_d.item()))

            synth = generate_u_tts(
                full_omni,
                processor,
                model,
                it["prompt_embeds"],
                rt,
                device=device,
                dtype=dtype,
                max_frames=max_frames,
                seed=100 + idx,
            )
            stop_hits += int(synth["hit_eos"])
            durations.append(synth["duration_sec"])
            rms_vals.append(synth["rms"])
            asr_hyp = frozen_stock_asr(
                full_omni, processor, model, synth["wav_16k"], it["lang"], stop_ids, suppress_ids
            )
            ed, rl = asr_units_and_edits(it["text"], asr_hyp, it["lang"])
            edits_by_lang[it["lang"]][0] += ed
            edits_by_lang[it["lang"]][1] += rl
            samples.append(
                {
                    "id": it["id"],
                    "ref": it["text"],
                    "roundtrip_asr": asr_hyp,
                    "err_pct": round(100.0 * ed / max(1, rl), 2),
                    "hit_eos": synth["hit_eos"],
                    "dur_s": synth["duration_sec"],
                    "rms": synth["rms"],
                }
            )

        by_lang_err = {
            l: round(100.0 * v[0] / max(1, v[1]), 2) for l, v in edits_by_lang.items() if v[1] > 0
        }
        macro_err = round(sum(by_lang_err.values()) / max(1, len(by_lang_err)), 2)
        arm_reports[arm_name] = {
            "n": len(items),
            "depth_kl_mean": round(sum(kl_list) / max(1, len(kl_list)), 4) if kl_list else None,
            "hidden_mse_mean": round(sum(mse_list) / max(1, len(mse_list)), 4) if mse_list else None,
            "stop_rate_pct": round(100.0 * stop_hits / max(1, len(items)), 1),
            "mean_duration_s": round(sum(durations) / max(1, len(durations)), 2),
            "mean_rms": round(sum(rms_vals) / max(1, len(rms_vals)), 4),
            "roundtrip_asr_err_pct": macro_err,
            "roundtrip_asr_by_lang": by_lang_err,
            "elapsed_s": round(time.time() - t0, 1),
            "samples": samples[:6],
        }
        print(
            f"  [tts_heldout] {arm_name:12s} | DepthKL={arm_reports[arm_name]['depth_kl_mean']} "
            f"Stop={arm_reports[arm_name]['stop_rate_pct']}% RoundTripERR={macro_err:.2f}% "
            f"by_lang={by_lang_err} ({arm_reports[arm_name]['elapsed_s']}s)",
            flush=True,
        )
    return arm_reports


@torch.no_grad()
def evaluate_local_fleurs_asr(
    full_omni,
    processor,
    model: ULfm3Model,
    fleurs_test_dir: Path,
    arms: Sequence[Tuple[str, UMoltRuntimeOptions]],
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    n_per_lang: int = 8,
) -> Dict[str, Any]:
    """Compare held-out local real-speech ASR hypotheses against `T1_stock` (zero network)."""
    specs = (("en_us", "en"), ("cmn_hans_cn", "zh"), ("ja_jp", "ja"))
    items: List[Dict[str, Any]] = []
    for fcode, lang in specs:
        sub = fleurs_test_dir / fcode
        if not sub.is_dir():
            continue
        for wp in sorted(sub.glob("*.wav"))[:n_per_lang]:
            wav = audio_to_16k_mono(wp)
            conv = [{"role": "system", "content": LANG_ASR_SYS[lang]}, {"role": "user", "content": [{"type": "audio", "audio": wav}]}]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            items.append({"id": f"{fcode}_{wp.stem}", "lang": lang, "prompt_embeds": embs})

    if not items:
        return {"n": 0, "arms": {}}

    hyps_by_arm: Dict[str, List[str]] = {}
    timings: Dict[str, float] = {}
    for arm_name, rt in arms:
        t0 = time.time()
        hyps = []
        for it in items:
            gen = model.generate_greedy(
                prompt_embeds=it["prompt_embeds"],
                max_new_tokens=96,
                stop_token_ids=stop_ids,
                suppress_token_ids=suppress_ids,
                runtime=rt,
            )
            hyps.append(processor.tokenizer.decode([t for t in gen if t not in stop_ids], skip_special_tokens=True).strip())
        hyps_by_arm[arm_name] = hyps
        timings[arm_name] = round(time.time() - t0, 1)

    stock_hyps = hyps_by_arm.get("T1_stock")
    arm_reports: Dict[str, Any] = {}
    for arm_name, hyps in hyps_by_arm.items():
        if stock_hyps is None:
            arm_reports[arm_name] = {"n": len(items), "elapsed_s": timings[arm_name]}
            continue
        by_lang = {"zh": [0, 0], "en": [0, 0], "ja": [0, 0]}
        exact = 0
        for it, ref_h, cand_h in zip(items, stock_hyps, hyps):
            ed, rl = asr_units_and_edits(ref_h, cand_h, it["lang"])
            by_lang[it["lang"]][0] += ed
            by_lang[it["lang"]][1] += rl
            exact += int(ed == 0)
        drift_by_lang = {l: round(100.0 * v[0] / max(1, v[1]), 2) for l, v in by_lang.items() if v[1] > 0}
        macro_drift = round(sum(drift_by_lang.values()) / max(1, len(drift_by_lang)), 2)
        arm_reports[arm_name] = {
            "n": len(items),
            "drift_vs_stock_pct": macro_drift,
            "drift_by_lang_pct": drift_by_lang,
            "exact_match_vs_stock_pct": round(100.0 * exact / max(1, len(items)), 1),
            "elapsed_s": timings[arm_name],
        }
        print(
            f"  [asr_fleurs ] {arm_name:12s} | DriftVsStock={macro_drift:5.2f}% "
            f"Exact={arm_reports[arm_name]['exact_match_vs_stock_pct']}% by_lang={drift_by_lang} ({timings[arm_name]}s)",
            flush=True,
        )
    return {"n": len(items), "arms": arm_reports}


@torch.no_grad()
def evaluate_local_gsm8k(
    full_omni,
    processor,
    model: ULfm3Model,
    gsm8k_json: Path,
    arms: Sequence[Tuple[str, UMoltRuntimeOptions]],
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    *,
    limit: int = 30,
) -> Dict[str, Any]:
    rows = json.loads(gsm8k_json.read_text(encoding="utf-8"))[:limit]
    items = []
    for i, r in enumerate(rows):
        conv = [
            {"role": "system", "content": "Respond with text."},
            {
                "role": "user",
                "content": f"{str(r['question']).strip()}\n\nSolve step by step and end your final answer with `#### <number>`.",
            },
        ]
        embs, _ = encode_conv_embeds(full_omni, processor, conv)
        items.append({"id": f"gsm8k_{i}", "gold": str(r["gold"]).strip(), "prompt_embeds": embs})

    per_arm_ok: Dict[str, List[int]] = {}
    arm_reports: Dict[str, Any] = {}
    for arm_name, rt in arms:
        t0 = time.time()
        oks: List[int] = []
        tot_toks = 0
        for it in items:
            gen = model.generate_greedy(
                prompt_embeds=it["prompt_embeds"],
                max_new_tokens=280,
                stop_token_ids=stop_ids,
                suppress_token_ids=suppress_ids,
                runtime=rt,
            )
            trimmed = [t for t in gen if t not in stop_ids]
            tot_toks += len(trimmed)
            raw = processor.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
            pred = extract_gsm8k_pred(raw)
            oks.append(int(pred == it["gold"]))
        per_arm_ok[arm_name] = oks
        acc = round(100.0 * sum(oks) / max(1, len(oks)), 2)
        arm_reports[arm_name] = {
            "n": len(items),
            "correct": sum(oks),
            "acc_pct": acc,
            "avg_gen_tokens": round(tot_toks / max(1, len(items)), 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"  [gsm8k_local] {arm_name:12s} | Acc={acc:5.2f}% ({sum(oks)}/{len(items)}) "
            f"tok={arm_reports[arm_name]['avg_gen_tokens']} ({arm_reports[arm_name]['elapsed_s']}s)",
            flush=True,
        )

    paired: Dict[str, Any] = {}
    if "T1_stock" in per_arm_ok:
        for arm_name, oks in per_arm_ok.items():
            if arm_name != "T1_stock":
                paired[f"{arm_name}_vs_T1_stock"] = paired_delta_stats(per_arm_ok["T1_stock"], oks)
    if "U_R1" in per_arm_ok and "U_R2" in per_arm_ok:
        paired["U_R2_vs_U_R1"] = paired_delta_stats(per_arm_ok["U_R1"], per_arm_ok["U_R2"])
    if "U_R2_ablate" in per_arm_ok and "U_R2" in per_arm_ok:
        paired["U_R2_vs_U_R2_ablate"] = paired_delta_stats(per_arm_ok["U_R2_ablate"], per_arm_ok["U_R2"])
    return {"n": len(items), "arms": arm_reports, "paired": paired}


def main() -> None:
    ap = argparse.ArgumentParser(description="Held-out Speech (TTS+ASR) & Local GSM8K evaluator for U-LFM3-Omni")
    ap.add_argument("--model", default="LiquidAI/LFM3-Omni-2B")
    ap.add_argument("--adapter", required=True, help="Directory containing umolt_config.json")
    ap.add_argument("--output", required=True, help="Output JSON report path")
    ap.add_argument(
        "--tts-per-lang",
        type=int,
        default=0,
        help="Deprecated (default 0 / disabled): old 3-lang round-trip self-ASR TTS probe",
    )
    ap.add_argument("--fleurs-test-dir", default=None, help="Optional local fleurs_test dir (en_us/cmn_hans_cn/ja_jp)")
    ap.add_argument("--fleurs-per-lang", type=int, default=6)
    ap.add_argument("--gsm8k-test-json", default=None, help="Optional local gsm8k_test_30.json")
    ap.add_argument("--gsm8k-limit", type=int, default=30)
    ap.add_argument("--u-decode-depth", type=int, default=1)
    ap.add_argument("--arms", default="T1_stock,U_R1,U_R2")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    )
    args = ap.parse_args()

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    adapter_dir = Path(args.adapter)
    raw_cfg = json.loads((adapter_dir / "umolt_config.json").read_text())
    cfg = UMoltConfig.from_dict(raw_cfg)
    full_omni, processor = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
    _, stop_ids = _eos_ids_from_omni(full_omni, processor.tokenizer)
    suppress_ids = _suppress_ids_from_omni(full_omni)

    model = ULfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head).eval()
    model.load_adapter_weights(adapter_dir)

    alpha = cfg.cross_alpha
    dec_d = max(1, int(args.u_decode_depth))
    all_arms = {
        "T1_stock": UMoltRuntimeOptions(
            prefill_depth=1,
            text_decode_depth=1,
            audio_decode_depth=1,
            cross_alpha=0.0,
            use_tail_skip=False,
            use_decoder_lora=False,
            decode_schedule="fixed",
        ),
        "U_R1": UMoltRuntimeOptions(
            prefill_depth=1,
            text_decode_depth=1,
            audio_decode_depth=1,
            cross_alpha=alpha,
            use_tail_skip=True,
            decode_schedule="fixed",
        ),
        "U_Hyb1": UMoltRuntimeOptions(
            prefill_depth=1,
            text_decode_depth=1,
            audio_decode_depth=1,
            cross_alpha=alpha,
            use_tail_skip=True,
            decode_schedule="mol_hybrid_1",
        ),
        "U_Hyb2": UMoltRuntimeOptions(
            prefill_depth=2,
            text_decode_depth=1,
            audio_decode_depth=1,
            cross_alpha=alpha,
            use_tail_skip=True,
            decode_schedule="mol_hybrid_2",
        ),
        "U_Fixed2": UMoltRuntimeOptions(
            prefill_depth=2,
            text_decode_depth=2,
            audio_decode_depth=1,
            cross_alpha=alpha,
            use_tail_skip=True,
            decode_schedule="fixed",
        ),
        "U_MoL": UMoltRuntimeOptions(
            prefill_depth=1,
            text_decode_depth=1,
            audio_decode_depth=1,
            cross_alpha=alpha,
            use_tail_skip=True,
            decode_schedule="mol",
        ),
        "U_R2": UMoltRuntimeOptions(
            prefill_depth=2, text_decode_depth=dec_d, audio_decode_depth=1, cross_alpha=alpha, use_tail_skip=True
        ),
        "U_R2_ablate": UMoltRuntimeOptions(
            prefill_depth=2,
            text_decode_depth=dec_d,
            audio_decode_depth=1,
            cross_alpha=alpha,
            use_tail_skip=True,
            ablate_memory=True,
            decode_schedule="fixed",
        ),
    }
    wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
    arms = [(name, all_arms[name]) for name in wanted]

    report: Dict[str, Any] = {
        "model": args.model,
        "adapter": str(adapter_dir),
        "cross_alpha": alpha,
        "decoder_mode": cfg.decoder_mode,
        "arms": wanted,
    }
    if args.tts_per_lang > 0:
        report["tts_heldout"] = evaluate_tts_suite(
            full_omni,
            processor,
            model,
            arms,
            stop_ids,
            suppress_ids,
            device=args.device,
            dtype=dtype,
            n_per_lang=args.tts_per_lang,
        )
    if args.fleurs_test_dir and Path(args.fleurs_test_dir).is_dir():
        report["asr_fleurs_local"] = evaluate_local_fleurs_asr(
            full_omni,
            processor,
            model,
            Path(args.fleurs_test_dir),
            arms,
            stop_ids,
            suppress_ids,
            n_per_lang=args.fleurs_per_lang,
        )
    if args.gsm8k_test_json and Path(args.gsm8k_test_json).is_file():
        report["gsm8k_local"] = evaluate_local_gsm8k(
            full_omni,
            processor,
            model,
            Path(args.gsm8k_test_json),
            arms,
            stop_ids,
            suppress_ids,
            limit=args.gsm8k_limit,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"[u-lfm3-eval] Saved report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
