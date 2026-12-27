#!/usr/bin/env python3
"""Step 3 (V18): Unified 3-Seed Stage-1b Objective Evaluator (V14c vs V16-ArmA2-Scaled vs V18-Kokoro-Duplex).

Evaluates `V18-Kokoro-Duplex` (`ckpt_v18_final/best`) under identical 3-seed sampling
(`seed = 42, 43, 44`, `audio_temperature=0.4, audio_repetition_penalty=1.2, audio_repetition_window=64`, greedy text):
  1. Official `audio` mode (`S01-S10` + `TTS01-05` x 3 seeds): CER, EOS, MFCC/LogMel cosine & F0 vs K0 (`Kokoro zf_039`)
  2. `interleaved` fixed TTS (`S01-S10` + `TTS01-05` + `weather` + `advice` x 3 seeds): CER, EOS, MFCC/LogMel/F0 vs K0
  3. `interleaved` voice QA (`E01-E10` OOD-7 + `H01-H03` Human-3 = All-10 x 3 seeds): CER, `auto_mixed_start`,
     `0/15` gibberish, `TTFA`
  4. Gatekeepers: `E09` streaming 160ms ASR (zero Korean), OOD/Human ASR, `7/7` pure-text QA
  5. Saves seed=42 24 kHz WAVs for Step 5 (`V18_audio_S01..S10`, `V18_interleaved_S01..S10`, `weather`, `H01`).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
from safetensors.torch import load_file as load_safetensors
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from build_v16_arma_dataset import OFFICIAL_TTS_ZH_FEMALE
from build_v17_kokoro_deaccent_dataset import S01_TO_S10
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, MODEL_DIR
from eval_v13a_midpoint import extract_pre_projector_stream_768
from eval_v16_arma import (
    collect_arm_3seed,
    run_tts_one,
    score_arm_with_stock_asr,
)
from eval_v17_kokoro_deaccent import (
    cosine_sim,
    ensure_k0_reference_wavs,
    extract_acoustic_profile,
    pcm24_to_16k,
    read_wav_24k_f32,
    write_wav_24k_mono,
)
from eval_zh_duplex import zh_cer
import local_hooks as LH
import run_diag as RD
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V18_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18_kokoro_duplex"
DEFAULT_V18_CKPT = DEFAULT_V18_ROOT / "ckpt_v18_final" / "best"
DEFAULT_V16_REPORT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma2_scaled" / "stage1b_eval_report.json"
DEFAULT_V17_K0_WAV_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent" / "eval_seed42_wavs"


@contextmanager
def apply_v18_checkpoint(full_omni: Any, ckpt_dir: Path, device: str, dtype: torch.dtype):
    """Apply V18 checkpoint (LM LoRA r=32 + AudioProjector + merged DepthDecoder) and restore Stock cleanly on exit."""
    cfg = json.loads((ckpt_dir / "v18_config.json").read_text(encoding="utf-8"))

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(cfg["lm_lora_rank"]),
        alpha=float(cfg["lm_lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(cfg["base_model"]),
    )
    lm_sd = load_safetensors(str(ckpt_dir / cfg["lm_adapter_file"]), device="cpu")
    with torch.no_grad():
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{proj_name}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
    lora_wrapper.merge_into_base()
    lora_wrapper.eval()

    orig_ap_sd = {k: v.detach().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
    ap_sd = load_safetensors(str(ckpt_dir / cfg["audio_projector_file"]), device="cpu")
    full_omni.model.audio_projector.load_state_dict(
        {k: v.to(device=device, dtype=dtype) for k, v in ap_sd.items()}, strict=True
    )
    full_omni.model.audio_projector.eval()

    orig_dd_sd = {k: v.detach().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_decoder_file"]), device="cpu")
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=device, dtype=dtype) for k, v in dd_sd.items()}, strict=True
    )
    full_omni.model.depth_decoder.eval()

    print(f"[Eval V18] Applied {cfg['stage']} step={cfg['step']} (lm_r={cfg['lm_lora_rank']}, full_dd=True)", flush=True)
    try:
        yield cfg, lora_wrapper
    finally:
        lora_wrapper.unwrap_from_base()
        full_omni.model.audio_projector.load_state_dict(orig_ap_sd, strict=True)
        full_omni.model.depth_decoder.load_state_dict(orig_dd_sd, strict=True)
        del lora_wrapper, orig_ap_sd, orig_dd_sd
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3 (V18): Unified 3-seed Stage-1b evaluation.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_V18_CKPT)
    parser.add_argument("--v16-report", type=Path, default=DEFAULT_V16_REPORT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_V18_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s42_dir = args.out_dir / "eval_seed42_wavs"
    s42_dir.mkdir(parents=True, exist_ok=True)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    # K0 teacher profiles for S01-S10 + TTS01-05
    k0_paths = ensure_k0_reference_wavs(DEFAULT_V17_K0_WAV_DIR)
    s10_and_tts5: List[Tuple[str, str, str]] = (
        [(sid, txt, "S10") for sid, txt in S01_TO_S10]
        + [(tid, txt, "TTS5") for tid, txt in FIXED_TTS_OOD_SENTENCES]
    )
    k0_profiles = {
        iid: extract_acoustic_profile(read_wav_24k_f32(k0_paths[iid]), txt)
        for iid, txt, _ in s10_and_tts5
    }

    ood_samples, human_samples, _ = RD.build_samples()
    all_samples = ood_samples + human_samples
    ood_ids = [s["sample_id"] for s in ood_samples]
    human_ids = [s["sample_id"] for s in human_samples]

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    stock_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}

    print("[Step 3 V18] Extracting 160ms streaming AudioEncoderStream features for 7 OOD + 3 Human...", flush=True)
    enc768_map = {
        s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype)
        for s in all_samples
    }

    s10_audio_raw: List[Dict[str, Any]] = []
    s10_interleaved_raw: List[Dict[str, Any]] = []

    with apply_v18_checkpoint(full_omni, args.ckpt, dev, dtype):
        # A. Standard V16/V14c-compatible Stage-1b 3-seed suite (7/7 Text QA, E09/Human ASR, official_audio, interleaved_tts, voice_qa All-10)
        v18_raw = collect_arm_3seed(
            "v18_kokoro_duplex", full_omni, processor, codec, ood_samples, human_samples, enc768_map, args.seeds, dev, dtype
        )

        # B. S01-S10 + TTS01-05 in pure `audio` mode AND `interleaved` mode (3 seeds) for Kokoro K0 acoustic similarity & blind40 WAVs
        print("\n[Step 3 V18] Generating S01-S10 + TTS01-05 in pure `audio` & `interleaved` (3 seeds)...", flush=True)
        for item_id, text, group in s10_and_tts5:
            for sd in args.seeds:
                # 1) Pure audio mode
                ga = run_tts_one(
                    full_omni, processor, codec,
                    system_prompt=OFFICIAL_TTS_ZH_FEMALE, text=text,
                    generation_mode="audio", seed=sd, device=dev,
                )
                pcm_a = np.asarray(ga.pop("_pcm_24k", []), dtype=np.float32)
                if sd == 42 and group == "S10":
                    write_wav_24k_mono(pcm_a, s42_dir / f"V18_audio_{item_id}.wav")
                s10_audio_raw.append({
                    "item_id": item_id, "group": group, "seed": sd, "target_text": text,
                    "num_frames": ga["num_valid_frames"], "hit_eos": ga["hit_audio_eos"], "pcm24": pcm_a,
                })

                # 2) Interleaved mode
                gi = run_tts_one(
                    full_omni, processor, codec,
                    system_prompt=TTS_INTERLEAVED_ZH_SYS, text=text,
                    generation_mode="interleaved", seed=sd, device=dev,
                )
                pcm_i = np.asarray(gi.pop("_pcm_24k", []), dtype=np.float32)
                if sd == 42 and group == "S10":
                    write_wav_24k_mono(pcm_i, s42_dir / f"V18_interleaved_{item_id}.wav")
                s10_interleaved_raw.append({
                    "item_id": item_id, "group": group, "seed": sd, "target_text": text,
                    "num_frames": gi["num_valid_frames"], "hit_eos": gi["hit_audio_eos"],
                    "generated_text": gi.get("generated_text", ""), "pcm24": pcm_i,
                })

    # Restore exact unmodified Stock before frozen Stock ASR scoring
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in stock_dd_ref.items()}, strict=True
    )
    full_omni.eval()

    saved_pcms = score_arm_with_stock_asr(
        "v18_kokoro_duplex", v18_raw, full_omni, processor, ood_ids, human_ids, args.seeds, dev
    )

    # Save seed=42 preview PCMs (`weather`, `TTS01`, `H01`)
    pcm_pack = {
        "interleaved_weather": torch.tensor(saved_pcms.get("interleaved_weather", []), dtype=torch.float32),
        "interleaved_TTS01": torch.tensor(saved_pcms.get("interleaved_TTS01", []), dtype=torch.float32),
        "voice_qa_H01_MH_marriage": torch.tensor(saved_pcms.get("voice_qa_H01_MH_marriage", []), dtype=torch.float32),
    }
    torch.save(pcm_pack, args.out_dir / "v18_preview_pcms.pt")

    # Score S01-S10 + TTS01-05 (audio & interleaved) with frozen Stock ASR + acoustic similarity vs K0
    def _score_mode(raw_list: List[Dict[str, Any]], label: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        scored_rows = []
        for it in raw_list:
            w24 = it.pop("pcm24")
            iid = it["item_id"]
            txt = it["target_text"]
            if it["num_frames"] > 0 and w24.size >= 1600:
                hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, pcm24_to_16k(w24), device=dev, max_new_tokens=160)
                cer = round(float(zh_cer(txt, hyp)), 4)
            else:
                hyp, cer = "", 1.0
            prof = extract_acoustic_profile(w24, txt)
            kp = k0_profiles[iid]
            scored_rows.append({
                **it,
                "dur_s": prof["dur_s"],
                "cps": prof["cps"],
                "asr_text": hyp,
                "align_cer": cer,
                "mfcc_cos_vs_k0": cosine_sim(prof["mfcc_mean"], kp["mfcc_mean"]),
                "logmel_cos_vs_k0": cosine_sim(prof["logmel_mean"], kp["logmel_mean"]),
                "f0_mean_hz": prof["f0_mean_hz"],
                "f0_std_hz": prof["f0_std_hz"],
            })

        def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
            cers = np.asarray([r["align_cer"] for r in sub], dtype=np.float64)
            by_i: Dict[str, List[float]] = {}
            for r in sub:
                by_i.setdefault(r["item_id"], []).append(r["align_cer"])
            f0m = [r["f0_mean_hz"] for r in sub if r["f0_mean_hz"] > 0]
            f0s = [r["f0_std_hz"] for r in sub if r["f0_std_hz"] > 0]
            return {
                "cer_mean": round(float(cers.mean()), 4),
                "cer_median": round(float(np.median(cers)), 4),
                "cer_3seed_paired_median_mean": round(float(np.mean([np.median(v) for v in by_i.values()])), 4),
                "eos_rate": round(float(np.mean([1.0 if r["hit_eos"] else 0.0 for r in sub])), 4),
                "mfcc_cos_vs_k0_mean": round(float(np.mean([r["mfcc_cos_vs_k0"] for r in sub])), 4),
                "logmel_cos_vs_k0_mean": round(float(np.mean([r["logmel_cos_vs_k0"] for r in sub])), 4),
                "f0_mean_hz": round(float(np.mean(f0m)), 1) if f0m else 0.0,
                "f0_std_hz": round(float(np.mean(f0s)), 1) if f0s else 0.0,
                "cps_mean": round(float(np.mean([r["cps"] for r in sub])), 2),
            }

        summary = {
            "S10": _agg([r for r in scored_rows if r["group"] == "S10"]),
            "TTS5": _agg([r for r in scored_rows if r["group"] == "TTS5"]),
            "ALL15": _agg(scored_rows),
        }
        print(
            f"[V18 {label}] S10 cer={summary['S10']['cer_mean']:.4f} (eos={summary['S10']['eos_rate']:.2f}) "
            f"mfcc={summary['S10']['mfcc_cos_vs_k0_mean']:.4f} logmel={summary['S10']['logmel_cos_vs_k0_mean']:.4f} "
            f"f0={summary['S10']['f0_mean_hz']}Hz | TTS5 cer={summary['TTS5']['cer_mean']:.4f}",
            flush=True,
        )
        return scored_rows, summary

    s10_audio_scored, s10_audio_sum = _score_mode(s10_audio_raw, "pure_audio")
    s10_interleaved_scored, s10_interleaved_sum = _score_mode(s10_interleaved_raw, "interleaved")

    v16_prev = json.loads(args.v16_report.read_text(encoding="utf-8")) if args.v16_report.is_file() else {}
    v16_comp = v16_prev.get("comparison_summaries", {})

    report = {
        "meta": {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ckpt": str(args.ckpt),
            "seeds": list(args.seeds),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "comparison_summaries": {
            "stock": v16_comp.get("stock"),
            "v14c_champion": v16_comp.get("v14c_champion"),
            "v16_arma2_scaled": v16_comp.get("v16_arma2_scaled_3000step"),
            "v18_kokoro_duplex": v18_raw["summary"],
        },
        "v18_k0_acoustic_eval": {
            "v18_audio": s10_audio_sum,
            "v18_interleaved": s10_interleaved_sum,
            "v18_audio_records": s10_audio_scored,
            "v18_interleaved_records": s10_interleaved_scored,
        },
        "v18_kokoro_duplex": v18_raw,
    }
    out_json = args.out_dir / "stage1b_eval_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Step 3 V18 DONE] Wrote {out_json} in {report['meta']['elapsed_sec']}s", flush=True)

    del full_omni, processor, codec
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
