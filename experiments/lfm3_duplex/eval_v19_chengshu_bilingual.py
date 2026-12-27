#!/usr/bin/env python3
"""Step 3 (V19): Unified 3-Seed Stage-1b + Code-Switching Objective Evaluator (V14c vs V16 vs V18 vs V19).

Evaluates `V19-Chengshu-Bilingual` (`ckpt_v19_final/best`) under identical 3-seed sampling
(`seed = 42, 43, 44`, `audio_temperature=0.4, audio_repetition_penalty=1.2, audio_repetition_window=64`, greedy text):
  1. Standard Stage-1b suite: official `audio` 4-sent, `interleaved` TTS5, voice QA All-10 (OOD-7 + Human-3),
     `auto_mixed_start`, `0/15` gibberish, `E09` streaming ASR (0 Korean), Human-3 ASR, `7/7` pure-text QA.
  2. Pure-ZH `S01-S10` + `TTS01-05` in pure `audio` & `interleaved` (3 seeds) vs `T0 (MiniMax female-chengshu)` teacher.
  3. Locked Code-Switching `CS01-CS08` in pure `audio` & `interleaved` (3 seeds) scored with `P2_bilingual_zh` +
     bilingual spoken-equivalent normalizer (`bi_ter`, `zh_sub_cer`, `en_recall`, `txt_vs_ref bi_ter`, `EOS`, MFCC/LogMel vs `T0`).
  4. 20-clip held-out bilingual input streaming ASR (`v19_bilingual_asr_val.jsonl`).
  5. Saves seed=42 24 kHz WAVs (`T0`, `V19_audio`, `V19_interleaved`, plus `V18_interleaved` on `CS01-CS08`)
     for Step 5's 72-clip `v19_duplex_blind_eval.html` (`S01-S10` + `CS01-CS08` x 4 paths).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
from safetensors.torch import load_file as load_safetensors
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RSI_DIR = EXP_DIR / "rsi"
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(RSI_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from build_v16_arma_dataset import OFFICIAL_TTS_ZH_FEMALE
from build_v17_kokoro_deaccent_dataset import S01_TO_S10
from build_v18_kokoro_duplex_dataset import _load_jsonl
from build_v19_chengshu_bilingual_dataset import (
    ASR_P2_BILINGUAL,
    CS01_TO_CS08,
    OUTPUT_VOICE,
    _batch_asr_prompt,
    _decode_mp3_to_24k_and_16k,
    resolve_device_auto,
    score_bilingual_asr,
)
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, MODEL_DIR
from eval_v13a_midpoint import extract_pre_projector_stream_768
from eval_v16_arma import collect_arm_3seed, run_tts_one, score_arm_with_stock_asr
from eval_v17_kokoro_deaccent import (
    cosine_sim,
    extract_acoustic_profile,
    pcm24_to_16k,
    read_wav_24k_f32,
    write_wav_24k_mono,
)
from eval_v18_kokoro_duplex import apply_v18_checkpoint
from eval_zh_duplex import zh_cer
import local_hooks as LH
from magpie_client import MagpieTtsClient
import run_diag as RD
from train_v19_chengshu_bilingual import evaluate_bilingual_input_stream_asr
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_dtype

DEFAULT_STOCK_DIR = Path(os.environ.get("OMNI_STOCK_MODEL_DIR", str(MODEL_DIR)))
DEFAULT_V19_ROOT = Path(
    os.environ.get(
        "V19_OUT_ROOT",
        str(REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v19_chengshu_bilingual"),
    )
)
DEFAULT_V18_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18_kokoro_duplex"


@contextmanager
def apply_v19_checkpoint(full_omni: Any, ckpt_dir: Path, device: str, dtype: torch.dtype):
    """Apply V19 checkpoint (LM LoRA r=32 + AudioProjector + full DepthDecoder) and restore Stock cleanly on exit."""
    cfg = json.loads((ckpt_dir / "v19_config.json").read_text(encoding="utf-8"))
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
            for pname, lora in lmap.items():
                pfx = f"lm.layers.{l_idx}.{pname}"
                lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
    lora_wrapper.merge_into_base()
    lora_wrapper.eval()

    orig_ap = {k: v.detach().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
    ap_sd = load_safetensors(str(ckpt_dir / cfg["audio_projector_file"]), device="cpu")
    full_omni.model.audio_projector.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in ap_sd.items()}, strict=True)
    full_omni.model.audio_projector.eval()

    orig_dd = {k: v.detach().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_decoder_file"]), device="cpu")
    full_omni.model.depth_decoder.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in dd_sd.items()}, strict=True)
    full_omni.model.depth_decoder.eval()

    print(f"[Eval V19] Applied {cfg['stage']} step={cfg['step']} (lm_r={cfg['lm_lora_rank']}, full_dd=True)", flush=True)
    try:
        yield cfg, lora_wrapper
    finally:
        lora_wrapper.unwrap_from_base()
        full_omni.model.audio_projector.load_state_dict(orig_ap, strict=True)
        full_omni.model.depth_decoder.load_state_dict(orig_dd, strict=True)
        del lora_wrapper, orig_ap, orig_dd
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def ensure_t0_chengshu_reference_wavs(t0_dir: Path, items: List[Tuple[str, str, str]]) -> Dict[str, Path]:
    """Ensure `MiniMax female-chengshu` T0 reference 24 kHz WAVs exist for S01-S10, TTS01-05, CS01-CS08."""
    t0_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    missing = []
    for iid, txt, _ in items:
        wp = t0_dir / f"T0_{iid}.wav"
        paths[iid] = wp
        if not wp.is_file():
            missing.append((iid, txt, wp))
    if missing:
        tmp_mp3 = t0_dir / "_tmp_mp3"
        tts = MagpieTtsClient(cache_dir=tmp_mp3, max_workers=4)
        for iid, txt, wp in missing:
            mp3_p = tts.synthesize_mp3(txt, OUTPUT_VOICE, speed=1.0, pitch=0, retries=4)
            w24, _ = _decode_mp3_to_24k_and_16k(mp3_p)
            write_wav_24k_mono(w24, wp)
        if tmp_mp3.is_dir():
            shutil.rmtree(tmp_mp3, ignore_errors=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3 (V19): Unified 3-seed Stage-1b + CS01-CS08 evaluation.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_V19_ROOT / "ckpt_v19_final" / "best")
    parser.add_argument("--v18-ckpt", type=Path, default=DEFAULT_V18_ROOT / "ckpt_v18_final" / "best")
    parser.add_argument("--v18-report", type=Path, default=DEFAULT_V18_ROOT / "stage1b_eval_report.json")
    parser.add_argument("--v19-dataset-dir", type=Path, default=DEFAULT_V19_ROOT / "dataset")
    parser.add_argument("--stock-model-dir", type=Path, default=DEFAULT_STOCK_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_V19_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s42_dir = args.out_dir / "eval_seed42_wavs"
    s42_dir.mkdir(parents=True, exist_ok=True)

    dev = resolve_device_auto(args.device)
    dtype = _resolve_dtype("bf16", dev)

    all_tts_specs: List[Tuple[str, str, str]] = (
        [(sid, txt, "S10") for sid, txt in S01_TO_S10]
        + [(tid, txt, "TTS5") for tid, txt in FIXED_TTS_OOD_SENTENCES]
        + [(cid, txt, "CS8") for cid, txt in CS01_TO_CS08]
    )
    t0_paths = ensure_t0_chengshu_reference_wavs(s42_dir, all_tts_specs)
    t0_profiles = {iid: extract_acoustic_profile(read_wav_24k_f32(t0_paths[iid]), txt) for iid, txt, _ in all_tts_specs}

    ood_samples, human_samples, _ = RD.build_samples()
    all_samples = ood_samples + human_samples
    ood_ids = [s["sample_id"] for s in ood_samples]
    human_ids = [s["sample_id"] for s in human_samples]

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(args.stock_model_dir), device=dev, dtype=dtype)
    full_omni.eval()
    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    stock_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}

    enc768_map = {
        s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype)
        for s in all_samples
    }
    bi_asr_val = _load_jsonl(args.v19_dataset_dir / "v19_bilingual_asr_val.jsonl")
    bi_enc_cache = torch.load(args.v19_dataset_dir / "v19_bilingual_enc_cache.pt", map_location="cpu", weights_only=True)

    audio_raw: List[Dict[str, Any]] = []
    interleaved_raw: List[Dict[str, Any]] = []
    v18_cs8_raw: List[Dict[str, Any]] = []

    with apply_v19_checkpoint(full_omni, args.ckpt, dev, dtype):
        v19_raw = collect_arm_3seed(
            "v19_chengshu_bilingual", full_omni, processor, codec, ood_samples, human_samples, enc768_map, args.seeds, dev, dtype
        )
        bi_input_asr = evaluate_bilingual_input_stream_asr(full_omni, processor, bi_asr_val, bi_enc_cache, dev, dtype, max_items=20)
        print(f"[Step 3 V19] Bilingual input streaming ASR (20 val): {json.dumps(bi_input_asr, ensure_ascii=False)}", flush=True)

        print("\n[Step 3 V19] Generating S01-S10 + TTS01-05 + CS01-CS08 in `audio` & `interleaved` (3 seeds)...", flush=True)
        for item_id, text, group in all_tts_specs:
            for sd in args.seeds:
                ga = run_tts_one(
                    full_omni, processor, codec, system_prompt=OFFICIAL_TTS_ZH_FEMALE,
                    text=text, generation_mode="audio", seed=sd, device=dev,
                )
                pcm_a = np.asarray(ga.pop("_pcm_24k", []), dtype=np.float32)
                if sd == 42 and group in ("S10", "CS8"):
                    write_wav_24k_mono(pcm_a, s42_dir / f"V19_audio_{item_id}.wav")
                audio_raw.append({
                    "item_id": item_id, "group": group, "seed": sd, "target_text": text,
                    "num_frames": ga["num_valid_frames"], "hit_eos": ga["hit_audio_eos"], "pcm24": pcm_a,
                })

                gi = run_tts_one(
                    full_omni, processor, codec, system_prompt=TTS_INTERLEAVED_ZH_SYS,
                    text=text, generation_mode="interleaved", seed=sd, device=dev,
                )
                pcm_i = np.asarray(gi.pop("_pcm_24k", []), dtype=np.float32)
                if sd == 42 and group in ("S10", "CS8"):
                    write_wav_24k_mono(pcm_i, s42_dir / f"V19_interleaved_{item_id}.wav")
                interleaved_raw.append({
                    "item_id": item_id, "group": group, "seed": sd, "target_text": text,
                    "num_frames": gi["num_valid_frames"], "hit_eos": gi["hit_audio_eos"],
                    "generated_text": gi.get("generated_text", ""), "pcm24": pcm_i,
                })

    # Generate V18 interleaved on CS01-CS08 (seed=42) for direct 4-way blind comparison in v19_duplex_blind_eval.html!
    if args.v18_ckpt.is_dir():
        print("\n[Step 3 V19] Generating V18 interleaved baseline on CS01-CS08 (seed=42) for blind comparison...", flush=True)
        with apply_v18_checkpoint(full_omni, args.v18_ckpt, dev, dtype):
            for cid, text in CS01_TO_CS08:
                gi = run_tts_one(
                    full_omni, processor, codec, system_prompt=TTS_INTERLEAVED_ZH_SYS,
                    text=text, generation_mode="interleaved", seed=42, device=dev,
                )
                pcm_i = np.asarray(gi.pop("_pcm_24k", []), dtype=np.float32)
                write_wav_24k_mono(pcm_i, s42_dir / f"V18_interleaved_{cid}.wav")
                v18_cs8_raw.append({
                    "item_id": cid, "group": "CS8", "seed": 42, "target_text": text,
                    "num_frames": gi["num_valid_frames"], "hit_eos": gi["hit_audio_eos"],
                    "generated_text": gi.get("generated_text", ""), "pcm24": pcm_i,
                })

    # Restore exact unmodified Stock before frozen Stock ASR scoring
    full_omni.model.depth_decoder.load_state_dict({k: v.to(device=dev, dtype=dtype) for k, v in stock_dd_ref.items()}, strict=True)
    full_omni.eval()

    saved_pcms = score_arm_with_stock_asr("v19_chengshu_bilingual", v19_raw, full_omni, processor, ood_ids, human_ids, args.seeds, dev)
    torch.save(
        {
            "interleaved_weather": torch.tensor(saved_pcms.get("interleaved_weather", []), dtype=torch.float32),
            "interleaved_TTS01": torch.tensor(saved_pcms.get("interleaved_TTS01", []), dtype=torch.float32),
            "voice_qa_H01_MH_marriage": torch.tensor(saved_pcms.get("voice_qa_H01_MH_marriage", []), dtype=torch.float32),
        },
        args.out_dir / "v19_preview_pcms.pt",
    )

    def _score_list(raw_list: List[Dict[str, Any]], label: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        scored = []
        for it in raw_list:
            w24 = it.pop("pcm24")
            iid, grp, txt = it["item_id"], it["group"], it["target_text"]
            if it["num_frames"] > 0 and w24.size >= 1600:
                p16 = pcm24_to_16k(w24)
                if grp == "CS8":
                    hyp = _batch_asr_prompt(full_omni, processor, [p16], ASR_P2_BILINGUAL, dev)[0]
                    bsc = score_bilingual_asr(txt, hyp)
                    cer = bsc["bi_ter"]
                    en_rec = bsc["en_recall"]
                    zh_sub = bsc["zh_sub_cer"]
                else:
                    hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, p16, device=dev, max_new_tokens=160)
                    cer = round(float(zh_cer(txt, hyp)), 4)
                    en_rec, zh_sub = 1.0, cer
            else:
                hyp, cer, en_rec, zh_sub = "", 1.0, 0.0, 1.0
            prof = extract_acoustic_profile(w24, txt)
            tp = t0_profiles[iid]
            scored.append({
                **it, "dur_s": prof["dur_s"], "cps": prof["cps"], "asr_text": hyp,
                "align_cer": cer, "zh_sub_cer": zh_sub, "en_recall": en_rec,
                "mfcc_cos_vs_t0": cosine_sim(prof["mfcc_mean"], tp["mfcc_mean"]),
                "logmel_cos_vs_t0": cosine_sim(prof["logmel_mean"], tp["logmel_mean"]),
                "f0_mean_hz": prof["f0_mean_hz"], "f0_std_hz": prof["f0_std_hz"],
            })

        def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not sub:
                return {}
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
                "en_recall_mean": round(float(np.mean([r["en_recall"] for r in sub])), 4),
                "eos_rate": round(float(np.mean([1.0 if r["hit_eos"] else 0.0 for r in sub])), 4),
                "mfcc_cos_vs_t0_mean": round(float(np.mean([r["mfcc_cos_vs_t0"] for r in sub])), 4),
                "logmel_cos_vs_t0_mean": round(float(np.mean([r["logmel_cos_vs_t0"] for r in sub])), 4),
                "f0_mean_hz": round(float(np.mean(f0m)), 1) if f0m else 0.0,
                "f0_std_hz": round(float(np.mean(f0s)), 1) if f0s else 0.0,
            }

        summary = {
            "S10": _agg([r for r in scored if r["group"] == "S10"]),
            "TTS5": _agg([r for r in scored if r["group"] == "TTS5"]),
            "CS8": _agg([r for r in scored if r["group"] == "CS8"]),
        }
        print(f"[V19 {label}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        return scored, summary

    aud_scored, aud_sum = _score_list(audio_raw, "pure_audio")
    int_scored, int_sum = _score_list(interleaved_raw, "interleaved")
    v18_cs8_scored, v18_cs8_sum = _score_list(v18_cs8_raw, "v18_cs8_baseline") if v18_cs8_raw else ([], {})

    # Also score T0 teacher WAVs on S01-S10 & CS01-CS08 so blind reveal table has exact T0 objective numbers
    t0_scored = []
    for iid, txt, grp in all_tts_specs:
        if grp not in ("S10", "CS8"):
            continue
        w24 = read_wav_24k_f32(t0_paths[iid])
        p16 = pcm24_to_16k(w24)
        if grp == "CS8":
            hyp = _batch_asr_prompt(full_omni, processor, [p16], ASR_P2_BILINGUAL, dev)[0]
            bsc = score_bilingual_asr(txt, hyp)
            cer, en_rec = bsc["bi_ter"], bsc["en_recall"]
        else:
            hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, p16, device=dev, max_new_tokens=160)
            cer, en_rec = round(float(zh_cer(txt, hyp)), 4), 1.0
        prof = t0_profiles[iid]
        t0_scored.append({
            "item_id": iid, "group": grp, "target_text": txt, "asr_text": hyp,
            "align_cer": cer, "en_recall": en_rec, "hit_eos": True,
            "mfcc_cos_vs_t0": 1.0, "logmel_cos_vs_t0": 1.0, "f0_mean_hz": prof["f0_mean_hz"],
        })

    v18_prev = json.loads(args.v18_report.read_text(encoding="utf-8")) if args.v18_report.is_file() else {}
    v18_comp = v18_prev.get("comparison_summaries", {})

    report = {
        "meta": {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "ckpt": str(args.ckpt), "seeds": list(args.seeds), "elapsed_sec": round(time.perf_counter() - t0, 2)},
        "comparison_summaries": {
            "stock": v18_comp.get("stock"),
            "v14c_champion": v18_comp.get("v14c_champion"),
            "v16_arma2_scaled": v18_comp.get("v16_arma2_scaled"),
            "v18_kokoro_duplex": v18_comp.get("v18_kokoro_duplex"),
            "v19_chengshu_bilingual": v19_raw["summary"],
        },
        "v19_bilingual_input_asr": bi_input_asr,
        "v19_t0_acoustic_eval": {
            "v19_audio": aud_sum,
            "v19_interleaved": int_sum,
            "v18_cs8_interleaved": v18_cs8_sum.get("CS8") if v18_cs8_sum else None,
            "t0_records": t0_scored,
            "v19_audio_records": aud_scored,
            "v19_interleaved_records": int_scored,
            "v18_cs8_records": v18_cs8_scored,
        },
        "v19_chengshu_bilingual": v19_raw,
    }
    out_json = args.out_dir / "stage1b_eval_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Step 3 V19 DONE] Wrote {out_json} in {report['meta']['elapsed_sec']}s", flush=True)

    del full_omni, processor, codec
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
