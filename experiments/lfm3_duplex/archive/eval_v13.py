#!/usr/bin/env python3
"""Unified 4-Way Evaluator for V13: `V11-B4b` vs `V12-B` vs `V13a` vs `V13b`.

Evaluates all 4 checkpoints identically on:
  1. Exact wall-clock MPS TTFA (`ttfa_mixed_start_ms`, `ttfa_first_audio_ms`, `pre_mixed_tokens`)
  2. Locked 7 OOD (`E01-E10`) + 3 real human (`H01-H03`) continuous 160 ms Chinese speech QA
     (verbatim replies printed for manual semantic audit + Stock ASR back-transcriptions +
     `speech_vs_text_align_cer` + `auto_mixed_start` + gibberish/0-frame health)
  3. 5 fixed OOD Chinese TTS (`TTS01-TTS05`) Mode A & Mode B `align_cer` (for voice models)
  4. Gatekeepers: Pure-Text QA (`/7`), 160 ms streaming ASR (`E09`, non-`E09`, `H01-H03`)
  5. OPF orthogonality & effective rank audit from `V13a` and `V13b`
  6. 1:1 static merge & Rust zero-change compatibility verification (`142` LM + `6` AudioProjector +
     `64` DepthDecoder, `0` OPF runtime params) against stock `model.safetensors`
  7. 8 mobile-playable 48 kHz stereo AAC `.m4a` previews (`128 kbps`, `+faststart`, `ffprobe` verified)
     in `~/Library/Application Support/orca/chat-scratch/eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v13_preview/`.
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from safetensors import safe_open
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_diag as RD
from eval_stage1_zh_qa import (
    ASR_SYSTEM_PROMPT,
    QA_SYSTEM_PROMPT,
    _ascii_alpha_ratio,
    _cjk_ratio,
    classify_qa_response,
)
from eval_stage1b_interleaved import (
    FIXED_TTS_OOD_SENTENCES,
    MODEL_DIR,
    analyze_pcm_health,
    render_stereo_m4a_48k,
    run_fixed_tts_free,
    run_fixed_tts_text_guided,
)
from eval_stage1b_scaled import render_tts_stereo_m4a_48k
from eval_stage1b_v12_jepa import run_timed_voice_qa
from eval_v13a_midpoint import (
    apply_v13_checkpoint,
    extract_pre_projector_stream_768,
    run_nothink_audio_text_gen,
    run_nothink_text_qa,
)
from eval_zh_duplex import zh_cer
import local_hooks as LH
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_B4B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4" / "ckpt_v11_b4b" / "best"
DEFAULT_V12B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_jepa_devnas_v12" / "ckpt_v12_b_nothink_opf" / "best"
DEFAULT_V13A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a" / "best"
DEFAULT_V13B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13b" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v13_preview"


def verify_v13_static_merge_rust_compat(full_omni: Any, ckpt_dir: Path, device: str, dtype: torch.dtype) -> Dict[str, Any]:
    """Verify 142 LM merged weights + optional 6 AudioProjector + 64 DepthDecoder tensors match stock `model.safetensors` 1:1."""
    base_st_path = MODEL_DIR / "model.safetensors"
    with safe_open(str(base_st_path), framework="pt", device="cpu") as f:
        stock_meta = {k: (tuple(f.get_slice(k).get_shape()), str(f.get_slice(k).get_dtype())) for k in f.keys()}

    checked_lm = 0
    checked_ap = 0
    checked_dd = 0
    mismatches: List[str] = []

    with apply_v13_checkpoint(full_omni, ckpt_dir, device, dtype) as (cfg, lora_wrapper):
        for l_idx, lmap in lora_wrapper.loras.items():
            for proj_name, lora in lmap.items():
                st_key = f"model.language_model.layers.{l_idx}.{proj_name}.weight"
                w_shape = tuple(lora.base.weight.shape)
                if st_key not in stock_meta:
                    mismatches.append(f"Missing LM key: {st_key}")
                elif stock_meta[st_key][0] != w_shape:
                    mismatches.append(f"LM shape mismatch {st_key}: {w_shape} vs {stock_meta[st_key][0]}")
                else:
                    checked_lm += 1

        if cfg.get("audio_projector_file"):
            for k, v in full_omni.model.audio_projector.state_dict().items():
                st_key = f"model.audio_projector.{k}"
                if st_key not in stock_meta:
                    mismatches.append(f"Missing AP key: {st_key}")
                elif stock_meta[st_key][0] != tuple(v.shape):
                    mismatches.append(f"AP shape mismatch {st_key}: {tuple(v.shape)} vs {stock_meta[st_key][0]}")
                elif stock_meta[st_key][1] != "BF16" or v.dtype != torch.bfloat16:
                    mismatches.append(f"AP dtype mismatch {st_key}: stock={stock_meta[st_key][1]} rt={v.dtype}")
                else:
                    checked_ap += 1

        if cfg.get("depth_decoder_file"):
            for k, v in full_omni.model.depth_decoder.state_dict().items():
                st_key = f"model.depth_decoder.{k}"
                if st_key not in stock_meta:
                    mismatches.append(f"Missing DD key: {st_key}")
                elif stock_meta[st_key][0] != tuple(v.shape):
                    mismatches.append(f"DD shape mismatch {st_key}: {tuple(v.shape)} vs {stock_meta[st_key][0]}")
                elif stock_meta[st_key][1] != "BF16" or v.dtype != torch.bfloat16:
                    mismatches.append(f"DD dtype mismatch {st_key}: stock={stock_meta[st_key][1]} rt={v.dtype}")
                else:
                    checked_dd += 1

    ap_ok = (checked_ap == 6) if cfg.get("audio_projector_file") else True
    dd_ok = (checked_dd == 64) if cfg.get("depth_decoder_file") else True
    return {
        "passed": len(mismatches) == 0 and checked_lm == 142 and ap_ok and dd_ok,
        "checked_lm_weights": checked_lm,
        "checked_audio_projector_tensors": checked_ap,
        "checked_depth_decoder_tensors": checked_dd,
        "opf_runtime_overhead_params": int(cfg.get("opf_runtime_overhead_params", 0)),
        "mismatches": mismatches,
        "rust_zero_change_compatible": len(mismatches) == 0,
    }


def collect_voice_arm(
    arm_label: str,
    full_omni: Any,
    processor: Any,
    ood_samples: List[Dict[str, Any]],
    human_samples: List[Dict[str, Any]],
    enc768_map: Dict[str, torch.Tensor],
    dev: str,
    dtype: torch.dtype,
    *,
    enable_thinking: bool,
) -> Dict[str, Any]:
    print(f"\n==================== COLLECTING VOICE ARM: {arm_label} (think={enable_thinking}) ====================", flush=True)
    res: Dict[str, Any] = {"text_qa": {}, "asr": {}, "voice_qa": {}, "tts_free": {}, "tts_guided": {}}

    # Compute projected stream features using the ACTIVE AudioProjector!
    proj_feats = {
        sid: full_omni.model.audio_projector(enc.to(device=dev, dtype=dtype)).detach()
        for sid, enc in enc768_map.items()
    }

    # 1. Pure-text QA gatekeeper (/7 OOD)
    for s in ood_samples:
        sid = s["sample_id"]
        txt = RD.run_text_qa(full_omni, processor, s["user_text"], dev) if enable_thinking else run_nothink_text_qa(full_omni, processor, s["user_text"], dev)
        ev = classify_qa_response(sid, s["user_text"], txt, s["gt_assistant_text"])
        res["text_qa"][sid] = {"tag": s["tag"], "user_text": s["user_text"], "response": txt, **ev}

    # 2. Continuous 160 ms streaming ASR gatekeeper (7 OOD + 3 Human)
    for s in ood_samples + human_samples:
        sid = s["sample_id"]
        if enable_thinking:
            hyp = RD.run_audio_text_gen(full_omni, processor, s["wav_16k"], ASR_SYSTEM_PROMPT, dev, override_audio_features=proj_feats[sid])
        else:
            hyp = run_nothink_audio_text_gen(full_omni, processor, s["wav_16k"], enc768_map[sid], ASR_SYSTEM_PROMPT, dev, dtype)["text"]
        res["asr"][sid] = {
            "tag": s["tag"],
            "kind": s["kind"],
            "user_text": s["user_text"],
            "stream_asr_hyp": hyp,
            "stream_asr_cer": round(zh_cer(s["user_text"], hyp), 4),
        }

    # 3. End-to-end continuous 160 ms voice QA (timed TTFA!)
    for s in ood_samples + human_samples:
        sid = s["sample_id"]
        gen = run_timed_voice_qa(
            full_omni, processor, s["wav_16k"], proj_feats[sid], QA_SYSTEM_PROMPT, dev, enable_thinking=enable_thinking
        )
        pcm_24k: List[float] = []
        if gen["frames"]:
            pcm_24k, _ = LH.decode_liquid_codec_to_wav(gen["frames"], model_dir=str(MODEL_DIR), device=dev)
        health = analyze_pcm_health(pcm_24k)
        qa_ev = classify_qa_response(sid, s["user_text"], gen["visible_text"], s["gt_assistant_text"])
        res["voice_qa"][sid] = {
            "tag": s["tag"],
            "kind": s["kind"],
            "user_text": s["user_text"],
            "think_text": gen["think_text"],
            "visible_text": gen["visible_text"],
            "auto_mixed_start": gen["auto_mixed_start"],
            "pre_mixed_tokens": gen["pre_mixed_tokens"],
            "tokens_before_first_audio": gen["tokens_before_first_audio"],
            "ttfa_first_tok_ms": gen["ttfa_first_tok_ms"],
            "ttfa_mixed_start_ms": gen["ttfa_mixed_start_ms"],
            "ttfa_first_audio_ms": gen["ttfa_first_audio_ms"],
            "total_gen_ms": gen["total_gen_ms"],
            "num_valid_frames": gen["num_valid_frames"],
            "hit_audio_eos": gen["hit_audio_eos"],
            "audio_health": health,
            **qa_ev,
            "_pcm_24k": pcm_24k,
        }
        print(
            f"  [QA {s['tag']}] mixed={gen['auto_mixed_start']} pre_tok={gen['pre_mixed_tokens']} "
            f"ttfa_mix={gen['ttfa_mixed_start_ms']}ms ttfa_aud={gen['ttfa_first_audio_ms']}ms "
            f"frames={gen['num_valid_frames']}({health['dur_s']}s) rule={qa_ev['on_topic_direct_zh']}\n"
            f"    Q: {s['user_text']}\n"
            f"    A: {gen['visible_text']}",
            flush=True,
        )

    # 4. Fixed 5-sentence OOD Chinese TTS (Mode A & Mode B)
    for tid, target_text in FIXED_TTS_OOD_SENTENCES:
        g_free = run_fixed_tts_free(full_omni, processor, target_text, dev)
        pcm_f: List[float] = []
        if g_free["frames"]:
            pcm_f, _ = LH.decode_liquid_codec_to_wav(g_free["frames"], model_dir=str(MODEL_DIR), device=dev)
        res["tts_free"][tid] = {
            "target_text": target_text,
            "generated_text": g_free["generated_text"],
            "num_valid_frames": g_free["num_valid_frames"],
            "hit_audio_eos": g_free["hit_audio_eos"],
            "audio_health": analyze_pcm_health(pcm_f),
            "_pcm_24k": pcm_f,
        }
        g_gd = run_fixed_tts_text_guided(full_omni, processor, target_text, dev)
        pcm_g: List[float] = []
        if g_gd["frames"]:
            pcm_g, _ = LH.decode_liquid_codec_to_wav(g_gd["frames"], model_dir=str(MODEL_DIR), device=dev)
        res["tts_guided"][tid] = {
            "target_text": target_text,
            "num_valid_frames": g_gd["num_valid_frames"],
            "hit_audio_eos": g_gd["hit_audio_eos"],
            "audio_health": analyze_pcm_health(pcm_g),
            "_pcm_24k": pcm_g,
        }

    return res


def collect_listener_arm(
    arm_label: str,
    full_omni: Any,
    processor: Any,
    ood_samples: List[Dict[str, Any]],
    human_samples: List[Dict[str, Any]],
    enc768_map: Dict[str, torch.Tensor],
    dev: str,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    print(f"\n==================== COLLECTING LISTENER ARM: {arm_label} (No-Think Text-Only) ====================", flush=True)
    res: Dict[str, Any] = {"text_qa": {}, "asr": {}, "speech_qa": {}}
    ood_ids = [s["sample_id"] for s in ood_samples]
    human_ids = [s["sample_id"] for s in human_samples]

    for s in ood_samples:
        sid = s["sample_id"]
        txt = run_nothink_text_qa(full_omni, processor, s["user_text"], dev)
        ev = classify_qa_response(sid, s["user_text"], txt, s["gt_assistant_text"])
        res["text_qa"][sid] = {"tag": s["tag"], "user_text": s["user_text"], "response": txt, **ev}

    for s in ood_samples + human_samples:
        sid = s["sample_id"]
        g = run_nothink_audio_text_gen(full_omni, processor, s["wav_16k"], enc768_map[sid], ASR_SYSTEM_PROMPT, dev, dtype)
        res["asr"][sid] = {
            "tag": s["tag"],
            "kind": s["kind"],
            "user_text": s["user_text"],
            "stream_asr_hyp": g["text"],
            "stream_asr_cer": round(zh_cer(s["user_text"], g["text"]), 4),
        }

    for s in ood_samples + human_samples:
        sid = s["sample_id"]
        g = run_nothink_audio_text_gen(full_omni, processor, s["wav_16k"], enc768_map[sid], QA_SYSTEM_PROMPT, dev, dtype)
        ev = classify_qa_response(sid, s["user_text"], g["text"], s["gt_assistant_text"])
        res["speech_qa"][sid] = {
            "tag": s["tag"],
            "kind": s["kind"],
            "user_text": s["user_text"],
            "visible_text": g["text"],
            "gen_tokens": g["gen_tokens"],
            "total_ms": g["total_ms"],
            **ev,
        }

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    res["summary"] = {
        "ood_rule_direct_zh": sum(1 for i in ood_ids if res["speech_qa"][i]["on_topic_direct_zh"]),
        "human_rule_direct_zh": sum(1 for i in human_ids if res["speech_qa"][i]["on_topic_direct_zh"]),
        "text_qa_gatekeeper_direct_zh": sum(1 for i in ood_ids if res["text_qa"][i]["on_topic_direct_zh"]),
        "e09_stream_asr_cer": res["asr"]["test_E09_open_qa"]["stream_asr_cer"],
        "e09_stream_asr_hyp": res["asr"]["test_E09_open_qa"]["stream_asr_hyp"],
        "ood_stream_asr_cer_non_e09": _m([res["asr"][i]["stream_asr_cer"] for i in ood_ids if i != "test_E09_open_qa"]),
        "ood_stream_asr_cer_mean": _m([res["asr"][i]["stream_asr_cer"] for i in ood_ids]),
        "human_stream_asr_cer_mean": _m([res["asr"][i]["stream_asr_cer"] for i in human_ids]),
    }
    return res


def score_voice_arm_stock_asr(
    arm_label: str,
    res: Dict[str, Any],
    stock_omni: Any,
    processor: Any,
    ood_ids: List[str],
    human_ids: List[str],
    dev: str,
) -> Tuple[Dict[str, Any], Dict[str, List[float]], Dict[str, List[float]]]:
    print(f"\n==================== STOCK ASR AUDIT: {arm_label} ====================", flush=True)
    qa_pcms: Dict[str, List[float]] = {}
    tts_pcms: Dict[str, List[float]] = {}

    def _audit(pcm_24k: List[float], ref_text: str) -> Dict[str, Any]:
        if not pcm_24k or len(pcm_24k) < 1200:
            return {"decoded_audio_stock_asr": "", "speech_vs_text_align_cer": 1.0, "is_english_or_gibberish": True}
        pcm_16k = np.asarray(LH.resample_24k_to_16k(pcm_24k), dtype=np.float32)
        hyp = RD.run_audio_text_gen(stock_omni, processor, pcm_16k, ASR_SYSTEM_PROMPT, dev)
        cer = round(zh_cer(ref_text, hyp), 4) if ref_text else 1.0
        cjk = _cjk_ratio(hyp)
        asc = _ascii_alpha_ratio(hyp)
        gib = (len(hyp.strip()) < 3) or (asc > 0.35 and cjk < 0.40) or (cer >= 0.70)
        return {
            "decoded_audio_stock_asr": hyp,
            "speech_vs_text_align_cer": cer,
            "audio_asr_cjk_ratio": round(cjk, 4),
            "audio_asr_ascii_ratio": round(asc, 4),
            "is_english_or_gibberish": bool(gib),
        }

    for sid, rec in res["voice_qa"].items():
        pcm = rec.pop("_pcm_24k")
        qa_pcms[sid] = pcm
        aud = _audit(pcm, rec["visible_text"])
        rec.update(aud)
        print(
            f"  [QA {rec['tag']}] align_cer={aud['speech_vs_text_align_cer']:.4f} gib={aud['is_english_or_gibberish']} "
            f"dur={rec['audio_health']['dur_s']}s ttfa_mix={rec['ttfa_mixed_start_ms']}ms ttfa_aud={rec['ttfa_first_audio_ms']}ms\n"
            f"        TXT: {rec['visible_text']}\n"
            f"        ASR: {aud['decoded_audio_stock_asr']}",
            flush=True,
        )

    for tid, rec in res["tts_free"].items():
        pcm = rec.pop("_pcm_24k")
        rec.update(_audit(pcm, rec["target_text"]))

    for tid, rec in res["tts_guided"].items():
        pcm = rec.pop("_pcm_24k")
        tts_pcms[tid] = pcm
        aud = _audit(pcm, rec["target_text"])
        rec.update(aud)
        print(f"  [TTS {tid}] align_cer={aud['speech_vs_text_align_cer']:.4f} | ASR={aud['decoded_audio_stock_asr']}", flush=True)

    all_ids = ood_ids + human_ids
    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    ttfa_mix = [res["voice_qa"][i]["ttfa_mixed_start_ms"] for i in all_ids if res["voice_qa"][i]["ttfa_mixed_start_ms"] is not None]
    ttfa_aud = [res["voice_qa"][i]["ttfa_first_audio_ms"] for i in all_ids if res["voice_qa"][i]["ttfa_first_audio_ms"] is not None]

    summary = {
        "pre_mixed_tokens_mean": _m([float(res["voice_qa"][i]["pre_mixed_tokens"]) for i in all_ids]),
        "tokens_before_first_audio_mean": _m([float(res["voice_qa"][i]["tokens_before_first_audio"]) for i in all_ids]),
        "ttfa_mixed_start_ms_mean": round(sum(ttfa_mix) / len(ttfa_mix), 1) if ttfa_mix else None,
        "ttfa_first_audio_ms_mean": round(sum(ttfa_aud) / len(ttfa_aud), 1) if ttfa_aud else None,
        "tts_free_align_cer_mean": _m([res["tts_free"][t]["speech_vs_text_align_cer"] for t, _ in FIXED_TTS_OOD_SENTENCES]),
        "tts_guided_align_cer_mean": _m([res["tts_guided"][t]["speech_vs_text_align_cer"] for t, _ in FIXED_TTS_OOD_SENTENCES]),
        "tts_gibberish_count": sum(1 for t, _ in FIXED_TTS_OOD_SENTENCES if res["tts_guided"][t]["is_english_or_gibberish"]),
        "ood_voice_qa_align_cer_mean": _m([res["voice_qa"][i]["speech_vs_text_align_cer"] for i in ood_ids]),
        "human_voice_qa_align_cer_mean": _m([res["voice_qa"][i]["speech_vs_text_align_cer"] for i in human_ids]),
        "all10_voice_qa_align_cer_mean": _m([res["voice_qa"][i]["speech_vs_text_align_cer"] for i in all_ids]),
        "all10_voice_qa_gibberish_count": sum(1 for i in all_ids if res["voice_qa"][i]["is_english_or_gibberish"]),
        "all10_auto_mixed_start_count": sum(1 for i in all_ids if res["voice_qa"][i]["auto_mixed_start"]),
        "all10_audio_eos_count": sum(1 for i in all_ids if res["voice_qa"][i]["hit_audio_eos"]),
        "ood_rule_direct_zh": sum(1 for i in ood_ids if res["voice_qa"][i]["on_topic_direct_zh"]),
        "human_rule_direct_zh": sum(1 for i in human_ids if res["voice_qa"][i]["on_topic_direct_zh"]),
        "ood_asr_echo_count": sum(1 for i in ood_ids if res["voice_qa"][i]["is_asr_echo"]),
        "ood_english_drift_count": sum(1 for i in ood_ids if res["voice_qa"][i]["english_drift"]),
        "text_qa_gatekeeper_direct_zh": sum(1 for i in ood_ids if res["text_qa"][i]["on_topic_direct_zh"]),
        "ood_stream_asr_cer_mean": _m([res["asr"][i]["stream_asr_cer"] for i in ood_ids]),
        "ood_stream_asr_cer_non_e09": _m([res["asr"][i]["stream_asr_cer"] for i in ood_ids if i != "test_E09_open_qa"]),
        "e09_stream_asr_cer": res["asr"]["test_E09_open_qa"]["stream_asr_cer"],
        "e09_stream_asr_hyp": res["asr"]["test_E09_open_qa"]["stream_asr_hyp"],
        "human_stream_asr_cer_mean": _m([res["asr"][i]["stream_asr_cer"] for i in human_ids]),
    }
    res["summary"] = summary
    print(f"  [SUMMARY {arm_label}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary, qa_pcms, tts_pcms


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified 4-Way Evaluator for V13.")
    parser.add_argument("--ckpt-b4b", type=Path, default=DEFAULT_B4B_CKPT)
    parser.add_argument("--ckpt-v12b", type=Path, default=DEFAULT_V12B_CKPT)
    parser.add_argument("--ckpt-v13a", type=Path, default=DEFAULT_V13A_CKPT)
    parser.add_argument("--ckpt-v13b", type=Path, default=DEFAULT_V13B_CKPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    ood_samples, human_samples, _ = RD.build_samples()
    all_samples = ood_samples + human_samples
    ood_ids = [s["sample_id"] for s in ood_samples]
    human_ids = [s["sample_id"] for s in human_samples]
    sample_by_id = {s["sample_id"]: s for s in all_samples}

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    print("[Init] Extracting pre-projector [T, 768] 160 ms AudioEncoderStream features for 7 OOD + 3 Human...", flush=True)
    enc768_map = {s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype) for s in all_samples}

    with apply_v13_checkpoint(full_omni, args.ckpt_b4b, dev, dtype):
        res_b4b = collect_voice_arm("V11-B4b (With-Think)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=True)

    with apply_v13_checkpoint(full_omni, args.ckpt_v12b, dev, dtype):
        res_v12b = collect_voice_arm("V12-B (613-item No-Think+OPF)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=False)

    with apply_v13_checkpoint(full_omni, args.ckpt_v13a, dev, dtype):
        res_v13a = collect_listener_arm("V13a (Scaled Listener)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype)

    with apply_v13_checkpoint(full_omni, args.ckpt_v13b, dev, dtype):
        res_v13b = collect_voice_arm("V13b (Scaled No-Think+OPF Voice)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=False)

    print("\n==================== STATIC MERGE & RUST COMPAT CHECK (V13b) ====================", flush=True)
    merge_v13b = verify_v13_static_merge_rust_compat(full_omni, args.ckpt_v13b, dev, dtype)
    print(f"  [MergeCheck V13b] {json.dumps(merge_v13b, ensure_ascii=False)}", flush=True)

    _, qa_pcms_b4b, tts_pcms_b4b = score_voice_arm_stock_asr("V11-B4b", res_b4b, full_omni, processor, ood_ids, human_ids, dev)
    _, qa_pcms_v12b, tts_pcms_v12b = score_voice_arm_stock_asr("V12-B", res_v12b, full_omni, processor, ood_ids, human_ids, dev)
    _, qa_pcms_v13b, tts_pcms_v13b = score_voice_arm_stock_asr("V13b", res_v13b, full_omni, processor, ood_ids, human_ids, dev)

    # Render 8 mobile-playable 48 kHz stereo AAC .m4a previews (V13b showcase + V12-B contrast)
    print("\n==================== RENDERING 8 MOBILE 48 kHz STEREO M4A PREVIEWS ====================", flush=True)
    rendered: List[Dict[str, Any]] = []
    qa_renders = [
        ("E03_cat_v13b.m4a", "test_E03_backchannel", "v13b", res_v13b, qa_pcms_v13b),
        ("E05_dentist_v13b.m4a", "test_E05_side_talk", "v13b", res_v13b, qa_pcms_v13b),
        ("E09_jacket_v13b.m4a", "test_E09_open_qa", "v13b", res_v13b, qa_pcms_v13b),
        ("E10_transit_v13b.m4a", "test_E10_open_qa", "v13b", res_v13b, qa_pcms_v13b),
        ("H01_marriage_v13b.m4a", "H01_MH_marriage", "v13b", res_v13b, qa_pcms_v13b),
        ("H03_human_v13b.m4a", "H03_SC_math", "v13b", res_v13b, qa_pcms_v13b),
        ("E09_jacket_v12b_ref.m4a", "test_E09_open_qa", "v12b", res_v12b, qa_pcms_v12b),
    ]
    for fn, sid, arm_tag, res_obj, pcm_map in qa_renders:
        out_m4a = args.preview_dir / fn
        meta = render_stereo_m4a_48k(sample_by_id[sid]["wav_16k"], pcm_map[sid], out_m4a)
        rec = res_obj["voice_qa"][sid]
        meta.update({
            "sample_id": sid,
            "arm": arm_tag,
            "visible_text": rec["visible_text"],
            "decoded_audio_stock_asr": rec["decoded_audio_stock_asr"],
            "speech_vs_text_align_cer": rec["speech_vs_text_align_cer"],
            "ttfa_mixed_start_ms": rec["ttfa_mixed_start_ms"],
            "ttfa_first_audio_ms": rec["ttfa_first_audio_ms"],
        })
        rendered.append(meta)
        st = meta["ffprobe"].get("streams", [{}])[0]
        fmt = meta["ffprobe"].get("format", {})
        print(
            f"  [M4A] {fn} ({arm_tag}) | codec={st.get('codec_name')} sr={st.get('sample_rate')} ch={st.get('channels')} "
            f"dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']}",
            flush=True,
        )

    # 8th preview: TTS04_v13b.m4a
    tts_tid = "TTS04"
    out_tts_m4a = args.preview_dir / f"{tts_tid}_v13b.m4a"
    meta_tts = render_tts_stereo_m4a_48k(tts_pcms_v13b[tts_tid], out_tts_m4a)
    rec_tts = res_v13b["tts_guided"][tts_tid]
    meta_tts.update({
        "sample_id": tts_tid,
        "arm": "v13b",
        "target_text": rec_tts["target_text"],
        "decoded_audio_stock_asr": rec_tts["decoded_audio_stock_asr"],
        "speech_vs_text_align_cer": rec_tts["speech_vs_text_align_cer"],
    })
    rendered.append(meta_tts)
    st = meta_tts["ffprobe"].get("streams", [{}])[0]
    fmt = meta_tts["ffprobe"].get("format", {})
    print(
        f"  [M4A] {tts_tid}_v13b.m4a (v13b) | codec={st.get('codec_name')} sr={st.get('sample_rate')} ch={st.get('channels')} "
        f"dur={fmt.get('duration')}s align_cer={rec_tts['speech_vs_text_align_cer']}",
        flush=True,
    )

    v13a_cfg = json.loads((args.ckpt_v13a / "v13_config.json").read_text(encoding="utf-8"))
    v13b_cfg = json.loads((args.ckpt_v13b / "v13_config.json").read_text(encoding="utf-8"))

    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_b4b": str(args.ckpt_b4b),
            "ckpt_v12b": str(args.ckpt_v12b),
            "ckpt_v13a": str(args.ckpt_v13a),
            "ckpt_v13b": str(args.ckpt_v13b),
            "device": dev,
            "dtype": str(dtype),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat_v13b": merge_v13b,
        "v13a_opf_geometry_audit": v13a_cfg.get("opf_geometry_audit"),
        "v13b_opf_geometry_audit": v13b_cfg.get("opf_geometry_audit"),
        "models": {
            "v11_b4b": res_b4b,
            "v12_b": res_v12b,
            "v13a": res_v13a,
            "v13b": res_v13b,
        },
        "rendered_m4as": rendered,
    }
    out_json = args.out_dir / "v13_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {out_json} in {round(time.perf_counter() - t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
