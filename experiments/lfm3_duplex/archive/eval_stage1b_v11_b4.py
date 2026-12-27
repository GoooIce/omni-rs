#!/usr/bin/env python3
"""Unified 4-way evaluator for V11-B4 decoupled training: V11-B2 vs V11-B3 vs V11-B4a vs V11-B4b.

Supports:
  - `--midpoint-only`: fast midpoint evaluation of `V11-B4a/best` (quantifies pure full-unfrozen
    DepthDecoder gain at 0 LM drift)
  - Full 4-way comparison (`V11-B2`, `V11-B3`, `V11-B4a`, `V11-B4b`) on locked 7 OOD + 3 Human +
    5 fixed OOD Chinese TTS + 7 pure-text QA + 160 ms streaming ASR (`E09` & non-`E09`)
  - Side-by-side "natural free decoding" (`generation_mode=None`) vs "engine-constrained
    `</think><|mixed_start|>` decoding" on `H01-H03`
  - 142 LM + 64 full `DepthDecoder` tensor 1:1 static merge verification against stock `model.safetensors`
  - 8 mobile-playable 48 kHz stereo AAC `.m4a` previews (`128 kbps`, `+faststart`, `ffprobe` verified).
"""

from __future__ import annotations
import os

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_diag as RD
from eval_stage1_zh_qa import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT, classify_qa_response
from eval_stage1b_interleaved import (
    FIXED_TTS_OOD_SENTENCES,
    MODEL_DIR,
    analyze_pcm_health,
    apply_stage1b_checkpoint,
    collect_arm_outputs,
    render_stereo_m4a_48k,
    run_native_think_interleaved_qa,
    score_audio_with_stock_asr,
)
from eval_stage1b_scaled import render_tts_stereo_m4a_48k
from eval_zh_duplex import zh_cer
import local_hooks as LH
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_B2_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_depthdecoder_probe_v11" / "ckpt_v11_b2" / "best"
DEFAULT_B3_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "ckpt_v11_b3" / "best"
DEFAULT_B4A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4" / "ckpt_v11_b4a" / "best"
DEFAULT_B4B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4" / "ckpt_v11_b4b" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v11_b4_preview"


@contextmanager
def apply_v11_b4_checkpoint(full_omni: Any, ckpt_dir: Path, device: str, dtype: torch.dtype):
    """Temporarily apply V11-B4a/B4b checkpoint (merged LM LoRA + full DepthDecoder state_dict)."""
    cfg = json.loads((ckpt_dir / "stage1b_v4_config.json").read_text(encoding="utf-8"))

    # Resolve LM LoRA source (either own `lm_adapter_file` for B4b or `lm_lora_source_ckpt` for B4a)
    if cfg.get("lm_adapter_file"):
        lm_rank = int(cfg["lm_lora_rank"])
        lm_alpha = float(cfg["lm_lora_alpha"])
        lm_sd = load_safetensors(str(ckpt_dir / cfg["lm_adapter_file"]), device="cpu")
    else:
        src_dir = Path(cfg["lm_lora_source_ckpt"])
        src_cfg = json.loads((src_dir / "stage1b_config.json").read_text(encoding="utf-8"))
        lm_rank = int(src_cfg["lm_lora_rank"])
        lm_alpha = float(src_cfg["lm_lora_alpha"])
        lm_sd = load_safetensors(str(src_dir / src_cfg["weights_file"]), device="cpu")

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=lm_rank,
        alpha=lm_alpha,
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(cfg["base_model"]),
    )
    loaded_lm = 0
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            pfx = f"lm.layers.{l_idx}.{proj_name}"
            lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
            lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
            loaded_lm += 1
    lora_wrapper.merge_into_base()
    lora_wrapper.eval()

    # Backup stock DepthDecoder & load full finetuned DepthDecoder weights (bf16)
    orig_dd_sd = {k: v.detach().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    new_dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_decoder_file"]), device="cpu")
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=device, dtype=dtype) for k, v in new_dd_sd.items()}, strict=True
    )
    full_omni.model.depth_decoder.eval()

    print(
        f"[Eval] Applied {cfg['arm']} step={cfg['step']} (lm_layers={loaded_lm}, "
        f"full_depth_decoder_tensors={len(new_dd_sd)})",
        flush=True,
    )
    try:
        yield cfg, lora_wrapper
    finally:
        lora_wrapper.unwrap_from_base()
        full_omni.model.depth_decoder.load_state_dict(orig_dd_sd, strict=True)
        del lora_wrapper, orig_dd_sd
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def verify_v4_static_merge_rust_compat(full_omni: Any, ckpt_dir: Path, device: str, dtype: torch.dtype) -> Dict[str, Any]:
    """Verify 142 LM merged weights + 64 full DepthDecoder tensors match stock `model.safetensors` 1:1."""
    base_st_path = MODEL_DIR / "model.safetensors"
    with safe_open(str(base_st_path), framework="pt", device="cpu") as f:
        stock_meta = {k: (tuple(f.get_slice(k).get_shape()), str(f.get_slice(k).get_dtype())) for k in f.keys()}

    checked_lm = 0
    checked_dd = 0
    mismatches: List[str] = []

    with apply_v11_b4_checkpoint(full_omni, ckpt_dir, device, dtype) as (cfg, lora_wrapper):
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

        for k, v in full_omni.model.depth_decoder.state_dict().items():
            st_key = f"model.depth_decoder.{k}"
            if st_key not in stock_meta:
                mismatches.append(f"Missing DepthDecoder key: {st_key}")
            elif stock_meta[st_key][0] != tuple(v.shape):
                mismatches.append(f"DD shape mismatch {st_key}: {tuple(v.shape)} vs {stock_meta[st_key][0]}")
            elif stock_meta[st_key][1] != "BF16":
                mismatches.append(f"DD stock dtype not BF16: {st_key}={stock_meta[st_key][1]}")
            elif v.dtype != torch.bfloat16:
                mismatches.append(f"DD runtime dtype mismatch {st_key}: {v.dtype}")
            else:
                checked_dd += 1

    return {
        "passed": len(mismatches) == 0 and checked_lm == 142 and checked_dd == 64,
        "checked_lm_weights": checked_lm,
        "checked_depth_decoder_tensors": checked_dd,
        "depth_decoder_total_params": int(cfg["depth_decoder_params"]),
        "mismatches": mismatches,
        "rust_zero_change_compatible": len(mismatches) == 0,
    }


def collect_human_constrained_probe(
    arm_label: str,
    full_omni: Any,
    processor: Any,
    human_samples: List[Dict[str, Any]],
    stream_feats: Dict[str, torch.Tensor],
    dev: str,
) -> Dict[str, Any]:
    """Run engine-constrained `</think><|mixed_start|>` decoding on H01-H03 to compare vs free decoding."""
    out: Dict[str, Any] = {}
    for s in human_samples:
        sid = s["sample_id"]
        gen = run_native_think_interleaved_qa(
            full_omni,
            processor,
            s["wav_16k"],
            stream_feats[sid],
            QA_SYSTEM_PROMPT,
            dev,
            force_mixed_after_think=True,
        )
        pcm_24k: List[float] = []
        if gen["frames"]:
            pcm_24k, _ = LH.decode_liquid_codec_to_wav(gen["frames"], model_dir=str(MODEL_DIR), device=dev)
        health = analyze_pcm_health(pcm_24k)
        qa_ev = classify_qa_response(sid, s["user_text"], gen["visible_text"], "")
        out[sid] = {
            "tag": s["tag"],
            "think_text": gen["think_text"],
            "visible_text": gen["visible_text"],
            "num_valid_frames": gen["num_valid_frames"],
            "hit_audio_eos": gen["hit_audio_eos"],
            "audio_health": health,
            **qa_ev,
            "_pcm_24k": pcm_24k,
        }
        print(
            f"  [Constrained {arm_label} {s['tag']}] frames={gen['num_valid_frames']}({health['dur_s']}s) "
            f"think={gen['think_text'][:40]} | ans={gen['visible_text'][:60]}",
            flush=True,
        )
    return out


def score_constrained_probe(
    arm_label: str,
    probe: Dict[str, Any],
    stock_omni: Any,
    processor: Any,
    dev: str,
) -> Dict[str, List[float]]:
    pcms: Dict[str, List[float]] = {}
    for sid, rec in probe.items():
        pcm = rec.pop("_pcm_24k")
        pcms[sid] = pcm
        if pcm and len(pcm) >= 1200:
            pcm_16k = np.asarray(LH.resample_24k_to_16k(pcm), dtype=np.float32)
            hyp = RD.run_audio_text_gen(stock_omni, processor, pcm_16k, ASR_SYSTEM_PROMPT, dev)
            cer = round(zh_cer(rec["visible_text"], hyp), 4) if rec["visible_text"] else 1.0
        else:
            hyp, cer = "", 1.0
        rec["decoded_audio_stock_asr"] = hyp
        rec["speech_vs_text_align_cer"] = cer
        print(
            f"  [ConstrainedASR {arm_label} {rec['tag']}] align_cer={cer:.4f} | TXT={rec['visible_text'][:45]} | ASR={hyp[:45]}",
            flush=True,
        )
    return pcms


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1b V11-B4 midpoint & 4-way evaluator.")
    parser.add_argument("--midpoint-only", action="store_true", help="Only evaluate V11-B4a midpoint checkpoint")
    parser.add_argument("--ckpt-b2", type=Path, default=DEFAULT_B2_CKPT)
    parser.add_argument("--ckpt-b3", type=Path, default=DEFAULT_B3_CKPT)
    parser.add_argument("--ckpt-b4a", type=Path, default=DEFAULT_B4A_CKPT)
    parser.add_argument("--ckpt-b4b", type=Path, default=DEFAULT_B4B_CKPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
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

    print("[Init] Extracting 160 ms continuous AudioEncoderStream features for 7 OOD + 3 human...", flush=True)
    stream_feats: Dict[str, torch.Tensor] = {}
    for s in all_samples:
        fi = RD.extract_full_and_stream_features(full_omni, processor, s["wav_16k"], dev, dtype)
        stream_feats[s["sample_id"]] = fi["f_stream_duplex"]

    if args.midpoint_only:
        with apply_v11_b4_checkpoint(full_omni, args.ckpt_b4a, dev, dtype):
            res_b4a = collect_arm_outputs(
                "V11-B4a (Frozen LM + Full DepthDecoder)",
                full_omni, processor, ood_samples, human_samples, stream_feats, dev,
                force_mixed_after_think=False, run_full_qa_and_gatekeepers=True,
            )
            cons_b4a = collect_human_constrained_probe("V11-B4a", full_omni, processor, human_samples, stream_feats, dev)
        merge_b4a = verify_v4_static_merge_rust_compat(full_omni, args.ckpt_b4a, dev, dtype)
        score_audio_with_stock_asr("V11-B4a", res_b4a, full_omni, processor, ood_ids, human_ids, dev)
        score_constrained_probe("V11-B4a", cons_b4a, full_omni, processor, dev)
        out_p = args.out_dir / "v11_b4a_midpoint_report.json"
        out_p.write_text(
            json.dumps(
                {
                    "meta": {"ckpt_b4a": str(args.ckpt_b4a), "elapsed_sec": round(time.perf_counter() - t0, 2)},
                    "static_merge_rust_compat": merge_b4a,
                    "v11_b4a": res_b4a,
                    "v11_b4a_human_constrained": cons_b4a,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"[Midpoint Done] Wrote {out_p} in {round(time.perf_counter() - t0, 2)}s", flush=True)
        return

    # Full 4-way comparison: V11-B2 vs V11-B3 vs V11-B4a vs V11-B4b
    with apply_stage1b_checkpoint(full_omni, args.ckpt_b2, dev):
        res_b2 = collect_arm_outputs(
            "V11-B2 (68min Probe, LM r32 + DD LoRA r16)",
            full_omni, processor, ood_samples, human_samples, stream_feats, dev,
            force_mixed_after_think=False, run_full_qa_and_gatekeepers=True,
        )

    with apply_stage1b_checkpoint(full_omni, args.ckpt_b3, dev):
        res_b3 = collect_arm_outputs(
            "V11-B3 (3.12h Rebalanced, LM r32 + DD LoRA r32)",
            full_omni, processor, ood_samples, human_samples, stream_feats, dev,
            force_mixed_after_think=False, run_full_qa_and_gatekeepers=True,
        )
    tts_pcms_b3 = {tid: list(res_b3["tts_guided"][tid]["_pcm_24k"]) for tid, _ in FIXED_TTS_OOD_SENTENCES}

    with apply_v11_b4_checkpoint(full_omni, args.ckpt_b4a, dev, dtype):
        res_b4a = collect_arm_outputs(
            "V11-B4a (Frozen LM + Full DepthDecoder 83.9M)",
            full_omni, processor, ood_samples, human_samples, stream_feats, dev,
            force_mixed_after_think=False, run_full_qa_and_gatekeepers=True,
        )
        cons_b4a = collect_human_constrained_probe("V11-B4a", full_omni, processor, human_samples, stream_feats, dev)
    tts_pcms_b4a = {tid: list(res_b4a["tts_guided"][tid]["_pcm_24k"]) for tid, _ in FIXED_TTS_OOD_SENTENCES}

    with apply_v11_b4_checkpoint(full_omni, args.ckpt_b4b, dev, dtype):
        res_b4b = collect_arm_outputs(
            "V11-B4b (Joint Low-LR Polish + H01 Bridge)",
            full_omni, processor, ood_samples, human_samples, stream_feats, dev,
            force_mixed_after_think=False, run_full_qa_and_gatekeepers=True,
        )
        cons_b4b = collect_human_constrained_probe("V11-B4b", full_omni, processor, human_samples, stream_feats, dev)
    tts_pcms_b4b = {tid: list(res_b4b["tts_guided"][tid]["_pcm_24k"]) for tid, _ in FIXED_TTS_OOD_SENTENCES}

    # Static merge & Rust compatibility verification on V11-B4b (and B4a)
    print("\n==================== STATIC MERGE & RUST COMPAT CHECK (V11-B4b) ====================", flush=True)
    merge_b4b = verify_v4_static_merge_rust_compat(full_omni, args.ckpt_b4b, dev, dtype)
    print(f"  [MergeCheck V11-B4b] {json.dumps(merge_b4b, ensure_ascii=False)}", flush=True)

    # Stock ASR audit across all 4 models + constrained human probes
    _, _ = score_audio_with_stock_asr("V11-B2", res_b2, full_omni, processor, ood_ids, human_ids, dev)
    _, _ = score_audio_with_stock_asr("V11-B3", res_b3, full_omni, processor, ood_ids, human_ids, dev)
    sum_b4a, pcms_b4a = score_audio_with_stock_asr("V11-B4a", res_b4a, full_omni, processor, ood_ids, human_ids, dev)
    sum_b4b, pcms_b4b = score_audio_with_stock_asr("V11-B4b", res_b4b, full_omni, processor, ood_ids, human_ids, dev)
    cons_pcms_b4a = score_constrained_probe("V11-B4a", cons_b4a, full_omni, processor, dev)
    cons_pcms_b4b = score_constrained_probe("V11-B4b", cons_b4b, full_omni, processor, dev)

    # Select best V11-B4 arm for mobile .m4a previews (prefer B4b if it achieves better/equal clarity & keeps E09<=0.25 & fixes H01)
    b4b_score = (
        int(sum_b4b["e09_stream_asr_cer"] <= 0.25),
        int(sum_b4b["all10_auto_mixed_start_count"]),
        -float(sum_b4b["tts_guided_align_cer_mean"]),
        -float(sum_b4b["all10_voice_qa_align_cer_mean"]),
    )
    b4a_score = (
        int(sum_b4a["e09_stream_asr_cer"] <= 0.25),
        int(sum_b4a["all10_auto_mixed_start_count"]),
        -float(sum_b4a["tts_guided_align_cer_mean"]),
        -float(sum_b4a["all10_voice_qa_align_cer_mean"]),
    )
    best_b4_key = "v11_b4b" if b4b_score >= b4a_score else "v11_b4a"
    best_b4_res = res_b4b if best_b4_key == "v11_b4b" else res_b4a
    best_b4_pcms = pcms_b4b if best_b4_key == "v11_b4b" else pcms_b4a
    best_b4_cons_pcms = cons_pcms_b4b if best_b4_key == "v11_b4b" else cons_pcms_b4a
    best_b4_cons = cons_b4b if best_b4_key == "v11_b4b" else cons_b4a
    best_b4_tts_pcms = tts_pcms_b4b if best_b4_key == "v11_b4b" else tts_pcms_b4a
    print(f"\n[Select] Best V11-B4 arm for preview rendering: {best_b4_key}", flush=True)

    # Render 8 mobile-playable 48 kHz stereo AAC .m4a previews (ffprobe verified!)
    print("\n==================== RENDERING 8 MOBILE 48 kHz STEREO M4A PREVIEWS ====================", flush=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    rendered_m4as: List[Dict[str, Any]] = []

    qa_specs = [
        ("test_E03_backchannel", "E03_cat_v11_b4.m4a"),
        ("test_E05_side_talk", "E05_dentist_v11_b4.m4a"),
        ("test_E09_open_qa", "E09_jacket_v11_b4.m4a"),
        ("test_E10_open_qa", "E10_transit_v11_b4.m4a"),
        ("H01_MH_marriage", "H01_marriage_v11_b4.m4a"),
        ("H03_SC_math", "H03_human_v11_b4.m4a"),
    ]
    for sid, fname in qa_specs:
        s = sample_by_id[sid]
        pcm = best_b4_pcms.get(sid, [])
        rec = best_b4_res["voice_qa"][sid]
        decode_mode = "native_free"
        # Fallback to constrained decode ONLY if native free had 0 frames (and record decode_mode transparently!)
        if (not pcm or len(pcm) < 1200) and sid in best_b4_cons_pcms and best_b4_cons_pcms[sid]:
            pcm = best_b4_cons_pcms[sid]
            rec = best_b4_cons[sid]
            decode_mode = "engine_constrained_mixed_start"
        if not pcm:
            continue
        out_m4a = args.preview_dir / fname
        meta = render_stereo_m4a_48k(s["wav_16k"], pcm, out_m4a)
        meta.update({
            "sample_id": sid,
            "arm": best_b4_key,
            "decode_mode": decode_mode,
            "user_text": s["user_text"],
            "visible_text": rec["visible_text"],
            "decoded_audio_stock_asr": rec["decoded_audio_stock_asr"],
            "speech_vs_text_align_cer": rec["speech_vs_text_align_cer"],
        })
        rendered_m4as.append(meta)
        st = meta["ffprobe"].get("streams", [{}])[0]
        fmt = meta["ffprobe"].get("format", {})
        print(
            f"  [M4A] {fname} ({best_b4_key}/{decode_mode}) | codec={st.get('codec_name')} "
            f"sr={st.get('sample_rate')} ch={st.get('channels')} dur={fmt.get('duration')}s "
            f"align_cer={rec['speech_vs_text_align_cer']}",
            flush=True,
        )

    # 2 TTS comparison files: B3 vs Best B4 on the most representative improved TTS sentence (prefer TTS01 or max delta)
    best_tts_tid = max(
        [tid for tid, _ in FIXED_TTS_OOD_SENTENCES],
        key=lambda t: float(res_b3["tts_guided"][t]["speech_vs_text_align_cer"])
        - float(best_b4_res["tts_guided"][t]["speech_vs_text_align_cer"]),
    )
    tts_pick = "TTS01" if (
        float(best_b4_res["tts_guided"]["TTS01"]["speech_vs_text_align_cer"]) <= 0.16
    ) else best_tts_tid
    tts_target = dict(FIXED_TTS_OOD_SENTENCES)[tts_pick]

    for tag_label, arm_name, pcms_map, arm_r in [
        ("v11_b3", "v11_b3", tts_pcms_b3, res_b3),
        ("v11_b4", best_b4_key, best_b4_tts_pcms, best_b4_res),
    ]:
        fname = f"{tts_pick}_{tag_label}.m4a"
        out_m4a = args.preview_dir / fname
        meta = render_tts_stereo_m4a_48k(pcms_map[tts_pick], out_m4a)
        rec = arm_r["tts_guided"][tts_pick]
        meta.update({
            "sample_id": tts_pick,
            "arm": arm_name,
            "target_text": tts_target,
            "decoded_audio_stock_asr": rec["decoded_audio_stock_asr"],
            "speech_vs_text_align_cer": rec["speech_vs_text_align_cer"],
        })
        rendered_m4as.append(meta)
        st = meta["ffprobe"].get("streams", [{}])[0]
        fmt = meta["ffprobe"].get("format", {})
        print(
            f"  [M4A] {fname} ({arm_name}) | codec={st.get('codec_name')} sr={st.get('sample_rate')} "
            f"ch={st.get('channels')} dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']}",
            flush=True,
        )

    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_b2": str(args.ckpt_b2),
            "ckpt_b3": str(args.ckpt_b3),
            "ckpt_b4a": str(args.ckpt_b4a),
            "ckpt_b4b": str(args.ckpt_b4b),
            "best_b4_arm": best_b4_key,
            "tts_preview_pair": tts_pick,
            "device": dev,
            "dtype": str(dtype),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat_b4b": merge_b4b,
        "models": {
            "v11_b2": res_b2,
            "v11_b3": res_b3,
            "v11_b4a": res_b4a,
            "v11_b4b": res_b4b,
        },
        "human_constrained_mixed_start_comparison": {
            "v11_b4a": cons_b4a,
            "v11_b4b": cons_b4b,
        },
        "rendered_m4as": rendered_m4as,
    }
    report_path = args.out_dir / "v11_b4_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {report_path} in {report['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
