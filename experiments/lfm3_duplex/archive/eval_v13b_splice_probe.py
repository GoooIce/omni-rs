#!/usr/bin/env python3
"""Zero-shot splice probe for Stage 13b: `V13a/best` LM + pre-trained full `83.90M DepthDecoder`.

Compares two zero-shot splices (zero additional training!) on locked 7 OOD + 3 Human + 5 fixed TTS:
  1. `splice_b4a`: `V13a/best` (LM LoRA + AudioProjector) + `V11-B4a/best` DepthDecoder
  2. `splice_v12b`: `V13a/best` (LM LoRA + AudioProjector) + `V12-B/best` DepthDecoder

Records exact `auto_mixed_start`, `align_cer`, 5-sent TTS `align_cer`, and TTFA so we pick the
stronger starting DepthDecoder for Stage 13b and quantify zero-shot vs aligned gains.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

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

import run_diag as RD
from eval_stage1_zh_qa import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT, classify_qa_response
from eval_stage1b_interleaved import (
    FIXED_TTS_OOD_SENTENCES,
    MODEL_DIR,
    analyze_pcm_health,
    run_fixed_tts_text_guided,
)
from eval_stage1b_v12_jepa import run_timed_voice_qa
from eval_v13a_midpoint import extract_pre_projector_stream_768
from eval_zh_duplex import zh_cer
import local_hooks as LH
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V13A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a" / "best"
DEFAULT_B4A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4" / "ckpt_v11_b4a" / "best"
DEFAULT_V12B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_jepa_devnas_v12" / "ckpt_v12_b_nothink_opf" / "best"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "v13b_zeroshot_splice_report.json"


@contextmanager
def apply_splice(full_omni: Any, v13a_ckpt: Path, dd_ckpt: Path, device: str, dtype: torch.dtype):
    cfg = json.loads((v13a_ckpt / "v13_config.json").read_text(encoding="utf-8"))
    dd_cfg = json.loads((dd_ckpt / "stage1b_v4_config.json").read_text(encoding="utf-8"))

    lm_sd = load_safetensors(str(v13a_ckpt / cfg["lm_adapter_file"]), device="cpu")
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
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            pfx = f"lm.layers.{l_idx}.{proj_name}"
            lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
            lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
    lora_wrapper.merge_into_base()
    lora_wrapper.eval()

    orig_ap = None
    if cfg.get("audio_projector_file"):
        orig_ap = {k: v.detach().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
        new_ap = load_safetensors(str(v13a_ckpt / cfg["audio_projector_file"]), device="cpu")
        full_omni.model.audio_projector.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in new_ap.items()}, strict=True)
        full_omni.model.audio_projector.eval()

    orig_dd = {k: v.detach().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    new_dd = load_safetensors(str(dd_ckpt / dd_cfg["depth_decoder_file"]), device="cpu")
    full_omni.model.depth_decoder.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in new_dd.items()}, strict=True)
    full_omni.model.depth_decoder.eval()

    try:
        yield
    finally:
        lora_wrapper.unwrap_from_base()
        if orig_ap is not None:
            full_omni.model.audio_projector.load_state_dict(orig_ap, strict=True)
        full_omni.model.depth_decoder.load_state_dict(orig_dd, strict=True)
        del lora_wrapper, orig_ap, orig_dd
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot splice probe for V13a + DepthDecoder.")
    parser.add_argument("--v13a-ckpt", type=Path, default=DEFAULT_V13A_CKPT)
    parser.add_argument("--b4a-ckpt", type=Path, default=DEFAULT_B4A_CKPT)
    parser.add_argument("--v12b-ckpt", type=Path, default=DEFAULT_V12B_CKPT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)
    ood_samples, human_samples, _ = RD.build_samples()
    all_samples = ood_samples + human_samples

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    enc768_map = {s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype) for s in all_samples}

    arms = [("splice_b4a", args.b4a_ckpt), ("splice_v12b", args.v12b_ckpt)]
    collected: Dict[str, Any] = {}

    for label, dd_ckpt in arms:
        print(f"\n=== Zero-Shot Splice: {label} ({dd_ckpt.parent.name}) ===", flush=True)
        qa_out, tts_out = {}, {}
        with apply_splice(full_omni, args.v13a_ckpt, dd_ckpt, dev, dtype):
            for s in all_samples:
                sid = s["sample_id"]
                f_proj = full_omni.model.audio_projector(enc768_map[sid].to(device=dev, dtype=dtype))
                gen = run_timed_voice_qa(full_omni, processor, s["wav_16k"], f_proj, QA_SYSTEM_PROMPT, dev, enable_thinking=False)
                pcm = []
                if gen["frames"]:
                    pcm, _ = LH.decode_liquid_codec_to_wav(gen["frames"], model_dir=str(MODEL_DIR), device=dev)
                qa_out[sid] = {
                    "tag": s["tag"],
                    "auto_mixed_start": gen["auto_mixed_start"],
                    "visible_text": gen["visible_text"],
                    "num_valid_frames": gen["num_valid_frames"],
                    "ttfa_mixed_start_ms": gen["ttfa_mixed_start_ms"],
                    "ttfa_first_audio_ms": gen["ttfa_first_audio_ms"],
                    "_pcm_24k": pcm,
                }
            for tid, sent in FIXED_TTS_OOD_SENTENCES:
                g = run_fixed_tts_text_guided(full_omni, processor, sent, dev)
                pcm = []
                if g["frames"]:
                    pcm, _ = LH.decode_liquid_codec_to_wav(g["frames"], model_dir=str(MODEL_DIR), device=dev)
                tts_out[tid] = {"target_text": sent, "num_valid_frames": g["num_valid_frames"], "_pcm_24k": pcm}
        collected[label] = {"qa": qa_out, "tts": tts_out}

    # Stock ASR audit
    report: Dict[str, Any] = {"arms": {}}
    for label, obj in collected.items():
        qa_cers, tts_cers = [], []
        auto_cnt = 0
        for sid, rec in obj["qa"].items():
            pcm = rec.pop("_pcm_24k")
            if rec["auto_mixed_start"]:
                auto_cnt += 1
            if pcm and len(pcm) >= 1200:
                hyp = RD.run_audio_text_gen(full_omni, processor, np.asarray(LH.resample_24k_to_16k(pcm), dtype=np.float32), ASR_SYSTEM_PROMPT, dev)
                cer = round(zh_cer(rec["visible_text"], hyp), 4) if rec["visible_text"] else 1.0
            else:
                hyp, cer = "", 1.0
            rec["decoded_audio_stock_asr"] = hyp
            rec["speech_vs_text_align_cer"] = cer
            qa_cers.append(cer)
        for tid, rec in obj["tts"].items():
            pcm = rec.pop("_pcm_24k")
            if pcm and len(pcm) >= 1200:
                hyp = RD.run_audio_text_gen(full_omni, processor, np.asarray(LH.resample_24k_to_16k(pcm), dtype=np.float32), ASR_SYSTEM_PROMPT, dev)
                cer = round(zh_cer(rec["target_text"], hyp), 4)
            else:
                hyp, cer = "", 1.0
            rec["decoded_audio_stock_asr"] = hyp
            rec["speech_vs_text_align_cer"] = cer
            tts_cers.append(cer)
        summ = {
            "auto_mixed_start_count": auto_cnt,
            "all10_qa_align_cer": round(sum(qa_cers) / len(qa_cers), 4),
            "tts_guided_align_cer": round(sum(tts_cers) / len(tts_cers), 4),
        }
        report["arms"][label] = {"summary": summ, **obj}
        print(f"  [Splice Summary {label}] {json.dumps(summ, ensure_ascii=False)}", flush=True)

    # Pick winner by TTS guided align_cer (since zero-shot V13a wasn't trained on <|mixed_start|> yet!)
    winner = min(
        report["arms"].keys(),
        key=lambda k: (report["arms"][k]["summary"]["tts_guided_align_cer"], report["arms"][k]["summary"]["all10_qa_align_cer"]),
    )
    report["recommended_dd_init"] = winner
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Splice Probe Done] Recommended DepthDecoder init: {winner} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
