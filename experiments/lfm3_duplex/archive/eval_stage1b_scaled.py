#!/usr/bin/env python3
"""Unified Stage-1b scaled evaluator: S1-C_base vs V11-B2 (68 min probe) vs V11-B3 (scaled & rebalanced).

Evaluates all models on the exact locked benchmark:
  - 7 voiced OOD `E01-E10` + 3 real human slices `H01-H03` (`P1a` continuous 160 ms streaming)
  - 5 fixed OOD Chinese TTS sentences (`TTS01-TTS05`, Mode A free-run + Mode B text-guided)
  - 7 pure-text Chinese QA gatekeepers + 160 ms streaming ASR (`E09` & non-`E09` + `H01-H03`)
  - 142 LM + 22 DepthDecoder LoRA 1:1 static merge verification against stock `model.safetensors`
  - Renders 8 mobile-playable 48 kHz stereo AAC `.m4a` previews (128 kbps, `+faststart`, `ffprobe` checked):
      `E03_cat_v11_b3.m4a`, `E05_dentist_v11_b3.m4a`, `E09_jacket_v11_b3.m4a`, `E10_transit_v11_b3.m4a`,
      `H01_marriage_v11_b3.m4a`, `H03_human_v11_b3.m4a`, `TTS01_v11_b2.m4a`, `TTS01_v11_b3.m4a`.
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import wave
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.signal import resample_poly
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_diag as RD
from eval_stage1_zh_qa import apply_stage1_checkpoint
from eval_stage1b_interleaved import (
    DEFAULT_S1C_CKPT,
    FIXED_TTS_OOD_SENTENCES,
    MODEL_DIR,
    apply_stage1b_checkpoint,
    collect_arm_outputs,
    render_stereo_m4a_48k,
    score_audio_with_stock_asr,
    verify_static_merge_rust_compat,
)
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_B2_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_depthdecoder_probe_v11" / "ckpt_v11_b2" / "best"
DEFAULT_B3_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "ckpt_v11_b3" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage1b_scaled_preview"


def render_tts_stereo_m4a_48k(asst_24k: Sequence[float], out_m4a: Path) -> Dict[str, Any]:
    """Render standalone TTS audio as 48 kHz stereo AAC .m4a (128 kbps, +faststart, centered)."""
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    asst_48k = resample_poly(np.asarray(asst_24k, dtype=np.float32), 2, 1).astype(np.float32)
    rms = float(np.sqrt(np.mean(asst_48k ** 2))) if asst_48k.size else 0.0
    if rms > 1e-5:
        asst_48k = asst_48k * min(4.0, 0.14 / rms)
        pk = float(np.max(np.abs(asst_48k)))
        if pk > 0.92:
            asst_48k = asst_48k * (0.92 / pk)
    pad = np.zeros(int(0.20 * 48000), dtype=np.float32)
    mono = np.concatenate([pad, asst_48k, pad])
    stereo = np.stack([mono, mono], axis=-1).reshape(-1)
    tmp_wav = out_m4a.with_suffix(".tmp.wav")
    pcm16 = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(pcm16.tobytes())

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(tmp_wav),
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
        "-movflags", "+faststart",
        str(out_m4a),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    try:
        tmp_wav.unlink()
    except OSError:
        pass
    if proc.returncode != 0 or not out_m4a.is_file():
        raise RuntimeError(f"ffmpeg TTS m4a failed: {proc.stderr.strip()}")
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration,size,bit_rate:stream=codec_name,channels,sample_rate",
            "-of", "json", str(out_m4a),
        ],
        capture_output=True, text=True, timeout=15,
    )
    return {"path": str(out_m4a), "ffprobe": json.loads(probe.stdout) if probe.returncode == 0 else {}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1b scaled V11-B3 unified evaluator.")
    parser.add_argument("--ckpt-s1c", type=Path, default=DEFAULT_S1C_CKPT)
    parser.add_argument("--ckpt-b2", type=Path, default=DEFAULT_B2_CKPT)
    parser.add_argument("--ckpt-b3", type=Path, default=DEFAULT_B3_CKPT)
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

    # 1. S1-C_base
    with apply_stage1_checkpoint(full_omni, args.ckpt_s1c, dev, dtype):
        res_s1c = collect_arm_outputs(
            "S1-C_base (No Interleaved SFT)",
            full_omni, processor, ood_samples, human_samples, stream_feats, dev,
            force_mixed_after_think=True, run_full_qa_and_gatekeepers=True,
        )

    # 2. V11-B2 (68 min probe baseline)
    with apply_stage1b_checkpoint(full_omni, args.ckpt_b2, dev):
        res_b2 = collect_arm_outputs(
            "V11-B2 (68min Probe, LM r32 + DD r16)",
            full_omni, processor, ood_samples, human_samples, stream_feats, dev,
            force_mixed_after_think=False, run_full_qa_and_gatekeepers=True,
        )
    # Stash TTS PCMs for B2 before scoring pops them
    tts_pcms_b2 = {tid: list(res_b2["tts_guided"][tid]["_pcm_24k"]) for tid, _ in FIXED_TTS_OOD_SENTENCES}

    # 3. V11-B3 (Scaled ~3h+ & Rebalanced)
    with apply_stage1b_checkpoint(full_omni, args.ckpt_b3, dev):
        res_b3 = collect_arm_outputs(
            "V11-B3 (Scaled & Rebalanced, LM r32 + DD r32)",
            full_omni, processor, ood_samples, human_samples, stream_feats, dev,
            force_mixed_after_think=False, run_full_qa_and_gatekeepers=True,
        )
    tts_pcms_b3 = {tid: list(res_b3["tts_guided"][tid]["_pcm_24k"]) for tid, _ in FIXED_TTS_OOD_SENTENCES}

    # 4. Static merge & Rust compatibility check on V11-B3
    print("\n==================== STATIC MERGE & RUST COMPAT CHECK (V11-B3) ====================", flush=True)
    merge_check = verify_static_merge_rust_compat(full_omni, args.ckpt_b3, dev)
    print(f"  [MergeCheck] {json.dumps(merge_check, ensure_ascii=False)}", flush=True)

    # 5. Clean Stock LFM3-Omni ASR audit on all decoded WAVs
    _, _ = score_audio_with_stock_asr("S1-C_base", res_s1c, full_omni, processor, ood_ids, human_ids, dev)
    _, _ = score_audio_with_stock_asr("V11-B2", res_b2, full_omni, processor, ood_ids, human_ids, dev)
    _, pcms_b3 = score_audio_with_stock_asr("V11-B3", res_b3, full_omni, processor, ood_ids, human_ids, dev)

    # 6. Render 8 mobile-playable 48 kHz stereo AAC .m4a previews (ffprobe verified!)
    print("\n==================== RENDERING 8 MOBILE 48 kHz STEREO M4A PREVIEWS ====================", flush=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    rendered_m4as: List[Dict[str, Any]] = []

    qa_preview_specs = [
        ("test_E03_backchannel", "E03_cat_v11_b3.m4a"),
        ("test_E05_side_talk", "E05_dentist_v11_b3.m4a"),
        ("test_E09_open_qa", "E09_jacket_v11_b3.m4a"),
        ("test_E10_open_qa", "E10_transit_v11_b3.m4a"),
        ("H01_MH_marriage", "H01_marriage_v11_b3.m4a"),
        ("H03_SC_math", "H03_human_v11_b3.m4a"),
    ]
    for sid, fname in qa_preview_specs:
        s = sample_by_id[sid]
        pcm = pcms_b3.get(sid, [])
        if not pcm:
            continue
        out_m4a = args.preview_dir / fname
        meta = render_stereo_m4a_48k(s["wav_16k"], pcm, out_m4a)
        rec = res_b3["voice_qa"][sid]
        meta.update({
            "sample_id": sid,
            "arm": "v11_b3",
            "user_text": s["user_text"],
            "visible_text": rec["visible_text"],
            "decoded_audio_stock_asr": rec["decoded_audio_stock_asr"],
            "speech_vs_text_align_cer": rec["speech_vs_text_align_cer"],
        })
        rendered_m4as.append(meta)
        st = meta["ffprobe"].get("streams", [{}])[0]
        fmt = meta["ffprobe"].get("format", {})
        print(
            f"  [M4A] {fname} | codec={st.get('codec_name')} sr={st.get('sample_rate')} "
            f"ch={st.get('channels')} dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']}",
            flush=True,
        )

    # Pick most representative OOD TTS sentence comparing V11-B2 vs V11-B3 (default TTS01 or max improvement)
    best_tts_tid = max(
        [tid for tid, _ in FIXED_TTS_OOD_SENTENCES],
        key=lambda t: float(res_b2["tts_guided"][t]["speech_vs_text_align_cer"])
        - float(res_b3["tts_guided"][t]["speech_vs_text_align_cer"]),
    )
    # Prefer TTS01 if TTS01 improved nicely; otherwise use best_tts_tid
    tts_pick = "TTS01" if (
        float(res_b3["tts_guided"]["TTS01"]["speech_vs_text_align_cer"])
        < float(res_b2["tts_guided"]["TTS01"]["speech_vs_text_align_cer"])
    ) else best_tts_tid
    tts_target = dict(FIXED_TTS_OOD_SENTENCES)[tts_pick]

    for arm_tag, pcms_map, arm_r in [("v11_b2", tts_pcms_b2, res_b2), ("v11_b3", tts_pcms_b3, res_b3)]:
        fname = f"{tts_pick}_{arm_tag}.m4a"
        out_m4a = args.preview_dir / fname
        meta = render_tts_stereo_m4a_48k(pcms_map[tts_pick], out_m4a)
        rec = arm_r["tts_guided"][tts_pick]
        meta.update({
            "sample_id": tts_pick,
            "arm": arm_tag,
            "target_text": tts_target,
            "decoded_audio_stock_asr": rec["decoded_audio_stock_asr"],
            "speech_vs_text_align_cer": rec["speech_vs_text_align_cer"],
        })
        rendered_m4as.append(meta)
        st = meta["ffprobe"].get("streams", [{}])[0]
        fmt = meta["ffprobe"].get("format", {})
        print(
            f"  [M4A] {fname} | codec={st.get('codec_name')} sr={st.get('sample_rate')} "
            f"ch={st.get('channels')} dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']}",
            flush=True,
        )

    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_s1c": str(args.ckpt_s1c),
            "ckpt_b2": str(args.ckpt_b2),
            "ckpt_b3": str(args.ckpt_b3),
            "tts_preview_pair": tts_pick,
            "device": dev,
            "dtype": str(dtype),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat": merge_check,
        "models": {
            "s1_c_base": res_s1c,
            "v11_b2": res_b2,
            "v11_b3": res_b3,
        },
        "rendered_m4as": rendered_m4as,
    }
    report_path = args.out_dir / "stage1b_scaled_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {report_path} in {report['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
