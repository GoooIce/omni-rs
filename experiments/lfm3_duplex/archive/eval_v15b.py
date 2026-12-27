#!/usr/bin/env python3
"""Unified 3-Way Evaluator for V15b: `V14b` (No-Think) vs `V15` (Head+Tail `<think>`) vs `V15b` (Entity+Intent `<think>`).

Evaluates at BOTH `audio_temperature = 0.2` and `0.4` on the locked benchmark (7 OOD E01-E10 +
3 Human H01-H03 + 5 fixed OOD TTS + 7 Pure-Text QA + 160 ms streaming ASR), verifies 1:1 Rust-compatible
static merge (`142 LM + 6 AudioProjector + 64 DepthDecoder`, 0 OPF runtime params), and renders 8
`ffprobe`-verified 48 kHz stereo AAC `.m4a` previews (`E01`, `E02`, `E03`, `E04`, `E05`, `E09`, `H01`, `H03`)
into `~/Library/Application Support/orca/chat-scratch/eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v15b_preview/`.
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_diag as RD
from eval_stage1b_interleaved import MODEL_DIR, render_stereo_m4a_48k
from eval_v13 import collect_voice_arm, score_voice_arm_stock_asr, verify_v13_static_merge_rust_compat
from eval_v13a_midpoint import apply_v13_checkpoint, extract_pre_projector_stream_768
from eval_v15 import collect_v15_at_temp, score_v15_temp_stock_asr
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V14B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "ckpt_v14b_final" / "best"
DEFAULT_V15_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15_short_think" / "ckpt_v15" / "best"
DEFAULT_V15B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15b_entity_think" / "ckpt_v15b" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15b_entity_think"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v15b_preview"


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified 3-Way Evaluator for V15b (V14b vs V15 vs V15b at T=0.2 & 0.4).")
    parser.add_argument("--ckpt-v14b", type=Path, default=DEFAULT_V14B_CKPT)
    parser.add_argument("--ckpt-v15", type=Path, default=DEFAULT_V15_CKPT)
    parser.add_argument("--ckpt-v15b", type=Path, default=DEFAULT_V15B_CKPT)
    parser.add_argument("--temps", type=float, nargs="+", default=[0.2, 0.4])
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

    print("[Init] Extracting pre-projector [T, 768] 160 ms AudioEncoderStream features...", flush=True)
    enc768_map = {s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype) for s in all_samples}

    # 1. Baseline V14b (No-Think, T=0.4)
    with apply_v13_checkpoint(full_omni, args.ckpt_v14b, dev, dtype):
        res_v14b = collect_voice_arm("V14b (No-Think)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=False)

    # 2. Baseline V15 (Head+Tail <think>) at T=0.2 & T=0.4
    v15_by_t: Dict[str, Dict[str, Any]] = {}
    with apply_v13_checkpoint(full_omni, args.ckpt_v15, dev, dtype):
        for i, temp in enumerate(args.temps):
            tkey = f"T={temp:.1f}"
            v15_by_t[tkey] = collect_v15_at_temp(
                f"V15 ({tkey})", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype,
                audio_temperature=temp, include_text_asr=(i == 0),
            )

    # 3. Candidate V15b (Entity+Intent <think>) at T=0.2 & T=0.4
    v15b_by_t: Dict[str, Dict[str, Any]] = {}
    with apply_v13_checkpoint(full_omni, args.ckpt_v15b, dev, dtype):
        for i, temp in enumerate(args.temps):
            tkey = f"T={temp:.1f}"
            v15b_by_t[tkey] = collect_v15_at_temp(
                f"V15b ({tkey})", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype,
                audio_temperature=temp, include_text_asr=(i == 0),
            )

    print("\n==================== STATIC MERGE & RUST COMPAT CHECK (V15b) ====================", flush=True)
    merge_v15b = verify_v13_static_merge_rust_compat(full_omni, args.ckpt_v15b, dev, dtype)
    print(f"  [MergeCheck V15b] {json.dumps(merge_v15b, ensure_ascii=False)}", flush=True)

    # 4. Stock ASR scoring across all arms & temperatures
    score_voice_arm_stock_asr("V14b", res_v14b, full_omni, processor, ood_ids, human_ids, dev)

    first_k = f"T={args.temps[0]:.1f}"
    for tkey, rt in v15_by_t.items():
        score_v15_temp_stock_asr(
            f"V15 {tkey}", rt, full_omni, processor, ood_ids, human_ids, dev,
            shared_text_qa=v15_by_t[first_k]["text_qa"], shared_asr=v15_by_t[first_k]["asr"],
        )

    v15b_pcms: Dict[str, Tuple[Dict[str, List[float]], Dict[str, List[float]]]] = {}
    for tkey, rt in v15b_by_t.items():
        _, qpcms, tpcms = score_v15_temp_stock_asr(
            f"V15b {tkey}", rt, full_omni, processor, ood_ids, human_ids, dev,
            shared_text_qa=v15b_by_t[first_k]["text_qa"], shared_asr=v15b_by_t[first_k]["asr"],
        )
        v15b_pcms[tkey] = (qpcms, tpcms)

    # Select optimal V15b temperature for the 8 QA previews (prefer lowest All-10 QA align_cer with 0 gibberish)
    best_tkey = min(
        v15b_by_t.keys(),
        key=lambda k: (
            v15b_by_t[k]["summary"]["all10_voice_qa_gibberish_count"] + v15b_by_t[k]["summary"]["tts_gibberish_count"],
            v15b_by_t[k]["summary"]["all10_voice_qa_align_cer_mean"],
            v15b_by_t[k]["summary"]["tts_guided_align_cer_mean"],
        ),
    )
    print(f"\n[V15b Best Preview Temp] {best_tkey}: {json.dumps(v15b_by_t[best_tkey]['summary'], ensure_ascii=False)}", flush=True)

    # 5. Render 8 mobile-playable 48 kHz stereo AAC .m4a previews (E01, E02, E03, E04, E05, E09, H01, H03!)
    print(f"\n==================== RENDERING 8 MOBILE M4A PREVIEWS (V15b {best_tkey}) ====================", flush=True)
    best_res = v15b_by_t[best_tkey]
    best_qa_pcms, _ = v15b_pcms[best_tkey]
    rendered: List[Dict[str, Any]] = []
    qa_renders = [
        ("E01_flight_v15b.m4a", "test_E01_barge_in"),
        ("E02_night_v15b.m4a", "test_E02_barge_in"),
        ("E03_cat_v15b.m4a", "test_E03_backchannel"),
        ("E04_coffee_v15b.m4a", "test_E04_backchannel"),
        ("E05_dentist_v15b.m4a", "test_E05_side_talk"),
        ("E09_jacket_v15b.m4a", "test_E09_open_qa"),
        ("H01_marriage_v15b.m4a", "H01_MH_marriage"),
        ("H03_human_v15b.m4a", "H03_SC_math"),
    ]
    for fn, sid in qa_renders:
        out_m4a = args.preview_dir / fn
        meta = render_stereo_m4a_48k(sample_by_id[sid]["wav_16k"], best_qa_pcms[sid], out_m4a)
        rec = best_res["voice_qa"][sid]
        meta.update({
            "sample_id": sid,
            "arm": f"v15b_{best_tkey}",
            "think_text": rec["think_text"],
            "think_inner_tokens": rec["think_inner_tokens"],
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
            f"  [M4A] {fn} | codec={st.get('codec_name')} sr={st.get('sample_rate')} ch={st.get('channels')} "
            f"dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']} thk={rec['think_text']}",
            flush=True,
        )

    v15b_cfg = json.loads((args.ckpt_v15b / "v13_config.json").read_text(encoding="utf-8"))
    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_v14b": str(args.ckpt_v14b),
            "ckpt_v15": str(args.ckpt_v15),
            "ckpt_v15b": str(args.ckpt_v15b),
            "best_preview_temp_key": best_tkey,
            "device": dev,
            "dtype": str(dtype),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat_v15b": merge_v15b,
        "v15b_entity_think_train_token_stats": v15b_cfg.get("entity_think_token_stats"),
        "v15b_opf_geometry_audit": v15b_cfg.get("opf_geometry_audit"),
        "models": {
            "v14b": res_v14b,
            "v15_by_temp": v15_by_t,
            "v15b_by_temp": v15b_by_t,
        },
        "rendered_m4as": rendered,
    }
    out_json = args.out_dir / "v15b_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {out_json} in {round(time.perf_counter() - t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
