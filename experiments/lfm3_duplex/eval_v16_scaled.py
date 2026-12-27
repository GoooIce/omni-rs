#!/usr/bin/env python3
"""Step 3: Stage-1b Unified 3-Seed Evaluation (V14c vs Arm A2 900-step vs V16-ArmA2-Scaled 3,000-step).

Evaluates `V16-ArmA2-Scaled/best` under identical paired 3-seed sampling
(`seed = 42, 43, 44`, `audio_temperature=0.4, audio_repetition_penalty=1.2, audio_repetition_window=64`,
greedy text), verifies 1:1 static merge Rust compatibility (`142 LM + 6 AP + 22 DD LoRA`,
`depth_embeddings max_abs_diff == 0.0`), saves seed=42 preview PCMs (`weather`, `TTS01`, `H01`),
and combines with identical-seed `V14c` & `Arm A2 (900-step)` baselines from `arma_eval_report.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_stage1b_interleaved import MODEL_DIR
from eval_v13a_midpoint import extract_pre_projector_stream_768
from eval_v16_arma import (
    apply_arma_checkpoint,
    collect_arm_3seed,
    score_arm_with_stock_asr,
    verify_arma_static_merge_rust_compat,
)
import run_diag as RD
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_SCALED_CKPT = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma2_scaled" / "ckpt_v16_scaled" / "best"
)
DEFAULT_PREV_REPORT = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma_zero_shift" / "arma_eval_report.json"
)
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma2_scaled"


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1b 3-seed comparison evaluator for V16-ArmA2-Scaled.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_SCALED_CKPT)
    parser.add_argument("--prev-report", type=Path, default=DEFAULT_PREV_REPORT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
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

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    stock_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}

    print("[Step3] Checking 1:1 Rust static merge compatibility on clean Stock weights...", flush=True)
    merge_audit = verify_arma_static_merge_rust_compat(full_omni, args.ckpt, stock_dd_ref, dev, dtype)
    print(f"  [MergeAudit] {json.dumps(merge_audit, ensure_ascii=False)}", flush=True)
    assert merge_audit["passed"], f"Static merge compatibility check FAILED: {merge_audit}"

    # Reload exact unmodified Stock DepthDecoder before eval to eliminate any 1-ULP unmerge residue
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in stock_dd_ref.items()}, strict=True
    )

    print("[Step3] Extracting 160ms streaming AudioEncoderStream features for 7 OOD + 3 Human...", flush=True)
    enc768_map = {
        s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype)
        for s in all_samples
    }

    with apply_arma_checkpoint(full_omni, args.ckpt, dev, dtype):
        scaled_raw = collect_arm_3seed(
            "v16_arma2_scaled", full_omni, processor, codec, ood_samples, human_samples, enc768_map, args.seeds, dev, dtype
        )

    # Restore exact Stock DepthDecoder before scoring with unmodified Stock ASR
    full_omni.model.depth_decoder.load_state_dict(
        {k: v.to(device=dev, dtype=dtype) for k, v in stock_dd_ref.items()}, strict=True
    )
    saved_pcms = score_arm_with_stock_asr(
        "v16_arma2_scaled", scaled_raw, full_omni, processor, ood_ids, human_ids, args.seeds, dev
    )

    # Save seed=42 PCMs needed for Step 5 previews (`weather`, `TTS01`, `H01`)
    pcm_pack = {
        "interleaved_weather": torch.tensor(saved_pcms.get("interleaved_weather", []), dtype=torch.float32),
        "interleaved_TTS01": torch.tensor(saved_pcms.get("interleaved_TTS01", []), dtype=torch.float32),
        "voice_qa_H01_MH_marriage": torch.tensor(saved_pcms.get("voice_qa_H01_MH_marriage", []), dtype=torch.float32),
    }
    torch.save(pcm_pack, args.out_dir / "v16_scaled_preview_pcms.pt")

    prev = json.loads(args.prev_report.read_text(encoding="utf-8")) if args.prev_report.is_file() else {}
    prev_arms = prev.get("arms", {})

    report: Dict[str, Any] = {
        "meta": {
            "ckpt": str(args.ckpt),
            "seeds": list(args.seeds),
            "sampling": {
                "audio_temperature": 0.4,
                "audio_repetition_penalty": 1.2,
                "audio_repetition_window": 64,
                "text_do_sample": False,
            },
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat": merge_audit,
        "comparison_summaries": {
            "stock": prev_arms.get("stock", {}).get("summary"),
            "v14c_champion": prev_arms.get("v14c", {}).get("summary"),
            "arm_a2_900step": prev_arms.get("arm_a2", {}).get("summary"),
            "v16_arma2_scaled_3000step": scaled_raw["summary"],
        },
        "v16_arma2_scaled": scaled_raw,
    }
    out_json = args.out_dir / "stage1b_eval_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Step3 DONE] Wrote {out_json} in {report['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
