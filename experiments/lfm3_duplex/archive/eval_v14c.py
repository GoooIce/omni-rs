#!/usr/bin/env python3
"""Unified 3-Way Evaluator & 4-Temp Sweep for V14c (Pure No-Think Closeout).

Compares on the locked benchmark (7 OOD E01-E10 + 3 Human H01-H03 + 5 fixed OOD TTS +
7 Pure-Text QA + 160 ms streaming ASR):
  - `V14b` (previous No-Think, T=0.4)
  - `V15`  (short `<think>` clarity record, T=0.2 & T=0.4)
  - `V14c` (clean No-Think closeout, 4-temperature sweep T = 0.0 / 0.2 / 0.4 / 0.6)

Verifies 1:1 Rust-compatible static merge (`142 LM + 6 AudioProjector + 64 DepthDecoder`, 0 OPF params)
and renders 8 `ffprobe`-verified 48 kHz stereo AAC `.m4a` previews (`E01`, `E02`, `E03`, `E04`, `E05`,
`E09`, `H01`, `H03`) at the optimal `V14c` temperature into:
`~/Library/Application Support/orca/chat-scratch/eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v14c_closeout_preview/`.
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
from eval_stage1_zh_qa import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT, classify_qa_response
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, MODEL_DIR, analyze_pcm_health, render_stereo_m4a_48k
from eval_v13 import collect_voice_arm, score_voice_arm_stock_asr, verify_v13_static_merge_rust_compat
from eval_v13a_midpoint import (
    apply_v13_checkpoint,
    extract_pre_projector_stream_768,
    run_nothink_audio_text_gen,
    run_nothink_text_qa,
)
from eval_v15 import (
    collect_v15_at_temp,
    run_fixed_tts_guided_temp,
    run_timed_voice_qa_temp,
    score_v15_temp_stock_asr,
)
from eval_zh_duplex import zh_cer
import local_hooks as LH
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V14B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "ckpt_v14b_final" / "best"
DEFAULT_V15_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15_short_think" / "ckpt_v15" / "best"
DEFAULT_V14C_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14c_nothink_closeout" / "ckpt_v14c" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14c_nothink_closeout"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v14c_closeout_preview"


def collect_nothink_at_temp(
    label: str,
    full_omni: Any,
    processor: Any,
    ood_samples: List[Dict[str, Any]],
    human_samples: List[Dict[str, Any]],
    enc768_map: Dict[str, torch.Tensor],
    dev: str,
    dtype: torch.dtype,
    *,
    audio_temperature: float,
    include_text_asr: bool,
) -> Dict[str, Any]:
    print(f"\n==================== COLLECTING {label} (No-Think, audio_temperature={audio_temperature}) ====================", flush=True)
    res: Dict[str, Any] = {"audio_temperature": audio_temperature, "text_qa": {}, "asr": {}, "voice_qa": {}, "tts_guided": {}}
    proj_feats = {
        sid: full_omni.model.audio_projector(enc.to(device=dev, dtype=dtype)).detach()
        for sid, enc in enc768_map.items()
    }

    if include_text_asr:
        for s in ood_samples:
            sid = s["sample_id"]
            txt = run_nothink_text_qa(full_omni, processor, s["user_text"], dev)
            ev = classify_qa_response(sid, s["user_text"], txt, s["gt_assistant_text"])
            res["text_qa"][sid] = {"tag": s["tag"], "user_text": s["user_text"], "response": txt, **ev}
        for s in ood_samples + human_samples:
            sid = s["sample_id"]
            hyp = run_nothink_audio_text_gen(full_omni, processor, s["wav_16k"], enc768_map[sid], ASR_SYSTEM_PROMPT, dev, dtype)["text"]
            res["asr"][sid] = {
                "tag": s["tag"],
                "kind": s["kind"],
                "user_text": s["user_text"],
                "stream_asr_hyp": hyp,
                "stream_asr_cer": round(zh_cer(s["user_text"], hyp), 4),
            }

    for s in ood_samples + human_samples:
        sid = s["sample_id"]
        gen = run_timed_voice_qa_temp(
            full_omni, processor, s["wav_16k"], proj_feats[sid], QA_SYSTEM_PROMPT, dev,
            enable_thinking=False, audio_temperature=audio_temperature,
        )
        pcm: List[float] = []
        if gen["frames"]:
            pcm, _ = LH.decode_liquid_codec_to_wav(gen["frames"], model_dir=str(MODEL_DIR), device=dev)
        health = analyze_pcm_health(pcm)
        qa_ev = classify_qa_response(sid, s["user_text"], gen["visible_text"], s["gt_assistant_text"])
        res["voice_qa"][sid] = {
            "tag": s["tag"],
            "kind": s["kind"],
            "user_text": s["user_text"],
            "think_text": "",
            "think_inner_tokens": 0,
            "visible_text": gen["visible_text"],
            "auto_mixed_start": gen["auto_mixed_start"],
            "pre_mixed_tokens": gen["pre_mixed_tokens"],
            "tokens_before_first_audio": gen["tokens_before_first_audio"],
            "ttfa_mixed_start_ms": gen["ttfa_mixed_start_ms"],
            "ttfa_first_audio_ms": gen["ttfa_first_audio_ms"],
            "total_gen_ms": gen["total_gen_ms"],
            "num_valid_frames": gen["num_valid_frames"],
            "hit_audio_eos": gen["hit_audio_eos"],
            "audio_health": health,
            **qa_ev,
            "_pcm_24k": pcm,
        }
        print(
            f"  [V14c T={audio_temperature} {s['tag']}] ttfa_mix={gen['ttfa_mixed_start_ms']}ms "
            f"ttfa_aud={gen['ttfa_first_audio_ms']}ms frames={gen['num_valid_frames']}({health['dur_s']}s) "
            f"mix={gen['auto_mixed_start']} rule={qa_ev['on_topic_direct_zh']} | A={gen['visible_text'][:70]}",
            flush=True,
        )

    for tid, sent in FIXED_TTS_OOD_SENTENCES:
        gg = run_fixed_tts_guided_temp(full_omni, processor, sent, dev, audio_temperature=audio_temperature)
        pg = LH.decode_liquid_codec_to_wav(gg["frames"], model_dir=str(MODEL_DIR), device=dev)[0] if gg["frames"] else []
        res["tts_guided"][tid] = {
            "target_text": sent,
            "num_valid_frames": gg["num_valid_frames"],
            "hit_audio_eos": gg["hit_audio_eos"],
            "audio_health": analyze_pcm_health(pg),
            "_pcm_24k": pg,
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified 3-Way Evaluator & 4-Temp Sweep for V14c Closeout.")
    parser.add_argument("--ckpt-v14b", type=Path, default=DEFAULT_V14B_CKPT)
    parser.add_argument("--ckpt-v15", type=Path, default=DEFAULT_V15_CKPT)
    parser.add_argument("--ckpt-v14c", type=Path, default=DEFAULT_V14C_CKPT)
    parser.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6])
    parser.add_argument("--v15-temps", type=float, nargs="+", default=[0.2, 0.4])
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

    # 1. Baseline V14b (previous No-Think, T=0.4)
    with apply_v13_checkpoint(full_omni, args.ckpt_v14b, dev, dtype):
        res_v14b = collect_voice_arm("V14b (Old No-Think)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=False)

    # 2. Baseline V15 (Short <think> clarity reference, T=0.2 & T=0.4)
    v15_by_t: Dict[str, Dict[str, Any]] = {}
    with apply_v13_checkpoint(full_omni, args.ckpt_v15, dev, dtype):
        for i, temp in enumerate(args.v15_temps):
            tkey = f"T={temp:.1f}"
            v15_by_t[tkey] = collect_v15_at_temp(
                f"V15 ({tkey})", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype,
                audio_temperature=temp, include_text_asr=(i == 0),
            )

    # 3. Candidate V14c (Pure No-Think Closeout) across ALL 4 temperatures: 0.0 / 0.2 / 0.4 / 0.6
    v14c_by_t: Dict[str, Dict[str, Any]] = {}
    with apply_v13_checkpoint(full_omni, args.ckpt_v14c, dev, dtype):
        for i, temp in enumerate(args.temps):
            tkey = f"T={temp:.1f}"
            v14c_by_t[tkey] = collect_nothink_at_temp(
                f"V14c ({tkey})", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype,
                audio_temperature=temp, include_text_asr=(i == 0),
            )

    print("\n==================== STATIC MERGE & RUST COMPAT CHECK (V14c) ====================", flush=True)
    merge_v14c = verify_v13_static_merge_rust_compat(full_omni, args.ckpt_v14c, dev, dtype)
    print(f"  [MergeCheck V14c] {json.dumps(merge_v14c, ensure_ascii=False)}", flush=True)

    # 4. Stock ASR scoring across all arms & temperatures
    score_voice_arm_stock_asr("V14b", res_v14b, full_omni, processor, ood_ids, human_ids, dev)

    v15_first = f"T={args.v15_temps[0]:.1f}"
    for tkey, rt in v15_by_t.items():
        score_v15_temp_stock_asr(
            f"V15 {tkey}", rt, full_omni, processor, ood_ids, human_ids, dev,
            shared_text_qa=v15_by_t[v15_first]["text_qa"], shared_asr=v15_by_t[v15_first]["asr"],
        )

    v14c_first = f"T={args.temps[0]:.1f}"
    v14c_pcms: Dict[str, Tuple[Dict[str, List[float]], Dict[str, List[float]]]] = {}
    for tkey, rt in v14c_by_t.items():
        _, qpcms, tpcms = score_v15_temp_stock_asr(
            f"V14c {tkey}", rt, full_omni, processor, ood_ids, human_ids, dev,
            shared_text_qa=v14c_by_t[v14c_first]["text_qa"], shared_asr=v14c_by_t[v14c_first]["asr"],
        )
        v14c_pcms[tkey] = (qpcms, tpcms)

    # Select optimal V14c temperature (zero gibberish first, then combined 0.60*All-10 + 0.40*TTS5 align_cer)
    best_tkey = min(
        v14c_by_t.keys(),
        key=lambda k: (
            v14c_by_t[k]["summary"]["all10_voice_qa_gibberish_count"] + v14c_by_t[k]["summary"]["tts_gibberish_count"],
            0.60 * v14c_by_t[k]["summary"]["all10_voice_qa_align_cer_mean"]
            + 0.40 * v14c_by_t[k]["summary"]["tts_guided_align_cer_mean"],
        ),
    )
    print(f"\n[V14c Optimal Temp] {best_tkey}: {json.dumps(v14c_by_t[best_tkey]['summary'], ensure_ascii=False)}", flush=True)

    # 5. Render 8 mobile-playable 48 kHz stereo AAC .m4a previews (E01, E02, E03, E04, E05, E09, H01, H03)
    print(f"\n==================== RENDERING 8 MOBILE M4A PREVIEWS (V14c {best_tkey}) ====================", flush=True)
    best_res = v14c_by_t[best_tkey]
    best_qa_pcms, _ = v14c_pcms[best_tkey]
    rendered: List[Dict[str, Any]] = []
    qa_renders = [
        ("E01_flight_v14c.m4a", "test_E01_barge_in"),
        ("E02_night_v14c.m4a", "test_E02_barge_in"),
        ("E03_cat_v14c.m4a", "test_E03_backchannel"),
        ("E04_coffee_v14c.m4a", "test_E04_backchannel"),
        ("E05_dentist_v14c.m4a", "test_E05_side_talk"),
        ("E09_jacket_v14c.m4a", "test_E09_open_qa"),
        ("H01_marriage_v14c.m4a", "H01_MH_marriage"),
        ("H03_human_v14c.m4a", "H03_SC_math"),
    ]
    for fn, sid in qa_renders:
        out_m4a = args.preview_dir / fn
        meta = render_stereo_m4a_48k(sample_by_id[sid]["wav_16k"], best_qa_pcms[sid], out_m4a)
        rec = best_res["voice_qa"][sid]
        meta.update({
            "sample_id": sid,
            "arm": f"v14c_{best_tkey}",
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
            f"dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']}",
            flush=True,
        )

    v14c_cfg = json.loads((args.ckpt_v14c / "v13_config.json").read_text(encoding="utf-8"))
    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_v14b": str(args.ckpt_v14b),
            "ckpt_v15": str(args.ckpt_v15),
            "ckpt_v14c": str(args.ckpt_v14c),
            "best_audio_temperature_key": best_tkey,
            "device": dev,
            "dtype": str(dtype),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat_v14c": merge_v14c,
        "v14c_opf_geometry_audit": v14c_cfg.get("opf_geometry_audit"),
        "models": {
            "v14b": res_v14b,
            "v15_by_temp": v15_by_t,
            "v14c_by_temp": v14c_by_t,
        },
        "rendered_m4as": rendered,
    }
    out_json = args.out_dir / "v14c_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {out_json} in {round(time.perf_counter() - t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
