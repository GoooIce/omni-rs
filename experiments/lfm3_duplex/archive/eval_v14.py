#!/usr/bin/env python3
"""Unified Evaluator for V14 Route A:
  - `--midpoint-v14a`: fast midpoint evaluation of `ckpt_v14a/best` (frozen `V13a-v2` LM + aligned
    `83.90M DepthDecoder`: verifies zero LM/E09 drift + pure DepthDecoder pronunciation gain on
    5 fixed OOD TTS AND `<|mixed_start|>`-prompted 10-item voice QA!).
  - Full 5-way comparison: `V11-B4b` (With-Think) vs `V12-B` vs `V13b` vs `V14a` vs `V14b` on locked
    7 OOD + 3 Human + 5 fixed OOD TTS + 7 pure-text QA + 160 ms streaming ASR + OPF geometry audit +
    `142 LM + 6 AudioProjector + 64 DepthDecoder` 1:1 Rust-compatible static merge check +
    8 `ffprobe`-verified 48 kHz stereo AAC `.m4a` previews in `stage1b_v14_route_a_preview/`.
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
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
    _extract_valid_frames,
    analyze_pcm_health,
    render_stereo_m4a_48k,
    run_fixed_tts_free,
    run_fixed_tts_text_guided,
)
from eval_stage1b_scaled import render_tts_stereo_m4a_48k
from eval_v13 import collect_voice_arm, score_voice_arm_stock_asr, verify_v13_static_merge_rust_compat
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
DEFAULT_V13B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13b" / "best"
DEFAULT_V14A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "ckpt_v14a" / "best"
DEFAULT_V14B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "ckpt_v14b" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v14_route_a_preview"


@torch.no_grad()
def run_mixed_prompted_voice_qa(
    full_omni: Any,
    processor: Any,
    wav_16k: np.ndarray,
    f_proj: torch.Tensor,
    sys_prompt: str,
    device: str,
    max_new_tokens: int = 640,
) -> Dict[str, Any]:
    """Prompt No-Think frozen-LM model with explicit `<|mixed_start|>` so pure DepthDecoder alignment can be audited."""
    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "audio", "audio": np.asarray(wav_16k, dtype=np.float32)}]},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
    )
    audio_tok_id = int(full_omni.config.audio_token_id)
    mixed_start_id = int(full_omni.config.mixed_start_token_id)
    eos_code = int(full_omni.config.audio_eos_code)

    ids_1d = batch["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
    n_tok = int(f_proj.shape[0])
    # Append `<|mixed_start|>` at the prompt boundary so frozen V13a-v2 LM generates interleaved speech!
    new_ids = ids_1d[: pos[0]] + [audio_tok_id] * n_tok + ids_1d[pos[-1] + 1 :] + [mixed_start_id]
    batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    plen = int(batch["input_ids"].shape[1])

    orig_fn = full_omni.model.get_audio_features
    full_omni.model.get_audio_features = lambda input_features, feature_attention_mask: f_proj
    try:
        torch.manual_seed(20261224)
        out = full_omni.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            generation_mode=None,
            do_sample=False,
            audio_temperature=0.4,
            audio_repetition_penalty=1.2,
            return_audio_eos=True,
        )
    finally:
        full_omni.model.get_audio_features = orig_fn

    gen_ids = out.sequences[0, plen : int(out.sequence_lengths[0])].tolist()
    vis_txt = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).replace("<think>", "").replace("</think>", "").strip()
    frames, hit_eos = _extract_valid_frames(out, eos_code)
    return {
        "visible_text": vis_txt,
        "num_valid_frames": len(frames),
        "hit_audio_eos": hit_eos,
        "frames": frames,
    }


def eval_v14a_arm(
    full_omni: Any,
    processor: Any,
    ckpt_v14a: Path,
    ood_samples: List[Dict[str, Any]],
    human_samples: List[Dict[str, Any]],
    enc768_map: Dict[str, torch.Tensor],
    dev: str,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Collect V14a outputs: verifies frozen-LM zero drift + pure DepthDecoder pronunciation on TTS & prompted QA."""
    print("\n==================== COLLECTING V14a (Frozen V13a-v2 LM + Full DepthDecoder) ====================", flush=True)
    res: Dict[str, Any] = {"text_qa": {}, "asr": {}, "voice_qa_prompted": {}, "tts_free": {}, "tts_guided": {}}
    with apply_v13_checkpoint(full_omni, ckpt_v14a, dev, dtype):
        proj_feats = {
            sid: full_omni.model.audio_projector(enc.to(device=dev, dtype=dtype)).detach()
            for sid, enc in enc768_map.items()
        }
        for s in ood_samples:
            sid = s["sample_id"]
            txt = run_nothink_text_qa(full_omni, processor, s["user_text"], dev)
            ev = classify_qa_response(sid, s["user_text"], txt, s["gt_assistant_text"])
            res["text_qa"][sid] = {"tag": s["tag"], "response": txt, **ev}

        for s in ood_samples + human_samples:
            sid = s["sample_id"]
            hyp = run_nothink_audio_text_gen(full_omni, processor, s["wav_16k"], enc768_map[sid], ASR_SYSTEM_PROMPT, dev, dtype)["text"]
            res["asr"][sid] = {"tag": s["tag"], "stream_asr_hyp": hyp, "stream_asr_cer": round(zh_cer(s["user_text"], hyp), 4)}

        for s in ood_samples + human_samples:
            sid = s["sample_id"]
            gen = run_mixed_prompted_voice_qa(full_omni, processor, s["wav_16k"], proj_feats[sid], QA_SYSTEM_PROMPT, dev)
            pcm: List[float] = []
            if gen["frames"]:
                pcm, _ = LH.decode_liquid_codec_to_wav(gen["frames"], model_dir=str(MODEL_DIR), device=dev)
            qa_ev = classify_qa_response(sid, s["user_text"], gen["visible_text"], s["gt_assistant_text"])
            res["voice_qa_prompted"][sid] = {
                "tag": s["tag"],
                "kind": s["kind"],
                "user_text": s["user_text"],
                "visible_text": gen["visible_text"],
                "num_valid_frames": gen["num_valid_frames"],
                "hit_audio_eos": gen["hit_audio_eos"],
                "audio_health": analyze_pcm_health(pcm),
                **qa_ev,
                "_pcm_24k": pcm,
            }

        for tid, sent in FIXED_TTS_OOD_SENTENCES:
            gf = run_fixed_tts_free(full_omni, processor, sent, dev)
            pf = LH.decode_liquid_codec_to_wav(gf["frames"], model_dir=str(MODEL_DIR), device=dev)[0] if gf["frames"] else []
            res["tts_free"][tid] = {"target_text": sent, "num_valid_frames": gf["num_valid_frames"], "_pcm_24k": pf}

            gg = run_fixed_tts_text_guided(full_omni, processor, sent, dev)
            pg = LH.decode_liquid_codec_to_wav(gg["frames"], model_dir=str(MODEL_DIR), device=dev)[0] if gg["frames"] else []
            res["tts_guided"][tid] = {"target_text": sent, "num_valid_frames": gg["num_valid_frames"], "_pcm_24k": pg}

    # Stock ASR audit (full_omni is cleanly back to Stock!)
    ood_ids = [s["sample_id"] for s in ood_samples]
    human_ids = [s["sample_id"] for s in human_samples]
    all_ids = ood_ids + human_ids

    def _audit(pcm: List[float], ref: str) -> Dict[str, Any]:
        if not pcm or len(pcm) < 1200:
            return {"decoded_audio_stock_asr": "", "speech_vs_text_align_cer": 1.0, "is_english_or_gibberish": True}
        hyp = RD.run_audio_text_gen(full_omni, processor, np.asarray(LH.resample_24k_to_16k(pcm), dtype=np.float32), ASR_SYSTEM_PROMPT, dev)
        cer = round(zh_cer(ref, hyp), 4) if ref else 1.0
        gib = (len(hyp.strip()) < 3) or (_ascii_alpha_ratio(hyp) > 0.35 and _cjk_ratio(hyp) < 0.40) or (cer >= 0.70)
        return {"decoded_audio_stock_asr": hyp, "speech_vs_text_align_cer": cer, "is_english_or_gibberish": bool(gib)}

    for sid, rec in res["voice_qa_prompted"].items():
        aud = _audit(rec.pop("_pcm_24k"), rec["visible_text"])
        rec.update(aud)
        print(
            f"  [V14a-Prompted {rec['tag']}] align_cer={aud['speech_vs_text_align_cer']:.4f} frames={rec['num_valid_frames']} "
            f"rule={rec['on_topic_direct_zh']}\n    TXT: {rec['visible_text']}\n    ASR: {aud['decoded_audio_stock_asr']}",
            flush=True,
        )
    for tid, rec in res["tts_free"].items():
        rec.update(_audit(rec.pop("_pcm_24k"), rec["target_text"]))
    for tid, rec in res["tts_guided"].items():
        aud = _audit(rec.pop("_pcm_24k"), rec["target_text"])
        rec.update(aud)
        print(f"  [V14a TTS {tid}] align_cer={aud['speech_vs_text_align_cer']:.4f} | ASR={aud['decoded_audio_stock_asr']}", flush=True)

    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    res["summary"] = {
        "note": "LM+AudioProjector 100% frozen from V13a-v2; voice_qa prompted with explicit <|mixed_start|> to audit pure DepthDecoder alignment",
        "tts_free_align_cer_mean": _m([res["tts_free"][t]["speech_vs_text_align_cer"] for t, _ in FIXED_TTS_OOD_SENTENCES]),
        "tts_guided_align_cer_mean": _m([res["tts_guided"][t]["speech_vs_text_align_cer"] for t, _ in FIXED_TTS_OOD_SENTENCES]),
        "tts_gibberish_count": sum(1 for t, _ in FIXED_TTS_OOD_SENTENCES if res["tts_guided"][t]["is_english_or_gibberish"]),
        "prompted_ood_qa_align_cer_mean": _m([res["voice_qa_prompted"][i]["speech_vs_text_align_cer"] for i in ood_ids]),
        "prompted_human_qa_align_cer_mean": _m([res["voice_qa_prompted"][i]["speech_vs_text_align_cer"] for i in human_ids]),
        "prompted_all10_qa_align_cer_mean": _m([res["voice_qa_prompted"][i]["speech_vs_text_align_cer"] for i in all_ids]),
        "prompted_all10_gibberish_count": sum(1 for i in all_ids if res["voice_qa_prompted"][i]["is_english_or_gibberish"]),
        "ood_rule_direct_zh": sum(1 for i in ood_ids if res["voice_qa_prompted"][i]["on_topic_direct_zh"]),
        "human_rule_direct_zh": sum(1 for i in human_ids if res["voice_qa_prompted"][i]["on_topic_direct_zh"]),
        "text_qa_gatekeeper_direct_zh": sum(1 for i in ood_ids if res["text_qa"][i]["on_topic_direct_zh"]),
        "e09_stream_asr_cer": res["asr"]["test_E09_open_qa"]["stream_asr_cer"],
        "e09_stream_asr_hyp": res["asr"]["test_E09_open_qa"]["stream_asr_hyp"],
        "ood_stream_asr_cer_non_e09": _m([res["asr"][i]["stream_asr_cer"] for i in ood_ids if i != "test_E09_open_qa"]),
        "human_stream_asr_cer_mean": _m([res["asr"][i]["stream_asr_cer"] for i in human_ids]),
    }
    print(f"  [SUMMARY V14a] {json.dumps(res['summary'], ensure_ascii=False)}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="V14 Route A Midpoint & Unified 5-Way Evaluator.")
    parser.add_argument("--midpoint-v14a", action="store_true")
    parser.add_argument("--ckpt-b4b", type=Path, default=DEFAULT_B4B_CKPT)
    parser.add_argument("--ckpt-v12b", type=Path, default=DEFAULT_V12B_CKPT)
    parser.add_argument("--ckpt-v13b", type=Path, default=DEFAULT_V13B_CKPT)
    parser.add_argument("--ckpt-v14a", type=Path, default=DEFAULT_V14A_CKPT)
    parser.add_argument("--ckpt-v14b", type=Path, default=DEFAULT_V14B_CKPT)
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

    print("[Init] Extracting pre-projector [T, 768] 160 ms AudioEncoderStream features...", flush=True)
    enc768_map = {s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype) for s in all_samples}

    res_v14a = eval_v14a_arm(full_omni, processor, args.ckpt_v14a, ood_samples, human_samples, enc768_map, dev, dtype)
    if args.midpoint_v14a:
        out_mid = args.out_dir / "v14a_midpoint_report.json"
        out_mid.write_text(json.dumps({"elapsed_sec": round(time.perf_counter() - t0, 2), "v14a": res_v14a}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n[Done] Wrote V14a midpoint report to {out_mid}", flush=True)
        return

    args.preview_dir.mkdir(parents=True, exist_ok=True)

    with apply_v13_checkpoint(full_omni, args.ckpt_b4b, dev, dtype):
        res_b4b = collect_voice_arm("V11-B4b (With-Think)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=True)
    with apply_v13_checkpoint(full_omni, args.ckpt_v12b, dev, dtype):
        res_v12b = collect_voice_arm("V12-B (613-item No-Think+OPF)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=False)
    with apply_v13_checkpoint(full_omni, args.ckpt_v13b, dev, dtype):
        res_v13b = collect_voice_arm("V13b (5.58k+613 Voice)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=False)
    with apply_v13_checkpoint(full_omni, args.ckpt_v14b, dev, dtype):
        res_v14b = collect_voice_arm("V14b (Route A Scaled Open-Domain)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=False)

    print("\n==================== STATIC MERGE & RUST COMPAT CHECK (V14b) ====================", flush=True)
    merge_v14b = verify_v13_static_merge_rust_compat(full_omni, args.ckpt_v14b, dev, dtype)
    print(f"  [MergeCheck V14b] {json.dumps(merge_v14b, ensure_ascii=False)}", flush=True)

    _, qa_pcms_b4b, _ = score_voice_arm_stock_asr("V11-B4b", res_b4b, full_omni, processor, ood_ids, human_ids, dev)
    _, qa_pcms_v12b, _ = score_voice_arm_stock_asr("V12-B", res_v12b, full_omni, processor, ood_ids, human_ids, dev)
    _, qa_pcms_v13b, _ = score_voice_arm_stock_asr("V13b", res_v13b, full_omni, processor, ood_ids, human_ids, dev)
    _, qa_pcms_v14b, tts_pcms_v14b = score_voice_arm_stock_asr("V14b", res_v14b, full_omni, processor, ood_ids, human_ids, dev)

    # Render 8 mobile-playable 48 kHz stereo AAC .m4a previews
    print("\n==================== RENDERING 8 MOBILE 48 kHz STEREO M4A PREVIEWS ====================", flush=True)
    rendered: List[Dict[str, Any]] = []
    qa_renders = [
        ("E03_cat_v14b.m4a", "test_E03_backchannel", "v14b", res_v14b, qa_pcms_v14b),
        ("E05_dentist_v14b.m4a", "test_E05_side_talk", "v14b", res_v14b, qa_pcms_v14b),
        ("E09_jacket_v14b.m4a", "test_E09_open_qa", "v14b", res_v14b, qa_pcms_v14b),
        ("E10_transit_v14b.m4a", "test_E10_open_qa", "v14b", res_v14b, qa_pcms_v14b),
        ("H01_marriage_v14b.m4a", "H01_MH_marriage", "v14b", res_v14b, qa_pcms_v14b),
        ("H03_human_v14b.m4a", "H03_SC_math", "v14b", res_v14b, qa_pcms_v14b),
        ("E03_cat_v13b_ref.m4a", "test_E03_backchannel", "v13b", res_v13b, qa_pcms_v13b),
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

    tts_tid = "TTS04"
    out_tts_m4a = args.preview_dir / f"{tts_tid}_v14b.m4a"
    meta_tts = render_tts_stereo_m4a_48k(tts_pcms_v14b[tts_tid], out_tts_m4a)
    rec_tts = res_v14b["tts_guided"][tts_tid]
    meta_tts.update({
        "sample_id": tts_tid,
        "arm": "v14b",
        "target_text": rec_tts["target_text"],
        "decoded_audio_stock_asr": rec_tts["decoded_audio_stock_asr"],
        "speech_vs_text_align_cer": rec_tts["speech_vs_text_align_cer"],
    })
    rendered.append(meta_tts)
    st = meta_tts["ffprobe"].get("streams", [{}])[0]
    fmt = meta_tts["ffprobe"].get("format", {})
    print(
        f"  [M4A] {tts_tid}_v14b.m4a (v14b) | codec={st.get('codec_name')} sr={st.get('sample_rate')} ch={st.get('channels')} "
        f"dur={fmt.get('duration')}s align_cer={rec_tts['speech_vs_text_align_cer']}",
        flush=True,
    )

    v14b_cfg = json.loads((args.ckpt_v14b / "v13_config.json").read_text(encoding="utf-8"))
    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_b4b": str(args.ckpt_b4b),
            "ckpt_v12b": str(args.ckpt_v12b),
            "ckpt_v13b": str(args.ckpt_v13b),
            "ckpt_v14a": str(args.ckpt_v14a),
            "ckpt_v14b": str(args.ckpt_v14b),
            "device": dev,
            "dtype": str(dtype),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat_v14b": merge_v14b,
        "v14b_opf_geometry_audit": v14b_cfg.get("opf_geometry_audit"),
        "models": {
            "v11_b4b": res_b4b,
            "v12_b": res_v12b,
            "v13b": res_v13b,
            "v14a": res_v14a,
            "v14b": res_v14b,
        },
        "rendered_m4as": rendered,
    }
    out_json = args.out_dir / "v14_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {out_json} in {round(time.perf_counter() - t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
