#!/usr/bin/env python3
"""Unified 3-way evaluator for V12: `V11-B4b` (With-Think) vs `V12-A` (No-Think) vs `V12-B` (No-Think + JEPA-OPF).

Measures:
  1. Exact wall-clock TTFA (via LogitsProcessor timestamp hook) & pre-`<|mixed_start|>` token savings
  2. Locked 7 OOD (`E01-E10`) + 3 real human (`H01-H03`) continuous 160 ms Chinese voice QA
     (verbatim replies, Stock ASR back-transcriptions, `speech_vs_text_align_cer`, 0-frame/gibberish)
  3. 5 fixed OOD Chinese TTS (`TTS01-TTS05`) Mode A & Mode B `align_cer`
  4. Gatekeepers: pure-text QA (`/7`), continuous 160 ms streaming ASR (`E09`, non-`E09`, `H01-H03`)
  5. OPF orthogonality & effective rank audit from `V12-B/best`
  6. 1:1 static merge & Rust zero-change compatibility verification (`142` LM + `64` full `DepthDecoder`,
     0 OPF runtime params)
  7. 8 mobile-playable 48 kHz stereo AAC `.m4a` comparison previews (`ffprobe` verified).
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
    _split_think_answer,
    classify_qa_response,
    run_audio_with_sep_probe,
)
from eval_stage1b_interleaved import (
    FIXED_TTS_OOD_SENTENCES,
    MODEL_DIR,
    TTS_INTERLEAVED_ZH_SYS,
    _extract_valid_frames,
    analyze_pcm_health,
    render_stereo_m4a_48k,
    run_fixed_tts_free,
    run_fixed_tts_text_guided,
)
from eval_stage1b_scaled import render_tts_stereo_m4a_48k
from eval_stage1b_v11_b4 import apply_v11_b4_checkpoint, verify_v4_static_merge_rust_compat
from eval_zh_duplex import zh_cer
import local_hooks as LH
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_B4B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_decoupled_v11_b4" / "ckpt_v11_b4b" / "best"
DEFAULT_V12A_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_jepa_devnas_v12" / "ckpt_v12_a_nothink" / "best"
DEFAULT_V12B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_jepa_devnas_v12" / "ckpt_v12_b_nothink_opf" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_jepa_devnas_v12"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v12_jepa_preview"


@torch.no_grad()
def run_timed_voice_qa(
    full_omni: Any,
    processor: Any,
    wav_16k: np.ndarray,
    f_stream: torch.Tensor,
    sys_prompt: str,
    device: str,
    *,
    enable_thinking: bool,
    max_new_tokens: int = 640,
) -> Dict[str, Any]:
    """Run continuous 160 ms speech QA (With-Think or No-Think) with exact wall-clock TTFA timing."""
    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "audio", "audio": np.asarray(wav_16k, dtype=np.float32)}]},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    audio_tok_id = int(full_omni.config.audio_token_id)
    mixed_start_id = int(full_omni.config.mixed_start_token_id)
    audio_out_id = int(full_omni.config.audio_out_token_id)
    eos_code = int(full_omni.config.audio_eos_code)

    ids_1d = batch["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
    n_tok = int(f_stream.shape[0])
    new_ids = ids_1d[: pos[0]] + [audio_tok_id] * n_tok + ids_1d[pos[-1] + 1 :]
    batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    plen = int(batch["input_ids"].shape[1])

    orig_fn = full_omni.model.get_audio_features
    feat_dev = f_stream.to(device=device)
    full_omni.model.get_audio_features = lambda input_features, feature_attention_mask: feat_dev

    t_start_box = [0.0]
    lm_step_ms: List[float] = []
    dd_first_ms: List[float] = []

    def _lm_hook(_mod, _inp, _out):
        lm_step_ms.append((time.perf_counter() - t_start_box[0]) * 1000.0)

    def _dd_hook(_mod, _inp, _out):
        if not dd_first_ms:
            dd_first_ms.append((time.perf_counter() - t_start_box[0]) * 1000.0)

    lm_handle = full_omni.lm_head.register_forward_hook(_lm_hook)
    dd_handle = full_omni.model.depth_decoder.register_forward_hook(_dd_hook)
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    t_start_box[0] = time.perf_counter()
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
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
        total_ms = (time.perf_counter() - t_start_box[0]) * 1000.0
    finally:
        lm_handle.remove()
        dd_handle.remove()
        full_omni.model.get_audio_features = orig_fn

    gen_ids = out.sequences[0, plen : int(out.sequence_lengths[0])].tolist()
    auto_mixed = mixed_start_id in gen_ids
    pre_mixed_tokens = gen_ids.index(mixed_start_id) if auto_mixed else len(gen_ids)
    tokens_before_first_audio = gen_ids.index(audio_out_id) if audio_out_id in gen_ids else len(gen_ids)

    t_first_tok = lm_step_ms[0] if lm_step_ms else None
    t_mixed = lm_step_ms[pre_mixed_tokens] if (auto_mixed and pre_mixed_tokens < len(lm_step_ms)) else None
    t_first_aud = dd_first_ms[0] if dd_first_ms else None

    raw_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if enable_thinking:
        think_txt, vis_txt = _split_think_answer(raw_text)
    else:
        think_txt, vis_txt = "", raw_text.replace("<think>", "").replace("</think>", "").strip()

    frames, hit_eos = _extract_valid_frames(out, eos_code)
    return {
        "think_text": think_txt,
        "visible_text": vis_txt,
        "auto_mixed_start": auto_mixed,
        "pre_mixed_tokens": int(pre_mixed_tokens),
        "tokens_before_first_audio": int(tokens_before_first_audio),
        "ttfa_first_tok_ms": round(t_first_tok, 1) if t_first_tok is not None else None,
        "ttfa_mixed_start_ms": round(t_mixed, 1) if t_mixed is not None else None,
        "ttfa_first_audio_ms": round(t_first_aud, 1) if t_first_aud is not None else None,
        "total_gen_ms": round(total_ms, 1),
        "num_valid_frames": len(frames),
        "hit_audio_eos": hit_eos,
        "frames": frames,
    }


def collect_arm_v12(
    arm_label: str,
    full_omni: Any,
    processor: Any,
    ood_samples: List[Dict[str, Any]],
    human_samples: List[Dict[str, Any]],
    stream_feats: Dict[str, torch.Tensor],
    dev: str,
    *,
    enable_thinking: bool,
) -> Dict[str, Any]:
    print(f"\n==================== COLLECTING: {arm_label} (enable_thinking={enable_thinking}) ====================", flush=True)
    res: Dict[str, Any] = {"text_qa": {}, "asr": {}, "voice_qa": {}, "tts_free": {}, "tts_guided": {}}

    # 1. Pure-text QA gatekeeper (/7 OOD)
    for s in ood_samples:
        sid = s["sample_id"]
        txt = RD.run_text_qa(full_omni, processor, s["user_text"], dev)
        ev = classify_qa_response(sid, s["user_text"], txt, s["gt_assistant_text"])
        res["text_qa"][sid] = {"user_text": s["user_text"], "response": txt, **ev}

    # 2. Continuous 160 ms streaming ASR gatekeeper (7 OOD + 3 Human)
    for s in ood_samples + human_samples:
        sid = s["sample_id"]
        hyp = RD.run_audio_text_gen(
            full_omni, processor, s["wav_16k"], ASR_SYSTEM_PROMPT, dev, override_audio_features=stream_feats[sid]
        )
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
            full_omni, processor, s["wav_16k"], stream_feats[sid], QA_SYSTEM_PROMPT, dev, enable_thinking=enable_thinking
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
            f"frames={gen['num_valid_frames']}({health['dur_s']}s) rule={qa_ev['on_topic_direct_zh']} | "
            f"ans={gen['visible_text'][:65]}",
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


def score_arm_v12_with_stock_asr(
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

    def _audit_one(pcm_24k: List[float], ref_text: str) -> Dict[str, Any]:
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
        aud = _audit_one(pcm, rec["visible_text"])
        rec.update(aud)
        print(
            f"  [QA {rec['tag']}] align_cer={aud['speech_vs_text_align_cer']:.4f} gib={aud['is_english_or_gibberish']} "
            f"dur={rec['audio_health']['dur_s']}s ttfa_mix={rec['ttfa_mixed_start_ms']}ms\n"
            f"        TXT: {rec['visible_text']}\n"
            f"        ASR: {aud['decoded_audio_stock_asr']}",
            flush=True,
        )

    for tid, rec in res["tts_free"].items():
        pcm = rec.pop("_pcm_24k")
        aud = _audit_one(pcm, rec["target_text"])
        rec.update(aud)

    for tid, rec in res["tts_guided"].items():
        pcm = rec.pop("_pcm_24k")
        tts_pcms[tid] = pcm
        aud = _audit_one(pcm, rec["target_text"])
        rec.update(aud)
        print(f"  [TTS {tid}] align_cer={aud['speech_vs_text_align_cer']:.4f} | ASR={aud['decoded_audio_stock_asr']}", flush=True)

    all_ids = ood_ids + human_ids
    def _mean(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    ttfa_mix_vals = [res["voice_qa"][i]["ttfa_mixed_start_ms"] for i in all_ids if res["voice_qa"][i]["ttfa_mixed_start_ms"] is not None]
    ttfa_aud_vals = [res["voice_qa"][i]["ttfa_first_audio_ms"] for i in all_ids if res["voice_qa"][i]["ttfa_first_audio_ms"] is not None]

    summary = {
        "pre_mixed_tokens_mean": _mean([float(res["voice_qa"][i]["pre_mixed_tokens"]) for i in all_ids]),
        "tokens_before_first_audio_mean": _mean([float(res["voice_qa"][i]["tokens_before_first_audio"]) for i in all_ids]),
        "ttfa_mixed_start_ms_mean": round(sum(ttfa_mix_vals) / len(ttfa_mix_vals), 1) if ttfa_mix_vals else None,
        "ttfa_first_audio_ms_mean": round(sum(ttfa_aud_vals) / len(ttfa_aud_vals), 1) if ttfa_aud_vals else None,
        "tts_free_align_cer_mean": _mean([res["tts_free"][t]["speech_vs_text_align_cer"] for t, _ in FIXED_TTS_OOD_SENTENCES]),
        "tts_guided_align_cer_mean": _mean([res["tts_guided"][t]["speech_vs_text_align_cer"] for t, _ in FIXED_TTS_OOD_SENTENCES]),
        "tts_gibberish_count": sum(1 for t, _ in FIXED_TTS_OOD_SENTENCES if res["tts_guided"][t]["is_english_or_gibberish"]),
        "ood_voice_qa_align_cer_mean": _mean([res["voice_qa"][i]["speech_vs_text_align_cer"] for i in ood_ids]),
        "human_voice_qa_align_cer_mean": _mean([res["voice_qa"][i]["speech_vs_text_align_cer"] for i in human_ids]),
        "all10_voice_qa_align_cer_mean": _mean([res["voice_qa"][i]["speech_vs_text_align_cer"] for i in all_ids]),
        "all10_voice_qa_gibberish_count": sum(1 for i in all_ids if res["voice_qa"][i]["is_english_or_gibberish"]),
        "all10_auto_mixed_start_count": sum(1 for i in all_ids if res["voice_qa"][i]["auto_mixed_start"]),
        "all10_audio_eos_count": sum(1 for i in all_ids if res["voice_qa"][i]["hit_audio_eos"]),
        "ood_rule_direct_zh": sum(1 for i in ood_ids if res["voice_qa"][i]["on_topic_direct_zh"]),
        "human_rule_direct_zh": sum(1 for i in human_ids if res["voice_qa"][i]["on_topic_direct_zh"]),
        "ood_asr_echo_count": sum(1 for i in ood_ids if res["voice_qa"][i]["is_asr_echo"]),
        "ood_english_drift_count": sum(1 for i in ood_ids if res["voice_qa"][i]["english_drift"]),
        "ood_tool_call_count": sum(1 for i in ood_ids if res["voice_qa"][i]["has_tool_call"]),
        "text_qa_gatekeeper_direct_zh": sum(1 for i in ood_ids if res["text_qa"][i]["on_topic_direct_zh"]),
        "ood_stream_asr_cer_mean": _mean([res["asr"][i]["stream_asr_cer"] for i in ood_ids]),
        "ood_stream_asr_cer_non_e09": _mean([res["asr"][i]["stream_asr_cer"] for i in ood_ids if i != "test_E09_open_qa"]),
        "e09_stream_asr_cer": res["asr"]["test_E09_open_qa"]["stream_asr_cer"],
        "e09_stream_asr_hyp": res["asr"]["test_E09_open_qa"]["stream_asr_hyp"],
        "human_stream_asr_cer_mean": _mean([res["asr"][i]["stream_asr_cer"] for i in human_ids]),
    }
    res["summary"] = summary
    print(f"  [SUMMARY {arm_label}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary, qa_pcms, tts_pcms


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1b V12 3-way evaluator.")
    parser.add_argument("--ckpt-b4b", type=Path, default=DEFAULT_B4B_CKPT)
    parser.add_argument("--ckpt-v12a", type=Path, default=DEFAULT_V12A_CKPT)
    parser.add_argument("--ckpt-v12b", type=Path, default=DEFAULT_V12B_CKPT)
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

    print("[Init] Extracting 160 ms continuous AudioEncoderStream features for 7 OOD + 3 human...", flush=True)
    stream_feats: Dict[str, torch.Tensor] = {}
    for s in all_samples:
        fi = RD.extract_full_and_stream_features(full_omni, processor, s["wav_16k"], dev, dtype)
        stream_feats[s["sample_id"]] = fi["f_stream_duplex"]

    with apply_v11_b4_checkpoint(full_omni, args.ckpt_b4b, dev, dtype):
        res_b4b = collect_arm_v12("V11-B4b (With-Think)", full_omni, processor, ood_samples, human_samples, stream_feats, dev, enable_thinking=True)

    with apply_v11_b4_checkpoint(full_omni, args.ckpt_v12a, dev, dtype):
        res_v12a = collect_arm_v12("V12-A (No-Think Baseline)", full_omni, processor, ood_samples, human_samples, stream_feats, dev, enable_thinking=False)

    with apply_v11_b4_checkpoint(full_omni, args.ckpt_v12b, dev, dtype):
        res_v12b = collect_arm_v12("V12-B (No-Think + JEPA-OPF)", full_omni, processor, ood_samples, human_samples, stream_feats, dev, enable_thinking=False)

    print("\n==================== STATIC MERGE & RUST COMPAT CHECK (V12-B) ====================", flush=True)
    merge_v12b = verify_v4_static_merge_rust_compat(full_omni, args.ckpt_v12b, dev, dtype)
    v12b_cfg = json.loads((args.ckpt_v12b / "stage1b_v4_config.json").read_text(encoding="utf-8"))
    merge_v12b["opf_runtime_overhead_params"] = int(v12b_cfg.get("opf_runtime_overhead_params", 0))
    print(f"  [MergeCheck V12-B] {json.dumps(merge_v12b, ensure_ascii=False)}", flush=True)

    _, qa_pcms_b4b, tts_pcms_b4b = score_arm_v12_with_stock_asr("V11-B4b", res_b4b, full_omni, processor, ood_ids, human_ids, dev)
    _, qa_pcms_v12a, tts_pcms_v12a = score_arm_v12_with_stock_asr("V12-A", res_v12a, full_omni, processor, ood_ids, human_ids, dev)
    _, qa_pcms_v12b, tts_pcms_v12b = score_arm_v12_with_stock_asr("V12-B", res_v12b, full_omni, processor, ood_ids, human_ids, dev)

    # Render 8 mobile-playable 48 kHz stereo AAC .m4a previews (V12-A vs V12-B vs V11-B4b)
    print("\n==================== RENDERING 8 MOBILE 48 kHz STEREO M4A PREVIEWS ====================", flush=True)
    rendered: List[Dict[str, Any]] = []
    qa_renders = [
        ("E03_cat_v12_a.m4a", "test_E03_backchannel", "v12_a", res_v12a, qa_pcms_v12a),
        ("E03_cat_v12_b.m4a", "test_E03_backchannel", "v12_b", res_v12b, qa_pcms_v12b),
        ("E09_jacket_v12_a.m4a", "test_E09_open_qa", "v12_a", res_v12a, qa_pcms_v12a),
        ("E09_jacket_v12_b.m4a", "test_E09_open_qa", "v12_b", res_v12b, qa_pcms_v12b),
        ("E05_dentist_v12_b.m4a", "test_E05_side_talk", "v12_b", res_v12b, qa_pcms_v12b),
        ("H01_marriage_v12_b.m4a", "H01_MH_marriage", "v12_b", res_v12b, qa_pcms_v12b),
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
        })
        rendered.append(meta)
        st = meta["ffprobe"].get("streams", [{}])[0]
        fmt = meta["ffprobe"].get("format", {})
        print(
            f"  [M4A] {fn} ({arm_tag}) | codec={st.get('codec_name')} sr={st.get('sample_rate')} ch={st.get('channels')} "
            f"dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']}",
            flush=True,
        )

    # Pick the fixed TTS sentence with best V12-B clarity (or largest V12-B vs V12-A gain) for A/B audio
    best_tid = min(
        [t for t, _ in FIXED_TTS_OOD_SENTENCES],
        key=lambda t: (
            res_v12b["tts_guided"][t]["speech_vs_text_align_cer"]
            - 0.5 * res_v12a["tts_guided"][t]["speech_vs_text_align_cer"]
        ),
    )
    for arm_tag, res_obj, pcm_map in [("v12_a", res_v12a, tts_pcms_v12a), ("v12_b", res_v12b, tts_pcms_v12b)]:
        fn = f"{best_tid}_{arm_tag}.m4a"
        out_m4a = args.preview_dir / fn
        meta = render_tts_stereo_m4a_48k(pcm_map[best_tid], out_m4a)
        rec = res_obj["tts_guided"][best_tid]
        meta.update({
            "sample_id": best_tid,
            "arm": arm_tag,
            "target_text": rec["target_text"],
            "decoded_audio_stock_asr": rec["decoded_audio_stock_asr"],
            "speech_vs_text_align_cer": rec["speech_vs_text_align_cer"],
        })
        rendered.append(meta)
        st = meta["ffprobe"].get("streams", [{}])[0]
        fmt = meta["ffprobe"].get("format", {})
        print(
            f"  [M4A] {fn} ({arm_tag}) | codec={st.get('codec_name')} sr={st.get('sample_rate')} ch={st.get('channels')} "
            f"dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']}",
            flush=True,
        )

    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_b4b": str(args.ckpt_b4b),
            "ckpt_v12a": str(args.ckpt_v12a),
            "ckpt_v12b": str(args.ckpt_v12b),
            "tts_preview_pair": best_tid,
            "device": dev,
            "dtype": str(dtype),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat_v12b": merge_v12b,
        "v12b_opf_geometry_audit": v12b_cfg.get("opf_geometry_audit"),
        "models": {
            "v11_b4b": res_b4b,
            "v12_a": res_v12a,
            "v12_b": res_v12b,
        },
        "rendered_m4as": rendered,
    }
    out_json = args.out_dir / "v12_jepa_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {out_json} in {round(time.perf_counter() - t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
