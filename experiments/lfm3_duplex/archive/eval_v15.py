#!/usr/bin/env python3
"""Unified Evaluator & `audio_temperature` Sweep for V15 Route B (4-8 Token Short-Think).

Compares side-by-side on the locked benchmark (7 OOD E01-E10 + 3 Human H01-H03 + 5 fixed OOD TTS +
7 Pure-Text QA + 160 ms streaming ASR):
  - `V11-B4b` (long full-transcript `<think>`, ~675 ms TTFA)
  - `V14b`    (No-Think, ~138 ms TTFA)
  - `V15`     (4-8 token ultra-short keyword `<think>`, ~200 ms TTFA)

Plus:
  - Sweeps `audio_temperature ∈ {0.0 (greedy), 0.2, 0.4 (default), 0.6}` on `V15/best`
    (measuring All-10 QA `align_cer`, Human-3 `align_cer`, 5-sent fixed TTS `align_cer`, and `E02` early-EOS check)
  - Prints verbatim `<think>` tokens/text + visible reply + Stock ASR back-transcription for all 10 items
  - Verifies 1:1 Rust-compatible static merge (`142 LM + 6 AudioProjector + 64 DepthDecoder`, 0 OPF params)
  - Renders 8 `ffprobe`-verified 48 kHz stereo AAC `.m4a` previews at the optimal `audio_temperature` in
    `~/Library/Application Support/orca/chat-scratch/eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v15_short_think_preview/`.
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
)
from eval_stage1b_interleaved import (
    FIXED_TTS_OOD_SENTENCES,
    MODEL_DIR,
    TTS_INTERLEAVED_ZH_SYS,
    _extract_valid_frames,
    analyze_pcm_health,
    render_stereo_m4a_48k,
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
DEFAULT_V14B_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "ckpt_v14b_final" / "best"
DEFAULT_V15_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15_short_think" / "ckpt_v15" / "best"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v15_short_think"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage1b_v15_short_think_preview"


@torch.no_grad()
def run_timed_voice_qa_temp(
    full_omni: Any,
    processor: Any,
    wav_16k: np.ndarray,
    f_proj: torch.Tensor,
    sys_prompt: str,
    device: str,
    *,
    enable_thinking: bool,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
    max_new_tokens: int = 640,
) -> Dict[str, Any]:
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
    think_end_id = int(processor.tokenizer.get_vocab()["</think>"])

    ids_1d = batch["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
    n_tok = int(f_proj.shape[0])
    new_ids = ids_1d[: pos[0]] + [audio_tok_id] * n_tok + ids_1d[pos[-1] + 1 :]
    batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    plen = int(batch["input_ids"].shape[1])

    orig_fn = full_omni.model.get_audio_features
    full_omni.model.get_audio_features = lambda input_features, feature_attention_mask: f_proj

    t_start_box = [0.0]
    lm_step_ms: List[float] = []
    dd_first_ms: List[float] = []

    def _lm_hook(_m, _i, _o):
        lm_step_ms.append((time.perf_counter() - t_start_box[0]) * 1000.0)

    def _dd_hook(_m, _i, _o):
        if not dd_first_ms:
            dd_first_ms.append((time.perf_counter() - t_start_box[0]) * 1000.0)

    h1 = full_omni.lm_head.register_forward_hook(_lm_hook)
    h2 = full_omni.model.depth_decoder.register_forward_hook(_dd_hook)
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
            audio_temperature=float(audio_temperature),
            audio_repetition_penalty=float(audio_repetition_penalty),
            return_audio_eos=True,
        )
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
        total_ms = (time.perf_counter() - t_start_box[0]) * 1000.0
    finally:
        h1.remove()
        h2.remove()
        full_omni.model.get_audio_features = orig_fn

    gen_ids = out.sequences[0, plen : int(out.sequence_lengths[0])].tolist()
    auto_mixed = mixed_start_id in gen_ids
    pre_mixed_tokens = gen_ids.index(mixed_start_id) if auto_mixed else len(gen_ids)
    tokens_before_first_audio = gen_ids.index(audio_out_id) if audio_out_id in gen_ids else len(gen_ids)
    think_inner_tokens = gen_ids.index(think_end_id) if (enable_thinking and think_end_id in gen_ids) else 0

    t_mixed = lm_step_ms[pre_mixed_tokens] if (auto_mixed and pre_mixed_tokens < len(lm_step_ms)) else None
    t_first_aud = dd_first_ms[0] if dd_first_ms else None

    if enable_thinking and think_end_id in gen_ids:
        te_idx = gen_ids.index(think_end_id)
        think_txt = processor.tokenizer.decode(gen_ids[:te_idx], skip_special_tokens=True).strip()
        vis_txt = processor.tokenizer.decode(gen_ids[te_idx + 1 :], skip_special_tokens=True).strip()
    else:
        raw_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if enable_thinking:
            think_txt, vis_txt = _split_think_answer(raw_text)
        else:
            think_txt, vis_txt = "", raw_text.replace("<think>", "").replace("</think>", "").strip()

    frames, hit_eos = _extract_valid_frames(out, eos_code)
    return {
        "think_text": think_txt,
        "think_inner_tokens": int(think_inner_tokens),
        "visible_text": vis_txt,
        "auto_mixed_start": auto_mixed,
        "pre_mixed_tokens": int(pre_mixed_tokens),
        "tokens_before_first_audio": int(tokens_before_first_audio),
        "ttfa_mixed_start_ms": round(t_mixed, 1) if t_mixed is not None else None,
        "ttfa_first_audio_ms": round(t_first_aud, 1) if t_first_aud is not None else None,
        "total_gen_ms": round(total_ms, 1),
        "num_valid_frames": len(frames),
        "hit_audio_eos": hit_eos,
        "frames": frames,
    }


@torch.no_grad()
def run_fixed_tts_guided_temp(
    full_omni: Any,
    processor: Any,
    target_text: str,
    device: str,
    *,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
) -> Dict[str, Any]:
    conv = [
        {"role": "system", "content": TTS_INTERLEAVED_ZH_SYS},
        {"role": "user", "content": target_text},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    eos_code = int(full_omni.config.audio_eos_code)
    torch.manual_seed(20261224)
    out = full_omni.generate(
        **batch,
        max_new_tokens=512,
        generation_mode="interleaved",
        do_sample=False,
        audio_temperature=float(audio_temperature),
        audio_repetition_penalty=float(audio_repetition_penalty),
        return_audio_eos=True,
    )
    frames, hit_eos = _extract_valid_frames(out, eos_code)
    return {"num_valid_frames": len(frames), "hit_audio_eos": hit_eos, "frames": frames}


def collect_v15_at_temp(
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
    print(f"\n==================== COLLECTING {label} (audio_temperature={audio_temperature}) ====================", flush=True)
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
            enable_thinking=True, audio_temperature=audio_temperature,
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
            "think_text": gen["think_text"],
            "think_inner_tokens": gen["think_inner_tokens"],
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
            f"  [V15 T={audio_temperature} {s['tag']}] thk({gen['think_inner_tokens']}t)={gen['think_text']} | "
            f"ttfa_mix={gen['ttfa_mixed_start_ms']}ms ttfa_aud={gen['ttfa_first_audio_ms']}ms "
            f"frames={gen['num_valid_frames']}({health['dur_s']}s) rule={qa_ev['on_topic_direct_zh']} | "
            f"A={gen['visible_text'][:65]}",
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


def score_v15_temp_stock_asr(
    label: str,
    res: Dict[str, Any],
    stock_omni: Any,
    processor: Any,
    ood_ids: List[str],
    human_ids: List[str],
    dev: str,
    *,
    shared_text_qa: Dict[str, Any],
    shared_asr: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, List[float]], Dict[str, List[float]]]:
    qa_pcms: Dict[str, List[float]] = {}
    tts_pcms: Dict[str, List[float]] = {}
    if not res["text_qa"]:
        res["text_qa"] = shared_text_qa
    if not res["asr"]:
        res["asr"] = shared_asr

    def _audit(pcm: List[float], ref: str) -> Dict[str, Any]:
        if not pcm or len(pcm) < 1200:
            return {"decoded_audio_stock_asr": "", "speech_vs_text_align_cer": 1.0, "is_english_or_gibberish": True}
        hyp = RD.run_audio_text_gen(stock_omni, processor, np.asarray(LH.resample_24k_to_16k(pcm), dtype=np.float32), ASR_SYSTEM_PROMPT, dev)
        cer = round(zh_cer(ref, hyp), 4) if ref else 1.0
        gib = (len(hyp.strip()) < 3) or (_ascii_alpha_ratio(hyp) > 0.35 and _cjk_ratio(hyp) < 0.40) or (cer >= 0.70)
        return {"decoded_audio_stock_asr": hyp, "speech_vs_text_align_cer": cer, "is_english_or_gibberish": bool(gib)}

    for sid, rec in res["voice_qa"].items():
        pcm = rec.pop("_pcm_24k")
        qa_pcms[sid] = pcm
        rec.update(_audit(pcm, rec["visible_text"]))
    for tid, rec in res["tts_guided"].items():
        pcm = rec.pop("_pcm_24k")
        tts_pcms[tid] = pcm
        rec.update(_audit(pcm, rec["target_text"]))

    all_ids = ood_ids + human_ids
    def _m(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    tm = [res["voice_qa"][i]["ttfa_mixed_start_ms"] for i in all_ids if res["voice_qa"][i]["ttfa_mixed_start_ms"] is not None]
    ta = [res["voice_qa"][i]["ttfa_first_audio_ms"] for i in all_ids if res["voice_qa"][i]["ttfa_first_audio_ms"] is not None]

    summary = {
        "audio_temperature": res["audio_temperature"],
        "think_inner_tokens_mean": _m([float(res["voice_qa"][i]["think_inner_tokens"]) for i in all_ids]),
        "pre_mixed_tokens_mean": _m([float(res["voice_qa"][i]["pre_mixed_tokens"]) for i in all_ids]),
        "tokens_before_first_audio_mean": _m([float(res["voice_qa"][i]["tokens_before_first_audio"]) for i in all_ids]),
        "ttfa_mixed_start_ms_mean": round(sum(tm) / len(tm), 1) if tm else None,
        "ttfa_first_audio_ms_mean": round(sum(ta) / len(ta), 1) if ta else None,
        "tts_guided_align_cer_mean": _m([res["tts_guided"][t]["speech_vs_text_align_cer"] for t, _ in FIXED_TTS_OOD_SENTENCES]),
        "tts_gibberish_count": sum(1 for t, _ in FIXED_TTS_OOD_SENTENCES if res["tts_guided"][t]["is_english_or_gibberish"]),
        "ood_voice_qa_align_cer_mean": _m([res["voice_qa"][i]["speech_vs_text_align_cer"] for i in ood_ids]),
        "human_voice_qa_align_cer_mean": _m([res["voice_qa"][i]["speech_vs_text_align_cer"] for i in human_ids]),
        "all10_voice_qa_align_cer_mean": _m([res["voice_qa"][i]["speech_vs_text_align_cer"] for i in all_ids]),
        "all10_voice_qa_gibberish_count": sum(1 for i in all_ids if res["voice_qa"][i]["is_english_or_gibberish"]),
        "all10_auto_mixed_start_count": sum(1 for i in all_ids if res["voice_qa"][i]["auto_mixed_start"]),
        "all10_audio_eos_count": sum(1 for i in all_ids if res["voice_qa"][i]["hit_audio_eos"]),
        "e02_dur_s": res["voice_qa"]["test_E02_barge_in"]["audio_health"]["dur_s"],
        "e02_align_cer": res["voice_qa"]["test_E02_barge_in"]["speech_vs_text_align_cer"],
        "ood_rule_direct_zh": sum(1 for i in ood_ids if res["voice_qa"][i]["on_topic_direct_zh"]),
        "human_rule_direct_zh": sum(1 for i in human_ids if res["voice_qa"][i]["on_topic_direct_zh"]),
        "text_qa_gatekeeper_direct_zh": sum(1 for i in ood_ids if res["text_qa"][i]["on_topic_direct_zh"]),
        "ood_stream_asr_cer_mean": _m([res["asr"][i]["stream_asr_cer"] for i in ood_ids]),
        "ood_stream_asr_cer_non_e09": _m([res["asr"][i]["stream_asr_cer"] for i in ood_ids if i != "test_E09_open_qa"]),
        "e09_stream_asr_cer": res["asr"]["test_E09_open_qa"]["stream_asr_cer"],
        "e09_stream_asr_hyp": res["asr"]["test_E09_open_qa"]["stream_asr_hyp"],
        "human_stream_asr_cer_mean": _m([res["asr"][i]["stream_asr_cer"] for i in human_ids]),
    }
    res["summary"] = summary
    print(f"  [SUMMARY {label}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary, qa_pcms, tts_pcms


def main() -> None:
    parser = argparse.ArgumentParser(description="V15 Route B Unified Evaluator & audio_temperature Sweep.")
    parser.add_argument("--ckpt-b4b", type=Path, default=DEFAULT_B4B_CKPT)
    parser.add_argument("--ckpt-v14b", type=Path, default=DEFAULT_V14B_CKPT)
    parser.add_argument("--ckpt-v15", type=Path, default=DEFAULT_V15_CKPT)
    parser.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6])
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

    # 1. Baselines: V11-B4b (long think) & V14b (no-think)
    with apply_v13_checkpoint(full_omni, args.ckpt_b4b, dev, dtype):
        res_b4b = collect_voice_arm("V11-B4b (Long-Think)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=True)
    with apply_v13_checkpoint(full_omni, args.ckpt_v14b, dev, dtype):
        res_v14b = collect_voice_arm("V14b (No-Think)", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype, enable_thinking=False)

    # 2. V15 across all audio_temperatures!
    v15_by_temp: Dict[str, Dict[str, Any]] = {}
    with apply_v13_checkpoint(full_omni, args.ckpt_v15, dev, dtype):
        for idx_t, temp in enumerate(args.temps):
            tkey = f"T={temp:.1f}"
            v15_by_temp[tkey] = collect_v15_at_temp(
                f"V15 ({tkey})", full_omni, processor, ood_samples, human_samples, enc768_map, dev, dtype,
                audio_temperature=temp, include_text_asr=(idx_t == 0),
            )

    print("\n==================== STATIC MERGE & RUST COMPAT CHECK (V15) ====================", flush=True)
    merge_v15 = verify_v13_static_merge_rust_compat(full_omni, args.ckpt_v15, dev, dtype)
    print(f"  [MergeCheck V15] {json.dumps(merge_v15, ensure_ascii=False)}", flush=True)

    # 3. Stock ASR scoring for all arms + temperature sweep
    score_voice_arm_stock_asr("V11-B4b", res_b4b, full_omni, processor, ood_ids, human_ids, dev)
    score_voice_arm_stock_asr("V14b", res_v14b, full_omni, processor, ood_ids, human_ids, dev)

    first_key = f"T={args.temps[0]:.1f}"
    shared_text_qa = v15_by_temp[first_key]["text_qa"]
    shared_asr = v15_by_temp[first_key]["asr"]
    pcms_by_temp: Dict[str, Tuple[Dict[str, List[float]], Dict[str, List[float]]]] = {}
    for tkey, res_t in v15_by_temp.items():
        _, qpcms, tpcms = score_v15_temp_stock_asr(
            f"V15 {tkey}", res_t, full_omni, processor, ood_ids, human_ids, dev,
            shared_text_qa=shared_text_qa, shared_asr=shared_asr,
        )
        pcms_by_temp[tkey] = (qpcms, tpcms)

    # Pick optimal audio_temperature (minimum combined All-10 QA + Fixed TTS align_cer, zero gibberish tiebreak)
    best_tkey = min(
        v15_by_temp.keys(),
        key=lambda k: (
            v15_by_temp[k]["summary"]["all10_voice_qa_gibberish_count"] + v15_by_temp[k]["summary"]["tts_gibberish_count"],
            0.55 * v15_by_temp[k]["summary"]["all10_voice_qa_align_cer_mean"]
            + 0.45 * v15_by_temp[k]["summary"]["tts_guided_align_cer_mean"],
        ),
    )
    print(f"\n[Temp Sweep Winner] {best_tkey}: {json.dumps(v15_by_temp[best_tkey]['summary'], ensure_ascii=False)}", flush=True)

    # 4. Render 8 mobile-playable 48 kHz stereo AAC .m4a previews at optimal temperature!
    print(f"\n==================== RENDERING 8 MOBILE M4A PREVIEWS (V15 {best_tkey}) ====================", flush=True)
    best_res = v15_by_temp[best_tkey]
    best_qa_pcms, best_tts_pcms = pcms_by_temp[best_tkey]
    rendered: List[Dict[str, Any]] = []
    qa_renders = [
        ("E02_night_v15.m4a", "test_E02_barge_in"),
        ("E03_cat_v15.m4a", "test_E03_backchannel"),
        ("E05_dentist_v15.m4a", "test_E05_side_talk"),
        ("E09_jacket_v15.m4a", "test_E09_open_qa"),
        ("E10_transit_v15.m4a", "test_E10_open_qa"),
        ("H01_marriage_v15.m4a", "H01_MH_marriage"),
        ("H03_human_v15.m4a", "H03_SC_math"),
    ]
    for fn, sid in qa_renders:
        out_m4a = args.preview_dir / fn
        meta = render_stereo_m4a_48k(sample_by_id[sid]["wav_16k"], best_qa_pcms[sid], out_m4a)
        rec = best_res["voice_qa"][sid]
        meta.update({
            "sample_id": sid,
            "arm": f"v15_{best_tkey}",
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
            f"dur={fmt.get('duration')}s align_cer={rec['speech_vs_text_align_cer']}",
            flush=True,
        )

    tts_tid = "TTS04"
    out_tts = args.preview_dir / f"{tts_tid}_v15.m4a"
    meta_tts = render_tts_stereo_m4a_48k(best_tts_pcms[tts_tid], out_tts)
    rec_tts = best_res["tts_guided"][tts_tid]
    meta_tts.update({
        "sample_id": tts_tid,
        "arm": f"v15_{best_tkey}",
        "target_text": rec_tts["target_text"],
        "decoded_audio_stock_asr": rec_tts["decoded_audio_stock_asr"],
        "speech_vs_text_align_cer": rec_tts["speech_vs_text_align_cer"],
    })
    rendered.append(meta_tts)
    st = meta_tts["ffprobe"].get("streams", [{}])[0]
    fmt = meta_tts["ffprobe"].get("format", {})
    print(
        f"  [M4A] {tts_tid}_v15.m4a | codec={st.get('codec_name')} sr={st.get('sample_rate')} ch={st.get('channels')} "
        f"dur={fmt.get('duration')}s align_cer={rec_tts['speech_vs_text_align_cer']}",
        flush=True,
    )

    v15_cfg = json.loads((args.ckpt_v15 / "v13_config.json").read_text(encoding="utf-8"))
    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_b4b": str(args.ckpt_b4b),
            "ckpt_v14b": str(args.ckpt_v14b),
            "ckpt_v15": str(args.ckpt_v15),
            "best_audio_temperature_key": best_tkey,
            "device": dev,
            "dtype": str(dtype),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "static_merge_rust_compat_v15": merge_v15,
        "v15_short_think_train_token_stats": v15_cfg.get("short_think_token_stats"),
        "v15_opf_geometry_audit": v15_cfg.get("opf_geometry_audit"),
        "models": {
            "v11_b4b": res_b4b,
            "v14b": res_v14b,
            "v15_best": best_res,
        },
        "v15_temperature_sweep": v15_by_temp,
        "rendered_m4as": rendered,
    }
    out_json = args.out_dir / "v15_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {out_json} in {round(time.perf_counter() - t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
