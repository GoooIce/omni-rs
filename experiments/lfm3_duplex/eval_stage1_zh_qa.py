#!/usr/bin/env python3
"""Unified Stage-1 evaluator + protocol defragmentation isolation probe + DepthDecoder check.

Evaluates Stock vs Arm S1-A (`lm_lora_only`) vs Arm S1-B (`lm_lora_plus_projector`) on:
  1. 7 voiced OOD `E01-E10` samples + 3 real human slices (`H01-H03`):
     - Continuous 160 ms `AudioEncoderStream` speech direct-QA (`QA_SYSTEM_PROMPT` & `Respond in text.`)
     - Pure-text Chinese QA gatekeeper (`/7` OOD)
     - Continuous 160 ms streaming ASR & offline full-utterance ASR CER (explicitly tracking `E09` & `H01-H03`)
  2. Protocol isolation A/B on best Stage-1 checkpoint:
     - `P1a` continuous `<|audio|>` stream (0 intra-utterance delimiters)
     - `P1b` single non-terminating token (`<|mixed_end|>`) every 2 audio tokens
     - `v6_onset_only` fragmented 3-token turn-end (`<|im_end|><|text_end|><|im_start|>`) every 2 audio tokens
  3. Frozen `DepthDecoder` voice output verification (`generation_mode="interleaved"`) on 3-4 OOD samples
     (`E03`, `E05`, `E10`, `E09`), including Stock ASR self-check of decoded assistant audio and mobile-playable
     stereo AAC `.m4a` rendering (`128 kbps`, `+faststart`, `70L/30R` user + `30L/70R` assistant, `ffprobe`-checked).
"""

from __future__ import annotations
import os

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors.torch import load_file as load_safetensors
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
from eval_zh_duplex import normalize_zh_for_cer, zh_cer
import local_hooks as LH
from synth_zh_duplex import write_wav_pcm16
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

MODEL_DIR = Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "p0_zh_qa_and_defrag_v11"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/p0_v11_preview"

QA_SYSTEM_PROMPT = RD.QA_SYSTEM_PROMPT
ASR_SYSTEM_PROMPT = RD.ASR_SYSTEM_PROMPT
OFFICIAL_TEXT_SYS = "Respond in text."
OFFICIAL_INTERLEAVED_SYS = "Respond with interleaved text and audio."

HUMAN_TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "H01_MH_marriage": ["结婚", "观念", "老一辈", "自己", "考虑", "选择", "婚姻", "理解", "想法", "生活", "代沟", "尊重"],
    "H02_SC_hotpot": ["火锅", "辣", "煮", "底料", "吃", "食材", "配菜", "丸子", "蔬菜", "锅", "香", "辣辣"],
    "H03_SC_math": ["小明", "小红", "相向", "同时", "出发", "上学", "相遇", "距离", "速度", "时间", "路程", "题目", "应用题"],
}


def _cjk_ratio(text: str) -> float:
    clean = re.sub(r"\s+", "", text)
    if not clean:
        return 0.0
    cjk = sum(1 for ch in clean if "\u4e00" <= ch <= "\u9fff")
    return cjk / float(len(clean))


def _ascii_alpha_ratio(text: str) -> float:
    clean = re.sub(r"\s+", "", text)
    if not clean:
        return 0.0
    asc = sum(1 for ch in clean if ("a" <= ch.lower() <= "z"))
    return asc / float(len(clean))


def classify_qa_response(
    sample_id: str,
    user_text: str,
    response: str,
    gt_assistant_text: str = "",
) -> Dict[str, Any]:
    """Rule-based transparent evaluation alongside full verbatim text."""
    resp = response.strip()
    has_tool_call = ("<tool_call>" in resp) or ("<function=" in resp) or ("<|tool_call" in resp)
    cjk_r = round(_cjk_ratio(resp), 4)
    eng_r = round(_ascii_alpha_ratio(resp), 4)
    english_drift = (eng_r >= 0.45 and cjk_r < 0.25)

    # Check if response is merely echoing the user's utterance (ASR echo)
    echo_cer = zh_cer(user_text, resp) if user_text else 1.0
    norm_u = normalize_zh_for_cer(user_text)
    norm_r = normalize_zh_for_cer(resp)
    is_asr_echo = bool(
        (echo_cer <= 0.35)
        or (len(norm_u) >= 10 and norm_u in norm_r and len(norm_r) <= len(norm_u) + 8)
    )

    kws = RD.OOD_TOPIC_KEYWORDS.get(sample_id) or HUMAN_TOPIC_KEYWORDS.get(sample_id, [])
    hits = [kw for kw in kws if kw in resp]

    # Direct relevant Chinese answer: not empty, not tool call, not English drift, not ASR echo,
    # contains Chinese, and hits topic keywords (or is coherent Chinese advice).
    on_topic_direct = (
        len(resp) >= 4
        and not has_tool_call
        and not english_drift
        and not is_asr_echo
        and cjk_r >= 0.40
        and len(hits) >= 1
    )

    t_cer = round(zh_cer(gt_assistant_text, resp), 4) if gt_assistant_text else None
    return {
        "on_topic_direct_zh": on_topic_direct,
        "matched_keywords": hits,
        "hit_count": len(hits),
        "is_asr_echo": is_asr_echo,
        "echo_cer_vs_user": round(echo_cer, 4),
        "english_drift": english_drift,
        "has_tool_call": has_tool_call,
        "cjk_ratio": cjk_r,
        "text_cer_vs_gt": t_cer,
    }


@contextmanager
def apply_stage1_checkpoint(full_omni: Any, ckpt_dir: Optional[Path], device: str, dtype: torch.dtype):
    """Temporarily merge lightweight Stage-1 LoRA + optional AudioProjector delta into stock model."""
    if ckpt_dir is None:
        yield None
        return

    cfg = json.loads((ckpt_dir / "stage1_config.json").read_text(encoding="utf-8"))
    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(cfg["lora_rank"]),
        alpha=float(cfg["lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="v6_onset_only",
        base_model_name=str(cfg["base_model"]),
    )
    # Load LoRA adapter weights
    sd = load_safetensors(str(ckpt_dir / cfg["weights_file"]), device="cpu")
    loaded = 0
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            prefix = f"lm.layers.{l_idx}.{proj_name}"
            ka, kb = f"{prefix}.lora_a", f"{prefix}.lora_b"
            if ka in sd and kb in sd:
                lora.lora_a.data.copy_(sd[ka].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                lora.lora_b.data.copy_(sd[kb].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
                loaded += 2
    lora_wrapper.merge_into_base()
    lora_wrapper.eval()

    # Optionally load AudioProjector weights (saving exact stock backup for clean restoration!)
    orig_proj_sd: Optional[Dict[str, torch.Tensor]] = None
    proj_file = cfg.get("audio_projector_file")
    if proj_file:
        orig_proj_sd = {k: v.detach().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
        new_proj = load_safetensors(str(ckpt_dir / proj_file), device="cpu")
        cast_proj = {k: v.to(device=device, dtype=dtype) for k, v in new_proj.items()}
        full_omni.model.audio_projector.load_state_dict(cast_proj, strict=True)
        full_omni.model.audio_projector.eval()

    print(
        f"[Eval] Applied checkpoint {ckpt_dir.name} ({cfg['arm']} step={cfg['step']}, "
        f"lora_tensors={loaded}, projector={bool(proj_file)})",
        flush=True,
    )
    try:
        yield cfg
    finally:
        lora_wrapper.unwrap_from_base()
        if orig_proj_sd is not None:
            full_omni.model.audio_projector.load_state_dict(orig_proj_sd, strict=True)
        del lora_wrapper
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def _split_think_answer(raw: str) -> Tuple[str, str]:
    if "</think>" in raw:
        parts = raw.split("</think>", 1)
        return parts[0].replace("<think>", "").strip(), parts[1].strip()
    return "", raw.strip()


@torch.no_grad()
def run_audio_with_sep_probe(
    full_omni: Any,
    processor: Any,
    wav_16k: np.ndarray,
    f_stream: torch.Tensor,
    sys_prompt: str,
    sep_tokens: List[str],
    device: str,
    max_new_tokens: int = 220,
    enable_thinking: bool = False,
) -> str:
    """Run generation on 160 ms `f_stream` with optional per-160ms separator tokens inserted every 2 audio tokens."""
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
    vocab = processor.tokenizer.get_vocab()
    audio_tok_id = int(full_omni.config.audio_token_id)
    sep_ids = [int(vocab[t]) for t in sep_tokens]

    ids_1d = batch["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
    first_p, last_p = pos[0], pos[-1]
    n_tok = int(f_stream.shape[0])
    seq_ids: List[int] = []
    for idx in range(0, n_tok, 2):
        if idx > 0 and sep_ids:
            seq_ids.extend(sep_ids)
        seq_ids.extend([audio_tok_id] * min(2, n_tok - idx))
    new_ids = ids_1d[:first_p] + seq_ids + ids_1d[last_p + 1 :]
    batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}

    orig_fn = full_omni.model.get_audio_features
    feat_dev = f_stream.to(device=device)

    def _fake_get_audio_features(input_features, feature_attention_mask):
        return feat_dev

    full_omni.model.get_audio_features = _fake_get_audio_features
    try:
        out = full_omni.generate(**batch, max_new_tokens=max_new_tokens, generation_mode="text", do_sample=False)
    finally:
        full_omni.model.get_audio_features = orig_fn

    plen = int(batch["input_ids"].shape[1])
    seq = out.sequences[0, plen : int(out.sequence_lengths[0])]
    return processor.tokenizer.decode(seq, skip_special_tokens=True).strip()


@torch.no_grad()
def run_interleaved_speech_gen(
    full_omni: Any,
    processor: Any,
    wav_16k: np.ndarray,
    f_stream: torch.Tensor,
    sys_prompt: str,
    device: str,
    max_new_tokens: int = 320,
) -> Dict[str, Any]:
    """Run LFM3-Omni native interleaved text+audio generation (DepthDecoder) on 160 ms continuous features."""
    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "audio", "audio": np.asarray(wav_16k, dtype=np.float32)}]},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    audio_tok_id = int(full_omni.config.audio_token_id)
    ids_1d = batch["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
    first_p, last_p = pos[0], pos[-1]
    n_tok = int(f_stream.shape[0])
    new_ids = ids_1d[:first_p] + [audio_tok_id] * n_tok + ids_1d[last_p + 1 :]
    batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}

    orig_fn = full_omni.model.get_audio_features
    feat_dev = f_stream.to(device=device)

    def _fake_get_audio_features(input_features, feature_attention_mask):
        return feat_dev

    full_omni.model.get_audio_features = _fake_get_audio_features
    try:
        torch.manual_seed(20261224)
        out = full_omni.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            generation_mode="interleaved",
            do_sample=False,
            audio_temperature=0.4,
            audio_repetition_penalty=1.2,
        )
    finally:
        full_omni.model.get_audio_features = orig_fn

    plen = int(batch["input_ids"].shape[1])
    seq = out.sequences[0, plen : int(out.sequence_lengths[0])]
    text_out = processor.tokenizer.decode(seq, skip_special_tokens=True).strip()
    n_frames = int(out.audio_lengths[0].item())
    eos_code = int(full_omni.config.audio_eos_code)
    frames_list: List[List[int]] = []
    if n_frames > 0:
        codes_12_f = out.audio_codes[0, :, :n_frames].detach().cpu().tolist()  # [12, F]
        for f_idx in range(n_frames):
            fr = [int(codes_12_f[cb][f_idx]) for cb in range(12)]
            if any(c == eos_code or c < 0 for c in fr):
                break
            frames_list.append(fr)
    return {
        "text": text_out,
        "num_raw_frames": n_frames,
        "num_valid_frames": len(frames_list),
        "frames": frames_list,
    }


def render_stereo_m4a(
    user_16k: np.ndarray,
    asst_24k: Sequence[float],
    out_m4a: Path,
) -> Dict[str, Any]:
    """Render mobile-playable stereo AAC .m4a (70L/30R user + 30L/70R assistant, 128 kbps, +faststart)."""
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    user_24k = resample_poly(np.asarray(user_16k, dtype=np.float32), 3, 2).astype(np.float32)
    asst_arr = np.asarray(asst_24k, dtype=np.float32)

    # Sequential conversation mix: user speech -> 240 ms natural pause -> assistant speech -> 300 ms tail
    gap = np.zeros(int(0.24 * 24000), dtype=np.float32)
    tail = np.zeros(int(0.30 * 24000), dtype=np.float32)

    # Normalize each track gently to ~ -18 dBFS RMS so both voices are clear
    def _norm(x: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
        if x.size == 0:
            return x
        rms = float(np.sqrt(np.mean(x ** 2)))
        if rms < 1e-5:
            return x
        g = min(4.0, target_rms / rms)
        y = x * g
        pk = float(np.max(np.abs(y)))
        if pk > 0.92:
            y = y * (0.92 / pk)
        return y

    u_n = _norm(user_24k)
    a_n = _norm(asst_arr)
    total_len = len(u_n) + len(gap) + len(a_n) + len(tail)
    u_full = np.zeros(total_len, dtype=np.float32)
    a_full = np.zeros(total_len, dtype=np.float32)
    u_full[: len(u_n)] = u_n
    a_start = len(u_n) + len(gap)
    a_full[a_start : a_start + len(a_n)] = a_n

    # Stereo panning: User 70L/30R + Assistant 30L/70R
    left = 0.70 * u_full + 0.30 * a_full
    right = 0.30 * u_full + 0.70 * a_full
    peak = float(max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6))
    if peak > 0.94:
        scale = 0.94 / peak
        left *= scale
        right *= scale

    stereo = np.stack([left, right], axis=-1).reshape(-1)
    tmp_wav = out_m4a.with_suffix(".tmp.wav")
    # Write stereo PCM16 WAV
    import wave

    pcm16 = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16.tobytes())

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(tmp_wav),
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(out_m4a),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    try:
        tmp_wav.unlink()
    except OSError:
        pass
    if proc.returncode != 0 or not out_m4a.is_file():
        raise RuntimeError(f"ffmpeg m4a failed: {proc.stderr.strip()}")

    # Verify via ffprobe
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size,bit_rate:stream=codec_name,channels,sample_rate",
            "-of",
            "json",
            str(out_m4a),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    probe_json = json.loads(probe.stdout) if probe.returncode == 0 else {}
    return {"path": str(out_m4a), "ffprobe": probe_json}


def evaluate_one_model(
    label: str,
    full_omni: Any,
    processor: Any,
    ood_samples: List[Dict[str, Any]],
    human_samples: List[Dict[str, Any]],
    dev: str,
    dtype: torch.dtype,
    *,
    think_bridge: bool = False,
) -> Dict[str, Any]:
    """Evaluate one model (Stock / S1-A / S1-B) across all 7 OOD + 3 human samples."""
    print(f"\n==================== EVAL: {label} ====================", flush=True)
    all_samples = ood_samples + human_samples

    # 1. Pure-text Chinese QA gatekeeper (7 OOD samples)
    text_qa_res: Dict[str, Any] = {}
    for s in ood_samples:
        sid = s["sample_id"]
        ans = RD.run_text_qa(full_omni, processor, s["user_text"], dev)
        ev = classify_qa_response(sid, s["user_text"], ans, s["gt_assistant_text"])
        text_qa_res[sid] = {"user_text": s["user_text"], "response": ans, **ev}
        print(f"  [TextQA {s['tag']}] hit={ev['on_topic_direct_zh']} -> {ans[:75]}", flush=True)

    # 2. Extract 160 ms streaming features (uses current model's AudioProjector!)
    stream_feats: Dict[str, torch.Tensor] = {}
    speech_qa_res: Dict[str, Any] = {}
    speech_qa_official_res: Dict[str, Any] = {}
    asr_res: Dict[str, Any] = {}

    for s in all_samples:
        sid = s["sample_id"]
        feat_info = RD.extract_full_and_stream_features(full_omni, processor, s["wav_16k"], dev, dtype)
        f_stream = feat_info["f_stream_duplex"]
        stream_feats[sid] = f_stream

        # Continuous 160 ms streaming Speech QA (primary zh prompt)
        if think_bridge:
            raw_qa = run_audio_with_sep_probe(
                full_omni,
                processor,
                s["wav_16k"],
                f_stream,
                QA_SYSTEM_PROMPT,
                [],
                dev,
                max_new_tokens=240,
                enable_thinking=True,
            )
            think_txt, qa_resp = _split_think_answer(raw_qa)
        else:
            think_txt = ""
            qa_resp = RD.run_audio_text_gen(
                full_omni, processor, s["wav_16k"], QA_SYSTEM_PROMPT, dev, override_audio_features=f_stream
            )
        qa_ev = classify_qa_response(sid, s["user_text"], qa_resp, s.get("gt_assistant_text", ""))
        speech_qa_res[sid] = {
            "tag": s["tag"],
            "kind": s["kind"],
            "voice": s["voice"],
            "user_text": s["user_text"],
            "gt_assistant_text": s.get("gt_assistant_text", ""),
            "think_text": think_txt,
            "response": qa_resp,
            **qa_ev,
        }

        # Official "Respond in text." streaming Speech QA on OOD
        if s["kind"] == "ood_minimax":
            if think_bridge:
                raw_off = run_audio_with_sep_probe(
                    full_omni,
                    processor,
                    s["wav_16k"],
                    f_stream,
                    OFFICIAL_TEXT_SYS,
                    [],
                    dev,
                    max_new_tokens=240,
                    enable_thinking=True,
                )
                _, qa_off = _split_think_answer(raw_off)
            else:
                qa_off = RD.run_audio_text_gen(
                    full_omni, processor, s["wav_16k"], OFFICIAL_TEXT_SYS, dev, override_audio_features=f_stream
                )
            qa_off_ev = classify_qa_response(sid, s["user_text"], qa_off, s.get("gt_assistant_text", ""))
            speech_qa_official_res[sid] = {"response": qa_off, **qa_off_ev}

        # Continuous 160 ms streaming ASR + Offline full ASR
        asr_stream = RD.run_audio_text_gen(
            full_omni, processor, s["wav_16k"], ASR_SYSTEM_PROMPT, dev, override_audio_features=f_stream
        )
        asr_full = RD.run_audio_text_gen(
            full_omni, processor, s["wav_16k"], ASR_SYSTEM_PROMPT, dev, override_audio_features=None
        )
        cer_s = round(zh_cer(s["user_text"], asr_stream), 4)
        cer_f = round(zh_cer(s["user_text"], asr_full), 4)
        asr_res[sid] = {
            "tag": s["tag"],
            "kind": s["kind"],
            "ref_text": s["user_text"],
            "stream_asr_hyp": asr_stream,
            "stream_asr_cer": cer_s,
            "full_asr_hyp": asr_full,
            "full_asr_cer": cer_f,
        }

        print(
            f"  [{s['tag']}] QA(direct={qa_ev['on_topic_direct_zh']}, echo={qa_ev['is_asr_echo']}, "
            f"eng={qa_ev['english_drift']}, tool={qa_ev['has_tool_call']})={qa_resp}\n"
            f"        ASR stream_cer={cer_s:.4f} full_cer={cer_f:.4f} hyp={asr_stream}",
            flush=True,
        )

    ood_ids = [s["sample_id"] for s in ood_samples]
    non_e09_ids = [i for i in ood_ids if i != "test_E09_open_qa"]
    hum_ids = [s["sample_id"] for s in human_samples]

    def _mean(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    summary = {
        "ood_speech_qa_direct_zh": sum(1 for i in ood_ids if speech_qa_res[i]["on_topic_direct_zh"]),
        "ood_total": len(ood_ids),
        "ood_speech_qa_asr_echo": sum(1 for i in ood_ids if speech_qa_res[i]["is_asr_echo"]),
        "ood_speech_qa_english_drift": sum(1 for i in ood_ids if speech_qa_res[i]["english_drift"]),
        "ood_speech_qa_tool_call": sum(1 for i in ood_ids if speech_qa_res[i]["has_tool_call"]),
        "ood_speech_qa_text_cer_mean": _mean(
            [speech_qa_res[i]["text_cer_vs_gt"] for i in ood_ids if speech_qa_res[i]["text_cer_vs_gt"] is not None]
        ),
        "ood_official_prompt_direct_zh": sum(1 for i in ood_ids if speech_qa_official_res[i]["on_topic_direct_zh"]),
        "human_speech_qa_direct_zh": sum(1 for i in hum_ids if speech_qa_res[i]["on_topic_direct_zh"]),
        "human_total": len(hum_ids),
        "human_speech_qa_asr_echo": sum(1 for i in hum_ids if speech_qa_res[i]["is_asr_echo"]),
        "text_qa_gatekeeper_direct_zh": sum(1 for i in ood_ids if text_qa_res[i]["on_topic_direct_zh"]),
        "ood_stream_asr_cer_mean": _mean([asr_res[i]["stream_asr_cer"] for i in ood_ids]),
        "ood_stream_asr_cer_non_e09": _mean([asr_res[i]["stream_asr_cer"] for i in non_e09_ids]),
        "ood_full_asr_cer_mean": _mean([asr_res[i]["full_asr_cer"] for i in ood_ids]),
        "e09_stream_asr_cer": asr_res["test_E09_open_qa"]["stream_asr_cer"],
        "e09_full_asr_cer": asr_res["test_E09_open_qa"]["full_asr_cer"],
        "e09_stream_asr_hyp": asr_res["test_E09_open_qa"]["stream_asr_hyp"],
        "human_stream_asr_cer_mean": _mean([asr_res[i]["stream_asr_cer"] for i in hum_ids]),
        "human_full_asr_cer_mean": _mean([asr_res[i]["full_asr_cer"] for i in hum_ids]),
    }
    print(f"  [SUMMARY {label}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return {
        "summary": summary,
        "text_qa": text_qa_res,
        "speech_qa": speech_qa_res,
        "speech_qa_official": speech_qa_official_res,
        "asr": asr_res,
        "_stream_feats": stream_feats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Stage-1 P0-1 & P0-2 evaluator.")
    parser.add_argument("--ckpt-a", type=Path, required=True, help="Path to Arm S1-A checkpoint dir (best or final)")
    parser.add_argument("--ckpt-b", type=Path, required=True, help="Path to Arm S1-B checkpoint dir (best or final)")
    parser.add_argument("--ckpt-c", type=Path, default=None, help="Optional Arm S1-C (think-bridge) checkpoint dir")
    parser.add_argument("--best-override", choices=["s1_a", "s1_b", "s1_c"], default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    ood_samples, human_samples, _ = RD.build_samples()
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    # 1. Evaluate Stock, S1-A, S1-B
    res_stock = evaluate_one_model("Stock", full_omni, processor, ood_samples, human_samples, dev, dtype)
    res_stock.pop("_stream_feats", None)

    with apply_stage1_checkpoint(full_omni, args.ckpt_a, dev, dtype) as cfg_a:
        res_a = evaluate_one_model("S1-A (LM_LoRA_only)", full_omni, processor, ood_samples, human_samples, dev, dtype)
        res_a.pop("_stream_feats", None)

    with apply_stage1_checkpoint(full_omni, args.ckpt_b, dev, dtype) as cfg_b:
        res_b = evaluate_one_model("S1-B (LM_LoRA+Projector)", full_omni, processor, ood_samples, human_samples, dev, dtype)
        res_b.pop("_stream_feats", None)

    res_c: Optional[Dict[str, Any]] = None
    if args.ckpt_c is not None:
        with apply_stage1_checkpoint(full_omni, args.ckpt_c, dev, dtype) as cfg_c:
            res_c = evaluate_one_model(
                "S1-C (LM_LoRA + Think-ASR Bridge)",
                full_omni,
                processor,
                ood_samples,
                human_samples,
                dev,
                dtype,
                think_bridge=bool(cfg_c.get("think_bridge", True)),
            )
            res_c.pop("_stream_feats", None)

    # Select best Stage-1 checkpoint (prioritize OOD direct_zh, then human direct_zh, then lower E09/stream ASR CER)
    def _score(r: Dict[str, Any]) -> Tuple[int, int, int, float, float]:
        s = r["summary"]
        return (
            int(s["ood_speech_qa_direct_zh"]),
            int(s["human_speech_qa_direct_zh"]),
            int(s["text_qa_gatekeeper_direct_zh"]),
            -float(s["ood_stream_asr_cer_mean"]),
            -float(s["e09_stream_asr_cer"]),
        )

    candidates: Dict[str, Tuple[Path, Dict[str, Any], bool]] = {
        "s1_a": (args.ckpt_a, res_a, False),
        "s1_b": (args.ckpt_b, res_b, False),
    }
    if args.ckpt_c is not None and res_c is not None:
        candidates["s1_c"] = (args.ckpt_c, res_c, True)

    if args.best_override and args.best_override in candidates:
        best_arm = args.best_override
    else:
        best_arm = max(candidates.keys(), key=lambda k: _score(candidates[k][1]))
    best_ckpt, best_res, best_think_bridge = candidates[best_arm]

    print(f"\n[Select] Best Stage-1 checkpoint: {best_arm} ({best_ckpt})", flush=True)

    # 2. Protocol Defragmentation Isolation Probe on Best Stage-1 Checkpoint
    #    Compare: P1a (continuous) vs P1b (single non-terminating <|mixed_end|>) vs v6_onset_only (3-token turn-end)
    print("\n==================== PROTOCOL ISOLATION PROBE (Best Stage-1) ====================", flush=True)
    proto_results: Dict[str, Any] = {}
    proto_specs = {
        "p1a_continuous": [],
        "p1b_single_non_term": ["<|mixed_end|>"],
        "v6_fragmented_3tok": ["<|im_end|>", "<|text_end|>", "<|im_start|>"],
    }

    with apply_stage1_checkpoint(full_omni, best_ckpt, dev, dtype):
        # Extract 160 ms stream features under best checkpoint's projector
        best_feats: Dict[str, torch.Tensor] = {}
        for s in ood_samples:
            fi = RD.extract_full_and_stream_features(full_omni, processor, s["wav_16k"], dev, dtype)
            best_feats[s["sample_id"]] = fi["f_stream_duplex"]

        for pname, seps in proto_specs.items():
            per_sample: Dict[str, Any] = {}
            for s in ood_samples:
                sid = s["sample_id"]
                raw_qa = run_audio_with_sep_probe(
                    full_omni,
                    processor,
                    s["wav_16k"],
                    best_feats[sid],
                    QA_SYSTEM_PROMPT,
                    seps,
                    dev,
                    max_new_tokens=240,
                    enable_thinking=best_think_bridge,
                )
                think_q, qa_out = _split_think_answer(raw_qa) if best_think_bridge else ("", raw_qa)
                qa_ev = classify_qa_response(sid, s["user_text"], qa_out, s["gt_assistant_text"])
                asr_out = run_audio_with_sep_probe(
                    full_omni, processor, s["wav_16k"], best_feats[sid], ASR_SYSTEM_PROMPT, seps, dev
                )
                asr_cer = round(zh_cer(s["user_text"], asr_out), 4)
                per_sample[sid] = {
                    "tag": s["tag"],
                    "think_text": think_q,
                    "qa_response": qa_out,
                    **qa_ev,
                    "asr_hyp": asr_out,
                    "asr_cer": asr_cer,
                }
            ood_ids = [s["sample_id"] for s in ood_samples]
            proto_results[pname] = {
                "sep_tokens": seps,
                "ood_qa_direct_zh": sum(1 for i in ood_ids if per_sample[i]["on_topic_direct_zh"]),
                "ood_qa_text_cer_mean": round(
                    sum(per_sample[i]["text_cer_vs_gt"] for i in ood_ids) / len(ood_ids), 4
                ),
                "ood_asr_cer_mean": round(
                    sum(per_sample[i]["asr_cer"] for i in ood_ids) / len(ood_ids), 4
                ),
                "per_sample": per_sample,
            }
            print(
                f"  [Proto {pname}] QA direct_zh={proto_results[pname]['ood_qa_direct_zh']}/7 "
                f"text_cer={proto_results[pname]['ood_qa_text_cer_mean']:.4f} "
                f"ASR_CER={proto_results[pname]['ood_asr_cer_mean']:.4f}",
                flush=True,
            )

        # 3. Frozen DepthDecoder Voice Output Test on 4 OOD samples (E03, E05, E10, E09)
        print("\n==================== DEPTHDECODER VOICE OUTPUT TEST ====================", flush=True)
        voice_targets = ["test_E03_backchannel", "test_E05_side_talk", "test_E10_open_qa", "test_E09_open_qa"]
        sample_by_id = {s["sample_id"]: s for s in ood_samples}
        depth_raw_outputs: Dict[str, Any] = {}
        for sid in voice_targets:
            s = sample_by_id[sid]
            depth_raw_outputs[sid] = {}
            for mode_tag, sprompt in [
                ("zh_qa_prompt", QA_SYSTEM_PROMPT),
                ("official_interleaved_prompt", OFFICIAL_INTERLEAVED_SYS),
            ]:
                gen = run_interleaved_speech_gen(
                    full_omni, processor, s["wav_16k"], best_feats[sid], sprompt, dev
                )
                pcm_24k: List[float] = []
                dur_s = 0.0
                if gen["frames"]:
                    pcm_24k, _ = LH.decode_liquid_codec_to_wav(
                        gen["frames"], model_dir=str(MODEL_DIR), device=dev
                    )
                    dur_s = round(len(pcm_24k) / 24000.0, 2)
                depth_raw_outputs[sid][mode_tag] = {
                    "text": gen["text"],
                    "num_valid_frames": gen["num_valid_frames"],
                    "audio_dur_s": dur_s,
                    "qa_eval": classify_qa_response(sid, s["user_text"], gen["text"], s["gt_assistant_text"]),
                    "_pcm_24k": pcm_24k,
                }
                print(
                    f"  [Depth {s['tag']} {mode_tag}] frames={gen['num_valid_frames']} ({dur_s}s) "
                    f"txt={gen['text']}",
                    flush=True,
                )

    # 4. Transcribe decoded DepthDecoder audio with clean STOCK LFM3-Omni ASR & render .m4a previews!
    print("\n==================== DEPTHDECODER AUDIO SELF-ASR & M4A PREVIEW ====================", flush=True)
    depth_report: Dict[str, Any] = {}
    sample_by_id = {s["sample_id"]: s for s in ood_samples}
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    rendered_m4as: List[Dict[str, Any]] = []

    for sid, modes in depth_raw_outputs.items():
        s = sample_by_id[sid]
        depth_report[sid] = {"tag": s["tag"], "title": s["title"], "user_text": s["user_text"], "modes": {}}
        best_mode_for_m4a = None
        for mode_tag, info in modes.items():
            pcm_24k = info.pop("_pcm_24k")
            asr_hyp = ""
            align_cer = None
            if pcm_24k and len(pcm_24k) > 2400:
                pcm_16k = np.asarray(LH.resample_24k_to_16k(pcm_24k), dtype=np.float32)
                asr_hyp = RD.run_audio_text_gen(full_omni, processor, pcm_16k, ASR_SYSTEM_PROMPT, dev)
                align_cer = round(zh_cer(info["text"], asr_hyp), 4) if info["text"] else None
            info["decoded_audio_stock_asr"] = asr_hyp
            info["audio_vs_text_cer"] = align_cer
            depth_report[sid]["modes"][mode_tag] = info
            print(
                f"  [AudioASR {s['tag']} {mode_tag}] text={info['text'][:45]!r} | "
                f"audio_asr={asr_hyp[:45]!r} | align_cer={align_cer}",
                flush=True,
            )
            # Pick best mode for preview m4a (prefer zh_qa_prompt if it produced frames & Chinese text)
            if mode_tag == "zh_qa_prompt" and pcm_24k and len(pcm_24k) > 2400:
                best_mode_for_m4a = (mode_tag, pcm_24k, info)
            elif best_mode_for_m4a is None and pcm_24k and len(pcm_24k) > 2400:
                best_mode_for_m4a = (mode_tag, pcm_24k, info)

        if best_mode_for_m4a is not None:
            mtag, pcm_24k, minfo = best_mode_for_m4a
            out_m4a = args.preview_dir / f"{s['tag']}_{best_arm}_{mtag}_preview.m4a"
            m4a_meta = render_stereo_m4a(s["wav_16k"], pcm_24k, out_m4a)
            m4a_meta["sample_id"] = sid
            m4a_meta["mode"] = mtag
            m4a_meta["text"] = minfo["text"]
            m4a_meta["decoded_audio_stock_asr"] = minfo["decoded_audio_stock_asr"]
            m4a_meta["audio_vs_text_cer"] = minfo["audio_vs_text_cer"]
            rendered_m4as.append(m4a_meta)
            print(f"  [Preview] Rendered {out_m4a} (ffprobe ok={bool(m4a_meta['ffprobe'])})", flush=True)

    # Save unified report JSON
    report = {
        "meta": {
            "model_dir": str(MODEL_DIR),
            "ckpt_a": str(args.ckpt_a),
            "ckpt_b": str(args.ckpt_b),
            "best_arm": best_arm,
            "best_ckpt": str(best_ckpt),
            "device": dev,
            "dtype": str(dtype),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "models": {
            "stock": res_stock,
            "s1_a": res_a,
            "s1_b": res_b,
            **({"s1_c": res_c} if res_c is not None else {}),
        },
        "protocol_isolation_best_stage1": proto_results,
        "depth_decoder_voice_test": {
            "tested_arm": best_arm,
            "samples": depth_report,
            "rendered_m4as": rendered_m4as,
        },
    }
    report_path = args.out_dir / "p0_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {report_path} in {report['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
