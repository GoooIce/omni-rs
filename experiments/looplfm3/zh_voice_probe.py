#!/usr/bin/env python3
"""Gate 0 probes + stock LFM3-Omni-2B Chinese TTS / dialogue baseline evaluation.

Measures:
  1. All 28 user recordings: LFM3-Omni ASR transcript check + speaker acoustic profile
     (voiced F0 + 20-dim MFCC speaker centroid) + LiquidCodec encode->decode fidelity ceiling.
  2. Gate 0 Probe A: Whether stock LFM3-Omni multi-turn `audio_out` prefix transfers the
     user's voice timbre zero-shot.
  3. Stock LFM3-Omni-2B baselines on strictly held-out Chinese sets:
     - 10 held-out reading sentences (chinese-speech-generation-v1 dev-read + basersi zh_test)
     - 10 held-out Chinese dialogue prompts in `interleaved` mode (5 dev-talk + 5 natural QA)
       measuring text quality, audio-vs-text alignment CER, EOS completion, F0, and speaker similarity.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B"
VOICE_DIR = REPO_ROOT / "artifacts" / "my_voice"
PROBE_DIR = VOICE_DIR / "probe"
EVAL_JSON = REPO_ROOT / "docs" / "eval" / "chinese-speech-generation-v1.json"

ZH_TEST_READING = [
    {"id": "zh_test_01", "text": "清晨的阳光洒在青石小路上，空气格外清新。"},
    {"id": "zh_test_02", "text": "山谷间飘来阵阵花香，溪水顺着岩石缓缓流淌。"},
    {"id": "zh_test_03", "text": "夜幕降临后，城市的霓虹灯光倒映在宽阔的江面上。"},
    {"id": "zh_test_04", "text": "周末的集市热闹非凡，摊位上摆满了新鲜的水果和蔬菜。"},
    {"id": "zh_test_05", "text": "悠扬的钢琴声从音乐厅里传出，吸引路人驻足聆听。"},
]

OPEN_ZH_DIALOGUE = [
    {"id": "open_dlg_01", "prompt": "用一两句自然的中文介绍一下你自己。"},
    {"id": "open_dlg_02", "prompt": "明天早上七点我要赶早班飞机，给我两句简短的提醒。"},
    {"id": "open_dlg_03", "prompt": "为什么下雨后空气闻起来会更清新？用两句口语解释一下。"},
    {"id": "open_dlg_04", "prompt": "我写代码写得有点累了，用中文简短安慰我一下。"},
    {"id": "open_dlg_05", "prompt": "请用中文回答：在本地运行语音模型有什么好处？两句话就够。"},
]


def norm_zh(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", s)


def edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def zh_cer(ref: str, hyp: str) -> float:
    a, b = norm_zh(ref), norm_zh(hyp)
    if not a:
        return 0.0 if not b else 1.0
    return edit_distance(a, b) / len(a)


def extract_voice_features(wav_24k: np.ndarray, sr: int = 24000) -> Dict[str, Any]:
    """Compute voiced median F0 and L2-normalized 20-dim MFCC (c1..c20) timbre vector."""
    y = np.asarray(wav_24k, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=-1)
    if len(y) < sr // 4:
        return {"f0_hz": 0.0, "mfcc_vec": np.zeros(20, dtype=np.float32), "dur_sec": len(y) / sr}
    trimmed, _ = librosa.effects.trim(y, top_db=34)
    if len(trimmed) < sr // 5:
        trimmed = y
    rms = librosa.feature.rms(y=trimmed, frame_length=1024, hop_length=256)[0]
    f0 = librosa.yin(trimmed, fmin=55, fmax=400, sr=sr, frame_length=1024, hop_length=256)
    mfcc = librosa.feature.mfcc(y=trimmed, sr=sr, n_mfcc=21, n_fft=1024, hop_length=256)[1:, :]  # drop c0 energy
    n_m = min(len(rms), len(f0), mfcc.shape[1])
    thresh = np.percentile(rms[:n_m], 35)
    mask = rms[:n_m] > max(thresh, 1e-4)
    if not mask.any():
        mask = np.ones(n_m, dtype=bool)
    f0_v = f0[:n_m][mask]
    f0_v = f0_v[(f0_v > 60) & (f0_v < 360)]
    f0_med = float(np.median(f0_v)) if len(f0_v) else 0.0
    vec = mfcc[:, :n_m][:, mask].mean(axis=1).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm
    return {"f0_hz": round(f0_med, 1), "mfcc_vec": vec, "dur_sec": round(len(y) / sr, 2)}


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@torch.no_grad()
def run_lfm3_asr(model, processor, wav_24k: np.ndarray, device: str) -> str:
    wav_16k = resample_poly(np.asarray(wav_24k, dtype=np.float32), 2, 3).astype(np.float32)
    conv = [
        {"role": "system", "content": "Perform ASR in Chinese."},
        {"role": "user", "content": [{"type": "audio", "audio": wav_16k}]},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    out = model.generate(**batch, max_new_tokens=160, generation_mode="text")
    seq = out.sequences[0, batch["input_ids"].shape[1] : int(out.sequence_lengths[0])]
    return processor.decode(seq, skip_special_tokens=True).strip()


@torch.no_grad()
def run_lfm3_tts(
    model,
    codec,
    processor,
    text: str,
    sys_prompt: str,
    device: str,
    *,
    max_frames: int = 160,
    audio_temperature: float = 0.0,
) -> Dict[str, Any]:
    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": text},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    out = model.generate(
        **batch,
        max_new_tokens=max_frames,
        generation_mode="audio",
        audio_temperature=audio_temperature,
        audio_repetition_penalty=1.2,
        return_audio_eos=True,
    )
    n_tot = int(out.audio_lengths[0].item())
    codes_all = out.audio_codes[0, :, :n_tot]  # [12, T]
    eos_code = int(model.config.audio_eos_code)
    ended_eos = n_tot > 0 and bool((codes_all[:, -1] == eos_code).any().item())
    codes_clean = codes_all[:, :-1] if ended_eos else codes_all
    if codes_clean.shape[1] == 0:
        return {"wav": np.zeros(2400, dtype=np.float32), "ended_eos": ended_eos, "n_frames": 0}
    wav = codec.decode(codes_clean.unsqueeze(0)).audio_values[0].squeeze(0).float().cpu().numpy()
    return {"wav": wav, "ended_eos": ended_eos, "n_frames": int(codes_clean.shape[1])}


@torch.no_grad()
def run_lfm3_interleaved(
    model,
    codec,
    processor,
    prompt: str,
    device: str,
    *,
    max_slots: int = 360,
    audio_temperature: float = 0.0,
) -> Dict[str, Any]:
    conv = [
        {"role": "system", "content": "Respond with interleaved text and audio."},
        {"role": "user", "content": prompt},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    out = model.generate(
        **batch,
        max_new_tokens=max_slots,
        generation_mode="interleaved",
        audio_temperature=audio_temperature,
        audio_repetition_penalty=1.2,
        return_audio_eos=True,
    )
    seq = out.sequences[0, batch["input_ids"].shape[1] : int(out.sequence_lengths[0])]
    text = processor.decode(seq, skip_special_tokens=True).strip()
    n_tot = int(out.audio_lengths[0].item())
    codes_all = out.audio_codes[0, :, :n_tot]
    eos_code = int(model.config.audio_eos_code)
    ended_eos = n_tot > 0 and bool((codes_all[:, -1] == eos_code).any().item())
    codes_clean = codes_all[:, :-1] if ended_eos else codes_all
    if codes_clean.shape[1] == 0:
        wav = np.zeros(2400, dtype=np.float32)
    else:
        wav = codec.decode(codes_clean.unsqueeze(0)).audio_values[0].squeeze(0).float().cpu().numpy()
    return {"text": text, "wav": wav, "ended_eos": ended_eos, "n_frames": int(codes_clean.shape[1])}


@torch.no_grad()
def run_multiturn_audio_out_probe(
    model,
    codec,
    processor,
    ref_text: str,
    ref_wav_24k: np.ndarray,
    target_text: str,
    device: str,
) -> Dict[str, Any]:
    """Test whether feeding user's LiquidCodec frames as turn-1 assistant `audio_out` transfers voice."""
    wav_t = torch.tensor(ref_wav_24k, dtype=next(codec.parameters()).dtype, device=device).unsqueeze(0)
    enc_codes = codec.encode(wav_t).audio_codes[0].transpose(0, 1).contiguous()  # [F, 12]
    eos_code = int(model.config.audio_eos_code)
    eos_frame = torch.full((1, enc_codes.shape[1]), eos_code, dtype=torch.long, device=device)
    ref_codes_with_eos = torch.cat([enc_codes, eos_frame], dim=0)  # [F+1, 12]

    # Build 2-turn conversation with exact `<|audio_start|>` + (F+1) `<|audio_out|>` placeholders in assistant turn 1
    conv = [
        {"role": "system", "content": "Perform TTS in Chinese."},
        {"role": "user", "content": ref_text},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "<|audio_start|>"}]
            + [{"type": "audio_out"} for _ in range(ref_codes_with_eos.shape[0])],
        },
        {"role": "user", "content": target_text},
    ]
    text_str = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    ids = processor.tokenizer(text_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    attn = torch.ones_like(ids)
    n_ph = int((ids == model.config.audio_out_token_id).sum().item())
    assert n_ph == ref_codes_with_eos.shape[0], f"placeholder mismatch {n_ph} vs {ref_codes_with_eos.shape[0]}"

    out = model.generate(
        input_ids=ids,
        attention_mask=attn,
        audio_out_codes=ref_codes_with_eos,
        max_new_tokens=160,
        generation_mode="audio",
        audio_temperature=0.0,
        audio_repetition_penalty=1.2,
        return_audio_eos=True,
    )
    n_tot = int(out.audio_lengths[0].item())
    codes_all = out.audio_codes[0, :, :n_tot]
    ended_eos = n_tot > 0 and bool((codes_all[:, -1] == eos_code).any().item())
    codes_clean = codes_all[:, :-1] if ended_eos else codes_all
    wav = (
        codec.decode(codes_clean.unsqueeze(0)).audio_values[0].squeeze(0).float().cpu().numpy()
        if codes_clean.shape[1] > 0
        else np.zeros(2400, dtype=np.float32)
    )
    return {"wav": wav, "ended_eos": ended_eos, "n_frames": int(codes_clean.shape[1])}


def main() -> None:
    t0 = time.time()
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading LFM3-Omni-2B + LiquidCodec on {device} (bf16)...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, trust_remote_code=True, dtype=torch.bfloat16
    ).to(device).eval()
    codec = processor.audio_tokenizer.to(device).eval()
    codec_dtype = next(codec.parameters()).dtype
    print(f"Loaded in {time.time() - t0:.1f}s (codec dtype={codec_dtype})", flush=True)

    manifest = json.loads((VOICE_DIR / "manifest.json").read_text(encoding="utf-8"))
    eval_suite = json.loads(EVAL_JSON.read_text(encoding="utf-8"))

    # 1. Audit all 28 user recordings + speaker centroid + LiquidCodec roundtrip
    print("\n=== 1. USER RECORDINGS AUDIT (28 CLIPS) ===", flush=True)
    user_vecs = []
    user_f0s = []
    clip_audit = []
    for it in manifest["items"]:
        wav_24k, _ = sf.read(VOICE_DIR / it["wav_24k"], dtype="float32")
        feat = extract_voice_features(wav_24k, 24000)
        user_vecs.append(feat["mfcc_vec"])
        user_f0s.append(feat["f0_hz"])
        hyp = run_lfm3_asr(model, processor, wav_24k, device)
        c = zh_cer(it["text"], hyp)
        clip_audit.append({
            "id": it["id"], "f0_hz": feat["f0_hz"], "dur_sec": feat["dur_sec"],
            "lfm3_asr_cer_pct": round(c * 100, 1), "ref": it["text"], "hyp": hyp,
        })
        flag = "WARN" if c > 0.15 else "OK  "
        print(f"  [{flag}] {it['id']} | F0={feat['f0_hz']:5.1f}Hz | LFM3_ASR_CER={c*100:4.1f}% | {hyp[:46]}", flush=True)

    user_centroid = np.mean(user_vecs, axis=0)
    user_centroid = user_centroid / max(float(np.linalg.norm(user_centroid)), 1e-6)
    user_self_sim = float(np.mean([cos_sim(v, user_centroid) for v in user_vecs]))
    user_f0_med = float(np.median(user_f0s))
    print(f"  User centroid: median_F0={user_f0_med:.1f}Hz, self_MFCC_cos={user_self_sim:.4f}, mean_LFM3_ASR_CER={np.mean([r['lfm3_asr_cer_pct'] for r in clip_audit]):.2f}%", flush=True)

    # LiquidCodec roundtrip check on zh_01 and zh_16
    codec_rt = []
    for cid in ("zh_01", "zh_16"):
        it = next(x for x in manifest["items"] if x["id"] == cid)
        wav_24k, _ = sf.read(VOICE_DIR / it["wav_24k"], dtype="float32")
        with torch.no_grad():
            wav_t = torch.tensor(wav_24k, dtype=codec_dtype, device=device).unsqueeze(0)
            codes = codec.encode(wav_t).audio_codes
            rec = codec.decode(codes).audio_values[0].squeeze(0).float().cpu().numpy()
        sf.write(PROBE_DIR / f"codec_rt_{cid}.wav", rec, 24000)
        f_orig = extract_voice_features(wav_24k, 24000)
        f_rec = extract_voice_features(rec, 24000)
        hyp = run_lfm3_asr(model, processor, rec, device)
        row = {
            "id": cid, "n_frames": int(codes.shape[-1]),
            "orig_f0": f_orig["f0_hz"], "rt_f0": f_rec["f0_hz"],
            "rt_mfcc_cos_to_user": round(cos_sim(f_rec["mfcc_vec"], user_centroid), 4),
            "rt_cer_pct": round(zh_cer(it["text"], hyp) * 100, 1),
        }
        codec_rt.append(row)
        print(f"  LiquidCodec RT {cid}: frames={row['n_frames']}, F0 {row['orig_f0']}->{row['rt_f0']}Hz, cos={row['rt_mfcc_cos_to_user']:.4f}, CER={row['rt_cer_pct']}%", flush=True)

    # 2. Gate 0 Probe A: Multi-turn audio_out continuation vs Stock TTS voices
    print("\n=== 2. GATE 0 PROBE A: MULTI-TURN AUDIO_OUT CONTINUATION ===", flush=True)
    ref_it = next(x for x in manifest["items"] if x["id"] == "zh_03")
    ref_wav, _ = sf.read(VOICE_DIR / ref_it["wav_24k"], dtype="float32")
    ref_wav_trim, _ = librosa.effects.trim(ref_wav, top_db=34)
    # Trim to <= 10s for clean context if needed, or keep full zh_03 (~12.9s)
    mt_rows = []
    for item in ZH_TEST_READING[:3]:
        out_mt = run_multiturn_audio_out_probe(model, codec, processor, ref_it["text"], ref_wav_trim, item["text"], device)
        sf.write(PROBE_DIR / f"gate0_mt_{item['id']}.wav", out_mt["wav"], 24000)
        fm = extract_voice_features(out_mt["wav"], 24000)
        hyp = run_lfm3_asr(model, processor, out_mt["wav"], device)
        row = {
            "id": item["id"], "f0_hz": fm["f0_hz"], "cos_user": round(cos_sim(fm["mfcc_vec"], user_centroid), 4),
            "cer_pct": round(zh_cer(item["text"], hyp) * 100, 1), "eos": out_mt["ended_eos"], "hyp": hyp,
        }
        mt_rows.append(row)
        print(f"  [MT audio_out] {item['id']} | F0={row['f0_hz']:5.1f}Hz | cos={row['cos_user']:.4f} | CER={row['cer_pct']:4.1f}% | eos={row['eos']} | {hyp}", flush=True)

    # 3. Stock TTS baselines on 10 held-out reading sentences
    print("\n=== 3. STOCK CHINESE TTS BASELINES (10 HELD-OUT READING) ===", flush=True)
    reading_10 = [
        {"id": x["id"], "text": x["prompt"]} for x in eval_suite["dev"] if x["category"] == "reading"
    ] + ZH_TEST_READING
    tts_baselines = {}
    for label, sys_p in [
        ("stock_default", "Perform TTS in Chinese."),
        ("stock_male", "Perform TTS in Chinese using a male voice."),
        ("stock_female", "Perform TTS in Chinese using a female voice."),
    ]:
        rows = []
        for idx, item in enumerate(reading_10):
            res = run_lfm3_tts(model, codec, processor, item["text"], sys_p, device)
            if idx < 3:
                sf.write(PROBE_DIR / f"{label}_{item['id']}.wav", res["wav"], 24000)
            fm = extract_voice_features(res["wav"], 24000)
            hyp = run_lfm3_asr(model, processor, res["wav"], device)
            rows.append({
                "id": item["id"], "f0_hz": fm["f0_hz"], "cos_user": round(cos_sim(fm["mfcc_vec"], user_centroid), 4),
                "cer_pct": round(zh_cer(item["text"], hyp) * 100, 1), "eos": res["ended_eos"], "hyp": hyp,
            })
        tts_baselines[label] = {
            "mean_f0_hz": round(float(np.mean([r["f0_hz"] for r in rows])), 1),
            "mean_cos_user": round(float(np.mean([r["cos_user"] for r in rows])), 4),
            "mean_cer_pct": round(float(np.mean([r["cer_pct"] for r in rows])), 2),
            "eos_rate_pct": round(100.0 * sum(r["eos"] for r in rows) / len(rows), 1),
            "items": rows,
        }
        s = tts_baselines[label]
        print(f"  [{label:14s}] F0={s['mean_f0_hz']:5.1f}Hz | cos_user={s['mean_cos_user']:.4f} | CER={s['mean_cer_pct']:5.2f}% | EOS={s['eos_rate_pct']}%", flush=True)

    # 4. Stock Chinese Interleaved Dialogue Baseline (5 dev-talk + 5 open QA)
    print("\n=== 4. STOCK CHINESE INTERLEAVED DIALOGUE BASELINE (10 PROMPTS) ===", flush=True)
    dlg_10 = [
        {"id": x["id"], "prompt": x["prompt"], "ref": x["reference"]}
        for x in eval_suite["dev"] if x["category"] == "dialogue"
    ] + [{"id": x["id"], "prompt": x["prompt"], "ref": None} for x in OPEN_ZH_DIALOGUE]
    dlg_rows = []
    for idx, item in enumerate(dlg_10):
        res = run_lfm3_interleaved(model, codec, processor, item["prompt"], device)
        if idx in (0, 5, 6, 7):
            sf.write(PROBE_DIR / f"stock_dlg_{item['id']}.wav", res["wav"], 24000)
        fm = extract_voice_features(res["wav"], 24000)
        hyp = run_lfm3_asr(model, processor, res["wav"], device)
        align_cer = zh_cer(res["text"], hyp) if res["text"] else 1.0
        ref_cer = zh_cer(item["ref"], hyp) if item["ref"] else None
        row = {
            "id": item["id"], "prompt": item["prompt"], "gen_text": res["text"], "asr_hyp": hyp,
            "align_cer_pct": round(align_cer * 100, 1),
            "ref_cer_pct": round(ref_cer * 100, 1) if ref_cer is not None else None,
            "f0_hz": fm["f0_hz"], "cos_user": round(cos_sim(fm["mfcc_vec"], user_centroid), 4),
            "eos": res["ended_eos"], "n_frames": res["n_frames"],
        }
        dlg_rows.append(row)
        print(
            f"  [DLG] {item['id']} | F0={row['f0_hz']:5.1f}Hz | cos={row['cos_user']:.4f} | alignCER={row['align_cer_pct']:5.1f}% | eos={row['eos']} | txt={res['text'][:24]} || asr={hyp[:24]}",
            flush=True,
        )

    report = {
        "user_profile": {
            "n_clips": len(clip_audit),
            "median_f0_hz": round(user_f0_med, 1),
            "self_mfcc_cos": round(user_self_sim, 4),
            "mean_lfm3_asr_cer_pct": round(float(np.mean([r["lfm3_asr_cer_pct"] for r in clip_audit])), 2),
        },
        "clip_audit": clip_audit,
        "codec_roundtrip": codec_rt,
        "gate0_multiturn_audio_out": mt_rows,
        "stock_tts_baselines": tts_baselines,
        "stock_dialogue_baseline": {
            "mean_f0_hz": round(float(np.mean([r["f0_hz"] for r in dlg_rows])), 1),
            "mean_cos_user": round(float(np.mean([r["cos_user"] for r in dlg_rows])), 4),
            "mean_align_cer_pct": round(float(np.mean([r["align_cer_pct"] for r in dlg_rows])), 2),
            "eos_rate_pct": round(100.0 * sum(r["eos"] for r in dlg_rows) / len(dlg_rows), 1),
            "items": dlg_rows,
        },
    }
    (PROBE_DIR / "probe_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved probe report to {PROBE_DIR / 'probe_report.json'} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
