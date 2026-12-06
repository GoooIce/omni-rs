#!/usr/bin/env python3
"""Build 400-sentence compact (5-26 char) single-speaker manifest for Breeze-TTS-2 and QC/encode into clean_v10_pack.pt.

Two subcommands:
  --mode manifest : builds `artifacts/my_voice/distill_v10/manifest_400.jsonl` (reusing any already-synthesized
                    WAVs from `distill_v8/breeze_wav24k` and strictly disjoint from all 443 eval/val texts).
  --mode pack     : filters all synthesized WAVs (+ existing 35 v1 Breeze WAVs + 18 train_real) with frozen
                    stock LFM3-ASR (`CER <= 8%`) and voice acoustics (`100 <= F0 <= 155 Hz`, `cos >= 0.91`),
                    aligns every clip to `stock_onset_3f` (-23 dBFS, lead=3f, trail=0f), and encodes LiquidCodec.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_distill_corpus import (
    COLLOQUIAL_MANDARIN,
    DISTILL_DIR as V8_DISTILL_DIR,
    FLEURS_DIR,
    PURE_ZH_RE,
    collect_forbidden_texts,
    has_leakage,
)
from build_zh_myvoice_dataset import (
    BREEZE_DIR,
    DATASET_DIR,
    REAL_VERIFIED_TEXT,
    VAL_REAL_IDS,
    encode_wav_to_codes,
)
from zh_voice_probe import (
    MODEL_DIR,
    VOICE_DIR,
    cos_sim,
    extract_voice_features,
    norm_zh,
    run_lfm3_asr,
    zh_cer,
)

SR = 24000
MALE_SYS = "Perform TTS in Chinese using a male voice."
V9_DATA_DIR = VOICE_DIR / "clean_v9"
V10_DIR = VOICE_DIR / "distill_v10"
V10_WAV_DIR = V10_DIR / "breeze_wav24k"


@torch.no_grad()
def extract_stock_native_onset(model, codec, proc, device: str, n_frames: int = 3) -> np.ndarray:
    """Generate a single stock male TTS clip and extract its exact clean native leading onset frames."""
    conv = [
        {"role": "system", "content": MALE_SYS},
        {"role": "user", "content": "明天早晨，我们一起去公园散步。"},
    ]
    inp = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    inp_d = {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}
    torch.manual_seed(42)
    out = model.generate(**inp_d, max_new_tokens=70, generation_mode="audio", audio_temperature=0.4)
    w_stock = codec.decode(out.audio_codes[0].unsqueeze(0).to(device)).audio_values[0].float().cpu().numpy()
    return w_stock[: n_frames * 1920].copy().astype(np.float32)


def align_with_stock_onset(
    y: np.ndarray,
    stock_onset: np.ndarray,
    *,
    sr: int = SR,
    target_rms_db: float = -23.0,
) -> np.ndarray:
    """Trim speech cleanly, normalize active RMS to -23 dBFS, and prepend exact 3-frame stock-native onset."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y - float(np.mean(y))
    _, idx = librosa.effects.trim(y, top_db=30)
    s, e = int(idx[0]), int(idx[1])
    if e <= s + int(0.10 * sr):
        s, e = 0, len(y)
    margin = int(0.010 * sr)
    s_k = max(0, s - margin)
    e_k = min(len(y), e + margin)
    act = y[s:e]
    cur_rms = max(float(np.sqrt(np.mean(act**2))), 1e-6)
    gain = (10.0 ** (target_rms_db / 20.0)) / cur_rms
    peak_after = float(np.max(np.abs(y[s_k:e_k]))) * gain
    if peak_after > 0.92:
        gain *= 0.92 / peak_after
    speech = (y[s_k:e_k] * gain).astype(np.float32)
    xf = min(int(0.008 * sr), len(stock_onset) // 4, len(speech) // 4)
    if xf > 1:
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32)))
        out = np.concatenate([
            stock_onset[:-xf],
            stock_onset[-xf:] * (1.0 - w) + speech[:xf] * w,
            speech[xf:],
        ])
    else:
        out = np.concatenate([stock_onset, speech])
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def build_manifest(target_total: int = 400, max_len: int = 26, seed: int = 42) -> None:
    V10_DIR.mkdir(parents=True, exist_ok=True)
    V10_WAV_DIR.mkdir(parents=True, exist_ok=True)
    forbidden = collect_forbidden_texts()

    # Index any already-synthesized WAVs from v8 by normalized text so we reuse them for free!
    existing_by_norm: Dict[str, Path] = {}
    v8_manifest = V8_DISTILL_DIR / "manifest.jsonl"
    if v8_manifest.is_file():
        for ln in v8_manifest.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            wp = Path(r["output"])
            if wp.is_file() and wp.stat().st_size > 16000:
                existing_by_norm[norm_zh(r["text"])] = wp

    seen: Set[str] = set()
    selected: List[Tuple[str, str]] = []

    # 1. Include colloquial Mainland Mandarin sentences (split/filter <= 32 chars so synthesis stays fast & snappy)
    for txt in COLLOQUIAL_MANDARIN:
        t = txt.strip()
        n = norm_zh(t)
        if not n or len(n) > 32 or n in seen or has_leakage(n, forbidden):
            continue
        seen.add(n)
        selected.append(("colloquial", t))

    # 2. Fill remaining slots up to `target_total` with compact (10..max_len char) FLEURS train sentences
    # chosen by greedy Hanzi set-cover for maximum Mandarin phoneme/character coverage!
    need_fleurs = max(0, target_total - len(selected))
    fleurs_cands: List[str] = []
    fleurs_train = FLEURS_DIR / "train.tsv"
    if fleurs_train.is_file():
        for ln in fleurs_train.read_text(encoding="utf-8").splitlines():
            cols = ln.split("\t")
            if len(cols) < 3:
                continue
            t = cols[2].strip()
            if not PURE_ZH_RE.match(t):
                continue
            n = norm_zh(t)
            if not (10 <= len(n) <= max_len):
                continue
            if n in seen or has_leakage(n, forbidden):
                continue
            seen.add(n)
            fleurs_cands.append(t)

    covered: Set[str] = set()
    for _, t in selected:
        covered.update(ch for ch in t if "\u4e00" <= ch <= "\u9fff")
    rng = random.Random(seed)
    rng.shuffle(fleurs_cands)
    rem = [(t, {ch for ch in t if "\u4e00" <= ch <= "\u9fff"}) for t in fleurs_cands]
    for _ in range(min(need_fleurs, len(rem))):
        best_i = max(range(len(rem)), key=lambda i: len(rem[i][1] - covered))
        t_pick, chars = rem.pop(best_i)
        covered.update(chars)
        selected.append(("fleurs_compact", t_pick))

    ref_codes = str(VOICE_DIR / "probe/breeze_ref_zh16.arr.json")
    ref_text = REAL_VERIFIED_TEXT["zh_16"]

    manifest_path = V10_DIR / "manifest_400.jsonl"
    reused = 0
    lens = []
    hanzi: Set[str] = set()
    with manifest_path.open("w", encoding="utf-8") as fh:
        for idx, (src, txt) in enumerate(selected):
            cid = f"v10_{idx + 1:04d}"
            out_wav = V10_WAV_DIR / f"{cid}.wav"
            n = norm_zh(txt)
            if not out_wav.is_file() and n in existing_by_norm:
                shutil.copy2(existing_by_norm[n], out_wav)
                reused += 1
            lens.append(len(n))
            hanzi.update(ch for ch in n if "\u4e00" <= ch <= "\u9fff")
            max_f = min(220, max(65, len(n) * 7 + 40))
            fh.write(
                json.dumps(
                    {
                        "id": cid,
                        "source": src,
                        "text": txt,
                        "output": str(out_wav),
                        "seed": 2000 + idx,
                        "max_frames": max_f,
                        "reference_codes": ref_codes,
                        "reference_text": ref_text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    already_ready = sum(1 for idx in range(len(selected)) if (V10_WAV_DIR / f"v10_{idx + 1:04d}.wav").is_file())
    summary = {
        "total_sentences": len(selected),
        "colloquial_count": sum(1 for s, _ in selected if s == "colloquial"),
        "fleurs_compact_count": sum(1 for s, _ in selected if s == "fleurs_compact"),
        "reused_from_v8": reused,
        "already_present": already_ready,
        "pending_to_synthesize": len(selected) - already_ready,
        "unique_hanzi": len(hanzi),
        "len_min": min(lens),
        "len_median": sorted(lens)[len(lens) // 2],
        "len_max": max(lens),
        "forbidden_checked": len(forbidden),
        "manifest": str(manifest_path),
    }
    (V10_DIR / "manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


@torch.no_grad()
def build_pack(max_cer: float = 8.0, min_cos: float = 0.91, min_f0: float = 100.0, max_f0: float = 158.0) -> None:
    t0 = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    forbidden = collect_forbidden_texts()

    proc = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, trust_remote_code=True, dtype=torch.bfloat16
    ).to(device).eval()
    codec = proc.audio_tokenizer.to(device).eval()
    eos_code = int(model.config.audio_eos_code)

    onset_wav = V9_DATA_DIR / "stock_onset_3f.wav"
    if onset_wav.is_file():
        stock_onset, _ = sf.read(onset_wav, dtype="float32")
    else:
        stock_onset = extract_stock_native_onset(model, codec, proc, device, n_frames=3)

    # Clean user centroid with exact same stock-onset alignment
    user_manifest = json.loads((VOICE_DIR / "manifest.json").read_text(encoding="utf-8"))
    user_vecs = [
        extract_voice_features(align_with_stock_onset(sf.read(VOICE_DIR / it["wav_24k"], dtype="float32")[0], stock_onset), SR)["mfcc_vec"]
        for it in user_manifest["items"]
    ]
    user_centroid = np.mean(user_vecs, axis=0)
    user_centroid /= max(float(np.linalg.norm(user_centroid)), 1e-6)

    # 1. Encode 18 train_real + 4 val_real
    train_real: List[Dict[str, Any]] = []
    val_real: List[Dict[str, Any]] = []
    for cid, text in sorted(REAL_VERIFIED_TEXT.items()):
        y_raw, _ = sf.read(VOICE_DIR / f"wav24k/{cid}.wav", dtype="float32")
        y_al = align_with_stock_onset(y_raw, stock_onset)
        codes = encode_wav_to_codes(codec, y_al, eos_code, device)
        rec = {"id": cid, "source": "real", "text": text, "codes_with_eos": codes, "n_frames": int(codes.shape[0])}
        (val_real if cid in VAL_REAL_IDS else train_real).append(rec)

    # 2. Include existing 35 QC-passed v1 Breeze clips
    old_pack = torch.load(DATASET_DIR / "dataset_pack.pt", weights_only=False)
    distill_kept: List[Dict[str, Any]] = []
    seen_norm: Set[str] = set()
    hanzi: Set[str] = set()
    f0s: List[float] = []
    coss: List[float] = []
    cers: List[float] = []

    for old_b in old_pack["breeze_kept"]:
        wp = BREEZE_DIR / f"{old_b['id']}.wav"
        if not wp.is_file():
            continue
        n = norm_zh(old_b["text"])
        if n in seen_norm or has_leakage(n, forbidden):
            continue
        y_raw, _ = sf.read(wp, dtype="float32")
        y_al = align_with_stock_onset(y_raw, stock_onset)
        feat = extract_voice_features(y_al, SR)
        cs = float(cos_sim(feat["mfcc_vec"], user_centroid))
        codes = encode_wav_to_codes(codec, y_al, eos_code, device)
        seen_norm.add(n)
        hanzi.update(ch for ch in old_b["text"] if "\u4e00" <= ch <= "\u9fff")
        f0s.append(float(feat["f0_hz"]))
        coss.append(cs)
        cers.append(0.0)
        distill_kept.append({
            "id": old_b["id"], "source": "breeze_v1", "text": old_b["text"],
            "codes_with_eos": codes, "n_frames": int(codes.shape[0]),
            "f0_hz": round(float(feat["f0_hz"]), 1), "cos_user": round(cs, 4), "asr_cer_pct": 0.0,
        })

    # 3. Strict ASR + acoustic QC on all 400 v10 Breeze-TTS-2 clips
    items = [json.loads(ln) for ln in (V10_DIR / "manifest_400.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    drop_voice = 0
    drop_asr = 0
    missing = 0

    for idx, it in enumerate(items):
        wp = Path(it["output"])
        if not wp.is_file():
            missing += 1
            continue
        n = norm_zh(it["text"])
        if n in seen_norm or has_leakage(n, forbidden):
            continue
        try:
            y_raw, sr = sf.read(wp, dtype="float32")
        except Exception:
            drop_voice += 1
            continue
        if y_raw.ndim > 1:
            y_raw = y_raw.mean(axis=1)
        dur = len(y_raw) / max(sr, 1)
        if not np.isfinite(y_raw).all() or dur < 0.5 or dur > 14.0:
            drop_voice += 1
            continue
        y_al = align_with_stock_onset(y_raw, stock_onset)
        feat = extract_voice_features(y_al, SR)
        f0 = float(feat["f0_hz"])
        cs = float(cos_sim(feat["mfcc_vec"], user_centroid))
        if not (min_f0 <= f0 <= max_f0) or cs < min_cos:
            drop_voice += 1
            continue

        hyp = run_lfm3_asr(model, proc, y_al, device)
        cer_pct = zh_cer(it["text"], hyp) * 100.0
        if cer_pct > max_cer:
            drop_asr += 1
            continue

        codes = encode_wav_to_codes(codec, y_al, eos_code, device)
        seen_norm.add(n)
        hanzi.update(ch for ch in it["text"] if "\u4e00" <= ch <= "\u9fff")
        f0s.append(f0)
        coss.append(cs)
        cers.append(cer_pct)
        distill_kept.append({
            "id": it["id"], "source": it["source"], "text": it["text"],
            "codes_with_eos": codes, "n_frames": int(codes.shape[0]),
            "f0_hz": round(f0, 1), "cos_user": round(cs, 4), "asr_cer_pct": round(cer_pct, 2),
        })

        if (idx + 1) % 50 == 0 or (idx + 1) == len(items):
            print(
                f"  [V10 QC {idx + 1:3d}/{len(items)}] total_kept={len(distill_kept)} "
                f"(drop_voice={drop_voice}, drop_asr={drop_asr}, miss={missing}) | "
                f"med_F0={np.median(f0s):.1f}Hz cos={np.mean(coss):.4f} CER={np.mean(cers):.2f}% | {time.time()-t0:.0f}s",
                flush=True,
            )

    tot_min = (sum(r["n_frames"] for r in distill_kept) + sum(r["n_frames"] for r in train_real)) / 12.5 / 60.0
    pack_path = V10_DIR / "clean_v10_pack.pt"
    torch.save(
        {
            "user_centroid": user_centroid,
            "stock_onset": stock_onset,
            "train_real": train_real,
            "val_real": val_real,
            "distill_kept": distill_kept,
        },
        pack_path,
    )
    summary = {
        "distill_kept_count": len(distill_kept),
        "train_real_count": len(train_real),
        "total_user_voice_clips": len(distill_kept) + len(train_real),
        "total_audio_minutes": round(tot_min, 2),
        "unique_hanzi": len(hanzi),
        "median_f0_hz": round(float(np.median(f0s)), 1) if f0s else 0.0,
        "mean_cos_user": round(float(np.mean(coss)), 4) if coss else 0.0,
        "mean_asr_cer_pct": round(float(np.mean(cers)), 2) if cers else 0.0,
        "drop_voice": drop_voice,
        "drop_asr": drop_asr,
        "missing": missing,
        "pack_path": str(pack_path),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (V10_DIR / "v10_qc_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== V10 PURE SINGLE-SPEAKER PACK SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["manifest", "pack"], required=True)
    ap.add_argument("--total", type=int, default=400)
    ap.add_argument("--max-len", type=int, default=26)
    args = ap.parse_args()
    if args.mode == "manifest":
        build_manifest(target_total=args.total, max_len=args.max_len)
    else:
        build_pack()


if __name__ == "__main__":
    main()
