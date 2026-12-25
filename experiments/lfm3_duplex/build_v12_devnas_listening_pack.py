#!/usr/bin/env python3
"""Lightweight read-only devnas Chinese listening pack builder for V12 (zero bulk copy, zero leakage).

Streams two small, strictly zero-leakage subsets from `devnas` into
`artifacts/lfm3_duplex/stage1b_jepa_devnas_v12/devnas_pack/`:
  1. `minimind_a2a_zh` (~220 samples) from `devnas:/volume1/dataset/minimind/omni/sft_a2a.parquet`:
     - Clean Chinese `(user_mp3_audio, user_text, assistant_text)` tuples for:
       * `speech_asr` (diverse voices)
       * `text_qa` (high-fluency general Chinese QA replay)
       * Cross-modal Listener OPF (`Speech <-> Text` alignment under `V12-B`)
     - Never feeds MiniMind's incompatible discrete `answer_audios` tokens into `DepthDecoder`.
  2. `smoothconv_human_zh` (~60 samples) from `devnas:/volume1/dataset/lfm3_duplex_raw/smoothconv`:
     - Clean single-speaker 48 kHz -> 16 kHz real-human Chinese turns (`turn == "complete"`,
       non-overlapping with other channels), strictly excluding `H01-H03` sessions/speakers AND
       all 14 sessions already present in `duplex-corpus/`.
     - Feeds real-microphone `speech_asr`, `human_nothink_mixed_bridge`, and Cross-modal Listener OPF.

Extracts continuous 160 ms `AudioEncoderStream` features (`devnas_stream_enc_cache.pt`) using clean
stock `/Users/goooice/models/LiquidAI/LFM3-Omni-2B` and verifies strict zero-leakage before saving.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Set

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
for p in (str(EXP_DIR), str(DIAG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_diag as RD
from train_stage1b_interleaved import MODEL_DIR
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_jepa_devnas_v12" / "devnas_pack"
SCALED_MANIFEST = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset" / "dataset_manifest.json"

# Strict zero-leakage banned terms (E01-E10 + H01-H03 + 5 fixed OOD TTS)
BANNED_SUBSTRINGS = [
    "成都飞深圳", "双流", "天府", "早班机",
    "拍夜景", "曝光拉低", "小太阳",
    "橘猫", "航空箱", "猫粮", "逗猫棒",
    "耶加雪菲", "手冲壶", "闷蒸",
    "牙医复诊", "口腔诊所",
    "冲锋衣", "防水压胶", "洗衣机甩干",
    "出国转机", "联程票", "行李直挂",
    "老一辈", "结婚观念", "火锅料", "小明和小红", "相向而行",
    "会议室开会", "项目进度", "牛肉面汤底", "图书馆借两本历史书", "鞋柜上面",
]

# Strictly banned session/speaker IDs from H01-H03 + existing duplex-corpus human recordings
BANNED_SESSION_TOKENS = {
    "A1012_S0006_0", "G0019",
    "1767213594_AA6Cs", "AA6CsJ56QR",
    "1765595784_NIiGs", "NIiGsmBnbz",
}


def load_existing_duplex_session_tokens() -> Set[str]:
    tokens = set(BANNED_SESSION_TOKENS)
    if SCALED_MANIFEST.is_file():
        m = json.loads(SCALED_MANIFEST.read_text(encoding="utf-8"))
        for spk in m.get("human_asr_disjoint", {}).get("speakers", []):
            # e.g. sc_1765587568_CMoUCMkULM_seg5_ch0 -> 1765587568_CMoUCMkULM
            parts = spk.split("_")
            if len(parts) >= 3:
                tokens.add(f"{parts[1]}_{parts[2]}")
    return tokens


def is_leak_free(text: str) -> bool:
    for b in BANNED_SUBSTRINGS:
        if b in text:
            return False
    return True


def fetch_minimind_from_devnas(n_target: int, seed: int, out_audio_dir: Path) -> List[Dict[str, Any]]:
    """Stream clean Chinese `(user_mp3, user_text, assistant_text)` tuples from devnas over SSH."""
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    remote_py = f"""
import pyarrow.parquet as pq, json, re, random, tarfile, io, sys, os

N_TARGET = {int(n_target)}
SEED = {int(seed)}
BANNED = {json.dumps(BANNED_SUBSTRINGS, ensure_ascii=False)}

def cjk_ratio(s):
    if not s: return 0.0
    cjk = len(re.findall(r"[\\u4e00-\\u9fff]", s))
    return cjk / max(1, len(s))

def clean_ok(u, a):
    if not u or not a: return False
    if len(u) < 8 or len(u) > 55: return False
    if len(a) < 12 or len(a) > 90: return False
    if cjk_ratio(u) < 0.72 or cjk_ratio(a) < 0.72: return False
    for bad in ("```", "http", "\\n", "* ", "- ", "1.", "2.", "def ", "class ", "SELECT ", "翻译", "Translate"):
        if bad in u or bad in a: return False
    combo = u + " " + a
    for b in BANNED:
        if b in combo: return False
    return True

pf = pq.ParquetFile("/volume1/dataset/minimind/omni/sft_a2a.parquet")
picked = []
seen_u = set()
rng = random.Random(SEED)
row_idx = 0

for batch in pf.iter_batches(batch_size=1024, columns=["conversations", "question_audios"]):
    convs = batch["conversations"]
    qas = batch["question_audios"]
    for i in range(batch.num_rows):
        idx = row_idx + i
        c_raw = convs[i].as_py()
        if not c_raw:
            continue
        # Fast pre-check before JSON parse
        if not re.search(r"[\\u4e00-\\u9fff]", c_raw):
            continue
        try:
            turns = json.loads(c_raw)
        except Exception:
            continue
        if not isinstance(turns, list) or len(turns) < 2:
            continue
        if turns[0].get("role") != "user" or turns[1].get("role") != "assistant":
            continue
        u = str(turns[0].get("content", "")).strip()
        a = str(turns[1].get("content", "")).strip()
        if not clean_ok(u, a) or u in seen_u:
            continue
        qa = qas[i].as_py()
        if not qa or not isinstance(qa, list) or not qa[0] or not isinstance(qa[0], (bytes, bytearray)):
            continue
        mp3_bytes = bytes(qa[0])
        if len(mp3_bytes) < 3000 or len(mp3_bytes) > 90000:
            continue
        # Reservoir-like stride sampling for topic diversity across the parquet
        if len(picked) < N_TARGET and rng.random() < 0.25:
            seen_u.add(u)
            picked.append((idx, u, a, mp3_bytes))
            if len(picked) >= N_TARGET:
                break
    row_idx += batch.num_rows
    if len(picked) >= N_TARGET:
        break

buf = io.BytesIO()
meta = []
with tarfile.open(fileobj=buf, mode="w") as tf:
    for idx, u, a, mp3_bytes in picked:
        cid = f"devnas_mm_a2a_{{idx}}"
        fn = f"{{cid}}.mp3"
        ti = tarfile.TarInfo(name=fn)
        ti.size = len(mp3_bytes)
        tf.addfile(ti, io.BytesIO(mp3_bytes))
        meta.append({{"clip_id": cid, "row_idx": idx, "mp3_name": fn, "user_text": u, "assistant_text": a}})
    mb = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    ti = tarfile.TarInfo(name="meta.json")
    ti.size = len(mb)
    tf.addfile(ti, io.BytesIO(mb))

sys.stdout.buffer.write(buf.getvalue())
"""
    print(f"[devnas] Streaming up to {n_target} clean Chinese samples from minimind/omni/sft_a2a.parquet...", flush=True)
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "devnas", "/home/devnas/.local/bin/uv run --no-project --with pyarrow python -"],
        input=remote_py.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    rows: List[Dict[str, Any]] = []
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r") as tf:
        meta = json.loads(tf.extractfile("meta.json").read().decode("utf-8"))
        for m in meta:
            mp3_bytes = tf.extractfile(m["mp3_name"]).read()
            mp3_path = out_audio_dir / m["mp3_name"]
            mp3_path.write_bytes(mp3_bytes)
            wav_path = out_audio_dir / f"{m['clip_id']}.wav"
            # Decode MP3 -> 16 kHz mono float32 WAV locally via ffmpeg
            res = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(mp3_path), "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            mp3_path.unlink(missing_ok=True)
            if res.returncode != 0 or not wav_path.is_file():
                continue
            wav_data, sr = sf.read(str(wav_path), dtype="float32")
            dur_s = float(len(wav_data)) / float(sr)
            if dur_s < 1.2 or dur_s > 10.5 or float(np.sqrt(np.mean(wav_data ** 2))) < 0.005:
                wav_path.unlink(missing_ok=True)
                continue
            assert is_leak_free(m["user_text"] + " " + m["assistant_text"])
            rows.append({
                "clip_id": m["clip_id"],
                "wav_path": str(wav_path),
                "user_text": m["user_text"],
                "assistant_text": m["assistant_text"],
                "dur_s": round(dur_s, 3),
                "source": "devnas_minimind_a2a_zh",
                "voice": "minimind_a2a_user",
            })
    print(f"[devnas] Materialized {len(rows)} clean 16 kHz Chinese MiniMind-O clips.", flush=True)
    return rows


def fetch_smoothconv_from_devnas(
    n_target: int,
    seed: int,
    banned_tokens: Set[str],
    out_audio_dir: Path,
) -> List[Dict[str, Any]]:
    """Stream clean non-overlapping single-speaker real-human Chinese slices from devnas SmoothConv 2ch."""
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    remote_py = f"""
import glob, json, os, re, random, wave, tarfile, io, sys, subprocess, tempfile

N_TARGET = {int(n_target)}
SEED = {int(seed)}
BANNED_SESS = {json.dumps(sorted(banned_tokens), ensure_ascii=False)}
BANNED_TXT = {json.dumps(BANNED_SUBSTRINGS, ensure_ascii=False)}

def cjk_ratio(s):
    if not s: return 0.0
    return len(re.findall(r"[\\u4e00-\\u9fff]", s)) / max(1, len(s))

subsets = [
    "/volume1/dataset/lfm3_duplex_raw/smoothconv/none_edu_20h_2ch",
    "/volume1/dataset/lfm3_duplex_raw/smoothconv/edu_20h_2ch",
    "/volume1/dataset/lfm3_duplex_raw/smoothconv/edu_10h_2ch",
]
json_files = []
for sd in subsets:
    json_files.extend(glob.glob(os.path.join(sd, "**", "*.json"), recursive=True))
rng = random.Random(SEED)
rng.shuffle(json_files)

picked = []
used_sessions = set()
for jf in json_files:
    if len(picked) >= N_TARGET:
        break
    base = os.path.basename(jf)
    if any(bt in jf for bt in BANNED_SESS):
        continue
    # Session prefix dedup (max 1 clip per session for maximum speaker diversity)
    sess_key = "_".join(base.split("_")[:2])
    if sess_key in used_sessions:
        continue
    wf = jf[:-5] + ".wav"
    if not os.path.isfile(wf):
        continue
    try:
        data = json.load(open(jf, encoding="utf-8"))
        insts = data.get("instances") or []
    except Exception:
        continue
    # Pick 1 clean non-overlapping complete turn per session (2.2s - 7.5s, 10-42 chars)
    cand = []
    for inst in insts:
        txt = str(inst.get("text") or "").strip()
        st = float(inst.get("start", 0.0))
        ed = float(inst.get("end", 0.0))
        dur = ed - st
        ch = int(inst.get("channelIndex", 0))
        attrs = inst.get("attributes") or {{}}
        if attrs.get("turn") != "complete":
            continue
        if dur < 2.2 or dur > 7.5 or len(txt) < 10 or len(txt) > 42 or cjk_ratio(txt) < 0.80:
            continue
        if any(b in txt for b in BANNED_TXT):
            continue
        # Ensure other channel is silent during [st, ed]
        overlap = False
        for o in insts:
            if int(o.get("channelIndex", 0)) == ch:
                continue
            ost, oed = float(o.get("start", 0.0)), float(o.get("end", 0.0))
            if min(ed, oed) - max(st, ost) > 0.15:
                overlap = True
                break
        if not overlap:
            cand.append((st, ed, ch, txt, str(attrs.get("speaker", "spk"))))
    if not cand:
        continue
    st, ed, ch, txt, spk = rng.choice(cand)
    # Extract single channel 16 kHz mono WAV via ffmpeg on devnas
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tfp:
        tmp_wav = tfp.name
    try:
        pan = f"pan=mono|c0=c{{ch}}"
        res = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{{st:.3f}}", "-t", f"{{(ed-st):.3f}}",
             "-i", wf, "-af", pan, "-ar", "16000", "-ac", "1", "-f", "wav", tmp_wav],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        if res.returncode != 0 or not os.path.isfile(tmp_wav):
            continue
        wb = open(tmp_wav, "rb").read()
        if len(wb) < 16000:
            continue
        used_sessions.add(sess_key)
        cid = f"devnas_sc_{{sess_key}}_ch{{ch}}"
        picked.append((cid, txt, round(ed - st, 3), sess_key, wb))
    finally:
        if os.path.exists(tmp_wav):
            os.unlink(tmp_wav)

buf = io.BytesIO()
meta = []
with tarfile.open(fileobj=buf, mode="w") as tf:
    for cid, txt, dur, sess_key, wb in picked:
        fn = f"{{cid}}.wav"
        ti = tarfile.TarInfo(name=fn)
        ti.size = len(wb)
        tf.addfile(ti, io.BytesIO(wb))
        meta.append({{"clip_id": cid, "wav_name": fn, "user_text": txt, "dur_s": dur, "session": sess_key}})
    mb = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    ti = tarfile.TarInfo(name="meta.json")
    ti.size = len(mb)
    tf.addfile(ti, io.BytesIO(mb))

sys.stdout.buffer.write(buf.getvalue())
"""
    print(f"[devnas] Streaming up to {n_target} disjoint single-channel real-human clips from SmoothConv...", flush=True)
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "devnas", "python3 -"],
        input=remote_py.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    rows: List[Dict[str, Any]] = []
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r") as tf:
        meta = json.loads(tf.extractfile("meta.json").read().decode("utf-8"))
        for m in meta:
            wb = tf.extractfile(m["wav_name"]).read()
            wav_path = out_audio_dir / m["wav_name"]
            wav_path.write_bytes(wb)
            wav_data, sr = sf.read(str(wav_path), dtype="float32")
            if float(np.sqrt(np.mean(wav_data ** 2))) < 0.005:
                wav_path.unlink(missing_ok=True)
                continue
            assert is_leak_free(m["user_text"])
            assert not any(bt in m["clip_id"] for bt in banned_tokens)
            rows.append({
                "clip_id": m["clip_id"],
                "wav_path": str(wav_path),
                "user_text": m["user_text"],
                "assistant_text": "",
                "dur_s": round(float(len(wav_data)) / float(sr), 3),
                "source": "devnas_smoothconv_human_zh",
                "voice": f"sc_{m['session']}",
            })
    print(f"[devnas] Materialized {len(rows)} clean 16 kHz disjoint SmoothConv real-human clips.", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build lightweight devnas Chinese listening pack for V12.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-minimind", type=int, default=220)
    parser.add_argument("--n-smoothconv", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    banned_sessions = load_existing_duplex_session_tokens()

    mm_rows = fetch_minimind_from_devnas(args.n_minimind, args.seed, args.out_dir / "minimind_wav16k")
    sc_rows = fetch_smoothconv_from_devnas(args.n_smoothconv, args.seed + 1, banned_sessions, args.out_dir / "smoothconv_wav16k")
    all_rows = mm_rows + sc_rows

    # Extract 160 ms continuous AudioEncoderStream features using clean stock LFM3-Omni-2B
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    enc_cache: Dict[str, torch.Tensor] = {}
    t_enc = time.perf_counter()
    for i, r in enumerate(all_rows):
        wav_16k, sr = sf.read(r["wav_path"], dtype="float32")
        assert sr == 16000
        fi = RD.extract_full_and_stream_features(full_omni, processor, wav_16k, dev, dtype)
        enc_cache[r["clip_id"]] = fi["f_stream_duplex"].detach().to(device="cpu", dtype=torch.bfloat16)
        if (i + 1) % 50 == 0 or (i + 1) == len(all_rows):
            print(f"  [Encode 160ms] {i+1}/{len(all_rows)} ({time.perf_counter() - t_enc:.1f}s)", flush=True)

    enc_path = args.out_dir / "devnas_stream_enc_cache.pt"
    torch.save(enc_cache, enc_path)

    jsonl_path = args.out_dir / "devnas_listening_rows.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "minimind_count": len(mm_rows),
        "minimind_total_sec": round(sum(r["dur_s"] for r in mm_rows), 2),
        "smoothconv_count": len(sc_rows),
        "smoothconv_total_sec": round(sum(r["dur_s"] for r in sc_rows), 2),
        "total_clips": len(all_rows),
        "total_audio_min": round(sum(r["dur_s"] for r in all_rows) / 60.0, 2),
        "banned_sessions_checked": len(banned_sessions),
        "leakage_passed": True,
        "enc_cache_path": str(enc_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Done] devnas listening pack built: {json.dumps(manifest, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
