#!/usr/bin/env python3
"""Scaled zero-leakage devnas Chinese speech dataset builder for V13 (Stage 13a + 13b).

Streams & precomputes continuous 160 ms pre-projector `AudioEncoderStream` features (`[T, 768]`,
bf16) directly in RAM (zero bulk raw MP3/WAV dump to disk!) into
`artifacts/lfm3_duplex/stage1b_v13_devnas_scale/dataset/`:

  1. `minimind_a2a_zh` (~5,500-6,000 clean, concise Chinese Q&A pairs, 10-140 char replies,
     0.8s-12.0s audio) from `devnas:/volume1/dataset/minimind/omni/sft_a2a.parquet`:
     - Uniformly stride-sampled across the full 414k-row parquet for maximum topic diversity
     - Decoded in RAM via parallel `ffmpeg` pipes (no raw MP3/WAV accumulation on disk)
     - Encoded via exact `n_chunks`-bucketed batched `AudioEncoderStream` (`cos >= 0.99997` vs seq)
     - NEVER touches MiniMind's incompatible discrete `answer_audios` tokens.
  2. `devnas_human_disjoint` (~160-180 real-human Chinese clips) from
     `devnas:/volume1/dataset/lfm3_duplex_raw/`:
     - `smoothconv` (~120 clips, 1/session, strictly excluding H02/H03 + all 14 duplex-corpus sessions)
     - `magichub_zh` (~60 clips from speakers G0021-G0024 only, strictly excluding G0019, G0020 & A1012_S0006_0)

Strict zero-leakage audit against `E01-E10`, `H01-H03`, and 5 fixed OOD TTS sentences before saving.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from build_stage1_zh_qa_dataset import AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, _normalize_text
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES
from train_stage1b_interleaved import MODEL_DIR
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
OOD_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
SCALED_MANIFEST = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset" / "dataset_manifest.json"

# Strict zero-leakage banned substrings (E01-E10 + H01-H03 + TTS01-TTS05)
BANNED_SUBSTRINGS: List[str] = [
    "成都飞深圳", "双流", "天府", "早班机",
    "拍夜景", "曝光拉低", "小太阳",
    "橘猫", "航空箱", "猫粮", "逗猫棒",
    "耶加雪菲", "手冲壶", "闷蒸",
    "牙医复诊", "口腔诊所",
    "冲锋衣", "防水压胶", "洗衣机甩干",
    "出国转机", "联程票", "行李直挂",
    "老一辈", "结婚观念", "火锅料", "小明和小红", "相向而行",
    "会议室开会", "项目进度整理好", "外面风有点大", "多穿一件外套",
    "牛肉面汤底", "图书馆借两本历史书", "鞋柜上面",
]

# Strictly banned session/speaker tokens from H01-H03 + existing duplex-corpus human recordings
BANNED_SESSION_TOKENS: Set[str] = {
    "A1012_S0006_0", "G0019", "G0020",
    "1767213594_AA6Cs", "AA6CsJ56QR",
    "1765595784_NIiGs", "NIiGsmBnbz",
}


def load_banned_session_tokens() -> Set[str]:
    tokens = set(BANNED_SESSION_TOKENS)
    if SCALED_MANIFEST.is_file():
        m = json.loads(SCALED_MANIFEST.read_text(encoding="utf-8"))
        for spk in m.get("human_asr_disjoint", {}).get("speakers", []):
            parts = spk.split("_")
            if len(parts) >= 3:
                tokens.add(f"{parts[1]}_{parts[2]}")
    return tokens


def load_ood_exact_norm_texts() -> Set[str]:
    norms: Set[str] = {_normalize_text(sent) for _, sent in FIXED_TTS_OOD_SENTENCES}
    ood_file = OOD_DIR / "test.jsonl"
    if ood_file.is_file():
        for line in ood_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            for u in ep.get("annotations", {}).get("user_transcripts", []):
                nt = _normalize_text(str(u.get("text", "")))
                if nt:
                    norms.add(nt)
    return norms


def decode_audio_bytes_to_16k_f32(raw_bytes: bytes, fmt_hint: str = "auto") -> Optional[np.ndarray]:
    """Decode raw MP3/WAV/OGG bytes to 16 kHz mono float32 numpy array entirely in RAM via ffmpeg pipe."""
    cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(AUDIO_IN_SAMPLE_RATE), "pipe:1"]
    res = subprocess.run(cmd, input=raw_bytes, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or len(res.stdout) < 1600:
        return None
    pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm


@torch.no_grad()
def encode_stream_features_batched(
    full_omni: Any,
    processor: Any,
    clip_wavs: Sequence[Tuple[str, np.ndarray]],
    device: str,
    dtype: torch.dtype,
    batch_size: int = 24,
) -> Dict[str, torch.Tensor]:
    """Exact 160 ms `AudioEncoderStream` pre-projector `[2*n_chunks, 768]` bf16 extraction via n_chunks bucketing."""
    fe = processor.feature_extractor
    ae = full_omni.model.audio_encoder
    enc_dim = int(full_omni.config.audio_encoder_config.hidden_size)  # 768

    buckets: Dict[int, List[Tuple[str, np.ndarray]]] = defaultdict(list)
    for cid, arr in clip_wavs:
        n_chunks = max(1, int(math.ceil(len(arr) / float(AUDIO_IN_SAMPLES_PER_CHUNK))))
        buckets[n_chunks].append((cid, arr))

    out: Dict[str, torch.Tensor] = {}
    total = len(clip_wavs)
    done = 0
    t0 = time.perf_counter()

    for n_chunks in sorted(buckets.keys()):
        items = buckets[n_chunks]
        for b0 in range(0, len(items), batch_size):
            batch = items[b0 : b0 + batch_size]
            bsz = len(batch)
            fcs = [None] * bsz
            prime_feats = []
            for i in range(bsz):
                pbf, fcs[i] = fe.stream(
                    [0.0] * 1280, fcs[i], is_final=False, sampling_rate=AUDIO_IN_SAMPLE_RATE
                )
                prime_feats.append(pbf["input_features"])
            ec = None
            if prime_feats[0].shape[-1] > 0:
                _, ec = ae.stream(torch.cat(prime_feats, dim=0).to(device), ec, is_final=False)

            last_enc = torch.zeros((bsz, 2, enc_dim), device=device, dtype=dtype)
            per_item_chunks: List[List[torch.Tensor]] = [[] for _ in range(bsz)]

            for c_pos in range(n_chunks):
                s0 = c_pos * AUDIO_IN_SAMPLES_PER_CHUNK
                s1 = s0 + AUDIO_IN_SAMPLES_PER_CHUNK
                is_last = c_pos == (n_chunks - 1)
                step_feats = []
                for i, (_, arr) in enumerate(batch):
                    sl = arr[s0:s1].tolist()
                    if len(sl) < AUDIO_IN_SAMPLES_PER_CHUNK:
                        sl = sl + [0.0] * (AUDIO_IN_SAMPLES_PER_CHUNK - len(sl))
                    mbf, fcs[i] = fe.stream(
                        sl, fcs[i], is_final=is_last, sampling_rate=AUDIO_IN_SAMPLE_RATE
                    )
                    step_feats.append(mbf["input_features"])

                if step_feats[0].shape[-1] > 0:
                    a_enc, ec = ae.stream(
                        torch.cat(step_feats, dim=0).to(device), ec, is_final=is_last
                    )
                    a_enc = a_enc.to(device=device, dtype=dtype)
                    if a_enc.shape[1] >= 2:
                        cur = a_enc[:, :2, :]
                    elif a_enc.shape[1] == 1:
                        cur = torch.cat([last_enc[:, -1:, :], a_enc], dim=1)
                    else:
                        cur = last_enc
                else:
                    cur = last_enc
                last_enc = cur
                cur_cpu = cur.detach().to(device="cpu", dtype=torch.bfloat16)
                for i in range(bsz):
                    per_item_chunks[i].append(cur_cpu[i])

            for i, (cid, _) in enumerate(batch):
                out[cid] = torch.cat(per_item_chunks[i], dim=0)
            done += bsz
            if done % 400 < bsz or done == total:
                el = time.perf_counter() - t0
                rate = done / max(el, 1e-3)
                print(
                    f"  [StreamEnc-Batched] {done}/{total} ({el:.1f}s, {rate:.1f} clips/s)",
                    flush=True,
                )
    return out


def fetch_and_encode_minimind_chunked(
    full_omni: Any,
    processor: Any,
    *,
    n_target: int,
    seed: int,
    ood_norm_texts: Set[str],
    device: str,
    dtype: torch.dtype,
    batch_size: int = 24,
    decode_workers: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor]]:
    """Stream clean Chinese Q&A rows across the full 414k MiniMind parquet in 4 row-range shards."""
    # Split 310,500 verified Chinese MP3 rows into 4 shards (~77.6k rows each) so every shard
    # yields high-pass-rate clean Chinese audio and we reliably reach n_target (e.g. 6,000).
    n_shards = 4
    total_rows = 310500
    shard_span = (total_rows + n_shards - 1) // n_shards
    per_shard_target = int(math.ceil((n_target * 1.32) / n_shards))  # buffer for dedup/dur filter

    all_rows: List[Dict[str, Any]] = []
    all_enc: Dict[str, torch.Tensor] = {}
    seen_norm_u: Set[str] = set()

    for shard_idx in range(n_shards):
        if len(all_rows) >= n_target:
            break
        row_start = shard_idx * shard_span
        row_end = min(total_rows, (shard_idx + 1) * shard_span)
        need_here = min(per_shard_target, int((n_target - len(all_rows)) * 1.08) + 20)
        remote_py = f"""
import pyarrow.parquet as pq, json, re, random, tarfile, io, sys

ROW_START = {row_start}
ROW_END = {row_end}
N_TARGET = {need_here}
SEED = {seed + shard_idx * 31}
BANNED = {json.dumps(BANNED_SUBSTRINGS, ensure_ascii=False)}

CJK_RE = re.compile(r"[\\u4e00-\\u9fff]")
BAD_TOKS = (
    "```", "http", "\\n", "* ", "- ", "1.", "2.", "def ", "class ", "SELECT ",
    "翻译", "Translate", "英语", "英文", "代码", "Python", "python", "Java", "C++", "HTML", "SQL",
    "抱歉，我无法", "作为一个人工智能", "作为AI"
)

def cjk_ratio(s):
    if not s: return 0.0
    return len(CJK_RE.findall(s)) / max(1, len(s))

def clean_ok(u, a):
    if not u or not a: return False
    if len(u) < 5 or len(u) > 65: return False
    if len(a) < 10 or len(a) > 140: return False
    if cjk_ratio(u) < 0.70 or cjk_ratio(a) < 0.72: return False
    for bad in BAD_TOKS:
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
    b_start = row_idx
    b_end = row_idx + batch.num_rows
    row_idx = b_end
    if b_end <= ROW_START:
        continue
    if b_start >= ROW_END:
        break
    convs = batch["conversations"]
    qas = batch["question_audios"]
    for i in range(batch.num_rows):
        idx = b_start + i
        if idx < ROW_START or idx >= ROW_END:
            continue
        c_raw = convs[i].as_py()
        if not c_raw or not CJK_RE.search(c_raw):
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
        # Sub-sample probability ~0.35 to spread across the whole 77k-row shard
        if rng.random() > 0.35:
            continue
        qa = qas[i].as_py()
        if not qa or not isinstance(qa, list) or not qa[0] or not isinstance(qa[0], (bytes, bytearray)):
            continue
        mp3_bytes = bytes(qa[0])
        if len(mp3_bytes) < 2200 or len(mp3_bytes) > 120000:
            continue
        seen_u.add(u)
        picked.append((idx, u, a, mp3_bytes))
        if len(picked) >= N_TARGET:
            break
    if len(picked) >= N_TARGET:
        break

buf = io.BytesIO()
meta = []
with tarfile.open(fileobj=buf, mode="w") as tf:
    for idx, u, a, mp3_bytes in picked:
        cid = f"v13_mm_a2a_{{idx}}"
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
        t_s = time.perf_counter()
        print(
            f"[MiniMind Shard {shard_idx+1}/{n_shards}] Streaming rows [{row_start}, {row_end}) target={need_here}...",
            flush=True,
        )
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "devnas", "/home/devnas/.local/bin/uv run --no-project --with pyarrow python -"],
            input=remote_py.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        raw_items: List[Tuple[Dict[str, Any], bytes]] = []
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r") as tf:
            meta = json.loads(tf.extractfile("meta.json").read().decode("utf-8"))
            for m in meta:
                mp3_b = tf.extractfile(m["mp3_name"]).read()
                raw_items.append((m, mp3_b))
        print(
            f"  [Shard {shard_idx+1}] Fetched {len(raw_items)} MP3s ({len(proc.stdout)/(1024*1024):.1f} MB) in {time.perf_counter()-t_s:.1f}s; decoding in RAM...",
            flush=True,
        )

        # Decode MP3 -> 16 kHz float32 PCM in parallel in RAM (zero disk writes!)
        t_dec = time.perf_counter()
        with ThreadPoolExecutor(max_workers=decode_workers) as pool:
            pcms = list(pool.map(lambda it: decode_audio_bytes_to_16k_f32(it[1], "mp3"), raw_items))

        shard_wavs: List[Tuple[str, np.ndarray]] = []
        shard_rows: List[Dict[str, Any]] = []
        for (m, _), pcm in zip(raw_items, pcms):
            if len(all_rows) + len(shard_rows) >= n_target:
                break
            if pcm is None:
                continue
            dur_s = float(len(pcm)) / float(AUDIO_IN_SAMPLE_RATE)
            if dur_s < 0.8 or dur_s > 12.0:
                continue
            rms = float(np.sqrt(np.mean(pcm ** 2)))
            if rms < 0.005:
                continue
            u = m["user_text"]
            a = m["assistant_text"]
            nu = _normalize_text(u)
            na = _normalize_text(a)
            if not nu or nu in seen_norm_u or nu in ood_norm_texts or na in ood_norm_texts:
                continue
            if any(b in u or b in a for b in BANNED_SUBSTRINGS):
                continue
            seen_norm_u.add(nu)
            shard_wavs.append((m["clip_id"], pcm))
            shard_rows.append({
                "clip_id": m["clip_id"],
                "row_idx": int(m["row_idx"]),
                "user_text": u,
                "assistant_text": a,
                "dur_s": round(dur_s, 3),
                "source": "devnas_minimind_a2a_zh",
                "voice": "minimind_a2a_user",
            })

        print(
            f"  [Shard {shard_idx+1}] Decoded {len(shard_rows)} clean clips in {time.perf_counter()-t_dec:.1f}s; running batched AudioEncoderStream...",
            flush=True,
        )
        shard_enc = encode_stream_features_batched(
            full_omni, processor, shard_wavs, device=device, dtype=dtype, batch_size=batch_size
        )
        all_rows.extend(shard_rows)
        all_enc.update(shard_enc)
        # Explicitly free PCM arrays before next shard
        del raw_items, pcms, shard_wavs

    return all_rows, all_enc


def fetch_and_encode_disjoint_human(
    full_omni: Any,
    processor: Any,
    *,
    n_smoothconv: int,
    n_magichub: int,
    seed: int,
    banned_sessions: Set[str],
    ood_norm_texts: Set[str],
    device: str,
    dtype: torch.dtype,
    batch_size: int = 24,
) -> Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor]]:
    """Stream strictly-disjoint SmoothConv + MagicHub-ZH real-human 16 kHz PCM from devnas & encode in RAM."""
    remote_py = f"""
import glob, json, os, re, random, tarfile, io, sys, subprocess, tempfile

N_SC = {int(n_smoothconv)}
N_MH = {int(n_magichub)}
SEED = {int(seed)}
BANNED_SESS = {json.dumps(sorted(banned_sessions), ensure_ascii=False)}
BANNED_TXT = {json.dumps(BANNED_SUBSTRINGS, ensure_ascii=False)}
CJK_RE = re.compile(r"[\\u4e00-\\u9fff]")

def cjk_ratio(s):
    if not s: return 0.0
    return len(CJK_RE.findall(s)) / max(1, len(s))

rng = random.Random(SEED)
picked = []

# 1) SmoothConv 2ch real-human single-speaker non-overlapping turns (1 per session)
sc_subsets = [
    "/volume1/dataset/lfm3_duplex_raw/smoothconv/none_edu_20h_2ch",
    "/volume1/dataset/lfm3_duplex_raw/smoothconv/edu_20h_2ch",
    "/volume1/dataset/lfm3_duplex_raw/smoothconv/edu_10h_2ch",
]
sc_jsons = []
for sd in sc_subsets:
    sc_jsons.extend(glob.glob(os.path.join(sd, "**", "*.json"), recursive=True))
rng.shuffle(sc_jsons)

used_sc_sess = set()
sc_count = 0
for jf in sc_jsons:
    if sc_count >= N_SC:
        break
    base = os.path.basename(jf)
    if any(bt in jf for bt in BANNED_SESS):
        continue
    sess_key = "_".join(base.split("_")[:2])
    if sess_key in used_sc_sess:
        continue
    wf = jf[:-5] + ".wav"
    if not os.path.isfile(wf):
        continue
    try:
        insts = json.load(open(jf, encoding="utf-8")).get("instances") or []
    except Exception:
        continue
    cands = []
    for inst in insts:
        txt = str(inst.get("text") or "").strip()
        st = float(inst.get("start", 0.0))
        ed = float(inst.get("end", 0.0))
        dur = ed - st
        ch = int(inst.get("channelIndex", 0))
        attrs = inst.get("attributes") or {{}}
        if attrs.get("turn") != "complete":
            continue
        if dur < 1.2 or dur > 9.0 or len(txt) < 6 or len(txt) > 48 or cjk_ratio(txt) < 0.78:
            continue
        if any(b in txt for b in BANNED_TXT):
            continue
        overlap = False
        for o in insts:
            if int(o.get("channelIndex", 0)) == ch:
                continue
            ost, oed = float(o.get("start", 0.0)), float(o.get("end", 0.0))
            if min(ed, oed) - max(st, ost) > 0.15:
                overlap = True
                break
        if not overlap:
            cands.append((st, ed, ch, txt))
    if not cands:
        continue
    st, ed, ch, txt = rng.choice(cands)
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{{st:.3f}}", "-t", f"{{(ed-st):.3f}}",
         "-i", wf, "-af", f"pan=mono|c0=c{{ch}}", "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    if res.returncode != 0 or len(res.stdout) < 12000:
        continue
    used_sc_sess.add(sess_key)
    sc_count += 1
    cid = f"v13_sc_{{sess_key}}_ch{{ch}}"
    picked.append((cid, txt, round(ed - st, 3), "devnas_smoothconv_human_zh", f"sc_{{sess_key}}", res.stdout))

# 2) MagicHub-ZH strictly disjoint speakers (G0021, G0022, G0023, G0024 only; ZERO G0019/G0020/A1012_S0006_0)
mh_txt_dir = "/volume1/dataset/lfm3_duplex_raw/magichub_zh/TXT"
mh_wav_dir = "/volume1/dataset/lfm3_duplex_raw/magichub_zh/WAV"
mh_txts = sorted(glob.glob(os.path.join(mh_txt_dir, "*.txt")))
mh_cands = []
for tfp in mh_txts:
    base = os.path.basename(tfp)
    if any(bt in base for bt in BANNED_SESS):
        continue
    if not any(spk in base for spk in ("G0021", "G0022", "G0023", "G0024")):
        continue
    wfp = os.path.join(mh_wav_dir, base[:-4] + ".wav")
    if not os.path.isfile(wfp):
        continue
    with open(tfp, encoding="utf-8") as f:
        for li, line in enumerate(f):
            parts = line.rstrip("\\n").split("\\t")
            if len(parts) < 4:
                continue
            ts, spk, _, txt = parts[0], parts[1].strip(), parts[2], parts[3].strip()
            if spk not in ("G0021", "G0022", "G0023", "G0024"):
                continue
            if "[" in txt or "*" in txt or len(txt) < 6 or len(txt) > 48 or cjk_ratio(txt) < 0.78:
                continue
            if any(b in txt for b in BANNED_TXT):
                continue
            m = re.match(r"\\[([0-9.]+),([0-9.]+)\\]", ts)
            if not m:
                continue
            st, ed = float(m.group(1)), float(m.group(2))
            dur = ed - st
            if dur < 1.2 or dur > 9.0:
                continue
            mh_cands.append((wfp, base[:-4], li, st, ed, spk, txt))

rng.shuffle(mh_cands)
mh_count = 0
for wfp, stem, li, st, ed, spk, txt in mh_cands:
    if mh_count >= N_MH:
        break
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{{max(0.0, st-0.12):.3f}}", "-t", f"{{(ed-st+0.24):.3f}}",
         "-i", wfp, "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    if res.returncode != 0 or len(res.stdout) < 12000:
        continue
    mh_count += 1
    cid = f"v13_mh_{{stem}}_L{{li}}"
    picked.append((cid, txt, round(ed - st, 3), "devnas_magichub_human_zh", f"mh_{{spk}}", res.stdout))

buf = io.BytesIO()
meta = []
with tarfile.open(fileobj=buf, mode="w") as tf:
    for cid, txt, dur, src, voice, wb in picked:
        fn = f"{{cid}}.wav"
        ti = tarfile.TarInfo(name=fn)
        ti.size = len(wb)
        tf.addfile(ti, io.BytesIO(wb))
        meta.append({{"clip_id": cid, "wav_name": fn, "user_text": txt, "dur_s": dur, "source": src, "voice": voice}})
    mb = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    ti = tarfile.TarInfo(name="meta.json")
    ti.size = len(mb)
    tf.addfile(ti, io.BytesIO(mb))

sys.stdout.buffer.write(buf.getvalue())
"""
    t0 = time.perf_counter()
    print(
        f"[Human Disjoint] Streaming up to {n_smoothconv} SmoothConv + {n_magichub} MagicHub-ZH clips from devnas...",
        flush=True,
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "devnas", "python3 -"],
        input=remote_py.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    human_wavs: List[Tuple[str, np.ndarray]] = []
    human_rows: List[Dict[str, Any]] = []
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r") as tf:
        meta = json.loads(tf.extractfile("meta.json").read().decode("utf-8"))
        for m in meta:
            wb = tf.extractfile(m["wav_name"]).read()
            pcm = decode_audio_bytes_to_16k_f32(wb, fmt_hint="wav")
            if pcm is None:
                continue
            dur_s = float(len(pcm)) / float(AUDIO_IN_SAMPLE_RATE)
            rms = float(np.sqrt(np.mean(pcm ** 2)))
            if dur_s < 0.8 or dur_s > 12.0 or rms < 0.005:
                continue
            txt = m["user_text"]
            if _normalize_text(txt) in ood_norm_texts or any(b in txt for b in BANNED_SUBSTRINGS):
                continue
            assert not any(bt in m["clip_id"] or bt in m["voice"] for bt in banned_sessions), (
                f"Banned session/speaker leak: {m}"
            )
            human_wavs.append((m["clip_id"], pcm))
            human_rows.append({
                "clip_id": m["clip_id"],
                "user_text": txt,
                "assistant_text": txt,
                "dur_s": round(dur_s, 3),
                "source": m["source"],
                "voice": m["voice"],
            })

    print(
        f"  [Human Disjoint] Decoded {len(human_rows)} clean clips in {time.perf_counter()-t0:.1f}s; running batched AudioEncoderStream...",
        flush=True,
    )
    human_enc = encode_stream_features_batched(
        full_omni, processor, human_wavs, device=device, dtype=dtype, batch_size=batch_size
    )
    return human_rows, human_enc


def run_strict_v13_leakage_audit(
    mm_rows: Sequence[Dict[str, Any]],
    human_rows: Sequence[Dict[str, Any]],
    banned_sessions: Set[str],
    ood_norm_texts: Set[str],
) -> Dict[str, Any]:
    violations: List[str] = []
    for r in list(mm_rows) + list(human_rows):
        cid = str(r["clip_id"])
        voice = str(r["voice"])
        u = str(r["user_text"])
        a = str(r["assistant_text"])
        if "v6" in str(r["source"]).lower():
            violations.append(f"v6 contamination: {cid}")
        for bt in banned_sessions:
            if bt in cid or bt in voice:
                violations.append(f"Banned session/speaker token {bt} in {cid}/{voice}")
        for fld in (u, a):
            if _normalize_text(fld) in ood_norm_texts:
                violations.append(f"Exact OOD/TTS text match in {cid}: {fld[:40]}")
            for b in BANNED_SUBSTRINGS:
                if b in fld:
                    violations.append(f"Banned phrase {b!r} in {cid}: {fld[:40]}")
    return {
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations[:20],
        "checked_minimind": len(mm_rows),
        "checked_human": len(human_rows),
        "banned_sessions_checked": len(banned_sessions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build scaled V13 devnas continuous 160ms feature dataset.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-minimind", type=int, default=5600)
    parser.add_argument("--n-val-minimind", type=int, default=100)
    parser.add_argument("--n-smoothconv", type=int, default=120)
    parser.add_argument("--n-magichub", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--decode-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    banned_sessions = load_banned_session_tokens()
    ood_norm_texts = load_ood_exact_norm_texts()

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    mm_rows, mm_enc = fetch_and_encode_minimind_chunked(
        full_omni,
        processor,
        n_target=args.n_minimind,
        seed=args.seed,
        ood_norm_texts=ood_norm_texts,
        device=dev,
        dtype=dtype,
        batch_size=args.batch_size,
        decode_workers=args.decode_workers,
    )
    human_rows, human_enc = fetch_and_encode_disjoint_human(
        full_omni,
        processor,
        n_smoothconv=args.n_smoothconv,
        n_magichub=args.n_magichub,
        seed=args.seed + 7,
        banned_sessions=banned_sessions,
        ood_norm_texts=ood_norm_texts,
        device=dev,
        dtype=dtype,
        batch_size=args.batch_size,
    )

    audit = run_strict_v13_leakage_audit(mm_rows, human_rows, banned_sessions, ood_norm_texts)
    assert audit["passed"], f"Leakage audit failed: {audit}"

    # Deterministic train/val split for MiniMind-O (keep 100 clean held-out val pairs)
    rng = random.Random(args.seed)
    mm_shuffled = list(mm_rows)
    rng.shuffle(mm_shuffled)
    mm_val = mm_shuffled[: args.n_val_minimind]
    mm_train = mm_shuffled[args.n_val_minimind :]

    def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(args.out_dir / "minimind_train.jsonl", mm_train)
    _write_jsonl(args.out_dir / "minimind_val.jsonl", mm_val)
    _write_jsonl(args.out_dir / "human_disjoint.jsonl", human_rows)

    mm_enc_path = args.out_dir / "minimind_5k_enc_cache.pt"
    human_enc_path = args.out_dir / "human_disjoint_enc_cache.pt"
    torch.save(mm_enc, mm_enc_path)
    torch.save(human_enc, human_enc_path)

    sc_rows = [r for r in human_rows if r["source"] == "devnas_smoothconv_human_zh"]
    mh_rows = [r for r in human_rows if r["source"] == "devnas_magichub_human_zh"]

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "feature_format": "pre_projector_160ms_AudioEncoderStream_768_bf16",
        "raw_audio_dumped_to_disk": False,
        "minimind": {
            "total": len(mm_rows),
            "train": len(mm_train),
            "val": len(mm_val),
            "total_hours": round(sum(r["dur_s"] for r in mm_rows) / 3600.0, 3),
            "mean_dur_s": round(sum(r["dur_s"] for r in mm_rows) / max(1, len(mm_rows)), 2),
            "mean_user_chars": round(sum(len(r["user_text"]) for r in mm_rows) / max(1, len(mm_rows)), 1),
            "mean_asst_chars": round(sum(len(r["assistant_text"]) for r in mm_rows) / max(1, len(mm_rows)), 1),
            "short_queries_le16_chars": sum(1 for r in mm_rows if len(r["user_text"]) <= 16),
            "enc_cache_path": str(mm_enc_path),
            "enc_cache_mb": round(mm_enc_path.stat().st_size / (1024.0 * 1024.0), 2),
        },
        "human_disjoint": {
            "total": len(human_rows),
            "smoothconv_count": len(sc_rows),
            "magichub_count": len(mh_rows),
            "magichub_speakers": sorted({r["voice"] for r in mh_rows}),
            "total_minutes": round(sum(r["dur_s"] for r in human_rows) / 60.0, 2),
            "enc_cache_path": str(human_enc_path),
            "enc_cache_mb": round(human_enc_path.stat().st_size / (1024.0 * 1024.0), 2),
        },
        "leakage_audit": audit,
        "leakage_passed": audit["passed"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[Done] V13 devnas dataset built: {json.dumps(manifest, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
