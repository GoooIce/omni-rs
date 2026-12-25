#!/usr/bin/env python3
"""Stage 14-Data (`V14` Route A): Build 2,200-2,500 open-domain Stock-distilled Calm_Woman 12-codebook QA pairs.

Zero-leakage, zero-v6, zero-WAV-bloat pipeline:
  1. Reads precomputed 5,460 zero-leakage `devnas` MiniMind-O user queries from
     `artifacts/lfm3_duplex/stage1b_v13_devnas_scale/dataset/minimind_train.jsonl` (reusing
     `minimind_5k_enc_cache.pt` pre-projector `[T, 768]` features read-only!).
  2. Filters out meta-prompts/poetry/refusal-baits and runs batched left-padded Frozen Stock
     `LFM3-Omni-2B` pure-text No-Think generation (`batch_size=24`, `enable_thinking=False`)
     using the exact `QA_SYSTEM_PROMPT` to produce concise, natural spoken Chinese replies
     (100% in-distribution with Stock LFM3's 7/7 reasoning brain!).
  3. Filters replies strictly (16-72 chars, CJK >= 0.72, no markdown/code/bullets/numbered lists/
     emoji/repetition loops/refusals/English drift, strict zero-leakage vs E01-E10, H01-H03, TTS01-TTS05).
  4. Synthesizes single-voice `Calm_Woman` MP3 via local Magpie (`http://127.0.0.1:3425/v1/audio/speech`,
     `model="devnas/minimax-design/speech-2.8-hd"`, sha256 cache reusing prior caches read-only,
     concurrency 5 with adaptive backoff & retry, fully resumable).
  5. Decodes MP3 -> 24 kHz mono PCM in RAM via `ffmpeg` pipes (no giant 24 kHz WAV dump!) and
     encodes compact 12-codebook LiquidCodec frames into `v14_asst_codec_cache.pt`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1_zh_qa_dataset import MAGPIE_ENDPOINT, MAGPIE_MODEL, QA_SYSTEM_PROMPT, _normalize_text
from build_v13_devnas_dataset import BANNED_SUBSTRINGS, load_ood_exact_norm_texts
import local_hooks as LH
from train_stage1b_interleaved import MODEL_DIR
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "dataset"

READONLY_MP3_CACHE_DIRS = [
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset" / "tts_cache_v3",
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_depthdecoder_probe_v11" / "dataset" / "tts_cache_asst",
]

ASST_VOICE = "Calm_Woman"
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]")

BAD_QUESTION_SUBSTRINGS = (
    "解读一份", "根据下面", "以下句子", "以下口令", "复述或概括", "写一首", "创作一个",
    "写一篇", "诗歌", "作文", "翻译", "Translate", "代码", "程序", "编程", "简历",
    "我能问你一个问题", "帮我解决个问题", "你是谁", "你叫什么", "介绍一下你自己",
    "生成一段", "改写以下", "改写下面", "扩写", "缩写", "润色一下", "造句", "仿写",
)

BAD_REPLY_SUBSTRINGS = (
    "```", "**", "##", "* ", "- ", "\n", "1.", "2.", "3.", "1、", "2、", "①", "②",
    "http", "<tool_call>", "<think>", "</think>", "缺乏上下文", "请提供", "无法",
    "抱歉，我", "作为人工智能", "作为AI", "作为一名AI", "有什么可以帮", "请问您需要",
    "请问您想", "请问你有什么", "告诉我具体",
)


def cjk_ratio(s: str) -> float:
    return len(CJK_RE.findall(s)) / max(1, len(s))


def ascii_ratio(s: str) -> float:
    return len(ASCII_LETTER_RE.findall(s)) / max(1, len(s))


def has_repetition_loop(s: str) -> bool:
    """Detect degenerate n-gram repetition loops."""
    for n in (4, 6, 8):
        if len(s) < n * 3:
            continue
        for i in range(0, len(s) - n * 2):
            sub = s[i : i + n]
            if s.count(sub) >= 3:
                return True
    return False


def is_clean_open_question(u: str, ood_norms: Set[str]) -> bool:
    if len(u) < 6 or len(u) > 58:
        return False
    if cjk_ratio(u) < 0.72:
        return False
    if any(b in u for b in BAD_QUESTION_SUBSTRINGS):
        return False
    if any(b in u for b in BANNED_SUBSTRINGS):
        return False
    if _normalize_text(u) in ood_norms:
        return False
    return True


def is_clean_spoken_reply(a: str, u: str, ood_norms: Set[str]) -> bool:
    if not a or len(a) < 16 or len(a) > 74:
        return False
    if cjk_ratio(a) < 0.72 or ascii_ratio(a) > 0.12:
        return False
    if EMOJI_RE.search(a):
        return False
    if any(b in a for b in BAD_REPLY_SUBSTRINGS):
        return False
    if any(b in a for b in BANNED_SUBSTRINGS):
        return False
    na = _normalize_text(a)
    if not na or na in ood_norms or na == _normalize_text(u):
        return False
    if has_repetition_loop(a):
        return False
    # Reject truncated replies that don't end with natural Chinese punctuation
    if a[-1] not in "。！？~～":
        return False
    return True


def generate_stock_replies_batched(
    candidates: Sequence[Dict[str, Any]],
    out_jsonl: Path,
    *,
    target_clean: int,
    batch_size: int,
    device: str,
) -> List[Dict[str, Any]]:
    """Run resumable batched left-padded Frozen Stock LFM3-Omni-2B pure-text No-Think generation."""
    ood_norms = load_ood_exact_norm_texts()
    done_by_cid: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done_by_cid[str(r["clip_id"])] = r

    clean_rows = [r for r in done_by_cid.values() if r.get("clean_ok")]
    print(
        f"[Stock Distill] Resumed: total_processed={len(done_by_cid)}, clean_ok={len(clean_rows)} / target={target_clean}",
        flush=True,
    )
    if len(clean_rows) >= target_clean:
        return clean_rows[:target_clean]

    todo = [c for c in candidates if str(c["clip_id"]) not in done_by_cid]
    if not todo:
        return clean_rows

    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, proc = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    tok = proc.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    t0 = time.perf_counter()
    processed_now = 0
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8") as fout:
        for b0 in range(0, len(todo), batch_size):
            if len(clean_rows) >= target_clean:
                break
            batch_items = todo[b0 : b0 + batch_size]
            convs = [
                [{"role": "system", "content": QA_SYSTEM_PROMPT}, {"role": "user", "content": str(it["user_text"])}]
                for it in batch_items
            ]
            texts = [
                proc.apply_chat_template(c, add_generation_prompt=True, enable_thinking=False, tokenize=False)
                for c in convs
            ]
            enc = tok(texts, return_tensors="pt", padding=True).to(dev)
            plen = int(enc["input_ids"].shape[1])
            with torch.no_grad():
                out = full_omni.generate(
                    **enc,
                    max_new_tokens=96,
                    generation_mode="text",
                    do_sample=False,
                )
            for i, it in enumerate(batch_items):
                sl = int(out.sequence_lengths[i]) if hasattr(out, "sequence_lengths") else int(out.sequences.shape[1])
                ans = tok.decode(out.sequences[i, plen:sl], skip_special_tokens=True)
                ans = ans.replace("<think>", "").replace("</think>", "").strip()
                ans = re.sub(r"\s+", " ", ans).strip()
                ok = is_clean_spoken_reply(ans, str(it["user_text"]), ood_norms)
                rec = {
                    "clip_id": it["clip_id"],
                    "row_idx": it.get("row_idx"),
                    "user_text": it["user_text"],
                    "stock_assistant_text": ans,
                    "dur_s": it["dur_s"],
                    "source": "v14_stock_distilled_minimind_zh",
                    "voice": it.get("voice", "minimind_a2a_user"),
                    "clean_ok": bool(ok),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if ok:
                    clean_rows.append(rec)
            fout.flush()
            processed_now += len(batch_items)
            if processed_now % (batch_size * 10) == 0 or len(clean_rows) >= target_clean:
                el = time.perf_counter() - t0
                print(
                    f"  [Stock Distill] processed={processed_now}/{len(todo)} clean={len(clean_rows)}/{target_clean} "
                    f"({el:.1f}s, {processed_now/max(el,1e-3):.1f} q/s)",
                    flush=True,
                )

    del full_omni, proc
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    return clean_rows[:target_clean]


def _sha256_tts_key(text: str, voice: str) -> str:
    payload = f"{MAGPIE_MODEL}|{voice}|{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def fetch_magpie_calm_woman_mp3(
    text: str,
    cache_dir: Path,
    *,
    voice: str = ASST_VOICE,
    max_retries: int = 5,
    rate_lock: Optional[threading.Lock] = None,
    backoff_state: Optional[Dict[str, float]] = None,
) -> Tuple[Path, bool]:
    """Fetch single-voice Calm_Woman MP3 with sha256 caching, read-only prior cache lookup, and retry."""
    key = _sha256_tts_key(text, voice)
    out_mp3 = cache_dir / f"{key}.mp3"
    if out_mp3.is_file() and out_mp3.stat().st_size > 1500:
        return out_mp3, True
    for ro_dir in READONLY_MP3_CACHE_DIRS:
        cand = ro_dir / f"{key}.mp3"
        if cand.is_file() and cand.stat().st_size > 1500:
            return cand, True

    opener = build_opener(ProxyHandler({}))
    body = json.dumps({
        "model": MAGPIE_MODEL,
        "voice": voice,
        "input": text,
        "response_format": "mp3",
    }).encode("utf-8")

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        if backoff_state is not None:
            wait_until = backoff_state.get("until", 0.0)
            now = time.time()
            if wait_until > now:
                time.sleep(min(wait_until - now, 8.0))
        try:
            req = Request(
                MAGPIE_ENDPOINT,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=45) as resp:
                mp3_bytes = resp.read()
            if len(mp3_bytes) < 1500:
                raise RuntimeError(f"Short MP3 response ({len(mp3_bytes)} bytes)")
            tmp_p = cache_dir / f"{key}.{threading.get_ident()}.tmp"
            tmp_p.write_bytes(mp3_bytes)
            tmp_p.replace(out_mp3)
            return out_mp3, False
        except (HTTPError, URLError, TimeoutError, RuntimeError) as exc:
            last_err = exc
            sleep_s = min(1.5 * (2 ** (attempt - 1)), 12.0)
            if rate_lock is not None and backoff_state is not None:
                with rate_lock:
                    backoff_state["until"] = max(backoff_state.get("until", 0.0), time.time() + sleep_s)
            time.sleep(sleep_s)

    raise RuntimeError(f"Magpie TTS failed after {max_retries} retries for {text[:30]!r}: {last_err}")


def decode_mp3_to_24k_f32(mp3_path: Path) -> Optional[np.ndarray]:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp3_path),
        "-f", "s16le", "-ac", "1", "-ar", "24000", "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or len(res.stdout) < 4800:
        return None
    return np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def synthesize_and_encode_liquid_codec(
    rows: Sequence[Dict[str, Any]],
    mp3_cache_dir: Path,
    codec_cache_path: Path,
    *,
    concurrency: int,
    device: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Synthesize Calm_Woman MP3s concurrently (resumable) and encode compact 12-codebook LiquidCodec."""
    mp3_cache_dir.mkdir(parents=True, exist_ok=True)
    existing_codec: Dict[str, torch.Tensor] = {}
    if codec_cache_path.is_file():
        existing_codec = torch.load(codec_cache_path, map_location="cpu", weights_only=True)

    rate_lock = threading.Lock()
    backoff_state: Dict[str, float] = {"until": 0.0}
    mp3_paths: Dict[str, Path] = {}
    cached_cnt = 0
    fetched_cnt = 0
    failed_cnt = 0

    t_tts = time.perf_counter()
    print(
        f"[Magpie TTS] Synthesizing {len(rows)} Calm_Woman replies (concurrency={concurrency}, already_codec={len(existing_codec)})...",
        flush=True,
    )
    need_tts = [r for r in rows if f"v14_asst_{r['clip_id']}" not in existing_codec]
    if need_tts:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            fut_map = {
                pool.submit(
                    fetch_magpie_calm_woman_mp3,
                    str(r["stock_assistant_text"]),
                    mp3_cache_dir,
                    voice=ASST_VOICE,
                    rate_lock=rate_lock,
                    backoff_state=backoff_state,
                ): r
                for r in need_tts
            }
            done = 0
            for fut in as_completed(fut_map):
                r = fut_map[fut]
                done += 1
                try:
                    p, was_cached = fut.result()
                    mp3_paths[str(r["clip_id"])] = p
                    if was_cached:
                        cached_cnt += 1
                    else:
                        fetched_cnt += 1
                except Exception as exc:
                    failed_cnt += 1
                    print(f"  [TTS FAIL] {r['clip_id']}: {exc}", flush=True)
                if done % 200 == 0 or done == len(need_tts):
                    el = time.perf_counter() - t_tts
                    print(
                        f"  [Magpie TTS] {done}/{len(need_tts)} (fetched={fetched_cnt}, cached={cached_cnt}, "
                        f"fail={failed_cnt}, {el:.1f}s, {done/max(el,1e-3):.2f}/s)",
                        flush=True,
                    )

    # Decode MP3 -> 24 kHz in RAM & encode to 12-codebook LiquidCodec on MPS!
    t_lc = time.perf_counter()
    to_encode = [(str(r["clip_id"]), mp3_paths[str(r["clip_id"])]) for r in need_tts if str(r["clip_id"]) in mp3_paths]
    print(f"[LiquidCodec] Encoding {len(to_encode)} newly synthesized Calm_Woman clips to 12-codebook frames...", flush=True)

    # Parallel RAM decode in chunks of 200, then encode on GPU/MPS via LiquidCodec directly in RAM (0 WAV disk writes!)
    codec_model, codec_dev = LH.get_liquid_codec(model_dir=str(MODEL_DIR), device=device)
    eos_cap = int(LH.LFM3_OMNI_AUDIO_EOS_CODE) - 1
    for c0 in range(0, len(to_encode), 200):
        chunk = to_encode[c0 : c0 + 200]
        with ThreadPoolExecutor(max_workers=8) as dpool:
            pcms = list(dpool.map(lambda it: decode_mp3_to_24k_f32(it[1]), chunk))
        for (cid, _), pcm in zip(chunk, pcms):
            if pcm is None:
                continue
            dur_s = float(len(pcm)) / 24000.0
            rms = float(np.sqrt(np.mean(pcm ** 2)))
            if dur_s < 0.7 or dur_s > 22.0 or rms < 0.005:
                continue
            pcm_list = LH.trim_silence(pcm.tolist(), 24000, threshold_db=-38.0, pad_ms=30, min_ms=160)
            peak = max((abs(x) for x in pcm_list), default=0.0)
            if peak > 0.95:
                sc = 0.92 / peak
                pcm_list = [x * sc for x in pcm_list]
            wav_t = torch.tensor(pcm_list, dtype=torch.float32, device=codec_dev).unsqueeze(0)
            with torch.no_grad():
                codes = codec_model.encode(wav_t).audio_codes  # [1, 12, F]
            frames_t = codes[0].transpose(0, 1).to("cpu").clamp(0, eos_cap - 1).to(torch.int16)
            if int(frames_t.shape[0]) < 8:
                continue
            codec_id = f"v14_asst_{cid}"
            existing_codec[codec_id] = frames_t
        done_enc = min(c0 + 200, len(to_encode))
        el_lc = time.perf_counter() - t_lc
        print(f"  [LiquidCodec] {done_enc}/{len(to_encode)} ({el_lc:.1f}s, total_codec={len(existing_codec)})", flush=True)
        # Incremental atomic checkpoint so encoding is 100% resumable
        tmp_c = codec_cache_path.with_suffix(".pt.tmp")
        torch.save(existing_codec, tmp_c)
        tmp_c.replace(codec_cache_path)

    valid_rows: List[Dict[str, Any]] = []
    for r in rows:
        codec_id = f"v14_asst_{r['clip_id']}"
        if codec_id not in existing_codec:
            continue
        n_frames = int(existing_codec[codec_id].shape[0])
        valid_rows.append({
            "id": f"v14_sqa_{r['clip_id']}",
            "task": "speech_qa_nothink",
            "clip_id": r["clip_id"],
            "voice": r.get("voice", "minimind_a2a_user"),
            "source": "v14_stock_distilled_minimind_zh",
            "user_text": r["user_text"],
            "assistant_text": r["stock_assistant_text"],
            "dur_s": r["dur_s"],
            "system_prompt": QA_SYSTEM_PROMPT,
            "asst_codec_id": codec_id,
            "asst_frames": n_frames,
            "asst_dur_s": round(n_frames / 12.5, 2),
        })

    tts_stats = {
        "endpoint": MAGPIE_ENDPOINT,
        "model": MAGPIE_MODEL,
        "voice": ASST_VOICE,
        "concurrency": concurrency,
        "fetched": fetched_cnt,
        "cached": cached_cnt,
        "failed": failed_cnt,
        "tts_elapsed_sec": round(time.perf_counter() - t_tts, 2),
        "liquid_codec_elapsed_sec": round(time.perf_counter() - t_lc, 2),
    }
    return valid_rows, existing_codec, tts_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V14 Route A open-domain Stock-distilled Calm_Woman dataset.")
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--target-clean", type=int, default=2250)
    parser.add_argument("--n-val", type=int, default=50)
    parser.add_argument("--gen-batch-size", type=int, default=24)
    parser.add_argument("--tts-concurrency", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ood_norms = load_ood_exact_norm_texts()

    # Load all 5,460 precomputed zero-leakage MiniMind-O queries from V13
    mm_train = [
        json.loads(l) for l in (args.v13_dataset_dir / "minimind_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    clean_cands = [r for r in mm_train if is_clean_open_question(str(r["user_text"]), ood_norms)]
    rng = random.Random(args.seed)
    rng.shuffle(clean_cands)
    print(f"[V14 Data] Candidate open-domain Chinese questions: {len(clean_cands)} / {len(mm_train)}", flush=True)

    # Step 1: Batched Frozen Stock LFM3-Omni-2B pure-text No-Think generation
    raw_distill_jsonl = args.out_dir / "stock_distilled_raw.jsonl"
    clean_distilled = generate_stock_replies_batched(
        clean_cands,
        raw_distill_jsonl,
        target_clean=args.target_clean,
        batch_size=args.gen_batch_size,
        device=args.device,
    )
    print(f"[V14 Data] Clean Stock-distilled spoken replies: {len(clean_distilled)}", flush=True)

    # Step 2: Magpie Calm_Woman synthesis + in-RAM 24 kHz LiquidCodec 12-codebook encoding
    mp3_cache_dir = args.out_dir / "tts_mp3_cache"
    codec_cache_path = args.out_dir / "v14_asst_codec_cache.pt"
    valid_rows, codec_cache, tts_stats = synthesize_and_encode_liquid_codec(
        clean_distilled,
        mp3_cache_dir,
        codec_cache_path,
        concurrency=args.tts_concurrency,
        device=args.device,
    )

    # Step 3: Strict final zero-leakage audit
    violations: List[str] = []
    for r in valid_rows:
        for fld in (str(r["user_text"]), str(r["assistant_text"])):
            if _normalize_text(fld) in ood_norms:
                violations.append(f"Exact OOD/TTS text match: {r['id']}")
            for b in BANNED_SUBSTRINGS:
                if b in fld:
                    violations.append(f"Banned phrase {b!r} in {r['id']}: {fld[:40]}")
    assert len(violations) == 0, f"Leakage audit failed: {violations[:10]}"

    # Step 4: Deterministic train/val split
    rng2 = random.Random(args.seed + 7)
    rows_shuf = list(valid_rows)
    rng2.shuffle(rows_shuf)
    val_rows = rows_shuf[: args.n_val]
    train_rows = rows_shuf[args.n_val :]

    def _write_jsonl(p: Path, rs: Sequence[Dict[str, Any]]) -> None:
        with p.open("w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(args.out_dir / "v14_open_train.jsonl", train_rows)
    _write_jsonl(args.out_dir / "v14_open_val.jsonl", val_rows)

    new_frames = sum(int(r["asst_frames"]) for r in train_rows)
    new_hours = round((new_frames / 12.5) / 3600.0, 3)

    base_manifest = json.loads((args.base_dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    base_hours = float(base_manifest.get("train_unique_asst_speech_hours", 3.12))
    base_clips = int(base_manifest.get("unique_train_asst_clips", 1134))

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "new_open_domain_stock_distilled": {
            "total": len(valid_rows),
            "train": len(train_rows),
            "val": len(val_rows),
            "mean_asst_chars": round(sum(len(r["assistant_text"]) for r in valid_rows) / max(1, len(valid_rows)), 1),
            "train_asst_frames": new_frames,
            "train_asst_hours": new_hours,
            "codec_cache_path": str(codec_cache_path),
            "codec_cache_mb": round(codec_cache_path.stat().st_size / (1024.0 * 1024.0), 2),
        },
        "combined_single_voice_calm_woman": {
            "total_train_unique_clips": base_clips + len(train_rows),
            "total_train_asst_hours": round(base_hours + new_hours, 2),
            "voice": ASST_VOICE,
        },
        "tts": tts_stats,
        "leakage_passed": True,
        "leakage_violations": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[V14 Data Done] {json.dumps(manifest, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
