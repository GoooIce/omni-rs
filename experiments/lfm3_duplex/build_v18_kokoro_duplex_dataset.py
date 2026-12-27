#!/usr/bin/env python3
"""Step 1 (V18): Zero-cost incremental expansion of Kokoro-82M-v1.1-zh (zf_039) corpus to 8.0-10.0 hours.

Strict invariants:
  - ZERO Magpie / external TTS calls!
  - Reuses 100% of V17's 1,828 clean Kokoro zf_039 12-codebook clips (4.36h, Mean CER 0.0066)
    and links matching SQA clips back to their existing 160ms streaming `enc_cache` `clip_id`.
  - Incrementally synthesizes ~2,300-2,600 NEW zero-leakage clips on MPS (~5 min) using
    chat-scratch Kokoro venv (`zf_039`), covering:
      * Open-domain & multi-scene Voice QA SQA (`v14_open_train`, `base_v11 speech_qa`, `v13_minimind`)
      * Diverse Chinese TTS (`base_v11 zh_tts`, `text_qa` answers, rich tones/erhua/numbers)
      * ~40 natural short Chinese backchannel phrases for Rust side-chain full-duplex clarity
  - Batched frozen Stock `LFM3-Omni-2B` Chinese ASR gate (`align_cer <= 0.06`, keeping overall Mean `< 0.015`).
  - Completely frozen `LiquidCodec` (`processor.encode_audio`) -> `[T, 12]` `int16`.
  - Splits 80 held-out validation clips (`40` SQA + `40` TTS), passes `assert_zero_leakage`
    (E01-E10, H01-H03, TTS01-05, S01-S10, weather, advice, 7/7 Text QA, Round-11 canary, exact + 7-gram).
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import wave
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from build_v17_kokoro_deaccent_dataset import (
    DEFAULT_BASE_DIR,
    DEFAULT_CANARY_META,
    DEFAULT_V13_DIR,
    DEFAULT_V14_DIR,
    KOKORO_CACHE_SNAP,
    KOKORO_VOICE_PT,
    OFFICIAL_TTS_ZH_FEMALE,
    S01_TO_S10,
    STOCK_MODEL_DIR,
    _batch_transcribe_16k,
    build_standalone_guard,
    check_standalone_leakage,
    clean_kokoro_text_ok,
    count_zh_chars,
    norm_zh,
    read_wav_24k_f32,
    write_wav_24k_mono,
)

DEFAULT_V17_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18_kokoro_duplex" / "dataset"

# ~42 natural short Chinese backchannel phrases (including ultra-short 2-4 char acknowledgments)
V18_BACKCHANNEL_PHRASES: List[str] = [
    "嗯嗯。",
    "明白。",
    "好的。",
    "对对对。",
    "是的。",
    "好嘞。",
    "收到。",
    "了解。",
    "嗯嗯，我在听呢。",
    "好嘞，你接着说。",
    "明白啦，继续说吧。",
    "嗯，听起来很有道理。",
    "哦哦，原来是这样啊。",
    "嗯嗯，我记下来了。",
    "对对，确实是这样。",
    "哈哈，听着挺有意思的。",
    "好的，没问题，你说吧。",
    "嗯，我明白你的意思了。",
    "噢，怪不得会这样呢。",
    "嗯嗯，后来怎么样了？",
    "行，我一直听着呢。",
    "是呀，这确实挺让人头疼的。",
    "好的，收到啦。",
    "嗯，这点确实挺关键的。",
    "哎呀，那可真不容易。",
    "嗯嗯，你慢慢说不着急。",
    "好呀，这个想法挺不错的。",
    "哦，原来还有这回事儿。",
    "嗯，了解，你继续讲。",
    "对，确实得注意一下。",
    "哇，那挺顺利的呀。",
    "嗯嗯，听着确实挺划算的。",
    "好，我帮你留意着。",
    "嗯，挺清楚的，接着说吧。",
    "哦，难怪刚才觉得有点怪。",
    "行嘞，咱一步一步来。",
    "嗯嗯，我懂了。",
    "明白，那接下来呢？",
    "哈哈，太真实了。",
    "是呢，换谁都会这么想。",
    "好滴，完全没问题。",
    "嗯，听起来挺靠谱的。",
]


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_sqa_lookup_maps() -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load all existing zero-leakage SQA & TTS text pools and index SQA rows by normalized assistant_text."""
    v14_tr = _load_jsonl(DEFAULT_V14_DIR / "v14_open_train.jsonl")
    v14_va = _load_jsonl(DEFAULT_V14_DIR / "v14_open_val.jsonl")
    base_tr = _load_jsonl(DEFAULT_BASE_DIR / "train.jsonl")
    mm_tr = _load_jsonl(DEFAULT_V13_DIR / "minimind_train.jsonl")
    mm_va = _load_jsonl(DEFAULT_V13_DIR / "minimind_val.jsonl")

    sqa_by_norm: Dict[str, Dict[str, Any]] = {}
    # Priority: v14_open -> base_sqa -> minimind (all have precomputed 160ms streaming enc_cache!)
    for r in v14_tr + v14_va:
        if r.get("clip_id") and r.get("assistant_text"):
            nt = norm_zh(str(r["assistant_text"]))
            if nt and nt not in sqa_by_norm:
                sqa_by_norm[nt] = {
                    "kind": "open_sqa",
                    "clip_id": str(r["clip_id"]),
                    "user_text": str(r.get("user_text") or "").strip(),
                    "source": f"v14_open:{r.get('source', 'open')}",
                }
    for r in base_tr:
        if r.get("task") == "speech_qa_interleaved" and r.get("clip_id") and r.get("assistant_text"):
            nt = norm_zh(str(r["assistant_text"]))
            if nt and nt not in sqa_by_norm:
                sqa_by_norm[nt] = {
                    "kind": "base_sqa",
                    "clip_id": str(r["clip_id"]),
                    "user_text": str(r.get("user_text") or "").strip(),
                    "source": f"base_v11:{r.get('source', 'base_sqa')}",
                }
    for r in mm_tr + mm_va:
        if r.get("clip_id") and r.get("assistant_text"):
            nt = norm_zh(str(r["assistant_text"]))
            if nt and nt not in sqa_by_norm:
                sqa_by_norm[nt] = {
                    "kind": "open_sqa",
                    "clip_id": str(r["clip_id"]),
                    "user_text": str(r.get("user_text") or "").strip(),
                    "source": "v13_minimind:minimind_o",
                }
    return sqa_by_norm, v14_tr + v14_va, base_tr, mm_tr, mm_va


def stage_select_and_synth(args: argparse.Namespace) -> None:
    from kokoro import KModel, KPipeline

    out_dir: Path = args.out_dir
    wav_dir = out_dir / "_tmp_wavs"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    exact_norms, bench_norms = build_standalone_guard()
    sqa_by_norm, v14_all, base_tr, mm_tr, mm_va = build_sqa_lookup_maps()

    # 1. Reuse 100% of V17's 1,828 clean Kokoro zf_039 clips and enrich matching SQA rows with clip_id & user_text
    v17_rows = _load_jsonl(DEFAULT_V17_DIR / "train_audio.jsonl") + _load_jsonl(DEFAULT_V17_DIR / "val_audio.jsonl")
    reused_rows: List[Dict[str, Any]] = []
    used_norms: Set[str] = set()
    for r in v17_rows:
        at = str(r["assistant_text"]).strip()
        nt = norm_zh(at)
        if not nt or nt in used_norms:
            continue
        if check_standalone_leakage(at, exact_norms, bench_norms) is not None:
            continue
        match = sqa_by_norm.get(nt)
        if match and check_standalone_leakage(match["user_text"], exact_norms, bench_norms) is None:
            kind = match["kind"]
            clip_id = match["clip_id"]
            user_text = match["user_text"]
        else:
            kind = "tts"
            clip_id = None
            user_text = at
        used_norms.add(nt)
        rec = dict(r)
        rec["kind"] = kind
        rec["clip_id"] = clip_id
        rec["user_text"] = user_text
        rec["reused_from_v17"] = True
        rec["is_backchannel"] = False
        reused_rows.append(rec)

    reused_hrs = sum(int(r["asst_frames"]) for r in reused_rows) * 0.08 / 3600.0
    reused_kinds = Counter(r["kind"] for r in reused_rows)
    print(
        f"[Stage 1A V18] Reused {len(reused_rows)} V17 clips ({reused_hrs:.3f}h), kinds={dict(reused_kinds)}",
        flush=True,
    )
    (out_dir / "reused_v17_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in reused_rows) + "\n", encoding="utf-8"
    )

    # 2. Select NEW unseen zero-leakage candidates to expand from 4.36h -> ~9.0-9.5h (target ~5.3h new raw -> ~4.5-5.0h kept)
    rng = random.Random(args.seed)
    new_cands: List[Dict[str, Any]] = []

    def _try_add(
        ut: str,
        at: str,
        *,
        kind: str,
        clip_id: Optional[str],
        source: str,
        min_chars: int = 12,
        max_chars: int = 68,
        is_backchannel: bool = False,
    ) -> bool:
        at = at.strip()
        ut = ut.strip() or at
        if is_backchannel:
            if not at or len(at) < 2 or len(at) > 24:
                return False
        else:
            if not clean_kokoro_text_ok(at, min_chars=min_chars, max_chars=max_chars):
                return False
        if check_standalone_leakage(at, exact_norms, bench_norms) is not None:
            return False
        if clip_id and check_standalone_leakage(ut, exact_norms, bench_norms) is not None:
            return False
        nt = norm_zh(at)
        if not nt or nt in used_norms:
            return False
        used_norms.add(nt)
        h = hashlib.sha1(f"v18k|{kind}|{clip_id}|{at}".encode("utf-8")).hexdigest()[:12]
        new_cands.append({
            "id": f"v18k_{h}",
            "codec_id": f"kokoro_zf039_{h}",
            "kind": kind,
            "clip_id": clip_id,
            "source": source,
            "text": at,
            "user_text": ut,
            "assistant_text": at,
            "n_chars": count_zh_chars(at),
            "is_backchannel": is_backchannel,
            "reused_from_v17": False,
        })
        return True

    # 2a. Short natural Chinese backchannels first (all ~42)
    for ph in V18_BACKCHANNEL_PHRASES:
        _try_add(ph, ph, kind="tts", clip_id=None, source="v18_backchannel", is_backchannel=True)

    # 2b. Remaining v14_open SQA (with 160ms enc_cache!)
    v14_shuf = list(v14_all)
    rng.shuffle(v14_shuf)
    for r in v14_shuf:
        if r.get("clip_id"):
            _try_add(
                str(r.get("user_text") or ""),
                str(r.get("assistant_text") or ""),
                kind="open_sqa",
                clip_id=str(r["clip_id"]),
                source=f"v14_open:{r.get('source', 'open')}",
                min_chars=12,
                max_chars=68,
            )

    # 2c. Remaining base_v11 speech_qa_interleaved (with 160ms enc_cache!)
    base_sqa = [r for r in base_tr if r.get("task") == "speech_qa_interleaved" and r.get("clip_id")]
    rng.shuffle(base_sqa)
    for r in base_sqa:
        _try_add(
            str(r.get("user_text") or ""),
            str(r.get("assistant_text") or ""),
            kind="base_sqa",
            clip_id=str(r["clip_id"]),
            source=f"base_v11:{r.get('source', 'base_sqa')}",
            min_chars=10,
            max_chars=68,
        )

    # 2d. Remaining base_v11 zh_tts_interleaved + text_qa answers (rich phonetic/number TTS!)
    base_tts = [r for r in base_tr if r.get("task") in ("zh_tts_interleaved", "text_qa")]
    rng.shuffle(base_tts)
    for r in base_tts:
        at = str(r.get("assistant_text") or "")
        _try_add(at, at, kind="tts", clip_id=None, source=f"base_v11:{r.get('task')}", min_chars=12, max_chars=68)

    # 2e. Remaining v13_minimind SQA (with 160ms enc_cache! Huge clean pool -> balance short & medium-long)
    mm_all = list(mm_tr) + list(mm_va)
    rng.shuffle(mm_all)
    mm_added = 0
    for r in mm_all:
        if mm_added >= args.max_new_minimind:
            break
        if r.get("clip_id"):
            if _try_add(
                str(r.get("user_text") or ""),
                str(r.get("assistant_text") or ""),
                kind="open_sqa",
                clip_id=str(r["clip_id"]),
                source="v13_minimind:minimind_o",
                min_chars=14,
                max_chars=66,
            ):
                mm_added += 1

    # Also ensure enough diverse TTS (some longer 35-65 char responses from unused minimind as pure TTS if needed)
    if sum(1 for c in new_cands if c["kind"] == "tts") < 700:
        tts_extra = 0
        for r in mm_all:
            if tts_extra >= 650:
                break
            at = str(r.get("assistant_text") or "")
            if _try_add(at, at, kind="tts", clip_id=None, source="v13_minimind_as_tts", min_chars=16, max_chars=65):
                tts_extra += 1

    # Keep backchannels at the front so they are guaranteed synthesized before raw-hour cap!
    bc_cands = [c for c in new_cands if c["is_backchannel"]]
    other_cands = [c for c in new_cands if not c["is_backchannel"]]
    rng.shuffle(other_cands)
    ordered_cands = bc_cands + other_cands[: args.max_new_candidates]
    print(
        f"[Stage 1A V18] Prepared {len(ordered_cands)} NEW candidates (kinds={dict(Counter(c['kind'] for c in ordered_cands))}, backchannels={len(bc_cands)})",
        flush=True,
    )

    # 3. Synthesize new candidates on MPS with Kokoro zf_039
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    model = KModel(
        repo_id="hexgrad/Kokoro-82M-v1.1-zh",
        config=str(KOKORO_CACHE_SNAP / "config.json"),
        model=str(KOKORO_CACHE_SNAP / "kokoro-v1_1-zh.pth"),
    ).to(dev).eval()
    pipe = KPipeline(lang_code="z", repo_id="hexgrad/Kokoro-82M-v1.1-zh", model=model, device=dev)
    _ = list(pipe(ordered_cands[0]["text"], voice=str(KOKORO_VOICE_PT), speed=1.0))
    print(f"[Stage 1A V18] Kokoro loaded on {dev} in {time.perf_counter() - t0:.2f}s", flush=True)

    synth_jsonl = out_dir / "new_synth_candidates.jsonl"
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if synth_jsonl.is_file():
        for l in synth_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_by_id[str(r["id"])] = r
        print(f"[Stage 1A V18] Resumed {len(done_by_id)} synthesized clips", flush=True)

    ts_all = time.perf_counter()
    new_kept_dur_s = sum(float(r.get("dur_s", 0.0)) for r in done_by_id.values() if r.get("synth_ok"))
    new_kept_cnt = sum(1 for r in done_by_id.values() if r.get("synth_ok"))
    rejects = Counter()

    with synth_jsonl.open("a", encoding="utf-8") as fout:
        for idx, c in enumerate(ordered_cands, 1):
            if c["id"] in done_by_id:
                continue
            if (not c["is_backchannel"]) and new_kept_dur_s >= args.target_new_raw_hours * 3600.0 and new_kept_cnt >= 2100:
                print(
                    f"[Stage 1A V18] Reached target new raw audio {new_kept_dur_s/3600:.2f}h ({new_kept_cnt} clips), stopping synth.",
                    flush=True,
                )
                break

            text = c["text"]
            ps, _ = pipe.g2p(text)
            rec = dict(c)
            if "❓" in ps or not ps.strip():
                rec["synth_ok"] = False
                rec["reject_reason"] = "g2p_unk"
                rejects["g2p_unk"] += 1
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            torch.manual_seed(args.seed + idx)
            ts = time.perf_counter()
            chunks = []
            for _, _, audio in pipe(text, voice=str(KOKORO_VOICE_PT), speed=1.0):
                if audio is not None:
                    chunks.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32))
            gen_s = time.perf_counter() - ts
            pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            dur_s = len(pcm) / 24000.0
            n_chars = c["n_chars"]
            cps = n_chars / max(dur_s, 1e-3)
            rms = float(np.sqrt(np.mean(pcm ** 2))) if pcm.size else 0.0
            peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
            clip_frac = float(np.mean(np.abs(pcm) >= 0.99)) if pcm.size else 0.0

            is_bc = bool(c["is_backchannel"])
            min_dur = 0.4 if is_bc else 1.0
            max_dur = 4.5 if is_bc else 14.0
            reason = None
            if pcm.size == 0 or not np.isfinite(pcm).all():
                reason = "nonfinite"
            elif dur_s < min_dur or dur_s > max_dur:
                reason = "bad_dur"
            elif (not is_bc) and (cps < 2.0 or cps > 5.8):
                reason = "bad_cps"
            elif rms < 1e-3 or peak < 0.02:
                reason = "silence"
            elif clip_frac >= 0.001:
                reason = "clipping"

            rec["dur_s"] = round(dur_s, 3)
            rec["chars_per_sec"] = round(cps, 2)
            rec["gen_s"] = round(gen_s, 4)
            rec["rms_dbfs"] = round(20.0 * math.log10(max(rms, 1e-9)), 2)
            rec["peak_dbfs"] = round(20.0 * math.log10(max(peak, 1e-9)), 2)
            rec["clip_frac"] = round(clip_frac, 6)

            if reason is not None:
                rec["synth_ok"] = False
                rec["reject_reason"] = reason
                rejects[reason] += 1
            else:
                wav_p = wav_dir / f"{c['id']}.wav"
                write_wav_24k_mono(pcm, wav_p)
                rec["synth_ok"] = True
                rec["reject_reason"] = None
                rec["wav_path"] = str(wav_p)
                new_kept_dur_s += dur_s
                new_kept_cnt += 1

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 250 == 0:
                fout.flush()
                el = time.perf_counter() - ts_all
                print(
                    f"  [Stage 1A V18] {idx}/{len(ordered_cands)} | new_kept={new_kept_cnt} ({new_kept_dur_s/3600:.2f}h) "
                    f"rejects={dict(rejects)} ({el:.1f}s)",
                    flush=True,
                )

    print(
        f"[Stage 1A V18 DONE] new_kept={new_kept_cnt} ({new_kept_dur_s/3600:.3f}h) + V17 reused={len(reused_rows)} ({reused_hrs:.3f}h), "
        f"rejects={dict(rejects)}, elapsed={time.perf_counter() - ts_all:.1f}s",
        flush=True,
    )


def stage_asr_and_encode(args: argparse.Namespace) -> None:
    DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
    DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
    for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from build_stage1_zh_qa_dataset import _normalize_text
    from build_v16_arma2_scaled_dataset import build_extended_leakage_guard
    from build_v16_arma_dataset import assert_zero_leakage, check_text_leakage
    from eval_zh_duplex import normalize_zh_for_cer, zh_cer
    import local_hooks as LH
    from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

    out_dir: Path = args.out_dir
    exact_norms, banned_subs, bench_norms = build_extended_leakage_guard(DEFAULT_CANARY_META)
    for _, s_txt in S01_TO_S10:
        exact_norms.add(_normalize_text(s_txt))
        zt = normalize_zh_for_cer(s_txt)
        if len(zt) >= 7:
            bench_norms.append(zt)

    # Verify which clip_ids actually exist in existing 160ms streaming enc_cache
    enc_keys: Set[str] = set()
    for p in (
        DEFAULT_BASE_DIR / "stream_enc_cache.pt",
        DEFAULT_V13_DIR / "minimind_5k_enc_cache.pt",
        DEFAULT_V13_DIR / "human_disjoint_enc_cache.pt",
    ):
        if p.is_file():
            d = torch.load(p, map_location="cpu", weights_only=True)
            enc_keys.update(d.keys())
            del d
    print(f"[Stage 1B V18] Verified {len(enc_keys)} cached 160ms streaming enc_cache clip_ids", flush=True)

    # Load reused V17 rows & codecs
    v17_reused_raw = _load_jsonl(out_dir / "reused_v17_rows.jsonl")
    v17_codec: Dict[str, torch.Tensor] = torch.load(
        DEFAULT_V17_DIR / "kokoro_codec_cache.pt", map_location="cpu", weights_only=True
    )
    reused_rows: List[Dict[str, Any]] = []
    for r in v17_reused_raw:
        if (
            check_text_leakage(str(r.get("user_text") or ""), exact_norms, banned_subs, bench_norms) is not None
            or check_text_leakage(str(r.get("assistant_text") or ""), exact_norms, banned_subs, bench_norms) is not None
        ):
            continue
        if r.get("clip_id") and str(r["clip_id"]) not in enc_keys:
            r["clip_id"] = None
            r["kind"] = "tts"
            r["user_text"] = r["assistant_text"]
        assert str(r["codec_id"]) in v17_codec
        reused_rows.append(r)

    # Load newly synthesized WAVs
    synth_raw = _load_jsonl(out_dir / "new_synth_candidates.jsonl")
    synth_ok_rows: List[Dict[str, Any]] = []
    dropped_leak = 0
    for r in synth_raw:
        if not (r.get("synth_ok") and r.get("wav_path") and Path(r["wav_path"]).is_file()):
            continue
        if (
            check_text_leakage(str(r.get("user_text") or ""), exact_norms, banned_subs, bench_norms) is not None
            or check_text_leakage(str(r.get("assistant_text") or ""), exact_norms, banned_subs, bench_norms) is not None
        ):
            dropped_leak += 1
            continue
        if r.get("clip_id") and str(r["clip_id"]) not in enc_keys:
            r["clip_id"] = None
            r["kind"] = "tts"
            r["user_text"] = r["assistant_text"]
        synth_ok_rows.append(r)

    print(
        f"[Stage 1B V18] Reused={len(reused_rows)}, New synth_ok={len(synth_ok_rows)} (dropped_leak={dropped_leak})",
        flush=True,
    )
    assert_zero_leakage(reused_rows + synth_ok_rows, exact_norms, banned_subs, bench_norms)

    # Run batched frozen Stock ASR + frozen LiquidCodec on ONLY the new WAVs
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, proc = loop_mod.load_lfm3_omni_full(str(STOCK_MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token_id is None:
        proc.tokenizer.pad_token_id = proc.tokenizer.eos_token_id
    codec = proc.audio_tokenizer.to(dev)
    codec.eval()

    prog_jsonl = out_dir / "new_asr_encode_progress.jsonl"
    prog_codec_p = out_dir / "new_progress_codec_cache.pt"
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if prog_jsonl.is_file():
        for l in prog_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_by_id[str(r["id"])] = r
    new_codec: Dict[str, torch.Tensor] = (
        torch.load(prog_codec_p, map_location="cpu", weights_only=True) if prog_codec_p.is_file() else {}
    )

    todo = [r for r in synth_ok_rows if str(r["id"]) not in done_by_id]
    todo.sort(key=lambda r: float(r["dur_s"]))
    print(f"[Stage 1B V18] Resumed {len(done_by_id)}/{len(synth_ok_rows)}, remaining={len(todo)}", flush=True)

    t0 = time.perf_counter()
    bs = args.asr_batch_size
    chunk_save = 96
    for super_start in range(0, len(todo), chunk_save):
        block = todo[super_start : super_start + chunk_save]
        new_recs: List[Dict[str, Any]] = []
        for b0 in range(0, len(block), bs):
            sub = block[b0 : b0 + bs]
            wavs24 = [read_wav_24k_f32(Path(r["wav_path"])) for r in sub]
            pcms16 = [
                np.interp(
                    np.linspace(0.0, max(0, len(w) - 1), max(1, int(round(len(w) * 16000.0 / 24000.0)))),
                    np.arange(len(w)),
                    w,
                ).astype(np.float32)
                for w in wavs24
            ]
            if len(sub) > 1 and bs > 1:
                hyps = _batch_transcribe_16k(full_omni, proc, pcms16, device=dev)
            else:
                hyps = [LH.transcribe_pcm_16k_lfm3(full_omni, proc, p, device=dev) for p in pcms16]

            for r, w24, hyp in zip(sub, wavs24, hyps):
                cer = round(float(zh_cer(r["assistant_text"], hyp)), 4)
                rec = dict(r)
                rec["stock_asr_hyp"] = hyp
                rec["stock_asr_cer"] = cer
                is_bc = bool(r.get("is_backchannel", False))
                cer_thr = 0.25 if (is_bc and len(normalize_zh_for_cer(r["assistant_text"])) <= 4) else args.max_cer
                if cer <= cer_thr:
                    peak = float(np.max(np.abs(w24)))
                    arr = (w24 * (0.92 / peak)) if peak > 0.95 else w24
                    codes = proc.encode_audio(arr)
                    codes_i16 = codes.contiguous().to(torch.int16)
                    n_frames = int(codes_i16.shape[0])
                    rec["asst_frames"] = n_frames
                    rec["asst_dur_s"] = round(n_frames * 0.08, 3)
                    rec["kept"] = True
                    new_codec[str(rec["codec_id"])] = codes_i16
                else:
                    rec["kept"] = False
                    rec["reject_reason"] = "high_cer"
                new_recs.append(rec)

        with prog_jsonl.open("a", encoding="utf-8") as fout:
            for rec in new_recs:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_by_id[str(rec["id"])] = rec
        tmp_pt = out_dir / "new_progress_codec_cache.pt.tmp"
        torch.save(new_codec, tmp_pt)
        tmp_pt.replace(prog_codec_p)

        kept_now = [r for r in done_by_id.values() if r.get("kept")]
        hrs_now = sum(int(r["asst_frames"]) for r in kept_now) * 0.08 / 3600.0
        mean_c = float(np.mean([r["stock_asr_cer"] for r in kept_now])) if kept_now else 0.0
        print(
            f"  [Stage 1B V18] {min(super_start+chunk_save, len(todo))}/{len(todo)} | "
            f"new_kept={len(kept_now)}/{len(done_by_id)} (+{hrs_now:.2f}h, mean_cer={mean_c:.4f}) ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    del full_omni, proc, codec
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    # Merge V17 reused + new kept
    kept_new = [r for r in done_by_id.values() if r.get("kept")]
    combined = reused_rows + kept_new
    final_leak = assert_zero_leakage(combined, exact_norms, banned_subs, bench_norms)

    all_codec: Dict[str, torch.Tensor] = {}
    for r in combined:
        cid = str(r["codec_id"])
        all_codec[cid] = v17_codec[cid] if r.get("reused_from_v17") else new_codec[cid]
        r.pop("wav_path", None)
        r["system_prompt"] = OFFICIAL_TTS_ZH_FEMALE

    # Split 80 validation clips (40 SQA + 40 TTS)
    rng = random.Random(args.seed + 2027)
    sqa_all = [r for r in combined if r["kind"] in ("open_sqa", "base_sqa")]
    tts_all = [r for r in combined if r["kind"] == "tts" and not r.get("is_backchannel")]
    bc_all = [r for r in combined if r.get("is_backchannel")]
    rng.shuffle(sqa_all)
    rng.shuffle(tts_all)

    sqa_val = sqa_all[:40]
    sqa_train = sqa_all[40:]
    tts_val = tts_all[:40]
    tts_train = tts_all[40:] + bc_all

    def _dump(p: Path, rows: List[Dict[str, Any]]) -> None:
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _dump(out_dir / "v18_sqa_train.jsonl", sqa_train)
    _dump(out_dir / "v18_sqa_val.jsonl", sqa_val)
    _dump(out_dir / "v18_tts_train.jsonl", tts_train)
    _dump(out_dir / "v18_tts_val.jsonl", tts_val)

    final_pt = out_dir / "v18_kokoro_codec_cache.pt"
    torch.save(all_codec, final_pt)

    total_frames = sum(int(r["asst_frames"]) for r in combined)
    total_hrs = total_frames * 0.08 / 3600.0
    cers = np.asarray([float(r["stock_asr_cer"]) for r in combined], dtype=np.float64)
    durs = np.asarray([float(r["asst_dur_s"]) for r in combined], dtype=np.float64)
    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "voice": "Kokoro-82M-v1.1-zh (zf_039)",
        "magpie_calls": 0,
        "reused_v17_count": len(reused_rows),
        "new_synth_ok": len(synth_ok_rows),
        "new_kept": len(kept_new),
        "total_kept": len(combined),
        "sqa_train": len(sqa_train),
        "sqa_val": len(sqa_val),
        "tts_train": len(tts_train),
        "tts_val": len(tts_val),
        "backchannel_kept": len(bc_all),
        "by_kind": dict(Counter(r["kind"] for r in combined)),
        "total_frames": total_frames,
        "total_hours": round(total_hrs, 3),
        "mean_align_cer": round(float(cers.mean()), 4),
        "median_align_cer": round(float(np.median(cers)), 4),
        "zero_cer_rate": round(float((cers == 0.0).mean()), 4),
        "mean_dur_s": round(float(durs.mean()), 2),
        "codec_cache_mb": round(final_pt.stat().st_size / (1024.0 * 1024.0), 2),
        "zero_leakage_audit": final_leak,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Stage 1B V18 DONE] {json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)

    # Cleanup temp WAVs & progress codec cache
    wav_dir = out_dir / "_tmp_wavs"
    if wav_dir.is_dir() and not args.keep_tmp_wavs:
        shutil.rmtree(wav_dir)
        print(f"[Cleanup] Removed {wav_dir}", flush=True)
    if prog_codec_p.is_file():
        prog_codec_p.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1 (V18): Incremental 8-10h Kokoro zf_039 duplex dataset builder.")
    parser.add_argument("--stage", choices=["select-and-synth", "asr-and-encode"], required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-new-minimind", type=int, default=1600)
    parser.add_argument("--max-new-candidates", type=int, default=2600)
    parser.add_argument("--target-new-raw-hours", type=float, default=5.4)
    parser.add_argument("--max-cer", type=float, default=0.06)
    parser.add_argument("--asr-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--keep-tmp-wavs", action="store_true")
    args = parser.parse_args()
    if args.stage == "select-and-synth":
        stage_select_and_synth(args)
    else:
        stage_asr_and_encode(args)


if __name__ == "__main__":
    main()
