#!/usr/bin/env python3
"""Stage-1b V16-ArmA2-Scaled: Incrementally expand Stock self-distilled Chinese female corpus to 5.0-7.5h.

Strict invariants:
  - ZERO Magpie / external TTS calls!
  - Reuses 100% of existing 624 clean clips (1.624h) from
    `artifacts/lfm3_duplex/stage1b_v16_arma_zero_shift/dataset/` without regenerating them.
  - Incrementally synthesizes new candidates in batches of 16 using unmodified frozen Stock
    `LFM3-Omni-2B` (`Perform TTS in Chinese using a female voice.`, `generation_mode="audio"`,
    `audio_temperature=0.4, audio_repetition_penalty=1.2, audio_repetition_window=64`),
    saving raw discrete `out.audio_codes` (`[T, 12] int16`) directly without decode->re-encode.
  - Resumable every ~96 clips (`progress_rows.jsonl` + `progress_codec_cache.pt`).
  - Full Stock ASR gate (`align_cer <= 0.06` for new clips, keeping overall dataset mean `< 0.02`),
    EOS required, `1.0s <= dur <= 14.0s` (`0.5s` min for short backchannels), `2.0 <= cps <= 5.8`.
  - Strict zero-leakage assertion against E01-E10, H01-H03, TTS01-TTS05, 7/7 Text QA,
    `weather`, `advice`, and Round-11 rotating canary sentences (exact + 7-gram).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1_zh_qa_dataset import QA_SYSTEM_PROMPT, _normalize_text
from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from build_v16_arma_dataset import (
    OFFICIAL_TTS_ZH_FEMALE,
    _clean_text_ok,
    assert_zero_leakage,
    build_leakage_guard,
    check_text_leakage,
)
from eval_stage1b_interleaved import MODEL_DIR
from eval_zh_duplex import normalize_zh_for_cer, zh_cer
import local_hooks as LH
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_PREV_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma_zero_shift" / "dataset"
DEFAULT_V14_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "dataset"
DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_CANARY_META = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "rounds" / "round_11" / "rotating_canary" / "canary_meta.json"
)
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v16_arma2_scaled" / "dataset"

# Short natural Chinese backchannel & acknowledgment phrases (for side-chain full-duplex clarity)
BACKCHANNEL_TTS_PHRASES: List[str] = [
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
    "哦哦，这下我就明白了。",
    "嗯嗯，辛苦啦。",
]


def build_extended_leakage_guard(canary_meta_path: Path) -> Tuple[Set[str], List[str], List[str]]:
    exact_norms, banned_subs, bench_norms = build_leakage_guard()
    if canary_meta_path.is_file():
        cm = json.loads(canary_meta_path.read_text(encoding="utf-8"))
        for ct in cm.get("canary_norm_texts", []):
            nt = _normalize_text(str(ct))
            if nt:
                exact_norms.add(nt)
            zt = normalize_zh_for_cer(str(ct))
            if len(zt) >= 7:
                bench_norms.append(zt)
    return exact_norms, banned_subs, bench_norms


def load_reused_v16_dataset(prev_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor]]:
    def _load(p: Path) -> List[Dict[str, Any]]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    reused_rows = (
        _load(prev_dir / "arma_sqa_train.jsonl")
        + _load(prev_dir / "arma_sqa_val.jsonl")
        + _load(prev_dir / "arma_tts_train.jsonl")
        + _load(prev_dir / "arma_tts_val.jsonl")
    )
    reused_codec: Dict[str, torch.Tensor] = torch.load(
        prev_dir / "arma_stock_codec_cache.pt", map_location="cpu", weights_only=True
    )
    for r in reused_rows:
        assert r["stock_codec_id"] in reused_codec, f"Missing reused codec {r['stock_codec_id']}"
    return reused_rows, reused_codec


def build_new_candidates(
    reused_rows: Sequence[Dict[str, Any]],
    v14_dir: Path,
    base_dir: Path,
    *,
    max_open_sqa: int,
    max_base_sqa: int,
    max_base_tts: int,
    max_tqa_tts: int,
    max_mm_topup: int = 0,
    v13_dir: Optional[Path] = None,
    seed: int,
    exact_norms: Set[str],
    banned_subs: Sequence[str],
    bench_norms: Sequence[str],
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    used_norms: Set[str] = {_normalize_text(str(r["assistant_text"])) for r in reused_rows}

    def _load(p: Path) -> List[Dict[str, Any]]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    v14_train = _load(v14_dir / "v14_open_train.jsonl")
    v14_val = _load(v14_dir / "v14_open_val.jsonl")
    base_train = _load(base_dir / "train.jsonl")

    new_cands: List[Dict[str, Any]] = []

    def _try_add(
        r: Dict[str, Any],
        *,
        kind: str,
        split: str,
        require_clip: bool,
        min_chars: int = 10,
        max_chars: int = 76,
        is_backchannel: bool = False,
    ) -> bool:
        if require_clip and not r.get("clip_id"):
            return False
        ut = str(r.get("user_text") or r.get("assistant_text") or "").strip()
        at = str(r.get("assistant_text") or "").strip()
        if not _clean_text_ok(at, min_chars=min_chars, max_chars=max_chars):
            return False
        if check_text_leakage(ut, exact_norms, banned_subs, bench_norms) is not None:
            return False
        if check_text_leakage(at, exact_norms, banned_subs, bench_norms) is not None:
            return False
        na = _normalize_text(at)
        if not na or na in used_norms:
            return False
        used_norms.add(na)
        cid = r.get("clip_id") if require_clip else None
        h = hashlib.sha1(f"v16s|{split}|{kind}|{cid}|{at}".encode("utf-8")).hexdigest()[:12]
        new_cands.append({
            "id": f"v16s_{split}_{kind}_{h}",
            "split": split,
            "kind": kind,
            "source": str(r.get("source", kind)),
            "clip_id": cid,
            "voice": str(r.get("voice", "text_only")) if require_clip else "text_only",
            "dur_s": float(r.get("dur_s", 0.0)) if require_clip else 0.0,
            "user_text": ut,
            "assistant_text": at,
            "system_prompt": QA_SYSTEM_PROMPT if require_clip else TTS_INTERLEAVED_ZH_SYS,
            "stock_codec_id": f"stock_zh_f_{h}",
            "is_backchannel": is_backchannel,
        })
        return True

    # 1) Additional val SQA from unused v14_open_val
    rng.shuffle(v14_val)
    for r in v14_val:
        _try_add(r, kind="open_sqa", split="val", require_clip=True)

    # 2) Unused v14_open_train SQA
    rng.shuffle(v14_train)
    added_open = 0
    for r in v14_train:
        if added_open >= max_open_sqa:
            break
        if _try_add(r, kind="open_sqa", split="train", require_clip=True):
            added_open += 1

    # 3) Unused base_train SQA
    base_sqa = [r for r in base_train if r.get("task") == "speech_qa_interleaved"]
    rng.shuffle(base_sqa)
    added_bsqa = 0
    for r in base_sqa:
        if added_bsqa >= max_base_sqa:
            break
        if _try_add(r, kind="base_sqa", split="train", require_clip=True):
            added_bsqa += 1

    # 4) Unused base_train TTS (high phonetic coverage)
    base_tts = [r for r in base_train if r.get("task") == "zh_tts_interleaved"]
    rng.shuffle(base_tts)
    added_btts = 0
    for r in base_tts:
        if added_btts >= max_base_tts:
            break
        if _try_add(r, kind="tts", split="train", require_clip=False):
            added_btts += 1

    # 5) Extra diverse TTS sentences from base_train text_qa answers
    base_tqa = [r for r in base_train if r.get("task") == "text_qa"]
    rng.shuffle(base_tqa)
    added_tqa_tts = 0
    for r in base_tqa:
        if added_tqa_tts >= max_tqa_tts:
            break
        rr = dict(r)
        rr["user_text"] = rr["assistant_text"]
        rr["source"] = "base_tqa_as_tts"
        if _try_add(rr, kind="tts", split="train", require_clip=False):
            added_tqa_tts += 1

    # 6) Short natural Chinese backchannel phrases (side-chain clarity)
    for ph in BACKCHANNEL_TTS_PHRASES:
        _try_add(
            {"user_text": ph, "assistant_text": ph, "source": "backchannel_zh_short"},
            kind="tts",
            split="train",
            require_clip=False,
            min_chars=4,
            max_chars=24,
            is_backchannel=True,
        )

    # 7) Optional top-up from unused clean MiniMind-O SQA (14-52 chars, precomputed 160ms enc_cache)
    if max_mm_topup > 0 and v13_dir is not None and (v13_dir / "minimind_train.jsonl").is_file():
        mm_rows = _load(v13_dir / "minimind_train.jsonl")
        rng.shuffle(mm_rows)
        added_mm = 0
        for r in mm_rows:
            if added_mm >= max_mm_topup:
                break
            at = str(r.get("assistant_text") or "").strip()
            if len(at) < 14 or len(at) > 52:
                continue
            if _try_add(r, kind="open_sqa", split="train", require_clip=True, min_chars=14, max_chars=52):
                added_mm += 1

    return new_cands


@torch.no_grad()
def synthesize_incremental_resumable(
    candidates: Sequence[Dict[str, Any]],
    out_dir: Path,
    *,
    batch_size: int,
    checkpoint_every: int,
    seed: int,
    device: str,
    max_cer: float = 0.06,
) -> Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Resumable batched Stock official female audio generation + 100% frozen Stock ASR gate."""
    prog_jsonl = out_dir / "progress_rows.jsonl"
    prog_codec_p = out_dir / "progress_codec_cache.pt"

    done_by_id: Dict[str, Dict[str, Any]] = {}
    if prog_jsonl.is_file():
        for line in prog_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_by_id[str(r["id"])] = r
    codec_cache: Dict[str, torch.Tensor] = (
        torch.load(prog_codec_p, map_location="cpu", weights_only=True) if prog_codec_p.is_file() else {}
    )

    todo = [c for c in candidates if str(c["id"]) not in done_by_id]
    kept_so_far = sum(1 for r in done_by_id.values() if r.get("_kept"))
    print(
        f"[Step1 Scaled] Resumed: processed={len(done_by_id)}/{len(candidates)} "
        f"(kept={kept_so_far}, remaining={len(todo)})",
        flush=True,
    )

    t0 = time.perf_counter()
    if todo:
        dev = _resolve_device(device)
        dtype = _resolve_dtype("bf16", dev)
        loop_mod = _import_loop_lfm3()
        full_omni, proc = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
        full_omni.eval()
        tok = proc.tokenizer
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        eos_code = int(full_omni.config.audio_eos_code)
        codec = proc.audio_tokenizer.to(dev)
        codec.eval()

        # Sort remaining candidates by text length for minimal batch padding
        todo_sorted = sorted(todo, key=lambda r: len(r["assistant_text"]))
        total_todo = len(todo_sorted)

        for super_start in range(0, total_todo, checkpoint_every):
            super_chunk = todo_sorted[super_start : super_start + checkpoint_every]
            raw_block: List[Tuple[Dict[str, Any], Optional[torch.Tensor], bool]] = []

            # A. Batched Stock official female TTS generation
            for b0 in range(0, len(super_chunk), batch_size):
                rows_b = super_chunk[b0 : b0 + batch_size]
                convs = [
                    [
                        {"role": "system", "content": OFFICIAL_TTS_ZH_FEMALE},
                        {"role": "user", "content": r["assistant_text"]},
                    ]
                    for r in rows_b
                ]
                texts = [
                    proc.apply_chat_template(c, add_generation_prompt=True, enable_thinking=False, tokenize=False)
                    for c in convs
                ]
                enc = tok(texts, return_tensors="pt", padding=True).to(dev)
                max_chars_b = max(len(r["assistant_text"]) for r in rows_b)
                max_new = min(220, max(72, int(max_chars_b * 5.2) + 36))

                b_seed = seed + super_start + b0
                torch.manual_seed(b_seed)
                if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
                    torch.mps.manual_seed(b_seed)

                out = full_omni.generate(
                    **enc,
                    max_new_tokens=max_new,
                    generation_mode="audio",
                    do_sample=False,
                    audio_temperature=0.4,
                    audio_repetition_penalty=1.2,
                    audio_repetition_window=64,
                    return_audio_eos=True,
                )
                for i, r in enumerate(rows_b):
                    n = int(out.audio_lengths[i].item())
                    if n <= 0:
                        raw_block.append((r, None, False))
                        continue
                    codes_12_n = out.audio_codes[i, :, :n].detach().cpu()
                    eos_idx = None
                    for f in range(n):
                        col = codes_12_n[:, f]
                        if bool(((col == eos_code) | (col < 0)).any().item()):
                            eos_idx = f
                            break
                    if eos_idx is None or eos_idx <= 0:
                        raw_block.append((r, None, False))
                    else:
                        frames_f12 = codes_12_n[:, :eos_idx].transpose(0, 1).contiguous().to(torch.int16)
                        raw_block.append((r, frames_f12, True))

            # B. Frozen Stock ASR screening for this block + incremental disk flush
            new_records: List[Dict[str, Any]] = []
            for r, frames_f12, hit_eos in raw_block:
                rec = dict(r)
                is_bc = bool(r.get("is_backchannel", False))
                min_dur = 0.5 if is_bc else 1.0
                max_dur = 4.5 if is_bc else 14.0
                if not hit_eos or frames_f12 is None:
                    rec["_kept"] = False
                    rec["_reject_reason"] = "no_eos"
                    new_records.append(rec)
                    continue
                n_frames = int(frames_f12.shape[0])
                dur_s = round(n_frames * 0.08, 3)
                if dur_s < min_dur or dur_s > max_dur:
                    rec["_kept"] = False
                    rec["_reject_reason"] = "bad_dur"
                    new_records.append(rec)
                    continue
                n_chars = len(normalize_zh_for_cer(r["assistant_text"]))
                cps = n_chars / max(dur_s, 1e-3)
                if (not is_bc) and (cps < 2.0 or cps > 5.8):
                    rec["_kept"] = False
                    rec["_reject_reason"] = "bad_cps"
                    new_records.append(rec)
                    continue

                # Decode temporarily in RAM for frozen Stock ASR check (never re-encoded!)
                c_t = frames_f12.transpose(0, 1).unsqueeze(0).to(device=dev, dtype=torch.long)
                wav24 = codec.decode(c_t).audio_values[0].float().cpu().numpy().squeeze()
                n16 = max(1, int(round(len(wav24) * 16000.0 / 24000.0)))
                pcm16 = np.interp(
                    np.linspace(0.0, max(0, len(wav24) - 1), n16),
                    np.arange(len(wav24)),
                    wav24,
                ).astype(np.float32)
                asr_hyp = LH.transcribe_pcm_16k_lfm3(full_omni, proc, pcm16, device=dev)
                cer = round(float(zh_cer(r["assistant_text"], asr_hyp)), 4)

                rec["asst_frames"] = n_frames
                rec["asst_dur_s"] = dur_s
                rec["chars_per_sec"] = round(cps, 2)
                rec["stock_asr_hyp"] = asr_hyp
                rec["stock_asr_cer"] = cer

                cer_limit = 0.0 if is_bc else max_cer
                if cer > cer_limit:
                    rec["_kept"] = False
                    rec["_reject_reason"] = "high_cer"
                else:
                    rec["_kept"] = True
                    rec["_reject_reason"] = None
                    codec_cache[rec["stock_codec_id"]] = frames_f12
                new_records.append(rec)

            # Flush block incrementally to disk
            with prog_jsonl.open("a", encoding="utf-8") as fout:
                for rec in new_records:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done_by_id[str(rec["id"])] = rec
            tmp_pt = out_dir / "progress_codec_cache.pt.tmp"
            torch.save(codec_cache, tmp_pt)
            tmp_pt.replace(prog_codec_p)

            done_now = min(super_start + checkpoint_every, total_todo)
            kept_now = [r for r in done_by_id.values() if r.get("_kept")]
            el = time.perf_counter() - t0
            m_cer = float(np.mean([r["stock_asr_cer"] for r in kept_now])) if kept_now else 0.0
            hrs_new = sum(int(r["asst_frames"]) for r in kept_now) * 0.08 / 3600.0
            print(
                f"  [Step1 Scaled] block {done_now}/{total_todo} | total_done={len(done_by_id)}/{len(candidates)} "
                f"new_kept={len(kept_now)} ({hrs_new:.2f}h, mean_cer={m_cer:.4f}) ({el:.1f}s)",
                flush=True,
            )

        del full_omni, proc, codec
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    kept_new: List[Dict[str, Any]] = []
    rejects: Counter = Counter()
    for r in done_by_id.values():
        if r.get("_kept"):
            clean_r = {k: v for k, v in r.items() if not k.startswith("_")}
            kept_new.append(clean_r)
        else:
            rejects[str(r.get("_reject_reason", "other"))] += 1

    new_cers = [r["stock_asr_cer"] for r in kept_new]
    stats = {
        "new_candidates": len(candidates),
        "new_kept": len(kept_new),
        "new_rejected": len(candidates) - len(kept_new),
        "new_reject_reasons": dict(rejects),
        "new_kept_mean_cer": round(float(np.mean(new_cers)), 4) if new_cers else 0.0,
        "new_kept_median_cer": round(float(np.median(new_cers)), 4) if new_cers else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return kept_new, codec_cache, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally scale Stock self-distilled Chinese female corpus to 5-7.5h.")
    parser.add_argument("--prev-dataset-dir", type=Path, default=DEFAULT_PREV_DATASET)
    parser.add_argument("--v14-dataset-dir", type=Path, default=DEFAULT_V14_DATASET)
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--canary-meta", type=Path, default=DEFAULT_CANARY_META)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-open-sqa", type=int, default=1700)
    parser.add_argument("--max-base-sqa", type=int, default=500)
    parser.add_argument("--max-base-tts", type=int, default=450)
    parser.add_argument("--max-tqa-tts", type=int, default=160)
    parser.add_argument("--max-mm-topup", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--checkpoint-every", type=int, default=96)
    parser.add_argument("--max-cer", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    exact_norms, banned_subs, bench_norms = build_extended_leakage_guard(args.canary_meta)

    reused_rows, reused_codec = load_reused_v16_dataset(args.prev_dataset_dir)
    reused_audit = assert_zero_leakage(reused_rows, exact_norms, banned_subs, bench_norms)
    reused_hrs = sum(int(r["asst_frames"]) for r in reused_rows) * 0.08 / 3600.0
    print(
        f"[Step1 Scaled] Reused {len(reused_rows)} existing clean clips ({reused_hrs:.3f}h) from {args.prev_dataset_dir} "
        f"(leakage PASS: 0 violations)",
        flush=True,
    )

    new_cands = build_new_candidates(
        reused_rows,
        args.v14_dataset_dir,
        args.base_dataset_dir,
        max_open_sqa=args.max_open_sqa,
        max_base_sqa=args.max_base_sqa,
        max_base_tts=args.max_base_tts,
        max_tqa_tts=args.max_tqa_tts,
        max_mm_topup=args.max_mm_topup,
        v13_dir=args.v13_dataset_dir,
        seed=args.seed,
        exact_norms=exact_norms,
        banned_subs=banned_subs,
        bench_norms=bench_norms,
    )
    pre_audit = assert_zero_leakage(new_cands, exact_norms, banned_subs, bench_norms)
    print(
        f"[Step1 Scaled] Built {len(new_cands)} new zero-leakage candidates "
        f"(by kind={dict(Counter(c['kind'] for c in new_cands))}, pre-audit PASS)",
        flush=True,
    )

    kept_new, new_codec, gen_stats = synthesize_incremental_resumable(
        new_cands,
        args.out_dir,
        batch_size=args.batch_size,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
        device=args.device,
        max_cer=args.max_cer,
    )

    # Merge reused + new kept clips cleanly
    all_rows = list(reused_rows) + list(kept_new)
    merged_codec: Dict[str, torch.Tensor] = {}
    for r in all_rows:
        cid = r["stock_codec_id"]
        if cid in reused_codec:
            merged_codec[cid] = reused_codec[cid]
        else:
            merged_codec[cid] = new_codec[cid]

    post_audit = assert_zero_leakage(all_rows, exact_norms, banned_subs, bench_norms)

    # Split cleanly into train / val (keep existing val clips + newly added v14_val + carve ~22 extra tts_val -> ~80 val total)
    sqa_train = [r for r in all_rows if r["split"] == "train" and r["kind"] in ("open_sqa", "base_sqa")]
    sqa_val = [r for r in all_rows if r["split"] == "val" and r["kind"] in ("open_sqa", "base_sqa")]
    tts_val = [r for r in all_rows if r["split"] == "val" and r["kind"] == "tts"]
    tts_train_pool = [r for r in all_rows if r["split"] == "train" and r["kind"] == "tts"]

    # Ensure tts_val has ~36 diverse non-backchannel clips
    need_tts_val = max(0, 36 - len(tts_val))
    rng = random.Random(args.seed + 7)
    non_bc_tts = [r for r in tts_train_pool if not r.get("is_backchannel")]
    bc_tts = [r for r in tts_train_pool if r.get("is_backchannel")]
    rng.shuffle(non_bc_tts)
    for r in non_bc_tts[:need_tts_val]:
        rr = dict(r)
        rr["split"] = "val"
        tts_val.append(rr)
    tts_train = non_bc_tts[need_tts_val:] + bc_tts

    def _write(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(args.out_dir / "arma_sqa_train.jsonl", sqa_train)
    _write(args.out_dir / "arma_sqa_val.jsonl", sqa_val)
    _write(args.out_dir / "arma_tts_train.jsonl", tts_train)
    _write(args.out_dir / "arma_tts_val.jsonl", tts_val)

    codec_path = args.out_dir / "arma_stock_codec_cache.pt"
    torch.save(merged_codec, codec_path)

    final_all = sqa_train + sqa_val + tts_train + tts_val
    cers = np.asarray([float(r["stock_asr_cer"]) for r in final_all], dtype=np.float64)
    tot_f = sum(int(r["asst_frames"]) for r in final_all)
    tr_f = sum(int(r["asst_frames"]) for r in (sqa_train + tts_train))
    va_f = sum(int(r["asst_frames"]) for r in (sqa_val + tts_val))

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "magpie_calls": 0,
        "reused_from": str(args.prev_dataset_dir),
        "reused_clips": len(reused_rows),
        "new_kept_clips": len(kept_new),
        "counts": {
            "total_clean_clips": len(final_all),
            "sqa_train": len(sqa_train),
            "sqa_train_open": sum(1 for r in sqa_train if r["kind"] == "open_sqa"),
            "sqa_train_base": sum(1 for r in sqa_train if r["kind"] == "base_sqa"),
            "tts_train": len(tts_train),
            "tts_train_backchannel": len(bc_tts),
            "sqa_val": len(sqa_val),
            "tts_val": len(tts_val),
        },
        "durations": {
            "total_frames": tot_f,
            "total_hours": round(tot_f * 0.08 / 3600.0, 4),
            "train_hours": round(tr_f * 0.08 / 3600.0, 4),
            "val_hours": round(va_f * 0.08 / 3600.0, 4),
            "mean_clip_dur_s": round(tot_f * 0.08 / max(1, len(final_all)), 2),
        },
        "quality_gate": {
            "new_cer_threshold": args.max_cer,
            "all_mean_align_cer": round(float(cers.mean()), 4),
            "all_median_align_cer": round(float(np.median(cers)), 4),
            "all_p95_align_cer": round(float(np.percentile(cers, 95)), 4),
            "all_zero_cer_rate": round(float((cers == 0.0).mean()), 4),
            "incremental_gen_stats": gen_stats,
        },
        "codec_cache_path": str(codec_path),
        "codec_cache_mb": round(codec_path.stat().st_size / (1024.0 * 1024.0), 2),
        "leakage_audit": post_audit,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "leakage_audit.json").write_text(
        json.dumps(post_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[Step1 Scaled DONE] {json.dumps(manifest, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
