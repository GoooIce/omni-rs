#!/usr/bin/env python3
"""Build zero-leakage Stage-1b interleaved Chinese speech dataset (minimal probe).

Strictly zero leakage & maximal reuse of existing clean disk assets:
  - ZERO `v6` / `synth_real_v6` data.
  - ZERO overlap with OOD `E01-E10` scripts, topics, or test voices (`Wise_Woman`, `Friendly_Person`),
    and ZERO overlap with real human evaluation slices (`H01-H03`) or val voices.
  - Reuses ALL 476 precomputed 160 ms `AudioEncoderStream` user features directly from
    `artifacts/lfm3_duplex/p0_zh_qa_and_defrag_v11/dataset/stream_enc_cache.pt` (read-only).
  - Reuses ALL 273 train + 16 val `Calm_Woman` 12-codebook LiquidCodec assistant audio frames
    directly from `artifacts/lfm3_duplex/minimax_v10_scale/{train_v10_pure.jsonl,val.jsonl}` (read-only).
  - Synthesizes ONLY the 140 `supp_*` general-domain Chinese assistant replies via local Magpie
    (`model="devnas/minimax-design/speech-2.8-hd"`, `voice="Calm_Woman"`, sha256 cached, conc=3)
    and encodes them to 12.5 Hz 12-codebook LiquidCodec frames.

Multi-task anti-forgetting mix (~743 train items):
  - `speech_qa_interleaved` (~55.6%, 413 items): 160 ms continuous user speech ->
      `<think>{user_text}</think><|mixed_start|>[6 text][12 audio]...<|text_end|>[tail audio][eos]<|im_end|>`
  - `zh_tts_interleaved` (~18.8%, 140 items): Chinese text ->
      `<think></think><|mixed_start|>[6 text][12 audio]...<|text_end|>[tail audio][eos]<|im_end|>`
  - `text_qa` (~15.5%, 115 items): general Chinese pure-text QA replay (protects 7/7 gatekeeper)
  - `speech_asr` (~10.1%, 75 items): 160 ms continuous Chinese ASR anchor (protects E09 & OOD ASR)
"""

from __future__ import annotations
import os

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from build_stage1_zh_qa_dataset import (
    ASR_SYSTEM_PROMPT,
    BANNED_OOD_VOICES,
    BANNED_VAL_VOICES,
    MAGPIE_ENDPOINT,
    MAGPIE_MODEL,
    QA_SYSTEM_PROMPT,
    _normalize_text,
    fetch_magpie_tts_cached,
    run_leakage_audit,
)
import local_hooks as LH

MODEL_DIR = Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
V10_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v10_scale"
STAGE1_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "p0_zh_qa_and_defrag_v11" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_depthdecoder_probe_v11" / "dataset"

ASST_VOICE = "Calm_Woman"
OFFICIAL_INTERLEAVED_SYS = "Respond with interleaved text and audio."
TTS_INTERLEAVED_ZH_SYS = "请用自然清晰的中文逐字朗读以下内容。"
TTS_INTERLEAVED_EN_SYS = "Perform TTS in Chinese using a female voice."
AUDIO_OUT_SR = 24000
NUM_CODEBOOKS = 12
AUDIO_EOS_CODE = 2016


def mp3_to_wav24k(mp3_path: Path, wav_path: Path) -> Path:
    if wav_path.is_file() and wav_path.stat().st_size > 512:
        return wav_path
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(mp3_path),
        "-ac",
        "1",
        "-ar",
        str(AUDIO_OUT_SR),
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0 or not wav_path.is_file():
        raise RuntimeError(f"ffmpeg 24k failed on {mp3_path}: {proc.stderr.strip()}")
    return wav_path


def extract_v10_assistant_frames_index(jsonl_path: Path) -> Dict[Tuple[str, str], List[List[int]]]:
    """Index contiguous assistant spoken spans in `minimax_v10_scale` by `(episode_id, norm_text)`."""
    index: Dict[Tuple[str, str], List[List[int]]] = {}
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        ep_id = str(r["episode_id"])
        cur_texts: List[str] = []
        cur_frames: List[List[int]] = []

        def _flush() -> None:
            if not cur_frames:
                return
            txt = "".join(cur_texts).strip()
            nt = _normalize_text(txt)
            if nt:
                # Validate codes strictly in [0, 2016)
                clean: List[List[int]] = []
                for fr in cur_frames:
                    assert len(fr) == NUM_CODEBOOKS, f"Bad codebook count {len(fr)} in {ep_id}"
                    clean.append([max(0, min(int(c), AUDIO_EOS_CODE - 1)) for c in fr])
                index[(ep_id, nt)] = clean

        for ch in r["chunks"]:
            out_a = ch["output"]["audio"]
            if out_a["kind"] != "silent":
                cur_texts.append(str(ch["output"].get("spoken_text", "") or ""))
                for fr in out_a.get("frames", []):
                    cur_frames.append(list(fr["codes"]))
            else:
                _flush()
                cur_texts = []
                cur_frames = []
        _flush()
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage-1b zero-leakage interleaved Chinese dataset.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tts_cache_asst = out_dir / "tts_cache_asst"
    wavs_asst_supp = out_dir / "wavs_asst_supp_24k"

    # 1. Load Stage-1 clean rows & verify stream_enc_cache.pt exists
    s1_train = [
        json.loads(l) for l in (STAGE1_DATASET_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    s1_val = [
        json.loads(l) for l in (STAGE1_DATASET_DIR / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    enc_cache_path = STAGE1_DATASET_DIR / "stream_enc_cache.pt"
    assert enc_cache_path.is_file(), f"Missing Stage-1 stream_enc_cache.pt at {enc_cache_path}"
    enc_cache = torch.load(enc_cache_path, map_location="cpu", weights_only=True)

    # 2. Extract existing Calm_Woman LiquidCodec 12-codebook frames from minimax_v10_scale
    print("[Step 1] Indexing existing Calm_Woman 12-codebook LiquidCodec frames from minimax_v10_scale...", flush=True)
    v10_train_idx = extract_v10_assistant_frames_index(V10_DIR / "train_v10_pure.jsonl")
    v10_val_idx = extract_v10_assistant_frames_index(V10_DIR / "val.jsonl")
    print(f"  Indexed spans: train={len(v10_train_idx)}, val={len(v10_val_idx)}", flush=True)

    codec_cache_path = out_dir / "asst_codec_cache.pt"
    codec_cache: Dict[str, torch.Tensor] = {}
    if codec_cache_path.is_file():
        codec_cache = torch.load(codec_cache_path, map_location="cpu", weights_only=True)

    s1_speech_qa_train = [r for r in s1_train if r["task"] == "speech_qa"]
    s1_speech_qa_val = [r for r in s1_val if r["task"] == "speech_qa"]
    s1_text_qa_train = [r for r in s1_train if r["task"] == "text_qa"]
    s1_asr_train = [r for r in s1_train if r["task"] == "speech_asr"]
    s1_asr_val = [r for r in s1_val if r["task"] == "speech_asr"]

    # Match v10 train + val items to existing LiquidCodec frames
    v10_matched_train = 0
    v10_matched_val = 0
    supp_todo: List[Dict[str, Any]] = []

    for r in s1_speech_qa_train:
        cid = str(r["clip_id"])
        assert cid in enc_cache, f"Missing stream enc feature for {cid}"
        if str(r["source"]).startswith("v10_"):
            ep_id = str(r["episode_id"])
            nt = _normalize_text(str(r["assistant_text"]))
            assert (ep_id, nt) in v10_train_idx, f"Could not match v10 train assistant frames for {ep_id} ({r['assistant_text'][:20]})"
            frames = v10_train_idx[(ep_id, nt)]
            codec_cache[cid] = torch.tensor(frames, dtype=torch.int16)
            v10_matched_train += 1
        else:
            supp_todo.append(r)

    for r in s1_speech_qa_val:
        cid = str(r["clip_id"])
        assert cid in enc_cache, f"Missing stream enc feature for val {cid}"
        ep_id = str(r["episode_id"])
        nt = _normalize_text(str(r["assistant_text"]))
        assert (ep_id, nt) in v10_val_idx, f"Could not match v10 val assistant frames for {ep_id}"
        frames = v10_val_idx[(ep_id, nt)]
        codec_cache[cid] = torch.tensor(frames, dtype=torch.int16)
        v10_matched_val += 1

    print(
        f"  Matched v10 existing Calm_Woman LiquidCodec frames: train={v10_matched_train}, val={v10_matched_val} | "
        f"supp assistant clips to synthesize/encode={len(supp_todo)}",
        flush=True,
    )

    # 3. Synthesize ONLY the 140 supp_* assistant replies with Calm_Woman via Magpie (conc=3, sha256 cached)
    t_tts = time.perf_counter()
    tts_fetched = 0
    tts_cached = 0
    supp_wavs: Dict[str, Path] = {}

    def _synth_asst(r: Dict[str, Any]) -> Tuple[str, Path, bool]:
        cid = str(r["clip_id"])
        mp3_p, was_cached = fetch_magpie_tts_cached(
            str(r["assistant_text"]), ASST_VOICE, tts_cache_asst
        )
        wav_p = wavs_asst_supp / f"{cid}_asst24k.wav"
        mp3_to_wav24k(mp3_p, wav_p)
        return cid, wav_p, was_cached

    print(
        f"[Step 2] Synthesizing {len(supp_todo)} supp Calm_Woman assistant replies "
        f"(model={MAGPIE_MODEL}, voice={ASST_VOICE}, conc={args.concurrency})...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = [ex.submit(_synth_asst, r) for r in supp_todo]
        done_cnt = 0
        for fut in as_completed(futs):
            cid, wav_p, was_cached = fut.result()
            supp_wavs[cid] = wav_p
            if was_cached:
                tts_cached += 1
            else:
                tts_fetched += 1
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(supp_todo):
                print(
                    f"  [TTS Asst] {done_cnt}/{len(supp_todo)} done (fetched={tts_fetched}, "
                    f"cached={tts_cached}, elapsed={time.perf_counter() - t_tts:.1f}s)",
                    flush=True,
                )
    tts_elapsed = round(time.perf_counter() - t_tts, 2)

    # 4. Encode the 140 supp assistant 24kHz WAVs with LiquidCodec (12 codebooks, 12.5 Hz)
    t_cod = time.perf_counter()
    need_encode = [cid for cid in sorted(supp_wavs.keys()) if cid not in codec_cache]
    print(f"[Step 3] Encoding {len(need_encode)}/{len(supp_wavs)} supp assistant WAVs via LiquidCodec...", flush=True)
    for idx, cid in enumerate(need_encode, 1):
        frames = LH.encode_wav_to_liquid_codec(
            supp_wavs[cid], model_dir=MODEL_DIR, device=args.device, trim=True
        )
        codec_cache[cid] = torch.tensor(frames, dtype=torch.int16)
        if idx % 35 == 0 or idx == len(need_encode):
            print(f"  [LiquidCodec] {idx}/{len(need_encode)} encoded ({time.perf_counter() - t_cod:.1f}s)", flush=True)
    codec_elapsed = round(time.perf_counter() - t_cod, 2)

    # Save asst_codec_cache.pt atomically
    tmp_cod = codec_cache_path.with_suffix(".pt.tmp")
    torch.save(codec_cache, tmp_cod)
    tmp_cod.replace(codec_cache_path)

    # 5. Verify interleaved frame budget vs text tokens using actual LFM3-Omni tokenizer
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    short_audio_clips: List[Dict[str, Any]] = []
    total_train_asst_frames = 0
    total_val_asst_frames = 0

    for r in s1_speech_qa_train + s1_speech_qa_val:
        cid = str(r["clip_id"])
        n_frames = int(codec_cache[cid].shape[0])
        n_toks = len(tok.encode(str(r["assistant_text"]), add_special_tokens=False))
        # In LFM3-Omni interleaved mode (6 text + 12 audio), full 6-token blocks need 12 frames each
        n_full_blocks = n_toks // 6
        min_needed = n_full_blocks * 12 + 1
        if n_frames < min_needed:
            short_audio_clips.append({
                "clip_id": cid,
                "n_toks": n_toks,
                "n_frames": n_frames,
                "min_needed": min_needed,
                "text": str(r["assistant_text"]),
            })

    if short_audio_clips:
        print(f"  [Warn] {len(short_audio_clips)} clips have fewer frames than 12*(n_toks//6)+1; will inspect.", flush=True)
        for sc in short_audio_clips[:5]:
            print(f"    {sc}", flush=True)
    else:
        print("  [Check] 100% of clips satisfy native 6-text / 12-audio interleaved frame budget!", flush=True)

    # 6. Assemble multi-task Stage-1b dataset
    #    Target ratios:
    #      - speech_qa_interleaved: 413 (~55.6%)
    #      - zh_tts_interleaved:    140 (~18.8%)  [90 diverse supp + 50 diverse v10]
    #      - text_qa:               115 (~15.5%)  [sampled from 254 pure text QA]
    #      - speech_asr:             75 (~10.1%)  [45 supp + 30 v10]
    train_rows: List[Dict[str, Any]] = []

    def _pick_interleaved_sys(i: int) -> str:
        return OFFICIAL_INTERLEAVED_SYS if (i % 5 == 0) else QA_SYSTEM_PROMPT

    for idx, r in enumerate(s1_speech_qa_train):
        cid = str(r["clip_id"])
        n_fr = int(codec_cache[cid].shape[0])
        total_train_asst_frames += n_fr
        rec = dict(r)
        rec["id"] = f"s1b_sqa_{cid}"
        rec["task"] = "speech_qa_interleaved"
        rec["system_prompt"] = _pick_interleaved_sys(idx)
        rec["asst_codec_id"] = cid
        rec["asst_frames"] = n_fr
        rec["asst_dur_s"] = round(n_fr / 12.5, 2)
        train_rows.append(rec)

    # Build 140 zh_tts_interleaved anchors (90 supp across all 10 domains + 50 v10 diverse replies)
    supp_sorted = sorted([r for r in s1_speech_qa_train if not str(r["source"]).startswith("v10_")], key=lambda x: x["clip_id"])
    v10_sorted = sorted([r for r in s1_speech_qa_train if str(r["source"]).startswith("v10_")], key=lambda x: x["clip_id"])
    rng_tts = random.Random(args.seed + 101)
    supp_pick = list(supp_sorted)
    rng_tts.shuffle(supp_pick)
    v10_pick = list(v10_sorted)
    rng_tts.shuffle(v10_pick)
    tts_pool = supp_pick[:90] + v10_pick[:50]

    for idx, r in enumerate(tts_pool):
        cid = str(r["clip_id"])
        n_fr = int(codec_cache[cid].shape[0])
        sys_p = TTS_INTERLEAVED_EN_SYS if (idx % 4 == 0) else TTS_INTERLEAVED_ZH_SYS
        train_rows.append({
            "id": f"s1b_tts_{cid}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "wav_path": None,
            "voice": "",
            "source": f"tts_{r['source']}",
            "user_text": str(r["assistant_text"]),
            "assistant_text": str(r["assistant_text"]),
            "dur_s": 0.0,
            "system_prompt": sys_p,
            "asst_codec_id": cid,
            "asst_frames": n_fr,
            "asst_dur_s": round(n_fr / 12.5, 2),
        })

    # Pure-text QA replay (115 items from 254 general Chinese QA bank)
    text_pool = list(s1_text_qa_train)
    rng.shuffle(text_pool)
    for r in text_pool[:115]:
        rec = dict(r)
        rec["id"] = f"s1b_{r['id']}"
        rec["asst_codec_id"] = None
        rec["asst_frames"] = 0
        rec["asst_dur_s"] = 0.0
        train_rows.append(rec)

    # Continuous 160 ms Chinese ASR anchors (75 items: 45 supp + 30 v10)
    asr_supp = [r for r in s1_asr_train if "supp" in str(r["source"])]
    asr_v10 = [r for r in s1_asr_train if "supp" not in str(r["source"])]
    rng.shuffle(asr_supp)
    rng.shuffle(asr_v10)
    for r in asr_supp[:45] + asr_v10[:30]:
        rec = dict(r)
        rec["id"] = f"s1b_{r['id']}"
        rec["asst_codec_id"] = None
        rec["asst_frames"] = 0
        rec["asst_dur_s"] = 0.0
        train_rows.append(rec)

    # Val split (48 items: 16 speech_qa_interleaved + 16 zh_tts_interleaved + 16 speech_asr)
    val_rows: List[Dict[str, Any]] = []
    for r in s1_speech_qa_val:
        cid = str(r["clip_id"])
        n_fr = int(codec_cache[cid].shape[0])
        total_val_asst_frames += n_fr
        rec = dict(r)
        rec["id"] = f"val_s1b_sqa_{cid}"
        rec["task"] = "speech_qa_interleaved"
        rec["system_prompt"] = QA_SYSTEM_PROMPT
        rec["asst_codec_id"] = cid
        rec["asst_frames"] = n_fr
        rec["asst_dur_s"] = round(n_fr / 12.5, 2)
        val_rows.append(rec)

        # Corresponding held-out TTS val anchor
        val_rows.append({
            "id": f"val_s1b_tts_{cid}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "wav_path": None,
            "voice": "",
            "source": f"val_tts_{r['source']}",
            "user_text": str(r["assistant_text"]),
            "assistant_text": str(r["assistant_text"]),
            "dur_s": 0.0,
            "system_prompt": TTS_INTERLEAVED_ZH_SYS,
            "asst_codec_id": cid,
            "asst_frames": n_fr,
            "asst_dur_s": round(n_fr / 12.5, 2),
        })

    for r in s1_asr_val:
        rec = dict(r)
        rec["id"] = f"val_s1b_{r['id']}"
        rec["asst_codec_id"] = None
        rec["asst_frames"] = 0
        rec["asst_dur_s"] = 0.0
        val_rows.append(rec)

    # 7. Strict zero-leakage audit
    audit = run_leakage_audit(train_rows, val_rows)
    (out_dir / "leakage_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Step 4] Leakage audit: passed={audit['passed']} (violations={audit['violation_count']})", flush=True)
    if not audit["passed"]:
        for v in audit["violations"]:
            print(f"  VIOLATION: {v}", flush=True)
        raise RuntimeError("Stage-1b zero-leakage audit FAILED!")

    # Deterministic shuffle & save JSONL
    rng.shuffle(train_rows)
    (out_dir / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8"
    )
    (out_dir / "val.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows), encoding="utf-8"
    )

    by_task: Dict[str, int] = {}
    for r in train_rows:
        t = str(r["task"])
        by_task[t] = by_task.get(t, 0) + 1
    total_tr = len(train_rows)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "stream_enc_cache_reused_from": str(enc_cache_path),
        "asst_codec_cache": str(codec_cache_path),
        "num_codebooks": NUM_CODEBOOKS,
        "codebook_size": 2017,
        "audio_eos_code": AUDIO_EOS_CODE,
        "frame_rate_hz": 12.5,
        "train_total": total_tr,
        "train_by_task": by_task,
        "train_ratios": {k: round(v / float(total_tr), 4) for k, v in by_task.items()},
        "val_total": len(val_rows),
        "val_by_task": {
            "speech_qa_interleaved": len(s1_speech_qa_val),
            "zh_tts_interleaved": len(s1_speech_qa_val),
            "speech_asr": len(s1_asr_val),
        },
        "reused_v10_asst_clips_train": v10_matched_train,
        "reused_v10_asst_clips_val": v10_matched_val,
        "new_supp_asst_clips": len(supp_todo),
        "unique_asst_speech_clips_total": len(codec_cache),
        "train_unique_asst_speech_frames": total_train_asst_frames,
        "train_unique_asst_speech_sec": round(total_train_asst_frames / 12.5, 2),
        "train_unique_asst_speech_min": round(total_train_asst_frames / (12.5 * 60.0), 2),
        "val_unique_asst_speech_frames": total_val_asst_frames,
        "val_unique_asst_speech_sec": round(total_val_asst_frames / 12.5, 2),
        "short_audio_clips_count": len(short_audio_clips),
        "short_audio_clips": short_audio_clips,
        "tts": {
            "endpoint": MAGPIE_ENDPOINT,
            "model": MAGPIE_MODEL,
            "voice": ASST_VOICE,
            "fetched": tts_fetched,
            "cached": tts_cached,
            "elapsed_sec": tts_elapsed,
        },
        "liquid_codec_encode_elapsed_sec": codec_elapsed,
        "leakage_passed": audit["passed"],
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\n[Done] Stage-1b dataset manifest:", flush=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
