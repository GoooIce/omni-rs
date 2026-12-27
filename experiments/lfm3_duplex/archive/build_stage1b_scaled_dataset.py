#!/usr/bin/env python3
"""Build zero-leakage scaled Stage-1b V11-B3 dataset (~3h+ single-voice Calm_Woman + 21%+ ASR).

Strict zero-leakage & maximal reuse:
  - ZERO `v6` weights or `synth_real_v6` data.
  - ZERO overlap with `E01-E10` (scripts/topics/`Wise_Woman`/`Friendly_Person`), `H01-H03`
    (clips/recordings/speakers), `TTS01-TTS05` (fixed OOD Chinese TTS test sentences), or
    the 4 disjoint validation voices.
  - Reuses ALL existing clean assets read-only:
      * 476 precomputed 160 ms `AudioEncoderStream` features from Stage-1
      * 429 precomputed 12-codebook `Calm_Woman` LiquidCodec clips (413 train + 16 val) from Stage-1b probe
      * 254 pure-text QA bank + 190 ASR anchors from Stage-1
  - Adds:
      * +200 new diverse multi-voice Chinese Speech QA pairs (20 non-test user voices -> Calm_Woman)
      * +521 new high-phonetic-coverage Mandarin TTS anchor sentences (Calm_Woman, ~3h+ total speech)
      * +61 real disjoint human Mandarin ASR spans from `duplex-corpus/` (read-only, 14 disjoint speakers)
      * +71 extra pure-text Chinese QA pairs (total 325 = ~16.3%)
  - Rebalanced multi-task mix (~1,989 train / 48 locked val):
      * `speech_qa_interleaved`: 613 (~30.8%)
      * `zh_tts_interleaved`:    621 (~31.2%)
      * `speech_asr`:            430 (~21.6%, >= 20% to lock E09 & human ASR!)
      * `text_qa`:               325 (~16.3%, 15-20% to lock 7/7 pure-text QA & fluency!)
"""

from __future__ import annotations
import os

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1_zh_qa_dataset import (
    ASR_SYSTEM_PROMPT,
    AUDIO_IN_SAMPLE_RATE,
    BANNED_OOD_VOICES,
    BANNED_VAL_VOICES,
    FORBIDDEN_LEAKAGE_PHRASES,
    MAGPIE_ENDPOINT,
    MAGPIE_MODEL,
    QA_SYSTEM_PROMPT,
    TRAIN_VOICES_20,
    _normalize_text,
    extract_stream_enc_features,
    fetch_magpie_tts_cached,
    mp3_to_wav16k,
)
from build_stage1b_interleaved_dataset import (
    ASST_VOICE,
    AUDIO_EOS_CODE,
    NUM_CODEBOOKS,
    OFFICIAL_INTERLEAVED_SYS,
    TTS_INTERLEAVED_EN_SYS,
    TTS_INTERLEAVED_ZH_SYS,
    mp3_to_wav24k,
)
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES
import local_hooks as LH
from stage1b_scaled_corpus_bank import (
    EXTRA_TEXT_QA_71,
    HIGH_COVERAGE_TTS_520,
    NEW_SPEECH_QA_200,
)
from synth_zh_duplex import read_wav_mono_f32, write_wav_pcm16

MODEL_DIR = Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
CORPUS_DIR = REPO_ROOT / "duplex-corpus"
OOD_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
S1_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "p0_zh_qa_and_defrag_v11" / "dataset"
S1B_PROBE_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_depthdecoder_probe_v11" / "dataset"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"

# Strictly banned H01-H03 clip IDs & speakers (read-only exclusion)
BANNED_HUMAN_CLIPS = frozenset({"clip_213a5dd91f", "clip_4885658516", "clip_572730b1dc"})
BANNED_HUMAN_SPEAKERS = frozenset({
    "mh_G0019",
    "mh_G0020",
    "sc_AA6CsJ56QR",
    "sc_NIiGsmBnbz",
    "sc_1765595784_NIiGsmBnbz_seg2_ch0",
    "sc_1765595784_NIiGsmBnbz_seg2_ch1",
    "sc_1767213594_AA6CsJ56QR_seg1_ch0",
    "sc_1767213594_AA6CsJ56QR_seg1_ch1",
})

# Additional forbidden phrases from TTS01-TTS05 fixed OOD TTS isolation test
FORBIDDEN_TTS_PHRASES: Tuple[str, ...] = (
    "会议室开会",
    "项目进度整理好",
    "外面风有点大",
    "多穿一件外套",
    "牛肉面汤底很鲜",
    "图书馆借两本历史书",
    "放门口鞋柜上面",
)


def extract_disjoint_human_asr_spans(out_wav_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read-only extraction of clean human Mandarin ASR spans strictly disjoint from H01-H03 & E01-E10."""
    from duplex_studio.audio import extract_clip_tracks
    from duplex_studio.schema import StudioProject

    out_wav_dir.mkdir(parents=True, exist_ok=True)
    project = StudioProject(CORPUS_DIR)
    recs = {r.id: r for r in project.list_recordings()}

    # Collect recording IDs of banned human clips so the entire recording is excluded
    banned_recs = set()
    for clip in project.list_clips():
        if clip.id in BANNED_HUMAN_CLIPS:
            banned_recs.add(clip.recording_id)

    items: List[Dict[str, Any]] = []
    used_speakers = set()
    used_recordings = set()

    for clip in sorted(project.list_clips(), key=lambda c: c.id):
        rid = clip.recording_id
        if rid.startswith("rec_mm") or rid in banned_recs or clip.id in BANNED_HUMAN_CLIPS:
            continue
        rec = recs.get(rid)
        if rec is None:
            continue
        u_spk = str(rec.user_speaker_id or "")
        a_spk = str(rec.assistant_speaker_id or "")
        if u_spk in BANNED_HUMAN_SPEAKERS or a_spk in BANNED_HUMAN_SPEAKERS:
            continue
        if rec.locked_split == "test" or clip.locked_split == "test":
            continue
        if not (CORPUS_DIR / rec.primary_rel_path).is_file():
            continue

        # Collect qualifying user_speech spans
        qualifying = []
        for idx_sp, sp in enumerate(clip.track_spans):
            if sp.track == "user" and sp.kind == "user_speech":
                txt = str(sp.text or "").strip()
                dur_ms = int(sp.end_ms) - int(sp.start_ms)
                if len(txt) >= 5 and 800 <= dur_ms <= 12000:
                    qualifying.append((idx_sp, sp, txt))
        if not qualifying:
            continue

        u_16k, _ = extract_clip_tracks(project, clip)
        u_arr = np.asarray(u_16k, dtype=np.float32)

        for idx_sp, sp, txt in qualifying:
            s0 = max(0, int(round((int(sp.start_ms) - 160) * AUDIO_IN_SAMPLE_RATE / 1000.0)))
            s1 = min(len(u_arr), int(round((int(sp.end_ms) + 160) * AUDIO_IN_SAMPLE_RATE / 1000.0)))
            seg = u_arr[s0:s1]
            if len(seg) < int(0.5 * AUDIO_IN_SAMPLE_RATE):
                continue
            cid = f"hum_asr_{clip.id}_sp{idx_sp}"
            wav_p = out_wav_dir / f"{cid}.wav"
            if not wav_p.is_file():
                write_wav_pcm16(wav_p, seg.tolist(), AUDIO_IN_SAMPLE_RATE)
            used_speakers.add(u_spk)
            used_recordings.add(rid)
            items.append({
                "id": f"s1b3_{cid}",
                "task": "speech_asr",
                "clip_id": cid,
                "wav_path": str(wav_p),
                "voice": f"human_{u_spk}",
                "source": "human_duplex_corpus_asr",
                "user_text": txt,
                "assistant_text": txt,
                "dur_s": round(len(seg) / float(AUDIO_IN_SAMPLE_RATE), 2),
                "system_prompt": ASR_SYSTEM_PROMPT,
                "asst_codec_id": None,
                "asst_frames": 0,
                "asst_dur_s": 0.0,
            })

    meta = {
        "count": len(items),
        "speakers_count": len(used_speakers),
        "recordings_count": len(used_recordings),
        "speakers": sorted(used_speakers),
        "excluded_banned_recordings": sorted(banned_recs),
    }
    return items, meta


def run_strict_scaled_leakage_audit(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Strict zero-leakage audit against E01-E10, H01-H03, TTS01-TTS05, val voices, and v6."""
    ood_eps = [json.loads(l) for l in (OOD_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ood_norm_texts = set()
    for ep in ood_eps:
        for u in ep.get("annotations", {}).get("user_transcripts", []):
            nt = _normalize_text(str(u.get("text", "")))
            if nt:
                ood_norm_texts.add(nt)

    tts_ood_norm = {_normalize_text(sent) for _, sent in FIXED_TTS_OOD_SENTENCES}
    all_forbidden_phrases = FORBIDDEN_LEAKAGE_PHRASES + FORBIDDEN_TTS_PHRASES

    violations: List[str] = []
    train_voices = set()
    val_voices = set()

    for r in train_rows:
        v = str(r.get("voice", ""))
        if v:
            train_voices.add(v)
            if v in BANNED_OOD_VOICES:
                violations.append(f"Train uses banned OOD voice {v}: {r['id']}")
            if v in BANNED_VAL_VOICES:
                violations.append(f"Train uses banned val voice {v}: {r['id']}")
            for bs in BANNED_HUMAN_SPEAKERS:
                if bs in v:
                    violations.append(f"Train uses banned H01-H03 speaker {bs}: {r['id']}")
        if "v6" in str(r.get("source", "")).lower() or "v6" in str(r.get("wav_path", "")).lower():
            violations.append(f"v6 contamination in train: {r['id']}")
        for bc in BANNED_HUMAN_CLIPS:
            if bc in str(r.get("clip_id", "") or "") or bc in str(r.get("id", "")):
                violations.append(f"Banned H01-H03 clip {bc} in train: {r['id']}")

        ut = str(r.get("user_text", ""))
        at = str(r.get("assistant_text", ""))
        for txt_field in (ut, at):
            nt = _normalize_text(txt_field)
            if nt in ood_norm_texts:
                violations.append(f"Exact OOD E01-E10 text match in train: {r['id']}")
            if nt in tts_ood_norm:
                violations.append(f"Exact OOD TTS01-TTS05 match in train: {r['id']}")
            for phrase in all_forbidden_phrases:
                if phrase in txt_field:
                    violations.append(f"Forbidden phrase {phrase!r} in train {r['id']}: {txt_field[:40]}")

    for r in val_rows:
        v = str(r.get("voice", ""))
        if v:
            val_voices.add(v)
            if v in BANNED_OOD_VOICES:
                violations.append(f"Val uses banned OOD voice {v}: {r['id']}")

    voice_overlap = sorted(train_voices & val_voices)
    if voice_overlap:
        violations.append(f"Train/Val voice overlap: {voice_overlap}")

    return {
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
        "train_voices_count": len(train_voices),
        "val_voices_count": len(val_voices),
        "banned_ood_voices_checked": sorted(BANNED_OOD_VOICES),
        "banned_human_clips_checked": sorted(BANNED_HUMAN_CLIPS),
        "tts_ood_sentences_checked": len(FIXED_TTS_OOD_SENTENCES),
        "v6_items_count": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage-1b scaled zero-leakage V11-B3 dataset.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tts_cache_dir = out_dir / "tts_cache_v3"
    wavs_new_user = out_dir / "wavs_qa_v3_user_16k"
    wavs_new_asst = out_dir / "wavs_qa_v3_asst_24k"
    wavs_new_tts = out_dir / "wavs_tts_v3_asst_24k"
    wavs_human_asr = out_dir / "wavs_human_asr_16k"

    # 1. Load existing clean caches & JSONLs (read-only!)
    print("[Step 1] Loading existing clean Stage-1 / Stage-1b caches (read-only)...", flush=True)
    s1_train = [
        json.loads(l) for l in (S1_DATASET_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    s1b_train = [
        json.loads(l) for l in (S1B_PROBE_DATASET_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    s1b_val = [
        json.loads(l) for l in (S1B_PROBE_DATASET_DIR / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    base_enc_cache: Dict[str, torch.Tensor] = torch.load(
        S1_DATASET_DIR / "stream_enc_cache.pt", map_location="cpu", weights_only=True
    )
    base_codec_cache: Dict[str, torch.Tensor] = torch.load(
        S1B_PROBE_DATASET_DIR / "asst_codec_cache.pt", map_location="cpu", weights_only=True
    )

    existing_sqa_train = [r for r in s1b_train if r["task"] == "speech_qa_interleaved"]
    existing_text_qa = [r for r in s1_train if r["task"] == "text_qa"]
    existing_asr = [r for r in s1_train if r["task"] == "speech_asr"]
    print(
        f"  Reused read-only: sqa={len(existing_sqa_train)}, text_qa={len(existing_text_qa)}, "
        f"asr={len(existing_asr)}, val={len(s1b_val)}, enc_cache={len(base_enc_cache)}, codec_cache={len(base_codec_cache)}",
        flush=True,
    )

    # 2. Extract 61 clean disjoint real human ASR spans from duplex-corpus/ (read-only!)
    print("[Step 2] Extracting disjoint real human ASR spans from duplex-corpus (read-only)...", flush=True)
    human_asr_rows, human_asr_meta = extract_disjoint_human_asr_spans(wavs_human_asr)
    print(
        f"  Extracted {human_asr_meta['count']} human ASR spans across {human_asr_meta['speakers_count']} disjoint speakers",
        flush=True,
    )

    # 3. Synthesize NEW clips via Magpie (concurrency=4, sha256 cached):
    #    - 200 new user QA questions (20 non-test voices, 16 kHz)
    #    - 200 new assistant QA replies (Calm_Woman, 24 kHz)
    #    - 521 new high-phonetic-coverage TTS anchors (Calm_Woman, 24 kHz)
    synth_jobs: List[Dict[str, Any]] = []
    for idx, (domain, q_txt, a_txt) in enumerate(NEW_SPEECH_QA_200):
        voice = TRAIN_VOICES_20[idx % len(TRAIN_VOICES_20)]
        cid = f"qav3_{idx:03d}_{domain}"
        synth_jobs.append({
            "kind": "user_qa",
            "clip_id": cid,
            "voice": voice,
            "text": q_txt.strip(),
            "wav_path": wavs_new_user / f"{cid}_u16k.wav",
            "sr": 16000,
        })
        synth_jobs.append({
            "kind": "asst_qa",
            "clip_id": cid,
            "voice": ASST_VOICE,
            "text": a_txt.strip(),
            "wav_path": wavs_new_asst / f"{cid}_a24k.wav",
            "sr": 24000,
        })

    for idx, sent in enumerate(HIGH_COVERAGE_TTS_520):
        cid = f"ttsv3_{idx:03d}"
        synth_jobs.append({
            "kind": "asst_tts",
            "clip_id": cid,
            "voice": ASST_VOICE,
            "text": sent.strip(),
            "wav_path": wavs_new_tts / f"{cid}_a24k.wav",
            "sr": 24000,
        })

    print(
        f"[Step 3] Synthesizing {len(synth_jobs)} clips via Magpie "
        f"(model={MAGPIE_MODEL}, conc={args.concurrency}, sha256 cached)...",
        flush=True,
    )
    t_tts = time.perf_counter()
    fetched_cnt = 0
    cached_cnt = 0

    def _run_job(job: Dict[str, Any]) -> Tuple[str, str, bool]:
        mp3_p, was_cached = fetch_magpie_tts_cached(
            job["text"], job["voice"], tts_cache_dir, endpoint=MAGPIE_ENDPOINT, model=MAGPIE_MODEL
        )
        if job["sr"] == 16000:
            mp3_to_wav16k(mp3_p, job["wav_path"])
        else:
            mp3_to_wav24k(mp3_p, job["wav_path"])
        return job["kind"], job["clip_id"], was_cached

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = [ex.submit(_run_job, j) for j in synth_jobs]
        done = 0
        for fut in as_completed(futs):
            _, _, was_cached = fut.result()
            if was_cached:
                cached_cnt += 1
            else:
                fetched_cnt += 1
            done += 1
            if done % 100 == 0 or done == len(synth_jobs):
                print(
                    f"  [Magpie] {done}/{len(synth_jobs)} done (fetched={fetched_cnt}, cached={cached_cnt}, "
                    f"elapsed={time.perf_counter() - t_tts:.1f}s)",
                    flush=True,
                )
    tts_elapsed = round(time.perf_counter() - t_tts, 2)

    # 4. Encode NEW Calm_Woman 24 kHz WAVs with LiquidCodec (12 codebooks, 12.5 Hz)
    codec_cache_path = out_dir / "asst_codec_cache.pt"
    codec_cache: Dict[str, torch.Tensor] = dict(base_codec_cache)
    if codec_cache_path.is_file():
        codec_cache.update(torch.load(codec_cache_path, map_location="cpu", weights_only=True))

    new_asst_wavs: Dict[str, Path] = {}
    for j in synth_jobs:
        if j["kind"] in ("asst_qa", "asst_tts"):
            new_asst_wavs[j["clip_id"]] = j["wav_path"]

    need_codec = [cid for cid in sorted(new_asst_wavs.keys()) if cid not in codec_cache]
    print(f"[Step 4] Encoding {len(need_codec)}/{len(new_asst_wavs)} new Calm_Woman WAVs via LiquidCodec...", flush=True)
    t_cod = time.perf_counter()
    for idx, cid in enumerate(need_codec, 1):
        frames = LH.encode_wav_to_liquid_codec(
            new_asst_wavs[cid], model_dir=MODEL_DIR, device=args.device, trim=True
        )
        codec_cache[cid] = torch.tensor(frames, dtype=torch.int16)
        if idx % 150 == 0 or idx == len(need_codec):
            print(f"  [LiquidCodec] {idx}/{len(need_codec)} encoded ({time.perf_counter() - t_cod:.1f}s)", flush=True)
    codec_elapsed = round(time.perf_counter() - t_cod, 2)
    tmp_cod = codec_cache_path.with_suffix(".pt.tmp")
    torch.save(codec_cache, tmp_cod)
    tmp_cod.replace(codec_cache_path)

    # 5. Extract 160 ms AudioEncoderStream features ONLY for newly added user clips (200 QA + 61 human ASR)
    enc_cache_path = out_dir / "stream_enc_cache.pt"
    if not enc_cache_path.is_file():
        # Seed with existing 476 clean Stage-1 features so extract_stream_enc_features only runs delta!
        tmp_enc = enc_cache_path.with_suffix(".pt.tmp")
        torch.save(base_enc_cache, tmp_enc)
        tmp_enc.replace(enc_cache_path)

    new_user_clips: Dict[str, Path] = {}
    for j in synth_jobs:
        if j["kind"] == "user_qa":
            new_user_clips[j["clip_id"]] = j["wav_path"]
    for h in human_asr_rows:
        new_user_clips[str(h["clip_id"])] = Path(str(h["wav_path"]))

    print(f"[Step 5] Extracting 160 ms AudioEncoderStream features for {len(new_user_clips)} new audio clips...", flush=True)
    enc_stats = extract_stream_enc_features(new_user_clips, enc_cache_path, device_str=args.device)

    # 6. Verify 6-text / 12-audio interleaved frame budget across ALL unique Calm_Woman clips
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    short_clips = 0

    def _check_budget(cid: str, txt: str) -> None:
        nonlocal short_clips
        nf = int(codec_cache[cid].shape[0])
        nt = len(tok.encode(txt, add_special_tokens=False))
        if nf < (nt // 6) * 12 + 1:
            short_clips += 1

    # 7. Assemble rebalanced multi-task train split & locked 48-item val split
    train_rows: List[Dict[str, Any]] = []
    unique_train_asst_ids: set[str] = set()

    def _pick_sqa_sys(i: int) -> str:
        return OFFICIAL_INTERLEAVED_SYS if (i % 5 == 0) else QA_SYSTEM_PROMPT

    def _pick_tts_sys(i: int) -> str:
        return TTS_INTERLEAVED_EN_SYS if (i % 4 == 0) else TTS_INTERLEAVED_ZH_SYS

    # 7a. Speech QA interleaved: 413 existing + 200 new = 613 (~30.8%)
    sqa_idx = 0
    for r in existing_sqa_train:
        rec = dict(r)
        rec["id"] = f"s1b3_sqa_{r['clip_id']}"
        rec["system_prompt"] = _pick_sqa_sys(sqa_idx)
        sqa_idx += 1
        unique_train_asst_ids.add(str(rec["asst_codec_id"]))
        _check_budget(str(rec["asst_codec_id"]), str(rec["assistant_text"]))
        train_rows.append(rec)

    new_qa_user_records: List[Dict[str, Any]] = []
    for idx, (domain, q_txt, a_txt) in enumerate(NEW_SPEECH_QA_200):
        voice = TRAIN_VOICES_20[idx % len(TRAIN_VOICES_20)]
        cid = f"qav3_{idx:03d}_{domain}"
        wav_u = wavs_new_user / f"{cid}_u16k.wav"
        pcm_u, sr_u = read_wav_mono_f32(wav_u)
        dur_u = round(len(pcm_u) / float(sr_u), 2)
        n_fr = int(codec_cache[cid].shape[0])
        unique_train_asst_ids.add(cid)
        _check_budget(cid, a_txt.strip())

        rec_qa = {
            "id": f"s1b3_sqa_{cid}",
            "task": "speech_qa_interleaved",
            "clip_id": cid,
            "wav_path": str(wav_u),
            "voice": voice,
            "source": f"qav3_{domain}",
            "user_text": q_txt.strip(),
            "assistant_text": a_txt.strip(),
            "dur_s": dur_u,
            "system_prompt": _pick_sqa_sys(sqa_idx),
            "asst_codec_id": cid,
            "asst_frames": n_fr,
            "asst_dur_s": round(n_fr / 12.5, 2),
        }
        sqa_idx += 1
        train_rows.append(rec_qa)
        new_qa_user_records.append(rec_qa)

    # 7b. High-coverage zh_tts_interleaved: 521 new + 100 diverse existing = 621 (~31.2%)
    tts_idx = 0
    for idx, sent in enumerate(HIGH_COVERAGE_TTS_520):
        cid = f"ttsv3_{idx:03d}"
        n_fr = int(codec_cache[cid].shape[0])
        unique_train_asst_ids.add(cid)
        _check_budget(cid, sent.strip())
        train_rows.append({
            "id": f"s1b3_tts_{cid}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "wav_path": None,
            "voice": "",
            "source": "tts_v3_high_coverage",
            "user_text": sent.strip(),
            "assistant_text": sent.strip(),
            "dur_s": 0.0,
            "system_prompt": _pick_tts_sys(tts_idx),
            "asst_codec_id": cid,
            "asst_frames": n_fr,
            "asst_dur_s": round(n_fr / 12.5, 2),
        })
        tts_idx += 1

    # Add 100 diverse existing replies as TTS anchors (60 supp + 40 v10)
    rng_t = random.Random(args.seed + 19)
    supp_ex = [r for r in existing_sqa_train if not str(r["source"]).startswith("v10_")]
    v10_ex = [r for r in existing_sqa_train if str(r["source"]).startswith("v10_")]
    rng_t.shuffle(supp_ex)
    rng_t.shuffle(v10_ex)
    for r in supp_ex[:60] + v10_ex[:40]:
        cid = str(r["asst_codec_id"])
        n_fr = int(codec_cache[cid].shape[0])
        train_rows.append({
            "id": f"s1b3_tts_ex_{cid}",
            "task": "zh_tts_interleaved",
            "clip_id": None,
            "wav_path": None,
            "voice": "",
            "source": f"tts_ex_{r['source']}",
            "user_text": str(r["assistant_text"]),
            "assistant_text": str(r["assistant_text"]),
            "dur_s": 0.0,
            "system_prompt": _pick_tts_sys(tts_idx),
            "asst_codec_id": cid,
            "asst_frames": n_fr,
            "asst_dur_s": round(n_fr / 12.5, 2),
        })
        tts_idx += 1

    # 7c. Continuous 160 ms speech_asr (>= 20% = 430 items):
    #     - 200 new qav3 multi-voice Mandarin questions (includes 60+ short laundry/home/daily utterances!)
    #     - 140 Stage-1 supp short Mandarin questions
    #     - 29 diverse v10 utterances
    #     - 61 real disjoint human Mandarin spans from duplex-corpus/
    for r in new_qa_user_records:
        train_rows.append({
            "id": f"s1b3_asr_{r['clip_id']}",
            "task": "speech_asr",
            "clip_id": r["clip_id"],
            "wav_path": r["wav_path"],
            "voice": r["voice"],
            "source": f"asr_{r['source']}",
            "user_text": r["user_text"],
            "assistant_text": r["user_text"],
            "dur_s": r["dur_s"],
            "system_prompt": ASR_SYSTEM_PROMPT,
            "asst_codec_id": None,
            "asst_frames": 0,
            "asst_dur_s": 0.0,
        })

    asr_supp_ex = [r for r in existing_asr if "supp" in str(r["source"])]
    asr_v10_ex = [r for r in existing_asr if "supp" not in str(r["source"])]
    rng.shuffle(asr_v10_ex)
    for r in asr_supp_ex + asr_v10_ex[:29]:
        rec = dict(r)
        rec["id"] = f"s1b3_{r['id']}"
        rec["asst_codec_id"] = None
        rec["asst_frames"] = 0
        rec["asst_dur_s"] = 0.0
        train_rows.append(rec)

    train_rows.extend(human_asr_rows)

    # 7d. Pure-text Chinese QA replay (15-20% = 325 items: 254 existing + 71 new)
    for r in existing_text_qa:
        rec = dict(r)
        rec["id"] = f"s1b3_{r['id']}"
        rec["asst_codec_id"] = None
        rec["asst_frames"] = 0
        rec["asst_dur_s"] = 0.0
        train_rows.append(rec)

    for idx, (q_txt, a_txt) in enumerate(EXTRA_TEXT_QA_71):
        sys_p = "Respond in text." if (idx % 5 == 0) else QA_SYSTEM_PROMPT
        train_rows.append({
            "id": f"s1b3_text_qa_extra_{idx:03d}",
            "task": "text_qa",
            "clip_id": None,
            "wav_path": None,
            "voice": "",
            "source": "general_text_replay_v3",
            "user_text": q_txt.strip(),
            "assistant_text": a_txt.strip(),
            "dur_s": 0.0,
            "system_prompt": sys_p,
            "asst_codec_id": None,
            "asst_frames": 0,
            "asst_dur_s": 0.0,
        })

    # Locked 48-item val split (exact match to Stage-1b probe for apples-to-apples val comparison!)
    val_rows = list(s1b_val)

    # 8. Strict zero-leakage audit
    audit = run_strict_scaled_leakage_audit(train_rows, val_rows)
    (out_dir / "leakage_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Step 6] Strict leakage audit: passed={audit['passed']} (violations={audit['violation_count']})", flush=True)
    if not audit["passed"]:
        for v in audit["violations"][:20]:
            print(f"  VIOLATION: {v}", flush=True)
        raise RuntimeError("Stage-1b scaled zero-leakage audit FAILED!")

    # Shuffle deterministically & write JSONLs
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

    total_train_asst_frames = sum(int(codec_cache[cid].shape[0]) for cid in unique_train_asst_ids)
    total_val_asst_frames = sum(
        int(codec_cache[str(r["asst_codec_id"])].shape[0])
        for r in val_rows
        if r["task"] == "speech_qa_interleaved"
    )

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "stream_enc_cache": str(enc_cache_path),
        "asst_codec_cache": str(codec_cache_path),
        "num_codebooks": NUM_CODEBOOKS,
        "codebook_size": 2017,
        "audio_eos_code": AUDIO_EOS_CODE,
        "frame_rate_hz": 12.5,
        "train_total": total_tr,
        "train_by_task": by_task,
        "train_ratios": {k: round(v / float(total_tr), 4) for k, v in by_task.items()},
        "val_total": len(val_rows),
        "unique_train_asst_clips": len(unique_train_asst_ids),
        "train_unique_asst_speech_frames": total_train_asst_frames,
        "train_unique_asst_speech_sec": round(total_train_asst_frames / 12.5, 2),
        "train_unique_asst_speech_min": round(total_train_asst_frames / (12.5 * 60.0), 2),
        "train_unique_asst_speech_hours": round(total_train_asst_frames / (12.5 * 3600.0), 2),
        "val_unique_asst_speech_frames": total_val_asst_frames,
        "val_unique_asst_speech_sec": round(total_val_asst_frames / 12.5, 2),
        "human_asr_disjoint": human_asr_meta,
        "short_audio_clips_count": short_clips,
        "tts": {
            "endpoint": MAGPIE_ENDPOINT,
            "model": MAGPIE_MODEL,
            "voice_asst": ASST_VOICE,
            "concurrency": args.concurrency,
            "total_jobs": len(synth_jobs),
            "fetched": fetched_cnt,
            "cached": cached_cnt,
            "elapsed_sec": tts_elapsed,
        },
        "liquid_codec_encode_elapsed_sec": codec_elapsed,
        "stream_enc_stats": enc_stats,
        "leakage_passed": audit["passed"],
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\n[Done] Stage-1b V11-B3 scaled dataset manifest:", flush=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
