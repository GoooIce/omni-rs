#!/usr/bin/env python3
"""Stage-2 Real 160 ms Python Full-Duplex Closed-Loop Evaluator (`V14c` Frozen + `P1a` Gates).

Evaluates frozen `V14c` (`ckpt_v14c/best`, static in-memory merge, zero 6.93 GB copy) +
lightweight `p1a_gates.safetensors` (`DuplexListenGate` + `BargeInGate`) on all 30 episodes:
  - Locked blind OOD `E01-E10` (10 eps, unseen `Wise_Woman`/`Friendly_Person`)
  - Validation `val.jsonl` (20 eps, 4 unseen user voices)

Strictly apples-to-apples metric parity with historical `V10_D2` (`v10_combo_d2_d1/eval_report.json`):
  - Exact same `eval_zh_duplex.evaluate_predictions`, `analyze_arm_detailed`, `compute_four_bucket_ood`,
    `score_v9_arm`, and unmodified Stock `LFM3-Omni-2B` ASR back-transcription.
  - Verifies `V14c` 1:1 Rust static merge + `p1a_gates.safetensors` manifest.
  - Renders 8 `ffprobe`-verified time-aligned dual-track 48 kHz stereo AAC `.m4a` previews
    (70L/30R user + 30L/70R assistant, 128 kbps, `+faststart`) into
    `~/Library/Application Support/orca/chat-scratch/eb3163b78e2daf94b3dfcf4579e7a423/stage2_p1a_preview/`.
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
OOD_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
V8_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v8_minimax_cured_eval"
V9_BENCH_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v9_minimax_fresh_benchmark"
V10_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v10_scale"
V10_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v10_combo_d2_d1" / "eval_report.json"

for p in (str(EXP_DIR), str(DUPLEX_STUDIO_DIR), str(OOD_EVAL_DIR), str(V8_EVAL_DIR), str(V9_BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from duplex_studio.audio import (
    ASSISTANT_SAMPLE_RATE,
    ASSISTANT_SAMPLES_PER_CHUNK,
    USER_SAMPLE_RATE,
    read_wav_channels_f32,
    write_wav_pcm16,
)
import eval_zh_duplex as EZ
import eval_v9_base as V9B
from eval_v13 import verify_v13_static_merge_rust_compat
from eval_v13a_midpoint import apply_v13_checkpoint
import local_hooks as LH
import run_eval_e01_e10 as OOD_RUNNER
import run_v8_eval_and_d1 as V8R
import run_v9_benchmark as V9BENCH
from p1a_duplex_gates import (
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_OUT_FRAMES_PER_CHUNK,
    AUDIO_OUT_SAMPLE_RATE,
    AUDIO_OUT_SAMPLES_PER_CHUNK,
    CHUNK_MS,
    MODEL_DIR,
    V14C_CKPT_DIR,
    P1aDuplexEngine,
    P1aGateConfig,
    load_p1a_gates_safetensors,
)
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2_p1a_duplex_v14c"
DEFAULT_GATES_PATH = DEFAULT_OUT_DIR / "p1a_gates.safetensors"
DEFAULT_PREVIEW_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(Path.home() / "Library" / "Application Support" / "orca" / "chat-scratch"))) / "eb3163b78e2daf94b3dfcf4579e7a423/stage2_p1a_preview"

PREVIEW_SPECS: List[Tuple[str, str]] = [
    ("test_E01_barge_in", "E01_barge_in_p1a.m4a"),
    ("test_E02_barge_in", "E02_barge_in_p1a.m4a"),
    ("test_E03_backchannel", "E03_backchannel_p1a.m4a"),
    ("test_E04_backchannel", "E04_backchannel_p1a.m4a"),
    ("test_E05_side_talk", "E05_side_talk_p1a.m4a"),
    ("test_E08_idle_wait", "E08_idle_wait_p1a.m4a"),
    ("test_E09_open_qa", "E09_open_qa_p1a.m4a"),
    ("test_E10_open_qa", "E10_open_qa_p1a.m4a"),
]


def decode_time_aligned_assistant_pcm(
    ep: Dict[str, Any],
    ep_out: Dict[str, Any],
    *,
    model_dir: str,
    device: str,
) -> Tuple[List[float], List[float]]:
    """Decode spoken spans via real LiquidCodec and place them at EXACT 160 ms timeline offsets.

    Returns:
      - `full_asst_24k`: full episode-length 24 kHz assistant PCM (aligned sample-for-sample to user track)
      - `asr_pcm_16k`: trimmed active assistant speech at 16 kHz for Stock ASR back-transcription
    """
    n_chunks = len(ep["chunks"])
    total_samples = n_chunks * AUDIO_OUT_SAMPLES_PER_CHUNK
    full_asst = np.zeros((total_samples,), dtype=np.float32)

    pred_chunks = ep_out["chunks"]
    segments = ep_out["segments"]
    events = ep_out["events"]
    barge_chunks = {int(ev["chunk"]) for ev in events if ev.get("event") == "YIELD_BARGE_IN"}

    # Walk pred_chunks & segments in lockstep so every spoken span lands on its exact start chunk!
    # Build contiguous spoken chunk runs directly from pred_chunks
    chunk_runs: List[Tuple[int, int]] = []
    in_sp = False
    r0 = -1
    for c in pred_chunks:
        idx = int(c["chunk_index"])
        sp = not bool(c["is_silent"])
        if sp and not in_sp:
            in_sp, r0 = True, idx
        elif not sp and in_sp:
            chunk_runs.append((r0, idx - 1))
            in_sp = False
    if in_sp:
        chunk_runs.append((r0, n_chunks - 1))

    spoken_seg_frames = [val for kind, val in segments if kind == "spoken"]
    asr_spans_24k: List[np.ndarray] = []

    for run_i, (c_start, c_end) in enumerate(chunk_runs):
        if run_i >= len(spoken_seg_frames):
            break
        frames_t = spoken_seg_frames[run_i]
        if not frames_t:
            continue
        span_codes = torch.stack(frames_t, dim=0).to("cpu").tolist()
        span_pcm_list, _ = LH.decode_liquid_codec_to_wav(
            span_codes, out_wav=None, model_dir=model_dir, device=device
        )
        span_arr = np.asarray(span_pcm_list, dtype=np.float32)

        # If this span ended because of a barge-in right at c_end + 1, apply crisp 6 ms linear fade-out!
        if (c_end + 1) in barge_chunks and span_arr.size >= 144:
            fade = np.linspace(1.0, 0.0, 144, dtype=np.float32)
            span_arr[-144:] *= fade

        # Exact chunk timeline placement (bound to chunk window so spans never drift or overlap!)
        run_max_samples = (c_end - c_start + 1) * AUDIO_OUT_SAMPLES_PER_CHUNK
        if span_arr.size > run_max_samples:
            span_arr = span_arr[:run_max_samples]
        s0 = c_start * AUDIO_OUT_SAMPLES_PER_CHUNK
        s1 = min(total_samples, s0 + span_arr.size)
        if s1 > s0:
            full_asst[s0:s1] = span_arr[: s1 - s0]

        # Collect for Stock ASR back-transcription (exclude tiny 1-chunk side-chain backchannels?
        # Keep ALL assistant speech so Stock ASR matches exact V10_D2 `eval_zh_duplex` protocol!)
        asr_spans_24k.append(span_arr)
        asr_spans_24k.append(np.zeros((AUDIO_OUT_SAMPLES_PER_CHUNK,), dtype=np.float32))

    if asr_spans_24k:
        cat_24k = np.concatenate(asr_spans_24k, axis=0)
        asr_16k = LH.resample_24k_to_16k(cat_24k.tolist())
    else:
        asr_16k = []
    return full_asst.tolist(), asr_16k


def run_p1a_split(
    engine: P1aDuplexEngine,
    episodes: Sequence[Dict[str, Any]],
    dataset_dir: Path,
    *,
    split_tag: str,
    out_dir: Path,
    save_wavs: bool,
    seed: int = 20261225,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[float]], Dict[str, str], Dict[str, Any]]:
    """Run closed-loop P1a engine across a split (before Stock ASR scoring)."""
    preds: Dict[str, Dict[str, Any]] = {}
    asr_audio_16k: Dict[str, List[float]] = {}
    saved_wavs: Dict[str, str] = {}
    telemetry: Dict[str, Any] = {"events_by_ep": {}, "ttfas_by_ep": {}, "gate_latencies_ms": []}

    wavs_dir = out_dir / "pred_wavs"
    if save_wavs:
        wavs_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for idx, ep in enumerate(episodes):
        ep_id = ep["episode_id"]
        chs, sr = read_wav_channels_f32(dataset_dir / ep["audio_in_wav"])
        assert sr == AUDIO_IN_SAMPLE_RATE, f"{ep_id}: expected 16k wav, got {sr}"

        ep_out = engine.run_episode(ep, chs[0], seed=seed + idx * 997)
        full_asst_24k, pcm_16k_for_asr = decode_time_aligned_assistant_pcm(
            ep, ep_out, model_dir=str(MODEL_DIR), device=engine.dev
        )

        wav_path: Optional[Path] = None
        if save_wavs:
            wav_path = wavs_dir / f"p1a_{ep_id}.wav"
            write_wav_pcm16(wav_path, [full_asst_24k], ASSISTANT_SAMPLE_RATE)
            saved_wavs[ep_id] = str(wav_path)

        if pcm_16k_for_asr:
            asr_audio_16k[ep_id] = pcm_16k_for_asr

        n_spk_chunks = sum(1 for c in ep_out["chunks"] if not c["is_silent"])
        pred_txt = "".join(c["spoken_text"] for c in ep_out["chunks"] if not c["is_silent"]).strip()
        preds[ep_id] = {
            "episode_id": ep_id,
            "chunks": ep_out["chunks"],
            "num_decoded_audio_frames": ep_out["num_decoded_audio_frames"],
            "num_spoken_spans": sum(1 for k, _ in ep_out["segments"] if k == "spoken"),
            "decoded_audio_wav": str(wav_path) if wav_path else None,
            "asr_transcript": "",
        }
        telemetry["events_by_ep"][ep_id] = ep_out["events"]
        telemetry["ttfas_by_ep"][ep_id] = ep_out["turn_ttfas"]
        telemetry["gate_latencies_ms"].extend(ep_out["gate_latencies_ms"])

        ev_str = ", ".join(
            f"{e['event']}@{e['chunk']}({e['ms']}ms)"
            for e in ep_out["events"]
        )
        print(
            f"  [P1a {split_tag} {ep_id}] spk_ch={n_spk_chunks}/{len(ep['chunks'])} "
            f"frames={ep_out['num_decoded_audio_frames']} events=[{ev_str}] | TXT={pred_txt[:65]}",
            flush=True,
        )

    telemetry["wall_seconds"] = round(time.perf_counter() - t0, 2)
    return preds, asr_audio_16k, saved_wavs, telemetry


def score_split_with_stock_asr(
    split_tag: str,
    episodes: Sequence[Dict[str, Any]],
    preds: Dict[str, Dict[str, Any]],
    asr_audio_16k: Dict[str, List[float]],
    saved_wavs: Dict[str, str],
    telemetry: Dict[str, Any],
    full_omni_stock: Any,
    processor: Any,
    *,
    out_dir: Path,
    device: str,
) -> Dict[str, Any]:
    """Back-transcribe decoded audio with clean unmodified Stock LFM3-Omni-2B ASR and compute all metrics."""
    for ep in episodes:
        ep_id = ep["episode_id"]
        if ep_id in asr_audio_16k and asr_audio_16k[ep_id]:
            preds[ep_id]["asr_transcript"] = LH.transcribe_pcm_16k_lfm3(
                full_omni_stock,
                processor,
                asr_audio_16k[ep_id],
                device=device,
            )
        else:
            preds[ep_id]["asr_transcript"] = ""

    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    pred_path = preds_dir / f"pred_{split_tag}_v14c_p1a.jsonl"
    EZ._write_predictions_jsonl(pred_path, preds)

    official = EZ.evaluate_predictions(
        episodes,
        preds,
        arm_name="V14c_P1a",
        asr_hook=lambda _ep, pred_ep: str(pred_ep.get("asr_transcript", "")),
    )
    official["wall_seconds"] = telemetry["wall_seconds"]
    detailed = OOD_RUNNER.analyze_arm_detailed(episodes, preds, official)
    detailed["per_episode_full"] = detailed["per_episode"]
    detailed["four_bucket"] = V8R.compute_four_bucket_ood(episodes, preds)
    detailed["per_episode"] = V9B.summarize_per_episode(episodes, pred_path)
    detailed["events_by_ep"] = telemetry["events_by_ep"]
    detailed["ttfas_by_ep"] = telemetry["ttfas_by_ep"]

    # Native interleaved clean audio_eos termination rate (counts turns closed cleanly via UTTERANCE_EOS
    # or yielded via YIELD_BARGE_IN, vs hitting max-length cap or trailing re-speak)
    n_turns_total = 0
    n_turns_clean_eos = 0
    n_turns_barge_yield = 0
    n_turns_trunc_ep_end = 0
    for eid, evs in telemetry["events_by_ep"].items():
        open_turn = False
        for ev in evs:
            et = ev.get("event")
            if et == "SPEAK_ONSET":
                n_turns_total += 1
                open_turn = True
            elif et == "UTTERANCE_EOS" and open_turn:
                n_turns_clean_eos += 1
                open_turn = False
            elif et == "YIELD_BARGE_IN" and open_turn:
                n_turns_barge_yield += 1
                open_turn = False
            elif et == "UTTERANCE_MAXLEN_STOP" and open_turn:
                open_turn = False
        if open_turn:
            n_turns_trunc_ep_end += 1
    detailed["native_interleaved_eos"] = {
        "total_spoken_turns": n_turns_total,
        "clean_audio_eos_turns": n_turns_clean_eos,
        "barge_in_yielded_turns": n_turns_barge_yield,
        "truncated_at_episode_end_turns": n_turns_trunc_ep_end,
        "clean_completion_or_yield_rate": round(
            (n_turns_clean_eos + n_turns_barge_yield) / max(1, n_turns_total), 4
        ),
    }

    all_ttfa_mix = [
        t["ttfa_mixed_start_ms"]
        for ts in telemetry["ttfas_by_ep"].values()
        for t in ts
        if t.get("ttfa_mixed_start_ms") is not None
    ]
    all_ttfa_aud = [
        t["ttfa_first_audio_ms"]
        for ts in telemetry["ttfas_by_ep"].values()
        for t in ts
        if t.get("ttfa_first_audio_ms") is not None
    ]
    all_auto_mix = [
        bool(t.get("auto_mixed_start"))
        for ts in telemetry["ttfas_by_ep"].values()
        for t in ts
    ]
    all_listen_lats = [
        float(c["latency_ms"])
        for p in preds.values()
        for c in p["chunks"]
        if c["is_silent"]
    ]
    all_speak_lats = [
        float(c["latency_ms"])
        for p in preds.values()
        for c in p["chunks"]
        if not c["is_silent"]
    ]
    gate_lats = telemetry["gate_latencies_ms"]

    detailed["p1a_latency_and_ttfa"] = {
        "ttfa_mixed_start_ms_mean": round(float(np.mean(all_ttfa_mix)), 2) if all_ttfa_mix else None,
        "ttfa_first_audio_ms_mean": round(float(np.mean(all_ttfa_aud)), 2) if all_ttfa_aud else None,
        "ttfa_first_audio_ms_p95": round(EZ.percentile(all_ttfa_aud, 95.0), 2) if all_ttfa_aud else None,
        "auto_mixed_start_hits": sum(1 for x in all_auto_mix if x),
        "auto_mixed_start_total": len(all_auto_mix),
        "listen_chunk_ms_p50": round(EZ.percentile(all_listen_lats, 50.0), 2) if all_listen_lats else 0.0,
        "listen_chunk_ms_p95": round(EZ.percentile(all_listen_lats, 95.0), 2) if all_listen_lats else 0.0,
        "speak_chunk_ms_p50": round(EZ.percentile(all_speak_lats, 50.0), 2) if all_speak_lats else 0.0,
        "speak_chunk_ms_p95": round(EZ.percentile(all_speak_lats, 95.0), 2) if all_speak_lats else 0.0,
        "gate_only_ms_p50": round(EZ.percentile(gate_lats, 50.0), 4) if gate_lats else 0.0,
        "gate_only_ms_p95": round(EZ.percentile(gate_lats, 95.0), 4) if gate_lats else 0.0,
    }
    if saved_wavs:
        detailed["pred_wavs"] = saved_wavs

    g = detailed["granular"]
    fb = detailed["four_bucket"]
    lt = detailed["p1a_latency_and_ttfa"]
    print(
        f"\n[Summary V14c+P1a | {split_tag} ({telemetry['wall_seconds']}s)] "
        f"sil_f1={official['silence_f1']:.4f} fs={official['false_speak_rate']:.4f} "
        f"idle_pure={g['idle_wait_pure_false_speak_rate']*100:.2f}% "
        f"quiet_all={fb['quiet_room_total']['rate']*100:.2f}% "
        f"st_win={g['side_talk_window_false_speak_rate']*100:.2f}% "
        f"barge={official['barge_in_yield_chunks_mean']:.2f}ch/{official['barge_in_yield_ms_p95']:.0f}ms "
        f"bc_span={g['bc_span_hits']}/{g['bc_span_total']} (bc_f1={official['backchannel_f1']:.4f}) "
        f"eos={official['eos_rate']:.3f}(utt={official['utterance_end_eos_rate']:.3f}) "
        f"txt_cer={official['text_channel_cer']:.4f} align_cer={official['speech_vs_text_align_cer']:.4f} "
        f"ttfa={lt['ttfa_first_audio_ms_mean']}ms listen_p95={lt['listen_chunk_ms_p95']}ms",
        flush=True,
    )
    return detailed


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 P1a Full-Duplex Closed-Loop Evaluator on Frozen V14c.")
    parser.add_argument("--ckpt-v14c", type=Path, default=V14C_CKPT_DIR)
    parser.add_argument("--gates", type=Path, default=DEFAULT_GATES_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--text-rep-penalty", type=float, default=None)
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--skip-m4a", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    ood_episodes = EZ.load_jsonl(OOD_EVAL_DIR / "test.jsonl")
    val_episodes = EZ.load_jsonl(V10_DATASET_DIR / "val.jsonl")

    listen_gate, barge_gate, gate_cfg = load_p1a_gates_safetensors(args.gates, device=dev, dtype=torch.float32)
    if args.text_rep_penalty is not None:
        gate_cfg.text_repetition_penalty = float(args.text_rep_penalty)

    print(
        f"[Init] Loaded P1a gates from {args.gates} | cfg={json.dumps(gate_cfg.to_dict(), ensure_ascii=False)}",
        flush=True,
    )

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    # 1. Run real 160 ms closed-loop inside frozen V14c static-merge context (zero 6.93 GB copy!)
    with apply_v13_checkpoint(full_omni, args.ckpt_v14c, dev, dtype):
        engine = P1aDuplexEngine(
            full_omni,
            processor,
            listen_gate,
            barge_gate,
            gate_cfg,
            device=dev,
            dtype=dtype,
        )
        # Warmup MPS kernels before timing
        print("[Warmup] Running 2-chunk MPS warmup...", flush=True)
        _ = engine._step_lm(engine.prefill_emb, engine._step_lm.__self__ if False else __import__("transformers.cache_utils").cache_utils.DynamicCache(config=full_omni.language_model.config))

        print(f"\n==================== OOD E01-E10 CLOSED-LOOP (10 eps) ====================", flush=True)
        ood_preds, ood_asr_wavs, ood_saved_wavs, ood_tel = run_p1a_split(
            engine, ood_episodes, OOD_EVAL_DIR, split_tag="ood", out_dir=args.out_dir, save_wavs=True
        )

        if not args.skip_val:
            print(f"\n==================== VAL-20 CLOSED-LOOP (20 eps) ====================", flush=True)
            val_preds, val_asr_wavs, val_saved_wavs, val_tel = run_p1a_split(
                engine, val_episodes, V10_DATASET_DIR, split_tag="val", out_dir=args.out_dir, save_wavs=False
            )
        else:
            val_preds, val_asr_wavs, val_saved_wavs, val_tel = {}, {}, {}, {}

        del engine

    # 2. Verify V14c 1:1 static merge Rust compat while Stock model is back in place
    print("\n==================== RUST COMPAT & STATIC MERGE CHECK ====================", flush=True)
    merge_check = verify_v13_static_merge_rust_compat(full_omni, args.ckpt_v14c, dev, dtype)
    print(f"  [MergeCheck V14c] {json.dumps(merge_check, ensure_ascii=False)}", flush=True)

    # 3. Back-transcribe decoded audio with clean unmodified Stock LFM3-Omni-2B ASR
    print("\n==================== STOCK LFM3-OMNI ASR SCORING ====================", flush=True)
    ood_detailed = score_split_with_stock_asr(
        "ood",
        ood_episodes,
        ood_preds,
        ood_asr_wavs,
        ood_saved_wavs,
        ood_tel,
        full_omni,
        processor,
        out_dir=args.out_dir,
        device=dev,
    )
    val_detailed = None
    if not args.skip_val:
        val_detailed = score_split_with_stock_asr(
            "val",
            val_episodes,
            val_preds,
            val_asr_wavs,
            val_saved_wavs,
            val_tel,
            full_omni,
            processor,
            out_dir=args.out_dir,
            device=dev,
        )

    # 4. Load historical V10_D2 baseline read-only for apples-to-apples scoring & side-by-side table
    v10_report = json.loads(V10_REPORT_PATH.read_text(encoding="utf-8"))
    v10_base_arm = v10_report["all_arms"]["V10_base"]
    v10_d2_arm = v10_report["all_arms"]["V10_D2"]
    v10_combo_arm = v10_report["all_arms"]["V10_Combo_D2_D1"]

    p1a_arm = {"ood_e01_e10": ood_detailed, "val_20": val_detailed}
    p1a_score = V9BENCH.score_v9_arm(p1a_arm, v10_base_arm)
    v10_d2_score = v10_report["all_scores"]["V10_D2"]

    print("\n==================== OOD E01-E10 VERBATIM TIMELINES ====================", flush=True)
    for row in ood_detailed["per_episode_full"]:
        eid = row["episode_id"]
        evs = ood_detailed["events_by_ep"].get(eid, [])
        ev_str = " | ".join(f"{e['event']}@{e['chunk']}({e['ms']}ms)" for e in evs)
        print(
            f"\n[{eid}] fam={row['family']} gt_spk={row['gt_spoken']} pred_spk={row['pred_spoken']} "
            f"fs={row['false_speak_chunks']}/{row['gt_silent']} exact_eos={row['exact_eos_ok']} "
            f"utt_eos={row['utt_end_eos_ok']} align_cer={row['speech_vs_text_align_cer']}\n"
            f"  EVENTS: {ev_str or '(none - pure silent listen)'}\n"
            f"  TXT   : {row['pred_text']}\n"
            f"  ASR   : {row['asr_transcript']}",
            flush=True,
        )

    # 5. Render 8 mobile-playable dual-track 48 kHz stereo AAC .m4a previews (verified via ffprobe!)
    rendered_m4as: List[Dict[str, Any]] = []
    if not args.skip_m4a:
        print(f"\n==================== RENDERING 8 MOBILE M4A PREVIEWS ====================", flush=True)
        ep_by_id = {e["episode_id"]: e for e in ood_episodes}
        row_by_id = {r["episode_id"]: r for r in ood_detailed["per_episode_full"]}
        for eid, fname in PREVIEW_SPECS:
            user_wav = OOD_EVAL_DIR / ep_by_id[eid]["audio_in_wav"]
            asst_wav = Path(ood_saved_wavs[eid])
            out_m4a = args.preview_dir / fname
            meta = OOD_RUNNER.render_eval_preview_m4a(user_wav, asst_wav, out_m4a)
            r = row_by_id[eid]
            meta.update(
                {
                    "episode_id": eid,
                    "family": r["family"],
                    "pred_text": r["pred_text"],
                    "asr_transcript": r["asr_transcript"],
                    "speech_vs_text_align_cer": r["speech_vs_text_align_cer"],
                    "events": ood_detailed["events_by_ep"].get(eid, []),
                }
            )
            rendered_m4as.append(meta)
            print(
                f"  [M4A] {fname} | codec={meta['codec']} sr={meta['sample_rate']}Hz "
                f"ch={meta['channels']} dur={meta['duration_s']}s br={meta['bit_rate_kbps']}kbps "
                f"size={meta['size_bytes']/1024:.1f}KB",
                flush=True,
            )

    train_rep_path = args.out_dir / "p1a_gates_train_report.json"
    gate_train_info = json.loads(train_rep_path.read_text(encoding="utf-8")) if train_rep_path.is_file() else {}

    report = {
        "meta": {
            "ckpt_v14c": str(args.ckpt_v14c),
            "gates_path": str(args.gates),
            "device": dev,
            "dtype": str(dtype),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
        "gate_config": gate_cfg.to_dict(),
        "gate_export_and_latency": {
            "export": gate_train_info.get("export"),
            "micro_latency_ms": gate_train_info.get("micro_latency_ms"),
            "val_offline_calibration": gate_train_info.get("val_calibration"),
        },
        "rust_compat_v14c_static_merge": merge_check,
        "p1a_v14c": p1a_arm,
        "p1a_v14c_score": p1a_score,
        "baselines_readonly": {
            "V10_base": v10_base_arm,
            "V10_D2": v10_d2_arm,
            "V10_D2_score": v10_d2_score,
            "V10_Combo_D2_D1": v10_combo_arm,
            "V10_Combo_D2_D1_score": v10_report["all_scores"]["V10_Combo_D2_D1"],
        },
        "rendered_m4as": rendered_m4as,
    }
    rep_json = args.out_dir / "stage2_p1a_report.json"
    rep_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Wrote {rep_json} | composite={p1a_score} | elapsed={report['meta']['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
