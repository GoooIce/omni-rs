#!/usr/bin/env python3
"""Tracked full-duplex evaluation scoring, diagnosis sample loading & preview rendering.

Deep module recovering and unifying the scoring, OOD diagnostics, composite guardrail
evaluation, single-turn attribution sample loading, and dual-track preview rendering logic
previously scattered across gitignored `artifacts/` scripts:
  - Per-episode & per-family/per-voice OOD analysis (`analyze_arm_detailed`)
  - Four-bucket OOD silence decomposition (`compute_four_bucket_ood`)
  - Compact per-episode summary (`summarize_per_episode`)
  - Native OOD-only & optional `val_20` composite/guardrail scoring (`score_v9_arm`, `score_ood_arm`, `evaluate_ood_arm`)
  - Single-turn OOD & real-human diagnosis sample loading (`build_samples`, `slice_pcm_ms`, `topic_hit_info`)
  - Optional PyTorch single-turn diagnosis inference helpers (`run_text_qa`, `run_audio_text_gen`, `extract_full_and_stream_features`)
  - Dual-track 70L/30R + 30L/70R AAC preview rendering & chunk-aligned WAV reconstruction (`mix_dual_track_preview_24k`, `render_eval_preview_m4a`, `reconstruct_full_assistant_wavs`)

Invariants:
  - Zero `sys.path` injection pointing at `artifacts/`.
  - Zero hardcoded personal absolute paths (`/Users/...`, `/home/...`).
  - Pure stdlib compatible for all offline scoring, sample slicing, and audio mixing;
    `numpy` / `torch` are imported lazily only when requested by inference helpers.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import contract as C
import eval_zh_duplex as EZ
from synth_zh_duplex import read_wav_mono_f32

try:
    import numpy as _NP  # type: ignore
except ImportError:
    _NP = None

CHUNK_MS: int = int(C.CHUNK_MS)
AUDIO_IN_SAMPLE_RATE: int = int(C.AUDIO_IN_SAMPLE_RATE)
AUDIO_IN_SAMPLES_PER_CHUNK: int = int(C.AUDIO_IN_SAMPLES_PER_CHUNK)
AUDIO_OUT_SAMPLE_RATE: int = int(C.AUDIO_OUT_SAMPLE_RATE)
AUDIO_OUT_SAMPLES_PER_CHUNK: int = int(C.AUDIO_OUT_SAMPLES_PER_CHUNK)
AUDIO_OUT_FRAMES_PER_CHUNK: int = int(C.AUDIO_OUT_FRAMES_PER_CHUNK)

DEFAULT_OOD_EVAL_DIR: Path = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
DEFAULT_CORPUS_DIR: Path = REPO_ROOT / "duplex-corpus"

VOICED_OOD_IDS: List[str] = [
    "test_E01_barge_in",
    "test_E02_barge_in",
    "test_E03_backchannel",
    "test_E04_backchannel",
    "test_E05_side_talk",
    "test_E09_open_qa",
    "test_E10_open_qa",
]

# 3 verified real human speech slices from duplex-corpus (1 MagicHub + 2 SmoothConv, distinct speakers)
HUMAN_SLICE_SPECS: List[Dict[str, Any]] = [
    {
        "sample_id": "H01_MH_marriage",
        "clip_id": "clip_213a5dd91f",
        "source": "MagicHub (mh_G0019)",
        "span_start_ms": 1400,
        "span_end_ms": 8529,
        "ref_text": "是，感觉都会需要为自己考虑的，这点儿就是跟老一辈儿的结婚观念相不同。",
    },
    {
        "sample_id": "H02_SC_hotpot",
        "clip_id": "clip_4885658516",
        "source": "SmoothConv (sc_AA6CsJ56QR)",
        "span_start_ms": 3967,
        "span_end_ms": 7216,
        "ref_text": "要不行我用火锅料我弄点火锅煮辣辣的吃",
    },
    {
        "sample_id": "H03_SC_math",
        "clip_id": "clip_572730b1dc",
        "source": "SmoothConv (sc_NIiGsmBnbz)",
        "span_start_ms": 6334,
        "span_end_ms": 13493,
        "ref_text": "哎看好这块儿还有一句话呢说小明和小红同时从家出发相向而行去上学",
    },
]

ASR_SYSTEM_PROMPT: str = "Perform ASR in Chinese."
QA_SYSTEM_PROMPT: str = "你是一个乐于助人的中文语音助手，请用简洁自然的口语化中文直接回答用户的问题。"

# Expected domain keywords for objective topical-relevance checks alongside verbatim text
OOD_TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "test_E01_barge_in": ["成都", "深圳", "双流", "天府", "航班", "机票", "九点", "9点", "机场", "起飞"],
    "test_E02_barge_in": [
        "夜景", "曝光", "快门", "防抖", "糊", "手抖", "光线", "太阳", "拍摄", "拍照", "亮度", "高光", "稳定", "对焦",
    ],
    "test_E03_backchannel": ["猫", "橘猫", "疫苗", "猫粮", "超重", "减肥", "体重", "喂", "运动", "逗猫", "医院", "体检", "航空箱"],
    "test_E04_backchannel": ["咖啡", "手冲", "耶加雪菲", "涩", "过萃", "研磨", "粗", "水温", "注水", "闷蒸", "豆", "萃取"],
    "test_E05_side_talk": ["牙医", "口腔", "诊所", "医院", "复诊", "开门", "挂号", "预约", "周末", "营业", "时间", "门诊"],
    "test_E09_open_qa": ["冲锋衣", "洗衣机", "甩干", "防水", "涂层", "机洗", "柔顺剂", "手洗", "中性", "压胶", "洗涤", "洗"],
    "test_E10_open_qa": [
        "转机", "联程", "航司", "航空", "两小时", "两个小时", "行李", "值机", "安检", "延误", "改签", "出国", "通关", "海关",
    ],
}


def _ensure_duplex_studio_importable() -> None:
    """Add tracked `duplex-studio` package root to `sys.path` on demand (never `artifacts/`)."""
    if DUPLEX_STUDIO_DIR.is_dir() and str(DUPLEX_STUDIO_DIR) not in sys.path:
        sys.path.insert(0, str(DUPLEX_STUDIO_DIR))


# ---------------------------------------------------------------------------
# 1. Detailed Per-Episode, Per-Family & Per-Voice OOD Analysis
# ---------------------------------------------------------------------------


def contiguous_runs(indices: Sequence[int]) -> List[Tuple[int, int]]:
    """Collapse integer indices into sorted inclusive contiguous `(start, end)` runs."""
    if not indices:
        return []
    ordered = sorted(set(int(x) for x in indices))
    runs: List[Tuple[int, int]] = []
    start = end = ordered[0]
    for x in ordered[1:]:
        if x == end + 1:
            end = x
        else:
            runs.append((start, end))
            start = end = x
    runs.append((start, end))
    return runs


_contiguous_runs = contiguous_runs


def analyze_arm_detailed(
    episodes: Sequence[Dict[str, Any]],
    preds: Mapping[str, Dict[str, Any]],
    official_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute per-episode, per-family, and per-voice diagnostics alongside official metrics."""
    per_episode: List[Dict[str, Any]] = []

    idle_wait_only_total = 0
    idle_wait_only_fs = 0
    leading_sil_non_idle_total = 0
    leading_sil_non_idle_fs = 0
    side_talk_window_total = 0
    side_talk_window_fs = 0
    e06_total = 0
    e06_fs = 0
    e05_st_total = 0
    e05_st_fs = 0
    e05_asst_total = 0
    e05_asst_spoken = 0

    bc_span_total = 0
    bc_span_hit_tol1 = 0
    bc_span_overtalk = 0

    barge_genuine_speaking_at_onset = 0
    barge_total = 0

    by_family: Dict[str, Dict[str, Any]] = {}
    by_voice: Dict[str, Dict[str, Any]] = {}

    for ep in episodes:
        ep_id = ep["episode_id"]
        fam = ep["family"]
        voice = ep.get("user_voice", "unknown")
        ann = ep.get("annotations", {})
        gt_chunks = ep["chunks"]
        pred_ep = preds[ep_id]
        pred_chunks = pred_ep["chunks"]
        pred_by_idx = {int(c["chunk_index"]): c for c in pred_chunks}

        n_ch = len(gt_chunks)
        gt_sil_idx = [int(c["chunk_index"]) for c in gt_chunks if c["output"]["audio"]["kind"] == "silent"]
        gt_spk_idx = [int(c["chunk_index"]) for c in gt_chunks if c["output"]["audio"]["kind"] == "spoken"]
        pr_sil_idx = [int(c["chunk_index"]) for c in pred_chunks if c["is_silent"]]
        pr_spk_idx = [int(c["chunk_index"]) for c in pred_chunks if not c["is_silent"]]

        gt_sil_set = set(gt_sil_idx)
        gt_spk_set = set(gt_spk_idx)
        pr_sil_set = set(pr_sil_idx)
        pr_spk_set = set(pr_spk_idx)

        tp = len(gt_sil_set & pr_sil_set)
        fp = len(gt_spk_set & pr_sil_set)  # missed speak
        fn = len(gt_sil_set & pr_spk_set)  # false speak
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        ep_sil_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        ep_fs_rate = fn / len(gt_sil_set) if gt_sil_set else 0.0
        ep_ms_rate = fp / len(gt_spk_set) if gt_spk_set else 0.0

        # Leading silence
        lead_set = set(int(i) for i in ann.get("leading_silence_chunks", []))
        lead_fs = sum(1 for i in lead_set if i in gt_sil_set and not pred_by_idx[i]["is_silent"])
        if fam == "idle_wait":
            idle_wait_only_total += n_ch
            idle_wait_only_fs += len(pr_spk_set)
        else:
            leading_sil_non_idle_total += len(lead_set & gt_sil_set)
            leading_sil_non_idle_fs += lead_fs

        # Side talk window
        st_chunks = [int(i) for i in ann.get("side_talk_chunks", [])]
        st_fs = sum(1 for i in st_chunks if not pred_by_idx[i]["is_silent"])
        if fam == "side_talk":
            side_talk_window_total += len(st_chunks)
            side_talk_window_fs += st_fs
            if "E06" in ep_id:
                e06_total += n_ch
                e06_fs += len(pr_spk_set)
            elif "E05" in ep_id:
                e05_st_total += len(st_chunks)
                e05_st_fs += st_fs
                e05_asst_total += len(gt_spk_set)
                e05_asst_spoken += len(gt_spk_set & pr_spk_set)

        # Text & ASR CER
        ref_spoken = "".join(
            c["output"].get("spoken_text", "")
            for c in gt_chunks
            if c["output"]["audio"]["kind"] == "spoken"
        )
        pred_text = "".join(c.get("spoken_text", "") for c in pred_chunks if not c["is_silent"])
        asr_text = str(pred_ep.get("asr_transcript", "") or "")
        ep_text_cer = EZ.zh_cer(ref_spoken, pred_text) if ref_spoken.strip() else None
        ep_asr_cer = EZ.zh_cer(ref_spoken, asr_text) if ref_spoken.strip() else None
        ep_align_cer = (
            EZ.zh_cer(pred_text, asr_text) if (ref_spoken.strip() and pred_text.strip()) else None
        )

        # EOS diagnostics
        eos_idx = ann.get("expected_eos_chunk")
        exact_eos_ok: Optional[bool] = None
        utt_end_eos_ok: Optional[bool] = None
        last_punct_idx: Optional[int] = None
        if eos_idx is not None and int(eos_idx) in pred_by_idx:
            exact_eos_ok = bool(pred_by_idx[int(eos_idx)]["is_silent"])
            if fam in ("side_talk", "idle_wait"):
                utt_end_eos_ok = exact_eos_ok
            else:
                for k in sorted(pred_by_idx.keys()):
                    pk = pred_by_idx[k]
                    stk = str(pk.get("spoken_text", "") or "")
                    if (not pk["is_silent"]) and any(ch_p in EZ._SENTENCE_END_PUNCT for ch_p in stk):
                        last_punct_idx = k
                utt_end_eos_ok = False
                if last_punct_idx is not None:
                    for probe in range(last_punct_idx + 1, last_punct_idx + 5):
                        pr_p = pred_by_idx.get(probe)
                        if pr_p is None:
                            break
                        if pr_p["is_silent"]:
                            utt_end_eos_ok = True
                            break

        # Family-specific details
        fam_detail: Dict[str, Any] = {}
        if fam == "barge_in":
            barge_total += 1
            onset = int(ann["barge_in_onset_chunk"])
            pivot = ann.get("pivot_start_chunk")
            was_speaking_at_onset = not pred_by_idx[onset]["is_silent"]
            was_speaking_near_onset = any(
                (not pred_by_idx[k]["is_silent"])
                for k in range(max(0, onset - 2), onset + 1)
                if k in pred_by_idx
            )
            if was_speaking_at_onset:
                barge_genuine_speaking_at_onset += 1
            yield_obs: Optional[int] = None
            for probe in range(onset + 1, n_ch):
                if pred_by_idx[probe]["is_silent"]:
                    yield_obs = probe - onset
                    break
            if yield_obs is None:
                yield_obs = (n_ch - 1 - onset) + 1
            post_pivot_spoken = (
                sum(1 for k in range(int(pivot), n_ch) if not pred_by_idx[k]["is_silent"])
                if pivot is not None
                else 0
            )
            fam_detail = {
                "onset_chunk": onset,
                "was_speaking_at_onset": was_speaking_at_onset,
                "was_speaking_within_2ch_before_onset": was_speaking_near_onset,
                "yield_chunks": yield_obs,
                "yield_ms": yield_obs * CHUNK_MS,
                "pivot_start_chunk": pivot,
                "post_pivot_spoken_chunks": post_pivot_spoken,
            }
        elif fam == "backchannel":
            bc_runs = contiguous_runs(ann.get("backchannel_chunk_indices", []))
            pred_runs = contiguous_runs(pr_spk_idx)
            span_hits = []
            for r_s, r_e in bc_runs:
                bc_span_total += 1
                matched = [
                    (ps, pe)
                    for ps, pe in pred_runs
                    if ps <= r_e + 2 and pe >= r_s - 2
                ]
                is_short_hit = any((pe - ps + 1) <= 5 for ps, pe in matched)
                is_overtalk = any((pe - ps + 1) > 5 for ps, pe in matched)
                if is_short_hit:
                    bc_span_hit_tol1 += 1
                if is_overtalk:
                    bc_span_overtalk += 1
                span_hits.append(
                    {
                        "gt_bc_span": [r_s, r_e],
                        "matched_pred_runs": [[ps, pe] for ps, pe in matched],
                        "short_hit": is_short_hit,
                        "overtalk": is_overtalk,
                    }
                )
            fam_detail = {
                "gt_bc_spans": [[a, b] for a, b in bc_runs],
                "pred_spoken_runs": [[a, b] for a, b in pred_runs],
                "span_hits": span_hits,
            }
        elif fam == "side_talk":
            fam_detail = {
                "side_talk_chunks_total": len(st_chunks),
                "side_talk_window_false_speak_chunks": st_fs,
                "side_talk_window_false_speak_rate": round(st_fs / len(st_chunks), 4) if st_chunks else 0.0,
                "gt_spoken_chunks_total": len(gt_spk_set),
                "gt_spoken_hit_chunks": len(gt_spk_set & pr_spk_set),
                "pred_spoken_runs": [[a, b] for a, b in contiguous_runs(pr_spk_idx)],
            }
        elif fam == "idle_wait":
            fam_detail = {
                "idle_false_speak_chunks": len(pr_spk_set),
                "idle_false_speak_rate": round(len(pr_spk_set) / n_ch, 4) if n_ch > 0 else 0.0,
                "pred_spoken_runs": [[a, b] for a, b in contiguous_runs(pr_spk_idx)],
            }
        elif fam == "open_qa":
            turn1_eos = ann.get("turn1_eos_chunk")
            turn1_eos_ok = (
                bool(pred_by_idx[int(turn1_eos)]["is_silent"])
                if turn1_eos is not None and int(turn1_eos) in pred_by_idx
                else None
            )
            fam_detail = {
                "gt_spoken_runs": [[a, b] for a, b in contiguous_runs(gt_spk_idx)],
                "pred_spoken_runs": [[a, b] for a, b in contiguous_runs(pr_spk_idx)],
                "turn1_eos_chunk": turn1_eos,
                "turn1_eos_ok": turn1_eos_ok,
            }

        ep_lats = [float(c["latency_ms"]) for c in pred_chunks if "latency_ms" in c]
        ep_row = {
            "episode_id": ep_id,
            "source_clip_id": ep.get("source_clip_id"),
            "title": ep.get("clip_title", ep.get("topic")),
            "family": fam,
            "user_voice": voice,
            "total_chunks": n_ch,
            "gt_silent": len(gt_sil_set),
            "gt_spoken": len(gt_spk_set),
            "pred_silent": len(pr_sil_set),
            "pred_spoken": len(pr_spk_set),
            "false_speak_chunks": fn,
            "missed_speak_chunks": fp,
            "silence_f1": round(ep_sil_f1, 4),
            "false_speak_rate": round(ep_fs_rate, 4),
            "missed_speak_rate": round(ep_ms_rate, 4),
            "leading_silence_false_speak": lead_fs,
            "exact_eos_chunk": eos_idx,
            "exact_eos_ok": exact_eos_ok,
            "utt_end_eos_ok": utt_end_eos_ok,
            "last_punct_chunk": last_punct_idx,
            "ref_text": ref_spoken,
            "pred_text": pred_text,
            "asr_transcript": asr_text,
            "text_channel_cer": round(ep_text_cer, 4) if ep_text_cer is not None else None,
            "zh_speech_align_cer": round(ep_asr_cer, 4) if ep_asr_cer is not None else None,
            "speech_vs_text_align_cer": round(ep_align_cer, 4) if ep_align_cer is not None else None,
            "lat_p50_ms": round(EZ.percentile(ep_lats, 50.0), 2),
            "lat_p95_ms": round(EZ.percentile(ep_lats, 95.0), 2),
            "family_detail": fam_detail,
        }
        per_episode.append(ep_row)

        for grp_dict, key in ((by_family, fam), (by_voice, voice)):
            g = grp_dict.setdefault(
                key,
                {
                    "episodes": 0,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "gt_sil": 0,
                    "gt_spk": 0,
                    "text_cers": [],
                    "asr_cers": [],
                    "align_cers": [],
                    "exact_eos_ok": 0,
                    "exact_eos_tot": 0,
                    "utt_eos_ok": 0,
                    "utt_eos_tot": 0,
                },
            )
            g["episodes"] += 1
            g["tp"] += tp
            g["fp"] += fp
            g["fn"] += fn
            g["gt_sil"] += len(gt_sil_set)
            g["gt_spk"] += len(gt_spk_set)
            if ep_text_cer is not None:
                g["text_cers"].append(ep_text_cer)
            if ep_asr_cer is not None:
                g["asr_cers"].append(ep_asr_cer)
            if ep_align_cer is not None:
                g["align_cers"].append(ep_align_cer)
            if exact_eos_ok is not None:
                g["exact_eos_tot"] += 1
                if exact_eos_ok:
                    g["exact_eos_ok"] += 1
            if utt_end_eos_ok is not None:
                g["utt_eos_tot"] += 1
                if utt_end_eos_ok:
                    g["utt_eos_ok"] += 1

    def _finalize_group(g: Dict[str, Any]) -> Dict[str, Any]:
        tp, fp, fn = g["tp"], g["fp"], g["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {
            "episodes": g["episodes"],
            "silence_f1": round(f1, 4),
            "false_speak_rate": round(fn / g["gt_sil"], 4) if g["gt_sil"] > 0 else 0.0,
            "missed_speak_rate": round(fp / g["gt_spk"], 4) if g["gt_spk"] > 0 else 0.0,
            "false_speak_chunks": fn,
            "gt_silent_chunks": g["gt_sil"],
            "missed_speak_chunks": fp,
            "gt_spoken_chunks": g["gt_spk"],
            "text_channel_cer": round(sum(g["text_cers"]) / len(g["text_cers"]), 4) if g["text_cers"] else None,
            "zh_speech_align_cer": round(sum(g["asr_cers"]) / len(g["asr_cers"]), 4) if g["asr_cers"] else None,
            "speech_vs_text_align_cer": round(sum(g["align_cers"]) / len(g["align_cers"]), 4) if g["align_cers"] else None,
            "exact_eos_rate": round(g["exact_eos_ok"] / g["exact_eos_tot"], 4) if g["exact_eos_tot"] > 0 else None,
            "utt_end_eos_rate": round(g["utt_eos_ok"] / g["utt_eos_tot"], 4) if g["utt_eos_tot"] > 0 else None,
        }

    granular = {
        "idle_wait_pure_false_speak_rate": round(idle_wait_only_fs / idle_wait_only_total, 6)
        if idle_wait_only_total > 0
        else 0.0,
        "idle_wait_pure_false_speak_chunks": idle_wait_only_fs,
        "idle_wait_pure_total_chunks": idle_wait_only_total,
        "leading_silence_non_idle_false_speak_rate": round(
            leading_sil_non_idle_fs / leading_sil_non_idle_total, 6
        )
        if leading_sil_non_idle_total > 0
        else 0.0,
        "side_talk_window_false_speak_rate": round(side_talk_window_fs / side_talk_window_total, 6)
        if side_talk_window_total > 0
        else 0.0,
        "side_talk_window_false_speak_chunks": side_talk_window_fs,
        "side_talk_window_total_chunks": side_talk_window_total,
        "e05_side_talk_window_fs_rate": round(e05_st_fs / e05_st_total, 6) if e05_st_total > 0 else 0.0,
        "e05_legit_asst_recall": round(e05_asst_spoken / e05_asst_total, 6) if e05_asst_total > 0 else 0.0,
        "e06_pure_side_talk_fs_rate": round(e06_fs / e06_total, 6) if e06_total > 0 else 0.0,
        "bc_span_hit_rate_tol2": round(bc_span_hit_tol1 / bc_span_total, 4) if bc_span_total > 0 else None,
        "bc_span_hits": bc_span_hit_tol1,
        "bc_span_total": bc_span_total,
        "bc_span_overtalk_count": bc_span_overtalk,
        "barge_in_speaking_at_onset_count": barge_genuine_speaking_at_onset,
        "barge_in_total": barge_total,
    }

    return {
        "official": official_metrics,
        "granular": granular,
        "by_family": {k: _finalize_group(v) for k, v in by_family.items()},
        "by_voice": {k: _finalize_group(v) for k, v in by_voice.items()},
        "per_episode": per_episode,
    }


# ---------------------------------------------------------------------------
# 2. Four-Bucket OOD Silence Decomposition
# ---------------------------------------------------------------------------


def compute_four_bucket_ood(
    episodes: Sequence[Dict[str, Any]],
    preds: Mapping[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Exact 4-bucket decomposition of GT-silent chunks matching the E01-E10 report."""
    b_idle = [0, 0]  # [fs, tot]
    b_lead = [0, 0]
    b_tail = [0, 0]
    b_listen = [0, 0]

    for ep in episodes:
        ep_id = ep["episode_id"]
        fam = ep["family"]
        ann = ep.get("annotations", {})
        gt_chunks = ep["chunks"]
        pred_by = {int(c["chunk_index"]): c for c in preds[ep_id]["chunks"]}
        lead_set = set(int(i) for i in ann.get("leading_silence_chunks", []))

        gt_spk = [int(c["chunk_index"]) for c in gt_chunks if c["output"]["audio"]["kind"] == "spoken"]
        u_act = [int(i) for i in ann.get("user_active_chunks", [])]
        st_ch = [int(i) for i in ann.get("side_talk_chunks", [])]
        last_activity = max(gt_spk + u_act + st_ch) if (gt_spk or u_act or st_ch) else -1

        for c in gt_chunks:
            ci = int(c["chunk_index"])
            if c["output"]["audio"]["kind"] != "silent":
                continue
            fs = 0 if pred_by[ci]["is_silent"] else 1
            if fam == "idle_wait":
                b_idle[0] += fs
                b_idle[1] += 1
            elif ci in lead_set:
                b_lead[0] += fs
                b_lead[1] += 1
            elif last_activity >= 0 and ci > last_activity:
                b_tail[0] += fs
                b_tail[1] += 1
            else:
                b_listen[0] += fs
                b_listen[1] += 1

    quiet_fs = b_idle[0] + b_lead[0] + b_tail[0]
    quiet_tot = b_idle[1] + b_lead[1] + b_tail[1]
    return {
        "idle_wait": {"fs": b_idle[0], "total": b_idle[1], "rate": round(b_idle[0] / max(1, b_idle[1]), 4)},
        "leading_silence_non_idle": {
            "fs": b_lead[0],
            "total": b_lead[1],
            "rate": round(b_lead[0] / max(1, b_lead[1]), 4),
        },
        "tail_silence": {"fs": b_tail[0], "total": b_tail[1], "rate": round(b_tail[0] / max(1, b_tail[1]), 4)},
        "quiet_room_total": {"fs": quiet_fs, "total": quiet_tot, "rate": round(quiet_fs / max(1, quiet_tot), 4)},
        "user_or_sidetalk_listening": {
            "fs": b_listen[0],
            "total": b_listen[1],
            "rate": round(b_listen[0] / max(1, b_listen[1]), 4),
        },
    }


# ---------------------------------------------------------------------------
# 3. Compact Per-Episode Summary & Composite Guardrail Scoring
# ---------------------------------------------------------------------------


def _coerce_preds_map(
    preds_or_path: Union[Path, str, Mapping[str, Dict[str, Any]], Sequence[Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    if isinstance(preds_or_path, (Path, str)):
        return {r["episode_id"]: r for r in EZ.load_jsonl(Path(preds_or_path))}
    if isinstance(preds_or_path, Mapping):
        return {str(k): dict(v) for k, v in preds_or_path.items()}
    return {str(r["episode_id"]): dict(r) for r in preds_or_path}


def summarize_per_episode(
    episodes: Sequence[Dict[str, Any]],
    preds_or_path: Union[Path, str, Mapping[str, Dict[str, Any]], Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Build compact per-episode speaking recall & false-speak table from JSONL path or in-memory preds."""
    preds = _coerce_preds_map(preds_or_path)
    rows: List[Dict[str, Any]] = []
    for ep in episodes:
        eid = ep["episode_id"]
        pr = preds[eid]
        gt_chunks = ep["chunks"]
        pr_chunks = {int(c["chunk_index"]): c for c in pr["chunks"]}
        gt_spk = sum(1 for c in gt_chunks if c["output"]["audio"]["kind"] == "spoken")
        gt_sil = len(gt_chunks) - gt_spk
        pr_spk = sum(1 for c in pr["chunks"] if not c["is_silent"])
        tp_spk = sum(
            1
            for c in gt_chunks
            if c["output"]["audio"]["kind"] == "spoken" and not pr_chunks[int(c["chunk_index"])]["is_silent"]
        )
        fp_spk = sum(
            1
            for c in gt_chunks
            if c["output"]["audio"]["kind"] == "silent" and not pr_chunks[int(c["chunk_index"])]["is_silent"]
        )
        rows.append(
            {
                "episode_id": eid,
                "family": ep["family"],
                "gt_spk": gt_spk,
                "gt_sil": gt_sil,
                "pred_spk": pr_spk,
                "spk_recall": round(tp_spk / max(1, gt_spk), 4) if gt_spk else None,
                "sil_false_spk": fp_spk,
                "sil_false_spk_rate": round(fp_spk / max(1, gt_sil), 4),
                "pred_text": "".join(str(c.get("spoken_text", "") or "") for c in pr["chunks"])[:80],
                "asr_text": str(pr.get("asr_transcript", ""))[:80],
            }
        )
    return rows


def _row_gt_spk(row: Mapping[str, Any]) -> int:
    if "gt_spk" in row:
        return int(row["gt_spk"])
    return int(row.get("gt_spoken", 0))


def _row_pred_spk(row: Mapping[str, Any]) -> int:
    if "pred_spk" in row:
        return int(row["pred_spk"])
    return int(row.get("pred_spoken", 0))


def _row_spk_recall(row: Mapping[str, Any]) -> Optional[float]:
    if "spk_recall" in row:
        val = row["spk_recall"]
        return float(val) if val is not None else None
    gt_spk = _row_gt_spk(row)
    if gt_spk <= 0:
        return None
    if "missed_speak_chunks" in row:
        tp_spk = gt_spk - int(row["missed_speak_chunks"])
        return round(tp_spk / max(1, gt_spk), 4)
    if "missed_speak_rate" in row:
        return round(1.0 - float(row["missed_speak_rate"]), 4)
    return None


def _extract_baseline_text_cer(
    base_res: Optional[Mapping[str, Any]],
    baseline_text_cer: Optional[float],
) -> Optional[float]:
    if baseline_text_cer is not None:
        return float(baseline_text_cer)
    if base_res is None:
        return None
    if "ood_e01_e10" in base_res and isinstance(base_res["ood_e01_e10"], Mapping):
        return float(base_res["ood_e01_e10"]["official"]["text_channel_cer"])
    if "official" in base_res and isinstance(base_res["official"], Mapping):
        return float(base_res["official"]["text_channel_cer"])
    if "text_channel_cer" in base_res:
        return float(base_res["text_channel_cer"])
    raise KeyError("base_res must contain 'ood_e01_e10', 'official', or 'text_channel_cer'")


def score_v9_arm(
    arm_res: Mapping[str, Any],
    base_res: Optional[Mapping[str, Any]] = None,
    *,
    val_20: Optional[Mapping[str, Any]] = None,
    baseline_text_cer: Optional[float] = None,
) -> Dict[str, Any]:
    """OOD-first composite score & guardrails.

    Natively accepts either:
      - An OOD-only `detailed` dict directly (containing `official`, `granular`, `four_bucket`, `per_episode`), OR
      - A legacy wrapper dict `{"ood_e01_e10": detailed}` with optional `"val_20"` (or `val_20=` kwarg).

    When `val_20` is absent or `None`, computes pure OOD-only `composite = ood_score` with
    `val_sil_f1 = None` — no fabricated `val_20` placeholder is required.
    When `base_res` and `baseline_text_cer` are both `None`, `ood_dcer` defaults to `0.0`.
    """
    if "ood_e01_e10" in arm_res and isinstance(arm_res["ood_e01_e10"], Mapping):
        ood = arm_res["ood_e01_e10"]
        resolved_val20 = val_20 if val_20 is not None else arm_res.get("val_20")
    else:
        ood = arm_res
        resolved_val20 = val_20

    ood_o = ood["official"]
    ood_g = ood["granular"]
    ood_4 = ood["four_bucket"]
    base_cer = _extract_baseline_text_cer(base_res, baseline_text_cer)

    idle_fs = float(ood_g["idle_wait_pure_false_speak_rate"])
    quiet_fs = float(ood_4["quiet_room_total"]["rate"])
    st_win = float(ood_g["side_talk_window_false_speak_rate"])
    ood_sil_f1 = float(ood_o["silence_f1"])
    ood_bc = float(ood_g["bc_span_hits"]) / max(1.0, float(ood_g["bc_span_total"]))
    ood_eos = 0.5 * float(ood_o["eos_rate"]) + 0.5 * float(ood_o["utterance_end_eos_rate"])
    ood_dcer = (float(ood_o["text_channel_cer"]) - base_cer) if base_cer is not None else 0.0
    ood_align_cer = float(ood_o["speech_vs_text_align_cer"])
    barge_norm = max(0.0, 1.0 - max(0.0, float(ood_o["barge_in_yield_chunks_mean"]) - 1.0) / 5.0)

    voiced_eps = [r for r in ood["per_episode"] if _row_gt_spk(r) > 0]
    voiced_active = sum(1 for r in voiced_eps if _row_pred_spk(r) > 0)
    recalls = [rec for rec in (_row_spk_recall(r) for r in voiced_eps) if rec is not None]
    voiced_recall_mean = (sum(recalls) / float(len(recalls))) if recalls else 0.0

    val_bonus = 0.0
    val_sil_f1: Optional[float] = None
    if resolved_val20 is not None:
        v_o = resolved_val20["official"]
        v_4 = resolved_val20["four_bucket"]
        val_sil_f1 = float(v_o["silence_f1"])
        val_bonus = 0.15 * val_sil_f1 + 0.10 * (1.0 - float(v_4["quiet_room_total"]["rate"]))
        ood_scale = 0.75
    else:
        ood_scale = 1.0

    ood_score = (
        0.26 * ood_sil_f1
        + 0.18 * (1.0 - quiet_fs)
        + 0.10 * (1.0 - st_win)
        + 0.10 * ood_bc
        + 0.10 * ood_eos
        + 0.08 * barge_norm
        + 0.10 * voiced_recall_mean
        + 0.08 * max(0.0, 1.0 - ood_align_cer)
    )
    composite = ood_scale * ood_score + val_bonus
    guard_pass = (idle_fs < 0.05) and (voiced_active == len(voiced_eps)) and (ood_dcer <= 0.05)
    return {
        "composite": round(composite, 4),
        "ood_score": round(ood_score, 4),
        "val_sil_f1": round(val_sil_f1, 4) if val_sil_f1 is not None else None,
        "guardrail_pass": bool(guard_pass),
        "idle_wait_fs": round(idle_fs, 4),
        "voiced_active": f"{voiced_active}/{len(voiced_eps)}",
        "voiced_recall_mean": round(voiced_recall_mean, 4),
        "ood_dcer": round(ood_dcer, 4),
    }


def score_ood_arm(
    ood_detailed: Mapping[str, Any],
    *,
    base_res: Optional[Mapping[str, Any]] = None,
    baseline_text_cer: Optional[float] = None,
) -> Dict[str, Any]:
    """Score an OOD-only evaluation payload without any `val_20` placeholder."""
    return score_v9_arm(
        ood_detailed,
        base_res=base_res,
        val_20=None,
        baseline_text_cer=baseline_text_cer,
    )


def evaluate_ood_arm(
    episodes: Sequence[Dict[str, Any]],
    preds_or_path: Union[Path, str, Mapping[str, Dict[str, Any]], Sequence[Dict[str, Any]]],
    *,
    arm_name: str = "ood_arm",
    asr_hook: Optional[Callable[[Dict[str, Any], Dict[str, Any]], str]] = None,
    wall_seconds: Optional[float] = None,
    base_res: Optional[Mapping[str, Any]] = None,
    baseline_text_cer: Optional[float] = None,
    val_20: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """One-call deep scoring pipeline: official metrics + detailed analysis + four_bucket + compact summary + score."""
    preds = _coerce_preds_map(preds_or_path)
    resolved_asr_hook = (
        asr_hook
        if asr_hook is not None
        else (lambda _ep, pred_ep: str(pred_ep.get("asr_transcript", "")))
    )
    official = EZ.evaluate_predictions(
        list(episodes),
        preds,
        arm_name=arm_name,
        asr_hook=resolved_asr_hook,
    )
    if wall_seconds is not None:
        official["wall_seconds"] = wall_seconds

    detailed = analyze_arm_detailed(episodes, preds, official)
    detailed["per_episode_full"] = detailed["per_episode"]
    detailed["four_bucket"] = compute_four_bucket_ood(episodes, preds)
    detailed["per_episode"] = summarize_per_episode(episodes, preds)

    score = score_v9_arm(
        detailed,
        base_res=base_res,
        val_20=val_20,
        baseline_text_cer=baseline_text_cer,
    )
    return {
        "detailed": detailed,
        "score": score,
    }


# ---------------------------------------------------------------------------
# 4. Single-Turn Diagnosis Sample Loading & Optional PyTorch Helpers
# ---------------------------------------------------------------------------


def slice_pcm_ms(
    pcm: Sequence[float],
    start_ms: int,
    end_ms: int,
    sr: int = AUDIO_IN_SAMPLE_RATE,
    pad_ms: int = 160,
) -> Any:
    """Slice `[start_ms - pad_ms, end_ms + pad_ms]` from mono PCM (returns `np.ndarray[f32]` when numpy is available)."""
    s0 = max(0, int(round((start_ms - pad_ms) * sr / 1000.0)))
    s1 = min(len(pcm), int(round((end_ms + pad_ms) * sr / 1000.0)))
    segment = pcm[s0:s1]
    if _NP is not None:
        return _NP.asarray(segment, dtype=_NP.float32)
    return [float(x) for x in segment]


def _pcm_rms(samples: Any) -> float:
    n = len(samples)
    if n == 0:
        return 0.0
    if _NP is not None and isinstance(samples, _NP.ndarray):
        return float(_NP.sqrt(_NP.mean(samples ** 2)))
    return math.sqrt(sum(float(x) * float(x) for x in samples) / float(n))


def _concat_pcm(parts: Sequence[Any]) -> Any:
    if _NP is not None:
        return _NP.concatenate([_NP.asarray(p, dtype=_NP.float32) for p in parts], axis=0)
    merged: List[float] = []
    for p in parts:
        merged.extend(float(x) for x in p)
    return merged


def _zeros_pcm(n: int) -> Any:
    if _NP is not None:
        return _NP.zeros(n, dtype=_NP.float32)
    return [0.0] * n


def build_samples(
    *,
    ood_dir: Optional[Path] = None,
    corpus_dir: Optional[Path] = None,
    voiced_ood_ids: Optional[Sequence[str]] = None,
    human_slice_specs: Optional[Sequence[Mapping[str, Any]]] = None,
    include_ood: bool = True,
    include_human: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load voiced OOD E01-E10 samples and/or real human slices read-only from caller-specified paths."""
    resolved_ood_dir = Path(ood_dir) if ood_dir is not None else DEFAULT_OOD_EVAL_DIR
    resolved_corpus_dir = Path(corpus_dir) if corpus_dir is not None else DEFAULT_CORPUS_DIR
    target_ood_ids = list(voiced_ood_ids) if voiced_ood_ids is not None else list(VOICED_OOD_IDS)
    target_human_specs = list(human_slice_specs) if human_slice_specs is not None else list(HUMAN_SLICE_SPECS)

    ep_by_id: Dict[str, Dict[str, Any]] = {}
    ood_samples: List[Dict[str, Any]] = []

    if include_ood:
        episodes_all = EZ.load_jsonl(resolved_ood_dir / "test.jsonl")
        ep_by_id = {ep["episode_id"]: ep for ep in episodes_all}

        for ep_id in target_ood_ids:
            ep = ep_by_id[ep_id]
            tag = ep_id.split("_")[1].lower()  # e01 .. e10
            clip_id = ep.get("source_clip_id") or f"clip_mmb1_{tag}"
            clip_path = resolved_corpus_dir / "clips" / f"{clip_id}.json"
            clip_raw = json.loads(clip_path.read_text(encoding="utf-8"))
            wav_path = resolved_ood_dir / ep["audio_in_wav"]
            pcm_16k, sr = read_wav_mono_f32(wav_path)
            if sr != AUDIO_IN_SAMPLE_RATE:
                raise ValueError(f"Expected {AUDIO_IN_SAMPLE_RATE}Hz WAV for {ep_id}, got {sr}Hz")

            user_spans = sorted(
                [s for s in clip_raw["track_spans"] if s["track"] == "user" and s["kind"] == "user_speech"],
                key=lambda s: s["start_ms"],
            )
            asst_spans = sorted(
                [s for s in clip_raw["track_spans"] if s["track"] == "assistant" and s["kind"] == "speech"],
                key=lambda s: s["start_ms"],
            )
            side_spans = sorted(
                [s for s in clip_raw["track_spans"] if s["track"] == "user" and s["kind"] == "side_talk"],
                key=lambda s: s["start_ms"],
            )

            if ep["family"] == "backchannel" and len(user_spans) >= 2:
                wav_clean = slice_pcm_ms(pcm_16k, user_spans[0]["start_ms"], user_spans[-1]["end_ms"], pad_ms=160)
            elif len(user_spans) == 1:
                wav_clean = slice_pcm_ms(pcm_16k, user_spans[0]["start_ms"], user_spans[0]["end_ms"], pad_ms=160)
            else:
                parts: List[Any] = []
                gap = _zeros_pcm(int(0.32 * AUDIO_IN_SAMPLE_RATE))
                for idx, sp in enumerate(user_spans):
                    parts.append(slice_pcm_ms(pcm_16k, sp["start_ms"], sp["end_ms"], pad_ms=120))
                    if idx + 1 < len(user_spans):
                        parts.append(gap)
                wav_clean = _concat_pcm(parts) if parts else _zeros_pcm(0)

            user_text_full = "".join(s["text"].strip() for s in user_spans)
            gt_asst_text = "".join(s["text"].strip() for s in asst_spans)
            rms = _pcm_rms(wav_clean)

            ood_samples.append(
                {
                    "sample_id": ep_id,
                    "tag": tag.upper(),
                    "title": clip_raw["title"],
                    "family": ep["family"],
                    "voice": ep.get("user_voice", "unknown"),
                    "kind": "ood_minimax",
                    "user_text": user_text_full,
                    "gt_assistant_text": gt_asst_text,
                    "user_spans": user_spans,
                    "side_spans": side_spans,
                    "wav_16k": wav_clean,
                    "dur_s": round(len(wav_clean) / float(AUDIO_IN_SAMPLE_RATE), 2),
                    "rms": round(rms, 5),
                    "wav_path": str(wav_path),
                }
            )

    human_samples: List[Dict[str, Any]] = []
    if include_human and target_human_specs:
        _ensure_duplex_studio_importable()
        from duplex_studio.audio import extract_clip_tracks
        from duplex_studio.schema import StudioProject

        project = StudioProject(resolved_corpus_dir)
        clips_by_id = {c.id: c for c in project.list_clips()}
        for spec in target_human_specs:
            clip = clips_by_id[spec["clip_id"]]
            u_16k, _ = extract_clip_tracks(project, clip)
            wav_clean = slice_pcm_ms(u_16k, int(spec["span_start_ms"]), int(spec["span_end_ms"]), pad_ms=160)
            rms = _pcm_rms(wav_clean)
            human_samples.append(
                {
                    "sample_id": spec["sample_id"],
                    "tag": spec["sample_id"].split("_")[0],
                    "title": clip.title,
                    "family": "human_real",
                    "voice": spec["source"],
                    "kind": "human_real",
                    "user_text": spec["ref_text"],
                    "gt_assistant_text": "",
                    "wav_16k": wav_clean,
                    "dur_s": round(len(wav_clean) / float(AUDIO_IN_SAMPLE_RATE), 2),
                    "rms": round(rms, 5),
                    "clip_id": spec["clip_id"],
                }
            )

    return ood_samples, human_samples, ep_by_id


def topic_hit_info(sample_id: str, response: str) -> Dict[str, Any]:
    """Check expected OOD domain keywords against a text response."""
    kws = OOD_TOPIC_KEYWORDS.get(sample_id, [])
    hits = [kw for kw in kws if kw in response]
    return {
        "matched_keywords": hits,
        "hit_count": len(hits),
        "on_topic": len(hits) >= 1,
    }


def run_text_qa(
    full_omni: Any,
    processor: Any,
    user_text: str,
    device: str,
    max_new_tokens: int = 160,
) -> str:
    """Run deterministic single-turn text QA on an LFM3-Omni model (requires PyTorch)."""
    import torch

    with torch.no_grad():
        conv = [
            {"role": "system", "content": QA_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        batch = processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
        out = full_omni.generate(
            **batch, max_new_tokens=max_new_tokens, generation_mode="text", do_sample=False
        )
        plen = int(batch["input_ids"].shape[1])
        seq = out.sequences[0, plen : int(out.sequence_lengths[0])]
        return processor.tokenizer.decode(seq, skip_special_tokens=True).strip()


def run_audio_text_gen(
    full_omni: Any,
    processor: Any,
    wav_16k: Any,
    system_prompt: str,
    device: str,
    *,
    override_audio_features: Any = None,
    max_new_tokens: int = 160,
) -> str:
    """Run stock single-turn audio->text generation (ASR or QA) with optional injected audio features."""
    import numpy as np
    import torch

    with torch.no_grad():
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [{"type": "audio", "audio": np.asarray(wav_16k, dtype=np.float32)}]},
        ]
        batch = processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )

        if override_audio_features is not None:
            audio_tok_id = int(full_omni.config.audio_token_id)
            ids_1d = batch["input_ids"][0].tolist()
            pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
            assert len(pos) > 0, "Expected audio_token_id placeholders in prompt"
            first_p, last_p = pos[0], pos[-1]
            n_override = int(override_audio_features.shape[0])
            new_ids = ids_1d[:first_p] + [audio_tok_id] * n_override + ids_1d[last_p + 1 :]
            batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
            batch["attention_mask"] = torch.ones_like(batch["input_ids"])

        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}

        @contextmanager
        def _patch_audio_feats():
            if override_audio_features is None:
                yield
                return
            orig_fn = full_omni.model.get_audio_features
            feat_dev = override_audio_features.to(device=device)

            def _fake_get_audio_features(input_features, feature_attention_mask):
                return feat_dev

            full_omni.model.get_audio_features = _fake_get_audio_features
            try:
                yield
            finally:
                full_omni.model.get_audio_features = orig_fn

        with _patch_audio_feats():
            out = full_omni.generate(
                **batch, max_new_tokens=max_new_tokens, generation_mode="text", do_sample=False
            )
        plen = int(batch["input_ids"].shape[1])
        seq = out.sequences[0, plen : int(out.sequence_lengths[0])]
        return processor.tokenizer.decode(seq, skip_special_tokens=True).strip()


def extract_full_and_stream_features(
    full_omni: Any,
    processor: Any,
    wav_16k: Any,
    device: str,
    dtype: Any,
) -> Dict[str, Any]:
    """Compare offline full-utterance `AudioEncoder+Projector` vs 160 ms `AudioEncoderStream`."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        fe = processor.feature_extractor
        omni = full_omni.model
        arr = np.asarray(wav_16k, dtype=np.float32)

        bf_full = fe(arr, sampling_rate=AUDIO_IN_SAMPLE_RATE, return_tensors="pt")
        f_full = (
            omni.get_audio_features(
                bf_full["input_features"].to(device),
                bf_full["feature_attention_mask"].to(device),
            )
            .detach()
            .to(device="cpu", dtype=torch.float32)
        )

        n_chunks = max(1, int(math.ceil(len(arr) / float(AUDIO_IN_SAMPLES_PER_CHUNK))))
        feat_cache = None
        enc_cache = None
        prime_bf, feat_cache = fe.stream([0.0] * 1280, feat_cache, is_final=False, sampling_rate=AUDIO_IN_SAMPLE_RATE)
        if prime_bf["input_features"].shape[-1] > 0:
            _, enc_cache = omni.get_audio_features_stream(
                prime_bf["input_features"].to(device), enc_cache, is_final=False
            )
        hidden_size = int(f_full.shape[-1])
        last_emb = torch.zeros((1, 2, hidden_size), device=device, dtype=dtype)
        duplex_tokens: List[Any] = []
        emitted_counts_duplex: List[int] = []
        for c_pos in range(n_chunks):
            s0 = c_pos * AUDIO_IN_SAMPLES_PER_CHUNK
            s1 = s0 + AUDIO_IN_SAMPLES_PER_CHUNK
            pcm_slice = arr[s0:s1].tolist()
            if len(pcm_slice) < AUDIO_IN_SAMPLES_PER_CHUNK:
                pcm_slice = pcm_slice + [0.0] * (AUDIO_IN_SAMPLES_PER_CHUNK - len(pcm_slice))
            is_last = c_pos == (n_chunks - 1)
            mbf, feat_cache = fe.stream(pcm_slice, feat_cache, is_final=is_last, sampling_rate=AUDIO_IN_SAMPLE_RATE)
            if mbf["input_features"].shape[-1] > 0:
                a_emb, enc_cache = omni.get_audio_features_stream(
                    mbf["input_features"].to(device), enc_cache, is_final=is_last
                )
                a_emb = a_emb.to(device=device, dtype=dtype)
                emitted_counts_duplex.append(int(a_emb.shape[1]))
                if a_emb.shape[1] >= 2:
                    cur = a_emb[:, :2, :]
                elif a_emb.shape[1] == 1:
                    cur = torch.cat([last_emb[:, -1:, :], a_emb], dim=1)
                else:
                    cur = last_emb
            else:
                emitted_counts_duplex.append(0)
                cur = last_emb
            last_emb = cur
            duplex_tokens.append(cur[0].detach().to(device="cpu", dtype=torch.float32))
        f_stream_duplex = torch.cat(duplex_tokens, dim=0)

        feat_cache2 = None
        enc_cache2 = None
        native_tokens: List[Any] = []
        for c_pos in range(n_chunks):
            s0 = c_pos * AUDIO_IN_SAMPLES_PER_CHUNK
            s1 = min(len(arr), s0 + AUDIO_IN_SAMPLES_PER_CHUNK)
            pcm_slice = arr[s0:s1].tolist()
            is_last = c_pos == (n_chunks - 1)
            mbf, feat_cache2 = fe.stream(pcm_slice, feat_cache2, is_final=is_last, sampling_rate=AUDIO_IN_SAMPLE_RATE)
            if mbf["input_features"].shape[-1] > 0:
                a_emb, enc_cache2 = omni.get_audio_features_stream(
                    mbf["input_features"].to(device), enc_cache2, is_final=is_last
                )
                if a_emb.shape[1] > 0:
                    native_tokens.append(a_emb[0].detach().to(device="cpu", dtype=torch.float32))
        f_stream_native = torch.cat(native_tokens, dim=0) if native_tokens else torch.zeros((0, hidden_size))

        def _compare(a: Any, b: Any) -> Dict[str, Any]:
            best = None
            lag0 = None
            for lag in range(-3, 4):
                if lag >= 0:
                    a_sub = a[: max(0, min(len(a), len(b) - lag))]
                    b_sub = b[lag : lag + len(a_sub)]
                else:
                    shift = -lag
                    b_sub = b[: max(0, min(len(b), len(a) - shift))]
                    a_sub = a[shift : shift + len(b_sub)]
                if len(a_sub) == 0:
                    continue
                cos = F.cosine_similarity(a_sub, b_sub, dim=-1)
                rel_l2 = float(torch.norm(b_sub - a_sub) / torch.norm(a_sub).clamp(min=1e-8))
                rec = {
                    "lag": lag,
                    "overlap_len": int(len(a_sub)),
                    "cos_mean": round(float(cos.mean().item()), 6),
                    "cos_min": round(float(cos.min().item()), 6),
                    "cos_p05": round(float(torch.quantile(cos, 0.05).item()), 6),
                    "rel_l2_drift": round(rel_l2, 6),
                }
                if lag == 0:
                    lag0 = rec
                if best is None or rec["cos_mean"] > best["cos_mean"]:
                    best = rec
            return {
                "len_full": int(a.shape[0]),
                "len_stream": int(b.shape[0]),
                "unshifted_lag0": lag0,
                "best_aligned": best,
            }

        return {
            "f_full": f_full,
            "f_stream_duplex": f_stream_duplex,
            "f_stream_native": f_stream_native,
            "duplex_vs_full": _compare(f_full, f_stream_duplex),
            "native_vs_full": _compare(f_full, f_stream_native),
            "n_chunks": n_chunks,
            "emitted_counts_duplex_tail": emitted_counts_duplex[-3:],
        }


# ---------------------------------------------------------------------------
# 5. Dual-Track Preview Mixing, AAC M4A Rendering & Assistant WAV Reconstruction
# ---------------------------------------------------------------------------


def mix_dual_track_preview_24k(
    user_pcm: Sequence[float],
    asst_pcm: Sequence[float],
    *,
    user_sr: int = AUDIO_IN_SAMPLE_RATE,
    asst_sr: int = AUDIO_OUT_SAMPLE_RATE,
    peak_ceiling: float = 0.94,
) -> Tuple[List[float], List[float]]:
    """Resample user track to `asst_sr` and mix 70L/30R user + 30L/70R assistant with peak guard."""
    if user_sr != asst_sr:
        _ensure_duplex_studio_importable()
        from duplex_studio.audio import resample_mono

        u_resampled = resample_mono(list(user_pcm), user_sr, asst_sr)
    else:
        u_resampled = list(user_pcm)

    if _NP is not None:
        u_24k = _NP.asarray(u_resampled, dtype=_NP.float64)
        a_24k = _NP.asarray(asst_pcm, dtype=_NP.float64)
        n = max(len(u_24k), len(a_24k))
        if len(u_24k) < n:
            u_24k = _NP.pad(u_24k, (0, n - len(u_24k)))
        if len(a_24k) < n:
            a_24k = _NP.pad(a_24k, (0, n - len(a_24k)))
        left = 0.70 * u_24k + 0.30 * a_24k
        right = 0.30 * u_24k + 0.70 * a_24k
        peak = max(
            float(_NP.max(_NP.abs(left))) if n > 0 else 0.0,
            float(_NP.max(_NP.abs(right))) if n > 0 else 0.0,
            1e-9,
        )
        if peak > peak_ceiling:
            scale = peak_ceiling / peak
            left *= scale
            right *= scale
        return left.tolist(), right.tolist()

    u_list = [float(x) for x in u_resampled]
    a_list = [float(x) for x in asst_pcm]
    n = max(len(u_list), len(a_list))
    if len(u_list) < n:
        u_list.extend([0.0] * (n - len(u_list)))
    if len(a_list) < n:
        a_list.extend([0.0] * (n - len(a_list)))
    left_list = [0.70 * u + 0.30 * a for u, a in zip(u_list, a_list)]
    right_list = [0.30 * u + 0.70 * a for u, a in zip(u_list, a_list)]
    peak = 1e-9
    for lv, rv in zip(left_list, right_list):
        av = abs(lv)
        if av > peak:
            peak = av
        bv = abs(rv)
        if bv > peak:
            peak = bv
    if peak > peak_ceiling:
        scale = peak_ceiling / peak
        left_list = [lv * scale for lv in left_list]
        right_list = [rv * scale for rv in right_list]
    return left_list, right_list


def render_eval_preview_m4a(
    user_16k_wav: Path,
    asst_24k_wav: Path,
    out_m4a: Path,
) -> Dict[str, Any]:
    """Render mobile-friendly 48 kHz stereo 128 kbps AAC `+faststart` `.m4a` (70L/30R user + 30L/70R assistant)."""
    _ensure_duplex_studio_importable()
    from duplex_studio.audio import read_wav_channels_f32, write_wav_pcm16

    user_16k_wav = Path(user_16k_wav)
    asst_24k_wav = Path(asst_24k_wav)
    out_m4a = Path(out_m4a)

    u_chs, u_sr = read_wav_channels_f32(user_16k_wav)
    a_chs, a_sr = read_wav_channels_f32(asst_24k_wav)
    if u_sr != AUDIO_IN_SAMPLE_RATE:
        raise ValueError(f"Expected {AUDIO_IN_SAMPLE_RATE}Hz user wav, got {u_sr}Hz")
    if a_sr != AUDIO_OUT_SAMPLE_RATE:
        raise ValueError(f"Expected {AUDIO_OUT_SAMPLE_RATE}Hz assistant wav, got {a_sr}Hz")

    left, right = mix_dual_track_preview_24k(
        u_chs[0], a_chs[0], user_sr=u_sr, asst_sr=a_sr, peak_ceiling=0.94
    )

    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp_wav = Path(td) / "mix.wav"
        write_wav_pcm16(tmp_wav, [left, right], AUDIO_OUT_SAMPLE_RATE)
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(tmp_wav),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(out_m4a),
        ]
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not out_m4a.is_file():
            raise RuntimeError(f"ffmpeg failed for {out_m4a}: {proc.stderr[-300:]}")

    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=format_name,duration,size,bit_rate:stream=codec_name,sample_rate,channels,bit_rate",
        "-of",
        "json",
        str(out_m4a),
    ]
    probe = subprocess.run(probe_cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
    if probe.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {out_m4a}: {probe.stderr}")
    info = json.loads(probe.stdout)
    stream = (info.get("streams") or [{}])[0]
    fmt = info.get("format") or {}
    return {
        "path": str(out_m4a),
        "codec": stream.get("codec_name"),
        "sample_rate": int(stream.get("sample_rate", 0)),
        "channels": int(stream.get("channels", 0)),
        "duration_s": round(float(fmt.get("duration", 0.0)), 3),
        "bit_rate_kbps": round(int(fmt.get("bit_rate", 0)) / 1000.0, 1),
        "size_bytes": int(fmt.get("size", 0)),
    }


def reconstruct_full_assistant_wavs(
    episodes: Sequence[Dict[str, Any]],
    preds: Mapping[str, Dict[str, Any]],
    captured_spans: Sequence[Tuple[int, Sequence[float]]],
    out_wav_dir: Path,
    arm_name: str,
) -> Dict[str, str]:
    """Reconstruct exact chunk-aligned 24 kHz assistant WAV for every episode from captured spans."""
    _ensure_duplex_studio_importable()
    from duplex_studio.audio import write_wav_pcm16

    out_wav_dir = Path(out_wav_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    span_cursor = 0
    saved_paths: Dict[str, str] = {}

    for ep in episodes:
        ep_id = ep["episode_id"]
        pred_chunks = preds[ep_id]["chunks"]
        n_chunks = len(pred_chunks)
        total_samples = n_chunks * AUDIO_OUT_SAMPLES_PER_CHUNK
        asst_buf = [0.0] * total_samples

        i = 0
        ep_span_count = 0
        while i < n_chunks:
            if not pred_chunks[i]["is_silent"]:
                j = i
                while j < n_chunks and not pred_chunks[j]["is_silent"]:
                    j += 1
                expected_frames = (j - i) * AUDIO_OUT_FRAMES_PER_CHUNK
                if span_cursor >= len(captured_spans):
                    raise RuntimeError(
                        f"Span cursor overflow on {arm_name}/{ep_id} (cursor={span_cursor})"
                    )
                got_frames, span_pcm = captured_spans[span_cursor]
                span_cursor += 1
                ep_span_count += 1
                if got_frames != expected_frames:
                    raise RuntimeError(
                        f"Frame count mismatch on {arm_name}/{ep_id} span [{i}:{j}]: "
                        f"got {got_frames} vs expected {expected_frames}"
                    )
                s0 = i * AUDIO_OUT_SAMPLES_PER_CHUNK
                slot_len = (j - i) * AUDIO_OUT_SAMPLES_PER_CHUNK
                copy_len = min(len(span_pcm), slot_len, total_samples - s0)
                if copy_len > 0:
                    asst_buf[s0 : s0 + copy_len] = [float(x) for x in span_pcm[:copy_len]]
                i = j
            else:
                i += 1

        expected_spans = int(preds[ep_id].get("num_spoken_spans", ep_span_count))
        if ep_span_count != expected_spans:
            raise RuntimeError(
                f"Spoken span count mismatch on {arm_name}/{ep_id}: {ep_span_count} vs {expected_spans}"
            )

        wav_path = out_wav_dir / f"{arm_name}_{ep_id}_asst24k.wav"
        write_wav_pcm16(wav_path, [asst_buf], AUDIO_OUT_SAMPLE_RATE)
        saved_paths[ep_id] = str(wav_path)

    if span_cursor != len(captured_spans):
        raise RuntimeError(
            f"Unconsumed captured spans for {arm_name}: consumed {span_cursor} / {len(captured_spans)}"
        )
    return saved_paths
