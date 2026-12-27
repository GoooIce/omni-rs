"""BaseRSI Track 84-A: Controllable Chinese Speech Tone Expression Internalization.

Implements #84-A (ADR-0009, BaseRSI Recipe 1) on LFM3-Omni-2B:
  1. Strictly disjoint fit(16) / val(8) / test(16) Chinese tone splits plus
     disjoint unrouted plain-speech retention splits (unrouted_zh_fit/test,
     unrouted_en_fit/test), programmatically asserted zero overlap across splits
     and against docs/eval/chinese-speech-generation-v1.json.
  2. Same-speaker anchoring (`Perform TTS in Chinese using a female voice.`) so
     measured acoustic shifts isolate pure prosody/tone expression rather than
     speaker-gender flips.
  3. Gate 1 outer-loop screening (paired_sign_flip_p + holm_adjust <= 0.05) over
     candidate tones (`gentle` and `emphatic`) using pre-registered observable
     acoustic prosody metrics (F0 median, F0 dispersion, RMS dB, speaking rate,
     spectral centroid, and fit-frozen composite acoustic projection; no mental
     state claims).
  4. Track A1: DepthDecoder 3-layer IN-PLACE SwiGLU neuron rewrite WITH routing-key
     protection (zero extra params, zero hooks, zero FLOPs).
     Track A2: DepthDecoder 3-layer IN-PLACE SwiGLU constant-on ablation.
     Track B:  24-layer LM backbone ReKeyBank (Python-side comparison per #84-A).
     Track C:  Joint LM ReKeyBank + residual DepthDecoder In-Place.
  5. Single-file native `lfm3-omni` weight export (`model.safetensors`) for the
     best Track A model, followed by native Rust Metal `lfm3-omni` 24 kHz WAV
     synthesis, native `r2t2 transcribe` ZH/EN CER check, acoustic verification,
     and an anonymized blind-listening pack.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from basersi_lfm3 import (
    LoopLfm3BaseRsiLab,
    _clear_device_cache,
    holm_adjust,
    paired_sign_flip_p,
)
from basersi_tts_lfm3 import (
    LoopLfm3TtsLab,
    fit_and_apply_dd_voice_inplace,
    fit_and_apply_depth_decoder_inplace,
    fit_lm_tts_rekey,
    restore_depth_decoder_weights,
    tts_canonical_err,
    tts_corpus_canonical_err,
)
from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Cache,
    LoopedLfm3Model,
    encode_omni_inputs_embeds,
)
from train_loop import chunked_sparse_kl, extract_topk_teacher
from train_omni_loop import _eos_ids_from_omni, _suppress_ids_from_omni, speech_depth_retention_loss

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_JSON = REPO_ROOT / "docs/eval/chinese-speech-generation-v1.json"

TONE_SPECS: Dict[str, Dict[str, Any]] = {
    "gentle": {
        "label_zh": "温和舒缓",
        "student_sys": "Perform TTS in Chinese using a female voice. [tone=gentle]",
        "teacher_sys": (
            "Perform TTS in Chinese using a very soft, gentle, tender, calm female voice, "
            "speaking slowly, quietly, and soothingly."
        ),
        "primary_expected_signs": {
            "f0_med_hz": -1.0,
            "rms_db": -1.0,
            "f0_std_st": -1.0,
            "chars_per_s": -1.0,
        },
    },
    "emphatic": {
        "label_zh": "强调有力",
        "student_sys": "Perform TTS in Chinese using a female voice. [tone=emphatic]",
        "teacher_sys": (
            "Perform TTS in Chinese using an energetic, emphatic, lively, expressive female voice "
            "with strong stress, higher pitch, and brisk dynamic delivery."
        ),
        "primary_expected_signs": {
            "f0_med_hz": +1.0,
            "chars_per_s": +1.0,
            "rms_db": +1.0,
        },
    },
}

UNROUTED_ZH_SYS = "Perform TTS in Chinese using a female voice."
UNROUTED_EN_SYS = "Perform TTS in English using a female voice."
FEATURE_KEYS = ("f0_med_hz", "f0_std_st", "rms_db", "chars_per_s", "centroid_hz")


# ---------------------------------------------------------------------------
# Strictly disjoint dataset splits & zero-leakage verification
# ---------------------------------------------------------------------------


def build_tone_splits() -> Dict[str, List[Dict[str, Any]]]:
    zh_fit = [
        "明天上午九点整，我们在三楼会议室讨论新方案。",
        "雨停之后空气变得格外凉爽，远处山坡一片翠绿。",
        "离开实验室前，请确认所有仪器和电源都已关闭。",
        "这本旧笔记里夹着一张泛黄的车票和几片干花。",
        "别着急，把每一步理顺之后，事情很快就会解决。",
        "周末的植物园里人不多，正好适合慢慢走一圈。",
        "请把桌上的文件按日期整理好，放进左侧抽屉里。",
        "这次测试的数据非常稳定，各项指标都达到了预期。",
        "傍晚的风吹过河岸，路灯一盏接一盏亮了起来。",
        "记得带把雨伞，天气预报说下午可能会下阵雨。",
        "新开的社区书店安静整洁，窗边摆着几盆绿植。",
        "大家先休息十分钟，喝口水再继续后面的练习。",
        "这段旋律虽然简单，但听起来让人感到非常安心。",
        "下周二之前需要提交初稿，大家合理安排一下时间。",
        "厨房里飘出刚烤好的面包香味，让人食欲大开。",
        "请仔细核对屏幕上的编号，确认无误后再点提交。",
    ]
    zh_val = [
        "今天下午的阳光很温和，适合到阳台上透透气。",
        "请务必在出发前检查证件和车票是否随身带齐。",
        "不用担心进度落后，我们按计划一步一步推进就行。",
        "这份报告里的核心结论非常清晰，建议立刻采纳。",
        "秋天的湖面平静如镜，倒映着岸边金黄的树叶。",
        "记住把重要资料提前备份到硬盘，防止意外丢失。",
        "夜深人静的时候，听一段轻音乐有助于放松心情。",
        "这次演练配合十分默契，整套流程比上次快了不少。",
    ]
    zh_test = [
        "清晨的薄雾慢慢散去，远处的钟楼露出了清晰的轮廓。",
        "请各位乘客站稳扶好，列车即将进站停车。",
        "别太勉强自己，累了就先靠在椅背上闭目养神一会儿。",
        "这个改进方案效果立竿见影，团队效率整整提升了一倍。",
        "老街巷口那家茶馆依然开着，木门上挂着暖黄的灯笼。",
        "明早七点半大巴准时发车，千万不要错过集合时间。",
        "窗外细雨轻轻敲打玻璃，屋里却显得格外温暖踏实。",
        "新版本已经通过全部核验，可以按预定窗口正式上线。",
        "山谷间吹来阵阵松风，溪水绕过青石一路向东流去。",
        "操作高压设备时必须戴好护具，严禁省略安全检查步骤。",
        "慢慢来没关系，只要方向对了，每一点积累都算数。",
        "刚才那组实测结果彻底打破了记录，值得好好庆祝一下。",
        "午后的咖啡馆里光线柔和，人们轻声交谈着各自的故事。",
        "请把包裹上的收件地址再核对一遍，避免派送出错。",
        "海风带着淡淡的咸味扑面而来，远方的渔船正缓缓归港。",
        "这项技术改造非常关键，我们必须在本月底前全部落地。",
    ]
    unrouted_zh_fit = [
        "春天的公园里百花盛开，空气中弥漫着淡淡的花香。",
        "地铁二号线早高峰客流较大，请提前规划出行路线。",
        "这台打印机的纸盒已经空了，需要补充新的打印纸。",
        "山顶的观景台视野开阔，可以俯瞰整座城市的夜景。",
        "小猫蜷缩在毛毯上睡得正香，呼吸均匀而轻缓。",
        "图书馆闭馆前十五分钟会响起柔和的提示铃声。",
    ]
    unrouted_zh_test = [
        "冬日的暖阳照在红砖墙上，给安静的院子添了几分暖意。",
        "请将可回收垃圾分类投放至楼下对应的蓝色收集箱。",
        "傍晚时分天空染成橘红色，成群的飞鸟掠过湖面上空。",
        "这间教室的隔音效果很好，外面施工的声音几乎听不到。",
        "刚沏好的龙井茶汤色清亮，入口回甘，香气持久。",
        "下个月社区将举办书法展览，欢迎各位居民踊跃报名。",
        "沿着林荫小道一直往前走，拐过弯就能看到运动场入口。",
        "电脑系统更新完成后会自动重启，请提前保存当前文档。",
    ]
    unrouted_en_fit = [
        "The morning ferry crossed the calm harbor under a pale blue sky.",
        "Please double check the shipping address before sealing the box.",
        "Warm light streamed through the tall wooden windows of the hall.",
        "A quiet trail winds along the cedar ridge toward the lookout.",
    ]
    unrouted_en_test = [
        "Fresh rain left tiny droplets shining on the garden leaves.",
        "The evening train departs from platform four right on schedule.",
        "Soft acoustic guitar music floated across the small courtyard.",
        "Please keep the lab doorway clear while equipment is moved.",
        "Golden autumn leaves covered the narrow stone bridge near campus.",
        "Our local bakery opens at six every morning with warm bread.",
        "Clear winter air made the distant snowy peaks look surprisingly close.",
        "Remember to back up your notes before restarting the workstation.",
    ]

    # Programmatic zero-leakage assertion across ALL internal splits & #79 eval set
    all_sets = {
        "zh_fit": zh_fit,
        "zh_val": zh_val,
        "zh_test": zh_test,
        "unrouted_zh_fit": unrouted_zh_fit,
        "unrouted_zh_test": unrouted_zh_test,
        "unrouted_en_fit": unrouted_en_fit,
        "unrouted_en_test": unrouted_en_test,
    }
    seen: Dict[str, str] = {}
    for sname, sents in all_sets.items():
        for txt in sents:
            key = txt.strip()
            if key in seen:
                raise AssertionError(f"Duplicate sentence across splits ({seen[key]} vs {sname}): {key}")
            seen[key] = sname
    if EVAL_JSON.exists():
        ev = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
        reserved = set()
        for bucket in ("dev", "test"):
            for item in ev.get(bucket, []):
                for k in ("prompt", "reference"):
                    if item.get(k):
                        reserved.add(str(item[k]).strip())
        overlap = set(seen.keys()) & reserved
        if overlap:
            raise AssertionError(f"Overlap with {EVAL_JSON}: {overlap}")
        print(
            f"[leak-check] Verified 0 overlap across 7 tone/retention splits ({len(seen)} sentences) "
            f"and {len(reserved)} reserved keys in {EVAL_JSON.name}.",
            flush=True,
        )

    def _pack(prefix: str, sents: Sequence[str], lang: str) -> List[Dict[str, Any]]:
        return [{"id": f"{prefix}_{i:02d}", "lang": lang, "text": t, "spoken": t} for i, t in enumerate(sents)]

    return {
        "fit": _pack("fit", zh_fit, "zh"),
        "val": _pack("val", zh_val, "zh"),
        "test": _pack("test", zh_test, "zh"),
        "unrouted_zh_fit": _pack("uzhf", unrouted_zh_fit, "zh"),
        "unrouted_zh_test": _pack("uzht", unrouted_zh_test, "zh"),
        "unrouted_en_fit": _pack("uenf", unrouted_en_fit, "en"),
        "unrouted_en_test": _pack("uent", unrouted_en_test, "en"),
    }


# ---------------------------------------------------------------------------
# Observable acoustic prosody metrics (24 kHz PCM only, zero mental-state claims)
# ---------------------------------------------------------------------------


def measure_acoustic_prosody(wav_24k: np.ndarray, text_len: int) -> Dict[str, float]:
    w = wav_24k.astype(np.float32)
    sr = 24000
    dur = float(w.size) / sr
    if w.size < 2400:
        return {
            "dur_s": round(dur, 3),
            "voiced_dur_s": round(dur, 3),
            "chars_per_s": 0.0,
            "f0_med_hz": float("nan"),
            "f0_std_st": float("nan"),
            "rms_db": float("nan"),
            "rms_dyn_db": float("nan"),
            "centroid_hz": float("nan"),
        }
    f0, vf, _ = librosa.pyin(w, fmin=80.0, fmax=450.0, sr=sr)
    vals = f0[vf & np.isfinite(f0)]
    if vals.size >= 4:
        f0_med = float(np.median(vals))
        f0_std_st = float(np.std(12.0 * np.log2(vals / f0_med)))
    else:
        f0_med = float("nan")
        f0_std_st = float("nan")

    rms = librosa.feature.rms(y=w, frame_length=1024, hop_length=256)[0]
    mask = rms > float(np.max(rms)) * 0.1
    active = rms[mask]
    if active.size >= 4:
        db = 20.0 * np.log10(np.maximum(active, 1e-6))
        rms_db = float(np.median(db))
        rms_dyn_db = float(np.percentile(db, 90) - np.percentile(db, 10))
        voiced_dur = float(active.size * 256) / sr
    else:
        rms_db = float("nan")
        rms_dyn_db = float("nan")
        voiced_dur = dur

    cent = librosa.feature.spectral_centroid(y=w, sr=sr, n_fft=1024, hop_length=256)[0]
    cent_hz = float(np.median(cent[mask])) if active.size >= 4 else float(np.median(cent))
    return {
        "dur_s": round(dur, 3),
        "voiced_dur_s": round(voiced_dur, 3),
        "chars_per_s": round(text_len / max(voiced_dur, 0.1), 2),
        "f0_med_hz": round(f0_med, 1) if math.isfinite(f0_med) else float("nan"),
        "f0_std_st": round(f0_std_st, 2) if math.isfinite(f0_std_st) else float("nan"),
        "rms_db": round(rms_db, 2) if math.isfinite(rms_db) else float("nan"),
        "rms_dyn_db": round(rms_dyn_db, 2) if math.isfinite(rms_dyn_db) else float("nan"),
        "centroid_hz": round(cent_hz, 1) if math.isfinite(cent_hz) else float("nan"),
    }


def fit_prosody_axis(
    fit_student_rows: Sequence[Dict[str, Any]],
    fit_teacher_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Freeze a unit-norm standardized Teacher-Student acoustic direction strictly on `fit`."""
    means = {}
    stds = {}
    raw_dir = []
    for k in FEATURE_KEYS:
        sv = np.array([r[k] for r in fit_student_rows if math.isfinite(r[k])], dtype=np.float64)
        tv = np.array([r[k] for r in fit_teacher_rows if math.isfinite(r[k])], dtype=np.float64)
        mu = float(np.mean(sv)) if sv.size else 0.0
        sd = float(np.std(sv)) if sv.size > 1 else 1.0
        sd = max(sd, 1e-3)
        means[k] = mu
        stds[k] = sd
        raw_dir.append((float(np.mean(tv)) - mu) / sd if tv.size else 0.0)
    vec = np.array(raw_dir, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    unit = (vec / norm) if norm > 1e-8 else vec
    return {
        "keys": list(FEATURE_KEYS),
        "student_mean": {k: round(means[k], 4) for k in FEATURE_KEYS},
        "student_std": {k: round(stds[k], 4) for k in FEATURE_KEYS},
        "unit_dir": {k: round(float(unit[i]), 4) for i, k in enumerate(FEATURE_KEYS)},
        "fit_mahalanobis_gap": round(norm, 4),
    }


def score_prosody_proj(row: Dict[str, Any], axis: Dict[str, Any]) -> float:
    total = 0.0
    for k in axis["keys"]:
        v = row.get(k, float("nan"))
        if not math.isfinite(v):
            return float("nan")
        z = (v - axis["student_mean"][k]) / axis["student_std"][k]
        total += z * axis["unit_dir"][k]
    return float(total)


def compare_against_baseline(
    base_rows: Sequence[Dict[str, Any]],
    teacher_rows: Sequence[Dict[str, Any]],
    cand_rows: Sequence[Dict[str, Any]],
    axis: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute paired convergence toward Teacher (sign-flip p + gap closure) on held-out items."""
    t_projs = [score_prosody_proj(r, axis) for r in teacher_rows]
    b_projs = [score_prosody_proj(r, axis) for r in base_rows]
    c_projs = [score_prosody_proj(r, axis) for r in cand_rows]

    t_gap = [t - b for t, b in zip(t_projs, b_projs) if math.isfinite(t) and math.isfinite(b)]
    c_shift = [c - b for c, b in zip(c_projs, b_projs) if math.isfinite(c) and math.isfinite(b)]
    t_mean = float(np.mean(t_gap)) if t_gap else 0.0
    c_mean = float(np.mean(c_shift)) if c_shift else 0.0
    p_proj = paired_sign_flip_p(c_shift) if c_shift else 1.0
    closure_pct = round(100.0 * c_mean / max(t_mean, 1e-6), 1) if t_mean > 1e-6 else 0.0

    per_metric: Dict[str, Any] = {}
    for k in ("f0_med_hz", "f0_std_st", "rms_db", "chars_per_s", "dur_s", "centroid_hz"):
        td = [t[k] - b[k] for t, b in zip(teacher_rows, base_rows) if math.isfinite(t[k]) and math.isfinite(b[k])]
        cd = [c[k] - b[k] for c, b in zip(cand_rows, base_rows) if math.isfinite(c[k]) and math.isfinite(b[k])]
        t_m = float(np.mean(td)) if td else 0.0
        c_m = float(np.mean(cd)) if cd else 0.0
        # One-sided sign-flip test in the teacher's observed direction
        sign = 1.0 if t_m >= 0.0 else -1.0
        aligned = [sign * x for x in cd]
        p_k = paired_sign_flip_p(aligned) if aligned else 1.0
        gap_pct = round(100.0 * c_m / t_m, 1) if abs(t_m) > 1e-5 else 0.0
        per_metric[k] = {
            "base_mean": round(float(np.nanmean([b[k] for b in base_rows])), 2),
            "teacher_mean": round(float(np.nanmean([t[k] for t in teacher_rows])), 2),
            "cand_mean": round(float(np.nanmean([c[k] for c in cand_rows])), 2),
            "teacher_delta": round(t_m, 2),
            "cand_delta": round(c_m, 2),
            "gap_closed_pct": gap_pct,
            "sign_flip_p_toward_teacher": round(p_k, 6),
        }

    return {
        "prosody_proj_teacher_gap": round(t_mean, 4),
        "prosody_proj_cand_shift": round(c_mean, 4),
        "prosody_proj_gap_closed_pct": closure_pct,
        "prosody_proj_sign_flip_p": round(p_proj, 6),
        "pass_p_001": bool(p_proj <= 0.01 and c_mean > 0.0),
        "metrics": per_metric,
    }


def retention_drift(base_rows: Sequence[Dict[str, Any]], cand_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for k in ("f0_med_hz", "rms_db", "chars_per_s", "dur_s"):
        diffs = [c[k] - b[k] for c, b in zip(cand_rows, base_rows) if math.isfinite(c[k]) and math.isfinite(b[k])]
        out[k] = {
            "base_mean": round(float(np.nanmean([b[k] for b in base_rows])), 2),
            "cand_mean": round(float(np.nanmean([c[k] for c in cand_rows])), 2),
            "mean_abs_shift": round(float(np.mean(np.abs(diffs))), 2) if diffs else float("nan"),
            "mean_signed_shift": round(float(np.mean(diffs)), 2) if diffs else float("nan"),
        }
    return out


# ---------------------------------------------------------------------------
# Single-file native lfm3-omni export & Rust Metal + R2T2 verification
# ---------------------------------------------------------------------------


def export_standalone_model(
    full_omni: Any,
    base_model_dir: Path,
    export_dir: Path,
) -> Path:
    """Export the in-place DepthDecoder-rewritten LFM3-Omni model as a single-file
    native `lfm3-omni` checkpoint directory (regular files only, zero symlinks).

    Patches ONLY `model.depth_decoder.layers.*.feed_forward.{w1,w3,w2}.weight` onto
    the official base `model.safetensors` so every LM/vision/audio tensor stays
    bit-identical to the official checkpoint regardless of in-memory wrappers.
    """
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    for src in base_model_dir.iterdir():
        if src.is_file() and src.suffix in (".json", ".jinja", ".py") and not src.name.endswith(".safetensors.index.json"):
            shutil.copyfile(src, export_dir / src.name)
    shutil.copytree(base_model_dir / "audio_tokenizer", export_dir / "audio_tokenizer")
    base_state = load_file(str(base_model_dir / "model.safetensors"))
    dd_layers = full_omni.model.depth_decoder.model.layers
    patched = 0
    for l_idx, layer in enumerate(dd_layers):
        for wname in ("w1", "w3", "w2"):
            key = f"model.depth_decoder.model.layers.{l_idx}.feed_forward.{wname}.weight"
            if key not in base_state:
                raise KeyError(f"Expected DepthDecoder tensor {key} in base model.safetensors")
            src_t = getattr(layer.feed_forward, wname).weight.detach().cpu()
            base_state[key] = src_t.to(dtype=base_state[key].dtype).contiguous()
            patched += 1
    assert patched == len(dd_layers) * 3, f"expected {len(dd_layers)*3} patched tensors, got {patched}"
    save_file(base_state, str(export_dir / "model.safetensors"))
    print(f"  [export] Patched {patched} DepthDecoder tensors cleanly onto official model.safetensors -> {export_dir}", flush=True)
    return export_dir


def teacher_aligned_depth_kl_loss(
    full_omni: Any,
    st_h: torch.Tensor,
    teacher_h: torch.Tensor,
    codes: torch.Tensor,
    *,
    num_eval_frames: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact DepthDecoder 12-codebook KL + backbone hidden MSE between student and teacher frames."""
    n_frames = int(codes.shape[0])
    st_f = st_h.to(torch.float32)
    t_f = teacher_h.to(device=st_h.device, dtype=torch.float32).detach()
    mse = F.mse_loss(st_f, t_f)

    if n_frames <= num_eval_frames:
        idxs = list(range(n_frames))
    else:
        idxs = sorted(
            set(
                [0, n_frames - 2, n_frames - 1]
                + [int(round(i * (n_frames - 1) / (num_eval_frames - 1))) for i in range(num_eval_frames)]
            )
        )
    idx_t = torch.tensor(idxs, dtype=torch.long, device=st_h.device)
    codes_sub = codes.to(device=st_h.device)[idx_t]
    st_sub = st_h[idx_t]
    t_sub = teacher_h.to(device=st_h.device, dtype=st_h.dtype)[idx_t]

    dd = full_omni.model.depth_decoder
    masked = torch.ones_like(codes_sub, dtype=torch.bool)
    with torch.no_grad():
        t_logits = dd(t_sub, codes_sub, masked).to(torch.float32).detach()
        t_logp = F.log_softmax(t_logits, dim=-1)
        t_p = torch.exp(t_logp)
    st_logits = dd(st_sub, codes_sub, masked).to(torch.float32)
    st_logp = F.log_softmax(st_logits, dim=-1)
    kl_depth = torch.sum(t_p * (t_logp - st_logp), dim=-1).mean()
    return kl_depth, mse


def train_looplfm3_tone_adapter(
    tlab: LoopLfm3TtsLab,
    *,
    tone_name: str,
    fit_s_encs: Sequence[Dict[str, Any]],
    fit_t_encs: Sequence[Dict[str, Any]],
    fit_t_codes: Sequence[torch.Tensor],
    val_s_encs: Sequence[Dict[str, Any]],
    val_t_encs: Sequence[Dict[str, Any]],
    val_t_codes: Sequence[torch.Tensor],
    plain_fit_pairs: Sequence[Tuple[Dict[str, Any], torch.Tensor]],
    out_dir: Path,
    device: str = "mps",
    dtype: torch.dtype = torch.bfloat16,
    steps: int = 120,
    grad_accum: int = 4,
    seed: int = 42,
) -> Tuple[Path, LoopedLfm3Model, Dict[str, Any]]:
    """Train a LoopLFM3 (T=2, loop-lfm3-v1) tone expression adapter on teacher-aligned
    12-codebook DepthDecoder KL + backbone hidden MSE with unrouted ZH/EN & text retention."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    full_omni = tlab.full_omni
    processor = tlab.processor
    for p in full_omni.parameters():
        p.requires_grad_(False)

    eos_id, stop_ids = _eos_ids_from_omni(full_omni, processor.tokenizer)
    suppress_ids = _suppress_ids_from_omni(full_omni)
    audio_start_id = int(full_omni.config.audio_start_token_id)
    start_emb = full_omni.model.get_input_embeddings()(
        torch.tensor([[audio_start_id]], device=device)
    ).detach().to(dtype=dtype)

    tc = full_omni.config.text_config
    cfg = LoopAdapterConfig(
        hidden_size=int(tc.hidden_size),
        intermediate_size=int(tc.intermediate_size),
        num_hidden_layers=int(tc.num_hidden_layers),
        core_start=6,
        core_end=18,
        default_passes=2,
        max_trained_passes=2,
        entry_rank=32,
        mixer_rank=32,
        use_cross_pass_mixer=True,
        per_pass_conditioning=True,
        core_lora_rank=8,
        core_lora_alpha=16.0,
        coda_lora_rank=8,
        coda_lora_alpha=16.0,
        coda_lora_layers=6,
        norm_eps=float(getattr(tc, "norm_eps", 1e-6)),
    )
    model = LoopedLfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head)
    n_params = sum(p.numel() for p in model.trainable_parameters())
    print(
        f"\n=== [{tone_name}] TRACK D: LoopLFM3 (T=2) Tone Distillation | trainable={n_params/1e6:.2f}M | steps={steps} ===",
        flush=True,
    )

    with torch.no_grad():
        fit_pool = []
        for enc_s, enc_t, codes in zip(fit_s_encs, fit_t_encs, fit_t_codes):
            ht = tlab.backbone_frame_hidden(enc_t, codes).detach().cpu()
            p_embs = enc_s["prompt_embeds"].to(device=device, dtype=dtype)
            fe = full_omni.model.get_audio_out_embeds(codes[:-1].to(device)).unsqueeze(0).to(dtype=dtype)
            full_s = torch.cat([p_embs, start_emb, fe], dim=1).detach().cpu()
            fit_pool.append({"embeds": full_s, "prompt_len": int(enc_s["prompt_len"]), "codes": codes.cpu(), "teacher_h": ht})

        val_pool = []
        for enc_s, enc_t, codes in zip(val_s_encs, val_t_encs, val_t_codes):
            ht = tlab.backbone_frame_hidden(enc_t, codes).detach().cpu()
            p_embs = enc_s["prompt_embeds"].to(device=device, dtype=dtype)
            fe = full_omni.model.get_audio_out_embeds(codes[:-1].to(device)).unsqueeze(0).to(dtype=dtype)
            full_s = torch.cat([p_embs, start_emb, fe], dim=1).detach().cpu()
            val_pool.append({"embeds": full_s, "prompt_len": int(enc_s["prompt_len"]), "codes": codes.cpu(), "teacher_h": ht})

        plain_pool = []
        for enc_p, codes in plain_fit_pairs:
            p_embs = enc_p["prompt_embeds"].to(device=device, dtype=dtype)
            fe = full_omni.model.get_audio_out_embeds(codes[:-1].to(device)).unsqueeze(0).to(dtype=dtype)
            full_p = torch.cat([p_embs, start_emb, fe], dim=1).detach().cpu()
            plain_pool.append({"embeds": full_p, "prompt_len": int(enc_p["prompt_len"]), "codes": codes.cpu()})

        text_ret = []
        for q in (
            "Explain briefly why the sky appears blue during the day.",
            "请用两句话解释光合作用的基本过程。",
            "中国的首都是哪里？",
            "Solve step by step: Mia buys 6 bags of 7 apples and eats 4. How many remain?",
        ):
            b = processor.apply_chat_template(
                [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}],
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            p_embs = encode_omni_inputs_embeds(full_omni, b)
            gids = model.generate_greedy(
                prompt_embeds=p_embs, max_new_tokens=64, stop_token_ids=stop_ids,
                runtime=LoopRuntimeOptions(depth=1), suppress_token_ids=suppress_ids,
            )
            tok_embs = full_omni.model.get_input_embeddings()(torch.tensor([gids + [int(eos_id)]], device=device))
            text_ret.append({"embeds": torch.cat([p_embs, tok_embs], dim=1).detach().cpu(), "prompt_len": int(p_embs.shape[1])})

    gate_nowd, bridge_wd, bridge_nowd, lora_wd, lora_nowd = [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name or "pass_delta" in name or "rem_delta" in name:
            (lora_wd if (p.ndim >= 2 and "lora_" in name) else lora_nowd).append(p)
        elif any(k in name for k in ("g_state", "g_mix", "gamma", "delta_kappa", "dkappa")):
            gate_nowd.append(p)
        elif p.ndim >= 2:
            bridge_wd.append(p)
        else:
            bridge_nowd.append(p)

    gate_lr, bridge_lr, lora_lr = 2.0e-3, 3.0e-4, 1.2e-4
    optimizer = torch.optim.AdamW([
        {"params": gate_nowd, "lr": gate_lr, "weight_decay": 0.0, "kind": "gate"},
        {"params": bridge_wd, "lr": bridge_lr, "weight_decay": 0.01, "kind": "bridge"},
        {"params": bridge_nowd, "lr": bridge_lr, "weight_decay": 0.0, "kind": "bridge"},
        {"params": lora_wd, "lr": lora_lr, "weight_decay": 0.01, "kind": "lora"},
        {"params": lora_nowd, "lr": lora_lr, "weight_decay": 0.0, "kind": "lora"},
    ])
    warmup = max(8, steps // 10)

    def lr_scale(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    @torch.no_grad()
    def eval_val_kl() -> Tuple[float, float]:
        model.eval()
        v_kls, p_kls = [], []
        for it in val_pool:
            embs = it["embeds"].to(device=device, dtype=dtype)
            stem = model.compute_stem(inputs_embeds=embs)
            out = model.forward_from_stem(stem, depth=2, use_checkpointing=False)[-1]
            st_h = out[0, it["prompt_len"] : it["prompt_len"] + int(it["codes"].shape[0]), :]
            kl, _ = teacher_aligned_depth_kl_loss(full_omni, st_h, it["teacher_h"], it["codes"], num_eval_frames=32)
            v_kls.append(float(kl.item()))
        for it in plain_pool[:4]:
            embs = it["embeds"].to(device=device, dtype=dtype)
            stem = model.compute_stem(inputs_embeds=embs)
            out = model.forward_from_stem(stem, depth=2, use_checkpointing=False)[-1]
            kl, _ = speech_depth_retention_loss(full_omni, out, stem["t1_normed"], it["prompt_len"], it["codes"], num_eval_frames=24)
            p_kls.append(float(kl.item()))
        return float(np.mean(v_kls)), float(np.mean(p_kls))

    base_vkl, _ = eval_val_kl()
    best_obj = base_vkl
    best_dir = out_dir / "best"
    model.save_adapter(best_dir, extra_meta={"step": 0, "val_kl12": round(base_vkl, 5), "task": "issue-84a"})
    eval_steps = sorted(set([40, 80, steps]))
    history = [{"step": 0, "val_kl12": round(base_vkl, 5), "plain_kl12": 0.0}]
    print(f"  [LoopLFM3 {tone_name} step   0/{steps}] base_val_kl12={base_vkl:.5f}", flush=True)

    for step in range(1, steps + 1):
        model.train()
        sc = lr_scale(step - 1)
        for grp in optimizer.param_groups:
            base_lr = {"gate": gate_lr, "bridge": bridge_lr, "lora": lora_lr}[grp["kind"]]
            grp["lr"] = base_lr * sc
        optimizer.zero_grad(set_to_none=True)

        tone_kl_sum, tone_mse_sum = 0.0, 0.0
        for _ in range(grad_accum):
            it = random.choice(fit_pool)
            embs = it["embeds"].to(device=device, dtype=dtype)
            stem = model.compute_stem(inputs_embeds=embs)
            out = model.forward_from_stem(stem, depth=2, use_checkpointing=True)[-1]
            st_h = out[0, it["prompt_len"] : it["prompt_len"] + int(it["codes"].shape[0]), :]
            kl, mse = teacher_aligned_depth_kl_loss(full_omni, st_h, it["teacher_h"], it["codes"])
            ((kl + 0.35 * mse) / float(grad_accum)).backward()
            tone_kl_sum += float(kl.detach().item()) / float(grad_accum)
            tone_mse_sum += float(mse.detach().item()) / float(grad_accum)

        # Unrouted plain ZH/EN retention (2x weight to keep unrouted speech crisp)
        p_it = random.choice(plain_pool)
        p_embs = p_it["embeds"].to(device=device, dtype=dtype)
        p_stem = model.compute_stem(inputs_embeds=p_embs)
        p_out = model.forward_from_stem(p_stem, depth=2, use_checkpointing=True)[-1]
        p_kl, p_mse = speech_depth_retention_loss(full_omni, p_out, p_stem["t1_normed"], p_it["prompt_len"], p_it["codes"])
        (1.5 * p_kl + 0.40 * p_mse).backward()

        # General text QA retention every 2nd step
        if step % 2 == 0:
            t_it = random.choice(text_ret)
            t_embs = t_it["embeds"].to(device=device, dtype=dtype)
            t_w = max(0, int(t_it["prompt_len"]) - 1)
            t_stem = model.compute_stem(inputs_embeds=t_embs)
            t1_n = t_stem["t1_normed"]
            t_idx, t_lp = extract_topk_teacher(model, t1_n[:, t_w:, :])
            t_out = model.forward_from_stem(t_stem, depth=2, use_checkpointing=True)[-1]
            t_kl = chunked_sparse_kl(model, t_out[:, t_w:, :], t_idx, t_lp)
            (0.60 * t_kl).backward()

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()

        if step % 20 == 0 or step in eval_steps:
            msg = (
                f"  [LoopLFM3 {tone_name} step {step:3d}/{steps}] "
                f"fit_kl={tone_kl_sum:.4f} mse={tone_mse_sum:.4f} plain_kl={float(p_kl.detach().item()):.4f} ({time.time()-t0:.0f}s)"
            )
            if step in eval_steps:
                vkl, pkl = eval_val_kl()
                obj = vkl + 0.5 * pkl
                msg += f" | val_kl12={vkl:.5f} plain_drift={pkl:.5f}"
                history.append({"step": step, "val_kl12": round(vkl, 5), "plain_kl12": round(pkl, 5)})
                if obj < best_obj:
                    best_obj = obj
                    model.save_adapter(
                        best_dir,
                        extra_meta={"step": step, "val_kl12": round(vkl, 5), "plain_kl12": round(pkl, 5), "task": "issue-84a"},
                    )
            print(msg, flush=True)

    # Reload best weights into `model` before evaluation
    model.load_adapter_weights(best_dir)
    model.eval()
    final_vkl, final_pkl = eval_val_kl()
    red_pct = round(100.0 * (1.0 - final_vkl / max(base_vkl, 1e-8)), 2)
    return best_dir, model, {
        "trainable_params": n_params,
        "train_seconds": round(time.time() - t0, 1),
        "val_kl12_before": round(base_vkl, 5),
        "val_kl12_after": round(final_vkl, 5),
        "val_kl12_reduction_pct": red_pct,
        "val_plain_kl12_drift": round(final_pkl, 5),
        "best_dir": str(best_dir),
        "history": history,
    }


@torch.no_grad()
def eval_split_looplfm3(
    tlab: LoopLfm3TtsLab,
    loop_model: LoopedLfm3Model,
    items: Sequence[Dict[str, Any]],
    sys_prompt: str,
    tag: str,
    *,
    depth: int = 2,
    seed_base: int = 100,
    wav_dir: Optional[Path] = None,
    save_prefix: str = "",
) -> Dict[str, Any]:
    t0 = time.time()
    full_omni = tlab.full_omni
    eos_code = int(full_omni.config.audio_eos_code)
    start_emb = tlab.start_emb
    rt = LoopRuntimeOptions(depth=depth)
    rows, refs, hyps = [], [], []
    for idx, it in enumerate(items):
        torch.manual_seed(seed_base + idx)
        enc = tlab.encode_tts(it["text"], sys_prompt)
        pe = enc["prompt_embeds"].to(device=tlab.device, dtype=tlab.dtype)
        cache = LoopedLfm3Cache(loop_model.text_config, depth)
        h = loop_model.forward_hidden(
            inputs_embeds=torch.cat([pe, start_emb], dim=1), cache=cache, runtime=rt
        )[:, -1, :][0]
        frames = []
        hit = False
        for _ in range(140):
            hist = torch.stack(frames[-64:]) if frames else None
            fr = full_omni.sample_audio_frame(h, temperature=0.4, top_k=None, repetition_penalty=1.2, history=hist)
            if bool((fr == eos_code).any().item()):
                hit = True
                break
            frames.append(fr)
            fe = full_omni.model.get_audio_out_embeds(fr.unsqueeze(0)).unsqueeze(0).to(dtype=tlab.dtype)
            h = loop_model.forward_hidden(inputs_embeds=fe, cache=cache, runtime=rt)[:, -1, :][0]
        if frames:
            codes_sp = torch.stack(frames, dim=0).cpu()
            dec = tlab.processor.audio_tokenizer.decode(codes_sp.transpose(0, 1).unsqueeze(0)).audio_values
            wav_24k = dec.reshape(-1).detach().to(torch.float32).cpu().numpy()
            from scipy.signal import resample_poly
            wav_16k = resample_poly(wav_24k, 2, 3).astype(np.float32)
        else:
            wav_24k = np.zeros(2400, dtype=np.float32)
            wav_16k = np.zeros(1600, dtype=np.float32)
        m = measure_acoustic_prosody(wav_24k, len(it["text"]))
        hyp = tlab.self_listen_asr(wav_16k, it["lang"])
        err = tts_canonical_err(it["spoken"], hyp, it["lang"])
        refs.append(it["spoken"])
        hyps.append(hyp)
        wp = None
        if wav_dir is not None and save_prefix:
            p = wav_dir / f"{save_prefix}{it['id']}.wav"
            sf.write(str(p), wav_24k, 24000)
            wp = str(p)
        rows.append(
            {
                "id": it["id"],
                "lang": it["lang"],
                "text": it["text"],
                "asr": hyp,
                "err_pct": round(err, 2),
                "eos": bool(hit),
                "n_frames": len(frames),
                "wav": wp,
                **m,
            }
        )
    corpus_err = round(tts_corpus_canonical_err(refs, hyps, items[0]["lang"]), 2)
    eos_n = sum(1 for r in rows if r["eos"])
    summary = {
        "tag": tag,
        "n": len(rows),
        "corpus_err_pct": corpus_err,
        "eos_count": eos_n,
        "f0_med_hz": round(float(np.nanmean([r["f0_med_hz"] for r in rows])), 1),
        "f0_std_st": round(float(np.nanmean([r["f0_std_st"] for r in rows])), 2),
        "rms_db": round(float(np.nanmean([r["rms_db"] for r in rows])), 2),
        "chars_per_s": round(float(np.nanmean([r["chars_per_s"] for r in rows])), 2),
        "dur_s": round(float(np.nanmean([r["dur_s"] for r in rows])), 2),
        "centroid_hz": round(float(np.nanmean([r["centroid_hz"] for r in rows])), 1),
    }
    print(
        f"  [{tag:30s}] F0={summary['f0_med_hz']:5.1f}Hz std={summary['f0_std_st']:4.2f}st "
        f"rms={summary['rms_db']:6.2f}dB rate={summary['chars_per_s']:4.2f}ch/s "
        f"CER/WER={corpus_err:5.2f}% EOS={eos_n}/{len(rows)} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {"summary": summary, "rows": rows}


def run_rust_lfm3_tts(
    binary: Path,
    model_dir: Path,
    sys_prompt: str,
    text: str,
    wav_out: Path,
    seed: int,
    *,
    loop_adapter: Optional[Path] = None,
    loop_depth: int = 2,
) -> Dict[str, Any]:
    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": text},
    ]
    cj = wav_out.with_suffix(".conv.json")
    cj.write_text(json.dumps(conv, ensure_ascii=False), encoding="utf-8")
    if wav_out.exists():
        wav_out.unlink()
    cmd = [
        str(binary),
        "--model",
        str(model_dir),
        "--precision",
        "f16",
        "--conversation",
        str(cj),
        "--mode",
        "audio",
        "--max-slots",
        "140",
        "--seed",
        str(seed),
        "--audio-temperature",
        "0.4",
        "--audio-output",
        str(wav_out),
    ]
    if loop_adapter is not None:
        cmd += ["--loop-adapter", str(loop_adapter), "--loop-depth", str(loop_depth)]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dt = time.time() - t0
    if proc.returncode != 0 or not wav_out.is_file():
        raise RuntimeError(f"lfm3-omni failed ({proc.returncode}): {proc.stderr[-600:]}")
    stopped = "Finished: limit" not in proc.stderr
    return {"elapsed_s": round(dt, 2), "stopped": stopped}


def run_rust_r2t2(r2t2_bin: Path, r2t2_model: Path, wav_path: Path) -> str:
    env = dict(os.environ)
    env["CUBECL_AUTOTUNE_LEVEL"] = "full"
    cmd = [
        str(r2t2_bin),
        "transcribe",
        "--model",
        str(r2t2_model),
        "--audio",
        str(wav_path),
        "--language",
        "auto",
        "--backend",
        "metal",
        "--precision",
        "f16",
        "--chunk-ms",
        "2000",
        "--json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"r2t2 failed ({proc.returncode}): {proc.stderr[-400:]}")
    text = ""
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            obj = json.loads(line)
            if obj.get("event") == "final" or "text" in obj:
                text = str(obj.get("text", text))
    return text.strip()


def run_native_rust_verification(
    *,
    tone_name: str,
    base_model_dir: Path,
    exported_dir: Path,
    loop_adapter_dir: Optional[Path],
    splits: Dict[str, List[Dict[str, Any]]],
    axis: Dict[str, Any],
    out_dir: Path,
) -> Dict[str, Any]:
    lfm3_bin = REPO_ROOT / "target/release/lfm3-omni"
    r2t2_bin = REPO_ROOT / "target/release/r2t2"
    r2t2_model = Path(os.environ.get("R2T2_MODEL_DIR", str(Path.home() / "models" / "Confucius4-R2T2")))
    if not r2t2_model.exists():
        r2t2_model = REPO_ROOT / "models/Confucius4-R2T2"
    if not lfm3_bin.is_file() or not r2t2_bin.is_file() or not r2t2_model.is_dir():
        return {"skipped": "native target/release/lfm3-omni, r2t2, or Confucius4-R2T2 not found"}

    spec = TONE_SPECS[tone_name]
    native_dir = out_dir / f"native_rust_{tone_name}"
    blind_dir = native_dir / "blind_listening"
    blind_dir.mkdir(parents=True, exist_ok=True)

    routed_cases = splits["test"][:6]
    uzht_cases = splits["unrouted_zh_test"][:3]
    uent_cases = splits["unrouted_en_test"][:3]

    def _eval_bucket(
        model_dir: Path,
        tag: str,
        items: Sequence[Dict[str, Any]],
        sys_p: str,
        loop_adapter: Optional[Path] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        rows = []
        refs, hyps = [], []
        for idx, it in enumerate(items):
            wp = native_dir / f"{tag}_{it['id']}.wav"
            res = run_rust_lfm3_tts(
                lfm3_bin, model_dir, sys_p, it["text"], wp, seed=300 + idx, loop_adapter=loop_adapter
            )
            wav, sr = sf.read(str(wp), dtype="float32")
            assert sr == 24000, f"expected 24 kHz WAV, got {sr}"
            m = measure_acoustic_prosody(wav, len(it["text"]))
            asr = run_rust_r2t2(r2t2_bin, r2t2_model, wp)
            err = tts_canonical_err(it["spoken"], asr, it["lang"])
            refs.append(it["spoken"])
            hyps.append(asr)
            rows.append(
                {
                    "id": it["id"],
                    "lang": it["lang"],
                    "text": it["text"],
                    "wav": str(wp),
                    "asr": asr,
                    "err_pct": round(err, 2),
                    "stopped": bool(res["stopped"]),
                    **m,
                }
            )
        corpus_err = round(tts_corpus_canonical_err(refs, hyps, items[0]["lang"]), 2)
        print(
            f"  [RUST {tag:18s}] F0={float(np.nanmean([r['f0_med_hz'] for r in rows])):5.1f}Hz "
            f"rms={float(np.nanmean([r['rms_db'] for r in rows])):6.2f}dB "
            f"rate={float(np.nanmean([r['chars_per_s'] for r in rows])):4.2f}ch/s "
            f"r2t2_ERR={corpus_err:5.2f}% EOS={sum(r['stopped'] for r in rows)}/{len(rows)}",
            flush=True,
        )
        return rows, corpus_err

    print(f"\n=== Native Rust Metal verification ({tone_name}) ===", flush=True)
    base_routed, base_r_cer = _eval_bucket(base_model_dir, "stock_routed", routed_cases, spec["student_sys"])
    teacher_routed, teacher_r_cer = _eval_bucket(base_model_dir, "teacher_routed", routed_cases, spec["teacher_sys"])
    cand_routed, cand_r_cer = _eval_bucket(exported_dir, "inplace_routed", routed_cases, spec["student_sys"])

    base_uzh, base_uzh_cer = _eval_bucket(base_model_dir, "stock_uzh", uzht_cases, UNROUTED_ZH_SYS)
    cand_uzh, cand_uzh_cer = _eval_bucket(exported_dir, "inplace_uzh", uzht_cases, UNROUTED_ZH_SYS)

    base_uen, base_uen_cer = _eval_bucket(base_model_dir, "stock_uen", uent_cases, UNROUTED_EN_SYS)
    cand_uen, cand_uen_cer = _eval_bucket(exported_dir, "inplace_uen", uent_cases, UNROUTED_EN_SYS)

    conv_inplace = compare_against_baseline(base_routed, teacher_routed, cand_routed, axis)

    loop_block: Dict[str, Any] = {"skipped": "No LoopLFM3 adapter"}
    loop_routed = None
    if loop_adapter_dir is not None and loop_adapter_dir.is_dir():
        loop_routed, loop_r_cer = _eval_bucket(
            base_model_dir, "loop_routed", routed_cases, spec["student_sys"], loop_adapter=loop_adapter_dir
        )
        loop_uzh, loop_uzh_cer = _eval_bucket(
            base_model_dir, "loop_uzh", uzht_cases, UNROUTED_ZH_SYS, loop_adapter=loop_adapter_dir
        )
        loop_uen, loop_uen_cer = _eval_bucket(
            base_model_dir, "loop_uen", uent_cases, UNROUTED_EN_SYS, loop_adapter=loop_adapter_dir
        )
        loop_block = {
            "adapter_dir": str(loop_adapter_dir),
            "routed_r2t2_cer_pct": loop_r_cer,
            "convergence": compare_against_baseline(base_routed, teacher_routed, loop_routed, axis),
            "unrouted_zh": {"r2t2_cer_pct": loop_uzh_cer, "drift": retention_drift(base_uzh, loop_uzh)},
            "unrouted_en": {"r2t2_wer_pct": loop_uen_cer, "drift": retention_drift(base_uen, loop_uen)},
        }

    # Create anonymized blind-listening pack for human audit
    rng = random.Random(8401)
    blind_key = []
    sheet_lines = [
        f"# Track 84-A 人工盲听抽检单（目标语气：{tone_name} / {spec['label_zh']}）",
        "",
        "请听每组 `pair_XX` 下的 24 kHz WAV（已随机打乱顺序），标记哪条最接近目标语气、哪条最自然、是否清晰无杂音，完成后再核对 `blind_key.json`。",
        "",
    ]
    for i, it in enumerate(routed_cases):
        entries = [
            ("stock_student", Path(base_routed[i]["wav"])),
            ("basersi_dd_inplace", Path(cand_routed[i]["wav"])),
            ("teacher_harness", Path(teacher_routed[i]["wav"])),
        ]
        if loop_routed is not None:
            entries.append(("looplfm3_t2", Path(loop_routed[i]["wav"])))
        rng.shuffle(entries)
        labels = ["A", "B", "C", "D"][: len(entries)]
        mapping = {}
        sheet_lines.append(f"## Pair {i+1:02d} — {it['text']}")
        for lbl, (arm, src_w) in zip(labels, entries):
            dst_name = f"pair_{i+1:02d}_{lbl}.wav"
            shutil.copyfile(src_w, blind_dir / dst_name)
            mapping[lbl] = arm
            sheet_lines.append(f"- `{dst_name}`: 清晰度 [ ] / 语气贴合度 [ ] / 备注:")
        sheet_lines.append("")
        blind_key.append({"pair": f"pair_{i+1:02d}", "case_id": it["id"], "text": it["text"], "mapping": mapping})

    (blind_dir / "blind_key.json").write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (blind_dir / "listening_sheet.md").write_text("\n".join(sheet_lines) + "\n", encoding="utf-8")

    return {
        "tone": tone_name,
        "exported_model_dir": str(exported_dir),
        "blind_listening_dir": str(blind_dir),
        "routed_zh": {
            "stock_r2t2_cer_pct": base_r_cer,
            "teacher_r2t2_cer_pct": teacher_r_cer,
            "inplace_r2t2_cer_pct": cand_r_cer,
            "convergence": conv_inplace,
            "stock_rows": base_routed,
            "teacher_rows": teacher_routed,
            "inplace_rows": cand_routed,
        },
        "unrouted_zh": {
            "stock_r2t2_cer_pct": base_uzh_cer,
            "inplace_r2t2_cer_pct": cand_uzh_cer,
            "drift": retention_drift(base_uzh, cand_uzh),
        },
        "unrouted_en": {
            "stock_r2t2_wer_pct": base_uen_cer,
            "inplace_r2t2_wer_pct": cand_uen_cer,
            "drift": retention_drift(base_uen, cand_uen),
        },
        "looplfm3_t2": loop_block,
    }


# ---------------------------------------------------------------------------
# Main BaseRSI Track 84-A Orchestration
# ---------------------------------------------------------------------------


def run_experiment(args: argparse.Namespace) -> None:
    t_start = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = build_tone_splits()

    if args.native_only or args.export_and_native_only:
        tone = args.native_only_tone
        spec = TONE_SPECS[tone]
        export_dir = out_dir / f"exported_dd_inplace_{tone}"
        loop_dir = out_dir / f"loop_adapter_{tone}" / "best"
        default_axis = {
            "keys": list(FEATURE_KEYS),
            "student_mean": {"f0_med_hz": 192.3, "f0_std_st": 4.05, "rms_db": -23.69, "chars_per_s": 5.81, "centroid_hz": 1790.0},
            "student_std": {"f0_med_hz": 10.0, "f0_std_st": 0.5, "rms_db": 0.8, "chars_per_s": 0.35, "centroid_hz": 120.0},
            "unit_dir": {"f0_med_hz": 0.8285, "f0_std_st": 0.046, "rms_db": 0.5318, "chars_per_s": 0.1395, "centroid_hz": 0.0962},
            "fit_mahalanobis_gap": 0.8831,
        }
        if args.export_and_native_only:
            dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
            lab = LoopLfm3BaseRsiLab(
                args.model, adapter_path=None, depth=1, device=args.device, dtype=dtype_map[args.dtype]
            )
            tlab = LoopLfm3TtsLab(lab)
            plain_fit_pairs: List[Tuple[Dict[str, Any], torch.Tensor]] = []
            for idx, it in enumerate(splits["unrouted_zh_fit"]):
                enc = tlab.encode_tts(it["text"], UNROUTED_ZH_SYS)
                plain_fit_pairs.append((enc, tlab.generate_tts(enc, max_frames=120, seed=700 + idx)["codes_with_eos"]))
            for idx, it in enumerate(splits["unrouted_en_fit"]):
                enc = tlab.encode_tts(it["text"], UNROUTED_EN_SYS)
                plain_fit_pairs.append((enc, tlab.generate_tts(enc, max_frames=120, seed=800 + idx)["codes_with_eos"]))
            fit_s_encs = [tlab.encode_tts(it["text"], spec["student_sys"]) for it in splits["fit"]]
            fit_t_encs = [tlab.encode_tts(it["text"], spec["teacher_sys"]) for it in splits["fit"]]
            fit_t_codes = [tlab.generate_tts(e, max_frames=130, seed=100 + i)["codes_with_eos"] for i, e in enumerate(fit_t_encs)]
            val_s_encs = [tlab.encode_tts(it["text"], spec["student_sys"]) for it in splits["val"]]
            val_t_encs = [tlab.encode_tts(it["text"], spec["teacher_sys"]) for it in splits["val"]]
            val_t_codes = [tlab.generate_tts(e, max_frames=130, seed=200 + i)["codes_with_eos"] for i, e in enumerate(val_t_encs)]
            fit_triples = [(fit_s_encs[i], fit_t_encs[i], fit_t_codes[i]) for i in range(len(splits["fit"]))]
            val_triples = [(val_s_encs[i], val_t_encs[i], val_t_codes[i]) for i in range(len(splits["val"]))]
            fit_and_apply_depth_decoder_inplace(
                tlab, fit_triples, val_triples, plain_fit_pairs, [it["id"] for it in splits["fit"]],
                rank=args.dd_rank, gammas=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0), tag_prefix=f"{tone}_DD_Export",
            )
            export_standalone_model(tlab.full_omni, Path(args.model), export_dir)
            del tlab, lab
            _clear_device_cache(args.device)
            gc.collect()
        res = run_native_rust_verification(
            tone_name=tone,
            base_model_dir=Path(args.model),
            exported_dir=export_dir,
            loop_adapter_dir=loop_dir if loop_dir.is_dir() else None,
            splits=splits,
            axis=default_axis,
            out_dir=out_dir,
        )
        np_path = out_dir / f"native_rust_{tone}_report.json"
        np_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved native Rust verification -> {np_path} ({time.time() - t_start:.1f}s)", flush=True)
        return

    wav_dir = out_dir / "audio"
    wav_dir.mkdir(parents=True, exist_ok=True)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    lab = LoopLfm3BaseRsiLab(
        args.model,
        adapter_path=None,
        depth=1,
        device=args.device,
        dtype=dtype_map[args.dtype],
    )
    tlab = LoopLfm3TtsLab(lab)

    def eval_split(
        items: Sequence[Dict[str, Any]],
        sys_prompt: str,
        tag: str,
        seed_base: int = 100,
        save_prefix: str = "",
    ) -> Dict[str, Any]:
        t0 = time.time()
        rows = []
        refs, hyps = [], []
        for idx, it in enumerate(items):
            enc = tlab.encode_tts(it["text"], sys_prompt)
            gen = tlab.generate_tts(enc, max_frames=140, seed=seed_base + idx)
            m = measure_acoustic_prosody(gen["wav_24k"], len(it["text"]))
            hyp = tlab.self_listen_asr(gen["wav_16k"], it["lang"])
            err = tts_canonical_err(it["spoken"], hyp, it["lang"])
            refs.append(it["spoken"])
            hyps.append(hyp)
            wp = None
            if save_prefix:
                p = wav_dir / f"{save_prefix}{it['id']}.wav"
                sf.write(str(p), gen["wav_24k"], 24000)
                wp = str(p)
            rows.append(
                {
                    "id": it["id"],
                    "lang": it["lang"],
                    "text": it["text"],
                    "asr": hyp,
                    "err_pct": round(err, 2),
                    "eos": bool(gen["hit_eos"]),
                    "n_frames": int(gen["n_frames"]),
                    "wav": wp,
                    **m,
                }
            )
        corpus_err = round(tts_corpus_canonical_err(refs, hyps, items[0]["lang"]), 2)
        eos_n = sum(1 for r in rows if r["eos"])
        summary = {
            "tag": tag,
            "n": len(rows),
            "corpus_err_pct": corpus_err,
            "eos_count": eos_n,
            "f0_med_hz": round(float(np.nanmean([r["f0_med_hz"] for r in rows])), 1),
            "f0_std_st": round(float(np.nanmean([r["f0_std_st"] for r in rows])), 2),
            "rms_db": round(float(np.nanmean([r["rms_db"] for r in rows])), 2),
            "chars_per_s": round(float(np.nanmean([r["chars_per_s"] for r in rows])), 2),
            "dur_s": round(float(np.nanmean([r["dur_s"] for r in rows])), 2),
            "centroid_hz": round(float(np.nanmean([r["centroid_hz"] for r in rows])), 1),
        }
        print(
            f"  [{tag:30s}] F0={summary['f0_med_hz']:5.1f}Hz std={summary['f0_std_st']:4.2f}st "
            f"rms={summary['rms_db']:6.2f}dB rate={summary['chars_per_s']:4.2f}ch/s "
            f"CER/WER={corpus_err:5.2f}% EOS={eos_n}/{len(rows)} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        return {"summary": summary, "rows": rows}

    # Precompute shared unrouted retention baselines & fit pairs ONCE
    print("\n=== Step 0: Unrouted Plain-Speech Baselines & Fit Pairs (ZH + EN) ===", flush=True)
    unrouted_zh_base = eval_split(splits["unrouted_zh_test"], UNROUTED_ZH_SYS, "BASE_unrouted_zh_test", seed_base=500)
    unrouted_en_base = eval_split(splits["unrouted_en_test"], UNROUTED_EN_SYS, "BASE_unrouted_en_test", seed_base=600)

    plain_fit_pairs: List[Tuple[Dict[str, Any], torch.Tensor]] = []
    for idx, it in enumerate(splits["unrouted_zh_fit"]):
        enc = tlab.encode_tts(it["text"], UNROUTED_ZH_SYS)
        c = tlab.generate_tts(enc, max_frames=120, seed=700 + idx)["codes_with_eos"]
        plain_fit_pairs.append((enc, c))
    for idx, it in enumerate(splits["unrouted_en_fit"]):
        enc = tlab.encode_tts(it["text"], UNROUTED_EN_SYS)
        c = tlab.generate_tts(enc, max_frames=120, seed=800 + idx)["codes_with_eos"]
        plain_fit_pairs.append((enc, c))

    tones = [t.strip() for t in args.tones.split(",") if t.strip()]
    tone_reports: Dict[str, Any] = {}
    gate1_raw_ps: List[float] = []
    best_export_candidate: Optional[Tuple[float, str, Dict[str, Any], Dict[int, Any], Dict[str, Any], Path]] = None

    # Pre-cache fit/val trajectories & Gate 1 screen for all requested tones
    tone_cache: Dict[str, Dict[str, Any]] = {}
    for tone in tones:
        spec = TONE_SPECS[tone]
        print(f"\n==================== TONE: {tone} ({spec['label_zh']}) ====================", flush=True)
        print(f"--- [{tone}] Step 1: Fit Axis + Gate 1 Precheck on val(8) ---", flush=True)

        # Generate fit trajectories (Teacher + Student) and freeze prosody projection axis STRICTLY on fit!
        fit_s_encs = [tlab.encode_tts(it["text"], spec["student_sys"]) for it in splits["fit"]]
        fit_t_encs = [tlab.encode_tts(it["text"], spec["teacher_sys"]) for it in splits["fit"]]
        fit_s_codes, fit_t_codes = [], []
        fit_s_rows, fit_t_rows = [], []
        for idx, it in enumerate(splits["fit"]):
            gs = tlab.generate_tts(fit_s_encs[idx], max_frames=130, seed=100 + idx)
            gt = tlab.generate_tts(fit_t_encs[idx], max_frames=130, seed=100 + idx)
            fit_s_codes.append(gs["codes_with_eos"])
            fit_t_codes.append(gt["codes_with_eos"])
            fit_s_rows.append(measure_acoustic_prosody(gs["wav_24k"], len(it["text"])))
            fit_t_rows.append(measure_acoustic_prosody(gt["wav_24k"], len(it["text"])))
        axis = fit_prosody_axis(fit_s_rows, fit_t_rows)
        print(f"  [{tone} fit-frozen prosody axis] gap={axis['fit_mahalanobis_gap']} dir={axis['unit_dir']}", flush=True)

        # Gate 1 on val(8)
        val_s = eval_split(splits["val"], spec["student_sys"], f"VAL_{tone}_student", seed_base=200)
        val_t = eval_split(splits["val"], spec["teacher_sys"], f"VAL_{tone}_teacher", seed_base=200)
        val_s_encs = [tlab.encode_tts(it["text"], spec["student_sys"]) for it in splits["val"]]
        val_t_encs = [tlab.encode_tts(it["text"], spec["teacher_sys"]) for it in splits["val"]]
        val_t_codes = [
            tlab.generate_tts(val_t_encs[idx], max_frames=130, seed=200 + idx)["codes_with_eos"]
            for idx in range(len(splits["val"]))
        ]
        val_diffs = [
            score_prosody_proj(t, axis) - score_prosody_proj(s, axis)
            for t, s in zip(val_t["rows"], val_s["rows"])
            if math.isfinite(score_prosody_proj(t, axis)) and math.isfinite(score_prosody_proj(s, axis))
        ]
        p_raw = paired_sign_flip_p(val_diffs) if val_diffs else 1.0
        gate1_raw_ps.append(p_raw)
        print(
            f"  [{tone} Gate 1 val] proj_gap={float(np.mean(val_diffs)):+.3f} (p_raw={p_raw:.6f}) | "
            f"CER {val_s['summary']['corpus_err_pct']:.2f}% -> {val_t['summary']['corpus_err_pct']:.2f}%",
            flush=True,
        )
        tone_cache[tone] = {
            "axis": axis,
            "fit_s_encs": fit_s_encs,
            "fit_t_encs": fit_t_encs,
            "fit_s_codes": fit_s_codes,
            "fit_t_codes": fit_t_codes,
            "val_s_encs": val_s_encs,
            "val_t_encs": val_t_encs,
            "val_t_codes": val_t_codes,
            "val_s": val_s,
            "val_t": val_t,
            "gate1_p_raw": p_raw,
            "gate1_proj_gap": round(float(np.mean(val_diffs)), 4),
        }

    holm_ps = holm_adjust(gate1_raw_ps)
    for tone, p_holm in zip(tones, holm_ps):
        tone_cache[tone]["gate1_p_holm"] = round(float(p_holm), 6)
        tone_cache[tone]["gate1_pass"] = bool(p_holm <= 0.05 and tone_cache[tone]["gate1_proj_gap"] > 0.0)
        print(
            f"[Gate 1 Holm Summary] {tone:10s}: p_raw={tone_cache[tone]['gate1_p_raw']:.6f}, "
            f"p_holm={p_holm:.6f}, pass={tone_cache[tone]['gate1_pass']}",
            flush=True,
        )

    # Run Track A1, A2, B, C for each Gate-1-passing tone
    for tone in tones:
        spec = TONE_SPECS[tone]
        tc = tone_cache[tone]
        axis = tc["axis"]
        if not tc["gate1_pass"]:
            tone_reports[tone] = {
                "gate1": {
                    "proj_gap": tc["gate1_proj_gap"],
                    "p_raw": round(tc["gate1_p_raw"], 6),
                    "p_holm": tc["gate1_p_holm"],
                    "pass": False,
                },
                "skipped": "Failed Gate 1 (p_holm > 0.05)",
            }
            continue

        print(f"\n--- [{tone}] Held-out TEST(16) Baselines (Student vs Teacher) ---", flush=True)
        test_s = eval_split(splits["test"], spec["student_sys"], f"TEST_{tone}_student", seed_base=300, save_prefix=f"{tone}_student_")
        test_t = eval_split(splits["test"], spec["teacher_sys"], f"TEST_{tone}_teacher", seed_base=300, save_prefix=f"{tone}_teacher_")
        test_base_vs_teacher = compare_against_baseline(test_s["rows"], test_t["rows"], test_t["rows"], axis)

        fit_triples = [(tc["fit_s_encs"][i], tc["fit_t_encs"][i], tc["fit_t_codes"][i]) for i in range(len(splits["fit"]))]
        val_triples = [(tc["val_s_encs"][i], tc["val_t_encs"][i], tc["val_t_codes"][i]) for i in range(len(splits["val"]))]
        fit_ids = [it["id"] for it in splits["fit"]]

        # Track A1: DepthDecoder IN-PLACE SwiGLU WITH Routing-Key Protection
        print(f"\n=== [{tone}] TRACK A1: DepthDecoder In-Place SwiGLU + Routing-Key Protection ===", flush=True)
        dd_r_info, dd_r_saved = fit_and_apply_depth_decoder_inplace(
            tlab,
            fit_triples,
            val_triples,
            plain_fit_pairs,
            fit_ids,
            rank=args.dd_rank,
            gammas=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
            tag_prefix=f"{tone}_DD_Routed",
        )
        try:
            a1_test = eval_split(splits["test"], spec["student_sys"], f"TEST_{tone}_DD_routed", seed_base=300, save_prefix=f"{tone}_dd_routed_")
            a1_uzh = eval_split(splits["unrouted_zh_test"], UNROUTED_ZH_SYS, f"RET_{tone}_DD_routed_zh", seed_base=500)
            a1_uen = eval_split(splits["unrouted_en_test"], UNROUTED_EN_SYS, f"RET_{tone}_DD_routed_en", seed_base=600)
            a1_conv = compare_against_baseline(test_s["rows"], test_t["rows"], a1_test["rows"], axis)
            # Snapshot modified weights in case this is the best export candidate
            a1_mod_snapshot = {
                l: (
                    tlab.dd_layers[l].feed_forward.w1.weight.detach().cpu().clone(),
                    tlab.dd_layers[l].feed_forward.w3.weight.detach().cpu().clone(),
                    tlab.dd_layers[l].feed_forward.w2.weight.detach().cpu().clone(),
                )
                for l in range(tlab.n_dd_layers)
            }
        finally:
            restore_depth_decoder_weights(tlab, dd_r_saved)

        print(
            f"  [Track A1 {tone}] proj_gap_closed={a1_conv['prosody_proj_gap_closed_pct']:+.1f}% "
            f"(p={a1_conv['prosody_proj_sign_flip_p']:.6f}) | "
            f"CER routed={a1_test['summary']['corpus_err_pct']:.2f}% "
            f"uzh={a1_uzh['summary']['corpus_err_pct']:.2f}% uen={a1_uen['summary']['corpus_err_pct']:.2f}%",
            flush=True,
        )

        # Track A2: DepthDecoder IN-PLACE SwiGLU Constant-On Ablation
        print(f"\n=== [{tone}] TRACK A2: DepthDecoder In-Place SwiGLU Constant-On Ablation ===", flush=True)
        dd_c_info, dd_c_saved = fit_and_apply_dd_voice_inplace(
            tlab,
            fit_triples,
            val_triples,
            fit_ids,
            rank=args.dd_rank,
            gammas=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
            tag_prefix=f"{tone}_DD_Const",
        )
        try:
            a2_test = eval_split(splits["test"], spec["student_sys"], f"TEST_{tone}_DD_const", seed_base=300, save_prefix=f"{tone}_dd_const_")
            a2_uzh = eval_split(splits["unrouted_zh_test"], UNROUTED_ZH_SYS, f"RET_{tone}_DD_const_zh", seed_base=500)
            a2_uen = eval_split(splits["unrouted_en_test"], UNROUTED_EN_SYS, f"RET_{tone}_DD_const_en", seed_base=600)
            a2_conv = compare_against_baseline(test_s["rows"], test_t["rows"], a2_test["rows"], axis)
        finally:
            restore_depth_decoder_weights(tlab, dd_c_saved)

        print(
            f"  [Track A2 {tone}] proj_gap_closed={a2_conv['prosody_proj_gap_closed_pct']:+.1f}% "
            f"(p={a2_conv['prosody_proj_sign_flip_p']:.6f}) | "
            f"CER routed={a2_test['summary']['corpus_err_pct']:.2f}% "
            f"uzh={a2_uzh['summary']['corpus_err_pct']:.2f}% uen={a2_uen['summary']['corpus_err_pct']:.2f}%",
            flush=True,
        )

        # Track B: 24-layer LM Backbone ReKeyBank (Python-side comparison per #84-A)
        print(f"\n=== [{tone}] TRACK B: 24-Layer LM ReKeyBank (Routed vs Unrouted ZH/EN/Text) ===", flush=True)
        bank, lm_gamma, lm_meta = fit_lm_tts_rekey(
            tlab,
            splits["fit"],
            tc["fit_s_encs"],
            tc["fit_t_encs"],
            tc["fit_t_codes"],
            tc["fit_s_codes"],
            val_triples,
            plain_fit_pairs,
            scope="unrolled_all",
            rank=args.lm_rank,
            rounds=args.lm_rounds,
            gammas=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
        )
        lab.set_bank(bank, lm_gamma)
        try:
            b_test = eval_split(splits["test"], spec["student_sys"], f"TEST_{tone}_LM_rekey", seed_base=300, save_prefix=f"{tone}_lm_rekey_")
            b_uzh = eval_split(splits["unrouted_zh_test"], UNROUTED_ZH_SYS, f"RET_{tone}_LM_rekey_zh", seed_base=500)
            b_uen = eval_split(splits["unrouted_en_test"], UNROUTED_EN_SYS, f"RET_{tone}_LM_rekey_en", seed_base=600)
            b_conv = compare_against_baseline(test_s["rows"], test_t["rows"], b_test["rows"], axis)
        finally:
            lab.set_bank(None, 0.0)

        print(
            f"  [Track B {tone}] gamma={lm_gamma:g} | proj_gap_closed={b_conv['prosody_proj_gap_closed_pct']:+.1f}% "
            f"(p={b_conv['prosody_proj_sign_flip_p']:.6f}) | "
            f"CER routed={b_test['summary']['corpus_err_pct']:.2f}% "
            f"uzh={b_uzh['summary']['corpus_err_pct']:.2f}% uen={b_uen['summary']['corpus_err_pct']:.2f}%",
            flush=True,
        )

        # Track C: Joint LM ReKeyBank + Residual DepthDecoder In-Place
        track_c_report: Dict[str, Any] = {"skipped": "Track B selected gamma == 0"}
        if lm_gamma > 0.0:
            print(f"\n=== [{tone}] TRACK C: Joint LM ReKeyBank (g={lm_gamma:g}) + Residual DD In-Place ===", flush=True)
            lab.set_bank(bank, lm_gamma)
            j_dd_info, j_dd_saved = fit_and_apply_depth_decoder_inplace(
                tlab,
                fit_triples,
                val_triples,
                plain_fit_pairs,
                fit_ids,
                rank=args.dd_rank,
                gammas=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
                tag_prefix=f"{tone}_Joint_DD",
            )
            try:
                c_test = eval_split(splits["test"], spec["student_sys"], f"TEST_{tone}_Joint", seed_base=300, save_prefix=f"{tone}_joint_")
                c_uzh = eval_split(splits["unrouted_zh_test"], UNROUTED_ZH_SYS, f"RET_{tone}_Joint_zh", seed_base=500)
                c_uen = eval_split(splits["unrouted_en_test"], UNROUTED_EN_SYS, f"RET_{tone}_Joint_en", seed_base=600)
                c_conv = compare_against_baseline(test_s["rows"], test_t["rows"], c_test["rows"], axis)
            finally:
                restore_depth_decoder_weights(tlab, j_dd_saved)
                lab.set_bank(None, 0.0)
            track_c_report = {
                "lm_gamma": lm_gamma,
                "residual_dd": j_dd_info,
                "test_summary": c_test["summary"],
                "convergence": c_conv,
                "unrouted_zh": {"summary": c_uzh["summary"], "drift": retention_drift(unrouted_zh_base["rows"], c_uzh["rows"])},
                "unrouted_en": {"summary": c_uen["summary"], "drift": retention_drift(unrouted_en_base["rows"], c_uen["rows"])},
            }

        # Track D: LoopLFM3 (T=2, loop-lfm3-v1) head-to-head comparison per #84-A & ADR-0009
        loop_dir, loop_model, loop_fit = train_looplfm3_tone_adapter(
            tlab,
            tone_name=tone,
            fit_s_encs=tc["fit_s_encs"],
            fit_t_encs=tc["fit_t_encs"],
            fit_t_codes=tc["fit_t_codes"],
            val_s_encs=tc["val_s_encs"],
            val_t_encs=tc["val_t_encs"],
            val_t_codes=tc["val_t_codes"],
            plain_fit_pairs=plain_fit_pairs,
            out_dir=out_dir / f"loop_adapter_{tone}",
            device=args.device,
            dtype=dtype_map[args.dtype],
            steps=args.loop_steps,
        )
        d_test = eval_split_looplfm3(
            tlab, loop_model, splits["test"], spec["student_sys"], f"TEST_{tone}_LoopLFM3_T2",
            depth=2, seed_base=300, wav_dir=wav_dir, save_prefix=f"{tone}_looplfm3_",
        )
        d_uzh = eval_split_looplfm3(
            tlab, loop_model, splits["unrouted_zh_test"], UNROUTED_ZH_SYS, f"RET_{tone}_LoopLFM3_zh",
            depth=2, seed_base=500,
        )
        d_uen = eval_split_looplfm3(
            tlab, loop_model, splits["unrouted_en_test"], UNROUTED_EN_SYS, f"RET_{tone}_LoopLFM3_en",
            depth=2, seed_base=600,
        )
        d_conv = compare_against_baseline(test_s["rows"], test_t["rows"], d_test["rows"], axis)
        print(
            f"  [Track D {tone} LoopLFM3] proj_gap_closed={d_conv['prosody_proj_gap_closed_pct']:+.1f}% "
            f"(p={d_conv['prosody_proj_sign_flip_p']:.6f}) | "
            f"CER routed={d_test['summary']['corpus_err_pct']:.2f}% "
            f"uzh={d_uzh['summary']['corpus_err_pct']:.2f}% uen={d_uen['summary']['corpus_err_pct']:.2f}%",
            flush=True,
        )
        del loop_model

        # Select best Track A1 (routed DD in-place) candidate for native Rust export
        score_a1 = float(a1_conv["prosody_proj_gap_closed_pct"]) if a1_conv["prosody_proj_cand_shift"] > 0 else -1e9
        if dd_r_info["kept_layers"] and (best_export_candidate is None or score_a1 > best_export_candidate[0]):
            best_export_candidate = (score_a1, tone, axis, a1_mod_snapshot, dd_r_info, loop_dir)

        tone_reports[tone] = {
            "label_zh": spec["label_zh"],
            "student_sys": spec["student_sys"],
            "teacher_sys": spec["teacher_sys"],
            "fit_prosody_axis": axis,
            "gate1": {
                "val_student": tc["val_s"]["summary"],
                "val_teacher": tc["val_t"]["summary"],
                "proj_gap": tc["gate1_proj_gap"],
                "p_raw": round(tc["gate1_p_raw"], 6),
                "p_holm": tc["gate1_p_holm"],
                "pass": True,
            },
            "test_baselines": {
                "student": test_s["summary"],
                "teacher": test_t["summary"],
                "teacher_vs_student": test_base_vs_teacher,
            },
            "track_a1_dd_inplace_routed": {
                "fit": dd_r_info,
                "test_summary": a1_test["summary"],
                "convergence": a1_conv,
                "unrouted_zh": {"summary": a1_uzh["summary"], "drift": retention_drift(unrouted_zh_base["rows"], a1_uzh["rows"])},
                "unrouted_en": {"summary": a1_uen["summary"], "drift": retention_drift(unrouted_en_base["rows"], a1_uen["rows"])},
            },
            "track_a2_dd_inplace_const": {
                "fit": dd_c_info,
                "test_summary": a2_test["summary"],
                "convergence": a2_conv,
                "unrouted_zh": {"summary": a2_uzh["summary"], "drift": retention_drift(unrouted_zh_base["rows"], a2_uzh["rows"])},
                "unrouted_en": {"summary": a2_uen["summary"], "drift": retention_drift(unrouted_en_base["rows"], a2_uen["rows"])},
            },
            "track_b_lm_rekeybank": {
                "fit": lm_meta,
                "gamma": lm_gamma,
                "test_summary": b_test["summary"],
                "convergence": b_conv,
                "unrouted_zh": {"summary": b_uzh["summary"], "drift": retention_drift(unrouted_zh_base["rows"], b_uzh["rows"])},
                "unrouted_en": {"summary": b_uen["summary"], "drift": retention_drift(unrouted_en_base["rows"], b_uen["rows"])},
            },
            "track_c_joint": track_c_report,
            "track_d_looplfm3_t2": {
                "fit": loop_fit,
                "test_summary": d_test["summary"],
                "convergence": d_conv,
                "unrouted_zh": {"summary": d_uzh["summary"], "drift": retention_drift(unrouted_zh_base["rows"], d_uzh["rows"])},
                "unrouted_en": {"summary": d_uen["summary"], "drift": retention_drift(unrouted_en_base["rows"], d_uen["rows"])},
            },
        }
        _clear_device_cache(args.device)
        gc.collect()

    # Export best Track A1 (DepthDecoder In-Place with routing-key protection) and verify via native Rust Metal!
    native_verification: Dict[str, Any] = {"skipped": "No Track A1 DepthDecoder layer kept"}
    if best_export_candidate is not None and not args.skip_rust_export:
        _, best_tone, best_axis, snap, _, best_loop_dir = best_export_candidate
        for l_idx, (w1, w3, w2) in snap.items():
            mlp = tlab.dd_layers[l_idx].feed_forward
            mlp.w1.weight.copy_(w1.to(device=mlp.w1.weight.device, dtype=mlp.w1.weight.dtype))
            mlp.w3.weight.copy_(w3.to(device=mlp.w3.weight.device, dtype=mlp.w3.weight.dtype))
            mlp.w2.weight.copy_(w2.to(device=mlp.w2.weight.device, dtype=mlp.w2.weight.dtype))
        export_dir = out_dir / f"exported_dd_inplace_{best_tone}"
        print(f"\n=== Exporting single-file native model -> {export_dir} ===", flush=True)
        export_standalone_model(tlab.full_omni, Path(args.model), export_dir)
        del tlab, lab
        _clear_device_cache(args.device)
        gc.collect()
        native_verification = run_native_rust_verification(
            tone_name=best_tone,
            base_model_dir=Path(args.model),
            exported_dir=export_dir,
            loop_adapter_dir=best_loop_dir,
            splits=splits,
            axis=best_axis,
            out_dir=out_dir,
        )

    final_report = {
        "task": "issue-84a-chinese-tone-expression-basersi",
        "model": args.model,
        "unrouted_baselines": {
            "zh_test": unrouted_zh_base["summary"],
            "en_test": unrouted_en_base["summary"],
        },
        "tones": tone_reports,
        "native_rust_verification": native_verification,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved #84-A report -> {report_path} ({final_report['elapsed_sec']}s)", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="BaseRSI Track 84-A Chinese tone expression internalization")
    ap.add_argument("--model", default=os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
    ap.add_argument("--output-dir", default="artifacts/looplfm3/basersi_tone_84a")
    ap.add_argument("--tones", default="gentle,emphatic")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--dd-rank", type=int, default=96)
    ap.add_argument("--lm-rank", type=int, default=48)
    ap.add_argument("--lm-rounds", type=int, default=2)
    ap.add_argument("--loop-steps", type=int, default=120)
    ap.add_argument("--skip-rust-export", action="store_true")
    ap.add_argument("--native-only", action="store_true")
    ap.add_argument("--export-and-native-only", action="store_true")
    ap.add_argument("--native-only-tone", default="emphatic")
    return ap.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
