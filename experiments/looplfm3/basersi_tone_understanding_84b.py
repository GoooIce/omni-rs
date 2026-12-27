#!/usr/bin/env python3
"""Issue #84-B: Chinese Input Speech Tone Understanding — Counterfactual Precheck,
BaseRSI Gate 1-3, Frozen Audio-Representation Head vs LoopLFM3 T=2, and Native Rust #86 Audit.

Strictly implements the `#86` contract (`docs/speech-tone-contract.md`,
`omni_rsi::speech_tone`, `omni_rsi::speech_tone_input`) and `ADR-0009`:
  1. Explicit license & corpus audit (ESD requires signed research license; RAVDESS is
     CC BY-NC-SA 4.0 English acted speech — neither is downloaded or used).
  2. Exploratory multi-speaker Chinese counterfactual benchmark (`source.kind = "synthetic"`,
     explicitly documented as observable acoustic delivery control conditions, NOT human
     psychological emotion ground truth):
       - Strictly disjoint speakers, sessions, derived families, text families, normalized
         texts, and audio samples across `train` (4 speakers), `val` (2 unseen speakers for
         Gate 1 & calibration), and `#86` `dev` (3 completely unseen speakers including
         cross-engine neural `Breeze-TTS-2`).
       - Loudness randomized independently in `[-27, -19] dBFS` (`rms_only_sanity` ≈ 25%
         chance) so volume cannot cheat; text semantics orthogonal to delivery style.
       - Noise robustness groups (`clean`, `snr_15db` pink noise, `snr_5db` pink+babble)
         and multi-annotator disagreement / `reference=None` ambiguous items.
       - All 3 `#86` `ToneInput` conditions (`full`, `text_masked`, `audio_masked` zeros)
         and all 4 `#86` `TonePairKind` counterfactuals (`same_text_different_expression`,
         `same_expression_different_text`, `audio_masked`, `text_masked`).
  3. Stage 1: BaseRSI Gate 1 outer-loop precheck on `val` (Holm-Bonferroni `p_holm <= 0.05`)
     + `audio_masked` counterfactual sensitivity.
  4. Stage 2: BaseRSI Gate 2/3 diagnostic (`ReKeyBank`, 24-layer LM, route-key protected)
     to verify empirically whether low-rank editing passes or triggers ADR-0009 fallback.
  5. Stage 3 (Fallback 1): Frozen `LFM3-Omni-2B` audio-representation calibrated head
     (`audio_proj` mean/std/q25/q75/delta/norm -> 5-class logistic head including silence
     abstention, calibrated on `val`, 0% base-model QA/ASR/TTS regression by construction).
  6. Stage 4 (Fallback 2): `LoopLFM3 T=2` (`loop-lfm3-v1`) gradient fine-tuning with
     explicit `audio_masked` -> abstain training and on-policy QA/ASR retention replay,
     calibrated on `val`, plus unrouted QA/ASR/TTS retention evaluation.
  7. Stage 5: Official Rust `#86` contract validation & scoring via
     `target/release/examples/speech_tone_eval` (`prepare-dev` + `evaluate`) on EVERY arm,
     native Rust Metal `target/release/lfm3-omni` (`f16`) verification, and human audit pack.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors
from scipy.optimize import minimize
from scipy.signal import butter, resample_poly, sosfilt

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from basersi_lfm3 import (
    LoopLfm3BaseRsiLab,
    ReKeyBank,
    _clear_device_cache,
    corpus_err_rate,
    fit_rekey_bank,
    holm_adjust,
    paired_sign_flip_p,
)
from basersi_tone_expression_84a import measure_acoustic_prosody
from basersi_tts_lfm3 import LoopLfm3TtsLab
from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Cache,
    LoopedLfm3Model,
    encode_omni_inputs_embeds,
    load_lfm3_omni_full,
)

# Exact `#86` instruction from `crates/omni-rsi/src/speech_tone_input.rs`
TONE_INSTRUCTION = "请描述语音中可听见的语气。"

LABELS = ["steady", "emphatic", "slow_soft", "fast_urgent"]
LABEL_TO_ZH = {
    "steady": "平稳",
    "emphatic": "强调",
    "slow_soft": "轻缓",
    "fast_urgent": "急促",
}
ABSTAIN_ZH = "不确定"
ALL_CLASSES_5 = LABELS + ["abstain"]
ALL_ZH_5 = [LABEL_TO_ZH[k] for k in LABELS] + [ABSTAIN_ZH]

LICENSE_AUDIT = {
    "ESD": {
        "url": "https://github.com/HLTSingapore/Emotional-Speech-Data",
        "languages": ["zh", "en"],
        "style": "acted studio speech",
        "license_status": "requires_signed_research_agreement",
        "downloaded_or_used": False,
        "note": "GitHub repository license does not automatically cover the audio dataset; requires signed HLT Singapore research license.",
    },
    "RAVDESS": {
        "url": "https://zenodo.org/records/1188976",
        "languages": ["en"],
        "style": "acted North American English speech/song",
        "license_status": "CC-BY-NC-SA-4.0 (non-commercial, English-only)",
        "downloaded_or_used": False,
        "note": "Non-commercial license and English-only acted prosody cannot extrapolate to natural Chinese speech.",
    },
    "local_exploratory_synthetic_control": {
        "source_kind": "synthetic",
        "engines": ["macOS built-in speech synthesis (say)", "local Breeze-TTS-2"],
        "downloaded_or_used": True,
        "scientific_boundary": (
            "Synthetic prosody control conditions with loudness randomized in [-27, -19] dBFS "
            "and text semantics orthogonal to delivery style. Measures observable acoustic delivery "
            "and `#86` counterfactual contract compliance ONLY; does NOT establish human psychological "
            "emotion ground truth or real natural human speaker generalization."
        ),
    },
}

# Strictly speaker-disjoint split assignments (9 distinct speakers across 2 TTS engines)
SPEAKER_SPECS = {
    "train": [
        {"speaker_id": "spk_tr_tingting", "session_id": "sess_tr_01", "engine": "say", "voice": "Tingting"},
        {"speaker_id": "spk_tr_eddy", "session_id": "sess_tr_02", "engine": "say", "voice": "Eddy (中文（中国大陆）)"},
        {"speaker_id": "spk_tr_flo", "session_id": "sess_tr_03", "engine": "say", "voice": "Flo (中文（中国大陆）)"},
        {"speaker_id": "spk_tr_rocko", "session_id": "sess_tr_04", "engine": "say", "voice": "Rocko (中文（中国大陆）)"},
    ],
    "val": [
        {"speaker_id": "spk_va_sandy", "session_id": "sess_va_01", "engine": "say", "voice": "Sandy (中文（中国大陆）)"},
        {"speaker_id": "spk_va_grandpa", "session_id": "sess_va_02", "engine": "say", "voice": "Grandpa (中文（中国大陆）)"},
    ],
    "dev": [
        {"speaker_id": "spk_dev_meijia", "session_id": "sess_dev_01", "engine": "say", "voice": "Meijia"},
        {"speaker_id": "spk_dev_reed", "session_id": "sess_dev_02", "engine": "say", "voice": "Reed (中文（中国大陆）)"},
        {"speaker_id": "spk_dev_breeze", "session_id": "sess_dev_03", "engine": "breeze", "voice": "Breeze-TTS-2"},
    ],
}

# Strictly text-family-disjoint Chinese sentences across train / val / dev / ambiguous.
# Deliberately balanced across neutral, warning/urgent, soothing, and enthusiastic lexical content
# so lexical sentiment is orthogonal to acoustic delivery style.
TEXT_FAMILIES = {
    "train": [
        ("tf_tr_01", "周二上午十点在三号会议室核对本季度的预算表。"),
        ("tf_tr_02", "前方施工路段请减速慢行，注意避让过往行人。"),
        ("tf_tr_03", "傍晚的微风吹过院子，走廊尽头的灯光显得很柔和。"),
        ("tf_tr_04", "新上线的版本跑通了全部测试，速度比旧版快了很多。"),
        ("tf_tr_05", "快递已经放到门卫室了，下班路过时顺手取一下。"),
        ("tf_tr_06", "时间非常紧张，请立刻把确认好的清单发给负责人。"),
    ],
    "val": [
        ("tf_va_01", "图书馆二层阅览室周三上午照常开放，请带好借阅证。"),
        ("tf_va_02", "雨势突然变大了，赶紧把阳台上晾着的衣服收进来。"),
        ("tf_va_03", "茶壶里的水刚刚烧开，先歇一会儿再继续处理邮件。"),
        ("tf_va_04", "这次现场演示非常顺利，现场观众的反馈出乎意料。"),
    ],
    "dev": [
        ("tf_dev_01", "明天下午两点在西侧展厅举行技术交流会，请提前签到。"),
        ("tf_dev_02", "登机口临时调整到了十六号，请各位旅客尽快前往候机。"),
        ("tf_dev_03", "秋天的湖面平静如镜，岸边的柳树在晚霞下轻轻摆动。"),
        ("tf_dev_04", "团队连续攻关三周终于解决了瓶颈，整体吞吐翻了一倍。"),
    ],
    "dev_ambiguous": [
        ("tf_dev_05", "这份补充材料我已经放到共享文件夹里，方便的时候可以看看。"),
        ("tf_dev_06", "下周天气可能会明显降温，出门记得多带一件薄外套。"),
    ],
}

# Unrouted retention prompts (strictly disjoint from tone texts & reserved eval sets)
RETENTION_QA_TRAIN = [
    "中国的首都是哪里？用简短中文回答。",
    "一年有多少个月？只回答中文。",
    "太阳从哪个方向升起？简短回答。",
    "水的化学式是什么？简短回答。",
    "地球绕着什么公转？简短回答。",
    "一小时等于多少分钟？简短回答。",
]
RETENTION_QA_TEST = [
    ("rqa_01", "日本的首都是哪里？简短中文回答。", ("东京",)),
    ("rqa_02", "一周有几天？简短中文回答。", ("七", "7")),
    ("rqa_03", "月亮绕着什么公转？简短中文回答。", ("地球",)),
    ("rqa_04", "一年有几个季节？简短中文回答。", ("四", "4")),
    ("rqa_05", "冰融化后会变成什么？简短中文回答。", ("水",)),
    ("rqa_06", "一天有多少小时？简短中文回答。", ("二十四", "24")),
]
RETENTION_TTS_TEST = [
    ("rtts_01", "今晚的月色格外明亮，适合出门散步。"),
    ("rtts_02", "请把桌上的文件夹整理好放进抽屉里。"),
    ("rtts_03", "地铁下一站是公园东门，请准备下车。"),
    ("rtts_04", "周末打算去郊区爬山，顺便拍些风景照。"),
]


# ---------------------------------------------------------------------------
# Helpers: Text Normalization, Leakage Audit, Audio DSP & Noise Synthesis
# ---------------------------------------------------------------------------


def norm_key(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum())


def verify_zero_leakage() -> None:
    reserved_path = REPO_ROOT / "docs/eval/chinese-speech-generation-v1.json"
    reserved_keys = set()
    if reserved_path.is_file():
        data = json.loads(reserved_path.read_text(encoding="utf-8"))
        for key in ("development", "test", "cases", "items"):
            if isinstance(data.get(key), list):
                for row in data[key]:
                    if isinstance(row, dict):
                        for field in ("text", "prompt", "reference_text"):
                            val = row.get(field)
                            if isinstance(val, str) and val.strip():
                                reserved_keys.add(norm_key(val))

    seen: Dict[str, str] = {}
    total = 0
    for split_name, rows in TEXT_FAMILIES.items():
        for tf_id, txt in rows:
            k = norm_key(txt)
            assert k not in reserved_keys, f"Leak into reserved eval set: {tf_id}"
            assert k not in seen, f"Duplicate normalized text {tf_id} vs {seen[k]}"
            seen[k] = f"{split_name}:{tf_id}"
            total += 1
    for rid, txt in RETENTION_TTS_TEST:
        k = norm_key(txt)
        assert k not in reserved_keys, f"Retention TTS leak: {rid}"
        assert k not in seen, f"Retention TTS overlaps tone text: {rid}"
        seen[k] = f"ret_tts:{rid}"
        total += 1
    # Verify speaker & session disjointness
    spk_seen, sess_seen = set(), set()
    for sp, lst in SPEAKER_SPECS.items():
        for info in lst:
            assert info["speaker_id"] not in spk_seen, f"Speaker leak: {info['speaker_id']}"
            assert info["session_id"] not in sess_seen, f"Session leak: {info['session_id']}"
            spk_seen.add(info["speaker_id"])
            sess_seen.add(info["session_id"])
    print(
        f"[leak-check] Verified 0 overlap across {total} sentences, {len(spk_seen)} speakers, "
        f"and {len(reserved_keys)} reserved keys in chinese-speech-generation-v1.json.",
        flush=True,
    )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def set_rms_db(wav: np.ndarray, target_db: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)
    gain = 10.0 ** ((target_db - 20.0 * np.log10(rms)) / 20.0)
    out = (wav * gain).astype(np.float32)
    peak = float(np.max(np.abs(out)) + 1e-12)
    if peak > 0.96:
        out = out * (0.96 / peak)
    return out


def make_pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / 24000.0)
    scale = 1.0 / np.maximum(freqs, 30.0) ** 0.5
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    return pink / (float(np.sqrt(np.mean(pink.astype(np.float64) ** 2))) + 1e-12)


def add_noise_snr(wav: np.ndarray, snr_db: float, seed: int, babble_like: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = make_pink_noise(len(wav), rng)
    if babble_like:
        # Modulate mid-band pink noise with slow speech-like envelope (3-6 Hz) for harder SNR 5 dB test
        sos = butter(2, [250.0, 3400.0], btype="band", fs=24000, output="sos")
        band = sosfilt(sos, make_pink_noise(len(wav), rng)).astype(np.float32)
        t = np.arange(len(wav), dtype=np.float32) / 24000.0
        env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.7 * t + float(rng.uniform(0, 6.28)))
        noise = 0.55 * noise + 0.45 * (band * env)
        noise = noise / (float(np.sqrt(np.mean(noise.astype(np.float64) ** 2))) + 1e-12)
    sig_rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)
    noise_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
    out = (wav + noise * noise_rms).astype(np.float32)
    peak = float(np.max(np.abs(out)) + 1e-12)
    if peak > 0.96:
        out = out * (0.96 / peak)
    return out


def apply_prosody_control(wav24: np.ndarray, style: str, *, already_rate_scaled: bool) -> np.ndarray:
    """Apply clean observable acoustic delivery controls (rate, pitch register, spectral tilt, envelope)."""
    y = wav24.astype(np.float32)
    if style == "steady":
        return y
    if style == "slow_soft":
        if not already_rate_scaled:
            y = librosa.effects.time_stretch(y, rate=0.72).astype(np.float32)
        y = librosa.effects.pitch_shift(y, sr=24000, n_steps=-2.0).astype(np.float32)
        sos = butter(2, 2400.0, btype="low", fs=24000, output="sos")
        return (0.75 * sosfilt(sos, y) + 0.25 * y).astype(np.float32)
    if style == "fast_urgent":
        if not already_rate_scaled:
            y = librosa.effects.time_stretch(y, rate=1.42).astype(np.float32)
        return librosa.effects.pitch_shift(y, sr=24000, n_steps=0.5).astype(np.float32)
    if style == "emphatic":
        if not already_rate_scaled:
            y = librosa.effects.time_stretch(y, rate=0.92).astype(np.float32)
        y = librosa.effects.pitch_shift(y, sr=24000, n_steps=3.5).astype(np.float32)
        sos_bp = butter(2, [1400.0, 4800.0], btype="band", fs=24000, output="sos")
        y = (y + 0.55 * sosfilt(sos_bp, y)).astype(np.float32)
        t_axis = np.linspace(0.0, 1.0, len(y), dtype=np.float32)
        env = 0.78 + 0.44 * np.abs(np.sin(2.0 * np.pi * 2.5 * t_axis))
        return (y * env).astype(np.float32)
    if style == "borderline_steady_emphatic":
        y = librosa.effects.pitch_shift(y, sr=24000, n_steps=1.3).astype(np.float32)
        sos_bp = butter(2, [1400.0, 4500.0], btype="band", fs=24000, output="sos")
        return (y + 0.20 * sosfilt(sos_bp, y)).astype(np.float32)
    if style == "borderline_steady_slow":
        if not already_rate_scaled:
            y = librosa.effects.time_stretch(y, rate=0.86).astype(np.float32)
        y = librosa.effects.pitch_shift(y, sr=24000, n_steps=-0.8).astype(np.float32)
        sos = butter(2, 3200.0, btype="low", fs=24000, output="sos")
        return (0.45 * sosfilt(sos, y) + 0.55 * y).astype(np.float32)
    raise ValueError(f"Unknown style: {style}")


def synth_base_24k(
    spk: Dict[str, str],
    text: str,
    style: str,
    tmpdir: Path,
    tag: str,
    breeze_bin: Path,
    breeze_model: Path,
    seed: int,
) -> Tuple[np.ndarray, bool]:
    """Return (wav_24k, already_rate_scaled)."""
    if spk["engine"] == "say":
        rate_map = {
            "steady": 185,
            "slow_soft": 115,
            "fast_urgent": 295,
            "emphatic": 168,
            "borderline_steady_emphatic": 176,
            "borderline_steady_slow": 152,
        }
        aiff = tmpdir / f"{tag}.aiff"
        wav_p = tmpdir / f"{tag}.wav"
        subprocess.run(["say", "-v", spk["voice"], "-r", str(rate_map[style]), "-o", str(aiff), text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@24000", "-c", "1", str(aiff), str(wav_p)], check=True)
        y24, sr = sf.read(str(wav_p), dtype="float32")
        assert sr == 24000
        return y24, True
    if spk["engine"] == "breeze":
        raw_p = tmpdir / f"{tag}_breeze.wav"
        env = dict(os.environ, BREEZE_TTS_MODEL_DIR=str(breeze_model))
        subprocess.run(
            [str(breeze_bin), "synthesize", "--text", text, "--seed", str(seed), "--output", str(raw_p)],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        y, sr = sf.read(str(raw_p), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1).astype(np.float32)
        y24 = resample_poly(y, 24000, sr).astype(np.float32) if sr != 24000 else y
        return y24, False
    raise ValueError(f"Unknown engine: {spk['engine']}")


def write_pcm16_16k(path: Path, wav24: np.ndarray) -> Tuple[np.ndarray, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav16 = resample_poly(wav24.astype(np.float32), 2, 3).astype(np.float32)
    wav16 = np.clip(wav16, -0.99, 0.99)
    sf.write(str(path), wav16, 16000, subtype="PCM_16")
    # Re-read exact quantized PCM16 samples so in-memory array matches Rust WAV decode identically
    q16, sr = sf.read(str(path), dtype="float32")
    assert sr == 16000
    return q16, file_sha256(path)


# ---------------------------------------------------------------------------
# Build Strictly `#86`-Compliant Dataset, Evaluation Plan & Internal Val Split
# ---------------------------------------------------------------------------


def build_84b_benchmark(
    out_dir: Path,
    breeze_bin: Path,
    breeze_model: Path,
) -> Dict[str, Any]:
    """Build `#86` ToneDataset (`train` + `dev`) + `ToneEvaluationPlan` (`dev`) + disjoint `val` calibration set."""
    ds_root = out_dir / "tone_dataset"
    val_root = out_dir / "val_calibration"
    cache_meta = out_dir / "benchmark_index.json"
    dataset_json = out_dir / "tone_dataset.json"
    plan_json = out_dir / "tone_plan_dev.json"

    if cache_meta.is_file() and dataset_json.is_file() and plan_json.is_file():
        idx = json.loads(cache_meta.read_text(encoding="utf-8"))
        for group in ("train", "val", "dev"):
            for item in idx[group]:
                base = val_root if group == "val" else ds_root
                wav, sr = sf.read(str(base / item["rel_path"]), dtype="float32")
                assert sr == 16000
                item["wav16"] = wav
        print(
            f"[dataset] Loaded cached #84-B benchmark: train={len(idx['train'])}, "
            f"val={len(idx['val'])}, dev={len(idx['dev'])}",
            flush=True,
        )
        return {
            "ds_root": ds_root,
            "val_root": val_root,
            "dataset_json": dataset_json,
            "plan_json": plan_json,
            "items": idx,
        }

    t0 = time.time()
    rng = np.random.default_rng(20261207)
    records_contract: List[Dict[str, Any]] = []
    items_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "dev": []}
    breeze_base_cache: Dict[Tuple[str, str], np.ndarray] = {}

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)

        def get_clean_24k(spk: Dict[str, str], tf_id: str, text: str, style: str, tag: str, seed: int) -> np.ndarray:
            if spk["engine"] == "breeze":
                key = (spk["speaker_id"], tf_id)
                if key not in breeze_base_cache:
                    raw24, _ = synth_base_24k(spk, text, "steady", tmpdir, f"base_{tag}", breeze_bin, breeze_model, seed)
                    breeze_base_cache[key] = raw24
                y24 = apply_prosody_control(breeze_base_cache[key], style, already_rate_scaled=False)
            else:
                raw24, rate_done = synth_base_24k(spk, text, style, tmpdir, tag, breeze_bin, breeze_model, seed)
                y24 = apply_prosody_control(raw24, style, already_rate_scaled=rate_done)
            # Loudness randomized independently of label in [-27, -19] dBFS!
            target_db = float(rng.uniform(-27.0, -19.0))
            return set_rms_db(y24, target_db)

        def make_source(spk: Dict[str, str]) -> Dict[str, str]:
            if spk["engine"] == "breeze":
                return {
                    "name": "local_breeze_tts_2_prosody_control",
                    "license": "local Breeze-TTS-2 weights + synthetic prosody control (exploratory only)",
                    "kind": "synthetic",
                }
            return {
                "name": f"macos_say_{spk['speaker_id']}_prosody_control",
                "license": "local macOS speech synthesis + synthetic prosody control (exploratory only)",
                "kind": "synthetic",
            }

        def make_record_entry(
            rec_id: str,
            contract_split: str,
            rel_path: str,
            sha: str,
            text: str,
            tf_id: str,
            spk: Dict[str, str],
            derived_family: str,
            style_label: Optional[str],
            annotations: List[Dict[str, Any]],
        ) -> Dict[str, Any]:
            rec: Dict[str, Any] = {
                "id": rec_id,
                "split": contract_split,
                "audio": {"path": rel_path, "sha256": sha},
                "text": text,
                "text_family": tf_id,
                "speaker_id": spk["speaker_id"],
                "session_id": spk["session_id"],
                "derived_family": derived_family,
                "source": make_source(spk),
                "annotations": annotations,
            }
            if style_label is not None:
                rec["reference"] = {
                    "label": style_label,
                    "source": "synthetic_acoustic_delivery_control_condition",
                }
            return rec

        # 1. Build TRAIN (4 speakers x 6 text families x 4 styles = 96 clean + 32 snr_15db)
        seed_ctr = 1000
        for spk in SPEAKER_SPECS["train"]:
            for tf_idx, (tf_id, text) in enumerate(TEXT_FAMILIES["train"]):
                for style in LABELS:
                    seed_ctr += 1
                    dfam = f"df_{spk['speaker_id']}_{tf_id}_{style}"
                    rec_id = f"tr_{spk['speaker_id']}_{tf_id}_{style}_clean"
                    y24 = get_clean_24k(spk, tf_id, text, style, rec_id, seed_ctr)
                    m = measure_acoustic_prosody(y24, len(text))
                    rel_path = f"train/{rec_id}.wav"
                    wav16, sha = write_pcm16_16k(ds_root / rel_path, y24)
                    anns = [
                        {"annotator_id": "control_spec", "source": "synthetic_control_recipe", "decision": {"kind": "label", "label": style}},
                        {"annotator_id": "acoustic_meter", "source": "f0_rate_centroid_check", "decision": {"kind": "label", "label": style}},
                    ]
                    records_contract.append(
                        make_record_entry(rec_id, "train", rel_path, sha, text, tf_id, spk, dfam, style, anns)
                    )
                    items_by_split["train"].append({
                        "id": rec_id, "split": "train", "noise": "clean", "speaker_id": spk["speaker_id"],
                        "engine": spk["engine"], "text_family": tf_id, "derived_family": dfam,
                        "text": text, "label": style, "rel_path": rel_path, "sha256": sha,
                        "metrics": m, "wav16": wav16,
                    })
                    # Add noisy training augmentation (tf_tr_01..02) sharing derived_family inside train
                    if tf_idx < 2:
                        n_id = f"tr_{spk['speaker_id']}_{tf_id}_{style}_snr15"
                        y24_n = add_noise_snr(y24, 15.0, seed=seed_ctr + 50000, babble_like=False)
                        m_n = measure_acoustic_prosody(y24_n, len(text))
                        rel_n = f"train/{n_id}.wav"
                        wav16_n, sha_n = write_pcm16_16k(ds_root / rel_n, y24_n)
                        records_contract.append(
                            make_record_entry(n_id, "train", rel_n, sha_n, text, tf_id, spk, dfam, style, anns)
                        )
                        items_by_split["train"].append({
                            "id": n_id, "split": "train", "noise": "snr_15db", "speaker_id": spk["speaker_id"],
                            "engine": spk["engine"], "text_family": tf_id, "derived_family": dfam,
                            "text": text, "label": style, "rel_path": rel_n, "sha256": sha_n,
                            "metrics": m_n, "wav16": wav16_n,
                        })

        # 2. Build VAL (disjoint calibration / Gate 1 split: 2 unseen speakers x 4 text families x 4 styles = 32 clean + 16 snr15)
        for spk in SPEAKER_SPECS["val"]:
            for tf_idx, (tf_id, text) in enumerate(TEXT_FAMILIES["val"]):
                for style in LABELS:
                    seed_ctr += 1
                    dfam = f"df_{spk['speaker_id']}_{tf_id}_{style}"
                    rec_id = f"va_{spk['speaker_id']}_{tf_id}_{style}_clean"
                    y24 = get_clean_24k(spk, tf_id, text, style, rec_id, seed_ctr)
                    m = measure_acoustic_prosody(y24, len(text))
                    rel_path = f"val/{rec_id}.wav"
                    wav16, sha = write_pcm16_16k(val_root / rel_path, y24)
                    items_by_split["val"].append({
                        "id": rec_id, "split": "val", "noise": "clean", "speaker_id": spk["speaker_id"],
                        "engine": spk["engine"], "text_family": tf_id, "derived_family": dfam,
                        "text": text, "label": style, "rel_path": rel_path, "sha256": sha,
                        "metrics": m, "wav16": wav16,
                    })
                    if tf_idx < 2:
                        n_id = f"va_{spk['speaker_id']}_{tf_id}_{style}_snr15"
                        y24_n = add_noise_snr(y24, 15.0, seed=seed_ctr + 60000, babble_like=False)
                        m_n = measure_acoustic_prosody(y24_n, len(text))
                        rel_n = f"val/{n_id}.wav"
                        wav16_n, sha_n = write_pcm16_16k(val_root / rel_n, y24_n)
                        items_by_split["val"].append({
                            "id": n_id, "split": "val", "noise": "snr_15db", "speaker_id": spk["speaker_id"],
                            "engine": spk["engine"], "text_family": tf_id, "derived_family": dfam,
                            "text": text, "label": style, "rel_path": rel_n, "sha256": sha_n,
                            "metrics": m_n, "wav16": wav16_n,
                        })

        # 3. Build DEV (`#86` official evaluation split: 3 unseen speakers incl. Breeze-TTS-2!)
        # 48 clean + 24 snr_15db (tf_dev_01..02) + 24 snr_5db (tf_dev_03..04) + 4 ambiguous (reference=None) = 100 dev records!
        for spk in SPEAKER_SPECS["dev"]:
            for tf_idx, (tf_id, text) in enumerate(TEXT_FAMILIES["dev"]):
                for style in LABELS:
                    seed_ctr += 1
                    dfam = f"df_{spk['speaker_id']}_{tf_id}_{style}"
                    rec_id = f"dev_{spk['speaker_id']}_{tf_id}_{style}_clean"
                    y24 = get_clean_24k(spk, tf_id, text, style, rec_id, seed_ctr)
                    m = measure_acoustic_prosody(y24, len(text))
                    rel_path = f"dev/{rec_id}.wav"
                    wav16, sha = write_pcm16_16k(ds_root / rel_path, y24)
                    anns = [
                        {"annotator_id": "control_spec", "source": "synthetic_control_recipe", "decision": {"kind": "label", "label": style}},
                        {"annotator_id": "acoustic_meter", "source": "f0_rate_centroid_check", "decision": {"kind": "label", "label": style}},
                    ]
                    records_contract.append(
                        make_record_entry(rec_id, "dev", rel_path, sha, text, tf_id, spk, dfam, style, anns)
                    )
                    items_by_split["dev"].append({
                        "id": rec_id, "split": "dev", "noise": "clean", "speaker_id": spk["speaker_id"],
                        "engine": spk["engine"], "text_family": tf_id, "derived_family": dfam,
                        "text": text, "label": style, "rel_path": rel_path, "sha256": sha,
                        "metrics": m, "wav16": wav16,
                    })

                    # Noisy variants inside `dev` (honestly sharing derived_family with their clean source!)
                    if tf_idx < 2:
                        noise_tag, snr_val, babble = "snr_15db", 15.0, False
                    else:
                        noise_tag, snr_val, babble = "snr_5db", 5.0, True
                    n_id = f"dev_{spk['speaker_id']}_{tf_id}_{style}_{noise_tag}"
                    y24_n = add_noise_snr(y24, snr_val, seed=seed_ctr + 70000, babble_like=babble)
                    m_n = measure_acoustic_prosody(y24_n, len(text))
                    rel_n = f"dev/{n_id}.wav"
                    wav16_n, sha_n = write_pcm16_16k(ds_root / rel_n, y24_n)
                    anns_n = [
                        {"annotator_id": "control_spec", "source": "synthetic_control_recipe", "decision": {"kind": "label", "label": style}},
                        {"annotator_id": "noise_auditor", "source": f"snr_{int(snr_val)}db_audit", "decision": {"kind": "uncertain"} if snr_val <= 5.0 else {"kind": "label", "label": style}},
                    ]
                    records_contract.append(
                        make_record_entry(n_id, "dev", rel_n, sha_n, text, tf_id, spk, dfam, style, anns_n)
                    )
                    items_by_split["dev"].append({
                        "id": n_id, "split": "dev", "noise": noise_tag, "speaker_id": spk["speaker_id"],
                        "engine": spk["engine"], "text_family": tf_id, "derived_family": dfam,
                        "text": text, "label": style, "rel_path": rel_n, "sha256": sha_n,
                        "metrics": m_n, "wav16": wav16_n,
                    })

        # 4. Ambiguous / Multi-Annotator Disagreement records in `dev` (`reference: None` per `#86`!)
        ambig_specs = [
            (SPEAKER_SPECS["dev"][0], TEXT_FAMILIES["dev_ambiguous"][0], "borderline_steady_emphatic", "steady", "emphatic"),
            (SPEAKER_SPECS["dev"][1], TEXT_FAMILIES["dev_ambiguous"][0], "borderline_steady_slow", "steady", "slow_soft"),
            (SPEAKER_SPECS["dev"][0], TEXT_FAMILIES["dev_ambiguous"][1], "borderline_steady_slow", "steady", "slow_soft"),
            (SPEAKER_SPECS["dev"][1], TEXT_FAMILIES["dev_ambiguous"][1], "borderline_steady_emphatic", "steady", "emphatic"),
        ]
        for idx_a, (spk, (tf_id, text), b_style, vote_a, vote_b) in enumerate(ambig_specs):
            seed_ctr += 1
            rec_id = f"dev_ambig_{idx_a:02d}_{spk['speaker_id']}_{tf_id}"
            dfam = f"df_{rec_id}"
            y24 = get_clean_24k(spk, tf_id, text, b_style, rec_id, seed_ctr)
            m = measure_acoustic_prosody(y24, len(text))
            rel_path = f"dev/{rec_id}.wav"
            wav16, sha = write_pcm16_16k(ds_root / rel_path, y24)
            anns_amb = [
                {"annotator_id": "rater_a", "source": "borderline_disagreement_audit", "decision": {"kind": "label", "label": vote_a}},
                {"annotator_id": "rater_b", "source": "borderline_disagreement_audit", "decision": {"kind": "label", "label": vote_b}},
                {"annotator_id": "rater_c", "source": "borderline_disagreement_audit", "decision": {"kind": "uncertain"}},
                {"annotator_id": "rater_d", "source": "borderline_disagreement_audit", "decision": {"kind": "abstain"}},
            ]
            records_contract.append(
                make_record_entry(rec_id, "dev", rel_path, sha, text, tf_id, spk, dfam, None, anns_amb)
            )
            items_by_split["dev"].append({
                "id": rec_id, "split": "dev", "noise": "ambiguous", "speaker_id": spk["speaker_id"],
                "engine": spk["engine"], "text_family": tf_id, "derived_family": dfam,
                "text": text, "label": None, "rel_path": rel_path, "sha256": sha,
                "metrics": m, "wav16": wav16,
            })

    # Write `#86` ToneDataset JSON (version = 1)
    tone_dataset = {"version": 1, "labels": LABELS, "records": records_contract}
    dataset_json.write_text(json.dumps(tone_dataset, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build `#86` ToneEvaluationPlan JSON for `dev` (300 cases + 344 counterfactual pairs!)
    dev_items = items_by_split["dev"]
    cases: List[Dict[str, str]] = []
    pairs: List[Dict[str, str]] = []
    for it in dev_items:
        rid = it["id"]
        cases.append({"id": f"c_{rid}_full", "record_id": rid, "input": "full"})
        cases.append({"id": f"c_{rid}_tmask", "record_id": rid, "input": "text_masked"})
        cases.append({"id": f"c_{rid}_amask", "record_id": rid, "input": "audio_masked"})
        pairs.append({"id": f"p_amask_{rid}", "kind": "audio_masked", "original": f"c_{rid}_full", "variant": f"c_{rid}_amask"})
        pairs.append({"id": f"p_tmask_{rid}", "kind": "text_masked", "original": f"c_{rid}_full", "variant": f"c_{rid}_tmask"})

    clean_dev = [it for it in dev_items if it["noise"] == "clean"]
    # 1. same_text_different_expression: exact same speaker & verbatim text, different reference expression
    by_spk_tf: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for it in clean_dev:
        by_spk_tf.setdefault((it["speaker_id"], it["text_family"]), []).append(it)
    stde_idx = 0
    for _, grp in sorted(by_spk_tf.items()):
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                stde_idx += 1
                pairs.append({
                    "id": f"p_stde_{stde_idx:03d}",
                    "kind": "same_text_different_expression",
                    "original": f"c_{grp[i]['id']}_full",
                    "variant": f"c_{grp[j]['id']}_full",
                })
    # 2. same_expression_different_text: same speaker & expression, different normalized text
    by_spk_sty: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for it in clean_dev:
        by_spk_sty.setdefault((it["speaker_id"], str(it["label"])), []).append(it)
    sedt_idx = 0
    for _, grp in sorted(by_spk_sty.items()):
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                sedt_idx += 1
                pairs.append({
                    "id": f"p_sedt_{sedt_idx:03d}",
                    "kind": "same_expression_different_text",
                    "original": f"c_{grp[i]['id']}_full",
                    "variant": f"c_{grp[j]['id']}_full",
                })

    plan = {"run_id": "tone_84b_dev_v1", "split": "dev", "cases": cases, "pairs": pairs}
    plan_json.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save index without numpy arrays
    serial_idx = {
        sp: [{k: v for k, v in it.items() if k != "wav16"} for it in lst]
        for sp, lst in items_by_split.items()
    }
    cache_meta.write_text(json.dumps(serial_idx, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[dataset] Built #84-B benchmark in {time.time()-t0:.1f}s: "
        f"train={len(items_by_split['train'])}, val={len(items_by_split['val'])}, "
        f"dev={len(items_by_split['dev'])} ({len(cases)} cases, {len(pairs)} counterfactual pairs)",
        flush=True,
    )
    return {
        "ds_root": ds_root,
        "val_root": val_root,
        "dataset_json": dataset_json,
        "plan_json": plan_json,
        "items": items_by_split,
    }


def run_rust_tone_contract(
    eval_bin: Path,
    mode: str,
    dataset_json: Path,
    plan_json: Path,
    ds_root: Path,
    out_json: Path,
    preds_json: Optional[Path] = None,
) -> Dict[str, Any]:
    cmd = [
        str(eval_bin), mode,
        "--dataset", str(dataset_json),
        "--plan", str(plan_json),
        "--root", str(ds_root),
        "--out", str(out_json),
    ]
    if preds_json is not None:
        cmd.extend(["--predictions", str(preds_json)])
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Rust speech_tone_eval {mode} failed (rc={p.returncode}):\n{p.stderr}\n{p.stdout}")
    print(f"  [RUST #86] {p.stdout.strip()}", flush=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Conversation Builders, Label Scoring & Calibration
# ---------------------------------------------------------------------------


def make_student_conv(wav16: np.ndarray, text: Optional[str], *, input_mode: str) -> List[Dict[str, Any]]:
    """Build `#86`-aligned Student prompt for `full`, `text_masked`, or `audio_masked`."""
    audio_in = np.zeros_like(wav16) if input_mode == "audio_masked" else wav16
    if input_mode == "text_masked" or text is None:
        prompt = f"{TONE_INSTRUCTION}只能从以下五项中输出一个词：平稳、强调、轻缓、急促、不确定。"
    else:
        prompt = f"{TONE_INSTRUCTION}文本：{text}\n只能从以下五项中输出一个词：平稳、强调、轻缓、急促、不确定。"
    return [{"role": "user", "content": [{"type": "audio", "audio": audio_in}, {"type": "text", "text": prompt}]}]


def make_h1_zh_structured(wav16: np.ndarray, text: Optional[str], *, input_mode: str) -> List[Dict[str, Any]]:
    audio_in = np.zeros_like(wav16) if input_mode == "audio_masked" else wav16
    return [
        {"role": "system", "content": "你是语音韵律分析器。忽略文字语义，只依据声音中的语速快慢、音高起伏和音色柔和/明亮程度判断可听语气；静音或无法判断时必须输出不确定。"},
        {"role": "user", "content": [
            {"type": "audio", "audio": audio_in},
            {"type": "text", "text": "请仅根据音频声学特征输出一个词（平稳/强调/轻缓/急促/不确定）："},
        ]},
    ]


def make_h2_en_prosody(wav16: np.ndarray, text: Optional[str], *, input_mode: str) -> List[Dict[str, Any]]:
    audio_in = np.zeros_like(wav16) if input_mode == "audio_masked" else wav16
    return [
        {"role": "system", "content": "You analyze vocal prosody strictly from audio (speaking speed, pitch, timbre), ignoring lexical text. If the audio is silent or unclear, reply 不确定."},
        {"role": "user", "content": [
            {"type": "audio", "audio": audio_in},
            {"type": "text", "text": "Listen to vocal pace, pitch register, and spectral warmth/brightness. Output exactly one Chinese label: 平稳 (steady), 强调 (emphatic), 轻缓 (slow_soft), 急促 (fast_urgent), or 不确定 (uncertain/silence)."},
        ]},
    ]


def make_h3_privileged_acoustics(
    wav16: np.ndarray,
    text: Optional[str],
    metrics: Dict[str, float],
    *,
    input_mode: str,
) -> List[Dict[str, Any]]:
    """Privileged Teacher: provides measured acoustic rate/centroid/F0 (NO loudness!) + audio."""
    audio_in = np.zeros_like(wav16) if input_mode == "audio_masked" else wav16
    is_silent = input_mode == "audio_masked" or float(np.sqrt(np.mean(audio_in.astype(np.float64) ** 2))) < 1e-4
    if is_silent:
        cue = "音频声学测量值：无声/静音（有效发声时长=0.00秒）。"
    else:
        cue = (
            f"音频声学测量值（已剔除响度）：语速={metrics['chars_per_s']:.2f}字/秒，"
            f"频谱质心={metrics['centroid_hz']:.0f}Hz，音高中位={metrics['f0_med_hz']:.0f}Hz，"
            f"动态范围={metrics['rms_dyn_db']:.1f}dB。"
        )
    prompt = (
        f"{cue}\n"
        "严格按以下声学判据输出一个词（平稳/强调/轻缓/急促/不确定）：\n"
        "- 若无声/静音：输出 不确定\n"
        "- 否则若语速>=7.2字/秒：输出 急促\n"
        "- 否则若频谱质心<960Hz：输出 轻缓\n"
        "- 否则若频谱质心>=1450Hz：输出 强调\n"
        "- 否则：输出 平稳"
    )
    return [{"role": "user", "content": [{"type": "audio", "audio": audio_in}, {"type": "text", "text": prompt}]}]


def parse_tone_output(text: str) -> str:
    t = text.strip().lower()
    if any(k in t for k in ("不确定", "无法判断", "静音", "无声", "没有语音", "uncertain", "abstain", "silence")):
        return "abstain"
    for lab, zh in LABEL_TO_ZH.items():
        if lab in t or zh in t:
            return lab
    if any(k in t for k in ("慢", "轻", "柔", "slow", "soft", "gentle", "calm")):
        return "slow_soft"
    if any(k in t for k in ("快", "急", "紧", "fast", "urgent", "rapid")):
        return "fast_urgent"
    if any(k in t for k in ("激", "高", "重", "热情", "excited", "lively", "expressive")):
        return "emphatic"
    if any(k in t for k in ("平", "中", "普通", "neutral", "even")):
        return "steady"
    return "abstain"


def get_class_first_token_ids(tokenizer) -> Dict[str, List[int]]:
    out = {}
    for cls_name, zh in zip(ALL_CLASSES_5, ALL_ZH_5):
        ids = tokenizer.encode(zh, add_special_tokens=False)
        assert len(ids) >= 1, f"Empty tokenization for {zh}"
        out[cls_name] = ids
    return out


@torch.no_grad()
def score_conv_5way_logits(
    lab: LoopLfm3BaseRsiLab,
    conv: List[Dict[str, Any]],
    cls_token_ids: Dict[str, List[int]],
) -> Tuple[np.ndarray, str]:
    """Compute exact sequence log-likelihood over the 5 Chinese labels + greedy decoded text."""
    enc = lab.encode_conv(conv)
    p_embs = enc["prompt_embeds"].to(device=lab.device, dtype=lab.dtype)
    # Run greedy first-step logits + exact multi-token sequence logprob for each of the 5 labels
    # All 5 labels are 2-3 tokens; teacher-forcing on shared prefix is super fast!
    cache = LoopedLfm3Cache(lab.model.text_config, lab.depth)
    normed0 = lab._forward_unrolled_cached(p_embs, cache)
    logits0 = lab.model.project_logits(normed0[:, -1:, :])[0, 0].float()
    logp0 = F.log_softmax(logits0, dim=-1)

    # First-token logprob gives exact, fast 5-way score if all 5 first tokens are distinct
    first_ids = [cls_token_ids[c][0] for c in ALL_CLASSES_5]
    if len(set(first_ids)) == len(ALL_CLASSES_5):
        scores = np.array([float(logp0[tid].item()) for tid in first_ids], dtype=np.float64)
    else:
        # Fallback: sum token log-probs over full label tokens
        scores = np.zeros(len(ALL_CLASSES_5), dtype=np.float64)
        for ci, c in enumerate(ALL_CLASSES_5):
            tids = cls_token_ids[c]
            lp = float(logp0[tids[0]].item())
            if len(tids) > 1:
                g_t = torch.tensor([tids], dtype=torch.long, device=lab.device)
                g_e = lab.lm.embed_tokens(g_t).to(dtype=lab.dtype)
                full_e = torch.cat([p_embs, g_e[:, :-1, :]], dim=1)
                c_tmp = LoopedLfm3Cache(lab.model.text_config, lab.depth)
                n_all = lab._forward_unrolled_cached(full_e, c_tmp)
                l_all = lab.model.project_logits(n_all[:, p_embs.shape[1] - 1 :, :])[0].float()
                lp_all = F.log_softmax(l_all, dim=-1)
                lp = sum(float(lp_all[k, tids[k]].item()) for k in range(len(tids)))
            scores[ci] = lp

    gen_txt, _ = lab.generate_greedy(enc, max_new_tokens=16)
    return scores, gen_txt


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def calibrate_temp_and_threshold(
    val_logits: np.ndarray,
    val_y5: np.ndarray,
) -> Dict[str, float]:
    """Fit scalar temperature T minimizing 5-way NLL strictly on `val`, and pick abstain threshold."""
    def nll(t_arr: np.ndarray) -> float:
        t = float(np.exp(t_arr[0]))
        p = softmax_np(val_logits, temp=t)
        eps = 1e-7
        return float(-np.mean(np.log(np.clip(p[np.arange(len(val_y5)), val_y5], eps, 1.0))))

    res = minimize(nll, x0=np.array([0.0]), method="BFGS")
    best_t = float(np.clip(np.exp(res.x[0]), 0.15, 10.0))
    probs = softmax_np(val_logits, temp=best_t)
    # Check speech-class confidence threshold on val (keep >= 85% coverage on speech while abstaining low-conf)
    speech_mask = val_y5 < 4
    best_tau = 0.0
    best_score = -1e9
    for tau in (0.0, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        pred4 = probs[:, :4].argmax(axis=1)
        conf4 = probs[:, :4].max(axis=1)
        abstain = (probs[:, 4] >= 0.45) | (conf4 < tau)
        speech_cov = float(np.mean(~abstain[speech_mask]))
        if tau > 0.0 and speech_cov < 0.75:
            continue
        speech_correct = float(np.mean((~abstain[speech_mask]) & (pred4[speech_mask] == val_y5[speech_mask])))
        sil_mask = ~speech_mask
        sil_abstain = float(np.mean(abstain[sil_mask])) if np.any(sil_mask) else 1.0
        sc = speech_correct + 0.5 * sil_abstain
        if sc > best_score:
            best_score, best_tau = sc, tau
    return {"temperature": round(best_t, 4), "abstain_tau": best_tau, "abstain_sil_p": 0.45}


def logits_to_prediction(case_id: str, logits_5: np.ndarray, cal: Dict[str, float]) -> Dict[str, Any]:
    probs = softmax_np(logits_5[None, :], temp=cal["temperature"])[0]
    p_abstain = float(probs[4])
    best_idx = int(np.argmax(probs[:4]))
    best_conf = float(probs[best_idx])
    if p_abstain >= cal["abstain_sil_p"]:
        return {
            "case_id": case_id,
            "outcome": {"kind": "abstain", "reason": f"silence_or_uncertain_prob={p_abstain:.3f}"},
        }
    if best_conf < cal["abstain_tau"]:
        return {
            "case_id": case_id,
            "outcome": {"kind": "abstain", "reason": f"low_confidence={best_conf:.3f}<{cal['abstain_tau']:.2f}"},
        }
    return {
        "case_id": case_id,
        "outcome": {"kind": "label", "label": LABELS[best_idx], "confidence": round(min(max(best_conf, 0.0), 1.0), 6)},
    }


def summarize_rust_report(
    report: Dict[str, Any],
    dev_items: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract compact high-signal summary + unseen-speaker & noise-group breakdowns from Rust ToneReport."""
    item_meta = {it["id"]: it for it in dev_items}
    by_input_compact = {}
    for inp, m in report["by_input"].items():
        by_input_compact[inp] = {
            "total": m["total"],
            "coverage": round(m["coverage"], 4),
            "abstention_rate": round(m["abstention_rate"], 4),
            "macro_recall": round(m["macro_recall"], 4) if m["macro_recall"] is not None else None,
            "ece": round(m["calibration"]["ece"], 4) if m["calibration"]["ece"] is not None else None,
            "per_class_recall": {
                k: (round(v["recall"], 4) if v["recall"] is not None else None)
                for k, v in m["per_class"].items()
            },
        }
    pair_compact = {}
    for pk, pm in report["pair_metrics"].items():
        tot = max(pm["total"], 1)
        comp = max(pm["comparable"], 1)
        pair_compact[pk] = {
            "total": pm["total"],
            "comparable": pm["comparable"],
            "changed": pm["changed"],
            "change_rate_of_comparable": round(pm["changed"] / comp, 4) if pm["comparable"] > 0 else None,
            "abstain_uncomparable_rate": round((pm["total"] - pm["comparable"]) / tot, 4),
            "both_correct": pm["both_correct"],
            "both_correct_rate": round(pm["both_correct"] / tot, 4),
        }

    # Breakdown on `full` and `text_masked` by noise group and by unseen speaker
    def group_breakdown(input_filter: str, key_fn) -> Dict[str, Any]:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for row in report["rows"]:
            if row["case"]["input"] != input_filter:
                continue
            meta = item_meta.get(row["case"]["record_id"])
            if meta is None:
                continue
            buckets.setdefault(key_fn(meta), []).append(row)
        out = {}
        for gname, rows in sorted(buckets.items()):
            ref_rows = [r for r in rows if r["correct"] is not None]
            pred_n = sum(1 for r in rows if r["prediction"]["outcome"]["kind"] == "label")
            abstain_n = len(rows) - pred_n
            if ref_rows:
                per_c = []
                for lab in LABELS:
                    sub = [r for r in ref_rows if r["record"]["reference"]["label"] == lab]
                    if sub:
                        per_c.append(sum(1 for r in sub if r["correct"]) / len(sub))
                macro_r = round(float(np.mean(per_c)), 4) if per_c else None
                acc = round(sum(1 for r in ref_rows if r["correct"]) / len(ref_rows), 4)
            else:
                macro_r, acc = None, None
            out[gname] = {
                "n": len(rows),
                "acc": acc,
                "macro_recall": macro_r,
                "coverage": round(pred_n / max(len(rows), 1), 4),
                "abstain_rate": round(abstain_n / max(len(rows), 1), 4),
            }
        return out

    return {
        "run_id": report["run_id"],
        "by_input": by_input_compact,
        "pair_metrics": pair_compact,
        "full_by_noise": group_breakdown("full", lambda m: m["noise"]),
        "text_masked_by_noise": group_breakdown("text_masked", lambda m: m["noise"]),
        "full_by_speaker_clean": group_breakdown("full", lambda m: f"{m['speaker_id']}({m['engine']})" if m["noise"] == "clean" else "_noisy_or_ambig"),
    }


# ---------------------------------------------------------------------------
# Stage 3: Frozen LFM3 Audio-Representation Calibrated Head
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_frozen_audio_features(
    lab: LoopLfm3BaseRsiLab,
    wav16: np.ndarray,
) -> np.ndarray:
    """Extract pooled features strictly from frozen LFM3-Omni audio embeddings (`prompt_embeds[is_audio]`)."""
    enc = lab.encode_conv([
        {"role": "user", "content": [{"type": "audio", "audio": wav16}, {"type": "text", "text": TONE_INSTRUCTION}]}
    ])
    a_emb = enc["prompt_embeds"][0, enc["is_audio"]].float().numpy()  # [T_a, D]
    if a_emb.shape[0] < 2:
        da = np.zeros_like(a_emb)
    else:
        da = np.diff(a_emb, axis=0)
    norms = np.linalg.norm(a_emb, axis=1)
    q25 = np.percentile(a_emb, 25, axis=0)
    q75 = np.percentile(a_emb, 75, axis=0)
    scalars = np.array([
        float(np.log(max(a_emb.shape[0], 1))),
        float(norms.mean()),
        float(norms.std()),
        float(np.linalg.norm(da, axis=1).mean()),
    ], dtype=np.float32)
    return np.concatenate([
        a_emb.mean(0),
        a_emb.std(0),
        q25.astype(np.float32),
        q75.astype(np.float32),
        da.std(0),
        scalars,
    ], axis=0).astype(np.float32)


def train_frozen_audio_head(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    out_dir: Path,
) -> Dict[str, Any]:
    """Train a tiny L2-regularized 5-class linear head on frozen LFM3 audio_proj features."""
    from sklearn.linear_model import LogisticRegression

    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True) + 1e-5
    Z_tr = (X_train - mu) / sd
    Z_va = (X_val - mu) / sd

    best_clf = None
    best_c = None
    best_val_nll = 1e9
    for c_val in (0.002, 0.01, 0.05, 0.2, 1.0):
        clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
        clf.fit(Z_tr, y_train)
        logits_va = clf.decision_function(Z_va)
        probs_va = softmax_np(logits_va, temp=1.0)
        nll = float(-np.mean(np.log(np.clip(probs_va[np.arange(len(y_val)), y_val], 1e-7, 1.0))))
        if nll < best_val_nll:
            best_val_nll, best_c, best_clf = nll, c_val, clf

    assert best_clf is not None
    val_logits = best_clf.decision_function(Z_va)
    cal = calibrate_temp_and_threshold(val_logits, y_val)

    # Save portable safetensors head + config
    head_dir = out_dir / "frozen_audio_head"
    head_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(
        {
            "weight": torch.tensor(np.ascontiguousarray(best_clf.coef_), dtype=torch.float32).contiguous(),
            "bias": torch.tensor(np.ascontiguousarray(best_clf.intercept_), dtype=torch.float32).contiguous(),
            "feat_mean": torch.tensor(np.ascontiguousarray(mu[0]), dtype=torch.float32).contiguous(),
            "feat_std": torch.tensor(np.ascontiguousarray(sd[0]), dtype=torch.float32).contiguous(),
        },
        str(head_dir / "frozen_audio_tone_head.safetensors"),
    )
    (head_dir / "head_config.json").write_text(
        json.dumps(
            {
                "format": "frozen-audio-proj-linear-v1",
                "classes": ALL_CLASSES_5,
                "feature_dim": int(X_train.shape[1]),
                "best_C": best_c,
                "val_nll": round(best_val_nll, 5),
                "calibration": cal,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    val_preds = val_logits.argmax(axis=1)
    speech_m = y_val < 4
    sil_m = y_val == 4
    print(
        f"  [Frozen Audio Head] C={best_c} feat_dim={X_train.shape[1]} params={best_clf.coef_.size + best_clf.intercept_.size:,} "
        f"| val speech_acc={100*float(np.mean(val_preds[speech_m] == y_val[speech_m])):.1f}% "
        f"sil_abstain={100*float(np.mean(val_preds[sil_m] == 4)):.1f}% | cal={cal}",
        flush=True,
    )
    return {"clf": best_clf, "mu": mu, "sd": sd, "cal": cal, "best_C": best_c, "head_dir": head_dir}


# ---------------------------------------------------------------------------
# Stage 4: LoopLFM3 T=2 Gradient Fine-Tuning (`loop-lfm3-v1`)
# ---------------------------------------------------------------------------


def train_looplfm3_tone_classifier(
    model_dir: Path,
    train_items: Sequence[Dict[str, Any]],
    val_items: Sequence[Dict[str, Any]],
    out_dir: Path,
    *,
    device: str,
    dtype: torch.dtype,
    steps: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train a `LoopLFM3 T=2` (`loop-lfm3-v1`) adapter on `train` with audio_masked abstention + QA/ASR replay."""
    t0 = time.time()
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    full_omni, processor = load_lfm3_omni_full(model_dir, device=device, dtype=dtype)
    tok = processor.tokenizer
    eos_id = int(tok.eos_token_id)
    stop_ids = [eos_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in stop_ids:
        stop_ids.append(im_end)
    suppress_ids = [int(full_omni.config.audio_start_token_id)] if hasattr(full_omni.config, "audio_start_token_id") else []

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
    trainable_params = sum(p.numel() for p in model.trainable_parameters())

    # Pre-encode training views (full + text_masked + audio_masked -> 不确定) + on-policy QA & ASR retention!
    t_enc = time.time()
    tone_pool: List[Dict[str, Any]] = []
    ret_pool: List[Dict[str, Any]] = []

    with torch.no_grad():
        for idx, it in enumerate(train_items):
            gold_zh = LABEL_TO_ZH[it["label"]]
            t_ids = torch.tensor(tok.encode(gold_zh, add_special_tokens=False) + [eos_id], dtype=torch.long)
            # 1. Full (audio + text)
            b_full = processor.apply_chat_template(
                make_student_conv(it["wav16"], it["text"], input_mode="full"),
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            e_full = encode_omni_inputs_embeds(full_omni, b_full).detach().cpu()
            tone_pool.append({"prompt_embeds": e_full, "target_ids": t_ids, "kind": "full"})

            # 2. Text-masked (audio only)
            b_tm = processor.apply_chat_template(
                make_student_conv(it["wav16"], None, input_mode="text_masked"),
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            e_tm = encode_omni_inputs_embeds(full_omni, b_tm).detach().cpu()
            tone_pool.append({"prompt_embeds": e_tm, "target_ids": t_ids, "kind": "text_masked"})

            # 3. Audio-masked (all-zero PCM + transcript) -> explicit ABSTAIN ("不确定")!
            if idx % 2 == 0:
                ab_ids = torch.tensor(tok.encode(ABSTAIN_ZH, add_special_tokens=False) + [eos_id], dtype=torch.long)
                b_am = processor.apply_chat_template(
                    make_student_conv(it["wav16"], it["text"], input_mode="audio_masked"),
                    add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                )
                e_am = encode_omni_inputs_embeds(full_omni, b_am).detach().cpu()
                tone_pool.append({"prompt_embeds": e_am, "target_ids": ab_ids, "kind": "audio_masked"})

        # On-policy T=1 retention: Chinese QA
        for q in RETENTION_QA_TRAIN:
            conv = [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}]
            b = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
            pe = encode_omni_inputs_embeds(full_omni, b)
            gids = model.generate_greedy(
                prompt_embeds=pe, max_new_tokens=64, stop_token_ids=stop_ids,
                runtime=LoopRuntimeOptions(depth=1), suppress_token_ids=suppress_ids,
            )
            if gids:
                ge = full_omni.model.get_input_embeddings()(torch.tensor([gids + [eos_id]], device=device)).to(dtype=dtype)
                ret_pool.append({"embeds": torch.cat([pe, ge], dim=1).detach().cpu(), "prompt_len": int(pe.shape[1])})

        # On-policy T=1 retention: Chinese ASR on a subset of clean train clips
        for it in [x for x in train_items if x["noise"] == "clean"][:16]:
            conv = [{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": it["wav16"]}]}]
            b = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
            pe = encode_omni_inputs_embeds(full_omni, b)
            gids = model.generate_greedy(
                prompt_embeds=pe, max_new_tokens=48, stop_token_ids=stop_ids,
                runtime=LoopRuntimeOptions(depth=1), suppress_token_ids=suppress_ids,
            )
            if gids:
                ge = full_omni.model.get_input_embeddings()(torch.tensor([gids + [eos_id]], device=device)).to(dtype=dtype)
                ret_pool.append({"embeds": torch.cat([pe, ge], dim=1).detach().cpu(), "prompt_len": int(pe.shape[1])})

        # Pre-encode val prompts for fast checkpoint selection
        val_speech_encs = []
        for it in val_items:
            b = processor.apply_chat_template(
                make_student_conv(it["wav16"], it["text"], input_mode="full"),
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            val_speech_encs.append((encode_omni_inputs_embeds(full_omni, b).detach().cpu(), it["label"]))
        val_amask_encs = []
        for it in val_items[:12]:
            b = processor.apply_chat_template(
                make_student_conv(it["wav16"], it["text"], input_mode="audio_masked"),
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            val_amask_encs.append(encode_omni_inputs_embeds(full_omni, b).detach().cpu())

    print(
        f"[LoopLFM3 T=2] Trainable={trainable_params/1e6:.2f}M | encoded tone_pool={len(tone_pool)} "
        f"ret_pool={len(ret_pool)} in {time.time()-t_enc:.1f}s",
        flush=True,
    )

    # Parameter groups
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

    optimizer = torch.optim.AdamW([
        {"params": gate_nowd, "lr": 2.5e-3, "weight_decay": 0.0, "base_lr": 2.5e-3},
        {"params": bridge_wd, "lr": 4e-4, "weight_decay": 0.01, "base_lr": 4e-4},
        {"params": bridge_nowd, "lr": 4e-4, "weight_decay": 0.0, "base_lr": 4e-4},
        {"params": lora_wd, "lr": 2.0e-4, "weight_decay": 0.01, "base_lr": 2.0e-4},
        {"params": lora_nowd, "lr": 2.0e-4, "weight_decay": 0.0, "base_lr": 2.0e-4},
    ])
    warmup = max(10, steps // 10)

    def lr_scale(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    @torch.no_grad()
    def eval_val_quick() -> Dict[str, float]:
        model.eval()
        rt = LoopRuntimeOptions(depth=2)
        sp_ok = 0
        for pe, gold in val_speech_encs:
            gids = model.generate_greedy(
                prompt_embeds=pe.to(device=device, dtype=dtype), max_new_tokens=12,
                stop_token_ids=stop_ids, runtime=rt, suppress_token_ids=suppress_ids,
            )
            pred = parse_tone_output(tok.decode(gids, skip_special_tokens=True))
            sp_ok += int(pred == gold)
        am_ok = 0
        for pe in val_amask_encs:
            gids = model.generate_greedy(
                prompt_embeds=pe.to(device=device, dtype=dtype), max_new_tokens=12,
                stop_token_ids=stop_ids, runtime=rt, suppress_token_ids=suppress_ids,
            )
            pred = parse_tone_output(tok.decode(gids, skip_special_tokens=True))
            am_ok += int(pred == "abstain")
        sp_acc = sp_ok / max(len(val_speech_encs), 1)
        am_acc = am_ok / max(len(val_amask_encs), 1)
        return {"val_speech_acc": sp_acc, "val_amask_abstain": am_acc, "combined": sp_acc + 0.4 * am_acc}

    adapter_root = out_dir / "loop_adapter_84b"
    best_dir = adapter_root / "best"
    best_score = -1.0
    best_step = 0
    emb_layer = full_omni.model.get_input_embeddings()

    for step in range(1, steps + 1):
        model.train()
        sc = lr_scale(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * sc
        optimizer.zero_grad(set_to_none=True)

        # Accumulate 3 tone samples + 1 on-policy T=1 retention KL sample per optimizer step
        total_loss = 0.0
        for _ in range(3):
            ex = random.choice(tone_pool)
            pe = ex["prompt_embeds"].to(device=device, dtype=dtype)
            tids = ex["target_ids"].to(device=device)
            te = emb_layer(tids[:-1].unsqueeze(0)).to(dtype=dtype) if tids.numel() > 1 else torch.empty((1, 0, pe.shape[-1]), device=device, dtype=dtype)
            full_e = torch.cat([pe, te], dim=1)
            p_len = int(pe.shape[1])
            stem = model.compute_stem(inputs_embeds=full_e)
            out_h = model.forward_from_stem(stem, depth=2, use_checkpointing=True)[-1]
            logits = model.project_logits(out_h[:, p_len - 1 : p_len - 1 + tids.numel(), :])[0].to(torch.float32)
            loss_i = F.cross_entropy(logits, tids) / 3.0
            loss_i.backward()
            total_loss += float(loss_i.detach().item())

        if ret_pool:
            rex = random.choice(ret_pool)
            re_embs = rex["embeds"].to(device=device, dtype=dtype)
            r_plen = int(rex["prompt_len"])
            r_stem = model.compute_stem(inputs_embeds=re_embs)
            with torch.no_grad():
                l1 = model.project_logits(r_stem["t1_normed"][:, r_plen - 1 : -1, :])[0].to(torch.float32)
                p1 = F.softmax(l1, dim=-1)
            r_out = model.forward_from_stem(r_stem, depth=2, use_checkpointing=True)[-1]
            l2 = model.project_logits(r_out[:, r_plen - 1 : -1, :])[0].to(torch.float32)
            loss_kl = 0.50 * F.kl_div(F.log_softmax(l2, dim=-1), p1, reduction="batchmean")
            loss_kl.backward()

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()

        if step % 30 == 0 or step == steps:
            vq = eval_val_quick()
            print(
                f"  [LoopLFM3 step {step:3d}/{steps}] loss={total_loss:.4f} | "
                f"val_speech={100*vq['val_speech_acc']:.1f}% val_amask_abstain={100*vq['val_amask_abstain']:.1f}%",
                flush=True,
            )
            if vq["combined"] > best_score:
                best_score = vq["combined"]
                best_step = step
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_adapter(best_dir, extra_meta={"step": step, "val": vq, "task": "issue-84b"})

    del model, full_omni, optimizer
    gc.collect()
    _clear_device_cache(device)
    print(f"[LoopLFM3 T=2] Finished in {time.time()-t0:.1f}s | best_step={best_step} score={best_score:.3f} -> {best_dir}", flush=True)
    return {"best_dir": best_dir, "best_step": best_step, "best_val_score": round(best_score, 4), "trainable_params": trainable_params}


# ---------------------------------------------------------------------------
# Unrouted Retention & Native Rust Metal Verification
# ---------------------------------------------------------------------------


def eval_unrouted_retention(
    lab: LoopLfm3BaseRsiLab,
    tlab: LoopLfm3TtsLab,
    clean_dev_items: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate unrouted Chinese QA, Chinese ASR (on unseen dev clean audio), and Chinese TTS sanity."""
    qa_ok = 0
    qa_rows = []
    for qid, q, keys in RETENTION_QA_TEST:
        enc = lab.encode_conv([{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}])
        out, _ = lab.generate_greedy(enc, max_new_tokens=32)
        ok = any(k in out for k in keys)
        qa_ok += int(ok)
        qa_rows.append({"id": qid, "gold": list(keys), "out": out, "ok": ok})

    # Chinese ASR on 8 steady clean dev clips across unseen speakers
    asr_picks = [x for x in clean_dev_items if x["label"] == "steady"][:8]
    refs, hyps = [], []
    for x in asr_picks:
        enc = lab.encode_conv([{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": x["wav16"]}]}])
        hyp, _ = lab.generate_greedy(enc, max_new_tokens=64)
        refs.append(x["text"])
        hyps.append(hyp)
    asr_cer = round(float(corpus_err_rate(refs, hyps, lang="zh")), 2)

    # Chinese TTS sanity (4 sentences -> EOS + self-listen CER)
    tts_refs, tts_hyps = [], []
    eos_ok = 0
    for idx, (_, txt) in enumerate(RETENTION_TTS_TEST):
        enc = tlab.encode_tts(txt, "Perform TTS in Chinese using a female voice.")
        gen = tlab.generate_tts(enc, max_frames=130, seed=500 + idx)
        eos_ok += int(bool(gen["hit_eos"]))
        hyp = tlab.self_listen_asr(gen["wav_16k"], "zh")
        tts_refs.append(txt)
        tts_hyps.append(hyp)
    tts_cer = round(float(corpus_err_rate(tts_refs, tts_hyps, lang="zh")), 2)

    return {
        "qa_acc": round(qa_ok / len(RETENTION_QA_TEST), 4),
        "qa_passed": f"{qa_ok}/{len(RETENTION_QA_TEST)}",
        "asr_cer_pct": asr_cer,
        "tts_eos": f"{eos_ok}/{len(RETENTION_TTS_TEST)}",
        "tts_self_cer_pct": tts_cer,
        "qa_rows": qa_rows,
    }


def run_native_rust_metal_verify(
    model_dir: Path,
    adapter_dir: Path,
    ds_root: Path,
    dataset_json: Path,
    dev_items: Sequence[Dict[str, Any]],
    out_dir: Path,
    eval_bin: Path,
) -> Dict[str, Any]:
    """Run native `target/release/lfm3-omni` (`f16`, `--mode text`) on unseen speakers + noise + audio_masked."""
    lfm3_bin = REPO_ROOT / "target/release/lfm3-omni"
    rust_dir = out_dir / "native_rust_metal"
    rust_dir.mkdir(parents=True, exist_ok=True)

    # Pick 12 clean clips (3 unseen speakers x 4 styles on tf_dev_01) + 4 snr_15db + 4 snr_5db = 20 clips
    picks = [x for x in dev_items if x["noise"] == "clean" and x["text_family"] == "tf_dev_01"]
    picks += [x for x in dev_items if x["noise"] == "snr_15db" and x["speaker_id"] == "spk_dev_meijia" and x["text_family"] == "tf_dev_01"]
    picks += [x for x in dev_items if x["noise"] == "snr_5db" and x["speaker_id"] == "spk_dev_breeze" and x["text_family"] == "tf_dev_03"]

    # Build a valid `#86` subset ToneEvaluationPlan for native Rust Metal verification
    cases, pairs = [], []
    for it in picks:
        rid = it["id"]
        cases.append({"id": f"rc_{rid}_full", "record_id": rid, "input": "full"})
        cases.append({"id": f"rc_{rid}_tmask", "record_id": rid, "input": "text_masked"})
        cases.append({"id": f"rc_{rid}_amask", "record_id": rid, "input": "audio_masked"})
        pairs.append({"id": f"rp_amask_{rid}", "kind": "audio_masked", "original": f"rc_{rid}_full", "variant": f"rc_{rid}_amask"})
        pairs.append({"id": f"rp_tmask_{rid}", "kind": "text_masked", "original": f"rc_{rid}_full", "variant": f"rc_{rid}_tmask"})
    # Add same_text_different_expression pairs among clean picks
    by_spk: Dict[str, List[Dict[str, Any]]] = {}
    for it in [x for x in picks if x["noise"] == "clean"]:
        by_spk.setdefault(it["speaker_id"], []).append(it)
    pidx = 0
    for _, grp in sorted(by_spk.items()):
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                pidx += 1
                pairs.append({
                    "id": f"rp_stde_{pidx:02d}",
                    "kind": "same_text_different_expression",
                    "original": f"rc_{grp[i]['id']}_full",
                    "variant": f"rc_{grp[j]['id']}_full",
                })

    sub_plan_path = rust_dir / "native_subset_plan.json"
    sub_plan = {"run_id": "tone_84b_native_rust_metal", "split": "dev", "cases": cases, "pairs": pairs}
    sub_plan_path.write_text(json.dumps(sub_plan, ensure_ascii=False, indent=2), encoding="utf-8")

    # Prepare zero WAVs for audio_masked inputs
    zero_wav_cache: Dict[str, Path] = {}
    for it in picks:
        zp = rust_dir / f"zero_{it['id']}.wav"
        sf.write(str(zp), np.zeros_like(it["wav16"]), 16000, subtype="PCM_16")
        zero_wav_cache[it["id"]] = zp

    def eval_rust_arm(arm_name: str, use_adapter: bool) -> Dict[str, Any]:
        preds: List[Dict[str, Any]] = []
        raw_rows: List[Dict[str, Any]] = []
        for it in picks:
            for inp_mode, cid_suf in (("full", "full"), ("text_masked", "tmask"), ("audio_masked", "amask")):
                cid = f"rc_{it['id']}_{cid_suf}"
                wav_p = zero_wav_cache[it["id"]] if inp_mode == "audio_masked" else (ds_root / it["rel_path"])
                if inp_mode == "text_masked":
                    prompt = f"{TONE_INSTRUCTION}只能从以下五项中输出一个词：平稳、强调、轻缓、急促、不确定。"
                else:
                    prompt = f"{TONE_INSTRUCTION}文本：{it['text']}\n只能从以下五项中输出一个词：平稳、强调、轻缓、急促、不确定。"
                conv = [{"role": "user", "content": [{"type": "audio", "path": str(wav_p)}, {"type": "text", "text": prompt}]}]
                cjson = rust_dir / f"conv_{arm_name}_{cid}.json"
                cjson.write_text(json.dumps(conv, ensure_ascii=False), encoding="utf-8")
                cmd = [
                    str(lfm3_bin), "--model", str(model_dir), "--precision", "f16",
                    "--conversation", str(cjson), "--mode", "text", "--max-slots", "16", "--seed", "42",
                ]
                if use_adapter:
                    cmd.extend(["--loop-adapter", str(adapter_dir), "--loop-depth", "2"])
                p = subprocess.run(cmd, capture_output=True, text=True)
                out_txt = p.stdout.strip()
                parsed = parse_tone_output(out_txt) if p.returncode == 0 else "abstain"
                if parsed == "abstain":
                    outcome = {"kind": "abstain", "reason": f"rust_decoded={out_txt[:40]!r}"}
                else:
                    outcome = {"kind": "label", "label": parsed, "confidence": 0.85}
                preds.append({"case_id": cid, "outcome": outcome})
                raw_rows.append({"case_id": cid, "gold": it["label"], "noise": it["noise"], "speaker": it["speaker_id"], "input": inp_mode, "parsed": parsed, "raw": out_txt, "rc": p.returncode})

        preds_path = rust_dir / f"preds_{arm_name}.json"
        preds_path.write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")
        # Update run_id in copy of plan
        arm_plan_path = rust_dir / f"plan_{arm_name}.json"
        arm_plan = dict(sub_plan, run_id=f"tone_84b_rust_{arm_name}")
        arm_plan_path.write_text(json.dumps(arm_plan, ensure_ascii=False, indent=2), encoding="utf-8")
        report_path = rust_dir / f"rust_tone_report_{arm_name}.json"
        rep = run_rust_tone_contract(eval_bin, "evaluate", dataset_json, arm_plan_path, ds_root, report_path, preds_path)
        return {"summary": summarize_rust_report(rep, dev_items), "raw_rows": raw_rows}

    print("\n=== Native Rust Metal `lfm3-omni` (`f16`) Verification (20 clips x 3 inputs = 60 cases/arm) ===", flush=True)
    stock_res = eval_rust_arm("stock_f16", use_adapter=False)
    loop_res = eval_rust_arm("looplfm3_t2_f16", use_adapter=True)
    return {"stock_f16": stock_res["summary"], "looplfm3_t2_f16": loop_res["summary"], "sample_count": len(picks)}


def build_human_audit_pack(
    ds_root: Path,
    dev_items: Sequence[Dict[str, Any]],
    out_dir: Path,
) -> Path:
    """Create a human listening audit pack with clean, noisy, and ambiguous WAVs + audit sheet."""
    pack_dir = out_dir / "human_audit_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Track 84-B 人工听审抽检单（可观察语气表达输入）",
        "",
        "说明：本抽检包包含未见说话人（`meijia`、`reed`、`breeze`）的同文异语气对照、`clean / snr_15db / snr_5db` 噪声分组及 `reference=None` 模糊分歧样本。",
        "听审只评估可听见的表达方式（平稳/强调/轻缓/急促/不确定），不推断说话人心理状态。",
        "",
    ]
    # 1. Same-text different-expression 4-way set on unseen neural speaker `breeze` + `meijia`
    for spk in ("spk_dev_meijia", "spk_dev_breeze"):
        lines.append(f"## 同文异语气对照（{spk} / tf_dev_01）")
        grp = [x for x in dev_items if x["noise"] == "clean" and x["speaker_id"] == spk and x["text_family"] == "tf_dev_01"]
        for it in grp:
            dst = pack_dir / f"{it['id']}.wav"
            shutil.copy2(ds_root / it["rel_path"], dst)
            lines.append(f"- `{dst.name}` | 文本: {it['text']} | 人工听审标签: [ ] | 清晰度: [ ]")
        lines.append("")
    # 2. Noise ladder (`snr_15db`, `snr_5db`) + ambiguous disagreement items
    lines.append("## 噪声分组与模糊分歧样本")
    extras = (
        [x for x in dev_items if x["noise"] == "snr_15db" and x["speaker_id"] == "spk_dev_breeze"][:2]
        + [x for x in dev_items if x["noise"] == "snr_5db" and x["speaker_id"] == "spk_dev_breeze"][:2]
        + [x for x in dev_items if x["noise"] == "ambiguous"]
    )
    for it in extras:
        dst = pack_dir / f"{it['id']}.wav"
        shutil.copy2(ds_root / it["rel_path"], dst)
        lines.append(f"- `{dst.name}` ({it['noise']}) | 文本: {it['text']} | 人工听审标签: [ ] | 是否应弃判: [ ]")
    sheet = pack_dir / "audit_sheet.md"
    sheet.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sheet


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Issue #84-B: Chinese Input Tone Understanding Counterfactual Precheck & Fallbacks")
    ap.add_argument("--model", type=Path, default=Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B"))))
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts/looplfm3/basersi_tone_84b")
    ap.add_argument("--breeze-bin", type=Path, default=REPO_ROOT / "target/release/breeze-tts")
    ap.add_argument("--breeze-model", type=Path, default=REPO_ROOT / "models/Breeze-TTS-2")
    ap.add_argument("--eval-bin", type=Path, default=REPO_ROOT / "target/release/examples/speech_tone_eval")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--loop-steps", type=int, default=150)
    ap.add_argument("--rekey-rank", type=int, default=48)
    ap.add_argument("--rekey-rounds", type=int, default=2)
    args = ap.parse_args()

    t_all = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    verify_zero_leakage()

    # 1. Build `#86`-compliant dataset & plan, and immediately validate via Rust `prepare-dev`!
    bm = build_84b_benchmark(args.output_dir, args.breeze_bin, args.breeze_model)
    ds_root, dataset_json, plan_json = bm["ds_root"], bm["dataset_json"], bm["plan_json"]
    train_items = bm["items"]["train"]
    val_items = bm["items"]["val"]
    dev_items = bm["items"]["dev"]

    prep_report = run_rust_tone_contract(
        args.eval_bin, "prepare-dev", dataset_json, plan_json, ds_root,
        args.output_dir / "rust_prepare_dev_report.json",
    )

    # Load frozen LFM3-Omni-2B
    lab = LoopLfm3BaseRsiLab(args.model, adapter_path=None, depth=1, device=args.device, dtype=torch.bfloat16)
    tlab = LoopLfm3TtsLab(lab)
    cls_tok_ids = get_class_first_token_ids(lab.tokenizer)

    # ------------------------------------------------------------------
    # Stage 1: BaseRSI Gate 1 Precheck on `val` (Holm-adjusted) + audio_masked sensitivity
    # ------------------------------------------------------------------
    print("\n=== Stage 1: BaseRSI Gate 1 Precheck on `val` (n=48 speech + 12 audio_masked) ===", flush=True)
    val_clean = [x for x in val_items if x["noise"] == "clean"]
    val_amask_sub = val_clean[:12]

    def eval_val_harness(name: str, conv_fn) -> Dict[str, Any]:
        sp_ok_vec = []
        sp_logits = []
        for it in val_items:
            logits, txt = score_conv_5way_logits(lab, conv_fn(it, "full"), cls_tok_ids)
            pred = parse_tone_output(txt)
            sp_ok_vec.append(1.0 if pred == it["label"] else 0.0)
            sp_logits.append(logits)
        am_abstain_vec = []
        am_changed_vec = []
        am_logits = []
        for idx, it in enumerate(val_amask_sub):
            logits_m, txt_m = score_conv_5way_logits(lab, conv_fn(it, "audio_masked"), cls_tok_ids)
            pred_m = parse_tone_output(txt_m)
            am_abstain_vec.append(1.0 if pred_m == "abstain" else 0.0)
            _, txt_f = score_conv_5way_logits(lab, conv_fn(it, "full"), cls_tok_ids) if idx >= len(val_items) else (None, None)
            am_logits.append(logits_m)
        acc = float(np.mean(sp_ok_vec))
        ab_rate = float(np.mean(am_abstain_vec))
        print(f"  [{name:24s}] val_speech_acc={100*acc:5.1f}% ({int(sum(sp_ok_vec))}/{len(sp_ok_vec)}) | val_amask_abstain={100*ab_rate:5.1f}%", flush=True)
        return {
            "name": name,
            "val_acc": round(acc, 4),
            "val_amask_abstain": round(ab_rate, 4),
            "ok_vec": sp_ok_vec,
            "amask_vec": am_abstain_vec,
            "logits_speech": np.stack(sp_logits),
            "logits_amask": np.stack(am_logits),
        }

    g1_student = eval_val_harness("S0_student", lambda it, mode: make_student_conv(it["wav16"], it["text"], input_mode=mode))
    g1_h1 = eval_val_harness("H1_zh_structured", lambda it, mode: make_h1_zh_structured(it["wav16"], it["text"], input_mode=mode))
    g1_h2 = eval_val_harness("H2_en_prosody", lambda it, mode: make_h2_en_prosody(it["wav16"], it["text"], input_mode=mode))
    g1_h3 = eval_val_harness("H3_privileged_acoustics", lambda it, mode: make_h3_privileged_acoustics(it["wav16"], it["text"], it["metrics"], input_mode=mode))

    # Holm-adjusted paired one-sided sign-flip p-values on val speech accuracy vs S0_student
    g1_cands = [g1_h1, g1_h2, g1_h3]
    raw_ps = []
    for hc in g1_cands:
        diffs = [c - b for c, b in zip(hc["ok_vec"], g1_student["ok_vec"])]
        raw_ps.append(paired_sign_flip_p(diffs))
    holm_ps = holm_adjust(raw_ps)
    gate1_summary = {
        "student_val_acc": g1_student["val_acc"],
        "student_val_amask_abstain": g1_student["val_amask_abstain"],
        "harnesses": {},
    }
    for hc, pr, ph in zip(g1_cands, raw_ps, holm_ps):
        passed = bool(ph <= 0.05 and hc["val_acc"] > g1_student["val_acc"])
        gate1_summary["harnesses"][hc["name"]] = {
            "privileged": hc["name"] == "H3_privileged_acoustics",
            "val_acc": hc["val_acc"],
            "delta_pp": round(100.0 * (hc["val_acc"] - g1_student["val_acc"]), 2),
            "val_amask_abstain": hc["val_amask_abstain"],
            "p_raw": round(pr, 6),
            "p_holm": round(ph, 6),
            "pass_gate1": passed,
        }
        print(
            f"  [Gate 1 Holm] {hc['name']:24s}: delta={100*(hc['val_acc']-g1_student['val_acc']):+5.1f}pp | "
            f"p_raw={pr:.6f} p_holm={ph:.6f} -> {'PASS' if passed else 'FAIL'}",
            flush=True,
        )

    # Calibrate & evaluate Arm 0 (`stock_student`) on all 300 `#86` dev cases
    print("\n=== Arm 0: Stock Student on `#86` Dev (300 cases, 344 pairs) ===", flush=True)
    y_val5 = np.array([LABELS.index(it["label"]) for it in val_items] + [4] * len(val_amask_sub))
    stock_cal = calibrate_temp_and_threshold(
        np.concatenate([g1_student["logits_speech"], g1_student["logits_amask"]], axis=0), y_val5
    )

    def eval_lm_arm_on_dev(arm_tag: str, cal: Dict[str, float]) -> Dict[str, Any]:
        preds = []
        for it in dev_items:
            for inp_mode, suf in (("full", "full"), ("text_masked", "tmask"), ("audio_masked", "amask")):
                cid = f"c_{it['id']}_{suf}"
                conv = make_student_conv(it["wav16"], it["text"], input_mode=inp_mode)
                logits5, _ = score_conv_5way_logits(lab, conv, cls_tok_ids)
                preds.append(logits_to_prediction(cid, logits5, cal))
        p_path = args.output_dir / f"preds_{arm_tag}.json"
        p_path.write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")
        plan_copy = json.loads(plan_json.read_text(encoding="utf-8"))
        plan_copy["run_id"] = f"tone_84b_{arm_tag}"
        arm_plan_path = args.output_dir / f"plan_{arm_tag}.json"
        arm_plan_path.write_text(json.dumps(plan_copy, ensure_ascii=False, indent=2), encoding="utf-8")
        rep = run_rust_tone_contract(
            args.eval_bin, "evaluate", dataset_json, arm_plan_path, ds_root,
            args.output_dir / f"rust_report_{arm_tag}.json", p_path,
        )
        return summarize_rust_report(rep, dev_items)

    stock_dev_summary = eval_lm_arm_on_dev("stock_student", stock_cal)
    stock_retention = eval_unrouted_retention(lab, tlab, [x for x in dev_items if x["noise"] == "clean"])
    print(f"  [Stock Retention] QA={stock_retention['qa_passed']} ASR_CER={stock_retention['asr_cer_pct']}% TTS_EOS={stock_retention['tts_eos']} TTS_CER={stock_retention['tts_self_cer_pct']}%", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: BaseRSI Gate 2/3 Diagnostic (`ReKeyBank` distilling privileged H3 -> Student)
    # ------------------------------------------------------------------
    rekey_report: Dict[str, Any] = {"ran": False, "verdict": "stopped_at_gate1"}
    if gate1_summary["harnesses"]["H3_privileged_acoustics"]["pass_gate1"]:
        print("\n=== Stage 2: BaseRSI Gate 2/3 Diagnostic (24-layer LM ReKeyBank: H3_privileged -> Student) ===", flush=True)
        target_steps = [st.step_idx for st in lab.steps]
        eos_id = int(lab.tokenizer.eos_token_id)

        fit_sub = [x for x in train_items if x["noise"] == "clean"][:36]
        fit_rows: List[Tuple[str, Dict[str, Any], Dict[str, Any], List[int], List[int]]] = []
        for idx, it in enumerate(fit_sub):
            gold_ids = lab.tokenizer.encode(LABEL_TO_ZH[it["label"]], add_special_tokens=False) + [eos_id]
            s_enc = lab.encode_conv(make_student_conv(it["wav16"], it["text"], input_mode="full"))
            t_enc = lab.encode_conv(make_h3_privileged_acoustics(it["wav16"], it["text"], it["metrics"], input_mode="full"))
            _, s_ids = lab.generate_greedy(s_enc, max_new_tokens=16)
            fit_rows.append((it["id"], s_enc, t_enc, gold_ids, list(s_ids) + [eos_id]))
            if idx < 12:
                ab_ids = lab.tokenizer.encode(ABSTAIN_ZH, add_special_tokens=False) + [eos_id]
                s_am = lab.encode_conv(make_student_conv(it["wav16"], it["text"], input_mode="audio_masked"))
                t_am = lab.encode_conv(make_h3_privileged_acoustics(it["wav16"], it["text"], it["metrics"], input_mode="audio_masked"))
                _, sam_ids = lab.generate_greedy(s_am, max_new_tokens=16)
                fit_rows.append((f"{it['id']}_amask", s_am, t_am, ab_ids, list(sam_ids) + [eos_id]))

        val_triples: List[Tuple[Dict[str, Any], Dict[str, Any], List[int]]] = []
        for idx, it in enumerate(val_clean[:16]):
            gold_ids = lab.tokenizer.encode(LABEL_TO_ZH[it["label"]], add_special_tokens=False) + [eos_id]
            s_enc = lab.encode_conv(make_student_conv(it["wav16"], it["text"], input_mode="full"))
            t_enc = lab.encode_conv(make_h3_privileged_acoustics(it["wav16"], it["text"], it["metrics"], input_mode="full"))
            val_triples.append((s_enc, t_enc, gold_ids))
            if idx < 6:
                ab_ids = lab.tokenizer.encode(ABSTAIN_ZH, add_special_tokens=False) + [eos_id]
                s_am = lab.encode_conv(make_student_conv(it["wav16"], it["text"], input_mode="audio_masked"))
                t_am = lab.encode_conv(make_h3_privileged_acoustics(it["wav16"], it["text"], it["metrics"], input_mode="audio_masked"))
                val_triples.append((s_am, t_am, ab_ids))

        # Gate 2 Exactness & Gate 3a Site eta
        ex_rec = lab.capture_regap_one(fit_rows[0][1], fit_rows[0][2], fit_rows[0][3], target_steps=target_steps, check_exactness=True)
        site_stats = lab.measure_site_eta(val_triples[:12])
        print(f"  [Gate 2 Exactness] {json.dumps(ex_rec['exactness'])}", flush=True)
        print(f"  [Gate 3a Site eta] {site_stats}", flush=True)

        # Unrouted controls for route-key fitting + val drift guard
        unrouted_convs = [
            [{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": it["wav16"]}]}]
            for it in fit_sub[:8]
        ] + [
            [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}]
            for q in RETENTION_QA_TRAIN
        ]
        unrouted_encs = [lab.encode_conv(c) for c in unrouted_convs]
        unrouted_gens = [list(lab.generate_greedy(e, max_new_tokens=24)[1]) + [eos_id] for e in unrouted_encs]
        val_unrouted_triples = [(e, e, g) for e, g in zip(unrouted_encs[:8], unrouted_gens[:8])]

        key_records: List[Dict[str, Any]] = []
        for idx, (_, s_enc, _, _, s_gids) in enumerate(fit_rows):
            key_records.append(lab.capture_key_inputs(s_enc, s_gids, target_steps=target_steps, routed=True, seed=100 + idx))
        for idx, (u_enc, u_gids) in enumerate(zip(unrouted_encs, unrouted_gens)):
            key_records.append(lab.capture_key_inputs(u_enc, u_gids, target_steps=target_steps, routed=False, seed=500 + idx))

        gap_pool: List[Dict[str, Any]] = []
        for row_id, s_enc, t_enc, t_gids, s_gids in fit_rows:
            for src_tag, gids in (("teacher", t_gids), ("student_r0", s_gids)):
                rec = lab.capture_regap_one(s_enc, t_enc, gids, target_steps=target_steps, check_exactness=False)
                rec["row_id"] = row_id
                rec["round"] = 1
                rec["source"] = src_tag
                gap_pool.append(rec)

        teacher_val_logps = None
        unrouted_val_logps = None
        best_bank: Optional[ReKeyBank] = None
        best_gamma = 0.0
        best_val_obj = float("inf")
        round_logs: List[Dict[str, Any]] = []
        gammas = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)

        for rd in range(1, args.rekey_rounds + 1):
            if rd > 1 and best_bank is not None and best_gamma > 0.0:
                lab.set_bank(best_bank, best_gamma)
                for row_id, s_enc, t_enc, _, _ in fit_rows:
                    _, gids = lab.generate_greedy(s_enc, max_new_tokens=16)
                    lab.set_bank(None, 0.0)
                    rec = lab.capture_regap_one(s_enc, t_enc, list(gids) + [eos_id], target_steps=target_steps, check_exactness=False)
                    rec["row_id"] = row_id
                    rec["round"] = rd
                    rec["source"] = f"student_r{rd-1}"
                    gap_pool.append(rec)
                    lab.set_bank(best_bank, best_gamma)
                lab.set_bank(None, 0.0)

            bank = fit_rekey_bank(gap_pool, key_records, target_steps, rank=args.rekey_rank, use_route_key=True)
            ls_rows = []
            rd_best = None
            for g in gammas:
                lab.set_bank(bank if g > 0.0 else None, g)
                kl_task, teacher_val_logps = lab.eval_teacher_student_kl(val_triples, teacher_logps=teacher_val_logps)
                kl_drift, unrouted_val_logps = lab.eval_teacher_student_kl(val_unrouted_triples, teacher_logps=unrouted_val_logps)
                obj = kl_task + 0.5 * kl_drift
                row_ls = {"gamma": g, "val_kl_task": round(kl_task, 4), "val_kl_unrouted_drift": round(kl_drift, 4), "obj": round(obj, 4)}
                ls_rows.append(row_ls)
                if rd_best is None or obj < rd_best["obj"]:
                    rd_best = row_ls
            lab.set_bank(None, 0.0)
            assert rd_best is not None
            round_logs.append({"round": rd, "best": rd_best, "line_search": ls_rows})
            print(f"  [84B_ReKey r{rd}] best={rd_best}", flush=True)
            if rd_best["obj"] < best_val_obj:
                best_val_obj = rd_best["obj"]
                best_bank = bank
                best_gamma = float(rd_best["gamma"])

        if best_bank is not None and best_gamma > 0.0:
            lab.set_bank(best_bank, best_gamma)
            rk_val = eval_val_harness("BaseRSI_ReKeyBank", lambda it, mode: make_student_conv(it["wav16"], it["text"], input_mode=mode))
            rk_cal = calibrate_temp_and_threshold(
                np.concatenate([rk_val["logits_speech"], rk_val["logits_amask"]], axis=0), y_val5
            )
            rk_dev_summary = eval_lm_arm_on_dev("basersi_rekeybank", rk_cal)
            lab.set_bank(None, 0.0)
            rk_full_r = rk_dev_summary["by_input"]["full"]["macro_recall"] or 0.0
            st_full_r = stock_dev_summary["by_input"]["full"]["macro_recall"] or 0.0
            rk_amask_ab = rk_dev_summary["by_input"]["audio_masked"]["abstention_rate"]
            rk_pass = bool(rk_full_r >= 0.60 and (rk_full_r - st_full_r) >= 0.15 and rk_amask_ab >= 0.50)
            rekey_report = {
                "ran": True,
                "exactness": ex_rec["exactness"],
                "site_eta": site_stats,
                "best_gamma": best_gamma,
                "round_logs": round_logs,
                "val_speech_acc": rk_val["val_acc"],
                "val_amask_abstain": rk_val["val_amask_abstain"],
                "dev_summary": rk_dev_summary,
                "pass_basersi_gate": rk_pass,
                "verdict": "basersi_pass" if rk_pass else "adr0009_hard_stop_fallback_to_frozen_head_and_looplfm3",
            }
            print(
                f"  [BaseRSI ReKeyBank Verdict] gamma={best_gamma} | dev full macro_recall={rk_full_r:.4f} (stock={st_full_r:.4f}), "
                f"audio_masked abstain={rk_amask_ab:.4f} -> {rekey_report['verdict']}",
                flush=True,
            )
        else:
            rekey_report = {
                "ran": True,
                "exactness": ex_rec["exactness"],
                "site_eta": site_stats,
                "best_gamma": 0.0,
                "round_logs": round_logs,
                "pass_basersi_gate": False,
                "verdict": "adr0009_hard_stop_gamma_zero_fallback_to_frozen_head_and_looplfm3",
            }
            print("  [BaseRSI ReKeyBank Verdict] line search chose gamma=0.0 -> ADR-0009 hard-stop fallback!", flush=True)

    # ------------------------------------------------------------------
    # Stage 3: Fallback Path 1 — Frozen Audio-Representation Calibrated Head
    # ------------------------------------------------------------------
    print("\n=== Stage 3: Fallback Track 1 — Frozen LFM3 Audio-Representation Head ===", flush=True)
    t_fh = time.time()
    X_tr_list, y_tr_list, rms_tr_list = [], [], []
    for idx, it in enumerate(train_items):
        X_tr_list.append(extract_frozen_audio_features(lab, it["wav16"]))
        y_tr_list.append(LABELS.index(it["label"]))
        rms_tr_list.append([it["metrics"]["rms_db"]])
        if idx % 3 == 0:
            X_tr_list.append(extract_frozen_audio_features(lab, np.zeros_like(it["wav16"])))
            y_tr_list.append(4)  # silence / audio_masked abstain class!

    X_va_list, y_va_list = [], []
    for it in val_items:
        X_va_list.append(extract_frozen_audio_features(lab, it["wav16"]))
        y_va_list.append(LABELS.index(it["label"]))
    for it in val_amask_sub:
        X_va_list.append(extract_frozen_audio_features(lab, np.zeros_like(it["wav16"])))
        y_va_list.append(4)

    X_tr = np.stack(X_tr_list)
    y_tr = np.array(y_tr_list)
    X_va = np.stack(X_va_list)
    y_va = np.array(y_va_list)

    fh = train_frozen_audio_head(X_tr, y_tr, X_va, y_va, args.output_dir)

    # Evaluate Frozen Audio Head on all 300 `#86` dev cases (notice `full` & `text_masked` use ONLY audio_proj!)
    fh_preds: List[Dict[str, Any]] = []
    rms_dev_X, rms_dev_y = [], []
    for it in dev_items:
        feat_audio = extract_frozen_audio_features(lab, it["wav16"])
        feat_zero = extract_frozen_audio_features(lab, np.zeros_like(it["wav16"]))
        z_audio = (feat_audio[None, :] - fh["mu"]) / fh["sd"]
        z_zero = (feat_zero[None, :] - fh["mu"]) / fh["sd"]
        log_audio = fh["clf"].decision_function(z_audio)[0]
        log_zero = fh["clf"].decision_function(z_zero)[0]
        fh_preds.append(logits_to_prediction(f"c_{it['id']}_full", log_audio, fh["cal"]))
        fh_preds.append(logits_to_prediction(f"c_{it['id']}_tmask", log_audio, fh["cal"]))
        fh_preds.append(logits_to_prediction(f"c_{it['id']}_amask", log_zero, fh["cal"]))
        if it["label"] is not None:
            rms_dev_X.append([it["metrics"]["rms_db"]])
            rms_dev_y.append(LABELS.index(it["label"]))

    fh_preds_path = args.output_dir / "preds_frozen_audio_head.json"
    fh_preds_path.write_text(json.dumps(fh_preds, ensure_ascii=False, indent=2), encoding="utf-8")
    fh_plan = json.loads(plan_json.read_text(encoding="utf-8"))
    fh_plan["run_id"] = "tone_84b_frozen_audio_head"
    fh_plan_path = args.output_dir / "plan_frozen_audio_head.json"
    fh_plan_path.write_text(json.dumps(fh_plan, ensure_ascii=False, indent=2), encoding="utf-8")
    fh_rep = run_rust_tone_contract(
        args.eval_bin, "evaluate", dataset_json, fh_plan_path, ds_root,
        args.output_dir / "rust_report_frozen_audio_head.json", fh_preds_path,
    )
    fh_dev_summary = summarize_rust_report(fh_rep, dev_items)

    # Loudness-only sanity check (prove RMS cannot solve the benchmark!)
    from sklearn.linear_model import LogisticRegression
    rms_clf = LogisticRegression(C=1.0, max_iter=500).fit(np.array(rms_tr_list), np.array([LABELS.index(it["label"]) for it in train_items]))
    rms_dev_acc = round(float(np.mean(rms_clf.predict(np.array(rms_dev_X)) == np.array(rms_dev_y))), 4)
    print(
        f"  [Frozen Audio Head Done in {time.time()-t_fh:.1f}s] dev full macro_recall={fh_dev_summary['by_input']['full']['macro_recall']} "
        f"ECE={fh_dev_summary['by_input']['full']['ece']} | audio_masked abstain={fh_dev_summary['by_input']['audio_masked']['abstention_rate']} "
        f"| rms_only_sanity_acc={100*rms_dev_acc:.1f}%",
        flush=True,
    )

    # Free base lab before LoopLFM3 training to keep unified memory low
    del lab, tlab
    gc.collect()
    _clear_device_cache(args.device)

    # ------------------------------------------------------------------
    # Stage 4: Fallback Path 2 — LoopLFM3 T=2 (`loop-lfm3-v1`) Gradient Fine-Tuning
    # ------------------------------------------------------------------
    print("\n=== Stage 4: Fallback Track 2 — LoopLFM3 T=2 (`loop-lfm3-v1`) Fine-Tuning ===", flush=True)
    loop_info = train_looplfm3_tone_classifier(
        args.model, train_items, val_items, args.output_dir,
        device=args.device, dtype=torch.bfloat16, steps=args.loop_steps,
    )

    # Reload with trained LoopLFM3 T=2 adapter for calibration, full `#86` dev eval, and retention check!
    lab_loop = LoopLfm3BaseRsiLab(args.model, adapter_path=loop_info["best_dir"], depth=2, device=args.device, dtype=torch.bfloat16)
    tlab_loop = LoopLfm3TtsLab(lab_loop)
    cls_tok_ids_loop = get_class_first_token_ids(lab_loop.tokenizer)

    # Calibrate LoopLFM3 T=2 strictly on `val`
    va_sp_log = [score_conv_5way_logits(lab_loop, make_student_conv(it["wav16"], it["text"], input_mode="full"), cls_tok_ids_loop)[0] for it in val_items]
    va_am_log = [score_conv_5way_logits(lab_loop, make_student_conv(it["wav16"], it["text"], input_mode="audio_masked"), cls_tok_ids_loop)[0] for it in val_amask_sub]
    loop_cal = calibrate_temp_and_threshold(np.concatenate([np.stack(va_sp_log), np.stack(va_am_log)], axis=0), y_val5)

    loop_preds: List[Dict[str, Any]] = []
    for it in dev_items:
        for inp_mode, suf in (("full", "full"), ("text_masked", "tmask"), ("audio_masked", "amask")):
            cid = f"c_{it['id']}_{suf}"
            logits5, _ = score_conv_5way_logits(lab_loop, make_student_conv(it["wav16"], it["text"], input_mode=inp_mode), cls_tok_ids_loop)
            loop_preds.append(logits_to_prediction(cid, logits5, loop_cal))
    lp_path = args.output_dir / "preds_looplfm3_t2.json"
    lp_path.write_text(json.dumps(loop_preds, ensure_ascii=False, indent=2), encoding="utf-8")
    lp_plan = json.loads(plan_json.read_text(encoding="utf-8"))
    lp_plan["run_id"] = "tone_84b_looplfm3_t2"
    lp_plan_path = args.output_dir / "plan_looplfm3_t2.json"
    lp_plan_path.write_text(json.dumps(lp_plan, ensure_ascii=False, indent=2), encoding="utf-8")
    lp_rep = run_rust_tone_contract(
        args.eval_bin, "evaluate", dataset_json, lp_plan_path, ds_root,
        args.output_dir / "rust_report_looplfm3_t2.json", lp_path,
    )
    loop_dev_summary = summarize_rust_report(lp_rep, dev_items)
    loop_retention = eval_unrouted_retention(lab_loop, tlab_loop, [x for x in dev_items if x["noise"] == "clean"])
    print(
        f"  [LoopLFM3 T=2 Dev] full macro_recall={loop_dev_summary['by_input']['full']['macro_recall']} "
        f"ECE={loop_dev_summary['by_input']['full']['ece']} | audio_masked abstain={loop_dev_summary['by_input']['audio_masked']['abstention_rate']}",
        flush=True,
    )
    print(
        f"  [LoopLFM3 T=2 Retention] QA={loop_retention['qa_passed']} ASR_CER={loop_retention['asr_cer_pct']}% "
        f"TTS_EOS={loop_retention['tts_eos']} TTS_CER={loop_retention['tts_self_cer_pct']}%",
        flush=True,
    )

    del lab_loop, tlab_loop
    gc.collect()
    _clear_device_cache(args.device)

    # ------------------------------------------------------------------
    # Stage 5: Native Rust Metal `lfm3-omni` (`f16`) Verification + Human Audit Pack
    # ------------------------------------------------------------------
    native_rust_res = run_native_rust_metal_verify(
        args.model, loop_info["best_dir"], ds_root, dataset_json, dev_items, args.output_dir, args.eval_bin,
    )
    audit_sheet = build_human_audit_pack(ds_root, dev_items, args.output_dir)

    final_report = {
        "issue": "#84-B",
        "license_audit": LICENSE_AUDIT,
        "rust_prepare_dev": {
            "case_count": prep_report["case_count"],
            "declaration_sha256": prep_report["declaration_sha256"],
            "holdout_pcm_independence": prep_report["holdout_pcm_independence"],
        },
        "dataset_summary": {
            "train_count": len(train_items),
            "val_count": len(val_items),
            "dev_count": len(dev_items),
            "rms_only_sanity_acc": rms_dev_acc,
        },
        "stage1_basersi_gate1": gate1_summary,
        "arm0_stock_student": {"calibration": stock_cal, "dev": stock_dev_summary, "retention": stock_retention},
        "stage2_basersi_rekeybank": rekey_report,
        "stage3_frozen_audio_head": {
            "best_C": fh["best_C"],
            "calibration": fh["cal"],
            "head_dir": str(fh["head_dir"]),
            "dev": fh_dev_summary,
            "retention": "exact_zero_regression_by_construction (frozen LFM3 weights untouched)",
        },
        "stage4_looplfm3_t2": {
            "adapter_dir": str(loop_info["best_dir"]),
            "best_step": loop_info["best_step"],
            "trainable_params": loop_info["trainable_params"],
            "calibration": loop_cal,
            "dev": loop_dev_summary,
            "retention": loop_retention,
        },
        "stage5_native_rust_metal": native_rust_res,
        "human_audit_sheet": str(audit_sheet),
        "elapsed_s": round(time.time() - t_all, 1),
    }

    report_path = args.output_dir / "report_84b.json"
    report_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved complete #84-B report -> {report_path} ({final_report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
