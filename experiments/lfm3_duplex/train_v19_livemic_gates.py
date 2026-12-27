#!/usr/bin/env python3
"""Option A: Live-Mic Domain-Adaptive Augmentation + 294K DuplexListenGateV2 Retraining.

Freezes the 2B `v19_merged_model` backbone AND frozen Champion `BargeInGateV2(2048)`.
Augments real 16 kHz waveforms BEFORE `AudioEncoder -> AudioProjector -> LM` and
`CausalAcousticStateV2` so post-projector embeddings and 14-dim acoustic features stay 100% synced:
  1. New short greetings / mic-checks / short direct questions (0.4-1.8 s, strictly zero-leakage).
  2. Wide microphone loudness (-36 to -14 dBFS).
  3. Realistic indoor room noise (-55 to -32 dBFS: 1/f pink, low-freq HVAC/brown, soft broadband),
     applied to both voiced turns AND idle/side_talk negatives (~72% noisy / ~28% clean 0.0).
  4. Random leading silence/noise duration (0.48 s to 10.08 s = 3..63 chunks).
  5. Exports `v19_m3_livemic_p1a_gates_v2_postproj.safetensors` without touching existing champion files.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RSI_DIR = EXP_DIR / "rsi"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for _p in (str(EXP_DIR), str(RSI_DIR), str(DUPLEX_STUDIO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v19_chengshu_bilingual_dataset import resolve_device_auto
from build_v19_expanded_gate_corpus import (
    APPROVED_NATIVE_CN_VOICES,
    BANNED_ENGLISH_PRESET_VOICES,
    SIX_FAMILIES,
    bi_tokens,
    build_forbidden_sets,
    extract_ep_texts,
    norm_zh,
)
from duplex_studio.audio import read_wav_channels_f32
from magpie_client import MagpieTtsClient, trim_silence_f32
from p1a_duplex_gates import (
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_IN_SAMPLES_PER_CHUNK,
    LISTEN_BACKCHANNEL,
    LISTEN_SILENT,
    LISTEN_SPEAK_ONSET,
    build_p1a_template_ids,
)
from p1a_duplex_gates_v2 import (
    ACOUSTIC_FEAT_DIM_V2,
    CausalAcousticStateV2,
    DuplexListenGateV2,
    P1aGateConfigV2,
    load_p1a_gates_v2_safetensors,
    save_p1a_gates_v2_safetensors,
)
from train_p1a_gates import (
    extract_pre_projector_stream_768,
    load_jsonl,
    parse_episode_turns,
)
from train_p1a_gates_v2 import (
    _build_weighted_item,
    eval_listen_cached_v2,
    eval_val_long_st_stress,
    focal_bce_num_den,
    predict_listen_probs_v2,
    score_listen_val_v2,
)
from train_zh_duplex import _import_loop_lfm3, _resolve_dtype
from user_simulator import _pad_to_chunk_multiple, synth_transient_cough_or_rustle

V19_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v19_chengshu_bilingual"
EXPANDED_DIR = V19_ROOT / "expanded_gates"
LIVEMIC_DIR = V19_ROOT / "livemic_gates"
V19_MERGED = V19_ROOT / "v19_merged_model"
BASE_GATES_PATH = V19_ROOT / "v19_m3_expanded_p1a_gates_v2_postproj.safetensors"
OUT_GATES_PATH = V19_ROOT / "v19_m3_livemic_p1a_gates_v2_postproj.safetensors"

# Strictly forbidden diagnostic & human probe texts (must NEVER appear in train or val!)
FORBIDDEN_DIAG_TEXTS: Tuple[str, ...] = (
    "你好",
    "你好，能听到吗？",
    "你是谁呀？",
    "今天天气怎么样？",
    "周末去北京玩两天，帮我推荐几个好玩的地方。",
    "容易伤风感冒什么的。",
    "你哪里没挡啊",
    "咱们刚才已经分析了这四个角相等没问题吧",
    "那么以 A B 轴为转动的话产不产生感应生电流啊",
    "等会儿外卖放门口就行，不用敲门",
    "嗯…那个…我想一下啊…",
    "嗯……",
)

# 20 short non-addressed vocal fillers / sighs / self-mutters (0.4-1.2s) for idle_wait hard negatives
# Contrasts directly with 0.4-0.9s short direct greetings so sighs/grunts NEVER trigger SPEAK_ONSET!
SHORT_FILLER_IDLE_TRAIN: Tuple[str, ...] = (
    "啊……",
    "呃……",
    "唉……",
    "嘶……",
    "呼……",
    "哦……",
    "唔……",
    "啧……",
    "哎呀……",
    "算了算了",
    "好吧好吧",
    "行吧……",
    "啧，不对",
    "嗯哼……",
    "咳咳",
    "诶……",
    "唔，奇怪",
    "哎，算了",
    "哦，这样",
    "嘶，好吧",
)

SHORT_FILLER_IDLE_VAL: Tuple[str, ...] = (
    "呀……",
    "哈……",
    "哎哟……",
    "行吧行吧",
    "哦哦……",
    "呃，没事",
)

BANNED_VOICES_EXTRA: Set[str] = set(BANNED_ENGLISH_PRESET_VOICES) | {"Tingting"}

# 70 diverse short direct greetings / mic-checks / short spoken questions for TRAIN (0.4-1.8 s)
SHORT_TRAIN_TEXTS: Tuple[str, ...] = (
    "嗨",
    "哈喽",
    "在吗",
    "在不在",
    "嗨，在吗？",
    "喂，听得清我说话吗？",
    "测试一下麦克风",
    "测一下麦",
    "请问一下",
    "打扰一下",
    "开始吧",
    "能听见吗",
    "听得见我吗",
    "听得到我讲话吗",
    "喂，在吗？",
    "你是语音助手吗",
    "你能帮我个忙吗",
    "帮个忙好吗",
    "帮我查个事",
    "我想问个事",
    "现在几点了",
    "今天星期几",
    "声音清楚吗",
    "麦克风正常吗",
    "能正常对话吗",
    "可以开始了吗",
    "咱俩聊会儿天吧",
    "帮我算道题",
    "讲个冷笑话吧",
    "给我推荐首歌",
    "晚上吃啥好呢",
    "明天会下雨吗",
    "怎么煮溏心蛋",
    "电脑死机怎么办",
    "手机充不进电了",
    "蓝牙连不上咋办",
    "快递丢了怎么赔",
    "高铁晚点能退票吗",
    "感冒了喝什么好",
    "腰酸背痛怎么缓解",
    "鸡蛋放冰箱能存几天",
    "微波炉能热牛奶吗",
    "毛衣缩水怎么恢复",
    "护照过期怎么换",
    "怎么查社保记录",
    "微信聊天记录怎么备份",
    "苹果手机怎么录屏",
    "怎么压缩图片大小",
    "PDF怎么转Word",
    "Wi-Fi老掉线怎么办",
    "帮我起个网名",
    "推荐一部好电影",
    "喝绿茶提神吗",
    "早上空腹能喝咖啡吗",
    "跑步前要热身多久",
    "猫能吃西瓜吗",
    "狗能吃葡萄吗",
    "绿萝叶子发黄咋办",
    "多肉多久浇一次水",
    "衬衫起皱没熨斗咋办",
    "衣服沾了油渍怎么洗",
    "玻璃杯水垢怎么去",
    "厨房下水道堵了咋办",
    "冰箱有异味怎么除",
    "切洋葱怎么不流泪",
    "熬夜后怎么快速恢复",
    "晕车吃什么管用",
    "耳朵进水怎么弄出来",
    "打嗝停不下来怎么办",
    "口腔溃疡吃什么好得快",
    # 18 additional ultra-short 2-3 char direct greetings/openers (0.4-0.9s, strictly zero-leakage)
    "喂喂",
    "嗨呀",
    "在呢吗",
    "早上好",
    "下午好",
    "晚上好",
    "请问",
    "听着呢",
    "帮我下",
    "问个事",
    "听见没",
    "开麦了",
    "来聊聊",
    "说句话",
    "回个话",
    "叫你呢",
    "醒醒",
    "准备好",
)

# 34 completely disjoint short greetings / short direct questions for VAL (0.4-1.8 s)
SHORT_VAL_TEXTS: Tuple[str, ...] = (
    "嗨，在不在？",
    "喂，能听清吗？",
    "试一下声音",
    "请问在吗",
    "能帮我一下吗",
    "帮我查点东西",
    "现在是白天吗",
    "你会说中文吗",
    "可以聊聊吗",
    "听得到吗",
    "麦克风有声吗",
    "随便聊两句吧",
    "帮我出个主意",
    "午饭吃点什么好",
    "怎么蒸水蛋更嫩",
    "酸奶过期一天能喝吗",
    "手机发烫怎么降温",
    "键盘进灰怎么清理",
    "鼠标连点怎么修",
    "火车票能改签几次",
    "落枕了怎么揉",
    "白鞋发黄怎么洗",
    "煮面条怎么不坨",
    "土豆发芽还能吃吗",
    "蜂蜜结晶还能吃吗",
    "空调滤网多久洗一次",
    "出门忘带钥匙怎么办",
    "能听清我讲话吗",
    "早安",
    "晚安",
    "在听吗",
    "听得到",
    "聊两句",
    "说一下",
)


def assert_zero_leakage_strict(
    train_texts: Sequence[str],
    val_texts: Sequence[str],
    voices_used: Sequence[str],
) -> Dict[str, Any]:
    """Enforce zero overlap against ALL locked benchmarks, diagnostic probes, banned voices, and train/val split."""
    exact_norms, cjk_7grams, bi_7grams = build_forbidden_sets()
    diag_exact: Set[str] = set()
    diag_5grams: Set[str] = set()
    for t in FORBIDDEN_DIAG_TEXTS:
        nz = norm_zh(t)
        if nz:
            diag_exact.add(nz)
            if len(nz) >= 5:
                exact_norms.add(nz)
            for i in range(0, max(0, len(nz) - 4)):
                diag_5grams.add(nz[i : i + 5])
            for i in range(0, max(0, len(nz) - 6)):
                cjk_7grams.add(nz[i : i + 7])

    # Include H01 raw text if present
    h01_j = V19_ROOT / "rust_eval_h01_m3" / "test.jsonl"
    if h01_j.is_file():
        for line in h01_j.read_text(encoding="utf-8").splitlines():
            if line.strip():
                for t in extract_ep_texts(json.loads(line)):
                    nz = norm_zh(t)
                    if len(nz) >= 5:
                        exact_norms.add(nz)
                    for i in range(0, max(0, len(nz) - 6)):
                        cjk_7grams.add(nz[i : i + 7])

    violations: List[str] = []
    for v in voices_used:
        for bv in BANNED_VOICES_EXTRA:
            if bv in str(v):
                violations.append(f"banned_voice:{v}")

    def _check_one(split_name: str, t: str) -> None:
        nz = norm_zh(t)
        if nz in diag_exact:
            violations.append(f"{split_name}:diag_exact:{t}")
        if len(nz) >= 5 and nz in exact_norms:
            violations.append(f"{split_name}:bench_exact:{t}")
        for i in range(0, max(0, len(nz) - 4)):
            g5 = nz[i : i + 5]
            if g5 in diag_5grams:
                violations.append(f"{split_name}:diag_5gram:{g5} in {t}")
        for i in range(0, max(0, len(nz) - 6)):
            g7 = nz[i : i + 7]
            if g7 in cjk_7grams:
                violations.append(f"{split_name}:bench_7gram:{g7} in {t}")
        bt = bi_tokens(t)
        for i in range(0, max(0, len(bt) - 6)):
            bg = tuple(bt[i : i + 7])
            if bg in bi_7grams:
                violations.append(f"{split_name}:bench_bi7:{''.join(bg)} in {t}")

    tr_norms: Set[str] = set()
    for t in train_texts:
        _check_one("train", t)
        tr_norms.add(norm_zh(t))
    for t in val_texts:
        _check_one("val", t)
        nz = norm_zh(t)
        if nz in tr_norms:
            violations.append(f"train_val_overlap:{t}")

    if violations:
        raise AssertionError(f"Zero-leakage audit FAILED ({len(violations)}): {violations[:10]}")
    return {
        "passed": True,
        "violations": 0,
        "train_short_unique": len(set(train_texts)),
        "val_short_unique": len(set(val_texts)),
        "voices_checked": sorted(set(voices_used)),
        "forbidden_diag_count": len(FORBIDDEN_DIAG_TEXTS),
        "bench_exact_count": len(exact_norms),
        "bench_7gram_count": len(cjk_7grams),
    }


def synth_colored_noise_f32(n: int, noise_db: float, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Fast vectorized 16 kHz indoor room noise: 1/f pink, low-freq HVAC/brown, or soft broadband."""
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    white = rng.standard_normal(n).astype(np.float64)
    if kind == "broadband":
        sig = white
    else:
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / AUDIO_IN_SAMPLE_RATE)
        f_safe = np.maximum(freqs, 40.0)
        if kind == "pink":
            # 1/f power -> 1/sqrt(f) amplitude
            shape = 1.0 / np.sqrt(f_safe / 40.0)
            shape[freqs < 30.0] = 0.0
        else:
            # HVAC / laptop fan / indoor rumble: steeper low-mid rolloff + mild 120/240Hz body
            shape = 1.0 / ((f_safe / 40.0) ** 0.85)
            shape[freqs < 35.0] = 0.0
        sig = np.fft.irfft(spec * shape, n=n)
    rms = float(np.sqrt(np.mean(sig * sig) + 1e-12))
    target_rms = 10.0 ** (float(noise_db) / 20.0)
    return (sig * (target_rms / rms)).astype(np.float32)


def measure_active_speech_db(wav: np.ndarray) -> Optional[float]:
    n_ch = wav.size // AUDIO_IN_SAMPLES_PER_CHUNK
    active = []
    for c in range(n_ch):
        sl = wav[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
        db = 20.0 * math.log10(float(np.sqrt(np.mean(sl * sl) + 1e-12)))
        if db > -44.0:
            active.append(sl)
    if not active:
        return None
    cat = np.concatenate(active)
    return 20.0 * math.log10(float(np.sqrt(np.mean(cat * cat) + 1e-12)))


def shift_episode_annotations(ep: Dict[str, Any], extra_lead: int, new_n_chunks: int) -> Dict[str, Any]:
    """Create a shallow-copied episode dict with all chunk indices shifted by `+extra_lead`."""
    ep2 = json.loads(json.dumps(ep))
    ann = ep2.setdefault("annotations", {})
    for key in (
        "user_active_chunks",
        "listening_silent_chunk_indices",
        "side_talk_chunks",
        "hesitation_pause_chunks",
        "backchannel_chunk_indices",
    ):
        if key in ann and isinstance(ann[key], list):
            ann[key] = [int(c) + extra_lead for c in ann[key]]
    for ut in ann.get("user_transcripts", []):
        if "start_chunk" in ut:
            ut["start_chunk"] = int(ut["start_chunk"]) + extra_lead
        if "end_chunk" in ut:
            ut["end_chunk"] = int(ut["end_chunk"]) + extra_lead
    if ann.get("barge_in_onset_chunk") is not None:
        ann["barge_in_onset_chunk"] = int(ann["barge_in_onset_chunk"]) + extra_lead
    if ann.get("barge_in_yield_chunk") is not None:
        ann["barge_in_yield_chunk"] = int(ann["barge_in_yield_chunk"]) + extra_lead
    me = ann.get("multi_events", {})
    for bi in me.get("barge_ins", []):
        for bk in ("onset_chunk", "yield_chunk", "pivot_start_chunk"):
            if bi.get(bk) is not None:
                bi[bk] = int(bi[bk]) + extra_lead

    # Shift chunks list
    orig_chunks = ep2.get("chunks", [])
    shifted_chunks = []
    for k in range(extra_lead):
        shifted_chunks.append(
            {
                "chunk_index": k,
                "timestamp_ms": k * 160,
                "input": {"audio_in_tokens": [0, 0]},
                "output": {"audio": {"kind": "silent"}, "spoken_text": ""},
            }
        )
    for ch in orig_chunks:
        nc = dict(ch)
        nc["chunk_index"] = int(ch["chunk_index"]) + extra_lead
        nc["timestamp_ms"] = nc["chunk_index"] * 160
        shifted_chunks.append(nc)
    while len(shifted_chunks) < new_n_chunks:
        k = len(shifted_chunks)
        shifted_chunks.append(
            {
                "chunk_index": k,
                "timestamp_ms": k * 160,
                "input": {"audio_in_tokens": [0, 0]},
                "output": {"audio": {"kind": "silent"}, "spoken_text": ""},
            }
        )
    ep2["chunks"] = shifted_chunks[:new_n_chunks]
    return ep2


def augment_existing_episode_waveform(
    ep: Dict[str, Any],
    wav_orig: np.ndarray,
    rng: np.random.Generator,
    noisy_prob: float = 0.72,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Apply real 16 kHz waveform augmentation: loudness (-36..-14 dB), long lead (0.5-10s), room noise (-55..-32 dB)."""
    fam = str(ep.get("six_family") or ep.get("family"))
    wav = wav_orig.astype(np.float32, copy=True)

    # 1. Strip any tiny existing noise floor on pure quiet chunks only when re-scaling speech?
    # Better: scale whole wav cleanly to target speech level for voiced episodes.
    cur_speech_db = measure_active_speech_db(wav)
    is_idle = fam == "hard_noise_idle" or ep.get("family") == "idle_wait"

    if not is_idle and cur_speech_db is not None:
        # 65% real Mac mic range [-36, -20], 35% standard/loud [-20, -14]
        if rng.random() < 0.65:
            target_speech_db = float(rng.uniform(-36.0, -20.0))
        else:
            target_speech_db = float(rng.uniform(-20.0, -14.0))
        gain = 10.0 ** ((target_speech_db - cur_speech_db) / 20.0)
        wav = np.clip(wav * gain, -0.98, 0.98)
    else:
        target_speech_db = None

    # 2. Random extra leading silence (0..54 chunks -> total lead spans ~0.5s to ~10.0s)
    # Keep total episode length bounded so MPS memory/speed stay crisp
    max_extra = 52 if (wav.size // AUDIO_IN_SAMPLES_PER_CHUNK) <= 95 else 30
    extra_lead = int(rng.integers(0, max_extra + 1))
    if extra_lead > 0:
        wav = np.concatenate([np.zeros(extra_lead * AUDIO_IN_SAMPLES_PER_CHUNK, dtype=np.float32), wav])

    rem = wav.size % AUDIO_IN_SAMPLES_PER_CHUNK
    if rem:
        wav = np.pad(wav, (0, AUDIO_IN_SAMPLES_PER_CHUNK - rem))
    new_n_chunks = wav.size // AUDIO_IN_SAMPLES_PER_CHUNK

    # 3. Overlay realistic indoor room noise (-55..-32 dBFS) on ~72% of episodes
    if rng.random() < noisy_prob or is_idle:
        kind = str(rng.choice(["pink", "pink", "hvac", "hvac", "broadband"]))
        if target_speech_db is not None:
            # Ensure intelligible SNR >= 6.5 dB while covering -55..-32 dB
            max_ndb = min(-32.0, target_speech_db - 6.5)
            min_ndb = min(-55.0, max_ndb - 2.0)
            noise_db = float(rng.uniform(min_ndb, max_ndb))
        else:
            noise_db = float(rng.uniform(-55.0, -32.0))
        noise = synth_colored_noise_f32(wav.size, noise_db, kind, rng)
        wav = np.clip(wav + noise, -0.99, 0.99)

    ep_shifted = shift_episode_annotations(ep, extra_lead, new_n_chunks)
    ep_shifted["episode_id"] = f"{ep['episode_id']}_lmaug"
    return ep_shifted, wav


def build_short_greeting_episode(
    ep_id: str,
    split: str,
    text: str,
    voice: str,
    pcm_raw: np.ndarray,
    rng: np.random.Generator,
    noisy_prob: float = 0.72,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Construct a frame-labeled short greeting / mic-check / short QA episode with live-mic augmentation."""
    seg = _pad_to_chunk_multiple(trim_silence_f32(pcm_raw))
    # Cap/pad minimum 2 chunks (320ms) so CausalAcousticStateV2 has_had_speech can engage
    if seg.size < 2 * AUDIO_IN_SAMPLES_PER_CHUNK:
        seg = np.pad(seg, (0, 2 * AUDIO_IN_SAMPLES_PER_CHUNK - seg.size))

    # Wide loudness scaling (-36..-14 dBFS)
    cur_db = measure_active_speech_db(seg)
    if cur_db is None:
        cur_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
    if rng.random() < 0.65:
        target_db = float(rng.uniform(-36.0, -20.0))
    else:
        target_db = float(rng.uniform(-20.0, -14.0))
    seg = np.clip(seg * (10.0 ** ((target_db - cur_db) / 20.0)), -0.98, 0.98)

    # Random leading silence 3..63 chunks (0.48s - 10.08s)
    lead = int(rng.integers(3, 64))
    u_len = seg.size // AUDIO_IN_SAMPLES_PER_CHUNK
    u_e = lead + u_len
    tail = 26
    wav = np.concatenate(
        [
            np.zeros(lead * AUDIO_IN_SAMPLES_PER_CHUNK, dtype=np.float32),
            seg,
            np.zeros(tail * AUDIO_IN_SAMPLES_PER_CHUNK, dtype=np.float32),
        ]
    )

    if rng.random() < noisy_prob:
        kind = str(rng.choice(["pink", "pink", "hvac", "hvac", "broadband"]))
        max_ndb = min(-32.0, target_db - 6.5)
        min_ndb = min(-55.0, max_ndb - 2.0)
        noise_db = float(rng.uniform(min_ndb, max_ndb))
        wav = np.clip(wav + synth_colored_noise_f32(wav.size, noise_db, kind, rng), -0.99, 0.99)

    n_ch = wav.size // AUDIO_IN_SAMPLES_PER_CHUNK
    sp_start = u_e + 1
    sp_end = min(n_ch - 3, sp_start + 14)
    chunks = []
    for c in range(n_ch):
        if sp_start <= c <= sp_end:
            out_audio = {"kind": "spoken", "is_onset": c == sp_start}
            txt_c = "我在呢，请问有什么可以帮你？" if c == sp_start else ""
        else:
            out_audio = {"kind": "silent"}
            txt_c = ""
        chunks.append(
            {
                "chunk_index": c,
                "timestamp_ms": c * 160,
                "input": {"audio_in_tokens": [0, 0]},
                "output": {"audio": out_audio, "spoken_text": txt_c},
            }
        )

    ep = {
        "episode_id": ep_id,
        "split": split,
        "family": "open_qa",
        "six_family": "short_greeting",
        "user_voice": voice,
        "annotations": {
            "user_active_chunks": list(range(lead, u_e)),
            "user_transcripts": [
                {"span_id": f"{ep_id}_u1", "kind": "user_speech", "start_chunk": lead, "end_chunk": u_e, "text": text}
            ],
            "listening_silent_chunk_indices": list(range(0, lead)) + list(range(u_e, n_ch)),
            "side_talk_chunks": [],
            "hesitation_pause_chunks": [],
            "backchannel_chunk_indices": [],
        },
        "chunks": chunks,
    }
    return ep, wav


def build_short_filler_idle_episode(
    ep_id: str,
    split: str,
    text: str,
    voice: str,
    pcm_raw: np.ndarray,
    rng: np.random.Generator,
    noisy_prob: float = 0.65,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Short non-addressed filler/sigh/self-mutter idle hard negative (MUST stay SILENT)."""
    seg = _pad_to_chunk_multiple(trim_silence_f32(pcm_raw))
    if seg.size < 2 * AUDIO_IN_SAMPLES_PER_CHUNK:
        seg = np.pad(seg, (0, 2 * AUDIO_IN_SAMPLES_PER_CHUNK - seg.size))
    cur_db = measure_active_speech_db(seg)
    if cur_db is None:
        cur_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
    target_db = float(rng.uniform(-34.0, -18.0))
    seg = np.clip(seg * (10.0 ** ((target_db - cur_db) / 20.0)), -0.98, 0.98)

    lead = int(rng.integers(4, 36))
    u_len = seg.size // AUDIO_IN_SAMPLES_PER_CHUNK
    u_e = lead + u_len
    tail = 26
    wav = np.concatenate(
        [
            np.zeros(lead * AUDIO_IN_SAMPLES_PER_CHUNK, dtype=np.float32),
            seg,
            np.zeros(tail * AUDIO_IN_SAMPLES_PER_CHUNK, dtype=np.float32),
        ]
    )
    if rng.random() < noisy_prob:
        kind = str(rng.choice(["pink", "hvac", "broadband"]))
        max_ndb = min(-34.0, target_db - 6.5)
        min_ndb = min(-55.0, max_ndb - 2.0)
        wav = np.clip(wav + synth_colored_noise_f32(wav.size, float(rng.uniform(min_ndb, max_ndb)), kind, rng), -0.99, 0.99)
    n_ch = wav.size // AUDIO_IN_SAMPLES_PER_CHUNK
    chunks = [
        {
            "chunk_index": c,
            "timestamp_ms": c * 160,
            "input": {"audio_in_tokens": [0, 0]},
            "output": {"audio": {"kind": "silent"}, "spoken_text": ""},
        }
        for c in range(n_ch)
    ]
    ep = {
        "episode_id": ep_id,
        "split": split,
        "family": "idle_wait",
        "six_family": "short_filler_idle",
        "user_voice": voice,
        "annotations": {
            "user_active_chunks": list(range(lead, u_e)),
            "user_transcripts": [
                {"span_id": f"{ep_id}_u1", "kind": "user_speech", "start_chunk": lead, "end_chunk": u_e, "text": text}
            ],
            "listening_silent_chunk_indices": list(range(n_ch)),
            "side_talk_chunks": [],
            "hesitation_pause_chunks": [],
            "backchannel_chunk_indices": [],
        },
        "chunks": chunks,
    }
    return ep, wav


def build_pure_noise_idle_episode(ep_id: str, split: str, rng: np.random.Generator) -> Tuple[Dict[str, Any], np.ndarray]:
    """Construct pure indoor room-noise idle hard negative (-55..-32 dBFS, 8-15 s, zero speech)."""
    n_ch = int(rng.integers(50, 95))  # 8.0 - 15.2 s
    n_samples = n_ch * AUDIO_IN_SAMPLES_PER_CHUNK
    kind = str(rng.choice(["pink", "pink", "hvac", "hvac", "broadband"]))
    noise_db = float(rng.uniform(-55.0, -32.0))
    wav = synth_colored_noise_f32(n_samples, noise_db, kind, rng)
    # 35% also include subtle non-speech rustle/cough
    if rng.random() < 0.35:
        transient = synth_transient_cough_or_rustle(n_ch * 0.16, AUDIO_IN_SAMPLE_RATE, rng) * float(rng.uniform(0.25, 0.7))
        wav = np.clip(wav + transient[:n_samples], -0.99, 0.99)
    chunks = [
        {
            "chunk_index": c,
            "timestamp_ms": c * 160,
            "input": {"audio_in_tokens": [0, 0]},
            "output": {"audio": {"kind": "silent"}, "spoken_text": ""},
        }
        for c in range(n_ch)
    ]
    ep = {
        "episode_id": ep_id,
        "split": split,
        "family": "idle_wait",
        "six_family": "pure_noise_idle",
        "user_voice": "none_room_noise",
        "annotations": {
            "user_active_chunks": [],
            "user_transcripts": [],
            "listening_silent_chunk_indices": list(range(n_ch)),
            "side_talk_chunks": [],
            "hesitation_pause_chunks": [],
            "backchannel_chunk_indices": [],
        },
        "chunks": chunks,
    }
    return ep, wav


@torch.no_grad()
def extract_listen_v2_from_memory(
    ep_wav_pairs: Sequence[Tuple[Dict[str, Any], np.ndarray]],
    full_omni: Any,
    processor: Any,
    *,
    device: str,
    dtype: torch.dtype,
    split_name: str,
) -> List[Dict[str, Any]]:
    """Extract frozen V19 listen hidden states + 14-dim CausalAcousticStateV2 directly from in-memory 16k WAVs."""
    tids = build_p1a_template_ids(processor)
    embed_tokens = full_omni.get_input_embeddings()
    lm = full_omni.language_model
    ap = full_omni.model.audio_projector

    prefill_emb = embed_tokens(torch.tensor([tids["prefill_ids"]], dtype=torch.long, device=device)).to(dtype=dtype)
    speak_open_emb = embed_tokens(torch.tensor([tids["speak_open_ids"]], dtype=torch.long, device=device)).to(dtype=dtype)
    close_reopen_emb = embed_tokens(
        torch.tensor([tids["close_and_reopen_user_ids"]], dtype=torch.long, device=device)
    ).to(dtype=dtype)

    def _step_lm(embeds: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        past = cache.get_seq_length()
        seq_len = int(embeds.shape[1])
        pos = (torch.arange(seq_len, device=device, dtype=torch.long) + past).unsqueeze(0)
        return lm(inputs_embeds=embeds, position_ids=pos, past_key_values=cache, use_cache=True).last_hidden_state

    listen_seqs: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for i, (ep, wav_np) in enumerate(ep_wav_pairs):
        ep_id = ep["episode_id"]
        fam = ep["family"]
        six_fam = str(ep.get("six_family") or fam)
        info = parse_episode_turns(ep)
        n_chunks = info["n_chunks"]

        enc_flat = extract_pre_projector_stream_768(full_omni, processor, wav_np, device, dtype)
        if enc_flat.shape[0] < 2 * n_chunks:
            pad = enc_flat[-1:].repeat(2 * n_chunks - enc_flat.shape[0], 1)
            enc_flat = torch.cat([enc_flat, pad], dim=0)
        enc_chunks = enc_flat[: 2 * n_chunks].view(n_chunks, 2, -1)

        proj_all = ap(enc_chunks.view(-1, enc_chunks.shape[-1]).to(device=device, dtype=dtype)).view(
            n_chunks, 2, -1
        )

        cache = DynamicCache(config=lm.config)
        _ = _step_lm(prefill_emb, cache)

        asst_spans = info["asst_spans"]
        n_turns = len(asst_spans)
        bi_by_onset = {int(ev["onset_chunk"]): int(ev["yield_chunk"]) for ev in info["bi_events"]}
        ac_v2 = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)

        segments: List[Tuple[int, int, Optional[int], bool, str]] = []
        cur_start = 0
        prev_was_barge = False
        for t_idx, (sp_start, sp_end, sp_txt) in enumerate(asst_spans):
            ext_budget = 6 if t_idx < (n_turns - 1) else 10
            next_user_after_onset = sp_start + ext_budget
            for k in range(sp_start, min(n_chunks, sp_start + ext_budget + 1)):
                if k in info["user_act_set"]:
                    next_user_after_onset = max(sp_start, k - 1)
                    break
            seg_end = min(n_chunks - 1, next_user_after_onset)
            segments.append((cur_start, seg_end, sp_start, prev_was_barge, sp_txt))

            found_bi_onset = None
            for on, _yl in bi_by_onset.items():
                if sp_start <= on <= sp_end + 1:
                    found_bi_onset = on
                    break
            if found_bi_onset is not None:
                cur_start = found_bi_onset
                prev_was_barge = True
            else:
                cur_start = sp_end + 1
                prev_was_barge = False

        if cur_start < n_chunks:
            segments.append((cur_start, n_chunks - 1, None, prev_was_barge, ""))

        ann = ep.get("annotations", {})
        ua = sorted(int(c) for c in ann.get("user_active_chunks", []))
        hes_all = [int(c) for c in ann.get("hesitation_pause_chunks", [])]

        for seg_idx, (seg_start, seg_end, onset_ch, from_barge, asst_txt_after) in enumerate(segments):
            seg_len = seg_end - seg_start + 1
            if seg_len <= 0:
                continue

            actual_end = onset_ch if onset_ch is not None else seg_end
            feed_len = actual_end - seg_start + 1
            audio_embeds_main = proj_all[seg_start : actual_end + 1].reshape(1, 2 * feed_len, -1)
            h_main = _step_lm(audio_embeds_main, cache)
            h_chunks_list = [h_main[0, 1::2, :].detach().to(device="cpu", dtype=torch.bfloat16)]

            if onset_ch is not None and seg_end > onset_ch:
                extra_len = seg_end - onset_ch
                audio_embeds_ext = proj_all[onset_ch + 1 : seg_end + 1].reshape(1, 2 * extra_len, -1)
                h_ext = _step_lm(audio_embeds_ext, cache)
                h_chunks_list.append(h_ext[0, 1::2, :].detach().to(device="cpu", dtype=torch.bfloat16))

            h_seg = torch.cat(h_chunks_list, dim=0)

            ac_v2.reset_turn(has_had_speech=from_barge)
            a2_seg = np.zeros((seg_len, ACOUSTIC_FEAT_DIM_V2), dtype=np.float32)
            y_seg = np.full((seg_len,), LISTEN_SILENT, dtype=np.int64)
            w_seg = np.ones((seg_len,), dtype=np.float32)

            for k in range(seg_len):
                c = seg_start + k
                sl = wav_np[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
                if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                    sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
                a2_seg[k] = ac_v2.step(sl)

                if onset_ch is not None and c >= onset_ch:
                    y_seg[k] = LISTEN_SPEAK_ONSET
                    dt = c - onset_ch
                    w_seg[k] = 1.0 if dt <= 2 else (0.85 if dt <= 5 else 0.70)
                elif onset_ch is not None and c == onset_ch - 1:
                    w_seg[k] = 0.25
                elif c in info["bc_set"]:
                    y_seg[k] = LISTEN_BACKCHANNEL
                    w_seg[k] = 1.0
                elif (c - 1) in info["bc_set"] or (c + 1) in info["bc_set"]:
                    w_seg[k] = 0.20
                else:
                    y_seg[k] = LISTEN_SILENT
                    if fam == "idle_wait":
                        w_seg[k] = 2.2
                    elif c in info["side_talk_set"]:
                        w_seg[k] = 2.5
                    elif onset_ch is None and seg_idx > 0:
                        w_seg[k] = 2.0

            st_rel = [c - seg_start for c in sorted(info["side_talk_set"]) if seg_start <= c <= seg_end]
            st_post_rel: List[int] = []
            if st_rel:
                st_end_rel = max(st_rel)
                if onset_ch is None:
                    st_post_rel = list(range(st_end_rel + 1, seg_len))
                else:
                    q_starts = [c for c in ua if c > (seg_start + st_end_rel)]
                    q_start_rel = (q_starts[0] - seg_start) if q_starts else (int(onset_ch) - seg_start)
                    st_post_rel = list(range(st_end_rel + 1, min(seg_len, q_start_rel)))

            hes_rel = [c - seg_start for c in hes_all if 0 <= c - seg_start < seg_len]

            listen_seqs.append(
                {
                    "episode_id": ep_id,
                    "family": fam,
                    "six_family": six_fam,
                    "seg_idx": seg_idx,
                    "seg_start": seg_start,
                    "onset_chunk": onset_ch,
                    "bc_spans": [list(bs) for bs in info["bc_spans"] if seg_start <= bs[0] <= seg_end],
                    "side_talk_rel": st_rel,
                    "st_post_rel": st_post_rel,
                    "is_st_then_onset": bool(fam == "side_talk" and bool(st_rel) and onset_ch is not None),
                    "hesitation_pause_rel": hes_rel,
                    "h_lm": h_seg,
                    "a_feat_v2": torch.from_numpy(a2_seg),
                    "labels": torch.from_numpy(y_seg),
                    "weights": torch.from_numpy(w_seg),
                }
            )

            if onset_ch is not None and seg_idx < len(segments) - 1:
                asst_ids = processor.tokenizer.encode(asst_txt_after or "好的。", add_special_tokens=False)
                turn_emb = torch.cat(
                    [
                        speak_open_emb,
                        embed_tokens(torch.tensor([asst_ids], dtype=torch.long, device=device)).to(dtype=dtype),
                        close_reopen_emb,
                    ],
                    dim=1,
                )
                _ = _step_lm(turn_emb, cache)

        if (i + 1) % 50 == 0 or (i + 1) == len(ep_wav_pairs):
            print(
                f"  [Extract {split_name}] {i+1}/{len(ep_wav_pairs)} eps "
                f"({time.perf_counter()-t0:.1f}s) listen_segs={len(listen_seqs)}",
                flush=True,
            )
    return listen_seqs


def score_multi_slice_val(
    m_clean: Dict[str, Any],
    m_livemic: Dict[str, Any],
    m_short: Dict[str, Any],
    m_noise_idle: Dict[str, Any],
    *,
    tau_speak: float,
    tau_bc: float,
    long_st_rec: float,
) -> float:
    """Balanced multi-slice val objective: clean zero-regression + st_readdress + live-mic + short + 0% idle/filler FP."""
    sc_clean = score_listen_val_v2(m_clean, tau_speak=tau_speak, tau_bc=tau_bc, long_st_rec=long_st_rec)
    sc_lm = score_listen_val_v2(m_livemic, tau_speak=tau_speak, tau_bc=tau_bc, long_st_rec=1.0)
    st_on_clean = m_clean["st_onset_hits"] / max(1, m_clean["st_onset_tot"])
    st_on_lm = m_livemic["st_onset_hits"] / max(1, m_livemic["st_onset_tot"])
    sc_short = (
        0.70 * m_short["onset_recall"]
        - 0.06 * m_short["onset_early_fp"]
        - 0.015 * max(0.0, m_short["onset_delay_mean"] - 1.5)
    )
    sc_recall_floor = 0.25 * m_clean["onset_recall"] + 0.28 * m_livemic["onset_recall"]
    sc_noise = -2.20 * m_noise_idle["idle_fp_rate"] - 0.80 * m_noise_idle["sil_fp_rate"]
    return (
        0.45 * sc_clean
        + 0.35 * sc_lm
        + 0.30 * sc_short
        + sc_recall_floor
        + 0.45 * st_on_clean
        + 0.12 * st_on_lm
        + 0.25 * long_st_rec
        + sc_noise
    )


def train_livemic_listen_gate_v2(
    train_seqs: List[Dict[str, Any]],
    val_clean: Sequence[Dict[str, Any]],
    val_livemic: Sequence[Dict[str, Any]],
    val_short: Sequence[Dict[str, Any]],
    val_noise_idle: Sequence[Dict[str, Any]],
    cfg: P1aGateConfigV2,
    *,
    device: str,
    epochs: int = 24,
    lr: float = 1.0e-3,
    weight_decay: float = 5e-2,
    concat_prob: float = 0.30,
    bc_pos_weight: float = 20.0,
    spk_pos_weight: float = 7.0,
    anchor_teacher: Optional[DuplexListenGateV2] = None,
    anchor_kd_weight: float = 0.0,
    warm_start_from_anchor: bool = False,
    seed: int = 20261227,
) -> Tuple[DuplexListenGateV2, Dict[str, Any]]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    model = DuplexListenGateV2(
        lm_hidden_dim=cfg.lm_hidden_dim,
        acoustic_dim=cfg.acoustic_dim,
        h_proj_dim=cfg.listen_h_proj_dim,
        a_proj_dim=cfg.listen_a_proj_dim,
        gru_dim=cfg.listen_gru_dim,
        h_dropout=cfg.h_dropout,
        dropout=cfg.dropout,
    ).to(device)
    if anchor_teacher is not None:
        anchor_teacher.eval()
        for p in anchor_teacher.parameters():
            p.requires_grad_(False)
        if warm_start_from_anchor:
            model.load_state_dict(anchor_teacher.state_dict())
            print("[LiveMic] Warm-started DuplexListenGateV2 from frozen Champion weights.", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    pure_st_pool = [
        s for s in train_seqs if s["family"] == "side_talk" and s["side_talk_rel"] and s["onset_chunk"] is None
    ]

    # Balanced upsampling: clean anchor ~50%, strong st_then_onset (5x) & ultra-short (4x), pure_noise (2x), 1-syllable sighs (1x)
    base_indices: List[int] = []
    for i, s in enumerate(train_seqs):
        base_indices.append(i)
        sf = str(s.get("six_family") or s["family"])
        if s["is_st_then_onset"]:
            base_indices.extend([i, i, i, i])      # 5x total for side_talk->readdress
        elif sf == "short_greeting" and s["onset_chunk"] is not None:
            sp_cnt = int((s["a_feat_v2"][:, 9] > 0.01).sum().item())
            if sp_cnt <= 7:
                base_indices.extend([i, i, i])     # 4x total for ultra-short direct greetings (0.4-1.1s)
            else:
                base_indices.append(i)             # 2x total for short questions
        elif sf == "pure_noise_idle":
            base_indices.append(i)                 # 2x total for pure room noise (-55..-32 dB)
        elif sf == "short_filler_idle":
            pass                                   # 1x total for 1-syllable sighs/grunts only (blocks E08-like sighs)
        elif s["family"] == "backchannel" and s["bc_spans"]:
            base_indices.extend([i, i])            # 3x total for mid-narrative BC

    best_score = -1e9
    best_sd = None
    best_epoch = 0
    history: List[Dict[str, Any]] = []

    for ep_i in range(1, epochs + 1):
        model.train()
        order = list(base_indices)
        random.shuffle(order)
        tr_loss_sum = 0.0
        n_batches = 0
        batch_size = 16

        for b0 in range(0, len(order), batch_size):
            b_idx = order[b0 : b0 + batch_size]
            opt.zero_grad()
            spk_num = torch.zeros((), device=device)
            spk_den = torch.zeros((), device=device)
            bc_num = torch.zeros((), device=device)
            bc_den = torch.zeros((), device=device)
            kd_sum = torch.zeros((), device=device)
            kd_cnt = 0

            for idx in b_idx:
                s = train_seqs[idx]
                h, a, y, w_spk, w_bc = _build_weighted_item(s, device)
                reset_at: Optional[int] = None
                was_concat = False

                if (
                    concat_prob > 0.0
                    and pure_st_pool
                    and s["seg_idx"] == 0
                    and s["onset_chunk"] is not None
                    and s["family"] in ("open_qa", "barge_in")
                    and str(s.get("six_family", "")) != "short_greeting"
                    and random.random() < concat_prob
                ):
                    ps = random.choice(pure_st_pool)
                    ph, pa, py, pw_spk, pw_bc = _build_weighted_item(ps, device)
                    st_end = max(ps["side_talk_rel"])
                    cut = min(ph.shape[0], st_end + random.randint(4, 10))
                    ph, pa, py = ph[:cut], pa[:cut], py[:cut]
                    pw_spk, pw_bc = pw_spk[:cut], pw_bc[:cut]
                    a = a.clone()
                    a[:, 11] = 1.0
                    h = torch.cat([ph, h], dim=0)
                    a = torch.cat([pa, a], dim=0)
                    y = torch.cat([py, y], dim=0)
                    w_spk = torch.cat([pw_spk, w_spk * 1.5], dim=0)
                    w_bc = torch.cat([pw_bc, w_bc], dim=0)
                    was_concat = True
                elif h.shape[0] > 48 and random.random() < 0.25:
                    reset_at = random.randint(15, h.shape[0] - 15)

                # Mild feature noise + ±2 dB micro-jitter (major loudness/noise variation is real waveform-level!)
                h = h + torch.randn_like(h) * 0.03
                a = a + torch.randn_like(a) * 0.015
                db_shift = (torch.rand(1, device=device).item() - 0.5) * 0.14
                a[:, 0] = a[:, 0] + db_shift
                a[:, 1] = a[:, 1] + db_shift

                logits, _ = model(h.unsqueeze(0), a.unsqueeze(0), reset_at=reset_at)
                logits = logits[0]
                y_bc = (y == LISTEN_BACKCHANNEL).float()
                y_spk = (y == LISTEN_SPEAK_ONSET).float()
                sn, sd = focal_bce_num_den(
                    logits[:, 1], y_spk, w_spk, pos_weight=spk_pos_weight, gamma=2.0, label_smoothing=0.02
                )
                bn, bd = focal_bce_num_den(
                    logits[:, 0], y_bc, w_bc, pos_weight=bc_pos_weight, gamma=2.0, label_smoothing=0.02
                )
                spk_num = spk_num + sn
                spk_den = spk_den + sd
                bc_num = bc_num + bn
                bc_den = bc_den + bd

                # Targeted anchor KD on clean side_talk/readdress, idle_wait & backchannel (leaves open_qa/short greetings free!)
                sf = str(s.get("six_family") or s["family"])
                is_clean_anchor = (not str(s.get("episode_id", "")).endswith("_lmaug")) and sf not in (
                    "short_greeting",
                    "pure_noise_idle",
                    "short_filler_idle",
                )
                if (
                    anchor_teacher is not None
                    and anchor_kd_weight > 0.0
                    and is_clean_anchor
                    and not was_concat
                    and (s["is_st_then_onset"] or s["family"] in ("side_talk", "idle_wait", "backchannel"))
                ):
                    with torch.no_grad():
                        t_logits, _ = anchor_teacher(h.unsqueeze(0), a.unsqueeze(0), reset_at=reset_at)
                        t_logits = t_logits[0]
                    if s["is_st_then_onset"]:
                        mult = 3.0
                    elif s["family"] in ("side_talk", "idle_wait"):
                        mult = 1.5
                    else:
                        mult = 0.8
                    kd_sum = kd_sum + mult * (
                        F.mse_loss(logits[:, 1], t_logits[:, 1]) + 0.35 * F.mse_loss(logits[:, 0], t_logits[:, 0])
                    )
                    kd_cnt += 1

            batch_loss = spk_num / spk_den.clamp_min(1e-6) + bc_num / bc_den.clamp_min(1e-6)
            if kd_cnt > 0 and anchor_kd_weight > 0.0:
                batch_loss = batch_loss + float(anchor_kd_weight) * (kd_sum / float(kd_cnt))
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(batch_loss.item())
            n_batches += 1

        sched.step()

        c_clean = predict_listen_probs_v2(model, val_clean, device=device)
        c_lm = predict_listen_probs_v2(model, val_livemic, device=device)
        c_sh = predict_listen_probs_v2(model, val_short, device=device)
        c_ni = predict_listen_probs_v2(model, val_noise_idle, device=device)
        long_st = eval_val_long_st_stress(model, val_clean, device=device, tau_speak=0.45)

        ep_best_sc = -1e9
        ep_best_info: Dict[str, Any] = {}
        for ts in (0.40, 0.44, 0.48):
            for tb in (0.42, 0.46, 0.50):
                mc = eval_listen_cached_v2(c_clean, tau_speak=ts, tau_speak_fast=0.88, tau_bc=tb, post_bc_hold=cfg.post_bc_hold_chunks)
                ml = eval_listen_cached_v2(c_lm, tau_speak=ts, tau_speak_fast=0.88, tau_bc=tb, post_bc_hold=cfg.post_bc_hold_chunks)
                ms = eval_listen_cached_v2(c_sh, tau_speak=ts, tau_speak_fast=0.88, tau_bc=tb, post_bc_hold=cfg.post_bc_hold_chunks)
                mn = eval_listen_cached_v2(c_ni, tau_speak=ts, tau_speak_fast=0.88, tau_bc=tb, post_bc_hold=cfg.post_bc_hold_chunks)
                sc = score_multi_slice_val(mc, ml, ms, mn, tau_speak=ts, tau_bc=tb, long_st_rec=long_st)
                if sc > ep_best_sc:
                    ep_best_sc = sc
                    ep_best_info = {
                        "clean_on": f"{mc['onset_hits']}/{mc['onset_tot']}",
                        "clean_idle_fp": mc["idle_fp_rate"],
                        "clean_st_fp": mc["side_talk_fp_rate"],
                        "clean_bc": f"{mc['bc_span_hits']}/{mc['bc_span_tot']}",
                        "lm_on": f"{ml['onset_hits']}/{ml['onset_tot']}",
                        "lm_idle_fp": ml["idle_fp_rate"],
                        "lm_st_fp": ml["side_talk_fp_rate"],
                        "short_on": f"{ms['onset_hits']}/{ms['onset_tot']}",
                        "noise_idle_fp": mn["idle_fp_rate"],
                    }

        history.append({"epoch": ep_i, "loss": round(tr_loss_sum / max(1, n_batches), 4), "val_sel": round(ep_best_sc, 4), **ep_best_info})
        if ep_best_sc > best_score:
            best_score = ep_best_sc
            best_epoch = ep_i
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep_i == 1 or ep_i % 3 == 0 or ep_i == epochs:
            print(
                f"  [LiveMicListen ep {ep_i:02d}/{epochs}] loss={tr_loss_sum/max(1,n_batches):.4f} "
                f"sel={ep_best_sc:.4f} clean={ep_best_info['clean_on']}(bc={ep_best_info['clean_bc']},st={ep_best_info['clean_st_fp']:.3f}) "
                f"lm={ep_best_info['lm_on']}(idle={ep_best_info['lm_idle_fp']:.3f},st={ep_best_info['lm_st_fp']:.3f}) "
                f"short={ep_best_info['short_on']} noise_idle_fp={ep_best_info['noise_idle_fp']:.3f}",
                flush=True,
            )

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_epoch": best_epoch, "best_val_sel_score": round(best_score, 4), "history": history}


def calibrate_livemic_strictly_on_val(
    model: DuplexListenGateV2,
    val_clean: Sequence[Dict[str, Any]],
    val_livemic: Sequence[Dict[str, Any]],
    val_short: Sequence[Dict[str, Any]],
    val_noise_idle: Sequence[Dict[str, Any]],
    cfg: P1aGateConfigV2,
    *,
    device: str,
) -> Dict[str, Any]:
    c_clean = predict_listen_probs_v2(model, val_clean, device=device)
    c_lm = predict_listen_probs_v2(model, val_livemic, device=device)
    c_sh = predict_listen_probs_v2(model, val_short, device=device)
    c_ni = predict_listen_probs_v2(model, val_noise_idle, device=device)

    ts_grid = (0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48)
    long_st_cache = {ts: eval_val_long_st_stress(model, val_clean, device=device, tau_speak=ts) for ts in ts_grid}

    best: Tuple[float, Any, Any] = (-1e9, None, None)
    for ts in ts_grid:
        for tf in (0.85, 0.90):
            for tb in (0.40, 0.44, 0.48, 0.52):
                for tpbc in (0.05, 0.10, 0.15):
                    for cd in (12, 14):
                        for mturn in (8, 12):
                            kw = dict(
                                tau_speak=ts,
                                tau_speak_fast=tf,
                                tau_bc=tb,
                                tau_speak_post_bc=tpbc,
                                post_bc_min_silence=cfg.post_bc_min_silence_chunks,
                                post_bc_hold=cfg.post_bc_hold_chunks,
                                bc_cooldown=cd,
                                bc_min_turn=mturn,
                                bc_min_silence=cfg.bc_min_silence_chunks,
                                bc_max_silence=cfg.bc_max_silence_chunks,
                            )
                            mc = eval_listen_cached_v2(c_clean, **kw)
                            ml = eval_listen_cached_v2(c_lm, **kw)
                            ms = eval_listen_cached_v2(c_sh, **kw)
                            mn = eval_listen_cached_v2(c_ni, **kw)
                            sc = score_multi_slice_val(
                                mc, ml, ms, mn, tau_speak=ts, tau_bc=tb, long_st_rec=long_st_cache[ts]
                            )
                            if sc > best[0]:
                                best = (sc, (ts, tf, tb, tpbc, cd, mturn), (mc, ml, ms, mn))

    ts, tf, tb, tpbc, cd, mturn = best[1]
    mc, ml, ms, mn = best[2]
    cfg.tau_speak = float(ts)
    cfg.tau_speak_low = round(max(0.22, float(ts) - 0.15), 2)
    cfg.tau_speak_fast = float(tf)
    cfg.tau_speak_post_bc = float(tpbc)
    cfg.speak_confirm_chunks = 2
    cfg.tau_bc = float(tb)
    cfg.bc_cooldown_chunks = int(cd)
    cfg.bc_min_turn_chunks = int(mturn)

    def _strip(m: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in m.items() if k not in ("bc_pos_peaks",)}

    return {
        "best_multi_slice_score": round(best[0], 4),
        "val_clean": _strip(mc),
        "val_livemic_6fam": _strip(ml),
        "val_short_greeting": _strip(ms),
        "val_pure_noise_idle": _strip(mn),
        "calibrated_config": cfg.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Option A: Live-Mic Domain-Adaptive 294K Gate Retraining.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--n-aug-per-fam", type=int, default=80, help="Stratified train eps per family to waveform-augment (6*80=480).")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--train-device", type=str, default="cpu", help="Device for 294K GRU gate training/calibration (cpu is ~10x faster than mps for batch=1 GRU).")
    args = parser.parse_args()

    t0 = time.perf_counter()
    LIVEMIC_DIR.mkdir(parents=True, exist_ok=True)
    dev = resolve_device_auto(args.device)
    train_dev = args.train_device
    if train_dev == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    dtype = _resolve_dtype("bf16", dev)

    # 1. Strict Zero-Leakage Audit BEFORE any synthesis or training
    audit = assert_zero_leakage_strict(
        list(SHORT_TRAIN_TEXTS) + list(SHORT_FILLER_IDLE_TRAIN),
        list(SHORT_VAL_TEXTS) + list(SHORT_FILLER_IDLE_VAL),
        APPROVED_NATIVE_CN_VOICES,
    )
    (LIVEMIC_DIR / "livemic_leakage_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[LiveMic] Zero-leakage audit PASSED: {json.dumps(audit, ensure_ascii=False)}", flush=True)

    # 2. Load existing clean anchor feature cache (1996 train / 225 val segs)
    base_cache_path = EXPANDED_DIR / "v19_expanded_feature_cache.pt"
    assert base_cache_path.is_file(), f"Missing base feature cache: {base_cache_path}"
    base_fc = torch.load(base_cache_path, map_location="cpu", weights_only=False)
    base_tr_listen: List[Dict[str, Any]] = base_fc["tr_listen"]
    base_va_listen: List[Dict[str, Any]] = base_fc["va_listen"]
    print(f"[LiveMic] Loaded clean anchor cache: tr={len(base_tr_listen)} segs, val={len(base_va_listen)} segs", flush=True)

    # 3. Extract or load live-mic waveform-augmented features
    aug_cache_path = LIVEMIC_DIR / "v19_livemic_aug_feature_cache.pt"
    if aug_cache_path.is_file():
        print(f"[LiveMic] Loading cached live-mic aug features from {aug_cache_path}...", flush=True)
        afc = torch.load(aug_cache_path, map_location="cpu", weights_only=False)
        aug_tr_6fam = afc["aug_tr_6fam"]
        aug_tr_short = afc["aug_tr_short"]
        aug_tr_noise_idle = afc["aug_tr_noise_idle"]
        aug_va_6fam = afc["aug_va_6fam"]
        aug_va_short = afc["aug_va_short"]
        aug_va_noise_idle = afc["aug_va_noise_idle"]

        # Drop any trailing seg_idx > 0 segments from aug_*_short (each short episode has exactly 1 onset seg_idx=0)
        before_tr, before_va = len(aug_tr_short), len(aug_va_short)
        aug_tr_short = [s for s in aug_tr_short if int(s.get("seg_idx", 0)) == 0]
        aug_va_short = [s for s in aug_va_short if int(s.get("seg_idx", 0)) == 0]
        if len(aug_tr_short) != before_tr or len(aug_va_short) != before_va:
            afc["aug_tr_short"] = aug_tr_short
            afc["aug_va_short"] = aug_va_short
            torch.save(afc, aug_cache_path)
            print(f"[LiveMic] Cleaned trailing short segs: tr_short {before_tr}->{len(aug_tr_short)}, va_short {before_va}->{len(aug_va_short)}", flush=True)

        # Incrementally extract short vocal filler/sigh/self-mutter idle hard negatives if not yet in cache
        existing_idle_ids = {s["episode_id"] for s in aug_tr_noise_idle} | {s["episode_id"] for s in aug_va_noise_idle}
        missing_filler_jobs: List[Tuple[str, str, str, str, float, int]] = []
        for idx, txt in enumerate(SHORT_FILLER_IDLE_TRAIN):
            for v_off in range(3):
                eid = f"lm_tr_filler_{idx:03d}_v{v_off}"
                if eid not in existing_idle_ids:
                    voice = APPROVED_NATIVE_CN_VOICES[(idx * 3 + v_off) % len(APPROVED_NATIVE_CN_VOICES)]
                    missing_filler_jobs.append((eid, "train", txt, voice, 1.0, 0))
        for idx, txt in enumerate(SHORT_FILLER_IDLE_VAL):
            for v_off in range(2):
                eid = f"lm_va_filler_{idx:03d}_v{v_off}"
                if eid not in existing_idle_ids:
                    voice = APPROVED_NATIVE_CN_VOICES[(idx * 2 + v_off) % len(APPROVED_NATIVE_CN_VOICES)]
                    missing_filler_jobs.append((eid, "val", txt, voice, 1.0, 0))

        if missing_filler_jobs:
            print(f"[LiveMic] Extracting {len(missing_filler_jobs)} short vocal filler/sigh idle hard negatives...", flush=True)
            rng_f = np.random.default_rng(args.seed + 909)
            tts = MagpieTtsClient(cache_dir=LIVEMIC_DIR / "tts_cache")
            pcm_f: Dict[str, np.ndarray] = {}
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = [
                    pool.submit(
                        lambda jb: (jb[0], tts.synthesize_pcm_f32(jb[2], jb[3], sample_rate=AUDIO_IN_SAMPLE_RATE, speed=jb[4], pitch=jb[5])),
                        jb,
                    )
                    for jb in missing_filler_jobs
                ]
                for fut in as_completed(futs):
                    eid, pcm = fut.result()
                    pcm_f[eid] = pcm
            f_tr_pairs, f_va_pairs = [], []
            for eid, split, txt, voice, _spd, _pit in missing_filler_jobs:
                ep, wav = build_short_filler_idle_episode(eid, split, txt, voice, pcm_f[eid], rng_f, noisy_prob=0.65)
                if split == "train":
                    f_tr_pairs.append((ep, wav))
                else:
                    f_va_pairs.append((ep, wav))
            loop_mod = _import_loop_lfm3()
            full_omni, processor = loop_mod.load_lfm3_omni_full(str(V19_MERGED), device=dev, dtype=dtype)
            full_omni.eval()
            try:
                if f_tr_pairs:
                    aug_tr_noise_idle.extend(extract_listen_v2_from_memory(f_tr_pairs, full_omni, processor, device=dev, dtype=dtype, split_name="tr_filler_idle"))
                if f_va_pairs:
                    aug_va_noise_idle.extend(extract_listen_v2_from_memory(f_va_pairs, full_omni, processor, device=dev, dtype=dtype, split_name="va_filler_idle"))
            finally:
                del full_omni, processor
                gc.collect()
                if dev == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
            afc["aug_tr_noise_idle"] = aug_tr_noise_idle
            afc["aug_va_noise_idle"] = aug_va_noise_idle
            torch.save(afc, aug_cache_path)
            print(f"[LiveMic] Updated idle cache: tr_idle={len(aug_tr_noise_idle)}, va_idle={len(aug_va_noise_idle)}", flush=True)

        # Incrementally synthesize & extract any newly added short texts not yet in cache
        existing_short_ids = {s["episode_id"] for s in aug_tr_short} | {s["episode_id"] for s in aug_va_short}
        missing_short_jobs: List[Tuple[str, str, str, str, float, int]] = []
        for idx, txt in enumerate(SHORT_TRAIN_TEXTS):
            for v_off in range(3):
                eid = f"lm_tr_short_{idx:03d}_v{v_off}"
                if eid not in existing_short_ids:
                    voice = APPROVED_NATIVE_CN_VOICES[(idx * 3 + v_off) % len(APPROVED_NATIVE_CN_VOICES)]
                    spd = float([0.94, 1.0, 1.08][(idx + v_off) % 3])
                    pit = int([-1, 0, 1][(idx + v_off) % 3])
                    missing_short_jobs.append((eid, "train", txt, voice, spd, pit))
        for idx, txt in enumerate(SHORT_VAL_TEXTS):
            eid = f"lm_va_short_{idx:03d}"
            if eid not in existing_short_ids:
                voice = APPROVED_NATIVE_CN_VOICES[idx % len(APPROVED_NATIVE_CN_VOICES)]
                spd = float([0.96, 1.0, 1.05][idx % 3])
                missing_short_jobs.append((eid, "val", txt, voice, spd, 0))

        if missing_short_jobs:
            print(f"[LiveMic] Incrementally extracting {len(missing_short_jobs)} newly added ultra-short clips...", flush=True)
            rng_inc = np.random.default_rng(args.seed + 777)
            tts = MagpieTtsClient(cache_dir=LIVEMIC_DIR / "tts_cache")
            pcm_inc: Dict[str, np.ndarray] = {}
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = [
                    pool.submit(
                        lambda jb: (jb[0], tts.synthesize_pcm_f32(jb[2], jb[3], sample_rate=AUDIO_IN_SAMPLE_RATE, speed=jb[4], pitch=jb[5])),
                        jb,
                    )
                    for jb in missing_short_jobs
                ]
                for fut in as_completed(futs):
                    eid, pcm = fut.result()
                    pcm_inc[eid] = pcm
            inc_tr_pairs, inc_va_pairs = [], []
            for eid, split, txt, voice, _spd, _pit in missing_short_jobs:
                ep, wav = build_short_greeting_episode(eid, split, txt, voice, pcm_inc[eid], rng_inc, noisy_prob=0.65)
                if split == "train":
                    inc_tr_pairs.append((ep, wav))
                else:
                    inc_va_pairs.append((ep, wav))
            loop_mod = _import_loop_lfm3()
            full_omni, processor = loop_mod.load_lfm3_omni_full(str(V19_MERGED), device=dev, dtype=dtype)
            full_omni.eval()
            try:
                if inc_tr_pairs:
                    aug_tr_short.extend(extract_listen_v2_from_memory(inc_tr_pairs, full_omni, processor, device=dev, dtype=dtype, split_name="tr_short_inc"))
                if inc_va_pairs:
                    aug_va_short.extend(extract_listen_v2_from_memory(inc_va_pairs, full_omni, processor, device=dev, dtype=dtype, split_name="va_short_inc"))
            finally:
                del full_omni, processor
                gc.collect()
                if dev == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
            afc["aug_tr_short"] = aug_tr_short
            afc["aug_va_short"] = aug_va_short
            torch.save(afc, aug_cache_path)
            print(f"[LiveMic] Updated cache: tr_short={len(aug_tr_short)}, va_short={len(aug_va_short)}", flush=True)

        # Repair short-greeting onset labels if cache was extracted before `kind="spoken"` fix
        def _repair_short_labels(segs: List[Dict[str, Any]]) -> bool:
            repaired = False
            for s in segs:
                if s["onset_chunk"] is None:
                    L = int(s["h_lm"].shape[0])
                    # build_short_greeting_episode appends exactly tail=26 silent chunks after u_e
                    u_e = max(2, L - 26)
                    onset_ch = u_e + 1
                    seg_end = min(L - 1, onset_ch + 10)
                    new_L = seg_end + 1
                    y_seg = np.full((new_L,), LISTEN_SILENT, dtype=np.int64)
                    w_seg = np.ones((new_L,), dtype=np.float32)
                    for k in range(new_L):
                        if k >= onset_ch:
                            y_seg[k] = LISTEN_SPEAK_ONSET
                            dt = k - onset_ch
                            w_seg[k] = 1.0 if dt <= 2 else (0.85 if dt <= 5 else 0.70)
                        elif k == onset_ch - 1:
                            w_seg[k] = 0.25
                    s["onset_chunk"] = onset_ch
                    s["h_lm"] = s["h_lm"][:new_L].clone()
                    s["a_feat_v2"] = s["a_feat_v2"][:new_L].clone()
                    s["labels"] = torch.from_numpy(y_seg)
                    s["weights"] = torch.from_numpy(w_seg)
                    repaired = True
            return repaired

        r1 = _repair_short_labels(aug_tr_short)
        r2 = _repair_short_labels(aug_va_short)
        if r1 or r2:
            torch.save(afc, aug_cache_path)
            print(
                f"[LiveMic] Repaired short-greeting onset labels in cache: "
                f"tr_short_onsets={sum(1 for s in aug_tr_short if s['onset_chunk'] is not None)}/{len(aug_tr_short)}, "
                f"va_short_onsets={sum(1 for s in aug_va_short if s['onset_chunk'] is not None)}/{len(aug_va_short)}",
                flush=True,
            )
    else:
        rng = np.random.default_rng(args.seed)
        tts = MagpieTtsClient(cache_dir=LIVEMIC_DIR / "tts_cache")

        # 3a. Synthesize short greetings / mic-checks / short questions via Magpie MiniMax TTS (cached, parallel)
        short_jobs: List[Tuple[str, str, str, str, float, int]] = []
        for idx, txt in enumerate(SHORT_TRAIN_TEXTS):
            for v_off in range(3):
                voice = APPROVED_NATIVE_CN_VOICES[(idx * 3 + v_off) % len(APPROVED_NATIVE_CN_VOICES)]
                spd = float([0.94, 1.0, 1.08][(idx + v_off) % 3])
                pit = int([-1, 0, 1][(idx + v_off) % 3])
                short_jobs.append((f"lm_tr_short_{idx:03d}_v{v_off}", "train", txt, voice, spd, pit))
        for idx, txt in enumerate(SHORT_VAL_TEXTS):
            voice = APPROVED_NATIVE_CN_VOICES[idx % len(APPROVED_NATIVE_CN_VOICES)]
            spd = float([0.96, 1.0, 1.05][idx % 3])
            short_jobs.append((f"lm_va_short_{idx:03d}", "val", txt, voice, spd, 0))

        print(f"[LiveMic] Synthesizing {len(short_jobs)} short-greeting/short-QA clips via Magpie TTS...", flush=True)
        t_tts0 = time.perf_counter()
        pcm_by_id: Dict[str, np.ndarray] = {}

        def _do_tts(job: Tuple[str, str, str, str, float, int]) -> Tuple[str, np.ndarray]:
            eid, _sp, txt, voice, spd, pit = job
            pcm = tts.synthesize_pcm_f32(txt, voice, sample_rate=AUDIO_IN_SAMPLE_RATE, speed=spd, pitch=pit)
            return eid, pcm

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_do_tts, jb) for jb in short_jobs]
            done_cnt = 0
            for fut in as_completed(futs):
                eid, pcm = fut.result()
                pcm_by_id[eid] = pcm
                done_cnt += 1
                if done_cnt % 60 == 0 or done_cnt == len(short_jobs):
                    print(f"  [TTS] {done_cnt}/{len(short_jobs)} done ({time.perf_counter()-t_tts0:.1f}s)", flush=True)

        tr_short_pairs: List[Tuple[Dict[str, Any], np.ndarray]] = []
        va_short_pairs: List[Tuple[Dict[str, Any], np.ndarray]] = []
        for eid, split, txt, voice, _spd, _pit in short_jobs:
            ep, wav = build_short_greeting_episode(eid, split, txt, voice, pcm_by_id[eid], rng, noisy_prob=0.72)
            if split == "train":
                tr_short_pairs.append((ep, wav))
            else:
                va_short_pairs.append((ep, wav))

        # 3b. Pure room-noise idle hard negatives (-55..-32 dBFS)
        tr_noise_pairs = [build_pure_noise_idle_episode(f"lm_tr_pnoise_{k:03d}", "train", rng) for k in range(30)]
        va_noise_pairs = [build_pure_noise_idle_episode(f"lm_va_pnoise_{k:03d}", "val", rng) for k in range(12)]

        # 3c. Stratified live-mic waveform augmentation of existing 6-family train/val episodes
        tr_eps_all = load_jsonl(EXPANDED_DIR / "train_expanded.jsonl")
        va_eps_all = load_jsonl(EXPANDED_DIR / "val_expanded.jsonl")
        by_fam: Dict[str, List[Dict[str, Any]]] = {}
        for e in tr_eps_all:
            sf = str(e.get("six_family") or e.get("family"))
            by_fam.setdefault(sf, []).append(e)

        tr_6fam_selected: List[Dict[str, Any]] = []
        py_rng = random.Random(args.seed + 101)
        for sf in SIX_FAMILIES:
            pool_eps = list(by_fam.get(sf, []))
            py_rng.shuffle(pool_eps)
            tr_6fam_selected.extend(pool_eps[: args.n_aug_per_fam])

        def _prep_existing(eps: Sequence[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], np.ndarray]]:
            pairs = []
            for ep in eps:
                chs, sr = read_wav_channels_f32(EXPANDED_DIR / ep["audio_in_wav"])
                assert sr == AUDIO_IN_SAMPLE_RATE
                wav_orig = np.asarray(chs[0], dtype=np.float32)
                pairs.append(augment_existing_episode_waveform(ep, wav_orig, rng, noisy_prob=0.72))
            return pairs

        print(
            f"[LiveMic] Preparing in-memory 16k waveform augs: "
            f"tr_6fam={len(tr_6fam_selected)}, va_6fam={len(va_eps_all)}, "
            f"tr_short={len(tr_short_pairs)}, va_short={len(va_short_pairs)}, "
            f"tr_noise={len(tr_noise_pairs)}, va_noise={len(va_noise_pairs)}",
            flush=True,
        )
        tr_6fam_pairs = _prep_existing(tr_6fam_selected)
        va_6fam_pairs = _prep_existing(va_eps_all)

        # 3d. Extract true frozen V19 AudioEncoder -> AudioProjector -> LM + CausalAcousticStateV2 features!
        print(f"[LiveMic] Loading frozen V19 merged model on {dev} ({dtype}) for real-waveform feature extraction...", flush=True)
        loop_mod = _import_loop_lfm3()
        full_omni, processor = loop_mod.load_lfm3_omni_full(str(V19_MERGED), device=dev, dtype=dtype)
        full_omni.eval()
        try:
            aug_tr_short = extract_listen_v2_from_memory(tr_short_pairs, full_omni, processor, device=dev, dtype=dtype, split_name="tr_short")
            aug_va_short = extract_listen_v2_from_memory(va_short_pairs, full_omni, processor, device=dev, dtype=dtype, split_name="va_short")
            aug_tr_noise_idle = extract_listen_v2_from_memory(tr_noise_pairs, full_omni, processor, device=dev, dtype=dtype, split_name="tr_pnoise")
            aug_va_noise_idle = extract_listen_v2_from_memory(va_noise_pairs, full_omni, processor, device=dev, dtype=dtype, split_name="va_pnoise")
            aug_tr_6fam = extract_listen_v2_from_memory(tr_6fam_pairs, full_omni, processor, device=dev, dtype=dtype, split_name="tr_6fam_lm")
            aug_va_6fam = extract_listen_v2_from_memory(va_6fam_pairs, full_omni, processor, device=dev, dtype=dtype, split_name="va_6fam_lm")
        finally:
            del full_omni, processor
            gc.collect()
            if dev == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()

        torch.save(
            {
                "aug_tr_6fam": aug_tr_6fam,
                "aug_tr_short": aug_tr_short,
                "aug_tr_noise_idle": aug_tr_noise_idle,
                "aug_va_6fam": aug_va_6fam,
                "aug_va_short": aug_va_short,
                "aug_va_noise_idle": aug_va_noise_idle,
            },
            aug_cache_path,
        )
        print(
            f"[LiveMic] Saved aug feature cache ({aug_cache_path.stat().st_size / 1e6:.1f} MB): "
            f"tr_6fam={len(aug_tr_6fam)}, tr_short={len(aug_tr_short)}, tr_pnoise={len(aug_tr_noise_idle)}, "
            f"va_6fam={len(aug_va_6fam)}, va_short={len(aug_va_short)}, va_pnoise={len(aug_va_noise_idle)}",
            flush=True,
        )

    # 4. Load frozen Champion BargeInGateV2(2048) & anchor teacher ListenGateV2 from current expanded gates
    anchor_listen_gate, frozen_barge_gate, base_cfg = load_p1a_gates_v2_safetensors(
        BASE_GATES_PATH, device=train_dev, dtype=torch.float32
    )
    assert int(base_cfg.enc_hidden_dim) == 2048

    cfg = P1aGateConfigV2(**base_cfg.to_dict())
    cfg.enc_hidden_dim = 2048
    cfg.post_bc_hold_chunks = 4
    cfg.audio_temperature = 0.4
    cfg.audio_repetition_penalty = 1.2
    cfg.audio_repetition_window = 64
    cfg.text_repetition_penalty = 1.1

    assert all(s["onset_chunk"] is not None for s in aug_tr_short), "aug_tr_short missing onset_chunk"
    assert all(s["onset_chunk"] is not None for s in aug_va_short), "aug_va_short missing onset_chunk"

    # Pure room-noise idle (-55..-32 dB) + 1-syllable sighs/grunts only (blocks sigh false triggers without hurting short greetings!)
    _single_sigh_tr_prefixes = tuple(f"lm_tr_filler_{k:03d}_" for k in (0, 1, 2, 3, 4, 5, 6, 7, 14))
    _single_sigh_va_prefixes = tuple(f"lm_va_filler_{k:03d}_" for k in (0, 1))
    tr_idle_filtered = [
        s
        for s in aug_tr_noise_idle
        if str(s.get("six_family", "")) == "pure_noise_idle"
        or str(s.get("episode_id", "")).startswith(_single_sigh_tr_prefixes)
    ]
    va_idle_filtered = [
        s
        for s in aug_va_noise_idle
        if str(s.get("six_family", "")) == "pure_noise_idle"
        or str(s.get("episode_id", "")).startswith(_single_sigh_va_prefixes)
    ]

    combined_train = list(base_tr_listen) + list(aug_tr_6fam) + list(aug_tr_short) + tr_idle_filtered
    print(
        f"\n[LiveMic] Training 294K DuplexListenGateV2 on {train_dev} ({len(combined_train)} total listen segs: "
        f"base={len(base_tr_listen)}, lm_6fam={len(aug_tr_6fam)}, short={len(aug_tr_short)}, "
        f"pnoise_sigh={len(tr_idle_filtered)} [va={len(va_idle_filtered)}])...",
        flush=True,
    )
    listen_gate, listen_hist = train_livemic_listen_gate_v2(
        combined_train,
        base_va_listen,
        aug_va_6fam,
        aug_va_short,
        va_idle_filtered,
        cfg,
        device=train_dev,
        epochs=args.epochs,
        anchor_teacher=None,
        anchor_kd_weight=0.0,
        warm_start_from_anchor=False,
        seed=args.seed,
    )

    # 5. Strictly val-only calibration across all 4 validation slices (keeping frozen Champion BargeInGateV2!)
    cal = calibrate_livemic_strictly_on_val(
        listen_gate,
        base_va_listen,
        aug_va_6fam,
        aug_va_short,
        va_idle_filtered,
        cfg,
        device=train_dev,
    )
    print(f"\n[LiveMic] Val Calibration Done: {json.dumps(cal['calibrated_config'], ensure_ascii=False)}", flush=True)
    print(
        f"  clean: onset={cal['val_clean']['onset_hits']}/{cal['val_clean']['onset_tot']} "
        f"idle_fp={cal['val_clean']['idle_fp_rate']} st_fp={cal['val_clean']['side_talk_fp_rate']} "
        f"bc={cal['val_clean']['bc_span_hits']}/{cal['val_clean']['bc_span_tot']}\n"
        f"  livemic_6fam: onset={cal['val_livemic_6fam']['onset_hits']}/{cal['val_livemic_6fam']['onset_tot']} "
        f"idle_fp={cal['val_livemic_6fam']['idle_fp_rate']} st_fp={cal['val_livemic_6fam']['side_talk_fp_rate']} "
        f"bc={cal['val_livemic_6fam']['bc_span_hits']}/{cal['val_livemic_6fam']['bc_span_tot']}\n"
        f"  short_greeting: onset={cal['val_short_greeting']['onset_hits']}/{cal['val_short_greeting']['onset_tot']} "
        f"early_fp={cal['val_short_greeting']['onset_early_fp']}\n"
        f"  pure_noise_idle: idle_fp={cal['val_pure_noise_idle']['idle_fp_rate']} sil_fp={cal['val_pure_noise_idle']['sil_fp_rate']}",
        flush=True,
    )

    # Preserve frozen Champion BargeInGateV2 calibrated parameters verbatim
    cfg.tau_barge = float(base_cfg.tau_barge)
    cfg.barge_confirm_chunks = int(base_cfg.barge_confirm_chunks)
    cfg.barge_min_speaking_chunks = int(base_cfg.barge_min_speaking_chunks)
    cfg.barge_min_snr_db = float(base_cfg.barge_min_snr_db)
    cfg.barge_replay_chunks = int(base_cfg.barge_replay_chunks)

    save_p1a_gates_v2_safetensors(OUT_GATES_PATH, listen_gate, frozen_barge_gate, cfg, dtype=torch.float32)

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "out_gates_path": str(OUT_GATES_PATH),
        "barge_gate_source": str(BASE_GATES_PATH) + " (frozen Champion BargeInGateV2-2048)",
        "zero_leakage_audit": audit,
        "dataset_counts": {
            "train_base_clean_segs": len(base_tr_listen),
            "train_livemic_6fam_segs": len(aug_tr_6fam),
            "train_short_greeting_segs": len(aug_tr_short),
            "train_pure_noise_idle_segs": len(tr_idle_filtered),
            "train_total_segs": len(combined_train),
            "val_base_clean_segs": len(base_va_listen),
            "val_livemic_6fam_segs": len(aug_va_6fam),
            "val_short_greeting_segs": len(aug_va_short),
            "val_pure_noise_idle_segs": len(va_idle_filtered),
        },
        "listen_best_epoch": listen_hist["best_epoch"],
        "listen_best_val_sel_score": listen_hist["best_val_sel_score"],
        "val_calibration": cal,
    }
    rep_path = LIVEMIC_DIR / "train_v19_livemic_gates_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[LiveMic DONE] Exported {OUT_GATES_PATH} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
