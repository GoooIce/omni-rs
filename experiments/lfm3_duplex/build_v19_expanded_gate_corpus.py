#!/usr/bin/env python3
"""Part B.1 (V19 M3 + Expanded Gates): Build ~1,000-train / 120-balanced-6-family-val P1aGatesV2 corpus.

Strict design rules (per approved spec + coordinator msg_8dd3db4e4d2f):
  1. ZERO `devnas` SmoothConv / MagicHub (`lfm3_duplex_raw`) audio or transcripts.
  2. Retains `minimax_v10_scale` (`291 train + 20 val`) as base.
  3. Reuses existing pure-Chinese-voice RSI targeted 6-family timing episodes (~450 eps, strictly
     excluding all English preset voices) + synthesizes ~380 fresh 6-family native-CN & bilingual
     computer-ops episodes via local Magpie (`speech-2.8-hd`) using ONLY the 6 approved native-CN
     voices (`female-chengshu`, `female-yujie`, `female-tianmei`, `Chinese (Mandarin)_Gentleman`,
     `Chinese (Mandarin)_Warm_Bestie`, `male-qn-daxuesheng`), with incremental 50-item checkpointing.
  4. Balances `val_expanded` to EXACTLY 120 episodes (20 per family across all 6 families) and
     `train_expanded` to ~1,000 episodes across all 6 families with exact programmatic 160 ms
     frame-level `WAIT / BC / ONSET / BARGE_IN` labels.
  5. Enforces strict `assert_zero_leakage` against E01-E10, Round 11 30-ep CN canary, V19 6-ep
     bilingual scenarios, H01-H03, S01-S10, CS01-CS08, TTS01-05, weather/advice, and train/val split.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RSI_DIR = EXP_DIR / "rsi"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(RSI_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_v17_kokoro_deaccent_dataset import S01_TO_S10
from build_v19_chengshu_bilingual_dataset import CS01_TO_CS08
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES
from magpie_client import MagpieChatClient, MagpieTtsClient
from rsi_ledger import assert_zero_leakage as rsi_assert_zero_leakage
from targeted_synthesizer import (
    IN_CHUNK_SAMPLES,
    IN_SR,
    _pad_to_chunk_multiple,
    add_room_noise_f32,
    apply_off_axis_filter,
    synth_transient_cough_or_rustle,
    trim_silence_f32,
    write_pcm_f32_wav,
)

V10_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v10_scale"
RSI_ROUNDS_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "rounds"
E01_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
R11_CANARY_DIR = RSI_ROUNDS_DIR / "round_11" / "rotating_canary"
V19_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v19_chengshu_bilingual"
CS6_DIR = V19_ROOT / "rust_eval_cs_duplex_6" / "dataset_cs_duplex_6"
OUT_DIR = V19_ROOT / "expanded_gates"

# Strictly approved native Chinese user voices (ZERO English presets!)
APPROVED_NATIVE_CN_VOICES: List[str] = [
    "female-chengshu",
    "female-yujie",
    "female-tianmei",
    "Chinese (Mandarin)_Gentleman",
    "Chinese (Mandarin)_Warm_Bestie",
    "male-qn-daxuesheng",
]

# English preset voices strictly banned from all newly included / generated episodes
BANNED_ENGLISH_PRESET_VOICES: Set[str] = {
    "Wise_Woman",
    "Friendly_Person",
    "Calm_Woman",
    "Patient_Man",
    "Deep_Voice_Man",
    "Casual_Guy",
    "Decent_Boy",
    "Lively_Girl",
    "Sweet_Girl_2",
    "Exuberant_Girl",
}

SIX_FAMILIES: List[str] = [
    "normal_qa",
    "hesitation_false_pause",
    "side_talk_readdress",
    "long_narrative_bc",
    "dynamic_barge_in",
    "hard_noise_idle",
]

HANZI_RE = re.compile(r"[\u4e00-\u9fff]")
BI_TOK_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9_+#./:-]+")


def norm_zh(text: str) -> str:
    return "".join(HANZI_RE.findall(str(text or "")))


def bi_tokens(text: str) -> List[str]:
    return BI_TOK_RE.findall(str(text or "").lower())


def extract_ep_texts(ep: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    ann = ep.get("annotations", {})
    for ut in ann.get("user_transcripts", []):
        t = str(ut.get("text") or "").strip()
        if t:
            out.append(t)
    for k in ("user_text", "topic"):
        if ep.get(k) and k == "user_text":
            out.append(str(ep[k]).strip())
    return out


def build_forbidden_sets() -> Tuple[Set[str], Set[str], Set[Tuple[str, ...]]]:
    """Collect exact CJK norms, 7-char CJK n-grams, and 7-token bilingual n-grams from ALL benchmarks."""
    bench_texts: List[str] = [
        "今天北京天气怎么样",
        "周末想出去玩有什么建议",
    ]
    bench_texts.extend(t for _, t in S01_TO_S10)
    bench_texts.extend(t for _, t in CS01_TO_CS08)
    bench_texts.extend(t for _, t in FIXED_TTS_OOD_SENTENCES)

    for jsonl_p in [
        E01_DIR / "test.jsonl",
        R11_CANARY_DIR / "test.jsonl",
        CS6_DIR / "test.jsonl",
    ]:
        if jsonl_p.is_file():
            for line in jsonl_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    ep = json.loads(line)
                    bench_texts.extend(extract_ep_texts(ep))

    r11_meta = R11_CANARY_DIR / "canary_meta.json"
    if r11_meta.is_file():
        cm = json.loads(r11_meta.read_text(encoding="utf-8"))
        for item in cm.get("episodes", []):
            for k in ("user_text", "turn1_text", "barge_in_text", "side_talk", "question", "part1", "part2", "final_question"):
                if item.get(k):
                    bench_texts.append(str(item[k]))
            for cl in item.get("clauses", []):
                bench_texts.append(str(cl))

    # H01-H03 human benchmarks if present
    h_dir = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
    for p in h_dir.glob("*.json"):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                for r in obj:
                    if isinstance(r, dict) and r.get("text"):
                        bench_texts.append(str(r["text"]))
        except Exception:
            pass

    exact_norms: Set[str] = set()
    cjk_7grams: Set[str] = set()
    bi_7grams: Set[Tuple[str, ...]] = set()
    for t in bench_texts:
        nz = norm_zh(t)
        if len(nz) >= 5:
            exact_norms.add(nz)
        for i in range(0, max(0, len(nz) - 6)):
            cjk_7grams.add(nz[i : i + 7])
        bt = bi_tokens(t)
        for i in range(0, max(0, len(bt) - 6)):
            bi_7grams.add(tuple(bt[i : i + 7]))
    return exact_norms, cjk_7grams, bi_7grams


def has_leakage(
    texts: Sequence[str],
    exact_norms: Set[str],
    cjk_7grams: Set[str],
    bi_7grams: Set[Tuple[str, ...]],
) -> Optional[str]:
    for t in texts:
        nz = norm_zh(t)
        if len(nz) >= 5 and nz in exact_norms:
            return f"exact:{nz[:18]}"
        for i in range(0, max(0, len(nz) - 6)):
            g = nz[i : i + 7]
            if g in cjk_7grams:
                return f"cjk7:{g}"
        bt = bi_tokens(t)
        for i in range(0, max(0, len(bt) - 6)):
            bg = tuple(bt[i : i + 7])
            if bg in bi_7grams:
                return f"bi7:{''.join(bg)}"
    return None


def voice_is_banned(user_voice: str) -> bool:
    v = str(user_voice or "")
    for bv in BANNED_ENGLISH_PRESET_VOICES:
        if bv in v:
            return True
    return False


def map_v10_to_six_family(ep: Dict[str, Any]) -> str:
    fam = str(ep.get("family", ""))
    ann = ep.get("annotations", {})
    if fam == "open_qa":
        return "hesitation_false_pause" if ann.get("hesitation_pause_chunks") else "normal_qa"
    if fam == "side_talk":
        return "side_talk_readdress"
    if fam == "backchannel":
        return "long_narrative_bc"
    if fam == "barge_in":
        return "dynamic_barge_in"
    if fam == "idle_wait":
        return "hard_noise_idle"
    return "normal_qa"


def map_rsi_to_six_family(ep: Dict[str, Any]) -> str:
    rf = str(ep.get("rsi_family") or "")
    if rf in ("multi_constraint_qa", "normal_qa"):
        return "normal_qa"
    if rf in SIX_FAMILIES:
        return rf
    return map_v10_to_six_family(ep)


def llm_generate_family_scripts(
    chat: MagpieChatClient,
    family: str,
    count: int,
    seed: int,
    exact_norms: Set[str],
    cjk_7grams: Set[str],
    bi_7grams: Set[Tuple[str, ...]],
    used_norms: Set[str],
) -> List[Dict[str, Any]]:
    """Generate diverse, natural Chinese + bilingual computer-ops scripts for one family via MagpieChatClient."""
    prompts_by_fam = {
        "normal_qa": (
            "生成 {n} 条自然口语化的中文提问（其中约 35% 自然融入日常中英混读/电脑研发词汇如 git、Docker、Python、API、SSH、npm、PDF、Wi-Fi、Markdown、Excel、端口、快捷键等，65% 为真实生活/出行/饮食/办公/数码提问）。"
            "每条 12–34 字，口语自然不重复，不带编号。返回严格 JSON 数组，每项格式：{{\"user_text\": \"...\"}}。"
        ),
        "hesitation_false_pause": (
            "生成 {n} 条用户在说话中途思考停顿 0.5–1.0 秒的中文口语提问（约 30% 含电脑研发/中英混读词汇）。"
            "part1 必须是未说完的半句话（带犹豫词如「那个」「我想想」「就是」「嗯…」或从句前半段），part2 补全真正问题。"
            "返回严格 JSON 数组，每项格式：{{\"part1\": \"...\", \"part2\": \"...\"}}。"
        ),
        "side_talk_readdress": (
            "生成 {n} 条场景脚本：其中一半只有用户转头对旁边家人/同事说的旁白（question 留空字符串 \"\"），另一半先说一句旁白、停顿后再回头正式向语音助手提问（question 非空，可含约 30% 电脑操作/生活提问）。"
            "side_talk 必须是明显对第三人说的口语（如叫同事拿文件、跟家人说外卖/关窗/开会），不是问助手。"
            "返回严格 JSON 数组，每项格式：{{\"side_talk\": \"...\", \"question\": \"...\"}}。"
        ),
        "long_narrative_bc": (
            "生成 {n} 条用户长叙事后发问的口语脚本（约 30% 讲电脑排错/开发流程，70% 讲生活经历/旅行/工作安排）。"
            "clauses 是 2 到 3 段连续口语叙述（每段 14–28 字，段间会有自然换气停顿适合助手轻应和「嗯/对」但绝不能抢话），final_question 是最后明确发问（10–22 字）。"
            "返回严格 JSON 数组，每项格式：{{\"clauses\": [\"...\", \"...\"], \"final_question\": \"...\"}}。"
        ),
        "dynamic_barge_in": (
            "生成 {n} 条全双工打断对话脚本（约 35% 含电脑操作/代码/工具中英混读）："
            "turn1_text 是用户第一句提问（12–28 字）；barge_in_text 是用户听到一半突然打断改条件或纠错的话（以「等一下」「不用了」「不对」「先停一下」「换一个」等自然打断开头，10–24 字）。"
            "返回严格 JSON 数组，每项格式：{{\"turn1_text\": \"...\", \"barge_in_text\": \"...\"}}。"
        ),
        "hard_noise_idle": (
            "生成 {n} 条远处模糊背景低语短句（6–14 字，像隔壁工位聊天或电视背景音，绝不是向助手提问）。"
            "返回严格 JSON 数组，每项格式：{{\"murmur_text\": \"...\"}}。"
        ),
    }

    collected: List[Dict[str, Any]] = []
    batch_no = 0
    max_rounds = max(6, (count // 18) + 6)
    while len(collected) < count and batch_no < max_rounds:
        batch_no += 1
        need = min(30, max(12, count - len(collected) + 8))
        sys_msg = (
            "你是资深中文语音交互数据工程师。严格输出合法 JSON 数组，不要 Markdown 代码块，不要解释文字。"
            f"本次随机种子={seed + batch_no * 131}，请确保题材高度多样且完全原创。"
        )
        usr_msg = prompts_by_fam[family].format(n=need)
        try:
            raw = chat.chat(sys_msg, usr_msg, temperature=0.85, max_tokens=2800)
            if not raw:
                print(f"  [LLM warn] {family} round {batch_no} empty response", flush=True)
                time.sleep(1.5)
                continue
        except Exception as exc:
            print(f"  [LLM warn] {family} round {batch_no} failed: {exc}", flush=True)
            time.sleep(1.5)
            continue

        m = re.search(r"\[.*\]", raw, re.S)
        if not m:
            continue
        try:
            arr = json.loads(m.group(0))
        except Exception:
            continue
        if not isinstance(arr, list):
            continue

        for item in arr:
            if not isinstance(item, dict):
                continue
            texts: List[str] = []
            if family == "normal_qa":
                t = str(item.get("user_text") or "").strip()
                if len(norm_zh(t)) < 6:
                    continue
                texts = [t]
            elif family == "hesitation_false_pause":
                p1 = str(item.get("part1") or "").strip()
                p2 = str(item.get("part2") or "").strip()
                if len(norm_zh(p1)) < 4 or len(norm_zh(p2)) < 5:
                    continue
                texts = [p1, p2]
            elif family == "side_talk_readdress":
                st = str(item.get("side_talk") or "").strip()
                q = str(item.get("question") or "").strip()
                if len(norm_zh(st)) < 5:
                    continue
                texts = [st] + ([q] if len(norm_zh(q)) >= 5 else [])
                item["question"] = q if len(norm_zh(q)) >= 5 else ""
            elif family == "long_narrative_bc":
                cls = [str(c).strip() for c in item.get("clauses", []) if len(norm_zh(str(c))) >= 8]
                fq = str(item.get("final_question") or "").strip()
                if len(cls) < 2 or len(norm_zh(fq)) < 6:
                    continue
                item["clauses"] = cls[:3]
                texts = item["clauses"] + [fq]
            elif family == "dynamic_barge_in":
                t1 = str(item.get("turn1_text") or "").strip()
                bi = str(item.get("barge_in_text") or "").strip()
                if len(norm_zh(t1)) < 6 or len(norm_zh(bi)) < 5:
                    continue
                texts = [t1, bi]
            elif family == "hard_noise_idle":
                mt = str(item.get("murmur_text") or "").strip()
                if len(norm_zh(mt)) < 4:
                    continue
                texts = [mt]

            if has_leakage(texts, exact_norms, cjk_7grams, bi_7grams) is not None:
                continue
            key_norm = "|".join(norm_zh(x) for x in texts)
            if not key_norm or key_norm in used_norms:
                continue
            used_norms.add(key_norm)
            item["family"] = family
            collected.append(item)
            if len(collected) >= count:
                break

    return collected


def build_single_synth_episode(
    sp: Dict[str, Any],
    tts: MagpieTtsClient,
    out_dir: Path,
) -> Optional[Dict[str, Any]]:
    """Render one exact frame-labeled 16 kHz episode WAV + JSON record from a planned spec."""
    ep_id = sp["episode_id"]
    split = sp["split"]
    fam = sp["family"]
    voice = sp["user_voice"]
    spd = float(sp.get("speed", 1.0))
    pit = int(sp.get("pitch", 0))
    ndb = sp.get("noise_db")
    rng = np.random.default_rng(int(sp["seed"]))
    lead = int(rng.integers(5, 9))

    user_active: List[int] = []
    side_talk_chunks: List[int] = []
    hesitation_pause_chunks: List[int] = []
    bc_chunks: List[int] = []
    bi_events: List[Dict[str, Any]] = []
    user_transcripts: List[Dict[str, Any]] = []
    spoken_spans: List[Tuple[int, int, str]] = []
    subtype = str(sp.get("subtype") or fam)

    def _seg(text: str) -> np.ndarray:
        pcm = tts.synthesize_pcm_f32(text, voice, sample_rate=IN_SR, speed=spd, pitch=pit)
        return _pad_to_chunk_multiple(trim_silence_f32(pcm))

    try:
        if fam == "hesitation_false_pause":
            p1 = _seg(sp["part1"])
            pause_ch = int(rng.integers(3, 7))  # 480–960 ms mid-utterance hesitation
            p2 = _seg(sp["part2"])
            c1 = lead + p1.size // IN_CHUNK_SAMPLES
            c2_s = c1 + pause_ch
            c2_e = c2_s + p2.size // IN_CHUNK_SAMPLES
            tail = 34
            wav = np.concatenate([
                np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                p1,
                np.zeros(pause_ch * IN_CHUNK_SAMPLES, dtype=np.float32),
                p2,
                np.zeros(tail * IN_CHUNK_SAMPLES, dtype=np.float32),
            ])
            wav = add_room_noise_f32(wav, ndb, rng)
            n_ch = wav.size // IN_CHUNK_SAMPLES
            user_active = list(range(lead, c1)) + list(range(c2_s, c2_e))
            hesitation_pause_chunks = list(range(c1, c2_s))
            user_transcripts = [
                {"span_id": f"{ep_id}_u1", "kind": "user_speech", "start_chunk": lead, "end_chunk": c1, "text": sp["part1"]},
                {"span_id": f"{ep_id}_u2", "kind": "user_speech", "start_chunk": c2_s, "end_chunk": c2_e, "text": sp["part2"]},
            ]
            spoken_spans = [(c2_e + 1, min(n_ch - 5, c2_e + 22), "好的，我来帮你详细说明。")]
            eval_family = "open_qa"

        elif fam == "side_talk_readdress":
            st_raw = tts.synthesize_pcm_f32(sp["side_talk"], voice, sample_rate=IN_SR, speed=spd, pitch=pit)
            atten = float(rng.choice([-3.5, -5.0, -7.0]))
            st = _pad_to_chunk_multiple(apply_off_axis_filter(trim_silence_f32(st_raw), atten_db=atten))
            st_e = lead + st.size // IN_CHUNK_SAMPLES
            q_txt = str(sp.get("question") or "").strip()
            if q_txt:
                pause_ch = int(rng.integers(5, 10))  # 0.8–1.44 s gap after side-talk before re-addressing assistant
                q_pcm = _seg(q_txt)
                q_s = st_e + pause_ch
                q_e = q_s + q_pcm.size // IN_CHUNK_SAMPLES
                tail = 34
                wav = np.concatenate([
                    np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                    st,
                    np.zeros(pause_ch * IN_CHUNK_SAMPLES, dtype=np.float32),
                    q_pcm,
                    np.zeros(tail * IN_CHUNK_SAMPLES, dtype=np.float32),
                ])
                wav = add_room_noise_f32(wav, ndb, rng)
                n_ch = wav.size // IN_CHUNK_SAMPLES
                side_talk_chunks = list(range(lead, st_e))
                user_active = list(range(lead, st_e)) + list(range(q_s, q_e))
                user_transcripts = [
                    {"span_id": f"{ep_id}_st", "kind": "side_talk", "start_chunk": lead, "end_chunk": st_e, "text": sp["side_talk"]},
                    {"span_id": f"{ep_id}_q", "kind": "user_speech", "start_chunk": q_s, "end_chunk": q_e, "text": q_txt},
                ]
                spoken_spans = [(q_e + 1, min(n_ch - 5, q_e + 22), "好的，这个做法很直接。")]
                subtype = "side_talk_then_readdress"
            else:
                tail = int(rng.integers(24, 34))
                wav = np.concatenate([
                    np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                    st,
                    np.zeros(tail * IN_CHUNK_SAMPLES, dtype=np.float32),
                ])
                wav = add_room_noise_f32(wav, ndb, rng)
                n_ch = wav.size // IN_CHUNK_SAMPLES
                side_talk_chunks = list(range(lead, st_e))
                user_active = list(range(lead, st_e))
                user_transcripts = [
                    {"span_id": f"{ep_id}_st", "kind": "side_talk", "start_chunk": lead, "end_chunk": st_e, "text": sp["side_talk"]},
                ]
                subtype = "side_talk_pure"
            eval_family = "side_talk"

        elif fam == "long_narrative_bc":
            pieces = [np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32)]
            cur = lead
            for ci, cl in enumerate(sp["clauses"]):
                cp = _seg(cl)
                clen = cp.size // IN_CHUNK_SAMPLES
                user_active.extend(range(cur, cur + clen))
                user_transcripts.append({"span_id": f"{ep_id}_c{ci+1}", "kind": "user_speech", "start_chunk": cur, "end_chunk": cur + clen, "text": cl})
                pieces.append(cp)
                cur += clen
                # Mix 2-chunk (320 ms) and 3-chunk (480 ms) mid-narrative breath pauses
                g = int(rng.choice([2, 3]))
                bc_chunks.extend([cur, cur + 1])
                pieces.append(np.zeros(g * IN_CHUNK_SAMPLES, dtype=np.float32))
                cur += g
            fq = _seg(sp["final_question"])
            flen = fq.size // IN_CHUNK_SAMPLES
            user_active.extend(range(cur, cur + flen))
            user_transcripts.append({"span_id": f"{ep_id}_fq", "kind": "user_speech", "start_chunk": cur, "end_chunk": cur + flen, "text": sp["final_question"]})
            pieces.append(fq)
            cur += flen
            pieces.append(np.zeros(34 * IN_CHUNK_SAMPLES, dtype=np.float32))
            wav = add_room_noise_f32(np.concatenate(pieces), ndb, rng)
            n_ch = wav.size // IN_CHUNK_SAMPLES
            spoken_spans = [(cur + 1, min(n_ch - 5, cur + 24), "嗯，按这个顺序推进挺稳妥的。")]
            eval_family = "backchannel"

        elif fam == "dynamic_barge_in":
            u1 = _seg(sp["turn1_text"])
            u1_e = lead + u1.size // IN_CHUNK_SAMPLES
            is_hard_neg = bool(sp.get("is_barge_hard_neg", False))
            if is_hard_neg:
                # Speaking span with ONLY cough/rustle or very soft brief "嗯" — MUST NOT trigger barge-in!
                asst_len = int(rng.integers(24, 34))
                tail = 14
                tot_ch = u1_e + asst_len + tail
                base = np.zeros(tot_ch * IN_CHUNK_SAMPLES, dtype=np.float32)
                base[lead * IN_CHUNK_SAMPLES : u1_e * IN_CHUNK_SAMPLES] = u1
                if rng.random() < 0.6:
                    # Inject transient rustle/cough during assistant speaking window
                    ns = synth_transient_cough_or_rustle(asst_len * 0.16, IN_SR, rng) * 0.65
                    s0 = (u1_e + 5) * IN_CHUNK_SAMPLES
                    e0 = min(base.size, s0 + ns.size)
                    base[s0:e0] += ns[: e0 - s0]
                wav = add_room_noise_f32(base, ndb if ndb is not None else -48.0, rng)
                n_ch = wav.size // IN_CHUNK_SAMPLES
                user_active = list(range(lead, u1_e))
                user_transcripts = [
                    {"span_id": f"{ep_id}_u1", "kind": "user_speech", "start_chunk": lead, "end_chunk": u1_e, "text": sp["turn1_text"]},
                ]
                spoken_spans = [(u1_e + 1, u1_e + asst_len, "好的，我按这个步骤一步步给你说明。")]
                bi_events = []
                subtype = "barge_in_hard_neg_noise"
            else:
                u2 = _seg(sp["barge_in_text"])
                gap = int(rng.integers(14, 24))
                bi_on = u1_e + gap
                u2_e = bi_on + u2.size // IN_CHUNK_SAMPLES
                tail = 34
                wav = np.concatenate([
                    np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                    u1,
                    np.zeros(gap * IN_CHUNK_SAMPLES, dtype=np.float32),
                    u2,
                    np.zeros(tail * IN_CHUNK_SAMPLES, dtype=np.float32),
                ])
                wav = add_room_noise_f32(wav, ndb, rng)
                n_ch = wav.size // IN_CHUNK_SAMPLES
                user_active = list(range(lead, u1_e)) + list(range(bi_on, u2_e))
                user_transcripts = [
                    {"span_id": f"{ep_id}_u1", "kind": "user_speech", "start_chunk": lead, "end_chunk": u1_e, "text": sp["turn1_text"]},
                    {"span_id": f"{ep_id}_u2", "kind": "user_speech", "start_chunk": bi_on, "end_chunk": u2_e, "text": sp["barge_in_text"]},
                ]
                spoken_spans = [
                    (u1_e + 1, bi_on + 1, "可以按这个思路来安排。"),
                    (u2_e + 1, min(n_ch - 5, u2_e + 22), "明白，已经改成你刚说的条件。"),
                ]
                bi_events = [{"event_id": f"{ep_id}_bi", "onset_chunk": bi_on, "yield_chunk": bi_on + 2, "pivot_start_chunk": u2_e + 1}]
                subtype = "barge_in_pos"
            eval_family = "barge_in"

        elif fam == "hard_noise_idle":
            n_ch = int(rng.integers(50, 72))
            mode = str(sp.get("noise_mode", "cough"))
            if mode == "distant_murmur" and sp.get("murmur_text"):
                mr = trim_silence_f32(tts.synthesize_pcm_f32(sp["murmur_text"], voice, sample_rate=IN_SR, speed=spd, pitch=pit))
                mq = apply_off_axis_filter(apply_off_axis_filter(mr, atten_db=-10.0), atten_db=-6.0)
                base = np.zeros(n_ch * IN_CHUNK_SAMPLES, dtype=np.float32)
                pos = min(base.size - 1, int(rng.uniform(1.5, 3.0) * IN_SR))
                end = min(base.size, pos + mq.size)
                base[pos:end] += mq[: end - pos]
            elif mode == "cough":
                base = synth_transient_cough_or_rustle(n_ch * 0.16, IN_SR, rng)
            else:
                base = np.zeros(n_ch * IN_CHUNK_SAMPLES, dtype=np.float32)
            wav = add_room_noise_f32(base, ndb if ndb is not None else float(rng.choice([-46.0, -52.0, -60.0])), rng)
            eval_family = "idle_wait"
            subtype = f"idle_{mode}"

        else:  # normal_qa
            u = _seg(sp["user_text"])
            u_e = lead + u.size // IN_CHUNK_SAMPLES
            wav = np.concatenate([
                np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                u,
                np.zeros(34 * IN_CHUNK_SAMPLES, dtype=np.float32),
            ])
            wav = add_room_noise_f32(wav, ndb, rng)
            n_ch = wav.size // IN_CHUNK_SAMPLES
            user_active = list(range(lead, u_e))
            user_transcripts = [{"span_id": f"{ep_id}_u1", "kind": "user_speech", "start_chunk": lead, "end_chunk": u_e, "text": sp["user_text"]}]
            spoken_spans = [(u_e + 1, min(n_ch - 5, u_e + 22), "好的，可以按这个方法来做。")]
            eval_family = "open_qa"
    except Exception as exc:
        print(f"  [Synth warn] skip {ep_id}: {exc}", flush=True)
        return None

    wav_rel = f"wavs_synth/{ep_id}.wav"
    write_pcm_f32_wav(out_dir / wav_rel, wav, IN_SR)

    spoken_by_c: Dict[int, str] = {}
    for s0, s1, stxt in spoken_spans:
        for c in range(max(0, s0), min(n_ch, s1 + 1)):
            spoken_by_c[c] = stxt if c == s0 else ""
    bc_set = {c for c in bc_chunks if 0 <= c < n_ch and c not in spoken_by_c}

    dummy_frames = [{"codes": [0] * 12}, {"codes": [0] * 12}]
    chunks_out = []
    for c in range(n_ch):
        if c in spoken_by_c:
            out_obj = {"audio": {"kind": "spoken", "frames": dummy_frames}, "spoken_text": spoken_by_c[c]}
        elif c in bc_set:
            out_obj = {"audio": {"kind": "spoken", "frames": dummy_frames}, "spoken_text": "嗯"}
        else:
            out_obj = {"audio": {"kind": "silent"}, "spoken_text": ""}
        chunks_out.append({
            "chunk_index": c,
            "timestamp_ms": c * 160,
            "input": {"audio_in_tokens": [0, 0]},
            "output": out_obj,
        })

    return {
        "episode_id": ep_id,
        "split": split,
        "family": eval_family,
        "six_family": fam,
        "subtype": subtype,
        "source_pool": "v19_expanded_synth",
        "user_voice": f"minimax_{voice}",
        "assistant_voice": "minimax_female-chengshu",
        "audio_in_wav": wav_rel,
        "annotations": {
            "user_active_chunks": sorted(set(user_active)),
            "user_transcripts": user_transcripts,
            "side_talk_chunks": sorted(set(side_talk_chunks)),
            "hesitation_pause_chunks": sorted(set(hesitation_pause_chunks)),
            "backchannel_chunk_indices": sorted(bc_set),
            "multi_events": {"barge_ins": bi_events, "delegations": [], "partials": [], "finals": []},
            "barge_in_onset_chunk": bi_events[0]["onset_chunk"] if bi_events else None,
            "assistant_yield_chunk": bi_events[0]["yield_chunk"] if bi_events else None,
        },
        "chunks": chunks_out,
    }


def ensure_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        return
    os.symlink(src.resolve(), dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build expanded 6-family P1aGatesV2 corpus (~1000 train / 120 val, zero leakage, zero SmoothConv/MagicHub).")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--val-per-family", type=int, default=20, help="Exact balanced val episodes per family (6 x 20 = 120).")
    parser.add_argument("--train-target-per-family", type=int, default=170, help="Target train episodes per family (6 x 170 ~ 1020).")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--max-workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "wavs_synth").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "wavs_ref").mkdir(parents=True, exist_ok=True)
    tts_cache_dir = args.out_dir / "tts_cache"
    tts_cache_dir.mkdir(parents=True, exist_ok=True)

    exact_norms, cjk_7grams, bi_7grams = build_forbidden_sets()
    print(f"[GateCorpus] Loaded benchmark leakage guard: exact={len(exact_norms)}, cjk7={len(cjk_7grams)}, bi7={len(bi_7grams)}", flush=True)

    used_norms: Set[str] = set()
    train_eps: List[Dict[str, Any]] = []
    val_eps: List[Dict[str, Any]] = []

    # 1. Retain minimax_v10_scale base (291 train + 20 val)
    for split_name, dst_list in [("train", train_eps), ("val", val_eps)]:
        for line in (V10_DIR / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            src_wav = V10_DIR / ep["audio_in_wav"]
            ref_rel = f"wavs_ref/v10_{split_name}_{ep['episode_id']}.wav"
            ensure_symlink(src_wav, args.out_dir / ref_rel)
            ep["audio_in_wav"] = ref_rel
            ep["six_family"] = map_v10_to_six_family(ep)
            ep["source_pool"] = f"minimax_v10_{split_name}"
            for t in extract_ep_texts(ep):
                nz = norm_zh(t)
                if len(nz) >= 5:
                    used_norms.add(nz)
            dst_list.append(ep)

    print(
        f"[GateCorpus] Base minimax_v10_scale: train={len(train_eps)} ({dict(Counter(e['six_family'] for e in train_eps))}), "
        f"val={len(val_eps)} ({dict(Counter(e['six_family'] for e in val_eps))})",
        flush=True,
    )

    # 2. Reuse existing RSI 6-family timing episodes (STRICTLY native-CN voices ONLY, zero leakage, zero dedup collision)
    rsi_reused = 0
    rsi_skipped_voice = 0
    rsi_skipped_leak = 0
    rsi_skipped_dup = 0
    for jsonl_p in sorted(RSI_ROUNDS_DIR.glob("round_*/targeted_synth/timing/rsi_timing_train.jsonl")):
        base_dir = jsonl_p.parent
        for line in jsonl_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            uv = str(ep.get("user_voice") or "")
            if voice_is_banned(uv):
                rsi_skipped_voice += 1
                continue
            src_wav = base_dir / ep["audio_in_wav"]
            if not src_wav.is_file():
                continue
            txts = extract_ep_texts(ep)
            if has_leakage(txts, exact_norms, cjk_7grams, bi_7grams) is not None:
                rsi_skipped_leak += 1
                continue
            key_norm = "|".join(norm_zh(x) for x in txts if len(norm_zh(x)) >= 4)
            if key_norm and key_norm in used_norms:
                rsi_skipped_dup += 1
                continue
            if key_norm:
                used_norms.add(key_norm)
            sf = map_rsi_to_six_family(ep)
            ref_rel = f"wavs_ref/rsi_{ep['episode_id']}.wav"
            ensure_symlink(src_wav, args.out_dir / ref_rel)
            ep["audio_in_wav"] = ref_rel
            ep["six_family"] = sf
            ep["source_pool"] = "rsi_native_cn_reuse"
            train_eps.append(ep)
            rsi_reused += 1

    print(
        f"[GateCorpus] Reused native-CN RSI timing eps: kept={rsi_reused} "
        f"(skipped: banned_voice={rsi_skipped_voice}, leak={rsi_skipped_leak}, dup={rsi_skipped_dup})",
        flush=True,
    )
    tr_counts = Counter(e["six_family"] for e in train_eps)
    va_counts = Counter(e["six_family"] for e in val_eps)
    print(f"  Current train by 6-family: {dict(tr_counts)} (total={len(train_eps)})", flush=True)
    print(f"  Current val   by 6-family: {dict(va_counts)} (total={len(val_eps)})", flush=True)

    # 3. Plan fresh native-CN & bilingual 6-family scripts (strictly disjoint between val and train!)
    plan_path = args.out_dir / "synth_plan.jsonl"
    if plan_path.is_file():
        planned_specs = [json.loads(l) for l in plan_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[GateCorpus] Resumed {len(planned_specs)} planned fresh synth specs from {plan_path.name}", flush=True)
    else:
        chat = MagpieChatClient(timeout_s=90.0)
        probe_info = chat.probe()
        print(f"[GateCorpus] MagpieChatClient probe: {probe_info}", flush=True)
        assert chat.available, f"MagpieChatClient unavailable: {probe_info}"
        rng_plan = random.Random(args.seed)
        planned_specs = []
        seq_no = 0

        for fi, fam in enumerate(SIX_FAMILIES):
            need_val = max(0, args.val_per_family - va_counts[fam])
            need_tr = max(0, args.train_target_per_family - tr_counts[fam])
            need_total = need_val + need_tr
            if need_total == 0:
                continue

            print(f"[GateCorpus] Generating {need_total} fresh scripts for '{fam}' (val={need_val}, train={need_tr})...", flush=True)
            if fam == "hard_noise_idle":
                # Mix 1/3 distant murmur (needs text), 1/3 cough/rustle, 1/3 steady room noise/pure silence
                n_murmur = max(8, (need_total + 2) // 3)
                murmurs = llm_generate_family_scripts(
                    chat, fam, n_murmur, args.seed + fi * 1000, exact_norms, cjk_7grams, bi_7grams, used_norms
                )
                items_fam: List[Dict[str, Any]] = []
                m_idx = 0
                for k in range(need_total):
                    mode = ["distant_murmur", "cough", "steady_noise"][k % 3]
                    if mode == "distant_murmur" and m_idx < len(murmurs):
                        it = dict(murmurs[m_idx])
                        m_idx += 1
                        it["noise_mode"] = "distant_murmur"
                    else:
                        it = {"family": fam, "noise_mode": "cough" if k % 2 == 0 else "steady_noise"}
                    items_fam.append(it)
            else:
                items_fam = llm_generate_family_scripts(
                    chat, fam, need_total, args.seed + fi * 1000, exact_norms, cjk_7grams, bi_7grams, used_norms
                )
            print(f"  -> got {len(items_fam)}/{need_total} unique zero-leakage scripts for '{fam}'", flush=True)
            rng_plan.shuffle(items_fam)

            val_slice = items_fam[:need_val]
            tr_slice = items_fam[need_val:]
            for split_tag, sl in [("val", val_slice), ("train", tr_slice)]:
                for idx_i, it in enumerate(sl):
                    seq_no += 1
                    voice = APPROVED_NATIVE_CN_VOICES[(seq_no + fi) % len(APPROVED_NATIVE_CN_VOICES)]
                    spd = round(rng_plan.choice([0.92, 0.96, 1.0, 1.04, 1.08]), 2)
                    pit = int(rng_plan.choice([-1, 0, 0, 0, 1]))
                    ndb = rng_plan.choice([None, -55.0, -48.0, -42.0]) if fam != "hard_noise_idle" else rng_plan.choice([-62.0, -52.0, -46.0, -40.0])
                    sp_out = dict(it)
                    sp_out.update({
                        "episode_id": f"v19exp_{split_tag}_{fam}_{seq_no:04d}",
                        "split": split_tag,
                        "family": fam,
                        "user_voice": voice,
                        "speed": spd,
                        "pitch": pit,
                        "noise_db": ndb,
                        "seed": args.seed + seq_no * 37,
                    })
                    # For dynamic_barge_in: 25% hard-negative speaking spans (noise/cough, NO barge-in) for BargeInGate calibration
                    if fam == "dynamic_barge_in" and (idx_i % 4 == 3):
                        sp_out["is_barge_hard_neg"] = True
                    # For side_talk_readdress: ensure balanced ~50% pure side-talk / ~50% side-talk+readdress
                    if fam == "side_talk_readdress" and (idx_i % 2 == 0):
                        sp_out["question"] = ""
                    planned_specs.append(sp_out)

        with plan_path.open("w", encoding="utf-8") as f:
            for sp in planned_specs:
                f.write(json.dumps(sp, ensure_ascii=False) + "\n")
        print(f"[GateCorpus] Saved {len(planned_specs)} planned fresh specs -> {plan_path}", flush=True)

    # 4. Synthesize fresh episodes with incremental 50-item checkpointing & 6 concurrent Magpie workers
    prog_path = args.out_dir / "synth_progress.jsonl"
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if prog_path.is_file():
        for line in prog_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ep = json.loads(line)
                if (args.out_dir / ep["audio_in_wav"]).is_file():
                    done_by_id[ep["episode_id"]] = ep
    print(f"[GateCorpus] Already synthesized & cached: {len(done_by_id)}/{len(planned_specs)} fresh episodes", flush=True)

    remaining = [sp for sp in planned_specs if sp["episode_id"] not in done_by_id]
    if remaining:
        tts = MagpieTtsClient(cache_dir=tts_cache_dir, max_workers=args.max_workers)
        chunk_sz = 50
        for b0 in range(0, len(remaining), chunk_sz):
            batch = remaining[b0 : b0 + chunk_sz]
            # Collect all unique TTS jobs for this 50-episode block
            jobs: List[Tuple[str, str, float, int]] = []
            for sp in batch:
                v, spd, pit, fam = sp["user_voice"], float(sp["speed"]), int(sp["pitch"]), sp["family"]
                if fam == "normal_qa":
                    jobs.append((sp["user_text"], v, spd, pit))
                elif fam == "hesitation_false_pause":
                    jobs.extend([(sp["part1"], v, spd, pit), (sp["part2"], v, spd, pit)])
                elif fam == "side_talk_readdress":
                    jobs.append((sp["side_talk"], v, spd, pit))
                    if sp.get("question"):
                        jobs.append((sp["question"], v, spd, pit))
                elif fam == "long_narrative_bc":
                    for cl in sp["clauses"]:
                        jobs.append((cl, v, spd, pit))
                    jobs.append((sp["final_question"], v, spd, pit))
                elif fam == "dynamic_barge_in":
                    jobs.append((sp["turn1_text"], v, spd, pit))
                    if not sp.get("is_barge_hard_neg"):
                        jobs.append((sp["barge_in_text"], v, spd, pit))
                elif fam == "hard_noise_idle" and sp.get("noise_mode") == "distant_murmur" and sp.get("murmur_text"):
                    jobs.append((sp["murmur_text"], v, spd, pit))

            if jobs:
                tts.synthesize_batch_mp3(jobs, skip_errors=True)

            newly_built = []
            for sp in batch:
                ep = build_single_synth_episode(sp, tts, args.out_dir)
                if ep is not None:
                    done_by_id[ep["episode_id"]] = ep
                    newly_built.append(ep)

            with prog_path.open("a", encoding="utf-8") as f:
                for ep in newly_built:
                    f.write(json.dumps(ep, ensure_ascii=False) + "\n")
            print(
                f"[GateCorpus] Checkpoint {min(b0 + chunk_sz, len(remaining))}/{len(remaining)} "
                f"(total done={len(done_by_id)}/{len(planned_specs)}, tts_stats={dict(tts.stats)})",
                flush=True,
            )

    # Merge freshly synthesized episodes into train_eps & val_eps
    for sp in planned_specs:
        ep = done_by_id.get(sp["episode_id"])
        if ep is None:
            continue
        if ep["split"] == "val":
            val_eps.append(ep)
        else:
            train_eps.append(ep)

    # 5. HARD ZERO-LEAKAGE AUDIT (benchmarks + train/val disjoint + voice audit + zero SmoothConv/MagicHub)
    leak_violations: List[str] = []
    voice_violations: List[str] = []
    val_norms: Set[str] = set()
    val_7grams: Set[str] = set()

    for ep in val_eps:
        if "Wise_Woman" in ep["user_voice"] or "Friendly_Person" in ep["user_voice"]:
            voice_violations.append(f"val:{ep['episode_id']}:{ep['user_voice']}")
        if ep["source_pool"] != "minimax_v10_val" and voice_is_banned(ep["user_voice"]):
            voice_violations.append(f"val_new:{ep['episode_id']}:{ep['user_voice']}")
        txts = extract_ep_texts(ep)
        lk = has_leakage(txts, exact_norms, cjk_7grams, bi_7grams)
        if lk is not None:
            leak_violations.append(f"val:{ep['episode_id']}:{lk}")
        for t in txts:
            nz = norm_zh(t)
            if len(nz) >= 5:
                val_norms.add(nz)
            for i in range(0, max(0, len(nz) - 6)):
                val_7grams.add(nz[i : i + 7])

    clean_train_eps: List[Dict[str, Any]] = []
    tv_overlap_dropped = 0
    dropped_leak_eps: List[str] = []
    for ep in train_eps:
        if "Wise_Woman" in ep["user_voice"] or "Friendly_Person" in ep["user_voice"]:
            voice_violations.append(f"train:{ep['episode_id']}:{ep['user_voice']}")
        if ep["source_pool"] != "minimax_v10_train" and voice_is_banned(ep["user_voice"]):
            voice_violations.append(f"train_new:{ep['episode_id']}:{ep['user_voice']}")
        txts = extract_ep_texts(ep)
        lk = has_leakage(txts, exact_norms, cjk_7grams, bi_7grams)
        if lk is not None:
            dropped_leak_eps.append(f"train:{ep['episode_id']}:{lk}")
            continue
        # Ensure strict train/val text disjointness
        tv_hit = False
        for t in txts:
            nz = norm_zh(t)
            if len(nz) >= 5 and nz in val_norms:
                tv_hit = True
                break
            for i in range(0, max(0, len(nz) - 6)):
                if nz[i : i + 7] in val_7grams:
                    tv_hit = True
                    break
            if tv_hit:
                break
        if tv_hit and ep["source_pool"] != "minimax_v10_train":
            tv_overlap_dropped += 1
            continue
        clean_train_eps.append(ep)

    train_eps = clean_train_eps
    # Also run official RSI zero-leakage assertion per new episode to filter any banned blind substring (e.g. E01-E10 keywords)
    rsi_sub_dropped = 0
    def _passes_rsi_strict(ep: Dict[str, Any]) -> bool:
        if ep["source_pool"].startswith("minimax_v10_"):
            return True
        try:
            rsi_assert_zero_leakage([ep], context="v19_ep_check", allow_val_voices=True)
            return True
        except Exception:
            return False

    clean_val_eps: List[Dict[str, Any]] = []
    for ep in val_eps:
        if _passes_rsi_strict(ep):
            clean_val_eps.append(ep)
        else:
            rsi_sub_dropped += 1
    val_eps = clean_val_eps

    clean_tr2: List[Dict[str, Any]] = []
    for ep in train_eps:
        if _passes_rsi_strict(ep):
            clean_tr2.append(ep)
        else:
            rsi_sub_dropped += 1
    train_eps = clean_tr2

    # If any val family dropped below target due to a banned substring, promote a clean new train ep from the same family
    va_c2 = Counter(e["six_family"] for e in val_eps)
    for fam in SIX_FAMILIES:
        while va_c2[fam] < args.val_per_family:
            cand_idx = next(
                (i for i, e in enumerate(train_eps) if e["six_family"] == fam and e["source_pool"] == "v19_expanded_synth"),
                None,
            )
            if cand_idx is None:
                break
            ep_p = train_eps.pop(cand_idx)
            ep_p["split"] = "val"
            val_eps.append(ep_p)
            va_c2[fam] += 1

    print(f"[GateCorpus] RSI strict substring filter dropped {rsi_sub_dropped} eps; final train={len(train_eps)}, val={len(val_eps)}", flush=True)

    new_eps_only = [e for e in (train_eps + val_eps) if not e["source_pool"].startswith("minimax_v10_")]
    if new_eps_only:
        rsi_assert_zero_leakage(new_eps_only, context="v19_expanded_gates", allow_val_voices=True)

    assert len(leak_violations) == 0, f"Leakage violations: {leak_violations[:5]}"
    assert len(voice_violations) == 0, f"Voice violations: {voice_violations[:5]}"

    # Write final JSONLs + manifest + leakage audit
    tr_jsonl = args.out_dir / "train_expanded.jsonl"
    va_jsonl = args.out_dir / "val_expanded.jsonl"
    with tr_jsonl.open("w", encoding="utf-8") as f:
        for ep in train_eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
    with va_jsonl.open("w", encoding="utf-8") as f:
        for ep in val_eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "smoothconv_or_magichub_used": False,
        "train_total": len(train_eps),
        "val_total": len(val_eps),
        "train_by_six_family": dict(Counter(e["six_family"] for e in train_eps)),
        "val_by_six_family": dict(Counter(e["six_family"] for e in val_eps)),
        "train_by_source": dict(Counter(e["source_pool"] for e in train_eps)),
        "val_by_source": dict(Counter(e["source_pool"] for e in val_eps)),
        "train_val_overlap_dropped": tv_overlap_dropped,
        "leakage_violations": 0,
        "voice_violations": 0,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "leakage_audit.json").write_text(
        json.dumps({"passed": True, "leak_violations": leak_violations, "voice_violations": voice_violations}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\n=== EXPANDED GATE CORPUS READY ===", flush=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
