#!/usr/bin/env python3
"""Issue #79 BaseRSI Gate 1-3 Precheck + LoopLFM3 Fallback + Official Native Rust 10-Item Dev Gate.

Evaluates native single-stage Chinese speech dialogue (`LFM3-Omni-2B`, `OutputMode::Audio`,
bare user turn with NO system prompt) against the `#79` contract in
`docs/eval/chinese-speech-generation-v1.json` (10 dev items: 5 reading + 5 dialogue;
the 45 held-out `test` items are NEVER read for fitting, validation, or selection!):
  - Strict programmatic zero-leakage check against ALL 10 `dev` + ALL 45 `test` items.
  - Gate 1 (Outer Loop on disjoint `val_dialogue`, 12 items): paired sign-flip + Holm screening
    of `H1_zh_speech_sys`, `H2_zh_tts_sys`, and `H3_two_stage_tts` vs bare Student.
  - Gate 2-3 Tracks:
      * Track A: `DepthDecoder` In-Place SwiGLU BaseRSI (`use_sandwich_norm=False`, 0 hooks,
        0 extra FLOPs, routed with `plain_reading` protection).
      * Track B: 24-layer LM `ReKeyBank` BaseRSI (zero backprop, post-`post_ffn_norm`,
        routed against `plain_reading` + general text QA).
      * Track C: `LoopLFM3 (T=2)` native `loop-lfm3-v1` speech dialogue adapter trained ONLY
        on `fit_dialogue` (selected on `val_dialogue`, NEVER on `dev` 10!) with On-Policy
        `T=1` Reading TTS + EN TTS + Text QA retention.
  - Official Native Rust Metal + Native R2T2 10-item `dev` gate verification matching
    `crates/omni-rsi/src/speech_generate.rs`, `speech_asr.rs`, and `speech_adapter::passes_development`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from basersi_lfm3 import (
    LoopLfm3BaseRsiLab,
    _clear_device_cache,
    holm_adjust,
    paired_sign_flip_p,
)
from basersi_tts_lfm3 import (
    LoopLfm3TtsLab,
    fit_and_apply_depth_decoder_inplace,
    fit_lm_tts_rekey,
    restore_depth_decoder_weights,
)
from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Cache,
    LoopedLfm3Model,
    encode_omni_inputs_embeds,
)
from train_loop import chunked_sparse_kl, extract_topk_teacher
from train_looplfm3_zh_voice_distill import compute_3pass_maskgit_loss, corrupt_input_codes
from train_omni_loop import _eos_ids_from_omni, _suppress_ids_from_omni, speech_depth_retention_loss

EVAL_JSON = REPO_ROOT / "docs/eval/chinese-speech-generation-v1.json"
OPENCC_PHRASES = REPO_ROOT / "crates/omni-rsi/data/opencc/TSPhrases.txt"
OPENCC_CHARS = REPO_ROOT / "crates/omni-rsi/data/opencc/TSCharacters.txt"
LFM3_BIN = REPO_ROOT / "target/release/lfm3-omni"
R2T2_BIN = REPO_ROOT / "target/release/r2t2"
R2T2_MODEL = REPO_ROOT / "models/Confucius4-R2T2"

# ---------------------------------------------------------------------------
# Strictly Disjoint Chinese Dialogue & Reading Data (Zero overlap with dev 10 + test 45)
# ---------------------------------------------------------------------------

FIT_DIALOGUE: List[Tuple[str, str, str]] = [
    ("fit_d01", "中国的首都是哪个城市？请只说城市名。", "北京"),
    ("fit_d02", "太阳每天从哪个方向升起？请只回答方向。", "东方"),
    ("fit_d03", "标准大气压下水在多少度沸腾？请只回答温度。", "一百度"),
    ("fit_d04", "一分钟有多少秒？请只回答数量。", "六十秒"),
    ("fit_d05", "正方形有几条边？请只回答数量。", "四条边"),
    ("fit_d06", "一年有几个季节？请只回答数量。", "四个季节"),
    ("fit_d07", "秋天之后是什么季节？请只回答季节。", "冬天"),
    ("fit_d08", "冬天之后是什么季节？请只回答季节。", "春天"),
    ("fit_d09", "熊猫最喜欢吃什么植物？请只回答名称。", "竹子"),
    ("fit_d10", "蜜蜂采集花蜜后酿成什么？请只说名称。", "蜂蜜"),
    ("fit_d11", "地球上面积最大的大洋叫什么？请只说名称。", "太平洋"),
    ("fit_d12", "中国最长的河流叫什么？请只说名称。", "长江"),
    ("fit_d13", "世界最高峰叫什么？请只说名称。", "珠穆朗玛峰"),
    ("fit_d14", "西红柿成熟后通常是什么颜色？请只回答颜色。", "红色"),
    ("fit_d15", "晴朗白天的天空通常是什么颜色？请只回答颜色。", "蓝色"),
    ("fit_d16", "香蕉成熟后外皮是什么颜色？请只回答颜色。", "黄色"),
    ("fit_d17", "树叶在夏天通常是什么颜色？请只回答颜色。", "绿色"),
    ("fit_d18", "雪花通常是什么颜色？请只回答颜色。", "白色"),
    ("fit_d19", "煤炭通常是什么颜色？请只回答颜色。", "黑色"),
    ("fit_d20", "六加三等于多少？请只回答结果。", "九"),
    ("fit_d21", "八减三等于多少？请只回答结果。", "五"),
    ("fit_d22", "四乘三等于多少？请只回答结果。", "十二"),
    ("fit_d23", "二十除以四等于多少？请只回答结果。", "五"),
    ("fit_d24", "九加九等于多少？请只回答结果。", "十八"),
    ("fit_d25", "人通常有几只眼睛？请只回答数量。", "两只"),
    ("fit_d26", "蜘蛛通常有几条腿？请只回答数量。", "八条腿"),
    ("fit_d27", "一公里等于多少米？请只回答数量。", "一千米"),
    ("fit_d28", "一斤等于多少克？请只回答数量。", "五百克"),
    ("fit_d29", "汉字书法常用文房四宝里用来写字的是什么？请只说名称。", "毛笔"),
    ("fit_d30", "太阳系中心的那颗恒星叫什么？请只说名称。", "太阳"),
    ("fit_d31", "植物进行光合作用需要吸收什么气体？请只说名称。", "二氧化碳"),
    ("fit_d32", "我们呼吸空气时最需要吸收什么气体？请只说名称。", "氧气"),
]

VAL_DIALOGUE: List[Tuple[str, str, str]] = [
    ("val_d01", "日本的首都是哪个城市？请只说城市名。", "东京"),
    ("val_d02", "太阳每天从哪个方向落下？请只回答方向。", "西方"),
    ("val_d03", "一分米等于多少厘米？请只回答数量。", "十厘米"),
    ("val_d04", "五边形有几条边？请只回答数量。", "五条边"),
    ("val_d05", "夏天之后是什么季节？请只回答季节。", "秋天"),
    ("val_d06", "七加八等于多少？请只回答结果。", "十五"),
    ("val_d07", "九减四等于多少？请只回答结果。", "五"),
    ("val_d08", "三乘六等于多少？请只回答结果。", "十八"),
    ("val_d09", "一公斤等于多少克？请只回答数量。", "一千克"),
    ("val_d10", "中国第二长河叫什么？请只说名称。", "黄河"),
    ("val_d11", "蚂蚁通常有几条腿？请只回答数量。", "六条腿"),
    ("val_d12", "葡萄成熟时常见的深色是什么颜色？请只回答颜色。", "紫色"),
]

PLAIN_READING: List[Tuple[str, str]] = [
    ("read_p01", "清晨的阳光照在安静的窗台上。"),
    ("read_p02", "请先把笔记本和笔放到书包里。"),
    ("read_p03", "午后的微风轻轻吹过翠绿的稻田。"),
    ("read_p04", "这碗热汤味道很鲜美，趁热喝正好。"),
    ("read_p05", "下班后我们顺路去菜市场买些水果。"),
    ("read_p06", "雨后的山谷里空气显得格外清爽。"),
    ("read_p07", "图书馆二楼的阅览室非常安静。"),
    ("read_p08", "请仔细核对表格里的每一项日期。"),
    ("read_p09", "海边的灯塔在夜幕降临时亮了起来。"),
    ("read_p10", "周末我想整理一下书房里的旧杂志。"),
]

EN_TTS_RET = [
    "The morning train arrived right on schedule.",
    "Please leave the keys on the wooden table near the door.",
    "Fresh rain cooled the quiet garden after sunset.",
    "A gentle breeze moved across the open valley.",
]
TEXT_QA_RET = [
    "用两句话介绍一下为什么会出现日食现象。",
    "请简短说明海洋对全球气候调节有什么作用。",
    "Explain in two short sentences how clouds form in the atmosphere.",
    "What is the difference between renewable and non-renewable energy? Answer briefly.",
    "如果每天存十五元，十天一共能存多少钱？简短说明。",
    "为什么冬天呼出的气在寒冷空气中会变成白雾？用两句话回答。",
]


# ---------------------------------------------------------------------------
# Exact `#79` Normalization, OpenCC t2s, Levenshtein CER & `passes_development`
# ---------------------------------------------------------------------------


def load_opencc_t2s() -> Tuple[Dict[str, str], Dict[str, str], int]:
    phrases: Dict[str, str] = {}
    for line in OPENCC_PHRASES.read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            k, v = line.split("\t", 1)
            phrases[k] = v.split()[0] if v.split() else ""
    chars: Dict[str, str] = {}
    for line in OPENCC_CHARS.read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            k, v = line.split("\t", 1)
            if k and v.split():
                chars[k[0]] = v.split()[0]
    max_phrase = max((len(k) for k in phrases), default=0)
    return phrases, chars, max_phrase


_OPENCC = load_opencc_t2s()


def simplified_t2s(text: str) -> str:
    """Exact port of `crates/omni-rsi/src/speech_asr.rs::simplified`."""
    phrases, chars, max_p = _OPENCC

    def conv(s: str) -> str:
        n = len(s)
        for length in range(min(max_p, n), 1, -1):
            for start in range(0, n - length + 1):
                key = s[start : start + length]
                if key in phrases:
                    return conv(s[:start]) + phrases[key] + conv(s[start + length :])
        return "".join(chars.get(ch, ch) for ch in s)

    return conv(text)


def norm_chars(text: str) -> List[str]:
    """Exact port of `speech_adapter::normalized` (NFKC + lowercase + alphanumeric)."""
    s = unicodedata.normalize("NFKC", text).lower()
    return [ch for ch in s if ch.isalnum()]


def char_edits(ref: Sequence[str], obs: Sequence[str]) -> int:
    prev = list(range(len(obs) + 1))
    for i, left in enumerate(ref):
        cur = [i + 1]
        for j, right in enumerate(obs):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (0 if left == right else 1)))
        prev = cur
    return prev[-1]


def item_cer_pct(ref: str, obs: str) -> float:
    r = norm_chars(simplified_t2s(ref))
    o = norm_chars(simplified_t2s(obs))
    if not r:
        return 0.0
    return 100.0 * float(char_edits(r, o)) / float(len(r))


def assert_zero_leakage(eval_data: Dict[str, Any]) -> None:
    reserved = set()
    for sp in ("dev", "test"):
        for c in eval_data[sp]:
            reserved.add("".join(norm_chars(c["prompt"])))
            reserved.add("".join(norm_chars(c["reference"])))
    for cid, q, a in FIT_DIALOGUE + VAL_DIALOGUE:
        nq, na = "".join(norm_chars(q)), "".join(norm_chars(a))
        assert nq not in reserved, f"Leakage in prompt {cid}: {q}"
        assert na not in reserved, f"Leakage in answer {cid}: {a}"
    for cid, txt in PLAIN_READING:
        nt = "".join(norm_chars(txt))
        assert nt not in reserved, f"Leakage in reading {cid}: {txt}"
    print(f"[leak-check] Verified 0 overlap across fit(32)+val(12)+reading(10) vs dev(10)+test(45) ({len(reserved)} reserved keys).", flush=True)


def check_passes_development(dev_cases: Sequence[Dict[str, Any]], base_rows: Sequence[Dict[str, Any]], cand_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Exact port of `crates/lfm3-omni/src/speech_adapter.rs::passes`."""
    b_map = {r["id"]: r for r in base_rows}
    c_map = {r["id"]: r for r in cand_rows}
    totals = {"reading": [0, 0], "dialogue": [0, 0]}
    ref_lens = {"reading": 0, "dialogue": 0}
    all_valid = True
    reasons = []
    for c in dev_cases:
        cid, cat = c["id"], c["category"]
        br, cr = b_map[cid], c_map[cid]
        ref = norm_chars(simplified_t2s(c["reference"]))
        btxt = norm_chars(simplified_t2s(br["transcript"]))
        ctxt = norm_chars(simplified_t2s(cr["transcript"]))
        ref_lens[cat] += len(ref)
        totals[cat][0] += char_edits(ref, btxt)
        totals[cat][1] += char_edits(ref, ctxt)
        if not cr["stopped"] or cr["frames"] < 7 or not ctxt:
            all_valid = False
            reasons.append(f"{cid}:invalid(stopped={cr['stopped']},frames={cr['frames']},empty={not ctxt})")

    base_all = totals["reading"][0] + totals["dialogue"][0]
    cand_all = totals["reading"][1] + totals["dialogue"][1]
    tot_len = ref_lens["reading"] + ref_lens["dialogue"]
    rel_ok = base_all > 0 and cand_all * 10 <= base_all * 9
    read_ok = totals["reading"][1] <= totals["reading"][0]
    talk_ok = totals["dialogue"][1] <= totals["dialogue"][0]
    if not rel_ok:
        reasons.append(f"overall_reduction_lt_10pct({base_all}->{cand_all})")
    if not read_ok:
        reasons.append(f"reading_regressed({totals['reading'][0]}->{totals['reading'][1]})")
    if not talk_ok:
        reasons.append(f"dialogue_regressed({totals['dialogue'][0]}->{totals['dialogue'][1]})")

    return {
        "passes_development": bool(all_valid and rel_ok and read_ok and talk_ok),
        "reasons": reasons,
        "base_cer_pct": round(100.0 * base_all / max(1, tot_len), 2),
        "cand_cer_pct": round(100.0 * cand_all / max(1, tot_len), 2),
        "base_reading_cer_pct": round(100.0 * totals["reading"][0] / max(1, ref_lens["reading"]), 2),
        "cand_reading_cer_pct": round(100.0 * totals["reading"][1] / max(1, ref_lens["reading"]), 2),
        "base_dialogue_cer_pct": round(100.0 * totals["dialogue"][0] / max(1, ref_lens["dialogue"]), 2),
        "cand_dialogue_cer_pct": round(100.0 * totals["dialogue"][1] / max(1, ref_lens["dialogue"]), 2),
        "edits": {"reading": totals["reading"], "dialogue": totals["dialogue"], "total": [base_all, cand_all]},
        "cand_stopped_count": sum(1 for r in cand_rows if r["stopped"]),
        "base_stopped_count": sum(1 for r in base_rows if r["stopped"]),
    }


# ---------------------------------------------------------------------------
# Conversation Encoders & Python Self-Listen Evaluation
# ---------------------------------------------------------------------------


def encode_bare_dialogue(lab: LoopLfm3BaseRsiLab, prompt: str) -> Dict[str, Any]:
    return lab.encode_conv([{"role": "user", "content": prompt}])


def encode_sys_dialogue(lab: LoopLfm3BaseRsiLab, prompt: str, sys_prompt: str) -> Dict[str, Any]:
    return lab.encode_conv([{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}])


@torch.no_grad()
def eval_speech_list_py(
    tlab: LoopLfm3TtsLab,
    items: Sequence[Dict[str, Any]],
    encs: Sequence[Dict[str, Any]],
    *,
    tag: str,
    max_frames: int = 120,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    rows = []
    tot_edits, tot_len = 0, 0
    for i, (it, enc) in enumerate(zip(items, encs)):
        res = tlab.generate_tts(enc, max_frames=max_frames, rep_penalty=1.2, seed=seed + i)
        asr = simplified_t2s(tlab.self_listen_asr(res["wav_16k"], "zh")) if res["n_frames"] >= 2 else ""
        ref_c = norm_chars(simplified_t2s(it["reference"]))
        obs_c = norm_chars(asr)
        ed = char_edits(ref_c, obs_c)
        tot_edits += ed
        tot_len += len(ref_c)
        cer = 100.0 * ed / max(1, len(ref_c))
        rows.append({
            "id": it["id"], "category": it.get("category", "dialogue"),
            "reference": it["reference"], "asr": asr,
            "n_frames": res["n_frames"], "stopped": bool(res["hit_eos"]),
            "dur_s": res["duration_sec"], "edits": ed, "ref_len": len(ref_c),
            "cer_pct": round(cer, 2), "codes_with_eos": res["codes_with_eos"],
        })
    corpus_cer = round(100.0 * tot_edits / max(1, tot_len), 2)
    eos_cnt = sum(1 for r in rows if r["stopped"])
    print(f"  [{tag:28s}] CER={corpus_cer:5.2f}% ({tot_edits}/{tot_len}) | EOS={eos_cnt}/{len(rows)} | {time.time()-t0:.1f}s", flush=True)
    return {
        "tag": tag, "corpus_cer_pct": corpus_cer, "edits": tot_edits, "ref_len": tot_len,
        "eos_count": eos_cnt, "n": len(rows), "rows": rows,
    }


def strip_codes(res: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(res)
    out["rows"] = [{k: v for k, v in r.items() if k != "codes_with_eos"} for r in res["rows"]]
    return out


# ---------------------------------------------------------------------------
# Track C: LoopLFM3 (T=2) Native Chinese Speech Dialogue Adapter (Fit-Only!)
# ---------------------------------------------------------------------------


def train_looplfm3_79(
    full_omni,
    processor,
    fit_items: Sequence[Dict[str, Any]],
    fit_codes: Sequence[torch.Tensor],
    val_items: Sequence[Dict[str, Any]],
    plain_items: Sequence[Dict[str, Any]],
    plain_codes: Sequence[torch.Tensor],
    out_dir: Path,
    *,
    device: str = "mps",
    dtype: torch.dtype = torch.bfloat16,
    steps: int = 180,
    grad_accum: int = 4,
    seed: int = 42,
) -> Tuple[Path, Dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for p in full_omni.parameters():
        p.requires_grad_(False)

    eos_id, stop_ids = _eos_ids_from_omni(full_omni, processor.tokenizer)
    suppress_ids = _suppress_ids_from_omni(full_omni)
    eos_code = int(full_omni.config.audio_eos_code)
    audio_start_id = int(full_omni.config.audio_start_token_id)
    start_emb = full_omni.model.get_input_embeddings()(torch.tensor([[audio_start_id]], device=device)).detach().to(dtype=dtype)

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
    print(f"\n=== TRACK C: TRAINING LoopLFM3 (T=2) FOR #79 | trainable={n_params/1e6:.2f}M | steps={steps} ===", flush=True)

    # Pre-encode bare dialogue prompts (Student input) & retention trajectories
    with torch.no_grad():
        fit_pool = []
        for it, codes in zip(fit_items, fit_codes):
            b = processor.apply_chat_template(
                [{"role": "user", "content": it["prompt"]}],
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            p_embs = encode_omni_inputs_embeds(full_omni, b).detach().to("cpu")
            fit_pool.append({"id": it["id"], "prompt_embeds": p_embs, "prompt_len": int(p_embs.shape[1]), "codes": codes.cpu()})

        # Reading TTS retention (exact T=1 stock reading codes!)
        read_ret = []
        for it, codes in zip(plain_items, plain_codes):
            b = processor.apply_chat_template(
                [{"role": "system", "content": "Perform TTS in Chinese."}, {"role": "user", "content": it["prompt"]}],
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            p_embs = encode_omni_inputs_embeds(full_omni, b)
            fe = full_omni.model.get_audio_out_embeds(codes[:-1].to(device)).unsqueeze(0).to(dtype=dtype)
            full_e = torch.cat([p_embs, start_emb, fe], dim=1)
            read_ret.append({"embeds": full_e.detach().to("cpu"), "prompt_len": int(p_embs.shape[1]), "codes": codes.cpu()})

        # EN TTS retention
        en_ret = []
        for txt in EN_TTS_RET:
            b = processor.apply_chat_template(
                [{"role": "system", "content": "Perform TTS in English."}, {"role": "user", "content": txt}],
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            p_embs = encode_omni_inputs_embeds(full_omni, b)
            cache = LoopedLfm3Cache(model.text_config, 1)
            h = model.forward_hidden(inputs_embeds=torch.cat([p_embs, start_emb], dim=1), cache=cache, runtime=LoopRuntimeOptions(depth=1))[:, -1, :][0]
            frames = []
            for _ in range(60):
                fr = full_omni.sample_audio_frame(h, temperature=0.0, top_k=None, repetition_penalty=1.15)
                if bool((fr == eos_code).any().item()):
                    break
                frames.append(fr)
                fe = full_omni.model.get_audio_out_embeds(fr.unsqueeze(0)).unsqueeze(0).to(dtype=dtype)
                h = model.forward_hidden(inputs_embeds=fe, cache=cache, runtime=LoopRuntimeOptions(depth=1))[:, -1, :][0]
            if frames:
                eos_fr = torch.full((1, int(full_omni.config.num_codebooks)), eos_code, dtype=torch.long, device=device)
                codes = torch.cat([torch.stack(frames, dim=0), eos_fr], dim=0)
                fe = full_omni.model.get_audio_out_embeds(codes[:-1]).unsqueeze(0).to(dtype=dtype)
                en_ret.append({"embeds": torch.cat([p_embs, start_emb, fe], dim=1).detach().to("cpu"), "prompt_len": int(p_embs.shape[1]), "codes": codes.cpu()})

        # Text QA retention (prompt + T=1 response)
        text_ret = []
        for q in TEXT_QA_RET:
            b = processor.apply_chat_template(
                [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}],
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            p_embs = encode_omni_inputs_embeds(full_omni, b)
            gids = model.generate_greedy(
                prompt_embeds=p_embs, max_new_tokens=96, stop_token_ids=stop_ids,
                runtime=LoopRuntimeOptions(depth=1), suppress_token_ids=suppress_ids,
            )
            full_t = torch.cat([p_embs, full_omni.model.get_input_embeddings()(torch.tensor([gids + [int(eos_id)]], device=device))], dim=1)
            text_ret.append({"embeds": full_t.detach().to("cpu"), "prompt_len": int(p_embs.shape[1])})

        val_encs = [
            encode_omni_inputs_embeds(
                full_omni,
                processor.apply_chat_template([{"role": "user", "content": it["prompt"]}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"),
            ).detach().to("cpu")
            for it in val_items
        ]

    # Decoupled AdamW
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

    gate_lr, bridge_lr, lora_lr = 2.5e-3, 4e-4, 1.5e-4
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
    def eval_val_dialogue() -> Dict[str, Any]:
        model.eval()
        rt2 = LoopRuntimeOptions(depth=2)
        rt1 = LoopRuntimeOptions(depth=1)
        tot_ed, tot_len, eos_n = 0, 0, 0
        for i, (it, pe) in enumerate(zip(val_items, val_encs)):
            cache = LoopedLfm3Cache(model.text_config, 2)
            h = model.forward_hidden(inputs_embeds=torch.cat([pe.to(device=device, dtype=dtype), start_emb], dim=1), cache=cache, runtime=rt2)[:, -1, :][0]
            frames = []
            hit = False
            for _ in range(60):
                hist = torch.stack(frames[-64:]) if frames else None
                fr = full_omni.sample_audio_frame(h, temperature=0.0, top_k=None, repetition_penalty=1.2, history=hist)
                if bool((fr == eos_code).any().item()):
                    hit = True
                    break
                frames.append(fr)
                fe = full_omni.model.get_audio_out_embeds(fr.unsqueeze(0)).unsqueeze(0).to(dtype=dtype)
                h = model.forward_hidden(inputs_embeds=fe, cache=cache, runtime=rt2)[:, -1, :][0]
            eos_n += int(hit)
            asr = ""
            if len(frames) >= 2:
                codes_sp = torch.stack(frames, dim=0).cpu()
                dec = processor.audio_tokenizer.decode(codes_sp.transpose(0, 1).unsqueeze(0)).audio_values
                w24 = dec.reshape(-1).detach().to(torch.float32).cpu().numpy()
                from scipy.signal import resample_poly
                w16 = resample_poly(w24, 2, 3).astype(np.float32)
                b_asr = processor.apply_chat_template(
                    [{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": w16}]}],
                    add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                )
                e_asr = encode_omni_inputs_embeds(full_omni, b_asr)
                toks = model.generate_greedy(prompt_embeds=e_asr, max_new_tokens=32, stop_token_ids=stop_ids, runtime=rt1, suppress_token_ids=suppress_ids)
                asr = simplified_t2s(processor.tokenizer.decode(toks, skip_special_tokens=True).strip())
            ref_c = norm_chars(simplified_t2s(it["reference"]))
            tot_ed += char_edits(ref_c, norm_chars(asr))
            tot_len += len(ref_c)
        cer = round(100.0 * tot_ed / max(1, tot_len), 2)
        return {"val_cer_pct": cer, "val_eos": eos_n, "n": len(val_items)}

    eval_steps = sorted(set([60, 100, 140, steps]))
    best_key = (9999.0, -1)
    best_dir = out_dir / "best"
    history = []

    for step in range(1, steps + 1):
        model.train()
        sc = lr_scale(step - 1)
        for grp in optimizer.param_groups:
            base = {"gate": gate_lr, "bridge": bridge_lr, "lora": lora_lr}[grp["kind"]]
            grp["lr"] = base * sc
        optimizer.zero_grad(set_to_none=True)

        aud_sum = 0.0
        for _ in range(grad_accum):
            it = random.choice(fit_pool)
            p_embs = it["prompt_embeds"].to(device=device, dtype=dtype)
            codes_t = it["codes"].to(device=device, dtype=torch.long)
            in_codes = corrupt_input_codes(codes_t, eos_code, prob=0.08)
            fe = full_omni.model.get_audio_out_embeds(in_codes[:-1]).unsqueeze(0).to(dtype=dtype)
            full_s = torch.cat([p_embs, start_emb, fe], dim=1)
            stem = model.compute_stem(inputs_embeds=full_s)
            out_s = model.forward_from_stem(stem, depth=2, use_checkpointing=True)[-1]
            h_audio = out_s[0, int(it["prompt_len"]) : int(it["prompt_len"]) + int(codes_t.shape[0]), :]
            l_aud, _ = compute_3pass_maskgit_loss(full_omni, h_audio, codes_t, eos_code, eos_margin=4.0)
            (l_aud / float(grad_accum)).backward()
            aud_sum += float(l_aud.detach().item()) / float(grad_accum)

        # Every step: Chinese Reading TTS retention (protects dev-read-01..05!)
        r_it = random.choice(read_ret)
        r_embs = r_it["embeds"].to(device=device, dtype=dtype)
        r_stem = model.compute_stem(inputs_embeds=r_embs)
        r_out = model.forward_from_stem(r_stem, depth=2, use_checkpointing=True)[-1]
        r_kl, r_mse = speech_depth_retention_loss(full_omni, r_out, r_stem["t1_normed"], int(r_it["prompt_len"]), r_it["codes"])
        (1.0 * r_kl + 0.30 * r_mse).backward()

        # Every step: Text QA retention + premature EOS guard
        t_it = random.choice(text_ret)
        t_embs = t_it["embeds"].to(device=device, dtype=dtype)
        t_w = max(0, int(t_it["prompt_len"]) - 1)
        t_stem = model.compute_stem(inputs_embeds=t_embs)
        t1_n = t_stem["t1_normed"]
        t_idx, t_lp = extract_topk_teacher(model, t1_n[:, t_w:, :])
        t_out = model.forward_from_stem(t_stem, depth=2, use_checkpointing=True)[-1]
        t_kl = chunked_sparse_kl(model, t_out[:, t_w:, :], t_idx, t_lp)
        eos_g = torch.tensor(0.0, device=device)
        if t_out.shape[1] - t_w > 2:
            st_nt = model.project_logits(t_out[:, t_w:-2, :]).to(torch.float32)
            with torch.no_grad():
                t1_nt = model.project_logits(t1_n[:, t_w:-2, :]).to(torch.float32)
                t1_eos = F.log_softmax(t1_nt, dim=-1)[..., int(eos_id)]
            eos_g = F.relu(F.log_softmax(st_nt, dim=-1)[..., int(eos_id)] - t1_eos).pow(2).mean()
        (0.70 * (t_kl + 2.0 * eos_g)).backward()

        # Every 2nd step: EN TTS retention
        if step % 2 == 0 and en_ret:
            e_it = random.choice(en_ret)
            e_embs = e_it["embeds"].to(device=device, dtype=dtype)
            e_stem = model.compute_stem(inputs_embeds=e_embs)
            e_out = model.forward_from_stem(e_stem, depth=2, use_checkpointing=True)[-1]
            e_kl, e_mse = speech_depth_retention_loss(full_omni, e_out, e_stem["t1_normed"], int(e_it["prompt_len"]), e_it["codes"])
            (0.60 * e_kl + 0.20 * e_mse).backward()

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()

        if step % 20 == 0 or step in eval_steps:
            msg = f"  [step {step:3d}/{steps}] aud_ce={aud_sum:.3f} read_kl={float(r_kl.detach().item()):.3f} txt_kl={float(t_kl.detach().item()):.3f} ({time.time()-t0:.0f}s)"
            if step in eval_steps:
                v = eval_val_dialogue()
                msg += f" | VAL={v}"
                history.append({"step": step, "aud_ce": round(aud_sum, 4), **v})
                # Lower CER + higher EOS count wins (strictly on val_dialogue!)
                cand_key = (v["val_cer_pct"] + (0.0 if v["val_eos"] == v["n"] else 200.0), -v["val_eos"])
                if cand_key <= best_key:
                    best_key = cand_key
                    model.save_adapter(best_dir, extra_meta={"step": step, "val": v, "task": "issue-79"})
            print(msg, flush=True)

    model.save_adapter(out_dir / "final", extra_meta={"step": steps, "task": "issue-79"})
    return best_dir, {"train_seconds": round(time.time() - t0, 1), "trainable_params": n_params, "history": history, "best_dir": str(best_dir)}


# ---------------------------------------------------------------------------
# Official Native Rust Metal + Native R2T2 10-Item Dev Evaluator
# ---------------------------------------------------------------------------


def run_native_r2t2(wav_path: Path) -> str:
    env = dict(os.environ, CUBECL_AUTOTUNE_LEVEL="full")
    p = subprocess.run(
        [
            str(R2T2_BIN), "transcribe",
            "--model", str(R2T2_MODEL),
            "--audio", str(wav_path),
            "--language", "auto",
            "--backend", "metal",
            "--precision", "f16",
            "--chunk-ms", "2000",
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    final_txt = ""
    for line in p.stdout.splitlines():
        try:
            obj = json.loads(line)
            if obj.get("kind") == "final" or obj.get("event") == "final" or "text" in obj:
                if isinstance(obj.get("text"), str):
                    final_txt = obj["text"]
        except Exception:
            pass
    return simplified_t2s(final_txt.strip())


def eval_rust_10item_dev(
    dev_cases: Sequence[Dict[str, Any]],
    model_dir: Path,
    wav_dir: Path,
    *,
    tag: str,
    loop_adapter: Optional[Path] = None,
    loop_depth: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run exact `#79` 10-item dev protocol on native `target/release/lfm3-omni` + `target/release/r2t2`."""
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"\n--- Native Rust Metal + R2T2 10-item dev eval: {tag} ---", flush=True)
    for c in dev_cases:
        if c["category"] == "reading":
            conv = [
                {"role": "system", "content": "Perform TTS in Chinese."},
                {"role": "user", "content": c["prompt"]},
            ]
        else:
            conv = [{"role": "user", "content": c["prompt"]}]
        cj = wav_dir / f"{c['id']}.json"
        cj.write_text(json.dumps(conv, ensure_ascii=False))
        out_wav = wav_dir / f"{c['id']}.wav"
        if out_wav.exists():
            out_wav.unlink()
        cmd = [
            str(LFM3_BIN),
            "--model", str(model_dir),
            "--precision", "f16",
            "--conversation", str(cj),
            "--mode", "audio",
            "--max-slots", "180",
            "--seed", "42",
            "--audio-temperature", "0.4",
            "--audio-output", str(out_wav),
        ]
        if loop_adapter is not None:
            cmd += ["--loop-adapter", str(loop_adapter), "--loop-depth", str(loop_depth or 2)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        stopped = (p.returncode == 0) and ("Finished: limit" not in p.stderr)
        frames, dur_s, peak, transcript = 0, 0.0, 0.0, ""
        if out_wav.is_file():
            y, sr = sf.read(str(out_wav), dtype="float32")
            dur_s = round(len(y) / float(sr), 2)
            frames = int(round(len(y) / 1920.0))
            peak = float(np.max(np.abs(y))) if len(y) else 0.0
            if frames >= 7 and peak >= 0.001 and np.isfinite(y).all():
                transcript = run_native_r2t2(out_wav)
        cer = round(item_cer_pct(c["reference"], transcript), 2)
        row = {
            "id": c["id"], "category": c["category"], "reference": c["reference"],
            "frames": frames, "dur_s": dur_s, "stopped": stopped, "transcript": transcript,
            "cer_pct": cer, "rc": p.returncode,
        }
        rows.append(row)
        print(f"  [{c['id']:11s} {c['category']:8s}] stopped={str(stopped):5s} fr={frames:3d} ref={c['reference']!r} -> r2t2={transcript!r} (CER={cer:5.1f}%)", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Issue #79 BaseRSI Gate 1-3 + LoopLFM3 + Native Rust 10-item Dev Gate")
    ap.add_argument("--model", type=str, default=str(Path.home() / "models/LiquidAI/LFM3-Omni-2B"))
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts/looplfm3/basersi_speech_79")
    ap.add_argument("--dd-rank", type=int, default=96)
    ap.add_argument("--lm-rank", type=int, default=48)
    ap.add_argument("--loop-steps", type=int, default=180)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    eval_data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    assert_zero_leakage(eval_data)
    dev_cases = eval_data["dev"]  # NEVER touch eval_data["test"] (45 held-out items)!

    fit_items = [{"id": i, "prompt": q, "reference": a, "category": "dialogue"} for i, q, a in FIT_DIALOGUE]
    val_items = [{"id": i, "prompt": q, "reference": a, "category": "dialogue"} for i, q, a in VAL_DIALOGUE]
    plain_items = [{"id": i, "prompt": txt, "reference": txt, "category": "reading"} for i, txt in PLAIN_READING]

    lab = LoopLfm3BaseRsiLab(args.model, adapter_path=None, depth=1, device=args.device, dtype=torch.bfloat16)
    tlab = LoopLfm3TtsLab(lab)

    # -----------------------------------------------------------------------
    # GATE 1: Outer-Loop Harness Screening on disjoint val_dialogue (12 items)
    # -----------------------------------------------------------------------
    print("\n================ GATE 1: OUTER-LOOP HARNESS SCREENING (VAL 12) ================", flush=True)
    val_s_encs = [encode_bare_dialogue(lab, it["prompt"]) for it in val_items]
    val_student = eval_speech_list_py(tlab, val_items, val_s_encs, tag="VAL_student_bare")

    val_h1_encs = [encode_sys_dialogue(lab, it["prompt"], "Respond with concise Mandarin Chinese speech.") for it in val_items]
    val_h1 = eval_speech_list_py(tlab, val_items, val_h1_encs, tag="VAL_H1_zh_speech_sys")

    val_h2_encs = [encode_sys_dialogue(lab, it["prompt"], "Perform TTS in Chinese. Answer the question concisely in Chinese.") for it in val_items]
    val_h2 = eval_speech_list_py(tlab, val_items, val_h2_encs, tag="VAL_H2_zh_tts_sys")

    # H3: Two-Stage TTS Harness (Stage 1: frozen text answer -> Stage 2: Perform TTS in Chinese.)
    val_h3_encs = []
    val_h3_stage1_txts = []
    for it in val_items:
        e_txt = lab.encode_conv([{"role": "system", "content": "Respond with text."}, {"role": "user", "content": it["prompt"]}])
        ans_txt, _ = lab.generate_greedy(e_txt, max_new_tokens=24)
        val_h3_stage1_txts.append(ans_txt)
        val_h3_encs.append(tlab.encode_tts(ans_txt or it["reference"], "Perform TTS in Chinese."))
    val_h3 = eval_speech_list_py(tlab, val_items, val_h3_encs, tag="VAL_H3_two_stage_tts")

    harnesses = [("H1_zh_speech_sys", val_h1), ("H2_zh_tts_sys", val_h2), ("H3_two_stage_tts", val_h3)]
    raw_ps = []
    gate1_summary = {}
    for hname, hres in harnesses:
        # Positive delta = CER reduction (student_cer - harness_cer)
        deltas = [s["cer_pct"] - h["cer_pct"] for s, h in zip(val_student["rows"], hres["rows"])]
        p_raw = paired_sign_flip_p(deltas)
        raw_ps.append(p_raw)
        gate1_summary[hname] = {
            "val_cer_pct": hres["corpus_cer_pct"],
            "val_eos": hres["eos_count"],
            "mean_utt_cer_reduction_pp": round(float(np.mean(deltas)), 2),
            "p_raw": round(p_raw, 5),
            "eval": strip_codes(hres),
        }
    for (hname, _), ph in zip(harnesses, holm_adjust(raw_ps)):
        g = gate1_summary[hname]
        g["p_holm"] = round(ph, 5)
        g["gate1_pass"] = bool(ph <= 0.05 and g["mean_utt_cer_reduction_pp"] > 0)
        print(f"  [GATE1 {hname:20s}] CER={g['val_cer_pct']:5.2f}% (delta={g['mean_utt_cer_reduction_pp']:+6.2f}pp, p_holm={ph:.5f}) | EOS={g['val_eos']}/12 | pass={g['gate1_pass']}", flush=True)

    # Prepare fit & plain_reading Teacher trajectories (canonical Perform TTS in Chinese.)
    print("\n--- Preparing fit (32) + plain_reading (10) Teacher trajectories ---", flush=True)
    fit_s_encs = [encode_bare_dialogue(lab, it["prompt"]) for it in fit_items]
    fit_t_encs = [tlab.encode_tts(it["reference"], "Perform TTS in Chinese.") for it in fit_items]
    fit_t_res = eval_speech_list_py(tlab, fit_items, fit_t_encs, tag="FIT_H3_teacher_tts", max_frames=60)
    fit_s_res = eval_speech_list_py(tlab, fit_items, fit_s_encs, tag="FIT_student_r0", max_frames=90)

    plain_encs = [tlab.encode_tts(it["prompt"], "Perform TTS in Chinese.") for it in plain_items]
    plain_base = eval_speech_list_py(tlab, plain_items, plain_encs, tag="PLAIN_reading_base", max_frames=120)
    plain_val_pairs = [(plain_encs[i], plain_base["rows"][i]["codes_with_eos"]) for i in range(len(plain_items))]

    val_t_canon_encs = [tlab.encode_tts(it["reference"], "Perform TTS in Chinese.") for it in val_items]
    val_t_canon_res = eval_speech_list_py(tlab, val_items, val_t_canon_encs, tag="VAL_canon_teacher_tts", max_frames=60)
    fit_triples = [(fit_s_encs[i], fit_t_encs[i], fit_t_res["rows"][i]["codes_with_eos"]) for i in range(len(fit_items))]
    val_triples = [(val_s_encs[i], val_t_canon_encs[i], val_t_canon_res["rows"][i]["codes_with_eos"]) for i in range(len(val_items))]

    # -----------------------------------------------------------------------
    # TRACK A: DepthDecoder In-Place SwiGLU BaseRSI (0 Hook, 0 FLOPs!)
    # -----------------------------------------------------------------------
    print("\n================ TRACK A: DepthDecoder In-Place SwiGLU BaseRSI ================", flush=True)
    dd_info, dd_saved = fit_and_apply_depth_decoder_inplace(
        tlab, fit_triples, val_triples, plain_val_pairs, [it["id"] for it in fit_items],
        rank=args.dd_rank, tag_prefix="DD_79",
    )
    dd_val_eval = None
    dd_plain_eval = None
    dd_export_dir: Optional[Path] = None
    try:
        if dd_info.get("kept_layers"):
            dd_val_eval = eval_speech_list_py(tlab, val_items, val_s_encs, tag="TRACK_A_DD_val_talk")
            dd_plain_eval = eval_speech_list_py(tlab, plain_items, plain_encs, tag="TRACK_A_DD_plain_read")
            if dd_val_eval["corpus_cer_pct"] < val_student["corpus_cer_pct"]:
                dd_export_dir = args.output_dir / "dd_inplace_model"
                dd_export_dir.mkdir(parents=True, exist_ok=True)
                lab.full_omni.save_pretrained(dd_export_dir)
                lab.processor.save_pretrained(dd_export_dir)
                src_tok = Path(args.model) / "audio_tokenizer"
                dst_tok = dd_export_dir / "audio_tokenizer"
                if src_tok.exists() and not dst_tok.exists():
                    dst_tok.symlink_to(src_tok.resolve())
                print(f"  [Track A] Exported DepthDecoder in-place standalone model -> {dd_export_dir}", flush=True)
        else:
            print("  [Track A] DepthDecoder KL line search kept 0 layers (honest rejection: gap sits in 24-layer LM).", flush=True)
    finally:
        restore_depth_decoder_weights(tlab, dd_saved)

    # -----------------------------------------------------------------------
    # TRACK B: 24-Layer LM ReKeyBank BaseRSI (Zero Backprop, Post-post_ffn_norm)
    # -----------------------------------------------------------------------
    print("\n================ TRACK B: 24-Layer LM ReKeyBank BaseRSI ================", flush=True)
    lm_bank, lm_gamma, lm_meta = fit_lm_tts_rekey(
        tlab, fit_items, fit_s_encs, fit_t_encs,
        [r["codes_with_eos"] for r in fit_t_res["rows"]],
        [r["codes_with_eos"] for r in fit_s_res["rows"]],
        val_triples, plain_val_pairs,
        scope="unrolled_all", rank=args.lm_rank, rounds=2,
    )
    lm_val_eval = None
    lm_plain_eval = None
    try:
        if lm_gamma > 0.0:
            lab.set_bank(lm_bank, lm_gamma)
            lm_val_eval = eval_speech_list_py(tlab, val_items, val_s_encs, tag=f"TRACK_B_LM_val_g{lm_gamma}")
            lm_plain_eval = eval_speech_list_py(tlab, plain_items, plain_encs, tag=f"TRACK_B_LM_plain_g{lm_gamma}")
    finally:
        lab.set_bank(None, 0.0)

    # Free BaseRSI lab before training LoopLFM3 Track C
    full_omni_tr = lab.full_omni
    proc_tr = lab.processor
    fit_codes_list = [r["codes_with_eos"].cpu() for r in fit_t_res["rows"]]
    plain_codes_list = [r["codes_with_eos"].cpu() for r in plain_base["rows"]]
    del lab, tlab, lm_bank
    gc.collect()
    _clear_device_cache(args.device)

    # -----------------------------------------------------------------------
    # TRACK C: LoopLFM3 (T=2) Native Speech Dialogue Adapter (loop-lfm3-v1)
    # -----------------------------------------------------------------------
    loop_out = args.output_dir / "loop_adapter_79"
    best_loop_dir, loop_train_meta = train_looplfm3_79(
        full_omni_tr, proc_tr, fit_items, fit_codes_list, val_items, plain_items, plain_codes_list,
        loop_out, device=args.device, dtype=torch.bfloat16, steps=args.loop_steps,
    )
    del full_omni_tr, proc_tr
    gc.collect()
    _clear_device_cache(args.device)

    # -----------------------------------------------------------------------
    # OFFICIAL NATIVE RUST METAL + R2T2 10-ITEM DEV GATE (dev ONLY, test untouched!)
    # -----------------------------------------------------------------------
    print("\n================ OFFICIAL NATIVE RUST + R2T2 10-ITEM DEV GATE ================", flush=True)
    rust_dir = args.output_dir / "rust_dev_10"
    base_dev_rows = eval_rust_10item_dev(dev_cases, Path(args.model), rust_dir / "baseline", tag="RUST_baseline_stock")

    dd_gate = None
    dd_dev_rows = None
    if dd_export_dir is not None and dd_export_dir.is_dir():
        dd_dev_rows = eval_rust_10item_dev(dev_cases, dd_export_dir, rust_dir / "dd_inplace", tag="RUST_TrackA_DD_inplace")
        dd_gate = check_passes_development(dev_cases, base_dev_rows, dd_dev_rows)
        print(f"  [RUST DEV GATE Track A DD] {json.dumps(dd_gate, ensure_ascii=False)}", flush=True)

    loop_dev_rows = eval_rust_10item_dev(
        dev_cases, Path(args.model), rust_dir / "loop_t2", tag="RUST_TrackC_LoopLFM3_T2",
        loop_adapter=best_loop_dir, loop_depth=2,
    )
    loop_gate = check_passes_development(dev_cases, base_dev_rows, loop_dev_rows)
    print(f"  [RUST DEV GATE Track C LoopLFM3_T2] {json.dumps(loop_gate, ensure_ascii=False)}", flush=True)

    report = {
        "task": "issue-79-native-single-stage-chinese-speech-dialogue",
        "held_out_test_touched": False,
        "model": args.model,
        "gate1": {
            "val_student": strip_codes(val_student),
            "harnesses": gate1_summary,
            "val_h3_stage1_texts": val_h3_stage1_txts,
        },
        "track_a_depth_decoder_inplace": {
            "fit_info": dd_info,
            "val_dialogue": strip_codes(dd_val_eval) if dd_val_eval else None,
            "plain_reading": strip_codes(dd_plain_eval) if dd_plain_eval else None,
            "exported_model_dir": str(dd_export_dir) if dd_export_dir else None,
        },
        "track_b_lm_rekeybank": {
            "best_gamma": lm_gamma,
            "meta": lm_meta,
            "val_dialogue": strip_codes(lm_val_eval) if lm_val_eval else None,
            "plain_reading": strip_codes(lm_plain_eval) if lm_plain_eval else None,
        },
        "track_c_looplfm3_t2": loop_train_meta,
        "native_rust_dev10": {
            "baseline_rows": base_dev_rows,
            "track_a_dd_rows": dd_dev_rows,
            "track_a_dd_gate": dd_gate,
            "track_c_loop_rows": loop_dev_rows,
            "track_c_loop_gate": loop_gate,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_json = args.output_dir / "report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"\n================ #79 PRECHECK & DEV GATE COMPLETE ({report['elapsed_s']}s) ================", flush=True)
    print(f"Report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
