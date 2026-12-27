"""Build leakage-free `v4` On-Policy + `>802`-token Long-Context 4-Modality Corpus for U-MoLT.

Fixes the four data flaws audited in `v2/v3`:
  1. Drops broken trilingual TTS (`ja` TTS removed; zero self-ASR round-trip speech trajectories).
  2. Eliminates off-policy external-model prose (`*_gemma4_distill`, raw GPT `MetaMathQA`, `[rec]*3`
     duplicates): keeps only verified On-Policy `LFM3-Omni` trajectories (`T1_stock` greedy-right
     in `ret_*`, `T1_stock / U_R1` Best-of-K answer-verified rollouts in `sup_*`) plus concise
     format-matched step-by-step traces on procedural state/retrieval tasks.
  3. Adds `>802`-token Long-Context Multi-Hop & Multimodal Grounding (`P = 1,100..2,000` tokens,
     strictly exceeding the 802-token Decoder local receptive field so 100% of early evidence must
     flow through `Encoder MoLA (L2/6/10) -> cut-plane z -> Decoder Cross-Global (L14/18/22)`):
       - `L1_backward_hop` : 22-section dossier with backward 2/3-hop key-value chains (EN & ZH)
       - `L2_long_ledger`  : initial state at pos ~80 + scattered updates across 1,300+ tokens (EN & ZH)
       - `L3_mm_long_ctx`  : Turn-1 PIL bar-chart image at pos 0..280 + 950+ tokens of appendix logs
                             + late adjustment query combining early visual reading & late text (EN & ZH)
  4. Adds genuine 4th input modality `video_av` (6-frame 2fps video + 16 kHz spoken audio instruction
     requiring joint visual-frame + audio-operation fusion, EN & ZH) across strictly disjoint
     `train` (`seed=10_000`), `val` (`seed=1_000_000`), and `tier_a_test` (`seed=2_000_000`) splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch

from eval_official_benchmarks import audio_to_16k_mono
from gate2_gsm8k import extract_gsm8k_pred, split_gsm8k_cot
from loop_lfm3 import encode_omni_inputs_embeds, load_lfm3_omni_full
from omni_suite import _find_font, gen_text_graph, gen_text_register, gen_text_trace
from train_omni_loop import _eos_ids_from_omni, _suppress_ids_from_omni
from train_omni_loop_v2 import encode_conv_embeds
from u_lfm3 import ULfm3Model, UMoltConfig, UMoltRuntimeOptions


SPLIT_SEEDS = {
    "train": 10_000,
    "val": 1_000_000,
    "test": 2_000_000,
}

# Strictly disjoint identifier banks per split so zero entity/key overlaps across train/val/test
GATEWAY_PREFIX = {"train": "GW-TR", "val": "GW-VL", "test": "GW-TS"}
VAULT_PREFIX = {"train": "VLT-A", "val": "VLT-B", "test": "VLT-C"}
NODE_WORDS = {
    "train": ["Amber", "Birch", "Cedar", "Cobalt", "Coral", "Drift", "Ember", "Flint", "Frost", "Granite", "Hazel", "Ivory"],
    "val": ["Jade", "Kelp", "Linen", "Maple", "Mica", "Onyx", "Opal", "Pearl", "Quartz", "Ridge", "Sable", "Slate"],
    "test": ["Spruce", "Summit", "Tide", "Topaz", "Umber", "Vale", "Velvet", "Willow", "Zephyr", "Zenith", "Aurora", "Basalt"],
}
CHART_GROUPS = {
    "train": {
        "en": [("North", "South", "East", "West"), ("CoreA", "CoreB", "CoreC", "CoreD"), ("Q1", "Q2", "Q3", "Q4")],
        "zh": [("华北", "华南", "华东", "西部"), ("甲组", "乙组", "丙组", "丁组"), ("一季度", "二季度", "三季度", "四季度")],
    },
    "val": {
        "en": [("Node1", "Node2", "Node3", "Node4"), ("Spring", "Summer", "Autumn", "Winter")],
        "zh": [("节点一", "节点二", "节点三", "节点四"), ("春季", "夏季", "秋季", "冬季")],
    },
    "test": {
        "en": [("Alpha", "Beta", "Gamma", "Delta"), ("LineA", "LineB", "LineC", "LineD")],
        "zh": [("子网A", "子网B", "子网C", "子网D"), ("产线一", "产线二", "产线三", "产线四")],
    },
}

FILLER_TOPICS_EN = [
    "telemetry packet interval remained stable across standby optical uplinks during routine calibration",
    "thermal dissipation across rack manifold stayed within nominal fan curve tolerances under load",
    "periodic snapshot compaction finished cleanly on secondary archive shards with zero checksum retries",
    "ingress scheduler balanced worker queues across regional edge caches without tail latency spikes",
    "battery float voltage and inverter phase angle passed automated hourly health inspection",
    "background index scrub verified block headers and released unreferenced staging buffers",
]
FILLER_TOPICS_ZH = [
    "备用光链路在例行校准期间的遥测发包间隔保持平稳，未出现丢包重传",
    "机柜散热歧管在高负载下的温升曲线处于风扇额定控制区间之内",
    "二级归档分片完成周期性快照压缩，块校验零重试并通过巡检",
    "入口调度器在区域边缘缓存间均衡工作队列，尾延迟未见抖动尖峰",
    "浮充电压与逆变器相位角通过每小时自动健康检查，运行指标正常",
    "后台索引扫描完成块头核对，并按计划释放未引用的暂存缓冲区",
]


def _embed_fingerprint(t: torch.Tensor) -> str:
    arr = t.detach().float().cpu()
    head = arr[0, : min(8, arr.shape[1]), :16].numpy().tobytes()
    tail = arr[0, -min(8, arr.shape[1]) :, :16].numpy().tobytes()
    return hashlib.sha1(f"{tuple(arr.shape)}".encode() + head + tail).hexdigest()


def _synth_spoken_16k(text: str, lang: str) -> np.ndarray:
    """Synthesize clean offline 16 kHz mono speech via macOS `say` + `ffmpeg` (fallback: tone)."""
    voice = "Tingting" if lang == "zh" else "Samantha"
    with tempfile.TemporaryDirectory() as tdir:
        aiff_p = os.path.join(tdir, "utt.aiff")
        try:
            subprocess.run(["say", "-v", voice, "-r", "175", "-o", aiff_p, text], check=True)
            return audio_to_16k_mono(aiff_p, max_sec=20.0)
        except Exception:
            t = np.linspace(0.0, 2.0, 32000, dtype=np.float32)
            return (0.05 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _render_bar_chart(labels: Sequence[str], values: Sequence[int]) -> Image.Image:
    img = Image.new("RGB", (520, 360), (250, 251, 253))
    draw = ImageDraw.Draw(img)
    font_title = _find_font(20)
    font_lbl = _find_font(18)
    colors = [(52, 110, 185), (218, 118, 53), (62, 152, 98), (146, 88, 178)]
    draw.line([(55, 300), (485, 300)], fill=(40, 44, 52), width=2)
    draw.line([(55, 40), (55, 300)], fill=(40, 44, 52), width=2)
    max_v = max(10, max(values))
    for i, (lbl, val) in enumerate(zip(labels, values)):
        x0 = 85 + i * 98
        x1 = x0 + 58
        bar_h = int(round(220.0 * float(val) / float(max_v)))
        y0 = 300 - bar_h
        draw.rectangle([x0, y0, x1, 300], fill=colors[i % len(colors)], outline=(30, 30, 35), width=2)
        draw.text((x0 + 10, y0 - 26), str(val), fill=(20, 22, 28), font=font_title)
        draw.text((x0 + 4, 310), str(lbl), fill=(25, 28, 34), font=font_lbl)
    return img


def _render_video_cards(nums: Tuple[int, int, int], lang: str) -> np.ndarray:
    """Render 6 RGB frames `[6, 256, 320, 3]` (2 frames per card across 3 seconds @ 2fps)."""
    font_big = _find_font(56)
    font_sm = _find_font(22)
    palettes = [((232, 241, 252), (35, 88, 168)), ((253, 241, 230), (186, 88, 28)), ((233, 247, 238), (38, 132, 74))]
    frames: List[np.ndarray] = []
    for step_idx, val in enumerate(nums):
        bg, fg = palettes[step_idx]
        im = Image.new("RGB", (320, 256), bg)
        dr = ImageDraw.Draw(im)
        hdr = f"第 {step_idx + 1} 帧卡" if lang == "zh" else f"Card {step_idx + 1}"
        dr.rectangle([28, 24, 292, 232], outline=fg, width=4)
        dr.text((95, 42), hdr, fill=fg, font=font_sm)
        dr.text((118, 108), str(val), fill=(18, 20, 25), font=font_big)
        arr = np.asarray(im, dtype=np.uint8)
        frames.extend([arr, arr])
    return np.stack(frames, axis=0)


def _make_filler_section(rng: random.Random, sec_idx: int, split: str, lang: str) -> str:
    g_fake = f"{GATEWAY_PREFIX[split]}-{rng.choice(NODE_WORDS[split])}-{rng.randint(10, 99)}"
    v_fake = f"{VAULT_PREFIX[split]}{rng.randint(100, 999)}"
    code_fake = rng.randint(1000, 9999)
    mb_fake = rng.randint(120, 960)
    t1 = rng.choice(FILLER_TOPICS_ZH if lang == "zh" else FILLER_TOPICS_EN)
    t2 = rng.choice(FILLER_TOPICS_ZH if lang == "zh" else FILLER_TOPICS_EN)
    if lang == "zh":
        return (
            f"[第 {sec_idx:02d} 节] 巡检摘要：{t1}；{t2}。"
            f" 备案映射：网关 {g_fake} 指向存储库 {v_fake}，存储库 {v_fake} 校验码为 {code_fake}，缓存余量 {mb_fake} MB。"
        )
    return (
        f"[Section {sec_idx:02d}] Operations log: {t1}; {t2}."
        f" Registry note: Gateway {g_fake} routes to Vault {v_fake}, Vault {v_fake} verification code is {code_fake}, buffer {mb_fake} MB."
    )


def gen_l1_backward_hop(rng: random.Random, split: str, lang: str, n_sections: int = 24) -> Tuple[List[Dict[str, Any]], str, str]:
    """Generate >1,100-token backward 2-hop dossier where early evidence sits outside 802-tok tail."""
    words = rng.sample(NODE_WORDS[split], 4)
    g_tgt = f"{GATEWAY_PREFIX[split]}-{words[0]}-{rng.randint(11, 89)}"
    v_tgt = f"{VAULT_PREFIX[split]}{rng.randint(101, 899)}"
    ans_code = rng.randint(1200, 9899)

    sec_vault = rng.randint(2, 4)  # Early prefix (~100..240 tok), >1,000 tok before question!
    sec_route = rng.randint(10, 13)  # Mid dossier (~550..780 tok)
    sec_active = rng.randint(20, n_sections - 1)  # Late dossier (~1,150..1,400 tok)

    sections: List[str] = []
    for s_i in range(1, n_sections + 1):
        base_t1 = rng.choice(FILLER_TOPICS_ZH if lang == "zh" else FILLER_TOPICS_EN)
        base_t2 = rng.choice(FILLER_TOPICS_ZH if lang == "zh" else FILLER_TOPICS_EN)
        if s_i == sec_vault:
            if lang == "zh":
                sections.append(f"[第 {s_i:02d} 节] 核心档案：{base_t1}；{base_t2}。存储库 {v_tgt} 的校验码为 {ans_code}。")
            else:
                sections.append(
                    f"[Section {s_i:02d}] Core registry: {base_t1}; {base_t2}. Vault {v_tgt} verification code is {ans_code}."
                )
        elif s_i == sec_route:
            if lang == "zh":
                sections.append(f"[第 {s_i:02d} 节] 路由拓扑：{base_t1}；{base_t2}。网关 {g_tgt} 路由至存储库 {v_tgt}。")
            else:
                sections.append(
                    f"[Section {s_i:02d}] Routing table: {base_t1}; {base_t2}. Gateway {g_tgt} routes to Vault {v_tgt}."
                )
        elif s_i == sec_active:
            if lang == "zh":
                sections.append(f"[第 {s_i:02d} 节] 调度通知：{base_t1}；{base_t2}。当前激活的主调度网关为 {g_tgt}。")
            else:
                sections.append(
                    f"[Section {s_i:02d}] Dispatch notice: {base_t1}; {base_t2}. The currently active primary dispatch gateway is {g_tgt}."
                )
        else:
            sections.append(_make_filler_section(rng, s_i, split, lang))

    doc = "\n".join(sections)
    if lang == "zh":
        q = (
            f"请阅读以下多节运行档案：\n\n{doc}\n\n"
            "问题：当前激活的主调度网关所对应存储库的校验码是多少？请分步写出网关、存储库与校验码，并以 `#### <数字>` 结尾。"
        )
        ans = (
            f"1. 当前激活的主调度网关是 {g_tgt}。\n"
            f"2. 网关 {g_tgt} 路由至存储库 {v_tgt}。\n"
            f"3. 存储库 {v_tgt} 的校验码是 {ans_code}。\n"
            f"#### {ans_code}"
        )
    else:
        q = (
            f"Read the multi-section operations dossier below:\n\n{doc}\n\n"
            "Question: What is the verification code of the vault routed from the currently active primary dispatch gateway? "
            "Solve step by step (gateway -> vault -> code) and end with `#### <number>`."
        )
        ans = (
            f"1. Active primary dispatch gateway: {g_tgt}.\n"
            f"2. {g_tgt} routes to Vault {v_tgt}.\n"
            f"3. Vault {v_tgt} verification code: {ans_code}.\n"
            f"#### {ans_code}"
        )
    conv = [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}]
    return conv, ans, str(ans_code)


def gen_l2_long_ledger(rng: random.Random, split: str, lang: str, n_sections: int = 23) -> Tuple[List[Dict[str, Any]], str, str]:
    """Generate >1,100-token state-tracking ledger with initial value at Section 02 (outside 802-tok tail)."""
    acct = f"{'账户' if lang == 'zh' else 'Ledger-'}{rng.choice(NODE_WORDS[split])}"
    v0 = rng.randint(25, 95)
    d1 = rng.randint(11, 39)
    d2 = rng.randint(8, 29)
    d3 = rng.randint(12, 45)
    v1 = v0 + d1
    v2 = v1 - d2
    v3 = v2 + d3

    s_init = 2
    s_u1, s_u2, s_u3 = 7, 13, 19
    sections: List[str] = []
    for s_i in range(1, n_sections + 1):
        t1 = rng.choice(FILLER_TOPICS_ZH if lang == "zh" else FILLER_TOPICS_EN)
        t2 = rng.choice(FILLER_TOPICS_ZH if lang == "zh" else FILLER_TOPICS_EN)
        if s_i == s_init:
            if lang == "zh":
                sections.append(f"[第 {s_i:02d} 节] 初始台账：{t1}。{acct} 的初始配额为 {v0}。")
            else:
                sections.append(f"[Section {s_i:02d}] Opening balance: {t1}. Initial quota of {acct} is {v0}.")
        elif s_i == s_u1:
            if lang == "zh":
                sections.append(f"[第 {s_i:02d} 节] 变更记录一：{t2}。{acct} 配额增加 {d1}。")
            else:
                sections.append(f"[Section {s_i:02d}] Ledger update 1: {t2}. {acct} increases by {d1}.")
        elif s_i == s_u2:
            if lang == "zh":
                sections.append(f"[第 {s_i:02d} 节] 变更记录二：{t1}。{acct} 配额减少 {d2}。")
            else:
                sections.append(f"[Section {s_i:02d}] Ledger update 2: {t1}. {acct} decreases by {d2}.")
        elif s_i == s_u3:
            if lang == "zh":
                sections.append(f"[第 {s_i:02d} 节] 变更记录三：{t2}。{acct} 配额增加 {d3}。")
            else:
                sections.append(f"[Section {s_i:02d}] Ledger update 3: {t2}. {acct} increases by {d3}.")
        else:
            sections.append(_make_filler_section(rng, s_i, split, lang))

    doc = "\n".join(sections)
    if lang == "zh":
        q = (
            f"请阅读以下多节运行日志：\n\n{doc}\n\n"
            f"问题：按日志顺序追踪 {acct} 的配额变化，最终配额是多少？请分步计算并以 `#### <数字>` 结尾。"
        )
        ans = (
            f"1. 初始配额：{v0}。\n"
            f"2. 第一次变更：{v0} + {d1} = {v1}。\n"
            f"3. 第二次变更：{v1} - {d2} = {v2}。\n"
            f"4. 第三次变更：{v2} + {d3} = {v3}。\n"
            f"#### {v3}"
        )
    else:
        q = (
            f"Read the multi-section operations log below:\n\n{doc}\n\n"
            f"Question: Track all updates to {acct} in order. What is its final quota? "
            "Solve step by step and end with `#### <number>`."
        )
        ans = (
            f"1. Initial quota: {v0}.\n"
            f"2. After update 1: {v0} + {d1} = {v1}.\n"
            f"3. After update 2: {v1} - {d2} = {v2}.\n"
            f"4. After update 3: {v2} + {d3} = {v3}.\n"
            f"#### {v3}"
        )
    conv = [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}]
    return conv, ans, str(v3)


def gen_l3_mm_long_ctx(rng: random.Random, split: str, lang: str, n_sections: int = 17) -> Tuple[List[Dict[str, Any]], str, str]:
    """Turn-1 chart image at pos 0..280 + ~950 tokens of appendix logs -> pushes image outside 802-tok tail."""
    labels = list(rng.choice(CHART_GROUPS[split][lang]))
    vals = [rng.randint(18, 88) for _ in range(4)]
    img = _render_bar_chart(labels, vals)
    i_a, i_b = rng.sample(range(4), 2)
    delta = rng.randint(6, 25)
    ans_val = vals[i_a] + delta + vals[i_b]

    s_adj = n_sections - 2
    sections: List[str] = []
    for s_i in range(1, n_sections + 1):
        if s_i == s_adj:
            t1 = rng.choice(FILLER_TOPICS_ZH if lang == "zh" else FILLER_TOPICS_EN)
            if lang == "zh":
                sections.append(f"[附录第 {s_i:02d} 节] 校准修正：{t1}。柱状图中「{labels[i_a]}」的最新修正增量为 +{delta}。")
            else:
                sections.append(
                    f"[Appendix {s_i:02d}] Calibration offset: {t1}. The adjustment offset for bar '{labels[i_a]}' is +{delta}."
                )
        else:
            sections.append(_make_filler_section(rng, s_i, split, lang))

    appendix = "\n".join(sections)
    sys_img = "Answer questions about the provided image. Base every answer only on what can be seen."
    if lang == "zh":
        prompt_txt = (
            f"上方是各组数值柱状图。以下是配套运行附录：\n\n{appendix}\n\n"
            f"问题：先从顶部柱状图读取「{labels[i_a]}」与「{labels[i_b]}」的数值，再加上附录中「{labels[i_a]}」的修正增量，"
            "总和是多少？请分步写出计算过程并以 `#### <数字>` 结尾。"
        )
        ans = (
            f"1. 柱状图中 {labels[i_a]} = {vals[i_a]}，{labels[i_b]} = {vals[i_b]}。\n"
            f"2. 附录修正增量：+{delta}，修正后 {labels[i_a]} = {vals[i_a]} + {delta} = {vals[i_a] + delta}。\n"
            f"3. 总和：{vals[i_a] + delta} + {vals[i_b]} = {ans_val}。\n"
            f"#### {ans_val}"
        )
    else:
        prompt_txt = (
            f"Above is the summary bar chart, followed by the operations appendix:\n\n{appendix}\n\n"
            f"Question: Read '{labels[i_a]}' and '{labels[i_b]}' from the bar chart at the top, apply the appendix "
            f"adjustment offset to '{labels[i_a]}', and compute their sum. Solve step by step and end with `#### <number>`."
        )
        ans = (
            f"1. From the bar chart: {labels[i_a]} = {vals[i_a]}, {labels[i_b]} = {vals[i_b]}.\n"
            f"2. Apply appendix offset +{delta}: {vals[i_a]} + {delta} = {vals[i_a] + delta}.\n"
            f"3. Sum: {vals[i_a] + delta} + {vals[i_b]} = {ans_val}.\n"
            f"#### {ans_val}"
        )
    conv = [
        {"role": "system", "content": sys_img},
        {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt_txt}]},
    ]
    return conv, ans, str(ans_val)


@torch.no_grad()
def encode_video_av_item(full_omni, processor, rng: random.Random, lang: str) -> Dict[str, Any]:
    """Encode 6-frame video + 16 kHz spoken instruction requiring cross-modal temporal fusion."""
    c1, c2, c3 = rng.randint(6, 24), rng.randint(5, 22), rng.randint(3, 14)
    frames = _render_video_cards((c1, c2, c3), lang)
    op_add_third = rng.random() < 0.5
    if op_add_third:
        ans_val = c1 + c2 + c3
        spoken = (
            "请把视频里依次出现的三张卡片数字全部相加。"
            if lang == "zh"
            else "Add all three card numbers shown across the video frames together."
        )
        op_desc_zh = f"{c1} + {c2} + {c3} = {ans_val}"
        op_desc_en = f"{c1} + {c2} + {c3} = {ans_val}"
    else:
        ans_val = c1 + c2 - c3
        spoken = (
            "请把前两张卡片的数字相加，再减去第三张卡片的数字。"
            if lang == "zh"
            else "Add the first two card numbers together, then subtract the third card number."
        )
        op_desc_zh = f"{c1} + {c2} - {c3} = {ans_val}"
        op_desc_en = f"{c1} + {c2} - {c3} = {ans_val}"

    wav = _synth_spoken_16k(spoken, lang)
    if lang == "zh":
        q_txt = "结合视频画面中的三张数字卡片与语音指令完成计算，分步写出过程并以 `#### <数字>` 结尾。"
        ans_txt = f"1. 视频三张卡片数字依次为 {c1}、{c2}、{c3}。\n2. 按语音指令计算：{op_desc_zh}。\n#### {ans_val}"
    else:
        q_txt = "Combine the three numbered cards in the video with the spoken audio instruction. Solve step by step and end with `#### <number>`."
        ans_txt = f"1. Video cards in order: {c1}, {c2}, {c3}.\n2. Following the audio instruction: {op_desc_en}.\n#### {ans_val}"

    conv = [
        {"role": "system", "content": "Respond with text."},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": frames},
                {"type": "audio", "audio": wav},
                {"type": "text", "text": q_txt},
            ],
        },
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={
            "video_metadata": [{"fps": 2.0, "total_num_frames": 6, "frames_indices": list(range(6)), "duration": 3.0}]
        },
    )
    embs = encode_omni_inputs_embeds(full_omni, batch).to("cpu")
    return {"source": f"video_av_{lang}", "prompt_embeds": embs, "answer": ans_txt, "gold": str(ans_val)}


def gen_stepwise_code_state_item(full_omni, processor, rng: random.Random, lang: str, idx: int) -> Dict[str, Any]:
    """Wrap deterministic trace/graph/register tasks with step-by-step `#### <int>` target format."""
    kind = idx % 3
    raw = (
        gen_text_trace(rng, lang)
        if kind == 0
        else (gen_text_graph(rng, lang) if kind == 1 else gen_text_register(rng, lang))
    )
    gold = str(raw["answer"]).strip()
    base_p = str(raw["prompt"])
    # Replace bare-integer instruction with step-by-step `#### <number>` contract
    for old_pat in ("只回复最终打印的整数。", "只回复最终节点编号整数。", "只回复整数。", "最终整数值。"):
        base_p = base_p.replace(old_pat, "请分步推导并以 `#### <整数>` 结尾。")
    base_p = re.sub(r"Reply with only the[^\n]*", "Trace step by step and end with `#### <integer>`.", base_p)
    conv = [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": base_p}]
    embs, _ = encode_conv_embeds(full_omni, processor, conv)
    return {"source": f"code_state_{raw['subtask']}_{lang}", "prompt_embeds": embs, "gold": gold}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leakage-free v4 On-Policy + >802-tok U-MoLT corpus")
    ap.add_argument("--model", default=os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
    ap.add_argument("--v2-pools", default="artifacts/looplfm3/v2_cache/v2_s2_pools_bf16_f300.pt")
    ap.add_argument("--v3-pools", default="artifacts/looplfm3/v3_distill/v3_long_chain_sup_bf16.pt")
    ap.add_argument("--out-dir", default="artifacts/looplfm3/v4_corpus")
    ap.add_argument("--rft-k", type=int, default=6, help="Best-of-K On-Policy rollouts for T1-missed items")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    )
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    full_omni, processor = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
    tokenizer = processor.tokenizer
    _, stop_ids = _eos_ids_from_omni(full_omni, tokenizer)
    suppress_ids = _suppress_ids_from_omni(full_omni)

    cfg_stock = UMoltConfig.from_text_config(
        full_omni.model.language_model.config,
        mola_layers=(),
        default_prefill_depth=1,
        max_trained_depth=1,
        cross_alpha=0.0,
        decoder_lora_rank=0,
    )
    stock_model = ULfm3Model(full_omni.model.language_model, cfg_stock, lm_head=full_omni.lm_head).eval()
    rt_stock = UMoltRuntimeOptions(
        prefill_depth=1, text_decode_depth=1, cross_alpha=0.0, use_tail_skip=False, use_decoder_lora=False
    )

    v2 = torch.load(args.v2_pools, map_location="cpu", weights_only=False)
    v3 = torch.load(args.v3_pools, map_location="cpu", weights_only=False)

    # 1. Clean deduplicated On-Policy Retention pools (zero JA TTS, zero external prose)
    def dedup_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen: set[str] = set()
        out: List[Dict[str, Any]] = []
        for r in records:
            fp = _embed_fingerprint(r["prompt_embeds"])
            if fp not in seen:
                seen.add(fp)
                out.append(r)
        return out

    ret_long = dedup_records(list(v2.get("ret_long", [])) + [
        r for r in v3.get("ret_text_extra", []) if "arc_" not in str(r.get("source", ""))
    ])
    ret_mcq = dedup_records(list(v2.get("ret_mcq_direct", [])) + [
        r for r in v3.get("ret_text_extra", []) if "arc_" in str(r.get("source", ""))
    ])
    ret_vision = dedup_records(list(v2.get("ret_vision", [])) + list(v3.get("ret_mm_extra", [])))
    ret_audio_qa = dedup_records(list(v2.get("ret_audio_qa", [])))
    ret_asr_all = [
        {
            "source": r.get("source", "asr_real"),
            "prompt_embeds": r["prompt_embeds"],
            "response": r["reference"],
            "enforce_eos_guard": False,
        }
        for r in dedup_records(list(v2.get("ret_asr_real", [])))
    ]

    # 2. Clean On-Policy Supervision pools: strip `*_gemma4_distill` & deduplicate `v2` `[rec]*3`
    v3_onpolicy_all = dedup_records([
        r
        for r in (list(v3.get("sup_train", [])) + list(v3.get("sup_val", [])))
        if "gemma4" not in str(r.get("source", ""))
    ])
    text_sup: List[Dict[str, Any]] = [
        r for r in v3_onpolicy_all if any(k in str(r.get("source", "")) for k in ("gsm8k", "metamath", "arc"))
    ]
    vision_sup: List[Dict[str, Any]] = [
        r for r in v3_onpolicy_all if any(k in str(r.get("source", "")) for k in ("chartqa", "sqa", "aokvqa"))
    ]
    audio_sup: List[Dict[str, Any]] = dedup_records(list(v2.get("audio_sup", [])))

    # Harvest additional 100% On-Policy T1_stock Best-of-K verified traces from deduplicated GSM8K train misses
    gsm_unique_misses = dedup_records([r for r in v2.get("text_cot", []) if r.get("source") == "gsm8k_t1_wrong"])
    rft_added = 0
    for rec in gsm_unique_misses:
        _, gold = split_gsm8k_cot(str(rec["answer"]))
        seqs = stock_model.generate_sampled_batch(
            prompt_embeds=rec["prompt_embeds"],
            num_samples=args.rft_k,
            max_new_tokens=240,
            stop_token_ids=stop_ids,
            suppress_token_ids=suppress_ids,
            runtime=rt_stock,
            temperature=0.75,
            top_p=0.92,
        )
        cands = [tokenizer.decode([t for t in s if t not in stop_ids], skip_special_tokens=True).strip() for s in seqs]
        good = [c for c in cands if len(c) >= 45 and extract_gsm8k_pred(c) == gold]
        if good:
            good.sort(key=lambda s: len(s))
            text_sup.append({"source": "gsm8k_t1_rft_v4", "prompt_embeds": rec["prompt_embeds"], "answer": good[0]})
            rft_added += 1
    print(f"[v4] Harvested {rft_added}/{len(gsm_unique_misses)} fresh On-Policy T1_stock Best-of-{args.rft_k} GSM8K traces", flush=True)

    # Also harvest On-Policy T1_stock verified code/graph/register state traces (`train` vs `val` vs `test`)
    rng_tr = random.Random(SPLIT_SEEDS["train"])
    rng_va = random.Random(SPLIT_SEEDS["val"])
    rng_te = random.Random(SPLIT_SEEDS["test"])

    code_sup_tr: List[Dict[str, Any]] = []
    for i in range(48):
        lang = "zh" if (i % 2 == 1) else "en"
        item_c = gen_stepwise_code_state_item(full_omni, processor, rng_tr, lang, i)
        seqs = stock_model.generate_sampled_batch(
            prompt_embeds=item_c["prompt_embeds"],
            num_samples=args.rft_k,
            max_new_tokens=220,
            stop_token_ids=stop_ids,
            suppress_token_ids=suppress_ids,
            runtime=rt_stock,
            temperature=0.7,
            top_p=0.92,
        )
        cands = [tokenizer.decode([t for t in s if t not in stop_ids], skip_special_tokens=True).strip() for s in seqs]
        good = [c for c in cands if len(c) >= 25 and extract_gsm8k_pred(c) == item_c["gold"]]
        if good:
            good.sort(key=lambda s: len(s))
            code_sup_tr.append({"source": item_c["source"], "prompt_embeds": item_c["prompt_embeds"], "answer": good[0]})
    text_sup.extend(code_sup_tr)
    print(f"[v4] Harvested {len(code_sup_tr)}/48 On-Policy verified code/graph/register state traces", flush=True)

    # 3. Build `>802`-token Long-Context Multi-Hop & Multimodal Grounding (`train=150`, `val=30`, `tier_a_test=72`)
    def build_long_ctx_split(rng: random.Random, split_name: str, n_per_subtask: int) -> List[Dict[str, Any]]:
        items_lc: List[Dict[str, Any]] = []
        for idx_s in range(n_per_subtask):
            for sub_name, gen_fn in (
                ("L1_backward_hop", gen_l1_backward_hop),
                ("L2_long_ledger", gen_l2_long_ledger),
                ("L3_mm_long_ctx", gen_l3_mm_long_ctx),
            ):
                lang = "zh" if (idx_s % 2 == 1) else "en"
                conv, ans, gold = gen_fn(rng, split_name, lang)
                embs, _ = encode_conv_embeds(full_omni, processor, conv)
                assert embs.shape[1] > 860, f"{sub_name} ({lang}) prompt_len={embs.shape[1]} must exceed 802-tok tail!"
                items_lc.append(
                    {
                        "source": f"{sub_name}_{lang}",
                        "subtask": sub_name,
                        "lang": lang,
                        "prompt_embeds": embs,
                        "answer": ans,
                        "gold": gold,
                    }
                )
        return items_lc

    tb_lc = time.time()
    long_tr = build_long_ctx_split(rng_tr, "train", n_per_subtask=44)  # 132 >802-tok items
    long_va = build_long_ctx_split(rng_va, "val", n_per_subtask=8)  # 24 >802-tok val items
    long_te = build_long_ctx_split(rng_te, "test", n_per_subtask=20)  # 60 >802-tok held-out test items
    lc_lens = [int(r["prompt_embeds"].shape[1]) for r in (long_tr + long_va + long_te)]
    print(
        f"[v4] Encoded >802-tok long_ctx items (train={len(long_tr)}, val={len(long_va)}, test={len(long_te)}) "
        f"prompt_len=[{min(lc_lens)}..{max(lc_lens)}] in {time.time() - tb_lc:.1f}s",
        flush=True,
    )

    # 4. Build genuine 4th input modality `video_av` (6 frames + 16 kHz spoken instruction)
    tb_vid = time.time()
    vid_tr = [encode_video_av_item(full_omni, processor, rng_tr, "zh" if i % 2 else "en") for i in range(32)]
    vid_va = [encode_video_av_item(full_omni, processor, rng_va, "zh" if i % 2 else "en") for i in range(6)]
    vid_te = [encode_video_av_item(full_omni, processor, rng_te, "zh" if i % 2 else "en") for i in range(16)]
    print(
        f"[v4] Encoded video_av items (train={len(vid_tr)}, val={len(vid_va)}, test={len(vid_te)}) "
        f"in {time.time() - tb_vid:.1f}s",
        flush=True,
    )

    # Split train vs val cleanly with zero overlap
    def split_tr_va(buf: List[Dict[str, Any]], n_va: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        b = list(buf)
        random.Random(42).shuffle(b)
        k = min(n_va, max(2, len(b) // 10))
        return b[k:], b[:k]

    text_sup_tr, text_sup_va = split_tr_va(text_sup, 12)
    vis_sup_tr, vis_sup_va = split_tr_va(vision_sup, 10)
    aud_sup_tr, aud_sup_va = split_tr_va(audio_sup, 6)

    ret_long_tr, ret_long_va = split_tr_va(ret_long, 10)
    ret_mcq_tr, ret_mcq_va = split_tr_va(ret_mcq, 8)
    ret_vis_tr, ret_vis_va = split_tr_va(ret_vision, 10)
    ret_aud_tr, ret_aud_va = split_tr_va(ret_audio_qa, 6)
    ret_asr_tr, ret_asr_va = split_tr_va(ret_asr_all, 12)

    # Filter EN/ZH-only speech_trajs (strictly zero JA; unused unless user opts in)
    en_zh_speech = [t for t in v2.get("speech_trajs", []) if str(t.get("lang", "")) in ("en", "zh")]
    sp_tr, sp_va = (en_zh_speech[2:], en_zh_speech[:2]) if len(en_zh_speech) >= 6 else (en_zh_speech, [])

    sup_by_mod = {
        "long_ctx_gt802": long_tr,
        "text_cot": text_sup_tr,
        "vision_sup": vis_sup_tr,
        "audio_sup": aud_sup_tr + vid_tr,
    }
    pools_v4 = {
        "sup_train": long_tr + text_sup_tr + vis_sup_tr + aud_sup_tr + vid_tr,
        "sup_by_mod": sup_by_mod,
        "sup_val": long_va + text_sup_va + vis_sup_va + aud_sup_va + vid_va,
        "ret_train": ret_long_tr + ret_mcq_tr + ret_vis_tr + ret_aud_tr + ret_asr_tr,
        "ret_text_train": ret_long_tr + ret_mcq_tr,
        "ret_mm_train": ret_vis_tr + ret_aud_tr,
        "ret_by_cat": {
            "long": ret_long_tr,
            "mcq": ret_mcq_tr,
            "vision": ret_vis_tr,
            "audio_qa": ret_aud_tr,
        },
        "ret_asr_train": ret_asr_tr,
        "ret_val": ret_long_va + ret_mcq_va + ret_vis_va + ret_aud_va + ret_asr_va,
        "speech_train": sp_tr,
        "speech_val": sp_va,
    }

    tier_a_test = {
        "long_ctx_gt802": long_te,
        "video_av_test": vid_te,
        "val_splits_ref": {
            "text_sup_val": text_sup_va,
            "vision_sup_val": vis_sup_va,
            "audio_video_val": aud_sup_va + vid_va,
            "real_asr_val": ret_asr_va,
        },
    }

    train_pt = out_dir / f"v4_umolt_pools_{args.dtype}.pt"
    test_pt = out_dir / f"v4_tier_a_test_{args.dtype}.pt"
    torch.save(pools_v4, train_pt)
    torch.save(tier_a_test, test_pt)

    manifest = {
        "elapsed_s": round(time.time() - t0, 1),
        "train_pool_path": str(train_pt),
        "tier_a_test_path": str(test_pt),
        "sup_by_mod_counts": {k: len(v) for k, v in sup_by_mod.items()},
        "sup_train_total": len(pools_v4["sup_train"]),
        "sup_val_total": len(pools_v4["sup_val"]),
        "ret_by_cat_counts": {k: len(v) for k, v in pools_v4["ret_by_cat"].items()},
        "ret_asr_train": len(ret_asr_tr),
        "ret_val_total": len(pools_v4["ret_val"]),
        "long_ctx_prompt_len_min_max": [min(lc_lens), max(lc_lens)],
        "tier_a_long_ctx_test": len(long_te),
        "tier_a_video_av_test": len(vid_te),
        "ja_tts_clips": 0,
    }
    (out_dir / "v4_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"[v4] Saved clean v4 corpus & Tier-A test set: {json.dumps(manifest)}", flush=True)


if __name__ == "__main__":
    main()
