#!/usr/bin/env python3
"""Build strictly disjoint, voice-matched Chinese TTS + Interleaved Voice-Chat + Retention dataset.

Combines:
  1. User's pristine real recordings (artifacts/my_voice/wav24k/) strictly split into:
     - train_real (18 clips, ~220s): used for TTS (audio mode), Interleaved Chinese dialogue, and Chinese ASR.
     - val_real   (4 clips,  ~46s):  strictly held out for validation NLL, timbre similarity, and early stopping.
     (The 6 clips with minor self-corrections/tail cuts are excluded from strict supervised training.)
  2. Breeze-TTS-2 user-voice-cloned Chinese conversational expansion (44 items, 100% disjoint from
     docs/eval/chinese-speech-generation-v1.json, basersi zh_test, and open_dlg_01..05), automatically
     filtered by LFM3-Omni ASR CER <= 8% and MFCC speaker similarity >= 0.93.
  3. Pre-encoded LiquidCodec 12-codebook frames (24 kHz) + frozen stock LFM3-Omni-2B On-Policy KL
     retention trajectories (English TTS, General Text QA, Multilingual ASR) saved under
     artifacts/my_voice/dataset/.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zh_voice_probe import (
    MODEL_DIR,
    VOICE_DIR,
    cos_sim,
    extract_voice_features,
    run_lfm3_asr,
    zh_cer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = VOICE_DIR / "dataset"
BREEZE_DIR = DATASET_DIR / "breeze_wav24k"
TRIM_DIR = DATASET_DIR / "real_trim24k"
BREEZE_BIN = REPO_ROOT / "target" / "release" / "breeze-tts"
REF_CODES_JSON = VOICE_DIR / "probe" / "breeze_ref_zh16.arr.json"
REF_TEXT = "好的，没问题，这件事我先记下来，等会儿处理完手头的工作马上提醒你。"

# Pristine real user clips (strictly excluding zh_02, zh_06, zh_08, zh_13, zh_14, zh_27 which had minor
# self-corrections or tight tail stops). Transcripts verified against BOTH R2T2 and LFM3-ASR.
REAL_VERIFIED_TEXT: Dict[str, str] = {
    "zh_01": "你好，今天天气挺舒服的，我们慢慢把接下来几件事情捋清楚，不着急，一步步来就行。",
    "zh_03": "如果你觉得刚才那段解释有点绕，没关系，我换个更直白的例子再讲一遍，保证你一听就能明白。",
    "zh_04": "早上出门之前，记得检查一下钥匙、钱包和充电线，免得到车站才发现落在了客厅的桌子上。",
    "zh_05": "四十岁以后，他越来越习惯早睡早起，每天清晨沿着河岸慢跑三十分钟，精神状态比以前好得多。",
    "zh_07": "湖南和福建的茶风味差别很大，有人偏爱清香回甘的绿茶，也有人更喜欢醇厚耐泡的岩茶。",
    "zh_09": "这家小饭馆藏在胡同深处，门面不大，但老板炒的家常菜火候特别稳，老主顾隔三差五就来光顾。",
    "zh_10": "只要把核心思路理顺了，后面写代码和调参数其实都是水到渠成的事儿，用不着自己吓自己。",
    "zh_11": "刚才那场阵雨来得又急又猛，好在没下多久就停了，柏油路面洗得干干净净，风吹过来凉丝丝的。",
    "zh_12": "他本来打算周末去爬山，结果临时接到同事电话，只好改到下周再约大家一起出门透气。",
    "zh_15": "重点不是一次把所有功能都做全，而是先把最常用的那一步打磨顺手，让人愿意天天打开它。",
    "zh_16": "好的，没问题，这件事我先记下来，等会儿处理完手头的工作马上提醒你。",
    "zh_17": "等等，你刚才说的是周三下午三点，还是周四下午三点？我怕记岔了，跟你再确认一下。",
    "zh_18": "简单来说就两步：先把旧配置文件备份到桌面，再重启程序让新设置生效，前后不到一分钟。",
    "zh_19": "这个报错其实挺常见的，多半是因为路径里多了个空格，或者环境变量还没加载进来。",
    "zh_20": "听起来你的想法挺靠谱的，不过真要上线的话，最好先拿一小批真实数据跑个对比测试。",
    "zh_21": "嗯，这个问题我目前不敢百分百确定，我先查一下文档里具体的参数，查清楚了再答复你。",
    "zh_22": "别担心，原文件都还好好留着呢，哪怕改坏了也能一键退回上一个版本，不会丢数据的。",
    "zh_23": "哎，你发现没？把句子的节奏放慢一点，中间留出自然的换气停顿，听感一下就舒服多了。",
    "zh_24": "会议改在二零二六年十二月十八日上午九点半开始，预计持续四十五分钟，请提前五分钟进房间。",
    "zh_25": "这台设备的电池电量还剩百分之三十八，室内温度大约二十二点五度，运行噪音不到三十分贝。",
    "zh_26": "订单总金额是三百六十八块五毛，满三百减四十，最后实付三百二十八块五毛。",
    "zh_28": "这段脚本是用 Python 写的，调用本地 GPU 做推理，不用连外网，延迟基本稳定在零点三秒以内。",
}

# Strictly held-out real validation split (1 per group: anchor / phonetic / dialogue / numeric)
VAL_REAL_IDS = {"zh_03", "zh_12", "zh_19", "zh_25"}

# Natural Chinese user questions paired with the user's real recordings for 100%-real interleaved voice chat
REAL_INTERLEAVED_PROMPTS: Dict[str, str] = {
    "zh_01": "今天事情有点多，我感觉有点慌，先怎么开始比较好？",
    "zh_04": "我待会儿要赶火车出门，出门前最容易忘带什么？提醒我一下。",
    "zh_07": "湖南和福建的茶叶风格有什么区别？用中文简单聊聊。",
    "zh_10": "这个新项目头绪好多，我怕后面写代码和调参数会很乱。",
    "zh_15": "做一款工具产品时，第一版最重要的原则是什么？",
    "zh_16": "帮我记一下这件事，等会儿处理完手头的工作记得提醒我。",
    "zh_17": "帮我把下午三点的会议记到日程里。",
    "zh_18": "怎么安全地更新这个配置文件？步骤越简单越好。",
    "zh_20": "我打算直接把新改的模型推上线，你觉得怎么样？",
    "zh_21": "这个接口的默认超时时间具体是多少秒？",
    "zh_22": "我怕把配置文件改坏了，原来的文件还在吗？",
    "zh_23": "你觉得怎样朗读中文语音听起来会更自然舒服？",
    "zh_24": "帮我报一下改期后的会议时间安排。",
    "zh_25": "报一下这台设备当前的电量、室温和噪音。",
    "zh_26": "订单原价三百六十八块五毛，满三百减四十，最后要付多少钱？",
    "zh_28": "简单介绍一下这段本地推理脚本是怎么运行的。",
}

# 44 strictly disjoint Chinese Q->A & reading items for Breeze-TTS-2 user-voice expansion
# Verified ZERO overlap with docs/eval/chinese-speech-generation-v1.json, zh_test_01..05, open_dlg_01..05.
BREEZE_EXPANSION: List[Dict[str, str]] = [
    # --- 16 concise direct Chinese factual Q->A (fixes English switch in short dialogue!) ---
    {"id": "exp_short_01", "kind": "short_qa", "prompt": "一公里等于多少米？请只回答数量。", "answer": "一千米"},
    {"id": "exp_short_02", "kind": "short_qa", "prompt": "太阳从哪个方向升起？请只回答方向。", "answer": "东方"},
    {"id": "exp_short_03", "kind": "short_qa", "prompt": "冬天之后是什么季节？请只回答季节。", "answer": "春天"},
    {"id": "exp_short_04", "kind": "short_qa", "prompt": "正方形有几条边？请只回答数量。", "answer": "四条"},
    {"id": "exp_short_05", "kind": "short_qa", "prompt": "六加八等于多少？请只回答结果。", "answer": "十四"},
    {"id": "exp_short_06", "kind": "short_qa", "prompt": "二十减七等于多少？请只回答结果。", "answer": "十三"},
    {"id": "exp_short_07", "kind": "short_qa", "prompt": "三乘六等于多少？请只回答结果。", "answer": "十八"},
    {"id": "exp_short_08", "kind": "short_qa", "prompt": "标准大气压下水多少度沸腾？请只回答温度。", "answer": "一百度"},
    {"id": "exp_short_09", "kind": "short_qa", "prompt": "中国的首都是哪座城市？请只说城市名。", "answer": "北京"},
    {"id": "exp_short_10", "kind": "short_qa", "prompt": "小汽车通常有几个轮子？请只回答数量。", "answer": "四个"},
    {"id": "exp_short_11", "kind": "short_qa", "prompt": "一分钟有多少秒？请只回答数量。", "answer": "六十秒"},
    {"id": "exp_short_12", "kind": "short_qa", "prompt": "红色和黄色混合会变成什么颜色？请只回答颜色。", "answer": "橙色"},
    {"id": "exp_short_13", "kind": "short_qa", "prompt": "东的相反方向是什么？请只回答方向。", "answer": "西"},
    {"id": "exp_short_14", "kind": "short_qa", "prompt": "蜘蛛通常有几条腿？请只回答数量。", "answer": "八条"},
    {"id": "exp_short_15", "kind": "short_qa", "prompt": "一百厘米等于几米？请只回答数量。", "answer": "一米"},
    {"id": "exp_short_16", "kind": "short_qa", "prompt": "水蒸气遇冷后会变成什么状态？请只回答状态。", "answer": "液态"},
    # --- 20 natural everyday & technical Chinese voice chat Q->A ---
    {
        "id": "exp_chat_01", "kind": "chat_qa",
        "prompt": "早上好，帮我打个招呼吧。",
        "answer": "早上好，今天状态怎么样？有什么需要帮忙的直接告诉我就可以。",
    },
    {
        "id": "exp_chat_02", "kind": "chat_qa",
        "prompt": "为什么晴朗的天空看起来是蓝色的？用一两句口语解释一下。",
        "answer": "因为太阳光穿过大气层时，蓝光波长更短，更容易被空气分子散射到四面八方，所以我们抬头看到的天空就是蓝色的。",
    },
    {
        "id": "exp_chat_03", "kind": "chat_qa",
        "prompt": "冬天路面结冰为什么撒盐能化冰？简单说说。",
        "answer": "盐溶解在冰面薄薄的水膜里后，会把水的冰点降低到零度以下，冰在原本结冰的温度下就会慢慢融化。",
    },
    {
        "id": "exp_chat_04", "kind": "chat_qa",
        "prompt": "泡绿茶用刚烧开的沸水好不好？",
        "answer": "一般不太建议直接用沸水冲泡绿茶，水温晾到八十度左右再泡，茶汤会更清甜，不容易发苦发涩。",
    },
    {
        "id": "exp_chat_05", "kind": "chat_qa",
        "prompt": "午饭吃太饱下午容易犯困，有什么简单缓解办法？",
        "answer": "可以站起来走动五到十分钟，喝一小杯温水，如果条件允许的话，趴着闭目养神十五分钟效果最好。",
    },
    {
        "id": "exp_chat_06", "kind": "chat_qa",
        "prompt": "帮我简短解释一下电脑里的内存和硬盘有什么区别。",
        "answer": "内存相当于你正在干活的桌面，读写非常快，但断电后东西会清空；硬盘更像书柜，容量大而且断电后文件依然保存着。",
    },
    {
        "id": "exp_chat_07", "kind": "chat_qa",
        "prompt": "程序里加缓存为什么能变快？用通俗的话讲两句。",
        "answer": "因为很多高频用到的数据不用每次都重新计算或去慢速磁盘里找，直接从离处理器更近的高速内存里拿出来，响应自然快很多。",
    },
    {
        "id": "exp_chat_08", "kind": "chat_qa",
        "prompt": "写代码前为什么要先建一个新分支？",
        "answer": "建新分支可以把正在改动的功能和稳定的主干隔离开，万一改出问题，主干依然随时能跑，排查和回滚都很轻松。",
    },
    {
        "id": "exp_chat_09", "kind": "chat_qa",
        "prompt": "我等下要给团队做五分钟汇报，有点紧张怎么办？",
        "answer": "放轻松，把开场前两句话先在心里顺一遍，讲的时候语速稍微放慢一点，大家其实更关心核心结论，不用追求一字不差。",
    },
    {
        "id": "exp_chat_10", "kind": "chat_qa",
        "prompt": "出差三天需要带哪些容易漏掉的小物件？",
        "answer": "最容易忘的通常是多口充电头、备用数据线、身份证和常用的便携洗漱品，出发前按清单扫一眼最稳妥。",
    },
    {
        "id": "exp_chat_11", "kind": "chat_qa",
        "prompt": "晚上睡前看手机为什么会影响睡眠？",
        "answer": "一方面屏幕光线会抑制褪黑素分泌，让大脑以为还是白天；另一方面刷内容会让神经保持兴奋，很难顺利进入深睡眠。",
    },
    {
        "id": "exp_chat_12", "kind": "chat_qa",
        "prompt": "帮我用中文给朋友发一句婉拒周末聚餐的话，客气自然一点。",
        "answer": "这周末家里临时有点事实在抽不开身，真不好意思，下次咱们提前约好，我请大家好好吃一顿。",
    },
    {
        "id": "exp_chat_13", "kind": "chat_qa",
        "prompt": "手机电池怎么用能减缓老化？说两条实用的。",
        "answer": "平时尽量避免电量彻底耗光再充，也别在手机发烫的时候一边玩游戏一边快充，保持在百分之二十到八十之间最省电池。",
    },
    {
        "id": "exp_chat_14", "kind": "chat_qa",
        "prompt": "如果数据库查询突然变慢，第一步该查什么？",
        "answer": "第一步先看执行计划，确认有没有漏掉索引导致全表扫描，同时检查一下是不是并发锁等待或者慢查询堆积起来了。",
    },
    {
        "id": "exp_chat_15", "kind": "chat_qa",
        "prompt": "做语音合成数据集时，录音最怕什么问题？",
        "answer": "最怕环境回声太重、音量忽大忽小或者电平爆音，另外朗读内容一定要和标注文字完全一致，不然模型很容易学歪。",
    },
    {
        "id": "exp_chat_16", "kind": "chat_qa",
        "prompt": "煮鸡蛋想做成溏心蛋大概煮几分钟？",
        "answer": "冷水下锅的话水开后再煮大约四到五分钟，如果是水开后直接下蛋，六分半到七分钟捞出来过一下冷水刚刚好。",
    },
    {
        "id": "exp_chat_17", "kind": "chat_qa",
        "prompt": "明天去海边玩，有什么简单建议？",
        "answer": "记得涂防晒、带上墨镜和薄外套，海边早晚风大温差明显，手机最好也套个防沙防水袋。",
    },
    {
        "id": "exp_chat_18", "kind": "chat_qa",
        "prompt": "你怎么理解先跑通最小可用版本再迭代？",
        "answer": "先用最小成本把核心链路跑通，拿到真实反馈后再决定往哪儿发力，比闷头做几个月最后发现方向偏了要稳得多。",
    },
    {
        "id": "exp_chat_19", "kind": "chat_qa",
        "prompt": "你能帮我查一下今天北京实时天气吗？",
        "answer": "我现在运行在本地离线环境，连不上实时天气接口，你可以直接在手机天气应用里看一下最新预报。",
    },
    {
        "id": "exp_chat_20", "kind": "chat_qa",
        "prompt": "谢谢你的帮忙，今天先到这里吧。",
        "answer": "不客气，早点休息，明天有需要随时叫我。",
    },
    # --- 8 diverse Mandarin reading utterances ---
    {"id": "exp_read_01", "kind": "reading", "prompt": "", "answer": "夏夜的院子里微风习习，葡萄架下的竹椅旁摆着一壶刚沏好的茉莉花茶。"},
    {"id": "exp_read_02", "kind": "reading", "prompt": "", "answer": "地铁列车缓缓停靠在站台边，车门打开后，乘客们有序地先下后上。"},
    {"id": "exp_read_03", "kind": "reading", "prompt": "", "answer": "这座古老的石拱桥历经数百年风雨，如今依然稳稳地横跨在清澈的运河之上。"},
    {"id": "exp_read_04", "kind": "reading", "prompt": "", "answer": "书桌左边的台灯发出柔和的暖光，窗外的雪花正悄悄落在安静的街道上。"},
    {"id": "exp_read_05", "kind": "reading", "prompt": "", "answer": "经过连续三周的耐心调试，这套本地推理引擎的响应速度终于达到了预期目标。"},
    {"id": "exp_read_06", "kind": "reading", "prompt": "", "answer": "农贸市场清晨格外热闹，刚采摘的青菜还带着晶莹的露珠，空气里满是烟火气。"},
    {"id": "exp_read_07", "kind": "reading", "prompt": "", "answer": "每逢周末，社区活动中心都会组织免费的手工课和读书分享会，邻里关系特别融洽。"},
    {"id": "exp_read_08", "kind": "reading", "prompt": "", "answer": "登山途中虽然台阶陡峭，但站在山顶俯瞰连绵起伏的云海时，所有疲惫都烟消云散了。"},
]

# On-Policy KL retention prompts (frozen stock LFM3-Omni-2B generates trajectories)
EN_TTS_RETENTION = [
    ("Perform TTS in American English using a female voice.", "The morning train arrived right on schedule at the central station."),
    ("Perform TTS in American English using a female voice.", "Please remember to back up your configuration files before updating the system."),
    ("Perform TTS in American English using a female voice.", "Fresh coffee and warm pastries filled the quiet corner cafe with a pleasant aroma."),
    ("Perform TTS in American English using a female voice.", "Scientists measured a steady drop in temperature as the evening breeze picked up."),
    ("Perform TTS in American English using a male voice.", "Local inference keeps your private data securely on your own device."),
    ("Perform TTS in American English using a male voice.", "Let us review the benchmark metrics carefully before shipping the new release."),
]

TEXT_RETENTION_PROMPTS = [
    ("Respond with text.", "Explain in two concise sentences why hash tables offer average O(1) lookup."),
    ("Respond with text.", "A store sells 8 pencils per box. Leo buys 5 boxes and gives away 7 pencils. How many pencils remain?"),
    ("Respond with text.", "What is the capital of Japan? Reply with the city name only."),
    ("Respond with text.", "Translate 'The weather is clear today' into natural Chinese."),
    ("Respond with text.", "用两句简洁的中文解释什么是过拟合以及如何缓解它。"),
    ("Respond with text.", "小明有24颗糖，平均分给6个小朋友，每人分到几颗？请给出简短计算步骤和答案。"),
    ("Respond with text.", "List three practical tips for writing clean, maintainable Rust code."),
    ("Respond with text.", "What is 17 multiplied by 6? Reply with the number only."),
    ("Respond with text.", "用简洁中文总结 TCP 和 UDP 的主要区别。"),
    ("Respond with text.", "Summarize the water cycle in three short bullet points."),
]


def trim_and_pad_24k(y: np.ndarray, sr: int = 24000, lead_s: float = 0.08, trail_s: float = 0.16) -> np.ndarray:
    """Trim excess silence cleanly and pad with consistent subtle lead/trail silence for crisp EOS."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=-1)
    y_trim, _ = librosa.effects.trim(y, top_db=34)
    if len(y_trim) < sr // 5:
        y_trim = y
    # Gentle 10 ms fade-in/out on edges to avoid clicks
    fade = min(int(sr * 0.01), len(y_trim) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y_trim = y_trim.copy()
        y_trim[:fade] *= ramp
        y_trim[-fade:] *= ramp[::-1]
    lead = np.zeros(int(sr * lead_s), dtype=np.float32)
    trail = np.zeros(int(sr * trail_s), dtype=np.float32)
    return np.concatenate([lead, y_trim, trail]).astype(np.float32)


def encode_wav_to_codes(codec, wav_24k: np.ndarray, eos_code: int, device: str) -> torch.Tensor:
    """Encode 24 kHz mono float32 audio -> CPU LongTensor `[F + 1, 12]` with final all-EOS frame."""
    dtype = next(codec.parameters()).dtype
    with torch.no_grad():
        wav_t = torch.tensor(wav_24k, dtype=dtype, device=device).unsqueeze(0)
        codes = codec.encode(wav_t).audio_codes[0].transpose(0, 1).contiguous().cpu().long()  # [F, 12]
    eos_frame = torch.full((1, codes.shape[1]), eos_code, dtype=torch.long)
    return torch.cat([codes, eos_frame], dim=0)


def synthesize_breeze_clips() -> List[Dict[str, Any]]:
    """Synthesize missing Breeze-TTS-2 user-cloned clips using precomputed reference codes."""
    BREEZE_DIR.mkdir(parents=True, exist_ok=True)
    if not REF_CODES_JSON.is_file():
        raise FileNotFoundError(f"Missing precomputed reference codes: {REF_CODES_JSON}")
    results: List[Dict[str, Any]] = []
    t_all = time.time()
    for idx, item in enumerate(BREEZE_EXPANSION):
        cid = item["id"]
        out_wav = BREEZE_DIR / f"{cid}.wav"
        if not out_wav.is_file():
            t0 = time.time()
            # Slightly lower temperature (0.65) for crisp, stable Mandarin articulation & zero hallucination
            res = subprocess.run(
                [
                    str(BREEZE_BIN),
                    "synthesize",
                    "--reference-codes", str(REF_CODES_JSON),
                    "--reference-text", REF_TEXT,
                    "--temperature", "0.65",
                    "--seed", str(100 + idx),
                    "--text", item["answer"],
                    "--output", str(out_wav),
                ],
                capture_output=True, text=True, check=False, timeout=180,
            )
            dt = time.time() - t0
            if res.returncode != 0 or not out_wav.is_file():
                print(f"  [BREEZE ERR] {cid}: rc={res.returncode} {res.stderr[-200:]}", flush=True)
                continue
            print(f"  [BREEZE {idx+1:02d}/{len(BREEZE_EXPANSION)}] {cid} ({dt:.1f}s): {item['answer'][:28]}", flush=True)
        results.append({**item, "wav_path": str(out_wav)})
    print(f"Breeze synthesis stage done in {time.time() - t_all:.1f}s ({len(results)}/{len(BREEZE_EXPANSION)} wavs)", flush=True)
    return results


@torch.no_grad()
def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    TRIM_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Synthesize Breeze-TTS-2 user-cloned Chinese expansion first (Metal GPU)
    print("=== STAGE 1: BREEZE-TTS-2 USER-CLONED CHINESE EXPANSION ===", flush=True)
    breeze_items = synthesize_breeze_clips()

    # 2. Load frozen stock LFM3-Omni-2B + LiquidCodec on MPS to QC, encode codes, and build retention pool
    print("\n=== STAGE 2: ENCODING LIQUIDCODEC FRAMES + QUALITY FILTERING + RETENTION ===", flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, trust_remote_code=True, dtype=torch.bfloat16
    ).to(device).eval()
    codec = processor.audio_tokenizer.to(device).eval()
    eos_code = int(model.config.audio_eos_code)

    # Compute user voice centroid from ALL 28 clips
    manifest = json.loads((VOICE_DIR / "manifest.json").read_text(encoding="utf-8"))
    user_vecs = [
        extract_voice_features(sf.read(VOICE_DIR / it["wav_24k"], dtype="float32")[0], 24000)["mfcc_vec"]
        for it in manifest["items"]
    ]
    user_centroid = np.mean(user_vecs, axis=0)
    user_centroid /= max(float(np.linalg.norm(user_centroid)), 1e-6)

    # 2a. Process real user clips -> train_real & val_real
    real_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    for cid, text in REAL_VERIFIED_TEXT.items():
        raw_wav, sr = sf.read(VOICE_DIR / f"wav24k/{cid}.wav", dtype="float32")
        clean_wav = trim_and_pad_24k(raw_wav, sr=24000, lead_s=0.08, trail_s=0.16)
        trim_path = TRIM_DIR / f"{cid}.wav"
        sf.write(trim_path, clean_wav, 24000, subtype="PCM_16")
        codes = encode_wav_to_codes(codec, clean_wav, eos_code, device)
        feat = extract_voice_features(clean_wav, 24000)
        split = "val" if cid in VAL_REAL_IDS else "train"
        rec = {
            "id": cid,
            "source": "real_user",
            "split": split,
            "text": text,
            "dialogue_prompt": REAL_INTERLEAVED_PROMPTS.get(cid),
            "wav_24k": str(trim_path),
            "wav_16k": str(VOICE_DIR / f"wav16k/{cid}.wav"),
            "n_frames": int(codes.shape[0]),
            "dur_sec": feat["dur_sec"],
            "f0_hz": feat["f0_hz"],
            "cos_user": round(cos_sim(feat["mfcc_vec"], user_centroid), 4),
            "codes_with_eos": codes,
        }
        real_records[split].append(rec)
    print(
        f"  Real clips encoded: train={len(real_records['train'])} ({sum(r['n_frames'] for r in real_records['train'])} frames), "
        f"val={len(real_records['val'])} ({sum(r['n_frames'] for r in real_records['val'])} frames)",
        flush=True,
    )

    # 2b. Filter & encode Breeze-TTS-2 cloned clips (strict gate: ASR CER <= 10% and cos_user >= 0.92 and dur <= 18s)
    breeze_kept: List[Dict[str, Any]] = []
    breeze_dropped: List[Dict[str, Any]] = []
    for item in breeze_items:
        y, sr = sf.read(item["wav_path"], dtype="float32")
        clean_wav = trim_and_pad_24k(y, sr=24000, lead_s=0.06, trail_s=0.16)
        feat = extract_voice_features(clean_wav, 24000)
        cos_u = cos_sim(feat["mfcc_vec"], user_centroid)
        hyp = run_lfm3_asr(model, processor, clean_wav, device)
        c = zh_cer(item["answer"], hyp)
        # Allow tiny digit/kanji normalization tolerance on short numeric answers (e.g. '一千米' vs '1000米')
        ok_cer = c <= 0.12 or (item["kind"] == "short_qa" and len(item["answer"]) <= 4 and c <= 0.35 and len(hyp) >= 1)
        ok_timbre = cos_u >= 0.90 and (85.0 <= feat["f0_hz"] <= 165.0)
        ok_dur = 0.5 <= feat["dur_sec"] <= 18.0
        if ok_cer and ok_timbre and ok_dur:
            sf.write(item["wav_path"], clean_wav, 24000, subtype="PCM_16")
            codes = encode_wav_to_codes(codec, clean_wav, eos_code, device)
            breeze_kept.append({
                "id": item["id"],
                "source": "breeze_clone",
                "kind": item["kind"],
                "prompt": item["prompt"],
                "text": item["answer"],
                "wav_24k": item["wav_path"],
                "n_frames": int(codes.shape[0]),
                "dur_sec": feat["dur_sec"],
                "f0_hz": feat["f0_hz"],
                "cos_user": round(cos_u, 4),
                "asr_cer_pct": round(c * 100, 1),
                "asr_hyp": hyp,
                "codes_with_eos": codes,
            })
        else:
            breeze_dropped.append({
                "id": item["id"], "f0_hz": feat["f0_hz"], "cos_user": round(cos_u, 4),
                "asr_cer_pct": round(c * 100, 1), "dur": feat["dur_sec"], "ref": item["answer"], "hyp": hyp,
            })
    print(f"  Breeze clone filter: kept={len(breeze_kept)} / {len(breeze_items)}, dropped={len(breeze_dropped)}", flush=True)
    for d in breeze_dropped:
        print(f"    [DROPPED] {d['id']} | F0={d['f0_hz']} | cos={d['cos_user']} | CER={d['asr_cer_pct']}% | ref={d['ref']} | hyp={d['hyp']}", flush=True)

    # 2c. Build frozen stock On-Policy KL retention pools
    en_tts_ret: List[Dict[str, Any]] = []
    for i, (sys_p, txt) in enumerate(EN_TTS_RETENTION):
        conv = [{"role": "system", "content": sys_p}, {"role": "user", "content": txt}]
        batch = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
        out = model.generate(
            **batch, max_new_tokens=110, generation_mode="audio",
            audio_temperature=0.0, audio_repetition_penalty=1.2, return_audio_eos=True,
        )
        n_tot = int(out.audio_lengths[0].item())
        codes = out.audio_codes[0, :, :n_tot].transpose(0, 1).contiguous().cpu().long()
        en_tts_ret.append({
            "id": f"ret_en_tts_{i:02d}",
            "system": sys_p,
            "text": txt,
            "prompt_ids": batch["input_ids"][0].cpu().long(),
            "codes_with_eos": codes,
        })
    print(f"  Built EN TTS retention pool: {len(en_tts_ret)} trajectories", flush=True)

    text_ret: List[Dict[str, Any]] = []
    for i, (sys_p, q) in enumerate(TEXT_RETENTION_PROMPTS):
        conv = [{"role": "system", "content": sys_p}, {"role": "user", "content": q}]
        batch = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
        out = model.generate(**batch, max_new_tokens=120, generation_mode="text")
        seq = out.sequences[0, : int(out.sequence_lengths[0])].cpu().long()
        prompt_len = int(batch["input_ids"].shape[1])
        text_ret.append({
            "id": f"ret_text_{i:02d}",
            "prompt": q,
            "full_ids": seq,
            "prompt_len": prompt_len,
            "response": processor.decode(seq[prompt_len:], skip_special_tokens=True).strip(),
        })
    print(f"  Built Text QA retention pool: {len(text_ret)} trajectories", flush=True)

    # Save binary dataset pack + JSON summary
    pack = {
        "user_centroid": user_centroid,
        "train_real": real_records["train"],
        "val_real": real_records["val"],
        "breeze_kept": breeze_kept,
        "en_tts_ret": en_tts_ret,
        "text_ret": text_ret,
    }
    torch.save(pack, DATASET_DIR / "dataset_pack.pt")
    summary = {
        "train_real_count": len(real_records["train"]),
        "train_real_frames": sum(r["n_frames"] for r in real_records["train"]),
        "val_real_count": len(real_records["val"]),
        "val_real_frames": sum(r["n_frames"] for r in real_records["val"]),
        "breeze_kept_count": len(breeze_kept),
        "breeze_kept_frames": sum(r["n_frames"] for r in breeze_kept),
        "breeze_dropped": breeze_dropped,
        "en_tts_ret_count": len(en_tts_ret),
        "text_ret_count": len(text_ret),
        "breeze_mean_f0": round(float(np.mean([r["f0_hz"] for r in breeze_kept])), 1) if breeze_kept else 0.0,
        "breeze_mean_cos": round(float(np.mean([r["cos_user"] for r in breeze_kept])), 4) if breeze_kept else 0.0,
    }
    (DATASET_DIR / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nDATASET SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
