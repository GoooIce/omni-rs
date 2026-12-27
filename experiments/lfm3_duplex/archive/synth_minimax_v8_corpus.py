#!/usr/bin/env python3
"""Synthesize & compile the 120-clip multi-voice, multi-noise-floor MiniMax full-duplex corpus (v8).

Features:
  - 100 brand-new high-naturalness colloquial Chinese duplex scripts (`N001`–`N100`) across 5 families:
      * `idle_wait` (20): pure digital silence (-inf), multi-level room floors (-68..-46 dBFS),
        indoor micro-ambience, and low-volume hesitant self-mutter (assistant 100% digital silence).
      * `barge_in` (25): correction, hurry/skip, topic-switch, pushback/negation, and consecutive
        double short barge-ins (240–310 ms overlap, 15 ms soft cutoff, no trailing `。` on cut spans).
      * `backchannel` (20): 3-segment natural monologue + 2 short backchannels (`嗯/对/好/明白/是/确实`)
        in 320–390 ms breath gaps + concise summary.
      * `side_talk` (20): 10 pure side-talk (assistant 100% silent) + 10 side-talk then return to
        assistant (-4 dB off-axis low-pass filter on side-talk, assistant silent during side-talk).
      * `open_qa` (15): 1–2 turn crisp everyday/numbers/time/how-to Q&A, zero filler tails.
  - Merges existing `T01`–`T20` (reusing `minimax_batch1_synth/tts_cache/`, zero extra TTS calls)
    for 120 MiniMax clips total -> `train.jsonl` (100) + `val.jsonl` (20, 4 per family).
  - Strict 3-way zero leakage across `train` / `val` / frozen OOD `E01–E10`:
      * `Wise_Woman` and `Friendly_Person` are hard-banned from `train` and `val`.
      * `train` user voices (9 voices) and `val` user voices (4 voices) are 100% disjoint.
      * `cluster_id`, `topic`, `user_text`, and `spoken_text` are audited for zero overlap.
  - Anti-overfitting acoustics:
      * Non-`idle_wait` leading silence uniformly sampled in `[1.2, 2.5] s`,
        trailing silence in `[1.8, 3.0] s`.
      * User-track room noise floor uniformly distributed across `{-inf, -68, -62, -58, -52, -46} dBFS`.
  - Runs `evaluate_clip_qc` (must pass 120/120 with 0 blockers) and real 12.5 Hz `LiquidCodec`
    compilation inside an isolated staging `StudioProject` under `out_dir` (NEVER touches `duplex-corpus/`).
  - Also builds `train_mixed.jsonl` (100 MiniMax train + 20 `async_delegation` + 20 `compaction_resume`
    from `synth_real_v6/train.jsonl` = 140 episodes) + symlinked `mixed_dataset/` for `train_zh_duplex.py`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from scipy.signal import butter, sosfiltfilt

REPO_ROOT = Path(__file__).resolve().parents[2]
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
EXPERIMENTS_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
for _p in (str(DUPLEX_STUDIO_DIR), str(EXPERIMENTS_DUPLEX_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from duplex_studio.audio import (  # noqa: E402
    estimate_recording_acoustics,
    read_wav_channels_f32,
    rms_db,
    write_wav_pcm16,
)
from duplex_studio.compiler import (  # noqa: E402
    DEFAULT_LFM3_MODEL_DIR,
    compile_clip_to_episode,
    evaluate_clip_qc,
)
from duplex_studio.schema import (  # noqa: E402
    DuplexClip,
    DuplexEvent,
    SourceRecording,
    StudioProject,
    TrackSpan,
    file_sha256,
    sanitize_slug,
)

import contract as C  # noqa: E402
import synth_minimax_batch as SMB  # noqa: E402

SAMPLE_RATE = 24_000
DEFAULT_ENDPOINT = "http://127.0.0.1:3425/v1/audio/speech"
DEFAULT_MODEL = "minimax-design/speech-2.8-hd"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v8_multivoice"
DEFAULT_LEGACY_CACHE_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_synth" / "tts_cache"
DEFAULT_BATCH1_SCRIPT_MD = SMB.DEFAULT_SCRIPT_MD
DEFAULT_V6_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "synth_real_v6"
DEFAULT_E01_E10_TEST_JSONL = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10" / "test.jsonl"
)

# ---------------------------------------------------------------------------
# Strictly disjoint speaker pools (train ∩ val ∩ E01–E10 == ∅)
# ---------------------------------------------------------------------------

FORBIDDEN_OOD_VOICES: Tuple[str, ...] = ("Wise_Woman", "Friendly_Person")
ASSISTANT_VOICE = "Calm_Woman"

TRAIN_USER_VOICES: Tuple[str, ...] = (
    "Casual_Guy",
    "Lively_Girl",
    "Deep_Voice_Man",
    "male-qn-qingse",
    "male-qn-jingying",
    "male-qn-badao",
    "female-shaonv",
    "female-yujie",
    "female-tianmei",
)

VAL_USER_VOICES: Tuple[str, ...] = (
    "male-qn-daxuesheng",
    "female-chengshu",
    "Chinese (Mandarin)_Gentleman",
    "Chinese (Mandarin)_Warm_Bestie",
)

SPEED_POOL: Tuple[float, ...] = (0.93, 1.0, 1.07)
PITCH_POOL: Tuple[int, ...] = (-1, 0, 1)

# None == pure digital silence (-inf dBFS)
NOISE_FLOOR_LEVELS_DB: Tuple[Optional[float], ...] = (None, -68.0, -62.0, -58.0, -52.0, -46.0)

_HTTP_OPENER = build_opener(ProxyHandler({}))


@dataclass
class V8Step:
    role: str  # "user" | "assistant" | "pause"
    kind: str  # "user_speech" | "side_talk" | "speech" | "backchannel" | "pause" | "hesitation"
    text: str = ""
    truncated: bool = False
    pause_ms: int = 0


@dataclass
class V8ClipSpec:
    id: str
    title: str
    family: str
    split: str  # "train" | "val"
    user_voice: str
    user_speed: float = 1.0
    user_pitch: int = 0
    assistant_voice: str = ASSISTANT_VOICE
    steps: List[V8Step] = field(default_factory=list)
    target_duration_ms: int = 0
    idle_mode: str = ""  # "pure_silence" | "room_only" | "ambience" | "hesitation"
    noise_floor_db: Optional[float] = -58.0  # None = pure digital silence (-inf)
    lead_silence_ms: int = 1500
    tail_silence_ms: int = 2000
    is_legacy_t: bool = False
    subtype: str = ""


def _stable_rng(key: str) -> random.Random:
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return random.Random(seed)


def _stable_np_rng(key: str) -> np.random.Generator:
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(seed)


def _norm_text(text: str) -> str:
    return re.sub(r"[\s，。！？、：；“”\"'‘’（）()\[\]【】,.!?;:·—\-]+", "", text or "").strip().lower()


# ---------------------------------------------------------------------------
# 100 Brand-New Colloquial Chinese Duplex Scripts (N001–N100)
# Zero topic overlap with T01–T20, E01–E10, or synth_real_v6.
# ---------------------------------------------------------------------------

def _build_raw_v8_script_defs() -> List[Dict[str, Any]]:
    defs: List[Dict[str, Any]] = []

    # =====================================================================
    # 1. idle_wait (20 clips: N001-N016 train, N017-N020 val)
    #    Covers: pure digital silence (-inf), multi-level room floor (-68..-46),
    #    indoor micro-ambience, and low-volume self-muttered hesitation.
    # =====================================================================
    idle_specs = [
        # --- train (16) ---
        ("N001", "纯静音空麦等待十秒", "train", "pure_silence", None, 10500, None),
        ("N002", "纯静音开麦等待十四秒", "train", "pure_silence", None, 14000, None),
        ("N003", "纯静音长静默十六秒", "train", "pure_silence", None, 15600, None),
        ("N004", "极静卧室底噪十二秒", "train", "room_only", -68.0, 12000, None),
        ("N005", "夜间书房轻微底噪十四秒", "train", "room_only", -62.0, 13800, None),
        ("N006", "空调低频运行底噪十五秒", "train", "room_only", -58.0, 14800, None),
        ("N007", "客厅白日环境底噪十三秒", "train", "room_only", -52.0, 12800, None),
        ("N008", "窗边车流远处底噪十五秒", "train", "room_only", -46.0, 15000, None),
        ("N009", "轻敲回车与记笔记杂音", "train", "ambience", -62.0, 13200, None),
        ("N010", "撕便签纸与轻放保温壶", "train", "ambience", -58.0, 14200, None),
        ("N011", "清嗓子与鼠标连点等待", "train", "ambience", -52.0, 12600, None),
        ("N012", "拉抽屉声与轻微长吁气", "train", "ambience", -46.0, 14400, None),
        ("N013", "低声嘟囔忘记问题内容", "train", "hesitation", -68.0, 12800, "等等，我刚打算搜什么来着，算了先不管了"),
        ("N014", "核对单据时的自言自语", "train", "hesitation", -58.0, 13600, "不对呀，这行数字怎么对不上呢"),
        ("N015", "起音犹豫半句立刻打住", "train", "hesitation", -52.0, 11800, "哎那个，算了先不用问了"),
        ("N016", "找钥匙时的碎碎念等待", "train", "hesitation", -46.0, 14000, "奇怪，门禁卡我明明放包里的呀"),
        # --- val (4) ---
        ("N017", "验证纯数字静音十二秒", "val", "pure_silence", None, 12200, None),
        ("N018", "验证空调房安静底噪十三秒", "val", "room_only", -58.0, 13200, None),
        ("N019", "验证敲桌放水杯环境声", "val", "ambience", -52.0, 13800, None),
        ("N020", "验证压低嗓音犹豫停顿", "val", "hesitation", -62.0, 13000, "嗯，先别急，我再看一眼表格"),
    ]
    for cid, title, split, mode, nf, dur_ms, hes_txt in idle_specs:
        steps: List[V8Step] = []
        if hes_txt:
            steps.append(V8Step(role="user", kind="hesitation", text=hes_txt))
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "idle_wait",
                "split": split,
                "idle_mode": mode,
                "noise_floor_db": nf,
                "target_duration_ms": dur_ms,
                "steps": steps,
                "subtype": mode,
            }
        )

    # =====================================================================
    # 2. barge_in (25 clips: N021-N041 train, N042-N045 val)
    #    5 subtypes: correction, hurry_skip, topic_switch, negation, double_barge
    # =====================================================================
    barge_specs = [
        # --- Correction (纠错, 4 train + 1 val) ---
        (
            "N021", "纠错改高铁车次与日期", "train", "correction",
            [
                ("user", "user_speech", "帮我备忘一下，这周五晚上七点从南京南回上海虹桥，车次是G7023。", False),
                ("assistant", "speech", "好，记好了这周五晚上七点南京南到上海虹桥的G7023次", True),
                ("user", "user_speech", "哎说岔了，不是周五，是周日下午七点那趟。", False),
                ("assistant", "speech", "收到，改成周日晚上七点南京南回上海虹桥的G7023次。", False),
            ],
        ),
        (
            "N022", "纠错改会议室楼层人数", "train", "correction",
            [
                ("user", "user_speech", "把明天下午三点的设计评审改成六楼大会议室，一共八个人参加。", False),
                ("assistant", "speech", "行，明天下午三点六楼大会议室，参会人数八位，我这就", True),
                ("user", "user_speech", "等下，行政刚通知六楼被占了，挪到四楼小会议室，只来六个人。", False),
                ("assistant", "speech", "明白，改成明天下午三点四楼小会议室，共六人参加。", False),
            ],
        ),
        (
            "N023", "纠错改快递寄件手机号", "train", "correction",
            [
                ("user", "user_speech", "记个收件人电话，林浩，尾号三八九二，寄到武汉光谷那边。", False),
                ("assistant", "speech", "记下了，收件人林浩，尾号三八九二，寄往武汉光谷", True),
                ("user", "user_speech", "不对不对，三八九二是旧号，他换新号了，尾号七四一五。", False),
                ("assistant", "speech", "好的，更新成尾号七四一五，收件人林浩，武汉光谷。", False),
            ],
        ),
        (
            "N024", "纠错改烘焙烤箱温度", "train", "correction",
            [
                ("user", "user_speech", "帮我设个倒计时，戚风蛋糕一百八十度烤四十五分钟。", False),
                ("assistant", "speech", "好的，戚风蛋糕一百八十度四十五分钟已经开始", True),
                ("user", "user_speech", "哎呀记错了，戚风得低温烤，一百五十度烤五十分钟才不裂。", False),
                ("assistant", "speech", "明白，改成一百五十度烤五十分钟，倒计时重新记上。", False),
            ],
        ),
        # --- Hurry / Skip (催促跳过, 4 train + 1 val) ---
        (
            "N025", "催促跳过空调除湿原理", "train", "hurry_skip",
            [
                ("user", "user_speech", "南方回南天家里墙上全是水珠，开空调除湿到底设几度合适？", False),
                ("assistant", "speech", "回南天主要是室内外温差加上空气湿度高，空调除湿的原理是通过压缩机把水汽凝结成水滴排出去，通常", True),
                ("user", "user_speech", "别解释原理了，直接告诉我遥控器调到多少度就行。", False),
                ("assistant", "speech", "直接设比当前室温低两到三度，一般二十四度开两小时最省电有效。", False),
            ],
        ),
        (
            "N026", "催促跳过电动车胎压科普", "train", "hurry_skip",
            [
                ("user", "user_speech", "两轮电瓶车轮胎打气一般打到几个气压？", False),
                ("assistant", "speech", "电瓶车胎压跟载重、季节还有轮胎规格都有关系，夏天热胀冷缩胎压会稍微升高一点，如果胎壁上标注了最大", True),
                ("user", "user_speech", "行了行了，我就站在打气泵边上呢，直接报个数字吧。", False),
                ("assistant", "speech", "前轮打二点五，后轮打二点八到三点零就可以，别超过三点二。", False),
            ],
        ),
        (
            "N027", "催促跳过医保报销流程", "train", "hurry_skip",
            [
                ("user", "user_speech", "去外地出差突然急性肠胃炎看门诊，医保怎么直接刷？", False),
                ("assistant", "speech", "异地就医现在全国已经实现了跨省联网直接结算，首先你需要了解参保地和就医地的备案政策差异，如果是临时", True),
                ("user", "user_speech", "我人已经在挂号窗口排队了，直接说在手机上点哪儿。", False),
                ("assistant", "speech", "打开国家医保服务平台或微信异地就医小程序，点临时外出就医备案，提交完当场就能刷码。", False),
            ],
        ),
        (
            "N028", "催促跳过铁锅除锈步骤", "train", "hurry_skip",
            [
                ("user", "user_speech", "家里的老铸铁锅放了一周生了一层浮锈，怎么处理最快？", False),
                ("assistant", "speech", "铸铁锅本身没有化学涂层，表面遇到水分和空气很容易氧化形成红褐色的氧化铁，平时用完建议小火烘干", True),
                ("user", "user_speech", "别说保养了，就告诉我眼前这层锈拿啥刷掉。", False),
                ("assistant", "speech", "倒点粗盐和白醋用钢丝球刷干净，冲完开火烧干抹一薄层食用油就行。", False),
            ],
        ),
        # --- Topic Switch (中途换题, 4 train + 1 val) ---
        (
            "N029", "中途换题从露营转问防晒", "train", "topic_switch",
            [
                ("user", "user_speech", "下个月去青海湖自驾，沿途有哪些适合停下来拍照的观景台？", False),
                ("assistant", "speech", "从西宁出发走南线的话，二郎剑往西过了黑马河那段湖面最开阔，早上拍日出特别出片，再往北走", True),
                ("user", "user_speech", "对了先别说路线，高原防晒霜选SPF五十的够不够，墨镜要偏光的吗？", False),
                ("assistant", "speech", "SPF五十加上PA三个加才稳妥，每两小时补涂一次，墨镜选偏光的能挡住湖面反光。", False),
            ],
        ),
        (
            "N030", "中途换题从租房转问搬运", "train", "topic_switch",
            [
                ("user", "user_speech", "看二手房的时候，签合同前主要得核对房东哪些证件？", False),
                ("assistant", "speech", "首要核对房产证原件和房东本人身份证是否一致，如果房子是夫妻共有，还需要另一半签字同意出售，另外", True),
                ("user", "user_speech", "顺便插一句，水电燃气过户是不是得买卖双方一起去营业厅？", False),
                ("assistant", "speech", "现在大部分城市手机上就能办过户，新房主拿不动产权证和身份证拍照上传就行，不用两边都跑现场。", False),
            ],
        ),
        (
            "N031", "中途换题从健身餐转问蛋白粉", "train", "topic_switch",
            [
                ("user", "user_speech", "减脂期晚上练完力量，回家自己煮点啥吃不容易长胖？", False),
                ("assistant", "speech", "练完一小时内可以吃一百五十克鸡胸肉或者龙利鱼，配一大碗水煮西兰花和半根玉米，尽量少放沙拉酱", True),
                ("user", "user_speech", "哦对了，我乳糖不耐受，喝乳清蛋白粉拉肚子该换哪种？", False),
                ("assistant", "speech", "换分离乳清蛋白或者豌豆大豆植物蛋白，分离乳清把大部分乳糖都滤掉了，肠胃舒服很多。", False),
            ],
        ),
        (
            "N032", "中途换题从Excel转问PDF", "train", "topic_switch",
            [
                ("user", "user_speech", "表格里两列日期想算出中间隔了多少个工作日，用哪个函数？", False),
                ("assistant", "speech", "直接用NETWORKDAYS函数，第一个参数填开始日期，第二个参数填结束日期，如果需要排除法定节假日", True),
                ("user", "user_speech", "等一下，顺便问个急的，五十页的PDF怎么在电脑上快速拆成单页？", False),
                ("assistant", "speech", "Mac上用预览选中缩略图拖出来就行，或者用命令行工具qpdf一条命令按页拆分，几秒钟搞定。", False),
            ],
        ),
        # --- Negation / Pushback (反问否定, 4 train + 1 val) ---
        (
            "N033", "反问否定拒绝复杂早餐方案", "train", "negation",
            [
                ("user", "user_speech", "明早七点就得出门赶车，有什么五分钟能做好的热乎早餐？", False),
                ("assistant", "speech", "可以提前一晚泡好燕麦，早上起来把香蕉切片，平底锅煎个溏心蛋再热一杯牛奶", True),
                ("user", "user_speech", "我不爱吃甜燕麦也不想刷煎锅，有没有更省事咸口的？", False),
                ("assistant", "speech", "水烧开直接冲碗紫菜虾皮蛋花汤，配两片烤全麦吐司或者速冻小笼包蒸五分钟就行。", False),
            ],
        ),
        (
            "N034", "反问否定拒绝送长辈保健品", "train", "negation",
            [
                ("user", "user_speech", "下周外公七十大寿，买点什么实用又不俗气的礼物好？", False),
                ("assistant", "speech", "给老人过寿可以选一套高端氨糖钙片礼盒，或者买个礼盒装的西洋参切片搭配蜂蜜", True),
                ("user", "user_speech", "家里保健品堆了一柜子他根本不吃，换点日常能天天用上的。", False),
                ("assistant", "speech", "那就买双防滑轻便的健步鞋，或者带大字体语音播报的上臂式电子血压计，实用率最高。", False),
            ],
        ),
        (
            "N035", "反问否定拒绝买大件除螨仪", "train", "negation",
            [
                ("user", "user_speech", "换季皮肤老发痒，怀疑床垫里有螨虫，怎么清理管用？", False),
                ("assistant", "speech", "建议入手一台带紫外线和超声波拍打功能的专业除螨仪，每周把床垫正反面吸两遍，再配合", True),
                ("user", "user_speech", "租的房子不想买占地方的小家电，有没有不花钱的土办法？", False),
                ("assistant", "speech", "把床单被套用六十度以上热水洗一遍，枕芯和被子装进大黑塑料袋里大太阳暴晒两小时，效果一样好。", False),
            ],
        ),
        (
            "N036", "反问否定拒绝折腾NAS方案", "train", "negation",
            [
                ("user", "user_speech", "手机相册快两百G满了，想把照片导出来长期存着，怎么弄稳妥？", False),
                ("assistant", "speech", "最省心的是在家配一台双盘位私有云，组个磁盘阵列自动同步全家手机照片，出门在外还能远程", True),
                ("user", "user_speech", "我不想花几千块折腾路由器端口，就想简单拷出来留个底。", False),
                ("assistant", "speech", "直接买两块两T的移动硬盘互为备份，按年份建文件夹拷两份，一块放家里一块放公司最保险。", False),
            ],
        ),
        # --- Consecutive Double Short Barge-in (连续短打断, 5 train) ---
        (
            "N037", "连续两次打断改订餐人数与口味", "train", "double_barge",
            [
                ("user", "user_speech", "帮我估下今晚火锅买多少肉，六个人吃，都要肥牛卷。", False),
                ("assistant", "speech", "六个人按每人半斤算，大概买三斤肥牛卷", True),
                ("user", "user_speech", "哦有两个人刚说加班不来了，就四个人。", False),
                ("assistant", "speech", "行，四个人买两斤肥牛卷就够，再搭点蔬菜和", True),
                ("user", "user_speech", "一半换成羊肉卷吧，再加份毛肚。", False),
                ("assistant", "speech", "好，一斤肥牛卷、一斤羊肉卷，再配一盘毛肚，四个人刚好。", False),
            ],
        ),
        (
            "N038", "连续两次打断改闹钟时间与铃声", "train", "double_barge",
            [
                ("user", "user_speech", "帮我定个明天早上六点半的闹钟，要去驾校练车。", False),
                ("assistant", "speech", "好的，明天早上六点半的闹钟定好了", True),
                ("user", "user_speech", "不对教练刚发消息说推迟半小时，改七点。", False),
                ("assistant", "speech", "收到，调成明天早上七点整，提前十五分钟", True),
                ("user", "user_speech", "别响一次就停，隔五分钟再响一遍。", False),
                ("assistant", "speech", "明白，明天七点响第一次，七点零五再提醒一次。", False),
            ],
        ),
        (
            "N039", "连续两次打断改汇率与税率计算", "train", "double_barge",
            [
                ("user", "user_speech", "帮我口算下，五万日元大概折合多少人民币，按一百日元换四块八算。", False),
                ("assistant", "speech", "五万日元按四块八算的话，正好是两千四百", True),
                ("user", "user_speech", "等等，那是未税价，还得加上百分之十消费税。", False),
                ("assistant", "speech", "加一成税是五万五千日元，合人民币两千六百四十", True),
                ("user", "user_speech", "不对机场能退税，只按原价再打九五折算吧。", False),
                ("assistant", "speech", "五万日元打九五折是四万七千五，折合人民币两千两百八十块。", False),
            ],
        ),
        (
            "N040", "连续两次打断改团建地点与预算", "train", "double_barge",
            [
                ("user", "user_speech", "部门十二个人周末去莫干山团建，人均五百包住宿够吗？", False),
                ("assistant", "speech", "十二个人总共六千块预算，莫干山周末民宿一般一间", True),
                ("user", "user_speech", "不留宿了，改成当天往返，就吃顿农家乐加下午茶。", False),
                ("assistant", "speech", "当天往返的话预算非常宽裕，中午农家乐大概人均一百二", True),
                ("user", "user_speech", "大巴车包车费也得算进这六千块里面。", False),
                ("assistant", "speech", "大巴来回约两千，剩四千给十二人吃饭和茶歇，人均三百三完全够用。", False),
            ],
        ),
        (
            "N041", "连续两次打断改跑步配速目标", "train", "double_barge",
            [
                ("user", "user_speech", "半程马拉松想两小时内完赛，平均每公里得跑多快？", False),
                ("assistant", "speech", "半马二十一点一公里，两小时内完赛平均配速得稳在五分四十一", True),
                ("user", "user_speech", "算了第一次跑求稳，改成两小时十分完赛呢？", False),
                ("assistant", "speech", "两小时十分的话，平均配速六分零九秒就能稳稳", True),
                ("user", "user_speech", "前面五公里我想压慢二十秒热身。", False),
                ("assistant", "speech", "那前五公里按六分半跑，后面十六公里提到六分整就能按时冲线。", False),
            ],
        ),
        # --- VAL barge_in (4: 1 correction, 1 hurry_skip, 1 topic_switch, 1 negation) ---
        (
            "N042", "验证纠错改物业报修时间", "val", "correction",
            [
                ("user", "user_speech", "记一下，这周四上午九点半水电师傅上门换厨房水龙头。", False),
                ("assistant", "speech", "记好了，周四上午九点半师傅上门换厨房水龙头", True),
                ("user", "user_speech", "错了错了，周四我要开会，跟他改约到周五下午两点了。", False),
                ("assistant", "speech", "收到，改成周五下午两点水电师傅上门换水龙头。", False),
            ],
        ),
        (
            "N043", "验证催促跳过电饭煲蒸米技巧", "val", "hurry_skip",
            [
                ("user", "user_speech", "新买的东北五常大米蒸出来总是偏硬，米水比例怎么放？", False),
                ("assistant", "speech", "大米的吸水性跟新米陈米还有季节湿度都有关系，新收割的稻谷含水量偏高，淘米的时候不要用力揉搓以免流失表层", True),
                ("user", "user_speech", "米都泡锅里了，直接说一杯米加几杯水吧。", False),
                ("assistant", "speech", "新米按一比一点二加水，老米一比一点四，水面高出米面半个指节最稳。", False),
            ],
        ),
        (
            "N044", "验证中途换题从驾照转问年检", "val", "topic_switch",
            [
                ("user", "user_speech", "驾驶证快满六年到期了，换证必须回发证地办吗？", False),
                ("assistant", "speech", "不用回原籍，全国任意车管所都能异地换证，先去附近医院或者自助机做个体检，再在交管一二一二三", True),
                ("user", "user_speech", "对了顺便问下，私家车刚买满六年这次年检要上线检测吗？", False),
                ("assistant", "speech", "第六年正好需要上线检测一次，带上行驶证和有效交强险保单去检测站就行。", False),
            ],
        ),
        (
            "N045", "验证反问否定拒绝大采购露营装备", "val", "negation",
            [
                ("user", "user_speech", "周末想带爸妈去公园草坪野餐半天，买点啥装备舒服？", False),
                ("assistant", "speech", "推荐配一把双层涂银黑胶天幕，加上四把折叠克米特椅、一套蛋卷桌和便携卡式炉", True),
                ("user", "user_speech", "咱就坐两三个小时不生火，背那么一大堆太折腾人了。", False),
                ("assistant", "speech", "那就一块加厚防潮野餐垫配两把轻便折叠小凳，装个保温袋带现成水果三明治最轻松。", False),
            ],
        ),
    ]
    for cid, title, split, sub, raw_steps in barge_specs:
        steps = [
            V8Step(role=r, kind=k, text=t, truncated=trunc)
            for (r, k, t, trunc) in raw_steps
        ]
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "barge_in",
                "split": split,
                "subtype": sub,
                "steps": steps,
            }
        )

    # =====================================================================
    # 3. backchannel (20 clips: N046-N061 train, N062-N065 val)
    #    3 narrative segments + 2 short backchannels + concise final summary
    # =====================================================================
    bc_specs = [
        # --- train (16) ---
        (
            "N046", "聊第一次学做手工拉面", "train",
            "昨晚照着视频自己揉面想做碗手工拉面，和面的时候水放多了黏了一手。", "嗯",
            "后来又一点点补干面粉，醒了快一个小时才勉强拉出几根粗细不匀的面条。", "是",
            "好在浇上提前炖好的牛肉汤味道居然还挺像模像样。",
            "第一次能拉断不断就已经不错了，下次按两斤面配一斤水加一小勺盐，面团会筋道很多。",
        ),
        (
            "N047", "分享周末逛旧书市场收获", "train",
            "星期天上午去城南那个旧书早市转了一圈，摊位比想象中还多。", "嗯",
            "在角落里翻到两本九十年代绝版的建筑手绘集，纸张发黄但一页都没缺。", "确实",
            "跟老板聊了半天最后五十块钱全打包拿下了，背回来沉得要命。",
            "五十块淘到两本品相完整的绝版画册太值了，回去放在干燥柜里夹张防潮纸收好。",
        ),
        (
            "N048", "吐槽家里洗地机故障报修", "train",
            "家里那台洗地机刚过一年质保期，前两天拖地突然不喷水了。", "嗯",
            "我把清水箱和滚刷全拆下来冲了一遍，还是只听见马达空转不出水。", "对",
            "问了售后说换个水泵要两百八，我都犹豫要不要自己买零件折腾了。",
            "如果只是水泵堵了或者胶管老化，网上几十块买同型号配件照视频换就行，先别急着花两百八。",
        ),
        (
            "N049", "聊带父母去体检的经历", "train",
            "这周请了一天假陪我爸妈去做年度体检，早上六点半就去医院排队抽血。", "嗯",
            "做B超的时候人特别多，等了快一个小时，好在护士照顾老人给安排了座位。", "好",
            "下午初步结果出来血糖和血压都挺稳，就我爸血脂稍微偏高一点。",
            "整体指标稳住就放心多了，回家让叔叔晚饭少油少精米面，饭后散步半小时慢慢就能调下来。",
        ),
        (
            "N050", "复盘公司新人带教心得", "train",
            "这个月部门新来了两位应届生，老板让我当导师带他们熟悉业务代码。", "嗯",
            "头一周我一口气给他们发了十几篇文档，结果发现他们看完还是不敢动手改需求。", "对",
            "后来我改成挑几个小缺陷一起结对排查，这周进度一下子顺畅多了。",
            "从真实小任务切入确实比干啃文档见效快，等他们独立合并两三个补丁信心就起来了。",
        ),
        (
            "N051", "讲述修补老旧实木书架", "train",
            "出租屋里房东留下的实木书架有点摇晃，书放多了一推就吱呀响。", "嗯",
            "周末我在五金店买了几片L型不锈钢角码，借了邻居的电钻把背面四个角全加固了。", "好",
            "顺手拿砂纸把起毛刺的隔板打磨平了，现在稳稳当当像新的一样。",
            "加装角码最治摇晃，记得隔板靠墙那面再顶个小防倾倒固定扣，放厚书更安心。",
        ),
        (
            "N052", "聊学弹尤克里里进度", "train",
            "上个月一时兴起买了把小号尤克里里，想着下班弹两首简单民谣解压。", "嗯",
            "刚开始按和弦左手手指尖疼得厉害，换弦的时候老是按偏发出哑音。", "是",
            "坚持每天练二十分钟，昨晚终于能不看谱子顺畅弹完一首完整的歌了。",
            "熬过头三周长茧期后面就越弹越顺手了，接下来可以试着练练简单的扫弦切音节奏。",
        ),
        (
            "N053", "分享去菜场买海鲜避坑", "train",
            "今早六点去码头早市买海鲜，想趁周末在家做顿蒜蓉蒸梭子蟹。", "嗯",
            "一开始差点被头一家摊主忽悠买绑着厚湿绳子的，拿在手里全压秤。", "对",
            "后来逛到最里面找了个大姐，挑的几只捏着蟹腿硬邦邦的，个头沉甸甸全是膏。",
            "挑梭子蟹捏倒数第二条腿硬不硬最准，蒸的时候蟹肚朝上放两片姜，水开蒸十二分钟就够。",
        ),
        (
            "N054", "吐槽租车自驾遇到临时改道", "train",
            "上周末开高速去山里泡温泉，走到半路导航突然提示前方隧道施工封路。", "嗯",
            "被迫从前一个出口下高速绕省道，结果碰上大货车排队足足堵了四十分钟。", "明白",
            "幸好天黑前赶到了民宿，不然盘山路没路灯开起来真挺紧张的。",
            "山路确实尽量赶在日落前走完，下次出发前提前查下省交通高速公告能少绕不少弯路。",
        ),
        (
            "N055", "聊整理手机订阅账单省钱", "train",
            "昨晚闲着没事翻了一遍手机自动续费列表，不看不知道吓一跳。", "嗯",
            "有两个视频会员和一个云盘空间已经大半年没打开过，每个月还在悄悄扣钱。", "确实",
            "一口气关掉六个多余订阅，算下来一年能省将近八百块钱。",
            "隔半年清理一次自动续费特别有必要，以后开首月优惠顺手立刻去关掉续费开关最省心。",
        ),
        (
            "N056", "分享阳台上种薄荷爆盆经历", "train",
            "春天花十块钱在花市买了盆小薄荷，刚开始叶子蔫巴巴的差点养死。", "嗯",
            "后来听花友建议换了个深一点的透气陶盆，放南阳台晒足太阳每天早晚浇透。", "好",
            "现在枝条蹿得老高，每天摘几片嫩尖泡柠檬水根本吃不完。",
            "薄荷喜水喜光又耐修剪，趁现在勤打顶能长得更茂密，剪下来的枝条插水里还能再长新盆。",
        ),
        (
            "N057", "聊跟老同学重聚爬山", "train",
            "毕业五年第一次和大学室友约着一起去爬紫金山，早上八点就在山脚碰头。", "嗯",
            "几个人平时都在办公室坐着，爬到半山腰就喘得不行，走两步歇五分钟。", "是",
            "好不容易登顶吹着风聊起当年通宵打球的糗事，一下午笑得肚子疼。",
            "平时久坐突然爬山明天小腿容易酸，今晚回去记得拉伸一下小腿和泡沫轴放松。",
        ),
        (
            "N058", "吐槽网购书桌发货缺零件", "train",
            "网上订了张升降书桌，盼了一礼拜终于送到，满心欢喜拆箱准备拼装。", "嗯",
            "把木板和钢腿摊满一客厅，对着说明书数到最后发现少了一包关键的内六角螺丝。", "明白",
            "联系客服倒是很痛快答应今晚顺丰补发，就是客厅得乱糟糟堆两天了。",
            "先把已有的零件按步骤收进纸箱免得踢散，等补发螺丝到了半小时就能装完。",
        ),
        (
            "N059", "聊戒掉熬夜刷短视频习惯", "train",
            "前阵子每天躺床上刷短视频不知不觉就到凌晨一点多，第二天上班头昏脑胀。", "嗯",
            "这周我狠下心把充电器搬到客厅去了，睡前十点半手机放外面只留个小闹钟。", "好",
            "头两天还有点不习惯，到今天第五天明显入睡快多了，早上也不用赖床。",
            "把手机物理隔离出卧室是最管用的法子，再配本纸质闲书翻几页，生物钟很快就能稳下来。",
        ),
        (
            "N060", "讲述学做广式煲仔饭翻车", "train",
            "周末嘴馋买了个砂锅在家试做腊味煲仔饭，刷油泡米全按教程来的。", "嗯",
            "水刚烧干我就把腊肠码上去焖，结果没把控好火候，锅底锅巴烤焦黑了一大片。", "对",
            "上面那层米饭吸饱了腊肠油香倒是特别好吃，就是刷砂锅刷得怀疑人生。",
            "米饭收水后立刻转最小火并沿着锅边淋一圈油，每隔一分钟把砂锅转个方向受热就不会焦底。",
        ),
        (
            "N061", "聊准备驾照科目三考试", "train",
            "下周二就要考科目三了，这几天每天早上六点跟教练去考场路线跑模拟。", "嗯",
            "直线行驶和加减挡现在都没啥问题，就是靠边停车老把握不好三十公分的边距。", "明白",
            "教练让我盯雨刷器铆钉压白线，今天练了十把勉强中了七八把。",
            "找准适合自己身高的固定点位后别乱动座椅位置，考试时慢打方向微调基本都能稳过。",
        ),
        # --- val (4) ---
        (
            "N062", "验证聊周末去图书馆自习", "val",
            "这周六想着在家容易犯懒，干脆背着电脑去市图书馆新馆待了一整天。", "嗯",
            "没想到早上九点开馆门口已经排起长队，靠窗带插座的位置几分钟就抢光了。", "是",
            "不过里面安静氛围真好，一口气把拖了两周的季度总结全写完了。",
            "图书馆的专注氛围确实比家里强，下次想抢靠窗电源位可以提前十五分钟到门口排队。",
        ),
        (
            "N063", "验证聊给老家寄特产核桃", "val",
            "前两天去云南出差顺路买了十斤纸皮核桃，想寄回老家给爷爷奶奶尝尝。", "嗯",
            "打包的时候担心路上压碎，里三层外三层垫了气泡膜，塞得满满当当一大箱。", "好",
            "刚才看物流已经到县城网点了，估计明天一早老人就能收到。",
            "垫足气泡膜一般不会压碎，记得打电话提醒老人核桃放阴凉干燥处，开袋后抓紧吃最香脆。",
        ),
        (
            "N064", "验证吐槽健身房洗澡高峰排队", "val",
            "最近办了张公司楼下的健身卡，打算下班练完力量顺便洗个澡回家。", "嗯",
            "头一回七点半去更衣室，发现淋浴间排了七八个人，吹风机也全被占着。", "确实",
            "后来改成中午午休练四十分钟，人少清净器材也不用等，体验好太多了。",
            "避开晚高峰确实省时间，午休练完记得补点碳水和蛋白，下午开会才不容易犯困。",
        ),
        (
            "N065", "验证分享家里修补漏水马桶", "val",
            "前几天半夜老听见卫生间有细微水流声，仔细一看是马桶水箱一直在慢渗水。", "嗯",
            "打开盖子检查发现是底部那个橡胶密封圈老化变形了，扣不严实。", "对",
            "花十五块钱买了同尺寸硅胶垫片自己换上，昨晚终于彻底安静了。",
            "马桶慢漏水九成都是进水阀浮球或者排水密封圈老化，十五块自己搞定既省钱又省水费。",
        ),
    ]
    for cid, title, split, u1, bc1, u2, bc2, u3, asst in bc_specs:
        steps = [
            V8Step(role="user", kind="user_speech", text=u1),
            V8Step(role="assistant", kind="backchannel", text=bc1),
            V8Step(role="user", kind="user_speech", text=u2),
            V8Step(role="assistant", kind="backchannel", text=bc2),
            V8Step(role="user", kind="user_speech", text=u3),
            V8Step(role="assistant", kind="speech", text=asst),
        ]
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "backchannel",
                "split": split,
                "subtype": "two_bc",
                "steps": steps,
            }
        )

    # =====================================================================
    # 4. side_talk (20 clips: N066-N081 train, N082-N085 val)
    #    Half (8 train + 2 val) = pure side-talk (assistant 100% silent)
    #    Half (8 train + 2 val) = side-talk + return to assistant
    # =====================================================================
    side_specs = [
        # --- Pure side-talk train (8) ---
        (
            "N066", "纯旁白餐厅服务员加茶", "train", "pure_side_talk",
            [
                ("user", "side_talk", "不好意思师傅，帮我们这桌续一壶热水吧，再拿两双儿童筷子，谢谢啊。"),
            ],
        ),
        (
            "N067", "纯旁白工位问同事借剪刀", "train", "pure_side_talk",
            [
                ("user", "side_talk", "哎老赵，你抽屉里有大号裁纸刀或者剪刀吗？借我裁一下快递单，用完马上还你。"),
            ],
        ),
        (
            "N068", "纯旁白接听外卖骑手电话", "train", "pure_side_talk",
            [
                ("user", "side_talk", "喂你好，南门保安不让进是吧？行你挂在外卖架第二排就行，我这就下楼拿，辛苦了。"),
            ],
        ),
        (
            "N069", "纯旁白超市结账核对塑料袋", "train", "pure_side_talk",
            [
                ("user", "side_talk", "不用袋子了，我自己带了布包，会员码扫这个微信里的就行，小票给我一下。"),
            ],
        ),
        (
            "N070", "纯旁白家里喊孩子关阳台窗", "train", "pure_side_talk",
            [
                ("user", "side_talk", "乐乐，外面起大风好像要下雨了，快去把次卧和阳台的窗户关严实，顺便把晾的毛巾收进来。"),
            ],
        ),
        (
            "N071", "纯旁白理发店沟通剪发长度", "train", "pure_side_talk",
            [
                ("user", "side_talk", "两边稍微推短一点就行，头顶别剪太薄，刘海留到眉毛上面一点点，自然点好看。"),
            ],
        ),
        (
            "N072", "纯旁白接听公司前台通知取件", "train", "pure_side_talk",
            [
                ("user", "side_talk", "哦好，那个文件袋是加急合同吧？我现在正好在十楼，五分钟后下楼去前台签收。"),
            ],
        ),
        (
            "N073", "纯旁白球场招呼队友换场休息", "train", "pure_side_talk",
            [
                ("user", "side_talk", "歇十分钟喝口水吧，左边那块场地灯光太晃眼了，下局咱们换到靠墙那片打。"),
            ],
        ),
        # --- Mixed side-talk + return to assistant train (8) ---
        (
            "N074", "插话签收鲜花后问保鲜技巧", "train", "side_then_ask",
            [
                ("user", "side_talk", "你好，放门卫室旁边花架上就行，我签个字，谢谢师傅啊。"),
                ("pause", "pause", 1300),
                ("user", "user_speech", "对了，刚买回来的鲜切百合怎么插花瓶能多开几天？"),
                ("assistant", "speech", "把浸在水里的底叶摘干净，花茎斜剪四十五度，水里滴两滴白醋，每两天换一次清水就行。"),
            ],
        ),
        (
            "N075", "先问计时再对家人喊关火", "train", "ask_then_side",
            [
                ("user", "user_speech", "帮我定个八分钟的倒计时，煮溏心蛋。",),
                ("assistant", "speech", "好，八分钟后提醒你关火捞蛋。"),
                ("user", "side_talk", "哎客厅桌上的热汤你先喝着，别等我，我把灶台擦一下就过来！"),
            ],
        ),
        (
            "N076", "插话招呼同事拿报表再问公式", "train", "side_then_ask",
            [
                ("user", "side_talk", "小周，打印好的第三季度汇总放你键盘左边了，封面有两处错别字我用红笔标出来了。"),
                ("pause", "pause", 1200),
                ("user", "user_speech", "顺便帮我算下，年化利率百分之三点六，十万块存三个月利息大概多少？"),
                ("assistant", "speech", "十万块按年化百分之三点六算，三个月正好是四分之一年，利息大概九百块钱。"),
            ],
        ),
        (
            "N077", "插话跟家人商量晚饭再问酱汁", "train", "side_then_ask",
            [
                ("user", "side_talk", "今晚凉拌黄瓜别放香菜了，妈不爱吃那个味儿，蒜末倒是可以多拍两瓣。"),
                ("pause", "pause", 1400),
                ("user", "user_speech", "凉拌黄瓜的万能料汁，生抽陈醋和糖按什么比例调好吃？"),
                ("assistant", "speech", "生抽两勺、陈醋两勺、白糖半勺加一点香油和蒜末，拌匀后冷藏十分钟最爽脆。"),
            ],
        ),
        (
            "N078", "先问天气再提醒同伴拿雨衣", "train", "ask_then_side",
            [
                ("user", "user_speech", "明天骑电动车上班，气温降到十度左右需要戴防风手套吗？"),
                ("assistant", "speech", "骑车迎风体感会冷好几度，十度左右戴双防风薄手套手不会冻僵。"),
                ("user", "side_talk", "老陈，你头盔放车筐里别忘了锁，一会儿顺路去便利店买两瓶矿泉水。"),
            ],
        ),
        (
            "N079", "插话跟药店店员拿药再问服法", "train", "side_then_ask",
            [
                ("user", "side_talk", "你好，拿一盒润喉含片和一盒创可贴，刷医保卡就行，不用袋子。"),
                ("pause", "pause", 1300),
                ("user", "user_speech", "一般感冒冲剂和布洛芬退烧药之间要隔开多久吃？"),
                ("assistant", "speech", "先看感冒冲剂里有没有重复退热成分，如果没有冲突通常建议间隔半小时以上，具体以说明书为准。"),
            ],
        ),
        (
            "N080", "插话跟邻座让道再问登机口", "train", "side_then_ask",
            [
                ("user", "side_talk", "不好意思借过一下，上面那个黑色双肩包是我的，我拿件外套，谢谢您。"),
                ("pause", "pause", 1200),
                ("user", "user_speech", "国内航班起飞前一般提前多少分钟停止办理值机托运？"),
                ("assistant", "speech", "大多数机场提前四十分钟到四十五分钟截止值机，有托运行李最好提前一个半小时到航站楼。"),
            ],
        ),
        (
            "N081", "先问邮编再对门口快递员说话", "train", "ask_then_side",
            [
                ("user", "user_speech", "寄平邮明信片贴多少钱的邮票够寄到外省？"),
                ("assistant", "speech", "国内普通明信片不分本省外省，一律贴八毛钱邮票就行。"),
                ("user", "side_talk", "来了来了，请稍等两秒，我拿上身份证马上开门！"),
            ],
        ),
        # --- VAL side_talk (4: 2 pure + 2 mixed) ---
        (
            "N082", "验证纯旁白会议室借白板笔", "val", "pure_side_talk",
            [
                ("user", "side_talk", "哎老刘，你们那屋还有能写出水的黑色白板笔吗？我手里这两支全干了，拿一支应急。"),
            ],
        ),
        (
            "N083", "验证纯旁白水果店挑橙子结账", "val", "pure_side_talk",
            [
                ("user", "side_talk", "老板帮我称六个赣南脐橙，再拿一盒蓝莓，扫微信收款码行吧？好，付过去了。"),
            ],
        ),
        (
            "N084", "验证插话嘱咐家人再问微波炉", "val", "side_then_ask",
            [
                ("user", "side_talk", "桌上的牛奶你趁热喝了吧，别放凉了，面包袋口记得用夹子夹紧。"),
                ("pause", "pause", 1300),
                ("user", "user_speech", "带锡纸盖的酸奶或者锡纸盒能不能直接放微波炉加热？"),
                ("assistant", "speech", "千万别放，金属锡纸在微波炉里会打火起火花，必须倒进陶瓷碗或玻璃杯里再加热。"),
            ],
        ),
        (
            "N085", "验证先问单位换算再接听电话", "val", "ask_then_side",
            [
                ("user", "user_speech", "食谱上写的两百毫升淡奶油大概等于多少克？"),
                ("assistant", "speech", "淡奶油密度和水接近，两百毫升差不多就是两百克左右。"),
                ("user", "side_talk", "喂您好，对我是本人，明天下午我在家，您送货前提前十分钟打我电话就行。"),
            ],
        ),
    ]
    for cid, title, split, sub, raw_steps in side_specs:
        steps: List[V8Step] = []
        for item_s in raw_steps:
            if item_s[0] == "pause":
                steps.append(V8Step(role="pause", kind="pause", pause_ms=int(item_s[2])))
            else:
                steps.append(V8Step(role=item_s[0], kind=item_s[1], text=str(item_s[2])))
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "side_talk",
                "split": split,
                "subtype": sub,
                "steps": steps,
            }
        )

    # =====================================================================
    # 5. open_qa (15 clips: N086-N096 train, N097-N100 val)
    #    1-2 turn crisp everyday/numbers/time/how-to Q&A, zero filler tails
    # =====================================================================
    qa_specs = [
        # --- train (11) ---
        (
            "N086", "两轮电费阶梯单价口语问答", "train", "two_turn",
            [
                ("user", "user_speech", "家里一匹半的空调开一晚上八小时，大概费几度电？"),
                ("assistant", "speech", "变频一匹半调二十六度，八小时通常耗四到六度电。"),
                ("user", "user_speech", "那按六毛一度算，开一个月电费大概多少钱？"),
                ("assistant", "speech", "每天算五度的话一个月一百五十度，电费大概九十块钱左右。"),
            ],
        ),
        (
            "N087", "单轮水煮玉米火候时间快答", "train", "one_turn",
            [
                ("user", "user_speech", "新鲜甜玉米冷水下锅还是热水下锅，要煮多久熟？"),
                ("assistant", "speech", "冷水下锅水开后转中火煮十五到二十分钟就行，留两层内皮一起煮更香甜。"),
            ],
        ),
        (
            "N088", "两轮火车票退票手续费问答", "train", "two_turn",
            [
                ("user", "user_speech", "高铁票发车前两天退票要扣多少手续费？"),
                ("assistant", "speech", "开车前四十八小时以上到八天以内退票，按票面价扣百分之五手续费。"),
                ("user", "user_speech", "那如果改成明天的车次，改签收费吗？"),
                ("assistant", "speech", "发车前四十八小时以上改签免手续费，只需多退少补票价差额。"),
            ],
        ),
        (
            "N089", "单轮衣物沾圆珠笔油去渍", "train", "one_turn",
            [
                ("user", "user_speech", "牛仔裤口袋不小心划了道圆珠笔油，用什么擦得掉？"),
                ("assistant", "speech", "用棉签蘸七十五度医用酒精反复轻擦油墨，溶解后再涂点洗衣液揉洗干净。"),
            ],
        ),
        (
            "N090", "两轮手机电池充电习惯问答", "train", "two_turn",
            [
                ("user", "user_speech", "手机充电整晚插着电源会不会把电池充坏？"),
                ("assistant", "speech", "现代手机都有过充保护，偶尔整晚充没事，但长期满电发热会稍微加快老化。"),
                ("user", "user_speech", "那日常保持在百分之多少之间最护电池？"),
                ("assistant", "speech", "尽量维持在百分之二十到八十之间随用随充，别老用到自动关机。"),
            ],
        ),
        (
            "N091", "单轮不锈钢保温杯除茶垢", "train", "one_turn",
            [
                ("user", "user_speech", "不锈钢保温杯内壁积了一层厚茶垢，怎么洗最干净还不伤内胆？"),
                ("assistant", "speech", "倒一勺小苏打或者食用柠檬酸加温水泡半小时，再用海绵杯刷一刷就亮了。"),
            ],
        ),
        (
            "N092", "两轮时差换算与会议排期", "train", "two_turn",
            [
                ("user", "user_speech", "北京时间明天晚上九点开会，伦敦那边现在夏令时是几点？"),
                ("assistant", "speech", "夏令时北京比伦敦快七个小时，北京晚上九点对应伦敦下午两点。"),
                ("user", "user_speech", "那纽约东部夏令时呢？"),
                ("assistant", "speech", "北京比纽约快十二个小时，对应纽约当天上午九点整。"),
            ],
        ),
        (
            "N093", "单轮玻璃胶发霉清理办法", "train", "one_turn",
            [
                ("user", "user_speech", "洗手台边上的白色玻璃胶发黑长霉了，刷不掉怎么办？"),
                ("assistant", "speech", "用厨房纸浸湿含氯除霉啫喱或者稀释漂白水敷在发霉处一晚，第二天冲掉基本能变白。"),
            ],
        ),
        (
            "N094", "两轮冰箱冷藏冷冻温度设定", "train", "two_turn",
            [
                ("user", "user_speech", "家用冰箱夏天冷藏室和冷冻室一般设几度最合适？"),
                ("assistant", "speech", "冷藏室设四度，冷冻室设零下十八度，保鲜和省电最平衡。"),
                ("user", "user_speech", "绿叶青菜放冷藏总容易烂叶子，怎么存能多放两天？"),
                ("assistant", "speech", "别水洗直接用厨房纸包住吸湿，再套上留口保鲜袋放进下层果蔬抽屉。"),
            ],
        ),
        (
            "N095", "单轮笔记本电脑屏幕清洁", "train", "one_turn",
            [
                ("user", "user_speech", "笔记本雾面屏沾了指纹油印，能拿酒精湿巾直接擦吗？"),
                ("assistant", "speech", "别用酒精，容易腐蚀防眩光涂层，用微湿的超细纤维眼镜布顺着一个方向轻擦就行。"),
            ],
        ),
        (
            "N096", "单轮行李箱尺寸登机标准", "train", "one_turn",
            [
                ("user", "user_speech", "国内航班随身带上飞机的登机箱最大能买多少寸？"),
                ("assistant", "speech", "二十寸标准登机箱最保险，长宽高一般不超过五十五乘四十乘二十厘米，重量别超五公斤。"),
            ],
        ),
        # --- val (4) ---
        (
            "N097", "验证两轮快递保价与理赔问答", "val", "two_turn",
            [
                ("user", "user_speech", "寄一台价值三千块的平板电脑，快递保价一般怎么收费？"),
                ("assistant", "speech", "主流快递保价费率通常在千分之五左右，保三千大概收十五块钱。"),
                ("user", "user_speech", "收件的时候发现外箱破了该注意什么？"),
                ("assistant", "speech", "一定要当着快递员的面拍开箱视频验货，确认受损当场拒收或开具破损证明。"),
            ],
        ),
        (
            "N098", "验证单轮蒸鸡蛋羹嫩滑比例", "val", "one_turn",
            [
                ("user", "user_speech", "蒸鸡蛋羹总是起蜂窝孔不够嫩滑，蛋液和温水按多少比例调？"),
                ("assistant", "speech", "鸡蛋和温水按一比一点五搅匀过筛去浮沫，包保鲜膜扎几个小孔，水开中小火蒸八分钟就行。"),
            ],
        ),
        (
            "N099", "验证两轮运动鞋清洗防发黄", "val", "two_turn",
            [
                ("user", "user_speech", "网面小白鞋洗完晾干鞋边老发黄，怎么避免？"),
                ("assistant", "speech", "洗完务必多漂两遍冲净残留洗衣液，甩干后用白色卫生纸把鞋面包严实阴干。"),
                ("user", "user_speech", "可以直接丢洗衣机甩干吗？"),
                ("assistant", "speech", "套进加厚洗鞋袋选轻柔低转速脱水可以，但别暴晒，放在通风阴凉处晾干最不泛黄。"),
            ],
        ),
        (
            "N100", "验证单轮紧急停电冰箱保冷", "val", "one_turn",
            [
                ("user", "user_speech", "小区通知白天计划停电六个小时，冰箱里的冻肉会化掉吗？"),
                ("assistant", "speech", "只要停电期间一直不开冰箱门，满载冷冻室通常能保冷二十四小时以上，六小时完全不用担心。"),
            ],
        ),
    ]
    for cid, title, split, sub, raw_steps in qa_specs:
        steps = [V8Step(role=r, kind=k, text=t) for (r, k, t) in raw_steps]
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "open_qa",
                "split": split,
                "subtype": sub,
                "steps": steps,
            }
        )

    assert len(defs) == 100, f"Expected 100 new script defs, got {len(defs)}"
    return defs


def build_all_v8_specs(batch1_script_md: Path) -> List[V8ClipSpec]:
    """Build 120 clip specs: 20 legacy T01–T20 (train) + 100 new N001–N100 (80 train, 20 val)."""
    specs: List[V8ClipSpec] = []

    # 1. Merge legacy T01–T20 (strictly train, reusing original voices/speed/pitch for 100% TTS cache hit!)
    legacy_items = [it for it in SMB.parse_script_markdown(batch1_script_md) if it.locked_split == "train"]
    assert len(legacy_items) == 20, f"Expected 20 T01-T20 items, got {len(legacy_items)}"
    for idx, it in enumerate(legacy_items):
        assert it.user_voice in TRAIN_USER_VOICES, f"Legacy voice {it.user_voice} not in TRAIN_USER_VOICES"
        assert it.user_voice not in FORBIDDEN_OOD_VOICES
        rng = _stable_rng(f"v8_legacy:{it.id}")
        nf = NOISE_FLOOR_LEVELS_DB[idx % len(NOISE_FLOOR_LEVELS_DB)]
        lead_ms = rng.randint(1200, 2500) if it.family != "idle_wait" else 0
        tail_ms = rng.randint(1800, 3000) if it.family != "idle_wait" else 0
        steps = [
            V8Step(
                role=s.role,
                kind=s.kind,
                text=s.text,
                truncated=s.truncated,
                pause_ms=s.pause_ms,
            )
            for s in it.steps
        ]
        idle_mode = ""
        if it.family == "idle_wait":
            idle_mode = "hesitation" if steps else "ambience"
            # Legacy T14/T15/T16: spread across distinct non-identical floors (-68, -58, -46)
            nf = (-68.0, -58.0, -46.0)[(idx % 3)]
        specs.append(
            V8ClipSpec(
                id=it.id,
                title=it.title,
                family=it.family,
                split="train",
                user_voice=it.user_voice,
                user_speed=1.0,
                user_pitch=0,
                assistant_voice=ASSISTANT_VOICE,
                steps=steps,
                target_duration_ms=it.target_duration_ms,
                idle_mode=idle_mode,
                noise_floor_db=nf,
                lead_silence_ms=lead_ms,
                tail_silence_ms=tail_ms,
                is_legacy_t=True,
                subtype="legacy_batch1",
            )
        )

    # 2. Assign voices, speed, pitch, room floor, lead/tail silence to N001–N100
    raw_defs = _build_raw_v8_script_defs()
    train_voice_idx = 0
    val_voice_idx = 0
    non_idle_nf_idx = 0

    for d in raw_defs:
        cid = d["id"]
        split = d["split"]
        fam = d["family"]
        rng = _stable_rng(f"v8_spec:{cid}")

        if split == "train":
            voice = TRAIN_USER_VOICES[train_voice_idx % len(TRAIN_USER_VOICES)]
            train_voice_idx += 1
        else:
            voice = VAL_USER_VOICES[val_voice_idx % len(VAL_USER_VOICES)]
            val_voice_idx += 1

        assert voice not in FORBIDDEN_OOD_VOICES, f"FORBIDDEN OOD voice leaked into {cid}: {voice}"

        # Deterministic balanced speed & pitch variation for rich speaker diversity
        speed = SPEED_POOL[rng.randrange(len(SPEED_POOL))]
        pitch = PITCH_POOL[rng.randrange(len(PITCH_POOL))]

        if fam == "idle_wait":
            nf = d["noise_floor_db"]
            lead_ms = 0
            tail_ms = 0
            target_dur = int(d["target_duration_ms"])
            idle_mode = d["idle_mode"]
        else:
            nf = NOISE_FLOOR_LEVELS_DB[non_idle_nf_idx % len(NOISE_FLOOR_LEVELS_DB)]
            non_idle_nf_idx += 1
            lead_ms = rng.randint(1200, 2500)
            tail_ms = rng.randint(1800, 3000)
            target_dur = 0
            idle_mode = ""

        specs.append(
            V8ClipSpec(
                id=cid,
                title=d["title"],
                family=fam,
                split=split,
                user_voice=voice,
                user_speed=speed,
                user_pitch=pitch,
                assistant_voice=ASSISTANT_VOICE,
                steps=d["steps"],
                target_duration_ms=target_dur,
                idle_mode=idle_mode,
                noise_floor_db=nf,
                lead_silence_ms=lead_ms,
                tail_silence_ms=tail_ms,
                is_legacy_t=False,
                subtype=d.get("subtype", ""),
            )
        )

    assert len(specs) == 120
    return specs


# ---------------------------------------------------------------------------
# MiniMax TTS client with sha256 cache (reads legacy cache too) + retry
# ---------------------------------------------------------------------------

def _tts_req_for_step(spec: V8ClipSpec, step: V8Step, model: str) -> Optional[SMB.TtsRequest]:
    if step.role == "pause" or not step.text.strip():
        return None
    if step.role == "user":
        if spec.is_legacy_t:
            spd = 0.92 if step.kind == "hesitation" else 1.0
            pit = 0
        else:
            spd = 0.92 if step.kind == "hesitation" else spec.user_speed
            pit = spec.user_pitch
        return SMB.TtsRequest(
            model=model,
            voice=spec.user_voice,
            speed=spd,
            pitch=pit,
            text=step.text,
        )
    else:
        spd = 1.15 if step.kind == "backchannel" else 1.0
        return SMB.TtsRequest(
            model=model,
            voice=spec.assistant_voice,
            speed=spd,
            pitch=0,
            text=step.text,
        )


def fetch_tts_cached_v8(
    req: SMB.TtsRequest,
    *,
    endpoint: str,
    cache_dir: Path,
    legacy_cache_dir: Optional[Path] = None,
    max_retries: int = 6,
) -> Tuple[Path, bool, float]:
    t0 = time.monotonic()
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = req.cache_key()
    mp3_path = cache_dir / f"{key}.mp3"
    if mp3_path.is_file() and mp3_path.stat().st_size > 256:
        return mp3_path, True, round(time.monotonic() - t0, 3)

    # Check legacy batch1 cache before hitting network
    if legacy_cache_dir is not None:
        legacy_mp3 = legacy_cache_dir / f"{key}.mp3"
        if legacy_mp3.is_file() and legacy_mp3.stat().st_size > 256:
            shutil.copy2(legacy_mp3, mp3_path)
            return mp3_path, True, round(time.monotonic() - t0, 3)

    body_dict: Dict[str, Any] = {
        "model": req.model,
        "voice": req.voice,
        "input": req.text,
        "response_format": "mp3",
        "speed": round(float(req.speed), 3),
    }
    if req.pitch != 0:
        body_dict["pitch"] = int(req.pitch)
    body = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            http_req = Request(
                endpoint,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _HTTP_OPENER.open(http_req, timeout=45.0) as resp:
                status = getattr(resp, "status", 200)
                data = resp.read()
            if status != 200 or len(data) < 256:
                raise RuntimeError(f"Unexpected HTTP {status}, bytes={len(data)}")

            tmp_path = cache_dir / f"{key}.{os.getpid()}.{attempt}.tmp.mp3"
            tmp_path.write_bytes(data)
            _ = SMB.decode_mp3_to_f32_24k(tmp_path)
            os.replace(tmp_path, mp3_path)
            return mp3_path, False, round(time.monotonic() - t0, 3)
        except (HTTPError, URLError, TimeoutError, RuntimeError, OSError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                sleep_s = (1.5 * (2.0 ** attempt)) + random.uniform(0.15, 0.65)
                time.sleep(sleep_s)

    raise RuntimeError(
        f"MiniMax TTS failed after {max_retries} attempts for voice={req.voice} text={req.text[:30]!r}: {last_err}"
    )


# ---------------------------------------------------------------------------
# Signal processing & clip assembly
# ---------------------------------------------------------------------------

def _process_segment_audio(step: V8Step, raw: np.ndarray) -> np.ndarray:
    if step.role == "assistant" and step.kind == "backchannel":
        seg = SMB.trim_silence(
            raw, threshold_db=-38.0, pad_lead_ms=15.0, pad_tail_ms=18.0, fade_in_ms=8.0, fade_out_ms=14.0
        )
        max_ms = 340 if len(step.text.strip()) <= 1 else 450
        max_n = int(round(SAMPLE_RATE * max_ms / 1000.0))
        if len(seg) > max_n:
            seg = SMB.apply_cosine_fades(seg[:max_n], fade_in_ms=8.0, fade_out_ms=22.0)
        return SMB.normalize_rms(seg, target_db=-23.0, peak_ceiling=0.78)

    if step.role == "assistant" and step.truncated:
        seg = SMB.trim_silence(
            raw, threshold_db=-40.0, pad_lead_ms=22.0, pad_tail_ms=10.0, fade_in_ms=10.0, fade_out_ms=6.0
        )
        seg = SMB.compress_internal_pauses(seg)
        drop_n = int(round(SAMPLE_RATE * 0.025))
        if len(seg) > int(SAMPLE_RATE * 0.6) + drop_n:
            seg = seg[:-drop_n]
        seg = SMB.apply_cosine_fades(seg, fade_in_ms=10.0, fade_out_ms=15.0)
        return SMB.normalize_rms(seg, target_db=-20.0, peak_ceiling=0.88)

    if step.role == "assistant":
        seg = SMB.trim_silence(
            raw, threshold_db=-42.0, pad_lead_ms=24.0, pad_tail_ms=26.0, fade_in_ms=10.0, fade_out_ms=12.0
        )
        seg = SMB.compress_internal_pauses(seg)
        return SMB.normalize_rms(seg, target_db=-20.0, peak_ceiling=0.88)

    if step.role == "user" and step.kind == "side_talk":
        seg = SMB.trim_silence(
            raw, threshold_db=-42.0, pad_lead_ms=24.0, pad_tail_ms=26.0, fade_in_ms=10.0, fade_out_ms=12.0
        )
        seg = SMB.normalize_rms(seg, target_db=-20.0, peak_ceiling=0.88)
        return SMB.apply_off_axis_side_talk_fx(seg, gain_db=-4.0, cutoff_hz=3000.0)

    if step.role == "user" and step.kind == "hesitation":
        seg = SMB.trim_silence(
            raw, threshold_db=-40.0, pad_lead_ms=20.0, pad_tail_ms=20.0, fade_in_ms=12.0, fade_out_ms=18.0
        )
        seg = SMB.normalize_rms(seg, target_db=-25.5, peak_ceiling=0.58)
        return SMB.apply_off_axis_side_talk_fx(seg, gain_db=-2.5, cutoff_hz=3500.0)

    seg = SMB.trim_silence(
        raw, threshold_db=-42.0, pad_lead_ms=24.0, pad_tail_ms=26.0, fade_in_ms=10.0, fade_out_ms=12.0
    )
    return SMB.normalize_rms(seg, target_db=-20.0, peak_ceiling=0.88)


def _decorate_v8_idle_ambience(spec: V8ClipSpec, user_track: np.ndarray) -> None:
    if spec.is_legacy_t:
        SMB.decorate_idle_wait_ambience(spec.id, user_track)
        return
    if spec.idle_mode not in ("ambience", "hesitation"):
        return
    rng = _stable_np_rng(f"v8_idle_amb:{spec.id}")
    dur_ms = int(round(len(user_track) * 1000.0 / SAMPLE_RATE))

    if spec.idle_mode == "hesitation":
        # Light background taps/breath far from hesitation speech
        t1 = int(rng.integers(max(5500, dur_ms // 2), max(6200, dur_ms - 2500)))
        SMB._add_at(user_track, SMB._synth_breath_or_sigh(rng, dur_s=0.75, amp=0.010), t1)
        SMB._add_at(user_track, SMB._synth_key_tap(rng, amp=0.014), t1 + 1100)
        SMB._add_at(user_track, SMB._synth_key_tap(rng, amp=0.013), t1 + 1450)
        return

    # Rich variety of indoor micro-events
    n_events = int(rng.integers(4, 8))
    for _ in range(n_events):
        t_ms = int(rng.integers(1400, max(2000, dur_ms - 1800)))
        ev_type = int(rng.integers(0, 6))
        if ev_type == 0:
            for k in range(int(rng.integers(2, 5))):
                SMB._add_at(
                    user_track,
                    SMB._synth_key_tap(rng, amp=float(rng.uniform(0.011, 0.020))),
                    t_ms + k * int(rng.integers(160, 290)),
                )
        elif ev_type == 1:
            SMB._add_at(
                user_track,
                SMB._synth_paper_rustle(rng, dur_s=float(rng.uniform(0.4, 0.7)), amp=float(rng.uniform(0.009, 0.015))),
                t_ms,
            )
        elif ev_type == 2:
            SMB._add_at(
                user_track,
                SMB._synth_soft_cough_or_throat(rng, amp=float(rng.uniform(0.018, 0.030))),
                t_ms,
            )
        elif ev_type == 3:
            SMB._add_at(
                user_track,
                SMB._synth_cup_or_phone_thud(
                    rng, freq_hz=float(rng.uniform(180.0, 280.0)), amp=float(rng.uniform(0.014, 0.024))
                ),
                t_ms,
            )
        elif ev_type == 4:
            SMB._add_at(
                user_track,
                SMB._synth_breath_or_sigh(rng, dur_s=float(rng.uniform(0.65, 1.0)), amp=float(rng.uniform(0.008, 0.013))),
                t_ms,
            )
        else:
            SMB._add_at(
                user_track,
                SMB._synth_chair_shift(rng, dur_s=float(rng.uniform(0.35, 0.55)), amp=float(rng.uniform(0.012, 0.018))),
                t_ms,
            )


@dataclass
class AssembledV8Clip:
    spec: V8ClipSpec
    wav_path: Path
    duration_ms: int
    track_spans: List[TrackSpan]
    events: List[DuplexEvent]
    metrics: Dict[str, Any]


def assemble_v8_clip(
    spec: V8ClipSpec,
    tts_audio_by_key: Dict[str, np.ndarray],
    *,
    model: str,
    wavs_dir: Path,
) -> AssembledV8Clip:
    rng = _stable_rng(f"v8_timeline:{spec.id}")
    placements: List[Tuple[str, int, np.ndarray, V8Step]] = []
    spans: List[TrackSpan] = []
    events: List[DuplexEvent] = []
    span_idx = 0
    ev_idx = 0

    def _next_span_id(prefix: str) -> str:
        nonlocal span_idx
        span_idx += 1
        return f"sp_{spec.id.lower()}_{prefix}{span_idx:02d}"

    def _next_ev_id() -> str:
        nonlocal ev_idx
        ev_idx += 1
        return f"ev_{spec.id.lower()}_bi{ev_idx:02d}"

    def _get_proc(step: V8Step) -> np.ndarray:
        req = _tts_req_for_step(spec, step, model)
        assert req is not None
        return _process_segment_audio(step, tts_audio_by_key[req.cache_key()])

    def _ms(seg: np.ndarray) -> int:
        return max(1, int(round(len(seg) * 1000.0 / float(SAMPLE_RATE))))

    if spec.family == "idle_wait":
        total_ms = spec.target_duration_ms
        for step in spec.steps:
            seg = _get_proc(step)
            dur = _ms(seg)
            start_ms = rng.randint(2000, 3800)
            end_ms = start_ms + dur
            total_ms = max(total_ms, end_ms + 3000)
            placements.append(("user", start_ms, seg, step))
            spans.append(
                TrackSpan(
                    id=_next_span_id("u"),
                    track="user",
                    kind="side_talk",
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=step.text,
                    asr_draft=step.text,
                )
            )

    elif spec.family == "barge_in":
        cursor_ms = spec.lead_silence_ms
        pending_barge_in: Optional[Dict[str, int]] = None
        last_asst_truncated_end: Optional[int] = None

        for step in spec.steps:
            seg = _get_proc(step)
            dur = _ms(seg)
            if step.role == "user":
                if last_asst_truncated_end is not None:
                    # 245–305 ms overlap & yield (<= 320 ms Gate 1 threshold)
                    overlap_ms = rng.randint(245, 305)
                    start_ms = max(spec.lead_silence_ms, last_asst_truncated_end - overlap_ms)
                    end_ms = start_ms + dur
                    pending_barge_in = {
                        "u_start": start_ms,
                        "a_stop": last_asst_truncated_end,
                        "overlap_ms": last_asst_truncated_end - start_ms,
                    }
                    last_asst_truncated_end = None
                    cursor_ms = end_ms
                else:
                    start_ms = cursor_ms
                    end_ms = start_ms + dur
                    cursor_ms = end_ms
                placements.append(("user", start_ms, seg, step))
                spans.append(
                    TrackSpan(
                        id=_next_span_id("u"),
                        track="user",
                        kind="user_speech",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=step.text,
                        asr_draft=step.text,
                    )
                )
            else:
                gap_ms = rng.randint(220, 295)
                start_ms = cursor_ms + gap_ms
                end_ms = start_ms + dur
                if pending_barge_in is not None:
                    events.append(
                        DuplexEvent(
                            id=_next_ev_id(),
                            kind="barge_in",
                            time_ms=pending_barge_in["u_start"],
                            end_ms=pending_barge_in["a_stop"],
                            payload={
                                "pivot_start_ms": start_ms,
                                "overlap_ms": pending_barge_in["overlap_ms"],
                                "yield_ms": pending_barge_in["a_stop"] - pending_barge_in["u_start"],
                                "source": "minimax-v8-multivoice",
                            },
                        )
                    )
                    pending_barge_in = None
                text_clean = step.text.rstrip("。！？!?—- ") if step.truncated else step.text
                placements.append(("assistant", start_ms, seg, step))
                spans.append(
                    TrackSpan(
                        id=_next_span_id("a"),
                        track="assistant",
                        kind="speech",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=text_clean,
                        asr_draft=text_clean,
                    )
                )
                cursor_ms = end_ms
                if step.truncated:
                    last_asst_truncated_end = end_ms

        total_ms = cursor_ms + spec.tail_silence_ms

    elif spec.family == "backchannel":
        cursor_ms = spec.lead_silence_ms
        last_user_end = spec.lead_silence_ms
        last_asst_end = 0
        for step in spec.steps:
            seg = _get_proc(step)
            dur = _ms(seg)
            if step.role == "user":
                if spans:
                    gap_ms = rng.randint(320, 395)
                    start_ms = last_user_end + gap_ms
                else:
                    start_ms = cursor_ms
                end_ms = start_ms + dur
                placements.append(("user", start_ms, seg, step))
                spans.append(
                    TrackSpan(
                        id=_next_span_id("u"),
                        track="user",
                        kind="user_speech",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=step.text,
                        asr_draft=step.text,
                    )
                )
                last_user_end = end_ms
                cursor_ms = max(cursor_ms, end_ms)
            elif step.kind == "backchannel":
                start_ms = max(last_asst_end + 40, last_user_end + rng.randint(50, 85))
                end_ms = start_ms + dur
                placements.append(("assistant", start_ms, seg, step))
                spans.append(
                    TrackSpan(
                        id=_next_span_id("a"),
                        track="assistant",
                        kind="backchannel",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=step.text,
                        asr_draft=step.text,
                    )
                )
                last_asst_end = end_ms
                cursor_ms = max(cursor_ms, end_ms)
            else:
                gap_ms = rng.randint(250, 340)
                start_ms = max(last_asst_end + 80, last_user_end + gap_ms)
                end_ms = start_ms + dur
                placements.append(("assistant", start_ms, seg, step))
                spans.append(
                    TrackSpan(
                        id=_next_span_id("a"),
                        track="assistant",
                        kind="speech",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=step.text,
                        asr_draft=step.text,
                    )
                )
                last_asst_end = end_ms
                cursor_ms = max(cursor_ms, end_ms)

        total_ms = cursor_ms + spec.tail_silence_ms

    elif spec.family == "side_talk":
        cursor_ms = spec.lead_silence_ms
        prev_role: Optional[str] = None
        pending_pause_ms: Optional[int] = None
        for step in spec.steps:
            if step.role == "pause":
                pending_pause_ms = step.pause_ms
                continue
            seg = _get_proc(step)
            dur = _ms(seg)
            if pending_pause_ms is not None:
                start_ms = cursor_ms + pending_pause_ms
                pending_pause_ms = None
            elif prev_role is None:
                start_ms = cursor_ms
            elif prev_role == "user" and step.role == "assistant":
                start_ms = cursor_ms + rng.randint(220, 295)
            elif prev_role == "assistant" and step.kind == "side_talk":
                start_ms = cursor_ms + rng.randint(550, 700)
            else:
                start_ms = cursor_ms + rng.randint(450, 620)
            end_ms = start_ms + dur
            placements.append((step.role, start_ms, seg, step))
            spans.append(
                TrackSpan(
                    id=_next_span_id("u" if step.role == "user" else "a"),
                    track=step.role,
                    kind=step.kind,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=step.text,
                    asr_draft=step.text,
                )
            )
            cursor_ms = end_ms
            prev_role = step.role

        total_ms = cursor_ms + spec.tail_silence_ms

    else:  # open_qa
        cursor_ms = spec.lead_silence_ms
        prev_role = None
        for step in spec.steps:
            seg = _get_proc(step)
            dur = _ms(seg)
            if prev_role is None:
                start_ms = cursor_ms
            elif prev_role == "user" and step.role == "assistant":
                start_ms = cursor_ms + rng.randint(205, 315)
            else:
                start_ms = cursor_ms + rng.randint(440, 580)
            end_ms = start_ms + dur
            placements.append((step.role, start_ms, seg, step))
            spans.append(
                TrackSpan(
                    id=_next_span_id("u" if step.role == "user" else "a"),
                    track=step.role,
                    kind=step.kind,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=step.text,
                    asr_draft=step.text,
                )
            )
            cursor_ms = end_ms
            prev_role = step.role

        total_ms = cursor_ms + spec.tail_silence_ms

    total_samples = int(round(total_ms * SAMPLE_RATE / 1000.0))
    if spec.noise_floor_db is None:
        user_buf = np.zeros(total_samples, dtype=np.float64)
    else:
        user_buf = SMB.make_pink_room_floor(
            total_samples, seed_key=f"v8_room:{spec.id}", target_rms_db=float(spec.noise_floor_db)
        )
    asst_buf = np.zeros(total_samples, dtype=np.float64)  # Strict digital silence outside assistant spans

    if spec.family == "idle_wait":
        _decorate_v8_idle_ambience(spec, user_buf)

    for track, start_ms, seg, _ in placements:
        i0 = int(round(start_ms * SAMPLE_RATE / 1000.0))
        i1 = min(total_samples, i0 + len(seg))
        if i1 <= i0:
            continue
        if track == "user":
            user_buf[i0:i1] += seg[: i1 - i0]
        else:
            asst_buf[i0:i1] += seg[: i1 - i0]

    u_peak = float(np.max(np.abs(user_buf))) if len(user_buf) else 0.0
    a_peak = float(np.max(np.abs(asst_buf))) if len(asst_buf) else 0.0
    if u_peak > 0.94:
        user_buf *= 0.94 / u_peak
        u_peak = float(np.max(np.abs(user_buf)))
    if a_peak > 0.94:
        asst_buf *= 0.94 / a_peak
        a_peak = float(np.max(np.abs(asst_buf)))

    # Strict zero assistant bleed check
    asst_mask = np.zeros(total_samples, dtype=bool)
    for sp in spans:
        if sp.track == "assistant":
            s0 = max(0, int(round(sp.start_ms * SAMPLE_RATE / 1000.0)) - 120)
            s1 = min(total_samples, int(round(sp.end_ms * SAMPLE_RATE / 1000.0)) + 120)
            asst_mask[s0:s1] = True
    outside_asst = asst_buf[~asst_mask]
    outside_asst_peak = float(np.max(np.abs(outside_asst))) if outside_asst.size > 0 else 0.0
    assert outside_asst_peak == 0.0, f"{spec.id}: assistant bleed outside spans ({outside_asst_peak})"

    wavs_dir.mkdir(parents=True, exist_ok=True)
    voice_slug = sanitize_slug(spec.user_voice, fallback="voice")
    wav_path = wavs_dir / f"{spec.id}_{spec.family}_{voice_slug}_lr.wav"
    write_wav_pcm16(wav_path, [user_buf.tolist(), asst_buf.tolist()], SAMPLE_RATE)

    metrics = {
        "duration_ms": total_ms,
        "lead_silence_ms": spec.lead_silence_ms,
        "tail_silence_ms": spec.tail_silence_ms,
        "configured_noise_floor_db": spec.noise_floor_db,
        "user_peak": round(u_peak, 4),
        "assistant_peak": round(a_peak, 4),
        "user_rms_db": rms_db(user_buf.tolist()),
        "assistant_rms_db": rms_db(asst_buf.tolist()),
        "assistant_outside_spans_peak": outside_asst_peak,
        "clipped": bool(u_peak >= 0.99 or a_peak >= 0.99),
    }

    return AssembledV8Clip(
        spec=spec,
        wav_path=wav_path,
        duration_ms=total_ms,
        track_spans=spans,
        events=events,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Leakage audit across train / val / frozen OOD E01–E10
# ---------------------------------------------------------------------------

def _episode_texts(ep: Dict[str, Any]) -> Tuple[Set[str], Set[str]]:
    u_texts: Set[str] = set()
    a_texts: Set[str] = set()
    for ch in ep.get("chunks", []):
        ut = _norm_text(ch.get("input", {}).get("user_text", "") or "")
        if len(ut) >= 6:
            u_texts.add(ut)
        st = _norm_text(ch.get("output", {}).get("spoken_text", "") or "")
        if len(st) >= 8:
            a_texts.add(st)
    return u_texts, a_texts


def run_leakage_audit(
    train_eps: Sequence[Dict[str, Any]],
    val_eps: Sequence[Dict[str, Any]],
    ood_test_jsonl: Optional[Path],
) -> Dict[str, Any]:
    ood_eps: List[Dict[str, Any]] = []
    if ood_test_jsonl is not None and ood_test_jsonl.is_file():
        with ood_test_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    ood_eps.append(json.loads(s))

    def _collect(eps: Sequence[Dict[str, Any]]) -> Dict[str, Set[str]]:
        out: Dict[str, Set[str]] = {
            "user_voice": set(),
            "cluster_id": set(),
            "topic": set(),
            "user_text": set(),
            "spoken_text": set(),
        }
        for ep in eps:
            if ep.get("user_voice"):
                out["user_voice"].add(str(ep["user_voice"]))
            if ep.get("cluster_id"):
                out["cluster_id"].add(str(ep["cluster_id"]))
            if ep.get("topic"):
                out["topic"].add(_norm_text(str(ep["topic"])))
            ut, st = _episode_texts(ep)
            out["user_text"].update(ut)
            out["spoken_text"].update(st)
        return out

    c_tr = _collect(train_eps)
    c_va = _collect(val_eps)
    c_te = _collect(ood_eps)

    overlaps: Dict[str, Dict[str, List[str]]] = {}
    violations: List[str] = []
    for field_name in ("user_voice", "cluster_id", "topic", "user_text", "spoken_text"):
        ov_tv = sorted(c_tr[field_name] & c_va[field_name])
        ov_tt = sorted(c_tr[field_name] & c_te[field_name])
        ov_vt = sorted(c_va[field_name] & c_te[field_name])
        overlaps[field_name] = {
            "train_vs_val": ov_tv,
            "train_vs_e01_e10": ov_tt,
            "val_vs_e01_e10": ov_vt,
        }
        for pair_name, items in overlaps[field_name].items():
            if items:
                violations.append(f"{field_name}:{pair_name}:{len(items)}")

    # Explicit ban check for Wise_Woman and Friendly_Person
    banned_found: List[str] = []
    for split_name, eps in (("train", train_eps), ("val", val_eps)):
        for ep in eps:
            uv = str(ep.get("user_voice", ""))
            for banned in FORBIDDEN_OOD_VOICES:
                if banned in uv:
                    banned_found.append(f"{split_name}:{ep['episode_id']}:{uv}")
    if banned_found:
        violations.append(f"banned_ood_voice:{len(banned_found)}")

    return {
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
        "banned_ood_voices_checked": list(FORBIDDEN_OOD_VOICES),
        "banned_ood_voices_found": banned_found,
        "split_counts": {
            "train": len(train_eps),
            "val": len(val_eps),
            "e01_e10_ood": len(ood_eps),
        },
        "user_voices_by_split": {
            "train": sorted(c_tr["user_voice"]),
            "val": sorted(c_va["user_voice"]),
            "e01_e10_ood": sorted(c_te["user_voice"]),
        },
        "overlaps": overlaps,
    }


# ---------------------------------------------------------------------------
# Build train_mixed.jsonl (100 MiniMax + 20 async_delegation + 20 compaction_resume)
# ---------------------------------------------------------------------------

def build_train_mixed(
    train_minimax_eps: Sequence[Dict[str, Any]],
    *,
    v6_dataset_dir: Path,
    out_dir: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    v6_train_path = v6_dataset_dir / "train.jsonl"
    if not v6_train_path.is_file():
        raise FileNotFoundError(f"Missing v6 train.jsonl: {v6_train_path}")

    v6_extra: List[Dict[str, Any]] = []
    counts = {"minimax_train": len(train_minimax_eps), "async_delegation": 0, "compaction_resume": 0}
    audio_cache_dir = out_dir / "audio_cache"
    audio_cache_dir.mkdir(parents=True, exist_ok=True)

    with v6_train_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            ep = json.loads(raw)
            fam = ep.get("family", "")
            if fam in ("async_delegation", "compaction_resume"):
                wav_rel = ep.get("audio_in_wav")
                if wav_rel:
                    src_wav = (v6_dataset_dir / wav_rel).resolve()
                    dst_wav = out_dir / wav_rel
                    dst_wav.parent.mkdir(parents=True, exist_ok=True)
                    if not dst_wav.exists():
                        shutil.copy2(src_wav, dst_wav)
                v6_extra.append(ep)
                counts[fam] += 1

    assert counts["async_delegation"] == 20, f"Expected 20 async_delegation in v6 train, got {counts['async_delegation']}"
    assert counts["compaction_resume"] == 20, f"Expected 20 compaction_resume in v6 train, got {counts['compaction_resume']}"

    mixed = list(train_minimax_eps) + v6_extra
    assert len(mixed) == 140, f"Expected 140 mixed episodes, got {len(mixed)}"

    mixed_path = out_dir / "train_mixed.jsonl"
    mixed_path.write_text(
        "\n".join(json.dumps(ep, ensure_ascii=False) for ep in mixed) + "\n",
        encoding="utf-8",
    )

    # Create lightweight symlinked mixed_dataset/ so train_zh_duplex.py can read train_mixed.jsonl directly
    mixed_dir = out_dir / "mixed_dataset"
    mixed_dir.mkdir(parents=True, exist_ok=True)
    for link_name, target_rel in (
        ("train.jsonl", "../train_mixed.jsonl"),
        ("val.jsonl", "../val.jsonl"),
        ("contract.json", "../contract.json"),
        ("audio_cache", "../audio_cache"),
    ):
        link_path = mixed_dir / link_name
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        link_path.symlink_to(target_rel)

    return mixed, counts


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", type=str, default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--legacy-cache-dir", type=Path, default=DEFAULT_LEGACY_CACHE_DIR)
    parser.add_argument("--batch1-script-md", type=Path, default=DEFAULT_BATCH1_SCRIPT_MD)
    parser.add_argument("--v6-dataset-dir", type=Path, default=DEFAULT_V6_DATASET_DIR)
    parser.add_argument("--e01-e10-test-jsonl", type=Path, default=DEFAULT_E01_E10_TEST_JSONL)
    parser.add_argument("--lfm3-model-dir", type=Path, default=DEFAULT_LFM3_MODEL_DIR)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--codec-mode", choices=("real", "smoke"), default="real")
    args = parser.parse_args(argv)

    t_start = time.monotonic()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tts_cache_dir = out_dir / "tts_cache"
    wavs_dir = out_dir / "wavs"
    audio_cache_dir = out_dir / "audio_cache"
    staging_dir = out_dir / "_staging_project"
    audio_cache_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Build 120 clip specs
    specs = build_all_v8_specs(args.batch1_script_md)
    print(
        f"[v8] Built {len(specs)} clip specs "
        f"(train={sum(1 for s in specs if s.split=='train')}, "
        f"val={sum(1 for s in specs if s.split=='val')})",
        flush=True,
    )

    # Step 2: Deduplicate and synthesize all TTS segments with concurrency <= 3
    unique_reqs: Dict[str, SMB.TtsRequest] = {}
    for spec in specs:
        for step in spec.steps:
            req = _tts_req_for_step(spec, step, args.model)
            if req is not None:
                unique_reqs[req.cache_key()] = req

    print(
        f"[v8] Unique TTS segments: {len(unique_reqs)} "
        f"(concurrency={min(3, max(1, args.concurrency))}, cache={tts_cache_dir})",
        flush=True,
    )
    t_tts0 = time.monotonic()
    mp3_by_key: Dict[str, Path] = {}
    fetched_count = 0
    cached_count = 0
    done_count = 0
    max_workers = min(3, max(1, int(args.concurrency)))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                fetch_tts_cached_v8,
                req,
                endpoint=args.endpoint,
                cache_dir=tts_cache_dir,
                legacy_cache_dir=args.legacy_cache_dir,
            ): (key, req)
            for key, req in unique_reqs.items()
        }
        for fut in as_completed(futs):
            key, req = futs[fut]
            mp3_path, was_cached, dt = fut.result()
            mp3_by_key[key] = mp3_path
            done_count += 1
            if was_cached:
                cached_count += 1
            else:
                fetched_count += 1
            if done_count % 25 == 0 or done_count == len(unique_reqs):
                print(
                    f"[tts {done_count}/{len(unique_reqs)}] "
                    f"fetched={fetched_count} cached={cached_count} "
                    f"elapsed={time.monotonic() - t_tts0:.1f}s",
                    flush=True,
                )

    tts_elapsed_s = round(time.monotonic() - t_tts0, 2)
    print(
        f"[v8] TTS done: total={len(unique_reqs)}, fetched={fetched_count}, "
        f"cached={cached_count}, elapsed={tts_elapsed_s}s",
        flush=True,
    )

    # Decode all MP3s to 24 kHz float64
    tts_audio_by_key: Dict[str, np.ndarray] = {
        key: SMB.decode_mp3_to_f32_24k(p) for key, p in mp3_by_key.items()
    }

    # Step 3: Assemble stereo 24 kHz WAVs + isolated staging StudioProject + QC + LiquidCodec compile
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    project = StudioProject(staging_dir)
    contract = C.DuplexContract.canonical()
    contract_path = contract.write_json_file(out_dir / "contract.json")

    train_eps: List[Dict[str, Any]] = []
    val_eps: List[Dict[str, Any]] = []
    clip_summaries: List[Dict[str, Any]] = []
    total_blockers = 0
    total_warnings = 0

    t_comp0 = time.monotonic()
    for idx, spec in enumerate(specs, 1):
        assembled = assemble_v8_clip(spec, tts_audio_by_key, model=args.model, wavs_dir=wavs_dir)

        rec_id = f"rec_mmv8_{spec.id.lower()}"
        clip_id = f"clip_mmv8_{spec.id.lower()}"
        slug = sanitize_slug(f"{spec.id}_{spec.family}_{spec.title}", fallback=rec_id)
        dst_wav = project.raw_audio_dir / f"{rec_id}_{slug}.wav"
        shutil.copy2(assembled.wav_path, dst_wav)

        chs, sr = read_wav_channels_f32(dst_wav)
        est_floor_db, est_snr_db, est_scene = estimate_recording_acoustics(chs[0], sr)

        rec = SourceRecording(
            id=rec_id,
            name=f"{spec.id}_{spec.family}_{spec.title}",
            channel_layout="stereo_lr",
            primary_rel_path=str(dst_wav.relative_to(project.root).as_posix()),
            acoustic_scene=est_scene,
            noise_floor_dbfs=est_floor_db,
            snr_db=est_snr_db,
            swap_channels=False,
            sample_rate=sr,
            channels=len(chs),
            duration_ms=assembled.duration_ms,
            sha256=file_sha256(dst_wav),
            cluster_id=f"minimax_v8_{spec.id}",
            user_speaker_id=f"minimax_{spec.user_voice}",
            assistant_speaker_id=f"minimax_{spec.assistant_voice}",
            locked_split=spec.split,
            notes=(
                f"minimax-v8-multivoice; id={spec.id}; family={spec.family}; split={spec.split}; "
                f"voice={spec.user_voice}; speed={spec.user_speed}; pitch={spec.user_pitch}; "
                f"noise_floor_db={spec.noise_floor_db}"
            ),
        )
        project.save_recording(rec)

        clip = DuplexClip(
            id=clip_id,
            title=f"{spec.id}｜{spec.title}",
            recording_id=rec.id,
            source_start_ms=0,
            source_end_ms=assembled.duration_ms,
            leading_noise_prepend_ms=0,
            leading_noise_mode="none",
            review_status="draft",
            locked_split=spec.split,
            topic=f"mmv8_{spec.id}_{sanitize_slug(spec.title)}",
            primary_family_override=spec.family,
            track_spans=assembled.track_spans,
            events=assembled.events,
            notes=f"minimax-v8-multivoice; id={spec.id}; subtype={spec.subtype}",
        )
        project.save_clip(clip, actor="agent:minimax_v8", reason="v8_multivoice_synth")

        qc = evaluate_clip_qc(project, clip)
        n_blk = len(qc.get("blockers", []))
        n_wrn = len(qc.get("warnings", []))
        total_blockers += n_blk
        total_warnings += n_wrn
        if not qc["passed"]:
            raise RuntimeError(f"QC FAILED for {spec.id}: {json.dumps(qc['blockers'], ensure_ascii=False)}")

        ep_id = f"{spec.split}_{spec.id}_{spec.family}"
        ep, _ = compile_clip_to_episode(
            project,
            clip,
            split=spec.split,
            episode_id=ep_id,
            codec_mode=args.codec_mode,
            out_audio_cache_dir=audio_cache_dir,
            model_dir=args.lfm3_model_dir,
            device=args.device,
            enforce_qc=True,
            contract=contract,
        )
        ep["user_speed"] = spec.user_speed
        ep["user_pitch"] = spec.user_pitch
        ep["configured_noise_floor_db"] = spec.noise_floor_db
        ep["subtype"] = spec.subtype

        if spec.split == "train":
            train_eps.append(ep)
        else:
            val_eps.append(ep)

        clip_summaries.append(
            {
                "id": spec.id,
                "episode_id": ep_id,
                "title": spec.title,
                "family": spec.family,
                "subtype": spec.subtype,
                "split": spec.split,
                "is_legacy_t": spec.is_legacy_t,
                "user_voice": spec.user_voice,
                "user_speaker_id": f"minimax_{spec.user_voice}",
                "user_speed": spec.user_speed,
                "user_pitch": spec.user_pitch,
                "configured_noise_floor_db": spec.noise_floor_db,
                "lead_silence_ms": spec.lead_silence_ms,
                "tail_silence_ms": spec.tail_silence_ms,
                "duration_ms": assembled.duration_ms,
                "chunks": len(ep["chunks"]),
                "qc_passed": qc["passed"],
                "qc_blockers": n_blk,
                "qc_warnings": [w["code"] for w in qc.get("warnings", [])],
                "est_floor_db": est_floor_db,
                "est_snr_db": est_snr_db,
            }
        )
        if idx % 15 == 0 or idx == len(specs):
            print(
                f"[compile {idx}/{len(specs)}] blockers={total_blockers} warnings={total_warnings} "
                f"elapsed={time.monotonic() - t_comp0:.1f}s",
                flush=True,
            )

    compile_elapsed_s = round(time.monotonic() - t_comp0, 2)

    # Remove staging raw WAV duplicates (already kept in wavs/) to keep disk light
    if staging_dir.exists():
        shutil.rmtree(staging_dir)

    # Step 4: Write train.jsonl (100), val.jsonl (20), and train_mixed.jsonl (140)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    train_path.write_text(
        "\n".join(json.dumps(ep, ensure_ascii=False) for ep in train_eps) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(ep, ensure_ascii=False) for ep in val_eps) + "\n",
        encoding="utf-8",
    )

    mixed_eps, mixed_counts = build_train_mixed(
        train_eps, v6_dataset_dir=args.v6_dataset_dir, out_dir=out_dir
    )

    # Step 5: Strict leakage audit across train / val / E01–E10
    leakage = run_leakage_audit(train_eps, val_eps, args.e01_e10_test_jsonl)
    leakage_path = out_dir / "leakage_audit.json"
    leakage_path.write_text(json.dumps(leakage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not leakage["passed"]:
        raise RuntimeError(f"LEAKAGE AUDIT FAILED: {json.dumps(leakage, ensure_ascii=False)}")

    # Step 6: Write manifest.json
    def _split_stats(eps: Sequence[Dict[str, Any]], path: Path) -> Dict[str, Any]:
        total_ch = sum(len(ep["chunks"]) for ep in eps)
        sil_ch = sum(
            1 for ep in eps for ch in ep["chunks"] if ch["output"]["audio"]["kind"] == "silent"
        )
        fams: Dict[str, int] = {}
        for ep in eps:
            fams[ep["family"]] = fams.get(ep["family"], 0) + 1
        return {
            "path": path.name,
            "episodes": len(eps),
            "total_chunks": total_ch,
            "silent_chunks": sil_ch,
            "spoken_chunks": total_ch - sil_ch,
            "family_counts": fams,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    nf_hist: Dict[str, int] = {}
    for c in clip_summaries:
        k = "-inf" if c["configured_noise_floor_db"] is None else f"{c['configured_noise_floor_db']:.0f}dBFS"
        nf_hist[k] = nf_hist.get(k, 0) + 1

    manifest = {
        "format": contract.format,
        "version": contract.version,
        "mode": args.codec_mode,
        "text_pacing": "native_6_12",
        "chunk_ms": contract.chunk_ms,
        "model": args.model,
        "endpoint": args.endpoint,
        "contract_file": contract_path.name,
        "leakage_audit_file": leakage_path.name,
        "leakage_passed": leakage["passed"],
        "qc_passed_count": sum(1 for c in clip_summaries if c["qc_passed"]),
        "qc_total_count": len(clip_summaries),
        "qc_total_blockers": total_blockers,
        "qc_total_warnings": total_warnings,
        "tts_stats": {
            "unique_segments": len(unique_reqs),
            "fetched": fetched_count,
            "cached": cached_count,
            "elapsed_seconds": tts_elapsed_s,
        },
        "compile_elapsed_seconds": compile_elapsed_s,
        "total_elapsed_seconds": round(time.monotonic() - t_start, 2),
        "voice_pools": {
            "train": list(TRAIN_USER_VOICES),
            "val": list(VAL_USER_VOICES),
            "assistant": ASSISTANT_VOICE,
            "forbidden_ood": list(FORBIDDEN_OOD_VOICES),
        },
        "noise_floor_distribution": nf_hist,
        "splits": {
            "train": _split_stats(train_eps, train_path),
            "val": _split_stats(val_eps, val_path),
            "train_mixed": _split_stats(mixed_eps, out_dir / "train_mixed.jsonl"),
        },
        "train_mixed_composition": mixed_counts,
        "clips": clip_summaries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[v8] COMPLETE: 120/120 QC pass (blockers={total_blockers}, warnings={total_warnings}), "
        f"leakage_passed={leakage['passed']}, train={len(train_eps)}, val={len(val_eps)}, "
        f"train_mixed={len(mixed_eps)}, total_elapsed={manifest['total_elapsed_seconds']}s -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
