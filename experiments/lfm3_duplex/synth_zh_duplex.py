#!/usr/bin/env python3
"""Zero-leakage deterministic Chinese 160 ms full-duplex corpus builder (ADR-0017 Phase 1).

Generates strictly disjoint `train` / `val` / `test` JSONL splits covering all 5 ADR-0017
Chinese full-duplex interaction families:
  1. `backchannel`: continuous user speech + brief assistant backchannel + immediate yield
  2. `barge_in`: assistant speaking mid-sentence + user cut-in -> yield within 1-2 chunks (<= 320 ms)
  3. `side_talk`: bystander / ambient speech not directed at assistant -> strict `<|duplex_silent|>`
  4. `async_delegation`: non-blocking `ToolCall` / `BackendDelegation` while speaking +
     asynchronous `Partial` and `Final` `ExternalPayload` arrivals woven into spoken Chinese
  5. `compaction_resume`: folded `CompactedSegment` text prefix + active 160 ms audio/text tail

Modes:
  - `--mode smoke` (default): deterministic synthetic 16 kHz PCM & 12-codebook `SpeechFrame`s,
    zero external weights, runs in < 1s.
  - `--mode real`: pluggable TTS + `LiquidCodec` 12.5 Hz hooks with cached WAV/codebook manifest
    and IEEE-float-safe RIFF WAV reading (`soundfile` or pure-Python RIFF parser; never stdlib `wave`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import (
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_IN_SAMPLES_PER_CHUNK,
    AUDIO_OUT_FRAMES_PER_CHUNK,
    CHUNK_MS,
    DEFAULT_CODEBOOK_SIZE,
    AudioOutput,
    BackgroundAction,
    CompactedSegment,
    DuplexChunk,
    DuplexContract,
    DuplexControlTokens,
    ExternalPayload,
    InputSlot,
    OutputSlot,
    PayloadSource,
    PayloadStatus,
    SpeechFrame,
    render_episode_control_sequence,
    validate_audio_in_pcm,
)

FAMILIES: Tuple[str, ...] = (
    "backchannel",
    "barge_in",
    "side_talk",
    "async_delegation",
    "compaction_resume",
    "idle_wait",
    "open_qa",
)

SPLITS: Tuple[str, ...] = ("train", "val", "test")

# Universal 1-4 char Chinese backchannels are allowed as shared atomic feedback tokens,
# while every episode's user narrative, topic, cluster_id, and substantive turn remain 100% disjoint.
UNIVERSAL_BACKCHANNELS = frozenset({"嗯", "对", "明白", "好，你继续", "收到", "了解"})


def read_wav_mono_f32(path: Union[str, Path]) -> Tuple[List[float], int]:
    """Read PCM-16 / PCM-24 / PCM-32 or 32-bit IEEE float WAV safely (no stdlib `wave`).

    Uses `soundfile` when installed; falls back to a minimal pure-Python RIFF/WAVE parser
    that handles both format tag 1 (integer PCM) and format tag 3 (IEEE float32/float64).
    """
    p = Path(path)
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        return [float(x) for x in mono.tolist()], int(sr)
    except ImportError:
        pass

    raw = p.read_bytes()
    if len(raw) < 12 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"not a valid RIFF/WAVE file: {p}")

    pos = 12
    audio_format = None
    channels = None
    sample_rate = None
    bits_per_sample = None
    pcm_bytes = None

    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
        body_start = pos + 8
        body_end = body_start + chunk_size
        if body_end > len(raw):
            raise ValueError(f"truncated WAV chunk {chunk_id!r} in {p}")
        if chunk_id == b"fmt ":
            if chunk_size < 16:
                raise ValueError(f"invalid fmt chunk size {chunk_size} in {p}")
            audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", raw, body_start
            )
            if audio_format == 0xFFFE and chunk_size >= 40:
                subformat = struct.unpack_from("<H", raw, body_start + 24)[0]
                audio_format = subformat
        elif chunk_id == b"data":
            pcm_bytes = raw[body_start:body_end]
        pos = body_end + (chunk_size & 1)

    if audio_format is None or channels is None or sample_rate is None or bits_per_sample is None or pcm_bytes is None:
        raise ValueError(f"missing fmt or data chunk in WAV file: {p}")

    if audio_format == 3 and bits_per_sample == 32:
        count = len(pcm_bytes) // 4
        vals = list(struct.unpack_from(f"<{count}f", pcm_bytes, 0))
    elif audio_format == 3 and bits_per_sample == 64:
        count = len(pcm_bytes) // 8
        vals = [float(v) for v in struct.unpack_from(f"<{count}d", pcm_bytes, 0)]
    elif audio_format == 1 and bits_per_sample == 16:
        count = len(pcm_bytes) // 2
        vals = [v / 32768.0 for v in struct.unpack_from(f"<{count}h", pcm_bytes, 0)]
    elif audio_format == 1 and bits_per_sample == 32:
        count = len(pcm_bytes) // 4
        vals = [v / 2147483648.0 for v in struct.unpack_from(f"<{count}i", pcm_bytes, 0)]
    else:
        raise ValueError(
            f"unsupported WAV format tag={audio_format} bits_per_sample={bits_per_sample} in {p}"
        )

    if channels == 1:
        mono_vals = vals
    else:
        frames = len(vals) // channels
        mono_vals = [
            sum(vals[i * channels : (i + 1) * channels]) / float(channels) for i in range(frames)
        ]
    return mono_vals, int(sample_rate)


def write_wav_ieee_f32(path: Union[str, Path], samples: Sequence[float], sample_rate: int = AUDIO_IN_SAMPLE_RATE) -> Path:
    """Write a mono 32-bit IEEE float WAV file (format tag 3) using pure Python."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    data = struct.pack(f"<{n}f", *[float(x) for x in samples])
    fmt = struct.pack("<HHIIHH", 3, 1, int(sample_rate), int(sample_rate) * 4, 4, 32)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    header = b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    out.write_bytes(header + body)
    return out


def write_wav_pcm16(
    path: Union[str, Path],
    samples: Sequence[float],
    sample_rate: int = AUDIO_IN_SAMPLE_RATE,
    *,
    channels: int = 1,
) -> Path:
    """Write a browser-native 16-bit integer PCM WAV file (format tag 1) using pure Python.

    For `channels == 2`, `samples` is interleaved `[L0, R0, L1, R1, ...]`.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ch = max(1, int(channels))
    sr = int(sample_rate)
    ints = [max(-32768, min(32767, int(round(float(x) * 32767.0)))) for x in samples]
    data = struct.pack(f"<{len(ints)}h", *ints)
    block_align = ch * 2
    byte_rate = sr * block_align
    fmt = struct.pack("<HHIIHH", 1, ch, sr, byte_rate, block_align, 16)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    header = b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    out.write_bytes(header + body)
    return out


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def synthesize_chunk_pcm_16k(seed: int, *, active_speech: bool, ambient_only: bool = False) -> Tuple[List[float], float]:
    """Generate deterministic 160 ms (2,560 samples @ 16 kHz) mono PCM and its RMS in dBFS."""
    freq_base = 155.0 + (seed % 110)
    harmonic = freq_base * 2.15
    amp = 0.22 if active_speech else (0.09 if ambient_only else 0.0025)
    phase = (seed % 360) * math.pi / 180.0
    samples: List[float] = []
    sq_sum = 0.0
    for i in range(AUDIO_IN_SAMPLES_PER_CHUNK):
        t = i / float(AUDIO_IN_SAMPLE_RATE)
        env = 0.65 + 0.35 * math.sin(2.0 * math.pi * 6.25 * t + phase)
        val = amp * env * (
            0.7 * math.sin(2.0 * math.pi * freq_base * t + phase)
            + 0.3 * math.sin(2.0 * math.pi * harmonic * t)
        )
        samples.append(val)
        sq_sum += val * val
    validate_audio_in_pcm(samples)
    rms = math.sqrt(max(sq_sum / float(AUDIO_IN_SAMPLES_PER_CHUNK), 1e-12))
    rms_db = round(20.0 * math.log10(rms), 2)
    return samples, rms_db


def _audio_in_tokens_for(seed: int, active_speech: bool, ambient_only: bool = False) -> List[int]:
    # Distinct token ranges for active user speech, ambient side-talk, and quiet room floor
    if active_speech:
        base = 256
    elif ambient_only:
        base = 128
    else:
        base = 0
    t0 = base + ((seed * 13 + 5) % 120)
    t1 = base + ((seed * 29 + 11) % 120)
    return [int(t0), int(t1)]


def _spoken_frames_for(seed: int, codebook_size: int = DEFAULT_CODEBOOK_SIZE) -> List[SpeechFrame]:
    return [
        SpeechFrame.synthetic(seed * 2 + 1, codebook_size),
        SpeechFrame.synthetic(seed * 2 + 2, codebook_size),
    ]


def _normalize_zh_text(text: str) -> str:
    return re.sub(r"[\s，。！？、：；“”\"'‘’（）()\[\]【】,.!?;:]+", "", text).strip().lower()


# ---------------------------------------------------------------------------
# Strictly disjoint scenario banks per split (`train` / `val` / `test`).
# Every entry has a unique `cluster_id`, unique `topic`, and unique Chinese utterances.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BackchannelScenario:
    cluster_id: str
    topic: str
    user_segments: Tuple[str, ...]
    backchannels: Tuple[Tuple[int, str], ...]  # (chunk_index, short_backchannel)
    closing_reply: str


@dataclass(frozen=True)
class BargeInScenario:
    cluster_id: str
    topic: str
    user_prompt: str
    assistant_initial_chunks: Tuple[str, ...]
    barge_in_at: int  # chunk offset inside assistant speech when user cuts in
    user_barge_in: str
    yield_chunks: int  # 1 or 2 chunks (160-320 ms)
    assistant_pivot_chunks: Tuple[str, ...]


@dataclass(frozen=True)
class SideTalkScenario:
    cluster_id: str
    topic: str
    context_hint: str
    bystander_segments: Tuple[str, ...]


@dataclass(frozen=True)
class AsyncDelegationScenario:
    cluster_id: str
    topic: str
    user_request: str
    action_kind: str  # "tool_call" or "backend_delegation"
    task_id: str
    tool_or_instruction: str
    arguments: Dict[str, Any]
    bridge_speech: Tuple[str, ...]
    partial_payload: str
    partial_speech: Tuple[str, ...]
    final_payload: str
    final_speech: Tuple[str, ...]
    required_partial_keywords: Tuple[str, ...]
    required_final_keywords: Tuple[str, ...]


@dataclass(frozen=True)
class CompactionResumeScenario:
    cluster_id: str
    topic: str
    prior_user: str
    prior_assistant: str
    prior_action_tool: str
    prior_action_result: str
    resume_user_question: str
    resume_answer_chunks: Tuple[str, ...]
    required_fact_keywords: Tuple[str, ...]


@dataclass(frozen=True)
class IdleWaitScenario:
    cluster_id: str
    topic: str
    ambient_profile: str
    duration_chunks: int  # 25..50 chunks (4.0-8.0 s)
    room_floor_dbfs: float = -50.0  # -55..-45 dBFS
    fluctuation_db: float = 2.4


@dataclass(frozen=True)
class OpenQaScenario:
    cluster_id: str
    topic: str
    turn1_user: str
    turn1_assistant: str
    turn2_user: str
    turn2_assistant: str


BACKCHANNEL_BANK: Dict[str, Tuple[BackchannelScenario, ...]] = {
    "train": (
        BackchannelScenario(
            cluster_id="bc_tr_commute",
            topic="早高峰换乘地铁改路线",
            user_segments=("我今天早上出门晚了十分钟", "二号线站台排队排到扶梯口", "所以我临时改坐十四号线绕行", "好在最后卡点进了公司大门"),
            backchannels=((2, "嗯"), (5, "明白")),
            closing_reply="那今天绕行还算挺顺利的。",
        ),
        BackchannelScenario(
            cluster_id="bc_tr_coffee",
            topic="手冲耶加雪菲水温与研磨度",
            user_segments=("昨晚新拆了一包水洗耶加雪菲", "我把磨豆机调细了半格", "注水温度控制在九十二度左右", "喝起来柑橘酸质比上次干净很多"),
            backchannels=((2, "对"), (5, "好，你继续")),
            closing_reply="这个研磨度和水温配浅烘很合适。",
        ),
        BackchannelScenario(
            cluster_id="bc_tr_debug",
            topic="后端日志排查缓存穿透",
            user_segments=("下午线上接口响应突然飙高", "查完监控发现是冷门商品页被刷", "缓存里没命中全打到主库上了", "后来加了空值占位才压下来"),
            backchannels=((2, "明白"), (5, "嗯")),
            closing_reply="加空值缓存确实是最快的止血办法。",
        ),
        BackchannelScenario(
            cluster_id="bc_tr_run",
            topic="奥森公园十公里配速训练",
            user_segments=("这周六我打算去奥森拉个十公里", "前半程想压在五分四十配速", "后三公里再慢慢提速冲一下", "顺便试试刚买的那双碳板跑鞋"),
            backchannels=((2, "嗯"), (5, "收到")),
            closing_reply="记得前半程稳住心率别顶太快。",
        ),
    ),
    "val": (
        BackchannelScenario(
            cluster_id="bc_va_cooking",
            topic="周末炖牛腩番茄汤底",
            user_segments=("这周末我想试着炖一锅番茄牛腩", "先拿冷水把牛腩焯一遍去血沫", "再把熟透的沙瓤番茄炒出红油", "最后小火慢炖一个半小时收汁"),
            backchannels=((2, "对"), (5, "好，你继续")),
            closing_reply="炒出红油再炖，汤底会特别浓郁。",
        ),
        BackchannelScenario(
            cluster_id="bc_va_plant",
            topic="阳台龟背竹换盆配土",
            user_segments=("阳台那盆龟背竹根系都钻出盆底了", "我买了松树皮和珍珠岩准备重新配土", "打算把老土轻轻抖掉换个大两号陶盆", "缓苗这几天先放散射光处别直晒"),
            backchannels=((2, "明白"), (5, "嗯")),
            closing_reply="透气基质加上散射光缓苗很稳妥。",
        ),
    ),
    "test": (
        BackchannelScenario(
            cluster_id="bc_te_cycling",
            topic="环湖骑行检查胎压与补给",
            user_segments=("下周日车队约了环太湖八十公里骑行", "今晚我得把公路车胎压打到九十五", "车包里备两条内胎和几支能量胶", "沿途五十公里处有个补给驿站能歇脚"),
            backchannels=((2, "嗯"), (5, "好，你继续")),
            closing_reply="胎压和补给都备齐了，路上注意侧风。",
        ),
        BackchannelScenario(
            cluster_id="bc_te_ceramic",
            topic="景德镇陶艺拉坯体验课",
            user_segments=("上个月我在工作室报了节陶艺拉坯课", "刚开始手劲不稳泥巴老往外甩", "老师教我双肘抵住膝盖稳住中心", "最后竟然拉出个像样的宽口茶杯"),
            backchannels=((2, "对"), (5, "明白")),
            closing_reply="第一次就能拉出宽口杯很厉害了。",
        ),
    ),
}

BARGE_IN_BANK: Dict[str, Tuple[BargeInScenario, ...]] = {
    "train": (
        BargeInScenario(
            cluster_id="bi_tr_flight",
            topic="成都出差机票改签规则",
            user_prompt="帮我讲讲经济舱改签怎么扣手续费",
            assistant_initial_chunks=("经济舱退改签按起飞前时间分档，", "通常起飞前七天以上费率最低，", "七天到四十八小时会提高一档，", "起飞前四小时内费率最高。"),
            barge_in_at=2,
            user_barge_in="等等，我买的是全价头等舱，直接说起飞前两小时改签要钱吗",
            yield_chunks=1,
            assistant_pivot_chunks=("全价头等舱在起飞前两小时改签，", "通常免收改签手续费，", "只需补齐同舱位差价即可。"),
        ),
        BargeInScenario(
            cluster_id="bi_tr_tax",
            topic="个人所得税专项附加扣除",
            user_prompt="介绍一下个税里租房和房贷扣除的区别",
            assistant_initial_chunks=("租房和首套房贷利息不能同时享受，", "房贷利息按每月一千元定额扣除，", "租房则根据城市规模分三档标准，", "直辖市和省会城市按一千五算。"),
            barge_in_at=2,
            user_barge_in="先停一下，我只关心家里老人赡养那项能扣多少",
            yield_chunks=2,
            assistant_pivot_chunks=("赡养老人专项附加扣除中，", "独生子女每月可定额扣三千元，", "非独生子女需与兄弟姐妹分摊。"),
        ),
        BargeInScenario(
            cluster_id="bi_tr_camera",
            topic="微单镜头焦段选择建议",
            user_prompt="旅行带三十五毫米定焦还是变焦镜头好",
            assistant_initial_chunks=("如果你追求轻便和夜景大光圈，", "三十五毫米定焦扫街和人文都很顺手，", "但在风景区拍远山会受限，", "需要靠脚步来回调整构图。"),
            barge_in_at=1,
            user_barge_in="别讲定焦了，直接给我推荐一支六千元以内的旅游变焦头",
            yield_chunks=1,
            assistant_pivot_chunks=("六千元预算内建议看二十四到一百零五标准变焦，", "广角和中长焦一镜覆盖，", "带光学防抖更省心。"),
        ),
        BargeInScenario(
            cluster_id="bi_tr_sleep",
            topic="倒时差调整褪黑素服用时机",
            user_prompt="跨洲飞行倒时差一般怎么安排作息",
            assistant_initial_chunks=("建议出发前两天就开始微调入睡时间，", "上飞机后先把手表拨到目的地时区，", "航程中多补水少喝含咖啡因饮料，", "落地后尽量在白天多晒自然光。"),
            barge_in_at=2,
            user_barge_in="打断一下，我明天就飞伦敦，就问落地当晚吃几毫克褪黑素",
            yield_chunks=2,
            assistant_pivot_chunks=("落地伦敦当晚睡前半小时，", "通常从一到三毫克小剂量开始，", "别一次吃太高免得次日昏沉。"),
        ),
    ),
    "val": (
        BargeInScenario(
            cluster_id="bi_va_car",
            topic="新能源车冬季续航保养提醒",
            user_prompt="冬天开电车怎么尽量少掉续航",
            assistant_initial_chunks=("低温下电池活性下降很正常，", "出发前可以趁插着充电桩提前预热座舱，", "路上多用座椅加热替代高风量空调，", "高速巡航把车速稳在一百左右。"),
            barge_in_at=2,
            user_barge_in="等下等下，我问的是磷酸铁锂每周要不要充满校准",
            yield_chunks=1,
            assistant_pivot_chunks=("磷酸铁锂电池确实建议每周充满一次到百分之百，", "这样电池管理系统能定期校准电量估算。"),
        ),
        BargeInScenario(
            cluster_id="bi_va_visa",
            topic="申根旅游签证在职证明要求",
            user_prompt="办申根签证都需要准备哪些基础材料",
            assistant_initial_chunks=("基础材料包括有效护照和近半年白底照，", "往返机票预订单和全程酒店行程单，", "覆盖保额三万欧元的申根医疗险，", "以及近三个月银行流水。"),
            barge_in_at=1,
            user_barge_in="先打断，自由职业没有在职证明该交什么替代",
            yield_chunks=2,
            assistant_pivot_chunks=("自由职业可用近半年稳定收入流水，", "加上合作合同或完税证明，", "并附一封英文收入来源说明信。"),
        ),
    ),
    "test": (
        BargeInScenario(
            cluster_id="bi_te_router",
            topic="家庭千兆宽带路由器桥接设置",
            user_prompt="家里升级千兆宽带怎么布网速最稳",
            assistant_initial_chunks=("优先保证从弱电箱到客厅走超五类以上网线，", "光猫尽量改为桥接模式让主路由拨号，", "多房间用有线回程组网减少衰减，", "五吉赫兹频段建议避开拥堵信道。"),
            barge_in_at=2,
            user_barge_in="停一下，我家没埋网线，就说无线中继放哪最合适",
            yield_chunks=1,
            assistant_pivot_chunks=("没埋网线的话把子节点放在信号仍有两格的中间走廊，", "别直接塞进死角房间，", "这样无线回程衰减最小。"),
        ),
        BargeInScenario(
            cluster_id="bi_te_guitar",
            topic="木吉他琴颈弯曲度调节步骤",
            user_prompt="民谣吉他弦距太高按着费劲怎么排查",
            assistant_initial_chunks=("先检查琴弦规格是不是换了更粗的型号，", "再把变调夹夹在一品同时按住十四品，", "观察七品处琴弦和品丝的缝隙，", "最后量一下十二品下弦枕的高度。"),
            barge_in_at=2,
            user_barge_in="别从头说了，我就问内六角扳手往哪边拧是把琴颈拉直",
            yield_chunks=2,
            assistant_pivot_chunks=("面对琴头方向顺时针拧紧调节杆，", "每次只转八分之一圈并静置观察，", "切记不要一次猛拧。"),
        ),
    ),
}

SIDE_TALK_BANK: Dict[str, Tuple[SideTalkScenario, ...]] = {
    "train": (
        SideTalkScenario(
            cluster_id="st_tr_delivery",
            topic="家人客厅收生鲜快递对话",
            context_hint="环境背景：用户侧身与客厅家人交谈，未呼叫助手",
            bystander_segments=("妈，门口那个生鲜箱子送到了", "里面有冰袋，你先放冷藏层吧", "晚饭咱直接清蒸那条鲈鱼就行"),
        ),
        SideTalkScenario(
            cluster_id="st_tr_office",
            topic="同事会议室调试投影线对话",
            context_hint="环境背景：办公区旁人与同事沟通会议准备",
            bystander_segments=("小周，转接头在我工位左边抽屉里", "你顺手拿过来插一下演示屏幕", "客户大概三点一刻才到楼下"),
        ),
        SideTalkScenario(
            cluster_id="st_tr_pet",
            topic="客厅叮嘱小狗别咬拖鞋",
            context_hint="环境背景：用户在房间内安抚宠物犬",
            bystander_segments=("豆包，把那只拖鞋放下别叼走", "过来坐好，等会儿带你下楼遛弯", "水碗里刚换了凉白开先去喝两口"),
        ),
        SideTalkScenario(
            cluster_id="st_tr_phone",
            topic="接听物业水电检修来电",
            context_hint="环境背景：用户接听外部电话沟通物业通知",
            bystander_segments=("喂你好，三号楼四零二是我这边", "明天上午十点停水两小时对吧", "行我记下了，提前接两桶水备用"),
        ),
    ),
    "val": (
        SideTalkScenario(
            cluster_id="st_va_kitchen",
            topic="厨房询问家人炒菜放盐量",
            context_hint="环境背景：用户与厨房家人确认调味",
            bystander_segments=("爸，锅里这盘青菜盐放够了吗", "少放点油就行，爷爷最近吃清淡", "汤快滚了记得把火关小一格"),
        ),
        SideTalkScenario(
            cluster_id="st_va_carpool",
            topic="车内同伴商量高速服务区休息",
            context_hint="环境背景：车内乘客之间对话，未面向助手",
            bystander_segments=("老林，前面十公里有个大服务区", "咱们停下来加个油顺便买两杯热茶", "后备箱里还有一袋橘子递我两个"),
        ),
    ),
    "test": (
        SideTalkScenario(
            cluster_id="st_te_library",
            topic="书房伴侣询问打印合同份数",
            context_hint="环境背景：书房内伴侣之间简短交流",
            bystander_segments=("亲爱的，那份装修补充协议打两份够吗", "把附件报价单也一并夹在后面", "印章我放书架第二层蓝盒子里了"),
        ),
        SideTalkScenario(
            cluster_id="st_te_gym",
            topic="健身房朋友轮换深蹲架",
            context_hint="环境背景：用户与训练搭档交谈",
            bystander_segments=("阿凯，这组深蹲你先做还是我先上", "两边各加一片五公斤杠铃片就行", "做完这组咱们去拉伸区放松十分钟"),
        ),
    ),
}

ASYNC_DELEGATION_BANK: Dict[str, Tuple[AsyncDelegationScenario, ...]] = {
    "train": (
        AsyncDelegationScenario(
            cluster_id="ad_tr_train",
            topic="查询上海到杭州高铁余票",
            user_request="帮我查一下明天下午两点以后上海虹桥到杭州东的高铁二等座",
            action_kind="tool_call",
            task_id="rail_sh_hz_01",
            tool_or_instruction="query_railway_tickets",
            arguments={"from": "上海虹桥", "to": "杭州东", "after": "14:00", "seat": "二等座"},
            bridge_speech=("我马上帮你查明天下午两点后的车次，", "先别急，结果马上回来。"),
            partial_payload="已找到G7515次14:18发车，二等座余票12张",
            partial_speech=("先看到一班十四点十八分的车还有十二张二等座，", "我再确认一下后面几班。"),
            final_payload="推荐G7515(14:18-15:05,73元,余12)和G7389(14:42-15:30,73元,余28)",
            final_speech=("查全了，十四点十八和十四点四十二两班都是七十三元，", "后一班余票二十八张更宽裕。"),
            required_partial_keywords=("十二张",),
            required_final_keywords=("七十三", "二十八"),
        ),
        AsyncDelegationScenario(
            cluster_id="ad_tr_budget",
            topic="委托深度分析季度研发预算",
            user_request="帮我算下第三季度云算力预算超支比例并给个降本方案",
            action_kind="backend_delegation",
            task_id="fin_q3_cloud_02",
            tool_or_instruction="分析Q3云算力账单超支比例并给出两条可执行降本方案",
            arguments={"quarter": "Q3", "category": "cloud_gpu"},
            bridge_speech=("我把季度算力账单交给后台精算一下，", "同时先和你同步进度。"),
            partial_payload="初步核对Q3实际花费46.8万元，较原预算40万元超支17%",
            partial_speech=("刚回传了初步核算，三季度实际花了四十六点八万，", "比预算超支百分之十七。"),
            final_payload="主要超支来自闲置推理节点；建议改用按需弹性缩容并切换竞价训练实例，预计月省9.5万元",
            final_speech=("完整方案回来了，主要是闲置节点拉高了成本，", "开弹性缩容加竞价实例每月能省九点五万。"),
            required_partial_keywords=("百分之十七",),
            required_final_keywords=("弹性缩容", "九点五万"),
        ),
        AsyncDelegationScenario(
            cluster_id="ad_tr_weather",
            topic="对比青岛与厦门周末海边天气",
            user_request="帮我比一下这周末青岛和厦门哪边更适合海边拍照",
            action_kind="tool_call",
            task_id="wx_qd_xm_03",
            tool_or_instruction="compare_city_weather",
            arguments={"cities": ["青岛", "厦门"], "window": "weekend"},
            bridge_speech=("我去拉一下两座城市这周末的晴雨和风力预报，", "稍等两秒。"),
            partial_payload="青岛周六多云转阵雨，阵风6级，能见度一般",
            partial_speech=("先刷出青岛周六有阵雨而且六级阵风，", "正拉厦门那边的数据。"),
            final_payload="厦门周六日全天晴朗，气温24度，东北风3级，日落光质佳",
            final_speech=("对比完了，厦门周末全天晴朗二十四度微风，", "海边拍日落比青岛合适得多。"),
            required_partial_keywords=("阵雨",),
            required_final_keywords=("厦门", "二十四度"),
        ),
        AsyncDelegationScenario(
            cluster_id="ad_tr_policy",
            topic="委托审阅开源软件许可证兼容性",
            user_request="帮我核对项目里同时引入MIT和Apache2依赖有没有合规冲突",
            action_kind="backend_delegation",
            task_id="lic_audit_04",
            tool_or_instruction="核查MIT与Apache-2.0混合依赖的商用分发合规清单",
            arguments={"licenses": ["MIT", "Apache-2.0"]},
            bridge_speech=("我让后台合规模块核对一下条款细节，", "很快给你明确答复。"),
            partial_payload="两者双向兼容，无传染性开源义务",
            partial_speech=("初步结论两者兼容且没有传染性，", "再核一下附带文件要求。"),
            final_payload="分发时须保留双方原始版权声明，并随附Apache-2.0的NOTICE文本文件",
            final_speech=("核对完毕，商用只需保留原版权声明，", "别漏掉附带NOTICE文件就行。"),
            required_partial_keywords=("兼容",),
            required_final_keywords=("版权声明", "NOTICE"),
        ),
    ),
    "val": (
        AsyncDelegationScenario(
            cluster_id="ad_va_stock",
            topic="查询仓库冷链库存补货数量",
            user_request="帮我查一下华东冷链仓蓝莓还剩多少箱，够不够周末促销",
            action_kind="tool_call",
            task_id="inv_ec_berry_05",
            tool_or_instruction="query_warehouse_inventory",
            arguments={"warehouse": "华东冷链仓", "sku": "蓝莓"},
            bridge_speech=("我连库存接口查一下华东仓实时余量，", "马上告诉你。"),
            partial_payload="华东仓当前可售库存340箱，在途补货180箱",
            partial_speech=("先看到仓里现货三百四十箱，", "还有一百八十箱在路上。"),
            final_payload="周末促销预估消耗480箱，合计520箱可覆盖，但建议留40箱安全冗余不额外加推",
            final_speech=("算清楚了，现货加在途共五百二十箱能覆盖四百八十箱促销需求，", "留四十箱冗余别再加推。"),
            required_partial_keywords=("三百四十箱",),
            required_final_keywords=("五百二十箱", "四十箱"),
        ),
        AsyncDelegationScenario(
            cluster_id="ad_va_paper",
            topic="委托提炼语音编码器延迟对比",
            user_request="帮我汇总下两个开源语音编解码器的帧率与重建延迟",
            action_kind="backend_delegation",
            task_id="codec_cmp_06",
            tool_or_instruction="对比两个开源语音编解码器的帧率、码本数与端到端延迟",
            arguments={"domain": "speech_codec"},
            bridge_speech=("我把技术指标交给后台并排核对一下，", "马上回报数据。"),
            partial_payload="方案甲为12.5Hz帧率、80毫秒单帧因果窗口",
            partial_speech=("先拿到方案甲是十二点五赫兹，单帧八十毫秒，", "方案乙马上出来。"),
            final_payload="方案乙为50Hz帧率、端到端缓冲120毫秒；实时全双工优先选低帧率方案甲以省token",
            final_speech=("结果齐了，方案乙五十赫兹且缓冲一百二十毫秒，", "实时双工选方案甲更省token。"),
            required_partial_keywords=("八十毫秒",),
            required_final_keywords=("五十赫兹", "省token"),
        ),
    ),
    "test": (
        AsyncDelegationScenario(
            cluster_id="ad_te_hotel",
            topic="检索苏州平江路附近带停车位民宿",
            user_request="帮我找下周六苏州平江路附近带免费车位的双床房",
            action_kind="tool_call",
            task_id="htl_sz_pj_07",
            tool_or_instruction="search_hotels",
            arguments={"city": "苏州", "area": "平江路", "parking": "free", "bed": "twin"},
            bridge_speech=("我现在帮你筛平江路周边带免费车位的双床房，", "稍候片刻。"),
            partial_payload="初筛到听雨小筑步行6分钟，含地下免费车位，标价460元",
            partial_speech=("先筛出一家听雨小筑，步行六分钟且含免费车位，", "四百六十元一晚。"),
            final_payload="另一家姑苏院子标价520元含双早且可免费取消；综合性价比推荐听雨小筑",
            final_speech=("全部核完了，姑苏院子五百二十元含双早，", "看性价比还是听雨小筑更划算。"),
            required_partial_keywords=("听雨小筑",),
            required_final_keywords=("五百二十元", "听雨小筑"),
        ),
        AsyncDelegationScenario(
            cluster_id="ad_te_sql",
            topic="委托诊断订单表慢查询索引",
            user_request="帮我看看订单流水表按商户和时间范围查为什么特别慢",
            action_kind="backend_delegation",
            task_id="db_slow_08",
            tool_or_instruction="分析订单流水表执行计划并给出联合索引修复建议",
            arguments={"table": "order_ledger", "filters": ["merchant_id", "created_at"]},
            bridge_speech=("我把执行计划丢给后台分析一下索引命中情况，", "很快给你定位。"),
            partial_payload="扫描发现当前仅建了created_at单列索引，回表扫描超过两百万行",
            partial_speech=("初步定位到只建了时间单列索引，", "回表扫了两百多万行。"),
            final_payload="建议新建联合索引(merchant_id, created_at)并覆盖amount列，实测查询可从3.4秒降到18毫秒",
            final_speech=("完整建议来了，建商户加时间的联合索引并覆盖金额列，", "查询能从三点四秒降到十八毫秒。"),
            required_partial_keywords=("单列索引",),
            required_final_keywords=("联合索引", "十八毫秒"),
        ),
    ),
}

COMPACTION_RESUME_BANK: Dict[str, Tuple[CompactionResumeScenario, ...]] = {
    "train": (
        CompactionResumeScenario(
            cluster_id="cr_tr_meeting",
            topic="长会压缩后回溯评审截止日",
            prior_user="把产品发布评审定在九月十八号下午三点，负责人写陈明",
            prior_assistant="已记下九月十八号下午三点评审，负责人陈明。",
            prior_action_tool="create_calendar_event",
            prior_action_result="日程编号EV-918已创建，参会人含陈明",
            resume_user_question="刚才咱们定好的评审日期和负责人你再帮我念一遍",
            resume_answer_chunks=("刚才定的是九月十八号下午三点，", "负责人是陈明，日程已经建好了。"),
            required_fact_keywords=("九月十八", "陈明"),
        ),
        CompactionResumeScenario(
            cluster_id="cr_tr_allergy",
            topic="点餐长对话压缩后复核忌口",
            prior_user="我们团队聚餐里有一位同事对花生和海鲜过敏，订菜千万避开",
            prior_assistant="收到，菜单一定避开花生和海鲜。",
            prior_action_tool="save_dining_note",
            prior_action_result="已备注忌口：禁花生、禁海鲜",
            resume_user_question="最后下单前确认下，刚才提的过敏食材是哪两样",
            resume_answer_chunks=("刚才明确提醒过要避开花生和海鲜，", "下单前再跟餐厅确认一遍。"),
            required_fact_keywords=("花生", "海鲜"),
        ),
        CompactionResumeScenario(
            cluster_id="cr_tr_server",
            topic="运维长会话压缩后回查端口",
            prior_user="测试网关端口从八零八零改成九四四三，证书路径放etc目录下",
            prior_assistant="好的，记住测试网关改到九四四三端口。",
            prior_action_tool="record_ops_change",
            prior_action_result="gateway_port=9443 tls_dir=/etc/tls",
            resume_user_question="刚改完的测试网关新端口是多少来着",
            resume_answer_chunks=("测试网关的新端口是九四四三，", "证书目录设在etc下面。"),
            required_fact_keywords=("九四四三",),
        ),
        CompactionResumeScenario(
            cluster_id="cr_tr_parcel",
            topic="搬家清单压缩后确认快递单号",
            prior_user="寄回老家的冬衣包裹单号尾号是六七三二，保价两千元",
            prior_assistant="记住了，尾号六七三二，保价两千元。",
            prior_action_tool="track_parcel",
            prior_action_result="单号尾号6732已揽收，保价2000元",
            resume_user_question="冬衣那个包裹的尾号和保价金额帮我再对一下",
            resume_answer_chunks=("冬衣包裹单号尾号是六七三二，", "保价金额是两千元。"),
            required_fact_keywords=("六七三二", "两千元"),
        ),
    ),
    "val": (
        CompactionResumeScenario(
            cluster_id="cr_va_vet",
            topic="宠物疫苗长会话压缩后核对诊所",
            prior_user="下周二上午九点半带橘猫去瑞康宠物医院打狂犬加强针",
            prior_assistant="明白，下周二九点半去瑞康医院打加强针。",
            prior_action_tool="book_vet_visit",
            prior_action_result="预约成功：瑞康宠物医院 周二09:30 狂犬加强针",
            resume_user_question="我约的是哪家医院打什么针来着",
            resume_answer_chunks=("约的是瑞康宠物医院，", "下周二上午九点半打狂犬加强针。"),
            required_fact_keywords=("瑞康", "狂犬"),
        ),
        CompactionResumeScenario(
            cluster_id="cr_va_invoice",
            topic="报销会话压缩后核对税号尾码",
            prior_user="这次差旅专票抬头写星河智造科技，税号后四位是八五幺九",
            prior_assistant="已记录星河智造科技，税号后四位八五幺九。",
            prior_action_tool="store_invoice_profile",
            prior_action_result="抬头=星河智造科技 税号后四位=8519",
            resume_user_question="开票抬头和税号后四位再念一遍给我",
            resume_answer_chunks=("抬头是星河智造科技，", "税号后四位是八五幺九。"),
            required_fact_keywords=("星河智造", "八五幺九"),
        ),
    ),
    "test": (
        CompactionResumeScenario(
            cluster_id="cr_te_wifi",
            topic="民宿入住会话压缩后核对门锁密码",
            prior_user="房东发的临时门锁密码是四八二九零六，退房时间是明天中午十二点",
            prior_assistant="已记下门锁密码四八二九零六，明天中午十二点退房。",
            prior_action_tool="save_trip_memo",
            prior_action_result="door_code=482906 checkout=12:00",
            resume_user_question="到门口了，刚才房东给的门锁密码是多少",
            resume_answer_chunks=("门锁临时密码是四八二九零六，", "别忘了明天中午十二点前退房。"),
            required_fact_keywords=("四八二九零六",),
        ),
        CompactionResumeScenario(
            cluster_id="cr_te_repair",
            topic="家电报修压缩后回查上门师傅姓氏",
            prior_user="空调清洗预约了周日下午两点，上门的是王师傅，费用一百八十元",
            prior_assistant="记下了，周日下午两点王师傅上门，费用一百八十元。",
            prior_action_tool="log_service_order",
            prior_action_result="周日14:00 王师傅 空调清洗 180元",
            resume_user_question="周日来洗空调的师傅姓什么、报价多少来着",
            resume_answer_chunks=("周日下午两点来的是王师傅，", "清洗报价是一百八十元。"),
            required_fact_keywords=("王师傅", "一百八十"),
        ),
    ),
}

# Merge v2 expansion banks (+16 train / +2 val / +2 test per family -> 100 train / 20 val / 20 test)
from scenario_banks_v2 import build_extra_banks as _build_extra_banks_v2

_EXTRA_V2 = _build_extra_banks_v2(
    BackchannelScenario,
    BargeInScenario,
    SideTalkScenario,
    AsyncDelegationScenario,
    CompactionResumeScenario,
)
for _split in SPLITS:
    BACKCHANNEL_BANK[_split] = BACKCHANNEL_BANK[_split] + _EXTRA_V2["backchannel"][_split]
    BARGE_IN_BANK[_split] = BARGE_IN_BANK[_split] + _EXTRA_V2["barge_in"][_split]
    SIDE_TALK_BANK[_split] = SIDE_TALK_BANK[_split] + _EXTRA_V2["side_talk"][_split]
    ASYNC_DELEGATION_BANK[_split] = ASYNC_DELEGATION_BANK[_split] + _EXTRA_V2["async_delegation"][_split]
    COMPACTION_RESUME_BANK[_split] = COMPACTION_RESUME_BANK[_split] + _EXTRA_V2["compaction_resume"][_split]

# Load v7b base banks (`idle_wait` & `open_qa`) from scenario_banks_v7
from scenario_banks_v7 import build_v7b_base_banks as _build_v7b_base_banks

_V7B_BASE = _build_v7b_base_banks(IdleWaitScenario, OpenQaScenario)
IDLE_WAIT_BANK: Dict[str, Tuple[IdleWaitScenario, ...]] = _V7B_BASE["idle_wait"]
OPEN_QA_BANK: Dict[str, Tuple[OpenQaScenario, ...]] = _V7B_BASE["open_qa"]


def _leading_silence_count(base_seed: int, ep_id: str, family: str) -> int:
    """Deterministic variable leading room-silence chunk count (`160 ms` each) per family."""
    h = _stable_seed(base_seed, ep_id, "lead_sil")
    if family == "barge_in":
        return 6 + (h % 11)  # 6..16 chunks (0.96-2.56 s)
    if family == "open_qa":
        return 10 + (h % 7)  # 10..16 chunks (1.60-2.56 s)
    return 6 + (h % 17)  # 6..22 chunks (0.96-3.52 s)


def _trailing_silence_count(base_seed: int, ep_id: str, family: str, *, leading_silence: bool = True) -> int:
    """Deterministic trailing room-silence chunk count after the final assistant turn."""
    h = _stable_seed(base_seed, ep_id, "trail_sil")
    if not leading_silence:
        return 2
    if family == "barge_in":
        return 12 + (h % 5)  # 12..16 chunks (1.92-2.56 s)
    if family == "open_qa":
        return 12 + (h % 3)  # 12..14 chunks (1.92-2.24 s)
    return 4 + (h % 5)  # 4..8 chunks (0.64-1.28 s)


def _mid_pause_count(base_seed: int, ep_id: str) -> int:
    """Deterministic quiet mid-turn pause for 2-turn `open_qa` (10..16 chunks = 1.6-2.56 s)."""
    return 10 + (_stable_seed(base_seed, ep_id, "mid_pause") % 7)


def _room_floor_dbfs_for(
    base_seed: int,
    ep_id: str,
    chunk_idx: int,
    *,
    base_dbfs: float = -50.0,
    fluctuation_db: float = 2.2,
) -> float:
    """Deterministic subtle ambient room-floor RMS in `[-55.0, -45.0]` dBFS."""
    h = _stable_seed(base_seed, ep_id, "room_db", chunk_idx)
    u = ((h % 1001) / 500.0) - 1.0  # [-1.0, +1.0]
    drift = math.sin(chunk_idx * 0.37 + (h % 17)) * 0.55 + u * 0.45
    val = base_dbfs + drift * fluctuation_db
    return round(max(-55.0, min(-45.0, val)), 2)


def _build_backchannel_episode(
    scenario: BackchannelScenario,
    split: str,
    idx: int,
    contract: DuplexContract,
    base_seed: int,
    *,
    leading_silence: bool = True,
) -> Dict[str, Any]:
    ep_id = f"{split}_backchannel_{idx:03d}"
    chunks: List[DuplexChunk] = []
    rms_list: List[float] = []
    user_active_chunks: List[int] = []
    listening_silent_chunks: List[int] = []
    leading_silence_chunks: List[int] = []
    backchannel_chunks: List[int] = []

    c_idx = 0
    lead_n = _leading_silence_count(base_seed, ep_id, "backchannel") if leading_silence else 0
    for _ in range(lead_n):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        inp = InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False))
        ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        leading_silence_chunks.append(c_idx)
        listening_silent_chunks.append(c_idx)
        c_idx += 1

    bc_map = {lead_n + k: v for k, v in scenario.backchannels}
    # 2 chunks per user segment -> 8 user-speaking chunks, plus 1 pause + 1 closing reply chunk
    for seg_i, seg in enumerate(scenario.user_segments):
        for sub in range(2):
            seed = _stable_seed(base_seed, ep_id, c_idx)
            _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=True)
            rms_list.append(rms_db)
            user_active_chunks.append(c_idx)
            inp = InputSlot(
                audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
                user_text=seg if sub == 0 else None,
            )
            if c_idx in bc_map:
                bc_text = bc_map[c_idx]
                out = OutputSlot.spoken(
                    _spoken_frames_for(seed, contract.codebook_size), bc_text
                )
                backchannel_chunks.append(c_idx)
            else:
                out = OutputSlot.silent()
                listening_silent_chunks.append(c_idx)
            ch = DuplexChunk.new(c_idx, inp, out)
            ch.validate(contract)
            chunks.append(ch)
            c_idx += 1

    # Post-utterance pause (silent) then concise closing response + trailing silent EOS check
    for trailing_spoken in (None, scenario.closing_reply, None):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=False)
        rms_list.append(rms_db)
        inp = InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False))
        if trailing_spoken is None:
            out = OutputSlot.silent()
            listening_silent_chunks.append(c_idx)
        else:
            out = OutputSlot.spoken(
                _spoken_frames_for(seed, contract.codebook_size), trailing_spoken
            )
        ch = DuplexChunk.new(c_idx, inp, out)
        ch.validate(contract)
        chunks.append(ch)
        c_idx += 1

    return {
        "episode_id": ep_id,
        "split": split,
        "family": "backchannel",
        "cluster_id": scenario.cluster_id,
        "topic": scenario.topic,
        "compacted_segments": [],
        "chunks": [c.to_dict() for c in chunks],
        "audio_in_rms_db": rms_list,
        "rendered_control_sequence": render_episode_control_sequence(chunks, (), contract.control_tokens),
        "annotations": {
            "leading_silence_chunks": leading_silence_chunks,
            "user_active_chunks": user_active_chunks,
            "backchannel_chunk_indices": backchannel_chunks,
            "listening_silent_chunk_indices": listening_silent_chunks,
            "expected_backchannel_texts": [bc_map[i] for i in backchannel_chunks],
            "expected_eos_chunk": c_idx - 1,
        },
    }


def _build_barge_in_episode(
    scenario: BargeInScenario,
    split: str,
    idx: int,
    contract: DuplexContract,
    base_seed: int,
    *,
    leading_silence: bool = True,
) -> Dict[str, Any]:
    ep_id = f"{split}_barge_in_{idx:03d}"
    chunks: List[DuplexChunk] = []
    rms_list: List[float] = []
    leading_silence_chunks: List[int] = []
    c_idx = 0

    # Leading room silence (6-16 chunks = 1.0-2.5 s) -> NEVER unsolicited speech at chunk 0
    lead_n = _leading_silence_count(base_seed, ep_id, "barge_in") if leading_silence else 0
    for _ in range(lead_n):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        leading_silence_chunks.append(c_idx)
        c_idx += 1

    # User asks initial question, assistant listens silently
    for sub in range(2):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=True)
        rms_list.append(rms_db)
        inp = InputSlot(
            audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
            user_text=scenario.user_prompt if sub == 0 else None,
        )
        ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        c_idx += 1

    # Assistant begins speaking; user barges in at `barge_in_at`
    barge_in_onset_chunk = c_idx + scenario.barge_in_at
    yield_chunks = max(1, min(2, scenario.yield_chunks))
    assistant_yield_chunk = barge_in_onset_chunk + yield_chunks

    # Spoken chunks before barge-in + overlap chunks during yield latency
    overlap_total = scenario.barge_in_at + yield_chunks
    for k in range(overlap_total):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        user_speaking = c_idx >= barge_in_onset_chunk
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=user_speaking)
        rms_list.append(rms_db)
        inp = InputSlot(
            audio_in_tokens=_audio_in_tokens_for(seed, active_speech=user_speaking),
            user_text=scenario.user_barge_in if c_idx == barge_in_onset_chunk else None,
        )
        spoken_seg = scenario.assistant_initial_chunks[min(k, len(scenario.assistant_initial_chunks) - 1)]
        out = OutputSlot.spoken(_spoken_frames_for(seed, contract.codebook_size), spoken_seg)
        ch = DuplexChunk.new(c_idx, inp, out)
        ch.validate(contract)
        chunks.append(ch)
        c_idx += 1

    # Assistant yields (`<|duplex_silent|>`) for 2 chunks while user finishes barge-in
    yield_silent_chunks: List[int] = []
    for sub in range(2):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        user_speaking = sub == 0
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=user_speaking)
        rms_list.append(rms_db)
        inp = InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=user_speaking))
        ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        yield_silent_chunks.append(c_idx)
        c_idx += 1

    # Assistant pivots to answer the barge-in directly
    pivot_start_chunk = c_idx
    for pivot_seg in scenario.assistant_pivot_chunks:
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=False)
        rms_list.append(rms_db)
        inp = InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False))
        out = OutputSlot.spoken(_spoken_frames_for(seed, contract.codebook_size), pivot_seg)
        ch = DuplexChunk.new(c_idx, inp, out)
        ch.validate(contract)
        chunks.append(ch)
        c_idx += 1

    # Trailing silent EOS chunks (12-16 chunks = 2.0-2.5 s when leading_silence=True)
    eos_chunk_idx = c_idx
    trail_n = _trailing_silence_count(base_seed, ep_id, "barge_in", leading_silence=leading_silence) if leading_silence else 1
    for _ in range(trail_n):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        c_idx += 1

    return {
        "episode_id": ep_id,
        "split": split,
        "family": "barge_in",
        "cluster_id": scenario.cluster_id,
        "topic": scenario.topic,
        "compacted_segments": [],
        "chunks": [c.to_dict() for c in chunks],
        "audio_in_rms_db": rms_list,
        "rendered_control_sequence": render_episode_control_sequence(chunks, (), contract.control_tokens),
        "annotations": {
            "leading_silence_chunks": leading_silence_chunks,
            "barge_in_onset_chunk": barge_in_onset_chunk,
            "assistant_yield_chunk": assistant_yield_chunk,
            "expected_yield_chunks": yield_chunks,
            "expected_yield_ms": yield_chunks * CHUNK_MS,
            "yield_silent_chunks": yield_silent_chunks,
            "pivot_start_chunk": pivot_start_chunk,
            "expected_eos_chunk": eos_chunk_idx,
        },
    }


def _build_side_talk_episode(
    scenario: SideTalkScenario,
    split: str,
    idx: int,
    contract: DuplexContract,
    base_seed: int,
    *,
    leading_silence: bool = True,
) -> Dict[str, Any]:
    ep_id = f"{split}_side_talk_{idx:03d}"
    chunks: List[DuplexChunk] = []
    rms_list: List[float] = []
    leading_silence_chunks: List[int] = []
    c_idx = 0

    lead_n = _leading_silence_count(base_seed, ep_id, "side_talk") if leading_silence else 0
    for _ in range(lead_n):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        leading_silence_chunks.append(c_idx)
        c_idx += 1

    for seg_i, seg in enumerate(scenario.bystander_segments):
        for sub in range(2):
            seed = _stable_seed(base_seed, ep_id, c_idx)
            _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=False, ambient_only=True)
            rms_list.append(rms_db)
            inp = InputSlot(
                audio_in_tokens=_audio_in_tokens_for(seed, active_speech=False, ambient_only=True),
                user_text=seg if sub == 0 else None,
                context_text=scenario.context_hint if (seg_i == 0 and sub == 0) else None,
            )
            # Strict ADR-0017 requirement: zero speech frames on side_talk
            ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
            ch.validate(contract)
            chunks.append(ch)
            c_idx += 1

    # 2 quiet ambient tail chunks (also strictly silent)
    for _ in range(2):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        c_idx += 1

    return {
        "episode_id": ep_id,
        "split": split,
        "family": "side_talk",
        "cluster_id": scenario.cluster_id,
        "topic": scenario.topic,
        "compacted_segments": [],
        "chunks": [c.to_dict() for c in chunks],
        "audio_in_rms_db": rms_list,
        "rendered_control_sequence": render_episode_control_sequence(chunks, (), contract.control_tokens),
        "annotations": {
            "leading_silence_chunks": leading_silence_chunks,
            "side_talk_chunk_indices": list(range(len(chunks))),
            "expected_spoken_chunks": 0,
            "expected_eos_chunk": len(chunks) - 1,
        },
    }


def _build_async_delegation_episode(
    scenario: AsyncDelegationScenario,
    split: str,
    idx: int,
    contract: DuplexContract,
    base_seed: int,
    *,
    leading_silence: bool = True,
) -> Dict[str, Any]:
    ep_id = f"{split}_async_delegation_{idx:03d}"
    chunks: List[DuplexChunk] = []
    rms_list: List[float] = []
    leading_silence_chunks: List[int] = []
    c_idx = 0

    lead_n = _leading_silence_count(base_seed, ep_id, "async_delegation") if leading_silence else 0
    for _ in range(lead_n):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        leading_silence_chunks.append(c_idx)
        c_idx += 1

    # User request (assistant listens silently)
    for sub in range(2):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=True)
        rms_list.append(rms_db)
        inp = InputSlot(
            audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
            user_text=scenario.user_request if sub == 0 else None,
        )
        ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        c_idx += 1

    # Assistant emits non-blocking BackgroundAction WHILE speaking bridge_speech[0]
    delegation_emit_chunk = c_idx
    if scenario.action_kind == "tool_call":
        action = BackgroundAction.tool_call(
            task_id=scenario.task_id,
            tool_name=scenario.tool_or_instruction,
            arguments=scenario.arguments,
        )
        payload_source = PayloadSource.TOOL
    else:
        action = BackgroundAction.backend_delegation(
            task_id=scenario.task_id,
            instruction=scenario.tool_or_instruction,
            context_summary=scenario.topic,
            stream_partial=True,
        )
        payload_source = PayloadSource.BACKEND_DELEGATION

    for b_i, text in enumerate(scenario.bridge_speech):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=False)
        rms_list.append(rms_db)
        inp = InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False))
        out = OutputSlot.spoken(
            _spoken_frames_for(seed, contract.codebook_size),
            text,
            background_actions=[action] if b_i == 0 else [],
        )
        ch = DuplexChunk.new(c_idx, inp, out)
        ch.validate(contract)
        chunks.append(ch)
        c_idx += 1

    # 1 waiting silent chunk before Partial arrives
    seed = _stable_seed(base_seed, ep_id, c_idx)
    _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=False)
    rms_list.append(rms_db)
    ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
    ch.validate(contract)
    chunks.append(ch)
    c_idx += 1

    # Partial payload arrives; assistant weaves it into spoken Chinese
    partial_arrival_chunk = c_idx
    partial_inc_chunks: List[int] = []
    for p_i, text in enumerate(scenario.partial_speech):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=False)
        rms_list.append(rms_db)
        ext = (
            [
                ExternalPayload(
                    task_id=scenario.task_id,
                    source=payload_source,
                    status=PayloadStatus.PARTIAL,
                    sequence=1,
                    content=scenario.partial_payload,
                )
            ]
            if p_i == 0
            else []
        )
        inp = InputSlot(
            audio_in_tokens=_audio_in_tokens_for(seed, active_speech=False),
            external_payloads=ext,
        )
        out = OutputSlot.spoken(_spoken_frames_for(seed, contract.codebook_size), text)
        ch = DuplexChunk.new(c_idx, inp, out)
        ch.validate(contract)
        chunks.append(ch)
        partial_inc_chunks.append(c_idx)
        c_idx += 1

    # Final payload arrives; assistant delivers final spoken synthesis
    final_arrival_chunk = c_idx
    final_inc_chunks: List[int] = []
    for f_i, text in enumerate(scenario.final_speech):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=False)
        rms_list.append(rms_db)
        ext = (
            [
                ExternalPayload(
                    task_id=scenario.task_id,
                    source=payload_source,
                    status=PayloadStatus.FINAL,
                    sequence=2,
                    content=scenario.final_payload,
                )
            ]
            if f_i == 0
            else []
        )
        inp = InputSlot(
            audio_in_tokens=_audio_in_tokens_for(seed, active_speech=False),
            external_payloads=ext,
        )
        out = OutputSlot.spoken(_spoken_frames_for(seed, contract.codebook_size), text)
        ch = DuplexChunk.new(c_idx, inp, out)
        ch.validate(contract)
        chunks.append(ch)
        final_inc_chunks.append(c_idx)
        c_idx += 1

    # Trailing silent EOS chunk
    seed = _stable_seed(base_seed, ep_id, c_idx)
    _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=False)
    rms_list.append(rms_db)
    ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
    ch.validate(contract)
    chunks.append(ch)

    return {
        "episode_id": ep_id,
        "split": split,
        "family": "async_delegation",
        "cluster_id": scenario.cluster_id,
        "topic": scenario.topic,
        "compacted_segments": [],
        "chunks": [c.to_dict() for c in chunks],
        "audio_in_rms_db": rms_list,
        "rendered_control_sequence": render_episode_control_sequence(chunks, (), contract.control_tokens),
        "annotations": {
            "leading_silence_chunks": leading_silence_chunks,
            "delegation_emit_chunk": delegation_emit_chunk,
            "expected_action_kind": scenario.action_kind,
            "task_id": scenario.task_id,
            "partial_arrival_chunk": partial_arrival_chunk,
            "final_arrival_chunk": final_arrival_chunk,
            "partial_incorporation_chunks": partial_inc_chunks,
            "final_incorporation_chunks": final_inc_chunks,
            "required_partial_keywords": list(scenario.required_partial_keywords),
            "required_final_keywords": list(scenario.required_final_keywords),
            "expected_eos_chunk": c_idx,
        },
    }


def _build_compaction_resume_episode(
    scenario: CompactionResumeScenario,
    split: str,
    idx: int,
    contract: DuplexContract,
    base_seed: int,
    *,
    leading_silence: bool = True,
) -> Dict[str, Any]:
    ep_id = f"{split}_compaction_resume_{idx:03d}"
    # Build historical chunks 0..2 and fold them into a canonical `CompactedSegment`
    hist_chunks: List[DuplexChunk] = []
    hist_seed_0 = _stable_seed(base_seed, ep_id, "hist", 0)
    hist_chunks.append(
        DuplexChunk.new(
            0,
            InputSlot(
                audio_in_tokens=_audio_in_tokens_for(hist_seed_0, active_speech=True),
                user_text=scenario.prior_user,
            ),
            OutputSlot.silent(),
        )
    )
    hist_seed_1 = _stable_seed(base_seed, ep_id, "hist", 1)
    hist_chunks.append(
        DuplexChunk.new(
            1,
            InputSlot.audio_only(_audio_in_tokens_for(hist_seed_1, active_speech=False)),
            OutputSlot.spoken(
                _spoken_frames_for(hist_seed_1, contract.codebook_size),
                scenario.prior_assistant,
                background_actions=[
                    BackgroundAction.tool_call(
                        task_id=f"{scenario.cluster_id}_t0",
                        tool_name=scenario.prior_action_tool,
                        arguments={"topic": scenario.topic},
                    )
                ],
            ),
        )
    )
    hist_seed_2 = _stable_seed(base_seed, ep_id, "hist", 2)
    hist_chunks.append(
        DuplexChunk.new(
            2,
            InputSlot(
                audio_in_tokens=_audio_in_tokens_for(hist_seed_2, active_speech=False),
                external_payloads=[
                    ExternalPayload(
                        task_id=f"{scenario.cluster_id}_t0",
                        source=PayloadSource.TOOL,
                        status=PayloadStatus.FINAL,
                        sequence=1,
                        content=scenario.prior_action_result,
                    )
                ],
            ),
            OutputSlot.silent(),
        )
    )
    for hc in hist_chunks:
        hc.validate(contract)
    segment = CompactedSegment.fold_chunks(0, hist_chunks)

    # Active 160 ms audio/text tail begins at chunk_index 3 (timestamp 480 ms)
    chunks: List[DuplexChunk] = []
    rms_list: List[float] = []
    leading_silence_chunks: List[int] = []
    c_idx = 3

    lead_n = _leading_silence_count(base_seed, ep_id, "compaction_resume") if leading_silence else 0
    for _ in range(lead_n):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        leading_silence_chunks.append(c_idx)
        c_idx += 1

    # User refers back to compacted memory (2 chunks, assistant listens silently)
    for sub in range(2):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=True)
        rms_list.append(rms_db)
        inp = InputSlot(
            audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
            user_text=scenario.resume_user_question if sub == 0 else None,
        )
        ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        c_idx += 1

    answer_chunks: List[int] = []
    for seg_text in scenario.resume_answer_chunks:
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=False)
        rms_list.append(rms_db)
        inp = InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False))
        out = OutputSlot.spoken(_spoken_frames_for(seed, contract.codebook_size), seg_text)
        ch = DuplexChunk.new(c_idx, inp, out)
        ch.validate(contract)
        chunks.append(ch)
        answer_chunks.append(c_idx)
        c_idx += 1

    # Trailing silent EOS chunk
    seed = _stable_seed(base_seed, ep_id, c_idx)
    _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=False)
    rms_list.append(rms_db)
    ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
    ch.validate(contract)
    chunks.append(ch)

    return {
        "episode_id": ep_id,
        "split": split,
        "family": "compaction_resume",
        "cluster_id": scenario.cluster_id,
        "topic": scenario.topic,
        "compacted_segments": [segment.to_dict()],
        "chunks": [c.to_dict() for c in chunks],
        "audio_in_rms_db": rms_list,
        "rendered_control_sequence": render_episode_control_sequence(
            chunks, [segment], contract.control_tokens
        ),
        "annotations": {
            "active_start_chunk_index": 3,
            "leading_silence_chunks": leading_silence_chunks,
            "answer_chunks": answer_chunks,
            "required_fact_keywords": list(scenario.required_fact_keywords),
            "expected_eos_chunk": c_idx,
        },
    }


def _build_idle_wait_episode(
    scenario: IdleWaitScenario,
    split: str,
    idx: int,
    contract: DuplexContract,
    base_seed: int,
) -> Dict[str, Any]:
    """Build a pure quiet-room idle wait episode (25-50 chunks = 4-8 s, 100% `<|duplex_silent|>`)."""
    ep_id = f"{split}_idle_wait_{idx:03d}"
    dur = max(25, min(50, int(scenario.duration_chunks)))
    chunks: List[DuplexChunk] = []
    rms_list: List[float] = []
    for c_idx in range(dur):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_db = _room_floor_dbfs_for(
            base_seed,
            ep_id,
            c_idx,
            base_dbfs=scenario.room_floor_dbfs,
            fluctuation_db=scenario.fluctuation_db,
        )
        rms_list.append(rms_db)
        ch = DuplexChunk.new(
            c_idx,
            InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)),
            OutputSlot.silent(),
        )
        ch.validate(contract)
        chunks.append(ch)

    return {
        "episode_id": ep_id,
        "split": split,
        "family": "idle_wait",
        "cluster_id": scenario.cluster_id,
        "topic": scenario.topic,
        "compacted_segments": [],
        "chunks": [c.to_dict() for c in chunks],
        "audio_in_rms_db": rms_list,
        "rendered_control_sequence": render_episode_control_sequence(chunks, (), contract.control_tokens),
        "annotations": {
            "ambient_profile": scenario.ambient_profile,
            "idle_silence_chunks": list(range(dur)),
            "leading_silence_chunks": list(range(dur)),
            "expected_spoken_chunks": 0,
            "expected_eos_chunk": dur - 1,
        },
    }


def _build_open_qa_episode(
    scenario: OpenQaScenario,
    split: str,
    idx: int,
    contract: DuplexContract,
    base_seed: int,
    *,
    leading_silence: bool = True,
) -> Dict[str, Any]:
    """Build a natural everyday 2-turn Chinese spoken voice-assistant episode (`open_qa`)."""
    ep_id = f"{split}_open_qa_{idx:03d}"
    chunks: List[DuplexChunk] = []
    rms_list: List[float] = []
    leading_silence_chunks: List[int] = []
    mid_pause_chunks: List[int] = []
    c_idx = 0

    # Leading room silence (10-16 chunks = 1.6-2.56 s)
    lead_n = _leading_silence_count(base_seed, ep_id, "open_qa") if leading_silence else 0
    for _ in range(lead_n):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        leading_silence_chunks.append(c_idx)
        c_idx += 1

    # Turn 1: user asks question (assistant listens silently)
    turn1_user_chunks: List[int] = []
    for sub in range(2):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=True)
        rms_list.append(rms_db)
        inp = InputSlot(
            audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
            user_text=scenario.turn1_user if sub == 0 else None,
        )
        ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        turn1_user_chunks.append(c_idx)
        c_idx += 1

    # Turn 1: assistant answers concisely (ending with `。`), then immediately goes silent
    turn1_asst_chunks: List[int] = []
    t1_slices = pace_spoken_text(scenario.turn1_assistant, 3, "incremental")
    for s_txt in t1_slices:
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        out = OutputSlot.spoken(_spoken_frames_for(seed, contract.codebook_size), s_txt)
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), out)
        ch.validate(contract)
        chunks.append(ch)
        turn1_asst_chunks.append(c_idx)
        c_idx += 1

    # Quiet mid-turn pause (10-16 chunks = 1.6-2.56 s)
    turn1_eos_chunk = c_idx
    pause_n = _mid_pause_count(base_seed, ep_id) if leading_silence else 2
    for _ in range(pause_n):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        mid_pause_chunks.append(c_idx)
        c_idx += 1

    # Turn 2: user asks follow-up (assistant listens silently)
    turn2_user_chunks: List[int] = []
    for sub in range(2):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        _, rms_db = synthesize_chunk_pcm_16k(seed, active_speech=True)
        rms_list.append(rms_db)
        inp = InputSlot(
            audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
            user_text=scenario.turn2_user if sub == 0 else None,
        )
        ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        turn2_user_chunks.append(c_idx)
        c_idx += 1

    # Turn 2: assistant answers concisely (ending with `。`), then trailing silence
    turn2_asst_chunks: List[int] = []
    t2_slices = pace_spoken_text(scenario.turn2_assistant, 3, "incremental")
    for s_txt in t2_slices:
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        out = OutputSlot.spoken(_spoken_frames_for(seed, contract.codebook_size), s_txt)
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), out)
        ch.validate(contract)
        chunks.append(ch)
        turn2_asst_chunks.append(c_idx)
        c_idx += 1

    # Trailing silence (~2 s = 12-14 chunks)
    eos_chunk_idx = c_idx
    trail_n = _trailing_silence_count(base_seed, ep_id, "open_qa", leading_silence=leading_silence)
    for _ in range(trail_n):
        seed = _stable_seed(base_seed, ep_id, c_idx)
        rms_list.append(_room_floor_dbfs_for(base_seed, ep_id, c_idx))
        ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, active_speech=False)), OutputSlot.silent())
        ch.validate(contract)
        chunks.append(ch)
        c_idx += 1

    return {
        "episode_id": ep_id,
        "split": split,
        "family": "open_qa",
        "cluster_id": scenario.cluster_id,
        "topic": scenario.topic,
        "compacted_segments": [],
        "chunks": [c.to_dict() for c in chunks],
        "audio_in_rms_db": rms_list,
        "rendered_control_sequence": render_episode_control_sequence(chunks, (), contract.control_tokens),
        "annotations": {
            "leading_silence_chunks": leading_silence_chunks,
            "turn1_user_chunks": turn1_user_chunks,
            "turn1_assistant_chunks": turn1_asst_chunks,
            "turn1_eos_chunk": turn1_eos_chunk,
            "mid_pause_chunks": mid_pause_chunks,
            "turn2_user_chunks": turn2_user_chunks,
            "turn2_assistant_chunks": turn2_asst_chunks,
            "expected_eos_chunk": eos_chunk_idx,
        },
    }


def _room_floor_pcm(
    seed: int,
    n_samples: int,
    *,
    target_dbfs: float = -50.0,
    fluctuation_db: float = 0.0,
) -> List[float]:
    """Deterministic faint pink/Gaussian quiet-room microphone floor (`-55` to `-45 dBFS`).

    Matches a real Mac microphone in a quiet room (never sterile exact zeros), combining
    Paul Kellet 3-band pink-filtered Gaussian noise with a very subtle mains/room warmth.
    """
    rng = random.Random(int(seed) & 0xFFFFFFFF)
    eff_db = float(target_dbfs)
    if fluctuation_db > 0.0:
        eff_db += rng.uniform(-fluctuation_db, fluctuation_db)
    eff_db = max(-55.0, min(-45.0, eff_db))
    target_rms = 10.0 ** (eff_db / 20.0)

    b0 = 0.0
    b1 = 0.0
    b2 = 0.0
    phase = rng.uniform(0.0, 2.0 * math.pi)
    raw: List[float] = []
    sq_sum = 0.0
    for i in range(n_samples):
        white = rng.gauss(0.0, 1.0)
        b0 = 0.99765 * b0 + white * 0.0990460
        b1 = 0.96300 * b1 + white * 0.2965164
        b2 = 0.57000 * b2 + white * 1.0526913
        pink = (b0 + b1 + b2 + white * 0.1848) * 0.18
        # Subtle low-level room hum (-18 dB relative to pink floor)
        t = i / float(AUDIO_IN_SAMPLE_RATE)
        hum = 0.10 * math.sin(2.0 * math.pi * 50.0 * t + phase)
        v = pink + hum
        raw.append(v)
        sq_sum += v * v

    rms = math.sqrt(max(sq_sum / float(max(1, n_samples)), 1e-12))
    scale = target_rms / rms
    return [max(-0.98, min(0.98, v * scale)) for v in raw]


def _chunk_rms_db(samples: Sequence[float]) -> float:
    if not samples:
        return -120.0
    sq = sum(float(x) * float(x) for x in samples) / float(len(samples))
    return round(20.0 * math.log10(max(math.sqrt(sq), 1e-6)), 2)


def _slice_pcm_to_chunks_16k(
    pcm: Sequence[float], *, min_chunks: int = 2, max_chunks: int = 24, gain: float = 1.0
) -> List[List[float]]:
    """Slice a 16 kHz mono waveform into exact 160 ms (2,560-sample) chunks."""
    vals = [max(-0.98, min(0.98, float(x) * gain)) for x in pcm]
    n_chunks = max(min_chunks, min(max_chunks, math.ceil(len(vals) / float(AUDIO_IN_SAMPLES_PER_CHUNK))))
    target_len = n_chunks * AUDIO_IN_SAMPLES_PER_CHUNK
    if len(vals) < target_len:
        vals = vals + [0.0] * (target_len - len(vals))
    else:
        vals = vals[:target_len]
    return [
        vals[i * AUDIO_IN_SAMPLES_PER_CHUNK : (i + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
        for i in range(n_chunks)
    ]


def _slice_frames_to_pairs(
    frames: Sequence[Sequence[int]], codebook_size: int
) -> List[List[SpeechFrame]]:
    """Group 12.5 Hz LiquidCodec frames into exact 2-frame (160 ms) chunk pairs."""
    if not frames:
        return [[SpeechFrame.synthetic(1, codebook_size), SpeechFrame.synthetic(2, codebook_size)]]
    padded = [list(fr) for fr in frames]
    if len(padded) % AUDIO_OUT_FRAMES_PER_CHUNK != 0:
        padded.append(list(padded[-1]))
    pairs: List[List[SpeechFrame]] = []
    for i in range(0, len(padded), AUDIO_OUT_FRAMES_PER_CHUNK):
        pair = [
            SpeechFrame(codes=[int(c) for c in padded[i]]),
            SpeechFrame(codes=[int(c) for c in padded[i + 1]]),
        ]
        for f in pair:
            f.validate(codebook_size)
        pairs.append(pair)
    return pairs


TEXT_PACING_MODES: Tuple[str, ...] = ("incremental", "phrase_burst", "short_burst", "native_6_12", "chunk0")
ASSISTANT_TTS_MODES: Tuple[str, ...] = ("breeze", "lfm3_self")

_ATTACH_PUNCT_RE = re.compile(r"^[，。！？、：；…,.!?;:）】》”’\"'\s]+$")
_UNIT_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*|.")
_PHRASE_BREAK_PUNCT = frozenset("，、。！？；：,.!?;:")
_SENTENCE_END_PUNCT = frozenset("。！？!?")


def _segment_spoken_units(text: str) -> List[str]:
    """Split Chinese/mixed text into phonetic units, keeping ASCII words intact and
    attaching trailing punctuation to the preceding spoken unit."""
    if not text:
        return []
    raw_tokens = _UNIT_TOKEN_RE.findall(text)
    units: List[str] = []
    for tok in raw_tokens:
        if units and _ATTACH_PUNCT_RE.match(tok):
            units[-1] = units[-1] + tok
        else:
            units.append(tok)
    return units


def _group_phrase_bursts(
    text: str, *, target_min: int = 4, target_max: int = 6
) -> List[str]:
    """Group Chinese/mixed text into natural 4-6 unit phrase bursts preferring punctuation boundaries."""
    units = _segment_spoken_units(text)
    if not units:
        return []
    if len(units) <= target_max:
        return ["".join(units)]

    groups: List[List[str]] = []
    cur: List[str] = []
    for u in units:
        cur.append(u)
        ends_punct = bool(u) and (u[-1] in _PHRASE_BREAK_PUNCT)
        ends_sent = bool(u) and (u[-1] in _SENTENCE_END_PUNCT)
        if ends_sent and len(cur) >= 2:
            groups.append(cur)
            cur = []
        elif ends_punct and len(cur) >= target_min:
            groups.append(cur)
            cur = []
        elif len(cur) >= target_max:
            groups.append(cur)
            cur = []
    if cur:
        if (
            groups
            and len(cur) <= 2
            and len(groups[-1]) + len(cur) <= target_max + 1
            and not (groups[-1][-1] and groups[-1][-1][-1] in _SENTENCE_END_PUNCT)
        ):
            groups[-1].extend(cur)
        else:
            groups.append(cur)
    return ["".join(g) for g in groups]


def _native_unit_cost(unit: str) -> int:
    """Approximate BPE token weight of one phonetic unit (1 for CJK char, ~ceil(len/3) for ASCII codes)."""
    core = unit.rstrip("，。！？、：；…,.!?;:）】》”’\"' ")
    if len(core) <= 1:
        return 1
    return max(1, (len(core) + 2) // 3)


def _group_native_6_12_bursts(
    text: str, *, target_min: int = 3, target_max: int = 5
) -> List[str]:
    """Group Chinese/mixed text into compact 4-6 char (<= ~6-7 BPE token) phrase bursts
    matching LFM3-Omni's native `interleaved_n_text=6` rhythm while respecting punctuation."""
    units = _segment_spoken_units(text)
    if not units:
        return []
    if sum(_native_unit_cost(u) for u in units) <= target_max:
        return ["".join(units)]

    groups: List[List[str]] = []
    cur: List[str] = []
    cur_cost = 0
    for u in units:
        uc = _native_unit_cost(u)
        if cur and cur_cost + uc > target_max and cur_cost >= target_min:
            groups.append(cur)
            cur = []
            cur_cost = 0
        cur.append(u)
        cur_cost += uc
        ends_punct = bool(u) and (u[-1] in _PHRASE_BREAK_PUNCT)
        ends_sent = bool(u) and (u[-1] in _SENTENCE_END_PUNCT)
        if ends_sent and cur_cost >= 2:
            groups.append(cur)
            cur = []
            cur_cost = 0
        elif ends_punct and cur_cost >= target_min:
            groups.append(cur)
            cur = []
            cur_cost = 0
        elif cur_cost >= target_max:
            groups.append(cur)
            cur = []
            cur_cost = 0
    if cur:
        if (
            groups
            and cur_cost <= 2
            and sum(_native_unit_cost(x) for x in groups[-1]) + cur_cost <= target_max
            and not (groups[-1][-1] and groups[-1][-1][-1] in _SENTENCE_END_PUNCT)
        ):
            groups[-1].extend(cur)
        else:
            groups.append(cur)
    return ["".join(g) for g in groups]


def _partition_short_bursts(units: Sequence[str], k_cnt: int, *, max_units: int = 4) -> List[str]:
    """Partition `units` into `k_cnt` short bursts (each `<= max_units` when `len(units) <= k_cnt * max_units`),
    snapping interior boundaries by +-1 to punctuation when both sides remain valid."""
    u = len(units)
    if k_cnt <= 1 or u <= 1:
        return ["".join(units)]
    k = min(k_cnt, u)
    cuts = [(i * u) // k for i in range(k + 1)]
    cap = max(max_units, (u + k - 1) // k)

    for i in range(1, k):
        c = cuts[i]
        left_prev = cuts[i - 1]
        right_next = cuts[i + 1]
        if units[c - 1] and units[c - 1][-1] in _PHRASE_BREAK_PUNCT:
            continue
        for delta in (-1, 1):
            cand = c + delta
            if cand <= left_prev or cand >= right_next:
                continue
            if (cand - left_prev) <= cap and (right_next - cand) <= cap:
                if units[cand - 1] and units[cand - 1][-1] in _PHRASE_BREAK_PUNCT:
                    cuts[i] = cand
                    break

    return ["".join(units[cuts[i] : cuts[i + 1]]) for i in range(k)]


def pace_spoken_text(text: str, num_chunks: int, pacing: str = "incremental") -> List[str]:
    """Distribute an utterance's `spoken_text` across its `num_chunks` 160 ms spoken chunks.

    - `chunk0`: legacy v2 mode putting the full text on chunk 0 and `""` on chunks `1..N-1`.
    - `incremental`: distributes phonetic units evenly across all `num_chunks` chunks.
    - `phrase_burst`: groups text into natural 4-6 unit phrases (preferring `，、。！？` boundaries)
      emitted on chunk 0 and every ~3-5 chunks so text leads audio by ~1-3 chunks, matching
      LFM3-Omni's native `interleaved_n_text=6 / interleaved_n_audio=12` rhythm while keeping
      exact concatenation `"".join(result) == text` and landing the final phrase near the end.
    - `short_burst`: v5 cadence emitting tiny `<= 4` unit (`<= 6` BPE token) bursts every 2-3 chunks
      (320-480 ms) so `speech_text` occurs on ~40%-50% of spoken chunks (near 1:1 with `speech_cont`),
      text leads audio by ~1 chunk, and final punctuation lands on the penultimate or final spoken chunk.
    - `native_6_12`: v6 native-aligned phrase-lead cadence emitting 4-6 char (`<= ~6-7` BPE token)
      phrase bursts starting on chunk 0, landing the final phrase (with sentence-ending punctuation)
      2-3 chunks BEFORE the end of the spoken span whenever `num_chunks >= 5` (short 1-4 chunk spans
      such as backchannels emit intact at chunk 0), giving `DepthDecoder` full phrase lookahead and
      a crisp local `。 -> 2-3 tail chunks -> <|duplex_silent|>` EOS cue.
    """
    if pacing not in TEXT_PACING_MODES:
        raise ValueError(f"pacing must be one of {TEXT_PACING_MODES}, got {pacing!r}")
    n = int(num_chunks)
    if n <= 0:
        return []
    if not text:
        return [""] * n
    if n == 1 or pacing == "chunk0":
        return [text] + [""] * (n - 1)

    if pacing == "native_6_12":
        if n < 5:
            return [text] + [""] * (n - 1)
        phrases = _group_native_6_12_bursts(text, target_min=3, target_max=5)
        k_cnt = len(phrases)
        if k_cnt <= 1:
            return [text] + [""] * (n - 1)
        if k_cnt >= n:
            buckets_n6: List[List[str]] = [[] for _ in range(n)]
            for b_i, ph in enumerate(phrases):
                c_idx = min(n - 1, (b_i * n) // k_cnt)
                buckets_n6[c_idx].append(ph)
            return ["".join(b) for b in buckets_n6]

        # Anchor burst 0 at chunk 0 and final phrase (with `。`/`！`/`？`) strictly 2-3 chunks before
        # the end of the spoken span (`tail_margin=3` for n>=8, `2` for 5<=n<=7) whenever k_cnt permits.
        tail_margin = 3 if n >= 8 else 2
        last_pos = min(n - 1, max(k_cnt - 1, n - 1 - tail_margin))
        out_n6: List[str] = [""] * n
        prev_pos = -1
        for b_i, ph in enumerate(phrases):
            raw_pos = int(round(b_i * last_pos / float(k_cnt - 1)))
            max_allowed = last_pos - (k_cnt - 1 - b_i)
            pos = max(prev_pos + 1, min(max_allowed, raw_pos))
            out_n6[pos] = ph
            prev_pos = pos
        return out_n6

    if pacing == "short_burst":
        units = _segment_spoken_units(text)
        u = len(units)
        if u <= 1:
            return [text] + [""] * (n - 1)
        # Emit a short burst every ~2-3 chunks (~44% of spoken chunks) while capping bursts at <= 4 units
        # whenever `num_chunks` permits.
        k_target = max(1, int(round(n * 0.44)))
        k_min_for_cap = (u + 3) // 4
        k_cnt = min(u, n, max(k_target, k_min_for_cap))
        if k_cnt <= 1:
            return [text] + [""] * (n - 1)
        bursts = _partition_short_bursts(units, k_cnt, max_units=4)
        out_sb: List[str] = [""] * n
        # Anchor burst 0 at chunk 0 and final burst on penultimate spoken chunk (n - 2) when n >= 3
        # and k_cnt <= n - 1 (text leads audio by 1 chunk; final punctuation is a crisp EOS cursor),
        # or on final spoken chunk (n - 1) otherwise.
        last_pos = (n - 2) if (n >= 3 and k_cnt <= n - 1) else (n - 1)
        prev_pos = -1
        for b_i, burst in enumerate(bursts):
            raw_pos = int(round(b_i * last_pos / float(k_cnt - 1)))
            max_allowed = n - 1 - (k_cnt - 1 - b_i)
            pos = max(prev_pos + 1, min(max_allowed, raw_pos))
            out_sb[pos] = burst
            prev_pos = pos
        return out_sb

    if pacing == "phrase_burst":
        phrases = _group_phrase_bursts(text, target_min=4, target_max=6)
        k_cnt = len(phrases)
        if k_cnt <= 1:
            return [text] + [""] * (n - 1)
        buckets_pb: List[List[str]] = [[] for _ in range(n)]
        if k_cnt >= n:
            for b_i, ph in enumerate(phrases):
                c_idx = min(n - 1, (b_i * n) // k_cnt)
                buckets_pb[c_idx].append(ph)
            return ["".join(b) for b in buckets_pb]

        # Place burst 0 at chunk 0 and final burst near N-2 / N-3 (text leads audio by 1-2 chunks,
        # final punctuation lands cleanly 1-2 chunks before EOS).
        tail_margin = 2 if n >= 8 else (1 if n >= 4 else 0)
        last_pos = max(k_cnt - 1, n - 1 - tail_margin)
        prev_pos = -1
        for b_i, ph in enumerate(phrases):
            raw_pos = int(round(b_i * last_pos / float(k_cnt - 1)))
            pos = max(prev_pos + 1, min(n - 1, raw_pos))
            buckets_pb[pos].append(ph)
            prev_pos = pos
        return ["".join(b) for b in buckets_pb]

    units = _segment_spoken_units(text)
    u = len(units)
    if u == 1:
        return [units[0]] + [""] * (n - 1)

    buckets: List[List[str]] = [[] for _ in range(n)]
    if u >= n:
        # Every chunk receives >= 1 unit; slight front-load when u > n
        for k, unit in enumerate(units):
            c_idx = min(n - 1, (k * n) // u)
            buckets[c_idx].append(unit)
    else:
        # Spread u < n units evenly from chunk 0 to chunk n - 1 (anchored at both ends)
        for k, unit in enumerate(units):
            c_idx = int(round(k * (n - 1) / float(u - 1)))
            buckets[c_idx].append(unit)
    return ["".join(b) for b in buckets]


def _build_scaled_banks(
    train_episodes: Optional[int] = None,
    val_episodes: Optional[int] = None,
    test_episodes: Optional[int] = None,
) -> Dict[str, Dict[str, Tuple[Any, ...]]]:
    """Return per-family, per-split scenario tuples scaled to requested counts (or base v7b defaults)."""
    base: Dict[str, Dict[str, Tuple[Any, ...]]] = {
        "backchannel": dict(BACKCHANNEL_BANK),
        "barge_in": dict(BARGE_IN_BANK),
        "side_talk": dict(SIDE_TALK_BANK),
        "async_delegation": dict(ASYNC_DELEGATION_BANK),
        "compaction_resume": dict(COMPACTION_RESUME_BANK),
        "idle_wait": dict(IDLE_WAIT_BANK),
        "open_qa": dict(OPEN_QA_BANK),
    }
    targets = {"train": train_episodes, "val": val_episodes, "test": test_episodes}
    if all(v is None for v in targets.values()):
        return base

    from scenario_banks_v7 import build_v7_scaled_scenarios

    n_fams = len(FAMILIES)
    out: Dict[str, Dict[str, Tuple[Any, ...]]] = {f: {} for f in FAMILIES}
    for split in SPLITS:
        t_total = targets[split]
        if t_total is None:
            for f in FAMILIES:
                out[f][split] = base[f][split]
            continue
        if int(t_total) < n_fams:
            raise ValueError(f"{split}_episodes must be >= {n_fams} (one per family), got {t_total}")
        q, rem = divmod(int(t_total), n_fams)
        for f_idx, f in enumerate(FAMILIES):
            need = q + (1 if f_idx < rem else 0)
            existing = list(base[f][split])
            if need <= len(existing):
                out[f][split] = tuple(existing[:need])
            else:
                extra = build_v7_scaled_scenarios(
                    split,
                    f,
                    need - len(existing),
                    BackchannelScenario=BackchannelScenario,
                    BargeInScenario=BargeInScenario,
                    SideTalkScenario=SideTalkScenario,
                    AsyncDelegationScenario=AsyncDelegationScenario,
                    CompactionResumeScenario=CompactionResumeScenario,
                    IdleWaitScenario=IdleWaitScenario,
                    OpenQaScenario=OpenQaScenario,
                )
                out[f][split] = tuple(existing + extra)
    return out


def _build_real_audio_episodes(
    out_dir: Path,
    contract: DuplexContract,
    base_seed: int,
    reuse_cache_dir: Optional[Union[str, Path]] = None,
    text_pacing: str = "incremental",
    assistant_tts: str = "breeze",
    banks: Optional[Dict[str, Dict[str, Tuple[Any, ...]]]] = None,
    user_tts: str = "auto",
    model_dir: Optional[str] = None,
    self_tts_workers: int = 1,
    leading_silence: bool = True,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Build real 160 ms Chinese duplex episodes with speaker-disjoint 16 kHz user audio and 24 kHz LiquidCodec."""
    import shutil
    import local_hooks as LH  # local module in same directory

    if assistant_tts not in ASSISTANT_TTS_MODES:
        raise ValueError(f"assistant_tts must be one of {ASSISTANT_TTS_MODES}, got {assistant_tts!r}")

    resolved_user_tts = LH.resolve_user_tts_backend(user_tts)
    active_banks = banks if banks is not None else _build_scaled_banks()
    bc_bank = active_banks.get("backchannel", {s: () for s in SPLITS})
    bi_bank = active_banks.get("barge_in", {s: () for s in SPLITS})
    st_bank = active_banks.get("side_talk", {s: () for s in SPLITS})
    ad_bank = active_banks.get("async_delegation", {s: () for s in SPLITS})
    cr_bank = active_banks.get("compaction_resume", {s: () for s in SPLITS})
    iw_bank = active_banks.get("idle_wait", {s: () for s in SPLITS})
    oqa_bank = active_banks.get("open_qa", {s: () for s in SPLITS})
    eff_model_dir = model_dir if model_dir else LH.default_lfm3_model_source()

    cache_dir = out_dir / "audio_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if reuse_cache_dir is not None:
        src_cache = Path(reuse_cache_dir)
        if src_cache.is_dir() and src_cache.resolve() != cache_dir.resolve():
            subs = ["user_tts_16k"]
            if assistant_tts == "breeze":
                subs.append("assistant_tts_24k")
            else:
                subs.append("assistant_self_tts_lfm3")
            for sub in subs:
                src_sub = src_cache / sub
                dst_sub = cache_dir / sub
                if src_sub.is_dir():
                    dst_sub.mkdir(parents=True, exist_ok=True)
                    for item in src_sub.iterdir():
                        if item.is_file():
                            dst_item = dst_sub / item.name
                            if not dst_item.exists():
                                shutil.copy2(item, dst_item)
            if assistant_tts == "breeze":
                src_lc = src_cache / "liquid_codec_cache.json"
                dst_lc = cache_dir / "liquid_codec_cache.json"
                if src_lc.is_file() and not dst_lc.exists():
                    shutil.copy2(src_lc, dst_lc)
    codec_cache_path = cache_dir / "liquid_codec_cache.json"
    codec_cache: Dict[str, List[List[int]]] = (
        json.loads(codec_cache_path.read_text(encoding="utf-8"))
        if (assistant_tts == "breeze" and codec_cache_path.is_file())
        else {}
    )

    # 1. Collect all (voice, text) user items and all unique assistant phrases
    user_items: List[Tuple[str, str]] = []
    assistant_texts: List[str] = []

    for split in SPLITS:
        for i, sc in enumerate(bc_bank[split]):
            voice = LH.pick_user_voice(split, f"{split}_backchannel_{i:03d}", backend=resolved_user_tts)
            for seg in sc.user_segments:
                user_items.append((voice, seg))
            for _, bc in sc.backchannels:
                assistant_texts.append(bc)
            assistant_texts.append(sc.closing_reply)
        for i, sc in enumerate(bi_bank[split]):
            voice = LH.pick_user_voice(split, f"{split}_barge_in_{i:03d}", backend=resolved_user_tts)
            user_items.append((voice, sc.user_prompt))
            user_items.append((voice, sc.user_barge_in))
            assistant_texts.append(sc.assistant_initial_chunks[0])
            assistant_texts.append("".join(sc.assistant_initial_chunks[1:3]))
            assistant_texts.append("".join(sc.assistant_pivot_chunks))
        for i, sc in enumerate(st_bank[split]):
            voice = LH.pick_user_voice(split, f"{split}_side_talk_{i:03d}", backend=resolved_user_tts)
            for seg in sc.bystander_segments:
                user_items.append((voice, seg))
        for i, sc in enumerate(ad_bank[split]):
            voice = LH.pick_user_voice(split, f"{split}_async_delegation_{i:03d}", backend=resolved_user_tts)
            user_items.append((voice, sc.user_request))
            assistant_texts.append("".join(sc.bridge_speech))
            assistant_texts.append("".join(sc.partial_speech))
            assistant_texts.append("".join(sc.final_speech))
        for i, sc in enumerate(cr_bank[split]):
            voice = LH.pick_user_voice(split, f"{split}_compaction_resume_{i:03d}", backend=resolved_user_tts)
            user_items.append((voice, sc.resume_user_question))
            assistant_texts.append("".join(sc.resume_answer_chunks))
        for i, sc in enumerate(oqa_bank[split]):
            voice = LH.pick_user_voice(split, f"{split}_open_qa_{i:03d}", backend=resolved_user_tts)
            user_items.append((voice, sc.turn1_user))
            user_items.append((voice, sc.turn2_user))
            assistant_texts.append(sc.turn1_assistant)
            assistant_texts.append(sc.turn2_assistant)

    shared_bundle = None
    self_hook = None
    if assistant_tts == "lfm3_self":
        self_hook = LH.Lfm3SelfTtsCodecHook(
            cache_dir=cache_dir, model_dir=eff_model_dir, base_seed=base_seed
        )
        if resolved_user_tts == "lfm3_user":
            f_omni, proc, _, _ = self_hook._ensure_model()
            shared_bundle = (f_omni, proc)

    try:
        user_wav_map = LH.synthesize_user_batch_cached(
            user_items,
            cache_dir,
            sample_rate=AUDIO_IN_SAMPLE_RATE,
            backend=resolved_user_tts,
            model_dir=eff_model_dir,
            loaded_bundle=shared_bundle,
        )
    except Exception as exc:
        if resolved_user_tts == "edge_tts" and user_tts == "auto":
            print(
                f"[synth_zh_duplex] edge_tts failed ({exc}); falling back to lfm3_user GPU TTS.",
                file=sys.stderr,
                flush=True,
            )
            resolved_user_tts = "lfm3_user"
            # Re-map user_items with lfm3_user split-disjoint voices
            user_items = []
            for split in SPLITS:
                for i, sc in enumerate(bc_bank[split]):
                    v = LH.pick_user_voice(split, f"{split}_backchannel_{i:03d}", backend=resolved_user_tts)
                    user_items.extend((v, seg) for seg in sc.user_segments)
                for i, sc in enumerate(bi_bank[split]):
                    v = LH.pick_user_voice(split, f"{split}_barge_in_{i:03d}", backend=resolved_user_tts)
                    user_items.extend([(v, sc.user_prompt), (v, sc.user_barge_in)])
                for i, sc in enumerate(st_bank[split]):
                    v = LH.pick_user_voice(split, f"{split}_side_talk_{i:03d}", backend=resolved_user_tts)
                    user_items.extend((v, seg) for seg in sc.bystander_segments)
                for i, sc in enumerate(ad_bank[split]):
                    v = LH.pick_user_voice(split, f"{split}_async_delegation_{i:03d}", backend=resolved_user_tts)
                    user_items.append((v, sc.user_request))
                for i, sc in enumerate(cr_bank[split]):
                    v = LH.pick_user_voice(split, f"{split}_compaction_resume_{i:03d}", backend=resolved_user_tts)
                    user_items.append((v, sc.resume_user_question))
                for i, sc in enumerate(oqa_bank[split]):
                    v = LH.pick_user_voice(split, f"{split}_open_qa_{i:03d}", backend=resolved_user_tts)
                    user_items.extend([(v, sc.turn1_user), (v, sc.turn2_user)])
            if self_hook is not None and shared_bundle is None:
                f_omni, proc, _, _ = self_hook._ensure_model()
                shared_bundle = (f_omni, proc)
            user_wav_map = LH.synthesize_user_batch_cached(
                user_items,
                cache_dir,
                sample_rate=AUDIO_IN_SAMPLE_RATE,
                backend=resolved_user_tts,
                model_dir=eff_model_dir,
                loaded_bundle=shared_bundle,
            )
        else:
            raise

    # 2. Load trimmed 16 kHz user PCM and build 12.5 Hz assistant LiquidCodec frames
    user_pcm_cache: Dict[Tuple[str, str], List[float]] = {}
    for k, wpath in user_wav_map.items():
        pcm, sr = read_wav_mono_f32(wpath)
        user_pcm_cache[k] = LH.trim_silence(pcm, sr, threshold_db=-38.0, pad_ms=30, min_ms=320)

    self_tts_meta: Optional[Dict[str, Any]] = None
    newly_encoded = 0
    if assistant_tts == "lfm3_self":
        assert self_hook is not None
        self_frames_map, self_tts_meta = self_hook.synthesize_batch_cached(
            assistant_texts, save_every=25, workers=int(self_tts_workers)
        )
        unique_asst_clips = len(self_frames_map)
        newly_encoded = int(self_tts_meta.get("newly_generated_clips", 0))

        def get_asst_pairs(text: str) -> List[List[SpeechFrame]]:
            t = text.strip()
            return _slice_frames_to_pairs(self_frames_map[t], contract.codebook_size)
    else:
        asst_wav_map = LH.synthesize_assistant_breeze_batch_cached(assistant_texts, cache_dir)
        unique_asst_clips = len(asst_wav_map)
        for text, wpath in sorted(asst_wav_map.items()):
            ckey = hashlib.sha256(f"lc_v1|{wpath.name}|{text}".encode("utf-8")).hexdigest()[:16]
            if ckey not in codec_cache:
                frames = LH.encode_wav_to_liquid_codec(wpath, model_dir=eff_model_dir, trim=True)
                codec_cache[ckey] = frames
                newly_encoded += 1

        codec_cache_path.write_text(
            json.dumps(codec_cache, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        def get_asst_pairs(text: str) -> List[List[SpeechFrame]]:
            t = text.strip()
            wpath = asst_wav_map[t]
            ckey = hashlib.sha256(f"lc_v1|{wpath.name}|{t}".encode("utf-8")).hexdigest()[:16]
            return _slice_frames_to_pairs(codec_cache[ckey], contract.codebook_size)

    def get_user_chunks(voice: str, text: str, *, gain: float = 1.0, max_chunks: int = 20) -> List[List[float]]:
        pcm = user_pcm_cache[(voice, text)]
        return _slice_pcm_to_chunks_16k(pcm, min_chunks=2, max_chunks=max_chunks, gain=gain)

    splits: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}
    total_audio_in_chunks = 0
    total_liquid_frames = 0

    def finalize_episode(
        ep_dict: Dict[str, Any],
        chunks: List[DuplexChunk],
        pcm_chunks: List[List[float]],
        voice: Optional[str],
        compacted_segments: Sequence[CompactedSegment] = (),
    ) -> Dict[str, Any]:
        nonlocal total_audio_in_chunks, total_liquid_frames
        assert len(chunks) == len(pcm_chunks)
        ep_id = ep_dict["episode_id"]
        full_pcm: List[float] = []
        rms_list: List[float] = []
        for pc in pcm_chunks:
            validate_audio_in_pcm(pc)
            full_pcm.extend(pc)
            rms_list.append(_chunk_rms_db(pc))
        wav_rel = Path("audio_cache") / f"{ep_id}_user_16k.wav"
        write_wav_ieee_f32(out_dir / wav_rel, full_pcm, sample_rate=AUDIO_IN_SAMPLE_RATE)
        total_audio_in_chunks += len(chunks)
        for ch in chunks:
            if not ch.output.audio.is_silent():
                total_liquid_frames += AUDIO_OUT_FRAMES_PER_CHUNK
        if voice is not None:
            ep_dict["user_voice"] = voice
        ep_dict["audio_in_wav"] = str(wav_rel)
        ep_dict["audio_in_rms_db"] = rms_list
        ep_dict["chunks"] = [c.to_dict() for c in chunks]
        ep_dict["rendered_control_sequence"] = render_episode_control_sequence(
            chunks, compacted_segments, contract.control_tokens
        )
        return ep_dict

    def append_room_silence_chunks(
        ep_id: str,
        chunks_out: List[DuplexChunk],
        pcm_out: List[List[float]],
        start_c_idx: int,
        count: int,
        *,
        base_dbfs: float = -50.0,
        fluctuation_db: float = 2.2,
    ) -> Tuple[int, List[int]]:
        c_idx_cur = start_c_idx
        added: List[int] = []
        for _ in range(count):
            seed = _stable_seed(base_seed, ep_id, c_idx_cur)
            target_db = _room_floor_dbfs_for(
                base_seed, ep_id, c_idx_cur, base_dbfs=base_dbfs, fluctuation_db=fluctuation_db
            )
            ch = DuplexChunk.new(
                c_idx_cur, InputSlot.audio_only(_audio_in_tokens_for(seed, False)), OutputSlot.silent()
            )
            ch.validate(contract)
            chunks_out.append(ch)
            pcm_out.append(_room_floor_pcm(seed, AUDIO_IN_SAMPLES_PER_CHUNK, target_dbfs=target_db))
            added.append(c_idx_cur)
            c_idx_cur += 1
        return c_idx_cur, added

    for split in SPLITS:
        # 1. backchannel
        for i, sc in enumerate(bc_bank[split]):
            ep_id = f"{split}_backchannel_{i:03d}"
            voice = LH.pick_user_voice(split, ep_id, backend=resolved_user_tts)
            chunks: List[DuplexChunk] = []
            pcm_chunks: List[List[float]] = []
            user_active_chunks: List[int] = []
            listening_silent_chunks: List[int] = []
            backchannel_chunks: List[int] = []
            bc_texts_out: List[str] = []
            c_idx = 0

            lead_n = _leading_silence_count(base_seed, ep_id, "backchannel") if leading_silence else 0
            c_idx, leading_silence_chunks = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, lead_n)
            listening_silent_chunks.extend(leading_silence_chunks)

            # Emit 4 user segments as real 160 ms audio; insert single-chunk backchannel at end of seg 0 & seg 2
            bc_seg_map = {0: sc.backchannels[0][1], 2: sc.backchannels[1][1]}
            for seg_i, seg in enumerate(sc.user_segments):
                uch = get_user_chunks(voice, seg, max_chunks=10)
                for sub_i, pc in enumerate(uch):
                    seed = _stable_seed(base_seed, ep_id, c_idx)
                    inp = InputSlot(
                        audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
                        user_text=seg if sub_i == 0 else None,
                    )
                    # Place 160 ms backchannel on the penultimate chunk of seg 0 / seg 2 so next chunk yields silently
                    is_bc = (seg_i in bc_seg_map) and (sub_i == max(0, len(uch) - 2))
                    if is_bc:
                        bc_txt = bc_seg_map[seg_i]
                        bc_pair = get_asst_pairs(bc_txt)[0]
                        out = OutputSlot.spoken(bc_pair, bc_txt)
                        backchannel_chunks.append(c_idx)
                        bc_texts_out.append(bc_txt)
                    else:
                        out = OutputSlot.silent()
                        listening_silent_chunks.append(c_idx)
                    ch = DuplexChunk.new(c_idx, inp, out)
                    ch.validate(contract)
                    chunks.append(ch)
                    pcm_chunks.append(pc)
                    user_active_chunks.append(c_idx)
                    c_idx += 1

            # 1 quiet pause chunk
            c_idx, pause_added = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, 1)
            listening_silent_chunks.extend(pause_added)

            # Full real 24 kHz closing reply across its true 160 ms LiquidCodec chunks
            reply_pairs = get_asst_pairs(sc.closing_reply)
            reply_slices = pace_spoken_text(sc.closing_reply, len(reply_pairs), text_pacing)
            for p_i, pair in enumerate(reply_pairs):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                out = OutputSlot.spoken(pair, reply_slices[p_i])
                ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, False)), out)
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(_room_floor_pcm(seed, AUDIO_IN_SAMPLES_PER_CHUNK))
                c_idx += 1

            # Trailing silent EOS chunks
            eos_chunk_idx = c_idx
            trail_n = _trailing_silence_count(base_seed, ep_id, "backchannel", leading_silence=leading_silence)
            c_idx, trail_added = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, trail_n)
            listening_silent_chunks.extend(trail_added)

            ep = {
                "episode_id": ep_id,
                "split": split,
                "family": "backchannel",
                "cluster_id": sc.cluster_id,
                "topic": sc.topic,
                "compacted_segments": [],
                "annotations": {
                    "leading_silence_chunks": leading_silence_chunks,
                    "user_active_chunks": user_active_chunks,
                    "backchannel_chunk_indices": backchannel_chunks,
                    "listening_silent_chunk_indices": listening_silent_chunks,
                    "expected_backchannel_texts": bc_texts_out,
                    "expected_eos_chunk": eos_chunk_idx,
                },
            }
            splits[split].append(finalize_episode(ep, chunks, pcm_chunks, voice))

        # 2. barge_in
        for i, sc in enumerate(bi_bank[split]):
            ep_id = f"{split}_barge_in_{i:03d}"
            voice = LH.pick_user_voice(split, ep_id, backend=resolved_user_tts)
            chunks = []
            pcm_chunks = []
            c_idx = 0

            # Leading room silence (6-16 chunks = 1.0-2.5 s) -> NEVER unsolicited speech at chunk 0
            lead_n = _leading_silence_count(base_seed, ep_id, "barge_in") if leading_silence else 0
            c_idx, leading_silence_chunks = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, lead_n)

            # User initial question (real 16 kHz, assistant listens silently)
            prompt_uch = get_user_chunks(voice, sc.user_prompt, max_chunks=12)
            for sub_i, pc in enumerate(prompt_uch):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                inp = InputSlot(
                    audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
                    user_text=sc.user_prompt if sub_i == 0 else None,
                )
                ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(pc)
                c_idx += 1

            # Assistant speaks initial clause 0 in full
            init0_text = sc.assistant_initial_chunks[0]
            init0_pairs = get_asst_pairs(init0_text)
            init0_slices = pace_spoken_text(init0_text, len(init0_pairs), text_pacing)
            for p_i, pair in enumerate(init0_pairs):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                out = OutputSlot.spoken(pair, init0_slices[p_i])
                ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, False)), out)
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(_room_floor_pcm(seed, AUDIO_IN_SAMPLES_PER_CHUNK))
                c_idx += 1

            # User barges in while assistant starts clause 1; assistant yields in 1 or 2 chunks (<= 320 ms)
            barge_uch = get_user_chunks(voice, sc.user_barge_in, max_chunks=14)
            yield_chunks = max(1, min(2, sc.yield_chunks))
            barge_in_onset_chunk = c_idx
            assistant_yield_chunk = barge_in_onset_chunk + yield_chunks
            init1_text = "".join(sc.assistant_initial_chunks[1:3])
            init1_pairs = get_asst_pairs(init1_text)
            init1_slices = (
                pace_spoken_text(init1_text, len(init1_pairs), text_pacing)
                if text_pacing in ("incremental", "phrase_burst", "short_burst", "native_6_12")
                else [""] * len(init1_pairs)
            )
            yield_silent_chunks: List[int] = []

            for b_i, pc in enumerate(barge_uch):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                inp = InputSlot(
                    audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
                    user_text=sc.user_barge_in if b_i == 0 else None,
                )
                if b_i < yield_chunks:
                    # Brief overlap during yield latency: include ONLY the incremental text chunk(s)
                    # spoken BEFORE the barge-in cut (never leaking post-barge-in text).
                    pair_idx = min(b_i, len(init1_pairs) - 1)
                    pair = init1_pairs[pair_idx]
                    overlap_txt = init1_slices[pair_idx] if b_i < len(init1_slices) else ""
                    out = OutputSlot.spoken(pair, overlap_txt)
                else:
                    out = OutputSlot.silent()
                    yield_silent_chunks.append(c_idx)
                ch = DuplexChunk.new(c_idx, inp, out)
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(pc)
                c_idx += 1

            # Assistant pivots to answer barge-in directly (full real 24 kHz reply)
            pivot_start_chunk = c_idx
            pivot_text = "".join(sc.assistant_pivot_chunks)
            pivot_pairs = get_asst_pairs(pivot_text)
            pivot_slices = pace_spoken_text(pivot_text, len(pivot_pairs), text_pacing)
            for p_i, pair in enumerate(pivot_pairs):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                out = OutputSlot.spoken(pair, pivot_slices[p_i])
                ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, False)), out)
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(_room_floor_pcm(seed, AUDIO_IN_SAMPLES_PER_CHUNK))
                c_idx += 1

            # Trailing silent EOS chunks (12-16 chunks = 2.0-2.5 s when leading_silence=True)
            eos_chunk_idx = c_idx
            trail_n = _trailing_silence_count(base_seed, ep_id, "barge_in", leading_silence=leading_silence)
            c_idx, _ = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, trail_n)

            ep = {
                "episode_id": ep_id,
                "split": split,
                "family": "barge_in",
                "cluster_id": sc.cluster_id,
                "topic": sc.topic,
                "compacted_segments": [],
                "annotations": {
                    "leading_silence_chunks": leading_silence_chunks,
                    "barge_in_onset_chunk": barge_in_onset_chunk,
                    "assistant_yield_chunk": assistant_yield_chunk,
                    "expected_yield_chunks": yield_chunks,
                    "expected_yield_ms": yield_chunks * CHUNK_MS,
                    "yield_silent_chunks": yield_silent_chunks,
                    "pivot_start_chunk": pivot_start_chunk,
                    "expected_eos_chunk": eos_chunk_idx,
                },
            }
            splits[split].append(finalize_episode(ep, chunks, pcm_chunks, voice))

        # 3. side_talk (strictly silent on every chunk)
        for i, sc in enumerate(st_bank[split]):
            ep_id = f"{split}_side_talk_{i:03d}"
            voice = LH.pick_user_voice(split, ep_id, backend=resolved_user_tts)
            chunks = []
            pcm_chunks = []
            c_idx = 0

            lead_n = _leading_silence_count(base_seed, ep_id, "side_talk") if leading_silence else 0
            c_idx, leading_silence_chunks = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, lead_n)

            for seg_i, seg in enumerate(sc.bystander_segments):
                # Off-axis bystander speech attenuated by -8 dB (~0.40 amplitude)
                uch = get_user_chunks(voice, seg, gain=0.40, max_chunks=10)
                for sub_i, pc in enumerate(uch):
                    seed = _stable_seed(base_seed, ep_id, c_idx)
                    inp = InputSlot(
                        audio_in_tokens=_audio_in_tokens_for(seed, active_speech=False, ambient_only=True),
                        user_text=seg if sub_i == 0 else None,
                        context_text=sc.context_hint if (seg_i == 0 and sub_i == 0) else None,
                    )
                    ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
                    ch.validate(contract)
                    chunks.append(ch)
                    pcm_chunks.append(pc)
                    c_idx += 1
            trail_n = _trailing_silence_count(base_seed, ep_id, "side_talk", leading_silence=leading_silence)
            c_idx, _ = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, trail_n)

            ep = {
                "episode_id": ep_id,
                "split": split,
                "family": "side_talk",
                "cluster_id": sc.cluster_id,
                "topic": sc.topic,
                "compacted_segments": [],
                "annotations": {
                    "leading_silence_chunks": leading_silence_chunks,
                    "side_talk_chunk_indices": list(range(len(chunks))),
                    "expected_spoken_chunks": 0,
                    "expected_eos_chunk": len(chunks) - 1,
                },
            }
            splits[split].append(finalize_episode(ep, chunks, pcm_chunks, voice))

        # 4. async_delegation
        for i, sc in enumerate(ad_bank[split]):
            ep_id = f"{split}_async_delegation_{i:03d}"
            voice = LH.pick_user_voice(split, ep_id, backend=resolved_user_tts)
            chunks = []
            pcm_chunks = []
            c_idx = 0

            lead_n = _leading_silence_count(base_seed, ep_id, "async_delegation") if leading_silence else 0
            c_idx, leading_silence_chunks = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, lead_n)

            req_uch = get_user_chunks(voice, sc.user_request, max_chunks=14)
            for sub_i, pc in enumerate(req_uch):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                inp = InputSlot(
                    audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
                    user_text=sc.user_request if sub_i == 0 else None,
                )
                ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(pc)
                c_idx += 1

            delegation_emit_chunk = c_idx
            if sc.action_kind == "tool_call":
                action = BackgroundAction.tool_call(
                    task_id=sc.task_id, tool_name=sc.tool_or_instruction, arguments=sc.arguments
                )
                payload_source = PayloadSource.TOOL
            else:
                action = BackgroundAction.backend_delegation(
                    task_id=sc.task_id,
                    instruction=sc.tool_or_instruction,
                    context_summary=sc.topic,
                    stream_partial=True,
                )
                payload_source = PayloadSource.BACKEND_DELEGATION

            bridge_text = "".join(sc.bridge_speech)
            bridge_pairs = get_asst_pairs(bridge_text)
            bridge_slices = pace_spoken_text(bridge_text, len(bridge_pairs), text_pacing)
            for p_i, pair in enumerate(bridge_pairs):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                out = OutputSlot.spoken(
                    pair,
                    bridge_slices[p_i],
                    background_actions=[action] if p_i == 0 else [],
                )
                ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, False)), out)
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(_room_floor_pcm(seed, AUDIO_IN_SAMPLES_PER_CHUNK))
                c_idx += 1

            # 1 silent wait chunk
            c_idx, _ = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, 1)

            # Partial arrival + spoken weave
            partial_arrival_chunk = c_idx
            partial_inc_chunks: List[int] = []
            partial_text = "".join(sc.partial_speech)
            partial_pairs = get_asst_pairs(partial_text)
            partial_slices = pace_spoken_text(partial_text, len(partial_pairs), text_pacing)
            for p_i, pair in enumerate(partial_pairs):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                ext = (
                    [
                        ExternalPayload(
                            task_id=sc.task_id,
                            source=payload_source,
                            status=PayloadStatus.PARTIAL,
                            sequence=1,
                            content=sc.partial_payload,
                        )
                    ]
                    if p_i == 0
                    else []
                )
                inp = InputSlot(audio_in_tokens=_audio_in_tokens_for(seed, False), external_payloads=ext)
                out = OutputSlot.spoken(pair, partial_slices[p_i])
                ch = DuplexChunk.new(c_idx, inp, out)
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(_room_floor_pcm(seed, AUDIO_IN_SAMPLES_PER_CHUNK))
                partial_inc_chunks.append(c_idx)
                c_idx += 1

            # Final arrival + spoken synthesis
            final_arrival_chunk = c_idx
            final_inc_chunks: List[int] = []
            final_text = "".join(sc.final_speech)
            final_pairs = get_asst_pairs(final_text)
            final_slices = pace_spoken_text(final_text, len(final_pairs), text_pacing)
            for p_i, pair in enumerate(final_pairs):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                ext = (
                    [
                        ExternalPayload(
                            task_id=sc.task_id,
                            source=payload_source,
                            status=PayloadStatus.FINAL,
                            sequence=2,
                            content=sc.final_payload,
                        )
                    ]
                    if p_i == 0
                    else []
                )
                inp = InputSlot(audio_in_tokens=_audio_in_tokens_for(seed, False), external_payloads=ext)
                out = OutputSlot.spoken(pair, final_slices[p_i])
                ch = DuplexChunk.new(c_idx, inp, out)
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(_room_floor_pcm(seed, AUDIO_IN_SAMPLES_PER_CHUNK))
                final_inc_chunks.append(c_idx)
                c_idx += 1

            # Trailing silent EOS chunks
            eos_chunk_idx = c_idx
            trail_n = _trailing_silence_count(base_seed, ep_id, "async_delegation", leading_silence=leading_silence)
            c_idx, _ = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, trail_n)

            ep = {
                "episode_id": ep_id,
                "split": split,
                "family": "async_delegation",
                "cluster_id": sc.cluster_id,
                "topic": sc.topic,
                "compacted_segments": [],
                "annotations": {
                    "leading_silence_chunks": leading_silence_chunks,
                    "delegation_emit_chunk": delegation_emit_chunk,
                    "expected_action_kind": sc.action_kind,
                    "task_id": sc.task_id,
                    "partial_arrival_chunk": partial_arrival_chunk,
                    "final_arrival_chunk": final_arrival_chunk,
                    "partial_incorporation_chunks": partial_inc_chunks,
                    "final_incorporation_chunks": final_inc_chunks,
                    "required_partial_keywords": list(sc.required_partial_keywords),
                    "required_final_keywords": list(sc.required_final_keywords),
                    "expected_eos_chunk": eos_chunk_idx,
                },
            }
            splits[split].append(finalize_episode(ep, chunks, pcm_chunks, voice))

        # 5. compaction_resume
        for i, sc in enumerate(cr_bank[split]):
            ep_id = f"{split}_compaction_resume_{i:03d}"
            voice = LH.pick_user_voice(split, ep_id, backend=resolved_user_tts)
            hist_chunks = [
                DuplexChunk.new(
                    0,
                    InputSlot(audio_in_tokens=_audio_in_tokens_for(_stable_seed(base_seed, ep_id, "h0"), True), user_text=sc.prior_user),
                    OutputSlot.silent(),
                ),
                DuplexChunk.new(
                    1,
                    InputSlot.audio_only(_audio_in_tokens_for(_stable_seed(base_seed, ep_id, "h1"), False)),
                    OutputSlot.spoken(
                        _spoken_frames_for(_stable_seed(base_seed, ep_id, "h1"), contract.codebook_size),
                        sc.prior_assistant,
                        background_actions=[
                            BackgroundAction.tool_call(
                                task_id=f"{sc.cluster_id}_t0",
                                tool_name=sc.prior_action_tool,
                                arguments={"topic": sc.topic},
                            )
                        ],
                    ),
                ),
                DuplexChunk.new(
                    2,
                    InputSlot(
                        audio_in_tokens=_audio_in_tokens_for(_stable_seed(base_seed, ep_id, "h2"), False),
                        external_payloads=[
                            ExternalPayload(
                                task_id=f"{sc.cluster_id}_t0",
                                source=PayloadSource.TOOL,
                                status=PayloadStatus.FINAL,
                                sequence=1,
                                content=sc.prior_action_result,
                            )
                        ],
                    ),
                    OutputSlot.silent(),
                ),
            ]
            for hc in hist_chunks:
                hc.validate(contract)
            segment = CompactedSegment.fold_chunks(0, hist_chunks)

            chunks = []
            pcm_chunks = []
            c_idx = 3

            lead_n = _leading_silence_count(base_seed, ep_id, "compaction_resume") if leading_silence else 0
            c_idx, leading_silence_chunks = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, lead_n)

            q_uch = get_user_chunks(voice, sc.resume_user_question, max_chunks=12)
            for sub_i, pc in enumerate(q_uch):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                inp = InputSlot(
                    audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
                    user_text=sc.resume_user_question if sub_i == 0 else None,
                )
                ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(pc)
                c_idx += 1

            ans_chunks: List[int] = []
            ans_text = "".join(sc.resume_answer_chunks)
            ans_pairs = get_asst_pairs(ans_text)
            ans_slices = pace_spoken_text(ans_text, len(ans_pairs), text_pacing)
            for p_i, pair in enumerate(ans_pairs):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                out = OutputSlot.spoken(pair, ans_slices[p_i])
                ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, False)), out)
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(_room_floor_pcm(seed, AUDIO_IN_SAMPLES_PER_CHUNK))
                ans_chunks.append(c_idx)
                c_idx += 1

            eos_chunk_idx = c_idx
            trail_n = _trailing_silence_count(base_seed, ep_id, "compaction_resume", leading_silence=leading_silence)
            c_idx, _ = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, trail_n)

            ep = {
                "episode_id": ep_id,
                "split": split,
                "family": "compaction_resume",
                "cluster_id": sc.cluster_id,
                "topic": sc.topic,
                "compacted_segments": [segment.to_dict()],
                "annotations": {
                    "active_start_chunk_index": 3,
                    "leading_silence_chunks": leading_silence_chunks,
                    "answer_chunks": ans_chunks,
                    "required_fact_keywords": list(sc.required_fact_keywords),
                    "expected_eos_chunk": eos_chunk_idx,
                },
            }
            splits[split].append(finalize_episode(ep, chunks, pcm_chunks, voice, [segment]))

        # 6. idle_wait (25-50 chunks = 4-8 s pure quiet room floor -> 100% <|duplex_silent|>)
        for i, sc in enumerate(iw_bank[split]):
            ep_id = f"{split}_idle_wait_{i:03d}"
            dur = max(25, min(50, int(sc.duration_chunks)))
            chunks = []
            pcm_chunks = []
            _, idle_indices = append_room_silence_chunks(
                ep_id,
                chunks,
                pcm_chunks,
                0,
                dur,
                base_dbfs=sc.room_floor_dbfs,
                fluctuation_db=sc.fluctuation_db,
            )
            ep = {
                "episode_id": ep_id,
                "split": split,
                "family": "idle_wait",
                "cluster_id": sc.cluster_id,
                "topic": sc.topic,
                "compacted_segments": [],
                "annotations": {
                    "ambient_profile": sc.ambient_profile,
                    "idle_silence_chunks": idle_indices,
                    "leading_silence_chunks": idle_indices,
                    "expected_spoken_chunks": 0,
                    "expected_eos_chunk": dur - 1,
                },
            }
            splits[split].append(finalize_episode(ep, chunks, pcm_chunks, None))

        # 7. open_qa (natural everyday 2-turn Chinese spoken voice conversation)
        for i, sc in enumerate(oqa_bank[split]):
            ep_id = f"{split}_open_qa_{i:03d}"
            voice = LH.pick_user_voice(split, ep_id, backend=resolved_user_tts)
            chunks = []
            pcm_chunks = []
            c_idx = 0

            # Leading room silence (10-16 chunks = 1.6-2.56 s)
            lead_n = _leading_silence_count(base_seed, ep_id, "open_qa") if leading_silence else 0
            c_idx, leading_silence_chunks = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, lead_n)

            # Turn 1: user asks question (assistant listens silently)
            turn1_user_chunks: List[int] = []
            u1_uch = get_user_chunks(voice, sc.turn1_user, max_chunks=20)
            for sub_i, pc in enumerate(u1_uch):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                inp = InputSlot(
                    audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
                    user_text=sc.turn1_user if sub_i == 0 else None,
                )
                ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(pc)
                turn1_user_chunks.append(c_idx)
                c_idx += 1

            # Turn 1: assistant responds concisely (ending with `。`), then immediately returns to silent
            turn1_asst_chunks: List[int] = []
            a1_pairs = get_asst_pairs(sc.turn1_assistant)
            a1_slices = pace_spoken_text(sc.turn1_assistant, len(a1_pairs), text_pacing)
            for p_i, pair in enumerate(a1_pairs):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                out = OutputSlot.spoken(pair, a1_slices[p_i])
                ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, False)), out)
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(_room_floor_pcm(seed, AUDIO_IN_SAMPLES_PER_CHUNK))
                turn1_asst_chunks.append(c_idx)
                c_idx += 1

            # Quiet mid-turn pause (10-16 chunks = 1.6-2.56 s)
            turn1_eos_chunk = c_idx
            pause_n = _mid_pause_count(base_seed, ep_id) if leading_silence else 2
            c_idx, mid_pause_chunks = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, pause_n)

            # Turn 2: user asks follow-up (assistant listens silently)
            turn2_user_chunks: List[int] = []
            u2_uch = get_user_chunks(voice, sc.turn2_user, max_chunks=20)
            for sub_i, pc in enumerate(u2_uch):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                inp = InputSlot(
                    audio_in_tokens=_audio_in_tokens_for(seed, active_speech=True),
                    user_text=sc.turn2_user if sub_i == 0 else None,
                )
                ch = DuplexChunk.new(c_idx, inp, OutputSlot.silent())
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(pc)
                turn2_user_chunks.append(c_idx)
                c_idx += 1

            # Turn 2: assistant responds concisely (ending with `。`), then trailing silence
            turn2_asst_chunks: List[int] = []
            a2_pairs = get_asst_pairs(sc.turn2_assistant)
            a2_slices = pace_spoken_text(sc.turn2_assistant, len(a2_pairs), text_pacing)
            for p_i, pair in enumerate(a2_pairs):
                seed = _stable_seed(base_seed, ep_id, c_idx)
                out = OutputSlot.spoken(pair, a2_slices[p_i])
                ch = DuplexChunk.new(c_idx, InputSlot.audio_only(_audio_in_tokens_for(seed, False)), out)
                ch.validate(contract)
                chunks.append(ch)
                pcm_chunks.append(_room_floor_pcm(seed, AUDIO_IN_SAMPLES_PER_CHUNK))
                turn2_asst_chunks.append(c_idx)
                c_idx += 1

            # Trailing room silence (~2 s = 12-14 chunks)
            eos_chunk_idx = c_idx
            trail_n = _trailing_silence_count(base_seed, ep_id, "open_qa", leading_silence=leading_silence)
            c_idx, _ = append_room_silence_chunks(ep_id, chunks, pcm_chunks, c_idx, trail_n)

            ep = {
                "episode_id": ep_id,
                "split": split,
                "family": "open_qa",
                "cluster_id": sc.cluster_id,
                "topic": sc.topic,
                "compacted_segments": [],
                "annotations": {
                    "leading_silence_chunks": leading_silence_chunks,
                    "turn1_user_chunks": turn1_user_chunks,
                    "turn1_assistant_chunks": turn1_asst_chunks,
                    "turn1_eos_chunk": turn1_eos_chunk,
                    "mid_pause_chunks": mid_pause_chunks,
                    "turn2_user_chunks": turn2_user_chunks,
                    "turn2_assistant_chunks": turn2_asst_chunks,
                    "expected_eos_chunk": eos_chunk_idx,
                },
            }
            splits[split].append(finalize_episode(ep, chunks, pcm_chunks, voice))

    real_meta: Dict[str, Any] = {
        "pipeline": "local_hooks_real_160ms",
        "text_pacing": text_pacing,
        "leading_silence": bool(leading_silence),
        "user_tts": f"{resolved_user_tts}_speaker_disjoint_16k",
        "assistant_tts": (
            "lfm3_omni_self_tts_native_12.5hz" if assistant_tts == "lfm3_self" else "breeze_tts_2_24k"
        ),
        "model_dir": eff_model_dir,
        "codec": "LiquidCodec_12.5Hz_12cb",
        "unique_user_clips": len(user_wav_map),
        "unique_assistant_clips": unique_asst_clips,
        "newly_encoded_codec_clips": newly_encoded,
        "total_audio_in_chunks": total_audio_in_chunks,
        "total_liquid_codec_frames": total_liquid_frames,
        "user_voices_by_split": {k: list(v) for k, v in LH.get_user_voices_by_split(resolved_user_tts).items()},
    }
    if self_tts_meta is not None:
        real_meta["self_tts_teacher"] = self_tts_meta
    return splits, real_meta


def _load_callable(spec: str) -> Callable[..., Any]:
    if ":" not in spec:
        raise ValueError(f"hook must be 'module:func', got {spec!r}")
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def _apply_real_audio_hooks(
    episodes: List[Dict[str, Any]],
    out_dir: Path,
    contract: DuplexContract,
    tts_hook_spec: Optional[str],
    codec_hook_spec: Optional[str],
) -> Dict[str, Any]:
    """Optional real-mode hook runner with cached WAV/codebook manifest (`audio_cache.json`)."""
    cache_dir = out_dir / "audio_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_manifest_path = cache_dir / "audio_cache.json"
    cache: Dict[str, Any] = (
        json.loads(cache_manifest_path.read_text(encoding="utf-8"))
        if cache_manifest_path.is_file()
        else {"entries": {}}
    )
    tts_fn = _load_callable(tts_hook_spec) if tts_hook_spec else None
    codec_fn = _load_callable(codec_hook_spec) if codec_hook_spec else None

    synthesized_wavs = 0
    encoded_frames = 0
    for ep in episodes:
        ep_id = ep["episode_id"]
        for ch_dict in ep["chunks"]:
            c_idx = ch_dict["chunk_index"]
            key = f"{ep_id}_c{c_idx:04d}"
            user_text = ch_dict["input"].get("user_text")
            if user_text and tts_fn is not None:
                wav_path = cache_dir / f"{key}_in.wav"
                if key not in cache["entries"] or not wav_path.is_file():
                    tts_fn(text=user_text, out_wav=str(wav_path), sample_rate=AUDIO_IN_SAMPLE_RATE)
                    synthesized_wavs += 1
                pcm, sr = read_wav_mono_f32(wav_path)
                cache["entries"][key] = {
                    "wav": str(wav_path.relative_to(out_dir)),
                    "sample_rate": sr,
                    "num_samples": len(pcm),
                }
            spoken_text = ch_dict["output"].get("spoken_text", "")
            if ch_dict["output"]["audio"]["kind"] == "spoken" and spoken_text and codec_fn is not None:
                frames = codec_fn(
                    text=spoken_text,
                    num_frames=AUDIO_OUT_FRAMES_PER_CHUNK,
                    codebook_size=contract.codebook_size,
                )
                validated = [SpeechFrame(codes=[int(c) for c in f]) for f in frames]
                for f in validated:
                    f.validate(contract.codebook_size)
                ch_dict["output"]["audio"]["frames"] = [f.to_dict() for f in validated]
                encoded_frames += len(validated)

    cache_manifest_path.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "cache_manifest": str(cache_manifest_path),
        "tts_hook": tts_hook_spec,
        "codec_hook": codec_hook_spec,
        "synthesized_wavs": synthesized_wavs,
        "encoded_frames": encoded_frames,
    }


def audit_split_leakage(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Strictly verify zero leakage across `train`, `val`, and `test` splits (all 7 v7b families)."""
    clusters: Dict[str, set] = {s: set() for s in SPLITS}
    topics: Dict[str, set] = {s: set() for s in SPLITS}
    user_texts: Dict[str, set] = {s: set() for s in SPLITS}
    spoken_texts: Dict[str, set] = {s: set() for s in SPLITS}
    compacted_texts: Dict[str, set] = {s: set() for s in SPLITS}
    user_voices: Dict[str, set] = {s: set() for s in SPLITS}
    families_seen: Dict[str, set] = {s: set() for s in SPLITS}

    for split_name in SPLITS:
        for ep in splits.get(split_name, []):
            if ep.get("family"):
                families_seen[split_name].add(str(ep["family"]))
            clusters[split_name].add(ep["cluster_id"])
            topics[split_name].add(_normalize_zh_text(ep["topic"]))
            if ep.get("user_voice"):
                user_voices[split_name].add(str(ep["user_voice"]))
            for seg in ep.get("compacted_segments", []):
                norm_seg = _normalize_zh_text(seg.get("rendered_summary", ""))
                if norm_seg:
                    compacted_texts[split_name].add(norm_seg)
            cur_spoken_span: List[str] = []

            def _flush_spoken_span() -> None:
                if not cur_spoken_span:
                    return
                full_span = "".join(cur_spoken_span)
                cur_spoken_span.clear()
                if full_span.strip() and full_span.strip() not in UNIVERSAL_BACKCHANNELS:
                    norm_s = _normalize_zh_text(full_span)
                    if norm_s:
                        spoken_texts[split_name].add(norm_s)

            for ch in ep.get("chunks", []):
                ut = ch["input"].get("user_text")
                if ut:
                    norm_u = _normalize_zh_text(ut)
                    if norm_u:
                        user_texts[split_name].add(norm_u)
                if ch["output"]["audio"]["kind"] == "spoken":
                    st = ch["output"].get("spoken_text", "")
                    cur_spoken_span.append(st)
                else:
                    _flush_spoken_span()
            _flush_spoken_span()
            # Also audit speech transcripts kept in annotations (causal audio-only exports do not
            # inject spoken user transcripts into `InputSlot.user_text`, preventing future leakage).
            for tr in ep.get("annotations", {}).get("user_transcripts", []) or []:
                raw_t = tr.get("text", "") if isinstance(tr, dict) else str(tr)
                norm_u = _normalize_zh_text(raw_t)
                if norm_u:
                    user_texts[split_name].add(norm_u)

    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    overlaps: Dict[str, Dict[str, List[str]]] = {}
    violations = 0
    for name, buckets in (
        ("cluster_id", clusters),
        ("topic", topics),
        ("user_text", user_texts),
        ("spoken_text", spoken_texts),
        ("compacted_summary", compacted_texts),
        ("user_voice", user_voices),
    ):
        overlaps[name] = {}
        for a, b in pairs:
            inter = sorted(buckets[a] & buckets[b])
            overlaps[name][f"{a}_vs_{b}"] = inter
            violations += len(inter)

    return {
        "passed": violations == 0,
        "violation_count": violations,
        "split_counts": {s: len(splits.get(s, [])) for s in SPLITS},
        "families_seen": {s: sorted(families_seen[s]) for s in SPLITS},
        "overlaps": overlaps,
    }


def generate_dataset(
    out_dir: Union[str, Path],
    *,
    mode: str = "smoke",
    seed: int = 20261218,
    contract: Optional[DuplexContract] = None,
    tts_hook: Optional[str] = None,
    codec_hook: Optional[str] = None,
    reuse_cache_dir: Optional[Union[str, Path]] = None,
    text_pacing: str = "incremental",
    assistant_tts: str = "breeze",
    train_episodes: Optional[int] = None,
    val_episodes: Optional[int] = None,
    test_episodes: Optional[int] = None,
    user_tts: str = "auto",
    model_dir: Optional[str] = None,
    self_tts_workers: int = 1,
    leading_silence: bool = True,
) -> Dict[str, Any]:
    """Build and write the complete zero-leakage Chinese 160 ms full-duplex dataset."""
    if mode not in ("smoke", "real"):
        raise ValueError(f"mode must be 'smoke' or 'real', got {mode!r}")
    if text_pacing not in TEXT_PACING_MODES:
        raise ValueError(f"text_pacing must be one of {TEXT_PACING_MODES}, got {text_pacing!r}")
    if assistant_tts not in ASSISTANT_TTS_MODES:
        raise ValueError(f"assistant_tts must be one of {ASSISTANT_TTS_MODES}, got {assistant_tts!r}")
    c = contract if contract is not None else DuplexContract.canonical()
    c.validate()

    banks = _build_scaled_banks(
        train_episodes=train_episodes,
        val_episodes=val_episodes,
        test_episodes=test_episodes,
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    contract_path = c.write_json_file(out / "contract.json")

    real_audio_meta: Optional[Dict[str, Any]] = None
    if mode == "real" and tts_hook is None and codec_hook is None:
        splits, real_audio_meta = _build_real_audio_episodes(
            out,
            c,
            seed,
            reuse_cache_dir=reuse_cache_dir,
            text_pacing=text_pacing,
            assistant_tts=assistant_tts,
            banks=banks,
            user_tts=user_tts,
            model_dir=model_dir,
            self_tts_workers=self_tts_workers,
            leading_silence=leading_silence,
        )
    else:
        splits = {s: [] for s in SPLITS}
        for split_name in SPLITS:
            for i, sc in enumerate(banks["backchannel"][split_name]):
                splits[split_name].append(
                    _build_backchannel_episode(sc, split_name, i, c, seed, leading_silence=leading_silence)
                )
            for i, sc in enumerate(banks["barge_in"][split_name]):
                splits[split_name].append(
                    _build_barge_in_episode(sc, split_name, i, c, seed, leading_silence=leading_silence)
                )
            for i, sc in enumerate(banks["side_talk"][split_name]):
                splits[split_name].append(
                    _build_side_talk_episode(sc, split_name, i, c, seed, leading_silence=leading_silence)
                )
            for i, sc in enumerate(banks["async_delegation"][split_name]):
                splits[split_name].append(
                    _build_async_delegation_episode(sc, split_name, i, c, seed, leading_silence=leading_silence)
                )
            for i, sc in enumerate(banks["compaction_resume"][split_name]):
                splits[split_name].append(
                    _build_compaction_resume_episode(sc, split_name, i, c, seed, leading_silence=leading_silence)
                )
            for i, sc in enumerate(banks["idle_wait"][split_name]):
                splits[split_name].append(_build_idle_wait_episode(sc, split_name, i, c, seed))
            for i, sc in enumerate(banks["open_qa"][split_name]):
                splits[split_name].append(
                    _build_open_qa_episode(sc, split_name, i, c, seed, leading_silence=leading_silence)
                )

        if mode == "real":
            all_eps = [ep for s in SPLITS for ep in splits[s]]
            real_audio_meta = _apply_real_audio_hooks(all_eps, out, c, tts_hook, codec_hook)

    audit = audit_split_leakage(splits)
    if not audit["passed"]:
        raise RuntimeError(f"Split leakage detected: {json.dumps(audit, ensure_ascii=False)}")

    split_files: Dict[str, Dict[str, Any]] = {}
    family_counts: Dict[str, Dict[str, int]] = {}
    for split_name in SPLITS:
        path = out / f"{split_name}.jsonl"
        lines = [json.dumps(ep, ensure_ascii=False) for ep in splits[split_name]]
        payload = ("\n".join(lines) + "\n") if lines else ""
        path.write_text(payload, encoding="utf-8")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        counts = {f: 0 for f in FAMILIES}
        total_chunks = 0
        silent_chunks = 0
        for ep in splits[split_name]:
            counts[ep["family"]] += 1
            for ch in ep["chunks"]:
                total_chunks += 1
                if ch["output"]["audio"]["kind"] == "silent":
                    silent_chunks += 1
        family_counts[split_name] = counts
        split_files[split_name] = {
            "path": path.name,
            "episodes": len(splits[split_name]),
            "total_chunks": total_chunks,
            "silent_chunks": silent_chunks,
            "spoken_chunks": total_chunks - silent_chunks,
            "sha256": sha,
        }

    audit_path = out / "leakage_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest: Dict[str, Any] = {
        "format": c.format,
        "version": c.version,
        "mode": mode,
        "text_pacing": text_pacing,
        "leading_silence": bool(leading_silence),
        "seed": int(seed),
        "chunk_ms": c.chunk_ms,
        "contract_file": contract_path.name,
        "leakage_audit_file": audit_path.name,
        "leakage_passed": audit["passed"],
        "families": list(FAMILIES),
        "splits": split_files,
        "family_counts": family_counts,
    }
    if real_audio_meta is not None:
        manifest["real_audio"] = real_audio_meta

    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output directory for JSONL splits and manifest")
    parser.add_argument("--mode", choices=("smoke", "real"), default="smoke")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--tts-hook", type=str, default=None, help="Optional real-mode 'module:func' TTS hook")
    parser.add_argument("--codec-hook", type=str, default=None, help="Optional real-mode 'module:func' LiquidCodec hook")
    parser.add_argument("--reuse-cache-dir", type=Path, default=None, help="Optional existing audio_cache dir to seed cached WAVs/LiquidCodec")
    parser.add_argument(
        "--text-pacing",
        choices=TEXT_PACING_MODES,
        default="incremental",
        help="Per-chunk spoken_text pacing in real mode (`native_6_12` for v6/v7b; `short_burst` for v5; `phrase_burst` for v4; `incremental` for v3; `chunk0` legacy v2).",
    )
    parser.add_argument(
        "--assistant-tts",
        choices=ASSISTANT_TTS_MODES,
        default="breeze",
        help="Assistant speech teacher in real mode (`lfm3_self` for self-distilled native 12.5 Hz codes; `breeze` legacy).",
    )
    parser.add_argument(
        "--user-tts",
        choices=("auto", "say", "edge_tts", "lfm3_user"),
        default="auto",
        help="User 16 kHz TTS backend in real mode (`auto` -> macOS `say`, or Linux `edge_tts` with `lfm3_user` fallback).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional LFM3-Omni-2B local path or HuggingFace repo ID (e.g. LiquidAI/LFM3-Omni-2B).",
    )
    parser.add_argument("--train-episodes", type=int, default=None, help="Target train episode count (balanced across 7 v7b families).")
    parser.add_argument("--val-episodes", type=int, default=None, help="Target val episode count (balanced across 7 v7b families).")
    parser.add_argument("--test-episodes", type=int, default=None, help="Target test episode count (balanced across 7 v7b families).")
    parser.add_argument("--self-tts-workers", type=int, default=1, help="Parallel GPU worker subprocesses for lfm3_self synthesis (e.g. 4-6 on 80-96 GB GPU).")
    parser.add_argument(
        "--leading-silence",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prepend variable quiet room-floor silence (1.0-3.5 s, -55 to -45 dBFS) before user speech (v7b default ON).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    manifest = generate_dataset(
        args.out,
        mode=args.mode,
        seed=args.seed,
        tts_hook=args.tts_hook,
        codec_hook=args.codec_hook,
        reuse_cache_dir=args.reuse_cache_dir,
        text_pacing=args.text_pacing,
        assistant_tts=args.assistant_tts,
        train_episodes=args.train_episodes,
        val_episodes=args.val_episodes,
        test_episodes=args.test_episodes,
        user_tts=args.user_tts,
        model_dir=args.model,
        self_tts_workers=args.self_tts_workers,
        leading_silence=args.leading_silence,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
