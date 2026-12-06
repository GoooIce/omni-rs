#!/usr/bin/env python3
"""Local web voice-recording studio for LFM3-Omni / LoopLFM3 Chinese voice customization.

Serves a zero-dependency web UI on 127.0.0.1 (a browser Secure Context for microphone access),
captures lossless PCM WAV recordings sentence-by-sentence, converts to exact 24 kHz mono
(LiquidCodec / Breeze-TTS-2) and 16 kHz mono (LFM3-Omni AudioEncoder / R2T2 ASR) WAVs,
computes acoustic QC metrics, and maintains artifacts/my_voice/manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import wave
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_HTML_PATH = Path(__file__).resolve().with_name("voice_recorder_ui.html")
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "my_voice"
DEFAULT_R2T2_BIN = REPO_ROOT / "target" / "release" / "r2t2"
DEFAULT_R2T2_MODEL = REPO_ROOT / "models" / "Confucius4-R2T2"

# Zero overlap with docs/eval/chinese-speech-generation-v1.json and
# experiments/looplfm3/basersi_tts_lfm3.py (zh_fit / zh_val / zh_test).
DEFAULT_PROMPTS: List[Dict[str, Any]] = [
    # 一、音色锚点（1-3）
    {
        "id": "zh_01",
        "group": "anchor",
        "group_label": "一、音色锚点",
        "hint": "语速平稳、自然放松，兼作克隆参考候选（建议 5–8 秒）",
        "text": "你好，今天天气挺舒服的，我们慢慢把接下来的几件事捋清楚，不着急，一步一步来就行。",
    },
    {
        "id": "zh_02",
        "group": "anchor",
        "group_label": "一、音色锚点",
        "hint": "元音饱满、叙事口吻，保持平时说话的松弛感",
        "text": "窗外天色刚刚暗下来，街角那家咖啡馆还亮着暖黄色的灯，进去点一杯热美式坐一会儿，整个人都能放松下来。",
    },
    {
        "id": "zh_03",
        "group": "anchor",
        "group_label": "一、音色锚点",
        "hint": "自然解释语气，语调有轻微起伏",
        "text": "如果你觉得刚才那段解释有点绕，没关系，我换个更直白的例子再讲一遍，保证你一听就能明白。",
    },
    # 二、声韵调与发音覆盖（4-15）
    {
        "id": "zh_04",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "注意平翘舌（早/查/站/桌）与轻声（子/一下）",
        "text": "早上出门之前，记得检查一下钥匙、钱包和充电线，免得到车站才发现落在了客厅桌子上。",
    },
    {
        "id": "zh_05",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "平翘舌（四/十/早/晨/三）与前后鼻音",
        "text": "四十岁以后，他越来越习惯早睡早起，每天清晨沿着河岸慢跑三十分钟，精神状态比以前好得多。",
    },
    {
        "id": "zh_06",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "n/l 对比（蓝/理/年）与前鼻音（本/满/半）",
        "text": "蓝色的笔记本里记满了他这半年整理的读书笔记，每一页都贴着不同颜色的小标签。",
    },
    {
        "id": "zh_07",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "f/h 对比（湖/福/风/回/欢/厚）与撮口呼（绿）",
        "text": "湖南和福建的茶风味差别很大，有人偏爱清香回甘的绿茶，也有人更喜欢醇厚耐泡的岩茶。",
    },
    {
        "id": "zh_08",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "多音字「重（chóng）」与平舌音（咱/资）",
        "text": "咱们先别急着下结论，把手里现有的资料重新核对一遍，看看中间是不是漏掉了什么关键细节。",
    },
    {
        "id": "zh_09",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "平翘舌交替（藏/深/炒/常/差）与儿化/口语节奏",
        "text": "这家小饭馆藏在胡同深处，门面不大，但老板炒的家常菜火候特别稳，老主顾隔三差五就来光顾。",
    },
    {
        "id": "zh_10",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "三声变调（只要/理顺/水到/自己）与多音字「调（tiáo）」",
        "text": "只要把核心思路理顺了，后面写代码和调参数其实都是水到渠成的事，用不着自己吓自己。",
    },
    {
        "id": "zh_11",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "叠词轻重音（干干净净、凉丝丝）与「没（méi）」",
        "text": "刚才那场阵雨来得又急又猛，好在没下多久就停了，柏油路面洗得干干净净，风吹过来凉丝丝的。",
    },
    {
        "id": "zh_12",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "自然叙述连读（本来/结果/只好/透气）",
        "text": "他本来打算周末去爬山，结果临时接到同事电话，只好改到下周再约大家一起出门透气。",
    },
    {
        "id": "zh_13",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "前/后鼻音（听/清/音/底/尾/半）与「一」变调",
        "text": "这段录音听起来很清楚，几乎没有什么底噪，不过结尾的地方语速稍微快了一点，可以再缓半拍。",
    },
    {
        "id": "zh_14",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "多音字「行（xíng）」与前后鼻音（巷/常/碰/想）",
        "text": "行走在大街小巷里，常常能碰到意想不到的手艺人和老店铺，这大概就是慢旅行最有意思的地方。",
    },
    {
        "id": "zh_15",
        "group": "phonetic",
        "group_label": "二、声韵调覆盖",
        "hint": "多音字「重（zhòng）」与「一/不」变调",
        "text": "重点不是一次把所有功能都做全，而是先把最常用的那一步打磨顺手，让人愿意天天打开它。",
    },
    # 三、口语对话与语气变化（16-23）
    {
        "id": "zh_16",
        "group": "dialogue",
        "group_label": "三、口语对话",
        "hint": "干脆自然的确认回复，像平时答应朋友一样",
        "text": "好的，没问题，这件事我先记下来，等会儿处理完手头的工作马上提醒你。",
    },
    {
        "id": "zh_17",
        "group": "dialogue",
        "group_label": "三、口语对话",
        "hint": "带疑问升调的口语确认，注意停顿",
        "text": "等等，你刚才说的是周三下午三点，还是周四下午三点？我怕记岔了，跟你再确认一下。",
    },
    {
        "id": "zh_18",
        "group": "dialogue",
        "group_label": "三、口语对话",
        "hint": "清晰分步说明语气，有节奏停顿",
        "text": "简单来说就两步：先把旧配置文件备份到桌面，再重启程序让新设置生效，前后不到一分钟。",
    },
    {
        "id": "zh_19",
        "group": "dialogue",
        "group_label": "三、口语对话",
        "hint": "排查问题时的平实口语解释",
        "text": "这个报错其实挺常见的，多半是因为路径里多了个空格，或者环境变量还没加载进来。",
    },
    {
        "id": "zh_20",
        "group": "dialogue",
        "group_label": "三、口语对话",
        "hint": "先肯定再提建议的对话语气",
        "text": "听起来你的想法挺靠谱的，不过真要上线的话，最好先拿一小批真实数据跑个对比测试。",
    },
    {
        "id": "zh_21",
        "group": "dialogue",
        "group_label": "三、口语对话",
        "hint": "自然思考与谨慎答复语气（「嗯」轻自然带过）",
        "text": "嗯，这个问题我目前不敢百分之百确定，我先去查一下文档里的具体参数，查清楚了再答复你。",
    },
    {
        "id": "zh_22",
        "group": "dialogue",
        "group_label": "三、口语对话",
        "hint": "安抚提醒语气，略带轻松感",
        "text": "别担心，原文件都还好好留着呢，哪怕改坏了也能一键退回上一个版本，不会丢数据的。",
    },
    {
        "id": "zh_23",
        "group": "dialogue",
        "group_label": "三、口语对话",
        "hint": "轻松分享感受的口语感叹",
        "text": "哎，你发现没有，把句子的节奏放慢一点，中间留出自然的换气停顿，听感一下子就舒服多了。",
    },
    # 四、数字、日期、单位与中英混读（24-28）
    {
        "id": "zh_24",
        "group": "numeric",
        "group_label": "四、数字与中英混读",
        "hint": "日期与时间口语读法",
        "text": "会议改在二零二六年十二月十八日上午九点半开始，预计持续四十五分钟，请提前五分钟进房间。",
    },
    {
        "id": "zh_25",
        "group": "numeric",
        "group_label": "四、数字与中英混读",
        "hint": "百分比、小数与温度/分贝单位",
        "text": " 这台设备的电池电量还剩百分之三十八，室内温度大约二十二点五度，运行噪音不到三十分贝。".strip(),
    },
    {
        "id": "zh_26",
        "group": "numeric",
        "group_label": "四、数字与中英混读",
        "hint": "口语金额与减法数字串",
        "text": "订单总金额是三百六十八块五毛，满三百减四十，最后实付三百二十八块五毛。",
    },
    {
        "id": "zh_27",
        "group": "numeric",
        "group_label": "四、数字与中英混读",
        "hint": "多音字「降（jiàng）」与技术指标读法",
        "text": "我们刚在本地跑完一轮性能测试，吞吐量比上周提升了百分之二十五，内存占用还降了一百二十兆。",
    },
    {
        "id": "zh_28",
        "group": "numeric",
        "group_label": "四、数字与中英混读",
        "hint": "常见中英混读（Python / GPU），按你平时的自然读法即可",
        "text": "这段脚本是用 Python 写的，调用本地 GPU 做推理，不用连外网，延迟基本稳定在零点三秒以内。",
    },
]

PCM_WORKLET_JS = """
class PcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input.length > 0 && input[0] && input[0].length > 0) {
      const ch0 = input[0];
      const copy = new Float32Array(ch0.length);
      if (input.length === 1) {
        copy.set(ch0);
      } else {
        const inv = 1 / input.length;
        for (let i = 0; i < ch0.length; i++) {
          let sum = 0;
          for (let c = 0; c < input.length; c++) {
            sum += input[c][i] || 0;
          }
          copy[i] = sum * inv;
        }
      }
      this.port.postMessage(copy, [copy.buffer]);
    }
    return true;
  }
}
registerProcessor('pcm-capture-processor', PcmCaptureProcessor);
""".strip()

ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,48}$")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def analyze_pcm16_wav(path: Path) -> Dict[str, Any]:
    """Read mono/stereo 16-bit PCM WAV and compute duration, RMS dBFS, peak dBFS, clipping, and speech span."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2 or sr <= 0 or n_frames == 0:
        return {
            "sample_rate": sr,
            "channels": n_channels,
            "duration_sec": 0.0,
            "rms_dbfs": -96.0,
            "peak_dbfs": -96.0,
            "clipped_samples": 0,
            "quality": "error",
            "warnings": ["音频为空或格式异常"],
        }

    total_samples = n_frames * n_channels
    samples = struct.unpack(f"<{total_samples}h", raw)
    # Downmix if multi-channel (24k/16k outputs are always mono)
    if n_channels > 1:
        mono = [sum(samples[i : i + n_channels]) / n_channels for i in range(0, total_samples, n_channels)]
    else:
        mono = samples

    peak_int = 0
    clipped = 0
    sq_sum = 0.0
    # Compute active-frame RMS over 20 ms windows to measure voice level accurately despite leading/trailing pauses
    win = max(1, int(sr * 0.02))
    frame_rms_list: List[float] = []
    for i in range(0, len(mono), win):
        seg = mono[i : i + win]
        if not seg:
            continue
        seg_sq = 0.0
        for v in seg:
            av = abs(v)
            if av > peak_int:
                peak_int = av
            if av >= 32700:
                clipped += 1
            nv = v / 32768.0
            seg_sq += nv * nv
        sq_sum += seg_sq
        frame_rms_list.append(math.sqrt(seg_sq / len(seg)))

    duration = n_frames / float(sr)
    overall_rms = math.sqrt(sq_sum / max(1, len(mono)))
    peak_norm = peak_int / 32768.0

    # Active speech frames (> -42 dBFS ~ 0.008)
    active = [r for r in frame_rms_list if r > 0.008]
    active_rms = math.sqrt(sum(r * r for r in active) / len(active)) if active else overall_rms
    active_sec = len(active) * (win / float(sr))

    rms_dbfs = round(20.0 * math.log10(max(active_rms, 1e-5)), 1)
    peak_dbfs = round(20.0 * math.log10(max(peak_norm, 1e-5)), 1)

    warnings: List[str] = []
    if duration < 1.0 or active_sec < 0.6:
        warnings.append("有效人声过短，可能没录进去")
    if clipped >= 3 or peak_dbfs >= -0.3:
        warnings.append("检测到削波爆音，建议稍微离麦远一点重录")
    if rms_dbfs < -34.0:
        warnings.append("音量偏小，建议靠近麦克风或调高输入增益")
    elif rms_dbfs > -8.0:
        warnings.append("整体音量偏大，注意避免失真")

    quality = "warn" if warnings else "ok"
    return {
        "sample_rate": sr,
        "channels": n_channels,
        "duration_sec": round(duration, 2),
        "active_speech_sec": round(active_sec, 2),
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "clipped_samples": clipped,
        "quality": quality,
        "warnings": warnings,
    }


def resample_with_ffmpeg(src_wav: Path, dst_wav: Path, target_sr: int, *, trim_edge_silence: bool = False) -> None:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，无法重采样到 24 kHz / 16 kHz")
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_wav)]
    if trim_edge_silence:
        # Gentle optional edge-silence trim (disabled by default to preserve exact take boundaries)
        cmd += ["-af", "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.15"]
    cmd += [
        "-ac", "1",
        "-ar", str(target_sr),
        "-c:a", "pcm_s16le",
        str(dst_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg 重采样失败: {res.stderr.strip()}")


class VoiceSessionStore:
    """Thread-safe persistent store for prompts, recordings, QC metrics, and manifest.json."""

    def __init__(self, out_dir: Path, r2t2_bin: Optional[Path] = None, r2t2_model: Optional[Path] = None) -> None:
        self.out_dir = out_dir.resolve()
        self.raw_dir = self.out_dir / "raw"
        self.wav24_dir = self.out_dir / "wav24k"
        self.wav16_dir = self.out_dir / "wav16k"
        self.manifest_path = self.out_dir / "manifest.json"
        self.r2t2_bin = r2t2_bin if (r2t2_bin and r2t2_bin.is_file()) else None
        self.r2t2_model = r2t2_model if (r2t2_model and r2t2_model.is_dir()) else None
        self._lock = threading.Lock()
        self._init_dirs_and_manifest()

    def _init_dirs_and_manifest(self) -> None:
        for d in (self.out_dir, self.raw_dir, self.wav24_dir, self.wav16_dir):
            d.mkdir(parents=True, exist_ok=True)
        if not self.manifest_path.exists():
            data = {
                "version": 1,
                "created_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
                "target_sample_rate": 24000,
                "asr_sample_rate": 16000,
                "speaker": "user_custom",
                "items": [
                    {
                        **p,
                        "index": i + 1,
                        "recorded": False,
                        "take": 0,
                        "wav_24k": None,
                        "wav_16k": None,
                        "raw_wav": None,
                        "sha256_24k": None,
                        "qc": None,
                        "asr_check": None,
                        "recorded_at": None,
                    }
                    for i, p in enumerate(DEFAULT_PROMPTS)
                ],
            }
            self._write_manifest_locked(data)
        else:
            # Verify existing files on disk still exist
            data = self._read_manifest_locked()
            changed = False
            for item in data.get("items", []):
                if item.get("recorded") and item.get("wav_24k"):
                    p24 = self.out_dir / item["wav_24k"]
                    if not p24.is_file():
                        item["recorded"] = False
                        item["wav_24k"] = None
                        item["wav_16k"] = None
                        item["raw_wav"] = None
                        item["qc"] = None
                        changed = True
            if changed:
                self._write_manifest_locked(data)

    def _read_manifest_locked(self) -> Dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _write_manifest_locked(self, data: Dict[str, Any]) -> None:
        data["updated_at"] = utc_now_iso()
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            data = self._read_manifest_locked()
        items = data.get("items", [])
        recorded_items = [it for it in items if it.get("recorded")]
        total_sec = round(sum((it.get("qc") or {}).get("duration_sec", 0.0) for it in recorded_items), 2)
        anchor_done = sum(1 for it in recorded_items if it.get("group") == "anchor")
        return {
            **data,
            "out_dir": str(self.out_dir),
            "r2t2_available": bool(self.r2t2_bin and self.r2t2_model),
            "summary": {
                "total": len(items),
                "recorded": len(recorded_items),
                "total_duration_sec": total_sec,
                "anchor_recorded": anchor_done,
            },
        }

    def save_clip(self, clip_id: str, wav_bytes: bytes) -> Dict[str, Any]:
        if not ID_RE.match(clip_id):
            raise ValueError("非法的句段 ID")
        if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
            raise ValueError("上传内容不是有效的 WAV 音频")
        if len(wav_bytes) > 64 * 1024 * 1024:
            raise ValueError("单条录音超过 64 MB 上限")

        with self._lock:
            data = self._read_manifest_locked()
            target = next((it for it in data["items"] if it["id"] == clip_id), None)
            if target is None:
                raise KeyError(f"未找到句段 {clip_id}")

        # Write raw WAV atomically outside lock during ffmpeg conversion
        raw_tmp = self.raw_dir / f".{clip_id}.raw.tmp.wav"
        wav24_tmp = self.wav24_dir / f".{clip_id}.24k.tmp.wav"
        wav16_tmp = self.wav16_dir / f".{clip_id}.16k.tmp.wav"
        raw_path = self.raw_dir / f"{clip_id}.wav"
        wav24_path = self.wav24_dir / f"{clip_id}.wav"
        wav16_path = self.wav16_dir / f"{clip_id}.wav"
        try:
            raw_tmp.write_bytes(wav_bytes)
            resample_with_ffmpeg(raw_tmp, wav24_tmp, 24000)
            resample_with_ffmpeg(raw_tmp, wav16_tmp, 16000)
            qc = analyze_pcm16_wav(wav24_tmp)
            digest = sha256_file(wav24_tmp)

            with self._lock:
                os.replace(raw_tmp, raw_path)
                os.replace(wav24_tmp, wav24_path)
                os.replace(wav16_tmp, wav16_path)
                data = self._read_manifest_locked()
                target = next((it for it in data["items"] if it["id"] == clip_id), None)
                if target is None:
                    raise KeyError(f"未找到句段 {clip_id}")
                target["recorded"] = True
                target["take"] = int(target.get("take") or 0) + 1
                target["raw_wav"] = f"raw/{clip_id}.wav"
                target["wav_24k"] = f"wav24k/{clip_id}.wav"
                target["wav_16k"] = f"wav16k/{clip_id}.wav"
                target["sha256_24k"] = digest
                target["qc"] = qc
                target["asr_check"] = None
                target["recorded_at"] = utc_now_iso()
                self._write_manifest_locked(data)
                return dict(target)
        finally:
            for p in (raw_tmp, wav24_tmp, wav16_tmp):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

    def delete_clip(self, clip_id: str) -> Dict[str, Any]:
        if not ID_RE.match(clip_id):
            raise ValueError("非法的句段 ID")
        with self._lock:
            data = self._read_manifest_locked()
            target = next((it for it in data["items"] if it["id"] == clip_id), None)
            if target is None:
                raise KeyError(f"未找到句段 {clip_id}")
            for p in (
                self.raw_dir / f"{clip_id}.wav",
                self.wav24_dir / f"{clip_id}.wav",
                self.wav16_dir / f"{clip_id}.wav",
            ):
                if p.exists():
                    p.unlink()
            target["recorded"] = False
            target["wav_24k"] = None
            target["wav_16k"] = None
            target["raw_wav"] = None
            target["sha256_24k"] = None
            target["qc"] = None
            target["asr_check"] = None
            target["recorded_at"] = None
            self._write_manifest_locked(data)
            return dict(target)

    def update_text(self, clip_id: str, new_text: str) -> Dict[str, Any]:
        if not ID_RE.match(clip_id):
            raise ValueError("非法的句段 ID")
        cleaned = new_text.strip()
        if not cleaned or len(cleaned) > 300:
            raise ValueError("文本不能为空且不超过 300 字")
        with self._lock:
            data = self._read_manifest_locked()
            target = next((it for it in data["items"] if it["id"] == clip_id), None)
            if target is None:
                raise KeyError(f"未找到句段 {clip_id}")
            target["text"] = cleaned
            self._write_manifest_locked(data)
            return dict(target)

    def add_prompt(self, text: str, group_label: str = "五、自定义补充") -> Dict[str, Any]:
        cleaned = text.strip()
        if not cleaned or len(cleaned) > 300:
            raise ValueError("文本不能为空且不超过 300 字")
        with self._lock:
            data = self._read_manifest_locked()
            items = data["items"]
            existing_ids = {it["id"] for it in items}
            idx = len(items) + 1
            while f"custom_{idx:02d}" in existing_ids:
                idx += 1
            item = {
                "id": f"custom_{idx:02d}",
                "index": len(items) + 1,
                "group": "custom",
                "group_label": group_label,
                "hint": "自定义补充句子",
                "text": cleaned,
                "recorded": False,
                "take": 0,
                "wav_24k": None,
                "wav_16k": None,
                "raw_wav": None,
                "sha256_24k": None,
                "qc": None,
                "asr_check": None,
                "recorded_at": None,
            }
            items.append(item)
            self._write_manifest_locked(data)
            return dict(item)

    def get_clip_wav_path(self, clip_id: str) -> Optional[Path]:
        if not ID_RE.match(clip_id):
            return None
        p = self.wav24_dir / f"{clip_id}.wav"
        return p if p.is_file() else None

    def verify_with_r2t2(self, clip_id: str) -> Dict[str, Any]:
        if not ID_RE.match(clip_id):
            raise ValueError("非法的句段 ID")
        if not self.r2t2_bin or not self.r2t2_model:
            raise RuntimeError("本机未检测到 target/release/r2t2 或 models/Confucius4-R2T2")
        wav16 = self.wav16_dir / f"{clip_id}.wav"
        if not wav16.is_file():
            raise FileNotFoundError("请先录制该句再复核")

        cmd = [
            str(self.r2t2_bin),
            "transcribe",
            "--precision",
            "f32",
            "--model",
            str(self.r2t2_model),
            "--audio",
            str(wav16),
            "--language",
            "Chinese",
            "--text-postprocess",
            "official",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"R2T2 转写失败: {(res.stderr or res.stdout).strip()[:240]}")
        hyp = "".join(ln.strip() for ln in res.stdout.splitlines() if ln.strip())
        check_obj = {"transcript": hyp, "checked_at": utc_now_iso()}

        with self._lock:
            data = self._read_manifest_locked()
            target = next((it for it in data["items"] if it["id"] == clip_id), None)
            if target is not None:
                target["asr_check"] = check_obj
                self._write_manifest_locked(data)
        return check_obj


def make_handler(store: VoiceSessionStore):
    class RecorderHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output compact
            pass

        def _send_bytes(self, code: int, body: bytes, content_type: str, extra_headers: Optional[Dict[str, str]] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, raw, "application/json; charset=utf-8")

        def _read_body(self, max_bytes: int = 64 * 1024 * 1024) -> bytes:
            length = int(self.headers.get("Content-Length") or "0")
            if length < 0 or length > max_bytes:
                raise ValueError("请求体大小超出限制")
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                html_bytes = UI_HTML_PATH.read_bytes()
                self._send_bytes(HTTPStatus.OK, html_bytes, "text/html; charset=utf-8")
                return

            if path == "/pcm-worklet.js":
                self._send_bytes(
                    HTTPStatus.OK,
                    PCM_WORKLET_JS.encode("utf-8"),
                    "application/javascript; charset=utf-8",
                )
                return

            if path == "/api/state":
                self._send_json(HTTPStatus.OK, store.get_state())
                return

            if path.startswith("/api/audio/"):
                clip_id = unquote(path[len("/api/audio/") :])
                wav_path = store.get_clip_wav_path(clip_id)
                if not wav_path:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "音频不存在"})
                    return
                raw = wav_path.read_bytes()
                self._send_bytes(
                    HTTPStatus.OK,
                    raw,
                    "audio/wav",
                    {"Accept-Ranges": "bytes"},
                )
                return

            if path == "/eval":
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", "/eval/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if path in ("/eval/", "/eval/index.html"):
                report_html = store.out_dir / "eval_report" / "index.html"
                if not report_html.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "评测报告尚未生成"})
                    return
                self._send_bytes(HTTPStatus.OK, report_html.read_bytes(), "text/html; charset=utf-8")
                return

            if path.startswith("/eval/audio/"):
                fname = Path(unquote(path[len("/eval/audio/") :])).name
                wav_path = store.out_dir / "eval_report" / "audio" / fname
                if not fname.endswith(".wav") or not wav_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "试听音频不存在"})
                    return
                self._send_bytes(HTTPStatus.OK, wav_path.read_bytes(), "audio/wav", {"Accept-Ranges": "bytes"})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                if path.startswith("/api/clips/"):
                    clip_id = unquote(path[len("/api/clips/") :])
                    body = self._read_body()
                    item = store.save_clip(clip_id, body)
                    self._send_json(HTTPStatus.OK, {"item": item, "summary": store.get_state()["summary"]})
                    return

                if path.startswith("/api/verify/"):
                    clip_id = unquote(path[len("/api/verify/") :])
                    res = store.verify_with_r2t2(clip_id)
                    self._send_json(HTTPStatus.OK, {"asr_check": res})
                    return

                if path.startswith("/api/text/"):
                    clip_id = unquote(path[len("/api/text/") :])
                    payload = json.loads(self._read_body(65536).decode("utf-8"))
                    item = store.update_text(clip_id, str(payload.get("text", "")))
                    self._send_json(HTTPStatus.OK, {"item": item})
                    return

                if path == "/api/prompts":
                    payload = json.loads(self._read_body(65536).decode("utf-8"))
                    item = store.add_prompt(str(payload.get("text", "")))
                    self._send_json(HTTPStatus.CREATED, {"item": item, "summary": store.get_state()["summary"]})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path.startswith("/api/clips/"):
                    clip_id = unquote(path[len("/api/clips/") :])
                    item = store.delete_clip(clip_id)
                    self._send_json(HTTPStatus.OK, {"item": item, "summary": store.get_state()["summary"]})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return RecorderHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Web Voice Recording Studio for LFM3-Omni")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8858, help="Bind port (default: 8858)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for WAVs and manifest.json")
    parser.add_argument("--r2t2-bin", type=Path, default=DEFAULT_R2T2_BIN, help="Optional local R2T2 CLI binary")
    parser.add_argument("--r2t2-model", type=Path, default=DEFAULT_R2T2_MODEL, help="Optional local R2T2 model dir")
    args = parser.parse_args()

    store = VoiceSessionStore(args.out_dir, r2t2_bin=args.r2t2_bin, r2t2_model=args.r2t2_model)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"Voice Recorder Studio running at http://{args.host}:{args.port}/", flush=True)
    print(f"Output directory: {store.out_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
