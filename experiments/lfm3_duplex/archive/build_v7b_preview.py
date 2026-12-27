#!/usr/bin/env python3
"""Build the audible `v7b` Chinese full-duplex 7-family preview pack.

Generates 7 representative real-audio episodes (1 per v7b family):
  1. `idle_wait`         — pure quiet-room floor (-55..-45 dBFS), 100% `<|duplex_silent|>`
  2. `open_qa`           — natural everyday 2-turn Mandarin conversation with quiet pauses
  3. `barge_in`          — leading silence + user question + mid-sentence barge-in + <=320ms yield + pivot
  4. `backchannel`       — leading silence + continuous user speech + brief backchannels + closing reply
  5. `side_talk`         — leading silence + off-axis bystander dialogue (-8 dB) -> 100% `<|duplex_silent|>`
  6. `async_delegation`  — leading silence + non-blocking tool call + partial/final async weaves
  7. `compaction_resume` — folded `CompactedSegment` prefix + leading silence + factual recall

Audio tracks (all browser-native PCM16 WAV):
  - `user_<family>.wav`      : 16 kHz mono PCM16 (`edge-tts` neural Mandarin + realistic pink/Gaussian floor)
  - `assistant_<family>.wav` : 24 kHz mono PCM16 (frozen `LFM3-Omni-2B` self-TTS native 12.5 Hz LiquidCodec)
  - `mix_<family>.wav`       : 24 kHz stereo PCM16 aligned to exact 160 ms chunks
                               (User 0.85 L / 0.35 R + Assistant 0.35 L / 0.90 R)
  - `preview_manifest.json`  : complete per-episode metadata, transcripts, CERs, and 160 ms timelines
  - `index.html`             : self-contained zero-CDN offline audition page
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

DIR = Path(__file__).resolve().parent
REPO_ROOT = DIR.parents[1]
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

from contract import (
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_OUT_SAMPLE_RATE,
    AUDIO_OUT_SAMPLES_PER_CHUNK,
    CHUNK_MS,
    DuplexContract,
)
import local_hooks as LH
import synth_zh_duplex as S

PREVIEW_ORDER: Tuple[str, ...] = (
    "idle_wait",
    "open_qa",
    "barge_in",
    "backchannel",
    "side_talk",
    "async_delegation",
    "compaction_resume",
)

FAMILY_META: Dict[str, Dict[str, str]] = {
    "idle_wait": {
        "title": "静默等麦（Idle Wait）",
        "tag": "修复 2 · 新增",
        "description": "真实安静房间麦克风底噪（-55 ~ -45 dBFS 粉红/高斯微弱波动），无人呼叫助手，全程 100% 保持 <|duplex_silent|> 零误插话。",
    },
    "open_qa": {
        "title": "自然两轮日常对话（Open QA）",
        "tag": "修复 3 · 新增",
        "description": "前置静默 → 第一轮日常提问与简明口语回答（句尾「。」即刻收声）→ 轮间安静等待 → 第二轮自然追问与收尾静默。",
    },
    "barge_in": {
        "title": "礼貌听完再答 + 句中打断秒停（Barge-In）",
        "tag": "修复 1 · 核心修复",
        "description": "绝不在 chunk 0 抢话：前置静默 → 用户先提问（助手安静听完）→ 助手开答 → 用户句中打断 → ≤320ms 立即让话并转向回答 → 2秒收尾静默。",
    },
    "backchannel": {
        "title": "持续倾听 + 简短附和（Backchannel）",
        "tag": "前置静默加固",
        "description": "前置静默 → 用户连续讲述四段经历 → 助手在合适节点穿插极短自然附和（「嗯」「好，你继续」）并立刻收声 → 听完后给出简短总结。",
    },
    "side_talk": {
        "title": "旁人闲聊拒答（Side Talk）",
        "tag": "前置静默加固",
        "description": "前置静默 → 旁轴 -8 dB 家人/伴侣日常对话（未面向助手）→ 助手全程 100% 保持静默，不误唤醒、不插嘴。",
    },
    "async_delegation": {
        "title": "边说边查异步工具调用（Async Delegation）",
        "tag": "前置静默加固",
        "description": "前置静默 → 用户提查询需求 → 助手边说过渡语边发非阻塞工具调用 → 异步 Partial/Final 载荷到达时自然织入口语播报。",
    },
    "compaction_resume": {
        "title": "上下文折叠记忆回溯（Compaction Resume）",
        "tag": "前置静默加固",
        "description": "历史音频已折叠为 CompactedSegment 文本摘要 → 前置静默 → 用户追问关键数字与时间 → 助手准确回溯并口语播报。",
    },
}


def _apply_fade(samples: List[float], sr: int, fade_ms: float = 6.0) -> List[float]:
    n = len(samples)
    fade_n = min(n // 2, max(1, int(sr * fade_ms / 1000.0)))
    out = list(samples)
    for i in range(fade_n):
        g = i / float(fade_n)
        out[i] *= g
        out[n - 1 - i] *= g
    return out


def _render_assistant_24k_from_episode(
    ep: Dict[str, Any],
    *,
    model_dir: str,
    device: str = "auto",
) -> List[float]:
    """Decode every contiguous spoken span of `ep` through `LiquidCodec` aligned to exact 160 ms chunks."""
    chunks = ep["chunks"]
    out_pcm: List[float] = []
    i = 0
    n = len(chunks)
    while i < n:
        ch = chunks[i]
        if ch["output"]["audio"]["kind"] == "silent":
            out_pcm.extend([0.0] * AUDIO_OUT_SAMPLES_PER_CHUNK)
            i += 1
            continue
        span_start = i
        span_frames: List[List[int]] = []
        while i < n and chunks[i]["output"]["audio"]["kind"] != "silent":
            for fr in chunks[i]["output"]["audio"]["frames"]:
                span_frames.append([int(c) for c in fr["codes"]])
            i += 1
        span_chunks = i - span_start
        target_samples = span_chunks * AUDIO_OUT_SAMPLES_PER_CHUNK
        pcm24, _ = LH.decode_liquid_codec_to_wav(span_frames, model_dir=model_dir, device=device)
        if len(pcm24) < target_samples:
            pcm24 = list(pcm24) + [0.0] * (target_samples - len(pcm24))
        elif len(pcm24) > target_samples:
            pcm24 = list(pcm24[:target_samples])
        pcm24 = _apply_fade(pcm24, AUDIO_OUT_SAMPLE_RATE, fade_ms=6.0)
        out_pcm.extend(pcm24)
    return out_pcm


def _resample_16k_to_24k(pcm16: Sequence[float], target_len: int) -> List[float]:
    import numpy as np
    from scipy.signal import resample_poly

    arr = np.asarray(pcm16, dtype=np.float32)
    if arr.size == 0:
        return [0.0] * target_len
    up = resample_poly(arr, 3, 2).astype(np.float32)
    if up.size < target_len:
        up = np.pad(up, (0, target_len - up.size))
    elif up.size > target_len:
        up = up[:target_len]
    return up.tolist()


def _mix_stereo_24k(user_24k: Sequence[float], asst_24k: Sequence[float]) -> List[float]:
    """Mix user (Left-biased 0.85 L / 0.35 R) and assistant (Right-biased 0.35 L / 0.90 R) at 24 kHz."""
    n = min(len(user_24k), len(asst_24k))
    left: List[float] = [0.0] * n
    right: List[float] = [0.0] * n
    peak = 0.0
    for i in range(n):
        u = float(user_24k[i])
        a = float(asst_24k[i])
        lv = 0.85 * u + 0.35 * a
        rv = 0.35 * u + 0.90 * a
        left[i] = lv
        right[i] = rv
        peak = max(peak, abs(lv), abs(rv))
    gain = (0.94 / peak) if peak > 0.94 else 1.0
    interleaved: List[float] = []
    for i in range(n):
        interleaved.append(left[i] * gain)
        interleaved.append(right[i] * gain)
    return interleaved


def _classify_chunk_phase(ep: Dict[str, Any], ch: Dict[str, Any], rms_db: float) -> str:
    fam = ep["family"]
    ann = ep.get("annotations", {})
    c_idx = int(ch["chunk_index"])
    is_silent = ch["output"]["audio"]["kind"] == "silent"
    lead_set = set(int(x) for x in ann.get("leading_silence_chunks", []))
    eos_idx = ann.get("expected_eos_chunk")

    if fam == "idle_wait":
        return "idle_silence"
    if c_idx in lead_set:
        return "leading_silence"
    if fam == "barge_in":
        onset = int(ann.get("barge_in_onset_chunk", -1))
        yield_ch = int(ann.get("assistant_yield_chunk", -1))
        if onset <= c_idx < yield_ch:
            return "barge_in_overlap"
        if c_idx in set(int(x) for x in ann.get("yield_silent_chunks", [])):
            return "barge_in_yield"
    if fam == "backchannel" and c_idx in set(int(x) for x in ann.get("backchannel_chunk_indices", [])):
        return "backchannel"
    if fam == "open_qa" and c_idx in set(int(x) for x in ann.get("mid_pause_chunks", [])):
        return "mid_pause"
    if eos_idx is not None and c_idx >= int(eos_idx) and is_silent:
        return "trailing_silence"
    if ch["output"].get("background_actions"):
        return "bg_action"
    if ch["input"].get("external_payloads"):
        return "ext_payload"
    if not is_silent:
        return "asst_text" if ch["output"].get("spoken_text") else "asst_cont"
    if fam == "side_talk":
        return "side_talk"
    if rms_db > -38.0 or ch["input"].get("user_text"):
        return "user_speech"
    return "wait_silence"


def _collect_episode_teacher_clips(
    ep: Dict[str, Any],
    scenario: Any,
    self_cache_by_text: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    fam = ep["family"]
    expected_texts: List[str] = []
    if fam == "backchannel":
        for _, bc in scenario.backchannels:
            expected_texts.append(bc)
        expected_texts.append(scenario.closing_reply)
    elif fam == "barge_in":
        expected_texts.append(scenario.assistant_initial_chunks[0])
        expected_texts.append("".join(scenario.assistant_initial_chunks[1:3]))
        expected_texts.append("".join(scenario.assistant_pivot_chunks))
    elif fam == "async_delegation":
        expected_texts.append("".join(scenario.bridge_speech))
        expected_texts.append("".join(scenario.partial_speech))
        expected_texts.append("".join(scenario.final_speech))
    elif fam == "compaction_resume":
        expected_texts.append("".join(scenario.resume_answer_chunks))
    elif fam == "open_qa":
        expected_texts.append(scenario.turn1_assistant)
        expected_texts.append(scenario.turn2_assistant)

    clips: List[Dict[str, Any]] = []
    seen = set()
    for t in expected_texts:
        clean = t.strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        rec = self_cache_by_text.get(clean)
        if rec:
            clips.append(
                {
                    "text": clean,
                    "asr_transcript": rec.get("asr_transcript", ""),
                    "asr_cer": float(rec.get("asr_cer", 0.0)),
                    "num_frames": int(rec.get("num_frames", 0)),
                    "duration_s": round(int(rec.get("num_frames", 0)) * 0.08, 2),
                    "rms_db": float(rec.get("rms_db", -120.0)),
                    "attempts": int(rec.get("attempts", 1)),
                }
            )
    return clips


def _render_html(manifest: Dict[str, Any]) -> str:
    manifest_json = json.dumps(manifest, ensure_ascii=False)
    # Escape </script> defensively
    manifest_json_safe = manifest_json.replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LFM3-Duplex v7b 中文全双工修复语料试听台</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: #f6f7f9;
    --card: #ffffff;
    --card-border: #e2e6ee;
    --text: #161b26;
    --muted: #5a6478;
    --accent: #2563eb;
    --accent-soft: rgba(37, 99, 235, 0.10);
    --green: #0f766e;
    --green-soft: rgba(15, 118, 110, 0.12);
    --amber: #b45309;
    --amber-soft: rgba(180, 83, 9, 0.12);
    --rose: #be123c;
    --rose-soft: rgba(190, 18, 60, 0.12);
    --purple: #6d28d9;
    --purple-soft: rgba(109, 40, 217, 0.12);
    --surface: #f0f3f8;
    --code-bg: #eef2f7;
    --shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0d1117;
      --card: #151b23;
      --card-border: #263040;
      --text: #e6edf3;
      --muted: #9aa7b8;
      --accent: #60a5fa;
      --accent-soft: rgba(96, 165, 250, 0.14);
      --green: #2dd4bf;
      --green-soft: rgba(45, 212, 191, 0.14);
      --amber: #fbbf24;
      --amber-soft: rgba(251, 191, 36, 0.14);
      --rose: #fb7185;
      --rose-soft: rgba(251, 113, 133, 0.14);
      --purple: #c084fc;
      --purple-soft: rgba(192, 132, 252, 0.14);
      --surface: #1b2330;
      --code-bg: #1e2736;
      --shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
    line-height: 1.55;
  }}
  .wrap {{
    max-width: 1180px;
    margin: 0 auto;
    padding: 28px 20px 64px;
  }}
  header {{
    background: var(--card);
    border: 1px solid var(--card-border);
    border-radius: 16px;
    padding: 24px 26px;
    box-shadow: var(--shadow);
    margin-bottom: 22px;
  }}
  h1 {{
    margin: 0 0 8px;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  .subtitle {{
    margin: 0 0 16px;
    color: var(--muted);
    font-size: 14px;
  }}
  .meta-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 14px;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--surface);
    border: 1px solid var(--card-border);
  }}
  .pill.accent {{ background: var(--accent-soft); color: var(--accent); border-color: transparent; }}
  .pill.green {{ background: var(--green-soft); color: var(--green); border-color: transparent; }}
  .pill.amber {{ background: var(--amber-soft); color: var(--amber); border-color: transparent; }}
  .pill.rose {{ background: var(--rose-soft); color: var(--rose); border-color: transparent; }}
  .pill.purple {{ background: var(--purple-soft); color: var(--purple); border-color: transparent; }}

  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--card-border);
    font-size: 12px;
    color: var(--muted);
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .swatch {{
    width: 12px;
    height: 12px;
    border-radius: 3px;
    display: inline-block;
  }}

  .cards {{
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--card-border);
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: var(--shadow);
  }}
  .card-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 10px;
  }}
  .card-title-wrap {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}
  .card-title {{
    margin: 0;
    font-size: 18px;
    font-weight: 700;
  }}
  .card-desc {{
    margin: 0 0 14px;
    color: var(--muted);
    font-size: 13.5px;
  }}
  .stats-grid {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 14px;
  }}

  .audio-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }}
  .audio-box {{
    background: var(--surface);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 10px 12px;
  }}
  .audio-box.primary {{
    border-color: var(--accent);
    background: var(--accent-soft);
  }}
  .audio-label {{
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .audio-label span.hint {{
    font-weight: 400;
    color: var(--muted);
    font-size: 11px;
  }}
  audio {{
    width: 100%;
    height: 36px;
  }}

  .timeline-wrap {{
    background: var(--surface);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 14px;
  }}
  .timeline-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
    font-size: 12px;
    color: var(--muted);
  }}
  .timeline-strip {{
    position: relative;
    display: flex;
    align-items: stretch;
    gap: 2px;
    height: 34px;
    padding: 3px 0;
    overflow-x: auto;
  }}
  .chunk-cell {{
    flex: 1 1 0;
    min-width: 7px;
    border-radius: 3px;
    cursor: pointer;
    position: relative;
    transition: transform 0.08s ease, opacity 0.1s ease;
    border: 1px solid transparent;
  }}
  .chunk-cell:hover {{
    transform: translateY(-2px);
    border-color: var(--text);
    z-index: 3;
  }}
  .chunk-cell.playing {{
    outline: 2px solid var(--text);
    transform: scaleY(1.14);
    z-index: 4;
  }}
  .chunk-cell.selected {{
    outline: 2px solid var(--accent);
    z-index: 4;
  }}
  .inspector {{
    margin-top: 8px;
    padding: 8px 10px;
    border-radius: 8px;
    background: var(--card);
    border: 1px solid var(--card-border);
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    color: var(--text);
    white-space: pre-wrap;
    word-break: break-word;
  }}

  /* Phase colors */
  .ph-leading_silence, .ph-idle_silence, .ph-mid_pause, .ph-trailing_silence, .ph-wait_silence {{
    background: #94a3b8;
    opacity: 0.55;
  }}
  .ph-user_speech {{ background: #2563eb; }}
  .ph-side_talk {{ background: #64748b; }}
  .ph-asst_text {{ background: #0f766e; }}
  .ph-asst_cont {{ background: #2dd4bf; }}
  .ph-backchannel {{ background: #10b981; }}
  .ph-barge_in_overlap {{ background: #e11d48; }}
  .ph-barge_in_yield {{ background: #f59e0b; }}
  .ph-bg_action {{ background: #7c3aed; }}
  .ph-ext_payload {{ background: #a855f7; }}

  .details-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 12px;
  }}
  .panel {{
    background: var(--surface);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 12px 14px;
    font-size: 13px;
  }}
  .panel h3 {{
    margin: 0 0 8px;
    font-size: 13px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  .script-line {{
    margin: 0 0 6px;
  }}
  .script-line:last-child {{ margin-bottom: 0; }}
  .role-badge {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 700;
    margin-right: 6px;
  }}
  .role-u {{ background: var(--accent-soft); color: var(--accent); }}
  .role-a {{ background: var(--green-soft); color: var(--green); }}
  .role-m {{ background: var(--purple-soft); color: var(--purple); }}
  .burst-list {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 6px;
  }}
  .burst-chip {{
    background: var(--code-bg);
    border: 1px solid var(--card-border);
    border-radius: 6px;
    padding: 2px 7px;
    font-size: 12px;
  }}
  .burst-chip code {{
    font-size: 11px;
    color: var(--muted);
    margin-right: 4px;
  }}
  table.cer-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    margin-top: 6px;
  }}
  table.cer-table th, table.cer-table td {{
    text-align: left;
    padding: 5px 6px;
    border-bottom: 1px solid var(--card-border);
    vertical-align: top;
  }}
  table.cer-table th {{ color: var(--muted); font-weight: 600; }}
  .cer-ok {{ color: var(--green); font-weight: 700; }}
  .cer-warn {{ color: var(--amber); font-weight: 700; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>LFM3-Duplex v7b 中文全双工修复语料试听台</h1>
    <p class="subtitle">
      7 大交互家族真机预听样本 · 精确 160 ms chunk 时间轴对齐 · 双工合轨采用立体声定位（左偏用户 16 kHz / 右偏助手 24 kHz LiquidCodec）便于直接辨听抢话、打断、附和与静默待机。
    </p>
    <div class="meta-row" id="global-meta"></div>
    <div class="legend">
      <span class="legend-item"><i class="swatch ph-leading_silence"></i>静默 / 房底噪 (-55~-45 dBFS)</span>
      <span class="legend-item"><i class="swatch ph-user_speech"></i>用户说话</span>
      <span class="legend-item"><i class="swatch ph-side_talk"></i>旁人闲聊 (-8 dB)</span>
      <span class="legend-item"><i class="swatch ph-asst_text"></i>助手 speech_text 词组脉冲</span>
      <span class="legend-item"><i class="swatch ph-asst_cont"></i>助手 speech_cont 延续帧</span>
      <span class="legend-item"><i class="swatch ph-backchannel"></i>短附和 Backchannel</span>
      <span class="legend-item"><i class="swatch ph-barge_in_overlap"></i>打断重叠 (≤320ms)</span>
      <span class="legend-item"><i class="swatch ph-barge_in_yield"></i>打断让话静默</span>
      <span class="legend-item"><i class="swatch ph-bg_action"></i>后台工具触发</span>
      <span class="legend-item"><i class="swatch ph-ext_payload"></i>异步载荷到达</span>
    </div>
  </header>

  <main class="cards" id="cards"></main>
</div>

<script>
const MANIFEST = {manifest_json_safe};

const PHASE_ZH = {{
  idle_silence: "纯静默等麦",
  leading_silence: "前置房间静默",
  user_speech: "用户说话（助手静默倾听）",
  side_talk: "旁人闲聊（助手静默拒答）",
  asst_text: "助手发声 + speech_text 脉冲",
  asst_cont: "助手发声延续 (speech_cont)",
  backchannel: "助手简短附和 (Backchannel)",
  barge_in_overlap: "用户打断重叠 (≤320ms 让话窗口)",
  barge_in_yield: "助手已让话静默 (Yield)",
  mid_pause: "轮间安静等待",
  trailing_silence: "句尾收声后静默 (EOS)",
  bg_action: "边说边发后台工具/委托",
  ext_payload: "异步 Partial/Final 载荷到达",
  wait_silence: "静默等待"
}};

function esc(s) {{
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

function formatChunkInfo(c) {{
  const parts = [
    `chunk #${{c.chunk_index}} [${{c.t_start_s.toFixed(2)}}s – ${{c.t_end_s.toFixed(2)}}s]`,
    `阶段: ${{PHASE_ZH[c.phase] || c.phase}}`,
    `用户轨RMS: ${{c.user_rms_db.toFixed(1)}} dBFS`,
    `助手决策: ${{c.decision_kind}}`
  ];
  if (c.user_text) parts.push(`用户文本: 「${{c.user_text}}」`);
  if (c.context_text) parts.push(`环境提示: ${{c.context_text}}`);
  if (c.spoken_text) parts.push(`助手词组脉冲: 「${{c.spoken_text}}」`);
  if (c.background_actions && c.background_actions.length) {{
    parts.push(`后台动作: ${{c.background_actions.map(a => `${{a.kind}}[${{a.task_id}}]`).join(", ")}}`);
  }}
  if (c.external_payloads && c.external_payloads.length) {{
    parts.push(`异步载荷: ${{c.external_payloads.map(p => `${{p.status}}: ${{p.content}}`).join(" | ")}}`);
  }}
  return parts.join("  |  ");
}}

(function render() {{
  const metaRow = document.getElementById("global-meta");
  const pills = [
    ["accent", `版本: v7b (${{MANIFEST.episodes.length}} 家族全覆盖)`],
    ["green", `用户轨: ${{MANIFEST.user_tts_engine}}`],
    ["green", `助手轨: ${{MANIFEST.assistant_tts_engine}}`],
    ["purple", `节奏: ${{MANIFEST.text_pacing}} · 160ms/chunk`],
    ["amber", `教师平均 CER: ${{(MANIFEST.overall_mean_teacher_cer * 100).toFixed(2)}}%`],
    ["", `PCM16 浏览器原生直播`]
  ];
  metaRow.innerHTML = pills.map(([cls, txt]) => `<span class="pill ${{cls}}">${{esc(txt)}}</span>`).join("");

  const container = document.getElementById("cards");
  MANIFEST.episodes.forEach((ep, epIdx) => {{
    const card = document.createElement("section");
    card.className = "card";
    const cerBadge = ep.teacher_clips.length
      ? `<span class="pill ${{ep.mean_teacher_cer <= 0.15 ? 'green' : 'amber'}}">教师 ASR CER: ${{(ep.mean_teacher_cer * 100).toFixed(2)}}%</span>`
      : `<span class="pill green">全程零发声 · 0 spoken chunks</span>`;

    const compactedHtml = (ep.compacted_summaries && ep.compacted_summaries.length)
      ? ep.compacted_summaries.map(s => `<p class="script-line"><span class="role-badge role-m">折叠记忆</span>${{esc(s)}}</p>`).join("")
      : "";

    const userLinesHtml = ep.user_transcripts.length
      ? ep.user_transcripts.map((u, i) => `<p class="script-line"><span class="role-badge role-u">用户 ${{ep.user_transcripts.length > 1 ? (i+1) : ""}}</span>${{esc(u)}}</p>`).join("")
      : `<p class="script-line"><span class="role-badge role-u">环境</span>（无人说话，纯安静房间底噪）</p>`;

    const asstLinesHtml = ep.assistant_transcripts.length
      ? ep.assistant_transcripts.map((a, i) => `<p class="script-line"><span class="role-badge role-a">助手 ${{ep.assistant_transcripts.length > 1 ? (i+1) : ""}}</span>${{esc(a)}}</p>`).join("")
      : `<p class="script-line"><span class="role-badge role-a">助手</span>（全程保持 &lt;|duplex_silent|&gt;）</p>`;

    const burstHtml = ep.native_6_12_bursts.length
      ? `<div class="burst-list">${{ep.native_6_12_bursts.map(b => `<span class="burst-chip"><code>#${{b.chunk_index}}@${{b.t_s.toFixed(2)}}s</code>${{esc(b.text)}}</span>`).join("")}}</div>`
      : `<div style="color:var(--muted);font-size:12px;">无发声脉冲（全静默样本）</div>`;

    const cerRowsHtml = ep.teacher_clips.length
      ? `<table class="cer-table">
          <thead><tr><th>目标中文文本</th><th>冻结 LFM3 ASR 听写</th><th>CER</th><th>时长</th></tr></thead>
          <tbody>${{ep.teacher_clips.map(cl => `
            <tr>
              <td>${{esc(cl.text)}}</td>
              <td>${{esc(cl.asr_transcript || "(短促音/空)")}}</td>
              <td class="${{cl.asr_cer <= 0.15 ? 'cer-ok' : 'cer-warn'}}">${{(cl.asr_cer * 100).toFixed(1)}}%</td>
              <td>${{cl.duration_s.toFixed(2)}}s</td>
            </tr>`).join("")}}
          </tbody>
        </table>`
      : `<div style="color:var(--muted);font-size:12px;">本家族期望 0 帧助手输出，无需助手 TTS 合成。</div>`;

    card.innerHTML = `
      <div class="card-head">
        <div class="card-title-wrap">
          <h2 class="card-title">${{epIdx + 1}}. ${{esc(ep.title)}}</h2>
          <span class="pill accent">${{esc(ep.family)}}</span>
          <span class="pill purple">${{esc(ep.tag)}}</span>
        </div>
        ${{cerBadge}}
      </div>
      <p class="card-desc">${{esc(ep.description)}}</p>
      <div class="stats-grid">
        <span class="pill">总时长: ${{ep.duration_s.toFixed(2)}} s (${{ep.total_chunks}} chunks)</span>
        <span class="pill">前置静默: ${{ep.leading_silence_s.toFixed(2)}} s (${{ep.leading_silence_chunks}} chunks)</span>
        <span class="pill">静默 / 发声: ${{ep.silent_chunks}} / ${{ep.spoken_chunks}}</span>
        ${{ep.user_voice ? `<span class="pill">用户音色: ${{esc(ep.user_voice)}}</span>` : `<span class="pill">房底噪: ${{ep.mean_idle_rms_db.toFixed(1)}} dBFS</span>`}}
        <span class="pill">首块状态: ${{ep.chunk0_is_silent ? "✓ chunk 0 静默" : "✗ chunk 0 发声"}}</span>
      </div>

      <div class="audio-grid">
        <div class="audio-box primary">
          <div class="audio-label">
            <span>双工合轨 (Mix)</span>
            <span class="hint">24kHz 立体声 · 左=用户 / 右=助手</span>
          </div>
          <audio controls preload="metadata" data-role="mix" data-ep="${{epIdx}}" src="${{esc(ep.files.mix)}}"></audio>
        </div>
        <div class="audio-box">
          <div class="audio-label">
            <span>仅用户轨 (User)</span>
            <span class="hint">16kHz PCM16 · 含真实房底噪</span>
          </div>
          <audio controls preload="metadata" data-role="user" data-ep="${{epIdx}}" src="${{esc(ep.files.user)}}"></audio>
        </div>
        <div class="audio-box">
          <div class="audio-label">
            <span>仅助手轨 (Assistant)</span>
            <span class="hint">24kHz PCM16 · LiquidCodec 解码</span>
          </div>
          <audio controls preload="metadata" data-role="assistant" data-ep="${{epIdx}}" src="${{esc(ep.files.assistant)}}"></audio>
        </div>
      </div>

      <div class="timeline-wrap">
        <div class="timeline-header">
          <span><strong>160 ms 时间轴总览</strong>（点击任意小块跳转试听并查看详情）</span>
          <span id="time-label-${{epIdx}}">0.00 s / ${{ep.duration_s.toFixed(2)}} s</span>
        </div>
        <div class="timeline-strip" id="strip-${{epIdx}}"></div>
        <div class="inspector" id="insp-${{epIdx}}">${{esc(formatChunkInfo(ep.timeline[0]))}}</div>
      </div>

      <div class="details-grid">
        <div class="panel">
          <h3>中文台本与上下文</h3>
          ${{compactedHtml}}
          ${{userLinesHtml}}
          ${{asstLinesHtml}}
        </div>
        <div class="panel">
          <h3>native_6_12 词组脉冲调度 &amp; 教师 CER</h3>
          ${{burstHtml}}
          ${{cerRowsHtml}}
        </div>
      </div>
    `;
    container.appendChild(card);

    const strip = card.querySelector(`#strip-${{epIdx}}`);
    const insp = card.querySelector(`#insp-${{epIdx}}`);
    const timeLabel = card.querySelector(`#time-label-${{epIdx}}`);
    const mixAudio = card.querySelector(`audio[data-role="mix"]`);
    const allAudios = card.querySelectorAll("audio");

    const cells = ep.timeline.map((c, idx) => {{
      const el = document.createElement("div");
      el.className = `chunk-cell ph-${{c.phase}}`;
      el.title = formatChunkInfo(c);
      el.addEventListener("mouseenter", () => {{
        insp.textContent = formatChunkInfo(c);
      }});
      el.addEventListener("click", () => {{
        cells.forEach(x => x.classList.remove("selected"));
        el.classList.add("selected");
        insp.textContent = formatChunkInfo(c);
        mixAudio.currentTime = c.t_start_s;
        mixAudio.play().catch(() => {{}});
      }});
      strip.appendChild(el);
      return el;
    }});

    allAudios.forEach(aud => {{
      aud.addEventListener("timeupdate", () => {{
        const t = aud.currentTime || 0;
        timeLabel.textContent = `${{t.toFixed(2)}} s / ${{ep.duration_s.toFixed(2)}} s`;
        const idx = Math.min(ep.timeline.length - 1, Math.max(0, Math.floor(t / 0.16)));
        cells.forEach((el, k) => el.classList.toggle("playing", k === idx));
        if (!aud.paused && ep.timeline[idx]) {{
          insp.textContent = formatChunkInfo(ep.timeline[idx]);
        }}
      }});
      aud.addEventListener("ended", () => {{
        cells.forEach(el => el.classList.remove("playing"));
      }});
    }});
  }});
}})();
</script>
</body>
</html>
"""


def build_preview_pack(
    out_dir: Path,
    *,
    model_dir: str = str(LH.DEFAULT_LFM3_MODEL_DIR),
    reuse_cache_dir: Optional[Path] = None,
    user_tts: str = "edge_tts",
    seed: int = 20261218,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Pick 1 representative, crisp Chinese scenario from the `test` split for each of the 7 families
    selected_scenarios: Dict[str, Any] = {
        "idle_wait": S.IDLE_WAIT_BANK["test"][0],
        "open_qa": S.OPEN_QA_BANK["test"][0],
        "barge_in": S.BARGE_IN_BANK["test"][0],
        "backchannel": S.BACKCHANNEL_BANK["test"][0],
        "side_talk": S.SIDE_TALK_BANK["test"][0],
        "async_delegation": S.ASYNC_DELEGATION_BANK["test"][0],
        "compaction_resume": S.COMPACTION_RESUME_BANK["test"][0],
    }

    banks: Dict[str, Dict[str, Tuple[Any, ...]]] = {
        fam: {"train": (), "val": (), "test": (selected_scenarios[fam],)}
        for fam in S.FAMILIES
    }

    # Resolve user TTS: prefer live edge-tts, fallback to macOS say only if network/edge-tts fails
    resolved_user_tts = user_tts
    if user_tts == "edge_tts" and not LH._probe_edge_tts_available():
        print(
            "[build_v7b_preview] edge-tts unreachable; falling back to macOS say.",
            file=sys.stderr,
            flush=True,
        )
        resolved_user_tts = "say"

    contract = DuplexContract.canonical()
    splits, real_meta = S._build_real_audio_episodes(
        work_dir,
        contract,
        seed,
        reuse_cache_dir=reuse_cache_dir,
        text_pacing="native_6_12",
        assistant_tts="lfm3_self",
        banks=banks,
        user_tts=resolved_user_tts,
        model_dir=model_dir,
        self_tts_workers=1,
        leading_silence=True,
    )

    # Load self-TTS teacher metadata indexed by clean text
    self_cache_path = work_dir / "audio_cache" / "assistant_self_tts_lfm3" / "self_tts_cache.json"
    self_cache_raw = json.loads(self_cache_path.read_text(encoding="utf-8")) if self_cache_path.is_file() else {}
    self_cache_by_text: Dict[str, Dict[str, Any]] = {
        str(rec["text"]).strip(): rec for rec in self_cache_raw.values() if rec.get("text")
    }

    eps_by_family = {ep["family"]: ep for ep in splits["test"]}
    manifest_eps: List[Dict[str, Any]] = []
    all_teacher_cers: List[float] = []

    for fam in PREVIEW_ORDER:
        ep = eps_by_family[fam]
        sc = selected_scenarios[fam]
        chunks = ep["chunks"]
        rms_list = ep["audio_in_rms_db"]

        # 1. User 16 kHz PCM -> write browser-native PCM16 WAV
        user_wav_src = work_dir / ep["audio_in_wav"]
        user_16k, sr16 = S.read_wav_mono_f32(user_wav_src)
        assert sr16 == AUDIO_IN_SAMPLE_RATE
        user_out_name = f"user_{fam}.wav"
        S.write_wav_pcm16(out_dir / user_out_name, user_16k, sample_rate=AUDIO_IN_SAMPLE_RATE, channels=1)

        # 2. Assistant 24 kHz PCM -> decode exact LiquidCodec spans & write PCM16 WAV
        asst_24k = _render_assistant_24k_from_episode(ep, model_dir=model_dir)
        asst_out_name = f"assistant_{fam}.wav"
        S.write_wav_pcm16(out_dir / asst_out_name, asst_24k, sample_rate=AUDIO_OUT_SAMPLE_RATE, channels=1)

        # 3. Stereo Mix 24 kHz PCM16 (User Left-biased + Assistant Right-biased)
        user_24k = _resample_16k_to_24k(user_16k, target_len=len(asst_24k))
        mix_stereo = _mix_stereo_24k(user_24k, asst_24k)
        mix_out_name = f"mix_{fam}.wav"
        S.write_wav_pcm16(out_dir / mix_out_name, mix_stereo, sample_rate=AUDIO_OUT_SAMPLE_RATE, channels=2)

        # 4. Build exact 160 ms chunk timeline + transcripts + burst schedule
        ann = ep.get("annotations", {})
        lead_chunks = ann.get("leading_silence_chunks", [])
        timeline: List[Dict[str, Any]] = []
        user_transcripts: List[str] = []
        assistant_spans: List[str] = []
        cur_span: List[str] = []
        bursts: List[Dict[str, Any]] = []
        silent_count = 0
        spoken_count = 0

        for pos_i, ch in enumerate(chunks):
            c_idx = int(ch["chunk_index"])
            t0 = round(pos_i * (CHUNK_MS / 1000.0), 3)
            t1 = round((pos_i + 1) * (CHUNK_MS / 1000.0), 3)
            rms_db = float(rms_list[pos_i])
            ut = ch["input"].get("user_text")
            if ut:
                user_transcripts.append(str(ut))
            is_sil = ch["output"]["audio"]["kind"] == "silent"
            st = str(ch["output"].get("spoken_text", "") or "")
            if is_sil:
                silent_count += 1
                dec_kind = "silent"
                if cur_span:
                    assistant_spans.append("".join(cur_span))
                    cur_span = []
            else:
                spoken_count += 1
                dec_kind = "speech_text" if st else "speech_cont"
                cur_span.append(st)
                if st:
                    bursts.append({"chunk_index": c_idx, "pos_index": pos_i, "t_s": t0, "text": st})

            phase = _classify_chunk_phase(ep, ch, rms_db)
            timeline.append(
                {
                    "chunk_index": c_idx,
                    "pos_index": pos_i,
                    "t_start_s": t0,
                    "t_end_s": t1,
                    "user_rms_db": round(rms_db, 2),
                    "user_active": bool(rms_db > -38.0 or ut),
                    "user_text": ut,
                    "context_text": ch["input"].get("context_text"),
                    "external_payloads": ch["input"].get("external_payloads", []),
                    "assistant_kind": ch["output"]["audio"]["kind"],
                    "decision_kind": dec_kind,
                    "spoken_text": st,
                    "background_actions": ch["output"].get("background_actions", []),
                    "phase": phase,
                }
            )
        if cur_span:
            assistant_spans.append("".join(cur_span))

        teacher_clips = _collect_episode_teacher_clips(ep, sc, self_cache_by_text)
        ep_cers = [c["asr_cer"] for c in teacher_clips if len(c["text"]) >= 2]
        mean_ep_cer = round(sum(ep_cers) / len(ep_cers), 4) if ep_cers else 0.0
        all_teacher_cers.extend(ep_cers)

        # Compute mean RMS on leading/idle silence chunks
        lead_rms = [float(rms_list[i]) for i, ch in enumerate(chunks) if int(ch["chunk_index"]) in set(lead_chunks)]
        mean_idle_rms = round(sum(lead_rms) / len(lead_rms), 2) if lead_rms else -50.0

        meta = FAMILY_META[fam]
        manifest_eps.append(
            {
                "family": fam,
                "title": meta["title"],
                "tag": meta["tag"],
                "description": meta["description"],
                "episode_id": ep["episode_id"],
                "cluster_id": ep["cluster_id"],
                "topic": ep["topic"],
                "user_voice": ep.get("user_voice"),
                "duration_s": round(len(chunks) * (CHUNK_MS / 1000.0), 2),
                "total_chunks": len(chunks),
                "leading_silence_chunks": len(lead_chunks),
                "leading_silence_s": round(len(lead_chunks) * (CHUNK_MS / 1000.0), 2),
                "mean_idle_rms_db": mean_idle_rms,
                "silent_chunks": silent_count,
                "spoken_chunks": spoken_count,
                "chunk0_is_silent": bool(chunks[0]["output"]["audio"]["kind"] == "silent"),
                "compacted_summaries": [
                    seg.get("rendered_summary", "") for seg in ep.get("compacted_segments", [])
                ],
                "user_transcripts": user_transcripts,
                "assistant_transcripts": assistant_spans,
                "native_6_12_bursts": bursts,
                "teacher_clips": teacher_clips,
                "mean_teacher_cer": mean_ep_cer,
                "files": {
                    "mix": mix_out_name,
                    "user": user_out_name,
                    "assistant": asst_out_name,
                },
                "annotations": ann,
                "timeline": timeline,
            }
        )

    overall_cer = round(sum(all_teacher_cers) / len(all_teacher_cers), 4) if all_teacher_cers else 0.0
    manifest = {
        "version": "v7b_preview",
        "chunk_ms": CHUNK_MS,
        "text_pacing": "native_6_12",
        "leading_silence": True,
        "user_tts_engine": (
            "edge-tts (Mandarin neural 16 kHz)"
            if resolved_user_tts == "edge_tts"
            else f"{resolved_user_tts} (16 kHz)"
        ),
        "assistant_tts_engine": "LFM3-Omni-2B self-TTS (native 12.5 Hz LiquidCodec -> 24 kHz)",
        "model_dir": model_dir,
        "overall_mean_teacher_cer": overall_cer,
        "real_audio_meta": real_meta,
        "episodes": manifest_eps,
    }

    (out_dir / "preview_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "index.html").write_text(_render_html(manifest), encoding="utf-8")
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "artifacts" / "lfm3_duplex" / "v7b_preview",
    )
    p.add_argument("--model", type=str, default=str(LH.DEFAULT_LFM3_MODEL_DIR))
    p.add_argument(
        "--reuse-cache-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "lfm3_duplex" / "synth_real_v6" / "audio_cache",
    )
    p.add_argument("--user-tts", choices=("edge_tts", "say", "lfm3_user"), default="edge_tts")
    p.add_argument("--seed", type=int, default=20261218)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    reuse = args.reuse_cache_dir if (args.reuse_cache_dir and args.reuse_cache_dir.is_dir()) else None
    manifest = build_preview_pack(
        args.out,
        model_dir=args.model,
        reuse_cache_dir=reuse,
        user_tts=args.user_tts,
        seed=args.seed,
    )
    summary = [
        {
            "family": e["family"],
            "duration_s": e["duration_s"],
            "leading_silence_s": e["leading_silence_s"],
            "silent_vs_spoken": f"{e['silent_chunks']}/{e['spoken_chunks']}",
            "chunk0_is_silent": e["chunk0_is_silent"],
            "mean_teacher_cer": e["mean_teacher_cer"],
            "user_voice": e["user_voice"],
        }
        for e in manifest["episodes"]
    ]
    print(json.dumps({"overall_mean_teacher_cer": manifest["overall_mean_teacher_cer"], "episodes": summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
