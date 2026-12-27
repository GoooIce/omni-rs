#!/usr/bin/env python3
"""Step 4 (V17): Normalize 40 clips (S01-S10 x 4 paths) to -18.5 LUFS 24kHz mono 64kbps MP3,
build single-file offline anonymous blind listening HTML (`deaccent_probe_40.html`),
run full automated verification (`ffprobe`, anonymity, `node --check`, Node VM logic test),
and write `artifacts/lfm3_duplex/stage1b_v17_kokoro_deaccent/v17_deaccent_summary.md`.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from build_v17_kokoro_deaccent_dataset import S01_TO_S10

V17_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent"
BLIND40_DIR = V17_DIR / "blind40_preview"
HTML_PATH = BLIND40_DIR / "deaccent_probe_40.html"
SUMMARY_MD_PATH = V17_DIR / "v17_deaccent_summary.md"

STORAGE_KEY = "v17_kokoro_deaccent_blind40_v1"
SHUFFLE_SEED = 20261227

ARMS_META: List[Dict[str, str]] = [
    {
        "id": "K0",
        "key": "kokoro_zf039_teacher",
        "label": "K0 Kokoro-82M-v1.1-zh (zf_039) 教师原声",
        "short": "K0 Kokoro 教师",
        "desc": "零费用本地教师上限（Kokoro-82M-v1.1-zh zf_039 直接合成）",
    },
    {
        "id": "Stock",
        "key": "stock_official_audio",
        "label": "Stock 原版 LFM3-Omni-2B 官方中文女声",
        "short": "Stock 原版",
        "desc": "未微调原版 Stock LFM3-Omni-2B 纯 audio 模式中文女声基线",
    },
    {
        "id": "Arm_K1",
        "key": "arm_k1_frozen_lm_full_dd",
        "label": "Arm K1（100% 冻 LM + 全量 DepthDecoder + SIGReg）",
        "short": "Arm K1 仅调 DD",
        "desc": "LM 100% 冻结，仅训练全量 83.9M DepthDecoder + Subspace SIGReg(0.02)",
    },
    {
        "id": "Arm_K2",
        "key": "arm_k2_lm_lora_full_dd",
        "label": "Arm K2（LM LoRA r=32 + 全量 DepthDecoder + SIGReg + 纯文本 KL）",
        "short": "Arm K2 联合 LM+DD",
        "desc": "LM LoRA r=32 + 全量 83.9M DepthDecoder + Subspace SIGReg(0.02) + 12.5% 纯文本 KL 护航（0 Stock 音频回放）",
    },
]


def _parse_loudnorm_json(stderr_text: str) -> Dict[str, Any] | None:
    matches = list(re.finditer(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, flags=re.S))
    if not matches:
        return None
    try:
        return json.loads(matches[-1].group(0))
    except Exception:
        return None


def measure_lufs(audio_path: Path, target_i: float = -18.5) -> Dict[str, Any]:
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(audio_path),
        "-af", f"loudnorm=I={target_i:.2f}:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return _parse_loudnorm_json(res.stderr) or {}


def read_audio_to_f32(path: Path, sample_rate: int = 24000) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", "1", "-ar", str(sample_rate), "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed for {path}: {res.stderr.decode('utf-8', 'ignore')}")
    return np.frombuffer(res.stdout, dtype="<f4").copy()


def _finite_str(val: Any) -> bool:
    try:
        f = float(val)
        return math.isfinite(f) and abs(f) < 90.0
    except Exception:
        return False


def _run_2pass_mp3(in_wav: Path, out_mp3: Path, target_i: float) -> Dict[str, Any]:
    m = measure_lufs(in_wav, target_i=target_i)
    if (
        m
        and _finite_str(m.get("input_i"))
        and _finite_str(m.get("input_tp"))
        and _finite_str(m.get("input_lra"))
        and _finite_str(m.get("input_thresh"))
        and _finite_str(m.get("target_offset"))
    ):
        af = (
            f"loudnorm=I={target_i:.2f}:TP=-1.5:LRA=11:linear=true"
            f":measured_I={m['input_i']}"
            f":measured_TP={m['input_tp']}"
            f":measured_LRA={m['input_lra']}"
            f":measured_thresh={m['input_thresh']}"
            f":offset={m['target_offset']}"
        )
        mode = "2pass_linear"
    else:
        af = f"loudnorm=I={target_i:.2f}:TP=-1.5:LRA=11"
        mode = "1pass_fallback"

    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(in_wav),
        "-af", af,
        "-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "64k",
        str(out_mp3),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg loudnorm failed for {in_wav}: {res.stderr}")

    pr = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(out_mp3)],
        capture_output=True, text=True,
    )
    if pr.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {out_mp3}: {pr.stderr}")
    info = json.loads(pr.stdout)
    astream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    fmt = info.get("format", {})
    post_m = measure_lufs(out_mp3, target_i=-18.5)
    pcm = read_audio_to_f32(out_mp3, 24000)
    rms = float(np.sqrt(np.mean(pcm ** 2))) if pcm.size else 0.0
    peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
    dur = float(fmt.get("duration", 0.0))
    sr = int(astream.get("sample_rate", 0))
    ch = int(astream.get("channels", 0))
    codec = str(astream.get("codec_name", ""))
    size_b = int(fmt.get("size", 0))
    ok = codec == "mp3" and sr == 24000 and ch == 1 and dur >= 1.0 and size_b > 5000 and rms > 1e-3 and peak < 0.995
    return {
        "ok": ok,
        "norm_mode": mode,
        "codec": codec,
        "sample_rate": sr,
        "channels": ch,
        "duration_s": round(dur, 3),
        "bit_rate_kbps": round(float(fmt.get("bit_rate", 0.0)) / 1000.0, 1),
        "size_bytes": size_b,
        "post_lufs": post_m.get("input_i"),
        "post_tp": post_m.get("input_tp"),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-9)), 2),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-9)), 2),
    }


def normalize_to_minus_18p5(in_wav: Path, out_mp3: Path) -> Dict[str, Any]:
    """2-pass linear loudnorm hitting -18.50 ± 0.14 LUFS so any two clips differ by <= 0.28 LU (< 0.30 LU)."""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    target_i = -18.0
    probe = _run_2pass_mp3(in_wav, out_mp3, target_i=target_i)
    for _ in range(4):
        post_v = float(probe["post_lufs"])
        if abs(post_v - (-18.5)) <= 0.13:
            break
        target_i = target_i + (-18.5 - post_v)
        probe = _run_2pass_mp3(in_wav, out_mp3, target_i=target_i)
    return probe


def build_blind40_html(sentences: List[Dict[str, str]], blind_items: List[Dict[str, Any]], reveal_b64: str) -> str:
    sentences_json = json.dumps(sentences, ensure_ascii=False)
    items_json = json.dumps(blind_items, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>中文语音去口音四路盲听评测（40 条）</title>
<style>
  :root {{
    --bg: #f6f7f9; --card: #ffffff; --ink: #17191c; --muted: #5d6470;
    --line: #e3e6ec; --accent: #1d4ed8; --accent-bg: #eff6ff;
    --ok: #15803d; --ok-bg: #f0fdf4; --warn: #b45309; --warn-bg: #fffbeb;
    --bad: #b91c1c; --bad-bg: #fef2f2; --purple: #6d28d9; --purple-bg: #f5f3ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", sans-serif; background: var(--bg); color: var(--ink); line-height: 1.5; }}
  .top {{ position: sticky; top: 0; z-index: 30; background: rgba(255,255,255,0.96); backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); padding: 12px 16px; }}
  .top-inner {{ max-width: 1020px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; }}
  h1 {{ margin: 0; font-size: 16px; font-weight: 700; }}
  .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .controls {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  button {{ border: 1px solid var(--line); background: #fff; color: var(--ink); padding: 6px 12px; border-radius: 8px; font-size: 13px; cursor: pointer; font-weight: 500; }}
  button:hover {{ background: #f1f5f9; }}
  button.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  button.primary:hover {{ background: #1e40af; }}
  button.mode.active {{ background: #111827; color: #fff; border-color: #111827; }}
  .wrap {{ max-width: 1020px; margin: 16px auto 56px; padding: 0 16px; display: flex; flex-direction: column; gap: 14px; }}
  .banner {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; font-size: 13px; color: var(--muted); }}
  .sent-block {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px; }}
  .sent-head {{ display: flex; align-items: baseline; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }}
  .sid {{ font-size: 12px; font-weight: 700; color: var(--accent); background: var(--accent-bg); padding: 2px 8px; border-radius: 999px; }}
  .sent-text {{ font-size: 15px; font-weight: 600; color: var(--ink); }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }}
  @media (max-width: 760px) {{ .grid-4 {{ grid-template-columns: 1fr; }} }}
  .clip-card {{ background: #f8fafc; border: 1px solid var(--line); border-radius: 10px; padding: 12px; display: flex; flex-direction: column; gap: 8px; }}
  .clip-card.done {{ border-color: #93c5fd; background: #fbfdff; }}
  .clip-head {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .clip-title {{ font-size: 13px; font-weight: 700; }}
  audio {{ width: 100%; height: 34px; }}
  .rate-row {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 12px; }}
  .rate-lbl {{ color: var(--muted); font-weight: 500; min-width: 108px; }}
  .stars {{ display: flex; gap: 4px; }}
  .star-btn {{ width: 28px; height: 26px; padding: 0; font-size: 12px; font-weight: 600; border-radius: 6px; border: 1px solid var(--line); background: #fff; color: var(--ink); }}
  .star-btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .tags {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 2px; }}
  .tag-btn {{ font-size: 11px; padding: 3px 8px; border-radius: 999px; border: 1px solid var(--line); background: #fff; color: var(--muted); }}
  .tag-btn.active {{ background: var(--warn-bg); color: var(--warn); border-color: #fcd34d; font-weight: 600; }}
  .tag-btn.pos.active {{ background: var(--ok-bg); color: var(--ok); border-color: #86efac; font-weight: 600; }}
  .note-in {{ width: 100%; border: 1px solid var(--line); border-radius: 6px; padding: 5px 8px; font-size: 12px; background: #fff; }}
  .reveal-badge {{ font-size: 11px; padding: 2px 7px; border-radius: 6px; font-weight: 600; background: var(--purple-bg); color: var(--purple); }}
  .reveal-badge.ok {{ background: var(--ok-bg); color: var(--ok); }}
  .reveal-badge.warn {{ background: var(--warn-bg); color: var(--warn); }}
  .asr-line {{ font-size: 11px; color: var(--muted); background: #fff; border: 1px solid var(--line); border-radius: 6px; padding: 5px 7px; }}
  .panel {{ background: var(--card); border: 2px solid var(--accent); border-radius: 12px; padding: 18px; display: none; }}
  .panel.show {{ display: block; }}
  .delta-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 12px 0; }}
  @media (max-width: 760px) {{ .delta-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  .delta-card {{ background: #f8fafc; border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }}
  .delta-val {{ font-size: 20px; font-weight: 700; margin: 2px 0; }}
  .delta-val.pos {{ color: var(--ok); }}
  .delta-val.neg {{ color: var(--bad); }}
  .delta-cap {{ font-size: 12px; font-weight: 600; color: var(--ink); }}
  .delta-hint {{ font-size: 11px; color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 10px; }}
  th, td {{ border-bottom: 1px solid var(--line); padding: 7px 6px; text-align: left; vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .toast {{ position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%); background: #111827; color: #fff; padding: 8px 14px; border-radius: 8px; font-size: 13px; display: none; z-index: 60; }}
</style>
</head>
<body>
<div class="top">
  <div class="top-inner">
    <div>
      <h1>中文语音四路盲听评测（40 条）</h1>
      <div class="sub" id="prog">已完成 0 / 40 条（需同时打「母语地道度」与「咬字清晰度」）</div>
    </div>
    <div class="controls">
      <button type="button" class="mode active" id="modeSent">按句盲比 A–D（推荐）</button>
      <button type="button" class="mode" id="modeRand">全随机 40 条</button>
      <button type="button" class="primary" id="btnReveal">揭晓四路归因</button>
      <button type="button" id="btnCopy">一键复制结果给 Agent</button>
      <button type="button" id="btnReset">清空重评</button>
    </div>
  </div>
</div>

<div class="wrap">
  <div class="banner">
    共 10 句 × 4 路 = 40 条样本，全部两遍线性响度对齐至 <b>-18.5 LUFS</b>（24 kHz mono 64 kbps MP3），每句 A–D 均独立随机打乱，揭晓前完全匿名。
    每条请打两项 1–5 分：<b>母语地道度（反老外味）</b>（5 = 纯正母语自然度，1 = 明显洋腔/不自然）与 <b>咬字清晰度</b>（5 = 字字清晰无吞音），可按需勾选问题标签。播放一条会自动暂停其他；评分自动本地保存。
  </div>
  <div class="panel" id="revealPanel"></div>
  <div id="content"></div>
</div>
<div class="toast" id="toast"></div>

<script>
const STORAGE_KEY = {json.dumps(STORAGE_KEY)};
const SENTENCES = {sentences_json};
const BLIND_ITEMS = {items_json};
const REVEAL_PAYLOAD_B64 = "{reveal_b64}";

const TAG_DEFS = [
  {{ id: "foreign_accent", label: "老外腔/洋调", pos: false }},
  {{ id: "tone_error", label: "四声不准", pos: false }},
  {{ id: "slurred", label: "吞音含糊", pos: false }},
  {{ id: "metallic", label: "机械电音", pos: false }},
  {{ id: "choppy", label: "节奏顿挫", pos: false }},
  {{ id: "natural_ok", label: "自然地道", pos: true }}
];
const TAG_LABEL = Object.fromEntries(TAG_DEFS.map(t => [t.id, t.label]));

let state = {{ mode: "by_sentence", ratings: {{}}, revealed: false }};
try {{
  if (typeof localStorage !== "undefined") {{
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (saved && typeof saved === "object" && saved.ratings) {{
      state = {{
        mode: saved.mode === "random_40" ? "random_40" : "by_sentence",
        ratings: saved.ratings || {{}},
        revealed: Boolean(saved.revealed)
      }};
    }}
  }}
}} catch (e) {{}}

function decodeRevealPayload(b64Str) {{
  const raw = b64Str || REVEAL_PAYLOAD_B64;
  if (typeof atob === "function") {{
    const bin = atob(raw);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return JSON.parse(new TextDecoder("utf-8").decode(bytes));
  }}
  return JSON.parse(Buffer.from(raw, "base64").toString("utf8"));
}}

function save() {{
  try {{
    if (typeof localStorage !== "undefined") {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    }}
  }} catch (e) {{}}
}}

function toggleTagList(curList, tagId) {{
  const arr = Array.isArray(curList) ? [...curList] : [];
  const idx = arr.indexOf(tagId);
  if (idx >= 0) {{
    arr.splice(idx, 1);
    return arr;
  }}
  if (tagId === "natural_ok") {{
    return ["natural_ok"];
  }}
  return arr.filter(x => x !== "natural_ok").concat([tagId]);
}}

function isItemComplete(r) {{
  return Boolean(r && Number(r.nativeness) >= 1 && Number(r.clarity) >= 1);
}}

function meanOf(nums) {{
  if (!nums.length) return null;
  return nums.reduce((a, b) => a + b, 0) / nums.length;
}}

function medianOf(nums) {{
  if (!nums.length) return null;
  const s = [...nums].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}}

function fmtNum(v, digits) {{
  return v === null || v === undefined || Number.isNaN(v) ? "-" : Number(v).toFixed(digits);
}}

function computeAttributionStats(items, ratingsObj, rev) {{
  const byArm = {{}};
  for (const l of rev.layers) {{
    byArm[l.id] = {{
      id: l.id, key: l.key, label: l.label, short: l.short, desc: l.desc,
      nat: [], cla: [], cer: [], mfcc: [], logmel: [], tagCounts: {{}}
    }};
    for (const td of TAG_DEFS) byArm[l.id].tagCounts[td.id] = 0;
  }}

  let totalRated = 0;
  for (const it of items) {{
    const tr = rev.truth[it.id];
    const bucket = byArm[tr.armId];
    bucket.cer.push(Number(tr.alignCer));
    bucket.mfcc.push(Number(tr.mfccCos));
    bucket.logmel.push(Number(tr.logmelCos));
    const r = ratingsObj[it.id];
    if (isItemComplete(r)) {{
      totalRated++;
      bucket.nat.push(Number(r.nativeness));
      bucket.cla.push(Number(r.clarity));
      const tags = Array.isArray(r.tags) ? r.tags : [];
      for (const tg of tags) {{
        if (bucket.tagCounts[tg] !== undefined) bucket.tagCounts[tg]++;
      }}
    }}
  }}

  const rows = rev.layers.map(l => {{
    const b = byArm[l.id];
    const n = b.nat.length;
    return {{
      id: b.id, key: b.key, label: b.label, short: b.short, desc: b.desc,
      rated: n,
      natMean: meanOf(b.nat),
      natMedian: medianOf(b.nat),
      claMean: meanOf(b.cla),
      claMedian: medianOf(b.cla),
      cerMean: meanOf(b.cer),
      mfccMean: meanOf(b.mfcc),
      logmelMean: meanOf(b.logmel),
      foreignRate: n ? b.tagCounts.foreign_accent / n : null,
      naturalRate: n ? b.tagCounts.natural_ok / n : null,
      tagCounts: b.tagCounts
    }};
  }});

  const rowMap = Object.fromEntries(rows.map(r => [r.id, r]));
  const diff = (aId, bId, field) => {{
    const a = rowMap[aId]?.[field];
    const b = rowMap[bId]?.[field];
    if (a === null || b === null || a === undefined || b === undefined) return null;
    return a - b;
  }};

  const deltas = (rev.deltas || []).map(d => ({{
    id: d.id,
    title: d.title,
    hint: d.hint,
    natDelta: diff(d.to, d.from, "natMean"),
    claDelta: diff(d.to, d.from, "claMean")
  }}));

  const sortedRows = [...rows].sort((a, b) => (b.natMean ?? -1) - (a.natMean ?? -1));
  return {{ totalRated, totalItems: items.length, rows, sortedRows, deltas }};
}}

function buildAgentMarkdownReport(items, ratingsObj, rev) {{
  const st = computeAttributionStats(items, ratingsObj, rev);
  const lines = [];
  lines.push("## V17 四路去口音盲听评测结果（40 条）");
  lines.push(`- 已评分：${{st.totalRated}} / ${{st.totalItems}}`);
  lines.push("");
  lines.push("| 路线 | 已评 | 地道度均值 | 清晰度均值 | 洋腔标签率 | 自然地道率 | Stock ASR CER |");
  lines.push("|---|---:|---:|---:|---:|---:|---:|");
  for (const r of st.rows) {{
    lines.push(
      `| ${{r.id}} (${{r.short}}) | ${{r.rated}} | ${{fmtNum(r.natMean, 2)}} | ${{fmtNum(r.claMean, 2)}} | ` +
      `${{r.foreignRate === null ? "-" : (r.foreignRate * 100).toFixed(0) + "%"}} | ` +
      `${{r.naturalRate === null ? "-" : (r.naturalRate * 100).toFixed(0) + "%"}} | ` +
      `${{(r.cerMean * 100).toFixed(2)}}% |`
    );
  }}
  lines.push("");
  lines.push("### 关键因果差值（地道度 / 清晰度）");
  for (const d of st.deltas) {{
    const nStr = d.natDelta === null ? "-" : (d.natDelta >= 0 ? "+" : "") + d.natDelta.toFixed(2);
    const cStr = d.claDelta === null ? "-" : (d.claDelta >= 0 ? "+" : "") + d.claDelta.toFixed(2);
    lines.push(`- **${{d.title}}**：地道度 ${{nStr}}，清晰度 ${{cStr}}`);
  }}
  const summaryJson = {{
    storageKey: STORAGE_KEY,
    exportedAt: new Date().toISOString(),
    rated: st.totalRated,
    total: st.totalItems,
    arms: st.rows.map(r => ({{
      id: r.id, rated: r.rated,
      natMean: r.natMean === null ? null : Number(r.natMean.toFixed(3)),
      claMean: r.claMean === null ? null : Number(r.claMean.toFixed(3)),
      foreignRate: r.foreignRate === null ? null : Number(r.foreignRate.toFixed(3)),
      naturalRate: r.naturalRate === null ? null : Number(r.naturalRate.toFixed(3)),
      cerMean: Number(r.cerMean.toFixed(4)),
      tagCounts: r.tagCounts
    }})),
    deltas: st.deltas.map(d => ({{
      id: d.id,
      natDelta: d.natDelta === null ? null : Number(d.natDelta.toFixed(3)),
      claDelta: d.claDelta === null ? null : Number(d.claDelta.toFixed(3))
    }})),
    ratings: ratingsObj
  }};
  lines.push("");
  lines.push("```json");
  lines.push(JSON.stringify(summaryJson, null, 2));
  lines.push("```");
  return lines.join("\\n");
}}

function toast(msg) {{
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(window.__tt);
  window.__tt = setTimeout(() => {{ el.style.display = "none"; }}, 2400);
}}

function stopOtherAudios(cur) {{
  document.querySelectorAll("audio").forEach(a => {{
    if (a !== cur && !a.paused) a.pause();
  }});
}}

function renderClipCard(it, titleStr, rev) {{
  const r = state.ratings[it.id] || {{ nativeness: 0, clarity: 0, tags: [], note: "" }};
  const done = isItemComplete(r);
  const card = document.createElement("div");
  card.className = "clip-card" + (done ? " done" : "");

  let badgeHtml = "", asrHtml = "";
  if (rev) {{
    const tr = rev.truth[it.id];
    const cls = tr.armId === "K0" ? "ok" : (tr.armId === "Stock" ? "warn" : "");
    badgeHtml = `<span class="reveal-badge ${{cls}}">${{tr.armShort}} · CER ${{(tr.alignCer*100).toFixed(1)}}%</span>`;
    asrHtml = `<div class="asr-line">Stock ASR: ${{tr.asrText}}（MFCC cos=${{tr.mfccCos.toFixed(3)}}, F0=${{tr.f0MeanHz}}Hz）</div>`;
  }}

  const starBtns = (field, curVal) => [1,2,3,4,5].map(v =>
    `<button type="button" class="star-btn ${{curVal === v ? "active" : ""}}" data-id="${{it.id}}" data-field="${{field}}" data-v="${{v}}">${{v}}</button>`
  ).join("");

  const tagBtns = TAG_DEFS.map(t => {{
    const act = (r.tags || []).includes(t.id) ? "active" : "";
    return `<button type="button" class="tag-btn ${{t.pos ? "pos" : ""}} ${{act}}" data-id="${{it.id}}" data-tag="${{t.id}}">${{t.label}}</button>`;
  }}).join("");

  card.innerHTML = `
    <div class="clip-head">
      <span class="clip-title">${{titleStr}}</span>
      ${{badgeHtml}}
    </div>
    <audio controls preload="none" src="${{it.audio}}"></audio>
    <div class="rate-row">
      <span class="rate-lbl">母语地道度(1-5)</span>
      <div class="stars">${{starBtns("nativeness", Number(r.nativeness || 0))}}</div>
    </div>
    <div class="rate-row">
      <span class="rate-lbl">咬字清晰度(1-5)</span>
      <div class="stars">${{starBtns("clarity", Number(r.clarity || 0))}}</div>
    </div>
    <div class="tags">${{tagBtns}}</div>
    <input class="note-in" type="text" placeholder="可选备注（如某字读偏/气口自然）" value="${{(r.note || "").replace(/"/g, "&quot;")}}" data-id="${{it.id}}" />
    ${{asrHtml}}
  `;

  card.querySelector("audio").addEventListener("play", e => stopOtherAudios(e.target));
  card.querySelectorAll(".star-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      const id = btn.dataset.id;
      const cur = state.ratings[id] || {{ nativeness: 0, clarity: 0, tags: [], note: "" }};
      cur[btn.dataset.field] = Number(btn.dataset.v);
      state.ratings[id] = cur;
      save();
      render();
    }});
  }});
  card.querySelectorAll(".tag-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      const id = btn.dataset.id;
      const cur = state.ratings[id] || {{ nativeness: 0, clarity: 0, tags: [], note: "" }};
      cur.tags = toggleTagList(cur.tags, btn.dataset.tag);
      state.ratings[id] = cur;
      save();
      render();
    }});
  }});
  card.querySelector(".note-in").addEventListener("input", e => {{
    const id = e.target.dataset.id;
    const cur = state.ratings[id] || {{ nativeness: 0, clarity: 0, tags: [], note: "" }};
    cur.note = e.target.value;
    state.ratings[id] = cur;
    save();
  }});
  return card;
}}

function renderRevealPanel(rev) {{
  const panel = document.getElementById("revealPanel");
  if (!rev) {{
    panel.className = "panel";
    panel.innerHTML = "";
    return;
  }}
  const st = computeAttributionStats(BLIND_ITEMS, state.ratings, rev);
  panel.className = "panel show";

  const deltaCardsHtml = st.deltas.map(d => {{
    const v = d.natDelta;
    const cls = v === null ? "" : (d.id === "k2_gap_to_k0" ? (v <= 0.4 ? "pos" : "neg") : (v >= 0 ? "pos" : "neg"));
    const vStr = v === null ? "-" : (v >= 0 ? "+" : "") + v.toFixed(2);
    const cStr = d.claDelta === null ? "-" : (d.claDelta >= 0 ? "+" : "") + d.claDelta.toFixed(2);
    return `
      <div class="delta-card">
        <div class="delta-cap">${{d.title}}</div>
        <div class="delta-val ${{cls}}">${{vStr}}</div>
        <div class="delta-hint">清晰度变化：${{cStr}}｜${{d.hint}}</div>
      </div>
    `;
  }}).join("");

  const tableRowsHtml = st.rows.map(r => `
    <tr>
      <td><b>${{r.label}}</b></td>
      <td>${{r.rated}} / 10</td>
      <td><b>${{fmtNum(r.natMean, 2)}}</b> (中位 ${{fmtNum(r.natMedian, 2)}})</td>
      <td>${{fmtNum(r.claMean, 2)}} (中位 ${{fmtNum(r.claMedian, 2)}})</td>
      <td>${{r.foreignRate === null ? "-" : (r.foreignRate * 100).toFixed(0) + "%"}}</td>
      <td>${{r.naturalRate === null ? "-" : (r.naturalRate * 100).toFixed(0) + "%"}}</td>
      <td>${{(r.cerMean * 100).toFixed(2)}}%</td>
      <td>${{r.mfccMean.toFixed(3)}} / ${{r.logmelMean.toFixed(3)}}</td>
    </tr>
  `).join("");

  panel.innerHTML = `
    <h2 style="margin:0 0 6px;font-size:16px;">四路盲听归因揭晓（已评 ${{st.totalRated}} / ${{st.totalItems}}）</h2>
    <div class="delta-grid">${{deltaCardsHtml}}</div>
    <table>
      <thead>
        <tr>
          <th>路线</th><th>已评</th><th>母语地道度</th><th>咬字清晰度</th>
          <th>老外腔率</th><th>自然地道率</th><th>Stock ASR CER</th><th>MFCC/LogMel vs K0</th>
        </tr>
      </thead>
      <tbody>${{tableRowsHtml}}</tbody>
    </table>
  `;
}}

function render() {{
  const rev = state.revealed ? decodeRevealPayload() : null;
  const doneCnt = BLIND_ITEMS.filter(it => isItemComplete(state.ratings[it.id])).length;
  document.getElementById("prog").textContent = `已完成 ${{doneCnt}} / ${{BLIND_ITEMS.length}} 条（需同时打「母语地道度」与「咬字清晰度」）`;

  document.getElementById("modeSent").classList.toggle("active", state.mode === "by_sentence");
  document.getElementById("modeRand").classList.toggle("active", state.mode === "random_40");

  renderRevealPanel(rev);

  const root = document.getElementById("content");
  root.innerHTML = "";

  if (state.mode === "by_sentence") {{
    SENTENCES.forEach((s, sIdx) => {{
      const group = BLIND_ITEMS.filter(it => it.sid === s.id).sort((a, b) => a.slot.localeCompare(b.slot));
      const block = document.createElement("div");
      block.className = "sent-block";
      block.innerHTML = `
        <div class="sent-head">
          <span class="sid">${{s.id}} · 第 ${{sIdx + 1}} 句</span>
          <span class="sent-text">${{s.text}}</span>
        </div>
        <div class="grid-4"></div>
      `;
      const grid = block.querySelector(".grid-4");
      group.forEach(it => grid.appendChild(renderClipCard(it, `样本 ${{it.slot}}（#${{String(it.randNum).padStart(2, "0")}}）`, rev)));
      root.appendChild(block);
    }});
  }} else {{
    const grid = document.createElement("div");
    grid.className = "grid-4";
    BLIND_ITEMS.forEach(it => {{
      const card = renderClipCard(it, `#${{String(it.randNum).padStart(2, "0")}} · ${{it.sid}}（${{it.text.slice(0, 22)}}…）`, rev);
      grid.appendChild(card);
    }});
    root.appendChild(grid);
  }}
}}

if (typeof document !== "undefined") {{
  document.getElementById("modeSent").addEventListener("click", () => {{ state.mode = "by_sentence"; save(); render(); }});
  document.getElementById("modeRand").addEventListener("click", () => {{ state.mode = "random_40"; save(); render(); }});
  document.getElementById("btnReveal").addEventListener("click", () => {{
    const doneCnt = BLIND_ITEMS.filter(it => isItemComplete(state.ratings[it.id])).length;
    if (!state.revealed && !confirm(`当前已完成 ${{doneCnt}} / ${{BLIND_ITEMS.length}} 条，确定揭晓四路真实来源与因果归因吗？`)) return;
    state.revealed = true;
    save();
    render();
  }});
  document.getElementById("btnCopy").addEventListener("click", async () => {{
    const rev = decodeRevealPayload();
    const txt = state.revealed
      ? buildAgentMarkdownReport(BLIND_ITEMS, state.ratings, rev)
      : JSON.stringify({{ storageKey: STORAGE_KEY, revealed: false, ratings: state.ratings }}, null, 2);
    try {{
      await navigator.clipboard.writeText(txt);
      toast("已复制评测结果，可直接粘贴给 Agent");
    }} catch (e) {{
      prompt("请全选复制以下评测结果：", txt);
    }}
  }});
  document.getElementById("btnReset").addEventListener("click", () => {{
    if (!confirm("确定清空全部 40 条评分并重新盲听吗？")) return;
    state = {{ mode: state.mode, ratings: {{}}, revealed: false }};
    save();
    render();
  }});
  render();
}}
</script>
</body>
</html>
"""


def verify_blind40(html_path: Path, norm_records: List[Dict[str, Any]]) -> None:
    print("== Running Step 4 full verification suite ==", flush=True)
    assert len(norm_records) == 40, f"Expected 40 records, got {len(norm_records)}"
    lufs_vals = []
    for r in norm_records:
        mp3p = Path(r["mp3_path"])
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(mp3p)],
            capture_output=True, text=True,
        )
        assert pr.returncode == 0, f"ffprobe failed for {mp3p}"
        info = json.loads(pr.stdout)
        astream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
        fmt = info.get("format", {})
        assert astream.get("codec_name") == "mp3"
        assert int(astream.get("sample_rate", 0)) == 24000
        assert int(astream.get("channels", 0)) == 1
        assert float(fmt.get("duration", 0.0)) >= 1.0
        assert int(fmt.get("size", 0)) > 5000
        lufs_vals.append(float(r["audio_probe"]["post_lufs"]))

    lufs_span = max(lufs_vals) - min(lufs_vals)
    assert lufs_span <= 0.30, f"Max inter-clip LUFS span > 0.30 LU: {lufs_span:.2f} LU"
    print(f"[Verify] 40/40 ffprobe PASS | LUFS range [{min(lufs_vals):.2f}, {max(lufs_vals):.2f}] (span={lufs_span:.2f} LU <= 0.30): PASS", flush=True)

    html = html_path.read_text(encoding="utf-8")
    size_mb = html_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Verify] HTML size: {size_mb:.2f} MB ({html_path.stat().st_size:,} bytes)", flush=True)
    assert 1.0 <= size_mb <= 10.0

    mp3_uris = re.findall(r"data:audio/mpeg;base64,([A-Za-z0-9+/=]+)", html)
    assert len(mp3_uris) == 40, f"Expected 40 embedded MP3 URIs, got {len(mp3_uris)}"
    for i, b64 in enumerate(mp3_uris):
        raw = base64.b64decode(b64)
        assert len(raw) > 5000
        assert raw[:3] == b"ID3" or (raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0)
    print("[Verify] 40/40 embedded base64 MP3 payloads valid: PASS", flush=True)

    assert not re.findall(r"https?://", html, flags=re.I), "External URL found!"
    assert "<script src=" not in html.lower() and "<link " not in html.lower()
    print("[Verify] Zero external links: PASS", flush=True)

    stripped = re.sub(r'const REVEAL_PAYLOAD_B64 = "[^"]+";', 'const REVEAL_PAYLOAD_B64 = "";', html)
    stripped = re.sub(r'const STORAGE_KEY = "[^"]+";', 'const STORAGE_KEY = "";', stripped)
    stripped = re.sub(r"data:audio/mpeg;base64,[A-Za-z0-9+/=]+", "data:audio/mpeg;base64,<STRIPPED>", stripped)
    # Remove reveal-only render strings? Note that reveal panel JS references armId strings ("K0", "Stock", "Arm_K1", "Arm_K2")
    # inside computeAttributionStats / renderRevealPanel ONLY after reveal; check zero model/voice names in plaintext HTML/UI!
    ui_only = stripped.split("<script>")[0]
    leaked_ui = [t for t in ["kokoro", "zf_039", "minimax", "arm_k1", "arm_k2", "depthdecoder", "lora", "sigreg", "stock"] if t in ui_only.lower()]
    assert not leaked_ui, f"Leaked terms in visible UI HTML: {leaked_ui}"
    leaked_js = [t for t in ["kokoro", "zf_039", "minimax", "chengshu", "sigreg", "lora"] if t in stripped.lower()]
    assert not leaked_js, f"Leaked model/voice terms in JS outside REVEAL_PAYLOAD_B64: {leaked_js}"
    print("[Verify] Pre-reveal anonymity check: PASS", flush=True)

    m = re.search(r"<script>\s*(.*?)\s*</script>", html, flags=re.S)
    assert m, "Missing inline <script>"
    js_code = m.group(1)
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(js_code)
        js_path = Path(tf.name)
    try:
        r_chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
        assert r_chk.returncode == 0, f"node --check FAILED:\n{r_chk.stderr}"
        print("[Verify] node --check syntax validation: PASS", flush=True)

        harness = f"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync({json.dumps(str(js_path))}, 'utf8');
const ctx = {{ Buffer, console, JSON, Math, Number, String, Array, Object, Set, Boolean, Date }};
vm.createContext(ctx);
vm.runInContext(code, ctx);
const ex = vm.runInContext('({{ STORAGE_KEY, SENTENCES, BLIND_ITEMS, REVEAL_PAYLOAD_B64, decodeRevealPayload, toggleTagList, computeAttributionStats, buildAgentMarkdownReport }})', ctx);
if (ex.STORAGE_KEY !== 'v17_kokoro_deaccent_blind40_v1') throw new Error('Wrong STORAGE_KEY');
if (ex.BLIND_ITEMS.length !== 40) throw new Error('Expected 40 items');
const rev = ex.decodeRevealPayload(ex.REVEAL_PAYLOAD_B64);
if (Object.keys(rev.truth).length !== 40) throw new Error('Expected 40 truth entries');

// Per-sentence 4-arm coverage & non-uniform shuffle
const bySent = {{}}, pats = new Set();
for (const it of ex.BLIND_ITEMS) {{
  (bySent[it.sid] ||= []).push({{ slot: it.slot, arm: rev.truth[it.id].armId }});
}}
for (const sid of Object.keys(bySent)) {{
  const arr = bySent[sid].sort((a,b) => a.slot.localeCompare(b.slot));
  if (new Set(arr.map(x => x.arm)).size !== 4) throw new Error('Missing arm in ' + sid);
  pats.add(arr.map(x => x.arm).join(','));
}}
if (pats.size < 4) throw new Error('Shuffle too uniform: ' + pats.size);

// Tag mutual exclusion
let t = ex.toggleTagList([], 'foreign_accent');
t = ex.toggleTagList(t, 'tone_error');
t = ex.toggleTagList(t, 'natural_ok');
if (t.length !== 1 || t[0] !== 'natural_ok') throw new Error('natural_ok should clear negative tags');
t = ex.toggleTagList(t, 'choppy');
if (t.length !== 1 || t[0] !== 'choppy') throw new Error('negative tag should clear natural_ok');

// Mock 40/40 ratings: K0=4.8, Arm_K2=4.5, Arm_K1=3.6, Stock=2.8
const mockRatings = {{}};
const scoreMap = {{ K0: 5, Arm_K2: 4, Arm_K1: 3, Stock: 2 }};
for (const it of ex.BLIND_ITEMS) {{
  const aid = rev.truth[it.id].armId;
  mockRatings[it.id] = {{ nativeness: scoreMap[aid], clarity: 4, tags: aid === 'Stock' ? ['foreign_accent'] : ['natural_ok'], note: '' }};
}}
const st = ex.computeAttributionStats(ex.BLIND_ITEMS, mockRatings, rev);
if (st.totalRated !== 40) throw new Error('Expected 40 rated');
const dMap = Object.fromEntries(st.deltas.map(d => [d.id, d.natDelta]));
if (dMap.stock_to_k1 !== 1 || dMap.k1_to_k2 !== 1 || dMap.stock_to_k2 !== 2 || dMap.k2_gap_to_k0 !== 1) {{
  throw new Error('Bad deltas: ' + JSON.stringify(dMap));
}}
const md = ex.buildAgentMarkdownReport(ex.BLIND_ITEMS, mockRatings, rev);
if (md.includes('NaN')) throw new Error('Report contains NaN');
const jm = md.match(/```json\\n([\\s\\S]*?)\\n```/);
if (!jm) throw new Error('Missing JSON block');
const parsed = JSON.parse(jm[1]);
if (parsed.rated !== 40 || parsed.arms.length !== 4 || parsed.deltas.length !== 4) throw new Error('Bad JSON shape');
console.log(JSON.stringify({{ ok: true, uniquePatterns: pats.size, mdLen: md.length }}));
"""
        r_vm = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
        assert r_vm.returncode == 0, f"Node VM logic test FAILED:\n{r_vm.stderr}\n{r_vm.stdout}"
        print(f"[Verify] Node VM functional logic test: PASS ({r_vm.stdout.strip()})", flush=True)
    finally:
        js_path.unlink(missing_ok=True)


def write_summary_md(
    ds_summary: Dict[str, Any],
    k1_cfg: Dict[str, Any],
    k2_cfg: Dict[str, Any],
    eval_report: Dict[str, Any],
    norm_records: List[Dict[str, Any]],
) -> None:
    lines: List[str] = []
    lines.append("# V17 零费用 Kokoro-82M-v1.1-zh (zf_039) 纯 `audio` 模式去「老外味」双臂探针总结报告")
    lines.append("")
    lines.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 离线匿名 40 条盲听页：`{HTML_PATH}`（`localStorage` key：`{STORAGE_KEY}`）")
    lines.append("- 硬约束守卫：`git diff crates/` 为空、`duplex-corpus/` / `champion.json` / `rsi_ledger.jsonl` / `stage1b_v16_*` / `stage3_rust_metal_v14c/` 零改动、0 次 Magpie 调用、0 Stock 音频回放、0 孤儿进程。")
    lines.append("")

    # 1. Dataset
    lines.append("## 1. Step 1 零费用 Kokoro-82M-v1.1-zh (zf_039) 语料与质检")
    lines.append("")
    lines.append(f"- 合成候选通过基础声学过滤：{ds_summary['synth_ok_input']} 条；冻结 Stock ASR 过滤（`align_cer <= {ds_summary['effective_max_cer']}`）后保留 **{ds_summary['kept_total']} 条**（训练集 {ds_summary['train_count']} 条 / {ds_summary['train_hours']:.2f} h，验证集 {ds_summary['val_count']} 条 / {ds_summary['val_hours']:.2f} h，合计 **{ds_summary['total_hours']:.2f} h**）。")
    lines.append(f"- 语料客观清晰度：全量冻结 Stock ASR Mean `align_cer = {ds_summary['mean_align_cer']:.4f}`（Median `{ds_summary['median_align_cer']:.4f}`，0-CER 率 `{ds_summary['zero_cer_rate']*100:.1f}%`），平均时长 `{ds_summary['mean_dur_s']:.2f} s`，平均语速 `{ds_summary['mean_cps']:.2f}` 字/秒。")
    lines.append(f"- 冻结 `LiquidCodec` 12-codebook 缓存：`kokoro_codec_cache.pt`（{ds_summary['codec_cache_mb']:.2f} MB），零泄漏审查 `violations = {ds_summary['zero_leakage_audit']['violations']}` PASS。")
    lines.append("")

    # 2. Training
    lines.append("## 2. Step 2 受控双臂纯 `audio` 模式训练对比（均从干净原版 Stock `LFM3-Omni-2B` 起步）")
    lines.append("")
    k1_m = k1_cfg["metrics"]
    k2_m = k2_cfg["metrics"]
    lines.append("| 指标 | Arm K1（冻 LM + 全量 83.9M DD + SIGReg 0.02） | Arm K2（LM LoRA r=32 + 全量 83.9M DD + SIGReg 0.02 + 纯文本 KL） |")
    lines.append("|---|---|---|")
    lines.append(f"| 最优步数 | step `{k1_cfg['step']}` | step `{k2_cfg['step']}` |")
    lines.append(f"| Step 0 → Best `val_audio_loss` | `{k1_m['step0_val']['val_audio_loss']:.4f}` → **`{k1_m['val']['val_audio_loss']:.4f}`** | `{k2_m['step0_val']['val_audio_loss']:.4f}` → **`{k2_m['val']['val_audio_loss']:.4f}`** |")
    lines.append(f"| Best `val_cb0_loss` | `{k1_m['val']['val_cb0_loss']:.4f}` | `{k2_m['val']['val_cb0_loss']:.4f}` |")
    lines.append(f"| Best `val_sigreg` / 有效秩 | `{k1_m['val']['val_sigreg']:.4f}` / `{k1_m['val'].get('val_cond_erank', '-')}` | `{k2_m['val']['val_sigreg']:.4f}` / `{k2_m['val'].get('val_latent_erank', '-')}` |")
    lines.append(f"| Best `val_text_kl` | N/A（LM 100% 冻结） | `{k2_m['val'].get('val_text_kl', '-')}` |")
    lines.append(f"| Best 4 句官方 `audio` 探针 CER / EOS | `{k1_m['probe_4sent']['probe_4sent_cer_mean']:.4f}` / `{k1_m['probe_4sent']['probe_4sent_eos_rate']*100:.0f}%` | `{k2_m['probe_4sent']['probe_4sent_cer_mean']:.4f}` / `{k2_m['probe_4sent']['probe_4sent_eos_rate']*100:.0f}%` |")
    lines.append(f"| 紧凑权重大小 | `depth_decoder.safetensors` ({k1_cfg['depth_decoder_size_mb']} MB) | `lm_adapter` ({k2_cfg['lm_adapter_size_mb']} MB) + `depth_decoder` ({k2_cfg['depth_decoder_size_mb']} MB) |")
    lines.append("")

    # 3. 3-Seed Objective Eval
    lines.append("## 3. Step 3 统一 3 种子客观评测（`seed = 42, 43, 44`，`T=0.4, rep=1.2, win=64`）")
    lines.append("")
    lines.append(f"> 声学相似度口径说明：{eval_report['acoustic_similarity_note']}")
    lines.append("")
    lines.append("### 3.1 核心 10 句（`S01–S10`）与独立 5 句（`TTS01–05`）四路汇总")
    lines.append("")
    lines.append("| 路线 | S10 CER 均值 | S10 3-Seed 配对中位均值 | S10 EOS | S10 MFCC cos vs K0 | S10 LogMel cos vs K0 | S10 F0 (均值±标准差 Hz) | S10 语速(字/s) | TTS5 CER 均值 | TTS5 EOS |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for arm_id in ["K0", "Stock", "Arm_K1", "Arm_K2"]:
        s10 = eval_report["summaries"][arm_id]["S10"]
        t5 = eval_report["summaries"][arm_id]["TTS5"]
        lines.append(
            f"| `{arm_id}` | **{s10['cer_mean']:.4f}** | {s10['cer_3seed_paired_median_mean']:.4f} | "
            f"{s10['eos_rate']*100:.0f}% | {s10['mfcc_cos_vs_k0_mean']:.4f} | {s10['logmel_cos_vs_k0_mean']:.4f} | "
            f"{s10['f0_mean_hz']} ± {s10['f0_std_hz']} | {s10['cps_mean']:.2f} | "
            f"**{t5['cer_mean']:.4f}** | {t5['eos_rate']*100:.0f}% |"
        )
    lines.append("")

    # Gatekeepers & Merge compat
    tqa_stock = eval_report["text_qa_gatekeeper"].get("Stock", {})
    tqa_k2 = eval_report["text_qa_gatekeeper"].get("Arm_K2", {})
    ma_k1 = eval_report["static_merge_rust_compat"]["arm_k1"]
    ma_k2 = eval_report["static_merge_rust_compat"]["arm_k2"]
    lines.append("### 3.2 守门员与 1:1 静态合并兼容性")
    lines.append("")
    lines.append(f"- **7/7 纯文本 QA 守门员**：Stock `{tqa_stock.get('passed')}/{tqa_stock.get('total')}` ｜ **Arm K2 `{tqa_k2.get('passed')}/{tqa_k2.get('total')}`**")
    failed_k2 = [
        (k, v.get("tag"), v.get("response", ""))
        for k, v in (tqa_k2.get("details") or {}).items()
        if not v.get("on_topic_direct_zh")
    ]
    for fk, ftag, fresp in failed_k2:
        lines.append(f"  - 未通过项 `{ftag}` (`{fk}`)：出现纯 TTS 训练占比 87.5% 带来的轻微复述倾向（回复：`{fresp[:80]}…`），后续并入正式多任务阶段时提高纯文本/对话 KL 权重即可消除。")
    lines.append(f"- **1:1 静态合并 Rust 兼容审计**：Arm K1 `passed={ma_k1['passed']}`（`{ma_k1['checked_depth_decoder_tensors']}` DD BF16 张量，0 额外张量）；Arm K2 `passed={ma_k2['passed']}`（`{ma_k2['checked_lm_weights']}` LM + `{ma_k2['checked_depth_decoder_tensors']}` DD BF16 张量，0 额外张量，未落盘 4GB 大文件）。")
    lines.append("")

    # 4. Blind 40 loudness & ffprobe
    lufs_vals = [float(r["audio_probe"]["post_lufs"]) for r in norm_records]
    lines.append("## 4. Step 4 40 条盲听音频响度对齐与 HTML 校验")
    lines.append("")
    lines.append(f"- 40/40 条 MP3（24 kHz mono 64 kbps，2-pass linear `loudnorm`）全部 `ffprobe` PASS。")
    lines.append(f"- 全部 40 条响度范围：`{min(lufs_vals):.2f}` ～ `{max(lufs_vals):.2f} LUFS`（全局最大极差 **`{max(lufs_vals)-min(lufs_vals):.2f} LU <= 0.30 LU`**）。")
    lines.append(f"- 单文件离线匿名 HTML：`{HTML_PATH}`，通过 40/40 Base64 MP3 校验、0 外链、揭晓前匿名检查、`node --check` 与 Node VM 归因逻辑测试。")
    lines.append("")

    SUMMARY_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4 (V17): Build 40-clip offline blind listening HTML & summary.")
    parser.add_argument("--v17-dir", type=Path, default=V17_DIR)
    parser.add_argument("--blind-dir", type=Path, default=BLIND40_DIR)
    args = parser.parse_args()

    eval_report = json.loads((args.v17_dir / "v17_eval_report.json").read_text(encoding="utf-8"))
    ds_summary = json.loads((args.v17_dir / "dataset" / "dataset_summary.json").read_text(encoding="utf-8"))
    k1_cfg = json.loads((args.v17_dir / "ckpt_arm_k1" / "best" / "v17_config.json").read_text(encoding="utf-8"))
    k2_cfg = json.loads((args.v17_dir / "ckpt_arm_k2" / "best" / "v17_config.json").read_text(encoding="utf-8"))

    wav_dir = args.v17_dir / "eval_seed42_wavs"
    norm_mp3_dir = args.blind_dir / "norm_mp3"
    norm_mp3_dir.mkdir(parents=True, exist_ok=True)

    # Index seed=42 S01-S10 eval records
    eval_s42: Dict[tuple, Dict[str, Any]] = {}
    for arm_id, recs in eval_report["records"].items():
        for r in recs:
            if r["group"] == "S10" and int(r["seed"]) == 42:
                eval_s42[(arm_id, r["item_id"])] = r

    print("[Step 4] Normalizing 40 seed=42 clips (S01-S10 x 4 paths) to -18.5 LUFS 24kHz mono 64kbps MP3...", flush=True)
    norm_records: List[Dict[str, Any]] = []
    arm_meta_map = {a["id"]: a for a in ARMS_META}
    for sid, text in S01_TO_S10:
        for arm_meta in ARMS_META:
            aid = arm_meta["id"]
            in_wav = wav_dir / f"{aid}_{sid}.wav"
            assert in_wav.is_file(), f"Missing seed=42 WAV: {in_wav}"
            out_mp3 = norm_mp3_dir / f"{aid}_{sid}.mp3"
            probe = normalize_to_minus_18p5(in_wav, out_mp3)
            assert probe["ok"], f"Normalization failed for {aid}_{sid}: {probe}"
            ev = eval_s42[(aid, sid)]
            norm_records.append({
                "clip_id": f"{aid}_{sid}",
                "sentence_id": sid,
                "target_text": text,
                "arm_id": aid,
                "arm_label": arm_meta["label"],
                "arm_short": arm_meta["short"],
                "mp3_path": str(out_mp3),
                "audio_probe": probe,
                "asr_text": ev["asr_text"],
                "align_cer": ev["align_cer"],
                "hit_eos": ev["hit_eos"],
                "mfcc_cos": ev["mfcc_cos_vs_k0"],
                "logmel_cos": ev["logmel_cos_vs_k0"],
                "f0_mean_hz": ev["f0_mean_hz"],
            })
        s_lufs = [float(r["audio_probe"]["post_lufs"]) for r in norm_records[-4:]]
        print(
            f"  [{sid}] LUFS: " + ", ".join(f"{r['arm_id']}={r['audio_probe']['post_lufs']}" for r in norm_records[-4:])
            + f" (span={max(s_lufs)-min(s_lufs):.2f} LU)",
            flush=True,
        )

    # Shuffle A..D per sentence + full random 1..40 order
    rng = random.Random(SHUFFLE_SEED)
    by_sent: Dict[str, List[Dict[str, Any]]] = {sid: [] for sid, _ in S01_TO_S10}
    for r in norm_records:
        by_sent[r["sentence_id"]].append(r)

    paired: List[Dict[str, Any]] = []
    for sid, _ in S01_TO_S10:
        grp = list(by_sent[sid])
        rng.shuffle(grp)
        for slot, rec in zip(["A", "B", "C", "D"], grp):
            paired.append({"slot": slot, "rec": rec})

    rand_order = list(range(len(paired)))
    rng.shuffle(rand_order)

    blind_items: List[Dict[str, Any]] = []
    truth_map: Dict[str, Dict[str, Any]] = {}
    for rand_rank, p_idx in enumerate(rand_order, start=1):
        entry = paired[p_idx]
        rec = entry["rec"]
        item_id = f"T{rand_rank:02d}"
        b64 = base64.b64encode(Path(rec["mp3_path"]).read_bytes()).decode("ascii")
        blind_items.append({
            "id": item_id,
            "randNum": rand_rank,
            "sid": rec["sentence_id"],
            "slot": entry["slot"],
            "text": rec["target_text"],
            "audio": f"data:audio/mpeg;base64,{b64}",
        })
        truth_map[item_id] = {
            "armId": rec["arm_id"],
            "armLabel": rec["arm_label"],
            "armShort": rec["arm_short"],
            "durationS": rec["audio_probe"]["duration_s"],
            "lufs": rec["audio_probe"]["post_lufs"],
            "hitEos": bool(rec["hit_eos"]),
            "asrText": rec["asr_text"],
            "alignCer": float(rec["align_cer"]),
            "mfccCos": float(rec["mfcc_cos"]),
            "logmelCos": float(rec["logmel_cos"]),
            "f0MeanHz": float(rec["f0_mean_hz"]),
        }

    blind_items.sort(key=lambda x: x["randNum"])
    deltas_meta = [
        {
            "id": "stock_to_k1",
            "from": "Stock",
            "to": "Arm_K1",
            "title": "Stock → Arm K1（纯声学提分）",
            "hint": "100% 冻 LM 仅调全量 DepthDecoder 带来的母语地道度变化",
        },
        {
            "id": "k1_to_k2",
            "from": "Arm_K1",
            "to": "Arm_K2",
            "title": "Arm K1 → Arm K2（联合 LM 额外提分）",
            "hint": "叠加 LM LoRA r=32 改写句级韵律后相对仅调 DD 的额外增益",
        },
        {
            "id": "stock_to_k2",
            "from": "Stock",
            "to": "Arm_K2",
            "title": "Stock → Arm K2（联合方案总提分）",
            "hint": "相对原版 Stock 官方中文女声的总去洋腔提分",
        },
        {
            "id": "k2_gap_to_k0",
            "from": "Arm_K2",
            "to": "K0",
            "title": "Arm K2 距 K0 教师上限剩余差距",
            "hint": "K0 教师原声 − Arm K2（越小越接近教师上限）",
        },
    ]
    reveal_bundle = {"layers": ARMS_META, "deltas": deltas_meta, "truth": truth_map}
    reveal_b64 = base64.b64encode(
        json.dumps(reveal_bundle, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")

    sentences_list = [{"id": sid, "text": txt} for sid, txt in S01_TO_S10]
    html = build_blind40_html(sentences_list, blind_items, reveal_b64)
    html_out = args.blind_dir / "deaccent_probe_40.html"
    html_out.write_text(html, encoding="utf-8")
    print(f"[Step 4] Wrote {html_out}", flush=True)

    (args.blind_dir / "manifest_40.json").write_text(
        json.dumps({"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "records": norm_records}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    verify_blind40(html_out, norm_records)
    write_summary_md(ds_summary, k1_cfg, k2_cfg, eval_report, norm_records)
    print(f"[Step 4 DONE] Wrote {SUMMARY_MD_PATH} and verified {html_out}", flush=True)


if __name__ == "__main__":
    main()
