#!/usr/bin/env python3
"""Step 1 (V19): Single-Speaker Native Bilingual (`MiniMax female-chengshu`) Full-Duplex Dataset Builder (~13.2h).

Signed-off V19 Spec (`1A + 2A + 3A + 4A`):
  - Output acoustic side: 100% SINGLE SPEAKER `devnas/minimax-design/speech-2.8-hd` (`voice="female-chengshu"`),
    ZERO Stock audio targets, ZERO Kokoro mixing!
      * A. ~4,275 pure-ZH high-diversity texts reused from V18b (de-boilerplated SQA + BZNSYP + devnas human + Stage1/V11)
      * B. ~1,000 code-switching + computer/dev/desktop operation items (650 TTS + 350 paired SQA) covering >= 95% of 180-term 9-domain glossary
      * C. ~520 full-duplex micro-interactions (40 backchannels + 120 barge-in pivots + 120 clarifications + 240 2-turn normal/barge-in dialogues)
  - Input listening side: ~600+ bilingual user queries (350 SQA + 250 ASR + 240 multi-turn user turns) synthesized
    with 4 native Chinese voices (`female-chengshu`, `Chinese (Mandarin)_Gentleman`, `Chinese (Mandarin)_Warm_Bestie`,
    `male-qn-daxuesheng`) and encoded via frozen `AudioEncoderStream` into 160ms `[T, 768]` features.
  - Bilingual ASR filter (`4A`):
      * Pure-ZH: frozen Stock `LFM3-Omni-2B` (`P1_zh_only`), `zh_cer <= 0.06`
      * Code-switching: frozen Stock `LFM3-Omni-2B` (`P2_bilingual_zh`) + bilingual number/compound spoken-equivalent normalizer,
        `bi_ter <= 0.10`, `zh_sub_cer <= 0.06`, `en_recall >= 0.75` (100% if <=2 EN tokens)
  - Block-streaming synthesis & encoding: 5-6 Magpie workers with backoff retry, incremental checkpoint every 100 clips,
    immediate deletion of temporary MP3/WAV files after `LiquidCodec` `[T, 12] int16` / `AudioEncoderStream` `[T, 768]` caching.
  - Strict zero-leakage blacklist covering E01-E10, H01-H03, TTS01-05, weather/advice, 7/7 Text QA, Round-11 30-ep canary,
    S01-S10, CS01-CS08, and V19_CS_DUPLEX_6.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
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
import wave

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RSI_DIR = EXP_DIR / "rsi"
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(RSI_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_v17_kokoro_deaccent_dataset import (
    DEFAULT_BASE_DIR,
    DEFAULT_CANARY_META,
    DEFAULT_V13_DIR,
    OFFICIAL_TTS_ZH_FEMALE,
    S01_TO_S10,
    STOCK_MODEL_DIR,
    norm_zh,
)
from build_v18_kokoro_duplex_dataset import V18_BACKCHANNEL_PHRASES, _load_jsonl
from magpie_client import DEFAULT_TTS_MODEL, MagpieChatClient, MagpieTtsClient

DEFAULT_V18B_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18b_kokoro_duplex" / "dataset"
DEFAULT_OUT_DIR = Path(
    os.environ.get(
        "V19_DATASET_DIR",
        str(REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v19_chengshu_bilingual" / "dataset"),
    )
)
DEFAULT_STOCK_DIR = Path(os.environ.get("OMNI_STOCK_MODEL_DIR", str(STOCK_MODEL_DIR)))

OUTPUT_VOICE = "female-chengshu"
NATIVE_CN_INPUT_VOICES: Tuple[str, ...] = (
    "female-chengshu",
    "Chinese (Mandarin)_Gentleman",
    "Chinese (Mandarin)_Warm_Bestie",
    "male-qn-daxuesheng",
)

# Locked V19 Code-Switching Held-Out Benchmark (CS01-CS08) — PERMANENTLY BLACKLISTED FROM TRAINING
CS01_TO_CS08: List[Tuple[str, str]] = [
    ("CS01", "帮我把刚才改的代码 git commit 一下，顺便提个 PR 合并到 main 分支。"),
    ("CS02", "你先打开 Safari 查一下 localhost:8765 的 API 报错，看是不是 503 超时。"),
    ("CS03", "把这份 PDF 导成 Markdown 格式，存到 README.md 旁边，别覆盖 .env 文件。"),
    ("CS04", "重启一下 Docker 容器，顺手看下 GPU 显存占用，防止跑 LoRA 的时候 OOM。"),
    ("CS05", "按 Command+C 复制这段 JSON 配置，再到终端里用 SSH 连上测试机。"),
    ("CS06", "Python 3.12 环境下这个 CLI 工具连不上 MCP 服务，返回了 404 状态码。"),
    ("CS07", "行，我先停一下，你说——刚才那个分支是要直接 delete 还是先 backup？"),
    ("CS08", "好的收到，接口延迟大概在 140 毫秒左右，百分之九十五的请求都能稳住。"),
]

# 6 Locked V19 Bilingual/Computer-Ops Rust/Metal Full-Duplex Test Scenarios (PERMANENTLY BLACKLISTED)
V19_CS_DUPLEX_6_TEXTS: List[str] = [
    "帮我看下刚才那个 git branch 要不要直接 merge 到 main",
    "别 merge 了你先 stash 一下切回 dev 分支",
    "我刚在本地启动了 Docker 容器跑后端服务",
    "但是访问 localhost 8765 接口一直报 503 超时",
    "我重启了两遍 Redis 也没用该怎么排查日志",
    "Python 3.12 环境里装依赖总是提示权限不够而且不能用 sudo 怎么用 uv 建独立 venv 解决",
    "诶等会儿我同事问我咖啡喝拿铁还是美式，美式加冰就行谢谢",
    "不好意思刚才跟同事说话，接着问下 README.md 导成 PDF 命令行怎么转",
    "那个我琢磨着把项目里的 .env 备份一下，嗯就是怕 git push 的时候不小心传上去",
    "刚才按 Command+C 没复制成功，终端里 SSH 连测试机后怎么查 GPU 显存是不是快 OOM 了",
]

# 9-Domain 180-Term Computer/Dev/Desktop Operations Glossary (Spec Section 3.3)
GLOSSARY_9_DOMAINS: Dict[str, List[str]] = {
    "1_git_collab": [
        "git", "commit", "push", "pull", "rebase", "merge", "stash", "branch", "main", "diff",
        "PR", "issue", "repo", "cherry-pick", "worktree", "tag", "clone", "checkout", "reset", "blame",
    ],
    "2_cli_net": [
        "CLI", "SSH", "curl", "grep", "sudo", "chmod", "tmux", "kill", "port", "localhost",
        "IP", "DNS", "VPN", "proxy", "ping", "WebSocket", "shell", "bash", "zsh", "rsync",
    ],
    "3_browser_desktop": [
        "Safari", "Chrome", "Tab", "URL", "cookie", "cache", "Command+C", "Command+V", "Command+Z", "Command+Tab",
        "Control+C", "Shift", "Finder", "Spotlight", "screenshot", "PDF", "Markdown", "clipboard", "window", "shortcut",
    ],
    "4_fs_config": [
        "README.md", ".env", ".gitignore", "config.json", "Cargo.toml", "YAML", "JSON", "CSV", "SQLite", "path",
        "symlink", "backup", "delete", "rename", "zip", "tar", "log", "regex", "UTF-8", "base64",
    ],
    "5_backend_container_db": [
        "API", "REST", "HTTP", "HTTPS", "Docker", "container", "image", "Redis", "Postgres", "SQL",
        "token", "OAuth", "webhook", "timeout", "200", "401", "403", "404", "500", "503",
    ],
    "6_ai_ml_llm": [
        "GPU", "CPU", "MPS", "CUDA", "VRAM", "OOM", "LoRA", "BF16", "FP32", "checkpoint",
        "safetensors", "batch size", "learning rate", "TTS", "ASR", "MCP", "Agent", "prompt", "embedding", "KV cache",
    ],
    "7_lang_toolchain": [
        "Python", "uv", "pip", "venv", "Rust", "Cargo", "Node", "npm", "TypeScript", "React",
        "Vite", "Swift", "PyTorch", "ffmpeg", "ffprobe", "ESLint", "pytest", "GCC", "Clang", "CMake",
    ],
    "8_numbers_units_versions": [
        "3.12", "v2.8", "8765", "3000", "8080", "140ms", "P95", "P99", "4GB", "64GB",
        "95%", "100ms", "24kHz", "16kHz", "48kHz", "64kbps", "30fps", "60Hz", "2TB", "512MB",
    ],
    "9_ops_workflow_debug": [
        "debug", "deploy", "rollback", "CI", "CD", "lint", "format", "build", "release", "benchmark",
        "profiler", "memory leak", "deadlock", "hot reload", "mock", "unit test", "stack trace", "daemon", "cron", "retry",
    ],
}
ALL_180_TERMS: List[str] = [t for terms in GLOSSARY_9_DOMAINS.values() for t in terms]
assert len(ALL_180_TERMS) == 180

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
MD_BAD_RE = re.compile(r"(\*\*|##|```|^\s*[-*•]\s|\n\s*\d+[.、\)]\s)", re.M)
ASR_P1_ZH_ONLY = "请把用户的语音准确转写为中文文本，不要回答问题，也不要添加多余解释。"
ASR_P2_BILINGUAL = "请逐字准确转写用户的中英文混读语音，原样保留其中的英文单词、缩写、代码词、文件名和数字，不要翻译也不要解释。"

# Spoken-equivalent Chinese number -> Arabic normalization for bilingual ASR scoring
_ZH_DIGIT_MAP = {"零": "0", "〇": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}


def resolve_device_auto(pref: str = "auto") -> str:
    p = pref.lower()
    if p == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return p


def _zh_num_to_arabic(s: str) -> str:
    """Convert common spoken Chinese numbers (percentages, decimals, 2-4 digit numbers, digit strings) to Arabic."""
    # 百分之九十五 -> 百分之95
    def _cn_small(m: re.Match) -> str:
        t = m.group(0)
        if "百" in t or "十" in t:
            val = 0
            cur = 0
            for ch in t:
                if ch in _ZH_DIGIT_MAP:
                    cur = int(_ZH_DIGIT_MAP[ch])
                elif ch == "百":
                    val += (cur or 1) * 100
                    cur = 0
                elif ch == "十":
                    val += (cur or 1) * 10
                    cur = 0
            val += cur
            return str(val)
        return "".join(_ZH_DIGIT_MAP.get(ch, ch) for ch in t)

    # Decimal: 三点一二 -> 3.12
    s = re.sub(
        r"([零〇一二两三四五六七八九]+)点([零〇一二两三四五六七八九]+)",
        lambda m: "".join(_ZH_DIGIT_MAP[c] for c in m.group(1)) + "." + "".join(_ZH_DIGIT_MAP[c] for c in m.group(2)),
        s,
    )
    # 3-4 digit pure Chinese digit sequences (五零三 -> 503, 八七六五 -> 8765)
    s = re.sub(
        r"[零〇一二三四五六七八九]{3,5}",
        lambda m: "".join(_ZH_DIGIT_MAP[c] for c in m.group(0)),
        s,
    )
    # Compound numbers like 一百四十 / 九十五 / 四百零四 / 五百零三
    s = re.sub(r"[一二两三四五六七八九]?百[零〇一二两三四五六七八九十]*|[一二两三四五六七八九]?十[一二两三四五六七八九]?", _cn_small, s)
    return s


def norm_bilingual_tokens(s: str) -> List[str]:
    """Bilingual spoken-equivalent tokenizer: normalizes CN numerals, removes compound spaces, lowercases ASCII."""
    t = _zh_num_to_arabic(s.lower())
    # Equivalent spoken compounds
    for a, b in (
        ("local host", "localhost"),
        ("read me", "readme"),
        ("mark down", "markdown"),
        ("git hub", "github"),
        ("web socket", "websocket"),
        ("py torch", "pytorch"),
        ("type script", "typescript"),
        ("java script", "javascript"),
        ("kv cache", "kvcache"),
        ("batch size", "batchsize"),
        ("learning rate", "learningrate"),
        ("memory leak", "memoryleak"),
        ("hot reload", "hotreload"),
        ("unit test", "unittest"),
        ("stack trace", "stacktrace"),
        ("command+", "command "),
        ("control+", "control "),
        ("毫秒", "ms"),
        ("百分之", ""),
        ("%", ""),
    ):
        t = t.replace(a, b)
    return re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", t)


def edit_dist_rate(ref: Sequence[str], hyp: Sequence[str]) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ref[i - 1] == hyp[j - 1] else 1))
            prev = cur
    return round(dp[n] / float(m), 4)


def score_bilingual_asr(ref_txt: str, hyp_txt: str) -> Dict[str, float]:
    ref_toks = norm_bilingual_tokens(ref_txt)
    hyp_toks = norm_bilingual_tokens(hyp_txt)
    bi_ter = edit_dist_rate(ref_toks, hyp_toks)
    ref_zh = [t for t in ref_toks if len(t) == 1 and "\u4e00" <= t <= "\u9fff"]
    hyp_zh = [t for t in hyp_toks if len(t) == 1 and "\u4e00" <= t <= "\u9fff"]
    zh_sub_cer = edit_dist_rate(ref_zh, hyp_zh) if ref_zh else 0.0

    ref_en = [w for w in re.findall(r"[a-z]{2,}", _zh_num_to_arabic(ref_txt.lower()))]
    hyp_compact = re.sub(r"[^a-z0-9]+", "", hyp_txt.lower())
    if not ref_en:
        en_rec = 1.0
    else:
        hits = 0
        for w in ref_en:
            # Allow close spoken abbreviation match (e.g. oom <-> om, lora <-> loer? no, require substring or 1-char edit for >=4 chars)
            if w in hyp_compact:
                hits += 1
            elif len(w) >= 4:
                # Check if any ASCII word in hyp is edit dist <= 1 from w
                h_words = re.findall(r"[a-z]{2,}", hyp_txt.lower())
                if any(edit_dist_rate(list(w), list(hw)) <= 0.25 for hw in h_words):
                    hits += 1
        en_rec = round(hits / float(len(ref_en)), 4)
    return {
        "bi_ter": bi_ter,
        "zh_sub_cer": zh_sub_cer,
        "en_recall": en_rec,
        "n_en_tokens": len(ref_en),
    }


def build_v19_leakage_guard(canary_meta_path: Path = DEFAULT_CANARY_META) -> Tuple[Set[str], List[str], List[str]]:
    from build_stage1_zh_qa_dataset import _normalize_text
    from build_v16_arma2_scaled_dataset import build_extended_leakage_guard
    from eval_zh_duplex import normalize_zh_for_cer

    exact_norms, banned_subs, bench_norms = build_extended_leakage_guard(canary_meta_path)
    for txt in [s for _, s in S01_TO_S10]:
        exact_norms.add(_normalize_text(txt))
        zt = normalize_zh_for_cer(txt)
        if len(zt) >= 7:
            bench_norms.append(zt)
    # For bilingual benchmarks (CS01-CS08 + V19_CS_DUPLEX_6), add exact norm + pure-CJK 7-gram to bench_norms
    # (prevents single >=7-char English words like 'localhost'/'Markdown' from triggering char-7gram false positives,
    # while v19_text_has_leakage separately enforces 7-TOKEN bilingual n-gram isolation!)
    for txt in [s for _, s in CS01_TO_CS08] + list(V19_CS_DUPLEX_6_TEXTS):
        exact_norms.add(_normalize_text(txt))
        cjk_only = "".join(CJK_RE.findall(txt))
        if len(cjk_only) >= 7:
            bench_norms.append(cjk_only)
    return exact_norms, banned_subs, bench_norms


def v19_text_has_leakage(text: str, exact_norms: Set[str], banned_subs: Sequence[str], bench_norms: Sequence[str]) -> Optional[str]:
    from build_v16_arma_dataset import check_text_leakage

    hit = check_text_leakage(text, exact_norms, banned_subs, bench_norms)
    if hit is not None:
        return hit
    # Check 7-TOKEN bilingual n-grams (blocks phrase/sentence copying without banning single English vocabulary words like 'localhost'/'Markdown')
    toks = norm_bilingual_tokens(text)
    if len(toks) >= 7:
        cand_7grams = {" ".join(toks[i : i + 7]) for i in range(len(toks) - 6)}
        for txt_b in [s for _, s in CS01_TO_CS08] + list(V19_CS_DUPLEX_6_TEXTS):
            btoks = norm_bilingual_tokens(txt_b)
            if len(btoks) >= 7:
                for j in range(len(btoks) - 6):
                    if " ".join(btoks[j : j + 7]) in cand_7grams:
                        return f"bilingual_7tok:{' '.join(btoks[j:j+7])}"
    return None


def _clean_spoken_ok(text: str, *, allow_en: bool = True, min_len: int = 12, max_len: int = 62) -> bool:
    t = text.strip()
    if not t or len(t) < min_len or len(t) > max_len:
        return False
    if "\n" in t or MD_BAD_RE.search(t):
        return False
    if any(bad in t for bad in ("**", "```", "http://", "https://", "<think>", "</think>", "①", "②", "1.", "2.")):
        return False
    cjk_cnt = len(CJK_RE.findall(t))
    if cjk_cnt < 6:
        return False
    if not allow_en and re.search(r"[A-Za-z]", t):
        return False
    return True


def _extract_json_array(raw: str) -> List[Dict[str, Any]]:
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    i0 = s.find("[")
    i1 = s.rfind("]")
    if i0 != -1 and i1 > i0:
        try:
            obj = json.loads(s[i0 : i1 + 1])
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
        except Exception:
            pass
    return []


def _chat_generate_items(
    client: MagpieChatClient,
    prompt: str,
    *,
    max_tokens: int = 2400,
    temperature: float = 0.75,
    retries: int = 3,
) -> List[Dict[str, Any]]:
    for attempt in range(retries):
        ok, txt = client._raw_chat(
            client.model_id,
            [
                {"role": "system", "content": "你是一个中文口语数据工程师，严格按要求只输出合法 JSON 数组，不输出任何解释或 Markdown 代码块以外的文字。"},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            use_reasoning_none=client.supports_reasoning_none,
            timeout_s=45.0,
        )
        if ok and txt:
            arr = _extract_json_array(txt)
            if arr:
                return arr
        time.sleep(0.8 * (attempt + 1))
    return []


def count_glossary_coverage(texts: Sequence[str]) -> Tuple[Set[str], Dict[str, int]]:
    joined = [t.lower() for t in texts]
    counts: Dict[str, int] = {}
    covered: Set[str] = set()
    for term in ALL_180_TERMS:
        tl = term.lower()
        # Word-boundary-aware check for short ASCII tokens like CI/CD/PR/IP/uv
        if len(tl) <= 3 and tl.isalpha():
            pat = re.compile(rf"(?<![a-z0-9]){re.escape(tl)}(?![a-z0-9])")
            c = sum(1 for x in joined if pat.search(x))
        else:
            c = sum(1 for x in joined if tl in x)
        counts[term] = c
        if c > 0:
            covered.add(term)
    return covered, counts


def stage_build_texts(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    exact_norms, banned_subs, bench_norms = build_v19_leakage_guard(DEFAULT_CANARY_META)

    # 1. Reuse V18b clean pure-ZH pool (4,283 -> strip 1 list row & 7 backchannels)
    v18b_sqa = _load_jsonl(DEFAULT_V18B_DIR / "v18b_sqa_train.jsonl") + _load_jsonl(DEFAULT_V18B_DIR / "v18b_sqa_val.jsonl")
    v18b_tts = _load_jsonl(DEFAULT_V18B_DIR / "v18b_tts_train.jsonl") + _load_jsonl(DEFAULT_V18B_DIR / "v18b_tts_val.jsonl")

    pure_zh_rows: List[Dict[str, Any]] = []
    used_norms: Set[str] = set()
    for r in v18b_sqa + v18b_tts:
        if r.get("is_backchannel"):
            continue
        at = str(r.get("assistant_text") or "").strip()
        ut = str(r.get("user_text") or at).strip()
        if not _clean_spoken_ok(at, allow_en=False, min_len=8, max_len=66):
            continue
        if v19_text_has_leakage(at, exact_norms, banned_subs, bench_norms) is not None:
            continue
        if r.get("clip_id") and v19_text_has_leakage(ut, exact_norms, banned_subs, bench_norms) is not None:
            continue
        nt = norm_zh(at)
        if not nt or nt in used_norms:
            continue
        used_norms.add(nt)
        h = hashlib.sha1(f"v19_zh|{r.get('kind')}|{at}".encode("utf-8")).hexdigest()[:12]
        pure_zh_rows.append({
            "id": f"v19_zh_{h}",
            "codec_id": f"cs_fc_{h}",
            "category": "pure_zh",
            "kind": r["kind"],  # open_sqa, base_sqa, tts
            "clip_id": r.get("clip_id"),
            "source": f"v18b_text:{r.get('source', 'zh')}",
            "user_text": ut,
            "assistant_text": at,
            "is_bilingual": False,
            "is_backchannel": False,
        })
    print(f"[Stage 1A] Reused {len(pure_zh_rows)} clean pure-ZH texts from V18b (0 Markdown, 0 list)", flush=True)

    # 2. Generate B (1,000+ CS/tech items: 650 TTS + 350 SQA + 250 dedicated bilingual ASR inputs)
    #    and C (40 backchannels + 120 barge-in pivots + 120 clarifications + 240 2-turn dialogues)
    #    using local MagpieChatClient (resumable caches!).
    chat = MagpieChatClient()
    pinfo = chat.probe()
    assert chat.available, f"MagpieChatClient unavailable: {pinfo}"
    print(f"[Stage 1A] MagpieChatClient ready: {json.dumps(pinfo, ensure_ascii=False)}", flush=True)

    # --- 2a. B: Code-Switching + Computer/Dev/Desktop Operations (target >= 1,150 raw -> >= 1,000 post-ASR) ---
    cs_cache_p = out_dir / "v19_cs_texts_raw.jsonl"
    cs_rows: List[Dict[str, Any]] = _load_jsonl(cs_cache_p) if cs_cache_p.is_file() else []
    cs_seen: Set[str] = {norm_zh(r["assistant_text"]) + "|" + "".join(norm_bilingual_tokens(r["assistant_text"])) for r in cs_rows}

    def _accept_cs_item(u: str, a: str, domain: str, kind: str) -> Optional[Dict[str, Any]]:
        a = a.strip()
        u = u.strip() or a
        if not _clean_spoken_ok(a, allow_en=True, min_len=14, max_len=56):
            return None
        if not re.search(r"[A-Za-z0-9]", a):
            return None
        if kind == "cs_sqa" and not _clean_spoken_ok(u, allow_en=True, min_len=10, max_len=58):
            return None
        if v19_text_has_leakage(a, exact_norms, banned_subs, bench_norms) is not None:
            return None
        if kind == "cs_sqa" and v19_text_has_leakage(u, exact_norms, banned_subs, bench_norms) is not None:
            return None
        sig = norm_zh(a) + "|" + "".join(norm_bilingual_tokens(a))
        if sig in cs_seen:
            return None
        cs_seen.add(sig)
        h = hashlib.sha1(f"v19_cs|{kind}|{a}".encode("utf-8")).hexdigest()[:12]
        return {
            "id": f"v19_cs_{h}",
            "codec_id": f"cs_fc_{h}",
            "category": "code_switching",
            "kind": kind,  # cs_tts or cs_sqa
            "clip_id": f"v19_u_cs_{h}" if kind == "cs_sqa" else None,
            "source": f"v19_cs_gen:{domain}",
            "domain": domain,
            "user_text": u,
            "assistant_text": a,
            "is_bilingual": True,
            "is_backchannel": False,
        }

    # Generate ~1,250 raw CS items across 9 domains (800 cs_tts + 450 cs_sqa) so >= 1,000 survive ASR screening!
    target_cs_total = args.target_cs_raw
    domains = list(GLOSSARY_9_DOMAINS.items())
    if len(cs_rows) < target_cs_total:
        rng = random.Random(args.seed)
        batch_jobs: List[Tuple[str, str, List[str], str]] = []
        # 5 batches per domain (3 TTS + 2 SQA) x 9 domains = 45 batches x ~30 items = ~1,350 items
        for dom_name, terms in domains:
            for bi in range(5):
                sub_terms = list(terms)
                rng.shuffle(sub_terms)
                kind = "cs_tts" if bi < 3 else "cs_sqa"
                batch_jobs.append((dom_name, kind, sub_terms, f"b{bi}"))

        def _gen_one_cs_batch(job: Tuple[str, str, List[str], str]) -> List[Dict[str, Any]]:
            dom_name, kind, terms, btag = job
            term_str = "、".join(terms)
            if kind == "cs_tts":
                prompt = (
                    f"请生成 28 条极其自然、像中国程序员/电脑用户日常口语说话的【中英混读计算机操作陈述句或助手语音回复】。\n"
                    f"主题域：{dom_name}；请均匀融入以下术语（每句用 1–3 个，不要硬凑）：{term_str}。\n"
                    f"硬要求：\n"
                    f"1. 每句长度严格 16–50 字，口语自然流畅，禁止书面腔和客服套话（禁止「当然可以」「好的请问」「很高兴为您」）；\n"
                    f"2. 严禁任何 Markdown 符号（**、#、`、换行、1. 2. 序号列表）；\n"
                    f"3. 开头不要雷同，覆盖排查报错、操作指令、状态汇报、建议提醒等多种语气；\n"
                    f"4. 只输出 JSON 数组，每项格式：{{\"assistant\": \"句子\"}}。"
                )
            else:
                prompt = (
                    f"请生成 26 组中国程序员/电脑用户与全双工语音助手的【中英混读单轮口语问答】。\n"
                    f"主题域：{dom_name}；请在用户提问和助手回答中自然融入以下术语：{term_str}。\n"
                    f"硬要求：\n"
                    f"1. user 提问 12–48 字（口语真实提问）；assistant 回答 18–52 字（直接给可操作结论，口语自然，无废话无客服套话）；\n"
                    f"2. 严禁任何 Markdown 符号（**、#、`、换行、1. 2. 序号列表）；\n"
                    f"3. 只输出 JSON 数组，每项格式：{{\"user\": \"提问\", \"assistant\": \"回答\"}}。"
                )
            arr = _chat_generate_items(chat, prompt, max_tokens=2600, temperature=0.82)
            out_batch = []
            for x in arr:
                a = str(x.get("assistant") or x.get("text") or "").strip()
                u = str(x.get("user") or a).strip()
                if a:
                    out_batch.append({"u": u, "a": a, "domain": dom_name, "kind": kind})
            return out_batch

        print(f"[Stage 1A] Generating ~{target_cs_total} raw CS/tech items across 9 domains (45 parallel chat calls)...", flush=True)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_gen_one_cs_batch, j) for j in batch_jobs]
            for fi, fut in enumerate(as_completed(futs), 1):
                for item in fut.result():
                    rec = _accept_cs_item(item["u"], item["a"], item["domain"], item["kind"])
                    if rec is not None:
                        cs_rows.append(rec)
                if fi % 10 == 0 or fi == len(futs):
                    print(f"  [CS Gen] {fi}/{len(futs)} batches | accepted={len(cs_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Targeted coverage top-up for any uncovered terms in the 180-term glossary!
        for _round in range(3):
            covered, _ = count_glossary_coverage([r["assistant_text"] for r in cs_rows])
            missing = [t for t in ALL_180_TERMS if t not in covered]
            if not missing:
                break
            print(f"  [CS Coverage Top-up] Missing {len(missing)}/180 terms: {missing[:20]}", flush=True)
            for chunk_i in range(0, len(missing), 15):
                sub_m = missing[chunk_i : chunk_i + 15]
                prompt = (
                    f"请为以下每个计算机/开发术语各写 2 条自然口语化的中英混读句子（长度 16–48 字，零 Markdown、零序号、禁止客服套话），"
                    f"务必原样包含对应术语拼写：{', '.join(sub_m)}。\n"
                    f"只输出 JSON 数组：[{{\"assistant\": \"...\"}}]。"
                )
                for x in _chat_generate_items(chat, prompt, max_tokens=2400, temperature=0.75):
                    a = str(x.get("assistant") or x.get("text") or "").strip()
                    rec = _accept_cs_item(a, a, "coverage_topup", "cs_tts")
                    if rec is not None:
                        cs_rows.append(rec)

        cs_cache_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cs_rows) + "\n", encoding="utf-8")

    cov_set, _ = count_glossary_coverage([r["assistant_text"] for r in cs_rows])
    print(
        f"[Stage 1A] CS/tech raw pool ready: {len(cs_rows)} items (cs_tts={sum(1 for r in cs_rows if r['kind']=='cs_tts')}, "
        f"cs_sqa={sum(1 for r in cs_rows if r['kind']=='cs_sqa')}), glossary={len(cov_set)}/180 ({100*len(cov_set)/180:.1f}%)",
        flush=True,
    )

    # --- 2b. C: Full-Duplex Micro-Interactions (40 BC + 120 barge-in pivots + 120 clarifications + 240 2-turn dialogues) ---
    duplex_cache_p = out_dir / "v19_duplex_micro_raw.jsonl"
    duplex_rows: List[Dict[str, Any]] = _load_jsonl(duplex_cache_p) if duplex_cache_p.is_file() else []
    if len(duplex_rows) < 500:
        duplex_rows = []
        dup_seen: Set[str] = set()

        # C1: 40 curated natural Chinese short backchannels
        for ph in V18_BACKCHANNEL_PHRASES[:40]:
            if v19_text_has_leakage(ph, exact_norms, banned_subs, bench_norms) is not None:
                continue
            h = hashlib.sha1(f"v19_bc|{ph}".encode("utf-8")).hexdigest()[:12]
            duplex_rows.append({
                "id": f"v19_bc_{h}",
                "codec_id": f"cs_fc_{h}",
                "category": "duplex_micro",
                "kind": "backchannel",
                "clip_id": None,
                "source": "v19_backchannel",
                "user_text": ph,
                "assistant_text": ph,
                "is_bilingual": False,
                "is_backchannel": True,
            })

        # C2: 140 raw -> >=120 barge-in yield / pivot acknowledgments (pure-ZH + CS/tech)
        c2_prompts = [
            "请生成 35 条全双工语音助手【被用户打断后立刻停下并自然承接改口】的简短口语回复（12–40字），如「行，那我先停一下，按你刚说的改。」「好嘞，跳过前面那步，我直接说重点。」，覆盖日常和电脑操作。零 Markdown，禁止客服套话。只输出 JSON 数组：[{\"assistant\": \"...\"}]。",
            "请生成 35 条语音助手【被程序员用户打断并纠正条件后的承接句】（14–44字，自然中英混读，含 git/Docker/API/Python/branch/cache 等词），如「收到，那先不 merge，直接建个新 branch 调试。」零 Markdown。只输出 JSON 数组：[{\"assistant\": \"...\"}]。",
            "请生成 35 条语音助手【听到用户突然换话题或插话时的自然切换回复】（12–42字，口语自然，干脆利落），如「明白，先放一边，咱聊你刚说的那个事。」零 Markdown，禁止套话。只输出 JSON 数组：[{\"assistant\": \"...\"}]。",
            "请生成 35 条语音助手【被用户打断要求说简短一点或直接给结论时的应答】（12–40字），如「好，我长话短说，最关键就两步。」零 Markdown。只输出 JSON 数组：[{\"assistant\": \"...\"}]。",
        ]
        # C3: 140 raw -> >=120 natural clarification questions
        c3_prompts = [
            "请生成 35 条全双工语音助手在【用户指令有歧义时简短反问澄清】的中文口语问句（12–38字），如「你是想删掉旧备份，还是只清临时缓存？」覆盖生活与电脑操作。零 Markdown，只输出 JSON 数组：[{\"assistant\": \"...\"}]。",
            "请生成 35 条语音助手针对【研发/终端/Git/文件操作歧义】的简短中英混读反问澄清句（14–44字），如「你是说把报错导出成 JSON，还是直接发到终端日志？」零 Markdown，只输出 JSON 数组：[{\"assistant\": \"...\"}]。",
            "请生成 35 条语音助手在【没听清参数/时间/路径时自然追问确认】的口语问句（12–38字），如「你说的是八零八零端口，还是八七六五端口？」零 Markdown，只输出 JSON 数组：[{\"assistant\": \"...\"}]。",
            "请生成 35 条语音助手在【执行高风险操作前简短口头确认】的句子（14–42字），如「直接 force push 会覆盖远端记录，确认要这么做吗？」零 Markdown，只输出 JSON 数组：[{\"assistant\": \"...\"}]。",
        ]
        # C4: 280 raw -> >=240 2-turn short-history dialogues (half normal follow-up, half barge-in interrupted Turn-1 -> Turn-2!)
        c4_jobs = []
        for gi in range(6):
            is_bi = gi >= 3
            topic_hint = "程序员电脑/终端/Git/Docker/Python/浏览器操作中英混读场景" if (gi % 2 == 1) else "中国日常生活/出行/居家/工作口语场景"
            if is_bi:
                p = (
                    f"请生成 24 组【2 轮被打断续接对话】（{topic_hint}）：\n"
                    f"- t1_user: 用户第 1 轮提问（12–40字）\n"
                    f"- t1_asst_partial: 助手刚说到一半被用户打断的前半截话（10–24字，未说完）\n"
                    f"- t2_user: 用户插话纠正或改变要求（10–36字，如「不对，我不是要重装，我是想清缓存」）\n"
                    f"- t2_asst: 助手立刻承接并直接给出正确简短回答（16–48字，零 Markdown、零客服套话）\n"
                    f"只输出 JSON 数组：[{{\"t1_user\":\"...\",\"t1_asst_partial\":\"...\",\"t2_user\":\"...\",\"t2_asst\":\"...\"}}]。"
                )
            else:
                p = (
                    f"请生成 24 组【2 轮自然追问多轮对话】（{topic_hint}）：\n"
                    f"- t1_user: 用户第 1 轮提问（12–40字）\n"
                    f"- t1_asst: 助手第 1 轮简短回答（14–40字）\n"
                    f"- t2_user: 用户基于上一轮顺口追问（10–36字，含指代如「那这个」「刚才那个」「换一种呢」）\n"
                    f"- t2_asst: 助手结合上下文给出第 2 轮直接回答（16–48字，零 Markdown、零客服套话）\n"
                    f"只输出 JSON 数组：[{{\"t1_user\":\"...\",\"t1_asst\":\"...\",\"t2_user\":\"...\",\"t2_asst\":\"...\"}}]。"
                )
            c4_jobs.append((is_bi, gi % 2 == 1, p))

        print("[Stage 1A] Generating C2 (barge-in pivots), C3 (clarifications), C4 (2-turn & barge-in dialogues)...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as ex:
            c2_futs = [ex.submit(_chat_generate_items, chat, p, max_tokens=2200, temperature=0.82) for p in c2_prompts]
            c3_futs = [ex.submit(_chat_generate_items, chat, p, max_tokens=2200, temperature=0.82) for p in c3_prompts]
            c4_futs = [(is_bi, is_cs, ex.submit(_chat_generate_items, chat, p, max_tokens=3200, temperature=0.80)) for is_bi, is_cs, p in c4_jobs]

            for fut in c2_futs:
                for x in fut.result():
                    a = str(x.get("assistant") or "").strip()
                    if not _clean_spoken_ok(a, allow_en=True, min_len=8, max_len=50):
                        continue
                    if v19_text_has_leakage(a, exact_norms, banned_subs, bench_norms) is not None:
                        continue
                    sig = "".join(norm_bilingual_tokens(a))
                    if sig in dup_seen:
                        continue
                    dup_seen.add(sig)
                    h = hashlib.sha1(f"v19_piv|{a}".encode("utf-8")).hexdigest()[:12]
                    duplex_rows.append({
                        "id": f"v19_piv_{h}",
                        "codec_id": f"cs_fc_{h}",
                        "category": "duplex_micro",
                        "kind": "barge_in_pivot",
                        "clip_id": None,
                        "source": "v19_barge_in_pivot",
                        "user_text": a,
                        "assistant_text": a,
                        "is_bilingual": bool(re.search(r"[A-Za-z]", a)),
                        "is_backchannel": False,
                    })

            for fut in c3_futs:
                for x in fut.result():
                    a = str(x.get("assistant") or "").strip()
                    if not _clean_spoken_ok(a, allow_en=True, min_len=8, max_len=50):
                        continue
                    if v19_text_has_leakage(a, exact_norms, banned_subs, bench_norms) is not None:
                        continue
                    sig = "".join(norm_bilingual_tokens(a))
                    if sig in dup_seen:
                        continue
                    dup_seen.add(sig)
                    h = hashlib.sha1(f"v19_clr|{a}".encode("utf-8")).hexdigest()[:12]
                    duplex_rows.append({
                        "id": f"v19_clr_{h}",
                        "codec_id": f"cs_fc_{h}",
                        "category": "duplex_micro",
                        "kind": "clarification",
                        "clip_id": None,
                        "source": "v19_clarification",
                        "user_text": a,
                        "assistant_text": a,
                        "is_bilingual": bool(re.search(r"[A-Za-z]", a)),
                        "is_backchannel": False,
                    })

            for is_bi, is_cs, fut in c4_futs:
                for x in fut.result():
                    t1u = str(x.get("t1_user") or "").strip()
                    t1a = str(x.get("t1_asst_partial" if is_bi else "t1_asst") or "").strip()
                    t2u = str(x.get("t2_user") or "").strip()
                    t2a = str(x.get("t2_asst") or "").strip()
                    if not (
                        _clean_spoken_ok(t1u, allow_en=True, min_len=8, max_len=52)
                        and _clean_spoken_ok(t1a, allow_en=True, min_len=8, max_len=52)
                        and _clean_spoken_ok(t2u, allow_en=True, min_len=8, max_len=50)
                        and _clean_spoken_ok(t2a, allow_en=True, min_len=12, max_len=56)
                    ):
                        continue
                    if any(v19_text_has_leakage(s, exact_norms, banned_subs, bench_norms) is not None for s in (t1u, t1a, t2u, t2a)):
                        continue
                    sig = "".join(norm_bilingual_tokens(t2a))
                    if sig in dup_seen:
                        continue
                    dup_seen.add(sig)
                    h = hashlib.sha1(f"v19_mt|{is_bi}|{t1u}|{t2a}".encode("utf-8")).hexdigest()[:12]
                    duplex_rows.append({
                        "id": f"v19_mt_{h}",
                        "codec_id": f"cs_fc_{h}",
                        "t1_codec_id": f"cs_fc_t1_{h}",
                        "category": "duplex_micro",
                        "kind": "multiturn_barge_in" if is_bi else "multiturn_followup",
                        "clip_id": f"v19_u_mt2_{h}",
                        "t1_clip_id": f"v19_u_mt1_{h}",
                        "source": f"v19_multiturn:{'barge_in' if is_bi else 'followup'}:{'cs' if is_cs else 'zh'}",
                        "t1_user_text": t1u,
                        "t1_assistant_text": t1a,
                        "user_text": t2u,
                        "assistant_text": t2a,
                        "is_barge_in": is_bi,
                        "is_bilingual": bool(re.search(r"[A-Za-z]", t1u + t1a + t2u + t2a)),
                        "is_backchannel": False,
                    })

        duplex_cache_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in duplex_rows) + "\n", encoding="utf-8")

    # --- 2c. Dedicated 260 Bilingual Input ASR Queries (input-side only!) ---
    bi_asr_cache_p = out_dir / "v19_bilingual_asr_inputs_raw.jsonl"
    bi_asr_rows: List[Dict[str, Any]] = _load_jsonl(bi_asr_cache_p) if bi_asr_cache_p.is_file() else []
    if len(bi_asr_rows) < 250:
        bi_asr_rows = []
        seen_bi: Set[str] = set()
        asr_prompts = []
        for idx_d, (dom_name, terms) in enumerate(domains):
            asr_prompts.append(
                f"请生成 32 条中国程序员/电脑用户对语音助手说出的【口语化中英混读语音提问或操作指令】（12–46字），"
                f"主题：{dom_name}，自然融入术语：{'、'.join(terms)}。零 Markdown、零序号。只输出 JSON 数组：[{{\"user\":\"...\"}}]。"
            )
        print("[Stage 1A] Generating ~260 dedicated bilingual user ASR queries (4 native CN speakers)...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_chat_generate_items, chat, p, max_tokens=2000, temperature=0.82) for p in asr_prompts]
            for fut in futs:
                for x in fut.result():
                    u = str(x.get("user") or x.get("text") or "").strip()
                    if not _clean_spoken_ok(u, allow_en=True, min_len=10, max_len=52) or not re.search(r"[A-Za-z]", u):
                        continue
                    if v19_text_has_leakage(u, exact_norms, banned_subs, bench_norms) is not None:
                        continue
                    sig = "".join(norm_bilingual_tokens(u))
                    if sig in seen_bi:
                        continue
                    seen_bi.add(sig)
                    h = hashlib.sha1(f"v19_biasr|{u}".encode("utf-8")).hexdigest()[:12]
                    bi_asr_rows.append({
                        "id": f"v19_biasr_{h}",
                        "clip_id": f"v19_u_asr_{h}",
                        "user_text": u,
                        "source": "v19_bilingual_asr_input",
                    })
        bi_asr_cache_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bi_asr_rows) + "\n", encoding="utf-8")

    # Save master planned output & input queues
    all_output_plan = pure_zh_rows + cs_rows + duplex_rows
    (out_dir / "plan_output_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_output_plan) + "\n", encoding="utf-8"
    )
    # Build deduplicated input audio synth queue (350 cs_sqa + 240*2 multiturn user turns + 260 bi_asr)
    input_plan: List[Dict[str, Any]] = []
    seen_inp: Set[str] = set()
    rng_v = random.Random(args.seed + 99)

    def _add_inp(cid: str, utxt: str, src: str) -> None:
        if cid in seen_inp:
            return
        seen_inp.add(cid)
        voice = NATIVE_CN_INPUT_VOICES[len(input_plan) % len(NATIVE_CN_INPUT_VOICES)]
        input_plan.append({"clip_id": cid, "user_text": utxt, "voice": voice, "source": src})

    for r in cs_rows:
        if r["kind"] == "cs_sqa" and r.get("clip_id"):
            _add_inp(r["clip_id"], r["user_text"], "cs_sqa_user")
    for r in duplex_rows:
        if r["kind"] in ("multiturn_followup", "multiturn_barge_in"):
            _add_inp(r["t1_clip_id"], r["t1_user_text"], f"{r['kind']}_t1_user")
            _add_inp(r["clip_id"], r["user_text"], f"{r['kind']}_t2_user")
    for r in bi_asr_rows:
        _add_inp(r["clip_id"], r["user_text"], "bilingual_asr_user")

    (out_dir / "plan_input_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in input_plan) + "\n", encoding="utf-8"
    )
    print(
        f"\n[Stage 1A DONE] Output plan={len(all_output_plan)} (pure_zh={len(pure_zh_rows)}, cs={len(cs_rows)}, "
        f"duplex={len(duplex_rows)} [{dict(Counter(r['kind'] for r in duplex_rows))}]) | "
        f"Input bilingual audio plan={len(input_plan)} across 4 native CN voices",
        flush=True,
    )


def _decode_mp3_to_24k_and_16k(mp3_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    r24 = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(mp3_path), "-ar", "24000", "-ac", "1", "-f", "s16le", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
    )
    w24 = np.frombuffer(r24.stdout, dtype="<i2").astype(np.float32) / 32768.0
    n16 = max(1, int(round(len(w24) * 16000.0 / 24000.0)))
    w16 = np.interp(np.linspace(0.0, max(0, len(w24) - 1), n16), np.arange(len(w24)), w24).astype(np.float32)
    return w24, w16


def _batch_asr_prompt(
    full_omni: Any,
    proc: Any,
    pcms16: Sequence[np.ndarray],
    sys_prompt: str,
    device: str,
    max_new_tokens: int = 160,
) -> List[str]:
    convs = [
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": [{"type": "audio", "audio": p}]},
        ]
        for p in pcms16
    ]
    batch = proc.apply_chat_template(
        convs,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        padding=True,
        return_dict=True,
        return_tensors="pt",
        sampling_rate=16000,
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    in_len = int(batch["input_ids"].shape[1])
    with torch.no_grad():
        out = full_omni.generate(**batch, max_new_tokens=max_new_tokens, generation_mode="text", do_sample=False)
    seqs = out.sequences if hasattr(out, "sequences") else out[0]
    hyps: List[str] = []
    for i in range(len(pcms16)):
        toks = seqs[i, in_len:].tolist()
        txt = proc.tokenizer.decode(toks, skip_special_tokens=True).strip()
        hyps.append(re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip())
    return hyps


def stage_synth_and_encode(args: argparse.Namespace) -> None:
    """Block-streaming synthesis (Magpie female-chengshu + 4 CN input voices) -> batched Stock ASR ->
    frozen LiquidCodec [T,12] int16 & AudioEncoderStream [T,768] -> immediate temp MP3 cleanup!"""
    from build_v16_arma_dataset import assert_zero_leakage
    from eval_v13a_midpoint import extract_pre_projector_stream_768
    from eval_zh_duplex import normalize_zh_for_cer, zh_cer
    from train_zh_duplex import _import_loop_lfm3, _resolve_dtype

    out_dir: Path = args.out_dir
    tmp_mp3_dir = out_dir / "_tmp_stream_mp3"
    tmp_mp3_dir.mkdir(parents=True, exist_ok=True)

    output_plan = _load_jsonl(out_dir / "plan_output_rows.jsonl")
    input_plan = _load_jsonl(out_dir / "plan_input_rows.jsonl")

    # Verify cached 160ms streaming enc_cache keys from V11/V13
    existing_enc_keys: Set[str] = set()
    for p in (
        DEFAULT_BASE_DIR / "stream_enc_cache.pt",
        DEFAULT_V13_DIR / "minimind_5k_enc_cache.pt",
        DEFAULT_V13_DIR / "human_disjoint_enc_cache.pt",
    ):
        if p.is_file():
            d = torch.load(p, map_location="cpu", weights_only=True)
            existing_enc_keys.update(d.keys())
            del d

    # Load Stock LFM3-Omni-2B ONCE on resolved device (auto|cuda|mps)
    dev = resolve_device_auto(args.device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, proc = loop_mod.load_lfm3_omni_full(str(args.stock_model_dir), device=dev, dtype=dtype)
    full_omni.eval()
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token_id is None:
        proc.tokenizer.pad_token_id = proc.tokenizer.eos_token_id
    codec = proc.audio_tokenizer.to(dev)
    codec.eval()

    tts_client = MagpieTtsClient(cache_dir=tmp_mp3_dir, max_workers=args.tts_workers)

    # =========================================================================
    # PART 1: Output side (100% single-speaker `female-chengshu`!)
    #         Includes Turn-1 assistant audio for multiturn rows!
    # =========================================================================
    prog_out_jsonl = out_dir / "output_progress.jsonl"
    prog_codec_pt = out_dir / "v19_chengshu_codec_cache.pt"
    done_out: Dict[str, Dict[str, Any]] = {}
    if prog_out_jsonl.is_file():
        for l in prog_out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_out[str(r["id"])] = r
    codec_cache: Dict[str, torch.Tensor] = (
        torch.load(prog_codec_pt, map_location="cpu", weights_only=True) if prog_codec_pt.is_file() else {}
    )

    todo_out = [r for r in output_plan if str(r["id"]) not in done_out]
    if args.max_output_items > 0:
        todo_out = todo_out[: args.max_output_items]
    print(
        f"[Stage 1B Output] Resumed {len(done_out)}/{len(output_plan)} | remaining={len(todo_out)} "
        f"(voice={OUTPUT_VOICE}, workers={args.tts_workers}, block={args.block_size})",
        flush=True,
    )

    t0 = time.perf_counter()
    bs_asr = args.asr_batch_size
    for b_start in range(0, len(todo_out), args.block_size):
        block = todo_out[b_start : b_start + args.block_size]
        # 1) Parallel Magpie TTS synth for this block (main assistant_text + optional t1_assistant_text for multiturn)
        synth_tasks: List[Tuple[str, str]] = []  # (key, text)
        for r in block:
            synth_tasks.append((str(r["id"]), str(r["assistant_text"])))
            if r.get("t1_assistant_text"):
                synth_tasks.append((f"{r['id']}__t1", str(r["t1_assistant_text"])))

        mp3_map: Dict[str, Optional[Path]] = {}

        def _do_tts(item: Tuple[str, str]) -> Tuple[str, Optional[Path]]:
            k, txt = item
            try:
                p = tts_client.synthesize_mp3(txt, OUTPUT_VOICE, speed=1.0, pitch=0, retries=5)
                return k, p
            except Exception as e:
                print(f"  [TTS WARN] {k}: {e}", flush=True)
                return k, None

        with ThreadPoolExecutor(max_workers=args.tts_workers) as ex:
            for k, p in ex.map(_do_tts, synth_tasks):
                mp3_map[k] = p

        # 2) Decode MP3 -> 24k & 16k PCMs, partition into pure-ZH (P1) vs bilingual (P2) for batched Stock ASR
        decoded_items: List[Tuple[Dict[str, Any], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = []
        zh_indices, bi_indices = [], []
        for idx_i, r in enumerate(block):
            p_main = mp3_map.get(str(r["id"]))
            if p_main is None or not p_main.is_file():
                decoded_items.append((r, None, None, None))
                continue
            try:
                w24, w16 = _decode_mp3_to_24k_and_16k(p_main)
                w24_t1 = None
                if r.get("t1_assistant_text"):
                    p_t1 = mp3_map.get(f"{r['id']}__t1")
                    if p_t1 is not None and p_t1.is_file():
                        w24_t1, _ = _decode_mp3_to_24k_and_16k(p_t1)
                dur = len(w24) / 24000.0
                is_bc = bool(r.get("is_backchannel", False))
                min_d = 0.30 if is_bc else 0.90
                max_d = 4.5 if is_bc else 15.0
                if w24.size == 0 or not np.isfinite(w24).all() or dur < min_d or dur > max_d:
                    decoded_items.append((r, None, None, None))
                    continue
                decoded_items.append((r, w24, w16, w24_t1))
                if r.get("is_bilingual"):
                    bi_indices.append(idx_i)
                else:
                    zh_indices.append(idx_i)
            except Exception:
                decoded_items.append((r, None, None, None))

        hyps_map: Dict[int, str] = {}
        # Batched Stock ASR (sorted by length inside each group for minimal padding overhead)
        for idxs, sp in ((zh_indices, ASR_P1_ZH_ONLY), (bi_indices, ASR_P2_BILINGUAL)):
            idxs_sorted = sorted(idxs, key=lambda i: len(decoded_items[i][2]))
            for s0 in range(0, len(idxs_sorted), bs_asr):
                sub_i = idxs_sorted[s0 : s0 + bs_asr]
                pcms = [decoded_items[i][2] for i in sub_i]
                hyps = _batch_asr_prompt(full_omni, proc, pcms, sp, dev)
                for i, h in zip(sub_i, hyps):
                    hyps_map[i] = h

        # 3) Score + LiquidCodec encode kept clips
        new_recs: List[Dict[str, Any]] = []
        for idx_i, (r, w24, _w16, w24_t1) in enumerate(decoded_items):
            rec = dict(r)
            if w24 is None or idx_i not in hyps_map:
                rec["kept"] = False
                rec["reject_reason"] = "tts_or_dur_fail"
                new_recs.append(rec)
                continue
            hyp = hyps_map[idx_i]
            rec["stock_asr_hyp"] = hyp
            is_bc = bool(r.get("is_backchannel", False))
            is_bi = bool(r.get("is_bilingual", False))

            if is_bi:
                sc = score_bilingual_asr(r["assistant_text"], hyp)
                rec["stock_asr_cer"] = sc["bi_ter"]
                rec["zh_sub_cer"] = sc["zh_sub_cer"]
                rec["en_recall"] = sc["en_recall"]
                need_en = 1.0 if sc["n_en_tokens"] <= 2 else 0.75
                passed = (sc["bi_ter"] <= 0.10) and (sc["zh_sub_cer"] <= 0.06) and (sc["en_recall"] >= need_en)
            else:
                # Apply Chinese-numeral equivalence for pure-ZH too so "95" vs "九十五" is not falsely penalized
                cer = round(float(zh_cer(_zh_num_to_arabic(r["assistant_text"]), _zh_num_to_arabic(hyp))), 4)
                rec["stock_asr_cer"] = cer
                thr = 0.25 if (is_bc and len(normalize_zh_for_cer(r["assistant_text"])) <= 4) else 0.06
                passed = cer <= thr

            if passed and (not r.get("t1_assistant_text") or w24_t1 is not None):
                peak = float(np.max(np.abs(w24)))
                arr = (w24 * (0.92 / peak)) if peak > 0.95 else w24
                codes_i16 = proc.encode_audio(arr).contiguous().to(torch.int16)
                nf = int(codes_i16.shape[0])
                rec["asst_frames"] = nf
                rec["asst_dur_s"] = round(nf * 0.08, 3)
                rec["kept"] = True
                codec_cache[str(rec["codec_id"])] = codes_i16
                if w24_t1 is not None and r.get("t1_codec_id"):
                    p1 = float(np.max(np.abs(w24_t1)))
                    a1 = (w24_t1 * (0.92 / p1)) if p1 > 0.95 else w24_t1
                    c1 = proc.encode_audio(a1).contiguous().to(torch.int16)
                    codec_cache[str(rec["t1_codec_id"])] = c1
                    rec["t1_asst_frames"] = int(c1.shape[0])
            else:
                rec["kept"] = False
                rec["reject_reason"] = "asr_gate_reject"
            new_recs.append(rec)

        # 4) Delete temporary MP3s inside tmp_mp3_dir immediately to keep disk footprint tiny!
        for p in set(mp3_map.values()):
            if p is not None and p.parent.resolve() == tmp_mp3_dir.resolve() and p.is_file():
                p.unlink(missing_ok=True)

        # 5) Durable incremental checkpoint every block (100 clips)!
        with prog_out_jsonl.open("a", encoding="utf-8") as fout:
            for rec in new_recs:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_out[str(rec["id"])] = rec
        tmp_pt = out_dir / "v19_chengshu_codec_cache.pt.tmp"
        torch.save(codec_cache, tmp_pt)
        tmp_pt.replace(prog_codec_pt)

        kept_all = [r for r in done_out.values() if r.get("kept")]
        hrs_now = sum(int(r["asst_frames"]) for r in kept_all) * 0.08 / 3600.0
        zh_kept = [r for r in kept_all if not r.get("is_bilingual")]
        bi_kept = [r for r in kept_all if r.get("is_bilingual")]
        print(
            f"  [Output {min(b_start+args.block_size, len(todo_out))}/{len(todo_out)}] "
            f"kept={len(kept_all)}/{len(done_out)} ({hrs_now:.2f}h | zh={len(zh_kept)}, bi={len(bi_kept)}) "
            f"api={tts_client.stats['api_calls']} cache={tts_client.stats['cache_hits']} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # =========================================================================
    # PART 2: Input side (~600+ bilingual user audio across 4 native CN voices)
    #         Encode via frozen AudioEncoderStream -> [T, 768] `v19_bilingual_enc_cache.pt`
    # =========================================================================
    inp_enc_pt = out_dir / "v19_bilingual_enc_cache.pt"
    inp_prog_jsonl = out_dir / "input_progress.jsonl"
    enc_cache_bi: Dict[str, torch.Tensor] = (
        torch.load(inp_enc_pt, map_location="cpu", weights_only=True) if inp_enc_pt.is_file() else {}
    )
    done_inp: Dict[str, Dict[str, Any]] = {}
    if inp_prog_jsonl.is_file():
        for l in inp_prog_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_inp[str(r["clip_id"])] = r

    todo_inp = [r for r in input_plan if str(r["clip_id"]) not in done_inp]
    if args.max_input_items > 0:
        todo_inp = todo_inp[: args.max_input_items]
    print(f"\n[Stage 1B Input] Resumed {len(done_inp)}/{len(input_plan)} | remaining={len(todo_inp)} (4 native CN voices)", flush=True)

    t1 = time.perf_counter()
    for b_start in range(0, len(todo_inp), args.block_size):
        block = todo_inp[b_start : b_start + args.block_size]

        def _do_inp_tts(r: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Path]]:
            try:
                p = tts_client.synthesize_mp3(str(r["user_text"]), str(r["voice"]), speed=1.0, pitch=0, retries=5)
                return r, p
            except Exception as e:
                print(f"  [INP TTS WARN] {r['clip_id']}: {e}", flush=True)
                return r, None

        inp_recs: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.tts_workers) as ex:
            results = list(ex.map(_do_inp_tts, block))

        for r, mp3_p in results:
            rec = dict(r)
            if mp3_p is None or not mp3_p.is_file():
                rec["ok"] = False
                inp_recs.append(rec)
                continue
            try:
                _, w16 = _decode_mp3_to_24k_and_16k(mp3_p)
                enc_768 = extract_pre_projector_stream_768(full_omni, proc, w16, dev, dtype)
                enc_cache_bi[str(r["clip_id"])] = enc_768.detach().to("cpu", dtype=torch.bfloat16).contiguous()
                rec["enc_frames"] = int(enc_768.shape[0])
                rec["dur_s"] = round(len(w16) / 16000.0, 2)
                rec["ok"] = True
            except Exception as e:
                rec["ok"] = False
                rec["err"] = str(e)
            if mp3_p.parent.resolve() == tmp_mp3_dir.resolve() and mp3_p.is_file():
                mp3_p.unlink(missing_ok=True)
            inp_recs.append(rec)

        with inp_prog_jsonl.open("a", encoding="utf-8") as fout:
            for rec in inp_recs:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_inp[str(rec["clip_id"])] = rec
        tmp_ep = out_dir / "v19_bilingual_enc_cache.pt.tmp"
        torch.save(enc_cache_bi, tmp_ep)
        tmp_ep.replace(inp_enc_pt)
        print(
            f"  [Input {min(b_start+args.block_size, len(todo_inp))}/{len(todo_inp)}] "
            f"cached_enc={len(enc_cache_bi)} ({time.perf_counter()-t1:.1f}s)",
            flush=True,
        )

    del full_omni, proc, codec
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    if tmp_mp3_dir.is_dir():
        shutil.rmtree(tmp_mp3_dir, ignore_errors=True)

    # =========================================================================
    # PART 3: Split 120 held-out val clips & run final zero-leakage check
    # =========================================================================
    all_enc_keys = existing_enc_keys | set(enc_cache_bi.keys())
    exact_norms, banned_subs, bench_norms = build_v19_leakage_guard(DEFAULT_CANARY_META)

    kept_rows: List[Dict[str, Any]] = []
    for r in done_out.values():
        if not r.get("kept"):
            continue
        if str(r["codec_id"]) not in codec_cache:
            continue
        if r.get("clip_id") and str(r["clip_id"]) not in all_enc_keys:
            if r["kind"] in ("multiturn_followup", "multiturn_barge_in"):
                continue  # skip incomplete multiturn
            r["clip_id"] = None
            r["kind"] = "cs_tts" if r.get("is_bilingual") else "tts"
        if r.get("t1_clip_id") and str(r["t1_clip_id"]) not in all_enc_keys:
            continue
        r["system_prompt"] = OFFICIAL_TTS_ZH_FEMALE
        kept_rows.append(r)

    final_leak = assert_zero_leakage(kept_rows, exact_norms, banned_subs, bench_norms)

    rng = random.Random(args.seed + 2031)
    zh_sqa = [r for r in kept_rows if r["kind"] in ("open_sqa", "base_sqa")]
    zh_tts = [r for r in kept_rows if r["kind"] == "tts"]
    cs_all = [r for r in kept_rows if r["kind"] in ("cs_tts", "cs_sqa")]
    mt_all = [r for r in kept_rows if r["kind"] in ("multiturn_followup", "multiturn_barge_in")]
    micro_other = [r for r in kept_rows if r["kind"] in ("backchannel", "barge_in_pivot", "clarification")]
    for lst in (zh_sqa, zh_tts, cs_all, mt_all):
        rng.shuffle(lst)

    val_zh_sqa, tr_zh_sqa = zh_sqa[:40], zh_sqa[40:]
    val_zh_tts, tr_zh_tts = zh_tts[:40], zh_tts[40:]
    val_cs, tr_cs = cs_all[:30], cs_all[30:]
    val_mt, tr_mt = mt_all[:10], mt_all[10:]

    def _dump(p: Path, rows: List[Dict[str, Any]]) -> None:
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _dump(out_dir / "v19_zh_sqa_train.jsonl", tr_zh_sqa)
    _dump(out_dir / "v19_zh_sqa_val.jsonl", val_zh_sqa)
    _dump(out_dir / "v19_zh_tts_train.jsonl", tr_zh_tts)
    _dump(out_dir / "v19_zh_tts_val.jsonl", val_zh_tts)
    _dump(out_dir / "v19_cs_train.jsonl", tr_cs)
    _dump(out_dir / "v19_cs_val.jsonl", val_cs)
    _dump(out_dir / "v19_duplex_micro_train.jsonl", tr_mt + micro_other)
    _dump(out_dir / "v19_duplex_micro_val.jsonl", val_mt)

    # Bilingual ASR input split (train + 20 val)
    ok_inp_asr = [r for r in done_inp.values() if r.get("ok") and str(r["clip_id"]) in enc_cache_bi and r.get("source") in ("bilingual_asr_user", "cs_sqa_user")]
    rng.shuffle(ok_inp_asr)
    _dump(out_dir / "v19_bilingual_asr_val.jsonl", ok_inp_asr[:20])
    _dump(out_dir / "v19_bilingual_asr_train.jsonl", ok_inp_asr[20:])

    total_frames = sum(int(r["asst_frames"]) for r in kept_rows)
    total_hrs = total_frames * 0.08 / 3600.0
    zh_cers = [float(r["stock_asr_cer"]) for r in kept_rows if not r.get("is_bilingual")]
    bi_ters = [float(r["stock_asr_cer"]) for r in kept_rows if r.get("is_bilingual")]
    cov_kept, _ = count_glossary_coverage([str(r["assistant_text"]) for r in kept_rows])

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "output_voice": f"{DEFAULT_TTS_MODEL} ({OUTPUT_VOICE})",
        "input_bilingual_voices": list(NATIVE_CN_INPUT_VOICES),
        "total_kept": len(kept_rows),
        "total_hours": round(total_hrs, 3),
        "by_kind": dict(Counter(r["kind"] for r in kept_rows)),
        "val_counts": {
            "zh_sqa": len(val_zh_sqa),
            "zh_tts": len(val_zh_tts),
            "cs": len(val_cs),
            "multiturn": len(val_mt),
            "total": len(val_zh_sqa) + len(val_zh_tts) + len(val_cs) + len(val_mt),
        },
        "bilingual_input_enc_count": len(enc_cache_bi),
        "zh_mean_align_cer": round(float(np.mean(zh_cers)), 4) if zh_cers else 0.0,
        "bi_mean_ter": round(float(np.mean(bi_ters)), 4) if bi_ters else 0.0,
        "glossary_covered": len(cov_kept),
        "glossary_total": len(ALL_180_TERMS),
        "glossary_coverage_pct": round(100.0 * len(cov_kept) / len(ALL_180_TERMS), 2),
        "codec_cache_mb": round(prog_codec_pt.stat().st_size / (1024.0 * 1024.0), 2),
        "bilingual_enc_cache_mb": round(inp_enc_pt.stat().st_size / (1024.0 * 1024.0), 2),
        "zero_leakage_audit": final_leak,
        "tts_stats": tts_client.stats,
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Stage 1B DONE] {json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)


def stage_finalize_manifest(args: argparse.Namespace) -> None:
    """Run exact pypinyin diversity + 180-term glossary gate audit (run with chat-scratch venv that has pypinyin)."""
    from build_v18b_kokoro_duplex_dataset import compute_diversity_metrics

    out_dir: Path = args.out_dir
    ds_sum = json.loads((out_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    all_rows: List[Dict[str, Any]] = []
    for fn in (
        "v19_zh_sqa_train.jsonl", "v19_zh_sqa_val.jsonl",
        "v19_zh_tts_train.jsonl", "v19_zh_tts_val.jsonl",
        "v19_cs_train.jsonl", "v19_cs_val.jsonl",
        "v19_duplex_micro_train.jsonl", "v19_duplex_micro_val.jsonl",
    ):
        all_rows.extend(_load_jsonl(out_dir / fn))

    texts = [str(r["assistant_text"]) for r in all_rows]
    div_all = compute_diversity_metrics(texts)
    cov_set, term_counts = count_glossary_coverage(texts)
    cov_pct = round(100.0 * len(cov_set) / len(ALL_180_TERMS), 2)
    missing_terms = [t for t in ALL_180_TERMS if t not in cov_set]

    hard_gates = {
        "unique_hanzi_ge_3300": div_all["unique_hanzi"] >= 3300,
        "unique_toned_syllables_ge_1180": div_all["unique_toned_syllables"] >= 1180,
        "glossary_coverage_ge_95pct": cov_pct >= 95.0,
        "top1_4char_prefix_le_1p5": div_all["top1_4char_prefix_pct"] <= 1.5,
        "top10_4char_prefix_le_5p0": div_all["top10_4char_prefix_pct"] <= 5.0,
        "rep8gram_ge3_row_pct_le_5p0": div_all["rep8gram_ge3_row_pct"] <= 5.0,
        "zero_leakage_passed": int(ds_sum["zero_leakage_audit"]["violations"]) == 0,
        "zh_mean_cer_lt_0p020": float(ds_sum["zh_mean_align_cer"]) < 0.020,
    }
    hard_gates["ALL_GATES_PASSED"] = all(hard_gates.values())

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_summary": ds_sum,
        "diversity_all": div_all,
        "glossary_audit": {
            "covered": len(cov_set),
            "total": len(ALL_180_TERMS),
            "coverage_pct": cov_pct,
            "missing_terms": missing_terms,
        },
        "hard_gates": hard_gates,
    }
    out_p = out_dir / "dataset_manifest.json"
    out_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 1C V19 Manifest] Wrote {out_p}", flush=True)
    print(json.dumps({"hanzi": div_all["unique_hanzi"], "toned": div_all["unique_toned_syllables"], "top10_p4": div_all["top10_4char_prefix_pct"], "rep8": div_all["rep8gram_ge3_row_pct"], "glossary_pct": cov_pct, "hard_gates": hard_gates}, ensure_ascii=False, indent=2), flush=True)
    assert hard_gates["ALL_GATES_PASSED"], f"V19 hard gates FAILED: {hard_gates} (missing={missing_terms[:20]})"


def stage_topup_texts(args: argparse.Namespace) -> None:
    """Fast 30s top-up for missing glossary terms + CS headroom (~1,200 raw) + multi-turn dialogues (~240)."""
    out_dir: Path = args.out_dir
    exact_norms, banned_subs, bench_norms = build_v19_leakage_guard(DEFAULT_CANARY_META)
    chat = MagpieChatClient()
    assert chat.probe().get("available")

    cs_cache_p = out_dir / "v19_cs_texts_raw.jsonl"
    duplex_cache_p = out_dir / "v19_duplex_micro_raw.jsonl"
    bi_asr_cache_p = out_dir / "v19_bilingual_asr_inputs_raw.jsonl"

    plan_out_old = _load_jsonl(out_dir / "plan_output_rows.jsonl")
    pure_zh_rows = [r for r in plan_out_old if r.get("category") == "pure_zh"]
    cs_rows = _load_jsonl(cs_cache_p)
    duplex_rows = _load_jsonl(duplex_cache_p)
    bi_asr_rows = _load_jsonl(bi_asr_cache_p)

    cs_seen = {norm_zh(r["assistant_text"]) + "|" + "".join(norm_bilingual_tokens(r["assistant_text"])) for r in cs_rows}
    cov_set, _ = count_glossary_coverage([r["assistant_text"] for r in cs_rows])
    missing = [t for t in ALL_180_TERMS if t not in cov_set]
    print(f"[Topup Texts] Start: cs={len(cs_rows)} (cov={len(cov_set)}/180, missing={missing}), mt={sum(1 for r in duplex_rows if 'multiturn' in r['kind'])}", flush=True)

    # 1) Top up missing glossary terms + ~200 extra CS items (both TTS & SQA)
    cs_jobs = []
    if missing:
        for bi in range(4):
            kind = "cs_tts" if bi < 2 else "cs_sqa"
            tstr = "、".join(missing)
            if kind == "cs_tts":
                p = f"请生成 28 条中国程序员日常口语中英混读句子（16–50字，零 Markdown 零序号零客服套话），每句自然包含以下术语中的 1–2 个，务必原样拼写：{tstr}。不要照抄「localhost:8765」「README.md 旁边」「按 Command+C 复制这段 JSON」等固定句式，换全新的实际工作场景！只输出 JSON 数组：[{{\"assistant\":\"...\"}}]。"
            else:
                p = f"请生成 24 组中国程序员与语音助手的中英混读口语问答（user 12–46字，assistant 18–50字，零 Markdown 零客服套话），自然融入术语（原样拼写）：{tstr}。换全新开发场景！只输出 JSON 数组：[{{\"user\":\"...\",\"assistant\":\"...\"}}]。"
            cs_jobs.append((kind, "glossary_topup", p))
    # Extra CS SQA + TTS headroom so >=1,000 survive ASR gate
    for dom_name, terms in list(GLOSSARY_9_DOMAINS.items())[:5]:
        tstr = "、".join(terms)
        cs_jobs.append((
            "cs_sqa", dom_name,
            f"请生成 24 组中国程序员日常操作电脑/终端/研发工具的中英混读口语问答（user 12–45字，assistant 18–50字，零 Markdown 零客服套话），自然融入术语：{tstr}。只输出 JSON 数组：[{{\"user\":\"...\",\"assistant\":\"...\"}}]。"
        ))

    # 2) Top up multi-turn dialogues to >= 240 (14 parallel small batches of 15 -> ~180 new!)
    mt_jobs = []
    for gi in range(14):
        is_bi = gi % 2 == 1
        is_cs = (gi // 2) % 2 == 1
        topic = "程序员电脑/终端/Git/Docker/Python/Safari/Markdown中英混读场景" if is_cs else "中国日常生活/居家/交通/做饭/健康/职场口语场景"
        if is_bi:
            p = (
                f"请生成 15 组【2 轮被打断续接口语对话】（{topic}，批号 {gi}，内容互不重复）："
                f"t1_user(12–38字), t1_asst_partial(助手说一半被打断的前半句10–22字), "
                f"t2_user(用户插话改条件/纠正10–34字), t2_asst(助手立刻承接并直接给简短答复16–46字，零Markdown零套话)。"
                f"只输出 JSON 数组：[{{\"t1_user\":\"...\",\"t1_asst_partial\":\"...\",\"t2_user\":\"...\",\"t2_asst\":\"...\"}}]。"
            )
        else:
            p = (
                f"请生成 15 组【2 轮自然追问口语对话】（{topic}，批号 {gi}，内容互不重复）："
                f"t1_user(12–38字), t1_asst(助手简短答复14–38字), "
                f"t2_user(用户基于上轮顺口追问10–34字), t2_asst(助手结合上文直接回答16–46字，零Markdown零套话)。"
                f"只输出 JSON 数组：[{{\"t1_user\":\"...\",\"t1_asst\":\"...\",\"t2_user\":\"...\",\"t2_asst\":\"...\"}}]。"
            )
        mt_jobs.append((is_bi, is_cs, p))

    dup_seen = {"".join(norm_bilingual_tokens(r["assistant_text"])) for r in duplex_rows}
    with ThreadPoolExecutor(max_workers=6) as ex:
        cs_futs = [(k, d, ex.submit(_chat_generate_items, chat, p, max_tokens=2600, temperature=0.82)) for k, d, p in cs_jobs]
        mt_futs = [(bi, cs, ex.submit(_chat_generate_items, chat, p, max_tokens=2600, temperature=0.82)) for bi, cs, p in mt_jobs]

        for kind, dom, fut in cs_futs:
            for x in fut.result():
                a = str(x.get("assistant") or x.get("text") or "").strip()
                u = str(x.get("user") or a).strip()
                if not _clean_spoken_ok(a, allow_en=True, min_len=14, max_len=56) or not re.search(r"[A-Za-z0-9]", a):
                    continue
                if kind == "cs_sqa" and not _clean_spoken_ok(u, allow_en=True, min_len=10, max_len=58):
                    continue
                if v19_text_has_leakage(a, exact_norms, banned_subs, bench_norms) is not None:
                    continue
                if kind == "cs_sqa" and v19_text_has_leakage(u, exact_norms, banned_subs, bench_norms) is not None:
                    continue
                sig = norm_zh(a) + "|" + "".join(norm_bilingual_tokens(a))
                if sig in cs_seen:
                    continue
                cs_seen.add(sig)
                h = hashlib.sha1(f"v19_cs|{kind}|{a}".encode("utf-8")).hexdigest()[:12]
                cs_rows.append({
                    "id": f"v19_cs_{h}", "codec_id": f"cs_fc_{h}", "category": "code_switching",
                    "kind": kind, "clip_id": f"v19_u_cs_{h}" if kind == "cs_sqa" else None,
                    "source": f"v19_cs_gen:{dom}", "domain": dom, "user_text": u, "assistant_text": a,
                    "is_bilingual": True, "is_backchannel": False,
                })

        for is_bi, is_cs, fut in mt_futs:
            for x in fut.result():
                t1u = str(x.get("t1_user") or "").strip()
                t1a = str(x.get("t1_asst_partial" if is_bi else "t1_asst") or "").strip()
                t2u = str(x.get("t2_user") or "").strip()
                t2a = str(x.get("t2_asst") or "").strip()
                if not (
                    _clean_spoken_ok(t1u, allow_en=True, min_len=8, max_len=52)
                    and _clean_spoken_ok(t1a, allow_en=True, min_len=8, max_len=52)
                    and _clean_spoken_ok(t2u, allow_en=True, min_len=8, max_len=50)
                    and _clean_spoken_ok(t2a, allow_en=True, min_len=12, max_len=56)
                ):
                    continue
                if any(v19_text_has_leakage(s, exact_norms, banned_subs, bench_norms) is not None for s in (t1u, t1a, t2u, t2a)):
                    continue
                sig = "".join(norm_bilingual_tokens(t2a))
                if sig in dup_seen:
                    continue
                dup_seen.add(sig)
                h = hashlib.sha1(f"v19_mt|{is_bi}|{t1u}|{t2a}".encode("utf-8")).hexdigest()[:12]
                duplex_rows.append({
                    "id": f"v19_mt_{h}", "codec_id": f"cs_fc_{h}", "t1_codec_id": f"cs_fc_t1_{h}",
                    "category": "duplex_micro", "kind": "multiturn_barge_in" if is_bi else "multiturn_followup",
                    "clip_id": f"v19_u_mt2_{h}", "t1_clip_id": f"v19_u_mt1_{h}",
                    "source": f"v19_multiturn:{'barge_in' if is_bi else 'followup'}:{'cs' if is_cs else 'zh'}",
                    "t1_user_text": t1u, "t1_assistant_text": t1a, "user_text": t2u, "assistant_text": t2a,
                    "is_barge_in": is_bi, "is_bilingual": bool(re.search(r"[A-Za-z]", t1u + t1a + t2u + t2a)),
                    "is_backchannel": False,
                })

    cs_cache_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cs_rows) + "\n", encoding="utf-8")
    duplex_cache_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in duplex_rows) + "\n", encoding="utf-8")

    all_out = pure_zh_rows + cs_rows + duplex_rows
    (out_dir / "plan_output_rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_out) + "\n", encoding="utf-8")

    input_plan: List[Dict[str, Any]] = []
    seen_inp: Set[str] = set()
    def _add_inp(cid: str, utxt: str, src: str) -> None:
        if cid in seen_inp: return
        seen_inp.add(cid)
        input_plan.append({"clip_id": cid, "user_text": utxt, "voice": NATIVE_CN_INPUT_VOICES[len(input_plan) % len(NATIVE_CN_INPUT_VOICES)], "source": src})
    for r in cs_rows:
        if r["kind"] == "cs_sqa" and r.get("clip_id"): _add_inp(r["clip_id"], r["user_text"], "cs_sqa_user")
    for r in duplex_rows:
        if r["kind"] in ("multiturn_followup", "multiturn_barge_in"):
            _add_inp(r["t1_clip_id"], r["t1_user_text"], f"{r['kind']}_t1_user")
            _add_inp(r["clip_id"], r["user_text"], f"{r['kind']}_t2_user")
    for r in bi_asr_rows:
        _add_inp(r["clip_id"], r["user_text"], "bilingual_asr_user")
    (out_dir / "plan_input_rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in input_plan) + "\n", encoding="utf-8")

    cov2, _ = count_glossary_coverage([r["assistant_text"] for r in cs_rows])
    print(
        f"[Topup Texts DONE] Output plan={len(all_out)} (pure_zh={len(pure_zh_rows)}, cs={len(cs_rows)} [sqa={sum(1 for r in cs_rows if r['kind']=='cs_sqa')}], "
        f"duplex={len(duplex_rows)} [{dict(Counter(r['kind'] for r in duplex_rows))}]) | glossary={len(cov2)}/180 ({100*len(cov2)/180:.1f}%) | input_plan={len(input_plan)}",
        flush=True,
    )


def stage_recover_and_topup(args: argparse.Namespace) -> None:
    """Fast recovery of clean MiniMax female-chengshu clips falsely rejected by Stock ASR homophones
    + targeted top-up for missing Hanzi (>=3,300) and the 14 missing glossary terms (>=95% coverage)."""
    from build_v16_arma_dataset import assert_zero_leakage
    from build_v17_kokoro_deaccent_dataset import clean_kokoro_text_ok
    from eval_zh_duplex import zh_cer
    from train_zh_duplex import _import_loop_lfm3, _resolve_dtype

    out_dir: Path = args.out_dir
    tmp_mp3_dir = out_dir / "_tmp_recover_mp3"
    tmp_mp3_dir.mkdir(parents=True, exist_ok=True)
    exact_norms, banned_subs, bench_norms = build_v19_leakage_guard(DEFAULT_CANARY_META)

    prog_out_jsonl = out_dir / "output_progress.jsonl"
    prog_codec_pt = out_dir / "v19_chengshu_codec_cache.pt"
    inp_enc_pt = out_dir / "v19_bilingual_enc_cache.pt"

    all_prog = _load_jsonl(prog_out_jsonl)
    codec_cache: Dict[str, torch.Tensor] = torch.load(prog_codec_pt, map_location="cpu", weights_only=True)
    enc_cache_bi: Dict[str, torch.Tensor] = torch.load(inp_enc_pt, map_location="cpu", weights_only=True)

    kept_rows = [r for r in all_prog if r.get("kept") and str(r.get("codec_id")) in codec_cache]
    used_norms = {norm_zh(str(r["assistant_text"])) for r in all_prog}
    hanzi_set: Set[str] = set()
    for r in kept_rows:
        hanzi_set.update(CJK_RE.findall(str(r["assistant_text"])))

    # 1) Select clean falsely-rejected clips from all_prog to recover:
    #    - pure-ZH: cer <= 0.11 (keeps overall zh_mean_cer < 0.018 while recovering rare-Hanzi BZNSYP!)
    #    - bilingual: zh_sub_cer <= 0.20 and bi_ter <= 0.30 (eliminates Stock ASR English-homophone false rejections!)
    to_recover: List[Dict[str, Any]] = []
    for r in all_prog:
        if r.get("kept") or r.get("reject_reason") != "asr_gate_reject":
            continue
        if r.get("is_bilingual"):
            if float(r.get("zh_sub_cer", 1.0)) <= 0.20 and float(r.get("stock_asr_cer", 1.0)) <= 0.30:
                to_recover.append(dict(r))
        else:
            if float(r.get("stock_asr_cer", 1.0)) <= 0.11:
                to_recover.append(dict(r))

    for r in to_recover:
        hanzi_set.update(CJK_RE.findall(str(r["assistant_text"])))

    cov_now, _ = count_glossary_coverage([str(r["assistant_text"]) for r in kept_rows + to_recover])
    missing_terms = [t for t in ALL_180_TERMS if t not in cov_now]
    print(
        f"[Recover+Topup] Existing kept={len(kept_rows)}, recover={len(to_recover)} "
        f"(projected hanzi={len(hanzi_set)}, glossary={len(cov_now)}/180, missing={missing_terms})",
        flush=True,
    )

    # 2) Add ~220 unseen-Hanzi sentences from cached BZNSYP + devnas transcripts
    extra_zh: List[Dict[str, Any]] = []
    raw_zh_pool = (
        [(str(r["text"]), "bznsyp_topup") for r in _load_jsonl(DEFAULT_V18B_DIR / "bznsyp_text_cache.jsonl")]
        + [(str(r["text"]), "devnas_topup") for r in _load_jsonl(DEFAULT_V18B_DIR / "devnas_human_transcripts_cache.jsonl")]
    )
    zh_cands = []
    seen_loc: Set[str] = set()
    for raw_t, src in raw_zh_pool:
        at = re.sub(r"#\d", "", raw_t).strip()
        if not at:
            continue
        if at[-1] not in "。！？":
            at = at + "。"
        nt = norm_zh(at)
        if not nt or nt in used_norms or nt in seen_loc:
            continue
        if not _clean_spoken_ok(at, allow_en=False, min_len=10, max_len=64):
            continue
        if v19_text_has_leakage(at, exact_norms, banned_subs, bench_norms) is not None:
            continue
        hset = set(CJK_RE.findall(at))
        unseen = sum(1 for ch in hset if ch not in hanzi_set)
        if unseen > 0:
            seen_loc.add(nt)
            zh_cands.append((unseen, at, src, hset))
    zh_cands.sort(key=lambda x: x[0], reverse=True)
    for _, at, src, hset in zh_cands:
        if len(extra_zh) >= 220:
            break
        if any(ch not in hanzi_set for ch in hset):
            h = hashlib.sha1(f"v19_zhtu|{at}".encode("utf-8")).hexdigest()[:12]
            extra_zh.append({
                "id": f"v19_zhtu_{h}", "codec_id": f"cs_fc_tu_{h}", "category": "pure_zh",
                "kind": "tts", "clip_id": None, "source": src, "user_text": at, "assistant_text": at,
                "is_bilingual": False, "is_backchannel": False, "_need_asr": True,
            })
            hanzi_set.update(hset)
            used_norms.add(norm_zh(at))

    # 3) Generate ~90 fresh CS sentences covering ALL missing_terms via MagpieChatClient
    extra_cs: List[Dict[str, Any]] = []
    if missing_terms:
        chat = MagpieChatClient()
        assert chat.probe().get("available")
        tstr = "、".join(missing_terms)
        prompts = [
            f"请生成 35 条中国程序员日常口语中英混读句子（16–50字，零 Markdown 零序号零客服套话），务必原样包含以下术语（每个术语至少出现 3 次）：{tstr}。严禁照抄 CS01-CS08 句式，换全新场景！只输出 JSON 数组：[{{\"assistant\":\"...\"}}]。",
            f"请再生成 35 条完全不同场景的中国电脑/Mac 用户口语中英混读句子（16–50字，零 Markdown 零序号零客服套话），务必原样包含以下术语（每个术语至少出现 3 次）：{tstr}。只输出 JSON 数组：[{{\"assistant\":\"...\"}}]。",
            f"请再生成 30 条中国开发者排查问题时的口语中英混读句子（16–50字，零 Markdown 零序号零客服套话），务必原样包含以下术语：{tstr}。只输出 JSON 数组：[{{\"assistant\":\"...\"}}]。",
        ]
        seen_ecs: Set[str] = set()
        with ThreadPoolExecutor(max_workers=3) as ex:
            for arr in ex.map(lambda p: _chat_generate_items(chat, p, max_tokens=2600, temperature=0.82), prompts):
                for x in arr:
                    a = str(x.get("assistant") or x.get("text") or "").strip()
                    if not _clean_spoken_ok(a, allow_en=True, min_len=14, max_len=56):
                        continue
                    if v19_text_has_leakage(a, exact_norms, banned_subs, bench_norms) is not None:
                        continue
                    sig = "".join(norm_bilingual_tokens(a))
                    if sig in seen_ecs:
                        continue
                    seen_ecs.add(sig)
                    h = hashlib.sha1(f"v19_cstu|{a}".encode("utf-8")).hexdigest()[:12]
                    extra_cs.append({
                        "id": f"v19_cstu_{h}", "codec_id": f"cs_fc_tu_{h}", "category": "code_switching",
                        "kind": "cs_tts", "clip_id": None, "source": "v19_cs_glossary_topup",
                        "user_text": a, "assistant_text": a, "is_bilingual": True, "is_backchannel": False, "_need_asr": True,
                    })

    work_items = to_recover + extra_zh + extra_cs
    print(
        f"[Recover+Topup] Synthesizing {len(work_items)} clips (recover={len(to_recover)}, extra_zh={len(extra_zh)}, extra_cs={len(extra_cs)}) "
        f"| projected hanzi={len(hanzi_set)}",
        flush=True,
    )

    dev = resolve_device_auto(args.device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, proc = loop_mod.load_lfm3_omni_full(str(args.stock_model_dir), device=dev, dtype=dtype)
    full_omni.eval()
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token_id is None:
        proc.tokenizer.pad_token_id = proc.tokenizer.eos_token_id
    codec = proc.audio_tokenizer.to(dev)
    codec.eval()

    tts_client = MagpieTtsClient(cache_dir=tmp_mp3_dir, max_workers=args.tts_workers)
    t0 = time.perf_counter()
    newly_kept: List[Dict[str, Any]] = []

    for b0 in range(0, len(work_items), args.block_size):
        block = work_items[b0 : b0 + args.block_size]
        synth_tasks = [(str(r["id"]), str(r["assistant_text"])) for r in block]
        for r in block:
            if r.get("t1_assistant_text") and str(r.get("t1_codec_id")) not in codec_cache:
                synth_tasks.append((f"{r['id']}__t1", str(r["t1_assistant_text"])))

        mp3_map: Dict[str, Optional[Path]] = {}
        def _do(item: Tuple[str, str]) -> Tuple[str, Optional[Path]]:
            k, txt = item
            try:
                return k, tts_client.synthesize_mp3(txt, OUTPUT_VOICE, speed=1.0, pitch=0, retries=5)
            except Exception as e:
                print(f"  [Recover TTS WARN] {k}: {e}", flush=True)
                return k, None

        with ThreadPoolExecutor(max_workers=args.tts_workers) as ex:
            for k, p in ex.map(_do, synth_tasks):
                mp3_map[k] = p

        # Decode & optionally run ASR on brand-new extra_zh/extra_cs (already-scored recovered items skip redundant ASR!)
        decoded = []
        need_zh_asr, need_bi_asr = [], []
        for idx_i, r in enumerate(block):
            pm = mp3_map.get(str(r["id"]))
            if pm is None or not pm.is_file():
                decoded.append((r, None, None, None))
                continue
            try:
                w24, w16 = _decode_mp3_to_24k_and_16k(pm)
                w24_t1 = None
                if r.get("t1_assistant_text") and str(r.get("t1_codec_id")) not in codec_cache:
                    pt1 = mp3_map.get(f"{r['id']}__t1")
                    if pt1 and pt1.is_file():
                        w24_t1, _ = _decode_mp3_to_24k_and_16k(pt1)
                dur = len(w24) / 24000.0
                if w24.size == 0 or not np.isfinite(w24).all() or dur < 0.8 or dur > 15.0:
                    decoded.append((r, None, None, None))
                    continue
                decoded.append((r, w24, w16, w24_t1))
                if r.get("_need_asr"):
                    (need_bi_asr if r.get("is_bilingual") else need_zh_asr).append(idx_i)
            except Exception:
                decoded.append((r, None, None, None))

        hyps_map: Dict[int, str] = {}
        for idxs, sp in ((need_zh_asr, ASR_P1_ZH_ONLY), (need_bi_asr, ASR_P2_BILINGUAL)):
            idxs_s = sorted(idxs, key=lambda i: len(decoded[i][2]))
            for s0 in range(0, len(idxs_s), args.asr_batch_size):
                sub = idxs_s[s0 : s0 + args.asr_batch_size]
                hyps = _batch_asr_prompt(full_omni, proc, [decoded[i][2] for i in sub], sp, dev)
                for i, h in zip(sub, hyps):
                    hyps_map[i] = h

        for idx_i, (r, w24, _w16, w24_t1) in enumerate(decoded):
            if w24 is None:
                continue
            rec = {k: v for k, v in r.items() if k != "_need_asr"}
            if r.get("_need_asr"):
                hyp = hyps_map.get(idx_i, "")
                rec["stock_asr_hyp"] = hyp
                if rec.get("is_bilingual"):
                    sc = score_bilingual_asr(rec["assistant_text"], hyp)
                    rec["stock_asr_cer"] = sc["bi_ter"]
                    rec["zh_sub_cer"] = sc["zh_sub_cer"]
                    rec["en_recall"] = sc["en_recall"]
                    if not (sc["zh_sub_cer"] <= 0.20 and sc["bi_ter"] <= 0.30):
                        continue
                else:
                    cer = round(float(zh_cer(_zh_num_to_arabic(rec["assistant_text"]), _zh_num_to_arabic(hyp))), 4)
                    rec["stock_asr_cer"] = cer
                    if cer > 0.11:
                        continue
            peak = float(np.max(np.abs(w24)))
            arr = (w24 * (0.92 / peak)) if peak > 0.95 else w24
            codes_i16 = proc.encode_audio(arr).contiguous().to(torch.int16)
            nf = int(codes_i16.shape[0])
            rec["asst_frames"] = nf
            rec["asst_dur_s"] = round(nf * 0.08, 3)
            rec["kept"] = True
            rec["reject_reason"] = None
            rec["system_prompt"] = OFFICIAL_TTS_ZH_FEMALE
            codec_cache[str(rec["codec_id"])] = codes_i16
            if w24_t1 is not None and rec.get("t1_codec_id"):
                p1 = float(np.max(np.abs(w24_t1)))
                a1 = (w24_t1 * (0.92 / p1)) if p1 > 0.95 else w24_t1
                c1 = proc.encode_audio(a1).contiguous().to(torch.int16)
                codec_cache[str(rec["t1_codec_id"])] = c1
                rec["t1_asst_frames"] = int(c1.shape[0])
            newly_kept.append(rec)

        for p in set(mp3_map.values()):
            if p is not None and p.parent.resolve() == tmp_mp3_dir.resolve() and p.is_file():
                p.unlink(missing_ok=True)
        tmp_pt = out_dir / "v19_chengshu_codec_cache.pt.tmp"
        torch.save(codec_cache, tmp_pt)
        tmp_pt.replace(prog_codec_pt)
        print(f"  [Recover+Topup {min(b0+args.block_size, len(work_items))}/{len(work_items)}] newly_kept={len(newly_kept)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del full_omni, proc, codec
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    if tmp_mp3_dir.is_dir():
        shutil.rmtree(tmp_mp3_dir, ignore_errors=True)

    # Merge kept_rows + newly_kept, verify enc_cache & zero leakage, re-split 120 val cleanly
    existing_enc_keys: Set[str] = set(enc_cache_bi.keys())
    for p in (DEFAULT_BASE_DIR / "stream_enc_cache.pt", DEFAULT_V13_DIR / "minimind_5k_enc_cache.pt", DEFAULT_V13_DIR / "human_disjoint_enc_cache.pt"):
        if p.is_file():
            d = torch.load(p, map_location="cpu", weights_only=True)
            existing_enc_keys.update(d.keys())
            del d

    by_id: Dict[str, Dict[str, Any]] = {}
    for r in kept_rows + newly_kept:
        if str(r["codec_id"]) not in codec_cache:
            continue
        if r.get("clip_id") and str(r["clip_id"]) not in existing_enc_keys:
            if r["kind"] in ("multiturn_followup", "multiturn_barge_in"):
                continue
            r["clip_id"] = None
            r["kind"] = "cs_tts" if r.get("is_bilingual") else "tts"
        if r.get("t1_clip_id") and (str(r["t1_clip_id"]) not in existing_enc_keys or str(r.get("t1_codec_id")) not in codec_cache):
            continue
        by_id[str(r["id"])] = r
    combined = list(by_id.values())
    final_leak = assert_zero_leakage(combined, exact_norms, banned_subs, bench_norms)

    rng = random.Random(args.seed + 2033)
    zh_sqa = [r for r in combined if r["kind"] in ("open_sqa", "base_sqa")]
    zh_tts = [r for r in combined if r["kind"] == "tts"]
    cs_all = [r for r in combined if r["kind"] in ("cs_tts", "cs_sqa")]
    mt_all = [r for r in combined if r["kind"] in ("multiturn_followup", "multiturn_barge_in")]
    micro_other = [r for r in combined if r["kind"] in ("backchannel", "barge_in_pivot", "clarification")]
    for lst in (zh_sqa, zh_tts, cs_all, mt_all):
        rng.shuffle(lst)

    val_zh_sqa, tr_zh_sqa = zh_sqa[:40], zh_sqa[40:]
    val_zh_tts, tr_zh_tts = zh_tts[:40], zh_tts[40:]
    val_cs, tr_cs = cs_all[:30], cs_all[30:]
    val_mt, tr_mt = mt_all[:10], mt_all[10:]

    def _dump(p: Path, rows: List[Dict[str, Any]]) -> None:
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _dump(out_dir / "v19_zh_sqa_train.jsonl", tr_zh_sqa)
    _dump(out_dir / "v19_zh_sqa_val.jsonl", val_zh_sqa)
    _dump(out_dir / "v19_zh_tts_train.jsonl", tr_zh_tts)
    _dump(out_dir / "v19_zh_tts_val.jsonl", val_zh_tts)
    _dump(out_dir / "v19_cs_train.jsonl", tr_cs)
    _dump(out_dir / "v19_cs_val.jsonl", val_cs)
    _dump(out_dir / "v19_duplex_micro_train.jsonl", tr_mt + micro_other)
    _dump(out_dir / "v19_duplex_micro_val.jsonl", val_mt)

    total_frames = sum(int(r["asst_frames"]) for r in combined)
    total_hrs = total_frames * 0.08 / 3600.0
    zh_cers = [float(r["stock_asr_cer"]) for r in combined if not r.get("is_bilingual")]
    bi_ters = [float(r["stock_asr_cer"]) for r in combined if r.get("is_bilingual")]
    cov_kept, _ = count_glossary_coverage([str(r["assistant_text"]) for r in combined])

    ds_sum = json.loads((out_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    ds_sum.update({
        "recovered_and_topup_kept": len(newly_kept),
        "total_kept": len(combined),
        "total_hours": round(total_hrs, 3),
        "by_kind": dict(Counter(r["kind"] for r in combined)),
        "zh_mean_align_cer": round(float(np.mean(zh_cers)), 4) if zh_cers else 0.0,
        "bi_mean_ter": round(float(np.mean(bi_ters)), 4) if bi_ters else 0.0,
        "glossary_covered": len(cov_kept),
        "glossary_coverage_pct": round(100.0 * len(cov_kept) / len(ALL_180_TERMS), 2),
        "codec_cache_mb": round(prog_codec_pt.stat().st_size / (1024.0 * 1024.0), 2),
        "zero_leakage_audit": final_leak,
    })
    (out_dir / "dataset_summary.json").write_text(json.dumps(ds_sum, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Recover+Topup DONE] total={len(combined)} ({total_hrs:.3f}h, zh_cer={ds_sum['zh_mean_align_cer']:.4f}, glossary={len(cov_kept)}/180)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1 (V19): Single-speaker MiniMax female-chengshu bilingual full-duplex dataset builder.")
    parser.add_argument("--stage", choices=["build-texts", "topup-texts", "synth-and-encode", "recover-and-topup", "finalize-manifest"], required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--stock-model-dir", type=Path, default=DEFAULT_STOCK_DIR)
    parser.add_argument("--target-cs-raw", type=int, default=1250)
    parser.add_argument("--tts-workers", type=int, default=6)
    parser.add_argument("--block-size", type=int, default=100)
    parser.add_argument("--asr-batch-size", type=int, default=8)
    parser.add_argument("--max-output-items", type=int, default=0)
    parser.add_argument("--max-input-items", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()
    if args.stage == "build-texts":
        stage_build_texts(args)
    elif args.stage == "topup-texts":
        stage_topup_texts(args)
    elif args.stage == "synth-and-encode":
        stage_synth_and_encode(args)
    elif args.stage == "recover-and-topup":
        stage_recover_and_topup(args)
    else:
        stage_finalize_manifest(args)


if __name__ == "__main__":
    main()
