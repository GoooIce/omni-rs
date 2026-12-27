#!/usr/bin/env python3
"""Champion registry, append-only RSI ledger, zero-leakage guard, and disk budget manager.

Strict invariants enforced in code:
  1. Zero-leakage (`assert_zero_leakage`): locked blind-test sets (E01-E10, H01-H03,
     TTS01-05, pure-text 7/7, forbidden OOD voices Wise_Woman/Friendly_Person, and
     banned human session tokens) can NEVER enter RSI user simulation prompts, failure
     clustering samples, targeted synthesis, training, or threshold calibration.
  2. Disk budget (`enforce_weight_budget` & `cleanup_unpromoted_weights`): at most
     1 champion merged model + 1 active candidate merged model (~4.33 GB each); read-only
     Stage-3 Round 0 baseline (`stage3_rust_metal_v14c/v14c_merged_model`) is NEVER
     deleted or overwritten.
  3. Append-only ledger (`rsi_ledger.jsonl`): records every round's clusters, synthesis
     counts, triggered phases, locked blind metrics, rotating unseen canary metrics,
     PROMOTED/ROLLED_BACK verdict, and root-cause lessons so later rounds avoid
     repeating failed configurations.
"""

from __future__ import annotations
import os

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
if str(EXP_DUPLEX_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DUPLEX_DIR))

DEFAULT_RSI_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine"
READONLY_STAGE3_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage3_rust_metal_v14c"
READONLY_V14C_MERGED = READONLY_STAGE3_DIR / "v14c_merged_model"
READONLY_V14C_GATES = READONLY_STAGE3_DIR / "p1a_gates_v2_postproj.safetensors"
READONLY_V14C_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14c_nothink_closeout" / "ckpt_v14c" / "best"
OOD_E01_E10_JSONL = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10" / "test.jsonl"
SCALED_MANIFEST = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset" / "dataset_manifest.json"
RELEASE_BINARY = REPO_ROOT / "target" / "release" / "lfm3-duplex"
MODEL_DIR = Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))

# Locked blind-test voices (NEVER allowed in RSI training or training-side simulation)
FORBIDDEN_OOD_VOICES: Set[str] = {
    "Wise_Woman",
    "Friendly_Person",
    "minimax_Wise_Woman",
    "minimax_Friendly_Person",
}

VAL_USER_VOICES: Tuple[str, ...] = (
    "male-qn-daxuesheng",
    "female-chengshu",
    "Chinese (Mandarin)_Gentleman",
    "Chinese (Mandarin)_Warm_Bestie",
)

# 20 disjoint Mandarin user voices (same verified pool as V10, 0 overlap with OOD & Val)
RSI_USER_VOICES: Tuple[str, ...] = (
    "Casual_Guy",
    "Deep_Voice_Man",
    "male-qn-qingse",
    "male-qn-jingying",
    "male-qn-badao",
    "Patient_Man",
    "Decent_Boy",
    "Chinese (Mandarin)_Reliable_Executive",
    "Chinese (Mandarin)_Sincere_Adult",
    "Chinese (Mandarin)_Southern_Young_Man",
    "Lively_Girl",
    "female-shaonv",
    "female-yujie",
    "female-tianmei",
    "Chinese (Mandarin)_Mature_Woman",
    "Chinese (Mandarin)_Sweet_Lady",
    "Chinese (Mandarin)_Crisp_Girl",
    "Chinese (Mandarin)_Warm_Girl",
    "Chinese (Mandarin)_IntellectualGirl",
    "Chinese (Mandarin)_Kind-hearted_Antie",
)

ASSISTANT_VOICE = "Calm_Woman"

# Anti-forgetting replay mix: 34% RSI targeted hard cases + 66% stratified V14c anchor replay
# Guarantees speech_asr >= 22% (>= 20% floor) and text_qa >= 15% (>= 15% floor)
RSI_PHASE_A_POOL_WEIGHTS: Dict[str, float] = {
    "rsi_sqa": 0.20,
    "rsi_tts": 0.06,
    "rsi_asr": 0.04,
    "rsi_text_qa": 0.04,
    "v14_open_sqa": 0.16,
    "base_sqa": 0.08,
    "v14_open_tts": 0.05,
    "base_tts": 0.05,
    "asr_base_minimax": 0.10,
    "asr_mm": 0.04,
    "asr_human": 0.04,
    "text_qa_open": 0.06,
    "text_qa_base": 0.05,
    "human_nothink_mixed_bridge": 0.03,
}

# Strictly banned substrings covering E01-E10 + H01-H03 + TTS01-TTS05 + Text QA 7/7
BANNED_BLIND_SUBSTRINGS: Tuple[str, ...] = (
    # E01-E10
    "成都飞深圳", "双流", "天府", "早班机",
    "拍夜景", "曝光拉低", "小太阳",
    "橘猫", "航空箱", "猫粮", "逗猫棒",
    "耶加雪菲", "手冲壶", "闷蒸",
    "牙医复诊", "口腔诊所",
    "冲锋衣", "防水压胶", "洗衣机甩干",
    "出国转机", "联程票", "行李直挂",
    # H01-H03
    "老一辈", "结婚观念", "火锅料", "小明和小红", "相向而行",
    # TTS01-TTS05
    "会议室开会", "项目进度整理好", "外面风有点大", "多穿一件外套",
    "牛肉面汤底", "图书馆借两本历史书", "鞋柜上面",
    "明天上午九点半", "顺便把雨伞带上", "这碗牛肉面", "周末打算去图书馆", "刚才放在鞋柜",
)

BANNED_SESSION_TOKENS: Set[str] = {
    "A1012_S0006_0",
    "G0019",
    "G0020",
    "1767213594_AA6Cs",
    "AA6CsJ56QR",
    "1765595784_NIiGs",
    "NIiGsmBnbz",
    "test_E01", "test_E02", "test_E03", "test_E04", "test_E05",
    "test_E06", "test_E07", "test_E08", "test_E09", "test_E10",
    "H01_MH_marriage", "H02_SC_hotpot", "H03_SC_math",
}

FIXED_TTS_OOD_TEXTS: Tuple[str, ...] = (
    "明天上午九点半在会议室开会，请大家提前把项目进度整理好。",
    "外面风有点大，出门记得多穿一件外套，顺便把雨伞带上。",
    "这碗牛肉面汤底挺鲜的，就是稍微有点咸，下次记得少放点盐。",
    "周末打算去图书馆借两本历史书，顺路把耳机拿去修一下。",
    "你把快递单号发我一下吧，我刚才放在鞋柜上面没找到。",
)

_NORM_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()\[\]【】\-—…~～]+")


class LeakageError(AssertionError):
    """Raised when any locked blind-benchmark item leaks into RSI training or simulation."""


class DiskBudgetError(RuntimeError):
    """Raised when insufficient free disk space is available for safe weight export."""


def normalize_text(text: str) -> str:
    return _NORM_RE.sub("", str(text or "").strip().lower())


def _char_bigrams(norm_text: str) -> Set[str]:
    if len(norm_text) < 2:
        return {norm_text} if norm_text else set()
    return {norm_text[i : i + 2] for i in range(len(norm_text) - 1)}


def _bigram_jaccard(a: str, b: str) -> float:
    sa, sb = _char_bigrams(a), _char_bigrams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


_CACHED_LOCKED_SIGNATURES: Optional[Dict[str, Any]] = None


def load_locked_blind_signatures(force_reload: bool = False) -> Dict[str, Any]:
    """Load exact normalized texts, banned substrings, voices, and session IDs of all locked benchmarks."""
    global _CACHED_LOCKED_SIGNATURES
    if _CACHED_LOCKED_SIGNATURES is not None and not force_reload:
        return _CACHED_LOCKED_SIGNATURES

    exact_norms: Set[str] = {normalize_text(s) for s in FIXED_TTS_OOD_TEXTS if normalize_text(s)}
    if OOD_E01_E10_JSONL.is_file():
        for line in OOD_E01_E10_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            for u in ep.get("annotations", {}).get("user_transcripts", []):
                nt = normalize_text(str(u.get("text", "")))
                if nt:
                    exact_norms.add(nt)
            # Also lock GT spoken assistant text from E01-E10
            asst_txt = "".join(
                str(ch.get("output", {}).get("spoken_text", "")) for ch in ep.get("chunks", [])
            )
            na = normalize_text(asst_txt)
            if len(na) >= 8:
                exact_norms.add(na)

    session_tokens = set(BANNED_SESSION_TOKENS)
    if SCALED_MANIFEST.is_file():
        try:
            m = json.loads(SCALED_MANIFEST.read_text(encoding="utf-8"))
            for spk in m.get("human_asr_disjoint", {}).get("speakers", []):
                parts = str(spk).split("_")
                if len(parts) >= 3:
                    session_tokens.add(f"{parts[1]}_{parts[2]}")
        except Exception:
            pass

    _CACHED_LOCKED_SIGNATURES = {
        "exact_norms": exact_norms,
        "banned_substrings": tuple(BANNED_BLIND_SUBSTRINGS),
        "forbidden_voices": set(FORBIDDEN_OOD_VOICES),
        "val_voices": set(VAL_USER_VOICES),
        "banned_sessions": session_tokens,
    }
    return _CACHED_LOCKED_SIGNATURES


def _extract_candidate_fields(item: Any) -> Tuple[List[str], List[str], List[str]]:
    """Extract `(texts, voices, ids_or_paths)` from a string or nested dict."""
    texts: List[str] = []
    voices: List[str] = []
    ids: List[str] = []

    if isinstance(item, str):
        texts.append(item)
        return texts, voices, ids
    if not isinstance(item, dict):
        return texts, voices, ids

    for k in (
        "text", "user_text", "assistant_text", "prompt", "query", "reply", "target_text",
        "utterance", "turn1_text", "turn2_text", "barge_in_text", "side_talk_text",
        "hesitation_prefix", "narrative_text", "topic",
        "part1", "part2", "side_talk", "question", "final_question", "murmur_text", "fallback_barge_in",
    ):
        v = item.get(k)
        if isinstance(v, str) and v.strip():
            texts.append(v)
        elif isinstance(v, list):
            for elem in v:
                if isinstance(elem, str) and elem.strip():
                    texts.append(elem)

    # Check nested user_transcripts or turns
    for sub_k in ("user_transcripts", "turns", "segments", "clauses"):
        sub = item.get(sub_k)
        if isinstance(sub, list):
            for elem in sub:
                t2, v2, i2 = _extract_candidate_fields(elem)
                texts.extend(t2)
                voices.extend(v2)
                ids.extend(i2)
    ann = item.get("annotations")
    if isinstance(ann, dict):
        t2, v2, i2 = _extract_candidate_fields(ann)
        texts.extend(t2)
        voices.extend(v2)
        ids.extend(i2)

    for vk in ("voice", "user_voice", "speaker_voice"):
        v = item.get(vk)
        if isinstance(v, str) and v.strip():
            voices.append(v.strip())

    for ik in ("id", "clip_id", "episode_id", "sample_id", "session_id", "speaker_id", "source_path", "audio_in_wav"):
        v = item.get(ik)
        if isinstance(v, str) and v.strip():
            ids.append(v.strip())

    return texts, voices, ids


def assert_zero_leakage(
    items: Sequence[Any],
    *,
    context: str = "rsi",
    allow_val_voices: bool = False,
    extra_forbidden_norms: Optional[Set[str]] = None,
    jaccard_threshold: float = 0.72,
) -> Dict[str, Any]:
    """Hard assertion guaranteeing zero contact with E01-E10, H01-H03, TTS01-05, Text 7/7, and OOD voices.

    Raises `LeakageError` immediately on any violation.
    """
    sigs = load_locked_blind_signatures()
    exact_norms: Set[str] = set(sigs["exact_norms"])
    if extra_forbidden_norms:
        exact_norms |= {normalize_text(x) for x in extra_forbidden_norms if normalize_text(x)}

    banned_subs = sigs["banned_substrings"]
    forbidden_voices = set(sigs["forbidden_voices"])
    if not allow_val_voices:
        forbidden_voices |= set(sigs["val_voices"])
        forbidden_voices |= {f"minimax_{v}" for v in sigs["val_voices"]}
    banned_sessions = sigs["banned_sessions"]

    checked_texts = 0
    checked_voices = 0
    checked_ids = 0

    for idx, item in enumerate(items):
        texts, voices, ids = _extract_candidate_fields(item)
        for v in voices:
            checked_voices += 1
            if v in forbidden_voices or any(fv in v for fv in FORBIDDEN_OOD_VOICES):
                raise LeakageError(
                    f"[{context}] Forbidden voice leakage at item#{idx}: voice={v!r}"
                )
        for sid in ids:
            checked_ids += 1
            if "minimax_batch1_eval_e01_e10" in sid:
                raise LeakageError(
                    f"[{context}] Forbidden OOD path leakage at item#{idx}: id/path={sid!r}"
                )
            for tok in banned_sessions:
                if tok in sid:
                    raise LeakageError(
                        f"[{context}] Forbidden blind session/ID leakage at item#{idx}: {tok!r} in {sid!r}"
                    )
        for txt in texts:
            checked_texts += 1
            for sub in banned_subs:
                if sub in txt:
                    raise LeakageError(
                        f"[{context}] Banned blind-benchmark substring {sub!r} at item#{idx}: {txt[:80]!r}"
                    )
            nt = normalize_text(txt)
            if not nt:
                continue
            if nt in exact_norms:
                raise LeakageError(
                    f"[{context}] Exact locked blind text match at item#{idx}: {txt[:80]!r}"
                )
            if len(nt) >= 10:
                for ref in exact_norms:
                    if len(ref) < 10:
                        continue
                    if (len(nt) >= 14 and nt in ref) or (len(ref) >= 14 and ref in nt):
                        raise LeakageError(
                            f"[{context}] Substring overlap with locked blind text at item#{idx}: {txt[:80]!r}"
                        )
                    if _bigram_jaccard(nt, ref) >= jaccard_threshold:
                        raise LeakageError(
                            f"[{context}] High-similarity ({jaccard_threshold}+) blind text overlap at item#{idx}: {txt[:80]!r}"
                        )

    return {
        "passed": True,
        "context": context,
        "items_checked": len(items),
        "texts_checked": checked_texts,
        "voices_checked": checked_voices,
        "ids_checked": checked_ids,
    }


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_free_disk_gb(path: Path = DEFAULT_RSI_ROOT) -> float:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    usage = shutil.disk_usage(p)
    return usage.free / (1024.0 ** 3)


def check_disk_space(min_free_gb: float = 15.0, path: Path = DEFAULT_RSI_ROOT) -> float:
    free_gb = get_free_disk_gb(path)
    if free_gb < min_free_gb:
        raise DiskBudgetError(
            f"Insufficient free disk space at {path}: {free_gb:.2f} GiB < required {min_free_gb:.2f} GiB"
        )
    return round(free_gb, 2)


def is_readonly_baseline_path(path: Path) -> bool:
    """Protect Stage-3 Round 0 baseline and all Stage-1b/Stage-2 read-only directories."""
    resolved = path.resolve()
    protected_roots = [
        READONLY_STAGE3_DIR.resolve(),
        (REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14c_nothink_closeout").resolve(),
        (REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2_p1a_duplex_v14c").resolve(),
        (REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2b_p1a_gate_polish").resolve(),
        MODEL_DIR.resolve(),
    ]
    for root in protected_roots:
        if resolved == root or root in resolved.parents:
            return True
    return False


def cleanup_merged_model_weights(model_dir: Path) -> Dict[str, Any]:
    """Delete an RSI-owned candidate/superseded `model.safetensors` (~4.33 GB). Never touches read-only baselines."""
    model_dir = Path(model_dir)
    if is_readonly_baseline_path(model_dir):
        return {"deleted": False, "reason": "protected_readonly_baseline", "path": str(model_dir)}

    weights = model_dir / "model.safetensors"
    if not weights.is_file():
        return {"deleted": False, "reason": "not_found", "path": str(weights)}

    size_bytes = weights.stat().st_size
    weights.unlink()
    return {
        "deleted": True,
        "path": str(weights),
        "freed_gb": round(size_bytes / (1024.0 ** 3), 3),
    }


def enforce_weight_budget(
    rsi_root: Path = DEFAULT_RSI_ROOT,
    *,
    keep_model_dirs: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Ensure at most champion + active candidate merged weights exist inside `rsi_root`."""
    keep_resolved = {Path(p).resolve() for p in keep_model_dirs if p}
    champ_path = rsi_root / "champion.json"
    if champ_path.is_file():
        try:
            champ = json.loads(champ_path.read_text(encoding="utf-8"))
            if champ.get("merged_model_dir"):
                keep_resolved.add(Path(champ["merged_model_dir"]).resolve())
        except Exception:
            pass

    deleted: List[Dict[str, Any]] = []
    kept: List[str] = []
    if rsi_root.exists():
        for wfile in sorted(rsi_root.rglob("model.safetensors")):
            parent_res = wfile.parent.resolve()
            if parent_res in keep_resolved or is_readonly_baseline_path(parent_res):
                kept.append(str(wfile))
                continue
            info = cleanup_merged_model_weights(parent_res)
            if info.get("deleted"):
                deleted.append(info)

    return {
        "kept_merged_weights": kept,
        "deleted_merged_weights": deleted,
        "total_freed_gb": round(sum(d.get("freed_gb", 0.0) for d in deleted), 3),
        "free_gb_after": round(get_free_disk_gb(rsi_root), 2),
    }


def champion_json_path(rsi_root: Path = DEFAULT_RSI_ROOT) -> Path:
    return rsi_root / "champion.json"


def ledger_jsonl_path(rsi_root: Path = DEFAULT_RSI_ROOT) -> Path:
    return rsi_root / "rsi_ledger.jsonl"


def load_champion(rsi_root: Path = DEFAULT_RSI_ROOT) -> Optional[Dict[str, Any]]:
    p = champion_json_path(rsi_root)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_champion(champion: Dict[str, Any], rsi_root: Path = DEFAULT_RSI_ROOT) -> Path:
    rsi_root.mkdir(parents=True, exist_ok=True)
    p = champion_json_path(rsi_root)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(champion, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def append_ledger_entry(entry: Dict[str, Any], rsi_root: Path = DEFAULT_RSI_ROOT) -> Path:
    rsi_root.mkdir(parents=True, exist_ok=True)
    p = ledger_jsonl_path(rsi_root)
    record = dict(entry)
    record.setdefault("timestamp_utc", now_iso())
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return p


def read_ledger(rsi_root: Path = DEFAULT_RSI_ROOT) -> List[Dict[str, Any]]:
    p = ledger_jsonl_path(rsi_root)
    if not p.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


DEFAULT_BACKBONE_SQA_KL_ALPHA = 0.72
DEFAULT_BACKBONE_RSI_KL_ALPHA = 0.55
DEFAULT_BACKBONE_LR_SCALE = 0.52
DEFAULT_BACKBONE_PHASE_B_STEPS = 300
DEFAULT_BACKBONE_PHASE_B_TTS_RATIO = 0.35
DEFAULT_BACKBONE_PHASE_B_EOS_WEIGHT = 0.65
DEFAULT_BACKBONE_LONG_CONTEXT_RATIO = 0.35
DEFAULT_LONG_CONTEXT_MIN_DURATION_S = 6.0
DEFAULT_LONG_CONTEXT_MAX_DURATION_S = 13.0
DEFAULT_PHASE_B_SHORT_SQA_ANCHOR_MIN = 0.40
DEFAULT_PHASE_B_NEW_HARD_MAX = 0.25
DEFAULT_PHASE_C_BACKBONE_ANCHOR_KD = 0.25
DEFAULT_TEXT_REPETITION_PENALTY = 1.1
DEFAULT_SPEAK_MODE = "interleaved"
DEFAULT_FIRST_CLAUSE_MAX_CHARS = 16
DEFAULT_CLAUSE_MAX_CHARS = 24
DEFAULT_AUDIO_TEMPERATURE = 0.4
DEFAULT_AUDIO_REPETITION_PENALTY = 1.2
DEFAULT_AUDIO_REPETITION_WINDOW = 64
BARGE_IN_SCORER_VERSION = "v2_early_eos_fair"
LOCKED_BLIND_EVAL_SEED = 20261225


def resolve_champion_inference_defaults(champ: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Read inference defaults from `champion.json` with backward-compatible fallbacks.

    Legacy champions (e.g., Round 0 / Round 11) omit `speak_mode` and default to
    `"interleaved"`. M3 champions declare `speak_mode: "clause-audio"` and clause /
    repetition parameters either at top level or under `inference_defaults`.
    """
    src = champ if isinstance(champ, dict) else {}
    nested = src.get("inference_defaults")
    inf = nested if isinstance(nested, dict) else {}

    def _pick(key: str, default: Any) -> Any:
        if key in inf and inf[key] is not None:
            return inf[key]
        if key in src and src[key] is not None:
            return src[key]
        return default

    speak_mode = str(_pick("speak_mode", DEFAULT_SPEAK_MODE)).strip() or DEFAULT_SPEAK_MODE
    if speak_mode not in ("interleaved", "clause-audio"):
        raise ValueError(f"Unsupported champion speak_mode: {speak_mode!r}")

    return {
        "speak_mode": speak_mode,
        "first_clause_max_chars": int(_pick("first_clause_max_chars", DEFAULT_FIRST_CLAUSE_MAX_CHARS)),
        "clause_max_chars": int(_pick("clause_max_chars", DEFAULT_CLAUSE_MAX_CHARS)),
        "audio_temperature": float(_pick("audio_temperature", DEFAULT_AUDIO_TEMPERATURE)),
        "audio_rep_penalty": float(_pick("audio_rep_penalty", DEFAULT_AUDIO_REPETITION_PENALTY)),
        "audio_rep_window": int(_pick("audio_rep_window", DEFAULT_AUDIO_REPETITION_WINDOW)),
        "text_rep_penalty": float(_pick("text_rep_penalty", DEFAULT_TEXT_REPETITION_PENALTY)),
    }


def build_phase_b_pool_weights(
    phase_b_tts_ratio: float = DEFAULT_BACKBONE_PHASE_B_TTS_RATIO,
    *,
    available_pools: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Compute normalized Phase B Frozen-LM DepthDecoder annealing pool weights.

    At default `phase_b_tts_ratio = 0.35`:
      - Anchor TTS (`v14_open_tts` + `base_tts`): `0.350` (`0.182 + 0.168`)
      - Short single-turn SQA anchor (`v14_open_sqa` + `base_sqa`): `0.420` (`0.270 + 0.150`, >= 0.40 floor)
      - New RSI hard cases (`rsi_sqa` + `rsi_tts`): `0.230` (`0.170 + 0.060`, <= 0.25 cap)
    This protects short single-turn open-domain speech clarity (`all10_align_cer`) from
    long-context length-distribution drift while keeping `tts5_align_cer` low.
    """
    ratio = float(phase_b_tts_ratio)
    if not (0.0 <= ratio <= 0.85):
        raise ValueError(f"phase_b_tts_ratio must be within [0.0, 0.85], got {ratio}")

    rem = 1.0 - ratio
    new_hard_budget = min(DEFAULT_PHASE_B_NEW_HARD_MAX, rem * (23.0 / 65.0))
    short_sqa_budget = max(0.0, rem - new_hard_budget)
    raw_weights: Dict[str, float] = {
        "rsi_sqa": new_hard_budget * (17.0 / 23.0),
        "rsi_tts": new_hard_budget * (6.0 / 23.0),
        "v14_open_sqa": short_sqa_budget * (27.0 / 42.0),
        "base_sqa": short_sqa_budget * (15.0 / 42.0),
        "v14_open_tts": ratio * (13.0 / 25.0),
        "base_tts": ratio * (12.0 / 25.0),
    }
    if available_pools is not None:
        raw_weights = {k: v for k, v in raw_weights.items() if k in available_pools}
        if not raw_weights:
            raise ValueError("No valid Phase B pools available.")
    total = sum(raw_weights.values())
    return {k: round(v / total, 6) for k, v in raw_weights.items()}


def resolve_round_mode(
    cli_mode: str,
    round_offset: int,
    *,
    alternating_start: str = "gates-only",
) -> str:
    """Resolve the concrete per-round execution mode (`gates-only`, `backbone-only`, or `full`).

    In `alternating` mode, odd sub-rounds (`offset % 2 == 0`) default to `gates-only` so
    deterministic gate improvements promote independently without backbone variance, while
    even sub-rounds (`offset % 2 == 1`) run tightened `backbone-only` (Phase A + B + synced C)
    directly on top of the latest promoted champion.
    """
    if cli_mode != "alternating":
        return cli_mode
    first = "gates-only" if alternating_start != "backbone-only" else "backbone-only"
    second = "backbone-only" if first == "gates-only" else "gates-only"
    return first if (round_offset % 2 == 0) else second


def resolve_backbone_hparams(
    effective_mode: str,
    *,
    pitfall_lr_scale: float,
    lr_scale_override: Optional[float] = None,
    phase_b_steps_arg: Optional[int] = None,
    phase_b_tts_ratio_override: Optional[float] = None,
    phase_b_eos_weight_override: Optional[float] = None,
    long_context_ratio_override: Optional[float] = None,
    sqa_kl_alpha_override: Optional[float] = None,
    rsi_sqa_kl_alpha_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute conservative, stabilized backbone hyperparameters for `backbone-only` vs `full` rounds."""
    is_decoupled_backbone = effective_mode == "backbone-only"
    if lr_scale_override is not None:
        lr_scale = float(lr_scale_override)
    elif is_decoupled_backbone:
        lr_scale = min(float(pitfall_lr_scale), DEFAULT_BACKBONE_LR_SCALE)
    else:
        lr_scale = float(pitfall_lr_scale)

    if phase_b_steps_arg is not None:
        phase_b_steps = int(phase_b_steps_arg)
    else:
        phase_b_steps = DEFAULT_BACKBONE_PHASE_B_STEPS if is_decoupled_backbone else 220

    phase_b_tts_ratio = (
        float(phase_b_tts_ratio_override)
        if phase_b_tts_ratio_override is not None
        else DEFAULT_BACKBONE_PHASE_B_TTS_RATIO
    )
    if not (0.0 <= phase_b_tts_ratio <= 0.85):
        raise ValueError(f"phase_b_tts_ratio must be within [0.0, 0.85], got {phase_b_tts_ratio}")

    phase_b_eos_weight = (
        float(phase_b_eos_weight_override)
        if phase_b_eos_weight_override is not None
        else DEFAULT_BACKBONE_PHASE_B_EOS_WEIGHT
    )
    if not (0.10 <= phase_b_eos_weight <= 2.0):
        raise ValueError(f"phase_b_eos_weight must be within [0.10, 2.0], got {phase_b_eos_weight}")

    long_context_ratio = (
        float(long_context_ratio_override)
        if long_context_ratio_override is not None
        else DEFAULT_BACKBONE_LONG_CONTEXT_RATIO
    )
    if not (0.0 <= long_context_ratio <= 0.85):
        raise ValueError(f"long_context_ratio must be within [0.0, 0.85], got {long_context_ratio}")

    sqa_kl_alpha = (
        float(sqa_kl_alpha_override)
        if sqa_kl_alpha_override is not None
        else (DEFAULT_BACKBONE_SQA_KL_ALPHA if is_decoupled_backbone else 0.65)
    )
    rsi_sqa_kl_alpha = (
        float(rsi_sqa_kl_alpha_override)
        if rsi_sqa_kl_alpha_override is not None
        else (DEFAULT_BACKBONE_RSI_KL_ALPHA if is_decoupled_backbone else 0.45)
    )
    return {
        "lr_scale": round(lr_scale, 4),
        "phase_b_steps": int(phase_b_steps),
        "phase_b_tts_ratio": round(phase_b_tts_ratio, 4),
        "phase_b_eos_weight": round(phase_b_eos_weight, 4),
        "long_context_ratio": round(long_context_ratio, 4),
        "sqa_kl_alpha": round(sqa_kl_alpha, 4),
        "rsi_sqa_kl_alpha": round(rsi_sqa_kl_alpha, 4),
    }


def resolve_phase_c_policy(
    *,
    backbone_changed: bool,
    has_warm_start_gates: bool,
    freeze_barge_gate_override: Optional[bool] = None,
    listen_anchor_kd_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Determine Phase C gate sync policy.

    In `backbone-only` (`backbone_changed=True`), `AudioEncoder` and `AudioProjector` stay
    100% frozen so post-projector `[L, 2048]` barge-in features are mathematically identical
    to the champion. Freezing and reusing the champion `BargeInGateV2` weights + thresholds
    eliminates retrain drift (`1.00 ch / 160 ms`), while `DuplexListenGateV2` warm-starts
    from the champion with `anchor_kd = 0.25` (including gentle backchannel anchoring) to
    adapt cleanly to updated LM `h_t` without losing Round 4a's low `early_onset` margin.
    """
    if has_warm_start_gates:
        if freeze_barge_gate_override is not None:
            freeze_barge = bool(freeze_barge_gate_override)
        else:
            freeze_barge = bool(backbone_changed)

        if listen_anchor_kd_override is not None:
            anchor_kd = float(listen_anchor_kd_override)
        else:
            anchor_kd = DEFAULT_PHASE_C_BACKBONE_ANCHOR_KD if backbone_changed else 0.35

        if anchor_kd < 0.0:
            raise ValueError(f"listen_anchor_kd must be >= 0.0, got {anchor_kd}")

        return {
            "freeze_barge_gate": freeze_barge,
            "listen_anchor_kd": round(anchor_kd, 4),
            "listen_anchor_kd_include_bc": bool(backbone_changed and anchor_kd > 0.0),
            "listen_lr": 6.0e-4 if backbone_changed else 2.5e-4,
            "listen_max_epochs": 20 if backbone_changed else 14,
            "rsi_ratio": 0.30 if backbone_changed else 0.22,
        }

    return {
        "freeze_barge_gate": False,
        "listen_anchor_kd": 0.0,
        "listen_anchor_kd_include_bc": False,
        "listen_lr": 1.0e-3,
        "listen_max_epochs": 24,
        "rsi_ratio": 0.30,
    }


def summarize_past_pitfalls(rsi_root: Path = DEFAULT_RSI_ROOT) -> Dict[str, Any]:
    """Read ledger history so subsequent rounds adapt hyperparameters after rollbacks."""
    rows = read_ledger(rsi_root)
    rollbacks = [r for r in rows if r.get("decision") == "ROLLED_BACK"]
    backbone_rollbacks = [r for r in rollbacks if r.get("mode", "full") != "gates-only"]
    # Only decay LR further when a backbone rollback actually violated hard guardrails or zero-regression
    # (not when a candidate passed all locked blind checks and only rolled back on small-sample canary variance).
    instability_rollbacks = [
        r
        for r in backbone_rollbacks
        if (
            not isinstance(r.get("verdict_details"), dict)
            or not r["verdict_details"].get("hard_guardrails_passed", True)
            or not r["verdict_details"].get("zero_regression_passed", True)
        )
    ]
    promotions = [r for r in rows if r.get("decision") == "PROMOTED"]
    recent_reasons: List[str] = []
    for rb in rollbacks[-3:]:
        recent_reasons.extend(rb.get("decision_reasons", []))
    return {
        "total_rounds_recorded": len(rows),
        "promotions": len(promotions),
        "rollbacks": len(rollbacks),
        "backbone_rollbacks": len(backbone_rollbacks),
        "backbone_instability_rollbacks": len(instability_rollbacks),
        "recent_rollback_reasons": recent_reasons,
        "recommended_lr_scale": round(0.7 ** min(3, len(instability_rollbacks)), 4) if instability_rollbacks else 1.0,
    }


def init_round0_champion(
    baseline_metrics: Dict[str, Any],
    *,
    rsi_root: Path = DEFAULT_RSI_ROOT,
    merged_model_dir: Path = READONLY_V14C_MERGED,
    gates_path: Path = READONLY_V14C_GATES,
    ckpt_dir: Path = READONLY_V14C_CKPT,
    canary_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Register Round 0 (V14c + P1aGatesV2 postproj) into `champion.json` and `rsi_ledger.jsonl`."""
    champ = {
        "schema_version": "lfm3-duplex-rsi-champion-v1",
        "round_id": 0,
        "label": "Round0_V14c_P1aV2_PostProj",
        "updated_utc": now_iso(),
        "merged_model_dir": str(merged_model_dir.resolve()),
        "gates_path": str(gates_path.resolve()),
        "ckpt_dir": str(ckpt_dir.resolve()),
        "readonly_anchor": True,
        "locked_blind_metrics": baseline_metrics,
        "last_canary_metrics": canary_metrics or {},
    }
    save_champion(champ, rsi_root)
    append_ledger_entry(
        {
            "round_id": 0,
            "label": champ["label"],
            "decision": "BASELINE_INIT",
            "decision_reasons": ["Initial Stage-3 Rust/Metal V14c + P1aGatesV2 champion registered."],
            "merged_model_dir": champ["merged_model_dir"],
            "gates_path": champ["gates_path"],
            "ckpt_dir": champ["ckpt_dir"],
            "failure_clusters": [],
            "synthesis_counts": {},
            "phases_triggered": [],
            "locked_blind_metrics": baseline_metrics,
            "canary_metrics": canary_metrics or {},
            "free_disk_gb": round(get_free_disk_gb(rsi_root), 2),
        },
        rsi_root,
    )
    return champ
