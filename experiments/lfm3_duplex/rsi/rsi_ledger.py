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
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
RSI_DIR = Path(__file__).resolve().parent
for _p in (str(EXP_DUPLEX_DIR), str(RSI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .p1a_run_spec import (
        DEFAULT_AUDIO_REPETITION_PENALTY,
        DEFAULT_AUDIO_REPETITION_WINDOW,
        DEFAULT_AUDIO_TEMPERATURE,
        DEFAULT_BACKEND,
        DEFAULT_CLAUSE_MAX_CHARS,
        DEFAULT_FIRST_CLAUSE_MAX_CHARS,
        DEFAULT_LIVE_MIC_CONDITIONER,
        DEFAULT_LOOP_DEPTH,
        DEFAULT_PRECISION,
        DEFAULT_SPEAK_MODE,
        DEFAULT_TEXT_REPETITION_PENALTY,
        P1aRunSpec,
        resolve_run_spec,
    )
except ImportError:
    from p1a_run_spec import (
        DEFAULT_AUDIO_REPETITION_PENALTY,
        DEFAULT_AUDIO_REPETITION_WINDOW,
        DEFAULT_AUDIO_TEMPERATURE,
        DEFAULT_BACKEND,
        DEFAULT_CLAUSE_MAX_CHARS,
        DEFAULT_FIRST_CLAUSE_MAX_CHARS,
        DEFAULT_LIVE_MIC_CONDITIONER,
        DEFAULT_LOOP_DEPTH,
        DEFAULT_PRECISION,
        DEFAULT_SPEAK_MODE,
        DEFAULT_TEXT_REPETITION_PENALTY,
        P1aRunSpec,
        resolve_run_spec,
    )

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

# Single authoritative banned blind-benchmark topic list used to dynamically render LLM prompts
# across `targeted_synthesizer.py` and `user_simulator.py` (zero hand-copied duplicates).
BANNED_BLIND_TOPICS: Tuple[str, ...] = (
    "成都飞深圳", "双流", "天府", "早班机",
    "拍夜景", "橘猫", "猫粮", "手冲咖啡", "耶加雪菲",
    "牙医", "冲锋衣", "出国转机", "联程票",
    "结婚观念", "火锅料", "小明和小红",
    "会议室", "牛肉面", "图书馆", "鞋柜",
)


def render_banned_blind_topics_prompt(
    *,
    prefix: str = "绝对禁止涉及：",
    separator: str = "/",
    suffix: str = "。",
) -> str:
    """Dynamically render the authoritative blind-benchmark banned topic clause for LLM prompts."""
    return f"{prefix}{separator.join(BANNED_BLIND_TOPICS)}{suffix}"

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
    """Ensure at most champion + active/pending candidate merged weights exist inside `rsi_root`."""
    keep_resolved = {Path(p).resolve() for p in keep_model_dirs if p}
    champ_path = rsi_root / "champion.json"
    if champ_path.is_file():
        try:
            champ = json.loads(champ_path.read_text(encoding="utf-8"))
            if champ.get("merged_model_dir"):
                keep_resolved.add(Path(champ["merged_model_dir"]).resolve())
        except Exception:
            pass

    # Protect any still-pending human signoff candidate weights from accidental sweep
    pend_dir = pending_signoffs_dir(rsi_root)
    if pend_dir.is_dir():
        for pfile in sorted(pend_dir.glob("*.json")):
            try:
                pkg = json.loads(pfile.read_text(encoding="utf-8"))
                if pkg.get("status") == "PENDING_HUMAN_SIGNOFF":
                    cand_m = (pkg.get("candidate") or {}).get("merged_model_dir")
                    if cand_m:
                        keep_resolved.add(Path(cand_m).resolve())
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


def load_historical_baselines(rsi_root: Path = DEFAULT_RSI_ROOT) -> List[Dict[str, Any]]:
    """Load all registered Round-0 and promoted/human-approved historical anchors from ledger.

    Returns a deterministic list of anchor dicts containing `label` and `locked_blind_metrics`
    directly consumable by `pareto_decision.check_historical_regression(...)`.
    """
    rows = read_ledger(rsi_root)
    anchors: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[Any, str]] = set()

    def _valid_blind(obj: Any) -> bool:
        return (
            isinstance(obj, Mapping)
            and isinstance(obj.get("e01_e10"), Mapping)
            and isinstance(obj.get("aux"), Mapping)
        )

    for row in rows:
        dec = str(row.get("decision") or "").strip().upper()
        if dec == "BASELINE_INIT":
            blind = row.get("locked_blind_metrics")
        elif dec in ("PROMOTED", "HUMAN_APPROVED"):
            blind = row.get("locked_blind_metrics_candidate")
            if not _valid_blind(blind):
                blind = row.get("locked_blind_metrics")
        else:
            continue
        if not _valid_blind(blind):
            continue
        rid = row.get("round_id")
        label = str(row.get("label") or f"round_{rid}")
        key = (rid, label)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        anchors.append({
            "round_id": rid,
            "label": label,
            "decision": dec,
            "locked_blind_metrics": dict(blind),
        })

    # Fallback: ensure active readonly anchor champion is always represented even if ledger was absent
    champ = load_champion(rsi_root)
    if champ is not None and _valid_blind(champ.get("locked_blind_metrics")):
        c_key = (champ.get("round_id"), str(champ.get("label") or f"round_{champ.get('round_id')}"))
        if not anchors or (bool(champ.get("readonly_anchor")) and c_key not in seen_keys):
            anchors.insert(0, {
                "round_id": champ.get("round_id"),
                "label": str(champ.get("label") or f"round_{champ.get('round_id')}"),
                "decision": "CHAMPION_ANCHOR",
                "locked_blind_metrics": dict(champ["locked_blind_metrics"]),
            })

    return anchors


def pending_signoffs_dir(rsi_root: Path = DEFAULT_RSI_ROOT) -> Path:
    return Path(rsi_root) / "pending_signoffs"


def pending_signoff_path(rsi_root: Path, round_id: int) -> Path:
    return pending_signoffs_dir(rsi_root) / f"round_{int(round_id):02d}_pending_signoff.json"


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def build_blind_audition_checklist(
    cand_e01_wav_dir: Optional[Path] = None,
    champ_e01_wav_dir: Optional[Path] = None,
    *,
    cand_canary_rep: Optional[Mapping[str, Any]] = None,
    champ_canary_rep: Optional[Mapping[str, Any]] = None,
    rendered_previews: Sequence[Mapping[str, Any]] = (),
    round_id: int = 0,
    seed: int = 20261225,
    min_items: int = 8,
    max_items: int = 10,
) -> Dict[str, Any]:
    """Build a deterministic 8-10 item double-blind A/B human audition checklist.

    Anonymously maps candidate/champion WAVs (and optional mobile `.m4a` previews) onto
    `slot_a` / `slot_b` per item so human signoff remains blind to arm identity while
    keeping a separate `blind_answer_key` for post-listening unblinding.
    """
    paired_candidates: List[Dict[str, Any]] = []

    # 1. Locked blind E01-E10 paired WAVs
    if cand_e01_wav_dir is not None and champ_e01_wav_dir is not None:
        c_dir = Path(cand_e01_wav_dir)
        ch_dir = Path(champ_e01_wav_dir)
        if c_dir.is_dir() and ch_dir.is_dir():
            ch_map = {p.stem: p for p in sorted(ch_dir.glob("*.wav")) if p.is_file()}
            for cw in sorted(c_dir.glob("*.wav")):
                if cw.is_file() and cw.stem in ch_map:
                    paired_candidates.append({
                        "episode_id": cw.stem,
                        "suite": "locked_blind_e01_e10",
                        "candidate_wav": str(cw.resolve()),
                        "champion_wav": str(ch_map[cw.stem].resolve()),
                        "topic": "",
                    })

    # 2. Rotating unseen canary paired episodes
    if isinstance(cand_canary_rep, Mapping) and isinstance(champ_canary_rep, Mapping):
        ch_eps = {
            str(r.get("episode_id")): r
            for r in (champ_canary_rep.get("per_episode") or [])
            if isinstance(r, Mapping) and r.get("episode_id") and r.get("decoded_audio_wav")
        }
        seen_ids = {x["episode_id"] for x in paired_candidates}
        for r in (cand_canary_rep.get("per_episode") or []):
            if not isinstance(r, Mapping):
                continue
            eid = str(r.get("episode_id") or "")
            if not eid or eid in seen_ids or eid not in ch_eps:
                continue
            c_wav = r.get("decoded_audio_wav")
            ch_wav = ch_eps[eid].get("decoded_audio_wav")
            if not c_wav or not ch_wav:
                continue
            paired_candidates.append({
                "episode_id": eid,
                "suite": f"rotating_canary:{r.get('rsi_family', 'unknown')}",
                "candidate_wav": str(Path(str(c_wav)).resolve()),
                "champion_wav": str(Path(str(ch_wav)).resolve()),
                "topic": str(r.get("topic") or ""),
            })
            seen_ids.add(eid)

    # Map rendered `.m4a` previews by episode_id if available
    previews_by_ep: Dict[str, List[str]] = {}
    for pv in rendered_previews:
        if not isinstance(pv, Mapping):
            continue
        eid = str(pv.get("episode_id") or "")
        pv_path = str(pv.get("path") or "")
        if eid and pv_path:
            previews_by_ep.setdefault(eid, []).append(pv_path)

    selected = paired_candidates[:max_items]
    blind_items: List[Dict[str, Any]] = []
    answer_key: Dict[str, Dict[str, str]] = {}

    for idx, row in enumerate(selected, start=1):
        bid = f"AB_{idx:02d}"
        digest = hashlib.sha256(f"{seed}::r{round_id}::{row['episode_id']}".encode("utf-8")).digest()
        cand_is_a = (digest[0] & 1) == 0
        slot_a = row["candidate_wav"] if cand_is_a else row["champion_wav"]
        slot_b = row["champion_wav"] if cand_is_a else row["candidate_wav"]
        blind_items.append({
            "blind_item_id": bid,
            "episode_id": row["episode_id"],
            "suite": row["suite"],
            "topic": row["topic"],
            "slot_a_audio": slot_a,
            "slot_b_audio": slot_b,
            "rendered_preview_m4a": previews_by_ep.get(row["episode_id"], []),
            "rating_prompt": "Blind A/B: compare prosody naturalness, clause continuity, pacing, and clarity (choose A / B / Tie).",
        })
        answer_key[bid] = {
            "slot_a": "candidate" if cand_is_a else "champion",
            "slot_b": "champion" if cand_is_a else "candidate",
        }

    return {
        "protocol": "double_blind_ab_8_to_10_items",
        "target_item_range": [int(min_items), int(max_items)],
        "available_item_count": len(blind_items),
        "meets_min_recommended_count": len(blind_items) >= int(min_items),
        "instructions": (
            "Listen blind to slot_a_audio vs slot_b_audio across all items (~2 min) "
            "before inspecting blind_answer_key. Approve only if candidate has zero "
            "perceptible prosody/timbre/continuity regressions."
        ),
        "items": blind_items,
        "blind_answer_key": answer_key,
        "rendered_previews": [
            str(p.get("path")) for p in rendered_previews if isinstance(p, Mapping) and p.get("path")
        ],
    }


def save_pending_signoff(
    package: Mapping[str, Any],
    rsi_root: Path = DEFAULT_RSI_ROOT,
    *,
    round_id: Optional[int] = None,
    round_dir: Optional[Path] = None,
) -> Path:
    """Atomically persist a `PENDING_HUMAN_SIGNOFF` package without touching `champion.json`."""
    rid = int(round_id if round_id is not None else package["round_id"])
    payload = dict(package)
    payload.setdefault("schema_version", "lfm3-duplex-rsi-pending-signoff-v1")
    payload.setdefault("status", "PENDING_HUMAN_SIGNOFF")
    payload.setdefault("created_utc", now_iso())
    pkg_path = pending_signoff_path(rsi_root, rid)
    _write_json_atomic(pkg_path, payload)
    if round_dir is not None:
        _write_json_atomic(Path(round_dir) / "pending_human_signoff.json", payload)
    return pkg_path


def resolve_pending_signoff_path(
    rsi_root: Path,
    round_or_path: Union[int, str, Path],
) -> Path:
    """Resolve a pending signoff JSON path from a round ID (`1`, `round_01`) or explicit path."""
    raw = str(round_or_path).strip()
    if not raw:
        raise ValueError("round_or_path must be non-empty")

    direct = Path(raw)
    if direct.is_file():
        return direct
    if direct.is_dir():
        cand = direct / "pending_human_signoff.json"
        if cand.is_file():
            return cand

    m = re.fullmatch(r"(?:round_)?(\d+)", raw)
    if m:
        rid = int(m.group(1))
        p_main = pending_signoff_path(rsi_root, rid)
        if p_main.is_file():
            return p_main
        p_round = Path(rsi_root) / "rounds" / f"round_{rid:02d}" / "pending_human_signoff.json"
        if p_round.is_file():
            return p_round
        raise FileNotFoundError(
            f"Pending human signoff package for round {rid} not found at {p_main} or {p_round}"
        )

    raise FileNotFoundError(f"Pending human signoff package not found: {round_or_path!r}")


def list_pending_signoffs(rsi_root: Path = DEFAULT_RSI_ROOT) -> List[Dict[str, Any]]:
    """List all pending human signoff packages currently awaiting review."""
    pdir = pending_signoffs_dir(rsi_root)
    if not pdir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for pfile in sorted(pdir.glob("*.json")):
        try:
            pkg = json.loads(pfile.read_text(encoding="utf-8"))
        except Exception:
            continue
        if pkg.get("status") == "PENDING_HUMAN_SIGNOFF":
            out.append({
                "round_id": pkg.get("round_id"),
                "label": pkg.get("label"),
                "mode": pkg.get("mode"),
                "created_utc": pkg.get("created_utc"),
                "package_path": str(pfile.resolve()),
                "blind_item_count": (pkg.get("blind_audition_checklist") or {}).get("available_item_count", 0),
            })
    return out


def _sync_round_copy_if_present(pkg: Mapping[str, Any], rsi_root: Path) -> None:
    rid = pkg.get("round_id")
    if rid is None:
        return
    rcopy = Path(rsi_root) / "rounds" / f"round_{int(rid):02d}" / "pending_human_signoff.json"
    if rcopy.is_file():
        _write_json_atomic(rcopy, pkg)


def approve_pending_signoff(
    rsi_root: Path,
    round_or_path: Union[int, str, Path],
    *,
    reviewer: str = "human",
    note: str = "",
) -> Dict[str, Any]:
    """Explicit human signoff approval: atomically promote pending candidate to `champion.json`
    and clean up superseded RSI weights under disk budget (never deleting read-only baselines)."""
    pkg_path = resolve_pending_signoff_path(rsi_root, round_or_path)
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    if pkg.get("status") != "PENDING_HUMAN_SIGNOFF":
        raise ValueError(
            f"Pending signoff package {pkg_path} is not awaiting signoff (status={pkg.get('status')!r})"
        )

    cand = pkg.get("candidate")
    if not isinstance(cand, Mapping):
        raise ValueError(f"Pending signoff package {pkg_path} missing 'candidate' metadata")

    cand_merged_dir = Path(str(cand["merged_model_dir"]))
    cand_gates_path = Path(str(cand["gates_path"]))
    cand_ckpt_dir = Path(str(cand["ckpt_dir"]))
    if not cand_merged_dir.exists():
        raise FileNotFoundError(f"Candidate merged_model_dir missing: {cand_merged_dir}")
    if not cand_gates_path.exists():
        raise FileNotFoundError(f"Candidate gates_path missing: {cand_gates_path}")

    old_champ = load_champion(rsi_root)
    old_merged = Path(str(old_champ["merged_model_dir"])) if (old_champ and old_champ.get("merged_model_dir")) else None

    round_id = int(pkg["round_id"])
    mode = str(pkg.get("mode") or "full")
    mode_tag = {"gates-only": "GatesOnly", "backbone-only": "Backbone", "full": "Full"}.get(mode, mode)
    run_spec_dict = dict(cand.get("run_spec") or P1aRunSpec().to_champion_inference_defaults())
    decided_utc = now_iso()
    signoff_record = {
        "status": "APPROVED",
        "reviewer": str(reviewer or "human"),
        "note": str(note or ""),
        "decided_utc": decided_utc,
        "pending_package_path": str(pkg_path.resolve()),
    }

    new_champ = {
        "schema_version": "lfm3-duplex-rsi-champion-v1",
        "round_id": round_id,
        "label": f"Round{round_id}_RSI_{mode_tag}_HumanApproved",
        "mode": mode,
        "parent_champion": old_champ.get("label") if old_champ else (pkg.get("champion_before") or {}).get("label"),
        "updated_utc": decided_utc,
        "merged_model_dir": str(cand_merged_dir.resolve()),
        "gates_path": str(cand_gates_path.resolve()),
        "ckpt_dir": str(cand_ckpt_dir.resolve()),
        "readonly_anchor": False,
        **run_spec_dict,
        "inference_defaults": dict(run_spec_dict),
        "locked_blind_metrics": cand["locked_blind_metrics"],
        "last_canary_metrics": cand.get("canary_metrics") or {},
        "human_signoff": signoff_record,
    }
    save_champion(new_champ, rsi_root)

    pkg["status"] = "APPROVED"
    pkg["human_signoff"] = signoff_record
    _write_json_atomic(pkg_path, pkg)
    _sync_round_copy_if_present(pkg, rsi_root)

    cleanup_info: Dict[str, Any] = {}
    if old_merged is not None and old_merged.resolve() != cand_merged_dir.resolve():
        cleanup_info["superseded_cleanup"] = cleanup_merged_model_weights(old_merged)
    cleanup_info["budget_sweep"] = enforce_weight_budget(rsi_root, keep_model_dirs=[cand_merged_dir])

    ledger_entry = {
        "round_id": round_id,
        "label": new_champ["label"],
        "mode": mode,
        "decision": "HUMAN_APPROVED",
        "decision_reasons": [
            f"Human blind signoff APPROVED by {signoff_record['reviewer']} for round {round_id}"
            + (f": {signoff_record['note']}" if signoff_record["note"] else ".")
        ],
        "champion_before": old_champ.get("label") if old_champ else None,
        "champion_after": new_champ["label"],
        "merged_model_dir": new_champ["merged_model_dir"],
        "gates_path": new_champ["gates_path"],
        "ckpt_dir": new_champ["ckpt_dir"],
        "locked_blind_metrics_candidate": cand["locked_blind_metrics"],
        "canary_metrics_candidate": cand.get("canary_metrics") or {},
        "acoustic_gate": pkg.get("acoustic_gate"),
        "historical_regression": pkg.get("historical_regression"),
        "human_signoff": signoff_record,
        "cleanup": cleanup_info,
        "free_disk_gb": round(get_free_disk_gb(rsi_root), 2),
    }
    append_ledger_entry(ledger_entry, rsi_root)
    return {
        "action": "approved",
        "round_id": round_id,
        "champion": new_champ,
        "human_signoff": signoff_record,
        "cleanup": cleanup_info,
        "package_path": str(pkg_path.resolve()),
    }


def reject_pending_signoff(
    rsi_root: Path,
    round_or_path: Union[int, str, Path],
    *,
    reviewer: str = "human",
    note: str = "",
) -> Dict[str, Any]:
    """Explicit human signoff rejection: keep `champion.json` untouched and safely clean up
    unapproved candidate weights without ever deleting read-only baselines."""
    pkg_path = resolve_pending_signoff_path(rsi_root, round_or_path)
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    if pkg.get("status") != "PENDING_HUMAN_SIGNOFF":
        raise ValueError(
            f"Pending signoff package {pkg_path} is not awaiting signoff (status={pkg.get('status')!r})"
        )

    cand = pkg.get("candidate") or {}
    cand_merged_raw = cand.get("merged_model_dir")
    cand_merged_dir = Path(str(cand_merged_raw)) if cand_merged_raw else None
    champ = load_champion(rsi_root)
    champ_merged_dir = Path(str(champ["merged_model_dir"])) if (champ and champ.get("merged_model_dir")) else None

    round_id = int(pkg["round_id"])
    mode = str(pkg.get("mode") or "full")
    mode_tag = {"gates-only": "GatesOnly", "backbone-only": "Backbone", "full": "Full"}.get(mode, mode)
    decided_utc = now_iso()
    signoff_record = {
        "status": "REJECTED",
        "reviewer": str(reviewer or "human"),
        "note": str(note or ""),
        "decided_utc": decided_utc,
        "pending_package_path": str(pkg_path.resolve()),
    }

    # Mark REJECTED before enforcing weight budget so candidate weights are eligible for safe cleanup
    pkg["status"] = "REJECTED"
    pkg["human_signoff"] = signoff_record
    _write_json_atomic(pkg_path, pkg)
    _sync_round_copy_if_present(pkg, rsi_root)

    cleanup_info: Dict[str, Any] = {}
    if (
        cand_merged_dir is not None
        and (champ_merged_dir is None or cand_merged_dir.resolve() != champ_merged_dir.resolve())
    ):
        cleanup_info["candidate_cleanup"] = cleanup_merged_model_weights(cand_merged_dir)
    keep_dirs = [champ_merged_dir] if champ_merged_dir is not None else []
    cleanup_info["budget_sweep"] = enforce_weight_budget(rsi_root, keep_model_dirs=keep_dirs)

    ledger_entry = {
        "round_id": round_id,
        "label": f"Round{round_id}_{mode_tag}_HUMAN_REJECTED",
        "mode": mode,
        "decision": "HUMAN_REJECTED",
        "decision_reasons": [
            f"Human blind signoff REJECTED by {signoff_record['reviewer']} for round {round_id}"
            + (f": {signoff_record['note']}" if signoff_record["note"] else ".")
        ],
        "champion_unchanged": champ.get("label") if champ else None,
        "acoustic_gate": pkg.get("acoustic_gate"),
        "historical_regression": pkg.get("historical_regression"),
        "human_signoff": signoff_record,
        "cleanup": cleanup_info,
        "free_disk_gb": round(get_free_disk_gb(rsi_root), 2),
    }
    append_ledger_entry(ledger_entry, rsi_root)
    return {
        "action": "rejected",
        "round_id": round_id,
        "champion_unchanged": champ.get("label") if champ else None,
        "human_signoff": signoff_record,
        "cleanup": cleanup_info,
        "package_path": str(pkg_path.resolve()),
    }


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
BARGE_IN_SCORER_VERSION = "v2_early_eos_fair"
LOCKED_BLIND_EVAL_SEED = 20261225


def resolve_champion_run_spec(
    champ: Optional[Dict[str, Any]],
    **overrides: Any,
) -> P1aRunSpec:
    """Resolve an immutable `P1aRunSpec` from `champion.json` with backward-compatible defaults."""
    return P1aRunSpec.from_champion_dict(champ, **overrides)


def resolve_champion_inference_defaults(champ: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Read inference defaults from `champion.json` with backward-compatible fallbacks.

    Delegates to `P1aRunSpec.from_champion_dict()` so legacy champions (e.g., Round 0 /
    Round 11) and M3/LiveMic champions share one canonical parser.
    """
    return resolve_champion_run_spec(champ).to_champion_inference_defaults()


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
    promotions = [r for r in rows if r.get("decision") in ("PROMOTED", "HUMAN_APPROVED")]
    pending_signoffs = [r for r in rows if r.get("decision") == "PENDING_HUMAN_SIGNOFF"]
    human_rejections = [r for r in rows if r.get("decision") == "HUMAN_REJECTED"]
    return {
        "total_rounds_recorded": len(rows),
        "promotions": len(promotions),
        "pending_human_signoff": len(pending_signoffs),
        "human_rejections": len(human_rejections),
        "rollbacks": len(rollbacks),
        "backbone_rollbacks": len(backbone_rollbacks),
        "backbone_instability_rollbacks": len(instability_rollbacks),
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
