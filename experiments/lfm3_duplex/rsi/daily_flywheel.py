#!/usr/bin/env python3
"""L1 Daily Flywheel offline consumer, implicit feedback classifier & DifficultyGate exporter.

Strictly aligned with the Rust `serve-p1a --flywheel-dir` persistence contract:
  - `<flywheel_dir>/events.jsonl`         : `{"ts","ws_epoch","event","data"}`
  - `<flywheel_dir>/route_features.jsonl` : bare JSON with `ws_epoch`/`turn_id`/`turn_epoch`/
                                            `user_text`/`resolved_route`/`probabilities`/`h_t`[2048]
  - `<flywheel_dir>/audio/ws{ws_epoch}_turn{turn_id}_ep{turn_epoch}_{user|asst}.wav` (optional)

Outputs written to `--out-dir`:
  - `difficulty_gate_dataset.jsonl` : leak-checked, deduplicated `<0.1 ms` DifficultyGate
                                      distillation rows with implicit feedback weights
  - `preference_events.jsonl`       : structured explicit style/pacing/pronunciation feedback
  - `prosody_pain_points.jsonl`     : DSP-audited assistant audio pain points & Zh/En mix list
  - `flywheel_summary.json`         : complete cohort, feedback, leakage & pain-point summary
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

try:
    from .dsp_prosody_audit import (
        DEFAULT_DSP_GUARDRAIL_THRESHOLDS,
        AcousticAuditMetrics,
        DspGuardrailThresholds,
        audit_wav_prosody,
    )
    from .rsi_ledger import LeakageError, assert_zero_leakage, normalize_text
except ImportError:
    from dsp_prosody_audit import (
        DEFAULT_DSP_GUARDRAIL_THRESHOLDS,
        AcousticAuditMetrics,
        DspGuardrailThresholds,
        audit_wav_prosody,
    )
    from rsi_ledger import LeakageError, assert_zero_leakage, normalize_text

# Sample-rate & duration thresholds aligned with 24 kHz Rust playback
AUDIO_OUT_SAMPLE_RATE = 24000
DEFAULT_NEG_BARGE_IN_MIN_AUDIO_MS = 2500
DEFAULT_NEG_BARGE_IN_MIN_FLUSH_SAMPLES = 12000  # >= 500 ms remaining @ 24 kHz
DEFAULT_COOP_TAIL_MAX_FLUSH_SAMPLES = 4800      # <= 200 ms remaining @ 24 kHz
# Single-sourced directly from `dsp_prosody_audit.DEFAULT_DSP_GUARDRAIL_THRESHOLDS`
DEFAULT_PAIN_SEG_RMS_STD_DB = DEFAULT_DSP_GUARDRAIL_THRESHOLDS.max_seg_rms_std_db
DEFAULT_PAIN_PAUSE_CV = DEFAULT_DSP_GUARDRAIL_THRESHOLDS.max_pause_cv

# Pattern tables (kept explicit and inspectable)
_COOP_PATTERNS: Tuple[str, ...] = (
    "对对", "嗯对", "然后呢", "好的继续", "对的", "是的", "行继续",
    "好的", "明白", "知道了", "接着说", "继续说", "嗯嗯", "没问题", "可以继续",
)

_NEG_CORRECTION_PATTERNS: Tuple[str, ...] = (
    "不是", "算了", "太长", "慢点", "重说", "我问的是", "不对",
    "停一下", "别说了", "打住", "不是这个", "答非所问", "听错了",
    "重新说", "没听清", "别念了", "太啰嗦",
)

_ROUTE_MISCLASS_PATTERNS: Tuple[str, ...] = (
    "不对", "不是", "我问的是", "重查", "查一下", "联网", "搜一下",
    "再查查", "确定吗", "算错了", "胡说", "不是这个", "我让你查",
    "重新算", "查查", "帮我查",
)

_EXPLICIT_MICRO_FEEDBACK_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("pacing", ("慢点说", "说慢点", "语速慢一点", "语速太快", "快点说", "说快点", "慢一点说")),
    ("tone", ("别那么正式", "太正式", "口语一点", "自然一点", "别像念稿", "轻松一点")),
    ("pronunciation", ("读错了", "念错了", "发音不对", "不是这么读", "不是这么念", "读音不对")),
    ("conciseness", ("直接给结论", "说重点", "简短点", "太啰嗦", "长话短说", "别绕弯子", "太长了")),
)

_HESITATION_STALL_MARKERS: Tuple[str, ...] = (
    "呃", "额", "那个", "就是", "等下", "等一下", "等等", "嗯", "啊",
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_VISIBLE_RE = re.compile(r"[^\s，。！？、；：,.!?;:\"'“”‘’（）()\[\]【】\-—…~～]+")
_AUDIO_FILENAME_RE = re.compile(
    r"^ws(?P<ws>\d+)_turn(?P<turn>\d+)(?:_ep(?P<ep>\d+))?_(?P<role>user|asst)\.wav$"
)


@dataclass
class AssembledTurn:
    """Reconstructed full timeline for a single `(ws_epoch, turn_id, turn_epoch)` turn."""

    ws_epoch: int
    turn_id: int
    turn_epoch: int = 0
    started_ts: Optional[str] = None
    ended_ts: Optional[str] = None
    user_text: str = ""
    asr_ms: Optional[float] = None
    user_audio_ms: Optional[int] = None
    user_asr_interrupted: bool = False
    resolved_route: Optional[str] = None
    raw_choice: Optional[str] = None
    selected_tool: Optional[str] = None
    escalate_foreground: bool = False
    route_confidence: Optional[float] = None
    probabilities: Dict[str, float] = field(default_factory=dict)
    fallback_reason: Optional[str] = None
    h_t: Optional[List[float]] = None
    h_t_dim: int = 0
    h_t_l2_norm: Optional[float] = None
    fillers: List[Dict[str, Any]] = field(default_factory=list)
    clauses: List[Dict[str, Any]] = field(default_factory=list)
    assistant_text: str = ""
    escalation_events: List[Dict[str, Any]] = field(default_factory=list)
    backchannel_events: List[Dict[str, Any]] = field(default_factory=list)
    barge_in: bool = False
    barge_in_events: List[Dict[str, Any]] = field(default_factory=list)
    external_speak_cancelled: bool = False
    spoken_prefix: str = ""
    flushed_samples: int = 0
    flush_playback_seen: bool = False
    turn_audio_ms: int = 0
    speak_done_reason: Optional[str] = None
    next_user_text: Optional[str] = None
    next_turn_gap_ms: Optional[float] = None
    prev_assistant_text: Optional[str] = None
    user_wav_path: Optional[str] = None
    asst_wav_path: Optional[str] = None

    def to_dict(self, *, include_h_t: bool = False) -> Dict[str, Any]:
        d = asdict(self)
        if not include_h_t:
            d.pop("h_t", None)
        return d


@dataclass(frozen=True)
class TurnFeedbackClassification:
    """Implicit & explicit feedback labels derived for an assembled turn."""

    labels: Tuple[str, ...]
    is_negative_barge_in: bool
    is_cooperative_overlap: bool
    is_backchannel_false_floor_grab: bool
    is_route_misclassification_suspect: bool
    explicit_preferences: Tuple[Dict[str, Any], ...]
    sample_weight: float
    is_negative_sample: bool
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "labels": list(self.labels),
            "is_negative_barge_in": self.is_negative_barge_in,
            "is_cooperative_overlap": self.is_cooperative_overlap,
            "is_backchannel_false_floor_grab": self.is_backchannel_false_floor_grab,
            "is_route_misclassification_suspect": self.is_route_misclassification_suspect,
            "explicit_preferences": list(self.explicit_preferences),
            "sample_weight": self.sample_weight,
            "is_negative_sample": self.is_negative_sample,
            "reasons": list(self.reasons),
        }


def _load_jsonl_tolerant(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _parse_iso_ms(ts: Optional[str]) -> Optional[float]:
    if not ts:
        return None
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).timestamp() * 1000.0
    except ValueError:
        return None


def _index_audio_files(audio_dir: Path) -> Dict[Tuple[int, int, Optional[int], str], Path]:
    """Index `<flywheel_dir>/audio/ws{w}_turn{t}_ep{e}_{user|asst}.wav` files."""
    index: Dict[Tuple[int, int, Optional[int], str], Path] = {}
    if not audio_dir.is_dir():
        return index
    for p in sorted(audio_dir.glob("*.wav")):
        m = _AUDIO_FILENAME_RE.match(p.name)
        if not m:
            continue
        ws = int(m.group("ws"))
        tid = int(m.group("turn"))
        ep = int(m.group("ep")) if m.group("ep") is not None else None
        role = m.group("role")
        index[(ws, tid, ep, role)] = p
        # Also register fallback lookup without epoch when unique
        if (ws, tid, None, role) not in index:
            index[(ws, tid, None, role)] = p
    return index


def _update_ts_bounds(turn: AssembledTurn, ts: Optional[str]) -> None:
    if not ts:
        return
    if turn.started_ts is None:
        turn.started_ts = ts
    turn.ended_ts = ts


def assemble_flywheel_turns(
    events: Sequence[Mapping[str, Any]],
    route_features: Sequence[Mapping[str, Any]],
    *,
    audio_dir: Optional[Path] = None,
) -> List[AssembledTurn]:
    """Assemble per-`(ws_epoch, turn_id, turn_epoch)` turn timelines from raw logs."""
    turns_by_key: Dict[Tuple[int, int, int], AssembledTurn] = {}
    order_keys: List[Tuple[int, int, int]] = []
    # Lookup helpers for events carrying only turn_id OR only turn_epoch
    by_ws_turn: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    by_ws_epoch: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    last_turn_by_ws: Dict[int, Tuple[int, int, int]] = {}
    pending_bc_by_ws: Dict[int, List[Dict[str, Any]]] = {}

    def _get_or_create(ws_epoch: int, turn_id: int, turn_epoch: int = 0) -> AssembledTurn:
        # Upgrade placeholder (ws, turn_id, 0) key when a non-zero turn_epoch arrives
        if turn_epoch != 0 and (ws_epoch, turn_id, 0) in turns_by_key and (ws_epoch, turn_id, turn_epoch) not in turns_by_key:
            old_key = (ws_epoch, turn_id, 0)
            new_key = (ws_epoch, turn_id, turn_epoch)
            existing = turns_by_key.pop(old_key)
            existing.turn_epoch = turn_epoch
            turns_by_key[new_key] = existing
            idx = order_keys.index(old_key)
            order_keys[idx] = new_key
            by_ws_turn[(ws_epoch, turn_id)] = new_key
            by_ws_epoch[(ws_epoch, turn_epoch)] = new_key
            if last_turn_by_ws.get(ws_epoch) == old_key:
                last_turn_by_ws[ws_epoch] = new_key
            return existing

        # If caller has turn_epoch == 0 but an epoch-qualified turn already exists for (ws, turn_id), reuse it
        if turn_epoch == 0 and (ws_epoch, turn_id) in by_ws_turn:
            key = by_ws_turn[(ws_epoch, turn_id)]
            return turns_by_key[key]

        key = (ws_epoch, turn_id, turn_epoch)
        if key not in turns_by_key:
            t = AssembledTurn(ws_epoch=ws_epoch, turn_id=turn_id, turn_epoch=turn_epoch)
            if ws_epoch in pending_bc_by_ws and pending_bc_by_ws[ws_epoch]:
                t.backchannel_events.extend(pending_bc_by_ws.pop(ws_epoch))
            turns_by_key[key] = t
            order_keys.append(key)
        by_ws_turn[(ws_epoch, turn_id)] = key
        if turn_epoch != 0:
            by_ws_epoch[(ws_epoch, turn_epoch)] = key
        last_turn_by_ws[ws_epoch] = key
        return turns_by_key[key]

    def _resolve_turn(ws_epoch: int, data: Mapping[str, Any]) -> Optional[AssembledTurn]:
        has_tid = data.get("turn_id") is not None
        has_ep = data.get("turn_epoch") is not None
        if has_tid:
            tid = int(data["turn_id"])
            ep = int(data["turn_epoch"]) if has_ep else 0
            return _get_or_create(ws_epoch, tid, ep)
        if has_ep:
            ep = int(data["turn_epoch"])
            if (ws_epoch, ep) in by_ws_epoch:
                return turns_by_key[by_ws_epoch[(ws_epoch, ep)]]
            if ws_epoch in last_turn_by_ws:
                t = turns_by_key[last_turn_by_ws[ws_epoch]]
                if t.turn_epoch == 0 and ep != 0:
                    return _get_or_create(ws_epoch, t.turn_id, ep)
                return t
        if ws_epoch in last_turn_by_ws:
            return turns_by_key[last_turn_by_ws[ws_epoch]]
        return None

    # 1. Process events.jsonl in chronological order
    for row in events:
        ws_epoch = int(row.get("ws_epoch", 0))
        ev_name = str(row.get("event", "")).strip()
        ts = row.get("ts")
        data = row.get("data") if isinstance(row.get("data"), Mapping) else {}

        if ev_name in (
            "connected",
            "disconnected",
            "idle_lead_reset",
            "listen_guardrail_reset",
            "kv_compacted",
            "echo_suppressed",
            "uplink_dropped_chunks",
            "interface_mismatch",
        ):
            continue

        if ev_name == "session_reset":
            by_ws_turn = {k: v for k, v in by_ws_turn.items() if k[0] != ws_epoch}
            by_ws_epoch = {k: v for k, v in by_ws_epoch.items() if k[0] != ws_epoch}
            last_turn_by_ws.pop(ws_epoch, None)
            pending_bc_by_ws.pop(ws_epoch, None)
            continue

        if ev_name == "backchannel":
            bc_rec = {"ts": ts, **dict(data)}
            # Attach to explicit turn if provided, else queue onto the next/current user turn in this session
            if data.get("turn_id") is not None and int(data["turn_id"]) > 0:
                t = _get_or_create(ws_epoch, int(data["turn_id"]), int(data.get("turn_epoch", 0)))
                t.backchannel_events.append(bc_rec)
                _update_ts_bounds(t, ts)
            else:
                pending_bc_by_ws.setdefault(ws_epoch, []).append(bc_rec)
            continue

        if ev_name == "barge_in" and data.get("turn_id") is not None:
            tid = int(data["turn_id"])
            ep = int(data.get("turn_epoch", 0))
            if (ws_epoch, tid, ep) not in turns_by_key and (ws_epoch, tid) in by_ws_turn:
                existing_key = by_ws_turn[(ws_epoch, tid)]
                if existing_key[2] < ep:
                    turn = turns_by_key[existing_key]
                else:
                    turn = _resolve_turn(ws_epoch, data)
            else:
                turn = _resolve_turn(ws_epoch, data)
        else:
            turn = _resolve_turn(ws_epoch, data)
        if turn is None:
            continue
        _update_ts_bounds(turn, ts)

        def _resolve_logged_audio_path(raw_rel: Any) -> Optional[str]:
            if not raw_rel or audio_dir is None:
                return None
            rel_s = str(raw_rel).strip()
            if not rel_s:
                return None
            cand = audio_dir.parent / rel_s
            if cand.is_file():
                return str(cand)
            cand2 = audio_dir / Path(rel_s).name
            if cand2.is_file():
                return str(cand2)
            return None

        if ev_name == "user_asr":
            txt = str(data.get("text", "")).strip()
            if txt and not turn.user_text:
                turn.user_text = txt
            if data.get("asr_ms") is not None:
                turn.asr_ms = float(data["asr_ms"])
            if data.get("audio_ms") is not None:
                turn.user_audio_ms = int(data["audio_ms"])
            if bool(data.get("interrupted", False)):
                turn.user_asr_interrupted = True
            u_logged = _resolve_logged_audio_path(data.get("audio_file"))
            if u_logged is not None:
                turn.user_wav_path = u_logged

        elif ev_name == "unified_route_trace":
            txt = str(data.get("user_text", "")).strip()
            if txt:
                turn.user_text = txt
            if data.get("asr_ms") is not None:
                turn.asr_ms = float(data["asr_ms"])
            if data.get("resolved_route") is not None:
                turn.resolved_route = str(data["resolved_route"])
            if data.get("raw_choice") is not None:
                turn.raw_choice = str(data["raw_choice"])
            if data.get("selected_tool") is not None:
                turn.selected_tool = str(data["selected_tool"])
            if data.get("escalate_foreground") is not None:
                turn.escalate_foreground = bool(data["escalate_foreground"])
            if data.get("confidence") is not None:
                turn.route_confidence = float(data["confidence"])
            if isinstance(data.get("probabilities"), Mapping):
                turn.probabilities = {str(k): float(v) for k, v in data["probabilities"].items()}
            if data.get("fallback_reason") is not None:
                turn.fallback_reason = str(data["fallback_reason"])
            if data.get("h_t_dim") is not None:
                turn.h_t_dim = int(data["h_t_dim"])
            if data.get("h_t_l2_norm") is not None:
                turn.h_t_l2_norm = float(data["h_t_l2_norm"])

        elif ev_name == "speak_onset":
            pass  # timestamp & turn creation already captured

        elif ev_name == "filler_emit":
            turn.fillers.append({"ts": ts, **dict(data)})

        elif ev_name == "clause_emit":
            c_txt = str(data.get("text", ""))
            c_ms = int(data.get("audio_ms", 0) or 0)
            turn.clauses.append({
                "ts": ts,
                "clause_index": int(data.get("clause_index", len(turn.clauses))),
                "chunk_index": data.get("chunk_index"),
                "chars": int(data.get("chars", len(c_txt))),
                "audio_ms": c_ms,
                "text": c_txt,
            })

        elif ev_name == "barge_in":
            turn.barge_in = True
            turn.barge_in_events.append({"ts": ts, **dict(data)})
            if data.get("flushed_samples") is not None:
                turn.flushed_samples = max(turn.flushed_samples, int(data["flushed_samples"]))
            if bool(data.get("flush_playback", False)):
                turn.flush_playback_seen = True
            if data.get("turn_audio_ms") is not None:
                turn.turn_audio_ms = max(turn.turn_audio_ms, int(data["turn_audio_ms"]))
            if data.get("spoken_prefix"):
                turn.spoken_prefix = str(data["spoken_prefix"])
            a_logged = _resolve_logged_audio_path(data.get("audio_file"))
            if a_logged is not None:
                turn.asst_wav_path = a_logged

        elif ev_name == "external_speak_cancelled":
            turn.external_speak_cancelled = True
            turn.barge_in = True
            if data.get("spoken_prefix"):
                turn.spoken_prefix = str(data["spoken_prefix"])
            if data.get("flushed_samples") is not None:
                turn.flushed_samples = max(turn.flushed_samples, int(data["flushed_samples"]))
            if data.get("turn_audio_ms") is not None:
                turn.turn_audio_ms = max(turn.turn_audio_ms, int(data["turn_audio_ms"]))

        elif ev_name.startswith("escalation_"):
            turn.escalation_events.append({"ts": ts, "event": ev_name, **dict(data)})
            if "filler" in ev_name:
                turn.fillers.append({"ts": ts, "event": ev_name, **dict(data)})

        elif ev_name == "speak_done":
            if data.get("total_audio_ms") is not None:
                turn.turn_audio_ms = max(turn.turn_audio_ms, int(data["total_audio_ms"]))
            elif data.get("turn_audio_ms") is not None:
                turn.turn_audio_ms = max(turn.turn_audio_ms, int(data["turn_audio_ms"]))
            if data.get("reason") is not None:
                turn.speak_done_reason = str(data["reason"])
            if data.get("flushed_samples") is not None:
                turn.flushed_samples = max(turn.flushed_samples, int(data["flushed_samples"]))
            a_logged = _resolve_logged_audio_path(data.get("audio_file"))
            if a_logged is not None:
                turn.asst_wav_path = a_logged

    # 2. Merge bare route_features.jsonl rows (adds full 2048-d h_t + guarantees route coverage)
    for rf in route_features:
        ws_epoch = int(rf.get("ws_epoch", 0))
        turn_id = int(rf.get("turn_id", 0))
        turn_epoch = int(rf.get("turn_epoch", 0))
        turn = _get_or_create(ws_epoch, turn_id, turn_epoch)
        _update_ts_bounds(turn, rf.get("ts"))

        txt = str(rf.get("user_text", "")).strip()
        if txt:
            turn.user_text = txt
        if rf.get("resolved_route") is not None:
            turn.resolved_route = str(rf["resolved_route"])
        if rf.get("raw_choice") is not None:
            turn.raw_choice = str(rf["raw_choice"])
        if rf.get("selected_tool") is not None:
            turn.selected_tool = str(rf["selected_tool"])
        if rf.get("escalate_foreground") is not None:
            turn.escalate_foreground = bool(rf["escalate_foreground"])
        if rf.get("confidence") is not None:
            turn.route_confidence = float(rf["confidence"])
        if isinstance(rf.get("probabilities"), Mapping):
            turn.probabilities = {str(k): float(v) for k, v in rf["probabilities"].items()}
        if rf.get("fallback_reason") is not None:
            turn.fallback_reason = str(rf["fallback_reason"])
        if rf.get("asr_ms") is not None and turn.asr_ms is None:
            turn.asr_ms = float(rf["asr_ms"])
        if isinstance(rf.get("h_t"), list):
            turn.h_t = [float(x) for x in rf["h_t"]]
            turn.h_t_dim = len(turn.h_t)
        elif rf.get("h_t_dim") is not None:
            turn.h_t_dim = int(rf["h_t_dim"])
        if rf.get("h_t_l2_norm") is not None:
            turn.h_t_l2_norm = float(rf["h_t_l2_norm"])

    # 3. Attach remaining trailing backchannels to the last turn of their ws_epoch
    for ws_epoch, bcs in pending_bc_by_ws.items():
        if bcs and ws_epoch in last_turn_by_ws:
            turns_by_key[last_turn_by_ws[ws_epoch]].backchannel_events.extend(bcs)

    # 4. Finalize derived fields, audio paths, and prev/next turn links per ws_epoch
    audio_idx = _index_audio_files(audio_dir) if audio_dir is not None else {}
    turns = [turns_by_key[k] for k in order_keys]

    for t in turns:
        t.assistant_text = "".join(str(c.get("text", "")) for c in t.clauses).strip()
        clause_audio_sum = sum(int(c.get("audio_ms", 0) or 0) for c in t.clauses)
        if t.turn_audio_ms == 0 and clause_audio_sum > 0:
            t.turn_audio_ms = clause_audio_sum
        if not t.spoken_prefix and t.barge_in and t.assistant_text:
            t.spoken_prefix = t.assistant_text

        u_wav = audio_idx.get((t.ws_epoch, t.turn_id, t.turn_epoch, "user")) or audio_idx.get(
            (t.ws_epoch, t.turn_id, None, "user")
        )
        a_wav = audio_idx.get((t.ws_epoch, t.turn_id, t.turn_epoch, "asst")) or audio_idx.get(
            (t.ws_epoch, t.turn_id, None, "asst")
        )
        if t.user_wav_path is None and u_wav is not None:
            t.user_wav_path = str(u_wav)
        if t.asst_wav_path is None and a_wav is not None:
            t.asst_wav_path = str(a_wav)

    by_ws: Dict[int, List[AssembledTurn]] = {}
    for t in turns:
        by_ws.setdefault(t.ws_epoch, []).append(t)

    for ws_turns in by_ws.values():
        ws_turns.sort(key=lambda x: (x.turn_epoch, x.turn_id))
        for i, t in enumerate(ws_turns):
            if i > 0 and t.turn_id > ws_turns[i - 1].turn_id:
                t.prev_assistant_text = ws_turns[i - 1].assistant_text or ws_turns[i - 1].spoken_prefix
            if i + 1 < len(ws_turns) and ws_turns[i + 1].turn_id > t.turn_id:
                nxt = ws_turns[i + 1]
                t.next_user_text = nxt.user_text
                t_end = _parse_iso_ms(t.ended_ts)
                n_start = _parse_iso_ms(nxt.started_ts)
                if t_end is not None and n_start is not None:
                    t.next_turn_gap_ms = round(max(0.0, n_start - t_end), 2)

    return turns


def _match_any(text: str, patterns: Sequence[str]) -> Optional[str]:
    if not text:
        return None
    for pat in patterns:
        if pat in text:
            return pat
    return None


def _visible_len(text: str) -> int:
    return sum(len(m) for m in _VISIBLE_RE.findall(text or ""))


def classify_turn_feedback(
    turn: AssembledTurn,
    *,
    neg_barge_in_min_audio_ms: int = DEFAULT_NEG_BARGE_IN_MIN_AUDIO_MS,
    neg_barge_in_min_flush_samples: int = DEFAULT_NEG_BARGE_IN_MIN_FLUSH_SAMPLES,
    coop_tail_max_flush_samples: int = DEFAULT_COOP_TAIL_MAX_FLUSH_SAMPLES,
) -> TurnFeedbackClassification:
    """Classify implicit & explicit user interaction signals while isolating cooperative overlap."""
    labels: List[str] = []
    reasons: List[str] = []
    next_txt = (turn.next_user_text or "").strip()
    user_txt = (turn.user_text or "").strip()

    coop_match = _match_any(next_txt, _COOP_PATTERNS)
    neg_match = _match_any(next_txt, _NEG_CORRECTION_PATTERNS)
    route_corr_match = _match_any(next_txt, _ROUTE_MISCLASS_PATTERNS)

    is_coop = False
    is_neg_barge = False

    if turn.barge_in or turn.external_speak_cancelled:
        near_tail_flush = (
            (turn.flushed_samples > 0 and turn.flushed_samples <= coop_tail_max_flush_samples)
            or (turn.speak_done_reason == "UTTERANCE_EOS" and turn.flushed_samples <= coop_tail_max_flush_samples)
        )
        if coop_match and not neg_match:
            is_coop = True
            labels.append("cooperative_overlap")
            reasons.append(f"cooperative_overlap: next_user matched {coop_match!r}")
        elif near_tail_flush and not neg_match:
            is_coop = True
            labels.append("cooperative_overlap")
            reasons.append(
                f"cooperative_overlap: near-tail overlap (flushed_samples={turn.flushed_samples}, "
                f"speak_done_reason={turn.speak_done_reason!r})"
            )
        else:
            long_with_large_flush = (
                turn.turn_audio_ms >= neg_barge_in_min_audio_ms
                and (
                    turn.flushed_samples >= neg_barge_in_min_flush_samples
                    or (turn.flushed_samples == 0 and (turn.flush_playback_seen or turn.external_speak_cancelled))
                )
            )
            if neg_match:
                is_neg_barge = True
                labels.append("negative_barge_in")
                reasons.append(
                    f"negative_barge_in: interrupted and next_user matched correction {neg_match!r}"
                )
            elif long_with_large_flush:
                is_neg_barge = True
                labels.append("negative_barge_in")
                reasons.append(
                    f"negative_barge_in: turn_audio_ms={turn.turn_audio_ms} >= {neg_barge_in_min_audio_ms} "
                    f"with flushed_samples={turn.flushed_samples}"
                )

    # Backchannel false floor grab: backchannel fired followed by user stall / short choppy fragment / abort
    is_bc_false_grab = False
    if turn.backchannel_events:
        vis_u = _visible_len(user_txt)
        stall_hit = _match_any(user_txt, _HESITATION_STALL_MARKERS)
        short_choppy = (0 < vis_u <= 4) or (turn.user_audio_ms is not None and turn.user_audio_ms <= 900)
        if turn.user_asr_interrupted or (short_choppy and (stall_hit is not None or vis_u <= 2)) or (
            stall_hit is not None and vis_u <= 6
        ):
            is_bc_false_grab = True
            labels.append("backchannel_false_floor_grab")
            reasons.append(
                f"backchannel_false_floor_grab: {len(turn.backchannel_events)} backchannel(s) + "
                f"user stall/fragment (vis_chars={vis_u}, stall={stall_hit!r}, interrupted={turn.user_asr_interrupted})"
            )

    # Explicit micro-feedback (style / pacing / tone / pronunciation / conciseness)
    explicit_prefs: List[Dict[str, Any]] = []
    for category, phrases in _EXPLICIT_MICRO_FEEDBACK_RULES:
        hit = _match_any(user_txt, phrases)
        if hit is not None:
            explicit_prefs.append({
                "ts": turn.started_ts,
                "ws_epoch": turn.ws_epoch,
                "turn_id": turn.turn_id,
                "turn_epoch": turn.turn_epoch,
                "category": category,
                "matched_phrase": hit,
                "user_text": user_txt,
                "prev_assistant_text": turn.prev_assistant_text or "",
            })
    if explicit_prefs:
        labels.append("explicit_micro_feedback")
        reasons.append(
            "explicit_micro_feedback: " + ", ".join(f"{p['category']}({p['matched_phrase']})" for p in explicit_prefs)
        )

    # Route misclassification suspect: stayed on front_direct 2B but immediately corrected / asked to verify
    is_route_suspect = False
    if turn.resolved_route == "front_direct" and route_corr_match is not None and not is_coop:
        is_route_suspect = True
        labels.append("route_misclassification_suspect")
        reasons.append(
            f"route_misclassification_suspect: front_direct followed by correction/verify {route_corr_match!r}"
        )

    is_negative_sample = bool(is_neg_barge or is_route_suspect)
    # Cooperative overlap MUST NOT be penalized or treated as negative
    if is_route_suspect:
        weight = 0.20
    elif is_neg_barge:
        weight = 0.35
    elif is_bc_false_grab:
        weight = 0.70
    else:
        weight = 1.0

    return TurnFeedbackClassification(
        labels=tuple(labels),
        is_negative_barge_in=is_neg_barge,
        is_cooperative_overlap=is_coop,
        is_backchannel_false_floor_grab=is_bc_false_grab,
        is_route_misclassification_suspect=is_route_suspect,
        explicit_preferences=tuple(explicit_prefs),
        sample_weight=weight,
        is_negative_sample=is_negative_sample,
        reasons=tuple(reasons),
    )


def _detect_mixed_zh_en_tokens(text: str) -> List[str]:
    if not text or not _CJK_RE.search(text):
        return []
    return sorted(set(_EN_WORD_RE.findall(text)))


def scan_daily_audio_pain_points(
    turns: Sequence[AssembledTurn],
    *,
    audio_dir: Optional[Path] = None,
    thresholds: DspGuardrailThresholds = DEFAULT_DSP_GUARDRAIL_THRESHOLDS,
    seg_rms_std_thresh_db: Optional[float] = None,
    pause_cv_thresh: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Run `dsp_prosody_audit` across assistant WAVs to flag prosody & Zh/En pain points."""
    eff_rms_thresh = (
        float(seg_rms_std_thresh_db)
        if seg_rms_std_thresh_db is not None
        else float(thresholds.max_seg_rms_std_db)
    )
    eff_pause_cv_thresh = (
        float(pause_cv_thresh)
        if pause_cv_thresh is not None
        else float(thresholds.max_pause_cv)
    )
    seen_paths: Set[str] = set()
    targets: List[Tuple[Path, Optional[AssembledTurn]]] = []

    for t in turns:
        if t.asst_wav_path:
            p = Path(t.asst_wav_path)
            if p.is_file() and str(p) not in seen_paths:
                seen_paths.add(str(p))
                targets.append((p, t))

    if audio_dir is not None and audio_dir.is_dir():
        for p in sorted(audio_dir.glob("*_asst.wav")):
            if p.is_file() and str(p) not in seen_paths:
                seen_paths.add(str(p))
                targets.append((p, None))

    pain_points: List[Dict[str, Any]] = []
    for wav_path, turn in targets:
        asst_text = turn.assistant_text if turn is not None else None
        metrics: AcousticAuditMetrics = audit_wav_prosody(wav_path, text=asst_text)
        tags: List[str] = []
        if metrics.clipping:
            tags.append("clipping")
        if metrics.tail_cutoff:
            tags.append("tail_cutoff")
        if metrics.zero_gap_count > thresholds.max_zero_gap_abs_no_champ:
            tags.append("zero_gap_splice")
        if metrics.seg_rms_std_db > eff_rms_thresh:
            tags.append("high_seg_rms_std")
        if metrics.pause_cv > eff_pause_cv_thresh:
            tags.append("severe_pause_cv")
        mixed_tokens = _detect_mixed_zh_en_tokens(asst_text or "")
        if mixed_tokens:
            tags.append("mixed_zh_en")

        if tags:
            pain_points.append({
                "wav_path": str(wav_path),
                "ws_epoch": turn.ws_epoch if turn is not None else None,
                "turn_id": turn.turn_id if turn is not None else None,
                "turn_epoch": turn.turn_epoch if turn is not None else None,
                "user_text": turn.user_text if turn is not None else "",
                "assistant_text": asst_text or "",
                "pain_tags": tags,
                "mixed_en_tokens": mixed_tokens,
                "metrics": metrics.to_dict(),
            })
    return pain_points


def summarize_uplink_dropped_chunks(
    events: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Aggregate `uplink_dropped_chunks` client telemetry events globally and per `ws_epoch`."""
    total_dropped = 0
    events_count = 0
    by_session: Dict[str, int] = {}

    for row in events:
        if str(row.get("event", "")).strip() != "uplink_dropped_chunks":
            continue
        data = row.get("data") if isinstance(row.get("data"), Mapping) else {}
        raw_dropped = data.get("dropped_chunks", 0)
        try:
            dropped = max(0, int(raw_dropped))
        except (TypeError, ValueError):
            dropped = 0
        if dropped <= 0:
            continue
        ws_key = str(int(row.get("ws_epoch", 0)))
        total_dropped += dropped
        events_count += 1
        by_session[ws_key] = by_session.get(ws_key, 0) + dropped

    return {
        "total_dropped_chunks": total_dropped,
        "events_count": events_count,
        "by_session": by_session,
    }


def compute_timr_summary(
    events: Sequence[Mapping[str, Any]],
    turns: Sequence[AssembledTurn],
) -> Dict[str, Any]:
    """Compute CoEvo-RSI TIMR (Turn-level Interface Mismatch Rate) per session and globally.

    `timr = interface_mismatch_turns / total_turns`, where multiple mismatch events on the
    same turn count once toward `interface_mismatch_turns` while all events are counted in
    `interface_mismatch_events` and bucketed by `mismatch_kind`.
    """
    session_turns: Dict[int, Set[Tuple[int, int, int]]] = {}
    session_mismatch_turns: Dict[int, Set[Tuple[int, int, int]]] = {}
    session_mismatch_events: Dict[int, int] = {}
    session_kind_counts: Dict[int, Dict[str, int]] = {}
    by_ws_turn: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    by_ws_epoch: Dict[Tuple[int, int], Tuple[int, int, int]] = {}

    for t in turns:
        key = (t.ws_epoch, t.turn_id, t.turn_epoch)
        session_turns.setdefault(t.ws_epoch, set()).add(key)
        if t.turn_id > 0:
            by_ws_turn[(t.ws_epoch, t.turn_id)] = key
        if t.turn_epoch > 0:
            by_ws_epoch[(t.ws_epoch, t.turn_epoch)] = key

    global_kind_counts: Dict[str, int] = {}

    for row in events:
        if str(row.get("event", "")).strip() != "interface_mismatch":
            continue
        ws_epoch = int(row.get("ws_epoch", 0))
        data = row.get("data") if isinstance(row.get("data"), Mapping) else {}
        tid = int(data["turn_id"]) if data.get("turn_id") is not None else 0
        ep = int(data["turn_epoch"]) if data.get("turn_epoch") is not None else 0
        kind = str(data.get("mismatch_kind") or "unknown").strip() or "unknown"

        exact_key = (ws_epoch, tid, ep)
        ws_turn_set = session_turns.setdefault(ws_epoch, set())
        if exact_key in ws_turn_set:
            resolved_key = exact_key
        elif tid > 0 and (ws_epoch, tid) in by_ws_turn:
            resolved_key = by_ws_turn[(ws_epoch, tid)]
        elif ep > 0 and (ws_epoch, ep) in by_ws_epoch:
            resolved_key = by_ws_epoch[(ws_epoch, ep)]
        else:
            resolved_key = exact_key
            ws_turn_set.add(resolved_key)
            if tid > 0:
                by_ws_turn[(ws_epoch, tid)] = resolved_key
            if ep > 0:
                by_ws_epoch[(ws_epoch, ep)] = resolved_key

        session_mismatch_turns.setdefault(ws_epoch, set()).add(resolved_key)
        session_mismatch_events[ws_epoch] = session_mismatch_events.get(ws_epoch, 0) + 1
        sk = session_kind_counts.setdefault(ws_epoch, {})
        sk[kind] = sk.get(kind, 0) + 1
        global_kind_counts[kind] = global_kind_counts.get(kind, 0) + 1

    all_sessions = sorted(set(session_turns.keys()) | set(session_mismatch_turns.keys()))
    by_session: Dict[str, Dict[str, Any]] = {}
    total_turns = 0
    total_mismatch_turns = 0
    total_mismatch_events = 0

    for ws in all_sessions:
        s_turns = len(session_turns.get(ws, set()))
        s_mm_turns = len(session_mismatch_turns.get(ws, set()))
        s_mm_events = session_mismatch_events.get(ws, 0)
        s_timr = round(s_mm_turns / float(s_turns), 4) if s_turns > 0 else 0.0
        by_session[str(ws)] = {
            "total_turns": s_turns,
            "interface_mismatch_turns": s_mm_turns,
            "interface_mismatch_events": s_mm_events,
            "timr": s_timr,
            "mismatch_kind_counts": dict(sorted(session_kind_counts.get(ws, {}).items())),
        }
        total_turns += s_turns
        total_mismatch_turns += s_mm_turns
        total_mismatch_events += s_mm_events

    global_timr = round(total_mismatch_turns / float(total_turns), 4) if total_turns > 0 else 0.0
    return {
        "total_turns": total_turns,
        "interface_mismatch_turns": total_mismatch_turns,
        "interface_mismatch_events": total_mismatch_events,
        "timr": global_timr,
        "mismatch_kind_counts": dict(sorted(global_kind_counts.items())),
        "by_session": by_session,
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def consume_daily_flywheel(
    flywheel_dir: Path,
    out_dir: Path,
    *,
    expected_h_t_dim: Optional[int] = None,
    enforce_zero_leakage: bool = True,
) -> Dict[str, Any]:
    """End-to-end offline L1 daily flywheel consumer.

    Reads `events.jsonl`, `route_features.jsonl`, and optional `audio/*_asst.wav`,
    classifies implicit/explicit feedback, runs leakage checks and deduplication,
    exports `difficulty_gate_dataset.jsonl`, `preference_events.jsonl`,
    `prosody_pain_points.jsonl`, and `flywheel_summary.json`.
    """
    fw_dir = Path(flywheel_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    events = _load_jsonl_tolerant(fw_dir / "events.jsonl")
    route_features = _load_jsonl_tolerant(fw_dir / "route_features.jsonl")
    audio_dir = fw_dir / "audio"

    turns = assemble_flywheel_turns(events, route_features, audio_dir=audio_dir)

    feedback_counts: Dict[str, int] = {
        "negative_barge_in": 0,
        "cooperative_overlap": 0,
        "backchannel_false_floor_grab": 0,
        "explicit_micro_feedback": 0,
        "route_misclassification_suspect": 0,
    }
    preference_events: List[Dict[str, Any]] = []
    dataset_rows: List[Dict[str, Any]] = []
    seen_dedup_keys: Set[Tuple[str, int]] = set()
    dedup_dropped = 0
    leakage_blocked: List[Dict[str, Any]] = []
    skipped_missing_features = 0

    for turn in turns:
        fb = classify_turn_feedback(turn)
        for lbl in fb.labels:
            feedback_counts[lbl] = feedback_counts.get(lbl, 0) + 1
        preference_events.extend(fb.explicit_preferences)

        # Eligibility for DifficultyGate distillation dataset: needs route decision + non-empty h_t + user_text
        if not turn.resolved_route or turn.h_t is None or len(turn.h_t) == 0:
            skipped_missing_features += 1
            continue
        if expected_h_t_dim is not None and len(turn.h_t) != expected_h_t_dim:
            skipped_missing_features += 1
            continue

        norm_u = normalize_text(turn.user_text)
        if not norm_u:
            skipped_missing_features += 1
            continue

        # Anti-leakage guard: quarantine any turn colliding with E01-E10 / H01-H03 / TTS01-05 / Text 7/7
        if enforce_zero_leakage:
            probe_item = {
                "user_text": turn.user_text,
                "assistant_text": turn.assistant_text,
                "id": f"ws{turn.ws_epoch}_turn{turn.turn_id}_ep{turn.turn_epoch}",
            }
            try:
                assert_zero_leakage([probe_item], context="daily_flywheel")
            except LeakageError as exc:
                leakage_blocked.append({
                    "ws_epoch": turn.ws_epoch,
                    "turn_id": turn.turn_id,
                    "turn_epoch": turn.turn_epoch,
                    "user_text": turn.user_text[:80],
                    "reason": str(exc),
                })
                continue

        dedup_key = (norm_u, turn.ws_epoch)
        if dedup_key in seen_dedup_keys:
            dedup_dropped += 1
            continue
        seen_dedup_keys.add(dedup_key)

        dataset_rows.append({
            "ws_epoch": turn.ws_epoch,
            "turn_id": turn.turn_id,
            "turn_epoch": turn.turn_epoch,
            "ts": turn.started_ts,
            "user_text": turn.user_text,
            "resolved_route": turn.resolved_route,
            "raw_choice": turn.raw_choice,
            "selected_tool": turn.selected_tool,
            "escalate_foreground": turn.escalate_foreground,
            "confidence": turn.route_confidence,
            "probabilities": turn.probabilities,
            "h_t_dim": len(turn.h_t),
            "h_t": turn.h_t,
            "sample_weight": fb.sample_weight,
            "is_negative_sample": fb.is_negative_sample,
            "suspect_route_misclassification": fb.is_route_misclassification_suspect,
            "cooperative_overlap": fb.is_cooperative_overlap,
            "feedback_labels": list(fb.labels),
            "feedback_reasons": list(fb.reasons),
        })

    # Final batch-level zero-leakage assertion on exported dataset rows
    if enforce_zero_leakage and dataset_rows:
        assert_zero_leakage(dataset_rows, context="daily_flywheel_export")

    pain_points = scan_daily_audio_pain_points(turns, audio_dir=audio_dir)

    dataset_path = out_path / "difficulty_gate_dataset.jsonl"
    prefs_path = out_path / "preference_events.jsonl"
    pain_path = out_path / "prosody_pain_points.jsonl"
    summary_path = out_path / "flywheel_summary.json"

    _write_jsonl(dataset_path, dataset_rows)
    _write_jsonl(prefs_path, preference_events)
    _write_jsonl(pain_path, pain_points)

    route_dist: Dict[str, int] = {}
    for row in dataset_rows:
        r = str(row["resolved_route"])
        route_dist[r] = route_dist.get(r, 0) + 1

    pain_tag_counts: Dict[str, int] = {}
    for pp in pain_points:
        for tag in pp["pain_tags"]:
            pain_tag_counts[tag] = pain_tag_counts.get(tag, 0) + 1

    dropped_summary = summarize_uplink_dropped_chunks(events)
    timr_summary = compute_timr_summary(events, turns)

    summary: Dict[str, Any] = {
        "flywheel_dir": str(fw_dir),
        "out_dir": str(out_path),
        "events_loaded": len(events),
        "route_features_loaded": len(route_features),
        "turns_assembled": len(turns),
        "uplink_dropped_chunks": dropped_summary["total_dropped_chunks"],
        "uplink_dropped_events": dropped_summary["events_count"],
        "uplink_dropped_chunks_by_session": dropped_summary["by_session"],
        "timr": timr_summary["timr"],
        "timr_summary": timr_summary,
        "feedback_counts": feedback_counts,
        "difficulty_gate_exported": len(dataset_rows),
        "difficulty_gate_route_distribution": route_dist,
        "difficulty_gate_downweighted_count": sum(1 for r in dataset_rows if r["sample_weight"] < 1.0),
        "dedup_dropped": dedup_dropped,
        "leakage_blocked_count": len(leakage_blocked),
        "leakage_blocked": leakage_blocked,
        "skipped_missing_features": skipped_missing_features,
        "preference_events_exported": len(preference_events),
        "prosody_pain_points_count": len(pain_points),
        "prosody_pain_tag_counts": pain_tag_counts,
        "outputs": {
            "difficulty_gate_dataset": str(dataset_path),
            "preference_events": str(prefs_path),
            "prosody_pain_points": str(pain_path),
            "flywheel_summary": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Consume L1 daily flywheel logs into DifficultyGate dataset, preferences & prosody pain points."
    )
    parser.add_argument("--flywheel-dir", type=Path, required=True, help="Directory containing events.jsonl, route_features.jsonl, audio/")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for exported datasets and summary JSON")
    parser.add_argument("--expected-ht-dim", type=int, default=None, help="Optional strict h_t vector dimension filter (e.g. 2048)")
    args = parser.parse_args(argv)

    summary = consume_daily_flywheel(
        args.flywheel_dir,
        args.out_dir,
        expected_h_t_dim=args.expected_ht_dim,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
