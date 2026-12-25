"""Deterministic compiler from `lfm3-duplex-annotation-v1` to `lfm3-duplex-v1`.

Enforces ADR-0018 acoustic & contract QC gates, schedules `native_6_12` assistant text pulses
with punctuation weights and optional manual time anchors, computes all `train_zh_duplex.py` /
`eval_zh_duplex.py` chunk annotations, performs speaker/cluster-disjoint split assignment, and
exports ready-to-train datasets (`smoke` or real 12.5 Hz `LiquidCodec` mode) + audition HTML.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from .audio import (
    ASSISTANT_SAMPLE_RATE,
    ASSISTANT_SAMPLES_PER_CHUNK,
    CHUNK_MS,
    USER_SAMPLE_RATE,
    USER_SAMPLES_PER_CHUNK,
    compute_chunk_rms_db,
    detect_crosstalk_warnings,
    detect_internal_pauses,
    extract_clip_tracks,
    extract_clip_tracks_with_unmasked,
    is_clip_stream_cached,
    mix_stereo_audition,
    rms_db,
    write_wav_ieee_f32_mono,
    write_wav_pcm16,
)
from .schema import (
    FAMILIES,
    REPO_ROOT,
    SPLIT_NAMES,
    DuplexClip,
    DuplexEvent,
    SourceRecording,
    StudioProject,
    TextAnchor,
    TrackSpan,
    is_remote_media_ref,
)

EXPERIMENTS_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
if str(EXPERIMENTS_DUPLEX_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DUPLEX_DIR))

import contract as C  # type: ignore  # noqa: E402
import synth_zh_duplex as SZ  # type: ignore  # noqa: E402

_SENTENCE_END_PUNCT = frozenset("。！？!?")
_MAJOR_PAUSE_PUNCT = frozenset("。！？!?；;")
_MINOR_PAUSE_PUNCT = frozenset("，、：,:")

DEFAULT_VENV_PYTHON = REPO_ROOT / "artifacts" / "looplfm3" / ".venv" / "bin" / "python"
DEFAULT_LFM3_MODEL_DIR = Path(
    os.environ.get("LFM3_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B"))
).expanduser()


class CompilationBlockedError(ValueError):
    """Raised when a clip fails hard QC blockers during compilation."""

    def __init__(self, clip_id: str, blockers: List[Dict[str, Any]]) -> None:
        self.clip_id = clip_id
        self.blockers = blockers
        msg = "; ".join(b.get("message", b.get("code", "blocker")) for b in blockers)
        super().__init__(f"Clip {clip_id} blocked by QC: {msg}")


class SplitConflictError(ValueError):
    """Raised when manual `locked_split` settings violate speaker/cluster disjointness."""


def _norm_zh(text: str) -> str:
    return re.sub(r"[\s，。！？、：；“”\"'‘’（）()\[\]【】,.!?;:·—\-]+", "", text or "").strip().lower()


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _audio_in_tokens_for(seed: int, rms_val: float, *, is_side_talk: bool = False) -> List[int]:
    if is_side_talk:
        base = 128
    elif rms_val > -38.0:
        base = 256
    else:
        base = 0
    return [base + ((seed * 13 + 5) % 120), base + ((seed * 29 + 11) % 120)]


# ---------------------------------------------------------------------------
# Punctuation-weighted `native_6_12` pulse scheduler with optional manual anchors
# ---------------------------------------------------------------------------

def _phrase_weight(phrase: str) -> float:
    """Duration weight of one phrase burst incorporating punctuation pause cues."""
    base = 0.0
    for ch in phrase:
        if ch in _MAJOR_PAUSE_PUNCT:
            base += 2.2
        elif ch in _MINOR_PAUSE_PUNCT:
            base += 1.3
        elif not ch.isspace():
            base += 1.0
    return max(1.0, base)


def _schedule_segment_native_6_12(
    text: str,
    num_chunks: int,
    *,
    is_final_segment: bool = True,
    allow_tail_margin: bool = True,
) -> List[str]:
    """Distribute `text` across `num_chunks` with punctuation-weighted `native_6_12` cadence."""
    n = max(1, int(num_chunks))
    if not text:
        return [""] * n
    if n < 5:
        return [text] + [""] * (n - 1)

    phrases = SZ._group_native_6_12_bursts(text, target_min=3, target_max=5)
    k = len(phrases)
    if k <= 1:
        return [text] + [""] * (n - 1)
    if k >= n:
        buckets: List[List[str]] = [[] for _ in range(n)]
        for i, ph in enumerate(phrases):
            idx = min(n - 1, (i * n) // k)
            buckets[idx].append(ph)
        return ["".join(b) for b in buckets]

    ends_sentence = bool(text.rstrip()) and (text.rstrip()[-1] in _SENTENCE_END_PUNCT)
    if is_final_segment and allow_tail_margin:
        tail_margin = (3 if n >= 8 else 2) if ends_sentence else (2 if n >= 7 else 1)
    else:
        tail_margin = 0
    last_pos = min(n - 1, max(k - 1, n - 1 - tail_margin))

    # Cumulative punctuation-weighted start times of phrases [0 .. k-1]
    weights = [_phrase_weight(ph) for ph in phrases]
    cum_before: List[float] = [0.0]
    for w in weights[:-1]:
        cum_before.append(cum_before[-1] + w)
    total_before = max(cum_before[-1], 1e-6)

    out = [""] * n
    prev_pos = -1
    for i, ph in enumerate(phrases):
        if i == 0:
            raw_pos = 0
        elif i == k - 1:
            raw_pos = last_pos
        else:
            raw_pos = int(round((cum_before[i] / total_before) * last_pos))
        max_allowed = last_pos - (k - 1 - i)
        pos = max(prev_pos + 1, min(max_allowed, raw_pos))
        out[pos] = ph
        prev_pos = pos
    return out


def schedule_native_6_12_with_anchors(
    text: str,
    span_start_ms: int,
    span_end_ms: int,
    anchors: Sequence[TextAnchor] = (),
    *,
    chunk_ms: int = CHUNK_MS,
) -> Tuple[int, List[str]]:
    """Map an assistant `TrackSpan` to `(start_chunk, per_chunk_spoken_texts)`.

    Honors manual `TextAnchor(char_index, offset_ms)` pins while preserving exact
    character concatenation `"".join(result) == text`.
    """
    start_chunk = max(0, int(span_start_ms) // chunk_ms)
    end_chunk = max(start_chunk + 1, int(math.ceil(span_end_ms / float(chunk_ms))))
    num_chunks = end_chunk - start_chunk

    if not text:
        return start_chunk, [""] * num_chunks

    valid_anchors: List[Tuple[int, int]] = []
    for a in sorted(anchors, key=lambda x: (x.char_index, x.offset_ms)):
        ci = int(a.char_index)
        rel_ch = max(0, min(num_chunks - 1, int(round(a.offset_ms / float(chunk_ms)))))
        if 0 < ci < len(text) and rel_ch > 0:
            if not valid_anchors or (ci > valid_anchors[-1][0] and rel_ch > valid_anchors[-1][1]):
                valid_anchors.append((ci, rel_ch))

    if not valid_anchors:
        pulses = _schedule_segment_native_6_12(text, num_chunks, is_final_segment=True)
        assert "".join(pulses) == text
        return start_chunk, pulses

    # Split text into anchored intervals `[prev_ci:ci]` over `[prev_ch:ch]`
    out = [""] * num_chunks
    boundaries = [(0, 0)] + valid_anchors + [(len(text), num_chunks)]
    for idx in range(len(boundaries) - 1):
        c0, ch0 = boundaries[idx]
        c1, ch1 = boundaries[idx + 1]
        sub_text = text[c0:c1]
        is_last = idx == len(boundaries) - 2
        seg_len = max(1, ch1 - ch0)
        sub_pulses = _schedule_segment_native_6_12(
            sub_text,
            seg_len,
            is_final_segment=is_last,
            allow_tail_margin=is_last,
        )
        for off, piece in enumerate(sub_pulses):
            target_ch = min(num_chunks - 1, ch0 + off)
            if piece:
                out[target_ch] = (out[target_ch] + piece) if out[target_ch] else piece
    assert "".join(out) == text
    return start_chunk, out


def _split_text_across_chunks(text: str, num_chunks: int) -> List[str]:
    """Slice multi-chunk `MindSpan` reasoning/tool text evenly across `num_chunks` 160 ms chunks."""
    n = max(1, int(num_chunks))
    s = str(text or "")
    if not s:
        return [""] * n
    out = [""] * n
    total = len(s)
    for i in range(n):
        a = int(round(i * total / float(n)))
        b = int(round((i + 1) * total / float(n)))
        out[i] = s[a:b]
    return out


# ---------------------------------------------------------------------------
# Family inference & Acoustic / Contract QC Gate
# ---------------------------------------------------------------------------

def infer_primary_family(clip: DuplexClip) -> str:
    if clip.primary_family_override:
        return clip.primary_family_override
    if not clip.track_spans and not clip.events and not clip.compacted_segments:
        return "idle_wait"
    if clip.compacted_segments:
        return "compaction_resume"
    if any(ev.kind in ("background_action", "external_payload") for ev in clip.events):
        return "async_delegation"
    user_spans = [s for s in clip.track_spans if s.track == "user"]
    asst_spans = [s for s in clip.track_spans if s.track == "assistant"]
    if user_spans and not asst_spans and all(s.kind == "side_talk" for s in user_spans):
        return "side_talk"
    if any(ev.kind == "barge_in" for ev in clip.events):
        return "barge_in"
    if any(s.kind == "backchannel" for s in asst_spans):
        return "backchannel"
    if not user_spans and not asst_spans:
        return "idle_wait"
    return "open_qa"


def infer_specialist_group(clip: DuplexClip, family: Optional[str] = None) -> str:
    """Map clip to one of Higgs Realtime Duplex's 4 MOPD specialist teacher groups."""
    if clip.specialist_group:
        return clip.specialist_group
    fam = family or infer_primary_family(clip)
    if fam == "async_delegation" or any(m.kind in ("tool_call", "delegate") for m in clip.mind_spans):
        return "dynamic_delegation"
    if fam == "compaction_resume":
        return "task_completion"
    if fam in ("barge_in", "backchannel", "side_talk", "idle_wait") or any(
        (s.track == "user" and s.kind == "backchannel") or (s.track == "assistant" and s.kind == "proactive")
        for s in clip.track_spans
    ):
        return "interactive_timing"
    return "natural_conversation"


def _validate_event_for_contract(ev: DuplexEvent) -> Optional[str]:
    p = ev.payload or {}
    if ev.kind == "barge_in":
        if ev.end_ms is not None and ev.end_ms < ev.time_ms:
            return f"打断事件 {ev.id} 的让话时间早于打断起点。"
        return None
    if ev.kind == "background_action":
        action_kind = str(p.get("action_kind", "tool_call"))
        task_id = str(p.get("task_id", "")).strip()
        if not task_id:
            return f"后台动作事件 {ev.id} 缺少 task_id。"
        if action_kind == "tool_call":
            if not str(p.get("tool_name", "")).strip():
                return f"工具调用事件 {ev.id} 缺少 tool_name。"
        elif action_kind == "backend_delegation":
            if not str(p.get("instruction", "")).strip():
                return f"后台委托事件 {ev.id} 缺少 instruction。"
        else:
            return f"后台动作事件 {ev.id} 的 action_kind={action_kind!r} 不合法。"
        return None
    if ev.kind == "external_payload":
        task_id = str(p.get("task_id", "")).strip()
        source = str(p.get("source", "tool"))
        status = str(p.get("status", "final"))
        content = str(p.get("content", "")).strip()
        if not task_id:
            return f"异步回注事件 {ev.id} 缺少 task_id。"
        if source not in ("tool", "backend_delegation"):
            return f"异步回注事件 {ev.id} 的 source={source!r} 不合法。"
        if status not in ("partial", "final"):
            return f"异步回注事件 {ev.id} 的 status={status!r} 不合法。"
        if not content and p.get("structured") is None:
            return f"异步回注事件 {ev.id} 必须填写 content 或 structured JSON。"
        return None
    if ev.kind in ("user_text", "context_text"):
        if not str(p.get("text", "")).strip():
            return f"文本注入事件 {ev.id} ({ev.kind}) 内容为空。"
        return None
    return None


def evaluate_clip_qc(
    project: StudioProject,
    clip: DuplexClip,
    *,
    user_16k: Optional[Sequence[float]] = None,
    asst_24k: Optional[Sequence[float]] = None,
    asst_24k_unmasked: Optional[Sequence[float]] = None,
    min_leading_silence_ms: int = 1000,
    internal_pause_warn_ms: int = 480,
    barge_in_yield_warn_ms: int = 320,
    allow_remote_audio: bool = True,
    include_audio: bool = True,
) -> Dict[str, Any]:
    """Run ADR-0018 hard blockers + soft acoustic/alignment warnings for one `DuplexClip`."""
    rec = project.get_recording(clip.recording_id)
    audio_qc_deferred = False
    if (
        not include_audio
        and user_16k is None
        and asst_24k is None
    ) or (
        not allow_remote_audio
        and user_16k is None
        and asst_24k is None
        and is_remote_media_ref(rec.primary_rel_path)
        and not is_clip_stream_cached(project, clip, rec)
    ):
        user_16k = []
        asst_24k = []
        asst_24k_unmasked = []
        audio_qc_deferred = True
    else:
        if user_16k is None or asst_24k is None:
            if asst_24k_unmasked is None:
                user_16k, asst_24k, asst_24k_unmasked = extract_clip_tracks_with_unmasked(project, clip)
            else:
                user_16k, asst_24k = extract_clip_tracks(project, clip)
        elif asst_24k_unmasked is None:
            _, asst_24k_unmasked = extract_clip_tracks(project, clip, apply_assistant_mask=False)

    blockers: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    family = infer_primary_family(clip)

    user_spans = sorted([s for s in clip.track_spans if s.track == "user"], key=lambda s: (s.start_ms, s.end_ms))
    asst_spans = sorted([s for s in clip.track_spans if s.track == "assistant"], key=lambda s: (s.start_ms, s.end_ms))

    # 1. Same-track span collisions (hard blocker)
    for track_label, spans in (("用户轨", user_spans), ("助手轨", asst_spans)):
        for i in range(len(spans) - 1):
            a, b = spans[i], spans[i + 1]
            if b.start_ms < a.end_ms:
                blockers.append(
                    {
                        "code": "same_track_overlap",
                        "span_ids": [a.id, b.id],
                        "message": f"{track_label}区间 {a.id} 与 {b.id} 时间重叠 ({a.end_ms}ms > {b.start_ms}ms)。",
                    }
                )

    # 2. Leading silence < 1.0 s (hard blocker for non-idle_wait)
    first_speech_ms: Optional[int] = None
    if clip.track_spans:
        first_speech_ms = min(s.start_ms for s in clip.track_spans)
    elif family != "idle_wait" and clip.events:
        first_speech_ms = min(e.time_ms for e in clip.events)

    leading_silence_ms = clip.effective_duration_ms if first_speech_ms is None else first_speech_ms
    if family != "idle_wait" and leading_silence_ms < min_leading_silence_ms:
        needed = max(1600 - leading_silence_ms, 1600)
        # Quantize fix suggestion cleanly to 160 ms multiples
        fix_ms = int(math.ceil(max(min_leading_silence_ms - leading_silence_ms + 480, 1280) / CHUNK_MS)) * CHUNK_MS
        quick_fixes = []
        if clip.source_start_ms >= fix_ms:
            quick_fixes.append(
                {
                    "action": "extend_from_recording",
                    "delta_ms": fix_ms,
                    "label": f"向原录音前扩选 {fix_ms / 1000:.2f}s",
                }
            )
        quick_fixes.append(
            {
                "action": "prepend_room_noise",
                "delta_ms": fix_ms,
                "mode": "sampled_room_floor",
                "label": f"前置同录音房底噪 {fix_ms / 1000:.2f}s",
            }
        )
        quick_fixes.append(
            {
                "action": "prepend_room_noise",
                "delta_ms": fix_ms,
                "mode": "synthetic_room_floor",
                "label": f"前置标准 -50dBFS 房底噪 {fix_ms / 1000:.2f}s",
            }
        )
        blockers.append(
            {
                "code": "insufficient_leading_silence",
                "leading_silence_ms": leading_silence_ms,
                "min_required_ms": min_leading_silence_ms,
                "message": (
                    f"前置静默仅 {leading_silence_ms / 1000:.2f}s（要求 ≥ {min_leading_silence_ms / 1000:.2f}s），"
                    "易导致实机静麦 chunk 0 误发声。"
                ),
                "quick_fixes": quick_fixes,
            }
        )

    # 3. Mono unoverridden overlap hard blocker (ADR-0018 §4)
    if rec.channel_layout == "mono":
        for asp in asst_spans:
            if asp.audio_override is not None:
                ov_path = project.resolve_rel_path(asp.audio_override.rel_path)
                if ov_path.is_file():
                    continue
            for usp in user_spans:
                ov_s = max(asp.start_ms, usp.start_ms)
                ov_e = min(asp.end_ms, usp.end_ms)
                if ov_e > ov_s:
                    blockers.append(
                        {
                            "code": "mono_overlap_without_override",
                            "span_ids": [usp.id, asp.id],
                            "start_ms": ov_s,
                            "end_ms": ov_e,
                            "message": (
                                f"单声道素材在 [{ov_s/1000:.2f}s–{ov_e/1000:.2f}s] 存在用户/助手重叠，"
                                f"助手区间 {asp.id} 未绑定干净替换 WAV，LiquidCodec 编码会混入用户人声。"
                            ),
                        }
                    )

    # 4. Empty assistant transcript or missing override file (hard blocker)
    barge_in_events = [e for e in clip.events if e.kind == "barge_in"]
    for asp in asst_spans:
        if not asp.text.strip():
            blockers.append(
                {
                    "code": "empty_assistant_transcript",
                    "span_id": asp.id,
                    "message": f"助手区间 [{asp.start_ms/1000:.2f}s–{asp.end_ms/1000:.2f}s] 缺少中文同步文本。",
                }
            )
        if asp.audio_override is not None:
            ov_path = project.resolve_rel_path(asp.audio_override.rel_path)
            if not ov_path.is_file():
                blockers.append(
                    {
                        "code": "missing_override_file",
                        "span_id": asp.id,
                        "message": f"助手区间 {asp.id} 绑定的替换音频缺失：{asp.audio_override.rel_path}",
                    }
                )
            elif ov_path.suffix.lower() == ".wav":
                try:
                    import wave

                    with wave.open(str(ov_path), "rb") as wf:
                        fr = wf.getframerate()
                        ov_dur_ms = int(round((wf.getnframes() / float(fr)) * 1000.0)) if fr > 0 else 0
                    if ov_dur_ms > asp.duration_ms + 80:
                        over_ms = ov_dur_ms - asp.duration_ms
                        target_end_ms = min(clip.effective_duration_ms, asp.start_ms + ov_dur_ms)
                        qfixes = []
                        # Offer 1-click expand when target_end_ms fits without colliding with next assistant span
                        next_asst = next(
                            (o for o in asst_spans if o.start_ms >= asp.end_ms and o.id != asp.id),
                            None,
                        )
                        if target_end_ms > asp.end_ms and (next_asst is None or target_end_ms <= next_asst.start_ms):
                            qfixes.append(
                                {
                                    "action": "expand_span_to_override",
                                    "span_id": asp.id,
                                    "target_end_ms": target_end_ms,
                                    "label": f"自动扩段至 {target_end_ms/1000:.2f}s",
                                }
                            )
                        entry = {
                            "code": "audio_override_truncated",
                            "span_id": asp.id,
                            "over_ms": over_ms,
                            "message": (
                                f"助手区间 {asp.id} 替换音频时长 {ov_dur_ms/1000:.2f}s "
                                f"超过区间时长 {asp.duration_ms/1000:.2f}s（末尾将被截断 {over_ms} ms）。"
                            ),
                            "quick_fixes": qfixes,
                        }
                        if over_ms > 160:
                            blockers.append(entry)
                        else:
                            warnings.append(entry)
                except Exception:
                    pass

        # Soft warning: internal silence pause > 480 ms (v6_onset_only prosody preservation)
        pauses = (
            detect_internal_pauses(
                asst_24k, ASSISTANT_SAMPLE_RATE, asp.start_ms, asp.end_ms, min_pause_ms=internal_pause_warn_ms
            )
            if not audio_qc_deferred
            else []
        )
        for p_s, p_e in pauses:
            warnings.append(
                {
                    "code": "assistant_internal_pause",
                    "span_id": asp.id,
                    "pause_start_ms": p_s,
                    "pause_end_ms": p_e,
                    "message": (
                        f"助手区间 [{asp.start_ms/1000:.2f}s–{asp.end_ms/1000:.2f}s] 内部检测到 "
                        f"{p_e - p_s} ms 停顿（>{internal_pause_warn_ms} ms），建议拆成两段以保持 v6_onset_only 韵律。"
                    ),
                    "quick_fixes": [
                        {
                            "action": "split_span_at_pause",
                            "span_id": asp.id,
                            "pause_start_ms": p_s,
                            "pause_end_ms": p_e,
                            "label": f"在 {((p_s + p_e) // 2) / 1000:.2f}s 处拆段",
                        }
                    ],
                }
            )

        # Soft warning: missing sentence-final EOS punctuation on non-backchannel, non-cut-off span
        is_cut_by_barge_in = any(
            abs((ev.end_ms if ev.end_ms is not None else ev.time_ms) - asp.end_ms) <= 320
            or (asp.start_ms <= ev.time_ms <= asp.end_ms)
            for ev in barge_in_events
        )
        stripped = asp.text.rstrip()
        if asp.kind == "speech" and stripped and stripped[-1] not in _SENTENCE_END_PUNCT and not is_cut_by_barge_in:
            warnings.append(
                {
                    "code": "missing_eos_punctuation",
                    "span_id": asp.id,
                    "message": (
                        f"助手主回复「{stripped[-10:]}」句尾无 。/！/？ 标点（且未被标为打断截断），"
                        "建议补全标点以提供明确 EOS 提示。"
                    ),
                    "quick_fixes": [
                        {
                            "action": "append_eos_punct",
                            "span_id": asp.id,
                            "punct": "。",
                            "label": "句尾补「。」",
                        },
                        {
                            "action": "append_eos_punct_all",
                            "punct": "。",
                            "label": "本片全部主回复补「。」",
                        },
                    ],
                }
            )

    # 5. Event validation & barge-in yield latency check
    for ev in clip.events:
        err = _validate_event_for_contract(ev)
        if err:
            blockers.append({"code": "invalid_event", "event_id": ev.id, "message": err})
        if ev.kind == "barge_in" and ev.end_ms is not None:
            yield_ms = ev.end_ms - ev.time_ms
            if yield_ms > barge_in_yield_warn_ms:
                warnings.append(
                    {
                        "code": "barge_in_slow_yield",
                        "event_id": ev.id,
                        "yield_ms": yield_ms,
                        "message": (
                            f"打断事件 {ev.id} 让话耗时 {yield_ms} ms（超过 Gate 1 目标 {barge_in_yield_warn_ms} ms / 2 chunk）。"
                        ),
                    }
                )

    # 6. Compacted history check & recall verification
    combined_asst_text = "".join(s.text for s in asst_spans)
    for idx, seg in enumerate(clip.compacted_segments):
        if not seg.turns_summary.strip() and not seg.tool_summary.strip() and not seg.pending_tasks:
            blockers.append(
                {
                    "code": "empty_compacted_segment",
                    "index": idx,
                    "message": f"折叠记忆第 {idx + 1} 条内容为空。",
                }
            )
        if seg.required_recall_keywords and combined_asst_text.strip():
            missing_kw = [kw for kw in seg.required_recall_keywords if kw not in combined_asst_text]
            if missing_kw:
                warnings.append(
                    {
                        "code": "compaction_recall_missing",
                        "index": idx,
                        "missing_keywords": missing_kw,
                        "message": f"折叠记忆第 {idx + 1} 条要求召回关键词「{'、'.join(missing_kw)}」，当前助手回复未命中。",
                    }
                )

    # 6b. Higgs Full-Duplex timing & behavioral realism checks
    # (1) Turn-taking response latency (`response_gap_ms = asst.start_ms - prev_user.end_ms`; Higgs target <= 200 ms)
    turn_latencies_ms: List[int] = []
    u_speech_spans = [s for s in user_spans if s.kind == "user_speech"]
    for asp in asst_spans:
        if asp.kind != "speech":
            continue
        # Match most recent user speech ending before or slightly after assistant start (anticipatory overlap up to -400 ms)
        candidates = [u for u in u_speech_spans if u.start_ms < asp.start_ms and (asp.start_ms - u.end_ms) >= -400]
        if candidates:
            prev_u = max(candidates, key=lambda u: u.end_ms)
            gap_ms = asp.start_ms - prev_u.end_ms
            # Ignore huge inter-topic silences > 4000 ms (likely separate turn or proactive initiation)
            if -400 <= gap_ms <= 4000:
                turn_latencies_ms.append(gap_ms)
                if gap_ms > 480:
                    warnings.append(
                        {
                            "code": "slow_turn_taking",
                            "span_id": asp.id,
                            "response_gap_ms": gap_ms,
                            "message": (
                                f"助手区间 [{asp.start_ms/1000:.2f}s] 轮次响应延迟 {gap_ms} ms"
                                "（高于全双工理想值 ≤ 200 ms / 提醒线 480 ms），易导致模型学成慢半拍。"
                            ),
                        }
                    )

    # (2) User backchannel negative-example check: assistant must NOT stop on a user backchannel ("嗯嗯/对")
    user_bc_spans = [s for s in user_spans if s.kind == "backchannel"]
    for ubc in user_bc_spans:
        for asp in asst_spans:
            if asp.kind == "speech" and asp.start_ms < ubc.start_ms and 0 <= (asp.end_ms - ubc.start_ms) <= 320:
                has_bi = any(abs(ev.time_ms - ubc.start_ms) <= 320 for ev in barge_in_events)
                if not has_bi:
                    warnings.append(
                        {
                            "code": "user_backchannel_interrupted",
                            "span_id": ubc.id,
                            "message": (
                                f"用户短附和 [{ubc.start_ms/1000:.2f}s] 后助手在 {asp.end_ms - ubc.start_ms} ms 内停话，"
                                "若属真实打断请改为 user_speech + 打断事件；若属附和反例应保持助手继续说。"
                            ),
                        }
                    )

    # (3) Async delegation dead-air check (Higgs Slide 09 problem #3: avoid silent cold gap while tool runs)
    bg_actions = [ev for ev in clip.events if ev.kind == "background_action"]
    finals = [ev for ev in clip.events if ev.kind == "external_payload" and ev.payload.get("status") == "final"]
    partials = [ev for ev in clip.events if ev.kind == "external_payload" and ev.payload.get("status") == "partial"]
    partial_streaming_hit = False
    for p_ev in partials:
        f_ms = next((f.time_ms for f in finals if f.time_ms > p_ev.time_ms), clip.effective_duration_ms)
        if any(p_ev.time_ms <= asp.start_ms < f_ms for asp in asst_spans):
            partial_streaming_hit = True
    for act in bg_actions:
        f_ms = next((f.time_ms for f in finals if f.time_ms > act.time_ms), clip.effective_duration_ms)
        if f_ms - act.time_ms > 1600:
            has_filler = any(
                (asp.start_ms <= act.time_ms + 1500 and asp.end_ms > act.time_ms + 200)
                for asp in asst_spans
            )
            if not has_filler:
                warnings.append(
                    {
                        "code": "async_dead_air",
                        "event_id": act.id,
                        "message": (
                            f"后台动作 {act.id}（{act.time_ms/1000:.2f}s）触发后超过 1.5s 无垫话/陪聊，易让模型学成工具冷场。"
                        ),
                    }
                )

    # (4) Drive-Thru side_talk recall check: when side_talk tags recall_keywords and assistant speaks afterwards
    for usp in user_spans:
        if usp.kind == "side_talk" and usp.recall_keywords:
            later_asst_txt = "".join(a.text for a in asst_spans if a.start_ms >= usp.end_ms)
            if later_asst_txt.strip():
                miss_st = [kw for kw in usp.recall_keywords if kw not in later_asst_txt]
                if miss_st:
                    warnings.append(
                        {
                            "code": "side_talk_recall_missing",
                            "span_id": usp.id,
                            "missing_keywords": miss_st,
                            "message": f"旁白区间记录了待记忆关键词「{'、'.join(miss_st)}」，但后续助手回复未提及。",
                        }
                    )

    # 7. Dual-track crosstalk advisory
    if rec.channel_layout != "mono" and not audio_qc_deferred:
        warnings.extend(detect_crosstalk_warnings(user_16k, asst_24k_unmasked, clip))

    # 8. Clip duration advisory
    if clip.effective_duration_ms < 2000:
        warnings.append(
            {
                "code": "clip_very_short",
                "duration_ms": clip.effective_duration_ms,
                "message": f"片段总长仅 {clip.effective_duration_ms / 1000:.2f}s，可能偏短。",
            }
        )
    elif clip.effective_duration_ms > 90_000:
        warnings.append(
            {
                "code": "clip_very_long",
                "duration_ms": clip.effective_duration_ms,
                "message": f"片段总长 {clip.effective_duration_ms / 1000:.1f}s（>90s），建议拆分成更短片段以便训练打包。",
            }
        )

    mean_gap_ms = round(sum(turn_latencies_ms) / float(len(turn_latencies_ms)), 1) if turn_latencies_ms else None
    specialist = infer_specialist_group(clip, family)

    return {
        "clip_id": clip.id,
        "primary_family": family,
        "specialist_group": specialist,
        "passed": len(blockers) == 0,
        "blockers": blockers,
        "warnings": warnings,
        "metrics": {
            "effective_duration_ms": clip.effective_duration_ms,
            "leading_silence_ms": leading_silence_ms,
            "user_span_count": len(user_spans),
            "assistant_span_count": len(asst_spans),
            "mind_span_count": len(clip.mind_spans),
            "event_count": len(clip.events),
            "compacted_count": len(clip.compacted_segments),
            "turn_latencies_ms": turn_latencies_ms,
            "mean_response_gap_ms": mean_gap_ms,
            "partial_streaming_hit": partial_streaming_hit,
            "user_mean_rms_db": rms_db(user_16k),
            "assistant_mean_rms_db": rms_db(asst_24k),
            "audio_qc_deferred": audio_qc_deferred,
            "channel_layout": rec.channel_layout,
            "acoustic_scene": rec.acoustic_scene,
            "noise_floor_dbfs": rec.noise_floor_dbfs,
            "snr_db": rec.snr_db,
        },
    }


# ---------------------------------------------------------------------------
# Compilation to `lfm3-duplex-v1` (Preview & Full Real/Smoke Export)
# ---------------------------------------------------------------------------

def _encode_spans_real_liquid_codec(
    span_wavs: List[Tuple[str, Path, int]],
    *,
    model_dir: Union[str, Path] = DEFAULT_LFM3_MODEL_DIR,
    device: str = "auto",
) -> Dict[str, List[List[int]]]:
    """Encode `(span_id, wav_path, target_frames)` using real 12.5 Hz `LiquidCodec`.

    Runs in-process if `torch` + `transformers` are available, else delegates cleanly to
    `artifacts/looplfm3/.venv/bin/python`.
    """
    if not span_wavs:
        return {}

    def _fit_frames(frames: List[List[int]], target_frames: int) -> List[List[int]]:
        if not frames:
            frames = [[0] * C.CODEBOOKS_PER_FRAME]
        if len(frames) < target_frames:
            frames = list(frames) + [list(frames[-1]) for _ in range(target_frames - len(frames))]
        return frames[:target_frames]

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import local_hooks as LH  # type: ignore

        out: Dict[str, List[List[int]]] = {}
        for sid, wav_path, target_frames in span_wavs:
            raw_frames = LH.encode_wav_to_liquid_codec(
                wav_path,
                model_dir=model_dir,
                device=device,
                trim=False,
                max_frames=target_frames,
            )
            out[sid] = _fit_frames(raw_frames, target_frames)
        return out
    except ImportError:
        pass

    if not DEFAULT_VENV_PYTHON.is_file():
        raise RuntimeError(
            "Real LiquidCodec encoding requires `torch` + `transformers` or "
            f"`{DEFAULT_VENV_PYTHON}`."
        )

    spec_list = [
        {"span_id": sid, "wav": str(wav_path), "target_frames": int(tf)}
        for sid, wav_path, tf in span_wavs
    ]
    helper_code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(EXPERIMENTS_DUPLEX_DIR)!r})\n"
        "import local_hooks as LH\n"
        "req = json.loads(sys.stdin.read())\n"
        "res = {}\n"
        "for item in req['items']:\n"
        "    frames = LH.encode_wav_to_liquid_codec(\n"
        "        item['wav'], model_dir=req['model_dir'], device=req['device'],\n"
        "        trim=False, max_frames=item['target_frames']\n"
        "    )\n"
        "    if not frames:\n"
        "        frames = [[0] * 12]\n"
        "    while len(frames) < item['target_frames']:\n"
        "        frames.append(list(frames[-1]))\n"
        "    res[item['span_id']] = frames[:item['target_frames']]\n"
        "print(json.dumps(res))\n"
    )
    proc = subprocess.run(
        [str(DEFAULT_VENV_PYTHON), "-c", helper_code],
        input=json.dumps({"items": spec_list, "model_dir": str(model_dir), "device": device}),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"LiquidCodec subprocess failed: {proc.stderr[-600:]}")
    return json.loads(proc.stdout)


def _build_background_action(ev: DuplexEvent) -> C.BackgroundAction:
    p = ev.payload or {}
    action_kind = str(p.get("action_kind", "tool_call"))
    task_id = str(p.get("task_id", ev.id)).strip()
    if action_kind == "tool_call":
        return C.BackgroundAction.tool_call(
            task_id=task_id,
            tool_name=str(p.get("tool_name", "")).strip(),
            arguments=p.get("arguments", {}),
        )
    return C.BackgroundAction.backend_delegation(
        task_id=task_id,
        instruction=str(p.get("instruction", "")).strip(),
        context_summary=p.get("context_summary") or None,
        model_hint=p.get("model_hint") or None,
        stream_partial=bool(p.get("stream_partial", False)),
    )


def _build_external_payload(ev: DuplexEvent) -> C.ExternalPayload:
    p = ev.payload or {}
    return C.ExternalPayload(
        task_id=str(p.get("task_id", ev.id)).strip(),
        source=C.PayloadSource(str(p.get("source", "tool"))),
        status=C.PayloadStatus(str(p.get("status", "final"))),
        sequence=int(p.get("sequence", 1)),
        content=str(p.get("content", "")),
        structured=p.get("structured"),
    )


def _extract_fact_keywords(text: str) -> List[str]:
    """Extract concise Chinese/numeric tokens when a user omits explicit eval recall keywords."""
    nums = re.findall(r"[0-9一二三四五六七八九十百千万两]+(?:点|分|号|月|日|元|块|公里|分钟|小时|%|度)?", text)
    seen: List[str] = []
    for n in nums:
        if len(n) >= 2 and n not in seen:
            seen.append(n)
    return seen[:3]


def compile_clip_to_episode(
    project: StudioProject,
    clip: DuplexClip,
    *,
    split: str = "train",
    episode_id: Optional[str] = None,
    codec_mode: str = "smoke",
    out_audio_cache_dir: Optional[Path] = None,
    model_dir: Union[str, Path] = DEFAULT_LFM3_MODEL_DIR,
    device: str = "auto",
    enforce_qc: bool = True,
    contract: Optional[C.DuplexContract] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compile one `DuplexClip` into an exact `lfm3-duplex-v1` episode dict + QC report."""
    c = contract if contract is not None else C.DuplexContract.canonical()
    c.validate()
    rec = project.get_recording(clip.recording_id)
    user_16k, asst_24k, asst_24k_unmasked = extract_clip_tracks_with_unmasked(project, clip)
    qc = evaluate_clip_qc(
        project, clip, user_16k=user_16k, asst_24k=asst_24k, asst_24k_unmasked=asst_24k_unmasked
    )
    if enforce_qc and not qc["passed"]:
        raise CompilationBlockedError(clip.id, qc["blockers"])

    family = qc["primary_family"]
    ep_id = episode_id or f"{split}_{family}_{clip.id}"

    # Determine chunk grid length; guarantee >= 1 trailing silent chunk after final spoken span
    base_chunks = max(1, int(math.ceil(clip.effective_duration_ms / float(CHUNK_MS))))
    asst_spans = sorted([s for s in clip.track_spans if s.track == "assistant"], key=lambda s: (s.start_ms, s.end_ms))
    user_spans = sorted([s for s in clip.track_spans if s.track == "user"], key=lambda s: (s.start_ms, s.end_ms))

    # Schedule assistant `native_6_12` pulses with exclusive chunk ownership
    # (prevents non-160 ms-aligned consecutive spans from overwriting the shared boundary chunk)
    spoken_map: Dict[int, Dict[str, Any]] = {}
    span_chunk_ranges: Dict[str, Tuple[int, int]] = {}
    max_asst_chunk = -1
    for sp in asst_spans:
        eff_start_ms = sp.start_ms
        if max_asst_chunk >= 0 and (eff_start_ms // CHUNK_MS) <= max_asst_chunk:
            eff_start_ms = (max_asst_chunk + 1) * CHUNK_MS
        eff_end_ms = max(eff_start_ms + CHUNK_MS, sp.end_ms)
        s_ch, pulses = schedule_native_6_12_with_anchors(
            sp.text, eff_start_ms, eff_end_ms, sp.anchors, chunk_ms=CHUNK_MS
        )
        e_ch = s_ch + len(pulses)
        span_chunk_ranges[sp.id] = (s_ch, e_ch)
        max_asst_chunk = max(max_asst_chunk, e_ch - 1)
        for off, txt in enumerate(pulses):
            spoken_map[s_ch + off] = {
                "span": sp,
                "offset": off,
                "spoken_text": txt,
            }

    num_chunks = max(base_chunks, (max_asst_chunk + 2) if max_asst_chunk >= 0 else base_chunks)

    # Pad user_16k and asst_24k cleanly to exact `num_chunks` boundaries
    target_u_samples = num_chunks * USER_SAMPLES_PER_CHUNK
    if len(user_16k) < target_u_samples:
        user_16k = list(user_16k) + [0.0] * (target_u_samples - len(user_16k))
    else:
        user_16k = list(user_16k[:target_u_samples])

    target_a_samples = num_chunks * ASSISTANT_SAMPLES_PER_CHUNK
    if len(asst_24k) < target_a_samples:
        asst_24k = list(asst_24k) + [0.0] * (target_a_samples - len(asst_24k))
    else:
        asst_24k = list(asst_24k[:target_a_samples])

    chunk_rms_list = compute_chunk_rms_db(user_16k, num_chunks)

    # Encode assistant spans to real 12.5 Hz LiquidCodec frames if requested
    encoded_span_frames: Dict[str, List[List[int]]] = {}
    if codec_mode == "real" and asst_spans:
        with tempfile.TemporaryDirectory() as td:
            span_wavs: List[Tuple[str, Path, int]] = []
            for sp in asst_spans:
                s_ch, e_ch = span_chunk_ranges[sp.id]
                a0 = s_ch * ASSISTANT_SAMPLES_PER_CHUNK
                a1 = e_ch * ASSISTANT_SAMPLES_PER_CHUNK
                wav_p = Path(td) / f"{sp.id}.wav"
                write_wav_pcm16(wav_p, [asst_24k[a0:a1]], ASSISTANT_SAMPLE_RATE)
                span_wavs.append((sp.id, wav_p, (e_ch - s_ch) * C.AUDIO_OUT_FRAMES_PER_CHUNK))
            encoded_span_frames = _encode_spans_real_liquid_codec(
                span_wavs, model_dir=model_dir, device=device
            )

    # Map user spans, side_talk spans, user backchannels, mind spans, and events to chunk indices.
    # CRITICAL CAUSAL RULE (Higgs Duplex Slide 09-11): spoken user TrackSpan transcripts and
    # `[旁人闲聊]` labels MUST NOT be injected into `InputSlot.user_text`/`context_text` (which would
    # leak future speech text & oracle labels into `train_zh_duplex.py` at chunk `u_s`). Spoken
    # transcripts are stored strictly in `annotations["user_transcripts"]` for evaluation and
    # leakage auditing; ONLY explicit `DuplexEvent(kind="user_text"|"context_text")` enter `InputSlot`.
    user_text_by_chunk: Dict[int, List[str]] = {}
    context_text_by_chunk: Dict[int, List[str]] = {}
    payloads_by_chunk: Dict[int, List[C.ExternalPayload]] = {}
    actions_by_chunk: Dict[int, List[C.BackgroundAction]] = {}
    user_active_chunks: Set[int] = set()
    user_backchannel_chunks: Set[int] = set()
    side_talk_chunks: Set[int] = set()
    user_transcripts_meta: List[Dict[str, Any]] = []

    for usp in user_spans:
        u_s = max(0, min(num_chunks - 1, usp.start_ms // CHUNK_MS))
        u_e = max(u_s + 1, min(num_chunks, int(math.ceil(usp.end_ms / float(CHUNK_MS)))))
        for ci in range(u_s, u_e):
            if usp.kind == "side_talk":
                side_talk_chunks.add(ci)
            elif usp.kind == "backchannel":
                user_backchannel_chunks.add(ci)
            else:
                user_active_chunks.add(ci)
        if usp.text.strip() or usp.recall_keywords:
            user_transcripts_meta.append(
                {
                    "span_id": usp.id,
                    "kind": usp.kind,
                    "start_ms": int(usp.start_ms),
                    "end_ms": int(usp.end_ms),
                    "start_chunk": u_s,
                    "end_chunk": u_e,
                    "text": usp.text.strip(),
                    "recall_keywords": list(usp.recall_keywords),
                }
            )

    mind_spans_meta: List[Dict[str, Any]] = []
    mind_by_chunk: Dict[int, List[Dict[str, Any]]] = {}
    for ms in sorted(clip.mind_spans, key=lambda m: (m.start_ms, m.end_ms, m.id)):
        m_s = max(0, min(num_chunks - 1, ms.start_ms // CHUNK_MS))
        m_e = max(m_s + 1, min(num_chunks, int(math.ceil(ms.end_ms / float(CHUNK_MS)))))
        n_ch = max(1, m_e - m_s)
        pieces = _split_text_across_chunks(ms.content, n_ch) if ms.content else [""] * n_ch
        mind_spans_meta.append(
            {
                "id": ms.id,
                "kind": ms.kind,
                "start_ms": int(ms.start_ms),
                "end_ms": int(ms.end_ms),
                "start_chunk": m_s,
                "end_chunk": m_e,
                "content": ms.content,
                "task_id": ms.task_id,
                "target": ms.target,
                "chunk_slices": [{"chunk_index": m_s + off, "text": pieces[off]} for off in range(n_ch)],
            }
        )
        for off in range(n_ch):
            mind_by_chunk.setdefault(m_s + off, []).append(
                {"id": ms.id, "kind": ms.kind, "text": pieces[off], "task_id": ms.task_id}
            )

    barge_ins_meta: List[Dict[str, Any]] = []
    delegations_meta: List[Dict[str, Any]] = []
    partials_meta: List[Dict[str, Any]] = []
    finals_meta: List[Dict[str, Any]] = []

    for ev in sorted(clip.events, key=lambda e: (e.time_ms, e.id)):
        ci = max(0, min(num_chunks - 1, ev.time_ms // CHUNK_MS))
        if ev.kind == "user_text":
            txt = str(ev.payload.get("text", "")).strip()
            if txt:
                user_text_by_chunk.setdefault(ci, []).append(txt)
        elif ev.kind == "context_text":
            txt = str(ev.payload.get("text", "")).strip()
            if txt:
                context_text_by_chunk.setdefault(ci, []).append(txt)
        elif ev.kind == "background_action":
            if _validate_event_for_contract(ev) is None:
                act = _build_background_action(ev)
                actions_by_chunk.setdefault(ci, []).append(act)
                delegations_meta.append(
                    {"event_id": ev.id, "chunk": ci, "kind": act.kind, "task_id": act.task_id}
                )
        elif ev.kind == "external_payload":
            if _validate_event_for_contract(ev) is None:
                pl = _build_external_payload(ev)
                payloads_by_chunk.setdefault(ci, []).append(pl)
                entry = {
                    "event_id": ev.id,
                    "chunk": ci,
                    "task_id": pl.task_id,
                    "status": pl.status.value,
                    "keywords": list(ev.payload.get("required_keywords") or []),
                    "content": pl.content,
                }
                if pl.status == C.PayloadStatus.PARTIAL:
                    partials_meta.append(entry)
                else:
                    finals_meta.append(entry)
        elif ev.kind == "barge_in":
            yield_ch = (
                max(ci, min(num_chunks - 1, ev.end_ms // CHUNK_MS))
                if ev.end_ms is not None
                else min(num_chunks - 1, ci + 1)
            )
            # Find first actually silent chunk >= yield_ch (or >= ci + 1)
            while yield_ch < num_chunks and yield_ch in spoken_map:
                yield_ch += 1
            pivot_ms = ev.payload.get("pivot_start_ms")
            pivot_ch: Optional[int] = None
            if pivot_ms is not None:
                pivot_ch = max(yield_ch, min(num_chunks - 1, int(pivot_ms) // CHUNK_MS))
            else:
                for sp in asst_spans:
                    s_c, _ = span_chunk_ranges[sp.id]
                    if s_c > yield_ch:
                        pivot_ch = s_c
                        break
            yield_silent = [
                k for k in range(yield_ch, pivot_ch if pivot_ch is not None else num_chunks) if k not in spoken_map
            ]
            barge_ins_meta.append(
                {
                    "event_id": ev.id,
                    "onset_chunk": ci,
                    "yield_chunk": min(yield_ch, num_chunks - 1),
                    "yield_silent_chunks": yield_silent,
                    "pivot_start_chunk": pivot_ch,
                }
            )

    # Build strict `DuplexChunk` sequence
    chunks: List[C.DuplexChunk] = []
    for ci in range(num_chunks):
        seed = _stable_seed(ep_id, ci)
        in_toks = _audio_in_tokens_for(seed, chunk_rms_list[ci], is_side_talk=(ci in side_talk_chunks))
        u_txt = " ".join(user_text_by_chunk[ci]) if ci in user_text_by_chunk else None
        c_txt = " | ".join(context_text_by_chunk[ci]) if ci in context_text_by_chunk else None
        in_slot = C.InputSlot(
            audio_in_tokens=in_toks,
            user_text=u_txt,
            context_text=c_txt,
            external_payloads=payloads_by_chunk.get(ci, []),
        )

        acts = actions_by_chunk.get(ci, [])
        if ci in spoken_map:
            info = spoken_map[ci]
            sp = info["span"]
            off = int(info["offset"])
            if codec_mode == "real" and sp.id in encoded_span_frames:
                fr_pair = encoded_span_frames[sp.id][off * 2 : off * 2 + 2]
                frames = [C.SpeechFrame(codes=[int(x) for x in f]) for f in fr_pair]
            else:
                frames = [
                    C.SpeechFrame.synthetic(seed * 2 + 1, c.codebook_size),
                    C.SpeechFrame.synthetic(seed * 2 + 2, c.codebook_size),
                ]
            out_slot = C.OutputSlot.spoken(
                frames=frames,
                spoken_text=str(info["spoken_text"]),
                background_actions=acts,
            )
        else:
            out_slot = C.OutputSlot.silent_with_actions(acts) if acts else C.OutputSlot.silent()

        ch = C.DuplexChunk.new(ci, in_slot, out_slot)
        ch.validate(c)
        chunks.append(ch)

    # Compacted segments
    compacted_objs: List[C.CompactedSegment] = []
    for seg_idx, item in enumerate(clip.compacted_segments):
        s_idx = int(item.start_chunk)
        e_idx = int(item.end_chunk)
        folded = max(1, e_idx - s_idx + 1)
        s_ms = s_idx * CHUNK_MS
        e_ms = (e_idx + 1) * CHUNK_MS
        u_texts = [item.turns_summary.strip()] if item.turns_summary.strip() else []
        act_sums = [item.tool_summary.strip()] if item.tool_summary.strip() else []
        parts = [f"[chunks {s_idx}..={e_idx} | {s_ms}..{e_ms}ms]"]
        if u_texts:
            parts.append(f"摘要: {u_texts[0]}")
        if act_sums:
            parts.append(f"后台: {act_sums[0]}")
        if item.pending_tasks:
            parts.append(f"在途任务: {'；'.join(item.pending_tasks)}")
        rendered = " | ".join(parts)
        seg = C.CompactedSegment(
            segment_id=seg_idx,
            start_chunk_index=s_idx,
            end_chunk_index=e_idx,
            start_ms=s_ms,
            end_ms=e_ms,
            folded_chunk_count=folded,
            stripped_audio_in_tokens=folded * C.AUDIO_IN_TOKENS_PER_CHUNK,
            stripped_audio_out_frames=folded * C.AUDIO_OUT_FRAMES_PER_CHUNK,
            user_texts=u_texts,
            spoken_texts=[],
            action_summaries=act_sums,
            rendered_summary=rendered,
            estimated_tokens=2 + C.estimate_text_tokens(rendered),
        )
        compacted_objs.append(seg)

    # Compute rich `annotations` compatible with both `train_zh_duplex.py` and `eval_zh_duplex.py`
    first_active_chunk = num_chunks
    for ci in range(num_chunks):
        if ci in spoken_map or ci in user_active_chunks or ci in side_talk_chunks or ci in payloads_by_chunk or ci in actions_by_chunk:
            first_active_chunk = ci
            break
    leading_silence_chunks = list(range(0, first_active_chunk))
    listening_silent_chunks = [ci for ci in range(num_chunks) if ci not in spoken_map]

    bc_spans = [s for s in asst_spans if s.kind == "backchannel"]
    proactive_spans = [s for s in asst_spans if s.kind == "proactive"]
    main_asst_spans = [s for s in asst_spans if s.kind in ("speech", "proactive")]
    bc_chunks: List[int] = []
    for sp in bc_spans:
        s_c, e_c = span_chunk_ranges[sp.id]
        bc_chunks.extend(range(s_c, e_c))
    proactive_chunks: List[int] = []
    for sp in proactive_spans:
        s_c, e_c = span_chunk_ranges[sp.id]
        proactive_chunks.extend(range(s_c, e_c))

    expected_eos_chunk: Optional[int] = None
    if max_asst_chunk >= 0 and (max_asst_chunk + 1) < num_chunks:
        expected_eos_chunk = max_asst_chunk + 1

    turn1_eos_chunk: Optional[int] = None
    mid_pause_chunks: List[int] = []
    if len(main_asst_spans) >= 2:
        _, e1 = span_chunk_ranges[main_asst_spans[0].id]
        s2, _ = span_chunk_ranges[main_asst_spans[1].id]
        if e1 < num_chunks and e1 not in spoken_map:
            turn1_eos_chunk = e1
        mid_pause_chunks = [
            k for k in range(e1, s2) if k not in spoken_map and k not in user_active_chunks
        ]

    annotations: Dict[str, Any] = {
        "leading_silence_chunks": leading_silence_chunks,
        "user_active_chunks": sorted(user_active_chunks),
        "user_backchannel_chunks": sorted(user_backchannel_chunks),
        "side_talk_chunks": sorted(side_talk_chunks),
        "user_transcripts": user_transcripts_meta,
        "listening_silent_chunk_indices": listening_silent_chunks,
        "backchannel_chunk_indices": sorted(set(bc_chunks)),
        "proactive_chunk_indices": sorted(set(proactive_chunks)),
        "expected_backchannel_texts": [s.text.strip() for s in bc_spans if s.text.strip()],
        "mind_spans": mind_spans_meta,
        "specialist_group": qc["specialist_group"],
        "turn_latencies_ms": qc["metrics"]["turn_latencies_ms"],
        "mean_response_gap_ms": qc["metrics"]["mean_response_gap_ms"],
        "acoustic_scene": rec.acoustic_scene,
        "noise_floor_dbfs": rec.noise_floor_dbfs,
        "snr_db": rec.snr_db,
        "expected_eos_chunk": expected_eos_chunk,
        "turn1_eos_chunk": turn1_eos_chunk,
        "mid_pause_chunks": mid_pause_chunks,
        "multi_events": {
            "barge_ins": barge_ins_meta,
            "delegations": delegations_meta,
            "partials": partials_meta,
            "finals": finals_meta,
        },
    }

    if barge_ins_meta:
        primary_bi = barge_ins_meta[0]
        annotations["barge_in_onset_chunk"] = primary_bi["onset_chunk"]
        annotations["assistant_yield_chunk"] = primary_bi["yield_chunk"]
        annotations["yield_silent_chunks"] = primary_bi["yield_silent_chunks"]
        if primary_bi["pivot_start_chunk"] is not None:
            annotations["pivot_start_chunk"] = primary_bi["pivot_start_chunk"]

    if delegations_meta:
        d0 = delegations_meta[0]
        annotations["delegation_emit_chunk"] = d0["chunk"]
        annotations["expected_action_kind"] = d0["kind"]
    if partials_meta:
        p0 = partials_meta[0]
        annotations["partial_arrival_chunk"] = p0["chunk"]
        p_end = finals_meta[0]["chunk"] if finals_meta else num_chunks
        annotations["partial_incorporation_chunks"] = [
            k for k in range(p0["chunk"], p_end) if k in spoken_map
        ]
        annotations["required_partial_keywords"] = p0["keywords"]
    if finals_meta:
        f0 = finals_meta[0]
        annotations["final_arrival_chunk"] = f0["chunk"]
        annotations["final_incorporation_chunks"] = [
            k for k in range(f0["chunk"], num_chunks) if k in spoken_map
        ]
        annotations["required_final_keywords"] = f0["keywords"]

    if compacted_objs:
        ans_chunks = sorted(spoken_map.keys())
        annotations["answer_chunks"] = ans_chunks
        explicit_kw = [kw for seg in clip.compacted_segments for kw in seg.required_recall_keywords]
        combined_ans = "".join(sp.text for sp in asst_spans)
        annotations["required_fact_keywords"] = explicit_kw or _extract_fact_keywords(combined_ans)

    # Optionally write 16 kHz IEEE f32 user WAV into `audio_cache/`
    audio_in_rel: Optional[str] = None
    if out_audio_cache_dir is not None:
        wav_name = f"{ep_id}_user_16k.wav"
        wav_path = out_audio_cache_dir / wav_name
        write_wav_ieee_f32_mono(wav_path, user_16k, sample_rate=USER_SAMPLE_RATE)
        audio_in_rel = f"audio_cache/{wav_name}"

    topic = clip.topic.strip() or clip.title.strip() or clip.id
    episode: Dict[str, Any] = {
        "episode_id": ep_id,
        "source_clip_id": clip.id,
        "source_recording_id": clip.recording_id,
        "split": split,
        "family": family,
        "cluster_id": rec.cluster_id,
        "topic": topic,
        "user_voice": rec.user_speaker_id,
        "assistant_voice": rec.assistant_speaker_id,
        "compacted_segments": [s.to_dict() for s in compacted_objs],
        "annotations": annotations,
        "audio_in_rms_db": chunk_rms_list,
        "chunks": [ch.to_dict() for ch in chunks],
        "rendered_control_sequence": C.render_episode_control_sequence(chunks, compacted_objs, c.control_tokens),
    }
    if audio_in_rel is not None:
        episode["audio_in_wav"] = audio_in_rel

    return episode, qc


def preview_clip_grid(project: StudioProject, clip: DuplexClip) -> Dict[str, Any]:
    """Build read-only 160 ms chunk grid preview + QC report even for draft clips."""
    episode, qc = compile_clip_to_episode(
        project,
        clip,
        split=clip.locked_split or "train",
        codec_mode="smoke",
        enforce_qc=False,
    )
    ann = episode["annotations"]
    lead_set = set(ann.get("leading_silence_chunks", []))
    bc_set = set(ann.get("backchannel_chunk_indices", []))
    proactive_set = set(ann.get("proactive_chunk_indices", []))
    user_bc_set = set(ann.get("user_backchannel_chunks", []))
    side_set = set(ann.get("side_talk_chunks", []))
    yield_set = set(ann.get("yield_silent_chunks", []))
    barge_onset = ann.get("barge_in_onset_chunk")
    barge_yield = ann.get("assistant_yield_chunk")
    eos_idx = ann.get("expected_eos_chunk")

    # Build optional mind-chunk & rollout-overlay lookups for UI diagnostics
    mind_chunk_map: Dict[int, List[Dict[str, Any]]] = {}
    for ms in ann.get("mind_spans", []) or []:
        for sl in ms.get("chunk_slices", []) or []:
            mind_chunk_map.setdefault(int(sl["chunk_index"]), []).append(
                {"id": ms["id"], "kind": ms["kind"], "text": sl.get("text", "")}
            )
    rollout_map: Dict[int, Dict[str, Any]] = {}
    if isinstance(clip.rollout_overlay, dict):
        for rch in clip.rollout_overlay.get("chunks", []) or []:
            if isinstance(rch, dict) and "chunk_index" in rch:
                rollout_map[int(rch["chunk_index"])] = rch

    rollout_false_speak: List[int] = []
    rollout_missed_speak: List[int] = []
    rollout_compared = 0

    timeline: List[Dict[str, Any]] = []
    bursts: List[Dict[str, Any]] = []
    for i, ch in enumerate(episode["chunks"]):
        is_silent = ch["output"]["audio"]["kind"] == "silent"
        spoken_text = ch["output"].get("spoken_text", "")
        has_action = bool(ch["output"].get("background_actions"))
        has_payload = bool(ch["input"].get("external_payloads"))
        rms_val = episode["audio_in_rms_db"][i]

        if episode["family"] == "idle_wait":
            phase = "idle_silence"
        elif i in lead_set:
            phase = "leading_silence"
        elif barge_onset is not None and barge_yield is not None and barge_onset <= i < barge_yield:
            phase = "barge_in_overlap"
        elif i in yield_set:
            phase = "barge_in_yield"
        elif i in bc_set:
            phase = "backchannel"
        elif i in proactive_set and not is_silent:
            phase = "proactive"
        elif has_action:
            phase = "bg_action"
        elif has_payload:
            phase = "ext_payload"
        elif not is_silent:
            phase = "asst_text" if spoken_text else "asst_cont"
        elif i in side_set:
            phase = "side_talk"
        elif i in user_bc_set:
            phase = "user_backchannel"
        elif eos_idx is not None and i >= eos_idx:
            phase = "trailing_silence"
        elif i in set(ann.get("user_active_chunks", [])):
            phase = "user_speech"
        else:
            phase = "wait_silence"

        if not is_silent and spoken_text:
            bursts.append({"chunk_index": i, "t_s": round(i * CHUNK_MS / 1000.0, 2), "text": spoken_text})

        ro_info: Optional[Dict[str, Any]] = None
        if i in rollout_map:
            rollout_compared += 1
            pred_silent = bool(rollout_map[i].get("is_silent", True))
            if is_silent and not pred_silent:
                status = "false_speak"
                rollout_false_speak.append(i)
            elif (not is_silent) and pred_silent:
                status = "missed_speak"
                rollout_missed_speak.append(i)
            else:
                status = "match"
            ro_info = {
                "status": status,
                "pred_silent": pred_silent,
                "pred_text": str(rollout_map[i].get("spoken_text") or ""),
                "latency_ms": rollout_map[i].get("latency_ms"),
            }

        timeline.append(
            {
                "chunk_index": i,
                "t_start_s": round(i * CHUNK_MS / 1000.0, 2),
                "t_end_s": round((i + 1) * CHUNK_MS / 1000.0, 2),
                "phase": phase,
                "decision_kind": "silent" if is_silent else ("speech_text" if spoken_text else "speech_cont"),
                "user_rms_db": rms_val,
                "spoken_text": spoken_text,
                "user_text": ch["input"].get("user_text"),
                "context_text": ch["input"].get("context_text"),
                "mind": mind_chunk_map.get(i, []),
                "rollout": ro_info,
                "background_actions": ch["output"].get("background_actions", []),
                "external_payloads": ch["input"].get("external_payloads", []),
            }
        )

    rollout_summary: Optional[Dict[str, Any]] = None
    if rollout_compared > 0:
        matches = rollout_compared - len(rollout_false_speak) - len(rollout_missed_speak)
        rollout_summary = {
            "arm_name": str((clip.rollout_overlay or {}).get("arm_name") or "rollout"),
            "compared_chunks": rollout_compared,
            "match_rate": round(matches / float(rollout_compared), 4),
            "false_speak_chunks": rollout_false_speak,
            "missed_speak_chunks": rollout_missed_speak,
        }

    return {
        "clip_id": clip.id,
        "primary_family": episode["family"],
        "specialist_group": qc["specialist_group"],
        "total_chunks": len(timeline),
        "silent_chunks": sum(1 for t in timeline if t["decision_kind"] == "silent"),
        "spoken_chunks": sum(1 for t in timeline if t["decision_kind"] != "silent"),
        "speech_text_chunks": sum(1 for t in timeline if t["decision_kind"] == "speech_text"),
        "rollout_summary": rollout_summary,
        "native_6_12_bursts": bursts,
        "timeline": timeline,
        "annotations": ann,
        "qc": qc,
    }


# ---------------------------------------------------------------------------
# Zero-leakage speaker/cluster-disjoint split assignment & dataset export
# ---------------------------------------------------------------------------

def assign_disjoint_splits(
    project: StudioProject,
    clips: Sequence[DuplexClip],
    *,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 20261218,
) -> Dict[str, str]:
    """Assign `clip_id -> split` (`train`/`val`/`test`) with zero speaker/cluster/topic leakage."""
    if not clips:
        return {}
    rec_map: Dict[str, SourceRecording] = {r.id: r for r in project.list_recordings()}

    # Union-Find over clip indices by shared cluster_id, user_speaker_id, normalized topic,
    # and non-backchannel assistant transcript to guarantee `audit_split_leakage` passes cleanly.
    n = len(clips)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    key_owner: Dict[str, int] = {}
    for idx, clip in enumerate(clips):
        rec = rec_map[clip.recording_id]
        keys = [
            f"cluster:{rec.cluster_id}",
            f"speaker:{rec.user_speaker_id}",
        ]
        norm_topic = _norm_zh(clip.topic or clip.title or clip.id)
        if norm_topic:
            keys.append(f"topic:{norm_topic}")
        for sp in clip.track_spans:
            nt = _norm_zh(sp.text)
            if not nt:
                continue
            if sp.track == "user":
                keys.append(f"utxt:{nt}")
            elif sp.text.strip() not in SZ.UNIVERSAL_BACKCHANNELS:
                keys.append(f"atxt:{nt}")
        # Also include concatenated assistant text (covers contiguous non-silent runs audited by SZ.audit_split_leakage)
        asst_concat = _norm_zh(
            "".join(
                sp.text
                for sp in sorted(clip.track_spans, key=lambda s: (s.start_ms, s.end_ms))
                if sp.track == "assistant" and sp.text.strip() not in SZ.UNIVERSAL_BACKCHANNELS
            )
        )
        if asst_concat:
            keys.append(f"atxt_run:{asst_concat}")
        # Include `user_text` events and `compacted_segments` summaries audited by SZ.audit_split_leakage
        for ev in clip.events:
            if ev.kind == "user_text":
                nt = _norm_zh(str(ev.payload.get("text", "")))
                if nt:
                    keys.append(f"utxt:{nt}")
        for seg in clip.compacted_segments:
            rendered = f"{seg.turns_summary} {seg.tool_summary}".strip()
            nc = _norm_zh(rendered)
            if nc:
                keys.append(f"cmp:{nc}")
            nt_s = _norm_zh(seg.turns_summary)
            if nt_s:
                keys.append(f"cmp_t:{nt_s}")
        for k in keys:
            if k in key_owner:
                union(idx, key_owner[k])
            else:
                key_owner[k] = idx

    components: Dict[int, List[int]] = {}
    for idx in range(n):
        components.setdefault(find(idx), []).append(idx)

    # Check manual locks per component
    comp_locks: Dict[int, Optional[str]] = {}
    for root_i, members in components.items():
        locks: Set[str] = set()
        for m in members:
            clip = clips[m]
            rec = rec_map[clip.recording_id]
            eff_lock = clip.locked_split or rec.locked_split
            if eff_lock:
                locks.add(eff_lock)
        if len(locks) > 1:
            clip_ids = [clips[m].id for m in members]
            raise SplitConflictError(
                f"同一说话人/会话组 ({', '.join(clip_ids)}) 被手动锁定到冲突的切分集：{sorted(locks)}"
            )
        comp_locks[root_i] = next(iter(locks)) if locks else None

    r_sum = sum(ratios)
    norm_ratios = tuple(r / r_sum for r in ratios) if r_sum > 0 else (0.8, 0.1, 0.1)
    targets = {
        "train": norm_ratios[0] * n,
        "val": norm_ratios[1] * n,
        "test": norm_ratios[2] * n,
    }
    counts = {"train": 0, "val": 0, "test": 0}
    assignment: Dict[str, str] = {}

    # Place locked components first
    unlocked: List[Tuple[int, List[int]]] = []
    for root_i, members in components.items():
        lock = comp_locks[root_i]
        if lock:
            counts[lock] += len(members)
            for m in members:
                assignment[clips[m].id] = lock
        else:
            unlocked.append((root_i, members))

    # Deterministic largest-first greedy fill honoring split target ratios
    unlocked.sort(
        key=lambda item: (
            -len(item[1]),
            _stable_seed(seed, clips[item[1][0]].id),
        )
    )
    for _, members in unlocked:
        # Prefer split with largest remaining deficit; break ties train > val > test
        best_split = max(
            SPLIT_NAMES,
            key=lambda s: (targets[s] - counts[s], 2 if s == "train" else (1 if s == "val" else 0)),
        )
        counts[best_split] += len(members)
        for m in members:
            assignment[clips[m].id] = best_split

    return assignment


def _render_export_audition_html(manifest: Dict[str, Any], episodes_preview: List[Dict[str, Any]]) -> str:
    data_json = json.dumps({"manifest": manifest, "episodes": episodes_preview}, ensure_ascii=False).replace(
        "</", "<\\/"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="color-scheme" content="light dark" />
<title>Duplex Studio 导出语料试听与校验报告</title>
<style>
  :root {{ color-scheme: light dark; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; }}
  body {{ margin: 0; padding: 24px; max-width: 1100px; margin-inline: auto; line-height: 1.55; }}
  .card {{ border: 1px solid color-mix(in srgb, currentColor 16%, transparent); border-radius: 12px; padding: 16px; margin-bottom: 14px; }}
  .row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; align-items: center; }}
  .pill {{ padding: 2px 9px; border-radius: 999px; font-size: 12px; border: 1px solid color-mix(in srgb, currentColor 20%, transparent); }}
  audio {{ width: 100%; height: 34px; }}
  .bursts {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; font-size: 12px; }}
  .burst {{ padding: 2px 6px; border-radius: 6px; background: color-mix(in srgb, currentColor 8%, transparent); }}
</style>
</head>
<body>
<h1>Duplex Studio 导出校验报告</h1>
<div id="summary" class="row"></div>
<div id="list"></div>
<script>
const DATA = {data_json};
const esc = s => String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
document.getElementById("summary").innerHTML = [
  `导出模式: ${{DATA.manifest.codec_mode}}`,
  `总片段: ${{DATA.episodes.length}}`,
  `防泄漏检查: ${{DATA.manifest.leakage_passed ? "PASS (0 violations)" : "FAIL"}}`,
  `train/val/test: ${{DATA.manifest.splits.train.episodes}} / ${{DATA.manifest.splits.val.episodes}} / ${{DATA.manifest.splits.test.episodes}}`
].map(t => `<span class="pill">${{esc(t)}}</span>`).join("");
document.getElementById("list").innerHTML = DATA.episodes.map(ep => `
  <section class="card">
    <div class="row">
      <strong>${{esc(ep.episode_id)}}</strong>
      <span class="pill">${{esc(ep.split)}}</span>
      <span class="pill">${{esc(ep.family)}}</span>
      <span class="pill">chunks: ${{ep.total_chunks}} (silent ${{ep.silent_chunks}} / spoken ${{ep.spoken_chunks}})</span>
      <span class="pill">speaker: ${{esc(ep.user_voice)}}</span>
    </div>
    <audio controls preload="metadata" src="${{esc(ep.mix_wav)}}"></audio>
    <div class="bursts">${{ep.bursts.map(b => `<span class="burst">#${{b.chunk_index}}@${{b.t_s}}s ${{esc(b.text)}}</span>`).join("") || "（全静默样本）"}}</div>
  </section>
`).join("");
</script>
</body>
</html>
"""


def export_dataset(
    project: StudioProject,
    out_dir: Union[str, Path],
    *,
    codec_mode: str = "smoke",
    include_drafts: bool = False,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 20261218,
    model_dir: Union[str, Path] = DEFAULT_LFM3_MODEL_DIR,
    device: str = "auto",
    progress_cb: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compile reviewed clips into a complete `lfm3-duplex-v1` dataset ready for `train_zh_duplex.py`."""
    if codec_mode not in ("smoke", "real"):
        raise ValueError(f"codec_mode must be 'smoke' or 'real', got {codec_mode!r}")

    all_clips = project.list_clips()
    eligible = [
        c
        for c in all_clips
        if (not c.ignored)
        and (c.review_status == "reviewed" or (include_drafts and c.review_status == "draft"))
    ]
    if not eligible:
        raise ValueError("没有可导出的已审校（reviewed）片段，请先完成至少一条片段的审校。")

    # Pre-check QC on every eligible clip so we report all blockers up front
    qc_failures: List[Dict[str, Any]] = []
    for clip in eligible:
        qc = evaluate_clip_qc(project, clip)
        if not qc["passed"]:
            qc_failures.append({"clip_id": clip.id, "title": clip.title, "blockers": qc["blockers"]})
    if qc_failures:
        raise CompilationBlockedError(
            qc_failures[0]["clip_id"],
            [b for f in qc_failures for b in f["blockers"]],
        )

    split_map = assign_disjoint_splits(project, eligible, ratios=ratios, seed=seed)

    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    audio_cache_dir = out / "audio_cache"
    audition_dir = out / "audition_wavs"
    audio_cache_dir.mkdir(parents=True, exist_ok=True)
    audition_dir.mkdir(parents=True, exist_ok=True)

    contract = C.DuplexContract.canonical()
    contract_path = contract.write_json_file(out / "contract.json")

    splits: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLIT_NAMES}
    episodes_preview: List[Dict[str, Any]] = []
    qc_reports: List[Dict[str, Any]] = []

    for idx, clip in enumerate(eligible):
        if cancel_check is not None and cancel_check():
            return {"cancelled": True, "completed_clips": idx, "total_clips": len(eligible)}
        if progress_cb is not None:
            progress_cb(idx, len(eligible), f"编译导出 ({idx + 1}/{len(eligible)}) {clip.title}…")
        split_name = split_map[clip.id]
        ep_id = f"{split_name}_{idx:04d}_{clip.id}"
        ep, qc = compile_clip_to_episode(
            project,
            clip,
            split=split_name,
            episode_id=ep_id,
            codec_mode=codec_mode,
            out_audio_cache_dir=audio_cache_dir,
            model_dir=model_dir,
            device=device,
            enforce_qc=True,
            contract=contract,
        )
        splits[split_name].append(ep)
        qc_reports.append(qc)

        # Write stereo audition mix for quick human spot-check
        u16, a24 = extract_clip_tracks(project, clip)
        left, right = mix_stereo_audition(u16, a24)
        mix_rel = f"audition_wavs/{ep_id}_mix.wav"
        write_wav_pcm16(out / mix_rel, [left, right], ASSISTANT_SAMPLE_RATE)

        bursts = [
            {
                "chunk_index": ch["chunk_index"],
                "t_s": round(ch["chunk_index"] * CHUNK_MS / 1000.0, 2),
                "text": ch["output"].get("spoken_text", ""),
            }
            for ch in ep["chunks"]
            if ch["output"]["audio"]["kind"] == "spoken" and ch["output"].get("spoken_text")
        ]
        silent_n = sum(1 for ch in ep["chunks"] if ch["output"]["audio"]["kind"] == "silent")
        episodes_preview.append(
            {
                "episode_id": ep_id,
                "split": split_name,
                "family": ep["family"],
                "user_voice": ep["user_voice"],
                "total_chunks": len(ep["chunks"]),
                "silent_chunks": silent_n,
                "spoken_chunks": len(ep["chunks"]) - silent_n,
                "mix_wav": mix_rel,
                "bursts": bursts,
            }
        )

    audit = SZ.audit_split_leakage(splits)
    audit_path = out / "leakage_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not audit["passed"]:
        raise RuntimeError(f"Split leakage audit failed: {json.dumps(audit, ensure_ascii=False)}")

    split_files: Dict[str, Dict[str, Any]] = {}
    family_counts: Dict[str, Dict[str, int]] = {}
    for split_name in SPLIT_NAMES:
        p = out / f"{split_name}.jsonl"
        lines = [json.dumps(ep, ensure_ascii=False) for ep in splits[split_name]]
        p.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        counts = {f: 0 for f in FAMILIES}
        total_ch = 0
        silent_ch = 0
        for ep in splits[split_name]:
            counts[ep["family"]] = counts.get(ep["family"], 0) + 1
            for ch in ep["chunks"]:
                total_ch += 1
                if ch["output"]["audio"]["kind"] == "silent":
                    silent_ch += 1
        family_counts[split_name] = counts
        split_files[split_name] = {
            "path": p.name,
            "episodes": len(splits[split_name]),
            "total_chunks": total_ch,
            "silent_chunks": silent_ch,
            "spoken_chunks": total_ch - silent_ch,
            "sha256": sha,
        }

    # Write Higgs MOPD/GRPO verifiable reward rubrics (`grpo_rubrics.jsonl`) alongside SFT splits
    rubric_lines: List[str] = []
    specialist_counts: Dict[str, int] = {}
    for split_name in SPLIT_NAMES:
        for ep in splits[split_name]:
            ann = ep.get("annotations", {})
            sg = str(ann.get("specialist_group") or "natural_conversation")
            specialist_counts[sg] = specialist_counts.get(sg, 0) + 1
            recall_kws = list(ann.get("required_fact_keywords") or [])
            for tr in ann.get("user_transcripts", []) or []:
                recall_kws.extend(tr.get("recall_keywords") or [])
            for p_entry in (ann.get("multi_events") or {}).get("partials", []) or []:
                recall_kws.extend(p_entry.get("keywords") or [])
            for f_entry in (ann.get("multi_events") or {}).get("finals", []) or []:
                recall_kws.extend(f_entry.get("keywords") or [])
            rubric = {
                "episode_id": ep["episode_id"],
                "source_clip_id": ep["source_clip_id"],
                "split": split_name,
                "family": ep["family"],
                "specialist_group": sg,
                "acoustic_scene": ann.get("acoustic_scene", "unknown"),
                "must_stay_silent_chunks": sorted(
                    set(ann.get("leading_silence_chunks", [])) | set(ann.get("side_talk_chunks", []))
                ),
                "user_backchannel_no_yield_chunks": list(ann.get("user_backchannel_chunks", [])),
                "barge_in_onset_chunk": ann.get("barge_in_onset_chunk"),
                "max_barge_in_yield_chunks": 2,
                "target_response_gap_ms": 200,
                "measured_mean_response_gap_ms": ann.get("mean_response_gap_ms"),
                "delegation_emit_chunks": [d["chunk"] for d in (ann.get("multi_events") or {}).get("delegations", [])],
                "max_async_dead_air_ms": 1500,
                "required_recall_keywords": sorted(set(k for k in recall_kws if k)),
                "mind_span_count": len(ann.get("mind_spans") or []),
            }
            rubric_lines.append(json.dumps(rubric, ensure_ascii=False))
    rubrics_path = out / "grpo_rubrics.jsonl"
    rubrics_path.write_text(("\n".join(rubric_lines) + "\n") if rubric_lines else "", encoding="utf-8")

    manifest: Dict[str, Any] = {
        "format": contract.format,
        "version": contract.version,
        "source_format": "lfm3-duplex-annotation-v1",
        "codec_mode": codec_mode,
        "text_pacing": "native_6_12",
        "causal_audio_only_user_input": True,
        "seed": int(seed),
        "chunk_ms": contract.chunk_ms,
        "contract_file": contract_path.name,
        "leakage_audit_file": audit_path.name,
        "grpo_rubrics_file": rubrics_path.name,
        "leakage_passed": bool(audit["passed"]),
        "families": list(FAMILIES),
        "specialist_counts": specialist_counts,
        "splits": split_files,
        "family_counts": family_counts,
        "out_dir": str(out),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "diagnostics.json").write_text(
        json.dumps({"qc_reports": qc_reports, "leakage_audit": audit}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "audition.html").write_text(
        _render_export_audition_html(manifest, episodes_preview), encoding="utf-8"
    )
    return manifest
