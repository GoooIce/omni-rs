"""Canonical `lfm3-duplex-annotation-v1` IR schema and atomic JSON sidecar repository.

Implements ADR-0018 three-layer separation:
  1. Immutable `SourceRecording` (shared `cluster_id` + speaker identities for leakage control)
  2. Editable `DuplexClip` (clip-relative `TrackSpan`s, `DuplexEvent`s, `CompactedHistoryItem`s)
  3. Compiled `lfm3-duplex-v1` 160 ms `DuplexChunk` datasets (produced by `compiler.py`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
DEFAULT_PROJECT_DIR = REPO_ROOT / "duplex-corpus"

ANNOTATION_FORMAT = "lfm3-duplex-annotation-v1"
ANNOTATION_VERSION = 1

CHANNEL_LAYOUTS: Tuple[str, ...] = ("stereo_lr", "paired_dual", "mono")
TRACK_NAMES: Tuple[str, ...] = ("user", "assistant")
TRACK_SPAN_KINDS: Dict[str, Tuple[str, ...]] = {
    "user": ("user_speech", "side_talk", "backchannel"),
    "assistant": ("speech", "backchannel", "proactive"),
}
MIND_SPAN_KINDS: Tuple[str, ...] = ("thinking", "replan", "tool_call", "delegate")
ACOUSTIC_SCENES: Tuple[str, ...] = (
    "unknown",
    "quiet_room",
    "indoor_ambience",
    "street_car",
    "multi_speaker_noise",
)
SPECIALIST_GROUPS: Tuple[str, ...] = (
    "natural_conversation",
    "interactive_timing",
    "dynamic_delegation",
    "task_completion",
)
EVENT_KINDS: Tuple[str, ...] = (
    "barge_in",
    "background_action",
    "external_payload",
    "user_text",
    "context_text",
)
REVIEW_STATUSES: Tuple[str, ...] = ("draft", "reviewed", "rejected")
SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test")
FAMILIES: Tuple[str, ...] = (
    "idle_wait",
    "open_qa",
    "barge_in",
    "backchannel",
    "side_talk",
    "async_delegation",
    "compaction_resume",
)
LEADING_NOISE_MODES: Tuple[str, ...] = ("none", "sampled_room_floor", "synthetic_room_floor")
OVERRIDE_KINDS: Tuple[str, ...] = ("wav_upload", "tts_breeze", "tts_lfm3")
STORAGE_MODES: Tuple[str, ...] = ("local", "stream_http")
DEFAULT_STREAM_URL = os.environ.get("DUPLEX_STREAM_URL", "http://192.168.1.145:8875").rstrip("/")


def is_remote_media_ref(ref: Optional[str]) -> bool:
    """Return True if a media reference is an HTTP(S) streaming URI rather than a project-relative path."""
    if not ref or not isinstance(ref, str):
        return False
    low = ref.strip().lower()
    return low.startswith("http://") or low.startswith("https://")


class AnnotationSchemaError(ValueError):
    """Raised when a `lfm3-duplex-annotation-v1` record violates schema invariants."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def make_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def sanitize_slug(text: str, fallback: str = "item") -> str:
    slug = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", text.strip()).strip("_")
    return slug[:48] if slug else fallback


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _require_non_neg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise AnnotationSchemaError(f"{name} must be a non-negative integer, got {val!r}")
    return val


@dataclass
class TextAnchor:
    """Manual timing pin locking `char_index` in an assistant span transcript to `offset_ms`."""

    char_index: int
    offset_ms: int

    def validate(self, *, text_len: Optional[int] = None, span_duration_ms: Optional[int] = None) -> None:
        _require_non_neg_int(self.char_index, "TextAnchor.char_index")
        _require_non_neg_int(self.offset_ms, "TextAnchor.offset_ms")
        if text_len is not None and self.char_index > text_len:
            raise AnnotationSchemaError(
                f"TextAnchor.char_index={self.char_index} exceeds text length {text_len}"
            )
        if span_duration_ms is not None and self.offset_ms > span_duration_ms:
            raise AnnotationSchemaError(
                f"TextAnchor.offset_ms={self.offset_ms} exceeds span duration {span_duration_ms} ms"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {"char_index": int(self.char_index), "offset_ms": int(self.offset_ms)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TextAnchor":
        return cls(char_index=int(data["char_index"]), offset_ms=int(data["offset_ms"]))


@dataclass
class AudioOverride:
    """Clean replacement WAV bound to an assistant `TrackSpan` (leaves source audio untouched)."""

    kind: str
    rel_path: str
    source_text: str = ""
    created_at: str = field(default_factory=utc_now_iso)

    def validate(self) -> None:
        if self.kind not in OVERRIDE_KINDS:
            raise AnnotationSchemaError(
                f"AudioOverride.kind must be one of {OVERRIDE_KINDS}, got {self.kind!r}"
            )
        if not isinstance(self.rel_path, str) or not self.rel_path.strip():
            raise AnnotationSchemaError("AudioOverride.rel_path must be non-empty")
        if ".." in Path(self.rel_path).parts:
            raise AnnotationSchemaError("AudioOverride.rel_path must not traverse parent directories")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "rel_path": self.rel_path,
            "source_text": self.source_text,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AudioOverride":
        return cls(
            kind=str(data["kind"]),
            rel_path=str(data["rel_path"]),
            source_text=str(data.get("source_text", "")),
            created_at=str(data.get("created_at", utc_now_iso())),
        )


@dataclass
class TrackSpan:
    """Continuous labeled vocal interval on either the user or assistant track."""

    id: str
    track: str
    kind: str
    start_ms: int
    end_ms: int
    text: str = ""
    anchors: List[TextAnchor] = field(default_factory=list)
    audio_override: Optional[AudioOverride] = None
    asr_draft: str = ""
    recall_keywords: List[str] = field(default_factory=list)

    @property
    def duration_ms(self) -> int:
        return max(0, int(self.end_ms) - int(self.start_ms))

    def validate(self, *, clip_duration_ms: Optional[int] = None) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise AnnotationSchemaError("TrackSpan.id must be non-empty")
        if self.track not in TRACK_NAMES:
            raise AnnotationSchemaError(
                f"TrackSpan.track must be one of {TRACK_NAMES}, got {self.track!r}"
            )
        allowed_kinds = TRACK_SPAN_KINDS[self.track]
        if self.kind not in allowed_kinds:
            raise AnnotationSchemaError(
                f"TrackSpan.kind={self.kind!r} invalid for track={self.track!r}; expected {allowed_kinds}"
            )
        _require_non_neg_int(self.start_ms, f"TrackSpan({self.id}).start_ms")
        _require_non_neg_int(self.end_ms, f"TrackSpan({self.id}).end_ms")
        if self.end_ms <= self.start_ms:
            raise AnnotationSchemaError(
                f"TrackSpan({self.id}) end_ms={self.end_ms} must exceed start_ms={self.start_ms}"
            )
        if clip_duration_ms is not None and self.end_ms > clip_duration_ms + 1:
            raise AnnotationSchemaError(
                f"TrackSpan({self.id}) end_ms={self.end_ms} exceeds clip duration {clip_duration_ms} ms"
            )
        for anchor in self.anchors:
            anchor.validate(text_len=len(self.text), span_duration_ms=self.duration_ms)
        if self.audio_override is not None:
            if self.track != "assistant":
                raise AnnotationSchemaError("audio_override is only supported on assistant spans")
            self.audio_override.validate()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id,
            "track": self.track,
            "kind": self.kind,
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "text": self.text,
            "anchors": [a.to_dict() for a in self.anchors],
            "asr_draft": self.asr_draft,
            "recall_keywords": [str(k).strip() for k in self.recall_keywords if str(k).strip()],
        }
        if self.audio_override is not None:
            out["audio_override"] = self.audio_override.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrackSpan":
        override_raw = data.get("audio_override")
        return cls(
            id=str(data.get("id") or make_id("sp")),
            track=str(data["track"]),
            kind=str(data["kind"]),
            start_ms=int(data["start_ms"]),
            end_ms=int(data["end_ms"]),
            text=str(data.get("text", "")),
            anchors=[TextAnchor.from_dict(a) for a in data.get("anchors", [])],
            audio_override=AudioOverride.from_dict(override_raw) if override_raw else None,
            asr_draft=str(data.get("asr_draft", "")),
            recall_keywords=[str(k).strip() for k in (data.get("recall_keywords") or []) if str(k).strip()],
        )


@dataclass
class MindSpan:
    """Multi-chunk streaming reasoning / replan / async tool-call span (`its mind` in Higgs Duplex)."""

    id: str
    kind: str
    start_ms: int
    end_ms: int
    content: str = ""
    task_id: str = ""
    target: str = ""

    @property
    def duration_ms(self) -> int:
        return max(0, int(self.end_ms) - int(self.start_ms))

    def validate(self, *, clip_duration_ms: Optional[int] = None) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise AnnotationSchemaError("MindSpan.id must be non-empty")
        if self.kind not in MIND_SPAN_KINDS:
            raise AnnotationSchemaError(
                f"MindSpan.kind must be one of {MIND_SPAN_KINDS}, got {self.kind!r}"
            )
        _require_non_neg_int(self.start_ms, f"MindSpan({self.id}).start_ms")
        _require_non_neg_int(self.end_ms, f"MindSpan({self.id}).end_ms")
        if self.end_ms <= self.start_ms:
            raise AnnotationSchemaError(
                f"MindSpan({self.id}) end_ms={self.end_ms} must exceed start_ms={self.start_ms}"
            )
        if clip_duration_ms is not None and self.end_ms > clip_duration_ms + 1:
            raise AnnotationSchemaError(
                f"MindSpan({self.id}) end_ms={self.end_ms} exceeds clip duration {clip_duration_ms} ms"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "content": self.content,
            "task_id": self.task_id,
            "target": self.target,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MindSpan":
        return cls(
            id=str(data.get("id") or make_id("mind")),
            kind=str(data["kind"]),
            start_ms=int(data["start_ms"]),
            end_ms=int(data["end_ms"]),
            content=str(data.get("content", "")),
            task_id=str(data.get("task_id", "")),
            target=str(data.get("target", "")),
        )


@dataclass
class DuplexEvent:
    """Timestamped interaction or control point on a duplex clip timeline."""

    id: str
    kind: str
    time_ms: int
    end_ms: Optional[int] = None
    payload: Dict[str, Any] = field(default_factory=dict)

    def validate(self, *, clip_duration_ms: Optional[int] = None) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise AnnotationSchemaError("DuplexEvent.id must be non-empty")
        if self.kind not in EVENT_KINDS:
            raise AnnotationSchemaError(
                f"DuplexEvent.kind must be one of {EVENT_KINDS}, got {self.kind!r}"
            )
        _require_non_neg_int(self.time_ms, f"DuplexEvent({self.id}).time_ms")
        if clip_duration_ms is not None and self.time_ms > clip_duration_ms + 1:
            raise AnnotationSchemaError(
                f"DuplexEvent({self.id}).time_ms={self.time_ms} exceeds clip duration {clip_duration_ms} ms"
            )
        if self.end_ms is not None:
            _require_non_neg_int(self.end_ms, f"DuplexEvent({self.id}).end_ms")
            if self.end_ms < self.time_ms:
                raise AnnotationSchemaError(
                    f"DuplexEvent({self.id}).end_ms={self.end_ms} must be >= time_ms={self.time_ms}"
                )
        if not isinstance(self.payload, dict):
            raise AnnotationSchemaError(f"DuplexEvent({self.id}).payload must be a dict")

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "time_ms": int(self.time_ms),
            "payload": self.payload,
        }
        if self.end_ms is not None:
            out["end_ms"] = int(self.end_ms)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DuplexEvent":
        end_val = data.get("end_ms")
        return cls(
            id=str(data.get("id") or make_id("ev")),
            kind=str(data["kind"]),
            time_ms=int(data["time_ms"]),
            end_ms=int(end_val) if end_val is not None else None,
            payload=dict(data.get("payload") or {}),
        )


@dataclass
class CompactedHistoryItem:
    """Clip-level prior history folded into a `CompactedSegment` summary prefix."""

    id: str
    start_chunk: int
    end_chunk: int
    turns_summary: str
    tool_summary: str = ""
    pending_tasks: List[str] = field(default_factory=list)
    required_recall_keywords: List[str] = field(default_factory=list)

    def validate(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise AnnotationSchemaError("CompactedHistoryItem.id must be non-empty")
        _require_non_neg_int(self.start_chunk, "CompactedHistoryItem.start_chunk")
        _require_non_neg_int(self.end_chunk, "CompactedHistoryItem.end_chunk")
        if self.end_chunk < self.start_chunk:
            raise AnnotationSchemaError(
                f"CompactedHistoryItem end_chunk={self.end_chunk} < start_chunk={self.start_chunk}"
            )
        if not self.turns_summary.strip() and not self.tool_summary.strip() and not self.pending_tasks:
            raise AnnotationSchemaError(
                "CompactedHistoryItem must provide non-empty turns_summary, tool_summary, or pending_tasks"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "start_chunk": int(self.start_chunk),
            "end_chunk": int(self.end_chunk),
            "turns_summary": self.turns_summary,
            "tool_summary": self.tool_summary,
            "pending_tasks": [str(x).strip() for x in self.pending_tasks if str(x).strip()],
            "required_recall_keywords": [
                str(x).strip() for x in self.required_recall_keywords if str(x).strip()
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CompactedHistoryItem":
        return cls(
            id=str(data.get("id") or make_id("cmp")),
            start_chunk=int(data.get("start_chunk", 0)),
            end_chunk=int(data.get("end_chunk", 120)),
            turns_summary=str(data.get("turns_summary", "")),
            tool_summary=str(data.get("tool_summary", "")),
            pending_tasks=[str(x).strip() for x in (data.get("pending_tasks") or []) if str(x).strip()],
            required_recall_keywords=[
                str(x).strip() for x in (data.get("required_recall_keywords") or []) if str(x).strip()
            ],
        )


@dataclass
class SourceRecording:
    """Immutable imported audio asset carrying cluster and speaker identity."""

    id: str
    name: str
    channel_layout: str
    primary_rel_path: str
    sample_rate: int
    channels: int
    duration_ms: int
    sha256: str
    cluster_id: str
    user_speaker_id: str
    assistant_speaker_id: str = "assistant_default"
    assistant_rel_path: Optional[str] = None
    assistant_ref_rel_path: Optional[str] = None
    storage_mode: str = "local"
    stream_source_id: Optional[str] = None
    user_channel: int = 0
    assistant_channel: int = 1
    side_channels: List[int] = field(default_factory=list)
    acoustic_scene: str = "unknown"
    noise_floor_dbfs: Optional[float] = None
    snr_db: Optional[float] = None
    swap_channels: bool = False
    locked_split: Optional[str] = None
    notes: str = ""
    created_at: str = field(default_factory=utc_now_iso)

    def validate(self) -> None:
        if not self.id.strip():
            raise AnnotationSchemaError("SourceRecording.id must be non-empty")
        if self.channel_layout not in CHANNEL_LAYOUTS:
            raise AnnotationSchemaError(
                f"SourceRecording.channel_layout must be one of {CHANNEL_LAYOUTS}, got {self.channel_layout!r}"
            )
        if not self.primary_rel_path.strip():
            raise AnnotationSchemaError("SourceRecording.primary_rel_path must be non-empty")
        if is_remote_media_ref(self.primary_rel_path):
            self.storage_mode = "stream_http"
        if self.storage_mode not in STORAGE_MODES:
            raise AnnotationSchemaError(
                f"SourceRecording.storage_mode must be one of {STORAGE_MODES}, got {self.storage_mode!r}"
            )
        if self.channel_layout == "paired_dual" and not (self.assistant_rel_path or "").strip():
            raise AnnotationSchemaError("paired_dual recording requires assistant_rel_path")
        if self.channel_layout == "stereo_lr" and self.channels < 2:
            raise AnnotationSchemaError(
                f"stereo_lr recording requires >= 2 channels, got {self.channels}"
            )
        if self.sample_rate <= 0 or self.duration_ms <= 0:
            raise AnnotationSchemaError("SourceRecording must have positive sample_rate and duration_ms")
        if not self.cluster_id.strip():
            raise AnnotationSchemaError("SourceRecording.cluster_id must be non-empty")
        if not self.user_speaker_id.strip():
            raise AnnotationSchemaError("SourceRecording.user_speaker_id must be non-empty")
        if self.locked_split is not None and self.locked_split not in SPLIT_NAMES:
            raise AnnotationSchemaError(
                f"SourceRecording.locked_split must be None or in {SPLIT_NAMES}, got {self.locked_split!r}"
            )
        if self.acoustic_scene not in ACOUSTIC_SCENES:
            raise AnnotationSchemaError(
                f"SourceRecording.acoustic_scene must be one of {ACOUSTIC_SCENES}, got {self.acoustic_scene!r}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": ANNOTATION_FORMAT,
            "version": ANNOTATION_VERSION,
            "id": self.id,
            "name": self.name,
            "channel_layout": self.channel_layout,
            "primary_rel_path": self.primary_rel_path,
            "assistant_rel_path": self.assistant_rel_path,
            "assistant_ref_rel_path": self.assistant_ref_rel_path,
            "storage_mode": self.storage_mode,
            "stream_source_id": self.stream_source_id,
            "user_channel": int(self.user_channel),
            "assistant_channel": int(self.assistant_channel),
            "side_channels": [int(c) for c in self.side_channels],
            "acoustic_scene": self.acoustic_scene,
            "noise_floor_dbfs": round(float(self.noise_floor_dbfs), 1) if self.noise_floor_dbfs is not None else None,
            "snr_db": round(float(self.snr_db), 1) if self.snr_db is not None else None,
            "swap_channels": bool(self.swap_channels),
            "sample_rate": int(self.sample_rate),
            "channels": int(self.channels),
            "duration_ms": int(self.duration_ms),
            "sha256": self.sha256,
            "cluster_id": self.cluster_id,
            "user_speaker_id": self.user_speaker_id,
            "assistant_speaker_id": self.assistant_speaker_id,
            "locked_split": self.locked_split,
            "notes": self.notes,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SourceRecording":
        nf = data.get("noise_floor_dbfs")
        snr = data.get("snr_db")
        rec = cls(
            id=str(data["id"]),
            name=str(data["name"]),
            channel_layout=str(data["channel_layout"]),
            primary_rel_path=str(data["primary_rel_path"]),
            assistant_rel_path=data.get("assistant_rel_path"),
            assistant_ref_rel_path=data.get("assistant_ref_rel_path") or None,
            storage_mode=str(
                data.get("storage_mode")
                or ("stream_http" if is_remote_media_ref(str(data["primary_rel_path"])) else "local")
            ),
            stream_source_id=data.get("stream_source_id") or None,
            user_channel=int(data.get("user_channel", 0)),
            assistant_channel=int(data.get("assistant_channel", 1)),
            side_channels=[int(c) for c in (data.get("side_channels") or [])],
            acoustic_scene=str(data.get("acoustic_scene") or "unknown"),
            noise_floor_dbfs=float(nf) if nf is not None else None,
            snr_db=float(snr) if snr is not None else None,
            swap_channels=bool(data.get("swap_channels", False)),
            sample_rate=int(data["sample_rate"]),
            channels=int(data["channels"]),
            duration_ms=int(data["duration_ms"]),
            sha256=str(data["sha256"]),
            cluster_id=str(data["cluster_id"]),
            user_speaker_id=str(data["user_speaker_id"]),
            assistant_speaker_id=str(data.get("assistant_speaker_id", "assistant_default")),
            locked_split=data.get("locked_split") or None,
            notes=str(data.get("notes", "")),
            created_at=str(data.get("created_at", utc_now_iso())),
        )
        rec.validate()
        return rec


@dataclass
class DuplexClip:
    """Bounded, reviewable clip sliced from a `SourceRecording` in `lfm3-duplex-annotation-v1`."""

    id: str
    title: str
    recording_id: str
    source_start_ms: int
    source_end_ms: int
    leading_noise_prepend_ms: int = 0
    leading_noise_mode: str = "none"
    review_status: str = "draft"
    ignored: bool = False
    revision_id: str = ""
    last_actor: str = "human"
    locked_split: Optional[str] = None
    topic: str = ""
    primary_family_override: Optional[str] = None
    specialist_group: Optional[str] = None
    user_gain_db: float = 0.0
    assistant_gain_db: float = 0.0
    mute_assistant_outside_spans: bool = True
    track_spans: List[TrackSpan] = field(default_factory=list)
    mind_spans: List[MindSpan] = field(default_factory=list)
    events: List[DuplexEvent] = field(default_factory=list)
    compacted_segments: List[CompactedHistoryItem] = field(default_factory=list)
    rollout_overlay: Optional[Dict[str, Any]] = None
    d1_score: Optional[Dict[str, Any]] = None
    notes: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @property
    def source_duration_ms(self) -> int:
        return max(0, int(self.source_end_ms) - int(self.source_start_ms))

    @property
    def effective_duration_ms(self) -> int:
        return int(self.leading_noise_prepend_ms) + self.source_duration_ms

    def shift_timeline(self, delta_ms: int) -> None:
        """Shift every clip-relative span and event by `delta_ms` (used when extending clip head)."""
        if delta_ms == 0:
            return
        for sp in self.track_spans:
            sp.start_ms = max(0, int(sp.start_ms) + delta_ms)
            sp.end_ms = max(sp.start_ms + 1, int(sp.end_ms) + delta_ms)
        for ms in self.mind_spans:
            ms.start_ms = max(0, int(ms.start_ms) + delta_ms)
            ms.end_ms = max(ms.start_ms + 1, int(ms.end_ms) + delta_ms)
        for ev in self.events:
            ev.time_ms = max(0, int(ev.time_ms) + delta_ms)
            if ev.end_ms is not None:
                ev.end_ms = max(ev.time_ms, int(ev.end_ms) + delta_ms)
            if ev.kind == "barge_in" and ev.payload.get("pivot_start_ms") is not None:
                ev.payload["pivot_start_ms"] = max(0, int(ev.payload["pivot_start_ms"]) + delta_ms)

    def validate(self, *, recording: Optional[SourceRecording] = None) -> None:
        if not self.id.strip():
            raise AnnotationSchemaError("DuplexClip.id must be non-empty")
        if not self.recording_id.strip():
            raise AnnotationSchemaError("DuplexClip.recording_id must be non-empty")
        _require_non_neg_int(self.source_start_ms, "DuplexClip.source_start_ms")
        _require_non_neg_int(self.source_end_ms, "DuplexClip.source_end_ms")
        if self.source_end_ms <= self.source_start_ms:
            raise AnnotationSchemaError(
                f"DuplexClip({self.id}) source_end_ms={self.source_end_ms} must exceed source_start_ms={self.source_start_ms}"
            )
        if recording is not None and self.source_end_ms > recording.duration_ms + 1:
            raise AnnotationSchemaError(
                f"DuplexClip({self.id}) source_end_ms={self.source_end_ms} exceeds recording duration {recording.duration_ms} ms"
            )
        _require_non_neg_int(self.leading_noise_prepend_ms, "DuplexClip.leading_noise_prepend_ms")
        if self.leading_noise_mode not in LEADING_NOISE_MODES:
            raise AnnotationSchemaError(
                f"DuplexClip.leading_noise_mode must be one of {LEADING_NOISE_MODES}, got {self.leading_noise_mode!r}"
            )
        if self.leading_noise_prepend_ms == 0 and self.leading_noise_mode != "none":
            self.leading_noise_mode = "none"
        if self.review_status not in REVIEW_STATUSES:
            raise AnnotationSchemaError(
                f"DuplexClip.review_status must be one of {REVIEW_STATUSES}, got {self.review_status!r}"
            )
        if self.locked_split is not None and self.locked_split not in SPLIT_NAMES:
            raise AnnotationSchemaError(
                f"DuplexClip.locked_split must be None or in {SPLIT_NAMES}, got {self.locked_split!r}"
            )
        if self.primary_family_override is not None and self.primary_family_override not in FAMILIES:
            raise AnnotationSchemaError(
                f"DuplexClip.primary_family_override must be None or in {FAMILIES}, "
                f"got {self.primary_family_override!r}"
            )
        if self.specialist_group is not None and self.specialist_group not in SPECIALIST_GROUPS:
            raise AnnotationSchemaError(
                f"DuplexClip.specialist_group must be None or in {SPECIALIST_GROUPS}, "
                f"got {self.specialist_group!r}"
            )
        eff = self.effective_duration_ms
        seen_spans = set()
        for sp in self.track_spans:
            if sp.id in seen_spans:
                raise AnnotationSchemaError(f"Duplicate TrackSpan id {sp.id!r}")
            seen_spans.add(sp.id)
            sp.validate(clip_duration_ms=eff)
        seen_mind = set()
        for ms in self.mind_spans:
            if ms.id in seen_mind:
                raise AnnotationSchemaError(f"Duplicate MindSpan id {ms.id!r}")
            seen_mind.add(ms.id)
            ms.validate(clip_duration_ms=eff)
        seen_events = set()
        for ev in self.events:
            if ev.id in seen_events:
                raise AnnotationSchemaError(f"Duplicate DuplexEvent id {ev.id!r}")
            seen_events.add(ev.id)
            ev.validate(clip_duration_ms=eff)
        for seg in self.compacted_segments:
            seg.validate()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "format": ANNOTATION_FORMAT,
            "version": ANNOTATION_VERSION,
            "id": self.id,
            "title": self.title,
            "recording_id": self.recording_id,
            "source_start_ms": int(self.source_start_ms),
            "source_end_ms": int(self.source_end_ms),
            "leading_noise_prepend_ms": int(self.leading_noise_prepend_ms),
            "leading_noise_mode": self.leading_noise_mode,
            "effective_duration_ms": self.effective_duration_ms,
            "review_status": self.review_status,
            "ignored": bool(self.ignored),
            "revision_id": self.revision_id,
            "last_actor": self.last_actor,
            "locked_split": self.locked_split,
            "topic": self.topic,
            "primary_family_override": self.primary_family_override,
            "specialist_group": self.specialist_group,
            "user_gain_db": round(float(self.user_gain_db), 2),
            "assistant_gain_db": round(float(self.assistant_gain_db), 2),
            "mute_assistant_outside_spans": bool(self.mute_assistant_outside_spans),
            "track_spans": [s.to_dict() for s in sorted(self.track_spans, key=lambda x: (x.track, x.start_ms, x.end_ms))],
            "mind_spans": [m.to_dict() for m in sorted(self.mind_spans, key=lambda x: (x.start_ms, x.end_ms, x.id))],
            "events": [e.to_dict() for e in sorted(self.events, key=lambda x: (x.time_ms, x.kind, x.id))],
            "compacted_segments": [c.to_dict() for c in self.compacted_segments],
            "notes": self.notes,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if self.rollout_overlay is not None:
            out["rollout_overlay"] = self.rollout_overlay
        if self.d1_score is not None:
            out["d1_score"] = self.d1_score
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DuplexClip":
        clip = cls(
            id=str(data["id"]),
            title=str(data.get("title") or data["id"]),
            recording_id=str(data["recording_id"]),
            source_start_ms=int(data["source_start_ms"]),
            source_end_ms=int(data["source_end_ms"]),
            leading_noise_prepend_ms=int(data.get("leading_noise_prepend_ms", 0)),
            leading_noise_mode=str(data.get("leading_noise_mode", "none")),
            review_status=str(data.get("review_status", "draft")),
            ignored=bool(data.get("ignored", False)),
            revision_id=str(data.get("revision_id", "")),
            last_actor=str(data.get("last_actor", "human")),
            locked_split=data.get("locked_split") or None,
            topic=str(data.get("topic", "")),
            primary_family_override=data.get("primary_family_override") or None,
            specialist_group=data.get("specialist_group") or None,
            user_gain_db=float(data.get("user_gain_db", 0.0)),
            assistant_gain_db=float(data.get("assistant_gain_db", 0.0)),
            mute_assistant_outside_spans=bool(data.get("mute_assistant_outside_spans", True)),
            track_spans=[TrackSpan.from_dict(s) for s in data.get("track_spans", [])],
            mind_spans=[MindSpan.from_dict(m) for m in data.get("mind_spans", [])],
            events=[DuplexEvent.from_dict(e) for e in data.get("events", [])],
            compacted_segments=[CompactedHistoryItem.from_dict(c) for c in data.get("compacted_segments", [])],
            rollout_overlay=data.get("rollout_overlay") if isinstance(data.get("rollout_overlay"), dict) else None,
            d1_score=data.get("d1_score") if isinstance(data.get("d1_score"), dict) else None,
            notes=str(data.get("notes", "")),
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
        )
        clip.validate()
        return clip


class StudioProject:
    """Directory-backed repository of immutable recordings, editable clip sidecars, and exports."""

    def __init__(self, root: Union[str, Path]) -> None:
        self.root = Path(root).expanduser().resolve()
        self.raw_audio_dir = self.root / "raw_audio"
        self.recordings_dir = self.root / "recordings"
        self.clips_dir = self.root / "clips"
        self.revisions_dir = self.root / "revisions"
        self.jobs_dir = self.root / "jobs"
        self.overrides_dir = self.root / "overrides"
        self.exports_dir = self.root / "exports"
        self.stream_cache_dir = self.root / "_stream_cache"
        self.meta_path = self.root / "project.json"
        self.guidelines_path = self.root / "GUIDELINES.md"
        self._io_lock = threading.RLock()
        self._ensure_layout()

    def _ensure_layout(self) -> None:
        for d in (
            self.root,
            self.raw_audio_dir,
            self.recordings_dir,
            self.clips_dir,
            self.revisions_dir,
            self.jobs_dir,
            self.overrides_dir,
            self.exports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        if not self.meta_path.is_file():
            atomic_write_json(
                self.meta_path,
                {
                    "format": ANNOTATION_FORMAT,
                    "version": ANNOTATION_VERSION,
                    "name": self.root.name,
                    "created_at": utc_now_iso(),
                    "default_split_ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
                    "qc_thresholds": {
                        "min_leading_silence_ms": 1000,
                        "internal_pause_warn_ms": 480,
                        "barge_in_yield_warn_ms": 320,
                    },
                },
            )

    def read_meta(self) -> Dict[str, Any]:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def get_stream_url(self) -> str:
        meta = self.read_meta()
        raw = str(meta.get("stream_url") or DEFAULT_STREAM_URL).strip()
        return raw.rstrip("/")

    def set_stream_url(self, url: str) -> str:
        clean = str(url or "").strip().rstrip("/")
        if clean and not is_remote_media_ref(clean):
            raise AnnotationSchemaError(f"Invalid stream_url (must start with http:// or https://): {url!r}")
        with self._io_lock:
            meta = self.read_meta()
            meta["stream_url"] = clean
            atomic_write_json(self.meta_path, meta)
        return clean

    def resolve_rel_path(self, rel_path: str) -> Path:
        candidate = (self.root / rel_path).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise AnnotationSchemaError(f"Path escapes project root: {rel_path!r}") from exc
        return candidate

    @staticmethod
    def _validate_entity_id(entity_id: str, label: str) -> str:
        eid = str(entity_id or "").strip()
        if not eid or "/" in eid or "\\" in eid or ".." in eid or "\x00" in eid:
            raise AnnotationSchemaError(f"Invalid {label}: {entity_id!r}")
        return eid

    def recording_path(self, recording_id: str) -> Path:
        return self.recordings_dir / f"{self._validate_entity_id(recording_id, 'recording_id')}.json"

    def clip_path(self, clip_id: str) -> Path:
        return self.clips_dir / f"{self._validate_entity_id(clip_id, 'clip_id')}.json"

    def revision_log_path(self, clip_id: str) -> Path:
        return self.revisions_dir / f"{self._validate_entity_id(clip_id, 'clip_id')}.jsonl"

    def list_recordings(self) -> List[SourceRecording]:
        recs: List[SourceRecording] = []
        for p in sorted(self.recordings_dir.glob("*.json")):
            recs.append(SourceRecording.from_dict(json.loads(p.read_text(encoding="utf-8"))))
        recs.sort(key=lambda r: (r.created_at, r.id))
        return recs

    def get_recording(self, recording_id: str) -> SourceRecording:
        p = self.recording_path(recording_id)
        if not p.is_file():
            raise KeyError(f"SourceRecording not found: {recording_id}")
        return SourceRecording.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def save_recording(self, rec: SourceRecording) -> SourceRecording:
        rec.validate()
        atomic_write_json(self.recording_path(rec.id), rec.to_dict())
        return rec

    def delete_recording(self, recording_id: str, *, delete_clips: bool = False) -> None:
        clips = [c for c in self.list_clips() if c.recording_id == recording_id]
        if clips and not delete_clips:
            raise AnnotationSchemaError(
                f"Cannot delete recording {recording_id} while {len(clips)} clip(s) reference it"
            )
        for c in clips:
            self.delete_clip(c.id)
        p = self.recording_path(recording_id)
        if p.is_file():
            p.unlink()

    def list_clips(self, *, recording_id: Optional[str] = None) -> List[DuplexClip]:
        clips: List[DuplexClip] = []
        for p in sorted(self.clips_dir.glob("*.json")):
            c = DuplexClip.from_dict(json.loads(p.read_text(encoding="utf-8")))
            if recording_id is None or c.recording_id == recording_id:
                clips.append(c)
        clips.sort(key=lambda c: (c.recording_id, c.source_start_ms, c.created_at, c.id))
        return clips

    def get_clip(self, clip_id: str) -> DuplexClip:
        p = self.clip_path(clip_id)
        if not p.is_file():
            raise KeyError(f"DuplexClip not found: {clip_id}")
        return DuplexClip.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def _clip_content_hash(self, clip: DuplexClip) -> str:
        d = clip.to_dict()
        for k in ("updated_at", "created_at", "revision_id", "last_actor", "d1_score"):
            d.pop(k, None)
        blob = json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def _read_revision_rows(self, clip_id: str) -> List[Dict[str, Any]]:
        p = self.revision_log_path(clip_id)
        if not p.is_file():
            return []
        rows: List[Dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
        return rows

    def list_clip_revisions(self, clip_id: str, *, include_snapshots: bool = False) -> List[Dict[str, Any]]:
        rows = self._read_revision_rows(clip_id)
        latest_id = rows[-1]["rev_id"] if rows else None
        out: List[Dict[str, Any]] = []
        for row in reversed(rows):
            item = {
                "rev_id": row["rev_id"],
                "seq": row["seq"],
                "actor": row["actor"],
                "reason": row["reason"],
                "created_at": row["created_at"],
                "supersedes_rev_id": row.get("supersedes_rev_id"),
                "review_status": row["review_status"],
                "ignored": bool(row.get("ignored", False)),
                "span_count": row.get("span_count", 0),
                "event_count": row.get("event_count", 0),
                "content_sha": row.get("content_sha", ""),
                "is_active": row["rev_id"] == latest_id,
                "superseded": row["rev_id"] != latest_id,
            }
            if include_snapshots:
                item["snapshot"] = row.get("snapshot")
            out.append(item)
        return out

    def restore_clip_revision(self, clip_id: str, rev_id: str, *, actor: str = "human:restore") -> DuplexClip:
        with self._io_lock:
            rows = self._read_revision_rows(clip_id)
            target = next((r for r in rows if r["rev_id"] == rev_id), None)
            if target is None or not target.get("snapshot"):
                raise KeyError(f"Revision {rev_id!r} not found for clip {clip_id!r}")
            restored = DuplexClip.from_dict(dict(target["snapshot"]))
            return self.save_clip(restored, actor=actor, reason=f"restore:{rev_id}", force_revision=True)

    def compute_clip_agent_diff(self, clip_id: str) -> Dict[str, Any]:
        """Compare the latest bulk `agent:vad_*` baseline against the active revision (Ellf provenance telemetry)."""
        rows = self._read_revision_rows(clip_id)
        if not rows:
            return {"has_agent_draft": False}
        bulk_agent_rows = [
            r for r in rows if str(r.get("actor", "")) in ("agent:vad_r2t2", "agent:vad_only", "agent:asr_fill")
        ]
        agent_rows = bulk_agent_rows or [r for r in rows if str(r.get("actor", "")).startswith("agent:")]
        if not agent_rows:
            return {"has_agent_draft": False}
        agent_rev = agent_rows[-1]
        active_rev = rows[-1]
        a_snap = agent_rev.get("snapshot") or {}
        a_spans = a_snap.get("track_spans") or []
        a_text = "".join(str(s.get("text", "")) for s in a_spans if s.get("track") == "assistant")
        has_agent_text = bool(a_text.strip()) or str(agent_rev.get("actor", "")) in ("agent:vad_r2t2", "agent:asr_fill")
        human_ever_edited = any(
            str(r.get("actor", "")).startswith(("human", "quick_fix"))
            for r in rows[rows.index(agent_rev) + 1 :]
        )
        if active_rev["rev_id"] == agent_rev["rev_id"] or (
            not human_ever_edited and str(active_rev.get("actor", "")).startswith("agent:")
        ):
            return {
                "has_agent_draft": True,
                "agent_rev_id": agent_rev["rev_id"],
                "agent_actor": agent_rev["actor"],
                "human_edited": False,
                "span_count_delta": 0,
                "text_char_edit_rate": 0.0 if has_agent_text else None,
                "boundary_shift_ms_mean": 0.0,
            }
        h_snap = active_rev.get("snapshot") or {}
        h_spans = h_snap.get("track_spans") or []
        h_text = "".join(str(s.get("text", "")) for s in h_spans if s.get("track") == "assistant")

        # Levenshtein edit distance normalized by reference length
        def _cer(ref: str, hyp: str) -> float:
            if not ref and not hyp:
                return 0.0
            if not ref:
                return 1.0
            m, n = len(ref), len(hyp)
            prev = list(range(n + 1))
            for i in range(1, m + 1):
                curr = [i] + [0] * n
                rc = ref[i - 1]
                for j in range(1, n + 1):
                    curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if rc == hyp[j - 1] else 1))
                prev = curr
            return round(prev[n] / float(m), 4)

        a_by_id = {s["id"]: s for s in a_spans if "id" in s}
        shifts: List[int] = []
        for hs in h_spans:
            asp = a_by_id.get(hs.get("id"))
            if asp:
                shifts.append(abs(int(hs["start_ms"]) - int(asp["start_ms"])))
                shifts.append(abs(int(hs["end_ms"]) - int(asp["end_ms"])))

        return {
            "has_agent_draft": True,
            "agent_rev_id": agent_rev["rev_id"],
            "agent_actor": agent_rev["actor"],
            "active_rev_id": active_rev["rev_id"],
            "active_actor": active_rev["actor"],
            "human_edited": True,
            "span_count_delta": len(h_spans) - len(a_spans),
            "text_char_edit_rate": _cer(h_text, a_text) if has_agent_text else None,
            "boundary_shift_ms_mean": round(sum(shifts) / float(len(shifts)), 1) if shifts else 0.0,
        }

    def save_clip(
        self,
        clip: DuplexClip,
        *,
        actor: str = "human",
        reason: str = "edit",
        record_revision: bool = True,
        force_revision: bool = False,
    ) -> DuplexClip:
        with self._io_lock:
            rec = self.get_recording(clip.recording_id)
            clip.updated_at = utc_now_iso()
            clip.validate(recording=rec)

            if record_revision:
                rows = self._read_revision_rows(clip.id)
                content_sha = self._clip_content_hash(clip)
                last_row = rows[-1] if rows else None
                changed = (
                    force_revision
                    or last_row is None
                    or last_row.get("content_sha") != content_sha
                    or last_row.get("actor") != actor
                )
                if changed:
                    seq = (int(last_row["seq"]) + 1) if last_row else 1
                    rev_id = f"rev_{seq:04d}_{uuid.uuid4().hex[:6]}"
                    clip.revision_id = rev_id
                    clip.last_actor = actor
                    rev_record = {
                        "rev_id": rev_id,
                        "seq": seq,
                        "clip_id": clip.id,
                        "actor": actor,
                        "reason": reason,
                        "created_at": clip.updated_at,
                        "supersedes_rev_id": last_row["rev_id"] if last_row else None,
                        "review_status": clip.review_status,
                        "ignored": bool(clip.ignored),
                        "span_count": len(clip.track_spans),
                        "event_count": len(clip.events),
                        "content_sha": content_sha,
                        "snapshot": clip.to_dict(),
                    }
                    log_path = self.revision_log_path(clip.id)
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rev_record, ensure_ascii=False) + "\n")
                elif last_row is not None:
                    clip.revision_id = str(last_row["rev_id"])
                    clip.last_actor = str(last_row["actor"])

            atomic_write_json(self.clip_path(clip.id), clip.to_dict())
            return clip

    def save_clip_d1_score(
        self,
        clip_id: str,
        d1_score: Optional[Dict[str, Any]],
    ) -> DuplexClip:
        """Persist advisory `d1_score` on disk without mutating revision history or concurrent edits."""
        with self._io_lock:
            fresh = self.get_clip(clip_id)
            fresh.d1_score = d1_score
            atomic_write_json(self.clip_path(fresh.id), fresh.to_dict())
            return fresh

    def delete_clip(self, clip_id: str) -> None:
        p = self.clip_path(clip_id)
        if p.is_file():
            p.unlink()

    def store_override_wav(self, clip_id: str, span_id: str, src_wav: Path, *, suffix: str = ".wav") -> str:
        dst_name = f"{sanitize_slug(clip_id)}_{sanitize_slug(span_id)}_{uuid.uuid4().hex[:6]}{suffix}"
        dst = self.overrides_dir / dst_name
        shutil.copy2(src_wav, dst)
        return str(dst.relative_to(self.root).as_posix())

    def summary(self) -> Dict[str, Any]:
        recs = self.list_recordings()
        clips = self.list_clips()
        status_counts = {s: 0 for s in REVIEW_STATUSES}
        ignored_count = 0
        for c in clips:
            if c.ignored:
                ignored_count += 1
            else:
                status_counts[c.review_status] = status_counts.get(c.review_status, 0) + 1
        return {
            "project_dir": str(self.root),
            "format": ANNOTATION_FORMAT,
            "version": ANNOTATION_VERSION,
            "recordings_count": len(recs),
            "clips_count": len(clips),
            "ignored_count": ignored_count,
            "review_counts": status_counts,
            "exports": sorted(
                [p.name for p in self.exports_dir.iterdir() if p.is_dir() and (p / "manifest.json").is_file()]
            ),
        }
