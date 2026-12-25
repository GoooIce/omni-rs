"""Cross-language `lfm3-duplex-v1` 160 ms `DuplexChunk` protocol contract.

Exact Python mirror of `crates/lfm3-duplex/src/protocol.rs` (and `CompactedSegment`
from `crates/lfm3-duplex/src/compaction.rs`), aligned with ADR-0017:
- Native 12.5 Hz causal audio input (`AudioEncoderStream`, 80 ms/token -> 2 tokens/chunk)
  and 12.5 Hz speech codec output (`LiquidCodec`, 80 ms/frame -> 2 frames/chunk).
- Text replaces video on both sides: incoming speech + ad-hoc user text + reserved
  periodic context slot + async `partial`/`final` external payloads; outgoing speech
  (or single silence control token skipping `DepthDecoder`) + synchronized spoken text
  + background tool/delegation actions.

Stdlib-only: safe to import under bare system `python3` (3.9+) with no `torch` dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

# Canonical cross-language constants (must match `crates/lfm3-duplex/src/protocol.rs` 1:1).
FORMAT_NAME: str = "lfm3-duplex-v1"
FORMAT_VERSION: int = 1

CHUNK_MS: int = 160
AUDIO_IN_SAMPLE_RATE: int = 16_000
AUDIO_IN_SAMPLES_PER_CHUNK: int = 2_560
AUDIO_IN_TOKENS_PER_CHUNK: int = 2

AUDIO_OUT_SAMPLE_RATE: int = 24_000
AUDIO_OUT_SAMPLES_PER_CHUNK: int = 3_840
AUDIO_OUT_FRAMES_PER_CHUNK: int = 2
CODEBOOKS_PER_FRAME: int = 12
DEFAULT_CODEBOOK_SIZE: int = 2_048
# LFM3-Omni DepthDecoder EOS boundary when training with real LiquidCodec weights.
LFM3_OMNI_AUDIO_EOS_CODE: int = 2_017

FRONT_MODEL_LOOP_DEPTH: int = 1
DEFAULT_RETENTION_WINDOW_CHUNKS: int = 1_500
MIN_RETENTION_WINDOW_CHUNKS: int = 1_125
MAX_RETENTION_WINDOW_CHUNKS: int = 1_875


class DuplexProtocolError(ValueError):
    """Raised when a `lfm3-duplex-v1` contract or chunk violates protocol invariants."""


def _require_non_neg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DuplexProtocolError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def estimate_text_tokens(text: str) -> int:
    """Estimate token count for Chinese/mixed text (exact mirror of Rust `estimate_text_tokens`)."""
    trimmed = text.strip()
    if not trimmed:
        return 0
    cjk_chars = 0
    other_chars = 0
    for ch in trimmed:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0x3000 <= code <= 0x303F
            or 0xFF00 <= code <= 0xFFEF
        ):
            cjk_chars += 1
        elif not ch.isspace():
            other_chars += 1
    return cjk_chars + (other_chars + 3) // 4


def validate_audio_in_pcm(samples: Sequence[float]) -> None:
    """Validate one incoming 160 ms chunk of 16 kHz mono PCM samples."""
    if len(samples) != AUDIO_IN_SAMPLES_PER_CHUNK:
        raise DuplexProtocolError(
            f"incoming 16 kHz PCM chunk must have exactly {AUDIO_IN_SAMPLES_PER_CHUNK} samples "
            f"(160 ms), got {len(samples)}"
        )
    for sample in samples:
        if not math.isfinite(float(sample)):
            raise DuplexProtocolError("incoming 16 kHz PCM chunk contains NaN or infinity")


def validate_audio_out_pcm(samples: Sequence[float]) -> None:
    """Validate one outgoing 160 ms chunk of 24 kHz mono PCM samples."""
    if len(samples) != AUDIO_OUT_SAMPLES_PER_CHUNK:
        raise DuplexProtocolError(
            f"outgoing 24 kHz PCM chunk must have exactly {AUDIO_OUT_SAMPLES_PER_CHUNK} samples "
            f"(160 ms), got {len(samples)}"
        )
    for sample in samples:
        if not math.isfinite(float(sample)):
            raise DuplexProtocolError("outgoing 24 kHz PCM chunk contains NaN or infinity")


@dataclass
class DuplexControlTokens:
    """Canonical control token grammar shared between Rust runtime and Python training scripts."""

    chunk_start: str = "<|duplex_chunk_start|>"
    chunk_end: str = "<|duplex_chunk_end|>"
    input_start: str = "<|duplex_in|>"
    output_start: str = "<|duplex_out|>"
    audio_in_placeholder: str = "<|duplex_audio_in|>"
    user_text_start: str = "<|duplex_user_text|>"
    context_text_start: str = "<|duplex_context|>"
    external_partial_start: str = "<|duplex_ext_partial|>"
    external_final_start: str = "<|duplex_ext_final|>"
    silent_output: str = "<|duplex_silent|>"
    speech_start: str = "<|duplex_speech|>"
    background_action_start: str = "<|duplex_bg_action|>"
    compacted_summary_start: str = "<|duplex_compacted|>"

    def all_tokens(self) -> Tuple[str, ...]:
        return (
            self.chunk_start,
            self.chunk_end,
            self.input_start,
            self.output_start,
            self.audio_in_placeholder,
            self.user_text_start,
            self.context_text_start,
            self.external_partial_start,
            self.external_final_start,
            self.silent_output,
            self.speech_start,
            self.background_action_start,
            self.compacted_summary_start,
        )

    def validate(self) -> None:
        seen = set()
        for token in self.all_tokens():
            if not isinstance(token, str) or not token or token.strip() != token:
                raise DuplexProtocolError(
                    f"control token {token!r} must be non-empty with no surrounding whitespace"
                )
            if token in seen:
                raise DuplexProtocolError(f"duplicate duplex control token {token!r}")
            seen.add(token)

    def to_dict(self) -> Dict[str, str]:
        return {
            "chunk_start": self.chunk_start,
            "chunk_end": self.chunk_end,
            "input_start": self.input_start,
            "output_start": self.output_start,
            "audio_in_placeholder": self.audio_in_placeholder,
            "user_text_start": self.user_text_start,
            "context_text_start": self.context_text_start,
            "external_partial_start": self.external_partial_start,
            "external_final_start": self.external_final_start,
            "silent_output": self.silent_output,
            "speech_start": self.speech_start,
            "background_action_start": self.background_action_start,
            "compacted_summary_start": self.compacted_summary_start,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DuplexControlTokens":
        tokens = cls(
            chunk_start=data["chunk_start"],
            chunk_end=data["chunk_end"],
            input_start=data["input_start"],
            output_start=data["output_start"],
            audio_in_placeholder=data["audio_in_placeholder"],
            user_text_start=data["user_text_start"],
            context_text_start=data["context_text_start"],
            external_partial_start=data["external_partial_start"],
            external_final_start=data["external_final_start"],
            silent_output=data["silent_output"],
            speech_start=data["speech_start"],
            background_action_start=data["background_action_start"],
            compacted_summary_start=data["compacted_summary_start"],
        )
        tokens.validate()
        return tokens


@dataclass
class DuplexContract:
    """Versioned cross-language contract serialized to JSON for Rust/Python alignment."""

    format: str = FORMAT_NAME
    version: int = FORMAT_VERSION
    chunk_ms: int = CHUNK_MS
    audio_in_sample_rate: int = AUDIO_IN_SAMPLE_RATE
    audio_in_samples_per_chunk: int = AUDIO_IN_SAMPLES_PER_CHUNK
    audio_in_tokens_per_chunk: int = AUDIO_IN_TOKENS_PER_CHUNK
    audio_out_sample_rate: int = AUDIO_OUT_SAMPLE_RATE
    audio_out_samples_per_chunk: int = AUDIO_OUT_SAMPLES_PER_CHUNK
    audio_out_frames_per_chunk: int = AUDIO_OUT_FRAMES_PER_CHUNK
    codebooks_per_frame: int = CODEBOOKS_PER_FRAME
    codebook_size: int = DEFAULT_CODEBOOK_SIZE
    front_model_loop_depth: int = FRONT_MODEL_LOOP_DEPTH
    allow_loop_adapter: bool = False
    default_retention_window_chunks: int = DEFAULT_RETENTION_WINDOW_CHUNKS
    control_tokens: DuplexControlTokens = field(default_factory=DuplexControlTokens)

    @classmethod
    def canonical(cls) -> "DuplexContract":
        """Return the locked ADR-0017 `lfm3-duplex-v1` contract (`T=1`, no loop adapter)."""
        return cls()

    @classmethod
    def experimental_loop(cls, loop_depth: int = 2) -> "DuplexContract":
        """Construct an explicit opt-in experimental Arm B contract (`T >= 2`, non-canonical)."""
        return cls(front_model_loop_depth=loop_depth, allow_loop_adapter=True)

    def validate(self, *, allow_experimental_loop: bool = False) -> None:
        if self.format != FORMAT_NAME or self.version != FORMAT_VERSION:
            raise DuplexProtocolError(
                f"unsupported duplex contract format={self.format!r} version={self.version}; "
                f"expected {FORMAT_NAME} v{FORMAT_VERSION}"
            )
        if self.chunk_ms != CHUNK_MS:
            raise DuplexProtocolError(f"chunk_ms must be {CHUNK_MS}, got {self.chunk_ms}")
        if (
            self.audio_in_sample_rate != AUDIO_IN_SAMPLE_RATE
            or self.audio_in_samples_per_chunk != AUDIO_IN_SAMPLES_PER_CHUNK
            or self.audio_in_tokens_per_chunk != AUDIO_IN_TOKENS_PER_CHUNK
        ):
            raise DuplexProtocolError(
                f"audio_in grid mismatch: expected {AUDIO_IN_SAMPLE_RATE} Hz / "
                f"{AUDIO_IN_SAMPLES_PER_CHUNK} samples / {AUDIO_IN_TOKENS_PER_CHUNK} tokens"
            )
        if (
            self.audio_out_sample_rate != AUDIO_OUT_SAMPLE_RATE
            or self.audio_out_samples_per_chunk != AUDIO_OUT_SAMPLES_PER_CHUNK
            or self.audio_out_frames_per_chunk != AUDIO_OUT_FRAMES_PER_CHUNK
        ):
            raise DuplexProtocolError(
                f"audio_out grid mismatch: expected {AUDIO_OUT_SAMPLE_RATE} Hz / "
                f"{AUDIO_OUT_SAMPLES_PER_CHUNK} samples / {AUDIO_OUT_FRAMES_PER_CHUNK} frames"
            )
        if self.codebooks_per_frame != CODEBOOKS_PER_FRAME:
            raise DuplexProtocolError(
                f"codebooks_per_frame must be {CODEBOOKS_PER_FRAME}, got {self.codebooks_per_frame}"
            )
        if self.codebook_size <= 0:
            raise DuplexProtocolError("codebook_size must be greater than zero")
        if not allow_experimental_loop:
            if self.front_model_loop_depth != FRONT_MODEL_LOOP_DEPTH or self.allow_loop_adapter:
                raise DuplexProtocolError(
                    "ADR-0017 requires single-pass front_model_loop_depth=1 and "
                    f"allow_loop_adapter=false, got depth={self.front_model_loop_depth} "
                    f"allow_loop_adapter={self.allow_loop_adapter}"
                )
        else:
            if self.front_model_loop_depth < 1:
                raise DuplexProtocolError(
                    f"front_model_loop_depth must be >= 1, got {self.front_model_loop_depth}"
                )
        if self.default_retention_window_chunks <= 0:
            raise DuplexProtocolError("default_retention_window_chunks must be greater than zero")
        self.control_tokens.validate()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": self.format,
            "version": self.version,
            "chunk_ms": self.chunk_ms,
            "audio_in_sample_rate": self.audio_in_sample_rate,
            "audio_in_samples_per_chunk": self.audio_in_samples_per_chunk,
            "audio_in_tokens_per_chunk": self.audio_in_tokens_per_chunk,
            "audio_out_sample_rate": self.audio_out_sample_rate,
            "audio_out_samples_per_chunk": self.audio_out_samples_per_chunk,
            "audio_out_frames_per_chunk": self.audio_out_frames_per_chunk,
            "codebooks_per_frame": self.codebooks_per_frame,
            "codebook_size": self.codebook_size,
            "front_model_loop_depth": self.front_model_loop_depth,
            "allow_loop_adapter": self.allow_loop_adapter,
            "default_retention_window_chunks": self.default_retention_window_chunks,
            "control_tokens": self.control_tokens.to_dict(),
        }

    def to_json_pretty(self, *, allow_experimental_loop: bool = False) -> str:
        self.validate(allow_experimental_loop=allow_experimental_loop)
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"

    def write_json_file(
        self, path: Union[str, Path], *, allow_experimental_loop: bool = False
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            self.to_json_pretty(allow_experimental_loop=allow_experimental_loop),
            encoding="utf-8",
        )
        return out

    @classmethod
    def from_dict(
        cls, data: Dict[str, Any], *, allow_experimental_loop: bool = False
    ) -> "DuplexContract":
        contract = cls(
            format=data["format"],
            version=int(data["version"]),
            chunk_ms=int(data["chunk_ms"]),
            audio_in_sample_rate=int(data["audio_in_sample_rate"]),
            audio_in_samples_per_chunk=int(data["audio_in_samples_per_chunk"]),
            audio_in_tokens_per_chunk=int(data["audio_in_tokens_per_chunk"]),
            audio_out_sample_rate=int(data["audio_out_sample_rate"]),
            audio_out_samples_per_chunk=int(data["audio_out_samples_per_chunk"]),
            audio_out_frames_per_chunk=int(data["audio_out_frames_per_chunk"]),
            codebooks_per_frame=int(data["codebooks_per_frame"]),
            codebook_size=int(data["codebook_size"]),
            front_model_loop_depth=int(data["front_model_loop_depth"]),
            allow_loop_adapter=bool(data["allow_loop_adapter"]),
            default_retention_window_chunks=int(data["default_retention_window_chunks"]),
            control_tokens=DuplexControlTokens.from_dict(data["control_tokens"]),
        )
        contract.validate(allow_experimental_loop=allow_experimental_loop)
        return contract

    @classmethod
    def from_json_str(
        cls, raw: str, *, allow_experimental_loop: bool = False
    ) -> "DuplexContract":
        return cls.from_dict(
            json.loads(raw), allow_experimental_loop=allow_experimental_loop
        )

    @classmethod
    def from_json_file(
        cls, path: Union[str, Path], *, allow_experimental_loop: bool = False
    ) -> "DuplexContract":
        return cls.from_json_str(
            Path(path).read_text(encoding="utf-8"),
            allow_experimental_loop=allow_experimental_loop,
        )


@dataclass
class SpeechFrame:
    """One 80 ms (12.5 Hz) `LiquidCodec` frame consisting of 12 codebook indices."""

    codes: List[int]

    @classmethod
    def synthetic(cls, seed: int, codebook_size: int = DEFAULT_CODEBOOK_SIZE) -> "SpeechFrame":
        bound = 1 if codebook_size <= 0 else codebook_size
        s = int(seed) & 0xFFFFFFFF
        codes = [(((s * 31) + (idx * 17)) & 0xFFFFFFFF) % bound for idx in range(CODEBOOKS_PER_FRAME)]
        return cls(codes=codes)

    def validate(self, codebook_size: int = DEFAULT_CODEBOOK_SIZE) -> None:
        if codebook_size <= 0:
            raise DuplexProtocolError("codebook_size must be greater than zero")
        if len(self.codes) != CODEBOOKS_PER_FRAME:
            raise DuplexProtocolError(
                f"speech frame must have exactly {CODEBOOKS_PER_FRAME} codebooks, "
                f"got {len(self.codes)}"
            )
        for book, code in enumerate(self.codes):
            c = _require_non_neg_int(code, f"speech frame codebook {book}")
            if c >= codebook_size:
                raise DuplexProtocolError(
                    f"speech frame codebook {book} value {c} exceeds codebook_size {codebook_size}"
                )

    def to_dict(self) -> Dict[str, Any]:
        return {"codes": [int(c) for c in self.codes]}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpeechFrame":
        return cls(codes=[int(c) for c in data["codes"]])


class PayloadStatus(str, Enum):
    PARTIAL = "partial"
    FINAL = "final"


class PayloadSource(str, Enum):
    TOOL = "tool"
    BACKEND_DELEGATION = "backend_delegation"


@dataclass
class ExternalPayload:
    """Asynchronous external result arriving into a chunk's `InputSlot`."""

    task_id: str
    source: PayloadSource
    status: PayloadStatus
    sequence: int
    content: str
    structured: Optional[Any] = None

    def validate(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise DuplexProtocolError("external payload task_id must be non-empty")
        _require_non_neg_int(self.sequence, "external payload sequence")
        if not isinstance(self.source, PayloadSource):
            raise DuplexProtocolError(f"invalid payload source {self.source!r}")
        if not isinstance(self.status, PayloadStatus):
            raise DuplexProtocolError(f"invalid payload status {self.status!r}")
        if (not isinstance(self.content, str) or not self.content.strip()) and self.structured is None:
            raise DuplexProtocolError(
                f"external payload for task {self.task_id!r} must provide non-empty content "
                "or structured JSON"
            )

    def estimated_tokens(self) -> int:
        text_tokens = estimate_text_tokens(self.content)
        json_tokens = (
            0
            if self.structured is None
            else estimate_text_tokens(json.dumps(self.structured, ensure_ascii=False, separators=(",", ":")))
        )
        return 2 + text_tokens + json_tokens

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "task_id": self.task_id,
            "source": self.source.value,
            "status": self.status.value,
            "sequence": int(self.sequence),
            "content": self.content,
        }
        if self.structured is not None:
            out["structured"] = self.structured
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExternalPayload":
        return cls(
            task_id=data["task_id"],
            source=PayloadSource(data["source"]),
            status=PayloadStatus(data["status"]),
            sequence=int(data["sequence"]),
            content=data["content"],
            structured=data.get("structured"),
        )


@dataclass
class InputSlot:
    """Input side of one 160 ms `DuplexChunk`."""

    audio_in_tokens: List[int]
    user_text: Optional[str] = None
    context_text: Optional[str] = None
    external_payloads: List[ExternalPayload] = field(default_factory=list)

    @classmethod
    def audio_only(cls, audio_in_tokens: Sequence[int]) -> "InputSlot":
        return cls(audio_in_tokens=[int(t) for t in audio_in_tokens])

    def validate(self) -> None:
        if len(self.audio_in_tokens) != AUDIO_IN_TOKENS_PER_CHUNK:
            raise DuplexProtocolError(
                f"InputSlot.audio_in_tokens must have length {AUDIO_IN_TOKENS_PER_CHUNK}, "
                f"got {len(self.audio_in_tokens)}"
            )
        for idx, tok in enumerate(self.audio_in_tokens):
            _require_non_neg_int(tok, f"InputSlot.audio_in_tokens[{idx}]")
        if self.user_text is not None and not self.user_text.strip():
            raise DuplexProtocolError(
                "InputSlot.user_text must not be empty whitespace when present"
            )
        if self.context_text is not None and not self.context_text.strip():
            raise DuplexProtocolError(
                "InputSlot.context_text must not be empty whitespace when present"
            )
        for payload in self.external_payloads:
            payload.validate()

    def estimated_tokens(self) -> int:
        total = AUDIO_IN_TOKENS_PER_CHUNK + 1
        if self.user_text is not None:
            total += 1 + estimate_text_tokens(self.user_text)
        if self.context_text is not None:
            total += 1 + estimate_text_tokens(self.context_text)
        for payload in self.external_payloads:
            total += payload.estimated_tokens()
        return total

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "audio_in_tokens": [int(t) for t in self.audio_in_tokens],
        }
        if self.user_text is not None:
            out["user_text"] = self.user_text
        if self.context_text is not None:
            out["context_text"] = self.context_text
        if self.external_payloads:
            out["external_payloads"] = [p.to_dict() for p in self.external_payloads]
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InputSlot":
        return cls(
            audio_in_tokens=[int(t) for t in data["audio_in_tokens"]],
            user_text=data.get("user_text"),
            context_text=data.get("context_text"),
            external_payloads=[
                ExternalPayload.from_dict(p) for p in data.get("external_payloads", [])
            ],
        )


@dataclass
class AudioOutput:
    """Speech output decision for one 160 ms `DuplexChunk` (`silent` or `spoken`)."""

    kind: str
    frames: Optional[List[SpeechFrame]] = None

    @classmethod
    def silent(cls) -> "AudioOutput":
        return cls(kind="silent", frames=None)

    @classmethod
    def spoken(cls, frames: Sequence[SpeechFrame]) -> "AudioOutput":
        return cls(kind="spoken", frames=list(frames))

    def is_silent(self) -> bool:
        return self.kind == "silent"

    def validate(self, codebook_size: int = DEFAULT_CODEBOOK_SIZE) -> None:
        if self.kind == "silent":
            if self.frames is not None:
                raise DuplexProtocolError("AudioOutput(silent) must not carry speech frames")
            return
        if self.kind == "spoken":
            if self.frames is None or len(self.frames) != AUDIO_OUT_FRAMES_PER_CHUNK:
                raise DuplexProtocolError(
                    f"AudioOutput(spoken) must have exactly {AUDIO_OUT_FRAMES_PER_CHUNK} frames"
                )
            for frame in self.frames:
                frame.validate(codebook_size)
            return
        raise DuplexProtocolError(f"unsupported AudioOutput kind {self.kind!r}")

    def to_dict(self) -> Dict[str, Any]:
        if self.kind == "silent":
            return {"kind": "silent"}
        assert self.frames is not None
        return {
            "kind": "spoken",
            "frames": [frame.to_dict() for frame in self.frames],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AudioOutput":
        kind = data["kind"]
        if kind == "silent":
            return cls.silent()
        if kind == "spoken":
            return cls.spoken([SpeechFrame.from_dict(f) for f in data["frames"]])
        raise DuplexProtocolError(f"unsupported AudioOutput kind {kind!r}")


@dataclass
class BackgroundAction:
    """Asynchronous background work emitted by `FrontModel` without pausing speech."""

    kind: str
    task_id: str
    tool_name: Optional[str] = None
    arguments: Optional[Any] = None
    instruction: Optional[str] = None
    context_summary: Optional[str] = None
    model_hint: Optional[str] = None
    stream_partial: bool = False

    @classmethod
    def tool_call(cls, task_id: str, tool_name: str, arguments: Any) -> "BackgroundAction":
        return cls(
            kind="tool_call",
            task_id=task_id,
            tool_name=tool_name,
            arguments=arguments,
        )

    @classmethod
    def backend_delegation(
        cls,
        task_id: str,
        instruction: str,
        *,
        context_summary: Optional[str] = None,
        model_hint: Optional[str] = None,
        stream_partial: bool = False,
    ) -> "BackgroundAction":
        return cls(
            kind="backend_delegation",
            task_id=task_id,
            instruction=instruction,
            context_summary=context_summary,
            model_hint=model_hint,
            stream_partial=bool(stream_partial),
        )

    def validate(self) -> None:
        if self.kind == "tool_call":
            if not isinstance(self.task_id, str) or not self.task_id.strip():
                raise DuplexProtocolError("ToolCall.task_id must be non-empty")
            if not isinstance(self.tool_name, str) or not self.tool_name.strip():
                raise DuplexProtocolError(
                    f"ToolCall.tool_name for task {self.task_id!r} must be non-empty"
                )
            return
        if self.kind == "backend_delegation":
            if not isinstance(self.task_id, str) or not self.task_id.strip():
                raise DuplexProtocolError("BackendDelegation.task_id must be non-empty")
            if not isinstance(self.instruction, str) or not self.instruction.strip():
                raise DuplexProtocolError(
                    f"BackendDelegation.instruction for task {self.task_id!r} must be non-empty"
                )
            return
        raise DuplexProtocolError(f"unsupported BackgroundAction kind {self.kind!r}")

    def estimated_tokens(self) -> int:
        if self.kind == "tool_call":
            args_str = json.dumps(self.arguments, ensure_ascii=False, separators=(",", ":"))
            return 3 + estimate_text_tokens(self.tool_name or "") + estimate_text_tokens(args_str)
        return (
            3
            + estimate_text_tokens(self.instruction or "")
            + (0 if self.context_summary is None else estimate_text_tokens(self.context_summary))
        )

    def compact_summary(self) -> str:
        if self.kind == "tool_call":
            return f"tool[{self.task_id}]: {self.tool_name}"
        return f"delegate[{self.task_id}]: {(self.instruction or '').strip()}"

    def to_dict(self) -> Dict[str, Any]:
        if self.kind == "tool_call":
            return {
                "kind": "tool_call",
                "task_id": self.task_id,
                "tool_name": self.tool_name,
                "arguments": self.arguments,
            }
        out: Dict[str, Any] = {
            "kind": "backend_delegation",
            "task_id": self.task_id,
            "instruction": self.instruction,
            "stream_partial": bool(self.stream_partial),
        }
        if self.context_summary is not None:
            out["context_summary"] = self.context_summary
        if self.model_hint is not None:
            out["model_hint"] = self.model_hint
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BackgroundAction":
        kind = data["kind"]
        if kind == "tool_call":
            return cls.tool_call(
                task_id=data["task_id"],
                tool_name=data["tool_name"],
                arguments=data.get("arguments"),
            )
        if kind == "backend_delegation":
            return cls.backend_delegation(
                task_id=data["task_id"],
                instruction=data["instruction"],
                context_summary=data.get("context_summary"),
                model_hint=data.get("model_hint"),
                stream_partial=bool(data.get("stream_partial", False)),
            )
        raise DuplexProtocolError(f"unsupported BackgroundAction kind {kind!r}")


@dataclass
class OutputSlot:
    """Output side of one 160 ms `DuplexChunk`."""

    audio: AudioOutput
    spoken_text: str = ""
    background_actions: List[BackgroundAction] = field(default_factory=list)

    @classmethod
    def silent(cls) -> "OutputSlot":
        return cls(audio=AudioOutput.silent(), spoken_text="", background_actions=[])

    @classmethod
    def silent_with_actions(cls, background_actions: Sequence[BackgroundAction]) -> "OutputSlot":
        return cls(
            audio=AudioOutput.silent(),
            spoken_text="",
            background_actions=list(background_actions),
        )

    @classmethod
    def spoken(
        cls,
        frames: Sequence[SpeechFrame],
        spoken_text: str,
        background_actions: Optional[Sequence[BackgroundAction]] = None,
    ) -> "OutputSlot":
        return cls(
            audio=AudioOutput.spoken(frames),
            spoken_text=spoken_text,
            background_actions=list(background_actions) if background_actions else [],
        )

    def validate(self, codebook_size: int = DEFAULT_CODEBOOK_SIZE) -> None:
        self.audio.validate(codebook_size)
        if self.audio.is_silent() and self.spoken_text.strip():
            raise DuplexProtocolError(
                "OutputSlot.spoken_text must be empty when AudioOutput::Silent skips DepthDecoder"
            )
        for action in self.background_actions:
            action.validate()

    def estimated_tokens(self) -> int:
        audio_tokens = 1 if self.audio.is_silent() else (1 + AUDIO_OUT_FRAMES_PER_CHUNK)
        text_tokens = estimate_text_tokens(self.spoken_text)
        action_tokens = sum(a.estimated_tokens() for a in self.background_actions)
        return 1 + audio_tokens + text_tokens + action_tokens

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "audio": self.audio.to_dict(),
            "spoken_text": self.spoken_text,
        }
        if self.background_actions:
            out["background_actions"] = [a.to_dict() for a in self.background_actions]
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OutputSlot":
        return cls(
            audio=AudioOutput.from_dict(data["audio"]),
            spoken_text=data.get("spoken_text", ""),
            background_actions=[
                BackgroundAction.from_dict(a) for a in data.get("background_actions", [])
            ],
        )


@dataclass
class DuplexChunk:
    """Complete record of one 160 ms full-duplex time slice."""

    chunk_index: int
    timestamp_ms: int
    input: InputSlot
    output: OutputSlot

    @classmethod
    def new(cls, chunk_index: int, input_slot: InputSlot, output_slot: OutputSlot) -> "DuplexChunk":
        idx = _require_non_neg_int(chunk_index, "chunk_index")
        return cls(
            chunk_index=idx,
            timestamp_ms=idx * CHUNK_MS,
            input=input_slot,
            output=output_slot,
        )

    def validate(
        self,
        contract: Optional[DuplexContract] = None,
        *,
        allow_experimental_loop: bool = False,
    ) -> None:
        c = contract if contract is not None else DuplexContract.canonical()
        c.validate(allow_experimental_loop=allow_experimental_loop)
        idx = _require_non_neg_int(self.chunk_index, "chunk_index")
        expected_ts = idx * c.chunk_ms
        if self.timestamp_ms != expected_ts:
            raise DuplexProtocolError(
                f"chunk {self.chunk_index} has timestamp_ms={self.timestamp_ms}, "
                f"expected {expected_ts}"
            )
        self.input.validate()
        self.output.validate(c.codebook_size)

    def estimated_tokens(self) -> int:
        return 2 + self.input.estimated_tokens() + self.output.estimated_tokens()

    def render_control_sequence(self, tokens: Optional[DuplexControlTokens] = None) -> str:
        return render_chunk_control_sequence(self, tokens)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_index": int(self.chunk_index),
            "timestamp_ms": int(self.timestamp_ms),
            "input": self.input.to_dict(),
            "output": self.output.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DuplexChunk":
        return cls(
            chunk_index=int(data["chunk_index"]),
            timestamp_ms=int(data["timestamp_ms"]),
            input=InputSlot.from_dict(data["input"]),
            output=OutputSlot.from_dict(data["output"]),
        )


def render_chunk_control_sequence(
    chunk: DuplexChunk, tokens: Optional[DuplexControlTokens] = None
) -> str:
    """Render one `DuplexChunk` into the exact canonical Rust control-token text sequence."""
    tok = tokens if tokens is not None else DuplexControlTokens()
    parts: List[str] = [tok.chunk_start, tok.input_start]
    for _ in range(AUDIO_IN_TOKENS_PER_CHUNK):
        parts.append(tok.audio_in_placeholder)
    if chunk.input.user_text is not None:
        parts.append(tok.user_text_start)
        parts.append(chunk.input.user_text)
    if chunk.input.context_text is not None:
        parts.append(tok.context_text_start)
        parts.append(chunk.input.context_text)
    for payload in chunk.input.external_payloads:
        if payload.status == PayloadStatus.PARTIAL:
            parts.append(tok.external_partial_start)
        else:
            parts.append(tok.external_final_start)
        parts.append(f"[{payload.task_id}] {payload.content}")
    parts.append(tok.output_start)
    if chunk.output.audio.is_silent():
        parts.append(tok.silent_output)
    else:
        parts.append(tok.speech_start)
        parts.append(chunk.output.spoken_text)
    for action in chunk.output.background_actions:
        parts.append(tok.background_action_start)
        parts.append(action.compact_summary())
    parts.append(tok.chunk_end)
    return "".join(parts)


@dataclass
class CompactedSegment:
    """Immutable text-only summary folded from older `DuplexChunk`s (mirrors `compaction.rs`)."""

    segment_id: int
    start_chunk_index: int
    end_chunk_index: int
    start_ms: int
    end_ms: int
    folded_chunk_count: int
    stripped_audio_in_tokens: int
    stripped_audio_out_frames: int
    user_texts: List[str]
    spoken_texts: List[str]
    action_summaries: List[str]
    rendered_summary: str
    estimated_tokens: int

    @classmethod
    def fold_chunks(cls, segment_id: int, chunks: Sequence[DuplexChunk]) -> "CompactedSegment":
        if not chunks:
            raise DuplexProtocolError("cannot fold empty chunk slice")
        user_texts: List[str] = []
        spoken_texts: List[str] = []
        action_summaries: List[str] = []
        stripped_in = 0
        stripped_out = 0
        for chunk in chunks:
            stripped_in += AUDIO_IN_TOKENS_PER_CHUNK
            if not chunk.output.audio.is_silent():
                stripped_out += AUDIO_OUT_FRAMES_PER_CHUNK
            if chunk.input.user_text is not None:
                t = chunk.input.user_text.strip()
                if t:
                    user_texts.append(t)
            if chunk.input.context_text is not None:
                c = chunk.input.context_text.strip()
                if c:
                    action_summaries.append(f"context: {c}")
            for payload in chunk.input.external_payloads:
                if payload.status == PayloadStatus.FINAL:
                    action_summaries.append(f"result[{payload.task_id}]: {payload.content.strip()}")
            spoken = chunk.output.spoken_text.strip()
            if spoken:
                spoken_texts.append(spoken)
            for action in chunk.output.background_actions:
                action_summaries.append(action.compact_summary())

        first = chunks[0]
        last = chunks[-1]
        start_idx = first.chunk_index
        end_idx = last.chunk_index
        start_ms = first.timestamp_ms
        end_ms = (end_idx + 1) * CHUNK_MS

        parts = [f"[chunks {start_idx}..={end_idx} | {start_ms}..{end_ms}ms]"]
        if user_texts:
            parts.append(f"用户: {' '.join(user_texts)}")
        if spoken_texts:
            parts.append(f"助手: {''.join(spoken_texts)}")
        if action_summaries:
            parts.append(f"后台: {'; '.join(action_summaries)}")
        if not user_texts and not spoken_texts and not action_summaries:
            parts.append("静默倾听片段")
        rendered = " | ".join(parts)
        return cls(
            segment_id=int(segment_id),
            start_chunk_index=start_idx,
            end_chunk_index=end_idx,
            start_ms=start_ms,
            end_ms=end_ms,
            folded_chunk_count=len(chunks),
            stripped_audio_in_tokens=stripped_in,
            stripped_audio_out_frames=stripped_out,
            user_texts=user_texts,
            spoken_texts=spoken_texts,
            action_summaries=action_summaries,
            rendered_summary=rendered,
            estimated_tokens=2 + estimate_text_tokens(rendered),
        )

    def render_prefix(self, tokens: Optional[DuplexControlTokens] = None) -> str:
        tok = tokens if tokens is not None else DuplexControlTokens()
        return f"{tok.compacted_summary_start}{self.rendered_summary}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "segment_id": int(self.segment_id),
            "start_chunk_index": int(self.start_chunk_index),
            "end_chunk_index": int(self.end_chunk_index),
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "folded_chunk_count": int(self.folded_chunk_count),
            "stripped_audio_in_tokens": int(self.stripped_audio_in_tokens),
            "stripped_audio_out_frames": int(self.stripped_audio_out_frames),
            "user_texts": list(self.user_texts),
            "spoken_texts": list(self.spoken_texts),
            "action_summaries": list(self.action_summaries),
            "rendered_summary": self.rendered_summary,
            "estimated_tokens": int(self.estimated_tokens),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CompactedSegment":
        return cls(
            segment_id=int(data["segment_id"]),
            start_chunk_index=int(data["start_chunk_index"]),
            end_chunk_index=int(data["end_chunk_index"]),
            start_ms=int(data["start_ms"]),
            end_ms=int(data["end_ms"]),
            folded_chunk_count=int(data["folded_chunk_count"]),
            stripped_audio_in_tokens=int(data["stripped_audio_in_tokens"]),
            stripped_audio_out_frames=int(data["stripped_audio_out_frames"]),
            user_texts=list(data["user_texts"]),
            spoken_texts=list(data["spoken_texts"]),
            action_summaries=list(data["action_summaries"]),
            rendered_summary=data["rendered_summary"],
            estimated_tokens=int(data["estimated_tokens"]),
        )


def render_episode_control_sequence(
    chunks: Iterable[DuplexChunk],
    compacted_segments: Sequence[CompactedSegment] = (),
    tokens: Optional[DuplexControlTokens] = None,
) -> str:
    """Render an episode's optional compacted prefix + 160 ms chunk stream."""
    tok = tokens if tokens is not None else DuplexControlTokens()
    pieces = [seg.render_prefix(tok) for seg in compacted_segments]
    pieces.extend(render_chunk_control_sequence(chunk, tok) for chunk in chunks)
    return "".join(pieces)
