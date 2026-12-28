#!/usr/bin/env python3
"""Immutable `P1aRunSpec` inference and clause-splitting configuration for LFM3-Duplex.

Single source of truth for shared Rust `eval-p1a` / `serve-p1a` and Python RSI
inference hyperparameters, aligned with `champion.json` (`inference_defaults`)
and `crates/lfm3-duplex/src/bin/lfm3-duplex.rs`.

Pure in-memory stdlib module: zero subprocess, network, disk, or ML dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Tuple

DEFAULT_SPEAK_MODE = "interleaved"
DEFAULT_FIRST_CLAUSE_MAX_CHARS = 16
DEFAULT_CLAUSE_MAX_CHARS = 24
DEFAULT_AUDIO_TEMPERATURE = 0.4
DEFAULT_AUDIO_REPETITION_PENALTY = 1.2
DEFAULT_AUDIO_REPETITION_WINDOW = 64
DEFAULT_TEXT_REPETITION_PENALTY = 1.1
DEFAULT_BACKEND = "metal"
DEFAULT_PRECISION = "f16"
DEFAULT_LOOP_DEPTH = 1
DEFAULT_LIVE_MIC_CONDITIONER = True

VALID_SPEAK_MODES: Tuple[str, ...] = ("interleaved", "clause-audio")
VALID_BACKENDS: Tuple[str, ...] = ("auto", "metal", "cpu")
VALID_PRECISIONS: Tuple[str, ...] = ("f16", "f32")

_FIELD_ALIASES: Dict[str, str] = {
    "text_repetition_penalty": "text_rep_penalty",
}


def _coerce_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"Invalid boolean for {field_name}: {value!r}")


@dataclass(frozen=True)
class P1aRunSpec:
    """Immutable inference, decoding, clause-splitting, and runtime spec for `P1aContinuous`.

    Field names mirror `champion.json` (`inference_defaults`) and the Rust
    `lfm3-duplex` CLI (`eval-p1a` and `serve-p1a`).
    """

    speak_mode: str = DEFAULT_SPEAK_MODE
    first_clause_max_chars: int = DEFAULT_FIRST_CLAUSE_MAX_CHARS
    clause_max_chars: int = DEFAULT_CLAUSE_MAX_CHARS
    audio_temperature: float = DEFAULT_AUDIO_TEMPERATURE
    audio_rep_penalty: float = DEFAULT_AUDIO_REPETITION_PENALTY
    audio_rep_window: int = DEFAULT_AUDIO_REPETITION_WINDOW
    text_rep_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY
    backend: str = DEFAULT_BACKEND
    precision: str = DEFAULT_PRECISION
    loop_depth: int = DEFAULT_LOOP_DEPTH
    live_mic_conditioner: bool = DEFAULT_LIVE_MIC_CONDITIONER

    def __post_init__(self) -> None:
        speak_mode = str(self.speak_mode).strip()
        if speak_mode not in VALID_SPEAK_MODES:
            raise ValueError(f"Unsupported speak_mode: {self.speak_mode!r}; expected one of {VALID_SPEAK_MODES}")
        backend = str(self.backend).strip()
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unsupported backend: {self.backend!r}; expected one of {VALID_BACKENDS}")
        precision = str(self.precision).strip()
        if precision not in VALID_PRECISIONS:
            raise ValueError(f"Unsupported precision: {self.precision!r}; expected one of {VALID_PRECISIONS}")

        first_clause = int(self.first_clause_max_chars)
        clause_max = int(self.clause_max_chars)
        audio_temp = float(self.audio_temperature)
        audio_rep_pen = float(self.audio_rep_penalty)
        audio_rep_win = int(self.audio_rep_window)
        text_rep_pen = float(self.text_rep_penalty)
        loop_depth = int(self.loop_depth)
        live_mic = _coerce_bool(self.live_mic_conditioner, field_name="live_mic_conditioner")

        if first_clause < 1:
            raise ValueError(f"first_clause_max_chars must be >= 1, got {first_clause}")
        if clause_max < 1:
            raise ValueError(f"clause_max_chars must be >= 1, got {clause_max}")
        if audio_temp < 0.0:
            raise ValueError(f"audio_temperature must be >= 0.0, got {audio_temp}")
        if audio_rep_pen <= 0.0:
            raise ValueError(f"audio_rep_penalty must be > 0.0, got {audio_rep_pen}")
        if audio_rep_win < 0:
            raise ValueError(f"audio_rep_window must be >= 0, got {audio_rep_win}")
        if text_rep_pen <= 0.0:
            raise ValueError(f"text_rep_penalty must be > 0.0, got {text_rep_pen}")
        if loop_depth < 1:
            raise ValueError(f"loop_depth must be >= 1, got {loop_depth}")

        object.__setattr__(self, "speak_mode", speak_mode)
        object.__setattr__(self, "first_clause_max_chars", first_clause)
        object.__setattr__(self, "clause_max_chars", clause_max)
        object.__setattr__(self, "audio_temperature", audio_temp)
        object.__setattr__(self, "audio_rep_penalty", audio_rep_pen)
        object.__setattr__(self, "audio_rep_window", audio_rep_win)
        object.__setattr__(self, "text_rep_penalty", text_rep_pen)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "precision", precision)
        object.__setattr__(self, "loop_depth", loop_depth)
        object.__setattr__(self, "live_mic_conditioner", live_mic)

    def with_overrides(self, **overrides: Any) -> "P1aRunSpec":
        """Return a new `P1aRunSpec` with all non-`None` override fields applied."""
        updates: Dict[str, Any] = {}
        for raw_key, val in overrides.items():
            if val is None:
                continue
            key = _FIELD_ALIASES.get(raw_key, raw_key)
            updates[key] = val
        if not updates:
            return self
        return replace(self, **updates)

    @classmethod
    def from_champion_dict(
        cls,
        champ: Optional[Mapping[str, Any]],
        **overrides: Any,
    ) -> "P1aRunSpec":
        """Parse `champion.json` (both legacy and M3/LiveMic schemas) into a `P1aRunSpec`.

        Legacy champions (e.g. Round 0 / Round 11) omit `speak_mode`, `backend`,
        `precision`, `loop_depth`, and `live_mic_conditioner`; all missing fields
        fall back cleanly to canonical defaults. Values inside `inference_defaults`
        take precedence over top-level champion keys, and explicit non-`None`
        `overrides` take highest precedence.
        """
        src: Mapping[str, Any] = champ if isinstance(champ, Mapping) else {}
        nested = src.get("inference_defaults")
        inf: Mapping[str, Any] = nested if isinstance(nested, Mapping) else {}

        def _pick(keys: Tuple[str, ...], default: Any) -> Any:
            for key in keys:
                if key in inf and inf[key] is not None:
                    return inf[key]
            for key in keys:
                if key in src and src[key] is not None:
                    return src[key]
            return default

        raw_speak = _pick(("speak_mode",), DEFAULT_SPEAK_MODE)
        speak_mode = str(raw_speak).strip() or DEFAULT_SPEAK_MODE

        base = cls(
            speak_mode=speak_mode,
            first_clause_max_chars=int(_pick(("first_clause_max_chars",), DEFAULT_FIRST_CLAUSE_MAX_CHARS)),
            clause_max_chars=int(_pick(("clause_max_chars",), DEFAULT_CLAUSE_MAX_CHARS)),
            audio_temperature=float(_pick(("audio_temperature",), DEFAULT_AUDIO_TEMPERATURE)),
            audio_rep_penalty=float(_pick(("audio_rep_penalty",), DEFAULT_AUDIO_REPETITION_PENALTY)),
            audio_rep_window=int(_pick(("audio_rep_window",), DEFAULT_AUDIO_REPETITION_WINDOW)),
            text_rep_penalty=float(
                _pick(("text_rep_penalty", "text_repetition_penalty"), DEFAULT_TEXT_REPETITION_PENALTY)
            ),
            backend=str(_pick(("backend",), DEFAULT_BACKEND)).strip() or DEFAULT_BACKEND,
            precision=str(_pick(("precision",), DEFAULT_PRECISION)).strip() or DEFAULT_PRECISION,
            loop_depth=int(_pick(("loop_depth",), DEFAULT_LOOP_DEPTH)),
            live_mic_conditioner=_coerce_bool(
                _pick(("live_mic_conditioner",), DEFAULT_LIVE_MIC_CONDITIONER),
                field_name="live_mic_conditioner",
            ),
        )
        return base.with_overrides(**overrides)

    def to_champion_inference_defaults(self) -> Dict[str, Any]:
        """Serialize to the canonical `champion.json` `inference_defaults` dictionary."""
        return {
            "speak_mode": self.speak_mode,
            "first_clause_max_chars": self.first_clause_max_chars,
            "clause_max_chars": self.clause_max_chars,
            "audio_temperature": self.audio_temperature,
            "audio_rep_penalty": self.audio_rep_penalty,
            "audio_rep_window": self.audio_rep_window,
            "text_rep_penalty": self.text_rep_penalty,
            "backend": self.backend,
            "precision": self.precision,
            "loop_depth": self.loop_depth,
            "live_mic_conditioner": self.live_mic_conditioner,
        }

    def to_eval_cli_args(self, *, seed: Optional[int] = None) -> List[str]:
        """Build shared Rust `lfm3-duplex eval-p1a` CLI arguments.

        Offline `eval-p1a` intentionally omits `--no-live-mic-conditioner` because
        `LiveMicConditioner` applies only to live `serve-p1a` microphone input.
        """
        args = [
            "--backend",
            self.backend,
            "--precision",
            self.precision,
            "--audio-temperature",
            str(self.audio_temperature),
            "--audio-rep-penalty",
            str(self.audio_rep_penalty),
            "--audio-rep-window",
            str(self.audio_rep_window),
            "--text-rep-penalty",
            str(self.text_rep_penalty),
            "--speak-mode",
            self.speak_mode,
            "--first-clause-max-chars",
            str(self.first_clause_max_chars),
            "--clause-max-chars",
            str(self.clause_max_chars),
        ]
        if self.loop_depth > 1:
            args.extend(["--allow-experimental-loop", "--max-loop-passes", str(self.loop_depth)])
        if seed is not None:
            args.extend(["--seed", str(int(seed))])
        return args

    def to_serve_cli_args(self, *, seed: Optional[int] = None) -> List[str]:
        """Build shared Rust `lfm3-duplex serve-p1a` CLI arguments."""
        args = [
            "--backend",
            self.backend,
            "--precision",
            self.precision,
            "--audio-temperature",
            str(self.audio_temperature),
            "--audio-rep-penalty",
            str(self.audio_rep_penalty),
            "--audio-rep-window",
            str(self.audio_rep_window),
            "--text-rep-penalty",
            str(self.text_rep_penalty),
            "--speak-mode",
            self.speak_mode,
            "--first-clause-max-chars",
            str(self.first_clause_max_chars),
            "--clause-max-chars",
            str(self.clause_max_chars),
        ]
        if not self.live_mic_conditioner:
            args.append("--no-live-mic-conditioner")
        if self.loop_depth > 1:
            args.extend(["--allow-experimental-loop", "--max-loop-passes", str(self.loop_depth)])
        if seed is not None:
            args.extend(["--seed", str(int(seed))])
        return args


def resolve_run_spec(
    run_spec: Optional[P1aRunSpec] = None,
    **overrides: Any,
) -> P1aRunSpec:
    """Resolve an optional `P1aRunSpec` plus optional non-`None` flat overrides."""
    base = run_spec if run_spec is not None else P1aRunSpec()
    return base.with_overrides(**overrides)
