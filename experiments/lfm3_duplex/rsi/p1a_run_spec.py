#!/usr/bin/env python3
"""Authoritative cross-language `P1aRunSpec` adapter for LFM3-Duplex.

Consumes the single Rust-exported `p1a-run-spec-v1` contract snapshot
(`lfm3-duplex run-spec-contract`, sourced from `crates/lfm3-duplex/src/p1a_run_spec.rs`),
eliminating independent hand-copied Python default constants (`16 / 24` drift) while
remaining a pure in-memory stdlib module (zero subprocess, network, disk, or ML imports).

Cross-language parity with Rust is enforced bidirectionally by both:
  - Rust unit test `canonical_contract_covers_all_serialized_fields_and_matches_python_snapshot`, and
  - Python `experiments/lfm3_duplex/rsi/test_p1a_run_spec_contract.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

# Exported deterministically by `lfm3-duplex run-spec-contract`.
# Do not hand-edit defaults here; update Rust `P1aRunSpec` and re-export.
AUTHORITATIVE_CONTRACT_JSON: str = r"""
{
  "format": "p1a-run-spec-v1",
  "version": 1,
  "defaults": {
    "backend": "auto",
    "precision": "f16",
    "audio_temperature": 0.4,
    "audio_rep_penalty": 1.2,
    "audio_rep_window": 64,
    "text_rep_penalty": 1.1,
    "speak_mode": "interleaved",
    "first_clause_max_chars": 12,
    "clause_max_chars": 28,
    "seed": 20261225,
    "allow_experimental_loop": false,
    "max_loop_passes": 2,
    "decision_base_url": "http://127.0.0.1:3425",
    "decision_model": "devnas/spark-nv35/nemotron-3.5-decision-8b",
    "tool_routing_mode": "unified-pre-speak",
    "escalation_base_url": null,
    "escalation_model": "auto/deepseek-flash",
    "escalation_first_clause_timeout_ms": 6000,
    "escalation_total_timeout_ms": 30000,
    "escalation_max_chars": 450,
    "no_escalation_filler": false,
    "bc_cooldown_chunks": null,
    "harness_profile": null
  },
  "enums": {
    "backend": [
      "auto",
      "metal",
      "cpu"
    ],
    "precision": [
      "f16",
      "f32"
    ],
    "speak_mode": [
      "interleaved",
      "clause-audio"
    ],
    "tool_routing_mode": [
      "unified-pre-speak",
      "two-stage",
      "post-arbitrate"
    ]
  },
  "bounds": {
    "audio_temperature": {
      "min": 0.0,
      "max": 2.0
    },
    "audio_rep_penalty": {
      "min": 1.0,
      "max": 10.0
    },
    "audio_rep_window": {
      "min": 1,
      "max": 4096
    },
    "text_rep_penalty": {
      "min": 1.0,
      "max": 10.0
    },
    "first_clause_max_chars": {
      "min": 6,
      "max": 256
    },
    "clause_max_chars": {
      "min": 8,
      "max": 256
    },
    "max_loop_passes_when_enabled_min": 2,
    "escalation_first_clause_timeout_ms_min": 100,
    "escalation_max_chars_min": 32,
    "bc_cooldown_chunks": {
      "min": 0,
      "max": 600,
      "offline_default": 12,
      "live_default": 25
    }
  },
  "cli_flags": {
    "allow_experimental_loop": "--allow-experimental-loop",
    "audio_rep_penalty": "--audio-rep-penalty",
    "audio_rep_window": "--audio-rep-window",
    "audio_temperature": "--audio-temperature",
    "backend": "--backend",
    "bc_cooldown_chunks": "--bc-cooldown-chunks",
    "clause_max_chars": "--clause-max-chars",
    "decision_base_url": "--decision-base-url",
    "decision_model": "--decision-model",
    "escalation_base_url": "--escalation-base-url",
    "escalation_first_clause_timeout_ms": "--escalation-first-clause-timeout-ms",
    "escalation_max_chars": "--escalation-max-chars",
    "escalation_model": "--escalation-model",
    "escalation_total_timeout_ms": "--escalation-total-timeout-ms",
    "first_clause_max_chars": "--first-clause-max-chars",
    "harness_profile": "--harness-profile",
    "max_loop_passes": "--max-loop-passes",
    "no_escalation_filler": "--no-escalation-filler",
    "precision": "--precision",
    "seed": "--seed",
    "speak_mode": "--speak-mode",
    "text_rep_penalty": "--text-rep-penalty",
    "tool_routing_mode": "--tool-routing-mode"
  }
}
"""

AUTHORITATIVE_CONTRACT: Dict[str, Any] = json.loads(AUTHORITATIVE_CONTRACT_JSON)
CONTRACT_FORMAT: str = str(AUTHORITATIVE_CONTRACT["format"])
CONTRACT_VERSION: int = int(AUTHORITATIVE_CONTRACT["version"])

_CONTRACT_DEFAULTS: Dict[str, Any] = dict(AUTHORITATIVE_CONTRACT["defaults"])
_CONTRACT_ENUMS: Dict[str, Tuple[str, ...]] = {
    k: tuple(str(v) for v in vals) for k, vals in AUTHORITATIVE_CONTRACT["enums"].items()
}
_CONTRACT_BOUNDS: Dict[str, Any] = dict(AUTHORITATIVE_CONTRACT["bounds"])
CLI_FLAGS: Dict[str, str] = {str(k): str(v) for k, v in AUTHORITATIVE_CONTRACT["cli_flags"].items()}
RUST_RUN_SPEC_FIELDS: Tuple[str, ...] = tuple(_CONTRACT_DEFAULTS.keys())

# All canonical defaults derived directly from the single Rust contract snapshot.
DEFAULT_BACKEND: str = str(_CONTRACT_DEFAULTS["backend"])
DEFAULT_PRECISION: str = str(_CONTRACT_DEFAULTS["precision"])
DEFAULT_AUDIO_TEMPERATURE: float = float(_CONTRACT_DEFAULTS["audio_temperature"])
DEFAULT_AUDIO_REPETITION_PENALTY: float = float(_CONTRACT_DEFAULTS["audio_rep_penalty"])
DEFAULT_AUDIO_REPETITION_WINDOW: int = int(_CONTRACT_DEFAULTS["audio_rep_window"])
DEFAULT_TEXT_REPETITION_PENALTY: float = float(_CONTRACT_DEFAULTS["text_rep_penalty"])
DEFAULT_SPEAK_MODE: str = str(_CONTRACT_DEFAULTS["speak_mode"])
DEFAULT_FIRST_CLAUSE_MAX_CHARS: int = int(_CONTRACT_DEFAULTS["first_clause_max_chars"])
DEFAULT_CLAUSE_MAX_CHARS: int = int(_CONTRACT_DEFAULTS["clause_max_chars"])
DEFAULT_SEED: int = int(_CONTRACT_DEFAULTS["seed"])
DEFAULT_ALLOW_EXPERIMENTAL_LOOP: bool = bool(_CONTRACT_DEFAULTS["allow_experimental_loop"])
DEFAULT_MAX_LOOP_PASSES: int = int(_CONTRACT_DEFAULTS["max_loop_passes"])
DEFAULT_DECISION_BASE_URL: str = str(_CONTRACT_DEFAULTS["decision_base_url"])
DEFAULT_DECISION_MODEL: str = str(_CONTRACT_DEFAULTS["decision_model"])
DEFAULT_TOOL_ROUTING_MODE: str = str(_CONTRACT_DEFAULTS["tool_routing_mode"])
DEFAULT_ESCALATION_BASE_URL: Optional[str] = _CONTRACT_DEFAULTS["escalation_base_url"]
DEFAULT_ESCALATION_MODEL: str = str(_CONTRACT_DEFAULTS["escalation_model"])
DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS: int = int(_CONTRACT_DEFAULTS["escalation_first_clause_timeout_ms"])
DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS: int = int(_CONTRACT_DEFAULTS["escalation_total_timeout_ms"])
DEFAULT_ESCALATION_MAX_CHARS: int = int(_CONTRACT_DEFAULTS["escalation_max_chars"])
DEFAULT_NO_ESCALATION_FILLER: bool = bool(_CONTRACT_DEFAULTS["no_escalation_filler"])
DEFAULT_BC_COOLDOWN_CHUNKS: Optional[int] = _CONTRACT_DEFAULTS["bc_cooldown_chunks"]
DEFAULT_HARNESS_PROFILE: Optional[str] = _CONTRACT_DEFAULTS["harness_profile"]

# Adapter defaults for legacy `loop_depth` and live `serve-p1a` `--no-live-mic-conditioner`.
DEFAULT_LOOP_DEPTH: int = DEFAULT_MAX_LOOP_PASSES if DEFAULT_ALLOW_EXPERIMENTAL_LOOP else 1
DEFAULT_LIVE_MIC_CONDITIONER: bool = True

VALID_BACKENDS: Tuple[str, ...] = _CONTRACT_ENUMS["backend"]
VALID_PRECISIONS: Tuple[str, ...] = _CONTRACT_ENUMS["precision"]
VALID_SPEAK_MODES: Tuple[str, ...] = _CONTRACT_ENUMS["speak_mode"]
VALID_TOOL_ROUTING_MODES: Tuple[str, ...] = _CONTRACT_ENUMS["tool_routing_mode"]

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


def _coerce_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid integer (bool not allowed) for {field_name}: {value!r}")
    return int(value)


def _coerce_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Invalid float (bool not allowed) for {field_name}: {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return out


def _coerce_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def validate_contract_dict(contract: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate an exported Rust `p1a-run-spec-v1` contract JSON object and return a shallow copy."""
    if not isinstance(contract, Mapping):
        raise ValueError("P1aRunSpec contract must be a JSON object")
    fmt = contract.get("format")
    ver = contract.get("version")
    if fmt != CONTRACT_FORMAT or ver != CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported P1aRunSpec contract format={fmt!r} version={ver!r}; "
            f"expected {CONTRACT_FORMAT!r} v{CONTRACT_VERSION}"
        )
    defaults = contract.get("defaults")
    cli_flags = contract.get("cli_flags")
    if not isinstance(defaults, Mapping) or not isinstance(cli_flags, Mapping):
        raise ValueError("P1aRunSpec contract must include object fields 'defaults' and 'cli_flags'")
    if set(defaults.keys()) != set(cli_flags.keys()):
        raise ValueError(
            "P1aRunSpec contract 'defaults' and 'cli_flags' keys diverged: "
            f"missing_flags={sorted(set(defaults.keys()) - set(cli_flags.keys()))}, "
            f"extra_flags={sorted(set(cli_flags.keys()) - set(defaults.keys()))}"
        )
    if set(defaults.keys()) != set(RUST_RUN_SPEC_FIELDS):
        raise ValueError(
            "P1aRunSpec contract fields diverged from Python adapter: "
            f"missing={sorted(set(RUST_RUN_SPEC_FIELDS) - set(defaults.keys()))}, "
            f"unexpected={sorted(set(defaults.keys()) - set(RUST_RUN_SPEC_FIELDS))}"
        )
    return dict(contract)


@dataclass(frozen=True)
class P1aRunSpec:
    """Immutable `P1aContinuous` inference, clause-splitting, routing, escalation, and cooldown spec.

    Every canonical Rust field name and default mirrors `crates/lfm3-duplex/src/p1a_run_spec.rs`
    via `AUTHORITATIVE_CONTRACT_JSON` (`lfm3-duplex run-spec-contract`).
    """

    backend: str = DEFAULT_BACKEND
    precision: str = DEFAULT_PRECISION
    audio_temperature: float = DEFAULT_AUDIO_TEMPERATURE
    audio_rep_penalty: float = DEFAULT_AUDIO_REPETITION_PENALTY
    audio_rep_window: int = DEFAULT_AUDIO_REPETITION_WINDOW
    text_rep_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY
    speak_mode: str = DEFAULT_SPEAK_MODE
    first_clause_max_chars: int = DEFAULT_FIRST_CLAUSE_MAX_CHARS
    clause_max_chars: int = DEFAULT_CLAUSE_MAX_CHARS
    seed: int = DEFAULT_SEED
    allow_experimental_loop: bool = DEFAULT_ALLOW_EXPERIMENTAL_LOOP
    max_loop_passes: int = DEFAULT_MAX_LOOP_PASSES
    decision_base_url: str = DEFAULT_DECISION_BASE_URL
    decision_model: str = DEFAULT_DECISION_MODEL
    tool_routing_mode: str = DEFAULT_TOOL_ROUTING_MODE
    escalation_base_url: Optional[str] = DEFAULT_ESCALATION_BASE_URL
    escalation_model: str = DEFAULT_ESCALATION_MODEL
    escalation_first_clause_timeout_ms: int = DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS
    escalation_total_timeout_ms: int = DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS
    escalation_max_chars: int = DEFAULT_ESCALATION_MAX_CHARS
    no_escalation_filler: bool = DEFAULT_NO_ESCALATION_FILLER
    bc_cooldown_chunks: Optional[int] = DEFAULT_BC_COOLDOWN_CHUNKS
    harness_profile: Optional[str] = DEFAULT_HARNESS_PROFILE
    # Legacy/serve-only Python adapter fields (omitted from `to_rust_dict()`, preserved in `champion.json`).
    loop_depth: Optional[int] = None
    live_mic_conditioner: bool = DEFAULT_LIVE_MIC_CONDITIONER

    def __post_init__(self) -> None:
        backend = str(self.backend).strip()
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unsupported backend: {self.backend!r}; expected one of {VALID_BACKENDS}")
        precision = str(self.precision).strip()
        if precision not in VALID_PRECISIONS:
            raise ValueError(f"Unsupported precision: {self.precision!r}; expected one of {VALID_PRECISIONS}")
        speak_mode = str(self.speak_mode).strip()
        if speak_mode not in VALID_SPEAK_MODES:
            raise ValueError(f"Unsupported speak_mode: {self.speak_mode!r}; expected one of {VALID_SPEAK_MODES}")
        tool_routing_mode = str(self.tool_routing_mode).strip()
        if tool_routing_mode not in VALID_TOOL_ROUTING_MODES:
            raise ValueError(
                f"Unsupported tool_routing_mode: {self.tool_routing_mode!r}; "
                f"expected one of {VALID_TOOL_ROUTING_MODES}"
            )

        audio_temp = _coerce_float(self.audio_temperature, field_name="audio_temperature")
        audio_rep_pen = _coerce_float(self.audio_rep_penalty, field_name="audio_rep_penalty")
        audio_rep_win = _coerce_int(self.audio_rep_window, field_name="audio_rep_window")
        text_rep_pen = _coerce_float(self.text_rep_penalty, field_name="text_rep_penalty")
        first_clause = _coerce_int(self.first_clause_max_chars, field_name="first_clause_max_chars")
        clause_max = _coerce_int(self.clause_max_chars, field_name="clause_max_chars")
        seed = _coerce_int(self.seed, field_name="seed")
        allow_loop = _coerce_bool(self.allow_experimental_loop, field_name="allow_experimental_loop")
        max_loop_passes = _coerce_int(self.max_loop_passes, field_name="max_loop_passes")
        decision_base_url = str(self.decision_base_url).strip()
        decision_model = str(self.decision_model).strip()
        escalation_base_url = _coerce_optional_str(self.escalation_base_url)
        escalation_model = str(self.escalation_model).strip()
        esc_first_ms = _coerce_int(
            self.escalation_first_clause_timeout_ms,
            field_name="escalation_first_clause_timeout_ms",
        )
        esc_total_ms = _coerce_int(
            self.escalation_total_timeout_ms,
            field_name="escalation_total_timeout_ms",
        )
        esc_max_chars = _coerce_int(self.escalation_max_chars, field_name="escalation_max_chars")
        no_esc_filler = _coerce_bool(self.no_escalation_filler, field_name="no_escalation_filler")
        bc_cooldown = (
            None
            if self.bc_cooldown_chunks is None
            else _coerce_int(self.bc_cooldown_chunks, field_name="bc_cooldown_chunks")
        )
        harness_profile = _coerce_optional_str(self.harness_profile)
        live_mic = _coerce_bool(self.live_mic_conditioner, field_name="live_mic_conditioner")

        # Reconcile legacy `loop_depth` with canonical `(allow_experimental_loop, max_loop_passes)`.
        if self.loop_depth is not None:
            ld = _coerce_int(self.loop_depth, field_name="loop_depth")
            if ld < 1:
                raise ValueError(f"loop_depth must be >= 1, got {ld}")
            if allow_loop:
                if ld != max_loop_passes:
                    raise ValueError(
                        f"Conflicting loop_depth={ld} with allow_experimental_loop=True "
                        f"and max_loop_passes={max_loop_passes}"
                    )
            elif ld > 1:
                allow_loop = True
                max_loop_passes = ld

        min_loop_passes = int(_CONTRACT_BOUNDS["max_loop_passes_when_enabled_min"])
        if allow_loop and max_loop_passes < min_loop_passes:
            raise ValueError(
                f"max_loop_passes must be >= {min_loop_passes} when allow_experimental_loop=True, "
                f"got {max_loop_passes}"
            )
        if max_loop_passes < 1:
            raise ValueError(f"max_loop_passes must be >= 1, got {max_loop_passes}")
        effective_loop_depth = max_loop_passes if allow_loop else 1

        temp_b = _CONTRACT_BOUNDS["audio_temperature"]
        if not (float(temp_b["min"]) <= audio_temp <= float(temp_b["max"])):
            raise ValueError(
                f"audio_temperature must be in [{temp_b['min']}, {temp_b['max']}], got {audio_temp}"
            )
        arp_b = _CONTRACT_BOUNDS["audio_rep_penalty"]
        if not (float(arp_b["min"]) <= audio_rep_pen <= float(arp_b["max"])):
            raise ValueError(
                f"audio_rep_penalty must be in [{arp_b['min']}, {arp_b['max']}], got {audio_rep_pen}"
            )
        arw_b = _CONTRACT_BOUNDS["audio_rep_window"]
        if not (int(arw_b["min"]) <= audio_rep_win <= int(arw_b["max"])):
            raise ValueError(
                f"audio_rep_window must be in [{arw_b['min']}, {arw_b['max']}], got {audio_rep_win}"
            )
        trp_b = _CONTRACT_BOUNDS["text_rep_penalty"]
        if not (float(trp_b["min"]) <= text_rep_pen <= float(trp_b["max"])):
            raise ValueError(
                f"text_rep_penalty must be in [{trp_b['min']}, {trp_b['max']}], got {text_rep_pen}"
            )
        fc_b = _CONTRACT_BOUNDS["first_clause_max_chars"]
        if not (int(fc_b["min"]) <= first_clause <= int(fc_b["max"])):
            raise ValueError(
                f"first_clause_max_chars must be in [{fc_b['min']}, {fc_b['max']}], got {first_clause}"
            )
        cc_b = _CONTRACT_BOUNDS["clause_max_chars"]
        if not (int(cc_b["min"]) <= clause_max <= int(cc_b["max"])):
            raise ValueError(
                f"clause_max_chars must be in [{cc_b['min']}, {cc_b['max']}], got {clause_max}"
            )
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")
        min_esc_first = int(_CONTRACT_BOUNDS["escalation_first_clause_timeout_ms_min"])
        if esc_first_ms < min_esc_first:
            raise ValueError(
                f"escalation_first_clause_timeout_ms must be >= {min_esc_first}, got {esc_first_ms}"
            )
        if esc_total_ms < esc_first_ms:
            raise ValueError(
                f"escalation_total_timeout_ms ({esc_total_ms}) must be >= "
                f"escalation_first_clause_timeout_ms ({esc_first_ms})"
            )
        min_esc_chars = int(_CONTRACT_BOUNDS["escalation_max_chars_min"])
        if esc_max_chars < min_esc_chars:
            raise ValueError(
                f"escalation_max_chars must be >= {min_esc_chars}, got {esc_max_chars}"
            )
        if bc_cooldown is not None:
            bc_b = _CONTRACT_BOUNDS["bc_cooldown_chunks"]
            if not (int(bc_b["min"]) <= bc_cooldown <= int(bc_b["max"])):
                raise ValueError(
                    f"bc_cooldown_chunks must be in [{bc_b['min']}, {bc_b['max']}], got {bc_cooldown}"
                )

        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "precision", precision)
        object.__setattr__(self, "audio_temperature", audio_temp)
        object.__setattr__(self, "audio_rep_penalty", audio_rep_pen)
        object.__setattr__(self, "audio_rep_window", audio_rep_win)
        object.__setattr__(self, "text_rep_penalty", text_rep_pen)
        object.__setattr__(self, "speak_mode", speak_mode)
        object.__setattr__(self, "first_clause_max_chars", first_clause)
        object.__setattr__(self, "clause_max_chars", clause_max)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "allow_experimental_loop", allow_loop)
        object.__setattr__(self, "max_loop_passes", max_loop_passes)
        object.__setattr__(self, "decision_base_url", decision_base_url)
        object.__setattr__(self, "decision_model", decision_model)
        object.__setattr__(self, "tool_routing_mode", tool_routing_mode)
        object.__setattr__(self, "escalation_base_url", escalation_base_url)
        object.__setattr__(self, "escalation_model", escalation_model)
        object.__setattr__(self, "escalation_first_clause_timeout_ms", esc_first_ms)
        object.__setattr__(self, "escalation_total_timeout_ms", esc_total_ms)
        object.__setattr__(self, "escalation_max_chars", esc_max_chars)
        object.__setattr__(self, "no_escalation_filler", no_esc_filler)
        object.__setattr__(self, "bc_cooldown_chunks", bc_cooldown)
        object.__setattr__(self, "harness_profile", harness_profile)
        object.__setattr__(self, "loop_depth", effective_loop_depth)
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
        if "loop_depth" in updates and "allow_experimental_loop" not in updates:
            ld = _coerce_int(updates["loop_depth"], field_name="loop_depth")
            if ld < 1:
                raise ValueError(f"loop_depth must be >= 1, got {ld}")
            if ld > 1:
                updates["allow_experimental_loop"] = True
                updates.setdefault("max_loop_passes", ld)
            else:
                updates["allow_experimental_loop"] = False
        elif ("allow_experimental_loop" in updates or "max_loop_passes" in updates) and "loop_depth" not in updates:
            updates["loop_depth"] = None
        return replace(self, **updates)

    @classmethod
    def from_rust_dict(cls, data: Mapping[str, Any]) -> "P1aRunSpec":
        """Construct a `P1aRunSpec` from a Rust-serialized `P1aRunSpec` JSON object."""
        if not isinstance(data, Mapping):
            raise ValueError("Rust P1aRunSpec payload must be a mapping")
        kwargs: Dict[str, Any] = {}
        for field_name in RUST_RUN_SPEC_FIELDS:
            if field_name in data:
                kwargs[field_name] = data[field_name]
        return cls(**kwargs)

    @classmethod
    def from_contract_dict(cls, contract: Mapping[str, Any]) -> "P1aRunSpec":
        """Validate a `p1a-run-spec-v1` contract dict and instantiate its authoritative default spec."""
        validated = validate_contract_dict(contract)
        return cls.from_rust_dict(validated["defaults"])

    @classmethod
    def from_contract_json(cls, raw_json: str) -> "P1aRunSpec":
        """Parse and validate a `lfm3-duplex run-spec-contract` JSON string into a `P1aRunSpec`."""
        return cls.from_contract_dict(json.loads(raw_json))

    @classmethod
    def from_champion_dict(
        cls,
        champ: Optional[Mapping[str, Any]],
        **overrides: Any,
    ) -> "P1aRunSpec":
        """Parse `champion.json` (legacy Round 0/11, M3/LiveMic, or ADR-0022/0023) into a `P1aRunSpec`.

        Legacy champions omitting newer fields smoothly inherit authoritative Rust defaults
        (`12 / 28`, `backend="auto"`, all ADR-0022/0023 routing/escalation/cooldown defaults).
        Values inside `inference_defaults` take precedence over top-level champion keys, and
        explicit non-`None` `overrides` take highest precedence.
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

        def _pick_nullable(keys: Tuple[str, ...], default: Any) -> Any:
            for key in keys:
                if key in inf:
                    return inf[key]
            for key in keys:
                if key in src:
                    return src[key]
            return default

        has_allow_loop = ("allow_experimental_loop" in inf and inf["allow_experimental_loop"] is not None) or (
            "allow_experimental_loop" in src and src["allow_experimental_loop"] is not None
        )
        has_loop_depth = ("loop_depth" in inf and inf["loop_depth"] is not None) or (
            "loop_depth" in src and src["loop_depth"] is not None
        )
        allow_loop = _coerce_bool(
            _pick(("allow_experimental_loop",), DEFAULT_ALLOW_EXPERIMENTAL_LOOP),
            field_name="allow_experimental_loop",
        )
        max_loop_passes = _coerce_int(
            _pick(("max_loop_passes",), DEFAULT_MAX_LOOP_PASSES),
            field_name="max_loop_passes",
        )
        loop_depth: Optional[int] = None
        if not has_allow_loop and has_loop_depth:
            loop_depth = _coerce_int(_pick(("loop_depth",), DEFAULT_LOOP_DEPTH), field_name="loop_depth")

        raw_speak = _pick(("speak_mode",), DEFAULT_SPEAK_MODE)
        speak_mode = str(raw_speak).strip() or DEFAULT_SPEAK_MODE
        raw_backend = _pick(("backend",), DEFAULT_BACKEND)
        backend = str(raw_backend).strip() or DEFAULT_BACKEND
        raw_precision = _pick(("precision",), DEFAULT_PRECISION)
        precision = str(raw_precision).strip() or DEFAULT_PRECISION
        raw_routing = _pick(("tool_routing_mode",), DEFAULT_TOOL_ROUTING_MODE)
        tool_routing_mode = str(raw_routing).strip() or DEFAULT_TOOL_ROUTING_MODE

        raw_bc_cd = _pick_nullable(("bc_cooldown_chunks",), DEFAULT_BC_COOLDOWN_CHUNKS)
        bc_cooldown_chunks = None if raw_bc_cd is None else _coerce_int(raw_bc_cd, field_name="bc_cooldown_chunks")

        base = cls(
            backend=backend,
            precision=precision,
            audio_temperature=_coerce_float(
                _pick(("audio_temperature",), DEFAULT_AUDIO_TEMPERATURE),
                field_name="audio_temperature",
            ),
            audio_rep_penalty=_coerce_float(
                _pick(("audio_rep_penalty",), DEFAULT_AUDIO_REPETITION_PENALTY),
                field_name="audio_rep_penalty",
            ),
            audio_rep_window=_coerce_int(
                _pick(("audio_rep_window",), DEFAULT_AUDIO_REPETITION_WINDOW),
                field_name="audio_rep_window",
            ),
            text_rep_penalty=_coerce_float(
                _pick(("text_rep_penalty", "text_repetition_penalty"), DEFAULT_TEXT_REPETITION_PENALTY),
                field_name="text_rep_penalty",
            ),
            speak_mode=speak_mode,
            first_clause_max_chars=_coerce_int(
                _pick(("first_clause_max_chars",), DEFAULT_FIRST_CLAUSE_MAX_CHARS),
                field_name="first_clause_max_chars",
            ),
            clause_max_chars=_coerce_int(
                _pick(("clause_max_chars",), DEFAULT_CLAUSE_MAX_CHARS),
                field_name="clause_max_chars",
            ),
            seed=_coerce_int(_pick(("seed",), DEFAULT_SEED), field_name="seed"),
            allow_experimental_loop=allow_loop,
            max_loop_passes=max_loop_passes,
            decision_base_url=str(_pick(("decision_base_url",), DEFAULT_DECISION_BASE_URL)).strip(),
            decision_model=str(_pick(("decision_model",), DEFAULT_DECISION_MODEL)).strip(),
            tool_routing_mode=tool_routing_mode,
            escalation_base_url=_coerce_optional_str(
                _pick_nullable(("escalation_base_url",), DEFAULT_ESCALATION_BASE_URL)
            ),
            escalation_model=str(_pick(("escalation_model",), DEFAULT_ESCALATION_MODEL)).strip(),
            escalation_first_clause_timeout_ms=_coerce_int(
                _pick(("escalation_first_clause_timeout_ms",), DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS),
                field_name="escalation_first_clause_timeout_ms",
            ),
            escalation_total_timeout_ms=_coerce_int(
                _pick(("escalation_total_timeout_ms",), DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS),
                field_name="escalation_total_timeout_ms",
            ),
            escalation_max_chars=_coerce_int(
                _pick(("escalation_max_chars",), DEFAULT_ESCALATION_MAX_CHARS),
                field_name="escalation_max_chars",
            ),
            no_escalation_filler=_coerce_bool(
                _pick(("no_escalation_filler",), DEFAULT_NO_ESCALATION_FILLER),
                field_name="no_escalation_filler",
            ),
            bc_cooldown_chunks=bc_cooldown_chunks,
            harness_profile=_coerce_optional_str(
                _pick_nullable(("harness_profile",), DEFAULT_HARNESS_PROFILE)
            ),
            loop_depth=loop_depth,
            live_mic_conditioner=_coerce_bool(
                _pick(("live_mic_conditioner",), DEFAULT_LIVE_MIC_CONDITIONER),
                field_name="live_mic_conditioner",
            ),
        )
        return base.with_overrides(**overrides)

    def to_rust_dict(self) -> Dict[str, Any]:
        """Serialize strictly to the 23 canonical Rust `P1aRunSpec` JSON fields."""
        return {
            "backend": self.backend,
            "precision": self.precision,
            "audio_temperature": self.audio_temperature,
            "audio_rep_penalty": self.audio_rep_penalty,
            "audio_rep_window": self.audio_rep_window,
            "text_rep_penalty": self.text_rep_penalty,
            "speak_mode": self.speak_mode,
            "first_clause_max_chars": self.first_clause_max_chars,
            "clause_max_chars": self.clause_max_chars,
            "seed": self.seed,
            "allow_experimental_loop": self.allow_experimental_loop,
            "max_loop_passes": self.max_loop_passes,
            "decision_base_url": self.decision_base_url,
            "decision_model": self.decision_model,
            "tool_routing_mode": self.tool_routing_mode,
            "escalation_base_url": self.escalation_base_url,
            "escalation_model": self.escalation_model,
            "escalation_first_clause_timeout_ms": self.escalation_first_clause_timeout_ms,
            "escalation_total_timeout_ms": self.escalation_total_timeout_ms,
            "escalation_max_chars": self.escalation_max_chars,
            "no_escalation_filler": self.no_escalation_filler,
            "bc_cooldown_chunks": self.bc_cooldown_chunks,
            "harness_profile": self.harness_profile,
        }

    def to_champion_inference_defaults(self) -> Dict[str, Any]:
        """Serialize to the canonical `champion.json` `inference_defaults` dictionary.

        Preserves all 23 Rust `P1aRunSpec` fields plus legacy/serve-only adapter fields
        (`loop_depth`, `live_mic_conditioner`) for lossless round-trip persistence.
        """
        out = self.to_rust_dict()
        out["loop_depth"] = int(self.loop_depth if self.loop_depth is not None else 1)
        out["live_mic_conditioner"] = self.live_mic_conditioner
        return out

    def to_eval_cli_args(self, *, seed: Optional[int] = None) -> List[str]:
        """Build complete Rust `lfm3-duplex eval-p1a` CLI arguments from this authoritative spec.

        Offline `eval-p1a` intentionally omits `--no-live-mic-conditioner` because
        `LiveMicConditioner` applies only to live `serve-p1a` microphone input.
        """
        args = [
            CLI_FLAGS["backend"],
            self.backend,
            CLI_FLAGS["precision"],
            self.precision,
            CLI_FLAGS["audio_temperature"],
            str(self.audio_temperature),
            CLI_FLAGS["audio_rep_penalty"],
            str(self.audio_rep_penalty),
            CLI_FLAGS["audio_rep_window"],
            str(self.audio_rep_window),
            CLI_FLAGS["text_rep_penalty"],
            str(self.text_rep_penalty),
            CLI_FLAGS["speak_mode"],
            self.speak_mode,
            CLI_FLAGS["first_clause_max_chars"],
            str(self.first_clause_max_chars),
            CLI_FLAGS["clause_max_chars"],
            str(self.clause_max_chars),
            CLI_FLAGS["decision_base_url"],
            self.decision_base_url,
            CLI_FLAGS["decision_model"],
            self.decision_model,
            CLI_FLAGS["tool_routing_mode"],
            self.tool_routing_mode,
            CLI_FLAGS["escalation_model"],
            self.escalation_model,
            CLI_FLAGS["escalation_first_clause_timeout_ms"],
            str(self.escalation_first_clause_timeout_ms),
            CLI_FLAGS["escalation_total_timeout_ms"],
            str(self.escalation_total_timeout_ms),
            CLI_FLAGS["escalation_max_chars"],
            str(self.escalation_max_chars),
        ]
        if self.escalation_base_url is not None:
            args.extend([CLI_FLAGS["escalation_base_url"], self.escalation_base_url])
        if self.no_escalation_filler:
            args.append(CLI_FLAGS["no_escalation_filler"])
        if self.bc_cooldown_chunks is not None:
            args.extend([CLI_FLAGS["bc_cooldown_chunks"], str(self.bc_cooldown_chunks)])
        if self.harness_profile is not None:
            args.extend([CLI_FLAGS["harness_profile"], self.harness_profile])
        if self.allow_experimental_loop:
            args.extend([CLI_FLAGS["allow_experimental_loop"], CLI_FLAGS["max_loop_passes"], str(self.max_loop_passes)])
        elif self.max_loop_passes != DEFAULT_MAX_LOOP_PASSES:
            args.extend([CLI_FLAGS["max_loop_passes"], str(self.max_loop_passes)])
        if seed is not None:
            args.extend([CLI_FLAGS["seed"], str(int(seed))])
        elif self.seed != DEFAULT_SEED:
            args.extend([CLI_FLAGS["seed"], str(self.seed)])
        return args

    def to_serve_cli_args(self, *, seed: Optional[int] = None) -> List[str]:
        """Build complete Rust `lfm3-duplex serve-p1a` CLI arguments."""
        args = self.to_eval_cli_args(seed=seed)
        if not self.live_mic_conditioner:
            args.append("--no-live-mic-conditioner")
        return args


def resolve_run_spec(
    run_spec: Optional[P1aRunSpec] = None,
    **overrides: Any,
) -> P1aRunSpec:
    """Resolve an optional `P1aRunSpec` plus optional non-`None` flat overrides."""
    base = run_spec if run_spec is not None else P1aRunSpec()
    return base.with_overrides(**overrides)
