"""Schema, lossless compact rendering, continuation shell, and SH-PRM slicing for LFM3 writer.

Implements the data and prompt contract locked in issue #113:
- Strict NstAgent three-set Narrative state card (JSON on disk, deterministic compact
  Chinese key-value lines for LFM3-1.7B-Base continuation prompts, lossless round-trip).
- Ordered, spoiler-free Chapter beats with paragraph index ranges (para_start, para_end).
- Pure Chinese document continuation shell (<|startoftext|>, no ChatML, no <think>, no IS-CoT).
- Derived SH-PRM short-horizon slices (800-1,500 chars) mapped from chapter beats with zero
  extra API calls.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

SOT_TOKEN = "<|startoftext|>"
SOT_TOKEN_ID = 124894
EOT_TOKEN = "<|endoftext|>"
EOT_TOKEN_ID = 124895
IM_END_TOKEN = "<|im_end|>"
IM_END_TOKEN_ID = 124900

BOOK_SETTING_HEADER = "[书目设定]"
STATE_CARD_HEADER = "[叙事状态卡]"
RECAP_HEADER = "[前情提要]"
PREV_TAIL_HEADER = "[上章末尾]"
CHAPTER_BEATS_HEADER = "[本章推进节点]"

STATE_CARD_TOP_KEYS = frozenset({"characters", "past_events", "open_obligations"})
CHARACTER_SLOT_ORDER = (
    ("name", "姓名"),
    ("identity_role", "身份"),
    ("location", "位置"),
    ("physical_mental", "身心"),
    ("possessions", "持有"),
    ("knowledge", "已知"),
    ("goal", "目标"),
    ("relations", "关系"),
)
CHARACTER_KEYS = frozenset(k for k, _ in CHARACTER_SLOT_ORDER)
LABEL_TO_CHAR_KEY = {label: key for key, label in CHARACTER_SLOT_ORDER}
BEAT_KEYS = frozenset({"summary", "para_start", "para_end"})

MAX_ACTIVE_CHARACTERS = 10
MAX_PAST_EVENTS = 30
MAX_OPEN_OBLIGATIONS = 25
MAX_BEAT_TOTAL_CHARS = 180
MIN_BEATS = 3
MAX_BEATS = 5
SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

FORBIDDEN_PROMPT_CONTROL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<global_plan>",
    "<step_plan>",
    "<content>",
    "<reflection>",
    "<FINISHED>",
)

_SECTION_CHARACTERS = "【角色】"
_SECTION_PAST_EVENTS = "【既定事实】"
_SECTION_OPEN_OBLIGATIONS = "【未结伏笔】"


class SchemaValidationError(ValueError):
    """Raised when a state card, chapter beats payload, or rendered card violates the #113 contract."""


def empty_state_card() -> dict[str, dict[str, Any]]:
    """Return a valid empty Narrative state card (s_0 = empty set)."""
    return {
        "characters": {},
        "past_events": {},
        "open_obligations": {},
    }


def _require_str(value: Any, field: str, *, allow_empty: bool = True, max_len: int = 200) -> str:
    if not isinstance(value, str):
        raise SchemaValidationError(f"{field} must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise SchemaValidationError(f"{field} must be a non-empty string")
    if len(value) > max_len:
        raise SchemaValidationError(f"{field} exceeds {max_len} chars (got {len(value)})")
    return value


def validate_state_card(card: Any) -> dict[str, Any]:
    """Validate a Narrative state card against strict NstAgent 3-set JSON schema."""
    if not isinstance(card, Mapping):
        raise SchemaValidationError("state card must be a mapping")
    keys = set(card.keys())
    if keys != STATE_CARD_TOP_KEYS:
        extra = sorted(keys - STATE_CARD_TOP_KEYS)
        missing = sorted(STATE_CARD_TOP_KEYS - keys)
        raise SchemaValidationError(
            f"state card top-level keys mismatch (additionalProperties=false): missing={missing}, extra={extra}"
        )

    characters = card["characters"]
    if not isinstance(characters, Mapping):
        raise SchemaValidationError("characters must be a mapping keyed by character name")
    if len(characters) > MAX_ACTIVE_CHARACTERS:
        raise SchemaValidationError(
            f"characters exceeds cap {MAX_ACTIVE_CHARACTERS} (got {len(characters)})"
        )
    for char_key, char_obj in characters.items():
        _require_str(char_key, "characters key", allow_empty=False, max_len=64)
        if not isinstance(char_obj, Mapping):
            raise SchemaValidationError(f"characters[{char_key!r}] must be a mapping")
        ckeys = set(char_obj.keys())
        if ckeys != CHARACTER_KEYS:
            extra = sorted(ckeys - CHARACTER_KEYS)
            missing = sorted(CHARACTER_KEYS - ckeys)
            raise SchemaValidationError(
                f"characters[{char_key!r}] keys mismatch (additionalProperties=false): "
                f"missing={missing}, extra={extra}"
            )
        name = _require_str(char_obj["name"], f"characters[{char_key!r}].name", allow_empty=False, max_len=64)
        if name != char_key:
            raise SchemaValidationError(
                f"characters[{char_key!r}].name ({name!r}) must match mapping key"
            )
        _require_str(char_obj["identity_role"], f"characters[{char_key!r}].identity_role")
        _require_str(char_obj["location"], f"characters[{char_key!r}].location")
        _require_str(char_obj["physical_mental"], f"characters[{char_key!r}].physical_mental")
        _require_str(char_obj["goal"], f"characters[{char_key!r}].goal")

        for list_field in ("possessions", "knowledge"):
            items = char_obj[list_field]
            if not isinstance(items, list):
                raise SchemaValidationError(
                    f"characters[{char_key!r}].{list_field} must be a list of strings"
                )
            for idx, item in enumerate(items):
                _require_str(item, f"characters[{char_key!r}].{list_field}[{idx}]", allow_empty=False)

        relations = char_obj["relations"]
        if not isinstance(relations, Mapping):
            raise SchemaValidationError(f"characters[{char_key!r}].relations must be a mapping")
        for target, rel_desc in relations.items():
            _require_str(target, f"characters[{char_key!r}].relations key", allow_empty=False, max_len=64)
            _require_str(rel_desc, f"characters[{char_key!r}].relations[{target!r}]", allow_empty=False)

    for section, cap in (("past_events", MAX_PAST_EVENTS), ("open_obligations", MAX_OPEN_OBLIGATIONS)):
        entries = card[section]
        if not isinstance(entries, Mapping):
            raise SchemaValidationError(f"{section} must be a mapping")
        if len(entries) > cap:
            raise SchemaValidationError(f"{section} exceeds cap {cap} (got {len(entries)})")
        for k, v in entries.items():
            if not isinstance(k, str) or not SNAKE_CASE_RE.match(k):
                raise SchemaValidationError(
                    f"{section} key {k!r} must be ASCII snake_case matching {SNAKE_CASE_RE.pattern}"
                )
            _require_str(v, f"{section}[{k!r}]", allow_empty=False, max_len=200)

    return dict(card)


def validate_beats(
    beats: Any,
    *,
    num_paragraphs: int | None = None,
    min_beats: int = MIN_BEATS,
    max_beats: int = MAX_BEATS,
    max_total_chars: int = MAX_BEAT_TOTAL_CHARS,
) -> list[dict[str, Any]]:
    """Validate ordered spoiler-free Chapter beats with paragraph index ranges."""
    if not isinstance(beats, list):
        raise SchemaValidationError("beats must be a list")
    if not (min_beats <= len(beats) <= max_beats):
        raise SchemaValidationError(
            f"beats length must be in [{min_beats}, {max_beats}], got {len(beats)}"
        )

    total_chars = 0
    prev_start = -1
    prev_end = -1
    validated: list[dict[str, Any]] = []
    for idx, beat in enumerate(beats):
        if not isinstance(beat, Mapping):
            raise SchemaValidationError(f"beats[{idx}] must be a mapping")
        bkeys = set(beat.keys())
        if bkeys != BEAT_KEYS:
            extra = sorted(bkeys - BEAT_KEYS)
            missing = sorted(BEAT_KEYS - bkeys)
            raise SchemaValidationError(
                f"beats[{idx}] keys mismatch (additionalProperties=false): missing={missing}, extra={extra}"
            )
        summary = _require_str(beat["summary"], f"beats[{idx}].summary", allow_empty=False, max_len=max_total_chars)
        p_start = beat["para_start"]
        p_end = beat["para_end"]
        if isinstance(p_start, bool) or not isinstance(p_start, int):
            raise SchemaValidationError(f"beats[{idx}].para_start must be int")
        if isinstance(p_end, bool) or not isinstance(p_end, int):
            raise SchemaValidationError(f"beats[{idx}].para_end must be int")
        if p_start < 0 or p_end < p_start:
            raise SchemaValidationError(
                f"beats[{idx}] invalid paragraph range ({p_start}, {p_end})"
            )
        if num_paragraphs is not None and p_end >= num_paragraphs:
            raise SchemaValidationError(
                f"beats[{idx}].para_end={p_end} out of bounds for num_paragraphs={num_paragraphs}"
            )
        if p_start < prev_start or p_end < prev_end:
            raise SchemaValidationError(
                f"beats[{idx}] range ({p_start}, {p_end}) is not monotonic after ({prev_start}, {prev_end})"
            )
        prev_start, prev_end = p_start, p_end
        total_chars += len(summary)
        validated.append({"summary": summary, "para_start": p_start, "para_end": p_end})

    if total_chars > max_total_chars:
        raise SchemaValidationError(
            f"beats total summary chars {total_chars} exceeds budget {max_total_chars}"
        )
    return validated


# --- Lossless compact Chinese key-value encoding for Narrative state card ---

_ESC_TABLE = (
    ("\\", "\\\\"),
    ("\n", "\\n"),
    ("|", "\\|"),
    ("；", "\\；"),
    ("=", "\\="),
    (":", "\\:"),
)


def _escape_atom(text: str) -> str:
    out = text
    for src, dst in _ESC_TABLE:
        out = out.replace(src, dst)
    if out == "无":
        return "\\无"
    return out


def _unescape_atom(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "n":
                out.append("\n")
            else:
                out.append(nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_unescaped(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(text[i + 1])
            i += 2
            continue
        if ch == sep:
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _split_first_unescaped(text: str, sep: str) -> tuple[str, str]:
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == sep:
            return text[:i], text[i + 1 :]
        i += 1
    raise SchemaValidationError(f"missing separator {sep!r} in rendered segment {text!r}")


def _encode_scalar(val: str) -> str:
    if val == "":
        return "无"
    return _escape_atom(val)


def _decode_scalar(raw: str) -> str:
    if raw == "无":
        return ""
    return _unescape_atom(raw)


def _encode_list(items: Sequence[str]) -> str:
    if not items:
        return "无"
    return "；".join(_escape_atom(item) for item in items)


def _decode_list(raw: str) -> list[str]:
    if raw == "无":
        return []
    return [_unescape_atom(part) for part in _split_unescaped(raw, "；")]


def _encode_relations(rel: Mapping[str, str]) -> str:
    if not rel:
        return "无"
    return "；".join(f"{_escape_atom(k)}:{_escape_atom(v)}" for k, v in rel.items())


def _decode_relations(raw: str) -> dict[str, str]:
    if raw == "无":
        return {}
    out: dict[str, str] = {}
    for entry in _split_unescaped(raw, "；"):
        k_raw, v_raw = _split_first_unescaped(entry, ":")
        out[_unescape_atom(k_raw)] = _unescape_atom(v_raw)
    return out


def render_state_card(card: Mapping[str, Any]) -> str:
    """Deterministically render a validated Narrative state card to compact Chinese key-value lines."""
    validate_state_card(card)
    lines: list[str] = [_SECTION_CHARACTERS]
    characters = card["characters"]
    if not characters:
        lines.append("无")
    else:
        for char_obj in characters.values():
            segs: list[str] = []
            for key, label in CHARACTER_SLOT_ORDER:
                val = char_obj[key]
                if key in ("possessions", "knowledge"):
                    encoded = _encode_list(val)
                elif key == "relations":
                    encoded = _encode_relations(val)
                else:
                    encoded = _encode_scalar(val)
                segs.append(f"{label}={encoded}")
            lines.append("- " + " | ".join(segs))

    for header, section in (
        (_SECTION_PAST_EVENTS, "past_events"),
        (_SECTION_OPEN_OBLIGATIONS, "open_obligations"),
    ):
        lines.append(header)
        entries = card[section]
        if not entries:
            lines.append("无")
        else:
            for k, v in entries.items():
                lines.append(f"- {k}={_escape_atom(v)}")
    return "\n".join(lines)


def parse_state_card_lines(rendered: str) -> dict[str, Any]:
    """Losslessly parse compact Chinese key-value lines back into a strict Narrative state card."""
    card = empty_state_card()
    section: str | None = None
    seen_sections: set[str] = set()

    for raw_line in rendered.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line in (_SECTION_CHARACTERS, _SECTION_PAST_EVENTS, _SECTION_OPEN_OBLIGATIONS):
            section = line
            seen_sections.add(line)
            continue
        if section is None:
            raise SchemaValidationError(f"unexpected content before section header: {line!r}")
        if line == "无":
            continue
        if not line.startswith("- "):
            raise SchemaValidationError(f"expected '- ' item line under {section}, got {line!r}")
        body = line[2:]

        if section == _SECTION_CHARACTERS:
            raw_segs = _split_unescaped(body, "|")
            char_obj: dict[str, Any] = {}
            for seg in raw_segs:
                label_raw, val_raw = _split_first_unescaped(seg.strip(), "=")
                label = label_raw.strip()
                if label not in LABEL_TO_CHAR_KEY:
                    raise SchemaValidationError(f"unknown character slot label {label!r}")
                key = LABEL_TO_CHAR_KEY[label]
                v = val_raw.strip()
                if key in ("possessions", "knowledge"):
                    char_obj[key] = _decode_list(v)
                elif key == "relations":
                    char_obj[key] = _decode_relations(v)
                else:
                    char_obj[key] = _decode_scalar(v)
            if "name" not in char_obj:
                raise SchemaValidationError("character line missing 姓名 slot")
            card["characters"][char_obj["name"]] = char_obj
        elif section == _SECTION_PAST_EVENTS:
            k_raw, v_raw = _split_first_unescaped(body, "=")
            card["past_events"][k_raw.strip()] = _unescape_atom(v_raw.strip())
        elif section == _SECTION_OPEN_OBLIGATIONS:
            k_raw, v_raw = _split_first_unescaped(body, "=")
            card["open_obligations"][k_raw.strip()] = _unescape_atom(v_raw.strip())

    expected = {_SECTION_CHARACTERS, _SECTION_PAST_EVENTS, _SECTION_OPEN_OBLIGATIONS}
    if seen_sections != expected:
        raise SchemaValidationError(f"missing rendered state card sections: {sorted(expected - seen_sections)}")
    validate_state_card(card)
    return card


def render_continuation_prompt(
    *,
    book_setting: str,
    state_card: Mapping[str, Any],
    recap: str,
    prev_tail: str,
    beats: Sequence[Mapping[str, Any]],
    chapter_num: int,
    target_chars_min: int = 2000,
    target_chars_max: int = 4000,
) -> str:
    """Render the pure-Chinese document continuation prompt for LFM3-1.7B-Base (#113).

    Caller tokenizes with add_special_tokens=False so <|startoftext|> (ID 124894) is prepended once.
    """
    if chapter_num < 1:
        raise SchemaValidationError(f"chapter_num must be >= 1, got {chapter_num}")
    if target_chars_min <= 0 or target_chars_max < target_chars_min:
        raise SchemaValidationError(
            f"invalid target char range ({target_chars_min}, {target_chars_max})"
        )
    validate_state_card(state_card)
    validated_beats = validate_beats(list(beats))

    setting_text = book_setting.strip() or "无"
    recap_text = recap.strip() or "无"
    prev_tail_text = prev_tail.strip() or "无"
    card_text = render_state_card(state_card)

    beat_lines = [f"{i + 1}. {b['summary']}" for i, b in enumerate(validated_beats)]
    beat_lines.append(f"目标字数：{target_chars_min}–{target_chars_max}字")
    beats_block = "\n".join(beat_lines)

    prompt = (
        f"{SOT_TOKEN}"
        f"{BOOK_SETTING_HEADER}\n{setting_text}\n\n"
        f"{STATE_CARD_HEADER}\n{card_text}\n\n"
        f"{RECAP_HEADER}\n{recap_text}\n\n"
        f"{PREV_TAIL_HEADER}\n{prev_tail_text}\n\n"
        f"{CHAPTER_BEATS_HEADER}\n{beats_block}\n\n"
        f"[第{chapter_num}章 正文]\n"
    )
    for tok in FORBIDDEN_PROMPT_CONTROL_TOKENS:
        if tok in prompt:
            raise SchemaValidationError(f"forbidden control token {tok!r} found in continuation prompt")
    return prompt


@dataclass(frozen=True)
class ShortHorizonSlice:
    """One natural-paragraph-bounded SH-PRM short-horizon slice derived from a full chapter."""

    slice_idx: int
    para_start: int
    para_end: int
    prefix_para_end: int | None
    char_count: int
    local_beats: tuple[dict[str, Any], ...]


def slice_short_horizon(
    paragraphs: Sequence[str],
    beats: Sequence[Mapping[str, Any]],
    *,
    min_chars: int = 800,
    max_chars: int = 1500,
) -> list[ShortHorizonSlice]:
    """Partition a chapter along paragraph boundaries into 2-3 SH-PRM slices and map local beats.

    Never modifies paragraph text. Maps overlapping beats via (para_start, para_end) so short-horizon
    consistency training reuses full-chapter REER metadata with zero extra API calls.
    """
    n = len(paragraphs)
    if n == 0:
        raise SchemaValidationError("paragraphs must be non-empty")
    validated_beats = validate_beats(list(beats), num_paragraphs=n)
    lengths = [len(p) for p in paragraphs]
    total = sum(lengths)
    target_mid = (min_chars + max_chars) / 2.0

    # Choose optimal partition count k in {2, 3} (or 1 when chapter itself is short; clamped to n)
    if total <= max_chars or n == 1:
        k_candidates = [1]
    else:
        min_k = min(n, max(2, (total + max_chars - 1) // max_chars))
        max_k = max(min_k, min(n, max(3, total // max(1, min_chars))))
        k_candidates = list(range(min_k, max_k + 1))

    # Prefix sums for O(1) span length queries
    prefix = [0]
    for ln in lengths:
        prefix.append(prefix[-1] + ln)

    def span_len(a: int, b: int) -> int:
        return prefix[b + 1] - prefix[a]

    best_ranges: list[tuple[int, int]] | None = None
    best_cost = float("inf")

    for k in k_candidates:
        if k > n:
            continue
        # DP: dp[c][i] = min cost to partition paragraphs[0..i) into c non-empty slices
        inf = float("inf")
        dp = [[inf] * (n + 1) for _ in range(k + 1)]
        parent = [[-1] * (n + 1) for _ in range(k + 1)]
        dp[0][0] = 0.0
        for c in range(1, k + 1):
            for end in range(c, n - (k - c) + 1):
                for start in range(c - 1, end):
                    if dp[c - 1][start] == inf:
                        continue
                    slen = span_len(start, end - 1)
                    penalty = 0.0
                    if slen < min_chars:
                        penalty += 1e6 + (min_chars - slen) ** 2
                    elif slen > max_chars:
                        penalty += 1e6 + (slen - max_chars) ** 2
                    cost = dp[c - 1][start] + penalty + (slen - target_mid) ** 2
                    if cost < dp[c][end]:
                        dp[c][end] = cost
                        parent[c][end] = start
        # Prefer 2 or 3 slices slightly when both fit cleanly
        tie_break = 0.0 if k in (2, 3) else 5e4
        total_cost = dp[k][n] + tie_break
        if total_cost < best_cost:
            best_cost = total_cost
            ranges: list[tuple[int, int]] = []
            cur = n
            for c in range(k, 0, -1):
                st = parent[c][cur]
                ranges.append((st, cur - 1))
                cur = st
            ranges.reverse()
            best_ranges = ranges

    assert best_ranges is not None
    slices: list[ShortHorizonSlice] = []
    for idx, (p_start, p_end) in enumerate(best_ranges):
        local = tuple(
            b
            for b in validated_beats
            if not (b["para_end"] < p_start or b["para_start"] > p_end)
        )
        if not local:
            # Fallback to nearest beat by midpoint if paragraphs fall in a gap between beats
            mid = (p_start + p_end) / 2.0
            nearest = min(
                validated_beats,
                key=lambda b: abs(((b["para_start"] + b["para_end"]) / 2.0) - mid),
            )
            local = (nearest,)
        slices.append(
            ShortHorizonSlice(
                slice_idx=idx,
                para_start=p_start,
                para_end=p_end,
                prefix_para_end=p_start - 1 if p_start > 0 else None,
                char_count=span_len(p_start, p_end),
                local_beats=local,
            )
        )
    return slices
