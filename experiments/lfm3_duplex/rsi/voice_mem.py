#!/usr/bin/env python3
"""Lightweight Dual-Hemisphere `VoiceMemStore` (JSONL persistence + <5 ms bounded memory recall).

Designed for Wave 2C integration into Rust M3 `TurnPolicyHook::augment_route_context`
(`crates/lfm3-duplex/src/turn_core/policy.rs`):
  - Strictly pure-text, read-only summary recall at turn-routing boundaries; NEVER touches
    or intrudes on the 160 ms `LISTENING` audio stream or KV cache.
  - Output snippets strictly match M3 `RouteContextAugment` caps:
      * `MAX_POLICY_AUGMENT_SNIPPETS = 4`
      * `MAX_POLICY_SNIPPET_CHARS = 160`
  - Dual-hemisphere memory model:
      1. **Left Brain (`EntityFactEntry`)**: Schema-Entity personal facts
         `(entity_type, entity_name, attribute, value)`.
      2. **Right Brain (`PersonaPreferenceEntry`)**: Persona interaction preferences and
         pronunciation / speaking style `(category, key, preference)`.
  - Persists as append-only / upserted JSONL with deterministic in-memory inverted-index
    retrieval (< 5 ms even at full bounded capacity) and optional blind-benchmark zero-leakage
    enforcement.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

try:
    from .rsi_ledger import assert_zero_leakage, now_iso
except ImportError:
    from rsi_ledger import assert_zero_leakage, now_iso


VOICEMEM_SCHEMA_VERSION: str = "lfm3-duplex-voicemem-v1"
VOICEMEM_FILENAME: str = "voicemem_store.jsonl"

# Exact alignment with `crates/lfm3-duplex/src/turn_core/policy.rs::RouteContextAugment`
MAX_POLICY_AUGMENT_SNIPPETS: int = 4
MAX_POLICY_SNIPPET_CHARS: int = 160
DEFAULT_MAX_TOTAL_CHARS: int = MAX_POLICY_AUGMENT_SNIPPETS * MAX_POLICY_SNIPPET_CHARS
DEFAULT_MAX_ENTRIES_PER_HEMISPHERE: int = 512

HEMISPHERE_LEFT_ENTITY: str = "left_entity"
HEMISPHERE_RIGHT_PERSONA: str = "right_persona"

VALID_ENTITY_TYPES: Tuple[str, ...] = (
    "person",
    "project",
    "device",
    "schedule",
    "place",
    "domain_term",
    "other",
)
VALID_PERSONA_CATEGORIES: Tuple[str, ...] = (
    "pacing",
    "tone",
    "conciseness",
    "pronunciation",
    "style",
    "barge_in_tolerance",
    "other",
)

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_+#.-]{2,32}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def _assert_text_only(value: Any, name: str) -> str:
    """Enforce pure-text boundary: explicitly refuse audio bytes / buffers."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError(
            f"VoiceMemStore is strictly pure-text (never intrudes on LISTENING audio stream); "
            f"got binary {type(value).__name__} for `{name}`"
        )
    if not isinstance(value, str):
        raise TypeError(f"`{name}` must be str, got {type(value).__name__}")
    return value.strip()


def _tokenize_bilingual(text: str) -> Set[str]:
    """Fast deterministic bilingual tokenizer (ASCII words + CJK bigrams/unigrams)."""
    low = text.lower()
    tokens: Set[str] = set(_ASCII_TOKEN_RE.findall(low))
    for run in _CJK_RUN_RE.findall(low):
        n = len(run)
        if n == 1:
            tokens.add(run)
        else:
            for i in range(n - 1):
                tokens.add(run[i : i + 2])
            if n <= 4:
                tokens.add(run)
    return tokens


def _make_entry_id(prefix: str, natural_key: str) -> str:
    digest = hashlib.sha256(f"{prefix}:{natural_key}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _truncate_snippet(text: str, max_chars: int) -> str:
    s = " ".join(text.strip().split())
    if len(s) <= max_chars:
        return s
    if max_chars <= 1:
        return s[:max_chars]
    return s[: max_chars - 1].rstrip() + "…"


@dataclass(frozen=True)
class EntityFactEntry:
    """Left-brain Schema-Entity personal fact record."""

    entry_id: str
    entity_type: str
    entity_name: str
    attribute: str
    value: str
    confidence: float = 1.0
    salience: float = 1.0
    tags: Tuple[str, ...] = ()
    updated_utc: str = ""
    superseded: bool = False
    hemisphere: str = HEMISPHERE_LEFT_ENTITY
    schema_version: str = VOICEMEM_SCHEMA_VERSION

    def __post_init__(self) -> None:
        et = _assert_text_only(self.entity_type, "entity_type").lower() or "other"
        if et not in VALID_ENTITY_TYPES:
            et = "other"
        en = _assert_text_only(self.entity_name, "entity_name")
        attr = _assert_text_only(self.attribute, "attribute")
        val = _assert_text_only(self.value, "value")
        if not en or not attr or not val:
            raise ValueError("EntityFactEntry requires non-empty entity_name, attribute, and value")
        object.__setattr__(self, "entity_type", et)
        object.__setattr__(self, "entity_name", en)
        object.__setattr__(self, "attribute", attr)
        object.__setattr__(self, "value", val)
        object.__setattr__(self, "confidence", max(0.0, min(1.0, round(float(self.confidence), 4))))
        object.__setattr__(self, "salience", max(0.0, min(2.0, round(float(self.salience), 4))))
        object.__setattr__(self, "tags", tuple(sorted({str(t).strip() for t in self.tags if str(t).strip()})))

    @property
    def natural_key(self) -> Tuple[str, str, str]:
        return (self.entity_type.lower(), self.entity_name.lower(), self.attribute.lower())

    def render_summary(self, max_chars: int = MAX_POLICY_SNIPPET_CHARS) -> str:
        raw = f"[事实/{self.entity_type}] {self.entity_name}.{self.attribute}: {self.value}"
        return _truncate_snippet(raw, max_chars)

    def searchable_text(self) -> str:
        return f"{self.entity_type} {self.entity_name} {self.attribute} {self.value} {' '.join(self.tags)}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hemisphere": HEMISPHERE_LEFT_ENTITY,
            "entry_id": self.entry_id,
            "entity_type": self.entity_type,
            "entity_name": self.entity_name,
            "attribute": self.attribute,
            "value": self.value,
            "confidence": self.confidence,
            "salience": self.salience,
            "tags": list(self.tags),
            "updated_utc": self.updated_utc,
            "superseded": self.superseded,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EntityFactEntry":
        return cls(
            schema_version=str(raw.get("schema_version") or VOICEMEM_SCHEMA_VERSION),
            entry_id=str(raw["entry_id"]),
            entity_type=str(raw.get("entity_type") or "other"),
            entity_name=str(raw["entity_name"]),
            attribute=str(raw["attribute"]),
            value=str(raw["value"]),
            confidence=float(raw.get("confidence", 1.0)),
            salience=float(raw.get("salience", 1.0)),
            tags=tuple(str(t) for t in (raw.get("tags") or ())),
            updated_utc=str(raw.get("updated_utc") or ""),
            superseded=bool(raw.get("superseded", False)),
        )


@dataclass(frozen=True)
class PersonaPreferenceEntry:
    """Right-brain Persona interaction preference / speaking & pronunciation style record."""

    entry_id: str
    category: str
    key: str
    preference: str
    strength: float = 1.0
    tags: Tuple[str, ...] = ()
    updated_utc: str = ""
    superseded: bool = False
    hemisphere: str = HEMISPHERE_RIGHT_PERSONA
    schema_version: str = VOICEMEM_SCHEMA_VERSION

    def __post_init__(self) -> None:
        cat = _assert_text_only(self.category, "category").lower() or "other"
        if cat not in VALID_PERSONA_CATEGORIES:
            cat = "other"
        key = _assert_text_only(self.key, "key")
        pref = _assert_text_only(self.preference, "preference")
        if not key or not pref:
            raise ValueError("PersonaPreferenceEntry requires non-empty key and preference")
        object.__setattr__(self, "category", cat)
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "preference", pref)
        object.__setattr__(self, "strength", max(0.0, min(2.0, round(float(self.strength), 4))))
        object.__setattr__(self, "tags", tuple(sorted({str(t).strip() for t in self.tags if str(t).strip()})))

    @property
    def natural_key(self) -> Tuple[str, str]:
        return (self.category.lower(), self.key.lower())

    def render_summary(self, max_chars: int = MAX_POLICY_SNIPPET_CHARS) -> str:
        raw = f"[偏好/{self.category}] {self.key}: {self.preference}"
        return _truncate_snippet(raw, max_chars)

    def searchable_text(self) -> str:
        return f"{self.category} {self.key} {self.preference} {' '.join(self.tags)}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hemisphere": HEMISPHERE_RIGHT_PERSONA,
            "entry_id": self.entry_id,
            "category": self.category,
            "key": self.key,
            "preference": self.preference,
            "strength": self.strength,
            "tags": list(self.tags),
            "updated_utc": self.updated_utc,
            "superseded": self.superseded,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PersonaPreferenceEntry":
        return cls(
            schema_version=str(raw.get("schema_version") or VOICEMEM_SCHEMA_VERSION),
            entry_id=str(raw["entry_id"]),
            category=str(raw.get("category") or "other"),
            key=str(raw["key"]),
            preference=str(raw["preference"]),
            strength=float(raw.get("strength", 1.0)),
            tags=tuple(str(t) for t in (raw.get("tags") or ())),
            updated_utc=str(raw.get("updated_utc") or ""),
            superseded=bool(raw.get("superseded", False)),
        )


@dataclass(frozen=True)
class VoiceMemRecallResult:
    """Strictly bounded top-k text summary bundle aligned with M3 `RouteContextAugment`."""

    query_text: str
    snippets: Tuple[str, ...]
    left_hits: Tuple[EntityFactEntry, ...]
    right_hits: Tuple[PersonaPreferenceEntry, ...]
    elapsed_ms: float
    total_chars: int

    def to_route_augment_payload(self) -> Dict[str, Any]:
        """Serialize into the exact bounded snippet payload consumed by M3 `TurnPolicyHook`."""
        return {
            "snippets": list(self.snippets),
            "max_snippets": MAX_POLICY_AUGMENT_SNIPPETS,
            "max_snippet_chars": MAX_POLICY_SNIPPET_CHARS,
            "total_chars": self.total_chars,
            "left_hit_ids": [e.entry_id for e in self.left_hits],
            "right_hit_ids": [e.entry_id for e in self.right_hits],
            "elapsed_ms": round(self.elapsed_ms, 4),
        }


class VoiceMemStore:
    """JSONL-persisted, <5 ms in-memory dual-hemisphere personal fact & persona preference store."""

    def __init__(
        self,
        path: Optional[Path] = None,
        *,
        enforce_zero_leakage: bool = True,
        max_entries_per_hemisphere: int = DEFAULT_MAX_ENTRIES_PER_HEMISPHERE,
    ) -> None:
        self._path: Optional[Path] = None
        if path is not None:
            p = Path(path)
            self._path = p if p.suffix == ".jsonl" else (p / VOICEMEM_FILENAME)
        self._enforce_zero_leakage = bool(enforce_zero_leakage)
        self._max_per_hemi = max(1, int(max_entries_per_hemisphere))

        # Active in-memory maps keyed by entry_id
        self._left: Dict[str, EntityFactEntry] = {}
        self._right: Dict[str, PersonaPreferenceEntry] = {}
        self._left_by_key: Dict[Tuple[str, str, str], str] = {}
        self._right_by_key: Dict[Tuple[str, str], str] = {}

        # Pre-tokenized inverted index for <5 ms memory recall
        self._left_tokens: Dict[str, Set[str]] = {}
        self._right_tokens: Dict[str, Set[str]] = {}
        self._left_inverted: Dict[str, Set[str]] = {}
        self._right_inverted: Dict[str, Set[str]] = {}

        if self._path is not None and self._path.is_file():
            self._load_from_jsonl()

    @property
    def path(self) -> Optional[Path]:
        return self._path

    @property
    def left_count(self) -> int:
        return len(self._left)

    @property
    def right_count(self) -> int:
        return len(self._right)

    def _index_entry(self, hemisphere: str, entry_id: str, text: str) -> None:
        tok_map = self._left_tokens if hemisphere == HEMISPHERE_LEFT_ENTITY else self._right_tokens
        inv = self._left_inverted if hemisphere == HEMISPHERE_LEFT_ENTITY else self._right_inverted
        old_toks = tok_map.pop(entry_id, None)
        if old_toks:
            for t in old_toks:
                postings = inv.get(t)
                if postings is not None:
                    postings.discard(entry_id)
                    if not postings:
                        inv.pop(t, None)
        new_toks = _tokenize_bilingual(text)
        tok_map[entry_id] = new_toks
        for t in new_toks:
            inv.setdefault(t, set()).add(entry_id)

    def _remove_index_entry(self, hemisphere: str, entry_id: str) -> None:
        tok_map = self._left_tokens if hemisphere == HEMISPHERE_LEFT_ENTITY else self._right_tokens
        inv = self._left_inverted if hemisphere == HEMISPHERE_LEFT_ENTITY else self._right_inverted
        old_toks = tok_map.pop(entry_id, None)
        if old_toks:
            for t in old_toks:
                postings = inv.get(t)
                if postings is not None:
                    postings.discard(entry_id)
                    if not postings:
                        inv.pop(t, None)

    def _append_jsonl_record(self, payload: Mapping[str, Any]) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")

    def _enforce_capacity(self, hemisphere: str) -> None:
        if hemisphere == HEMISPHERE_LEFT_ENTITY:
            while len(self._left) > self._max_per_hemi:
                # Evict lowest salience*confidence oldest entry
                victim_id = min(
                    self._left.keys(),
                    key=lambda eid: (
                        self._left[eid].salience * self._left[eid].confidence,
                        self._left[eid].updated_utc,
                        eid,
                    ),
                )
                victim = self._left.pop(victim_id)
                self._left_by_key.pop(victim.natural_key, None)
                self._remove_index_entry(HEMISPHERE_LEFT_ENTITY, victim_id)
        else:
            while len(self._right) > self._max_per_hemi:
                victim_id = min(
                    self._right.keys(),
                    key=lambda eid: (
                        self._right[eid].strength,
                        self._right[eid].updated_utc,
                        eid,
                    ),
                )
                victim = self._right.pop(victim_id)
                self._right_by_key.pop(victim.natural_key, None)
                self._remove_index_entry(HEMISPHERE_RIGHT_PERSONA, victim_id)

    def _load_from_jsonl(self) -> None:
        assert self._path is not None
        for line in self._path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            hemi = str(obj.get("hemisphere") or "")
            if hemi == HEMISPHERE_LEFT_ENTITY:
                ent = EntityFactEntry.from_dict(obj)
                if ent.superseded:
                    self._left.pop(ent.entry_id, None)
                    self._remove_index_entry(HEMISPHERE_LEFT_ENTITY, ent.entry_id)
                    if self._left_by_key.get(ent.natural_key) == ent.entry_id:
                        self._left_by_key.pop(ent.natural_key, None)
                else:
                    old_id = self._left_by_key.get(ent.natural_key)
                    if old_id and old_id != ent.entry_id:
                        self._left.pop(old_id, None)
                        self._remove_index_entry(HEMISPHERE_LEFT_ENTITY, old_id)
                    self._left[ent.entry_id] = ent
                    self._left_by_key[ent.natural_key] = ent.entry_id
                    self._index_entry(HEMISPHERE_LEFT_ENTITY, ent.entry_id, ent.searchable_text())
                    self._enforce_capacity(HEMISPHERE_LEFT_ENTITY)
            elif hemi == HEMISPHERE_RIGHT_PERSONA:
                pref = PersonaPreferenceEntry.from_dict(obj)
                if pref.superseded:
                    self._right.pop(pref.entry_id, None)
                    self._remove_index_entry(HEMISPHERE_RIGHT_PERSONA, pref.entry_id)
                    if self._right_by_key.get(pref.natural_key) == pref.entry_id:
                        self._right_by_key.pop(pref.natural_key, None)
                else:
                    old_id = self._right_by_key.get(pref.natural_key)
                    if old_id and old_id != pref.entry_id:
                        self._right.pop(old_id, None)
                        self._remove_index_entry(HEMISPHERE_RIGHT_PERSONA, old_id)
                    self._right[pref.entry_id] = pref
                    self._right_by_key[pref.natural_key] = pref.entry_id
                    self._index_entry(HEMISPHERE_RIGHT_PERSONA, pref.entry_id, pref.searchable_text())
                    self._enforce_capacity(HEMISPHERE_RIGHT_PERSONA)

    def upsert_entity_fact(
        self,
        *,
        entity_type: str,
        entity_name: str,
        attribute: str,
        value: str,
        confidence: float = 1.0,
        salience: float = 1.0,
        tags: Sequence[str] = (),
    ) -> EntityFactEntry:
        """Insert or update one Left-Brain Schema-Entity personal fact."""
        en = _assert_text_only(entity_name, "entity_name")
        attr = _assert_text_only(attribute, "attribute")
        val = _assert_text_only(value, "value")
        et = _assert_text_only(entity_type, "entity_type").lower() or "other"
        if et not in VALID_ENTITY_TYPES:
            et = "other"

        if self._enforce_zero_leakage:
            assert_zero_leakage(
                [{"id": f"{et}:{en}:{attr}", "text": f"{en} {attr} {val}", "user_text": val}],
                context="voicemem_left_entity",
            )

        nat_key = (et, en.lower(), attr.lower())
        eid = _make_entry_id("ent", f"{et}|{en.lower()}|{attr.lower()}")
        entry = EntityFactEntry(
            entry_id=eid,
            entity_type=et,
            entity_name=en,
            attribute=attr,
            value=val,
            confidence=confidence,
            salience=salience,
            tags=tuple(tags),
            updated_utc=now_iso(),
            superseded=False,
        )
        old_id = self._left_by_key.get(nat_key)
        if old_id and old_id != eid:
            self._left.pop(old_id, None)
            self._remove_index_entry(HEMISPHERE_LEFT_ENTITY, old_id)
        self._left[eid] = entry
        self._left_by_key[nat_key] = eid
        self._index_entry(HEMISPHERE_LEFT_ENTITY, eid, entry.searchable_text())
        self._enforce_capacity(HEMISPHERE_LEFT_ENTITY)
        self._append_jsonl_record(entry.to_dict())
        return entry

    def upsert_persona_preference(
        self,
        *,
        category: str,
        key: str,
        preference: str,
        strength: float = 1.0,
        tags: Sequence[str] = (),
    ) -> PersonaPreferenceEntry:
        """Insert or update one Right-Brain Persona interaction / pronunciation preference."""
        cat = _assert_text_only(category, "category").lower() or "other"
        if cat not in VALID_PERSONA_CATEGORIES:
            cat = "other"
        k = _assert_text_only(key, "key")
        pref_text = _assert_text_only(preference, "preference")

        if self._enforce_zero_leakage:
            assert_zero_leakage(
                [{"id": f"{cat}:{k}", "text": f"{k} {pref_text}", "user_text": pref_text}],
                context="voicemem_right_persona",
            )

        nat_key = (cat, k.lower())
        eid = _make_entry_id("per", f"{cat}|{k.lower()}")
        entry = PersonaPreferenceEntry(
            entry_id=eid,
            category=cat,
            key=k,
            preference=pref_text,
            strength=strength,
            tags=tuple(tags),
            updated_utc=now_iso(),
            superseded=False,
        )
        old_id = self._right_by_key.get(nat_key)
        if old_id and old_id != eid:
            self._right.pop(old_id, None)
            self._remove_index_entry(HEMISPHERE_RIGHT_PERSONA, old_id)
        self._right[eid] = entry
        self._right_by_key[nat_key] = eid
        self._index_entry(HEMISPHERE_RIGHT_PERSONA, eid, entry.searchable_text())
        self._enforce_capacity(HEMISPHERE_RIGHT_PERSONA)
        self._append_jsonl_record(entry.to_dict())
        return entry

    def ingest_preference_events(
        self,
        preference_events: Sequence[Mapping[str, Any]],
    ) -> int:
        """Ingest sanitized `daily_flywheel.py` micro-feedback events into Right-Brain persona memory."""
        added = 0
        for row in preference_events:
            if not isinstance(row, Mapping):
                continue
            cat = str(row.get("category") or "other").strip().lower()
            phrase = str(row.get("matched_phrase") or row.get("user_text") or "").strip()
            if not phrase:
                continue
            key = f"micro_feedback_{cat}"
            self.upsert_persona_preference(
                category=cat,
                key=key,
                preference=phrase[:120],
                strength=1.0,
                tags=("flywheel", cat),
            )
            added += 1
        return added

    def list_left_facts(self) -> List[EntityFactEntry]:
        return list(self._left.values())

    def list_right_preferences(self) -> List[PersonaPreferenceEntry]:
        return list(self._right.values())

    def retrieve_top_k(
        self,
        query_text: str,
        *,
        top_k: int = MAX_POLICY_AUGMENT_SNIPPETS,
        max_snippet_chars: int = MAX_POLICY_SNIPPET_CHARS,
        max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
        include_left: bool = True,
        include_right: bool = True,
        always_include_persona_top: int = 1,
    ) -> VoiceMemRecallResult:
        """Fast (<5 ms in-memory), strictly bounded top-k text summary recall for M3 `TurnPolicyHook`.

        Guarantees:
          - Rejects binary audio input (`TypeError`) so `LISTENING` audio streams are never touched.
          - Returns at most `min(top_k, MAX_POLICY_AUGMENT_SNIPPETS)` snippets.
          - Every snippet has `len(s) <= min(max_snippet_chars, MAX_POLICY_SNIPPET_CHARS)`.
          - Total character budget across returned snippets never exceeds `max_total_chars`.
        """
        t0 = time.perf_counter()
        q = _assert_text_only(query_text, "query_text")
        q_low = q.lower()
        q_tokens = _tokenize_bilingual(q)

        capped_k = max(0, min(int(top_k), MAX_POLICY_AUGMENT_SNIPPETS))
        capped_snip = max(16, min(int(max_snippet_chars), MAX_POLICY_SNIPPET_CHARS))
        capped_total = max(capped_snip, int(max_total_chars))

        if capped_k == 0:
            return VoiceMemRecallResult(
                query_text=q,
                snippets=(),
                left_hits=(),
                right_hits=(),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                total_chars=0,
            )

        # Candidate gathering via inverted index (O(|q_tokens| * avg_posting))
        left_scores: Dict[str, float] = {}
        if include_left and self._left:
            cand_left: Set[str] = set()
            for tok in q_tokens:
                postings = self._left_inverted.get(tok)
                if postings:
                    cand_left.update(postings)
            for eid in cand_left:
                ent = self._left[eid]
                overlap = len(q_tokens & self._left_tokens.get(eid, set()))
                exact_boost = 4.0 if (ent.entity_name.lower() in q_low and len(ent.entity_name) >= 2) else 0.0
                score = (float(overlap) + exact_boost) * (0.5 + 0.5 * ent.confidence) * max(0.25, ent.salience)
                if score > 0.0:
                    left_scores[eid] = score

        right_scores: Dict[str, float] = {}
        if include_right and self._right:
            cand_right: Set[str] = set()
            for tok in q_tokens:
                postings = self._right_inverted.get(tok)
                if postings:
                    cand_right.update(postings)
            for eid in cand_right:
                pref = self._right[eid]
                overlap = len(q_tokens & self._right_tokens.get(eid, set()))
                exact_boost = 4.0 if (pref.key.lower() in q_low and len(pref.key) >= 2) else 0.0
                score = (float(overlap) + exact_boost) * max(0.25, pref.strength)
                if score > 0.0:
                    right_scores[eid] = score

        # Build unified ranked shortlist while optionally preserving top right-brain persona style slot
        selected_left: List[EntityFactEntry] = []
        selected_right: List[PersonaPreferenceEntry] = []
        snippets: List[str] = []
        used_chars = 0

        ranked_items: List[Tuple[float, str, str]] = []
        for eid, sc in left_scores.items():
            ranked_items.append((sc, HEMISPHERE_LEFT_ENTITY, eid))
        for eid, sc in right_scores.items():
            ranked_items.append((sc, HEMISPHERE_RIGHT_PERSONA, eid))
        ranked_items.sort(key=lambda t: (t[0], t[2]), reverse=True)

        # If right-brain persona preferences exist and query had no direct persona hit,
        # reserve up to `always_include_persona_top` highest-strength style preference(s).
        forced_right_ids: List[str] = []
        if include_right and always_include_persona_top > 0 and self._right:
            already_top_right = [eid for _, hemi, eid in ranked_items[:capped_k] if hemi == HEMISPHERE_RIGHT_PERSONA]
            if not already_top_right:
                strongest = sorted(
                    self._right.values(),
                    key=lambda p: (p.strength, p.updated_utc, p.entry_id),
                    reverse=True,
                )[: min(int(always_include_persona_top), capped_k)]
                forced_right_ids = [p.entry_id for p in strongest]

        def _try_add(hemi: str, eid: str) -> bool:
            nonlocal used_chars
            if len(snippets) >= capped_k:
                return False
            if hemi == HEMISPHERE_LEFT_ENTITY:
                ent = self._left[eid]
                if ent in selected_left:
                    return False
                snip = ent.render_summary(capped_snip)
            else:
                pref = self._right[eid]
                if pref in selected_right:
                    return False
                snip = pref.render_summary(capped_snip)
            if used_chars + len(snip) > capped_total:
                rem = capped_total - used_chars
                if rem < 16:
                    return False
                snip = _truncate_snippet(snip, rem)
            snippets.append(snip)
            used_chars += len(snip)
            if hemi == HEMISPHERE_LEFT_ENTITY:
                selected_left.append(self._left[eid])
            else:
                selected_right.append(self._right[eid])
            return True

        # Leave room for forced right-brain persona slot(s) if needed
        main_quota = max(0, capped_k - len(forced_right_ids))
        for _, hemi, eid in ranked_items:
            if len(snippets) >= main_quota:
                break
            _try_add(hemi, eid)

        for eid in forced_right_ids:
            _try_add(HEMISPHERE_RIGHT_PERSONA, eid)

        # Fill any remaining slots from ranked_items if forced list was shorter
        for _, hemi, eid in ranked_items:
            if len(snippets) >= capped_k:
                break
            _try_add(hemi, eid)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VoiceMemRecallResult(
            query_text=q,
            snippets=tuple(snippets),
            left_hits=tuple(selected_left),
            right_hits=tuple(selected_right),
            elapsed_ms=elapsed_ms,
            total_chars=used_chars,
        )
