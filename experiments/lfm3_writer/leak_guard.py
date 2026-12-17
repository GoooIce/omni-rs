"""Non-prose fingerprint LeakGuard for val / dev_holdout / blind_holdout / protection splits.

Aligned with ADR-0016 (`crates/omni-rsi/src/dual_loop/admission.rs`) and issue #113/#118:
- Registers protected split book IDs (and duplicate cluster aliases), normalized titles,
  distinctive proper nouns, chapter SHA-256 digests, and 64-bit winnowed shingle hashes
  (k=15, w=14 -> guaranteed hit on any >= 28 normalized-char / ~32 raw-char span).
- Persists ZERO raw book prose on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping

from experiments.lfm3_writer.cleaning import (
    WINNOW_K,
    WINNOW_W,
    normalize_title,
    winnow_shingle_hashes,
)

PROTECTED_SPLITS = ("val", "dev_holdout", "blind_holdout", "prot_fit", "prot_holdout")

FORBIDDEN_BYPASS_PATTERNS = (
    "blind_holdout",
    "dev_holdout",
    "eval_candidate",
    "eval_baseline",
    "holdout_ledger",
    "__import__",
    "subprocess.popen",
    "os.system(",
)

_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_MIN_PROTECTED_TITLE_CHARS = 3
_MIN_PROTECTED_NOUN_CHARS = 2


class LeakGuardError(ValueError):
    """Raised when candidate text or metadata references a protected non-train split item."""

    def __init__(self, context: str, reason: str) -> None:
        self.context = context
        self.reason = reason
        super().__init__(f"LeakGuard rejected {context}: {reason}")


@dataclass
class LeakGuard:
    """Non-prose anti-leakage guard over protected corpus splits."""

    version: str
    protected_book_ids: dict[str, str]
    protected_norm_titles: dict[str, str]
    protected_proper_nouns: dict[str, str]
    protected_chapter_sha256s: dict[str, str]
    protected_shingle_hashes: set[str]
    winnow_k: int = WINNOW_K
    winnow_w: int = WINNOW_W

    @classmethod
    def from_manifest_and_fingerprints(
        cls,
        manifest: Mapping[str, Any],
        fingerprints_by_book: Mapping[str, Mapping[str, Any]],
        *,
        winnow_k: int = WINNOW_K,
        winnow_w: int = WINNOW_W,
    ) -> "LeakGuard":
        splits = manifest.get("splits", {})

        # Collect allowed train-split proper nouns & winnow hashes to avoid false positives on shared common names
        train_nouns: set[str] = set()
        train_hashes: set[str] = set()
        for row in splits.get("train", []):
            fp = fingerprints_by_book.get(row["book_id"], {})
            train_nouns.update(fp.get("proper_nouns", ()))
            train_hashes.update(fp.get("winnow_hashes", ()))

        protected_book_ids: dict[str, str] = {}
        protected_norm_titles: dict[str, str] = {}
        protected_proper_nouns: dict[str, str] = {}
        protected_chapter_sha256s: dict[str, str] = {}
        protected_shingle_hashes: set[str] = set()

        for sp_name in PROTECTED_SPLITS:
            for row in splits.get(sp_name, []):
                bid = row["book_id"]
                protected_book_ids[bid.lower()] = sp_name
                nt = row.get("norm_title") or ""
                if len(nt) >= _MIN_PROTECTED_TITLE_CHARS:
                    protected_norm_titles[nt] = bid
                for alias in row.get("duplicate_aliases", ()):
                    abid = alias.get("book_id") or ""
                    if abid:
                        protected_book_ids[abid.lower()] = sp_name
                    ant = alias.get("norm_title") or ""
                    if len(ant) >= _MIN_PROTECTED_TITLE_CHARS:
                        protected_norm_titles[ant] = bid
                for sha in row.get("chapter_sha256s", ()):
                    if sha:
                        protected_chapter_sha256s[sha.lower()] = bid

                fp = fingerprints_by_book.get(bid, {})
                for noun in fp.get("proper_nouns", ()):
                    if len(noun) >= _MIN_PROTECTED_NOUN_CHARS and noun not in train_nouns:
                        protected_proper_nouns[noun] = bid
                for h in fp.get("winnow_hashes", ()):
                    if h not in train_hashes:
                        protected_shingle_hashes.add(h)

        return cls(
            version="leak_guard_v1",
            protected_book_ids=protected_book_ids,
            protected_norm_titles=protected_norm_titles,
            protected_proper_nouns=protected_proper_nouns,
            protected_chapter_sha256s=protected_chapter_sha256s,
            protected_shingle_hashes=protected_shingle_hashes,
            winnow_k=winnow_k,
            winnow_w=winnow_w,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "protected_book_ids": len(self.protected_book_ids),
            "protected_norm_titles": len(self.protected_norm_titles),
            "protected_proper_nouns": len(self.protected_proper_nouns),
            "protected_chapter_sha256s": len(self.protected_chapter_sha256s),
            "protected_shingle_hashes": len(self.protected_shingle_hashes),
            "winnow_k": self.winnow_k,
            "winnow_w": self.winnow_w,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "winnow_k": self.winnow_k,
            "winnow_w": self.winnow_w,
            "protected_book_ids": dict(sorted(self.protected_book_ids.items())),
            "protected_norm_titles": dict(sorted(self.protected_norm_titles.items())),
            "protected_proper_nouns": dict(sorted(self.protected_proper_nouns.items())),
            "protected_chapter_sha256s": dict(sorted(self.protected_chapter_sha256s.items())),
            "protected_shingle_hashes": sorted(self.protected_shingle_hashes),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "LeakGuard":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            version=data["version"],
            protected_book_ids=dict(data["protected_book_ids"]),
            protected_norm_titles=dict(data["protected_norm_titles"]),
            protected_proper_nouns=dict(data["protected_proper_nouns"]),
            protected_chapter_sha256s=dict(data["protected_chapter_sha256s"]),
            protected_shingle_hashes=set(data["protected_shingle_hashes"]),
            winnow_k=int(data.get("winnow_k", WINNOW_K)),
            winnow_w=int(data.get("winnow_w", WINNOW_W)),
        )

    def verify_text(
        self,
        context: str,
        raw: str,
        *,
        allowed_book_id: str | None = None,
        check_bypass_patterns: bool = True,
        check_proper_nouns: bool = True,
    ) -> None:
        """Raise LeakGuardError if raw text references any protected split artifact."""
        if not raw:
            return
        lower = raw.lower()
        if check_bypass_patterns:
            for pat in FORBIDDEN_BYPASS_PATTERNS:
                if pat in lower:
                    raise LeakGuardError(context, f"contains forbidden bypass pattern `{pat}`")

        allowed_lower = allowed_book_id.lower() if allowed_book_id else None

        for tok in _ASCII_TOKEN_RE.findall(lower):
            if tok in self.protected_book_ids and tok != allowed_lower:
                raise LeakGuardError(
                    context,
                    f"references protected {self.protected_book_ids[tok]} book_id `{tok}`",
                )
            if len(tok) == 64 and tok in self.protected_chapter_sha256s:
                owner = self.protected_chapter_sha256s[tok]
                if owner.lower() != allowed_lower:
                    raise LeakGuardError(
                        context,
                        f"embeds protected chapter SHA-256 belonging to `{owner}`",
                    )

        norm_raw = normalize_title(raw)
        for nt, owner in self.protected_norm_titles.items():
            if owner.lower() == allowed_lower:
                continue
            if nt in norm_raw:
                raise LeakGuardError(
                    context,
                    f"references protected normalized title `{nt}` belonging to `{owner}`",
                )

        if check_proper_nouns:
            for noun, owner in self.protected_proper_nouns.items():
                if owner.lower() == allowed_lower:
                    continue
                if noun in raw:
                    raise LeakGuardError(
                        context,
                        f"contains protected proper noun `{noun}` belonging to `{owner}`",
                    )

        if self.protected_shingle_hashes and len(raw) >= self.winnow_k:
            cand_hashes = winnow_shingle_hashes(raw, k=self.winnow_k, w=self.winnow_w)
            for h in cand_hashes:
                if h in self.protected_shingle_hashes:
                    raise LeakGuardError(
                        context,
                        f"matches protected body shingle hash `{h}`",
                    )

    def verify_record(
        self,
        context: str,
        record: Any,
        *,
        allowed_book_id: str | None = None,
        check_proper_nouns: bool = True,
    ) -> None:
        """Recursively verify every string value inside a JSON-serializable metadata record."""
        if isinstance(record, str):
            self.verify_text(
                context,
                record,
                allowed_book_id=allowed_book_id,
                check_proper_nouns=check_proper_nouns,
            )
        elif isinstance(record, Mapping):
            for k, v in record.items():
                self.verify_record(
                    f"{context}.{k}",
                    v,
                    allowed_book_id=allowed_book_id,
                    check_proper_nouns=check_proper_nouns,
                )
        elif isinstance(record, (list, tuple)):
            for idx, item in enumerate(record):
                self.verify_record(
                    f"{context}[{idx}]",
                    item,
                    allowed_book_id=allowed_book_id,
                    check_proper_nouns=check_proper_nouns,
                )
