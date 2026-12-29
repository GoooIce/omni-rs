#!/usr/bin/env python3
"""Atomic invocation & token `CostBudget` ledger aligned with `crates/omni-rsi` (ADR-0013).

Physical isolation contract (ADR-0013):
  - Rust `crates/omni-rsi` owns gradient-free closed-form internalization (zero `burn-autodiff`).
  - Python `experiments/lfm3_duplex/rsi/` owns full-duplex autonomous evolution.
  - Zero cross-language runtime coupling; instead, this module maintains exact JSON schema
    and state-transition isomorphism with `crates/omni-rsi/src/dual_loop/proposer.rs::CostBudget`:
      `{spent_calls, budget_calls, spent_tokens, budget_tokens, remaining_calls, remaining_tokens}`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, Mapping, Optional


class CostBudgetExhaustedError(RuntimeError):
    """Raised deterministically BEFORE dispatching an external call when budget is exhausted."""

    def __init__(
        self,
        message: str,
        *,
        budget_snapshot: Mapping[str, Any],
        requested_calls: int = 1,
        requested_tokens: int = 0,
        operation: str = "",
    ) -> None:
        super().__init__(message)
        self.budget_snapshot: Dict[str, Any] = dict(budget_snapshot)
        self.requested_calls: int = int(requested_calls)
        self.requested_tokens: int = int(requested_tokens)
        self.operation: str = str(operation)


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimator when an API omits `usage.total_tokens`.

    Uses a conservative bilingual heuristic (CJK characters ~1 token, ASCII words/chars
    ~1 token per 4 chars) with a minimum of 1 token for non-empty strings.
    """
    s = str(text or "").strip()
    if not s:
        return 0
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    other = len(s) - cjk
    return max(1, cjk + (other + 3) // 4)


@dataclass
class CostBudget:
    """Isomorphic mirror of `crates/omni-rsi/src/dual_loop/proposer.rs::CostBudget`."""

    spent_calls: int
    budget_calls: int
    spent_tokens: int
    budget_tokens: int
    remaining_calls: int
    remaining_tokens: int

    @classmethod
    def create(cls, budget_calls: int, budget_tokens: int) -> "CostBudget":
        bc = max(0, int(budget_calls))
        bt = max(0, int(budget_tokens))
        return cls(
            spent_calls=0,
            budget_calls=bc,
            spent_tokens=0,
            budget_tokens=bt,
            remaining_calls=bc,
            remaining_tokens=bt,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CostBudget":
        spent_calls = max(0, int(data.get("spent_calls", 0)))
        budget_calls = max(spent_calls, int(data.get("budget_calls", spent_calls)))
        spent_tokens = max(0, int(data.get("spent_tokens", 0)))
        budget_tokens = max(spent_tokens, int(data.get("budget_tokens", spent_tokens)))
        return cls(
            spent_calls=spent_calls,
            budget_calls=budget_calls,
            spent_tokens=spent_tokens,
            budget_tokens=budget_tokens,
            remaining_calls=max(0, budget_calls - spent_calls),
            remaining_tokens=max(0, budget_tokens - spent_tokens),
        )

    @classmethod
    def load_or_create(
        cls,
        path: Path,
        budget_calls: int,
        budget_tokens: int,
    ) -> "CostBudget":
        p = Path(path)
        bc = max(0, int(budget_calls))
        bt = max(0, int(budget_tokens))
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            loaded = cls.from_dict(raw)
            loaded.budget_calls = max(bc, loaded.spent_calls)
            loaded.budget_tokens = max(bt, loaded.spent_tokens)
            loaded.remaining_calls = max(0, loaded.budget_calls - loaded.spent_calls)
            loaded.remaining_tokens = max(0, loaded.budget_tokens - loaded.spent_tokens)
            return loaded
        return cls.create(bc, bt)

    def can_spend(self, min_calls: int = 1, min_tokens: int = 0) -> bool:
        return (
            self.remaining_calls >= max(0, int(min_calls))
            and self.remaining_tokens >= max(0, int(min_tokens))
        )

    def record_spend(self, calls: int, tokens: int) -> None:
        self.spent_calls += max(0, int(calls))
        self.spent_tokens += max(0, int(tokens))
        self.remaining_calls = max(0, self.budget_calls - self.spent_calls)
        self.remaining_tokens = max(0, self.budget_tokens - self.spent_tokens)

    def to_dict(self) -> Dict[str, int]:
        return {
            "spent_calls": int(self.spent_calls),
            "budget_calls": int(self.budget_calls),
            "spent_tokens": int(self.spent_tokens),
            "budget_tokens": int(self.budget_tokens),
            "remaining_calls": int(self.remaining_calls),
            "remaining_tokens": int(self.remaining_tokens),
        }

    def save_atomic(self, path: Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(tmp_path), str(p))
        except Exception:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise
        return p


class CostBudgetLedger:
    """Thread-safe atomic `CostBudget` guard mounted onto Magpie chat/TTS client seams."""

    def __init__(self, budget: CostBudget, *, path: Optional[Path] = None) -> None:
        self._budget = budget
        self.path: Optional[Path] = Path(path) if path is not None else None
        self._lock = threading.RLock()
        if self.path is not None and not self.path.is_file():
            self._budget.save_atomic(self.path)

    @classmethod
    def load_or_create(
        cls,
        path: Optional[Path],
        budget_calls: int,
        budget_tokens: int,
    ) -> "CostBudgetLedger":
        if path is not None:
            b = CostBudget.load_or_create(Path(path), budget_calls, budget_tokens)
            return cls(b, path=Path(path))
        return cls(CostBudget.create(budget_calls, budget_tokens), path=None)

    @property
    def budget(self) -> CostBudget:
        with self._lock:
            return CostBudget.from_dict(self._budget.to_dict())

    def can_spend(self, min_calls: int = 1, min_tokens: int = 0) -> bool:
        with self._lock:
            return self._budget.can_spend(min_calls, min_tokens)

    def preflight(
        self,
        min_calls: int = 1,
        min_tokens: int = 0,
        *,
        operation: str = "",
    ) -> None:
        """Deterministically block external requests before dispatch if budget cannot cover them."""
        with self._lock:
            if not self._budget.can_spend(min_calls, min_tokens):
                snap = self.snapshot()
                raise CostBudgetExhaustedError(
                    f"CostBudget exhausted before {operation or 'external_call'}: "
                    f"remaining_calls={snap['remaining_calls']}/{snap['budget_calls']} (need {min_calls}), "
                    f"remaining_tokens={snap['remaining_tokens']}/{snap['budget_tokens']} (need {min_tokens})",
                    budget_snapshot=snap,
                    requested_calls=min_calls,
                    requested_tokens=min_tokens,
                    operation=operation,
                )

    def charge(
        self,
        calls: int = 1,
        tokens: int = 0,
        *,
        operation: str = "",
    ) -> CostBudget:
        """Atomically record spent calls & tokens and persist immediately to disk when configured."""
        del operation  # reserved for future structured trace hooks
        with self._lock:
            self._budget.record_spend(calls, tokens)
            if self.path is not None:
                self._budget.save_atomic(self.path)
            return CostBudget.from_dict(self._budget.to_dict())

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            snap: Dict[str, Any] = dict(self._budget.to_dict())
            snap["exhausted"] = not self._budget.can_spend(1, 0) or (
                self._budget.budget_tokens > 0 and self._budget.remaining_tokens == 0
            )
            snap["path"] = str(self.path) if self.path is not None else None
            return snap
