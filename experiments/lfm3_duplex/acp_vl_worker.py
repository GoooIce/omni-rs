#!/usr/bin/env python3
"""Thin resident Tier 2B ACP JSON-RPC 2.0 `stdio` worker backed by `VisualGroundingHarness`.

Implements the exact 6-method ACP `stdio` wire contract consumed by
`crates/lfm3-duplex/src/execution/background.rs`:
  - `initialize` (idempotent; calls `VisualGroundingHarness.warm_up()` once and stays resident)
  - `session/new`
  - `session/prompt` (thin ACP + Side-effect gate shell over `propose_step` / `verify_step`)
  - `session/update` (progress notifications)
  - `session/request_permission` (reverse JSON-RPC gate before any mutating action)
  - `session/cancel` (immediate cooperative abort via dedicated stdin reader thread)

Hard invariants (`ADR-0025`):
  - `stdout` carries ONLY valid NDJSON JSON-RPC 2.0 lines; OS `fd 1` is isolated before torch import.
  - Default mode is `--dry-run` (zero OS mouse/keyboard side effects). Live desktop input
    requires explicit `--execute-live` AND `session/request_permission` returning
    `outcome == "selected"` with `optionId == "allow_once"` AND pre-execute cancel re-check.
  - Structural isolation: `VisualGroundingHarness` NEVER receives `live_executor` or Quartz input.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from visual_grounding import (  # noqa: E402
    ALLOWED_HOTKEY_TOKENS,
    ALLOWED_SCROLL_DIRECTIONS,
    DEFAULT_OMNI_MODEL_DIR,
    DEFAULT_PREVIEW_DIR,
    DEFAULT_RES,
    DEFAULT_VL_MODEL_DIR,
    ESCALATION_RES,
    FULL_ATTENTION_LAYERS,
    GUI_SYSTEM_PROMPT,
    MAX_SPOKEN_SUMMARY_CHARS,
    POSITIVE_REPLACEMENT_MARKERS,
    SMALL_TARGET_KEYWORDS,
    VERBAL_CORRECTION_CUES,
    AttentionGateSummary,
    AttentionTelemetry,
    Block0Anchor,
    CropWindow,
    ExecutionReceipt,
    GroundedProposal,
    GroundingPolicy,
    GroundingState,
    Lfm3VlPredictor,
    LumaGrid,
    MacOsScreenCaptureAdapter,
    MockVlPredictor,
    ReplayScreenAdapter,
    ReplaySourceEmptyError,
    ScreenCapturePort,
    ScreenshotSource,
    StepRequest,
    StepVerification,
    VisualGroundingHarness,
    VlPrediction,
    VlPredictorPort,
    WarmupReport,
    _log,
    compute_luma_diff,
    compute_target_patch_mass,
    extract_correction_focus,
    image_digest,
    norm_to_logical_px,
    parse_gui_action,
    query_macos_logical_display_size,
    save_annotated_preview,
    should_escalate_resolution,
    truncate_spoken_summary,
)

DEFAULT_MAX_STEPS = 5

# Complete macOS HIToolbox virtual keycode table covering every non-modifier token in
# `ALLOWED_HOTKEY_TOKENS` (`Carbon/HIToolbox/Events.h` US-ANSI layout).
MACOS_MODIFIER_TOKENS = frozenset({"command", "cmd", "shift", "alt", "option", "ctrl", "control"})
MACOS_VIRTUAL_KEYCODES: dict[str, int] = {
    "a": 0x00,
    "s": 0x01,
    "d": 0x02,
    "f": 0x03,
    "h": 0x04,
    "g": 0x05,
    "z": 0x06,
    "x": 0x07,
    "c": 0x08,
    "v": 0x09,
    "b": 0x0B,
    "q": 0x0C,
    "w": 0x0D,
    "e": 0x0E,
    "r": 0x0F,
    "y": 0x10,
    "t": 0x11,
    "1": 0x12,
    "2": 0x13,
    "3": 0x14,
    "4": 0x15,
    "6": 0x16,
    "5": 0x17,
    "9": 0x19,
    "7": 0x1A,
    "8": 0x1C,
    "0": 0x1D,
    "o": 0x1F,
    "u": 0x20,
    "i": 0x22,
    "p": 0x23,
    "enter": 0x24,
    "return": 0x24,
    "l": 0x25,
    "j": 0x26,
    "k": 0x28,
    "n": 0x2D,
    "m": 0x2E,
    "tab": 0x30,
    "space": 0x31,
    "backspace": 0x33,
    "escape": 0x35,
    "esc": 0x35,
    "f5": 0x60,
    "f6": 0x61,
    "f7": 0x62,
    "f3": 0x63,
    "f8": 0x64,
    "f9": 0x65,
    "f11": 0x67,
    "f10": 0x6D,
    "f12": 0x6F,
    "delete": 0x75,
    "f4": 0x76,
    "f2": 0x78,
    "f1": 0x7A,
    "left": 0x7B,
    "right": 0x7C,
    "down": 0x7D,
    "up": 0x7E,
}


def chunk_utf16_units(text: str, max_units: int = 16) -> list[str]:
    """Splits `text` into chunks whose UTF-16LE code-unit count never exceeds `max_units`
    (macOS Quartz `CGEventKeyboardSetUnicodeString` silently truncates strings over 20 UTF-16
    code units)."""
    chunks: list[str] = []
    cur: list[str] = []
    cur_units = 0
    for ch in text:
        u = len(ch.encode("utf-16-le")) // 2
        if cur and cur_units + u > max_units:
            chunks.append("".join(cur))
            cur = [ch]
            cur_units = u
        else:
            cur.append(ch)
            cur_units += u
    if cur:
        chunks.append("".join(cur))
    return chunks


def resolve_macos_hotkey(keys: list[str]) -> tuple[int, list[str]]:
    """Resolves a validated `hotkey` token list into `(virtual_keycode, modifier_names)`."""
    mods: list[str] = []
    primary: Optional[str] = None
    for tok in keys:
        t = tok.strip().lower()
        if t in MACOS_MODIFIER_TOKENS:
            mods.append(t)
        else:
            primary = t
    if primary is None or primary not in MACOS_VIRTUAL_KEYCODES:
        raise ValueError(f"hotkey missing supported primary virtual keycode: {keys!r}")
    return MACOS_VIRTUAL_KEYCODES[primary], mods


def execute_live_macos_action(action: dict[str, Any], px_xy: Optional[tuple[int, int]]) -> None:
    """Explicit opt-in only (`--execute-live`) single macOS Quartz CGEvent dispatch (zero
    osascript; full Quartz virtual-keycode hotkey and <=16 UTF-16 unit chunked typing)."""
    import Quartz  # type: ignore

    act = action["action"]
    if act == "click" and px_xy is not None:
        x, y = float(px_xy[0]), float(px_xy[1])
        pt = (x, y)
        ev_move = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, pt, Quartz.kCGMouseButtonLeft)
        ev_down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, pt, Quartz.kCGMouseButtonLeft)
        ev_up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, pt, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_move)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)
    elif act == "scroll":
        direction = action["direction"]
        dy = -5 if direction == "down" else (5 if direction == "up" else 0)
        dx = -5 if direction == "right" else (5 if direction == "left" else 0)
        ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, dy, dx)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
    elif act == "type":
        for chunk in chunk_utf16_units(action["text"], max_units=16):
            utf16_len = len(chunk.encode("utf-16-le")) // 2
            ev_down = Quartz.CGEventCreateKeyboardEvent(None, 0, True)
            Quartz.CGEventKeyboardSetUnicodeString(ev_down, utf16_len, chunk)
            ev_up = Quartz.CGEventCreateKeyboardEvent(None, 0, False)
            Quartz.CGEventKeyboardSetUnicodeString(ev_up, utf16_len, chunk)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)
    elif act == "hotkey":
        keycode, mods = resolve_macos_hotkey(action["keys"])
        flag_map = {
            "command": Quartz.kCGEventFlagMaskCommand,
            "cmd": Quartz.kCGEventFlagMaskCommand,
            "shift": Quartz.kCGEventFlagMaskShift,
            "alt": Quartz.kCGEventFlagMaskAlternate,
            "option": Quartz.kCGEventFlagMaskAlternate,
            "ctrl": Quartz.kCGEventFlagMaskControl,
            "control": Quartz.kCGEventFlagMaskControl,
        }
        flags = 0
        for m in mods:
            flags |= flag_map.get(m, 0)
        ev_down = Quartz.CGEventCreateKeyboardEvent(None, keycode, True)
        if flags:
            Quartz.CGEventSetFlags(ev_down, flags)
        ev_up = Quartz.CGEventCreateKeyboardEvent(None, keycode, False)
        if flags:
            Quartz.CGEventSetFlags(ev_up, flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)
    time.sleep(0.35)


@dataclass
class _PermWaiter:
    session_id: str
    event: threading.Event = field(default_factory=threading.Event)
    response: Optional[dict[str, Any]] = None
    cancelled: bool = False


@dataclass
class SessionState:
    session_id: str
    cwd: str
    grounding: GroundingState = field(default_factory=GroundingState)
    cancelled: threading.Event = field(default_factory=threading.Event)


class AcpVlWorkerServer:
    """Resident NDJSON JSON-RPC 2.0 ACP worker server with dedicated stdin reader thread.

    Owns the frozen 6-method ACP wire, unconditional Side-effect gate (`session/request_permission`),
    and live Quartz execution; delegates all visual perception, GQA attention gating, crop
    re-grounding, and post-action verification across Seam C to `VisualGroundingHarness`.
    """

    def __init__(
        self,
        predictor: VlPredictorPort,
        screenshot_source: ScreenCapturePort,
        *,
        dry_run: bool = True,
        preview_dir: Optional[Path] = Path(DEFAULT_PREVIEW_DIR),
        trace_out: Optional[Path] = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        stdin_stream: Any = None,
        stdout_stream: Any = None,
        live_executor: Callable[[dict[str, Any], Optional[tuple[int, int]]], None] = execute_live_macos_action,
        policy: Optional[GroundingPolicy] = None,
        disable_attention_gate: bool = False,
    ) -> None:
        self.predictor = predictor
        self.screenshot_source = screenshot_source
        self.dry_run = dry_run
        self.preview_dir = preview_dir
        self.trace_out = trace_out
        self.max_steps = max(1, max_steps)
        self._stdin = stdin_stream if stdin_stream is not None else sys.stdin
        self._stdout = stdout_stream if stdout_stream is not None else sys.stdout
        self._live_executor = live_executor

        base_policy = policy if policy is not None else GroundingPolicy(preview_dir=preview_dir)
        effective_policy = replace(
            base_policy,
            preview_dir=preview_dir if policy is None else base_policy.preview_dir,
            attention_gate_enabled=(
                False if disable_attention_gate else base_policy.attention_gate_enabled
            ),
        )
        # Structural isolation: `self.harness` NEVER receives `self._live_executor`!
        self.harness = VisualGroundingHarness(predictor, screenshot_source, effective_policy)

        self._write_lock = threading.Lock()
        self._req_queue: queue.Queue[Optional[dict[str, Any]]] = queue.Queue()
        self._perm_lock = threading.Lock()
        self._perm_waiters: dict[int, _PermWaiter] = {}
        self._sessions: dict[str, SessionState] = {}
        self._active_session_lock = threading.Lock()
        self._active_session: Optional[SessionState] = None
        self._session_seq = 0
        self._perm_rpc_id = 1000
        self._initialized = False
        self._eof = threading.Event()

    def _send(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._write_lock:
            self._stdout.write(line)
            self._stdout.flush()

    def _append_trace(self, entry: dict[str, Any]) -> None:
        if self.trace_out is None:
            return
        self.trace_out.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _stdin_reader_loop(self) -> None:
        try:
            for raw in self._stdin:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception as exc:
                    _log(f"Ignoring invalid JSON on stdin: {exc}")
                    continue
                if not isinstance(msg, dict):
                    continue
                method = msg.get("method")
                if method == "session/cancel":
                    sid = (msg.get("params") or {}).get("sessionId")
                    _log(f"Received session/cancel for sessionId={sid}")
                    with self._active_session_lock:
                        if self._active_session is not None and (
                            sid is None or self._active_session.session_id == sid
                        ):
                            self._active_session.cancelled.set()
                        if sid in self._sessions:
                            self._sessions[sid].cancelled.set()
                    with self._perm_lock:
                        for waiter in self._perm_waiters.values():
                            if sid is None or waiter.session_id == sid:
                                waiter.cancelled = True
                                waiter.event.set()
                    continue

                if method is None and "id" in msg:
                    resp_id = msg.get("id")
                    with self._perm_lock:
                        waiter = self._perm_waiters.get(resp_id)
                        if waiter is not None:
                            waiter.response = msg
                            waiter.event.set()
                    continue

                self._req_queue.put(msg)
        finally:
            self._eof.set()
            with self._active_session_lock:
                if self._active_session is not None:
                    self._active_session.cancelled.set()
            with self._perm_lock:
                for waiter in self._perm_waiters.values():
                    waiter.cancelled = True
                    waiter.event.set()
            self._req_queue.put(None)

    def _emit_update(self, session_id: str, text: str) -> None:
        self._send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {"content": {"text": truncate_spoken_summary(text)}},
                },
            }
        )

    def _request_permission(
        self,
        session: SessionState,
        title: str,
        description: str,
    ) -> tuple[bool, str]:
        """Sends reverse `session/request_permission` scoped strictly by `rpc_id`."""
        self._perm_rpc_id += 1
        rpc_id = self._perm_rpc_id
        waiter = _PermWaiter(session_id=session.session_id)
        with self._perm_lock:
            self._perm_waiters[rpc_id] = waiter
        try:
            if session.cancelled.is_set() or self._eof.is_set():
                return False, "session_cancelled"
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": session.session_id,
                        "toolCall": {
                            "title": title,
                            "description": description,
                        },
                    },
                }
            )
            while True:
                if session.cancelled.is_set() or waiter.cancelled or self._eof.is_set():
                    session.cancelled.set()
                    return False, "session_cancelled"
                if waiter.event.wait(timeout=0.05):
                    if session.cancelled.is_set() or waiter.cancelled or self._eof.is_set():
                        session.cancelled.set()
                        return False, "session_cancelled"
                    payload = waiter.response
                    if isinstance(payload, dict) and payload.get("id") == rpc_id:
                        outcome_obj = (payload.get("result") or {}).get("outcome") or {}
                        outcome = outcome_obj.get("outcome")
                        option_id = outcome_obj.get("optionId")
                        if outcome == "selected" and option_id == "allow_once":
                            return True, "allow_once"
                        return False, str(outcome or "cancelled")
        finally:
            with self._perm_lock:
                self._perm_waiters.pop(rpc_id, None)

    def _extract_prompt_goal_and_override(self, params: dict[str, Any]) -> tuple[str, Optional[str]]:
        blocks = params.get("prompt") or []
        texts: list[str] = []
        screenshot_override: Optional[str] = None
        for blk in blocks:
            if isinstance(blk, dict) and blk.get("type") == "text":
                t = str(blk.get("text") or "").strip()
                if not t:
                    continue
                m = re.search(r"\[screenshot_path:([^\]]+)\]", t)
                if m:
                    screenshot_override = m.group(1).strip()
                    t = re.sub(r"\[screenshot_path:[^\]]+\]", "", t).strip()
                if t:
                    texts.append(t)
        goal = texts[0] if texts else ""
        return goal, screenshot_override

    def _step_trace(
        self,
        session_id: str,
        step_idx: int,
        goal: str,
        proposal: GroundedProposal,
        *,
        approved: Optional[bool] = None,
        reason: Optional[str] = None,
        executed: bool = False,
        execution_mode: Optional[str] = None,
        verdict: Optional[StepVerification] = None,
    ) -> dict[str, Any]:
        act_dict = proposal.action or {}
        rec: dict[str, Any] = {
            "ts": time.time(),
            "session_id": session_id,
            "step": step_idx,
            "goal": goal,
            "action": act_dict.get("action"),
            "point_norm": act_dict.get("point_norm"),
            "point_px": list(proposal.logical_px) if proposal.logical_px is not None else None,
            "text": act_dict.get("text"),
            "direction": act_dict.get("direction"),
            "keys": act_dict.get("keys"),
            "resolution": list(proposal.resolution),
            "escalated": proposal.escalated,
            "parse_pass": act_dict.get("parse_pass", "invalid"),
            "infer_ms": proposal.infer_ms,
            "preview_path": str(proposal.preview_path) if proposal.preview_path is not None else None,
            "format_valid": bool(act_dict.get("format_valid", False)),
            "raw": proposal.raw_output,
            "dry_run": self.dry_run,
            "executed": executed,
            "attention": proposal.attention.to_trace_dict(),
            "capture_meta": proposal.capture_meta,
        }
        if approved is not None:
            rec["approved"] = approved
        if reason is not None:
            rec["decision_reason"] = reason
        if execution_mode is not None:
            rec["execution_mode"] = execution_mode
        if verdict is not None:
            rec["verification"] = {
                "effect": verdict.effect,
                "roi_changed_ratio": verdict.roi_changed_ratio,
                "global_changed_tiles": verdict.global_changed_tiles,
                "anchor_similarity": verdict.anchor_similarity,
                "should_stop": verdict.should_stop,
            }
        return rec

    def _handle_prompt(self, rpc_id: Any, params: dict[str, Any]) -> None:
        session_id = str(params.get("sessionId") or "")
        session = self._sessions.get(session_id)
        if session is None:
            self._send({"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32602, "message": f"unknown sessionId: {session_id}"}})
            return
        goal, override = self._extract_prompt_goal_and_override(params)
        if not goal:
            self._send({"jsonrpc": "2.0", "id": rpc_id, "result": {"summary": "未收到明确的界面操作指令，未执行任何操作。", "steps": []}})
            return

        with self._active_session_lock:
            self._active_session = session

        recorded_steps: list[dict[str, Any]] = []
        final_summary = "已完成界面操作。"
        cancel_fn = lambda: session.cancelled.is_set() or self._eof.is_set()

        try:
            for step_idx in range(1, self.max_steps + 1):
                req = StepRequest(session_id, step_idx, goal, override, cancel_fn)
                try:
                    proposal = self.harness.propose_step(req, session.grounding)
                except ReplaySourceEmptyError as exc:
                    self._send({"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32002, "message": str(exc)}})
                    return

                if proposal.status != "proposed":
                    if proposal.status in ("done", "ungrounded"):
                        rec = self._step_trace(session_id, step_idx, goal, proposal)
                        self._append_trace(rec)
                        if proposal.status == "done":
                            recorded_steps.append(rec)
                    final_summary = proposal.summary_zh
                    break

                self._emit_update(session_id, f"第{step_idx}步：已识别目标，等待您确认{proposal.step_note_zh}。")
                # Unconditional Side-effect gate (strictly outside VisualGroundingHarness)
                approved, reason = self._request_permission(session, proposal.perm_title, proposal.perm_description)
                if not approved or cancel_fn():
                    final_reason = "cancelled_before_execute" if (approved and cancel_fn()) else reason
                    rec = self._step_trace(session_id, step_idx, goal, proposal, approved=False, reason=final_reason)
                    self._append_trace(rec)
                    recorded_steps.append(rec)
                    final_summary = (
                        "任务已取消，未执行任何点击或输入。"
                        if (cancel_fn() or final_reason == "session_cancelled")
                        else "已按您的决定取消该界面操作，未执行任何点击或输入。"
                    )
                    break

                if not self.dry_run:
                    self._live_executor(proposal.action or {}, proposal.logical_px)

                mode = "dry_run" if self.dry_run else "execute_live"
                verdict = self.harness.verify_step(
                    proposal,
                    ExecutionReceipt(executed_live=not self.dry_run, dry_run=self.dry_run, is_cancelled=cancel_fn),
                    session.grounding,
                )
                rec = self._step_trace(
                    session_id, step_idx, goal, proposal, approved=True, reason="allow_once",
                    executed=True, execution_mode=mode, verdict=verdict,
                )
                self._append_trace(rec)
                recorded_steps.append(rec)
                self._emit_update(session_id, f"第{step_idx}步：{verdict.spoken_note_zh}")
                final_summary = verdict.spoken_note_zh
                if verdict.should_stop:
                    break
        finally:
            with self._active_session_lock:
                if self._active_session is session:
                    self._active_session = None
                self._sessions.pop(session_id, None)

        self._send(
            {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {"summary": truncate_spoken_summary(final_summary), "steps": recorded_steps},
            }
        )

    def serve_forever(self) -> int:
        reader_thread = threading.Thread(
            target=self._stdin_reader_loop, name="acp-vl-stdin-reader", daemon=True
        )
        reader_thread.start()

        while True:
            msg = self._req_queue.get()
            if msg is None:
                break
            method = msg.get("method")
            rpc_id = msg.get("id")
            params = msg.get("params") or {}

            if method == "initialize":
                try:
                    if not self._initialized:
                        self.harness.warm_up()
                        self._initialized = True
                    self._send(
                        {
                            "jsonrpc": "2.0",
                            "id": rpc_id,
                            "result": {
                                "protocolVersion": 1,
                                "agentCapabilities": {
                                    "gui": True,
                                    "dryRun": self.dry_run,
                                },
                            },
                        }
                    )
                except Exception as exc:
                    _log(f"initialize failed: {exc}")
                    self._send(
                        {
                            "jsonrpc": "2.0",
                            "id": rpc_id,
                            "error": {"code": -32000, "message": f"initialize failed: {exc}"},
                        }
                    )
            elif method == "session/new":
                self._session_seq += 1
                sid = f"vl-sess-{self._session_seq}"
                cwd = str(params.get("cwd") or ".")
                self._sessions[sid] = SessionState(session_id=sid, cwd=cwd)
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": rpc_id,
                        "result": {"sessionId": sid},
                    }
                )
            elif method == "session/prompt":
                try:
                    self._handle_prompt(rpc_id, params)
                except Exception as exc:
                    _log(f"session/prompt error: {exc}")
                    self._send(
                        {
                            "jsonrpc": "2.0",
                            "id": rpc_id,
                            "error": {"code": -32001, "message": f"session/prompt failed: {exc}"},
                        }
                    )
            else:
                if rpc_id is not None:
                    self._send(
                        {
                            "jsonrpc": "2.0",
                            "id": rpc_id,
                            "error": {"code": -32601, "message": f"unknown method: {method}"},
                        }
                    )
        return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Resident Tier 2B ACP JSON-RPC 2.0 stdio GUI worker (LFM3-VL-2B MPS bf16)."
    )
    p.add_argument("--model-dir", default=DEFAULT_VL_MODEL_DIR, help="Path to LFM3-VL-2B directory.")
    p.add_argument(
        "--omni-dir",
        default=DEFAULT_OMNI_MODEL_DIR,
        help="Path to LFM3-Omni-2B directory providing lfm3_vl modeling modules.",
    )
    p.add_argument("--device", default="mps", help="PyTorch device (default: mps).")
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Record approved actions without OS mouse/keyboard input (default behavior).",
    )
    p.add_argument(
        "--execute-live",
        action="store_true",
        default=False,
        help="Explicit opt-in to dispatch approved macOS CGEvent desktop actions (never default).",
    )
    p.add_argument("--replay-manifest", type=Path, default=None, help="Deterministic replay dataset manifest.json.")
    p.add_argument("--replay-image", type=Path, default=None, help="Single replay PNG screenshot path.")
    p.add_argument("--replay-trajectory", default=None, help="Optional trajectory or p2_audio_linked ID inside manifest.")
    p.add_argument("--preview-dir", type=Path, default=Path(DEFAULT_PREVIEW_DIR), help="Directory for annotated target previews.")
    p.add_argument(
        "--trace-out",
        "--trace-log",
        dest="trace_out",
        type=Path,
        default=None,
        help="Optional JSONL action trace output path.",
    )
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Max perception/action steps per prompt.")
    p.add_argument(
        "--mock-predictor",
        "--mock-actions",
        dest="mock_predictor",
        default=None,
        help="Deterministic zero-GPU mock predictor spec for unit/protocol tests.",
    )
    p.add_argument(
        "--disable-attention-gate",
        action="store_true",
        default=False,
        help="Disable white-box decode GQA attention gate for A/B comparison.",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    # Strictly isolate OS fd 1 (not just Python sys.stdout) so native C/ObjC/PyTorch/Metal/Quartz
    # writes can NEVER corrupt the NDJSON JSON-RPC 2.0 stream.
    sys.stdout.flush()
    rpc_fd = os.dup(1)
    os.dup2(2, 1)
    jsonrpc_stdout = os.fdopen(rpc_fd, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr

    if args.dry_run and args.execute_live:
        _log("ERROR: --dry-run and --execute-live are mutually exclusive")
        return 2
    dry_run = not args.execute_live

    if args.mock_predictor is not None:
        predictor: VlPredictorPort = MockVlPredictor(args.mock_predictor)
    else:
        predictor = Lfm3VlPredictor(args.model_dir, args.omni_dir, device=args.device)

    if args.replay_manifest is not None or args.replay_image is not None:
        source: ScreenCapturePort = ReplayScreenAdapter(
            replay_image=args.replay_image,
            replay_manifest=args.replay_manifest,
            replay_trajectory=args.replay_trajectory,
        )
    else:
        source = MacOsScreenCaptureAdapter()
    server = AcpVlWorkerServer(
        predictor=predictor,
        screenshot_source=source,
        dry_run=dry_run,
        preview_dir=args.preview_dir,
        trace_out=args.trace_out,
        max_steps=args.max_steps,
        stdin_stream=sys.stdin,
        stdout_stream=jsonrpc_stdout,
        disable_attention_gate=args.disable_attention_gate,
    )
    _log(
        f"Starting acp_vl_worker pid={os.getpid()} dry_run={dry_run} "
        f"replay={source.is_replay_mode()} mock={args.mock_predictor is not None} "
        f"attn_gate={not args.disable_attention_gate}"
    )
    return server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
