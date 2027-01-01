#!/usr/bin/env python3
"""Thin resident Tier 2B ACP JSON-RPC 2.0 `stdio` worker backed by LFM3-VL-2B (MPS bf16).

Implements the exact 6-method ACP `stdio` wire contract consumed by
`crates/lfm3-duplex/src/execution/background.rs`:
  - `initialize` (idempotent; loads & warms LFM3-VL-2B once and stays resident)
  - `session/new`
  - `session/prompt`
  - `session/update` (progress notifications)
  - `session/request_permission` (reverse JSON-RPC gate before any mutating action)
  - `session/cancel` (immediate cooperative abort via dedicated stdin reader thread)

Hard invariants (`ADR-0025`):
  - `stdout` carries ONLY valid NDJSON JSON-RPC 2.0 lines; all logs go strictly to `stderr`.
  - Default mode is `--dry-run` (zero OS mouse/keyboard side effects). Live desktop input
    requires explicit `--execute-live` AND `session/request_permission` returning
    `outcome == "selected"` with `optionId == "allow_once"`.
  - No custom sandbox, git worktree manager, or undo-whitelist.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image, ImageDraw

DEFAULT_VL_MODEL_DIR = "/Users/goooice/models/LiquidAI/LFM3-VL-2B"
DEFAULT_OMNI_MODEL_DIR = "/Users/goooice/models/LiquidAI/LFM3-Omni-2B"
DEFAULT_PREVIEW_DIR = "/tmp/omni_rs_vl_previews"
DEFAULT_MAX_STEPS = 5
MAX_SPOKEN_SUMMARY_CHARS = 180

DEFAULT_RES = (640, 480)
ESCALATION_RES = (1024, 768)

SMALL_TARGET_KEYWORDS = (
    "关闭",
    "×",
    "标签页",
    "图标",
    "小按钮",
    "history",
    "extensions",
    "toolbar",
    "checkbox",
)

VERBAL_CORRECTION_CUES = (
    "不对",
    "改点",
    "别点",
    "重来",
)

POSITIVE_REPLACEMENT_MARKERS = (
    "改点",
    "改为",
    "换成",
    "改成",
)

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

ALLOWED_SCROLL_DIRECTIONS = frozenset({"up", "down", "left", "right"})
ALLOWED_HOTKEY_TOKENS = frozenset(
    {
        "command",
        "cmd",
        "ctrl",
        "control",
        "alt",
        "option",
        "shift",
        "enter",
        "return",
        "tab",
        "escape",
        "esc",
        "space",
        "backspace",
        "delete",
        "up",
        "down",
        "left",
        "right",
        *[f"f{i}" for i in range(1, 13)],
        *[chr(c) for c in range(ord("a"), ord("z") + 1)],
        *[str(d) for d in range(10)],
    }
)

GUI_SYSTEM_PROMPT = (
    "You are a GUI agent. Given a screenshot and user instruction (plus optional prior step summary), "
    "output ONLY one compact JSON object on a single line with NO extra text, markdown, reason, or label keys.\n"
    "Coordinates [x, y] MUST be integers normalized to 0..1000 (top-left [0, 0], bottom-right [1000, 1000]).\n"
    "Focus on the single next or final target visible on the current screenshot; if the user corrects "
    "themselves (e.g., '别点 Cancel，改点 Apply'), ALWAYS follow the final corrected target.\n"
    "Allowed JSON actions:\n"
    '{"action":"click","point":[500,300]}\n'
    '{"action":"type","text":"hello"}\n'
    '{"action":"scroll","direction":"down"}\n'
    '{"action":"hotkey","keys":["command","l"]}\n'
    '{"action":"done"}'
)


def _log(msg: str) -> None:
    sys.stderr.write(f"[acp-vl-worker] {msg}\n")
    sys.stderr.flush()


def truncate_spoken_summary(text: str, max_chars: int = MAX_SPOKEN_SUMMARY_CHARS) -> str:
    clean = re.sub(r"[`*#\[\]{}]", "", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "。"


def norm_to_logical_px(nx: float, ny: float, width: int, height: int) -> tuple[int, int]:
    """Maps normalized 0..1000 coordinates to logical screen pixel coordinates."""
    px = int(round(float(nx) * float(width) / 1000.0))
    py = int(round(float(ny) * float(height) / 1000.0))
    px = max(0, min(max(width - 1, 0), px))
    py = max(0, min(max(height - 1, 0), py))
    return px, py


def should_escalate_resolution(
    goal: str,
    *,
    parse_failed: bool = False,
    zero_pixel_diff_retry: bool = False,
) -> bool:
    """Returns True when 1024x768 escalation should be used instead of default 640x480."""
    if parse_failed or zero_pixel_diff_retry:
        return True
    lower = goal.lower()
    if any(kw in lower for kw in SMALL_TARGET_KEYWORDS):
        return True
    if any(cue in goal for cue in VERBAL_CORRECTION_CUES):
        return True
    return False


def extract_correction_focus(goal: str) -> Optional[str]:
    """Extracts the final self-correction clause ONLY when an explicit positive replacement marker
    (`改点` / `改为` / `换成` / `改成`) has a non-empty positive target following it.

    Sentences where a negative reminder follows a positive target (e.g., '点击保存，别点取消' or
    '打开 Wi-Fi，别点错按钮') return `None` so the positive target is never truncated.
    """
    rep_pos: Optional[int] = None
    rep_len = 0
    for marker in POSITIVE_REPLACEMENT_MARKERS:
        idx = goal.rfind(marker)
        if idx >= 0 and (rep_pos is None or idx > rep_pos):
            rep_pos = idx
            rep_len = len(marker)
    if rep_pos is None:
        return None
    after_marker = goal[rep_pos + rep_len :].strip(" ，,。；;！!？?")
    if not after_marker:
        return None

    # Include an immediately preceding negation cue (`别点` / `不对`) when part of the same
    # correction pivot (e.g. '...进入Proxy，别点Cancel，改点Apply保存' -> '别点Cancel，改点Apply保存').
    anchor = rep_pos
    for neg in ("别点", "不对"):
        n_idx = goal.rfind(neg, 0, rep_pos)
        if n_idx >= 0:
            anchor = min(anchor, n_idx)
    start = 0
    for sep in ("，", ",", "。", "；", ";"):
        pos = goal.rfind(sep, 0, anchor)
        if pos >= 0:
            start = max(start, pos + 1)
    focus = goal[start:].strip()
    if not focus or focus == goal.strip():
        return None
    return focus


def _parse_finite_coord(val: Any) -> Optional[float]:
    """Parses one normalized coordinate strictly in `[0.0, 1000.0]`, rejecting `bool`, `NaN`,
    `inf`, and empty lists without raising."""
    if isinstance(val, list):
        if not val:
            return None
        val = val[0]
    if isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or not (0.0 <= num <= 1000.0):
        return None
    return num


def _validate_action_dict(obj: dict[str, Any], raw: str, parse_pass: str) -> dict[str, Any]:
    action_raw = obj.get("action")
    action = action_raw.strip().lower() if isinstance(action_raw, str) else None

    point_norm: Optional[list[float]] = None
    text_val: Optional[str] = None
    direction_val: Optional[str] = None
    keys_val: Optional[list[str]] = None

    if action == "click":
        pt = obj.get("point")
        if isinstance(pt, str):
            try:
                pt = json.loads(pt)
            except Exception:
                pt = None
        if isinstance(pt, (list, tuple)) and len(pt) == 2:
            x = _parse_finite_coord(pt[0])
            y = _parse_finite_coord(pt[1])
            if x is not None and y is not None:
                point_norm = [x, y]
        elif "x" in obj and "y" in obj:
            x = _parse_finite_coord(obj["x"])
            y = _parse_finite_coord(obj["y"])
            if x is not None and y is not None:
                point_norm = [x, y]
        valid = point_norm is not None
    elif action == "type":
        raw_text = obj.get("text")
        if isinstance(raw_text, str):
            stripped = raw_text.strip()
            if 0 < len(stripped) <= 256:
                text_val = stripped
        valid = text_val is not None
    elif action == "scroll":
        raw_dir = obj.get("direction")
        if isinstance(raw_dir, str):
            d = raw_dir.strip().lower()
            if d in ALLOWED_SCROLL_DIRECTIONS:
                direction_val = d
        valid = direction_val is not None
    elif action == "hotkey":
        raw_keys = obj.get("keys")
        if isinstance(raw_keys, str):
            try:
                raw_keys = json.loads(raw_keys)
            except Exception:
                raw_keys = [k.strip() for k in raw_keys.split("+") if k.strip()]
        if isinstance(raw_keys, list) and 0 < len(raw_keys) <= 4:
            norm_keys: list[str] = []
            ok = True
            for k in raw_keys:
                if not isinstance(k, str):
                    ok = False
                    break
                tok = k.strip().lower()
                if tok not in ALLOWED_HOTKEY_TOKENS:
                    ok = False
                    break
                norm_keys.append(tok)
            if ok:
                keys_val = norm_keys
        valid = keys_val is not None
    elif action == "done":
        valid = True
    else:
        valid = False

    return {
        "format_valid": valid,
        "parse_pass": parse_pass if valid else "invalid",
        "action": action if valid else None,
        "point_norm": point_norm if valid else None,
        "text": text_val if valid else None,
        "direction": direction_val if valid else None,
        "keys": keys_val if valid else None,
        "raw": raw,
    }


def parse_gui_action(raw: str) -> dict[str, Any]:
    """3-pass dual parser:
    Pass 1: Strict single-object JSON.
    Pass 2: Native LFM3 `<tool_call><function=...><parameter=...>...</function></tool_call>` XML.
    Pass 3: Fenced / first `{...}` extraction + trailing `]]` -> `]}` repair.
    Strictly enforces `[0, 1000]` coordinate bounds and action schema.
    """
    s = raw.strip()

    # Pass 1: Strict JSON
    try:
        cand = json.loads(s)
        if isinstance(cand, dict):
            return _validate_action_dict(cand, raw, "strict_json")
    except Exception:
        pass

    # Pass 2: Native LFM3 <tool_call> XML
    tc_match = re.search(
        r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>",
        s,
        flags=re.DOTALL,
    )
    if tc_match:
        fn_name = tc_match.group(1).strip().lower()
        body = tc_match.group(2)
        params: dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", body, flags=re.DOTALL):
            k = pm.group(1).strip().lower()
            v = pm.group(2).strip()
            params[k] = v
        if "action" not in params and fn_name in ("click", "type", "scroll", "hotkey", "done"):
            params["action"] = fn_name
        parsed_xml = _validate_action_dict(params, raw, "lfm3_tool_call_xml")
        if parsed_xml["format_valid"]:
            return parsed_xml

    # Pass 3: Fenced / first {...} block + trailing `]]` -> `]}` repair + hybrid XML/JSON repair
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    candidates = [fenced]
    brace_match = re.search(r"\{.*\}", fenced, flags=re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))
    # Handle hybrid LFM3 XML+JSON emission: `<parameter=action": "click", "point": [597, 243]`
    hybrid_match = re.search(
        r"<parameter=action\"\s*:\s*\"([^\"]+)\"(.*?)(?:</parameter>|$)",
        s,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if hybrid_match:
        reconstructed = '{"action":"' + hybrid_match.group(1) + '"' + hybrid_match.group(2).strip() + "}"
        candidates.append(reconstructed)
    # Handle truncated closing brace where model emitted `{"action":"click","point":[x,y]]`
    if fenced.startswith("{") and fenced.endswith("]]"):
        candidates.append(re.sub(r"\]\]\s*$", "]}", fenced))
    open_idx = fenced.find("{")
    if open_idx >= 0:
        tail = fenced[open_idx:].strip()
        if tail.endswith("]]"):
            candidates.append(re.sub(r"\]\]\s*$", "]}", tail))

    for cand_str in candidates:
        repaired = re.sub(r"\]\]\s*$", "]}", cand_str.strip())
        for attempt in (cand_str.strip(), repaired):
            try:
                cand = json.loads(attempt)
                if isinstance(cand, dict):
                    return _validate_action_dict(cand, raw, "repaired_json")
            except Exception:
                continue

    return {
        "format_valid": False,
        "parse_pass": "invalid",
        "action": None,
        "point_norm": None,
        "text": None,
        "direction": None,
        "keys": None,
        "raw": raw,
    }


def save_annotated_preview(
    img: Image.Image,
    action: dict[str, Any],
    px_xy: Optional[tuple[int, int]],
    preview_dir: Path,
    session_id: str,
    step_index: int,
) -> Path:
    preview_dir.mkdir(parents=True, exist_ok=True)
    out_path = preview_dir / f"{session_id}_step_{step_index}.png"
    canvas = img.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    act = action.get("action") or "unknown"
    if px_xy is not None:
        x, y = px_xy
        r = 14
        draw.ellipse((x - r, y - r, x + r, y + r), outline=(235, 45, 45), width=3)
        draw.line((x - 22, y, x + 22, y), fill=(235, 45, 45), width=2)
        draw.line((x, y - 22, x, y + 22), fill=(235, 45, 45), width=2)
        draw.text((min(x + 18, max(canvas.width - 140, 0)), max(y - 18, 4)), f"{act} ({x},{y})", fill=(235, 45, 45))
    else:
        draw.text((12, 12), f"action: {act}", fill=(235, 45, 45))
    canvas.save(out_path)
    return out_path


def image_digest(img: Image.Image) -> str:
    thumb = img.convert("RGB").resize((64, 48))
    return hashlib.sha1(thumb.tobytes()).hexdigest()


def query_macos_logical_display_size(img_width: int, img_height: int) -> tuple[int, int, float]:
    """Queries macOS Quartz logical display dimensions `(W_logical, H_logical)` and Retina scale
    factor so live `--execute-live` clicks map to logical display points (preventing 2x off-target
    clicks on Retina displays)."""
    try:
        import Quartz  # type: ignore

        bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        lw = int(round(float(bounds.size.width)))
        lh = int(round(float(bounds.size.height)))
        if lw > 0 and lh > 0:
            scale = round(float(img_width) / float(lw), 2)
            return lw, lh, scale
    except Exception as exc:
        _log(f"Quartz CGDisplayBounds unavailable, falling back to PNG dims: {exc}")
    return img_width, img_height, 1.0


class ScreenshotSource:
    """Read-only screenshot acquisition supporting live macOS capture or deterministic replay."""

    def __init__(
        self,
        replay_image: Optional[Path] = None,
        replay_manifest: Optional[Path] = None,
        replay_trajectory: Optional[str] = None,
        display_bounds_fn: Callable[[int, int], tuple[int, int, float]] = query_macos_logical_display_size,
    ) -> None:
        self.replay_image = replay_image
        self.replay_manifest_path = replay_manifest
        self.replay_trajectory = replay_trajectory
        self._display_bounds_fn = display_bounds_fn
        self._manifest: Optional[dict[str, Any]] = None
        if replay_manifest is not None:
            self._manifest = json.loads(replay_manifest.read_text(encoding="utf-8"))

    def is_replay_mode(self) -> bool:
        return self.replay_image is not None or self._manifest is not None

    def resolve_replay_sequence(self, goal: str, explicit_path: Optional[str] = None) -> list[dict[str, Any]]:
        if explicit_path:
            return [{"image_path": explicit_path, "meta": {"source": "prompt_override"}}]
        if self.replay_image is not None:
            return [{"image_path": str(self.replay_image), "meta": {"source": "replay_image"}}]
        if self._manifest is None:
            return []

        if self.replay_trajectory:
            for item in self._manifest.get("p2_audio_linked", []):
                if item.get("id") == self.replay_trajectory:
                    return [{"image_path": item["image_path"], "meta": item}]
            for traj in self._manifest.get("trajectories", []):
                if traj.get("trajectory_id") == self.replay_trajectory:
                    return [{"image_path": s["image_path"], "meta": s} for s in traj.get("steps", [])]

        # Match best entry in `p2_audio_linked` by overlapping English control tokens + Chinese chars
        best_item = None
        best_score = -1.0
        goal_lower = goal.lower()
        goal_chars = {c for c in goal if "\u4e00" <= c <= "\u9fff"}
        for item in self._manifest.get("p2_audio_linked", []):
            score = 0.0
            en_controls = item.get("target_en_controls") or []
            for ctrl in en_controls:
                if ctrl.lower() in goal_lower:
                    score += 5.0
            item_text = item.get("text", "")
            item_chars = {c for c in item_text if "\u4e00" <= c <= "\u9fff"}
            if goal_chars and item_chars:
                score += 10.0 * (len(goal_chars & item_chars) / max(len(item_chars), 1))
            if score > best_score:
                best_score = score
                best_item = item
        if best_item is not None and best_score > 1.0:
            return [{"image_path": best_item["image_path"], "meta": best_item}]

        # Fallback: first step of first trajectory
        trajs = self._manifest.get("trajectories", [])
        if trajs and trajs[0].get("steps"):
            s0 = trajs[0]["steps"][0]
            return [{"image_path": s0["image_path"], "meta": s0}]
        return []

    def capture_live(self) -> tuple[Image.Image, dict[str, Any]]:
        with tempfile.NamedTemporaryFile(prefix="acp_vl_cap_", suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                ["screencapture", "-x", "-t", "png", str(tmp_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            with Image.open(tmp_path) as im:
                img = im.convert("RGB")
            logical_w, logical_h, retina_scale = self._display_bounds_fn(img.width, img.height)
            return img, {
                "source": "macos_screencapture",
                "physical_width": img.width,
                "physical_height": img.height,
                "logical_width": logical_w,
                "logical_height": logical_h,
                "retina_scale": retina_scale,
            }
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


class Lfm3VlPredictor:
    """Resident LFM3-VL-2B predictor on PyTorch MPS bf16 with 2-round startup warmup."""

    def __init__(self, model_dir: str, omni_dir: str, device: str = "mps") -> None:
        self.model_dir = model_dir
        self.omni_dir = omni_dir
        self.device = device
        self._loaded = False
        self._model = None
        self._proc = None
        self._tok = None
        self._torch = None
        self.load_ms = 0.0
        self.warmup_ms = 0.0

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        t0 = time.perf_counter()
        import torch
        from transformers import AutoTokenizer

        self._torch = torch
        pkg_name = "lfm3_omni_local_pkg"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [self.omni_dir]
            sys.modules[pkg_name] = pkg
        cfg_mod = importlib.import_module(f"{pkg_name}.configuration_lfm3_vl")
        mdl_mod = importlib.import_module(f"{pkg_name}.modeling_lfm3_vl")
        proc_mod = importlib.import_module(f"{pkg_name}.processing_lfm3_vl")
        img_mod = importlib.import_module(f"{pkg_name}.image_processing_lfm3_vl")
        vid_mod = importlib.import_module(f"{pkg_name}.video_processing_lfm3_vl")

        cfg = cfg_mod.Lfm3VlConfig.from_pretrained(self.model_dir)
        tok = AutoTokenizer.from_pretrained(self.model_dir)
        proc_cfg = json.loads(Path(self.model_dir, "processor_config.json").read_text(encoding="utf-8"))
        img_kwargs = {
            k: v
            for k, v in proc_cfg["image_processor"].items()
            if k not in ("image_processor_type", "auto_map")
        }
        vid_kwargs = {
            k: v
            for k, v in proc_cfg["video_processor"].items()
            if k not in ("video_processor_type", "auto_map")
        }
        img_proc = img_mod.Lfm3VlImageProcessor(**img_kwargs)
        vid_proc = vid_mod.Lfm3VlVideoProcessor(**vid_kwargs)
        chat_tpl = Path(self.model_dir, "chat_template.jinja").read_text(encoding="utf-8")
        proc = proc_mod.Lfm3VlProcessor(
            image_processor=img_proc,
            tokenizer=tok,
            video_processor=vid_proc,
            chat_template=chat_tpl,
        )
        dtype = torch.bfloat16
        model, info = mdl_mod.Lfm3VlForConditionalGeneration.from_pretrained(
            self.model_dir, config=cfg, dtype=dtype, output_loading_info=True
        )
        if info["missing_keys"] or info["unexpected_keys"] or info["mismatched_keys"]:
            raise RuntimeError(f"LFM3-VL load mismatch: {info}")
        model = model.to(self.device).eval()
        self._model = model
        self._proc = proc
        self._tok = tok
        self.load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        _log(f"Loaded LFM3-VL-2B from {self.model_dir} on {self.device} bf16 in {self.load_ms:.1f}ms")

        # MPS startup warmup: 2 rounds at 640x480 + 1 round at 1024x768 so both default and
        # escalation vision token shapes are compiled before serving Turn 1.
        wt0 = time.perf_counter()
        dummy_640 = Image.new("RGB", DEFAULT_RES, color=(32, 36, 44))
        for _ in range(2):
            self._generate_raw(dummy_640, "点击按钮", [], resolution=DEFAULT_RES, max_new_tokens=16)
        dummy_1024 = Image.new("RGB", ESCALATION_RES, color=(32, 36, 44))
        self._generate_raw(dummy_1024, "点击按钮", [], resolution=ESCALATION_RES, max_new_tokens=16)
        self.warmup_ms = round((time.perf_counter() - wt0) * 1000.0, 1)
        self._loaded = True
        _log(f"MPS warmup complete (2x640 + 1x1024) in {self.warmup_ms:.1f}ms")

    def _sync(self) -> None:
        torch = self._torch
        if torch is not None and self.device == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()

    def _generate_raw(
        self,
        image: Image.Image,
        goal: str,
        step_history: list[str],
        resolution: tuple[int, int],
        max_new_tokens: int = 48,
    ) -> tuple[str, float]:
        torch = self._torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        resized = image.convert("RGB").resize(resolution, Image.Resampling.LANCZOS)
        focus = extract_correction_focus(goal)
        goal_block = (
            f"当前指令：{goal}\n（结合当前屏幕状态，直接执行最终/纠偏目标：{focus}）"
            if focus
            else f"当前指令：{goal}"
        )
        if step_history:
            hist = "；".join(step_history[-3:])
            user_prompt = f"已完成前置步骤：{hist}\n{goal_block}"
        else:
            user_prompt = goal_block

        messages = [
            {"role": "system", "content": [{"type": "text", "text": GUI_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": resized},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        prompt_text = self._proc.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Compact JSON assistant prefix eliminates `<tool_call>` wrapper overhead (~8 tokens total
        # for click actions) while preserving the 3-pass dual parser for any raw model output.
        json_prefix = '{"action":"'
        prompt_text = prompt_text + json_prefix
        inputs = self._proc(images=[resized], text=prompt_text, return_tensors="pt")
        dtype = torch.bfloat16
        dev_inputs: dict[str, Any] = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                if torch.is_floating_point(v):
                    dev_inputs[k] = v.to(device=self.device, dtype=dtype)
                else:
                    dev_inputs[k] = v.to(device=self.device)
            else:
                dev_inputs[k] = v

        in_len = dev_inputs["input_ids"].shape[1]
        tok = self._tok

        def _close_complete_click_json(text: str) -> str:
            if '"point"' in text:
                pt_idx = text.find('"point"')
                rb_idx = text.find("]", pt_idx)
                if rb_idx > pt_idx:
                    cand = text[: rb_idx + 1] + "}"
                    if parse_gui_action(cand)["format_valid"]:
                        return cand
            return text

        class _CompleteActionStopper(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                gen = input_ids[0, in_len:]
                if gen.shape[0] < 2:
                    return False
                last_tok = tok.decode(gen[-1:], skip_special_tokens=True)
                if "}" not in last_tok and "]" not in last_tok:
                    return False
                text = json_prefix + tok.decode(gen, skip_special_tokens=True)
                if parse_gui_action(text)["format_valid"]:
                    return True
                # Stop immediately once `"point":[x,y]` closes (even if BPE merges `],"label`
                # or `],`) so verbose optional fields never waste decode latency.
                if "]" in last_tok and '"point"' in text:
                    return bool(parse_gui_action(_close_complete_click_json(text))["format_valid"])
                return False

        self._sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self._model.generate(
                **dev_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                stopping_criteria=StoppingCriteriaList([_CompleteActionStopper()]),
            )
        self._sync()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gen_ids = out_ids[0, in_len:]
        raw = (json_prefix + self._tok.decode(gen_ids, skip_special_tokens=True)).strip()
        raw = _close_complete_click_json(raw)
        return raw, elapsed_ms

    def predict(
        self,
        image: Image.Image,
        goal: str,
        step_history: list[str],
        resolution: tuple[int, int],
    ) -> tuple[str, float]:
        self.ensure_loaded()
        return self._generate_raw(image, goal, step_history, resolution=resolution, max_new_tokens=48)


class MockVlPredictor:
    """Deterministic zero-GPU predictor double for unit & stdio contract tests."""

    def __init__(self, spec: str) -> None:
        self.spec = spec
        self.calls: list[dict[str, Any]] = []
        self.init_count = 0
        self._queue: list[str] = []
        if spec.startswith("["):
            parsed = json.loads(spec)
            if isinstance(parsed, list):
                self._queue = [str(x) for x in parsed]
        elif spec.startswith("{"):
            self._queue = [spec]
        elif spec == "malformed_then_valid":
            self._queue = ["NOT JSON AT ALL", '{"action":"click","point":[810,880]}']
        elif spec == "done":
            self._queue = ['{"action":"done"}']
        elif spec == "two_step_click_done":
            self._queue = ['{"action":"click","point":[847,885]}', '{"action":"done"}']
        else:
            # Default click inside Apply bbox
            self._queue = ['{"action":"click","point":[847,885]}']

    def ensure_loaded(self) -> None:
        self.init_count += 1

    def predict(
        self,
        image: Image.Image,
        goal: str,
        step_history: list[str],
        resolution: tuple[int, int],
    ) -> tuple[str, float]:
        idx = len(self.calls)
        self.calls.append(
            {
                "goal": goal,
                "resolution": list(resolution),
                "step_history": list(step_history),
                "image_size": [image.width, image.height],
            }
        )
        if idx < len(self._queue):
            return self._queue[idx], 1.5
        return '{"action":"done"}', 1.0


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
    step_history: list[str] = field(default_factory=list)
    cancelled: threading.Event = field(default_factory=threading.Event)


class AcpVlWorkerServer:
    """Resident NDJSON JSON-RPC 2.0 ACP worker server with dedicated stdin reader thread."""

    def __init__(
        self,
        predictor: Any,
        screenshot_source: ScreenshotSource,
        *,
        dry_run: bool = True,
        preview_dir: Path = Path(DEFAULT_PREVIEW_DIR),
        trace_out: Optional[Path] = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        stdin_stream: Any = None,
        stdout_stream: Any = None,
        live_executor: Callable[[dict[str, Any], Optional[tuple[int, int]]], None] = execute_live_macos_action,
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
                    # Reverse JSON-RPC response scoped strictly by `rpc_id` (zero cross-session leak).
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

    def _describe_action_zh(
        self,
        action: dict[str, Any],
        px_xy: Optional[tuple[int, int]],
        goal: str,
        preview_path: Path,
    ) -> tuple[str, str, str]:
        act = action["action"]
        short_goal = goal[:40] + ("…" if len(goal) > 40 else "")
        if act == "click" and px_xy is not None:
            nx, ny = action["point_norm"]
            px, py = px_xy
            title = "gui_click"
            desc = (
                f"点击坐标 ({px}, {py}) [归一化 {int(round(nx))},{int(round(ny))}] · "
                f"指令：{short_goal}；预览：{preview_path}"
            )
            step_note = f"点击坐标({px},{py})"
            return title, desc, step_note
        if act == "type":
            txt = action["text"]
            return "gui_type", f"输入文本「{txt}」· 预览：{preview_path}", f"输入「{txt}」"
        if act == "scroll":
            d = action["direction"]
            zh_dir = {"up": "向上", "down": "向下", "left": "向左", "right": "向右"}.get(d, d)
            return "gui_scroll", f"{zh_dir}滚动页面 · 预览：{preview_path}", f"{zh_dir}滚动"
        if act == "hotkey":
            combo = "+".join(action["keys"])
            return "gui_hotkey", f"按下快捷键 {combo} · 预览：{preview_path}", f"快捷键 {combo}"
        return f"gui_{act}", f"执行操作 {act}", act

    def _handle_prompt(self, rpc_id: Any, params: dict[str, Any]) -> None:
        session_id = str(params.get("sessionId") or "")
        session = self._sessions.get(session_id)
        if session is None:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {"code": -32602, "message": f"unknown sessionId: {session_id}"},
                }
            )
            return

        goal, screenshot_override = self._extract_prompt_goal_and_override(params)
        if not goal:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {"summary": "未收到明确的界面操作指令，未执行任何操作。", "steps": []},
                }
            )
            return

        with self._active_session_lock:
            self._active_session = session

        replay_mode = self.screenshot_source.is_replay_mode() or bool(screenshot_override)
        replay_seq = (
            self.screenshot_source.resolve_replay_sequence(goal, screenshot_override)
            if replay_mode
            else []
        )
        if replay_mode and not replay_seq:
            with self._active_session_lock:
                if self._active_session is session:
                    self._active_session = None
                self._sessions.pop(session_id, None)
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {
                        "code": -32002,
                        "message": "replay mode configured but resolved to an empty screenshot sequence",
                    },
                }
            )
            return
        max_steps = min(self.max_steps, len(replay_seq)) if replay_seq else self.max_steps

        recorded_steps: list[dict[str, Any]] = []
        last_digest: Optional[str] = None
        final_summary = "已完成界面操作。"

        try:
            for step_idx in range(1, max_steps + 1):
                if session.cancelled.is_set() or self._eof.is_set():
                    final_summary = "任务已取消，未继续执行界面操作。"
                    break

                # Phase A — Read-only perception & planning (ZERO desktop side effects)
                if replay_seq:
                    entry = replay_seq[step_idx - 1]
                    img_path = Path(entry["image_path"])
                    with Image.open(img_path) as im:
                        img = im.convert("RGB")
                    capture_meta = entry.get("meta") or {"image_path": str(img_path)}
                else:
                    img, capture_meta = self.screenshot_source.capture_live()

                cur_digest = image_digest(img)
                zero_diff_retry = last_digest is not None and cur_digest == last_digest
                last_digest = cur_digest

                start_with_hi = should_escalate_resolution(
                    goal,
                    parse_failed=False,
                    zero_pixel_diff_retry=zero_diff_retry,
                )
                first_res = ESCALATION_RES if start_with_hi else DEFAULT_RES
                used_res = first_res
                escalated = start_with_hi

                raw_out, infer_ms = self.predictor.predict(img, goal, session.step_history, first_res)
                parsed = parse_gui_action(raw_out)

                if not parsed["format_valid"] and first_res != ESCALATION_RES and not session.cancelled.is_set():
                    _log(
                        f"session={session_id} step={step_idx} 640x480 parse failed ({raw_out!r}); "
                        "retrying once at 1024x768"
                    )
                    used_res = ESCALATION_RES
                    escalated = True
                    raw_out, retry_ms = self.predictor.predict(img, goal, session.step_history, ESCALATION_RES)
                    infer_ms = round(infer_ms + retry_ms, 2)
                    parsed = parse_gui_action(raw_out)

                if session.cancelled.is_set() or self._eof.is_set():
                    final_summary = "任务已取消，未执行界面操作。"
                    break

                if not parsed["format_valid"]:
                    final_summary = "当前画面无法可靠定位目标控件，未执行操作，请换个说法再试。"
                    self._append_trace(
                        {
                            "ts": time.time(),
                            "session_id": session_id,
                            "step": step_idx,
                            "goal": goal,
                            "resolution": list(used_res),
                            "escalated": escalated,
                            "infer_ms": infer_ms,
                            "raw": raw_out,
                            "format_valid": False,
                            "executed": False,
                            "dry_run": self.dry_run,
                        }
                    )
                    break

                act = parsed["action"]
                if act == "done":
                    recorded_steps.append(
                        {
                            "step": step_idx,
                            "action": "done",
                            "resolution": list(used_res),
                            "infer_ms": infer_ms,
                            "executed": False,
                            "dry_run": self.dry_run,
                        }
                    )
                    final_summary = "界面检查完成，当前无需进一步操作。"
                    break

                # Map normalized 0..1000 coordinates into logical screen points (using macOS
                # CGDisplayBounds in live mode so Retina 2x screenshots never double click coords,
                # while scaling the preview crosshair onto the physical PNG canvas).
                logical_w = int(capture_meta.get("logical_width") or img.width)
                logical_h = int(capture_meta.get("logical_height") or img.height)
                px_xy: Optional[tuple[int, int]] = None
                preview_xy: Optional[tuple[int, int]] = None
                if act == "click" and parsed["point_norm"] is not None:
                    px_xy = norm_to_logical_px(
                        parsed["point_norm"][0],
                        parsed["point_norm"][1],
                        logical_w,
                        logical_h,
                    )
                    preview_xy = norm_to_logical_px(
                        parsed["point_norm"][0],
                        parsed["point_norm"][1],
                        img.width,
                        img.height,
                    )

                preview_path = save_annotated_preview(
                    img, parsed, preview_xy, self.preview_dir, session_id, step_idx
                )
                title, desc, step_note = self._describe_action_zh(parsed, px_xy, goal, preview_path)
                self._emit_update(session_id, f"第{step_idx}步：已识别目标，等待您确认{step_note}。")

                # Phase B — Unconditional Side-effect gate before any mutating action
                approved, decision_reason = self._request_permission(session, title, desc)
                step_record = {
                    "ts": time.time(),
                    "session_id": session_id,
                    "step": step_idx,
                    "goal": goal,
                    "action": act,
                    "point_norm": parsed["point_norm"],
                    "point_px": list(px_xy) if px_xy is not None else None,
                    "text": parsed["text"],
                    "direction": parsed["direction"],
                    "keys": parsed["keys"],
                    "resolution": list(used_res),
                    "escalated": escalated,
                    "parse_pass": parsed["parse_pass"],
                    "infer_ms": infer_ms,
                    "preview_path": str(preview_path),
                    "approved": approved,
                    "decision_reason": decision_reason,
                    "dry_run": self.dry_run,
                    "executed": False,
                    "capture_meta": capture_meta,
                }

                if not approved:
                    self._append_trace(step_record)
                    recorded_steps.append(step_record)
                    if session.cancelled.is_set() or decision_reason == "session_cancelled":
                        final_summary = "任务已取消，未执行任何点击或输入。"
                    else:
                        final_summary = "已按您的决定取消该界面操作，未执行任何点击或输入。"
                    break

                # Re-check cancellation right before side-effect execution (closes race where
                # `session/cancel` arrives immediately after `allow_once` response).
                if session.cancelled.is_set() or self._eof.is_set():
                    step_record["approved"] = False
                    step_record["decision_reason"] = "cancelled_before_execute"
                    step_record["executed"] = False
                    self._append_trace(step_record)
                    recorded_steps.append(step_record)
                    final_summary = "任务已取消，未执行任何点击或输入。"
                    break

                # Approved (`selected` + `allow_once`): execute live ONLY when --execute-live is set.
                if self.dry_run:
                    step_record["executed"] = True
                    step_record["execution_mode"] = "dry_run"
                else:
                    self._live_executor(parsed, px_xy)
                    step_record["executed"] = True
                    step_record["execution_mode"] = "execute_live"

                self._append_trace(step_record)
                recorded_steps.append(step_record)
                session.step_history.append(f"已{step_note}")
                mode_label = "演练记录" if self.dry_run else "执行"
                self._emit_update(session_id, f"第{step_idx}步已{mode_label}：{step_note}。")
                final_summary = f"已完成界面操作，已{mode_label}{step_note}。"
        finally:
            with self._active_session_lock:
                if self._active_session is session:
                    self._active_session = None
                self._sessions.pop(session_id, None)

        self._send(
            {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "summary": truncate_spoken_summary(final_summary),
                    "steps": recorded_steps,
                },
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
                        self.predictor.ensure_loaded()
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
    p.add_argument("--trace-out", type=Path, default=None, help="Optional JSONL action trace output path.")
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Max perception/action steps per prompt.")
    p.add_argument(
        "--mock-predictor",
        default=None,
        help="Deterministic zero-GPU mock predictor spec for unit/protocol tests.",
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
        predictor: Any = MockVlPredictor(args.mock_predictor)
    else:
        predictor = Lfm3VlPredictor(args.model_dir, args.omni_dir, device=args.device)

    source = ScreenshotSource(
        replay_image=args.replay_image,
        replay_manifest=args.replay_manifest,
        replay_trajectory=args.replay_trajectory,
    )
    server = AcpVlWorkerServer(
        predictor=predictor,
        screenshot_source=source,
        dry_run=dry_run,
        preview_dir=args.preview_dir,
        trace_out=args.trace_out,
        max_steps=args.max_steps,
        stdin_stream=sys.stdin,
        stdout_stream=jsonrpc_stdout,
    )
    _log(
        f"Starting acp_vl_worker pid={os.getpid()} dry_run={dry_run} "
        f"replay={source.is_replay_mode()} mock={args.mock_predictor is not None}"
    )
    return server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
