#!/usr/bin/env python3
"""Seam C — Hybrid `VisualGroundingHarness` deep module for Tier 2B GUI grounding.

Exposes strictly 3 external entry points on `VisualGroundingHarness`:
  1. `warm_up() -> WarmupReport`
  2. `propose_step(req: StepRequest, state: GroundingState) -> GroundedProposal`
  3. `verify_step(proposal: GroundedProposal, receipt: ExecutionReceipt, state: GroundingState) -> StepVerification`

Internal ports (strictly 2, each with >= 2 real adapters):
  - `VlPredictorPort`: `Lfm3VlPredictor` (MPS bf16 + decode-only GQA QxK hook) vs `MockVlPredictor`
  - `ScreenCapturePort`: `MacOsScreenCaptureAdapter` (`ScreenshotSource`) vs `ReplayScreenAdapter`

Hard safety invariant:
  `VisualGroundingHarness` NEVER receives `live_executor` or `Quartz.CGEventPost`.
  Neither `propose_step` nor `verify_step` can mutate desktop state.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Protocol, Sequence

import numpy as np
from PIL import Image, ImageDraw

DEFAULT_VL_MODEL_DIR = "/Users/goooice/models/LiquidAI/LFM3-VL-2B"
DEFAULT_OMNI_MODEL_DIR = "/Users/goooice/models/LiquidAI/LFM3-Omni-2B"
DEFAULT_PREVIEW_DIR = "/tmp/omni_rs_vl_previews"
MAX_SPOKEN_SUMMARY_CHARS = 180

DEFAULT_RES: tuple[int, int] = (640, 480)
ESCALATION_RES: tuple[int, int] = (1024, 768)

FULL_ATTENTION_LAYERS: tuple[int, ...] = (2, 6, 10, 14, 18, 22)
DEFAULT_IMAGE_TOKEN_ID: int = 125030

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

CancelCheck = Callable[[], bool]


def _log(msg: str) -> None:
    sys.stderr.write(f"[acp-vl-worker] {msg}\n")
    sys.stderr.flush()


class ReplaySourceEmptyError(RuntimeError):
    """Raised when replay mode is configured but resolves to an empty screenshot sequence."""


# ── Pure Helpers: Summary, Parsing, Coords, Escalation, Crop, LumaGrid ───────


def truncate_spoken_summary(text: str, max_chars: int = MAX_SPOKEN_SUMMARY_CHARS) -> str:
    clean = re.sub(r"[`*#\[\]{}]", "", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "。"


def norm_to_logical_px(nx: float, ny: float, width: int, height: int) -> tuple[int, int]:
    """Maps normalized 0..1000 coordinates to pixel/logical coordinates."""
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


RECOVERY_HINT_PREFIX = "\n（复核提示："


def extract_correction_focus(goal: str) -> Optional[str]:
    """Extracts the final self-correction clause ONLY when an explicit positive replacement marker
    (`改点` / `改为` / `换成` / `改成`) has a non-empty positive target following it.

    Strips any Step 2+ appended `（复核提示：...）` block so recovery hints are never re-parsed.
    Sentences where a negative reminder follows a positive target (e.g., '点击保存，别点取消' or
    '打开 Wi-Fi，别点错按钮') return `None` so the positive target is never truncated.
    """
    goal = goal.split(RECOVERY_HINT_PREFIX, 1)[0]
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

    try:
        cand = json.loads(s)
        if isinstance(cand, dict):
            return _validate_action_dict(cand, raw, "strict_json")
    except Exception:
        pass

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

    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    candidates = [fenced]
    brace_match = re.search(r"\{.*\}", fenced, flags=re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))
    hybrid_match = re.search(
        r"<parameter=action\"\s*:\s*\"([^\"]+)\"(.*?)(?:</parameter>|$)",
        s,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if hybrid_match:
        reconstructed = '{"action":"' + hybrid_match.group(1) + '"' + hybrid_match.group(2).strip() + "}"
        candidates.append(reconstructed)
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
        draw.text(
            (min(x + 18, max(canvas.width - 140, 0)), max(y - 18, 4)),
            f"{act} ({x},{y})",
            fill=(235, 45, 45),
        )
    else:
        draw.text((12, 12), f"action: {act}", fill=(235, 45, 45))
    canvas.save(out_path)
    return out_path


def image_digest(img: Image.Image) -> str:
    """Legacy digest retained strictly for backwards compatibility; grounding uses `LumaGrid`."""
    thumb = img.convert("RGB").resize((64, 48))
    return hashlib.sha1(thumb.tobytes()).hexdigest()


def query_macos_logical_display_size(img_width: int, img_height: int) -> tuple[int, int, float]:
    """Queries macOS Quartz logical display dimensions `(W_logical, H_logical)` and Retina scale."""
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


# ── Value Types: CropWindow, LumaGrid, Block0Anchor, Telemetry, Contracts ────


@dataclass(frozen=True)
class CropWindow:
    """Normalized [0.0, 1000.0] crop box with exact affine full-screen back-projection."""

    x0: float
    y0: float
    x1: float
    y1: float

    def to_full_screen(self, nx: float, ny: float) -> tuple[float, float]:
        fx = self.x0 + (float(nx) / 1000.0) * (self.x1 - self.x0)
        fy = self.y0 + (float(ny) / 1000.0) * (self.y1 - self.y0)
        return (
            round(max(0.0, min(1000.0, fx)), 2),
            round(max(0.0, min(1000.0, fy)), 2),
        )

    def to_pixel_box(self, width: int, height: int) -> tuple[int, int, int, int]:
        px0 = max(0, min(width - 2, int(round(self.x0 * width / 1000.0))))
        py0 = max(0, min(height - 2, int(round(self.y0 * height / 1000.0))))
        px1 = max(px0 + 2, min(width, int(round(self.x1 * width / 1000.0))))
        py1 = max(py0 + 2, min(height, int(round(self.y1 * height / 1000.0))))
        return (px0, py0, px1, py1)

    @classmethod
    def centered(cls, cx: float, cy: float, span: float = 420.0) -> "CropWindow":
        span = max(80.0, min(1000.0, float(span)))
        half = span / 2.0
        x0 = max(0.0, min(1000.0 - span, float(cx) - half))
        y0 = max(0.0, min(1000.0 - span, float(cy) - half))
        return cls(
            x0=round(x0, 2),
            y0=round(y0, 2),
            x1=round(min(1000.0, x0 + span), 2),
            y1=round(min(1000.0, y0 + span), 2),
        )


@dataclass(frozen=True)
class LumaGrid:
    """Compact 64x48 uint8 grayscale grid for <0.5ms clock-immune ROI + 8x6 tile perceptual diff."""

    width: int = 64
    height: int = 48
    pixels: bytes = b""

    @classmethod
    def from_pil(cls, img: Image.Image, size: tuple[int, int] = (64, 48)) -> "LumaGrid":
        w, h = size
        gray = img.convert("L").resize((w, h), Image.Resampling.BILINEAR)
        return cls(width=w, height=h, pixels=gray.tobytes())

    def to_array(self) -> np.ndarray:
        return np.frombuffer(self.pixels, dtype=np.uint8).reshape((self.height, self.width))


def compute_luma_diff(
    pre: LumaGrid,
    post: LumaGrid,
    *,
    point_norm: Optional[tuple[float, float]] = None,
    roi_radius_norm: float = 80.0,
    roi_pixel_diff_min: float = 12.0,
    tile_cols: int = 8,
    tile_rows: int = 6,
    global_tile_mad_min: float = 10.0,
) -> tuple[float, int, float]:
    """Computes `(roi_changed_ratio, global_changed_tiles, global_similarity)` in pure NumPy (<0.5ms).

    - `roi_changed_ratio`: fraction of pixels in the `+-roi_radius_norm` ROI around `point_norm`
      whose luminance changed by `>= roi_pixel_diff_min` (0..255 scale).
    - `global_changed_tiles`: count of `8x6` tiles whose per-tile MAD is `>= global_tile_mad_min`.
      A single-tile menu-bar clock tick or blinking cursor yields `global_changed_tiles <= 1`.
    - `global_similarity`: `1.0 - mean_abs_diff / 255.0` in `[0.0, 1.0]`.
    """
    a = pre.to_array().astype(np.int16)
    b = post.to_array().astype(np.int16)
    diff = np.abs(a - b)

    roi_changed_ratio = 0.0
    if point_norm is not None:
        nx, ny = point_norm
        x0 = max(0, int(math.floor((nx - roi_radius_norm) * pre.width / 1000.0)))
        x1 = min(pre.width, max(x0 + 1, int(math.ceil((nx + roi_radius_norm) * pre.width / 1000.0))))
        y0 = max(0, int(math.floor((ny - roi_radius_norm) * pre.height / 1000.0)))
        y1 = min(pre.height, max(y0 + 1, int(math.ceil((ny + roi_radius_norm) * pre.height / 1000.0))))
        roi = diff[y0:y1, x0:x1]
        if roi.size > 0:
            roi_changed_ratio = float(np.mean(roi >= roi_pixel_diff_min))

    th = max(1, pre.height // tile_rows)
    tw = max(1, pre.width // tile_cols)
    usable_h = th * tile_rows
    usable_w = tw * tile_cols
    tiles = diff[:usable_h, :usable_w].reshape(tile_rows, th, tile_cols, tw)
    tile_mads = tiles.mean(axis=(1, 3))
    global_changed_tiles = int(np.sum(tile_mads >= global_tile_mad_min))

    global_similarity = float(max(0.0, min(1.0, 1.0 - (float(diff.mean()) / 255.0))))
    return round(roi_changed_ratio, 4), global_changed_tiles, round(global_similarity, 4)


@dataclass(frozen=True)
class Block0Anchor:
    """Immutable Step-1 visual/goal anchor preventing multi-step drift."""

    goal: str
    correction_focus: Optional[str]
    initial_grid: LumaGrid
    initial_pi_peak: Optional[tuple[float, float]] = None
    step_created: int = 1


@dataclass(frozen=True)
class AttentionTelemetry:
    """Decode-only white-box GQA QxK telemetry across LFM3-VL full_attention layers."""

    visual_ratio: float
    peak_norm: tuple[float, float]
    bbox_norm: tuple[float, float, float, float]
    hook_overhead_ms: float
    grid_hw: tuple[int, int] = (0, 0)
    pi_grid: tuple[float, ...] = ()
    target_patch_mass: Optional[float] = None
    layers_sampled: tuple[int, ...] = FULL_ATTENTION_LAYERS
    coord_token_count: int = 0
    total_decode_steps: int = 0


def compute_target_patch_mass(
    telemetry: AttentionTelemetry,
    point_norm: tuple[float, float],
    radius_norm: float = 95.0,
) -> Optional[float]:
    """Sums normalized patch mass `Pi_j` inside `radius_norm` (Chebyshev/Euclidean disk) of `point_norm`."""
    if telemetry.target_patch_mass is not None and not telemetry.pi_grid:
        return float(telemetry.target_patch_mass)
    gh, gw = telemetry.grid_hw
    if gh <= 0 or gw <= 0 or len(telemetry.pi_grid) != gh * gw:
        return telemetry.target_patch_mass
    px, py = float(point_norm[0]), float(point_norm[1])
    mass = 0.0
    cell_w = 1000.0 / gw
    cell_h = 1000.0 / gh
    # Always include at least the containing patch + radius neighborhood
    eff_r = max(radius_norm, 0.5 * math.hypot(cell_w, cell_h))
    for r in range(gh):
        cy = (r + 0.5) * cell_h
        dy = cy - py
        if abs(dy) > eff_r:
            continue
        row_off = r * gw
        for c in range(gw):
            cx = (c + 0.5) * cell_w
            dx = cx - px
            if dx * dx + dy * dy <= eff_r * eff_r:
                mass += telemetry.pi_grid[row_off + c]
    return round(float(mass), 5)


@dataclass(frozen=True)
class VlPrediction:
    raw_text: str
    elapsed_ms: float
    attention: Optional[AttentionTelemetry] = None
    generate_ms: Optional[float] = None


@dataclass(frozen=True)
class WarmupReport:
    already_warm: bool
    load_ms: float
    warmup_ms: float
    attention_layers: tuple[int, ...] = FULL_ATTENTION_LAYERS


@dataclass(frozen=True)
class GroundingPolicy:
    default_res: tuple[int, int] = DEFAULT_RES
    escalation_res: tuple[int, int] = ESCALATION_RES
    crop_res: tuple[int, int] = DEFAULT_RES  # MUST be an already MPS-warmed shape
    attention_gate_enabled: bool = True
    # Calibrated on Apple M5 Max MPS over P1 20-trajectory (81-step) Stage 2B distribution:
    # Real grounded click r_t min is 0.391 (640x480) / 0.466 (1024x768);
    # sink-immune divergence median is 62.6 / 69.4; target_patch_mass median is 0.169 / 0.214.
    attn_ratio_min: float = 0.25
    attn_ratio_abort: float = 0.08
    attn_divergence_max: float = 260.0
    min_target_patch_mass: float = 0.024
    patch_radius_norm: float = 95.0
    crop_span_norm: float = 680.0
    max_crop_retries: int = 1
    roi_radius_norm: float = 80.0
    roi_change_threshold: float = 0.035
    global_tile_mad_min: float = 10.0
    global_min_changed_tiles: int = 2
    anchor_drift_similarity_min: float = 0.55
    max_stagnant_steps: int = 2
    preview_dir: Optional[Path] = Path(DEFAULT_PREVIEW_DIR)


@dataclass
class GroundingState:
    """Opaque per-session state token owned by `SessionState` and dropped on session end."""

    _anchor: Optional[Block0Anchor] = None
    _last_frame: Optional[Image.Image] = None
    _last_capture_meta: Optional[dict[str, Any]] = None
    _replay_seq: Optional[list[dict[str, Any]]] = None
    _replay_cursor: int = 0
    _stagnant_streak: int = 0
    _force_escalate_next: bool = False
    _recovery_hint: Optional[str] = None
    _step_history: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class StepRequest:
    session_id: str
    step_index: int
    goal: str
    screenshot_override: Optional[str] = None
    is_cancelled: CancelCheck = lambda: False


@dataclass(frozen=True)
class AttentionGateSummary:
    visual_ratio: Optional[float]
    peak_norm: Optional[tuple[float, float]]
    bbox_norm: Optional[tuple[float, float, float, float]]
    divergence_norm: Optional[float]
    target_patch_mass: Optional[float]
    gate_triggered: bool
    crop_regrounded: bool
    crop_window: Optional[tuple[float, float, float, float]]
    crop_resolution: Optional[tuple[int, int]]
    trigger_reason: Optional[str]
    hook_overhead_ms: float

    @classmethod
    def empty(cls) -> "AttentionGateSummary":
        return cls(
            visual_ratio=None,
            peak_norm=None,
            bbox_norm=None,
            divergence_norm=None,
            target_patch_mass=None,
            gate_triggered=False,
            crop_regrounded=False,
            crop_window=None,
            crop_resolution=None,
            trigger_reason=None,
            hook_overhead_ms=0.0,
        )

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "visual_ratio": self.visual_ratio,
            "peak_norm": list(self.peak_norm) if self.peak_norm is not None else None,
            "bbox_norm": list(self.bbox_norm) if self.bbox_norm is not None else None,
            "divergence_norm": self.divergence_norm,
            "target_patch_mass": self.target_patch_mass,
            "gate_triggered": self.gate_triggered,
            "crop_regrounded": self.crop_regrounded,
            "crop_window": list(self.crop_window) if self.crop_window is not None else None,
            "crop_resolution": list(self.crop_resolution) if self.crop_resolution is not None else None,
            "trigger_reason": self.trigger_reason,
            "hook_overhead_ms": self.hook_overhead_ms,
        }


@dataclass(frozen=True)
class GroundedProposal:
    status: Literal["proposed", "done", "ungrounded", "cancelled"]
    action: Optional[dict[str, Any]]
    logical_px: Optional[tuple[int, int]]
    preview_path: Optional[Path]
    perm_title: str
    perm_description: str
    step_note_zh: str
    summary_zh: str
    resolution: tuple[int, int]
    escalated: bool
    infer_ms: float
    attention: AttentionGateSummary
    capture_meta: dict[str, Any]
    raw_output: str = ""
    generate_ms: float = 0.0
    _pre_frame: Any = field(default=None, repr=False, compare=False)
    _pre_luma: Optional[LumaGrid] = field(default=None, repr=False, compare=False)
    _preview_px: Optional[tuple[int, int]] = field(default=None, repr=False)


@dataclass(frozen=True)
class ExecutionReceipt:
    executed_live: bool
    dry_run: bool
    is_cancelled: CancelCheck = lambda: False


@dataclass(frozen=True)
class StepVerification:
    effect: Literal[
        "changed_local",
        "changed_global",
        "stagnant",
        "drifted",
        "dry_run_simulated",
        "unobserved_terminal",
        "cancelled",
    ]
    roi_changed_ratio: float
    global_changed_tiles: int
    anchor_similarity: float
    should_stop: bool
    spoken_note_zh: str


# ── Strictly 2 Internal Ports ────────────────────────────────────────────────


class VlPredictorPort(Protocol):
    def ensure_loaded(self) -> WarmupReport: ...

    def predict_with_attention(
        self,
        image: Image.Image,
        goal: str,
        step_history: list[str],
        resolution: tuple[int, int],
        *,
        capture_attention: bool = True,
    ) -> VlPrediction: ...


class ScreenCapturePort(Protocol):
    def is_replay_mode(self) -> bool: ...

    def resolve_replay_sequence(
        self, goal: str, explicit_path: Optional[str] = None
    ) -> list[dict[str, Any]]: ...

    def capture_live(self) -> tuple[Image.Image, dict[str, Any]]: ...

    def load_frame(self, entry: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]: ...


# ── Screen Capture Adapters (Production + Replay/Test) ───────────────────────


def _resolve_manifest_sequence(
    goal: str,
    *,
    explicit_path: Optional[str] = None,
    replay_image: Optional[Path] = None,
    manifest: Optional[dict[str, Any]] = None,
    replay_trajectory: Optional[str] = None,
) -> list[dict[str, Any]]:
    if explicit_path:
        return [{"image_path": explicit_path, "meta": {"source": "prompt_override"}}]
    if replay_image is not None:
        return [{"image_path": str(replay_image), "meta": {"source": "replay_image"}}]
    if manifest is None:
        return []

    if replay_trajectory:
        for item in manifest.get("p2_audio_linked", []):
            if item.get("id") == replay_trajectory:
                return [{"image_path": item["image_path"], "meta": item}]
        for traj in manifest.get("trajectories", []):
            if traj.get("trajectory_id") == replay_trajectory:
                return [{"image_path": s["image_path"], "meta": s} for s in traj.get("steps", [])]

    best_item = None
    best_score = -1.0
    goal_lower = goal.lower()
    goal_chars = {c for c in goal if "\u4e00" <= c <= "\u9fff"}
    for item in manifest.get("p2_audio_linked", []):
        score = 0.0
        for ctrl in item.get("target_en_controls") or []:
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

    trajs = manifest.get("trajectories", [])
    if trajs and trajs[0].get("steps"):
        s0 = trajs[0]["steps"][0]
        return [{"image_path": s0["image_path"], "meta": s0}]
    return []


def _load_frame_entry(entry: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
    if "image" in entry and isinstance(entry["image"], Image.Image):
        img = entry["image"].convert("RGB")
        meta = dict(entry.get("meta") or {"source": "in_memory"})
        return img, meta
    img_path = Path(entry["image_path"])
    with Image.open(img_path) as im:
        img = im.convert("RGB")
    meta = dict(entry.get("meta") or {"image_path": str(img_path)})
    return img, meta


class MacOsScreenCaptureAdapter:
    """Production macOS screencapture + Retina CGDisplayBounds adapter."""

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
        self._manifest: Optional[dict[str, Any]] = (
            json.loads(replay_manifest.read_text(encoding="utf-8")) if replay_manifest is not None else None
        )

    def is_replay_mode(self) -> bool:
        return self.replay_image is not None or self._manifest is not None

    def resolve_replay_sequence(
        self, goal: str, explicit_path: Optional[str] = None
    ) -> list[dict[str, Any]]:
        return _resolve_manifest_sequence(
            goal,
            explicit_path=explicit_path,
            replay_image=self.replay_image,
            manifest=self._manifest,
            replay_trajectory=self.replay_trajectory,
        )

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

    def load_frame(self, entry: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
        return _load_frame_entry(entry)


# Backwards-compatible alias used by existing ACP worker callers & tests.
ScreenshotSource = MacOsScreenCaptureAdapter


class ReplayScreenAdapter:
    """Deterministic zero-OS-capture adapter for `--replay-manifest`, `--replay-image`, and in-memory tests."""

    def __init__(
        self,
        *,
        frames: Optional[Sequence[Image.Image]] = None,
        metas: Optional[Sequence[dict[str, Any]]] = None,
        replay_image: Optional[Path] = None,
        replay_manifest: Optional[Path] = None,
        replay_trajectory: Optional[str] = None,
    ) -> None:
        self._frames = [f.convert("RGB") for f in frames] if frames is not None else None
        self._metas = list(metas) if metas is not None else None
        self.replay_image = replay_image
        self.replay_manifest_path = replay_manifest
        self.replay_trajectory = replay_trajectory
        self._manifest: Optional[dict[str, Any]] = (
            json.loads(replay_manifest.read_text(encoding="utf-8")) if replay_manifest is not None else None
        )

    def is_replay_mode(self) -> bool:
        return True

    def resolve_replay_sequence(
        self, goal: str, explicit_path: Optional[str] = None
    ) -> list[dict[str, Any]]:
        if explicit_path:
            return [{"image_path": explicit_path, "meta": {"source": "prompt_override"}}]
        if self._frames is not None:
            entries: list[dict[str, Any]] = []
            for idx, img in enumerate(self._frames):
                meta = (
                    dict(self._metas[idx])
                    if self._metas is not None and idx < len(self._metas)
                    else {
                        "source": "in_memory_replay",
                        "frame_index": idx,
                        "physical_width": img.width,
                        "physical_height": img.height,
                        "logical_width": img.width,
                        "logical_height": img.height,
                        "retina_scale": 1.0,
                    }
                )
                entries.append({"image": img, "meta": meta})
            return entries
        return _resolve_manifest_sequence(
            goal,
            explicit_path=explicit_path,
            replay_image=self.replay_image,
            manifest=self._manifest,
            replay_trajectory=self.replay_trajectory,
        )

    def capture_live(self) -> tuple[Image.Image, dict[str, Any]]:
        raise ReplaySourceEmptyError("ReplayScreenAdapter never calls macOS live screencapture")

    def load_frame(self, entry: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
        return _load_frame_entry(entry)


# ── White-Box Decode-Only GQA Attention Hook (Zero `sdpa` Breakage) ──────────


def _discover_full_attention_layers(model: Any) -> tuple[int, ...]:
    """Discovers `full_attention` text layer indices from LFM3-VL config."""
    try:
        text_cfg = model.config.text_config
        layer_types = getattr(text_cfg, "layer_types", None)
        if layer_types:
            found = tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
            if found:
                return found
    except Exception:
        pass
    return FULL_ATTENTION_LAYERS


def _extract_k_cached(past_key_values: Any, layer_idx: int) -> Any:
    """Reads post-RoPE cached keys `[B, num_kv, S, head_dim]` without duplicating KV memory."""
    if past_key_values is None:
        return None
    layers = getattr(past_key_values, "layers", None)
    if layers is not None and layer_idx < len(layers):
        return getattr(layers[layer_idx], "keys", None)
    key_cache = getattr(past_key_values, "key_cache", None)
    if key_cache is not None and layer_idx < len(key_cache):
        return key_cache[layer_idx]
    return None


def _select_coord_decode_steps(token_strs: list[str], num_decode_steps: int) -> list[int]:
    """Identifies decode step indices `s` whose emitted token (`gen_ids[s + 1]`) carries click
    coordinate digits after `"point"` (so JSON syntax tokens don't dilute `r_t` / `Pi_j`)."""
    if num_decode_steps <= 0 or len(token_strs) <= 1:
        return []
    seen_point = False
    in_brackets = False
    coord_steps: list[int] = []
    # `gen_ids[0]` is emitted by prefill; `gen_ids[s + 1]` is emitted by decode step `s`.
    full_prefix = ""
    for g_idx, piece in enumerate(token_strs):
        full_prefix += piece
        if '"point"' in full_prefix or "point" in full_prefix:
            seen_point = True
        if seen_point and "[" in piece:
            in_brackets = True
        step_idx = g_idx - 1
        if 0 <= step_idx < num_decode_steps and seen_point and in_brackets:
            if any(ch.isdigit() for ch in piece):
                coord_steps.append(step_idx)
        if in_brackets and "]" in piece:
            break
    if coord_steps:
        return coord_steps
    # Fallback: any digit-bearing decode step (e.g. XML `<parameter=point>[x, y]`)
    digit_steps = [
        g_idx - 1
        for g_idx, piece in enumerate(token_strs)
        if 0 <= (g_idx - 1) < num_decode_steps and any(ch.isdigit() for ch in piece)
    ]
    if digit_steps:
        return digit_steps
    return list(range(num_decode_steps))


class _DecodeGqaAttentionHook:
    """Scoped decode-only (`q_len == 1`) GQA QxK probe across LFM3-VL `full_attention` layers.

    Leaves `config._attn_implementation == "sdpa"` and `output_attentions=False` completely
    untouched. Precomputes visual token spans on CPU (zero MPS `.item()` syncs in `__init__`).
    During `generate()`, prefill (`q_len > 1`) returns immediately and decode steps perform ZERO
    GPU math — only stashing tensor references (`q_norm` output, shared `(cos, sin)`, and
    `past_key_values`). After `generate()` finishes, runs ONE single vectorized 3D Metal `bmm`
    over contiguous cached keys + additive causal bias + float32 softmax over ONLY the
    coordinate-emitting decode steps across all 6 layers, followed by ONE `.cpu()` readback.
    """

    def __init__(
        self,
        model: Any,
        input_ids: Any,
        image_grid_thw: Any,
        torch_mod: Any,
        *,
        image_token_id: int = DEFAULT_IMAGE_TOKEN_ID,
    ) -> None:
        self._model = model
        self._torch = torch_mod
        self.target_layers = _discover_full_attention_layers(model)
        self._handles: list[Any] = []
        self._q_steps: dict[int, list[Any]] = {i: [] for i in self.target_layers}
        self._pos_steps: list[tuple[Any, Any]] = []
        self._pkv: Any = None
        self._scaling: float = 128.0**-0.5
        self._in_len = int(input_ids.shape[1]) if hasattr(input_ids, "shape") else 0
        self._hook_time_sec = 0.0
        self._failed_error: Optional[str] = None
        self._active = False

        # Compute visual token slice & patch grid on CPU (avoids MPS .item() syncs when CPU inputs are passed).
        ids_1d = input_ids[0]
        vis_pos = (ids_1d == image_token_id).nonzero(as_tuple=False).squeeze(-1)
        self._num_vis = int(vis_pos.numel())
        self._vis_contiguous = False
        self._vis_start = 0
        self._vis_end = 0
        self._vis_indices = vis_pos
        if self._num_vis > 0:
            v0 = int(vis_pos[0].item())
            v1 = int(vis_pos[-1].item()) + 1
            if v1 - v0 == self._num_vis:
                self._vis_contiguous = True
                self._vis_start = v0
                self._vis_end = v1

        merge = int(getattr(getattr(model.config, "vision_config", None), "spatial_merge_size", 2))
        if image_grid_thw is not None and int(image_grid_thw.numel()) >= 3:
            gh = int(image_grid_thw[0, 1].item()) // merge
            gw = int(image_grid_thw[0, 2].item()) // merge
        else:
            gh, gw = 0, 0
        self._grid_hw = (gh, gw) if (gh * gw == self._num_vis and self._num_vis > 0) else (0, 0)

    def __enter__(self) -> "_DecodeGqaAttentionHook":
        if self._num_vis <= 0:
            return self
        try:
            lm_layers = self._model.model.language_model.layers
            first_layer = self.target_layers[0] if self.target_layers else None
            attached = 0
            for layer_idx in self.target_layers:
                if layer_idx >= len(lm_layers):
                    continue
                layer = lm_layers[layer_idx]
                attn = getattr(layer, "self_attn", None)
                q_norm = getattr(attn, "q_norm", None) if attn is not None else None
                if attn is None or q_norm is None:
                    continue
                self._scaling = float(getattr(attn, "scaling", self._scaling))
                self._handles.append(q_norm.register_forward_hook(self._make_q_norm_hook(layer_idx)))
                if layer_idx == first_layer:
                    self._handles.append(
                        attn.register_forward_hook(self._make_meta_hook(), with_kwargs=True)
                    )
                attached += 1
            self._active = attached == len(self.target_layers) and attached > 0
        except Exception as exc:
            self._failed_error = str(exc)
            self._cleanup()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._cleanup()
        if exc_type is not None:
            self.clear_buffers()

    def _cleanup(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def _make_q_norm_hook(self, layer_idx: int) -> Callable[..., None]:
        q_buf = self._q_steps[layer_idx]

        def _q_norm_hook(_mod: Any, _args: Any, output: Any) -> None:
            if output is not None and output.ndim == 4 and output.shape[1] == 1:
                q_buf.append(output)

        return _q_norm_hook

    def _make_meta_hook(self) -> Callable[..., None]:
        pos_buf = self._pos_steps

        def _meta_hook(_module: Any, args: Any, kwargs: Any, _output: Any) -> None:
            hs = args[0] if args else kwargs.get("hidden_states")
            if hs is None or hs.ndim != 3 or hs.shape[1] != 1:
                return
            pos_emb = args[1] if len(args) > 1 else kwargs.get("position_embeddings")
            pkv = args[3] if len(args) > 3 else kwargs.get("past_key_values")
            if pos_emb is not None:
                pos_buf.append(pos_emb)
            if pkv is not None:
                self._pkv = pkv

        return _meta_hook

    def _compute_batched_vis_probs(
        self, step_indices: Optional[list[int]] = None, *, mean_over_layers: bool = False
    ) -> Optional[np.ndarray]:
        """Runs ONE single constant-shape bucketed 3D Metal `bmm` over contiguous cached keys +
        CPU-built additive causal bias + float32 softmax across all 6 `full_attention` layers,
        followed by ONE `.cpu().numpy()` readback and NumPy visual-span slicing.

        Bucketing `(T_sel -> T_bucket, kv_len -> S_bucket)` eliminates per-length MPSGraph shader
        recompilation stalls across varying prompt/coordinate lengths.
        """
        if not self._active or self._failed_error is not None or self._pkv is None:
            return None
        torch = self._torch
        F = torch.nn.functional
        counts = [len(self._q_steps[i]) for i in self.target_layers]
        t_dec = min(counts) if counts else 0
        t_dec = min(t_dec, len(self._pos_steps))
        if t_dec <= 0:
            return None

        sel = [s for s in (step_indices if step_indices is not None else range(t_dec)) if 0 <= s < t_dec]
        if not sel:
            sel = list(range(t_dec))
        t_sel = len(sel)

        k_list = [_extract_k_cached(self._pkv, lidx) for lidx in self.target_layers]
        if any(k is None for k in k_list):
            return None
        k_all = torch.cat(k_list, dim=0)  # [L, num_kv, kv_len, head_dim] contiguous
        num_layers, num_kv, kv_len, head_dim = k_all.shape
        half = head_dim // 2

        if t_sel == 1:
            s0 = sel[0]
            q_all = torch.cat([self._q_steps[lidx][s0] for lidx in self.target_layers], dim=0).transpose(1, 2)
            cos_all = self._pos_steps[s0][0].unsqueeze(1).float()
            sin_all = self._pos_steps[s0][1].unsqueeze(1).float()
        else:
            q_all = torch.cat(
                [torch.cat([self._q_steps[lidx][s] for s in sel], dim=1) for lidx in self.target_layers],
                dim=0,
            ).transpose(1, 2)  # [L, num_q, T_sel, head_dim]
            cos_all = torch.cat([self._pos_steps[s][0] for s in sel], dim=1).unsqueeze(1).float()
            sin_all = torch.cat([self._pos_steps[s][1] for s in sel], dim=1).unsqueeze(1).float()

        num_q = q_all.shape[1]
        groups = num_q // num_kv

        # Exact Lfm3Attention RoPE math (float32 rotation, cast back to q.dtype)
        q_f = q_all.float()
        q_rot = (q_f * cos_all) + (torch.cat((-q_f[..., half:], q_f[..., :half]), dim=-1) * sin_all)
        q_rot = q_rot.to(q_all.dtype)

        # Pad to constant MPS buckets (T_bucket in {4, 8, ...}, S_bucket in {512, 1024, 2048, ...})
        # so Metal executes a pre-compiled constant-shape 3D bmm + add + softmax graph.
        t_bucket = 4 if t_sel <= 4 else ((t_sel + 3) // 4) * 4
        s_bucket = 512
        while s_bucket < kv_len:
            s_bucket *= 2

        q_pad = F.pad(q_rot, (0, 0, 0, t_bucket - t_sel)) if t_bucket > t_sel else q_rot
        k_pad = F.pad(k_all, (0, 0, 0, s_bucket - kv_len)) if s_bucket > kv_len else k_all

        q_3d = q_pad.reshape(num_layers * num_kv, groups * t_bucket, head_dim)
        k_3d = k_pad.reshape(num_layers * num_kv, s_bucket, head_dim)
        scores = (torch.bmm(q_3d, k_3d.transpose(1, 2)) * self._scaling).view(
            num_layers, num_q, t_bucket, s_bucket
        )

        # CPU-built additive causal + padding bias (zero MPS slice_scatter/masked_fill compiles).
        bias = torch.full((1, 1, t_bucket, s_bucket), float("-inf"), dtype=scores.dtype)
        for ti, s in enumerate(sel):
            sl = min(kv_len, self._in_len + s + 1)
            bias[:, :, ti, :sl] = 0.0
        for ti in range(t_sel, t_bucket):
            bias[:, :, ti, 0] = 0.0

        probs = torch.softmax(scores + bias.to(scores.device), dim=-1, dtype=torch.float32)
        if mean_over_layers:
            # Constant output shape [t_bucket, s_bucket] -> single tiny .cpu() transfer, slice in NumPy!
            probs_np = probs.mean(dim=(0, 1)).detach().cpu().numpy()[:t_sel]
            if self._vis_contiguous:
                return probs_np[:, self._vis_start : self._vis_end]
            vis_idx = self._vis_indices.detach().cpu().numpy()
            return probs_np[:, vis_idx]

        probs_np = probs.mean(dim=1).detach().cpu().numpy()[:, :t_sel]
        if self._vis_contiguous:
            return probs_np[..., self._vis_start : self._vis_end]
        vis_idx = self._vis_indices.detach().cpu().numpy()
        return probs_np[..., vis_idx]

    def clear_buffers(self) -> None:
        for buf in self._q_steps.values():
            buf.clear()
        self._pos_steps.clear()
        self._pkv = None

    def finalize_raw_layer_vis(self) -> Optional[np.ndarray]:
        """Returns `[L, T_dec, N_vis]` float32 numpy array via ONE single `.cpu()` transfer."""
        return self._compute_batched_vis_probs(None, mean_over_layers=False)

    def build_telemetry(self, token_strs: list[str]) -> Optional[AttentionTelemetry]:
        """Runs ONE constant-shape batched 3D bmm over coordinate tokens + ONE `.cpu()` readback."""
        if not self._active or self._failed_error is not None:
            self.clear_buffers()
            return None
        counts = [len(self._q_steps[i]) for i in self.target_layers]
        t_dec = min(counts) if counts else 0
        t_dec = min(t_dec, len(self._pos_steps))
        if t_dec <= 0:
            self.clear_buffers()
            return None

        coord_steps = _select_coord_decode_steps(token_strs, t_dec)
        t0 = time.perf_counter()
        with self._torch.no_grad():
            mean_vis_np = self._compute_batched_vis_probs(
                coord_steps, mean_over_layers=True
            )  # [T_coord, N_vis] numpy array
        if mean_vis_np is None:
            self.clear_buffers()
            return None
        self._hook_time_sec += time.perf_counter() - t0
        self.clear_buffers()

        r_t_per_step = mean_vis_np.sum(axis=1)
        visual_ratio = float(np.mean(r_t_per_step))

        pi_raw = mean_vis_np.mean(axis=0)  # [N_vis]
        pi_sum = float(pi_raw.sum())
        if pi_sum > 1e-12:
            pi_norm = pi_raw / pi_sum
        else:
            pi_norm = np.full_like(pi_raw, 1.0 / max(len(pi_raw), 1))

        gh, gw = self._grid_hw
        if gh > 0 and gw > 0 and len(pi_norm) == gh * gw:
            grid_2d = pi_norm.reshape((gh, gw))
            # Sink-immune 3x3 local density peak (`sum_3x3 - max_3x3`): suppresses isolated
            # single-pixel border attention sinks while preserving real multi-patch UI widgets.
            if gh >= 3 and gw >= 3:
                padded = np.pad(grid_2d, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
                win_stack = np.stack(
                    [
                        padded[dr : dr + gh, dc : dc + gw]
                        for dr in range(3)
                        for dc in range(3)
                    ],
                    axis=0,
                )
                density_2d = win_stack.sum(axis=0) - win_stack.max(axis=0)
                flat_peak = int(np.argmax(density_2d))
            else:
                density_2d = grid_2d
                flat_peak = int(np.argmax(pi_norm))
            pr, pc = divmod(flat_peak, gw)
            cell_w = 1000.0 / gw
            cell_h = 1000.0 / gh
            peak_x = (pc + 0.5) * cell_w
            peak_y = (pr + 0.5) * cell_h

            peak_val = float(density_2d[pr, pc])
            hot = np.argwhere(density_2d >= max(peak_val * 0.35, 1e-6))
            if hot.size > 0:
                r_min, c_min = int(hot[:, 0].min()), int(hot[:, 1].min())
                r_max, c_max = int(hot[:, 0].max()), int(hot[:, 1].max())
                bbox = (
                    round(c_min * cell_w, 2),
                    round(r_min * cell_h, 2),
                    round((c_max + 1) * cell_w, 2),
                    round((r_max + 1) * cell_h, 2),
                )
            else:
                bbox = (
                    round(pc * cell_w, 2),
                    round(pr * cell_h, 2),
                    round((pc + 1) * cell_w, 2),
                    round((pr + 1) * cell_h, 2),
                )
            pi_tuple = tuple(round(float(x), 6) for x in pi_norm.tolist())
        else:
            peak_x, peak_y = 500.0, 500.0
            bbox = (0.0, 0.0, 1000.0, 1000.0)
            pi_tuple = ()

        return AttentionTelemetry(
            visual_ratio=round(visual_ratio, 5),
            peak_norm=(round(peak_x, 2), round(peak_y, 2)),
            bbox_norm=bbox,
            hook_overhead_ms=round(self._hook_time_sec * 1000.0, 3),
            grid_hw=(gh, gw),
            pi_grid=pi_tuple,
            layers_sampled=self.target_layers,
            coord_token_count=len(coord_steps),
            total_decode_steps=t_dec,
        )


# ── Predictor Adapters (Production MPS + Deterministic Mock) ─────────────────


class Lfm3VlPredictor:
    """Resident LFM3-VL-2B predictor on PyTorch MPS bf16 with decode-only GQA attention hook."""

    def __init__(self, model_dir: str, omni_dir: str, device: str = "mps") -> None:
        self.model_dir = model_dir
        self.omni_dir = omni_dir
        self.device = device
        self._loaded = False
        self._model = None
        self._proc = None
        self._tok = None
        self._torch = None
        self._attention_layers: tuple[int, ...] = FULL_ATTENTION_LAYERS
        self._hook_warned = False
        self.load_ms = 0.0
        self.warmup_ms = 0.0

    def ensure_loaded(self) -> WarmupReport:
        if self._loaded:
            return WarmupReport(
                already_warm=True,
                load_ms=self.load_ms,
                warmup_ms=self.warmup_ms,
                attention_layers=self._attention_layers,
            )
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
        self._attention_layers = _discover_full_attention_layers(model)
        self.load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        _log(f"Loaded LFM3-VL-2B from {self.model_dir} on {self.device} bf16 in {self.load_ms:.1f}ms")

        # MPS startup warmup: 2 rounds at 640x480 + 1 round at 1024x768 so both default,
        # escalation, and bounded-crop resolutions are pre-compiled before Turn 1.
        wt0 = time.perf_counter()
        dummy_640 = Image.new("RGB", DEFAULT_RES, color=(32, 36, 44))
        for _ in range(2):
            self._generate_raw(
                dummy_640, "点击按钮", [], resolution=DEFAULT_RES, max_new_tokens=16, capture_attention=True
            )
        dummy_1024 = Image.new("RGB", ESCALATION_RES, color=(32, 36, 44))
        self._generate_raw(
            dummy_1024, "点击按钮", [], resolution=ESCALATION_RES, max_new_tokens=16, capture_attention=True
        )
        self.warmup_ms = round((time.perf_counter() - wt0) * 1000.0, 1)
        self._loaded = True
        _log(f"MPS warmup complete (2x640 + 1x1024) in {self.warmup_ms:.1f}ms")
        return WarmupReport(
            already_warm=False,
            load_ms=self.load_ms,
            warmup_ms=self.warmup_ms,
            attention_layers=self._attention_layers,
        )

    def _sync(self) -> None:
        torch = self._torch
        if torch is not None and self.device == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()

    def prepare_inputs(
        self,
        image: Image.Image,
        goal: str,
        step_history: list[str],
        resolution: tuple[int, int],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Builds `(cpu_inputs, dev_inputs)` for LFM3-VL-2B (shared by inference, parity & prefill checks)."""
        torch = self._torch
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
        prompt_text = prompt_text + '{"action":"'
        cpu_inputs = self._proc(images=[resized], text=prompt_text, return_tensors="pt")
        dtype = torch.bfloat16
        dev_inputs: dict[str, Any] = {}
        for k, v in cpu_inputs.items():
            if isinstance(v, torch.Tensor):
                if torch.is_floating_point(v):
                    dev_inputs[k] = v.to(device=self.device, dtype=dtype)
                else:
                    dev_inputs[k] = v.to(device=self.device)
            else:
                dev_inputs[k] = v
        return cpu_inputs, dev_inputs

    def _generate_raw(
        self,
        image: Image.Image,
        goal: str,
        step_history: list[str],
        resolution: tuple[int, int],
        max_new_tokens: int = 48,
        capture_attention: bool = True,
    ) -> VlPrediction:
        torch = self._torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        json_prefix = '{"action":"'
        cpu_inputs, dev_inputs = self.prepare_inputs(image, goal, step_history, resolution)
        in_len = int(cpu_inputs["input_ids"].shape[1])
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
                if "]" in last_tok and '"point"' in text:
                    return bool(parse_gui_action(_close_complete_click_json(text))["format_valid"])
                return False

        hook: Optional[_DecodeGqaAttentionHook] = None
        if capture_attention:
            img_tok_id = int(getattr(self._model.config, "image_token_id", DEFAULT_IMAGE_TOKEN_ID))
            # Pass CPU tensors to avoid any MPS .item() sync in __init__!
            hook = _DecodeGqaAttentionHook(
                self._model,
                cpu_inputs["input_ids"],
                cpu_inputs.get("image_grid_thw"),
                torch,
                image_token_id=img_tok_id,
            )

        self._sync()
        t0 = time.perf_counter()
        with torch.no_grad(), (hook if hook is not None else contextlib.nullcontext()):
            out_ids = self._model.generate(
                **dev_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                stopping_criteria=StoppingCriteriaList([_CompleteActionStopper()]),
            )
        self._sync()
        generate_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gen_ids = out_ids[0, in_len:]
        gen_list = gen_ids.tolist()
        raw = (json_prefix + self._tok.decode(gen_ids, skip_special_tokens=True)).strip()
        raw = _close_complete_click_json(raw)

        telemetry: Optional[AttentionTelemetry] = None
        if hook is not None:
            try:
                if hook._failed_error is not None:
                    if not self._hook_warned:
                        _log(f"Decode attention hook fail-open: {hook._failed_error}")
                        self._hook_warned = True
                    hook.clear_buffers()
                elif '"click"' in raw or "click" in raw.lower():
                    token_strs = [self._tok.decode([tid], skip_special_tokens=True) for tid in gen_list]
                    telemetry = hook.build_telemetry(token_strs)
                else:
                    hook.clear_buffers()
            except Exception as exc:
                hook.clear_buffers()
                if not self._hook_warned:
                    _log(f"Decode attention telemetry fail-open: {exc}")
                    self._hook_warned = True
                telemetry = None

        # Honest total end-to-end latency includes both generate() AND hook.build_telemetry()!
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return VlPrediction(
            raw_text=raw,
            elapsed_ms=elapsed_ms,
            attention=telemetry,
            generate_ms=generate_ms,
        )

    def predict_with_attention(
        self,
        image: Image.Image,
        goal: str,
        step_history: list[str],
        resolution: tuple[int, int],
        *,
        capture_attention: bool = True,
    ) -> VlPrediction:
        self.ensure_loaded()
        return self._generate_raw(
            image,
            goal,
            step_history,
            resolution=resolution,
            max_new_tokens=48,
            capture_attention=capture_attention,
        )


def _coerce_attention(obj: Any) -> Optional[AttentionTelemetry]:
    if obj is None:
        return None
    if isinstance(obj, AttentionTelemetry):
        return obj
    if isinstance(obj, dict):
        peak = obj.get("peak_norm") or (500.0, 500.0)
        bbox = obj.get("bbox_norm") or (
            max(0.0, float(peak[0]) - 50.0),
            max(0.0, float(peak[1]) - 50.0),
            min(1000.0, float(peak[0]) + 50.0),
            min(1000.0, float(peak[1]) + 50.0),
        )
        grid_hw = tuple(obj.get("grid_hw") or (0, 0))
        pi_grid = tuple(float(x) for x in (obj.get("pi_grid") or ()))
        return AttentionTelemetry(
            visual_ratio=float(obj.get("visual_ratio", 0.35)),
            peak_norm=(float(peak[0]), float(peak[1])),
            bbox_norm=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            hook_overhead_ms=float(obj.get("hook_overhead_ms", 0.12)),
            grid_hw=(int(grid_hw[0]), int(grid_hw[1])) if len(grid_hw) == 2 else (0, 0),
            pi_grid=pi_grid,
            target_patch_mass=(
                float(obj["target_patch_mass"]) if obj.get("target_patch_mass") is not None else None
            ),
        )
    return None


class MockVlPredictor:
    """Deterministic zero-GPU predictor double supporting CLI string specs AND rich telemetry dicts."""

    def __init__(self, spec: Any) -> None:
        self.spec = spec
        self.calls: list[dict[str, Any]] = []
        self.init_count = 0
        self._queue: list[VlPrediction] = []

        if isinstance(spec, list):
            for item in spec:
                self._queue.append(self._parse_item(item))
        elif isinstance(spec, VlPrediction):
            self._queue = [spec]
        elif isinstance(spec, dict):
            self._queue = [self._parse_item(spec)]
        elif isinstance(spec, str):
            if spec.startswith("["):
                parsed = json.loads(spec)
                if isinstance(parsed, list):
                    self._queue = [self._parse_item(x) for x in parsed]
            elif spec.startswith("{"):
                self._queue = [VlPrediction(raw_text=spec, elapsed_ms=1.5, attention=None)]
            elif spec == "malformed_then_valid":
                self._queue = [
                    VlPrediction(raw_text="NOT JSON AT ALL", elapsed_ms=1.5),
                    VlPrediction(raw_text='{"action":"click","point":[810,880]}', elapsed_ms=1.5),
                ]
            elif spec == "done":
                self._queue = [VlPrediction(raw_text='{"action":"done"}', elapsed_ms=1.0)]
            elif spec == "two_step_click_done":
                self._queue = [
                    VlPrediction(raw_text='{"action":"click","point":[847,885]}', elapsed_ms=1.5),
                    VlPrediction(raw_text='{"action":"done"}', elapsed_ms=1.0),
                ]
            else:
                self._queue = [VlPrediction(raw_text='{"action":"click","point":[847,885]}', elapsed_ms=1.5)]
        else:
            self._queue = [VlPrediction(raw_text='{"action":"click","point":[847,885]}', elapsed_ms=1.5)]

    @staticmethod
    def _parse_item(item: Any) -> VlPrediction:
        if isinstance(item, VlPrediction):
            return item
        if isinstance(item, dict) and ("raw" in item or "raw_text" in item):
            raw = str(item.get("raw_text") if "raw_text" in item else item.get("raw"))
            return VlPrediction(
                raw_text=raw,
                elapsed_ms=float(item.get("elapsed_ms", 1.5)),
                attention=_coerce_attention(item.get("attention")),
            )
        return VlPrediction(raw_text=str(item), elapsed_ms=1.5, attention=None)

    def ensure_loaded(self) -> WarmupReport:
        already = self.init_count > 0
        self.init_count += 1
        return WarmupReport(
            already_warm=already,
            load_ms=0.0,
            warmup_ms=0.0,
            attention_layers=FULL_ATTENTION_LAYERS,
        )

    def predict_with_attention(
        self,
        image: Image.Image,
        goal: str,
        step_history: list[str],
        resolution: tuple[int, int],
        *,
        capture_attention: bool = True,
    ) -> VlPrediction:
        idx = len(self.calls)
        self.calls.append(
            {
                "goal": goal,
                "resolution": list(resolution),
                "step_history": list(step_history),
                "image_size": [image.width, image.height],
                "capture_attention": capture_attention,
            }
        )
        if idx < len(self._queue):
            pred = self._queue[idx]
            if not capture_attention and pred.attention is not None:
                return VlPrediction(raw_text=pred.raw_text, elapsed_ms=pred.elapsed_ms, attention=None)
            return pred
        return VlPrediction(raw_text='{"action":"done"}', elapsed_ms=1.0, attention=None)


# ── Deep Module: VisualGroundingHarness (Strictly 3 Entry Points) ────────────


class VisualGroundingHarness:
    """Deep Module owning visual perception, GQA attention gating, bounded crop re-grounding,
    Block-0 anti-drift anchoring, coordinate mapping, and clock-immune local-ROI verification.

    External seam has strictly 3 entry points: `warm_up`, `propose_step`, `verify_step`.
    NEVER receives `live_executor` or `Quartz.CGEventPost`.
    """

    def __init__(
        self,
        predictor: VlPredictorPort,
        screen: ScreenCapturePort,
        policy: GroundingPolicy = GroundingPolicy(),
    ) -> None:
        self._predictor = predictor
        self._screen = screen
        self._policy = policy

    # ── Entry Point 1 ────────────────────────────────────────────────────────

    def warm_up(self) -> WarmupReport:
        """Idempotent model load & MPS pre-warmed shape compilation (called on ACP `initialize`)."""
        return self._predictor.ensure_loaded()

    # ── Entry Point 2 ────────────────────────────────────────────────────────

    def propose_step(self, req: StepRequest, state: GroundingState) -> GroundedProposal:
        """Strictly read-only perception + decode-only GQA attention gate + bounded <=1 crop retry."""
        if req.is_cancelled():
            return self._cancelled_proposal("任务已取消，未继续执行界面操作。")

        img, capture_meta = self._acquire_pre_frame(req, state)
        pre_luma = LumaGrid.from_pil(img)

        if req.is_cancelled():
            return self._cancelled_proposal("任务已取消，未执行界面操作。")

        # Capture immutable Block0Anchor once on Step 1.
        if state._anchor is None:
            state._anchor = Block0Anchor(
                goal=req.goal,
                correction_focus=extract_correction_focus(req.goal),
                initial_grid=pre_luma,
                initial_pi_peak=None,
                step_created=req.step_index,
            )

        effective_goal = self._build_anchored_goal(req.goal, state)
        start_with_hi = should_escalate_resolution(
            req.goal,
            parse_failed=False,
            zero_pixel_diff_retry=state._force_escalate_next,
        )
        state._force_escalate_next = False
        first_res = self._policy.escalation_res if start_with_hi else self._policy.default_res
        used_res = first_res
        escalated = start_with_hi

        pred = self._predictor.predict_with_attention(
            img,
            effective_goal,
            state._step_history,
            first_res,
            capture_attention=self._policy.attention_gate_enabled,
        )
        infer_ms = pred.elapsed_ms
        generate_ms = pred.generate_ms if pred.generate_ms is not None else pred.elapsed_ms
        raw_out = pred.raw_text
        parsed = parse_gui_action(raw_out)

        # Parse-failure single escalation retry (640x480 -> 1024x768)
        if (
            not parsed["format_valid"]
            and first_res != self._policy.escalation_res
            and not req.is_cancelled()
        ):
            _log(
                f"session={req.session_id} step={req.step_index} {first_res} parse failed ({raw_out!r}); "
                f"retrying once at {self._policy.escalation_res}"
            )
            used_res = self._policy.escalation_res
            escalated = True
            pred = self._predictor.predict_with_attention(
                img,
                effective_goal,
                state._step_history,
                self._policy.escalation_res,
                capture_attention=self._policy.attention_gate_enabled,
            )
            infer_ms = round(infer_ms + pred.elapsed_ms, 2)
            generate_ms = round(
                generate_ms + (pred.generate_ms if pred.generate_ms is not None else pred.elapsed_ms), 2
            )
            raw_out = pred.raw_text
            parsed = parse_gui_action(raw_out)

        if req.is_cancelled():
            return self._cancelled_proposal("任务已取消，未执行界面操作。")

        if not parsed["format_valid"]:
            return GroundedProposal(
                status="ungrounded",
                action=None,
                logical_px=None,
                preview_path=None,
                perm_title="",
                perm_description="",
                step_note_zh="",
                summary_zh="当前画面无法可靠定位目标控件，未执行操作，请换个说法再试。",
                resolution=used_res,
                escalated=escalated,
                infer_ms=infer_ms,
                generate_ms=generate_ms,
                attention=self._summarize_attention(pred.attention, None, False, False, None, None, None),
                capture_meta=capture_meta,
                raw_output=raw_out,
                _pre_frame=img,
                _pre_luma=pre_luma,
            )

        # Pin initial_pi_peak into Block0Anchor on first step if not yet recorded (still immutable after).
        if (
            state._anchor is not None
            and state._anchor.initial_pi_peak is None
            and pred.attention is not None
            and req.step_index == state._anchor.step_created
        ):
            state._anchor = Block0Anchor(
                goal=state._anchor.goal,
                correction_focus=state._anchor.correction_focus,
                initial_grid=state._anchor.initial_grid,
                initial_pi_peak=pred.attention.peak_norm,
                step_created=state._anchor.step_created,
            )

        act = parsed["action"]
        if act == "done":
            return GroundedProposal(
                status="done",
                action=parsed,
                logical_px=None,
                preview_path=None,
                perm_title="",
                perm_description="",
                step_note_zh="检查完成",
                summary_zh="界面检查完成，当前无需进一步操作。",
                resolution=used_res,
                escalated=escalated,
                infer_ms=infer_ms,
                generate_ms=generate_ms,
                attention=self._summarize_attention(pred.attention, None, False, False, None, None, None),
                capture_meta=capture_meta,
                raw_output=raw_out,
                _pre_frame=img,
                _pre_luma=pre_luma,
            )

        # ── Decode-only White-Box GQA Attention Gate + Bounded <=1 Crop Re-Grounding ──
        attn_summary = self._summarize_attention(
            pred.attention,
            tuple(parsed["point_norm"]) if parsed["point_norm"] is not None else None,
            False,
            False,
            None,
            None,
            None,
        )

        if (
            self._policy.attention_gate_enabled
            and act == "click"
            and parsed["point_norm"] is not None
            and pred.attention is not None
        ):
            trigger_reason = self._evaluate_attention_gate(pred.attention, tuple(parsed["point_norm"]))
            if trigger_reason is not None and self._policy.max_crop_retries >= 1 and not req.is_cancelled():
                crop_outcome = self._run_crop_regrounding(
                    img=img,
                    pre_luma=pre_luma,
                    effective_goal=effective_goal,
                    state=state,
                    req=req,
                    pred=pred,
                    parsed=parsed,
                    raw_out=raw_out,
                    trigger_reason=trigger_reason,
                    used_res=used_res,
                    escalated=escalated,
                    infer_ms=infer_ms,
                    generate_ms=generate_ms,
                    capture_meta=capture_meta,
                )
                if isinstance(crop_outcome, GroundedProposal):
                    return crop_outcome
                parsed, raw_out, attn_summary, infer_ms, generate_ms = crop_outcome

        # Coordinate projection: logical 1x Retina coords for Quartz, physical px for preview overlay.
        logical_w = int(capture_meta.get("logical_width") or img.width)
        logical_h = int(capture_meta.get("logical_height") or img.height)
        logical_px: Optional[tuple[int, int]] = None
        preview_px: Optional[tuple[int, int]] = None
        if act == "click" and parsed["point_norm"] is not None:
            logical_px = norm_to_logical_px(
                parsed["point_norm"][0], parsed["point_norm"][1], logical_w, logical_h
            )
            preview_px = norm_to_logical_px(
                parsed["point_norm"][0], parsed["point_norm"][1], img.width, img.height
            )

        preview_path: Optional[Path] = None
        if self._policy.preview_dir is not None:
            preview_path = save_annotated_preview(
                img, parsed, preview_px, self._policy.preview_dir, req.session_id, req.step_index
            )

        perm_title, perm_desc, step_note = self._describe_action_zh(parsed, logical_px, req.goal, preview_path)
        return GroundedProposal(
            status="proposed",
            action=parsed,
            logical_px=logical_px,
            preview_path=preview_path,
            perm_title=perm_title,
            perm_description=perm_desc,
            step_note_zh=step_note,
            summary_zh="",
            resolution=used_res,
            escalated=escalated,
            infer_ms=infer_ms,
            generate_ms=generate_ms,
            attention=attn_summary,
            capture_meta=capture_meta,
            raw_output=raw_out,
            _pre_frame=img,
            _pre_luma=pre_luma,
            _preview_px=preview_px,
        )

    def _run_crop_regrounding(
        self,
        *,
        img: Image.Image,
        pre_luma: LumaGrid,
        effective_goal: str,
        state: GroundingState,
        req: StepRequest,
        pred: VlPrediction,
        parsed: dict[str, Any],
        raw_out: str,
        trigger_reason: str,
        used_res: tuple[int, int],
        escalated: bool,
        infer_ms: float,
        generate_ms: float,
        capture_meta: dict[str, Any],
    ) -> GroundedProposal | tuple[dict[str, Any], str, AttentionGateSummary, float, float]:
        assert pred.attention is not None
        crop_win = self._choose_crop_window(
            trigger_reason, pred.attention, tuple(parsed["point_norm"]), state._anchor
        )
        # Strictly choose an already MPS-warmed resolution (zero Metal graph recompile stall).
        crop_res = self._prewarmed_crop_resolution()
        cropped_img = img.crop(crop_win.to_pixel_box(img.width, img.height))
        crop_pred = self._predictor.predict_with_attention(
            cropped_img,
            effective_goal,
            state._step_history,
            crop_res,
            capture_attention=True,
        )
        infer_ms = round(infer_ms + crop_pred.elapsed_ms, 2)
        generate_ms = round(
            generate_ms + (crop_pred.generate_ms if crop_pred.generate_ms is not None else crop_pred.elapsed_ms),
            2,
        )
        crop_parsed = parse_gui_action(crop_pred.raw_text)
        total_hook_ms = round(
            pred.attention.hook_overhead_ms
            + (crop_pred.attention.hook_overhead_ms if crop_pred.attention is not None else 0.0),
            3,
        )

        if req.is_cancelled():
            return self._cancelled_proposal("任务已取消，未执行界面操作。")

        if crop_parsed["format_valid"] and crop_parsed["action"] == "click" and crop_parsed["point_norm"] is not None:
            crop_rt = (
                crop_pred.attention.visual_ratio
                if crop_pred.attention is not None
                else pred.attention.visual_ratio
            )
            if crop_rt < self._policy.attn_ratio_abort:
                attn_summary = self._summarize_attention(
                    crop_pred.attention or pred.attention,
                    tuple(crop_parsed["point_norm"]),
                    True,
                    False,
                    crop_win,
                    crop_res,
                    f"{trigger_reason}:abort_low_rt",
                    override_hook_ms=total_hook_ms,
                )
                return GroundedProposal(
                    status="ungrounded",
                    action=None,
                    logical_px=None,
                    preview_path=None,
                    perm_title="",
                    perm_description="",
                    step_note_zh="",
                    summary_zh="视觉注意力定位置信度过低，已中止本次操作，未执行任何点击。",
                    resolution=used_res,
                    escalated=escalated,
                    infer_ms=infer_ms,
                    generate_ms=generate_ms,
                    attention=attn_summary,
                    capture_meta=capture_meta,
                    raw_output=crop_pred.raw_text,
                    _pre_frame=img,
                    _pre_luma=pre_luma,
                )

            pass1_mass = compute_target_patch_mass(
                pred.attention, tuple(parsed["point_norm"]), self._policy.patch_radius_norm
            )
            crop_mass = (
                compute_target_patch_mass(
                    crop_pred.attention,
                    tuple(crop_parsed["point_norm"]),
                    self._policy.patch_radius_norm,
                )
                if crop_pred.attention is not None
                else None
            )
            if (
                trigger_reason != "rt_collapse"
                and pass1_mass is not None
                and crop_mass is not None
                and crop_mass < pass1_mass
            ):
                attn_summary = self._summarize_attention(
                    pred.attention,
                    tuple(parsed["point_norm"]),
                    True,
                    False,
                    crop_win,
                    crop_res,
                    f"{trigger_reason}:crop_rejected_lower_mass",
                    override_hook_ms=total_hook_ms,
                )
                return parsed, raw_out, attn_summary, infer_ms, generate_ms

            # Exact affine remap from crop-local [0..1000] back to full-screen [0..1000].
            full_x, full_y = crop_win.to_full_screen(
                crop_parsed["point_norm"][0], crop_parsed["point_norm"][1]
            )
            remapped_action = dict(crop_parsed)
            remapped_action["point_norm"] = [full_x, full_y]
            remapped_attn = crop_pred.attention
            if remapped_attn is not None:
                pk_fx, pk_fy = crop_win.to_full_screen(*remapped_attn.peak_norm)
                # Clear crop-local `pi_grid`/`grid_hw` on the full-screen remapped telemetry so
                # `_summarize_attention` preserves the exact crop-local `crop_mass` rather than
                # integrating crop-local patches around full-screen `(full_x, full_y)`.
                remapped_attn = AttentionTelemetry(
                    visual_ratio=remapped_attn.visual_ratio,
                    peak_norm=(pk_fx, pk_fy),
                    bbox_norm=(
                        *crop_win.to_full_screen(remapped_attn.bbox_norm[0], remapped_attn.bbox_norm[1]),
                        *crop_win.to_full_screen(remapped_attn.bbox_norm[2], remapped_attn.bbox_norm[3]),
                    ),
                    hook_overhead_ms=total_hook_ms,
                    grid_hw=(0, 0),
                    pi_grid=(),
                    target_patch_mass=crop_mass,
                    layers_sampled=remapped_attn.layers_sampled,
                    coord_token_count=remapped_attn.coord_token_count,
                    total_decode_steps=remapped_attn.total_decode_steps,
                )
            attn_summary = self._summarize_attention(
                remapped_attn or pred.attention,
                (full_x, full_y),
                True,
                True,
                crop_win,
                crop_res,
                trigger_reason,
                override_hook_ms=total_hook_ms,
                override_target_patch_mass=crop_mass,
            )
            return remapped_action, crop_pred.raw_text, attn_summary, infer_ms, generate_ms

        # Crop pass could not produce a valid click: abort if Pass 1 had severe collapse,
        # otherwise fail-safe back to Pass 1's valid click.
        if pred.attention.visual_ratio < self._policy.attn_ratio_abort:
            attn_summary = self._summarize_attention(
                pred.attention,
                tuple(parsed["point_norm"]),
                True,
                False,
                crop_win,
                crop_res,
                f"{trigger_reason}:crop_invalid_abort",
                override_hook_ms=total_hook_ms,
            )
            return GroundedProposal(
                status="ungrounded",
                action=None,
                logical_px=None,
                preview_path=None,
                perm_title="",
                perm_description="",
                step_note_zh="",
                summary_zh="局部复核后仍无法确认视觉目标，未执行点击。",
                resolution=used_res,
                escalated=escalated,
                infer_ms=infer_ms,
                generate_ms=generate_ms,
                attention=attn_summary,
                capture_meta=capture_meta,
                raw_output=raw_out,
                _pre_frame=img,
                _pre_luma=pre_luma,
            )
        attn_summary = self._summarize_attention(
            pred.attention,
            tuple(parsed["point_norm"]),
            True,
            False,
            crop_win,
            crop_res,
            f"{trigger_reason}:crop_fallback_pass1",
            override_hook_ms=total_hook_ms,
        )
        return parsed, raw_out, attn_summary, infer_ms, generate_ms

    # ── Entry Point 3 ────────────────────────────────────────────────────────

    def verify_step(
        self,
        proposal: GroundedProposal,
        receipt: ExecutionReceipt,
        state: GroundingState,
    ) -> StepVerification:
        """Strictly read-only post-action clock-immune LumaGrid ROI/tile diff + Block0Anchor drift check.
        Caches post-action frame in `state._last_frame` to eliminate redundant screencapture on step k+1.
        """
        if receipt.is_cancelled():
            return StepVerification(
                effect="cancelled",
                roi_changed_ratio=0.0,
                global_changed_tiles=0,
                anchor_similarity=1.0,
                should_stop=True,
                spoken_note_zh="任务已取消，未继续执行界面操作。",
            )

        if proposal.step_note_zh:
            state._step_history.append(f"已{proposal.step_note_zh}")

        # Dry-run records the approved step without mutating OS state.
        # In live desktop dry-run (no replay sequence), stop after 1 recorded step instead of
        # re-capturing an unchanged desktop `max_steps` times.
        if receipt.dry_run or not receipt.executed_live:
            should_stop = (
                True
                if state._replay_seq is None
                else (state._replay_cursor >= len(state._replay_seq))
            )
            return StepVerification(
                effect="dry_run_simulated",
                roi_changed_ratio=0.0,
                global_changed_tiles=0,
                anchor_similarity=1.0,
                should_stop=should_stop,
                spoken_note_zh=f"已完成界面操作，已演练记录{proposal.step_note_zh}。",
            )

        # Acquire post-action frame (next replay frame if available, else live screencapture).
        post_img: Optional[Image.Image] = None
        post_meta: Optional[dict[str, Any]] = None
        if state._replay_seq is not None:
            if state._replay_cursor < len(state._replay_seq):
                entry = state._replay_seq[state._replay_cursor]
                state._replay_cursor += 1
                post_img, post_meta = self._screen.load_frame(entry)
            else:
                return StepVerification(
                    effect="unobserved_terminal",
                    roi_changed_ratio=0.0,
                    global_changed_tiles=0,
                    anchor_similarity=1.0,
                    should_stop=True,
                    spoken_note_zh=f"已完成界面操作，已执行{proposal.step_note_zh}。",
                )
        else:
            post_img, post_meta = self._screen.capture_live()

        # Cache post-action frame so step k+1 reuses it with 0 extra screencapture latency.
        state._last_frame = post_img
        state._last_capture_meta = post_meta

        pre_luma = proposal._pre_luma
        if pre_luma is None and proposal._pre_frame is not None:
            pre_luma = LumaGrid.from_pil(proposal._pre_frame)
        post_luma = LumaGrid.from_pil(post_img)

        point_norm: Optional[tuple[float, float]] = None
        if proposal.action is not None and proposal.action.get("point_norm") is not None:
            pt = proposal.action["point_norm"]
            point_norm = (float(pt[0]), float(pt[1]))

        if pre_luma is not None:
            roi_ratio, changed_tiles, _ = compute_luma_diff(
                pre_luma,
                post_luma,
                point_norm=point_norm,
                roi_radius_norm=self._policy.roi_radius_norm,
                global_tile_mad_min=self._policy.global_tile_mad_min,
            )
        else:
            roi_ratio, changed_tiles = 0.0, 0

        anchor_sim = 1.0
        if state._anchor is not None:
            _, _, anchor_sim = compute_luma_diff(
                state._anchor.initial_grid,
                post_luma,
                point_norm=None,
                global_tile_mad_min=self._policy.global_tile_mad_min,
            )

        # Classify post-action visual transition:
        if roi_ratio >= self._policy.roi_change_threshold:
            state._stagnant_streak = 0
            state._recovery_hint = None
            return StepVerification(
                effect="changed_local",
                roi_changed_ratio=roi_ratio,
                global_changed_tiles=changed_tiles,
                anchor_similarity=anchor_sim,
                should_stop=False,
                spoken_note_zh=f"已执行{proposal.step_note_zh}，目标区域已响应变化。",
            )

        if changed_tiles >= self._policy.global_min_changed_tiles:
            if (
                point_norm is not None
                and anchor_sim < self._policy.anchor_drift_similarity_min
            ):
                # Unexpected drastic whole-screen shift away from clicked ROI -> Block0Anchor drift cue
                state._stagnant_streak = 0
                state._force_escalate_next = True
                anchor_target = self._anchor_target(state)
                state._recovery_hint = f"画面已明显切换，请围绕初始目标「{anchor_target[:40]}」重新确认控件位置。"
                return StepVerification(
                    effect="drifted",
                    roi_changed_ratio=roi_ratio,
                    global_changed_tiles=changed_tiles,
                    anchor_similarity=anchor_sim,
                    should_stop=False,
                    spoken_note_zh=f"已执行{proposal.step_note_zh}，画面发生大幅切换，下一步将按初始目标复核。",
                )
            state._stagnant_streak = 0
            state._recovery_hint = None
            return StepVerification(
                effect="changed_global",
                roi_changed_ratio=roi_ratio,
                global_changed_tiles=changed_tiles,
                anchor_similarity=anchor_sim,
                should_stop=False,
                spoken_note_zh=f"已执行{proposal.step_note_zh}，页面已更新。",
            )

        # Stagnant (ignores 1-tile menu-bar clock / blinking cursor jitter!)
        state._stagnant_streak += 1
        state._force_escalate_next = True
        anchor_target = self._anchor_target(state)
        state._recovery_hint = (
            f"上一步点击未引起目标区域变化，请提高精度重新定位初始目标「{anchor_target[:40]}」。"
        )
        hit_limit = state._stagnant_streak >= self._policy.max_stagnant_steps
        note = (
            f"已执行{proposal.step_note_zh}，但界面连续未响应，已安全停止避免重复点击。"
            if hit_limit
            else f"已执行{proposal.step_note_zh}，目标区域暂未变化，下一步将提高分辨率复核。"
        )
        return StepVerification(
            effect="stagnant",
            roi_changed_ratio=roi_ratio,
            global_changed_tiles=changed_tiles,
            anchor_similarity=anchor_sim,
            should_stop=hit_limit,
            spoken_note_zh=note,
        )

    # ── Private Helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _anchor_target(state: GroundingState) -> str:
        if state._anchor is None:
            return ""
        return state._anchor.correction_focus or state._anchor.goal

    def _acquire_pre_frame(
        self, req: StepRequest, state: GroundingState
    ) -> tuple[Image.Image, dict[str, Any]]:
        # Reuse post-action frame cached by verify_step unless caller supplied an explicit override.
        if state._last_frame is not None and not req.screenshot_override:
            img = state._last_frame
            meta = dict(state._last_capture_meta or {})
            state._last_frame = None
            state._last_capture_meta = None
            return img, meta

        if req.screenshot_override:
            state._last_frame = None
            state._last_capture_meta = None
            return self._screen.load_frame(
                {"image_path": req.screenshot_override, "meta": {"source": "prompt_override"}}
            )

        replay_mode = self._screen.is_replay_mode()
        if replay_mode:
            if state._replay_seq is None:
                seq = self._screen.resolve_replay_sequence(req.goal, req.screenshot_override)
                if not seq:
                    raise ReplaySourceEmptyError(
                        "replay mode configured but resolved to an empty screenshot sequence"
                    )
                state._replay_seq = seq
                state._replay_cursor = 0
            if state._replay_cursor >= len(state._replay_seq):
                raise ReplaySourceEmptyError("replay screenshot sequence exhausted")
            entry = state._replay_seq[state._replay_cursor]
            state._replay_cursor += 1
            return self._screen.load_frame(entry)

        return self._screen.capture_live()

    def _build_anchored_goal(self, goal: str, state: GroundingState) -> str:
        if not state._recovery_hint:
            return goal
        return f"{goal}{RECOVERY_HINT_PREFIX}{state._recovery_hint}）"

    def _prewarmed_crop_resolution(self) -> tuple[int, int]:
        warmed = {self._policy.default_res, self._policy.escalation_res}
        if self._policy.crop_res in warmed:
            return self._policy.crop_res
        return self._policy.default_res

    def _evaluate_attention_gate(
        self, telemetry: AttentionTelemetry, point_norm: tuple[float, float]
    ) -> Optional[str]:
        if telemetry.visual_ratio < self._policy.attn_ratio_min:
            return "rt_collapse"
        div = math.hypot(point_norm[0] - telemetry.peak_norm[0], point_norm[1] - telemetry.peak_norm[1])
        patch_mass = compute_target_patch_mass(telemetry, point_norm, self._policy.patch_radius_norm)
        if patch_mass is not None:
            if patch_mass < self._policy.min_target_patch_mass and div > self._policy.attn_divergence_max:
                return "spatial_mismatch"
            if patch_mass < self._policy.min_target_patch_mass * 0.5:
                return "low_target_patch_mass"
            return None
        if div > self._policy.attn_divergence_max:
            return "peak_divergence"
        return None

    def _choose_crop_window(
        self,
        trigger_reason: str,
        telemetry: AttentionTelemetry,
        point_norm: tuple[float, float],
        anchor: Optional[Block0Anchor],
    ) -> CropWindow:
        if trigger_reason in ("spatial_mismatch", "peak_divergence", "low_target_patch_mass"):
            cx, cy = telemetry.peak_norm
        elif anchor is not None and anchor.initial_pi_peak is not None:
            cx, cy = anchor.initial_pi_peak
        else:
            cx, cy = point_norm
        return CropWindow.centered(cx, cy, span=self._policy.crop_span_norm)

    def _summarize_attention(
        self,
        telemetry: Optional[AttentionTelemetry],
        point_norm: Optional[tuple[float, float]],
        gate_triggered: bool,
        crop_regrounded: bool,
        crop_win: Optional[CropWindow],
        crop_res: Optional[tuple[int, int]],
        trigger_reason: Optional[str],
        override_hook_ms: Optional[float] = None,
        override_target_patch_mass: Optional[float] = None,
    ) -> AttentionGateSummary:
        if telemetry is None:
            return AttentionGateSummary(
                visual_ratio=None,
                peak_norm=None,
                bbox_norm=None,
                divergence_norm=None,
                target_patch_mass=override_target_patch_mass,
                gate_triggered=gate_triggered,
                crop_regrounded=crop_regrounded,
                crop_window=(crop_win.x0, crop_win.y0, crop_win.x1, crop_win.y1) if crop_win else None,
                crop_resolution=crop_res,
                trigger_reason=trigger_reason,
                hook_overhead_ms=override_hook_ms if override_hook_ms is not None else 0.0,
            )
        div: Optional[float] = None
        patch_mass: Optional[float] = override_target_patch_mass
        if point_norm is not None:
            div = round(
                math.hypot(point_norm[0] - telemetry.peak_norm[0], point_norm[1] - telemetry.peak_norm[1]),
                2,
            )
            if patch_mass is None:
                patch_mass = compute_target_patch_mass(telemetry, point_norm, self._policy.patch_radius_norm)
        return AttentionGateSummary(
            visual_ratio=telemetry.visual_ratio,
            peak_norm=telemetry.peak_norm,
            bbox_norm=telemetry.bbox_norm,
            divergence_norm=div,
            target_patch_mass=patch_mass,
            gate_triggered=gate_triggered,
            crop_regrounded=crop_regrounded,
            crop_window=(crop_win.x0, crop_win.y0, crop_win.x1, crop_win.y1) if crop_win else None,
            crop_resolution=crop_res,
            trigger_reason=trigger_reason,
            hook_overhead_ms=(
                override_hook_ms if override_hook_ms is not None else telemetry.hook_overhead_ms
            ),
        )

    @staticmethod
    def _cancelled_proposal(summary_zh: str) -> GroundedProposal:
        return GroundedProposal(
            status="cancelled",
            action=None,
            logical_px=None,
            preview_path=None,
            perm_title="",
            perm_description="",
            step_note_zh="",
            summary_zh=summary_zh,
            resolution=DEFAULT_RES,
            escalated=False,
            infer_ms=0.0,
            attention=AttentionGateSummary.empty(),
            capture_meta={},
        )

    @staticmethod
    def _describe_action_zh(
        action: dict[str, Any],
        px_xy: Optional[tuple[int, int]],
        goal: str,
        preview_path: Optional[Path],
    ) -> tuple[str, str, str]:
        act = action["action"]
        short_goal = goal[:40] + ("…" if len(goal) > 40 else "")
        prev_suffix = f"；预览：{preview_path}" if preview_path is not None else ""
        if act == "click" and px_xy is not None:
            nx, ny = action["point_norm"]
            px, py = px_xy
            title = "gui_click"
            desc = (
                f"点击坐标 ({px}, {py}) [归一化 {int(round(nx))},{int(round(ny))}] · "
                f"指令：{short_goal}{prev_suffix}"
            )
            step_note = f"点击坐标({px},{py})"
            return title, desc, step_note
        if act == "type":
            txt = action["text"]
            return "gui_type", f"输入文本「{txt}」{prev_suffix}", f"输入「{txt}」"
        if act == "scroll":
            d = action["direction"]
            zh_dir = {"up": "向上", "down": "向下", "left": "向左", "right": "向右"}.get(d, d)
            return "gui_scroll", f"{zh_dir}滚动页面{prev_suffix}", f"{zh_dir}滚动"
        if act == "hotkey":
            combo = "+".join(action["keys"])
            return "gui_hotkey", f"按下快捷键 {combo}{prev_suffix}", f"快捷键 {combo}"
        return f"gui_{act}", f"执行操作 {act}", act
