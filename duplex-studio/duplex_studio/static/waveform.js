/** Dual-track HTML5 Canvas waveform & annotation timeline renderer (ADR-0018). */

const CHUNK_MS = 160;
const RULER_H = 24;
const EVENT_H = 30;
const LANE_Y_USER = RULER_H + EVENT_H; // 54
const LANE_H = 120;
const LANE_Y_ASST = LANE_Y_USER + LANE_H; // 174
const TOTAL_H = LANE_Y_ASST + LANE_H + 2; // 296
const HANDLE_PX = 7;

function cssVar(name) {
  const styles = getComputedStyle(document.documentElement);
  const isDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const themed = styles.getPropertyValue(`${name}-${isDark ? "dark" : "light"}`).trim();
  if (themed) return themed;
  const raw = styles.getPropertyValue(name).trim();
  return raw && !raw.startsWith("light-dark(") ? raw : "#888888";
}

export class WaveformController {
  constructor(canvas, viewport, callbacks) {
    this.canvas = canvas;
    this.viewport = viewport;
    this.cb = callbacks;
    this.ctx = canvas.getContext("2d");

    this.clip = null;
    this.recording = null;
    this.peaks = { user_peaks: [], assistant_peaks: [], effective_duration_ms: 1000 };
    this.qc = null;
    this.selection = null; // { type: 'span'|'event', id }
    this.playheadMs = 0;
    this.zoom = 1.0; // multiplier over viewport width

    this.drag = null;

    this._bindEvents();
    this._mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
    this._onThemeChange = () => this.draw();
    this._mediaQuery.addEventListener("change", this._onThemeChange);
    this._resizeRaf = 0;
    this._resizeObserver = new ResizeObserver(() => {
      if (this._resizeRaf) return;
      this._resizeRaf = requestAnimationFrame(() => {
        this._resizeRaf = 0;
        this.draw();
      });
    });
    this._resizeObserver.observe(this.viewport);
  }

  setData({ clip, recording, peaks, qc, selection }) {
    this.clip = clip;
    this.recording = recording;
    if (peaks) this.peaks = peaks;
    this.qc = qc || null;
    if (selection !== undefined) this.selection = selection;
    this.draw();
  }

  setSelection(selection) {
    this.selection = selection;
    this.draw();
  }

  setPlayheadMs(ms) {
    this.playheadMs = Math.max(0, ms);
    this.draw();
  }

  setZoom(nextZoom) {
    const oldWidth = this._logicalWidth();
    const centerRatio =
      oldWidth > 0 ? (this.viewport.scrollLeft + this.viewport.clientWidth / 2) / oldWidth : 0;
    this.zoom = Math.max(1.0, Math.min(16.0, nextZoom));
    this.draw();
    const newWidth = this._logicalWidth();
    this.viewport.scrollLeft = Math.max(0, centerRatio * newWidth - this.viewport.clientWidth / 2);
  }

  _durationMs() {
    return Math.max(160, this.clip?.effective_duration_ms || this.peaks?.effective_duration_ms || 1000);
  }

  _logicalWidth() {
    const base = Math.max(640, this.viewport.clientWidth || 800);
    return Math.round(base * this.zoom);
  }

  msToX(ms) {
    return (ms / this._durationMs()) * this._logicalWidth();
  }

  xToMs(x) {
    const w = this._logicalWidth();
    const raw = (Math.max(0, Math.min(w, x)) / w) * this._durationMs();
    return Math.round(raw / 10) * 10;
  }

  _eventPoint(e) {
    const rect = this.canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  _hitTest(x, y) {
    if (!this.clip) return null;
    // 1. Check event pins & MindSpans in top lane
    if (y >= RULER_H && y <= LANE_Y_USER) {
      for (const ev of this.clip.events || []) {
        const ex = this.msToX(ev.time_ms);
        const endX = ev.end_ms != null ? this.msToX(ev.end_ms) : ex + 10;
        if (x >= ex - 8 && x <= Math.max(ex + 46, endX + 8)) {
          return { kind: "event", event: ev };
        }
      }
      for (const ms of this.clip.mind_spans || []) {
        const mx0 = this.msToX(ms.start_ms);
        const mx1 = Math.max(mx0 + 28, this.msToX(ms.end_ms));
        if (x >= mx0 && x <= mx1) {
          return { kind: "mind", mind: ms };
        }
      }
      return { kind: "ruler" };
    }
    if (y < RULER_H) return { kind: "ruler" };

    // 2. Check spans on user/assistant lane (on narrow spans, choose whichever edge is closer)
    const track = y < LANE_Y_ASST ? "user" : "assistant";
    const spans = (this.clip.track_spans || []).filter((s) => s.track === track);
    for (const sp of spans) {
      const sx = this.msToX(sp.start_ms);
      const ex = this.msToX(sp.end_ms);
      const dStart = Math.abs(x - sx);
      const dEnd = Math.abs(x - ex);
      if (dStart <= HANDLE_PX && dEnd <= HANDLE_PX) {
        return { kind: "span-edge", edge: dStart <= dEnd ? "start" : "end", span: sp, track };
      }
      if (dStart <= HANDLE_PX && x <= ex) {
        return { kind: "span-edge", edge: "start", span: sp, track };
      }
      if (dEnd <= HANDLE_PX && x >= sx) {
        return { kind: "span-edge", edge: "end", span: sp, track };
      }
      if (x > sx && x < ex) {
        return { kind: "span-body", span: sp, track };
      }
    }
    return { kind: "lane-empty", track };
  }

  _bindEvents() {
    this.canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || !this.clip) return;
      const { x, y } = this._eventPoint(e);
      const hit = this._hitTest(x, y);
      if (!hit) return;

      if (hit.kind === "event") {
        this.cb.onSelect({ type: "event", id: hit.event.id });
        this.cb.onSeek(hit.event.time_ms);
        return;
      }
      if (hit.kind === "mind") {
        this.cb.onSelect({ type: "mind", id: hit.mind.id });
        this.cb.onSeek(hit.mind.start_ms);
        return;
      }

      if (hit.kind === "ruler") {
        this.cb.onSeek(this.xToMs(x));
        this.drag = { mode: "scrub" };
        this.canvas.setPointerCapture(e.pointerId);
        return;
      }

      if (hit.kind === "span-edge") {
        this.cb.onSelect({ type: "span", id: hit.span.id });
        this.cb.onBeforeSpanDrag?.();
        this.drag = {
          mode: "resize",
          edge: hit.edge,
          spanId: hit.span.id,
          origStart: hit.span.start_ms,
          origEnd: hit.span.end_ms,
        };
        this.canvas.setPointerCapture(e.pointerId);
        return;
      }

      if (hit.kind === "span-body") {
        this.cb.onSelect({ type: "span", id: hit.span.id });
        this.drag = {
          mode: "span-click-or-seek",
          startX: x,
          ms: this.xToMs(x),
        };
        return;
      }

      if (hit.kind === "lane-empty") {
        const ms = this.xToMs(x);
        this.drag = {
          mode: "create",
          track: hit.track,
          anchorMs: ms,
          currentMs: ms,
          startX: x,
        };
        this.canvas.setPointerCapture(e.pointerId);
      }
    });

    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.clip) return;
      const { x, y } = this._eventPoint(e);

      if (!this.drag) {
        const hit = this._hitTest(x, y);
        if (hit && hit.kind === "span-edge") {
          this.canvas.style.cursor = "ew-resize";
        } else if (hit && (hit.kind === "span-body" || hit.kind === "event" || hit.kind === "mind")) {
          this.canvas.style.cursor = "pointer";
        } else {
          this.canvas.style.cursor = "crosshair";
        }
        return;
      }

      const ms = this.xToMs(x);
      if (this.drag.mode === "scrub") {
        this.cb.onSeek(ms);
        return;
      }
      if (this.drag.mode === "resize") {
        const sp = (this.clip.track_spans || []).find((s) => s.id === this.drag.spanId);
        if (!sp) return;
        const minLen = 80;
        if (this.drag.edge === "start") {
          sp.start_ms = Math.max(0, Math.min(sp.end_ms - minLen, ms));
        } else {
          sp.end_ms = Math.min(this._durationMs(), Math.max(sp.start_ms + minLen, ms));
        }
        this.draw();
        return;
      }
      if (this.drag.mode === "create") {
        this.drag.currentMs = ms;
        this.draw();
      }
    });

    this.canvas.addEventListener("pointerup", (e) => {
      if (!this.drag || !this.clip) return;
      const d = this.drag;
      this.drag = null;
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }

      if (d.mode === "resize") {
        this.cb.onSpansChanged();
        return;
      }
      if (d.mode === "span-click-or-seek") {
        this.cb.onSeek(d.ms);
        return;
      }
      if (d.mode === "create") {
        const s = Math.min(d.anchorMs, d.currentMs);
        const en = Math.max(d.anchorMs, d.currentMs);
        if (en - s >= 80) {
          const kind = d.track === "user" ? "user_speech" : "speech";
          this.cb.onCreateSpan(d.track, kind, s, en);
        } else {
          this.cb.onSeek(d.anchorMs);
        }
        this.draw();
      }
    });

    this.canvas.addEventListener("dblclick", (e) => {
      if (!this.clip) return;
      const { x } = this._eventPoint(e);
      this.cb.onSeek(this.xToMs(x), true);
    });

    this.viewport.addEventListener(
      "wheel",
      (e) => {
        if (e.ctrlKey || e.metaKey) {
          e.preventDefault();
          const factor = e.deltaY < 0 ? 1.25 : 0.8;
          this.setZoom(this.zoom * factor);
        }
      },
      { passive: false }
    );
  }

  draw() {
    const w = this._logicalWidth();
    const h = TOTAL_H;
    const dpr = window.devicePixelRatio || 1;
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.canvas.style.width = `${w}px`;
      this.canvas.style.height = `${h}px`;
    }

    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);

    const cBg = cssVar("--bg");
    const cSurf1 = cssVar("--surface-1");
    const cSurf2 = cssVar("--surface-2");
    const cLine = cssVar("--line");
    const cInk = cssVar("--ink");
    const cMuted = cssVar("--ink-muted");
    const cUser = cssVar("--user");
    const cSide = cssVar("--side");
    const cAsst = cssVar("--asst");
    const cBc = cssVar("--bc");
    const cBarge = cssVar("--barge");
    const cAction = cssVar("--action");
    const cAmber = cssVar("--amber");
    const cDanger = cssVar("--danger");

    // Background lanes
    ctx.fillStyle = cSurf1;
    ctx.fillRect(0, 0, w, RULER_H);
    ctx.fillStyle = cSurf2;
    ctx.fillRect(0, RULER_H, w, EVENT_H);
    ctx.fillStyle = cBg;
    ctx.fillRect(0, LANE_Y_USER, w, LANE_H);
    ctx.fillStyle = cSurf1;
    ctx.fillRect(0, LANE_Y_ASST, w, LANE_H);

    // Leading noise prepended region shading
    const leadPrependMs = this.clip?.leading_noise_prepend_ms || 0;
    if (leadPrependMs > 0) {
      const px = this.msToX(leadPrependMs);
      ctx.fillStyle = "rgba(148, 163, 184, 0.14)";
      ctx.fillRect(0, LANE_Y_USER, px, LANE_H * 2);
      ctx.strokeStyle = cMuted;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(px, RULER_H);
      ctx.lineTo(px, h);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 160 ms grid hairlines + seconds ruler
    const durMs = this._durationMs();
    const pxPerChunk = this.msToX(CHUNK_MS);
    if (pxPerChunk >= 10) {
      ctx.strokeStyle = cLine;
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 1;
      for (let t = 0; t <= durMs; t += CHUNK_MS) {
        const x = Math.round(this.msToX(t)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, RULER_H);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // Time ruler labels
    const secStep = durMs / this.zoom > 30000 ? 5 : durMs / this.zoom > 12000 ? 2 : 1;
    ctx.fillStyle = cMuted;
    ctx.strokeStyle = cLine;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let s = 0; s * 1000 <= durMs; s += secStep) {
      const x = Math.round(this.msToX(s * 1000)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, 14);
      ctx.lineTo(x, RULER_H);
      ctx.stroke();
      ctx.fillText(`${s}s`, x + 3, 15);
    }

    // Horizontal dividers
    ctx.strokeStyle = cLine;
    ctx.lineWidth = 1;
    for (const ly of [RULER_H, LANE_Y_USER, LANE_Y_ASST, LANE_Y_ASST + LANE_H]) {
      ctx.beginPath();
      ctx.moveTo(0, ly + 0.5);
      ctx.lineTo(w, ly + 0.5);
      ctx.stroke();
    }

    // Lane labels (pinned top-left inside lanes)
    ctx.font = "600 11px -apple-system, BlinkMacSystemFont, PingFang SC, sans-serif";
    ctx.fillStyle = cMuted;
    ctx.fillText("事件轨 (打断 / 工具 / 异步回注 / 文本)", 8, RULER_H + 18);
    ctx.fillStyle = cUser;
    const isMono = this.recording?.channel_layout === "mono";
    ctx.fillText(isMono ? "用户轨 (单声道共享源)" : "用户轨 (User 16kHz)", 8, LANE_Y_USER + 16);
    ctx.fillStyle = cAsst;
    ctx.fillText(isMono ? "助手轨 (单声道 · 重叠须替换WAV)" : "助手轨 (Assistant 24kHz)", 8, LANE_Y_ASST + 16);

    // Draw waveforms
    this._drawPeaks(ctx, this.peaks?.user_peaks || [], LANE_Y_USER + 22, LANE_H - 28, cUser, 0.42);
    this._drawPeaks(ctx, this.peaks?.assistant_peaks || [], LANE_Y_ASST + 22, LANE_H - 28, cAsst, 0.42);

    // Highlight QC warnings (internal pauses > 480ms) and mono-overlap blockers
    if (this.qc) {
      for (const warn of this.qc.warnings || []) {
        if (warn.code === "assistant_internal_pause") {
          const x0 = this.msToX(warn.pause_start_ms);
          const x1 = this.msToX(warn.pause_end_ms);
          ctx.fillStyle = "rgba(245, 158, 11, 0.25)";
          ctx.fillRect(x0, LANE_Y_ASST + 20, Math.max(4, x1 - x0), LANE_H - 24);
        }
      }
      for (const bl of this.qc.blockers || []) {
        if (bl.code === "mono_overlap_without_override" && bl.start_ms != null) {
          const x0 = this.msToX(bl.start_ms);
          const x1 = this.msToX(bl.end_ms);
          ctx.fillStyle = "rgba(225, 29, 72, 0.24)";
          ctx.fillRect(x0, LANE_Y_USER, Math.max(4, x1 - x0), LANE_H * 2);
          ctx.strokeStyle = cDanger;
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x0, LANE_Y_USER + 1, Math.max(4, x1 - x0), LANE_H * 2 - 2);
        }
      }
    }

    // Draw TrackSpans
    for (const sp of this.clip?.track_spans || []) {
      const yTop = (sp.track === "user" ? LANE_Y_USER : LANE_Y_ASST) + 22;
      const boxH = LANE_H - 28;
      const x0 = this.msToX(sp.start_ms);
      const x1 = this.msToX(sp.end_ms);
      const bw = Math.max(6, x1 - x0);
      const isSelected = this.selection?.type === "span" && this.selection.id === sp.id;
      const color =
        sp.track === "user"
          ? sp.kind === "side_talk"
            ? cSide
            : sp.kind === "backchannel"
              ? cAction
              : cUser
          : sp.kind === "backchannel"
            ? cBc
            : sp.kind === "proactive"
              ? cAmber
              : cAsst;

      ctx.save();
      ctx.fillStyle = color;
      ctx.globalAlpha = isSelected ? 0.28 : 0.17;
      ctx.fillRect(x0, yTop, bw, boxH);
      ctx.globalAlpha = 1;

      ctx.strokeStyle = isSelected ? cInk : color;
      ctx.lineWidth = isSelected ? 2 : 1.25;
      if (sp.track === "user" && sp.kind === "backchannel") ctx.setLineDash([4, 3]);
      ctx.strokeRect(x0 + 0.5, yTop + 0.5, bw - 1, boxH - 1);
      ctx.setLineDash([]);

      // Edge resize grips
      ctx.fillStyle = color;
      ctx.fillRect(x0, yTop, 3, boxH);
      ctx.fillRect(x0 + bw - 3, yTop, 3, boxH);

      // Span label + text clipped inside box
      ctx.beginPath();
      ctx.rect(x0 + 4, yTop + 2, Math.max(0, bw - 8), boxH - 4);
      ctx.clip();
      ctx.fillStyle = cInk;
      ctx.font = "600 11.5px -apple-system, BlinkMacSystemFont, PingFang SC, sans-serif";
      const kindTag =
        sp.kind === "side_talk"
          ? "旁白"
          : sp.kind === "backchannel"
            ? sp.track === "user"
              ? "用户附和"
              : "附和"
            : sp.kind === "proactive"
              ? "主动"
              : sp.track === "user"
                ? "用户"
                : "助手";
      const ovTag = sp.audio_override ? " [替换音]" : "";
      ctx.fillText(`${kindTag}${ovTag}`, x0 + 6, yTop + 15);
      if (sp.text) {
        ctx.font = "12px -apple-system, BlinkMacSystemFont, PingFang SC, sans-serif";
        ctx.fillText(sp.text, x0 + 6, yTop + 34);
      }

      // Draw manual TextAnchor diamonds on assistant span
      if (sp.track === "assistant" && sp.anchors && sp.anchors.length) {
        for (const a of sp.anchors) {
          const ax = this.msToX(sp.start_ms + a.offset_ms);
          ctx.fillStyle = cAmber;
          ctx.beginPath();
          ctx.moveTo(ax, yTop + boxH - 12);
          ctx.lineTo(ax + 5, yTop + boxH - 6);
          ctx.lineTo(ax, yTop + boxH);
          ctx.lineTo(ax - 5, yTop + boxH - 6);
          ctx.closePath();
          ctx.fill();
        }
      }
      ctx.restore();
    }

    // Draw MindSpans (Higgs Duplex multi-chunk streaming thinking / replan / tool_call / delegate)
    for (const ms of this.clip?.mind_spans || []) {
      const mx0 = this.msToX(ms.start_ms);
      const mx1 = Math.max(mx0 + 24, this.msToX(ms.end_ms));
      const isSel = this.selection?.type === "mind" && this.selection.id === ms.id;
      ctx.save();
      ctx.fillStyle = cBg;
      ctx.fillRect(mx0, RULER_H + 3, mx1 - mx0, 22);
      ctx.fillStyle = cAction;
      ctx.globalAlpha = isSel ? 0.36 : 0.22;
      ctx.fillRect(mx0, RULER_H + 3, mx1 - mx0, 22);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = isSel ? cInk : cAction;
      ctx.lineWidth = isSel ? 1.5 : 1;
      ctx.strokeRect(mx0 + 0.5, RULER_H + 3.5, mx1 - mx0 - 1, 21);
      ctx.beginPath();
      ctx.rect(mx0 + 3, RULER_H + 3, Math.max(0, mx1 - mx0 - 6), 22);
      ctx.clip();
      ctx.fillStyle = cInk;
      ctx.font = "600 10px -apple-system, BlinkMacSystemFont, PingFang SC, sans-serif";
      const mLbl =
        ms.kind === "thinking" ? "思考" : ms.kind === "replan" ? "重规划" : ms.kind === "delegate" ? "委派" : "工具";
      ctx.fillText(`${mLbl}${ms.content ? `·${ms.content}` : ""}`, mx0 + 4, RULER_H + 17);
      ctx.restore();
    }

    // Draw DuplexEvents in Event Lane + vertical guide
    for (const ev of this.clip?.events || []) {
      const ex = this.msToX(ev.time_ms);
      const isSel = this.selection?.type === "event" && this.selection.id === ev.id;
      const color =
        ev.kind === "barge_in"
          ? cBarge
          : ev.kind === "background_action" || ev.kind === "external_payload"
            ? cAction
            : cAmber;

      if (ev.kind === "barge_in" && ev.end_ms != null && ev.end_ms > ev.time_ms) {
        const endX = this.msToX(ev.end_ms);
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.2;
        ctx.fillRect(ex, RULER_H + 3, Math.max(4, endX - ex), EVENT_H - 6);
        ctx.globalAlpha = 0.1;
        ctx.fillRect(ex, LANE_Y_USER, Math.max(4, endX - ex), LANE_H * 2);
        ctx.globalAlpha = 1;
      }

      // Vertical marker hairline
      ctx.strokeStyle = color;
      ctx.lineWidth = isSel ? 2 : 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(ex + 0.5, RULER_H);
      ctx.lineTo(ex + 0.5, h);
      ctx.stroke();
      ctx.setLineDash([]);

      // Event pill
      const label =
        ev.kind === "barge_in"
          ? "打断"
          : ev.kind === "background_action"
            ? "工具"
            : ev.kind === "external_payload"
              ? ev.payload?.status === "partial"
                ? "Partial"
                : "Final"
              : ev.kind === "user_text"
                ? "用户文"
                : "环境";
      ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, PingFang SC, sans-serif";
      const tw = ctx.measureText(label).width + 10;
      ctx.fillStyle = color;
      ctx.fillRect(ex, RULER_H + 5, tw, 19);
      if (isSel) {
        ctx.strokeStyle = cInk;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(ex - 0.5, RULER_H + 4.5, tw + 1, 20);
      }
      const isDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
      ctx.fillStyle = isDark ? "#0b1120" : "#ffffff";
      ctx.fillText(label, ex + 5, RULER_H + 18);
    }

    // Active drag-to-create ghost box
    if (this.drag && this.drag.mode === "create") {
      const x0 = this.msToX(Math.min(this.drag.anchorMs, this.drag.currentMs));
      const x1 = this.msToX(Math.max(this.drag.anchorMs, this.drag.currentMs));
      const yTop = (this.drag.track === "user" ? LANE_Y_USER : LANE_Y_ASST) + 22;
      ctx.fillStyle = this.drag.track === "user" ? cUser : cAsst;
      ctx.globalAlpha = 0.25;
      ctx.fillRect(x0, yTop, Math.max(2, x1 - x0), LANE_H - 28);
      ctx.globalAlpha = 1;
    }

    // Playhead cursor
    const px = Math.round(this.msToX(this.playheadMs)) + 0.5;
    ctx.strokeStyle = cInk;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
    ctx.fillStyle = cInk;
    ctx.beginPath();
    ctx.moveTo(px - 5, 0);
    ctx.lineTo(px + 5, 0);
    ctx.lineTo(px, 8);
    ctx.closePath();
    ctx.fill();

    ctx.restore();
  }

  _drawPeaks(ctx, peaks, yTop, height, color, alpha) {
    if (!peaks || peaks.length === 0) return;
    const w = this._logicalWidth();
    const mid = yTop + height / 2;
    const half = height * 0.45;
    ctx.save();
    ctx.fillStyle = color;
    ctx.globalAlpha = alpha;
    const step = w / peaks.length;
    for (let i = 0; i < peaks.length; i++) {
      const amp = Math.max(0.015, peaks[i]) * half;
      const x = i * step;
      ctx.fillRect(x, mid - amp, Math.max(1, step - 0.4), amp * 2);
    }
    ctx.restore();
  }
}

/** Simple Canvas slicer for extracting clips out of long `SourceRecording`s. */
export class RecordingSlicerCanvas {
  constructor(canvas, onChange) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onChange = onChange;
    this.peaks = null;
    this.existingClips = [];
    this.startMs = 0;
    this.endMs = 15000;
    this.dragging = null;

    canvas.addEventListener("pointerdown", (e) => {
      if (!this.peaks) return;
      const ms = this._xToMs(e);
      this.dragging = { anchorMs: ms };
      this.startMs = ms;
      this.endMs = Math.min(this.peaks.duration_ms, ms + 160);
      canvas.setPointerCapture(e.pointerId);
      this.draw();
    });

    canvas.addEventListener("pointermove", (e) => {
      if (!this.dragging || !this.peaks) return;
      const ms = this._xToMs(e);
      this.startMs = Math.min(this.dragging.anchorMs, ms);
      this.endMs = Math.max(this.dragging.anchorMs, ms);
      this.draw();
      this.onChange(this.startMs, this.endMs);
    });

    canvas.addEventListener("pointerup", (e) => {
      if (!this.dragging) return;
      this.dragging = null;
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
      if (this.endMs - this.startMs < 320 && this.peaks) {
        this.endMs = Math.min(this.peaks.duration_ms, this.startMs + 15000);
      }
      this.draw();
      this.onChange(this.startMs, this.endMs);
    });
  }

  setState({ peaks, existingClips, startMs, endMs }) {
    if (peaks !== undefined) this.peaks = peaks;
    if (existingClips !== undefined) this.existingClips = existingClips;
    if (startMs !== undefined) this.startMs = startMs;
    if (endMs !== undefined) this.endMs = endMs;
    this.draw();
  }

  _xToMs(e) {
    const r = this.canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
    const raw = frac * (this.peaks?.duration_ms || 1000);
    return Math.round(raw / 160) * 160;
  }

  draw() {
    const w = Math.max(300, this.canvas.clientWidth || 720);
    const h = 148;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = cssVar("--bg");
    ctx.fillRect(0, 0, w, h);

    if (!this.peaks) {
      ctx.restore();
      return;
    }

    const dur = Math.max(1, this.peaks.duration_ms);
    const drawWave = (arr, yMid, half, color) => {
      if (!arr || !arr.length) return;
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.5;
      const step = w / arr.length;
      for (let i = 0; i < arr.length; i++) {
        const a = Math.max(0.015, arr[i]) * half;
        ctx.fillRect(i * step, yMid - a, Math.max(1, step - 0.3), a * 2);
      }
      ctx.globalAlpha = 1;
    };

    drawWave(this.peaks.user_peaks, 40, 28, cssVar("--user"));
    drawWave(this.peaks.assistant_peaks, 108, 28, cssVar("--asst"));

    // Existing clip regions
    for (const c of this.existingClips || []) {
      const x0 = (c.source_start_ms / dur) * w;
      const x1 = (c.source_end_ms / dur) * w;
      ctx.fillStyle = "rgba(148, 163, 184, 0.25)";
      ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
    }

    // Current selection
    const sx = (this.startMs / dur) * w;
    const ex = (this.endMs / dur) * w;
    ctx.fillStyle = cssVar("--brand-soft");
    ctx.fillRect(sx, 0, Math.max(3, ex - sx), h);
    ctx.strokeStyle = cssVar("--brand");
    ctx.lineWidth = 2;
    ctx.strokeRect(sx + 1, 1, Math.max(3, ex - sx) - 2, h - 2);

    ctx.restore();
  }
}
