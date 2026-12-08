#!/usr/bin/env node
/**
 * Builds `docs/rsi-explained.html` — a self-contained single-page 3D Algorithm Animation Studio
 * explaining omni-rs's zero-backprop self-improvement loop:
 *   Outer loop: weakness sampling, verifiable execution, counterfactuals, cumulative replay & holdout gate
 *   Inner update: sign-flip precheck, layer-wise activation gap, closed-form orthogonal projection & dual SVD,
 *                 3-class SiLU routing gate, and dual-path weight writeback (in-place SwiGLU vs post-norm bypass)
 *   Full nested architecture modeled directly on LFM3-Omni-2B in Forma 0.4.6 + Three.js.
 */

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const GLB_PATH = resolve(HERE, "algo-kit.glb");
const NESTED_GLB_PATH = resolve(HERE, "nested-arch.glb");
const CUES_PATH = resolve(HERE, "narration-cues.json");
const OUT_HTML = resolve(HERE, "../../rsi-explained.html");

const glbBytes = readFileSync(GLB_PATH);
const glbBase64 = glbBytes.toString("base64");
const nestedGlbBytes = readFileSync(NESTED_GLB_PATH);
const nestedGlbBase64 = nestedGlbBytes.toString("base64");

function fmtMmSs(sec) {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

let narrationMeta = null;
let audioTagsHtml = "";
let totalAudioBytes = 0;
if (existsSync(CUES_PATH)) {
  narrationMeta = JSON.parse(readFileSync(CUES_PATH, "utf8"));
  const tags = [];
  for (const ch of narrationMeta.chapters) {
    const audioPath = resolve(HERE, ch.file);
    const bytes = readFileSync(audioPath);
    totalAudioBytes += bytes.length;
    tags.push(
      `  <script id="narration-audio-${ch.chapter}" type="application/octet-stream">${bytes.toString("base64")}</script>`
    );
  }
  audioTagsHtml = tags.join("\n");
}

const totalDurationLabel = narrationMeta ? fmtMmSs(narrationMeta.total_duration) : "01:12";

const transcriptHtml = narrationMeta
  ? narrationMeta.chapters
      .map((ch) => {
        const rows = ch.cues
          .map(
            (cue, bi) =>
              `<li><button type="button" class="tr-jump num" data-ch="${ch.chapter}" data-beat="${bi}" aria-label="跳至第 ${ch.chapter + 1} 章第 ${bi + 1} 拍 ${fmtMmSs(cue.start)}">${fmtMmSs(cue.start)}</button><span>${cue.caption}</span></li>`
          )
          .join("");
        return `<div class="tr-chapter"><h3>第 ${ch.chapter + 1} 章 · ${ch.title} <span class="num">(${fmtMmSs(ch.duration)})</span></h3><ol>${rows}</ol></div>`;
      })
      .join("")
  : `<p class="tr-empty">当前离线包尚未附带配音轨道。</p>`;

// Precision inline SVG icon system (1.8px square stroke, instrument aesthetic — zero Unicode icon glyphs)
const SVG = {
  brand: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true"><polygon points="12 3 21 8 21 16 12 21 3 16 3 8 12 3"/><polyline points="3 8 12 13 21 8"/><line x1="12" y1="13" x2="12" y2="21"/></svg>`,
  play: `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4"/></svg>`,
  pause: `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="5" y="4" width="5" height="16"/><rect x="14" y="4" width="5" height="16"/></svg>`,
  replay: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="square" aria-hidden="true"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>`,
  prev: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" aria-hidden="true"><polyline points="15 18 9 12 15 6"/></svg>`,
  next: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" aria-hidden="true"><polyline points="9 18 15 12 9 6"/></svg>`,
  volOn: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="square" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M19 5a9.5 9.5 0 0 1 0 14"/></svg>`,
  volOff: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="square" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="22" y1="9" x2="16" y2="15"/><line x1="16" y1="9" x2="22" y2="15"/></svg>`,
  cc: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="square" aria-hidden="true"><rect x="2" y="5" width="20" height="14"/><path d="M10 10H7v4h3"/><path d="M17 10h-3v4h3"/></svg>`,
  chain: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="square" aria-hidden="true"><polyline points="17 2 21 6 17 10"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 22 3 18 7 14"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>`,
  tag: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="square" aria-hidden="true"><circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/></svg>`,
  resetCam: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="square" aria-hidden="true"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><polyline points="3 3 3 8 8 8"/></svg>`,
  ext: `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" aria-hidden="true"><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/><path d="M18 13v7H4V6h7"/></svg>`,
};

const html = `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <title>omni-rs 无梯度自改进算法 3D 动画 · Forma × Three.js</title>
  <script type="importmap">
    {
      "imports": {
        "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
        "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
      }
    }
  </script>
  <style>
    @property --fade-start { syntax: "<length>"; inherits: false; initial-value: 0px; }
    @property --fade-end   { syntax: "<length>"; inherits: false; initial-value: 0px; }

    :root {
      --bg: #0b1016;
      --bg-elev: #111822;
      --surface: #151e2b;
      --surface-hi: #1b2636;
      --line: #253347;
      --line-soft: #1d2838;
      --ink: #eef3f8;
      --muted: #9eb0c4;
      --faint: #6c8098;

      --teal: #14b8a6;
      --teal-soft: rgba(20, 184, 166, 0.14);
      --cobalt: #3b82f6;
      --cobalt-soft: rgba(59, 130, 246, 0.16);
      --cyan: #22d3ee;
      --cyan-soft: rgba(34, 211, 238, 0.14);
      --emerald: #10b981;
      --emerald-soft: rgba(16, 185, 129, 0.16);
      --amber: #f59e0b;
      --amber-soft: rgba(245, 158, 11, 0.16);
      --crimson: #f43f5e;
      --crimson-soft: rgba(244, 63, 94, 0.16);

      --radius-lg: 14px;
      --radius-md: 10px;
      --radius-sm: 6px;
      --ease-out: cubic-bezier(0.22, 1, 0.36, 1);

      color-scheme: dark;
      accent-color: var(--cyan);
      caret-color: var(--cyan);
      scrollbar-color: #3b4f6b #0e151e;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
      color: var(--ink);
      background: var(--bg);
    }

    * { box-sizing: border-box; }
    ::selection { background: rgba(34, 211, 238, 0.28); color: #f8fafc; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      font-size: 14px;
      line-height: 1.65;
      background: var(--bg);
      color: var(--ink);
      -webkit-font-smoothing: antialiased;
    }

    .visually-hidden:where(:not(:focus-within, :active)) {
      position: absolute !important;
      clip-path: inset(50%) !important;
      overflow: hidden !important;
      width: 1px !important;
      height: 1px !important;
      margin: -1px !important;
      padding: 0 !important;
      border: 0 !important;
      white-space: nowrap !important;
    }
    .skip-link:focus-visible {
      position: fixed;
      top: 10px;
      left: 14px;
      z-index: 60;
      padding: 8px 14px;
      border-radius: 8px;
      background: var(--bg-elev);
      border: 1px solid var(--cyan);
      color: var(--ink);
      text-decoration: none;
      font-weight: 650;
    }

    code, .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.91em;
    }
    .num { font-variant-numeric: tabular-nums; }
    .nw { white-space: nowrap; }
    button {
      font: inherit;
      color: inherit;
      user-select: none;
      transition: transform 0.14s var(--ease-out), border-color 0.16s, background-color 0.16s, color 0.16s;
    }
    button:active:not([aria-disabled="true"]) { transform: scale(0.97); }
    button[aria-disabled="true"] { opacity: 0.45; cursor: not-allowed; }
    a { color: #8ec5ff; text-decoration-color: rgba(142, 197, 255, 0.35); text-underline-offset: 3px; }
    a:hover { color: #c7e2ff; }

    button:focus-visible,
    a:focus-visible,
    input:focus-visible,
    summary:focus-visible,
    [tabindex="0"]:focus-visible {
      outline: 2px solid var(--cyan);
      outline-offset: 2px;
    }
    @media (forced-colors: active) {
      button:focus-visible, a:focus-visible, input:focus-visible, summary:focus-visible {
        outline: 2px solid Highlight;
      }
    }

    .wrap { width: min(1520px, calc(100% - 40px)); margin-inline: auto; }

    /* One-time authored entrance choreography */
    .cinema-grid, .hero-strip {
      opacity: 1;
      transform: translateY(0);
    }
    body.booting .hero-strip { opacity: 0; transform: translateY(8px); }
    body.booting .cinema-grid { opacity: 0; transform: translateY(12px); }
    body.entered .hero-strip { transition: opacity 0.32s var(--ease-out), transform 0.32s var(--ease-out); }
    body.entered .cinema-grid { transition: opacity 0.38s var(--ease-out) 0.06s, transform 0.38s var(--ease-out) 0.06s; }

    /* Boundary bump feedback when pressing Prev on first chapter or Next on last */
    @keyframes bump-left { 0%, 100% { transform: translateX(0); } 40% { transform: translateX(-8px); } }
    @keyframes bump-right { 0%, 100% { transform: translateX(0); } 40% { transform: translateX(8px); } }
    .bump-left { animation: bump-left 0.24s var(--ease-out); }
    .bump-right { animation: bump-right 0.24s var(--ease-out); }

    /* Same-document View Transition for right-panel script swaps (never snapshots live WebGL) */
    #script-swap { view-transition-name: chapter-script; }
    ::view-transition-old(chapter-script) { animation: vt-out 0.16s ease-in both; }
    ::view-transition-new(chapter-script) { animation: vt-in 0.24s var(--ease-out) both; }
    @keyframes vt-out { to { opacity: 0; transform: translateY(-4px); } }
    @keyframes vt-in  { from { opacity: 0; transform: translateY(6px); } }

    /* Top Bar */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 30;
      border-bottom: 1px solid var(--line);
      background: rgba(11, 16, 22, 0.9);
      backdrop-filter: blur(12px);
    }
    .topbar-inner {
      min-height: 54px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 740;
      font-size: 14.5px;
      letter-spacing: -0.02em;
      white-space: nowrap;
    }
    .brand-mark {
      width: 28px;
      height: 28px;
      border-radius: 7px;
      display: grid;
      place-items: center;
      background: linear-gradient(135deg, var(--teal), var(--cobalt));
      color: #061016;
    }
    .brand small { color: var(--muted); font-weight: 500; font-size: 13px; }
    .top-nav { display: flex; gap: 20px; font-size: 13.5px; color: var(--muted); }
    .top-nav a { color: var(--muted); text-decoration: none; font-weight: 560; padding: 6px 2px; }
    .top-nav a:hover { color: var(--ink); }

    main { padding: 20px 0 64px; }
    main:focus { outline: none; }

    /* Hero Header Strip (no eyebrow/kicker — heading speaks directly) */
    .hero-strip {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 24px;
      margin-bottom: 18px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: clamp(22px, 2.35vw, 30px);
      line-height: 1.26;
      letter-spacing: -0.025em;
      text-wrap: balance;
    }
    .hero-sub {
      margin: 0;
      color: var(--muted);
      font-size: 14px;
      line-height: 1.65;
      max-width: 72ch;
      text-wrap: pretty;
    }
    .hero-actions {
      flex: none;
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }
    .hero-play-cta {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      min-height: 40px;
      padding: 8px 16px;
      border-radius: 999px;
      border: 1px solid rgba(34, 211, 238, 0.55);
      background: linear-gradient(135deg, rgba(20, 184, 166, 0.22), rgba(59, 130, 246, 0.24));
      color: #f0f9ff;
      font-size: 13.5px;
      font-weight: 660;
      cursor: pointer;
      white-space: nowrap;
      box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
    }
    .hero-play-cta:hover {
      border-color: var(--cyan);
      background: linear-gradient(135deg, rgba(20, 184, 166, 0.34), rgba(59, 130, 246, 0.34));
    }
    .hero-play-cta[aria-pressed="true"] {
      border-color: rgba(16, 185, 129, 0.65);
      background: rgba(16, 185, 129, 0.2);
      color: #a7f3d0;
    }
    .hero-meta-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 11px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: var(--bg-elev);
      color: var(--muted);
      font-size: 12.5px;
      white-space: nowrap;
    }

    /* Main Cinema Grid: 3D Viewport + Synchronized Script Panel */
    .cinema-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.85fr) minmax(360px, 450px);
      gap: 16px;
      align-items: stretch;
    }

    .cinema-card,
    .script-card {
      background: var(--bg-elev);
      border: 1px solid var(--line);
      border-radius: var(--radius-lg);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    @media (min-width: 1081px) {
      .cinema-card,
      .script-card {
        height: clamp(600px, calc(100vh - 234px), 710px);
      }
      .stage-wrap,
      #algo-canvas {
        min-height: 0;
      }
    }

    /* Chapter Tab Bar with sliding indicator */
    .chapter-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 0 12px;
      border-bottom: 1px solid var(--line);
      background: #0e151e;
    }
    .tablist {
      position: relative;
      display: flex;
      align-items: stretch;
      overflow-x: auto;
      scrollbar-width: none;
      scroll-snap-type: inline proximity;
      --fade-size: 2.2rem;
      --fade-dir: right;
      --fade-start-pos: 0;
      --fade-end-pos: 100%;
      scroll-padding-inline: var(--fade-size);
      mask:
        linear-gradient(black, black) no-clip subtract,
        linear-gradient(to var(--fade-dir), black, transparent) var(--fade-start-pos) 0 / var(--fade-start) 100% no-repeat no-clip,
        linear-gradient(to var(--fade-dir), transparent, black) var(--fade-end-pos) 0 / var(--fade-end) 100% no-repeat no-clip;
      animation: reveal-fade-start linear both, hide-fade-end linear both;
      animation-timeline: scroll(self inline);
      animation-range: 0 var(--fade-size), calc(100% - var(--fade-size)) 100%;
    }
    .tablist::-webkit-scrollbar { display: none; }
    .tablist.more-start { --fade-start: var(--fade-size); }
    .tablist.more-end { --fade-end: var(--fade-size); }
    @keyframes reveal-fade-start { to { --fade-start: var(--fade-size); } }
    @keyframes hide-fade-end { from { --fade-end: var(--fade-size); } }

    .tablist button {
      position: relative;
      flex: none;
      scroll-snap-align: start;
      border: 0;
      background: transparent;
      min-height: 44px;
      padding: 11px 8px;
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      cursor: pointer;
      white-space: nowrap;
    }
    .tablist button:hover { color: var(--ink); }
    .tablist button[aria-selected="true"] { color: var(--ink); }
    .tablist button[data-act="1"] { --tab-accent: var(--teal); }
    .tablist button[data-act="2"] { --tab-accent: var(--cobalt); }
    .tablist button[data-act="3"] { --tab-accent: var(--amber); }

    /* Single sliding indicator bar (replaces static per-tab blink) */
    .tab-ink {
      position: absolute;
      bottom: 0;
      left: 0;
      height: 3px;
      width: 0;
      background: var(--cyan);
      border-radius: 2px 2px 0 0;
      pointer-events: none;
      transition: transform 0.24s var(--ease-out), width 0.24s var(--ease-out), background-color 0.2s;
    }
    .tab-ink.instant { transition: none; }

    .bar-tools { display: flex; gap: 6px; flex: none; }
    .mini-btn {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      min-height: 32px;
      border: 1px solid var(--line);
      background: var(--surface);
      border-radius: 7px;
      padding: 4px 8px;
      font-size: 11.5px;
      font-weight: 600;
      color: var(--muted);
      cursor: pointer;
      white-space: nowrap;
    }
    .mini-btn:hover { color: var(--ink); border-color: #3a4f6b; }
    .mini-btn[aria-pressed="true"] {
      border-color: rgba(34, 211, 238, 0.55);
      background: var(--cyan-soft);
      color: #67e8f9;
    }

    /* 3D Cinema Viewport with content-visibility: auto (Modern Web Guidance) */
    .stage-wrap {
      position: relative;
      flex: 1;
      min-height: 520px;
      background: radial-gradient(ellipse at 50% 42%, #172231 0%, #0e141d 68%, #090d13 100%);
      content-visibility: auto;
      contain-intrinsic-size: auto none auto 520px;
      overflow: hidden;
    }
    #algo-canvas {
      display: block;
      width: 100%;
      height: 100%;
      min-height: 520px;
      cursor: grab;
      touch-action: none;
    }
    #algo-canvas:active { cursor: grabbing; }

    /* Live Equation HUD Overlay (top-left of 3D stage) */
    .eq-hud {
      position: absolute;
      top: 12px;
      left: 12px;
      max-width: min(560px, calc(100% - 24px));
      padding: 10px 14px;
      border-radius: 10px;
      border: 1px solid rgba(148, 163, 184, 0.22);
      background: rgba(11, 16, 23, 0.82);
      backdrop-filter: blur(10px);
      pointer-events: none;
      z-index: 4;
    }
    .eq-phase {
      font: 700 11px/1.25 ui-monospace, SFMono-Regular, monospace;
      letter-spacing: 0.04em;
      color: var(--cyan);
      margin-bottom: 4px;
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 4px 8px;
    }
    .eq-phase .step-pill {
      padding: 2px 7px;
      border-radius: 4px;
      background: rgba(34, 211, 238, 0.16);
      color: #67e8f9;
      white-space: nowrap;
      flex: none;
    }
    .eq-formula {
      font: 600 13.5px/1.55 ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #f1f5f9;
      word-break: break-word;
    }
    .eq-formula .c-teal { color: #5eead4; }
    .eq-formula .c-blue { color: #60a5fa; }
    .eq-formula .c-cyan { color: #22d3ee; }
    .eq-formula .c-amber { color: #fbbf24; }
    .eq-formula .c-green { color: #34d399; }
    .eq-formula .c-red { color: #fb7185; }
    .eq-caption {
      margin-top: 4px;
      font-size: 12.5px;
      color: var(--muted);
      line-height: 1.5;
    }

    /* Chapter 6 Close-Up Spotlight Mode: slim translucent HUD + nearby frosted callout + orthogonal SVG leader */
    .stage-wrap.arch-focus-mode .eq-hud {
      background: rgba(10, 15, 22, 0.46);
      border-color: rgba(148, 163, 184, 0.18);
      padding: 6px 11px;
      backdrop-filter: blur(8px);
    }
    .stage-wrap.arch-focus-mode .eq-hud .eq-phase { margin-bottom: 0; }
    .stage-wrap.arch-focus-mode .eq-hud .eq-formula,
    .stage-wrap.arch-focus-mode .eq-hud .eq-caption { display: none; }

    .arch-leader-svg {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      z-index: 4;
      display: none;
    }
    .stage-wrap.arch-focus-mode .arch-leader-svg { display: block; }

    .arch-callout {
      position: absolute;
      left: 0;
      top: 0;
      width: min(344px, calc(100% - 28px));
      padding: 9px 12px 9px 13px;
      border-radius: 10px;
      border: 1px solid rgba(148, 163, 184, 0.24);
      border-left: 3px solid var(--ac, var(--cyan));
      background: rgba(10, 15, 22, 0.50);
      backdrop-filter: blur(10px) saturate(1.25);
      -webkit-backdrop-filter: blur(10px) saturate(1.25);
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.32);
      pointer-events: none;
      z-index: 5;
      display: none;
      opacity: 0;
      transition: opacity 0.22s ease;
    }
    .stage-wrap.arch-focus-mode .arch-callout.show {
      display: block;
      opacity: 1;
    }
    .ac-head {
      display: flex;
      align-items: center;
      gap: 7px;
      margin-bottom: 5px;
    }
    .ac-badge {
      padding: 2px 6px;
      border-radius: 4px;
      background: rgba(255, 255, 255, 0.08);
      border: 1px solid rgba(255, 255, 255, 0.14);
      color: var(--ac, var(--cyan));
      font: 700 10.5px/1.2 ui-monospace, SFMono-Regular, monospace;
      white-space: nowrap;
      flex: none;
    }
    .ac-title {
      font-size: 13px;
      font-weight: 700;
      color: #f8fafc;
      line-height: 1.3;
    }
    .ac-path {
      font: 600 11px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #cbd5e1;
      padding: 4px 7px;
      margin-bottom: 6px;
      border-radius: 6px;
      background: rgba(15, 23, 36, 0.52);
      border: 1px solid rgba(148, 163, 184, 0.15);
      word-break: break-word;
    }
    .ac-formula {
      font: 600 11.5px/1.48 ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #f1f5f9;
      margin-bottom: 6px;
      word-break: break-word;
    }
    .ac-formula .c-teal { color: #5eead4; }
    .ac-formula .c-blue { color: #60a5fa; }
    .ac-formula .c-cyan { color: #22d3ee; }
    .ac-formula .c-amber { color: #fbbf24; }
    .ac-formula .c-green { color: #34d399; }
    .ac-formula .c-red { color: #fb7185; }
    .ac-bullets {
      margin: 0;
      padding-left: 15px;
      font-size: 11.8px;
      line-height: 1.5;
      color: #e2e8f0;
    }
    .ac-bullets li + li { margin-top: 3px; }

    @media (max-width: 720px) {
      .stage-wrap.arch-focus-mode .arch-callout,
      .stage-wrap.arch-focus-mode .arch-leader-svg { display: none !important; }
      .stage-wrap.arch-focus-mode .eq-hud .eq-formula { display: block; }
    }

    /* Projected 3D Math Callout Labels */
    .label-layer {
      position: absolute;
      inset: 0;
      pointer-events: none;
      overflow: hidden;
      z-index: 3;
    }
    .label-layer.hidden { display: none; }
    .math-tag {
      position: absolute;
      left: 0;
      top: 0;
      max-width: calc(100% - 20px);
      overflow: hidden;
      text-overflow: ellipsis;
      padding: 3px 9px;
      border-radius: 6px;
      border: 1px solid rgba(148, 163, 184, 0.28);
      background: rgba(11, 16, 23, 0.86);
      backdrop-filter: blur(5px);
      font: 600 11.5px/1.3 ui-monospace, SFMono-Regular, -apple-system, sans-serif;
      color: #f1f5f9;
      white-space: nowrap;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
      will-change: transform, opacity;
    }
    .math-tag::before {
      content: "";
      display: inline-block;
      width: 6px;
      height: 6px;
      border-radius: 50%;
      margin-right: 6px;
      vertical-align: 1px;
      background: var(--tag-c, var(--cyan));
    }

    .loading-mask {
      position: absolute;
      inset: 0;
      display: grid;
      place-items: center;
      background: rgba(11, 16, 22, 0.92);
      color: var(--muted);
      font-size: 14px;
      z-index: 12;
      transition: opacity 0.25s;
    }
    .loading-mask.done { opacity: 0; pointer-events: none; }

    /* Synchronized TTS Subtitle Strip (docked cleanly below 3D stage, never occluding models) */
    .subtitle-strip {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      min-height: 58px;
      padding: 10px 16px;
      border-top: 1px solid var(--line);
      background: #0c121a;
    }
    .subtitle-strip.captions-off .sub-copy { display: none; }
    .sub-left {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
      flex: 1;
    }
    .eq-bars {
      display: flex;
      align-items: flex-end;
      gap: 2.5px;
      height: 18px;
      width: 22px;
      flex: none;
    }
    .eq-bars span {
      flex: 1;
      height: 22%;
      border-radius: 1.5px;
      background: var(--faint);
      transition: height 0.08s linear, background-color 0.2s;
    }
    .eq-bars.speaking span { background: var(--cyan); }
    .sub-copy {
      margin: 0;
      font-size: 14px;
      line-height: 1.55;
      color: #eef3f8;
      min-width: 0;
    }
    .sub-status {
      font-size: 12.5px;
      color: var(--muted);
      margin: 0;
    }
    .audio-alert {
      display: none;
      align-items: center;
      gap: 10px;
      padding: 6px 10px;
      border-radius: 7px;
      border: 1px solid rgba(245, 158, 11, 0.45);
      background: rgba(245, 158, 11, 0.12);
      color: #fde68a;
      font-size: 12.5px;
      flex: none;
    }
    .audio-alert.show { display: inline-flex; }
    .audio-alert button {
      padding: 3px 9px;
      border-radius: 5px;
      border: 1px solid rgba(245, 158, 11, 0.55);
      background: rgba(245, 158, 11, 0.2);
      color: #fef3c7;
      font-size: 12px;
      font-weight: 640;
      cursor: pointer;
    }

    /* Video-Style Narrated Playback Deck */
    .playback-deck {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 10px 14px;
      border-top: 1px solid var(--line);
      background: #0e151e;
      flex-wrap: nowrap;
    }
    .play-btn {
      width: 38px;
      height: 38px;
      flex: none;
      border-radius: 50%;
      border: 0;
      background: linear-gradient(135deg, var(--teal), var(--cobalt));
      color: #051018;
      display: grid;
      place-items: center;
      cursor: pointer;
      box-shadow: 0 4px 12px rgba(20, 184, 166, 0.22);
    }
    .play-btn:hover { filter: brightness(1.08); }
    .nav-btn {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      min-height: 34px;
      padding: 6px 10px;
      border-radius: 7px;
      border: 1px solid var(--line);
      background: var(--surface);
      font-size: 12.5px;
      font-weight: 600;
      color: var(--muted);
      cursor: pointer;
      white-space: nowrap;
      flex: none;
    }
    .nav-btn:hover:not([aria-disabled="true"]) { color: var(--ink); border-color: #3a4f6b; }
    .scrubber-wrap {
      position: relative;
      display: flex;
      flex-direction: column;
      justify-content: center;
      flex: 1;
      min-width: 110px;
      padding: 4px 0;
    }
    .scrubber-wrap input[type="range"] {
      width: 100%;
      margin: 0;
      accent-color: var(--cyan);
      cursor: pointer;
    }
    .beat-ticks {
      position: relative;
      height: 5px;
      margin-top: 2px;
      pointer-events: none;
    }
    .beat-ticks span {
      position: absolute;
      top: 0;
      width: 2px;
      height: 5px;
      border-radius: 1px;
      background: rgba(158, 176, 196, 0.45);
      transform: translateX(-50%);
    }
    .time-readout {
      font: 600 12px/1 ui-monospace, SFMono-Regular, monospace;
      color: var(--muted);
      white-space: nowrap;
      min-width: 82px;
      text-align: right;
      flex: none;
    }
    .deck-tools {
      display: flex;
      align-items: center;
      gap: 6px;
      flex: none;
    }
    .icon-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 5px;
      min-width: 34px;
      min-height: 34px;
      padding: 0 9px;
      border-radius: 7px;
      border: 1px solid var(--line);
      background: var(--surface);
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
    }
    .icon-btn:hover { color: var(--ink); border-color: #3a4f6b; }
    .icon-btn[aria-pressed="true"] {
      border-color: rgba(34, 211, 238, 0.5);
      background: var(--cyan-soft);
      color: #67e8f9;
    }

    /* Right Panel: Synchronized Script + Hairline Beat List + Lab */
    .script-head {
      padding: 13px 16px;
      border-bottom: 1px solid var(--line);
      background: #0e151e;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }
    .script-head h2 {
      margin: 0;
      font-size: 13.5px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
      flex: none;
      white-space: nowrap;
    }
    .script-head .live-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--emerald);
      flex: none;
    }
    .script-head .live-dot.paused { background: var(--amber); }
    .code-anchor {
      font: 600 11px/1.25 ui-monospace, SFMono-Regular, monospace;
      color: #93c5fd;
      background: var(--cobalt-soft);
      border: 1px solid rgba(59, 130, 246, 0.35);
      padding: 3px 8px;
      border-radius: 5px;
      white-space: nowrap;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .script-body {
      padding: 16px 16px 14px;
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 14px;
      overflow-y: auto;
      scrollbar-width: auto;
    }
    .ch-title {
      margin: 0 0 6px;
      font-size: 18px;
      line-height: 1.32;
      letter-spacing: -0.02em;
      text-wrap: balance;
    }
    .ch-lead {
      margin: 0;
      font-size: 13.5px;
      color: var(--muted);
      line-height: 1.65;
      text-wrap: pretty;
    }

    /* Clean hairline Beat Timeline (no nested card clutter) */
    .beats {
      list-style: none;
      margin: 0;
      padding: 0;
      border-top: 1px solid var(--line-soft);
    }
    .beat-item {
      position: relative;
      border-bottom: 1px solid var(--line-soft);
    }
    .beat-btn {
      width: 100%;
      text-align: left;
      border: 0;
      background: transparent;
      padding: 9px 10px 10px 12px;
      cursor: pointer;
      display: block;
      border-radius: 0;
    }
    .beat-btn:hover { background: rgba(255, 255, 255, 0.025); }
    .beat-item.active .beat-btn { background: rgba(34, 211, 238, 0.08); }
    .beat-prog {
      position: absolute;
      left: 0;
      top: 0;
      bottom: 0;
      width: 2px;
      background: var(--cyan);
      transform-origin: top;
      transform: scaleY(0);
      opacity: 0;
      transition: opacity 0.15s;
    }
    .beat-item.active .beat-prog { opacity: 1; }
    .beat-top {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      font-size: 13px;
      font-weight: 660;
      color: var(--ink);
    }
    .beat-top span:last-child {
      font: 600 11px/1 ui-monospace, SFMono-Regular, monospace;
      color: var(--faint);
      flex: none;
    }
    .beat-item.active .beat-top span:first-child { color: #67e8f9; }
    .beat-desc {
      margin: 3px 0 0;
      font-size: 12.5px;
      color: var(--muted);
      line-height: 1.55;
      text-wrap: pretty;
    }

    /* Interactive Parameter Controls (hairline-separated section inside right panel, not a nested card) */
    .lab-box {
      margin-top: auto;
      padding-top: 14px;
      border-top: 1px solid var(--line);
      display: grid;
      gap: 10px;
    }
    .lab-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      font-size: 12.5px;
      font-weight: 700;
    }
    .lab-head span { font-size: 11.5px; font-weight: 500; color: var(--faint); white-space: nowrap; }
    .lab-control { display: grid; gap: 5px; }
    .lab-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 12.5px;
      gap: 8px;
    }
    .lab-val {
      font: 700 11.5px/1.25 ui-monospace, SFMono-Regular, monospace;
      padding: 2px 8px;
      border-radius: 5px;
      background: var(--cyan-soft);
      color: #67e8f9;
      white-space: nowrap;
    }
    .lab-val.emerald { background: var(--emerald-soft); color: #34d399; }
    .lab-val.crimson { background: var(--crimson-soft); color: #fb7185; }
    .lab-val.amber { background: var(--amber-soft); color: #fbbf24; }
    .lab-box input[type="range"] { width: 100%; accent-color: var(--cyan); cursor: pointer; }

    .seg-group {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
    }
    .seg-btn {
      min-height: 34px;
      padding: 6px 8px;
      font-size: 12px;
      font-weight: 620;
      border-radius: 7px;
      border: 1px solid var(--line);
      background: var(--surface);
      color: var(--muted);
      cursor: pointer;
    }
    .seg-btn:hover { color: var(--ink); border-color: #3a4f6b; }
    .seg-btn[aria-pressed="true"] {
      border-color: rgba(59, 130, 246, 0.65);
      background: var(--cobalt-soft);
      color: #bfdbfe;
    }
    .seg-btn.danger[aria-pressed="true"] {
      border-color: rgba(244, 63, 94, 0.65);
      background: var(--crimson-soft);
      color: #fda4af;
    }
    .seg-btn.safe[aria-pressed="true"] {
      border-color: rgba(16, 185, 129, 0.65);
      background: var(--emerald-soft);
      color: #6ee7b7;
    }

    .metrics-strip {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
    }
    .m-cell {
      padding: 8px 9px;
      border-radius: 7px;
      background: var(--surface);
    }
    .m-cell span { display: block; font-size: 11px; color: var(--faint); }
    .m-cell strong { display: block; font-size: 13px; margin-top: 2px; }

    /* Accessible Full Verbatim Transcript Drawer (Modern Web Guidance accessibility) */
    .transcript-box {
      margin-top: 14px;
      background: var(--bg-elev);
      border: 1px solid var(--line);
      border-radius: var(--radius-md);
      overflow: hidden;
    }
    .transcript-box summary {
      padding: 12px 16px;
      font-size: 13.5px;
      font-weight: 650;
      color: var(--ink);
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      list-style: none;
    }
    .transcript-box summary::-webkit-details-marker { display: none; }
    .transcript-box summary span { font-size: 12.5px; font-weight: 500; color: var(--muted); }
    .transcript-box[open] summary { border-bottom: 1px solid var(--line); background: #0e151e; }
    .transcript-grid {
      padding: 16px;
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px 24px;
    }
    .tr-chapter h3 {
      margin: 0 0 8px;
      font-size: 13.5px;
      color: var(--ink);
    }
    .tr-chapter h3 span { color: var(--faint); font-weight: 500; }
    .tr-chapter ol {
      list-style: none;
      margin: 0;
      padding: 0;
      display: grid;
      gap: 7px;
    }
    .tr-chapter li {
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 10px;
      align-items: start;
      font-size: 13px;
      line-height: 1.6;
      color: var(--muted);
    }
    .tr-jump {
      padding: 2px 7px;
      min-height: 24px;
      border-radius: 5px;
      border: 1px solid var(--line);
      background: var(--surface);
      color: #67e8f9;
      font: 600 11.5px/1.2 ui-monospace, SFMono-Regular, monospace;
      cursor: pointer;
    }
    .tr-jump:hover { border-color: var(--cyan); background: var(--cyan-soft); }

    /* Lower Reference Sections */
    .section { margin-top: 32px; }
    .section-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 14px;
      margin-bottom: 12px;
    }
    .section-head h2 { margin: 0; font-size: 19px; letter-spacing: -0.02em; }
    .section-head p { margin: 0; font-size: 13px; color: var(--muted); }

    /* Formula Deep-Dive Tabs (Modern Web Guidance: hidden="until-found", wrapper inside panel) */
    .ref-card {
      background: var(--bg-elev);
      border: 1px solid var(--line);
      border-radius: var(--radius-lg);
      overflow: hidden;
    }
    .ref-tabs {
      border-bottom: 1px solid var(--line);
      background: #0e151e;
      padding-inline: 12px;
    }
    .ref-panels { display: grid; }
    .ref-panels > [role="tabpanel"] { grid-area: 1 / 1; }
    .panel-body { padding: 20px; }

    .math-cards {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }
    .math-box {
      padding: 16px 18px;
      border-radius: var(--radius-md);
      background: var(--surface);
    }
    .math-box h3 { margin: 0 0 8px; font-size: 14.5px; }
    .math-box .eq-block {
      padding: 10px 12px;
      border-radius: 7px;
      background: #0c121a;
      border: 1px solid var(--line);
      font: 600 12px/1.65 ui-monospace, SFMono-Regular, monospace;
      color: #e2e8f0;
      overflow-x: auto;
      margin-bottom: 10px;
    }
    .math-box p { margin: 0; font-size: 13.5px; color: var(--muted); line-height: 1.65; }

    /* Responsive Comparison Table (Modern Web Guidance responsive-table) */
    .table-card {
      background: var(--bg-elev);
      border: 1px solid var(--line);
      border-radius: var(--radius-lg);
      overflow: hidden;
    }
    .table-wrapper {
      overflow: auto;
      scrollbar-width: auto;
      max-inline-size: 100%;
      max-block-size: min(640px, 80vh);
      container-type: inline-size;
    }
    table.cmp {
      width: 100%;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 13.5px;
      --label-1: "环节";
      --label-2: "外环：诊断、核验与门控";
      --label-3: "内层：激活差与闭式求解";
      --label-4: "落地：双通道写入与边界";
    }
    table.cmp caption {
      text-align: left;
      padding: 14px 16px 12px;
      font-weight: 700;
      font-size: 14px;
      color: var(--ink);
      background: #0e151e;
      border-bottom: 1px solid var(--line);
    }
    table.cmp thead { position: sticky; inset-block-start: 0; z-index: 2; }
    table.cmp thead th {
      text-align: left;
      padding: 11px 14px;
      background: #0e151e;
      border-bottom: 1px solid var(--line);
      font-size: 13px;
      font-weight: 700;
      white-space: nowrap;
    }
    table.cmp thead th.c1 { color: #5eead4; }
    table.cmp thead th.c2 { color: #93c5fd; }
    table.cmp thead th.c3 { color: #fcd34d; }
    table.cmp tbody th,
    table.cmp tbody td {
      padding: 11px 14px;
      border-bottom: 1px solid var(--line-soft);
      vertical-align: top;
      line-height: 1.62;
    }
    table.cmp tbody th {
      position: sticky;
      inset-inline-start: 0;
      z-index: 1;
      background: var(--bg-elev);
      text-align: left;
      font-weight: 660;
      min-width: 126px;
      border-right: 1px solid var(--line-soft);
    }
    table.cmp tbody td { color: var(--muted); }
    table.cmp tbody td strong { color: var(--ink); font-weight: 660; }
    table.cmp tbody tr:last-child th,
    table.cmp tbody tr:last-child td { border-bottom: 0; }

    @container (width < 640px) {
      table.cmp, table.cmp caption, table.cmp thead, table.cmp tbody, table.cmp tr, table.cmp th, table.cmp td {
        display: block;
        inline-size: 100%;
      }
      table.cmp thead { display: none; }
      table.cmp tr {
        margin: 10px 12px 14px;
        border: 1px solid var(--line);
        border-radius: var(--radius-md);
        overflow: hidden;
        background: var(--surface);
      }
      table.cmp tbody th {
        position: sticky;
        inset-block-start: 0;
        z-index: 2;
        background: #0e151e;
        border-right: 0;
        border-bottom: 1px solid var(--line);
      }
      table.cmp tbody td { padding: 10px 12px; }
      table.cmp td:nth-child(2)::before { content: var(--label-2) "："; display: block; font-weight: 700; color: #5eead4; margin-bottom: 2px; }
      table.cmp td:nth-child(3)::before { content: var(--label-3) "："; display: block; font-weight: 700; color: #93c5fd; margin-bottom: 2px; }
      table.cmp td:nth-child(4)::before { content: var(--label-4) "："; display: block; font-weight: 700; color: #fcd34d; margin-bottom: 2px; }
    }

    footer {
      border-top: 1px solid var(--line);
      padding: 20px 0 36px;
      color: var(--muted);
      font-size: 13px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
    }
    footer nav { display: flex; gap: 18px; flex-wrap: wrap; }
    footer nav a { display: inline-flex; align-items: center; gap: 4px; }

    @media (pointer: coarse) {
      .play-btn { width: 44px; height: 44px; }
      .nav-btn, .icon-btn, .mini-btn, .seg-btn { min-height: 40px; }
    }
    @media (max-width: 1120px) {
      .cinema-grid { grid-template-columns: 1fr; }
      .stage-wrap, #algo-canvas { min-height: 440px; }
      .math-cards, .transcript-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 760px) {
      .wrap { width: calc(100% - 24px); }
      .hero-strip { flex-direction: column; align-items: flex-start; gap: 12px; }
      .hero-actions { justify-content: flex-start; }
      .top-nav { display: none; }
      .stage-wrap, #algo-canvas { min-height: 360px; }
      .eq-hud { padding: 8px 10px; top: 8px; left: 8px; max-width: calc(100% - 16px); }
      .eq-formula { font-size: 12px; }
      .eq-caption { display: none; }
      .playback-deck { flex-wrap: wrap; }
      .scrubber-wrap { order: 10; flex-basis: 100%; }
      .time-readout { margin-left: auto; }
      .subtitle-strip { flex-direction: column; align-items: flex-start; gap: 8px; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { transition: none !important; animation: none !important; }
      ::view-transition-group(*), ::view-transition-old(*), ::view-transition-new(*) { animation: none !important; }
      html { scroll-behavior: auto; }
    }
  </style>
</head>
<body class="booting">
  <a href="#cinema-main" class="skip-link visually-hidden">跳至 3D 动画主内容</a>
  <header class="topbar">
    <div class="wrap topbar-inner">
      <div class="brand">
        <span class="brand-mark" aria-hidden="true">${SVG.brand}</span>
        <span>omni-rs</span>
        <small>/ 无梯度自改进 3D 讲解动画</small>
      </div>
      <nav class="top-nav" aria-label="页面导航">
        <a href="#cinema">3D 动画讲解</a>
        <a href="#formulas">核心公式拆解</a>
        <a href="#compare">结构一表对照</a>
      </nav>
    </div>
  </header>

  <main class="wrap" id="cinema-main" tabindex="-1">
    <section class="hero-strip">
      <div>
        <h1>无梯度自改进架构 <span class="nw">3D 讲解动画</span>：语音与脚本双外环 × 闭式权重内化</h1>
        <p class="hero-sub">
          模型只输出语音（TTS）与文本，不含像素图像生成器。<strong>外环</strong>按真实输出分出两条可核验闭环——语音双向环（TTS ↔ 外部 ASR 与声学核验）和脚本视觉环（文本写 Forma / Three.js 脚本 → 可信渲染 → 视觉输入），经「学生失败且教师通过」有效差滤网隔离硬弱项；<strong>内层</strong>借助确定性记录或外部辅助模型给同一冻结原模型提供上下文，闭式写回权重。
        </p>
      </div>
      <div class="hero-actions">
        <button type="button" class="hero-play-cta" id="btn-hero-narrate" aria-pressed="false">
          <span class="cta-icon">${SVG.play}</span>
          <span id="hero-cta-label">播放全片语音讲解</span>
          <span class="num" id="hero-cta-dur">${totalDurationLabel}</span>
        </button>
        <span class="hero-meta-pill">Breeze-TTS-2 实录 · 6 章同步</span>
      </div>
    </section>

    <section class="cinema-grid" id="cinema" aria-label="3D 动画讲解舞台与同步讲稿">
      <div class="cinema-card">
        <div class="chapter-bar">
          <div class="tablist" id="chapter-tablist" focusgroup="tablist nomemory" aria-label="算法动画章节切换">
            <button type="button" id="ctab-0" data-ch="0" data-act="1" aria-selected="true" focusgroupstart>01 双外环与有效差滤网</button>
            <button type="button" id="ctab-1" data-ch="1" data-act="2" aria-selected="false">02 预检与激活差</button>
            <button type="button" id="ctab-2" data-ch="2" data-act="2" aria-selected="false">03 正交 P 与降秩</button>
            <button type="button" id="ctab-3" data-ch="3" data-act="2" aria-selected="false">04 路由与门控</button>
            <button type="button" id="ctab-4" data-ch="4" data-act="2" aria-selected="false">05 原位与归一化绕行</button>
            <button type="button" id="ctab-5" data-ch="5" data-act="3" aria-selected="false">06 完整架构闭环</button>
            <span class="tab-ink instant" aria-hidden="true"></span>
          </div>
          <div class="bar-tools">
            <button type="button" class="mini-btn" id="btn-labels" aria-pressed="true">${SVG.tag}<span>3D 标注</span></button>
            <button type="button" class="mini-btn" id="btn-cam-reset">${SVG.resetCam}<span>重置镜头</span></button>
          </div>
        </div>

        <div class="stage-wrap" id="stage-wrap">
          <canvas id="algo-canvas" aria-label="交互式 3D 算法动画画布：随语音讲解同步展示外环弱项采样、激活差向量场、正交投影降秩、门控保护、原位写入与完整网络架构"></canvas>

          <div class="eq-hud" aria-live="off">
            <div class="eq-phase">
              <span class="step-pill" id="hud-step">第 1 章 · 第 1/4 步</span>
              <span id="hud-phase-name">按历史错误率拉高弱项权重</span>
            </div>
            <div class="eq-formula" id="hud-formula"></div>
            <div class="eq-caption" id="hud-caption"></div>
          </div>

          <div class="label-layer" id="label-layer" aria-hidden="true"></div>
          <svg class="arch-leader-svg" id="arch-leader-svg" aria-hidden="true">
            <polyline id="arch-leader-line" fill="none" stroke="#22d3ee" stroke-width="1.6" stroke-dasharray="4 3" stroke-linecap="square" stroke-linejoin="miter" opacity="0.88" />
            <circle id="arch-leader-ring" cx="0" cy="0" r="6.5" fill="none" stroke="#22d3ee" stroke-width="1.6" opacity="0.9" />
            <circle id="arch-leader-dot" cx="0" cy="0" r="2.8" fill="#22d3ee" />
          </svg>
          <div class="arch-callout" id="arch-callout" aria-live="off">
            <div class="ac-head">
              <span class="ac-badge" id="ac-badge">1/7 特写</span>
              <span class="ac-title" id="ac-title"></span>
            </div>
            <div class="ac-path" id="ac-path"></div>
            <div class="ac-formula" id="ac-formula"></div>
            <ul class="ac-bullets" id="ac-bullets"></ul>
          </div>
          <div class="loading-mask" id="loading-mask">正在加载 Forma 水密 3D 模型与语音轨道…</div>
        </div>

        <!-- Synchronized TTS Subtitle Strip -->
        <div class="subtitle-strip" id="subtitle-strip">
          <div class="sub-left">
            <div class="eq-bars" id="eq-bars" aria-hidden="true">
              <span></span><span></span><span></span><span></span><span></span>
            </div>
            <p class="sub-copy" id="sub-copy" aria-live="polite" aria-atomic="true">点击上方“播放全片语音讲解”或下方播放键，即可随 Breeze-TTS-2 实录语音观看全 6 章同步 3D 演示。</p>
          </div>
          <div class="audio-alert" id="audio-alert" role="status">
            <span id="audio-alert-msg">浏览器阻止了自动发声</span>
            <button type="button" id="btn-audio-retry">开启声音</button>
          </div>
        </div>

        <!-- Hidden native audio element with accessible transcript binding -->
        <audio id="narration-audio" preload="auto" aria-details="narration-transcript"></audio>

        <div class="playback-deck" aria-label="动画与语音播放控制">
          <button type="button" class="play-btn" id="btn-play" aria-label="播放语音讲解">${SVG.play}</button>
          <button type="button" class="nav-btn" id="btn-prev" aria-label="上一章" aria-disabled="true">${SVG.prev}<span>上章</span></button>
          <button type="button" class="nav-btn" id="btn-next" aria-label="下一章"><span>下章</span>${SVG.next}</button>
          <div class="scrubber-wrap">
            <input type="range" id="scrubber" min="0" max="1000" step="1" value="0" aria-label="当前章节动画与语音进度">
            <div class="beat-ticks" id="beat-ticks" aria-hidden="true"></div>
          </div>
          <span class="time-readout num" id="time-readout">00:00 / 00:00</span>
          <div class="deck-tools">
            <button type="button" class="icon-btn" id="btn-mute" aria-pressed="false" aria-label="静音或取消静音">${SVG.volOn}<span>有声</span></button>
            <button type="button" class="icon-btn num" id="btn-speed" aria-label="切换播放倍速">1.0×</button>
            <button type="button" class="icon-btn" id="btn-auto" aria-pressed="true" aria-label="连播全部六章">${SVG.chain}<span>连播</span></button>
            <button type="button" class="icon-btn" id="btn-cc" aria-pressed="true" aria-label="显示或隐藏同步字幕">${SVG.cc}<span>字幕</span></button>
          </div>
        </div>
      </div>

      <aside class="script-card" aria-label="同步章节讲稿与参数实验">
        <div class="script-head">
          <h2><span class="live-dot paused" id="live-dot"></span><span id="script-state">就绪 · 可播放语音讲解</span></h2>
          <span class="code-anchor" id="code-anchor">evolution.rs:150-210</span>
        </div>

        <div class="script-body">
          <div id="script-swap">
            <div>
              <h3 class="ch-title" id="ch-title" tabindex="-1">双外环独立核验、有效差滤网与双模态反事实</h3>
              <p class="ch-lead" id="ch-lead"></p>
            </div>
            <ol class="beats" id="beat-list" aria-label="本章分步讲解节点"></ol>
          </div>

          <div class="lab-box" id="lab-box" aria-label="当前章节交互参数实验"></div>
        </div>
      </aside>
    </section>

    <!-- Accessible Verbatim Narration Transcript -->
    <details id="narration-transcript" class="transcript-box">
      <summary>
        查看全 6 章逐拍配音文字稿（点击任意时间戳可跳播对应画面）
        <span class="num">总时长 ${totalDurationLabel} · Breeze-TTS-2 本地合成</span>
      </summary>
      <div class="transcript-grid">
        ${transcriptHtml}
      </div>
    </details>

    <!-- Core Formula Reference Tabs -->
    <section class="section" id="formulas" aria-label="核心公式拆解">
      <div class="section-head">
        <h2>核心公式拆解</h2>
        <p>所有记号与常数对应仓库 <code>crates/omni-rsi</code> 与 <code>experiments/looplfm3</code> 的实际实现</p>
      </div>
      <div class="ref-card">
        <div class="tablist ref-tabs" id="ref-tablist" focusgroup="tablist nomemory" aria-label="公式参考分类">
          <button type="button" id="rtab-1" data-act="1" aria-selected="true" focusgroupstart>外环：采样、反事实与累计回放</button>
          <button type="button" id="rtab-2" data-act="2" aria-selected="false">内层：正交投影、对偶 SVD 与路由门控</button>
          <button type="button" id="rtab-3" data-act="2" aria-selected="false">落地：原位写入与 post_ffn_norm 证明</button>
          <span class="tab-ink instant" aria-hidden="true"></span>
        </div>
        <div class="ref-panels">
          <div role="tabpanel" id="rpanel-1" aria-labelledby="rtab-1" tabindex="0">
            <div class="panel-body">
              <div class="math-cards">
                <div class="math-box">
                  <h3>1. 有界弱项采样与有效差滤网（<code>evolution.rs</code> · 双外环滤网）</h3>
                  <div class="eq-block">w_f = min(3.0, 1.0 + 2.0 * (errors_f + 1) / (checks_f + 2))  // 保留 20% 均匀探索<br>VerifiedGap = { x | Verifier(M_t(x)) = FAIL  ∧  Verifier(M_0(x, Harness)) = PASS }<br>Quarantined = { x | Verifier(M_0(x, Harness)) = FAIL }  // 隔离不写入，防越改越弱</div>
                  <p>弱项加权只负责决定去哪里找新样本，绝不把原始失败样本直接塞进闭式求解。连「冻结原模型配教师脚手架」也答错的硬弱项会被直接隔离，只有真正能拉开正增益的有效差样本才进入内层。</p>
                </div>
                <div class="math-box">
                  <h3>2. 双模态反事实、外部辅助脚手架与累计重拟</h3>
                  <div class="eq-block">语音环：TTS → 外部 R2T2 + 声学核验；静音替换 / 内容交换反事实 → 受控回放<br>脚本视觉环：txt(Forma/Three.js) → 可信渲染真值 z；单属性扰动 + 180° 视角 z'<br>M_{t+1} = FitClosedForm(M_0, 累计回放池 D_1 ∪ … ∪ D_t)  // 外部模型只供上下文，不混隐态</div>
                  <p>更强的外部模型（如 <code>R2T2</code>、<code>MiniCPM-V-35B</code>）或确定性渲染摘要都可以为同一个冻结原模型 <code>M_0</code> 生成特权上下文，但仍须过确定性核验；每轮都连同历史回放从 <code>M_0</code> 重新拟合，不叠写旧补丁，终审留出集始终严格隔离外部与真人样本。</p>
                </div>
              </div>
            </div>
          </div>

          <div role="tabpanel" id="rpanel-2" aria-labelledby="rtab-2" hidden="until-found">
            <div class="panel-body">
              <div class="math-cards">
                <div class="math-box">
                  <h3>1. 正交投影线性折叠与闭式岭回归</h3>
                  <div class="eq-block">μ̂ = x̄ / ‖x̄‖,   P = I - μ̂ μ̂ᵀ<br>P(x - x̄) = P x - (x̄ - ‖x̄‖ μ̂) = P x   (减均值变成纯线性)<br>B = (X_cᵀ X_c / N + λ d̄ I)⁻¹ (X_cᵀ Y_c / N)</div>
                  <p>因为 <code>P x̄ ≡ 0</code>，对输入做减均值和正交投影等价于直接乘一个线性矩阵 <code>P</code>，可以原样吸收进权重 <code>up_proj = up - (up·μ̂)μ̂ᵀ</code> 里，推理时不需要额外存均值向量，拟合端和推理端也没有截距误差。</p>
                </div>
                <div class="math-box">
                  <h3>2. 对偶特征分解 SVD 与三类路由门控</h3>
                  <div class="eq-block">F = X_c B ∈ ℝ^(N×H)  →  eigh(F Fᵀ) 取前 r 个奇异方向 V ∈ ℝ^(H×r)<br>X_k · k_const ≈ 1,   X_k · k_route ≈ 𝕀[cls == 1]<br>w_gate = s · (k_route - τ · k_const),  g(x) = SiLU(w_gate·x) / SiLU(s(1-τ))</div>
                  <p>样本数 <code>N</code> 小于隐层维度 <code>H</code> 时，对 <code>N×N</code> 对偶 Gram 矩阵做特征分解就能精确拿到前 <code>r</code> 个输出方向，在 CPU 上只要 1 到 2 秒。路由向量 <code>k_route</code> 同时在触发流（1）、提示词流（0）和常规保护流（2）上拟合，让保护流得分留在阈值 <code>τ</code> 以下，经过高斜率 SiLU 后接近 0。</p>
                </div>
              </div>
            </div>
          </div>

          <div role="tabpanel" id="rpanel-3" aria-labelledby="rtab-3" hidden="until-found">
            <div class="panel-body">
              <div class="math-cards">
                <div class="math-box">
                  <h3>1. 无 <code>post_ffn_norm</code>：原位写入 97 个休眠神经元</h3>
                  <div class="eq-block">FFN(x) = W₂ · (SiLU(W₁ x) ⊙ W₃ x)<br>挑出 score_j = mean(|a_j|)·‖W₂[:,j]‖ 最小的 r+1 = 97 个槽位 ℐ：<br>W₁[ℐ] ← 1·w_gateᵀ,  W₃[ℐ] ← [k_constᵀ; U],  W₂[:,ℐ] ← (γ/s₀)[bias, Dᵀ]</div>
                  <p>把这三块写回原矩阵后，代入 SwiGLU 展开正好等于 <code>γ·g(x)·[(k_const·x)bias + Σ(u_i·x)v_i]</code>：第 0 个槽位负责常偏置，后 <code>r</code> 个槽位负责低秩输出。张量维度不变，推理时没有额外钩子和计算量，单层约 18 秒就能完成写入。</p>
                </div>
                <div class="math-box">
                  <h3>2. 有 <code>post_ffn_norm</code>：归一化球面扭曲与后置绕行</h3>
                  <div class="eq-block">带后置归一化：h_out = h + RMSNorm(FFN(x))<br>前置写入：RMSNorm(FFN(x) + δ) ≠ RMSNorm(FFN(x)) + E(x)  ⇒ ASR KL 暴涨 -1182.5%<br>后置分支：h_out = h + RMSNorm(FFN(x)) + E_l(x)  ⇒ 拟合精度 99.66–99.82%</div>
                  <p><code>RMSNorm</code> 会把向量按模长拉回固定半径的球面，如果在它之前改 FFN 输出，径向缩放会把原本正交的修正方向拧歪，导致分布崩坏。把低秩修正分支挂在 <code>post_ffn_norm</code> 之后的线性残差流上，就能绕开球面缩放，在 36 步内消掉 98.18% 的 KL 差距。</p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Responsive Algorithm Comparison Table -->
    <section class="section" id="compare" aria-label="外环、内层与落地约束一表对照">
      <div class="section-head">
        <h2>外环、内层与落地约束一表对照</h2>
        <p>把整套无梯度闭环拆成三个职责层，窄屏下自动折叠为卡片</p>
      </div>
      <div class="table-card">
        <div tabindex="0" role="region" aria-labelledby="cmp-cap" class="table-wrapper">
          <table class="cmp">
            <caption id="cmp-cap">可核验外环 × 闭式权重内化 × 双通道落地约束对照</caption>
            <thead>
              <tr>
                <th scope="col">环节</th>
                <th scope="col" class="c1">外环：诊断、核验与门控</th>
                <th scope="col" class="c2">内层：激活差与闭式求解</th>
                <th scope="col" class="c3">落地：双通道写入与边界</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">监督与信号</th>
                <td><strong>双外环独立核验</strong>：语音侧用外部 <code>R2T2</code> + 声学规则，视觉侧用 <code>Forma / Three.js</code> 可信渲染真值 <code>z</code>；绝不让模型自评分</td>
                <td><strong>同底座有效差</strong>：确定性记录或外部辅助模型仅提供上游上下文给冻结原模型 <code>M_0</code>，在同一坐标系量出 <code>Δh_l = h_l^T − h_l^S</code>（绝不跨模型减隐态）</td>
                <td>先过 <code>Student FAIL ∧ Teacher PASS</code> 有效差滤网与 20,000 次配对符号翻转（<code>p_Holm ≤ 0.05</code>），连教师也失败的硬弱项直接隔离</td>
              </tr>
              <tr>
                <th scope="row">计算方式与耗时</th>
                <td><strong>轻调度与校验</strong>：20% 均匀探索 + 80% 弱项加权（上限 3.0×），每轮只挑最薄弱的题型验证</td>
                <td><strong>零反向传播闭式解</strong>：正交投影 <code>P</code> + 一步岭回归 + <code>N×N</code> 对偶 SVD，CPU 上 1 到 2 秒算出低秩因子</td>
                <td>无 <code>post_ffn_norm</code> 层原位写入单层约 18 秒，不用迭代训练，也没有 GPU 显存峰值压力</td>
              </tr>
              <tr>
                <th scope="row">权重写入位置</th>
                <td>不直接修改模型参数，只负责把核验真值和历史回放池传给内层求解器</td>
                <td>算出每个目标层的低秩投影因子 <code>(Up, Down, bias)</code>、路由向量 <code>k_route</code> 和缩放强度 <code>γ</code></td>
                <td>无 <code>post_ffn_norm</code>（如 <code>DepthDecoder L0</code>）原位覆写 97/2816 个休眠槽；有（24 层语言主干）则挂在归一化后的残差分支</td>
              </tr>
              <tr>
                <th scope="row">防退步与防遗忘</th>
                <td>通过外部核验的自产语音允许受控回流，但终审留出集严格隔离外部合成与真人语音，并叠加语音交换/静音与 3D 单属性/180° 反事实</td>
                <td>三类路由门控（<code>s=14, τ=0.50</code>）把常规保护流压到接近 0；每轮都从 <code>M_0</code> 重拟，不叠写旧补丁</td>
                <td>验证集 KL 线搜索自动决定缩放强度 <code>γ</code>；在无增益层或原始特征缺少可预测信号时自动选 <code>γ = 0</code> 放弃写入</td>
              </tr>
              <tr>
                <th scope="row">本机实测结果</th>
                <td>独立核验与反事实门控可稳定拦住无效上下文（例如强噪声下 <code>p ≥ 0.83</code> 直接止步，不进入写入）</td>
                <td>保护流 95 分位路由得分仅 <code>0.24</code>（远低于阈值 <code>0.50</code>），定向改动不会扩散到常规说话</td>
                <td><code>DepthDecoder L0</code> 原位写入将 KL12 从 <code>0.1617</code> 降到 <code>0.0946</code>（<code>-41.50%</code>，0 额外 FLOPs）；24 层主干后置分支 36 步消掉 <code>98.18%</code> KL 差距</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <footer class="wrap">
    <span>omni-rs · 无梯度自改进 3D 讲解动画（Forma 0.4.6 水密模型 + Three.js + Breeze-TTS-2 本地语音）</span>
    <nav aria-label="仓库文档">
      <a href="adr/0010-dual-verifiable-outer-loop-and-verified-gap-filter.md"><span>双外环与有效差滤网决策</span>${SVG.ext}</a>
      <a href="looplfm3-customization-cookbook.md"><span>离线闭式拟合手册</span>${SVG.ext}</a>
      <a href="chinese-speech-rsi.md"><span>中文语音自改进文档</span>${SVG.ext}</a>
      <a href="../GLOSSARY.md"><span>术语表</span>${SVG.ext}</a>
    </nav>
  </footer>

  <!-- Embedded Watertight Forma 0.4.6 CAD Geometry Kit + Nested Neural Architecture + Balanced Breeze-TTS-2 Audio (Base64) -->
  <script id="forma-kit-b64" type="application/octet-stream">${glbBase64}</script>
  <script id="forma-nested-b64" type="application/octet-stream">${nestedGlbBase64}</script>
  <script id="narration-cues-json" type="application/json">${JSON.stringify(narrationMeta)}</script>
${audioTagsHtml}

  <script type="module">
    import * as THREE from "three";
    import { OrbitControls } from "three/addons/controls/OrbitControls.js";
    import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
    import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

    // =========================================================================
    // 1. REAL REPO DATA & CHAPTER DEFINITIONS (6 Unified Zero-Backprop Chapters)
    // =========================================================================
    const GAMMA_CURVE = [
      { g: 0.00, kl: 0.16167, drop: "0.00%",   x: -1.75, y: 1.62, note: "原基线" },
      { g: 0.25, kl: 0.14478, drop: "-10.45%", x: -1.31, y: 1.45, note: "轻度偏移" },
      { g: 0.50, kl: 0.12622, drop: "-21.93%", x: -0.88, y: 1.26, note: "稳步下降" },
      { g: 0.75, kl: 0.11170, drop: "-30.91%", x: -0.44, y: 1.12, note: "持续下降" },
      { g: 1.00, kl: 0.10152, drop: "-37.21%", x:  0.00, y: 1.02, note: "接近谷底" },
      { g: 1.25, kl: 0.09577, drop: "-40.76%", x:  0.44, y: 0.96, note: "低 KL" },
      { g: 1.50, kl: 0.09458, drop: "-41.50%", x:  0.88, y: 0.95, note: "L0 最优" },
      { g: 2.00, kl: 0.10597, drop: "-34.45%", x:  1.75, y: 1.06, note: "过冲反弹" },
    ];

    const CHAPTERS = [
      {
        id: 0, act: 1, dur: 12.0,
        kicker: "外环 · 双模态核验与有效差滤网",
        anchor: "双外环 · 语音 & 脚本视觉",
        title: "双外环独立核验、有效差滤网与双模态反事实",
        lead: "模型只输出语音（TTS）与文本，没有像素图像生成器。外环按真实输出建成语音双向环和 Forma/Three.js 脚本视觉环，并通过「学生失败 ∧ 教师通过」滤网把连教师也做错的红柱隔离在求解器外，杜绝弱项越算越弱。",
        cam: { pos: [0.8, 4.9, 8.8], target: [0.0, 1.15, 0.0] },
        beats: [
          { t0: 0.00, t1: 0.28, name: "有界弱项采样（3.0× 上限 + 20% 探索）", formula: 'w_f = <span class="c-amber">min(3.0</span>, 1 + 2·(<span class="c-red">errors_f</span>+1)/(checks_f+2)),  <span class="c-cyan">20% 探索</span>', caption: "4×4 题型柱阵按历史失败率升高并被琥珀平面截断在 3.0×，青色探索球持续覆盖常规题型防止练新忘旧。" },
          { t0: 0.28, t1: 0.56, name: "有效差滤网：隔离教师也失败的硬弱项", formula: '<span class="c-green">放行：Student FAIL ∧ Teacher PASS</span>  |  <span class="c-red">隔离：Teacher FAIL</span>', caption: "绿色滤网只放行冻结教师配脚手架能做对的样本；连教师也失败的硬弱项留在红色隔离区，绝不硬塞进闭式求解器。" },
          { t0: 0.56, t1: 0.80, name: "双模态确定性反事实对照", formula: '语音：<span class="c-teal">静音替换 / 内容交换</span>  |  脚本视觉：<span class="c-blue">Forma 单属性扰动 + 180°</span>', caption: "右侧可切换查看两套确定性反事实：语音波形的静音/内容交换（R2T2 核验）与 Forma/Three.js 3D 场景的单属性扰动与视角翻转。" },
          { t0: 0.80, t1: 1.00, name: "受控回流与外部留出终审严格隔离", formula: '<span class="c-green">外部核验通过</span> ⇒ 受控回放池  ∥  <span class="c-amber">终审留出集仅限外部与真人</span>', caption: "通过独立核验的自产语音与渲染图可回流给对应输入侧，但最终晋级终审集始终严格隔离外部与真人样本。" },
        ],
      },
      {
        id: 1, act: 2, dur: 11.5,
        kicker: "内层 · 外部辅助脚手架与激活差",
        anchor: "同底座前向 · 外部模型只供上下文",
        title: "外部辅助脚手架、显著性预检与逐层激活差",
        lead: "冻结原模型 M₀ 的教师上下文既可以来自确定性执行记录，也可以由更强的外部模型（如 R2T2、MiniCPM-V-35B）提供——但绝不跨模型相减隐状态，且外部辅助后的输出仍须过确定性核验与 20,000 次符号翻转检验。",
        cam: { pos: [0.6, 4.0, 8.8], target: [0.0, 1.15, 0.0] },
        beats: [
          { t0: 0.00, t1: 0.38, name: "外部辅助上下文 + 20,000 次符号翻转预检", formula: 'p = (1 + Σ 𝕀[mean(<span class="c-amber">s_k ⊙ Δ</span>) ≥ Δ̄]) / 20001,   <span class="c-green">p_Holm ≤ 0.05</span>', caption: "无论脚手架来自确定性摘要还是外部强模型，都必须先过确定性核验与两万次符号翻转检验；无效提示（p ≥ 0.83）直接挡回。" },
          { t0: 0.38, t1: 0.66, name: "同底座前向与末尾 3 token 对齐", formula: 'stream_S[P_S − 3 : T_S] <span class="c-cyan">⟷</span> stream_T[P_T − 3 : T_T]  (同底座 M₀)', caption: "外部模型只把结果写进上下文，跑前向的仍是同一个冻结 M₀，确保特征坐标系一致；按对话末尾 3 个 token 对齐两边生成流。" },
          { t0: 0.66, t1: 1.00, name: "同一坐标系采样逐层激活差 Δh_l", formula: '<span class="c-cyan">Δh_l</span> = <span class="c-blue">h_l^Teacher(M₀)</span> − h_l^Student(M_t)   (零梯度)', caption: "在同一坐标系内直接量出逐层激活差 Δh_l；若裸学生原始输入缺少可预测信号，后续验证集线搜索会自动置零放弃。" },
        ],
      },
      {
        id: 2, act: 2, dur: 12.0,
        kicker: "内层 · 闭式低秩求解",
        anchor: "正交投影 P · 岭回归 · 对偶 SVD",
        title: "正交投影线性折叠与闭式降秩求解",
        lead: "这里不需要多轮迭代梯度：先沿着输入均值方向 μ̂ 投到正交超平面 P 上，因为 P·x̄ = 0，减均值变成了纯线性操作，能直接吸收进权重；再一步解出岭回归，最后用对偶 Gram 特征分解把结果压进前 r 个奇异方向。",
        cam: { pos: [4.8, 3.8, 6.8], target: [0.0, 0.6, 0.0] },
        beats: [
          { t0: 0.00, t1: 0.28, name: "构造与均值垂直的正交超平面 P", formula: 'μ̂ = x̄ / ‖x̄‖,   <span class="c-blue">P = I − μ̂ μ̂ᵀ</span>', caption: "在隐空间原点展开一块和输入均值向量 μ̂ 严格垂直的钴蓝圆盘超平面 P。" },
          { t0: 0.28, t1: 0.54, name: "正交坍缩：把减均值折成纯线性", formula: '<span class="c-cyan">X_c = P(X − x̄) = P X</span>   (因 <span class="c-amber">P·x̄ ≡ 0</span>，可直接并进权重)', caption: "所有输入激活沿 μ̂ 方向垂直落到平面 P 上，均值向量 x̄ 缩回原点 0，推理时不再需要单独减去均值。" },
          { t0: 0.54, t1: 0.76, name: "一步闭式岭回归（CPU 约 1.5 秒）", formula: 'B = (X_cᵀ X_c / N + <span class="c-amber">λ d̄ I</span>)⁻¹ (X_cᵀ Y_c / N)   (无迭代)', caption: "中央晶棱一步解出线性映射 B。拖动右侧 λ 滑块可以看到正则增强时映射幅度如何收紧。" },
          { t0: 0.76, t1: 1.00, name: "对偶 SVD 压缩成前 r 维低秩因子", formula: 'X_c B <span class="c-amber">──Top-r SVD──▶</span> V ∈ ℝ^(H×r),   <span class="c-green">Up = Pᵀ(BVΣ⁻¹)ᵀ</span>, Down = (VΣ)ᵀ', caption: "输出向量云被压进由奇异向量 v₁、v₂ 张成的金色低秩圆盘里，滤掉正交方向的噪声，得到紧凑的低秩权重因子。" },
        ],
      },
      {
        id: 3, act: 2, dur: 11.0,
        kicker: "内层 · 定向门控保护",
        anchor: "三类路由 · SiLU 门控",
        title: "三类路由超平面与高斜率 SiLU 门控",
        lead: "直接把修正量加到所有输入上，修好目标弱项时容易伤到正常输出。我们在激活空间里把样本分成三类，拟合出路由法向量 k_route 与阈值 τ，再用高斜率 SiLU 门控把常规保护流压到接近 0，只在目标触发流打开修正。",
        cam: { pos: [2.8, 3.6, 8.9], target: [0.3, 0.95, 0.0] },
        beats: [
          { t0: 0.00, t1: 0.34, name: "在激活空间里区分三类样本", formula: '<span class="c-green">类别 1 触发流 (目标=1)</span>  vs  类别 0 提示流 (0) &amp; <span class="c-blue">类别 2 保护流 (0)</span>', caption: "需要修正的触发流（翠绿）、提示词流（银灰）和需要保持原样的常规保护流（天蓝）分居两侧，由此拟合常键 k_const 和路由法向量 k_route。" },
          { t0: 0.34, t1: 0.66, name: "用阈值超平面切开触发区与保护区", formula: 'w_gate = <span class="c-amber">s</span> · (k_route − <span class="c-red">τ</span> · k_const)   (逗号停顿修复: s=14, τ=0.50)', caption: "琥珀切割平面停在阈值 τ 处。实测常规有声保护流的 95 分位得分只有 0.24，稳稳留在阈值下方。" },
          { t0: 0.66, t1: 1.00, name: "经高斜率 SiLU 门控输出开关值", formula: 'g(x) = SiLU(w_gate·x) / SiLU(s(1 − τ)) ⇒ <span class="c-blue">保护流 ≈ 0</span>, <span class="c-green">触发流 → 1</span>', caption: "右侧实体 SiLU 曲带展示非线性开关效果：调大斜率 s 或移动阈值 τ，门壁立刻变陡，保护流响应被压近 0。" },
        ],
      },
      {
        id: 4, act: 2, dur: 13.0,
        kicker: "落地 · 双通道写入分岔",
        anchor: "原位 97 槽位 · post_ffn_norm 绕行",
        title: "双通道写入分岔：原位 97 神经元 vs 归一化球面绕行",
        lead: "权重能不能零开销直接写回原矩阵，取决于这一层有没有 post_ffn_norm。没有它时，直接覆盖 2816 个神经元里最不活跃的 97 个槽位，推理零额外计算；有它时，RMSNorm 球面缩放会让前置写入的 KL 暴涨 -1182.5%，必须把低秩分支挂在归一化之后绕行。",
        cam: { pos: [0.3, 3.6, 10.6], target: [0.2, 1.35, 0.0] },
        beats: [
          { t0: 0.00, t1: 0.26, name: "通道 A：扫描 2816 个神经元活性", formula: 'score_j = mean(|a_j|) · ‖W₂[:, j]‖₂  ⇒  挑最不活跃的 <span class="c-green">r + 1 = 97</span> 个槽位', caption: "在没有 post_ffn_norm 的 DepthDecoder 第 0 层，扫描 W₁、W₃、W₂ 矩阵，找出并抽出最休眠的 97 个（3.4%）神经元条。" },
          { t0: 0.26, t1: 0.52, name: "原位嵌入 SwiGLU 并搜索缩放强度 γ", formula: 'W₁[ℐ] ← <span class="c-amber">w_gate</span>, W₃[ℐ] ← <span class="c-cyan">[k; U]</span>, W₂[:,ℐ] ← <span class="c-green">(γ/s₀)[b, Dᵀ]</span> ⇒ 0 FLOPs', caption: "新权重齐平写回原矩阵，张量维度不变。下方实测 KL12 曲线在 γ = 1.50 落到谷底 0.0946（降 41.50%），而第 1、2 层没有收益会自动选 γ = 0。" },
          { t0: 0.52, t1: 0.78, name: "通道 B：post_ffn_norm 球面扭曲前置写入", formula: 'h + <span class="c-red">RMSNorm</span>(FFN(x) + δ) 径向缩放扭曲 ⇒ ASR KL <span class="c-red">暴涨 -1182.5%</span>', caption: "24 层语言主干末尾带 post_ffn_norm：半透明红色 RMSNorm 球面会把前置修正向量沿径向拉歪，破坏原有分布。" },
          { t0: 0.78, t1: 1.00, name: "挂在归一化后的线性残差分支绕行", formula: 'h_out = h + RMSNorm(FFN(x)) + <span class="c-amber">E_l(x)</span> ⇒ <span class="c-green">消 98.18% KL · 93.5% F0</span>', caption: "金色后置低秩分支从球面外侧绕过，线性叠加在归一化后的残差流上，36 步内把 KL 差距消掉 98.18%。" },
        ],
      },
      {
        id: 5, act: 3, dur: 18.0,
        kicker: "完整闭环 · 双外环无反向传播架构",
        anchor: "LFM3-Omni-2B · 双外环闭环",
        title: "完整模型架构：语音与脚本双外环 × 无梯度闭式内化",
        lead: "全图采用纯直角折线平面布线（零弧线、零交叉、零穿模），逐拍自动拉近镜头特写并淡化非讲解模块：从右侧双输出核验、有效差红槽隔离、左路三通道回流与外部脚手架，到双主干同坐标系采样、累计回放闭式求解、原位 97 槽与绕红带双写回，最后拉回全局留出终审闭环。",
        cam: { pos: [0.10, 12.2, 20.2], target: [-1.15, 1.15, 0.35] },
        beats: [
          {
            t0: 0.00, t1: 0.15,
            name: "右侧双输出直连双核验器（TTS + txt）",
            formula: 'txt → <span class="c-blue">Forma/Three.js 渲染真值 z</span>  |  TTS (24 kHz) → <span class="c-teal">外部 R2T2 + 声学核验</span>',
            caption: "右侧展示 LFM3-Omni 的真实输出边界：没有图像生成器，只有文本头与 12 码本声学解码器（24 kHz TTS），分别沿两条直线进入脚本渲染核验器（Forma/Three.js + 真值 z）与外部语音识别核验器（R2T2 + 声学规则）。",
            cam: { pos: [4.65, 6.9, 8.8], target: [3.90, 1.35, -1.25] },
            anchor: [4.35, 1.48, -1.35], side: "left", accent: "#14b8a6",
            path: "LM Head (txt) ──► 脚本渲染核验器 (z)  |  LiquidCodec (TTS) ──► 外部 R2T2 核验器",
            bullets: [
              "无像素图像生成器：视觉环靠文本输出 Forma/Three.js 脚本经可信渲染器出图并附带精确真值 z",
              "语音环由外部 R2T2 做内容交换与静音替换反事实；脚本环做单属性扰动与 180° 视角翻转反事实"
            ],
            focusParts: ["st_lm_head", "st_dd_l0", "st_dd_l12", "st_liquid_codec", "st_head_bus", "out_verifier_speech", "out_verifier_script", "out_bus_speech", "out_bus_script"],
            shellParts: ["st_dd_l0"],
            tagIds: [5, 4],
          },
          {
            t0: 0.15, t1: 0.30,
            name: "有效差闸门分流：放行可学、红槽隔离硬弱项",
            formula: '<span class="c-green">Student FAIL ∧ Teacher PASS (p_Holm ≤ 0.05) → 回放池</span>  |  <span class="c-red">Teacher FAIL → 红槽</span>',
            caption: "两条并行核验结果汇聚到绿色有效差闸门：仅放行「学生失败 ∧ 冻结教师+脚手架通过」且过 p_Holm ≤ 0.05 的样本；连教师也失败的硬弱项沿北向折线直接分流进后方红色隔离槽，绝不塞进内层闭式求解。",
            cam: { pos: [2.15, 7.0, 5.2], target: [1.95, 1.35, -3.35] },
            anchor: [1.35, 1.52, -3.55], side: "left", accent: "#10b981",
            path: "双核验并行汇入 ──► 绿色有效差闸门 ──► 有效差入回放池 / Teacher FAIL 直入北侧红槽",
            bullets: [
              "语音与脚本核验器各自独立直入闸门，互不串联也不自评分",
              "硬弱项隔离在红槽内，避免把教师也做错的目标硬塞进闭式 L2 回归导致越改越弱"
            ],
            focusParts: ["out_holdout_gate", "out_quarantine", "out_quarantine_pipe", "out_verifier_script", "out_verifier_speech", "out_bus_script", "out_bus_speech", "out_loop_core"],
            shellParts: [],
            tagIds: [6, 5],
          },
          {
            t0: 0.30, t1: 0.45,
            name: "左路三通道无交叉回流与外部辅助脚手架",
            formula: 'w_f ≤ <span class="c-amber">3.0×</span> + 20% 探索  |  <span class="c-blue">外部强模型只供上下文给同一冻结 M₀（不混隐态）</span>',
            caption: "弱项规划器按历史错误率拉高采样权重（上限 3.0×，保留 20% 均匀探索），通过左侧三条互不交叉折线分别回送视觉输入、听觉输入与冻结原模型 M₀；最前侧靛蓝模块可接入外部强模型，只提供上下文，绝不混用隐状态。",
            cam: { pos: [-7.55, 8.8, 10.6], target: [-5.45, 1.32, 0.95] },
            anchor: [-5.75, 1.44, 2.35], side: "right", accent: "#60a5fa",
            path: "弱项规划器 ──► 三条嵌套左路折线 (X = -5.75 / -6.58 / -7.12) ──► 视觉 / 听觉 / 冻结 M₀",
            bullets: [
              "三条回流线按单调通道严格分层嵌套，全程零交叉：渲染图入视觉、核验语音入听觉、真值入教师口",
              "最前侧靛蓝模块可接入 R2T2 或 MiniCPM-V-35B 生成特权上下文，但前向仍跑同一冻结 M₀ 保证同坐标系"
            ],
            focusParts: ["out_planner", "out_bus_script", "out_bus_speech", "out_to_harness", "st_vision_text", "st_audio_enc", "st_input_bus", "tc_harness_in", "tc_ext_harness", "tc_ext_pipe"],
            shellParts: [],
            tagIds: [0, 2],
          },
          {
            t0: 0.45, t1: 0.60,
            name: "双主干并行前向与逐层同坐标系激活差",
            formula: '<span class="c-cyan">Δh_l = h_l^T(M₀+上下文) − h_l^S(M_t)</span>  ·  末尾 3 位置对齐  ·  <span class="c-green">0 反向传播</span>',
            caption: "中排裸学生 M_t 与前排带上下文冻结教师 M₀ 在同一坐标系并行前向；学生侧逐层采样线跨过前缘上方、教师侧从后沿直出，汇入青蓝上下双轨进入求解器，按末尾 3 个位置对齐算出激活差 Δh_l = h_l^T − h_l^S。",
            cam: { pos: [0.15, 8.2, 12.2], target: [0.35, 1.45, 1.95] },
            anchor: [-2.00, 1.65, 2.25], side: "right", accent: "#22d3ee",
            path: "学生 L4/L8/L12 + DD ──► 青色上轨 h_l^S  |  教师 M₀ 同层 ──► 蓝色下轨 h_l^T ──► 求解器",
            bullets: [
              "学生侧采样线沿 Z = 2.28 直角跨过红带与琥珀分支上方后垂落，彻底避免穿模",
              "只做单次前向采样并在同一冻结底座坐标系下相减，全程不建计算图、不求梯度"
            ],
            focusParts: ["st_lm_full_attn", "st_lm_swa", "st_lm_conv", "st_residual_spine", "st_dd_l12", "tc_lm_layers", "tc_dd_layers", "tc_spine", "br_regap_student", "br_regap_teacher", "br_rekey_solver"],
            shellParts: ["st_post_ffn_norm", "st_rekey_bank"],
            tagIds: [1, 2, 3],
          },
          {
            t0: 0.60, t1: 0.74,
            name: "累计回放外环汇入与前景闭式求解器",
            formula: 'P = I − μ̂μ̂ᵀ → 岭回归 <span class="c-amber">B</span> → 对偶 <span class="c-amber">SVD (r 秩)</span> → 路由 <span class="c-cyan">k_route</span> (保护流 0.24 < 0.50)',
            caption: "后排累计核验回放池沿右侧外围无交叉折线直通前景琥珀求解器，与常规保护流合并后每轮从 M₀ 全量重拟；CPU 约 1.5 秒一步完成正交投影 P、闭式岭回归、对偶 SVD 降秩及三类路由门控（保护流 95 分位 0.24 < 0.50）。",
            cam: { pos: [1.10, 9.0, 13.4], target: [0.25, 1.30, 1.10] },
            anchor: [0.65, 1.55, 2.50], side: "left", accent: "#f59e0b",
            path: "累计回放池 ──► 右侧外围折线 (X = +6.35, Y = -2.50) ──► 求解器右中口 (每轮从 M₀ 重拟)",
            bullets: [
              "天蓝回放折线绕过红槽与右端核验器，从上下 DD 采样轨之间无交叉直入求解器",
              "每轮基于累计已核验样本从原模型 M₀ 一步闭式重拟（约 1.5s），不叠写旧补丁也不耗尽休眠槽"
            ],
            focusParts: ["out_replay_pool", "out_replay_to_rekey", "br_rekey_solver", "br_regap_student", "br_regap_teacher"],
            shellParts: ["br_rekey_solver"],
            tagIds: [3, 7],
          },
          {
            t0: 0.74, t1: 0.88,
            name: "双通道零梯度写回：原位 97 槽 vs 绕红带后置分支",
            formula: '无 norm：<span class="c-green">DD L0 原位 97/2816 (0 FLOPs, KL -41.5%)</span>  |  有：<span class="c-amber">绕红带后置分支 (-98.18% KL)</span>',
            caption: "低秩权重沿两条零梯度通道落地：绿线进入无 post_ffn_norm 的 DepthDecoder 第 0 层，把 97/2816 休眠槽原位写回（0 FLOPs，γ=1.50 降 KL12 41.50%）；琥珀直线绕开导致 -1182.5% 扭曲的红带，挂入 24 层主干后置分支（36 步消 98.18% KL）。",
            cam: { pos: [1.15, 6.4, 9.2], target: [0.55, 1.35, 1.45] },
            anchor: [2.15, 1.44, 1.48], side: "left", accent: "#34d399",
            path: "求解器 ──┬── 绿折线 ──► DD L0 透视槽位 (97/2816 原位)  |  └── 琥珀直线 ──► 24L 红带外侧后置分支",
            bullets: [
              "已将 DepthDecoder L0 外壳增强透视：可直接看清绿色 97 神经元卡槽齐平嵌入原 SwiGLU 矩阵",
              "24 层语言主干前侧的半透明红带 post_ffn_norm 会径向拧歪前置写入（-1182.5%），改挂后置线性分支绕开"
            ],
            focusParts: ["br_rekey_solver", "br_write_inplace", "st_dd_l0", "st_dd_inplace_slot", "br_write_rekeybank", "st_rekey_bank", "st_post_ffn_norm"],
            shellParts: ["st_dd_l0", "st_post_ffn_norm"],
            tagIds: [1, 4, 3],
          },
          {
            t0: 0.88, t1: 1.00,
            name: "独立外部留出终审、晋级闭环与全局总览",
            formula: '拆掉教师上下文 → <span class="c-green">外部/真人留出 + 双模态反事实裸测</span> → 晋级 M_{t+1} → 回流下一轮',
            caption: "拉回全局总览：写回完成后拆掉教师上下文，在严格隔离的外部与真人留出集及双模态反事实上裸测候选模型；确认有效提升且常规保护流无退步才晋级为 M_{t+1}，将新核验语音与渲染图送回外环开启下一轮。",
            cam: { pos: [0.10, 12.2, 20.2], target: [-1.15, 1.15, 0.35] },
            anchor: [1.35, 1.62, -2.85], side: "bottom-left", accent: "#38bdf8",
            path: "裸测候选模型 (独立外部/真人留出集) ──► 通过验收晋级 M_{t+1} ──► 语音 & 渲染图受控回流外环",
            bullets: [
              "最终晋级留出集始终严格隔离为外部与真人样本，防止自产语料分布漂移掩盖退化",
              "全图 38 部件与 27 条平面折线零交叉、零穿模，每轮从冻结 M₀ 闭式重拟形成稳态双闭环"
            ],
            focusParts: null,
            shellParts: ["st_post_ffn_norm"],
            tagIds: [0, 1, 2, 3, 4, 5, 6, 7],
          },
        ],
      },
    ];

    // =========================================================================
    // 2. THREE.JS CINEMA ENGINE + FORMA CAD KIT LOADER
    // =========================================================================
    const canvas = document.getElementById("algo-canvas");
    const stageWrap = document.getElementById("stage-wrap");
    const labelLayer = document.getElementById("label-layer");
    const loadingMask = document.getElementById("loading-mask");
    const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const scene = new THREE.Scene();
    scene.fog = new THREE.Fog("#0d131c", 18, 42);

    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.55;

    const camera = new THREE.PerspectiveCamera(38, 16 / 10, 0.1, 100);
    camera.position.set(...CHAPTERS[0].cam.pos);

    const controls = new OrbitControls(camera, canvas);
    controls.target.set(...CHAPTERS[0].cam.target);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 3.2;
    controls.maxDistance = 20.0;
    controls.update();

    // Crisp Cinema Lighting
    scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.72));
    const keyLight = new THREE.DirectionalLight(0xfffaf0, 1.65);
    keyLight.position.set(7.5, 11.5, 9.0);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.bias = -0.0005;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.85);
    rimLight.position.set(-8, 6, -7);
    scene.add(rimLight);

    // Subtle dark mathematical floor grid
    const floorGrid = new THREE.GridHelper(22, 22, 0x26374d, 0x162130);
    floorGrid.position.y = -0.02;
    floorGrid.material.opacity = 0.75;
    floorGrid.material.transparent = true;
    scene.add(floorGrid);

    // Forma Geometry Cache & Nested Architecture Scene (loaded from embedded Base64 GLBs)
    const KIT = {};
    let NESTED_SCENE = null;
    const NESTED_PARTS = new Map();
    const UP = new THREE.Vector3(0, 1, 0);

    function makeMat(hex, opts = {}) {
      return new THREE.MeshStandardMaterial({
        color: hex,
        metalness: opts.metal ?? 0.25,
        roughness: opts.rough ?? 0.32,
        emissive: opts.emissive ?? 0x000000,
        emissiveIntensity: opts.emInt ?? 0.0,
        transparent: Boolean(opts.alpha !== undefined && opts.alpha < 1),
        opacity: opts.alpha ?? 1.0,
        depthWrite: opts.depthWrite ?? (opts.alpha === undefined || opts.alpha >= 0.99),
        side: opts.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
      });
    }

    function spawn(kitName, hex, opts = {}) {
      const geo = KIT[kitName];
      const m = new THREE.Mesh(geo, makeMat(hex, opts));
      m.castShadow = opts.alpha === undefined || opts.alpha > 0.7;
      m.receiveShadow = true;
      return m;
    }

    // Precision Forma 3D Vector Arrow (beveled shaft + cone head from KIT)
    function makeArrow(hex, opts = {}) {
      const g = new THREE.Group();
      const mat = makeMat(hex, { emissive: hex, emInt: opts.emInt ?? 0.25, metal: 0.22, roughness: 0.28, alpha: opts.alpha });
      const shaft = new THREE.Mesh(KIT.vec_shaft, mat);
      const head = new THREE.Mesh(KIT.vec_head, mat);
      g.add(shaft, head);
      g.userData = { shaft, head, mat, radiusScale: opts.radius ?? 1.0 };
      return g;
    }

    const _vDir = new THREE.Vector3();
    const _vQ = new THREE.Quaternion();
    function setArrow(arrow, from, to) {
      _vDir.subVectors(to, from);
      const len = _vDir.length();
      if (len < 0.02) {
        arrow.visible = false;
        return;
      }
      arrow.visible = true;
      arrow.position.copy(from);
      _vDir.divideScalar(len);
      _vQ.setFromUnitVectors(UP, _vDir);
      arrow.quaternion.copy(_vQ);
      const r = arrow.userData.radiusScale;
      const headLen = Math.min(0.30 * r, len * 0.42);
      const shaftLen = Math.max(0.001, len - headLen);
      arrow.userData.shaft.scale.set(r, shaftLen, r);
      arrow.userData.head.scale.set(r, headLen / 0.30, r);
      arrow.userData.head.position.set(0, shaftLen, 0);
    }

    // Reusable 3D dashed line helper
    function makeLine(hex, opacity = 0.55) {
      const geo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 1, 0)]);
      const mat = new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity });
      return new THREE.Line(geo, mat);
    }
    function setLine(line, a, b) {
      const pos = line.geometry.attributes.position;
      pos.setXYZ(0, a.x, a.y, a.z);
      pos.setXYZ(1, b.x, b.y, b.z);
      pos.needsUpdate = true;
    }

    // Smooth ease helpers
    const clamp01 = (x) => Math.max(0, Math.min(1, x));
    const smoothstep = (e0, e1, x) => {
      const t = clamp01((x - e0) / (e1 - e0));
      return t * t * (3 - 2 * t);
    };

    // =========================================================================
    // 3. INTERACTIVE LAB PARAMETERS (Live-Mutating the 3D Math!)
    // =========================================================================
    const LAB = {
      outerLoop: "speech",  // "speech" (TTS<->ASR counterfactuals) | "script" (Forma/Three.js visual counterfactuals)
      ridgeLambda: 1,       // ridge lambda index: 0..3 -> [0.03, 0.3, 3.0, 30.0]
      svdRank: 1,           // 0: r=16, 1: r=48, 2: r=96
      routeSlope: 14.0,     // SiLU route slope (4..18)
      routeTau: 0.50,       // Route threshold (0.20..0.75)
      forkMode: "auto",     // "auto" | "inplace" | "sandwich"
      gammaIdx: 6,          // index into GAMMA_CURVE (default 6 -> gamma=1.50 optimal!)
      archTarget: "both",   // "both" | "inplace" | "rekeybank"
      archFollow: true,     // true: per-beat close-up zoom + spotlight translucency | false: fixed overview
      outerRound: 2,        // outer round 1..3 (shows cumulative replay refit from M_0)
    };

    // =========================================================================
    // 4. FLOATING 3D MATH TAGS MANAGER
    // =========================================================================
    let activeTags = [];
    function setSceneTags(specs) {
      labelLayer.innerHTML = "";
      activeTags = specs.map((s) => {
        const el = document.createElement("div");
        el.className = "math-tag";
        el.style.setProperty("--tag-c", s.color || "#22d3ee");
        el.textContent = s.text;
        labelLayer.appendChild(el);
        return { el, pos: new THREE.Vector3(...(s.pos || [0, 0, 0])), visible: true };
      });
    }

    // =========================================================================
    // 5. BUILD ALL 7 MATHEMATICAL 3D CHAPTER SCENES (using ONLY Forma CAD solids)
    // =========================================================================
    const chapterRoots = [];
    const chapterUpdaters = [];

    function buildAllChapters() {
      // -----------------------------------------------------------------------
      // CHAPTER 0: Dual Verifiable Outer Loops + Verified-Gap Filter (Student FAIL & Teacher PASS)
      //   Left: Weakness bars + 3.0x cap + Verified-Gap Filter (emerald pass vs crimson quarantine)
      //   Right: Interactive toggle between Speech Counterfactual (swap/silence) & Script 3D Counterfactual (Forma/Three.js)
      // -----------------------------------------------------------------------
      {
        const g = new THREE.Group();
        scene.add(g);
        chapterRoots.push(g);

        // Left: 4x4 weakness families (some are Verified Gaps [Student FAIL & Teacher PASS], 2 are Quarantined [Teacher FAIL])
        const errRates = [
          0.12, 0.86, 0.18, 0.25,
          0.74, 0.20, 0.94, 0.15,
          0.14, 0.68, 0.22, 0.30,
          0.26, 0.16, 0.84, 0.10,
        ];
        // Indices 6 and 14 are Quarantined Weaknesses (even Teacher+Harness fails -> held back in crimson!)
        // Indices 1, 4, 9 are Verified Gaps (Student FAIL & Teacher PASS -> turn emerald after Verified-Gap filter!)
        const quarantinedSet = new Set([6, 14]);
        const verifiedGapSet = new Set([1, 4, 9]);
        const bars = [];
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < 4; c++) {
            const idx = r * 4 + c;
            const err = errRates[idx];
            const isHard = err > 0.6;
            const isQuar = quarantinedSet.has(idx);
            const isGap = verifiedGapSet.has(idx);
            const b = spawn("bar_unit", isHard ? 0xf43f5e : 0x14b8a6, {
              emissive: isHard ? 0x6b0f22 : 0x063b35,
              emInt: 0.32,
            });
            b.position.set(-3.35 + c * 0.72, 0, -1.08 + r * 0.72);
            g.add(b);
            bars.push({
              mesh: b, err, isHard, isQuar, isGap,
              baseX: b.position.x, baseZ: b.position.z,
              rawH: 1.0 + 2.55 * err, cappedH: Math.min(2.15, 1.0 + 2.55 * err),
            });
          }
        }

        // 3.0x Clamp Ceiling Plane (amber)
        const capPlane = spawn("matrix_slab", 0xf59e0b, { alpha: 0.26, emissive: 0xb45309, emInt: 0.32, doubleSided: true });
        capPlane.scale.set(3.15, 0.22, 3.15);
        capPlane.position.set(-2.27, 2.18, 0.0);
        g.add(capPlane);

        // Verified-Gap Filter Gate Arch on front-right of left grid (passes Student FAIL & Teacher PASS; blocks Quarantined!)
        const filterArch = spawn("gate_arch", 0x10b981, { emissive: 0x059669, emInt: 0.45, metal: 0.55, rough: 0.26 });
        filterArch.scale.set(0.95, 0.85, 0.85);
        filterArch.position.set(-0.25, 0.0, 0.0);
        filterArch.rotation.y = Math.PI / 2;
        g.add(filterArch);

        // 20% Exploration orbs orbiting low-error bars
        const expOrbs = [0, 2, 11, 15].map((bi) => {
          const orb = spawn("token_orb", 0x22d3ee, { emissive: 0x22d3ee, emInt: 0.85 });
          orb.scale.setScalar(0.82);
          g.add(orb);
          return { orb, targetBar: bars[bi] };
        });

        // Right Sub-Scene A: Speech Bidirectional Counterfactual (Original Waveform -> Swap / Silence Counterfactual + R2T2 Frame)
        const speechGroup = new THREE.Group();
        speechGroup.position.set(2.35, 0.0, 0.0);
        g.add(speechGroup);

        const waveHeights = [0.35, 0.95, 1.35, 0.62, 0.22, 0.80, 1.15, 0.45];
        const origWave = [];
        const cfWave = [];
        for (let i = 0; i < waveHeights.length; i++) {
          const xPos = -1.25 + i * 0.35;
          const bOrig = spawn("bar_unit", i < 4 ? 0x14b8a6 : 0x3b82f6, { emissive: i < 4 ? 0x0f766e : 0x1d4ed8, emInt: 0.35 });
          bOrig.scale.set(0.56, waveHeights[i], 0.56);
          bOrig.position.set(xPos, 0.0, -0.78);
          speechGroup.add(bOrig);
          origWave.push(bOrig);

          // Swapped / silence counterfactual waveform in front (z = +0.78)
          const swapIdx = (i + 4) % waveHeights.length;
          const bCf = spawn("bar_unit", swapIdx < 4 ? 0x14b8a6 : 0x3b82f6, { emissive: 0x065f46, emInt: 0.35 });
          bCf.scale.set(0.56, waveHeights[swapIdx], 0.56);
          bCf.position.set(xPos, 0.0, 0.78);
          speechGroup.add(bCf);
          cfWave.push({ mesh: bCf, hSwap: waveHeights[swapIdx], hOrig: waveHeights[i] });
        }
        const speechRail = spawn("matrix_slab", 0x1e293b, { metal: 0.45, rough: 0.35 });
        speechRail.scale.set(3.2, 0.28, 2.35);
        speechRail.position.set(0.0, 0.02, 0.0);
        speechGroup.add(speechRail);

        // Right Sub-Scene B: Script-Mediated Visual Counterfactual (Forma/Three.js Mini 3D Assembly -> Single-Attribute Perturb + 180° Rotate)
        const scriptGroup = new THREE.Group();
        scriptGroup.position.set(2.35, 0.0, 0.0);
        g.add(scriptGroup);

        function makeFormaMini(perturb) {
          const m = new THREE.Group();
          const base = spawn("matrix_slab", 0x1e293b, { metal: 0.5, rough: 0.32 });
          base.scale.set(1.35, 0.32, 1.35);
          base.position.set(0, 0.04, 0);
          const colA = spawn("bar_unit", perturb ? 0x38bdf8 : 0xf59e0b, { emissive: perturb ? 0x0284c7 : 0xb45309, emInt: 0.35 });
          colA.scale.set(0.72, perturb ? 0.65 : 1.35, 0.72);
          colA.position.set(-0.34, 0.10, -0.18);
          const colB = spawn("bar_unit", 0x3b82f6, { emissive: 0x1d4ed8, emInt: 0.35 });
          colB.scale.set(0.72, perturb ? 1.35 : 0.75, 0.72);
          colB.position.set(0.34, 0.10, 0.22);
          const topHub = spawn("svd_octa", 0x10b981, { emissive: 0x059669, emInt: 0.45 });
          topHub.scale.setScalar(0.38);
          topHub.position.set(perturb ? 0.34 : -0.34, 1.62, perturb ? 0.22 : -0.18);
          m.add(base, colA, colB, topHub);
          return m;
        }
        const scriptOrig = makeFormaMini(false);
        scriptOrig.position.set(-0.62, 0.12, -0.68);
        const scriptCf = makeFormaMini(true);
        scriptCf.position.set(0.62, 0.12, 0.68);
        scriptGroup.add(scriptOrig, scriptCf);

        // Verifier scanner bar sweeping across active right counterfactual pair
        const scanner = spawn("neuron_stripe", 0x10b981, { emissive: 0x10b981, emInt: 0.9, alpha: 0.85 });
        scanner.scale.set(3.2, 0.55, 0.6);
        scanner.position.set(2.35, 2.2, 0.0);
        g.add(scanner);

        const arrowCf = makeArrow(0x14b8a6, { emInt: 0.55 });
        g.add(arrowCf);

        chapterUpdaters.push((u, elapsed) => {
          const grow = smoothstep(0.02, 0.26, u);
          const clampT = smoothstep(0.14, 0.30, u);
          const filterT = smoothstep(0.30, 0.54, u);
          const cfT = smoothstep(0.56, 0.80, u);
          const scanT = smoothstep(0.82, 0.98, u);

          for (const b of bars) {
            const hUnclamped = 0.45 + (b.rawH - 0.45) * grow;
            const h = THREE.MathUtils.lerp(hUnclamped, b.cappedH, clampT);
            b.mesh.scale.set(1, Math.max(0.15, h), 1);
            if (b.isGap) {
              // Verified Gap (Student FAIL & Teacher PASS): shifts from red -> bright emerald & steps toward filter!
              b.mesh.material.color.setHex(filterT > 0.45 ? 0x10b981 : 0xf43f5e);
              b.mesh.material.emissive.setHex(filterT > 0.45 ? 0x059669 : 0x6b0f22);
              b.mesh.material.emissiveIntensity = 0.32 + 0.48 * filterT;
            } else if (b.isQuar) {
              // Quarantined Weakness (Teacher FAIL): dims & backs slightly away from filter arch!
              b.mesh.material.color.setHex(0xf43f5e);
              b.mesh.material.emissiveIntensity = 0.28 + 0.35 * (1 - filterT * 0.4);
              b.mesh.position.z = b.baseZ - filterT * 0.42;
            } else {
              b.mesh.material.emissiveIntensity = 0.16;
            }
          }

          capPlane.visible = clampT > 0.02;
          capPlane.position.y = THREE.MathUtils.lerp(3.4, 2.18, clampT);
          capPlane.material.opacity = 0.26 * clampT;

          filterArch.visible = filterT > 0.02;
          filterArch.position.y = THREE.MathUtils.lerp(-1.4, 0.0, filterT);

          for (let i = 0; i < expOrbs.length; i++) {
            const e = expOrbs[i];
            e.orb.visible = clampT > 0.08;
            const bp = e.targetBar.mesh.position;
            const hop = Math.abs(Math.sin(elapsed * 2.8 + i * 1.4)) * 0.48;
            e.orb.position.set(bp.x, e.targetBar.mesh.scale.y + 0.25 + hop, bp.z);
          }

          const isSpeech = LAB.outerLoop !== "script";
          speechGroup.visible = isSpeech;
          scriptGroup.visible = !isSpeech;

          if (isSpeech) {
            // Animate acoustic waveform swap + silence counterfactual pulse
            const silenceDip = 0.5 + 0.5 * Math.sin(elapsed * 2.4);
            for (let i = 0; i < cfWave.length; i++) {
              const item = cfWave[i];
              const targetH = cfT > 0.5 && i >= 5 ? THREE.MathUtils.lerp(item.hSwap, 0.08, silenceDip * 0.75) : item.hSwap;
              const hNow = THREE.MathUtils.lerp(item.hOrig, targetH, cfT);
              item.mesh.scale.y = Math.max(0.06, hNow * (0.92 + 0.08 * Math.sin(elapsed * 5 + i)));
              item.mesh.visible = cfT > 0.02;
            }
            for (let i = 0; i < origWave.length; i++) {
              origWave[i].scale.y = waveHeights[i] * (0.94 + 0.06 * Math.sin(elapsed * 4.5 + i));
            }
            setArrow(arrowCf, new THREE.Vector3(2.35, 1.55, -0.55), new THREE.Vector3(2.35, 1.55, THREE.MathUtils.lerp(-0.45, 0.65, cfT)));
          } else {
            scriptCf.visible = cfT > 0.02;
            scriptCf.rotation.y = cfT * Math.PI;
            scriptCf.position.y = 0.12 + Math.sin(cfT * Math.PI) * 0.35;
            setArrow(arrowCf, new THREE.Vector3(1.85, 1.85, -0.55), new THREE.Vector3(THREE.MathUtils.lerp(1.90, 2.95, cfT), 1.85, THREE.MathUtils.lerp(-0.45, 0.55, cfT)));
          }

          scanner.visible = scanT > 0.01 && scanT < 0.99;
          scanner.position.y = THREE.MathUtils.lerp(2.1, 0.25, scanT);

          if (activeTags.length >= 5) {
            activeTags[0].pos.set(-2.75, -0.10, 2.20);
            activeTags[1].pos.set(-0.25, 1.48, 1.50);
            activeTags[1].visible = filterT > 0.12;
            activeTags[2].pos.set(-2.25, 1.98, -0.45);
            activeTags[2].visible = filterT > 0.22;
            activeTags[3].pos.set(2.45, 2.25, -0.95);
            activeTags[3].el.textContent = isSpeech ? "原 TTS / 音频波形 (R2T2 核验)" : "Forma / Three.js 原渲染场景 z";
            activeTags[4].pos.set(2.45, 1.55, 1.40);
            activeTags[4].el.textContent = isSpeech ? "语音反事实：内容交换 & 静音替换" : "脚本反事实：单属性扰动 + 180° z'";
            activeTags[4].visible = cfT > 0.12;
          }
        });
      }

      // -----------------------------------------------------------------------
      // CHAPTER 1: Sign-Flip Permutation Precheck + Tail Align + Activation Gap Field
      // -----------------------------------------------------------------------
      {
        const g = new THREE.Group();
        scene.add(g);
        chapterRoots.push(g);

        // Left: Paired sign-flip histogram & p=0.05 threshold wall
        const gateGroup = new THREE.Group();
        gateGroup.position.set(-2.45, 0.0, 0.0);
        g.add(gateGroup);

        const histVals = [0.18, 0.42, 0.78, 1.25, 1.68, 1.85, 1.65, 1.22, 0.76, 0.40, 0.16];
        const histBars = histVals.map((v, i) => {
          const b = spawn("bar_unit", 0x475569, { emissive: 0x1e293b, emInt: 0.25 });
          b.scale.set(0.55, v, 0.65);
          b.position.set(-1.35 + i * 0.27, 0.0, -0.55);
          gateGroup.add(b);
          return b;
        });

        // 8 Paired Delta bars flipping sign (+/-1) in foreground
        const deltaVals = [0.55, 0.85, 0.42, 0.92, 0.68, 0.35, 0.78, 0.62];
        const deltaBars = deltaVals.map((v, i) => {
          const b = spawn("bar_unit", 0xf59e0b, { emissive: 0xb45309, emInt: 0.4 });
          b.scale.set(0.45, v, 0.45);
          b.position.set(-1.05 + i * 0.30, 0.95, 0.85);
          gateGroup.add(b);
          return b;
        });

        // p_holm = 0.05 crimson threshold wall & Observed Mean emerald pillar
        const pWall = spawn("matrix_slab", 0xf43f5e, { alpha: 0.38, emissive: 0xe11d48, emInt: 0.45, doubleSided: true });
        pWall.rotation.z = Math.PI / 2;
        pWall.scale.set(2.1, 0.22, 1.35);
        pWall.position.set(1.02, 1.05, -0.55);
        gateGroup.add(pWall);

        const obsBar = spawn("bar_unit", 0x10b981, { emissive: 0x10b981, emInt: 0.65 });
        obsBar.scale.set(0.65, 2.05, 0.65);
        obsBar.position.set(1.52, 0.0, -0.55);
        gateGroup.add(obsBar);

        // Right: Tail-Aligned Student vs Teacher Token Orbs & ReGap Δh_l Arrows
        const gapGroup = new THREE.Group();
        gapGroup.position.set(2.25, 0.2, 0.0);
        g.add(gapGroup);

        const N_TOK = 7;
        const sOrbs = [], tOrbs = [], gapArrows = [];
        for (let i = 0; i < N_TOK; i++) {
          const so = spawn("token_orb", 0x94a3b8, { emissive: 0x475569, emInt: 0.3 });
          const to = spawn("token_orb", 0x3b82f6, { emissive: 0x2563eb, emInt: 0.55 });
          const ar = makeArrow(0x22d3ee, { emInt: 0.7, radius: 0.92 });
          gapGroup.add(so, to, ar);
          sOrbs.push(so);
          tOrbs.push(to);
          gapArrows.push(ar);
        }

        chapterUpdaters.push((u, elapsed) => {
          const permT = smoothstep(0.0, 0.36, u);
          const alignT = smoothstep(0.36, 0.66, u);
          const gapT = smoothstep(0.66, 0.96, u);

          // Animate sign-flipping delta bars during Gate 1
          const flipStep = Math.floor(elapsed * 7.5);
          for (let i = 0; i < deltaBars.length; i++) {
            const sign = permT < 0.95 ? (((flipStep + i * 3) % 2 === 0) ? 1 : -1) : 1;
            const h = deltaVals[i];
            deltaBars[i].scale.y = h * sign;
            deltaBars[i].material.color.setHex(sign > 0 ? 0xf59e0b : 0x64748b);
          }
          obsBar.scale.y = Math.max(0.1, 2.05 * smoothstep(0.12, 0.35, u));

          // Tail alignment: Teacher starts offset in -X (longer prompt), slides to align 1-to-1!
          for (let i = 0; i < N_TOK; i++) {
            const xBase = -1.55 + i * 0.52;
            const zWave = Math.sin(i * 0.85) * 0.55;
            const sy = 0.55 + 0.16 * Math.cos(i * 0.9);
            const sx = xBase;
            // Teacher starts shifted left (unaligned prompt) then aligns cleanly above Student
            const tx = THREE.MathUtils.lerp(xBase - 0.95, xBase + 0.16 * Math.sin(i), alignT);
            const ty = sy + 1.15 + 0.25 * Math.sin(i * 0.7);
            const tz = zWave + 0.38;

            sOrbs[i].position.set(sx, sy, zWave);
            tOrbs[i].position.set(tx, ty, tz);

            const pS = sOrbs[i].position;
            const pT = tOrbs[i].position;
            const pTip = new THREE.Vector3().lerpVectors(pS, pT, gapT);
            setArrow(gapArrows[i], pS, pTip);
          }

          if (activeTags.length >= 5) {
            activeTags[0].pos.set(-2.95, 0.05, 1.65);
            activeTags[1].pos.set(-1.45, 2.40, -0.55);
            activeTags[2].pos.set(2.25, 0.25, 0.95);
            activeTags[3].pos.set(2.25, 2.65, 0.55);
            activeTags[4].pos.set(2.45, 1.55, 0.35);
            activeTags[4].visible = gapT > 0.12;
          }
        });
      }

      // -----------------------------------------------------------------------
      // CHAPTER 3: BaseRSI ReKey Closed-Form Solver (Orthogonal P + Ridge + Top-r SVD)
      // -----------------------------------------------------------------------
      {
        const g = new THREE.Group();
        scene.add(g);
        chapterRoots.push(g);

        // 3D Coordinate Axes & Origin Hub
        const hub = spawn("origin_hub", 0xe2e8f0, { metal: 0.75, rough: 0.2 });
        g.add(hub);
        const axX = makeArrow(0x475569, { emInt: 0.1, radius: 0.55 });
        const axY = makeArrow(0x475569, { emInt: 0.1, radius: 0.55 });
        const axZ = makeArrow(0x475569, { emInt: 0.1, radius: 0.55 });
        setArrow(axX, new THREE.Vector3(-2.6, 0, 0), new THREE.Vector3(3.2, 0, 0));
        setArrow(axY, new THREE.Vector3(0, -0.4, 0), new THREE.Vector3(0, 3.0, 0));
        setArrow(axZ, new THREE.Vector3(0, 0, -2.6), new THREE.Vector3(0, 0, 3.0));
        g.add(axX, axY, axZ);

        // Mean direction μ̂ (tilted cleanly in 3D space!)
        const muDir = new THREE.Vector3(0.32, 0.90, 0.29).normalize();
        const muVec = muDir.clone().multiplyScalar(2.15);
        const muArrow = makeArrow(0xf59e0b, { emInt: 0.7, radius: 1.1 });
        g.add(muArrow);

        // Orthogonal Hyperplane Disc P = I - μ̂μ̂ᵀ perpendicular to μ̂!
        const pPlaneGroup = new THREE.Group();
        pPlaneGroup.quaternion.setFromUnitVectors(UP, muDir);
        const pDisc = spawn("plane_disc", 0x3b82f6, { alpha: 0.24, emissive: 0x1d4ed8, emInt: 0.35, doubleSided: true });
        const pRing = spawn("plane_ring", 0x60a5fa, { emissive: 0x3b82f6, emInt: 0.55 });
        pPlaneGroup.add(pDisc, pRing);
        g.add(pPlaneGroup);

        // 16 Input Activation Orbs X -> projected onto P (P(x - x̄) = Px!) -> mapped to Y_hat -> compressed onto SVD subspace!
        const basisU = new THREE.Vector3(1, 0, 0).cross(muDir).normalize();
        const basisV = new THREE.Vector3().crossVectors(muDir, basisU).normalize();
        const svdN = new THREE.Vector3(-0.38, 0.84, -0.38).normalize();
        const svdV1 = new THREE.Vector3(1, 0, 0).cross(svdN).normalize();
        const svdV2 = new THREE.Vector3().crossVectors(svdN, svdV1).normalize();

        const pts = [];
        for (let i = 0; i < 16; i++) {
          const ang = (i / 16) * Math.PI * 2 + (i % 3) * 0.22;
          const rad = 0.65 + (i % 4) * 0.34;
          const perp = basisU.clone().multiplyScalar(Math.cos(ang) * rad).addScaledVector(basisV, Math.sin(ang) * rad);
          const xRaw = muVec.clone().multiplyScalar(0.85 + Math.sin(i * 1.7) * 0.22).add(perp);
          const xProj = perp.clone(); // Exact P @ xRaw == P @ (xRaw - x_mean)!

          // Fitted output Y_hat = X_c B (includes both in-subspace signal and small orthogonal noise)
          const yInPlane = svdV1.clone().multiplyScalar(Math.cos(ang + 0.45) * rad * 1.15)
            .addScaledVector(svdV2, Math.sin(ang + 0.45) * rad * 0.92);
          const noiseAmt = ((i % 2 === 0) ? 1 : -1) * (0.42 + (i % 3) * 0.22);
          const yFull = yInPlane.clone().addScaledVector(svdN, noiseAmt);

          const orb = spawn("token_orb", 0x22d3ee, { emissive: 0x0891b2, emInt: 0.55 });
          orb.scale.setScalar(0.82);
          const dropLine = makeLine(0x60a5fa, 0.45);
          g.add(orb, dropLine);
          pts.push({ orb, dropLine, xRaw, xProj, yFull, yInPlane });
        }

        // Closed-Form SVD Octahedron flash at origin
        const svdCrystal = spawn("svd_octa", 0x3b82f6, { alpha: 0.72, emissive: 0x2563eb, emInt: 0.55 });
        g.add(svdCrystal);

        // Top-r Output SVD Subspace Disc + Orthogonal Basis Vectors v1, v2
        const svdGroup = new THREE.Group();
        svdGroup.quaternion.setFromUnitVectors(UP, svdN);
        const svdDisc = spawn("plane_disc", 0xf59e0b, { alpha: 0.26, emissive: 0xd97706, emInt: 0.35, doubleSided: true });
        const svdRing = spawn("plane_ring", 0xfbbf24, { emissive: 0xf59e0b, emInt: 0.65 });
        svdGroup.add(svdDisc, svdRing);
        g.add(svdGroup);

        const v1Arrow = makeArrow(0xfbbf24, { emInt: 0.85, radius: 1.05 });
        const v2Arrow = makeArrow(0x34d399, { emInt: 0.85, radius: 1.05 });
        g.add(v1Arrow, v2Arrow);

        chapterUpdaters.push((u, elapsed) => {
          const pOpen = smoothstep(0.04, 0.26, u);
          const projT = smoothstep(0.28, 0.52, u);
          const solveT = smoothstep(0.54, 0.75, u);
          const svdT = smoothstep(0.76, 0.96, u);

          // Ridge λ shrinks amplitude slightly (exact visual effect of +λd̄I shrinkage!)
          const lamScale = [1.06, 1.0, 0.84, 0.66][LAB.ridgeLambda] ?? 1.0;
          // Rank r controls how tight the low-rank projection disc is
          const rankKeep = [0.68, 0.88, 1.0][LAB.svdRank] ?? 0.88;

          // Mean vector grows, then collapses to 0 as P·x̄ = 0!
          const muLen = 1.0 * smoothstep(0.0, 0.16, u) * (1.0 - projT);
          setArrow(muArrow, new THREE.Vector3(0, 0, 0), muVec.clone().multiplyScalar(muLen));

          pPlaneGroup.scale.setScalar(Math.max(0.001, 2.35 * pOpen * (1 - solveT * 0.85)));
          pPlaneGroup.visible = pOpen > 0.02 && solveT < 0.95;

          const crystalPulse = Math.sin(clamp01((u - 0.52) / 0.24) * Math.PI);
          svdCrystal.visible = crystalPulse > 0.02;
          svdCrystal.scale.setScalar(Math.max(0.01, 0.85 * crystalPulse * (0.85 + 0.15 * lamScale)));
          svdCrystal.rotation.y = elapsed * 2.2;

          svdGroup.visible = svdT > 0.02;
          svdGroup.scale.setScalar(Math.max(0.001, 2.25 * svdT * (0.78 + 0.22 * rankKeep)));

          const vLen = 1.75 * svdT * lamScale;
          setArrow(v1Arrow, new THREE.Vector3(0, 0, 0), svdV1.clone().multiplyScalar(vLen));
          setArrow(v2Arrow, new THREE.Vector3(0, 0, 0), svdV2.clone().multiplyScalar(vLen * rankKeep));

          for (const p of pts) {
            const pA = new THREE.Vector3().lerpVectors(p.xRaw, p.xProj, projT);
            const pB = p.yFull.clone().multiplyScalar(lamScale);
            const pC = p.yInPlane.clone().multiplyScalar(lamScale * (0.85 + 0.15 * rankKeep));
            const pAfterSolve = new THREE.Vector3().lerpVectors(pA, pB, solveT);
            const pFinal = new THREE.Vector3().lerpVectors(pAfterSolve, pC, svdT);
            p.orb.position.copy(pFinal);

            if (svdT > 0.05) {
              p.orb.material.color.setHex(0xfbbf24);
              p.orb.material.emissive.setHex(0xb45309);
              p.dropLine.visible = true;
              setLine(p.dropLine, pB, pFinal);
              p.dropLine.material.color.setHex(0xf59e0b);
            } else if (projT > 0.05 && solveT < 0.5) {
              p.orb.material.color.setHex(0x22d3ee);
              p.orb.material.emissive.setHex(0x0891b2);
              p.dropLine.visible = true;
              setLine(p.dropLine, p.xRaw, pFinal);
              p.dropLine.material.color.setHex(0x60a5fa);
            } else {
              p.orb.material.color.setHex(0x38bdf8);
              p.dropLine.visible = false;
            }
          }

          if (activeTags.length >= 5) {
            activeTags[0].pos.copy(muVec).add(new THREE.Vector3(0, 0.25, 0));
            activeTags[0].visible = muLen > 0.15;
            activeTags[1].pos.set(-1.95, 0.35, 1.55);
            activeTags[1].visible = pPlaneGroup.visible;
            activeTags[2].pos.set(0.0, 1.35, 0.0);
            activeTags[2].visible = crystalPulse > 0.15;
            activeTags[3].pos.copy(svdV1).multiplyScalar(1.95).add(new THREE.Vector3(0, 0.2, 0));
            activeTags[3].visible = svdT > 0.2;
            activeTags[4].pos.copy(svdV2).multiplyScalar(1.95).add(new THREE.Vector3(0, 0.2, 0));
            activeTags[4].visible = svdT > 0.2;
          }
        });
      }

      // -----------------------------------------------------------------------
      // CHAPTER 4: 3-Class Route Key Hyperplane + Sharp SiLU Gate Surface
      // -----------------------------------------------------------------------
      {
        const g = new THREE.Group();
        scene.add(g);
        chapterRoots.push(g);

        const clusterGroup = new THREE.Group();
        clusterGroup.position.set(-1.55, 1.15, 0.0);
        g.add(clusterGroup);

        // Class 1 (Routed target, X > +0.8), Class 0 (Prompt, X < -0.7), Class 2 (Protected voiced/QA, X ~ -0.3)
        const cls1 = [], cls0 = [], cls2 = [];
        for (let i = 0; i < 10; i++) {
          const o1 = spawn("token_orb", 0x10b981, { emissive: 0x059669, emInt: 0.7 });
          o1.position.set(1.05 + (i % 3) * 0.28, (Math.sin(i * 1.9)) * 0.72, (Math.cos(i * 1.4)) * 0.68);
          clusterGroup.add(o1);
          cls1.push(o1);

          const o2 = spawn("token_orb", 0x38bdf8, { emissive: 0x0284c7, emInt: 0.45 });
          o2.position.set(-0.65 - (i % 3) * 0.26, (Math.cos(i * 1.7)) * 0.75, (Math.sin(i * 2.1)) * 0.68);
          clusterGroup.add(o2);
          cls2.push(o2);

          if (i < 7) {
            const o0 = spawn("token_orb", 0x94a3b8, { emissive: 0x334155, emInt: 0.25 });
            o0.position.set(-1.55 - (i % 2) * 0.3, (Math.sin(i * 2.3)) * 0.6, (Math.cos(i * 1.6)) * 0.55);
            clusterGroup.add(o0);
            cls0.push(o0);
          }
        }

        // k_route normal vector arrow & Separating Hyperplane Disc
        const kRouteArrow = makeArrow(0xf59e0b, { emInt: 0.75, radius: 1.1 });
        clusterGroup.add(kRouteArrow);

        const sepPlane = new THREE.Group();
        sepPlane.rotation.z = Math.PI / 2; // vertical plane perpendicular to X axis!
        const sepDisc = spawn("plane_disc", 0xf59e0b, { alpha: 0.26, emissive: 0xd97706, emInt: 0.4, doubleSided: true });
        const sepRing = spawn("plane_ring", 0xfbbf24, { emissive: 0xf59e0b, emInt: 0.7 });
        sepPlane.add(sepDisc, sepRing);
        sepPlane.scale.setScalar(1.45);
        clusterGroup.add(sepPlane);

        // Right side: Forma sculpted 3D SiLU Gate Ribbon + Probe Orbs (Class-2 @ 0 vs Class-1 @ 1!)
        const siluGroup = new THREE.Group();
        siluGroup.position.set(2.35, 0.55, 0.0);
        g.add(siluGroup);

        const siluRamp = spawn("silu_ramp", 0x22d3ee, { alpha: 0.82, emissive: 0x0e7490, emInt: 0.45 });
        siluRamp.scale.set(0.85, 1.15, 0.95);
        siluGroup.add(siluRamp);

        const probeSafe = spawn("token_orb", 0x38bdf8, { emissive: 0x0ea5e9, emInt: 0.85 });
        const probeHit = spawn("token_orb", 0x10b981, { emissive: 0x10b981, emInt: 0.95 });
        probeSafe.scale.setScalar(1.1);
        probeHit.scale.setScalar(1.1);
        siluGroup.add(probeSafe, probeHit);

        const siluEval = (x, s, tau) => {
          const z = s * (x - tau);
          const s0 = (s * (1 - tau)) / (1 + Math.exp(-s * (1 - tau)));
          const val = z / (1 + Math.exp(-z));
          return Math.max(0, Math.min(1.3, val / Math.max(0.05, s0)));
        };

        chapterUpdaters.push((u, elapsed) => {
          const kT = smoothstep(0.05, 0.34, u);
          const planeT = smoothstep(0.34, 0.65, u);
          const gateT = smoothstep(0.65, 0.96, u);

          const tau = LAB.routeTau;
          const slope = LAB.routeSlope;
          const planeX = (tau - 0.38) * 2.2;

          setArrow(kRouteArrow, new THREE.Vector3(-0.3, 0, 0), new THREE.Vector3(-0.3 + 2.1 * kT, 0, 0));
          sepPlane.visible = planeT > 0.02;
          sepPlane.position.x = THREE.MathUtils.lerp(-1.8, planeX, planeT);
          sepPlane.scale.setScalar(1.45 * planeT);

          // Highlight Class-1 orbs glowing bright when above threshold
          const pulse = 0.6 + 0.4 * Math.sin(elapsed * 3.5);
          for (const o of cls1) o.material.emissiveIntensity = 0.4 + 0.55 * gateT * pulse;

          // SiLU ribbon scales steepness visually with slope parameter
          siluGroup.visible = gateT > 0.02;
          const steepScaleX = 0.85 * (12.0 / Math.max(5.0, slope));
          siluRamp.scale.set(THREE.MathUtils.clamp(steepScaleX, 0.55, 1.15), 1.15 * gateT, 0.95);

          // Position real Class-2 (voiced p95=0.24) and Class-1 (routed=0.98) probes on SiLU curve!
          const gSafe = siluEval(0.24, slope, tau);
          const gHit = siluEval(0.98, slope, tau);
          probeSafe.position.set(-0.95 + (0.24 - tau) * 1.4, gSafe * 1.45 + 0.14, 0.0);
          probeHit.position.set(0.55 + (0.98 - tau) * 1.2, gHit * 1.45 + 0.14, 0.0);

          if (activeTags.length >= 5) {
            activeTags[0].pos.set(-0.25, 2.05, 0.0);
            activeTags[1].pos.set(-2.55, 0.15, 0.35);
            activeTags[2].pos.set(-1.55 + sepPlane.position.x, 2.55, 0.0);
            activeTags[2].visible = planeT > 0.15;
            activeTags[3].pos.set(2.35 + probeSafe.position.x, 0.55 + probeSafe.position.y + 0.35, 0.0);
            activeTags[3].el.textContent = "保护流门控 g(x) = " + gSafe.toFixed(3);
            activeTags[3].visible = gateT > 0.2;
            activeTags[4].pos.set(2.35 + probeHit.position.x, 0.55 + probeHit.position.y + 0.35, 0.0);
            activeTags[4].el.textContent = "触发流门控 g(x) = " + gHit.toFixed(2);
            activeTags[4].visible = gateT > 0.2;
          }
        });
      }

      // -----------------------------------------------------------------------
      // CHAPTER 5: THE CLIMAX — SwiGLU In-Place Surgery (97/2816) vs RMSNorm Sphere Explosion!
      // -----------------------------------------------------------------------
      {
        const g = new THREE.Group();
        scene.add(g);
        chapterRoots.push(g);

        // SUB-SCENE A: 3 Giant SwiGLU Weight Matrices (W1, W3, W2) + 97 Dormant Stripe Surgery + KL Ribbon
        const inplaceGroup = new THREE.Group();
        g.add(inplaceGroup);

        const w1Slab = spawn("matrix_slab", 0x1e293b, { metal: 0.5, rough: 0.4 });
        w1Slab.rotation.x = Math.PI / 2;
        w1Slab.scale.set(1.55, 1.0, 2.2);
        w1Slab.position.set(-2.35, 1.55, -0.35);

        const w3Slab = spawn("matrix_slab", 0x1e293b, { metal: 0.5, rough: 0.4 });
        w3Slab.rotation.x = Math.PI / 2;
        w3Slab.scale.set(1.55, 1.0, 2.2);
        w3Slab.position.set(0.0, 1.55, -0.35);

        const w2Slab = spawn("matrix_slab", 0x1e293b, { metal: 0.5, rough: 0.4 });
        w2Slab.rotation.x = Math.PI / 2;
        w2Slab.scale.set(2.2, 1.0, 1.55);
        w2Slab.position.set(2.55, 1.55, -0.35);
        inplaceGroup.add(w1Slab, w3Slab, w2Slab);

        // Background active neuron stripes (untouched 2719 neurons)
        for (let i = 0; i < 6; i++) {
          const y = 2.38 - i * 0.23;
          const s1 = spawn("neuron_stripe", 0x334155, { metal: 0.35, rough: 0.5 });
          s1.scale.set(1.42, 0.8, 0.9);
          s1.position.set(-2.35, y, -0.35);
          const s3 = spawn("neuron_stripe", 0x334155, { metal: 0.35, rough: 0.5 });
          s3.scale.set(1.42, 0.8, 0.9);
          s3.position.set(0.0, y, -0.35);
          // W2 is transposed [H, 2816] -> vertical columns!
          const s2 = spawn("neuron_stripe", 0x334155, { metal: 0.35, rough: 0.5 });
          s2.rotation.z = Math.PI / 2;
          s2.scale.set(1.42, 0.8, 0.9);
          s2.position.set(1.75 + i * 0.23, 1.55, -0.35);
          inplaceGroup.add(s1, s3, s2);
        }

        // The 3 animated REWRITTEN stripes (bottom 97/2816 dormant slots: 1 bias + r value slots)
        const oldStripes = [], newStripes = [];
        for (let k = 0; k < 3; k++) {
          const ySlot = 0.92 - k * 0.21;
          const xSlotW2 = 3.06 + k * 0.21;
          const o1 = spawn("neuron_stripe", 0x475569);
          o1.scale.set(1.45, 0.95, 1.05);
          o1.position.set(-2.35, ySlot, -0.35);
          const o3 = spawn("neuron_stripe", 0x475569);
          o3.scale.set(1.45, 0.95, 1.05);
          o3.position.set(0.0, ySlot, -0.35);
          const o2 = spawn("neuron_stripe", 0x475569);
          o2.rotation.z = Math.PI / 2;
          o2.scale.set(1.45, 0.95, 1.05);
          o2.position.set(xSlotW2, 1.55, -0.35);
          inplaceGroup.add(o1, o3, o2);
          oldStripes.push([o1, o3, o2]);

          const n1 = spawn("neuron_stripe", 0xf59e0b, { emissive: 0xd97706, emInt: 0.7 }); // w_gate
          n1.scale.set(1.45, 0.95, 1.12);
          const n3 = spawn("neuron_stripe", k === 0 ? 0x22d3ee : 0x3b82f6, { emissive: 0x0284c7, emInt: 0.7 }); // k_const + U
          n3.scale.set(1.45, 0.95, 1.12);
          const n2 = spawn("neuron_stripe", 0x10b981, { emissive: 0x059669, emInt: 0.75 }); // (gamma/s0)[bias, D^T]
          n2.rotation.z = Math.PI / 2;
          n2.scale.set(1.45, 0.95, 1.12);
          inplaceGroup.add(n1, n3, n2);
          newStripes.push({ n1, n3, n2, ySlot, xSlotW2 });
        }

        // Real KL12 U-Curve Ribbon in front (Forma extruded exact voice_style_report.json curve!)
        const klGroup = new THREE.Group();
        klGroup.position.set(0.0, -0.55, 2.05);
        inplaceGroup.add(klGroup);
        const klRibbon = spawn("kl_ribbon", 0x10b981, { emissive: 0x047857, emInt: 0.45 });
        klGroup.add(klRibbon);
        const klBall = spawn("token_orb", 0xfbbf24, { emissive: 0xf59e0b, emInt: 0.95 });
        klBall.scale.setScalar(1.05);
        klGroup.add(klBall);

        // SUB-SCENE B: RMSNorm Hypersphere Explosion (-1182.5%) vs Post-Norm ReKeyBank Bypass (-98.18%)
        const sandGroup = new THREE.Group();
        g.add(sandGroup);

        const normSphere = spawn("norm_sphere", 0xf43f5e, { alpha: 0.28, emissive: 0xbe123c, emInt: 0.45, doubleSided: true });
        normSphere.scale.setScalar(1.55);
        normSphere.position.set(0.0, 1.45, 0.0);
        sandGroup.add(normSphere);

        const eqRing1 = spawn("plane_ring", 0xfb7185, { emissive: 0xf43f5e, emInt: 0.6 });
        eqRing1.scale.setScalar(1.56);
        eqRing1.position.set(0.0, 1.45, 0.0);
        const eqRing2 = spawn("plane_ring", 0xfb7185, { emissive: 0xf43f5e, emInt: 0.6 });
        eqRing2.scale.setScalar(1.56);
        eqRing2.rotation.x = Math.PI / 2;
        eqRing2.position.set(0.0, 1.45, 0.0);
        sandGroup.add(eqRing1, eqRing2);

        // Input FFN vector & Pre-Norm Attempt -> Exploding Red Scatter Rays!
        const ffnInArrow = makeArrow(0x94a3b8, { emInt: 0.3, radius: 1.1 });
        setArrow(ffnInArrow, new THREE.Vector3(-3.6, 1.45, 0.0), new THREE.Vector3(-1.55, 1.45, 0.0));
        sandGroup.add(ffnInArrow);

        const explodeRays = [];
        for (let i = 0; i < 8; i++) {
          const ang = (i / 8) * Math.PI * 2;
          const ray = makeArrow(0xf43f5e, { emInt: 0.9, radius: 0.95 });
          const dir = new THREE.Vector3(0.72, Math.sin(ang) * 0.9, Math.cos(ang) * 0.9).normalize();
          sandGroup.add(ray);
          explodeRays.push({ ray, dir });
        }

        // Gold Post-Norm ReKeyBank Bypass Arc + Clean Landing Arrow onto Emerald Teacher Target!
        const bypassCurve = new THREE.CatmullRomCurve3([
          new THREE.Vector3(-2.6, 1.45, 0.0),
          new THREE.Vector3(-1.4, 3.25, 0.55),
          new THREE.Vector3(1.5, 3.25, 0.55),
          new THREE.Vector3(2.85, 1.65, 0.0),
        ]);
        const bypassOrbs = [];
        for (let i = 0; i < 6; i++) {
          const bo = spawn("token_orb", 0xfbbf24, { emissive: 0xf59e0b, emInt: 0.85 });
          bo.scale.setScalar(0.8);
          sandGroup.add(bo);
          bypassOrbs.push(bo);
        }
        const postArrow = makeArrow(0x10b981, { emInt: 0.85, radius: 1.2 });
        const targetOrb = spawn("token_orb", 0x10b981, { emissive: 0x10b981, emInt: 0.95 });
        targetOrb.scale.setScalar(1.45);
        targetOrb.position.set(3.45, 1.55, 0.0);
        sandGroup.add(postArrow, targetOrb);

        chapterUpdaters.push((u, elapsed) => {
          const showInplace = LAB.forkMode === "inplace" || (LAB.forkMode === "auto" && u < 0.52);
          inplaceGroup.visible = showInplace;
          sandGroup.visible = !showInplace;

          if (showInplace) {
            const localU = LAB.forkMode === "auto" ? clamp01(u / 0.52) : u;
            const ejectT = smoothstep(0.08, 0.42, localU);
            const insertT = smoothstep(0.40, 0.82, localU);
            const pt = GAMMA_CURVE[LAB.gammaIdx];
            const gammaFactor = pt.g / 1.50;

            for (let k = 0; k < 3; k++) {
              const [o1, o3, o2] = oldStripes[k];
              const zOut = -0.35 - ejectT * 1.45;
              o1.position.z = zOut;
              o3.position.z = zOut;
              o2.position.z = zOut;
              o1.visible = ejectT < 0.95;
              o3.visible = ejectT < 0.95;
              o2.visible = ejectT < 0.95;

              const ns = newStripes[k];
              // When gamma=0, pull stripes outward (+Z); at gamma=1.50 seated dead-flush inside W1/W3/W2!
              const zTarget = -0.35 + (1 - Math.min(gammaFactor, 1.1)) * 0.55;
              const zNow = THREE.MathUtils.lerp(1.45, zTarget, insertT);
              ns.n1.position.set(-2.35, ns.ySlot, zNow);
              ns.n3.position.set(0.0, ns.ySlot, zNow);
              ns.n2.position.set(ns.xSlotW2, 1.55, zNow);
              ns.n1.visible = insertT > 0.02;
              ns.n3.visible = insertT > 0.02;
              ns.n2.visible = insertT > 0.02;
              const colW2 = pt.g === 0 ? 0x64748b : (pt.g > 1.5 ? 0xf59e0b : 0x10b981);
              ns.n2.material.color.setHex(colW2);
              ns.n2.material.emissive.setHex(colW2);
            }

            klBall.position.set(pt.x, pt.y + 0.14, 0.0);

            if (activeTags.length >= 5) {
              activeTags[0].pos.set(-2.35, 2.85, -0.35);
              activeTags[0].el.textContent = "W₁ [2816×H] ← w_gate";
              activeTags[0].visible = true;
              activeTags[1].pos.set(0.0, 2.85, -0.35);
              activeTags[1].el.textContent = "W₃ [2816×H] ← [k_const; U]";
              activeTags[1].visible = true;
              activeTags[2].pos.set(2.55, 2.55, -0.35);
              activeTags[2].el.textContent = "W₂ [H×2816] ← (γ/s₀)[b, Dᵀ]";
              activeTags[2].visible = true;
              activeTags[3].pos.set(pt.x, pt.y - 0.18, 2.05);
              activeTags[3].el.textContent = "KL12=" + pt.kl.toFixed(4) + " (γ=" + pt.g.toFixed(2) + ", " + pt.drop + ")";
              activeTags[3].visible = true;
              activeTags[4].visible = false;
            }
          } else {
            const localU = LAB.forkMode === "auto" ? clamp01((u - 0.52) / 0.48) : u;
            const expT = smoothstep(0.06, 0.48, localU);
            const bypassT = smoothstep(0.45, 0.94, localU);

            normSphere.rotation.y = elapsed * 0.4;
            eqRing1.rotation.y = elapsed * 0.5;
            eqRing2.rotation.z = elapsed * 0.35;

            const origin = new THREE.Vector3(0.95, 1.45, 0.0);
            const burstAmp = expT * (1.0 - bypassT * 0.65);
            for (let i = 0; i < explodeRays.length; i++) {
              const r = explodeRays[i];
              const wobble = 1.0 + 0.16 * Math.sin(elapsed * 6.5 + i);
              setArrow(r.ray, origin, origin.clone().addScaledVector(r.dir, 1.75 * burstAmp * wobble));
            }

            for (let i = 0; i < bypassOrbs.length; i++) {
              const tPos = ((i / bypassOrbs.length) + elapsed * 0.32) % 1;
              bypassOrbs[i].visible = bypassT > 0.08;
              bypassCurve.getPointAt(tPos, bypassOrbs[i].position);
            }
            setArrow(postArrow, new THREE.Vector3(2.15, 1.55, 0.0), new THREE.Vector3(2.15 + 1.15 * bypassT, 1.55, 0.0));

            if (activeTags.length >= 5) {
              activeTags[0].pos.set(0.0, 3.12, 0.0);
              activeTags[0].el.textContent = "post_ffn_norm (RMSNorm 球面)";
              activeTags[0].visible = true;
              activeTags[1].pos.set(1.75, 0.25, 0.0);
              activeTags[1].el.textContent = "前置写入径向扭曲 (-1182.5% KL)";
              activeTags[1].visible = expT > 0.12;
              activeTags[2].pos.set(2.05, 3.32, 0.45);
              activeTags[2].el.textContent = "后置低秩分支绕过球面 (+E_l)";
              activeTags[2].visible = bypassT > 0.12;
              activeTags[3].pos.set(3.45, 2.25, 0.0);
              activeTags[3].el.textContent = "贴近冻结教师 (-98.18% KL)";
              activeTags[3].visible = bypassT > 0.25;
              activeTags[4].visible = false;
            }
          }
        });
      }

      // -----------------------------------------------------------------------
      // CHAPTER 6: FULL DUAL-OUTER-LOOP × CLOSED-FORM ARCHITECTURE
      //   100% Planar Rectilinear Polylines (0 arcs, 0 crossings, 0 clipping) +
      //   Per-Beat Close-Up Camera + 3D Spotlight Translucency + Translucent Callout!
      // -----------------------------------------------------------------------
      {
        const g = new THREE.Group();
        scene.add(g);
        chapterRoots.push(g);

        if (NESTED_SCENE) {
          g.add(NESTED_SCENE);
        }

        // Convert Forma Z-up (x, y, z) -> Three.js Y-up (x, z, -y) for exact rectilinear pulse paths!
        const f2t = (x, y, z) => new THREE.Vector3(x, z, -y);
        function makePolyline(pts) {
          const path = new THREE.CurvePath();
          for (let i = 0; i < pts.length - 1; i++) {
            const a = f2t(...pts[i]);
            const b = f2t(...pts[i + 1]);
            if (a.distanceToSquared(b) > 1e-8) path.add(new THREE.LineCurve3(a, b));
          }
          return path;
        }

        // Exact axis-aligned rectilinear pulse paths matching nested-arch.forma (ZERO curves, ZERO crossings!)
        const curveStudent = makePolyline([
          [-5.41, -0.55, 1.40], [-4.92, -0.55, 1.40], [-4.92, 0.00, 1.40],
          [ 2.90,  0.00, 1.46], [ 2.90, -0.62, 1.40], [ 4.97, -0.62, 1.40],
        ]);
        const curveStudentTxt = makePolyline([
          [-5.41,  0.55, 1.40], [-4.92,  0.55, 1.40], [-4.92, 0.00, 1.40],
          [ 2.90,  0.00, 1.46], [ 2.90,  0.62, 1.46], [ 3.16,  0.62, 1.46],
        ]);
        const curveTeacher = makePolyline([
          [-5.27, -4.15, 1.40], [ 4.30, -4.15, 1.40],
        ]);
        const curveToHarness = makePolyline([
          [-5.11,  3.15, 1.38], [-7.12,  3.15, 1.38], [-7.12, -4.15, 1.38], [-6.23, -4.15, 1.38],
        ]);
        const curveExtHarness = makePolyline([
          [-5.75, -5.13, 1.30], [-5.75, -4.57, 1.30],
        ]);
        // Layer-wise Student & Teacher activation taps -> Solver (hopping cleanly OVER post_ffn_norm & rekey_bank!)
        const curveRegapSLm = makePolyline([
          [-3.20, -0.45, 2.08], [-3.20, -0.45, 2.28], [-3.20, -1.55, 2.28],
          [-3.20, -1.55, 1.38], [-3.20, -2.25, 1.38], [-0.50, -2.25, 1.38],
        ]);
        const curveRegapTLm = makePolyline([
          [-3.20, -3.76, 1.38], [-3.20, -2.75, 1.38], [-0.50, -2.75, 1.38],
        ]);
        const curveRegapSDd = makePolyline([
          [ 3.88, -1.08, 1.38], [ 3.88, -2.15, 1.38], [ 1.80, -2.15, 1.38],
        ]);
        const curveRegapTDd = makePolyline([
          [ 3.88, -3.78, 1.38], [ 3.88, -2.85, 1.38], [ 1.80, -2.85, 1.38],
        ]);
        // Cumulative Verified Replay -> Solver (Clean Right-Perimeter Planar Manhattan Bus!)
        const curveReplay = makePolyline([
          [-1.25,  3.31, 1.28], [-1.25,  5.15, 1.28], [ 6.35,  5.15, 1.28],
          [ 6.35, -2.50, 1.28], [ 1.80, -2.50, 1.28],
        ]);
        // Writeback A (Emerald, 0 FLOPs!): Solver -> orthogonal L-step cleanly into DD L0 97-slot bay
        const curveWriteDD = makePolyline([
          [ 1.45, -2.05, 1.36], [ 1.45, -1.66, 1.36], [ 3.45, -1.66, 1.36], [ 3.45, -1.10, 1.36],
        ]);
        // Writeback B (Amber, Post-Norm): Solver -> dead-straight +Y into 24L Post-post_ffn_norm branch
        const curveWriteRB = makePolyline([
          [ 0.45, -2.05, 1.36], [ 0.45, -1.16, 1.36],
        ]);
        // Outer Speech Loop (TTS -> R2T2 Verifier -> Parallel North Bypass to Gate -> Replay -> Planner -> Audio In)
        const curveOuterSpeechOut = makePolyline([
          [ 5.25, -0.22, 1.40], [ 5.25,  2.39, 1.40],
        ]);
        const curveOuterSpeechGate = makePolyline([
          [ 5.25,  3.31, 1.28], [ 5.25,  3.72, 1.28], [ 1.85,  3.72, 1.28], [ 1.85,  3.31, 1.28],
        ]);
        const curveOuterSpeechIn = makePolyline([
          [ 0.58,  2.85, 1.28], [-3.39,  2.85, 1.28],
        ]);
        const curvePlanToAud = makePolyline([
          [-5.11,  2.85, 1.38], [-6.58,  2.85, 1.38], [-6.58, -0.55, 1.38], [-6.09, -0.55, 1.38],
        ]);
        // Outer Script-Visual Loop (txt LM Head -> Forma/Three.js Verifier -> Gate -> Planner -> Vision In)
        const curveOuterScriptOut = makePolyline([
          [ 3.45,  0.98, 1.46], [ 3.45,  2.39, 1.46],
        ]);
        const curveOuterScriptGate = makePolyline([
          [ 2.75,  2.85, 1.28], [ 2.12,  2.85, 1.28],
        ]);
        const curvePlanToVis = makePolyline([
          [-5.11,  2.55, 1.38], [-5.75,  2.55, 1.38], [-5.75,  0.92, 1.38],
        ]);
        // Quarantined Weakness Shunt (Teacher FAIL -> Crimson Quarantine Bay)
        const curveQuarantine = makePolyline([
          [ 1.35,  3.31, 1.24], [ 1.35,  4.12, 1.24],
        ]);

        function makePulses(curve, count, hex, scale = 0.88) {
          const arr = [];
          for (let i = 0; i < count; i++) {
            const o = spawn("token_orb", hex, { emissive: hex, emInt: 0.98 });
            o.scale.setScalar(scale);
            g.add(o);
            arr.push({ orb: o, curve, phase: i / count });
          }
          return arr;
        }

        const pStudent        = makePulses(curveStudent,         4, 0x94a3b8, 0.84);
        const pStudentTxt     = makePulses(curveStudentTxt,      2, 0x93c5fd, 0.82);
        const pTeacher        = makePulses(curveTeacher,         4, 0x3b82f6, 0.90);
        const pToHarness      = makePulses(curveToHarness,       3, 0x60a5fa, 0.86);
        const pExtHarness     = makePulses(curveExtHarness,      2, 0x818cf8, 0.88);
        const pRegapSLm       = makePulses(curveRegapSLm,        3, 0x22d3ee, 0.86);
        const pRegapTLm       = makePulses(curveRegapTLm,        2, 0x38bdf8, 0.86);
        const pRegapSDd       = makePulses(curveRegapSDd,        2, 0x22d3ee, 0.86);
        const pRegapTDd       = makePulses(curveRegapTDd,        2, 0x38bdf8, 0.86);
        const pReplay         = makePulses(curveReplay,          5, 0x38bdf8, 0.88);
        const pWriteDD        = makePulses(curveWriteDD,         3, 0x10b981, 0.98);
        const pWriteRB        = makePulses(curveWriteRB,         2, 0xf59e0b, 0.98);
        const pOuterSpeechOut = makePulses(curveOuterSpeechOut,  2, 0x14b8a6, 0.88);
        const pOuterSpeechGt  = makePulses(curveOuterSpeechGate, 2, 0x14b8a6, 0.88);
        const pOuterCore      = makePulses(curveOuterSpeechIn,   3, 0x2dd4bf, 0.86);
        const pPlanToAud      = makePulses(curvePlanToAud,       2, 0x14b8a6, 0.86);
        const pOuterScriptOut = makePulses(curveOuterScriptOut,  2, 0x60a5fa, 0.86);
        const pOuterScriptGt  = makePulses(curveOuterScriptGate, 1, 0x60a5fa, 0.86);
        const pPlanToVis      = makePulses(curvePlanToVis,       2, 0x60a5fa, 0.86);
        const pQuarantine     = makePulses(curveQuarantine,      2, 0xf43f5e, 0.90);

        const ddSlotMeshes = NESTED_PARTS.get("st_dd_inplace_slot") || [];
        const ddSlotBaseZs = ddSlotMeshes.map((m) => m.position.z);

        const ALL_NESTED_KEYS = [
          "st_audio_enc", "st_vision_text", "st_input_bus",
          "st_lm_full_attn", "st_lm_swa", "st_lm_conv", "st_residual_spine",
          "st_post_ffn_norm", "st_rekey_bank",
          "st_lm_head", "st_dd_l0", "st_dd_inplace_slot", "st_dd_l12", "st_liquid_codec", "st_head_bus",
          "br_rekey_solver", "br_regap_student", "br_regap_teacher", "br_write_inplace", "br_write_rekeybank",
          "tc_harness_in", "tc_ext_harness", "tc_ext_pipe", "tc_lm_layers", "tc_dd_layers", "tc_spine",
          "out_verifier_speech", "out_verifier_script", "out_holdout_gate", "out_quarantine", "out_quarantine_pipe",
          "out_replay_pool", "out_planner", "out_bus_speech", "out_bus_script", "out_loop_core",
          "out_to_harness", "out_replay_to_rekey",
        ];

        const SHELL_OPACITY = {
          st_dd_l0: 0.36,
          st_post_ffn_norm: 0.48,
          st_rekey_bank: 0.32,
          br_rekey_solver: 0.72,
        };

        function applyPartLook(name, opacity, emInt, dimScale) {
          const list = NESTED_PARTS.get(name);
          if (!list) return;
          for (const m of list) {
            const mat = m.material;
            if (!mat) continue;
            const wantTrans = opacity < 0.985;
            if (m.userData.lastTrans !== wantTrans) {
              mat.transparent = wantTrans;
              mat.needsUpdate = true;
              m.userData.lastTrans = wantTrans;
            }
            mat.opacity = opacity;
            mat.depthWrite = opacity >= 0.85;
            m.castShadow = opacity >= 0.70;
            if (m.userData.baseColor) {
              mat.color.copy(m.userData.baseColor).multiplyScalar(dimScale);
              if (mat.emissive) {
                mat.emissive.copy(m.userData.baseColor);
                mat.emissiveIntensity = emInt;
              }
            }
          }
        }

        chapterUpdaters.push((u, elapsed) => {
          const tgt = LAB.archTarget; // "both" | "inplace" | "rekeybank"
          const bIdx = Math.max(0, Math.min(CHAPTERS[5].beats.length - 1, activeBeatIdx >= 0 ? activeBeatIdx : 0));
          const beat = CHAPTERS[5].beats[bIdx];
          const spotlightOn = LAB.archFollow && Array.isArray(beat.focusParts);
          const focusSet = spotlightOn ? new Set(beat.focusParts) : null;
          const shellSet = new Set(beat.shellParts || []);

          const showDD = (bIdx === 5 || bIdx === 6 || tgt !== "both") && tgt !== "rekeybank";
          const showRB = (bIdx === 5 || bIdx === 6 || tgt !== "both") && tgt !== "inplace";

          // Animate DepthDecoder L0 97/2816 SwiGLU in-place cartridge seating flush inside translucent DD L0!
          const seatT = showDD ? smoothstep(0.74, 0.86, tgt === "inplace" ? 0.86 : u) : 0.0;
          for (let i = 0; i < ddSlotMeshes.length; i++) {
            ddSlotMeshes[i].position.z = ddSlotBaseZs[i] + (1.0 - seatT) * 0.34;
          }

          const pulse = 0.35 + 0.35 * Math.sin(elapsed * 4.5);

          for (const key of ALL_NESTED_KEYS) {
            const isPostNorm = key === "st_post_ffn_norm";
            const isFocused = !spotlightOn || focusSet.has(key);
            const isShell = shellSet.has(key);

            let op = isPostNorm ? 0.44 : 1.0;
            let dim = 1.0;
            let em = isFocused ? (0.14 + 0.14 * pulse) : 0.02;

            if (!isFocused) {
              op = isPostNorm ? 0.10 : 0.16;
              dim = 0.58;
              em = 0.01;
            } else if (isShell) {
              op = SHELL_OPACITY[key] ?? 0.48;
              em = isPostNorm ? (0.34 + 0.18 * pulse) : 0.14;
            } else if (spotlightOn) {
              if (key === "out_quarantine" || key === "out_quarantine_pipe") em = 0.48 + 0.28 * pulse;
              else if (key === "st_dd_inplace_slot" || key === "br_write_inplace") em = 0.60 + 0.32 * pulse;
              else if (key === "st_rekey_bank" || key === "br_write_rekeybank") em = 0.52 + 0.28 * pulse;
              else if (key === "tc_ext_harness" || key === "tc_ext_pipe" || key === "tc_harness_in") em = 0.44 + 0.24 * pulse;
              else if (key === "br_rekey_solver") em = 0.36 + 0.24 * pulse;
              else if (key === "out_holdout_gate" || key === "out_verifier_speech" || key === "out_verifier_script") em = 0.38 + 0.20 * pulse;
              else if (key === "br_regap_student" || key === "br_regap_teacher") em = 0.44 + 0.24 * pulse;
            } else {
              em = (key === "st_dd_inplace_slot" || key === "br_write_inplace" || key === "out_quarantine") ? (0.38 + 0.20 * pulse) : 0.10;
            }

            if (tgt === "inplace" && (key === "st_rekey_bank" || key === "br_write_rekeybank")) {
              op = 0.15; dim = 0.45; em = 0.0;
            }
            if (tgt === "rekeybank" && (key === "st_dd_inplace_slot" || key === "br_write_inplace")) {
              op = 0.15; dim = 0.45; em = 0.0;
            }

            applyPartLook(key, op, em, dim);
          }

          const movePulses = (arr, active, speed) => {
            for (const p of arr) {
              p.orb.visible = active;
              if (!active) continue;
              const t = (p.phase + elapsed * speed) % 1;
              p.curve.getPointAt(t, p.orb.position);
            }
          };

          const inBeat = (set) => !spotlightOn || set.includes(bIdx);
          movePulses(pStudent,        inBeat([0, 2, 3, 6]), 0.24);
          movePulses(pStudentTxt,     inBeat([0, 2, 3, 6]), 0.26);
          movePulses(pTeacher,        inBeat([2, 3, 6]),    0.26);
          movePulses(pToHarness,      inBeat([2, 6]),       0.26);
          movePulses(pExtHarness,     inBeat([2, 6]),       0.48);
          movePulses(pRegapSLm,       inBeat([3, 4, 6]),    0.34);
          movePulses(pRegapTLm,       inBeat([3, 4, 6]),    0.38);
          movePulses(pRegapSDd,       inBeat([3, 4, 6]),    0.42);
          movePulses(pRegapTDd,       inBeat([3, 4, 6]),    0.42);
          movePulses(pReplay,         inBeat([4, 6]),       0.18);
          movePulses(pWriteDD,        showDD && inBeat([5, 6]), 0.40);
          movePulses(pWriteRB,        showRB && inBeat([5, 6]), 0.50);
          movePulses(pOuterSpeechOut, inBeat([0, 1, 6]),    0.44);
          movePulses(pOuterSpeechGt,  inBeat([0, 1, 6]),    0.32);
          movePulses(pOuterCore,      inBeat([1, 2, 4, 6]), 0.36);
          movePulses(pPlanToAud,      inBeat([2, 6]),       0.32);
          movePulses(pOuterScriptOut, inBeat([0, 1, 6]),    0.46);
          movePulses(pOuterScriptGt,  inBeat([0, 1, 6]),    0.55);
          movePulses(pPlanToVis,      inBeat([2, 6]),       0.38);
          movePulses(pQuarantine,     inBeat([1, 6]),       0.48);

          if (activeTags.length >= 8) {
            // Forma (x, y, z) -> Three.js (x, z, -y) aligned with pure planar v3 coordinates!
            activeTags[0].pos.set(-6.95, 1.55,  0.55);  // Student M_t Inputs (far left)
            activeTags[1].pos.set(-1.10, 2.58,  0.55);  // 24L Backbone + post_ffn_norm + Post Branch
            activeTags[2].pos.set(-4.35, 1.18,  5.65);  // Frozen M_0 + External Auxiliary Model Context
            activeTags[3].pos.set( 0.95, 1.72,  2.85);  // Closed-Form Solver (Inner Corridor Y=-2.50)
            activeTags[4].pos.set( 4.85, 1.58,  0.65);  // DD L0 In-Place 97 Neurons (0 FLOPs)
            activeTags[5].pos.set( 5.45, 2.38, -2.55);  // Dual Verifiers (Speech R2T2 + Script Forma)
            activeTags[6].pos.set( 1.55, 2.85, -4.95);  // Crimson Quarantine Bay (Teacher FAIL)
            activeTags[7].pos.set(-3.95, 2.58, -2.95);  // Cumulative Replay Pool -> Refit M_0
            activeTags[7].el.textContent = "累计回放 → 从 M₀ 重拟 (第 " + LAB.outerRound + " 轮)";

            const allowedTags = spotlightOn && Array.isArray(beat.tagIds) ? new Set(beat.tagIds) : null;
            for (let ti = 0; ti < activeTags.length; ti++) {
              activeTags[ti].visible = !allowedTags || allowedTags.has(ti);
            }
          }
        });
      }
    }

    // Tag templates per chapter (6 Unified Chapters)
    const CHAPTER_TAGS = [
      [
        { text: "弱项权重柱阵 (≤ 3.0× · 20% 探索)", color: "#f59e0b" },
        { text: "有效差滤网 (Student FAIL ∧ Teacher PASS)", color: "#10b981" },
        { text: "红柱隔离 (Teacher FAIL 不写入)", color: "#f43f5e" },
        { text: "原 TTS / 音频波形 (R2T2 核验)", color: "#14b8a6" },
        { text: "语音反事实：内容交换 & 静音替换", color: "#38bdf8" },
      ],
      [
        { text: "20,000 次符号翻转零分布", color: "#f59e0b" },
        { text: "p_Holm ≤ 0.05 显著门槛", color: "#f43f5e" },
        { text: "裸学生模型 h_l^S", color: "#94a3b8" },
        { text: "同底座冻结 M₀ + 外部/确定性上下文", color: "#3b82f6" },
        { text: "同坐标系激活差 Δh_l", color: "#22d3ee" },
      ],
      [
        { text: "输入均值方向 μ̂ (P·x̄ = 0)", color: "#f59e0b" },
        { text: "正交超平面 P = I − μ̂μ̂ᵀ", color: "#3b82f6" },
        { text: "一步闭式岭回归 B", color: "#60a5fa" },
        { text: "主奇异方向 v₁", color: "#fbbf24" },
        { text: "正交奇异方向 v₂ (r 秩)", color: "#34d399" },
      ],
      [
        { text: "触发流 (目标 = 1)", color: "#10b981" },
        { text: "常规保护流与提示流 (目标 = 0)", color: "#38bdf8" },
        { text: "路由超平面 k_route·x = τ", color: "#f59e0b" },
        { text: "保护流门控 g(x)", color: "#38bdf8" },
        { text: "触发流门控 g(x)", color: "#10b981" },
      ],
      [
        { text: "W₁ [2816×H] ← w_gate", color: "#f59e0b" },
        { text: "W₃ [2816×H] ← [k_const; U]", color: "#22d3ee" },
        { text: "W₂ [H×2816] ← (γ/s₀)[b, Dᵀ]", color: "#10b981" },
        { text: "KL12 线搜索谷底", color: "#fbbf24" },
        { text: "", color: "#f43f5e" },
      ],
      [
        { text: "学生 M_t 输入 (Audio + Vision/Text)", color: "#94a3b8" },
        { text: "24 层主干 · 红带 post_ffn_norm · 后置分支", color: "#fb7185" },
        { text: "冻结 M₀ + 外部辅助模型上下文 (不混隐态)", color: "#60a5fa" },
        { text: "闭式低秩权重求解 (0 反向传播)", color: "#f59e0b" },
        { text: "DD L0 原位 97 神经元 (0 FLOPs)", color: "#10b981" },
        { text: "双核验器 (TTS→R2T2 · txt→Forma/Three.js)", color: "#14b8a6" },
        { text: "红槽隔离 (Teacher FAIL 不入池)", color: "#f43f5e" },
        { text: "累计回放 → 从 M₀ 重拟 (第 2 轮)", color: "#38bdf8" },
      ],
    ];

    // =========================================================================
    // 6. UI SYNC: SYNCHRONIZED BREEZE-TTS-2 AUDIO, TIMELINE, BEATS & LABS
    // =========================================================================
    const NARRATION_DATA = JSON.parse(document.getElementById("narration-cues-json").textContent || "null");
    const AUDIO_URLS = [];
    let currentCh = 0;
    let chTime = 0; // seconds inside current chapter
    let isPlaying = false; // starts ready (or silent preview); user gesture unlocks synced Breeze-TTS-2 narration
    let isEnded = false;
    let voiceUnlocked = false;
    let isMuted = false;
    let autoAdvance = true;
    let captionsOn = true;
    let speedIdx = 1;
    const SPEEDS = [0.85, 1.0, 1.25];
    let camAnim = null;
    let activeBeatIdx = -1;
    let userOrbitedBeat = -1;

    const archCallout = document.getElementById("arch-callout");
    const archLeaderSvg = document.getElementById("arch-leader-svg");
    const archLeaderLine = document.getElementById("arch-leader-line");
    const archLeaderRing = document.getElementById("arch-leader-ring");
    const archLeaderDot = document.getElementById("arch-leader-dot");
    const acBadge = document.getElementById("ac-badge");
    const acTitle = document.getElementById("ac-title");
    const acPath = document.getElementById("ac-path");
    const acFormula = document.getElementById("ac-formula");
    const acBullets = document.getElementById("ac-bullets");
    let lastCalloutRect = null;

    const ICONS = {
      play: '${SVG.play}',
      pause: '${SVG.pause}',
      replay: '${SVG.replay}',
      volOn: '${SVG.volOn}',
      volOff: '${SVG.volOff}',
    };

    const audioEl = document.getElementById("narration-audio");
    const hudStep = document.getElementById("hud-step");
    const hudPhaseName = document.getElementById("hud-phase-name");
    const hudFormula = document.getElementById("hud-formula");
    const hudCaption = document.getElementById("hud-caption");
    const scrubber = document.getElementById("scrubber");
    const beatTicks = document.getElementById("beat-ticks");
    const timeReadout = document.getElementById("time-readout");
    const btnPlay = document.getElementById("btn-play");
    const btnPrev = document.getElementById("btn-prev");
    const btnNext = document.getElementById("btn-next");
    const btnMute = document.getElementById("btn-mute");
    const btnSpeed = document.getElementById("btn-speed");
    const btnAuto = document.getElementById("btn-auto");
    const btnCc = document.getElementById("btn-cc");
    const btnHeroNarrate = document.getElementById("btn-hero-narrate");
    const heroCtaLabel = document.getElementById("hero-cta-label");
    const subStrip = document.getElementById("subtitle-strip");
    const subCopy = document.getElementById("sub-copy");
    const eqBarsWrap = document.getElementById("eq-bars");
    const eqBars = Array.from(eqBarsWrap.querySelectorAll("span"));
    const audioAlert = document.getElementById("audio-alert");
    const audioAlertMsg = document.getElementById("audio-alert-msg");
    const btnAudioRetry = document.getElementById("btn-audio-retry");
    const liveDot = document.getElementById("live-dot");
    const scriptState = document.getElementById("script-state");
    const codeAnchor = document.getElementById("code-anchor");
    const chTitle = document.getElementById("ch-title");
    const chLead = document.getElementById("ch-lead");
    const beatList = document.getElementById("beat-list");
    const labBox = document.getElementById("lab-box");
    const cinemaCard = document.querySelector(".cinema-card");

    // Web Audio AnalyserNode for real-time voice level meter (lazily created on user gesture)
    let audioCtx = null;
    let analyser = null;
    let freqBuf = null;
    function ensureAnalyser() {
      if (analyser || prefersReducedMotion) return;
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      try {
        audioCtx = new AC();
        const src = audioCtx.createMediaElementSource(audioEl);
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 64;
        analyser.smoothingTimeConstant = 0.72;
        src.connect(analyser);
        analyser.connect(audioCtx.destination);
        freqBuf = new Uint8Array(analyser.frequencyBinCount);
      } catch (_) {
        analyser = null;
      }
    }

    function fmtClock(sec) {
      const s = Math.max(0, Math.floor(sec));
      const m = Math.floor(s / 60);
      const r = s % 60;
      return String(m).padStart(2, "0") + ":" + String(r).padStart(2, "0");
    }

    function getChapterAudioMeta(chIdx) {
      return NARRATION_DATA?.chapters?.[chIdx] || null;
    }

    function getChapterDur(chIdx) {
      const m = getChapterAudioMeta(chIdx);
      return m ? m.duration : CHAPTERS[chIdx].dur;
    }

    // Exact bidirectional mapping between real Breeze-TTS-2 seconds and normalized 3D beat timeline u ∈ [0, 1]
    function secToU(chIdx, sec) {
      const m = getChapterAudioMeta(chIdx);
      if (!m || !m.cues || m.cues.length === 0) {
        return clamp01(sec / CHAPTERS[chIdx].dur);
      }
      const cues = m.cues;
      if (sec <= 0) return 0;
      if (sec >= m.duration) return 1;
      for (let i = 0; i < cues.length; i++) {
        const c = cues[i];
        if (sec <= c.end || i === cues.length - 1) {
          const span = Math.max(0.05, c.end - c.start);
          const frac = clamp01((sec - c.start) / span);
          return clamp01(c.u0 + frac * (c.u1 - c.u0));
        }
      }
      return 1;
    }

    function uToSec(chIdx, u) {
      const m = getChapterAudioMeta(chIdx);
      const uu = clamp01(u);
      if (!m || !m.cues || m.cues.length === 0) {
        return uu * CHAPTERS[chIdx].dur;
      }
      const cues = m.cues;
      for (let i = 0; i < cues.length; i++) {
        const c = cues[i];
        if (uu <= c.u1 || i === cues.length - 1) {
          const span = Math.max(0.001, c.u1 - c.u0);
          const frac = clamp01((uu - c.u0) / span);
          return c.start + frac * (c.end - c.start);
        }
      }
      return m.duration;
    }

    function getCueIndexAtSec(chIdx, sec) {
      const m = getChapterAudioMeta(chIdx);
      if (!m || !m.cues) {
        const ch = CHAPTERS[chIdx];
        const u = clamp01(sec / ch.dur);
        let idx = 0;
        for (let i = 0; i < ch.beats.length; i++) if (u >= ch.beats[i].t0) idx = i;
        return idx;
      }
      let idx = 0;
      for (let i = 0; i < m.cues.length; i++) {
        if (sec >= m.cues[i].start - 0.03) idx = i;
      }
      return idx;
    }

    function loadChapterAudio(chIdx, targetSec = 0) {
      const url = AUDIO_URLS[chIdx];
      audioAlert.classList.remove("show");
      if (!url) return;
      const clamped = Math.max(0, Math.min(targetSec, Math.max(0, getChapterDur(chIdx) - 0.04)));
      audioEl.dataset.pendingSeek = String(clamped);
      if (audioEl.dataset.ch !== String(chIdx)) {
        audioEl.pause();
        audioEl.src = url;
        audioEl.dataset.ch = String(chIdx);
        audioEl.load();
      }
      audioEl.muted = isMuted;
      audioEl.playbackRate = SPEEDS[speedIdx];
      const applySeek = () => {
        const want = Number(audioEl.dataset.pendingSeek);
        if (!Number.isFinite(want)) return;
        try {
          const cap = Math.max(0, (audioEl.duration || getChapterDur(chIdx)) - 0.04);
          audioEl.currentTime = Math.max(0, Math.min(want, cap));
          delete audioEl.dataset.pendingSeek;
        } catch (_) {}
      };
      if (audioEl.readyState >= 1) applySeek();
      else audioEl.addEventListener("loadedmetadata", applySeek, { once: true });
    }

    async function startAudioPlayback() {
      if (!AUDIO_URLS[currentCh]) return false;
      ensureAnalyser();
      if (audioCtx && audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
      audioEl.muted = isMuted;
      audioEl.playbackRate = SPEEDS[speedIdx];
      try {
        await audioEl.play();
        voiceUnlocked = true;
        audioAlert.classList.remove("show");
        syncPlayUI();
        return true;
      } catch (err) {
        const blocked = err && (err.name === "NotAllowedError" || err.name === "AbortError");
        audioAlertMsg.textContent = blocked ? "浏览器拦截了自动发声，点右侧按钮开启语音讲解" : "音频播放暂不可用，画面已切为静音动画";
        audioAlert.classList.add("show");
        syncPlayUI();
        return false;
      }
    }

    audioEl.addEventListener("error", () => {
      audioAlertMsg.textContent = "当前章节语音轨道解码失败，画面可继续静音播放";
      audioAlert.classList.add("show");
    });

    audioEl.addEventListener("ended", () => {
      if (!isPlaying) return;
      if (autoAdvance && currentCh < CHAPTERS.length - 1) {
        chTabCtrl.setSelected(chTabCtrl.tabs[currentCh + 1], false, { keepPlaying: true, useTransition: true });
      } else {
        isPlaying = false;
        isEnded = true;
        chTime = getChapterDur(currentCh);
        syncPlayUI();
      }
    });

    function flyTo(pos, target) {
      if (prefersReducedMotion) {
        camera.position.set(...pos);
        controls.target.set(...target);
        controls.update();
        camAnim = null;
        return;
      }
      camAnim = {
        t: 0, dur: 0.72,
        fromPos: camera.position.clone(), toPos: new THREE.Vector3(...pos),
        fromTarget: controls.target.clone(), toTarget: new THREE.Vector3(...target),
      };
    }
    controls.addEventListener("start", () => {
      camAnim = null;
      if (currentCh === 5) userOrbitedBeat = activeBeatIdx;
    });

    function triggerBoundaryBump(dir) {
      if (prefersReducedMotion) return;
      const cls = dir < 0 ? "bump-left" : "bump-right";
      cinemaCard.classList.remove("bump-left", "bump-right");
      void cinemaCard.offsetWidth;
      cinemaCard.classList.add(cls);
      window.setTimeout(() => cinemaCard.classList.remove(cls), 260);
    }

    function renderLabForChapter(idx) {
      if (idx === 2) {
        const lams = ["0.03", "0.30", "3.0", "30.0"];
        const ranks = ["r = 16", "r = 48", "r = 96"];
        labBox.innerHTML = \`
          <div class="lab-head">交互实验 · 闭式岭回归与降秩 SVD<span>拖动更新 3D 子空间</span></div>
          <div class="lab-control">
            <div class="lab-row"><label for="sl-lam"><strong>岭正则强度 λ</strong></label><span class="lab-val num" id="lv-lam">λ = \${lams[LAB.ridgeLambda]}</span></div>
            <input type="range" id="sl-lam" min="0" max="3" step="1" value="\${LAB.ridgeLambda}">
          </div>
          <div class="lab-control">
            <div class="lab-row"><label for="sl-rank"><strong>低秩子空间维度 r</strong></label><span class="lab-val amber num" id="lv-rank">\${ranks[LAB.svdRank]}</span></div>
            <input type="range" id="sl-rank" min="0" max="2" step="1" value="\${LAB.svdRank}">
          </div>\`;
        document.getElementById("sl-lam").addEventListener("input", (e) => {
          LAB.ridgeLambda = Number(e.target.value);
          document.getElementById("lv-lam").textContent = "λ = " + lams[LAB.ridgeLambda];
        });
        document.getElementById("sl-rank").addEventListener("input", (e) => {
          LAB.svdRank = Number(e.target.value);
          document.getElementById("lv-rank").textContent = ranks[LAB.svdRank];
        });
      } else if (idx === 3) {
        labBox.innerHTML = \`
          <div class="lab-head">交互实验 · 路由门控斜率与阈值<span>拖动更新切割面与曲带</span></div>
          <div class="lab-control">
            <div class="lab-row"><label for="sl-s"><strong>门控斜率 s</strong></label><span class="lab-val num" id="lv-s">s = \${LAB.routeSlope.toFixed(1)}</span></div>
            <input type="range" id="sl-s" min="4" max="18" step="1" value="\${LAB.routeSlope}">
          </div>
          <div class="lab-control">
            <div class="lab-row"><label for="sl-tau"><strong>路由阈值 τ</strong></label><span class="lab-val amber num" id="lv-tau">τ = \${LAB.routeTau.toFixed(2)}</span></div>
            <input type="range" id="sl-tau" min="20" max="75" step="5" value="\${Math.round(LAB.routeTau * 100)}">
          </div>\`;
        document.getElementById("sl-s").addEventListener("input", (e) => {
          LAB.routeSlope = Number(e.target.value);
          document.getElementById("lv-s").textContent = "s = " + LAB.routeSlope.toFixed(1);
        });
        document.getElementById("sl-tau").addEventListener("input", (e) => {
          LAB.routeTau = Number(e.target.value) / 100;
          document.getElementById("lv-tau").textContent = "τ = " + LAB.routeTau.toFixed(2);
        });
      } else if (idx === 4) {
        const pt = GAMMA_CURVE[LAB.gammaIdx];
        labBox.innerHTML = \`
          <div class="lab-head">交互实验 · 双通道与 KL12 搜索<span>实测 voice_style_report.json</span></div>
          <div class="seg-group">
            <button type="button" class="seg-btn safe" data-m="inplace" aria-pressed="\${LAB.forkMode === "inplace"}">A. 无 norm 原位 97 神经元</button>
            <button type="button" class="seg-btn danger" data-m="sandwich" aria-pressed="\${LAB.forkMode === "sandwich"}">B. 有 norm 球面扭曲与绕行</button>
          </div>
          <div class="lab-control">
            <div class="lab-row"><label for="sl-g"><strong>DepthDecoder L0 写入强度 γ</strong></label><span class="lab-val \${pt.g === 1.5 ? "emerald" : pt.g > 1.5 ? "crimson" : "amber"} num" id="lv-g">γ = \${pt.g.toFixed(2)} · \${pt.note}</span></div>
            <input type="range" id="sl-g" min="0" max="7" step="1" value="\${LAB.gammaIdx}">
          </div>
          <div class="metrics-strip num">
            <div class="m-cell"><span>L0 KL12</span><strong id="m-kl">\${pt.kl.toFixed(4)}</strong></div>
            <div class="m-cell"><span>KL 变化</span><strong id="m-drop">\${pt.drop}</strong></div>
            <div class="m-cell"><span>L1 / L2</span><strong>γ = 0 放弃</strong></div>
          </div>\`;
        labBox.querySelectorAll("button").forEach((b) => {
          b.addEventListener("click", () => {
            LAB.forkMode = LAB.forkMode === b.dataset.m ? "auto" : b.dataset.m;
            if (LAB.forkMode === "inplace") seekChapterSec(uToSec(4, 0.40));
            if (LAB.forkMode === "sandwich") seekChapterSec(uToSec(4, 0.84));
            renderLabForChapter(4);
          });
        });
        document.getElementById("sl-g").addEventListener("input", (e) => {
          LAB.gammaIdx = Number(e.target.value);
          LAB.forkMode = "inplace";
          seekChapterSec(uToSec(4, 0.42));
          renderLabForChapter(4);
        });
      } else if (idx === 5) {
        labBox.innerHTML = \`
          <div class="lab-head">交互实验 · 特写跟随、写回通道与轮次<span>零弧线 · 零交叉 · 零穿模</span></div>
          <div class="seg-group">
            <button type="button" class="seg-btn safe" data-follow="1" aria-pressed="\${LAB.archFollow}">跟随特写（凑近讲解）</button>
            <button type="button" class="seg-btn" data-follow="0" aria-pressed="\${!LAB.archFollow}">全局总览视角</button>
          </div>
          <div class="seg-group" style="grid-template-columns:1fr 1fr 1fr;">
            <button type="button" class="seg-btn" data-t="both" aria-pressed="\${LAB.archTarget === "both"}">双通道写回</button>
            <button type="button" class="seg-btn safe" data-t="inplace" aria-pressed="\${LAB.archTarget === "inplace"}">DD L0 原位</button>
            <button type="button" class="seg-btn" data-t="rekeybank" aria-pressed="\${LAB.archTarget === "rekeybank"}">24 层后置分支</button>
          </div>
          <div class="lab-control">
            <div class="lab-row"><label for="sl-rnd"><strong>外环演化轮次</strong></label><span class="lab-val num" id="lv-rnd">第 \${LAB.outerRound} 轮 · 从 M₀ 重拟</span></div>
            <input type="range" id="sl-rnd" min="1" max="3" step="1" value="\${LAB.outerRound}">
          </div>\`;
        labBox.querySelectorAll("button[data-follow]").forEach((b) => {
          b.addEventListener("click", () => {
            LAB.archFollow = b.dataset.follow === "1";
            userOrbitedBeat = -1;
            const bNow = CHAPTERS[5].beats[Math.max(0, activeBeatIdx)];
            if (LAB.archFollow && bNow?.cam) flyTo(bNow.cam.pos, bNow.cam.target);
            else flyTo(CHAPTERS[5].cam.pos, CHAPTERS[5].cam.target);
            renderLabForChapter(5);
          });
        });
        labBox.querySelectorAll("button[data-t]").forEach((b) => {
          b.addEventListener("click", () => {
            LAB.archTarget = b.dataset.t;
            seekChapterSec(uToSec(5, 0.80));
            renderLabForChapter(5);
          });
        });
        document.getElementById("sl-rnd").addEventListener("input", (e) => {
          LAB.outerRound = Number(e.target.value);
          document.getElementById("lv-rnd").textContent = "第 " + LAB.outerRound + " 轮 · 从 M₀ 重拟";
        });
      } else if (idx === 0) {
        labBox.innerHTML = \`
          <div class="lab-head">交互实验 · 双外环确定性反事实<span>切换查看两条闭环</span></div>
          <div class="seg-group">
            <button type="button" class="seg-btn safe" data-loop="speech" aria-pressed="\${LAB.outerLoop === "speech"}">语音环 (TTS ↔ ASR)</button>
            <button type="button" class="seg-btn" data-loop="script" aria-pressed="\${LAB.outerLoop === "script"}">脚本视觉 (Forma/3D)</button>
          </div>
          <div class="metrics-strip num">
            <div class="m-cell"><span>有效差滤网</span><strong>S 败 ∧ T 胜</strong></div>
            <div class="m-cell"><span>硬弱项处理</span><strong>红槽隔离</strong></div>
            <div class="m-cell"><span>留出终审集</span><strong>仅外部/真人</strong></div>
          </div>\`;
        labBox.querySelectorAll("button").forEach((b) => {
          b.addEventListener("click", () => {
            LAB.outerLoop = b.dataset.loop;
            seekChapterSec(uToSec(0, 0.72));
            renderLabForChapter(0);
          });
        });
      } else {
        const statsByCh = {
          1: [["翻转次数", "20,000"], ["显著门槛", "p_Holm ≤ 0.05"], ["外部模型", "只供上下文"]],
        };
        const rows = statsByCh[idx] || statsByCh[1];
        labBox.innerHTML = \`
          <div class="lab-head">本章关键常数<span>对应仓库实测配置</span></div>
          <div class="metrics-strip num">
            \${rows.map(([k, v]) => \`<div class="m-cell"><span>\${k}</span><strong>\${v}</strong></div>\`).join("")}
          </div>\`;
      }
    }

    function updateBeatHUD(u, sec) {
      const ch = CHAPTERS[currentCh];
      const meta = getChapterAudioMeta(currentCh);
      const bIdx = getCueIndexAtSec(currentCh, sec);
      const beat = ch.beats[bIdx];

      if (bIdx !== activeBeatIdx) {
        activeBeatIdx = bIdx;
        hudStep.textContent = \`第 \${currentCh + 1} 章 · 第 \${bIdx + 1}/\${ch.beats.length} 步\`;
        hudPhaseName.textContent = beat.name;
        hudFormula.innerHTML = beat.formula;
        hudCaption.textContent = beat.caption;
        const cue = meta?.cues?.[bIdx];
        subCopy.textContent = cue ? cue.caption : beat.caption;

        if (currentCh === 5 && beat.path) {
          const isOverview = !beat.focusParts;
          archCallout.style.setProperty("--ac", beat.accent || "#22d3ee");
          acBadge.textContent = \`\${bIdx + 1}/\${ch.beats.length} \${isOverview ? "全局" : "特写"}\`;
          acTitle.textContent = beat.name;
          acPath.textContent = beat.path;
          acFormula.innerHTML = beat.formula;
          acBullets.innerHTML = (beat.bullets || []).map((li) => \`<li>\${li}</li>\`).join("");
          archCallout.classList.add("show");
          if (LAB.archFollow && beat.cam && userOrbitedBeat !== bIdx) {
            flyTo(beat.cam.pos, beat.cam.target);
          }
        }
        // Keep active beat visible inside scrollable sidebar without scrolling outer page
        const scBody = beatList.closest(".script-body");
        const activeLi = beatList.children[bIdx];
        if (scBody && activeLi) {
          const top = activeLi.offsetTop;
          const bottom = top + activeLi.offsetHeight;
          if (top < scBody.scrollTop + 12) scBody.scrollTop = Math.max(0, top - 16);
          else if (bottom > scBody.scrollTop + scBody.clientHeight - 16) scBody.scrollTop = bottom - scBody.clientHeight + 24;
        }
      }

      const items = beatList.querySelectorAll(".beat-item");
      items.forEach((el, i) => {
        const isAct = i === bIdx;
        el.classList.toggle("active", isAct);
        const progEl = el.querySelector(".beat-prog");
        if (progEl) {
          let p = 0;
          if (i < bIdx) p = 1;
          else if (isAct) {
            const cue = meta?.cues?.[i];
            if (cue) p = clamp01((sec - cue.start) / Math.max(0.05, cue.end - cue.start));
            else p = clamp01((u - ch.beats[i].t0) / Math.max(0.01, ch.beats[i].t1 - ch.beats[i].t0));
          }
          progEl.style.transform = "scaleY(" + p.toFixed(3) + ")";
        }
      });
    }

    function seekChapterSec(sec) {
      const dur = getChapterDur(currentCh);
      chTime = Math.max(0, Math.min(sec, dur));
      isEnded = false;
      if (AUDIO_URLS[currentCh] && audioEl.dataset.ch === String(currentCh)) {
        try {
          if (audioEl.readyState >= 1) {
            audioEl.currentTime = Math.min(chTime, Math.max(0, (audioEl.duration || dur) - 0.04));
          }
        } catch (_) {}
      }
      const u = secToU(currentCh, chTime);
      updateBeatHUD(u, chTime);
    }

    function renderChapterScriptDOM(idx) {
      const ch = CHAPTERS[idx];
      const meta = getChapterAudioMeta(idx);
      const dur = getChapterDur(idx);

      codeAnchor.textContent = ch.anchor;
      chTitle.textContent = ch.title;
      chLead.textContent = ch.lead;

      beatList.innerHTML = ch.beats
        .map((b, i) => {
          const cue = meta?.cues?.[i];
          const stamp = cue ? fmtClock(cue.start) : Math.round(b.t0 * 100) + "%";
          const startSec = cue ? cue.start : b.t0 * dur;
          return \`<li class="beat-item"><span class="beat-prog" aria-hidden="true"></span><button type="button" class="beat-btn" data-sec="\${startSec.toFixed(3)}"><div class="beat-top"><span>\${i + 1}. \${b.name}</span><span class="num">\${stamp}</span></div><p class="beat-desc">\${b.caption}</p></button></li>\`;
        })
        .join("");

      beatList.querySelectorAll(".beat-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          userOrbitedBeat = -1;
          seekChapterSec(Number(btn.dataset.sec));
          if (!isPlaying) {
            isPlaying = true;
            startAudioPlayback();
          }
          syncPlayUI();
        });
      });

      // Render beat tick marks along scrubber rail
      beatTicks.innerHTML = ch.beats
        .map((b, i) => {
          if (i === 0) return "";
          const cue = meta?.cues?.[i];
          const pct = cue ? (cue.start / dur) * 100 : b.t0 * 100;
          return \`<span style="left:\${pct.toFixed(2)}%"></span>\`;
        })
        .join("");
    }

    function selectChapter(idx, opts = {}) {
      const { resetTime = true, startSec = 0, keepPlaying = isPlaying, useTransition = false, focusTitle = false } = opts;
      currentCh = Math.max(0, Math.min(CHAPTERS.length - 1, idx));
      if (resetTime) chTime = Math.max(0, Math.min(startSec, getChapterDur(currentCh)));
      isEnded = false;
      activeBeatIdx = -1;
      userOrbitedBeat = -1;

      const ch = CHAPTERS[currentCh];
      chapterRoots.forEach((root, i) => { root.visible = i === currentCh; });
      stageWrap.classList.toggle("arch-focus-mode", currentCh === 5);
      if (currentCh !== 5) {
        archCallout.classList.remove("show");
        lastCalloutRect = null;
      }

      btnPrev.setAttribute("aria-disabled", String(currentCh === 0));
      btnNext.setAttribute("aria-disabled", String(currentCh === CHAPTERS.length - 1));

      const applyDOM = () => {
        renderChapterScriptDOM(currentCh);
        renderLabForChapter(currentCh);
      };
      if (useTransition && document.startViewTransition && !prefersReducedMotion) {
        const vt = document.startViewTransition(applyDOM);
        if (focusTitle) vt.finished.finally(() => chTitle.focus({ preventScroll: true }));
      } else {
        applyDOM();
        if (focusTitle) chTitle.focus({ preventScroll: true });
      }

      setSceneTags(CHAPTER_TAGS[currentCh]);
      flyTo(ch.cam.pos, ch.cam.target);
      loadChapterAudio(currentCh, chTime);
      updateBeatHUD(secToU(currentCh, chTime), chTime);

      if (keepPlaying) {
        isPlaying = true;
        startAudioPlayback();
      } else {
        audioEl.pause();
      }
      syncPlayUI();
    }

    function syncPlayUI() {
      const audioLive = isPlaying && !audioEl.paused && !isMuted && Boolean(AUDIO_URLS[currentCh]);
      btnPlay.innerHTML = isEnded ? ICONS.replay : (isPlaying ? ICONS.pause : ICONS.play);
      btnPlay.setAttribute("aria-label", isEnded ? "重播全片语音讲解" : (isPlaying ? "暂停语音讲解" : "播放语音讲解"));

      btnHeroNarrate.setAttribute("aria-pressed", String(isPlaying));
      btnHeroNarrate.querySelector(".cta-icon").innerHTML = isPlaying ? ICONS.pause : ICONS.play;
      heroCtaLabel.textContent = isEnded
        ? "重播全片语音讲解"
        : (isPlaying ? (isMuted ? "静音动画播放中" : "暂停语音讲解") : "播放全片语音讲解");

      liveDot.classList.toggle("paused", !isPlaying);
      if (isEnded) {
        scriptState.textContent = "全 6 章讲解已播完";
      } else if (audioLive) {
        scriptState.textContent = "语音讲解同步播放中";
      } else if (isPlaying) {
        scriptState.textContent = isMuted ? "静音动画播放中" : "动画播放中（等待语音）";
      } else {
        scriptState.textContent = "已暂停 · 点击播放或拖时间轴";
      }

      btnMute.setAttribute("aria-pressed", String(isMuted));
      btnMute.innerHTML = (isMuted ? ICONS.volOff : ICONS.volOn) + "<span>" + (isMuted ? "静音" : "有声") + "</span>";
      btnAuto.setAttribute("aria-pressed", String(autoAdvance));
      btnCc.setAttribute("aria-pressed", String(captionsOn));
      subStrip.classList.toggle("captions-off", !captionsOn);
      eqBarsWrap.classList.toggle("speaking", audioLive);
    }

    async function togglePlayNarration() {
      if (isEnded) {
        isEnded = false;
        isPlaying = true;
        chTabCtrl.setSelected(chTabCtrl.tabs[0], false, { keepPlaying: true, useTransition: true });
        return;
      }
      if (isPlaying) {
        isPlaying = false;
        audioEl.pause();
        syncPlayUI();
      } else {
        isPlaying = true;
        loadChapterAudio(currentCh, chTime);
        await startAudioPlayback();
        syncPlayUI();
      }
    }

    btnPlay.addEventListener("click", togglePlayNarration);
    btnHeroNarrate.addEventListener("click", togglePlayNarration);
    btnAudioRetry.addEventListener("click", async () => {
      isMuted = false;
      isPlaying = true;
      loadChapterAudio(currentCh, chTime);
      await startAudioPlayback();
      syncPlayUI();
    });

    btnPrev.addEventListener("click", () => {
      if (currentCh === 0) {
        triggerBoundaryBump(-1);
        return;
      }
      chTabCtrl.setSelected(chTabCtrl.tabs[currentCh - 1], false, { keepPlaying: isPlaying, useTransition: true, focusTitle: true });
    });
    btnNext.addEventListener("click", () => {
      if (currentCh === CHAPTERS.length - 1) {
        triggerBoundaryBump(1);
        return;
      }
      chTabCtrl.setSelected(chTabCtrl.tabs[currentCh + 1], false, { keepPlaying: isPlaying, useTransition: true, focusTitle: true });
    });

    btnMute.addEventListener("click", () => {
      isMuted = !isMuted;
      audioEl.muted = isMuted;
      if (!isMuted && isPlaying && audioEl.paused) startAudioPlayback();
      syncPlayUI();
    });
    btnSpeed.addEventListener("click", () => {
      speedIdx = (speedIdx + 1) % SPEEDS.length;
      const r = SPEEDS[speedIdx];
      audioEl.playbackRate = r;
      btnSpeed.textContent = r.toFixed(r === 1 ? 1 : 2).replace(/\.00$/, ".0") + "×";
    });
    btnAuto.addEventListener("click", () => {
      autoAdvance = !autoAdvance;
      syncPlayUI();
    });
    btnCc.addEventListener("click", () => {
      captionsOn = !captionsOn;
      syncPlayUI();
    });

    scrubber.addEventListener("input", () => {
      const dur = getChapterDur(currentCh);
      seekChapterSec((Number(scrubber.value) / 1000) * dur);
    });

    const btnLabels = document.getElementById("btn-labels");
    btnLabels.addEventListener("click", () => {
      const next = btnLabels.getAttribute("aria-pressed") !== "true";
      btnLabels.setAttribute("aria-pressed", String(next));
      labelLayer.classList.toggle("hidden", !next);
    });
    document.getElementById("btn-cam-reset").addEventListener("click", () => {
      userOrbitedBeat = -1;
      const ch = CHAPTERS[currentCh];
      const bNow = ch.beats[Math.max(0, activeBeatIdx)];
      if (currentCh === 5 && LAB.archFollow && bNow?.cam) flyTo(bNow.cam.pos, bNow.cam.target);
      else flyTo(ch.cam.pos, ch.cam.target);
    });

    // Clickable transcript timestamps jump directly to chapter + beat and start narrated playback
    document.querySelectorAll(".tr-jump").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cIdx = Number(btn.dataset.ch);
        const bIdx = Number(btn.dataset.beat);
        const meta = getChapterAudioMeta(cIdx);
        const targetSec = meta?.cues?.[bIdx]?.start ?? 0;
        isPlaying = true;
        chTabCtrl.setSelected(chTabCtrl.tabs[cIdx], false, { resetTime: true, startSec: targetSec, keepPlaying: true, useTransition: true });
        document.getElementById("cinema").scrollIntoView({ behavior: prefersReducedMotion ? "auto" : "smooth", block: "start" });
      });
    });

    // Global keyboard shortcuts (never hijack inputs, sliders, tabs, or buttons)
    document.addEventListener("keydown", (e) => {
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON" || tag === "SUMMARY") return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlayNarration();
      } else if (e.key === "m" || e.key === "M") {
        btnMute.click();
      } else if (e.key === "c" || e.key === "C") {
        btnCc.click();
      }
    });

    // =========================================================================
    // 7. MODERN WEB GUIDANCE TABS (focusgroup + sliding ink bar + beforematch)
    // =========================================================================
    function wireTablist(tablistEl, onSelect) {
      const tabs = Array.from(tablistEl.querySelectorAll("button"));
      const ink = tablistEl.querySelector(".tab-ink");
      const hasNative = Object.hasOwn(HTMLElement.prototype, "focusGroup");

      function moveInk(targetTab, instant = false) {
        if (!ink || !targetTab) return;
        if (instant) ink.classList.add("instant");
        else ink.classList.remove("instant");
        const accent = getComputedStyle(targetTab).getPropertyValue("--tab-accent").trim() || "var(--cyan)";
        ink.style.backgroundColor = accent;
        ink.style.width = Math.max(0, targetTab.offsetWidth - 16) + "px";
        ink.style.transform = "translateX(" + (targetTab.offsetLeft + 8) + "px)";
        if (instant) {
          void ink.offsetWidth;
          ink.classList.remove("instant");
        }
      }

      function setSelected(targetTab, focusIt = false, extraOpts = undefined) {
        for (const t of tabs) {
          const sel = t === targetTab;
          t.setAttribute("aria-selected", String(sel));
          t.toggleAttribute("focusgroupstart", sel);
          if (!hasNative) t.tabIndex = sel ? 0 : -1;
        }
        targetTab.scrollIntoView({ block: "nearest", inline: "center", container: "nearest" });
        moveInk(targetTab, extraOpts?.instant === true);
        if (focusIt) targetTab.focus();
        onSelect(targetTab, extraOpts);
      }

      if (!hasNative) {
        tablistEl.setAttribute("role", "tablist");
        for (const t of tabs) {
          t.setAttribute("role", "tab");
          t.tabIndex = t.getAttribute("aria-selected") === "true" ? 0 : -1;
        }
      }

      tablistEl.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (b && tabs.includes(b)) setSelected(b, false, { keepPlaying: isPlaying, useTransition: true });
      });
      tablistEl.addEventListener("keydown", (e) => {
        const i = tabs.indexOf(document.activeElement);
        if (i === -1) return;
        let next = -1;
        if (e.key === "ArrowRight") next = (i + 1) % tabs.length;
        else if (e.key === "ArrowLeft") next = (i - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = tabs.length - 1;
        if (next !== -1) { e.preventDefault(); setSelected(tabs[next], true, { keepPlaying: isPlaying, useTransition: true }); }
      });

      new ResizeObserver(() => {
        const active = tabs.find((t) => t.getAttribute("aria-selected") === "true");
        if (active) moveInk(active, true);
      }).observe(tablistEl);

      if (!CSS.supports("animation-timeline", "scroll()")) {
        const first = tabs[0], last = tabs[tabs.length - 1];
        if (first && last) {
          const io = new IntersectionObserver((entries) => {
            for (const entry of entries) {
              tablistEl.classList.toggle(entry.target === first ? "more-start" : "more-end", entry.intersectionRatio < 1);
            }
          }, { root: tablistEl, threshold: 1, rootMargin: "1px" });
          io.observe(first);
          io.observe(last);
        }
      }
      const initial = tabs.find((t) => t.getAttribute("aria-selected") === "true") || tabs[0];
      if (initial) requestAnimationFrame(() => moveInk(initial, true));
      return { tabs, setSelected, moveInk };
    }

    const chTabCtrl = wireTablist(document.getElementById("chapter-tablist"), (btn, extraOpts) => {
      selectChapter(Number(btn.dataset.ch), extraOpts || { resetTime: true, keepPlaying: isPlaying, useTransition: true });
    });

    const refPanels = [
      document.getElementById("rpanel-1"),
      document.getElementById("rpanel-2"),
      document.getElementById("rpanel-3"),
    ];
    const refTabCtrl = wireTablist(document.getElementById("ref-tablist"), (btn) => {
      const idx = refTabCtrl.tabs.indexOf(btn);
      refPanels.forEach((p, i) => {
        if (i === idx) { p.removeAttribute("hidden"); p.tabIndex = 0; }
        else { p.hidden = "until-found"; p.removeAttribute("tabindex"); }
      });
    });
    refPanels.forEach((p, i) => {
      p.addEventListener("beforematch", () => refTabCtrl.setSelected(refTabCtrl.tabs[i]));
    });

    // =========================================================================
    // 8. LOAD EMBEDDED FORMA KIT & START EFFICIENT RENDER LOOP
    // =========================================================================
    function decodeB64(b64) {
      const bin = atob(b64.trim());
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out.buffer;
    }

    function syncSize() {
      const w = stageWrap.clientWidth || 860;
      const h = stageWrap.clientHeight || 560;
      const aspect = w / h;
      camera.aspect = aspect;
      camera.fov = aspect < 1.0 ? Math.min(56, 40 / Math.pow(aspect, 0.42)) : 40;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    }
    new ResizeObserver(syncSize).observe(stageWrap);
    syncSize();

    let rafId = null;
    let isSkipped = false;
    let elapsed = 0;
    const clock = new THREE.Clock();
    const tmpP = new THREE.Vector3();

    function startLoop() {
      if (rafId !== null || isSkipped || document.hidden) return;
      clock.start();
      rafId = requestAnimationFrame(tick);
    }
    function stopLoop() {
      if (rafId !== null) { cancelAnimationFrame(rafId); rafId = null; }
      clock.stop();
    }

    // Direct listener on content-visibility: auto element (Modern Web Guidance)
    stageWrap.addEventListener("contentvisibilityautostatechange", (event) => {
      isSkipped = Boolean(event.skipped);
      if (isSkipped) stopLoop();
      else startLoop();
    });
    if (!("contentVisibility" in document.documentElement.style)) {
      new IntersectionObserver((entries) => {
        isSkipped = !entries.some((e) => e.isIntersecting);
        if (isSkipped) stopLoop();
        else startLoop();
      }, { rootMargin: "200px" }).observe(stageWrap);
    }
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) stopLoop();
      else startLoop();
    });

    function tick() {
      rafId = requestAnimationFrame(tick);
      const dt = Math.min(clock.getDelta(), 0.05);
      elapsed += dt;

      if (camAnim) {
        camAnim.t += dt;
        const u = Math.min(camAnim.t / camAnim.dur, 1);
        const ease = 1 - Math.pow(1 - u, 3);
        camera.position.lerpVectors(camAnim.fromPos, camAnim.toPos, ease);
        controls.target.lerpVectors(camAnim.fromTarget, camAnim.toTarget, ease);
        if (u >= 1) camAnim = null;
      }
      controls.update();

      const dur = getChapterDur(currentCh);
      const audioLive = isPlaying && !audioEl.paused && !audioEl.ended && Boolean(AUDIO_URLS[currentCh]);

      if (isPlaying && chapterUpdaters.length > 0) {
        if (audioLive && audioEl.dataset.ch === String(currentCh)) {
          chTime = Math.min(dur, audioEl.currentTime);
        } else {
          chTime += dt * SPEEDS[speedIdx];
          if (chTime >= dur) {
            if (autoAdvance && currentCh < CHAPTERS.length - 1) {
              chTabCtrl.setSelected(chTabCtrl.tabs[currentCh + 1], false, { keepPlaying: true, useTransition: true });
            } else {
              chTime = dur;
              isPlaying = false;
              isEnded = true;
              syncPlayUI();
            }
          }
        }
      }

      // Live audio equalizer bars (Web Audio AnalyserNode or calm idle state)
      if (audioLive && !isMuted && !prefersReducedMotion) {
        if (analyser && freqBuf) {
          analyser.getByteFrequencyData(freqBuf);
          for (let i = 0; i < eqBars.length; i++) {
            const v = freqBuf[i * 2 + 1] / 255;
            eqBars[i].style.height = Math.round(18 + v * 82) + "%";
          }
        } else {
          for (let i = 0; i < eqBars.length; i++) {
            const wave = 0.5 + 0.5 * Math.sin(elapsed * (7.5 + i * 1.4) + i * 1.1);
            eqBars[i].style.height = Math.round(24 + wave * 68) + "%";
          }
        }
      } else {
        for (let i = 0; i < eqBars.length; i++) eqBars[i].style.height = "22%";
      }

      const u = secToU(currentCh, chTime);
      scrubber.value = String(Math.round((chTime / Math.max(0.01, dur)) * 1000));
      timeReadout.textContent = \`\${fmtClock(chTime)} / \${fmtClock(dur)}\`;
      updateBeatHUD(u, chTime);

      if (chapterUpdaters[currentCh]) {
        chapterUpdaters[currentCh](u, elapsed);
      }

      // Position Chapter 6 high-transparency close-up callout card + orthogonal SVG leader
      lastCalloutRect = null;
      if (currentCh === 5 && stageWrap.clientWidth > 720 && archCallout.classList.contains("show")) {
        const w = stageWrap.clientWidth;
        const h = stageWrap.clientHeight;
        const hudEl = stageWrap.querySelector(".eq-hud");
        const minTop = hudEl ? hudEl.offsetTop + hudEl.offsetHeight + 10 : 52;
        const bIdx = Math.max(0, Math.min(CHAPTERS[5].beats.length - 1, activeBeatIdx >= 0 ? activeBeatIdx : 0));
        const beat = CHAPTERS[5].beats[bIdx];
        const cw = archCallout.offsetWidth || 350;
        const chH = archCallout.offsetHeight || 168;
        const anc = beat.anchor || [0, 1.5, 0];
        tmpP.set(anc[0], anc[1], anc[2]).project(camera);
        const tx = Math.max(24, Math.min(w - 24, (tmpP.x * 0.5 + 0.5) * w));
        const ty = Math.max(minTop + 12, Math.min(h - 24, (-tmpP.y * 0.5 + 0.5) * h));

        let cx = 14;
        let cy = minTop;
        if (beat.side === "bottom-left") {
          cx = 14;
          cy = h - chH - 14;
        } else if (beat.side === "right") {
          cx = Math.min(w - cw - 14, Math.max(tx + 74, w * 0.54));
          cy = ty - chH * 0.5;
        } else {
          cx = Math.max(14, Math.min(tx - cw - 74, w * 0.04));
          cy = ty - chH * 0.5;
        }
        cx = Math.max(14, Math.min(w - cw - 14, cx));
        cy = Math.max(minTop, Math.min(h - chH - 14, cy));
        archCallout.style.transform = \`translate3d(\${cx.toFixed(1)}px, \${cy.toFixed(1)}px, 0)\`;
        lastCalloutRect = { left: cx - 8, top: cy - 8, right: cx + cw + 8, bottom: cy + chH + 8 };

        // Crisp 90-degree orthogonal SVG elbow leader (hidden on full overview so zero lines cross diagram!)
        const showLeader = LAB.archFollow && Array.isArray(beat.focusParts) && tmpP.z >= -1 && tmpP.z <= 1;
        archLeaderSvg.style.opacity = showLeader ? "1" : "0";
        if (showLeader) {
          const accent = beat.accent || "#22d3ee";
          const fromRight = cx + cw < tx;
          const ex = fromRight ? cx + cw : cx;
          const ey = Math.max(cy + 24, Math.min(cy + chH - 24, ty));
          const midX = (ex + tx) * 0.5;
          archLeaderLine.setAttribute("points", \`\${ex.toFixed(1)},\${ey.toFixed(1)} \${midX.toFixed(1)},\${ey.toFixed(1)} \${midX.toFixed(1)},\${ty.toFixed(1)} \${tx.toFixed(1)},\${ty.toFixed(1)}\`);
          archLeaderLine.setAttribute("stroke", accent);
          archLeaderRing.setAttribute("cx", tx.toFixed(1));
          archLeaderRing.setAttribute("cy", ty.toFixed(1));
          archLeaderRing.setAttribute("stroke", accent);
          archLeaderDot.setAttribute("cx", tx.toFixed(1));
          archLeaderDot.setAttribute("cy", ty.toFixed(1));
          archLeaderDot.setAttribute("fill", accent);
        }
      }

      // Project floating 3D math tags
      if (!labelLayer.classList.contains("hidden")) {
        const w = stageWrap.clientWidth;
        const h = stageWrap.clientHeight;
        const hudEl = stageWrap.querySelector(".eq-hud");
        const minY = w <= 560 && hudEl ? hudEl.offsetTop + hudEl.offsetHeight + 28 : (currentCh === 5 ? 56 : 76);
        for (const tag of activeTags) {
          if (!tag.visible || !tag.el.textContent) {
            tag.el.style.opacity = "0";
            continue;
          }
          tmpP.copy(tag.pos).project(camera);
          const behind = tmpP.z > 1 || tmpP.z < -1;
          if (behind) {
            tag.el.style.opacity = "0";
          } else {
            const halfW = (tag.el.offsetWidth || 120) * 0.5;
            const tagH = tag.el.offsetHeight || 24;
            const rawX = (tmpP.x * 0.5 + 0.5) * w;
            const sy = (-tmpP.y * 0.5 + 0.5) * h;
            const sx = Math.max(halfW + 10, Math.min(w - halfW - 10, rawX));
            let ok = rawX > -24 && rawX < w + 24 && sy > minY && sy < h - 14;
            if (ok && lastCalloutRect) {
              const tl = sx - halfW, tr = sx + halfW, tt = sy - tagH, tb = sy;
              if (tr > lastCalloutRect.left && tl < lastCalloutRect.right && tb > lastCalloutRect.top && tt < lastCalloutRect.bottom) {
                ok = false;
              }
            }
            tag.el.style.opacity = ok ? "1" : "0";
            tag.el.style.transform = \`translate3d(\${sx.toFixed(1)}px, \${sy.toFixed(1)}px, 0) translate(-50%, -100%)\`;
          }
        }
      }

      renderer.render(scene, camera);
    }

    // Expose deterministic verification & inspection harness
    window.__ALGO_STUDIO = {
      jump(chIdx, normU) {
        isPlaying = false;
        isEnded = false;
        audioEl.pause();
        chTabCtrl.setSelected(chTabCtrl.tabs[chIdx], false, { resetTime: true, keepPlaying: false, useTransition: false, instant: true });
        const sec = uToSec(chIdx, clamp01(normU));
        seekChapterSec(sec);
        if (camAnim) {
          camera.position.copy(camAnim.toPos);
          controls.target.copy(camAnim.toTarget);
          controls.update();
          camAnim = null;
        }
        const u = secToU(chIdx, sec);
        updateBeatHUD(u, sec);
        if (camAnim) {
          camera.position.copy(camAnim.toPos);
          controls.target.copy(camAnim.toTarget);
          controls.update();
          camAnim = null;
        }
        if (chapterUpdaters[currentCh]) chapterUpdaters[currentCh](u, 1.2);
        syncPlayUI();
        renderer.render(scene, camera);
      },
      seekSec(chIdx, sec) {
        if (chIdx !== currentCh) {
          chTabCtrl.setSelected(chTabCtrl.tabs[chIdx], false, { resetTime: false, keepPlaying: isPlaying, useTransition: false });
        }
        seekChapterSec(sec);
        const u = secToU(currentCh, chTime);
        if (chapterUpdaters[currentCh]) chapterUpdaters[currentCh](u, 1.2);
        renderer.render(scene, camera);
      },
      playNarrated() { return togglePlayNarration(); },
      setForkMode(mode) {
        LAB.forkMode = mode;
        renderLabForChapter(4);
        const u = secToU(4, chTime);
        if (chapterUpdaters[4]) chapterUpdaters[4](u, 1.2);
        renderer.render(scene, camera);
      },
      setArchTarget(target) {
        LAB.archTarget = target;
        renderLabForChapter(5);
        const u = secToU(5, chTime);
        if (chapterUpdaters[5]) chapterUpdaters[5](u, 1.2);
        renderer.render(scene, camera);
      },
      getState() {
        return {
          currentCh,
          chTime,
          dur: getChapterDur(currentCh),
          u: secToU(currentCh, chTime),
          activeBeatIdx,
          isPlaying,
          isEnded,
          isMuted,
          autoAdvance,
          captionsOn,
          speed: SPEEDS[speedIdx],
          audioTracks: AUDIO_URLS.length,
          audioReadyState: audioEl.readyState,
          audioDuration: audioEl.duration || 0,
          audioPaused: audioEl.paused,
          subtitle: subCopy.textContent,
        };
      },
    };

    const loader = new GLTFLoader();
    function parseGlbAsync(b64) {
      return new Promise((resolve, reject) => {
        loader.parse(decodeB64(b64), "", resolve, reject);
      });
    }

    Promise.all([
      parseGlbAsync(document.getElementById("forma-kit-b64").textContent),
      parseGlbAsync(document.getElementById("forma-nested-b64").textContent),
    ])
      .then(([kitGltf, nestedGltf]) => {
        kitGltf.scene.traverse((obj) => {
          if (obj.isMesh && obj.geometry) {
            const raw = obj.name || "";
            const parentName = obj.parent?.name || "";
            const key = (parentName && parentName !== "kit" && parentName !== "Scene")
              ? parentName
              : raw.replace(/_\d+$/, "");
            if (key) {
              KIT[key] = obj.geometry;
              KIT[raw] = obj.geometry;
            }
          }
        });
        const requiredKit = [
          "bar_unit", "chart_frame", "gate_arch", "kl_ribbon", "loss_bowl",
          "matrix_slab", "neuron_stripe", "norm_sphere", "origin_hub",
          "plane_disc", "plane_ring", "silu_ramp", "svd_octa",
          "token_orb", "vec_head", "vec_shaft",
        ];
        const missingKit = requiredKit.filter((k) => !KIT[k]);
        if (missingKit.length > 0) {
          throw new Error("Missing Forma kit geometries: " + missingKit.join(", "));
        }

        NESTED_SCENE = nestedGltf.scene;
        const addNestedPart = (key, mesh) => {
          if (!key) return;
          let arr = NESTED_PARTS.get(key);
          if (!arr) { arr = []; NESTED_PARTS.set(key, arr); }
          if (!arr.includes(mesh)) arr.push(mesh);
        };
        NESTED_SCENE.traverse((obj) => {
          if (!obj.isMesh) return;
          obj.castShadow = true;
          obj.receiveShadow = true;
          if (obj.material) {
            obj.material = obj.material.clone();
            obj.userData.baseColor = obj.material.color.clone();
            if (obj.material.emissive) {
              obj.material.emissive.copy(obj.userData.baseColor);
              obj.material.emissiveIntensity = 0.05;
            }
            if (obj.material.transparent) {
              obj.castShadow = false;
              obj.material.depthWrite = false;
            }
            obj.userData.lastTrans = Boolean(obj.material.transparent);
          }
          const raw = obj.name || "";
          const clean = raw.replace(/_\d+$/, "");
          addNestedPart(clean, obj);
          addNestedPart(obj.parent?.name || "", obj);
        });
        for (const normBar of (NESTED_PARTS.get("st_post_ffn_norm") || [])) {
          if (normBar.material) {
            normBar.material.transparent = true;
            normBar.material.opacity = 0.44;
            normBar.material.roughness = 0.12;
          }
        }

        // Decode embedded Breeze-TTS-2 chapter M4A audio into zero-CORS Blob URLs
        if (NARRATION_DATA && NARRATION_DATA.chapters) {
          for (const ch of NARRATION_DATA.chapters) {
            const tag = document.getElementById("narration-audio-" + ch.chapter);
            if (tag && tag.textContent.trim()) {
              const blob = new Blob([decodeB64(tag.textContent)], { type: "audio/mp4" });
              AUDIO_URLS[ch.chapter] = URL.createObjectURL(blob);
            }
          }
        }

        buildAllChapters();
        // Open on Chapter 01 ready to play the full 6-chapter narrated animation in sequence
        chTabCtrl.setSelected(chTabCtrl.tabs[0], false, { resetTime: true, keepPlaying: false, useTransition: false, instant: true });
        syncPlayUI();
        loadingMask.classList.add("done");
        document.body.classList.remove("booting");
        document.body.classList.add("entered");
        window.__RSI_ALGO_READY = true;
        startLoop();
      })
      .catch((err) => {
        loadingMask.textContent = "Forma 模型加载失败：" + String(err);
      });
  </script>
</body>
</html>
`;

writeFileSync(OUT_HTML, html, "utf8");
console.log(
  `Built ${OUT_HTML} (${(Buffer.byteLength(html, "utf8") / 1024).toFixed(1)} KB, Forma kit ${(glbBytes.length / 1024).toFixed(1)} KB + nested arch ${(nestedGlbBytes.length / 1024).toFixed(1)} KB + TTS audio ${(totalAudioBytes / 1024).toFixed(1)} KB)`
);
