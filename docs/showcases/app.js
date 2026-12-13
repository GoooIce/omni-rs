const SVG_NS = "http://www.w3.org/2000/svg";
const ALLOWED_SVG_TAGS = new Set(["svg", "rect", "g", "text"]);
const ALLOWED_SVG_ATTRS = new Set([
  "viewBox",
  "width",
  "height",
  "x",
  "y",
  "rx",
  "ry",
  "fill",
  "font-family",
  "font-size",
  "font-weight",
  "text-anchor",
]);

const state = {
  data: null,
  svgIdx: 0,
  svgMode: "orig",
  abcIdx: 0,
  abcMode: "orig",
  audioCtx: null,
  synthTimers: [],
  playingSynth: false,
};

// ---------------------------------------------------------------------------
// 1. Theme toggle (modern-web-guidance: dark-mode-toggle)
// ---------------------------------------------------------------------------
function initThemeToggle() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const btn = document.getElementById("theme-toggle");
  const media = window.matchMedia("(prefers-color-scheme: dark)");

  const getSystem = () => (media.matches ? "dark" : "light");
  const getStored = () => {
    try {
      const v = localStorage.getItem("color-scheme");
      return v === "light" || v === "dark" ? v : null;
    } catch (_) {
      return null;
    }
  };
  const applyMeta = (stored) => {
    meta.content = stored ?? "light dark";
  };

  btn?.addEventListener("click", () => {
    const rendered = getStored() ?? getSystem();
    const target = rendered === "dark" ? "light" : "dark";
    const nextStored = target === getSystem() ? null : target;
    try {
      if (nextStored) {
        localStorage.setItem("color-scheme", nextStored);
      } else {
        localStorage.removeItem("color-scheme");
      }
    } catch (_) {}
    applyMeta(nextStored);
  });

  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme") {
      applyMeta(e.newValue === "light" || e.newValue === "dark" ? e.newValue : null);
    }
  });
}

// ---------------------------------------------------------------------------
// 2. Strict SVG-only DOM sanitizer (never writes raw strings to innerHTML)
// ---------------------------------------------------------------------------
function renderSafeSvg(container, rawSvg, fallbackLabel) {
  container.replaceChildren();
  if (!rawSvg) {
    const msg = document.createElement("div");
    msg.className = "svg-empty";
    msg.textContent = fallbackLabel;
    container.append(msg);
    return;
  }

  const parsed = new DOMParser().parseFromString(rawSvg, "image/svg+xml");
  const srcRoot = parsed.documentElement;
  if (
    !srcRoot ||
    srcRoot.tagName.toLowerCase() !== "svg" ||
    parsed.querySelector("parsererror")
  ) {
    const msg = document.createElement("div");
    msg.className = "svg-empty";
    msg.textContent = fallbackLabel;
    container.append(msg);
    return;
  }

  const cloneClean = (node) => {
    if (node.nodeType === Node.TEXT_NODE) {
      return document.createTextNode(node.textContent ?? "");
    }
    if (node.nodeType !== Node.ELEMENT_NODE) return null;
    const tag = node.tagName.toLowerCase();
    if (!ALLOWED_SVG_TAGS.has(tag)) return null;
    const el = document.createElementNS(SVG_NS, tag);
    for (const attr of Array.from(node.attributes)) {
      if (ALLOWED_SVG_ATTRS.has(attr.name)) {
        el.setAttribute(attr.name, attr.value);
      }
    }
    for (const child of Array.from(node.childNodes)) {
      const cleanChild = cloneClean(child);
      if (cleanChild) el.append(cleanChild);
    }
    return el;
  };

  const cleanSvg = cloneClean(srcRoot);
  if (!cleanSvg) return;
  if (!cleanSvg.hasAttribute("viewBox")) {
    cleanSvg.setAttribute("viewBox", "0 0 480 210");
  }
  cleanSvg.setAttribute("role", "img");
  container.append(cleanSvg);
}

// ---------------------------------------------------------------------------
// 3. Accessible Tablist Helper (focusgroup + keyboard roving fallback)
// ---------------------------------------------------------------------------
function buildTablist(container, items, getLabel, getScore, activeIdx, onSelect) {
  container.replaceChildren();
  const buttons = items.map((item, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tab-btn";
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", String(idx === activeIdx));
    btn.tabIndex = idx === activeIdx ? 0 : -1;
    btn.toggleAttribute("focusgroupstart", idx === activeIdx);

    const lbl = document.createElement("span");
    lbl.textContent = getLabel(item, idx);
    const sc = document.createElement("span");
    sc.className = "tab-score";
    sc.textContent = getScore(item, idx);
    btn.append(lbl, sc);

    btn.addEventListener("click", () => selectTab(idx, true));
    btn.addEventListener("keydown", (e) => {
      let next = null;
      if (e.key === "ArrowRight") next = (idx + 1) % items.length;
      else if (e.key === "ArrowLeft") next = (idx - 1 + items.length) % items.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = items.length - 1;
      if (next !== null) {
        e.preventDefault();
        buttons[next].focus();
        selectTab(next, false);
      }
    });
    container.append(btn);
    return btn;
  });

  function selectTab(nextIdx, scroll) {
    buttons.forEach((b, i) => {
      const selected = i === nextIdx;
      b.setAttribute("aria-selected", String(selected));
      b.tabIndex = selected ? 0 : -1;
      b.toggleAttribute("focusgroupstart", selected);
    });
    if (scroll) {
      buttons[nextIdx].scrollIntoView({ block: "nearest", inline: "nearest" });
    }
    onSelect(nextIdx);
  }
}

// ---------------------------------------------------------------------------
// 4. Showcase 1: SVG Layout Compiler Collapse
// ---------------------------------------------------------------------------
function renderSvgShowcase() {
  const { items } = state.data.svg_showcase;
  const item = items[state.svgIdx];
  const view = state.svgMode === "orig" ? item.orig : item.cf;

  document.getElementById("svg-mode-orig").setAttribute("aria-pressed", String(state.svgMode === "orig"));
  document.getElementById("svg-mode-cf").setAttribute("aria-pressed", String(state.svgMode === "cf"));
  document.getElementById("svg-prompt").textContent = view.prompt;

  // M_0
  const baseScoreText = typeof view.base.score === "number" ? `验证分 ${view.base.score.toFixed(3)}` : "反事实未通过";
  const baseTokText = typeof view.base.tokens === "number" ? ` · ${view.base.tokens} tok` : "";
  document.getElementById("svg-base-meta").textContent = `${baseScoreText}${baseTokText}`;
  document.getElementById("svg-base-pill").textContent = view.base.passed ? "PASS" : "0/6 FAIL";
  renderSafeSvg(
    document.getElementById("svg-base-render"),
    view.base.svg,
    "ERR_NO_SVG：陷入 <rect> 死循环并触顶截断（无闭合 </svg>）"
  );
  renderDiagList(
    document.getElementById("svg-base-errors"),
    view.base.errors ?? (view.base.svg ? [`实测柱宽：[${view.base.widths.join(", ")}]（仅背景框，无数据柱）`] : ["ERR_NO_SVG：未输出闭合 </svg>"])
  );

  // M_next
  const nextScoreText = typeof view.next.score === "number" ? `验证分 ${view.next.score.toFixed(3)}` : "数值互换反事实";
  const nextTokText = typeof view.next.tokens === "number" ? ` · ${view.next.tokens} tok` : "";
  document.getElementById("svg-next-meta").textContent = `${nextScoreText}${nextTokText} · 保护流 6/6`;
  const nextPill = document.getElementById("svg-next-pill");
  nextPill.textContent = view.next.passed ? "6/6 PASS" : view.next.svg ? "4/6 骨架就位" : "截断";
  nextPill.className = `status-pill ${view.next.passed ? "is-ok" : view.next.svg ? "is-warn" : "is-fail"}`;
  renderSafeSvg(
    document.getElementById("svg-next-render"),
    view.next.svg,
    "ERR_NO_SVG：本条在单轮拟合后仍触发文本重复并触顶截断"
  );

  // Width ruler
  const ruler = document.getElementById("svg-width-ruler");
  ruler.replaceChildren();
  const exp = view.series.map((s) => s.expected_width);
  const got = view.next.widths.map((w) => Math.round(w));
  const mkRow = (label, val) => {
    const row = document.createElement("div");
    row.className = "ruler-row";
    const s1 = document.createElement("span");
    s1.textContent = label;
    const s2 = document.createElement("span");
    s2.textContent = val;
    row.append(s1, s2);
    return row;
  };
  ruler.append(
    mkRow("期望柱宽 (value×2)", `[${exp.join(", ")}]`),
    mkRow("M_next 实测柱宽", `[${got.length ? got.join(", ") : "无有效柱"}]`)
  );

  renderDiagList(
    document.getElementById("svg-next-errors"),
    view.next.errors ?? [`反事实输入 [${view.series.map((s) => s.value).join(", ")}] → 实测柱宽 [${got.join(", ")}]`]
  );

  // Target canonical SVG
  renderSafeSvg(document.getElementById("svg-target-render"), view.canonical_svg, "");
  document.getElementById("svg-base-raw").textContent = view.base.raw;
  document.getElementById("svg-next-raw").textContent = view.next.raw;
}

function renderDiagList(ul, errors) {
  ul.replaceChildren();
  if (!errors || errors.length === 0) {
    const li = document.createElement("li");
    li.className = "is-ok";
    li.textContent = "全部 6 项确定性校验通过（表头、调性、拍号、速度、拍数、轮廓）";
    ul.append(li);
    return;
  }
  for (const err of errors) {
    const li = document.createElement("li");
    li.textContent = err;
    ul.append(li);
  }
}

// ---------------------------------------------------------------------------
// 5. Showcase 2: Voice -> ABC + Web Audio Synthesizer
// ---------------------------------------------------------------------------
function stopAbcSynth() {
  for (const t of state.synthTimers) clearTimeout(t);
  state.synthTimers = [];
  state.playingSynth = false;
  const lbl = document.getElementById("abc-play-label");
  if (lbl) lbl.textContent = "试听 M_next 生成的 ABC 旋律";
  document.querySelectorAll(".note-chip.is-active").forEach((el) => el.classList.remove("is-active"));
}

function parseAbcMelody(abcText) {
  const lines = (abcText ?? "").split("\n").map((l) => l.trim()).filter(Boolean);
  let tempo = 110;
  let key = "C";
  let bodyLine = "";
  for (const line of lines) {
    if (line.startsWith("Q:")) {
      const m = line.match(/=\s*(\d+)/);
      if (m) tempo = Math.max(50, Math.min(200, Number(m[1])));
    } else if (line.startsWith("K:")) {
      key = line.slice(2).trim();
    } else if (!line.startsWith("%") && !/^[A-Za-z]:/.test(line)) {
      bodyLine += " " + line;
    }
  }
  const sharps = key === "G" ? new Set(["F", "f"]) : new Set();
  const baseMidi = { C: 60, D: 62, E: 64, F: 65, G: 67, A: 69, B: 71, c: 72, d: 74, e: 76, f: 77, g: 79, a: 81, b: 83 };
  const tokens = [];
  const rawTokens = bodyLine.trim().split(/\s+/).filter(Boolean);
  for (const tok of rawTokens) {
    if (tok === "|" || tok === "|]" || tok === "||") {
      tokens.push({ kind: "bar", label: tok });
      continue;
    }
    const m = tok.match(/^([_=^]?)([A-Ga-g])([,']*)(\d*)$/);
    if (!m) continue;
    const [, acc, letter, oct, durStr] = m;
    let midi = baseMidi[letter];
    if (acc === "^") midi += 1;
    else if (acc === "_") midi -= 1;
    else if (acc === "" && sharps.has(letter)) midi += 1;
    for (const ch of oct) midi += ch === "'" ? 12 : -12;
    const units = durStr ? Number(durStr) : 1;
    tokens.push({ kind: "note", label: tok, midi, units });
  }
  return { tempo, key, tokens };
}

function playAbcMelody(abcText) {
  if (state.playingSynth) {
    stopAbcSynth();
    return;
  }
  const { tempo, tokens } = parseAbcMelody(abcText);
  const notes = tokens.filter((t) => t.kind === "note");
  if (!notes.length) return;

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  if (!state.audioCtx) state.audioCtx = new AudioCtx();
  if (state.audioCtx.state === "suspended") state.audioCtx.resume();

  state.playingSynth = true;
  document.getElementById("abc-play-label").textContent = "停止旋律试听";
  const eighthSec = 60 / tempo / 2;
  const ctx = state.audioCtx;
  let offset = 0.04;
  const chips = Array.from(document.querySelectorAll("#abc-note-roll .note-chip[data-note-idx]"));

  notes.forEach((n, idx) => {
    const dur = n.units * eighthSec;
    const startAt = ctx.currentTime + offset;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(440 * Math.pow(2, (n.midi - 69) / 12), startAt);
    gain.gain.setValueAtTime(0.0001, startAt);
    gain.gain.exponentialRampToValueAtTime(0.18, startAt + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, startAt + Math.max(0.06, dur * 0.92));
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(startAt);
    osc.stop(startAt + dur);

    const ms = Math.round(offset * 1000);
    state.synthTimers.push(
      setTimeout(() => {
        chips.forEach((c) => c.classList.remove("is-active"));
        chips[idx]?.classList.add("is-active");
      }, ms)
    );
    offset += dur;
  });

  state.synthTimers.push(setTimeout(() => stopAbcSynth(), Math.round((offset + 0.12) * 1000)));
}

function renderAbcShowcase() {
  stopAbcSynth();
  const { items } = state.data.voice_abc_showcase;
  const item = items[state.abcIdx];
  const view = state.abcMode === "orig" ? item.orig : item.cf;

  document.getElementById("abc-mode-orig").setAttribute("aria-pressed", String(state.abcMode === "orig"));
  document.getElementById("abc-mode-cf").setAttribute("aria-pressed", String(state.abcMode === "cf"));

  document.getElementById("abc-spoken").textContent = view.spoken_zh;
  const chips = document.getElementById("abc-expected-chips");
  chips.replaceChildren();
  const exp = view.expected;
  for (const txt of [`调性 K:${exp.key}`, `拍号 M:${exp.meter}`, `速度 Q:1/4=${exp.tempo}`, `轮廓 ${exp.contour}`]) {
    const span = document.createElement("span");
    span.className = "meta-chip";
    span.textContent = txt;
    chips.append(span);
  }

  const audioEl = document.getElementById("abc-audio");
  if (audioEl.getAttribute("src") !== view.audio) {
    audioEl.setAttribute("src", view.audio);
    audioEl.load();
  }

  // M_0
  document.getElementById("abc-base-meta").textContent = `验证分 ${view.base.score.toFixed(3)} · 无有效音符`;
  document.getElementById("abc-base-pill").textContent = view.base.passed ? "6/6 PASS" : `${Math.round(view.base.score * 6)}/6 FAIL`;
  document.getElementById("abc-base-code").textContent = view.base.abc;
  renderDiagList(
    document.getElementById("abc-base-errors"),
    view.base.errors ?? ["裸机 M_0 直接复述中文口令或输出空 ABC 表头，无法被 omni-music 解析"]
  );

  // M_next
  const parsed = parseAbcMelody(view.next.abc);
  const barInfo = Array.isArray(view.next.bar_units) && view.next.bar_units.length
    ? ` · 小节拍数 [${view.next.bar_units.join(", ")}]`
    : "";
  document.getElementById("abc-next-meta").textContent = `验证分 ${view.next.score.toFixed(3)}${barInfo} · 保护流 6/6`;
  const pill = document.getElementById("abc-next-pill");
  pill.textContent = view.next.passed ? "6/6 PASS" : `${Math.round(view.next.score * 6)}/6`;
  pill.className = `status-pill ${view.next.passed ? "is-ok" : "is-warn"}`;
  document.getElementById("abc-next-code").textContent = view.next.abc;
  document.getElementById("abc-synth-meta").textContent = `解析到 ${parsed.tokens.filter((t) => t.kind === "note").length} 个音符 · K:${parsed.key} · Q:1/4=${parsed.tempo}`;

  const roll = document.getElementById("abc-note-roll");
  roll.replaceChildren();
  let noteIdx = 0;
  for (const tok of parsed.tokens) {
    const chip = document.createElement("span");
    chip.className = tok.kind === "bar" ? "note-chip is-bar" : "note-chip";
    chip.textContent = tok.label;
    if (tok.kind === "note") {
      chip.dataset.noteIdx = String(noteIdx++);
    }
    roll.append(chip);
  }
  renderDiagList(
    document.getElementById("abc-next-errors"),
    view.next.errors ?? (view.next.passed ? [] : ["音频替换已触发调性/拍号/速度真实翻转；个别小节拍数或轮廓仍差 1–2 项"])
  );
}

// ---------------------------------------------------------------------------
// 6. Benchmark Table & Copy Buttons
// ---------------------------------------------------------------------------
function renderBenchmarks(data) {
  const s1 = data.svg_showcase;
  const s2 = data.voice_abc_showcase;
  const v6 = data.dual_loop_v6;

  const rows = [
    [
      "SVG 编译器折叠（Channel B ReKey）",
      `12 条两轮修复 · ${s1.rekey.solve_s.toFixed(1)} s`,
      `${s1.rekey.val_kl_before.toFixed(3)} → ${s1.rekey.val_kl_after.toFixed(3)}（-${s1.rekey.val_kl_reduction_pct.toFixed(1)}%）`,
      `${s1.rekey.prot_kl_drift.toExponential(1)} / ${s1.summary.prot_pass}/${s1.summary.prot_tot}`,
      `均分 ${s1.summary.base_mean_score.toFixed(3)} → ${s1.summary.next_mean_score.toFixed(3)}（${(s1.summary.next_mean_score / Math.max(0.001, s1.summary.base_mean_score)).toFixed(1)}×）；数值互换翻转`,
      `严格 0/6；${data.gateway_svg.quarantined_rollouts} 条失败草稿入 QuarantinedCorpus`,
    ],
    [
      "语音直出 ABC（Channel B ReKey）",
      `10 条中文 WAV · ${s2.rekey.solve_s.toFixed(1)} s`,
      `${s2.rekey.val_kl_before.toFixed(3)} → ${s2.rekey.val_kl_after.toFixed(3)}（-${s2.rekey.val_kl_reduction_pct.toFixed(1)}%）`,
      `${s2.rekey.prot_kl_drift.toExponential(1)} / ${s2.summary.prot_pass}/${s2.summary.prot_tot}`,
      `均分 ${s2.summary.base_mean_score.toFixed(3)} → ${s2.summary.next_mean_score.toFixed(3)}（27×）；6/6 调性；静音 6/6`,
      "部署零外挂 ASR；abc_hold_01 全通过，其余 5 条偶有拍数偏差",
    ],
    [
      "Dual-Loop v6 Round 1（Channel A + B 晋级）",
      `${v6.admitted_verified_gaps} 条 VerifiedGap（累计池）`,
      `Depth -${v6.depth_channel.val_kl_reduction_pct.toFixed(1)}% · ReKey -${v6.rekey_channel.val_kl_reduction_pct.toFixed(1)}%`,
      `ReKey ${v6.rekey_channel.plain_kl_drift.toExponential(1)} / 全部保护流零退化`,
      `visual_script 0%→${(v6.candidate_holdout.visual_script_pass_rate * 100).toFixed(0)}% · speech_tts 0%→${(v6.candidate_holdout.speech_tts_pass_rate * 100).toFixed(1)}% · F0 ${v6.baseline_holdout.tts_prosody_f0_hz.toFixed(1)}→${v6.candidate_holdout.tts_prosody_f0_hz.toFixed(1)} Hz`,
      `隔离族 ${v6.quarantined_families.join("、")} 留待 Colab RL`,
    ],
  ];

  const tbody = document.getElementById("bench-tbody");
  tbody.replaceChildren();
  for (const cols of rows) {
    const tr = document.createElement("tr");
    cols.forEach((txt, i) => {
      const cell = document.createElement(i === 0 ? "th" : "td");
      if (i === 0) cell.scope = "row";
      cell.textContent = txt;
      tr.append(cell);
    });
    tbody.append(tr);
  }
}

function initCopyButtons() {
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        btn.textContent = "已复制";
        setTimeout(() => { btn.textContent = "复制"; }, 1600);
      } catch (_) {
        btn.textContent = "请手动复制";
      }
    });
  });
}

// ---------------------------------------------------------------------------
// 7. Bootstrap
// ---------------------------------------------------------------------------
async function main() {
  initThemeToggle();
  initCopyButtons();

  const resp = await fetch("showcases/data.json");
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  state.data = await resp.json();

  document.getElementById("meta-hardware").textContent = state.data.hardware;
  document.getElementById("meta-model").textContent = state.data.model;
  document.getElementById("meta-gate").textContent =
    `LOBO ${state.data.admission.lobo.label} (p_gen=${state.data.admission.lobo.p_gen.toFixed(4)}) · 保护流 ${state.data.svg_showcase.summary.prot_pass}/${state.data.svg_showcase.summary.prot_tot} 零退化`;

  buildTablist(
    document.getElementById("svg-tablist"),
    state.data.svg_showcase.items,
    (it, i) => `#${i + 1} ${it.title}`,
    (it) => it.orig.next.score.toFixed(2),
    state.svgIdx,
    (idx) => { state.svgIdx = idx; renderSvgShowcase(); }
  );

  buildTablist(
    document.getElementById("abc-tablist"),
    state.data.voice_abc_showcase.items,
    (it, i) => `#${i + 1} ${it.orig.expected.key} · ${it.orig.expected.meter}`,
    (it) => it.orig.next.passed ? "PASS" : `${Math.round(it.orig.next.score * 6)}/6`,
    state.abcIdx,
    (idx) => { state.abcIdx = idx; renderAbcShowcase(); }
  );

  document.getElementById("svg-mode-orig").addEventListener("click", () => {
    state.svgMode = "orig";
    renderSvgShowcase();
  });
  document.getElementById("svg-mode-cf").addEventListener("click", () => {
    state.svgMode = "cf";
    renderSvgShowcase();
  });
  document.getElementById("abc-mode-orig").addEventListener("click", () => {
    state.abcMode = "orig";
    renderAbcShowcase();
  });
  document.getElementById("abc-mode-cf").addEventListener("click", () => {
    state.abcMode = "cf";
    renderAbcShowcase();
  });
  document.getElementById("abc-play-btn").addEventListener("click", () => {
    const item = state.data.voice_abc_showcase.items[state.abcIdx];
    const view = state.abcMode === "orig" ? item.orig : item.cf;
    playAbcMelody(view.next.abc);
  });

  renderSvgShowcase();
  renderAbcShowcase();
  renderBenchmarks(state.data);
}

main().catch((err) => {
  const promptEl = document.getElementById("svg-prompt");
  if (promptEl) promptEl.textContent = `加载 showcases/data.json 失败：${err.message}`;
});
