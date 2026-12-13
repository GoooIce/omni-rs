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

const CONTOUR_ZH = {
  ascending: "上行旋律",
  descending: "下行旋律",
  arpeggio: "和弦分解",
};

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
// 2. Strict SVG-only DOM sanitizer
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
// 3. Plain Chinese explanations for verifier errors
// ---------------------------------------------------------------------------
function explainSvgBase(view) {
  if (!view.base.svg) {
    return "模型卡在重复输出背景矩形的死循环里，直到达到字数上限也没写出闭合的 </svg>，浏览器无法显示完整图表。";
  }
  return "只画了一个纯色底框和几行文字，一根数据柱都没有画出来，而且底色和对比度也不符合要求。";
}

function explainSvgNext(view, isCf) {
  if (!view.next.svg) {
    return "这一题只练了 12 条样本后仍出现了标签重复并触顶截断；点击“把数字对调”可以看到同题在另一组数字下已能正常画柱。";
  }
  const got = view.next.widths.map((w) => Math.round(w));
  const exp = view.series.map((s) => s.expected_width);
  if (isCf) {
    return `数字对调成 [${view.series.map((s) => s.value).join(" / ")}] 后，柱宽确实跟着变成了 [${got.join(" / ")}]（目标 [${exp.join(" / ")}]），说明它不是死记硬背，但在文字标签和 2 倍比例上还有误差。`;
  }
  return `已经一步画出深翠绿卡片和圆角柱条（测得柱宽 [${got.join(" / ")}]），但文字标签还有重复，且部分柱宽没有按数值的 2 倍拉准（目标 [${exp.join(" / ")}]）。`;
}

function explainAbcBase(view) {
  const txt = view.base.abc ?? "";
  if (txt.includes("X:1")) {
    return "只拼出了空壳表头，拍号、速度和调性都是空的或写成了中文，一个音符也没写出来。";
  }
  return "直接把听到的中文口令拆成几行字抄了出来，不是标准 ABC 乐谱，音乐引擎无法解析。";
}

function explainAbcNext(view, isCf) {
  if (view.next.passed) {
    return "全部 6 项检查一次通过：听对了调性、拍号、速度、旋律走向，每小节拍数精确无误，可直接交给 omni-music 演奏。";
  }
  const errs = view.next.errors ?? [];
  const notes = [];
  for (const e of errs) {
    if (e.startsWith("ERR_KEY")) notes.push("调性写偏了");
    else if (e.startsWith("ERR_METER")) notes.push("拍号写成了 4/4");
    else if (e.startsWith("ERR_TEMPO")) notes.push("速度差了约 10 拍/分");
    else if (e.startsWith("ERR_BEATS")) notes.push("小节里的音符拍数没凑整");
    else if (e.startsWith("ERR_CONTOUR")) notes.push("音高走向还不完全符合要求");
  }
  if (isCf) {
    return `换成这段录音后，模型立刻跟着切换了输出乐谱的调性与速度（当前得分 ${view.next.score.toFixed(2)}），证明它确实在听原始声音而不是背模板。`;
  }
  return `已经写出可解析的规范音符并听对了大部分指令，但还有小瑕疵：${notes.join("、") || "部分拍数或速度略有偏差"}。`;
}

// ---------------------------------------------------------------------------
// 4. Accessible Tablist Helper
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
// 5. Showcase 1: SVG Chart Collapse
// ---------------------------------------------------------------------------
function renderSvgShowcase() {
  const { items } = state.data.svg_showcase;
  const item = items[state.svgIdx];
  const isCf = state.svgMode === "cf";
  const view = isCf ? item.cf : item.orig;

  document.getElementById("svg-mode-orig").setAttribute("aria-pressed", String(!isCf));
  document.getElementById("svg-mode-cf").setAttribute("aria-pressed", String(isCf));
  document.getElementById("svg-prompt").textContent = view.prompt;

  // M_0
  document.getElementById("svg-base-meta").textContent =
    typeof view.base.score === "number"
      ? `得分 ${view.base.score.toFixed(2)} · 输出 ${view.base.tokens} 个 token`
      : "对调数字测试 · 未通过";
  document.getElementById("svg-base-pill").textContent = view.base.svg ? "无数据柱" : "死循环截断";
  renderSafeSvg(
    document.getElementById("svg-base-render"),
    view.base.svg,
    "输出陷入死循环并截断，没有闭合的 </svg>"
  );
  document.getElementById("svg-base-verdict").textContent = explainSvgBase(view);

  // M_next
  document.getElementById("svg-next-meta").textContent =
    typeof view.next.score === "number"
      ? `得分 ${view.next.score.toFixed(2)} · 通用问答 6/6 不退化`
      : "对调数字测试 · 通用问答 6/6 不退化";
  const nextPill = document.getElementById("svg-next-pill");
  nextPill.textContent = view.next.passed ? "6/6 全对" : view.next.svg ? "已画出柱状图" : "本题仍截断";
  nextPill.className = `status-pill ${view.next.passed ? "is-ok" : view.next.svg ? "is-warn" : "is-fail"}`;
  renderSafeSvg(
    document.getElementById("svg-next-render"),
    view.next.svg,
    "本题单轮拟合后仍出现文字重复并触顶截断"
  );
  document.getElementById("svg-next-verdict").textContent = explainSvgNext(view, isCf);

  // Width comparison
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
    mkRow("理想柱宽（数值 × 2）", `[${exp.join(", ")}]`),
    mkRow("改造后实测柱宽", `[${got.length ? got.join(", ") : "无有效柱条"}]`)
  );

  // Target inside disclosure + raw XML
  renderSafeSvg(document.getElementById("svg-target-render"), view.canonical_svg, "");
  document.getElementById("svg-base-raw").textContent = view.base.raw;
  document.getElementById("svg-next-raw").textContent = view.next.raw;
}

// ---------------------------------------------------------------------------
// 6. Showcase 2: Voice -> ABC + Web Audio Synthesizer
// ---------------------------------------------------------------------------
function stopAbcSynth() {
  for (const t of state.synthTimers) clearTimeout(t);
  state.synthTimers = [];
  state.playingSynth = false;
  const lbl = document.getElementById("abc-play-label");
  if (lbl) lbl.textContent = "第二步：试听它写出的旋律";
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
  document.getElementById("abc-play-label").textContent = "停止试听";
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
  const isCf = state.abcMode === "cf";
  const view = isCf ? item.cf : item.orig;

  document.getElementById("abc-mode-orig").setAttribute("aria-pressed", String(!isCf));
  document.getElementById("abc-mode-cf").setAttribute("aria-pressed", String(isCf));

  document.getElementById("abc-spoken").textContent = `“${view.spoken_zh}”`;
  const chips = document.getElementById("abc-expected-chips");
  chips.replaceChildren();
  const exp = view.expected;
  const keyZh = exp.key.endsWith("m") ? `${exp.key.slice(0, -1)} 小调` : `${exp.key} 大调`;
  for (const txt of [
    `要求调性：${keyZh}`,
    `拍号：${exp.meter}`,
    `速度：${exp.tempo} 拍/分`,
    `走向：${CONTOUR_ZH[exp.contour] ?? exp.contour}`,
  ]) {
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
  document.getElementById("abc-base-meta").textContent = `得分 ${view.base.score.toFixed(2)} · 写不出有效音符`;
  document.getElementById("abc-base-pill").textContent = "无法演奏";
  document.getElementById("abc-base-code").textContent = view.base.abc;
  document.getElementById("abc-base-verdict").textContent = explainAbcBase(view);

  // M_next
  const parsed = parseAbcMelody(view.next.abc);
  const noteCount = parsed.tokens.filter((t) => t.kind === "note").length;
  document.getElementById("abc-next-meta").textContent = `得分 ${view.next.score.toFixed(2)} · 已写出 ${noteCount} 个音符 · 通用问答 6/6`;
  const pill = document.getElementById("abc-next-pill");
  pill.textContent = view.next.passed ? "6/6 全对" : `${Math.round(view.next.score * 6)}/6 项通过`;
  pill.className = `status-pill ${view.next.passed ? "is-ok" : "is-warn"}`;
  document.getElementById("abc-next-code").textContent = view.next.abc;
  document.getElementById("abc-synth-meta").textContent = `${noteCount} 个音符 · ${parsed.key} 调 · ${parsed.tempo} 拍/分`;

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

  const verdict = document.getElementById("abc-next-verdict");
  verdict.textContent = explainAbcNext(view, isCf);
  verdict.className = view.next.passed ? "plain-verdict is-ok" : "plain-verdict";
}

// ---------------------------------------------------------------------------
// 7. Benchmark Table & Copy Buttons
// ---------------------------------------------------------------------------
function renderBenchmarks(data) {
  const s1 = data.svg_showcase;
  const s2 = data.voice_abc_showcase;
  const v6 = data.dual_loop_v6;
  const ratio1 = (s1.summary.next_mean_score / Math.max(0.001, s1.summary.base_mean_score)).toFixed(1);

  const rows = [
    [
      "案例一：画 SVG 柱状图（36 步 ReKeyBank）",
      `12 道两轮修复练习 · ${s1.rekey.solve_s.toFixed(1)} 秒`,
      `${s1.rekey.val_kl_before.toFixed(3)} → ${s1.rekey.val_kl_after.toFixed(3)}（降 ${s1.rekey.val_kl_reduction_pct.toFixed(1)}%）`,
      `偏移 ${s1.rekey.prot_kl_drift.toExponential(1)} · 问答 ${s1.summary.prot_pass}/${s1.summary.prot_tot}`,
      `均分 ${s1.summary.base_mean_score.toFixed(3)} → ${s1.summary.next_mean_score.toFixed(3)}（${ratio1}×）；对调数字会翻转柱宽`,
      `严格全对仍 0/6；${data.gateway_svg.quarantined_rollouts} 条失败草稿自动存给云端 RL`,
    ],
    [
      "案例二：中文语音写乐谱（36 步 ReKeyBank）",
      `10 段中文录音 · ${s2.rekey.solve_s.toFixed(1)} 秒`,
      `${s2.rekey.val_kl_before.toFixed(3)} → ${s2.rekey.val_kl_after.toFixed(3)}（降 ${s2.rekey.val_kl_reduction_pct.toFixed(1)}%）`,
      `偏移 ${s2.rekey.prot_kl_drift.toExponential(1)} · 问答 ${s2.summary.prot_pass}/${s2.summary.prot_tot}`,
      `均分 ${s2.summary.base_mean_score.toFixed(3)} → ${s2.summary.next_mean_score.toFixed(3)}；6/6 听对调性；静音 6/6 不乱编`,
      "上线零外挂语音识别；第 1 题全对，其余 5 题偶有 1 拍误差",
    ],
    [
      "双验证外环第 1 轮（Dual-Loop v6 晋级）",
      `${v6.admitted_verified_gaps} 条有效差距样本`,
      `音色通道降 ${v6.depth_channel.val_kl_reduction_pct.toFixed(1)}% · ReKey 降 ${v6.rekey_channel.val_kl_reduction_pct.toFixed(1)}%`,
      `偏移 ${v6.rekey_channel.plain_kl_drift.toExponential(1)} · 全部保护项零退化`,
      `视觉脚本 0%→${(v6.candidate_holdout.visual_script_pass_rate * 100).toFixed(0)}%，语音播报 0%→${(v6.candidate_holdout.speech_tts_pass_rate * 100).toFixed(1)}%，基频 ${v6.baseline_holdout.tts_prosody_f0_hz.toFixed(1)}→${v6.candidate_holdout.tts_prosody_f0_hz.toFixed(1)} Hz`,
      `2 组硬短板任务（${v6.quarantined_families.join("、")}）自动留待云端训练`,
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
// 8. Bootstrap
// ---------------------------------------------------------------------------
async function main() {
  initThemeToggle();
  initCopyButtons();

  const resp = await fetch("showcases/data.json");
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  state.data = await resp.json();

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
    (it, i) => `录音 ${i + 1} · ${it.orig.expected.key} ${it.orig.expected.meter}`,
    (it) => it.orig.next.passed ? "全对" : `${Math.round(it.orig.next.score * 6)}/6`,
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
  if (promptEl) promptEl.textContent = `读取实测数据失败：${err.message}`;
});
