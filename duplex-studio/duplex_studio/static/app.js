/** Main controller for Duplex Studio zero-build web workbench. */

import { api } from "./api.js";
import { FocusReviewController, StreamCatalogController, renderD1ScoreCard, renderDashboardView, renderJobsList } from "./views.js";
import { RecordingSlicerCanvas, WaveformController } from "./waveform.js";

const FAMILY_LABELS = {
  idle_wait: "静默等麦 idle_wait",
  open_qa: "日常问答 open_qa",
  barge_in: "打断让话 barge_in",
  backchannel: "短附和 backchannel",
  side_talk: "旁白拒答 side_talk",
  async_delegation: "异步工具 async_delegation",
  compaction_resume: "折叠记忆 compaction_resume",
};

const PHASE_ZH = {
  idle_silence: "纯静默等麦",
  leading_silence: "前置房间静默",
  user_speech: "用户说话（助手静默倾听）",
  user_backchannel: "用户简短附和（助手不停话）",
  side_talk: "旁人闲聊（助手静默拒答）",
  asst_text: "助手发声 + speech_text 词组脉冲",
  asst_cont: "助手发声延续 (speech_cont)",
  backchannel: "助手简短附和 (Backchannel)",
  proactive: "助手主动开口 (Proactive)",
  barge_in_overlap: "用户打断重叠 (让话窗口)",
  barge_in_yield: "助手已让话静默 (Yield)",
  trailing_silence: "句尾收声后静默 (EOS)",
  bg_action: "边说边发后台工具/委托",
  ext_payload: "异步 Partial/Final 载荷到达",
  wait_silence: "静默等待",
};

const ACOUSTIC_SCENE_LABELS = {
  unknown: "未指定 / 自动",
  quiet_room: "安静室内 quiet_room",
  indoor_ambience: "室内底噪 indoor_ambience",
  street_car: "街头/车载 street_car",
  multi_speaker_noise: "多人嘈杂 multi_speaker_noise",
};

const SPECIALIST_LABELS = {
  natural_conversation: "自然对话 natural_conversation",
  interactive_timing: "实时交互时序 interactive_timing",
  dynamic_delegation: "动态工具委托 dynamic_delegation",
  task_completion: "长程任务闭环 task_completion",
};

const MIND_KIND_LABELS = {
  thinking: "思考 (thinking)",
  replan: "重规划 (replan)",
  tool_call: "工具调用思考 (tool_call)",
  delegate: "异步委托思考 (delegate)",
};

const state = {
  project: null,
  capabilities: {},
  recordings: [],
  clips: [],
  activeClip: null,
  activeRecording: null,
  activePreview: null,
  activePeaks: null,
  activeRevisions: [],
  activeAgentDiff: null,
  activeD1Stale: false,
  undoStack: [],
  redoStack: [],
  saving: false,
  editSeq: 0,
  savePendingAgain: false,
  playStopAtMs: null,
  selection: null, // { type: 'span'|'event'|'mind', id }
  auditionTrack: "mix",
  loopSelection: false,
  dirty: false,
  selectedChunkIdx: 0,
  codecDiag: null,
  importMode: "upload",
  viewMode: "studio", // "dashboard" | "review" | "studio" | "stream"
  sidebarClipLimit: 80,
  jobs: [],
  jobPollTimer: null,
};

const $ = (id) => document.getElementById(id);
const audioEl = $("studio-audio");

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function toast(msg, kind = "info") {
  const region = $("toast-region");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  region.appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

function uid(prefix) {
  return `${prefix}_${Math.random().toString(16).slice(2, 10)}`;
}

function isImeOrTextInput(target) {
  if (!target) return false;
  const tag = target.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
}

function setDirty(flag) {
  state.dirty = flag;
  if (flag) state.editSeq += 1;
  const ind = $("save-indicator");
  if (ind) {
    ind.textContent = flag ? "未保存" : "已保存";
    ind.classList.toggle("dirty", flag);
  }
}

function cloneClip(c) {
  return JSON.parse(JSON.stringify(c));
}

function pushUndoSnapshot() {
  if (!state.activeClip) return;
  const snap = cloneClip(state.activeClip);
  const last = state.undoStack[state.undoStack.length - 1];
  if (last && JSON.stringify(last) === JSON.stringify(snap)) return;
  state.undoStack.push(snap);
  if (state.undoStack.length > 40) state.undoStack.shift();
  state.redoStack = [];
  updateUndoButtons();
}

function updateUndoButtons() {
  if ($("btn-undo")) $("btn-undo").disabled = state.undoStack.length === 0;
  if ($("btn-redo")) $("btn-redo").disabled = state.redoStack.length === 0;
}

function performUndo() {
  if (!state.activeClip || !state.undoStack.length) return;
  state.redoStack.push(cloneClip(state.activeClip));
  state.activeClip = state.undoStack.pop();
  setDirty(true);
  updateUndoButtons();
  waveform.setData({ clip: state.activeClip, recording: state.activeRecording, qc: state.activePreview?.qc, selection: state.selection });
  renderClipEditorHeader();
  renderInspector();
  saveActiveClipDebounced();
  toast("已撤销上一步编辑");
}

function performRedo() {
  if (!state.activeClip || !state.redoStack.length) return;
  state.undoStack.push(cloneClip(state.activeClip));
  state.activeClip = state.redoStack.pop();
  setDirty(true);
  updateUndoButtons();
  waveform.setData({ clip: state.activeClip, recording: state.activeRecording, qc: state.activePreview?.qc, selection: state.selection });
  renderClipEditorHeader();
  renderInspector();
  saveActiveClipDebounced();
  toast("已重做编辑");
}

/** Graded native <dialog> confirmation (replaces blocking window.confirm). */
function confirmAction({ title, body, scopeHtml, confirmLabel = "确认删除" }) {
  return new Promise((resolve) => {
    const dlg = $("dlg-confirm");
    $("dlg-confirm-title").textContent = title;
    $("confirm-body").textContent = body;
    $("confirm-scope").innerHTML = scopeHtml;
    $("btn-confirm-ok").textContent = confirmLabel;
    let settled = false;
    const finish = (ok) => {
      if (settled) return;
      settled = true;
      if (dlg.open) dlg.close(ok ? "ok" : "cancel");
      resolve(ok);
    };
    const onOk = () => finish(true);
    const onCancel = () => finish(false);
    const onClose = () => finish(false);
    $("btn-confirm-ok").addEventListener("click", onOk, { once: true });
    $("btn-confirm-cancel").addEventListener("click", onCancel, { once: true });
    dlg.addEventListener("close", onClose, { once: true });
    dlg.showModal();
  });
}

/** Native <dialog> light-dismiss fallback when `closedby` is unsupported (modern-web-guidance `dialog`). */
function installDialogLightDismissFallback() {
  for (const dlg of document.querySelectorAll("dialog.studio-dialog")) {
    dlg.addEventListener("close", () => {
      dlg.returnValue = "";
    });
  }
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dlg of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dlg.addEventListener("pointerdown", (e) => {
        pressedOutside = outside(e, dlg);
      });
      dlg.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e, dlg)) dlg.close();
      });
    }
  }
}

// ---------------------------------------------------------------------------
// Waveform & Slicer Initialization
// ---------------------------------------------------------------------------

const waveform = new WaveformController($("waveform-canvas"), $("waveform-viewport"), {
  onSelect(sel) {
    state.selection = sel;
    waveform.setSelection(sel);
    switchInspectorTab("edit");
    renderInspectorEdit();
  },
  onSeek(ms, autoPlay = false) {
    const sec = Math.max(0, ms / 1000);
    if (Number.isFinite(audioEl.duration)) {
      audioEl.currentTime = Math.min(audioEl.duration, sec);
    } else {
      audioEl.currentTime = sec;
    }
    waveform.setPlayheadMs(ms);
    updatePlayheadReadout(ms);
    if (autoPlay) audioEl.play().catch(() => {});
  },
  onBeforeSpanDrag() {
    pushUndoSnapshot();
  },
  onSpansChanged() {
    setDirty(true);
    renderInspectorEdit();
    saveActiveClipDebounced();
  },
  onCreateSpan(track, kind, startMs, endMs) {
    if (!state.activeClip) return;
    pushUndoSnapshot();
    const sp = {
      id: uid("sp"),
      track,
      kind,
      start_ms: Math.round(startMs),
      end_ms: Math.round(endMs),
      text: "",
      anchors: [],
      asr_draft: "",
    };
    state.activeClip.track_spans.push(sp);
    state.selection = { type: "span", id: sp.id };
    setDirty(true);
    waveform.setData({
      clip: state.activeClip,
      recording: state.activeRecording,
      qc: state.activePreview?.qc,
      selection: state.selection,
    });
    switchInspectorTab("edit");
    renderInspectorEdit();
    saveActiveClipDebounced();
  },
});

let slicerCanvas = null;
let slicerState = { recording: null, peaks: null, existingClips: [] };
let reviewController = null;
let streamController = null;

function updateCliMirror() {
  const btn = $("btn-copy-cli");
  if (!btn) return;
  const projDir = state.project?.summary?.project_dir || "duplex-corpus";
  const base = `python3 duplex-studio/run.py --project "${projDir}"`;
  let cmd = `${base} status`;
  if (state.viewMode === "dashboard") {
    cmd = `${base} dashboard`;
  } else if (state.viewMode === "review") {
    const qm = reviewController?.mode || "pending";
    cmd = `${base} queue --mode ${qm}`;
  } else if (state.viewMode === "stream") {
    cmd = `${base} stream-load --count 10 --clips-per-recording 2`;
  } else if (state.activeClip) {
    cmd = `${base} qc --clip-id ${state.activeClip.id}`;
  }
  btn.dataset.cliCmd = cmd;
  btn.title = `复制等价 CLI 命令：\n${cmd}`;
}

async function switchAppMode(mode, opts = {}) {
  if (state.viewMode === "studio" && state.activeClip && state.dirty) {
    clearTimeout(saveTimer);
    await saveActiveClip(true, "auto_flush_mode_switch", true);
  }
  const prevMode = state.viewMode;
  state.viewMode = mode;
  try {
    localStorage.setItem("duplex_studio_view_mode", mode);
  } catch {}
  for (const btn of document.querySelectorAll("[data-app-mode]")) {
    const active = btn.dataset.appMode === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  $("view-dashboard").hidden = mode !== "dashboard";
  $("view-review").hidden = mode !== "review";
  $("view-studio").hidden = mode !== "studio";
  if ($("view-stream")) $("view-stream").hidden = mode !== "stream";
  if (mode !== "studio" && !audioEl.paused) audioEl.pause();
  if (prevMode === "review" && mode !== "review") {
    const rqAudio = document.getElementById("rq-audio");
    if (rqAudio && !rqAudio.paused) rqAudio.pause();
  }
  if (prevMode === "stream" && mode !== "stream") {
    for (const a of document.querySelectorAll("#view-stream audio")) a.pause();
  }
  updateCliMirror();

  const viewCtx = {
    capabilities: state.capabilities,
    switchMode: (m, o) => switchAppMode(m, o),
    openInStudio: async (clipId) => {
      await switchAppMode("studio", { skipActiveReload: true });
      await openClip(clipId);
    },
    onQueueChanged: () => updateCliMirror(),
    openImport: () => $("dlg-import").showModal(),
    openExport: () => openExportDialog(),
    onJobStarted: (job) => handleJobStarted(job),
    refreshListsOnly: () => refreshListsOnly(),
    toast: (m, k) => toast(m, k),
  };

  if (mode === "dashboard") {
    await renderDashboardView($("view-dashboard"), viewCtx);
  } else if (mode === "review") {
    if (!reviewController) {
      reviewController = new FocusReviewController($("view-review"), viewCtx);
    }
    await reviewController.load(opts);
  } else if (mode === "stream") {
    if (!streamController) {
      streamController = new StreamCatalogController($("view-stream"), viewCtx);
    } else {
      streamController.ctx = viewCtx;
    }
    await streamController.load(true);
  } else if (mode === "studio") {
    await refreshListsOnly();
    if (!opts.skipActiveReload && state.activeClip && !state.dirty) {
      const latestMeta = state.clips.find((c) => c.id === state.activeClip.id);
      if (latestMeta) {
        await openClip(state.activeClip.id);
      } else if (state.clips.length) {
        await openClip(state.clips[0].id);
      }
    }
    waveform.draw();
  }
}

async function refreshJobs(silent = true) {
  try {
    const res = await api.listJobs(30);
    const prevRunning = state.jobs.filter((j) => j.status === "running" || j.status === "queued").map((j) => j.id);
    state.jobs = res.jobs || [];
    const active = state.jobs.filter((j) => j.status === "running" || j.status === "queued");
    const dot = $("jobs-status-dot");
    const txt = $("jobs-pill-text");
    if (active.length) {
      const top = active[0];
      dot?.classList.add("running");
      dot?.classList.remove("ready");
      if (txt) txt.textContent = `运行中 ${active.length} (${top.done}/${top.total || "?"})`;
    } else {
      dot?.classList.remove("running");
      if (state.jobs.length && state.jobs[0].status === "completed") dot?.classList.add("ready");
      if (txt) txt.textContent = `任务 ${state.jobs.length}`;
    }

    if ($("dlg-jobs")?.open) {
      renderJobsList($("jobs-list-box"), state.jobs, {
        onCancel: async (id) => {
          await api.cancelJob(id);
          toast("已发送取消请求");
          refreshJobs(false);
        },
        onRefresh: () => refreshJobs(false),
      });
    }

    // Detect newly completed job -> refresh project data automatically!
    const finishedNow = prevRunning.some((id) => {
      const cur = state.jobs.find((j) => j.id === id);
      return cur && cur.status !== "running" && cur.status !== "queued";
    });
    if (finishedNow) {
      const latest = state.jobs.find((j) => prevRunning.includes(j.id));
      if (latest?.status === "completed") toast(latest.message || "后台任务已完成", "ok");
      else if (latest?.status === "failed") toast(latest.message || "后台任务失败", "error");
      else if (latest?.status === "cancelled") toast(latest.message || "后台任务已取消");
      await refreshListsOnly();
      if (state.viewMode === "studio" && state.activeClip && !state.dirty) {
        await openClip(state.activeClip.id);
      } else if (state.viewMode === "dashboard") {
        // Avoid clobbering unsaved GUIDELINES.md text if the user is actively focused inside it
        const gEl = document.getElementById("guidelines-editor");
        if (!gEl || document.activeElement !== gEl) await switchAppMode("dashboard");
      } else if (state.viewMode === "review") {
        await switchAppMode("review");
      } else if (state.viewMode === "stream") {
        await switchAppMode("stream");
      }
    }

    if (active.length > 0 && !state.jobPollTimer) {
      state.jobPollTimer = setInterval(() => refreshJobs(true), 1200);
    } else if (active.length === 0 && state.jobPollTimer) {
      clearInterval(state.jobPollTimer);
      state.jobPollTimer = null;
    }
  } catch (err) {
    if (!silent) toast(`读取任务列表失败：${err.message}`, "error");
  }
}

function handleJobStarted(job) {
  toast(`后台任务已启动：${job.title}`, "ok");
  refreshJobs(true);
  if (!$("dlg-jobs").open) {
    $("dlg-jobs").showModal();
    refreshJobs(false);
  }
}

// ---------------------------------------------------------------------------
// Data Loading & Persistence
// ---------------------------------------------------------------------------

let saveTimer = null;
function saveActiveClipDebounced() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    if (state.activeClip && state.dirty) saveActiveClip(true, "autosave", false);
  }, 550);
}

async function ensureFlushed(reason = "auto_flush") {
  clearTimeout(saveTimer);
  if (state.activeClip && state.dirty) {
    await saveActiveClip(true, reason, true);
  }
}

async function saveActiveClip(silent = false, reason = "edit", recordRevision = true) {
  if (!state.activeClip) return;
  if (state.saving) {
    state.savePendingAgain = true;
    return;
  }
  state.saving = true;
  state.savePendingAgain = false;
  const sentSeq = state.editSeq;
  const clipId = state.activeClip.id;
  const payload = cloneClip(state.activeClip);
  try {
    const res = await api.saveClip(clipId, payload, { actor: "human", reason, recordRevision });
    // Only apply server snapshot if user hasn't typed newer edits while PUT was in flight
    const stillSameClip = state.activeClip && state.activeClip.id === clipId;
    if (stillSameClip && state.editSeq === sentSeq) {
      state.activeClip = res.clip;
      state.activeClip.mind_spans = state.activeClip.mind_spans || [];
      state.activeRecording = res.recording;
      state.activePreview = res.preview;
      if (res.revisions) state.activeRevisions = res.revisions;
      if (res.agent_diff !== undefined) state.activeAgentDiff = res.agent_diff;
      if (res.d1_score_stale !== undefined) state.activeD1Stale = Boolean(res.d1_score_stale);
      setDirty(false);
      // During silent autosave while typing inside an inspector input, NEVER rebuild
      // #inspector-edit-pane innerHTML (which would kill Chinese IME composition & focus).
      const editPane = $("inspector-edit-pane");
      const typingInsideEdit = Boolean(silent && editPane && editPane.contains(document.activeElement));
      renderClipEditorHeader();
      renderChunkGrid();
      if (typingInsideEdit) {
        renderInspectorCompaction();
        renderInspectorQC();
        renderInspectorHistory();
      } else {
        renderInspector();
      }
      waveform.setData({
        clip: state.activeClip,
        recording: state.activeRecording,
        qc: state.activePreview?.qc,
        selection: state.selection,
      });
    } else if (stillSameClip) {
      state.savePendingAgain = true;
    }
    refreshListsOnly().catch(() => {});
    if (!silent) toast(recordRevision ? "片段标注已保存（新版本已记入谱系）" : "草稿已保存", "ok");
  } catch (err) {
    toast(`保存失败：${err.message}`, "error");
  } finally {
    state.saving = false;
    if (state.savePendingAgain && state.activeClip && state.dirty) {
      state.savePendingAgain = false;
      saveActiveClipDebounced();
    }
  }
}

async function refreshAll(selectClipId = null) {
  const [proj, recsRes, clipsRes] = await Promise.all([
    api.getProject(),
    api.listRecordings(),
    api.listClips(),
  ]);
  state.project = proj;
  state.capabilities = proj.capabilities || {};
  state.recordings = recsRes.recordings || [];
  state.clips = clipsRes.clips || [];

  renderTopbar();
  renderSidebarLists();

  const targetId =
    selectClipId ||
    (state.activeClip && state.clips.some((c) => c.id === state.activeClip.id)
      ? state.activeClip.id
      : state.clips[0]?.id || null);

  if (targetId) {
    await openClip(targetId);
  } else {
    state.activeClip = null;
    $("empty-stage").hidden = false;
    $("editor-layout").hidden = true;
    renderInspector();
  }
}

async function refreshListsOnly() {
  const [recsRes, clipsRes] = await Promise.all([api.listRecordings(), api.listClips()]);
  state.recordings = recsRes.recordings || [];
  state.clips = clipsRes.clips || [];
  renderSidebarLists();
}

async function openClip(clipId, reloadAudio = true) {
  // Flush pending dirty edits before switching to a different clip (zero silent data loss)
  if (state.activeClip && state.activeClip.id !== clipId && state.dirty) {
    clearTimeout(saveTimer);
    await saveActiveClip(true, "auto_flush_before_switch", true);
  }
  const switchingClip = !state.activeClip || state.activeClip.id !== clipId;
  const [clipRes, peaksRes] = await Promise.all([api.getClip(clipId), api.getClipPeaks(clipId, 1400)]);
  state.activeClip = clipRes.clip;
  state.activeClip.mind_spans = state.activeClip.mind_spans || [];
  state.activeRecording = clipRes.recording;
  state.activePreview = clipRes.preview;
  state.activeRevisions = clipRes.revisions || [];
  state.activeAgentDiff = clipRes.agent_diff || null;
  state.activeD1Stale = Boolean(clipRes.d1_score_stale);
  state.activePeaks = peaksRes;
  state.codecDiag = null;
  state.selectedChunkIdx = 0;
  if (switchingClip) {
    state.undoStack = [];
    state.redoStack = [];
    updateUndoButtons();
  }

  if (
    state.selection &&
    !(
      (state.selection.type === "span" && state.activeClip.track_spans.some((s) => s.id === state.selection.id)) ||
      (state.selection.type === "event" && state.activeClip.events.some((e) => e.id === state.selection.id)) ||
      (state.selection.type === "mind" && (state.activeClip.mind_spans || []).some((m) => m.id === state.selection.id))
    )
  ) {
    state.selection = null;
  }

  setDirty(false);
  $("empty-stage").hidden = true;
  $("editor-layout").hidden = false;

  renderSidebarLists();
  renderClipEditorHeader();
  renderChunkGrid();
  renderInspector();
  updateCliMirror();
  waveform.setData({
    clip: state.activeClip,
    recording: state.activeRecording,
    peaks: state.activePeaks,
    qc: state.activePreview?.qc,
    selection: state.selection,
  });

  if (reloadAudio) loadAudioSource(false);
}

function loadAudioSource(preserveTime = true) {
  if (!state.activeClip) return;
  const prevT = preserveTime ? audioEl.currentTime : 0;
  const wasPlaying = preserveTime && !audioEl.paused;
  audioEl.src = `/api/clips/${encodeURIComponent(state.activeClip.id)}/audio?track=${state.auditionTrack}&v=${Date.now()}`;
  audioEl.playbackRate = Number($("playback-rate").value || 1);
  if (preserveTime && prevT > 0) {
    audioEl.addEventListener(
      "loadedmetadata",
      () => {
        audioEl.currentTime = Math.min(audioEl.duration || prevT, prevT);
        if (wasPlaying) audioEl.play().catch(() => {});
      },
      { once: true }
    );
  }
}

// ---------------------------------------------------------------------------
// Rendering Functions
// ---------------------------------------------------------------------------

function renderTopbar() {
  const dir = state.project?.summary?.project_dir || "";
  const shortDir = dir.split("/").slice(-2).join("/");
  const brandEl = document.querySelector(".brand-title");
  if (brandEl && shortDir) brandEl.title = `Duplex Studio · ${shortDir}`;
  updateCliMirror();

  const caps = state.capabilities;
  const asrLabel = caps.omni_api_warm ? "r2t2 (常驻热启)" : "r2t2 ASR";
  const asrTitle = caps.omni_api_warm
    ? "已连通本地 omni-api 常驻 R2T2 服务，单段听写无需冷加载权重"
    : caps.r2t2_asr
      ? "将调用本机 r2t2 CLI（启动本地 omni-api 可跳过每次冷加载）"
      : "本机未检测到 r2t2 权重";
  const d1Detail = caps.d1_omni_detail || {};
  const d1Title = caps.d1_omni
    ? `${caps.d1_omni_model || "d1-Omni-2B"} 本机零生成多模态打分已就绪`
    : d1Detail.reason || "本机未检测到 LiquidAI/d1-Omni-2B 权重";
  const nasReady = Boolean(caps.nas_stream);
  const nasLabel = nasReady ? `NAS 流式 (${caps.nas_stream_items || 0})` : "NAS 流式";
  const nasTitle = nasReady
    ? `已连通 ${caps.nas_stream_url}（${caps.nas_stream_items} 组 · ${caps.nas_stream_hours}h，点击打开 NAS 流式库）`
    : `未连通 ${caps.nas_stream_url || "NAS 流式服务"}（点击前往配置）`;
  const items = [
    [asrLabel, caps.r2t2_asr || caps.omni_api_warm, asrTitle, false],
    ["LiquidCodec", caps.lfm3_codec, caps.lfm3_codec ? "12.5 Hz LiquidCodec 已就绪" : "本机未检测到权重", false],
    ["Breeze-TTS", caps.breeze_tts, caps.breeze_tts ? "Breeze-TTS 替换合成已就绪" : "本机未检测到权重", false],
    ["d1-Omni-2B", caps.d1_omni, d1Title, false],
    [nasLabel, nasReady, nasTitle, true],
  ];
  $("caps-row").innerHTML = items
    .map(([label, ready, title, clickable]) =>
      clickable
        ? `<button type="button" class="meta-chip meta-chip-btn" data-open-stream-chip title="${esc(title)}"><i class="cap-dot ${ready ? "ready" : ""}"></i>${esc(label)}</button>`
        : `<span class="meta-chip" title="${esc(title)}"><i class="cap-dot ${ready ? "ready" : ""}"></i>${esc(label)}</span>`
    )
    .join("");
  $("caps-row").querySelector("[data-open-stream-chip]")?.addEventListener("click", () => switchAppMode("stream"));
}

function renderSidebarLists() {
  $("count-clips").textContent = String(state.clips.length);
  $("count-recordings").textContent = String(state.recordings.length);

  const fStatus = $("filter-status").value;
  const fFam = $("filter-family").value;

  const filtered = state.clips.filter((c) => {
    if (fStatus === "ignored") {
      if (!c.ignored) return false;
    } else if (fStatus === "blocked") {
      if (c.blocker_count === 0) return false;
    } else if (fStatus === "d1_low") {
      if (c.ignored || !c.d1_score || (c.d1_score.tier !== "low" && Number(c.d1_score.composite_score) >= 60)) return false;
    } else if (fStatus === "d1_mismatch") {
      if (c.ignored || !c.d1_score?.family_mismatch) return false;
    } else if (fStatus !== "all") {
      if (c.ignored || c.review_status !== fStatus) return false;
    }
    if (fFam !== "all" && c.primary_family !== fFam) return false;
    return true;
  });

  const clipList = $("clip-list");
  if (!filtered.length) {
    clipList.innerHTML = `<div class="muted" style="padding:12px 6px;font-size:12px;">暂无匹配的标注片段</div>`;
  } else {
    const visible = filtered.slice(0, state.sidebarClipLimit);
    const remaining = filtered.length - visible.length;
    clipList.innerHTML =
      visible
        .map((c, idx) => {
          const active = state.activeClip && state.activeClip.id === c.id ? "selected" : "";
          const deferCls = idx >= 14 ? "deferred-row" : "";
          const statusCls = c.ignored ? "warn" : c.review_status === "reviewed" ? "ok" : c.review_status === "rejected" ? "danger" : "";
          const statusLabel = c.ignored
            ? `已忽略(${c.review_status === "reviewed" ? "原审校" : c.review_status === "rejected" ? "原驳回" : "原草稿"})`
            : c.review_status === "reviewed"
              ? "已审校"
              : c.review_status === "rejected"
                ? "已驳回"
                : "草稿";
          const qcBadge =
            c.blocker_count > 0
              ? `<span class="badge danger">${c.blocker_count} 阻断</span>`
              : c.warning_count > 0
                ? `<span class="badge warn">${c.warning_count} 提醒</span>`
                : `<span class="badge ok">QC 通过</span>`;
          const d1Badge = c.d1_score
            ? `<span class="badge mono ${c.d1_score.tier === "high" ? "ok" : c.d1_score.tier === "low" ? "danger" : "warn"}" title="d1-Omni-2B 综合分${c.d1_score.stale ? "（标注已改）" : ""}">d1 ${Math.round(Number(c.d1_score.composite_score || 0))}${c.d1_score.family_mismatch ? "!" : ""}</span>`
            : "";
          const streamBadge =
            c.storage_mode === "stream_http"
              ? `<span class="badge brand" title="NAS 零拷贝 HTTP Range 流式引用">流</span>`
              : "";
          return `
            <button type="button" class="list-item ${active} ${deferCls}" data-open-clip="${esc(c.id)}">
              <div class="list-item-head">
                <span class="list-item-title">${esc(c.title)}</span>
                <span class="mono" style="font-size:11px;color:var(--ink-muted)">${(c.effective_duration_ms / 1000).toFixed(1)}s</span>
              </div>
              <div class="list-item-meta">
                ${streamBadge}
                <span class="badge ${statusCls}">${statusLabel}</span>
                <span class="badge">${esc(c.primary_family)}</span>
                ${qcBadge}
                ${d1Badge}
              </div>
            </button>`;
        })
        .join("") +
      (remaining > 0
        ? `<button type="button" class="btn btn-xs" id="btn-sidebar-more" style="width:100%;margin-top:6px;">继续流式显示更多（剩余 ${remaining} 条）</button>`
        : "");
    $("btn-sidebar-more")?.addEventListener("click", () => {
      state.sidebarClipLimit += 80;
      renderSidebarLists();
    });
  }

  const recList = $("recording-list");
  if (!state.recordings.length) {
    recList.innerHTML = `<div class="muted" style="padding:12px 6px;font-size:12px;">尚未导入原始录音</div>`;
  } else {
    recList.innerHTML = state.recordings
      .map(
        (r) => `
        <div class="list-item">
          <div class="list-item-head">
            <span class="list-item-title">${esc(r.name)}</span>
            <span class="mono" style="font-size:11px;color:var(--ink-muted)">${(r.duration_ms / 1000).toFixed(1)}s</span>
          </div>
          <div class="list-item-meta">
            ${r.storage_mode === "stream_http" ? `<span class="badge brand">NAS 流式</span>` : ""}
            <span class="badge">${esc(r.channel_layout)}</span>
            <span class="badge">${r.clip_count || 0} 片段</span>
            <span class="badge">${esc(r.user_speaker_id)}</span>
          </div>
          <div class="row-actions">
            <button type="button" class="btn btn-xs" data-slice-rec="${esc(r.id)}">切出新片段</button>
            <button type="button" class="btn btn-xs" data-edit-rec="${esc(r.id)}">元数据</button>
          </div>
        </div>`
      )
      .join("");
  }
}

function renderClipEditorHeader() {
  const c = state.activeClip;
  const r = state.activeRecording;
  if (!c || !r) return;

  $("clip-title-input").value = c.title || "";
  const sceneTag = r.acoustic_scene && r.acoustic_scene !== "unknown" ? ` · ${r.acoustic_scene}` : "";
  const streamTag = r.storage_mode === "stream_http" ? " · NAS流式" : "";
  $("clip-source-badge").textContent = `${r.channel_layout}${r.swap_channels ? " (已互换)" : ""}${streamTag} · ${(c.effective_duration_ms / 1000).toFixed(2)}s${sceneTag}`;
  const fam = state.activePreview?.primary_family || "open_qa";
  $("clip-family-badge").textContent = FAMILY_LABELS[fam] || fam;

  const d1Chip = $("clip-d1-badge");
  if (d1Chip) {
    if (c.d1_score) {
      const scVal = Number(c.d1_score.composite_score || 0).toFixed(0);
      const mis = c.d1_score.family_mismatch ? ` · 建议 ${c.d1_score.predicted_family?.choice}` : "";
      const st = state.activeD1Stale ? " · 待重评" : "";
      d1Chip.textContent = `d1 ${scVal}${mis}${st}`;
      d1Chip.hidden = false;
    } else {
      d1Chip.hidden = true;
    }
  }
  const d1Btn = $("btn-d1-score-clip");
  if (d1Btn) {
    d1Btn.disabled = !state.capabilities.d1_omni;
  }

  for (const btn of document.querySelectorAll("[data-review]")) {
    btn.classList.toggle("active", btn.dataset.review === c.review_status);
  }
  const ignBtn = $("btn-toggle-ignore");
  if (ignBtn) {
    ignBtn.setAttribute("aria-pressed", String(Boolean(c.ignored)));
    ignBtn.classList.toggle("btn-danger", Boolean(c.ignored));
    ignBtn.textContent = c.ignored ? "已忽略（点击恢复）" : "忽略";
  }
  $("chk-mute-outside").checked = Boolean(c.mute_assistant_outside_spans);
  $("user-gain-slider").value = String(c.user_gain_db || 0);
  $("user-gain-val").textContent = `${c.user_gain_db || 0} dB`;
  $("asst-gain-slider").value = String(c.assistant_gain_db || 0);
  $("asst-gain-val").textContent = `${c.assistant_gain_db || 0} dB`;

  $("count-compaction").textContent = String((c.compacted_segments || []).length);
  const bCnt = state.activePreview?.qc?.blockers?.length || 0;
  const wCnt = state.activePreview?.qc?.warnings?.length || 0;
  $("count-qc").textContent = String(bCnt + wCnt);
  if ($("count-history")) $("count-history").textContent = String(state.activeRevisions.length);
  updateUndoButtons();
}

function renderChunkGrid() {
  const prev = state.activePreview;
  if (!prev) return;
  $("grid-stats-chip").textContent =
    `${prev.total_chunks} chunks · 静默 ${prev.silent_chunks} / 发声 ${prev.spoken_chunks} (词组脉冲 ${prev.speech_text_chunks})`;

  const strip = $("chunk-strip");
  strip.innerHTML = prev.timeline
    .map(
      (ch, idx) =>
        `<div class="chunk-cell ph-${esc(ch.phase)} ${idx === state.selectedChunkIdx ? "selected" : ""}" data-chunk-idx="${idx}" title="#${ch.chunk_index} ${ch.t_start_s.toFixed(2)}s ${esc(ch.spoken_text || ch.decision_kind)}"></div>`
    )
    .join("");

  // Higgs RSI Rollout vs Ground-Truth comparison strip
  const roWrap = $("rollout-strip-wrap");
  const roSum = prev.rollout_summary;
  if (roWrap) {
    if (roSum) {
      roWrap.hidden = false;
      $("rollout-summary-text").textContent =
        `Rollout 对比 [${roSum.arm_name}] · 一致率 ${(roSum.match_rate * 100).toFixed(1)}% · 误开口 ${roSum.false_speak_chunks.length} 块 / 漏开口 ${roSum.missed_speak_chunks.length} 块 (共 ${roSum.compared_chunks} 块)`;
      $("rollout-strip").innerHTML = prev.timeline
        .map((ch, idx) => {
          const ro = ch.rollout;
          const cls = ro ? `ro-${esc(ro.status)}` : "ph-wait_silence";
          const tip = ro
            ? `#${ch.chunk_index} Rollout: ${ro.status}${ro.pred_text ? ` 「${ro.pred_text}」` : ""}`
            : `#${ch.chunk_index} 未覆盖`;
          return `<div class="chunk-cell ${cls} ${idx === state.selectedChunkIdx ? "selected" : ""}" data-chunk-idx="${idx}" title="${esc(tip)}"></div>`;
        })
        .join("");
    } else {
      roWrap.hidden = true;
      if ($("rollout-strip")) $("rollout-strip").innerHTML = "";
    }
  }

  updateChunkInspector(state.selectedChunkIdx);

  const bursts = prev.native_6_12_bursts || [];
  $("burst-row").innerHTML = bursts.length
    ? bursts
        .map(
          (b) =>
            `<span class="burst-chip"><code>#${b.chunk_index}@${b.t_s.toFixed(2)}s</code>${esc(b.text)}</span>`
        )
        .join("")
    : `<span class="muted" style="font-size:12px;">当前片段无助手发声脉冲（全静默样本）</span>`;
}

function updateChunkInspector(idx) {
  const ch = state.activePreview?.timeline?.[idx];
  if (!ch) return;
  const parts = [
    `chunk #${ch.chunk_index} [${ch.t_start_s.toFixed(2)}s–${ch.t_end_s.toFixed(2)}s]`,
    `阶段: ${PHASE_ZH[ch.phase] || ch.phase}`,
    `决策: ${ch.decision_kind}`,
    `用户轨 RMS: ${Number(ch.user_rms_db).toFixed(1)} dBFS`,
  ];
  if (ch.user_text) parts.push(`用户文本: 「${ch.user_text}」`);
  if (ch.context_text) parts.push(`环境提示: ${ch.context_text}`);
  if (ch.spoken_text) parts.push(`助手词组脉冲: 「${ch.spoken_text}」`);
  if (ch.mind?.length) {
    parts.push(`思考轨: ${ch.mind.map((m) => `${m.kind}${m.text ? `「${m.text}」` : ""}`).join(" / ")}`);
  }
  if (ch.rollout) {
    const rLabel =
      ch.rollout.status === "match"
        ? "一致"
        : ch.rollout.status === "false_speak"
          ? "误开口(false_speak)"
          : "漏开口(missed_speak)";
    parts.push(
      `模型 Rollout: ${rLabel}${ch.rollout.pred_text ? `「${ch.rollout.pred_text}」` : ""}${ch.rollout.latency_ms != null ? ` (${ch.rollout.latency_ms}ms)` : ""}`
    );
  }
  if (ch.background_actions?.length) {
    parts.push(`后台动作: ${ch.background_actions.map((a) => `${a.kind}[${a.task_id}]`).join(", ")}`);
  }
  if (ch.external_payloads?.length) {
    parts.push(`异步载荷: ${ch.external_payloads.map((p) => `${p.status}:${p.content}`).join(" | ")}`);
  }
  $("chunk-inspector").textContent = parts.join("  |  ");
}

function renderInspector() {
  renderInspectorEdit();
  renderInspectorCompaction();
  renderInspectorQC();
  renderInspectorHistory();
}

function renderInspectorHistory() {
  const pane = $("inspector-history-pane");
  if (!pane) return;
  if (!state.activeClip) {
    pane.innerHTML = "";
    return;
  }
  const diff = state.activeAgentDiff;
  const diffHtml = diff?.has_agent_draft
    ? `<div class="qc-item">
         <div class="qc-msg"><strong>AI 预标 vs 人工校对（Ellf 溯源）</strong></div>
         <div class="mono" style="font-size:12px;display:grid;gap:3px;">
           <div>预标来源：${esc(diff.agent_actor)}</div>
           <div>人工已改写：${diff.human_edited ? "是" : "尚未改动"}</div>
           <div>文本字符修正率：${diff.text_char_edit_rate != null ? `${(Number(diff.text_char_edit_rate) * 100).toFixed(1)}%` : "仅 VAD（未跑 ASR）"}</div>
           <div>平均边界微调：${Number(diff.boundary_shift_ms_mean || 0).toFixed(0)} ms</div>
           <div>区间数增减：${diff.span_count_delta >= 0 ? "+" : ""}${diff.span_count_delta}</div>
         </div>
       </div>`
    : `<p class="muted" style="font-size:12px;margin:0 0 10px;">该片段尚无 AI 预标基线（运行 VAD+ASR 预标后自动记录人机差异率）。</p>`;

  const revs = state.activeRevisions || [];
  pane.innerHTML = `
    <div class="insp-section">
      <h3><span>人机校对统计</span></h3>
      ${diffHtml}
    </div>
    <div class="insp-section">
      <h3><span>不可变修订谱系 (${revs.length})</span></h3>
      <p class="muted" style="font-size:11.5px;margin:0 0 8px;">550ms 自动保存落盘草稿不膨胀版本；按 ⌘S、切段或修改审校状态/元数据时铸造不可变修订并把旧版标为 superseded。</p>
      ${
        revs.length
          ? revs
              .map(
                (rv) => `
            <div class="qc-item">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
                <span class="mono" style="font-size:11.5px;font-weight:600;">#${rv.seq} · ${esc(rv.actor)}</span>
                <span class="badge ${rv.is_active ? "ok" : ""}">${rv.is_active ? "当前激活" : "superseded"}</span>
              </div>
              <div class="muted mono" style="font-size:11px;margin-bottom:6px;">
                ${esc(rv.reason)} · ${esc(rv.review_status)}${rv.ignored ? " · ignored" : ""} · ${rv.span_count}段/${rv.event_count}事件 · ${esc(rv.created_at.slice(11, 19))}Z
              </div>
              ${
                rv.is_active
                  ? ""
                  : `<button type="button" class="btn btn-xs" data-restore-rev="${esc(rv.rev_id)}">恢复为新修订</button>`
              }
            </div>`
              )
              .join("")
          : `<div class="muted" style="font-size:12px;">保存后自动生成首条修订记录。</div>`
      }
    </div>`;

  for (const btn of pane.querySelectorAll("[data-restore-rev]")) {
    btn.addEventListener("click", async () => {
      const revId = btn.dataset.restoreRev;
      btn.disabled = true;
      try {
        const res = await api.restoreClipRevision(state.activeClip.id, revId);
        state.activeClip = res.clip;
        state.activeRecording = res.recording;
        state.activePreview = res.preview;
        state.activeRevisions = res.revisions || [];
        state.activeAgentDiff = res.agent_diff || null;
        setDirty(false);
        await openClip(state.activeClip.id, true);
        toast(`已从修订 ${revId} 恢复为新版本`, "ok");
      } catch (err) {
        toast(`恢复失败：${err.message}`, "error");
      } finally {
        btn.disabled = false;
      }
    });
  }
}

function renderInspectorEdit() {
  const pane = $("inspector-edit-pane");
  const clip = state.activeClip;
  if (!clip) {
    pane.innerHTML = `<div class="muted" style="font-size:12.5px;">选择或导入一个片段后即可编辑区间、事件、文本锚点与替换音频。</div>`;
    return;
  }

  // Case 1: Selected TrackSpan
  if (state.selection?.type === "span") {
    const sp = clip.track_spans.find((s) => s.id === state.selection.id);
    if (sp) {
      const isAsst = sp.track === "assistant";
      const kindOpts =
        sp.track === "user"
          ? `<option value="user_speech" ${sp.kind === "user_speech" ? "selected" : ""}>用户说话</option>
             <option value="side_talk" ${sp.kind === "side_talk" ? "selected" : ""}>旁人闲聊</option>
             <option value="backchannel" ${sp.kind === "backchannel" ? "selected" : ""}>用户短附和（不停话）</option>`
          : `<option value="speech" ${sp.kind === "speech" ? "selected" : ""}>助手主回复</option>
             <option value="backchannel" ${sp.kind === "backchannel" ? "selected" : ""}>助手短附和</option>
             <option value="proactive" ${sp.kind === "proactive" ? "selected" : ""}>主动开口 (proactive)</option>`;
      const sideRecallHtml =
        sp.track === "user" && sp.kind === "side_talk"
          ? `<div class="form-field">
               <label for="sp-recall-kws">旁白信息召回关键词（逗号分隔，用于校验助手后续主动提及）</label>
               <input id="sp-recall-kws" type="text" value="${esc((sp.recall_keywords || []).join(","))}" placeholder="例如：八点,机场,改签" />
             </div>`
          : "";

      const anchorsHtml = isAsst
        ? `
          <div class="insp-section">
            <h3><span>native_6_12 手动时间锚点（可选）</span></h3>
            <p class="muted" style="font-size:11.5px;margin:0 0 6px;">默认按标点停顿自动排布词组脉冲；如需把某个字钉到播放头偏移，直接选字位点击即可。</p>
            <div class="form-grid-2" style="margin-bottom:6px;">
              <input id="anchor-char-idx" type="number" min="1" max="${Math.max(1, (sp.text || "").length - 1)}" value="${Math.max(1, Math.floor((sp.text || "").length / 2))}" aria-label="锚定字符索引" />
              <button type="button" class="btn btn-xs" id="btn-add-anchor">在播放头钉锚点</button>
            </div>
            <div class="anchor-list">
              ${
                (sp.anchors || []).length
                  ? sp.anchors
                      .map(
                        (a, i) => `
                    <div class="anchor-row mono">
                      <span>字位 #${a.char_index}（「${esc(sp.text.slice(a.char_index, a.char_index + 3))}」）→ +${a.offset_ms}ms</span>
                      <button type="button" class="btn btn-xs btn-danger" data-del-anchor="${i}">删</button>
                    </div>`
                      )
                      .join("")
                  : `<div class="muted" style="font-size:12px;">使用默认标点加权自动排布</div>`
              }
            </div>
          </div>`
        : "";

      const overrideHtml = isAsst
        ? `
          <div class="insp-section">
            <h3><span>助手单段干净音频替换插槽</span></h3>
            ${
              sp.audio_override
                ? `<div class="qc-item">
                     <div class="qc-msg">已绑定替换音频（<code>${esc(sp.audio_override.kind)}</code>）</div>
                     <audio controls preload="metadata" src="/files/${esc(sp.audio_override.rel_path)}" style="width:100%;height:30px;"></audio>
                     <div class="row-actions">
                       <button type="button" class="btn btn-xs btn-danger" id="btn-clear-override">清除替换（恢复原助手轨）</button>
                     </div>
                   </div>`
                : `<p class="muted" style="font-size:12px;margin:0 0 8px;">当前直采原始助手轨。若原轨有串音，或需要补齐工具/记忆类样本，可上传干净 WAV 或调用本机模型单段替换。</p>`
            }
            <div class="form-field">
              <label for="ov-wav-input">上传干净替换 WAV</label>
              <input id="ov-wav-input" type="file" accept="audio/*,.wav,.flac,.mp3,.m4a" />
            </div>
            <div class="row-actions">
              <button type="button" class="btn btn-xs" id="btn-ov-upload">上传绑定</button>
              <button type="button" class="btn btn-xs" id="btn-ov-breeze" ${state.capabilities.breeze_tts ? "" : "disabled"}>Breeze-TTS 合成替换</button>
              <button type="button" class="btn btn-xs" id="btn-ov-lfm3" ${state.capabilities.lfm3_codec ? "" : "disabled"}>LFM3 自声合成替换</button>
            </div>
          </div>`
        : "";

      pane.innerHTML = `
        <div class="insp-section">
          <h3>
            <span>编辑发声区间（${isAsst ? "助手轨" : "用户轨"}）</span>
            <button type="button" class="btn btn-xs btn-danger" id="btn-del-selected">删除区间</button>
          </h3>
          <div class="form-grid-2">
            <div class="form-field">
              <label for="sp-track">所属轨道</label>
              <select id="sp-track">
                <option value="user" ${sp.track === "user" ? "selected" : ""}>用户轨 (user)</option>
                <option value="assistant" ${sp.track === "assistant" ? "selected" : ""}>助手轨 (assistant)</option>
              </select>
            </div>
            <div class="form-field">
              <label for="sp-kind">区间类型</label>
              <select id="sp-kind">${kindOpts}</select>
            </div>
          </div>
          <div class="form-grid-2">
            <div class="form-field">
              <label for="sp-start-ms">起点（ms）</label>
              <input id="sp-start-ms" type="number" min="0" step="10" value="${sp.start_ms}" />
            </div>
            <div class="form-field">
              <label for="sp-end-ms">终点（ms）</label>
              <input id="sp-end-ms" type="number" min="10" step="10" value="${sp.end_ms}" />
            </div>
          </div>
          <div class="row-actions" style="margin-bottom:10px;">
            <button type="button" class="btn btn-xs" id="btn-set-start-ph">起点=播放头</button>
            <button type="button" class="btn btn-xs" id="btn-set-end-ph">终点=播放头</button>
            <button type="button" class="btn btn-xs" id="btn-snap-160">对齐 160ms</button>
            <button type="button" class="btn btn-xs" id="btn-split-ph" title="在当前播放头拆成两段 (S)">播放头切分</button>
            <button type="button" class="btn btn-xs" id="btn-play-span">试听本段</button>
            <button type="button" class="btn btn-xs" id="btn-span-asr" ${state.capabilities.r2t2_asr ? "" : "disabled"}>单段重听写</button>
          </div>
          <div class="form-field">
            <label for="sp-text">中文同步文本${isAsst ? "（必填，建议带句尾标点 。！？）" : "（纯审计与检索用，不会因果泄漏进模型输入）"}</label>
            <textarea id="sp-text" placeholder="输入对应中文口语文本…">${esc(sp.text)}</textarea>
          </div>
          ${sideRecallHtml}
          ${
            sp.asr_draft
              ? `<div class="muted" style="font-size:11.5px;">r2t2 ASR 初稿：${esc(sp.asr_draft)}</div>`
              : ""
          }
        </div>
        ${anchorsHtml}
        ${overrideHtml}
      `;
      bindSpanInspectorHandlers(sp);
      return;
    }
  }

  // Case 2: Selected DuplexEvent
  if (state.selection?.type === "event") {
    const ev = clip.events.find((e) => e.id === state.selection.id);
    if (ev) {
      pane.innerHTML = renderEventEditorHtml(ev);
      bindEventInspectorHandlers(ev);
      return;
    }
  }

  // Case 2b: Selected MindSpan (Higgs asynchronous thinking/replan/tool-call lane)
  if (state.selection?.type === "mind") {
    const ms = (clip.mind_spans || []).find((m) => m.id === state.selection.id);
    if (ms) {
      pane.innerHTML = `
        <div class="insp-section">
          <h3>
            <span>编辑思考/工具轨（MindSpan）</span>
            <button type="button" class="btn btn-xs btn-danger" id="btn-del-mind">删除思考段</button>
          </h3>
          <div class="form-grid-2">
            <div class="form-field">
              <label for="ms-kind">思考类型</label>
              <select id="ms-kind">
                ${Object.entries(MIND_KIND_LABELS)
                  .map(([k, lbl]) => `<option value="${k}" ${ms.kind === k ? "selected" : ""}>${esc(lbl)}</option>`)
                  .join("")}
              </select>
            </div>
            <div class="form-field">
              <label for="ms-task-id">关联 task_id（可选）</label>
              <input id="ms-task-id" type="text" value="${esc(ms.task_id || "")}" placeholder="如 task_1" />
            </div>
          </div>
          <div class="form-grid-2">
            <div class="form-field">
              <label for="ms-start-ms">起点（ms）</label>
              <input id="ms-start-ms" type="number" min="0" step="10" value="${ms.start_ms}" />
            </div>
            <div class="form-field">
              <label for="ms-end-ms">终点（ms）</label>
              <input id="ms-end-ms" type="number" min="80" step="10" value="${ms.end_ms}" />
            </div>
          </div>
          <div class="row-actions" style="margin-bottom:10px;">
            <button type="button" class="btn btn-xs" id="btn-ms-start-ph">起点=播放头</button>
            <button type="button" class="btn btn-xs" id="btn-ms-end-ph">终点=播放头</button>
            <button type="button" class="btn btn-xs" id="btn-ms-snap">对齐 160ms</button>
          </div>
          <div class="form-field">
            <label for="ms-text">内部思考 / 重规划 / 工具规划内容（将按 160ms chunk 自动切片）</label>
            <textarea id="ms-text" placeholder="例如：用户说太贵了，放弃推荐高档餐厅，改查人均 100 以内评分高的馆子…">${esc(ms.content || "")}</textarea>
          </div>
        </div>`;
      bindMindInspectorHandlers(ms);
      return;
    }
  }

  // Case 3: Overview of current clip + metadata (includes relocated family/split/specialist/acoustics)
  const r = state.activeRecording;
  const nfText =
    r && r.noise_floor_dbfs != null
      ? `底噪 ${Number(r.noise_floor_dbfs).toFixed(1)} dBFS${r.snr_db != null ? ` · SNR ${Number(r.snr_db).toFixed(1)} dB` : ""}`
      : "未测得底噪";
  pane.innerHTML = `
    <div class="insp-section">
      <h3>
        <span>片段概览与训练分组</span>
        <button type="button" class="btn btn-xs btn-danger" id="btn-del-clip">删除片段</button>
      </h3>
      <div class="form-grid-2">
        <div class="form-field">
          <label for="clip-family-select">主家族覆盖</label>
          <select id="clip-family-select">
            <option value="" ${!clip.primary_family_override ? "selected" : ""}>家族：自动推断</option>
            ${Object.entries(FAMILY_LABELS)
              .map(([k, lbl]) => `<option value="${k}" ${clip.primary_family_override === k ? "selected" : ""}>${esc(lbl)}</option>`)
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label for="clip-split-lock">切分锁定</label>
          <select id="clip-split-lock">
            <option value="" ${!clip.locked_split ? "selected" : ""}>切分：自动防泄漏</option>
            <option value="train" ${clip.locked_split === "train" ? "selected" : ""}>锁定 train</option>
            <option value="val" ${clip.locked_split === "val" ? "selected" : ""}>锁定 val</option>
            <option value="test" ${clip.locked_split === "test" ? "selected" : ""}>锁定 test</option>
          </select>
        </div>
      </div>
      <div class="form-grid-2">
        <div class="form-field">
          <label for="clip-specialist-select">MOPD 专长分组</label>
          <select id="clip-specialist-select">
            <option value="" ${!clip.specialist_group ? "selected" : ""}>自动推断 (${esc(state.activePreview?.specialist_group || "natural_conversation")})</option>
            ${Object.entries(SPECIALIST_LABELS)
              .map(([k, lbl]) => `<option value="${k}" ${clip.specialist_group === k ? "selected" : ""}>${esc(lbl)}</option>`)
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label for="rec-acoustic-scene">声学环境场景</label>
          <select id="rec-acoustic-scene">
            ${Object.entries(ACOUSTIC_SCENE_LABELS)
              .map(([k, lbl]) => `<option value="${k}" ${(r?.acoustic_scene || "unknown") === k ? "selected" : ""}>${esc(lbl)}</option>`)
              .join("")}
          </select>
        </div>
      </div>
      <div class="muted mono" style="font-size:11.5px;margin-bottom:8px;">录音实测：${esc(nfText)}</div>
      <div class="form-field">
        <label for="clip-topic-input">主题标签 topic（防跨 split 泄漏）</label>
        <input id="clip-topic-input" type="text" value="${esc(clip.topic || "")}" />
      </div>
      <div class="form-grid-2">
        <div class="form-field">
          <label for="rec-cluster-input">会话聚类 cluster_id</label>
          <input id="rec-cluster-input" type="text" value="${esc(r?.cluster_id || "")}" />
        </div>
        <div class="form-field">
          <label for="rec-uspk-input">用户说话人 ID</label>
          <input id="rec-uspk-input" type="text" value="${esc(r?.user_speaker_id || "")}" />
        </div>
      </div>
      <div class="form-field">
        <label for="clip-notes-input">备注</label>
        <textarea id="clip-notes-input" style="min-height:56px;">${esc(clip.notes || "")}</textarea>
      </div>
    </div>

    <div class="insp-section">
      <h3><span>发声区间 (${clip.track_spans.length})</span></h3>
      <div class="overview-list">
        ${
          clip.track_spans.length
            ? clip.track_spans
                .map(
                  (s) => `
              <button type="button" class="overview-row" data-jump-span="${esc(s.id)}">
                <span><strong>${s.track === "user" ? "用户" : "助手"}</strong> · ${esc(s.kind)} · ${esc((s.text || "(未填文本)").slice(0, 14))}</span>
                <span class="mono muted">${(s.start_ms / 1000).toFixed(2)}–${(s.end_ms / 1000).toFixed(2)}s</span>
              </button>`
                )
                .join("")
            : `<div class="muted" style="font-size:12px;">尚无发声区间，点击「仅 VAD」或「后台 AI 预标」或在波形上拖选创建。</div>`
        }
      </div>
    </div>

    <div class="insp-section">
      <h3><span>思考/工具轨 MindSpan (${(clip.mind_spans || []).length})</span></h3>
      <div class="overview-list">
        ${
          (clip.mind_spans || []).length
            ? (clip.mind_spans || [])
                .map(
                  (m) => `
              <button type="button" class="overview-row" data-jump-mind="${esc(m.id)}">
                <span><strong>${esc(m.kind)}</strong> · ${esc((m.content || "(未填思考内容)").slice(0, 14))}</span>
                <span class="mono muted">${(m.start_ms / 1000).toFixed(2)}–${(m.end_ms / 1000).toFixed(2)}s</span>
              </button>`
                )
                .join("")
            : `<div class="muted" style="font-size:12px;">尚无异步思考/重规划区间，点击波形工具栏「+ 思考轨」添加。</div>`
        }
      </div>
    </div>

    <div class="insp-section">
      <h3><span>时间轴事件 (${clip.events.length})</span></h3>
      <div class="overview-list">
        ${
          clip.events.length
            ? clip.events
                .map(
                  (ev) => `
              <button type="button" class="overview-row" data-jump-event="${esc(ev.id)}">
                <span><strong>${esc(ev.kind)}</strong></span>
                <span class="mono muted">@${(ev.time_ms / 1000).toFixed(2)}s</span>
              </button>`
                )
                .join("")
            : `<div class="muted" style="font-size:12px;">尚无控制/打断/异步事件。</div>`
        }
      </div>
    </div>
  `;

  $("clip-family-select").addEventListener("change", (e) => {
    clip.primary_family_override = e.target.value || null;
    setDirty(true);
    saveActiveClip(false, "edit_family_override", true);
  });
  $("clip-split-lock").addEventListener("change", (e) => {
    clip.locked_split = e.target.value || null;
    setDirty(true);
    saveActiveClip(false, "edit_split_lock", true);
  });
  $("clip-specialist-select").addEventListener("change", (e) => {
    clip.specialist_group = e.target.value || null;
    setDirty(true);
    saveActiveClip(false, "edit_specialist_group", true);
  });
  $("clip-topic-input").addEventListener("input", (e) => {
    clip.topic = e.target.value;
    setDirty(true);
    saveActiveClipDebounced();
  });
  $("clip-notes-input").addEventListener("input", (e) => {
    clip.notes = e.target.value;
    setDirty(true);
    saveActiveClipDebounced();
  });
  const saveRecMeta = async () => {
    if (!r) return;
    try {
      const res = await api.patchRecording(r.id, {
        cluster_id: $("rec-cluster-input").value.trim() || r.cluster_id,
        user_speaker_id: $("rec-uspk-input").value.trim() || r.user_speaker_id,
        acoustic_scene: $("rec-acoustic-scene").value || "unknown",
      });
      state.activeRecording = res.recording;
      renderClipEditorHeader();
      await refreshListsOnly();
      toast("录音防泄漏分组与声学场景已更新", "ok");
    } catch (err) {
      toast(err.message, "error");
    }
  };
  $("rec-cluster-input").addEventListener("change", saveRecMeta);
  $("rec-uspk-input").addEventListener("change", saveRecMeta);
  $("rec-acoustic-scene").addEventListener("change", saveRecMeta);
  $("btn-del-clip").addEventListener("click", async () => {
    const ok = await confirmAction({
      title: "删除标注片段",
      body: `确定删除标注片段「${clip.title}」吗？此操作会移除该片段 sidecar，但原始录音文件保留不动。`,
      scopeHtml: `<div class="mono" style="font-size:12px;">对象：${esc(clip.id)} · ${clip.track_spans.length} 个发声区间 · ${clip.events.length} 个事件</div>`,
      confirmLabel: "确认删除片段",
    });
    if (!ok) return;
    await api.deleteClip(clip.id);
    toast("片段已删除（原始录音未受影响）", "ok");
    await refreshAll();
  });
  for (const btn of pane.querySelectorAll("[data-jump-span]")) {
    btn.addEventListener("click", () => {
      const id = btn.dataset.jumpSpan;
      const sp = clip.track_spans.find((s) => s.id === id);
      state.selection = { type: "span", id };
      waveform.setSelection(state.selection);
      if (sp) waveform.cb.onSeek(sp.start_ms);
      renderInspectorEdit();
    });
  }
  for (const btn of pane.querySelectorAll("[data-jump-mind]")) {
    btn.addEventListener("click", () => {
      const id = btn.dataset.jumpMind;
      const ms = (clip.mind_spans || []).find((m) => m.id === id);
      state.selection = { type: "mind", id };
      waveform.setSelection(state.selection);
      if (ms) waveform.cb.onSeek(ms.start_ms);
      renderInspectorEdit();
    });
  }
  for (const btn of pane.querySelectorAll("[data-jump-event]")) {
    btn.addEventListener("click", () => {
      const id = btn.dataset.jumpEvent;
      const ev = clip.events.find((e) => e.id === id);
      state.selection = { type: "event", id };
      waveform.setSelection(state.selection);
      if (ev) waveform.cb.onSeek(ev.time_ms);
      renderInspectorEdit();
    });
  }
}

function bindMindInspectorHandlers(ms) {
  const clip = state.activeClip;
  const sync = () => {
    setDirty(true);
    waveform.setData({ clip, recording: state.activeRecording, qc: state.activePreview?.qc, selection: state.selection });
    saveActiveClipDebounced();
  };
  $("ms-kind").addEventListener("change", (e) => {
    pushUndoSnapshot();
    ms.kind = e.target.value;
    sync();
  });
  $("ms-task-id").addEventListener("input", (e) => {
    ms.task_id = e.target.value.trim();
    sync();
  });
  $("ms-start-ms").addEventListener("change", (e) => {
    pushUndoSnapshot();
    ms.start_ms = Math.max(0, Math.min(ms.end_ms - 80, Number(e.target.value) || 0));
    sync();
    renderInspectorEdit();
  });
  $("ms-end-ms").addEventListener("change", (e) => {
    pushUndoSnapshot();
    ms.end_ms = Math.min(clip.effective_duration_ms, Math.max(ms.start_ms + 80, Number(e.target.value) || 80));
    sync();
    renderInspectorEdit();
  });
  $("ms-text").addEventListener("input", (e) => {
    ms.content = e.target.value;
    sync();
  });
  $("btn-ms-start-ph").addEventListener("click", () => {
    const ph = Math.round((audioEl.currentTime || 0) * 1000);
    if (ph < ms.end_ms - 80) {
      pushUndoSnapshot();
      ms.start_ms = ph;
      sync();
      renderInspectorEdit();
    }
  });
  $("btn-ms-end-ph").addEventListener("click", () => {
    const ph = Math.round((audioEl.currentTime || 0) * 1000);
    if (ph > ms.start_ms + 80) {
      pushUndoSnapshot();
      ms.end_ms = Math.min(clip.effective_duration_ms, ph);
      sync();
      renderInspectorEdit();
    }
  });
  $("btn-ms-snap").addEventListener("click", () => {
    pushUndoSnapshot();
    ms.start_ms = Math.round(ms.start_ms / 160) * 160;
    ms.end_ms = Math.min(clip.effective_duration_ms, Math.max(ms.start_ms + 160, Math.round(ms.end_ms / 160) * 160));
    sync();
    renderInspectorEdit();
  });
  $("btn-del-mind").addEventListener("click", () => {
    pushUndoSnapshot();
    clip.mind_spans = (clip.mind_spans || []).filter((m) => m.id !== ms.id);
    state.selection = null;
    sync();
    renderInspectorEdit();
  });
}

function bindSpanInspectorHandlers(sp) {
  const clip = state.activeClip;
  const sync = () => {
    setDirty(true);
    waveform.setData({ clip, recording: state.activeRecording, qc: state.activePreview?.qc, selection: state.selection });
    saveActiveClipDebounced();
  };

  $("sp-track").addEventListener("change", (e) => {
    sp.track = e.target.value;
    sp.kind = sp.track === "user" ? "user_speech" : "speech";
    if (sp.track === "user") {
      sp.anchors = [];
      delete sp.audio_override;
    }
    sync();
    renderInspectorEdit();
  });
  $("sp-kind").addEventListener("change", (e) => {
    sp.kind = e.target.value;
    sync();
    renderInspectorEdit();
  });
  $("sp-recall-kws")?.addEventListener("input", (e) => {
    sp.recall_keywords = e.target.value
      .split(/[,，]/)
      .map((s) => s.trim())
      .filter(Boolean);
    sync();
  });
  $("sp-start-ms").addEventListener("change", (e) => {
    sp.start_ms = Math.max(0, Math.min(sp.end_ms - 80, Number(e.target.value) || 0));
    sync();
    renderInspectorEdit();
  });
  $("sp-end-ms").addEventListener("change", (e) => {
    sp.end_ms = Math.min(clip.effective_duration_ms, Math.max(sp.start_ms + 80, Number(e.target.value) || 80));
    sync();
    renderInspectorEdit();
  });

  const textArea = $("sp-text");
  textArea.addEventListener("input", (e) => {
    sp.text = e.target.value;
    sync();
  });
  // IME-safe Cmd/Ctrl+Enter quick-save inside textarea (modern-web-guidance `ime-safe-enter-submit`)
  textArea.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      if (e.isComposing || e.keyCode === 229) return;
      saveActiveClip();
    }
  });

  $("btn-set-start-ph").addEventListener("click", () => {
    const ph = Math.round((audioEl.currentTime || 0) * 1000);
    if (ph < sp.end_ms - 80) {
      sp.start_ms = ph;
      sync();
      renderInspectorEdit();
    }
  });
  $("btn-set-end-ph").addEventListener("click", () => {
    const ph = Math.round((audioEl.currentTime || 0) * 1000);
    if (ph > sp.start_ms + 80) {
      sp.end_ms = Math.min(clip.effective_duration_ms, ph);
      sync();
      renderInspectorEdit();
    }
  });
  $("btn-snap-160").addEventListener("click", () => {
    pushUndoSnapshot();
    sp.start_ms = Math.round(sp.start_ms / 160) * 160;
    sp.end_ms = Math.max(sp.start_ms + 160, Math.round(sp.end_ms / 160) * 160);
    sp.end_ms = Math.min(clip.effective_duration_ms, sp.end_ms);
    sync();
    renderInspectorEdit();
  });
  $("btn-play-span").addEventListener("click", () => {
    state.playStopAtMs = sp.end_ms;
    audioEl.currentTime = sp.start_ms / 1000;
    audioEl.play().catch(() => {});
  });
  $("btn-split-ph")?.addEventListener("click", async () => {
    const ph = Math.round((audioEl.currentTime || 0) * 1000);
    if (!(sp.start_ms + 80 <= ph && ph <= sp.end_ms - 80)) {
      toast("请先把播放头移到该区间内部（距离两端 ≥ 80 ms）再切分", "error");
      return;
    }
    try {
      await ensureFlushed("before_split_span");
      await api.quickFixClip(clip.id, { action: "split_span_at_ms", span_id: sp.id, split_ms: ph });
      await openClip(clip.id, false);
      toast(`已在 ${(ph / 1000).toFixed(2)}s 处拆成两段`, "ok");
    } catch (err) {
      toast(err.message, "error");
    }
  });
  $("btn-span-asr")?.addEventListener("click", async () => {
    const b = $("btn-span-asr");
    b.disabled = true;
    toast("正在调用本机 r2t2 听写当前单段…");
    try {
      await ensureFlushed("before_span_asr");
      const res = await api.transcribeSpan(clip.id, sp.id);
      await openClip(clip.id, false);
      toast(res.transcript ? `单段听写完成：「${res.transcript}」` : "未识别到语音文字", "ok");
    } catch (err) {
      toast(`单段听写失败：${err.message}`, "error");
    } finally {
      b.disabled = false;
    }
  });
  $("btn-del-selected").addEventListener("click", () => {
    pushUndoSnapshot();
    clip.track_spans = clip.track_spans.filter((s) => s.id !== sp.id);
    state.selection = null;
    sync();
    renderInspectorEdit();
  });

  const addAnchorBtn = $("btn-add-anchor");
  if (addAnchorBtn) {
    addAnchorBtn.addEventListener("click", () => {
      if (!sp.text || sp.text.length < 2) {
        toast("请先填写至少 2 个字的助手文本再添加时间锚点", "error");
        return;
      }
      pushUndoSnapshot();
      const phMs = Math.round((audioEl.currentTime || 0) * 1000);
      const relMs = Math.max(160, Math.min(sp.end_ms - sp.start_ms - 80, phMs - sp.start_ms));
      const rawCi = parseInt($("anchor-char-idx")?.value || "1", 10);
      const ci = Math.max(1, Math.min(sp.text.length - 1, Number.isFinite(rawCi) ? rawCi : 1));
      sp.anchors = (sp.anchors || []).filter((a) => a.char_index !== ci);
      sp.anchors.push({ char_index: ci, offset_ms: relMs });
      sp.anchors.sort((a, b) => a.char_index - b.char_index);
      sync();
      renderInspectorEdit();
      toast(`已将字位 #${ci}（「${sp.text[ci]}」）钉到 +${relMs}ms`, "ok");
    });
  }
  for (const btn of document.querySelectorAll("[data-del-anchor]")) {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.delAnchor);
      sp.anchors.splice(idx, 1);
      sync();
      renderInspectorEdit();
    });
  }

  // Also refresh sidebar after override changes
  const reloadAfterOverride = async (msg) => {
    await refreshListsOnly();
    await openClip(clip.id, true);
    toast(msg, "ok");
  };

  const clearBtn = $("btn-clear-override");
  if (clearBtn) {
    clearBtn.addEventListener("click", async () => {
      try {
        const res = await api.overrideSpanJson(clip.id, sp.id, { action: "clear" });
        state.activeClip = res.clip;
        state.activePreview = res.preview;
        await reloadAfterOverride("已恢复使用原始助手轨");
      } catch (err) {
        toast(err.message, "error");
      }
    });
  }
  const uploadBtn = $("btn-ov-upload");
  if (uploadBtn) {
    uploadBtn.addEventListener("click", async () => {
      const file = $("ov-wav-input").files?.[0];
      if (!file) {
        toast("请先选择一个本地音频文件", "error");
        return;
      }
      const fd = new FormData();
      fd.append("file", file);
      try {
        await api.overrideSpanFile(clip.id, sp.id, fd);
        await reloadAfterOverride("替换音频已绑定到该助手区间");
      } catch (err) {
        toast(err.message, "error");
      }
    });
  }
  for (const [btnId, engine] of [
    ["btn-ov-breeze", "tts_breeze"],
    ["btn-ov-lfm3", "tts_lfm3"],
  ]) {
    const b = $(btnId);
    if (b) {
      b.addEventListener("click", async () => {
        b.disabled = true;
        toast(`正在调用 ${engine} 合成替换音频…`);
        try {
          await api.overrideSpanJson(clip.id, sp.id, { action: engine, text: sp.text });
          await reloadAfterOverride("替换音频合成完成并已绑定");
        } catch (err) {
          toast(err.message, "error");
        } finally {
          b.disabled = false;
        }
      });
    }
  }
}

function renderEventEditorHtml(ev) {
  const p = ev.payload || {};
  let specific = "";
  if (ev.kind === "barge_in") {
    specific = `
      <div class="form-grid-2">
        <div class="form-field">
          <label for="ev-end-ms">助手让话点 end_ms</label>
          <input id="ev-end-ms" type="number" min="0" step="10" value="${ev.end_ms ?? ev.time_ms + 320}" />
        </div>
        <div class="form-field">
          <label for="ev-pivot-ms">转向回答起点 pivot_start_ms（可选）</label>
          <input id="ev-pivot-ms" type="number" min="0" step="10" value="${p.pivot_start_ms ?? ""}" placeholder="自动取下一助手段" />
        </div>
      </div>
      <div class="form-field">
        <label for="ev-note">备注</label>
        <input id="ev-note" type="text" value="${esc(p.note || "")}" />
      </div>`;
  } else if (ev.kind === "background_action") {
    const ak = p.action_kind || "tool_call";
    specific = `
      <div class="form-grid-2">
        <div class="form-field">
          <label for="ev-act-kind">动作类型</label>
          <select id="ev-act-kind">
            <option value="tool_call" ${ak === "tool_call" ? "selected" : ""}>工具调用 (tool_call)</option>
            <option value="backend_delegation" ${ak === "backend_delegation" ? "selected" : ""}>后端委托 (backend_delegation)</option>
          </select>
        </div>
        <div class="form-field">
          <label for="ev-task-id">task_id</label>
          <input id="ev-task-id" type="text" value="${esc(p.task_id || "task_1")}" />
        </div>
      </div>
      ${
        ak === "tool_call"
          ? `<div class="form-field">
               <label for="ev-tool-name">tool_name</label>
               <input id="ev-tool-name" type="text" value="${esc(p.tool_name || "weather_query")}" />
             </div>
             <div class="form-field">
               <label for="ev-tool-args">arguments (JSON)</label>
               <textarea id="ev-tool-args" class="mono">${esc(JSON.stringify(p.arguments ?? {}, null, 2))}</textarea>
             </div>`
          : `<div class="form-field">
               <label for="ev-instruction">委托指令 instruction</label>
               <textarea id="ev-instruction">${esc(p.instruction || "")}</textarea>
             </div>
             <div class="form-field">
               <label for="ev-ctx-sum">上下文摘要 context_summary（可选）</label>
               <input id="ev-ctx-sum" type="text" value="${esc(p.context_summary || "")}" />
             </div>
             <label class="inline-check" for="ev-stream-partial">
               <input id="ev-stream-partial" type="checkbox" ${p.stream_partial ? "checked" : ""} />
               <span>允许流式 Partial 回注 (stream_partial)</span>
             </label>`
      }`;
  } else if (ev.kind === "external_payload") {
    specific = `
      <div class="form-grid-3">
        <div class="form-field">
          <label for="ev-pl-task">task_id</label>
          <input id="ev-pl-task" type="text" value="${esc(p.task_id || "task_1")}" />
        </div>
        <div class="form-field">
          <label for="ev-pl-source">来源</label>
          <select id="ev-pl-source">
            <option value="tool" ${(p.source || "tool") === "tool" ? "selected" : ""}>tool</option>
            <option value="backend_delegation" ${p.source === "backend_delegation" ? "selected" : ""}>backend_delegation</option>
          </select>
        </div>
        <div class="form-field">
          <label for="ev-pl-status">阶段</label>
          <select id="ev-pl-status">
            <option value="partial" ${p.status === "partial" ? "selected" : ""}>partial</option>
            <option value="final" ${(p.status || "final") === "final" ? "selected" : ""}>final</option>
          </select>
        </div>
      </div>
      <div class="form-grid-2">
        <div class="form-field">
          <label for="ev-pl-seq">序号 sequence</label>
          <input id="ev-pl-seq" type="number" min="0" value="${p.sequence ?? 1}" />
        </div>
        <div class="form-field">
          <label for="ev-pl-kws">评测关键词（逗号分隔，可选）</label>
          <input id="ev-pl-kws" type="text" value="${esc((p.required_keywords || []).join(","))}" placeholder="例如：晴,26度" />
        </div>
      </div>
      <div class="form-field">
        <label for="ev-pl-content">回注文本 content</label>
        <textarea id="ev-pl-content">${esc(p.content || "")}</textarea>
      </div>
      <div class="form-field">
        <label for="ev-pl-struct">可选 structured JSON</label>
        <textarea id="ev-pl-struct" class="mono" style="min-height:54px;">${p.structured != null ? esc(JSON.stringify(p.structured, null, 2)) : ""}</textarea>
      </div>`;
  } else {
    specific = `
      <div class="form-field">
        <label for="ev-text-val">${ev.kind === "user_text" ? "用户即时输入文本" : "系统环境/上下文提示文本"}</label>
        <textarea id="ev-text-val">${esc(p.text || "")}</textarea>
      </div>`;
  }

  return `
    <div class="insp-section">
      <h3>
        <span>编辑事件 · ${esc(ev.kind)}</span>
        <button type="button" class="btn btn-xs btn-danger" id="btn-del-event">删除事件</button>
      </h3>
      <div class="form-field">
        <label for="ev-time-ms">发生时刻 time_ms（ms）</label>
        <div class="form-grid-2">
          <input id="ev-time-ms" type="number" min="0" step="10" value="${ev.time_ms}" />
          <button type="button" class="btn btn-sm" id="btn-ev-set-ph">设为当前播放头</button>
        </div>
      </div>
      ${specific}
    </div>`;
}

function bindEventInspectorHandlers(ev) {
  const clip = state.activeClip;
  const sync = () => {
    setDirty(true);
    waveform.setData({ clip, recording: state.activeRecording, qc: state.activePreview?.qc, selection: state.selection });
    saveActiveClipDebounced();
  };

  $("ev-time-ms").addEventListener("change", (e) => {
    pushUndoSnapshot();
    ev.time_ms = Math.max(0, Math.min(clip.effective_duration_ms, Number(e.target.value) || 0));
    if (ev.kind === "barge_in" && ev.end_ms != null && ev.end_ms < ev.time_ms) {
      ev.end_ms = ev.time_ms;
    }
    sync();
    if (ev.kind === "barge_in") renderInspectorEdit();
  });
  $("btn-ev-set-ph").addEventListener("click", () => {
    pushUndoSnapshot();
    ev.time_ms = Math.round((audioEl.currentTime || 0) * 1000);
    if (ev.kind === "barge_in" && ev.end_ms != null && ev.end_ms < ev.time_ms) {
      ev.end_ms = ev.time_ms;
    }
    sync();
    renderInspectorEdit();
  });
  $("btn-del-event").addEventListener("click", () => {
    pushUndoSnapshot();
    clip.events = clip.events.filter((e) => e.id !== ev.id);
    state.selection = null;
    sync();
    renderInspectorEdit();
  });

  if (ev.kind === "barge_in") {
    $("ev-end-ms").addEventListener("change", (e) => {
      ev.end_ms = Math.max(ev.time_ms, Number(e.target.value) || ev.time_ms);
      sync();
    });
    $("ev-pivot-ms").addEventListener("change", (e) => {
      const v = e.target.value.trim();
      ev.payload.pivot_start_ms = v === "" ? null : Math.max(0, Number(v) || 0);
      sync();
    });
    $("ev-note").addEventListener("input", (e) => {
      ev.payload.note = e.target.value;
      sync();
    });
  } else if (ev.kind === "background_action") {
    $("ev-act-kind").addEventListener("change", (e) => {
      ev.payload.action_kind = e.target.value;
      sync();
      renderInspectorEdit();
    });
    $("ev-task-id").addEventListener("input", (e) => {
      ev.payload.task_id = e.target.value;
      sync();
    });
    if ($("ev-tool-name")) {
      $("ev-tool-name").addEventListener("input", (e) => {
        ev.payload.tool_name = e.target.value;
        sync();
      });
      $("ev-tool-args").addEventListener("change", (e) => {
        try {
          ev.payload.arguments = JSON.parse(e.target.value || "{}");
          sync();
        } catch {
          toast("arguments 不是合法 JSON", "error");
        }
      });
    } else {
      $("ev-instruction").addEventListener("input", (e) => {
        ev.payload.instruction = e.target.value;
        sync();
      });
      $("ev-ctx-sum").addEventListener("input", (e) => {
        ev.payload.context_summary = e.target.value || null;
        sync();
      });
      $("ev-stream-partial").addEventListener("change", (e) => {
        ev.payload.stream_partial = e.target.checked;
        sync();
      });
    }
  } else if (ev.kind === "external_payload") {
    $("ev-pl-task").addEventListener("input", (e) => { ev.payload.task_id = e.target.value; sync(); });
    $("ev-pl-source").addEventListener("change", (e) => { ev.payload.source = e.target.value; sync(); });
    $("ev-pl-status").addEventListener("change", (e) => { ev.payload.status = e.target.value; sync(); });
    $("ev-pl-seq").addEventListener("change", (e) => { ev.payload.sequence = Number(e.target.value) || 0; sync(); });
    $("ev-pl-kws").addEventListener("input", (e) => {
      ev.payload.required_keywords = e.target.value
        .split(/[,，]/)
        .map((s) => s.trim())
        .filter(Boolean);
      sync();
    });
    $("ev-pl-content").addEventListener("input", (e) => { ev.payload.content = e.target.value; sync(); });
    $("ev-pl-struct").addEventListener("change", (e) => {
      const raw = e.target.value.trim();
      if (!raw) {
        ev.payload.structured = null;
        sync();
        return;
      }
      try {
        ev.payload.structured = JSON.parse(raw);
        sync();
      } catch {
        toast("structured 不是合法 JSON", "error");
      }
    });
  } else {
    $("ev-text-val").addEventListener("input", (e) => {
      ev.payload.text = e.target.value;
      sync();
    });
  }
}

function renderInspectorCompaction() {
  const pane = $("inspector-compaction-pane");
  const clip = state.activeClip;
  if (!clip) {
    pane.innerHTML = "";
    return;
  }
  const segs = clip.compacted_segments || [];
  pane.innerHTML = `
    <div class="insp-section">
      <h3>
        <span>前置折叠历史（CompactedSegment）</span>
        <button type="button" class="btn btn-xs btn-primary" id="btn-add-compacted">+ 新增摘要</button>
      </h3>
      <p class="muted" style="font-size:12px;margin:0 0 10px;">
        用于 <code>compaction_resume</code> 或长会话上下文延续：在 160 ms 音频流前注入纯文本历史摘要与工具摘要。
      </p>
      ${
        segs.length
          ? segs
              .map(
                (s, i) => `
            <div class="qc-item">
              <div class="form-grid-2">
                <div class="form-field">
                  <label>start_chunk</label>
                  <input type="number" min="0" value="${s.start_chunk}" data-cmp-field="start_chunk" data-cmp-idx="${i}" />
                </div>
                <div class="form-field">
                  <label>end_chunk</label>
                  <input type="number" min="0" value="${s.end_chunk}" data-cmp-field="end_chunk" data-cmp-idx="${i}" />
                </div>
              </div>
              <div class="form-field">
                <label>对话历史摘要 turns_summary</label>
                <textarea style="min-height:64px;" data-cmp-field="turns_summary" data-cmp-idx="${i}">${esc(s.turns_summary)}</textarea>
              </div>
              <div class="form-field">
                <label>工具历史摘要 tool_summary（可选）</label>
                <input type="text" value="${esc(s.tool_summary || "")}" data-cmp-field="tool_summary" data-cmp-idx="${i}" />
              </div>
              <div class="form-field">
                <label>挂起未完成任务 pending_tasks（逗号或换行分隔，可选）</label>
                <input type="text" value="${esc((s.pending_tasks || []).join(", "))}" data-cmp-field="pending_tasks" data-cmp-idx="${i}" placeholder="例如：核对周三航班号, 查目的地天气" />
              </div>
              <div class="form-field">
                <label>必提召回关键词 required_recall_keywords（逗号分隔，可选）</label>
                <input type="text" value="${esc((s.required_recall_keywords || []).join(", "))}" data-cmp-field="required_recall_keywords" data-cmp-idx="${i}" placeholder="例如：周三,虹桥" />
              </div>
              <div class="row-actions">
                <button type="button" class="btn btn-xs btn-danger" data-del-cmp="${i}">删除此条</button>
              </div>
            </div>`
              )
              .join("")
          : `<div class="muted" style="font-size:12px;">当前片段无前置折叠历史。</div>`
      }
    </div>`;

  $("btn-add-compacted").addEventListener("click", () => {
    clip.compacted_segments.push({
      id: uid("cmp"),
      start_chunk: 0,
      end_chunk: 180,
      turns_summary: "用户此前告知了行程时间与关键约束。",
      tool_summary: "",
      pending_tasks: [],
      required_recall_keywords: [],
    });
    setDirty(true);
    renderInspectorCompaction();
    saveActiveClipDebounced();
  });
  for (const el of pane.querySelectorAll("[data-cmp-field]")) {
    el.addEventListener("input", () => {
      const idx = Number(el.dataset.cmpIdx);
      const field = el.dataset.cmpField;
      if (field === "start_chunk" || field === "end_chunk") {
        clip.compacted_segments[idx][field] = Math.max(0, Number(el.value) || 0);
      } else if (field === "pending_tasks" || field === "required_recall_keywords") {
        clip.compacted_segments[idx][field] = el.value
          .split(/[,，\n]/)
          .map((x) => x.trim())
          .filter(Boolean);
      } else {
        clip.compacted_segments[idx][field] = el.value;
      }
      setDirty(true);
      saveActiveClipDebounced();
    });
  }
  for (const btn of pane.querySelectorAll("[data-del-cmp]")) {
    btn.addEventListener("click", () => {
      clip.compacted_segments.splice(Number(btn.dataset.delCmp), 1);
      setDirty(true);
      renderInspectorCompaction();
      saveActiveClipDebounced();
    });
  }
}

let d1ScoreInFlight = false;

async function runD1ScoreForActiveClip() {
  if (!state.activeClip || d1ScoreInFlight) return;
  d1ScoreInFlight = true;
  const targetClipId = state.activeClip.id;
  const hdrBtn = $("btn-d1-score-clip");
  const qcBtn = $("inspector-qc-pane")?.querySelector("[data-d1-action='score']");
  if (hdrBtn) hdrBtn.disabled = true;
  if (qcBtn) qcBtn.disabled = true;
  toast("正在运行本机 d1-Omni-2B 自动打分（首次加载需数秒，后续毫秒级）…");
  try {
    await ensureFlushed("before_d1_score");
    const res = await api.scoreClipD1(targetClipId, { force: true, include_audio: true });
    if (state.activeClip?.id === targetClipId) {
      state.activeClip = res.clip;
      state.activeD1Stale = Boolean(res.d1_score_stale);
      state.activePreview = res.preview || state.activePreview;
      renderClipEditorHeader();
      renderInspectorQC();
      switchInspectorTab("qc");
    }
    refreshListsOnly().catch(() => {});
    toast(
      `d1-Omni 打分完成：${Number(res.d1_score.composite_score).toFixed(1)} 分 (${res.d1_score.latency_ms}ms)`,
      "ok"
    );
  } catch (err) {
    toast(`d1 打分失败：${err.message}`, "error");
  } finally {
    d1ScoreInFlight = false;
    if (hdrBtn) hdrBtn.disabled = !state.capabilities.d1_omni;
    const latestQcBtn = $("inspector-qc-pane")?.querySelector("[data-d1-action='score']");
    if (latestQcBtn) latestQcBtn.disabled = !state.capabilities.d1_omni;
  }
}

function renderInspectorQC() {
  const pane = $("inspector-qc-pane");
  const qc = state.activePreview?.qc;
  if (!qc || !state.activeClip) {
    pane.innerHTML = "";
    return;
  }

  const renderQuickFixes = (fixes = []) =>
    fixes.length
      ? `<div class="row-actions">${fixes
          .map(
            (fx, idx) =>
              `<button type="button" class="btn btn-xs btn-primary" data-qfix='${esc(JSON.stringify(fx))}'>${esc(fx.label)}</button>`
          )
          .join("")}</div>`
      : "";

  const blockersHtml = qc.blockers.length
    ? qc.blockers
        .map(
          (b) => `
        <div class="qc-item blocker">
          <p class="qc-msg"><strong>阻断 · ${esc(b.code)}</strong><br/>${esc(b.message)}</p>
          ${renderQuickFixes(b.quick_fixes)}
        </div>`
        )
        .join("")
    : `<div class="qc-item"><span class="badge ok">硬门控全部通过（0 阻断）</span></div>`;

  const warnsHtml = qc.warnings.length
    ? qc.warnings
        .map(
          (w) => `
        <div class="qc-item warning">
          <p class="qc-msg"><strong>提醒 · ${esc(w.code)}</strong><br/>${esc(w.message)}</p>
          ${renderQuickFixes(w.quick_fixes)}
        </div>`
        )
        .join("")
    : `<div class="muted" style="font-size:12px;">无声学提醒。</div>`;

  const m = qc.metrics;
  const diagHtml = state.codecDiag
    ? state.codecDiag.spans.length
      ? state.codecDiag.spans
          .map(
            (s) => `
          <div class="qc-item">
            <div class="qc-msg"><strong>${esc(s.text || s.span_id)}</strong> · ${s.duration_s}s (${s.num_frames} 帧)${s.cer != null ? ` · CER ${(s.cer * 100).toFixed(1)}%` : ""}</div>
            ${s.asr_transcript ? `<div class="muted" style="font-size:11.5px;margin-bottom:4px;">r2t2 往返听写：${esc(s.asr_transcript)}</div>` : ""}
            <audio controls preload="metadata" src="/files/${esc(s.roundtrip_rel_path)}" style="width:100%;height:28px;"></audio>
          </div>`
          )
          .join("")
      : `<div class="muted" style="font-size:12px;">${esc(state.codecDiag.note || "无助手发声段")}</div>`
    : `<p class="muted" style="font-size:12px;margin:0;">检查当前助手人声经 12.5 Hz LiquidCodec 编解码后的清晰度与 r2t2 CER。</p>`;

  const d1SectionHtml = renderD1ScoreCard(state.activeClip.d1_score || null, {
    stale: state.activeD1Stale,
    compact: false,
    declaredFamily: state.activePreview?.primary_family || "",
    d1Ready: Boolean(state.capabilities.d1_omni),
    showClear: true,
  });

  pane.innerHTML = `
    <div class="insp-section">
      <h3><span>d1-Omni-2B 自动打分（分诊参考）</span></h3>
      ${d1SectionHtml}
    </div>
    <div class="insp-section">
      <h3><span>声学与协议硬门控 (${qc.blockers.length})</span></h3>
      ${blockersHtml}
    </div>
    <div class="insp-section">
      <h3><span>声学与韵律提醒 (${qc.warnings.length})</span></h3>
      ${warnsHtml}
    </div>
    <div class="insp-section">
      <h3><span>量化指标</span></h3>
      <div class="mono" style="font-size:12px;display:grid;gap:4px;">
        <div>前置静默：${(m.leading_silence_ms / 1000).toFixed(2)} s</div>
        <div>平均轮次响应延迟：${m.mean_response_gap_ms != null ? `${Number(m.mean_response_gap_ms).toFixed(0)} ms` : "—"}</div>
        <div>用户轨均方根：${m.user_mean_rms_db.toFixed(1)} dBFS</div>
        <div>助手轨均方根：${m.assistant_mean_rms_db.toFixed(1)} dBFS</div>
        <div>MOPD 专长分组：${esc(qc.specialist_group || "natural_conversation")}</div>
        <div>原始声道拓扑：${esc(m.channel_layout)}</div>
      </div>
    </div>
    <div class="insp-section">
      <h3><span>模型 Rollout 对比导入（Higgs RSI）</span></h3>
      <p class="muted" style="font-size:11.5px;margin:0 0 6px;">导入本地评估输出的 rollout JSON（含 <code>chunks</code> 数组），在时间轴下方逐块高亮误开口与漏开口。</p>
      <div class="form-field" style="margin-bottom:6px;">
        <input id="rollout-file-input" type="file" accept=".json,application/json" aria-label="选择 Rollout JSON 文件" />
      </div>
      <div class="row-actions">
        <button type="button" class="btn btn-xs" id="btn-import-rollout">导入 Rollout 对比</button>
      </div>
    </div>
    <div class="insp-section">
      <h3>
        <span>LiquidCodec 往返体检</span>
        <button type="button" class="btn btn-xs" id="btn-run-codec-diag" ${state.capabilities.lfm3_codec ? "" : "disabled"}>运行诊断</button>
      </h3>
      ${diagHtml}
    </div>
  `;

  for (const btn of pane.querySelectorAll("[data-qfix]")) {
    btn.addEventListener("click", async () => {
      const fx = JSON.parse(btn.dataset.qfix);
      try {
        await api.quickFixClip(state.activeClip.id, fx);
        await refreshListsOnly();
        await openClip(state.activeClip.id, true);
        toast(`已执行一键修复：${fx.label}`, "ok");
      } catch (err) {
        toast(err.message, "error");
      }
    });
  }

  pane.querySelector("[data-d1-action='score']")?.addEventListener("click", () => runD1ScoreForActiveClip());
  pane.querySelector("[data-d1-action='clear']")?.addEventListener("click", async () => {
    if (!state.activeClip) return;
    try {
      const res = await api.scoreClipD1(state.activeClip.id, { clear: true });
      state.activeClip = res.clip;
      state.activeD1Stale = false;
      renderClipEditorHeader();
      renderInspectorQC();
      refreshListsOnly().catch(() => {});
      toast("已清除当前片段的 d1-Omni 打分记录");
    } catch (err) {
      toast(err.message, "error");
    }
  });
  pane.querySelector("[data-d1-action='apply-family']")?.addEventListener("click", async (ev) => {
    const fam = ev.currentTarget.dataset.d1Family;
    if (!state.activeClip || !fam) return;
    pushUndoSnapshot();
    state.activeClip.primary_family_override = fam;
    setDirty(true);
    await saveActiveClip(false, `apply_d1_family:${fam}`, true);
    toast(`已采纳 d1-Omni 建议家族：${fam}`, "ok");
  });

  $("btn-import-rollout")?.addEventListener("click", async () => {
    const file = $("rollout-file-input")?.files?.[0];
    if (!file) {
      toast("请先选择一个 Rollout JSON 文件", "error");
      return;
    }
    try {
      const parsed = JSON.parse(await file.text());
      await ensureFlushed("before_import_rollout");
      await api.importRollout(state.activeClip.id, parsed);
      await openClip(state.activeClip.id, false);
      toast("已导入模型 Rollout 对比条", "ok");
    } catch (err) {
      toast(`导入 Rollout 失败：${err.message}`, "error");
    }
  });

  const diagBtn = $("btn-run-codec-diag");
  if (diagBtn) {
    diagBtn.addEventListener("click", async () => {
      diagBtn.disabled = true;
      toast("正在运行 12.5 Hz LiquidCodec 往返与 r2t2 听写检查…");
      try {
        state.codecDiag = await api.runCodecDiagnostic(state.activeClip.id);
        renderInspectorQC();
        toast("LiquidCodec 往返体检完成", "ok");
      } catch (err) {
        toast(err.message, "error");
      } finally {
        diagBtn.disabled = false;
      }
    });
  }
}

function switchInspectorTab(tabName) {
  for (const btn of document.querySelectorAll("[data-inspector-tab]")) {
    const active = btn.dataset.inspectorTab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  $("inspector-edit-pane").hidden = tabName !== "edit";
  $("inspector-compaction-pane").hidden = tabName !== "compaction";
  $("inspector-qc-pane").hidden = tabName !== "qc";
  if ($("inspector-history-pane")) $("inspector-history-pane").hidden = tabName !== "history";
}

function updatePlayheadReadout(ms) {
  const chunkIdx = Math.floor(ms / 160);
  $("playhead-readout").textContent = `${(ms / 1000).toFixed(3).padStart(6, "0")} s · #${chunkIdx}`;
  for (const cell of document.querySelectorAll(".chunk-cell.playing")) {
    cell.classList.remove("playing");
  }
  const activeCell = document.querySelector(`.chunk-cell[data-chunk-idx="${chunkIdx}"]`);
  if (activeCell) activeCell.classList.add("playing");
}

// ---------------------------------------------------------------------------
// Playback Sync Loop
// ---------------------------------------------------------------------------

function tickPlayback() {
  if (state.activeClip && !audioEl.paused) {
    const ms = Math.round(audioEl.currentTime * 1000);
    if (state.loopSelection && state.selection?.type === "span") {
      const sp = state.activeClip.track_spans.find((s) => s.id === state.selection.id);
      if (sp && ms >= sp.end_ms) {
        audioEl.currentTime = sp.start_ms / 1000;
      }
    }
    waveform.setPlayheadMs(ms);
    updatePlayheadReadout(ms);
  }
  requestAnimationFrame(tickPlayback);
}

audioEl.addEventListener("play", () => { $("btn-play").textContent = "暂停"; });
audioEl.addEventListener("pause", () => {
  state.playStopAtMs = null;
  $("btn-play").textContent = "播放";
});
audioEl.addEventListener("ended", () => {
  state.playStopAtMs = null;
  $("btn-play").textContent = "播放";
});
audioEl.addEventListener("timeupdate", () => {
  const ms = Math.round(audioEl.currentTime * 1000);
  if (state.playStopAtMs != null && ms >= state.playStopAtMs) {
    state.playStopAtMs = null;
    audioEl.pause();
  }
  waveform.setPlayheadMs(ms);
  updatePlayheadReadout(ms);
});

// ---------------------------------------------------------------------------
// Top-Level Event Bindings & Modals
// ---------------------------------------------------------------------------

function wireUI() {
  installDialogLightDismissFallback();

  // Close buttons for native <dialog>
  for (const btn of document.querySelectorAll("[data-close-dialog]")) {
    btn.addEventListener("click", () => {
      const dlg = $(btn.dataset.closeDialog);
      if (dlg?.open) dlg.close("cancel");
    });
  }

  // App 3-mode switcher & CLI mirror copy
  for (const btn of document.querySelectorAll("[data-app-mode]")) {
    btn.addEventListener("click", () => switchAppMode(btn.dataset.appMode));
  }
  $("btn-copy-cli")?.addEventListener("click", async () => {
    const txt = $("btn-copy-cli")?.dataset.cliCmd || "";
    try {
      await navigator.clipboard.writeText(txt);
      toast(`已复制等价 CLI：${txt}`, "ok");
    } catch {
      toast(`CLI: ${txt}`);
    }
  });
  $("btn-open-jobs")?.addEventListener("click", () => {
    $("dlg-jobs").showModal();
    refreshJobs(false);
  });
  $("btn-refresh-jobs")?.addEventListener("click", () => refreshJobs(false));

  // Narrow-viewport collapsible sidebar drawer toggle (#F5)
  const sidebarEl = $("studio-sidebar");
  const drawerBtn = $("btn-toggle-sidebar-drawer");
  if (sidebarEl && drawerBtn) {
    const syncDrawerBtn = () => {
      const collapsed = sidebarEl.classList.contains("narrow-collapsed");
      drawerBtn.setAttribute("aria-expanded", String(!collapsed));
      drawerBtn.textContent = collapsed ? "展开片段与录音列表 ▸" : "收起片段与录音列表 ▾";
    };
    if (window.innerWidth <= 1180) sidebarEl.classList.add("narrow-collapsed");
    syncDrawerBtn();
    drawerBtn.addEventListener("click", () => {
      sidebarEl.classList.toggle("narrow-collapsed");
      syncDrawerBtn();
      waveform.draw();
    });
  }

  // Sidebar tabs
  for (const btn of document.querySelectorAll("[data-sidebar-tab]")) {
    btn.addEventListener("click", () => {
      const t = btn.dataset.sidebarTab;
      for (const b of document.querySelectorAll("[data-sidebar-tab]")) {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      }
      $("sidebar-clips-pane").hidden = t !== "clips";
      $("sidebar-recordings-pane").hidden = t !== "recordings";
    });
  }

  // Inspector tabs
  for (const btn of document.querySelectorAll("[data-inspector-tab]")) {
    btn.addEventListener("click", () => switchInspectorTab(btn.dataset.inspectorTab));
  }

  // Sidebar filters & item clicks
  $("filter-status").addEventListener("change", renderSidebarLists);
  $("filter-family").addEventListener("change", renderSidebarLists);
  $("clip-list").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-open-clip]");
    if (btn) openClip(btn.dataset.openClip);
  });
  $("recording-list").addEventListener("click", async (e) => {
    const sliceBtn = e.target.closest("[data-slice-rec]");
    if (sliceBtn) {
      openSliceDialog(sliceBtn.dataset.sliceRec);
      return;
    }
    const editBtn = e.target.closest("[data-edit-rec]");
    if (editBtn) {
      const rec = state.recordings.find((r) => r.id === editBtn.dataset.editRec);
      if (!rec) return;
      $("rm-id").value = rec.id;
      $("rm-name").value = rec.name;
      $("rm-cluster").value = rec.cluster_id;
      $("rm-uspk").value = rec.user_speaker_id;
      $("rm-aspk").value = rec.assistant_speaker_id || "assistant_default";
      $("rm-lock").value = rec.locked_split || "";
      $("rm-swap").checked = Boolean(rec.swap_channels);
      $("rm-notes").value = rec.notes || "";
      $("dlg-rec-meta").showModal();
    }
  });

  $("form-rec-meta").addEventListener("submit", async (e) => {
    e.preventDefault();
    const recId = $("rm-id").value;
    const btn = $("btn-rm-save");
    btn.disabled = true;
    try {
      const res = await api.patchRecording(recId, {
        name: $("rm-name").value.trim(),
        cluster_id: $("rm-cluster").value.trim(),
        user_speaker_id: $("rm-uspk").value.trim(),
        assistant_speaker_id: $("rm-aspk").value.trim(),
        locked_split: $("rm-lock").value || null,
        swap_channels: $("rm-swap").checked,
        notes: $("rm-notes").value,
      });
      $("dlg-rec-meta").close("ok");
      if (state.activeRecording && state.activeRecording.id === recId) {
        state.activeRecording = res.recording;
        await openClip(state.activeClip.id, true);
      } else {
        await refreshListsOnly();
      }
      toast("录音元数据与防泄漏分组已更新", "ok");
    } catch (err) {
      toast(`保存失败：${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  });

  // Clip header controls
  $("clip-title-input").addEventListener("input", (e) => {
    if (!state.activeClip) return;
    state.activeClip.title = e.target.value;
    setDirty(true);
    saveActiveClipDebounced();
  });
  $("clip-title-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      if (e.isComposing || e.keyCode === 229) return;
      saveActiveClip();
    }
  });

  for (const btn of document.querySelectorAll("[data-review]")) {
    btn.addEventListener("click", async () => {
      if (!state.activeClip) return;
      const next = btn.dataset.review;
      if (next === "reviewed" && (state.activePreview?.qc?.blockers?.length || 0) > 0) {
        switchInspectorTab("qc");
        toast("当前片段存在 QC 阻断项，请先一键修复后再标记已审校", "error");
        return;
      }
      state.activeClip.review_status = next;
      setDirty(true);
      await saveActiveClip(false, `review:${next}`);
    });
  }

  $("btn-toggle-ignore")?.addEventListener("click", async () => {
    if (!state.activeClip) return;
    const btn = $("btn-toggle-ignore");
    btn.disabled = true;
    try {
      await ensureFlushed("before_toggle_ignore");
      const nextIgnored = !Boolean(state.activeClip.ignored);
      const res = await api.setClipIgnored(state.activeClip.id, nextIgnored);
      state.activeClip = res.clip;
      state.activePreview = res.preview;
      state.activeRevisions = res.revisions || [];
      state.activeAgentDiff = res.agent_diff || null;
      renderClipEditorHeader();
      renderInspector();
      await refreshListsOnly();
      toast(nextIgnored ? "已标记忽略（不进导出，原审校状态保留）" : "已取消忽略并恢复原审校状态", "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-undo")?.addEventListener("click", performUndo);
  $("btn-redo")?.addEventListener("click", performRedo);

  window.addEventListener("beforeunload", (e) => {
    if (state.dirty) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  $("btn-save-clip")?.addEventListener("click", () => saveActiveClip(false, "manual_save", true));

  $("btn-preannotate").addEventListener("click", async () => {
    if (!state.activeClip) return;
    const btn = $("btn-preannotate");
    btn.disabled = true;
    try {
      await ensureFlushed("before_preannotate");
      const res = await api.startPreannotateJob({
        clip_ids: [state.activeClip.id],
        run_asr: true,
        overwrite: false,
      });
      handleJobStarted(res.job);
    } catch (err) {
      toast(`启动预标任务失败：${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-preannotate-vad")?.addEventListener("click", async () => {
    if (!state.activeClip) return;
    const btn = $("btn-preannotate-vad");
    btn.disabled = true;
    try {
      await ensureFlushed("before_vad");
      const res = await api.preannotateClip(state.activeClip.id, { run_asr: false, overwrite: false });
      await openClip(state.activeClip.id, false);
      await refreshListsOnly();
      toast(
        `VAD 切段完成：用户 ${res.detected_user_spans} 段、助手 ${res.detected_assistant_spans} 段、候选打断 ${res.detected_barge_ins} 处`,
        "ok"
      );
    } catch (err) {
      toast(`VAD 失败：${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-d1-score-clip")?.addEventListener("click", () => runD1ScoreForActiveClip());
  $("clip-d1-badge")?.addEventListener("click", () => switchInspectorTab("qc"));

  // Transport controls
  $("btn-play").addEventListener("click", () => {
    if (!state.activeClip) return;
    if (audioEl.paused) audioEl.play().catch(() => {});
    else audioEl.pause();
  });
  $("btn-step-back").addEventListener("click", () => stepPlayhead(-160));
  $("btn-step-fwd").addEventListener("click", () => stepPlayhead(160));
  $("btn-loop-sel").addEventListener("click", () => {
    state.loopSelection = !state.loopSelection;
    $("btn-loop-sel").setAttribute("aria-pressed", String(state.loopSelection));
    $("btn-loop-sel").classList.toggle("btn-primary", state.loopSelection);
  });
  for (const btn of document.querySelectorAll("[data-audition]")) {
    btn.addEventListener("click", () => {
      state.auditionTrack = btn.dataset.audition;
      for (const b of document.querySelectorAll("[data-audition]")) {
        b.classList.toggle("active", b === btn);
      }
      loadAudioSource(true);
    });
  }
  $("btn-swap-channels").addEventListener("click", async () => {
    if (!state.activeClip) return;
    await api.quickFixClip(state.activeClip.id, { action: "swap_channels" });
    await openClip(state.activeClip.id, true);
    toast("已互换左右声道并刷新波形", "ok");
  });
  $("chk-mute-outside").addEventListener("change", async (e) => {
    if (!state.activeClip) return;
    state.activeClip.mute_assistant_outside_spans = e.target.checked;
    setDirty(true);
    await saveActiveClip(true);
    loadAudioSource(true);
  });
  $("playback-rate").addEventListener("change", (e) => {
    audioEl.playbackRate = Number(e.target.value || 1);
  });
  $("btn-zoom-in").addEventListener("click", () => waveform.setZoom(waveform.zoom * 1.4));
  $("btn-zoom-out").addEventListener("click", () => waveform.setZoom(waveform.zoom / 1.4));
  $("btn-zoom-fit").addEventListener("click", () => waveform.setZoom(1.0));

  // Gain sliders
  $("user-gain-slider").addEventListener("input", (e) => {
    $("user-gain-val").textContent = `${e.target.value} dB`;
  });
  $("user-gain-slider").addEventListener("change", async (e) => {
    if (!state.activeClip) return;
    state.activeClip.user_gain_db = Number(e.target.value);
    setDirty(true);
    await saveActiveClip(true);
    loadAudioSource(true);
  });
  $("asst-gain-slider").addEventListener("input", (e) => {
    $("asst-gain-val").textContent = `${e.target.value} dB`;
  });
  $("asst-gain-slider").addEventListener("change", async (e) => {
    if (!state.activeClip) return;
    state.activeClip.assistant_gain_db = Number(e.target.value);
    setDirty(true);
    await saveActiveClip(true);
    loadAudioSource(true);
  });

  // Quick-add spans & events at playhead
  for (const btn of document.querySelectorAll("[data-add-span]")) {
    btn.addEventListener("click", () => {
      if (!state.activeClip) return;
      const [track, kind] = btn.dataset.addSpan.split(":");
      const dur = state.activeClip.effective_duration_ms;
      const startMs = Math.min(Math.max(0, Math.round((audioEl.currentTime || 0) * 1000)), Math.max(0, dur - 320));
      const len = kind === "backchannel" ? 480 : 1600;
      const endMs = Math.min(dur, startMs + len);
      waveform.cb.onCreateSpan(track, kind, startMs, endMs);
    });
  }
  const addEventAtPlayhead = (kind) => {
    if (!state.activeClip || !kind) return;
    pushUndoSnapshot();
    const phMs = Math.round((audioEl.currentTime || 0) * 1000);
    const ev = { id: uid("ev"), kind, time_ms: phMs, payload: {} };
    if (kind === "barge_in") {
      ev.end_ms = Math.min(state.activeClip.effective_duration_ms, phMs + 320);
      ev.payload = { note: "" };
    } else if (kind === "background_action") {
      ev.payload = { action_kind: "tool_call", task_id: "task_1", tool_name: "weather_query", arguments: {} };
    } else if (kind === "external_payload") {
      ev.payload = { task_id: "task_1", source: "tool", status: "final", sequence: 1, content: "查询结果已到达" };
    } else {
      ev.payload = { text: "" };
    }
    state.activeClip.events.push(ev);
    state.selection = { type: "event", id: ev.id };
    setDirty(true);
    waveform.setData({
      clip: state.activeClip,
      recording: state.activeRecording,
      qc: state.activePreview?.qc,
      selection: state.selection,
    });
    switchInspectorTab("edit");
    renderInspectorEdit();
    saveActiveClipDebounced();
  };
  for (const btn of document.querySelectorAll("[data-add-event]")) {
    btn.addEventListener("click", () => addEventAtPlayhead(btn.dataset.addEvent));
  }
  $("sel-more-event")?.addEventListener("change", (e) => {
    const kind = e.target.value;
    e.target.value = "";
    if (kind) addEventAtPlayhead(kind);
  });
  $("btn-add-mind-span")?.addEventListener("click", () => {
    if (!state.activeClip) return;
    pushUndoSnapshot();
    const dur = state.activeClip.effective_duration_ms;
    const startMs = Math.min(Math.max(0, Math.round((audioEl.currentTime || 0) * 1000)), Math.max(0, dur - 160));
    const endMs = Math.min(dur, startMs + 640);
    const ms = { id: uid("ms"), kind: "thinking", start_ms: startMs, end_ms: endMs, content: "", task_id: "", target: "" };
    state.activeClip.mind_spans = state.activeClip.mind_spans || [];
    state.activeClip.mind_spans.push(ms);
    state.selection = { type: "mind", id: ms.id };
    setDirty(true);
    waveform.setData({
      clip: state.activeClip,
      recording: state.activeRecording,
      qc: state.activePreview?.qc,
      selection: state.selection,
    });
    switchInspectorTab("edit");
    renderInspectorEdit();
    saveActiveClipDebounced();
  });

  // Clickable 160 ms chunk grid preview & rollout comparison strip
  const onStripClick = (e) => {
    const cell = e.target.closest("[data-chunk-idx]");
    if (!cell) return;
    const idx = Number(cell.dataset.chunkIdx);
    state.selectedChunkIdx = idx;
    for (const c of document.querySelectorAll(".chunk-cell.selected")) c.classList.remove("selected");
    for (const c of document.querySelectorAll(`.chunk-cell[data-chunk-idx="${idx}"]`)) c.classList.add("selected");
    updateChunkInspector(idx);
    waveform.cb.onSeek(idx * 160);
  };
  $("chunk-strip").addEventListener("click", onStripClick);
  $("rollout-strip")?.addEventListener("click", onStripClick);
  $("btn-clear-rollout")?.addEventListener("click", async () => {
    if (!state.activeClip) return;
    try {
      await api.importRollout(state.activeClip.id, { clear: true });
      await openClip(state.activeClip.id, false);
      toast("已清除模型 Rollout 对比层", "ok");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  // Import Dialog
  const openImport = () => $("dlg-import").showModal();
  $("btn-open-import").addEventListener("click", openImport);
  $("btn-empty-import").addEventListener("click", openImport);
  for (const btn of document.querySelectorAll("[data-import-mode]")) {
    btn.addEventListener("click", () => {
      state.importMode = btn.dataset.importMode;
      for (const b of document.querySelectorAll("[data-import-mode]")) b.classList.toggle("active", b === btn);
      const isDir = state.importMode === "dir";
      $("import-upload-fields").hidden = state.importMode !== "upload";
      $("import-path-fields").hidden = state.importMode !== "path";
      $("import-dir-fields").hidden = !isDir;
      if ($("imp-name-field")) $("imp-name-field").hidden = isDir;
      if ($("imp-cluster-label")) {
        $("imp-cluster-label").textContent = isDir
          ? "会话分组前缀 cluster_prefix（每组自动追加文件名）"
          : "会话分组 cluster_id（同场对话共用，防泄漏）";
      }
      if ($("imp-user-spk-label")) {
        $("imp-user-spk-label").textContent = isDir
          ? "用户说话人 ID 前缀（勾选独立说话人时自动编号）"
          : "用户说话人 ID（防跨集泄漏）";
      }
    });
  }
  $("btn-scan-dir")?.addEventListener("click", async () => {
    const dir = $("imp-dir-path").value.trim();
    if (!dir) {
      toast("请先输入目录路径", "error");
      return;
    }
    const box = $("imp-dir-preview");
    box.hidden = false;
    box.textContent = "正在扫描目录并自动配对双轨文件…";
    try {
      const scan = await api.scanDirectory(dir);
      box.innerHTML = `
        <div><strong>发现 ${scan.total_audio_files} 个音频文件 → 计划导入 ${scan.planned_imports} 组</strong>（双轨配对 ${scan.paired_count} 组 · 单文件 ${scan.single_count} 组）</div>
        <div class="mono muted" style="font-size:11.5px;max-height:120px;overflow-y:auto;margin-top:6px;">
          ${scan.items.map((it) => `${it.mode === "paired_dual" ? "[双轨]" : "[单文件]"} ${esc(it.name)} ← ${esc(it.primary_name)}${it.assistant_name ? ` + ${esc(it.assistant_name)}` : ""}`).join("<br/>")}
        </div>`;
    } catch (err) {
      box.textContent = `扫描失败：${err.message}`;
    }
  });
  $("form-import").addEventListener("submit", async (e) => {
    e.preventDefault();
    const submitBtn = $("btn-submit-import");
    submitBtn.disabled = true;
    try {
      if (state.importMode === "dir") {
        const dir = $("imp-dir-path").value.trim();
        if (!dir) throw new Error("请输入本地音频目录路径");
        const jobRes = await api.startImportDirJob({
          directory: dir,
          cluster_prefix: $("imp-cluster").value.trim(),
          user_speaker_prefix: $("imp-user-spk").value.trim() || "spk_u",
          assistant_speaker_id: $("imp-asst-spk").value.trim() || "spk_asst_01",
          swap_channels: $("imp-swap").checked,
          auto_create_clip: $("imp-autoclip").checked,
          distinct_speakers: $("imp-dir-distinct-spk").checked,
        });
        $("dlg-import").close("ok");
        handleJobStarted(jobRes.job);
        return;
      }
      let res;
      if (state.importMode === "upload") {
        const pf = $("imp-primary-file").files?.[0];
        if (!pf) throw new Error("请选择主音频文件");
        const fd = new FormData();
        fd.append("primary_file", pf);
        const af = $("imp-assistant-file").files?.[0];
        if (af) fd.append("assistant_file", af);
        fd.append("name", $("imp-name").value.trim());
        fd.append("cluster_id", $("imp-cluster").value.trim());
        fd.append("user_speaker_id", $("imp-user-spk").value.trim() || "spk_user_01");
        fd.append("assistant_speaker_id", $("imp-asst-spk").value.trim() || "spk_asst_01");
        fd.append("swap_channels", String($("imp-swap").checked));
        fd.append("auto_create_clip", String($("imp-autoclip").checked));
        res = await api.importRecordingForm(fd);
      } else {
        const p = $("imp-primary-path").value.trim();
        if (!p) throw new Error("请输入主音频本机路径");
        res = await api.importRecordingJson({
          primary_path: p,
          assistant_path: $("imp-assistant-path").value.trim() || null,
          name: $("imp-name").value.trim() || null,
          cluster_id: $("imp-cluster").value.trim() || null,
          user_speaker_id: $("imp-user-spk").value.trim() || "spk_user_01",
          assistant_speaker_id: $("imp-asst-spk").value.trim() || "spk_asst_01",
          swap_channels: $("imp-swap").checked,
          auto_create_clip: $("imp-autoclip").checked,
        });
      }
      $("dlg-import").close("ok");
      $("form-import").reset();
      toast(`已导入录音「${res.recording.name}」(${res.recording.channel_layout})`, "ok");
      await refreshAll(res.clip?.id || null);
      if (!res.clip) openSliceDialog(res.recording.id);
    } catch (err) {
      toast(`导入失败：${err.message}`, "error");
    } finally {
      submitBtn.disabled = false;
    }
  });

  // Slice Dialog
  $("dlg-slice")?.addEventListener("close", () => {
    const sa = $("slice-audio");
    if (sa && !sa.paused) sa.pause();
  });
  $("btn-open-slice").addEventListener("click", () => openSliceDialog(state.activeRecording?.id || null));
  $("slice-rec-select").addEventListener("change", (e) => loadSlicerRecording(e.target.value));
  const syncSliceInputs = () => {
    const s = Math.max(0, Number($("slice-start-ms").value) || 0);
    const en = Math.max(s + 160, Number($("slice-end-ms").value) || s + 160);
    $("slice-dur-readout").textContent = `${((en - s) / 1000).toFixed(2)} s`;
    if (slicerCanvas) slicerCanvas.setState({ startMs: s, endMs: en });
  };
  $("slice-start-ms").addEventListener("input", syncSliceInputs);
  $("slice-end-ms").addEventListener("input", syncSliceInputs);
  $("btn-confirm-slice").addEventListener("click", async () => {
    const recId = $("slice-rec-select").value;
    if (!recId) return;
    try {
      const res = await api.createClipFromRecording(recId, {
        source_start_ms: Number($("slice-start-ms").value) || 0,
        source_end_ms: Number($("slice-end-ms").value) || 15000,
        title: $("slice-title").value.trim() || undefined,
      });
      $("dlg-slice").close("ok");
      toast(`已创建片段「${res.clip.title}」`, "ok");
      await refreshAll(res.clip.id);
    } catch (err) {
      toast(err.message, "error");
    }
  });

  // Export Dialog
  $("btn-open-export").addEventListener("click", openExportDialog);
  $("exp-include-drafts").addEventListener("change", refreshExportPreview);
  $("form-export").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("btn-submit-export");
    btn.disabled = true;
    const mode = $("exp-codec-mode").value;
    try {
      if (mode === "real") {
        const jobRes = await api.startExportJob({
          name: $("exp-name").value.trim() || undefined,
          codec_mode: "real",
          include_drafts: $("exp-include-drafts").checked,
          seed: Number($("exp-seed").value || 20261218),
        });
        $("dlg-export").close("ok");
        handleJobStarted(jobRes.job);
        return;
      }
      toast(`正在编译导出 lfm3-duplex-v1 (${mode})…`);
      const res = await api.exportDataset({
        name: $("exp-name").value.trim() || undefined,
        codec_mode: mode,
        include_drafts: $("exp-include-drafts").checked,
        seed: Number($("exp-seed").value || 20261218),
      });
      const box = $("export-result-box");
      box.hidden = false;
      const m = res.manifest;
      const trainCmd = `artifacts/looplfm3/.venv/bin/python experiments/lfm3_duplex/train_zh_duplex.py \\\n  --arm t1_lora --layout v6_onset_only --dataset "${m.out_dir}" \\\n  --output artifacts/lfm3_duplex/custom_t1_lora --speech-text-decision-weight 4.5`;
      box.innerHTML = `
        <div><strong>导出成功</strong> · 零泄漏检查：<span class="badge ok">PASS (0 violations)</span> · train ${m.splits.train.episodes} / val ${m.splits.val.episodes} / test ${m.splits.test.episodes}</div>
        <div style="margin-top:6px;">
          <a href="${esc(res.audition_url)}" target="_blank" rel="noopener">在新标签页打开导出试听校验页 ↗</a>
        </div>
        <code class="cmd-block mono">${esc(trainCmd)}</code>`;
      toast("数据集导出完成", "ok");
    } catch (err) {
      toast(`导出失败：${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  });

  // Shortcuts Dialog
  $("btn-open-shortcuts").addEventListener("click", () => $("dlg-shortcuts").showModal());

  // Global IME-safe, mode-scoped, modifier-safe keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    const hasMod = e.metaKey || e.ctrlKey || e.altKey;
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      if (state.viewMode === "dashboard") {
        document.getElementById("btn-save-guidelines")?.click();
      } else if (state.viewMode === "studio" && state.activeClip) {
        saveActiveClip(false);
      }
      return;
    }
    if (
      (e.metaKey || e.ctrlKey) &&
      e.key.toLowerCase() === "z" &&
      state.viewMode === "studio" &&
      !isImeOrTextInput(e.target) &&
      !document.querySelector("dialog[open]")
    ) {
      e.preventDefault();
      if (e.shiftKey) performRedo();
      else performUndo();
      return;
    }
    if (isImeOrTextInput(e.target) || document.querySelector("dialog[open]") || hasMod) return;

    // Delegate Focus Review Queue single-key shortcuts (`A`/`R`/`I`/`U`/`E`/`N`/`Space`/`1-3`)
    if (state.viewMode === "review" && reviewController) {
      if (reviewController.handleKey(e)) return;
    }

    if (e.key === "?") {
      $("dlg-shortcuts").showModal();
      return;
    }

    // Studio-only single-key transport & edit shortcuts
    if (state.viewMode !== "studio") return;

    if (e.code === "Space") {
      e.preventDefault();
      $("btn-play").click();
    } else if (e.key.toLowerCase() === "s" && state.selection?.type === "span") {
      e.preventDefault();
      $("btn-split-ph")?.click();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      stepPlayhead(e.shiftKey ? -1000 : -160);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      stepPlayhead(e.shiftKey ? 1000 : 160);
    } else if (e.key.toLowerCase() === "l") {
      $("btn-loop-sel").click();
    } else if (e.key === "+" || e.key === "=") {
      waveform.setZoom(waveform.zoom * 1.4);
    } else if (e.key === "-") {
      waveform.setZoom(waveform.zoom / 1.4);
    } else if (e.key === "0") {
      waveform.setZoom(1.0);
    } else if (e.key === "1" || e.key === "2" || e.key === "3") {
      const map = { 1: "mix", 2: "user", 3: "assistant" };
      document.querySelector(`[data-audition="${map[e.key]}"]`)?.click();
    } else if ((e.key === "Delete" || e.key === "Backspace") && state.selection && state.activeClip) {
      e.preventDefault();
      pushUndoSnapshot();
      if (state.selection.type === "span") {
        state.activeClip.track_spans = state.activeClip.track_spans.filter((s) => s.id !== state.selection.id);
      } else if (state.selection.type === "mind") {
        state.activeClip.mind_spans = (state.activeClip.mind_spans || []).filter((m) => m.id !== state.selection.id);
      } else {
        state.activeClip.events = state.activeClip.events.filter((ev) => ev.id !== state.selection.id);
      }
      state.selection = null;
      setDirty(true);
      waveform.setData({
        clip: state.activeClip,
        recording: state.activeRecording,
        qc: state.activePreview?.qc,
        selection: null,
      });
      renderInspectorEdit();
      saveActiveClipDebounced();
    }
  });
}

function stepPlayhead(deltaMs) {
  if (!state.activeClip) return;
  const cur = Math.round((audioEl.currentTime || 0) * 1000);
  const next = Math.max(0, Math.min(state.activeClip.effective_duration_ms, cur + deltaMs));
  waveform.cb.onSeek(next);
}

async function openSliceDialog(preselectRecId = null) {
  if (!state.recordings.length) {
    toast("请先导入一条原始录音", "error");
    return;
  }
  const sel = $("slice-rec-select");
  sel.innerHTML = state.recordings
    .map((r) => `<option value="${esc(r.id)}">${esc(r.name)} (${(r.duration_ms / 1000).toFixed(1)}s · ${esc(r.channel_layout)})</option>`)
    .join("");
  if (preselectRecId && state.recordings.some((r) => r.id === preselectRecId)) {
    sel.value = preselectRecId;
  }
  $("slice-title").value = "";
  $("dlg-slice").showModal();

  if (!slicerCanvas) {
    slicerCanvas = new RecordingSlicerCanvas($("slice-canvas"), (s, en) => {
      $("slice-start-ms").value = String(s);
      $("slice-end-ms").value = String(en);
      $("slice-dur-readout").textContent = `${((en - s) / 1000).toFixed(2)} s`;
    });
  }
  await loadSlicerRecording(sel.value);
}

async function loadSlicerRecording(recId) {
  const [detail, peaks] = await Promise.all([api.getRecording(recId), api.getRecordingPeaks(recId, 900)]);
  slicerState = { recording: detail.recording, peaks, existingClips: detail.clips || [] };
  const dur = detail.recording.duration_ms;
  const endDefault = Math.min(dur, 20000);
  $("slice-start-ms").value = "0";
  $("slice-end-ms").value = String(endDefault);
  $("slice-dur-readout").textContent = `${(endDefault / 1000).toFixed(2)} s`;
  $("slice-audio").src = `/api/recordings/${encodeURIComponent(recId)}/audio?track=mix`;
  $("slice-existing-list").innerHTML = (detail.clips || []).length
    ? `<span class="muted" style="font-size:12px;">已切片段：</span>` +
      detail.clips
        .map(
          (c) =>
            `<span class="meta-chip mono">${esc(c.title)} [${(c.source_start_ms / 1000).toFixed(1)}–${(c.source_end_ms / 1000).toFixed(1)}s]</span>`
        )
        .join("")
    : `<span class="muted" style="font-size:12px;">该录音尚未切出片段，拖动上方波形框选起止区间。</span>`;
  slicerCanvas.setState({ peaks, existingClips: detail.clips, startMs: 0, endMs: endDefault });
}

async function openExportDialog() {
  $("export-result-box").hidden = true;
  if (!state.capabilities.lfm3_codec) {
    $("exp-codec-mode").value = "smoke";
  }
  $("dlg-export").showModal();
  await refreshExportPreview();
}

async function refreshExportPreview() {
  const box = $("export-preview-box");
  box.textContent = "正在计算零泄漏切分与 QC 检查…";
  try {
    const inc = $("exp-include-drafts").checked;
    const p = await api.previewSplits(inc);
    const conflictHtml = p.split_conflict
      ? `<div class="qc-item blocker"><div class="qc-msg">切分冲突：${esc(p.split_conflict)}</div></div>`
      : "";
    const blockedHtml = p.qc_blocked.length
      ? `<div class="qc-item blocker"><div class="qc-msg">${p.qc_blocked.length} 条片段存在 QC 阻断：${p.qc_blocked.map((b) => esc(b.title)).join("、")}</div></div>`
      : "";
    box.innerHTML = `
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <span class="badge brand">待导出片段：${p.eligible_count}</span>
        <span class="badge">train: ${p.split_counts.train}</span>
        <span class="badge">val: ${p.split_counts.val}</span>
        <span class="badge">test: ${p.split_counts.test}</span>
      </div>
      ${conflictHtml}
      ${blockedHtml}
      <div class="muted" style="font-size:12px;">
        按 (cluster_id, user_speaker_id, topic, 文本) 连通分量分组切分，导出后自动写入 leakage_audit.json (violation_count == 0)。
      </div>`;
    $("btn-submit-export").disabled = p.eligible_count === 0 || p.qc_blocked.length > 0 || Boolean(p.split_conflict);
  } catch (err) {
    box.textContent = `预览失败：${err.message}`;
  }
}

// Boot with smart landing (#F5): remember last mode; default to dashboard when corpus has clips
wireUI();
refreshAll()
  .then(async () => {
    let initialMode = null;
    try {
      const saved = localStorage.getItem("duplex_studio_view_mode");
      if (saved === "dashboard" || saved === "review" || saved === "studio" || saved === "stream") initialMode = saved;
    } catch {}
    if (!initialMode) {
      initialMode = state.clips.length > 0 ? "dashboard" : "studio";
    }
    if (initialMode !== "studio") {
      await switchAppMode(initialMode);
    }
    updateCliMirror();
    refreshJobs(true);
  })
  .catch((err) => toast(`初始化失败：${err.message}`, "error"));
requestAnimationFrame(tickPlayback);
