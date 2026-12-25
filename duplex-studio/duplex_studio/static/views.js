/** Ellf-inspired Dashboard (blind-spot telemetry + GUIDELINES.md), Focus Review Queue, and Jobs UI. */

import { api } from "./api.js";

const FAMILY_META = [
  ["idle_wait", "静默等麦", "idle_wait"],
  ["open_qa", "日常问答", "open_qa"],
  ["barge_in", "打断让话", "barge_in"],
  ["backchannel", "短附和", "backchannel"],
  ["side_talk", "旁白拒答", "side_talk"],
  ["async_delegation", "异步工具", "async_delegation"],
  ["compaction_resume", "折叠记忆", "compaction_resume"],
];

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const D1_TIER_META = {
  high: { label: "高质推荐", badge: "ok" },
  medium: { label: "待人工核对", badge: "warn" },
  low: { label: "低分预警", badge: "danger" },
};

function d1DimTier(score100) {
  if (score100 >= 75) return "high";
  if (score100 >= 55) return "medium";
  return "low";
}

/** Shared accessible d1-Omni-2B score card used by Focus Review Queue and Studio QC Inspector. */
export function renderD1ScoreCard(
  d1Score,
  { stale = false, compact = false, declaredFamily = "", d1Ready = true, showClear = false } = {}
) {
  if (!d1Score) {
    return `
      <div class="d1-card">
        <div class="d1-score-head">
          <span class="muted" style="font-size:12px;">${
            d1Ready
              ? "尚未运行 d1-Omni-2B 自动打分（单次前向 0 token，仅作分诊参考）。"
              : "本机未检测到 LiquidAI/d1-Omni-2B 权重（默认 ~/models/LiquidAI/d1-Omni-2B）。"
          }</span>
          <button type="button" class="btn btn-xs btn-primary" data-d1-action="score" ${d1Ready ? "" : "disabled"}>运行 d1 打分</button>
        </div>
      </div>`;
  }

  const tier = d1Score.tier || "medium";
  const tMeta = D1_TIER_META[tier] || D1_TIER_META.medium;
  const comp = Number(d1Score.composite_score ?? 0);
  const readyPct = Math.round(Number(d1Score.training_ready_prob ?? 0) * 100);
  const fixPct = Math.round(Number(d1Score.needs_fix_prob ?? 0) * 100);
  const pf = d1Score.predicted_family || {};
  const pfChoice = pf.choice || declaredFamily || "";
  const pfPct = Math.round(Number(pf.confidence ?? 0) * 100);
  const mismatch = Boolean(d1Score.family_mismatch);
  const dims = d1Score.dimensions || {};
  const dimOrder = ["overall_quality", "acoustic_clarity", "transcript_alignment", "duplex_naturalness"];

  const dimsHtml = dimOrder
    .filter((k) => dims[k])
    .map((k) => {
      const d = dims[k];
      const val = Number(d.score_100 ?? 0);
      const dt = d1DimTier(val);
      return `
        <div class="d1-dim-row">
          <div class="d1-dim-meta">
            <span>${esc(d.label || k)}</span>
            <strong class="mono">${val.toFixed(0)}</strong>
          </div>
          <progress class="d1-meter tier-${dt}" max="100" value="${val.toFixed(1)}" aria-label="${esc(d.label || k)} ${val.toFixed(0)} 分"></progress>
        </div>`;
    })
    .join("");

  const flagsHtml = (d1Score.flags || []).length
    ? `<div style="display:grid;gap:4px;">${d1Score.flags
        .map((f) => `<div class="muted" style="font-size:11.5px;">• ${esc(f.message)}</div>`)
        .join("")}</div>`
    : "";

  const famProbs = Object.entries(pf.probabilities || {})
    .sort((a, b) => Number(b[1]) - Number(a[1]))
    .slice(0, 4)
    .map(([k, v]) => `${k} ${(Number(v) * 100).toFixed(0)}%`)
    .join(" · ");

  const dimRawLines = dimOrder
    .filter((k) => dims[k])
    .map((k) => {
      const d = dims[k];
      const pTxt = Object.entries(d.probabilities || {})
        .map(([lv, p]) => `${lv}:${(Number(p) * 100).toFixed(0)}%`)
        .join(" ");
      return `<div>${esc(d.label || k)}：均值 ${Number(d.raw_score ?? 0).toFixed(2)}/${d.max_level}（${pTxt}）</div>`;
    })
    .join("");

  return `
    <div class="d1-card tier-${esc(tier)}">
      <div class="d1-score-head">
        <div style="display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;">
          <span class="d1-score-num mono tier-${esc(tier)}">${comp.toFixed(1)}</span>
          <span class="badge ${tMeta.badge}">${tMeta.label}</span>
          ${stale ? `<span class="badge warn" title="上次打分后该片段已被修改">标注已改 · 待重评</span>` : ""}
          ${mismatch ? `<span class="badge danger">建议家族: ${esc(pfChoice)} (${pfPct}%)</span>` : `<span class="badge">家族一致: ${esc(pfChoice)} (${pfPct}%)</span>`}
        </div>
        <div class="row-actions" style="margin:0;">
          ${
            mismatch && pfChoice
              ? `<button type="button" class="btn btn-xs btn-primary" data-d1-action="apply-family" data-d1-family="${esc(pfChoice)}">采纳 ${esc(pfChoice)}</button>`
              : ""
          }
          <button type="button" class="btn btn-xs" data-d1-action="score" ${d1Ready ? "" : "disabled"}>重新打分</button>
          ${showClear ? `<button type="button" class="btn btn-xs btn-ghost" data-d1-action="clear">清除</button>` : ""}
        </div>
      </div>

      <progress class="d1-meter tier-${esc(tier)}" max="100" value="${comp.toFixed(1)}" aria-label="d1-Omni 综合质量分 ${comp.toFixed(1)} / 100"></progress>

      <div class="d1-dim-grid">${dimsHtml}</div>

      <div class="d1-prob-row mono">
        <span class="badge ${readyPct >= 60 ? "ok" : readyPct < 35 ? "danger" : "warn"}">可直接训练 ${readyPct}%</span>
        <span class="badge ${fixPct >= 65 ? "danger" : fixPct >= 45 ? "warn" : ""}">待人工修正 ${fixPct}%</span>
        <span class="muted">${esc(d1Score.model || "d1-Omni-2B")} · ${esc(d1Score.device || "local")} · ${Number(d1Score.latency_ms ?? 0).toFixed(0)}ms · 0 tok</span>
      </div>

      ${flagsHtml}

      ${
        compact
          ? `<details class="d1-details">
               <summary>查看校准概率分布与细项</summary>
               <div class="d1-details-body mono">
                 ${dimRawLines}
                 ${famProbs ? `<div>家族概率 Top-4：${esc(famProbs)}</div>` : ""}
                 <div>音频模式：${esc(d1Score.audio_mode || "mix_16k")}${d1Score.audio_truncated ? "（已截窗 30s）" : ""} · 输入 ${d1Score.input_tokens || 0} tokens</div>
               </div>
             </details>`
          : `<details class="d1-details">
               <summary>查看校准概率分布与细项</summary>
               <div class="d1-details-body mono">
                 ${dimRawLines}
                 ${famProbs ? `<div>家族概率 Top-4：${esc(famProbs)}</div>` : ""}
                 <div>音频模式：${esc(d1Score.audio_mode || "mix_16k")}${d1Score.audio_truncated ? "（已截窗 30s）" : ""} · 输入 ${d1Score.input_tokens || 0} tokens · ${esc(d1Score.scored_at || "")}</div>
               </div>
             </details>`
      }
    </div>`;
}

/** Render the Corpus Health, 7-Family Blind-Spot Matrix, Agent Telemetry & Living GUIDELINES.md. */
export async function renderDashboardView(container, ctx) {
  container.innerHTML = `<div class="dash-wrap"><div class="muted">正在加载语料健康诊断与标注指南…</div></div>`;
  try {
    const [dash, guide] = await Promise.all([api.getDashboard(), api.getGuidelines()]);
    const t = dash.totals;
    const sc = t.status_counts;
    const at = dash.agent_telemetry;
    const d1t = dash.d1_telemetry || {};
    const d1Tiers = d1t.tier_counts || { high: 0, medium: 0, low: 0 };
    const d1Ready = Boolean(ctx.capabilities?.d1_omni);
    const dm = dash.duplex_metrics || {};
    const sceneEntries = Object.entries(dm.acoustic_scenes || {});
    const sceneSummary = sceneEntries.length
      ? sceneEntries.map(([k, v]) => `${k} ${v}`).join(" · ")
      : "暂无录音";
    const spMap = dm.specialist_counts || {};
    const maxFam = Math.max(
      dash.recommended_min_per_family || 5,
      ...FAMILY_META.map(([k]) => {
        const st = dash.family_stats[k] || {};
        return (st.reviewed || 0) + (st.draft || 0);
      })
    );

    const checklistHtml = dash.gate1_checklist
      .map(
        (c) => `
        <div class="check-pill ${c.ok ? "ok" : "pending"}">
          <span class="check-mark" aria-hidden="true">${c.ok ? "✓" : "○"}</span>
          <span>${esc(c.label)}</span>
          <strong class="mono">${esc(c.value)}</strong>
        </div>`
      )
      .join("");

    const blindHtml = dash.blind_spots.length
      ? dash.blind_spots
          .map(
            (b) => `
          <div class="qc-item ${b.severity === "P1" ? "blocker" : "warning"}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:4px;">
              <strong>${esc(b.severity)} · ${esc(b.title)}</strong>
              ${
                b.code === "empty_corpus"
                  ? `<button type="button" class="btn btn-xs btn-primary" data-dash-act="import">去导入音频</button>`
                  : b.code === "draft_qc_blockers" || b.code === "reviewed_clips_have_blockers"
                    ? `<button type="button" class="btn btn-xs btn-primary" data-dash-act="queue-blocked">进入审校流修复</button>`
                    : b.code === "d1_low_score_clips"
                      ? `<button type="button" class="btn btn-xs btn-primary" data-dash-act="queue-d1-low">进入低分队列</button>`
                      : b.code === "d1_family_mismatch"
                        ? `<button type="button" class="btn btn-xs btn-primary" data-dash-act="queue-d1-mismatch">核对家族分歧</button>`
                        : ""
              }
            </div>
            <div class="muted" style="font-size:12.5px;">${esc(b.detail)}</div>
          </div>`
          )
          .join("")
      : `<div class="qc-item"><span class="badge ok">未发现语料结构性盲区，可直接导出验证。</span></div>`;

    const familyBarsHtml = FAMILY_META.map(([key, zh]) => {
      const st = dash.family_stats[key] || { reviewed: 0, draft: 0, rejected: 0, ignored: 0, blocked: 0 };
      const revW = Math.round(((st.reviewed || 0) / maxFam) * 100);
      const draftW = Math.round(((st.draft || 0) / maxFam) * 100);
      return `
        <button type="button" class="fam-row" data-dash-fam="${esc(key)}" title="点击进入「${esc(zh)}」家族极速审校流">
          <div class="fam-label">
            <span>${esc(zh)}</span>
            <span class="mono muted" style="font-size:11px;">${esc(key)}</span>
          </div>
          <div class="fam-bar-track" title="已审校 ${st.reviewed} / 草稿 ${st.draft} / 阻断 ${st.blocked}">
            <div class="fam-bar-rev" style="width:${revW}%"></div>
            <div class="fam-bar-draft" style="width:${draftW}%"></div>
          </div>
          <div class="fam-nums mono">
            <span class="badge ${st.reviewed > 0 ? "ok" : ""}">${st.reviewed} 审</span>
            <span class="badge">${st.draft} 草</span>
            ${st.blocked > 0 ? `<span class="badge danger">${st.blocked} 阻</span>` : ""}
          </div>
        </button>`;
    }).join("");

    const churnHtml = (at.high_churn_clips || []).length
      ? at.high_churn_clips
          .map(
            (h) => `
          <button type="button" class="overview-row" data-dash-clip="${esc(h.clip_id)}">
            <span>${esc(h.title)} <span class="badge">${esc(h.family)}</span></span>
            <span class="mono danger-text">${h.text_char_edit_rate != null ? `修正率 ${(h.text_char_edit_rate * 100).toFixed(0)}% · ` : ""}边界 ±${h.boundary_shift_ms_mean}ms</span>
          </button>`
          )
          .join("")
      : `<div class="muted" style="font-size:12px;">暂无高修正率（≥30%）样本。</div>`;

    const d1LowHtml = (d1t.low_score_clips || []).length
      ? d1t.low_score_clips
          .map(
            (h) => `
          <button type="button" class="overview-row" data-dash-clip="${esc(h.clip_id)}">
            <span>${esc(h.title)} <span class="badge">${esc(h.family)}</span>${h.stale ? ` <span class="badge warn">已改</span>` : ""}</span>
            <span class="mono danger-text">${Number(h.composite_score).toFixed(1)} 分 · 待修 ${Math.round(Number(h.needs_fix_prob || 0) * 100)}%</span>
          </button>`
          )
          .join("")
      : `<div class="muted" style="font-size:12px;">暂无低分预警片段。</div>`;

    const d1MismatchHtml = (d1t.family_mismatch_clips || []).length
      ? d1t.family_mismatch_clips
          .map(
            (h) => `
          <button type="button" class="overview-row" data-dash-clip="${esc(h.clip_id)}">
            <span>${esc(h.title)}</span>
            <span class="mono" style="color:var(--amber);">${esc(h.declared_family)} → ${esc(h.predicted_family)} (${Math.round(Number(h.confidence || 0) * 100)}%)</span>
          </button>`
          )
          .join("")
      : `<div class="muted" style="font-size:12px;">暂无交互家族分歧。</div>`;

    container.innerHTML = `
      <div class="dash-wrap">
        <div class="dash-head">
          <div>
            <h1>语料总览与盲区诊断</h1>
            <p class="muted" style="margin:2px 0 0;">依据 Ellf 数据驱动开发原则：实时监控 7 大交互覆盖、说话人防泄漏切分、AI 预标修正率与本机 d1-Omni-2B 多模态自动打分。</p>
          </div>
          <div class="row-actions">
            <button type="button" class="btn btn-primary" data-dash-act="start-review">进入极速审校流</button>
            <button type="button" class="btn" data-dash-act="open-stream">从 NAS 流式载入</button>
            <button type="button" class="btn" data-dash-act="batch-d1-score" ${d1Ready ? "" : "disabled title='本机未检测到 LiquidAI/d1-Omni-2B 权重'"}>d1-Omni 批量打分</button>
            <button type="button" class="btn" data-dash-act="batch-preannotate">后台批量 AI 预标</button>
          </div>
        </div>

        <section class="dash-strip">
          <div class="stat-tile"><span class="stat-k">原始录音 / 片段${t.stream_recordings ? ` (含 ${t.stream_recordings} 流式)` : ""}</span><strong class="stat-v mono">${t.recordings} / ${t.clips}</strong></div>
          <div class="stat-tile"><span class="stat-k">已审校 / 草稿</span><strong class="stat-v mono">${sc.reviewed} / ${sc.draft}</strong></div>
          <div class="stat-tile"><span class="stat-k">已驳回 / 已忽略</span><strong class="stat-v mono">${sc.rejected} / ${sc.ignored}</strong></div>
          <div class="stat-tile"><span class="stat-k">已审校时长 / 总时长</span><strong class="stat-v mono">${t.reviewed_duration_s}s / ${t.total_duration_s}s</strong></div>
          <div class="stat-tile"><span class="stat-k">独立说话人 / 会话组</span><strong class="stat-v mono">${t.distinct_user_speakers} / ${t.distinct_clusters}</strong></div>
          <div class="stat-tile"><span class="stat-k">预计切分 (train/val/test)</span><strong class="stat-v mono">${t.split_preview_counts.train}/${t.split_preview_counts.val}/${t.split_preview_counts.test}</strong></div>
        </section>

        <section class="dash-panel">
          <h2>Gate 1 就绪门控清单</h2>
          <div class="check-grid">${checklistHtml}</div>
        </section>

        <div class="dash-grid-2">
          <section class="dash-panel">
            <h2>语料盲区与风险预警 (${dash.blind_spots.length})</h2>
            ${blindHtml}
          </section>

          <section class="dash-panel">
            <h2>7 大全双工交互家族覆盖</h2>
            <div class="fam-list">${familyBarsHtml}</div>
          </section>
        </div>

        <section class="dash-panel">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
            <h2 style="margin:0;">d1-Omni-2B 自动打分遥测（本机零生成单次前向 · 分诊参考）</h2>
            <div class="row-actions" style="margin:0;">
              <button type="button" class="btn btn-xs" data-dash-act="queue-d1-low" ${(d1t.low_score_clips || []).length ? "" : "disabled"}>审校低分 (${(d1t.low_score_clips || []).length})</button>
              <button type="button" class="btn btn-xs" data-dash-act="queue-d1-mismatch" ${d1t.family_mismatch_count ? "" : "disabled"}>核对分歧 (${d1t.family_mismatch_count || 0})</button>
              <button type="button" class="btn btn-xs btn-primary" data-dash-act="batch-d1-score-force" ${d1Ready ? "" : "disabled"}>全量重评</button>
            </div>
          </div>
          <div class="mono" style="font-size:12.5px;display:flex;flex-wrap:wrap;gap:14px;margin-bottom:10px;">
            <span>已评 / 未评：<strong>${d1t.scored_clips || 0} / ${d1t.unscored_clips || 0}</strong>${d1t.stale_clips ? `（过期 ${d1t.stale_clips}）` : ""}</span>
            <span>平均分：<strong>${d1t.mean_score != null ? `${d1t.mean_score} / 100` : "—"}</strong></span>
            <span>档位分布：<span class="badge ok">高质 ${d1Tiers.high || 0}</span> <span class="badge warn">待核 ${d1Tiers.medium || 0}</span> <span class="badge danger">低分 ${d1Tiers.low || 0}</span></span>
            <span>家族分歧：<strong>${d1t.family_mismatch_count || 0}</strong></span>
          </div>
          <div class="dash-grid-2">
            <div>
              <h3 style="margin:0 0 6px;font-size:12px;color:var(--ink-muted);">低分预警优先复核</h3>
              <div class="overview-list">${d1LowHtml}</div>
            </div>
            <div>
              <h3 style="margin:0 0 6px;font-size:12px;color:var(--ink-muted);">交互家族标签分歧</h3>
              <div class="overview-list">${d1MismatchHtml}</div>
            </div>
          </div>
        </section>

        <div class="dash-grid-2">
          <section class="dash-panel">
            <h2>全双工声学与实时性遥测（Higgs 指标）</h2>
            <div class="mono" style="font-size:12.5px;display:grid;gap:5px;margin-bottom:10px;">
              <div>平均轮次响应延迟：<strong>${dm.mean_response_gap_ms != null ? `${dm.mean_response_gap_ms} ms` : "暂无问答轮次"}</strong> <span class="muted">（目标 ≤ 200 ms）</span></div>
              <div>声学环境分布：<strong>${esc(sceneSummary)}</strong></div>
              <div>平均底噪 / SNR：<strong>${dm.mean_noise_floor_dbfs != null ? `${dm.mean_noise_floor_dbfs} dBFS` : "—"} / ${dm.mean_snr_db != null ? `${dm.mean_snr_db} dB` : "—"}</strong> · 助手音色：<strong>${dm.distinct_assistant_speakers ?? 0}</strong></div>
              <div>高级交互覆盖：用户附和 <strong>${dm.user_backchannel_clips || 0}</strong> · 主动开口 <strong>${dm.proactive_clips || 0}</strong> · 思考轨 <strong>${dm.mind_span_clips || 0}</strong> · Rollout <strong>${dm.rollout_overlay_clips || 0}</strong></div>
              <div>MOPD 4 专长：对话 <strong>${spMap.natural_conversation || 0}</strong> · 时机 <strong>${spMap.interactive_timing || 0}</strong> · 委派 <strong>${spMap.dynamic_delegation || 0}</strong> · 任务 <strong>${spMap.task_completion || 0}</strong></div>
            </div>
            <h3 style="margin:10px 0 6px;font-size:12px;color:var(--ink-muted);">AI 预标 Agent 人机校对溯源</h3>
            <div class="mono" style="font-size:12px;display:grid;gap:4px;margin-bottom:8px;">
              <div>Agent 预标：<strong>${at.agent_drafted_clips}</strong> · 人工已校对：<strong>${at.human_edited_agent_clips}</strong> · 文本修正率：<strong>${at.mean_text_char_edit_rate != null ? `${(at.mean_text_char_edit_rate * 100).toFixed(1)}%` : "暂无"}</strong> · 边界微调：<strong>${at.mean_boundary_shift_ms != null ? `±${at.mean_boundary_shift_ms} ms` : "暂无"}</strong></div>
            </div>
            <div class="overview-list">${churnHtml}</div>
          </section>

          <section class="dash-panel">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
              <h2 style="margin:0;">标注指南（GUIDELINES.md）</h2>
              <div class="row-actions" style="margin:0;">
                <button type="button" class="btn btn-xs" id="btn-edit-guidelines">编辑指南</button>
                <button type="button" class="btn btn-xs btn-primary" id="btn-save-guidelines" hidden>保存指南</button>
                <button type="button" class="btn btn-xs" id="btn-cancel-guidelines" hidden>取消</button>
              </div>
            </div>
            <p class="muted" style="font-size:12px;margin:0 0 8px;">人工审校与编程 Agent 共享同一份标注口径，直接落盘于 <code>${esc(guide.path.split("/").slice(-2).join("/"))}</code>。</p>
            <pre id="guidelines-preview" class="guidelines-preview">${esc(guide.content)}</pre>
            <label for="guidelines-editor" class="visually-hidden">编辑标注指南</label>
            <textarea id="guidelines-editor" class="mono" style="min-height:260px;font-size:12px;" hidden>${esc(guide.content)}</textarea>
          </section>
        </div>
      </div>`;

    container.querySelector("[data-dash-act='start-review']")?.addEventListener("click", () => ctx.switchMode("review"));
    container.querySelector("[data-dash-act='open-stream']")?.addEventListener("click", () => ctx.switchMode("stream"));
    container.querySelector("[data-dash-act='open-export']")?.addEventListener("click", () => ctx.openExport());
    container.querySelector("[data-dash-act='import']")?.addEventListener("click", () => ctx.openImport());
    container.querySelector("[data-dash-act='queue-blocked']")?.addEventListener("click", () => ctx.switchMode("review", { queueMode: "blocked" }));
    container.querySelector("[data-dash-act='queue-d1-low']")?.addEventListener("click", () => ctx.switchMode("review", { queueMode: "d1_low_score" }));
    container.querySelector("[data-dash-act='queue-d1-mismatch']")?.addEventListener("click", () => ctx.switchMode("review", { queueMode: "d1_mismatch" }));
    const startD1Batch = async (force) => {
      try {
        const res = await api.startD1ScoreJob({ clip_ids: [], force, include_audio: true });
        ctx.onJobStarted(res.job);
      } catch (err) {
        ctx.toast(err.message, "error");
      }
    };
    container.querySelector("[data-dash-act='batch-d1-score']")?.addEventListener("click", () => startD1Batch(false));
    container.querySelector("[data-dash-act='batch-d1-score-force']")?.addEventListener("click", () => startD1Batch(true));
    container.querySelector("[data-dash-act='batch-preannotate']")?.addEventListener("click", async () => {
      try {
        const res = await api.startPreannotateJob({ clip_ids: [], run_asr: true, overwrite: false });
        ctx.onJobStarted(res.job);
      } catch (err) {
        ctx.toast(err.message, "error");
      }
    });
    for (const btn of container.querySelectorAll("[data-dash-clip]")) {
      btn.addEventListener("click", () => ctx.openInStudio(btn.dataset.dashClip));
    }
    for (const btn of container.querySelectorAll("[data-dash-fam]")) {
      btn.addEventListener("click", () =>
        ctx.switchMode("review", { queueMode: "all_active", family: btn.dataset.dashFam })
      );
    }
    const gPrev = container.querySelector("#guidelines-preview");
    const gEdit = container.querySelector("#guidelines-editor");
    const btnEditG = container.querySelector("#btn-edit-guidelines");
    const btnSaveG = container.querySelector("#btn-save-guidelines");
    const btnCancelG = container.querySelector("#btn-cancel-guidelines");
    const setGuideEditMode = (editing) => {
      if (gPrev) gPrev.hidden = editing;
      if (gEdit) gEdit.hidden = !editing;
      if (btnEditG) btnEditG.hidden = editing;
      if (btnSaveG) btnSaveG.hidden = !editing;
      if (btnCancelG) btnCancelG.hidden = !editing;
      if (editing && gEdit) gEdit.focus();
    };
    btnEditG?.addEventListener("click", () => setGuideEditMode(true));
    btnCancelG?.addEventListener("click", () => {
      if (gEdit && gPrev) gEdit.value = gPrev.textContent || "";
      setGuideEditMode(false);
    });
    btnSaveG?.addEventListener("click", async () => {
      btnSaveG.disabled = true;
      try {
        const res = await api.saveGuidelines(gEdit.value);
        if (gPrev) gPrev.textContent = res.content;
        setGuideEditMode(false);
        ctx.toast("GUIDELINES.md 已保存", "ok");
      } catch (err) {
        ctx.toast(`保存指南失败：${err.message}`, "error");
      } finally {
        btnSaveG.disabled = false;
      }
    });
  } catch (err) {
    container.innerHTML = `<div class="dash-wrap"><div class="qc-item blocker">加载总览失败：${esc(err.message)}</div></div>`;
  }
}

/** Prodigy/Ellf-style Focus Review Queue: zero-clutter rapid Accept / Reject / Ignore / Undo stream. */
export class FocusReviewController {
  constructor(container, ctx) {
    this.container = container;
    this.ctx = ctx;
    this.mode = "pending";
    this.family = "all";
    this.items = [];
    this.index = 0;
    this.currentDetail = null;
    this.auditionTrack = "mix";
    this.history = []; // [{ clipId, prevRevId, actionLabel }]
    this.decidedCount = 0;
    this.busy = false;
    this._renderSeq = 0;
  }

  async load(opts = {}) {
    if (opts.queueMode) this.mode = opts.queueMode;
    if (opts.family) this.family = opts.family;
    this.ctx.onQueueChanged?.();
    try {
      const q = await api.getReviewQueue(this.mode, this.family);
      this.items = q.items || [];
      this.index = 0;
      await this.renderCurrent();
    } catch (err) {
      this.container.innerHTML = `<div class="review-wrap"><div class="qc-item blocker">加载审校队列失败：${esc(err.message)}</div></div>`;
    }
  }

  async renderCurrent() {
    const seq = ++this._renderSeq;
    const item = this.items[this.index] || null;
    if (!item) {
      this.currentDetail = null;
      this.container.innerHTML = `
        <div class="review-wrap">
          ${this._renderQueueToolbar()}
          <div class="empty-box" style="margin:36px auto;text-align:center;">
            <h1>当前审校队列已清空</h1>
            <p>本轮已完成 <strong>${this.decidedCount}</strong> 条快速决策。可切换上方筛选查看其他队列，或前往总览检查盲区并导出数据集。</p>
            <div class="row-actions" style="justify-content:center;">
              <button type="button" class="btn btn-primary" id="rq-go-dash">查看总览与盲区</button>
              <button type="button" class="btn" id="rq-go-export">去切分与导出</button>
              ${this.history.length ? `<button type="button" class="btn" id="rq-undo-empty">撤销上一条决策 (U)</button>` : ""}
            </div>
          </div>
        </div>`;
      this._wireToolbar();
      this.container.querySelector("#rq-go-dash")?.addEventListener("click", () => this.ctx.switchMode("dashboard"));
      this.container.querySelector("#rq-go-export")?.addEventListener("click", () => this.ctx.openExport());
      this.container.querySelector("#rq-undo-empty")?.addEventListener("click", () => this.undoLast());
      return;
    }

    let detail;
    try {
      detail = await api.getClip(item.clip_id);
    } catch (err) {
      if (seq !== this._renderSeq) return;
      this.container.innerHTML = `<div class="review-wrap">${this._renderQueueToolbar()}<div class="qc-item blocker">加载片段失败：${esc(err.message)}</div></div>`;
      this._wireToolbar();
      return;
    }
    if (seq !== this._renderSeq) return;
    this.currentDetail = detail;
    const clip = detail.clip;
    const rec = detail.recording;
    const prev = detail.preview;
    const qc = prev.qc;
    const blockers = qc.blockers || [];
    const warnings = qc.warnings || [];
    const spans = clip.track_spans || [];

    const spansHtml = spans.length
      ? spans
          .map(
            (s) => `
          <div class="rq-span-line">
            <span class="badge ${s.track === "user" ? "brand" : "ok"}">${
              s.track === "user"
                ? s.kind === "side_talk"
                  ? "旁白"
                  : s.kind === "backchannel"
                    ? "用附"
                    : "用户"
                : s.kind === "backchannel"
                  ? "附和"
                  : s.kind === "proactive"
                    ? "主动"
                    : "助手"
            }</span>
            <span class="mono muted" style="font-size:11.5px;">${(s.start_ms / 1000).toFixed(2)}–${(s.end_ms / 1000).toFixed(2)}s</span>
            <input type="text" class="rq-span-input" data-rq-span-text="${esc(s.id)}" value="${esc(s.text || "")}" placeholder="${s.track === "assistant" ? "在此直接补填/修改助手中文同步文本（回车保存）…" : "用户文本（仅用于防泄漏与评测，不喂入模型输入）…"}" />
          </div>`
          )
          .join("")
      : `<div class="muted" style="font-size:12.5px;">无发声区间（如为纯安静底噪，即 idle_wait 样本；否则可点击下方预标注或进入波形台）。</div>`;

    const quickFixAll = [];
    for (const b of blockers) {
      for (const fx of b.quick_fixes || []) quickFixAll.push({ ...fx, severity: "blocker", msg: b.message });
    }
    for (const w of warnings) {
      for (const fx of w.quick_fixes || []) {
        if (!quickFixAll.some((x) => x.action === fx.action && x.span_id === fx.span_id)) {
          quickFixAll.push({ ...fx, severity: "warning", msg: w.message });
        }
      }
    }

    const qcBannerHtml =
      blockers.length > 0
        ? `<div class="qc-item blocker">
             <div class="qc-msg"><strong>${blockers.length} 项硬门控阻断</strong>：${blockers.map((b) => esc(b.message)).join("；")}</div>
             ${
               quickFixAll.length
                 ? `<div class="row-actions">${quickFixAll
                     .slice(0, 4)
                     .map((fx) => `<button type="button" class="btn btn-xs btn-primary" data-rq-qfix='${esc(JSON.stringify(fx))}'>${esc(fx.label)}</button>`)
                     .join("")}</div>`
                 : ""
             }
           </div>`
        : warnings.length > 0
          ? `<div class="qc-item warning">
               <div class="qc-msg"><strong>0 阻断 · ${warnings.length} 项提醒</strong>：${esc(warnings[0].message)}</div>
               ${
                 quickFixAll.length
                   ? `<div class="row-actions">${quickFixAll
                       .slice(0, 3)
                       .map((fx) => `<button type="button" class="btn btn-xs" data-rq-qfix='${esc(JSON.stringify(fx))}'>${esc(fx.label)}</button>`)
                       .join("")}</div>`
                   : ""
               }
             </div>`
          : `<div class="qc-item"><span class="badge ok">声学与协议 QC 全部通过（0 阻断 · 0 提醒）</span></div>`;

    const timelineHtml = (prev.timeline || [])
      .map((ch) => `<div class="chunk-cell ph-${esc(ch.phase)}" title="#${ch.chunk_index} ${ch.t_start_s.toFixed(2)}s ${esc(ch.spoken_text || ch.decision_kind)}"></div>`)
      .join("");

    const burstsHtml = (prev.native_6_12_bursts || [])
      .map((b) => `<span class="burst-chip"><code>#${b.chunk_index}@${b.t_s.toFixed(2)}s</code>${esc(b.text)}</span>`)
      .join("");

    const d1CardHtml = renderD1ScoreCard(clip.d1_score || null, {
      stale: Boolean(detail.d1_score_stale),
      compact: true,
      declaredFamily: prev.primary_family,
      d1Ready: Boolean(this.ctx.capabilities?.d1_omni),
    });

    this.container.innerHTML = `
      <div class="review-wrap">
        ${this._renderQueueToolbar()}
        <article class="review-card">
          <div class="review-card-head">
            <div>
              <h1 style="margin:0;font-size:17px;">${esc(clip.title)}</h1>
              <div class="list-item-meta" style="margin-top:5px;">
                <span class="badge brand">${esc(prev.primary_family)}</span>
                <span class="badge">${esc(rec.channel_layout)}</span>
                <span class="badge mono">${(clip.effective_duration_ms / 1000).toFixed(2)}s</span>
                <span class="badge">说话人: ${esc(rec.user_speaker_id)}</span>
                <span class="badge">来源: ${esc(clip.last_actor || "human")}</span>
                ${qc.metrics?.mean_response_gap_ms != null ? `<span class="badge ${qc.metrics.mean_response_gap_ms > 480 ? "warn" : "ok"}">响应 ${qc.metrics.mean_response_gap_ms}ms</span>` : ""}
              </div>
            </div>
            <div class="row-actions">
              <div class="seg-group" role="group" aria-label="试听轨道">
                <button type="button" class="seg-btn ${this.auditionTrack === "mix" ? "active" : ""}" data-rq-track="mix">双工合轨</button>
                <button type="button" class="seg-btn ${this.auditionTrack === "user" ? "active" : ""}" data-rq-track="user">仅用户</button>
                <button type="button" class="seg-btn ${this.auditionTrack === "assistant" ? "active" : ""}" data-rq-track="assistant">仅助手</button>
              </div>
              <button type="button" class="btn btn-sm" id="rq-edit-studio">精细波形编辑 (E)</button>
            </div>
          </div>

          <audio id="rq-audio" controls preload="auto" src="/api/clips/${encodeURIComponent(clip.id)}/audio?track=${this.auditionTrack}&v=${Date.now()}" style="width:100%;height:38px;"></audio>

          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
              <span class="muted" style="font-size:11.5px;">160 ms 编译时间轴预览（${prev.total_chunks} chunks · 静默 ${prev.silent_chunks} / 发声 ${prev.spoken_chunks}）</span>
              <span class="chunk-legend" style="font-size:10.5px;">
                <span class="leg"><i class="sw ph-idle_silence"></i>静默</span>
                <span class="leg"><i class="sw ph-user_speech"></i>用户</span>
                <span class="leg"><i class="sw ph-side_talk"></i>旁白</span>
                <span class="leg"><i class="sw ph-asst_text"></i>助手</span>
                <span class="leg"><i class="sw ph-barge_in_overlap"></i>打断</span>
                <span class="leg"><i class="sw ph-barge_in_yield"></i>让话</span>
              </span>
            </div>
            <div class="chunk-strip">${timelineHtml}</div>
          </div>

          ${qcBannerHtml}

          ${d1CardHtml}

          <div class="rq-spans-box">${spansHtml}</div>

          ${burstsHtml ? `<div class="burst-row">${burstsHtml}</div>` : ""}

          <div class="review-actions-bar">
            <button type="button" class="btn btn-accept" id="rq-accept" ${blockers.length > 0 ? "disabled title='请先解决上方硬门控阻断'" : ""}>
              <kbd>A</kbd> 采纳入库 (Accept)
            </button>
            <button type="button" class="btn btn-reject" id="rq-reject">
              <kbd>R</kbd> 驳回废弃 (Reject)
            </button>
            <button type="button" class="btn btn-ignore" id="rq-ignore">
              <kbd>I</kbd> ${clip.ignored ? "取消忽略 (Restore)" : "标记忽略 (Ignore)"}
            </button>
            <button type="button" class="btn" id="rq-undo" ${this.history.length ? "" : "disabled"}>
              <kbd>U</kbd> 撤销上条
            </button>
          </div>
        </article>
      </div>`;

    this._wireToolbar();
    this.container.querySelector("#rq-edit-studio")?.addEventListener("click", () => this.ctx.openInStudio(clip.id));
    this.container.querySelector("#rq-accept")?.addEventListener("click", () => this.decide("accept"));
    this.container.querySelector("#rq-reject")?.addEventListener("click", () => this.decide("reject"));
    this.container.querySelector("#rq-ignore")?.addEventListener("click", () => this.decide(clip.ignored ? "unignore" : "ignore"));
    this.container.querySelector("#rq-undo")?.addEventListener("click", () => this.undoLast());

    this.container.querySelector("[data-d1-action='score']")?.addEventListener("click", async (ev) => {
      if (this.busy) return;
      this.busy = true;
      ev.currentTarget.disabled = true;
      this.ctx.toast("正在运行本机 d1-Omni-2B 自动打分…");
      try {
        const res = await api.scoreClipD1(clip.id, { force: true, include_audio: true });
        this.ctx.toast(`d1-Omni 打分完成：${res.d1_score.composite_score} 分 (${res.d1_score.latency_ms}ms)`, "ok");
        this.ctx.refreshListsOnly().catch(() => {});
        await this.renderCurrent();
      } catch (err) {
        this.ctx.toast(`d1 打分失败：${err.message}`, "error");
      } finally {
        this.busy = false;
      }
    });
    this.container.querySelector("[data-d1-action='apply-family']")?.addEventListener("click", async (ev) => {
      if (this.busy) return;
      const fam = ev.currentTarget.dataset.d1Family;
      if (!fam) return;
      this.busy = true;
      try {
        await api.saveClip(
          clip.id,
          { ...clip, primary_family_override: fam },
          { actor: "human:d1_family_accept", reason: `apply_d1_family:${fam}` }
        );
        this.ctx.toast(`已将片段交互家族覆写为 ${fam}`, "ok");
        this.ctx.refreshListsOnly().catch(() => {});
        await this.renderCurrent();
      } catch (err) {
        this.ctx.toast(`更新家族失败：${err.message}`, "error");
      } finally {
        this.busy = false;
      }
    });

    // Inline span text edit inside Focus Review Queue (keeps annotator inside the Prodigy flow)
    for (const inp of this.container.querySelectorAll("[data-rq-span-text]")) {
      const saveInline = async () => {
        const sid = inp.dataset.rqSpanText;
        const target = (clip.track_spans || []).find((s) => s.id === sid);
        if (!target || target.text === inp.value) return;
        target.text = inp.value;
        try {
          await api.saveClip(clip.id, clip, { actor: "human:review_queue", reason: "inline_text_edit" });
          this.ctx.toast("已保存区间文本并重算 QC", "ok");
          this.ctx.refreshListsOnly().catch(() => {});
          await this.renderCurrent();
        } catch (err) {
          this.ctx.toast(`保存失败：${err.message}`, "error");
        }
      };
      inp.addEventListener("blur", saveInline);
      inp.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" && !ev.isComposing) {
          ev.preventDefault();
          inp.blur();
        }
      });
    }

    // Switch audition track in-place without refetching clip detail or losing playback position
    for (const btn of this.container.querySelectorAll("[data-rq-track]")) {
      btn.addEventListener("click", () => {
        const nextTrack = btn.dataset.rqTrack;
        if (nextTrack === this.auditionTrack) return;
        this.auditionTrack = nextTrack;
        for (const b of this.container.querySelectorAll("[data-rq-track]")) {
          b.classList.toggle("active", b.dataset.rqTrack === nextTrack);
        }
        const a = this.container.querySelector("#rq-audio");
        if (a) {
          const curT = a.currentTime || 0;
          const wasPlaying = !a.paused;
          a.src = `/api/clips/${encodeURIComponent(clip.id)}/audio?track=${nextTrack}&v=${Date.now()}`;
          a.addEventListener(
            "loadedmetadata",
            () => {
              a.currentTime = Math.min(curT, a.duration || curT);
              if (wasPlaying) a.play().catch(() => {});
            },
            { once: true }
          );
        }
      });
    }
    for (const btn of this.container.querySelectorAll("[data-rq-qfix]")) {
      btn.addEventListener("click", async () => {
        if (this.busy) return;
        this.busy = true;
        btn.disabled = true;
        try {
          const fx = JSON.parse(btn.dataset.rqQfix);
          await api.quickFixClip(clip.id, fx);
          this.ctx.toast(`已执行一键修复：${fx.label}`, "ok");
          await this.ctx.refreshListsOnly();
          await this.renderCurrent();
        } catch (err) {
          this.ctx.toast(err.message, "error");
        } finally {
          this.busy = false;
        }
      });
    }
  }

  _renderQueueToolbar() {
    return `
      <div class="review-toolbar">
        <div class="row-actions" style="margin:0;">
          <label for="rq-mode-select" class="field-inline">队列：</label>
          <select id="rq-mode-select" class="select-sm">
            <option value="pending" ${this.mode === "pending" ? "selected" : ""}>待审草稿 (pending)</option>
            <option value="agent_unreviewed" ${this.mode === "agent_unreviewed" ? "selected" : ""}>AI 预标待核 (agent)</option>
            <option value="blocked" ${this.mode === "blocked" ? "selected" : ""}>存在阻断项 (blocked)</option>
            <option value="d1_low_score" ${this.mode === "d1_low_score" ? "selected" : ""}>d1 低分预警 (d1_low_score)</option>
            <option value="d1_mismatch" ${this.mode === "d1_mismatch" ? "selected" : ""}>d1 家族分歧 (d1_mismatch)</option>
            <option value="ignored" ${this.mode === "ignored" ? "selected" : ""}>已忽略列表 (ignored)</option>
            <option value="all_active" ${this.mode === "all_active" ? "selected" : ""}>全部活跃片段</option>
          </select>
          <label for="rq-fam-select" class="field-inline">家族：</label>
          <select id="rq-fam-select" class="select-sm">
            <option value="all" ${this.family === "all" ? "selected" : ""}>全部 7 类</option>
            ${FAMILY_META.map(([k, zh]) => `<option value="${k}" ${this.family === k ? "selected" : ""}>${zh}</option>`).join("")}
          </select>
        </div>
        <div class="row-actions" style="margin:0;gap:10px;">
          <span class="mono muted" style="font-size:12px;">
            进度：${this.items.length ? `${this.index + 1} / ${this.items.length}` : "0 / 0"} · 本轮已决策 ${this.decidedCount} 条
          </span>
          <button type="button" class="btn btn-xs btn-ghost" id="rq-skip-view" title="不保存直接浏览下一条 (N)" ${this.items.length <= 1 ? "disabled" : ""}>下一条 (N) →</button>
        </div>
      </div>`;
  }

  _wireToolbar() {
    this.container.querySelector("#rq-mode-select")?.addEventListener("change", (e) => {
      this.load({ queueMode: e.target.value });
    });
    this.container.querySelector("#rq-fam-select")?.addEventListener("change", (e) => {
      this.load({ family: e.target.value });
    });
    this.container.querySelector("#rq-skip-view")?.addEventListener("click", () => this.nextWithoutSaving());
  }

  async decide(action) {
    if (this.busy || !this.currentDetail) return;
    const clip = this.currentDetail.clip;
    const blockers = this.currentDetail.preview?.qc?.blockers || [];
    if (action === "accept" && blockers.length > 0) {
      this.ctx.toast("该片段存在硬门控阻断，请先点击上方一键修复或直接补填下方文本", "error");
      return;
    }
    this.busy = true;
    try {
      const prevRevId = clip.revision_id || null;
      if (action === "ignore" || action === "unignore") {
        const nextIgn = action === "ignore";
        await api.setClipIgnored(clip.id, nextIgn);
        this.ctx.toast(nextIgn ? `已忽略「${clip.title}」（保留原状态）` : `已取消忽略「${clip.title}」`, "ok");
      } else {
        const nextStatus = action === "accept" ? "reviewed" : "rejected";
        await api.saveClip(
          clip.id,
          { ...clip, review_status: nextStatus, ignored: false },
          { actor: "human:review_queue", reason: `queue_${action}` }
        );
        this.ctx.toast(action === "accept" ? `已采纳「${clip.title}」` : `已驳回「${clip.title}」`, action === "accept" ? "ok" : "info");
      }
      this.history.push({ clipId: clip.id, prevRevId, action });
      this.decidedCount += 1;
      // Remove processed item and release mutation lock immediately so rapid Undo (U) is never swallowed
      this.items.splice(this.index, 1);
      if (this.index >= this.items.length) this.index = Math.max(0, this.items.length - 1);
      this.busy = false;
      this.ctx.refreshListsOnly().catch(() => {});
      await this.renderCurrent();
    } catch (err) {
      this.ctx.toast(`操作失败：${err.message}`, "error");
    } finally {
      this.busy = false;
    }
  }

  async undoLast() {
    if (this.busy || !this.history.length) return;
    this.busy = true;
    try {
      const last = this.history.pop();
      if (!last.prevRevId) {
        this.ctx.toast("该条无前置修订快照，无法自动撤销", "error");
        return;
      }
      await api.restoreClipRevision(last.clipId, last.prevRevId);
      this.decidedCount = Math.max(0, this.decidedCount - 1);
      this.busy = false;
      this.ctx.refreshListsOnly().catch(() => {});
      const q = await api.getReviewQueue(this.mode, this.family);
      this.items = q.items || [];
      const idx = this.items.findIndex((it) => it.clip_id === last.clipId);
      this.index = idx >= 0 ? idx : 0;
      await this.renderCurrent();
      this.ctx.toast("已撤销上一条审校决策并恢复版本", "ok");
    } catch (err) {
      this.ctx.toast(`撤销失败：${err.message}`, "error");
    } finally {
      this.busy = false;
    }
  }

  nextWithoutSaving() {
    if (!this.items.length) return;
    this.index = (this.index + 1) % this.items.length;
    this.renderCurrent();
  }

  handleKey(e) {
    if (e.metaKey || e.ctrlKey || e.altKey) return false;
    if (!this.currentDetail && e.key.toLowerCase() !== "u") return false;
    const k = e.key.toLowerCase();
    if (e.code === "Space") {
      e.preventDefault();
      const a = this.container.querySelector("#rq-audio");
      if (a) {
        if (a.paused) a.play().catch(() => {});
        else a.pause();
      }
      return true;
    }
    if (k === "a") { this.decide("accept"); return true; }
    if (k === "r") { this.decide("reject"); return true; }
    if (k === "i") {
      const ign = Boolean(this.currentDetail?.clip?.ignored);
      this.decide(ign ? "unignore" : "ignore");
      return true;
    }
    if (k === "u") { this.undoLast(); return true; }
    if (k === "n") { this.nextWithoutSaving(); return true; }
    if (k === "e" && this.currentDetail) { this.ctx.openInStudio(this.currentDetail.clip.id); return true; }
    if (k === "1" || k === "2" || k === "3") {
      const target = { 1: "mix", 2: "user", 3: "assistant" }[k];
      this.container.querySelector(`[data-rq-track="${target}"]`)?.click();
      return true;
    }
    return false;
  }
}

/** Render the Background Jobs modal body (`#jobs-list-box`). */
export function renderJobsList(container, jobs, { onCancel, onRefresh }) {
  if (!jobs || !jobs.length) {
    container.innerHTML = `<div class="muted" style="font-size:12.5px;">尚无后台任务记录。点击批量导入、AI 预标注、LiquidCodec 诊断或真实编码导出时，任务会在此实时追踪并支持取消。</div>`;
    return;
  }
  container.innerHTML = jobs
    .map((j) => {
      const pct = j.total > 0 ? Math.min(100, Math.round((j.done / j.total) * 100)) : j.status === "completed" ? 100 : 12;
      const stCls =
        j.status === "completed"
          ? "ok"
          : j.status === "failed"
            ? "danger"
            : j.status === "cancelled" || j.status === "interrupted"
              ? "warn"
              : "brand";
      const auditionLink =
        j.result?.audition_url
          ? `<a href="${esc(j.result.audition_url)}" target="_blank" rel="noopener" style="font-size:12px;">打开导出试听校验页 ↗</a>`
          : "";
      return `
        <div class="qc-item">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:5px;">
            <strong>${esc(j.title)}</strong>
            <span class="badge ${stCls}">${esc(j.status)} · ${j.done}/${j.total || "?"}</span>
          </div>
          <progress value="${pct}" max="100" style="width:100%;height:7px;margin-bottom:6px;"></progress>
          <div class="muted" style="font-size:12px;margin-bottom:5px;">${esc(j.message)}</div>
          ${j.logs?.length ? `<div class="mono muted" style="font-size:11px;max-height:76px;overflow-y:auto;background:var(--surface-1);padding:5px 7px;border-radius:5px;border:1px solid var(--line);margin-bottom:6px;">${j.logs.slice(-6).map((l) => esc(l)).join("<br/>")}</div>` : ""}
          <div class="row-actions">
            ${j.status === "running" || j.status === "queued" ? `<button type="button" class="btn btn-xs btn-danger" data-cancel-job="${esc(j.id)}">取消任务</button>` : ""}
            ${auditionLink}
          </div>
        </div>`;
    })
    .join("");

  for (const btn of container.querySelectorAll("[data-cancel-job]")) {
    btn.addEventListener("click", () => onCancel(btn.dataset.cancelJob));
  }
}

function fmtDurMinSec(ms) {
  const sec = Math.max(0, Math.round(Number(ms || 0) / 1000));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

/** Zero-copy LAN NAS streaming catalog browser with infinite scroll and inline lazy audio audition. */
export class StreamCatalogController {
  constructor(container, ctx) {
    this.container = container;
    this.ctx = ctx;
    this.url = ctx.capabilities?.nas_stream_url || "http://192.168.1.145:8875";
    this.status = null;
    this.source = "all";
    this.subset = "all";
    this.channels = "all";
    this.query = "";
    this.unloadedOnly = true;
    this.batchCount = 10;
    this.clipsPerRec = 2;
    this.autoD1 = false;
    this.items = [];
    this.subsets = [];
    this.total = 0;
    this.loadedTotal = 0;
    this.nextOffset = 0;
    this.hasMore = false;
    this.loading = false;
    this.cache = { files: 0, mb: 0, limit_mb: 512 };
    this._observer = null;
    this._searchTimer = null;
    this._shellBuilt = false;
  }

  async load(reset = true) {
    if (!this._shellBuilt) {
      this._renderShell();
      this._shellBuilt = true;
    }
    try {
      this.status = await api.getStreamStatus(this.url);
      this.cache = this.status.cache || this.cache;
      this.subsets = this.status.subsets || this.subsets;
      this._updateHeaderStats();
      if (!this.status.ok) {
        this._renderOffline(this.status.error || "无法连接 NAS 流式服务");
        return;
      }
      if (reset) {
        this.items = [];
        this.nextOffset = 0;
        this.hasMore = true;
        this._syncSubsetSelect();
        const listEl = this.container.querySelector("#stream-list");
        if (listEl) listEl.innerHTML = "";
      }
      await this.fetchNextPage();
    } catch (err) {
      this._renderOffline(err.message);
    }
  }

  _renderShell() {
    const d1Ready = Boolean(this.ctx.capabilities?.d1_omni);
    this.container.innerHTML = `
      <div class="stream-wrap">
        <div class="dash-head">
          <div>
            <h1>NAS 零拷贝流式语料库</h1>
            <p class="muted" style="margin:2px 0 0;">直接通过局域网 HTTP Range 流式浏览、试听并按需切段载入 <code>devnas</code> 87 GB 原始多轨语料，本机 <code>raw_audio/</code> 零整包拷贝，按需 LRU 切片缓存。</p>
          </div>
          <div class="row-actions">
            <button type="button" class="btn btn-sm" id="st-clear-cache">清理本机缓存</button>
            <button type="button" class="btn btn-sm" id="st-refresh">刷新目录</button>
          </div>
        </div>

        <section class="stream-conn-bar">
          <div style="display:flex;align-items:center;gap:8px;flex:1 1 320px;flex-wrap:wrap;">
            <span class="cap-dot" id="st-conn-dot"></span>
            <label for="st-url-input" class="field-inline">NAS 流式源</label>
            <input id="st-url-input" type="text" class="mono" value="${esc(this.url)}" style="flex:1 1 240px;min-width:200px;height:30px;padding:0 9px;border-radius:7px;border:1px solid var(--line);background:var(--surface-2);color:var(--ink);font-size:12.5px;" />
            <button type="button" class="btn btn-sm btn-primary" id="st-connect-btn">连接并保存</button>
          </div>
          <div class="mono muted" id="st-conn-meta" style="font-size:12px;">正在探测流式服务…</div>
        </section>

        <section class="stream-filter-bar">
          <label for="st-source" class="field-inline">来源</label>
          <select id="st-source" class="select-sm">
            <option value="all">全部数据源</option>
            <option value="magichub">MagicHub 中文双轨</option>
            <option value="smoothconv">SmoothConv 多轨</option>
          </select>
          <label for="st-subset" class="field-inline">子集</label>
          <select id="st-subset" class="select-sm">
            <option value="all">全部子集</option>
          </select>
          <label for="st-channels" class="field-inline">声道</label>
          <select id="st-channels" class="select-sm">
            <option value="all">全部声道</option>
            <option value="2">2ch 双轨问答/打断/附和</option>
            <option value="3+">3ch/4ch 含旁人旁白 (side_talk)</option>
          </select>
          <label class="inline-check" for="st-unloaded-only">
            <input id="st-unloaded-only" type="checkbox" checked />
            <span>仅看未载入</span>
          </label>
          <label for="st-search" class="visually-hidden">搜索会话</label>
          <input id="st-search" type="search" placeholder="搜索会话 ID / 话题 / 子集…" />
        </section>

        <section class="stream-batch-bar">
          <div class="row-actions" style="margin:0;flex-wrap:wrap;">
            <strong style="font-size:12.5px;">流式批量入库（零拷贝引用）：</strong>
            <label for="st-batch-count" class="field-inline">批量</label>
            <select id="st-batch-count" class="select-sm">
              <option value="5">5 组</option>
              <option value="10" selected>10 组</option>
              <option value="20">20 组</option>
              <option value="50">50 组</option>
            </select>
            <label for="st-clips-per" class="field-inline">每组切段</label>
            <select id="st-clips-per" class="select-sm">
              <option value="1">1 段</option>
              <option value="2" selected>2 段</option>
              <option value="3">3 段</option>
            </select>
            <label class="inline-check" for="st-auto-d1">
              <input id="st-auto-d1" type="checkbox" ${d1Ready ? "" : "disabled"} />
              <span>载入后自动 d1-Omni 打分</span>
            </label>
          </div>
          <button type="button" class="btn btn-sm btn-primary" id="st-batch-load-btn">流式载入下一批</button>
        </section>

        <div id="stream-list" class="stream-list"></div>
        <div id="stream-sentinel" class="stream-sentinel"></div>
      </div>`;

    this.container.querySelector("#st-connect-btn")?.addEventListener("click", async () => {
      const inp = this.container.querySelector("#st-url-input");
      const nextUrl = (inp?.value || "").trim();
      if (!nextUrl) return;
      try {
        const res = await api.saveStreamConfig(nextUrl);
        this.url = res.stream_url;
        this.ctx.toast(`已保存流式源：${this.url}`, "ok");
        await this.load(true);
      } catch (err) {
        this.ctx.toast(`连接失败：${err.message}`, "error");
      }
    });
    this.container.querySelector("#st-refresh")?.addEventListener("click", () => this.load(true));
    this.container.querySelector("#st-clear-cache")?.addEventListener("click", async () => {
      try {
        const res = await api.clearStreamCache();
        this.cache = res;
        this._updateHeaderStats();
        this.ctx.toast(`已清理本机流式缓存（移除 ${res.removed_files} 个切片）`, "ok");
      } catch (err) {
        this.ctx.toast(err.message, "error");
      }
    });
    const reloadFilters = () => {
      this.source = this.container.querySelector("#st-source")?.value || "all";
      this.subset = this.container.querySelector("#st-subset")?.value || "all";
      this.channels = this.container.querySelector("#st-channels")?.value || "all";
      this.unloadedOnly = Boolean(this.container.querySelector("#st-unloaded-only")?.checked);
      this.query = (this.container.querySelector("#st-search")?.value || "").trim();
      this.load(true);
    };
    this.container.querySelector("#st-source")?.addEventListener("change", reloadFilters);
    this.container.querySelector("#st-subset")?.addEventListener("change", reloadFilters);
    this.container.querySelector("#st-channels")?.addEventListener("change", reloadFilters);
    this.container.querySelector("#st-unloaded-only")?.addEventListener("change", reloadFilters);
    this.container.querySelector("#st-search")?.addEventListener("input", () => {
      clearTimeout(this._searchTimer);
      this._searchTimer = setTimeout(reloadFilters, 260);
    });
    this.container.querySelector("#st-batch-count")?.addEventListener("change", (e) => {
      this.batchCount = Number(e.target.value || 10);
    });
    this.container.querySelector("#st-clips-per")?.addEventListener("change", (e) => {
      this.clipsPerRec = Number(e.target.value || 2);
    });
    this.container.querySelector("#st-auto-d1")?.addEventListener("change", (e) => {
      this.autoD1 = Boolean(e.target.checked);
    });
    this.container.querySelector("#st-batch-load-btn")?.addEventListener("click", async () => {
      try {
        const res = await api.startStreamLoadJob({
          url: this.url,
          source: this.source,
          subset: this.subset,
          channels: this.channels,
          q: this.query,
          count: this.batchCount,
          clips_per_recording: this.clipsPerRec,
          auto_d1_score: this.autoD1,
        });
        this.ctx.onJobStarted(res.job);
      } catch (err) {
        this.ctx.toast(`启动流式载入失败：${err.message}`, "error");
      }
    });

    // Event delegation for per-card streaming audition & zero-copy load buttons
    const listEl = this.container.querySelector("#stream-list");
    listEl?.addEventListener("click", async (e) => {
      const prevBtn = e.target.closest("[data-st-preview]");
      if (prevBtn) {
        const itemId = prevBtn.dataset.stPreview;
        const card = prevBtn.closest(".stream-card");
        const box = card?.querySelector(".stream-preview-box");
        if (!box) return;
        if (!box.hidden) {
          box.querySelector("audio")?.pause();
          box.hidden = true;
          prevBtn.textContent = "流式试听";
          return;
        }
        // Pause any other active inline preview audio before starting this one
        for (const other of listEl.querySelectorAll("audio")) {
          other.pause();
        }
        const previewSrc = `/api/stream/preview?item_id=${encodeURIComponent(itemId)}&url=${encodeURIComponent(this.url)}&duration_ms=25000`;
        box.hidden = false;
        box.innerHTML = `<audio controls loading="lazy" preload="none" src="${esc(previewSrc)}" style="width:100%;height:34px;"></audio>`;
        const a = box.querySelector("audio");
        if (a) a.play().catch(() => {});
        prevBtn.textContent = "收起试听";
        return;
      }

      const openBtn = e.target.closest("[data-st-open-clip]");
      if (openBtn) {
        this.ctx.openInStudio(openBtn.dataset.stOpenClip);
        return;
      }

      const loadBtn = e.target.closest("[data-st-load]");
      if (loadBtn) {
        const itemId = loadBtn.dataset.stLoad;
        const openAfter = loadBtn.dataset.stOpenAfter === "true";
        loadBtn.disabled = true;
        const origTxt = loadBtn.textContent;
        loadBtn.textContent = "载入中…";
        try {
          const res = await api.streamLoadItem({
            url: this.url,
            item_id: itemId,
            clips_per_recording: this.clipsPerRec,
            auto_d1_score: this.autoD1,
          });
          await this.ctx.refreshListsOnly();
          this.ctx.toast(
            res.already_loaded
              ? "该会话已载入，正在定位片段"
              : `零拷贝流式载入成功：新增 ${res.clips.length} 条标注片段`,
            "ok"
          );
          if (openAfter && res.primary_clip_id) {
            await this.ctx.openInStudio(res.primary_clip_id);
          } else {
            const card = loadBtn.closest(".stream-card");
            if (card) {
              card.classList.add("loaded");
              loadBtn.textContent = "已载入";
              if (res.primary_clip_id) {
                loadBtn.dataset.stOpenClip = res.primary_clip_id;
                delete loadBtn.dataset.stLoad;
                loadBtn.disabled = false;
                loadBtn.textContent = "打开标注";
              }
            }
          }
        } catch (err) {
          this.ctx.toast(`载入失败：${err.message}`, "error");
          loadBtn.disabled = false;
          loadBtn.textContent = origTxt;
        }
      }
    });

    // Infinite-scroll observer on bottom sentinel
    if (this._observer) this._observer.disconnect();
    const sentinel = this.container.querySelector("#stream-sentinel");
    if (sentinel && "IntersectionObserver" in window) {
      this._observer = new IntersectionObserver(
        (entries) => {
          if (entries.some((en) => en.isIntersecting) && this.hasMore && !this.loading) {
            this.fetchNextPage();
          }
        },
        { rootMargin: "240px 0px" }
      );
      this._observer.observe(sentinel);
    }
  }

  _updateHeaderStats() {
    const dot = this.container.querySelector("#st-conn-dot");
    const meta = this.container.querySelector("#st-conn-meta");
    if (!dot || !meta) return;
    if (this.status?.ok) {
      dot.classList.add("ready");
      dot.classList.remove("running");
      meta.textContent =
        `在线 · ${this.status.total_items} 组会话 · ${this.status.total_duration_h}h · ${this.status.total_gb}GB` +
        ` | 已载入 ${this.loadedTotal} | 本机缓存 ${this.cache.mb}/${this.cache.limit_mb} MB`;
    } else {
      dot.classList.remove("ready");
      meta.textContent = `离线：${this.status?.error || "请检查 devnas:8875 是否运行"}`;
    }
  }

  _syncSubsetSelect() {
    const sel = this.container.querySelector("#st-subset");
    if (!sel || !this.subsets.length) return;
    const prev = this.subset;
    sel.innerHTML =
      `<option value="all">全部子集 (${this.subsets.length})</option>` +
      this.subsets
        .map(
          (s) =>
            `<option value="${esc(s.subset)}" ${prev === s.subset ? "selected" : ""}>${esc(s.subset)} (${s.count} 组 · ${(s.duration_s / 3600).toFixed(1)}h · ${s.channels}ch)</option>`
        )
        .join("");
  }

  _renderOffline(msg) {
    const listEl = this.container.querySelector("#stream-list");
    const sent = this.container.querySelector("#stream-sentinel");
    if (listEl) {
      listEl.innerHTML = `<div class="qc-item blocker"><strong>NAS 流式服务未连接</strong><br/>${esc(msg)}<div class="muted" style="font-size:12px;margin-top:6px;">请在 NAS 上启动 <code>python3 /volume1/dataset/lfm3_duplex_raw/nas_stream_server.py --root /volume1/dataset/lfm3_duplex_raw --port 8875</code> 后点击「连接并保存」。</div></div>`;
    }
    if (sent) sent.textContent = "";
  }

  async fetchNextPage() {
    if (this.loading || !this.hasMore) return;
    this.loading = true;
    const sent = this.container.querySelector("#stream-sentinel");
    if (sent) sent.textContent = "正在流式拉取下一批目录…";
    try {
      const res = await api.getStreamCatalog({
        url: this.url,
        source: this.source,
        subset: this.subset,
        channels: this.channels,
        q: this.query,
        offset: this.nextOffset,
        limit: 40,
        unloaded_only: this.unloadedOnly ? "true" : "false",
      });
      this.total = res.total;
      this.loadedTotal = res.loaded_total ?? this.loadedTotal;
      this.cache = res.cache || this.cache;
      this.hasMore = Boolean(res.has_more);
      const batch = res.items || [];
      this.nextOffset = res.next_offset != null ? res.next_offset : this.nextOffset + batch.length;
      const startIdx = this.items.length;
      this.items.push(...batch);
      this._updateHeaderStats();
      this._appendCards(batch, startIdx);
      if (sent) {
        if (!this.items.length) {
          sent.textContent = "当前筛选条件下暂无匹配会话（可取消勾选「仅看未载入」或切换子集）。";
        } else if (this.hasMore) {
          sent.innerHTML = `已流式展示 ${this.items.length} / ${this.total} 组 · <button type="button" class="btn btn-xs" id="st-load-more">继续加载下一批</button>`;
          sent.querySelector("#st-load-more")?.addEventListener("click", () => this.fetchNextPage());
        } else {
          sent.textContent = `已全部流式展示（共 ${this.items.length} 组匹配会话）`;
        }
      }
    } catch (err) {
      if (sent) sent.textContent = `加载目录失败：${err.message}`;
    } finally {
      this.loading = false;
    }
  }

  _appendCards(batch, startIdx) {
    const listEl = this.container.querySelector("#stream-list");
    if (!listEl || !batch.length) return;
    const frag = document.createElement("div");
    frag.innerHTML = batch
      .map((it, i) => {
        const absIdx = startIdx + i;
        // Never apply content-visibility:auto to above-the-fold cards (first 10 rows)
        const deferCls = absIdx >= 10 ? "deferred-row" : "";
        const chTag = it.channels > 2 ? `${it.channels}ch · 含旁白` : `${it.channels}ch 双轨`;
        const mb = (Number(it.size_bytes || 0) / 1e6).toFixed(1);
        const primaryCid = (it.loaded_clip_ids || [])[0] || "";
        return `
          <article class="stream-card ${it.loaded ? "loaded" : ""} ${deferCls}">
            <div class="stream-card-main">
              <div class="stream-card-info">
                <div class="stream-card-title">${esc(it.title)}</div>
                <div class="list-item-meta">
                  <span class="badge brand">${esc(it.subset)}</span>
                  <span class="badge">${esc(chTag)}</span>
                  <span class="badge mono">${fmtDurMinSec(it.duration_ms)} · ${(Number(it.sample_rate || 0) / 1000).toFixed(0)}kHz</span>
                  <span class="badge mono">${mb} MB (NAS)</span>
                  ${it.loaded ? `<span class="badge ok">已载入 (${(it.loaded_clip_ids || []).length} 段)</span>` : ""}
                </div>
              </div>
              <div class="row-actions" style="margin:0;">
                <button type="button" class="btn btn-xs" data-st-preview="${esc(it.item_id)}">流式试听</button>
                ${
                  it.loaded && primaryCid
                    ? `<button type="button" class="btn btn-xs btn-primary" data-st-open-clip="${esc(primaryCid)}">打开标注</button>`
                    : `<button type="button" class="btn btn-xs" data-st-load="${esc(it.item_id)}" data-st-open-after="false">零拷贝载入</button>
                       <button type="button" class="btn btn-xs btn-primary" data-st-load="${esc(it.item_id)}" data-st-open-after="true">载入并标注</button>`
                }
              </div>
            </div>
            <div class="stream-preview-box" hidden></div>
          </article>`;
      })
      .join("");
    while (frag.firstChild) listEl.appendChild(frag.firstChild);
  }
}
