//! Private `BackgroundExecutor` implementing Tier 2A (native HTTP + tools + `ArtifactStore` +
//! `PermissionBroker` + MiniSkydive Reflector verification) and Tier 2B (thin ACP JSON-RPC 2.0
//! over `stdio` client with `session/request_permission` pass-through and graceful child reaping).
//!
//! Strictly zero git worktree, rollback, or sandboxing code (`ADR-0025`).
//! Emits `ExecEvent::BackgroundSettled` as the sole settlement source (zero `push_tx` bypass and
//! zero duplicate `PendingAnnouncementQueue`).

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, RwLock, atomic::AtomicBool},
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use tokio::sync::mpsc as tokio_mpsc;

use crate::{
    background_tasks::{
        BackendDelegationConfig, PendingAnnouncement, build_backend_chat_messages_with_harness,
        call_capability_provider_with_harness,
    },
    error::Result,
    execution_harness::ExecutionHarness,
    live_mic::LiveHistoryEntry,
    p1a_event_log::InterfaceMismatchKind,
    p1a_protocol::{AsyncTaskStatus, P1aServerMessage, ToolExecMode, ToolSideEffect},
    spoken_surface::sanitize_spoken_escalation_text_with_harness,
    tool_runtime::{MAX_TOOL_RESPONSE_CHARS, ToolExecutor, trim_tool_response},
    turn_core::{
        ArtifactRef, ExecEvent, JobId, PermissionOrigin, PromotionReason, ToolObservation,
    },
};

use super::{
    artifacts::ArtifactStore,
    permission_broker::PermissionBroker,
    ports::{
        AcpSessionConfig, AcpTransportPort, LlmToolCall, LlmTransportPort, LlmTurnRequest,
        ToolProvider,
    },
};

const MAX_TIER2A_ROUNDS: usize = 6;

struct RunningBackgroundHandle {
    job_id: JobId,
    tool_name: String,
    started_at: Instant,
    abort_handle: tokio::task::AbortHandle,
    cancel_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

/// Target tier and payload for a Tier 1 → Tier 2A/2B in-place promoted background continuation.
pub(crate) enum PromotedTarget {
    Tier2aBuiltin,
    Tier2bAcp { goal: String },
}

/// Request handed from `ForegroundRunner` to `BackgroundExecutor` during lossless Tier 1 → Tier 2A/2B
/// in-place promotion, preserving the identical [`JobId`], `observations`, and `artifacts`.
pub(crate) struct PromotedBackgroundJob {
    pub job_id: JobId,
    pub turn_id: u64,
    pub user_text: String,
    pub session_summary: Option<String>,
    pub recent_entries: Vec<LiveHistoryEntry>,
    pub observations: Vec<ToolObservation>,
    pub artifacts: Vec<ArtifactRef>,
    pub pending_tool_call: Option<LlmToolCall>,
    pub reason: PromotionReason,
    pub target: PromotedTarget,
}

/// Private background execution coordinator owned exclusively by [`crate::execution::ExecutionRuntime`].
pub(crate) struct BackgroundExecutor {
    config: BackendDelegationConfig,
    acp_config: AcpSessionConfig,
    harness: Arc<RwLock<Arc<ExecutionHarness>>>,
    tools: Arc<dyn ToolProvider>,
    llm_port: Option<Arc<dyn LlmTransportPort>>,
    acp_port: Option<Arc<dyn AcpTransportPort>>,
    artifacts: Arc<ArtifactStore>,
    permissions: Arc<PermissionBroker>,
    running: Arc<Mutex<Vec<RunningBackgroundHandle>>>,
}

impl BackgroundExecutor {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        config: BackendDelegationConfig,
        acp_config: AcpSessionConfig,
        harness: Arc<RwLock<Arc<ExecutionHarness>>>,
        tools: Arc<dyn ToolProvider>,
        llm_port: Option<Arc<dyn LlmTransportPort>>,
        acp_port: Option<Arc<dyn AcpTransportPort>>,
        artifacts: Arc<ArtifactStore>,
        permissions: Arc<PermissionBroker>,
    ) -> Self {
        Self {
            config,
            acp_config,
            harness,
            tools,
            llm_port,
            acp_port,
            artifacts,
            permissions,
            running: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub(crate) fn config(&self) -> &BackendDelegationConfig {
        &self.config
    }

    pub(crate) fn acp_enabled(&self) -> bool {
        self.acp_port.is_some() && self.acp_config.is_enabled()
    }

    pub(crate) fn acp_mode(&self) -> super::ports::AcpMode {
        if !self.acp_enabled() {
            super::ports::AcpMode::Off
        } else {
            self.acp_config.acp_mode()
        }
    }

    /// Spawns (or reuses) the configured Tier 2B ACP worker and runs one idempotent `initialize`
    /// handshake so heavy external models are warm before serving Turn 1.
    pub(crate) async fn prewarm_acp(&self) -> Result<()> {
        let Some(acp_port) = self.acp_port.clone() else {
            return Ok(());
        };
        if !self.acp_config.is_enabled() {
            return Ok(());
        }
        let cfg = self.acp_config.clone();
        let timeout = cfg.timeout;
        tokio::time::timeout(timeout, async move {
            let mut conn = acp_port.start_session(&cfg).await?;
            if let Err(err) = send_acp_initialize(&mut *conn).await {
                conn.mark_unhealthy();
                conn.terminate().await;
                return Err(err);
            }
            conn.terminate().await;
            Ok(())
        })
        .await
        .map_err(|_| {
            crate::error::DuplexError::Protocol(format!(
                "acp prewarm timed out after {}s",
                timeout.as_secs()
            ))
        })?
    }

    pub(crate) fn running_count(&self) -> usize {
        self.running.lock().map(|g| g.len()).unwrap_or(0)
    }

    fn current_harness(&self) -> Arc<ExecutionHarness> {
        self.harness
            .read()
            .map(|g| Arc::clone(&g))
            .unwrap_or_else(|e| Arc::clone(&e.into_inner()))
    }

    fn reserve_slot(
        &self,
        job_id: &JobId,
        tool_name: &str,
        allow_override_for_promotion: bool,
    ) -> std::result::Result<(), String> {
        let cap = self.config.max_concurrent.max(1);
        let guard = self
            .running
            .lock()
            .map_err(|_| "后台任务调度器暂时不可用，请稍后再试。".to_string())?;
        if guard.iter().any(|h| h.job_id == *job_id) {
            return Ok(());
        }
        if !allow_override_for_promotion && guard.len() >= cap {
            return Err(format!(
                "当前已有 {cap} 个后台任务正在运行，请稍候或先取消一个再提交。"
            ));
        }
        let _ = tool_name;
        Ok(())
    }

    fn register_running(&self, handle: RunningBackgroundHandle) {
        if let Ok(mut guard) = self.running.lock() {
            guard.retain(|h| h.job_id != handle.job_id);
            guard.push(handle);
        }
    }

    /// Launches a Tier 2A background job (either built-in delegation with multi-turn tools +
    /// MiniSkydive Reflector, or a slow MCP tool configured with `mode: "background"`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_tier2a(
        &self,
        job_id: JobId,
        turn_id: u64,
        tool_name: String,
        is_builtin_delegation: bool,
        goal: String,
        user_text: String,
        arguments: BTreeMap<String, String>,
        session_summary: Option<String>,
        recent_entries: Vec<LiveHistoryEntry>,
        initial_observations: Vec<ToolObservation>,
        initial_artifacts: Vec<ArtifactRef>,
        event_tx: tokio_mpsc::UnboundedSender<ExecEvent>,
    ) -> std::result::Result<String, String> {
        self.reserve_slot(&job_id, &tool_name, false)?;
        let started_at = Instant::now();
        let timeout = self.config.timeout;
        let running_ref = Arc::clone(&self.running);
        let harness = self.current_harness();
        let cfg = self.config.clone();
        let tools = Arc::clone(&self.tools);
        let llm_port = self.llm_port.clone();
        let artifacts = Arc::clone(&self.artifacts);
        let permissions = Arc::clone(&self.permissions);

        let initial_summary = if is_builtin_delegation {
            trim_tool_response(if goal.trim().is_empty() {
                &user_text
            } else {
                &goal
            })
        } else {
            format!("{tool_name}()")
        };

        let _ = event_tx.send(ExecEvent::BackgroundProgress {
            job_id: job_id.clone(),
            tool_name: Some(tool_name.clone()),
            summary: initial_summary,
            elapsed_ms: 0,
        });

        let job_id_bg = job_id.clone();
        let tool_name_bg = tool_name.clone();
        let direct_tool: Option<Arc<dyn ToolExecutor>> = if !is_builtin_delegation {
            match tools.get(&tool_name) {
                Some(t) => Some(t),
                None => return Err(format!("unknown background tool: {tool_name}")),
            }
        } else {
            None
        };

        let join_handle = tokio::spawn(async move {
            let outcome = tokio::time::timeout(timeout, async {
                if let Some(tool) = direct_tool {
                    let raw = tool.invoke(arguments).await?;
                    let (folded, _art) = artifacts.fold_if_oversized(&raw);
                    Ok(Tier2aExecutionResult {
                        summary: trim_tool_response(&folded),
                        reflector_retried: false,
                        mismatch_kind: None,
                        mismatch_detail: None,
                    })
                } else {
                    run_tier2a_agent_loop(
                        &job_id_bg,
                        turn_id,
                        &cfg,
                        &harness,
                        &tools,
                        llm_port.as_deref(),
                        &artifacts,
                        &permissions,
                        &event_tx,
                        session_summary.as_deref(),
                        &recent_entries,
                        &user_text,
                        &goal,
                        initial_observations,
                        initial_artifacts,
                        None,
                    )
                    .await
                }
            })
            .await;

            let elapsed_ms = started_at.elapsed().as_millis() as u64;
            if let Ok(mut g) = running_ref.lock() {
                g.retain(|h| h.job_id != job_id_bg);
            }
            permissions.cancel_for_job(&job_id_bg, "job_settled");

            emit_settled(
                &event_tx,
                job_id_bg,
                Some(tool_name_bg),
                timeout,
                elapsed_ms,
                outcome,
            );
        });

        self.register_running(RunningBackgroundHandle {
            job_id: job_id.clone(),
            tool_name,
            started_at,
            abort_handle: join_handle.abort_handle(),
            cancel_tx: None,
        });

        Ok(format!("已提交后台任务 {job_id}，完成后会自动告诉你。"))
    }

    /// Launches a Tier 1 → Tier 2A/2B in-place promoted background continuation keeping the exact
    /// same [`JobId`], `observations`, and `artifacts`.
    pub(crate) fn spawn_promoted(
        &self,
        promoted: PromotedBackgroundJob,
        event_tx: tokio_mpsc::UnboundedSender<ExecEvent>,
    ) {
        if let PromotedTarget::Tier2bAcp { goal } = promoted.target {
            let job_id_err = promoted.job_id.clone();
            let err_tx = event_tx.clone();
            if let Err(err) = self.spawn_tier2b_acp_inner(
                promoted.job_id,
                promoted.turn_id,
                goal,
                promoted.user_text,
                promoted.observations,
                promoted.artifacts,
                event_tx,
                true,
            ) {
                emit_settled(
                    &err_tx,
                    job_id_err,
                    Some("tier2b_acp".to_string()),
                    self.acp_config.timeout,
                    0,
                    Ok(Err(crate::error::DuplexError::Protocol(err))),
                );
            }
            return;
        }

        let job_id = promoted.job_id;
        let started_at = Instant::now();
        let timeout = self.config.timeout;
        let running_ref = Arc::clone(&self.running);
        let harness = self.current_harness();
        let cfg = self.config.clone();
        let tools = Arc::clone(&self.tools);
        let llm_port = self.llm_port.clone();
        let artifacts = Arc::clone(&self.artifacts);
        let permissions = Arc::clone(&self.permissions);
        let tool_name = "promoted:tier2a_builtin_background".to_string();

        let job_id_bg = job_id.clone();
        let tool_name_bg = tool_name.clone();
        let goal = format!(
            "{}（由前台升级，原因：{}）",
            promoted.user_text,
            promoted.reason.as_str()
        );

        let join_handle = tokio::spawn(async move {
            let outcome = tokio::time::timeout(timeout, async {
                run_tier2a_agent_loop(
                    &job_id_bg,
                    promoted.turn_id,
                    &cfg,
                    &harness,
                    &tools,
                    llm_port.as_deref(),
                    &artifacts,
                    &permissions,
                    &event_tx,
                    promoted.session_summary.as_deref(),
                    &promoted.recent_entries,
                    &promoted.user_text,
                    &goal,
                    promoted.observations,
                    promoted.artifacts,
                    promoted.pending_tool_call,
                )
                .await
            })
            .await;

            let elapsed_ms = started_at.elapsed().as_millis() as u64;
            if let Ok(mut g) = running_ref.lock() {
                g.retain(|h| h.job_id != job_id_bg);
            }
            permissions.cancel_for_job(&job_id_bg, "job_settled");

            emit_settled(
                &event_tx,
                job_id_bg,
                Some(tool_name_bg),
                timeout,
                elapsed_ms,
                outcome,
            );
        });

        self.register_running(RunningBackgroundHandle {
            job_id,
            tool_name,
            started_at,
            abort_handle: join_handle.abort_handle(),
            cancel_tx: None,
        });
    }

    /// Launches a Tier 2B thin ACP JSON-RPC 2.0 over `stdio` external agent job:
    /// `initialize` → `session/new` → `session/prompt` → stream `session/update` → intercept
    /// reverse `session/request_permission` through `PermissionBroker` → `session/cancel` +
    /// graceful child cleanup.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_tier2b_acp(
        &self,
        job_id: JobId,
        turn_id: u64,
        goal: String,
        user_text: String,
        initial_observations: Vec<ToolObservation>,
        initial_artifacts: Vec<ArtifactRef>,
        event_tx: tokio_mpsc::UnboundedSender<ExecEvent>,
    ) -> std::result::Result<String, String> {
        self.spawn_tier2b_acp_inner(
            job_id,
            turn_id,
            goal,
            user_text,
            initial_observations,
            initial_artifacts,
            event_tx,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_tier2b_acp_inner(
        &self,
        job_id: JobId,
        turn_id: u64,
        goal: String,
        user_text: String,
        initial_observations: Vec<ToolObservation>,
        initial_artifacts: Vec<ArtifactRef>,
        event_tx: tokio_mpsc::UnboundedSender<ExecEvent>,
        allow_override_for_promotion: bool,
    ) -> std::result::Result<String, String> {
        let Some(acp_port) = self.acp_port.clone() else {
            return Err("ACP 外部执行后端未配置。".to_string());
        };
        self.reserve_slot(&job_id, "acp_runner", allow_override_for_promotion)?;
        let started_at = Instant::now();
        let acp_cfg = self.acp_config.clone();
        let timeout = acp_cfg.timeout;
        let running_ref = Arc::clone(&self.running);
        let harness = self.current_harness();
        let permissions = Arc::clone(&self.permissions);
        let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();

        let _ = event_tx.send(ExecEvent::BackgroundProgress {
            job_id: job_id.clone(),
            tool_name: Some("tier2b_acp".to_string()),
            summary: trim_tool_response(&goal),
            elapsed_ms: 0,
        });

        let job_id_bg = job_id.clone();
        let join_handle = tokio::spawn(async move {
            let outcome = tokio::time::timeout(timeout, async {
                run_tier2b_acp_session(
                    &job_id_bg,
                    turn_id,
                    &acp_cfg,
                    &*acp_port,
                    &harness,
                    &permissions,
                    &event_tx,
                    &goal,
                    &user_text,
                    &initial_observations,
                    &initial_artifacts,
                    cancel_rx,
                )
                .await
            })
            .await;

            let elapsed_ms = started_at.elapsed().as_millis() as u64;
            if let Ok(mut g) = running_ref.lock() {
                g.retain(|h| h.job_id != job_id_bg);
            }
            permissions.cancel_for_job(&job_id_bg, "acp_settled");

            emit_settled(
                &event_tx,
                job_id_bg,
                Some("tier2b_acp".to_string()),
                timeout,
                elapsed_ms,
                outcome,
            );
        });

        self.register_running(RunningBackgroundHandle {
            job_id: job_id.clone(),
            tool_name: "tier2b_acp".to_string(),
            started_at,
            abort_handle: join_handle.abort_handle(),
            cancel_tx: Some(cancel_tx),
        });

        Ok(format!(
            "已提交 ACP 后台任务 {job_id}，完成后会自动告诉你。"
        ))
    }

    /// Cancels a running background job (specific `job_id` or most recent when `None`).
    pub(crate) fn cancel_job(&self, job_id: Option<&JobId>) -> Option<P1aServerMessage> {
        let removed = {
            let mut guard = self.running.lock().ok()?;
            match job_id {
                Some(id) => {
                    let pos = guard.iter().position(|h| h.job_id == *id)?;
                    Some(guard.remove(pos))
                }
                None => guard.pop(),
            }
        }?;

        self.permissions
            .cancel_for_job(&removed.job_id, "job_cancelled");
        if let Some(cancel_tx) = removed.cancel_tx {
            let _ = cancel_tx.send(());
        } else {
            removed.abort_handle.abort();
        }
        let elapsed_ms = removed.started_at.elapsed().as_millis() as u64;
        Some(P1aServerMessage::BackgroundTaskEvent {
            task_id: removed.job_id.0,
            tool_name: Some(removed.tool_name),
            status: AsyncTaskStatus::Cancelled,
            elapsed_ms: Some(elapsed_ms),
            summary: Some("已取消后台任务".into()),
            error: None,
            queued_for_announcement: false,
        })
    }

    /// Cancels all running background jobs (used strictly on session `reset` or disconnect; never
    /// on ordinary foreground `turn_epoch` barge-in).
    pub(crate) fn cancel_all(&self) {
        self.permissions.cancel_all("session_reset");
        if let Ok(mut guard) = self.running.lock() {
            for h in guard.drain(..) {
                if let Some(cancel_tx) = h.cancel_tx {
                    let _ = cancel_tx.send(());
                } else {
                    h.abort_handle.abort();
                }
            }
        }
    }
}

struct Tier2aExecutionResult {
    summary: String,
    reflector_retried: bool,
    mismatch_kind: Option<InterfaceMismatchKind>,
    mismatch_detail: Option<String>,
}

fn emit_settled(
    event_tx: &tokio_mpsc::UnboundedSender<ExecEvent>,
    job_id: JobId,
    tool_name: Option<String>,
    timeout: Duration,
    elapsed_ms: u64,
    outcome: std::result::Result<Result<Tier2aExecutionResult>, tokio::time::error::Elapsed>,
) {
    let (status, summary, error, reflector_retried, mismatch_kind, mismatch_detail) = match outcome
    {
        Ok(Ok(res)) => (
            AsyncTaskStatus::Completed,
            res.summary,
            None,
            res.reflector_retried,
            res.mismatch_kind,
            res.mismatch_detail,
        ),
        Ok(Err(err)) => {
            let err_msg = trim_tool_response(&err.to_string());
            let lower = err_msg.to_ascii_lowercase();
            if lower.contains("cancelled") {
                return;
            }
            if lower.contains("timed out") {
                let polite = format!(
                    "后台任务 {job_id} 已超时（超过 {} 秒），未能按时完成。",
                    timeout.as_secs()
                );
                (
                    AsyncTaskStatus::TimedOut,
                    trim_tool_response(&polite),
                    Some("background_task_timeout".to_string()),
                    false,
                    None,
                    None,
                )
            } else {
                let mismatch = if lower.contains("acp") {
                    Some(InterfaceMismatchKind::Tier2bAcpProtocolError)
                } else {
                    None
                };
                let polite =
                    trim_tool_response(&format!("后台任务 {job_id} 执行失败，原因：{err_msg}"));
                (
                    AsyncTaskStatus::Failed,
                    polite,
                    Some(err_msg),
                    false,
                    mismatch,
                    mismatch.map(|k| k.as_str().to_string()),
                )
            }
        }
        Err(_) => {
            let polite = format!(
                "后台任务 {job_id} 已超时（超过 {} 秒），未能按时完成。",
                timeout.as_secs()
            );
            (
                AsyncTaskStatus::TimedOut,
                trim_tool_response(&polite),
                Some("background_task_timeout".to_string()),
                false,
                None,
                None,
            )
        }
    };

    let announcement = Some(PendingAnnouncement {
        task_id: job_id.0.clone(),
        tool_name: tool_name.clone(),
        summary: summary.clone(),
        status,
        elapsed_ms,
    });

    let _ = event_tx.send(ExecEvent::BackgroundSettled {
        job_id,
        tool_name,
        status,
        elapsed_ms,
        summary,
        error,
        announcement,
        reflector_retried,
        mismatch_kind,
        mismatch_detail,
    });
}

// ============================================================================
// Tier 2A Native Multi-Turn Tool Loop + ArtifactStore + MiniSkydive Reflector
// ============================================================================

#[allow(clippy::too_many_arguments)]
async fn run_tier2a_agent_loop(
    job_id: &JobId,
    turn_id: u64,
    cfg: &BackendDelegationConfig,
    harness: &ExecutionHarness,
    tools: &Arc<dyn ToolProvider>,
    llm_port: Option<&dyn LlmTransportPort>,
    artifacts: &Arc<ArtifactStore>,
    permissions: &Arc<PermissionBroker>,
    event_tx: &tokio_mpsc::UnboundedSender<ExecEvent>,
    session_summary: Option<&str>,
    recent_entries: &[LiveHistoryEntry],
    user_text: &str,
    goal: &str,
    initial_observations: Vec<ToolObservation>,
    initial_artifacts: Vec<ArtifactRef>,
    pending_tool_call: Option<LlmToolCall>,
) -> Result<Tier2aExecutionResult> {
    let Some(llm) = llm_port else {
        // Fallback directly to standard single-turn HTTP capability provider when no custom
        // LlmTransportPort is injected.
        let raw = call_capability_provider_with_harness(
            cfg,
            session_summary,
            recent_entries,
            user_text,
            goal,
            harness,
        )
        .await?;
        return run_reflector_verification(None, cfg, harness, raw, false).await;
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let mut messages = build_backend_chat_messages_with_harness(
        session_summary,
        recent_entries,
        user_text,
        goal,
        harness,
    );

    // Inject any preserved observations + artifacts from Tier 1 promotion so zero prior work is lost.
    if !initial_observations.is_empty() || !initial_artifacts.is_empty() {
        let mut ctx_lines = Vec::new();
        for obs in &initial_observations {
            ctx_lines.push(format!(
                "已收集工具结果 {} (succeeded={}): {}",
                obs.tool_name, obs.succeeded, obs.output_summary
            ));
        }
        for art in &initial_artifacts {
            ctx_lines.push(format!(
                "已折叠产物 {} (bytes={}, sha256={}): {}",
                art.artifact_id, art.byte_len, art.sha256_prefix, art.inline_preview
            ));
        }
        messages.push(json!({
            "role": "system",
            "content": format!("[前台已收集上下文]\n{}", ctx_lines.join("\n")),
        }));
    }

    let tool_defs = tools.openai_tool_defs(false);
    let mut had_unresolved_tool_error = false;

    // Execute any pending tool call carried over from Tier 1 promotion (e.g. Mutating tool).
    if let Some(tc) = pending_tool_call {
        let (ok, obs_text) = execute_tier2a_tool_call(
            job_id,
            turn_id,
            &tc,
            tools,
            artifacts,
            permissions,
            event_tx,
        )
        .await;
        if !ok {
            had_unresolved_tool_error = true;
        }
        messages.push(json!({
            "role": "tool",
            "tool_call_id": tc.id,
            "name": tc.name,
            "content": obs_text,
        }));
    }

    let mut final_text = String::new();
    for _round in 0..MAX_TIER2A_ROUNDS {
        let resp = llm
            .complete_turn(
                LlmTurnRequest {
                    messages: messages.clone(),
                    tools: tool_defs.clone(),
                    model: cfg.model.clone(),
                    timeout: cfg.timeout,
                },
                Arc::clone(&cancel),
            )
            .await?;

        if resp.tool_calls.is_empty() {
            final_text = resp.text;
            break;
        }

        let assistant_tool_calls: Vec<Value> = resp
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
                    }
                })
            })
            .collect();
        messages.push(json!({
            "role": "assistant",
            "content": resp.text,
            "tool_calls": assistant_tool_calls,
        }));

        let mut any_error_this_round = false;
        for tc in &resp.tool_calls {
            let (ok, obs_text) = execute_tier2a_tool_call(
                job_id,
                turn_id,
                tc,
                tools,
                artifacts,
                permissions,
                event_tx,
            )
            .await;
            if !ok {
                any_error_this_round = true;
            }
            messages.push(json!({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.name,
                "content": obs_text,
            }));
        }
        had_unresolved_tool_error = any_error_this_round;
    }

    run_reflector_verification(
        Some(llm),
        cfg,
        harness,
        final_text,
        had_unresolved_tool_error,
    )
    .await
}

async fn execute_tier2a_tool_call(
    job_id: &JobId,
    turn_id: u64,
    tc: &LlmToolCall,
    tools: &Arc<dyn ToolProvider>,
    artifacts: &Arc<ArtifactStore>,
    permissions: &Arc<PermissionBroker>,
    event_tx: &tokio_mpsc::UnboundedSender<ExecEvent>,
) -> (bool, String) {
    let Some(tool) = tools.get(&tc.name) else {
        return (false, format!(r#"{{"error":"unknown tool: {}"}}"#, tc.name));
    };
    let spec = tool.spec().clone();

    if spec.side_effect == ToolSideEffect::Mutating {
        let (request_id, rx) = permissions.register(job_id, "perm-t2a");
        let summary = if tc.arguments.is_empty() {
            format!("{}()", tc.name)
        } else {
            let pairs: Vec<String> = tc
                .arguments
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            format!("{}({})", tc.name, pairs.join(", "))
        };
        let _ = event_tx.send(ExecEvent::PermissionRequested {
            request_id,
            job_id: job_id.clone(),
            turn_id,
            origin: PermissionOrigin::Tier2aBuiltin,
            tool_name: spec.name.clone(),
            mode: ToolExecMode::Background,
            side_effect: spec.side_effect,
            summary,
        });
        match rx.await {
            Ok(decision) if decision.approved => {}
            Ok(decision) => {
                return (
                    false,
                    format!(r#"{{"status":"cancelled","reason":"{}"}}"#, decision.reason),
                );
            }
            Err(_) => {
                return (
                    false,
                    r#"{"status":"cancelled","reason":"permission_channel_closed"}"#.to_string(),
                );
            }
        }
    }

    match tool.invoke(tc.arguments.clone()).await {
        Ok(raw) => {
            let (folded, _artifact) = artifacts.fold_if_oversized(&raw);
            (true, folded)
        }
        Err(err) => (false, format!(r#"{{"error":"{}"}}"#, err)),
    }
}

/// Deterministic MiniSkydive Reflector verification checks:
/// 1. Non-empty output;
/// 2. No false-success claim over an unresolved tool error;
/// 3. No residual Markdown headings/fences, raw JSON objects, or stack traces;
/// 4. Spoken Chinese length within `MAX_TOOL_RESPONSE_CHARS (200)`.
pub(crate) fn verify_reflector_output(
    text: &str,
    had_unresolved_tool_error: bool,
) -> std::result::Result<(), &'static str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("reflector_empty_output");
    }
    let has_code_or_md = trimmed.contains("```")
        || trimmed.starts_with('#')
        || trimmed.contains("\n#")
        || (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || trimmed.contains("panicked at")
        || trimmed.contains("Traceback (most recent")
        || trimmed.contains("stack backtrace:");
    if has_code_or_md {
        return Err("reflector_unformatted_payload");
    }
    if had_unresolved_tool_error {
        let lower = trimmed.to_ascii_lowercase();
        let claims_success = trimmed.contains("已成功")
            || trimmed.contains("全部完成")
            || lower.contains("successfully completed");
        let acknowledges_error = trimmed.contains("失败")
            || trimmed.contains("错误")
            || trimmed.contains("未能")
            || trimmed.contains("无法")
            || trimmed.contains("拒绝")
            || trimmed.contains("取消")
            || trimmed.contains("超时")
            || lower.contains("failed")
            || lower.contains("error")
            || lower.contains("rejected")
            || lower.contains("cancelled");
        if claims_success && !acknowledges_error {
            return Err("reflector_false_success");
        }
    }
    if trimmed.chars().count() > MAX_TOOL_RESPONSE_CHARS {
        return Err("reflector_overlong");
    }
    Ok(())
}

async fn run_reflector_verification(
    llm_port: Option<&dyn LlmTransportPort>,
    cfg: &BackendDelegationConfig,
    harness: &ExecutionHarness,
    candidate: String,
    had_unresolved_tool_error: bool,
) -> Result<Tier2aExecutionResult> {
    if verify_reflector_output(&candidate, had_unresolved_tool_error).is_ok() {
        return Ok(Tier2aExecutionResult {
            summary: candidate.trim().to_string(),
            reflector_retried: false,
            mismatch_kind: None,
            mismatch_detail: None,
        });
    }

    let first_err = verify_reflector_output(&candidate, had_unresolved_tool_error)
        .err()
        .unwrap_or("reflector_mismatch");

    // At most 1 lightweight retry when an LLM port is available.
    if let Some(llm) = llm_port {
        let retry_prompt = format!(
            "请将下面后台结果改写为适合中文语音播报的简短结论（不超过180字，禁止Markdown、代码块、JSON或堆栈；{}）：\n{}",
            if had_unresolved_tool_error {
                "注意此前存在未解决的工具错误或取消，严禁伪装成成功"
            } else {
                "保持客观准确"
            },
            candidate
        );
        let cancel = Arc::new(AtomicBool::new(false));
        let retry_req = LlmTurnRequest {
            messages: vec![
                json!({
                    "role": "system",
                    "content": "你是语音结果校验器，只输出干净自然的口语中文结论。"
                }),
                json!({ "role": "user", "content": retry_prompt }),
            ],
            tools: Vec::new(),
            model: cfg.model.clone(),
            timeout: cfg.timeout.min(Duration::from_secs(10)),
        };
        if let Ok(resp) = llm.complete_turn(retry_req, cancel).await
            && verify_reflector_output(&resp.text, had_unresolved_tool_error).is_ok()
        {
            return Ok(Tier2aExecutionResult {
                summary: resp.text.trim().to_string(),
                reflector_retried: true,
                mismatch_kind: None,
                mismatch_detail: None,
            });
        }
    }

    // Fail-open deterministic sanitization using pure spoken_surface helper.
    let sanitized = sanitize_spoken_escalation_text_with_harness(&candidate, harness);
    let fallback = if sanitized.trim().is_empty() {
        if had_unresolved_tool_error {
            "后台任务执行遇到未解决错误，未能完成。".to_string()
        } else {
            "后台任务已完成处理。".to_string()
        }
    } else if had_unresolved_tool_error && verify_reflector_output(&sanitized, true).is_err() {
        trim_tool_response(&format!(
            "后台任务未能完成（工具执行失败或被拒绝）：{sanitized}"
        ))
    } else {
        trim_tool_response(&sanitized)
    };

    Ok(Tier2aExecutionResult {
        summary: fallback,
        reflector_retried: true,
        mismatch_kind: Some(InterfaceMismatchKind::Tier2aReflectorMismatch),
        mismatch_detail: Some(first_err.to_string()),
    })
}

// ============================================================================
// Tier 2B Thin ACP JSON-RPC 2.0 over stdio Runner
// ============================================================================

async fn send_acp_initialize(conn: &mut dyn super::ports::AcpStreamConnection) -> Result<()> {
    let init_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": 1,
            "clientCapabilities": {}
        }
    });
    conn.send_line(init_req.to_string()).await?;
    let init_resp = read_acp_response_for_id(conn, 1).await?;
    if init_resp.get("error").is_some() {
        return Err(crate::error::DuplexError::Protocol(format!(
            "acp initialize error: {}",
            init_resp["error"]
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_tier2b_acp_session(
    job_id: &JobId,
    turn_id: u64,
    cfg: &AcpSessionConfig,
    acp_port: &dyn AcpTransportPort,
    harness: &ExecutionHarness,
    permissions: &Arc<PermissionBroker>,
    event_tx: &tokio_mpsc::UnboundedSender<ExecEvent>,
    goal: &str,
    user_text: &str,
    initial_observations: &[ToolObservation],
    initial_artifacts: &[ArtifactRef],
    mut cancel_rx: tokio::sync::oneshot::Receiver<()>,
) -> Result<Tier2aExecutionResult> {
    // 0. Acquire connection (cancellable while waiting on resident slot lock or child spawn so a
    // cancelled queued job exits immediately without disturbing a healthy active worker).
    let mut conn = tokio::select! {
        biased;
        _ = &mut cancel_rx => {
            return Err(crate::error::DuplexError::Protocol(
                "acp session cancelled".into(),
            ));
        }
        res = acp_port.start_session(cfg) => res?,
    };

    // 1. initialize (cancellable)
    let init_res = tokio::select! {
        biased;
        _ = &mut cancel_rx => {
            conn.mark_unhealthy();
            conn.terminate().await;
            return Err(crate::error::DuplexError::Protocol(
                "acp session cancelled".into(),
            ));
        }
        res = send_acp_initialize(&mut *conn) => res,
    };
    if let Err(err) = init_res {
        conn.mark_unhealthy();
        conn.terminate().await;
        return Err(err);
    }

    // 2. session/new (cancellable)
    let cwd_str = cfg
        .cwd
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| ".".to_string());
    let new_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "session/new",
        "params": {
            "cwd": cwd_str,
            "mcpServers": []
        }
    });
    let new_resp = tokio::select! {
        biased;
        _ = &mut cancel_rx => {
            conn.mark_unhealthy();
            conn.terminate().await;
            return Err(crate::error::DuplexError::Protocol(
                "acp session cancelled".into(),
            ));
        }
        res = async {
            conn.send_line(new_req.to_string()).await?;
            read_acp_response_for_id(&mut *conn, 2).await
        } => {
            match res {
                Ok(resp) => resp,
                Err(err) => {
                    conn.mark_unhealthy();
                    conn.terminate().await;
                    return Err(err);
                }
            }
        }
    };
    if new_resp.get("error").is_some() {
        conn.mark_unhealthy();
        conn.terminate().await;
        return Err(crate::error::DuplexError::Protocol(format!(
            "acp session/new error: {}",
            new_resp["error"]
        )));
    }
    let Some(session_id) = new_resp
        .get("result")
        .and_then(|r| r.get("sessionId"))
        .and_then(Value::as_str)
        .map(str::to_string)
    else {
        conn.mark_unhealthy();
        conn.terminate().await;
        return Err(crate::error::DuplexError::Protocol(
            "acp session/new missing result.sessionId".into(),
        ));
    };

    if cancel_rx.try_recv().is_ok() {
        conn.mark_unhealthy();
        conn.terminate().await;
        return Err(crate::error::DuplexError::Protocol(
            "acp session cancelled".into(),
        ));
    }

    // 3. session/prompt (preserving any observations/artifacts from Tier 1 promotion)
    let mut prompt_blocks = vec![json!({
        "type": "text",
        "text": if goal.trim().is_empty() { user_text } else { goal }
    })];
    for obs in initial_observations {
        prompt_blocks.push(json!({
            "type": "text",
            "text": format!("[prior_tool:{}] {}", obs.tool_name, obs.output_summary)
        }));
    }
    for art in initial_artifacts {
        prompt_blocks.push(json!({
            "type": "text",
            "text": format!("[artifact:{} sha256={}] {}", art.artifact_id, art.sha256_prefix, art.inline_preview)
        }));
    }
    let prompt_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "session/prompt",
        "params": {
            "sessionId": session_id,
            "prompt": prompt_blocks
        }
    });
    if let Err(err) = conn.send_line(prompt_req.to_string()).await {
        conn.mark_unhealthy();
        conn.terminate().await;
        return Err(err);
    }

    // 4. Event loop: session/update progress, reverse session/request_permission, prompt response, or cancel.
    let mut accumulated_text = String::new();
    let mut cancelled = false;
    let mut saw_prompt_response = false;
    let mut protocol_error: Option<String> = None;

    loop {
        tokio::select! {
            biased;
            _ = &mut cancel_rx => {
                cancelled = true;
                let cancel_notif = json!({
                    "jsonrpc": "2.0",
                    "method": "session/cancel",
                    "params": { "sessionId": session_id }
                });
                let _ = conn.send_line(cancel_notif.to_string()).await;
                break;
            }
            line_res = conn.recv_line() => {
                let line = match line_res {
                    Ok(Some(line)) => line,
                    Ok(None) => break,
                    Err(err) => {
                        conn.mark_unhealthy();
                        conn.terminate().await;
                        return Err(err);
                    }
                };
                if line.trim().is_empty() {
                    continue;
                }
                let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                    protocol_error = Some("acp_invalid_json".to_string());
                    continue;
                };

                // Reverse JSON-RPC request: session/request_permission
                if msg.get("method").and_then(Value::as_str) == Some("session/request_permission") {
                    let rpc_id = msg.get("id").cloned().unwrap_or(Value::Null);
                    let params = msg.get("params").cloned().unwrap_or(Value::Null);
                    let tool_name = params
                        .get("toolCall")
                        .and_then(|t| t.get("title").or_else(|| t.get("name")))
                        .and_then(Value::as_str)
                        .unwrap_or("acp_action")
                        .to_string();
                    let summary = params
                        .get("toolCall")
                        .and_then(|t| t.get("description").or_else(|| t.get("title")))
                        .and_then(Value::as_str)
                        .unwrap_or(&tool_name)
                        .to_string();

                    let (request_id, rx) = permissions.register(job_id, "perm-acp");
                    let _ = event_tx.send(ExecEvent::PermissionRequested {
                        request_id,
                        job_id: job_id.clone(),
                        turn_id,
                        origin: PermissionOrigin::Tier2bAcp,
                        tool_name,
                        mode: ToolExecMode::Background,
                        side_effect: ToolSideEffect::Mutating,
                        summary,
                    });

                    let approved = tokio::select! {
                        biased;
                        _ = &mut cancel_rx => {
                            cancelled = true;
                            false
                        }
                        dec = rx => dec.map(|d| d.approved).unwrap_or(false),
                    };

                    let rpc_resp = if approved {
                        json!({
                            "jsonrpc": "2.0",
                            "id": rpc_id,
                            "result": {
                                "outcome": {
                                    "outcome": "selected",
                                    "optionId": "allow_once"
                                }
                            }
                        })
                    } else {
                        json!({
                            "jsonrpc": "2.0",
                            "id": rpc_id,
                            "result": {
                                "outcome": {
                                    "outcome": "cancelled"
                                }
                            }
                        })
                    };
                    let _ = conn.send_line(rpc_resp.to_string()).await;
                    if cancelled {
                        let cancel_notif = json!({
                            "jsonrpc": "2.0",
                            "method": "session/cancel",
                            "params": { "sessionId": session_id }
                        });
                        let _ = conn.send_line(cancel_notif.to_string()).await;
                        break;
                    }
                    continue;
                }

                // Progress notification: session/update
                if msg.get("method").and_then(Value::as_str) == Some("session/update") {
                    let params = msg.get("params").unwrap_or(&Value::Null);
                    let chunk = params
                        .get("update")
                        .and_then(|u| u.get("content").and_then(|c| c.get("text")).or_else(|| u.get("text")))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !chunk.trim().is_empty() {
                        if !accumulated_text.is_empty() {
                            accumulated_text.push(' ');
                        }
                        accumulated_text.push_str(chunk.trim());
                        let _ = event_tx.send(ExecEvent::BackgroundProgress {
                            job_id: job_id.clone(),
                            tool_name: Some("tier2b_acp".to_string()),
                            summary: trim_tool_response(chunk),
                            elapsed_ms: 0,
                        });
                    }
                    continue;
                }

                // Response for session/prompt (id == 3)
                if msg.get("id").and_then(Value::as_u64) == Some(3) {
                    saw_prompt_response = true;
                    if let Some(err) = msg.get("error") {
                        conn.mark_unhealthy();
                        conn.terminate().await;
                        return Err(crate::error::DuplexError::Protocol(format!(
                            "acp session/prompt error: {err}"
                        )));
                    }
                    if let Some(summary) = msg
                        .get("result")
                        .and_then(|r| r.get("summary").or_else(|| r.get("text")))
                        .and_then(Value::as_str)
                        && !summary.trim().is_empty()
                    {
                        accumulated_text = summary.trim().to_string();
                    }
                    break;
                }
            }
        }
    }

    if cancelled || protocol_error.is_some() || !saw_prompt_response {
        conn.mark_unhealthy();
    }
    conn.terminate().await;

    if cancelled {
        return Err(crate::error::DuplexError::Protocol(
            "acp session cancelled".into(),
        ));
    }
    if !saw_prompt_response {
        return Err(crate::error::DuplexError::Protocol(
            "acp stream closed before response id=3".into(),
        ));
    }

    let raw = if accumulated_text.trim().is_empty() {
        "ACP 后台任务已完成。".to_string()
    } else {
        accumulated_text
    };
    let clean = trim_tool_response(&sanitize_spoken_escalation_text_with_harness(&raw, harness));
    Ok(Tier2aExecutionResult {
        summary: if clean.is_empty() {
            "ACP 后台任务已完成。".to_string()
        } else {
            clean
        },
        reflector_retried: false,
        mismatch_kind: protocol_error
            .as_ref()
            .map(|_| InterfaceMismatchKind::Tier2bAcpProtocolError),
        mismatch_detail: protocol_error,
    })
}

async fn read_acp_response_for_id(
    conn: &mut dyn super::ports::AcpStreamConnection,
    expected_id: u64,
) -> Result<Value> {
    while let Some(line) = conn.recv_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let msg: Value = serde_json::from_str(&line).map_err(|e| {
            crate::error::DuplexError::Protocol(format!("acp invalid json-rpc response: {e}"))
        })?;
        if msg.get("id").and_then(Value::as_u64) == Some(expected_id) {
            return Ok(msg);
        }
    }
    Err(crate::error::DuplexError::Protocol(format!(
        "acp stream closed before response id={expected_id}"
    )))
}
