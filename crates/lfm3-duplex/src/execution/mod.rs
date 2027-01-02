//! Unified `Execution runtime` deep module (`ADR-0025`).
//!
//! Exposes strictly **3 public runtime entry points** on [`ExecutionRuntime`]:
//! 1. [`ExecutionRuntime::bind_session`] — binds one active session epoch and returns its
//!    [`ExecEventStream`] (`ExecEvent` receiver);
//! 2. [`ExecutionRuntime::dispatch`] — dispatches any symmetric [`ExecCommand`] (routing, Tier 0,
//!    Tier 1, Tier 2A, Tier 2B ACP, promotion, cancellation, permission commit, summary compute,
//!    atomic `ExecutionHarness` reload);
//! 3. [`ExecutionRuntime::snapshot`] — cheap read-only observability & health snapshot.
//!
//! All internal runners (`ForegroundRunner`, `BackgroundExecutor`, `ArtifactStore`,
//! `PermissionBroker`, `ToolRouter`, `SessionSummaryCoordinator`, `LlmTransportPort`,
//! `AcpTransportPort`, `ToolProvider`) stay strictly encapsulated inside `execution/`.
//! Spoken-surface normalization and clause splitting are invoked purely as functions from
//! [`crate::spoken_surface`]; `execution/` never owns filler PCM or `PronunciationTable`.

mod artifacts;
mod background;
mod foreground;
mod permission_broker;
pub(crate) mod ports;

use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicU64, Ordering},
};

use tokio::sync::mpsc as tokio_mpsc;

use crate::{
    background_tasks::{
        BackendDelegationConfig, MAX_CONCURRENT_BACKGROUND_TASKS, SessionSummaryCoordinator,
    },
    error::{DuplexError, Result},
    execution_harness::ExecutionHarness,
    model_escalation::{
        EscalationStreamProvider, MagpieSseEscalationProvider, ModelEscalationConfig,
    },
    tool_router::{SystemOneToolRouter, ToolRouter, ToolRouterConfig, ToolRoutingMode},
    tool_runtime::{ToolRegistry, ToolSpec},
    turn_core::{
        ExecCommand, ExecEvent, ExecReject, JobStartSpec, MAX_TIER1_SINGLE_TOOL_BUDGET_MS,
        MAX_TIER1_TOOL_ROUNDS, MAX_TIER1_TOTAL_TOOL_BUDGET_MS,
    },
};

use self::{
    artifacts::ArtifactStore,
    background::BackgroundExecutor,
    foreground::ForegroundRunner,
    permission_broker::PermissionBroker,
    ports::{
        AcpSessionConfig, AcpTransportPort, HttpLlmTransportAdapter, LlmTransportPort,
        RegistryToolProvider, StdioAcpTransportAdapter, ToolProvider,
    },
};

pub use self::ports::{
    AcpSessionConfig as AcpConfig, AcpStreamConnection, AcpTransportPort as AcpTransport,
    DEFAULT_ACP_TIMEOUT_SECS, InMemoryAcpScriptAdapter, LlmToolCall,
    LlmTransportPort as LlmTransport, LlmTurnRequest, LlmTurnResponse, ScriptedLlmAdapter,
};

/// Validated configuration for [`ExecutionRuntime`].
#[derive(Clone, Debug)]
pub struct ExecutionRuntimeConfig {
    pub tools_enabled: bool,
    pub escalation: ModelEscalationConfig,
    pub delegation: BackendDelegationConfig,
    pub acp: AcpSessionConfig,
    pub tier1_single_tool_budget_ms: u64,
    pub tier1_total_tool_budget_ms: u64,
    pub tier1_max_tool_rounds: usize,
    pub summary_enabled: bool,
}

impl Default for ExecutionRuntimeConfig {
    fn default() -> Self {
        Self {
            tools_enabled: true,
            escalation: ModelEscalationConfig::disabled(),
            delegation: BackendDelegationConfig::default(),
            acp: AcpSessionConfig::default(),
            tier1_single_tool_budget_ms: MAX_TIER1_SINGLE_TOOL_BUDGET_MS,
            tier1_total_tool_budget_ms: MAX_TIER1_TOTAL_TOOL_BUDGET_MS,
            tier1_max_tool_rounds: MAX_TIER1_TOOL_ROUNDS,
            summary_enabled: false,
        }
    }
}

impl ExecutionRuntimeConfig {
    /// Adjusts default Tier 1 tool budgets downward ONLY when an explicit shorter
    /// `escalation.first_clause_timeout_ms` is supplied by CLI/test harness, preserving
    /// `tier1_total_tool_budget_ms < escalation.first_clause_timeout_ms`.
    pub fn with_consistent_tier1_budgets(mut self) -> Self {
        let max_allowed = self
            .escalation
            .first_clause_timeout_ms
            .saturating_sub(1)
            .clamp(1, MAX_TIER1_TOTAL_TOOL_BUDGET_MS);
        if self.tier1_total_tool_budget_ms > max_allowed {
            self.tier1_total_tool_budget_ms = max_allowed;
        }
        if self.tier1_single_tool_budget_ms > self.tier1_total_tool_budget_ms {
            self.tier1_single_tool_budget_ms = self.tier1_total_tool_budget_ms;
        }
        self
    }

    /// Explicitly validates `ADR-0025` latency budget invariants at construction time:
    /// `tier1_total_tool_budget_ms (<= 4_500) < escalation.first_clause_timeout_ms`.
    pub fn validate(&self) -> Result<()> {
        if self.tier1_single_tool_budget_ms == 0
            || self.tier1_single_tool_budget_ms > MAX_TIER1_SINGLE_TOOL_BUDGET_MS
        {
            return Err(DuplexError::Protocol(format!(
                "invalid tier1_single_tool_budget_ms {}: expected 1..={}",
                self.tier1_single_tool_budget_ms, MAX_TIER1_SINGLE_TOOL_BUDGET_MS
            )));
        }
        if self.tier1_total_tool_budget_ms == 0
            || self.tier1_total_tool_budget_ms > MAX_TIER1_TOTAL_TOOL_BUDGET_MS
        {
            return Err(DuplexError::Protocol(format!(
                "invalid tier1_total_tool_budget_ms {}: expected 1..={}",
                self.tier1_total_tool_budget_ms, MAX_TIER1_TOTAL_TOOL_BUDGET_MS
            )));
        }
        if self.tier1_single_tool_budget_ms > self.tier1_total_tool_budget_ms {
            return Err(DuplexError::Protocol(format!(
                "invalid tier1_single_tool_budget_ms {} > tier1_total_tool_budget_ms {}",
                self.tier1_single_tool_budget_ms, self.tier1_total_tool_budget_ms
            )));
        }
        if self.tier1_max_tool_rounds == 0 || self.tier1_max_tool_rounds > MAX_TIER1_TOOL_ROUNDS {
            return Err(DuplexError::Protocol(format!(
                "invalid tier1_max_tool_rounds {}: expected 1..={}",
                self.tier1_max_tool_rounds, MAX_TIER1_TOOL_ROUNDS
            )));
        }
        if self.tier1_total_tool_budget_ms >= self.escalation.first_clause_timeout_ms {
            return Err(DuplexError::Protocol(format!(
                "invariant violation: tier1_total_tool_budget_ms ({}) must be strictly < escalation.first_clause_timeout_ms ({})",
                self.tier1_total_tool_budget_ms, self.escalation.first_clause_timeout_ms
            )));
        }
        Ok(())
    }
}

/// Read-only observability & health snapshot returned by [`ExecutionRuntime::snapshot`].
#[derive(Clone, Debug)]
pub struct ExecutionRuntimeSnapshot {
    pub bound_ws_epoch: u64,
    pub tools_enabled: bool,
    pub tool_routing_mode: ToolRoutingMode,
    pub tool_router_enabled: bool,
    pub escalation_enabled: bool,
    pub escalation_model: String,
    pub escalation_max_chars: usize,
    pub escalation_filler_enabled: bool,
    pub escalation_filler_grace_ms: u64,
    pub escalation_first_clause_ms: u64,
    pub escalation_total_ms: u64,
    pub tier1_single_tool_budget_ms: u64,
    pub tier1_total_tool_budget_ms: u64,
    pub tier1_max_tool_rounds: usize,
    pub background_delegation_enabled: bool,
    pub acp_enabled: bool,
    pub acp_mode: String,
    pub summary_enabled: bool,
    pub max_concurrent_background: usize,
    pub active_foreground_jobs: usize,
    pub active_background_jobs: usize,
    pub pending_permissions: usize,
    pub stored_artifacts: usize,
    pub tool_specs: Vec<ToolSpec>,
    pub harness_fingerprint: String,
}

/// Stream of [`ExecEvent`]s delivered to the currently bound session (`TurnSessionShell`).
pub struct ExecEventStream {
    ws_epoch: u64,
    rx: tokio_mpsc::UnboundedReceiver<ExecEvent>,
}

impl ExecEventStream {
    pub fn ws_epoch(&self) -> u64 {
        self.ws_epoch
    }

    pub async fn recv(&mut self) -> Option<ExecEvent> {
        self.rx.recv().await
    }

    pub fn try_recv(&mut self) -> std::result::Result<ExecEvent, tokio_mpsc::error::TryRecvError> {
        self.rx.try_recv()
    }
}

/// Builder for [`ExecutionRuntime`] used by `serve-p1a` and deterministic zero-network tests.
pub struct ExecutionRuntimeBuilder {
    config: ExecutionRuntimeConfig,
    harness: Arc<ExecutionHarness>,
    registry: Arc<ToolRegistry>,
    tool_router: Option<Arc<dyn ToolRouter>>,
    escalation_provider: Option<Arc<dyn EscalationStreamProvider>>,
    summary_coordinator: Option<Arc<SessionSummaryCoordinator>>,
    llm_port: Option<Arc<dyn LlmTransportPort>>,
    acp_port: Option<Arc<dyn AcpTransportPort>>,
}

impl Default for ExecutionRuntimeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecutionRuntimeBuilder {
    pub fn new() -> Self {
        Self {
            config: ExecutionRuntimeConfig::default(),
            harness: ExecutionHarness::shared_default(),
            registry: Arc::new(ToolRegistry::with_builtins()),
            tool_router: None,
            escalation_provider: None,
            summary_coordinator: None,
            llm_port: None,
            acp_port: None,
        }
    }

    pub fn config(mut self, config: ExecutionRuntimeConfig) -> Self {
        self.config = config;
        self
    }

    pub fn harness(mut self, harness: Arc<ExecutionHarness>) -> Self {
        self.harness = harness;
        self
    }

    pub fn registry(mut self, registry: Arc<ToolRegistry>) -> Self {
        self.registry = registry;
        self
    }

    pub fn tool_router(mut self, router: Arc<dyn ToolRouter>) -> Self {
        self.tool_router = Some(router);
        self
    }

    pub fn escalation_provider(mut self, provider: Arc<dyn EscalationStreamProvider>) -> Self {
        self.escalation_provider = Some(provider);
        self
    }

    pub fn summary_coordinator(mut self, coordinator: Arc<SessionSummaryCoordinator>) -> Self {
        self.summary_coordinator = Some(coordinator);
        self
    }

    pub fn llm_transport(mut self, port: Arc<dyn LlmTransportPort>) -> Self {
        self.llm_port = Some(port);
        self
    }

    pub fn acp_transport(mut self, port: Arc<dyn AcpTransportPort>) -> Self {
        self.acp_port = Some(port);
        self
    }

    pub fn build(self) -> Result<ExecutionRuntime> {
        self.config.validate()?;
        let harness_cell = Arc::new(RwLock::new(Arc::clone(&self.harness)));
        let tool_router: Arc<dyn ToolRouter> = self.tool_router.unwrap_or_else(|| {
            Arc::new(SystemOneToolRouter::with_harness(
                ToolRouterConfig::disabled(),
                Arc::clone(&self.harness),
            ))
        });
        let escalation_provider: Arc<dyn EscalationStreamProvider> =
            self.escalation_provider.unwrap_or_else(|| {
                Arc::new(MagpieSseEscalationProvider::with_harness(
                    self.config.escalation.clone(),
                    Arc::clone(&self.harness),
                ))
            });
        let summary_coordinator = self.summary_coordinator.unwrap_or_else(|| {
            if self.config.summary_enabled {
                Arc::new(SessionSummaryCoordinator::with_harness(
                    Some(self.config.delegation.clone()),
                    Arc::clone(&self.harness),
                ))
            } else {
                Arc::new(SessionSummaryCoordinator::disabled())
            }
        });

        let tools: Arc<dyn ToolProvider> = Arc::new(RegistryToolProvider::new(self.registry));
        let artifacts = Arc::new(ArtifactStore::default());
        let permissions = Arc::new(PermissionBroker::default());

        // Wire production HTTP LLM transport for Tier 2A when not explicitly overridden and
        // delegation base_url/model are configured (leaving Tier 1 streaming SSE untouched unless
        // an explicit tools-capable LlmTransportPort is provided).
        let bg_llm_port: Option<Arc<dyn LlmTransportPort>> = self.llm_port.clone().or_else(|| {
            let d = &self.config.delegation;
            (!d.base_url.trim().is_empty()
                && !d.model.trim().is_empty()
                && !d.model.trim().eq_ignore_ascii_case("off"))
            .then(|| {
                Arc::new(HttpLlmTransportAdapter::new(
                    d.base_url.clone(),
                    d.api_key.clone(),
                )) as Arc<dyn LlmTransportPort>
            })
        });
        let acp_port: Option<Arc<dyn AcpTransportPort>> = self.acp_port.or_else(|| {
            self.config
                .acp
                .is_enabled()
                .then(|| Arc::new(StdioAcpTransportAdapter::default()) as Arc<dyn AcpTransportPort>)
        });

        let background = Arc::new(BackgroundExecutor::new(
            self.config.delegation.clone(),
            self.config.acp.clone(),
            Arc::clone(&harness_cell),
            Arc::clone(&tools),
            bg_llm_port,
            acp_port,
            Arc::clone(&artifacts),
            Arc::clone(&permissions),
        ));
        let foreground = Arc::new(ForegroundRunner::new(
            self.config.tier1_single_tool_budget_ms,
            self.config.tier1_total_tool_budget_ms,
            self.config.tier1_max_tool_rounds,
            self.config.escalation.model.clone(),
            Arc::clone(&harness_cell),
            Arc::clone(&tools),
            Arc::clone(&escalation_provider),
            self.llm_port,
            Arc::clone(&artifacts),
            Arc::clone(&background),
        ));

        Ok(ExecutionRuntime {
            config: self.config,
            harness: harness_cell,
            tools,
            tool_router,
            escalation_provider,
            summary_coordinator,
            artifacts,
            permissions,
            foreground,
            background,
            bound_ws_epoch: AtomicU64::new(0),
            event_tx: Mutex::new(None),
        })
    }
}

/// Unified 4-tier `Execution runtime` exposing strictly 3 public runtime methods:
/// [`Self::bind_session`], [`Self::dispatch`], and [`Self::snapshot`].
pub struct ExecutionRuntime {
    config: ExecutionRuntimeConfig,
    harness: Arc<RwLock<Arc<ExecutionHarness>>>,
    tools: Arc<dyn ToolProvider>,
    tool_router: Arc<dyn ToolRouter>,
    escalation_provider: Arc<dyn EscalationStreamProvider>,
    summary_coordinator: Arc<SessionSummaryCoordinator>,
    artifacts: Arc<ArtifactStore>,
    permissions: Arc<PermissionBroker>,
    foreground: Arc<ForegroundRunner>,
    background: Arc<BackgroundExecutor>,
    bound_ws_epoch: AtomicU64,
    event_tx: Mutex<Option<tokio_mpsc::UnboundedSender<ExecEvent>>>,
}

impl Default for ExecutionRuntime {
    fn default() -> Self {
        Self::builder()
            .build()
            .expect("default ExecutionRuntimeConfig must satisfy invariants")
    }
}

impl ExecutionRuntime {
    /// Returns a builder for constructing an [`ExecutionRuntime`].
    pub fn builder() -> ExecutionRuntimeBuilder {
        ExecutionRuntimeBuilder::new()
    }

    /// Entry point 1: Binds an active session (`ws_epoch`) to this `ExecutionRuntime`, cancelling
    /// any leftover foreground/background tasks from superseded sessions and returning a fresh
    /// [`ExecEventStream`].
    pub fn bind_session(&self, ws_epoch: u64) -> ExecEventStream {
        self.foreground.cancel_all();
        self.background.cancel_all();
        self.artifacts.clear();
        self.bound_ws_epoch.store(ws_epoch, Ordering::Release);
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        if let Ok(mut guard) = self.event_tx.lock() {
            *guard = Some(tx);
        }
        ExecEventStream { ws_epoch, rx }
    }

    /// Entry point 2: Dispatches one symmetric [`ExecCommand`] into the unified runtime.
    pub fn dispatch(&self, cmd: ExecCommand) -> std::result::Result<(), ExecReject> {
        match cmd {
            ExecCommand::ReloadHarness { harness } => {
                if let Ok(mut g) = self.harness.write() {
                    *g = Arc::clone(&harness);
                }
                self.tool_router.update_harness(Arc::clone(&harness));
                self.escalation_provider
                    .update_harness(Arc::clone(&harness));
                self.summary_coordinator.set_harness(harness);
                Ok(())
            }
            ExecCommand::ResetSummaryEpoch {
                ws_epoch,
                summary_epoch,
            } => {
                self.summary_coordinator
                    .reset_epoch(ws_epoch, summary_epoch);
                Ok(())
            }
            ExecCommand::CancelForegroundEpoch { turn_epoch } => {
                self.foreground.cancel_epoch(turn_epoch);
                Ok(())
            }
            ExecCommand::CancelAllBackground => {
                self.background.cancel_all();
                self.artifacts.clear();
                Ok(())
            }
            ExecCommand::ResolvePermission {
                cap,
                request_id,
                job_id: _,
                approved,
                reason,
            } => {
                let _receipt = cap.consume_into_receipt();
                let _ = self.permissions.resolve(&request_id, approved, reason);
                Ok(())
            }
            ExecCommand::RouteTurn {
                route_id,
                turn_epoch,
                req,
            } => {
                let tx = self.current_event_tx()?;
                let router = Arc::clone(&self.tool_router);
                tokio::spawn(async move {
                    let decision = router.route(req).await;
                    let _ = tx.send(ExecEvent::RouteDecided {
                        route_id,
                        turn_epoch,
                        decision,
                    });
                });
                Ok(())
            }
            ExecCommand::Start { cap, job_id, spec } => {
                let tx = match self.current_event_tx() {
                    Ok(tx) => tx,
                    Err(rej) => {
                        let _ = cap.surrender();
                        return Err(rej);
                    }
                };
                let stamp = cap.consume_into_receipt().stamp();
                match spec {
                    JobStartSpec::Tier0Tool { call_id, call, .. } => {
                        self.foreground
                            .spawn_tier0_tool(stamp, job_id, call_id, call, tx);
                    }
                    JobStartSpec::Tier1ForegroundLoop {
                        turn_id,
                        turn_epoch,
                        user_text,
                        context,
                        just_barged_in,
                        session_summary,
                        recent_entries,
                        max_chars,
                        preferred_tool,
                        allow_tools,
                        allow_promotion,
                    } => {
                        self.foreground.spawn_tier1_loop(
                            stamp,
                            job_id,
                            turn_id,
                            turn_epoch,
                            user_text,
                            context,
                            just_barged_in,
                            session_summary,
                            recent_entries,
                            max_chars,
                            preferred_tool,
                            allow_tools,
                            allow_promotion,
                            tx,
                        );
                    }
                    JobStartSpec::Tier2aBackground {
                        call_id,
                        tool_name,
                        is_builtin_delegation,
                        goal,
                        user_text,
                        tool_call_xml,
                        side_effect,
                        arguments,
                        session_summary,
                        recent_entries,
                        initial_observations,
                        initial_artifacts,
                    } => {
                        let res = self.background.spawn_tier2a(
                            job_id.clone(),
                            0,
                            tool_name.clone(),
                            is_builtin_delegation,
                            goal,
                            user_text.clone(),
                            arguments,
                            session_summary,
                            recent_entries,
                            initial_observations,
                            initial_artifacts,
                            tx.clone(),
                        );
                        let _ = tx.send(ExecEvent::BackgroundSubmitted {
                            receipt_stamp: stamp,
                            job_id,
                            call_id,
                            tool_name,
                            side_effect,
                            user_text,
                            tool_call_xml,
                            result: res,
                        });
                    }
                    JobStartSpec::Tier2bAcp {
                        call_id,
                        goal,
                        user_text,
                        initial_observations,
                        initial_artifacts,
                    } => {
                        let tool_call_xml = {
                            let mut args = std::collections::BTreeMap::new();
                            args.insert(
                                "goal".to_string(),
                                if goal.trim().is_empty() {
                                    user_text.clone()
                                } else {
                                    goal.clone()
                                },
                            );
                            crate::tool_router::format_lfm3_tool_call_xml(
                                crate::background_tasks::DELEGATE_ACP_TOOL_NAME,
                                &args,
                            )
                        };
                        let res = self.background.spawn_tier2b_acp(
                            job_id.clone(),
                            0,
                            goal,
                            user_text.clone(),
                            initial_observations,
                            initial_artifacts,
                            tx.clone(),
                        );
                        let _ = tx.send(ExecEvent::BackgroundSubmitted {
                            receipt_stamp: stamp,
                            job_id,
                            call_id,
                            tool_name: "tier2b_acp".to_string(),
                            side_effect: crate::p1a_protocol::ToolSideEffect::ReadOnly,
                            user_text,
                            tool_call_xml,
                            result: res,
                        });
                    }
                }
                Ok(())
            }
            ExecCommand::Promote {
                job_id,
                target_tier,
                reason,
            } => {
                // Explicit promotion command cancels foreground handle if still active; promotion
                // initiated organically by Tier 1 already transitions directly in `ForegroundRunner`.
                let _ = self.foreground.cancel_job(&job_id);
                let _ = (target_tier, reason);
                Ok(())
            }
            ExecCommand::Cancel {
                job_id,
                call_id,
                turn_epoch,
                user_text,
                tool_call_xml,
                reason,
            } => {
                if let Some(ref jid) = job_id
                    && self.foreground.cancel_job(jid)
                {
                    return Ok(());
                }
                let is_background_cancel = call_id.is_some()
                    || reason == "user_cancel_task"
                    || reason == "tool_cancel_background_task";
                if !is_background_cancel {
                    return Ok(());
                }
                let cancelled_event = self.background.cancel_job(job_id.as_ref());
                if let Ok(tx) = self.current_event_tx() {
                    let _ = tx.send(ExecEvent::BackgroundCancelled {
                        job_id,
                        call_id,
                        turn_epoch,
                        user_text,
                        tool_call_xml,
                        cancelled_event,
                    });
                }
                Ok(())
            }
            ExecCommand::ComputeSummary {
                ws_epoch,
                summary_epoch,
                job,
            } => {
                if self.summary_coordinator.is_in_flight() {
                    return Ok(());
                }
                let tx = self.current_event_tx()?;
                let evicted_count = job.evicted_entries.len();
                let pending_tokens = job.pending_tokens;
                let _ = self.summary_coordinator.maybe_spawn_http(
                    ws_epoch,
                    summary_epoch,
                    job,
                    move |epoch, up_to_seq, res| async move {
                        let _ = tx.send(ExecEvent::SummaryComputed {
                            summary_epoch: epoch,
                            up_to_seq,
                            evicted_count,
                            pending_tokens,
                            result: res.map_err(|e| e.to_string()),
                        });
                    },
                );
                Ok(())
            }
        }
    }

    /// Entry point 3: Read-only observability & health snapshot (zero external adapter leaks).
    pub fn snapshot(&self) -> ExecutionRuntimeSnapshot {
        let esc_cfg = self.escalation_provider.config().clone();
        let bg_cfg = self.background.config();
        let background_delegation_enabled = !bg_cfg.base_url.trim().is_empty()
            && !bg_cfg.model.trim().is_empty()
            && !bg_cfg.model.trim().eq_ignore_ascii_case("off");
        let harness_fingerprint = self
            .harness
            .read()
            .map(|g| g.fingerprint().to_string())
            .unwrap_or_default();

        ExecutionRuntimeSnapshot {
            bound_ws_epoch: self.bound_ws_epoch.load(Ordering::Acquire),
            tools_enabled: self.config.tools_enabled,
            tool_routing_mode: self.tool_router.routing_mode(),
            tool_router_enabled: self.config.tools_enabled && self.tool_router.is_enabled(),
            escalation_enabled: self.escalation_provider.is_enabled(),
            escalation_model: esc_cfg.model,
            escalation_max_chars: esc_cfg.max_chars,
            escalation_filler_enabled: esc_cfg.filler_enabled,
            escalation_filler_grace_ms: esc_cfg.filler_grace_ms,
            escalation_first_clause_ms: esc_cfg.first_clause_timeout_ms,
            escalation_total_ms: esc_cfg.total_timeout_ms,
            tier1_single_tool_budget_ms: self.config.tier1_single_tool_budget_ms,
            tier1_total_tool_budget_ms: self.config.tier1_total_tool_budget_ms,
            tier1_max_tool_rounds: self.config.tier1_max_tool_rounds,
            background_delegation_enabled,
            acp_enabled: self.background.acp_enabled(),
            acp_mode: self.background.acp_mode().as_str().to_string(),
            summary_enabled: self.summary_coordinator.is_enabled(),
            max_concurrent_background: bg_cfg
                .max_concurrent
                .max(1)
                .min(MAX_CONCURRENT_BACKGROUND_TASKS.max(bg_cfg.max_concurrent)),
            active_foreground_jobs: self.foreground.active_count(),
            active_background_jobs: self.background.running_count(),
            pending_permissions: self.permissions.pending_count(),
            stored_artifacts: self.artifacts.len(),
            tool_specs: self.tools.specs_for_front_model(),
            harness_fingerprint,
        }
    }

    /// Optional startup prewarm for the resident Tier 2B ACP worker (called inside
    /// `bootstrap_p1a_runtime` when `--acp-prewarm` is enabled; kept `pub(crate)` to preserve the
    /// 3-method public `ExecutionRuntime` contract per `ADR-0025`).
    pub(crate) async fn prewarm_acp(&self) -> Result<()> {
        self.background.prewarm_acp().await
    }

    fn current_event_tx(
        &self,
    ) -> std::result::Result<tokio_mpsc::UnboundedSender<ExecEvent>, ExecReject> {
        self.event_tx
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .ok_or(ExecReject::NoBoundSession)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn prewarm_acp_warms_resident_child_for_reuse_and_enforces_timeout() {
        // Part A: prewarm_acp spawns resident child and returns it to pool; first real session
        // reuses the exact same PID without respawning!
        let pid_file = std::env::temp_dir().join(format!(
            "omni_rs_prewarm_acp_pid_{}.txt",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&pid_file);
        let stub = format!(
            r#"
import json, os, sys
pid = os.getpid()
with open({:?}, "a", encoding="utf-8") as fh:
    fh.write(f"{{pid}}\n")
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    m = msg.get("method")
    mid = msg.get("id")
    if m == "initialize":
        print(json.dumps({{"jsonrpc":"2.0","id":mid,"result":{{"protocolVersion":1}}}}), flush=True)
    elif m == "session/new":
        print(json.dumps({{"jsonrpc":"2.0","id":mid,"result":{{"sessionId":"s1"}}}}), flush=True)
    elif m == "session/prompt":
        print(json.dumps({{"jsonrpc":"2.0","id":mid,"result":{{"summary":f"OK pid={{pid}}"}}}}), flush=True)
"#,
            pid_file.to_string_lossy()
        );

        let rt = ExecutionRuntime::builder()
            .config(ExecutionRuntimeConfig {
                acp: AcpConfig {
                    command: "python3".into(),
                    args: vec!["-u".into(), "-c".into(), stub],
                    cwd: None,
                    timeout: Duration::from_secs(10),
                    persistent: true,
                },
                ..ExecutionRuntimeConfig::default()
            })
            .build()
            .expect("build runtime");

        rt.prewarm_acp().await.expect("prewarm succeeds");
        let prewarm_pids: Vec<String> = std::fs::read_to_string(&pid_file)
            .expect("pid file written by prewarm")
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(
            prewarm_pids.len(),
            1,
            "prewarm must spawn exactly 1 resident child"
        );

        // Second prewarm_acp reuses the identical resident PID (zero cold respawn).
        rt.prewarm_acp().await.expect("second prewarm reuses child");
        let after_second: Vec<String> = std::fs::read_to_string(&pid_file)
            .expect("pid file readable")
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(
            after_second, prewarm_pids,
            "resident child must be reused across prewarm calls without respawning"
        );
        let _ = std::fs::remove_file(&pid_file);

        // Part B: hanging initialize times out cleanly with descriptive error.
        let rt_hang = ExecutionRuntime::builder()
            .config(ExecutionRuntimeConfig {
                acp: AcpConfig {
                    command: "python3".into(),
                    args: vec![
                        "-u".into(),
                        "-c".into(),
                        "import time; time.sleep(30)".into(),
                    ],
                    cwd: None,
                    timeout: Duration::from_millis(250),
                    persistent: true,
                },
                ..ExecutionRuntimeConfig::default()
            })
            .build()
            .expect("build hanging runtime");
        let err = rt_hang
            .prewarm_acp()
            .await
            .expect_err("hanging prewarm must time out");
        assert!(
            err.to_string().contains("timed out"),
            "unexpected timeout error: {err}"
        );
    }

    #[test]
    fn acp_mode_derivation_matches_acp_vl_worker_cli_contract() {
        // 1. Disabled command => "off"
        let off_cfg = AcpConfig::default();
        assert!(!off_cfg.is_enabled());
        assert_eq!(off_cfg.acp_mode(), ports::AcpMode::Off);
        assert_eq!(off_cfg.acp_mode().as_str(), "off");

        let off_with_flag = AcpConfig {
            command: "   ".into(),
            args: vec!["--execute-live".into()],
            ..AcpConfig::default()
        };
        assert_eq!(off_with_flag.acp_mode(), ports::AcpMode::Off);

        // 2. Enabled with no mode flags => "dry_run" (acp_vl_worker.py default)
        let default_enabled = AcpConfig {
            command: "python3".into(),
            args: vec!["experiments/lfm3_duplex/acp_vl_worker.py".into()],
            ..AcpConfig::default()
        };
        assert_eq!(default_enabled.acp_mode(), ports::AcpMode::DryRun);
        assert_eq!(default_enabled.acp_mode().as_str(), "dry_run");

        // 3. Enabled with explicit --dry-run => "dry_run"
        let explicit_dry = AcpConfig {
            command: "python3".into(),
            args: vec![
                "experiments/lfm3_duplex/acp_vl_worker.py".into(),
                "--dry-run".into(),
            ],
            ..AcpConfig::default()
        };
        assert_eq!(explicit_dry.acp_mode(), ports::AcpMode::DryRun);

        // 4. Enabled with explicit --execute-live => "live"
        let explicit_live = AcpConfig {
            command: "python3".into(),
            args: vec![
                "experiments/lfm3_duplex/acp_vl_worker.py".into(),
                "--execute-live".into(),
            ],
            ..AcpConfig::default()
        };
        assert_eq!(explicit_live.acp_mode(), ports::AcpMode::Live);
        assert_eq!(explicit_live.acp_mode().as_str(), "live");

        // 5. Conflicting --dry-run + --execute-live => fail-safe "dry_run"
        let conflicting = AcpConfig {
            command: "python3".into(),
            args: vec!["--dry-run".into(), "--execute-live".into()],
            ..AcpConfig::default()
        };
        assert_eq!(conflicting.acp_mode(), ports::AcpMode::DryRun);

        // 6. ExecutionRuntimeSnapshot propagates acp_enabled + acp_mode end-to-end.
        let rt_live = ExecutionRuntime::builder()
            .config(ExecutionRuntimeConfig {
                acp: explicit_live,
                ..ExecutionRuntimeConfig::default()
            })
            .build()
            .expect("build live runtime");
        let snap_live = rt_live.snapshot();
        assert!(snap_live.acp_enabled);
        assert_eq!(snap_live.acp_mode, "live");

        let rt_dry = ExecutionRuntime::builder()
            .config(ExecutionRuntimeConfig {
                acp: default_enabled,
                ..ExecutionRuntimeConfig::default()
            })
            .build()
            .expect("build dry runtime");
        let snap_dry = rt_dry.snapshot();
        assert!(snap_dry.acp_enabled);
        assert_eq!(snap_dry.acp_mode, "dry_run");

        let rt_off = ExecutionRuntime::builder()
            .build()
            .expect("build off runtime");
        let snap_off = rt_off.snapshot();
        assert!(!snap_off.acp_enabled);
        assert_eq!(snap_off.acp_mode, "off");
    }
}
