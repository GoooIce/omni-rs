//! Single-owner async `DuplexSessionHost` actor and unified `tokio::select!` transport pump
//! (`ADR-0025 #03`).
//!
//! Eliminates `Mutex<HostSlot>`, `HostSlot::Transitioning`, `TokioRwLock` reload gates,
//! overlapping `ActiveHost` sessions, and duplicated WebSocket / CoreAudio event loops:
//! - One async actor task exclusively owns `DuplexHost<IdleHost | ActiveHost, P>` on its own
//!   task stack, advancing the compile-time 2-state Typestate by value (zero locks, zero
//!   `Transitioning` placeholder, zero lock-order races).
//! - External callers communicate exclusively through [`DuplexSessionHostHandle`] via a single
//!   command channel carrying strictly 4 command classes:
//!   1. `attach_session(transport, session_meta)` — activates a new session; if a session is
//!      currently active, atomically supersedes and closes it back to `IdleHost` before entering
//!      the new `ActiveHost`;
//!   2. `reload_harness(new_harness)` — strictly idle-only; commits atomically via
//!      `DuplexHost<IdleHost>::begin_harness_reload` + `SessionAction::ReloadHarness` + single
//!      `ExecCommand::ReloadHarness`, or deterministically returns [`HostReloadError::HostBusy`]
//!      while `ActiveHost`;
//!   3. `health_snapshot()` — atomic, lock-free view of host lifecycle state, `ws_epoch`,
//!      `reload_count`, [`ExecutionRuntimeSnapshot`], worker stats, and single-source
//!      `pending_announcements` directly from the active `TurnSessionShell`;
//!   4. `shutdown()` — gracefully cancels any active session, notifies `ExecutionRuntime` to
//!      cancel foreground/background work, and returns `DuplexHost<IdleHost, P>`.
//! - One shared `tokio::select!` transport pump drives the 3-entry-point [`DuplexAudioTransport`]
//!   seam identically for `WebSocketBrowserAdapter`, `MacOsCoreAudioVpioAdapter`, and
//!   `InMemoryChannelTransportAdapter`.

use std::{
    path::PathBuf,
    sync::Arc,
    task::{Context, Poll, Waker},
    time::Instant,
};

use serde::Deserialize;
use serde_json::Value;
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

use crate::{
    audio_transport::{DownlinkPacket, DuplexAudioTransport, UplinkPacket},
    error::{DuplexError, Result},
    execution::{ExecutionRuntime, ExecutionRuntimeSnapshot},
    execution_harness::ExecutionHarness,
    live_session::LiveSessionRuntimeStats,
    p1a_event_log::{EventLogger, FlywheelAudioRecorder},
    p1a_protocol::{P1aHealthResponse, P1aServerMessage},
    p1a_server::{P1aHostServices, P1aServerMetadata},
    p1a_turn_orchestrator::{TurnSessionShell, TurnSessionShellDeps, dispatch_shell_egress_batch},
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, CHUNK_MS},
    spoken_surface::FillerAudioCache,
    tool_router::{
        ToolRoutingMode, compact_post_arbitrate_tool_defs_with_harness,
        request_tool_chat_template_def_with_harness,
    },
    tool_runtime::ToolSpec,
    turn_core::{
        ActiveHost, DuplexHost, ExecCommand, HostHarnessSnapshot, IdleHost, MediaSlab,
        SessionAction, SessionOutcome, SessionPort, TurnEpoch, TurnPolicyHook,
    },
    voice_mem_hook::RuntimePolicyHook,
};

/// Lifecycle phase of the single-owner [`DuplexSessionHost`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostLifecycleState {
    Idle,
    Active,
}

/// Transport-neutral session metadata attached alongside a [`DuplexAudioTransport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionAttachMeta {
    pub transport_label: String,
    pub log_audio_flow: bool,
}

impl SessionAttachMeta {
    pub fn websocket() -> Self {
        Self {
            transport_label: "serve-p1a".to_string(),
            log_audio_flow: false,
        }
    }

    pub fn live_native() -> Self {
        Self {
            transport_label: "live-native".to_string(),
            log_audio_flow: true,
        }
    }

    pub fn in_memory(label: impl Into<String>) -> Self {
        Self {
            transport_label: label.into(),
            log_audio_flow: false,
        }
    }
}

impl Default for SessionAttachMeta {
    fn default() -> Self {
        Self::in_memory("in-memory")
    }
}

/// Structured session summary returned when a duplex session exits or is superseded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveNativeSessionReport {
    pub ws_epoch: u64,
    pub exit_reason: String,
    pub chunks_received: u64,
    pub uplink_dropped_chunks_total: u64,
    pub turn_epoch: u64,
    pub last_turn_id: u64,
    pub flushes_executed: u64,
    pub policy_voice_mem_enabled: bool,
}

/// Handle returned by [`DuplexSessionHostHandle::attach_session`] for observing session
/// generation and awaiting its completion report.
pub struct AttachedSession {
    ws_epoch: u64,
    completion: oneshot::Receiver<Result<LiveNativeSessionReport>>,
}

impl AttachedSession {
    pub fn ws_epoch(&self) -> u64 {
        self.ws_epoch
    }

    pub fn into_completion(self) -> oneshot::Receiver<Result<LiveNativeSessionReport>> {
        self.completion
    }

    pub async fn wait(self) -> Result<LiveNativeSessionReport> {
        self.completion
            .await
            .map_err(|_| DuplexError::Protocol("duplex session completion channel closed".into()))?
    }
}

/// Atomic, consistent health snapshot read directly from the single-owner host actor.
#[derive(Clone, Debug)]
pub struct HostHealthSnapshot {
    pub state: HostLifecycleState,
    pub ws_epoch: u64,
    pub active_connections: usize,
    pub harness: HostHarnessSnapshot,
    pub exec: ExecutionRuntimeSnapshot,
    pub session_stats: LiveSessionRuntimeStats,
    pub pending_announcements: usize,
    pub log_file: Option<String>,
    pub mcp_server_count: usize,
    pub vocoder_backend: &'static str,
    pub vocoder_degraded: bool,
}

impl HostHealthSnapshot {
    /// Projects the atomic host snapshot into the canonical HTTP `GET /api/health` wire schema.
    pub fn to_health_response(&self, meta: &P1aServerMetadata) -> P1aHealthResponse {
        let spec = &meta.run_spec;
        let h = &self.harness;
        P1aHealthResponse {
            ok: true,
            protocol: "p1a_continuous".into(),
            model: meta.model_name.clone(),
            gates: meta.gates_name.clone(),
            backend: spec.resolved_backend_label().into(),
            precision: spec.precision.as_str().into(),
            loop_depth: meta.loop_depth,
            barge_enc_dim: meta.barge_enc_dim,
            audio_in_sample_rate: AUDIO_IN_SAMPLE_RATE,
            audio_out_sample_rate: AUDIO_OUT_SAMPLE_RATE,
            chunk_ms: CHUNK_MS,
            audio_temperature: spec.audio_temperature,
            audio_rep_penalty: spec.audio_rep_penalty,
            audio_rep_window: spec.audio_rep_window,
            text_rep_penalty: spec.text_rep_penalty,
            first_clause_max_chars: h.first_clause_max_chars,
            clause_max_chars: h.clause_max_chars,
            speak_mode: spec.speak_mode.as_str().into(),
            live_mic_conditioner: meta.live_mic_conditioner_enabled,
            tau_speak: meta.tau_speak,
            tau_bc: meta.tau_bc,
            tau_barge: meta.tau_barge,
            ws_path: "/ws".into(),
            active_connections: self.active_connections,
            session_state: self.session_stats.session_state.as_str().into(),
            completed_turns: self.session_stats.completed_turns,
            echo_suppressed_total: self.session_stats.echo_suppressed_total,
            barge_in_total: self.session_stats.barge_in_total,
            log_file: self.log_file.clone(),
            tools_enabled: meta.tools_enabled,
            tool_count: meta.tool_count,
            mcp_server_count: self.mcp_server_count,
            background_tasks_running: self.exec.active_background_jobs,
            pending_announcements: self.pending_announcements,
            tool_router_enabled: self.exec.tool_router_enabled,
            tool_routing_mode: self.exec.tool_routing_mode.as_str().into(),
            escalation_enabled: self.exec.escalation_enabled,
            escalation_model: self.exec.escalation_model.clone(),
            acp_enabled: self.exec.acp_enabled,
            acp_mode: self.exec.acp_mode.clone(),
            harness_fingerprint: h.harness.fingerprint().to_string(),
            harness_name: h.harness.name().to_string(),
            harness_schema_version: h.harness.schema_version(),
            harness_profile: h.harness_profile.as_ref().map(|p| p.display().to_string()),
            harness_reload_count: h.reload_count,
            harness_last_reload_status: h.last_reload_status.clone(),
            harness_last_reload_error: h.last_reload_error.clone(),
            vocoder_backend: self.vocoder_backend.into(),
            vocoder_degraded: self.vocoder_degraded,
        }
    }
}

/// Successful idle-only [`ExecutionHarness`] hot-reload report.
#[derive(Clone, Debug)]
pub struct HarnessReloadReport {
    pub snapshot: HostHarnessSnapshot,
    pub prefix_revision: u64,
    pub backchannel_clip_count: usize,
    pub tool_filler_count: usize,
    pub thinking_filler_count: usize,
}

/// Structured error returned by [`DuplexSessionHostHandle::reload_harness`].
#[derive(Clone, Debug)]
pub enum HostReloadError {
    /// Deterministic rejection when a duplex session is currently active (maps to HTTP 409).
    HostBusy {
        active_connections: usize,
        message: String,
        snapshot: Box<HostHarnessSnapshot>,
    },
    /// Invalid reload request JSON, conflicting paths, or invalid harness profile (maps to HTTP 400).
    BadRequest {
        message: String,
        snapshot: Box<HostHarnessSnapshot>,
    },
    /// Worker reload / prewarm error with full rollback to prior harness (maps to HTTP 500).
    WorkerFailed {
        message: String,
        snapshot: Box<HostHarnessSnapshot>,
    },
    /// Host actor has already shut down.
    HostClosed,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct HarnessReloadHttpRequest {
    path: Option<PathBuf>,
    harness_profile: Option<PathBuf>,
    reset_to_default: bool,
}

enum ReloadHarnessInput {
    Direct {
        harness: Arc<ExecutionHarness>,
        profile: Option<PathBuf>,
    },
    HttpBody(Vec<u8>),
}

/// Strictly 4 command classes accepted by the single-owner [`DuplexSessionHost`] actor.
enum HostCommand {
    AttachSession {
        transport: Box<dyn DuplexAudioTransport>,
        session_meta: SessionAttachMeta,
        reply: oneshot::Sender<Result<AttachedSession>>,
    },
    ReloadHarness {
        input: ReloadHarnessInput,
        reply: oneshot::Sender<std::result::Result<HarnessReloadReport, HostReloadError>>,
    },
    HealthSnapshot {
        reply: oneshot::Sender<HostHealthSnapshot>,
    },
    Shutdown {
        reply: oneshot::Sender<()>,
    },
}

/// Cloneable 4-command handle for communicating with the single-owner [`DuplexSessionHost`] actor.
#[derive(Clone)]
pub struct DuplexSessionHostHandle {
    cmd_tx: tokio_mpsc::UnboundedSender<HostCommand>,
}

impl DuplexSessionHostHandle {
    /// Attaches a new transport session. If the host is currently active, the actor atomically
    /// supersedes and winds down the existing session back to `IdleHost` before activating the
    /// new session.
    pub async fn attach_session(
        &self,
        transport: Box<dyn DuplexAudioTransport>,
        session_meta: SessionAttachMeta,
    ) -> Result<AttachedSession> {
        let (reply, rx) = oneshot::channel();
        self.cmd_tx
            .send(HostCommand::AttachSession {
                transport,
                session_meta,
                reply,
            })
            .map_err(|_| DuplexError::Protocol("duplex session host is closed".into()))?;
        rx.await
            .map_err(|_| DuplexError::Protocol("duplex session host dropped attach reply".into()))?
    }

    /// Performs a strictly idle-only [`ExecutionHarness`] hot reload.
    pub async fn reload_harness(
        &self,
        new_harness: Arc<ExecutionHarness>,
    ) -> std::result::Result<HarnessReloadReport, HostReloadError> {
        self.reload_harness_with_profile(new_harness, None).await
    }

    /// Performs a strictly idle-only [`ExecutionHarness`] hot reload with an optional profile path.
    pub async fn reload_harness_with_profile(
        &self,
        new_harness: Arc<ExecutionHarness>,
        profile: Option<PathBuf>,
    ) -> std::result::Result<HarnessReloadReport, HostReloadError> {
        self.send_reload(ReloadHarnessInput::Direct {
            harness: new_harness,
            profile,
        })
        .await
    }

    /// Handles an HTTP `POST /api/harness/reload` JSON body via the same idle-only actor command.
    pub(crate) async fn reload_harness_from_http_body(
        &self,
        body: Vec<u8>,
    ) -> std::result::Result<HarnessReloadReport, HostReloadError> {
        self.send_reload(ReloadHarnessInput::HttpBody(body)).await
    }

    async fn send_reload(
        &self,
        input: ReloadHarnessInput,
    ) -> std::result::Result<HarnessReloadReport, HostReloadError> {
        let (reply, rx) = oneshot::channel();
        self.cmd_tx
            .send(HostCommand::ReloadHarness { input, reply })
            .map_err(|_| HostReloadError::HostClosed)?;
        rx.await.map_err(|_| HostReloadError::HostClosed)?
    }

    /// Reads an atomic, lock-free snapshot of host lifecycle state, `ExecutionRuntime`, worker
    /// stats, and single-source `pending_announcements`.
    pub async fn health_snapshot(&self) -> Result<HostHealthSnapshot> {
        let (reply, rx) = oneshot::channel();
        self.cmd_tx
            .send(HostCommand::HealthSnapshot { reply })
            .map_err(|_| DuplexError::Protocol("duplex session host is closed".into()))?;
        rx.await
            .map_err(|_| DuplexError::Protocol("duplex session host dropped health reply".into()))
    }

    /// Gracefully cancels any active session, notifies `ExecutionRuntime` to cancel active work,
    /// and terminates the host actor task.
    pub async fn shutdown(&self) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        if self.cmd_tx.send(HostCommand::Shutdown { reply }).is_err() {
            return Ok(());
        }
        let _ = rx.await;
        Ok(())
    }
}

/// Entry point for spawning the single-owner async `DuplexSessionHost` actor.
pub struct DuplexSessionHost;

impl DuplexSessionHost {
    /// Spawns a single-owner host actor using the default [`RuntimePolicyHook`] carried by
    /// `host_services`.
    pub fn spawn(
        meta: P1aServerMetadata,
        session: Arc<dyn SessionPort>,
        exec_runtime: Arc<ExecutionRuntime>,
        host_services: P1aHostServices,
        log_file: Option<PathBuf>,
    ) -> Result<(
        DuplexSessionHostHandle,
        tokio::task::JoinHandle<DuplexHost<IdleHost, RuntimePolicyHook>>,
    )> {
        let host = DuplexHost::with_policy(
            Arc::clone(&host_services.harness),
            &meta.run_spec,
            Arc::clone(&host_services.filler_cache),
            host_services.policy.clone(),
        );
        Self::spawn_with_host(host, meta, session, exec_runtime, host_services, log_file)
    }

    /// Spawns a single-owner host actor taking exclusive ownership of an existing
    /// `DuplexHost<IdleHost, P>`. When [`DuplexSessionHostHandle::shutdown`] finishes, the
    /// returned `JoinHandle` yields the `DuplexHost<IdleHost, P>` back to the caller.
    pub fn spawn_with_host<P>(
        host: DuplexHost<IdleHost, P>,
        meta: P1aServerMetadata,
        session: Arc<dyn SessionPort>,
        exec_runtime: Arc<ExecutionRuntime>,
        host_services: P1aHostServices,
        log_file: Option<PathBuf>,
    ) -> Result<(
        DuplexSessionHostHandle,
        tokio::task::JoinHandle<DuplexHost<IdleHost, P>>,
    )>
    where
        P: TurnPolicyHook + Clone + Send + 'static,
    {
        let event_logger = Arc::new(EventLogger::open_with_harness(
            log_file,
            Arc::clone(host.harness()),
        )?);
        let route_feature_dumper = Arc::new(EventLogger::open(
            host_services.dump_route_features.clone(),
        )?);
        let flywheel_audio = Arc::new(FlywheelAudioRecorder::open(
            host_services.flywheel_audio_dir.clone(),
            host_services.flywheel_audio_max_mb,
        )?);
        let (cmd_tx, cmd_rx) = tokio_mpsc::unbounded_channel();
        let actor = DuplexSessionHostActor {
            started_at: Instant::now(),
            meta,
            session,
            exec_runtime,
            host_services,
            event_logger,
            route_feature_dumper,
            flywheel_audio,
            cmd_rx,
        };
        let join = tokio::spawn(actor.run(host));
        Ok((DuplexSessionHostHandle { cmd_tx }, join))
    }
}

/// Computes front-model chat-template tool definitions consistent with `tools_enabled`,
/// `ToolRoutingMode`, and the active [`ExecutionHarness`].
pub(crate) fn compute_worker_tool_defs_for_harness(
    tools_enabled: bool,
    tool_specs: &[ToolSpec],
    tool_router_enabled: bool,
    routing_mode: ToolRoutingMode,
    harness: &ExecutionHarness,
) -> Vec<Value> {
    let unified_pre_speak_active =
        tool_router_enabled && routing_mode == ToolRoutingMode::UnifiedPreSpeak;
    if !tools_enabled || unified_pre_speak_active {
        Vec::new()
    } else if tool_router_enabled && routing_mode == ToolRoutingMode::TwoStage {
        vec![request_tool_chat_template_def_with_harness(harness)]
    } else if tool_router_enabled {
        compact_post_arbitrate_tool_defs_with_harness(tool_specs, harness)
    } else {
        tool_specs
            .iter()
            .map(ToolSpec::to_chat_template_json)
            .collect()
    }
}

/// Builds the canonical `ready` control message emitted at session activation.
pub(crate) fn build_ready_message(
    meta: &P1aServerMetadata,
    active_audio_temperature: f32,
    session_epoch: u64,
) -> P1aServerMessage {
    P1aServerMessage::Ready {
        protocol: "p1a_continuous".into(),
        model: meta.model_name.clone(),
        gates: meta.gates_name.clone(),
        backend: meta.run_spec.resolved_backend_label().into(),
        precision: meta.run_spec.precision.as_str().into(),
        audio_in_hz: AUDIO_IN_SAMPLE_RATE,
        audio_out_hz: AUDIO_OUT_SAMPLE_RATE,
        chunk_ms: CHUNK_MS,
        in_samples_per_chunk: AUDIO_IN_SAMPLES_PER_CHUNK,
        audio_temperature: active_audio_temperature,
        speak_mode: meta.run_spec.speak_mode.as_str().into(),
        live_mic_conditioner: meta.live_mic_conditioner_enabled,
        tau_speak: meta.tau_speak,
        tau_bc: meta.tau_bc,
        tau_barge: meta.tau_barge,
        session_epoch,
    }
}

/// One-slot non-blocking peek adapter over the strictly 3-method [`DuplexAudioTransport`] seam.
///
/// Gives the unified transport pump exact `inbound_queue_empty` visibility across
/// `WebSocketBrowserAdapter`, `MacOsCoreAudioVpioAdapter`, and `InMemoryChannelTransportAdapter`
/// without adding a 4th method to `DuplexAudioTransport`.
struct PeekableTransport {
    inner: Box<dyn DuplexAudioTransport>,
    peeked: Option<UplinkPacket>,
    eof: bool,
}

impl PeekableTransport {
    fn new(inner: Box<dyn DuplexAudioTransport>) -> Self {
        Self {
            inner,
            peeked: None,
            eof: false,
        }
    }

    fn inner_mut(&mut self) -> &mut dyn DuplexAudioTransport {
        self.inner.as_mut()
    }

    fn is_uplink_empty(&mut self) -> bool {
        if self.peeked.is_some() {
            return false;
        }
        if self.eof {
            return true;
        }
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut fut = self.inner.recv_uplink();
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(Some(pkt)) => {
                self.peeked = Some(pkt);
                false
            }
            Poll::Ready(None) => {
                self.eof = true;
                true
            }
            Poll::Pending => true,
        }
    }

    async fn recv_uplink(&mut self) -> Option<UplinkPacket> {
        if let Some(pkt) = self.peeked.take() {
            return Some(pkt);
        }
        if self.eof {
            return None;
        }
        let next = self.inner.recv_uplink().await;
        if next.is_none() {
            self.eof = true;
        }
        next
    }

    async fn send_downlink(&mut self, packet: DownlinkPacket) -> Result<()> {
        self.inner.send_downlink(packet).await
    }

    fn flush_playback(&mut self, turn_epoch: u64) -> Result<()> {
        self.inner.flush_playback(turn_epoch)
    }
}

struct ActiveSession<P: TurnPolicyHook> {
    active_host: DuplexHost<ActiveHost, P>,
    shell: TurnSessionShell<P>,
    transport: PeekableTransport,
    session_meta: SessionAttachMeta,
    chunks_received: u64,
    flushes_executed: u64,
    policy_voice_mem_enabled: bool,
    completion_tx: oneshot::Sender<Result<LiveNativeSessionReport>>,
}

enum ActorState<P: TurnPolicyHook> {
    Idle(Box<DuplexHost<IdleHost, P>>),
    Active(Box<ActiveSession<P>>),
}

enum IdleOutcome<P: TurnPolicyHook> {
    StayIdle(DuplexHost<IdleHost, P>),
    Activated(Box<ActiveSession<P>>),
    Shutdown(DuplexHost<IdleHost, P>),
}

enum ActiveOutcome<P: TurnPolicyHook> {
    ReturnedIdle(DuplexHost<IdleHost, P>),
    Superseded(Box<ActiveSession<P>>),
    Shutdown(DuplexHost<IdleHost, P>),
}

struct DuplexSessionHostActor {
    started_at: Instant,
    meta: P1aServerMetadata,
    session: Arc<dyn SessionPort>,
    exec_runtime: Arc<ExecutionRuntime>,
    host_services: P1aHostServices,
    event_logger: Arc<EventLogger>,
    route_feature_dumper: Arc<EventLogger>,
    flywheel_audio: Arc<FlywheelAudioRecorder>,
    cmd_rx: tokio_mpsc::UnboundedReceiver<HostCommand>,
}

impl DuplexSessionHostActor {
    fn now_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis() as u64
    }

    fn shell_deps(&self) -> TurnSessionShellDeps {
        TurnSessionShellDeps {
            session: Arc::clone(&self.session),
            exec_runtime: Arc::clone(&self.exec_runtime),
            transcriber: Arc::clone(&self.host_services.transcriber),
            event_logger: Arc::clone(&self.event_logger),
            route_feature_dumper: Arc::clone(&self.route_feature_dumper),
            flywheel_audio: Arc::clone(&self.flywheel_audio),
        }
    }

    fn build_health_snapshot(
        &self,
        state: HostLifecycleState,
        host_snap: HostHarnessSnapshot,
        pending_announcements: usize,
    ) -> HostHealthSnapshot {
        HostHealthSnapshot {
            state,
            ws_epoch: host_snap.active_ws_epoch,
            active_connections: host_snap.active_connections,
            harness: host_snap,
            exec: self.exec_runtime.snapshot(),
            session_stats: self.session.runtime_stats(),
            pending_announcements,
            log_file: self.event_logger.path_string(),
            mcp_server_count: self.host_services.mcp_server_count,
            vocoder_backend: self.host_services.vocoder_backend,
            vocoder_degraded: self
                .host_services
                .vocoder_degraded_flag
                .as_ref()
                .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire)),
        }
    }

    fn cancel_execution_runtime_on_shutdown(&self, ws_epoch: u64) {
        let _ = self
            .exec_runtime
            .dispatch(ExecCommand::CancelForegroundEpoch {
                turn_epoch: TurnEpoch(u64::MAX),
            });
        let _ = self.exec_runtime.dispatch(ExecCommand::CancelAllBackground);
        let _ = self.exec_runtime.dispatch(ExecCommand::ResetSummaryEpoch {
            ws_epoch,
            summary_epoch: u64::MAX,
        });
    }

    async fn run<P>(mut self, host: DuplexHost<IdleHost, P>) -> DuplexHost<IdleHost, P>
    where
        P: TurnPolicyHook + Clone + Send + 'static,
    {
        let mut state = ActorState::Idle(Box::new(host));
        loop {
            state = match state {
                ActorState::Idle(idle_host) => match self.run_idle(*idle_host).await {
                    IdleOutcome::StayIdle(idle) => ActorState::Idle(Box::new(idle)),
                    IdleOutcome::Activated(active) => ActorState::Active(active),
                    IdleOutcome::Shutdown(idle) => return idle,
                },
                ActorState::Active(active_session) => {
                    match self.run_active(*active_session).await {
                        ActiveOutcome::ReturnedIdle(idle) => ActorState::Idle(Box::new(idle)),
                        ActiveOutcome::Superseded(new_active) => ActorState::Active(new_active),
                        ActiveOutcome::Shutdown(idle) => return idle,
                    }
                }
            };
        }
    }

    async fn run_idle<P>(&mut self, mut idle_host: DuplexHost<IdleHost, P>) -> IdleOutcome<P>
    where
        P: TurnPolicyHook + Clone,
    {
        let Some(cmd) = self.cmd_rx.recv().await else {
            self.cancel_execution_runtime_on_shutdown(idle_host.active_ws_epoch());
            return IdleOutcome::Shutdown(idle_host);
        };
        match cmd {
            HostCommand::HealthSnapshot { reply } => {
                let snap =
                    self.build_health_snapshot(HostLifecycleState::Idle, idle_host.snapshot(), 0);
                let _ = reply.send(snap);
                IdleOutcome::StayIdle(idle_host)
            }
            HostCommand::ReloadHarness { input, reply } => {
                let res = self.execute_idle_reload(&mut idle_host, input).await;
                let _ = reply.send(res);
                IdleOutcome::StayIdle(idle_host)
            }
            HostCommand::AttachSession {
                transport,
                session_meta,
                reply,
            } => match self
                .activate_session(idle_host, transport, session_meta)
                .await
            {
                Ok((active, attached)) => {
                    let _ = reply.send(Ok(attached));
                    IdleOutcome::Activated(active)
                }
                Err(boxed) => {
                    let (idle_again, err) = *boxed;
                    let _ = reply.send(Err(err));
                    IdleOutcome::StayIdle(idle_again)
                }
            },
            HostCommand::Shutdown { reply } => {
                self.cancel_execution_runtime_on_shutdown(idle_host.active_ws_epoch());
                let _ = reply.send(());
                IdleOutcome::Shutdown(idle_host)
            }
        }
    }

    async fn execute_idle_reload<P: TurnPolicyHook>(
        &mut self,
        idle_host: &mut DuplexHost<IdleHost, P>,
        input: ReloadHarnessInput,
    ) -> std::result::Result<HarnessReloadReport, HostReloadError> {
        let now_ms = self.now_ms();
        let (new_harness, next_profile) = match input {
            ReloadHarnessInput::Direct { harness, profile } => (harness, profile),
            ReloadHarnessInput::HttpBody(body) => {
                let current_profile = idle_host.snapshot().harness_profile;
                match resolve_http_reload_harness(body, current_profile).await {
                    Ok(pair) => pair,
                    Err(err_msg) => {
                        let _ = idle_host.record_reload_failed(now_ms, err_msg.clone());
                        return Err(HostReloadError::BadRequest {
                            message: err_msg,
                            snapshot: Box::new(idle_host.snapshot()),
                        });
                    }
                }
            }
        };

        let exec_snap = self.exec_runtime.snapshot();
        let worker_tool_defs = compute_worker_tool_defs_for_harness(
            self.meta.tools_enabled,
            &exec_snap.tool_specs,
            self.meta.tools_enabled && exec_snap.tool_router_enabled,
            exec_snap.tool_routing_mode,
            &new_harness,
        );

        // Compile-time IdleHost guarantee: ActionCap<HarnessReload> is minted exclusively here.
        let reload_cap = idle_host.begin_harness_reload(self.now_ms());
        let (receipt, artifacts) = match self
            .session
            .execute(SessionAction::ReloadHarness {
                cap: reload_cap,
                harness: Arc::clone(&new_harness),
                tool_defs: Some(worker_tool_defs),
                prewarm_tool_fillers: self.meta.tools_enabled,
                run_spec: self.meta.run_spec.clone(),
            })
            .await
        {
            Ok(SessionOutcome::HarnessReloaded { receipt, artifacts }) => (receipt, artifacts),
            Ok(_) => {
                let err_msg = "unexpected session outcome for ReloadHarness".to_string();
                let _ = idle_host.record_reload_failed(self.now_ms(), err_msg.clone());
                return Err(HostReloadError::WorkerFailed {
                    message: err_msg,
                    snapshot: Box::new(idle_host.snapshot()),
                });
            }
            Err(err) => {
                let err_msg = format!("execution harness worker reload failed: {err}");
                let _ = idle_host.record_reload_failed(self.now_ms(), err_msg.clone());
                return Err(HostReloadError::WorkerFailed {
                    message: err_msg,
                    snapshot: Box::new(idle_host.snapshot()),
                });
            }
        };

        let tool_filler_count = artifacts.tool_filler_clips.len();
        let thinking_filler_count = artifacts.thinking_filler_clips.len();
        let new_filler_cache =
            Arc::new(FillerAudioCache::from_tool_and_thinking_clips_with_harness(
                artifacts.tool_filler_clips,
                artifacts.thinking_filler_clips,
                &new_harness,
            ));

        // Single atomic ExecCommand::ReloadHarness broadcast to ExecutionRuntime.
        let _ = self.exec_runtime.dispatch(ExecCommand::ReloadHarness {
            harness: Arc::clone(&new_harness),
        });
        self.event_logger.set_harness(Arc::clone(&new_harness));

        let audit_rec = idle_host.commit_harness_reload(
            receipt,
            self.now_ms(),
            Arc::clone(&new_harness),
            next_profile,
            artifacts.clause_audio_cfg.first_clause_max_chars,
            artifacts.clause_audio_cfg.clause_max_chars,
            new_filler_cache,
            artifacts.prefix_revision,
            artifacts.backchannel_clip_count,
            tool_filler_count,
            thinking_filler_count,
        );
        self.event_logger.persist_ledger_records(
            &self.route_feature_dumper,
            &self.flywheel_audio,
            &[audit_rec],
            &MediaSlab::default(),
        );

        Ok(HarnessReloadReport {
            snapshot: idle_host.snapshot(),
            prefix_revision: artifacts.prefix_revision,
            backchannel_clip_count: artifacts.backchannel_clip_count,
            tool_filler_count,
            thinking_filler_count,
        })
    }

    async fn activate_session<P>(
        &mut self,
        idle_host: DuplexHost<IdleHost, P>,
        transport: Box<dyn DuplexAudioTransport>,
        session_meta: SessionAttachMeta,
    ) -> std::result::Result<
        (Box<ActiveSession<P>>, AttachedSession),
        Box<(DuplexHost<IdleHost, P>, DuplexError)>,
    >
    where
        P: TurnPolicyHook + Clone,
    {
        let next_ws_epoch = idle_host.active_ws_epoch().saturating_add(1);
        let _ = self.exec_runtime.dispatch(ExecCommand::CancelAllBackground);
        let _ = self.exec_runtime.dispatch(ExecCommand::ResetSummaryEpoch {
            ws_epoch: next_ws_epoch,
            summary_epoch: 0,
        });

        let mut transport = PeekableTransport::new(transport);
        let active_temp = match self
            .session
            .execute(SessionAction::Reset {
                seed: Some(self.meta.run_spec.seed),
                audio_temperature: Some(self.meta.run_spec.audio_temperature),
            })
            .await
        {
            Ok(SessionOutcome::ResetDone { audio_temperature }) => audio_temperature,
            Ok(_) => self.meta.run_spec.audio_temperature,
            Err(err) => {
                let _ = transport
                    .send_downlink(DownlinkPacket::Control(P1aServerMessage::error(
                        err.to_string(),
                    )))
                    .await;
                return Err(Box::new((idle_host, err)));
            }
        };

        let host_snap = idle_host.snapshot();
        let mut session_host_services = self.host_services.clone();
        session_host_services.filler_cache = host_snap.filler_cache;
        session_host_services.harness = Arc::clone(&host_snap.harness);

        let core_cfg = TurnSessionShell::<P>::build_core_config(
            next_ws_epoch,
            &self.meta,
            active_temp,
            &self.exec_runtime,
            &session_host_services,
            Arc::clone(&host_snap.harness),
        );
        let (active_host, core) = idle_host.open_session(core_cfg);
        let my_epoch = active_host.active_ws_epoch();

        let mut shell = TurnSessionShell::from_core(my_epoch, core, self.shell_deps());
        let ready_msg = build_ready_message(&self.meta, active_temp, my_epoch);
        if let Err(err) = transport
            .send_downlink(DownlinkPacket::Control(ready_msg))
            .await
        {
            let reason = format!("write_ready_error: {err}");
            eprintln!(
                "[{} ws#{my_epoch}] DISCONNECTED reason={reason}",
                session_meta.transport_label
            );
            let _ = shell.on_disconnected(my_epoch, reason, true);
            let idle_again = active_host.close_session(shell.into_core());
            return Err(Box::new((idle_again, err)));
        }

        let mut flushes_executed = 0u64;
        let connected_out = shell.on_connected(my_epoch);
        if let Err(err) = dispatch_shell_egress_batch(transport.inner_mut(), &connected_out)
            .await
            .map(|f| {
                flushes_executed = flushes_executed.saturating_add(f);
            })
        {
            let reason = format!("write_connected_error: {err}");
            let _ = shell.on_disconnected(my_epoch, reason, true);
            let idle_again = active_host.close_session(shell.into_core());
            return Err(Box::new((idle_again, err)));
        }

        eprintln!(
            "[{} ws#{my_epoch}] CONNECTED speak_mode={} live_mic_conditioner={} tau_speak={:.2} tau_barge={:.2}",
            session_meta.transport_label,
            self.meta.run_spec.speak_mode.as_str(),
            self.meta.live_mic_conditioner_enabled,
            self.meta.tau_speak,
            self.meta.tau_barge,
        );

        let policy_voice_mem_enabled = self.host_services.policy.is_voice_mem_enabled();
        let (completion_tx, completion_rx) = oneshot::channel();
        let active = Box::new(ActiveSession {
            active_host,
            shell,
            transport,
            session_meta,
            chunks_received: 0,
            flushes_executed,
            policy_voice_mem_enabled,
            completion_tx,
        });
        let attached = AttachedSession {
            ws_epoch: my_epoch,
            completion: completion_rx,
        };
        Ok((active, attached))
    }

    fn finish_active_session<P: TurnPolicyHook>(
        &self,
        mut active: ActiveSession<P>,
        exit_reason: String,
        is_active_owner: bool,
    ) -> DuplexHost<IdleHost, P> {
        let my_epoch = active.active_host.active_ws_epoch();
        let final_snap = active.shell.snapshot();
        let _ = active
            .transport
            .flush_playback(final_snap.turn_epoch.0.saturating_add(1));
        active.flushes_executed = active.flushes_executed.saturating_add(1);
        let _ = active
            .shell
            .on_disconnected(my_epoch, exit_reason.clone(), is_active_owner);
        drop(active.transport);
        eprintln!(
            "[{} ws#{my_epoch}] DISCONNECTED reason={exit_reason}",
            active.session_meta.transport_label
        );
        let report = LiveNativeSessionReport {
            ws_epoch: my_epoch,
            exit_reason,
            chunks_received: active.chunks_received,
            uplink_dropped_chunks_total: final_snap.uplink_dropped_chunks_total,
            turn_epoch: final_snap.turn_epoch.0,
            last_turn_id: final_snap.last_turn_id,
            flushes_executed: active.flushes_executed,
            policy_voice_mem_enabled: active.policy_voice_mem_enabled,
        };
        let idle_host = active.active_host.close_session(active.shell.into_core());
        let _ = active.completion_tx.send(Ok(report));
        idle_host
    }

    /// Unified single `tokio::select!` transport event pump driving `WebSocketBrowserAdapter`,
    /// `MacOsCoreAudioVpioAdapter`, and `InMemoryChannelTransportAdapter` identically.
    async fn run_active<P>(&mut self, mut active: ActiveSession<P>) -> ActiveOutcome<P>
    where
        P: TurnPolicyHook + Clone,
    {
        loop {
            let snap = active.shell.snapshot();
            let deadline_wait = active.shell.next_deadline_wait();

            tokio::select! {
                biased;
                cmd_opt = self.cmd_rx.recv() => {
                    match cmd_opt {
                        Some(HostCommand::HealthSnapshot { reply }) => {
                            let pending = active.shell.snapshot().pending_announcements;
                            let health = self.build_health_snapshot(
                                HostLifecycleState::Active,
                                active.active_host.snapshot(),
                                pending,
                            );
                            let _ = reply.send(health);
                        }
                        Some(HostCommand::ReloadHarness { reply, .. }) => {
                            let active_conns = active.active_host.active_connections();
                            let err_msg = format!(
                                "cannot reload execution harness while active duplex session(s) exist (active_connections={active_conns})"
                            );
                            let _ = active
                                .active_host
                                .record_reload_rejected_busy(self.now_ms(), err_msg.clone());
                            let _ = reply.send(Err(HostReloadError::HostBusy {
                                active_connections: active_conns,
                                message: err_msg,
                                snapshot: Box::new(active.active_host.snapshot()),
                            }));
                        }
                        Some(HostCommand::AttachSession {
                            transport,
                            session_meta,
                            reply,
                        }) => {
                            // Atomic supersede: notify old transport, unwind to IdleHost, then
                            // activate new ActiveHost sequentially with zero overlap or lock race.
                            let _ = active
                                .transport
                                .send_downlink(DownlinkPacket::CloseSuperseded)
                                .await;
                            let idle_host =
                                self.finish_active_session(active, "superseded".to_string(), true);
                            return match self
                                .activate_session(idle_host, transport, session_meta)
                                .await
                            {
                                Ok((new_active, attached)) => {
                                    let _ = reply.send(Ok(attached));
                                    ActiveOutcome::Superseded(new_active)
                                }
                                Err(boxed) => {
                                    let (idle_again, err) = *boxed;
                                    let _ = reply.send(Err(err));
                                    ActiveOutcome::ReturnedIdle(idle_again)
                                }
                            };
                        }
                        Some(HostCommand::Shutdown { reply }) => {
                            let idle_host = self.finish_active_session(
                                active,
                                "shutdown_signal".to_string(),
                                true,
                            );
                            self.cancel_execution_runtime_on_shutdown(idle_host.active_ws_epoch());
                            let _ = reply.send(());
                            return ActiveOutcome::Shutdown(idle_host);
                        }
                        None => {
                            let idle_host = self.finish_active_session(
                                active,
                                "host_handle_dropped".to_string(),
                                true,
                            );
                            self.cancel_execution_runtime_on_shutdown(idle_host.active_ws_epoch());
                            return ActiveOutcome::Shutdown(idle_host);
                        }
                    }
                }
                ev_opt = active.shell.recv_internal_event() => {
                    if let Some(ev) = ev_opt {
                        let outgoing = active.shell.on_internal_event(ev);
                        match dispatch_shell_egress_batch(active.transport.inner_mut(), &outgoing).await {
                            Ok(f) => active.flushes_executed = active.flushes_executed.saturating_add(f),
                            Err(e) => {
                                let idle = self.finish_active_session(
                                    active,
                                    format!("write_internal_event_error: {e}"),
                                    true,
                                );
                                return ActiveOutcome::ReturnedIdle(idle);
                            }
                        }
                    }
                }
                _ = async {
                    match deadline_wait {
                        Some(wait) => tokio::time::sleep(wait).await,
                        None => std::future::pending::<()>().await,
                    }
                }, if deadline_wait.is_some() => {
                    let inbound_empty = active.transport.is_uplink_empty();
                    let outgoing = active.shell.on_tick(inbound_empty);
                    match dispatch_shell_egress_batch(active.transport.inner_mut(), &outgoing).await {
                        Ok(f) => active.flushes_executed = active.flushes_executed.saturating_add(f),
                        Err(e) => {
                            let idle = self.finish_active_session(
                                active,
                                format!("write_tick_error: {e}"),
                                true,
                            );
                            return ActiveOutcome::ReturnedIdle(idle);
                        }
                    }
                }
                uplink_opt = active.transport.recv_uplink(), if !snap.awaiting_turn_resolution => {
                    let Some(packet) = uplink_opt else {
                        let idle = self.finish_active_session(
                            active,
                            "transport_closed".to_string(),
                            true,
                        );
                        return ActiveOutcome::ReturnedIdle(idle);
                    };
                    match packet {
                        UplinkPacket::Control(ctrl) => {
                            let outgoing = active.shell.on_control(ctrl);
                            match dispatch_shell_egress_batch(active.transport.inner_mut(), &outgoing).await {
                                Ok(f) => active.flushes_executed = active.flushes_executed.saturating_add(f),
                                Err(e) => {
                                    let idle = self.finish_active_session(
                                        active,
                                        format!("write_control_error: {e}"),
                                        true,
                                    );
                                    return ActiveOutcome::ReturnedIdle(idle);
                                }
                            }
                        }
                        UplinkPacket::AudioChunk {
                            seq,
                            dropped_before,
                            pcm_16k,
                            media_ref_16k,
                            capture_ts_ms,
                        } => {
                            active.chunks_received = active.chunks_received.saturating_add(1);
                            if active.session_meta.log_audio_flow
                                && (active.chunks_received == 1 || active.chunks_received == 10)
                            {
                                eprintln!(
                                    "[lfm3-duplex {}] Audio chunk flow verified (chunks_received={}, seq={}, samples={}, media_ref={}, capture_ts_ms={}, dropped_before={})",
                                    active.session_meta.transport_label,
                                    active.chunks_received,
                                    seq,
                                    pcm_16k.len(),
                                    media_ref_16k.is_some(),
                                    capture_ts_ms,
                                    dropped_before,
                                );
                            }
                            let inbound_empty = active.transport.is_uplink_empty();
                            let outgoing = active.shell.on_uplink_audio_chunk(
                                seq,
                                dropped_before,
                                pcm_16k,
                                media_ref_16k,
                                capture_ts_ms,
                                inbound_empty,
                            );
                            match dispatch_shell_egress_batch(active.transport.inner_mut(), &outgoing).await {
                                Ok(f) => active.flushes_executed = active.flushes_executed.saturating_add(f),
                                Err(e) => {
                                    let idle = self.finish_active_session(
                                        active,
                                        format!("write_chunk_output_error: {e}"),
                                        true,
                                    );
                                    return ActiveOutcome::ReturnedIdle(idle);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

async fn resolve_http_reload_harness(
    body: Vec<u8>,
    current_profile: Option<PathBuf>,
) -> std::result::Result<(Arc<ExecutionHarness>, Option<PathBuf>), String> {
    let req: HarnessReloadHttpRequest = if body.iter().all(u8::is_ascii_whitespace) {
        HarnessReloadHttpRequest::default()
    } else {
        serde_json::from_slice(&body)
            .map_err(|err| format!("invalid reload request JSON: {err}"))?
    };

    let explicit_path = match (req.path, req.harness_profile) {
        (Some(p1), Some(p2)) if p1 != p2 => {
            return Err(format!(
                "conflicting 'path' ({}) and 'harness_profile' ({}) in reload request",
                p1.display(),
                p2.display()
            ));
        }
        (Some(p), _) | (_, Some(p)) => Some(p),
        (None, None) => None,
    };

    if req.reset_to_default && explicit_path.is_some() {
        return Err(
            "cannot combine 'reset_to_default: true' with 'path' or 'harness_profile'".to_string(),
        );
    }

    if req.reset_to_default {
        return Ok((ExecutionHarness::shared_default(), None));
    }

    let Some(target_path) = explicit_path.or(current_profile) else {
        return Err(
            "no harness_profile configured and no 'path' provided in reload request".to_string(),
        );
    };
    if target_path.to_string_lossy().trim().is_empty() {
        return Err("harness reload 'path' must not be empty".to_string());
    }
    let load_path = target_path.clone();
    let harness = tokio::task::spawn_blocking(move || ExecutionHarness::load_from_file(&load_path))
        .await
        .map_err(|e| format!("harness file loader task failed: {e}"))?
        .map_err(|e| e.to_string())?;
    Ok((Arc::new(harness), Some(target_path)))
}
