//! Local HTTP/1.1 + RFC 6455 WebSocket server running on `tokio` for real-time 160 ms
//! `P1aContinuous` Chinese full-duplex voice interaction (`lfm3-duplex serve-p1a`, ADR-0021).
//!
//! Architecture:
//! - One dedicated blocking Metal/CPU worker thread (`lfm3-duplex-p1a-gpu`) owns `LiveP1aSession`
//!   so all GPU inference is strictly serialized and never blocks the `tokio` executor.
//! - `tokio` async tasks serve HTTP `/`, `/api/health`, and RFC 6455 `GET /ws` sessions with a
//!   `tokio::select!` loop concurrently multiplexing client uplink frames, server-initiated
//!   asynchronous pushes (tool events, background task updates, proactive announcement audio),
//!   and immediate session-takeover (`superseded`) notifications.
//! - Browser clients connect via `GET /ws` (RFC 6455 WebSocket):
//!   - Client -> Server: binary frames carrying little-endian `i16` 16 kHz mono PCM
//!     (typically 2,560 samples = 5,120 bytes = 160 ms), or JSON text control commands
//!     (`reset`, `config`, `ping`, `cancel_task`, `confirm_tool`).
//!   - Server -> Client: for each processed 160 ms chunk, sends a JSON `telemetry` text frame
//!     followed immediately by a binary frame of little-endian `i16` 24 kHz mono PCM whenever
//!     assistant speech or side-chain backchannel audio was produced, plus asynchronous
//!     `tool_call_event` / `background_task_event` and audio pushes even while the client is idle.

use std::{
    io::Write,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc as std_mpsc,
    },
    thread,
    time::{Duration, Instant},
};
#[cfg(test)]
use std::{net::TcpListener, sync::atomic::AtomicBool};

use burn::tensor::Device;
use serde_json::{Value, json};
use tokio::{
    io::BufReader as TokioBufReader,
    net::{TcpListener as TokioTcpListener, TcpStream as TokioTcpStream},
    sync::{mpsc as tokio_mpsc, oneshot, watch},
};

#[cfg(test)]
use crate::http_codec::pcm_le_i16_bytes_to_f32;
#[cfg(test)]
use crate::p1a_event_log::EventLogger;
#[cfg(test)]
use crate::p1a_event_log::format_utc_iso8601;
#[cfg(test)]
use crate::p1a_protocol::P1aClientControl;
#[cfg(test)]
use crate::p1a_transport::{
    WsMessage, read_ws_message_async, write_ws_binary_async, write_ws_pong_async,
    write_ws_text_async, ws_accept_key,
};
#[cfg(test)]
use crate::session_host::build_ready_message;
use crate::{
    acoustic_frontend::{
        AcousticFrontEnd, CaptureProfile, LiveMicConditionerConfig, SpeakerGateConfig,
        SpeakerGateSettings,
    },
    audio_transport::{DuplexAudioTransport, WebSocketBrowserAdapter},
    background_tasks::{
        BackendDelegationConfig, PROACTIVE_ANNOUNCEMENT_IDLE_MS, SessionSummaryCoordinator,
    },
    clause_audio::{ClauseAudioConfig, SpeakMode},
    error::{DuplexError, Result},
    execution::{AcpConfig, ExecutionRuntime, ExecutionRuntimeConfig},
    execution_harness::ExecutionHarness,
    live_session::{LiveP1aSession, LiveSessionRuntimeStats},
    macos_vpio::MacOsVpioConfig,
    mcp_client::McpClientManager,
    model_escalation::{EscalationStreamProvider, MagpieSseEscalationProvider},
    p1a_engine::P1aDuplexEngine,
    p1a_event_log::{DEFAULT_FLYWHEEL_AUDIO_MAX_MB, resolve_flywheel_paths},
    p1a_gate::P1aGateConfigV2,
    p1a_run_spec::P1aRunSpec,
    p1a_stepper::{DirectProbGateScorer, InMemoryP1aFrontModel, P1aFrontModel, P1aGateScorer},
    p1a_transport::{
        HttpJsonReply, serve_http_or_validate_ws_upgrade_with_reload,
        write_service_unavailable_async, write_ws_handshake_async,
    },
    session_host::{
        DuplexSessionHost, DuplexSessionHostHandle, HostHealthSnapshot, HostReloadError,
        LiveNativeSessionReport, SessionAttachMeta, compute_worker_tool_defs_for_harness,
    },
    spoken_surface::FillerAudioCache,
    tool_router::{SystemOneToolRouter, ToolRouter, ToolRouterConfig, ToolRoutingMode},
    tool_runtime::{
        CANCELLED_BARGE_IN_TOOL_RESPONSE, DEFAULT_CONFIRMATION_TIMEOUT_SECS,
        FOREGROUND_TOOL_FILLER_GRACE_MS, ToolRegistry,
    },
    transcriber::{
        DEFAULT_SIDECAR_ASR_TIMEOUT_MS, LegacyFrontModelAsrAdapter, R2t2SidecarBackend,
        R2t2SidecarIsolation, TurnTranscriberPort,
    },
    turn_core::{
        DuplexHost, HostHarnessSnapshot, IdleHost, SessionAction, SessionFuture, SessionOutcome,
        SessionPort,
    },
    voice_mem_hook::RuntimePolicyHook,
};

#[cfg(target_os = "macos")]
use crate::macos_vpio::MacOsCoreAudioVpioAdapter;

const MAX_CONCURRENT_CONNS: usize = 32;

/// Shared full-duplex runtime parameters consumed uniformly by `serve-p1a` and `live-native`
/// (`ADR-0025 #03`), paired with thin transport-specific configs ([`WebSocketServeConfig`] or
/// [`LiveNativeTransportConfig`]).
#[derive(Clone, Debug)]
pub struct DuplexRuntimeConfig {
    pub model_dir: PathBuf,
    pub gates_path: PathBuf,
    pub device: Device,
    pub run_spec: P1aRunSpec,
    pub live_mic_conditioner: LiveMicConditionerConfig,
    pub tools_enabled: bool,
    pub mcp_config: Option<PathBuf>,
    pub backend_delegation: BackendDelegationConfig,
    /// Opt-in Tier 2B thin ACP `stdio` external agent configuration (disabled when `command` is empty).
    pub acp: AcpConfig,
    /// When `true` and `acp.is_enabled()`, spawns the resident ACP worker and runs one idempotent
    /// `initialize` handshake at startup before printing `READY`.
    pub acp_prewarm: bool,
    pub log_file: Option<PathBuf>,
    pub dump_route_features: Option<PathBuf>,
    pub flywheel_dir: Option<PathBuf>,
    pub no_flywheel_audio: bool,
    pub flywheel_audio_max_mb: u64,
    /// Optional Confucius4-R2T2 model directory enabling the M4 parallel streaming ASR sidecar
    /// on a dedicated background OS thread (`lfm3-duplex-r2t2-asr`). When `None`, falls back to
    /// `LegacyFrontModelAsrAdapter` with zero breaking changes.
    pub asr_sidecar_model: Option<PathBuf>,
    /// Compute backend selection for `--asr-sidecar-model` (`auto` prefers CPU `burn/flex`).
    pub asr_sidecar_backend: R2t2SidecarBackend,
    /// Process-isolation policy for `--asr-sidecar-model` (`auto` isolates Metal/WGPU into a
    /// dedicated OS subprocess and keeps CPU in-process).
    pub asr_sidecar_isolation: R2t2SidecarIsolation,
    /// Optional `VoiceMemStore` JSONL path (`--voice-mem <path>`) enabling bounded `< 5 ms`
    /// pure-text memory injection via M3 `TurnPolicyHook`. Disabled by default (`None`, zero cost).
    pub voice_mem: Option<PathBuf>,
    /// Optional enrolled owner `VoiceprintProfile` JSON (`--voiceprint <path>`) for Defense Line 2
    /// `Soft-Duck -> Commit/Resume` `Speaker gate`. Must be paired with `speaker_model`.
    pub voiceprint: Option<PathBuf>,
    /// Optional Burn CPU `flex` `.safetensors` speaker encoder (`--speaker-model <path>`).
    pub speaker_model: Option<PathBuf>,
    /// Optional opt-in resident Python MPS `Causal Vocos V2` waveform sidecar configuration.
    /// Defaults to `None` (native `LiquidCodec`).
    pub vocoder_sidecar: Option<crate::vocos_sidecar::VocosSidecarConfig>,
}

/// Thin WebSocket transport bind configuration for `lfm3-duplex serve-p1a`.
#[derive(Clone, Debug)]
pub struct WebSocketServeConfig {
    pub host: String,
    pub port: u16,
}

impl Default for WebSocketServeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8765,
        }
    }
}

/// Thin native macOS CoreAudio transport configuration for `lfm3-duplex live-native`.
#[derive(Clone, Debug, Default)]
pub struct LiveNativeTransportConfig {
    pub vpio: MacOsVpioConfig,
}

/// Configuration for launching the live `P1aContinuous` WebSocket + Browser AEC server.
#[derive(Clone, Debug)]
pub struct P1aServerConfig {
    pub runtime: DuplexRuntimeConfig,
    pub transport: WebSocketServeConfig,
}

/// Configuration for launching the native macOS CoreAudio `VoiceProcessingIO` full-duplex
/// resident runtime (`lfm3-duplex live-native`, `#83`).
#[derive(Clone, Debug)]
pub struct LiveNativeConfig {
    pub runtime: DuplexRuntimeConfig,
    pub transport: LiveNativeTransportConfig,
}

/// Non-execution host services injected alongside [`ExecutionRuntime`] into
/// `serve_p1a_async_with_tools` and `run_live_native_session_with_transport` (ASR transcriber,
/// spoken-surface filler cache, flywheel logging, and read-only policy hook).
#[derive(Clone)]
pub struct P1aHostServices {
    pub transcriber: Arc<dyn TurnTranscriberPort>,
    pub sidecar_asr_enabled: bool,
    pub sidecar_asr_timeout_ms: u64,
    pub filler_cache: Arc<FillerAudioCache>,
    pub filler_grace_ms: u64,
    pub confirmation_timeout: Duration,
    pub mcp_server_count: usize,
    pub announcement_idle_ms: u64,
    pub dump_route_features: Option<PathBuf>,
    pub flywheel_audio_dir: Option<PathBuf>,
    pub flywheel_audio_max_mb: u64,
    pub harness: Arc<ExecutionHarness>,
    pub policy: RuntimePolicyHook,
    pub vocoder_backend: &'static str,
    pub vocoder_degraded_flag: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl Default for P1aHostServices {
    fn default() -> Self {
        Self {
            transcriber: Arc::new(LegacyFrontModelAsrAdapter::new()),
            sidecar_asr_enabled: false,
            sidecar_asr_timeout_ms: DEFAULT_SIDECAR_ASR_TIMEOUT_MS,
            filler_cache: Arc::new(FillerAudioCache::default()),
            filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            confirmation_timeout: Duration::from_secs(DEFAULT_CONFIRMATION_TIMEOUT_SECS),
            mcp_server_count: 0,
            announcement_idle_ms: PROACTIVE_ANNOUNCEMENT_IDLE_MS,
            dump_route_features: None,
            flywheel_audio_dir: None,
            flywheel_audio_max_mb: DEFAULT_FLYWHEEL_AUDIO_MAX_MB,
            harness: ExecutionHarness::shared_default(),
            policy: RuntimePolicyHook::Noop,
            vocoder_backend: "liquid_codec",
            vocoder_degraded_flag: None,
        }
    }
}

struct WorkerEnvelope {
    action: SessionAction,
    reply: oneshot::Sender<Result<SessionOutcome>>,
}

/// Explicitly surrenders any linear `ActionCap<K>` carried by an unexecuted `SessionAction`
/// when the worker channel is already closed so debug drop assertions never fire on teardown.
fn surrender_action_caps(action: SessionAction) {
    match action {
        SessionAction::StepChunk { cap, .. } => {
            let _ = cap.surrender();
        }
        SessionAction::RunPostTurnAsr { cap } => {
            let _ = cap.surrender();
        }
        SessionAction::InjectToolAndSpeak { cap, .. }
        | SessionAction::SpeakDirectFallback { cap, .. }
        | SessionAction::BeginExternalSpeak { cap, .. } => {
            let _ = cap.surrender();
        }
        SessionAction::PlayFillerClip { cap, .. }
        | SessionAction::RegisterExternalFiller { cap, .. } => {
            let _ = cap.surrender();
        }
        SessionAction::SpeakAnnouncement { cap, .. } => {
            let _ = cap.surrender();
        }
        SessionAction::ApplySessionSummary { cap, .. } => {
            let _ = cap.surrender();
        }
        SessionAction::ReloadHarness { cap, .. } => {
            let _ = cap.surrender();
        }
        SessionAction::Reset { .. }
        | SessionAction::SetAudioTemperature { .. }
        | SessionAction::CommitExternalTranscript { .. }
        | SessionAction::RecordCancelledTool { .. }
        | SessionAction::PushExternalClause { .. }
        | SessionAction::FinishExternalStream { .. }
        | SessionAction::FetchConversationContext { .. }
        | SessionAction::PollSummaryJob => {}
    }
}

fn run_session_worker_loop<M, G>(
    mut session: LiveP1aSession<M, G>,
    mut cmd_rx: tokio_mpsc::UnboundedReceiver<WorkerEnvelope>,
    worker_stats: Arc<Mutex<LiveSessionRuntimeStats>>,
) where
    M: P1aFrontModel,
    G: P1aGateScorer,
{
    // TurnStateCore holds sole `turn_epoch` sovereignty; LiveP1aSession passively mirrors & fences.
    session.set_external_epoch_sovereign(true);
    if let Ok(mut guard) = worker_stats.lock() {
        *guard = session.runtime_stats();
    }
    while let Some(WorkerEnvelope { action, reply }) = cmd_rx.blocking_recv() {
        let mut refresh_stats = false;
        let res: Result<SessionOutcome> = match action {
            SessionAction::Reset {
                seed,
                audio_temperature,
            } => {
                refresh_stats = true;
                session
                    .reset(seed, audio_temperature)
                    .map(|()| SessionOutcome::ResetDone {
                        audio_temperature: session.audio_temperature(),
                    })
            }
            SessionAction::SetAudioTemperature { audio_temperature } => {
                session.set_audio_temperature(audio_temperature);
                Ok(SessionOutcome::AudioTemperatureSet {
                    applied: session.audio_temperature(),
                })
            }
            SessionAction::StepChunk {
                cap,
                pcm_16k,
                media_ref_16k,
            } => {
                refresh_stats = true;
                let receipt = cap.consume_into_receipt();
                let _ = session.accept_sovereign_turn_epoch(receipt.stamp().turn_epoch.0);
                session
                    .step_chunk_with_media_ref(&pcm_16k, media_ref_16k.as_deref())
                    .map(|output| SessionOutcome::ChunkStepped { receipt, output })
            }
            SessionAction::RunPostTurnAsr { cap } => {
                refresh_stats = true;
                let receipt = cap.consume_into_receipt();
                session
                    .run_post_turn_asr()
                    .map(|transcript| SessionOutcome::PostTurnAsrDone {
                        receipt,
                        transcript,
                    })
            }
            SessionAction::CommitExternalTranscript { turn_id, text } => {
                session.commit_external_transcript(turn_id, &text);
                Ok(SessionOutcome::ExternalTranscriptCommitted { turn_id })
            }
            SessionAction::InjectToolAndSpeak {
                cap,
                call_id,
                user_text,
                tool_call_xml,
                response_text,
            } => {
                refresh_stats = true;
                let receipt = cap.consume_into_receipt();
                let ep = receipt.stamp().turn_epoch.0;
                if !session.accept_sovereign_turn_epoch(ep) {
                    let _ = session.record_cancelled_tool_response(
                        &call_id,
                        &user_text,
                        &tool_call_xml,
                        CANCELLED_BARGE_IN_TOOL_RESPONSE,
                    );
                    Ok(SessionOutcome::ToolSpeakOnset {
                        receipt,
                        call_id,
                        output: None,
                    })
                } else {
                    session
                        .inject_tool_response_and_speak(
                            &call_id,
                            ep,
                            &user_text,
                            &tool_call_xml,
                            &response_text,
                        )
                        .map(|output| SessionOutcome::ToolSpeakOnset {
                            receipt,
                            call_id,
                            output,
                        })
                }
            }
            SessionAction::SpeakDirectFallback { cap, user_text } => {
                refresh_stats = true;
                let receipt = cap.consume_into_receipt();
                let ep = receipt.stamp().turn_epoch.0;
                if !session.accept_sovereign_turn_epoch(ep) {
                    Ok(SessionOutcome::DirectSpeakOnset {
                        receipt,
                        output: None,
                    })
                } else {
                    session
                        .speak_direct_for_suppressed_tool(ep, &user_text)
                        .map(|output| SessionOutcome::DirectSpeakOnset { receipt, output })
                }
            }
            SessionAction::RecordCancelledTool {
                call_id,
                turn_epoch: _,
                user_text,
                tool_call_xml,
                cancelled_response,
            } => {
                let _ = session.record_cancelled_tool_response(
                    &call_id,
                    &user_text,
                    &tool_call_xml,
                    &cancelled_response,
                );
                Ok(SessionOutcome::CancelledToolRecorded { call_id })
            }
            SessionAction::BeginExternalSpeak {
                cap,
                user_text,
                source,
                initial_clause,
            } => {
                refresh_stats = true;
                let receipt = cap.consume_into_receipt();
                let ep = receipt.stamp().turn_epoch.0;
                if !session.accept_sovereign_turn_epoch(ep) {
                    Ok(SessionOutcome::ExternalSpeakOpened {
                        receipt,
                        output: None,
                    })
                } else {
                    session
                        .begin_external_speak(ep, &user_text, &source, initial_clause.as_deref())
                        .map(|output| SessionOutcome::ExternalSpeakOpened { receipt, output })
                }
            }
            SessionAction::PushExternalClause {
                turn_epoch,
                clause_text,
            } => session
                .push_external_clause(turn_epoch.0, &clause_text)
                .map(|accepted| SessionOutcome::ExternalClausePushed {
                    turn_epoch,
                    accepted,
                }),
            SessionAction::FinishExternalStream { turn_epoch } => session
                .finish_external_stream(turn_epoch.0)
                .map(|accepted| SessionOutcome::ExternalStreamFinished {
                    turn_epoch,
                    accepted,
                }),
            SessionAction::PlayFillerClip { cap, chunks_i16 } => {
                let receipt = cap.consume_into_receipt();
                let ep = receipt.stamp().turn_epoch.0;
                if !session.accept_sovereign_turn_epoch(ep) {
                    Ok(SessionOutcome::FillerClipStarted {
                        receipt,
                        first_chunk_i16: None,
                    })
                } else {
                    session.play_filler_clip(ep, chunks_i16).map(|first| {
                        SessionOutcome::FillerClipStarted {
                            receipt,
                            first_chunk_i16: first,
                        }
                    })
                }
            }
            SessionAction::RegisterExternalFiller {
                cap,
                emitted_first_chunk_i16,
                remaining_chunks_i16,
            } => {
                let receipt = cap.consume_into_receipt();
                let ep = receipt.stamp().turn_epoch.0;
                let accepted = session.accept_sovereign_turn_epoch(ep)
                    && session.register_external_filler_playback(
                        ep,
                        &emitted_first_chunk_i16,
                        remaining_chunks_i16,
                    );
                Ok(SessionOutcome::ExternalFillerRegistered { receipt, accepted })
            }
            SessionAction::SpeakAnnouncement { cap, announcement } => {
                refresh_stats = true;
                let receipt = cap.consume_into_receipt();
                let task_id = announcement.task_id.clone();
                session
                    .speak_pending_announcement(announcement)
                    .map(|output| SessionOutcome::AnnouncementSpeakOnset {
                        receipt,
                        task_id,
                        output,
                    })
            }
            SessionAction::FetchConversationContext { purpose, max_turns } => {
                let snapshot = session.recent_conversation_context(max_turns);
                Ok(SessionOutcome::ConversationContextFetched { purpose, snapshot })
            }
            SessionAction::PollSummaryJob => Ok(SessionOutcome::SummaryJobPolled {
                job: session.poll_pending_summary_job(),
            }),
            SessionAction::ApplySessionSummary {
                cap,
                up_to_seq,
                summary,
            } => {
                let receipt = cap.consume_into_receipt();
                let applied = session.apply_session_summary(
                    receipt.stamp().summary_epoch,
                    up_to_seq,
                    &summary,
                );
                Ok(SessionOutcome::SessionSummaryApplied {
                    receipt,
                    up_to_seq,
                    applied,
                })
            }
            SessionAction::ReloadHarness {
                cap,
                harness,
                tool_defs,
                prewarm_tool_fillers,
                run_spec,
            } => {
                refresh_stats = true;
                let receipt = cap.consume_into_receipt();
                session
                    .reload_execution_harness(harness, tool_defs, prewarm_tool_fillers, &run_spec)
                    .map(|artifacts| SessionOutcome::HarnessReloaded { receipt, artifacts })
            }
        };
        if refresh_stats && let Ok(mut guard) = worker_stats.lock() {
            *guard = session.runtime_stats();
        }
        let _ = reply.send(res);
    }
}

/// 2-entry-point [`SessionPort`] adapter forwarding capability-fenced [`SessionAction`]s
/// synchronously in FIFO order to a dedicated serialized blocking worker thread owning
/// `LiveP1aSession<M, G>`.
///
/// Owns the worker thread's [`thread::JoinHandle`] and closes the command channel + joins the
/// worker deterministically on `Drop` so `P1aDuplexEngine` and any resident sidecar client
/// (e.g. `SubprocessVocosV2Client`) complete graceful `Shutdown` and child reaping before
/// `serve_p1a` / `live_native` exit on `SIGINT`/`SIGTERM` or bootstrap error unwind.
pub struct WorkerSessionPort {
    worker_tx: Mutex<Option<tokio_mpsc::UnboundedSender<WorkerEnvelope>>>,
    runtime_stats: Arc<Mutex<LiveSessionRuntimeStats>>,
    worker_thread: Mutex<Option<thread::JoinHandle<()>>>,
}

impl WorkerSessionPort {
    fn from_channel_and_handle(
        worker_tx: tokio_mpsc::UnboundedSender<WorkerEnvelope>,
        runtime_stats: Arc<Mutex<LiveSessionRuntimeStats>>,
        worker_thread: thread::JoinHandle<()>,
    ) -> Self {
        Self {
            worker_tx: Mutex::new(Some(worker_tx)),
            runtime_stats,
            worker_thread: Mutex::new(Some(worker_thread)),
        }
    }

    /// Spawns a dedicated serialized blocking worker thread owning `session`.
    pub fn spawn<M, G>(session: LiveP1aSession<M, G>) -> Result<Self>
    where
        M: P1aFrontModel + Send + 'static,
        M::AudioEmbed: Send,
        G: P1aGateScorer + Send + 'static,
    {
        let runtime_stats = Arc::new(Mutex::new(session.runtime_stats()));
        let worker_stats = Arc::clone(&runtime_stats);
        let (cmd_tx, cmd_rx) = tokio_mpsc::unbounded_channel::<WorkerEnvelope>();
        let worker_handle = thread::Builder::new()
            .name("lfm3-duplex-p1a-worker".into())
            .spawn(move || {
                run_session_worker_loop(session, cmd_rx, worker_stats);
            })
            .map_err(|e| DuplexError::Protocol(format!("spawn P1a session worker thread: {e}")))?;
        Ok(Self::from_channel_and_handle(
            cmd_tx,
            runtime_stats,
            worker_handle,
        ))
    }

    /// Convenience constructor building a weight-free [`LiveP1aSession`] over
    /// [`InMemoryP1aFrontModel`] + [`DirectProbGateScorer`] wrapped in [`WorkerSessionPort::spawn`].
    pub fn spawn_in_memory(
        front: InMemoryP1aFrontModel,
        gate_cfg: P1aGateConfigV2,
        speak_mode: SpeakMode,
        clause_cfg: ClauseAudioConfig,
        seed: u64,
        audio_temperature: f32,
    ) -> Result<Self> {
        let mut live = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(gate_cfg),
            speak_mode,
            clause_cfg,
            seed,
            audio_temperature,
        )?;
        live.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });
        Self::spawn(live)
    }
}

impl Drop for WorkerSessionPort {
    fn drop(&mut self) {
        // Close `worker_tx` FIRST so `run_session_worker_loop` observes `None`, exits cleanly,
        // and drops `LiveP1aSession` -> `P1aDuplexEngine` -> `SubprocessVocosV2Client`.
        if let Ok(mut tx_guard) = self.worker_tx.lock() {
            let _ = tx_guard.take();
        }
        if let Ok(mut handle_guard) = self.worker_thread.lock()
            && let Some(handle) = handle_guard.take()
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

impl SessionPort for WorkerSessionPort {
    fn execute(&self, action: SessionAction) -> SessionFuture<Result<SessionOutcome>> {
        // Synchronously enqueue onto the worker FIFO BEFORE returning the future so spawning
        // back-to-back actions never reorders them.
        let (reply, rx) = oneshot::channel();
        let tx_opt = self
            .worker_tx
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().cloned());
        let Some(tx) = tx_opt else {
            surrender_action_caps(action);
            return Box::pin(async { Err(DuplexError::Protocol("worker_channel_closed".into())) });
        };
        if let Err(tokio_mpsc::error::SendError(env)) = tx.send(WorkerEnvelope { action, reply }) {
            surrender_action_caps(env.action);
            return Box::pin(async { Err(DuplexError::Protocol("worker_channel_closed".into())) });
        }
        Box::pin(async move {
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn runtime_stats(&self) -> LiveSessionRuntimeStats {
        self.runtime_stats.lock().map(|s| *s).unwrap_or_default()
    }
}

struct ReadyMetadata {
    loop_depth: usize,
    barge_enc_dim: usize,
    tau_speak: f32,
    tau_bc: f32,
    tau_barge: f32,
    run_spec: P1aRunSpec,
    tools_enabled: bool,
    tool_count: usize,
    filler_clips: Vec<Vec<i16>>,
    thinking_filler_clips: Vec<Vec<i16>>,
}

/// Static server metadata advertised by `GET /api/health` and the WebSocket `ready` frame.
#[derive(Clone, Debug)]
pub struct P1aServerMetadata {
    pub model_name: String,
    pub gates_name: String,
    pub loop_depth: usize,
    pub barge_enc_dim: usize,
    pub tau_speak: f32,
    pub tau_bc: f32,
    pub tau_barge: f32,
    pub run_spec: P1aRunSpec,
    pub live_mic_conditioner_enabled: bool,
    pub tools_enabled: bool,
    pub tool_count: usize,
}

fn build_health_payload(meta: &P1aServerMetadata, snap: &HostHealthSnapshot) -> Value {
    serde_json::to_value(snap.to_health_response(meta)).unwrap_or_else(|_| json!({ "ok": false }))
}

fn harness_reload_error_reply(
    status: u16,
    reason: &'static str,
    reload_status: &str,
    err_msg: String,
    active_connections: Option<usize>,
    snap: &HostHarnessSnapshot,
) -> HttpJsonReply {
    let mut payload = json!({
        "ok": false,
        "status": reload_status,
        "error": err_msg,
        "harness_fingerprint": snap.harness.fingerprint(),
        "harness_name": snap.harness.name(),
        "harness_schema_version": snap.harness.schema_version(),
        "harness_profile": snap.harness_profile.as_ref().map(|p| p.display().to_string()),
        "harness_reload_count": snap.reload_count,
    });
    if let Some(active) = active_connections {
        payload["active_connections"] = json!(active);
    }
    HttpJsonReply {
        status,
        reason,
        payload,
    }
}

async fn handle_harness_reload_http(host: DuplexSessionHostHandle, body: Vec<u8>) -> HttpJsonReply {
    match host.reload_harness_from_http_body(body).await {
        Ok(report) => HttpJsonReply {
            status: 200,
            reason: "OK",
            payload: json!({
                "ok": true,
                "status": "reloaded",
                "harness_fingerprint": report.snapshot.harness.fingerprint(),
                "harness_name": report.snapshot.harness.name(),
                "harness_schema_version": report.snapshot.harness.schema_version(),
                "harness_profile": report.snapshot.harness_profile.as_ref().map(|p| p.display().to_string()),
                "harness_reload_count": report.snapshot.reload_count,
                "prefix_revision": report.prefix_revision,
                "backchannel_clip_count": report.backchannel_clip_count,
                "tool_filler_count": report.tool_filler_count,
                "thinking_filler_count": report.thinking_filler_count,
                "first_clause_max_chars": report.snapshot.first_clause_max_chars,
                "clause_max_chars": report.snapshot.clause_max_chars,
            }),
        },
        Err(HostReloadError::HostBusy {
            active_connections,
            message,
            snapshot,
        }) => harness_reload_error_reply(
            409,
            "Conflict",
            "rejected_busy",
            message,
            Some(active_connections),
            &snapshot,
        ),
        Err(HostReloadError::BadRequest { message, snapshot }) => {
            harness_reload_error_reply(400, "Bad Request", "failed", message, None, &snapshot)
        }
        Err(HostReloadError::WorkerFailed { message, snapshot }) => harness_reload_error_reply(
            500,
            "Internal Server Error",
            "failed",
            message,
            None,
            &snapshot,
        ),
        Err(HostReloadError::HostClosed) => HttpJsonReply {
            status: 503,
            reason: "Service Unavailable",
            payload: json!({
                "ok": false,
                "status": "failed",
                "error": "duplex session host is shutting down",
            }),
        },
    }
}

struct ActiveConnGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

async fn handle_client_async(
    stream: TokioTcpStream,
    meta: Arc<P1aServerMetadata>,
    host: DuplexSessionHostHandle,
) {
    let _ = stream.set_nodelay(true);
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = TokioBufReader::new(read_half);

    let host_for_health = host.clone();
    let meta_for_health = Arc::clone(&meta);
    let host_for_reload = host.clone();
    if let Some(ws_key) = serve_http_or_validate_ws_upgrade_with_reload(
        &mut reader,
        &mut write_half,
        move || async move {
            match host_for_health.health_snapshot().await {
                Ok(snap) => build_health_payload(&meta_for_health, &snap),
                Err(_) => json!({ "ok": false, "error": "duplex session host is closed" }),
            }
        },
        move |body| handle_harness_reload_http(host_for_reload, body),
    )
    .await
    {
        if write_ws_handshake_async(&mut write_half, &ws_key)
            .await
            .is_err()
        {
            return;
        }
        let transport: Box<dyn DuplexAudioTransport> =
            Box::new(WebSocketBrowserAdapter::new(reader, write_half));
        if let Ok(attached) = host
            .attach_session(transport, SessionAttachMeta::websocket())
            .await
        {
            let _ = attached.wait().await;
        }
    }
}

/// Runs the `tokio` HTTP/1.1 + RFC 6455 WebSocket accept loop on a bound `tokio::net::TcpListener`
/// over any 2-entry-point [`SessionPort`] implementation.
#[cfg(test)]
pub async fn serve_p1a_async(
    listener: TokioTcpListener,
    meta: P1aServerMetadata,
    session: Arc<dyn SessionPort>,
    log_file: Option<PathBuf>,
    shutdown: Option<watch::Receiver<bool>>,
) -> Result<()> {
    serve_p1a_async_with_tools(
        listener,
        meta,
        session,
        Arc::new(ExecutionRuntime::default()),
        P1aHostServices::default(),
        log_file,
        shutdown,
    )
    .await
}

/// Runs the `tokio` HTTP/1.1 + RFC 6455 WebSocket accept loop with an explicit
/// [`ExecutionRuntime`] and [`P1aHostServices`] backed by the single-owner [`DuplexSessionHost`].
pub async fn serve_p1a_async_with_tools(
    listener: TokioTcpListener,
    meta: P1aServerMetadata,
    session: Arc<dyn SessionPort>,
    exec_runtime: Arc<ExecutionRuntime>,
    host_services: P1aHostServices,
    log_file: Option<PathBuf>,
    mut shutdown: Option<watch::Receiver<bool>>,
) -> Result<()> {
    let meta = Arc::new(meta);
    let (host, host_task) = DuplexSessionHost::spawn(
        (*meta).clone(),
        session,
        exec_runtime,
        host_services,
        log_file,
    )?;
    let active_tcp_conns = Arc::new(AtomicUsize::new(0));

    loop {
        if shutdown.as_ref().is_some_and(|rx| *rx.borrow()) {
            break;
        }
        let accept_res = tokio::select! {
            biased;
            _ = async {
                if let Some(rx) = shutdown.as_mut() {
                    while !*rx.borrow_and_update() {
                        if rx.changed().await.is_err() {
                            break;
                        }
                    }
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                break;
            }
            res = listener.accept() => res,
        };
        let (mut stream, _) = match accept_res {
            Ok(conn) => conn,
            Err(err) => {
                eprintln!("[lfm3-duplex serve-p1a] accept error: {err}");
                continue;
            }
        };
        if shutdown.as_ref().is_some_and(|rx| *rx.borrow()) {
            break;
        }
        let prev = active_tcp_conns.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_CONCURRENT_CONNS {
            active_tcp_conns.fetch_sub(1, Ordering::AcqRel);
            write_service_unavailable_async(&mut stream).await;
            continue;
        }
        let conn_guard = ActiveConnGuard {
            counter: Arc::clone(&active_tcp_conns),
        };
        let meta_clone = Arc::clone(&meta);
        let host_clone = host.clone();
        tokio::spawn(async move {
            let _guard = conn_guard;
            handle_client_async(stream, meta_clone, host_clone).await;
        });
    }

    let _ = host.shutdown().await;
    let _ = host_task.await;
    Ok(())
}

fn build_p1a_tokio_runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .thread_name("lfm3-duplex-p1a-rt")
        .enable_all()
        .build()
        .map_err(|e| DuplexError::Protocol(format!("build tokio runtime: {e}")))
}

/// Runs the `tokio` HTTP/1.1 + RFC 6455 WebSocket accept loop on a standard `std::net::TcpListener`
/// over any [`SessionPort`] implementation.
#[cfg(test)]
pub fn serve_p1a_listener(
    listener: TcpListener,
    meta: P1aServerMetadata,
    session: Arc<dyn SessionPort>,
    log_file: Option<PathBuf>,
    shutdown: Option<Arc<AtomicBool>>,
) -> Result<()> {
    listener
        .set_nonblocking(true)
        .map_err(|e| DuplexError::Protocol(format!("set listener nonblocking: {e}")))?;
    let rt = build_p1a_tokio_runtime()?;
    rt.block_on(async move {
        let tokio_listener = TokioTcpListener::from_std(listener)
            .map_err(|e| DuplexError::Protocol(format!("adopt std TcpListener into tokio: {e}")))?;
        let shutdown_rx = shutdown.map(|flag| {
            let (tx, rx) = watch::channel(flag.load(Ordering::Acquire));
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(Duration::from_millis(10));
                loop {
                    tick.tick().await;
                    if flag.load(Ordering::Acquire) {
                        let _ = tx.send(true);
                        break;
                    }
                    if tx.is_closed() {
                        break;
                    }
                }
            });
            rx
        });
        serve_p1a_async(tokio_listener, meta, session, log_file, shutdown_rx).await
    })
}

/// Drives a single transport-neutral full-duplex session over any [`DuplexAudioTransport`]
/// (`MacOsCoreAudioVpioAdapter`, `InMemoryChannelTransportAdapter`, or `WebSocketBrowserAdapter`)
/// through the single-owner [`DuplexSessionHost`] actor, reusing the exact same unified
/// `tokio::select!` pump as `serve-p1a` and returning `DuplexHost<IdleHost, RuntimePolicyHook>`.
#[allow(clippy::too_many_arguments)]
pub async fn run_live_native_session_with_transport(
    host: DuplexHost<IdleHost, RuntimePolicyHook>,
    meta: &P1aServerMetadata,
    session: Arc<dyn SessionPort>,
    exec_runtime: Arc<ExecutionRuntime>,
    host_services: P1aHostServices,
    transport: Box<dyn DuplexAudioTransport>,
    log_file: Option<PathBuf>,
    mut shutdown: Option<watch::Receiver<bool>>,
) -> Result<(
    DuplexHost<IdleHost, RuntimePolicyHook>,
    LiveNativeSessionReport,
)> {
    let (handle, host_task) = DuplexSessionHost::spawn_with_host(
        host,
        meta.clone(),
        session,
        exec_runtime,
        host_services,
        log_file,
    )?;
    let attached = handle
        .attach_session(transport, SessionAttachMeta::live_native())
        .await?;
    let mut completion_rx = attached.into_completion();
    let report = tokio::select! {
        biased;
        res = &mut completion_rx => {
            let _ = handle.shutdown().await;
            res.map_err(|_| DuplexError::Protocol("duplex session completion dropped".into()))??
        }
        _ = async {
            if let Some(rx) = shutdown.as_mut() {
                while !*rx.borrow_and_update() {
                    if rx.changed().await.is_err() {
                        break;
                    }
                }
            } else {
                std::future::pending::<()>().await;
            }
        } => {
            let _ = handle.shutdown().await;
            completion_rx
                .await
                .map_err(|_| DuplexError::Protocol("duplex session completion dropped".into()))??
        }
    };
    let idle_host = host_task
        .await
        .map_err(|e| DuplexError::Protocol(format!("duplex session host join failed: {e}")))?;
    Ok((idle_host, report))
}

struct BootstrappedP1aRuntime {
    rt: tokio::runtime::Runtime,
    meta: P1aServerMetadata,
    session: Arc<dyn SessionPort>,
    exec_runtime: Arc<ExecutionRuntime>,
    host_services: P1aHostServices,
    effective_log_file: Option<PathBuf>,
    mcp_manager: Option<McpClientManager>,
    ready_loop_depth: usize,
    ready_tools_enabled: bool,
    ready_tool_count: usize,
    ready_audio_temperature: f32,
}

fn bootstrap_p1a_runtime(
    banner_tag: &'static str,
    capture_profile: CaptureProfile,
    config: DuplexRuntimeConfig,
) -> Result<BootstrappedP1aRuntime> {
    let DuplexRuntimeConfig {
        model_dir,
        gates_path,
        device,
        run_spec,
        live_mic_conditioner,
        tools_enabled,
        mcp_config,
        backend_delegation,
        acp,
        acp_prewarm,
        log_file,
        dump_route_features,
        flywheel_dir,
        no_flywheel_audio,
        flywheel_audio_max_mb,
        asr_sidecar_model,
        asr_sidecar_backend,
        asr_sidecar_isolation,
        voice_mem,
        voiceprint,
        speaker_model,
        vocoder_sidecar,
    } = config;
    #[cfg(not(feature = "native"))]
    let _ = (asr_sidecar_backend, asr_sidecar_isolation);
    run_spec.validate()?;
    let worker_policy = run_spec.front_model_policy()?;
    let speaker_gate_cfg = SpeakerGateConfig::from_optional_paths(
        voiceprint.as_deref(),
        speaker_model.as_deref(),
        SpeakerGateSettings::default(),
    )?;
    let speaker_gate_enabled = speaker_gate_cfg.is_enabled();
    let mut acoustic_frontend =
        AcousticFrontEnd::with_speaker_gate(capture_profile, speaker_gate_cfg)?;
    if !live_mic_conditioner.enabled {
        acoustic_frontend.set_conditioner_config(LiveMicConditionerConfig::disabled());
    }
    let effective_conditioner_enabled = acoustic_frontend.conditioner_enabled();
    eprintln!(
        "[lfm3-duplex {banner_tag}] AcousticFrontEnd profile={} conditioner={} speaker_gate={} barge_ring_cap={}",
        capture_profile.as_str(),
        effective_conditioner_enabled,
        speaker_gate_enabled,
        acoustic_frontend.required_barge_ring_capacity(),
    );
    let startup_harness = run_spec.load_execution_harness()?;
    let runtime_policy = RuntimePolicyHook::from_optional_path(voice_mem.as_deref())?;
    if let Some((left_cnt, right_cnt)) = runtime_policy.voice_mem_counts() {
        eprintln!(
            "[lfm3-duplex {banner_tag}] Mounted VoiceMemPolicyHook from {} (left_entity={}, right_persona={})",
            voice_mem
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            left_cnt,
            right_cnt,
        );
    }

    let rt = build_p1a_tokio_runtime()?;
    let mut tool_registry = if tools_enabled {
        ToolRegistry::with_builtins_and_acp(acp.is_enabled())
    } else {
        ToolRegistry::new()
    };
    let mcp_manager = if tools_enabled && let Some(ref mcp_path) = mcp_config {
        let mgr = rt.block_on(McpClientManager::connect_from_path(mcp_path))?;
        let added = mgr.register_into(&mut tool_registry);
        eprintln!(
            "[lfm3-duplex {banner_tag}] Connected {} MCP server(s) from {} ({added} tool(s), total={})",
            mgr.server_count(),
            mcp_path.display(),
            tool_registry.len(),
        );
        Some(mgr)
    } else {
        None
    };
    let mcp_server_count = mcp_manager
        .as_ref()
        .map_or(0, McpClientManager::server_count);
    let tool_registry = Arc::new(tool_registry);

    let runtime_stats = Arc::new(Mutex::new(LiveSessionRuntimeStats::default()));
    let worker_stats = Arc::clone(&runtime_stats);

    let (cmd_tx, cmd_rx) = tokio_mpsc::unbounded_channel::<WorkerEnvelope>();
    let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<ReadyMetadata>>(1);

    let tool_router_cfg = run_spec.tool_router_config();
    let tool_router_enabled = tools_enabled && tool_router_cfg.is_enabled();
    let unified_pre_speak_active =
        tool_router_enabled && tool_router_cfg.routing_mode == ToolRoutingMode::UnifiedPreSpeak;
    let worker_tools_enabled = tools_enabled;
    let worker_tool_specs = tool_registry.specs_for_front_model();
    let worker_tool_defs = compute_worker_tool_defs_for_harness(
        tools_enabled,
        &worker_tool_specs,
        tool_router_enabled,
        tool_router_cfg.routing_mode,
        &startup_harness,
    );

    let vocoder_client = if let Some(vocoder_cfg) = vocoder_sidecar {
        let client = Arc::new(crate::vocos_sidecar::SubprocessVocosV2Client::spawn(
            vocoder_cfg,
        )?);
        let st = client.stats();
        eprintln!(
            "[lfm3-duplex {banner_tag}] Spawned Vocos V2 sidecar (pid={}, device={}, sr={}Hz, hidden_dim={}, params={:.2}M, warmup={:.1}ms)",
            st.child_pid, st.device, st.sample_rate, st.hidden_dim, st.params_m, st.warmup_ms,
        );
        Some(client)
    } else {
        None
    };
    let vocoder_backend_label: &'static str = if vocoder_client.is_some() {
        "vocos_v2_sidecar"
    } else {
        "liquid_codec"
    };
    let vocoder_degraded_flag = vocoder_client.as_ref().map(|client| client.degraded_flag());

    let worker_model_dir = model_dir.clone();
    let worker_gates_path = gates_path.clone();
    let worker_device = device;
    let worker_run_spec = run_spec.clone();
    let worker_harness = Arc::clone(&startup_harness);
    // Move (do NOT clone) `vocoder_client` into the GPU worker thread so `P1aDuplexEngine`
    // owns the sole `Arc<SubprocessVocosV2Client>` and joining the worker thread on shutdown
    // or bootstrap unwind deterministically runs `SubprocessVocosV2Client::drop()`.
    let worker_vocoder_client = vocoder_client;

    let worker_handle = thread::Builder::new()
        .name("lfm3-duplex-p1a-gpu".into())
        .spawn(move || {
            let worker_precision = worker_run_spec.precision_value();
            let load_t0 = Instant::now();
            eprintln!(
                "[lfm3-duplex {banner_tag}] Loading model={} gates={} ({worker_precision:?}, device={worker_device:?}, policy={worker_policy}, tools_enabled={worker_tools_enabled}, harness={}#{})",
                worker_model_dir.display(),
                worker_gates_path.display(),
                worker_harness.name(),
                worker_harness.short_fingerprint(),
            );
            let mut engine = match P1aDuplexEngine::load_with_harness_and_vocoder(
                &worker_model_dir,
                &worker_gates_path,
                worker_precision,
                &worker_device,
                worker_policy,
                worker_harness,
                worker_vocoder_client,
            ) {
                Ok(engine) => engine,
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            if let Err(err) = engine.apply_run_spec(&worker_run_spec) {
                let _ = ready_tx.send(Err(err));
                return;
            }
            let live_bc_cooldown = worker_run_spec
                .effective_bc_cooldown_chunks(true, engine.gate_config().bc_cooldown_chunks);
            engine.set_bc_cooldown_chunks(live_bc_cooldown);
            if worker_tools_enabled
                && !worker_tool_defs.is_empty()
                && let Err(err) = engine.configure_tools(worker_tool_defs)
            {
                let _ = ready_tx.send(Err(err));
                return;
            }
            eprintln!(
                "[lfm3-duplex {banner_tag}] Loaded in {:.2}s (speak_mode={}, tools_enabled={}, kv_tools_mounted={}, unified_pre_speak={}, tool_count={}, barge_enc_dim={}, tau_speak={:.2}, tau_bc={:.2}, tau_barge={:.2}, audio_rep={:.2}/{}, text_rep={:.2})",
                load_t0.elapsed().as_secs_f64(),
                engine.speak_mode().as_str(),
                worker_tools_enabled,
                engine.tools_enabled(),
                unified_pre_speak_active,
                engine.tool_count(),
                engine.gate_config().enc_hidden_dim,
                engine.gate_config().tau_speak,
                engine.gate_config().tau_bc,
                engine.gate_config().tau_barge,
                engine.gate_config().audio_repetition_penalty,
                engine.gate_config().audio_repetition_window,
                engine.gate_config().text_repetition_penalty,
            );

            let warm_t0 = Instant::now();
            if let Err(err) = engine.warmup() {
                let _ = ready_tx.send(Err(err));
                return;
            }
            let effective_spec = engine.effective_run_spec(&worker_run_spec);
            let filler_clips = if worker_tools_enabled {
                match engine.prewarm_tool_filler_clips(effective_spec.seed) {
                    Ok(clips) => {
                        eprintln!(
                            "[lfm3-duplex {banner_tag}] Pre-warmed {} memory tool filler clip(s) in pure audio mode",
                            clips.len()
                        );
                        clips
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                }
            } else {
                Vec::new()
            };
            let thinking_filler_clips = match engine
                .prewarm_thinking_filler_clips(effective_spec.seed)
            {
                Ok(clips) => {
                    eprintln!(
                        "[lfm3-duplex {banner_tag}] Pre-warmed {} memory thinking filler clip(s) in pure audio mode",
                        clips.len()
                    );
                    clips
                }
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            eprintln!(
                "[lfm3-duplex {banner_tag}] Metal/Codec warmup complete in {:.2}s",
                warm_t0.elapsed().as_secs_f64()
            );

            let meta = ReadyMetadata {
                loop_depth: engine.guard().loop_depth,
                barge_enc_dim: engine.gate_config().enc_hidden_dim,
                tau_speak: engine.gate_config().tau_speak,
                tau_bc: engine.gate_config().tau_bc,
                tau_barge: engine.gate_config().tau_barge,
                run_spec: effective_spec.clone(),
                tools_enabled: worker_tools_enabled,
                tool_count: engine.tool_count(),
                filler_clips,
                thinking_filler_clips,
            };

            let session = match LiveP1aSession::new_with_acoustic(
                engine,
                acoustic_frontend,
                effective_spec.seed,
                effective_spec.audio_temperature,
            ) {
                Ok(mut s) => {
                    s.set_pre_speak_intercept(unified_pre_speak_active);
                    s
                }
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };

            if ready_tx.send(Ok(meta)).is_err() {
                return;
            }

            run_session_worker_loop(session, cmd_rx, worker_stats);
        })
        .map_err(|e| DuplexError::Protocol(format!("spawn P1a GPU worker thread: {e}")))?;

    // Bind `(cmd_tx, worker_handle)` immediately into `WorkerSessionPort` BEFORE `ready_rx.recv()`
    // or any subsequent fallible startup step so ANY `?` error unwind closes `cmd_tx` and joins
    // `lfm3-duplex-p1a-gpu`, deterministically reaping the Vocos V2 sidecar child.
    let session: Arc<dyn SessionPort> = Arc::new(WorkerSessionPort::from_channel_and_handle(
        cmd_tx,
        runtime_stats,
        worker_handle,
    ));

    let ready = ready_rx.recv().map_err(|_| {
        DuplexError::Protocol("P1a GPU worker exited before becoming ready".into())
    })??;

    let model_name = model_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| model_dir.display().to_string());
    let gates_name = gates_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| gates_path.display().to_string());

    let mut meta_run_spec = ready.run_spec.clone();
    meta_run_spec.first_clause_max_chars = run_spec.first_clause_max_chars;
    meta_run_spec.clause_max_chars = run_spec.clause_max_chars;

    let meta = P1aServerMetadata {
        model_name,
        gates_name,
        loop_depth: ready.loop_depth,
        barge_enc_dim: ready.barge_enc_dim,
        tau_speak: ready.tau_speak,
        tau_bc: ready.tau_bc,
        tau_barge: ready.tau_barge,
        run_spec: meta_run_spec,
        live_mic_conditioner_enabled: effective_conditioner_enabled,
        tools_enabled: ready.tools_enabled,
        tool_count: tool_registry.front_model_tool_count(),
    };
    let summary_coordinator = Arc::new(SessionSummaryCoordinator::with_harness(
        Some(backend_delegation.clone()),
        Arc::clone(&startup_harness),
    ));
    let tool_router: Arc<dyn ToolRouter> = if tools_enabled {
        Arc::new(SystemOneToolRouter::with_harness(
            tool_router_cfg.clone(),
            Arc::clone(&startup_harness),
        ))
    } else {
        Arc::new(SystemOneToolRouter::with_harness(
            ToolRouterConfig::disabled(),
            Arc::clone(&startup_harness),
        ))
    };
    let escalation_cfg = run_spec.model_escalation_config(
        &backend_delegation.base_url,
        backend_delegation.api_key.clone(),
    );
    let escalation_provider: Arc<dyn EscalationStreamProvider> =
        Arc::new(MagpieSseEscalationProvider::with_harness(
            escalation_cfg.clone(),
            Arc::clone(&startup_harness),
        ));
    // Gate Tier 2B ACP strictly behind `tools_enabled` (`--no-tools` disables ACP completely
    // so an unreachable worker is never spawned and `/api/health` reports `acp_enabled: false`).
    let effective_acp = if tools_enabled {
        acp
    } else {
        AcpConfig::default()
    };
    let acp_enabled = effective_acp.is_enabled();
    let acp_cmd_banner = effective_acp.command.clone();
    let exec_cfg = ExecutionRuntimeConfig {
        tools_enabled,
        escalation: escalation_cfg,
        delegation: backend_delegation,
        acp: effective_acp,
        summary_enabled: summary_coordinator.is_enabled(),
        ..ExecutionRuntimeConfig::default()
    }
    .with_consistent_tier1_budgets();
    let exec_runtime = Arc::new(
        ExecutionRuntime::builder()
            .config(exec_cfg)
            .harness(Arc::clone(&startup_harness))
            .registry(tool_registry)
            .tool_router(tool_router)
            .escalation_provider(escalation_provider)
            .summary_coordinator(summary_coordinator)
            .build()?,
    );
    if acp_enabled && acp_prewarm {
        let prewarm_t0 = Instant::now();
        rt.block_on(exec_runtime.prewarm_acp())?;
        eprintln!(
            "[lfm3-duplex {banner_tag}] Pre-warmed resident Tier 2B ACP worker ({}) in {:.1}ms",
            acp_cmd_banner,
            prewarm_t0.elapsed().as_secs_f64() * 1000.0,
        );
    }
    let (transcriber, sidecar_asr_enabled): (Arc<dyn TurnTranscriberPort>, bool) = if let Some(
        ref sidecar_dir,
    ) =
        asr_sidecar_model
    {
        #[cfg(feature = "native")]
        {
            let mut r2t2_cfg = crate::transcriber::R2t2SidecarConfig::new(sidecar_dir)
                .with_backend(asr_sidecar_backend);
            // Feed V19's already-synthesized Mandarin filler clips (24 kHz i16 -> 16 kHz f32)
            // into R2T2 startup warmup so real autoregressive token decoding + KV-cache kernels
            // compile before Cold Turn 1 with zero external audio fixtures.
            let warmup_speech_16k =
                build_r2t2_warmup_speech_16k(&ready.thinking_filler_clips, &ready.filler_clips);
            if !warmup_speech_16k.is_empty() {
                r2t2_cfg.warmup_pcm_16k = Some(warmup_speech_16k);
            }
            let use_subprocess = asr_sidecar_isolation.resolves_to_subprocess(asr_sidecar_backend);
            let (adapter, st): (
                Arc<dyn TurnTranscriberPort>,
                crate::transcriber::R2t2SidecarStats,
            ) = if use_subprocess {
                let sub = crate::transcriber::SubprocessR2t2AsrAdapter::load(r2t2_cfg)?;
                let st = sub.stats().clone();
                (Arc::new(sub), st)
            } else {
                let inproc = crate::transcriber::ParallelR2t2AsrAdapter::load(r2t2_cfg)?;
                let st = inproc.stats().clone();
                (Arc::new(inproc), st)
            };
            if let Some(pid) = st.child_pid {
                eprintln!(
                    "[lfm3-duplex {banner_tag}] Loaded parallel R2T2 ASR sidecar model={} (isolation={}, pid={}, backend={}, precision={:?}, load={:.1}ms, warmup={:.1}ms, warmup_tokens={})",
                    sidecar_dir.display(),
                    st.isolation_label,
                    pid,
                    st.backend_label,
                    st.precision,
                    st.load_ms,
                    st.warmup_ms,
                    st.warmup_tokens,
                );
            } else {
                eprintln!(
                    "[lfm3-duplex {banner_tag}] Loaded parallel R2T2 ASR sidecar model={} (isolation={}, backend={}, precision={:?}, thread={}, load={:.1}ms, warmup={:.1}ms, warmup_tokens={})",
                    sidecar_dir.display(),
                    st.isolation_label,
                    st.backend_label,
                    st.precision,
                    st.worker_thread_name,
                    st.load_ms,
                    st.warmup_ms,
                    st.warmup_tokens,
                );
            }
            (adapter, true)
        }
        #[cfg(not(feature = "native"))]
        {
            return Err(DuplexError::Protocol(format!(
                "--asr-sidecar-model {} requires the `native` feature",
                sidecar_dir.display()
            )));
        }
    } else {
        (Arc::new(LegacyFrontModelAsrAdapter::new()), false)
    };
    let (effective_log_file, effective_route_features, effective_flywheel_audio_dir) =
        resolve_flywheel_paths(
            flywheel_dir.as_deref(),
            log_file,
            dump_route_features,
            no_flywheel_audio,
        );
    let host_services = P1aHostServices {
        transcriber,
        sidecar_asr_enabled,
        sidecar_asr_timeout_ms: DEFAULT_SIDECAR_ASR_TIMEOUT_MS,
        filler_cache: Arc::new(FillerAudioCache::from_tool_and_thinking_clips_with_harness(
            ready.filler_clips,
            ready.thinking_filler_clips,
            &startup_harness,
        )),
        filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
        confirmation_timeout: Duration::from_secs(DEFAULT_CONFIRMATION_TIMEOUT_SECS),
        mcp_server_count,
        announcement_idle_ms: PROACTIVE_ANNOUNCEMENT_IDLE_MS,
        dump_route_features: effective_route_features,
        flywheel_audio_dir: effective_flywheel_audio_dir,
        flywheel_audio_max_mb: flywheel_audio_max_mb.max(1),
        harness: startup_harness,
        policy: runtime_policy,
        vocoder_backend: vocoder_backend_label,
        vocoder_degraded_flag,
    };

    Ok(BootstrappedP1aRuntime {
        rt,
        meta,
        session,
        exec_runtime,
        host_services,
        effective_log_file,
        mcp_manager,
        ready_loop_depth: ready.loop_depth,
        ready_tools_enabled: ready.tools_enabled,
        ready_tool_count: ready.tool_count,
        ready_audio_temperature: ready.run_spec.audio_temperature,
    })
}

/// Downsamples V19's in-memory 24 kHz i16 Mandarin speech clips to 16 kHz f32 (exact 3:2 linear
/// interpolation with brief 160 ms inter-clip silences) for R2T2 real-speech Metal kernel warmup.
#[cfg(feature = "native")]
fn build_r2t2_warmup_speech_16k(
    thinking_clips_24k: &[Vec<i16>],
    tool_clips_24k: &[Vec<i16>],
) -> Vec<f32> {
    let mut out = Vec::new();
    for clip in thinking_clips_24k.iter().chain(tool_clips_24k.iter()) {
        if clip.len() < 3 {
            continue;
        }
        let n_out = (clip.len() * 2) / 3;
        out.reserve(n_out + 2_560);
        for i in 0..n_out {
            let pos = (i as f64) * 1.5;
            let idx = (pos.floor() as usize).min(clip.len() - 1);
            let next = (idx + 1).min(clip.len() - 1);
            let frac = (pos - (idx as f64)) as f32;
            let s0 = f32::from(clip[idx]) / 32768.0;
            let s1 = f32::from(clip[next]) / 32768.0;
            out.push(s0 + (s1 - s0) * frac);
        }
        out.resize(out.len() + 2_560, 0.0_f32);
    }
    out
}

/// Loads static-merged `V14c` + `P1aGatesV2` on a dedicated serialized blocking GPU worker thread,
/// runs Metal/Codec warmup, prints `READY http://<host>:<port>`, and serves the real-time
/// `tokio` WebSocket + Browser AEC voice console indefinitely.
pub fn serve_p1a(config: P1aServerConfig) -> Result<()> {
    let P1aServerConfig { runtime, transport } = config;
    let boot = bootstrap_p1a_runtime("serve-p1a", CaptureProfile::BrowserWebRtcAec, runtime)?;

    let bind_addr = format!("{}:{}", transport.host, transport.port);
    let log_file_for_msg = boot
        .effective_log_file
        .as_ref()
        .map(|p| p.display().to_string());
    let host = transport.host;
    let port = transport.port;
    let log_file = boot.effective_log_file;
    let mcp_server_count = boot.host_services.mcp_server_count;
    let mcp_manager = boot.mcp_manager;
    boot.rt.block_on(async move {
        let listener = TokioTcpListener::bind(&bind_addr)
            .await
            .map_err(|e| DuplexError::Protocol(format!("bind {bind_addr}: {e}")))?;
        eprintln!(
            "[lfm3-duplex serve-p1a] Ready (tokio runtime, loop_depth={}, tools_enabled={}, tool_count={}, mcp_servers={}, audio_temperature={:.2}, voice_mem={}, log_file={:?}, ws=ws://{host}:{port}/ws)",
            boot.ready_loop_depth,
            boot.ready_tools_enabled,
            boot.ready_tool_count,
            mcp_server_count,
            boot.ready_audio_temperature,
            boot.host_services.policy.is_voice_mem_enabled(),
            log_file_for_msg,
        );
        println!("READY http://{host}:{port}");
        let _ = std::io::stdout().flush();

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let signal_task = tokio::spawn(async move {
            #[cfg(unix)]
            {
                use tokio::signal::unix::{SignalKind, signal};
                let mut sigterm = signal(SignalKind::terminate()).ok();
                let should_shutdown = tokio::select! {
                    res = tokio::signal::ctrl_c() => {
                        if res.is_ok() {
                            eprintln!("[lfm3-duplex serve-p1a] SIGINT received, shutting down cleanly...");
                            true
                        } else {
                            false
                        }
                    }
                    sig = async {
                        if let Some(ref mut s) = sigterm {
                            s.recv().await
                        } else {
                            std::future::pending::<Option<()>>().await
                        }
                    } => {
                        if sig.is_some() {
                            eprintln!("[lfm3-duplex serve-p1a] SIGTERM received, shutting down cleanly...");
                            true
                        } else {
                            false
                        }
                    }
                };
                if should_shutdown {
                    let _ = shutdown_tx.send(true);
                }
            }
            #[cfg(not(unix))]
            {
                if tokio::signal::ctrl_c().await.is_ok() {
                    eprintln!("[lfm3-duplex serve-p1a] Ctrl+C received, shutting down cleanly...");
                    let _ = shutdown_tx.send(true);
                }
            }
        });

        let res = serve_p1a_async_with_tools(
            listener,
            boot.meta,
            boot.session,
            boot.exec_runtime,
            boot.host_services,
            log_file,
            Some(shutdown_rx),
        )
        .await;
        signal_task.abort();
        if let Some(mgr) = mcp_manager {
            mgr.shutdown().await;
        }
        res
    })
}

/// Launches the browser-free native macOS CoreAudio `VoiceProcessingIO` full-duplex resident
/// runtime (`lfm3-duplex live-native`, `#83`), reusing the exact same single-owner
/// `DuplexSessionHost` + `TurnStateCore` + `SessionPort` + `MacOsCoreAudioVpioAdapter` +
/// `VoiceMemPolicyHook` stack with graceful Ctrl+C shutdown.
pub fn live_native(config: LiveNativeConfig) -> Result<()> {
    config.runtime.run_spec.validate()?;
    let _ = config.runtime.run_spec.front_model_policy()?;
    #[cfg(not(target_os = "macos"))]
    {
        let _ = config;
        return Err(DuplexError::Protocol(
            "lfm3-duplex live-native requires macOS CoreAudio VoiceProcessingIO".into(),
        ));
    }

    #[cfg(target_os = "macos")]
    {
        let LiveNativeConfig { runtime, transport } = config;
        let vpio_cfg = transport.vpio;
        let capture_profile = CaptureProfile::from_native_aec_mode(vpio_cfg.aec_mode);
        let echo_guard_cfg = capture_profile.echo_guard_config();
        let boot = bootstrap_p1a_runtime("live-native", capture_profile, runtime)?;
        let log_file_for_msg = boot
            .effective_log_file
            .as_ref()
            .map(|p| p.display().to_string());
        let mcp_manager = boot.mcp_manager;
        let log_file = boot.effective_log_file;
        let host = DuplexHost::with_policy(
            Arc::clone(&boot.host_services.harness),
            &boot.meta.run_spec,
            Arc::clone(&boot.host_services.filler_cache),
            boot.host_services.policy.clone(),
        );

        boot.rt.block_on(async move {
            let transport = MacOsCoreAudioVpioAdapter::open(vpio_cfg)?;
            let info = transport.info();
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let ctrl_c_task = tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    eprintln!("[lfm3-duplex live-native] Ctrl+C received, shutting down cleanly...");
                    let _ = shutdown_tx.send(true);
                }
            });

            eprintln!(
                "[lfm3-duplex live-native] Ready (CoreAudio {} in_sr={}Hz out_sr={}Hz hardware_aec={} vpio_agc={} uplink_cap={} playback_cap={} samples, echo_guard=[min_resid={:.1}dB fast_resid={:.1}dB fast_corr<{:.2}], loop_depth={}, tools_enabled={}, tool_count={}, voice_mem={}, log_file={:?})",
                info.aec_mode.as_str(),
                info.device_sample_rate_hz,
                info.output_sample_rate_hz,
                info.hardware_aec_enabled,
                info.vpio_agc_enabled,
                info.uplink_capacity_chunks,
                info.playback_capacity_samples,
                echo_guard_cfg.min_live_barge_resid_rms_db,
                echo_guard_cfg.fast_barge_resid_rms_db,
                echo_guard_cfg.fast_barge_max_corr,
                boot.ready_loop_depth,
                boot.ready_tools_enabled,
                boot.ready_tool_count,
                boot.host_services.policy.is_voice_mem_enabled(),
                log_file_for_msg,
            );
            println!(
                "READY native://coreaudio-{} sr={}Hz out_sr={}Hz aec={}",
                info.aec_mode.as_str(),
                info.device_sample_rate_hz,
                info.output_sample_rate_hz,
                info.hardware_aec_enabled
            );
            let _ = std::io::stdout().flush();

            let res = run_live_native_session_with_transport(
                host,
                &boot.meta,
                boot.session,
                boot.exec_runtime,
                boot.host_services,
                Box::new(transport),
                log_file,
                Some(shutdown_rx),
            )
            .await;
            ctrl_c_task.abort();
            if let Some(mgr) = mcp_manager {
                mgr.shutdown().await;
            }
            let (_idle_host, report) = res?;
            eprintln!(
                "[lfm3-duplex live-native] Exited cleanly reason={} chunks={} dropped={} turns={} flushes={}",
                report.exit_reason,
                report.chunks_received,
                report.uplink_dropped_chunks_total,
                report.last_turn_id,
                report.flushes_executed,
            );
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        background_tasks::DELEGATE_BACKGROUND_TOOL_NAME,
        http_codec::{pcm_f32_to_le_i16_bytes, read_http_head_async, write_json_response_async},
        live_history::LiveHistoryEntry,
        model_escalation::{EscalationRequest, EscalationStreamEvent, ModelEscalationConfig},
        p1a_protocol::{
            AsyncTaskStatus, P1aHealthResponse, P1aServerMessage, ToolExecMode, ToolSideEffect,
        },
        p1a_run_spec::{P1aBackend, P1aPrecision},
        p1a_stepper::{ScriptedChunkSignal, ScriptedSpeakStep, ScriptedUtterance},
        p1a_transport::write_ws_close_async,
        protocol::{
            AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, CHUNK_MS,
        },
        tool_router::REQUEST_TOOL_TRIGGER_NAME,
        tool_runtime::CANCELLED_BARGE_IN_TOOL_RESPONSE,
    };
    use std::{
        collections::{BTreeMap, BTreeSet, VecDeque},
        io::{BufReader, Cursor, Read},
        net::TcpStream,
        time::{SystemTime, UNIX_EPOCH},
    };
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::tcp::{OwnedReadHalf, OwnedWriteHalf},
    };

    fn test_gate_cfg() -> P1aGateConfigV2 {
        P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 4.0,
            tau_barge: 0.60,
            ..P1aGateConfigV2::default()
        }
    }

    fn test_sil_f32() -> Vec<f32> {
        vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]
    }

    fn test_voiced_f32() -> Vec<f32> {
        (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                0.30 * (2.0 * std::f32::consts::PI * (240.0 + 420.0 * t) * t).sin()
            })
            .collect()
    }

    fn test_sil_bytes() -> Vec<u8> {
        pcm_f32_to_le_i16_bytes(&test_sil_f32())
    }

    fn test_voiced_bytes() -> Vec<u8> {
        pcm_f32_to_le_i16_bytes(&test_voiced_f32())
    }

    fn push_turn_onset_signals(signals: &mut Vec<ScriptedChunkSignal>, with_initial_sil: bool) {
        if with_initial_sil {
            signals.push(ScriptedChunkSignal::default());
            signals.push(ScriptedChunkSignal::default());
        }
        signals.push(ScriptedChunkSignal::default());
        signals.push(ScriptedChunkSignal::default());
        signals.push(ScriptedChunkSignal {
            p_bc: 0.04,
            p_spk: 0.92,
            p_barge: 0.0,
        });
    }

    fn spawn_real_test_port(
        front: InMemoryP1aFrontModel,
        pre_speak_intercept: bool,
        audio_temperature: f32,
    ) -> Arc<WorkerSessionPort> {
        let mut live = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(test_gate_cfg()),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            audio_temperature,
        )
        .expect("build real LiveP1aSession");
        live.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });
        live.set_pre_speak_intercept(pre_speak_intercept);
        Arc::new(WorkerSessionPort::spawn(live).expect("spawn real worker"))
    }

    async fn fetch_ctx_test(
        port: &WorkerSessionPort,
        max_turns: usize,
    ) -> crate::live_session::ConversationContextSnapshot {
        match port
            .execute(SessionAction::FetchConversationContext {
                purpose: crate::turn_core::ContextPurpose::UnifiedPreSpeakRoute {
                    route_id: 0,
                    turn_epoch: crate::turn_core::TurnEpoch(0),
                },
                max_turns,
            })
            .await
            .expect("fetch conversation context")
        {
            SessionOutcome::ConversationContextFetched { snapshot, .. } => snapshot,
            _ => panic!("expected ConversationContextFetched"),
        }
    }

    async fn speak_direct_seed_test(
        port: &WorkerSessionPort,
        user_text: String,
    ) -> Option<crate::live_session::LiveP1aChunkOutput> {
        let mut core =
            crate::turn_core::TurnStateCore::new(crate::turn_core::TurnCoreConfig::default());
        let cap = core.mint_speak_cap_at_current_epoch_for_test(0);
        match port
            .execute(SessionAction::SpeakDirectFallback { cap, user_text })
            .await
            .expect("speak direct")
        {
            SessionOutcome::DirectSpeakOnset { output, .. } => output,
            _ => panic!("expected DirectSpeakOnset"),
        }
    }

    fn spawn_idle_test_port(audio_temperature: f32) -> Arc<WorkerSessionPort> {
        spawn_real_test_port(InMemoryP1aFrontModel::new([], []), false, audio_temperature)
    }

    async fn send_turn_onset_ws(ws: &mut AsyncTestWsClient, with_initial_sil: bool) {
        let sil = test_sil_bytes();
        let voiced = test_voiced_bytes();
        if with_initial_sil {
            for _ in 0..2 {
                ws.send_binary(&sil).await;
                let _ = ws.recv_server_msg().await;
            }
        }
        for _ in 0..2 {
            ws.send_binary(&voiced).await;
            let _ = ws.recv_server_msg().await;
        }
        ws.send_binary(&sil).await;
    }

    fn read_ws_message_sync<R: Read>(reader: &mut R) -> std::io::Result<Option<WsMessage>> {
        let mut frag_opcode: Option<u8> = None;
        let mut frag_buf: Vec<u8> = Vec::new();
        loop {
            let mut hdr = [0u8; 2];
            match reader.read_exact(&mut hdr) {
                Ok(()) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::UnexpectedEof
                            | std::io::ErrorKind::ConnectionReset
                            | std::io::ErrorKind::BrokenPipe
                    ) =>
                {
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
            let fin = (hdr[0] & 0x80) != 0;
            let opcode = hdr[0] & 0x0F;
            let masked = (hdr[1] & 0x80) != 0;
            let len7 = hdr[1] & 0x7F;
            let payload_len: usize = match len7 {
                0..=125 => usize::from(len7),
                126 => {
                    let mut ext = [0u8; 2];
                    reader.read_exact(&mut ext)?;
                    usize::from(u16::from_be_bytes(ext))
                }
                127 => {
                    let mut ext = [0u8; 8];
                    reader.read_exact(&mut ext)?;
                    usize::try_from(u64::from_be_bytes(ext)).unwrap()
                }
                _ => unreachable!(),
            };
            let mask_key = if masked {
                let mut mk = [0u8; 4];
                reader.read_exact(&mut mk)?;
                Some(mk)
            } else {
                None
            };
            let mut payload = vec![0u8; payload_len];
            if payload_len > 0 {
                reader.read_exact(&mut payload)?;
            }
            if let Some(mk) = mask_key {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= mk[i & 3];
                }
            }
            match opcode {
                0x8 => return Ok(Some(WsMessage::Close)),
                0x9 => return Ok(Some(WsMessage::Ping(payload))),
                0xA => return Ok(Some(WsMessage::Pong(payload))),
                0x1 | 0x2 if fin => {
                    return Ok(Some(if opcode == 0x1 {
                        WsMessage::Text(String::from_utf8(payload).unwrap())
                    } else {
                        WsMessage::Binary(payload)
                    }));
                }
                0x1 | 0x2 => {
                    frag_opcode = Some(opcode);
                    frag_buf = payload;
                }
                0x0 => {
                    frag_buf.extend_from_slice(&payload);
                    if fin {
                        return Ok(Some(if frag_opcode == Some(0x1) {
                            WsMessage::Text(String::from_utf8(frag_buf).unwrap())
                        } else {
                            WsMessage::Binary(frag_buf)
                        }));
                    }
                }
                other => panic!("unexpected opcode 0x{other:x}"),
            }
        }
    }

    #[test]
    fn rfc6455_websocket_accept_key_matches_official_vector() {
        // RFC 6455 Section 1.3 official example vector.
        assert_eq!(
            ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[tokio::test]
    async fn ws_frame_roundtrip_handles_masked_client_and_server_frames() {
        // 1. Server-to-client unmasked text + 16-bit binary frame (5,120 bytes = 160 ms PCM)
        let mut wire = Vec::new();
        write_ws_text_async(&mut wire, "{\"type\":\"ready\"}")
            .await
            .unwrap();
        let pcm_bytes = vec![0x2Au8; 5120];
        write_ws_binary_async(&mut wire, &pcm_bytes).await.unwrap();
        write_ws_pong_async(&mut wire, b"ok").await.unwrap();
        write_ws_close_async(&mut wire).await.unwrap();

        let mut cur = Cursor::new(wire);
        assert_eq!(
            read_ws_message_async(&mut cur).await.unwrap(),
            Some(WsMessage::Text("{\"type\":\"ready\"}".into()))
        );
        assert_eq!(
            read_ws_message_async(&mut cur).await.unwrap(),
            Some(WsMessage::Binary(pcm_bytes))
        );
        assert_eq!(
            read_ws_message_async(&mut cur).await.unwrap(),
            Some(WsMessage::Pong(b"ok".to_vec()))
        );
        assert_eq!(
            read_ws_message_async(&mut cur).await.unwrap(),
            Some(WsMessage::Close)
        );

        // 2. Masked fragmented client text frame
        let mask = [0x37u8, 0xFA, 0x21, 0x3D];
        let part1 = b"{\"type\":";
        let part2 = b"\"reset\"}";
        let mut masked_wire = Vec::new();
        // Fragment 1: FIN=0, opcode=0x1, MASK=1
        masked_wire.push(0x01);
        masked_wire.push(0x80 | (part1.len() as u8));
        masked_wire.extend_from_slice(&mask);
        for (i, &b) in part1.iter().enumerate() {
            masked_wire.push(b ^ mask[i & 3]);
        }
        // Fragment 2: FIN=1, opcode=0x0, MASK=1
        masked_wire.push(0x80);
        masked_wire.push(0x80 | (part2.len() as u8));
        masked_wire.extend_from_slice(&mask);
        for (i, &b) in part2.iter().enumerate() {
            masked_wire.push(b ^ mask[i & 3]);
        }
        let mut cur2 = Cursor::new(masked_wire);
        assert_eq!(
            read_ws_message_async(&mut cur2).await.unwrap(),
            Some(WsMessage::Text("{\"type\":\"reset\"}".into()))
        );
    }

    #[test]
    fn pcm_le_i16_roundtrip_preserves_range_and_rejects_odd_bytes() {
        let src = [-1.0_f32, -0.5, 0.0, 0.25, 0.9999];
        let raw = pcm_f32_to_le_i16_bytes(&src);
        assert_eq!(raw.len(), src.len() * 2);
        let decoded = pcm_le_i16_bytes_to_f32(&raw).unwrap();
        for (a, b) in src.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 2e-4, "mismatch: {a} vs {b}");
        }
        assert!(pcm_le_i16_bytes_to_f32(&[1, 2, 3]).is_err());
    }

    #[test]
    fn utc_iso8601_formats_epoch_and_known_date_accurately() {
        assert_eq!(format_utc_iso8601(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
        // 2026-12-27T15:30:45.123Z = 20814 days * 86400 + 15*3600 + 30*60 + 45 = 1_798_385_445s
        let ts = UNIX_EPOCH + Duration::from_secs(1_798_385_445) + Duration::from_millis(123);
        assert_eq!(format_utc_iso8601(ts), "2026-12-27T15:30:45.123Z");
    }

    #[tokio::test]
    async fn event_logger_and_health_payload_expose_observability_fields() {
        let log_path = std::env::temp_dir().join(format!(
            "lfm3_duplex_p1a_server_test_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&log_path);

        let logger = Arc::new(EventLogger::open(Some(log_path.clone())).unwrap());
        logger.log(1, "connected", json!({"speak_mode": "clause-audio"}));
        logger.log(1, "disconnected", json!({"reason": "client_close"}));

        let lines: Vec<String> = std::fs::read_to_string(&log_path)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(lines.len(), 2);
        let first: Value = serde_json::from_str(&lines[0]).unwrap();
        let second: Value = serde_json::from_str(&lines[1]).unwrap();
        assert_eq!(first["event"], "connected");
        assert!(first["ts"].as_str().unwrap().ends_with('Z'));
        assert_eq!(second["event"], "disconnected");
        assert_eq!(second["data"]["reason"], "client_close");

        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        signals.push(ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.96,
        });
        let utt = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("第一句", 2, false),
            ScriptedSpeakStep::chunk("第二句", 2, true),
        ]);
        let front = InMemoryP1aFrontModel::new(signals, [utt]);
        let session = spawn_real_test_port(front, false, 0.4);
        let mut core =
            crate::turn_core::TurnStateCore::new(crate::turn_core::TurnCoreConfig::default());
        let sil = test_sil_f32();
        let voiced = test_voiced_f32();
        let step_via_core =
            |core: &mut crate::turn_core::TurnStateCore, pcm: Vec<f32>, now_ms: u64| {
                let d = core.reduce(crate::turn_core::TurnEvent::Transport {
                    now_ms,
                    ingress: crate::turn_core::TransportIngress::AudioChunk16k {
                        pcm_16k: pcm,
                        inbound_queue_empty: true,
                    },
                });
                match d.effects.into_iter().next().unwrap() {
                    crate::turn_core::TurnEffect::Session(act) => act,
                    _ => panic!("expected SessionAction::StepChunk"),
                }
            };
        for c in 0..4u64 {
            let act = step_via_core(
                &mut core,
                if c < 2 { sil.clone() } else { voiced.clone() },
                c * 160,
            );
            let outcome = session.execute(act).await.unwrap();
            let _ = core.reduce(crate::turn_core::TurnEvent::SessionDone {
                now_ms: c * 160 + 10,
                outcome,
            });
        }
        // Chunk 4: SPEAK_ONSET (enters SPEAKING); chunk 5: YIELD_BARGE_IN (completed_turns=1, barge_in_total=1).
        let act4 = step_via_core(&mut core, sil, 640);
        let out4 = session.execute(act4).await.unwrap();
        let onset_ev = match &out4 {
            SessionOutcome::ChunkStepped { output, .. } => output.event.clone(),
            _ => None,
        };
        assert_eq!(onset_ev.as_deref(), Some("SPEAK_ONSET"));
        let _ = core.reduce(crate::turn_core::TurnEvent::SessionDone {
            now_ms: 650,
            outcome: out4,
        });

        let act5 = step_via_core(&mut core, voiced, 800);
        let out5 = session.execute(act5).await.unwrap();
        let barge_ev = match &out5 {
            SessionOutcome::ChunkStepped { output, .. } => output.event.clone(),
            _ => None,
        };
        assert_eq!(barge_ev.as_deref(), Some("YIELD_BARGE_IN"));
        let _ = core.reduce(crate::turn_core::TurnEvent::SessionDone {
            now_ms: 810,
            outcome: out5,
        });

        let exec_runtime = Arc::new(ExecutionRuntime::default());
        let host_services = P1aHostServices::default();
        let meta = P1aServerMetadata {
            model_name: "v19_merged_model".into(),
            gates_name: "gates.safetensors".into(),
            loop_depth: 1,
            barge_enc_dim: 2048,
            tau_speak: 0.48,
            tau_bc: 0.52,
            tau_barge: 0.60,
            run_spec: P1aRunSpec {
                backend: P1aBackend::Metal,
                precision: P1aPrecision::F16,
                speak_mode: SpeakMode::ClauseAudio,
                ..P1aRunSpec::default()
            },
            live_mic_conditioner_enabled: true,
            tools_enabled: true,
            tool_count: 1,
        };
        let (host_handle, host_task) = DuplexSessionHost::spawn(
            meta.clone(),
            session,
            exec_runtime,
            host_services,
            Some(log_path.clone()),
        )
        .unwrap();
        let health = build_health_payload(&meta, &host_handle.health_snapshot().await.unwrap());
        assert_eq!(health["ok"], true);
        assert_eq!(health["active_connections"], 0);
        assert_eq!(health["session_state"], "LISTENING");
        assert_eq!(health["completed_turns"], 1);
        assert_eq!(health["barge_in_total"], 1);
        assert_eq!(health["audio_rep_penalty"], json!(1.2f32));
        assert_eq!(health["audio_rep_window"], 64);
        assert_eq!(health["text_rep_penalty"], json!(1.1f32));
        assert_eq!(
            health["first_clause_max_chars"],
            crate::clause_audio::DEFAULT_FIRST_CLAUSE_MAX_CHARS
        );
        assert_eq!(
            health["clause_max_chars"],
            crate::clause_audio::DEFAULT_CLAUSE_MAX_CHARS
        );
        assert_eq!(health["log_file"], log_path.display().to_string());

        host_handle.shutdown().await.unwrap();
        let _ = host_task.await.unwrap();
        let _ = std::fs::remove_file(&log_path);
    }

    #[tokio::test]
    async fn health_and_ready_wire_json_preserve_exact_keys_and_values() {
        let meta = P1aServerMetadata {
            model_name: "v19_merged_model".into(),
            gates_name: "gates.safetensors".into(),
            loop_depth: 1,
            barge_enc_dim: 2048,
            tau_speak: 0.48,
            tau_bc: 0.52,
            tau_barge: 0.60,
            run_spec: P1aRunSpec {
                backend: P1aBackend::Metal,
                precision: P1aPrecision::F16,
                audio_temperature: 0.45,
                audio_rep_penalty: 1.25,
                audio_rep_window: 48,
                text_rep_penalty: 1.15,
                speak_mode: SpeakMode::ClauseAudio,
                first_clause_max_chars: 14,
                clause_max_chars: 22,
                seed: 77,
                allow_experimental_loop: false,
                max_loop_passes: 2,
                ..P1aRunSpec::default()
            },
            live_mic_conditioner_enabled: true,
            tools_enabled: true,
            tool_count: 1,
        };
        let (host_handle, host_task) = DuplexSessionHost::spawn(
            meta.clone(),
            spawn_idle_test_port(0.45),
            Arc::new(ExecutionRuntime::default()),
            P1aHostServices::default(),
            None,
        )
        .unwrap();

        let health = build_health_payload(&meta, &host_handle.health_snapshot().await.unwrap());
        host_handle.shutdown().await.unwrap();
        let _ = host_task.await.unwrap();
        let health_keys: BTreeSet<&str> = health
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let expected_health_keys: BTreeSet<&str> = [
            "ok",
            "protocol",
            "model",
            "gates",
            "backend",
            "precision",
            "loop_depth",
            "barge_enc_dim",
            "audio_in_sample_rate",
            "audio_out_sample_rate",
            "chunk_ms",
            "audio_temperature",
            "audio_rep_penalty",
            "audio_rep_window",
            "text_rep_penalty",
            "first_clause_max_chars",
            "clause_max_chars",
            "speak_mode",
            "live_mic_conditioner",
            "tau_speak",
            "tau_bc",
            "tau_barge",
            "ws_path",
            "active_connections",
            "session_state",
            "completed_turns",
            "echo_suppressed_total",
            "barge_in_total",
            "log_file",
            "tools_enabled",
            "tool_count",
            "mcp_server_count",
            "background_tasks_running",
            "pending_announcements",
            "tool_router_enabled",
            "tool_routing_mode",
            "escalation_enabled",
            "escalation_model",
            "acp_enabled",
            "acp_mode",
            "harness_fingerprint",
            "harness_name",
            "harness_schema_version",
            "harness_profile",
            "harness_reload_count",
            "harness_last_reload_status",
            "harness_last_reload_error",
            "vocoder_backend",
            "vocoder_degraded",
        ]
        .into_iter()
        .collect();
        assert_eq!(health_keys, expected_health_keys);
        assert_eq!(health["vocoder_backend"], "liquid_codec");
        assert_eq!(health["vocoder_degraded"], false);
        assert_eq!(
            health["harness_fingerprint"],
            ExecutionHarness::shared_default().fingerprint()
        );
        assert_eq!(health["harness_reload_count"], 0);
        assert_eq!(health["harness_last_reload_status"], "initial");
        assert!(health["harness_last_reload_error"].is_null());
        assert_eq!(health["tools_enabled"], true);
        assert_eq!(health["tool_count"], 1);
        assert_eq!(health["mcp_server_count"], 0);
        assert_eq!(health["background_tasks_running"], 0);
        assert_eq!(health["pending_announcements"], 0);
        assert_eq!(health["backend"], "metal");
        assert_eq!(health["precision"], "f16");
        assert_eq!(health["audio_temperature"], json!(0.45f32));
        assert_eq!(health["audio_rep_penalty"], json!(1.25f32));
        assert_eq!(health["audio_rep_window"], 48);
        assert_eq!(health["text_rep_penalty"], json!(1.15f32));
        assert_eq!(health["first_clause_max_chars"], 14);
        assert_eq!(health["clause_max_chars"], 22);
        assert_eq!(health["speak_mode"], "clause-audio");

        let ready = build_ready_message(&meta, 0.45, 3);
        let ready_val: Value = serde_json::to_value(&ready).unwrap();
        let ready_keys: BTreeSet<&str> = ready_val
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let expected_ready_keys: BTreeSet<&str> = [
            "type",
            "protocol",
            "model",
            "gates",
            "backend",
            "precision",
            "audio_in_hz",
            "audio_out_hz",
            "chunk_ms",
            "in_samples_per_chunk",
            "audio_temperature",
            "speak_mode",
            "live_mic_conditioner",
            "tau_speak",
            "tau_bc",
            "tau_barge",
            "session_epoch",
        ]
        .into_iter()
        .collect();
        assert_eq!(ready_keys, expected_ready_keys);
        assert_eq!(ready_val["type"], "ready");
        assert_eq!(ready_val["backend"], "metal");
        assert_eq!(ready_val["precision"], "f16");
        assert_eq!(ready_val["speak_mode"], "clause-audio");
        assert_eq!(ready_val["audio_temperature"], json!(0.45f32));
        assert_eq!(ready_val["session_epoch"], 3);
    }

    #[test]
    fn serve_p1a_rejects_invalid_run_spec_before_loading_model() {
        let cfg = P1aServerConfig {
            runtime: DuplexRuntimeConfig {
                model_dir: PathBuf::from("/nonexistent/model"),
                gates_path: PathBuf::from("/nonexistent/gates.safetensors"),
                device: Device::flex(),
                run_spec: P1aRunSpec {
                    audio_temperature: 5.0,
                    ..P1aRunSpec::default()
                },
                live_mic_conditioner: LiveMicConditionerConfig::default(),
                tools_enabled: true,
                mcp_config: None,
                backend_delegation: BackendDelegationConfig::default(),
                acp: AcpConfig::default(),
                acp_prewarm: false,
                log_file: None,
                dump_route_features: None,
                flywheel_dir: None,
                no_flywheel_audio: false,
                flywheel_audio_max_mb: DEFAULT_FLYWHEEL_AUDIO_MAX_MB,
                asr_sidecar_model: None,
                asr_sidecar_backend: R2t2SidecarBackend::Auto,
                asr_sidecar_isolation: R2t2SidecarIsolation::Auto,
                voice_mem: None,
                voiceprint: None,
                speaker_model: None,
                vocoder_sidecar: None,
            },
            transport: WebSocketServeConfig {
                host: "127.0.0.1".into(),
                port: 0,
            },
        };
        let err = serve_p1a(cfg).unwrap_err();
        assert!(
            err.to_string().contains("invalid audio_temperature"),
            "unexpected error: {err}"
        );
    }

    fn test_metadata() -> P1aServerMetadata {
        P1aServerMetadata {
            model_name: "v19_in_memory_test".into(),
            gates_name: "gates_test.safetensors".into(),
            loop_depth: 1,
            barge_enc_dim: 2048,
            tau_speak: 0.48,
            tau_bc: 0.52,
            tau_barge: 0.60,
            run_spec: P1aRunSpec {
                backend: P1aBackend::Cpu,
                precision: P1aPrecision::F32,
                speak_mode: SpeakMode::ClauseAudio,
                ..P1aRunSpec::default()
            },
            live_mic_conditioner_enabled: true,
            tools_enabled: true,
            tool_count: 1,
        }
    }

    struct LoopbackServer {
        addr: std::net::SocketAddr,
        shutdown: Arc<AtomicBool>,
        join: Option<thread::JoinHandle<()>>,
    }

    impl LoopbackServer {
        fn start(session: Arc<dyn SessionPort>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback 127.0.0.1:0");
            let addr = listener.local_addr().expect("local_addr");
            let shutdown = Arc::new(AtomicBool::new(false));
            let shutdown_bg = Arc::clone(&shutdown);
            let meta = test_metadata();
            let join = thread::spawn(move || {
                let _ = serve_p1a_listener(listener, meta, session, None, Some(shutdown_bg));
            });
            Self {
                addr,
                shutdown,
                join: Some(join),
            }
        }
    }

    impl Drop for LoopbackServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Release);
            let _ = TcpStream::connect(self.addr);
            if let Some(handle) = self.join.take() {
                let _ = handle.join();
            }
        }
    }

    struct TestWsClient {
        reader: BufReader<TcpStream>,
    }

    impl TestWsClient {
        fn connect(addr: std::net::SocketAddr, key: &str) -> Self {
            let mut stream = TcpStream::connect(addr).expect("connect ws");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let req = format!(
                "GET /ws HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            );
            stream.write_all(req.as_bytes()).unwrap();
            stream.flush().unwrap();

            let mut reader = BufReader::new(stream);
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                reader.read_exact(&mut byte).unwrap();
                head.push(byte[0]);
            }
            let head_str = String::from_utf8(head).unwrap();
            assert!(
                head_str.starts_with("HTTP/1.1 101 Switching Protocols"),
                "unexpected handshake: {head_str}"
            );
            let expected_accept = ws_accept_key(key);
            assert!(
                head_str.contains(&format!("Sec-WebSocket-Accept: {expected_accept}")),
                "missing accept key {expected_accept} in {head_str}"
            );
            Self { reader }
        }

        fn send_masked_frame(&mut self, opcode: u8, payload: &[u8]) {
            let mask = [0x12u8, 0x34, 0x56, 0x78];
            let mut hdr = Vec::with_capacity(14 + payload.len());
            hdr.push(0x80 | (opcode & 0x0F));
            let len = payload.len();
            if len <= 125 {
                hdr.push(0x80 | (len as u8));
            } else if len <= u16::MAX as usize {
                hdr.push(0x80 | 126);
                hdr.extend_from_slice(&(len as u16).to_be_bytes());
            } else {
                hdr.push(0x80 | 127);
                hdr.extend_from_slice(&(len as u64).to_be_bytes());
            }
            hdr.extend_from_slice(&mask);
            for (i, &b) in payload.iter().enumerate() {
                hdr.push(b ^ mask[i & 3]);
            }
            let stream = self.reader.get_mut();
            stream.write_all(&hdr).unwrap();
            stream.flush().unwrap();
        }

        fn send_text(&mut self, text: &str) {
            self.send_masked_frame(0x1, text.as_bytes());
        }

        fn send_control(&mut self, ctrl: &P1aClientControl) {
            let json = serde_json::to_string(ctrl).unwrap();
            self.send_text(&json);
        }

        fn send_binary(&mut self, data: &[u8]) {
            self.send_masked_frame(0x2, data);
        }

        fn send_ping(&mut self, data: &[u8]) {
            self.send_masked_frame(0x9, data);
        }

        fn send_close(&mut self) {
            self.send_masked_frame(0x8, &1000u16.to_be_bytes());
        }

        fn recv_raw(&mut self) -> Option<WsMessage> {
            read_ws_message_sync(&mut self.reader).unwrap()
        }

        fn recv_server_msg(&mut self) -> P1aServerMessage {
            match self.recv_raw() {
                Some(WsMessage::Text(text)) => serde_json::from_str(&text).unwrap_or_else(|e| {
                    panic!("failed to parse P1aServerMessage from {text:?}: {e}")
                }),
                other => panic!("expected text P1aServerMessage, got {other:?}"),
            }
        }
    }

    #[test]
    fn loopback_ws_protocol_flow_covers_ready_audio_telemetry_transcript_and_controls() {
        let out_pcm_24k: Vec<f32> = (0..crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK)
            .map(|i| ((i as f32) * 0.05).sin() * 0.25)
            .collect();
        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        signals.push(ScriptedChunkSignal::default()); // silent listening 1
        signals.push(ScriptedChunkSignal::default()); // silent listening 2 -> ready_for_idle_asr
        let utt = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("你好！", 2, true).with_pcm_24k(out_pcm_24k.clone())
        ]);
        let mut front = InMemoryP1aFrontModel::new(signals, [utt]);
        front.set_asr_transcripts(["请问今天天气"]);
        let port = spawn_real_test_port(front, false, 0.4);

        let server = LoopbackServer::start(Arc::clone(&port) as Arc<dyn SessionPort>);

        // 1. Verify GET /api/health returns typed P1aHealthResponse.
        {
            let mut http = TcpStream::connect(server.addr).unwrap();
            http.write_all(
                b"GET /api/health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
            let mut resp = String::new();
            http.read_to_string(&mut resp).unwrap();
            assert!(resp.starts_with("HTTP/1.1 200 OK"));
            let body = resp.split("\r\n\r\n").nth(1).unwrap();
            let health: P1aHealthResponse = serde_json::from_str(body).unwrap();
            assert!(health.ok);
            assert_eq!(health.ws_path, "/ws");
            assert_eq!(health.model, "v19_in_memory_test");
        }

        // 2. Connect WS and verify `ready`.
        let mut ws = TestWsClient::connect(server.addr, "dGhlIHNhbXBsZSBub25jZQ==");
        match ws.recv_server_msg() {
            P1aServerMessage::Ready {
                model,
                audio_in_hz,
                audio_out_hz,
                chunk_ms,
                in_samples_per_chunk,
                audio_temperature,
                session_epoch,
                ..
            } => {
                assert_eq!(model, "v19_in_memory_test");
                assert_eq!(audio_in_hz, AUDIO_IN_SAMPLE_RATE);
                assert_eq!(audio_out_hz, AUDIO_OUT_SAMPLE_RATE);
                assert_eq!(chunk_ms, CHUNK_MS);
                assert_eq!(in_samples_per_chunk, AUDIO_IN_SAMPLES_PER_CHUNK);
                assert!((audio_temperature - 0.4).abs() < 1e-5);
                assert_eq!(session_epoch, 1);
            }
            other => panic!("expected Ready, got {other:?}"),
        }

        // 3. Stream 160 ms 16 kHz i16 LE PCM chunks through real LiveP1aSession ->
        //    SPEAKING telemetry + binary 24 kHz PCM + idle ASR user_transcript.
        let sil = test_sil_bytes();
        let voiced = test_voiced_bytes();
        for c in 0..4 {
            ws.send_binary(if c < 2 { &sil } else { &voiced });
            assert!(matches!(
                ws.recv_server_msg(),
                P1aServerMessage::Telemetry { state, .. } if state == "LISTENING"
            ));
        }

        ws.send_binary(&sil);
        match ws.recv_server_msg() {
            P1aServerMessage::Telemetry {
                chunk_index,
                turn_id,
                state,
                event,
                text_delta,
                audio_samples,
                ..
            } => {
                assert_eq!(chunk_index, 4);
                assert_eq!(turn_id, 1);
                assert_eq!(state, "SPEAKING");
                assert_eq!(event.as_deref(), Some("UTTERANCE_EOS"));
                assert_eq!(text_delta, "你好！");
                assert_eq!(audio_samples, out_pcm_24k.len());
            }
            other => panic!("expected Telemetry, got {other:?}"),
        }

        match ws.recv_raw() {
            Some(WsMessage::Binary(raw_audio)) => {
                assert_eq!(raw_audio.len(), out_pcm_24k.len() * 2);
                let decoded = pcm_le_i16_bytes_to_f32(&raw_audio).unwrap();
                assert_eq!(decoded.len(), out_pcm_24k.len());
                assert!((decoded[10] - out_pcm_24k[10]).abs() < 2e-4);
            }
            other => panic!("expected binary 24 kHz audio frame, got {other:?}"),
        }

        // 2 silent listening chunks trigger preemptible idle ASR -> UserTranscript.
        ws.send_binary(&sil);
        assert!(matches!(
            ws.recv_server_msg(),
            P1aServerMessage::Telemetry { .. }
        ));
        ws.send_binary(&sil);
        assert!(matches!(
            ws.recv_server_msg(),
            P1aServerMessage::Telemetry { .. }
        ));
        match ws.recv_server_msg() {
            P1aServerMessage::UserTranscript {
                turn_id,
                text,
                interrupted,
                skipped,
                ..
            } => {
                assert_eq!(turn_id, 1);
                assert_eq!(text, "请问今天天气");
                assert!(!interrupted);
                assert!(!skipped);
            }
            other => panic!("expected UserTranscript, got {other:?}"),
        }

        // 4. Control frames: ping -> pong, config -> config_ok, reset -> reset_ok, RFC 6455 Ping -> Pong.
        ws.send_control(&P1aClientControl::Ping {
            ts: Some(json!(98765)),
        });
        assert_eq!(
            ws.recv_server_msg(),
            P1aServerMessage::pong(Some(json!(98765)))
        );

        ws.send_control(&P1aClientControl::Config {
            audio_temperature: Some(0.75),
        });
        assert_eq!(ws.recv_server_msg(), P1aServerMessage::config_ok(0.75));

        ws.send_control(&P1aClientControl::Reset {
            seed: Some(99),
            audio_temperature: Some(0.35),
        });
        assert_eq!(ws.recv_server_msg(), P1aServerMessage::reset_ok(0.35));

        ws.send_ping(b"hb");
        assert_eq!(ws.recv_raw(), Some(WsMessage::Pong(b"hb".to_vec())));

        ws.send_close();
        assert_eq!(ws.recv_raw(), Some(WsMessage::Close));
    }

    #[test]
    fn loopback_ws_new_connection_supersedes_previous_session_with_superseded_frame() {
        let port = spawn_idle_test_port(0.4);
        let server = LoopbackServer::start(Arc::clone(&port) as Arc<dyn SessionPort>);

        let mut client1 = TestWsClient::connect(server.addr, "AAAAAAAAAAAAAAAAAAAAAA==");
        match client1.recv_server_msg() {
            P1aServerMessage::Ready { session_epoch, .. } => assert_eq!(session_epoch, 1),
            other => panic!("expected client1 Ready, got {other:?}"),
        }

        // Client 2 takes ownership of the live session (epoch -> 2), immediately pushing
        // `superseded` + WS Close to Client 1 via `tokio::sync::watch` without Client 1
        // having to send another frame.
        let mut client2 = TestWsClient::connect(server.addr, "BBBBBBBBBBBBBBBBBBBBBB==");
        match client2.recv_server_msg() {
            P1aServerMessage::Ready { session_epoch, .. } => assert_eq!(session_epoch, 2),
            other => panic!("expected client2 Ready, got {other:?}"),
        }

        match client1.recv_server_msg() {
            P1aServerMessage::Superseded { message } => {
                assert!(message.contains("newer WebSocket session"));
            }
            other => panic!("expected Superseded on client1, got {other:?}"),
        }
        assert_eq!(client1.recv_raw(), Some(WsMessage::Close));

        // Client 2 continues working cleanly.
        client2.send_control(&P1aClientControl::Ping { ts: Some(json!(2)) });
        assert_eq!(
            client2.recv_server_msg(),
            P1aServerMessage::pong(Some(json!(2)))
        );
        client2.send_close();
        assert_eq!(client2.recv_raw(), Some(WsMessage::Close));
    }

    #[test]
    fn loopback_ws_invalid_payloads_and_backend_errors_emit_typed_error_without_dropping_session() {
        let mut front = InMemoryP1aFrontModel::new([], []);
        front.set_next_encode_error("simulated gpu fault");
        let port = spawn_real_test_port(front, false, 0.4);
        let server = LoopbackServer::start(Arc::clone(&port) as Arc<dyn SessionPort>);

        let mut ws = TestWsClient::connect(server.addr, "CCCCCCCCCCCCCCCCCCCCCC==");
        assert!(matches!(
            ws.recv_server_msg(),
            P1aServerMessage::Ready { .. }
        ));

        // 1. Malformed JSON control message.
        ws.send_text("{not-valid-json");
        match ws.recv_server_msg() {
            P1aServerMessage::Error { message } => {
                assert!(message.contains("invalid control JSON"));
            }
            other => panic!("expected Error for malformed JSON, got {other:?}"),
        }

        // 2. Unknown control type.
        ws.send_text(r#"{"type":"unknown_cmd"}"#);
        match ws.recv_server_msg() {
            P1aServerMessage::Error { message } => {
                assert!(message.contains("invalid control JSON"));
            }
            other => panic!("expected Error for unknown control type, got {other:?}"),
        }

        // 3. Odd-byte binary PCM payload.
        ws.send_binary(&[1u8, 2, 3]);
        assert!(matches!(
            ws.recv_server_msg(),
            P1aServerMessage::Error { .. }
        ));

        // 4. Oversized binary PCM frame (> 2 * 2560 samples).
        let oversized = vec![0u8; (AUDIO_IN_SAMPLES_PER_CHUNK * 2 + 1) * 2];
        ws.send_binary(&oversized);
        match ws.recv_server_msg() {
            P1aServerMessage::Error { message } => {
                assert!(message.contains("audio frame has"));
            }
            other => panic!("expected Error for oversized frame, got {other:?}"),
        }

        // 5. Backend inference error on a valid 160 ms chunk.
        let valid_pcm = pcm_f32_to_le_i16_bytes(&vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        ws.send_binary(&valid_pcm);
        match ws.recv_server_msg() {
            P1aServerMessage::Error { message } => {
                assert!(message.contains("simulated gpu fault"));
            }
            other => panic!("expected backend Error, got {other:?}"),
        }

        // 6. Session stays alive and handles subsequent valid commands cleanly.
        ws.send_control(&P1aClientControl::Ping {
            ts: Some(json!("still-alive")),
        });
        assert_eq!(
            ws.recv_server_msg(),
            P1aServerMessage::pong(Some(json!("still-alive")))
        );

        ws.send_close();
        assert_eq!(ws.recv_raw(), Some(WsMessage::Close));
    }

    struct AsyncLoopbackServer {
        addr: std::net::SocketAddr,
        shutdown_tx: watch::Sender<bool>,
        task: Option<tokio::task::JoinHandle<()>>,
    }

    impl AsyncLoopbackServer {
        async fn start(session: Arc<dyn SessionPort>) -> Self {
            Self::start_with_tools(
                session,
                Arc::new(ExecutionRuntime::default()),
                P1aHostServices::default(),
            )
            .await
        }

        async fn start_with_tools(
            session: Arc<dyn SessionPort>,
            exec_runtime: Arc<ExecutionRuntime>,
            host_services: P1aHostServices,
        ) -> Self {
            let mut meta = test_metadata();
            meta.tool_count = exec_runtime.snapshot().tool_specs.len();
            Self::start_with_meta_and_tools(session, meta, exec_runtime, host_services, None).await
        }

        async fn start_with_meta_and_tools(
            session: Arc<dyn SessionPort>,
            meta: P1aServerMetadata,
            exec_runtime: Arc<ExecutionRuntime>,
            host_services: P1aHostServices,
            log_file: Option<PathBuf>,
        ) -> Self {
            let listener = TokioTcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind async loopback 127.0.0.1:0");
            let addr = listener.local_addr().expect("local_addr");
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let task = tokio::spawn(async move {
                let _ = serve_p1a_async_with_tools(
                    listener,
                    meta,
                    session,
                    exec_runtime,
                    host_services,
                    log_file,
                    Some(shutdown_rx),
                )
                .await;
            });
            Self {
                addr,
                shutdown_tx,
                task: Some(task),
            }
        }

        async fn stop(mut self) {
            let _ = self.shutdown_tx.send(true);
            if let Some(task) = self.task.take() {
                let _ = task.await;
            }
        }
    }

    impl Drop for AsyncLoopbackServer {
        fn drop(&mut self) {
            let _ = self.shutdown_tx.send(true);
            if let Some(task) = self.task.take() {
                task.abort();
            }
        }
    }

    struct AsyncTestWsClient {
        reader: TokioBufReader<OwnedReadHalf>,
        writer: OwnedWriteHalf,
    }

    impl AsyncTestWsClient {
        async fn connect(addr: std::net::SocketAddr, key: &str) -> Self {
            let mut stream = TokioTcpStream::connect(addr)
                .await
                .expect("async connect ws");
            let req = format!(
                "GET /ws HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            );
            stream.write_all(req.as_bytes()).await.unwrap();
            stream.flush().await.unwrap();

            let (read_half, writer) = stream.into_split();
            let mut reader = TokioBufReader::new(read_half);
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                reader.read_exact(&mut byte).await.unwrap();
                head.push(byte[0]);
            }
            let head_str = String::from_utf8(head).unwrap();
            assert!(
                head_str.starts_with("HTTP/1.1 101 Switching Protocols"),
                "unexpected handshake: {head_str}"
            );
            let expected_accept = ws_accept_key(key);
            assert!(
                head_str.contains(&format!("Sec-WebSocket-Accept: {expected_accept}")),
                "missing accept key {expected_accept} in {head_str}"
            );
            Self { reader, writer }
        }

        async fn send_masked_frame(&mut self, opcode: u8, payload: &[u8]) {
            let mask = [0x12u8, 0x34, 0x56, 0x78];
            let mut hdr = Vec::with_capacity(14 + payload.len());
            hdr.push(0x80 | (opcode & 0x0F));
            let len = payload.len();
            if len <= 125 {
                hdr.push(0x80 | (len as u8));
            } else if len <= u16::MAX as usize {
                hdr.push(0x80 | 126);
                hdr.extend_from_slice(&(len as u16).to_be_bytes());
            } else {
                hdr.push(0x80 | 127);
                hdr.extend_from_slice(&(len as u64).to_be_bytes());
            }
            hdr.extend_from_slice(&mask);
            for (i, &b) in payload.iter().enumerate() {
                hdr.push(b ^ mask[i & 3]);
            }
            self.writer.write_all(&hdr).await.unwrap();
            self.writer.flush().await.unwrap();
        }

        async fn send_control(&mut self, ctrl: &P1aClientControl) {
            let json = serde_json::to_string(ctrl).unwrap();
            self.send_masked_frame(0x1, json.as_bytes()).await;
        }

        async fn send_binary(&mut self, data: &[u8]) {
            self.send_masked_frame(0x2, data).await;
        }

        async fn send_ping(&mut self, data: &[u8]) {
            self.send_masked_frame(0x9, data).await;
        }

        async fn send_close(&mut self) {
            self.send_masked_frame(0x8, &1000u16.to_be_bytes()).await;
        }

        async fn recv_raw(&mut self) -> Option<WsMessage> {
            tokio::time::timeout(
                Duration::from_secs(2),
                read_ws_message_async(&mut self.reader),
            )
            .await
            .expect("ws recv timed out")
            .expect("ws recv io error")
        }

        async fn recv_server_msg(&mut self) -> P1aServerMessage {
            match self.recv_raw().await {
                Some(WsMessage::Text(text)) => serde_json::from_str(&text).unwrap_or_else(|e| {
                    panic!("failed to parse P1aServerMessage from {text:?}: {e}")
                }),
                other => panic!("expected text P1aServerMessage, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn async_loopback_server_pushes_tool_and_background_events_while_client_is_silent() {
        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "bg_idle_push".into(),
                description: "Async background tool verifying server push while client is silent"
                    .into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Background,
            },
            |_| async move {
                tokio::time::sleep(Duration::from_millis(80)).await;
                Ok("报告已整理完成".to_string())
            },
        )));

        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
                    "<tool_call>\n<function=bg_idle_push>\n</function>\n</tool_call>",
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "好的，已放后台整理。",
                    2,
                    true,
                )]),
            ],
        );
        front.set_asr_transcripts(["帮我在后台整理报告"]);
        let port = spawn_real_test_port(front, false, 0.4);

        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .registry(Arc::new(registry))
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            announcement_idle_ms: PROACTIVE_ANNOUNCEMENT_IDLE_MS,
            ..P1aHostServices::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            exec_runtime,
            host_services,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "DDDDDDDDDDDDDDDDDDDDDD==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 1,
                ..
            }
        ));

        // Trigger the background tool then go completely silent (zero further frames sent).
        send_turn_onset_ws(&mut ws, true).await;

        let mut saw_tool_event = false;
        let mut saw_bg_completed = false;
        let mut saw_binary_audio = false;
        for _ in 0..12 {
            match ws.recv_raw().await {
                Some(WsMessage::Text(txt)) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    match msg {
                        P1aServerMessage::ToolCallEvent {
                            tool_name,
                            status: AsyncTaskStatus::Completed,
                            ..
                        } if tool_name == "bg_idle_push" => saw_tool_event = true,
                        P1aServerMessage::BackgroundTaskEvent {
                            task_id,
                            status: AsyncTaskStatus::Completed,
                            summary,
                            queued_for_announcement: true,
                            ..
                        } if task_id == "job-1" && summary.as_deref() == Some("报告已整理完成") =>
                        {
                            saw_bg_completed = true;
                        }
                        _ => {}
                    }
                }
                Some(WsMessage::Binary(raw)) if !raw.is_empty() => {
                    saw_binary_audio = true;
                }
                _ => {}
            }
            if saw_tool_event && saw_bg_completed && saw_binary_audio {
                break;
            }
        }
        assert!(saw_tool_event);
        assert!(saw_bg_completed);
        assert!(saw_binary_audio);

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_new_connection_immediately_supersedes_idle_previous_client() {
        let port = spawn_idle_test_port(0.4);
        let server = AsyncLoopbackServer::start(Arc::clone(&port) as Arc<dyn SessionPort>).await;

        let mut client1 = AsyncTestWsClient::connect(server.addr, "EEEEEEEEEEEEEEEEEEEEEE==").await;
        assert!(matches!(
            client1.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 1,
                ..
            }
        ));

        // Client 1 stays completely silent while Client 2 connects and takes over.
        let t0 = Instant::now();
        let mut client2 = AsyncTestWsClient::connect(server.addr, "FFFFFFFFFFFFFFFFFFFFFF==").await;
        assert!(matches!(
            client2.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 2,
                ..
            }
        ));

        // Client 1 must be woken immediately by `tokio::sync::watch` without sending any frame.
        match client1.recv_server_msg().await {
            P1aServerMessage::Superseded { message } => {
                assert!(message.contains("newer WebSocket session"));
            }
            other => panic!("expected immediate Superseded on idle client1, got {other:?}"),
        }
        assert_eq!(client1.recv_raw().await, Some(WsMessage::Close));
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "supersede took too long: {:?}",
            t0.elapsed()
        );

        client2.send_close().await;
        assert_eq!(client2.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_cancel_task_and_confirm_tool_controls_roundtrip_and_dispatch() {
        let port = spawn_idle_test_port(0.4);
        let server = AsyncLoopbackServer::start(Arc::clone(&port) as Arc<dyn SessionPort>).await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "GGGGGGGGGGGGGGGGGGGGGG==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        // 1. Uplink cancel_task -> dispatched and acknowledged with BackgroundTaskEvent(Cancelled).
        ws.send_control(&P1aClientControl::CancelTask {
            task_id: "bg-77".into(),
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::BackgroundTaskEvent {
                task_id,
                status,
                queued_for_announcement,
                ..
            } => {
                assert_eq!(task_id, "bg-77");
                assert_eq!(status, AsyncTaskStatus::Cancelled);
                assert!(!queued_for_announcement);
            }
            other => panic!("expected BackgroundTaskEvent ack, got {other:?}"),
        }

        // 2. Uplink confirm_tool (approved=true and approved=false) -> dispatched with exact args.
        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: "tc-approve".into(),
            approved: true,
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                status,
                side_effect,
                awaiting_confirmation,
                ..
            } => {
                assert_eq!(call_id, "tc-approve");
                assert_eq!(status, AsyncTaskStatus::Running);
                assert_eq!(side_effect, ToolSideEffect::Mutating);
                assert!(!awaiting_confirmation);
            }
            other => panic!("expected ToolCallEvent approved ack, got {other:?}"),
        }

        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: "tc-deny".into(),
            approved: false,
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                status,
                awaiting_confirmation,
                ..
            } => {
                assert_eq!(call_id, "tc-deny");
                assert_eq!(status, AsyncTaskStatus::Cancelled);
                assert!(!awaiting_confirmation);
            }
            other => panic!("expected ToolCallEvent denied ack, got {other:?}"),
        }

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_full_legacy_protocol_and_worker_thread_isolation_work_end_to_end() {
        use crate::p1a_stepper::{ScriptedChunkSignal, ScriptedSpeakStep, ScriptedUtterance};

        // Verify generalized WorkerSessionPort::spawn_in_memory bridges tokio async calls to a
        // dedicated blocking std::thread owning a real LiveP1aSession<InMemoryP1aFrontModel, DirectProbGateScorer>.
        let gate_cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal::default(), // 0: sil (establishes acoustic noise floor)
            ScriptedChunkSignal::default(), // 1: sil
            ScriptedChunkSignal::default(), // 2: speech
            ScriptedChunkSignal::default(), // 3: speech
            ScriptedChunkSignal {
                p_bc: 0.02,
                p_spk: 0.92,
                p_barge: 0.0,
            }, // 4: SPEAK_ONSET + UTTERANCE_EOS
            ScriptedChunkSignal::default(), // 5: silent listening 1
            ScriptedChunkSignal::default(), // 6: silent listening 2 -> ready_for_idle_asr
        ];
        let utt = ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("好的", 2, true)]);
        let mut front = InMemoryP1aFrontModel::new(signals, [utt]);
        front.set_asr_transcripts(["现在几点了"]);

        let worker_port = Arc::new(
            WorkerSessionPort::spawn_in_memory(
                front,
                gate_cfg,
                SpeakMode::ClauseAudio,
                ClauseAudioConfig::default(),
                42,
                0.4,
            )
            .expect("spawn in-memory worker"),
        );
        let server =
            AsyncLoopbackServer::start(Arc::clone(&worker_port) as Arc<dyn SessionPort>).await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "HHHHHHHHHHHHHHHHHHHHHH==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 1,
                ..
            }
        ));

        let sil = pcm_f32_to_le_i16_bytes(&vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        let voiced_f32: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                0.28 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
            })
            .collect();
        let voiced = pcm_f32_to_le_i16_bytes(&voiced_f32);

        // Chunks 0..=3: noise-floor priming + listening speech
        for c in 0..4 {
            ws.send_binary(if c < 2 { &sil } else { &voiced }).await;
            assert!(matches!(
                ws.recv_server_msg().await,
                P1aServerMessage::Telemetry { state, .. } if state == "LISTENING"
            ));
        }

        // Chunk 4: SPEAK_ONSET + UTTERANCE_EOS -> telemetry + binary 24 kHz audio
        ws.send_binary(&sil).await;
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                text_delta,
                audio_samples,
                ..
            } => {
                assert_eq!(text_delta, "好的");
                assert_eq!(audio_samples, crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK);
            }
            other => panic!("expected Telemetry, got {other:?}"),
        }
        assert!(matches!(
            ws.recv_raw().await,
            Some(WsMessage::Binary(b)) if b.len() == crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK * 2
        ));

        // Chunks 2..=3: 2 silent listening chunks -> idle ASR emits UserTranscript
        ws.send_binary(&sil).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        ws.send_binary(&sil).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript { text, .. } => assert_eq!(text, "现在几点了"),
            other => panic!("expected UserTranscript, got {other:?}"),
        }

        // Legacy controls + RFC 6455 ping still work seamlessly.
        ws.send_control(&P1aClientControl::Config {
            audio_temperature: Some(0.55),
        })
        .await;
        assert_eq!(
            ws.recv_server_msg().await,
            P1aServerMessage::config_ok(0.55)
        );

        ws.send_control(&P1aClientControl::Reset {
            seed: Some(7),
            audio_temperature: Some(0.3),
        })
        .await;
        assert_eq!(ws.recv_server_msg().await, P1aServerMessage::reset_ok(0.3));

        ws.send_control(&P1aClientControl::Ping {
            ts: Some(json!(42)),
        })
        .await;
        assert_eq!(
            ws.recv_server_msg().await,
            P1aServerMessage::pong(Some(json!(42)))
        );

        ws.send_ping(b"ok").await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Pong(b"ok".to_vec())));

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_fast_get_current_time_under_250ms_skips_filler_and_speaks_result() {
        let xml = "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>";
        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(xml)]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "结果是：现在是中午十二点。",
                    2,
                    true,
                )
                .with_pcm_24k(vec![0.12_f32; 480])]),
            ],
        );
        front.set_asr_transcripts(["现在几点了"]);
        let port = spawn_real_test_port(front, false, 0.4);

        // Inject a pre-warmed filler clip — fast < 250 ms tool must NEVER emit it.
        let filler_clip = vec![12_345i16; crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK];
        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .registry(Arc::new(ToolRegistry::with_builtins()))
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            filler_cache: Arc::new(FillerAudioCache::from_i16_clips(vec![filler_clip])),
            filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            confirmation_timeout: Duration::from_secs(30),
            ..P1aHostServices::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            exec_runtime,
            host_services,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "IIIIIIIIIIIIIIIIIIIIII==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        send_turn_onset_ws(&mut ws, true).await;

        // 1. Trigger telemetry (silent, LISTENING) + post-turn ASR UserTranscript.
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                state,
                event,
                audio_samples,
                ..
            } => {
                assert_eq!(state, "LISTENING");
                assert_eq!(event.as_deref(), Some("TOOL_CALL_TRIGGERED"));
                assert_eq!(audio_samples, 0);
            }
            other => panic!("expected trigger Telemetry, got {other:?}"),
        }
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript { text, .. } => assert_eq!(text, "现在几点了"),
            other => panic!("expected UserTranscript, got {other:?}"),
        }

        // 2. Running -> Completed (zero filler binary frames in between!).
        let call_id = match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                tool_name,
                status,
                ..
            } => {
                assert_eq!(tool_name, "get_current_time");
                assert_eq!(status, AsyncTaskStatus::Running);
                call_id
            }
            other => panic!("expected Running ToolCallEvent, got {other:?}"),
        };

        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id: cid,
                tool_name,
                status,
                summary,
                elapsed_ms,
                ..
            } => {
                assert_eq!(cid, call_id);
                assert_eq!(tool_name, "get_current_time");
                assert_eq!(status, AsyncTaskStatus::Completed);
                assert!(elapsed_ms.unwrap_or(999) < 250);
                let s = summary.expect("summary");
                assert!(
                    s.contains("星期") && s.contains("time") && !s.contains("UTC"),
                    "unexpected time summary: {s}"
                );
            }
            other => panic!("expected Completed ToolCallEvent without filler, got {other:?}"),
        }

        // 3. Second-round spoken telemetry + spoken 24 kHz audio (NOT filler).
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                state, text_delta, ..
            } => {
                assert_eq!(state, "SPEAKING");
                assert!(text_delta.contains("结果是："));
            }
            other => panic!("expected second-round Telemetry, got {other:?}"),
        }
        match ws.recv_raw().await {
            Some(WsMessage::Binary(raw)) => {
                // Spoken audio is 480 samples (960 bytes), NOT 3840-sample filler (7680 bytes).
                assert_eq!(raw.len(), 480 * 2);
            }
            other => panic!("expected second-round binary audio, got {other:?}"),
        }

        let ctx = fetch_ctx_test(&port, 8).await;
        assert!(ctx.recent_entries.iter().any(|e| matches!(
            e,
            LiveHistoryEntry::ToolInteraction {
                call_id: cid,
                user_text,
                tool_call_xml,
                tool_response_text,
                final_assistant_text: Some(spoken),
                ..
            } if cid == &call_id
                && user_text == "现在几点了"
                && tool_call_xml.contains("get_current_time")
                && !tool_response_text.is_empty()
                && spoken.contains("结果是：")
        )));

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_slow_400ms_tool_emits_250ms_precached_filler_pcm_then_speaks_result() {
        let xml = "<tool_call>\n<function=slow_weather>\n<parameter=city>\n上海\n</parameter>\n</function>\n</tool_call>";
        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(xml)]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "上海晴，12-20度。",
                    2,
                    true,
                )]),
            ],
        );
        front.set_asr_transcripts(["上海天气怎么样"]);
        let port = spawn_real_test_port(front, false, 0.4);

        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "slow_weather".into(),
                description: "模拟 400ms 慢前台工具".into(),
                parameters_schema: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            },
            |args| async move {
                tokio::time::sleep(Duration::from_millis(400)).await;
                let city = args.get("city").cloned().unwrap_or_default();
                Ok(format!("{city}晴，12-20°C，湿度85%"))
            },
        )));

        let filler_marker: i16 = 7_777;
        let filler_clip = vec![filler_marker; 640];
        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .registry(Arc::new(registry))
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            filler_cache: Arc::new(FillerAudioCache::from_i16_clips(vec![filler_clip])),
            filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            confirmation_timeout: Duration::from_secs(30),
            ..P1aHostServices::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            exec_runtime,
            host_services,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "JJJJJJJJJJJJJJJJJJJJJJ==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let sil = test_sil_bytes();
        let voiced = test_voiced_bytes();
        for c in 0..4 {
            ws.send_binary(if c < 2 { &sil } else { &voiced }).await;
            let _ = ws.recv_server_msg().await;
        }
        let t0 = Instant::now();
        ws.send_binary(&sil).await;

        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::UserTranscript { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::ToolCallEvent {
                status: AsyncTaskStatus::Running,
                ..
            }
        ));

        // After 250 ms grace timer, pre-cached filler PCM arrives BEFORE Completed!
        match ws.recv_raw().await {
            Some(WsMessage::Binary(raw_filler)) => {
                let elapsed = t0.elapsed();
                assert!(
                    elapsed >= Duration::from_millis(200),
                    "filler arrived too early: {elapsed:?}"
                );
                assert_eq!(raw_filler.len(), 640 * 2);
                let first_sample = i16::from_le_bytes([raw_filler[0], raw_filler[1]]);
                assert_eq!(first_sample, filler_marker);
            }
            other => panic!("expected pre-cached filler binary PCM at 250ms, got {other:?}"),
        }

        // Then at ~400 ms, Completed + second-round spoken Telemetry & Binary PCM arrive.
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                tool_name,
                status,
                summary,
                ..
            } => {
                assert_eq!(tool_name, "slow_weather");
                assert_eq!(status, AsyncTaskStatus::Completed);
                assert_eq!(summary.as_deref(), Some("上海晴，12-20°C，湿度85%"));
            }
            other => panic!("expected Completed after filler, got {other:?}"),
        }
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { state, .. } if state == "SPEAKING"
        ));
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_barge_in_cancels_in_flight_slow_tool_and_records_g1_cancelled_response()
    {
        let xml = "<tool_call>\n<function=slow_lookup>\n</function>\n</tool_call>";
        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        // Next chunk after filler starts: user hard-barges in!
        signals.push(ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.95,
        });
        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [ScriptedUtterance::from_steps([
                ScriptedSpeakStep::tool_call(xml),
            ])],
        );
        front.set_asr_transcripts(["帮我查一下航班"]);
        let port = spawn_real_test_port(front, false, 0.4);

        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "slow_lookup".into(),
                description: "模拟 400ms 可打断工具".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            },
            |_| async move {
                tokio::time::sleep(Duration::from_millis(400)).await;
                Ok("late-result-that-must-be-dropped".to_string())
            },
        )));

        // 2-chunk filler clip keeps `ActiveSpeakKind::Filler` active so barge-in fires `YIELD_BARGE_IN`.
        let filler_clip = vec![999i16; crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK * 2];
        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .registry(Arc::new(registry))
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            filler_cache: Arc::new(FillerAudioCache::from_i16_clips(vec![filler_clip])),
            filler_grace_ms: 40,
            confirmation_timeout: Duration::from_secs(30),
            ..P1aHostServices::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            exec_runtime,
            host_services,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "KKKKKKKKKKKKKKKKKKKKKK==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        send_turn_onset_ws(&mut ws, true).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::UserTranscript { .. }
        ));
        let call_id = match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                tool_name,
                status: AsyncTaskStatus::Running,
                ..
            } => {
                assert_eq!(tool_name, "slow_lookup");
                call_id
            }
            other => panic!("expected Running ToolCallEvent, got {other:?}"),
        };
        // Wait for filler onset binary frame (at ~40ms, well before 400ms tool completion).
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));

        // Hard barge-in during filler playback!
        ws.send_binary(&test_voiced_bytes()).await;

        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry {
                event: Some(ref e),
                flush_playback: true,
                ..
            } if e == "YIELD_BARGE_IN"
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::ToolCallEvent {
                call_id: ref cid,
                status: AsyncTaskStatus::Cancelled,
                ..
            } if cid == &call_id
        ));

        // Wait past 450 ms and verify NO late Completed/filler/audio arrives.
        let late = tokio::time::timeout(
            Duration::from_millis(450),
            read_ws_message_async(&mut ws.reader),
        )
        .await;
        assert!(
            late.is_err(),
            "stale tool emitted unexpected message after barge-in: {late:?}"
        );

        // Verify G1 cancelled <tool_response> was written into real LiveTextHistory with no spoken reply.
        let ctx = fetch_ctx_test(&port, 8).await;
        assert!(ctx.recent_entries.iter().any(|e| matches!(
            e,
            LiveHistoryEntry::ToolInteraction {
                call_id: cid,
                tool_response_text,
                final_assistant_text: None,
                ..
            } if cid == &call_id && tool_response_text == CANCELLED_BARGE_IN_TOOL_RESPONSE
        )));

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_side_effect_gate_blocks_mutating_tool_handles_reject_approve_and_anti_replay()
     {
        let xml = "<tool_call>\n<function=delete_note>\n<parameter=id>\n42\n</parameter>\n</function>\n</tool_call>";
        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true); // Turn 1: mutating call #1 (reject)
        push_turn_onset_signals(&mut signals, false); // Turn 2: mutating call #2 (approve)
        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(xml)]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(xml)]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "已删除笔记四十二。",
                    2,
                    true,
                )]),
            ],
        );
        front.set_asr_transcripts(["帮我删掉笔记42", "再删一次笔记42"]);
        let port = spawn_real_test_port(front, false, 0.4);

        let exec_count = Arc::new(AtomicUsize::new(0));
        let exec_count_tool = Arc::clone(&exec_count);
        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::SyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "delete_note".into(),
                description: "删除一条笔记（有副作用）".into(),
                parameters_schema: json!({"type": "object", "properties": {"id": {"type": "string"}}}),
                side_effect: ToolSideEffect::Mutating,
                mode: ToolExecMode::Foreground,
            },
            move |args| {
                exec_count_tool.fetch_add(1, Ordering::AcqRel);
                let id = args.get("id").cloned().unwrap_or_default();
                Ok(format!("已删除笔记{id}"))
            },
        )));

        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .registry(Arc::new(registry))
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            filler_cache: Arc::new(FillerAudioCache::default()),
            filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            confirmation_timeout: Duration::from_secs(30),
            ..P1aHostServices::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            exec_runtime,
            host_services,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "LLLLLLLLLLLLLLLLLLLLLL==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        // 1. First trigger -> AwaitingConfirmation -> Reject -> Cancelled + G1 rejected response.
        send_turn_onset_ws(&mut ws, true).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::UserTranscript { .. }
        ));
        let call_id_1 = match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                side_effect,
                status,
                awaiting_confirmation,
                ..
            } => {
                assert_eq!(side_effect, ToolSideEffect::Mutating);
                assert_eq!(status, AsyncTaskStatus::AwaitingConfirmation);
                assert!(awaiting_confirmation);
                call_id
            }
            other => panic!("expected AwaitingConfirmation, got {other:?}"),
        };
        assert_eq!(exec_count.load(Ordering::Acquire), 0);

        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: call_id_1.clone(),
            approved: false,
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                status,
                awaiting_confirmation,
                ..
            } => {
                assert_eq!(call_id, call_id_1);
                assert_eq!(status, AsyncTaskStatus::Cancelled);
                assert!(!awaiting_confirmation);
            }
            other => panic!("expected Cancelled on reject, got {other:?}"),
        }
        assert_eq!(exec_count.load(Ordering::Acquire), 0);
        let ctx_after_reject = fetch_ctx_test(&port, 8).await;
        assert!(ctx_after_reject.recent_entries.iter().any(|e| matches!(
            e,
            LiveHistoryEntry::ToolInteraction {
                call_id,
                tool_response_text,
                ..
            } if call_id == &call_id_1
                && tool_response_text == crate::tool_runtime::CANCELLED_REJECTED_TOOL_RESPONSE
        )));

        // 2. Second trigger -> AwaitingConfirmation -> Approve -> Running -> Completed -> Spoken.
        send_turn_onset_ws(&mut ws, false).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::UserTranscript { .. }
        ));
        let call_id_2 = match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::AwaitingConfirmation,
                awaiting_confirmation: true,
                ..
            } => call_id,
            other => panic!("expected second AwaitingConfirmation, got {other:?}"),
        };

        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: call_id_2.clone(),
            approved: true,
        })
        .await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::ToolCallEvent {
                call_id: ref cid,
                status: AsyncTaskStatus::Running,
                ..
            } if cid == &call_id_2
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                status,
                summary,
                ..
            } => {
                assert_eq!(call_id, call_id_2);
                assert_eq!(status, AsyncTaskStatus::Completed);
                assert_eq!(summary.as_deref(), Some("已删除笔记42"));
            }
            other => panic!("expected Completed after approval, got {other:?}"),
        }
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { state, .. } if state == "SPEAKING"
        ));
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));
        assert_eq!(exec_count.load(Ordering::Acquire), 1);

        // 3. Replay attack on same call_id -> rejected without re-executing!
        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: call_id_2,
            approved: true,
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::Error { message } => {
                assert!(
                    message.contains("already consumed"),
                    "unexpected error: {message}"
                );
            }
            other => panic!("expected anti-replay Error, got {other:?}"),
        }
        assert_eq!(exec_count.load(Ordering::Acquire), 1);

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_delegate_background_survives_chat_and_barge_in_then_announces_on_mic_idle()
     {
        // Local OpenAI-compatible mock Capability provider on 127.0.0.1:0.
        let llm_listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let llm_addr = llm_listener.local_addr().unwrap();
        let llm_requests: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let llm_req_clone = Arc::clone(&llm_requests);
        let llm_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = llm_listener.accept().await else {
                    break;
                };
                let captured = Arc::clone(&llm_req_clone);
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = TokioBufReader::new(read_half);
                    let Ok(Some(head)) = read_http_head_async(&mut reader, 16 * 1024).await else {
                        return;
                    };
                    let len: usize = head
                        .headers
                        .get("content-length")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    let mut body = vec![0u8; len];
                    if len > 0 && reader.read_exact(&mut body).await.is_err() {
                        return;
                    }
                    if let Ok(req) = serde_json::from_slice::<Value>(&body)
                        && let Ok(mut g) = captured.lock()
                    {
                        g.push(req);
                    }
                    // Delay long enough to overlap with ordinary chat + hard barge-in.
                    tokio::time::sleep(Duration::from_millis(260)).await;
                    let resp = json!({
                        "choices": [{
                            "message": { "role": "assistant", "content": "后台研究完成：推荐采用双生命周期异步架构。" }
                        }]
                    });
                    let _ = write_json_response_async(&mut write_half, 200, "OK", &resp).await;
                });
            }
        });

        let xml = "<tool_call>\n<function=delegate_background>\n<parameter=goal>\n调研异步双工架构\n</parameter>\n</function>\n</tool_call>";
        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true); // triggers delegate_background
        // Hard barge-in during immediate 2-chunk ack while bg-1 is running!
        signals.push(ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.97,
        });
        // Silent listening chunk after barge-in before mic pause
        signals.push(ScriptedChunkSignal::default());

        let mut utterances = Vec::new();
        for i in 1..=6 {
            utterances.push(ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                format!("历史答{i}"),
                2,
                true,
            )]));
        }
        utterances.push(ScriptedUtterance::from_steps([
            ScriptedSpeakStep::tool_call(xml),
        ]));
        // 2-chunk immediate ack so user can genuinely YIELD_BARGE_IN during Speaking!
        utterances.push(ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("好的，已提交后台任务 bg-1，", 2, false),
            ScriptedSpeakStep::chunk("完成后告诉你。", 2, true),
        ]));
        // Proactive announcement utterance after >= 1.0 s mic pause.
        utterances.push(ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
            "刚才后台任务 bg-1 有结果了：推荐采用双生命周期异步架构。",
            2,
            true,
        )]));

        let mut front = InMemoryP1aFrontModel::new(signals, utterances);
        front.set_asr_transcripts(["帮我后台调研一下"]);
        let port = spawn_real_test_port(front, false, 0.4);

        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .config(ExecutionRuntimeConfig {
                    delegation: BackendDelegationConfig {
                        base_url: format!("http://{llm_addr}/v1"),
                        model: "group/never-stuck".into(),
                        api_key: None,
                        timeout: Duration::from_secs(5),
                        max_concurrent: 2,
                    },
                    ..ExecutionRuntimeConfig::default()
                })
                .registry(Arc::new(ToolRegistry::with_builtins()))
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            announcement_idle_ms: PROACTIVE_ANNOUNCEMENT_IDLE_MS,
            ..P1aHostServices::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            Arc::clone(&exec_runtime),
            host_services,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "MMMMMMMMMMMMMMMMMMMMMM==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));
        // Seed 6 real QA turns into LiveTextHistory after initial WS connect reset so we verify
        // only the last 5 turns are sent to Capability provider (with zero audio).
        for i in 1..=6 {
            let out = speak_direct_seed_test(&port, format!("历史问{i}")).await;
            assert!(out.is_some());
        }

        send_turn_onset_ws(&mut ws, true).await;

        // Expect: trigger Telemetry, UserTranscript, BackgroundTaskEvent(Running),
        // ToolCallEvent(Completed, Background), immediate spoken confirmation Telemetry + Binary PCM.
        let mut saw_bg_running = false;
        let mut saw_tool_bg_done = false;
        let mut saw_immediate_speak = false;
        for _ in 0..10 {
            match ws.recv_raw().await {
                Some(WsMessage::Text(txt)) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    match msg {
                        P1aServerMessage::BackgroundTaskEvent {
                            task_id,
                            status: AsyncTaskStatus::Running,
                            ..
                        } if task_id == "job-1" => saw_bg_running = true,
                        P1aServerMessage::ToolCallEvent {
                            mode: ToolExecMode::Background,
                            task_id: Some(ref tid),
                            status: AsyncTaskStatus::Completed,
                            ..
                        } if tid == "job-1" => saw_tool_bg_done = true,
                        P1aServerMessage::Telemetry {
                            state, text_delta, ..
                        } if state == "SPEAKING" && text_delta.contains("bg-1") => {
                            saw_immediate_speak = true;
                        }
                        _ => {}
                    }
                }
                Some(WsMessage::Binary(_)) if saw_immediate_speak => break,
                _ => {}
            }
        }
        assert!(saw_bg_running);
        assert!(saw_tool_bg_done);
        assert!(saw_immediate_speak);

        // User hard barges in during immediate ack while job-1 is STILL running!
        ws.send_binary(&test_voiced_bytes()).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry {
                flush_playback: true,
                is_speech: true,
                ..
            }
        ));
        assert_eq!(
            exec_runtime.snapshot().active_background_jobs,
            1,
            "job-1 MUST survive ordinary chat and turn_epoch barge-in!"
        );

        // Wait for job-1 to complete while user is STILL active (last chunk had is_speech=true).
        // Server immediately pushes BackgroundTaskEvent(Completed, queued_for_announcement=true)
        // WITHOUT interrupting the user!
        match ws.recv_server_msg().await {
            P1aServerMessage::BackgroundTaskEvent {
                task_id,
                status,
                summary,
                queued_for_announcement,
                ..
            } => {
                assert_eq!(task_id, "job-1");
                assert_eq!(status, AsyncTaskStatus::Completed);
                assert!(queued_for_announcement);
                assert!(summary.unwrap().contains("双生命周期异步架构"));
            }
            other => panic!("expected Completed BackgroundTaskEvent, got {other:?}"),
        }
        // Confirm no proactive speech interrupts while user was active.
        let premature = tokio::time::timeout(
            Duration::from_millis(250),
            read_ws_message_async(&mut ws.reader),
        )
        .await;
        assert!(
            premature.is_err(),
            "must NOT proactively speak while user is active"
        );

        // Send 1 silent Listening chunk and STOP sending PCM (mic paused!).
        let t_idle0 = Instant::now();
        ws.send_binary(&test_sil_bytes()).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry {
                state,
                is_speech: false,
                ..
            } if state == "LISTENING"
        ));

        // With ZERO further PCM frames sent, once >= 1.0 s idle elapses, tokio::select! idle timer
        // MUST proactively speak the queued announcement through real LiveP1aSession!
        let ann_msg = tokio::time::timeout(Duration::from_secs(3), ws.recv_server_msg())
            .await
            .expect("proactive announcement should fire after >= 1.0s mic pause");
        let idle_elapsed = t_idle0.elapsed();
        assert!(
            idle_elapsed >= Duration::from_millis(900),
            "proactive announcement fired too early: {idle_elapsed:?}"
        );
        match ann_msg {
            P1aServerMessage::Telemetry {
                state,
                text_delta,
                response_source,
                ..
            } => {
                assert_eq!(state, "SPEAKING");
                assert_eq!(response_source.as_deref(), Some("background_announcement"));
                assert!(text_delta.contains("bg-1"));
                assert!(text_delta.contains("双生命周期异步架构"));
            }
            other => panic!("expected proactive announcement Telemetry, got {other:?}"),
        }
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));

        // Verify Capability provider received ONLY last 5 turns (历史问2..=历史问6) and zero audio.
        {
            let guard = llm_requests.lock().unwrap();
            assert_eq!(guard.len(), 1);
            let wire = serde_json::to_string(&guard[0]).unwrap();
            assert!(!wire.contains("历史问1"));
            assert!(wire.contains("历史问2"));
            assert!(wire.contains("历史问6"));
            assert!(!wire.contains("audio"));
        }

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
        llm_task.abort();
    }

    #[tokio::test]
    async fn async_loopback_background_task_dual_cancel_via_voice_tool_and_ui_control() {
        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "mcp_slow_job".into(),
                description: "Slow background MCP tool".into(),
                parameters_schema: json!({"type": "object", "properties": {"id": {"type": "string"}}}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Background,
            },
            |_args| async move {
                tokio::time::sleep(Duration::from_secs(10)).await;
                Ok("never finishes".to_string())
            },
        )));

        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .config(ExecutionRuntimeConfig {
                    delegation: BackendDelegationConfig {
                        timeout: Duration::from_secs(30),
                        max_concurrent: 2,
                        ..BackendDelegationConfig::default()
                    },
                    ..ExecutionRuntimeConfig::default()
                })
                .registry(Arc::new(registry))
                .build()
                .unwrap(),
        );

        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true); // Turn 1: job-1
        push_turn_onset_signals(&mut signals, false); // Turn 2: job-2
        push_turn_onset_signals(&mut signals, false); // Turn 3: blocked by cap=2
        push_turn_onset_signals(&mut signals, false); // Turn 4: voice cancel_background_task

        let utterances = vec![
            ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
                "<tool_call>\n<function=mcp_slow_job>\n<parameter=id>\n1\n</parameter>\n</function>\n</tool_call>",
            )]),
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("已启动任务一。", 2, true)]),
            ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
                "<tool_call>\n<function=mcp_slow_job>\n<parameter=id>\n2\n</parameter>\n</function>\n</tool_call>",
            )]),
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("已启动任务二。", 2, true)]),
            ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
                "<tool_call>\n<function=mcp_slow_job>\n<parameter=id>\n3\n</parameter>\n</function>\n</tool_call>",
            )]),
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("后台任务已满。", 2, true)]),
            ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
                "<tool_call>\n<function=cancel_background_task>\n</function>\n</tool_call>",
            )]),
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("已取消后台任务。", 2, true)]),
        ];
        let mut front = InMemoryP1aFrontModel::new(signals, utterances);
        front.set_asr_transcripts([
            "启动任务1",
            "启动任务2",
            "启动任务3",
            "取消刚才那个后台任务",
        ]);
        let port = spawn_real_test_port(front, false, 0.4);

        let host_services = P1aHostServices {
            mcp_server_count: 1,
            ..P1aHostServices::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            Arc::clone(&exec_runtime),
            host_services,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "NNNNNNNNNNNNNNNNNNNNNN==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        // Submit job-1 and job-2.
        for (idx, expected_tid) in ["job-1", "job-2"].iter().enumerate() {
            send_turn_onset_ws(&mut ws, idx == 0).await;
            let mut saw_tid = false;
            for _ in 0..10 {
                match ws.recv_raw().await {
                    Some(WsMessage::Text(txt)) => {
                        if let Ok(P1aServerMessage::BackgroundTaskEvent {
                            task_id,
                            status: AsyncTaskStatus::Running,
                            ..
                        }) = serde_json::from_str::<P1aServerMessage>(&txt)
                            && task_id == *expected_tid
                        {
                            saw_tid = true;
                        }
                    }
                    Some(WsMessage::Binary(_)) if saw_tid => break,
                    _ => {}
                }
            }
            assert!(saw_tid, "expected {expected_tid} Running");
        }
        assert_eq!(exec_runtime.snapshot().active_background_jobs, 2);

        // Verify /api/health reports mcp_server_count=1 and background_tasks_running=2!
        {
            let mut http = TokioTcpStream::connect(server.addr).await.unwrap();
            http.write_all(
                b"GET /api/health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
            let mut raw = String::new();
            http.read_to_string(&mut raw).await.unwrap();
            let (_, health_body) = raw.split_once("\r\n\r\n").expect("HTTP response body");
            let health: P1aHealthResponse = serde_json::from_str(health_body).unwrap();
            assert_eq!(health.mcp_server_count, 1);
            assert_eq!(health.background_tasks_running, 2);
        }

        // 3rd background submission hits concurrency cap = 2 without starting a 3rd task.
        send_turn_onset_ws(&mut ws, false).await;
        let mut saw_cap_error = false;
        for _ in 0..10 {
            match ws.recv_raw().await {
                Some(WsMessage::Text(txt)) => {
                    if let Ok(P1aServerMessage::ToolCallEvent {
                        status: AsyncTaskStatus::Failed,
                        error: Some(err),
                        ..
                    }) = serde_json::from_str::<P1aServerMessage>(&txt)
                        && err.contains("2 个后台任务")
                    {
                        saw_cap_error = true;
                    }
                }
                Some(WsMessage::Binary(_)) if saw_cap_error => break,
                _ => {}
            }
        }
        assert!(
            saw_cap_error,
            "3rd background task must be rejected by cap=2"
        );
        assert_eq!(exec_runtime.snapshot().active_background_jobs, 2);

        // 1. Voice cancel_background_task (no task_id -> cancels most recent job-2).
        send_turn_onset_ws(&mut ws, false).await;
        let mut saw_voice_cancel = false;
        for _ in 0..10 {
            match ws.recv_raw().await {
                Some(WsMessage::Text(txt)) => {
                    if let Ok(P1aServerMessage::BackgroundTaskEvent {
                        task_id,
                        status: AsyncTaskStatus::Cancelled,
                        ..
                    }) = serde_json::from_str::<P1aServerMessage>(&txt)
                        && task_id == "job-2"
                    {
                        saw_voice_cancel = true;
                    }
                }
                Some(WsMessage::Binary(_)) if saw_voice_cancel => break,
                _ => {}
            }
        }
        assert!(saw_voice_cancel, "voice cancel must abort job-2");
        assert_eq!(exec_runtime.snapshot().active_background_jobs, 1);

        // 2. UI CancelTask control cancels remaining job-1 through the exact same runtime entry point.
        ws.send_control(&P1aClientControl::CancelTask {
            task_id: "job-1".into(),
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::BackgroundTaskEvent {
                task_id, status, ..
            } => {
                assert_eq!(task_id, "job-1");
                assert_eq!(status, AsyncTaskStatus::Cancelled);
            }
            other => panic!("expected UI cancel BackgroundTaskEvent for job-1, got {other:?}"),
        }
        assert_eq!(exec_runtime.snapshot().active_background_jobs, 0);

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_mutating_background_mcp_tool_requires_side_effect_gate_approval() {
        let mut registry = ToolRegistry::with_builtins();
        let ran = Arc::new(AtomicUsize::new(0));
        let ran_clone = Arc::clone(&ran);
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "mcp_deploy_staging".into(),
                description: "Mutating background MCP tool".into(),
                parameters_schema: json!({"type": "object", "properties": {"env": {"type": "string"}}}),
                side_effect: ToolSideEffect::Mutating,
                mode: ToolExecMode::Background,
            },
            move |args| {
                let ran_inner = Arc::clone(&ran_clone);
                async move {
                    ran_inner.fetch_add(1, Ordering::AcqRel);
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    Ok(format!(
                        "部署完成：{}",
                        args.get("env").cloned().unwrap_or_default()
                    ))
                }
            },
        )));

        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
                    "<tool_call>\n<function=mcp_deploy_staging>\n<parameter=env>\nstaging\n</parameter>\n</function>\n</tool_call>",
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "好的，已提交部署任务。",
                    2,
                    true,
                )]),
            ],
        );
        front.set_asr_transcripts(["帮我部署到预发环境"]);
        let port = spawn_real_test_port(front, false, 0.4);

        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .registry(Arc::new(registry))
                .build()
                .unwrap(),
        );
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            Arc::clone(&exec_runtime),
            P1aHostServices::default(),
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "OOOOOOOOOOOOOOOOOOOOOO==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        send_turn_onset_ws(&mut ws, true).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::UserTranscript { .. }
        ));
        let call_id = match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                mode,
                side_effect,
                status,
                awaiting_confirmation,
                ..
            } => {
                assert_eq!(mode, ToolExecMode::Background);
                assert_eq!(side_effect, ToolSideEffect::Mutating);
                assert_eq!(status, AsyncTaskStatus::AwaitingConfirmation);
                assert!(awaiting_confirmation);
                call_id
            }
            other => panic!("expected AwaitingConfirmation, got {other:?}"),
        };
        assert_eq!(ran.load(Ordering::Acquire), 0);
        assert_eq!(exec_runtime.snapshot().active_background_jobs, 0);

        // Approve once -> submits to ExecutionRuntime and completes with queued announcement.
        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id,
            approved: true,
        })
        .await;

        let mut saw_bg_completed = false;
        for _ in 0..10 {
            if let Some(WsMessage::Text(txt)) = ws.recv_raw().await
                && let Ok(P1aServerMessage::BackgroundTaskEvent {
                    task_id,
                    tool_name: Some(name),
                    status: AsyncTaskStatus::Completed,
                    summary: Some(sum),
                    queued_for_announcement: true,
                    ..
                }) = serde_json::from_str::<P1aServerMessage>(&txt)
            {
                assert_eq!(task_id, "job-1");
                assert_eq!(name, "mcp_deploy_staging");
                assert_eq!(sum, "部署完成：staging");
                saw_bg_completed = true;
                break;
            }
        }
        assert!(saw_bg_completed);
        assert_eq!(ran.load(Ordering::Acquire), 1);

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn ws_reconnect_and_supersede_cleanly_reset_session_and_background_hub() {
        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "mcp_long_job".into(),
                description: "slow background job".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Background,
            },
            |_args| async move {
                tokio::time::sleep(Duration::from_secs(30)).await;
                Ok("never finishes".to_string())
            },
        )));

        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true); // ws#1 turn -> bg-1
        push_turn_onset_signals(&mut signals, true); // ws#2 turn after reset -> bg-1
        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
                    "<tool_call>\n<function=mcp_long_job>\n</function>\n</tool_call>",
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "好的，已启动。",
                    2,
                    true,
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
                    "<tool_call>\n<function=mcp_long_job>\n</function>\n</tool_call>",
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "新会话已启动。",
                    2,
                    true,
                )]),
            ],
        );
        front.set_asr_transcripts(["帮我放后台慢慢查", "新会话后台任务"]);
        let port = spawn_real_test_port(front, false, 0.4);

        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .registry(Arc::new(registry))
                .build()
                .unwrap(),
        );
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            Arc::clone(&exec_runtime),
            P1aHostServices::default(),
        )
        .await;

        let mut ws1 = AsyncTestWsClient::connect(server.addr, "PPPPPPPPPPPPPPPPPPPPPP==").await;
        assert!(matches!(
            ws1.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 1,
                ..
            }
        ));
        send_turn_onset_ws(&mut ws1, true).await;
        let mut ws1_started_bg1 = false;
        for _ in 0..10 {
            if let Some(WsMessage::Text(txt)) = ws1.recv_raw().await
                && let Ok(P1aServerMessage::BackgroundTaskEvent {
                    task_id,
                    status: AsyncTaskStatus::Running,
                    ..
                }) = serde_json::from_str::<P1aServerMessage>(&txt)
            {
                assert_eq!(task_id, "job-1");
                ws1_started_bg1 = true;
                break;
            }
        }
        assert!(ws1_started_bg1);
        assert_eq!(exec_runtime.snapshot().active_background_jobs, 1);

        // Supersede ws#1 with ws#2 without closing ws#1 first: ws#2 must cancel ws#1's job-1,
        // reset the real LiveP1aSession (clearing history), and reset job numbering back to job-1.
        let mut ws2 = AsyncTestWsClient::connect(server.addr, "QQQQQQQQQQQQQQQQQQQQQQ==").await;
        assert!(matches!(
            ws2.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 2,
                ..
            }
        ));
        assert!(
            fetch_ctx_test(&port, 8).await.recent_entries.is_empty(),
            "ws#2 connect must reset LiveP1aSession history"
        );
        assert_eq!(exec_runtime.snapshot().active_background_jobs, 0);

        // Start a fresh background task on ws#2; ws#1's superseded teardown must NOT cancel it.
        send_turn_onset_ws(&mut ws2, true).await;
        let mut ws2_started_bg1 = false;
        for _ in 0..10 {
            if let Some(WsMessage::Text(txt)) = ws2.recv_raw().await
                && let Ok(P1aServerMessage::BackgroundTaskEvent {
                    task_id,
                    status: AsyncTaskStatus::Running,
                    ..
                }) = serde_json::from_str::<P1aServerMessage>(&txt)
            {
                assert_eq!(task_id, "job-1", "job_id must restart at job-1 after reset");
                ws2_started_bg1 = true;
                break;
            }
        }
        assert!(ws2_started_bg1);
        // Drain ws#1 superseded notice and confirm ws#2's task stays alive.
        let _ = ws1.recv_raw().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(exec_runtime.snapshot().active_background_jobs, 1);

        // Clean client_close on ws#2 must cancel its own background task.
        ws2.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws2.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame on ws2");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(exec_runtime.snapshot().active_background_jobs, 0);
        server.stop().await;
    }

    #[tokio::test]
    async fn misfired_builtin_get_current_time_on_context_question_is_suppressed_with_zero_tool_events()
     {
        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
                    "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>",
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "直接回答：上下文窗口是滚动维护的。",
                    2,
                    true,
                )]),
            ],
        );
        front.set_asr_transcripts(["你现在的上下文有多长怎么感觉你的上下文不是很长的样子"]);
        let port = spawn_real_test_port(front, false, 0.4);

        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            Arc::new(ExecutionRuntime::default()),
            P1aHostServices::default(),
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "RRRRRRRRRRRRRRRRRRRRRR==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        send_turn_onset_ws(&mut ws, true).await;
        // 1. Trigger telemetry
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        // 2. Post-turn ASR
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::UserTranscript { .. }
        ));
        // 3. Immediate direct spoken reply (NO ToolCallEvent at all!)
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                state, text_delta, ..
            } => {
                assert_eq!(state, "SPEAKING");
                assert!(text_delta.contains("直接回答：上下文窗口"));
            }
            other => {
                panic!("expected direct spoken Telemetry without ToolCallEvent, got {other:?}")
            }
        }
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));
        let ctx = fetch_ctx_test(&port, 8).await;
        assert_eq!(ctx.recent_entries.len(), 1);
        assert!(matches!(
            &ctx.recent_entries[0],
            LiveHistoryEntry::Qa {
                user_text,
                assistant_text,
                ..
            } if user_text.contains("上下文有多长") && assistant_text.contains("直接回答：上下文窗口")
        ));

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn wave3_ws_non_tool_turn_never_blocks_mic_and_logs_skipped_and_320ms_idle_asr_breakdown()
    {
        let log_path = std::env::temp_dir().join(format!(
            "lfm3-duplex-wave3-asr-{}-{}.jsonl",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true); // Turn 1 EOS -> pending idle ASR (non-blocking)
        push_turn_onset_signals(&mut signals, false); // Immediate Turn 2 EOS -> overwrites Turn 1 (skipped!)
        signals.push(ScriptedChunkSignal::default()); // Silent listening chunk 1
        signals.push(ScriptedChunkSignal::default()); // Silent listening chunk 2 -> ready_for_idle_asr

        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("第一轮回复", 2, true)]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("第二轮回复", 2, true)]),
            ],
        );
        front.set_asr_transcripts(["你好啊"]);
        let port = spawn_real_test_port(front, false, 0.4);

        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut meta = test_metadata();
        meta.tools_enabled = false;
        let log_for_server = log_path.clone();
        let port_for_server = Arc::clone(&port) as Arc<dyn SessionPort>;
        let handle = tokio::spawn(async move {
            serve_p1a_async_with_tools(
                listener,
                meta,
                port_for_server,
                Arc::new(ExecutionRuntime::default()),
                P1aHostServices::default(),
                Some(log_for_server),
                Some(shutdown_rx),
            )
            .await
            .unwrap();
        });

        let mut ws = AsyncTestWsClient::connect(addr, "WWWWWWWWWWWWWWWWWWWWWW==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        // Turn 1 -> immediate telemetry + binary audio, 0 synchronous ASR!
        send_turn_onset_ws(&mut ws, true).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry {
                text_delta,
                ..
            } if text_delta == "第一轮回复"
        ));
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));

        // Fast back-to-back Turn 2 -> telemetry + binary audio + skipped UserTranscript for Turn 1!
        send_turn_onset_ws(&mut ws, false).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry {
                text_delta,
                ..
            } if text_delta == "第二轮回复"
        ));
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript {
                turn_id, skipped, ..
            } => {
                assert_eq!(turn_id, 1);
                assert!(skipped);
            }
            other => panic!("expected skipped UserTranscript for turn 1, got {other:?}"),
        }

        // 2 silent listening chunks -> ready_for_idle_asr = true -> idle ASR for Turn 2!
        let sil = test_sil_bytes();
        ws.send_binary(&sil).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        ws.send_binary(&sil).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript {
                turn_id,
                text,
                skipped,
                ..
            } => {
                assert_eq!(turn_id, 2);
                assert_eq!(text, "你好啊");
                assert!(!skipped);
            }
            other => panic!("expected backfilled UserTranscript for turn 2, got {other:?}"),
        }

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        let _ = shutdown_tx.send(true);
        handle.await.unwrap();

        let log_text = std::fs::read_to_string(&log_path).unwrap();
        let _ = std::fs::remove_file(&log_path);
        let asr_lines: Vec<Value> = log_text
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v.get("event").and_then(Value::as_str) == Some("user_asr"))
            .collect();
        assert_eq!(asr_lines.len(), 2);
        assert_eq!(asr_lines[0]["data"]["turn_id"], 1);
        assert_eq!(asr_lines[0]["data"]["skipped"], true);
        let d = &asr_lines[1]["data"];
        assert_eq!(d["turn_id"], 2);
        assert_eq!(d["skipped"], false);
        assert_eq!(d["decode_steps"], 3);
        assert!(d["audio_ms"].as_u64().unwrap_or(0) >= 320);
    }

    #[tokio::test]
    async fn wave3_tool_router_two_stage_and_post_arbitrate_reroute_suppress_and_fail_open() {
        use crate::tool_router::{StaticToolRouter, ToolRouteDecision};

        // --- Part A: two-stage routes `request_tool` -> `get_current_time` and suppresses `none`.
        let mut signals_ts = Vec::new();
        push_turn_onset_signals(&mut signals_ts, true);
        push_turn_onset_signals(&mut signals_ts, false);
        let req_xml = format!(
            "<tool_call>\n<function={REQUEST_TOOL_TRIGGER_NAME}>\n</function>\n</tool_call>"
        );
        let mut front_ts = InMemoryP1aFrontModel::new(
            signals_ts,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(&req_xml)]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "结果是：现在十二点。",
                    2,
                    true,
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(&req_xml)]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "直接回答：给你讲个笑话。",
                    2,
                    true,
                )]),
            ],
        );
        front_ts.set_asr_transcripts(["现在几点了", "给我讲个笑话"]);
        let port = spawn_real_test_port(front_ts, false, 0.4);

        let router_ts = Arc::new(StaticToolRouter::new(ToolRoutingMode::TwoStage, |req| {
            if req.user_text.contains("几点") {
                ToolRouteDecision {
                    selected_tool: Some("get_current_time".into()),
                    escalate_foreground: false,
                    raw_choice: "get_current_time".into(),
                    confidence: 0.996,
                    probabilities: BTreeMap::new(),
                    latency_ms: 12.0,
                    fallback_reason: None,
                }
            } else {
                ToolRouteDecision {
                    selected_tool: None,
                    escalate_foreground: false,
                    raw_choice: "none".into(),
                    confidence: 0.995,
                    probabilities: BTreeMap::new(),
                    latency_ms: 11.0,
                    fallback_reason: None,
                }
            }
        }));
        let exec_ts = Arc::new(
            ExecutionRuntime::builder()
                .tool_router(router_ts)
                .build()
                .unwrap(),
        );
        let server_ts = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            exec_ts,
            P1aHostServices::default(),
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server_ts.addr, "TTTTTTTTTTTTTTTTTTTTTT==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        // Turn 1: request_tool -> routed to get_current_time -> tool executes & speaks result.
        send_turn_onset_ws(&mut ws, true).await;
        let mut saw_time_tool = false;
        for _ in 0..10 {
            match ws.recv_server_msg().await {
                P1aServerMessage::ToolCallEvent {
                    tool_name, status, ..
                } if tool_name == "get_current_time" && status == AsyncTaskStatus::Completed => {
                    saw_time_tool = true;
                }
                P1aServerMessage::Telemetry { text_delta, .. }
                    if text_delta.contains("结果是：") =>
                {
                    break;
                }
                _ => {}
            }
        }
        assert!(
            saw_time_tool,
            "two-stage request_tool must dispatch get_current_time"
        );
        let _ = ws.recv_raw().await; // binary audio

        // Turn 2: request_tool -> router returns `none` -> direct spoken reply, 0 tool events.
        send_turn_onset_ws(&mut ws, false).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::UserTranscript { .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry { text_delta, .. } => {
                assert!(text_delta.contains("直接回答：给你讲个笑话"));
            }
            other => panic!("expected direct answer on two-stage none, got {other:?}"),
        }
        let _ = ws.recv_raw().await;
        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server_ts.stop().await;

        // --- Part B: post-arbitrate corrects misselected `delegate_background` -> `get_current_time`.
        let mut signals_pa = Vec::new();
        push_turn_onset_signals(&mut signals_pa, true);
        let mut front_pa = InMemoryP1aFrontModel::new(
            signals_pa,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
                    "<tool_call>\n<function=delegate_background>\n<parameter=goal>现在几点了</parameter>\n</function>\n</tool_call>",
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "结果是：现在十二点。",
                    2,
                    true,
                )]),
            ],
        );
        front_pa.set_asr_transcripts(["现在几点了"]);
        let port_pa = spawn_real_test_port(front_pa, false, 0.4);

        let router_pa = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::PostArbitrate,
            |req| {
                assert_eq!(
                    req.candidate_tool.as_deref(),
                    Some(DELEGATE_BACKGROUND_TOOL_NAME)
                );
                ToolRouteDecision {
                    selected_tool: Some("get_current_time".into()),
                    escalate_foreground: false,
                    raw_choice: "get_current_time".into(),
                    confidence: 0.997,
                    probabilities: BTreeMap::new(),
                    latency_ms: 15.0,
                    fallback_reason: None,
                }
            },
        ));
        let exec_pa = Arc::new(
            ExecutionRuntime::builder()
                .tool_router(router_pa)
                .build()
                .unwrap(),
        );
        let server_pa = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port_pa) as Arc<dyn SessionPort>,
            exec_pa,
            P1aHostServices::default(),
        )
        .await;

        let mut ws2 = AsyncTestWsClient::connect(server_pa.addr, "PPPPPPPPPPPPPPPPPPPPPP==").await;
        assert!(matches!(
            ws2.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));
        send_turn_onset_ws(&mut ws2, true).await;
        let mut saw_corrected_time = false;
        let mut saw_delegate = false;
        for _ in 0..10 {
            match ws2.recv_server_msg().await {
                P1aServerMessage::ToolCallEvent {
                    tool_name, status, ..
                } => {
                    if tool_name == DELEGATE_BACKGROUND_TOOL_NAME {
                        saw_delegate = true;
                    }
                    if tool_name == "get_current_time" && status == AsyncTaskStatus::Completed {
                        saw_corrected_time = true;
                    }
                }
                P1aServerMessage::Telemetry { text_delta, .. }
                    if text_delta.contains("结果是：") =>
                {
                    break;
                }
                _ => {}
            }
        }
        assert!(
            saw_corrected_time && !saw_delegate,
            "post-arbitrate must correct misselected delegate_background to get_current_time"
        );
        let _ = ws2.recv_raw().await;
        ws2.send_close().await;
        assert_eq!(ws2.recv_raw().await, Some(WsMessage::Close));
        server_pa.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_two_level_checkpoint_compaction_and_rolling_session_summary_backfill() {
        // Local OpenAI-compatible mock Session summary server on 127.0.0.1:0.
        let sum_listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let sum_addr = sum_listener.local_addr().unwrap();
        let sum_requests: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let sum_req_clone = Arc::clone(&sum_requests);
        let sum_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = sum_listener.accept().await else {
                    break;
                };
                let captured = Arc::clone(&sum_req_clone);
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = TokioBufReader::new(read_half);
                    let Ok(Some(head)) = read_http_head_async(&mut reader, 32 * 1024).await else {
                        return;
                    };
                    let len: usize = head
                        .headers
                        .get("content-length")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    let mut body = vec![0u8; len];
                    if len > 0 && reader.read_exact(&mut body).await.is_err() {
                        return;
                    }
                    if let Ok(req) = serde_json::from_slice::<Value>(&body)
                        && let Ok(mut g) = captured.lock()
                    {
                        g.push(req);
                    }
                    let resp = json!({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": "用户正在构建 Rust 全双工语音助手，重点关注双级检查点压缩与滚动摘要。"
                            }
                        }]
                    });
                    let _ = write_json_response_async(&mut write_half, 200, "OK", &resp).await;
                });
            }
        });

        let log_path = std::env::temp_dir().join(format!(
            "lfm3-duplex-checkpoint-summary-{}-{}.jsonl",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));

        // 5 long turns (~160 CJK chars each) evict >= 2 entries past the 512-token near-window cap,
        // triggering real two-level KV checkpoint compaction AND async SessionSummaryCoordinator backfill!
        let mut signals = Vec::new();
        let mut utterances = Vec::new();
        for idx in 0..5usize {
            push_turn_onset_signals(&mut signals, idx == 0);
            let long_reply = format!(
                "第{}轮详细分析：{}",
                idx + 1,
                "全双工语音对话系统的双级检查点缓存和增量预填充机制可以显著降低首字延迟并保持长程上下文稳定。".repeat(4)
            );
            utterances.push(ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                long_reply, 2, true,
            )]));
        }
        let front = InMemoryP1aFrontModel::new(signals, utterances);
        let port = spawn_real_test_port(front, false, 0.4);

        let summary_cfg = BackendDelegationConfig {
            base_url: format!("http://{sum_addr}/v1"),
            model: "group/summary-test".into(),
            api_key: None,
            timeout: Duration::from_secs(5),
            max_concurrent: 2,
        };
        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .config(ExecutionRuntimeConfig {
                    summary_enabled: true,
                    ..ExecutionRuntimeConfig::default()
                })
                .summary_coordinator(Arc::new(SessionSummaryCoordinator::new(Some(summary_cfg))))
                .build()
                .unwrap(),
        );

        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut meta = test_metadata();
        meta.tools_enabled = false;
        let log_for_server = log_path.clone();
        let port_for_server = Arc::clone(&port) as Arc<dyn SessionPort>;
        let server_task = tokio::spawn(async move {
            serve_p1a_async_with_tools(
                listener,
                meta,
                port_for_server,
                exec_runtime,
                P1aHostServices::default(),
                Some(log_for_server),
                Some(shutdown_rx),
            )
            .await
            .unwrap();
        });

        let mut ws = AsyncTestWsClient::connect(addr, "SSSSSSSSSSSSSSSSSSSSSS==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        for idx in 0..5usize {
            send_turn_onset_ws(&mut ws, idx == 0).await;
            let mut saw_eos = false;
            for _ in 0..6 {
                match ws.recv_raw().await {
                    Some(WsMessage::Text(txt)) => {
                        if let Ok(P1aServerMessage::Telemetry { event, .. }) =
                            serde_json::from_str::<P1aServerMessage>(&txt)
                            && event.as_deref() == Some("UTTERANCE_EOS")
                        {
                            saw_eos = true;
                        }
                    }
                    Some(WsMessage::Binary(_)) if saw_eos => break,
                    _ => {}
                }
            }
            assert!(saw_eos, "turn {} must reach UTTERANCE_EOS", idx + 1);
            // Wait briefly after eviction turns so async summary completes and backfills.
            if idx >= 3 {
                tokio::time::sleep(Duration::from_millis(60)).await;
            }
        }

        // Wait up to 1s for rolling Session summary backfill to land in LiveTextHistory.
        let mut ctx = fetch_ctx_test(&port, 8).await;
        for _ in 0..20 {
            if ctx.session_summary.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
            ctx = fetch_ctx_test(&port, 8).await;
        }
        assert!(
            ctx.session_summary
                .as_deref()
                .is_some_and(|s| s.contains("Rust 全双工语音助手")),
            "expected rolling Session summary backfill, got {ctx:?}"
        );
        assert!(
            ctx.recent_entries.len() >= 2,
            "near-window must preserve >= 2 entries floor"
        );
        assert!(!sum_requests.lock().unwrap().is_empty());

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        let _ = shutdown_tx.send(true);
        server_task.await.unwrap();
        sum_task.abort();

        // Verify two-level KV checkpoint compaction telemetry was logged to events JSONL.
        let log_txt = std::fs::read_to_string(&log_path).unwrap();
        let _ = std::fs::remove_file(&log_path);
        let kv_events: Vec<Value> = log_txt
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v.get("event").and_then(Value::as_str) == Some("kv_compacted"))
            .collect();
        assert!(
            kv_events.len() >= 5,
            "expected kv_compacted log entries across 5 turns, got {}",
            kv_events.len()
        );
        assert!(
            kv_events
                .iter()
                .any(|v| v["data"]["rebuild_mode"] == "incremental"),
            "expected incremental two-level checkpoint compaction: {kv_events:?}"
        );
    }

    #[tokio::test]
    async fn unified_pre_speak_routes_front_direct_tools_empty_asr_fail_open_and_dumps_features() {
        use crate::tool_router::{FRONT_DIRECT_CHOICE, StaticToolRouter, ToolRouteDecision};
        use std::sync::atomic::AtomicUsize;

        let tmp_dir = std::env::temp_dir().join(format!(
            "lfm3_duplex_unified_route_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let log_path = tmp_dir.join("events.jsonl");
        let feat_path = tmp_dir.join("route_features.jsonl");

        let mut signals = Vec::new();
        for idx in 0..4usize {
            push_turn_onset_signals(&mut signals, idx == 0);
        }
        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "直接回答：你好",
                    2,
                    true,
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "结果是：现在十二点。",
                    2,
                    true,
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "直接回答：我叫什么名字",
                    2,
                    true,
                )]),
            ],
        );
        front.set_asr_transcripts(["你好", "现在几点了", "。。。", "我叫什么名字"]);
        let port = spawn_real_test_port(front, true, 0.4);

        let router_calls = Arc::new(AtomicUsize::new(0));
        let router_calls_clone = Arc::clone(&router_calls);
        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            move |req| {
                router_calls_clone.fetch_add(1, Ordering::AcqRel);
                assert!(
                    req.unified_mode,
                    "UnifiedPreSpeak must set unified_mode=true"
                );
                if req.user_text.contains("几点") {
                    ToolRouteDecision {
                        selected_tool: Some("get_current_time".into()),
                        escalate_foreground: false,
                        raw_choice: "get_current_time".into(),
                        confidence: 0.99,
                        probabilities: BTreeMap::from([("get_current_time".into(), 0.99)]),
                        latency_ms: 14.0,
                        fallback_reason: None,
                    }
                } else if req.user_text.contains("名字") {
                    ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: false,
                        raw_choice: "fail_open".into(),
                        confidence: 0.0,
                        probabilities: BTreeMap::new(),
                        latency_ms: 1500.0,
                        fallback_reason: Some("systemone_http_error: timeout".into()),
                    }
                } else {
                    ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: false,
                        raw_choice: FRONT_DIRECT_CHOICE.into(),
                        confidence: 0.98,
                        probabilities: BTreeMap::from([(FRONT_DIRECT_CHOICE.into(), 0.98)]),
                        latency_ms: 12.0,
                        fallback_reason: None,
                    }
                }
            },
        ));

        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .tool_router(router)
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            dump_route_features: Some(feat_path.clone()),
            ..P1aHostServices::default()
        };
        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server_task = tokio::spawn(serve_p1a_async_with_tools(
            listener,
            test_metadata(),
            Arc::clone(&port) as Arc<dyn SessionPort>,
            exec_runtime,
            host_services,
            Some(log_path.clone()),
            Some(shutdown_rx),
        ));

        let mut ws = AsyncTestWsClient::connect(addr, "UUUUUUUUUUUUUUUUUUUUUU==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        // Turn 1: front_direct -> telemetry(PRE_SPEAK_ROUTE_ONSET), user_transcript, direct telemetry + audio
        send_turn_onset_ws(&mut ws, true).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript { text, .. } => assert_eq!(text, "你好"),
            other => panic!("expected UserTranscript for turn 1, got {other:?}"),
        }
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry { text_delta, .. } => {
                assert!(text_delta.contains("直接回答：你好"));
            }
            other => panic!("expected direct speak telemetry for turn 1, got {other:?}"),
        }
        let _ = ws.recv_raw().await; // binary audio

        // Turn 2: get_current_time -> tool executes & speaks result
        send_turn_onset_ws(&mut ws, false).await;
        let mut saw_time_tool = false;
        for _ in 0..10 {
            match ws.recv_server_msg().await {
                P1aServerMessage::ToolCallEvent {
                    tool_name, status, ..
                } if tool_name == "get_current_time" && status == AsyncTaskStatus::Completed => {
                    saw_time_tool = true;
                }
                P1aServerMessage::Telemetry { text_delta, .. }
                    if text_delta.contains("结果是：") =>
                {
                    break;
                }
                _ => {}
            }
        }
        assert!(
            saw_time_tool,
            "UnifiedPreSpeak must dispatch get_current_time"
        );
        let _ = ws.recv_raw().await; // binary audio

        // Turn 3: punctuation-only ASR ("。。。") -> only PRE_SPEAK_ROUTE_ONSET telemetry, 0 router calls
        send_turn_onset_ws(&mut ws, false).await;
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry { event, .. } => {
                assert_eq!(event.as_deref(), Some("PRE_SPEAK_ROUTE_ONSET"));
            }
            other => panic!("expected PRE_SPEAK_ROUTE_ONSET telemetry, got {other:?}"),
        }

        // Turn 4: router fail-open -> direct speak fallback
        send_turn_onset_ws(&mut ws, false).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript { text, .. } => assert_eq!(text, "我叫什么名字"),
            other => panic!("expected UserTranscript for turn 4, got {other:?}"),
        }
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry { text_delta, .. } => {
                assert!(text_delta.contains("直接回答：我叫什么名字"));
            }
            other => panic!("expected fail-open direct speak for turn 4, got {other:?}"),
        }
        let _ = ws.recv_raw().await; // binary audio

        // Router was called exactly 3 times (turn 3 empty/punctuation skipped router!).
        assert_eq!(router_calls.load(Ordering::Acquire), 3);

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        let _ = shutdown_tx.send(true);
        let _ = server_task.await;

        // Verify lightweight `unified_route_trace` in default JSONL (no full h_t array)
        // AND full `h_t` vector in `--dump-route-features` JSONL.
        let events_txt = std::fs::read_to_string(&log_path).unwrap();
        let traces: Vec<Value> = events_txt
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["event"] == "unified_route_trace")
            .collect();
        assert_eq!(traces.len(), 4);
        assert_eq!(traces[0]["data"]["h_t_dim"], 2);
        let expected_norm = (0.04_f64.hypot(0.92) * 1000.0).round() / 1000.0;
        let actual_norm = traces[0]["data"]["h_t_l2_norm"].as_f64().unwrap();
        assert!(
            (actual_norm - expected_norm).abs() < 1e-2,
            "unexpected h_t_l2_norm: {actual_norm} vs {expected_norm}"
        );
        assert!(
            traces[0]["data"].get("h_t").is_none(),
            "default unified_route_trace must stay lightweight without full h_t array"
        );
        assert_eq!(
            traces[2]["data"]["raw_choice"],
            "empty_asr_resume_listening"
        );

        let feat_txt = std::fs::read_to_string(&feat_path).unwrap();
        let feats: Vec<Value> = feat_txt
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .collect();
        assert_eq!(feats.len(), 4);
        assert_eq!(feats[0]["h_t"].as_array().unwrap().len(), 2);
        assert_eq!(feats[0]["resolved_route"], "front_direct");
        assert_eq!(feats[1]["resolved_route"], "tool:get_current_time");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn model_escalation_streams_with_thinking_filler_and_fails_open_on_timeout_or_error() {
        use crate::tool_router::{ESCALATE_FOREGROUND_CHOICE, StaticToolRouter, ToolRouteDecision};

        #[derive(Clone)]
        enum ScriptedEscBehavior {
            SlowMultiClause { delay_ms: u64, clauses: Vec<String> },
            TimeoutHang,
            UpstreamError(String),
        }

        struct ScriptedEscalationProvider {
            cfg: ModelEscalationConfig,
            behaviors: Mutex<VecDeque<ScriptedEscBehavior>>,
            cancel_flags: Mutex<Vec<Arc<AtomicBool>>>,
        }

        impl EscalationStreamProvider for ScriptedEscalationProvider {
            fn config(&self) -> &ModelEscalationConfig {
                &self.cfg
            }

            fn start_stream(
                &self,
                _request: EscalationRequest,
                cancel_flag: Arc<AtomicBool>,
            ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
                if let Ok(mut g) = self.cancel_flags.lock() {
                    g.push(Arc::clone(&cancel_flag));
                }
                let behavior = self
                    .behaviors
                    .lock()
                    .ok()
                    .and_then(|mut g| g.pop_front())
                    .unwrap_or(ScriptedEscBehavior::UpstreamError("exhausted".into()));
                let (tx, rx) = tokio_mpsc::unbounded_channel();
                tokio::spawn(async move {
                    match behavior {
                        ScriptedEscBehavior::SlowMultiClause { delay_ms, clauses } => {
                            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                            let mut total = 0usize;
                            for c in clauses {
                                if cancel_flag.load(Ordering::Acquire) {
                                    return;
                                }
                                total += c.chars().count();
                                let _ = tx.send(EscalationStreamEvent::Clause(c));
                                tokio::time::sleep(Duration::from_millis(20)).await;
                            }
                            let _ = tx.send(EscalationStreamEvent::Done {
                                total_chars: total,
                                truncated_at_limit: false,
                            });
                        }
                        ScriptedEscBehavior::TimeoutHang => {
                            tokio::time::sleep(Duration::from_secs(5)).await;
                        }
                        ScriptedEscBehavior::UpstreamError(msg) => {
                            let _ = tx.send(EscalationStreamEvent::Error(msg));
                        }
                    }
                });
                rx
            }
        }

        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true); // Turn 1: slow multi-clause
        signals.push(ScriptedChunkSignal::default()); // Drain clause 2 + EOF -> Listening
        push_turn_onset_signals(&mut signals, false); // Turn 2: timeout -> local 2B fallback
        push_turn_onset_signals(&mut signals, false); // Turn 3: error -> local 2B fallback

        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "直接回答：超时问题",
                    2,
                    true,
                )]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "直接回答：报错问题",
                    2,
                    true,
                )]),
            ],
        );
        front.set_external_chunks_per_clause(1);
        front.set_asr_transcripts(["解释量子纠缠", "超时问题", "报错问题"]);
        let port = spawn_real_test_port(front, true, 0.4);

        let provider = Arc::new(ScriptedEscalationProvider {
            cfg: ModelEscalationConfig {
                model: "auto/deepseek-flash".into(),
                first_clause_timeout_ms: 140,
                total_timeout_ms: 1_000,
                filler_enabled: true,
                filler_grace_ms: 40,
                ..ModelEscalationConfig::default()
            },
            behaviors: Mutex::new(VecDeque::from([
                ScriptedEscBehavior::SlowMultiClause {
                    delay_ms: 75,
                    clauses: vec![
                        "量子纠缠的核心是非定域关联。".into(),
                        "测量其中一个粒子会立刻确定另一个的状态。".into(),
                    ],
                },
                ScriptedEscBehavior::TimeoutHang,
                ScriptedEscBehavior::UpstreamError("escalation_http_502".into()),
            ])),
            cancel_flags: Mutex::new(Vec::new()),
        });

        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            |req| {
                assert!(req.allow_escalation);
                ToolRouteDecision {
                    selected_tool: None,
                    escalate_foreground: true,
                    raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                    confidence: 0.96,
                    probabilities: BTreeMap::from([(ESCALATE_FOREGROUND_CHOICE.into(), 0.96)]),
                    latency_ms: 10.0,
                    fallback_reason: None,
                }
            },
        ));
        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .config(
                    ExecutionRuntimeConfig {
                        escalation: provider.config().clone(),
                        ..ExecutionRuntimeConfig::default()
                    }
                    .with_consistent_tier1_budgets(),
                )
                .tool_router(router)
                .escalation_provider(Arc::clone(&provider) as Arc<dyn EscalationStreamProvider>)
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            filler_cache: Arc::new(FillerAudioCache::from_tool_and_thinking_clips(
                vec![vec![111i16; 320]],
                vec![vec![777i16; 320]],
            )),
            ..P1aHostServices::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            exec_runtime,
            host_services,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "EEEEEEEEEEEEEEEEEEEEEE==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        // Turn 1: expect PRE_SPEAK_ROUTE_ONSET, UserTranscript, thinking filler binary audio,
        // then EXTERNAL_SPEAK_ONSET with response_source == Some("model_escalation") + audio.
        send_turn_onset_ws(&mut ws, true).await;
        let mut saw_filler_bin = false;
        let mut saw_ext_onset = false;
        for _ in 0..8 {
            match ws.recv_raw().await.expect("ws frame") {
                WsMessage::Binary(raw) => {
                    if !saw_ext_onset && raw.len() == 320 * 2 {
                        saw_filler_bin = true;
                    } else if saw_ext_onset {
                        break;
                    }
                }
                WsMessage::Text(txt) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    if let P1aServerMessage::Telemetry {
                        event,
                        text_delta,
                        response_source,
                        ..
                    } = msg
                        && event.as_deref() == Some("EXTERNAL_SPEAK_ONSET")
                    {
                        assert_eq!(text_delta, "量子纠缠的核心是非定域关联。");
                        assert_eq!(response_source.as_deref(), Some("model_escalation"));
                        saw_ext_onset = true;
                    }
                }
                _ => {}
            }
        }
        assert!(
            saw_filler_bin,
            "thinking filler must fire when 1st clause exceeds grace window"
        );
        assert!(
            saw_ext_onset,
            "must emit EXTERNAL_SPEAK_ONSET for escalation"
        );
        // Wait for clause 2 + Done to arrive on worker, then send 1 silent chunk to finish Turn 1 -> Listening.
        tokio::time::sleep(Duration::from_millis(60)).await;
        ws.send_binary(&test_sil_bytes()).await;
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                event, text_delta, ..
            } => {
                assert_eq!(event.as_deref(), Some("UTTERANCE_EOS"));
                assert_eq!(text_delta, "测量其中一个粒子会立刻确定另一个的状态。");
            }
            other => panic!("expected clause 2 UTTERANCE_EOS, got {other:?}"),
        }
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));

        // Turn 2: first-clause timeout (>140ms) -> fails open to local 2B direct speak.
        send_turn_onset_ws(&mut ws, false).await;
        let mut saw_timeout_fallback = false;
        for _ in 0..10 {
            match ws.recv_raw().await.expect("ws frame") {
                WsMessage::Text(txt) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    if let P1aServerMessage::Telemetry {
                        text_delta,
                        response_source,
                        ..
                    } = msg
                        && text_delta.contains("直接回答：超时问题")
                    {
                        assert_eq!(response_source.as_deref(), Some("front_2b"));
                        saw_timeout_fallback = true;
                        break;
                    }
                }
                WsMessage::Binary(_) => {}
                _ => {}
            }
        }
        assert!(
            saw_timeout_fallback,
            "first-clause timeout must fail-open to local 2B"
        );
        let _ = ws.recv_raw().await; // audio frame of direct speak

        // Turn 3: upstream HTTP error -> immediate fail-open to local 2B direct speak.
        send_turn_onset_ws(&mut ws, false).await;
        let mut saw_err_fallback = false;
        for _ in 0..10 {
            match ws.recv_raw().await.expect("ws frame") {
                WsMessage::Text(txt) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    if let P1aServerMessage::Telemetry {
                        text_delta,
                        response_source,
                        ..
                    } = msg
                        && text_delta.contains("直接回答：报错问题")
                    {
                        assert_eq!(response_source.as_deref(), Some("front_2b"));
                        saw_err_fallback = true;
                        break;
                    }
                }
                WsMessage::Binary(_) => {}
                _ => {}
            }
        }
        assert!(
            saw_err_fallback,
            "upstream error must fail-open to local 2B"
        );
        let _ = ws.recv_raw().await; // audio frame of direct speak

        // Turn 2's timed-out stream had its cancel_flag immediately set to true.
        let flags = provider.cancel_flags.lock().unwrap().clone();
        assert_eq!(flags.len(), 3);
        assert!(
            flags[1].load(Ordering::Acquire),
            "timed-out escalation stream must set cancel_flag=true"
        );

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[tokio::test]
    async fn model_escalation_barge_in_sets_upstream_cancel_flag_and_commits_only_spoken_clause() {
        use crate::p1a_stepper::ScriptedChunkSignal;
        use crate::tool_router::{ESCALATE_FOREGROUND_CHOICE, StaticToolRouter, ToolRouteDecision};

        struct HangingSecondClauseProvider {
            cfg: ModelEscalationConfig,
            captured_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
        }

        impl EscalationStreamProvider for HangingSecondClauseProvider {
            fn config(&self) -> &ModelEscalationConfig {
                &self.cfg
            }

            fn start_stream(
                &self,
                _request: EscalationRequest,
                cancel_flag: Arc<AtomicBool>,
            ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
                *self.captured_cancel.lock().unwrap() = Some(Arc::clone(&cancel_flag));
                let (tx, rx) = tokio_mpsc::unbounded_channel();
                tokio::spawn(async move {
                    // Clause 1 arrives immediately; clause 2 is queued; then stream stays open
                    // so we can verify YIELD_BARGE_IN sets cancel_flag=true mid-clause-1!
                    let _ = tx.send(EscalationStreamEvent::Clause("第一句先讲核心概念，".into()));
                    tokio::time::sleep(Duration::from_millis(15)).await;
                    let _ = tx.send(EscalationStreamEvent::Clause("第二句不应写入历史。".into()));
                    tokio::time::sleep(Duration::from_secs(5)).await;
                });
                rx
            }
        }

        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 4.0,
            tau_barge: 0.60,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal::default(), // 0: sil
            ScriptedChunkSignal::default(), // 1: sil
            ScriptedChunkSignal::default(), // 2: speech
            ScriptedChunkSignal::default(), // 3: speech
            ScriptedChunkSignal {
                p_bc: 0.05,
                p_spk: 0.93,
                p_barge: 0.0,
            }, // 4: PRE_SPEAK_ROUTE_ONSET
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.96,
            }, // 5: YIELD_BARGE_IN mid-clause-1!
        ];
        let mut front = InMemoryP1aFrontModel::new(signals, []);
        front.set_external_chunks_per_clause(2);
        front.set_asr_transcripts(["讲一下 Rust 异步原理"]);

        let mut live = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .unwrap();
        live.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });
        live.set_pre_speak_intercept(true);

        let port = Arc::new(WorkerSessionPort::spawn(live).expect("spawn real worker"));
        let captured_cancel = Arc::new(Mutex::new(None));
        let provider = Arc::new(HangingSecondClauseProvider {
            cfg: ModelEscalationConfig {
                model: "auto/deepseek-flash".into(),
                filler_enabled: false,
                ..ModelEscalationConfig::default()
            },
            captured_cancel: Arc::clone(&captured_cancel),
        });
        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            |_| ToolRouteDecision {
                selected_tool: None,
                escalate_foreground: true,
                raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                confidence: 0.97,
                probabilities: BTreeMap::new(),
                latency_ms: 8.0,
                fallback_reason: None,
            },
        ));
        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .config(
                    ExecutionRuntimeConfig {
                        escalation: provider.config().clone(),
                        ..ExecutionRuntimeConfig::default()
                    }
                    .with_consistent_tier1_budgets(),
                )
                .tool_router(router)
                .escalation_provider(provider)
                .build()
                .unwrap(),
        );
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            exec_runtime,
            P1aHostServices::default(),
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "BBBBBBBBBBBBBBBBBBBBBB==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let sil = pcm_f32_to_le_i16_bytes(&vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        let voiced_f32: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                0.30 * (2.0 * std::f32::consts::PI * (240.0 + 420.0 * t) * t).sin()
            })
            .collect();
        let voiced = pcm_f32_to_le_i16_bytes(&voiced_f32);

        // Chunks 0..=3: listening speech
        for c in 0..4 {
            ws.send_binary(if c < 2 { &sil } else { &voiced }).await;
            let _ = ws.recv_server_msg().await;
        }

        // Chunk 4: triggers PRE_SPEAK_ROUTE_ONSET -> escalation opens clause 1!
        ws.send_binary(&sil).await;
        let mut saw_ext_onset = false;
        for _ in 0..8 {
            match ws.recv_raw().await.expect("ws frame") {
                WsMessage::Text(txt) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    if let P1aServerMessage::Telemetry {
                        event,
                        text_delta,
                        response_source,
                        ..
                    } = msg
                        && event.as_deref() == Some("EXTERNAL_SPEAK_ONSET")
                    {
                        assert_eq!(text_delta, "第一句先讲核心概念，");
                        assert_eq!(response_source.as_deref(), Some("model_escalation"));
                        saw_ext_onset = true;
                    }
                }
                WsMessage::Binary(_) if saw_ext_onset => break,
                _ => {}
            }
        }
        assert!(saw_ext_onset);

        // Give clause 2 time to be queued in the stepper (not yet spoken!).
        tokio::time::sleep(Duration::from_millis(40)).await;
        let cancel_flag = captured_cancel
            .lock()
            .unwrap()
            .clone()
            .expect("provider cancel_flag captured");
        assert!(
            !cancel_flag.load(Ordering::Acquire),
            "cancel_flag should still be false before barge-in"
        );

        // Chunk 5: user hard barges in mid-clause-1!
        ws.send_binary(&voiced).await;
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                event,
                flush_playback,
                ..
            } => {
                assert_eq!(event.as_deref(), Some("YIELD_BARGE_IN"));
                assert!(flush_playback);
            }
            other => panic!("expected YIELD_BARGE_IN telemetry, got {other:?}"),
        }

        // Upstream SSE cancel_flag MUST immediately flip to true!
        assert!(
            cancel_flag.load(Ordering::Acquire),
            "YIELD_BARGE_IN must immediately set upstream SSE cancel_flag=true"
        );

        // LiveTextHistory MUST contain ONLY the spoken clause 1 prefix — NEVER queued clause 2!
        let ctx = fetch_ctx_test(&port, 8).await;
        let qa_turns: Vec<(String, String)> = ctx
            .recent_entries
            .into_iter()
            .filter_map(|e| match e {
                LiveHistoryEntry::Qa {
                    user_text,
                    assistant_text,
                    ..
                } => Some((user_text, assistant_text)),
                _ => None,
            })
            .collect();
        assert_eq!(
            qa_turns,
            vec![(
                "讲一下 Rust 异步原理".to_string(),
                "第一句先讲核心概念，".to_string()
            )]
        );

        ws.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame");
        server.stop().await;
    }

    #[test]
    fn p1a_ui_html_implements_45ms_half_cosine_barge_fadeout_and_filler_crossfade() {
        let html = include_str!("p1a_ui.html");
        let flush_idx = html
            .find("flushImmediate()")
            .expect("flushImmediate method must exist in p1a_ui.html");
        let flush_block = &html[flush_idx..(flush_idx + 1_600).min(html.len())];

        assert!(
            flush_block.contains("fadeSec = 0.045"),
            "flushImmediate must use 45 ms fadeSec: {flush_block}"
        );
        assert!(
            flush_block.contains("stopDelaySec = 0.052"),
            "flushImmediate must stop sources at +52 ms"
        );
        assert!(
            flush_block.contains("disconnectDelayMs = 75"),
            "flushImmediate must disconnect oldGain at +75 ms"
        );
        assert!(
            flush_block.contains("Math.cos(Math.PI * t)")
                && flush_block.contains("setValueCurveAtTime"),
            "flushImmediate must apply half-cosine setValueCurveAtTime"
        );
        assert!(
            flush_block.contains("linearRampToValueAtTime"),
            "flushImmediate must preserve safe linear ramp fallback"
        );
        assert!(
            flush_block.contains("const freshGain = this.ctx.createGain()")
                && flush_block.contains("this.masterGain = freshGain"),
            "flushImmediate must swap freshGain immediately for zero-latency handover"
        );

        assert!(
            html.contains("prepareFillerToReplyTransition()")
                && html.contains("crossfadeSec = 0.040"),
            "p1a_ui.html must implement 40 ms soft crossfade from filler to first reply clause"
        );
        assert!(
            html.contains("const MAX_IN_FLIGHT_CHUNKS = 12;")
                && html.contains("if (inFlightChunks >= MAX_IN_FLIGHT_CHUNKS)")
                && !html.contains("if (inFlightChunks >= 3)")
                && html.contains("pendingDroppedChunks += 1")
                && html.contains("totalDroppedChunks += 1")
                && html.contains("flushDroppedChunksTelemetry()")
                && html.contains("type: 'client_telemetry'")
                && html.contains("dropped_chunks: delta")
                && html.contains("in_flight_chunks: inFlightChunks")
                && html.contains("id=\"stat-dropped\"")
                && html.contains("id=\"drop-badge\""),
            "p1a_ui.html must use MAX_IN_FLIGHT_CHUNKS = 12 and explicitly count, report, and surface backpressure dropped chunks"
        );
    }

    #[tokio::test]
    async fn ws_client_telemetry_persists_uplink_dropped_chunks_to_events_jsonl() {
        let log_path = std::env::temp_dir().join(format!(
            "lfm3_server_ws_dropped_chunks_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&log_path);

        let port = Arc::new(
            WorkerSessionPort::spawn_in_memory(
                InMemoryP1aFrontModel::new(vec![ScriptedChunkSignal::default(); 4], []),
                P1aGateConfigV2::default(),
                SpeakMode::ClauseAudio,
                ClauseAudioConfig::default(),
                42,
                0.4,
            )
            .unwrap(),
        );
        let server = AsyncLoopbackServer::start_with_meta_and_tools(
            Arc::clone(&port) as Arc<dyn SessionPort>,
            test_metadata(),
            Arc::new(ExecutionRuntime::default()),
            P1aHostServices::default(),
            Some(log_path.clone()),
        )
        .await;
        let mut ws = AsyncTestWsClient::connect(server.addr, "CCCCCCCCCCCCCCCCCCCCCC==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        ws.send_control(&P1aClientControl::ClientTelemetry {
            dropped_chunks: 4,
            in_flight_chunks: Some(3),
            client_ts_ms: Some(1_735_000_001_234),
        })
        .await;
        ws.send_control(&P1aClientControl::Ping {
            ts: Some(json!(99)),
        })
        .await;
        assert_eq!(
            ws.recv_server_msg().await,
            P1aServerMessage::Pong {
                ts: Some(json!(99))
            }
        );

        drop(ws);
        server.stop().await;

        let raw = std::fs::read_to_string(&log_path).expect("read events.jsonl");
        let events: Vec<Value> = raw
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .collect();
        let drop_ev = events
            .iter()
            .find(|e| e["event"] == "uplink_dropped_chunks")
            .expect("uplink_dropped_chunks persisted");
        assert_eq!(drop_ev["data"]["dropped_chunks"], 4);
        assert_eq!(drop_ev["data"]["session_dropped_chunks_total"], 4);
        assert_eq!(drop_ev["data"]["in_flight_chunks"], 3);
        assert_eq!(drop_ev["data"]["client_ts_ms"], 1_735_000_001_234u64);
        assert!(drop_ev["data"]["turn_epoch"].is_u64());
        assert!(drop_ev["ts"].as_str().unwrap().ends_with('Z'));

        let _ = std::fs::remove_file(&log_path);
    }

    async fn http_json_request(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> (u16, Value) {
        let mut stream = TokioTcpStream::connect(addr).await.expect("connect http");
        let payload = body.unwrap_or("");
        let req = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        };
        stream.write_all(req.as_bytes()).await.expect("write http");
        let mut raw = String::new();
        stream.read_to_string(&mut raw).await.expect("read http");
        let (head, body_str) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
        let status: u16 = head
            .lines()
            .next()
            .expect("status line")
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("numeric status");
        let json_val: Value = serde_json::from_str(body_str).expect("JSON response body");
        (status, json_val)
    }

    fn write_temp_harness_file(tag: &str, json_body: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "lfm3_duplex_harness_test_{}_{}_{}",
            std::process::id(),
            tag,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp harness dir");
        let path = dir.join("harness.json");
        std::fs::write(&path, json_body).expect("write harness json");
        path
    }

    #[tokio::test]
    async fn harness_startup_profile_and_idle_reload_refresh_health_caches_routers_and_ws_session()
    {
        let profile_v1 = write_temp_harness_file(
            "v1",
            r#"{
                "name": "profile-alpha-v1",
                "clause_audio": {
                    "first_clause_max_chars": 10,
                    "clause_max_chars": 22
                },
                "backchannel": {
                    "phrases": ["明白啦"]
                },
                "fillers": {
                    "tool_phrases": ["好嘞我马上查。"],
                    "thinking_phrases": ["我想一想。", "稍等一秒。"]
                },
                "pronunciation": {
                    "entries": {
                        "CUDA": "库达"
                    }
                }
            }"#,
        );
        let profile_v2 = write_temp_harness_file(
            "v2",
            r#"{
                "name": "profile-beta-v2",
                "clause_audio": {
                    "first_clause_max_chars": 16,
                    "clause_max_chars": 34
                },
                "backchannel": {
                    "phrases": ["收到咯", "嗯哼"]
                },
                "fillers": {
                    "tool_phrases": ["马上帮你看。", "请稍等哦。"],
                    "thinking_phrases": ["让我理一理。", "嗯我想想。", "稍微梳理下。", "好我看看。"]
                },
                "pronunciation": {
                    "entries": {
                        "Metal": "美特尔"
                    }
                }
            }"#,
        );

        let h1 = Arc::new(ExecutionHarness::load_from_file(&profile_v1).expect("load v1"));
        let h2 = Arc::new(ExecutionHarness::load_from_file(&profile_v2).expect("load v2"));
        assert_ne!(h1.fingerprint(), h2.fingerprint());

        // Scripted signals: 2 voiced chunks + 1 backchannel trigger on chunk 2 (for session 1 & session 2).
        let bc_signals = || {
            vec![
                ScriptedChunkSignal::default(),
                ScriptedChunkSignal::default(),
                ScriptedChunkSignal {
                    p_bc: 0.95,
                    p_spk: 0.02,
                    p_barge: 0.0,
                },
                ScriptedChunkSignal::default(),
                ScriptedChunkSignal::default(),
                ScriptedChunkSignal {
                    p_bc: 0.95,
                    p_spk: 0.02,
                    p_barge: 0.0,
                },
            ]
        };
        let bc_gate_cfg = P1aGateConfigV2 {
            bc_min_turn_chunks: 1,
            bc_min_silence_chunks: 0,
            bc_cooldown_chunks: 0,
            ..test_gate_cfg()
        };
        let front = InMemoryP1aFrontModel::new(bc_signals(), []).with_harness(Arc::clone(&h1));
        let mut live = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(bc_gate_cfg),
            SpeakMode::ClauseAudio,
            h1.clause_audio_config(),
            42,
            0.4,
        )
        .expect("build real LiveP1aSession");
        live.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });
        let port = Arc::new(WorkerSessionPort::spawn(live).expect("spawn real worker"));

        let router = Arc::new(SystemOneToolRouter::with_harness(
            ToolRouterConfig::disabled(),
            Arc::clone(&h1),
        ));
        let escalation = Arc::new(MagpieSseEscalationProvider::with_harness(
            crate::model_escalation::ModelEscalationConfig::disabled(),
            Arc::clone(&h1),
        ));
        let summary_coord = Arc::new(SessionSummaryCoordinator::with_harness(
            None,
            Arc::clone(&h1),
        ));
        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .harness(Arc::clone(&h1))
                .tool_router(Arc::clone(&router) as Arc<dyn ToolRouter>)
                .escalation_provider(Arc::clone(&escalation) as Arc<dyn EscalationStreamProvider>)
                .summary_coordinator(Arc::clone(&summary_coord))
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            harness: Arc::clone(&h1),
            ..P1aHostServices::default()
        };
        let mut meta = test_metadata();
        meta.run_spec.harness_profile = Some(profile_v1.clone());
        let log_path = profile_v1.parent().unwrap().join("events.jsonl");

        let server = AsyncLoopbackServer::start_with_meta_and_tools(
            port,
            meta,
            Arc::clone(&exec_runtime),
            host_services,
            Some(log_path.clone()),
        )
        .await;

        // 1. Startup `/api/health` exposes external profile fingerprint, name, clause caps, and idle status.
        let (st0, health0) = http_json_request(server.addr, "GET", "/api/health", None).await;
        assert_eq!(st0, 200);
        assert_eq!(health0["active_connections"], 0);
        assert_eq!(health0["harness_fingerprint"], h1.fingerprint());
        assert_eq!(health0["harness_name"], "profile-alpha-v1");
        assert_eq!(health0["harness_schema_version"], 1);
        assert_eq!(health0["harness_profile"], profile_v1.display().to_string());
        assert_eq!(health0["harness_reload_count"], 0);
        assert_eq!(health0["harness_last_reload_status"], "initial");
        assert!(health0["harness_last_reload_error"].is_null());
        assert_eq!(health0["first_clause_max_chars"], 10);
        assert_eq!(health0["clause_max_chars"], 22);

        // 2. Idle reload (`active_connections == 0`) switches to profile_v2 cleanly.
        let body_v2 = json!({ "path": profile_v2.display().to_string() }).to_string();
        let (st1, reload1) =
            http_json_request(server.addr, "POST", "/api/harness/reload", Some(&body_v2)).await;
        assert_eq!(st1, 200, "idle reload failed: {reload1}");
        assert_eq!(reload1["ok"], true);
        assert_eq!(reload1["status"], "reloaded");
        assert_eq!(reload1["harness_fingerprint"], h2.fingerprint());
        assert_eq!(reload1["harness_name"], "profile-beta-v2");
        assert_eq!(reload1["harness_reload_count"], 1);
        assert_eq!(reload1["prefix_revision"], 2);
        assert_eq!(reload1["backchannel_clip_count"], 2);
        assert_eq!(reload1["tool_filler_count"], 2);
        assert_eq!(reload1["thinking_filler_count"], 4);

        // Router, escalation provider, ExecutionRuntime, summary coordinator, and /api/health all updated.
        assert_eq!(router.harness().fingerprint(), h2.fingerprint());
        assert_eq!(escalation.harness().fingerprint(), h2.fingerprint());
        assert_eq!(
            exec_runtime.snapshot().harness_fingerprint,
            h2.fingerprint()
        );
        assert_eq!(summary_coord.harness().fingerprint(), h2.fingerprint());
        let (st2, health1) = http_json_request(server.addr, "GET", "/api/health", None).await;
        assert_eq!(st2, 200);
        assert_eq!(health1["harness_fingerprint"], h2.fingerprint());
        assert_eq!(health1["harness_name"], "profile-beta-v2");
        assert_eq!(health1["harness_profile"], profile_v2.display().to_string());
        assert_eq!(health1["harness_reload_count"], 1);
        assert_eq!(health1["harness_last_reload_status"], "reloaded");
        assert!(health1["harness_last_reload_error"].is_null());
        assert_eq!(health1["first_clause_max_chars"], 16);
        assert_eq!(health1["clause_max_chars"], 34);

        // 3. New WS session immediately uses the reloaded backchannel clip ("收到咯")!
        {
            let mut ws = AsyncTestWsClient::connect(server.addr, "RELOADWSKEY00000000001==").await;
            assert!(matches!(
                ws.recv_server_msg().await,
                P1aServerMessage::Ready { .. }
            ));
            let voiced = test_voiced_bytes();
            let mut saw_v2_bc = false;
            for _ in 0..3 {
                ws.send_binary(&voiced).await;
                let msg = ws.recv_server_msg().await;
                if let P1aServerMessage::Telemetry {
                    event, text_delta, ..
                } = msg
                    && event.as_deref() == Some("BACKCHANNEL")
                {
                    assert_eq!(text_delta, "收到咯");
                    saw_v2_bc = true;
                    // Drain the binary backchannel audio frame.
                    assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));
                }
            }
            assert!(
                saw_v2_bc,
                "new WS session must use reloaded backchannel phrase"
            );
            ws.send_close().await;
        }

        // Wait briefly for WS disconnect to drop active_connections back to 0.
        for _ in 0..30 {
            let (_, h) = http_json_request(server.addr, "GET", "/api/health", None).await;
            if h["active_connections"] == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // 4. Modify profile_v2 in place and trigger bodyless `POST /api/harness/reload` (reloads mounted path).
        std::fs::write(
            &profile_v2,
            r#"{
                "name": "profile-beta-v2-inplace",
                "backchannel": { "phrases": ["懂了呀"] }
            }"#,
        )
        .expect("update profile_v2 in place");
        let h3 = Arc::new(ExecutionHarness::load_from_file(&profile_v2).expect("load v2-inplace"));
        let (st3, reload2) =
            http_json_request(server.addr, "POST", "/api/harness/reload", None).await;
        assert_eq!(st3, 200, "in-place reload failed: {reload2}");
        assert_eq!(reload2["harness_fingerprint"], h3.fingerprint());
        assert_eq!(reload2["harness_name"], "profile-beta-v2-inplace");
        assert_eq!(reload2["harness_reload_count"], 2);
        assert_eq!(reload2["prefix_revision"], 3);

        // Verify structured `harness_reloaded` events were recorded.
        let log_contents = std::fs::read_to_string(&log_path).expect("read events log");
        assert!(log_contents.contains("\"event\":\"harness_reloaded\""));
        assert!(log_contents.contains(h3.fingerprint()));

        server.stop().await;
        let _ = std::fs::remove_dir_all(profile_v1.parent().unwrap());
        let _ = std::fs::remove_dir_all(profile_v2.parent().unwrap());
    }

    #[tokio::test]
    async fn harness_reload_deterministically_rejected_while_ws_active_then_succeeds_when_idle() {
        let profile_v1 = write_temp_harness_file(
            "busy_v1",
            r#"{
                "name": "busy-v1",
                "backchannel": { "phrases": ["初版应和"] }
            }"#,
        );
        let profile_v2 = write_temp_harness_file(
            "busy_v2",
            r#"{
                "name": "busy-v2",
                "backchannel": { "phrases": ["新版应和"] }
            }"#,
        );
        let h1 = Arc::new(ExecutionHarness::load_from_file(&profile_v1).expect("load v1"));
        let h2 = Arc::new(ExecutionHarness::load_from_file(&profile_v2).expect("load v2"));

        let signals = vec![
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal {
                p_bc: 0.95,
                p_spk: 0.02,
                p_barge: 0.0,
            },
        ];
        let bc_gate_cfg = P1aGateConfigV2 {
            bc_min_turn_chunks: 1,
            bc_min_silence_chunks: 0,
            bc_cooldown_chunks: 0,
            ..test_gate_cfg()
        };
        let front = InMemoryP1aFrontModel::new(signals, []).with_harness(Arc::clone(&h1));
        let mut live = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(bc_gate_cfg),
            SpeakMode::ClauseAudio,
            h1.clause_audio_config(),
            42,
            0.4,
        )
        .expect("build live");
        live.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });
        let port = Arc::new(WorkerSessionPort::spawn(live).expect("spawn worker"));
        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .harness(Arc::clone(&h1))
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            harness: Arc::clone(&h1),
            ..P1aHostServices::default()
        };
        let mut meta = test_metadata();
        meta.run_spec.harness_profile = Some(profile_v1.clone());

        let server = AsyncLoopbackServer::start_with_meta_and_tools(
            port,
            meta,
            exec_runtime,
            host_services,
            None,
        )
        .await;

        // Open an active WebSocket duplex session.
        let mut ws = AsyncTestWsClient::connect(server.addr, "BUSYWSKEY0000000000001==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let (_, health_active) = http_json_request(server.addr, "GET", "/api/health", None).await;
        assert_eq!(health_active["active_connections"], 1);

        // Attempt reload while active_connections == 1 -> MUST return 409 Conflict immediately.
        let body_v2 = json!({ "path": profile_v2.display().to_string() }).to_string();
        let (st_busy, busy_resp) =
            http_json_request(server.addr, "POST", "/api/harness/reload", Some(&body_v2)).await;
        assert_eq!(st_busy, 409, "expected 409 Conflict, got {busy_resp}");
        assert_eq!(busy_resp["ok"], false);
        assert_eq!(busy_resp["status"], "rejected_busy");
        assert_eq!(busy_resp["active_connections"], 1);
        assert_eq!(busy_resp["harness_fingerprint"], h1.fingerprint());
        assert_eq!(busy_resp["harness_reload_count"], 0);

        // In-flight WS session continues uninterrupted with the original v1 harness!
        let voiced = test_voiced_bytes();
        let mut saw_v1_bc = false;
        for _ in 0..3 {
            ws.send_binary(&voiced).await;
            let msg = ws.recv_server_msg().await;
            if let P1aServerMessage::Telemetry {
                event, text_delta, ..
            } = msg
                && event.as_deref() == Some("BACKCHANNEL")
            {
                assert_eq!(text_delta, "初版应和");
                saw_v1_bc = true;
                assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));
            }
        }
        assert!(saw_v1_bc, "in-flight WS call must stay undisturbed on v1");

        // Close WS session and wait for idle (`active_connections == 0`).
        ws.send_close().await;
        drop(ws);
        for _ in 0..30 {
            let (_, h) = http_json_request(server.addr, "GET", "/api/health", None).await;
            if h["active_connections"] == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // Now idle reload MUST succeed with 200 OK.
        let (st_ok, ok_resp) =
            http_json_request(server.addr, "POST", "/api/harness/reload", Some(&body_v2)).await;
        assert_eq!(st_ok, 200, "idle reload after disconnect failed: {ok_resp}");
        assert_eq!(ok_resp["ok"], true);
        assert_eq!(ok_resp["harness_fingerprint"], h2.fingerprint());
        assert_eq!(ok_resp["harness_reload_count"], 1);

        server.stop().await;
        let _ = std::fs::remove_dir_all(profile_v1.parent().unwrap());
        let _ = std::fs::remove_dir_all(profile_v2.parent().unwrap());
    }

    #[tokio::test]
    async fn harness_reload_invalid_json_bad_params_and_worker_error_roll_back_cleanly() {
        let valid_v1 = write_temp_harness_file(
            "rb_v1",
            r#"{
                "name": "stable-v1",
                "clause_audio": { "first_clause_max_chars": 11, "clause_max_chars": 25 },
                "backchannel": { "phrases": ["稳定版"] }
            }"#,
        );
        let corrupt_json = write_temp_harness_file("rb_corrupt", "{ not valid json !!!");
        let invalid_param = write_temp_harness_file(
            "rb_badparam",
            r#"{
                "name": "bad-param",
                "clause_audio": { "first_clause_max_chars": 2 }
            }"#,
        );
        let valid_v2 = write_temp_harness_file(
            "rb_v2",
            r#"{
                "name": "candidate-v2",
                "clause_audio": { "first_clause_max_chars": 15, "clause_max_chars": 30 },
                "backchannel": { "phrases": ["候选版"] }
            }"#,
        );
        let h1 = Arc::new(ExecutionHarness::load_from_file(&valid_v1).expect("load v1"));

        // Inject a one-shot worker prewarm failure to verify full rollback when GPU prewarm fails.
        let mut front = InMemoryP1aFrontModel::new([], []).with_harness(Arc::clone(&h1));
        front.set_next_reload_error("simulated_prewarm_oom");
        let mut live = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(test_gate_cfg()),
            SpeakMode::ClauseAudio,
            h1.clause_audio_config(),
            42,
            0.4,
        )
        .expect("build live");
        live.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });
        let port = Arc::new(WorkerSessionPort::spawn(live).expect("spawn worker"));
        let router = Arc::new(SystemOneToolRouter::with_harness(
            ToolRouterConfig::disabled(),
            Arc::clone(&h1),
        ));
        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .harness(Arc::clone(&h1))
                .tool_router(Arc::clone(&router) as Arc<dyn ToolRouter>)
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            harness: Arc::clone(&h1),
            ..P1aHostServices::default()
        };
        let mut meta = test_metadata();
        meta.run_spec.harness_profile = Some(valid_v1.clone());

        let server = AsyncLoopbackServer::start_with_meta_and_tools(
            port,
            meta,
            exec_runtime,
            host_services,
            None,
        )
        .await;

        // 1. Corrupted JSON file -> 400 Bad Request, v1 untouched.
        let (st_corrupt, resp_corrupt) = http_json_request(
            server.addr,
            "POST",
            "/api/harness/reload",
            Some(&json!({ "path": corrupt_json.display().to_string() }).to_string()),
        )
        .await;
        assert_eq!(st_corrupt, 400);
        assert_eq!(resp_corrupt["ok"], false);
        assert_eq!(resp_corrupt["status"], "failed");
        assert_eq!(resp_corrupt["harness_fingerprint"], h1.fingerprint());
        assert_eq!(resp_corrupt["harness_reload_count"], 0);

        // 2. Out-of-bounds parameter JSON -> 400 Bad Request, v1 untouched.
        let (st_bad, resp_bad) = http_json_request(
            server.addr,
            "POST",
            "/api/harness/reload",
            Some(&json!({ "path": invalid_param.display().to_string() }).to_string()),
        )
        .await;
        assert_eq!(st_bad, 400);
        assert_eq!(resp_bad["ok"], false);
        assert_eq!(resp_bad["harness_fingerprint"], h1.fingerprint());

        // 3. Malformed HTTP request body -> 400 Bad Request, v1 untouched.
        let (st_req, _) =
            http_json_request(server.addr, "POST", "/api/harness/reload", Some("{broken")).await;
        assert_eq!(st_req, 400);

        // 4. Valid JSON file but worker prewarm fails -> 500 Internal Server Error, full rollback!
        let (st_worker, resp_worker) = http_json_request(
            server.addr,
            "POST",
            "/api/harness/reload",
            Some(&json!({ "path": valid_v2.display().to_string() }).to_string()),
        )
        .await;
        assert_eq!(st_worker, 500);
        assert_eq!(resp_worker["ok"], false);
        assert_eq!(resp_worker["status"], "failed");
        assert!(
            resp_worker["error"]
                .as_str()
                .unwrap_or("")
                .contains("simulated_prewarm_oom")
        );
        assert_eq!(resp_worker["harness_fingerprint"], h1.fingerprint());
        assert_eq!(resp_worker["harness_reload_count"], 0);

        // Verify `/api/health` and router still hold v1 cleanly with zero partial mutation.
        let (_, health) = http_json_request(server.addr, "GET", "/api/health", None).await;
        assert_eq!(health["harness_fingerprint"], h1.fingerprint());
        assert_eq!(health["harness_name"], "stable-v1");
        assert_eq!(health["harness_profile"], valid_v1.display().to_string());
        assert_eq!(health["harness_reload_count"], 0);
        assert_eq!(health["harness_last_reload_status"], "failed");
        assert!(health["harness_last_reload_error"].is_string());
        assert_eq!(health["first_clause_max_chars"], 11);
        assert_eq!(health["clause_max_chars"], 25);
        assert_eq!(router.harness().fingerprint(), h1.fingerprint());

        // 5. Subsequent retry of valid_v2 succeeds cleanly once the transient prewarm fault clears!
        let h2 = Arc::new(ExecutionHarness::load_from_file(&valid_v2).expect("load v2"));
        let (st_retry, resp_retry) = http_json_request(
            server.addr,
            "POST",
            "/api/harness/reload",
            Some(&json!({ "path": valid_v2.display().to_string() }).to_string()),
        )
        .await;
        assert_eq!(st_retry, 200);
        assert_eq!(resp_retry["harness_fingerprint"], h2.fingerprint());
        assert_eq!(resp_retry["harness_reload_count"], 1);

        server.stop().await;
        for p in [valid_v1, corrupt_json, invalid_param, valid_v2] {
            let _ = std::fs::remove_dir_all(p.parent().unwrap());
        }
    }

    #[tokio::test]
    async fn m4_ws_parallel_sidecar_transcriber_streams_listening_pcm_and_short_circuits_gpu_asr() {
        use crate::tool_router::{StaticToolRouter, ToolRouteDecision};
        use crate::transcriber::{ScriptedTestTranscriberAdapter, ScriptedTurnBehavior};

        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true); // Turn 1 PRE_SPEAK_ROUTE_ONSET
        signals.push(ScriptedChunkSignal::default());

        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                "旁路转写直答回复。",
                2,
                true,
            )])],
        );
        // Distinct sentinel GPU ASR text: if GPU RunPostTurnAsr were ever called, it would emit this!
        front.set_asr_transcripts(["SHOULD_NEVER_RUN_GPU_ASR"]);

        let port = spawn_real_test_port(front, true, 0.4);
        let transcriber = Arc::new(ScriptedTestTranscriberAdapter::new());
        transcriber.script_turn(
            1,
            ScriptedTurnBehavior::streaming(["你好", "你好听得到"], "你好听得到吗"),
        );

        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            |_| ToolRouteDecision {
                selected_tool: None,
                escalate_foreground: false,
                raw_choice: "front_direct".into(),
                confidence: 0.99,
                probabilities: BTreeMap::from([("front_direct".into(), 0.99)]),
                latency_ms: 2.0,
                fallback_reason: None,
            },
        ));
        let exec_runtime = Arc::new(
            ExecutionRuntime::builder()
                .tool_router(router)
                .build()
                .unwrap(),
        );
        let host_services = P1aHostServices {
            transcriber: Arc::clone(&transcriber) as Arc<dyn TurnTranscriberPort>,
            sidecar_asr_enabled: true,
            sidecar_asr_timeout_ms: 250,
            ..P1aHostServices::default()
        };

        let server = AsyncLoopbackServer::start_with_meta_and_tools(
            port,
            test_metadata(),
            exec_runtime,
            host_services,
            None,
        )
        .await;
        let mut ws = AsyncTestWsClient::connect(server.addr, "MMMMMMMMMMMMMMMMMMMMMM==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        send_turn_onset_ws(&mut ws, true).await;

        let mut saw_user_transcript = None;
        let mut saw_direct_reply = None;
        for _ in 0..8 {
            match ws.recv_raw().await {
                Some(WsMessage::Text(txt)) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    match msg {
                        P1aServerMessage::UserTranscript { turn_id, text, .. } => {
                            saw_user_transcript = Some((turn_id, text));
                        }
                        P1aServerMessage::Telemetry {
                            text_delta,
                            event: Some(ev),
                            ..
                        } if ev == "UTTERANCE_EOS" && !text_delta.is_empty() => {
                            saw_direct_reply = Some(text_delta);
                        }
                        _ => {}
                    }
                    if saw_user_transcript.is_some() && saw_direct_reply.is_some() {
                        break;
                    }
                }
                Some(WsMessage::Binary(_)) => {}
                other => panic!("unexpected WS message: {other:?}"),
            }
        }

        assert_eq!(
            saw_user_transcript,
            Some((1, "你好听得到吗".to_string())),
            "WebSocket must emit M4 parallel sidecar transcript and never fall back to GPU sentinel"
        );
        assert_eq!(saw_direct_reply.as_deref(), Some("旁路转写直答回复。"));
        assert!(
            transcriber.pushed_samples_for_turn(1) >= AUDIO_IN_SAMPLES_PER_CHUNK * 4,
            "LISTENING PCM chunks must be streamed to TurnTranscriberPort before onset"
        );
        assert!(
            transcriber
                .recorded_pushes()
                .iter()
                .any(|p| p.turn_id == 1 && p.is_utterance_end),
            "PRE_SPEAK_ROUTE_ONSET must finalize the utterance on TurnTranscriberPort"
        );

        ws.send_close().await;
        server.stop().await;
    }
}
