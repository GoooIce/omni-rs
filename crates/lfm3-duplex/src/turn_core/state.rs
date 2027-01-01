//! Pure Sans-I/O vHarness turn state kernel (`TurnStateCore`: `new` / `reduce` / `snapshot`).
//!
//! Iron Law: zero `tokio`, zero `Instant::now()`, zero `Mutex`, and zero network/file I/O.
//! Every timestamped event carries explicit logical time `now_ms: u64`, every timer is folded into
//! [`TurnEvent::Tick`], every privileged side effect is guarded by a crate-sealed linear
//! [`ActionCap<K>`], and all cross-tier execution state (Tier 0 / Tier 1 / Tier 2A / Tier 2B),
//! unified `Side-effect gate`, and sole `Pending announcement` FIFO live inside [`JobLedger`]
//! (`ADR-0025`).

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::Arc,
};

use crate::{
    acoustic_frontend::PlaybackGainDirective,
    background_tasks::{
        CANCEL_BACKGROUND_TASK_TOOL_NAME, DELEGATE_ACP_TOOL_NAME, DELEGATE_BACKGROUND_TOOL_NAME,
        MAX_BACKEND_HISTORY_TURNS, MAX_CONCURRENT_BACKGROUND_TASKS, PROACTIVE_ANNOUNCEMENT_IDLE_MS,
        PendingAnnouncement, extract_delegation_goal,
    },
    error::{DuplexError, Result},
    execution_harness::ExecutionHarness,
    live_session::{
        ConversationContextSnapshot, IDLE_ASR_MIN_SILENT_CHUNKS, LiveP1aChunkOutput,
        LiveUserTranscript, P1aLiveState,
    },
    model_escalation::{
        ConversationContext, MAX_ESCALATION_HISTORY_TURNS, UserUtteranceSignals,
        classify_conversation_context_with_harness,
    },
    p1a_event_log::InterfaceMismatchKind,
    p1a_protocol::{
        AsyncTaskStatus, P1aClientControl, P1aServerMessage, ToolExecMode, ToolSideEffect,
    },
    protocol::{AUDIO_IN_SAMPLES_PER_CHUNK, CHUNK_MS},
    spoken_surface::{FillerAudioCache, FillerKind},
    tool_router::{
        REQUEST_TOOL_TRIGGER_NAME, ToolCatalogEntry, ToolRouteDecision, ToolRouteRequest,
        ToolRoutingMode, UnifiedRouteTarget, classify_tool_router_interface_mismatch,
        format_lfm3_tool_call_xml, format_recent_history_snippets_with_harness,
        is_empty_or_punctuation_only, l2_norm_f32, tool_spec_requires_arguments,
    },
    tool_runtime::{
        CANCELLED_BARGE_IN_TOOL_RESPONSE, CANCELLED_TIMEOUT_TOOL_RESPONSE,
        DEFAULT_CONFIRMATION_TIMEOUT_SECS, FOREGROUND_TOOL_FILLER_GRACE_MS, ForegroundToolTrigger,
        ParsedToolCall, ToolSpec, builtin_tool_matches_user_intent, trim_tool_response,
        validate_tool_call_arguments,
    },
    transcriber::DEFAULT_SIDECAR_ASR_TIMEOUT_MS,
};

use super::{
    cap::{
        ActionCap, AnnouncementSpeak, CapKind, CapStamp, ExecStart, FillerPlay, PermissionCommit,
        RunAsr, SpeakCommit, StepAudio, TurnEpoch,
    },
    job_ledger::{
        ArtifactRef, BackgroundJob, ExecCommand, ExecEvent, ExecutionTier, ForegroundLoopJob,
        ForegroundToolJob, JobContextWait, JobEntry, JobId, JobLedger, JobPhase, JobStartSpec,
        JobTerminalState, MAX_TIER1_SINGLE_TOOL_BUDGET_MS, MAX_TIER1_TOOL_ROUNDS,
        MAX_TIER1_TOTAL_TOOL_BUDGET_MS, PendingPermission, PendingPermissionPayload,
        PendingRouteJob, PermissionOrigin, PermissionResolution, PermissionScope, PreSpeakStage,
        PromotionOutcome, PromotionReason, SettleOutcome, ToolObservation,
    },
    ledger::{
        ConfirmationOutcome, DuplexEvent, LedgerRecord, LedgerSeq, MediaKind, MediaSlab,
        chunk_output_to_duplex_events, routing_mode_str, user_transcript_to_duplex_events,
    },
    policy::{
        ChunkObservation, NoopPolicy, RouteContextAugment, RouteObservation, TurnPolicyHook,
        TurnTransitionEvent,
    },
    session_port::{ContextPurpose, SessionAction, SessionOutcome},
};

const IDLE_ASR_DELAY_MS: u64 = 320;
const MAX_M4_TRANSCRIPT_CACHE: usize = 32;
const MAX_FLYWHEEL_ASST_TURN_SAMPLES: usize = 24_000 * 60;

/// Static & hot-reloaded configuration passed to [`TurnStateCore::new`] / [`TurnStateCore::try_new`].
#[derive(Clone)]
pub struct TurnCoreConfig {
    pub ws_epoch: u64,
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
    /// Tier 1 single read-only tool budget (`<= 2_500 ms`).
    pub tier1_single_tool_budget_ms: u64,
    /// Tier 1 cumulative foreground tool budget (`<= 4_500 ms`, strictly `< escalation_first_clause_ms`).
    pub tier1_total_tool_budget_ms: u64,
    /// Tier 1 maximum foreground tool rounds (`<= 2`).
    pub tier1_max_tool_rounds: usize,
    pub background_delegation_enabled: bool,
    pub acp_enabled: bool,
    pub summary_enabled: bool,
    pub filler_grace_ms: u64,
    pub idle_asr_delay_ms: u64,
    pub sidecar_asr_enabled: bool,
    pub sidecar_asr_timeout_ms: u64,
    pub announcement_idle_ms: u64,
    pub confirmation_timeout_ms: u64,
    pub max_concurrent_background: usize,
    pub initial_harness: Arc<ExecutionHarness>,
    pub filler_cache: Arc<FillerAudioCache>,
    pub tool_specs: Vec<ToolSpec>,
    pub speak_mode: String,
    pub live_mic_conditioner: bool,
    pub audio_temperature: f32,
    pub tau_speak: f32,
    pub tau_bc: f32,
    pub tau_barge: f32,
}

impl Default for TurnCoreConfig {
    fn default() -> Self {
        Self {
            ws_epoch: 1,
            tools_enabled: true,
            tool_routing_mode: ToolRoutingMode::UnifiedPreSpeak,
            tool_router_enabled: false,
            escalation_enabled: false,
            escalation_model: "default".to_string(),
            escalation_max_chars: 320,
            escalation_filler_enabled: true,
            escalation_filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            escalation_first_clause_ms: 6_000,
            escalation_total_ms: 30_000,
            tier1_single_tool_budget_ms: MAX_TIER1_SINGLE_TOOL_BUDGET_MS,
            tier1_total_tool_budget_ms: MAX_TIER1_TOTAL_TOOL_BUDGET_MS,
            tier1_max_tool_rounds: MAX_TIER1_TOOL_ROUNDS,
            background_delegation_enabled: true,
            acp_enabled: false,
            summary_enabled: false,
            filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            idle_asr_delay_ms: IDLE_ASR_DELAY_MS,
            sidecar_asr_enabled: false,
            sidecar_asr_timeout_ms: DEFAULT_SIDECAR_ASR_TIMEOUT_MS,
            announcement_idle_ms: PROACTIVE_ANNOUNCEMENT_IDLE_MS,
            confirmation_timeout_ms: DEFAULT_CONFIRMATION_TIMEOUT_SECS * 1_000,
            max_concurrent_background: MAX_CONCURRENT_BACKGROUND_TASKS,
            initial_harness: ExecutionHarness::shared_default(),
            filler_cache: Arc::new(FillerAudioCache::default()),
            tool_specs: Vec::new(),
            speak_mode: "clause-audio".to_string(),
            live_mic_conditioner: true,
            audio_temperature: 0.4,
            tau_speak: 0.5,
            tau_bc: 0.5,
            tau_barge: 0.6,
        }
    }
}

impl TurnCoreConfig {
    /// Explicitly validates `ADR-0025` Tier 1 latency budget & escalation timeout invariants:
    /// - `1 <= tier1_single_tool_budget_ms <= 2_500`
    /// - `1 <= tier1_total_tool_budget_ms <= 4_500`
    /// - `tier1_single_tool_budget_ms <= tier1_total_tool_budget_ms`
    /// - `1 <= tier1_max_tool_rounds <= 2`
    /// - `tier1_total_tool_budget_ms < escalation_first_clause_ms` (so Tier 1 promotion or first
    ///   clause strictly precedes the 6 s local fallback timeout).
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
        if self.tier1_total_tool_budget_ms >= self.escalation_first_clause_ms {
            return Err(DuplexError::Protocol(format!(
                "invariant violation: tier1_total_tool_budget_ms ({}) must be strictly < escalation_first_clause_ms ({})",
                self.tier1_total_tool_budget_ms, self.escalation_first_clause_ms
            )));
        }
        Ok(())
    }
}

/// Provenance tag distinguishing current GPU post-turn ASR from M4 parallel streaming ASR sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranscriptSource {
    /// Current path: isolated GPU `run_post_turn_asr` on the front model worker.
    PostTurnGpuAsr,
    /// M4 native seam: parallel streaming ASR sidecar feeding partial/final transcripts.
    ParallelSidecarAsr { is_final: bool },
}

/// Transport-neutral uplink event into [`TurnStateCore::reduce`].
#[derive(Clone, Debug)]
pub enum TransportIngress {
    Connected {
        ws_epoch: u64,
    },
    Disconnected {
        ws_epoch: u64,
        reason: String,
        is_active_owner: bool,
    },
    AudioChunk16k {
        pcm_16k: Vec<f32>,
        inbound_queue_empty: bool,
    },
    /// Sequenced uplink audio chunk from [`crate::audio_transport::DuplexAudioTransport`]
    /// carrying explicit backpressure drop accounting (`dropped_before`) and capture timestamp.
    UplinkAudioChunk {
        seq: u64,
        dropped_before: u64,
        pcm_16k: Vec<f32>,
        media_ref_16k: Option<Vec<f32>>,
        capture_ts_ms: u64,
        inbound_queue_empty: bool,
    },
    Control(P1aClientControl),
}

/// Transport-neutral downlink frame emitted in [`TurnDelta::egress`].
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum TransportEgress {
    Control(P1aServerMessage),
    AudioPcm24k(Vec<f32>),
    AudioPcm24kI16(Vec<i16>),
    FlushPlayback,
    /// Smooth playback gain ramp directive (`SoftDuck` / `Resume` / `RestoreUnity`).
    PlaybackGain(PlaybackGainDirective),
    CloseSuperseded,
}

/// Unified timestamped input sum type for [`TurnStateCore::reduce`].
/// Every variant carries explicit monotonic logical time `now_ms: u64` (never `Instant::now()`).
#[allow(clippy::large_enum_variant)]
pub enum TurnEvent {
    Transport {
        now_ms: u64,
        ingress: TransportIngress,
    },
    Tick {
        now_ms: u64,
        inbound_queue_empty: bool,
    },
    SessionDone {
        now_ms: u64,
        outcome: SessionOutcome,
    },
    /// Native M4 seam for both GPU post-turn ASR and parallel streaming ASR sidecar.
    TranscriptReady {
        now_ms: u64,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        source: TranscriptSource,
        transcript: LiveUserTranscript,
    },
    /// Unified symmetric inbound event from `ExecutionRuntime::bind_session`.
    Exec { now_ms: u64, event: ExecEvent },
    /// Crate-internal signal that the parallel ASR sidecar degraded/crashed mid-session so
    /// `TurnStateCore` fails open immediately (0 ms) to front-model 2B post-turn ASR on the
    /// active turn and all subsequent turns without waiting for `sidecar_asr_timeout_ms`.
    #[doc(hidden)]
    SidecarAsrDegraded { now_ms: u64 },
}

/// Capability-authorized side effects emitted by [`TurnStateCore::reduce`].
#[allow(clippy::large_enum_variant)]
pub enum TurnEffect {
    Session(SessionAction),
    /// M4 parallel ASR sidecar: feed 16 kHz user PCM during `LISTENING` or finalize at turn onset.
    PushTranscriberPcm {
        turn_id: u64,
        turn_epoch: TurnEpoch,
        pcm_16k: Vec<f32>,
        is_utterance_end: bool,
    },
    /// M4 parallel ASR sidecar: cancel queued/in-flight transcription work at or before `turn_epoch`.
    CancelTranscriberEpoch {
        turn_epoch: TurnEpoch,
    },
    /// Push a subsequent external TTS clause through the host's linear `ExternalStreamTicket`.
    PushExternalClause {
        turn_epoch: TurnEpoch,
        clause_text: String,
    },
    /// Consume the host's linear `ExternalStreamTicket::finish(self)` on EOF/timeout/error.
    FinishExternalStream {
        turn_epoch: TurnEpoch,
    },
    /// Unified symmetric outbound command dispatched into `ExecutionRuntime::dispatch`.
    Exec(ExecCommand),
}

impl TurnEffect {
    /// Explicitly surrenders any linear capability token carried by this effect (for teardown or
    /// pure unit tests that do not forward effects into adapters).
    pub fn surrender_caps(self) {
        match self {
            Self::Exec(cmd) => cmd.surrender_caps(),
            Self::Session(action) => match action {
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
            },
            Self::PushTranscriberPcm { .. }
            | Self::CancelTranscriberEpoch { .. }
            | Self::PushExternalClause { .. }
            | Self::FinishExternalStream { .. } => {}
        }
    }
}

/// Complete, atomic output of one [`TurnStateCore::reduce`] step.
#[derive(Default)]
pub struct TurnDelta {
    pub egress: Vec<TransportEgress>,
    pub effects: Vec<TurnEffect>,
    pub audit_records: Vec<LedgerRecord<DuplexEvent>>,
    /// Earliest logical timestamp (ms) at which the host must invoke `TurnEvent::Tick`.
    pub next_deadline_ms: Option<u64>,
}

/// Read-only observability & GUARD snapshot returned by [`TurnStateCore::snapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnSnapshot {
    pub ws_epoch: u64,
    pub connected: bool,
    pub turn_epoch: TurnEpoch,
    pub summary_epoch: u64,
    pub last_turn_id: u64,
    pub live_state: P1aLiveState,
    pub pending_confirmations: usize,
    pub pending_announcements: usize,
    pub active_foreground_job: Option<JobId>,
    pub active_foreground_tool: Option<String>,
    pub active_escalation_cap: Option<u64>,
    pub active_background_tasks: usize,
    pub proactive_speaking_active: bool,
    pub uplink_dropped_chunks_total: u64,
    pub cached_m4_transcripts: usize,
    pub awaiting_turn_resolution: bool,
    pub next_deadline_ms: Option<u64>,
    pub ledger_seq: LedgerSeq,
}

/// Pure single-owner idle post-turn ASR schedule absorbed inside [`TurnStateCore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum IdleAsrSchedule {
    #[default]
    None,
    Armed {
        turn_id: u64,
        silent_chunks: usize,
        quiet_since_ms: Option<u64>,
    },
}

/// Pure Sans-I/O vHarness turn state kernel.
///
/// All 10 legacy dangling `Option<Pending* / Active*>` fields have been converged into:
/// - `pre_speak: Option<PreSpeakStage>` (initial ASR + Context fetch only);
/// - `jobs: JobLedger` (cross-tier job lifecycle, in-place promotion, unified `Side-effect gate`,
///   and sole single-writer `Pending announcement` FIFO).
pub struct TurnStateCore<P: TurnPolicyHook = NoopPolicy> {
    config: TurnCoreConfig,
    policy: P,
    harness: Arc<ExecutionHarness>,
    tool_specs: BTreeMap<String, ToolSpec>,

    // Sole authority over epochs & sequence counters.
    ws_epoch: u64,
    connected: bool,
    turn_epoch: TurnEpoch,
    summary_epoch: u64,
    next_cap_id: u64,
    next_route_id: u64,
    next_ledger_seq: LedgerSeq,

    // Logical clocks & acoustic observation.
    live_state: P1aLiveState,
    last_is_speech: bool,
    bc_pending_chunks: usize,
    idle_since_ms: Option<u64>,
    idle_asr_schedule: IdleAsrSchedule,
    active_speak_origin_has_user_text: bool,
    proactive_speaking_active: bool,
    proactive_next_tick_ms: Option<u64>,
    user_speech_chunks: u64,
    user_speech_rms_db_sum: f64,
    last_turn_barged_in: bool,
    last_turn_id: u64,
    last_inbound_queue_empty: bool,
    asst_turn_pcm_24k: Vec<f32>,

    // PR #154 & M5 uplink backpressure / sequence telemetry.
    uplink_dropped_chunks_total: u64,
    last_uplink_seq: u64,

    // Minimal worker-flight guards + PreSpeakStage + single authoritative JobLedger.
    step_chunk_in_flight: bool,
    direct_speak_in_flight: bool,
    control_action_in_flight: bool,
    pre_speak: Option<PreSpeakStage>,
    jobs: JobLedger,

    // Native M4 parallel ASR transcript cache, epoch cancellation fence & deduplication.
    m4_final_transcripts: BTreeMap<u64, (TurnEpoch, LiveUserTranscript)>,
    m4_turn_order: VecDeque<u64>,
    cancelled_transcriber_through_epoch: Option<TurnEpoch>,
    emitted_asr_turns: BTreeSet<u64>,

    // Summary in-flight guard.
    summary_in_flight: bool,

    // Out-of-band media slab for zero-copy audit projections.
    media_slab: MediaSlab,
}

impl TurnStateCore<NoopPolicy> {
    /// Entry point 1: Constructs a deterministic core at `now_ms = 0` with [`NoopPolicy`],
    /// validating [`TurnCoreConfig`] invariants.
    pub fn new(config: TurnCoreConfig) -> Self {
        Self::with_policy(config, NoopPolicy)
    }

    /// Fallible constructor enforcing [`TurnCoreConfig::validate`] invariants.
    pub fn try_new(config: TurnCoreConfig) -> Result<Self> {
        Self::try_with_policy(config, NoopPolicy)
    }
}

impl<P: TurnPolicyHook> TurnStateCore<P> {
    /// Fallible constructor with a custom read-only [`TurnPolicyHook`], enforcing
    /// [`TurnCoreConfig::validate`] (`tier1_total_tool_budget_ms < escalation_first_clause_ms`).
    pub fn try_with_policy(config: TurnCoreConfig, policy: P) -> Result<Self> {
        config.validate()?;
        let harness = Arc::clone(&config.initial_harness);
        let ws_epoch = config.ws_epoch;
        let tool_specs = config
            .tool_specs
            .iter()
            .cloned()
            .map(|s| (s.name.clone(), s))
            .collect();
        Ok(Self {
            config,
            policy,
            harness,
            tool_specs,
            ws_epoch,
            connected: false,
            turn_epoch: TurnEpoch(0),
            summary_epoch: 0,
            next_cap_id: 1,
            next_route_id: 1,
            next_ledger_seq: 0,
            live_state: P1aLiveState::Listening,
            last_is_speech: false,
            bc_pending_chunks: 0,
            idle_since_ms: Some(0),
            idle_asr_schedule: IdleAsrSchedule::None,
            active_speak_origin_has_user_text: false,
            proactive_speaking_active: false,
            proactive_next_tick_ms: None,
            user_speech_chunks: 0,
            user_speech_rms_db_sum: 0.0,
            last_turn_barged_in: false,
            last_turn_id: 0,
            last_inbound_queue_empty: true,
            asst_turn_pcm_24k: Vec::new(),
            uplink_dropped_chunks_total: 0,
            last_uplink_seq: 0,
            step_chunk_in_flight: false,
            direct_speak_in_flight: false,
            control_action_in_flight: false,
            pre_speak: None,
            jobs: JobLedger::default(),
            m4_final_transcripts: BTreeMap::new(),
            m4_turn_order: VecDeque::new(),
            cancelled_transcriber_through_epoch: None,
            emitted_asr_turns: BTreeSet::new(),
            summary_in_flight: false,
            media_slab: MediaSlab::default(),
        })
    }

    /// Constructs a deterministic core with a custom read-only [`TurnPolicyHook`].
    pub fn with_policy(config: TurnCoreConfig, policy: P) -> Self {
        Self::try_with_policy(config, policy).expect("invalid TurnCoreConfig invariants")
    }

    /// Read-only access to the out-of-band [`MediaSlab`] for [`super::ledger::LedgerProjection`]s.
    pub fn media_slab(&self) -> &MediaSlab {
        &self.media_slab
    }

    /// Read-only inspection of preserved observations & artifacts for a [`JobId`] (used by tests
    /// and observability).
    #[allow(clippy::type_complexity)]
    pub fn job_continuity(
        &self,
        job_id: &JobId,
    ) -> Option<(
        ExecutionTier,
        Option<TurnEpoch>,
        &[ToolObservation],
        &[ArtifactRef],
    )> {
        let entry = self.jobs.get(job_id)?;
        Some((
            entry.tier,
            entry.turn_epoch,
            entry.observations.as_slice(),
            entry.artifacts.as_slice(),
        ))
    }

    /// Entry point 3: Read-only observability & GUARD invariant snapshot.
    pub fn snapshot(&self) -> TurnSnapshot {
        TurnSnapshot {
            ws_epoch: self.ws_epoch,
            connected: self.connected,
            turn_epoch: self.turn_epoch,
            summary_epoch: self.summary_epoch,
            last_turn_id: self.last_turn_id,
            live_state: self.live_state,
            pending_confirmations: self.jobs.side_effect_gate.pending_len(),
            pending_announcements: self.jobs.pending_announcements.len(),
            active_foreground_job: self.jobs.active_foreground_job_id(),
            active_foreground_tool: self
                .jobs
                .active_foreground_tool()
                .map(|(_, t)| t.call_id.clone()),
            active_escalation_cap: self.jobs.active_foreground_loop().map(|(_, l)| l.cap_id),
            active_background_tasks: self.jobs.active_background_count(),
            proactive_speaking_active: self.proactive_speaking_active,
            uplink_dropped_chunks_total: self.uplink_dropped_chunks_total,
            cached_m4_transcripts: self.m4_final_transcripts.len(),
            awaiting_turn_resolution: self.step_chunk_in_flight
                || self.direct_speak_in_flight
                || self.control_action_in_flight
                || self.pre_speak.is_some()
                || self.jobs.has_pending_context_or_route(),
            next_deadline_ms: self.compute_next_deadline_ms(),
            ledger_seq: self.next_ledger_seq,
        }
    }

    /// Entry point 2: Pure, synchronous, deterministic state transition.
    pub fn reduce(&mut self, event: TurnEvent) -> TurnDelta {
        let mut delta = TurnDelta::default();
        match event {
            TurnEvent::Transport { now_ms, ingress } => {
                self.handle_transport(now_ms, ingress, &mut delta);
            }
            TurnEvent::Tick {
                now_ms,
                inbound_queue_empty,
            } => {
                self.last_inbound_queue_empty = inbound_queue_empty;
                self.handle_tick(now_ms, inbound_queue_empty, &mut delta);
            }
            TurnEvent::SessionDone { now_ms, outcome } => {
                self.handle_session_done(now_ms, outcome, &mut delta);
            }
            TurnEvent::TranscriptReady {
                now_ms,
                turn_id,
                turn_epoch,
                source,
                transcript,
            } => {
                self.handle_transcript_ready(
                    now_ms, turn_id, turn_epoch, source, transcript, &mut delta,
                );
            }
            TurnEvent::Exec { now_ms, event } => {
                self.handle_exec_event(now_ms, event, &mut delta);
            }
            TurnEvent::SidecarAsrDegraded { now_ms } => {
                self.handle_sidecar_asr_degraded(now_ms, &mut delta);
            }
        }
        delta.next_deadline_ms = self.compute_next_deadline_ms();
        delta
    }

    fn handle_sidecar_asr_degraded(&mut self, now_ms: u64, delta: &mut TurnDelta) {
        self.config.sidecar_asr_enabled = false;
        match self.pre_speak.as_mut() {
            Some(PreSpeakStage::UnifiedAsr {
                sidecar_deadline_ms,
                ..
            }) if sidecar_deadline_ms.is_some() => {
                *sidecar_deadline_ms = None;
                let cap = self.mint_cap::<RunAsr>(now_ms);
                delta
                    .effects
                    .push(TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }));
            }
            Some(PreSpeakStage::PostToolAsr {
                sidecar_deadline_ms,
                ..
            }) if sidecar_deadline_ms.is_some() => {
                *sidecar_deadline_ms = None;
                let cap = self.mint_cap::<RunAsr>(now_ms);
                delta
                    .effects
                    .push(TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }));
            }
            _ => {}
        }
    }

    // ========================================================================
    // Internal Capability Minting & Audit Helpers
    // ========================================================================

    #[cfg(test)]
    pub(crate) fn mint_speak_cap_at_current_epoch_for_test(
        &mut self,
        now_ms: u64,
    ) -> ActionCap<SpeakCommit> {
        self.mint_cap::<SpeakCommit>(now_ms)
    }

    fn mint_cap<K: CapKind>(&mut self, now_ms: u64) -> ActionCap<K> {
        let cap_id = self.next_cap_id;
        self.next_cap_id = self.next_cap_id.saturating_add(1);
        ActionCap::mint(CapStamp {
            cap_id,
            ws_epoch: self.ws_epoch,
            turn_epoch: self.turn_epoch,
            summary_epoch: self.summary_epoch,
            issued_at_ms: now_ms,
        })
    }

    fn emit_audit(
        &mut self,
        delta: &mut TurnDelta,
        now_ms: u64,
        turn_id: u64,
        turn_epoch: u64,
        event: DuplexEvent,
    ) {
        self.next_ledger_seq = self.next_ledger_seq.saturating_add(1);
        delta.audit_records.push(LedgerRecord::new(
            self.next_ledger_seq,
            self.ws_epoch,
            now_ms,
            turn_id,
            turn_epoch,
            event,
        ));
    }

    fn emit_audit_with_media(
        &mut self,
        delta: &mut TurnDelta,
        now_ms: u64,
        turn_id: u64,
        turn_epoch: u64,
        event: DuplexEvent,
        media: Option<super::ledger::MediaRef>,
    ) {
        self.next_ledger_seq = self.next_ledger_seq.saturating_add(1);
        delta.audit_records.push(
            LedgerRecord::new(
                self.next_ledger_seq,
                self.ws_epoch,
                now_ms,
                turn_id,
                turn_epoch,
                event,
            )
            .with_media(media),
        );
    }

    fn next_route_id(&mut self) -> u64 {
        let id = self.next_route_id;
        self.next_route_id = self.next_route_id.saturating_add(1);
        id
    }

    fn compute_next_deadline_ms(&self) -> Option<u64> {
        let mut earliest: Option<u64> = None;
        let mut consider = |ts: Option<u64>| {
            if let Some(t) = ts {
                earliest = Some(earliest.map_or(t, |cur| cur.min(t)));
            }
        };

        consider(
            self.jobs
                .earliest_job_deadline_ms(self.config.filler_grace_ms),
        );

        match self.pre_speak.as_ref() {
            Some(PreSpeakStage::UnifiedAsr {
                sidecar_deadline_ms,
                ..
            }) => {
                consider(*sidecar_deadline_ms);
            }
            Some(PreSpeakStage::PostToolAsr {
                grace_started_at_ms,
                filler_sent,
                sidecar_deadline_ms,
                ..
            }) => {
                consider(*sidecar_deadline_ms);
                if !filler_sent {
                    consider(Some(
                        grace_started_at_ms.saturating_add(self.config.filler_grace_ms),
                    ));
                }
            }
            Some(PreSpeakStage::UnifiedContext { .. } | PreSpeakStage::PostToolContext { .. })
            | None => {}
        }

        if !self.proactive_speaking_active
            && let IdleAsrSchedule::Armed {
                quiet_since_ms: Some(since),
                ..
            } = self.idle_asr_schedule
        {
            consider(Some(since.saturating_add(self.config.idle_asr_delay_ms)));
        }

        if self.config.tools_enabled
            && !self.proactive_speaking_active
            && self.jobs.announcement_in_flight.is_none()
            && !self.jobs.pending_announcements.is_empty()
            && self.live_state == P1aLiveState::Listening
            && !self.last_is_speech
            && self.bc_pending_chunks == 0
            && let Some(idle_since) = self.idle_since_ms
        {
            consider(Some(
                idle_since.saturating_add(self.config.announcement_idle_ms),
            ));
        }

        if self.proactive_speaking_active {
            consider(self.proactive_next_tick_ms);
        }

        earliest
    }

    // ========================================================================
    // Transport & Control Handling
    // ========================================================================

    fn handle_transport(&mut self, now_ms: u64, ingress: TransportIngress, delta: &mut TurnDelta) {
        match ingress {
            TransportIngress::Connected { ws_epoch } => {
                self.ws_epoch = ws_epoch;
                self.connected = true;
                self.idle_since_ms = Some(now_ms);
                self.policy
                    .on_transition(&TurnTransitionEvent::Connected { ws_epoch });
                self.emit_audit(
                    delta,
                    now_ms,
                    0,
                    self.turn_epoch.0,
                    DuplexEvent::SessionConnected {
                        speak_mode: self.config.speak_mode.clone(),
                        live_mic_conditioner: self.config.live_mic_conditioner,
                        audio_temperature: self.config.audio_temperature,
                        tau_speak: self.config.tau_speak,
                        tau_bc: self.config.tau_bc,
                        tau_barge: self.config.tau_barge,
                    },
                );
            }
            TransportIngress::Disconnected {
                ws_epoch,
                reason,
                is_active_owner,
            } => {
                self.connected = false;
                self.cancel_all_foreground_silent(now_ms, delta);
                if self.config.sidecar_asr_enabled {
                    self.record_transcriber_cancel(self.turn_epoch);
                    delta.effects.push(TurnEffect::CancelTranscriberEpoch {
                        turn_epoch: self.turn_epoch,
                    });
                }
                if is_active_owner && ws_epoch == self.ws_epoch {
                    let cancelled_perms = self.jobs.clear_all_for_reset();
                    self.resolve_cancelled_broker_permissions(
                        now_ms,
                        cancelled_perms,
                        "session_disconnected",
                        delta,
                    );
                    delta
                        .effects
                        .push(TurnEffect::Exec(ExecCommand::CancelAllBackground));
                    delta
                        .effects
                        .push(TurnEffect::Exec(ExecCommand::ResetSummaryEpoch {
                            ws_epoch: self.ws_epoch,
                            summary_epoch: u64::MAX,
                        }));
                }
                self.policy
                    .on_transition(&TurnTransitionEvent::Disconnected {
                        ws_epoch,
                        reason: &reason,
                    });
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    self.turn_epoch.0,
                    DuplexEvent::SessionDisconnected { reason },
                );
            }
            TransportIngress::AudioChunk16k {
                pcm_16k,
                inbound_queue_empty,
            } => {
                self.enqueue_uplink_audio_chunk(now_ms, pcm_16k, None, inbound_queue_empty, delta);
            }
            TransportIngress::UplinkAudioChunk {
                seq,
                dropped_before,
                pcm_16k,
                media_ref_16k,
                capture_ts_ms,
                inbound_queue_empty,
            } => {
                if seq <= self.last_uplink_seq {
                    delta
                        .egress
                        .push(TransportEgress::Control(P1aServerMessage::error(format!(
                            "non-monotonic uplink audio seq {seq} <= {}",
                            self.last_uplink_seq
                        ))));
                    return;
                }
                self.last_uplink_seq = seq;
                if dropped_before > 0 {
                    self.uplink_dropped_chunks_total = self
                        .uplink_dropped_chunks_total
                        .saturating_add(dropped_before);
                    self.emit_audit(
                        delta,
                        now_ms,
                        self.last_turn_id,
                        self.turn_epoch.0,
                        DuplexEvent::UplinkDroppedChunks {
                            turn_id: self.last_turn_id,
                            turn_epoch: self.turn_epoch.0,
                            dropped_chunks: dropped_before,
                            session_dropped_chunks_total: self.uplink_dropped_chunks_total,
                            in_flight_chunks: None,
                            client_ts_ms: Some(capture_ts_ms),
                        },
                    );
                }
                self.enqueue_uplink_audio_chunk(
                    now_ms,
                    pcm_16k,
                    media_ref_16k,
                    inbound_queue_empty,
                    delta,
                );
            }
            TransportIngress::Control(ctrl) => {
                self.handle_control(now_ms, ctrl, delta);
            }
        }
    }

    fn enqueue_uplink_audio_chunk(
        &mut self,
        now_ms: u64,
        pcm_16k: Vec<f32>,
        media_ref_16k: Option<Vec<f32>>,
        inbound_queue_empty: bool,
        delta: &mut TurnDelta,
    ) {
        self.last_inbound_queue_empty = inbound_queue_empty;
        if self.config.sidecar_asr_enabled
            && matches!(
                self.live_state,
                P1aLiveState::Listening | P1aLiveState::Backchannel
            )
            && !self.proactive_speaking_active
        {
            let listening_turn_id = self.last_turn_id.saturating_add(1);
            delta.effects.push(TurnEffect::PushTranscriberPcm {
                turn_id: listening_turn_id,
                turn_epoch: self.turn_epoch,
                pcm_16k: pcm_16k.clone(),
                is_utterance_end: false,
            });
        }
        self.step_chunk_in_flight = true;
        let cap = self.mint_cap::<StepAudio>(now_ms);
        delta
            .effects
            .push(TurnEffect::Session(SessionAction::StepChunk {
                cap,
                pcm_16k,
                media_ref_16k,
            }));
    }

    fn handle_control(&mut self, now_ms: u64, ctrl: P1aClientControl, delta: &mut TurnDelta) {
        match ctrl {
            P1aClientControl::Ping { ts } => {
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::pong(ts)));
            }
            P1aClientControl::Reset {
                seed,
                audio_temperature,
            } => {
                let prior_epoch = self.turn_epoch;
                self.cancel_all_foreground_silent(now_ms, delta);
                if self.config.sidecar_asr_enabled {
                    self.record_transcriber_cancel(prior_epoch);
                    delta.effects.push(TurnEffect::CancelTranscriberEpoch {
                        turn_epoch: prior_epoch,
                    });
                    self.turn_epoch = self.turn_epoch.next();
                } else if self.turn_epoch.0 > 0 {
                    self.turn_epoch = self.turn_epoch.next();
                }
                self.summary_epoch = self.summary_epoch.saturating_add(1);
                self.summary_in_flight = false;
                self.uplink_dropped_chunks_total = 0;
                let cancelled_perms = self.jobs.clear_all_for_reset();
                self.resolve_cancelled_broker_permissions(
                    now_ms,
                    cancelled_perms,
                    "session_reset",
                    delta,
                );
                self.m4_final_transcripts.clear();
                self.m4_turn_order.clear();
                self.emitted_asr_turns.clear();
                self.idle_since_ms = Some(now_ms);
                self.idle_asr_schedule = IdleAsrSchedule::None;
                self.active_speak_origin_has_user_text = false;
                self.proactive_speaking_active = false;
                self.proactive_next_tick_ms = None;
                self.user_speech_chunks = 0;
                self.user_speech_rms_db_sum = 0.0;
                self.last_turn_barged_in = false;
                self.last_turn_id = 0;
                self.live_state = P1aLiveState::Listening;
                self.asst_turn_pcm_24k.clear();

                delta
                    .effects
                    .push(TurnEffect::Exec(ExecCommand::CancelAllBackground));
                delta
                    .effects
                    .push(TurnEffect::Exec(ExecCommand::ResetSummaryEpoch {
                        ws_epoch: self.ws_epoch,
                        summary_epoch: u64::MAX,
                    }));
                self.control_action_in_flight = true;
                delta
                    .effects
                    .push(TurnEffect::Session(SessionAction::Reset {
                        seed,
                        audio_temperature,
                    }));
                self.emit_audit(
                    delta,
                    now_ms,
                    0,
                    self.turn_epoch.0,
                    DuplexEvent::SessionReset {
                        turn_epoch: self.turn_epoch.0,
                    },
                );
            }
            P1aClientControl::Config { audio_temperature } => {
                if let Some(temp) = audio_temperature {
                    self.control_action_in_flight = true;
                    delta
                        .effects
                        .push(TurnEffect::Session(SessionAction::SetAudioTemperature {
                            audio_temperature: temp,
                        }));
                }
            }
            P1aClientControl::CancelTask { task_id } => {
                let job_id = JobId(task_id.clone());
                let cancelled_perms = self.jobs.mark_background_cancelled(&job_id);
                self.resolve_cancelled_broker_permissions(
                    now_ms,
                    cancelled_perms,
                    "task_cancelled",
                    delta,
                );
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    self.turn_epoch.0,
                    DuplexEvent::CancelTaskRequested {
                        task_id: task_id.clone(),
                    },
                );
                delta.effects.push(TurnEffect::Exec(ExecCommand::Cancel {
                    job_id: Some(job_id),
                    call_id: None,
                    turn_epoch: self.turn_epoch,
                    user_text: None,
                    tool_call_xml: None,
                    reason: "user_cancel_task".to_string(),
                }));
            }
            P1aClientControl::ConfirmTool { call_id, approved } => {
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    self.turn_epoch.0,
                    DuplexEvent::ConfirmToolReceived {
                        call_id: call_id.clone(),
                        approved,
                    },
                );
                self.handle_confirm_tool(now_ms, &call_id, approved, delta);
            }
            P1aClientControl::ClientTelemetry {
                dropped_chunks,
                in_flight_chunks,
                client_ts_ms,
            } => {
                if dropped_chunks > 0 {
                    self.uplink_dropped_chunks_total = self
                        .uplink_dropped_chunks_total
                        .saturating_add(dropped_chunks);
                    self.emit_audit(
                        delta,
                        now_ms,
                        self.last_turn_id,
                        self.turn_epoch.0,
                        DuplexEvent::UplinkDroppedChunks {
                            turn_id: self.last_turn_id,
                            turn_epoch: self.turn_epoch.0,
                            dropped_chunks,
                            session_dropped_chunks_total: self.uplink_dropped_chunks_total,
                            in_flight_chunks,
                            client_ts_ms,
                        },
                    );
                }
            }
        }
    }

    // ========================================================================
    // Logical Clock Tick (All Timers Folded Deterministically Here)
    // ========================================================================

    fn handle_tick(&mut self, now_ms: u64, inbound_queue_empty: bool, delta: &mut TurnDelta) {
        // 1. Unified Side-effect gate confirmation timeouts (Tier 0 + Tier 2A + Tier 2B).
        let expired = self.jobs.side_effect_gate.expire_timed_out(now_ms);
        for pending in expired {
            self.emit_permission_timeout(now_ms, pending, delta);
        }

        // 1b. M4 parallel sidecar fail-open timeout fallback to GPU RunPostTurnAsr.
        match self.pre_speak.as_mut() {
            Some(PreSpeakStage::UnifiedAsr {
                sidecar_deadline_ms,
                ..
            }) if sidecar_deadline_ms.is_some_and(|dl| now_ms >= dl) => {
                *sidecar_deadline_ms = None;
                let cap = self.mint_cap::<RunAsr>(now_ms);
                delta
                    .effects
                    .push(TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }));
            }
            Some(PreSpeakStage::PostToolAsr {
                sidecar_deadline_ms,
                ..
            }) if sidecar_deadline_ms.is_some_and(|dl| now_ms >= dl) => {
                *sidecar_deadline_ms = None;
                let cap = self.mint_cap::<RunAsr>(now_ms);
                delta
                    .effects
                    .push(TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }));
            }
            _ => {}
        }

        // 2. 250 ms filler grace while worker is busy on PostToolAsr (bypass chunk 0 + RegisterExternalFiller).
        let post_tool_asr_filler = match self.pre_speak.as_mut() {
            Some(PreSpeakStage::PostToolAsr {
                trigger,
                grace_started_at_ms,
                filler_sent,
                ..
            }) if !*filler_sent
                && now_ms >= grace_started_at_ms.saturating_add(self.config.filler_grace_ms) =>
            {
                *filler_sent = true;
                Some((trigger.turn_id, trigger.turn_epoch))
            }
            _ => None,
        };
        if let Some((turn_id, turn_epoch)) = post_tool_asr_filler
            && let Some(mut selected) = self
                .config
                .filler_cache
                .next_clip_with_meta(FillerKind::Tool)
            && !selected.chunks_i16.is_empty()
        {
            let first = selected.chunks_i16.remove(0);
            delta
                .egress
                .push(TransportEgress::AudioPcm24kI16(first.clone()));
            let cap = self.mint_cap::<FillerPlay>(now_ms);
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::RegisterExternalFiller {
                    cap,
                    emitted_first_chunk_i16: first,
                    remaining_chunks_i16: selected.chunks_i16,
                }));
            self.emit_audit(
                delta,
                now_ms,
                turn_id,
                turn_epoch,
                DuplexEvent::FillerEmitted {
                    turn_id,
                    turn_epoch,
                    filler_kind: "tool".to_string(),
                    phrase_index: selected.phrase_index,
                    phrase_text: selected.phrase_text,
                    context_state: "tool".to_string(),
                },
            );
        }

        // 3. 250 ms filler grace during post-tool routing (worker idle -> PlayFillerClip).
        let post_tool_route_filler = match self.jobs.pending_route.as_mut() {
            Some(PendingRouteJob::PostTool {
                trigger,
                grace_started_at_ms,
                filler_sent,
                ..
            }) if !*filler_sent
                && now_ms >= grace_started_at_ms.saturating_add(self.config.filler_grace_ms) =>
            {
                *filler_sent = true;
                Some((trigger.turn_id, trigger.turn_epoch))
            }
            _ => None,
        };
        if let Some((turn_id, turn_epoch)) = post_tool_route_filler {
            self.trigger_in_worker_tool_filler(now_ms, turn_id, turn_epoch, delta);
        }

        // 4. 250 ms filler grace during active foreground Tier 0 tool execution.
        let active_tool_filler = if let Some((_, tool)) = self.jobs.active_foreground_tool_mut()
            && !tool.filler_sent
            && tool.filler_grace_at_ms.is_some_and(|at| now_ms >= at)
        {
            tool.filler_sent = true;
            tool.filler_grace_at_ms = None;
            Some((tool.turn_id, tool.turn_epoch.0))
        } else {
            None
        };
        if let Some((turn_id, turn_epoch)) = active_tool_filler {
            self.trigger_in_worker_tool_filler(now_ms, turn_id, turn_epoch, delta);
        }

        // 5. Tier 1 foreground loop timers: thinking filler, first-clause fail-open, total timeout.
        self.tick_foreground_loop_timers(now_ms, delta);

        // 6. Preemptible >= 320 ms idle post_turn_asr (short-circuited if M4 sidecar already finished).
        if !self.proactive_speaking_active
            && let IdleAsrSchedule::Armed {
                turn_id,
                quiet_since_ms: Some(since),
                ..
            } = self.idle_asr_schedule
            && now_ms >= since.saturating_add(self.config.idle_asr_delay_ms)
        {
            self.idle_asr_schedule = IdleAsrSchedule::None;
            if let Some(cached) = self.take_valid_m4_transcript(turn_id) {
                delta.effects.push(TurnEffect::Session(
                    SessionAction::CommitExternalTranscript {
                        turn_id,
                        text: cached.text.clone(),
                    },
                ));
                self.emit_user_transcript(now_ms, &cached, delta);
            } else if !self.emitted_asr_turns.contains(&turn_id) && inbound_queue_empty {
                let cap = self.mint_cap::<RunAsr>(now_ms);
                delta
                    .effects
                    .push(TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }));
            }
        }

        // 7. Sole single-writer PendingAnnouncement FIFO after >= 1,000 ms continuous silence.
        if self.config.tools_enabled
            && !self.proactive_speaking_active
            && self.jobs.announcement_in_flight.is_none()
            && !self.jobs.pending_announcements.is_empty()
            && self.live_state == P1aLiveState::Listening
            && !self.last_is_speech
            && self.bc_pending_chunks == 0
            && let Some(idle_since) = self.idle_since_ms
            && now_ms.saturating_sub(idle_since) >= self.config.announcement_idle_ms
            && let Some(announcement) = self.jobs.pop_announcement()
        {
            let idle_ms = now_ms.saturating_sub(idle_since);
            let task_id = announcement.task_id.clone();
            self.jobs.announcement_in_flight = Some((task_id.clone(), idle_ms));
            let cap = self.mint_cap::<AnnouncementSpeak>(now_ms);
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::SpeakAnnouncement {
                    cap,
                    announcement,
                }));
            self.policy
                .on_transition(&TurnTransitionEvent::AnnouncementSpoken {
                    task_id: &task_id,
                    idle_ms,
                });
        }

        // 8. Proactive announcement 160 ms continuation tick while mic is paused.
        if self.proactive_speaking_active
            && self.proactive_next_tick_ms.is_some_and(|at| now_ms >= at)
        {
            self.proactive_next_tick_ms = Some(now_ms.saturating_add(u64::from(CHUNK_MS)));
            let cap = self.mint_cap::<StepAudio>(now_ms);
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::StepChunk {
                    cap,
                    pcm_16k: vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
                    media_ref_16k: None,
                }));
        }
    }

    fn tick_foreground_loop_timers(&mut self, now_ms: u64, delta: &mut TurnDelta) {
        let Some(job_id) = self.jobs.active_foreground_loop_id() else {
            return;
        };

        let (need_filler, hit_first_timeout, hit_total_timeout) = match self.jobs.get(&job_id) {
            Some(entry) => match &entry.phase {
                JobPhase::ForegroundLoop(l) => (
                    !l.onset_opened
                        && !l.filler_sent
                        && l.filler_grace_at_ms.is_some_and(|at| now_ms >= at),
                    !l.onset_opened && l.first_clause_deadline_ms.is_some_and(|at| now_ms >= at),
                    now_ms >= l.total_deadline_ms,
                ),
                JobPhase::AwaitingContext(JobContextWait::Tier1ForegroundLoop {
                    filler_grace_at_ms,
                    first_clause_deadline_ms,
                    total_deadline_ms,
                    filler_sent,
                    ..
                }) => (
                    !filler_sent && filler_grace_at_ms.is_some_and(|at| now_ms >= at),
                    first_clause_deadline_ms.is_some_and(|at| now_ms >= at),
                    now_ms >= *total_deadline_ms,
                ),
                _ => return,
            },
            None => return,
        };

        if hit_first_timeout {
            if let Some(entry) = self.jobs.remove(&job_id) {
                let (turn_id, turn_epoch, context, started_at_ms, filler_sent, user_text) =
                    match entry.phase {
                        JobPhase::ForegroundLoop(l) => (
                            l.turn_id,
                            l.turn_epoch,
                            l.context,
                            l.started_at_ms,
                            l.filler_sent,
                            l.user_text,
                        ),
                        JobPhase::AwaitingContext(JobContextWait::Tier1ForegroundLoop {
                            turn_id,
                            turn_epoch,
                            context,
                            started_at_ms,
                            filler_sent,
                            user_text,
                            ..
                        }) => (
                            turn_id,
                            turn_epoch,
                            context,
                            started_at_ms,
                            filler_sent,
                            user_text,
                        ),
                        _ => return,
                    };
                delta.effects.push(TurnEffect::Exec(ExecCommand::Cancel {
                    job_id: Some(job_id),
                    call_id: None,
                    turn_epoch,
                    user_text: None,
                    tool_call_xml: None,
                    reason: "first_clause_timeout".to_string(),
                }));
                self.escalation_fallback_local(
                    now_ms,
                    turn_id,
                    turn_epoch,
                    context,
                    started_at_ms,
                    filler_sent,
                    user_text,
                    "first_clause_timeout",
                    delta,
                );
            }
        } else if hit_total_timeout {
            if let Some(entry) = self.jobs.remove(&job_id) {
                match entry.phase {
                    JobPhase::ForegroundLoop(l) => {
                        delta.effects.push(TurnEffect::Exec(ExecCommand::Cancel {
                            job_id: Some(job_id),
                            call_id: None,
                            turn_epoch: l.turn_epoch,
                            user_text: None,
                            tool_call_xml: None,
                            reason: "total_timeout".to_string(),
                        }));
                        if l.onset_opened {
                            delta.effects.push(TurnEffect::FinishExternalStream {
                                turn_epoch: l.turn_epoch,
                            });
                            let elapsed_ms = now_ms.saturating_sub(l.started_at_ms);
                            self.emit_audit(
                                delta,
                                now_ms,
                                l.turn_id,
                                l.turn_epoch.0,
                                DuplexEvent::EscalationTotalTimeout {
                                    turn_id: l.turn_id,
                                    turn_epoch: l.turn_epoch.0,
                                    context_state: l.context.as_str().to_string(),
                                    elapsed_ms,
                                    pushed_clauses: l.pushed_clauses,
                                },
                            );
                            self.emit_audit(
                                delta,
                                now_ms,
                                l.turn_id,
                                l.turn_epoch.0,
                                DuplexEvent::EscalationStreamDone {
                                    turn_id: l.turn_id,
                                    turn_epoch: l.turn_epoch.0,
                                    context_state: l.context.as_str().to_string(),
                                    model: self.config.escalation_model.clone(),
                                    elapsed_ms,
                                    clauses: l.pushed_clauses,
                                    total_chars: l.total_chars,
                                    truncated_at_limit: false,
                                    cancelled: true,
                                },
                            );
                        } else {
                            self.escalation_fallback_local(
                                now_ms,
                                l.turn_id,
                                l.turn_epoch,
                                l.context,
                                l.started_at_ms,
                                l.filler_sent,
                                l.user_text,
                                "total_timeout",
                                delta,
                            );
                        }
                    }
                    JobPhase::AwaitingContext(JobContextWait::Tier1ForegroundLoop {
                        turn_id,
                        turn_epoch,
                        context,
                        started_at_ms,
                        filler_sent,
                        user_text,
                        ..
                    }) => {
                        self.escalation_fallback_local(
                            now_ms,
                            turn_id,
                            turn_epoch,
                            context,
                            started_at_ms,
                            filler_sent,
                            user_text,
                            "total_timeout",
                            delta,
                        );
                    }
                    _ => {}
                }
            }
        } else if need_filler {
            let meta = if let Some(entry) = self.jobs.get_mut(&job_id) {
                match &mut entry.phase {
                    JobPhase::ForegroundLoop(l) => {
                        l.filler_sent = true;
                        l.filler_grace_at_ms = None;
                        Some((
                            l.turn_id,
                            l.turn_epoch,
                            l.context,
                            l.just_barged_in,
                            now_ms.saturating_sub(l.started_at_ms),
                            l.user_text.clone(),
                        ))
                    }
                    JobPhase::AwaitingContext(JobContextWait::Tier1ForegroundLoop {
                        turn_id,
                        turn_epoch,
                        context,
                        just_barged_in,
                        started_at_ms,
                        user_text,
                        filler_grace_at_ms,
                        filler_sent,
                        ..
                    }) => {
                        *filler_sent = true;
                        *filler_grace_at_ms = None;
                        Some((
                            *turn_id,
                            *turn_epoch,
                            *context,
                            *just_barged_in,
                            now_ms.saturating_sub(*started_at_ms),
                            user_text.clone(),
                        ))
                    }
                    _ => None,
                }
            } else {
                None
            };

            if let Some((turn_id, turn_epoch, context, just_barged_in, elapsed_ms, user_text)) =
                meta
            {
                let obs = RouteObservation {
                    turn_id,
                    turn_epoch,
                    user_text: &user_text,
                    context,
                    just_barged_in,
                    recent_history: &[],
                };
                let bucket = self
                    .policy
                    .select_thinking_bucket(&obs, context.filler_bucket());
                if let Some(selected) = self
                    .config
                    .filler_cache
                    .next_thinking_clip_with_meta_for_bucket(bucket)
                {
                    let cap = self.mint_cap::<FillerPlay>(now_ms);
                    delta
                        .effects
                        .push(TurnEffect::Session(SessionAction::PlayFillerClip {
                            cap,
                            chunks_i16: selected.chunks_i16,
                        }));
                    self.emit_audit(
                        delta,
                        now_ms,
                        turn_id,
                        turn_epoch.0,
                        DuplexEvent::FillerEmitted {
                            turn_id,
                            turn_epoch: turn_epoch.0,
                            filler_kind: "thinking".to_string(),
                            phrase_index: selected.phrase_index,
                            phrase_text: selected.phrase_text.clone(),
                            context_state: context.as_str().to_string(),
                        },
                    );
                    self.emit_audit(
                        delta,
                        now_ms,
                        turn_id,
                        turn_epoch.0,
                        DuplexEvent::EscalationThinkingFiller {
                            turn_id,
                            turn_epoch: turn_epoch.0,
                            context_state: context.as_str().to_string(),
                            just_barged_in,
                            phrase_index: selected.phrase_index,
                            phrase_text: selected.phrase_text,
                            elapsed_ms,
                        },
                    );
                }
            }
        }
    }

    fn trigger_in_worker_tool_filler(
        &mut self,
        now_ms: u64,
        turn_id: u64,
        turn_epoch: u64,
        delta: &mut TurnDelta,
    ) {
        if let Some(selected) = self
            .config
            .filler_cache
            .next_clip_with_meta(FillerKind::Tool)
        {
            let cap = self.mint_cap::<FillerPlay>(now_ms);
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::PlayFillerClip {
                    cap,
                    chunks_i16: selected.chunks_i16,
                }));
            self.emit_audit(
                delta,
                now_ms,
                turn_id,
                turn_epoch,
                DuplexEvent::FillerEmitted {
                    turn_id,
                    turn_epoch,
                    filler_kind: "tool".to_string(),
                    phrase_index: selected.phrase_index,
                    phrase_text: selected.phrase_text,
                    context_state: "tool".to_string(),
                },
            );
        }
    }

    // ========================================================================
    // SessionPort Outcomes
    // ========================================================================

    fn handle_session_done(&mut self, now_ms: u64, outcome: SessionOutcome, delta: &mut TurnDelta) {
        match outcome {
            SessionOutcome::ResetDone { audio_temperature } => {
                self.control_action_in_flight = false;
                self.config.audio_temperature = audio_temperature;
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::reset_ok(
                        audio_temperature,
                    )));
            }
            SessionOutcome::AudioTemperatureSet { applied } => {
                self.control_action_in_flight = false;
                self.config.audio_temperature = applied;
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    self.turn_epoch.0,
                    DuplexEvent::ConfigUpdated {
                        audio_temperature: applied,
                    },
                );
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::config_ok(
                        applied,
                    )));
            }
            SessionOutcome::ChunkStepped { receipt, output } => {
                let _ = receipt.stamp();
                self.step_chunk_in_flight = false;
                self.handle_chunk_stepped(now_ms, output, delta);
            }
            SessionOutcome::PostTurnAsrDone {
                receipt,
                transcript,
            } => {
                let turn_epoch = receipt.stamp().turn_epoch;
                if let Some(tr) = transcript {
                    self.handle_transcript_ready(
                        now_ms,
                        tr.turn_id,
                        turn_epoch,
                        TranscriptSource::PostTurnGpuAsr,
                        tr,
                        delta,
                    );
                } else {
                    match self.pre_speak.take() {
                        Some(PreSpeakStage::UnifiedAsr {
                            trigger,
                            fallback_rms_db,
                            ..
                        }) => {
                            self.begin_unified_pre_speak_after_asr(
                                now_ms,
                                trigger,
                                fallback_rms_db,
                                None,
                                delta,
                            );
                        }
                        Some(PreSpeakStage::PostToolAsr {
                            trigger,
                            grace_started_at_ms,
                            filler_sent,
                            ..
                        }) => {
                            self.begin_post_tool_routing(
                                now_ms,
                                trigger,
                                grace_started_at_ms,
                                filler_sent,
                                delta,
                            );
                        }
                        other => {
                            self.pre_speak = other;
                        }
                    }
                }
            }
            SessionOutcome::ExternalTranscriptCommitted { .. } => {}
            SessionOutcome::ToolSpeakOnset {
                receipt,
                call_id: _,
                output,
            } => {
                if receipt.stamp().turn_epoch != self.turn_epoch {
                    return;
                }
                if let Some(mut out) = output {
                    out.turn_epoch = self.turn_epoch.0;
                    self.update_speak_origin_flag(&out, true);
                    self.emit_chunk_output(now_ms, &out, delta);
                }
            }
            SessionOutcome::DirectSpeakOnset { receipt, output } => {
                self.direct_speak_in_flight = false;
                if receipt.stamp().turn_epoch != self.turn_epoch {
                    return;
                }
                if let Some(mut out) = output {
                    out.turn_epoch = self.turn_epoch.0;
                    self.update_speak_origin_flag(&out, true);
                    self.emit_chunk_output(now_ms, &out, delta);
                }
            }
            SessionOutcome::CancelledToolRecorded { .. } => {}
            SessionOutcome::ExternalSpeakOpened { receipt, output } => {
                if receipt.stamp().turn_epoch != self.turn_epoch {
                    return;
                }
                if let Some(mut out) = output {
                    out.turn_epoch = self.turn_epoch.0;
                    self.update_speak_origin_flag(&out, true);
                    self.emit_chunk_output(now_ms, &out, delta);
                }
            }
            SessionOutcome::ExternalClausePushed {
                turn_epoch,
                accepted,
            } => {
                if !accepted
                    && let Some(job_id) = self.jobs.active_foreground_loop_id()
                    && self
                        .jobs
                        .get(&job_id)
                        .and_then(|e| e.turn_epoch)
                        .is_some_and(|ep| ep == turn_epoch)
                {
                    let _ = self.jobs.remove(&job_id);
                    delta.effects.push(TurnEffect::Exec(ExecCommand::Cancel {
                        job_id: Some(job_id),
                        call_id: None,
                        turn_epoch,
                        user_text: None,
                        tool_call_xml: None,
                        reason: "external_clause_rejected".to_string(),
                    }));
                }
            }
            SessionOutcome::ExternalStreamFinished { .. } => {}
            SessionOutcome::FillerClipStarted {
                receipt,
                first_chunk_i16,
            } => {
                if receipt.stamp().turn_epoch == self.turn_epoch
                    && let Some(chunk) = first_chunk_i16
                    && !chunk.is_empty()
                {
                    delta.egress.push(TransportEgress::AudioPcm24kI16(chunk));
                }
            }
            SessionOutcome::ExternalFillerRegistered { .. } => {}
            SessionOutcome::AnnouncementSpeakOnset {
                receipt,
                task_id,
                output,
            } => {
                let _ = receipt.stamp();
                let idle_ms = self
                    .jobs
                    .announcement_in_flight
                    .take()
                    .map(|(_, ms)| ms)
                    .unwrap_or(self.config.announcement_idle_ms);
                if let Some(mut out) = output {
                    out.turn_epoch = self.turn_epoch.0;
                    self.update_speak_origin_flag(&out, true);
                    self.emit_chunk_output(now_ms, &out, delta);
                    self.emit_audit(
                        delta,
                        now_ms,
                        out.turn_id,
                        out.turn_epoch,
                        DuplexEvent::BackgroundAnnouncementSpeak {
                            chunk_index: out.chunk_index,
                            turn_id: out.turn_id,
                            turn_epoch: out.turn_epoch,
                            task_id: Some(task_id),
                            idle_ms: Some(idle_ms),
                            event: out.event.clone(),
                            text_delta: out.text_delta.clone(),
                        },
                    );
                    let still_speaking = out.state == P1aLiveState::Speaking
                        && !matches!(
                            out.event.as_deref(),
                            Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                        );
                    if still_speaking {
                        self.proactive_speaking_active = true;
                        self.proactive_next_tick_ms =
                            Some(now_ms.saturating_add(u64::from(CHUNK_MS)));
                        self.idle_since_ms = None;
                        self.live_state = P1aLiveState::Speaking;
                    } else {
                        self.proactive_speaking_active = false;
                        self.proactive_next_tick_ms = None;
                        self.idle_since_ms = Some(now_ms);
                        self.live_state = P1aLiveState::Listening;
                    }
                } else {
                    self.idle_since_ms = Some(now_ms);
                }
            }
            SessionOutcome::ConversationContextFetched { purpose, snapshot } => {
                self.handle_context_fetched(now_ms, purpose, snapshot, delta);
            }
            SessionOutcome::SummaryJobPolled { job } => {
                if let Some((summary_epoch, job)) = job
                    && self.config.summary_enabled
                    && !self.summary_in_flight
                {
                    self.summary_in_flight = true;
                    delta
                        .effects
                        .push(TurnEffect::Exec(ExecCommand::ComputeSummary {
                            ws_epoch: self.ws_epoch,
                            summary_epoch,
                            job,
                        }));
                }
            }
            SessionOutcome::SessionSummaryApplied { .. } => {}
            SessionOutcome::HarnessReloaded { .. } => {}
            SessionOutcome::Error { message } => {
                self.step_chunk_in_flight = false;
                self.direct_speak_in_flight = false;
                self.control_action_in_flight = false;
                self.pre_speak = None;
                self.jobs.pending_route = None;
                self.jobs.announcement_in_flight = None;
                if self.proactive_speaking_active {
                    self.proactive_speaking_active = false;
                    self.proactive_next_tick_ms = None;
                    self.idle_since_ms = Some(now_ms);
                }
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::error(message)));
            }
        }
    }

    fn handle_chunk_stepped(
        &mut self,
        now_ms: u64,
        mut out: LiveP1aChunkOutput,
        delta: &mut TurnDelta,
    ) {
        let has_pre_speak = out.pre_speak_trigger.is_some();
        let has_tool_trigger = out.tool_trigger.is_some();
        let has_speak_onset = matches!(out.event.as_deref(), Some("SPEAK_ONSET"));
        let has_barge_in = out.flush_playback
            || out.state == P1aLiveState::BargeIn
            || out.cancelled_external_speak.is_some()
            || matches!(out.event.as_deref(), Some("YIELD_BARGE_IN"));

        let prior_epoch = self.turn_epoch;
        if has_pre_speak || has_tool_trigger || has_speak_onset || has_barge_in {
            self.turn_epoch = self.turn_epoch.next();
            if let Some(ref cancel) = out.cancelled_external_speak
                && cancel.turn_epoch.saturating_add(1) > self.turn_epoch.0
            {
                self.turn_epoch = TurnEpoch(cancel.turn_epoch.saturating_add(1));
            }
        }
        out.turn_epoch = self.turn_epoch.0;
        if let Some(ref mut pre) = out.pre_speak_trigger {
            pre.turn_epoch = self.turn_epoch.0;
        }
        if let Some(ref mut trig) = out.tool_trigger {
            trig.turn_epoch = self.turn_epoch.0;
        }

        // Update logical clocks & acoustic state.
        self.live_state = out.state;
        self.last_is_speech = out.is_speech;
        self.bc_pending_chunks = usize::from(out.state == P1aLiveState::Backchannel);
        if out.turn_id > 0 {
            self.last_turn_id = out.turn_id;
        }
        if out.state == P1aLiveState::Listening && !out.is_speech {
            if self.idle_since_ms.is_none() {
                self.idle_since_ms = Some(now_ms);
            }
            self.proactive_speaking_active = false;
            self.proactive_next_tick_ms = None;
        } else {
            self.idle_since_ms = None;
            if out.flush_playback
                || out.state == P1aLiveState::BargeIn
                || matches!(
                    out.event.as_deref(),
                    Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                )
            {
                self.proactive_speaking_active = false;
                self.proactive_next_tick_ms = None;
            }
        }

        if has_barge_in {
            self.last_turn_barged_in = true;
            self.user_speech_chunks = 0;
            self.user_speech_rms_db_sum = 0.0;
        } else if out.state == P1aLiveState::Listening && out.is_speech && out.rms_db.is_finite() {
            self.user_speech_chunks = self.user_speech_chunks.saturating_add(1);
            self.user_speech_rms_db_sum += f64::from(out.rms_db);
        }

        // Notify read-only TurnPolicyHook.
        self.policy.on_chunk(&ChunkObservation {
            chunk_index: out.chunk_index,
            turn_id: out.turn_id,
            turn_epoch: self.turn_epoch,
            state: out.state,
            is_speech: out.is_speech,
            rms_db: out.rms_db,
            snr_db: out.snr_db,
            event: out.event.as_deref(),
        });

        self.emit_chunk_output(now_ms, &out, delta);
        if out.kv_compacted && self.config.summary_enabled && !self.summary_in_flight {
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::PollSummaryJob));
        }

        for skipped_tr in &out.skipped_user_transcripts {
            self.emit_user_transcript(now_ms, skipped_tr, delta);
        }

        if let Some(ref cancel) = out.cancelled_external_speak {
            self.emit_audit(
                delta,
                now_ms,
                out.turn_id,
                self.turn_epoch.0,
                DuplexEvent::ExternalSpeakCancelled {
                    turn_epoch: cancel.turn_epoch,
                    source: cancel.source.clone(),
                    spoken_prefix: cancel.spoken_prefix.clone(),
                    reason: "user_barge_in".to_string(),
                },
            );
        }

        // Branch 1: UnifiedPreSpeak interception.
        if let Some(pre) = out.pre_speak_trigger {
            self.idle_asr_schedule = IdleAsrSchedule::None;
            self.active_speak_origin_has_user_text = false;
            self.cancel_foreground_for_new_turn(delta, true);
            let turn_id = pre.turn_id;
            if let Some(cached) = self.take_valid_m4_transcript(turn_id) {
                delta.effects.push(TurnEffect::Session(
                    SessionAction::CommitExternalTranscript {
                        turn_id,
                        text: cached.text.clone(),
                    },
                ));
                self.begin_unified_pre_speak_after_asr(
                    now_ms,
                    pre,
                    out.rms_db,
                    Some(cached),
                    delta,
                );
            } else if self.config.sidecar_asr_enabled {
                delta.effects.push(TurnEffect::PushTranscriberPcm {
                    turn_id,
                    turn_epoch: self.turn_epoch,
                    pcm_16k: Vec::new(),
                    is_utterance_end: true,
                });
                self.pre_speak = Some(PreSpeakStage::UnifiedAsr {
                    trigger: pre,
                    fallback_rms_db: out.rms_db,
                    sidecar_deadline_ms: Some(
                        now_ms.saturating_add(self.config.sidecar_asr_timeout_ms),
                    ),
                });
            } else {
                self.pre_speak = Some(PreSpeakStage::UnifiedAsr {
                    trigger: pre,
                    fallback_rms_db: out.rms_db,
                    sidecar_deadline_ms: None,
                });
                let cap = self.mint_cap::<RunAsr>(now_ms);
                delta
                    .effects
                    .push(TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }));
            }
            return;
        }

        // Branch 2: PostArbitrate / TwoStage tool trigger.
        if self.config.tools_enabled
            && let Some(trigger) = out.tool_trigger
        {
            self.idle_asr_schedule = IdleAsrSchedule::None;
            self.active_speak_origin_has_user_text = false;
            self.cancel_foreground_for_new_turn(delta, false);
            if trigger.user_text.trim().is_empty() {
                let turn_id = trigger.turn_id;
                if let Some(cached) = self.take_valid_m4_transcript(turn_id) {
                    let mut trig = trigger;
                    trig.user_text = cached.text.clone();
                    delta.effects.push(TurnEffect::Session(
                        SessionAction::CommitExternalTranscript {
                            turn_id,
                            text: cached.text.clone(),
                        },
                    ));
                    self.emit_user_transcript(now_ms, &cached, delta);
                    self.begin_post_tool_routing(now_ms, trig, now_ms, false, delta);
                } else if self.config.sidecar_asr_enabled {
                    delta.effects.push(TurnEffect::PushTranscriberPcm {
                        turn_id,
                        turn_epoch: self.turn_epoch,
                        pcm_16k: Vec::new(),
                        is_utterance_end: true,
                    });
                    self.pre_speak = Some(PreSpeakStage::PostToolAsr {
                        trigger,
                        grace_started_at_ms: now_ms,
                        filler_sent: false,
                        sidecar_deadline_ms: Some(
                            now_ms.saturating_add(self.config.sidecar_asr_timeout_ms),
                        ),
                    });
                } else {
                    self.pre_speak = Some(PreSpeakStage::PostToolAsr {
                        trigger,
                        grace_started_at_ms: now_ms,
                        filler_sent: false,
                        sidecar_deadline_ms: None,
                    });
                    let cap = self.mint_cap::<RunAsr>(now_ms);
                    delta
                        .effects
                        .push(TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }));
                }
            } else {
                self.begin_post_tool_routing(now_ms, trigger, now_ms, false, delta);
            }
            return;
        }

        // Branch 3: Hard barge-in / speak-onset foreground revocation (NEVER touches Background jobs!).
        if has_barge_in || has_speak_onset {
            if has_barge_in && self.config.sidecar_asr_enabled {
                self.record_transcriber_cancel(prior_epoch);
                delta.effects.push(TurnEffect::CancelTranscriberEpoch {
                    turn_epoch: prior_epoch,
                });
            }
            if has_speak_onset
                && self.config.sidecar_asr_enabled
                && out.turn_id > 0
                && !self.m4_final_transcripts.contains_key(&out.turn_id)
                && !self.emitted_asr_turns.contains(&out.turn_id)
            {
                delta.effects.push(TurnEffect::PushTranscriberPcm {
                    turn_id: out.turn_id,
                    turn_epoch: self.turn_epoch,
                    pcm_16k: Vec::new(),
                    is_utterance_end: true,
                });
            }
            self.revoke_foreground_for_barge_in(now_ms, prior_epoch, delta);
        }

        // Branch 4: Pure TurnStateCore-owned idle post-turn ASR scheduling.
        let ev_str = out.event.as_deref();
        let is_turn_end_event = matches!(
            ev_str,
            Some(
                "UTTERANCE_EOS"
                    | "UTTERANCE_MAXLEN_STOP"
                    | "YIELD_BARGE_IN"
                    | "TOOL_CALL_TRIGGERED"
                    | "TOOL_CALL_PARSE_ERROR"
                    | "PRE_SPEAK_ROUTE_ONSET"
            )
        );
        if has_speak_onset {
            self.active_speak_origin_has_user_text = false;
        }
        if matches!(ev_str, Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")) {
            let was_model_turn = !self.active_speak_origin_has_user_text
                && out.turn_id > 0
                && matches!(out.response_source.as_deref(), Some("front_2b") | None);
            self.active_speak_origin_has_user_text = false;
            if was_model_turn {
                if let Some(cached) = self.take_valid_m4_transcript(out.turn_id) {
                    delta.effects.push(TurnEffect::Session(
                        SessionAction::CommitExternalTranscript {
                            turn_id: out.turn_id,
                            text: cached.text.clone(),
                        },
                    ));
                    self.emit_user_transcript(now_ms, &cached, delta);
                    self.idle_asr_schedule = IdleAsrSchedule::None;
                } else if self.emitted_asr_turns.contains(&out.turn_id) {
                    self.idle_asr_schedule = IdleAsrSchedule::None;
                } else {
                    if self.config.sidecar_asr_enabled && !has_speak_onset {
                        delta.effects.push(TurnEffect::PushTranscriberPcm {
                            turn_id: out.turn_id,
                            turn_epoch: self.turn_epoch,
                            pcm_16k: Vec::new(),
                            is_utterance_end: true,
                        });
                    }
                    self.idle_asr_schedule = IdleAsrSchedule::Armed {
                        turn_id: out.turn_id,
                        silent_chunks: 0,
                        quiet_since_ms: Some(now_ms),
                    };
                }
            }
        } else if has_barge_in {
            let was_interrupted_model_turn = !self.active_speak_origin_has_user_text
                && out.turn_id > 0
                && matches!(out.barge_in_interrupted_source, Some("model"));
            self.active_speak_origin_has_user_text = false;
            if was_interrupted_model_turn && !self.emitted_asr_turns.contains(&out.turn_id) {
                self.idle_asr_schedule = IdleAsrSchedule::Armed {
                    turn_id: out.turn_id,
                    silent_chunks: 0,
                    quiet_since_ms: None,
                };
            }
        } else if ev_str == Some("TOOL_CALL_PARSE_ERROR") {
            self.active_speak_origin_has_user_text = false;
            if out.turn_id > 0 && !self.emitted_asr_turns.contains(&out.turn_id) {
                self.idle_asr_schedule = IdleAsrSchedule::Armed {
                    turn_id: out.turn_id,
                    silent_chunks: 0,
                    quiet_since_ms: Some(now_ms),
                };
            }
        } else if let IdleAsrSchedule::Armed {
            turn_id,
            silent_chunks,
            quiet_since_ms,
        } = self.idle_asr_schedule
        {
            if let Some(cached) = self.take_valid_m4_transcript(turn_id) {
                self.idle_asr_schedule = IdleAsrSchedule::None;
                delta.effects.push(TurnEffect::Session(
                    SessionAction::CommitExternalTranscript {
                        turn_id,
                        text: cached.text.clone(),
                    },
                ));
                self.emit_user_transcript(now_ms, &cached, delta);
            } else if self.emitted_asr_turns.contains(&turn_id) {
                self.idle_asr_schedule = IdleAsrSchedule::None;
            } else if out.state == P1aLiveState::Listening && !out.is_speech && !is_turn_end_event {
                let next_silent = silent_chunks.saturating_add(1);
                let next_since = quiet_since_ms.or(Some(now_ms));
                if next_silent >= IDLE_ASR_MIN_SILENT_CHUNKS && self.last_inbound_queue_empty {
                    self.idle_asr_schedule = IdleAsrSchedule::None;
                    let cap = self.mint_cap::<RunAsr>(now_ms);
                    delta
                        .effects
                        .push(TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }));
                } else {
                    self.idle_asr_schedule = IdleAsrSchedule::Armed {
                        turn_id,
                        silent_chunks: next_silent,
                        quiet_since_ms: next_since,
                    };
                }
            } else if out.is_speech || out.state == P1aLiveState::Speaking {
                self.idle_asr_schedule = IdleAsrSchedule::Armed {
                    turn_id,
                    silent_chunks: 0,
                    quiet_since_ms: None,
                };
            }
        }
    }

    fn update_speak_origin_flag(&mut self, out: &LiveP1aChunkOutput, has_user_text: bool) {
        let still_speaking = out.state == P1aLiveState::Speaking
            && !matches!(
                out.event.as_deref(),
                Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
            );
        self.active_speak_origin_has_user_text = has_user_text && still_speaking;
    }

    fn record_transcriber_cancel(&mut self, epoch: TurnEpoch) {
        self.cancelled_transcriber_through_epoch = Some(
            self.cancelled_transcriber_through_epoch
                .map_or(epoch, |prev| prev.max(epoch)),
        );
        self.m4_final_transcripts
            .retain(|_, (cached_ep, _)| *cached_ep > epoch);
        self.m4_turn_order
            .retain(|tid| self.m4_final_transcripts.contains_key(tid));
    }

    fn take_valid_m4_transcript(&mut self, turn_id: u64) -> Option<LiveUserTranscript> {
        let (ep, tr) = self.m4_final_transcripts.remove(&turn_id)?;
        self.m4_turn_order.retain(|id| *id != turn_id);
        if self
            .cancelled_transcriber_through_epoch
            .is_some_and(|cancelled| ep <= cancelled)
        {
            return None;
        }
        Some(tr)
    }

    fn emit_chunk_output(&mut self, now_ms: u64, out: &LiveP1aChunkOutput, delta: &mut TurnDelta) {
        if out.flush_playback {
            delta.egress.push(TransportEgress::FlushPlayback);
        }
        if let Some(directive) = out.playback_gain {
            delta.egress.push(TransportEgress::PlaybackGain(directive));
        }
        delta.egress.push(TransportEgress::Control(
            P1aServerMessage::from_chunk_output(out),
        ));
        if let Some(ref pcm_24k) = out.audio_pcm_24k
            && !pcm_24k.is_empty()
        {
            delta
                .egress
                .push(TransportEgress::AudioPcm24k(pcm_24k.clone()));
        }

        let ev = out.event.as_deref();
        if matches!(
            ev,
            Some(
                "SPEAK_ONSET"
                    | "EXTERNAL_SPEAK_ONSET"
                    | "TOOL_RESPONSE_SPEAK_ONSET"
                    | "BACKGROUND_ANNOUNCEMENT_ONSET"
            )
        ) {
            self.asst_turn_pcm_24k.clear();
        }
        if ev != Some("BACKCHANNEL")
            && let Some(ref pcm) = out.audio_pcm_24k
            && !pcm.is_empty()
            && self.asst_turn_pcm_24k.len() < MAX_FLYWHEEL_ASST_TURN_SAMPLES
        {
            let remain = MAX_FLYWHEEL_ASST_TURN_SAMPLES - self.asst_turn_pcm_24k.len();
            let take = remain.min(pcm.len());
            self.asst_turn_pcm_24k.extend_from_slice(&pcm[..take]);
        }
        let terminal_media = if matches!(
            ev,
            Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP" | "YIELD_BARGE_IN")
        ) {
            let captured = std::mem::take(&mut self.asst_turn_pcm_24k);
            (!captured.is_empty())
                .then(|| self.media_slab.insert_f32(MediaKind::AsstPcm24k, captured))
        } else {
            None
        };

        let harness = Arc::clone(&self.harness);
        let events =
            chunk_output_to_duplex_events(out, None, |text| harness.normalize_for_spoken_tts(text));
        for duplex_ev in events {
            let attach_media = match &duplex_ev {
                DuplexEvent::SpeakDone { .. } | DuplexEvent::BargeInYielded { .. } => {
                    terminal_media
                }
                _ => None,
            };
            self.emit_audit_with_media(
                delta,
                now_ms,
                out.turn_id,
                out.turn_epoch,
                duplex_ev,
                attach_media,
            );
        }
    }

    fn emit_user_transcript(
        &mut self,
        now_ms: u64,
        tr: &LiveUserTranscript,
        delta: &mut TurnDelta,
    ) {
        if !tr.skipped && tr.turn_id > 0 && !self.emitted_asr_turns.insert(tr.turn_id) {
            return;
        }
        let user_media = if !tr.skipped
            && let Some(ref pcm_16k) = tr.captured_pcm_16k
            && !pcm_16k.is_empty()
        {
            Some(
                self.media_slab
                    .insert_f32(MediaKind::UserPcm16k, pcm_16k.clone()),
            )
        } else {
            None
        };
        let events = user_transcript_to_duplex_events(self.turn_epoch.0, tr, None);
        for (idx, ev) in events.into_iter().enumerate() {
            let m = if idx == 0 { user_media } else { None };
            self.emit_audit_with_media(delta, now_ms, tr.turn_id, self.turn_epoch.0, ev, m);
        }
        if tr.kv_compacted && self.config.summary_enabled && !self.summary_in_flight {
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::PollSummaryJob));
        }
        delta.egress.push(TransportEgress::Control(
            P1aServerMessage::from_user_transcript(tr),
        ));
    }

    // ========================================================================
    // Native M4 TranscriptReady + Unified Pre-Speak & Post-Tool Routing
    // ========================================================================

    fn handle_transcript_ready(
        &mut self,
        now_ms: u64,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        source: TranscriptSource,
        transcript: LiveUserTranscript,
        delta: &mut TurnDelta,
    ) {
        match source {
            TranscriptSource::ParallelSidecarAsr { is_final } => {
                if self
                    .cancelled_transcriber_through_epoch
                    .is_some_and(|cancelled| turn_epoch <= cancelled)
                {
                    return;
                }
                if !is_final {
                    return;
                }
                if matches!(
                    self.pre_speak.as_ref(),
                    Some(PreSpeakStage::UnifiedAsr { trigger, .. }) if trigger.turn_id == turn_id
                ) {
                    if let Some(PreSpeakStage::UnifiedAsr {
                        trigger,
                        fallback_rms_db,
                        ..
                    }) = self.pre_speak.take()
                    {
                        delta.effects.push(TurnEffect::Session(
                            SessionAction::CommitExternalTranscript {
                                turn_id,
                                text: transcript.text.clone(),
                            },
                        ));
                        self.begin_unified_pre_speak_after_asr(
                            now_ms,
                            trigger,
                            fallback_rms_db,
                            Some(transcript),
                            delta,
                        );
                    }
                    return;
                }
                if matches!(
                    self.pre_speak.as_ref(),
                    Some(PreSpeakStage::PostToolAsr { trigger, .. }) if trigger.turn_id == turn_id
                ) {
                    if let Some(PreSpeakStage::PostToolAsr {
                        mut trigger,
                        grace_started_at_ms,
                        filler_sent,
                        ..
                    }) = self.pre_speak.take()
                    {
                        if trigger.user_text.trim().is_empty() {
                            trigger.user_text = transcript.text.clone();
                        }
                        delta.effects.push(TurnEffect::Session(
                            SessionAction::CommitExternalTranscript {
                                turn_id,
                                text: transcript.text.clone(),
                            },
                        ));
                        self.emit_user_transcript(now_ms, &transcript, delta);
                        self.begin_post_tool_routing(
                            now_ms,
                            trigger,
                            grace_started_at_ms,
                            filler_sent,
                            delta,
                        );
                    }
                    return;
                }
                if matches!(
                    self.idle_asr_schedule,
                    IdleAsrSchedule::Armed {
                        turn_id: armed_id,
                        ..
                    } if armed_id == turn_id
                ) {
                    self.idle_asr_schedule = IdleAsrSchedule::None;
                    delta.effects.push(TurnEffect::Session(
                        SessionAction::CommitExternalTranscript {
                            turn_id,
                            text: transcript.text.clone(),
                        },
                    ));
                    self.emit_user_transcript(now_ms, &transcript, delta);
                    return;
                }
                if self.m4_final_transcripts.len() >= MAX_M4_TRANSCRIPT_CACHE
                    && let Some(oldest) = self.m4_turn_order.pop_front()
                {
                    self.m4_final_transcripts.remove(&oldest);
                }
                self.m4_final_transcripts
                    .insert(turn_id, (turn_epoch, transcript));
                self.m4_turn_order.push_back(turn_id);
            }
            TranscriptSource::PostTurnGpuAsr => match self.pre_speak.take() {
                Some(PreSpeakStage::UnifiedAsr {
                    trigger,
                    fallback_rms_db,
                    ..
                }) => {
                    self.begin_unified_pre_speak_after_asr(
                        now_ms,
                        trigger,
                        fallback_rms_db,
                        Some(transcript),
                        delta,
                    );
                }
                Some(PreSpeakStage::PostToolAsr {
                    mut trigger,
                    grace_started_at_ms,
                    filler_sent,
                    ..
                }) => {
                    if trigger.user_text.trim().is_empty() {
                        trigger.user_text = transcript.text.clone();
                    }
                    self.emit_user_transcript(now_ms, &transcript, delta);
                    self.begin_post_tool_routing(
                        now_ms,
                        trigger,
                        grace_started_at_ms,
                        filler_sent,
                        delta,
                    );
                }
                other => {
                    self.pre_speak = other;
                    self.emit_user_transcript(now_ms, &transcript, delta);
                }
            },
        }
    }

    fn take_turn_acoustic_snapshot(&mut self, fallback_rms_db: f32) -> (u64, Option<f32>, bool) {
        let est_audio_ms = self.user_speech_chunks.saturating_mul(u64::from(CHUNK_MS));
        let mean_rms_db = if self.user_speech_chunks > 0 {
            Some((self.user_speech_rms_db_sum / (self.user_speech_chunks as f64)) as f32)
        } else {
            fallback_rms_db.is_finite().then_some(fallback_rms_db)
        };
        let just_barged_in = self.last_turn_barged_in;
        self.user_speech_chunks = 0;
        self.user_speech_rms_db_sum = 0.0;
        self.last_turn_barged_in = false;
        (est_audio_ms, mean_rms_db, just_barged_in)
    }

    fn begin_unified_pre_speak_after_asr(
        &mut self,
        now_ms: u64,
        pre: crate::live_session::PreSpeakRouteTrigger,
        fallback_rms_db: f32,
        asr_tr: Option<LiveUserTranscript>,
        delta: &mut TurnDelta,
    ) {
        let (user_text, asr_ms, asr_audio_ms) = match asr_tr.as_ref() {
            Some(tr) => (tr.text.clone(), tr.asr_ms, tr.audio_ms),
            None => (String::new(), 0.0, 0),
        };
        let (est_audio_ms, mean_rms_db, just_barged_in) =
            self.take_turn_acoustic_snapshot(fallback_rms_db);
        let effective_audio_ms = if asr_audio_ms > 0 {
            asr_audio_ms
        } else {
            est_audio_ms
        };
        let h_t_dim = pre.onset_h_t.len();
        let h_t_l2_norm = round3(l2_norm_f32(&pre.onset_h_t));

        if is_empty_or_punctuation_only(&user_text) {
            let h_t_ref = (!pre.onset_h_t.is_empty()).then(|| {
                self.media_slab
                    .insert_f32(MediaKind::OnsetHiddenF32, pre.onset_h_t)
            });
            self.emit_audit_with_media(
                delta,
                now_ms,
                pre.turn_id,
                pre.turn_epoch,
                DuplexEvent::UnifiedRouteResolved {
                    turn_id: pre.turn_id,
                    turn_epoch: pre.turn_epoch,
                    chunk_index: pre.chunk_index,
                    user_text,
                    asr_ms,
                    raw_choice: "empty_asr_resume_listening".to_string(),
                    resolved_route: "resume_listening".to_string(),
                    context_state: None,
                    selected_tool: None,
                    escalate_foreground: false,
                    confidence: 1.0,
                    probabilities: BTreeMap::new(),
                    router_latency_ms: 0.0,
                    fallback_reason: None,
                    h_t_dim,
                    h_t_l2_norm,
                },
                h_t_ref,
            );
            return;
        }

        if let Some(ref tr) = asr_tr {
            self.emit_user_transcript(now_ms, tr, delta);
        }

        let route_id = self.next_route_id();
        let turn_epoch = TurnEpoch(pre.turn_epoch);
        self.pre_speak = Some(PreSpeakStage::UnifiedContext {
            route_id,
            trigger: pre,
            user_text,
            asr_ms,
            effective_audio_ms,
            mean_rms_db,
            just_barged_in,
            h_t_dim,
            h_t_l2_norm,
        });
        delta.effects.push(TurnEffect::Session(
            SessionAction::FetchConversationContext {
                purpose: ContextPurpose::UnifiedPreSpeakRoute {
                    route_id,
                    turn_epoch,
                },
                max_turns: 2,
            },
        ));
    }

    fn begin_post_tool_routing(
        &mut self,
        now_ms: u64,
        trigger: ForegroundToolTrigger,
        grace_started_at_ms: u64,
        filler_sent: bool,
        delta: &mut TurnDelta,
    ) {
        if self.config.tool_router_enabled {
            let route_id = self.next_route_id();
            let turn_epoch = TurnEpoch(trigger.turn_epoch);
            self.pre_speak = Some(PreSpeakStage::PostToolContext {
                route_id,
                trigger,
                grace_started_at_ms,
                filler_sent,
            });
            delta.effects.push(TurnEffect::Session(
                SessionAction::FetchConversationContext {
                    purpose: ContextPurpose::PostToolRoute {
                        route_id,
                        turn_epoch,
                    },
                    max_turns: 2,
                },
            ));
        } else if trigger.call.name == REQUEST_TOOL_TRIGGER_NAME
            || !builtin_tool_matches_user_intent(&trigger.call.name, &trigger.user_text)
        {
            self.suppress_tool_and_speak_direct(
                now_ms,
                trigger,
                "legacy_intent_guard".to_string(),
                delta,
            );
        } else {
            self.execute_tool_trigger(now_ms, trigger, delta);
        }
    }

    fn build_router_history_snippets(&self, ctx: &ConversationContextSnapshot) -> Vec<String> {
        let mut snippets = Vec::new();
        if let Some(summary) = ctx
            .session_summary
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            snippets.push(format!("Summary:{summary}"));
        }
        snippets.extend(format_recent_history_snippets_with_harness(
            &ctx.recent_entries,
            &self.harness,
        ));
        snippets
    }

    fn build_tool_catalog(&self) -> Vec<ToolCatalogEntry> {
        if !self.config.tools_enabled {
            return Vec::new();
        }
        self.tool_specs
            .values()
            .filter(|spec| self.config.acp_enabled || spec.name != DELEGATE_ACP_TOOL_NAME)
            .map(ToolCatalogEntry::from_spec)
            .collect()
    }

    fn handle_context_fetched(
        &mut self,
        now_ms: u64,
        purpose: ContextPurpose,
        snapshot: ConversationContextSnapshot,
        delta: &mut TurnDelta,
    ) {
        match purpose {
            ContextPurpose::UnifiedPreSpeakRoute {
                route_id,
                turn_epoch,
            } => {
                let Some(PreSpeakStage::UnifiedContext {
                    route_id: expected_id,
                    trigger,
                    user_text,
                    asr_ms,
                    effective_audio_ms,
                    mean_rms_db,
                    just_barged_in,
                    h_t_dim,
                    h_t_l2_norm,
                }) = self.pre_speak.take()
                else {
                    return;
                };
                if expected_id != route_id || turn_epoch != self.turn_epoch {
                    return;
                }
                let context = classify_conversation_context_with_harness(
                    &UserUtteranceSignals {
                        text: &user_text,
                        audio_ms: effective_audio_ms,
                        mean_rms_db,
                        just_barged_in,
                    },
                    &self.harness,
                );
                let mut recent_history = self.build_router_history_snippets(&snapshot);
                let mut augment = RouteContextAugment::default();
                self.policy.augment_route_context(
                    &RouteObservation {
                        turn_id: trigger.turn_id,
                        turn_epoch,
                        user_text: &user_text,
                        context,
                        just_barged_in,
                        recent_history: &recent_history,
                    },
                    &mut augment,
                );
                recent_history.extend(augment.into_snippets());

                let req = ToolRouteRequest {
                    user_text: user_text.clone(),
                    recent_history: recent_history.clone(),
                    candidate_tool: None,
                    catalog: self.build_tool_catalog(),
                    unified_mode: true,
                    allow_escalation: self.config.escalation_enabled,
                    allow_background_delegation: self.config.tools_enabled
                        && self.config.background_delegation_enabled,
                };
                self.jobs.pending_route = Some(PendingRouteJob::UnifiedPreSpeak {
                    route_id,
                    trigger,
                    user_text,
                    asr_ms,
                    context,
                    just_barged_in,
                    h_t_dim,
                    h_t_l2_norm,
                    recent_history,
                });
                if self.config.tool_router_enabled {
                    delta.effects.push(TurnEffect::Exec(ExecCommand::RouteTurn {
                        route_id,
                        turn_epoch,
                        req,
                    }));
                } else {
                    let disabled_decision = ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: false,
                        raw_choice: "disabled".to_string(),
                        confidence: 0.0,
                        probabilities: BTreeMap::new(),
                        latency_ms: 0.0,
                        fallback_reason: Some("router_disabled".to_string()),
                    };
                    self.handle_route_decided(
                        now_ms,
                        route_id,
                        turn_epoch,
                        disabled_decision,
                        delta,
                    );
                }
            }
            ContextPurpose::PostToolRoute {
                route_id,
                turn_epoch,
            } => {
                let Some(PreSpeakStage::PostToolContext {
                    route_id: expected_id,
                    trigger,
                    grace_started_at_ms,
                    filler_sent,
                }) = self.pre_speak.take()
                else {
                    return;
                };
                if expected_id != route_id || turn_epoch != self.turn_epoch {
                    return;
                }
                let mut recent_history = self.build_router_history_snippets(&snapshot);
                let mut augment = RouteContextAugment::default();
                self.policy.augment_route_context(
                    &RouteObservation {
                        turn_id: trigger.turn_id,
                        turn_epoch,
                        user_text: &trigger.user_text,
                        context: ConversationContext::Casual,
                        just_barged_in: self.last_turn_barged_in,
                        recent_history: &recent_history,
                    },
                    &mut augment,
                );
                recent_history.extend(augment.into_snippets());
                let req = ToolRouteRequest {
                    user_text: trigger.user_text.clone(),
                    recent_history,
                    candidate_tool: Some(trigger.call.name.clone()),
                    catalog: self.build_tool_catalog(),
                    ..ToolRouteRequest::default()
                };
                self.jobs.pending_route = Some(PendingRouteJob::PostTool {
                    route_id,
                    trigger,
                    grace_started_at_ms,
                    filler_sent,
                });
                delta.effects.push(TurnEffect::Exec(ExecCommand::RouteTurn {
                    route_id,
                    turn_epoch,
                    req,
                }));
            }
            ContextPurpose::JobExecution { job_id, turn_epoch } => {
                let Some(entry) = self.jobs.remove(&job_id) else {
                    return;
                };
                match entry.phase {
                    JobPhase::AwaitingContext(JobContextWait::Tier1ForegroundLoop {
                        turn_id,
                        turn_epoch: expected_epoch,
                        user_text,
                        context,
                        just_barged_in,
                        preferred_tool,
                        allow_tools,
                        allow_promotion,
                        started_at_ms,
                        filler_grace_at_ms,
                        first_clause_deadline_ms,
                        total_deadline_ms,
                        filler_sent,
                    }) => {
                        if expected_epoch != turn_epoch || turn_epoch != self.turn_epoch {
                            return;
                        }
                        let cap = self.mint_cap::<ExecStart>(now_ms);
                        let cap_id = cap.stamp().cap_id;
                        self.jobs.insert_entry(JobEntry {
                            job_id: job_id.clone(),
                            tier: ExecutionTier::Tier1ForegroundLoop,
                            turn_epoch: Some(turn_epoch),
                            observations: entry.observations,
                            artifacts: entry.artifacts,
                            phase: JobPhase::ForegroundLoop(ForegroundLoopJob {
                                cap_id,
                                turn_id,
                                turn_epoch,
                                user_text: user_text.clone(),
                                context,
                                just_barged_in,
                                started_at_ms,
                                filler_grace_at_ms,
                                first_clause_deadline_ms,
                                total_deadline_ms,
                                filler_sent,
                                onset_opened: false,
                                pushed_clauses: 0,
                                total_chars: 0,
                            }),
                        });
                        delta.effects.push(TurnEffect::Exec(ExecCommand::Start {
                            cap,
                            job_id,
                            spec: JobStartSpec::Tier1ForegroundLoop {
                                turn_id,
                                turn_epoch,
                                user_text,
                                context,
                                just_barged_in,
                                session_summary: snapshot.session_summary,
                                recent_entries: snapshot.recent_entries,
                                max_chars: self.config.escalation_max_chars,
                                preferred_tool,
                                allow_tools,
                                allow_promotion,
                            },
                        }));
                    }
                    JobPhase::AwaitingContext(JobContextWait::Tier2aDelegation {
                        call_id,
                        turn_id,
                        turn_epoch: orig_epoch,
                        tool_name,
                        side_effect,
                        goal,
                        user_text,
                        tool_call_xml,
                        arguments,
                    }) => {
                        let cap = self.mint_cap::<ExecStart>(now_ms);
                        let recent_entries = snapshot
                            .recent_entries
                            .into_iter()
                            .rev()
                            .take(MAX_BACKEND_HISTORY_TURNS)
                            .collect::<Vec<_>>()
                            .into_iter()
                            .rev()
                            .collect();
                        self.jobs.insert_entry(JobEntry {
                            job_id: job_id.clone(),
                            tier: ExecutionTier::Tier2aBuiltinBackground,
                            turn_epoch: None, // Background jobs are detached from foreground turn_epoch.
                            observations: entry.observations,
                            artifacts: entry.artifacts,
                            phase: JobPhase::BackgroundRunning(BackgroundJob {
                                call_id: Some(call_id.clone()),
                                tool_name: tool_name.clone(),
                                origin_turn_id: turn_id,
                                started_at_ms: now_ms,
                                promoted_from_tier: None,
                                promotion_reason: None,
                            }),
                        });
                        let _ = orig_epoch;
                        delta.effects.push(TurnEffect::Exec(ExecCommand::Start {
                            cap,
                            job_id,
                            spec: JobStartSpec::Tier2aBackground {
                                call_id,
                                tool_name,
                                is_builtin_delegation: true,
                                goal,
                                user_text,
                                tool_call_xml,
                                side_effect,
                                arguments,
                                session_summary: snapshot.session_summary,
                                recent_entries,
                                initial_observations: Vec::new(),
                                initial_artifacts: Vec::new(),
                            },
                        }));
                    }
                    other => {
                        self.jobs.insert_entry(JobEntry {
                            phase: other,
                            ..entry
                        });
                    }
                }
            }
        }
    }

    // ========================================================================
    // Unified Execution Runtime Event Handling (`ExecEvent`)
    // ========================================================================

    fn handle_exec_event(&mut self, now_ms: u64, event: ExecEvent, delta: &mut TurnDelta) {
        match event {
            ExecEvent::RouteDecided {
                route_id,
                turn_epoch,
                decision,
            } => {
                self.handle_route_decided(now_ms, route_id, turn_epoch, decision, delta);
            }
            ExecEvent::ForegroundToolFinished {
                receipt_stamp,
                job_id,
                call_id,
                result,
            } => {
                self.handle_tool_finished(now_ms, receipt_stamp, job_id, call_id, result, delta);
            }
            ExecEvent::ForegroundClause {
                stamp,
                job_id,
                clause,
            } => {
                self.handle_foreground_clause(now_ms, stamp, job_id, clause, delta);
            }
            ExecEvent::ForegroundParseError {
                stamp,
                job_id,
                detail_code,
            } => {
                self.handle_foreground_parse_error(now_ms, stamp, job_id, detail_code, delta);
            }
            ExecEvent::ForegroundDone {
                stamp,
                job_id,
                total_chars,
                truncated_at_limit,
            } => {
                self.handle_foreground_done(
                    now_ms,
                    stamp,
                    job_id,
                    total_chars,
                    truncated_at_limit,
                    delta,
                );
            }
            ExecEvent::ForegroundError {
                stamp,
                job_id,
                error,
            } => {
                self.handle_foreground_error(now_ms, stamp, job_id, error, delta);
            }
            ExecEvent::Promoted {
                job_id,
                from_turn_epoch: _,
                from_tier: _,
                target_tier,
                reason,
                observations,
                artifacts,
                transition_phrase,
            } => {
                self.handle_job_promoted(
                    now_ms,
                    job_id,
                    target_tier,
                    reason,
                    observations,
                    artifacts,
                    transition_phrase,
                    delta,
                );
            }
            ExecEvent::BackgroundSubmitted {
                receipt_stamp,
                job_id,
                call_id,
                tool_name,
                side_effect,
                user_text,
                tool_call_xml,
                result,
            } => {
                self.handle_delegation_submit_result(
                    now_ms,
                    receipt_stamp,
                    job_id,
                    call_id,
                    tool_name,
                    side_effect,
                    user_text,
                    tool_call_xml,
                    result,
                    delta,
                );
            }
            ExecEvent::BackgroundProgress {
                job_id,
                tool_name,
                summary,
                elapsed_ms,
            } => {
                delta.egress.push(TransportEgress::Control(
                    P1aServerMessage::BackgroundTaskEvent {
                        task_id: job_id.0,
                        tool_name,
                        status: AsyncTaskStatus::Running,
                        elapsed_ms: Some(elapsed_ms),
                        summary: Some(summary),
                        error: None,
                        queued_for_announcement: false,
                    },
                ));
            }
            ExecEvent::BackgroundCancelled {
                job_id,
                call_id,
                turn_epoch,
                user_text,
                tool_call_xml,
                cancelled_event,
            } => {
                self.handle_background_task_cancelled(
                    now_ms,
                    job_id,
                    call_id,
                    turn_epoch,
                    user_text,
                    tool_call_xml,
                    cancelled_event,
                    delta,
                );
            }
            ExecEvent::BackgroundSettled {
                job_id,
                tool_name,
                status,
                elapsed_ms,
                summary,
                error,
                announcement,
                reflector_retried: _,
                mismatch_kind,
                mismatch_detail,
            } => {
                self.handle_background_task_settled(
                    now_ms,
                    job_id,
                    tool_name,
                    status,
                    elapsed_ms,
                    summary,
                    error,
                    announcement,
                    mismatch_kind,
                    mismatch_detail,
                    delta,
                );
            }
            ExecEvent::PermissionRequested {
                request_id,
                job_id,
                turn_id,
                origin,
                tool_name,
                mode,
                side_effect,
                summary,
            } => {
                self.handle_runtime_permission_requested(
                    now_ms,
                    request_id,
                    job_id,
                    turn_id,
                    origin,
                    tool_name,
                    mode,
                    side_effect,
                    summary,
                    delta,
                );
            }
            ExecEvent::SummaryComputed {
                summary_epoch,
                up_to_seq,
                evicted_count,
                pending_tokens,
                result,
            } => {
                self.handle_summary_computed(
                    now_ms,
                    summary_epoch,
                    up_to_seq,
                    evicted_count,
                    pending_tokens,
                    result,
                    delta,
                );
            }
        }
    }

    fn handle_route_decided(
        &mut self,
        now_ms: u64,
        route_id: u64,
        turn_epoch: TurnEpoch,
        decision: ToolRouteDecision,
        delta: &mut TurnDelta,
    ) {
        if turn_epoch != self.turn_epoch {
            return;
        }

        match self.jobs.pending_route.take() {
            Some(PendingRouteJob::UnifiedPreSpeak {
                route_id: expected_id,
                trigger,
                user_text,
                asr_ms,
                context,
                just_barged_in,
                h_t_dim,
                h_t_l2_norm,
                recent_history: _,
            }) if expected_id == route_id => {
                let target = decision.unified_target();
                let resolved_route = match &target {
                    UnifiedRouteTarget::FrontDirect => "front_direct".to_string(),
                    UnifiedRouteTarget::EscalateForeground => "escalate_foreground".to_string(),
                    UnifiedRouteTarget::Tool(name) => format!("tool:{name}"),
                };
                let h_t_ref = (!trigger.onset_h_t.is_empty()).then(|| {
                    self.media_slab
                        .insert_f32(MediaKind::OnsetHiddenF32, trigger.onset_h_t)
                });
                self.emit_audit_with_media(
                    delta,
                    now_ms,
                    trigger.turn_id,
                    turn_epoch.0,
                    DuplexEvent::UnifiedRouteResolved {
                        turn_id: trigger.turn_id,
                        turn_epoch: turn_epoch.0,
                        chunk_index: trigger.chunk_index,
                        user_text: user_text.clone(),
                        asr_ms,
                        raw_choice: decision.raw_choice.clone(),
                        resolved_route: resolved_route.clone(),
                        context_state: Some(context.as_str().to_string()),
                        selected_tool: decision.selected_tool.clone(),
                        escalate_foreground: decision.escalate_foreground,
                        confidence: decision.confidence,
                        probabilities: decision.probabilities.clone(),
                        router_latency_ms: decision.latency_ms,
                        fallback_reason: decision.fallback_reason.clone(),
                        h_t_dim,
                        h_t_l2_norm,
                    },
                    h_t_ref,
                );
                self.policy
                    .on_transition(&TurnTransitionEvent::RouteResolved {
                        turn_id: trigger.turn_id,
                        turn_epoch,
                        resolved_route: &resolved_route,
                        context,
                    });

                if let Some(detail_code) = classify_tool_router_interface_mismatch(&decision) {
                    self.emit_audit(
                        delta,
                        now_ms,
                        trigger.turn_id,
                        turn_epoch.0,
                        DuplexEvent::InterfaceMismatch {
                            turn_id: trigger.turn_id,
                            turn_epoch: turn_epoch.0,
                            mismatch_kind: InterfaceMismatchKind::ToolRouterParseError,
                            detail_code: detail_code.to_string(),
                        },
                    );
                }

                match target {
                    UnifiedRouteTarget::EscalateForeground if self.config.escalation_enabled => {
                        self.start_tier1_foreground_loop(
                            now_ms,
                            trigger.turn_id,
                            turn_epoch,
                            user_text,
                            context,
                            just_barged_in,
                            None,
                            self.config.tools_enabled,
                            delta,
                        );
                    }
                    UnifiedRouteTarget::Tool(selected_name)
                        if self.config.tools_enabled
                            && self.tool_specs.contains_key(&selected_name) =>
                    {
                        let call_id = format!("tc-{}-{}", turn_epoch.0, trigger.turn_id);
                        self.prepare_routed_tool_call(
                            now_ms,
                            trigger.turn_id,
                            turn_epoch,
                            call_id,
                            &selected_name,
                            user_text,
                            context,
                            just_barged_in,
                            delta,
                        );
                    }
                    UnifiedRouteTarget::Tool(_) if self.config.tools_enabled => {
                        self.emit_audit(
                            delta,
                            now_ms,
                            trigger.turn_id,
                            turn_epoch.0,
                            DuplexEvent::InterfaceMismatch {
                                turn_id: trigger.turn_id,
                                turn_epoch: turn_epoch.0,
                                mismatch_kind: InterfaceMismatchKind::UnknownToolName,
                                detail_code: "routed_tool_unregistered".to_string(),
                            },
                        );
                        self.direct_speak_in_flight = true;
                        let cap = self.mint_cap::<SpeakCommit>(now_ms);
                        delta.effects.push(TurnEffect::Session(
                            SessionAction::SpeakDirectFallback { cap, user_text },
                        ));
                    }
                    UnifiedRouteTarget::FrontDirect
                    | UnifiedRouteTarget::EscalateForeground
                    | UnifiedRouteTarget::Tool(_) => {
                        self.direct_speak_in_flight = true;
                        let cap = self.mint_cap::<SpeakCommit>(now_ms);
                        delta.effects.push(TurnEffect::Session(
                            SessionAction::SpeakDirectFallback { cap, user_text },
                        ));
                    }
                }
            }
            Some(PendingRouteJob::PostTool {
                route_id: expected_id,
                trigger,
                ..
            }) if expected_id == route_id => {
                let routing_mode = self.config.tool_routing_mode;
                self.emit_audit(
                    delta,
                    now_ms,
                    trigger.turn_id,
                    turn_epoch.0,
                    DuplexEvent::ToolRouteEvaluated {
                        call_id: trigger.call_id.clone(),
                        routing_mode: routing_mode_str(routing_mode).to_string(),
                        candidate_tool: trigger.call.name.clone(),
                        selected_tool: decision.selected_tool.clone(),
                        raw_choice: decision.raw_choice.clone(),
                        confidence: decision.confidence,
                        probabilities: decision.probabilities.clone(),
                        latency_ms: decision.latency_ms,
                        fallback_reason: decision.fallback_reason.clone(),
                        user_text: trigger.user_text.clone(),
                    },
                );
                if let Some(detail_code) = classify_tool_router_interface_mismatch(&decision) {
                    self.emit_audit(
                        delta,
                        now_ms,
                        trigger.turn_id,
                        turn_epoch.0,
                        DuplexEvent::InterfaceMismatch {
                            turn_id: trigger.turn_id,
                            turn_epoch: turn_epoch.0,
                            mismatch_kind: InterfaceMismatchKind::ToolRouterParseError,
                            detail_code: detail_code.to_string(),
                        },
                    );
                }

                if let Some(selected_name) = decision.selected_tool {
                    if selected_name != trigger.call.name {
                        if self.tool_specs.contains_key(&selected_name) {
                            self.prepare_routed_tool_call(
                                now_ms,
                                trigger.turn_id,
                                turn_epoch,
                                trigger.call_id,
                                &selected_name,
                                trigger.user_text,
                                ConversationContext::Casual,
                                self.last_turn_barged_in,
                                delta,
                            );
                            return;
                        }
                        self.emit_audit(
                            delta,
                            now_ms,
                            trigger.turn_id,
                            turn_epoch.0,
                            DuplexEvent::InterfaceMismatch {
                                turn_id: trigger.turn_id,
                                turn_epoch: turn_epoch.0,
                                mismatch_kind: InterfaceMismatchKind::UnknownToolName,
                                detail_code: "routed_tool_unregistered".to_string(),
                            },
                        );
                    }
                    self.execute_tool_trigger(now_ms, trigger, delta);
                } else if decision.is_fail_open()
                    && routing_mode == ToolRoutingMode::PostArbitrate
                    && trigger.call.name != REQUEST_TOOL_TRIGGER_NAME
                {
                    if !builtin_tool_matches_user_intent(&trigger.call.name, &trigger.user_text) {
                        self.suppress_tool_and_speak_direct(
                            now_ms,
                            trigger,
                            "fail_open_legacy_guard".to_string(),
                            delta,
                        );
                    } else {
                        self.execute_tool_trigger(now_ms, trigger, delta);
                    }
                } else {
                    let reason = decision
                        .fallback_reason
                        .unwrap_or_else(|| "tool_router_none".to_string());
                    self.suppress_tool_and_speak_direct(now_ms, trigger, reason, delta);
                }
            }
            other => {
                self.jobs.pending_route = other;
            }
        }
    }

    fn suppress_tool_and_speak_direct(
        &mut self,
        now_ms: u64,
        trigger: ForegroundToolTrigger,
        reason: String,
        delta: &mut TurnDelta,
    ) {
        self.emit_audit(
            delta,
            now_ms,
            trigger.turn_id,
            trigger.turn_epoch,
            DuplexEvent::ToolCallSuppressed {
                call_id: trigger.call_id,
                tool_name: trigger.call.name,
                turn_epoch: trigger.turn_epoch,
                reason,
                user_text: trigger.user_text.clone(),
            },
        );
        self.direct_speak_in_flight = true;
        let cap = self.mint_cap::<SpeakCommit>(now_ms);
        delta
            .effects
            .push(TurnEffect::Session(SessionAction::SpeakDirectFallback {
                cap,
                user_text: trigger.user_text,
            }));
    }

    /// Routes a tool selected by the `Tool router` WITHOUT ever invoking retired 2B complex-arg
    /// extraction (`ADR-0025`):
    /// - `delegate_background` → Tier 2A background delegation;
    /// - 0/1-slot local deterministic micro-commands (`cancel_background_task`, `get_current_time`,
    ///   or any tool without required arguments) → Tier 0 local immediate execution;
    /// - Multi-argument tools → Tier 1 foreground fast-tool loop (with native OpenAI `tools`) when
    ///   enabled, or Tier 2A background delegation fallback!
    #[allow(clippy::too_many_arguments)]
    fn prepare_routed_tool_call(
        &mut self,
        now_ms: u64,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        call_id: String,
        selected_name: &str,
        user_text: String,
        context: ConversationContext,
        just_barged_in: bool,
        delta: &mut TurnDelta,
    ) {
        if selected_name == DELEGATE_BACKGROUND_TOOL_NAME || selected_name == DELEGATE_ACP_TOOL_NAME
        {
            let mut args = BTreeMap::new();
            args.insert("goal".to_string(), user_text.clone());
            let call = ParsedToolCall {
                raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
                name: selected_name.to_string(),
                arguments: args,
            };
            self.execute_tool_trigger(
                now_ms,
                ForegroundToolTrigger {
                    call_id,
                    turn_epoch: turn_epoch.0,
                    turn_id,
                    user_text,
                    call,
                },
                delta,
            );
            return;
        }
        let spec_opt = self.tool_specs.get(selected_name).cloned();
        if selected_name == CANCEL_BACKGROUND_TASK_TOOL_NAME
            || spec_opt
                .as_ref()
                .is_none_or(|spec| !tool_spec_requires_arguments(spec))
        {
            let args = BTreeMap::new();
            let call = ParsedToolCall {
                raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
                name: selected_name.to_string(),
                arguments: args,
            };
            self.execute_tool_trigger(
                now_ms,
                ForegroundToolTrigger {
                    call_id,
                    turn_epoch: turn_epoch.0,
                    turn_id,
                    user_text,
                    call,
                },
                delta,
            );
            return;
        }

        // Multi-argument routed tool: retired 2B arg extraction -> Tier 1 fast-tool loop (or Tier 2A).
        if self.config.escalation_enabled {
            self.start_tier1_foreground_loop(
                now_ms,
                turn_id,
                turn_epoch,
                user_text,
                context,
                just_barged_in,
                Some(selected_name.to_string()),
                true,
                delta,
            );
        } else if self.config.background_delegation_enabled {
            let mut args = BTreeMap::new();
            args.insert("goal".to_string(), user_text.clone());
            let call = ParsedToolCall {
                raw_xml: format_lfm3_tool_call_xml(DELEGATE_BACKGROUND_TOOL_NAME, &args),
                name: DELEGATE_BACKGROUND_TOOL_NAME.to_string(),
                arguments: args,
            };
            let spec = self
                .tool_specs
                .get(DELEGATE_BACKGROUND_TOOL_NAME)
                .cloned()
                .unwrap_or_else(|| ToolSpec {
                    name: DELEGATE_BACKGROUND_TOOL_NAME.to_string(),
                    description: String::new(),
                    parameters_schema: serde_json::json!({"type": "object"}),
                    side_effect: ToolSideEffect::ReadOnly,
                    mode: ToolExecMode::Background,
                });
            self.dispatch_approved_tool(
                now_ms, call_id, turn_id, turn_epoch, user_text, call, spec, None, delta,
            );
        } else {
            self.direct_speak_in_flight = true;
            let cap = self.mint_cap::<SpeakCommit>(now_ms);
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::SpeakDirectFallback {
                    cap,
                    user_text,
                }));
        }
    }

    // ========================================================================
    // Unified Side-Effect Gate, Tier 0 Local Tool Dispatch & Tier 2A/2B Launch
    // ========================================================================

    fn execute_tool_trigger(
        &mut self,
        now_ms: u64,
        trigger: ForegroundToolTrigger,
        delta: &mut TurnDelta,
    ) {
        let Some(spec) = self.tool_specs.get(&trigger.call.name).cloned() else {
            self.emit_audit(
                delta,
                now_ms,
                trigger.turn_id,
                trigger.turn_epoch,
                DuplexEvent::InterfaceMismatch {
                    turn_id: trigger.turn_id,
                    turn_epoch: trigger.turn_epoch,
                    mismatch_kind: InterfaceMismatchKind::UnknownToolName,
                    detail_code: "unregistered_tool".to_string(),
                },
            );
            let err_text = format!("unknown tool: {}", trigger.call.name);
            delta
                .egress
                .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                    call_id: trigger.call_id.clone(),
                    tool_name: trigger.call.name.clone(),
                    mode: ToolExecMode::Foreground,
                    side_effect: ToolSideEffect::ReadOnly,
                    status: AsyncTaskStatus::Failed,
                    turn_epoch: Some(trigger.turn_epoch),
                    task_id: None,
                    elapsed_ms: Some(0),
                    summary: None,
                    error: Some(err_text.clone()),
                    awaiting_confirmation: false,
                }));
            let cap = self.mint_cap::<SpeakCommit>(now_ms);
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::InjectToolAndSpeak {
                    cap,
                    call_id: trigger.call_id,
                    user_text: trigger.user_text,
                    tool_call_xml: trigger.call.raw_xml,
                    response_text: format!(r#"{{"error":"{err_text}"}}"#),
                }));
            return;
        };

        if let Err(arg_err) = validate_tool_call_arguments(&spec, &trigger.call.arguments) {
            self.emit_audit(
                delta,
                now_ms,
                trigger.turn_id,
                trigger.turn_epoch,
                DuplexEvent::InterfaceMismatch {
                    turn_id: trigger.turn_id,
                    turn_epoch: trigger.turn_epoch,
                    mismatch_kind: InterfaceMismatchKind::ToolArgSchemaMismatch,
                    detail_code: arg_err.detail_code().to_string(),
                },
            );
        }

        match spec.side_effect {
            ToolSideEffect::ReadOnly => {
                self.dispatch_approved_tool(
                    now_ms,
                    trigger.call_id,
                    trigger.turn_id,
                    TurnEpoch(trigger.turn_epoch),
                    trigger.user_text,
                    trigger.call,
                    spec,
                    None,
                    delta,
                );
            }
            ToolSideEffect::Mutating => {
                let job_id = self.jobs.allocate_job_id();
                let summary = trigger.call.concise_summary();
                let expires_at_ms = now_ms.saturating_add(self.config.confirmation_timeout_ms);
                self.jobs.side_effect_gate.park(PendingPermission {
                    request_id: trigger.call_id.clone(),
                    job_id,
                    scope: PermissionScope::ForegroundTurn(TurnEpoch(trigger.turn_epoch)),
                    origin: PermissionOrigin::Tier0Local,
                    turn_id: trigger.turn_id,
                    tool_name: spec.name.clone(),
                    mode: spec.mode,
                    side_effect: spec.side_effect,
                    summary: summary.clone(),
                    payload: PendingPermissionPayload::LocalTool {
                        user_text: trigger.user_text,
                        tool_spec: spec.clone(),
                        call: trigger.call,
                    },
                    created_at_ms: now_ms,
                    expires_at_ms,
                });
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                        call_id: trigger.call_id.clone(),
                        tool_name: spec.name.clone(),
                        mode: spec.mode,
                        side_effect: spec.side_effect,
                        status: AsyncTaskStatus::AwaitingConfirmation,
                        turn_epoch: Some(trigger.turn_epoch),
                        task_id: None,
                        elapsed_ms: Some(0),
                        summary: Some(summary.clone()),
                        error: None,
                        awaiting_confirmation: true,
                    }));
                self.emit_audit(
                    delta,
                    now_ms,
                    trigger.turn_id,
                    trigger.turn_epoch,
                    DuplexEvent::ToolCallAwaitingConfirmation {
                        call_id: trigger.call_id,
                        tool_name: spec.name,
                        mode: spec.mode,
                        side_effect: spec.side_effect,
                        turn_epoch: trigger.turn_epoch,
                        summary,
                    },
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_runtime_permission_requested(
        &mut self,
        now_ms: u64,
        request_id: String,
        job_id: JobId,
        turn_id: u64,
        origin: PermissionOrigin,
        tool_name: String,
        mode: ToolExecMode,
        side_effect: ToolSideEffect,
        summary: String,
        delta: &mut TurnDelta,
    ) {
        let expires_at_ms = now_ms.saturating_add(self.config.confirmation_timeout_ms);
        self.jobs.side_effect_gate.park(PendingPermission {
            request_id: request_id.clone(),
            job_id: job_id.clone(),
            scope: PermissionScope::BackgroundJob(job_id.clone()),
            origin,
            turn_id,
            tool_name: tool_name.clone(),
            mode,
            side_effect,
            summary: summary.clone(),
            payload: PendingPermissionPayload::RuntimeBrokered {
                job_id: job_id.clone(),
            },
            created_at_ms: now_ms,
            expires_at_ms,
        });
        delta
            .egress
            .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                call_id: request_id.clone(),
                tool_name: tool_name.clone(),
                mode,
                side_effect,
                status: AsyncTaskStatus::AwaitingConfirmation,
                turn_epoch: None,
                task_id: Some(job_id.0),
                elapsed_ms: Some(0),
                summary: Some(summary.clone()),
                error: None,
                awaiting_confirmation: true,
            }));
        self.emit_audit(
            delta,
            now_ms,
            turn_id,
            self.turn_epoch.0,
            DuplexEvent::ToolCallAwaitingConfirmation {
                call_id: request_id,
                tool_name,
                mode,
                side_effect,
                turn_epoch: self.turn_epoch.0,
                summary,
            },
        );
    }

    fn emit_permission_timeout(
        &mut self,
        now_ms: u64,
        pending: PendingPermission,
        delta: &mut TurnDelta,
    ) {
        let elapsed_ms = now_ms.saturating_sub(pending.created_at_ms);
        let turn_epoch_u64 = pending
            .foreground_epoch()
            .map_or(self.turn_epoch.0, |e| e.0);
        let task_id_opt = match &pending.scope {
            PermissionScope::BackgroundJob(jid) => Some(jid.0.clone()),
            PermissionScope::ForegroundTurn(_) => None,
        };
        delta
            .egress
            .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                call_id: pending.request_id.clone(),
                tool_name: pending.tool_name.clone(),
                mode: pending.mode,
                side_effect: pending.side_effect,
                status: AsyncTaskStatus::TimedOut,
                turn_epoch: pending.foreground_epoch().map(|e| e.0),
                task_id: task_id_opt,
                elapsed_ms: Some(elapsed_ms),
                summary: Some(CANCELLED_TIMEOUT_TOOL_RESPONSE.to_string()),
                error: Some("confirmation_timeout".to_string()),
                awaiting_confirmation: false,
            }));
        self.emit_audit(
            delta,
            now_ms,
            pending.turn_id,
            turn_epoch_u64,
            DuplexEvent::ToolConfirmationResolved {
                call_id: pending.request_id.clone(),
                tool_name: pending.tool_name.clone(),
                turn_epoch: turn_epoch_u64,
                outcome: ConfirmationOutcome::TimedOut,
            },
        );
        self.emit_audit(
            delta,
            now_ms,
            pending.turn_id,
            turn_epoch_u64,
            DuplexEvent::ToolCallCancelled {
                call_id: pending.request_id.clone(),
                tool_name: pending.tool_name.clone(),
                turn_epoch: turn_epoch_u64,
                reason: "confirmation_timeout".to_string(),
            },
        );
        let fg_epoch = pending.foreground_epoch();
        match pending.payload {
            PendingPermissionPayload::LocalTool {
                user_text, call, ..
            } => {
                let ep = fg_epoch.unwrap_or(self.turn_epoch);
                self.record_g1_cancelled(
                    delta,
                    pending.request_id,
                    ep,
                    user_text,
                    call.raw_xml,
                    CANCELLED_TIMEOUT_TOOL_RESPONSE,
                );
            }
            PendingPermissionPayload::RuntimeBrokered { job_id } => {
                let cap = self.mint_cap::<PermissionCommit>(now_ms);
                delta
                    .effects
                    .push(TurnEffect::Exec(ExecCommand::ResolvePermission {
                        cap,
                        request_id: pending.request_id,
                        job_id,
                        approved: false,
                        reason: "confirmation_timeout".to_string(),
                    }));
            }
        }
    }

    fn resolve_cancelled_broker_permissions(
        &mut self,
        now_ms: u64,
        cancelled: Vec<PendingPermission>,
        reason: &str,
        delta: &mut TurnDelta,
    ) {
        for pending in cancelled {
            if let PendingPermissionPayload::RuntimeBrokered { job_id } = pending.payload {
                let elapsed_ms = now_ms.saturating_sub(pending.created_at_ms);
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                        call_id: pending.request_id.clone(),
                        tool_name: pending.tool_name.clone(),
                        mode: pending.mode,
                        side_effect: pending.side_effect,
                        status: AsyncTaskStatus::Cancelled,
                        turn_epoch: None,
                        task_id: Some(job_id.0.clone()),
                        elapsed_ms: Some(elapsed_ms),
                        summary: Some("任务已取消，待确认操作已作废".to_string()),
                        error: None,
                        awaiting_confirmation: false,
                    }));
                let cap = self.mint_cap::<PermissionCommit>(now_ms);
                delta
                    .effects
                    .push(TurnEffect::Exec(ExecCommand::ResolvePermission {
                        cap,
                        request_id: pending.request_id,
                        job_id,
                        approved: false,
                        reason: reason.to_string(),
                    }));
            }
        }
    }

    fn handle_confirm_tool(
        &mut self,
        now_ms: u64,
        call_id: &str,
        approved: bool,
        delta: &mut TurnDelta,
    ) {
        match self
            .jobs
            .side_effect_gate
            .resolve(call_id, approved, now_ms)
        {
            PermissionResolution::Approved(pending) => {
                let elapsed_ms = now_ms.saturating_sub(pending.created_at_ms);
                let fg_epoch = pending.foreground_epoch();
                match pending.payload {
                    PendingPermissionPayload::LocalTool {
                        user_text,
                        tool_spec,
                        call,
                    } => {
                        let pending_epoch = fg_epoch.unwrap_or(self.turn_epoch);
                        if pending_epoch != self.turn_epoch {
                            self.emit_audit(
                                delta,
                                now_ms,
                                pending.turn_id,
                                self.turn_epoch.0,
                                DuplexEvent::ToolConfirmationResolved {
                                    call_id: pending.request_id.clone(),
                                    tool_name: tool_spec.name.clone(),
                                    turn_epoch: pending_epoch.0,
                                    outcome: ConfirmationOutcome::StaleEpoch,
                                },
                            );
                            self.emit_audit(
                                delta,
                                now_ms,
                                pending.turn_id,
                                self.turn_epoch.0,
                                DuplexEvent::ToolCallCancelled {
                                    call_id: pending.request_id.clone(),
                                    tool_name: tool_spec.name.clone(),
                                    turn_epoch: pending_epoch.0,
                                    reason: "stale_turn_epoch".to_string(),
                                },
                            );
                            self.record_g1_cancelled(
                                delta,
                                pending.request_id.clone(),
                                pending_epoch,
                                user_text,
                                call.raw_xml,
                                CANCELLED_BARGE_IN_TOOL_RESPONSE,
                            );
                            delta.egress.push(TransportEgress::Control(
                                P1aServerMessage::ToolCallEvent {
                                    call_id: pending.request_id,
                                    tool_name: tool_spec.name,
                                    mode: tool_spec.mode,
                                    side_effect: tool_spec.side_effect,
                                    status: AsyncTaskStatus::Cancelled,
                                    turn_epoch: Some(pending_epoch.0),
                                    task_id: None,
                                    elapsed_ms: Some(elapsed_ms),
                                    summary: Some(
                                        "confirmation arrived after turn epoch changed".into(),
                                    ),
                                    error: None,
                                    awaiting_confirmation: false,
                                },
                            ));
                            return;
                        }
                        if !self.tool_specs.contains_key(&tool_spec.name) {
                            self.emit_audit(
                                delta,
                                now_ms,
                                pending.turn_id,
                                pending_epoch.0,
                                DuplexEvent::InterfaceMismatch {
                                    turn_id: pending.turn_id,
                                    turn_epoch: pending_epoch.0,
                                    mismatch_kind: InterfaceMismatchKind::UnknownToolName,
                                    detail_code: "confirmed_tool_unregistered".to_string(),
                                },
                            );
                            self.emit_audit(
                                delta,
                                now_ms,
                                pending.turn_id,
                                pending_epoch.0,
                                DuplexEvent::ToolCallCancelled {
                                    call_id: pending.request_id.clone(),
                                    tool_name: tool_spec.name.clone(),
                                    turn_epoch: pending_epoch.0,
                                    reason: "confirmed_tool_unregistered".to_string(),
                                },
                            );
                            delta
                                .egress
                                .push(TransportEgress::Control(P1aServerMessage::error(format!(
                                    "confirmed tool {:?} is no longer registered",
                                    tool_spec.name
                                ))));
                            return;
                        }
                        self.emit_audit(
                            delta,
                            now_ms,
                            pending.turn_id,
                            pending_epoch.0,
                            DuplexEvent::ToolConfirmationResolved {
                                call_id: pending.request_id.clone(),
                                tool_name: tool_spec.name.clone(),
                                turn_epoch: pending_epoch.0,
                                outcome: ConfirmationOutcome::Approved,
                            },
                        );
                        self.dispatch_approved_tool(
                            now_ms,
                            pending.request_id,
                            pending.turn_id,
                            pending_epoch,
                            user_text,
                            call,
                            tool_spec,
                            Some(pending.job_id),
                            delta,
                        );
                    }
                    PendingPermissionPayload::RuntimeBrokered { job_id } => {
                        // BackgroundJob-scoped Tier 2A/2B permission: immune to foreground turn_epoch!
                        let cap = self.mint_cap::<PermissionCommit>(now_ms);
                        self.emit_audit(
                            delta,
                            now_ms,
                            pending.turn_id,
                            self.turn_epoch.0,
                            DuplexEvent::ToolConfirmationResolved {
                                call_id: pending.request_id.clone(),
                                tool_name: pending.tool_name.clone(),
                                turn_epoch: self.turn_epoch.0,
                                outcome: ConfirmationOutcome::Approved,
                            },
                        );
                        delta.egress.push(TransportEgress::Control(
                            P1aServerMessage::ToolCallEvent {
                                call_id: pending.request_id.clone(),
                                tool_name: pending.tool_name.clone(),
                                mode: pending.mode,
                                side_effect: pending.side_effect,
                                status: AsyncTaskStatus::Running,
                                turn_epoch: None,
                                task_id: Some(job_id.0.clone()),
                                elapsed_ms: Some(elapsed_ms),
                                summary: Some(pending.summary),
                                error: None,
                                awaiting_confirmation: false,
                            },
                        ));
                        delta
                            .effects
                            .push(TurnEffect::Exec(ExecCommand::ResolvePermission {
                                cap,
                                request_id: pending.request_id,
                                job_id,
                                approved: true,
                                reason: "user_approved".to_string(),
                            }));
                    }
                }
            }
            PermissionResolution::Rejected {
                pending,
                cancelled_response,
            } => {
                let elapsed_ms = now_ms.saturating_sub(pending.created_at_ms);
                let turn_epoch_u64 = pending
                    .foreground_epoch()
                    .map_or(self.turn_epoch.0, |e| e.0);
                let task_id_opt = match &pending.scope {
                    PermissionScope::BackgroundJob(jid) => Some(jid.0.clone()),
                    PermissionScope::ForegroundTurn(_) => None,
                };
                self.emit_audit(
                    delta,
                    now_ms,
                    pending.turn_id,
                    turn_epoch_u64,
                    DuplexEvent::ToolConfirmationResolved {
                        call_id: pending.request_id.clone(),
                        tool_name: pending.tool_name.clone(),
                        turn_epoch: turn_epoch_u64,
                        outcome: ConfirmationOutcome::Rejected,
                    },
                );
                self.emit_audit(
                    delta,
                    now_ms,
                    pending.turn_id,
                    turn_epoch_u64,
                    DuplexEvent::ToolCallCancelled {
                        call_id: pending.request_id.clone(),
                        tool_name: pending.tool_name.clone(),
                        turn_epoch: turn_epoch_u64,
                        reason: "user_rejected".to_string(),
                    },
                );
                let fg_epoch = pending.foreground_epoch();
                match pending.payload {
                    PendingPermissionPayload::LocalTool {
                        user_text, call, ..
                    } => {
                        let ep = fg_epoch.unwrap_or(self.turn_epoch);
                        self.record_g1_cancelled(
                            delta,
                            pending.request_id.clone(),
                            ep,
                            user_text,
                            call.raw_xml,
                            cancelled_response,
                        );
                    }
                    PendingPermissionPayload::RuntimeBrokered { job_id } => {
                        let cap = self.mint_cap::<PermissionCommit>(now_ms);
                        delta
                            .effects
                            .push(TurnEffect::Exec(ExecCommand::ResolvePermission {
                                cap,
                                request_id: pending.request_id.clone(),
                                job_id,
                                approved: false,
                                reason: "user_rejected".to_string(),
                            }));
                    }
                }
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                        call_id: pending.request_id,
                        tool_name: pending.tool_name,
                        mode: pending.mode,
                        side_effect: pending.side_effect,
                        status: AsyncTaskStatus::Cancelled,
                        turn_epoch: fg_epoch.map(|e| e.0),
                        task_id: task_id_opt,
                        elapsed_ms: Some(elapsed_ms),
                        summary: Some(cancelled_response.to_string()),
                        error: None,
                        awaiting_confirmation: false,
                    }));
            }
            PermissionResolution::TimedOut { pending, .. } => {
                self.emit_permission_timeout(now_ms, pending, delta);
            }
            PermissionResolution::AlreadyConsumed => {
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    self.turn_epoch.0,
                    DuplexEvent::InterfaceMismatch {
                        turn_id: self.last_turn_id,
                        turn_epoch: self.turn_epoch.0,
                        mismatch_kind: InterfaceMismatchKind::SideEffectGateViolation,
                        detail_code: "permission_already_consumed".to_string(),
                    },
                );
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    self.turn_epoch.0,
                    DuplexEvent::ToolConfirmationResolved {
                        call_id: call_id.to_string(),
                        tool_name: String::new(),
                        turn_epoch: self.turn_epoch.0,
                        outcome: ConfirmationOutcome::AlreadyConsumed,
                    },
                );
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::error(format!(
                        "tool confirmation {call_id} already consumed"
                    ))));
            }
            PermissionResolution::NotFound => {
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    self.turn_epoch.0,
                    DuplexEvent::ToolConfirmationResolved {
                        call_id: call_id.to_string(),
                        tool_name: String::new(),
                        turn_epoch: self.turn_epoch.0,
                        outcome: ConfirmationOutcome::NotFound,
                    },
                );
                delta
                    .egress
                    .push(TransportEgress::Control(default_confirm_tool_ack(
                        call_id.to_string(),
                        approved,
                    )));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_approved_tool(
        &mut self,
        now_ms: u64,
        call_id: String,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        user_text: String,
        call: ParsedToolCall,
        spec: ToolSpec,
        existing_job_id: Option<JobId>,
        delta: &mut TurnDelta,
    ) {
        if call.name == CANCEL_BACKGROUND_TASK_TOOL_NAME {
            let target_id = call
                .arguments
                .get("task_id")
                .map(String::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(JobId::from);
            if let Some(ref jid) = target_id {
                let cancelled_perms = self.jobs.mark_background_cancelled(jid);
                self.resolve_cancelled_broker_permissions(
                    now_ms,
                    cancelled_perms,
                    "tool_cancel_task",
                    delta,
                );
            }
            delta.effects.push(TurnEffect::Exec(ExecCommand::Cancel {
                job_id: target_id,
                call_id: Some(call_id),
                turn_epoch,
                user_text: Some(user_text),
                tool_call_xml: Some(call.raw_xml),
                reason: "tool_cancel_background_task".to_string(),
            }));
            return;
        }

        if call.name == DELEGATE_ACP_TOOL_NAME {
            let goal = extract_delegation_goal(&call.arguments, &user_text);
            let job_id = existing_job_id.unwrap_or_else(|| self.jobs.allocate_job_id());
            let cap = self.mint_cap::<ExecStart>(now_ms);
            self.jobs.insert_entry(JobEntry {
                job_id: job_id.clone(),
                tier: ExecutionTier::Tier2bAcpBackground,
                turn_epoch: None,
                observations: Vec::new(),
                artifacts: Vec::new(),
                phase: JobPhase::BackgroundRunning(BackgroundJob {
                    call_id: Some(call_id.clone()),
                    tool_name: spec.name,
                    origin_turn_id: turn_id,
                    started_at_ms: now_ms,
                    promoted_from_tier: None,
                    promotion_reason: None,
                }),
            });
            delta.effects.push(TurnEffect::Exec(ExecCommand::Start {
                cap,
                job_id,
                spec: JobStartSpec::Tier2bAcp {
                    call_id,
                    goal,
                    user_text,
                    initial_observations: Vec::new(),
                    initial_artifacts: Vec::new(),
                },
            }));
            return;
        }

        if call.name == DELEGATE_BACKGROUND_TOOL_NAME || spec.mode == ToolExecMode::Background {
            let job_id = existing_job_id.unwrap_or_else(|| self.jobs.allocate_job_id());
            if call.name == DELEGATE_BACKGROUND_TOOL_NAME {
                let goal = extract_delegation_goal(&call.arguments, &user_text);
                self.jobs.insert_entry(JobEntry {
                    job_id: job_id.clone(),
                    tier: ExecutionTier::Tier2aBuiltinBackground,
                    turn_epoch: None,
                    observations: Vec::new(),
                    artifacts: Vec::new(),
                    phase: JobPhase::AwaitingContext(JobContextWait::Tier2aDelegation {
                        call_id,
                        turn_id,
                        turn_epoch,
                        tool_name: spec.name,
                        side_effect: spec.side_effect,
                        goal,
                        user_text,
                        tool_call_xml: call.raw_xml,
                        arguments: call.arguments,
                    }),
                });
                delta.effects.push(TurnEffect::Session(
                    SessionAction::FetchConversationContext {
                        purpose: ContextPurpose::JobExecution { job_id, turn_epoch },
                        max_turns: MAX_BACKEND_HISTORY_TURNS,
                    },
                ));
            } else {
                let cap = self.mint_cap::<ExecStart>(now_ms);
                self.jobs.insert_entry(JobEntry {
                    job_id: job_id.clone(),
                    tier: ExecutionTier::Tier2aBuiltinBackground,
                    turn_epoch: None,
                    observations: Vec::new(),
                    artifacts: Vec::new(),
                    phase: JobPhase::BackgroundRunning(BackgroundJob {
                        call_id: Some(call_id.clone()),
                        tool_name: spec.name.clone(),
                        origin_turn_id: turn_id,
                        started_at_ms: now_ms,
                        promoted_from_tier: None,
                        promotion_reason: None,
                    }),
                });
                delta.effects.push(TurnEffect::Exec(ExecCommand::Start {
                    cap,
                    job_id,
                    spec: JobStartSpec::Tier2aBackground {
                        call_id,
                        tool_name: spec.name,
                        is_builtin_delegation: false,
                        goal: String::new(),
                        user_text,
                        tool_call_xml: call.raw_xml,
                        side_effect: spec.side_effect,
                        arguments: call.arguments,
                        session_summary: None,
                        recent_entries: Vec::new(),
                        initial_observations: Vec::new(),
                        initial_artifacts: Vec::new(),
                    },
                }));
            }
            return;
        }

        // Tier 0 foreground tool execution gated by linear ActionCap<ExecStart>.
        if let Some((prev_id, prev_tool)) = self.jobs.take_active_foreground_tool() {
            delta.effects.push(TurnEffect::Exec(ExecCommand::Cancel {
                job_id: Some(prev_id),
                call_id: None,
                turn_epoch: prev_tool.turn_epoch,
                user_text: None,
                tool_call_xml: None,
                reason: "superseded_foreground_tool".to_string(),
            }));
        }
        let job_id = existing_job_id.unwrap_or_else(|| self.jobs.allocate_job_id());
        let cap = self.mint_cap::<ExecStart>(now_ms);
        let cap_id = cap.stamp().cap_id;
        let summary = call.concise_summary();
        let raw_xml = call.raw_xml.clone();
        self.jobs.insert_entry(JobEntry {
            job_id: job_id.clone(),
            tier: ExecutionTier::Tier0LocalMicro,
            turn_epoch: Some(turn_epoch),
            observations: Vec::new(),
            artifacts: Vec::new(),
            phase: JobPhase::ForegroundTool(ForegroundToolJob {
                cap_id,
                call_id: call_id.clone(),
                turn_id,
                tool_name: spec.name.clone(),
                side_effect: spec.side_effect,
                turn_epoch,
                user_text,
                raw_xml,
                started_at_ms: now_ms,
                filler_grace_at_ms: Some(now_ms.saturating_add(self.config.filler_grace_ms)),
                filler_sent: false,
            }),
        });

        delta
            .egress
            .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                call_id: call_id.clone(),
                tool_name: spec.name.clone(),
                mode: ToolExecMode::Foreground,
                side_effect: spec.side_effect,
                status: AsyncTaskStatus::Running,
                turn_epoch: Some(turn_epoch.0),
                task_id: None,
                elapsed_ms: Some(0),
                summary: Some(summary),
                error: None,
                awaiting_confirmation: false,
            }));
        self.emit_audit(
            delta,
            now_ms,
            turn_id,
            turn_epoch.0,
            DuplexEvent::ToolCallRunning {
                call_id: call_id.clone(),
                tool_name: spec.name.clone(),
                turn_epoch: turn_epoch.0,
            },
        );
        delta.effects.push(TurnEffect::Exec(ExecCommand::Start {
            cap,
            job_id,
            spec: JobStartSpec::Tier0Tool {
                call_id,
                turn_id,
                turn_epoch,
                call,
                spec,
            },
        }));
    }

    fn handle_tool_finished(
        &mut self,
        now_ms: u64,
        stamp: CapStamp,
        job_id: JobId,
        call_id: String,
        result: std::result::Result<String, String>,
        delta: &mut TurnDelta,
    ) {
        let active = match self.jobs.remove(&job_id) {
            Some(JobEntry {
                phase: JobPhase::ForegroundTool(t),
                ..
            }) if t.call_id == call_id => Some(t),
            Some(other) => {
                self.jobs.insert_entry(other);
                None
            }
            None => None,
        };

        if stamp.turn_epoch != self.turn_epoch {
            if let Some(a) = active {
                self.record_g1_cancelled(
                    delta,
                    a.call_id,
                    a.turn_epoch,
                    a.user_text,
                    a.raw_xml,
                    CANCELLED_BARGE_IN_TOOL_RESPONSE,
                );
            }
            return;
        }

        let Some(a) = active else {
            return;
        };

        let elapsed_ms = now_ms.saturating_sub(a.started_at_ms);
        let (status, trimmed_resp, error_opt) = match result {
            Ok(raw) => (AsyncTaskStatus::Completed, trim_tool_response(&raw), None),
            Err(err) => (
                AsyncTaskStatus::Failed,
                trim_tool_response(&format!(r#"{{"error":"{err}"}}"#)),
                Some(err),
            ),
        };

        self.jobs.g1_closed_calls.insert(a.call_id.clone());
        delta
            .egress
            .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                call_id: a.call_id.clone(),
                tool_name: a.tool_name.clone(),
                mode: ToolExecMode::Foreground,
                side_effect: a.side_effect,
                status,
                turn_epoch: Some(a.turn_epoch.0),
                task_id: None,
                elapsed_ms: Some(elapsed_ms),
                summary: Some(trimmed_resp.clone()),
                error: error_opt,
                awaiting_confirmation: false,
            }));
        self.emit_audit(
            delta,
            now_ms,
            a.turn_id,
            a.turn_epoch.0,
            DuplexEvent::ToolCallCompleted {
                call_id: a.call_id.clone(),
                tool_name: a.tool_name,
                turn_id: a.turn_id,
                turn_epoch: a.turn_epoch.0,
                elapsed_ms,
                filler_sent: a.filler_sent,
            },
        );

        let speak_cap = self.mint_cap::<SpeakCommit>(now_ms);
        delta
            .effects
            .push(TurnEffect::Session(SessionAction::InjectToolAndSpeak {
                cap: speak_cap,
                call_id: a.call_id,
                user_text: a.user_text,
                tool_call_xml: a.raw_xml,
                response_text: trimmed_resp,
            }));
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_delegation_submit_result(
        &mut self,
        now_ms: u64,
        receipt_stamp: CapStamp,
        job_id: JobId,
        call_id: String,
        tool_name: String,
        side_effect: ToolSideEffect,
        user_text: String,
        tool_call_xml: String,
        result: std::result::Result<String, String>,
        delta: &mut TurnDelta,
    ) {
        let turn_epoch = receipt_stamp.turn_epoch;
        let elapsed_ms = now_ms.saturating_sub(receipt_stamp.issued_at_ms);
        match result {
            Ok(ack_text) => {
                self.jobs.g1_closed_calls.insert(call_id.clone());
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                        call_id: call_id.clone(),
                        tool_name: tool_name.clone(),
                        mode: ToolExecMode::Background,
                        side_effect,
                        status: AsyncTaskStatus::Completed,
                        turn_epoch: Some(turn_epoch.0),
                        task_id: Some(job_id.0.clone()),
                        elapsed_ms: Some(elapsed_ms),
                        summary: Some(ack_text.clone()),
                        error: None,
                        awaiting_confirmation: false,
                    }));
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    turn_epoch.0,
                    DuplexEvent::BackgroundTaskSubmitted {
                        call_id: call_id.clone(),
                        task_id: job_id.0,
                        tool_name,
                        turn_epoch: turn_epoch.0,
                    },
                );
                if turn_epoch == self.turn_epoch {
                    let cap = self.mint_cap::<SpeakCommit>(now_ms);
                    delta
                        .effects
                        .push(TurnEffect::Session(SessionAction::InjectToolAndSpeak {
                            cap,
                            call_id,
                            user_text,
                            tool_call_xml,
                            response_text: trim_tool_response(&ack_text),
                        }));
                }
            }
            Err(cap_msg) => {
                if let Some(entry) = self.jobs.get_mut(&job_id) {
                    entry.phase = JobPhase::Terminal(JobTerminalState::Failed);
                }
                self.jobs.g1_closed_calls.insert(call_id.clone());
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                        call_id: call_id.clone(),
                        tool_name,
                        mode: ToolExecMode::Background,
                        side_effect,
                        status: AsyncTaskStatus::Failed,
                        turn_epoch: Some(turn_epoch.0),
                        task_id: None,
                        elapsed_ms: Some(elapsed_ms),
                        summary: Some(cap_msg.clone()),
                        error: Some(cap_msg.clone()),
                        awaiting_confirmation: false,
                    }));
                if turn_epoch == self.turn_epoch {
                    let cap = self.mint_cap::<SpeakCommit>(now_ms);
                    delta
                        .effects
                        .push(TurnEffect::Session(SessionAction::InjectToolAndSpeak {
                            cap,
                            call_id,
                            user_text,
                            tool_call_xml,
                            response_text: trim_tool_response(&cap_msg),
                        }));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_background_task_cancelled(
        &mut self,
        now_ms: u64,
        job_id: Option<JobId>,
        call_id: Option<String>,
        turn_epoch: TurnEpoch,
        user_text: Option<String>,
        tool_call_xml: Option<String>,
        cancelled_event: Option<P1aServerMessage>,
        delta: &mut TurnDelta,
    ) {
        if let Some(P1aServerMessage::BackgroundTaskEvent { ref task_id, .. }) = cancelled_event {
            let cancelled_perms = self.jobs.mark_background_cancelled(&JobId(task_id.clone()));
            self.resolve_cancelled_broker_permissions(
                now_ms,
                cancelled_perms,
                "background_cancelled",
                delta,
            );
        } else if let Some(ref jid) = job_id {
            let cancelled_perms = self.jobs.mark_background_cancelled(jid);
            self.resolve_cancelled_broker_permissions(
                now_ms,
                cancelled_perms,
                "background_cancelled",
                delta,
            );
        }

        let Some(call_id) = call_id else {
            if let Some(ev) = cancelled_event {
                delta.egress.push(TransportEgress::Control(ev));
            } else if let Some(jid) = job_id {
                delta
                    .egress
                    .push(TransportEgress::Control(default_cancel_task_ack(jid.0)));
            }
            return;
        };

        let resp_text = match &cancelled_event {
            Some(P1aServerMessage::BackgroundTaskEvent { task_id, .. }) => {
                format!("已取消后台任务 {task_id}。")
            }
            _ => match job_id.as_ref() {
                Some(id) => format!("没有找到正在运行的后台任务 {id}。"),
                None => "当前没有正在运行的后台任务。".to_string(),
            },
        };
        let resolved_task_id = match &cancelled_event {
            Some(P1aServerMessage::BackgroundTaskEvent { task_id, .. }) => Some(task_id.clone()),
            _ => job_id.map(|j| j.0),
        };
        if let Some(ev) = cancelled_event {
            delta.egress.push(TransportEgress::Control(ev));
        }
        self.jobs.g1_closed_calls.insert(call_id.clone());
        delta
            .egress
            .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                call_id: call_id.clone(),
                tool_name: CANCEL_BACKGROUND_TASK_TOOL_NAME.to_string(),
                mode: ToolExecMode::Foreground,
                side_effect: ToolSideEffect::ReadOnly,
                status: AsyncTaskStatus::Completed,
                turn_epoch: Some(turn_epoch.0),
                task_id: resolved_task_id,
                elapsed_ms: Some(0),
                summary: Some(resp_text.clone()),
                error: None,
                awaiting_confirmation: false,
            }));
        if turn_epoch == self.turn_epoch
            && let (Some(ut), Some(xml)) = (user_text, tool_call_xml)
        {
            let cap = self.mint_cap::<SpeakCommit>(now_ms);
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::InjectToolAndSpeak {
                    cap,
                    call_id,
                    user_text: ut,
                    tool_call_xml: xml,
                    response_text: trim_tool_response(&resp_text),
                }));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_background_task_settled(
        &mut self,
        now_ms: u64,
        job_id: JobId,
        tool_name: Option<String>,
        status: AsyncTaskStatus,
        elapsed_ms: u64,
        summary: String,
        error: Option<String>,
        announcement: Option<PendingAnnouncement>,
        mismatch_kind: Option<InterfaceMismatchKind>,
        mismatch_detail: Option<String>,
        delta: &mut TurnDelta,
    ) {
        let queued = announcement.is_some();
        match self.jobs.settle_background(&job_id, status, announcement) {
            SettleOutcome::AlreadyTerminal => {
                // Idempotent monotonic convergence: ignore duplicate/late settle.
                return;
            }
            SettleOutcome::Settled {
                was_foreground_race,
                from_turn_epoch,
                cancelled_permissions,
            } => {
                if !cancelled_permissions.is_empty() {
                    self.resolve_cancelled_broker_permissions(
                        now_ms,
                        cancelled_permissions,
                        "job_settled",
                        delta,
                    );
                }
                if was_foreground_race
                    && let Some(ep) = from_turn_epoch
                    && ep == self.turn_epoch
                {
                    delta
                        .effects
                        .push(TurnEffect::FinishExternalStream { turn_epoch: ep });
                }
            }
        }

        if let Some(kind) = mismatch_kind {
            self.emit_audit(
                delta,
                now_ms,
                self.last_turn_id,
                self.turn_epoch.0,
                DuplexEvent::InterfaceMismatch {
                    turn_id: self.last_turn_id,
                    turn_epoch: self.turn_epoch.0,
                    mismatch_kind: kind,
                    detail_code: mismatch_detail.unwrap_or_else(|| kind.as_str().to_string()),
                },
            );
        }

        delta.egress.push(TransportEgress::Control(
            P1aServerMessage::BackgroundTaskEvent {
                task_id: job_id.0.clone(),
                tool_name: tool_name.clone(),
                status,
                elapsed_ms: Some(elapsed_ms),
                summary: Some(summary),
                error,
                queued_for_announcement: queued,
            },
        ));
        self.emit_audit(
            delta,
            now_ms,
            self.last_turn_id,
            self.turn_epoch.0,
            DuplexEvent::BackgroundTaskSettled {
                task_id: job_id.0,
                tool_name,
                status,
                elapsed_ms,
            },
        );
    }

    // ========================================================================
    // Tier 1 Foreground Fast-Tool Loop + Lossless In-Place Promotion
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn start_tier1_foreground_loop(
        &mut self,
        now_ms: u64,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        user_text: String,
        context: ConversationContext,
        just_barged_in: bool,
        preferred_tool: Option<String>,
        allow_tools: bool,
        delta: &mut TurnDelta,
    ) {
        if let Some(prev_id) = self.jobs.active_foreground_loop_id() {
            let _ = self.jobs.remove(&prev_id);
            delta.effects.push(TurnEffect::Exec(ExecCommand::Cancel {
                job_id: Some(prev_id),
                call_id: None,
                turn_epoch,
                user_text: None,
                tool_call_xml: None,
                reason: "superseded_foreground_loop".to_string(),
            }));
        }
        let job_id = self.jobs.allocate_job_id();
        let allow_filler =
            self.config.escalation_filler_enabled && context.should_play_thinking_filler();
        let first_timeout = self.config.escalation_first_clause_ms.max(100);
        let total_timeout = self.config.escalation_total_ms.max(first_timeout);
        self.jobs.insert_entry(JobEntry {
            job_id: job_id.clone(),
            tier: ExecutionTier::Tier1ForegroundLoop,
            turn_epoch: Some(turn_epoch),
            observations: Vec::new(),
            artifacts: Vec::new(),
            phase: JobPhase::AwaitingContext(JobContextWait::Tier1ForegroundLoop {
                turn_id,
                turn_epoch,
                user_text,
                context,
                just_barged_in,
                preferred_tool,
                allow_tools,
                allow_promotion: self.config.background_delegation_enabled,
                started_at_ms: now_ms,
                filler_grace_at_ms: allow_filler
                    .then(|| now_ms.saturating_add(self.config.escalation_filler_grace_ms)),
                first_clause_deadline_ms: Some(now_ms.saturating_add(first_timeout)),
                total_deadline_ms: now_ms.saturating_add(total_timeout),
                filler_sent: false,
            }),
        });
        delta.effects.push(TurnEffect::Session(
            SessionAction::FetchConversationContext {
                purpose: ContextPurpose::JobExecution { job_id, turn_epoch },
                max_turns: MAX_ESCALATION_HISTORY_TURNS,
            },
        ));
    }

    fn handle_foreground_parse_error(
        &mut self,
        now_ms: u64,
        stamp: CapStamp,
        job_id: JobId,
        detail_code: String,
        delta: &mut TurnDelta,
    ) {
        if stamp.turn_epoch != self.turn_epoch {
            return;
        }
        let Some(entry) = self.jobs.get(&job_id) else {
            return;
        };
        let JobPhase::ForegroundLoop(ref l) = entry.phase else {
            return;
        };
        if l.cap_id != stamp.cap_id {
            return;
        }
        let turn_id = l.turn_id;
        let turn_epoch = l.turn_epoch.0;
        self.emit_audit(
            delta,
            now_ms,
            turn_id,
            turn_epoch,
            DuplexEvent::InterfaceMismatch {
                turn_id,
                turn_epoch,
                mismatch_kind: InterfaceMismatchKind::MagpieSseParseError,
                detail_code,
            },
        );
    }

    fn handle_foreground_clause(
        &mut self,
        now_ms: u64,
        stamp: CapStamp,
        job_id: JobId,
        clause: String,
        delta: &mut TurnDelta,
    ) {
        if stamp.turn_epoch != self.turn_epoch {
            return;
        }
        let trimmed = clause.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        let Some(entry) = self.jobs.get_mut(&job_id) else {
            return;
        };
        let JobPhase::ForegroundLoop(ref mut l) = entry.phase else {
            return;
        };
        if l.cap_id != stamp.cap_id {
            return;
        }

        let (onset_now, turn_id, turn_epoch, user_text, context_str, first_clause_ms, filler_sent) =
            if !l.onset_opened {
                l.onset_opened = true;
                l.filler_grace_at_ms = None;
                l.first_clause_deadline_ms = None;
                l.pushed_clauses = 1;
                l.total_chars = trimmed.chars().count();
                (
                    true,
                    l.turn_id,
                    l.turn_epoch,
                    l.user_text.clone(),
                    l.context.as_str().to_string(),
                    now_ms.saturating_sub(l.started_at_ms),
                    l.filler_sent,
                )
            } else {
                l.pushed_clauses = l.pushed_clauses.saturating_add(1);
                l.total_chars = l.total_chars.saturating_add(trimmed.chars().count());
                (
                    false,
                    l.turn_id,
                    l.turn_epoch,
                    String::new(),
                    String::new(),
                    0,
                    false,
                )
            };

        if onset_now {
            self.emit_audit(
                delta,
                now_ms,
                turn_id,
                turn_epoch.0,
                DuplexEvent::EscalationSpeakOnset {
                    turn_id,
                    turn_epoch: turn_epoch.0,
                    context_state: context_str,
                    model: self.config.escalation_model.clone(),
                    first_clause_ms,
                    filler_sent,
                    first_clause: trimmed.clone(),
                    user_text: user_text.clone(),
                },
            );
            let cap = self.mint_cap::<SpeakCommit>(now_ms);
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::BeginExternalSpeak {
                    cap,
                    user_text,
                    source: "model_escalation".to_string(),
                    initial_clause: Some(trimmed),
                }));
        } else {
            delta.effects.push(TurnEffect::PushExternalClause {
                turn_epoch,
                clause_text: trimmed,
            });
        }
    }

    fn handle_foreground_done(
        &mut self,
        now_ms: u64,
        stamp: CapStamp,
        job_id: JobId,
        total_chars: usize,
        truncated_at_limit: bool,
        delta: &mut TurnDelta,
    ) {
        if stamp.turn_epoch != self.turn_epoch {
            return;
        }
        let Some(entry) = self.jobs.get(&job_id) else {
            return;
        };
        if !matches!(&entry.phase, JobPhase::ForegroundLoop(l) if l.cap_id == stamp.cap_id) {
            return;
        }
        let Some(JobEntry {
            phase: JobPhase::ForegroundLoop(l),
            ..
        }) = self.jobs.remove(&job_id)
        else {
            return;
        };

        if !l.onset_opened {
            self.escalation_fallback_local(
                now_ms,
                l.turn_id,
                l.turn_epoch,
                l.context,
                l.started_at_ms,
                l.filler_sent,
                l.user_text,
                "empty_stream",
                delta,
            );
        } else {
            let elapsed_ms = now_ms.saturating_sub(l.started_at_ms);
            delta.effects.push(TurnEffect::FinishExternalStream {
                turn_epoch: l.turn_epoch,
            });
            self.emit_audit(
                delta,
                now_ms,
                l.turn_id,
                l.turn_epoch.0,
                DuplexEvent::EscalationStreamDone {
                    turn_id: l.turn_id,
                    turn_epoch: l.turn_epoch.0,
                    context_state: l.context.as_str().to_string(),
                    model: self.config.escalation_model.clone(),
                    elapsed_ms,
                    clauses: l.pushed_clauses,
                    total_chars: l.total_chars.max(total_chars),
                    truncated_at_limit,
                    cancelled: false,
                },
            );
        }
    }

    fn handle_foreground_error(
        &mut self,
        now_ms: u64,
        stamp: CapStamp,
        job_id: JobId,
        err: String,
        delta: &mut TurnDelta,
    ) {
        if stamp.turn_epoch != self.turn_epoch {
            return;
        }
        let Some(entry) = self.jobs.get(&job_id) else {
            return;
        };
        if !matches!(&entry.phase, JobPhase::ForegroundLoop(l) if l.cap_id == stamp.cap_id) {
            return;
        }
        let Some(JobEntry {
            phase: JobPhase::ForegroundLoop(l),
            ..
        }) = self.jobs.remove(&job_id)
        else {
            return;
        };

        if is_escalation_sse_parse_error(&err) {
            self.emit_audit(
                delta,
                now_ms,
                l.turn_id,
                l.turn_epoch.0,
                DuplexEvent::InterfaceMismatch {
                    turn_id: l.turn_id,
                    turn_epoch: l.turn_epoch.0,
                    mismatch_kind: InterfaceMismatchKind::MagpieSseParseError,
                    detail_code: "stream_decode_error".to_string(),
                },
            );
        }
        if !l.onset_opened {
            self.escalation_fallback_local(
                now_ms,
                l.turn_id,
                l.turn_epoch,
                l.context,
                l.started_at_ms,
                l.filler_sent,
                l.user_text,
                &err,
                delta,
            );
        } else {
            let elapsed_ms = now_ms.saturating_sub(l.started_at_ms);
            self.emit_audit(
                delta,
                now_ms,
                l.turn_id,
                l.turn_epoch.0,
                DuplexEvent::EscalationStreamErrorAfterOnset {
                    turn_id: l.turn_id,
                    turn_epoch: l.turn_epoch.0,
                    context_state: l.context.as_str().to_string(),
                    error: err,
                    pushed_clauses: l.pushed_clauses,
                },
            );
            delta.effects.push(TurnEffect::FinishExternalStream {
                turn_epoch: l.turn_epoch,
            });
            self.emit_audit(
                delta,
                now_ms,
                l.turn_id,
                l.turn_epoch.0,
                DuplexEvent::EscalationStreamDone {
                    turn_id: l.turn_id,
                    turn_epoch: l.turn_epoch.0,
                    context_state: l.context.as_str().to_string(),
                    model: self.config.escalation_model.clone(),
                    elapsed_ms,
                    clauses: l.pushed_clauses,
                    total_chars: l.total_chars,
                    truncated_at_limit: false,
                    cancelled: false,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_job_promoted(
        &mut self,
        now_ms: u64,
        job_id: JobId,
        target_tier: ExecutionTier,
        reason: PromotionReason,
        observations: Vec<ToolObservation>,
        artifacts: Vec<ArtifactRef>,
        transition_phrase: String,
        delta: &mut TurnDelta,
    ) {
        match self.jobs.promote_in_place(
            &job_id,
            target_tier,
            reason,
            observations,
            artifacts,
            transition_phrase,
            now_ms,
        ) {
            PromotionOutcome::Promoted {
                job_id,
                turn_id,
                from_turn_epoch,
                from_tier,
                to_tier,
                reason,
                onset_already_opened,
                user_text,
                preserved_observations,
                preserved_artifacts,
                transition_phrase,
            } => {
                self.emit_audit(
                    delta,
                    now_ms,
                    turn_id,
                    from_turn_epoch.0,
                    DuplexEvent::JobPromoted {
                        job_id: job_id.0.clone(),
                        turn_id,
                        from_turn_epoch: from_turn_epoch.0,
                        from_tier: from_tier.as_str().to_string(),
                        to_tier: to_tier.as_str().to_string(),
                        reason: reason.as_str().to_string(),
                        preserved_observations,
                        preserved_artifacts,
                    },
                );
                delta.egress.push(TransportEgress::Control(
                    P1aServerMessage::BackgroundTaskEvent {
                        task_id: job_id.0,
                        tool_name: Some(format!("promoted:{}", to_tier.as_str())),
                        status: AsyncTaskStatus::Running,
                        elapsed_ms: Some(0),
                        summary: Some(transition_phrase.clone()),
                        error: None,
                        queued_for_announcement: false,
                    },
                ));
                // Speak short transition confirmation immediately if the foreground turn is still current.
                if from_turn_epoch == self.turn_epoch {
                    if onset_already_opened {
                        delta.effects.push(TurnEffect::PushExternalClause {
                            turn_epoch: from_turn_epoch,
                            clause_text: transition_phrase,
                        });
                        delta.effects.push(TurnEffect::FinishExternalStream {
                            turn_epoch: from_turn_epoch,
                        });
                    } else {
                        let cap = self.mint_cap::<SpeakCommit>(now_ms);
                        delta.effects.push(TurnEffect::Session(
                            SessionAction::BeginExternalSpeak {
                                cap,
                                user_text,
                                source: "job_promotion".to_string(),
                                initial_clause: Some(transition_phrase),
                            },
                        ));
                        delta.effects.push(TurnEffect::FinishExternalStream {
                            turn_epoch: from_turn_epoch,
                        });
                    }
                }
            }
            PromotionOutcome::AlreadyConverged | PromotionOutcome::UnknownJob => {
                // Monotonic idempotent no-op when `BackgroundSettled` or `Cancel` raced ahead.
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn escalation_fallback_local(
        &mut self,
        now_ms: u64,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        context: ConversationContext,
        started_at_ms: u64,
        filler_sent: bool,
        user_text: String,
        reason: &str,
        delta: &mut TurnDelta,
    ) {
        let elapsed_ms = now_ms.saturating_sub(started_at_ms);
        self.emit_audit(
            delta,
            now_ms,
            turn_id,
            turn_epoch.0,
            DuplexEvent::EscalationFallbackLocal {
                turn_id,
                turn_epoch: turn_epoch.0,
                context_state: context.as_str().to_string(),
                model: self.config.escalation_model.clone(),
                reason: reason.to_string(),
                elapsed_ms,
                filler_sent,
                user_text: user_text.clone(),
            },
        );
        let cap = self.mint_cap::<SpeakCommit>(now_ms);
        delta
            .effects
            .push(TurnEffect::Session(SessionAction::SpeakDirectFallback {
                cap,
                user_text,
            }));
    }

    // ========================================================================
    // Rolling Session Summary
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn handle_summary_computed(
        &mut self,
        now_ms: u64,
        summary_epoch: u64,
        up_to_seq: u64,
        evicted_count: usize,
        pending_tokens: usize,
        result: std::result::Result<String, String>,
        delta: &mut TurnDelta,
    ) {
        self.summary_in_flight = false;
        match result {
            Ok(summary) => {
                let summary_chars = summary.chars().count();
                let cap = ActionCap::mint(CapStamp {
                    cap_id: {
                        let id = self.next_cap_id;
                        self.next_cap_id = self.next_cap_id.saturating_add(1);
                        id
                    },
                    ws_epoch: self.ws_epoch,
                    turn_epoch: self.turn_epoch,
                    summary_epoch,
                    issued_at_ms: now_ms,
                });
                delta
                    .effects
                    .push(TurnEffect::Session(SessionAction::ApplySessionSummary {
                        cap,
                        up_to_seq,
                        summary,
                    }));
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    self.turn_epoch.0,
                    DuplexEvent::SessionSummaryUpdated {
                        summary_epoch,
                        up_to_seq,
                        evicted_count,
                        pending_tokens,
                        summary_chars,
                    },
                );
            }
            Err(error) => {
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    self.turn_epoch.0,
                    DuplexEvent::SessionSummaryFailed {
                        summary_epoch,
                        error,
                    },
                );
            }
        }
    }

    // ========================================================================
    // Hard Barge-In Revocation (Strictly Foreground Only) & G1 Pairing
    // ========================================================================

    fn cancel_foreground_for_new_turn(&mut self, delta: &mut TurnDelta, always_cancel_loop: bool) {
        self.pre_speak = None;
        let cancelled_ids = self.jobs.clear_foreground_only(always_cancel_loop);
        for job_id in cancelled_ids {
            delta.effects.push(TurnEffect::Exec(ExecCommand::Cancel {
                job_id: Some(job_id),
                call_id: None,
                turn_epoch: self.turn_epoch,
                user_text: None,
                tool_call_xml: None,
                reason: "new_turn".to_string(),
            }));
        }
    }

    fn cancel_all_foreground_silent(&mut self, now_ms: u64, delta: &mut TurnDelta) {
        self.cancel_foreground_for_new_turn(delta, true);
        let stale_fg = self
            .jobs
            .side_effect_gate
            .cancel_foreground_before_epoch(TurnEpoch(u64::MAX));
        self.resolve_cancelled_broker_permissions(now_ms, stale_fg, "foreground_cancelled", delta);
    }

    /// Hard barge-in / speak-onset revocation: aborts ONLY foreground jobs (`turn_epoch.is_some()`)
    /// and `PermissionScope::ForegroundTurn` confirmations with G1 `<tool_response>` pairing.
    ///
    /// **STRICTLY ISOLATED**: NEVER cancels detached `BackgroundRunning` jobs (neither direct
    /// Tier 2A/2B nor promoted Tier 1 → Tier 2A/2B jobs), NEVER cancels `PermissionScope::BackgroundJob`
    /// confirmations, and NEVER clears `pending_announcements`!
    fn revoke_foreground_for_barge_in(
        &mut self,
        now_ms: u64,
        prior_epoch: TurnEpoch,
        delta: &mut TurnDelta,
    ) {
        self.policy.on_transition(&TurnTransitionEvent::BargeIn {
            prior_epoch,
            new_epoch: self.turn_epoch,
        });

        self.pre_speak = None;
        let rev = self.jobs.revoke_foreground_for_barge_in(self.turn_epoch);

        if rev.aborted_loop.is_some()
            || rev.aborted_tool.is_some()
            || !rev.aborted_context_jobs.is_empty()
        {
            delta
                .effects
                .push(TurnEffect::Exec(ExecCommand::CancelForegroundEpoch {
                    turn_epoch: prior_epoch,
                }));
        }

        // Hard barge-in cancels foreground jobs strictly via CancelForegroundEpoch(prior_epoch)
        // and NEVER emits background cancellation events.
        let _ = rev.aborted_loop;

        if let Some((_job_id, active)) = rev.aborted_tool {
            let elapsed_ms = now_ms.saturating_sub(active.started_at_ms);
            delta
                .egress
                .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                    call_id: active.call_id.clone(),
                    tool_name: active.tool_name.clone(),
                    mode: ToolExecMode::Foreground,
                    side_effect: active.side_effect,
                    status: AsyncTaskStatus::Cancelled,
                    turn_epoch: Some(active.turn_epoch.0),
                    task_id: None,
                    elapsed_ms: Some(elapsed_ms),
                    summary: Some("cancelled due to user barge-in".into()),
                    error: None,
                    awaiting_confirmation: false,
                }));
            self.emit_audit(
                delta,
                now_ms,
                active.turn_id,
                self.turn_epoch.0,
                DuplexEvent::ToolCallCancelled {
                    call_id: active.call_id.clone(),
                    tool_name: active.tool_name,
                    turn_epoch: active.turn_epoch.0,
                    reason: "user_barge_in".to_string(),
                },
            );
            self.record_g1_cancelled(
                delta,
                active.call_id,
                active.turn_epoch,
                active.user_text,
                active.raw_xml,
                CANCELLED_BARGE_IN_TOOL_RESPONSE,
            );
        }

        for pending in rev.cancelled_foreground_permissions {
            let elapsed_ms = now_ms.saturating_sub(pending.created_at_ms);
            let ep = pending.foreground_epoch().unwrap_or(prior_epoch);
            delta
                .egress
                .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                    call_id: pending.request_id.clone(),
                    tool_name: pending.tool_name.clone(),
                    mode: pending.mode,
                    side_effect: pending.side_effect,
                    status: AsyncTaskStatus::Cancelled,
                    turn_epoch: Some(ep.0),
                    task_id: None,
                    elapsed_ms: Some(elapsed_ms),
                    summary: Some("confirmation cancelled due to user barge-in".into()),
                    error: None,
                    awaiting_confirmation: false,
                }));
            self.emit_audit(
                delta,
                now_ms,
                pending.turn_id,
                self.turn_epoch.0,
                DuplexEvent::ToolConfirmationResolved {
                    call_id: pending.request_id.clone(),
                    tool_name: pending.tool_name.clone(),
                    turn_epoch: ep.0,
                    outcome: ConfirmationOutcome::StaleEpoch,
                },
            );
            self.emit_audit(
                delta,
                now_ms,
                pending.turn_id,
                self.turn_epoch.0,
                DuplexEvent::ToolCallCancelled {
                    call_id: pending.request_id.clone(),
                    tool_name: pending.tool_name.clone(),
                    turn_epoch: ep.0,
                    reason: "user_barge_in".to_string(),
                },
            );
            if let PendingPermissionPayload::LocalTool {
                user_text, call, ..
            } = pending.payload
            {
                self.record_g1_cancelled(
                    delta,
                    pending.request_id,
                    ep,
                    user_text,
                    call.raw_xml,
                    CANCELLED_BARGE_IN_TOOL_RESPONSE,
                );
            }
        }
    }

    fn record_g1_cancelled(
        &mut self,
        delta: &mut TurnDelta,
        call_id: String,
        turn_epoch: TurnEpoch,
        user_text: String,
        tool_call_xml: String,
        cancelled_response: &str,
    ) {
        if !self.jobs.g1_closed_calls.insert(call_id.clone()) {
            return;
        }
        delta
            .effects
            .push(TurnEffect::Session(SessionAction::RecordCancelledTool {
                call_id,
                turn_epoch,
                user_text,
                tool_call_xml,
                cancelled_response: cancelled_response.to_string(),
            }));
    }
}

pub(crate) fn is_escalation_sse_parse_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("invalid json")
        || lower.contains("invalidjson")
        || lower.contains("parse")
        || lower.contains("escalation_stream_read_error")
}

pub(crate) fn default_cancel_task_ack(task_id: String) -> P1aServerMessage {
    P1aServerMessage::BackgroundTaskEvent {
        task_id,
        tool_name: None,
        status: AsyncTaskStatus::Cancelled,
        elapsed_ms: Some(0),
        summary: Some("task cancellation acknowledged".into()),
        error: None,
        queued_for_announcement: false,
    }
}

pub(crate) fn default_confirm_tool_ack(call_id: String, approved: bool) -> P1aServerMessage {
    P1aServerMessage::ToolCallEvent {
        call_id,
        tool_name: "unknown".into(),
        mode: ToolExecMode::Foreground,
        side_effect: ToolSideEffect::Mutating,
        status: if approved {
            AsyncTaskStatus::Running
        } else {
            AsyncTaskStatus::Cancelled
        },
        turn_epoch: None,
        task_id: None,
        elapsed_ms: Some(0),
        summary: Some(if approved {
            "confirmation acknowledged".into()
        } else {
            "tool call rejected by user".into()
        }),
        error: None,
        awaiting_confirmation: false,
    }
}

#[inline]
fn round3(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}
