//! Pure Sans-I/O vHarness turn state kernel (`TurnStateCore`).
//!
//! Strictly 3 public entry points:
//! 1. [`TurnStateCore::new`] (and [`TurnStateCore::with_policy`] for Wave 3 read-only policy hooks)
//! 2. [`TurnStateCore::reduce`] — pure synchronous deterministic `(TurnEvent) -> TurnDelta`
//! 3. [`TurnStateCore::snapshot`] — read-only observability & GUARD invariant snapshot
//!
//! Hard architectural guarantees:
//! - **Zero `tokio`**, **zero `Instant::now()`**, **zero `Mutex`**, **zero file or network I/O**.
//! - **Sole `turn_epoch` sovereignty**: `TurnStateCore` is the single mutable source of truth for
//!   `turn_epoch` across the connection, eliminating dual-epoch drift with `LiveP1aSession`.
//! - **Hard barge-in isolation**: revokes foreground tools, foreground model escalation, and stale
//!   `Side-effect gate` confirmations (with G1 1:1 `<tool_response>` pairing), while NEVER
//!   cancelling `Backend delegation` tasks or dropping `PendingAnnouncement` items.
//! - **Single-writer `PendingAnnouncement` FIFO**: exclusively owns the bounded announcement queue
//!   and `>= 1,000 ms` continuous silence gate.
//! - **Logical-clock `Side-effect gate`**: single-use confirmation consumption, replay rejection
//!   (`AlreadyConsumed`), logical expiration, and epoch-fence invalidation.
//! - **Native M4 `TranscriptReady { ParallelSidecarAsr }` seam**: caches parallel sidecar final
//!   transcripts by `turn_id` to short-circuit GPU `RunPostTurnAsr` and deduplicate late results.
//! - **PR #154 preservation**: emits strongly-typed `DuplexEvent::UplinkDroppedChunks` and all 5
//!   CoEvo-RSI TIMR `DuplexEvent::InterfaceMismatch` kinds.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::Arc,
};

use crate::{
    background_tasks::{
        CANCEL_BACKGROUND_TASK_TOOL_NAME, DELEGATE_BACKGROUND_TOOL_NAME, MAX_BACKEND_HISTORY_TURNS,
        MAX_CONCURRENT_BACKGROUND_TASKS, PROACTIVE_ANNOUNCEMENT_IDLE_MS, PendingAnnouncement,
    },
    eval_io::round3,
    execution_harness::ExecutionHarness,
    live_mic::{LiveHistoryEntry, SessionSummaryJob},
    live_session::{
        ConversationContextSnapshot, IDLE_ASR_MIN_SILENT_CHUNKS, LiveP1aChunkOutput,
        LiveUserTranscript, P1aLiveState, PreSpeakRouteTrigger,
    },
    model_escalation::{
        ConversationContext, EscalationRequest, EscalationStreamEvent,
        MAX_ESCALATION_HISTORY_TURNS, UserUtteranceSignals,
        classify_conversation_context_with_harness,
    },
    p1a_event_log::InterfaceMismatchKind,
    p1a_protocol::{
        AsyncTaskStatus, P1aClientControl, P1aServerMessage, ToolExecMode, ToolSideEffect,
    },
    protocol::{AUDIO_IN_SAMPLES_PER_CHUNK, CHUNK_MS},
    tool_router::{
        REQUEST_TOOL_TRIGGER_NAME, ToolCatalogEntry, ToolRouteDecision, ToolRouteRequest,
        ToolRoutingMode, UnifiedRouteTarget, classify_tool_router_interface_mismatch,
        format_lfm3_tool_call_xml, format_recent_history_snippets_with_harness,
        is_empty_or_punctuation_only, l2_norm_f32, tool_spec_requires_arguments,
    },
    tool_runtime::{
        CANCELLED_BARGE_IN_TOOL_RESPONSE, CANCELLED_REJECTED_TOOL_RESPONSE,
        CANCELLED_TIMEOUT_TOOL_RESPONSE, DEFAULT_CONFIRMATION_TIMEOUT_SECS,
        FOREGROUND_TOOL_FILLER_GRACE_MS, FillerAudioCache, FillerKind, ForegroundToolTrigger,
        ParsedToolCall, ToolSpec, builtin_tool_matches_user_intent, trim_tool_response,
        validate_tool_call_arguments,
    },
    transcriber::DEFAULT_SIDECAR_ASR_TIMEOUT_MS,
};

use super::{
    cap::{
        ActionCap, AnnouncementSpeak, CapKind, CapReceipt, CapStamp, DelegationSubmit,
        EscalationStart, FillerPlay, RunAsr, SpeakCommit, StepAudio, ToolInvoke, TurnEpoch,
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
const MAX_PENDING_ANNOUNCEMENTS: usize = 16;
const MAX_M4_TRANSCRIPT_CACHE: usize = 32;
const MAX_FLYWHEEL_ASST_TURN_SAMPLES: usize = 24_000 * 60;

/// Static & hot-reloaded configuration passed to [`TurnStateCore::new`].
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
    pub background_delegation_enabled: bool,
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
            background_delegation_enabled: true,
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
    CloseSuperseded,
}

/// Backend delegation submission specification emitted with [`ActionCap<DelegationSubmit>`].
#[derive(Clone, Debug)]
pub struct DelegationSpec {
    pub call_id: String,
    pub tool_name: String,
    pub is_builtin_delegation: bool,
    pub goal: String,
    pub user_text: String,
    pub tool_call_xml: String,
    pub side_effect: ToolSideEffect,
    pub arguments: BTreeMap<String, String>,
    pub session_summary: Option<String>,
    pub recent_entries: Vec<LiveHistoryEntry>,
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
    RouteDecided {
        now_ms: u64,
        route_id: u64,
        turn_epoch: TurnEpoch,
        decision: ToolRouteDecision,
    },
    ToolFinished {
        now_ms: u64,
        receipt: CapReceipt<ToolInvoke>,
        call_id: String,
        result: std::result::Result<String, String>,
    },
    EscalationStream {
        now_ms: u64,
        stamp: CapStamp,
        event: EscalationStreamEvent,
    },
    DelegationSubmitResult {
        now_ms: u64,
        receipt: CapReceipt<DelegationSubmit>,
        call_id: String,
        tool_name: String,
        side_effect: ToolSideEffect,
        user_text: String,
        tool_call_xml: String,
        result: std::result::Result<(String, String), String>,
    },
    BackgroundTaskCancelled {
        now_ms: u64,
        call_id: Option<String>,
        turn_epoch: TurnEpoch,
        user_text: Option<String>,
        tool_call_xml: Option<String>,
        requested_task_id: Option<String>,
        cancelled_event: Option<P1aServerMessage>,
    },
    /// Cross-turn Backend delegation completion/failure/timeout (isolated from `turn_epoch`).
    BackgroundTaskSettled {
        now_ms: u64,
        task_id: String,
        tool_name: Option<String>,
        status: AsyncTaskStatus,
        elapsed_ms: u64,
        announcement: Option<PendingAnnouncement>,
    },
    SummaryComputed {
        now_ms: u64,
        summary_epoch: u64,
        up_to_seq: u64,
        evicted_count: usize,
        pending_tokens: usize,
        result: std::result::Result<String, String>,
    },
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
    RouteTurn {
        route_id: u64,
        turn_epoch: TurnEpoch,
        harness: Arc<ExecutionHarness>,
        req: ToolRouteRequest,
    },
    InvokeTool {
        cap: ActionCap<ToolInvoke>,
        call_id: String,
        call: ParsedToolCall,
    },
    StartEscalation {
        cap: ActionCap<EscalationStart>,
        harness: Arc<ExecutionHarness>,
        req: EscalationRequest,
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
    SubmitDelegation {
        cap: ActionCap<DelegationSubmit>,
        harness: Arc<ExecutionHarness>,
        spec: DelegationSpec,
    },
    CancelDelegation {
        call_id: Option<String>,
        turn_epoch: TurnEpoch,
        user_text: Option<String>,
        tool_call_xml: Option<String>,
        task_id: Option<String>,
        cancel_all: bool,
    },
    AbortForeground {
        cap_id: u64,
    },
    ComputeSummary {
        ws_epoch: u64,
        summary_epoch: u64,
        harness: Arc<ExecutionHarness>,
        job: SessionSummaryJob,
    },
    ResetSummaryEpoch {
        ws_epoch: u64,
        summary_epoch: u64,
    },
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

// ============================================================================
// Private Pure Logical-Clock Sub-Structures
// ============================================================================

#[derive(Clone, Debug)]
struct LogicalPendingConfirmation {
    call_id: String,
    turn_id: u64,
    turn_epoch: TurnEpoch,
    user_text: String,
    tool_spec: ToolSpec,
    call: ParsedToolCall,
    created_at_ms: u64,
    expires_at_ms: u64,
}

#[derive(Default)]
struct LogicalSideEffectGate {
    pending: BTreeMap<String, LogicalPendingConfirmation>,
    consumed: BTreeSet<String>,
}

enum LogicalConfirmResolution {
    Approved(LogicalPendingConfirmation),
    Rejected {
        pending: LogicalPendingConfirmation,
        cancelled_response: &'static str,
    },
    TimedOut {
        pending: LogicalPendingConfirmation,
        cancelled_response: &'static str,
    },
    AlreadyConsumed,
    NotFound,
}

impl LogicalSideEffectGate {
    fn park(&mut self, slot: LogicalPendingConfirmation) {
        self.pending.insert(slot.call_id.clone(), slot);
    }

    fn resolve(&mut self, call_id: &str, approved: bool, now_ms: u64) -> LogicalConfirmResolution {
        if self.consumed.contains(call_id) {
            return LogicalConfirmResolution::AlreadyConsumed;
        }
        let Some(slot) = self.pending.remove(call_id) else {
            return LogicalConfirmResolution::NotFound;
        };
        self.consumed.insert(call_id.to_string());
        if now_ms >= slot.expires_at_ms {
            return LogicalConfirmResolution::TimedOut {
                pending: slot,
                cancelled_response: CANCELLED_TIMEOUT_TOOL_RESPONSE,
            };
        }
        if approved {
            LogicalConfirmResolution::Approved(slot)
        } else {
            LogicalConfirmResolution::Rejected {
                pending: slot,
                cancelled_response: CANCELLED_REJECTED_TOOL_RESPONSE,
            }
        }
    }

    fn expire_timed_out(&mut self, now_ms: u64) -> Vec<LogicalPendingConfirmation> {
        let expired_ids: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, slot)| now_ms >= slot.expires_at_ms)
            .map(|(id, _)| id.clone())
            .collect();
        let mut out = Vec::with_capacity(expired_ids.len());
        for id in expired_ids {
            if let Some(slot) = self.pending.remove(&id) {
                self.consumed.insert(id);
                out.push(slot);
            }
        }
        out
    }

    fn cancel_before_epoch(&mut self, epoch: TurnEpoch) -> Vec<LogicalPendingConfirmation> {
        let stale_ids: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, slot)| slot.turn_epoch < epoch)
            .map(|(id, _)| id.clone())
            .collect();
        let mut out = Vec::with_capacity(stale_ids.len());
        for id in stale_ids {
            if let Some(slot) = self.pending.remove(&id) {
                self.consumed.insert(id);
                out.push(slot);
            }
        }
        out
    }

    fn cancel_all_silent(&mut self) {
        for id in self.pending.keys().cloned().collect::<Vec<_>>() {
            self.pending.remove(&id);
            self.consumed.insert(id);
        }
    }

    fn earliest_expiry_ms(&self) -> Option<u64> {
        self.pending.values().map(|s| s.expires_at_ms).min()
    }
}

struct PendingPreSpeakState {
    trigger: PreSpeakRouteTrigger,
    fallback_rms_db: f32,
    /// When `Some(deadline_ms)`, awaiting M4 parallel sidecar final transcript before failing
    /// open to front-model `SessionAction::RunPostTurnAsr`.
    sidecar_deadline_ms: Option<u64>,
}

struct PendingPreSpeakContextState {
    route_id: u64,
    trigger: PreSpeakRouteTrigger,
    user_text: String,
    asr_ms: f64,
    effective_audio_ms: u64,
    mean_rms_db: Option<f32>,
    just_barged_in: bool,
    h_t_dim: usize,
    h_t_l2_norm: f64,
}

struct PendingPreSpeakRouteState {
    route_id: u64,
    trigger: PreSpeakRouteTrigger,
    user_text: String,
    asr_ms: f64,
    context: ConversationContext,
    just_barged_in: bool,
    h_t_dim: usize,
    h_t_l2_norm: f64,
    recent_history: Vec<String>,
}

struct PendingPostToolAsrState {
    trigger: ForegroundToolTrigger,
    grace_started_at_ms: u64,
    filler_sent: bool,
    /// When `Some(deadline_ms)`, awaiting M4 parallel sidecar final transcript before failing
    /// open to front-model `SessionAction::RunPostTurnAsr`.
    sidecar_deadline_ms: Option<u64>,
}

/// Pure single-owner idle post-turn ASR schedule absorbed inside [`TurnStateCore`], replacing
/// leaked `LiveP1aChunkOutput` flags and raw timer fields.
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

struct PendingPostToolContextState {
    route_id: u64,
    trigger: ForegroundToolTrigger,
    grace_started_at_ms: u64,
    filler_sent: bool,
}

struct PendingPostToolRouteState {
    route_id: u64,
    trigger: ForegroundToolTrigger,
    grace_started_at_ms: u64,
    filler_sent: bool,
}

struct PendingArgExtractState {
    turn_id: u64,
    turn_epoch: TurnEpoch,
    call_id: String,
    tool_name: String,
    user_text: String,
}

struct ActiveForegroundToolState {
    cap_id: u64,
    call_id: String,
    turn_id: u64,
    tool_name: String,
    side_effect: ToolSideEffect,
    turn_epoch: TurnEpoch,
    user_text: String,
    raw_xml: String,
    started_at_ms: u64,
    filler_grace_at_ms: Option<u64>,
    filler_sent: bool,
}

struct ActiveEscalationState {
    cap_id: u64,
    turn_id: u64,
    turn_epoch: TurnEpoch,
    user_text: String,
    context: ConversationContext,
    just_barged_in: bool,
    started_at_ms: u64,
    filler_grace_at_ms: Option<u64>,
    first_clause_deadline_ms: Option<u64>,
    total_deadline_ms: u64,
    filler_sent: bool,
    onset_opened: bool,
    pushed_clauses: usize,
    total_chars: usize,
    awaiting_context: bool,
}

struct PendingDelegationContextState {
    cap_id: u64,
    call_id: String,
    tool_name: String,
    side_effect: ToolSideEffect,
    goal: String,
    user_text: String,
    tool_call_xml: String,
    arguments: BTreeMap<String, String>,
}

/// Pure Sans-I/O vHarness turn state kernel.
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

    // Foreground & routing in-flight state.
    step_chunk_in_flight: bool,
    direct_speak_in_flight: bool,
    control_action_in_flight: bool,
    pending_pre_speak: Option<PendingPreSpeakState>,
    pending_pre_speak_ctx: Option<PendingPreSpeakContextState>,
    pending_pre_speak_route: Option<PendingPreSpeakRouteState>,
    pending_post_tool_asr: Option<PendingPostToolAsrState>,
    pending_post_tool_ctx: Option<PendingPostToolContextState>,
    pending_post_tool_route: Option<PendingPostToolRouteState>,
    pending_arg_extract: Option<PendingArgExtractState>,
    active_tool: Option<ActiveForegroundToolState>,
    active_escalation: Option<ActiveEscalationState>,
    pending_delegation_ctx: Option<PendingDelegationContextState>,

    // Side-effect gate & G1 1:1 pairing tracker.
    side_effect_gate: LogicalSideEffectGate,
    g1_closed_calls: BTreeSet<String>,

    // Single-writer PendingAnnouncement FIFO + background task counter.
    pending_announcements: VecDeque<PendingAnnouncement>,
    announcement_in_flight: Option<(String, u64)>,
    active_background_tasks: BTreeSet<String>,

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
    /// Entry point 1: Constructs a deterministic core at `now_ms = 0` with [`NoopPolicy`].
    pub fn new(config: TurnCoreConfig) -> Self {
        Self::with_policy(config, NoopPolicy)
    }
}

impl<P: TurnPolicyHook> TurnStateCore<P> {
    /// Constructs a deterministic core with a custom read-only [`TurnPolicyHook`].
    pub fn with_policy(config: TurnCoreConfig, policy: P) -> Self {
        let harness = Arc::clone(&config.initial_harness);
        let ws_epoch = config.ws_epoch;
        let tool_specs = config
            .tool_specs
            .iter()
            .cloned()
            .map(|s| (s.name.clone(), s))
            .collect();
        Self {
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
            pending_pre_speak: None,
            pending_pre_speak_ctx: None,
            pending_pre_speak_route: None,
            pending_post_tool_asr: None,
            pending_post_tool_ctx: None,
            pending_post_tool_route: None,
            pending_arg_extract: None,
            active_tool: None,
            active_escalation: None,
            pending_delegation_ctx: None,
            side_effect_gate: LogicalSideEffectGate::default(),
            g1_closed_calls: BTreeSet::new(),
            pending_announcements: VecDeque::new(),
            announcement_in_flight: None,
            active_background_tasks: BTreeSet::new(),
            m4_final_transcripts: BTreeMap::new(),
            m4_turn_order: VecDeque::new(),
            cancelled_transcriber_through_epoch: None,
            emitted_asr_turns: BTreeSet::new(),
            summary_in_flight: false,
            media_slab: MediaSlab::default(),
        }
    }

    /// Read-only access to the out-of-band [`MediaSlab`] for [`super::ledger::LedgerProjection`]s.
    pub fn media_slab(&self) -> &MediaSlab {
        &self.media_slab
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
            pending_confirmations: self.side_effect_gate.pending.len(),
            pending_announcements: self.pending_announcements.len(),
            active_foreground_tool: self.active_tool.as_ref().map(|t| t.call_id.clone()),
            active_escalation_cap: self.active_escalation.as_ref().map(|e| e.cap_id),
            active_background_tasks: self.active_background_tasks.len(),
            proactive_speaking_active: self.proactive_speaking_active,
            uplink_dropped_chunks_total: self.uplink_dropped_chunks_total,
            cached_m4_transcripts: self.m4_final_transcripts.len(),
            awaiting_turn_resolution: self.step_chunk_in_flight
                || self.direct_speak_in_flight
                || self.control_action_in_flight
                || self.pending_pre_speak.is_some()
                || self.pending_pre_speak_ctx.is_some()
                || self.pending_pre_speak_route.is_some()
                || self.pending_post_tool_asr.is_some()
                || self.pending_post_tool_ctx.is_some()
                || self.pending_post_tool_route.is_some()
                || self.pending_arg_extract.is_some()
                || self.pending_delegation_ctx.is_some(),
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
            TurnEvent::RouteDecided {
                now_ms,
                route_id,
                turn_epoch,
                decision,
            } => {
                self.handle_route_decided(now_ms, route_id, turn_epoch, decision, &mut delta);
            }
            TurnEvent::ToolFinished {
                now_ms,
                receipt,
                call_id,
                result,
            } => {
                self.handle_tool_finished(now_ms, receipt, call_id, result, &mut delta);
            }
            TurnEvent::EscalationStream {
                now_ms,
                stamp,
                event,
            } => {
                self.handle_escalation_stream(now_ms, stamp, event, &mut delta);
            }
            TurnEvent::DelegationSubmitResult {
                now_ms,
                receipt,
                call_id,
                tool_name,
                side_effect,
                user_text,
                tool_call_xml,
                result,
            } => {
                self.handle_delegation_submit_result(
                    now_ms,
                    receipt,
                    call_id,
                    tool_name,
                    side_effect,
                    user_text,
                    tool_call_xml,
                    result,
                    &mut delta,
                );
            }
            TurnEvent::BackgroundTaskCancelled {
                now_ms,
                call_id,
                turn_epoch,
                user_text,
                tool_call_xml,
                requested_task_id,
                cancelled_event,
            } => {
                self.handle_background_task_cancelled(
                    now_ms,
                    call_id,
                    turn_epoch,
                    user_text,
                    tool_call_xml,
                    requested_task_id,
                    cancelled_event,
                    &mut delta,
                );
            }
            TurnEvent::BackgroundTaskSettled {
                now_ms,
                task_id,
                tool_name,
                status,
                elapsed_ms,
                announcement,
            } => {
                self.handle_background_task_settled(
                    now_ms,
                    task_id,
                    tool_name,
                    status,
                    elapsed_ms,
                    announcement,
                    &mut delta,
                );
            }
            TurnEvent::SummaryComputed {
                now_ms,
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
                    &mut delta,
                );
            }
        }
        delta.next_deadline_ms = self.compute_next_deadline_ms();
        delta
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

        consider(self.side_effect_gate.earliest_expiry_ms());

        if let Some(ref p) = self.pending_pre_speak {
            consider(p.sidecar_deadline_ms);
        }
        if let Some(ref p) = self.pending_post_tool_asr {
            consider(p.sidecar_deadline_ms);
            if !p.filler_sent {
                consider(Some(
                    p.grace_started_at_ms
                        .saturating_add(self.config.filler_grace_ms),
                ));
            }
        }
        if let Some(ref p) = self.pending_post_tool_route
            && !p.filler_sent
        {
            consider(Some(
                p.grace_started_at_ms
                    .saturating_add(self.config.filler_grace_ms),
            ));
        }
        if let Some(ref t) = self.active_tool
            && !t.filler_sent
        {
            consider(t.filler_grace_at_ms);
        }
        if let Some(ref esc) = self.active_escalation {
            if !esc.onset_opened {
                if !esc.filler_sent {
                    consider(esc.filler_grace_at_ms);
                }
                consider(esc.first_clause_deadline_ms);
            }
            consider(Some(esc.total_deadline_ms));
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
            && self.announcement_in_flight.is_none()
            && !self.pending_announcements.is_empty()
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
                self.cancel_all_foreground_silent(delta);
                if self.config.sidecar_asr_enabled {
                    self.record_transcriber_cancel(self.turn_epoch);
                    delta.effects.push(TurnEffect::CancelTranscriberEpoch {
                        turn_epoch: self.turn_epoch,
                    });
                }
                if is_active_owner && ws_epoch == self.ws_epoch {
                    self.active_background_tasks.clear();
                    self.pending_announcements.clear();
                    self.announcement_in_flight = None;
                    delta.effects.push(TurnEffect::CancelDelegation {
                        call_id: None,
                        turn_epoch: self.turn_epoch,
                        user_text: None,
                        tool_call_xml: None,
                        task_id: None,
                        cancel_all: true,
                    });
                    delta.effects.push(TurnEffect::ResetSummaryEpoch {
                        ws_epoch: self.ws_epoch,
                        summary_epoch: u64::MAX,
                    });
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
                self.enqueue_uplink_audio_chunk(now_ms, pcm_16k, inbound_queue_empty, delta);
            }
            TransportIngress::UplinkAudioChunk {
                seq,
                dropped_before,
                pcm_16k,
                capture_ts_ms,
                inbound_queue_empty,
            } => {
                if seq <= self.last_uplink_seq {
                    // Reject non-monotonic or duplicate sequence numbers without silently dropping
                    // by surfacing an explicit protocol-integrity error to the caller.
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
                self.enqueue_uplink_audio_chunk(now_ms, pcm_16k, inbound_queue_empty, delta);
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
        inbound_queue_empty: bool,
        delta: &mut TurnDelta,
    ) {
        self.last_inbound_queue_empty = inbound_queue_empty;
        if self.config.sidecar_asr_enabled
            && self.live_state == P1aLiveState::Listening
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
                self.cancel_all_foreground_silent(delta);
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
                self.active_background_tasks.clear();
                self.pending_announcements.clear();
                self.announcement_in_flight = None;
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

                delta.effects.push(TurnEffect::CancelDelegation {
                    call_id: None,
                    turn_epoch: self.turn_epoch,
                    user_text: None,
                    tool_call_xml: None,
                    task_id: None,
                    cancel_all: true,
                });
                delta.effects.push(TurnEffect::ResetSummaryEpoch {
                    ws_epoch: self.ws_epoch,
                    summary_epoch: u64::MAX,
                });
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
                self.pending_announcements
                    .retain(|ann| ann.task_id != task_id);
                self.active_background_tasks.remove(&task_id);
                self.emit_audit(
                    delta,
                    now_ms,
                    self.last_turn_id,
                    self.turn_epoch.0,
                    DuplexEvent::CancelTaskRequested {
                        task_id: task_id.clone(),
                    },
                );
                delta.effects.push(TurnEffect::CancelDelegation {
                    call_id: None,
                    turn_epoch: self.turn_epoch,
                    user_text: None,
                    tool_call_xml: None,
                    task_id: Some(task_id),
                    cancel_all: false,
                });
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
    // Logical Clock Tick (All 7 Timers Folded Here)
    // ========================================================================

    fn handle_tick(&mut self, now_ms: u64, inbound_queue_empty: bool, delta: &mut TurnDelta) {
        // 1. Side-effect gate confirmation timeouts.
        let expired = self.side_effect_gate.expire_timed_out(now_ms);
        for pending in expired {
            let elapsed_ms = now_ms.saturating_sub(pending.created_at_ms);
            delta
                .egress
                .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                    call_id: pending.call_id.clone(),
                    tool_name: pending.tool_spec.name.clone(),
                    mode: pending.tool_spec.mode,
                    side_effect: pending.tool_spec.side_effect,
                    status: AsyncTaskStatus::TimedOut,
                    turn_epoch: Some(pending.turn_epoch.0),
                    task_id: None,
                    elapsed_ms: Some(elapsed_ms),
                    summary: Some(CANCELLED_TIMEOUT_TOOL_RESPONSE.to_string()),
                    error: Some("confirmation_timeout".to_string()),
                    awaiting_confirmation: false,
                }));
            self.emit_audit(
                delta,
                now_ms,
                pending.turn_id,
                pending.turn_epoch.0,
                DuplexEvent::ToolConfirmationResolved {
                    call_id: pending.call_id.clone(),
                    tool_name: pending.tool_spec.name.clone(),
                    turn_epoch: pending.turn_epoch.0,
                    outcome: ConfirmationOutcome::TimedOut,
                },
            );
            self.emit_audit(
                delta,
                now_ms,
                pending.turn_id,
                pending.turn_epoch.0,
                DuplexEvent::ToolCallCancelled {
                    call_id: pending.call_id.clone(),
                    tool_name: pending.tool_spec.name.clone(),
                    turn_epoch: pending.turn_epoch.0,
                    reason: "confirmation_timeout".to_string(),
                },
            );
            self.record_g1_cancelled(
                delta,
                pending.call_id,
                pending.turn_epoch,
                pending.user_text,
                pending.call.raw_xml,
                CANCELLED_TIMEOUT_TOOL_RESPONSE,
            );
        }

        // 1b. M4 parallel sidecar fail-open timeout fallback to GPU RunPostTurnAsr.
        if let Some(ref mut p) = self.pending_pre_speak
            && p.sidecar_deadline_ms.is_some_and(|dl| now_ms >= dl)
        {
            p.sidecar_deadline_ms = None;
            let cap = self.mint_cap::<RunAsr>(now_ms);
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }));
        }
        if let Some(ref mut p) = self.pending_post_tool_asr
            && p.sidecar_deadline_ms.is_some_and(|dl| now_ms >= dl)
        {
            p.sidecar_deadline_ms = None;
            let cap = self.mint_cap::<RunAsr>(now_ms);
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }));
        }

        // 2. 250 ms filler grace while worker is busy on PostToolAsr (bypass chunk 0 + RegisterExternalFiller).
        if let Some(ref mut p) = self.pending_post_tool_asr
            && !p.filler_sent
            && now_ms
                >= p.grace_started_at_ms
                    .saturating_add(self.config.filler_grace_ms)
        {
            p.filler_sent = true;
            let turn_id = p.trigger.turn_id;
            let turn_epoch = p.trigger.turn_epoch;
            if let Some(mut selected) = self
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
        }

        // 3. 250 ms filler grace during post-tool routing (worker idle -> PlayFillerClip).
        if let Some(ref mut p) = self.pending_post_tool_route
            && !p.filler_sent
            && now_ms
                >= p.grace_started_at_ms
                    .saturating_add(self.config.filler_grace_ms)
        {
            p.filler_sent = true;
            let turn_id = p.trigger.turn_id;
            let turn_epoch = p.trigger.turn_epoch;
            self.trigger_in_worker_tool_filler(now_ms, turn_id, turn_epoch, delta);
        }

        // 4. 250 ms filler grace during active foreground tool execution.
        if let Some(ref mut tool) = self.active_tool
            && !tool.filler_sent
            && tool.filler_grace_at_ms.is_some_and(|at| now_ms >= at)
        {
            tool.filler_sent = true;
            tool.filler_grace_at_ms = None;
            let turn_id = tool.turn_id;
            let turn_epoch = tool.turn_epoch.0;
            self.trigger_in_worker_tool_filler(now_ms, turn_id, turn_epoch, delta);
        }

        // 5. Escalation timers: 250 ms thinking filler, 6 s first-clause fail-open, 30 s total timeout.
        if let Some(esc_check) = self.active_escalation.as_ref() {
            let need_filler = !esc_check.onset_opened
                && !esc_check.filler_sent
                && esc_check.filler_grace_at_ms.is_some_and(|at| now_ms >= at);
            let hit_first_timeout = !esc_check.onset_opened
                && esc_check
                    .first_clause_deadline_ms
                    .is_some_and(|at| now_ms >= at);
            let hit_total_timeout = now_ms >= esc_check.total_deadline_ms;

            if hit_first_timeout {
                if let Some(esc) = self.active_escalation.take() {
                    delta
                        .effects
                        .push(TurnEffect::AbortForeground { cap_id: esc.cap_id });
                    self.escalation_fallback_local(now_ms, esc, "first_clause_timeout", delta);
                }
            } else if hit_total_timeout {
                if let Some(esc) = self.active_escalation.take() {
                    delta
                        .effects
                        .push(TurnEffect::AbortForeground { cap_id: esc.cap_id });
                    if esc.onset_opened {
                        delta.effects.push(TurnEffect::FinishExternalStream {
                            turn_epoch: esc.turn_epoch,
                        });
                        let elapsed_ms = now_ms.saturating_sub(esc.started_at_ms);
                        self.emit_audit(
                            delta,
                            now_ms,
                            esc.turn_id,
                            esc.turn_epoch.0,
                            DuplexEvent::EscalationTotalTimeout {
                                turn_id: esc.turn_id,
                                turn_epoch: esc.turn_epoch.0,
                                context_state: esc.context.as_str().to_string(),
                                elapsed_ms,
                                pushed_clauses: esc.pushed_clauses,
                            },
                        );
                        self.emit_audit(
                            delta,
                            now_ms,
                            esc.turn_id,
                            esc.turn_epoch.0,
                            DuplexEvent::EscalationStreamDone {
                                turn_id: esc.turn_id,
                                turn_epoch: esc.turn_epoch.0,
                                context_state: esc.context.as_str().to_string(),
                                model: self.config.escalation_model.clone(),
                                elapsed_ms,
                                clauses: esc.pushed_clauses,
                                total_chars: esc.total_chars,
                                truncated_at_limit: false,
                                cancelled: true,
                            },
                        );
                    } else {
                        self.escalation_fallback_local(now_ms, esc, "total_timeout", delta);
                    }
                }
            } else if need_filler && let Some(ref mut esc) = self.active_escalation {
                esc.filler_sent = true;
                esc.filler_grace_at_ms = None;
                let turn_id = esc.turn_id;
                let turn_epoch = esc.turn_epoch;
                let context = esc.context;
                let just_barged_in = esc.just_barged_in;
                let elapsed_ms = now_ms.saturating_sub(esc.started_at_ms);
                let obs = RouteObservation {
                    turn_id,
                    turn_epoch,
                    user_text: &esc.user_text,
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

        // 7. Single-writer PendingAnnouncement FIFO after >= 1,000 ms continuous silence.
        if self.config.tools_enabled
            && !self.proactive_speaking_active
            && self.announcement_in_flight.is_none()
            && !self.pending_announcements.is_empty()
            && self.live_state == P1aLiveState::Listening
            && !self.last_is_speech
            && self.bc_pending_chunks == 0
            && let Some(idle_since) = self.idle_since_ms
            && now_ms.saturating_sub(idle_since) >= self.config.announcement_idle_ms
            && let Some(announcement) = self.pending_announcements.pop_front()
        {
            let idle_ms = now_ms.saturating_sub(idle_since);
            let task_id = announcement.task_id.clone();
            self.announcement_in_flight = Some((task_id.clone(), idle_ms));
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
                }));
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
                } else if let Some(pending) = self.pending_pre_speak.take() {
                    self.begin_unified_pre_speak_after_asr(now_ms, pending, None, delta);
                } else if let Some(pending) = self.pending_post_tool_asr.take() {
                    self.begin_post_tool_routing(
                        now_ms,
                        pending.trigger,
                        pending.grace_started_at_ms,
                        pending.filler_sent,
                        delta,
                    );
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
                    && let Some(esc) = self.active_escalation.as_ref()
                    && esc.turn_epoch == turn_epoch
                {
                    let esc = self.active_escalation.take().unwrap();
                    delta
                        .effects
                        .push(TurnEffect::AbortForeground { cap_id: esc.cap_id });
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
            SessionOutcome::SingleToolCallExtracted {
                turn_id,
                turn_epoch,
                tool_name,
                user_text,
                result,
            } => {
                self.handle_single_tool_extracted(
                    now_ms, turn_id, turn_epoch, tool_name, user_text, result, delta,
                );
            }
            SessionOutcome::SummaryJobPolled { job } => {
                if let Some((summary_epoch, job)) = job
                    && self.config.summary_enabled
                    && !self.summary_in_flight
                {
                    self.summary_in_flight = true;
                    delta.effects.push(TurnEffect::ComputeSummary {
                        ws_epoch: self.ws_epoch,
                        summary_epoch,
                        harness: Arc::clone(&self.harness),
                        job,
                    });
                }
            }
            SessionOutcome::SessionSummaryApplied { .. } => {}
            SessionOutcome::HarnessReloaded { .. } => {}
            SessionOutcome::Error { message } => {
                self.step_chunk_in_flight = false;
                self.direct_speak_in_flight = false;
                self.control_action_in_flight = false;
                self.pending_pre_speak = None;
                self.pending_pre_speak_ctx = None;
                self.pending_pre_speak_route = None;
                self.pending_post_tool_asr = None;
                self.pending_post_tool_ctx = None;
                self.pending_post_tool_route = None;
                self.pending_arg_extract = None;
                self.pending_delegation_ctx = None;
                self.announcement_in_flight = None;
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
            let pending = PendingPreSpeakState {
                trigger: pre,
                fallback_rms_db: out.rms_db,
                sidecar_deadline_ms: None,
            };
            // Native M4 seam: if parallel sidecar final transcript already arrived for this
            // turn_id, short-circuit GPU RunPostTurnAsr immediately!
            if let Some(cached) = self.take_valid_m4_transcript(turn_id) {
                delta.effects.push(TurnEffect::Session(
                    SessionAction::CommitExternalTranscript {
                        turn_id,
                        text: cached.text.clone(),
                    },
                ));
                self.begin_unified_pre_speak_after_asr(now_ms, pending, Some(cached), delta);
            } else if self.config.sidecar_asr_enabled {
                delta.effects.push(TurnEffect::PushTranscriberPcm {
                    turn_id,
                    turn_epoch: self.turn_epoch,
                    pcm_16k: Vec::new(),
                    is_utterance_end: true,
                });
                let mut waiting = pending;
                waiting.sidecar_deadline_ms =
                    Some(now_ms.saturating_add(self.config.sidecar_asr_timeout_ms));
                self.pending_pre_speak = Some(waiting);
            } else {
                self.pending_pre_speak = Some(pending);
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
                    self.pending_post_tool_asr = Some(PendingPostToolAsrState {
                        trigger,
                        grace_started_at_ms: now_ms,
                        filler_sent: false,
                        sidecar_deadline_ms: Some(
                            now_ms.saturating_add(self.config.sidecar_asr_timeout_ms),
                        ),
                    });
                } else {
                    self.pending_post_tool_asr = Some(PendingPostToolAsrState {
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

        // Branch 3: Hard barge-in / speak-onset foreground revocation (NEVER touches Backend delegation).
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

        // Branch 4: Pure TurnStateCore-owned idle post-turn ASR scheduling (zero leaked session flags).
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

        // Capture assistant turn PCM into MediaSlab for terminal SpeakDone / BargeInYielded.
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
                // Hard epoch isolation: discard any late sidecar emission from a cancelled epoch.
                if self
                    .cancelled_transcriber_through_epoch
                    .is_some_and(|cancelled| turn_epoch <= cancelled)
                {
                    return;
                }
                if !is_final {
                    // Partial sidecar transcripts are observed non-destructively without committing.
                    return;
                }
                // If PreSpeak is actively awaiting ASR for this turn_id, resolve immediately and
                // short-circuit any fallback GPU RunPostTurnAsr.
                if self
                    .pending_pre_speak
                    .as_ref()
                    .is_some_and(|p| p.trigger.turn_id == turn_id)
                {
                    let pending = self.pending_pre_speak.take().unwrap();
                    delta.effects.push(TurnEffect::Session(
                        SessionAction::CommitExternalTranscript {
                            turn_id,
                            text: transcript.text.clone(),
                        },
                    ));
                    self.begin_unified_pre_speak_after_asr(
                        now_ms,
                        pending,
                        Some(transcript),
                        delta,
                    );
                    return;
                }
                // If PostToolAsr is actively awaiting ASR for this turn_id, resolve immediately.
                if self
                    .pending_post_tool_asr
                    .as_ref()
                    .is_some_and(|p| p.trigger.turn_id == turn_id)
                {
                    let mut pending = self.pending_post_tool_asr.take().unwrap();
                    if pending.trigger.user_text.trim().is_empty() {
                        pending.trigger.user_text = transcript.text.clone();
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
                        pending.trigger,
                        pending.grace_started_at_ms,
                        pending.filler_sent,
                        delta,
                    );
                    return;
                }
                // If an idle ModelTurn ASR slot is armed for this turn_id, commit and disarm now!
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
                // Otherwise cache for upcoming PreSpeakOnset / ModelTurn EOS on the same turn_id.
                if self.m4_final_transcripts.len() >= MAX_M4_TRANSCRIPT_CACHE
                    && let Some(oldest) = self.m4_turn_order.pop_front()
                {
                    self.m4_final_transcripts.remove(&oldest);
                }
                self.m4_final_transcripts
                    .insert(turn_id, (turn_epoch, transcript));
                self.m4_turn_order.push_back(turn_id);
            }
            TranscriptSource::PostTurnGpuAsr => {
                if let Some(pending) = self.pending_pre_speak.take() {
                    self.begin_unified_pre_speak_after_asr(
                        now_ms,
                        pending,
                        Some(transcript),
                        delta,
                    );
                } else if let Some(mut pending) = self.pending_post_tool_asr.take() {
                    if pending.trigger.user_text.trim().is_empty() {
                        pending.trigger.user_text = transcript.text.clone();
                    }
                    self.emit_user_transcript(now_ms, &transcript, delta);
                    self.begin_post_tool_routing(
                        now_ms,
                        pending.trigger,
                        pending.grace_started_at_ms,
                        pending.filler_sent,
                        delta,
                    );
                } else {
                    // Standalone idle post_turn_asr completion (deduplicated if M4 already emitted).
                    self.emit_user_transcript(now_ms, &transcript, delta);
                }
            }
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
        pending: PendingPreSpeakState,
        asr_tr: Option<LiveUserTranscript>,
        delta: &mut TurnDelta,
    ) {
        let pre = pending.trigger;
        let (user_text, asr_ms, asr_audio_ms) = match asr_tr.as_ref() {
            Some(tr) => (tr.text.clone(), tr.asr_ms, tr.audio_ms),
            None => (String::new(), 0.0, 0),
        };
        let (est_audio_ms, mean_rms_db, just_barged_in) =
            self.take_turn_acoustic_snapshot(pending.fallback_rms_db);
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
        self.pending_pre_speak_ctx = Some(PendingPreSpeakContextState {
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
            self.pending_post_tool_ctx = Some(PendingPostToolContextState {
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
                let Some(ctx_state) = self.pending_pre_speak_ctx.take() else {
                    return;
                };
                if ctx_state.route_id != route_id || turn_epoch != self.turn_epoch {
                    return;
                }
                let context = classify_conversation_context_with_harness(
                    &UserUtteranceSignals {
                        text: &ctx_state.user_text,
                        audio_ms: ctx_state.effective_audio_ms,
                        mean_rms_db: ctx_state.mean_rms_db,
                        just_barged_in: ctx_state.just_barged_in,
                    },
                    &self.harness,
                );
                let mut recent_history = self.build_router_history_snippets(&snapshot);
                let mut augment = RouteContextAugment::default();
                self.policy.augment_route_context(
                    &RouteObservation {
                        turn_id: ctx_state.trigger.turn_id,
                        turn_epoch,
                        user_text: &ctx_state.user_text,
                        context,
                        just_barged_in: ctx_state.just_barged_in,
                        recent_history: &recent_history,
                    },
                    &mut augment,
                );
                recent_history.extend(augment.into_snippets());

                let req = ToolRouteRequest {
                    user_text: ctx_state.user_text.clone(),
                    recent_history: recent_history.clone(),
                    candidate_tool: None,
                    catalog: self.build_tool_catalog(),
                    unified_mode: true,
                    allow_escalation: self.config.escalation_enabled,
                    allow_background_delegation: self.config.tools_enabled
                        && self.config.background_delegation_enabled,
                };
                self.pending_pre_speak_route = Some(PendingPreSpeakRouteState {
                    route_id,
                    trigger: ctx_state.trigger,
                    user_text: ctx_state.user_text,
                    asr_ms: ctx_state.asr_ms,
                    context,
                    just_barged_in: ctx_state.just_barged_in,
                    h_t_dim: ctx_state.h_t_dim,
                    h_t_l2_norm: ctx_state.h_t_l2_norm,
                    recent_history,
                });
                if self.config.tool_router_enabled {
                    delta.effects.push(TurnEffect::RouteTurn {
                        route_id,
                        turn_epoch,
                        harness: Arc::clone(&self.harness),
                        req,
                    });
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
                let Some(ctx_state) = self.pending_post_tool_ctx.take() else {
                    return;
                };
                if ctx_state.route_id != route_id || turn_epoch != self.turn_epoch {
                    return;
                }
                let mut recent_history = self.build_router_history_snippets(&snapshot);
                let mut augment = RouteContextAugment::default();
                self.policy.augment_route_context(
                    &RouteObservation {
                        turn_id: ctx_state.trigger.turn_id,
                        turn_epoch,
                        user_text: &ctx_state.trigger.user_text,
                        context: ConversationContext::Casual,
                        just_barged_in: self.last_turn_barged_in,
                        recent_history: &recent_history,
                    },
                    &mut augment,
                );
                recent_history.extend(augment.into_snippets());
                let req = ToolRouteRequest {
                    user_text: ctx_state.trigger.user_text.clone(),
                    recent_history,
                    candidate_tool: Some(ctx_state.trigger.call.name.clone()),
                    catalog: self.build_tool_catalog(),
                    ..ToolRouteRequest::default()
                };
                self.pending_post_tool_route = Some(PendingPostToolRouteState {
                    route_id,
                    trigger: ctx_state.trigger,
                    grace_started_at_ms: ctx_state.grace_started_at_ms,
                    filler_sent: ctx_state.filler_sent,
                });
                delta.effects.push(TurnEffect::RouteTurn {
                    route_id,
                    turn_epoch,
                    harness: Arc::clone(&self.harness),
                    req,
                });
            }
            ContextPurpose::ForegroundEscalation { cap_id, turn_epoch } => {
                let Some(esc) = self.active_escalation.as_mut() else {
                    return;
                };
                if esc.cap_id != cap_id
                    || esc.turn_epoch != turn_epoch
                    || turn_epoch != self.turn_epoch
                {
                    return;
                }
                esc.awaiting_context = false;
                let req = EscalationRequest {
                    turn_epoch: turn_epoch.0,
                    user_text: esc.user_text.clone(),
                    session_summary: snapshot.session_summary,
                    recent_entries: snapshot.recent_entries,
                    max_chars: self.config.escalation_max_chars,
                    context: esc.context,
                    just_barged_in: esc.just_barged_in,
                };
                let cap = ActionCap::mint(CapStamp {
                    cap_id,
                    ws_epoch: self.ws_epoch,
                    turn_epoch,
                    summary_epoch: self.summary_epoch,
                    issued_at_ms: now_ms,
                });
                delta.effects.push(TurnEffect::StartEscalation {
                    cap,
                    harness: Arc::clone(&self.harness),
                    req,
                });
            }
            ContextPurpose::BackendDelegation { cap_id, turn_epoch } => {
                let Some(pending) = self.pending_delegation_ctx.take() else {
                    return;
                };
                if pending.cap_id != cap_id {
                    return;
                }
                let cap = ActionCap::mint(CapStamp {
                    cap_id,
                    ws_epoch: self.ws_epoch,
                    turn_epoch,
                    summary_epoch: self.summary_epoch,
                    issued_at_ms: now_ms,
                });
                let recent_entries = snapshot
                    .recent_entries
                    .into_iter()
                    .rev()
                    .take(MAX_BACKEND_HISTORY_TURNS)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                delta.effects.push(TurnEffect::SubmitDelegation {
                    cap,
                    harness: Arc::clone(&self.harness),
                    spec: DelegationSpec {
                        call_id: pending.call_id,
                        tool_name: pending.tool_name,
                        is_builtin_delegation: true,
                        goal: pending.goal,
                        user_text: pending.user_text,
                        tool_call_xml: pending.tool_call_xml,
                        side_effect: pending.side_effect,
                        arguments: pending.arguments,
                        session_summary: snapshot.session_summary,
                        recent_entries,
                    },
                });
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

        // Case A: UnifiedPreSpeak route decision.
        if self
            .pending_pre_speak_route
            .as_ref()
            .is_some_and(|r| r.route_id == route_id)
        {
            let route = self.pending_pre_speak_route.take().unwrap();
            let target = decision.unified_target();
            let resolved_route = match &target {
                UnifiedRouteTarget::FrontDirect => "front_direct".to_string(),
                UnifiedRouteTarget::EscalateForeground => "escalate_foreground".to_string(),
                UnifiedRouteTarget::Tool(name) => format!("tool:{name}"),
            };
            let h_t_ref = (!route.trigger.onset_h_t.is_empty()).then(|| {
                self.media_slab
                    .insert_f32(MediaKind::OnsetHiddenF32, route.trigger.onset_h_t)
            });
            self.emit_audit_with_media(
                delta,
                now_ms,
                route.trigger.turn_id,
                turn_epoch.0,
                DuplexEvent::UnifiedRouteResolved {
                    turn_id: route.trigger.turn_id,
                    turn_epoch: turn_epoch.0,
                    chunk_index: route.trigger.chunk_index,
                    user_text: route.user_text.clone(),
                    asr_ms: route.asr_ms,
                    raw_choice: decision.raw_choice.clone(),
                    resolved_route: resolved_route.clone(),
                    context_state: Some(route.context.as_str().to_string()),
                    selected_tool: decision.selected_tool.clone(),
                    escalate_foreground: decision.escalate_foreground,
                    confidence: decision.confidence,
                    probabilities: decision.probabilities.clone(),
                    router_latency_ms: decision.latency_ms,
                    fallback_reason: decision.fallback_reason.clone(),
                    h_t_dim: route.h_t_dim,
                    h_t_l2_norm: route.h_t_l2_norm,
                },
                h_t_ref,
            );
            self.policy
                .on_transition(&TurnTransitionEvent::RouteResolved {
                    turn_id: route.trigger.turn_id,
                    turn_epoch,
                    resolved_route: &resolved_route,
                    context: route.context,
                });

            if let Some(detail_code) = classify_tool_router_interface_mismatch(&decision) {
                self.emit_audit(
                    delta,
                    now_ms,
                    route.trigger.turn_id,
                    turn_epoch.0,
                    DuplexEvent::InterfaceMismatch {
                        turn_id: route.trigger.turn_id,
                        turn_epoch: turn_epoch.0,
                        mismatch_kind: InterfaceMismatchKind::ToolRouterParseError,
                        detail_code: detail_code.to_string(),
                    },
                );
            }

            let _ = &route.recent_history;
            match target {
                UnifiedRouteTarget::EscalateForeground if self.config.escalation_enabled => {
                    self.start_escalation(
                        now_ms,
                        route.trigger.turn_id,
                        turn_epoch,
                        route.user_text,
                        route.context,
                        route.just_barged_in,
                        delta,
                    );
                }
                UnifiedRouteTarget::Tool(selected_name)
                    if self.config.tools_enabled
                        && self.tool_specs.contains_key(&selected_name) =>
                {
                    let call_id = format!("tc-{}-{}", turn_epoch.0, route.trigger.turn_id);
                    self.prepare_routed_tool_call(
                        now_ms,
                        route.trigger.turn_id,
                        turn_epoch,
                        call_id,
                        &selected_name,
                        route.user_text,
                        delta,
                    );
                }
                UnifiedRouteTarget::Tool(_) if self.config.tools_enabled => {
                    self.emit_audit(
                        delta,
                        now_ms,
                        route.trigger.turn_id,
                        turn_epoch.0,
                        DuplexEvent::InterfaceMismatch {
                            turn_id: route.trigger.turn_id,
                            turn_epoch: turn_epoch.0,
                            mismatch_kind: InterfaceMismatchKind::UnknownToolName,
                            detail_code: "routed_tool_unregistered".to_string(),
                        },
                    );
                    self.direct_speak_in_flight = true;
                    let cap = self.mint_cap::<SpeakCommit>(now_ms);
                    delta
                        .effects
                        .push(TurnEffect::Session(SessionAction::SpeakDirectFallback {
                            cap,
                            user_text: route.user_text,
                        }));
                }
                UnifiedRouteTarget::FrontDirect
                | UnifiedRouteTarget::EscalateForeground
                | UnifiedRouteTarget::Tool(_) => {
                    self.direct_speak_in_flight = true;
                    let cap = self.mint_cap::<SpeakCommit>(now_ms);
                    delta
                        .effects
                        .push(TurnEffect::Session(SessionAction::SpeakDirectFallback {
                            cap,
                            user_text: route.user_text,
                        }));
                }
            }
            return;
        }

        // Case B: PostArbitrate / TwoStage route decision.
        if self
            .pending_post_tool_route
            .as_ref()
            .is_some_and(|r| r.route_id == route_id)
        {
            let route = self.pending_post_tool_route.take().unwrap();
            let trigger = route.trigger;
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

    #[allow(clippy::too_many_arguments)]
    fn prepare_routed_tool_call(
        &mut self,
        now_ms: u64,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        call_id: String,
        selected_name: &str,
        user_text: String,
        delta: &mut TurnDelta,
    ) {
        if selected_name == DELEGATE_BACKGROUND_TOOL_NAME {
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
        if let Some(spec) = spec_opt {
            self.pending_arg_extract = Some(PendingArgExtractState {
                turn_id,
                turn_epoch,
                call_id,
                tool_name: selected_name.to_string(),
                user_text: user_text.clone(),
            });
            delta
                .effects
                .push(TurnEffect::Session(SessionAction::ExtractSingleToolCall {
                    turn_id,
                    turn_epoch,
                    tool_spec: spec,
                    user_text,
                }));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_single_tool_extracted(
        &mut self,
        now_ms: u64,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        tool_name: String,
        user_text: String,
        result: std::result::Result<Option<ParsedToolCall>, String>,
        delta: &mut TurnDelta,
    ) {
        let Some(pending) = self.pending_arg_extract.take() else {
            return;
        };
        if pending.turn_epoch != turn_epoch || turn_epoch != self.turn_epoch {
            return;
        }
        let call = match result {
            Ok(Some(extracted)) => extracted,
            Ok(None) => {
                let args = BTreeMap::new();
                ParsedToolCall {
                    raw_xml: format_lfm3_tool_call_xml(&tool_name, &args),
                    name: tool_name,
                    arguments: args,
                }
            }
            Err(_) => {
                self.emit_audit(
                    delta,
                    now_ms,
                    turn_id,
                    turn_epoch.0,
                    DuplexEvent::InterfaceMismatch {
                        turn_id,
                        turn_epoch: turn_epoch.0,
                        mismatch_kind: InterfaceMismatchKind::ToolArgSchemaMismatch,
                        detail_code: "arg_extraction_error".to_string(),
                    },
                );
                let args = BTreeMap::new();
                ParsedToolCall {
                    raw_xml: format_lfm3_tool_call_xml(&pending.tool_name, &args),
                    name: pending.tool_name,
                    arguments: args,
                }
            }
        };
        self.execute_tool_trigger(
            now_ms,
            ForegroundToolTrigger {
                call_id: pending.call_id,
                turn_epoch: turn_epoch.0,
                turn_id: pending.turn_id,
                user_text: if user_text.is_empty() {
                    pending.user_text
                } else {
                    user_text
                },
                call,
            },
            delta,
        );
    }

    // ========================================================================
    // Side-Effect Gate, Foreground Tool Dispatch & Backend Delegation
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
                    delta,
                );
            }
            ToolSideEffect::Mutating => {
                let summary = trigger.call.concise_summary();
                let expires_at_ms = now_ms.saturating_add(self.config.confirmation_timeout_ms);
                self.side_effect_gate.park(LogicalPendingConfirmation {
                    call_id: trigger.call_id.clone(),
                    turn_id: trigger.turn_id,
                    turn_epoch: TurnEpoch(trigger.turn_epoch),
                    user_text: trigger.user_text,
                    tool_spec: spec.clone(),
                    call: trigger.call,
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

    fn handle_confirm_tool(
        &mut self,
        now_ms: u64,
        call_id: &str,
        approved: bool,
        delta: &mut TurnDelta,
    ) {
        match self.side_effect_gate.resolve(call_id, approved, now_ms) {
            LogicalConfirmResolution::Approved(pending) => {
                let elapsed_ms = now_ms.saturating_sub(pending.created_at_ms);
                if pending.turn_epoch != self.turn_epoch {
                    self.emit_audit(
                        delta,
                        now_ms,
                        pending.turn_id,
                        self.turn_epoch.0,
                        DuplexEvent::ToolConfirmationResolved {
                            call_id: pending.call_id.clone(),
                            tool_name: pending.tool_spec.name.clone(),
                            turn_epoch: pending.turn_epoch.0,
                            outcome: ConfirmationOutcome::StaleEpoch,
                        },
                    );
                    self.emit_audit(
                        delta,
                        now_ms,
                        pending.turn_id,
                        self.turn_epoch.0,
                        DuplexEvent::ToolCallCancelled {
                            call_id: pending.call_id.clone(),
                            tool_name: pending.tool_spec.name.clone(),
                            turn_epoch: pending.turn_epoch.0,
                            reason: "stale_turn_epoch".to_string(),
                        },
                    );
                    self.record_g1_cancelled(
                        delta,
                        pending.call_id.clone(),
                        pending.turn_epoch,
                        pending.user_text,
                        pending.call.raw_xml,
                        CANCELLED_BARGE_IN_TOOL_RESPONSE,
                    );
                    delta
                        .egress
                        .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                            call_id: pending.call_id,
                            tool_name: pending.tool_spec.name,
                            mode: pending.tool_spec.mode,
                            side_effect: pending.tool_spec.side_effect,
                            status: AsyncTaskStatus::Cancelled,
                            turn_epoch: Some(pending.turn_epoch.0),
                            task_id: None,
                            elapsed_ms: Some(elapsed_ms),
                            summary: Some("confirmation arrived after turn epoch changed".into()),
                            error: None,
                            awaiting_confirmation: false,
                        }));
                    return;
                }
                if !self.tool_specs.contains_key(&pending.tool_spec.name) {
                    self.emit_audit(
                        delta,
                        now_ms,
                        pending.turn_id,
                        pending.turn_epoch.0,
                        DuplexEvent::InterfaceMismatch {
                            turn_id: pending.turn_id,
                            turn_epoch: pending.turn_epoch.0,
                            mismatch_kind: InterfaceMismatchKind::UnknownToolName,
                            detail_code: "confirmed_tool_unregistered".to_string(),
                        },
                    );
                    self.emit_audit(
                        delta,
                        now_ms,
                        pending.turn_id,
                        pending.turn_epoch.0,
                        DuplexEvent::ToolCallCancelled {
                            call_id: pending.call_id.clone(),
                            tool_name: pending.tool_spec.name.clone(),
                            turn_epoch: pending.turn_epoch.0,
                            reason: "confirmed_tool_unregistered".to_string(),
                        },
                    );
                    delta
                        .egress
                        .push(TransportEgress::Control(P1aServerMessage::error(format!(
                            "confirmed tool {:?} is no longer registered",
                            pending.tool_spec.name
                        ))));
                    return;
                }
                self.emit_audit(
                    delta,
                    now_ms,
                    pending.turn_id,
                    pending.turn_epoch.0,
                    DuplexEvent::ToolConfirmationResolved {
                        call_id: pending.call_id.clone(),
                        tool_name: pending.tool_spec.name.clone(),
                        turn_epoch: pending.turn_epoch.0,
                        outcome: ConfirmationOutcome::Approved,
                    },
                );
                self.dispatch_approved_tool(
                    now_ms,
                    pending.call_id,
                    pending.turn_id,
                    pending.turn_epoch,
                    pending.user_text,
                    pending.call,
                    pending.tool_spec,
                    delta,
                );
            }
            LogicalConfirmResolution::Rejected {
                pending,
                cancelled_response,
            } => {
                let elapsed_ms = now_ms.saturating_sub(pending.created_at_ms);
                self.emit_audit(
                    delta,
                    now_ms,
                    pending.turn_id,
                    pending.turn_epoch.0,
                    DuplexEvent::ToolConfirmationResolved {
                        call_id: pending.call_id.clone(),
                        tool_name: pending.tool_spec.name.clone(),
                        turn_epoch: pending.turn_epoch.0,
                        outcome: ConfirmationOutcome::Rejected,
                    },
                );
                self.emit_audit(
                    delta,
                    now_ms,
                    pending.turn_id,
                    pending.turn_epoch.0,
                    DuplexEvent::ToolCallCancelled {
                        call_id: pending.call_id.clone(),
                        tool_name: pending.tool_spec.name.clone(),
                        turn_epoch: pending.turn_epoch.0,
                        reason: "user_rejected".to_string(),
                    },
                );
                self.record_g1_cancelled(
                    delta,
                    pending.call_id.clone(),
                    pending.turn_epoch,
                    pending.user_text,
                    pending.call.raw_xml,
                    cancelled_response,
                );
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                        call_id: pending.call_id,
                        tool_name: pending.tool_spec.name,
                        mode: pending.tool_spec.mode,
                        side_effect: pending.tool_spec.side_effect,
                        status: AsyncTaskStatus::Cancelled,
                        turn_epoch: Some(pending.turn_epoch.0),
                        task_id: None,
                        elapsed_ms: Some(elapsed_ms),
                        summary: Some(cancelled_response.to_string()),
                        error: None,
                        awaiting_confirmation: false,
                    }));
            }
            LogicalConfirmResolution::TimedOut {
                pending,
                cancelled_response,
            } => {
                let elapsed_ms = now_ms.saturating_sub(pending.created_at_ms);
                self.emit_audit(
                    delta,
                    now_ms,
                    pending.turn_id,
                    pending.turn_epoch.0,
                    DuplexEvent::ToolConfirmationResolved {
                        call_id: pending.call_id.clone(),
                        tool_name: pending.tool_spec.name.clone(),
                        turn_epoch: pending.turn_epoch.0,
                        outcome: ConfirmationOutcome::TimedOut,
                    },
                );
                self.emit_audit(
                    delta,
                    now_ms,
                    pending.turn_id,
                    pending.turn_epoch.0,
                    DuplexEvent::ToolCallCancelled {
                        call_id: pending.call_id.clone(),
                        tool_name: pending.tool_spec.name.clone(),
                        turn_epoch: pending.turn_epoch.0,
                        reason: "confirmation_timeout".to_string(),
                    },
                );
                self.record_g1_cancelled(
                    delta,
                    pending.call_id.clone(),
                    pending.turn_epoch,
                    pending.user_text,
                    pending.call.raw_xml,
                    cancelled_response,
                );
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                        call_id: pending.call_id,
                        tool_name: pending.tool_spec.name,
                        mode: pending.tool_spec.mode,
                        side_effect: pending.tool_spec.side_effect,
                        status: AsyncTaskStatus::TimedOut,
                        turn_epoch: Some(pending.turn_epoch.0),
                        task_id: None,
                        elapsed_ms: Some(elapsed_ms),
                        summary: Some(cancelled_response.to_string()),
                        error: Some("confirmation_timeout".to_string()),
                        awaiting_confirmation: false,
                    }));
            }
            LogicalConfirmResolution::AlreadyConsumed => {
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
            LogicalConfirmResolution::NotFound => {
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
        delta: &mut TurnDelta,
    ) {
        if call.name == CANCEL_BACKGROUND_TASK_TOOL_NAME {
            let target_id = call
                .arguments
                .get("task_id")
                .map(String::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            if let Some(ref tid) = target_id {
                self.pending_announcements.retain(|a| a.task_id != *tid);
                self.active_background_tasks.remove(tid);
            }
            delta.effects.push(TurnEffect::CancelDelegation {
                call_id: Some(call_id),
                turn_epoch,
                user_text: Some(user_text),
                tool_call_xml: Some(call.raw_xml),
                task_id: target_id,
                cancel_all: false,
            });
            return;
        }

        if call.name == DELEGATE_BACKGROUND_TOOL_NAME || spec.mode == ToolExecMode::Background {
            if call.name == DELEGATE_BACKGROUND_TOOL_NAME {
                let goal = call
                    .arguments
                    .get("goal")
                    .or_else(|| call.arguments.get("query"))
                    .or_else(|| call.arguments.get("prompt"))
                    .or_else(|| call.arguments.get("task"))
                    .cloned()
                    .unwrap_or_else(|| user_text.clone());
                let cap_id = self.next_cap_id;
                self.next_cap_id = self.next_cap_id.saturating_add(1);
                self.pending_delegation_ctx = Some(PendingDelegationContextState {
                    cap_id,
                    call_id,
                    tool_name: spec.name,
                    side_effect: spec.side_effect,
                    goal,
                    user_text,
                    tool_call_xml: call.raw_xml,
                    arguments: call.arguments,
                });
                delta.effects.push(TurnEffect::Session(
                    SessionAction::FetchConversationContext {
                        purpose: ContextPurpose::BackendDelegation { cap_id, turn_epoch },
                        max_turns: MAX_BACKEND_HISTORY_TURNS,
                    },
                ));
            } else {
                let cap = self.mint_cap::<DelegationSubmit>(now_ms);
                delta.effects.push(TurnEffect::SubmitDelegation {
                    cap,
                    harness: Arc::clone(&self.harness),
                    spec: DelegationSpec {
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
                    },
                });
            }
            return;
        }

        // Foreground tool execution gated by linear ActionCap<ToolInvoke>.
        if let Some(prev) = self.active_tool.take() {
            delta.effects.push(TurnEffect::AbortForeground {
                cap_id: prev.cap_id,
            });
        }
        let cap = self.mint_cap::<ToolInvoke>(now_ms);
        let cap_id = cap.stamp().cap_id;
        let summary = call.concise_summary();
        let raw_xml = call.raw_xml.clone();
        self.active_tool = Some(ActiveForegroundToolState {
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
                tool_name: spec.name,
                turn_epoch: turn_epoch.0,
            },
        );
        delta
            .effects
            .push(TurnEffect::InvokeTool { cap, call_id, call });
    }

    fn handle_tool_finished(
        &mut self,
        now_ms: u64,
        receipt: CapReceipt<ToolInvoke>,
        call_id: String,
        result: std::result::Result<String, String>,
        delta: &mut TurnDelta,
    ) {
        let stamp = receipt.stamp();
        let active = if self
            .active_tool
            .as_ref()
            .is_some_and(|a| a.call_id == call_id)
        {
            self.active_tool.take()
        } else {
            None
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

        self.g1_closed_calls.insert(a.call_id.clone());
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
        receipt: CapReceipt<DelegationSubmit>,
        call_id: String,
        tool_name: String,
        side_effect: ToolSideEffect,
        user_text: String,
        tool_call_xml: String,
        result: std::result::Result<(String, String), String>,
        delta: &mut TurnDelta,
    ) {
        let turn_epoch = receipt.stamp().turn_epoch;
        let elapsed_ms = now_ms.saturating_sub(receipt.stamp().issued_at_ms);
        match result {
            Ok((task_id, ack_text)) => {
                self.active_background_tasks.insert(task_id.clone());
                self.g1_closed_calls.insert(call_id.clone());
                delta
                    .egress
                    .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                        call_id: call_id.clone(),
                        tool_name: tool_name.clone(),
                        mode: ToolExecMode::Background,
                        side_effect,
                        status: AsyncTaskStatus::Completed,
                        turn_epoch: Some(turn_epoch.0),
                        task_id: Some(task_id.clone()),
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
                        task_id,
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
                self.g1_closed_calls.insert(call_id.clone());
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
        call_id: Option<String>,
        turn_epoch: TurnEpoch,
        user_text: Option<String>,
        tool_call_xml: Option<String>,
        requested_task_id: Option<String>,
        cancelled_event: Option<P1aServerMessage>,
        delta: &mut TurnDelta,
    ) {
        if let Some(P1aServerMessage::BackgroundTaskEvent { ref task_id, .. }) = cancelled_event {
            self.active_background_tasks.remove(task_id);
            self.pending_announcements
                .retain(|ann| ann.task_id != *task_id);
        }

        let Some(call_id) = call_id else {
            // Direct client `CancelTask` control path.
            if let Some(ev) = cancelled_event {
                delta.egress.push(TransportEgress::Control(ev));
            } else if let Some(tid) = requested_task_id {
                delta
                    .egress
                    .push(TransportEgress::Control(default_cancel_task_ack(tid)));
            }
            return;
        };

        // Tool-invoked `cancel_background_task` path.
        let resp_text = match &cancelled_event {
            Some(P1aServerMessage::BackgroundTaskEvent { task_id, .. }) => {
                format!("已取消后台任务 {task_id}。")
            }
            _ => match requested_task_id.as_deref() {
                Some(id) => format!("没有找到正在运行的后台任务 {id}。"),
                None => "当前没有正在运行的后台任务。".to_string(),
            },
        };
        let resolved_task_id = match &cancelled_event {
            Some(P1aServerMessage::BackgroundTaskEvent { task_id, .. }) => Some(task_id.clone()),
            _ => requested_task_id,
        };
        if let Some(ev) = cancelled_event {
            delta.egress.push(TransportEgress::Control(ev));
        }
        self.g1_closed_calls.insert(call_id.clone());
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
        task_id: String,
        tool_name: Option<String>,
        status: AsyncTaskStatus,
        elapsed_ms: u64,
        announcement: Option<PendingAnnouncement>,
        delta: &mut TurnDelta,
    ) {
        self.active_background_tasks.remove(&task_id);
        self.emit_audit(
            delta,
            now_ms,
            self.last_turn_id,
            self.turn_epoch.0,
            DuplexEvent::BackgroundTaskSettled {
                task_id,
                tool_name,
                status,
                elapsed_ms,
            },
        );
        if let Some(ann) = announcement {
            if self.pending_announcements.len() >= MAX_PENDING_ANNOUNCEMENTS {
                self.pending_announcements.pop_front();
            }
            self.pending_announcements.push_back(ann);
        }
    }

    // ========================================================================
    // Foreground Model Escalation (Phase 1 + Linear ExternalStreamTicket Phase 2)
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn start_escalation(
        &mut self,
        now_ms: u64,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        user_text: String,
        context: ConversationContext,
        just_barged_in: bool,
        delta: &mut TurnDelta,
    ) {
        if let Some(prev) = self.active_escalation.take() {
            delta.effects.push(TurnEffect::AbortForeground {
                cap_id: prev.cap_id,
            });
        }
        let cap_id = self.next_cap_id;
        self.next_cap_id = self.next_cap_id.saturating_add(1);
        let allow_filler =
            self.config.escalation_filler_enabled && context.should_play_thinking_filler();
        let first_timeout = self.config.escalation_first_clause_ms.max(100);
        let total_timeout = self.config.escalation_total_ms.max(first_timeout);
        self.active_escalation = Some(ActiveEscalationState {
            cap_id,
            turn_id,
            turn_epoch,
            user_text,
            context,
            just_barged_in,
            started_at_ms: now_ms,
            filler_grace_at_ms: allow_filler
                .then(|| now_ms.saturating_add(self.config.escalation_filler_grace_ms)),
            first_clause_deadline_ms: Some(now_ms.saturating_add(first_timeout)),
            total_deadline_ms: now_ms.saturating_add(total_timeout),
            filler_sent: false,
            onset_opened: false,
            pushed_clauses: 0,
            total_chars: 0,
            awaiting_context: true,
        });
        delta.effects.push(TurnEffect::Session(
            SessionAction::FetchConversationContext {
                purpose: ContextPurpose::ForegroundEscalation { cap_id, turn_epoch },
                max_turns: MAX_ESCALATION_HISTORY_TURNS,
            },
        ));
    }

    fn handle_escalation_stream(
        &mut self,
        now_ms: u64,
        stamp: CapStamp,
        event: EscalationStreamEvent,
        delta: &mut TurnDelta,
    ) {
        if stamp.turn_epoch != self.turn_epoch {
            return;
        }
        let Some(esc_check) = self.active_escalation.as_ref() else {
            return;
        };
        if esc_check.cap_id != stamp.cap_id {
            return;
        }

        match event {
            EscalationStreamEvent::ParseError(detail_code) => {
                let turn_id = esc_check.turn_id;
                let turn_epoch = esc_check.turn_epoch.0;
                self.emit_audit(
                    delta,
                    now_ms,
                    turn_id,
                    turn_epoch,
                    DuplexEvent::InterfaceMismatch {
                        turn_id,
                        turn_epoch,
                        mismatch_kind: InterfaceMismatchKind::MagpieSseParseError,
                        detail_code: detail_code.to_string(),
                    },
                );
            }
            EscalationStreamEvent::Clause(clause) => {
                let trimmed = clause.trim().to_string();
                if trimmed.is_empty() {
                    return;
                }
                let (
                    onset_now,
                    turn_id,
                    turn_epoch,
                    user_text,
                    context_str,
                    first_clause_ms,
                    filler_sent,
                ) = {
                    let esc = self.active_escalation.as_mut().unwrap();
                    if !esc.onset_opened {
                        esc.onset_opened = true;
                        esc.filler_grace_at_ms = None;
                        esc.first_clause_deadline_ms = None;
                        esc.pushed_clauses = 1;
                        esc.total_chars = trimmed.chars().count();
                        (
                            true,
                            esc.turn_id,
                            esc.turn_epoch,
                            esc.user_text.clone(),
                            esc.context.as_str().to_string(),
                            now_ms.saturating_sub(esc.started_at_ms),
                            esc.filler_sent,
                        )
                    } else {
                        esc.pushed_clauses = esc.pushed_clauses.saturating_add(1);
                        esc.total_chars = esc.total_chars.saturating_add(trimmed.chars().count());
                        (
                            false,
                            esc.turn_id,
                            esc.turn_epoch,
                            String::new(),
                            String::new(),
                            0,
                            false,
                        )
                    }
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
            EscalationStreamEvent::Done {
                total_chars,
                truncated_at_limit,
            } => {
                let esc = self.active_escalation.take().unwrap();
                if !esc.onset_opened {
                    self.escalation_fallback_local(now_ms, esc, "empty_stream", delta);
                } else {
                    let elapsed_ms = now_ms.saturating_sub(esc.started_at_ms);
                    delta.effects.push(TurnEffect::FinishExternalStream {
                        turn_epoch: esc.turn_epoch,
                    });
                    self.emit_audit(
                        delta,
                        now_ms,
                        esc.turn_id,
                        esc.turn_epoch.0,
                        DuplexEvent::EscalationStreamDone {
                            turn_id: esc.turn_id,
                            turn_epoch: esc.turn_epoch.0,
                            context_state: esc.context.as_str().to_string(),
                            model: self.config.escalation_model.clone(),
                            elapsed_ms,
                            clauses: esc.pushed_clauses,
                            total_chars: esc.total_chars.max(total_chars),
                            truncated_at_limit,
                            cancelled: false,
                        },
                    );
                }
            }
            EscalationStreamEvent::Error(err) => {
                let esc = self.active_escalation.take().unwrap();
                if is_escalation_sse_parse_error(&err) {
                    self.emit_audit(
                        delta,
                        now_ms,
                        esc.turn_id,
                        esc.turn_epoch.0,
                        DuplexEvent::InterfaceMismatch {
                            turn_id: esc.turn_id,
                            turn_epoch: esc.turn_epoch.0,
                            mismatch_kind: InterfaceMismatchKind::MagpieSseParseError,
                            detail_code: "stream_decode_error".to_string(),
                        },
                    );
                }
                if !esc.onset_opened {
                    self.escalation_fallback_local(now_ms, esc, &err, delta);
                } else {
                    let elapsed_ms = now_ms.saturating_sub(esc.started_at_ms);
                    self.emit_audit(
                        delta,
                        now_ms,
                        esc.turn_id,
                        esc.turn_epoch.0,
                        DuplexEvent::EscalationStreamErrorAfterOnset {
                            turn_id: esc.turn_id,
                            turn_epoch: esc.turn_epoch.0,
                            context_state: esc.context.as_str().to_string(),
                            error: err,
                            pushed_clauses: esc.pushed_clauses,
                        },
                    );
                    delta.effects.push(TurnEffect::FinishExternalStream {
                        turn_epoch: esc.turn_epoch,
                    });
                    self.emit_audit(
                        delta,
                        now_ms,
                        esc.turn_id,
                        esc.turn_epoch.0,
                        DuplexEvent::EscalationStreamDone {
                            turn_id: esc.turn_id,
                            turn_epoch: esc.turn_epoch.0,
                            context_state: esc.context.as_str().to_string(),
                            model: self.config.escalation_model.clone(),
                            elapsed_ms,
                            clauses: esc.pushed_clauses,
                            total_chars: esc.total_chars,
                            truncated_at_limit: false,
                            cancelled: false,
                        },
                    );
                }
            }
        }
    }

    fn escalation_fallback_local(
        &mut self,
        now_ms: u64,
        esc: ActiveEscalationState,
        reason: &str,
        delta: &mut TurnDelta,
    ) {
        let elapsed_ms = now_ms.saturating_sub(esc.started_at_ms);
        self.emit_audit(
            delta,
            now_ms,
            esc.turn_id,
            esc.turn_epoch.0,
            DuplexEvent::EscalationFallbackLocal {
                turn_id: esc.turn_id,
                turn_epoch: esc.turn_epoch.0,
                context_state: esc.context.as_str().to_string(),
                model: self.config.escalation_model.clone(),
                reason: reason.to_string(),
                elapsed_ms,
                filler_sent: esc.filler_sent,
                user_text: esc.user_text.clone(),
            },
        );
        let cap = self.mint_cap::<SpeakCommit>(now_ms);
        delta
            .effects
            .push(TurnEffect::Session(SessionAction::SpeakDirectFallback {
                cap,
                user_text: esc.user_text,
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

    fn cancel_foreground_for_new_turn(&mut self, delta: &mut TurnDelta, always_cancel_esc: bool) {
        self.pending_pre_speak = None;
        self.pending_pre_speak_ctx = None;
        self.pending_pre_speak_route = None;
        self.pending_post_tool_asr = None;
        self.pending_post_tool_ctx = None;
        self.pending_post_tool_route = None;
        self.pending_arg_extract = None;
        if let Some(prev) = self.active_tool.take() {
            delta.effects.push(TurnEffect::AbortForeground {
                cap_id: prev.cap_id,
            });
        }
        if always_cancel_esc && let Some(prev) = self.active_escalation.take() {
            delta.effects.push(TurnEffect::AbortForeground {
                cap_id: prev.cap_id,
            });
        }
    }

    fn cancel_all_foreground_silent(&mut self, delta: &mut TurnDelta) {
        self.cancel_foreground_for_new_turn(delta, true);
        self.pending_delegation_ctx = None;
        self.side_effect_gate.cancel_all_silent();
    }

    /// Hard barge-in / speak-onset revocation: aborts foreground tool, aborts foreground model
    /// escalation, and cancels stale `SideEffectGate` confirmations with G1 `<tool_response>`
    /// pairing. NEVER touches `Backend delegation` tasks or `pending_announcements`!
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

        self.pending_pre_speak = None;
        self.pending_pre_speak_ctx = None;
        self.pending_pre_speak_route = None;
        self.pending_post_tool_asr = None;
        self.pending_post_tool_ctx = None;
        self.pending_post_tool_route = None;
        self.pending_arg_extract = None;

        // 1. Cancel any active foreground Model escalation.
        if let Some(esc) = self.active_escalation.take() {
            delta
                .effects
                .push(TurnEffect::AbortForeground { cap_id: esc.cap_id });
        }

        // 2. Abort any active foreground tool + record G1 cancelled response.
        if let Some(active) = self.active_tool.take() {
            delta.effects.push(TurnEffect::AbortForeground {
                cap_id: active.cap_id,
            });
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

        // 3. Cancel stale SideEffectGate confirmations from older turn epochs.
        let stale_pending = self.side_effect_gate.cancel_before_epoch(self.turn_epoch);
        for pending in stale_pending {
            let elapsed_ms = now_ms.saturating_sub(pending.created_at_ms);
            delta
                .egress
                .push(TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                    call_id: pending.call_id.clone(),
                    tool_name: pending.tool_spec.name.clone(),
                    mode: pending.tool_spec.mode,
                    side_effect: pending.tool_spec.side_effect,
                    status: AsyncTaskStatus::Cancelled,
                    turn_epoch: Some(pending.turn_epoch.0),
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
                    call_id: pending.call_id.clone(),
                    tool_name: pending.tool_spec.name.clone(),
                    turn_epoch: pending.turn_epoch.0,
                    outcome: ConfirmationOutcome::StaleEpoch,
                },
            );
            self.emit_audit(
                delta,
                now_ms,
                pending.turn_id,
                self.turn_epoch.0,
                DuplexEvent::ToolCallCancelled {
                    call_id: pending.call_id.clone(),
                    tool_name: pending.tool_spec.name.clone(),
                    turn_epoch: pending.turn_epoch.0,
                    reason: "user_barge_in".to_string(),
                },
            );
            self.record_g1_cancelled(
                delta,
                pending.call_id,
                pending.turn_epoch,
                pending.user_text,
                pending.call.raw_xml,
                CANCELLED_BARGE_IN_TOOL_RESPONSE,
            );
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
        if !self.g1_closed_calls.insert(call_id.clone()) {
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
