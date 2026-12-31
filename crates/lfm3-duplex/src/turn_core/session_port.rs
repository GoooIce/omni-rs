//! Narrow 2-entry-point execution seam (`SessionPort`: `execute(SessionAction)` / `runtime_stats`)
//! collapsing the legacy 21-method `P1aSessionPort` surface into one capability-fenced command
//! dispatcher plus one lock-free observability read.
//!
//! Pure Sans-I/O definitions: zero `tokio`, zero `Instant`, zero `Mutex`, zero I/O.

use std::{future::Future, pin::Pin, sync::Arc};

use serde_json::Value;

use crate::{
    background_tasks::PendingAnnouncement,
    error::Result,
    execution_harness::ExecutionHarness,
    live_mic::SessionSummaryJob,
    live_session::{
        ConversationContextSnapshot, LiveP1aChunkOutput, LiveSessionRuntimeStats,
        LiveUserTranscript,
    },
    p1a_run_spec::P1aRunSpec,
    p1a_stepper::HarnessReloadArtifacts,
    tool_runtime::{ParsedToolCall, ToolSpec},
};

use super::cap::{
    ActionCap, AnnouncementSpeak, CapReceipt, FillerPlay, HarnessReload, RunAsr, SpeakCommit,
    StepAudio, SummaryCommit, TurnEpoch,
};

/// `'static` `Send` future alias keeping [`SessionPort`] dyn-compatible (`Arc<dyn SessionPort>`).
pub type SessionFuture<T> = Pin<Box<dyn Future<Output = T> + Send + 'static>>;

/// Narrow 2-entry-point session execution seam replacing the 21-method `P1aSessionPort`.
///
/// Ordering contract: [`SessionPort::execute`] synchronously enqueues `action` onto the exclusive
/// inference owner's FIFO queue before returning the `'static` completion future, ensuring
/// back-to-back `SessionAction`s (such as `RegisterExternalFiller` ahead of the next `StepChunk`)
/// are never reordered even when the returned future is spawned onto an async executor.
pub trait SessionPort: Send + Sync {
    /// Entry point 1: Synchronously enqueues one capability-authorized [`SessionAction`] onto the
    /// exclusive inference owner and returns a `'static` future resolving to its [`SessionOutcome`].
    fn execute(&self, action: SessionAction) -> SessionFuture<Result<SessionOutcome>>;

    /// Entry point 2: Cheap observability snapshot for `GET /api/health`.
    fn runtime_stats(&self) -> LiveSessionRuntimeStats;
}

/// Purpose tag for `FetchConversationContext` so `TurnStateCore` can correlate responses cleanly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextPurpose {
    UnifiedPreSpeakRoute {
        route_id: u64,
        turn_epoch: TurnEpoch,
    },
    PostToolRoute {
        route_id: u64,
        turn_epoch: TurnEpoch,
    },
    ForegroundEscalation {
        cap_id: u64,
        turn_epoch: TurnEpoch,
    },
    BackendDelegation {
        cap_id: u64,
        turn_epoch: TurnEpoch,
    },
}

/// Capability-fenced commands accepted by [`SessionPort::execute`].
///
/// Note: `BumpTurnEpoch` and `AttachPendingAnnouncements` are intentionally absent —
/// [`crate::turn_core::TurnStateCore`] holds sole `turn_epoch` sovereignty and exclusive ownership
/// of the `PendingAnnouncement` FIFO queue.
pub enum SessionAction {
    Reset {
        seed: Option<u64>,
        audio_temperature: Option<f32>,
    },
    SetAudioTemperature {
        audio_temperature: f32,
    },
    StepChunk {
        cap: ActionCap<StepAudio>,
        pcm_16k: Vec<f32>,
    },
    RunPostTurnAsr {
        cap: ActionCap<RunAsr>,
    },
    CommitExternalTranscript {
        turn_id: u64,
        text: String,
    },
    InjectToolAndSpeak {
        cap: ActionCap<SpeakCommit>,
        call_id: String,
        user_text: String,
        tool_call_xml: String,
        response_text: String,
    },
    SpeakDirectFallback {
        cap: ActionCap<SpeakCommit>,
        user_text: String,
    },
    RecordCancelledTool {
        call_id: String,
        turn_epoch: TurnEpoch,
        user_text: String,
        tool_call_xml: String,
        cancelled_response: String,
    },
    BeginExternalSpeak {
        cap: ActionCap<SpeakCommit>,
        user_text: String,
        source: String,
        initial_clause: Option<String>,
    },
    PushExternalClause {
        turn_epoch: TurnEpoch,
        clause_text: String,
    },
    FinishExternalStream {
        turn_epoch: TurnEpoch,
    },
    PlayFillerClip {
        cap: ActionCap<FillerPlay>,
        chunks_i16: Vec<Vec<i16>>,
    },
    RegisterExternalFiller {
        cap: ActionCap<FillerPlay>,
        emitted_first_chunk_i16: Vec<i16>,
        remaining_chunks_i16: Vec<Vec<i16>>,
    },
    SpeakAnnouncement {
        cap: ActionCap<AnnouncementSpeak>,
        announcement: PendingAnnouncement,
    },
    FetchConversationContext {
        purpose: ContextPurpose,
        max_turns: usize,
    },
    ExtractSingleToolCall {
        turn_id: u64,
        turn_epoch: TurnEpoch,
        tool_spec: ToolSpec,
        user_text: String,
    },
    PollSummaryJob,
    ApplySessionSummary {
        cap: ActionCap<SummaryCommit>,
        up_to_seq: u64,
        summary: String,
    },
    ReloadHarness {
        cap: ActionCap<HarnessReload>,
        harness: Arc<ExecutionHarness>,
        tool_defs: Option<Vec<Value>>,
        prewarm_tool_fillers: bool,
        run_spec: P1aRunSpec,
    },
}

/// Completion outcome returned by [`SessionPort::execute`] and fed back into
/// [`crate::turn_core::TurnStateCore::reduce`].
#[allow(clippy::large_enum_variant)]
pub enum SessionOutcome {
    ResetDone {
        audio_temperature: f32,
    },
    AudioTemperatureSet {
        applied: f32,
    },
    ChunkStepped {
        receipt: CapReceipt<StepAudio>,
        output: LiveP1aChunkOutput,
    },
    PostTurnAsrDone {
        receipt: CapReceipt<RunAsr>,
        transcript: Option<LiveUserTranscript>,
    },
    ExternalTranscriptCommitted {
        turn_id: u64,
    },
    ToolSpeakOnset {
        receipt: CapReceipt<SpeakCommit>,
        call_id: String,
        output: Option<LiveP1aChunkOutput>,
    },
    DirectSpeakOnset {
        receipt: CapReceipt<SpeakCommit>,
        output: Option<LiveP1aChunkOutput>,
    },
    CancelledToolRecorded {
        call_id: String,
    },
    ExternalSpeakOpened {
        receipt: CapReceipt<SpeakCommit>,
        output: Option<LiveP1aChunkOutput>,
    },
    ExternalClausePushed {
        turn_epoch: TurnEpoch,
        accepted: bool,
    },
    ExternalStreamFinished {
        turn_epoch: TurnEpoch,
        accepted: bool,
    },
    FillerClipStarted {
        receipt: CapReceipt<FillerPlay>,
        first_chunk_i16: Option<Vec<i16>>,
    },
    ExternalFillerRegistered {
        receipt: CapReceipt<FillerPlay>,
        accepted: bool,
    },
    AnnouncementSpeakOnset {
        receipt: CapReceipt<AnnouncementSpeak>,
        task_id: String,
        output: Option<LiveP1aChunkOutput>,
    },
    ConversationContextFetched {
        purpose: ContextPurpose,
        snapshot: ConversationContextSnapshot,
    },
    SingleToolCallExtracted {
        turn_id: u64,
        turn_epoch: TurnEpoch,
        tool_name: String,
        user_text: String,
        result: std::result::Result<Option<ParsedToolCall>, String>,
    },
    SummaryJobPolled {
        job: Option<(u64, SessionSummaryJob)>,
    },
    SessionSummaryApplied {
        receipt: CapReceipt<SummaryCommit>,
        up_to_seq: u64,
        applied: bool,
    },
    HarnessReloaded {
        receipt: CapReceipt<HarnessReload>,
        artifacts: HarnessReloadArtifacts,
    },
    Error {
        message: String,
    },
}
