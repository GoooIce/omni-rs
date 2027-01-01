//! Pure Sans-I/O `JobLedger`, unified `Side-effect gate`, single-writer `Pending announcement`
//! FIFO, and symmetric `ExecCommand` / `ExecEvent` execution protocol embedded inside
//! [`crate::turn_core::TurnStateCore`] (`ADR-0025`).
//!
//! Iron Law: zero `tokio`, zero `Instant::now()`, zero `Mutex`, and zero network/file I/O.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt,
    sync::Arc,
};

use serde::{Deserialize, Serialize};

use crate::{
    background_tasks::PendingAnnouncement,
    execution_harness::ExecutionHarness,
    live_history::{LiveHistoryEntry, SessionSummaryJob},
    live_session::PreSpeakRouteTrigger,
    model_escalation::ConversationContext,
    p1a_event_log::InterfaceMismatchKind,
    p1a_protocol::{AsyncTaskStatus, P1aServerMessage, ToolExecMode, ToolSideEffect},
    tool_router::{ToolRouteDecision, ToolRouteRequest},
    tool_runtime::{
        CANCELLED_REJECTED_TOOL_RESPONSE, CANCELLED_TIMEOUT_TOOL_RESPONSE, ForegroundToolTrigger,
        ParsedToolCall, ToolSpec,
    },
};

use super::cap::{ActionCap, CapStamp, ExecStart, PermissionCommit, TurnEpoch};

/// Maximum queued proactive background announcements retained per session.
pub(crate) const MAX_PENDING_ANNOUNCEMENTS: usize = 16;

/// Default maximum byte threshold above which tool payloads are auto-folded into `ArtifactStore`.
pub const ARTIFACT_FOLD_THRESHOLD_BYTES: usize = 2_048;

/// Default budget ceilings enforced for Tier 1 foreground read-only tool loop (`ADR-0025`).
pub const MAX_TIER1_SINGLE_TOOL_BUDGET_MS: u64 = 2_500;
pub const MAX_TIER1_TOTAL_TOOL_BUDGET_MS: u64 = 4_500;
pub const MAX_TIER1_TOOL_ROUNDS: usize = 2;

/// Immutable, cross-tier job identifier (`job-<seq>`) that remains unchanged from creation
/// through Tier 1 → Tier 2A/2B in-place promotion until terminal settlement.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct JobId(pub String);

impl JobId {
    #[inline]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for JobId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for JobId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

/// 4-tier unified execution tier (`ADR-0025`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionTier {
    /// Tier 0: 0/1-slot deterministic local micro-commands (`< 1 ms`, zero network).
    Tier0LocalMicro,
    /// Tier 1: Streaming foreground HTTP + read-only/idempotent tool loop (`<= 2.5 s/tool`, `<= 2` rounds).
    Tier1ForegroundLoop,
    /// Tier 2A: Native HTTP background multi-turn tools + ArtifactStore + MiniSkydive Reflector.
    Tier2aBuiltinBackground,
    /// Tier 2B: Thin ACP JSON-RPC 2.0 over stdio external agent runner.
    Tier2bAcpBackground,
}

impl ExecutionTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier0LocalMicro => "tier0_local_micro",
            Self::Tier1ForegroundLoop => "tier1_foreground_loop",
            Self::Tier2aBuiltinBackground => "tier2a_builtin_background",
            Self::Tier2bAcpBackground => "tier2b_acp_background",
        }
    }

    pub const fn is_background(self) -> bool {
        matches!(
            self,
            Self::Tier2aBuiltinBackground | Self::Tier2bAcpBackground
        )
    }
}

/// Reason a Tier 1 foreground loop promoted in-place to Tier 2A/2B background execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromotionReason {
    MutatingToolRequested,
    SingleToolBudgetExceeded,
    TotalToolBudgetExceeded,
    MaxToolRoundsExceeded,
    ExplicitDelegation,
}

impl PromotionReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MutatingToolRequested => "mutating_tool_requested",
            Self::SingleToolBudgetExceeded => "single_tool_budget_exceeded",
            Self::TotalToolBudgetExceeded => "total_tool_budget_exceeded",
            Self::MaxToolRoundsExceeded => "max_tool_rounds_exceeded",
            Self::ExplicitDelegation => "explicit_delegation",
        }
    }

    pub const fn default_transition_phrase(self) -> &'static str {
        match self {
            Self::MutatingToolRequested => "这个操作需要您确认，我先转到后台等您确认后继续处理。",
            Self::SingleToolBudgetExceeded | Self::TotalToolBudgetExceeded => {
                "这个查询稍微有点耗时，我先转到后台继续查，好了马上告诉你。"
            }
            Self::MaxToolRoundsExceeded => {
                "这个任务需要多步处理，我先转到后台继续完成，好了马上告诉你。"
            }
            Self::ExplicitDelegation => "好的，我先放到后台处理，好了马上告诉你。",
        }
    }
}

/// Compact handle referencing a large (`> 2 KB`) tool output folded into `ArtifactStore`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRef {
    pub artifact_id: String,
    pub byte_len: usize,
    pub sha256_prefix: String,
    pub inline_preview: String,
}

/// Structured observation of one tool execution step, carried losslessly across Tier 1 → Tier 2A/2B
/// in-place promotion so background continuation never loses prior findings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolObservation {
    pub call_id: String,
    pub tool_name: String,
    pub arguments: BTreeMap<String, String>,
    pub output_summary: String,
    pub artifact: Option<ArtifactRef>,
    pub elapsed_ms: u64,
    pub succeeded: bool,
}

/// Lifetime scope of a parked `Side-effect gate` permission request.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "scope", content = "value", rename_all = "snake_case")]
pub enum PermissionScope {
    /// Bound to an active foreground turn epoch; automatically cancelled on user barge-in.
    ForegroundTurn(TurnEpoch),
    /// Bound to a detached background job; strictly immune to foreground barge-in!
    BackgroundJob(JobId),
}

/// Origin tier of a `Side-effect gate` permission request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionOrigin {
    Tier0Local,
    Tier2aBuiltin,
    Tier2bAcp,
}

impl PermissionOrigin {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier0Local => "tier0_local",
            Self::Tier2aBuiltin => "tier2a_builtin",
            Self::Tier2bAcp => "tier2b_acp",
        }
    }
}

/// Job launch specification carried by [`ExecCommand::Start`].
#[derive(Clone, Debug)]
pub enum JobStartSpec {
    Tier0Tool {
        call_id: String,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        call: ParsedToolCall,
        spec: ToolSpec,
    },
    Tier1ForegroundLoop {
        turn_id: u64,
        turn_epoch: TurnEpoch,
        user_text: String,
        context: ConversationContext,
        just_barged_in: bool,
        session_summary: Option<String>,
        recent_entries: Vec<LiveHistoryEntry>,
        max_chars: usize,
        preferred_tool: Option<String>,
        allow_tools: bool,
        allow_promotion: bool,
    },
    Tier2aBackground {
        call_id: String,
        tool_name: String,
        is_builtin_delegation: bool,
        goal: String,
        user_text: String,
        tool_call_xml: String,
        side_effect: ToolSideEffect,
        arguments: BTreeMap<String, String>,
        session_summary: Option<String>,
        recent_entries: Vec<LiveHistoryEntry>,
        initial_observations: Vec<ToolObservation>,
        initial_artifacts: Vec<ArtifactRef>,
    },
    Tier2bAcp {
        call_id: String,
        goal: String,
        user_text: String,
        initial_observations: Vec<ToolObservation>,
        initial_artifacts: Vec<ArtifactRef>,
    },
}

/// Rejection returned synchronously by `ExecutionRuntime::dispatch` when a command cannot be
/// accepted (e.g., concurrency cap, missing session binding, invalid state).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecReject {
    NoBoundSession,
    ConcurrencyLimitReached { limit: usize, message: String },
    UnknownJob { job_id: JobId },
    InvalidCommand(String),
}

impl fmt::Display for ExecReject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoBoundSession => write!(f, "execution runtime has no bound session"),
            Self::ConcurrencyLimitReached { message, .. } => write!(f, "{message}"),
            Self::UnknownJob { job_id } => write!(f, "unknown execution job {job_id}"),
            Self::InvalidCommand(msg) => write!(f, "invalid execution command: {msg}"),
        }
    }
}

/// Symmetric outbound execution command emitted by [`crate::turn_core::TurnStateCore`] and
/// dispatched into `ExecutionRuntime::dispatch`.
#[allow(clippy::large_enum_variant)]
pub enum ExecCommand {
    RouteTurn {
        route_id: u64,
        turn_epoch: TurnEpoch,
        req: ToolRouteRequest,
    },
    Start {
        cap: ActionCap<ExecStart>,
        job_id: JobId,
        spec: JobStartSpec,
    },
    Promote {
        job_id: JobId,
        target_tier: ExecutionTier,
        reason: PromotionReason,
    },
    Cancel {
        job_id: Option<JobId>,
        call_id: Option<String>,
        turn_epoch: TurnEpoch,
        user_text: Option<String>,
        tool_call_xml: Option<String>,
        reason: String,
    },
    CancelForegroundEpoch {
        turn_epoch: TurnEpoch,
    },
    CancelAllBackground,
    ResolvePermission {
        cap: ActionCap<PermissionCommit>,
        request_id: String,
        job_id: JobId,
        approved: bool,
        reason: String,
    },
    ComputeSummary {
        ws_epoch: u64,
        summary_epoch: u64,
        job: SessionSummaryJob,
    },
    ResetSummaryEpoch {
        ws_epoch: u64,
        summary_epoch: u64,
    },
    ReloadHarness {
        harness: Arc<ExecutionHarness>,
    },
}

impl ExecCommand {
    /// Explicitly surrenders any linear capability token carried by this command (used on
    /// teardown, rejection, or pure unit tests that do not forward into `ExecutionRuntime`).
    pub fn surrender_caps(self) {
        match self {
            Self::Start { cap, .. } => {
                let _ = cap.surrender();
            }
            Self::ResolvePermission { cap, .. } => {
                let _ = cap.surrender();
            }
            Self::RouteTurn { .. }
            | Self::Promote { .. }
            | Self::Cancel { .. }
            | Self::CancelForegroundEpoch { .. }
            | Self::CancelAllBackground
            | Self::ComputeSummary { .. }
            | Self::ResetSummaryEpoch { .. }
            | Self::ReloadHarness { .. } => {}
        }
    }
}

/// Symmetric inbound execution event streamed by `ExecutionRuntime::bind_session` back into
/// [`crate::turn_core::TurnStateCore::reduce`].
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum ExecEvent {
    RouteDecided {
        route_id: u64,
        turn_epoch: TurnEpoch,
        decision: ToolRouteDecision,
    },
    ForegroundToolFinished {
        receipt_stamp: CapStamp,
        job_id: JobId,
        call_id: String,
        result: std::result::Result<String, String>,
    },
    ForegroundClause {
        stamp: CapStamp,
        job_id: JobId,
        clause: String,
    },
    ForegroundParseError {
        stamp: CapStamp,
        job_id: JobId,
        detail_code: String,
    },
    ForegroundDone {
        stamp: CapStamp,
        job_id: JobId,
        total_chars: usize,
        truncated_at_limit: bool,
    },
    ForegroundError {
        stamp: CapStamp,
        job_id: JobId,
        error: String,
    },
    Promoted {
        job_id: JobId,
        from_turn_epoch: TurnEpoch,
        from_tier: ExecutionTier,
        target_tier: ExecutionTier,
        reason: PromotionReason,
        observations: Vec<ToolObservation>,
        artifacts: Vec<ArtifactRef>,
        transition_phrase: String,
    },
    BackgroundSubmitted {
        receipt_stamp: CapStamp,
        job_id: JobId,
        call_id: String,
        tool_name: String,
        side_effect: ToolSideEffect,
        user_text: String,
        tool_call_xml: String,
        result: std::result::Result<String, String>,
    },
    BackgroundProgress {
        job_id: JobId,
        tool_name: Option<String>,
        summary: String,
        elapsed_ms: u64,
    },
    BackgroundCancelled {
        job_id: Option<JobId>,
        call_id: Option<String>,
        turn_epoch: TurnEpoch,
        user_text: Option<String>,
        tool_call_xml: Option<String>,
        cancelled_event: Option<P1aServerMessage>,
    },
    BackgroundSettled {
        job_id: JobId,
        tool_name: Option<String>,
        status: AsyncTaskStatus,
        elapsed_ms: u64,
        summary: String,
        error: Option<String>,
        announcement: Option<PendingAnnouncement>,
        reflector_retried: bool,
        mismatch_kind: Option<InterfaceMismatchKind>,
        mismatch_detail: Option<String>,
    },
    PermissionRequested {
        request_id: String,
        job_id: JobId,
        turn_id: u64,
        origin: PermissionOrigin,
        tool_name: String,
        mode: ToolExecMode,
        side_effect: ToolSideEffect,
        summary: String,
    },
    SummaryComputed {
        summary_epoch: u64,
        up_to_seq: u64,
        evicted_count: usize,
        pending_tokens: usize,
        result: std::result::Result<String, String>,
    },
}

// ============================================================================
// Minimal Pre-Speak Stage (Initial ASR + Context Fetch Only)
// ============================================================================

/// Minimal pre-routing stage owned by [`crate::turn_core::TurnStateCore`] exclusively for initial
/// ASR completion and conversation context retrieval before entering [`JobLedger`].
pub(crate) enum PreSpeakStage {
    UnifiedAsr {
        trigger: PreSpeakRouteTrigger,
        fallback_rms_db: f32,
        sidecar_deadline_ms: Option<u64>,
    },
    UnifiedContext {
        route_id: u64,
        trigger: PreSpeakRouteTrigger,
        user_text: String,
        asr_ms: f64,
        effective_audio_ms: u64,
        mean_rms_db: Option<f32>,
        just_barged_in: bool,
        h_t_dim: usize,
        h_t_l2_norm: f64,
    },
    PostToolAsr {
        trigger: ForegroundToolTrigger,
        grace_started_at_ms: u64,
        filler_sent: bool,
        sidecar_deadline_ms: Option<u64>,
    },
    PostToolContext {
        route_id: u64,
        trigger: ForegroundToolTrigger,
        grace_started_at_ms: u64,
        filler_sent: bool,
    },
}

// ============================================================================
// Pure Sans-I/O Unified Side-Effect Gate
// ============================================================================

/// Payload differentiating Tier 0 local tool confirmations (where the core launches the tool upon
/// approval) from Tier 2A/2B runtime-brokered confirmations (where approval/rejection emits
/// `ExecCommand::ResolvePermission` with `ActionCap<PermissionCommit>`).
#[derive(Clone, Debug)]
pub(crate) enum PendingPermissionPayload {
    LocalTool {
        user_text: String,
        tool_spec: ToolSpec,
        call: ParsedToolCall,
    },
    RuntimeBrokered {
        job_id: JobId,
    },
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct PendingPermission {
    pub request_id: String,
    pub job_id: JobId,
    pub scope: PermissionScope,
    pub origin: PermissionOrigin,
    pub turn_id: u64,
    pub tool_name: String,
    pub mode: ToolExecMode,
    pub side_effect: ToolSideEffect,
    pub summary: String,
    pub payload: PendingPermissionPayload,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
}

impl PendingPermission {
    pub(crate) fn foreground_epoch(&self) -> Option<TurnEpoch> {
        match self.scope {
            PermissionScope::ForegroundTurn(ep) => Some(ep),
            PermissionScope::BackgroundJob(_) => None,
        }
    }
}

pub(crate) enum PermissionResolution {
    Approved(PendingPermission),
    Rejected {
        pending: PendingPermission,
        cancelled_response: &'static str,
    },
    TimedOut {
        pending: PendingPermission,
        #[allow(dead_code)]
        cancelled_response: &'static str,
    },
    AlreadyConsumed,
    NotFound,
}

/// Unified pure Sans-I/O `Side-effect gate` covering Tier 0 local mutating tools, Tier 2A builtin
/// background mutating tools, and Tier 2B ACP `session/request_permission` pass-through requests.
#[derive(Default)]
pub(crate) struct UnifiedSideEffectGate {
    pending: BTreeMap<String, PendingPermission>,
    consumed: BTreeSet<String>,
}

impl UnifiedSideEffectGate {
    pub(crate) fn park(&mut self, slot: PendingPermission) {
        self.pending.insert(slot.request_id.clone(), slot);
    }

    pub(crate) fn resolve(
        &mut self,
        request_id: &str,
        approved: bool,
        now_ms: u64,
    ) -> PermissionResolution {
        if self.consumed.contains(request_id) {
            return PermissionResolution::AlreadyConsumed;
        }
        let Some(slot) = self.pending.remove(request_id) else {
            return PermissionResolution::NotFound;
        };
        self.consumed.insert(request_id.to_string());
        if now_ms >= slot.expires_at_ms {
            return PermissionResolution::TimedOut {
                pending: slot,
                cancelled_response: CANCELLED_TIMEOUT_TOOL_RESPONSE,
            };
        }
        if approved {
            PermissionResolution::Approved(slot)
        } else {
            PermissionResolution::Rejected {
                pending: slot,
                cancelled_response: CANCELLED_REJECTED_TOOL_RESPONSE,
            }
        }
    }

    pub(crate) fn expire_timed_out(&mut self, now_ms: u64) -> Vec<PendingPermission> {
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

    /// Cancels ONLY `PermissionScope::ForegroundTurn(ep < epoch)` permissions.
    /// Strictly preserves all `PermissionScope::BackgroundJob(_)` permissions across barge-in!
    pub(crate) fn cancel_foreground_before_epoch(
        &mut self,
        epoch: TurnEpoch,
    ) -> Vec<PendingPermission> {
        let stale_ids: Vec<String> = self
            .pending
            .iter()
            .filter(
                |(_, slot)| matches!(slot.scope, PermissionScope::ForegroundTurn(ep) if ep < epoch),
            )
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

    /// Cancels all pending permissions scoped to a cancelled background `job_id`.
    pub(crate) fn cancel_for_job(&mut self, job_id: &JobId) -> Vec<PendingPermission> {
        let ids: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, slot)| slot.job_id == *job_id)
            .map(|(id, _)| id.clone())
            .collect();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(slot) = self.pending.remove(&id) {
                self.consumed.insert(id);
                out.push(slot);
            }
        }
        out
    }

    pub(crate) fn cancel_all_silent(&mut self) -> Vec<PendingPermission> {
        let ids: Vec<String> = self.pending.keys().cloned().collect();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(slot) = self.pending.remove(&id) {
                self.consumed.insert(id);
                out.push(slot);
            }
        }
        out
    }

    pub(crate) fn earliest_expiry_ms(&self) -> Option<u64> {
        self.pending.values().map(|s| s.expires_at_ms).min()
    }

    pub(crate) fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

// ============================================================================
// Pure Sans-I/O JobLedger (Monotonic Lifecycle + In-Place Promotion + FIFO)
// ============================================================================

/// Active route decision awaited from `ExecutionRuntime::dispatch(ExecCommand::RouteTurn)`.
pub(crate) enum PendingRouteJob {
    UnifiedPreSpeak {
        route_id: u64,
        trigger: PreSpeakRouteTrigger,
        user_text: String,
        asr_ms: f64,
        context: ConversationContext,
        just_barged_in: bool,
        h_t_dim: usize,
        h_t_l2_norm: f64,
        #[allow(dead_code)]
        recent_history: Vec<String>,
    },
    PostTool {
        route_id: u64,
        trigger: ForegroundToolTrigger,
        grace_started_at_ms: u64,
        filler_sent: bool,
    },
}

/// Context-fetch wait state for a job that needs `ConversationContextSnapshot` before `ExecStart`.
pub(crate) enum JobContextWait {
    Tier1ForegroundLoop {
        turn_id: u64,
        turn_epoch: TurnEpoch,
        user_text: String,
        context: ConversationContext,
        just_barged_in: bool,
        preferred_tool: Option<String>,
        allow_tools: bool,
        allow_promotion: bool,
        started_at_ms: u64,
        filler_grace_at_ms: Option<u64>,
        first_clause_deadline_ms: Option<u64>,
        total_deadline_ms: u64,
        filler_sent: bool,
    },
    Tier2aDelegation {
        call_id: String,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        tool_name: String,
        side_effect: ToolSideEffect,
        goal: String,
        user_text: String,
        tool_call_xml: String,
        arguments: BTreeMap<String, String>,
    },
}

pub(crate) struct ForegroundToolJob {
    #[allow(dead_code)]
    pub cap_id: u64,
    pub call_id: String,
    pub turn_id: u64,
    pub tool_name: String,
    pub side_effect: ToolSideEffect,
    pub turn_epoch: TurnEpoch,
    pub user_text: String,
    pub raw_xml: String,
    pub started_at_ms: u64,
    pub filler_grace_at_ms: Option<u64>,
    pub filler_sent: bool,
}

pub(crate) struct ForegroundLoopJob {
    pub cap_id: u64,
    pub turn_id: u64,
    pub turn_epoch: TurnEpoch,
    pub user_text: String,
    pub context: ConversationContext,
    pub just_barged_in: bool,
    pub started_at_ms: u64,
    pub filler_grace_at_ms: Option<u64>,
    pub first_clause_deadline_ms: Option<u64>,
    pub total_deadline_ms: u64,
    pub filler_sent: bool,
    pub onset_opened: bool,
    pub pushed_clauses: usize,
    pub total_chars: usize,
}

#[allow(dead_code)]
pub(crate) struct BackgroundJob {
    pub call_id: Option<String>,
    pub tool_name: String,
    pub origin_turn_id: u64,
    pub started_at_ms: u64,
    pub promoted_from_tier: Option<ExecutionTier>,
    pub promotion_reason: Option<PromotionReason>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum JobTerminalState {
    Completed,
    Failed,
    TimedOut,
    Cancelled,
}

/// Monotonic lifecycle phase of one [`JobId`] entry:
/// `AwaitingContext < Foreground(Tool|Loop) < BackgroundRunning < Terminal`.
/// Races between `Promote` / `Cancel` / `Promoted` / `BackgroundSettled` converge idempotently.
#[allow(dead_code)]
pub(crate) enum JobPhase {
    AwaitingContext(JobContextWait),
    ForegroundTool(ForegroundToolJob),
    ForegroundLoop(ForegroundLoopJob),
    BackgroundRunning(BackgroundJob),
    Terminal(JobTerminalState),
}

impl JobPhase {
    const fn rank(&self) -> u8 {
        match self {
            Self::AwaitingContext(_) => 1,
            Self::ForegroundTool(_) | Self::ForegroundLoop(_) => 2,
            Self::BackgroundRunning(_) => 3,
            Self::Terminal(_) => 4,
        }
    }
}

/// Single authoritative ledger record for one cross-tier [`JobId`].
pub(crate) struct JobEntry {
    pub job_id: JobId,
    pub tier: ExecutionTier,
    /// `Some(epoch)` strictly while executing in the foreground; atomically detached to `None`
    /// upon Tier 1 → Tier 2A/2B promotion or direct background launch.
    pub turn_epoch: Option<TurnEpoch>,
    pub observations: Vec<ToolObservation>,
    pub artifacts: Vec<ArtifactRef>,
    pub phase: JobPhase,
}

/// Result of an in-place Tier 1 → Tier 2A/2B promotion attempt on [`JobLedger`].
pub(crate) enum PromotionOutcome {
    Promoted {
        job_id: JobId,
        turn_id: u64,
        from_turn_epoch: TurnEpoch,
        from_tier: ExecutionTier,
        to_tier: ExecutionTier,
        reason: PromotionReason,
        onset_already_opened: bool,
        user_text: String,
        preserved_observations: usize,
        preserved_artifacts: usize,
        transition_phrase: String,
    },
    /// Already in `BackgroundRunning` or `Terminal` (e.g., `BackgroundSettled` raced ahead).
    AlreadyConverged,
    UnknownJob,
}

/// Result of settling a background job in [`JobLedger`].
pub(crate) enum SettleOutcome {
    Settled {
        was_foreground_race: bool,
        from_turn_epoch: Option<TurnEpoch>,
        cancelled_permissions: Vec<PendingPermission>,
    },
    AlreadyTerminal,
}

/// Revoked foreground work returned when a user barge-in bumps `turn_epoch`.
pub(crate) struct BargeInRevocation {
    pub aborted_loop: Option<(JobId, ForegroundLoopJob)>,
    pub aborted_tool: Option<(JobId, ForegroundToolJob)>,
    pub aborted_context_jobs: Vec<JobId>,
    pub cancelled_foreground_permissions: Vec<PendingPermission>,
}

/// Pure Sans-I/O execution ledger embedded inside [`crate::turn_core::TurnStateCore`].
///
/// Unifies:
/// - Monotonic cross-tier `JobId` (`job-<seq>`) table (Tier 0 / Tier 1 / Tier 2A / Tier 2B);
/// - In-place lossless Tier 1 → Tier 2A/2B promotion with atomic `turn_epoch` detachment;
/// - Unified `Side-effect gate` across Tier 0 / Tier 2A / Tier 2B;
/// - Sole single-writer `Pending announcement` FIFO queue;
/// - G1 1:1 foreground tool call closure tracking.
#[derive(Default)]
pub(crate) struct JobLedger {
    next_job_seq: u64,
    pub pending_route: Option<PendingRouteJob>,
    entries: BTreeMap<JobId, JobEntry>,
    pub side_effect_gate: UnifiedSideEffectGate,
    pub pending_announcements: VecDeque<PendingAnnouncement>,
    pub announcement_in_flight: Option<(String, u64)>,
    pub g1_closed_calls: BTreeSet<String>,
}

impl JobLedger {
    pub(crate) fn allocate_job_id(&mut self) -> JobId {
        self.next_job_seq = self.next_job_seq.saturating_add(1);
        JobId(format!("job-{}", self.next_job_seq))
    }

    pub(crate) fn insert_entry(&mut self, entry: JobEntry) {
        self.entries.insert(entry.job_id.clone(), entry);
    }

    pub(crate) fn get(&self, job_id: &JobId) -> Option<&JobEntry> {
        self.entries.get(job_id)
    }

    pub(crate) fn get_mut(&mut self, job_id: &JobId) -> Option<&mut JobEntry> {
        self.entries.get_mut(job_id)
    }

    pub(crate) fn remove(&mut self, job_id: &JobId) -> Option<JobEntry> {
        self.entries.remove(job_id)
    }

    pub(crate) fn active_foreground_tool_id(&self) -> Option<JobId> {
        self.entries
            .iter()
            .find_map(|(id, e)| matches!(e.phase, JobPhase::ForegroundTool(_)).then(|| id.clone()))
    }

    pub(crate) fn active_foreground_tool(&self) -> Option<(&JobId, &ForegroundToolJob)> {
        self.entries.iter().find_map(|(id, e)| match &e.phase {
            JobPhase::ForegroundTool(t) => Some((id, t)),
            _ => None,
        })
    }

    pub(crate) fn active_foreground_tool_mut(
        &mut self,
    ) -> Option<(&JobId, &mut ForegroundToolJob)> {
        self.entries
            .iter_mut()
            .find_map(|(id, e)| match &mut e.phase {
                JobPhase::ForegroundTool(t) => Some((id, t)),
                _ => None,
            })
    }

    pub(crate) fn take_active_foreground_tool(&mut self) -> Option<(JobId, ForegroundToolJob)> {
        let id = self.active_foreground_tool_id()?;
        let entry = self.entries.remove(&id)?;
        match entry.phase {
            JobPhase::ForegroundTool(t) => Some((id, t)),
            other => {
                self.entries.insert(
                    id,
                    JobEntry {
                        phase: other,
                        ..entry
                    },
                );
                None
            }
        }
    }

    pub(crate) fn active_foreground_loop_id(&self) -> Option<JobId> {
        self.entries.iter().find_map(|(id, e)| {
            matches!(
                e.phase,
                JobPhase::ForegroundLoop(_)
                    | JobPhase::AwaitingContext(JobContextWait::Tier1ForegroundLoop { .. })
            )
            .then(|| id.clone())
        })
    }

    pub(crate) fn active_foreground_loop(&self) -> Option<(&JobId, &ForegroundLoopJob)> {
        self.entries.iter().find_map(|(id, e)| match &e.phase {
            JobPhase::ForegroundLoop(l) => Some((id, l)),
            _ => None,
        })
    }

    pub(crate) fn active_foreground_job_id(&self) -> Option<JobId> {
        self.active_foreground_loop_id()
            .or_else(|| self.active_foreground_tool_id())
    }

    pub(crate) fn active_background_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| matches!(e.phase, JobPhase::BackgroundRunning(_)))
            .count()
    }

    pub(crate) fn has_pending_context_or_route(&self) -> bool {
        self.pending_route.is_some()
            || self
                .entries
                .values()
                .any(|e| matches!(e.phase, JobPhase::AwaitingContext(_)))
    }

    pub(crate) fn earliest_job_deadline_ms(&self, filler_grace_ms: u64) -> Option<u64> {
        let mut earliest: Option<u64> = None;
        let mut consider = |ts: Option<u64>| {
            if let Some(t) = ts {
                earliest = Some(earliest.map_or(t, |cur| cur.min(t)));
            }
        };

        consider(self.side_effect_gate.earliest_expiry_ms());

        if let Some(PendingRouteJob::PostTool {
            grace_started_at_ms,
            filler_sent: false,
            ..
        }) = self.pending_route
        {
            consider(Some(grace_started_at_ms.saturating_add(filler_grace_ms)));
        }

        for entry in self.entries.values() {
            match &entry.phase {
                JobPhase::AwaitingContext(JobContextWait::Tier1ForegroundLoop {
                    filler_grace_at_ms,
                    first_clause_deadline_ms,
                    total_deadline_ms,
                    filler_sent,
                    ..
                }) => {
                    if !filler_sent {
                        consider(*filler_grace_at_ms);
                    }
                    consider(*first_clause_deadline_ms);
                    consider(Some(*total_deadline_ms));
                }
                JobPhase::ForegroundTool(t) => {
                    if !t.filler_sent {
                        consider(t.filler_grace_at_ms);
                    }
                }
                JobPhase::ForegroundLoop(l) => {
                    if !l.onset_opened {
                        if !l.filler_sent {
                            consider(l.filler_grace_at_ms);
                        }
                        consider(l.first_clause_deadline_ms);
                    }
                    consider(Some(l.total_deadline_ms));
                }
                JobPhase::AwaitingContext(JobContextWait::Tier2aDelegation { .. })
                | JobPhase::BackgroundRunning(_)
                | JobPhase::Terminal(_) => {}
            }
        }
        earliest
    }

    /// Promotes a Tier 1 foreground loop job in-place to Tier 2A/2B background execution while
    /// keeping the exact same [`JobId`], merging preserved `ToolObservation`s + `ArtifactRef`s,
    /// and atomically detaching `turn_epoch` (`None`) so subsequent barge-ins never kill it.
    ///
    /// Monotonic & idempotent: if `BackgroundSettled` already raced ahead and moved the job to
    /// `Terminal`, or if already `BackgroundRunning`, returns [`PromotionOutcome::AlreadyConverged`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn promote_in_place(
        &mut self,
        job_id: &JobId,
        target_tier: ExecutionTier,
        reason: PromotionReason,
        observations: Vec<ToolObservation>,
        artifacts: Vec<ArtifactRef>,
        transition_phrase: String,
        now_ms: u64,
    ) -> PromotionOutcome {
        let Some(entry) = self.entries.get_mut(job_id) else {
            return PromotionOutcome::UnknownJob;
        };

        // Merge any newly provided observations/artifacts losslessly even if already converged.
        for obs in observations {
            if !entry
                .observations
                .iter()
                .any(|existing| existing.call_id == obs.call_id)
            {
                entry.observations.push(obs);
            }
        }
        for art in artifacts {
            if !entry
                .artifacts
                .iter()
                .any(|existing| existing.artifact_id == art.artifact_id)
            {
                entry.artifacts.push(art);
            }
        }

        if entry.phase.rank()
            >= JobPhase::BackgroundRunning(BackgroundJob {
                call_id: None,
                tool_name: String::new(),
                origin_turn_id: 0,
                started_at_ms: 0,
                promoted_from_tier: None,
                promotion_reason: None,
            })
            .rank()
        {
            return PromotionOutcome::AlreadyConverged;
        }

        let from_tier = entry.tier;
        let (turn_id, from_turn_epoch, onset_already_opened, user_text, started_at_ms) =
            match &entry.phase {
                JobPhase::ForegroundLoop(l) => (
                    l.turn_id,
                    l.turn_epoch,
                    l.onset_opened,
                    l.user_text.clone(),
                    l.started_at_ms,
                ),
                JobPhase::AwaitingContext(JobContextWait::Tier1ForegroundLoop {
                    turn_id,
                    turn_epoch,
                    user_text,
                    started_at_ms,
                    ..
                }) => (
                    *turn_id,
                    *turn_epoch,
                    false,
                    user_text.clone(),
                    *started_at_ms,
                ),
                JobPhase::ForegroundTool(t) => (
                    t.turn_id,
                    t.turn_epoch,
                    false,
                    t.user_text.clone(),
                    t.started_at_ms,
                ),
                _ => return PromotionOutcome::AlreadyConverged,
            };

        let resolved_tier = if target_tier.is_background() {
            target_tier
        } else {
            ExecutionTier::Tier2aBuiltinBackground
        };

        entry.tier = resolved_tier;
        // ATOMIC DETACHMENT: promoted background job is permanently isolated from foreground turn_epoch!
        entry.turn_epoch = None;
        entry.phase = JobPhase::BackgroundRunning(BackgroundJob {
            call_id: None,
            tool_name: format!("promoted:{}", resolved_tier.as_str()),
            origin_turn_id: turn_id,
            started_at_ms: started_at_ms.min(now_ms),
            promoted_from_tier: Some(from_tier),
            promotion_reason: Some(reason),
        });

        let phrase = if transition_phrase.trim().is_empty() {
            reason.default_transition_phrase().to_string()
        } else {
            transition_phrase
        };

        PromotionOutcome::Promoted {
            job_id: job_id.clone(),
            turn_id,
            from_turn_epoch,
            from_tier,
            to_tier: resolved_tier,
            reason,
            onset_already_opened,
            user_text,
            preserved_observations: entry.observations.len(),
            preserved_artifacts: entry.artifacts.len(),
            transition_phrase: phrase,
        }
    }

    /// Monotonically settles a background (or raced-promotion) job into `Terminal` and enqueues its
    /// [`PendingAnnouncement`] into the sole single-writer FIFO queue.
    pub(crate) fn settle_background(
        &mut self,
        job_id: &JobId,
        status: AsyncTaskStatus,
        announcement: Option<PendingAnnouncement>,
    ) -> SettleOutcome {
        let terminal = match status {
            AsyncTaskStatus::Completed => JobTerminalState::Completed,
            AsyncTaskStatus::Failed => JobTerminalState::Failed,
            AsyncTaskStatus::TimedOut => JobTerminalState::TimedOut,
            AsyncTaskStatus::Cancelled => JobTerminalState::Cancelled,
            _ => JobTerminalState::Completed,
        };

        let (was_foreground_race, from_turn_epoch) =
            if let Some(entry) = self.entries.get_mut(job_id) {
                if matches!(entry.phase, JobPhase::Terminal(_)) {
                    return SettleOutcome::AlreadyTerminal;
                }
                let was_foreground_race = entry.turn_epoch.is_some();
                let from_turn_epoch = entry.turn_epoch.take();
                entry.phase = JobPhase::Terminal(terminal);
                (was_foreground_race, from_turn_epoch)
            } else {
                // Insert terminal tombstone so any late `Promoted` or `Cancel` for this `JobId`
                // converges idempotently without reviving the job.
                self.entries.insert(
                    job_id.clone(),
                    JobEntry {
                        job_id: job_id.clone(),
                        tier: ExecutionTier::Tier2aBuiltinBackground,
                        turn_epoch: None,
                        observations: Vec::new(),
                        artifacts: Vec::new(),
                        phase: JobPhase::Terminal(terminal),
                    },
                );
                (false, None)
            };

        // Clean up and return any stale pending permissions owned by this settled job so the
        // UI `Side-effect gate` card can be dismissed cleanly on worker crash/timeout.
        let cancelled_permissions = self.side_effect_gate.cancel_for_job(job_id);

        if let Some(ann) = announcement {
            self.enqueue_announcement(ann);
        }
        SettleOutcome::Settled {
            was_foreground_race,
            from_turn_epoch,
            cancelled_permissions,
        }
    }

    /// Marks a background job as cancelled and removes any queued announcements for it.
    pub(crate) fn mark_background_cancelled(&mut self, job_id: &JobId) -> Vec<PendingPermission> {
        self.pending_announcements
            .retain(|ann| ann.task_id != job_id.as_str());
        if let Some(entry) = self.entries.get_mut(job_id)
            && !matches!(entry.phase, JobPhase::Terminal(_))
        {
            entry.turn_epoch = None;
            entry.phase = JobPhase::Terminal(JobTerminalState::Cancelled);
        }
        self.side_effect_gate.cancel_for_job(job_id)
    }

    /// Hard barge-in revocation: revokes ONLY foreground jobs (`turn_epoch.is_some()`) and
    /// `PermissionScope::ForegroundTurn(ep < new_epoch)`.
    ///
    /// **CRITICAL INVARIANT**: Detached `BackgroundRunning` jobs (both direct Tier 2A/2B and
    /// promoted Tier 1 → Tier 2A/2B jobs with `turn_epoch == None`) and
    /// `PermissionScope::BackgroundJob(_)` permissions are NEVER cancelled by barge-in!
    pub(crate) fn revoke_foreground_for_barge_in(
        &mut self,
        new_epoch: TurnEpoch,
    ) -> BargeInRevocation {
        self.pending_route = None;
        let fg_ids: Vec<JobId> = self
            .entries
            .iter()
            .filter_map(|(id, e)| {
                let is_fg = e.turn_epoch.is_some()
                    && !matches!(
                        e.phase,
                        JobPhase::BackgroundRunning(_) | JobPhase::Terminal(_)
                    );
                is_fg.then(|| id.clone())
            })
            .collect();

        let mut aborted_loop = None;
        let mut aborted_tool = None;
        let mut aborted_context_jobs = Vec::new();

        for id in fg_ids {
            if let Some(entry) = self.entries.remove(&id) {
                match entry.phase {
                    JobPhase::ForegroundLoop(l) => {
                        aborted_loop = Some((id.clone(), l));
                        self.entries.insert(
                            id.clone(),
                            JobEntry {
                                job_id: id,
                                tier: entry.tier,
                                turn_epoch: None,
                                observations: entry.observations,
                                artifacts: entry.artifacts,
                                phase: JobPhase::Terminal(JobTerminalState::Cancelled),
                            },
                        );
                    }
                    JobPhase::ForegroundTool(t) => {
                        aborted_tool = Some((id.clone(), t));
                        self.entries.insert(
                            id.clone(),
                            JobEntry {
                                job_id: id,
                                tier: entry.tier,
                                turn_epoch: None,
                                observations: entry.observations,
                                artifacts: entry.artifacts,
                                phase: JobPhase::Terminal(JobTerminalState::Cancelled),
                            },
                        );
                    }
                    JobPhase::AwaitingContext(_) => {
                        aborted_context_jobs.push(id.clone());
                        self.entries.insert(
                            id.clone(),
                            JobEntry {
                                job_id: id,
                                tier: entry.tier,
                                turn_epoch: None,
                                observations: entry.observations,
                                artifacts: entry.artifacts,
                                phase: JobPhase::Terminal(JobTerminalState::Cancelled),
                            },
                        );
                    }
                    JobPhase::BackgroundRunning(_) | JobPhase::Terminal(_) => {
                        self.entries.insert(id, entry);
                    }
                }
            }
        }

        let cancelled_foreground_permissions = self
            .side_effect_gate
            .cancel_foreground_before_epoch(new_epoch);

        BargeInRevocation {
            aborted_loop,
            aborted_tool,
            aborted_context_jobs,
            cancelled_foreground_permissions,
        }
    }

    pub(crate) fn enqueue_announcement(&mut self, ann: PendingAnnouncement) {
        if self.pending_announcements.len() >= MAX_PENDING_ANNOUNCEMENTS {
            self.pending_announcements.pop_front();
        }
        self.pending_announcements.push_back(ann);
    }

    pub(crate) fn pop_announcement(&mut self) -> Option<PendingAnnouncement> {
        self.pending_announcements.pop_front()
    }

    pub(crate) fn clear_all_for_reset(&mut self) -> Vec<PendingPermission> {
        self.pending_route = None;
        self.entries.clear();
        self.pending_announcements.clear();
        self.announcement_in_flight = None;
        self.side_effect_gate.cancel_all_silent()
    }

    pub(crate) fn clear_foreground_only(&mut self, always_cancel_loop: bool) -> Vec<JobId> {
        self.pending_route = None;
        let ids: Vec<JobId> = self
            .entries
            .iter()
            .filter_map(|(id, e)| match &e.phase {
                JobPhase::ForegroundTool(_) => Some(id.clone()),
                JobPhase::ForegroundLoop(_)
                | JobPhase::AwaitingContext(JobContextWait::Tier1ForegroundLoop { .. })
                    if always_cancel_loop =>
                {
                    Some(id.clone())
                }
                _ => None,
            })
            .collect();
        for id in &ids {
            if let Some(entry) = self.entries.get_mut(id) {
                entry.turn_epoch = None;
                entry.phase = JobPhase::Terminal(JobTerminalState::Cancelled);
            }
        }
        ids
    }
}
