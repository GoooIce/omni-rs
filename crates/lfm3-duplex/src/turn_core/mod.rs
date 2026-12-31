//! Pure Sans-I/O vHarness turn state kernel (`TurnStateCore`), pure `JobLedger` with unified
//! `Side-effect gate` and single-writer `Pending announcement` FIFO, crate-sealed linear
//! capability tokens (`ActionCap<K>`, `CapReceipt<K>`, `ExternalStreamTicket`), host-level
//! 2-state Typestate (`DuplexHost<IdleHost | ActiveHost>`), read-only `TurnPolicyHook`, narrow
//! 2-entry-point `SessionPort`, and strongly-typed `LedgerRecord<DuplexEvent>` + unified
//! `LedgerProjection` seam (`ADR-0025`).
//!
//! Zero `tokio`, zero `Instant::now()`, zero `Mutex`, and zero network/file I/O live inside this
//! module tree.

pub mod cap;
pub mod host;
pub mod job_ledger;
pub mod ledger;
pub mod policy;
pub mod session_port;
pub mod state;

pub use cap::{
    ActionCap, AnnouncementSpeak, CapKind, CapReceipt, CapStamp, ExecStart, ExternalStreamTicket,
    FillerPlay, HarnessReload, PermissionCommit, RunAsr, SpeakCommit, StepAudio, SummaryCommit,
    TurnEpoch,
};
pub use host::{
    ActiveHost, DuplexHost, HostHarnessSnapshot, HostState, IdleHost, LeaveActiveOutcome,
};
pub use job_ledger::{
    ARTIFACT_FOLD_THRESHOLD_BYTES, ArtifactRef, ExecCommand, ExecEvent, ExecReject, ExecutionTier,
    JobId, JobStartSpec, MAX_TIER1_SINGLE_TOOL_BUDGET_MS, MAX_TIER1_TOOL_ROUNDS,
    MAX_TIER1_TOTAL_TOOL_BUDGET_MS, PermissionOrigin, PermissionScope, PromotionReason,
    ToolObservation,
};
pub use ledger::{
    ConfirmationOutcome, DuplexEvent, FlywheelJsonlProjection, InvariantAuditProjection,
    KvCompactionMeta, LedgerProjection, LedgerRecord, LedgerSeq, MediaKind, MediaRef, MediaSlab,
    ReplayTurnProjection, StringCopyMode, TimrMetricsProjection, TimrMetricsSnapshot, fold_ledger,
    parse_flywheel_jsonl_to_records,
};
pub use policy::{
    ChunkObservation, NoopPolicy, RouteContextAugment, RouteObservation, TurnPolicyHook,
    TurnTransitionEvent,
};
pub use session_port::{ContextPurpose, SessionAction, SessionFuture, SessionOutcome, SessionPort};
pub use state::{
    TranscriptSource, TransportEgress, TransportIngress, TurnCoreConfig, TurnDelta, TurnEffect,
    TurnEvent, TurnSnapshot, TurnStateCore,
};
