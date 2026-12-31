//! Pure Sans-I/O vHarness turn state kernel (`TurnStateCore`), crate-sealed linear capability
//! tokens (`ActionCap<K>`, `CapReceipt<K>`, `ExternalStreamTicket`), host-level 2-state Typestate
//! (`DuplexHost<IdleHost | ActiveHost>`), read-only `TurnPolicyHook`, narrow 2-entry-point
//! `SessionPort`, and strongly-typed `LedgerRecord<DuplexEvent>` + unified `LedgerProjection`
//! seam (Wave 2A M3 hybrid deep module).
//!
//! Zero `tokio`, zero `Instant::now()`, zero `Mutex`, and zero network/file I/O live inside this
//! module tree.

pub mod cap;
pub mod host;
pub mod ledger;
pub mod policy;
pub mod session_port;
pub mod state;

pub use cap::{
    ActionCap, AnnouncementSpeak, CapKind, CapReceipt, CapStamp, DelegationSubmit, EscalationStart,
    ExternalStreamTicket, FillerPlay, HarnessReload, RunAsr, SpeakCommit, StepAudio, SummaryCommit,
    ToolInvoke, TurnEpoch,
};
pub use host::{
    ActiveHost, DuplexHost, HostHarnessSnapshot, HostState, IdleHost, LeaveActiveOutcome,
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
    DelegationSpec, TranscriptSource, TransportEgress, TransportIngress, TurnCoreConfig, TurnDelta,
    TurnEffect, TurnEvent, TurnSnapshot, TurnStateCore,
};
