//! Crate-sealed, non-`Clone` linear capability tokens (`ActionCap<K>`), completion receipts
//! (`CapReceipt<K>`), and linear external TTS stream tickets (`ExternalStreamTicket`).
//!
//! Only [`crate::turn_core::TurnStateCore`] and [`crate::turn_core::DuplexHost`] can mint an
//! [`ActionCap<K>`]. Every privileged side effect (160 ms audio step, ASR, speaking commit,
//! filler playback, foreground tool execution, model escalation start, background delegation
//! submission, 1 s idle announcement speaking, rolling summary commit, and idle-only harness
//! reload) requires consuming its linear capability token.

use std::marker::PhantomData;

/// Monotonic foreground turn epoch owned solely by [`crate::turn_core::TurnStateCore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TurnEpoch(pub u64);

impl TurnEpoch {
    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

/// Immutable provenance stamp bound to every minted capability token and receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CapStamp {
    pub cap_id: u64,
    pub ws_epoch: u64,
    pub turn_epoch: TurnEpoch,
    pub summary_epoch: u64,
    pub issued_at_ms: u64,
}

mod seal {
    pub trait CapKindSealed {}
}

/// Sealed marker trait for capability kinds minted exclusively inside `turn_core`.
pub trait CapKind: seal::CapKindSealed + 'static {}

macro_rules! define_cap_kind {
    ($($name:ident => $doc:expr),* $(,)?) => {
        $(
            #[doc = $doc]
            #[derive(Debug)]
            pub struct $name;
            impl seal::CapKindSealed for $name {}
            impl CapKind for $name {}
        )*
    };
}

define_cap_kind!(
    StepAudio => "Authorized 160 ms duplex audio chunk step.",
    RunAsr => "Authorized isolated post-turn Chinese ASR pass.",
    SpeakCommit => "Epoch-fenced speaking write-back (direct reply, tool reply, or external TTS onset).",
    FillerPlay => "Epoch-fenced pre-cached filler playback (in-worker or worker-busy bypass).",
    ToolInvoke => "Side-effect-gate-authorized foreground tool execution (ReadOnly or single-use Approved Mutating).",
    EscalationStart => "Epoch-fenced foreground Model escalation SSE stream start.",
    DelegationSubmit => "Concurrency-checked Backend delegation submission (isolated from foreground turn_epoch).",
    AnnouncementSpeak => "Idle-gated (>= 1 s silence) FIFO Pending announcement playback.",
    SummaryCommit => "Summary-epoch-fenced rolling Session summary write-back.",
    HarnessReload => "Idle-only (active_connections == 0) ExecutionHarness hot reload.",
);

/// Non-`Clone`, non-`Copy`, crate-sealed linear capability token.
///
/// Adapters must either consume it once via [`ActionCap::consume_into_receipt`] (or
/// [`ExternalStreamTicket::open`] for external streaming TTS) or explicitly surrender it on
/// abort/teardown via [`ActionCap::surrender`]. Silently dropping an unconsumed capability fires
/// a `debug_assert!` in debug and test builds.
#[must_use = "ActionCap must be consumed by its target adapter or surrendered explicitly"]
#[derive(Debug)]
pub struct ActionCap<K: CapKind> {
    stamp: CapStamp,
    consumed: bool,
    _kind: PhantomData<fn() -> K>,
}

impl<K: CapKind> ActionCap<K> {
    /// Mints a new capability token; visible strictly inside `turn_core`.
    pub(super) fn mint(stamp: CapStamp) -> Self {
        Self {
            stamp,
            consumed: false,
            _kind: PhantomData,
        }
    }

    /// Inspects immutable epoch/id metadata without consuming the capability.
    #[inline]
    pub fn stamp(&self) -> CapStamp {
        self.stamp
    }

    /// Consumes the linear capability once and produces a non-`Clone` completion receipt
    /// binding the adapter's result back to the originating `cap_id` and `turn_epoch`.
    #[inline]
    pub fn consume_into_receipt(mut self) -> CapReceipt<K> {
        self.consumed = true;
        CapReceipt {
            stamp: self.stamp,
            _kind: PhantomData,
        }
    }

    /// Explicitly surrenders an unexecuted capability (e.g. cancelled before dispatch).
    #[inline]
    pub fn surrender(mut self) -> CapStamp {
        self.consumed = true;
        self.stamp
    }
}

impl<K: CapKind> Drop for ActionCap<K> {
    fn drop(&mut self) {
        if !self.consumed && !std::thread::panicking() {
            debug_assert!(
                self.consumed,
                "ActionCap<{}> leaked without consume_into_receipt or surrender (cap_id={}, turn_epoch={})",
                std::any::type_name::<K>(),
                self.stamp.cap_id,
                self.stamp.turn_epoch.0,
            );
        }
    }
}

/// Non-`Clone` completion receipt returned to [`crate::turn_core::TurnStateCore::reduce`] when a
/// single-shot capability finishes.
#[must_use = "CapReceipt should be returned to TurnStateCore::reduce or inspected"]
#[derive(Debug)]
pub struct CapReceipt<K: CapKind> {
    stamp: CapStamp,
    _kind: PhantomData<fn() -> K>,
}

impl<K: CapKind> CapReceipt<K> {
    #[inline]
    pub fn stamp(&self) -> CapStamp {
        self.stamp
    }
}

/// Linear handle for an active foreground external TTS stream (Model escalation Phase 2).
///
/// Enforces at compile time that clauses may only be pushed via [`Self::push_clause`] while the
/// stream is open, and once [`Self::finish`] (or [`Self::surrender`]) consumes the ticket by
/// value, no further clause pushes can compile.
#[must_use = "ExternalStreamTicket must be finished via finish(self) or surrendered on barge-in"]
#[derive(Debug)]
pub struct ExternalStreamTicket {
    stamp: CapStamp,
    pushed_clauses: usize,
    finished: bool,
}

impl ExternalStreamTicket {
    /// Opens a linear external stream ticket by consuming a `SpeakCommit` capability minted for
    /// external speaking onset.
    pub(crate) fn from_stamp(stamp: CapStamp) -> Self {
        Self {
            stamp,
            pushed_clauses: 0,
            finished: false,
        }
    }

    /// Opens a linear external stream ticket by consuming an [`ActionCap<SpeakCommit>`].
    pub fn open(cap: ActionCap<SpeakCommit>) -> Self {
        let receipt = cap.consume_into_receipt();
        Self::from_stamp(receipt.stamp())
    }

    #[inline]
    pub fn stamp(&self) -> CapStamp {
        self.stamp
    }

    #[inline]
    pub fn pushed_clauses(&self) -> usize {
        self.pushed_clauses
    }

    /// Authorizes pushing one external clause onto the active external TTS stream.
    pub fn push_clause(&mut self, clause_text: String) -> super::session_port::SessionAction {
        debug_assert!(
            !self.finished,
            "ExternalStreamTicket::push_clause called after finish"
        );
        self.pushed_clauses = self.pushed_clauses.saturating_add(1);
        super::session_port::SessionAction::PushExternalClause {
            turn_epoch: self.stamp.turn_epoch,
            clause_text,
        }
    }

    /// Consumes the ticket by value on stream EOF / timeout / error, producing the terminal
    /// [`super::session_port::SessionAction::FinishExternalStream`] action.
    pub fn finish(mut self) -> super::session_port::SessionAction {
        self.finished = true;
        super::session_port::SessionAction::FinishExternalStream {
            turn_epoch: self.stamp.turn_epoch,
        }
    }

    /// Explicitly surrenders the ticket when the foreground turn is aborted by barge-in or reset
    /// (where the stepper already aborted the external speaking turn).
    pub fn surrender(mut self) -> CapStamp {
        self.finished = true;
        self.stamp
    }
}

impl Drop for ExternalStreamTicket {
    fn drop(&mut self) {
        if !self.finished && !std::thread::panicking() {
            debug_assert!(
                self.finished,
                "ExternalStreamTicket leaked without finish() or surrender() (cap_id={}, turn_epoch={})",
                self.stamp.cap_id, self.stamp.turn_epoch.0,
            );
        }
    }
}
