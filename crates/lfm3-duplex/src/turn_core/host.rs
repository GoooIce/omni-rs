//! Host-level 2-state Typestate (`DuplexHost<IdleHost | ActiveHost, P>`) enforcing
//! compile-time idle-only `ExecutionHarness` hot reload (`active_connections == 0`).
//!
//! Deliberately kept at the host boundary (outside the WebSocket `tokio::select!` loop) so
//! compile-time reload safety is achieved without introducing 7-state typestate boilerplate into
//! the live audio event loop.

use std::{marker::PhantomData, path::PathBuf, sync::Arc};

use crate::{
    execution_harness::ExecutionHarness, p1a_run_spec::P1aRunSpec,
    p1a_stepper::resolve_effective_clause_audio_config, spoken_surface::FillerAudioCache,
};

use super::{
    cap::{ActionCap, CapReceipt, CapStamp, HarnessReload, TurnEpoch},
    ledger::{DuplexEvent, LedgerRecord},
    policy::{NoopPolicy, TurnPolicyHook},
    state::{TurnCoreConfig, TurnStateCore},
};

mod host_seal {
    pub trait HostStateSealed {}
}

/// Sealed marker trait for [`DuplexHost`] lifecycle states.
pub trait HostState: host_seal::HostStateSealed {}

/// Idle host state (`active_connections == 0`): the ONLY state where [`ActionCap<HarnessReload>`]
/// can be minted and committed.
#[derive(Debug)]
pub struct IdleHost;
impl host_seal::HostStateSealed for IdleHost {}
impl HostState for IdleHost {}

/// Active host state (`active_connections >= 1`): `ExecutionHarness` hot reload is unrepresentable
/// at compile time until all active sessions return control to [`DuplexHost<IdleHost, P>`].
#[derive(Debug)]
pub struct ActiveHost;
impl host_seal::HostStateSealed for ActiveHost {}
impl HostState for ActiveHost {}

/// Read-only snapshot of host harness state exposed to `GET /api/health` and reload replies.
#[derive(Clone, Debug)]
pub struct HostHarnessSnapshot {
    pub harness: Arc<ExecutionHarness>,
    pub harness_profile: Option<PathBuf>,
    pub first_clause_max_chars: usize,
    pub clause_max_chars: usize,
    pub filler_cache: Arc<FillerAudioCache>,
    pub reload_count: u64,
    pub last_reload_status: String,
    pub last_reload_error: Option<String>,
    pub active_connections: usize,
    pub active_ws_epoch: u64,
}

/// Transition outcome when leaving an active session on [`DuplexHost<ActiveHost, P>`].
pub enum LeaveActiveOutcome<P: TurnPolicyHook> {
    Idle(DuplexHost<IdleHost, P>),
    StillActive(DuplexHost<ActiveHost, P>),
}

/// Host-level 2-state Typestate owning the canonical [`ExecutionHarness`], pre-warmed filler
/// cache, and monotonic `ws_epoch` / reload counters.
pub struct DuplexHost<H: HostState, P: TurnPolicyHook = NoopPolicy> {
    harness: Arc<ExecutionHarness>,
    harness_profile: Option<PathBuf>,
    first_clause_max_chars: usize,
    clause_max_chars: usize,
    filler_cache: Arc<FillerAudioCache>,
    reload_count: u64,
    last_reload_status: String,
    last_reload_error: Option<String>,
    active_connections: usize,
    active_ws_epoch: u64,
    next_cap_id: u64,
    next_ledger_seq: u64,
    policy_factory: P,
    _state: PhantomData<H>,
}

impl<H: HostState, P: TurnPolicyHook> DuplexHost<H, P> {
    pub fn harness(&self) -> &Arc<ExecutionHarness> {
        &self.harness
    }

    pub fn filler_cache(&self) -> &Arc<FillerAudioCache> {
        &self.filler_cache
    }

    pub fn active_ws_epoch(&self) -> u64 {
        self.active_ws_epoch
    }

    pub fn active_connections(&self) -> usize {
        self.active_connections
    }

    pub fn snapshot(&self) -> HostHarnessSnapshot {
        HostHarnessSnapshot {
            harness: Arc::clone(&self.harness),
            harness_profile: self.harness_profile.clone(),
            first_clause_max_chars: self.first_clause_max_chars,
            clause_max_chars: self.clause_max_chars,
            filler_cache: Arc::clone(&self.filler_cache),
            reload_count: self.reload_count,
            last_reload_status: self.last_reload_status.clone(),
            last_reload_error: self.last_reload_error.clone(),
            active_connections: self.active_connections,
            active_ws_epoch: self.active_ws_epoch,
        }
    }

    /// Records a busy rejection status without mutating the active harness.
    pub fn record_reload_rejected_busy(
        &mut self,
        now_ms: u64,
        error: String,
    ) -> LedgerRecord<DuplexEvent> {
        self.last_reload_status = "rejected_busy".to_string();
        self.last_reload_error = Some(error.clone());
        self.next_ledger_seq = self.next_ledger_seq.saturating_add(1);
        LedgerRecord::new(
            self.next_ledger_seq,
            self.active_ws_epoch,
            now_ms,
            0,
            0,
            DuplexEvent::HarnessReloadRejected {
                status: "rejected_busy".to_string(),
                active_connections: Some(self.active_connections),
                error,
            },
        )
    }

    /// Records a reload validation/load failure status without mutating the active harness.
    pub fn record_reload_failed(
        &mut self,
        now_ms: u64,
        error: String,
    ) -> LedgerRecord<DuplexEvent> {
        self.last_reload_status = "failed".to_string();
        self.last_reload_error = Some(error.clone());
        self.next_ledger_seq = self.next_ledger_seq.saturating_add(1);
        LedgerRecord::new(
            self.next_ledger_seq,
            self.active_ws_epoch,
            now_ms,
            0,
            0,
            DuplexEvent::HarnessReloadRejected {
                status: "failed".to_string(),
                active_connections: None,
                error,
            },
        )
    }
}

impl DuplexHost<IdleHost, NoopPolicy> {
    /// Creates an idle [`DuplexHost`] with the default [`NoopPolicy`].
    pub fn new(
        harness: Arc<ExecutionHarness>,
        run_spec: &P1aRunSpec,
        filler_cache: Arc<FillerAudioCache>,
    ) -> Self {
        Self::with_policy(harness, run_spec, filler_cache, NoopPolicy)
    }
}

impl<P: TurnPolicyHook> DuplexHost<IdleHost, P> {
    /// Creates an idle [`DuplexHost`] with a custom read-only [`TurnPolicyHook`].
    pub fn with_policy(
        harness: Arc<ExecutionHarness>,
        run_spec: &P1aRunSpec,
        filler_cache: Arc<FillerAudioCache>,
        policy: P,
    ) -> Self {
        let effective_clause = resolve_effective_clause_audio_config(&harness, run_spec);
        Self {
            harness,
            harness_profile: run_spec.harness_profile.clone(),
            first_clause_max_chars: effective_clause.first_clause_max_chars,
            clause_max_chars: effective_clause.clause_max_chars,
            filler_cache,
            reload_count: 0,
            last_reload_status: "initial".to_string(),
            last_reload_error: None,
            active_connections: 0,
            active_ws_epoch: 0,
            next_cap_id: 1,
            next_ledger_seq: 0,
            policy_factory: policy,
            _state: PhantomData,
        }
    }

    /// Mints the sole linear [`ActionCap<HarnessReload>`] token.
    ///
    /// This method exists ONLY on `DuplexHost<IdleHost, P>`, making hot reload while any
    /// duplex session is active unrepresentable at compile time.
    pub fn begin_harness_reload(&mut self, now_ms: u64) -> ActionCap<HarnessReload> {
        let cap_id = self.next_cap_id;
        self.next_cap_id = self.next_cap_id.saturating_add(1);
        ActionCap::mint(CapStamp {
            cap_id,
            ws_epoch: self.active_ws_epoch,
            turn_epoch: TurnEpoch(0),
            summary_epoch: 0,
            issued_at_ms: now_ms,
        })
    }

    /// Atomically commits a succeeded idle-only `ExecutionHarness` hot reload after consuming the
    /// linear [`CapReceipt<HarnessReload>`].
    #[allow(clippy::too_many_arguments)]
    pub fn commit_harness_reload(
        &mut self,
        receipt: CapReceipt<HarnessReload>,
        now_ms: u64,
        harness: Arc<ExecutionHarness>,
        harness_profile: Option<PathBuf>,
        first_clause_max_chars: usize,
        clause_max_chars: usize,
        filler_cache: Arc<FillerAudioCache>,
        prefix_revision: u64,
        backchannel_clip_count: usize,
        tool_filler_count: usize,
        thinking_filler_count: usize,
    ) -> LedgerRecord<DuplexEvent> {
        let _stamp = receipt.stamp();
        self.harness = Arc::clone(&harness);
        self.harness_profile = harness_profile.clone();
        self.first_clause_max_chars = first_clause_max_chars;
        self.clause_max_chars = clause_max_chars;
        self.filler_cache = filler_cache;
        self.reload_count = self.reload_count.saturating_add(1);
        self.last_reload_status = "reloaded".to_string();
        self.last_reload_error = None;
        self.next_ledger_seq = self.next_ledger_seq.saturating_add(1);
        LedgerRecord::new(
            self.next_ledger_seq,
            self.active_ws_epoch,
            now_ms,
            0,
            0,
            DuplexEvent::HarnessReloaded {
                harness_fingerprint: harness.fingerprint().to_string(),
                harness_name: harness.name().to_string(),
                harness_schema_version: harness.schema_version(),
                harness_profile: harness_profile.map(|p| p.display().to_string()),
                harness_reload_count: self.reload_count,
                prefix_revision,
                backchannel_clip_count,
                tool_filler_count,
                thinking_filler_count,
            },
        )
    }

    /// Transitions `IdleHost -> ActiveHost`, incrementing `ws_epoch` and constructing a fresh
    /// [`TurnStateCore`] bound to the frozen [`ExecutionHarness`] snapshot.
    pub fn open_session(
        mut self,
        mut core_config: TurnCoreConfig,
    ) -> (DuplexHost<ActiveHost, P>, TurnStateCore<P>)
    where
        P: Clone,
    {
        self.active_ws_epoch = self.active_ws_epoch.saturating_add(1);
        self.active_connections = 1;
        core_config.initial_harness = Arc::clone(&self.harness);
        core_config.filler_cache = Arc::clone(&self.filler_cache);
        let policy = self.policy_factory.clone();
        let core = TurnStateCore::with_policy(core_config, policy);
        let active = DuplexHost {
            harness: self.harness,
            harness_profile: self.harness_profile,
            first_clause_max_chars: self.first_clause_max_chars,
            clause_max_chars: self.clause_max_chars,
            filler_cache: self.filler_cache,
            reload_count: self.reload_count,
            last_reload_status: self.last_reload_status,
            last_reload_error: self.last_reload_error,
            active_connections: self.active_connections,
            active_ws_epoch: self.active_ws_epoch,
            next_cap_id: self.next_cap_id,
            next_ledger_seq: self.next_ledger_seq,
            policy_factory: self.policy_factory,
            _state: PhantomData,
        };
        (active, core)
    }

    /// Transitions `IdleHost -> ActiveHost` for the server connection slot (increments
    /// `active_connections` from 0 to 1 without moving out a `TurnStateCore`).
    pub fn enter_active(self) -> DuplexHost<ActiveHost, P> {
        DuplexHost {
            harness: self.harness,
            harness_profile: self.harness_profile,
            first_clause_max_chars: self.first_clause_max_chars,
            clause_max_chars: self.clause_max_chars,
            filler_cache: self.filler_cache,
            reload_count: self.reload_count,
            last_reload_status: self.last_reload_status,
            last_reload_error: self.last_reload_error,
            active_connections: 1,
            active_ws_epoch: self.active_ws_epoch,
            next_cap_id: self.next_cap_id,
            next_ledger_seq: self.next_ledger_seq,
            policy_factory: self.policy_factory,
            _state: PhantomData,
        }
    }
}

impl<P: TurnPolicyHook> DuplexHost<ActiveHost, P> {
    /// Registers an overlapping superseding WebSocket connection while the prior connection is
    /// still winding down.
    pub fn enter_overlapping_session(&mut self) {
        self.active_connections = self.active_connections.saturating_add(1);
    }

    /// Records a newly assigned `ws_epoch` on the active host.
    pub fn set_active_ws_epoch(&mut self, ws_epoch: u64) {
        self.active_ws_epoch = self.active_ws_epoch.max(ws_epoch);
    }

    /// Leaves one active connection; transitions back to `DuplexHost<IdleHost, P>` ONLY when the
    /// final active connection exits (`active_connections == 0`).
    pub fn leave_active(mut self) -> LeaveActiveOutcome<P> {
        self.active_connections = self.active_connections.saturating_sub(1);
        if self.active_connections == 0 {
            LeaveActiveOutcome::Idle(DuplexHost {
                harness: self.harness,
                harness_profile: self.harness_profile,
                first_clause_max_chars: self.first_clause_max_chars,
                clause_max_chars: self.clause_max_chars,
                filler_cache: self.filler_cache,
                reload_count: self.reload_count,
                last_reload_status: self.last_reload_status,
                last_reload_error: self.last_reload_error,
                active_connections: 0,
                active_ws_epoch: self.active_ws_epoch,
                next_cap_id: self.next_cap_id,
                next_ledger_seq: self.next_ledger_seq,
                policy_factory: self.policy_factory,
                _state: PhantomData,
            })
        } else {
            LeaveActiveOutcome::StillActive(self)
        }
    }

    /// Closes a single-session [`TurnStateCore`] and returns `DuplexHost<IdleHost, NoopPolicy>`
    /// so `ExecutionHarness` hot reload is unlocked at compile time.
    pub fn close_session<Q: TurnPolicyHook>(
        self,
        _core: TurnStateCore<Q>,
    ) -> DuplexHost<IdleHost, P> {
        DuplexHost {
            harness: self.harness,
            harness_profile: self.harness_profile,
            first_clause_max_chars: self.first_clause_max_chars,
            clause_max_chars: self.clause_max_chars,
            filler_cache: self.filler_cache,
            reload_count: self.reload_count,
            last_reload_status: self.last_reload_status,
            last_reload_error: self.last_reload_error,
            active_connections: 0,
            active_ws_epoch: self.active_ws_epoch,
            next_cap_id: self.next_cap_id,
            next_ledger_seq: self.next_ledger_seq,
            policy_factory: self.policy_factory,
            _state: PhantomData,
        }
    }
}
