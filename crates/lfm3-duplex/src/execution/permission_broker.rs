//! Private `PermissionBroker` bridging asynchronous Tier 2A mutating tool calls and Tier 2B ACP
//! `session/request_permission` requests to [`crate::turn_core::TurnStateCore`]'s unified pure
//! `Side-effect gate` via `ExecEvent::PermissionRequested` and `ExecCommand::ResolvePermission`.

use std::{
    collections::BTreeMap,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use tokio::sync::oneshot;

use crate::turn_core::JobId;

/// Decision delivered back to a waiting Tier 2A or Tier 2B task once `TurnStateCore` resolves
/// a parked confirmation with `ActionCap<PermissionCommit>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PermissionDecision {
    pub approved: bool,
    pub reason: String,
}

struct PendingWaiter {
    job_id: JobId,
    tx: oneshot::Sender<PermissionDecision>,
}

/// Private oneshot registry owned exclusively by [`crate::execution::ExecutionRuntime`].
#[derive(Default)]
pub(crate) struct PermissionBroker {
    next_seq: AtomicU64,
    pending: Mutex<BTreeMap<String, PendingWaiter>>,
}

impl PermissionBroker {
    pub(crate) fn register(
        &self,
        job_id: &JobId,
        prefix: &str,
    ) -> (String, oneshot::Receiver<PermissionDecision>) {
        let seq = self.next_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let request_id = format!("{prefix}-{}-{seq}", job_id.as_str());
        let (tx, rx) = oneshot::channel();
        if let Ok(mut guard) = self.pending.lock() {
            guard.insert(
                request_id.clone(),
                PendingWaiter {
                    job_id: job_id.clone(),
                    tx,
                },
            );
        }
        (request_id, rx)
    }

    pub(crate) fn resolve(&self, request_id: &str, approved: bool, reason: String) -> bool {
        let waiter = self
            .pending
            .lock()
            .ok()
            .and_then(|mut g| g.remove(request_id));
        if let Some(w) = waiter {
            let _ = w.tx.send(PermissionDecision { approved, reason });
            true
        } else {
            false
        }
    }

    pub(crate) fn cancel_for_job(&self, job_id: &JobId, reason: &str) {
        let mut to_cancel = Vec::new();
        if let Ok(mut guard) = self.pending.lock() {
            let keys: Vec<String> = guard
                .iter()
                .filter(|(_, w)| w.job_id == *job_id)
                .map(|(k, _)| k.clone())
                .collect();
            for k in keys {
                if let Some(w) = guard.remove(&k) {
                    to_cancel.push(w);
                }
            }
        }
        for w in to_cancel {
            let _ = w.tx.send(PermissionDecision {
                approved: false,
                reason: reason.to_string(),
            });
        }
    }

    pub(crate) fn cancel_all(&self, reason: &str) {
        let drained: Vec<PendingWaiter> = self
            .pending
            .lock()
            .ok()
            .map(|mut g| {
                let keys: Vec<String> = g.keys().cloned().collect();
                keys.into_iter().filter_map(|k| g.remove(&k)).collect()
            })
            .unwrap_or_default();
        for w in drained {
            let _ = w.tx.send(PermissionDecision {
                approved: false,
                reason: reason.to_string(),
            });
        }
    }

    pub(crate) fn pending_count(&self) -> usize {
        self.pending.lock().map(|g| g.len()).unwrap_or(0)
    }
}
