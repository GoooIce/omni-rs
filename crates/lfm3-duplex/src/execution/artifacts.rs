//! Bounded `ArtifactStore` folding large (`> 2 KB`) tool outputs into compact [`ArtifactRef`]
//! handles with deterministic SHA-256 prefixes (reusing `execution_harness::sha256_hex`, zero new
//! external dependencies).

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{
    execution_harness::sha256_hex,
    turn_core::{ARTIFACT_FOLD_THRESHOLD_BYTES, ArtifactRef},
};

const DEFAULT_MAX_ARTIFACTS: usize = 64;
const DEFAULT_MAX_TOTAL_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_INLINE_PREVIEW_CHARS: usize = 200;

struct ArtifactStoreInner {
    entries: BTreeMap<String, String>,
    order: VecDeque<String>,
    total_bytes: usize,
}

/// Bounded in-memory store for oversized (`> 2 KB`) tool payloads shared across Tier 1 and
/// Tier 2A/2B jobs inside [`crate::execution::ExecutionRuntime`].
pub(crate) struct ArtifactStore {
    next_seq: AtomicU64,
    fold_threshold_bytes: usize,
    max_entries: usize,
    max_total_bytes: usize,
    inner: Mutex<ArtifactStoreInner>,
}

impl Default for ArtifactStore {
    fn default() -> Self {
        Self::new(
            ARTIFACT_FOLD_THRESHOLD_BYTES,
            DEFAULT_MAX_ARTIFACTS,
            DEFAULT_MAX_TOTAL_BYTES,
        )
    }
}

impl ArtifactStore {
    pub(crate) fn new(
        fold_threshold_bytes: usize,
        max_entries: usize,
        max_total_bytes: usize,
    ) -> Self {
        Self {
            next_seq: AtomicU64::new(0),
            fold_threshold_bytes: fold_threshold_bytes.max(128),
            max_entries: max_entries.max(4),
            max_total_bytes: max_total_bytes.max(4096),
            inner: Mutex::new(ArtifactStoreInner {
                entries: BTreeMap::new(),
                order: VecDeque::new(),
                total_bytes: 0,
            }),
        }
    }

    /// Folds `payload` into the store whenever `payload.len() > fold_threshold_bytes`, returning
    /// `(compact_summary_for_llm, Some(ArtifactRef))`. Payloads within the threshold pass through
    /// inline without allocation in the store.
    pub(crate) fn fold_if_oversized(&self, payload: &str) -> (String, Option<ArtifactRef>) {
        if payload.len() <= self.fold_threshold_bytes {
            return (payload.to_string(), None);
        }
        let seq = self.next_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let artifact_id = format!("art-{seq}");
        let byte_len = payload.len();
        let digest = sha256_hex(payload.as_bytes());
        let sha256_prefix = digest.chars().take(16).collect::<String>();
        let inline_preview = safe_char_preview(payload, DEFAULT_INLINE_PREVIEW_CHARS);

        if let Ok(mut guard) = self.inner.lock() {
            while (guard.entries.len() >= self.max_entries
                || guard.total_bytes.saturating_add(byte_len) > self.max_total_bytes)
                && let Some(oldest_id) = guard.order.pop_front()
            {
                if let Some(evicted) = guard.entries.remove(&oldest_id) {
                    guard.total_bytes = guard.total_bytes.saturating_sub(evicted.len());
                }
            }
            guard.total_bytes = guard.total_bytes.saturating_add(byte_len);
            guard
                .entries
                .insert(artifact_id.clone(), payload.to_string());
            guard.order.push_back(artifact_id.clone());
        }

        let summary = format!(
            "[artifact:{artifact_id} bytes={byte_len} sha256={sha256_prefix}] {inline_preview}"
        );
        let aref = ArtifactRef {
            artifact_id,
            byte_len,
            sha256_prefix,
            inline_preview,
        };
        (summary, Some(aref))
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn get(&self, artifact_id: &str) -> Option<String> {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.entries.get(artifact_id).cloned())
    }

    pub(crate) fn len(&self) -> usize {
        self.inner.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    pub(crate) fn clear(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.entries.clear();
            g.order.clear();
            g.total_bytes = 0;
        }
    }
}

fn safe_char_preview(s: &str, max_chars: usize) -> String {
    let compact = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for (count, ch) in compact.chars().enumerate() {
        if count >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}
