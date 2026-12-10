//! Host-memory-aware residency budget and deterministic LRU eviction planner
//! shared by the desktop workbench (`r2t2-makepad`) and local HTTP API (`omni-api`).

use std::collections::BTreeMap;

use crate::catalog::CheckpointId;

/// Default share of host physical memory reserved for resident checkpoints (55%).
///
/// On 16 GiB Apple Silicon this yields ~9.45 GB, naturally degrading to single-model
/// mutual exclusion across ASR (5.0 GB), LFM3 (4.5 GB), TTS (7.2 GB), Hy-MT (15 GB)
/// and Qwen-Image (37 GB). On 36 GiB (~21.3 GB) it preserves hot switching between
/// ASR + TTS (12.2 GB) and clears idle checkpoints before loading 37 GB Qwen-Image.
pub const DEFAULT_BUDGET_SHARE_PERCENT: u64 = 55;

/// Conservative fallback physical memory (16 GiB) when host RAM cannot be probed.
pub const FALLBACK_HOST_MEMORY_BYTES: u64 = 16 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResidencyPolicy {
    /// Default: 55% of detected host physical memory (fallback 16 GiB).
    #[default]
    Auto,
    /// Explicit residency ceiling in bytes.
    BudgetBytes(u64),
    /// Disable automatic LRU eviction (e.g. large-RAM server `--keep-resident`).
    Unlimited,
}

impl ResidencyPolicy {
    pub fn from_budget_mb(mb: u64) -> Self {
        Self::BudgetBytes(mb.saturating_mul(1024 * 1024))
    }

    pub fn from_host_memory_bytes(host_memory_bytes: u64) -> Self {
        Self::BudgetBytes(budget_bytes_for_host_memory(host_memory_bytes))
    }

    pub fn resolve_budget_bytes(self) -> Option<u64> {
        match self {
            Self::Auto => Some(budget_bytes_for_host_memory(
                detect_host_memory_bytes().unwrap_or(FALLBACK_HOST_MEMORY_BYTES),
            )),
            Self::BudgetBytes(bytes) => Some(bytes),
            Self::Unlimited => None,
        }
    }
}

/// Detect host physical RAM in bytes on macOS (`hw.memsize`) and Unix (`sysconf`),
/// returning `None` on unsupported targets or OS error.
pub fn detect_host_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut memsize: u64 = 0;
        let mut size = std::mem::size_of::<u64>();
        let rc = unsafe {
            libc::sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&raw mut memsize).cast::<libc::c_void>(),
                &raw mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && size == std::mem::size_of::<u64>() && memsize > 0 {
            Some(memsize)
        } else {
            None
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if pages > 0 && page_size > 0 {
            u64::try_from(pages)
                .ok()
                .and_then(|p| u64::try_from(page_size).ok().and_then(|s| p.checked_mul(s)))
        } else {
            None
        }
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Compute the default residency ceiling for a given physical memory size.
pub fn budget_bytes_for_host_memory(host_memory_bytes: u64) -> u64 {
    ((u128::from(host_memory_bytes) * u128::from(DEFAULT_BUDGET_SHARE_PERCENT)) / 100) as u64
}

/// Estimated memory footprint for a single pinned catalog checkpoint.
pub fn estimated_bytes_for_checkpoint(id: CheckpointId) -> u64 {
    id.descriptor().estimated_bytes
}

/// Saturating sum of estimated memory footprints for a checkpoint group.
pub fn estimated_bytes_for_checkpoints(ids: &[CheckpointId]) -> u64 {
    ids.iter().fold(0u64, |acc, id| {
        acc.saturating_add(id.descriptor().estimated_bytes)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentEntry<K> {
    pub key: K,
    pub estimated_bytes: u64,
    pub active: bool,
    pub last_used_seq: u64,
}

#[derive(Clone, Copy, Debug)]
struct SlotEntry {
    estimated_bytes: u64,
    active: bool,
    last_used_seq: u64,
}

#[derive(Clone, Debug)]
pub struct ResidencyBudget<K> {
    budget_bytes: Option<u64>,
    clock: u64,
    entries: BTreeMap<K, SlotEntry>,
}

impl<K: Copy + Ord> Default for ResidencyBudget<K> {
    fn default() -> Self {
        Self::from_policy(ResidencyPolicy::Auto)
    }
}

impl<K: Copy + Ord> ResidencyBudget<K> {
    pub fn from_policy(policy: ResidencyPolicy) -> Self {
        Self {
            budget_bytes: policy.resolve_budget_bytes(),
            clock: 0,
            entries: BTreeMap::new(),
        }
    }

    pub fn from_host_memory_bytes(host_memory_bytes: u64) -> Self {
        Self::from_policy(ResidencyPolicy::from_host_memory_bytes(host_memory_bytes))
    }

    pub fn with_budget_bytes(budget_bytes: u64) -> Self {
        Self::from_policy(ResidencyPolicy::BudgetBytes(budget_bytes))
    }

    pub fn unlimited() -> Self {
        Self::from_policy(ResidencyPolicy::Unlimited)
    }

    pub fn budget_bytes(&self) -> Option<u64> {
        self.budget_bytes
    }

    pub fn resident_bytes(&self) -> u64 {
        self.entries
            .values()
            .fold(0u64, |acc, entry| acc.saturating_add(entry.estimated_bytes))
    }

    pub fn is_resident(&self, key: K) -> bool {
        self.entries.contains_key(&key)
    }

    /// Snapshot of resident entries ordered most-recently-used first.
    pub fn resident_entries(&self) -> Vec<ResidentEntry<K>> {
        let mut out: Vec<ResidentEntry<K>> = self
            .entries
            .iter()
            .map(|(&key, entry)| ResidentEntry {
                key,
                estimated_bytes: entry.estimated_bytes,
                active: entry.active,
                last_used_seq: entry.last_used_seq,
            })
            .collect();
        out.sort_by(|a, b| {
            b.last_used_seq
                .cmp(&a.last_used_seq)
                .then_with(|| a.key.cmp(&b.key))
        });
        out
    }

    /// Plan which idle resident modalities must be evicted (LRU-first) before
    /// loading or running `target` with `target_bytes`.
    ///
    /// Guarantees:
    /// - Active modalities are never returned for eviction.
    /// - `target` itself is never returned for eviction.
    /// - If `target_bytes` alone exceeds the budget, all other idle modalities are evicted.
    /// - Under `ResidencyPolicy::Unlimited`, returns an empty list.
    pub fn plan_evictions(&self, target: K, target_bytes: u64) -> Vec<K> {
        let Some(budget) = self.budget_bytes else {
            return Vec::new();
        };

        let other_bytes = self
            .entries
            .iter()
            .filter(|&(key, _)| *key != target)
            .fold(0u64, |acc, (_, entry)| {
                acc.saturating_add(entry.estimated_bytes)
            });
        let mut projected = other_bytes.saturating_add(target_bytes);
        if projected <= budget {
            return Vec::new();
        }

        let mut idle_candidates: Vec<(u64, K, u64)> = self
            .entries
            .iter()
            .filter(|&(key, entry)| *key != target && !entry.active)
            .map(|(&key, entry)| (entry.last_used_seq, key, entry.estimated_bytes))
            .collect();
        idle_candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut victims = Vec::new();
        for (_, key, bytes) in idle_candidates {
            if projected <= budget {
                break;
            }
            victims.push(key);
            projected = projected.saturating_sub(bytes);
        }
        victims
    }

    /// Plan manual unloading of every currently idle resident modality (LRU-first),
    /// preserving any modality that is actively running a task.
    pub fn plan_idle_evictions(&self) -> Vec<K> {
        let mut idle: Vec<(u64, K)> = self
            .entries
            .iter()
            .filter(|(_, entry)| !entry.active)
            .map(|(&key, entry)| (entry.last_used_seq, key))
            .collect();
        idle.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        idle.into_iter().map(|(_, key)| key).collect()
    }

    fn next_seq(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    pub fn record_loaded(&mut self, key: K, estimated_bytes: u64) {
        let seq = self.next_seq();
        let active = self.entries.get(&key).is_some_and(|entry| entry.active);
        self.entries.insert(
            key,
            SlotEntry {
                estimated_bytes,
                active,
                last_used_seq: seq,
            },
        );
    }

    pub fn record_unloaded(&mut self, key: K) -> bool {
        self.entries.remove(&key).is_some()
    }

    pub fn touch(&mut self, key: K) {
        if self.entries.contains_key(&key) {
            let seq = self.next_seq();
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.last_used_seq = seq;
            }
        }
    }

    pub fn set_active(&mut self, key: K, active: bool) {
        if self.entries.contains_key(&key) {
            let seq = self.next_seq();
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.active = active;
                entry.last_used_seq = seq;
            }
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn sixteen_gib_host_degrades_to_single_model_mutual_exclusion() {
        let mut budget = ResidencyBudget::from_host_memory_bytes(16 * GIB);
        assert_eq!(budget.budget_bytes(), Some(9_448_928_051));

        let asr = CheckpointId::Confucius4R2t2;
        let tts = CheckpointId::BreezeTts2;
        let omni = CheckpointId::Lfm3Omni2b;
        let asr_bytes = estimated_bytes_for_checkpoint(asr);
        let tts_bytes = estimated_bytes_for_checkpoint(tts);
        let omni_bytes = estimated_bytes_for_checkpoint(omni);

        assert_eq!(
            budget.plan_evictions(asr, asr_bytes),
            Vec::<CheckpointId>::new()
        );
        budget.record_loaded(asr, asr_bytes);
        assert_eq!(budget.resident_bytes(), 5_000_000_000);

        // Switching to TTS (7.2 GB) exceeds 16 GiB * 55% (~9.45 GB) -> evicts ASR.
        assert_eq!(budget.plan_evictions(tts, tts_bytes), vec![asr]);
        assert!(budget.record_unloaded(asr));
        budget.record_loaded(tts, tts_bytes);

        // Switching to LFM3 (4.5 GB) exceeds budget with TTS -> evicts TTS.
        assert_eq!(budget.plan_evictions(omni, omni_bytes), vec![tts]);
        assert!(budget.record_unloaded(tts));
        budget.record_loaded(omni, omni_bytes);

        // Even ASR (5.0 GB) + LFM3 (4.5 GB) = 9.5 GB > 9.45 GB -> evicts LFM3.
        assert_eq!(budget.plan_evictions(asr, asr_bytes), vec![omni]);
    }

    #[test]
    fn thirty_six_gib_preserves_asr_tts_hot_switch_and_clears_idle_before_giant_image() {
        let mut budget = ResidencyBudget::from_host_memory_bytes(36 * GIB);
        assert_eq!(budget.budget_bytes(), Some(21_260_088_115));

        let asr = CheckpointId::Confucius4R2t2; // 5.0 GB
        let tts = CheckpointId::BreezeTts2; // 7.2 GB
        let omni = CheckpointId::Lfm3Omni2b; // 4.5 GB
        let trans = CheckpointId::HyMt2_7b; // 15.0 GB
        let image = CheckpointId::QwenImage21Turbo; // 37.0 GB

        // ASR -> TTS hot switch fits (12.2 GB <= 21.26 GB).
        assert!(
            budget
                .plan_evictions(asr, estimated_bytes_for_checkpoint(asr))
                .is_empty()
        );
        budget.record_loaded(asr, estimated_bytes_for_checkpoint(asr));
        assert!(
            budget
                .plan_evictions(tts, estimated_bytes_for_checkpoint(tts))
                .is_empty()
        );
        budget.record_loaded(tts, estimated_bytes_for_checkpoint(tts));

        // Reuse ASR so TTS becomes LRU, then load LFM3 (16.7 GB <= 21.26 GB).
        budget.touch(asr);
        assert!(
            budget
                .plan_evictions(omni, estimated_bytes_for_checkpoint(omni))
                .is_empty()
        );
        budget.record_loaded(omni, estimated_bytes_for_checkpoint(omni));

        // Loading Hy-MT (15.0 GB) needs to drop TTS (7.2 GB) and ASR (5.0 GB) in LRU order,
        // leaving LFM3 (4.5 GB) + Hy-MT (15.0 GB) = 19.5 GB <= 21.26 GB.
        let victims = budget.plan_evictions(trans, estimated_bytes_for_checkpoint(trans));
        assert_eq!(victims, vec![tts, asr]);
        for v in victims {
            assert!(budget.record_unloaded(v));
        }
        budget.record_loaded(trans, estimated_bytes_for_checkpoint(trans));
        assert_eq!(budget.resident_bytes(), 19_500_000_000);

        // Single 37 GB Qwen-Image alone exceeds the 21.26 GB budget: clear ALL remaining idle models.
        let victims = budget.plan_evictions(image, estimated_bytes_for_checkpoint(image));
        assert_eq!(victims, vec![omni, trans]);
        for v in victims {
            assert!(budget.record_unloaded(v));
        }
        budget.record_loaded(image, estimated_bytes_for_checkpoint(image));
        assert_eq!(budget.resident_bytes(), 37_000_000_000);
    }

    #[test]
    fn sixty_four_gib_keeps_all_four_language_audio_models_and_evicts_lru_for_image() {
        let mut budget = ResidencyBudget::from_host_memory_bytes(64 * GIB);
        assert_eq!(budget.budget_bytes(), Some(37_795_712_204));

        let asr = CheckpointId::Confucius4R2t2;
        let tts = CheckpointId::BreezeTts2;
        let omni = CheckpointId::Lfm3Omni2b;
        let trans = CheckpointId::HyMt2_7b;
        let image = CheckpointId::QwenImage21Turbo;

        for id in [asr, tts, omni, trans] {
            let bytes = estimated_bytes_for_checkpoint(id);
            assert!(budget.plan_evictions(id, bytes).is_empty());
            budget.record_loaded(id, bytes);
        }
        assert_eq!(budget.resident_bytes(), 31_700_000_000);

        // Touch ASR so LRU order becomes [tts, omni, trans, asr].
        budget.touch(asr);
        let entries = budget.resident_entries();
        assert_eq!(entries[0].key, asr);
        assert_eq!(entries[3].key, tts);

        // Loading Qwen-Image (37.0 GB) requires evicting all 4 in exact LRU order.
        let victims = budget.plan_evictions(image, estimated_bytes_for_checkpoint(image));
        assert_eq!(victims, vec![tts, omni, trans, asr]);
    }

    #[test]
    fn active_modalities_are_never_evicted_by_budget_or_manual_unload() {
        let mut budget = ResidencyBudget::from_host_memory_bytes(16 * GIB);
        let asr = CheckpointId::Confucius4R2t2;
        let tts = CheckpointId::BreezeTts2;
        let omni = CheckpointId::Lfm3Omni2b;
        let image = CheckpointId::QwenImage21Turbo;

        budget.record_loaded(asr, estimated_bytes_for_checkpoint(asr));
        budget.record_loaded(tts, estimated_bytes_for_checkpoint(tts));
        budget.set_active(asr, true);

        // Even though ASR is older than TTS, ASR is active and must never be evicted.
        assert_eq!(
            budget.plan_evictions(image, estimated_bytes_for_checkpoint(image)),
            vec![tts]
        );
        assert_eq!(budget.plan_idle_evictions(), vec![tts]);

        // Manual unload removes idle TTS and keeps active ASR resident.
        for idle in budget.plan_idle_evictions() {
            assert!(budget.record_unloaded(idle));
        }
        assert!(budget.is_resident(asr));
        assert!(!budget.is_resident(tts));

        // Once ASR becomes idle, manual unload and new loads can evict it.
        budget.set_active(asr, false);
        assert_eq!(
            budget.plan_evictions(omni, estimated_bytes_for_checkpoint(omni)),
            vec![asr]
        );
        assert_eq!(budget.plan_idle_evictions(), vec![asr]);
    }

    #[test]
    fn policy_overrides_checkpoint_groups_and_host_memory_probe() {
        let mut unlimited = ResidencyBudget::<CheckpointId>::unlimited();
        assert_eq!(unlimited.budget_bytes(), None);
        for id in [
            CheckpointId::Confucius4R2t2,
            CheckpointId::BreezeTts2,
            CheckpointId::QwenImage21Turbo,
        ] {
            let bytes = estimated_bytes_for_checkpoint(id);
            assert!(unlimited.plan_evictions(id, bytes).is_empty());
            unlimited.record_loaded(id, bytes);
        }
        assert_eq!(unlimited.resident_bytes(), 49_200_000_000);

        let policy_mb = ResidencyPolicy::from_budget_mb(8192);
        assert_eq!(policy_mb.resolve_budget_bytes(), Some(8 * GIB));

        let music_bytes =
            estimated_bytes_for_checkpoints(&[CheckpointId::Yue2_3b, CheckpointId::Yue2Vae]);
        assert_eq!(music_bytes, 7_330_000_000);

        #[cfg(unix)]
        {
            let host = detect_host_memory_bytes().expect("unix host memory probe");
            assert!(host >= 1024 * 1024 * 1024, "unexpected host RAM: {host}");
            assert_eq!(
                ResidencyPolicy::Auto.resolve_budget_bytes(),
                Some(budget_bytes_for_host_memory(host))
            );
        }
    }
}
