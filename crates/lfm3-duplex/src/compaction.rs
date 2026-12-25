//! `ProgressiveCompaction`: rolling audio+text retention window and silent-chunk KV rebuild scheduler.
//!
//! Keeps recent full `DuplexChunk` records (default 4 minutes = 1,500 chunks) intact while
//! folding older chunks into immutable text-only `CompactedSegment` summaries that strip
//! all acoustic tokens and speech frames. Compaction & KV rebuild triggers are strictly
//! deferred while the `FrontModel` is speaking so real-time 160 ms playback is never blocked.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::{
    error::{DuplexError, Result},
    protocol::{
        AUDIO_IN_TOKENS_PER_CHUNK, AUDIO_OUT_FRAMES_PER_CHUNK, CHUNK_MS,
        DEFAULT_RETENTION_WINDOW_CHUNKS, DuplexChunk, DuplexControlTokens, PayloadStatus,
        estimate_text_tokens,
    },
};

/// Default soft token ceiling for the active audio+text chunk window.
pub const DEFAULT_MAX_ACTIVE_TOKENS: usize = 12_000;

/// Configuration for `ProgressiveCompaction`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionConfig {
    /// Maximum number of full audio+text `DuplexChunk`s retained in the active window.
    /// Defaults to 1,500 chunks (4 minutes at 160 ms/chunk).
    pub active_window_chunks: usize,
    /// Soft token ceiling for the active window; exceeding it schedules compaction even
    /// before `active_window_chunks` is reached (e.g. under heavy external payload traffic).
    pub max_active_tokens: usize,
    /// Minimum number of excess chunks folded in one compaction pass to avoid thrashing.
    pub min_fold_batch_chunks: usize,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            active_window_chunks: DEFAULT_RETENTION_WINDOW_CHUNKS,
            max_active_tokens: DEFAULT_MAX_ACTIVE_TOKENS,
            min_fold_batch_chunks: 1,
        }
    }
}

impl CompactionConfig {
    /// Validates window sizes and batch thresholds.
    pub fn validate(&self) -> Result<()> {
        if self.active_window_chunks == 0 {
            return Err(DuplexError::Compaction(
                "active_window_chunks must be at least 1".into(),
            ));
        }
        if self.max_active_tokens < 8 {
            return Err(DuplexError::Compaction(
                "max_active_tokens must be at least 8".into(),
            ));
        }
        if self.min_fold_batch_chunks == 0 {
            return Err(DuplexError::Compaction(
                "min_fold_batch_chunks must be at least 1".into(),
            ));
        }
        Ok(())
    }
}

/// Reason a compaction and KV rebuild plan was scheduled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionTriggerReason {
    WindowDurationExceeded,
    TokenBudgetExceeded,
    Both,
}

/// Immutable text-only summary folded from older `DuplexChunk`s with acoustic payloads stripped.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactedSegment {
    pub segment_id: u64,
    pub start_chunk_index: u64,
    pub end_chunk_index: u64,
    pub start_ms: u64,
    pub end_ms: u64,
    pub folded_chunk_count: usize,
    pub stripped_audio_in_tokens: usize,
    pub stripped_audio_out_frames: usize,
    pub user_texts: Vec<String>,
    pub spoken_texts: Vec<String>,
    pub action_summaries: Vec<String>,
    pub rendered_summary: String,
    pub estimated_tokens: usize,
}

impl CompactedSegment {
    fn fold(segment_id: u64, chunks: &[DuplexChunk]) -> Result<Self> {
        let first = chunks
            .first()
            .ok_or_else(|| DuplexError::Compaction("cannot fold empty chunk slice".into()))?;
        let last = chunks
            .last()
            .ok_or_else(|| DuplexError::Compaction("cannot fold empty chunk slice".into()))?;

        let mut user_texts = Vec::new();
        let mut spoken_texts = Vec::new();
        let mut action_summaries = Vec::new();
        let mut stripped_audio_in_tokens = 0usize;
        let mut stripped_audio_out_frames = 0usize;

        for chunk in chunks {
            stripped_audio_in_tokens += AUDIO_IN_TOKENS_PER_CHUNK;
            if chunk.output.audio.frames().is_some() {
                stripped_audio_out_frames += AUDIO_OUT_FRAMES_PER_CHUNK;
            }
            if let Some(text) = &chunk.input.user_text {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    user_texts.push(trimmed.to_string());
                }
            }
            if let Some(context) = &chunk.input.context_text {
                let trimmed = context.trim();
                if !trimmed.is_empty() {
                    action_summaries.push(format!("context: {trimmed}"));
                }
            }
            for payload in &chunk.input.external_payloads {
                if payload.status == PayloadStatus::Final {
                    action_summaries.push(format!(
                        "result[{}]: {}",
                        payload.task_id,
                        payload.content.trim()
                    ));
                }
            }
            let spoken = chunk.output.spoken_text.trim();
            if !spoken.is_empty() {
                spoken_texts.push(spoken.to_string());
            }
            for action in &chunk.output.background_actions {
                action_summaries.push(action.compact_summary());
            }
        }

        let start_chunk_index = first.chunk_index;
        let end_chunk_index = last.chunk_index;
        let start_ms = first.timestamp_ms;
        let end_ms = end_chunk_index
            .saturating_add(1)
            .saturating_mul(u64::from(CHUNK_MS));

        let mut parts = Vec::new();
        parts.push(format!(
            "[chunks {start_chunk_index}..={end_chunk_index} | {start_ms}..{end_ms}ms]"
        ));
        if !user_texts.is_empty() {
            parts.push(format!("用户: {}", user_texts.join(" ")));
        }
        if !spoken_texts.is_empty() {
            parts.push(format!("助手: {}", spoken_texts.join("")));
        }
        if !action_summaries.is_empty() {
            parts.push(format!("后台: {}", action_summaries.join("; ")));
        }
        if user_texts.is_empty() && spoken_texts.is_empty() && action_summaries.is_empty() {
            parts.push("静默倾听片段".into());
        }

        let rendered_summary = parts.join(" | ");
        let estimated_tokens = 2 + estimate_text_tokens(&rendered_summary);

        Ok(Self {
            segment_id,
            start_chunk_index,
            end_chunk_index,
            start_ms,
            end_ms,
            folded_chunk_count: chunks.len(),
            stripped_audio_in_tokens,
            stripped_audio_out_frames,
            user_texts,
            spoken_texts,
            action_summaries,
            rendered_summary,
            estimated_tokens,
        })
    }
}

/// Explicit KV-cache rebuild plan emitted only on silent / low-load chunks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionPlan {
    pub triggered_at_chunk: u64,
    pub reason: CompactionTriggerReason,
    pub new_segment: CompactedSegment,
    pub retained_chunk_range: Option<(u64, u64)>,
    pub total_compacted_segments: usize,
    pub active_chunks_after: usize,
    pub active_tokens_after: usize,
    pub rebuild_kv_required: bool,
}

/// Rolling-window history manager implementing ADR-0017 `ProgressiveCompaction`.
#[derive(Clone, Debug)]
pub struct ProgressiveCompaction {
    config: CompactionConfig,
    compacted: Vec<CompactedSegment>,
    active: VecDeque<DuplexChunk>,
    active_tokens: usize,
    next_segment_id: u64,
    pending_rebuild: bool,
    last_chunk_index: Option<u64>,
}

impl ProgressiveCompaction {
    /// Creates a new `ProgressiveCompaction` state machine with validated settings.
    pub fn new(config: CompactionConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            compacted: Vec::new(),
            active: VecDeque::new(),
            active_tokens: 0,
            next_segment_id: 0,
            pending_rebuild: false,
            last_chunk_index: None,
        })
    }

    /// Returns the active configuration.
    pub fn config(&self) -> CompactionConfig {
        self.config
    }

    /// Returns immutable text-only compacted segments in chronological order.
    pub fn compacted_segments(&self) -> &[CompactedSegment] {
        &self.compacted
    }

    /// Returns retained full audio+text chunks within the active window.
    pub fn active_chunks(&self) -> &VecDeque<DuplexChunk> {
        &self.active
    }

    /// Returns the estimated token count currently inside the active window.
    pub fn active_tokens(&self) -> usize {
        self.active_tokens
    }

    /// Returns `true` when compaction is overdue but deferred because the front model is speaking.
    pub fn has_pending_rebuild(&self) -> bool {
        self.pending_rebuild
    }

    /// Total `audio_in` tokens stripped across all compacted segments.
    pub fn total_stripped_audio_in_tokens(&self) -> usize {
        self.compacted
            .iter()
            .map(|seg| seg.stripped_audio_in_tokens)
            .sum()
    }

    /// Total `audio_out` speech frames stripped across all compacted segments.
    pub fn total_stripped_audio_out_frames(&self) -> usize {
        self.compacted
            .iter()
            .map(|seg| seg.stripped_audio_out_frames)
            .sum()
    }

    /// Records a newly completed `DuplexChunk` and emits a `CompactionPlan` only when:
    /// 1. The active window exceeds its chunk or token budget, AND
    /// 2. The current chunk is silent (`AudioOutput::Silent`), so active speech is never blocked.
    pub fn record_chunk(&mut self, chunk: DuplexChunk) -> Result<Option<CompactionPlan>> {
        if let Some(prev) = self.last_chunk_index
            && chunk.chunk_index != prev + 1
        {
            return Err(DuplexError::Compaction(format!(
                "non-monotonic chunk_index: expected {}, got {}",
                prev + 1,
                chunk.chunk_index
            )));
        }

        let chunk_index = chunk.chunk_index;
        let is_silent = chunk.output.audio.is_silent();
        self.last_chunk_index = Some(chunk_index);
        self.active_tokens += chunk.estimated_tokens();
        self.active.push_back(chunk);

        let Some((fold_count, reason)) = self.compute_fold_need() else {
            return Ok(None);
        };

        if fold_count < self.config.min_fold_batch_chunks {
            return Ok(None);
        }

        if !is_silent {
            // Never trigger a KV rebuild while the front model is actively speaking.
            self.pending_rebuild = true;
            return Ok(None);
        }

        let mut folded = Vec::with_capacity(fold_count);
        for _ in 0..fold_count {
            if let Some(old) = self.active.pop_front() {
                self.active_tokens = self.active_tokens.saturating_sub(old.estimated_tokens());
                folded.push(old);
            }
        }

        let segment = CompactedSegment::fold(self.next_segment_id, &folded)?;
        self.next_segment_id += 1;
        self.compacted.push(segment.clone());
        self.pending_rebuild = false;

        let retained_chunk_range = match (self.active.front(), self.active.back()) {
            (Some(first), Some(last)) => Some((first.chunk_index, last.chunk_index)),
            _ => None,
        };

        Ok(Some(CompactionPlan {
            triggered_at_chunk: chunk_index,
            reason,
            new_segment: segment,
            retained_chunk_range,
            total_compacted_segments: self.compacted.len(),
            active_chunks_after: self.active.len(),
            active_tokens_after: self.active_tokens,
            rebuild_kv_required: true,
        }))
    }

    /// Renders all compacted text-only segments into the prefix text block used when
    /// rebuilding the front-model KV cache during a silent chunk.
    pub fn render_rebuild_prefix(&self, tokens: &DuplexControlTokens) -> String {
        let mut out = String::new();
        for segment in &self.compacted {
            out.push_str(&tokens.compacted_summary_start);
            out.push_str(&segment.rendered_summary);
            out.push('\n');
        }
        out
    }

    fn compute_fold_need(&self) -> Option<(usize, CompactionTriggerReason)> {
        let window_excess = self
            .active
            .len()
            .saturating_sub(self.config.active_window_chunks);
        let token_exceeded = self.active_tokens > self.config.max_active_tokens;

        if window_excess == 0 && !token_exceeded {
            return None;
        }

        let mut fold_count = window_excess;
        if token_exceeded {
            let mut remaining_tokens = self.active_tokens;
            let mut needed_for_tokens = 0usize;
            // Always keep at least the latest chunk in the active window.
            let max_foldable = self.active.len().saturating_sub(1);
            for chunk in self.active.iter().take(max_foldable) {
                if remaining_tokens <= self.config.max_active_tokens {
                    break;
                }
                remaining_tokens = remaining_tokens.saturating_sub(chunk.estimated_tokens());
                needed_for_tokens += 1;
            }
            fold_count = fold_count.max(needed_for_tokens);
        }

        // Preserve at least the current chunk in the active window.
        let fold_count = fold_count.min(self.active.len().saturating_sub(1));
        if fold_count == 0 {
            return None;
        }

        let reason = match (window_excess > 0, token_exceeded) {
            (true, true) => CompactionTriggerReason::Both,
            (true, false) => CompactionTriggerReason::WindowDurationExceeded,
            (false, true) => CompactionTriggerReason::TokenBudgetExceeded,
            (false, false) => return None,
        };

        Some((fold_count, reason))
    }
}
