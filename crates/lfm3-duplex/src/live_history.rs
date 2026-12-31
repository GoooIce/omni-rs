//! Token-budget-driven `Progressive compaction` text history and rolling `Session summary`
//! state (`LiveTextHistory`) extracted cleanly from the acoustic front-end domain (`ADR-0025`).
//!
//! Pure text dialogue memory with zero acoustic, PCM, or hardware dependencies.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Near-window token budget ceiling for `Progressive compaction` (`ADR-0022`).
pub const NEAR_WINDOW_MAX_TOKENS: usize = 512;

/// Hard minimum number of recent complete entries always retained in the near window.
pub const NEAR_WINDOW_MIN_ENTRIES: usize = 2;

/// Maximum Unicode character length retained for a single entry's `user_text` transcript.
pub const MAX_HISTORY_USER_TEXT_CHARS: usize = 240;

/// Lightweight placeholder stored immediately on `UTTERANCE_EOS` while idle `post_turn_asr`
/// waits for a `>= 320 ms` silence window (Wave 3, ADR-0022).
pub const PLACEHOLDER_USER_TEXT: &str = "（口语输入）";

/// Minimum evicted entries accumulated before triggering an async `Session summary` refresh.
pub const SESSION_SUMMARY_TRIGGER_ENTRIES: usize = 2;

/// Minimum evicted tokens accumulated before triggering an async `Session summary` refresh.
pub const SESSION_SUMMARY_TRIGGER_TOKENS: usize = 120;

/// Hard token ceiling for the rolling `Session summary` slot (`ADR-0022`).
pub const SESSION_SUMMARY_MAX_TOKENS: usize = 200;

/// Hard Unicode character ceiling for the rolling `Session summary` slot (~150–180 Chinese chars).
pub const SESSION_SUMMARY_MAX_CHARS: usize = 180;

const MAX_PENDING_SUMMARY_ENTRIES: usize = 32;

/// Shared token-counting callback (`Arc` so `LiveTextHistory` stays `Clone + Send + Sync`).
pub type TokenCounter = Arc<dyn Fn(&str) -> usize + Send + Sync>;

/// Structured multi-turn entry stored in [`LiveTextHistory`].
///
/// Enforces **G1 prompt integrity**: every persisted `ToolInteraction` carries a non-empty
/// `<tool_call>` XML block paired with a non-empty real or cancelled `<tool_response>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiveHistoryEntry {
    /// Standard `(user, assistant)` QA turn.
    Qa {
        user_text: String,
        assistant_text: String,
    },
    /// Foreground tool-calling turn with mandatory G1 `<tool_call>` / `<tool_response>` pairing.
    ToolInteraction {
        call_id: String,
        user_text: String,
        tool_call_xml: String,
        tool_response_text: String,
        final_assistant_text: Option<String>,
    },
    /// Reserved for Wave 3 proactive background delegation announcements.
    BackgroundAnnouncement {
        task_id: String,
        tool_name: Option<String>,
        summary: String,
        spoken_text: String,
    },
}

impl LiveHistoryEntry {
    fn last_assistant_text(&self) -> Option<&str> {
        match self {
            Self::Qa { assistant_text, .. } => Some(assistant_text.as_str()),
            Self::ToolInteraction {
                final_assistant_text,
                ..
            } => final_assistant_text.as_deref(),
            Self::BackgroundAnnouncement { spoken_text, .. } => {
                (!spoken_text.is_empty()).then_some(spoken_text.as_str())
            }
        }
    }
}

/// Lightweight conservative token estimator used in weight-free tests or when no real
/// tokenizer callback is attached. Counts non-ASCII characters (CJK) as ~1 token each and
/// ASCII runs at ~4 chars/token (always `>= 1` for non-empty text).
pub fn estimate_text_tokens(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let mut non_ascii = 0usize;
    let mut ascii = 0usize;
    for ch in trimmed.chars() {
        if ch.is_ascii() {
            ascii += 1;
        } else {
            non_ascii += 1;
        }
    }
    (non_ascii + ascii.div_ceil(4)).max(1)
}

/// Estimates total prompt tokens occupied by one [`LiveHistoryEntry`] (including ChatML role
/// headers / `<think></think>` / tool framing overhead).
pub fn estimate_entry_tokens_with<F: Fn(&str) -> usize>(
    entry: &LiveHistoryEntry,
    count_fn: &F,
) -> usize {
    match entry {
        LiveHistoryEntry::Qa {
            user_text,
            assistant_text,
        } => 12 + count_fn(user_text) + count_fn(assistant_text),
        LiveHistoryEntry::ToolInteraction {
            user_text,
            tool_call_xml,
            tool_response_text,
            final_assistant_text,
            ..
        } => {
            let mut total =
                24 + count_fn(user_text) + count_fn(tool_call_xml) + count_fn(tool_response_text);
            if let Some(final_text) = final_assistant_text
                && !final_text.trim().is_empty()
            {
                total += 8 + count_fn(final_text);
            }
            total
        }
        LiveHistoryEntry::BackgroundAnnouncement {
            task_id,
            summary,
            spoken_text,
            ..
        } => {
            let mut total = 14 + count_fn(task_id) + count_fn(summary);
            if !spoken_text.trim().is_empty() {
                total += 8 + count_fn(spoken_text);
            }
            total
        }
    }
}

/// Truncates a single entry's `user_text` safely to `<= MAX_HISTORY_USER_TEXT_CHARS` Unicode
/// characters so an anomalously long ASR transcript cannot blow out the near-window budget.
pub fn sanitize_history_user_text(user_text: &str) -> String {
    let trimmed = user_text.trim();
    if trimmed.is_empty() {
        return "（语音提问）".to_string();
    }
    let count = trimmed.chars().count();
    if count <= MAX_HISTORY_USER_TEXT_CHARS {
        return trimmed.to_string();
    }
    let keep = MAX_HISTORY_USER_TEXT_CHARS.saturating_sub(1);
    let mut out: String = trimmed.chars().take(keep).collect();
    out.push('…');
    out
}

/// Sanitizes and hard-truncates a rolling `Session summary` to both `<= max_chars` Unicode
/// characters and `<= max_tokens` tokens, stripping any stray ChatML or tool XML control tags.
pub fn truncate_session_summary(
    raw: &str,
    max_chars: usize,
    max_tokens: usize,
    counter: Option<&TokenCounter>,
) -> String {
    let mut cleaned = raw.trim().to_string();
    for marker in [
        "<|startoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tools>",
        "</tools>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ] {
        cleaned = cleaned.replace(marker, "");
    }
    let compact: String = cleaned
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if compact.is_empty() || max_chars == 0 || max_tokens == 0 {
        return String::new();
    }

    let count_toks = |s: &str| -> usize {
        if let Some(c) = counter {
            c(s)
        } else {
            estimate_text_tokens(s)
        }
    };

    let chars: Vec<char> = compact.chars().collect();
    let mut end = chars.len().min(max_chars);
    let mut candidate: String = chars[..end].iter().collect();
    while end > 0 && count_toks(&candidate) > max_tokens {
        end -= 1;
        candidate = chars[..end].iter().collect();
    }
    candidate.trim().to_string()
}

/// One evicted near-window entry queued for asynchronous rolling merge into `Session summary`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingSummaryItem {
    seq: u64,
    entry: LiveHistoryEntry,
    tokens: usize,
}

/// Snapshot payload handed to the async background `Session summary` task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionSummaryJob {
    pub existing_summary: Option<String>,
    pub evicted_entries: Vec<LiveHistoryEntry>,
    pub up_to_seq: u64,
    pub pending_tokens: usize,
}

/// Token-budget-driven `Progressive compaction` text history for `LiveP1aSession` (`ADR-0022`).
///
/// Retains the recent near window within `NEAR_WINDOW_MAX_TOKENS (512)` while guaranteeing at
/// least `NEAR_WINDOW_MIN_ENTRIES (2)` complete entries, queues evicted turns in
/// `pending_summary_entries` for asynchronous `Session summary` rolling compression, and tracks
/// monotonic `history_revision` / `summary_revision` for two-tier `Conversation checkpoint`.
#[derive(Clone)]
pub struct LiveTextHistory {
    entries: VecDeque<LiveHistoryEntry>,
    entry_tokens: VecDeque<usize>,
    entry_turn_ids: VecDeque<Option<u64>>,
    total_tokens: usize,
    max_tokens: usize,
    min_entries: usize,
    max_turns: Option<usize>,
    token_counter: Option<TokenCounter>,
    pending_summary_entries: VecDeque<PendingSummaryItem>,
    pending_summary_tokens: usize,
    next_evict_seq: u64,
    session_summary: Option<String>,
    history_revision: u64,
    summary_revision: u64,
}

impl fmt::Debug for LiveTextHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveTextHistory")
            .field("entries_len", &self.entries.len())
            .field("total_tokens", &self.total_tokens)
            .field("max_tokens", &self.max_tokens)
            .field("min_entries", &self.min_entries)
            .field("max_turns", &self.max_turns)
            .field("pending_summary_len", &self.pending_summary_entries.len())
            .field("pending_summary_tokens", &self.pending_summary_tokens)
            .field("has_session_summary", &self.session_summary.is_some())
            .field("history_revision", &self.history_revision)
            .field("summary_revision", &self.summary_revision)
            .finish()
    }
}

impl LiveTextHistory {
    /// Creates a count-capped history (backward-compatible constructor used by explicit-cap tests)
    /// while still enforcing `NEAR_WINDOW_MAX_TOKENS`.
    pub fn new(max_turns: usize) -> Self {
        let cap = max_turns.max(1);
        Self {
            entries: VecDeque::with_capacity(cap + 1),
            entry_tokens: VecDeque::with_capacity(cap + 1),
            entry_turn_ids: VecDeque::with_capacity(cap + 1),
            total_tokens: 0,
            max_tokens: NEAR_WINDOW_MAX_TOKENS,
            min_entries: cap.min(NEAR_WINDOW_MIN_ENTRIES),
            max_turns: Some(cap),
            token_counter: None,
            pending_summary_entries: VecDeque::new(),
            pending_summary_tokens: 0,
            next_evict_seq: 0,
            session_summary: None,
            history_revision: 0,
            summary_revision: 0,
        }
    }

    /// Creates a pure token-budget-driven near-window history (`ADR-0022`).
    pub fn with_token_budget(max_tokens: usize, min_entries: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(8),
            entry_tokens: VecDeque::with_capacity(8),
            entry_turn_ids: VecDeque::with_capacity(8),
            total_tokens: 0,
            max_tokens: max_tokens.max(32),
            min_entries: min_entries.max(1),
            max_turns: None,
            token_counter: None,
            pending_summary_entries: VecDeque::new(),
            pending_summary_tokens: 0,
            next_evict_seq: 0,
            session_summary: None,
            history_revision: 0,
            summary_revision: 0,
        }
    }

    /// Attaches a real tokenizer callback (or test estimator) and recounts cached entry lengths.
    pub fn set_token_counter(&mut self, counter: TokenCounter) {
        self.token_counter = Some(counter);
        let mut total = 0usize;
        self.entry_tokens.clear();
        for entry in &self.entries {
            let toks = self.count_entry_tokens(entry);
            self.entry_tokens.push_back(toks);
            total = total.saturating_add(toks);
        }
        self.total_tokens = total;
        self.evict_to_budget();
    }

    fn count_entry_tokens(&self, entry: &LiveHistoryEntry) -> usize {
        if let Some(ref counter) = self.token_counter {
            estimate_entry_tokens_with(entry, &|s| counter(s))
        } else {
            estimate_entry_tokens_with(entry, &estimate_text_tokens)
        }
    }

    pub fn history_revision(&self) -> u64 {
        self.history_revision
    }

    pub fn summary_revision(&self) -> u64 {
        self.summary_revision
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn min_entries(&self) -> usize {
        self.min_entries
    }

    pub fn pending_summary_len(&self) -> usize {
        self.pending_summary_entries.len()
    }

    pub fn pending_summary_tokens(&self) -> usize {
        self.pending_summary_tokens
    }

    pub fn session_summary(&self) -> Option<&str> {
        self.session_summary.as_deref()
    }

    /// Returns `true` when evicted entries have accumulated enough volume to trigger an async
    /// `Session summary` refresh (`>= 2` entries OR `>= 120` evicted tokens).
    pub fn should_trigger_summary(&self) -> bool {
        self.pending_summary_entries.len() >= SESSION_SUMMARY_TRIGGER_ENTRIES
            || self.pending_summary_tokens >= SESSION_SUMMARY_TRIGGER_TOKENS
    }

    /// Captures a read-only [`SessionSummaryJob`] if the trigger threshold is met.
    pub fn snapshot_summary_job(&self) -> Option<SessionSummaryJob> {
        if !self.should_trigger_summary() {
            return None;
        }
        let up_to_seq = self.pending_summary_entries.back()?.seq;
        let evicted_entries = self
            .pending_summary_entries
            .iter()
            .map(|item| item.entry.clone())
            .collect();
        Some(SessionSummaryJob {
            existing_summary: self.session_summary.clone(),
            evicted_entries,
            up_to_seq,
            pending_tokens: self.pending_summary_tokens,
        })
    }

    /// Applies an asynchronously computed rolling `Session summary`, hard-truncating it to
    /// `<= SESSION_SUMMARY_MAX_CHARS (180)` chars and `<= SESSION_SUMMARY_MAX_TOKENS (200)` tokens,
    /// draining merged `pending_summary_entries` up to `up_to_seq`, and bumping `summary_revision`.
    pub fn apply_session_summary(&mut self, raw_summary: &str, up_to_seq: u64) -> bool {
        let clean = truncate_session_summary(
            raw_summary,
            SESSION_SUMMARY_MAX_CHARS,
            SESSION_SUMMARY_MAX_TOKENS,
            self.token_counter.as_ref(),
        );
        if clean.is_empty() {
            return false;
        }
        while let Some(front) = self.pending_summary_entries.front() {
            if front.seq <= up_to_seq {
                if let Some(removed) = self.pending_summary_entries.pop_front() {
                    self.pending_summary_tokens =
                        self.pending_summary_tokens.saturating_sub(removed.tokens);
                }
            } else {
                break;
            }
        }
        self.session_summary = Some(clean);
        self.summary_revision = self.summary_revision.saturating_add(1);
        true
    }

    pub fn clear(&mut self) {
        let had_entries = !self.entries.is_empty();
        let had_summary = self.session_summary.is_some();
        self.entries.clear();
        self.entry_tokens.clear();
        self.entry_turn_ids.clear();
        self.total_tokens = 0;
        self.pending_summary_entries.clear();
        self.pending_summary_tokens = 0;
        self.session_summary = None;
        if had_entries {
            self.history_revision = self.history_revision.saturating_add(1);
        }
        if had_summary {
            self.summary_revision = self.summary_revision.saturating_add(1);
        }
    }

    /// Returns the full structured history entries in chronological order.
    pub fn entries(&self) -> &VecDeque<LiveHistoryEntry> {
        &self.entries
    }

    /// Returns up to the latest `limit` structured history entries in chronological order.
    pub fn recent_entries(&self, limit: usize) -> Vec<LiveHistoryEntry> {
        let skip = self.entries.len().saturating_sub(limit);
        self.entries.iter().skip(skip).cloned().collect()
    }

    /// Backward-compatible projection of QA / completed tool turns as `(user, assistant)` pairs.
    pub fn turns(&self) -> Vec<(String, String)> {
        self.entries
            .iter()
            .filter_map(|e| match e {
                LiveHistoryEntry::Qa {
                    user_text,
                    assistant_text,
                } => Some((user_text.clone(), assistant_text.clone())),
                LiveHistoryEntry::ToolInteraction {
                    user_text,
                    final_assistant_text: Some(asst),
                    ..
                } => Some((user_text.clone(), asst.clone())),
                _ => None,
            })
            .collect()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn clean_user_text(user_text: &str) -> String {
        sanitize_history_user_text(user_text)
    }

    fn evict_to_budget(&mut self) -> bool {
        let mut evicted_any = false;
        while self.entries.len() > 1
            && ((self.entries.len() > self.min_entries && self.total_tokens > self.max_tokens)
                || self.max_turns.is_some_and(|cap| self.entries.len() > cap))
        {
            if let (Some(entry), Some(toks)) =
                (self.entries.pop_front(), self.entry_tokens.pop_front())
            {
                let _ = self.entry_turn_ids.pop_front();
                self.total_tokens = self.total_tokens.saturating_sub(toks);
                self.next_evict_seq = self.next_evict_seq.saturating_add(1);
                if self.pending_summary_entries.len() >= MAX_PENDING_SUMMARY_ENTRIES
                    && let Some(dropped) = self.pending_summary_entries.pop_front()
                {
                    self.pending_summary_tokens =
                        self.pending_summary_tokens.saturating_sub(dropped.tokens);
                }
                self.pending_summary_tokens = self.pending_summary_tokens.saturating_add(toks);
                self.pending_summary_entries.push_back(PendingSummaryItem {
                    seq: self.next_evict_seq,
                    entry,
                    tokens: toks,
                });
                evicted_any = true;
            } else {
                break;
            }
        }
        evicted_any
    }

    fn push_entry_bounded(&mut self, entry: LiveHistoryEntry) {
        self.push_entry_bounded_with_turn_id(entry, None);
    }

    fn push_entry_bounded_with_turn_id(&mut self, entry: LiveHistoryEntry, turn_id: Option<u64>) {
        let toks = self.count_entry_tokens(&entry);
        self.entries.push_back(entry);
        self.entry_tokens.push_back(toks);
        self.entry_turn_ids.push_back(turn_id);
        self.total_tokens = self.total_tokens.saturating_add(toks);
        let _ = self.evict_to_budget();
        self.history_revision = self.history_revision.saturating_add(1);
    }

    fn recount_entry_at(&mut self, idx: usize) {
        if let Some(entry) = self.entries.get(idx) {
            let new_toks = self.count_entry_tokens(entry);
            if let Some(old_toks) = self.entry_tokens.get_mut(idx) {
                self.total_tokens = self
                    .total_tokens
                    .saturating_sub(*old_toks)
                    .saturating_add(new_toks);
                *old_toks = new_toks;
            }
        }
        let _ = self.evict_to_budget();
    }

    /// Appends a completed QA turn, skipping empty assistant replies and deduplicating consecutive
    /// identical assistant texts so an accidental fallback can never become a multi-copy attractor.
    pub fn push_turn(&mut self, user_text: &str, assistant_text: &str) -> bool {
        self.push_turn_inner(None, user_text, assistant_text)
    }

    /// Appends a completed QA turn tagged with `turn_id` so deferred idle `post_turn_asr` can
    /// backfill the real transcript later and bump `history_revision`.
    pub fn push_turn_with_id(
        &mut self,
        turn_id: u64,
        user_text: &str,
        assistant_text: &str,
    ) -> bool {
        self.push_turn_inner(Some(turn_id), user_text, assistant_text)
    }

    fn push_turn_inner(
        &mut self,
        turn_id: Option<u64>,
        user_text: &str,
        assistant_text: &str,
    ) -> bool {
        let a = assistant_text.trim();
        if a.is_empty() {
            return false;
        }
        if self
            .entries
            .back()
            .and_then(LiveHistoryEntry::last_assistant_text)
            .is_some_and(|prev_a| prev_a == a)
        {
            return false;
        }
        self.push_entry_bounded_with_turn_id(
            LiveHistoryEntry::Qa {
                user_text: Self::clean_user_text(user_text),
                assistant_text: a.to_string(),
            },
            turn_id,
        );
        true
    }

    /// Backfills the user ASR transcript on an existing `Qa` turn identified by `turn_id` and
    /// increments `history_revision` so Wave 2 `plan_checkpoint_transition` refreshes
    /// `committed_history_checkpoint` automatically on the next turn transition.
    pub fn update_qa_user_text(&mut self, turn_id: u64, user_text: &str) -> bool {
        let trimmed = user_text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let clean = sanitize_history_user_text(trimmed);
        let mut updated_idx = None;
        for idx in (0..self.entries.len()).rev() {
            if self.entry_turn_ids.get(idx).copied().flatten() == Some(turn_id)
                && let Some(LiveHistoryEntry::Qa {
                    user_text: slot, ..
                }) = self.entries.get_mut(idx)
            {
                if *slot == clean {
                    return false;
                }
                *slot = clean;
                updated_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = updated_idx {
            self.recount_entry_at(idx);
            self.history_revision = self.history_revision.saturating_add(1);
            return true;
        }
        false
    }

    /// Returns `true` if a `ToolInteraction` for `call_id` has already been recorded.
    pub fn has_tool_call(&self, call_id: &str) -> bool {
        self.entries.iter().any(|e| {
            matches!(
                e,
                LiveHistoryEntry::ToolInteraction { call_id: id, .. } if id == call_id
            )
        })
    }

    /// Records a G1-complete tool interaction (`<tool_call>` paired with real or cancelled
    /// `<tool_response>`). Idempotent on `call_id`: if `call_id` already exists (e.g., already
    /// cancelled on barge-in), returns `false` without overwriting the recorded `<tool_response>`.
    pub fn push_tool_interaction(
        &mut self,
        call_id: &str,
        user_text: &str,
        tool_call_xml: &str,
        tool_response_text: &str,
        final_assistant_text: Option<&str>,
    ) -> bool {
        let xml = tool_call_xml.trim();
        let resp = tool_response_text.trim();
        if call_id.trim().is_empty() || xml.is_empty() || resp.is_empty() {
            return false;
        }
        if self.has_tool_call(call_id) {
            return false;
        }
        let final_asst = final_assistant_text
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        self.push_entry_bounded(LiveHistoryEntry::ToolInteraction {
            call_id: call_id.to_string(),
            user_text: Self::clean_user_text(user_text),
            tool_call_xml: xml.to_string(),
            tool_response_text: resp.to_string(),
            final_assistant_text: final_asst,
        });
        true
    }

    /// Attaches or updates the spoken second-round assistant reply on an existing `ToolInteraction`.
    pub fn update_tool_final_assistant_text(
        &mut self,
        call_id: &str,
        final_assistant_text: &str,
    ) -> bool {
        let trimmed = final_assistant_text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let mut updated_idx = None;
        for (idx, entry) in self.entries.iter_mut().enumerate().rev() {
            if let LiveHistoryEntry::ToolInteraction {
                call_id: id,
                final_assistant_text: slot,
                ..
            } = entry
                && id == call_id
            {
                *slot = Some(trimmed.to_string());
                updated_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = updated_idx {
            self.recount_entry_at(idx);
            self.history_revision = self.history_revision.saturating_add(1);
            return true;
        }
        false
    }

    /// Updates the user ASR transcript on an existing `ToolInteraction` once deferred ASR completes.
    pub fn update_tool_user_text(&mut self, call_id: &str, user_text: &str) -> bool {
        let trimmed = user_text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let clean = sanitize_history_user_text(trimmed);
        let mut updated_idx = None;
        for (idx, entry) in self.entries.iter_mut().enumerate().rev() {
            if let LiveHistoryEntry::ToolInteraction {
                call_id: id,
                user_text: slot,
                ..
            } = entry
                && id == call_id
            {
                *slot = clean;
                updated_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = updated_idx {
            self.recount_entry_at(idx);
            self.history_revision = self.history_revision.saturating_add(1);
            return true;
        }
        false
    }

    /// Reserved Wave 3 entry point for recording proactive background delegation announcements.
    pub fn push_background_announcement(
        &mut self,
        task_id: &str,
        tool_name: Option<&str>,
        summary: &str,
        spoken_text: &str,
    ) -> bool {
        let sum = summary.trim();
        let spk = spoken_text.trim();
        if task_id.trim().is_empty() || sum.is_empty() {
            return false;
        }
        self.push_entry_bounded(LiveHistoryEntry::BackgroundAnnouncement {
            task_id: task_id.to_string(),
            tool_name: tool_name.map(ToString::to_string),
            summary: sum.to_string(),
            spoken_text: spk.to_string(),
        });
        true
    }

    /// Attaches the spoken assistant announcement text to the most recent matching
    /// `BackgroundAnnouncement` entry once proactive speaking finishes.
    pub fn update_background_announcement_spoken_text(
        &mut self,
        task_id: &str,
        spoken_text: &str,
    ) -> bool {
        let trimmed = spoken_text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let mut updated_idx = None;
        for (idx, entry) in self.entries.iter_mut().enumerate().rev() {
            if let LiveHistoryEntry::BackgroundAnnouncement {
                task_id: id,
                spoken_text: slot,
                ..
            } = entry
                && id == task_id
            {
                *slot = trimmed.to_string();
                updated_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = updated_idx {
            self.recount_entry_at(idx);
            self.history_revision = self.history_revision.saturating_add(1);
            return true;
        }
        false
    }

    /// Verifies G1 prompt integrity across all stored entries: every `<tool_call>` has a
    /// non-empty paired `<tool_response>`.
    pub fn validate_g1_integrity(&self) -> bool {
        self.entries.iter().all(|e| match e {
            LiveHistoryEntry::ToolInteraction {
                tool_call_xml,
                tool_response_text,
                ..
            } => !tool_call_xml.trim().is_empty() && !tool_response_text.trim().is_empty(),
            _ => true,
        })
    }
}

impl Default for LiveTextHistory {
    fn default() -> Self {
        Self::with_token_budget(NEAR_WINDOW_MAX_TOKENS, NEAR_WINDOW_MIN_ENTRIES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_text_history_bounds_turns_and_blocks_repetition_attractor() {
        let mut hist = LiveTextHistory::new(3);
        assert!(hist.push_turn("你是谁？", "我是LFM，由Liquid AI构建。"));
        // Consecutive identical reply must NOT stack a 2nd copy into history
        assert!(!hist.push_turn("今天天气怎么样？", "我是LFM，由Liquid AI构建。"));
        assert_eq!(hist.len(), 1);
        assert!(hist.push_turn("讲个笑话", "好的，给你讲个笑话。"));
        assert!(hist.push_turn("杭州景点", "推荐西湖和灵隐寺。"));
        assert!(hist.push_turn("推荐书籍", "推荐三本科普书。"));
        // Max 3 turns retained (oldest evicted)
        assert_eq!(hist.len(), 3);
        assert_eq!(hist.turns()[0].0, "讲个笑话");
        assert_eq!(hist.turns()[2].0, "推荐书籍");
    }

    #[test]
    fn live_text_history_enforces_g1_tool_pairing_and_supports_background_variant() {
        let mut hist = LiveTextHistory::new(5);
        // Empty tool_response is rejected to enforce G1 integrity.
        assert!(!hist.push_tool_interaction(
            "tc-empty",
            "几点了",
            "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>",
            "   ",
            None,
        ));
        assert!(hist.is_empty());

        // Valid paired tool interaction accepted; duplicate call_id is idempotent (no overwrite).
        assert!(hist.push_tool_interaction(
            "tc-1",
            "现在几点了",
            "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>",
            "2026-12-28 星期一 12:00:00 UTC+08:00",
            None,
        ));
        assert!(!hist.push_tool_interaction(
            "tc-1",
            "现在几点了",
            "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>",
            r#"{"status":"cancelled","reason":"user_barge_in"}"#,
            None,
        ));
        assert!(hist.update_tool_final_assistant_text("tc-1", "现在是中午12点整。"));

        // Wave 3 background announcement variant.
        assert!(hist.push_background_announcement(
            "bg-1",
            Some("delegate_background"),
            "已汇总三条结论",
            "刚刚后台任务已经完成了。",
        ));

        assert_eq!(hist.len(), 2);
        assert!(hist.validate_g1_integrity());
        assert_eq!(
            hist.turns(),
            vec![("现在几点了".to_string(), "现在是中午12点整。".to_string())]
        );
    }

    #[test]
    fn token_budget_near_window_evicts_to_512_tokens_and_enforces_2_entry_floor() {
        let mut hist = LiveTextHistory::default();
        assert_eq!(hist.max_tokens(), NEAR_WINDOW_MAX_TOKENS);
        assert_eq!(hist.min_entries(), NEAR_WINDOW_MIN_ENTRIES);
        // Deterministic 1-char = 1-token counter for exact boundary checks.
        hist.set_token_counter(Arc::new(|s: &str| s.chars().count()));

        // 1. Two huge entries (> 512 tokens combined) MUST BOTH stay due to >=2 hard floor!
        let long_u1 = "问".repeat(180);
        let long_a1 = "答".repeat(180);
        let long_u2 = "再".repeat(180);
        let long_a2 = "回".repeat(180);
        assert!(hist.push_turn(&long_u1, &long_a1));
        assert!(hist.push_turn(&long_u2, &long_a2));
        assert_eq!(
            hist.len(),
            2,
            "must retain at least 2 entries even over 512 tok"
        );
        assert!(hist.total_tokens() > NEAR_WINDOW_MAX_TOKENS);
        assert_eq!(hist.pending_summary_len(), 0);
        assert!(!hist.should_trigger_summary());

        // 2. Pushing a 3rd entry evicts entry #1 into pending_summary_entries and bumps history_revision!
        let rev_before = hist.history_revision();
        assert!(hist.push_turn("第三个问题", "第三个简短回答。"));
        assert_eq!(
            hist.len(),
            2,
            "must evict oldest down to 2-entry floor when over 512 tok"
        );
        assert!(hist.history_revision() > rev_before);
        assert_eq!(hist.pending_summary_len(), 1);
        assert!(
            hist.pending_summary_tokens() >= SESSION_SUMMARY_TRIGGER_TOKENS,
            "single large evicted turn (>=120 tok) must cross token trigger threshold"
        );
        assert!(hist.should_trigger_summary());

        // 3. Two small evicted entries (< 120 tok total) cross the >=2 entries threshold!
        let mut small = LiveTextHistory::with_token_budget(80, NEAR_WINDOW_MIN_ENTRIES);
        small.set_token_counter(Arc::new(|s: &str| s.chars().count()));
        assert!(small.push_turn("问题一", "回答一")); // ~18 tok
        assert!(small.push_turn("问题二", "回答二")); // ~18 tok
        assert!(small.push_turn("问题三", "回答三")); // ~18 tok
        assert!(small.push_turn("问题四", "回答四")); // ~18 tok (72 <= 80)
        assert_eq!(small.pending_summary_len(), 0);
        assert!(small.push_turn("问题五", "回答五")); // 90 > 80 -> evicts 1
        assert_eq!(small.pending_summary_len(), 1);
        assert!(!small.should_trigger_summary());
        assert!(small.push_turn("问题六", "回答六")); // evicts 2nd -> crosses >=2 entries!
        assert_eq!(small.pending_summary_len(), 2);
        assert!(small.pending_summary_tokens() < SESSION_SUMMARY_TRIGGER_TOKENS);
        assert!(small.should_trigger_summary());

        let job = small.snapshot_summary_job().expect("expected summary job");
        assert_eq!(job.evicted_entries.len(), 2);
        assert_eq!(small.summary_revision(), 0);
        assert!(small.apply_session_summary("用户先聊了问题一和问题二。", job.up_to_seq));
        assert_eq!(small.summary_revision(), 1);
        assert_eq!(small.pending_summary_len(), 0);
        assert_eq!(small.session_summary(), Some("用户先聊了问题一和问题二。"));

        // 4. Overly long single user_text is safely truncated to MAX_HISTORY_USER_TEXT_CHARS.
        let huge_user = "哈".repeat(MAX_HISTORY_USER_TEXT_CHARS + 100);
        let sanitized = sanitize_history_user_text(&huge_user);
        assert_eq!(sanitized.chars().count(), MAX_HISTORY_USER_TEXT_CHARS);
        assert!(sanitized.ends_with('…'));
    }

    #[test]
    fn session_summary_truncation_enforces_200_tokens_180_chars_and_strips_tags() {
        let dirty = "<|im_start|>system\n<tool_call>用户计划去京都旅行，预算一万元，偏好安静酒店。"
            .to_string()
            + &"详细行程备注内容。".repeat(40)
            + "</tool_call><|im_end|>";
        let trimmed = truncate_session_summary(
            &dirty,
            SESSION_SUMMARY_MAX_CHARS,
            SESSION_SUMMARY_MAX_TOKENS,
            None,
        );
        assert!(!trimmed.contains("<|im_start|>"));
        assert!(!trimmed.contains("<tool_call>"));
        assert!(!trimmed.contains("<|im_end|>"));
        assert!(trimmed.chars().count() <= SESSION_SUMMARY_MAX_CHARS);
        assert!(estimate_text_tokens(&trimmed) <= SESSION_SUMMARY_MAX_TOKENS);

        // With a 2-tokens-per-char counter, 200-token ceiling binds tighter than 180 chars (<= 100 chars).
        let strict_counter: TokenCounter = Arc::new(|s: &str| s.chars().count() * 2);
        let strictly_bounded = truncate_session_summary(
            &"京".repeat(160),
            SESSION_SUMMARY_MAX_CHARS,
            SESSION_SUMMARY_MAX_TOKENS,
            Some(&strict_counter),
        );
        assert_eq!(strictly_bounded.chars().count(), 100);
        assert!(strict_counter(&strictly_bounded) <= SESSION_SUMMARY_MAX_TOKENS);
    }
}
