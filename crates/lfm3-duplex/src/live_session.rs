//! Real-time 160 ms `P1aContinuous` live session (`LiveP1aSession`) unified onto the single-core
//! `P1aCoreStepper` deep module (`p1a_stepper.rs`) via `LiveP1aStepHooks`.
//!
//! Keeps `crates/lfm3-omni` strictly untouched and offline `eval-p1a` free of live-mic hooks while
//! mounting live microphone conditioning, speaker echo guard, idle-lead KV pause/reset, multi-turn
//! compacted text history, and deferred post-turn isolated Chinese ASR through the `P1aStepHooks`
//! seam.

use std::{
    borrow::Cow,
    collections::VecDeque,
    sync::{Arc, RwLock},
    time::Instant,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    background_tasks::{PendingAnnouncement, PendingAnnouncementQueue},
    clause_audio::{ClauseAudioConfig, SpeakMode},
    error::Result,
    eval_io::round3,
    execution_harness::ExecutionHarness,
    live_mic::{
        LiveEchoGuard, LiveEchoGuardConfig, LiveHistoryEntry, LiveIdleLeadAction,
        LiveIdleLeadTracker, LiveMicConditioner, LiveMicConditionerConfig, LiveTextHistory,
        LiveTurnAudioBuffer, PLACEHOLDER_USER_TEXT, SessionSummaryJob, TokenCounter,
        estimate_text_tokens,
    },
    p1a_engine::{
        DEFAULT_ASR_MAX_TOKENS, EngineGateScorer, INTERRUPTED_ASR_MAX_TOKENS, OmniP1aFrontModel,
        P1aDuplexEngine,
    },
    p1a_event_log::{InterfaceMismatchKind, InterfaceMismatchRecord},
    p1a_gate::CausalAcousticStateV2,
    p1a_run_spec::P1aRunSpec,
    p1a_stepper::{
        BARGE_RING_CAPACITY, BargeInFilterDecision, BargeInTarget, BargeInYieldOutcome,
        CompactedHistoryPayload, CompletedClauseStats, ExternalSpeakCancellation,
        HarnessReloadArtifacts, KvCompactionStats, ListeningPreAction, P1aCoreMode, P1aCoreStepper,
        P1aFrontModel, P1aGateScorer, P1aStepHooks, P1aStepOutput, SpeakStartContext,
        TurnEndKvAction,
    },
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE},
    tool_runtime::{
        CANCELLED_BARGE_IN_TOOL_RESPONSE, ForegroundToolTrigger, ParsedToolCall, ToolSpec,
        classify_tool_call_parse_error, parse_lfm3_tool_call, trim_tool_response,
    },
};

/// Absolute level threshold (dBFS) below which a listening chunk with no active speech is
/// treated as pure idle even when WebRTC NS creates large relative SNR spikes (`-82..-66 dBFS`).
pub const LIVE_PURE_IDLE_MAX_RMS_DB: f32 = -48.0;

/// Minimum consecutive silent `LISTENING` chunks (`2 * 160 ms = 320 ms`) required before
/// executing the single-slot preemptible idle `post_turn_asr` (Wave 3, ADR-0022).
pub const IDLE_ASR_MIN_SILENT_CHUNKS: usize = 2;

/// Evaluates whether a live listening chunk should be treated as pure idle for KV pause/reset.
///
/// Treats WebRTC NS comfort noise (`rms_db <= -48.0`, even when `snr_db` spikes) AND low-SNR
/// room noise (`snr_db < 6.0`) as pure idle once no turn speech or backchannel playback is active.
pub fn is_live_pure_idle(
    has_had_speech: bool,
    rms_db: f32,
    snr_db: f32,
    is_speech: bool,
    bc_pending_empty: bool,
) -> bool {
    !has_had_speech
        && (rms_db <= LIVE_PURE_IDLE_MAX_RMS_DB || snr_db < 6.0)
        && !is_speech
        && bc_pending_empty
}

/// Real-time finite-state indicator reported for every 160 ms chunk in `LiveP1aSession`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum P1aLiveState {
    #[default]
    Listening,
    Backchannel,
    Speaking,
    BargeIn,
}

impl P1aLiveState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Listening => "LISTENING",
            Self::Backchannel => "BACKCHANNEL",
            Self::Speaking => "SPEAKING",
            Self::BargeIn => "BARGE_IN",
        }
    }
}

/// Runtime observability counters maintained by `LiveP1aSession` and surfaced by `/api/health`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveSessionRuntimeStats {
    pub session_state: P1aLiveState,
    pub completed_turns: usize,
    pub echo_suppressed_total: u64,
    pub barge_in_total: u64,
    pub kv_compacted_total: u64,
}

impl LiveSessionRuntimeStats {
    pub fn reset(&mut self) {
        self.session_state = P1aLiveState::Listening;
        self.completed_turns = 0;
        self.echo_suppressed_total = 0;
        self.barge_in_total = 0;
        self.kv_compacted_total = 0;
    }

    pub fn record_chunk_outcome(
        &mut self,
        state: P1aLiveState,
        event: Option<&str>,
        echo_suppressed: bool,
        kv_compacted: bool,
    ) {
        self.session_state = state;
        if echo_suppressed {
            self.echo_suppressed_total += 1;
        }
        if kv_compacted {
            self.kv_compacted_total += 1;
        }
        match event {
            Some("YIELD_BARGE_IN") => {
                self.barge_in_total += 1;
                self.completed_turns += 1;
            }
            Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP") => {
                self.completed_turns += 1;
            }
            _ => {}
        }
    }

    pub fn record_kv_compacted(&mut self) {
        self.kv_compacted_total += 1;
    }
}

/// Isolated post-turn Chinese ASR result for one live user utterance (`serve-p1a` UI).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveUserTranscript {
    pub turn_id: u64,
    pub text: String,
    pub asr_ms: f64,
    pub interrupted: bool,
    #[serde(default)]
    pub skipped: bool,
    #[serde(default)]
    pub prepare_audio_ms: f64,
    #[serde(default)]
    pub prefill_ms: f64,
    #[serde(default)]
    pub decode_ms: f64,
    #[serde(default)]
    pub decode_steps: usize,
    #[serde(default)]
    pub audio_ms: u64,
    pub kv_compacted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_compaction: Option<KvCompactionStats>,
    /// Pre-ASR 16 kHz user PCM snapshot carried out-of-band for optional L1 flywheel WAV capture.
    #[serde(skip)]
    pub captured_pcm_16k: Option<Vec<f32>>,
}

impl LiveUserTranscript {
    /// Builds a skipped-ASR notification emitted when a newer turn overwrites an unexecuted
    /// single-slot `PendingIdleAsr` during rapid back-to-back conversation.
    pub fn skipped(turn_id: u64, interrupted: bool) -> Self {
        Self {
            turn_id,
            text: String::new(),
            asr_ms: 0.0,
            interrupted,
            skipped: true,
            prepare_audio_ms: 0.0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decode_steps: 0,
            audio_ms: 0,
            kv_compacted: false,
            kv_compaction: None,
            captured_pcm_16k: None,
        }
    }
}

/// Pure-text conversation context snapshot (optional rolling `Session summary` + near-window
/// `LiveTextHistory` entries) shared by `Backend delegation` and foreground `Model escalation`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversationContextSnapshot {
    pub session_summary: Option<String>,
    pub recent_entries: Vec<LiveHistoryEntry>,
}

/// Trigger emitted when `ToolRoutingMode::UnifiedPreSpeak` intercepts `SPEAK_ONSET` before the
/// 2B `Front model` starts speaking, carrying the fenced `turn_epoch` and onset `h_t` vector
/// for fast zero-reencode ASR, 1-shot System One routing, and offline distillation logging.
#[derive(Clone, Debug, PartialEq)]
pub struct PreSpeakRouteTrigger {
    pub turn_epoch: u64,
    pub turn_id: u64,
    pub chunk_index: u64,
    pub p_spk: f32,
    pub p_bc: f32,
    pub onset_h_t: Vec<f32>,
}

/// Output produced by one 160 ms step of `LiveP1aSession`.
#[derive(Clone, Debug)]
pub struct LiveP1aChunkOutput {
    pub chunk_index: u64,
    pub turn_id: u64,
    pub turn_epoch: u64,
    pub state: P1aLiveState,
    pub event: Option<String>,
    pub flush_playback: bool,
    pub text_delta: String,
    pub audio_pcm_24k: Option<Vec<f32>>,
    pub audio_frame_count: usize,
    pub p_spk: f32,
    pub p_bc: f32,
    pub p_barge: f32,
    pub rms_db: f32,
    pub snr_db: f32,
    pub is_speech: bool,
    pub latency_ms: f64,
    pub gate_ms: f64,
    pub ttfa_mixed_ms: Option<f64>,
    pub ttfa_first_audio_ms: Option<f64>,
    pub audio_temperature: f32,
    pub clause_index: usize,
    pub turn_audio_ms: u64,
    pub echo_corr: f32,
    pub echo_resid_rms_db: f32,
    pub echo_suppressed: bool,
    /// True ONLY when immediate ASR is required for tool routing (`TOOL_CALL_TRIGGERED`) or
    /// `UnifiedPreSpeak` pre-speak routing (`PRE_SPEAK_ROUTE_ONSET`).
    pub needs_post_turn_asr: bool,
    /// True when the single-slot preemptible idle ASR holds a completed/interrupted turn.
    pub has_pending_idle_asr: bool,
    /// True once `>= IDLE_ASR_MIN_SILENT_CHUNKS` (`>= 320 ms`) of continuous silent `LISTENING`
    /// have elapsed with a pending idle ASR slot ready to run.
    pub ready_for_idle_asr: bool,
    /// Any prior idle ASR turns cleanly marked skipped when overwritten by a newer turn.
    pub skipped_user_transcripts: Vec<LiveUserTranscript>,
    pub kv_compacted: bool,
    pub kv_compaction: Option<KvCompactionStats>,
    pub tool_trigger: Option<ForegroundToolTrigger>,
    /// Populated when `ToolRoutingMode::UnifiedPreSpeak` intercepts `SPEAK_ONSET` before 2B speaks.
    pub pre_speak_trigger: Option<PreSpeakRouteTrigger>,
    /// Populated when `YIELD_BARGE_IN` interrupts an active external streaming speak turn so
    /// the server can immediately abort the upstream SSE HTTP stream.
    pub cancelled_external_speak: Option<ExternalSpeakCancellation>,
    /// Optional assistant reply origin label (`"front_2b"`, `"model_escalation"`, `"tool"`,
    /// `"background_announcement"`, or `"filler"`) for UI source badges and telemetry.
    pub response_source: Option<String>,
    /// Exact completed-clause acoustic & timing stats for `ClauseAudio` clauses finished in this step.
    pub completed_clauses: Vec<CompletedClauseStats>,
    /// True when this step was produced by `ClauseAudio` / `ExternalStream`.
    pub is_clause_audio_chunk: bool,
    /// Queued 24 kHz PCM samples flushed on `YIELD_BARGE_IN`.
    pub barge_in_flushed_samples: usize,
    /// Canonical source interrupted by `YIELD_BARGE_IN` (`"model"`, `"external_stream"`,
    /// `"filler"`, or `"background_announcement"`).
    pub barge_in_interrupted_source: Option<&'static str>,
    /// Safely truncated assistant spoken prefix captured before clearing state on `YIELD_BARGE_IN`.
    pub barge_in_spoken_prefix: Option<String>,
    /// Privacy-safe structured CoEvo-RSI TIMR interface mismatch record (e.g. `<tool_call>` XML
    /// parse failure) emitted on this step.
    pub interface_mismatch: Option<InterfaceMismatchRecord>,
}

const MAX_INTERRUPTED_SPOKEN_PREFIX_CHARS: usize = 120;

/// Safely trims and bounds an interrupted assistant prefix before logging or context write-back.
pub(crate) fn truncate_interrupted_spoken_prefix(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || max_chars == 0 {
        return String::new();
    }
    let cleaned: String = trimmed.chars().filter(|c| !c.is_control()).collect();
    if cleaned.chars().count() <= max_chars {
        return cleaned;
    }
    let take = max_chars.saturating_sub(1);
    let mut out: String = cleaned.chars().take(take).collect();
    out.push('…');
    out
}

struct PendingPostTurnAsr {
    turn_id: u64,
    pcm_16k: Vec<f32>,
    interrupted: bool,
    interrupted_spoken_prefix: Option<String>,
    tool_call_id: Option<String>,
    is_pre_speak_route: bool,
}

#[derive(Clone, Debug, Default)]
enum ActiveLiveSpeakOrigin {
    #[default]
    None,
    ModelTurn,
    ToolResponse {
        call_id: String,
    },
    DirectUserText {
        user_text: String,
    },
    BackgroundAnnouncement {
        task_id: String,
    },
    ExternalStream {
        user_text: String,
    },
}

struct LiveStepHookSnapshot {
    turn_id: u64,
    turn_audio_ms: u64,
    needs_post_turn_asr: bool,
    has_pending_idle_asr: bool,
    ready_for_idle_asr: bool,
    skipped_user_transcripts: Vec<LiveUserTranscript>,
    response_source: Option<String>,
}

/// Live online hook adapter mounted on `P1aCoreStepper` by `LiveP1aSession`.
///
/// Bundles all real-time microphone/echo/idle/compaction/ASR state so the 160 ms core state
/// machine lives exclusively in `P1aCoreStepper` and offline `eval-p1a` pays zero overhead.
pub struct LiveP1aStepHooks {
    mic_conditioner: LiveMicConditioner,
    echo_guard: LiveEchoGuard,
    idle_tracker: LiveIdleLeadTracker,
    turn_audio_buf: LiveTurnAudioBuffer,
    pending_user_pcm: VecDeque<Vec<f32>>,
    pending_asr_turn: Option<(u64, Vec<f32>)>,
    pending_tool_asr: Option<PendingPostTurnAsr>,
    pending_idle_asr: Option<PendingPostTurnAsr>,
    skipped_user_transcripts: Vec<LiveUserTranscript>,
    idle_asr_silent_chunks: usize,
    last_chunk_voice_active: bool,
    current_turn_id: u64,
    current_turn_asst_text: String,
    active_speak_origin: ActiveLiveSpeakOrigin,
    current_response_source: Option<String>,
    pending_announcements: PendingAnnouncementQueue,
    live_text_history: LiveTextHistory,
    completed_turns: usize,
    turn_audio_samples_emitted: usize,
    kv_needs_listening_restore: bool,
}

impl Default for LiveP1aStepHooks {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveP1aStepHooks {
    pub fn new() -> Self {
        Self {
            mic_conditioner: LiveMicConditioner::default(),
            echo_guard: LiveEchoGuard::default(),
            idle_tracker: LiveIdleLeadTracker::default(),
            turn_audio_buf: LiveTurnAudioBuffer::default(),
            pending_user_pcm: VecDeque::with_capacity(BARGE_RING_CAPACITY + 1),
            pending_asr_turn: None,
            pending_tool_asr: None,
            pending_idle_asr: None,
            skipped_user_transcripts: Vec::new(),
            idle_asr_silent_chunks: 0,
            last_chunk_voice_active: false,
            current_turn_id: 0,
            current_turn_asst_text: String::new(),
            active_speak_origin: ActiveLiveSpeakOrigin::None,
            current_response_source: None,
            pending_announcements: PendingAnnouncementQueue::new(),
            live_text_history: LiveTextHistory::default(),
            completed_turns: 0,
            turn_audio_samples_emitted: 0,
            kv_needs_listening_restore: false,
        }
    }

    pub fn set_mic_conditioner_config(&mut self, cfg: LiveMicConditionerConfig) {
        self.mic_conditioner = LiveMicConditioner::new(AUDIO_IN_SAMPLE_RATE, cfg);
    }

    pub fn set_echo_guard_config(&mut self, cfg: LiveEchoGuardConfig) {
        self.echo_guard = LiveEchoGuard::new(cfg);
    }

    pub fn set_idle_lead_threshold_chunks(&mut self, threshold_chunks: usize) {
        let guardrail = self.idle_tracker.listen_guardrail_chunks();
        self.idle_tracker = LiveIdleLeadTracker::with_guardrail(threshold_chunks, guardrail);
    }

    pub fn set_listen_guardrail_chunks(&mut self, guardrail_chunks: usize) {
        self.idle_tracker
            .set_listen_guardrail_chunks(guardrail_chunks);
    }

    pub fn set_text_history_max_turns(&mut self, max_turns: usize) {
        self.live_text_history = LiveTextHistory::new(max_turns);
    }

    pub fn set_text_history_token_budget(&mut self, max_tokens: usize, min_entries: usize) {
        self.live_text_history = LiveTextHistory::with_token_budget(max_tokens, min_entries);
    }

    pub fn set_text_history_token_counter(&mut self, counter: TokenCounter) {
        self.live_text_history.set_token_counter(counter);
    }

    pub fn turn_audio_buf(&self) -> &LiveTurnAudioBuffer {
        &self.turn_audio_buf
    }

    pub fn snapshot_summary_job(&self) -> Option<SessionSummaryJob> {
        self.live_text_history.snapshot_summary_job()
    }

    pub fn apply_session_summary(&mut self, summary: &str, up_to_seq: u64) -> bool {
        self.live_text_history
            .apply_session_summary(summary, up_to_seq)
    }

    pub fn mic_conditioner(&self) -> &LiveMicConditioner {
        &self.mic_conditioner
    }

    pub fn echo_guard(&self) -> &LiveEchoGuard {
        &self.echo_guard
    }

    pub fn idle_tracker(&self) -> &LiveIdleLeadTracker {
        &self.idle_tracker
    }

    pub fn text_history(&self) -> &LiveTextHistory {
        &self.live_text_history
    }

    pub fn set_pending_announcements(&mut self, queue: PendingAnnouncementQueue) {
        self.pending_announcements = queue;
    }

    pub fn pending_announcements(&self) -> &PendingAnnouncementQueue {
        &self.pending_announcements
    }

    pub fn current_turn_id(&self) -> u64 {
        self.current_turn_id
    }

    pub fn has_pending_post_turn_asr(&self) -> bool {
        self.pending_tool_asr.is_some() || self.pending_idle_asr.is_some()
    }

    pub fn has_pending_tool_asr(&self) -> bool {
        self.pending_tool_asr.is_some()
    }

    pub fn has_pending_idle_asr(&self) -> bool {
        self.pending_idle_asr.is_some()
    }

    pub fn idle_asr_silent_chunks(&self) -> usize {
        self.idle_asr_silent_chunks
    }

    pub fn is_ready_for_idle_asr(&self) -> bool {
        self.pending_idle_asr.is_some() && self.idle_asr_silent_chunks >= IDLE_ASR_MIN_SILENT_CHUNKS
    }

    pub fn last_chunk_voice_active(&self) -> bool {
        self.last_chunk_voice_active
    }

    fn set_pending_idle_asr(&mut self, next: PendingPostTurnAsr) {
        if let Some(old) = self.pending_idle_asr.replace(next) {
            self.skipped_user_transcripts
                .push(LiveUserTranscript::skipped(old.turn_id, old.interrupted));
        }
        self.idle_asr_silent_chunks = 0;
    }

    pub fn turn_audio_ms(&self) -> u64 {
        ((self.turn_audio_samples_emitted as u64) * 1000) / u64::from(AUDIO_OUT_SAMPLE_RATE)
    }

    fn take_pending_post_turn(&mut self) -> Option<PendingPostTurnAsr> {
        if let Some(tool) = self.pending_tool_asr.take() {
            return Some(tool);
        }
        let idle = self.pending_idle_asr.take();
        if idle.is_some() {
            self.idle_asr_silent_chunks = 0;
        }
        idle
    }

    fn commit_post_turn_asr_result(&mut self, pending: &PendingPostTurnAsr, text: &str) {
        if let Some(ref call_id) = pending.tool_call_id {
            self.live_text_history.update_tool_user_text(call_id, text);
        } else if pending.interrupted {
            if let Some(ref prefix) = pending.interrupted_spoken_prefix
                && !prefix.trim().is_empty()
                && !text.trim().is_empty()
            {
                self.live_text_history
                    .push_turn_with_id(pending.turn_id, text, prefix);
            }
        } else if !pending.is_pre_speak_route {
            self.live_text_history
                .update_qa_user_text(pending.turn_id, text);
        }
    }

    fn record_cancelled_tool_response(
        &mut self,
        call_id: &str,
        user_text: &str,
        tool_call_xml: &str,
        trimmed_response: &str,
    ) -> bool {
        let inserted = self.live_text_history.push_tool_interaction(
            call_id,
            user_text,
            tool_call_xml,
            trimmed_response,
            None,
        );
        if inserted {
            self.kv_needs_listening_restore = true;
        }
        inserted
    }

    pub fn current_response_source(&self) -> Option<&str> {
        self.current_response_source.as_deref()
    }

    fn attach_pending_tool_call_id(&mut self, call_id: &str) {
        if let Some(pending) = self.pending_tool_asr.as_mut() {
            pending.tool_call_id = Some(call_id.to_string());
        }
    }

    fn finish_barge_in_replay(&mut self, replay_chunks: usize) -> TurnEndKvAction {
        self.kv_needs_listening_restore = false;
        let pcm_skip = self.pending_user_pcm.len().saturating_sub(replay_chunks);
        self.turn_audio_buf.seed_from_chunks(
            self.pending_user_pcm
                .iter()
                .skip(pcm_skip)
                .map(Vec::as_slice),
        );
        self.pending_user_pcm.clear();
        self.idle_tracker.reset_turn();
        self.mic_conditioner.reset_turn_keep_noise_floor();
        TurnEndKvAction::CompactNow {
            reprime_audio_encoder: false,
        }
    }

    fn finish_step_projection(
        &mut self,
        mode_after: P1aCoreMode,
        live_state: P1aLiveState,
        event: Option<&str>,
        is_speech: bool,
        track_idle_asr: bool,
        response_source_override: Option<&str>,
    ) -> LiveStepHookSnapshot {
        if track_idle_asr && self.pending_idle_asr.is_some() {
            let is_turn_end_event = matches!(
                event,
                Some(
                    "UTTERANCE_EOS"
                        | "UTTERANCE_MAXLEN_STOP"
                        | "YIELD_BARGE_IN"
                        | "TOOL_CALL_TRIGGERED"
                        | "TOOL_CALL_PARSE_ERROR"
                        | "PRE_SPEAK_ROUTE_ONSET"
                )
            );
            if mode_after == P1aCoreMode::Listening
                && live_state == P1aLiveState::Listening
                && !is_speech
                && !self.last_chunk_voice_active
                && !is_turn_end_event
            {
                self.idle_asr_silent_chunks = self.idle_asr_silent_chunks.saturating_add(1);
            } else if is_speech
                || self.last_chunk_voice_active
                || mode_after == P1aCoreMode::Speaking
            {
                self.idle_asr_silent_chunks = 0;
            }
        }
        let needs_post_turn_asr = track_idle_asr && self.pending_tool_asr.is_some();
        let has_pending_idle_asr = self.pending_idle_asr.is_some();
        let ready_for_idle_asr = track_idle_asr
            && self.is_ready_for_idle_asr()
            && mode_after == P1aCoreMode::Listening
            && live_state == P1aLiveState::Listening;
        let response_source = if let Some(src) = response_source_override {
            Some(src.to_string())
        } else if live_state == P1aLiveState::Speaking
            || matches!(
                event,
                Some(
                    "SPEAK_ONSET"
                        | "EXTERNAL_SPEAK_ONSET"
                        | "TOOL_RESPONSE_SPEAK_ONSET"
                        | "BACKGROUND_ANNOUNCEMENT_ONSET"
                        | "UTTERANCE_EOS"
                        | "UTTERANCE_MAXLEN_STOP"
                        | "YIELD_BARGE_IN"
                )
            )
        {
            self.current_response_source.clone()
        } else {
            None
        };
        LiveStepHookSnapshot {
            turn_id: self.current_turn_id,
            turn_audio_ms: self.turn_audio_ms(),
            needs_post_turn_asr,
            has_pending_idle_asr,
            ready_for_idle_asr,
            skipped_user_transcripts: std::mem::take(&mut self.skipped_user_transcripts),
            response_source,
        }
    }
}

impl P1aStepHooks for LiveP1aStepHooks {
    fn on_reset(&mut self) {
        self.mic_conditioner.reset();
        self.echo_guard.reset();
        self.idle_tracker.reset_session();
        self.turn_audio_buf.clear_all();
        self.pending_user_pcm.clear();
        self.pending_asr_turn = None;
        self.pending_tool_asr = None;
        self.pending_idle_asr = None;
        self.skipped_user_transcripts.clear();
        self.idle_asr_silent_chunks = 0;
        self.last_chunk_voice_active = false;
        self.current_turn_id = 0;
        self.current_turn_asst_text.clear();
        self.active_speak_origin = ActiveLiveSpeakOrigin::None;
        self.current_response_source = None;
        self.pending_announcements.clear();
        self.live_text_history.clear();
        self.completed_turns = 0;
        self.turn_audio_samples_emitted = 0;
        self.kv_needs_listening_restore = false;
    }

    fn condition_input_pcm<'a>(&mut self, raw_pcm: &'a [f32], mode: P1aCoreMode) -> Cow<'a, [f32]> {
        // Freeze positive AGC during SPEAKING so speaker residual echo is never amplified.
        let allow_positive_agc = mode == P1aCoreMode::Listening;
        Cow::Owned(
            self.mic_conditioner
                .process_chunk_with_mode(raw_pcm, allow_positive_agc),
        )
    }

    fn use_offline_idle_compact(&self) -> bool {
        false
    }

    fn emit_live_backchannel_pcm(&self) -> bool {
        true
    }

    fn before_listening_lm(
        &mut self,
        pcm_16k: &[f32],
        ac_state: &CausalAcousticStateV2,
        bc_pending_chunks_left: usize,
    ) -> ListeningPreAction {
        let rms_db = ac_state.prev_rms_db;
        let snr_db = ac_state.last_snr_db;
        let is_speech = ac_state.speech_run > 0;
        let is_pure_idle = is_live_pure_idle(
            ac_state.has_had_speech,
            rms_db,
            snr_db,
            is_speech,
            bc_pending_chunks_left == 0,
        );
        let voice_active = is_speech || (rms_db > -46.0 && snr_db > 6.0);
        self.last_chunk_voice_active = voice_active;
        if voice_active {
            self.idle_asr_silent_chunks = 0;
        }
        self.turn_audio_buf
            .push_listening_chunk(pcm_16k, voice_active);

        if self.kv_needs_listening_restore {
            self.kv_needs_listening_restore = false;
            self.idle_tracker.reset_turn();
            return ListeningPreAction::RestoreCommittedCheckpoint {
                event_name: None,
                reset_acoustic_turn: false,
                reset_listen_gate: false,
            };
        }

        match self.idle_tracker.step(is_pure_idle, self.completed_turns) {
            LiveIdleLeadAction::Normal => ListeningPreAction::Normal,
            LiveIdleLeadAction::PauseKvWrites => ListeningPreAction::PauseKvWrites,
            LiveIdleLeadAction::ResetPrefillCache => {
                self.mic_conditioner.reset_turn_keep_noise_floor();
                self.turn_audio_buf.clear_turn_keep_pre_roll();
                ListeningPreAction::ResetPrefillCache {
                    event_name: "IDLE_LEAD_RESET",
                    reset_acoustic_turn: true,
                }
            }
            LiveIdleLeadAction::ResumeWithPreRoll => ListeningPreAction::ResumeWithPreRoll,
            LiveIdleLeadAction::ListenGuardrailReset => {
                self.mic_conditioner.reset_turn_keep_noise_floor();
                self.turn_audio_buf.reset_turn_keep_recent_pre_roll();
                ListeningPreAction::RestoreCommittedCheckpoint {
                    event_name: Some("LISTEN_GUARDRAIL_RESET"),
                    reset_acoustic_turn: true,
                    reset_listen_gate: true,
                }
            }
        }
    }

    fn on_speaking_started(&mut self, ctx: SpeakStartContext<'_>) {
        self.echo_guard.reset_barge_streak();
        self.pending_user_pcm.clear();
        if matches!(ctx, SpeakStartContext::Filler) {
            self.idle_tracker.reset_turn();
            self.current_response_source = Some("filler".to_string());
            return;
        }

        self.current_turn_asst_text.clear();
        self.turn_audio_samples_emitted = 0;
        self.kv_needs_listening_restore = false;

        match ctx {
            SpeakStartContext::ModelTurn => {
                self.current_turn_id += 1;
                let turn_pcm = self.turn_audio_buf.take_turn_pcm();
                self.pending_asr_turn = Some((self.current_turn_id, turn_pcm));
                self.active_speak_origin = ActiveLiveSpeakOrigin::ModelTurn;
                self.current_response_source = Some("front_2b".to_string());
            }
            SpeakStartContext::ExternalStream {
                user_text, source, ..
            } => {
                self.idle_tracker.reset_turn();
                self.active_speak_origin = ActiveLiveSpeakOrigin::ExternalStream {
                    user_text: user_text.to_string(),
                };
                self.current_response_source = Some(source.to_string());
            }
            SpeakStartContext::BackgroundAnnouncement { announcement } => {
                self.idle_tracker.reset_turn();
                self.live_text_history.push_background_announcement(
                    &announcement.task_id,
                    announcement.tool_name.as_deref(),
                    &announcement.summary,
                    "",
                );
                self.active_speak_origin = ActiveLiveSpeakOrigin::BackgroundAnnouncement {
                    task_id: announcement.task_id.clone(),
                };
                self.current_response_source = Some("background_announcement".to_string());
            }
            SpeakStartContext::ToolResponse {
                call_id,
                user_text,
                tool_call_xml,
                trimmed_response,
            } => {
                self.idle_tracker.reset_turn();
                let _ = self.live_text_history.push_tool_interaction(
                    call_id,
                    user_text,
                    tool_call_xml,
                    trimmed_response,
                    None,
                );
                self.active_speak_origin = ActiveLiveSpeakOrigin::ToolResponse {
                    call_id: call_id.to_string(),
                };
                self.current_response_source = Some("tool".to_string());
            }
            SpeakStartContext::DirectUserText { user_text } => {
                self.idle_tracker.reset_turn();
                self.active_speak_origin = ActiveLiveSpeakOrigin::DirectUserText {
                    user_text: user_text.to_string(),
                };
                self.current_response_source = Some("front_2b".to_string());
            }
            SpeakStartContext::Filler => unreachable!(),
        }
    }

    fn on_speaking_user_pcm(&mut self, pcm_16k: &[f32]) {
        if self.pending_user_pcm.len() == BARGE_RING_CAPACITY {
            self.pending_user_pcm.pop_front();
        }
        self.pending_user_pcm.push_back(pcm_16k.to_vec());
    }

    fn on_speaking_text(&mut self, text_delta: &str) {
        self.current_turn_asst_text.push_str(text_delta);
    }

    fn filter_barge_in(
        &mut self,
        pcm_16k: &[f32],
        raw_barge_hit: bool,
        p_barge: f32,
        _rms_db: f32,
    ) -> BargeInFilterDecision {
        let echo_chk = self.echo_guard.analyze_near_end_16k(pcm_16k);
        let (yield_now, echo_suppressed) =
            self.echo_guard
                .evaluate_live_barge_in(raw_barge_hit, p_barge, echo_chk);
        BargeInFilterDecision {
            yield_now,
            echo_corr: echo_chk.waveform_corr,
            echo_resid_rms_db: echo_chk.resid_rms_db,
            echo_suppressed,
        }
    }

    fn on_pre_speak_intercept(&mut self) {
        self.current_turn_id += 1;
        self.active_speak_origin = ActiveLiveSpeakOrigin::None;
        self.current_response_source = None;
        self.current_turn_asst_text.clear();
        self.turn_audio_samples_emitted = 0;
        self.echo_guard.reset_barge_streak();
        self.pending_user_pcm.clear();
        self.idle_tracker.reset_turn();
        self.mic_conditioner.reset_turn_keep_noise_floor();
        if let Some(old) = self.pending_idle_asr.take() {
            self.skipped_user_transcripts
                .push(LiveUserTranscript::skipped(old.turn_id, old.interrupted));
        }
        self.idle_asr_silent_chunks = 0;
        let turn_pcm = self.turn_audio_buf.take_turn_pcm();
        self.pending_tool_asr = Some(PendingPostTurnAsr {
            turn_id: self.current_turn_id,
            pcm_16k: turn_pcm,
            interrupted: false,
            interrupted_spoken_prefix: None,
            tool_call_id: None,
            is_pre_speak_route: true,
        });
        // Lazily restore `committed_history_checkpoint` if we resume listening without opening
        // a speaking turn (e.g. empty/noise ASR or slow tool/escalation wait).
        self.kv_needs_listening_restore = true;
    }

    fn on_turn_finished(&mut self, _turn_done: bool, _hit_max_frames: bool) -> TurnEndKvAction {
        self.completed_turns += 1;
        self.idle_tracker.reset_turn();
        self.mic_conditioner.reset_turn_keep_noise_floor();
        self.pending_user_pcm.clear();
        self.kv_needs_listening_restore = false;

        let spoken = std::mem::take(&mut self.current_turn_asst_text);
        match std::mem::replace(&mut self.active_speak_origin, ActiveLiveSpeakOrigin::None) {
            ActiveLiveSpeakOrigin::ToolResponse { call_id } => {
                self.live_text_history
                    .update_tool_final_assistant_text(&call_id, &spoken);
            }
            ActiveLiveSpeakOrigin::DirectUserText { user_text } => {
                self.live_text_history.push_turn(&user_text, &spoken);
            }
            ActiveLiveSpeakOrigin::BackgroundAnnouncement { task_id } => {
                self.live_text_history
                    .update_background_announcement_spoken_text(&task_id, &spoken);
            }
            ActiveLiveSpeakOrigin::ExternalStream { user_text } => {
                if !spoken.trim().is_empty() {
                    self.live_text_history.push_turn(&user_text, &spoken);
                }
            }
            ActiveLiveSpeakOrigin::ModelTurn | ActiveLiveSpeakOrigin::None => {
                if let Some((turn_id, pcm_16k)) = self.pending_asr_turn.take() {
                    self.live_text_history.push_turn_with_id(
                        turn_id,
                        PLACEHOLDER_USER_TEXT,
                        &spoken,
                    );
                    self.set_pending_idle_asr(PendingPostTurnAsr {
                        turn_id,
                        pcm_16k,
                        interrupted: false,
                        interrupted_spoken_prefix: None,
                        tool_call_id: None,
                        is_pre_speak_route: false,
                    });
                }
            }
        }
        TurnEndKvAction::CompactNow {
            reprime_audio_encoder: true,
        }
    }

    fn on_tool_call_detected(&mut self, _raw_xml: &str) -> TurnEndKvAction {
        self.active_speak_origin = ActiveLiveSpeakOrigin::None;
        self.current_turn_asst_text.clear();
        self.idle_tracker.reset_turn();
        self.mic_conditioner.reset_turn_keep_noise_floor();
        self.pending_user_pcm.clear();
        if let Some(old) = self.pending_idle_asr.take() {
            self.skipped_user_transcripts
                .push(LiveUserTranscript::skipped(old.turn_id, old.interrupted));
        }
        self.idle_asr_silent_chunks = 0;
        if let Some((turn_id, pcm_16k)) = self.pending_asr_turn.take() {
            self.pending_tool_asr = Some(PendingPostTurnAsr {
                turn_id,
                pcm_16k,
                interrupted: false,
                interrupted_spoken_prefix: None,
                tool_call_id: None,
                is_pre_speak_route: false,
            });
        }
        // Defer KV compaction: the next step is almost always
        // `open_tool_response_speaking_turn_payload` or `open_direct_text_speaking_turn_payload`,
        // which immediately restores from checkpoint. If a listening chunk arrives before that
        // (slow tool / confirmation / cancel / parse error), `kv_needs_listening_restore` lazily
        // restores from `committed_history_checkpoint`.
        self.kv_needs_listening_restore = true;
        TurnEndKvAction::DeferCompaction
    }

    fn try_pop_pending_announcement(
        &mut self,
        _continuous_idle_ms: u64,
    ) -> Option<PendingAnnouncement> {
        self.pending_announcements.pop_front()
    }

    fn on_external_speak_cancelled(&mut self, _turn_epoch: u64) -> String {
        self.kv_needs_listening_restore = false;
        let spoken_prefix = std::mem::take(&mut self.current_turn_asst_text);
        if let ActiveLiveSpeakOrigin::ExternalStream { user_text } =
            std::mem::replace(&mut self.active_speak_origin, ActiveLiveSpeakOrigin::None)
            && !spoken_prefix.trim().is_empty()
        {
            self.live_text_history.push_turn(&user_text, &spoken_prefix);
            self.completed_turns += 1;
        }
        self.pending_user_pcm.clear();
        self.idle_tracker.reset_turn();
        self.mic_conditioner.reset_turn_keep_noise_floor();
        spoken_prefix
    }

    fn on_filler_speak_finished(&mut self) {
        self.pending_user_pcm.clear();
        self.idle_tracker.reset_turn();
        self.mic_conditioner.reset_turn_keep_noise_floor();
    }

    fn on_barge_in_yield(
        &mut self,
        target: BargeInTarget<'_>,
        replay_chunks: usize,
    ) -> BargeInYieldOutcome {
        let (spoken_prefix, interrupted_source) = match target {
            BargeInTarget::Filler => {
                self.current_response_source = Some("filler".to_string());
                (String::new(), "filler")
            }
            BargeInTarget::ExternalStream { .. } => {
                let raw = std::mem::take(&mut self.current_turn_asst_text);
                let prefix =
                    truncate_interrupted_spoken_prefix(&raw, MAX_INTERRUPTED_SPOKEN_PREFIX_CHARS);
                if let ActiveLiveSpeakOrigin::ExternalStream { user_text } =
                    std::mem::replace(&mut self.active_speak_origin, ActiveLiveSpeakOrigin::None)
                    && !prefix.is_empty()
                {
                    self.live_text_history.push_turn(&user_text, &prefix);
                }
                self.completed_turns += 1;
                (prefix, "external_stream")
            }
            BargeInTarget::Model => {
                let raw = std::mem::take(&mut self.current_turn_asst_text);
                let prefix =
                    truncate_interrupted_spoken_prefix(&raw, MAX_INTERRUPTED_SPOKEN_PREFIX_CHARS);
                let origin =
                    std::mem::replace(&mut self.active_speak_origin, ActiveLiveSpeakOrigin::None);
                let source = match origin {
                    ActiveLiveSpeakOrigin::BackgroundAnnouncement { task_id } => {
                        if !prefix.is_empty() {
                            self.live_text_history
                                .update_background_announcement_spoken_text(&task_id, &prefix);
                        }
                        "background_announcement"
                    }
                    ActiveLiveSpeakOrigin::ToolResponse { call_id } => {
                        if !prefix.is_empty() {
                            self.live_text_history
                                .update_tool_final_assistant_text(&call_id, &prefix);
                        }
                        "model"
                    }
                    ActiveLiveSpeakOrigin::ModelTurn => {
                        if let Some((turn_id, pcm_16k)) = self.pending_asr_turn.take() {
                            self.set_pending_idle_asr(PendingPostTurnAsr {
                                turn_id,
                                pcm_16k,
                                interrupted: true,
                                interrupted_spoken_prefix: (!prefix.is_empty())
                                    .then(|| prefix.clone()),
                                tool_call_id: None,
                                is_pre_speak_route: false,
                            });
                        }
                        "model"
                    }
                    ActiveLiveSpeakOrigin::DirectUserText { .. }
                    | ActiveLiveSpeakOrigin::ExternalStream { .. }
                    | ActiveLiveSpeakOrigin::None => "model",
                };
                self.completed_turns += 1;
                (prefix, source)
            }
        };
        // Rebuild clean compacted KV-cache BEFORE replaying barge-in audio, dropping the half-cut
        // assistant reply without re-priming the active causal audio encoder.
        let kv_action = self.finish_barge_in_replay(replay_chunks);
        BargeInYieldOutcome {
            kv_action,
            spoken_prefix,
            interrupted_source,
        }
    }

    fn compacted_history_payload(&self) -> CompactedHistoryPayload {
        CompactedHistoryPayload {
            entries: self.live_text_history.entries().iter().cloned().collect(),
            session_summary: self
                .live_text_history
                .session_summary()
                .map(ToString::to_string),
            history_revision: self.live_text_history.history_revision(),
            summary_revision: self.live_text_history.summary_revision(),
        }
    }

    fn after_step_audio(&mut self, flush_playback: bool, audio_pcm_24k: Option<&[f32]>) {
        if let Some(pcm_24k) = audio_pcm_24k {
            self.turn_audio_samples_emitted += pcm_24k.len();
        }
        if flush_playback {
            self.echo_guard.reset();
        } else if let Some(pcm_24k) = audio_pcm_24k
            && !pcm_24k.is_empty()
        {
            self.echo_guard.push_far_end_24k(pcm_24k);
        } else {
            self.echo_guard
                .push_far_end_silence(AUDIO_IN_SAMPLES_PER_CHUNK);
        }
    }
}

/// Stateful real-time 160 ms `P1aContinuous` session for WebSocket / microphone streaming.
///
/// Delegates the complete 160 ms listening/backchannel/speaking/barge-in protocol to
/// `P1aCoreStepper` with `LiveP1aStepHooks` mounted; defaults to the production
/// `OmniP1aFrontModel<Arc<P1aDuplexEngine>>` + `EngineGateScorer` adapters while accepting
/// weight-free in-memory adapters via `LiveP1aSession::with_parts`.
pub struct LiveP1aSession<M = OmniP1aFrontModel<Arc<RwLock<P1aDuplexEngine>>>, G = EngineGateScorer>
where
    M: P1aFrontModel,
    G: P1aGateScorer,
{
    stepper: P1aCoreStepper<M, G, LiveP1aStepHooks>,
    runtime_stats: LiveSessionRuntimeStats,
    seed: u64,
    chunk_index: u64,
    turn_epoch: u64,
    /// When `true` (set by `WorkerSessionPort`), [`crate::turn_core::TurnStateCore`] holds sole
    /// `turn_epoch` sovereignty and this session only passively mirrors/validates stamped epochs.
    external_epoch_sovereign: bool,
    summary_epoch: u64,
    next_tool_call_seq: u64,
}

impl LiveP1aSession {
    /// Initializes a production live session primed with 80 ms silence on `AudioEncoderStream`
    /// and ready to accept continuous 160 ms 16 kHz microphone PCM chunks.
    pub fn new(engine: P1aDuplexEngine, seed: u64, audio_temperature: f32) -> Result<Self> {
        let speak_mode = engine.speak_mode();
        let clause_audio_cfg = engine.clause_audio_config();
        let gates = EngineGateScorer(Arc::clone(&engine.gates));
        let shared_engine = Arc::new(RwLock::new(engine));
        let tok_engine = Arc::clone(&shared_engine);
        let front = OmniP1aFrontModel::new_live(Arc::clone(&shared_engine), seed);
        let mut session = Self::with_parts(
            front,
            gates,
            speak_mode,
            clause_audio_cfg,
            seed,
            audio_temperature,
        )?;
        session
            .stepper_mut()
            .hooks_mut()
            .set_text_history_token_counter(Arc::new(move |text: &str| {
                tok_engine
                    .read()
                    .ok()
                    .and_then(|eng| eng.count_text_tokens(text))
                    .unwrap_or_else(|| estimate_text_tokens(text))
            }));
        Ok(session)
    }

    pub fn harness(&self) -> Arc<ExecutionHarness> {
        self.stepper.front().harness()
    }
}

impl<M, G> LiveP1aSession<M, G>
where
    M: P1aFrontModel,
    G: P1aGateScorer,
{
    /// Constructs a `LiveP1aSession` over arbitrary `P1aFrontModel` / `P1aGateScorer` adapters
    /// (used both by production `LiveP1aSession::new` and weight-free in-memory tests).
    pub fn with_parts(
        front: M,
        gates: G,
        speak_mode: SpeakMode,
        clause_audio_cfg: ClauseAudioConfig,
        seed: u64,
        audio_temperature: f32,
    ) -> Result<Self> {
        let stepper = P1aCoreStepper::with_hooks(
            front,
            gates,
            LiveP1aStepHooks::new(),
            speak_mode,
            clause_audio_cfg,
            seed,
            audio_temperature,
        )?;
        Ok(Self {
            stepper,
            runtime_stats: LiveSessionRuntimeStats::default(),
            seed,
            chunk_index: 0,
            turn_epoch: 0,
            external_epoch_sovereign: false,
            summary_epoch: 0,
            next_tool_call_seq: 0,
        })
    }

    pub fn summary_epoch(&self) -> u64 {
        self.summary_epoch
    }

    /// Returns a pending asynchronous `Session summary` job paired with the current
    /// `summary_epoch` once evicted turns cross the `>= 2` entries OR `>= 120` tokens threshold.
    pub fn poll_pending_summary_job(&self) -> Option<(u64, SessionSummaryJob)> {
        self.stepper
            .hooks()
            .snapshot_summary_job()
            .map(|job| (self.summary_epoch, job))
    }

    /// Applies a completed asynchronous `Session summary` iff `summary_epoch` still matches the
    /// live session (silently dropping stale completions after a `reset`).
    pub fn apply_session_summary(
        &mut self,
        summary_epoch: u64,
        up_to_seq: u64,
        summary: &str,
    ) -> bool {
        if summary_epoch != self.summary_epoch {
            return false;
        }
        self.stepper
            .hooks_mut()
            .apply_session_summary(summary, up_to_seq)
    }

    pub fn turn_epoch(&self) -> u64 {
        self.turn_epoch
    }

    /// Enables passive epoch mirroring when driven by [`crate::turn_core::TurnStateCore`],
    /// eliminating dual `turn_epoch` increments between the session and the turn state kernel.
    pub fn set_external_epoch_sovereign(&mut self, enabled: bool) {
        self.external_epoch_sovereign = enabled;
    }

    /// Passively accepts a sovereign `turn_epoch` from an [`crate::turn_core::ActionCap`] stamp.
    /// Returns `false` if `turn_epoch` is strictly older than the last accepted sovereign epoch.
    pub fn accept_sovereign_turn_epoch(&mut self, turn_epoch: u64) -> bool {
        if turn_epoch < self.turn_epoch {
            return false;
        }
        self.turn_epoch = turn_epoch;
        true
    }

    pub fn bump_turn_epoch(&mut self) -> u64 {
        self.turn_epoch += 1;
        self.turn_epoch
    }

    pub fn text_history(&self) -> &LiveTextHistory {
        self.stepper.hooks().text_history()
    }

    pub fn recent_text_history(&self, max_turns: usize) -> Vec<LiveHistoryEntry> {
        self.stepper
            .hooks()
            .text_history()
            .recent_entries(max_turns)
    }

    /// Returns the pure-text conversation context snapshot (`Session summary` + up to `max_turns`
    /// recent `LiveHistoryEntry` items) shared by `Backend delegation` and `Model escalation`.
    pub fn recent_conversation_context(&self, max_turns: usize) -> ConversationContextSnapshot {
        let hist = self.stepper.hooks().text_history();
        ConversationContextSnapshot {
            session_summary: hist.session_summary().map(ToString::to_string),
            recent_entries: hist.recent_entries(max_turns),
        }
    }

    /// Projects any `P1aStepOutput` (either a regular 160 ms `step_chunk` or one of the 4
    /// proactive/external/tool/direct speaking entry points) into `LiveP1aChunkOutput`, updating
    /// runtime stats, turn epoch, and idle-ASR tracking in one single place.
    fn project_step_output(
        &mut self,
        step: P1aStepOutput,
        is_speaking_entry: bool,
        response_source_override: Option<&str>,
    ) -> LiveP1aChunkOutput {
        let mut event: Option<String> = step
            .events
            .last()
            .and_then(|e| e.get("event"))
            .and_then(Value::as_str)
            .map(ToString::to_string);

        let mut tool_trigger: Option<ForegroundToolTrigger> = None;
        let mut pre_speak_trigger: Option<PreSpeakRouteTrigger> = None;
        let mut interface_mismatch: Option<InterfaceMismatchRecord> = None;

        let (live_state, health_state) = if is_speaking_entry {
            let live_state = if step.mode_after == P1aCoreMode::Speaking
                || matches!(
                    event.as_deref(),
                    Some(
                        "EXTERNAL_SPEAK_ONSET"
                            | "BACKGROUND_ANNOUNCEMENT_ONSET"
                            | "TOOL_RESPONSE_SPEAK_ONSET"
                            | "SPEAK_ONSET"
                            | "UTTERANCE_EOS"
                            | "UTTERANCE_MAXLEN_STOP"
                    )
                ) {
                P1aLiveState::Speaking
            } else {
                P1aLiveState::Listening
            };
            let health_state = match step.mode_after {
                P1aCoreMode::Listening => P1aLiveState::Listening,
                P1aCoreMode::Speaking => P1aLiveState::Speaking,
            };
            (live_state, health_state)
        } else {
            let has_speak_onset = step
                .events
                .iter()
                .any(|e| e.get("event").and_then(Value::as_str) == Some("SPEAK_ONSET"));
            let has_pre_speak_onset = step.pre_speak_onset_h_t.is_some();
            let has_barge_in = step.flush_playback
                || step
                    .events
                    .iter()
                    .any(|e| e.get("event").and_then(Value::as_str) == Some("YIELD_BARGE_IN"));
            if !self.external_epoch_sovereign
                && (has_speak_onset || has_barge_in || has_pre_speak_onset)
            {
                self.turn_epoch += 1;
            }
            let turn_id = self.stepper.hooks().current_turn_id();
            pre_speak_trigger = step
                .pre_speak_onset_h_t
                .map(|onset_h_t| PreSpeakRouteTrigger {
                    turn_epoch: self.turn_epoch,
                    turn_id,
                    chunk_index: step.chunk_index,
                    p_spk: step.p_spk,
                    p_bc: step.p_bc,
                    onset_h_t,
                });
            if let Some(raw_xml) = step.tool_call_xml {
                match parse_lfm3_tool_call(&raw_xml) {
                    Ok(call) => {
                        self.next_tool_call_seq += 1;
                        let call_id = format!("tc-{}-{}", self.turn_epoch, self.next_tool_call_seq);
                        self.stepper
                            .hooks_mut()
                            .attach_pending_tool_call_id(&call_id);
                        event = Some("TOOL_CALL_TRIGGERED".to_string());
                        tool_trigger = Some(ForegroundToolTrigger {
                            call_id,
                            turn_epoch: self.turn_epoch,
                            turn_id,
                            user_text: String::new(),
                            call,
                        });
                    }
                    Err(err) => {
                        let detail_code = classify_tool_call_parse_error(&err);
                        eprintln!(
                            "[lfm3-duplex/live] WARN: failed to parse <tool_call> XML: code={detail_code}"
                        );
                        event = Some("TOOL_CALL_PARSE_ERROR".to_string());
                        interface_mismatch = Some(InterfaceMismatchRecord {
                            mismatch_kind: InterfaceMismatchKind::ToolCallXmlParseError,
                            detail_code: detail_code.to_string(),
                        });
                    }
                }
            }
            let live_state = if tool_trigger.is_some()
                || pre_speak_trigger.is_some()
                || matches!(
                    event.as_deref(),
                    Some("TOOL_CALL_PARSE_ERROR" | "FILLER_END" | "PRE_SPEAK_ROUTE_ONSET")
                ) {
                P1aLiveState::Listening
            } else if step.flush_playback || event.as_deref() == Some("YIELD_BARGE_IN") {
                P1aLiveState::BargeIn
            } else if matches!(
                event.as_deref(),
                Some(
                    "SPEAK_ONSET"
                        | "BACKGROUND_ANNOUNCEMENT_ONSET"
                        | "UTTERANCE_EOS"
                        | "UTTERANCE_MAXLEN_STOP"
                )
            ) {
                P1aLiveState::Speaking
            } else if event.as_deref() == Some("BACKCHANNEL")
                || (step.was_listening
                    && step.mode_after == P1aCoreMode::Listening
                    && !step.is_silent)
            {
                P1aLiveState::Backchannel
            } else if step.mode_after == P1aCoreMode::Speaking || !step.was_listening {
                P1aLiveState::Speaking
            } else {
                P1aLiveState::Listening
            };
            let health_state = match step.mode_after {
                P1aCoreMode::Listening if live_state == P1aLiveState::BargeIn => {
                    P1aLiveState::Listening
                }
                _ => live_state,
            };
            (live_state, health_state)
        };

        self.runtime_stats.record_chunk_outcome(
            health_state,
            event.as_deref(),
            step.echo_suppressed,
            step.kv_compacted,
        );

        let clause_index = self.stepper.clause_index();
        let hook_snap = self.stepper.hooks_mut().finish_step_projection(
            step.mode_after,
            live_state,
            event.as_deref(),
            step.is_speech,
            !is_speaking_entry,
            response_source_override,
        );

        LiveP1aChunkOutput {
            chunk_index: step.chunk_index,
            turn_id: hook_snap.turn_id,
            turn_epoch: self.turn_epoch,
            state: live_state,
            event,
            flush_playback: step.flush_playback,
            text_delta: step.spoken_text,
            audio_pcm_24k: step.audio_pcm_24k,
            audio_frame_count: step.audio_frame_count,
            p_spk: step.p_spk,
            p_bc: step.p_bc,
            p_barge: step.p_barge,
            rms_db: step.rms_db,
            snr_db: step.snr_db,
            is_speech: step.is_speech,
            latency_ms: step.latency_ms,
            gate_ms: step.gate_latency_ms.map(round3).unwrap_or(0.0),
            ttfa_mixed_ms: step.ttfa.as_ref().and_then(|t| t.ttfa_mixed_start_ms),
            ttfa_first_audio_ms: step.ttfa.as_ref().and_then(|t| t.ttfa_first_audio_ms),
            audio_temperature: self.stepper.audio_temperature(),
            clause_index,
            turn_audio_ms: hook_snap.turn_audio_ms,
            echo_corr: step.echo_corr,
            echo_resid_rms_db: step.echo_resid_rms_db,
            echo_suppressed: step.echo_suppressed,
            needs_post_turn_asr: hook_snap.needs_post_turn_asr,
            has_pending_idle_asr: hook_snap.has_pending_idle_asr,
            ready_for_idle_asr: hook_snap.ready_for_idle_asr,
            skipped_user_transcripts: hook_snap.skipped_user_transcripts,
            kv_compacted: step.kv_compacted,
            kv_compaction: step.kv_compaction,
            tool_trigger,
            pre_speak_trigger,
            cancelled_external_speak: step.cancelled_external_speak,
            response_source: hook_snap.response_source,
            completed_clauses: step.completed_clauses,
            is_clause_audio_chunk: step.is_clause_audio_chunk,
            barge_in_flushed_samples: step.barge_in_flushed_samples,
            barge_in_interrupted_source: step.barge_in_interrupted_source,
            barge_in_spoken_prefix: step.barge_in_spoken_prefix,
            interface_mismatch,
        }
    }

    /// Opens an external streaming `ClauseAudio` pure `audio` TTS speaking turn (e.g. foreground
    /// `Model escalation`) fenced by `turn_epoch`. Returns `Ok(None)` if `turn_epoch` is stale or
    /// another non-filler speaking turn is active.
    pub fn begin_external_speak(
        &mut self,
        turn_epoch: u64,
        user_text: &str,
        source: &str,
        initial_clause: Option<&str>,
    ) -> Result<Option<LiveP1aChunkOutput>> {
        if turn_epoch != self.turn_epoch {
            return Ok(None);
        }
        let c_idx = self.chunk_index;
        let Some(step) = self.stepper.begin_external_speak_step(
            c_idx,
            turn_epoch,
            user_text,
            source,
            initial_clause,
        )?
        else {
            return Ok(None);
        };
        self.chunk_index += 1;
        Ok(Some(self.project_step_output(step, true, Some(source))))
    }

    /// Appends one external Chinese clause to the active external speaking turn iff `turn_epoch`
    /// matches `self.turn_epoch` and the active external speak epoch. Stale epochs are dropped.
    pub fn push_external_clause(&mut self, turn_epoch: u64, clause_text: &str) -> Result<bool> {
        if turn_epoch != self.turn_epoch {
            return Ok(false);
        }
        self.stepper.push_external_clause(turn_epoch, clause_text)
    }

    /// Marks upstream external SSE stream EOF iff `turn_epoch` matches the active turn.
    pub fn finish_external_stream(&mut self, turn_epoch: u64) -> Result<bool> {
        if turn_epoch != self.turn_epoch {
            return Ok(false);
        }
        self.stepper.finish_external_stream(turn_epoch)
    }

    /// Cancels an active external speaking turn for `turn_epoch`, flushing unplayed clauses,
    /// committing any already-spoken prefix to `LiveTextHistory`, and restoring listening KV.
    pub fn cancel_external_speak(
        &mut self,
        turn_epoch: u64,
    ) -> Result<Option<ExternalSpeakCancellation>> {
        let cancelled = self.stepper.cancel_external_speak(turn_epoch)?;
        if cancelled.is_some() {
            self.runtime_stats.record_chunk_outcome(
                P1aLiveState::Listening,
                Some("EXTERNAL_SPEAK_CANCELLED"),
                false,
                true,
            );
        }
        Ok(cancelled)
    }

    /// Starts echo-guarded and barge-in-controlled playback of a pre-cached filler clip iff
    /// `turn_epoch == self.turn_epoch` and the session is currently `Listening`.
    /// Returns the first 160 ms `i16` chunk to push immediately (already registered in
    /// `LiveEchoGuard`); remaining chunks stream smoothly via subsequent `step_chunk` calls.
    pub fn play_filler_clip(
        &mut self,
        turn_epoch: u64,
        chunks_i16: Vec<Vec<i16>>,
    ) -> Result<Option<Vec<i16>>> {
        if turn_epoch != self.turn_epoch {
            return Ok(None);
        }
        let non_empty_i16: Vec<Vec<i16>> =
            chunks_i16.into_iter().filter(|c| !c.is_empty()).collect();
        let Some((first_i16, _)) = non_empty_i16.split_first() else {
            return Ok(None);
        };
        let first_out = first_i16.clone();
        let chunks_f32: Vec<Vec<f32>> = non_empty_i16
            .into_iter()
            .map(|c| c.into_iter().map(|s| (s as f32) / 32_768.0).collect())
            .collect();
        let c_idx = self.chunk_index;
        let Some(_step) = self
            .stepper
            .start_filler_playback_step(c_idx, turn_epoch, chunks_f32)?
        else {
            return Ok(None);
        };
        self.chunk_index += 1;
        Ok(Some(first_out))
    }

    /// Registers an already-emitted filler chunk 0 + remaining chunks into `LiveEchoGuard` and
    /// `ActiveSpeakKind::Filler` (used when the grace timer fired while GPU worker was busy).
    pub fn register_external_filler_playback(
        &mut self,
        turn_epoch: u64,
        emitted_first_chunk_i16: &[i16],
        remaining_chunks_i16: Vec<Vec<i16>>,
    ) -> bool {
        if turn_epoch != self.turn_epoch || emitted_first_chunk_i16.is_empty() {
            return false;
        }
        let first_f32: Vec<f32> = emitted_first_chunk_i16
            .iter()
            .map(|&s| (s as f32) / 32_768.0)
            .collect();
        let rem_f32: Vec<Vec<f32>> = remaining_chunks_i16
            .into_iter()
            .filter(|c| !c.is_empty())
            .map(|c| c.into_iter().map(|s| (s as f32) / 32_768.0).collect())
            .collect();
        self.stepper
            .register_already_emitted_filler(turn_epoch, &first_f32, rem_f32)
    }

    pub fn attach_pending_announcements(&mut self, queue: PendingAnnouncementQueue) {
        self.stepper.hooks_mut().set_pending_announcements(queue);
    }

    pub fn enqueue_pending_announcement(&mut self, announcement: PendingAnnouncement) {
        self.stepper
            .hooks()
            .pending_announcements()
            .enqueue(announcement);
    }

    /// Directly speaks an announcement authorized by [`crate::turn_core::TurnStateCore`]'s
    /// single-writer FIFO and silence gate (`ActionCap<AnnouncementSpeak>`).
    pub fn speak_pending_announcement(
        &mut self,
        announcement: PendingAnnouncement,
    ) -> Result<Option<LiveP1aChunkOutput>> {
        if !self.stepper.is_listening_ready_for_announcement() {
            return Ok(None);
        }
        let c_idx = self.chunk_index;
        let step = self
            .stepper
            .speak_background_announcement_step(c_idx, announcement)?;
        self.chunk_index += 1;
        Ok(Some(self.project_step_output(
            step,
            true,
            Some("background_announcement"),
        )))
    }

    /// Attempts to dequeue and proactively speak the oldest `PendingAnnouncement` when the
    /// session is in `Listening` mode, `!is_speech`, `bc_pending_chunks_left == 0`, and
    /// continuous idle silence (chunk-accumulated or wall-clock `external_idle_ms`) is `>= 1000 ms`.
    pub fn try_speak_pending_announcement(
        &mut self,
        external_idle_ms: u64,
    ) -> Result<Option<LiveP1aChunkOutput>> {
        let c_idx = self.chunk_index;
        let Some(step) = self
            .stepper
            .try_speak_pending_announcement_step(c_idx, external_idle_ms)?
        else {
            return Ok(None);
        };
        self.chunk_index += 1;
        Ok(Some(self.project_step_output(
            step,
            true,
            Some("background_announcement"),
        )))
    }

    pub fn stepper(&self) -> &P1aCoreStepper<M, G, LiveP1aStepHooks> {
        &self.stepper
    }

    pub fn stepper_mut(&mut self) -> &mut P1aCoreStepper<M, G, LiveP1aStepHooks> {
        &mut self.stepper
    }

    pub fn runtime_stats(&self) -> LiveSessionRuntimeStats {
        self.runtime_stats
    }

    pub fn audio_temperature(&self) -> f32 {
        self.stepper.audio_temperature()
    }

    pub fn set_audio_temperature(&mut self, temp: f32) {
        self.stepper.set_audio_temperature(temp);
    }

    pub fn set_pre_speak_intercept(&mut self, enabled: bool) {
        self.stepper.set_pre_speak_intercept(enabled);
    }

    pub fn pre_speak_intercept(&self) -> bool {
        self.stepper.pre_speak_intercept()
    }

    pub fn set_live_mic_conditioner_config(&mut self, cfg: LiveMicConditionerConfig) {
        self.stepper.hooks_mut().set_mic_conditioner_config(cfg);
    }

    pub fn set_live_echo_guard_config(&mut self, cfg: LiveEchoGuardConfig) {
        self.stepper.hooks_mut().set_echo_guard_config(cfg);
    }

    /// Resets KV-cache, streaming encoders, acoustic frontend, gate state machines, and live hooks.
    pub fn reset(&mut self, seed: Option<u64>, audio_temperature: Option<f32>) -> Result<()> {
        if let Some(s) = seed {
            self.seed = s;
        }
        let temp = audio_temperature.unwrap_or_else(|| self.stepper.audio_temperature());
        self.chunk_index = 0;
        if self.external_epoch_sovereign {
            self.turn_epoch = 0;
        } else if self.turn_epoch > 0 {
            self.turn_epoch = self.turn_epoch.saturating_add(1);
        }
        self.summary_epoch = self.summary_epoch.saturating_add(1);
        self.next_tool_call_seq = 0;
        self.runtime_stats.reset();
        self.stepper.reset(self.seed, temp)?;
        self.stepper.sync_device()
    }

    /// Runs deferred post-turn isolated Chinese ASR (either immediate tool-call ASR or the
    /// single-slot `>= 320 ms` preemptible idle ASR) and backfills `LiveTextHistory` (incrementing
    /// `history_revision` so Wave 2 `plan_checkpoint_transition` refreshes
    /// `committed_history_checkpoint` automatically on the next transition without extra KV churn).
    pub fn run_post_turn_asr(&mut self) -> Result<Option<LiveUserTranscript>> {
        let Some(pending) = self.stepper.hooks_mut().take_pending_post_turn() else {
            return Ok(None);
        };
        let max_tokens = if pending.interrupted {
            INTERRUPTED_ASR_MAX_TOKENS
        } else {
            DEFAULT_ASR_MAX_TOKENS
        };
        let t0 = Instant::now();
        let detailed = self
            .stepper
            .transcribe_user_turn_pcm_16k(&pending.pcm_16k, max_tokens)
            .unwrap_or_default();
        self.stepper.sync_device()?;
        let asr_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;

        self.stepper
            .hooks_mut()
            .commit_post_turn_asr_result(&pending, &detailed.text);

        Ok(Some(LiveUserTranscript {
            turn_id: pending.turn_id,
            text: detailed.text,
            asr_ms,
            interrupted: pending.interrupted,
            skipped: false,
            prepare_audio_ms: detailed.prepare_audio_ms,
            prefill_ms: detailed.prefill_ms,
            decode_ms: detailed.decode_ms,
            decode_steps: detailed.decode_steps,
            audio_ms: detailed.audio_ms,
            kv_compacted: false,
            kv_compaction: None,
            captured_pcm_16k: (!pending.pcm_16k.is_empty()).then_some(pending.pcm_16k),
        }))
    }

    /// Idempotently records a G1 cancelled `<tool_response>` in `LiveTextHistory` (e.g., when
    /// a foreground tool is aborted on hard barge-in, rejected, or timed out).
    pub fn record_cancelled_tool_response(
        &mut self,
        call_id: &str,
        user_text: &str,
        tool_call_xml: &str,
        cancelled_response: &str,
    ) -> bool {
        let trimmed = trim_tool_response(cancelled_response);
        self.stepper.hooks_mut().record_cancelled_tool_response(
            call_id,
            user_text,
            tool_call_xml,
            &trimmed,
        )
    }

    /// Second-round spoken entry point after a foreground tool completes:
    /// - Validates `turn_epoch` fence against `self.turn_epoch`.
    /// - When stale (user already hard-barged in / switched topics): NEVER speaks; idempotently
    ///   records the G1 cancelled `<tool_response>` (`user_barge_in`) and returns `Ok(None)`.
    /// - When valid: trims response to `<= 200` chars, records the paired `ToolInteraction` in
    ///   `LiveTextHistory`, rebuilds compacted `TextCache` ending with `<tool_response>` +
    ///   `<|im_start|>assistant\n<think></think>`, and immediately streams the first M3
    ///   `clause-audio` chunk (with spoken symbol normalization applied strictly to TTS input).
    pub fn inject_tool_response_and_speak(
        &mut self,
        call_id: &str,
        turn_epoch: u64,
        user_text: &str,
        tool_call_xml: &str,
        response_text: &str,
    ) -> Result<Option<LiveP1aChunkOutput>> {
        if turn_epoch != self.turn_epoch {
            let _ = self.record_cancelled_tool_response(
                call_id,
                user_text,
                tool_call_xml,
                CANCELLED_BARGE_IN_TOOL_RESPONSE,
            );
            return Ok(None);
        }

        let trimmed = trim_tool_response(response_text);
        let c_idx = self.chunk_index;
        self.chunk_index += 1;
        let step = self.stepper.inject_tool_response_and_speak_step(
            c_idx,
            call_id,
            user_text,
            tool_call_xml,
            &trimmed,
        )?;
        Ok(Some(self.project_step_output(step, true, Some("tool"))))
    }

    /// Fallback spoken entry point when the post-ASR built-in tool intent guard suppresses a
    /// misfired `<tool_call>`: rebuilds `TextCache` without `<tools>` using the verified
    /// `user_text`, records a clean `Qa` turn upon completion, and immediately streams the first
    /// M3 `clause-audio` chunk.
    pub fn speak_direct_for_suppressed_tool(
        &mut self,
        turn_epoch: u64,
        user_text: &str,
    ) -> Result<Option<LiveP1aChunkOutput>> {
        if turn_epoch != self.turn_epoch {
            return Ok(None);
        }
        let c_idx = self.chunk_index;
        self.chunk_index += 1;
        let step = self.stepper.speak_direct_user_text_step(c_idx, user_text)?;
        Ok(Some(self.project_step_output(step, true, Some("front_2b"))))
    }

    /// Dynamically mounts ONLY `tool_spec` on a temporary isolated `TextCache` to extract
    /// structured arguments for a routed parameterized tool without polluting main KV-cache.
    pub fn extract_single_tool_call(
        &mut self,
        tool_spec: &ToolSpec,
        user_text: &str,
    ) -> Result<Option<ParsedToolCall>> {
        self.stepper.extract_single_tool_call(tool_spec, user_text)
    }

    /// Atomically reloads the active [`ExecutionHarness`] on this idle session, rebuilding
    /// prefix checkpoints, side-chain backchannels, and pre-warmed filler clips before resetting
    /// the live stepper onto the new prefix snapshot. On failure, previous state is preserved.
    pub fn reload_execution_harness(
        &mut self,
        harness: Arc<ExecutionHarness>,
        tool_defs: Option<Vec<Value>>,
        prewarm_tool_fillers: bool,
        run_spec: &P1aRunSpec,
    ) -> Result<HarnessReloadArtifacts> {
        let artifacts = self.stepper.reload_execution_harness(
            harness,
            tool_defs,
            prewarm_tool_fillers,
            self.seed,
            run_spec,
        )?;
        self.reset(Some(self.seed), None)?;
        Ok(artifacts)
    }

    /// Processes exactly one 160 ms (2,560-sample @ 16 kHz) chunk through the unified
    /// `P1aCoreStepper` and returns live telemetry + optional 24 kHz assistant PCM.
    pub fn step_chunk(&mut self, pcm_16k: &[f32]) -> Result<LiveP1aChunkOutput> {
        // Safety fallback ONLY for an unconsumed tool-call ASR (never drains preemptible idle ASR).
        if self.stepper.hooks().has_pending_tool_asr() {
            let _ = self.run_post_turn_asr()?;
        }

        let c_idx = self.chunk_index;
        self.chunk_index += 1;
        let step = self.stepper.step_chunk(c_idx, pcm_16k, false)?;
        Ok(self.project_step_output(step, false, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        p1a_gate::P1aGateConfigV2,
        p1a_stepper::{
            DirectProbGateScorer, InMemoryP1aFrontModel, ScriptedChunkSignal, ScriptedSpeakStep,
            ScriptedUtterance,
        },
        protocol::AUDIO_OUT_SAMPLES_PER_CHUNK,
    };

    fn silence_chunk() -> Vec<f32> {
        vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]
    }

    fn make_webrtc_ns_floor_chunk(db: f32, phase_idx: usize) -> Vec<f32> {
        let amp = 10.0_f32.powf(db / 20.0) * std::f32::consts::SQRT_2;
        (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = ((phase_idx * AUDIO_IN_SAMPLES_PER_CHUNK + i) as f32)
                    / (AUDIO_IN_SAMPLE_RATE as f32);
                amp * (2.0 * std::f32::consts::PI * 310.0 * t).sin()
            })
            .collect()
    }

    fn voiced_16k_chunk(amp: f32, f1: f32, f2: f32, phase: f32) -> Vec<f32> {
        (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                amp * (0.65 * (2.0 * std::f32::consts::PI * f1 * t + phase).sin()
                    + 0.35 * (2.0 * std::f32::consts::PI * f2 * t).sin())
            })
            .collect()
    }

    fn far_end_24k_wave() -> Vec<f32> {
        (0..AUDIO_OUT_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_OUT_SAMPLE_RATE as f32);
                0.35 * (2.0 * std::f32::consts::PI * 320.0 * t).sin()
                    + 0.20 * (2.0 * std::f32::consts::PI * 690.0 * t).sin()
            })
            .collect()
    }

    fn delayed_speaker_echo_16k(delay_samples: usize) -> Vec<f32> {
        (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                if i < delay_samples {
                    0.0
                } else {
                    let t = ((i - delay_samples) as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                    0.08 * (2.0 * std::f32::consts::PI * 320.0 * t).sin()
                        + 0.045 * (2.0 * std::f32::consts::PI * 690.0 * t).sin()
                }
            })
            .collect()
    }

    #[test]
    fn is_pure_idle_treats_webrtc_ns_silence_floor_with_high_snr_as_idle_and_speech_as_active() {
        for &(rms_db, snr_db) in &[(-82.0, 22.0), (-74.0, 18.0), (-66.0, 15.0), (-48.0, 12.0)] {
            assert!(
                is_live_pure_idle(false, rms_db, snr_db, false, true),
                "expected idle at rms={rms_db} dBFS, snr={snr_db} dB"
            );
        }
        assert!(is_live_pure_idle(false, -40.0, 3.5, false, true));
        assert!(!is_live_pure_idle(false, -30.0, 14.0, false, true));
        assert!(!is_live_pure_idle(false, -24.0, 18.0, true, true));
        assert!(!is_live_pure_idle(true, -70.0, 2.0, false, true));
        assert!(!is_live_pure_idle(false, -70.0, 2.0, false, false));
    }

    #[test]
    fn live_stepper_webrtc_ns_idle_lead_resets_turn0_and_pauses_then_prerolls_multiturn() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let mut signals = vec![ScriptedChunkSignal::default(); 24];
        // Chunk 8: trigger Turn 1 SPEAK_ONSET -> single-chunk EOS.
        signals[8] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.92,
            p_barge: 0.0,
        };
        let utt1 = ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("收到。", 2, true)]);
        let mut front = InMemoryP1aFrontModel::new(signals, [utt1]);
        front.set_asr_transcripts(["你好"]);

        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            20_261_225,
            0.4,
        )
        .unwrap();
        session
            .stepper_mut()
            .hooks_mut()
            .set_idle_lead_threshold_chunks(4);

        // Chunks 0..=3: WebRTC NS silence floor jumping from -82 dBFS to -66 dBFS (high relative
        // SNR spike yet below -48 dBFS pure-idle guard). Turn 0 must trigger IDLE_LEAD_RESET on
        // chunk 3 without speaking.
        let mut saw_idle_reset = false;
        for c in 0..4usize {
            let db = if c < 2 { -82.0 } else { -66.0 };
            let pcm = make_webrtc_ns_floor_chunk(db, c);
            let out = session.step_chunk(&pcm).unwrap();
            assert_eq!(out.state, P1aLiveState::Listening);
            assert!(out.audio_pcm_24k.is_none());
            if out.event.as_deref() == Some("IDLE_LEAD_RESET") {
                saw_idle_reset = true;
            }
        }
        assert!(
            saw_idle_reset,
            "expected IDLE_LEAD_RESET on WebRTC NS floor"
        );
        assert_eq!(session.stepper().front().prefill_reset_count, 1);

        // Chunks 4..=8: user speaks, triggers Turn 1 EOS, runs post-turn ASR -> completed_turns = 1.
        let spk = voiced_16k_chunk(0.20, 220.0, 440.0, 0.0);
        let sil = silence_chunk();
        for c in 4..8usize {
            let pcm = if c < 6 { &sil } else { &spk };
            let _ = session.step_chunk(pcm).unwrap();
        }
        let eos = session.step_chunk(&sil).unwrap();
        assert_eq!(eos.event.as_deref(), Some("UTTERANCE_EOS"));
        assert!(!eos.needs_post_turn_asr);
        assert!(eos.has_pending_idle_asr);
        assert!(eos.kv_compacted);
        let tr = session.run_post_turn_asr().unwrap().unwrap();
        assert_eq!(tr.text, "你好");
        assert!(!tr.skipped);
        assert!(!tr.kv_compacted);
        assert_eq!(session.text_history().turns()[0].0, "你好");

        // Chunks 9..=14: multi-turn pure idle under WebRTC NS floor must PAUSE KV writes instead
        // of resetting the compacted multi-turn KV-cache.
        let reset_before_pause = session.stepper().front().prefill_reset_count;
        for c in 9..15usize {
            let pcm = make_webrtc_ns_floor_chunk(-74.0, c);
            let out = session.step_chunk(&pcm).unwrap();
            assert_eq!(out.state, P1aLiveState::Listening);
            assert_ne!(out.event.as_deref(), Some("IDLE_LEAD_RESET"));
        }
        assert_eq!(
            session.stepper().front().prefill_reset_count,
            reset_before_pause,
            "multi-turn idle must pause KV writes without wiping compacted history"
        );
        assert!(session.stepper().hooks().idle_tracker().is_kv_paused());
        let fed_while_paused = session.stepper().front().listening_seqs_fed.len();
        let _ = session
            .step_chunk(&make_webrtc_ns_floor_chunk(-74.0, 15))
            .unwrap();
        assert_eq!(
            session.stepper().front().listening_seqs_fed.len(),
            fed_while_paused,
            "KV writes must stay paused during sustained multi-turn idle"
        );

        // Chunk 16: user speaks again -> ResumeWithPreRoll replays 2 buffered pre-roll chunks
        // plus the current chunk (total +3 listening_seqs_fed).
        let resume = session.step_chunk(&spk).unwrap();
        assert_eq!(resume.state, P1aLiveState::Listening);
        assert!(!session.stepper().hooks().idle_tracker().is_kv_paused());
        assert_eq!(
            session.stepper().front().listening_seqs_fed.len(),
            fed_while_paused + 3,
            "expected 2 pre-roll chunks + 1 current chunk on ResumeWithPreRoll"
        );
    }

    #[test]
    fn live_stepper_echo_guard_suppresses_false_barge_in_freezes_agc_and_passes_real_double_talk() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 2.0,
            tau_barge: 0.60,
            barge_replay_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal::default(), // 0: sil
            ScriptedChunkSignal::default(), // 1: sil
            ScriptedChunkSignal::default(), // 2: user speech
            ScriptedChunkSignal::default(), // 3: user speech
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.92,
                p_barge: 0.0,
            }, // 4: SPEAK_ONSET (emits far-end 24 kHz sine wave)
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.72,
            }, // 5: delayed speaker echo -> MUST be suppressed
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.95,
            }, // 6: real uncorrelated user barge-in -> MUST yield
        ];
        let far = far_end_24k_wave();
        let utt = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("这是第一段语音，", 2, false).with_pcm_24k(far.clone()),
            ScriptedSpeakStep::chunk("这是第二段语音，", 2, false).with_pcm_24k(far.clone()),
            ScriptedSpeakStep::chunk("这段会被打断。", 2, true).with_pcm_24k(far),
        ]);

        let front = InMemoryP1aFrontModel::new(signals, [utt]);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .unwrap();

        let sil = silence_chunk();
        let user_spk = voiced_16k_chunk(0.20, 220.0, 440.0, 0.0);
        for c in 0..4usize {
            let _ = session
                .step_chunk(if c < 2 { &sil } else { &user_spk })
                .unwrap();
        }

        // Chunk 4: SPEAK_ONSET emits real 24 kHz far-end waveform into LiveEchoGuard.
        let onset = session.step_chunk(&sil).unwrap();
        assert_eq!(onset.state, P1aLiveState::Speaking);
        assert_eq!(onset.event.as_deref(), Some("SPEAK_ONSET"));
        assert!(onset.audio_pcm_24k.is_some());

        // Chunk 5: correlated delayed speaker echo arrives with raw p_barge=0.72.
        // Echo guard must suppress false barge-in AND positive AGC must stay frozen during SPEAKING.
        let gain_before_echo = session
            .stepper()
            .hooks()
            .mic_conditioner()
            .applied_gain_db();
        let echo_in = delayed_speaker_echo_16k(48);
        let echo_step = session.step_chunk(&echo_in).unwrap();
        assert!(
            echo_step.echo_suppressed,
            "correlated speaker echo must be suppressed"
        );
        assert!(!echo_step.flush_playback);
        assert_eq!(echo_step.state, P1aLiveState::Speaking);
        assert_eq!(session.runtime_stats().echo_suppressed_total, 1);
        assert!(
            session
                .stepper()
                .hooks()
                .mic_conditioner()
                .applied_gain_db()
                <= gain_before_echo + 1e-4,
            "positive AGC must remain frozen during SPEAKING"
        );

        // Chunk 6: loud uncorrelated near-end human interruption -> immediate YIELD_BARGE_IN.
        let near_human = voiced_16k_chunk(0.32, 515.0, 1180.0, 0.7);
        let barge = session.step_chunk(&near_human).unwrap();
        assert_eq!(barge.state, P1aLiveState::BargeIn);
        assert_eq!(barge.event.as_deref(), Some("YIELD_BARGE_IN"));
        assert!(barge.flush_playback);
        assert!(!barge.echo_suppressed);
        assert_eq!(session.runtime_stats().barge_in_total, 1);
        assert_eq!(
            session.runtime_stats().session_state,
            P1aLiveState::Listening
        );
    }

    #[test]
    fn live_stepper_multiturn_text_compaction_rebuilds_cache_and_deduplicates_adjacent_replies() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        // 4 turns, each taking 5 chunks (2 sil + 2 spk + 1 SPEAK_ONSET/EOS) = 20 chunks total.
        let mut signals = vec![ScriptedChunkSignal::default(); 20];
        for turn in 0..4usize {
            signals[turn * 5 + 4] = ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.92,
                p_barge: 0.0,
            };
        }
        let utterances = [
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("北京今天晴。", 2, true)]),
            // Adjacent identical reply -> must be deduplicated by LiveTextHistory!
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("北京今天晴。", 2, true)]),
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("明天有小雨。", 2, true)]),
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("周末回温。", 2, true)]),
        ];
        let mut front = InMemoryP1aFrontModel::new(signals, utterances);
        front.set_asr_transcripts(["今天天气", "再说一遍", "明天带伞吗", "周末呢"]);

        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            7,
            0.4,
        )
        .unwrap();
        session
            .stepper_mut()
            .hooks_mut()
            .set_text_history_max_turns(2);

        let sil = silence_chunk();
        let spk = voiced_16k_chunk(0.20, 220.0, 440.0, 0.0);
        for _turn in 0..4usize {
            for c in 0..4usize {
                let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
            }
            let eos = session.step_chunk(&sil).unwrap();
            assert_eq!(eos.event.as_deref(), Some("UTTERANCE_EOS"));
            assert!(!eos.needs_post_turn_asr);
            assert!(eos.has_pending_idle_asr);
            assert!(eos.kv_compacted);
            let tr = session.run_post_turn_asr().unwrap().unwrap();
            assert!(!tr.interrupted);
            assert!(!tr.skipped);
            assert!(!tr.kv_compacted);
        }

        let rebuilds = &session.stepper().front().compacted_cache_payload_rebuilds;
        assert_eq!(rebuilds.len(), 4);
        // Every normal post-turn compaction must re-prime the 80 ms audio encoder.
        assert!(rebuilds.iter().all(|(_, reprime)| *reprime));
        // Turn 1: immediately committed with placeholder user_text before idle ASR backfills it.
        assert_eq!(rebuilds[0].0.entries.len(), 1);
        assert_eq!(
            rebuilds[0].0.entries[0],
            LiveHistoryEntry::Qa {
                user_text: PLACEHOLDER_USER_TEXT.to_string(),
                assistant_text: "北京今天晴。".to_string(),
            }
        );
        // Turn 2: identical assistant reply deduplicated -> still 1 turn (already backfilled with Turn 1 ASR)!
        assert_eq!(rebuilds[1].0.entries.len(), 1);
        assert_eq!(
            rebuilds[1].0.entries[0],
            LiveHistoryEntry::Qa {
                user_text: "今天天气".to_string(),
                assistant_text: "北京今天晴。".to_string(),
            }
        );
        // Turn 3: [今天天气, placeholder -> 明天有小雨。]
        assert_eq!(rebuilds[2].0.entries.len(), 2);
        assert_eq!(
            rebuilds[2].0.entries[0],
            LiveHistoryEntry::Qa {
                user_text: "今天天气".to_string(),
                assistant_text: "北京今天晴。".to_string(),
            }
        );
        // Turn 4 (cap=2): oldest dropped -> [明天带伞吗, placeholder -> 周末回温。]; after Turn 4 ASR
        // backfills LiveTextHistory, final history holds [明天带伞吗, 周末呢]!
        assert_eq!(
            session.text_history().turns(),
            vec![
                ("明天带伞吗".to_string(), "明天有小雨。".to_string()),
                ("周末呢".to_string(), "周末回温。".to_string()),
            ]
        );
        assert_eq!(session.runtime_stats().completed_turns, 4);
        assert_eq!(session.runtime_stats().kv_compacted_total, 4);
    }

    #[test]
    fn live_stepper_barge_in_compacts_before_replay_and_defers_interrupted_asr() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 2,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 2.0,
            tau_barge: 0.60,
            barge_replay_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal::default(), // 0: sil
            ScriptedChunkSignal::default(), // 1: sil
            ScriptedChunkSignal::default(), // 2: user turn 1 speech
            ScriptedChunkSignal::default(), // 3: user turn 1 speech
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.92,
                p_barge: 0.0,
            }, // 4: Turn 1 SPEAK_ONSET (speaking_elapsed -> 1)
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.15,
            }, // 5: speaking chunk 2 (speaking_elapsed -> 2), user starts interrupting (seq 5)
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.96,
            }, // 6: YIELD_BARGE_IN! Compact KV (reprime=false) BEFORE replaying [5, 6]!
            ScriptedChunkSignal::default(), // 7: user continues interrupting utterance
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.93,
                p_barge: 0.0,
            }, // 8: Turn 2 SPEAK_ONSET -> EOS
        ];
        let utt1 = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("半截被打断的回复，", 2, false),
            ScriptedSpeakStep::chunk("还在继续说，", 2, false),
            ScriptedSpeakStep::chunk("永远说不完。", 2, true),
        ]);
        let utt2 =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("好的换个问题。", 2, true)]);

        let mut front = InMemoryP1aFrontModel::new(signals, [utt1, utt2]);
        front.set_asr_transcripts(["第一个问题", "打断后的新问题"]);

        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            99,
            0.4,
        )
        .unwrap();

        let sil = silence_chunk();
        let spk = voiced_16k_chunk(0.24, 260.0, 520.0, 0.2);

        for c in 0..4usize {
            let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
        }
        let onset1 = session.step_chunk(&sil).unwrap();
        assert_eq!(onset1.turn_id, 1);
        assert_eq!(onset1.event.as_deref(), Some("SPEAK_ONSET"));

        // Chunk 5: speaking continues while user begins speaking (ring[0] = seq 5).
        let mid = session.step_chunk(&spk).unwrap();
        assert_eq!(mid.state, P1aLiveState::Speaking);

        // Chunk 6: YIELD_BARGE_IN must immediately compact KV (reprime=false), replay [5, 6],
        // and flag deferred post-turn ASR without blocking the flush response.
        let barge = session.step_chunk(&spk).unwrap();
        assert_eq!(barge.state, P1aLiveState::BargeIn);
        assert_eq!(barge.event.as_deref(), Some("YIELD_BARGE_IN"));
        assert!(barge.flush_playback);
        assert!(barge.kv_compacted);
        assert!(!barge.needs_post_turn_asr);
        assert!(barge.has_pending_idle_asr);
        assert_eq!(barge.barge_in_interrupted_source, Some("model"));
        assert_eq!(
            barge.barge_in_spoken_prefix.as_deref(),
            Some("半截被打断的回复，还在继续说，")
        );
        assert!(session.stepper().front().asr_calls.is_empty());

        // Verify compact(turns=0,reprime=false) ran strictly BEFORE listen(5) and listen(6).
        let kv_ops = &session.stepper().front().kv_ops;
        let compact_pos = kv_ops
            .iter()
            .position(|op| op == "compact(turns=0,reprime=false)")
            .expect("expected immediate barge-in compaction");
        let replay5_pos = kv_ops
            .iter()
            .position(|op| op == "listen(5)")
            .expect("expected replay of seq 5");
        let replay6_pos = kv_ops
            .iter()
            .position(|op| op == "listen(6)")
            .expect("expected replay of seq 6");
        assert!(
            compact_pos < replay5_pos && replay5_pos < replay6_pos,
            "barge-in must compact KV before replaying interrupting audio: {kv_ops:?}"
        );

        // Run deferred interrupted ASR: bounded to 32 tokens, safely truncated spoken_prefix
        // written back to conversation history once user ASR resolves.
        let tr1 = session.run_post_turn_asr().unwrap().unwrap();
        assert_eq!(tr1.turn_id, 1);
        assert_eq!(tr1.text, "第一个问题");
        assert!(tr1.interrupted);
        assert!(!tr1.kv_compacted);
        assert_eq!(
            session.stepper().front().asr_calls[0].1,
            INTERRUPTED_ASR_MAX_TOKENS
        );
        assert_eq!(
            session.stepper().hooks().text_history().entries(),
            &[LiveHistoryEntry::Qa {
                user_text: "第一个问题".to_string(),
                assistant_text: "半截被打断的回复，还在继续说，".to_string(),
            }]
        );

        // Chunks 7..=8: user finishes interrupting question -> Turn 2 SPEAK_ONSET + EOS.
        let _ = session.step_chunk(&spk).unwrap();
        let eos2 = session.step_chunk(&sil).unwrap();
        assert_eq!(eos2.turn_id, 2);
        assert_eq!(eos2.event.as_deref(), Some("UTTERANCE_EOS"));
        assert!(!eos2.needs_post_turn_asr);
        assert!(eos2.has_pending_idle_asr);
        assert!(eos2.kv_compacted);

        let tr2 = session.run_post_turn_asr().unwrap().unwrap();
        assert_eq!(tr2.turn_id, 2);
        assert_eq!(tr2.text, "打断后的新问题");
        assert!(!tr2.interrupted);
        assert!(!tr2.kv_compacted);
        // Seeded with at least 2 replayed barge-in chunks + chunk 7 + chunk 8 (>= 3 * 2560 samples)
        // and bounded to DEFAULT_ASR_MAX_TOKENS (48) for normal turn completion.
        let (pcm_len, max_toks) = session.stepper().front().asr_calls[1];
        assert!(
            pcm_len >= AUDIO_IN_SAMPLES_PER_CHUNK * 3,
            "turn 2 ASR buffer must include replayed barge-in chunks (got {pcm_len} samples)"
        );
        assert_eq!(max_toks, DEFAULT_ASR_MAX_TOKENS);
        assert_eq!(session.stepper().hooks().text_history().len(), 2);
        assert_eq!(
            session.stepper().hooks().text_history().turns(),
            vec![
                (
                    "第一个问题".to_string(),
                    "半截被打断的回复，还在继续说，".to_string()
                ),
                ("打断后的新问题".to_string(), "好的换个问题。".to_string()),
            ]
        );
    }

    #[test]
    fn live_session_runtime_stats_tracks_turns_barge_ins_echo_suppression_and_compaction() {
        let mut stats = LiveSessionRuntimeStats::default();
        assert_eq!(stats.session_state, P1aLiveState::Listening);
        assert_eq!(stats.completed_turns, 0);

        stats.record_chunk_outcome(P1aLiveState::Speaking, Some("SPEAK_ONSET"), false, false);
        assert_eq!(stats.session_state, P1aLiveState::Speaking);
        assert_eq!(stats.completed_turns, 0);

        stats.record_chunk_outcome(P1aLiveState::Speaking, None, true, false);
        stats.record_chunk_outcome(P1aLiveState::Speaking, None, true, false);
        assert_eq!(stats.echo_suppressed_total, 2);

        stats.record_chunk_outcome(P1aLiveState::Listening, Some("UTTERANCE_EOS"), false, false);
        stats.record_kv_compacted();
        assert_eq!(stats.completed_turns, 1);
        assert_eq!(stats.kv_compacted_total, 1);

        stats.record_chunk_outcome(P1aLiveState::Listening, Some("YIELD_BARGE_IN"), false, true);
        assert_eq!(stats.completed_turns, 2);
        assert_eq!(stats.barge_in_total, 1);
        assert_eq!(stats.kv_compacted_total, 2);

        stats.reset();
        assert_eq!(stats, LiveSessionRuntimeStats::default());
    }

    #[test]
    fn live_session_tool_call_trigger_returns_to_listening_and_enforces_turn_epoch_fence() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };

        let signals = vec![
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.1,
                p_barge: 0.0,
            },
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.1,
                p_barge: 0.0,
            },
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.95,
                p_barge: 0.0,
            },
        ];
        let tool_xml = "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>";
        let utt_tool = ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(tool_xml)]);
        let utt_spoken =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("现在是中午12点。", 2, true)]);
        let mut front = InMemoryP1aFrontModel::new(signals, [utt_tool, utt_spoken]);
        front.set_asr_transcripts(["现在几点了"]);

        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .unwrap();

        let spk = voiced_16k_chunk(0.2, 240.0, 620.0, 0.0);
        let sil = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        let _ = session.step_chunk(&spk).unwrap();
        let _ = session.step_chunk(&spk).unwrap();
        let out = session.step_chunk(&sil).unwrap();
        assert_eq!(out.state, P1aLiveState::Listening);
        assert_eq!(out.event.as_deref(), Some("TOOL_CALL_TRIGGERED"));
        assert!(out.audio_pcm_24k.is_none(), "tool trigger must skip TTS");
        let trigger = out.tool_trigger.expect("expected ForegroundToolTrigger");
        assert_eq!(trigger.call.name, "get_current_time");
        assert_eq!(trigger.turn_epoch, session.turn_epoch());

        // 1. Stale turn_epoch is rejected silently and writes G1 cancelled response.
        let stale = session
            .inject_tool_response_and_speak(
                "tc-stale",
                trigger.turn_epoch + 99,
                "旧问题",
                tool_xml,
                "stale result",
            )
            .unwrap();
        assert!(stale.is_none(), "stale turn_epoch must NOT speak");
        assert!(session.text_history().has_tool_call("tc-stale"));
        assert!(session.text_history().validate_g1_integrity());

        // 2. Matching turn_epoch injects <tool_response>, rebuilds cache, and speaks immediately.
        let spoken = session
            .inject_tool_response_and_speak(
                &trigger.call_id,
                trigger.turn_epoch,
                "现在几点了",
                tool_xml,
                "2026-12-28 星期一 12:00:00 UTC+08:00",
            )
            .unwrap()
            .expect("matching turn_epoch must speak");
        assert_eq!(spoken.text_delta, "现在是中午12点。");
        assert!(spoken.audio_pcm_24k.is_some());
        assert_eq!(
            session.stepper().front().tool_response_speaking_turns.len(),
            1
        );
        assert!(session.text_history().validate_g1_integrity());
    }

    #[test]
    fn live_stepper_proactive_announcement_waits_for_1s_silence_fires_during_pause_kv_writes_and_allows_barge_in()
     {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 2.0,
            tau_barge: 0.60,
            barge_replay_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let mut signals = vec![ScriptedChunkSignal::default(); 30];
        // Chunk 4: Turn 1 SPEAK_ONSET -> EOS (so completed_turns becomes 1 -> PauseKvWrites eligible).
        signals[4] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.92,
            p_barge: 0.0,
        };
        // Chunk 14 (chunk right after announcement starts at chunk 13): user barges in!
        signals[14] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.96,
        };

        let turn1 =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("好的，没问题。", 2, true)]);
        let far = far_end_24k_wave();
        let announcement_utt = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("刚才你让我查的资料有结果了，", 2, false)
                .with_pcm_24k(far.clone()),
            ScriptedSpeakStep::chunk("第二段详情会被打断。", 2, true).with_pcm_24k(far),
        ]);

        let mut front = InMemoryP1aFrontModel::new(signals, [turn1, announcement_utt]);
        front.set_asr_transcripts(["先聊一下"]);

        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            2026,
            0.4,
        )
        .unwrap();
        // Enter PauseKvWrites after just 3 pure-idle chunks (480 ms < 1000 ms), so PauseKvWrites
        // is ALREADY active before the 1.0 s proactive announcement threshold is reached!
        session
            .stepper_mut()
            .hooks_mut()
            .set_idle_lead_threshold_chunks(3);

        let sil = silence_chunk();
        let spk = voiced_16k_chunk(0.20, 220.0, 440.0, 0.0);

        // Complete Turn 1 so completed_turns = 1.
        for c in 0..4usize {
            let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
        }
        let eos = session.step_chunk(&sil).unwrap();
        assert_eq!(eos.event.as_deref(), Some("UTTERANCE_EOS"));
        let _ = session.run_post_turn_asr().unwrap();

        // Enqueue PendingAnnouncement while user speaks -> MUST NOT interrupt user speech!
        session.enqueue_pending_announcement(PendingAnnouncement {
            task_id: "bg-1".into(),
            tool_name: Some("delegate_background".into()),
            summary: "Rust 异步运行时对比完成".into(),
            status: crate::p1a_protocol::AsyncTaskStatus::Completed,
            elapsed_ms: 1_200,
        });
        let while_talking = session.step_chunk(&spk).unwrap();
        assert_eq!(while_talking.state, P1aLiveState::Listening);
        assert!(while_talking.audio_pcm_24k.is_none());
        assert_eq!(
            session.stepper().hooks().pending_announcements().len(),
            1,
            "announcement must remain queued while user is speaking"
        );

        // Chunks 6..=12 (chunk 6 is 1-chunk acoustic speech_run hangover, chunks 7..=12 are
        // 6 silent chunks = 960 ms < 1000 ms): must stay silent AND enter PauseKvWrites.
        for c in 6..13usize {
            let out = session
                .step_chunk(&make_webrtc_ns_floor_chunk(-74.0, c))
                .unwrap();
            assert_eq!(
                out.state,
                P1aLiveState::Listening,
                "must not announce before 1.0s silence (chunk {c})"
            );
            assert!(out.audio_pcm_24k.is_none());
        }
        assert!(
            session.stepper().hooks().idle_tracker().is_kv_paused(),
            "PauseKvWrites must be active before 1.0s announcement fires"
        );
        assert_eq!(session.stepper().hooks().pending_announcements().len(), 1);

        // Chunk 13 (7th silent chunk = 1120 ms >= 1000 ms): fires EVEN DURING PauseKvWrites!
        let ann_out = session
            .step_chunk(&make_webrtc_ns_floor_chunk(-74.0, 13))
            .unwrap();
        assert_eq!(ann_out.state, P1aLiveState::Speaking);
        assert_eq!(
            ann_out.event.as_deref(),
            Some("BACKGROUND_ANNOUNCEMENT_ONSET")
        );
        assert!(ann_out.text_delta.contains("有结果了"));
        assert!(ann_out.audio_pcm_24k.is_some());
        assert!(session.stepper().hooks().pending_announcements().is_empty());
        assert!(session.text_history().entries().iter().any(|e| matches!(
            e,
            LiveHistoryEntry::BackgroundAnnouncement { task_id, .. } if task_id == "bg-1"
        )));

        // Chunk 13: user barges in mid-announcement -> BargeInGateV2 + LiveEchoGuard yield immediately!
        let near_human = voiced_16k_chunk(0.32, 515.0, 1180.0, 0.7);
        let barge = session.step_chunk(&near_human).unwrap();
        assert_eq!(barge.state, P1aLiveState::BargeIn);
        assert_eq!(barge.event.as_deref(), Some("YIELD_BARGE_IN"));
        assert!(barge.flush_playback);
    }

    #[test]
    fn live_stepper_proactive_announcement_never_interrupts_active_speaking_or_backchannel() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let mut signals = vec![ScriptedChunkSignal::default(); 10];
        signals[4] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.92,
            p_barge: 0.0,
        };
        let utt_long = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("正在回答别的话题，", 2, false),
            ScriptedSpeakStep::chunk("还没说完。", 2, true),
        ]);
        let ann_utt = ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
            "后台任务结果到了。",
            2,
            true,
        )]);
        let front = InMemoryP1aFrontModel::new(signals, [utt_long, ann_utt]);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .unwrap();

        let sil = silence_chunk();
        let spk = voiced_16k_chunk(0.20, 220.0, 440.0, 0.0);
        for c in 0..4usize {
            let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
        }
        // Chunk 4: enters Speaking mode on another topic.
        let onset = session.step_chunk(&sil).unwrap();
        assert_eq!(onset.state, P1aLiveState::Speaking);

        // Enqueue announcement while assistant is mid-sentence -> MUST NOT interrupt!
        session.enqueue_pending_announcement(PendingAnnouncement {
            task_id: "bg-busy".into(),
            tool_name: Some("delegate_background".into()),
            summary: "报告完成".into(),
            status: crate::p1a_protocol::AsyncTaskStatus::Completed,
            elapsed_ms: 800,
        });
        assert!(
            session
                .try_speak_pending_announcement(5_000)
                .unwrap()
                .is_none(),
            "must never interrupt assistant while Speaking"
        );
        assert_eq!(session.stepper().hooks().pending_announcements().len(), 1);

        // Finish current utterance -> back to Listening; external 1.0s idle now speaks cleanly.
        let eos = session.step_chunk(&sil).unwrap();
        assert_eq!(eos.event.as_deref(), Some("UTTERANCE_EOS"));
        let _ = session.run_post_turn_asr().unwrap();

        let spoken = session
            .try_speak_pending_announcement(1_000)
            .unwrap()
            .expect("should speak once back in silent Listening >= 1.0s");
        assert_eq!(spoken.text_delta, "后台任务结果到了。");
        assert!(spoken.audio_pcm_24k.is_some());
        assert!(session.stepper().hooks().pending_announcements().is_empty());
    }

    #[test]
    fn live_session_preserves_tools_and_triggers_get_current_time_on_turn_after_suppressed_tool() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let mut signals = vec![ScriptedChunkSignal::default(); 16];
        signals[4] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.94,
            p_barge: 0.0,
        };
        signals[9] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.95,
            p_barge: 0.0,
        };
        let tool_xml = "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>";
        // Utterance 0 (Turn 1): misfired get_current_time -> suppressed -> fallback direct speak (Utterance 1)
        // Utterance 2 (Turn 2): genuine get_current_time on "今天是多少号？" MUST still trigger cleanly!
        let utt_t1_misfire =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(tool_xml)]);
        let utt_t1_direct = ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
            "我现在的上下文是很长的。",
            2,
            true,
        )]);
        let utt_t2_date_tool =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(tool_xml)]);
        let mut front =
            InMemoryP1aFrontModel::new(signals, [utt_t1_misfire, utt_t1_direct, utt_t2_date_tool]);
        front.set_asr_transcripts([
            "你现在的上下文有多长怎么感觉你的上下文不是很长的样子",
            "今天是多少号？",
        ]);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .unwrap();

        let sil = silence_chunk();
        let spk = voiced_16k_chunk(0.20, 220.0, 440.0, 0.0);
        // Turn 1 speech -> misfired get_current_time
        for c in 0..4usize {
            let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
        }
        let trig1 = session.step_chunk(&sil).unwrap();
        assert_eq!(trig1.event.as_deref(), Some("TOOL_CALL_TRIGGERED"));
        let tr1 = session.run_post_turn_asr().unwrap().expect("turn 1 ASR");
        assert!(!crate::tool_runtime::builtin_tool_matches_user_intent(
            "get_current_time",
            &tr1.text
        ));

        // Suppressed tool -> direct spoken fallback -> finishes UTTERANCE_EOS and compacts Qa turn.
        let direct = session
            .speak_direct_for_suppressed_tool(trig1.tool_trigger.unwrap().turn_epoch, &tr1.text)
            .unwrap()
            .expect("direct fallback chunk");
        assert_eq!(direct.text_delta, "我现在的上下文是很长的。");
        assert_eq!(direct.event.as_deref(), Some("UTTERANCE_EOS"));
        assert!(direct.kv_compacted);
        assert_eq!(session.text_history().entries().len(), 1);
        assert!(matches!(
            session.text_history().entries()[0],
            LiveHistoryEntry::Qa { .. }
        ));

        // Turn 2 speech ("今天是多少号？") -> tools remain intact and get_current_time triggers!
        for c in 0..4usize {
            let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
        }
        let trig2 = session.step_chunk(&sil).unwrap();
        assert_eq!(trig2.event.as_deref(), Some("TOOL_CALL_TRIGGERED"));
        let t2 = trig2.tool_trigger.expect("turn 2 tool trigger");
        assert_eq!(t2.call.name, "get_current_time");
        let tr2 = session.run_post_turn_asr().unwrap().expect("turn 2 ASR");
        assert!(crate::tool_runtime::builtin_tool_matches_user_intent(
            &t2.call.name,
            &tr2.text
        ));
    }

    #[test]
    fn tool_call_triggered_defers_redundant_rebuild_and_restores_lazily_on_listening_or_cancel() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let mut signals = vec![ScriptedChunkSignal::default(); 16];
        signals[4] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.95,
            p_barge: 0.0,
        };
        signals[9] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.95,
            p_barge: 0.0,
        };
        let tool_xml = "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>";
        let utt_tool_1 = ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(tool_xml)]);
        let utt_spoken_1 =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("现在八点。", 2, true)]);
        let utt_tool_2 = ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(tool_xml)]);

        let mut front = InMemoryP1aFrontModel::new(signals, [utt_tool_1, utt_spoken_1, utt_tool_2]);
        front.set_asr_transcripts(["现在几点了", "再查一下"]);

        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            17,
            0.4,
        )
        .unwrap();

        let sil = silence_chunk();
        let spk = voiced_16k_chunk(0.20, 220.0, 440.0, 0.0);

        // Turn 1: TOOL_CALL_TRIGGERED must NOT perform a wasted KV rebuild!
        for c in 0..4usize {
            let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
        }
        let trig1 = session.step_chunk(&sil).unwrap();
        assert_eq!(trig1.event.as_deref(), Some("TOOL_CALL_TRIGGERED"));
        assert!(
            !trig1.kv_compacted,
            "TOOL_CALL_TRIGGERED must defer KV rebuild instead of doing a wasted 1st rebuild"
        );
        assert_eq!(
            session
                .stepper()
                .front()
                .compacted_cache_payload_rebuilds
                .len(),
            0
        );

        let t1 = trig1.tool_trigger.expect("expected trigger 1");
        let _ = session.run_post_turn_asr().unwrap();
        let spoken1 = session
            .inject_tool_response_and_speak(
                &t1.call_id,
                t1.turn_epoch,
                "现在几点了",
                tool_xml,
                "20:00",
            )
            .unwrap()
            .expect("tool response speak");
        assert_eq!(spoken1.event.as_deref(), Some("UTTERANCE_EOS"));
        assert!(spoken1.kv_compacted);
        assert!(spoken1.kv_compaction.is_some());
        // Only 1 post-speaking rebuild happened (the tool turn completion), never a wasted pre-tool rebuild!
        assert_eq!(
            session
                .stepper()
                .front()
                .compacted_cache_payload_rebuilds
                .len(),
            1
        );

        // Turn 2: TOOL_CALL_TRIGGERED followed by a slow tool / user cancel -> next listening chunk
        // lazily restores from committed_history_checkpoint BEFORE feeding listening audio!
        for c in 0..4usize {
            let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
        }
        let trig2 = session.step_chunk(&sil).unwrap();
        assert_eq!(trig2.event.as_deref(), Some("TOOL_CALL_TRIGGERED"));
        assert!(!trig2.kv_compacted);
        let t2 = trig2.tool_trigger.expect("expected trigger 2");
        let _ = session.run_post_turn_asr().unwrap();

        // Simulate user rejecting / cancelling the tool call while in Listening mode.
        assert!(session.record_cancelled_tool_response(
            &t2.call_id,
            "再查一下",
            tool_xml,
            crate::tool_runtime::CANCELLED_REJECTED_TOOL_RESPONSE,
        ));

        let rebuilds_before_listen = session
            .stepper()
            .front()
            .compacted_cache_payload_rebuilds
            .len();
        let lazy_listen = session.step_chunk(&sil).unwrap();
        assert!(
            lazy_listen.kv_compacted,
            "next listening chunk after deferred tool trigger / cancel must lazily restore KV"
        );
        assert_eq!(
            session
                .stepper()
                .front()
                .compacted_cache_payload_rebuilds
                .len(),
            rebuilds_before_listen + 1
        );
        // Verify restore happened strictly BEFORE the listening audio seq was fed!
        let kv_ops = &session.stepper().front().kv_ops;
        let last_compact = kv_ops
            .iter()
            .rposition(|op| op.starts_with("compact("))
            .expect("expected lazy compact op");
        let last_listen = kv_ops
            .iter()
            .rposition(|op| op.starts_with("listen("))
            .expect("expected listen op");
        assert!(
            last_compact < last_listen,
            "lazy checkpoint restore must precede step_listening_audio: {kv_ops:?}"
        );
    }

    #[test]
    fn live_session_60s_listen_guardrail_resets_losslessly_preserving_history_summary_and_3_chunk_pre_roll()
     {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let mut signals = vec![ScriptedChunkSignal::default(); 400];
        // Turn 1 speaks on chunk 4 -> EOS; Turn 2 speaks on chunk 9 -> EOS.
        signals[4] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.94,
            p_barge: 0.0,
        };
        signals[9] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.94,
            p_barge: 0.0,
        };
        let utt1 =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("第一轮回答。", 2, true)]);
        let utt2 =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("第二轮回答。", 2, true)]);
        let mut front = InMemoryP1aFrontModel::new(signals, [utt1, utt2]);
        front.set_asr_transcripts(["第一问", "第二问"]);

        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .unwrap();

        let sil = silence_chunk();
        let spk = voiced_16k_chunk(0.20, 220.0, 440.0, 0.0);

        // Complete 2 turns so live_text_history has 2 committed entries.
        for _turn in 0..2 {
            for c in 0..4usize {
                let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
            }
            let eos = session.step_chunk(&sil).unwrap();
            assert_eq!(eos.event.as_deref(), Some("UTTERANCE_EOS"));
            let _ = session.run_post_turn_asr().unwrap();
        }
        assert_eq!(session.text_history().len(), 2);

        // Apply a rolling Session summary and verify it propagates into next rebuild as PrefixRebuild.
        let epoch0 = session.summary_epoch();
        assert!(session.apply_session_summary(epoch0, 0, "用户此前讨论了项目架构和东京行程。"));
        assert_eq!(
            session.text_history().session_summary(),
            Some("用户此前讨论了项目架构和东京行程。")
        );

        // Stream 375 continuous voiced listening chunks (has_had_speech == true disables 2.88s idle
        // tracker) with p_spk = 0.0 so SPEAK_ONSET never triggers!
        let mut guardrail_out = None;
        for i in 0..crate::live_mic::DEFAULT_LISTEN_GUARDRAIL_CHUNKS {
            let out = session.step_chunk(&spk).unwrap();
            if out.event.as_deref() == Some("LISTEN_GUARDRAIL_RESET") {
                assert_eq!(
                    i,
                    crate::live_mic::DEFAULT_LISTEN_GUARDRAIL_CHUNKS - 1,
                    "60s guardrail must trigger on exactly the 375th listening chunk"
                );
                guardrail_out = Some(out);
            }
        }
        let reset_out = guardrail_out.expect("expected LISTEN_GUARDRAIL_RESET on 375th chunk");
        assert!(reset_out.kv_compacted);
        assert_eq!(
            reset_out.kv_compaction.map(|s| s.rebuild_mode),
            Some(crate::p1a_stepper::KvRebuildMode::PrefixRebuild),
            "summary_revision changed since last rebuild, so guardrail refresh must rebuild from prefix with summary intact"
        );
        // Committed near-window history AND Session summary MUST be 100% preserved!
        assert_eq!(session.text_history().len(), 2);
        assert_eq!(
            session.text_history().session_summary(),
            Some("用户此前讨论了项目架构和东京行程。")
        );
        // Turn audio buffer must have been cleared down to 0 captured samples + 3 pre-roll chunks!
        assert_eq!(session.stepper().hooks().turn_audio_buf().len_samples(), 0);
        assert_eq!(session.stepper().hooks().turn_audio_buf().pre_roll_len(), 3);

        // Verify next 375-chunk guardrail hits CheckpointRestore (0 history recomputation) once
        // summary_revision is already committed!
        session
            .stepper_mut()
            .hooks_mut()
            .set_listen_guardrail_chunks(6);
        let mut second_reset = None;
        for _ in 0..6 {
            let out = session.step_chunk(&spk).unwrap();
            if out.event.as_deref() == Some("LISTEN_GUARDRAIL_RESET") {
                second_reset = Some(out);
                break;
            }
        }
        let second_out = second_reset.expect("expected second guardrail reset");
        assert_eq!(
            second_out.kv_compaction.map(|s| s.rebuild_mode),
            Some(crate::p1a_stepper::KvRebuildMode::CheckpointRestore)
        );

        // Verify session.reset() bumps summary_epoch and rejects stale summary applications!
        session.reset(None, None).unwrap();
        assert!(session.summary_epoch() > epoch0);
        assert!(
            !session.apply_session_summary(epoch0, 99, "过期的旧会话摘要"),
            "stale summary_epoch must be silently discarded after reset"
        );
        assert!(session.text_history().session_summary().is_none());
    }

    #[test]
    fn wave3_preemptible_idle_asr_fast_speech_yields_single_slot_overwrites_and_320ms_gap_backfills()
     {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        // Turn 1: 2 sil + 2 spk + 1 SPEAK_ONSET/EOS (chunks 0..=4)
        // Fast reply within < 320 ms: only 1 silent chunk (chunk 5), then immediate user speech
        // (chunks 6..=7) -> Turn 2 SPEAK_ONSET/EOS (chunk 8) -> 2 silent chunks (chunks 9..=10).
        let mut signals = vec![ScriptedChunkSignal::default(); 12];
        signals[4] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.92,
            p_barge: 0.0,
        };
        signals[8] = ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.94,
            p_barge: 0.0,
        };
        let utt1 =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("第一轮回复。", 2, true)]);
        let utt2 =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("第二轮回复。", 2, true)]);

        let mut front = InMemoryP1aFrontModel::new(signals, [utt1, utt2]);
        front.set_asr_transcripts(["第二轮的真实问题"]);

        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            123,
            0.4,
        )
        .unwrap();

        let sil = silence_chunk();
        let spk = voiced_16k_chunk(0.22, 240.0, 480.0, 0.0);

        // Turn 1 completes: immediately compacts with placeholder, arms single-slot PendingIdleAsr.
        for c in 0..4usize {
            let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
        }
        let eos1 = session.step_chunk(&sil).unwrap();
        assert_eq!(eos1.event.as_deref(), Some("UTTERANCE_EOS"));
        assert!(!eos1.needs_post_turn_asr);
        assert!(eos1.has_pending_idle_asr);
        assert!(!eos1.ready_for_idle_asr);
        assert!(eos1.kv_compacted);
        assert!(eos1.skipped_user_transcripts.is_empty());
        assert_eq!(session.text_history().turns()[0].0, PLACEHOLDER_USER_TEXT);

        // Only 1 silent chunk (160 ms < 320 ms): NOT ready for idle ASR yet.
        let gap1 = session.step_chunk(&sil).unwrap();
        assert!(gap1.has_pending_idle_asr);
        assert!(!gap1.ready_for_idle_asr);
        assert!(session.stepper().front().asr_calls.is_empty());

        // User immediately starts speaking (chunk 6 & 7): preempts idle ASR with zero blocking!
        let preempt1 = session.step_chunk(&spk).unwrap();
        assert!(!preempt1.ready_for_idle_asr);
        assert_eq!(session.stepper().hooks().idle_asr_silent_chunks(), 0);
        let preempt2 = session.step_chunk(&spk).unwrap();
        assert!(!preempt2.ready_for_idle_asr);
        assert!(
            session.stepper().front().asr_calls.is_empty(),
            "fast speech within 320 ms must never trigger blocking ASR"
        );

        // Turn 2 completes: single-slot overwrites Turn 1 and emits a clean skipped transcript!
        let eos2 = session.step_chunk(&sil).unwrap();
        assert_eq!(eos2.event.as_deref(), Some("UTTERANCE_EOS"));
        assert!(eos2.has_pending_idle_asr);
        assert!(!eos2.ready_for_idle_asr);
        assert_eq!(eos2.skipped_user_transcripts.len(), 1);
        assert_eq!(eos2.skipped_user_transcripts[0].turn_id, 1);
        assert!(eos2.skipped_user_transcripts[0].skipped);

        // Now user pauses >= 320 ms (2 silent chunks):
        let idle1 = session.step_chunk(&sil).unwrap();
        assert!(idle1.has_pending_idle_asr);
        assert!(!idle1.ready_for_idle_asr);

        let idle2 = session.step_chunk(&sil).unwrap();
        assert!(idle2.has_pending_idle_asr);
        assert!(
            idle2.ready_for_idle_asr,
            "2 consecutive silent chunks (320 ms) must arm idle ASR execution"
        );

        let rev_before = session.text_history().history_revision();
        let tr2 = session
            .run_post_turn_asr()
            .unwrap()
            .expect("idle ASR for Turn 2");
        assert_eq!(tr2.turn_id, 2);
        assert_eq!(tr2.text, "第二轮的真实问题");
        assert!(!tr2.skipped);
        assert!(tr2.audio_ms > 0);
        assert!(tr2.decode_steps > 0);
        assert_eq!(
            session.stepper().front().asr_calls.len(),
            1,
            "single-slot overwrite ensures Turn 1 never queued behind Turn 2"
        );
        assert_eq!(
            session.stepper().front().asr_calls[0].1,
            DEFAULT_ASR_MAX_TOKENS
        );
        assert!(
            session.text_history().history_revision() > rev_before,
            "backfilling Turn 2 ASR must bump history_revision for Wave 2 checkpoint refresh"
        );
        assert_eq!(session.text_history().turns()[1].0, "第二轮的真实问题");
        assert!(!session.stepper().hooks().has_pending_idle_asr());
    }

    #[test]
    fn external_streaming_clauses_handle_underrun_silence_wait_and_commit_full_spoken_text_on_eof()
    {
        let gate_cfg = P1aGateConfigV2 {
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![ScriptedChunkSignal::default(); 12];
        let mut front = InMemoryP1aFrontModel::new(signals, []);
        front.set_external_chunks_per_clause(2);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(gate_cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .unwrap();
        let sil = silence_chunk();
        let epoch = session.turn_epoch();

        // Start external streaming speak turn with clause 1 (2 chunks = 320 ms).
        let onset = session
            .begin_external_speak(
                epoch,
                "解释量子纠缠原理",
                "model_escalation",
                Some("量子纠缠是量子力学中的核心现象，"),
            )
            .unwrap()
            .expect("onset output");
        assert_eq!(onset.state, P1aLiveState::Speaking);
        assert_eq!(onset.event.as_deref(), Some("EXTERNAL_SPEAK_ONSET"));
        assert_eq!(onset.text_delta, "量子纠缠是量子力学中的核心现象，");
        let pcm0 = onset.audio_pcm_24k.as_ref().expect("clause 1 chunk 0 pcm");
        assert_eq!(pcm0.len(), AUDIO_OUT_SAMPLES_PER_CHUNK);
        assert!(pcm0.iter().any(|&s| s.abs() > 1e-3));
        assert!(session.stepper().is_external_speaking());

        // Chunk 1: continuation of clause 1.
        let c1 = session.step_chunk(&sil).unwrap();
        assert_eq!(c1.state, P1aLiveState::Speaking);
        assert!(c1.text_delta.is_empty());
        assert!(
            c1.audio_pcm_24k
                .as_ref()
                .unwrap()
                .iter()
                .any(|&s| s.abs() > 1e-3)
        );
        assert!(session.stepper().is_external_speaking());

        // Underrun wait (upstream SSE hasn't sent clause 2 yet and !stream_eof):
        // must output 160 ms silence frames while keeping SPEAKING state alive.
        for _ in 0..2 {
            let wait = session.step_chunk(&sil).unwrap();
            assert_eq!(wait.state, P1aLiveState::Speaking);
            assert!(wait.text_delta.is_empty());
            assert!(wait.event.is_none());
            let pcm_w = wait
                .audio_pcm_24k
                .as_ref()
                .expect("160 ms underrun silence");
            assert_eq!(pcm_w.len(), AUDIO_OUT_SAMPLES_PER_CHUNK);
            assert!(pcm_w.iter().all(|&s| s == 0.0));
            assert!(session.stepper().is_external_speaking());
        }

        // Clause 2 arrives dynamically from upstream SSE + stream EOF signaled.
        assert!(
            session
                .push_external_clause(epoch, "两个纠缠粒子即使相隔很远也会瞬间关联。")
                .unwrap()
        );
        assert!(session.finish_external_stream(epoch).unwrap());

        // Chunk 4: clause 2 onset (chunk 1 of 2).
        let c2_a = session.step_chunk(&sil).unwrap();
        assert_eq!(c2_a.state, P1aLiveState::Speaking);
        assert_eq!(c2_a.text_delta, "两个纠缠粒子即使相隔很远也会瞬间关联。");
        assert!(
            c2_a.audio_pcm_24k
                .as_ref()
                .unwrap()
                .iter()
                .any(|&s| s.abs() > 1e-3)
        );

        // Chunk 5: clause 2 final chunk + UTTERANCE_EOS -> returns to Listening & compacts KV.
        let c2_b = session.step_chunk(&sil).unwrap();
        assert_eq!(c2_b.event.as_deref(), Some("UTTERANCE_EOS"));
        assert!(c2_b.kv_compacted);
        assert_eq!(session.stepper().mode(), P1aCoreMode::Listening);
        assert!(!session.stepper().is_external_speaking());

        // Exact full spoken text written to LiveTextHistory.
        assert_eq!(
            session.text_history().turns(),
            vec![(
                "解释量子纠缠原理".to_string(),
                "量子纠缠是量子力学中的核心现象，两个纠缠粒子即使相隔很远也会瞬间关联。"
                    .to_string(),
            )]
        );
        assert_eq!(
            session.stepper().front().external_clauses_synthesized,
            vec![
                "量子纠缠是量子力学中的核心现象，".to_string(),
                "两个纠缠粒子即使相隔很远也会瞬间关联。".to_string(),
            ]
        );
    }

    #[test]
    fn external_streaming_barge_in_mid_clause1_flushes_drops_clauses_2_3_signals_cancel_and_writes_only_spoken_prefix()
     {
        let gate_cfg = P1aGateConfigV2 {
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            tau_barge: 0.5,
            barge_min_snr_db: 0.0,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            // Chunk 1 (during clause 1 playback): user barges in!
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.95,
            },
            ScriptedChunkSignal::default(),
        ];
        let mut front = InMemoryP1aFrontModel::new(signals, []);
        front.set_external_chunks_per_clause(2);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(gate_cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            43,
            0.4,
        )
        .unwrap();
        // Disable echo guard so a synthetic tone directly triggers verified barge-in.
        session.set_live_echo_guard_config(LiveEchoGuardConfig {
            enabled: false,
            ..LiveEchoGuardConfig::default()
        });
        let epoch = session.turn_epoch();

        // Queue 3 clauses; only clause 1 begins speaking on onset (chunk 1 of 2).
        let onset = session
            .begin_external_speak(
                epoch,
                "请详细介绍 Rust 异步运行时",
                "model_escalation",
                Some("第一句先讲事件循环，"),
            )
            .unwrap()
            .expect("onset");
        assert_eq!(onset.text_delta, "第一句先讲事件循环，");
        assert!(
            session
                .push_external_clause(epoch, "第二句再讲任务调度，")
                .unwrap()
        );
        assert!(
            session
                .push_external_clause(epoch, "第三句最后讲零成本抽象。")
                .unwrap()
        );
        assert_eq!(
            session.stepper().front().external_clauses_synthesized,
            vec!["第一句先讲事件循环，".to_string()]
        );

        // User interrupts mid-clause 1!
        let user_speech: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 370.0 * (i as f32) / 16_000.0).sin())
            .collect();
        let barge = session.step_chunk(&user_speech).unwrap();
        assert!(barge.flush_playback);
        assert_eq!(barge.state, P1aLiveState::BargeIn);
        assert_eq!(barge.event.as_deref(), Some("YIELD_BARGE_IN"));
        assert!(barge.kv_compacted);
        assert_eq!(session.stepper().mode(), P1aCoreMode::Listening);
        assert!(!session.stepper().is_external_speaking());
        assert_eq!(session.turn_epoch(), epoch + 1);

        // Explicit cancellation signal emitted to server so Wave 2 aborts upstream SSE HTTP stream.
        let cancel = barge
            .cancelled_external_speak
            .expect("expected ExternalSpeakCancellation on barge-in");
        assert_eq!(cancel.turn_epoch, epoch);
        assert_eq!(cancel.source, "model_escalation");
        assert_eq!(cancel.spoken_prefix, "第一句先讲事件循环，");

        // Clauses 2 and 3 were NEVER synthesized and were discarded!
        assert_eq!(
            session.stepper().front().external_clauses_synthesized,
            vec!["第一句先讲事件循环，".to_string()]
        );
        assert_eq!(session.stepper().front().external_aborts, 1);

        // LiveTextHistory records ONLY clause 1 spoken_prefix (zero trace of clauses 2 & 3).
        let turns = session.text_history().turns();
        assert_eq!(
            turns,
            vec![(
                "请详细介绍 Rust 异步运行时".to_string(),
                "第一句先讲事件循环，".to_string(),
            )]
        );
        assert!(!turns[0].1.contains("第二句"));
        assert!(!turns[0].1.contains("第三句"));

        // Stale turn_epoch late clauses and finish calls are safely dropped.
        assert!(
            !session
                .push_external_clause(epoch, "迟到的第四句。")
                .unwrap()
        );
        assert!(!session.finish_external_stream(epoch).unwrap());
        assert!(
            session
                .begin_external_speak(epoch, "过期问题", "model_escalation", Some("过期句子。"))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn stale_turn_epoch_external_clauses_dropped_and_explicit_cancel_commits_spoken_prefix() {
        let front = InMemoryP1aFrontModel::new(vec![ScriptedChunkSignal::default(); 6], []);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::default(),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            44,
            0.4,
        )
        .unwrap();

        let epoch = session.bump_turn_epoch();
        let _ = session
            .begin_external_speak(
                epoch,
                "介绍一下零知识证明",
                "model_escalation",
                Some("零知识证明可以验证真伪而不泄露秘密。"),
            )
            .unwrap()
            .expect("onset");

        // Wrong / stale epoch push is dropped without affecting active stream.
        assert!(!session.push_external_clause(epoch - 1, "旧轮分句").unwrap());
        assert!(!session.push_external_clause(epoch + 1, "未来分句").unwrap());
        assert!(!session.finish_external_stream(epoch - 1).unwrap());
        assert!(session.cancel_external_speak(epoch - 1).unwrap().is_none());

        // Explicit cancel (e.g. upstream SSE error/timeout) flushes & commits spoken_prefix.
        let cancelled = session
            .cancel_external_speak(epoch)
            .unwrap()
            .expect("active external speak cancelled");
        assert_eq!(cancelled.turn_epoch, epoch);
        assert_eq!(cancelled.source, "model_escalation");
        assert_eq!(
            cancelled.spoken_prefix,
            "零知识证明可以验证真伪而不泄露秘密。"
        );
        assert_eq!(session.stepper().mode(), P1aCoreMode::Listening);
        assert_eq!(
            session.text_history().turns(),
            vec![(
                "介绍一下零知识证明".to_string(),
                "零知识证明可以验证真伪而不泄露秘密。".to_string(),
            )]
        );
        // Conversation context snapshot carries both Session summary and recent entries.
        let ctx_before = session.recent_conversation_context(5);
        assert!(ctx_before.session_summary.is_none());
        assert_eq!(ctx_before.recent_entries.len(), 1);
    }

    #[test]
    fn filler_playback_populates_echo_guard_suppresses_echo_avoids_turn_buf_pollution_and_yields_on_real_barge_in()
     {
        let gate_cfg = P1aGateConfigV2 {
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            tau_barge: 0.5,
            barge_min_snr_db: 0.0,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            // Chunk 0 (during filler): speaker echo arrives with high p_barge -> MUST be suppressed!
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.96,
            },
            // Chunk 1 (during filler): real user speech arrives with high p_barge -> MUST yield!
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.96,
            },
            // Chunk 2+: quiet listening
            ScriptedChunkSignal::default(),
        ];
        let front = InMemoryP1aFrontModel::new(signals, []);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(gate_cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            45,
            0.4,
        )
        .unwrap();
        // Disable mic conditioner AGC distortion so echo correlation test is exact and deterministic.
        session.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });
        session.set_live_echo_guard_config(LiveEchoGuardConfig {
            enabled: true,
            borderline_confirm_chunks: 1,
            ..LiveEchoGuardConfig::default()
        });

        // Build a 3-chunk 24 kHz tonal filler clip (distinct 440 Hz tone).
        let make_filler_24k_i16 = |phase_offset: usize| -> Vec<i16> {
            (0..AUDIO_OUT_SAMPLES_PER_CHUNK)
                .map(|i| {
                    let t = ((phase_offset + i) as f32) / (AUDIO_OUT_SAMPLE_RATE as f32);
                    let v = 0.35 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
                    (v * 32_767.0).round() as i16
                })
                .collect()
        };
        let filler_chunks = vec![
            make_filler_24k_i16(0),
            make_filler_24k_i16(AUDIO_OUT_SAMPLES_PER_CHUNK),
            make_filler_24k_i16(AUDIO_OUT_SAMPLES_PER_CHUNK * 2),
        ];

        let epoch = session.turn_epoch();
        let first_emitted = session
            .play_filler_clip(epoch, filler_chunks)
            .unwrap()
            .expect("filler chunk 0 emitted");
        assert_eq!(first_emitted.len(), AUDIO_OUT_SAMPLES_PER_CHUNK);
        assert!(session.stepper().is_filler_speaking());
        assert_eq!(session.stepper().hooks().turn_audio_buf().len_samples(), 0);

        // 1. Acoustic echo of filler chunk 0 @ 16 kHz (attenuated 0.45x exact 440 Hz match):
        //    LiveEchoGuard MUST suppress false barge-in, keep turn_epoch intact, and NOT pollute LiveTurnAudioBuffer!
        let echo_16k: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                0.15 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
            })
            .collect();
        let out_echo = session.step_chunk(&echo_16k).unwrap();
        assert!(
            out_echo.echo_suppressed,
            "filler echo must be suppressed by LiveEchoGuard (corr={}, resid={})",
            out_echo.echo_corr, out_echo.echo_resid_rms_db
        );
        assert!(!out_echo.flush_playback);
        assert_eq!(out_echo.state, P1aLiveState::Speaking);
        assert!(session.stepper().is_filler_speaking());
        assert_eq!(session.turn_epoch(), epoch);
        assert!(
            out_echo.audio_pcm_24k.is_some(),
            "filler chunk 1 should continue streaming after echo suppression"
        );
        assert_eq!(
            session.stepper().hooks().turn_audio_buf().len_samples(),
            0,
            "filler echo must NEVER pollute LiveTurnAudioBuffer"
        );

        // 2. Real user speech (uncorrelated multi-tone chirp at high energy):
        //    MUST trigger YIELD_BARGE_IN, flush_playback=true, bump turn_epoch, and seed user audio!
        let real_user_16k: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                let freq = 210.0 + 700.0 * t;
                0.35 * (2.0 * std::f32::consts::PI * freq * t).sin()
                    + 0.20 * (2.0 * std::f32::consts::PI * 1130.0 * t).sin()
            })
            .collect();
        let out_barge = session.step_chunk(&real_user_16k).unwrap();
        assert!(out_barge.flush_playback);
        assert_eq!(out_barge.state, P1aLiveState::BargeIn);
        assert_eq!(out_barge.event.as_deref(), Some("YIELD_BARGE_IN"));
        assert!(!session.stepper().is_filler_speaking());
        assert_eq!(session.stepper().mode(), P1aCoreMode::Listening);
        assert_eq!(
            session.turn_epoch(),
            epoch + 1,
            "real barge-in during filler must bump turn_epoch to invalidate in-flight tool/escalation"
        );
        assert!(
            session.text_history().turns().is_empty(),
            "filler clip must never pollute LiveTextHistory"
        );
        assert!(
            session.stepper().hooks().turn_audio_buf().len_samples() > 0,
            "real interrupting user speech must be preserved in LiveTurnAudioBuffer"
        );
    }

    #[test]
    fn unified_pre_speak_intercepts_speak_onset_stashes_embeds_captures_ht_and_skips_duplicate_asr()
    {
        let sil = silence_chunk();
        let speech = make_webrtc_ns_floor_chunk(-20.0, 0);
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal::default(), // 0: sil
            ScriptedChunkSignal::default(), // 1: sil
            ScriptedChunkSignal::default(), // 2: speech
            ScriptedChunkSignal::default(), // 3: speech
            ScriptedChunkSignal {
                p_bc: 0.12,
                p_spk: 0.91,
                p_barge: 0.0,
            }, // 4: SPEAK_ONSET intercepted -> PRE_SPEAK_ROUTE_ONSET
            ScriptedChunkSignal::default(), // 5: post-turn listening chunk
        ];
        let utt =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("你好，我在呢。", 2, true)]);
        let mut front = InMemoryP1aFrontModel::new(signals, [utt]);
        front.set_asr_transcripts(["你好听得到吗"]);

        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .unwrap();
        session.set_pre_speak_intercept(true);

        for c in 0..4 {
            let out = session
                .step_chunk(if c < 2 { &sil } else { &speech })
                .unwrap();
            assert!(out.pre_speak_trigger.is_none());
        }

        // Chunk 4: SPEAK_ONSET is intercepted BEFORE 2B opens a speaking turn!
        let intercepted = session.step_chunk(&sil).unwrap();
        assert_eq!(intercepted.state, P1aLiveState::Listening);
        assert_eq!(intercepted.event.as_deref(), Some("PRE_SPEAK_ROUTE_ONSET"));
        assert!(intercepted.needs_post_turn_asr);
        assert_eq!(session.stepper().front().speaking_turns_opened, 0);
        assert_eq!(session.stepper().front().pre_speak_stash_count, 1);

        let pre = intercepted
            .pre_speak_trigger
            .expect("must emit PreSpeakRouteTrigger");
        assert_eq!(pre.turn_epoch, 1);
        assert_eq!(pre.turn_id, 1);
        assert_eq!(pre.onset_h_t, vec![0.12, 0.91]);

        // Run fast pre-speak ASR immediately; returns transcript without touching empty history yet.
        let tr = session.run_post_turn_asr().unwrap().expect("pre-speak ASR");
        assert_eq!(tr.turn_id, 1);
        assert_eq!(tr.text, "你好听得到吗");
        assert_eq!(session.stepper().front().asr_calls.len(), 1);

        // Route chooses `front_direct` -> opens direct text speaking turn without `<tools>`.
        let direct = session
            .speak_direct_for_suppressed_tool(pre.turn_epoch, &tr.text)
            .unwrap()
            .expect("direct speak output");
        assert_eq!(direct.text_delta, "你好，我在呢。");
        assert_eq!(direct.event.as_deref(), Some("UTTERANCE_EOS"));
        // Zero duplicate idle ASR scheduled after direct speak finishes!
        assert!(!direct.has_pending_idle_asr);
        assert!(!direct.needs_post_turn_asr);
        assert_eq!(
            session.text_history().turns(),
            vec![("你好听得到吗".to_string(), "你好，我在呢。".to_string())]
        );
        assert!(session.run_post_turn_asr().unwrap().is_none());
        assert_eq!(session.stepper().front().asr_calls.len(), 1);
    }

    #[test]
    fn speaking_entry_points_tool_response_and_direct_fallback_recover_cleanly_on_barge_in() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 0.0,
            tau_barge: 0.5,
            barge_replay_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        // Chunk 0 (mid tool-response speak): user barges in!
        // Chunk 1 (mid direct-fallback speak): user barges in!
        let signals = vec![
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.96,
            },
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.96,
            },
        ];
        let tool_utt = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("现在是下午三点，", 2, false),
            ScriptedSpeakStep::chunk("这段工具播报会被打断。", 2, true),
        ]);
        let direct_utt = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("直接回答的第一句，", 2, false),
            ScriptedSpeakStep::chunk("这段直答也会被打断。", 2, true),
        ]);
        let front = InMemoryP1aFrontModel::new(signals, [tool_utt, direct_utt]);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            77,
            0.4,
        )
        .unwrap();
        session.set_live_echo_guard_config(LiveEchoGuardConfig {
            enabled: false,
            ..LiveEchoGuardConfig::default()
        });

        let user_barge = voiced_16k_chunk(0.28, 370.0, 740.0, 0.3);
        let tool_xml = "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>";

        // 1. Tool response speaking entry -> Speaking -> mid-sentence barge-in -> Listening + replay.
        let ep0 = session.turn_epoch();
        let tool_onset = session
            .inject_tool_response_and_speak("tc-barge-1", ep0, "现在几点了", tool_xml, "15:00")
            .unwrap()
            .expect("tool response onset");
        assert_eq!(tool_onset.state, P1aLiveState::Speaking);
        assert_eq!(
            tool_onset.event.as_deref(),
            Some("TOOL_RESPONSE_SPEAK_ONSET")
        );
        assert_eq!(tool_onset.response_source.as_deref(), Some("tool"));
        assert_eq!(tool_onset.text_delta, "现在是下午三点，");
        assert!(tool_onset.kv_compacted);
        assert_eq!(session.stepper().mode(), P1aCoreMode::Speaking);

        let tool_barge = session.step_chunk(&user_barge).unwrap();
        assert_eq!(tool_barge.state, P1aLiveState::BargeIn);
        assert_eq!(tool_barge.event.as_deref(), Some("YIELD_BARGE_IN"));
        assert!(tool_barge.flush_playback);
        assert!(tool_barge.kv_compacted);
        assert_eq!(session.stepper().mode(), P1aCoreMode::Listening);
        assert_eq!(session.turn_epoch(), ep0 + 1);
        assert!(session.text_history().has_tool_call("tc-barge-1"));
        assert!(session.text_history().validate_g1_integrity());

        // 2. Direct fallback speaking entry -> Speaking -> mid-sentence barge-in -> Listening + replay.
        let ep1 = session.turn_epoch();
        let direct_onset = session
            .speak_direct_for_suppressed_tool(ep1, "介绍一下 Rust 所有权")
            .unwrap()
            .expect("direct fallback onset");
        assert_eq!(direct_onset.state, P1aLiveState::Speaking);
        assert_eq!(direct_onset.event.as_deref(), Some("SPEAK_ONSET"));
        assert_eq!(direct_onset.response_source.as_deref(), Some("front_2b"));
        assert_eq!(direct_onset.text_delta, "直接回答的第一句，");
        assert!(direct_onset.kv_compacted);
        assert_eq!(session.stepper().mode(), P1aCoreMode::Speaking);

        let direct_barge = session.step_chunk(&user_barge).unwrap();
        assert_eq!(direct_barge.state, P1aLiveState::BargeIn);
        assert_eq!(direct_barge.event.as_deref(), Some("YIELD_BARGE_IN"));
        assert!(direct_barge.flush_playback);
        assert!(direct_barge.kv_compacted);
        assert_eq!(session.stepper().mode(), P1aCoreMode::Listening);
        assert_eq!(session.turn_epoch(), ep1 + 1);
        assert_eq!(session.runtime_stats().barge_in_total, 2);
        assert_eq!(session.runtime_stats().completed_turns, 2);
        assert_eq!(
            session.runtime_stats().session_state,
            P1aLiveState::Listening
        );
        // Interrupted direct fallback does not commit a half-cut Qa turn to history,
        // while still exposing its spoken_prefix and interrupted_source for L1 observability.
        assert_eq!(session.text_history().entries().len(), 1);
        assert_eq!(direct_barge.barge_in_interrupted_source, Some("model"));
        assert_eq!(
            direct_barge.barge_in_spoken_prefix.as_deref(),
            Some("直接回答的第一句，")
        );
    }

    #[test]
    fn model_turn_barge_in_truncates_long_spoken_prefix_safely_and_records_flushed_samples() {
        // 1. Safe UTF-8 truncation helper never splits multibyte Hanzi and appends ellipsis.
        let long_zh = "这是一段非常长而且会被用户中途打断的回复内容".repeat(10);
        let truncated = truncate_interrupted_spoken_prefix(&long_zh, 30);
        assert_eq!(truncated.chars().count(), 30);
        assert!(truncated.ends_with('…'));

        // 2. ModelTurn barge-in records non-zero flushed_samples + spoken_prefix + interrupted_source.
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 0.0,
            tau_barge: 0.5,
            barge_replay_chunks: 1,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.95,
                p_barge: 0.0,
            }, // SPEAK_ONSET with 1920 extra buffered samples
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.98,
            }, // YIELD_BARGE_IN!
        ];
        let mut step0 = ScriptedSpeakStep::chunk("这是被用户打断前已经说出的前半句，", 2, false);
        step0.extra_buffered_clause_samples = 1_920;
        let utt = ScriptedUtterance::from_steps([
            step0,
            ScriptedSpeakStep::chunk("后半句不会播到。", 2, true),
        ]);
        let front = InMemoryP1aFrontModel::new(signals, [utt]);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            13,
            0.4,
        )
        .unwrap();
        session.set_live_echo_guard_config(LiveEchoGuardConfig {
            enabled: false,
            ..LiveEchoGuardConfig::default()
        });

        let spk = voiced_16k_chunk(0.26, 300.0, 600.0, 0.2);
        let sil = silence_chunk();
        let _ = session.step_chunk(&spk).unwrap();
        let _ = session.step_chunk(&spk).unwrap();
        let onset = session.step_chunk(&sil).unwrap();
        assert_eq!(onset.event.as_deref(), Some("SPEAK_ONSET"));
        assert_eq!(onset.turn_epoch, 1);

        let barge = session.step_chunk(&spk).unwrap();
        assert_eq!(barge.event.as_deref(), Some("YIELD_BARGE_IN"));
        assert_eq!(barge.turn_epoch, 2);
        assert_eq!(barge.barge_in_flushed_samples, 1_920);
        assert_eq!(barge.barge_in_interrupted_source, Some("model"));
        assert_eq!(
            barge.barge_in_spoken_prefix.as_deref(),
            Some("这是被用户打断前已经说出的前半句，")
        );
        assert!(barge.turn_audio_ms >= 160);
    }

    #[test]
    fn live_session_malformed_tool_call_xml_emits_privacy_safe_interface_mismatch() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.95,
                p_barge: 0.0,
            },
        ];
        let utt = ScriptedUtterance::from_steps([ScriptedSpeakStep::tool_call(
            "<tool_call><function=secret_fn><parameter=token>SECRET_123</parameter></function>",
        )]);
        let front = InMemoryP1aFrontModel::new(signals, [utt]);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            17,
            0.4,
        )
        .unwrap();
        session.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });

        let spk = voiced_16k_chunk(0.25, 300.0, 600.0, 0.1);
        let sil = silence_chunk();
        let _ = session.step_chunk(&spk).unwrap();
        let _ = session.step_chunk(&spk).unwrap();
        let out = session.step_chunk(&sil).unwrap();
        assert_eq!(out.event.as_deref(), Some("TOOL_CALL_PARSE_ERROR"));
        assert!(out.tool_trigger.is_none());
        let mm = out
            .interface_mismatch
            .as_ref()
            .expect("interface_mismatch populated");
        assert_eq!(
            mm.mismatch_kind,
            InterfaceMismatchKind::ToolCallXmlParseError
        );
        assert_eq!(mm.detail_code, "missing_close_tag");
        assert!(!mm.detail_code.contains("SECRET_123"));
        assert!(!mm.detail_code.contains("secret_fn"));
    }
}
