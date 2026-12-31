//! Strongly-typed event ledger (`LedgerRecord<DuplexEvent>`), zero-copy bounded `MediaSlab`, and
//! unified [`LedgerProjection`] seam shared across `serve-p1a`, `harness_replay`, `daily_flywheel`
//! / CoEvo-RSI TIMR telemetry, and deterministic invariant tests.
//!
//! Pure Sans-I/O: zero `tokio`, zero `Instant`, zero `Mutex`, zero file/network I/O.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    acoustic_frontend::{AcousticTrace, PlaybackGainDirective},
    error::{DuplexError, Result},
    harness_replay::ReplayTurnRecord,
    live_history::LiveHistoryEntry,
    live_session::{LiveP1aChunkOutput, LiveUserTranscript},
    p1a_event_log::{InterfaceMismatchKind, TimrBucket},
    p1a_protocol::{AsyncTaskStatus, ToolExecMode, ToolSideEffect},
    p1a_stepper::{KvCompactionStats, KvRebuildMode, SLOW_CHUNK_THRESHOLD_MS},
    protocol::AUDIO_OUT_SAMPLE_RATE,
    tool_router::ToolRoutingMode,
};

/// Monotonic sequence number inside a [`LedgerRecord`] stream.
pub type LedgerSeq = u64;

/// Lightweight handle referencing an out-of-band binary/vector payload stored in [`MediaSlab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MediaRef {
    pub id: u64,
    pub kind: MediaKind,
    pub len: usize,
}

/// Kind of out-of-band payload stored in [`MediaSlab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaKind {
    UserPcm16k,
    AsstPcm24k,
    AsstPcm24kI16,
    OnsetHiddenF32,
}

#[derive(Clone, Debug)]
enum MediaPayload {
    F32(Vec<f32>),
    I16(Vec<i16>),
}

impl MediaPayload {
    fn byte_len(&self) -> usize {
        match self {
            Self::F32(v) => v.len().saturating_mul(std::mem::size_of::<f32>()),
            Self::I16(v) => v.len().saturating_mul(std::mem::size_of::<i16>()),
        }
    }
}

/// Bounded in-memory media slab keeping large PCM and 2048-dim `onset_h_t` payloads out of
/// [`LedgerRecord`] so hot-path records remain compact and zero-clone.
#[derive(Clone, Debug)]
pub struct MediaSlab {
    next_id: u64,
    max_bytes: usize,
    total_bytes: usize,
    entries: BTreeMap<u64, (MediaKind, MediaPayload)>,
}

impl Default for MediaSlab {
    fn default() -> Self {
        Self::with_max_bytes(16 * 1024 * 1024)
    }
}

impl MediaSlab {
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            next_id: 1,
            max_bytes: max_bytes.max(4096),
            total_bytes: 0,
            entries: BTreeMap::new(),
        }
    }

    fn insert_payload(&mut self, kind: MediaKind, payload: MediaPayload, len: usize) -> MediaRef {
        let bytes = payload.byte_len();
        while self.total_bytes.saturating_add(bytes) > self.max_bytes
            && let Some((&oldest_id, _)) = self.entries.iter().next()
        {
            if let Some((_, evicted)) = self.entries.remove(&oldest_id) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.byte_len());
            }
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.insert(id, (kind, payload));
        MediaRef { id, kind, len }
    }

    pub fn insert_f32(&mut self, kind: MediaKind, data: Vec<f32>) -> MediaRef {
        let len = data.len();
        self.insert_payload(kind, MediaPayload::F32(data), len)
    }

    pub fn insert_i16(&mut self, kind: MediaKind, data: Vec<i16>) -> MediaRef {
        let len = data.len();
        self.insert_payload(kind, MediaPayload::I16(data), len)
    }

    pub fn get_f32(&self, mref: MediaRef) -> Option<&[f32]> {
        match self.entries.get(&mref.id) {
            Some((k, MediaPayload::F32(v))) if *k == mref.kind => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn get_i16(&self, mref: MediaRef) -> Option<&[i16]> {
        match self.entries.get(&mref.id) {
            Some((k, MediaPayload::I16(v))) if *k == mref.kind => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn remove(&mut self, mref: MediaRef) {
        if let Some((_, removed)) = self.entries.remove(&mref.id) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.byte_len());
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Immutable strongly-typed audit record emitted by [`crate::turn_core::TurnStateCore`] and
/// parsed back from `events.jsonl` by [`parse_flywheel_jsonl_to_records`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LedgerRecord<E = DuplexEvent> {
    pub seq: LedgerSeq,
    pub ws_epoch: u64,
    pub mono_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub utc_ts: Option<String>,
    pub turn_id: u64,
    pub turn_epoch: u64,
    pub event: E,
    #[serde(skip)]
    pub media: Option<MediaRef>,
}

impl LedgerRecord<DuplexEvent> {
    pub fn new(
        seq: LedgerSeq,
        ws_epoch: u64,
        mono_ms: u64,
        turn_id: u64,
        turn_epoch: u64,
        event: DuplexEvent,
    ) -> Self {
        Self {
            seq,
            ws_epoch,
            mono_ms,
            utc_ts: None,
            turn_id,
            turn_epoch,
            event,
            media: None,
        }
    }

    pub fn with_media(mut self, media: Option<MediaRef>) -> Self {
        self.media = media;
        self
    }

    /// Serializes into the exact backward-compatible `events.jsonl` envelope consumed by
    /// `experiments/lfm3_duplex/rsi/daily_flywheel.py` and `harness_replay`:
    /// `{"ts": "<utc_iso8601>", "ws_epoch": <u64>, "event": "<snake_case>", "data": {...}}`.
    pub fn to_flywheel_envelope(&self, fallback_ts: &str) -> Value {
        let ts = self.utc_ts.as_deref().unwrap_or(fallback_ts);
        json!({
            "ts": ts,
            "ws_epoch": self.ws_epoch,
            "event": self.event.event_name(),
            "data": self.event.to_flywheel_data(),
        })
    }
}

/// Resolution outcome for a `Side-effect gate` `Mutating` tool confirmation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmationOutcome {
    Approved,
    Rejected,
    TimedOut,
    StaleEpoch,
    AlreadyConsumed,
    NotFound,
}

/// Compact serializable KV compaction telemetry matching `events.jsonl` `kv_compacted` schema.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KvCompactionMeta {
    pub rebuild_mode: StringCopyMode,
    pub prefill_tokens: usize,
    pub rebuild_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restore_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reprime_ms: Option<f64>,
}

/// Serializable mirror of [`KvRebuildMode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StringCopyMode {
    Incremental,
    PrefixRebuild,
    CheckpointRestore,
    Full,
}

impl StringCopyMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Incremental => "incremental",
            Self::PrefixRebuild => "prefix_rebuild",
            Self::CheckpointRestore => "checkpoint_restore",
            Self::Full => "full",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "incremental" => Some(Self::Incremental),
            "prefix_rebuild" => Some(Self::PrefixRebuild),
            "checkpoint_restore" => Some(Self::CheckpointRestore),
            "full" => Some(Self::Full),
            _ => None,
        }
    }
}

impl From<KvRebuildMode> for StringCopyMode {
    fn from(mode: KvRebuildMode) -> Self {
        match mode {
            KvRebuildMode::Incremental => Self::Incremental,
            KvRebuildMode::PrefixRebuild => Self::PrefixRebuild,
            KvRebuildMode::CheckpointRestore => Self::CheckpointRestore,
            KvRebuildMode::Full => Self::Full,
        }
    }
}

impl From<KvCompactionStats> for KvCompactionMeta {
    fn from(stats: KvCompactionStats) -> Self {
        Self {
            rebuild_mode: stats.rebuild_mode.into(),
            prefill_tokens: stats.prefill_tokens,
            rebuild_ms: stats.rebuild_ms,
            restore_ms: stats.restore_ms,
            prefill_ms: stats.prefill_ms,
            snapshot_ms: stats.snapshot_ms,
            reprime_ms: stats.reprime_ms,
        }
    }
}

/// Strongly-typed full-duplex domain event spanning `serve-p1a`, `harness_replay`, `daily_flywheel`
/// (including PR #154 `uplink_dropped_chunks` and 5 CoEvo-RSI TIMR `interface_mismatch` kinds),
/// and deterministic state-machine verification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", content = "data", rename_all = "snake_case")]
pub enum DuplexEvent {
    SessionConnected {
        speak_mode: String,
        live_mic_conditioner: bool,
        audio_temperature: f32,
        tau_speak: f32,
        tau_bc: f32,
        tau_barge: f32,
    },
    SessionReset {
        turn_epoch: u64,
    },
    ConfigUpdated {
        audio_temperature: f32,
    },
    SessionDisconnected {
        reason: String,
    },
    HarnessReloaded {
        harness_fingerprint: String,
        harness_name: String,
        harness_schema_version: u32,
        harness_profile: Option<String>,
        harness_reload_count: u64,
        prefix_revision: u64,
        backchannel_clip_count: usize,
        tool_filler_count: usize,
        thinking_filler_count: usize,
    },
    HarnessReloadRejected {
        status: String,
        active_connections: Option<usize>,
        error: String,
    },
    SpeakOnset {
        chunk_index: u64,
        turn_id: u64,
        turn_epoch: u64,
        response_source: String,
        onset_event: String,
        p_spk: f32,
        rms_db: f32,
        snr_db: f32,
        ttfa_first_audio_ms: Option<f64>,
    },
    ClauseEmitted {
        chunk_index: u64,
        turn_id: u64,
        turn_epoch: u64,
        response_source: String,
        clause_index: usize,
        chars: usize,
        audio_ms: u64,
        clause_frames: usize,
        clause_total_audio_ms: u64,
        hit_max_frames: bool,
        tts_gen_ms: f64,
        pause_after_ms: usize,
        text: String,
        normalized_text: String,
    },
    SpeakDone {
        chunk_index: u64,
        turn_id: u64,
        turn_epoch: u64,
        response_source: String,
        reason: String,
        clauses: usize,
        total_audio_ms: u64,
        audio_file: Option<String>,
    },
    BackchannelEmitted {
        chunk_index: u64,
        turn_id: u64,
        turn_epoch: u64,
        p_bc: f32,
        text: String,
    },
    BargeInYielded {
        chunk_index: u64,
        turn_id: u64,
        turn_epoch: u64,
        response_source: String,
        clause_index: usize,
        flushed_samples: usize,
        turn_audio_ms: u64,
        interrupted_source: String,
        spoken_prefix: String,
        p_barge: f32,
        rms_db: f32,
        snr_db: f32,
        echo_resid_rms_db: f32,
        echo_corr: f32,
        flush_playback: bool,
        audio_file: Option<String>,
    },
    EchoSuppressed {
        chunk_index: u64,
        turn_id: u64,
        turn_epoch: u64,
        clause_index: usize,
        p_barge: f32,
        rms_db: f32,
        echo_resid_rms_db: f32,
        echo_corr: f32,
    },
    /// Soft-Duck / Resume / RestoreUnity playback gain audit event (Defense Line 2).
    SoftDuckTransition {
        chunk_index: u64,
        turn_id: u64,
        turn_epoch: u64,
        event_kind: String,
        directive: PlaybackGainDirective,
        trace: AcousticTrace,
    },
    IdleLeadReset {
        chunk_index: u64,
        rms_db: f32,
    },
    ListenGuardrailReset {
        chunk_index: u64,
        rms_db: f32,
        kv_compaction: Option<KvCompactionMeta>,
    },
    KvCompacted {
        chunk_index: Option<u64>,
        turn_id: u64,
        trigger: String,
        kv_compaction: Option<KvCompactionMeta>,
    },
    UserAsrCompleted {
        turn_id: u64,
        turn_epoch: u64,
        text: String,
        asr_ms: f64,
        prepare_audio_ms: f64,
        prefill_ms: f64,
        decode_ms: f64,
        decode_steps: usize,
        audio_ms: u64,
        mean_rms_db: Option<f32>,
        interrupted: bool,
        skipped: bool,
        audio_file: Option<String>,
    },
    UnifiedRouteResolved {
        turn_id: u64,
        turn_epoch: u64,
        chunk_index: u64,
        user_text: String,
        asr_ms: f64,
        raw_choice: String,
        resolved_route: String,
        context_state: Option<String>,
        selected_tool: Option<String>,
        escalate_foreground: bool,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
        router_latency_ms: f64,
        fallback_reason: Option<String>,
        h_t_dim: usize,
        h_t_l2_norm: f64,
    },
    ToolRouteEvaluated {
        call_id: String,
        routing_mode: String,
        candidate_tool: String,
        selected_tool: Option<String>,
        raw_choice: String,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
        latency_ms: f64,
        fallback_reason: Option<String>,
        user_text: String,
    },
    FillerEmitted {
        turn_id: u64,
        turn_epoch: u64,
        filler_kind: String,
        phrase_index: usize,
        phrase_text: String,
        context_state: String,
    },
    ToolCallSuppressed {
        call_id: String,
        tool_name: String,
        turn_epoch: u64,
        reason: String,
        user_text: String,
    },
    ToolCallAwaitingConfirmation {
        call_id: String,
        tool_name: String,
        mode: ToolExecMode,
        side_effect: ToolSideEffect,
        turn_epoch: u64,
        summary: String,
    },
    ConfirmToolReceived {
        call_id: String,
        approved: bool,
    },
    ToolConfirmationResolved {
        call_id: String,
        tool_name: String,
        turn_epoch: u64,
        outcome: ConfirmationOutcome,
    },
    ToolCallRunning {
        call_id: String,
        tool_name: String,
        turn_epoch: u64,
    },
    ToolCallCompleted {
        call_id: String,
        tool_name: String,
        turn_id: u64,
        turn_epoch: u64,
        elapsed_ms: u64,
        filler_sent: bool,
    },
    ToolCallCancelled {
        call_id: String,
        tool_name: String,
        turn_epoch: u64,
        reason: String,
    },
    CancelTaskRequested {
        task_id: String,
    },
    BackgroundTaskSubmitted {
        call_id: String,
        task_id: String,
        tool_name: String,
        turn_epoch: u64,
    },
    /// Tier 1 → Tier 2A/2B lossless in-place promotion preserving `JobId` (`ADR-0025`).
    JobPromoted {
        job_id: String,
        turn_id: u64,
        from_turn_epoch: u64,
        from_tier: String,
        to_tier: String,
        reason: String,
        preserved_observations: usize,
        preserved_artifacts: usize,
    },
    BackgroundTaskSettled {
        task_id: String,
        tool_name: Option<String>,
        status: AsyncTaskStatus,
        elapsed_ms: u64,
    },
    BackgroundAnnouncementSpeak {
        chunk_index: u64,
        turn_id: u64,
        turn_epoch: u64,
        task_id: Option<String>,
        idle_ms: Option<u64>,
        event: Option<String>,
        text_delta: String,
    },
    ExternalSpeakCancelled {
        turn_epoch: u64,
        source: String,
        spoken_prefix: String,
        reason: String,
    },
    EscalationThinkingFiller {
        turn_id: u64,
        turn_epoch: u64,
        context_state: String,
        just_barged_in: bool,
        phrase_index: usize,
        phrase_text: String,
        elapsed_ms: u64,
    },
    EscalationFallbackLocal {
        turn_id: u64,
        turn_epoch: u64,
        context_state: String,
        model: String,
        reason: String,
        elapsed_ms: u64,
        filler_sent: bool,
        user_text: String,
    },
    EscalationSpeakOnset {
        turn_id: u64,
        turn_epoch: u64,
        context_state: String,
        model: String,
        first_clause_ms: u64,
        filler_sent: bool,
        first_clause: String,
        user_text: String,
    },
    EscalationStreamErrorAfterOnset {
        turn_id: u64,
        turn_epoch: u64,
        context_state: String,
        error: String,
        pushed_clauses: usize,
    },
    EscalationTotalTimeout {
        turn_id: u64,
        turn_epoch: u64,
        context_state: String,
        elapsed_ms: u64,
        pushed_clauses: usize,
    },
    EscalationStreamDone {
        turn_id: u64,
        turn_epoch: u64,
        context_state: String,
        model: String,
        elapsed_ms: u64,
        clauses: usize,
        total_chars: usize,
        truncated_at_limit: bool,
        cancelled: bool,
    },
    SessionSummaryUpdated {
        summary_epoch: u64,
        up_to_seq: u64,
        evicted_count: usize,
        pending_tokens: usize,
        summary_chars: usize,
    },
    SessionSummaryFailed {
        summary_epoch: u64,
        error: String,
    },
    /// PR #154 explicit client uplink backpressure telemetry (`events.jsonl` event `"uplink_dropped_chunks"`).
    UplinkDroppedChunks {
        turn_id: u64,
        turn_epoch: u64,
        dropped_chunks: u64,
        session_dropped_chunks_total: u64,
        in_flight_chunks: Option<u32>,
        client_ts_ms: Option<u64>,
    },
    /// PR #154 privacy-safe CoEvo-RSI TIMR telemetry (`events.jsonl` event `"interface_mismatch"`).
    InterfaceMismatch {
        turn_id: u64,
        turn_epoch: u64,
        mismatch_kind: InterfaceMismatchKind,
        detail_code: String,
    },
    /// Lightweight observability audit event emitted when a single 160 ms chunk step exceeds
    /// `SLOW_CHUNK_THRESHOLD_MS` (`160.0 ms`), recording available sub-stage timings.
    SlowChunk {
        chunk_index: u64,
        turn_id: u64,
        turn_epoch: u64,
        mode: String,
        step_ms: f64,
        encode_ms: Option<f64>,
        lm_ms: Option<f64>,
        kv_ms: Option<f64>,
        event: Option<String>,
    },
    /// Forward-compatible catch-all for unrecognized historical/future `events.jsonl` rows.
    Custom {
        event: String,
        data: Value,
    },
}

impl DuplexEvent {
    /// Canonical `events.jsonl` `"event"` string (100% compatible with `daily_flywheel.py`).
    pub fn event_name(&self) -> &str {
        match self {
            Self::SessionConnected { .. } => "connected",
            Self::SessionReset { .. } => "session_reset",
            Self::ConfigUpdated { .. } => "config_updated",
            Self::SessionDisconnected { .. } => "disconnected",
            Self::HarnessReloaded { .. } => "harness_reloaded",
            Self::HarnessReloadRejected { .. } => "harness_reload_rejected",
            Self::SpeakOnset { .. } => "speak_onset",
            Self::ClauseEmitted { .. } => "clause_emit",
            Self::SpeakDone { .. } => "speak_done",
            Self::BackchannelEmitted { .. } => "backchannel",
            Self::BargeInYielded { .. } => "barge_in",
            Self::EchoSuppressed { .. } => "echo_suppressed",
            Self::SoftDuckTransition { .. } => "soft_duck_transition",
            Self::IdleLeadReset { .. } => "idle_lead_reset",
            Self::ListenGuardrailReset { .. } => "listen_guardrail_reset",
            Self::KvCompacted { .. } => "kv_compacted",
            Self::UserAsrCompleted { .. } => "user_asr",
            Self::UnifiedRouteResolved { .. } => "unified_route_trace",
            Self::ToolRouteEvaluated { .. } => "tool_router_decision",
            Self::FillerEmitted { .. } => "filler_emit",
            Self::ToolCallSuppressed { .. } => "tool_call_suppressed",
            Self::ToolCallAwaitingConfirmation { .. } => "tool_call_awaiting_confirmation",
            Self::ConfirmToolReceived { .. } => "confirm_tool",
            Self::ToolConfirmationResolved { .. } => "tool_confirmation_resolved",
            Self::ToolCallRunning { .. } => "tool_call_running",
            Self::ToolCallCompleted { .. } => "tool_call_completed",
            Self::ToolCallCancelled { .. } => "tool_call_cancelled",
            Self::CancelTaskRequested { .. } => "cancel_task",
            Self::BackgroundTaskSubmitted { .. } => "background_task_submitted",
            Self::JobPromoted { .. } => "job_promoted",
            Self::BackgroundTaskSettled { .. } => "background_task_settled",
            Self::BackgroundAnnouncementSpeak { .. } => "background_announcement_speak",
            Self::ExternalSpeakCancelled { .. } => "external_speak_cancelled",
            Self::EscalationThinkingFiller { .. } => "escalation_thinking_filler",
            Self::EscalationFallbackLocal { .. } => "escalation_fallback_local",
            Self::EscalationSpeakOnset { .. } => "escalation_speak_onset",
            Self::EscalationStreamErrorAfterOnset { .. } => "escalation_stream_error_after_onset",
            Self::EscalationTotalTimeout { .. } => "escalation_total_timeout",
            Self::EscalationStreamDone { .. } => "escalation_stream_done",
            Self::SessionSummaryUpdated { .. } => "session_summary_updated",
            Self::SessionSummaryFailed { .. } => "session_summary_failed",
            Self::UplinkDroppedChunks { .. } => "uplink_dropped_chunks",
            Self::InterfaceMismatch { .. } => "interface_mismatch",
            Self::SlowChunk { .. } => "slow_chunk",
            Self::Custom { event, .. } => event.as_str(),
        }
    }

    /// Canonical `events.jsonl` `"data"` JSON payload preserving exact wire compatibility with
    /// `daily_flywheel.py`, `harness_replay`, and existing tests.
    pub fn to_flywheel_data(&self) -> Value {
        match self {
            Self::SessionConnected {
                speak_mode,
                live_mic_conditioner,
                audio_temperature,
                tau_speak,
                tau_bc,
                tau_barge,
            } => json!({
                "speak_mode": speak_mode,
                "live_mic_conditioner": live_mic_conditioner,
                "audio_temperature": audio_temperature,
                "tau_speak": tau_speak,
                "tau_bc": tau_bc,
                "tau_barge": tau_barge,
            }),
            Self::SessionReset { turn_epoch } => json!({ "turn_epoch": turn_epoch }),
            Self::ConfigUpdated { audio_temperature } => {
                json!({ "audio_temperature": audio_temperature })
            }
            Self::SessionDisconnected { reason } => json!({ "reason": reason }),
            Self::HarnessReloaded {
                harness_fingerprint,
                harness_name,
                harness_schema_version,
                harness_profile,
                harness_reload_count,
                prefix_revision,
                backchannel_clip_count,
                tool_filler_count,
                thinking_filler_count,
            } => json!({
                "harness_fingerprint": harness_fingerprint,
                "harness_name": harness_name,
                "harness_schema_version": harness_schema_version,
                "harness_profile": harness_profile,
                "harness_reload_count": harness_reload_count,
                "prefix_revision": prefix_revision,
                "backchannel_clip_count": backchannel_clip_count,
                "tool_filler_count": tool_filler_count,
                "thinking_filler_count": thinking_filler_count,
            }),
            Self::HarnessReloadRejected {
                status,
                active_connections,
                error,
            } => {
                let mut v = json!({ "status": status, "error": error });
                if let Some(active) = active_connections {
                    v["active_connections"] = json!(active);
                }
                v
            }
            Self::SpeakOnset {
                chunk_index,
                turn_id,
                turn_epoch,
                response_source,
                onset_event,
                p_spk,
                rms_db,
                snr_db,
                ttfa_first_audio_ms,
            } => json!({
                "chunk_index": chunk_index,
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "response_source": response_source,
                "onset_event": onset_event,
                "p_spk": p_spk,
                "rms_db": rms_db,
                "snr_db": snr_db,
                "ttfa_first_audio_ms": ttfa_first_audio_ms,
            }),
            Self::ClauseEmitted {
                chunk_index,
                turn_id,
                turn_epoch,
                response_source,
                clause_index,
                chars,
                audio_ms,
                clause_frames,
                clause_total_audio_ms,
                hit_max_frames,
                tts_gen_ms,
                pause_after_ms,
                text,
                normalized_text,
            } => json!({
                "chunk_index": chunk_index,
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "response_source": response_source,
                "clause_index": clause_index,
                "chars": chars,
                "audio_ms": audio_ms,
                "clause_frames": clause_frames,
                "clause_total_audio_ms": clause_total_audio_ms,
                "hit_max_frames": hit_max_frames,
                "tts_gen_ms": tts_gen_ms,
                "pause_after_ms": pause_after_ms,
                "text": text,
                "normalized_text": normalized_text,
            }),
            Self::SpeakDone {
                chunk_index,
                turn_id,
                turn_epoch,
                response_source,
                reason,
                clauses,
                total_audio_ms,
                audio_file,
            } => {
                let mut payload = json!({
                    "chunk_index": chunk_index,
                    "turn_id": turn_id,
                    "turn_epoch": turn_epoch,
                    "response_source": response_source,
                    "reason": reason,
                    "clauses": clauses,
                    "total_audio_ms": total_audio_ms,
                });
                if let Some(af) = audio_file {
                    payload["audio_file"] = json!(af);
                }
                payload
            }
            Self::BackchannelEmitted {
                chunk_index,
                turn_id,
                turn_epoch,
                p_bc,
                text,
            } => json!({
                "chunk_index": chunk_index,
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "p_bc": p_bc,
                "text": text,
            }),
            Self::BargeInYielded {
                chunk_index,
                turn_id,
                turn_epoch,
                response_source,
                clause_index,
                flushed_samples,
                turn_audio_ms,
                interrupted_source,
                spoken_prefix,
                p_barge,
                rms_db,
                snr_db,
                echo_resid_rms_db,
                echo_corr,
                flush_playback,
                audio_file,
            } => {
                let mut payload = json!({
                    "chunk_index": chunk_index,
                    "turn_id": turn_id,
                    "turn_epoch": turn_epoch,
                    "response_source": response_source,
                    "clause_index": clause_index,
                    "flushed_samples": flushed_samples,
                    "turn_audio_ms": turn_audio_ms,
                    "interrupted_source": interrupted_source,
                    "spoken_prefix": spoken_prefix,
                    "p_barge": p_barge,
                    "rms_db": rms_db,
                    "snr_db": snr_db,
                    "echo_resid_rms_db": echo_resid_rms_db,
                    "echo_corr": echo_corr,
                    "flush_playback": flush_playback,
                });
                if let Some(af) = audio_file {
                    payload["audio_file"] = json!(af);
                }
                payload
            }
            Self::EchoSuppressed {
                chunk_index,
                turn_id,
                turn_epoch,
                clause_index,
                p_barge,
                rms_db,
                echo_resid_rms_db,
                echo_corr,
            } => json!({
                "chunk_index": chunk_index,
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "clause_index": clause_index,
                "p_barge": p_barge,
                "rms_db": rms_db,
                "echo_resid_rms_db": echo_resid_rms_db,
                "echo_corr": echo_corr,
            }),
            Self::SoftDuckTransition {
                chunk_index,
                turn_id,
                turn_epoch,
                event_kind,
                directive,
                trace,
            } => json!({
                "chunk_index": chunk_index,
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "event_kind": event_kind,
                "directive": directive,
                "acoustic_trace": trace,
            }),
            Self::IdleLeadReset {
                chunk_index,
                rms_db,
            } => json!({ "chunk_index": chunk_index, "rms_db": rms_db }),
            Self::ListenGuardrailReset {
                chunk_index,
                rms_db,
                kv_compaction,
            } => {
                let mut payload = json!({ "chunk_index": chunk_index, "rms_db": rms_db });
                if let Some(stats) = kv_compaction {
                    payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
                    payload["prefill_tokens"] = json!(stats.prefill_tokens);
                    payload["rebuild_ms"] = json!(stats.rebuild_ms);
                    if let Some(v) = stats.restore_ms {
                        payload["restore_ms"] = json!(v);
                    }
                    if let Some(v) = stats.prefill_ms {
                        payload["prefill_ms"] = json!(v);
                    }
                    if let Some(v) = stats.snapshot_ms {
                        payload["snapshot_ms"] = json!(v);
                    }
                    if let Some(v) = stats.reprime_ms {
                        payload["reprime_ms"] = json!(v);
                    }
                }
                payload
            }
            Self::KvCompacted {
                chunk_index,
                turn_id,
                trigger,
                kv_compaction,
            } => {
                let mut payload = match chunk_index {
                    Some(ci) => json!({
                        "chunk_index": ci,
                        "turn_id": turn_id,
                        "trigger": trigger,
                    }),
                    None => json!({
                        "turn_id": turn_id,
                        "trigger": trigger,
                    }),
                };
                if let Some(stats) = kv_compaction {
                    payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
                    payload["prefill_tokens"] = json!(stats.prefill_tokens);
                    payload["rebuild_ms"] = json!(stats.rebuild_ms);
                    if let Some(v) = stats.restore_ms {
                        payload["restore_ms"] = json!(v);
                    }
                    if let Some(v) = stats.prefill_ms {
                        payload["prefill_ms"] = json!(v);
                    }
                    if let Some(v) = stats.snapshot_ms {
                        payload["snapshot_ms"] = json!(v);
                    }
                    if let Some(v) = stats.reprime_ms {
                        payload["reprime_ms"] = json!(v);
                    }
                }
                payload
            }
            Self::UserAsrCompleted {
                turn_id,
                turn_epoch,
                text,
                asr_ms,
                prepare_audio_ms,
                prefill_ms,
                decode_ms,
                decode_steps,
                audio_ms,
                mean_rms_db,
                interrupted,
                skipped,
                audio_file,
            } => {
                let mut payload = json!({
                    "turn_id": turn_id,
                    "turn_epoch": turn_epoch,
                    "asr_ms": asr_ms,
                    "prepare_audio_ms": prepare_audio_ms,
                    "prefill_ms": prefill_ms,
                    "decode_ms": decode_ms,
                    "decode_steps": decode_steps,
                    "audio_ms": audio_ms,
                    "interrupted": interrupted,
                    "skipped": skipped,
                    "text": text,
                });
                if let Some(rms) = mean_rms_db {
                    payload["mean_rms_db"] = json!(rms);
                }
                if let Some(af) = audio_file {
                    payload["audio_file"] = json!(af);
                }
                payload
            }
            Self::UnifiedRouteResolved {
                turn_id,
                turn_epoch,
                chunk_index,
                user_text,
                asr_ms,
                raw_choice,
                resolved_route,
                context_state,
                selected_tool,
                escalate_foreground,
                confidence,
                probabilities,
                router_latency_ms,
                fallback_reason,
                h_t_dim,
                h_t_l2_norm,
            } => {
                let mut payload = json!({
                    "turn_id": turn_id,
                    "turn_epoch": turn_epoch,
                    "chunk_index": chunk_index,
                    "user_text": user_text,
                    "asr_ms": asr_ms,
                    "raw_choice": raw_choice,
                    "resolved_route": resolved_route,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "router_latency_ms": router_latency_ms,
                    "h_t_dim": h_t_dim,
                    "h_t_l2_norm": h_t_l2_norm,
                });
                if let Some(ctx) = context_state {
                    payload["context_state"] = json!(ctx);
                    payload["selected_tool"] = json!(selected_tool);
                    payload["escalate_foreground"] = json!(escalate_foreground);
                    payload["fallback_reason"] = json!(fallback_reason);
                }
                payload
            }
            Self::ToolRouteEvaluated {
                call_id,
                routing_mode,
                candidate_tool,
                selected_tool,
                raw_choice,
                confidence,
                probabilities,
                latency_ms,
                fallback_reason,
                user_text,
            } => json!({
                "call_id": call_id,
                "routing_mode": routing_mode,
                "candidate_tool": candidate_tool,
                "selected_tool": selected_tool,
                "raw_choice": raw_choice,
                "confidence": confidence,
                "probabilities": probabilities,
                "latency_ms": latency_ms,
                "fallback_reason": fallback_reason,
                "user_text": user_text,
            }),
            Self::FillerEmitted {
                turn_id,
                turn_epoch,
                filler_kind,
                phrase_index,
                phrase_text,
                context_state,
            } => json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "filler_kind": filler_kind,
                "phrase_index": phrase_index,
                "phrase_text": phrase_text,
                "context_state": context_state,
            }),
            Self::ToolCallSuppressed {
                call_id,
                tool_name,
                turn_epoch,
                reason,
                user_text,
            } => json!({
                "call_id": call_id,
                "tool_name": tool_name,
                "turn_epoch": turn_epoch,
                "reason": reason,
                "user_text": user_text,
            }),
            Self::ToolCallAwaitingConfirmation {
                call_id,
                tool_name,
                turn_epoch,
                summary,
                ..
            } => json!({
                "call_id": call_id,
                "tool_name": tool_name,
                "turn_epoch": turn_epoch,
                "summary": summary,
            }),
            Self::ConfirmToolReceived { call_id, approved } => json!({
                "call_id": call_id,
                "approved": approved,
            }),
            Self::ToolConfirmationResolved {
                call_id,
                tool_name,
                turn_epoch,
                outcome,
            } => json!({
                "call_id": call_id,
                "tool_name": tool_name,
                "turn_epoch": turn_epoch,
                "outcome": outcome,
            }),
            Self::ToolCallRunning {
                call_id,
                tool_name,
                turn_epoch,
            } => json!({
                "call_id": call_id,
                "tool_name": tool_name,
                "turn_epoch": turn_epoch,
            }),
            Self::ToolCallCompleted {
                call_id,
                tool_name,
                turn_id,
                turn_epoch,
                elapsed_ms,
                filler_sent,
            } => json!({
                "call_id": call_id,
                "tool_name": tool_name,
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "elapsed_ms": elapsed_ms,
                "filler_sent": filler_sent,
            }),
            Self::ToolCallCancelled {
                call_id,
                tool_name,
                turn_epoch,
                reason,
            } => json!({
                "call_id": call_id,
                "tool_name": tool_name,
                "turn_epoch": turn_epoch,
                "reason": reason,
            }),
            Self::CancelTaskRequested { task_id } => json!({ "task_id": task_id }),
            Self::BackgroundTaskSubmitted {
                call_id,
                task_id,
                tool_name,
                turn_epoch,
            } => json!({
                "call_id": call_id,
                "task_id": task_id,
                "tool_name": tool_name,
                "turn_epoch": turn_epoch,
            }),
            Self::JobPromoted {
                job_id,
                turn_id,
                from_turn_epoch,
                from_tier,
                to_tier,
                reason,
                preserved_observations,
                preserved_artifacts,
            } => json!({
                "job_id": job_id,
                "turn_id": turn_id,
                "from_turn_epoch": from_turn_epoch,
                "from_tier": from_tier,
                "to_tier": to_tier,
                "reason": reason,
                "preserved_observations": preserved_observations,
                "preserved_artifacts": preserved_artifacts,
            }),
            Self::BackgroundTaskSettled {
                task_id,
                tool_name,
                status,
                elapsed_ms,
            } => json!({
                "task_id": task_id,
                "tool_name": tool_name,
                "status": status,
                "elapsed_ms": elapsed_ms,
            }),
            Self::BackgroundAnnouncementSpeak {
                chunk_index,
                turn_id,
                turn_epoch,
                task_id,
                idle_ms,
                event,
                text_delta,
            } => {
                let mut payload = json!({
                    "chunk_index": chunk_index,
                    "turn_id": turn_id,
                    "turn_epoch": turn_epoch,
                    "event": event,
                    "text_delta": text_delta,
                });
                if let Some(tid) = task_id {
                    payload["task_id"] = json!(tid);
                }
                if let Some(idle) = idle_ms {
                    payload["idle_ms"] = json!(idle);
                }
                payload
            }
            Self::ExternalSpeakCancelled {
                turn_epoch,
                source,
                spoken_prefix,
                reason,
            } => json!({
                "turn_epoch": turn_epoch,
                "source": source,
                "spoken_prefix": spoken_prefix,
                "reason": reason,
            }),
            Self::EscalationThinkingFiller {
                turn_id,
                turn_epoch,
                context_state,
                just_barged_in,
                phrase_index,
                phrase_text,
                elapsed_ms,
            } => json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "context_state": context_state,
                "just_barged_in": just_barged_in,
                "phrase_index": phrase_index,
                "phrase_text": phrase_text,
                "elapsed_ms": elapsed_ms,
            }),
            Self::EscalationFallbackLocal {
                turn_id,
                turn_epoch,
                context_state,
                model,
                reason,
                elapsed_ms,
                filler_sent,
                user_text,
            } => json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "context_state": context_state,
                "model": model,
                "reason": reason,
                "elapsed_ms": elapsed_ms,
                "filler_sent": filler_sent,
                "user_text": user_text,
            }),
            Self::EscalationSpeakOnset {
                turn_id,
                turn_epoch,
                context_state,
                model,
                first_clause_ms,
                filler_sent,
                first_clause,
                user_text,
            } => json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "context_state": context_state,
                "model": model,
                "first_clause_ms": first_clause_ms,
                "filler_sent": filler_sent,
                "first_clause": first_clause,
                "user_text": user_text,
            }),
            Self::EscalationStreamErrorAfterOnset {
                turn_id,
                turn_epoch,
                context_state,
                error,
                pushed_clauses,
            } => json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "context_state": context_state,
                "error": error,
                "pushed_clauses": pushed_clauses,
            }),
            Self::EscalationTotalTimeout {
                turn_id,
                turn_epoch,
                context_state,
                elapsed_ms,
                pushed_clauses,
            } => json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "context_state": context_state,
                "elapsed_ms": elapsed_ms,
                "pushed_clauses": pushed_clauses,
            }),
            Self::EscalationStreamDone {
                turn_id,
                turn_epoch,
                context_state,
                model,
                elapsed_ms,
                clauses,
                total_chars,
                truncated_at_limit,
                cancelled,
            } => json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "context_state": context_state,
                "model": model,
                "elapsed_ms": elapsed_ms,
                "clauses": clauses,
                "total_chars": total_chars,
                "truncated_at_limit": truncated_at_limit,
                "cancelled": cancelled,
            }),
            Self::SessionSummaryUpdated {
                summary_epoch,
                up_to_seq,
                evicted_count,
                pending_tokens,
                summary_chars,
            } => json!({
                "summary_epoch": summary_epoch,
                "up_to_seq": up_to_seq,
                "evicted_count": evicted_count,
                "pending_tokens": pending_tokens,
                "summary_chars": summary_chars,
            }),
            Self::SessionSummaryFailed {
                summary_epoch,
                error,
            } => json!({
                "summary_epoch": summary_epoch,
                "error": error,
            }),
            Self::UplinkDroppedChunks {
                turn_id,
                turn_epoch,
                dropped_chunks,
                session_dropped_chunks_total,
                in_flight_chunks,
                client_ts_ms,
            } => {
                let mut payload = json!({
                    "turn_id": turn_id,
                    "turn_epoch": turn_epoch,
                    "dropped_chunks": dropped_chunks,
                    "session_dropped_chunks_total": session_dropped_chunks_total,
                });
                if let Some(in_flight) = in_flight_chunks {
                    payload["in_flight_chunks"] = json!(in_flight);
                }
                if let Some(ts_ms) = client_ts_ms {
                    payload["client_ts_ms"] = json!(ts_ms);
                }
                payload
            }
            Self::InterfaceMismatch {
                turn_id,
                turn_epoch,
                mismatch_kind,
                detail_code,
            } => json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "mismatch_kind": mismatch_kind.as_str(),
                "detail_code": detail_code,
            }),
            Self::SlowChunk {
                chunk_index,
                turn_id,
                turn_epoch,
                mode,
                step_ms,
                encode_ms,
                lm_ms,
                kv_ms,
                event,
            } => {
                let mut payload = json!({
                    "chunk_index": chunk_index,
                    "turn_id": turn_id,
                    "turn_epoch": turn_epoch,
                    "mode": mode,
                    "step_ms": step_ms,
                });
                if let Some(v) = encode_ms {
                    payload["encode_ms"] = json!(v);
                }
                if let Some(v) = lm_ms {
                    payload["lm_ms"] = json!(v);
                }
                if let Some(v) = kv_ms {
                    payload["kv_ms"] = json!(v);
                }
                if let Some(ev) = event {
                    payload["event"] = json!(ev);
                }
                payload
            }
            Self::Custom { data, .. } => data.clone(),
        }
    }

    /// Parses one `events.jsonl` line's `(event_name, data)` pair into a strongly-typed
    /// [`DuplexEvent`], preserving full compatibility with historical and PR #154 schemas.
    pub fn from_flywheel_fields(event_name: &str, data: &Value) -> Self {
        let str_field = |k: &str| {
            data.get(k)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        let opt_str = |k: &str| data.get(k).and_then(Value::as_str).map(ToString::to_string);
        let u64_field = |k: &str| data.get(k).and_then(Value::as_u64).unwrap_or(0);
        let usize_field = |k: &str| data.get(k).and_then(Value::as_u64).unwrap_or(0) as usize;
        let f32_field = |k: &str| data.get(k).and_then(Value::as_f64).unwrap_or(0.0) as f32;
        let f64_field = |k: &str| data.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        let bool_field = |k: &str| data.get(k).and_then(Value::as_bool).unwrap_or(false);

        match event_name {
            "connected" => Self::SessionConnected {
                speak_mode: str_field("speak_mode"),
                live_mic_conditioner: bool_field("live_mic_conditioner"),
                audio_temperature: f32_field("audio_temperature"),
                tau_speak: f32_field("tau_speak"),
                tau_bc: f32_field("tau_bc"),
                tau_barge: f32_field("tau_barge"),
            },
            "session_reset" => Self::SessionReset {
                turn_epoch: u64_field("turn_epoch"),
            },
            "config_updated" => Self::ConfigUpdated {
                audio_temperature: f32_field("audio_temperature"),
            },
            "disconnected" => Self::SessionDisconnected {
                reason: str_field("reason"),
            },
            "harness_reloaded" => Self::HarnessReloaded {
                harness_fingerprint: str_field("harness_fingerprint"),
                harness_name: str_field("harness_name"),
                harness_schema_version: u64_field("harness_schema_version") as u32,
                harness_profile: opt_str("harness_profile"),
                harness_reload_count: u64_field("harness_reload_count"),
                prefix_revision: u64_field("prefix_revision"),
                backchannel_clip_count: usize_field("backchannel_clip_count"),
                tool_filler_count: usize_field("tool_filler_count"),
                thinking_filler_count: usize_field("thinking_filler_count"),
            },
            "speak_onset" => Self::SpeakOnset {
                chunk_index: u64_field("chunk_index"),
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                response_source: str_field("response_source"),
                onset_event: str_field("onset_event"),
                p_spk: f32_field("p_spk"),
                rms_db: f32_field("rms_db"),
                snr_db: f32_field("snr_db"),
                ttfa_first_audio_ms: data.get("ttfa_first_audio_ms").and_then(Value::as_f64),
            },
            "clause_emit" => Self::ClauseEmitted {
                chunk_index: u64_field("chunk_index"),
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                response_source: str_field("response_source"),
                clause_index: usize_field("clause_index"),
                chars: usize_field("chars"),
                audio_ms: u64_field("audio_ms"),
                clause_frames: usize_field("clause_frames"),
                clause_total_audio_ms: u64_field("clause_total_audio_ms"),
                hit_max_frames: bool_field("hit_max_frames"),
                tts_gen_ms: f64_field("tts_gen_ms"),
                pause_after_ms: usize_field("pause_after_ms"),
                text: str_field("text"),
                normalized_text: str_field("normalized_text"),
            },
            "speak_done" => Self::SpeakDone {
                chunk_index: u64_field("chunk_index"),
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                response_source: str_field("response_source"),
                reason: str_field("reason"),
                clauses: usize_field("clauses"),
                total_audio_ms: u64_field("total_audio_ms"),
                audio_file: opt_str("audio_file"),
            },
            "backchannel" => Self::BackchannelEmitted {
                chunk_index: u64_field("chunk_index"),
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                p_bc: f32_field("p_bc"),
                text: str_field("text"),
            },
            "barge_in" => Self::BargeInYielded {
                chunk_index: u64_field("chunk_index"),
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                response_source: str_field("response_source"),
                clause_index: usize_field("clause_index"),
                flushed_samples: usize_field("flushed_samples"),
                turn_audio_ms: u64_field("turn_audio_ms"),
                interrupted_source: str_field("interrupted_source"),
                spoken_prefix: str_field("spoken_prefix"),
                p_barge: f32_field("p_barge"),
                rms_db: f32_field("rms_db"),
                snr_db: f32_field("snr_db"),
                echo_resid_rms_db: f32_field("echo_resid_rms_db"),
                echo_corr: f32_field("echo_corr"),
                flush_playback: bool_field("flush_playback"),
                audio_file: opt_str("audio_file"),
            },
            "echo_suppressed" => Self::EchoSuppressed {
                chunk_index: u64_field("chunk_index"),
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                clause_index: usize_field("clause_index"),
                p_barge: f32_field("p_barge"),
                rms_db: f32_field("rms_db"),
                echo_resid_rms_db: f32_field("echo_resid_rms_db"),
                echo_corr: f32_field("echo_corr"),
            },
            "soft_duck_transition" => Self::SoftDuckTransition {
                chunk_index: u64_field("chunk_index"),
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                event_kind: str_field("event_kind"),
                directive: data
                    .get("directive")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or(PlaybackGainDirective::RestoreUnity),
                trace: data
                    .get("acoustic_trace")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default(),
            },
            "idle_lead_reset" => Self::IdleLeadReset {
                chunk_index: u64_field("chunk_index"),
                rms_db: f32_field("rms_db"),
            },
            "listen_guardrail_reset" => Self::ListenGuardrailReset {
                chunk_index: u64_field("chunk_index"),
                rms_db: f32_field("rms_db"),
                kv_compaction: parse_kv_compaction_meta(data),
            },
            "kv_compacted" => Self::KvCompacted {
                chunk_index: data.get("chunk_index").and_then(Value::as_u64),
                turn_id: u64_field("turn_id"),
                trigger: str_field("trigger"),
                kv_compaction: parse_kv_compaction_meta(data),
            },
            "user_asr" => Self::UserAsrCompleted {
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                text: str_field("text"),
                asr_ms: f64_field("asr_ms"),
                prepare_audio_ms: f64_field("prepare_audio_ms"),
                prefill_ms: f64_field("prefill_ms"),
                decode_ms: f64_field("decode_ms"),
                decode_steps: usize_field("decode_steps"),
                audio_ms: u64_field("audio_ms"),
                mean_rms_db: data
                    .get("mean_rms_db")
                    .or_else(|| data.get("rms_db"))
                    .and_then(Value::as_f64)
                    .map(|v| v as f32),
                interrupted: bool_field("interrupted"),
                skipped: bool_field("skipped"),
                audio_file: opt_str("audio_file"),
            },
            "unified_route_trace" => Self::UnifiedRouteResolved {
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                chunk_index: u64_field("chunk_index"),
                user_text: str_field("user_text"),
                asr_ms: f64_field("asr_ms"),
                raw_choice: str_field("raw_choice"),
                resolved_route: str_field("resolved_route"),
                context_state: opt_str("context_state"),
                selected_tool: opt_str("selected_tool"),
                escalate_foreground: bool_field("escalate_foreground"),
                confidence: f64_field("confidence"),
                probabilities: parse_prob_map(data.get("probabilities")),
                router_latency_ms: f64_field("router_latency_ms"),
                fallback_reason: opt_str("fallback_reason"),
                h_t_dim: usize_field("h_t_dim"),
                h_t_l2_norm: f64_field("h_t_l2_norm"),
            },
            "tool_router_decision" => Self::ToolRouteEvaluated {
                call_id: str_field("call_id"),
                routing_mode: str_field("routing_mode"),
                candidate_tool: str_field("candidate_tool"),
                selected_tool: opt_str("selected_tool"),
                raw_choice: str_field("raw_choice"),
                confidence: f64_field("confidence"),
                probabilities: parse_prob_map(data.get("probabilities")),
                latency_ms: f64_field("latency_ms"),
                fallback_reason: opt_str("fallback_reason"),
                user_text: str_field("user_text"),
            },
            "filler_emit" => Self::FillerEmitted {
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                filler_kind: str_field("filler_kind"),
                phrase_index: usize_field("phrase_index"),
                phrase_text: str_field("phrase_text"),
                context_state: str_field("context_state"),
            },
            "uplink_dropped_chunks" => Self::UplinkDroppedChunks {
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                dropped_chunks: u64_field("dropped_chunks"),
                session_dropped_chunks_total: u64_field("session_dropped_chunks_total"),
                in_flight_chunks: data
                    .get("in_flight_chunks")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32),
                client_ts_ms: data.get("client_ts_ms").and_then(Value::as_u64),
            },
            "interface_mismatch" => {
                let kind_str = data
                    .get("mismatch_kind")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let Some(mismatch_kind) = InterfaceMismatchKind::from_str_opt(kind_str) else {
                    return Self::Custom {
                        event: event_name.to_string(),
                        data: data.clone(),
                    };
                };
                Self::InterfaceMismatch {
                    turn_id: u64_field("turn_id"),
                    turn_epoch: u64_field("turn_epoch"),
                    mismatch_kind,
                    detail_code: str_field("detail_code"),
                }
            }
            "slow_chunk" => Self::SlowChunk {
                chunk_index: u64_field("chunk_index"),
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                mode: str_field("mode"),
                step_ms: f64_field("step_ms"),
                encode_ms: data.get("encode_ms").and_then(Value::as_f64),
                lm_ms: data.get("lm_ms").and_then(Value::as_f64),
                kv_ms: data.get("kv_ms").and_then(Value::as_f64),
                event: opt_str("event"),
            },
            "job_promoted" => Self::JobPromoted {
                job_id: str_field("job_id"),
                turn_id: u64_field("turn_id"),
                from_turn_epoch: u64_field("from_turn_epoch"),
                from_tier: str_field("from_tier"),
                to_tier: str_field("to_tier"),
                reason: str_field("reason"),
                preserved_observations: usize_field("preserved_observations"),
                preserved_artifacts: usize_field("preserved_artifacts"),
            },
            "tool_call_cancelled" => Self::ToolCallCancelled {
                call_id: str_field("call_id"),
                tool_name: str_field("tool_name"),
                turn_epoch: u64_field("turn_epoch"),
                reason: str_field("reason"),
            },
            "tool_call_running" => Self::ToolCallRunning {
                call_id: str_field("call_id"),
                tool_name: str_field("tool_name"),
                turn_epoch: u64_field("turn_epoch"),
            },
            "tool_call_completed" => Self::ToolCallCompleted {
                call_id: str_field("call_id"),
                tool_name: str_field("tool_name"),
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                elapsed_ms: u64_field("elapsed_ms"),
                filler_sent: bool_field("filler_sent"),
            },
            "tool_call_suppressed" => Self::ToolCallSuppressed {
                call_id: str_field("call_id"),
                tool_name: str_field("tool_name"),
                turn_epoch: u64_field("turn_epoch"),
                reason: str_field("reason"),
                user_text: str_field("user_text"),
            },
            "background_task_submitted" => Self::BackgroundTaskSubmitted {
                call_id: str_field("call_id"),
                task_id: str_field("task_id"),
                tool_name: str_field("tool_name"),
                turn_epoch: u64_field("turn_epoch"),
            },
            "background_announcement_speak" => Self::BackgroundAnnouncementSpeak {
                chunk_index: u64_field("chunk_index"),
                turn_id: u64_field("turn_id"),
                turn_epoch: u64_field("turn_epoch"),
                task_id: opt_str("task_id"),
                idle_ms: data.get("idle_ms").and_then(Value::as_u64),
                event: opt_str("event"),
                text_delta: str_field("text_delta"),
            },
            _ => Self::Custom {
                event: event_name.to_string(),
                data: data.clone(),
            },
        }
    }
}

fn parse_kv_compaction_meta(data: &Value) -> Option<KvCompactionMeta> {
    let mode_str = data.get("rebuild_mode").and_then(Value::as_str)?;
    let rebuild_mode = StringCopyMode::from_str_opt(mode_str)?;
    Some(KvCompactionMeta {
        rebuild_mode,
        prefill_tokens: data
            .get("prefill_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize,
        rebuild_ms: data
            .get("rebuild_ms")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        restore_ms: data.get("restore_ms").and_then(Value::as_f64),
        prefill_ms: data.get("prefill_ms").and_then(Value::as_f64),
        snapshot_ms: data.get("snapshot_ms").and_then(Value::as_f64),
        reprime_ms: data.get("reprime_ms").and_then(Value::as_f64),
    })
}

fn parse_prob_map(val: Option<&Value>) -> BTreeMap<String, f64> {
    let Some(obj) = val.and_then(Value::as_object) else {
        return BTreeMap::new();
    };
    obj.iter()
        .filter_map(|(k, v)| v.as_f64().map(|f| (k.clone(), f)))
        .collect()
}

/// Parses raw `events.jsonl` text into strongly-typed [`LedgerRecord<DuplexEvent>`] entries.
pub fn parse_flywheel_jsonl_to_records(raw: &str) -> Result<Vec<LedgerRecord<DuplexEvent>>> {
    let mut records = Vec::new();
    let mut seq: LedgerSeq = 0;
    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: Value = serde_json::from_str(trimmed).map_err(|e| {
            DuplexError::Protocol(format!(
                "invalid JSON in events.jsonl at line {}: {e}",
                line_idx + 1
            ))
        })?;
        seq += 1;
        let event_name = rec.get("event").and_then(Value::as_str).unwrap_or("");
        let ws_epoch = rec.get("ws_epoch").and_then(Value::as_u64).unwrap_or(0);
        let utc_ts = rec
            .get("ts")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let data = rec.get("data").unwrap_or(&Value::Null);
        let turn_id = data.get("turn_id").and_then(Value::as_u64).unwrap_or(0);
        let turn_epoch = data.get("turn_epoch").and_then(Value::as_u64).unwrap_or(0);
        let event = DuplexEvent::from_flywheel_fields(event_name, data);
        records.push(LedgerRecord {
            seq,
            ws_epoch,
            mono_ms: 0,
            utc_ts,
            turn_id,
            turn_epoch,
            event,
            media: None,
        });
    }
    Ok(records)
}

/// Helper building strongly-typed chunk observability [`DuplexEvent`]s from a
/// [`LiveP1aChunkOutput`] (used by both `TurnStateCore` and `EventLogger`).
pub(crate) fn chunk_output_to_duplex_events(
    out: &LiveP1aChunkOutput,
    asst_audio_file: Option<&str>,
    normalize_tts: impl Fn(&str) -> String,
) -> Vec<DuplexEvent> {
    let mut events = Vec::new();
    let audio_samples = out.audio_pcm_24k.as_ref().map_or(0, Vec::len);
    let chunk_audio_ms = ((audio_samples as u64) * 1000) / u64::from(AUDIO_OUT_SAMPLE_RATE);
    let response_source = out
        .response_source
        .as_deref()
        .unwrap_or("front_2b")
        .to_string();

    if let Some(ref ev_name) = out.event {
        match ev_name.as_str() {
            "SPEAK_ONSET"
            | "EXTERNAL_SPEAK_ONSET"
            | "TOOL_RESPONSE_SPEAK_ONSET"
            | "BACKGROUND_ANNOUNCEMENT_ONSET" => {
                events.push(DuplexEvent::SpeakOnset {
                    chunk_index: out.chunk_index,
                    turn_id: out.turn_id,
                    turn_epoch: out.turn_epoch,
                    response_source: response_source.clone(),
                    onset_event: ev_name.clone(),
                    p_spk: out.p_spk,
                    rms_db: out.rms_db,
                    snr_db: out.snr_db,
                    ttfa_first_audio_ms: out.ttfa_first_audio_ms,
                });
            }
            "YIELD_BARGE_IN" => {
                events.push(DuplexEvent::BargeInYielded {
                    chunk_index: out.chunk_index,
                    turn_id: out.turn_id,
                    turn_epoch: out.turn_epoch,
                    response_source: response_source.clone(),
                    clause_index: out.clause_index,
                    flushed_samples: out.barge_in_flushed_samples,
                    turn_audio_ms: out.turn_audio_ms,
                    interrupted_source: out
                        .barge_in_interrupted_source
                        .unwrap_or("model")
                        .to_string(),
                    spoken_prefix: out
                        .barge_in_spoken_prefix
                        .as_deref()
                        .unwrap_or("")
                        .to_string(),
                    p_barge: out.p_barge,
                    rms_db: out.rms_db,
                    snr_db: out.snr_db,
                    echo_resid_rms_db: out.echo_resid_rms_db,
                    echo_corr: out.echo_corr,
                    flush_playback: out.flush_playback,
                    audio_file: asst_audio_file.map(ToString::to_string),
                });
            }
            "UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP" => {
                events.push(DuplexEvent::SpeakDone {
                    chunk_index: out.chunk_index,
                    turn_id: out.turn_id,
                    turn_epoch: out.turn_epoch,
                    response_source: response_source.clone(),
                    reason: ev_name.clone(),
                    clauses: out.clause_index,
                    total_audio_ms: out.turn_audio_ms,
                    audio_file: asst_audio_file.map(ToString::to_string),
                });
            }
            "BACKCHANNEL" => {
                events.push(DuplexEvent::BackchannelEmitted {
                    chunk_index: out.chunk_index,
                    turn_id: out.turn_id,
                    turn_epoch: out.turn_epoch,
                    p_bc: out.p_bc,
                    text: out.text_delta.clone(),
                });
            }
            "IDLE_LEAD_RESET" => {
                events.push(DuplexEvent::IdleLeadReset {
                    chunk_index: out.chunk_index,
                    rms_db: out.rms_db,
                });
            }
            "LISTEN_GUARDRAIL_RESET" => {
                events.push(DuplexEvent::ListenGuardrailReset {
                    chunk_index: out.chunk_index,
                    rms_db: out.rms_db,
                    kv_compaction: out.kv_compaction.map(Into::into),
                });
            }
            _ => {}
        }
    }

    if out.kv_compacted {
        events.push(DuplexEvent::KvCompacted {
            chunk_index: Some(out.chunk_index),
            turn_id: out.turn_id,
            trigger: out.event.as_deref().unwrap_or("step_chunk").to_string(),
            kv_compaction: out.kv_compaction.map(Into::into),
        });
    }

    if !out.completed_clauses.is_empty() {
        for c in &out.completed_clauses {
            events.push(DuplexEvent::ClauseEmitted {
                chunk_index: out.chunk_index,
                turn_id: out.turn_id,
                turn_epoch: out.turn_epoch,
                response_source: response_source.clone(),
                clause_index: c.clause_index,
                chars: c.text.chars().count(),
                audio_ms: chunk_audio_ms,
                clause_frames: c.clause_frames,
                clause_total_audio_ms: c.clause_total_audio_ms,
                hit_max_frames: c.hit_max_frames,
                tts_gen_ms: c.tts_gen_ms,
                pause_after_ms: c.pause_after_ms,
                text: c.text.clone(),
                normalized_text: c.normalized_text.clone(),
            });
        }
    } else if !out.is_clause_audio_chunk
        && !out.text_delta.is_empty()
        && out.event.as_deref() != Some("BACKCHANNEL")
        && crate::clause_audio::count_visible_chars(&out.text_delta) > 0
    {
        let normalized = normalize_tts(&out.text_delta);
        events.push(DuplexEvent::ClauseEmitted {
            chunk_index: out.chunk_index,
            turn_id: out.turn_id,
            turn_epoch: out.turn_epoch,
            response_source,
            clause_index: out.clause_index,
            chars: out.text_delta.chars().count(),
            audio_ms: chunk_audio_ms,
            clause_frames: out.audio_frame_count,
            clause_total_audio_ms: chunk_audio_ms,
            hit_max_frames: false,
            tts_gen_ms: out.latency_ms,
            pause_after_ms: 0,
            text: out.text_delta.clone(),
            normalized_text: normalized,
        });
    }

    if out.echo_suppressed {
        events.push(DuplexEvent::EchoSuppressed {
            chunk_index: out.chunk_index,
            turn_id: out.turn_id,
            turn_epoch: out.turn_epoch,
            clause_index: out.clause_index,
            p_barge: out.p_barge,
            rms_db: out.rms_db,
            echo_resid_rms_db: out.echo_resid_rms_db,
            echo_corr: out.echo_corr,
        });
    }

    if let Some(directive) = out.playback_gain {
        let event_kind = out
            .event
            .clone()
            .unwrap_or_else(|| "PLAYBACK_GAIN".to_string());
        events.push(DuplexEvent::SoftDuckTransition {
            chunk_index: out.chunk_index,
            turn_id: out.turn_id,
            turn_epoch: out.turn_epoch,
            event_kind,
            directive,
            trace: out.acoustic_trace.clone(),
        });
    }

    if let Some(ref mismatch) = out.interface_mismatch {
        events.push(DuplexEvent::InterfaceMismatch {
            turn_id: out.turn_id,
            turn_epoch: out.turn_epoch,
            mismatch_kind: mismatch.mismatch_kind,
            detail_code: mismatch.detail_code.clone(),
        });
    }

    if out.latency_ms > SLOW_CHUNK_THRESHOLD_MS {
        events.push(DuplexEvent::SlowChunk {
            chunk_index: out.chunk_index,
            turn_id: out.turn_id,
            turn_epoch: out.turn_epoch,
            mode: out.state.as_str().to_string(),
            step_ms: out.latency_ms,
            encode_ms: out.stage_timings.encode_ms,
            lm_ms: out.stage_timings.lm_ms,
            kv_ms: out.stage_timings.kv_ms,
            event: out.event.clone(),
        });
    }

    events
}

/// Helper building [`DuplexEvent::UserAsrCompleted`] (and optional `KvCompacted`) from a
/// [`LiveUserTranscript`].
pub(crate) fn user_transcript_to_duplex_events(
    turn_epoch: u64,
    tr: &LiveUserTranscript,
    audio_file: Option<&str>,
) -> Vec<DuplexEvent> {
    let mut events = vec![DuplexEvent::UserAsrCompleted {
        turn_id: tr.turn_id,
        turn_epoch,
        text: tr.text.clone(),
        asr_ms: tr.asr_ms,
        prepare_audio_ms: tr.prepare_audio_ms,
        prefill_ms: tr.prefill_ms,
        decode_ms: tr.decode_ms,
        decode_steps: tr.decode_steps,
        audio_ms: tr.audio_ms,
        mean_rms_db: None,
        interrupted: tr.interrupted,
        skipped: tr.skipped,
        audio_file: audio_file.map(ToString::to_string),
    }];
    if tr.kv_compacted {
        events.push(DuplexEvent::KvCompacted {
            chunk_index: None,
            turn_id: tr.turn_id,
            trigger: "post_turn_asr".to_string(),
            kv_compaction: tr.kv_compaction.map(Into::into),
        });
    }
    events
}

/// Helper converting [`ToolRoutingMode`] to canonical wire string.
pub(crate) fn routing_mode_str(mode: ToolRoutingMode) -> &'static str {
    mode.as_str()
}

// ============================================================================
// Unified LedgerProjection Seam + 4 Built-in Projections
// ============================================================================

/// Single read-only projection seam folding strongly-typed [`LedgerRecord<DuplexEvent>`] streams.
pub trait LedgerProjection {
    fn apply(&mut self, record: &LedgerRecord<DuplexEvent>, media: &MediaSlab);
}

/// Folds a slice of records into any [`LedgerProjection`].
pub fn fold_ledger<P: LedgerProjection>(
    records: &[LedgerRecord<DuplexEvent>],
    media: &MediaSlab,
    mut projection: P,
) -> P {
    for rec in records {
        projection.apply(rec, media);
    }
    projection
}

/// Projection 1: Formats strongly-typed [`LedgerRecord<DuplexEvent>`] entries into exact
/// `daily_flywheel.py`-compatible `events.jsonl` lines (and optional `route_features.jsonl` lines
/// whenever `MediaKind::OnsetHiddenF32` is attached).
#[derive(Clone, Debug)]
pub struct FlywheelJsonlProjection {
    default_ts: String,
    event_lines: Vec<String>,
    route_feature_lines: Vec<String>,
}

impl Default for FlywheelJsonlProjection {
    fn default() -> Self {
        Self::new("1970-01-01T00:00:00.000Z")
    }
}

impl FlywheelJsonlProjection {
    pub fn new(default_ts: impl Into<String>) -> Self {
        Self {
            default_ts: default_ts.into(),
            event_lines: Vec::new(),
            route_feature_lines: Vec::new(),
        }
    }

    pub fn event_lines(&self) -> &[String] {
        &self.event_lines
    }

    pub fn route_feature_lines(&self) -> &[String] {
        &self.route_feature_lines
    }

    pub fn drain_event_lines(&mut self) -> Vec<String> {
        std::mem::take(&mut self.event_lines)
    }

    pub fn drain_route_feature_lines(&mut self) -> Vec<String> {
        std::mem::take(&mut self.route_feature_lines)
    }

    pub fn into_jsonl(self) -> String {
        if self.event_lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", self.event_lines.join("\n"))
        }
    }
}

impl LedgerProjection for FlywheelJsonlProjection {
    fn apply(&mut self, record: &LedgerRecord<DuplexEvent>, media: &MediaSlab) {
        let envelope = record.to_flywheel_envelope(&self.default_ts);
        if let Ok(line) = serde_json::to_string(&envelope) {
            self.event_lines.push(line);
        }
        if let DuplexEvent::UnifiedRouteResolved { .. } = &record.event
            && let Some(mref) = record.media
            && mref.kind == MediaKind::OnsetHiddenF32
            && let Some(h_t) = media.get_f32(mref)
        {
            let mut raw = record.event.to_flywheel_data();
            if let Some(obj) = raw.as_object_mut() {
                obj.insert(
                    "ts".to_string(),
                    json!(record.utc_ts.as_deref().unwrap_or(&self.default_ts)),
                );
                obj.insert("ws_epoch".to_string(), json!(record.ws_epoch));
                obj.insert("h_t".to_string(), json!(h_t));
            }
            if let Ok(line) = serde_json::to_string(&raw) {
                self.route_feature_lines.push(line);
            }
        }
    }
}

/// Summary snapshot produced by [`TimrMetricsProjection`], matching `daily_flywheel.py`'s
/// CoEvo-RSI TIMR and `uplink_dropped_chunks` definitions plus 4-bucket `Execution runtime`
/// breakdown and Tier 1 → Tier 2 promotion continuity telemetry (`ADR-0025`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TimrMetricsSnapshot {
    pub total_turns: usize,
    pub interface_mismatch_turns: usize,
    pub interface_mismatch_events: usize,
    pub timr: f64,
    pub mismatch_kind_counts: BTreeMap<String, usize>,
    pub bucket_mismatch_events: BTreeMap<TimrBucket, usize>,
    pub bucket_mismatch_turns: BTreeMap<TimrBucket, usize>,
    pub tier1_to_tier2_promotions: usize,
    pub tier1_to_tier2_continuity_preserved: usize,
    pub uplink_dropped_chunks_total: u64,
    pub uplink_dropped_events: usize,
    pub uplink_dropped_chunks_by_session: BTreeMap<u64, u64>,
}

/// Projection 2: Online & offline CoEvo-RSI TIMR (4-bucket conserving) + `uplink_dropped_chunks`
/// aggregator.
#[derive(Clone, Debug, Default)]
pub struct TimrMetricsProjection {
    turns: BTreeSet<(u64, u64)>,
    mismatch_turns: BTreeSet<(u64, u64)>,
    interface_mismatch_events: usize,
    mismatch_kind_counts: BTreeMap<String, usize>,
    bucket_mismatch_events: BTreeMap<TimrBucket, usize>,
    bucket_turns: BTreeMap<TimrBucket, BTreeSet<(u64, u64)>>,
    tier1_to_tier2_promotions: usize,
    tier1_to_tier2_continuity_preserved: usize,
    uplink_dropped_chunks_total: u64,
    uplink_dropped_events: usize,
    uplink_dropped_chunks_by_session: BTreeMap<u64, u64>,
}

impl TimrMetricsProjection {
    pub fn snapshot(&self) -> TimrMetricsSnapshot {
        let total_turns = self.turns.len();
        let interface_mismatch_turns = self.mismatch_turns.len();
        let timr = if total_turns > 0 {
            ((interface_mismatch_turns as f64) / (total_turns as f64) * 10_000.0).round() / 10_000.0
        } else {
            0.0
        };
        let mut bucket_mismatch_events = BTreeMap::new();
        let mut bucket_mismatch_turns = BTreeMap::new();
        for bucket in TimrBucket::ALL {
            bucket_mismatch_events.insert(
                bucket,
                self.bucket_mismatch_events
                    .get(&bucket)
                    .copied()
                    .unwrap_or(0),
            );
            bucket_mismatch_turns.insert(
                bucket,
                self.bucket_turns.get(&bucket).map_or(0, BTreeSet::len),
            );
        }
        TimrMetricsSnapshot {
            total_turns,
            interface_mismatch_turns,
            interface_mismatch_events: self.interface_mismatch_events,
            timr,
            mismatch_kind_counts: self.mismatch_kind_counts.clone(),
            bucket_mismatch_events,
            bucket_mismatch_turns,
            tier1_to_tier2_promotions: self.tier1_to_tier2_promotions,
            tier1_to_tier2_continuity_preserved: self.tier1_to_tier2_continuity_preserved,
            uplink_dropped_chunks_total: self.uplink_dropped_chunks_total,
            uplink_dropped_events: self.uplink_dropped_events,
            uplink_dropped_chunks_by_session: self.uplink_dropped_chunks_by_session.clone(),
        }
    }
}

impl LedgerProjection for TimrMetricsProjection {
    fn apply(&mut self, record: &LedgerRecord<DuplexEvent>, _media: &MediaSlab) {
        match &record.event {
            DuplexEvent::UserAsrCompleted { turn_id, .. }
            | DuplexEvent::UnifiedRouteResolved { turn_id, .. }
            | DuplexEvent::SpeakOnset { turn_id, .. }
            | DuplexEvent::ClauseEmitted { turn_id, .. }
            | DuplexEvent::SpeakDone { turn_id, .. }
            | DuplexEvent::BargeInYielded { turn_id, .. } => {
                if *turn_id > 0 {
                    self.turns.insert((record.ws_epoch, *turn_id));
                }
            }
            DuplexEvent::JobPromoted {
                job_id, turn_id, ..
            } => {
                if *turn_id > 0 {
                    self.turns.insert((record.ws_epoch, *turn_id));
                }
                self.tier1_to_tier2_promotions += 1;
                if !job_id.trim().is_empty() {
                    self.tier1_to_tier2_continuity_preserved += 1;
                }
            }
            DuplexEvent::InterfaceMismatch {
                turn_id,
                mismatch_kind,
                ..
            } => {
                let key = (record.ws_epoch, *turn_id);
                let bucket = mismatch_kind.timr_bucket();
                self.turns.insert(key);
                self.mismatch_turns.insert(key);
                self.interface_mismatch_events += 1;
                *self
                    .mismatch_kind_counts
                    .entry(mismatch_kind.as_str().to_string())
                    .or_insert(0) += 1;
                *self.bucket_mismatch_events.entry(bucket).or_insert(0) += 1;
                self.bucket_turns.entry(bucket).or_default().insert(key);
            }
            DuplexEvent::UplinkDroppedChunks { dropped_chunks, .. } => {
                self.uplink_dropped_chunks_total = self
                    .uplink_dropped_chunks_total
                    .saturating_add(*dropped_chunks);
                self.uplink_dropped_events += 1;
                *self
                    .uplink_dropped_chunks_by_session
                    .entry(record.ws_epoch)
                    .or_insert(0) += *dropped_chunks;
            }
            _ => {}
        }
    }
}

/// Projection 3: Reconstructs chronological [`ReplayTurnRecord`]s from strongly-typed
/// [`LedgerRecord<DuplexEvent>`] entries, letting `harness_replay.rs` and `serve-p1a` share one
/// canonical event definition without hand-written string-matching loops.
#[derive(Clone, Debug, Default)]
pub struct ReplayTurnProjection {
    turn_order: Vec<(u64, u64)>,
    turns_map: BTreeMap<(u64, u64), ReplayTurnRecord>,
    last_barge_by_ws: BTreeMap<u64, bool>,
}

impl ReplayTurnProjection {
    pub fn finish(mut self) -> Vec<ReplayTurnRecord> {
        let mut history_by_ws: BTreeMap<u64, Vec<LiveHistoryEntry>> = BTreeMap::new();
        let mut turns = Vec::with_capacity(self.turn_order.len());
        for key in self.turn_order {
            if let Some(mut turn) = self.turns_map.remove(&key) {
                turn.assistant_text = turn.emitted_clauses.concat();
                let hist = history_by_ws.entry(turn.ws_epoch).or_default();
                turn.recent_history = hist.clone();
                if !turn.user_text.trim().is_empty() || !turn.assistant_text.trim().is_empty() {
                    hist.push(LiveHistoryEntry::Qa {
                        user_text: turn.user_text.clone(),
                        assistant_text: turn.assistant_text.clone(),
                    });
                }
                turns.push(turn);
            }
        }
        turns
    }

    fn entry_for(&mut self, ws_epoch: u64, turn_id: u64, turn_epoch: u64) -> &mut ReplayTurnRecord {
        let key = (ws_epoch, turn_id);
        let is_new = !self.turns_map.contains_key(&key);
        let entry = self.turns_map.entry(key).or_insert_with(|| {
            let prior_barged = self
                .last_barge_by_ws
                .get(&ws_epoch)
                .copied()
                .unwrap_or(false);
            ReplayTurnRecord {
                ws_epoch,
                turn_id,
                just_barged_in: prior_barged,
                ..ReplayTurnRecord::default()
            }
        });
        if is_new {
            self.turn_order.push(key);
        }
        if turn_epoch > 0 && entry.turn_epoch == 0 {
            entry.turn_epoch = turn_epoch;
        }
        entry
    }
}

impl LedgerProjection for ReplayTurnProjection {
    fn apply(&mut self, record: &LedgerRecord<DuplexEvent>, _media: &MediaSlab) {
        let ws = record.ws_epoch;
        match &record.event {
            DuplexEvent::UserAsrCompleted {
                turn_id,
                turn_epoch,
                text,
                audio_ms,
                mean_rms_db,
                interrupted,
                ..
            } => {
                let entry = self.entry_for(ws, *turn_id, *turn_epoch);
                if !text.trim().is_empty() {
                    entry.user_text = text.clone();
                }
                entry.user_audio_ms = *audio_ms;
                if let Some(rms) = mean_rms_db {
                    entry.mean_rms_db = Some(*rms);
                }
                if *interrupted {
                    entry.just_barged_in = true;
                }
            }
            DuplexEvent::UnifiedRouteResolved {
                turn_id,
                turn_epoch,
                user_text,
                context_state,
                resolved_route,
                ..
            } => {
                let entry = self.entry_for(ws, *turn_id, *turn_epoch);
                if entry.user_text.is_empty() && !user_text.is_empty() {
                    entry.user_text = user_text.clone();
                }
                if let Some(ctx) = context_state {
                    entry.recorded_context_state = Some(ctx.clone());
                }
                if !resolved_route.is_empty() {
                    entry.recorded_resolved_route = Some(resolved_route.clone());
                }
            }
            DuplexEvent::SpeakOnset {
                turn_id,
                turn_epoch,
                rms_db,
                response_source,
                ..
            } => {
                let entry = self.entry_for(ws, *turn_id, *turn_epoch);
                if entry.mean_rms_db.is_none() {
                    entry.mean_rms_db = Some(*rms_db);
                }
                if !response_source.is_empty() {
                    entry.response_source = Some(response_source.clone());
                }
            }
            DuplexEvent::ClauseEmitted {
                turn_id,
                turn_epoch,
                response_source,
                text,
                ..
            } => {
                let entry = self.entry_for(ws, *turn_id, *turn_epoch);
                if entry.response_source.is_none() && !response_source.is_empty() {
                    entry.response_source = Some(response_source.clone());
                }
                if !text.trim().is_empty() {
                    entry.emitted_clauses.push(text.clone());
                }
            }
            DuplexEvent::BargeInYielded {
                turn_id,
                turn_epoch,
                spoken_prefix,
                ..
            } => {
                {
                    let entry = self.entry_for(ws, *turn_id, *turn_epoch);
                    if entry.emitted_clauses.is_empty() && !spoken_prefix.trim().is_empty() {
                        entry.emitted_clauses.push(spoken_prefix.clone());
                    }
                }
                self.last_barge_by_ws.insert(ws, true);
            }
            DuplexEvent::SpeakDone {
                turn_id,
                turn_epoch,
                response_source,
                ..
            } => {
                {
                    let entry = self.entry_for(ws, *turn_id, *turn_epoch);
                    if entry.response_source.is_none() && !response_source.is_empty() {
                        entry.response_source = Some(response_source.clone());
                    }
                }
                self.last_barge_by_ws.insert(ws, false);
            }
            _ => {}
        }
    }
}

/// Projection 4: Deterministic protocol invariant auditor for GUARD, SIM, and unit tests.
///
/// Checks:
/// 1. Monotonic `turn_epoch` per `ws_epoch` (never regresses);
/// 2. Single-use `Side-effect gate` confirmations (no `call_id` approved or resolved twice);
/// 3. G1 1:1 foreground tool completion/cancellation pairing (no double terminal resolution);
/// 4. `Pending announcement` silence gating (`idle_ms >= min_announcement_idle_ms`);
/// 5. Sequence monotonicity across `LedgerRecord::seq`.
#[derive(Clone, Debug)]
pub struct InvariantAuditProjection {
    min_announcement_idle_ms: u64,
    last_seq: Option<LedgerSeq>,
    max_turn_epoch_by_ws: BTreeMap<u64, u64>,
    approved_confirmations: BTreeSet<String>,
    open_foreground_calls: BTreeSet<String>,
    closed_foreground_calls: BTreeSet<String>,
    violations: Vec<String>,
}

impl Default for InvariantAuditProjection {
    fn default() -> Self {
        Self::new(crate::background_tasks::PROACTIVE_ANNOUNCEMENT_IDLE_MS)
    }
}

impl InvariantAuditProjection {
    pub fn new(min_announcement_idle_ms: u64) -> Self {
        Self {
            min_announcement_idle_ms,
            last_seq: None,
            max_turn_epoch_by_ws: BTreeMap::new(),
            approved_confirmations: BTreeSet::new(),
            open_foreground_calls: BTreeSet::new(),
            closed_foreground_calls: BTreeSet::new(),
            violations: Vec::new(),
        }
    }

    pub fn violations(&self) -> &[String] {
        &self.violations
    }

    pub fn open_foreground_calls(&self) -> &BTreeSet<String> {
        &self.open_foreground_calls
    }

    /// Panics with all accumulated invariant violations (including any unclosed G1 calls when
    /// `require_all_calls_closed` is true).
    pub fn assert_all_ok(&self) {
        let mut all = self.violations.clone();
        for dangling in &self.open_foreground_calls {
            all.push(format!(
                "G1 violation: foreground tool call {dangling} never completed or cancelled"
            ));
        }
        assert!(
            all.is_empty(),
            "InvariantAuditProjection detected {} violation(s):\n{}",
            all.len(),
            all.join("\n")
        );
    }
}

impl LedgerProjection for InvariantAuditProjection {
    fn apply(&mut self, record: &LedgerRecord<DuplexEvent>, _media: &MediaSlab) {
        if let Some(prev) = self.last_seq
            && record.seq <= prev
        {
            self.violations.push(format!(
                "non-monotonic ledger seq: prev={prev}, got={}",
                record.seq
            ));
        }
        self.last_seq = Some(record.seq);

        if record.turn_epoch > 0 {
            let max_ep = self
                .max_turn_epoch_by_ws
                .entry(record.ws_epoch)
                .or_insert(0);
            if record.turn_epoch < *max_ep {
                self.violations.push(format!(
                    "turn_epoch regression on ws#{}: max={}, got={} at event {}",
                    record.ws_epoch,
                    *max_ep,
                    record.turn_epoch,
                    record.event.event_name()
                ));
            } else {
                *max_ep = record.turn_epoch;
            }
        }

        match &record.event {
            DuplexEvent::ToolCallAwaitingConfirmation {
                call_id,
                mode: ToolExecMode::Foreground,
                ..
            }
            | DuplexEvent::ToolCallRunning { call_id, .. } => {
                if self.closed_foreground_calls.contains(call_id) {
                    self.violations.push(format!(
                        "G1 violation: call_id {call_id} re-opened after terminal resolution"
                    ));
                }
                self.open_foreground_calls.insert(call_id.clone());
            }
            DuplexEvent::ToolConfirmationResolved {
                call_id,
                outcome: ConfirmationOutcome::Approved,
                ..
            } => {
                if !self.approved_confirmations.insert(call_id.clone()) {
                    self.violations.push(format!(
                        "Side-effect gate violation: call_id {call_id} approved more than once"
                    ));
                }
            }
            DuplexEvent::ToolCallCompleted { call_id, .. }
            | DuplexEvent::ToolCallCancelled { call_id, .. } => {
                self.open_foreground_calls.remove(call_id);
                if !self.closed_foreground_calls.insert(call_id.clone()) {
                    self.violations.push(format!(
                        "G1 violation: call_id {call_id} resolved more than once"
                    ));
                }
            }
            DuplexEvent::BackgroundAnnouncementSpeak {
                idle_ms: Some(idle_ms),
                ..
            } if *idle_ms < self.min_announcement_idle_ms => {
                self.violations.push(format!(
                    "Announcement silence violation: spoken at idle_ms={idle_ms} < min={}",
                    self.min_announcement_idle_ms
                ));
            }
            _ => {}
        }
    }
}
