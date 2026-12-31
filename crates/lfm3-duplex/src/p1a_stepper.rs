//! Unified single-core 160 ms `P1aContinuous` stepping state machine (`P1aCoreStepper`)
//! behind a narrow `Front model` inference seam (`P1aFrontModel`).
//!
//! Encapsulates the complete `P1aContinuous` protocol in one deep module with zero dependency
//! on Burn/Metal or 2B checkpoint weights:
//! - 80 ms silence priming of the causal audio encoder on session reset;
//! - unified `AcousticFrontEnd` (explicit `CaptureProfile`, 14-dim `CausalAcousticStateV2`,
//!   dual-reference `DualRefEchoGuard`, and two-stage `Soft-Duck -> Commit/Resume` `Speaker gate`);
//! - `DuplexListenGateV2` + `P1aListenStateMachine` (`post_bc_hold`, `post_bc_upgrade`,
//!   side-chain backchannel scheduling & multi-chunk draining);
//! - unified speaking turn advancement for both `SpeakMode::ClauseAudio` and `SpeakMode::Interleaved`;
//! - parallel `BargeInGateV2` monitoring + dynamically sized `pending_user_audio` ring buffer
//!   (`3` chunks without `Speaker gate`, `>= 6` chunks = `960 ms` with `Speaker gate`) with
//!   lossless chronological replay on `CommitBargeIn` (`YIELD_BARGE_IN`);
//! - direct concrete `Option<LiveTurnController>` (`None` for offline `eval-p1a`, `Some(...)`
//!   for live sessions — zero single-adapter trait indirection).

use std::{collections::VecDeque, sync::Arc, time::Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    acoustic_frontend::{
        AcousticChunkInput, AcousticFrontEnd, AcousticTrace, BargeDisposition, CaptureProfile,
        ListenDisposition, PlaybackGainDirective, PlaybackRefUpdate,
    },
    background_tasks::{PROACTIVE_ANNOUNCEMENT_IDLE_MS, PendingAnnouncement},
    clause_audio::{
        CLAUSE_AUDIO_SOFT_MAX_TURN_FRAMES, ClauseAudioConfig, ClausePlaybackQueue,
        DEFAULT_CLAUSE_MAX_CHARS, DEFAULT_FILLER_CROSSFADE_MS, DEFAULT_FIRST_CLAUSE_MAX_CHARS,
        SpeakMode, crossfade_pcm_transition,
    },
    error::{DuplexError, Result},
    eval_io::{ChunkDecisionKind, round3},
    execution_harness::ExecutionHarness,
    live_history::LiveHistoryEntry,
    live_session::LiveTurnController,
    p1a_gate::{
        ACOUSTIC_FEAT_DIM_V2, BARGE_EXTRA_DIM, CausalAcousticStateV2, P1aBargeStateMachine,
        P1aGateConfigV2, P1aGatesV2, P1aListenAction, P1aListenStateMachine,
    },
    p1a_run_spec::P1aRunSpec,
    protocol::{
        AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_FRAMES_PER_CHUNK,
        AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK, CHUNK_MS, CODEBOOKS_PER_FRAME,
    },
};

/// Default capacity of the speaking-phase user-audio ring buffer used for lossless barge-in replay
/// when `Speaker gate` is disabled (`3` chunks = `480 ms`). Dynamically expanded to `>= 6` chunks
/// (`960 ms`) when `Speaker gate` Soft-Duck is enabled.
pub const BARGE_RING_CAPACITY: usize = 3;

/// Per-chunk real-time budget threshold (`160.0 ms`); steps exceeding this emit a lightweight
/// `slow_chunk` audit event to `events.jsonl` with available sub-stage timings.
pub const SLOW_CHUNK_THRESHOLD_MS: f64 = 160.0;

/// Per-chunk sub-stage wall-clock timing breakdown (`ms`) captured during `P1aCoreStepper`
/// stepping for `slow_chunk` observability when `step_ms > SLOW_CHUNK_THRESHOLD_MS`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChunkStageTimings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encode_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lm_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_ms: Option<f64>,
}

/// Per-turn TTFA telemetry recorded on each `SPEAK_ONSET`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct P1aTurnTtfa {
    pub chunk: u64,
    pub auto_mixed_start: bool,
    pub ttfa_mixed_start_ms: Option<f64>,
    pub ttfa_first_audio_ms: Option<f64>,
}

/// Detailed isolated post-turn Chinese ASR result with per-stage timing breakdown.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AsrTranscriptionOutput {
    pub text: String,
    pub prepare_audio_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_steps: usize,
    pub audio_ms: u64,
}

/// Strategy used by `OmniP1aFrontModel` when refreshing `TextCache` from compacted history.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvRebuildMode {
    /// Restored `committed_history_checkpoint` and prefilled only the new tail delta.
    Incremental,
    /// Restored `prefix_checkpoint` and prefilled `[optional Session summary] + near window`.
    PrefixRebuild,
    /// Restored `committed_history_checkpoint` (or `prefix_checkpoint` with empty history) with
    /// zero history/prefix token recomputation.
    CheckpointRestore,
    /// Fallback full rebuild from a fresh `TextCache`.
    Full,
}

impl KvRebuildMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Incremental => "incremental",
            Self::PrefixRebuild => "prefix_rebuild",
            Self::CheckpointRestore => "checkpoint_restore",
            Self::Full => "full",
        }
    }
}

/// Observability metrics captured on each KV cache rebuild / checkpoint restore.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KvCompactionStats {
    pub rebuild_mode: KvRebuildMode,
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

/// Versioned snapshot of compacted history and optional `Session summary` supplied to
/// `P1aFrontModel` for two-tier `Conversation checkpoint` planning.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactedHistoryPayload {
    pub entries: Vec<LiveHistoryEntry>,
    pub session_summary: Option<String>,
    pub history_revision: u64,
    pub summary_revision: u64,
}

/// Core 160 ms duplex operating mode of `P1aCoreStepper`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P1aCoreMode {
    Listening,
    Speaking,
}

/// Borrowed reference to one startup-synthesized side-chain backchannel clip.
#[derive(Clone, Copy, Debug)]
pub struct BackchannelClipRef<'a> {
    pub text: &'a str,
    pub pcm_chunks: &'a [Vec<f32>],
    pub frames: &'a [Vec<u32>],
}

/// Complete acoustic and timing statistics recorded once a `ClauseAudio` clause finishes
/// synthesis, powering accurate `clause_emit` telemetry without conflating single-chunk output
/// with full-clause speaking duration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompletedClauseStats {
    pub clause_index: usize,
    pub text: String,
    pub normalized_text: String,
    pub clause_frames: usize,
    pub clause_total_audio_ms: u64,
    pub hit_max_frames: bool,
    pub tts_gen_ms: f64,
    pub pause_after_ms: usize,
}

/// Unified per-160 ms speaking advancement result returned by `P1aFrontModel::advance_speak_chunk`
/// across both `SpeakMode::ClauseAudio` / `ExternalStream` and `SpeakMode::Interleaved`.
#[derive(Clone, Debug, Default)]
pub struct SpeakStepResult {
    /// Spoken text delta emitted during this 160 ms chunk.
    pub text: String,
    /// Decoded 24 kHz PCM chunk (populated directly by `SpeakMode::ClauseAudio`).
    pub pcm_24k: Option<Vec<f32>>,
    /// Raw 12-codebook audio frames (populated by `SpeakMode::Interleaved`).
    pub audio_frames: Vec<Vec<u32>>,
    /// Number of speech frames generated in this step (counted in both modes).
    pub audio_frame_count: usize,
    /// Cumulative speech frames generated so far in the current assistant turn.
    pub turn_audio_frames: usize,
    /// True when the utterance reached natural EOS (and clause queue drained).
    pub turn_done: bool,
    /// True when `max_asst_audio_frames_per_turn` cap was reached (and clause queue drained).
    pub hit_max_frames: bool,
    /// True when `<|im_end|>` has already been emitted into the main KV-cache.
    pub close_with_reopen: bool,
    /// Optional TTFA measurement populated only when `measure_ttfa_t0.is_some()`.
    pub ttfa: Option<P1aTurnTtfa>,
    /// Populated when `tools_enabled == true` and the first generated assistant token hits
    /// `<tool_call>` (`125019`): contains raw XML decoded with `skip_special_tokens=false`
    /// while skipping TTS entirely.
    pub tool_call_xml: Option<String>,
    /// Exact full-clause acoustic & timing stats for any `ClauseAudio` clauses completed in this step.
    pub completed_clauses: Vec<CompletedClauseStats>,
    /// True when this step was produced by `ClauseAudio` / `ExternalStream` (where `clause_emit`
    /// reports completed-clause totals rather than partial chunk text).
    pub is_clause_audio_chunk: bool,
    /// Number of clauses started in the active speaking turn (`ClauseAudio` telemetry).
    pub clause_index: usize,
}

/// Encoded 160 ms causal user audio chunk returned by [`P1aFrontModel::encode_audio_chunk`].
#[derive(Clone, Debug)]
pub struct EncodedAudioChunk<E> {
    /// Opaque causal 2-token user audio embedding.
    pub embed: E,
    /// Optional mean-pooled `f32` embedding vector for `BargeInGateV2` (populated iff
    /// `include_barge_mean == true`).
    pub mean_f32: Option<Vec<f32>>,
}

/// Coarse-grained session and `Conversation checkpoint` lifecycle operation applied by
/// [`P1aFrontModel::apply_checkpoint`].
#[derive(Clone, Debug)]
pub enum FrontCheckpointOp<'a> {
    /// Resets main KV-cache to the active prefill prompt, primes the causal audio encoder with
    /// 80 ms of silence, and resets sampling/speaking sub-states.
    ResetSession { seed: u64, audio_temperature: f32 },
    /// Rebuilds the main KV-cache back to the active system+user prefill prompt without
    /// tearing down the causal audio stream.
    ResetPrefill,
    /// Restores or incrementally updates the two-tier `Conversation checkpoint` from a
    /// versioned [`CompactedHistoryPayload`].
    Compact {
        payload: &'a CompactedHistoryPayload,
        reprime_audio_encoder: bool,
    },
    /// Stashes accumulated listening-phase audio embeddings for zero-reencode pre-speak ASR
    /// without opening a speaking turn.
    StashPreSpeakAudio,
}

/// Coarse-grained speaking turn launch descriptor passed to [`P1aFrontModel::begin_speak`].
#[derive(Clone, Debug)]
pub enum SpeakTurnRequest<'a> {
    /// Closes the continuous listening user span and opens a local No-Think assistant turn.
    Model {
        speak_mode: SpeakMode,
        clause_cfg: ClauseAudioConfig,
    },
    /// Restores/compacts history ending with `<tool_response>` or a `PendingAnnouncement`
    /// and opens immediate local assistant speaking.
    ToolResponse {
        payload: &'a CompactedHistoryPayload,
        speak_mode: SpeakMode,
        clause_cfg: ClauseAudioConfig,
    },
    /// Restores no-tools compacted history with a pending pure-text user turn and opens
    /// direct local assistant speaking.
    DirectText {
        payload: &'a CompactedHistoryPayload,
        user_text: &'a str,
        speak_mode: SpeakMode,
        clause_cfg: ClauseAudioConfig,
    },
    /// Opens an isolated pure-`audio` `ClauseAudio` TTS stream (e.g. foreground
    /// `Model escalation`) without mutating main KV-cache, optionally queuing `initial_clause`.
    ExternalStream {
        clause_cfg: ClauseAudioConfig,
        initial_clause: Option<&'a str>,
    },
}

/// Streaming input pushed into an active isolated `ExternalStream` turn via
/// [`P1aFrontModel::feed_external_stream`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalStreamInput<'a> {
    /// Appends one clause to the active external `ClauseAudio` TTS queue.
    Clause(&'a str),
    /// Marks upstream stream EOF so the turn finishes with `UTTERANCE_EOS` once drained.
    Finish,
}

/// Explicit Soft-Duck observation phase carried by [`SpeakAdvanceRequest`].
///
/// Invariant: during `Ducked` or `Resuming`, the `Front model` MUST preserve active speaking
/// state, buffered clauses, and main KV-cache completely intact (zero flush, zero KV mutation,
/// zero turn abort).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SoftDuckState {
    #[default]
    Normal,
    /// `160 ms` Soft-Duck (`-18 dB`) observation window while `Speaker gate` verifies owner.
    Ducked,
    /// `Speaker gate` rejected non-owner / video / transient noise and restored unity gain.
    Resuming,
}

/// Per-160 ms speaking advancement parameters passed to [`P1aFrontModel::advance_speak_chunk`].
#[derive(Clone, Copy, Debug)]
pub struct SpeakAdvanceRequest {
    pub speak_mode: SpeakMode,
    pub clause_cfg: ClauseAudioConfig,
    pub max_asst_audio_frames_per_turn: usize,
    pub audio_temperature: f32,
    pub measure_ttfa_t0: Option<Instant>,
    pub soft_duck: SoftDuckState,
}

/// KV-cache transition requested atomically when terminating a speaking turn via
/// [`P1aFrontModel::finish_speak`].
#[derive(Clone, Debug)]
pub enum SpeakEndKvAction<'a> {
    /// Closes the completed local assistant turn and reopens the continuous listening span.
    CloseSpeakingTurn { close_with_reopen: bool },
    /// Reopens the continuous listening span after interrupting a local speaking turn on the
    /// existing KV-cache (offline `eval-p1a` path).
    ReopenListening,
    /// Clears transient speaking state without mutating main KV-cache (deferred compaction).
    DeferCompaction,
    /// Clears speaking state and immediately restores/compacts `Conversation checkpoint`.
    CompactNow {
        payload: &'a CompactedHistoryPayload,
        reprime_audio_encoder: bool,
    },
}

/// Terminal disposition passed to [`P1aFrontModel::finish_speak`], explicitly separating
/// natural turn completion from hard `CommitBargeIn` interruption.
#[derive(Clone, Debug)]
pub enum SpeakEndDisposition<'a> {
    /// Natural completion (`UTTERANCE_EOS`, `UTTERANCE_MAXLEN_STOP`, or `<tool_call>` boundary).
    NaturalEnd { kv_action: SpeakEndKvAction<'a> },
    /// Hard interruption (`YIELD_BARGE_IN` or explicit external stream cancel): immediately
    /// aborts active local or external TTS, flushes unplayed PCM/clauses, returns exact
    /// emitted spoken prefix, cleans speaking context, and applies `kv_action`.
    CommitBargeIn {
        speak_mode: SpeakMode,
        kv_action: SpeakEndKvAction<'a>,
    },
}

/// Result returned by [`P1aFrontModel::finish_speak`].
#[derive(Clone, Debug, Default)]
pub struct SpeakEndOutcome {
    /// Unplayed 24 kHz PCM samples flushed by `CommitBargeIn`.
    pub flushed_samples: usize,
    /// Exact spoken text emitted by the front model during the terminated turn.
    pub spoken_prefix: String,
    /// Optional KV compaction telemetry when `kv_action` restored/compacted a checkpoint.
    pub kv_compaction: Option<KvCompactionStats>,
}

/// Narrow 11-method `Front model` domain seam consumed by `P1aCoreStepper` (`ADR-0025 #04`).
///
/// Production code implements this over compiled Metal/CPU `OmniModel` (`OmniP1aFrontModel`);
/// weight-free tests implement it purely in memory (`InMemoryP1aFrontModel`).
pub trait P1aFrontModel {
    /// Opaque causal 160 ms user audio embedding (`[1, 2, hidden_size]` on device in production).
    type AudioEmbed: Clone;

    /// Synchronizes asynchronous accelerator execution before/after chunk timing boundaries.
    fn sync_device(&self) -> Result<()>;

    /// Encodes one 160 ms (2,560-sample @ 16 kHz) user PCM chunk into a 2-token causal embedding,
    /// optionally computing its mean-pooled `f32` vector for `BargeInGateV2`.
    fn encode_audio_chunk(
        &mut self,
        pcm_16k: &[f32],
        is_last: bool,
        include_barge_mean: bool,
    ) -> Result<EncodedAudioChunk<Self::AudioEmbed>>;

    /// Appends one 2-token user audio embedding to the main KV-cache under `ADR-0020`
    /// `P1aContinuous` (zero control tokens) and returns the last-position LM hidden vector `h_t`.
    fn step_listening_audio(&mut self, embed: &Self::AudioEmbed) -> Result<Vec<f32>>;

    /// Applies a coarse-grained session / `Conversation checkpoint` lifecycle operation
    /// (`ResetSession`, `ResetPrefill`, `Compact`, or `StashPreSpeakAudio`).
    fn apply_checkpoint(&mut self, op: FrontCheckpointOp<'_>) -> Result<Option<KvCompactionStats>>;

    /// Opens a speaking turn (`Model`, `ToolResponse`, `DirectText`, or isolated `ExternalStream`),
    /// returning any resulting [`KvCompactionStats`] directly.
    fn begin_speak(&mut self, request: SpeakTurnRequest<'_>) -> Result<Option<KvCompactionStats>>;

    /// Appends a clause or marks stream EOF on an active isolated `ExternalStream` TTS turn.
    fn feed_external_stream(&mut self, _input: ExternalStreamInput<'_>) -> Result<bool> {
        Ok(false)
    }

    /// Advances the active speaking turn (local `Model` or isolated `ExternalStream`) by one
    /// 160 ms chunk, preserving active speaking state and KV intact during `SoftDuckState::Ducked`
    /// and `SoftDuckState::Resuming`.
    fn advance_speak_chunk(&mut self, request: SpeakAdvanceRequest) -> Result<SpeakStepResult>;

    /// Terminates an active speaking turn under either natural completion (`NaturalEnd`) or hard
    /// interruption (`CommitBargeIn` — immediately aborts active TTS, returns flushed samples and
    /// exact emitted spoken prefix, cleans speaking context, and applies the KV transition).
    fn finish_speak(&mut self, disposition: SpeakEndDisposition<'_>) -> Result<SpeakEndOutcome>;

    /// Returns the `cursor`-th startup-cached side-chain backchannel clip (wrapping modulo
    /// available clip count), or `None` when no clips are loaded.
    fn next_backchannel_clip(
        &self,
        cursor: usize,
        speak_mode: SpeakMode,
    ) -> Option<BackchannelClipRef<'_>>;

    /// Runs isolated post-turn ASR on captured 16 kHz user PCM (or stashed listening embeddings)
    /// without mutating main KV-cache.
    fn transcribe_user_turn(
        &mut self,
        pcm_16k: &[f32],
        _max_tokens: usize,
    ) -> Result<AsrTranscriptionOutput> {
        let audio_ms = ((pcm_16k.len() as u64) * 1000) / u64::from(AUDIO_IN_SAMPLE_RATE);
        Ok(AsrTranscriptionOutput {
            audio_ms,
            ..AsrTranscriptionOutput::default()
        })
    }

    /// Atomically reloads the active [`ExecutionHarness`] on the exclusive worker thread,
    /// refreshing prefix checkpoints, side-chain backchannel clips, and pre-warmed filler clips.
    /// Implementations must leave all active state untouched if any step fails.
    fn reload_execution_harness(
        &mut self,
        harness: Arc<ExecutionHarness>,
        _tool_defs: Option<Vec<Value>>,
        _prewarm_tool_fillers: bool,
        _seed: u64,
        run_spec: &P1aRunSpec,
    ) -> Result<HarnessReloadArtifacts> {
        let clause_audio_cfg = resolve_effective_clause_audio_config(&harness, run_spec);
        Ok(HarnessReloadArtifacts {
            harness,
            clause_audio_cfg,
            tool_filler_clips: Vec::new(),
            thinking_filler_clips: Vec::new(),
            prefix_revision: 1,
            backchannel_clip_count: 0,
        })
    }
}

/// Artifacts returned by [`P1aFrontModel::reload_execution_harness`] after atomically
/// refreshing policy-dependent prefix checkpoints, side-chain backchannels, and filler clips.
#[derive(Clone, Debug)]
pub struct HarnessReloadArtifacts {
    pub harness: Arc<ExecutionHarness>,
    pub clause_audio_cfg: ClauseAudioConfig,
    pub tool_filler_clips: Vec<Vec<i16>>,
    pub thinking_filler_clips: Vec<Vec<i16>>,
    pub prefix_revision: u64,
    pub backchannel_clip_count: usize,
}

/// Computes the effective [`ClauseAudioConfig`] by merging `harness` defaults with any explicit
/// non-default CLI clause-budget overrides carried in `run_spec`.
pub(crate) fn resolve_effective_clause_audio_config(
    harness: &ExecutionHarness,
    run_spec: &P1aRunSpec,
) -> ClauseAudioConfig {
    let mut clause_cfg = harness.clause_audio_config();
    let spec_clause_cfg = run_spec.clause_audio_config();
    if spec_clause_cfg.first_clause_max_chars != DEFAULT_FIRST_CLAUSE_MAX_CHARS {
        clause_cfg.first_clause_max_chars = spec_clause_cfg.first_clause_max_chars;
    }
    if spec_clause_cfg.clause_max_chars != DEFAULT_CLAUSE_MAX_CHARS {
        clause_cfg.clause_max_chars = spec_clause_cfg.clause_max_chars;
    }
    clause_cfg
}

/// Gate-scoring seam consumed by `P1aCoreStepper`.
///
/// Implemented directly for `P1aGatesV2` / `&P1aGatesV2` in production and by
/// `DirectProbGateScorer` in weight-free state-machine tests.
pub trait P1aGateScorer {
    fn config(&self) -> &P1aGateConfigV2;
    fn listen_state_dim(&self) -> usize;
    fn barge_state_dim(&self) -> usize;
    fn score_listen(
        &self,
        h_lm: &[f32],
        a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])>;
    fn score_barge(
        &self,
        e_enc: &[f32],
        a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        extra: &[f32; BARGE_EXTRA_DIM],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])>;
}

impl P1aGateScorer for P1aGatesV2 {
    fn config(&self) -> &P1aGateConfigV2 {
        &self.config
    }

    fn listen_state_dim(&self) -> usize {
        self.listen.gru_dim
    }

    fn barge_state_dim(&self) -> usize {
        self.barge.gru_dim
    }

    fn score_listen(
        &self,
        h_lm: &[f32],
        a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        self.listen.step(h_lm, a_feat, state)
    }

    fn score_barge(
        &self,
        e_enc: &[f32],
        a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        extra: &[f32; BARGE_EXTRA_DIM],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        self.barge.step(e_enc, a_feat, extra, state)
    }
}

impl P1aGateScorer for Arc<P1aGatesV2> {
    fn config(&self) -> &P1aGateConfigV2 {
        &self.config
    }

    fn listen_state_dim(&self) -> usize {
        self.listen.gru_dim
    }

    fn barge_state_dim(&self) -> usize {
        self.barge.gru_dim
    }

    fn score_listen(
        &self,
        h_lm: &[f32],
        a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        self.listen.step(h_lm, a_feat, state)
    }

    fn score_barge(
        &self,
        e_enc: &[f32],
        a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        extra: &[f32; BARGE_EXTRA_DIM],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        self.barge.step(e_enc, a_feat, extra, state)
    }
}

impl P1aGateScorer for &P1aGatesV2 {
    fn config(&self) -> &P1aGateConfigV2 {
        &self.config
    }

    fn listen_state_dim(&self) -> usize {
        self.listen.gru_dim
    }

    fn barge_state_dim(&self) -> usize {
        self.barge.gru_dim
    }

    fn score_listen(
        &self,
        h_lm: &[f32],
        a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        self.listen.step(h_lm, a_feat, state)
    }

    fn score_barge(
        &self,
        e_enc: &[f32],
        a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        extra: &[f32; BARGE_EXTRA_DIM],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        self.barge.step(e_enc, a_feat, extra, state)
    }
}

/// Listening idle-lead directive returned by `LiveTurnController::before_listening_lm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListeningPreAction {
    Normal,
    PauseKvWrites,
    ResetPrefillCache {
        event_name: &'static str,
        reset_acoustic_turn: bool,
    },
    /// Restores `TextCache` from `committed_history_checkpoint` + listening reopen suffix.
    RestoreCommittedCheckpoint {
        event_name: Option<&'static str>,
        reset_acoustic_turn: bool,
        reset_listen_gate: bool,
    },
    ResumeWithPreRoll,
}

/// KV-cache transition directive returned by `LiveTurnController` when a speaking turn ends
/// naturally (`UTTERANCE_EOS` / `UTTERANCE_MAXLEN_STOP`) or via `YIELD_BARGE_IN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnEndKvAction {
    /// Default offline behavior: close/reopen the continuous user span on the existing KV-cache.
    CloseSpeakingTurn,
    /// Defer KV rebuild to post-turn ASR compaction.
    DeferCompaction,
    /// Immediately rebuild the main KV-cache from `LiveTurnController::compacted_history_payload()`.
    CompactNow { reprime_audio_encoder: bool },
}

/// Speaking turn origin passed to `LiveTurnController::on_speaking_started`.
#[derive(Clone, Debug)]
pub enum SpeakStartContext<'a> {
    /// Normal listening-gate `SPEAK_ONSET` opening a 2B `Front model` turn.
    ModelTurn,
    /// External streaming `ClauseAudio` turn (e.g. foreground `Model escalation`).
    ExternalStream {
        turn_epoch: u64,
        user_text: &'a str,
        source: &'a str,
    },
    /// Proactive spoken delivery of a dequeued `PendingAnnouncement`.
    BackgroundAnnouncement {
        announcement: &'a PendingAnnouncement,
    },
    /// Second-round spoken delivery after a foreground tool call completes.
    ToolResponse {
        call_id: &'a str,
        user_text: &'a str,
        tool_call_xml: &'a str,
        trimmed_response: &'a str,
    },
    /// Direct pure-text spoken fallback when a misfired tool call is suppressed or routed direct.
    DirectUserText { user_text: &'a str },
    /// Pre-cached echo-guarded thinking/tool filler playback.
    Filler,
}

/// Active speaking kind interrupted by `YIELD_BARGE_IN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BargeInTarget<'a> {
    Model,
    ExternalStream { turn_epoch: u64, source: &'a str },
    Filler,
}

/// Outcome returned by `LiveTurnController::on_barge_in_yield`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BargeInYieldOutcome {
    pub kv_action: TurnEndKvAction,
    /// Non-empty spoken prefix captured before clearing state on barge-in.
    pub spoken_prefix: String,
    /// Canonical interrupted source label (`"model"`, `"external_stream"`, `"filler"`,
    /// or `"background_announcement"`).
    pub interrupted_source: &'static str,
}

/// Explicit cancellation signal emitted when `YIELD_BARGE_IN` interrupts an active external
/// streaming speak turn (e.g. foreground `Model escalation`) so the server can immediately abort
/// the upstream SSE HTTP stream.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalSpeakCancellation {
    pub turn_epoch: u64,
    pub source: String,
    pub spoken_prefix: String,
}

#[derive(Clone, Debug)]
enum ActiveSpeakKind {
    Model,
    ExternalStream {
        turn_epoch: u64,
        source: String,
    },
    Filler {
        #[allow(dead_code)]
        turn_epoch: u64,
        pending_chunks: VecDeque<Vec<f32>>,
    },
}

enum SpeakLaunchSpec<'a> {
    ExternalStream {
        turn_epoch: u64,
        user_text: &'a str,
        source: &'a str,
        initial_clause: Option<&'a str>,
    },
    BackgroundAnnouncement {
        announcement: PendingAnnouncement,
    },
    ToolResponse {
        call_id: &'a str,
        user_text: &'a str,
        tool_call_xml: &'a str,
        trimmed_response: &'a str,
    },
    DirectUserText {
        user_text: &'a str,
    },
}

struct StepAccum {
    is_silent: bool,
    decision_kind: ChunkDecisionKind,
    spoken_text: String,
    audio_frames: Vec<Vec<u32>>,
    audio_pcm_24k: Option<Vec<f32>>,
    audio_frame_count: usize,
    events: Vec<Value>,
    ttfa: Option<P1aTurnTtfa>,
    kv_compacted: bool,
    kv_compaction: Option<KvCompactionStats>,
    tool_call_xml: Option<String>,
    completed_clauses: Vec<CompletedClauseStats>,
    is_clause_audio_chunk: bool,
    lm_ms_acc: f64,
    has_lm_ms: bool,
    kv_ms_acc: f64,
    has_kv_ms: bool,
}

impl StepAccum {
    fn add_lm_ms(&mut self, ms: f64) {
        self.lm_ms_acc += ms;
        self.has_lm_ms = true;
    }

    fn add_kv_ms(&mut self, ms: f64) {
        self.kv_ms_acc += ms;
        self.has_kv_ms = true;
    }

    fn to_stage_timings(&self, encode_ms: Option<f64>) -> ChunkStageTimings {
        let kv_ms = if self.has_kv_ms {
            Some(round3(self.kv_ms_acc))
        } else {
            self.kv_compaction.map(|s| s.rebuild_ms)
        };
        ChunkStageTimings {
            encode_ms,
            lm_ms: self.has_lm_ms.then(|| round3(self.lm_ms_acc)),
            kv_ms,
        }
    }
}

impl Default for StepAccum {
    fn default() -> Self {
        Self {
            is_silent: true,
            decision_kind: ChunkDecisionKind::Silent,
            spoken_text: String::new(),
            audio_frames: Vec::new(),
            audio_pcm_24k: None,
            audio_frame_count: 0,
            events: Vec::new(),
            ttfa: None,
            kv_compacted: false,
            kv_compaction: None,
            tool_call_xml: None,
            completed_clauses: Vec::new(),
            is_clause_audio_chunk: false,
            lm_ms_acc: 0.0,
            has_lm_ms: false,
            kv_ms_acc: 0.0,
            has_kv_ms: false,
        }
    }
}

/// Structured output emitted for every 160 ms chunk stepped through `P1aCoreStepper`.
#[derive(Clone, Debug)]
pub struct P1aStepOutput {
    pub chunk_index: u64,
    pub was_listening: bool,
    pub mode_after: P1aCoreMode,
    pub is_silent: bool,
    pub decision_kind: ChunkDecisionKind,
    pub spoken_text: String,
    pub audio_frames: Vec<Vec<u32>>,
    pub audio_pcm_24k: Option<Vec<f32>>,
    pub audio_frame_count: usize,
    pub flush_playback: bool,
    pub events: Vec<Value>,
    pub ttfa: Option<P1aTurnTtfa>,
    pub p_bc: f32,
    pub p_spk: f32,
    pub p_barge: f32,
    pub rms_db: f32,
    pub snr_db: f32,
    pub is_speech: bool,
    pub echo_corr: f32,
    pub echo_resid_rms_db: f32,
    pub echo_suppressed: bool,
    pub kv_compacted: bool,
    pub kv_compaction: Option<KvCompactionStats>,
    pub gate_latency_ms: Option<f64>,
    pub latency_ms: f64,
    pub stage_timings: ChunkStageTimings,
    pub tool_call_xml: Option<String>,
    pub cancelled_external_speak: Option<ExternalSpeakCancellation>,
    /// Populated with onset `h_t` hidden state vector when `pre_speak_intercept` intercepts
    /// `SPEAK_ONSET` (`PRE_SPEAK_ROUTE_ONSET`) before opening a 2B speaking turn.
    pub pre_speak_onset_h_t: Option<Vec<f32>>,
    /// Exact completed-clause acoustic & timing stats for `ClauseAudio` clauses finished in this step.
    pub completed_clauses: Vec<CompletedClauseStats>,
    /// True when this step was produced by `ClauseAudio` / `ExternalStream`.
    pub is_clause_audio_chunk: bool,
    /// Queued 24 kHz PCM samples flushed on `YIELD_BARGE_IN`.
    pub barge_in_flushed_samples: usize,
    /// Canonical source interrupted by `YIELD_BARGE_IN` (`"model"`, `"external_stream"`,
    /// `"filler"`, or `"background_announcement"`).
    pub barge_in_interrupted_source: Option<&'static str>,
    /// Assistant spoken prefix captured before clearing state on `YIELD_BARGE_IN`.
    pub barge_in_spoken_prefix: Option<String>,
    /// Optional playback gain directive (`SoftDuck` / `Resume` / `RestoreUnity`) emitted on this step.
    pub playback_gain: Option<PlaybackGainDirective>,
    /// Immutable per-chunk acoustic front-end diagnostic trace.
    pub acoustic_trace: AcousticTrace,
}

/// Unified 160 ms `P1aContinuous` core state machine parameterized strictly over a
/// `P1aFrontModel` inference adapter and a `P1aGateScorer`.
///
/// Directly owns [`AcousticFrontEnd`] and concrete `Option<LiveTurnController>` (`None` for
/// offline `eval-p1a`; `Some(...)` for real-time sessions).
pub struct P1aCoreStepper<M, G>
where
    M: P1aFrontModel,
    G: P1aGateScorer,
{
    front: M,
    gates: G,
    acoustic: AcousticFrontEnd,
    live_turn: Option<LiveTurnController>,
    speak_mode: SpeakMode,
    clause_audio_cfg: ClauseAudioConfig,
    audio_temperature: f32,
    listen_state: Vec<f32>,
    barge_state: Vec<f32>,
    listen_sm: P1aListenStateMachine,
    barge_sm: P1aBargeStateMachine,
    mode: P1aCoreMode,
    speak_kind: ActiveSpeakKind,
    pending_user_audio: VecDeque<M::AudioEmbed>,
    pending_user_ac: VecDeque<[f32; ACOUSTIC_FEAT_DIM_V2]>,
    idle_pre_roll: VecDeque<(M::AudioEmbed, [f32; ACOUSTIC_FEAT_DIM_V2])>,
    bc_pending_chunks_left: usize,
    bc_pending_frames: Vec<Vec<u32>>,
    bc_pending_pcm: VecDeque<Vec<f32>>,
    bc_clip_cursor: usize,
    pure_silent_listen_chunks: usize,
    speaking_elapsed_chunks: usize,
    continuous_idle_ms: u64,
    pre_speak_intercept: bool,
    last_clause_index: usize,
}

impl<M, G> P1aCoreStepper<M, G>
where
    M: P1aFrontModel,
    G: P1aGateScorer,
{
    /// Creates an offline `P1aCoreStepper` with `CaptureProfile::OfflineBypass` and `live_turn = None`,
    /// initializing the front model session (prefill + 80 ms audio encoder priming).
    pub fn new(
        front: M,
        gates: G,
        speak_mode: SpeakMode,
        clause_audio_cfg: ClauseAudioConfig,
        seed: u64,
        audio_temperature: f32,
    ) -> Result<Self> {
        Self::new_with_frontend(
            front,
            gates,
            AcousticFrontEnd::new(CaptureProfile::OfflineBypass),
            None,
            speak_mode,
            clause_audio_cfg,
            seed,
            audio_temperature,
        )
    }

    /// Creates a live `P1aCoreStepper` directly owning `acoustic: AcousticFrontEnd` and a
    /// concrete [`LiveTurnController`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_live(
        front: M,
        gates: G,
        acoustic: AcousticFrontEnd,
        live_turn: LiveTurnController,
        speak_mode: SpeakMode,
        clause_audio_cfg: ClauseAudioConfig,
        seed: u64,
        audio_temperature: f32,
    ) -> Result<Self> {
        Self::new_with_frontend(
            front,
            gates,
            acoustic,
            Some(live_turn),
            speak_mode,
            clause_audio_cfg,
            seed,
            audio_temperature,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_frontend(
        front: M,
        gates: G,
        acoustic: AcousticFrontEnd,
        live_turn: Option<LiveTurnController>,
        speak_mode: SpeakMode,
        clause_audio_cfg: ClauseAudioConfig,
        seed: u64,
        audio_temperature: f32,
    ) -> Result<Self> {
        let listen_state = vec![0.0_f32; gates.listen_state_dim()];
        let barge_state = vec![0.0_f32; gates.barge_state_dim()];
        let ring_cap = acoustic
            .required_barge_ring_capacity()
            .max(BARGE_RING_CAPACITY);
        let mut stepper = Self {
            front,
            gates,
            acoustic,
            live_turn,
            speak_mode,
            clause_audio_cfg,
            audio_temperature: audio_temperature.clamp(0.0, 2.0),
            listen_state,
            barge_state,
            listen_sm: P1aListenStateMachine::default(),
            barge_sm: P1aBargeStateMachine::default(),
            mode: P1aCoreMode::Listening,
            speak_kind: ActiveSpeakKind::Model,
            pending_user_audio: VecDeque::with_capacity(ring_cap + 1),
            pending_user_ac: VecDeque::with_capacity(ring_cap + 1),
            idle_pre_roll: VecDeque::with_capacity(3),
            bc_pending_chunks_left: 0,
            bc_pending_frames: Vec::new(),
            bc_pending_pcm: VecDeque::new(),
            bc_clip_cursor: 0,
            pure_silent_listen_chunks: 0,
            speaking_elapsed_chunks: 0,
            continuous_idle_ms: 0,
            pre_speak_intercept: false,
            last_clause_index: 0,
        };
        stepper.reset(seed, audio_temperature)?;
        Ok(stepper)
    }

    /// Resets the stepper, acoustic front-end, live turn controller, and underlying front model
    /// back to a freshly primed listening state (always restoring unity gain if ducked).
    pub fn reset(&mut self, seed: u64, audio_temperature: f32) -> Result<()> {
        if audio_temperature.is_finite() {
            self.audio_temperature = audio_temperature.clamp(0.0, 2.0);
        }
        let _ = self
            .front
            .apply_checkpoint(FrontCheckpointOp::ResetSession {
                seed,
                audio_temperature: self.audio_temperature,
            })?;
        let _ = self.acoustic.reset_session();
        self.listen_state.fill(0.0);
        self.barge_state.fill(0.0);
        self.listen_sm = P1aListenStateMachine::default();
        self.barge_sm = P1aBargeStateMachine::default();
        self.mode = P1aCoreMode::Listening;
        self.speak_kind = ActiveSpeakKind::Model;
        self.pending_user_audio.clear();
        self.pending_user_ac.clear();
        self.idle_pre_roll.clear();
        self.bc_pending_chunks_left = 0;
        self.bc_pending_frames.clear();
        self.bc_pending_pcm.clear();
        self.bc_clip_cursor = 0;
        self.pure_silent_listen_chunks = 0;
        self.speaking_elapsed_chunks = 0;
        self.continuous_idle_ms = 0;
        self.last_clause_index = 0;
        if let Some(ref mut lt) = self.live_turn {
            lt.on_reset();
        }
        Ok(())
    }

    /// Dynamic barge-in replay ring capacity (`3` without `Speaker gate`; `>= 6` = `960 ms` with `Speaker gate`).
    pub fn barge_ring_capacity(&self) -> usize {
        self.acoustic
            .required_barge_ring_capacity()
            .max(BARGE_RING_CAPACITY)
    }

    pub fn acoustic(&self) -> &AcousticFrontEnd {
        &self.acoustic
    }

    pub fn acoustic_mut(&mut self) -> &mut AcousticFrontEnd {
        &mut self.acoustic
    }

    pub fn live_turn(&self) -> Option<&LiveTurnController> {
        self.live_turn.as_ref()
    }

    pub fn live_turn_mut(&mut self) -> Option<&mut LiveTurnController> {
        self.live_turn.as_mut()
    }

    pub fn mode(&self) -> P1aCoreMode {
        self.mode
    }

    pub fn speak_mode(&self) -> SpeakMode {
        self.speak_mode
    }

    pub fn clause_audio_config(&self) -> ClauseAudioConfig {
        self.clause_audio_cfg
    }

    /// Atomically reloads the [`ExecutionHarness`] through the front-model seam and updates
    /// `clause_audio_cfg` only after all front-model checkpoints and audio caches succeed.
    pub fn reload_execution_harness(
        &mut self,
        harness: Arc<ExecutionHarness>,
        tool_defs: Option<Vec<Value>>,
        prewarm_tool_fillers: bool,
        seed: u64,
        run_spec: &P1aRunSpec,
    ) -> Result<HarnessReloadArtifacts> {
        let artifacts = self.front.reload_execution_harness(
            harness,
            tool_defs,
            prewarm_tool_fillers,
            seed,
            run_spec,
        )?;
        self.clause_audio_cfg = artifacts.clause_audio_cfg;
        Ok(artifacts)
    }

    pub fn audio_temperature(&self) -> f32 {
        self.audio_temperature
    }

    pub fn set_audio_temperature(&mut self, temp: f32) {
        if temp.is_finite() {
            self.audio_temperature = temp.clamp(0.0, 2.0);
        }
    }

    pub fn set_pre_speak_intercept(&mut self, enabled: bool) {
        self.pre_speak_intercept = enabled;
    }

    pub fn pre_speak_intercept(&self) -> bool {
        self.pre_speak_intercept
    }

    pub fn front(&self) -> &M {
        &self.front
    }

    pub fn front_mut(&mut self) -> &mut M {
        &mut self.front
    }

    pub fn acoustic_state(&self) -> &CausalAcousticStateV2 {
        self.acoustic.acoustic_state()
    }

    pub fn pending_barge_ring_len(&self) -> usize {
        self.pending_user_audio.len()
    }

    pub fn continuous_idle_ms(&self) -> u64 {
        self.continuous_idle_ms
    }

    pub fn is_external_speaking(&self) -> bool {
        self.mode == P1aCoreMode::Speaking
            && matches!(self.speak_kind, ActiveSpeakKind::ExternalStream { .. })
    }

    pub fn is_filler_speaking(&self) -> bool {
        self.mode == P1aCoreMode::Speaking
            && matches!(self.speak_kind, ActiveSpeakKind::Filler { .. })
    }

    pub fn active_external_speak_epoch(&self) -> Option<u64> {
        if self.mode == P1aCoreMode::Speaking
            && let ActiveSpeakKind::ExternalStream { turn_epoch, .. } = self.speak_kind
        {
            Some(turn_epoch)
        } else {
            None
        }
    }

    pub fn clause_index(&self) -> usize {
        self.last_clause_index
    }

    pub fn sync_device(&self) -> Result<()> {
        self.front.sync_device()
    }

    /// Runs isolated post-turn ASR through the mounted `P1aFrontModel`.
    pub fn transcribe_user_turn_pcm_16k(
        &mut self,
        pcm_16k: &[f32],
        max_tokens: usize,
    ) -> Result<AsrTranscriptionOutput> {
        self.front.transcribe_user_turn(pcm_16k, max_tokens)
    }

    fn compacted_history_payload(&self) -> CompactedHistoryPayload {
        self.live_turn
            .as_ref()
            .map(LiveTurnController::compacted_history_payload)
            .unwrap_or_default()
    }

    fn emit_live_backchannel_pcm(&self) -> bool {
        self.live_turn.is_some()
    }

    fn use_offline_idle_compact(&self) -> bool {
        self.live_turn.is_none()
    }

    fn commit_step_audio_reference(&mut self, flush_playback: bool, audio_pcm_24k: Option<&[f32]>) {
        if let Some(pcm_24k) = audio_pcm_24k
            && let Some(ref mut lt) = self.live_turn
        {
            lt.record_emitted_audio_samples(pcm_24k.len());
        }
        if flush_playback {
            self.acoustic
                .commit_playback_reference(PlaybackRefUpdate::Flushed);
        } else if let Some(pcm_24k) = audio_pcm_24k
            && !pcm_24k.is_empty()
        {
            self.acoustic
                .commit_playback_reference(PlaybackRefUpdate::PlayedPcm24k(pcm_24k));
        } else {
            self.acoustic
                .commit_playback_reference(PlaybackRefUpdate::Silence {
                    samples_16k: AUDIO_IN_SAMPLES_PER_CHUNK,
                });
        }
    }

    fn enter_speaking_mode(&mut self, speak_kind: ActiveSpeakKind, elapsed_chunks: usize) {
        self.continuous_idle_ms = 0;
        self.bc_pending_chunks_left = 0;
        self.bc_pending_frames.clear();
        self.bc_pending_pcm.clear();
        self.idle_pre_roll.clear();
        self.mode = P1aCoreMode::Speaking;
        self.speak_kind = speak_kind;
        self.speaking_elapsed_chunks = elapsed_chunks;
        self.last_clause_index = 0;
        self.barge_sm.reset();
        self.barge_state.fill(0.0);
        self.pending_user_audio.clear();
        self.pending_user_ac.clear();
        let _ = self.acoustic.take_pending_gain_restore_on_turn_end();
    }

    fn reset_to_listening(&mut self) -> Option<PlaybackGainDirective> {
        self.mode = P1aCoreMode::Listening;
        self.speak_kind = ActiveSpeakKind::Model;
        self.speaking_elapsed_chunks = 0;
        self.barge_sm.reset();
        self.barge_state.fill(0.0);
        self.listen_state.fill(0.0);
        self.listen_sm.reset_turn();
        self.pending_user_audio.clear();
        self.pending_user_ac.clear();
        self.idle_pre_roll.clear();
        self.acoustic.reset_turn(false)
    }

    fn apply_turn_end_kv_action(
        &mut self,
        kv_action: TurnEndKvAction,
        close_with_reopen: bool,
        acc: &mut StepAccum,
    ) -> Result<()> {
        let payload = match kv_action {
            TurnEndKvAction::CompactNow { .. } => Some(self.compacted_history_payload()),
            _ => None,
        };
        let end_kv = match kv_action {
            TurnEndKvAction::CloseSpeakingTurn => {
                SpeakEndKvAction::CloseSpeakingTurn { close_with_reopen }
            }
            TurnEndKvAction::DeferCompaction => SpeakEndKvAction::DeferCompaction,
            TurnEndKvAction::CompactNow {
                reprime_audio_encoder,
            } => SpeakEndKvAction::CompactNow {
                payload: payload.as_ref().expect("compacted payload prepared"),
                reprime_audio_encoder,
            },
        };
        let t_kv = Instant::now();
        let outcome = self
            .front
            .finish_speak(SpeakEndDisposition::NaturalEnd { kv_action: end_kv })?;
        if !matches!(kv_action, TurnEndKvAction::DeferCompaction) {
            acc.add_kv_ms(t_kv.elapsed().as_secs_f64() * 1000.0);
        }
        if matches!(kv_action, TurnEndKvAction::CompactNow { .. }) {
            acc.kv_compacted = true;
            if let Some(stats) = outcome.kv_compaction {
                acc.kv_compaction = Some(stats);
            }
        }
        Ok(())
    }

    fn open_background_announcement_turn(
        &mut self,
        chunk_index: u64,
        announcement: &PendingAnnouncement,
        acc: &mut StepAccum,
    ) -> Result<Instant> {
        if let Some(ref mut lt) = self.live_turn {
            lt.on_speaking_started(SpeakStartContext::BackgroundAnnouncement { announcement });
        }
        let payload = self.compacted_history_payload();
        let t_onset0 = Instant::now();
        let stats = self.front.begin_speak(SpeakTurnRequest::ToolResponse {
            payload: &payload,
            speak_mode: self.speak_mode,
            clause_cfg: self.clause_audio_cfg,
        })?;
        acc.add_kv_ms(t_onset0.elapsed().as_secs_f64() * 1000.0);
        acc.kv_compacted = true;
        acc.kv_compaction = stats;
        acc.events.push(json!({
            "chunk": chunk_index,
            "ms": chunk_index * u64::from(CHUNK_MS),
            "event": "BACKGROUND_ANNOUNCEMENT_ONSET",
            "task_id": announcement.task_id,
            "tool_name": announcement.tool_name,
            "speak_mode": self.speak_mode.as_str(),
        }));
        Ok(t_onset0)
    }

    /// Single shared launch path for all 4 proactive/external/tool/direct speaking entry points.
    fn launch_speaking_entry(
        &mut self,
        chunk_index: u64,
        spec: SpeakLaunchSpec<'_>,
    ) -> Result<P1aStepOutput> {
        self.front.sync_device()?;
        let t_chunk0 = Instant::now();

        let (speak_kind, was_listening, allow_tool_call_xml) = match &spec {
            SpeakLaunchSpec::ExternalStream {
                turn_epoch, source, ..
            } => (
                ActiveSpeakKind::ExternalStream {
                    turn_epoch: *turn_epoch,
                    source: (*source).to_string(),
                },
                true,
                false,
            ),
            SpeakLaunchSpec::BackgroundAnnouncement { .. } => (ActiveSpeakKind::Model, true, true),
            SpeakLaunchSpec::ToolResponse { .. } | SpeakLaunchSpec::DirectUserText { .. } => {
                (ActiveSpeakKind::Model, false, true)
            }
        };

        self.enter_speaking_mode(speak_kind, 0);

        let mut acc = StepAccum::default();
        let t_onset0 = match spec {
            SpeakLaunchSpec::ExternalStream {
                turn_epoch,
                user_text,
                source,
                initial_clause,
            } => {
                if let Some(ref mut lt) = self.live_turn {
                    lt.on_speaking_started(SpeakStartContext::ExternalStream {
                        turn_epoch,
                        user_text,
                        source,
                    });
                }
                let t0 = Instant::now();
                let _ = self.front.begin_speak(SpeakTurnRequest::ExternalStream {
                    clause_cfg: self.clause_audio_cfg,
                    initial_clause,
                })?;
                acc.events.push(json!({
                    "chunk": chunk_index,
                    "ms": chunk_index * u64::from(CHUNK_MS),
                    "event": "EXTERNAL_SPEAK_ONSET",
                    "turn_epoch": turn_epoch,
                    "source": source,
                    "speak_mode": SpeakMode::ClauseAudio.as_str(),
                }));
                t0
            }
            SpeakLaunchSpec::BackgroundAnnouncement { announcement } => {
                self.open_background_announcement_turn(chunk_index, &announcement, &mut acc)?
            }
            SpeakLaunchSpec::ToolResponse {
                call_id,
                user_text,
                tool_call_xml,
                trimmed_response,
            } => {
                if let Some(ref mut lt) = self.live_turn {
                    lt.on_speaking_started(SpeakStartContext::ToolResponse {
                        call_id,
                        user_text,
                        tool_call_xml,
                        trimmed_response,
                    });
                }
                let payload = self.compacted_history_payload();
                let t0 = Instant::now();
                let stats = self.front.begin_speak(SpeakTurnRequest::ToolResponse {
                    payload: &payload,
                    speak_mode: self.speak_mode,
                    clause_cfg: self.clause_audio_cfg,
                })?;
                acc.add_kv_ms(t0.elapsed().as_secs_f64() * 1000.0);
                acc.kv_compacted = true;
                acc.kv_compaction = stats;
                acc.events.push(json!({
                    "chunk": chunk_index,
                    "ms": chunk_index * u64::from(CHUNK_MS),
                    "event": "TOOL_RESPONSE_SPEAK_ONSET",
                    "speak_mode": self.speak_mode.as_str(),
                }));
                t0
            }
            SpeakLaunchSpec::DirectUserText { user_text } => {
                if let Some(ref mut lt) = self.live_turn {
                    lt.on_speaking_started(SpeakStartContext::DirectUserText { user_text });
                }
                let payload = self.compacted_history_payload();
                let t0 = Instant::now();
                let stats = self.front.begin_speak(SpeakTurnRequest::DirectText {
                    payload: &payload,
                    user_text,
                    speak_mode: self.speak_mode,
                    clause_cfg: self.clause_audio_cfg,
                })?;
                acc.add_kv_ms(t0.elapsed().as_secs_f64() * 1000.0);
                acc.kv_compacted = true;
                acc.kv_compaction = stats;
                acc.events.push(json!({
                    "chunk": chunk_index,
                    "ms": chunk_index * u64::from(CHUNK_MS),
                    "event": "SPEAK_ONSET",
                    "speak_mode": self.speak_mode.as_str(),
                }));
                t0
            }
        };

        let playback_gain = self.advance_speaking_and_maybe_finish(
            chunk_index,
            Some(t_onset0),
            SoftDuckState::Normal,
            &mut acc,
        )?;

        self.commit_step_audio_reference(false, acc.audio_pcm_24k.as_deref());
        self.front.sync_device()?;
        let latency_ms = round3(t_chunk0.elapsed().as_secs_f64() * 1000.0);
        let stage_timings = acc.to_stage_timings(None);
        let rms_db = self.acoustic.acoustic_state().prev_rms_db;
        let snr_db = self.acoustic.acoustic_state().last_snr_db;
        let acoustic_trace = AcousticTrace {
            profile: self.acoustic.profile(),
            rms_db,
            snr_db,
            applied_gain_db: self.acoustic.applied_gain_db(),
            playback_gain_db: self.acoustic.active_playback_gain_db(),
            soft_duck_active: self.acoustic.is_soft_duck_active(),
            ..AcousticTrace::default()
        };

        Ok(P1aStepOutput {
            chunk_index,
            was_listening,
            mode_after: self.mode,
            is_silent: acc.is_silent,
            decision_kind: acc.decision_kind,
            spoken_text: acc.spoken_text,
            audio_frames: acc.audio_frames,
            audio_pcm_24k: acc.audio_pcm_24k,
            audio_frame_count: acc.audio_frame_count,
            flush_playback: false,
            events: acc.events,
            ttfa: acc.ttfa,
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.0,
            rms_db,
            snr_db,
            is_speech: false,
            echo_corr: 0.0,
            echo_resid_rms_db: rms_db,
            echo_suppressed: false,
            kv_compacted: acc.kv_compacted,
            kv_compaction: acc.kv_compaction,
            gate_latency_ms: None,
            latency_ms,
            stage_timings,
            tool_call_xml: if allow_tool_call_xml {
                acc.tool_call_xml
            } else {
                None
            },
            cancelled_external_speak: None,
            pre_speak_onset_h_t: None,
            completed_clauses: acc.completed_clauses,
            is_clause_audio_chunk: acc.is_clause_audio_chunk,
            barge_in_flushed_samples: 0,
            barge_in_interrupted_source: None,
            barge_in_spoken_prefix: None,
            playback_gain,
            acoustic_trace,
        })
    }

    /// Starts an external streaming `ClauseAudio` speaking turn (e.g. foreground `Model escalation`)
    /// fenced by `turn_epoch`, seamlessly preempting any active filler playback.
    ///
    /// Returns `Ok(None)` if a non-filler speaking turn is already active.
    pub fn begin_external_speak_step(
        &mut self,
        chunk_index: u64,
        turn_epoch: u64,
        user_text: &str,
        source: &str,
        initial_clause: Option<&str>,
    ) -> Result<Option<P1aStepOutput>> {
        if self.mode == P1aCoreMode::Speaking
            && !matches!(self.speak_kind, ActiveSpeakKind::Filler { .. })
        {
            return Ok(None);
        }
        let filler_tail: Option<Vec<f32>> = match &self.speak_kind {
            ActiveSpeakKind::Filler { pending_chunks, .. }
                if self.mode == P1aCoreMode::Speaking =>
            {
                let xfade_samples = (((AUDIO_OUT_SAMPLE_RATE as f32) * DEFAULT_FILLER_CROSSFADE_MS)
                    / 1000.0)
                    .round() as usize;
                pending_chunks
                    .front()
                    .filter(|c| !c.is_empty())
                    .map(|c| c[..c.len().min(xfade_samples)].to_vec())
            }
            _ => None,
        };
        let mut step = self.launch_speaking_entry(
            chunk_index,
            SpeakLaunchSpec::ExternalStream {
                turn_epoch,
                user_text,
                source,
                initial_clause,
            },
        )?;
        if let (Some(tail), Some(head)) = (filler_tail.as_deref(), step.audio_pcm_24k.as_mut())
            && !head.is_empty()
        {
            crossfade_pcm_transition(
                tail,
                head,
                AUDIO_OUT_SAMPLE_RATE,
                DEFAULT_FILLER_CROSSFADE_MS,
            );
            // Keep DualRefEchoGuard assistant reference aligned with the crossfaded waveform.
            self.acoustic
                .commit_playback_reference(PlaybackRefUpdate::PlayedPcm24k(head.as_slice()));
        }
        Ok(Some(step))
    }

    /// Appends one external Chinese clause iff an external speaking turn is active for `turn_epoch`.
    pub fn push_external_clause(&mut self, turn_epoch: u64, clause_text: &str) -> Result<bool> {
        if self.active_external_speak_epoch() != Some(turn_epoch) {
            return Ok(false);
        }
        self.front
            .feed_external_stream(ExternalStreamInput::Clause(clause_text))
    }

    /// Marks upstream EOF iff an external speaking turn is active for `turn_epoch`.
    pub fn finish_external_stream(&mut self, turn_epoch: u64) -> Result<bool> {
        if self.active_external_speak_epoch() != Some(turn_epoch) {
            return Ok(false);
        }
        self.front.feed_external_stream(ExternalStreamInput::Finish)
    }

    /// Explicitly cancels an active external speaking turn (e.g. upstream SSE timeout/error),
    /// flushing buffered audio, committing any already-spoken prefix, and restoring listening KV
    /// via two-level `Conversation checkpoint`.
    pub fn cancel_external_speak(
        &mut self,
        turn_epoch: u64,
    ) -> Result<Option<ExternalSpeakCancellation>> {
        let source = match &self.speak_kind {
            ActiveSpeakKind::ExternalStream {
                turn_epoch: ep,
                source,
            } if self.mode == P1aCoreMode::Speaking && *ep == turn_epoch => source.clone(),
            _ => return Ok(None),
        };
        let mut spoken_prefix = self
            .live_turn
            .as_mut()
            .map(|lt| lt.on_external_speak_cancelled(turn_epoch))
            .unwrap_or_default();
        let payload = self.compacted_history_payload();
        let outcome = self
            .front
            .finish_speak(SpeakEndDisposition::CommitBargeIn {
                speak_mode: SpeakMode::ClauseAudio,
                kv_action: SpeakEndKvAction::CompactNow {
                    payload: &payload,
                    reprime_audio_encoder: true,
                },
            })?;
        if spoken_prefix.is_empty() && !outcome.spoken_prefix.is_empty() {
            spoken_prefix = outcome.spoken_prefix;
        }

        let _ = self.reset_to_listening();
        self.commit_step_audio_reference(true, None);
        self.front.sync_device()?;

        Ok(Some(ExternalSpeakCancellation {
            turn_epoch,
            source,
            spoken_prefix,
        }))
    }

    /// Starts echo-guarded and barge-in-controlled playback of a pre-cached filler clip when in
    /// `Listening` mode (never clobbers an active speaking turn).
    pub fn start_filler_playback_step(
        &mut self,
        chunk_index: u64,
        turn_epoch: u64,
        chunks_f32: Vec<Vec<f32>>,
    ) -> Result<Option<P1aStepOutput>> {
        if self.mode != P1aCoreMode::Listening {
            return Ok(None);
        }
        let mut queue: VecDeque<Vec<f32>> =
            chunks_f32.into_iter().filter(|c| !c.is_empty()).collect();
        let Some(first_chunk) = queue.pop_front() else {
            return Ok(None);
        };

        self.enter_speaking_mode(
            ActiveSpeakKind::Filler {
                turn_epoch,
                pending_chunks: queue,
            },
            1,
        );
        if let Some(ref mut lt) = self.live_turn {
            lt.on_speaking_started(SpeakStartContext::Filler);
        }
        self.commit_step_audio_reference(false, Some(&first_chunk));

        let events = vec![json!({
            "chunk": chunk_index,
            "ms": chunk_index * u64::from(CHUNK_MS),
            "event": "FILLER_ONSET",
            "turn_epoch": turn_epoch,
        })];
        let rms_db = self.acoustic.acoustic_state().prev_rms_db;
        let snr_db = self.acoustic.acoustic_state().last_snr_db;
        let acoustic_trace = AcousticTrace {
            profile: self.acoustic.profile(),
            rms_db,
            snr_db,
            applied_gain_db: self.acoustic.applied_gain_db(),
            ..AcousticTrace::default()
        };

        Ok(Some(P1aStepOutput {
            chunk_index,
            was_listening: true,
            mode_after: self.mode,
            is_silent: false,
            decision_kind: ChunkDecisionKind::SpeechCont,
            spoken_text: String::new(),
            audio_frames: Vec::new(),
            audio_pcm_24k: Some(first_chunk),
            audio_frame_count: 0,
            flush_playback: false,
            events,
            ttfa: None,
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.0,
            rms_db,
            snr_db,
            is_speech: false,
            echo_corr: 0.0,
            echo_resid_rms_db: rms_db,
            echo_suppressed: false,
            kv_compacted: false,
            kv_compaction: None,
            gate_latency_ms: None,
            latency_ms: 0.0,
            stage_timings: ChunkStageTimings::default(),
            tool_call_xml: None,
            cancelled_external_speak: None,
            pre_speak_onset_h_t: None,
            completed_clauses: Vec::new(),
            is_clause_audio_chunk: false,
            barge_in_flushed_samples: 0,
            barge_in_interrupted_source: None,
            barge_in_spoken_prefix: None,
            playback_gain: None,
            acoustic_trace,
        }))
    }

    /// Registers a filler clip whose first 160 ms chunk was already dispatched to the client while
    /// the GPU worker thread was busy.
    pub fn register_already_emitted_filler(
        &mut self,
        turn_epoch: u64,
        emitted_first_chunk_f32: &[f32],
        remaining_chunks_f32: Vec<Vec<f32>>,
    ) -> bool {
        if self.mode != P1aCoreMode::Listening || emitted_first_chunk_f32.is_empty() {
            return false;
        }
        let queue: VecDeque<Vec<f32>> = remaining_chunks_f32
            .into_iter()
            .filter(|c| !c.is_empty())
            .collect();
        self.enter_speaking_mode(
            ActiveSpeakKind::Filler {
                turn_epoch,
                pending_chunks: queue,
            },
            1,
        );
        if let Some(ref mut lt) = self.live_turn {
            lt.on_speaking_started(SpeakStartContext::Filler);
        }
        self.commit_step_audio_reference(false, Some(emitted_first_chunk_f32));
        true
    }

    /// Returns `true` iff the stepper is currently `Listening` with no pending backchannel chunks.
    pub fn is_listening_ready_for_announcement(&self) -> bool {
        self.mode == P1aCoreMode::Listening && self.bc_pending_chunks_left == 0
    }

    /// Returns `true` iff the session is in `Listening` mode with no active speech, no pending
    /// backchannel chunks, and continuous idle silence `>= 1000 ms`.
    pub fn can_speak_proactive_announcement(&self, external_idle_ms: u64) -> bool {
        self.mode == P1aCoreMode::Listening
            && self.acoustic.acoustic_state().speech_run == 0
            && self.bc_pending_chunks_left == 0
            && self.continuous_idle_ms.max(external_idle_ms) >= PROACTIVE_ANNOUNCEMENT_IDLE_MS
    }

    /// Attempts to dequeue and proactively speak the oldest `PendingAnnouncement` through
    /// `LiveTurnController` when idle criteria are met.
    pub fn try_speak_pending_announcement_step(
        &mut self,
        chunk_index: u64,
        external_idle_ms: u64,
    ) -> Result<Option<P1aStepOutput>> {
        if !self.can_speak_proactive_announcement(external_idle_ms) {
            return Ok(None);
        }
        let idle_ms = self.continuous_idle_ms.max(external_idle_ms);
        let Some(announcement) = self
            .live_turn
            .as_mut()
            .and_then(|lt| lt.try_pop_pending_announcement(idle_ms))
        else {
            return Ok(None);
        };
        self.speak_background_announcement_step(chunk_index, announcement)
            .map(Some)
    }

    /// Rebuilds compacted `TextCache` with a `BackgroundAnnouncement` entry and immediately enters
    /// `Speaking` mode while keeping `BargeInGateV2` + `DualRefEchoGuard` active.
    pub fn speak_background_announcement_step(
        &mut self,
        chunk_index: u64,
        announcement: PendingAnnouncement,
    ) -> Result<P1aStepOutput> {
        self.launch_speaking_entry(
            chunk_index,
            SpeakLaunchSpec::BackgroundAnnouncement { announcement },
        )
    }

    /// Advances the unified `ClauseAudio`/`Interleaved` speaking path by one 160 ms chunk and
    /// transitions back to `Listening` when `turn_done || hit_max_frames` or a `<tool_call>`
    /// XML trigger is detected on the first token.
    ///
    /// Returns `Some(RestoreUnity)` when a Soft-Duck was active at turn completion (gain-must-restore invariant).
    fn advance_speaking_and_maybe_finish(
        &mut self,
        chunk_index: u64,
        measure_ttfa_t0: Option<Instant>,
        soft_duck: SoftDuckState,
        acc: &mut StepAccum,
    ) -> Result<Option<PlaybackGainDirective>> {
        let max_frames = match self.speak_mode {
            SpeakMode::Interleaved => self.gates.config().max_asst_audio_frames_per_turn,
            SpeakMode::ClauseAudio => CLAUSE_AUDIO_SOFT_MAX_TURN_FRAMES,
        };
        let t_lm = Instant::now();
        let step = self.front.advance_speak_chunk(SpeakAdvanceRequest {
            speak_mode: self.speak_mode,
            clause_cfg: self.clause_audio_cfg,
            max_asst_audio_frames_per_turn: max_frames,
            audio_temperature: self.audio_temperature,
            measure_ttfa_t0,
            soft_duck,
        })?;
        acc.add_lm_ms(t_lm.elapsed().as_secs_f64() * 1000.0);
        self.last_clause_index = step.clause_index;

        if let Some(raw_xml) = step.tool_call_xml {
            let kv_action = self
                .live_turn
                .as_mut()
                .map(|lt| lt.on_tool_call_detected(&raw_xml))
                .unwrap_or(TurnEndKvAction::CloseSpeakingTurn);
            self.apply_turn_end_kv_action(kv_action, step.close_with_reopen, acc)?;
            let gain_restore = self.reset_to_listening();
            acc.is_silent = true;
            acc.decision_kind = ChunkDecisionKind::Silent;
            acc.spoken_text.clear();
            acc.audio_frames.clear();
            acc.audio_pcm_24k = None;
            acc.audio_frame_count = 0;
            acc.tool_call_xml = Some(raw_xml);
            acc.events.push(json!({
                "chunk": chunk_index,
                "ms": chunk_index * u64::from(CHUNK_MS),
                "event": "TOOL_CALL_DETECTED",
            }));
            return Ok(gain_restore);
        }

        if let Some(mut ttfa) = step.ttfa {
            ttfa.chunk = chunk_index;
            acc.ttfa = Some(ttfa);
        }

        let has_audio =
            step.pcm_24k.as_ref().is_some_and(|p| !p.is_empty()) || !step.audio_frames.is_empty();
        if has_audio || !step.text.is_empty() {
            acc.is_silent = false;
            acc.decision_kind = if step.text.is_empty() {
                ChunkDecisionKind::SpeechCont
            } else {
                ChunkDecisionKind::SpeechText
            };
        }
        if !step.text.is_empty()
            && let Some(ref mut lt) = self.live_turn
        {
            lt.on_speaking_text(&step.text);
        }
        acc.spoken_text = step.text;
        acc.audio_pcm_24k = step.pcm_24k.filter(|p| !p.is_empty());
        acc.audio_frames = step.audio_frames;
        acc.audio_frame_count = step.audio_frame_count;
        acc.completed_clauses = step.completed_clauses;
        acc.is_clause_audio_chunk = step.is_clause_audio_chunk;
        self.speaking_elapsed_chunks += 1;

        if step.turn_done || step.hit_max_frames {
            let kv_action = self
                .live_turn
                .as_mut()
                .map(|lt| lt.on_turn_finished(step.turn_done, step.hit_max_frames))
                .unwrap_or(TurnEndKvAction::CloseSpeakingTurn);
            self.apply_turn_end_kv_action(kv_action, step.close_with_reopen, acc)?;
            let gain_restore = self.reset_to_listening();
            acc.events.push(json!({
                "chunk": chunk_index,
                "ms": chunk_index * u64::from(CHUNK_MS),
                "event": if step.hit_max_frames { "UTTERANCE_MAXLEN_STOP" } else { "UTTERANCE_EOS" },
                "turn_frames": step.turn_audio_frames,
            }));
            return Ok(gain_restore);
        }

        Ok(None)
    }

    /// Rebuilds compacted `TextCache` with the completed `<tool_response>` and immediately enters
    /// `Speaking` mode to generate the first 160 ms spoken answer chunk via M3 `clause-audio`.
    pub fn inject_tool_response_and_speak_step(
        &mut self,
        chunk_index: u64,
        call_id: &str,
        user_text: &str,
        tool_call_xml: &str,
        trimmed_response: &str,
    ) -> Result<P1aStepOutput> {
        self.launch_speaking_entry(
            chunk_index,
            SpeakLaunchSpec::ToolResponse {
                call_id,
                user_text,
                tool_call_xml,
                trimmed_response,
            },
        )
    }

    /// Rebuilds compacted `TextCache` with pure-text `user_text` (tools omitted) and immediately
    /// enters `Speaking` mode to answer directly after a misfired built-in tool call is suppressed.
    pub fn speak_direct_user_text_step(
        &mut self,
        chunk_index: u64,
        user_text: &str,
    ) -> Result<P1aStepOutput> {
        self.launch_speaking_entry(chunk_index, SpeakLaunchSpec::DirectUserText { user_text })
    }

    /// Processes exactly one 160 ms (2,560-sample @ 16 kHz) chunk through the complete
    /// `P1aContinuous` state machine (without external system-media reference).
    pub fn step_chunk(
        &mut self,
        chunk_index: u64,
        pcm_16k: &[f32],
        is_last: bool,
    ) -> Result<P1aStepOutput> {
        self.step_chunk_with_media_ref(chunk_index, pcm_16k, None, is_last)
    }

    /// Processes exactly one 160 ms (2,560-sample @ 16 kHz) chunk plus optional 16 kHz system-media
    /// reference (macOS 14.2+ ProcessTap / loopback) through `AcousticFrontEnd` + `P1aContinuous`.
    pub fn step_chunk_with_media_ref(
        &mut self,
        chunk_index: u64,
        pcm_16k: &[f32],
        media_ref_16k: Option<&[f32]>,
        is_last: bool,
    ) -> Result<P1aStepOutput> {
        let mut pcm_slice = [0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        let copy_len = pcm_16k.len().min(AUDIO_IN_SAMPLES_PER_CHUNK);
        pcm_slice[..copy_len].copy_from_slice(&pcm_16k[..copy_len]);

        // Hot-path step 1: AcousticFrontEnd::prepare_chunk (profile conditioning, SystemMedia ring,
        // listening media echo suppression, and 14-dim CausalAcousticStateV2).
        let prepared = self.acoustic.prepare_chunk(AcousticChunkInput {
            chunk_index,
            mode: self.mode,
            raw_pcm_16k: &pcm_slice,
            media_ref_16k,
        });
        let a_feat = prepared.a_feat;
        let rms_db = prepared.rms_db;
        let snr_db = prepared.snr_db;
        let is_speech = prepared.is_speech;

        self.front.sync_device()?;
        let t_chunk0 = Instant::now();

        let was_listening = self.mode == P1aCoreMode::Listening;
        let mut acc = StepAccum::default();
        let mut flush_playback = false;
        let mut p_bc_out = 0.0_f32;
        let mut p_spk_out = 0.0_f32;
        let mut p_barge_out = 0.0_f32;
        let mut echo_corr = 0.0_f32;
        let mut echo_resid_rms_db = rms_db;
        let mut echo_suppressed = false;
        let mut gate_latency_ms: Option<f64> = None;
        let mut cancelled_external_speak: Option<ExternalSpeakCancellation> = None;
        let mut pre_speak_onset_h_t: Option<Vec<f32>> = None;
        let mut barge_in_flushed_samples: usize = 0;
        let mut barge_in_interrupted_source: Option<&'static str> = None;
        let mut barge_in_spoken_prefix: Option<String> = None;
        let mut playback_gain: Option<PlaybackGainDirective> = None;
        let mut acoustic_trace = prepared.to_listening_trace();
        let mut encode_ms: Option<f64> = None;

        if self.mode == P1aCoreMode::Listening {
            if let ListenDisposition::SuppressMediaEcho {
                media_corr,
                media_resid_rms_db,
            } = prepared.listen_disposition
            {
                // Defense Line 1 (Listening): pure system-media loudspeaker playback suppressed.
                // Do NOT advance main LM KV, do NOT wake ListenGate, do NOT record as user turn audio.
                echo_corr = media_corr;
                echo_resid_rms_db = media_resid_rms_db;
                echo_suppressed = true;
                if self.bc_pending_chunks_left == 0 {
                    self.continuous_idle_ms =
                        self.continuous_idle_ms.saturating_add(u64::from(CHUNK_MS));
                }
                if self.bc_pending_chunks_left > 0
                    && let Some(next_bc) = self.bc_pending_pcm.pop_front()
                {
                    acc.is_silent = false;
                    acc.decision_kind = ChunkDecisionKind::SpeechCont;
                    acc.audio_pcm_24k = Some(next_bc);
                    self.bc_pending_chunks_left = self.bc_pending_pcm.len();
                }
                acc.events.push(json!({
                    "chunk": chunk_index,
                    "ms": chunk_index * u64::from(CHUNK_MS),
                    "event": "MEDIA_ECHO_SUPPRESSED",
                    "media_corr": (f64::from(media_corr) * 1000.0).round() / 1000.0,
                    "media_resid_rms_db": (f64::from(media_resid_rms_db) * 10.0).round() / 10.0,
                }));
            } else {
                let t_enc = Instant::now();
                let cur_proj = self
                    .front
                    .encode_audio_chunk(&prepared.pcm_16k, is_last, false)?
                    .embed;
                encode_ms = Some(round3(t_enc.elapsed().as_secs_f64() * 1000.0));

                if !is_speech && self.bc_pending_chunks_left == 0 {
                    self.continuous_idle_ms =
                        self.continuous_idle_ms.saturating_add(u64::from(CHUNK_MS));
                } else {
                    self.continuous_idle_ms = 0;
                }

                // Check `Pending announcement` at the VERY TOP of `Listening`, BEFORE `PauseKvWrites`.
                if !is_speech
                    && self.bc_pending_chunks_left == 0
                    && self.continuous_idle_ms >= PROACTIVE_ANNOUNCEMENT_IDLE_MS
                    && let Some(announcement) = self
                        .live_turn
                        .as_mut()
                        .and_then(|lt| lt.try_pop_pending_announcement(self.continuous_idle_ms))
                {
                    self.enter_speaking_mode(ActiveSpeakKind::Model, 0);
                    let t_onset0 = self.open_background_announcement_turn(
                        chunk_index,
                        &announcement,
                        &mut acc,
                    )?;
                    playback_gain = self.advance_speaking_and_maybe_finish(
                        chunk_index,
                        Some(t_onset0),
                        SoftDuckState::Normal,
                        &mut acc,
                    )?;
                } else {
                    let pre_action = if let Some(ref mut lt) = self.live_turn {
                        lt.before_listening_lm(
                            &prepared.pcm_16k,
                            self.acoustic.acoustic_state(),
                            self.bc_pending_chunks_left,
                        )
                    } else {
                        ListeningPreAction::Normal
                    };
                    if pre_action == ListeningPreAction::PauseKvWrites {
                        if self.idle_pre_roll.len() == 2 {
                            self.idle_pre_roll.pop_front();
                        }
                        self.idle_pre_roll.push_back((cur_proj, a_feat));
                    } else {
                        match pre_action {
                            ListeningPreAction::ResetPrefillCache {
                                event_name,
                                reset_acoustic_turn,
                            } => {
                                let t_kv = Instant::now();
                                let _ = self
                                    .front
                                    .apply_checkpoint(FrontCheckpointOp::ResetPrefill)?;
                                acc.add_kv_ms(t_kv.elapsed().as_secs_f64() * 1000.0);
                                self.listen_state.fill(0.0);
                                self.listen_sm.reset_turn();
                                self.acoustic.reset_turn_keep_noise_floor();
                                if reset_acoustic_turn {
                                    self.acoustic.acoustic_state_mut().reset_turn(false);
                                }
                                acc.events.push(json!({
                                    "chunk": chunk_index,
                                    "ms": chunk_index * u64::from(CHUNK_MS),
                                    "event": event_name,
                                }));
                            }
                            ListeningPreAction::RestoreCommittedCheckpoint {
                                event_name,
                                reset_acoustic_turn,
                                reset_listen_gate,
                            } => {
                                let payload = self.compacted_history_payload();
                                let t_kv = Instant::now();
                                let stats =
                                    self.front.apply_checkpoint(FrontCheckpointOp::Compact {
                                        payload: &payload,
                                        reprime_audio_encoder: false,
                                    })?;
                                acc.add_kv_ms(t_kv.elapsed().as_secs_f64() * 1000.0);
                                acc.kv_compacted = true;
                                acc.kv_compaction = stats;
                                if reset_listen_gate {
                                    self.listen_state.fill(0.0);
                                    self.listen_sm.reset_turn();
                                }
                                if reset_acoustic_turn {
                                    self.acoustic.reset_turn_keep_noise_floor();
                                    self.acoustic.acoustic_state_mut().reset_turn(false);
                                }
                                if let Some(ev) = event_name {
                                    acc.events.push(json!({
                                        "chunk": chunk_index,
                                        "ms": chunk_index * u64::from(CHUNK_MS),
                                        "event": ev,
                                    }));
                                }
                            }
                            ListeningPreAction::ResumeWithPreRoll => {
                                self.listen_state.fill(0.0);
                                self.listen_sm.reset_turn();
                                while let Some((pre_proj, pre_ac)) = self.idle_pre_roll.pop_front()
                                {
                                    let t_lm = Instant::now();
                                    let h_pre_vec = self.front.step_listening_audio(&pre_proj)?;
                                    acc.add_lm_ms(t_lm.elapsed().as_secs_f64() * 1000.0);
                                    let _ = self.gates.score_listen(
                                        &h_pre_vec,
                                        &pre_ac,
                                        &mut self.listen_state,
                                    )?;
                                }
                            }
                            ListeningPreAction::Normal | ListeningPreAction::PauseKvWrites => {}
                        }

                        let t_lm = Instant::now();
                        let h_vec = self.front.step_listening_audio(&cur_proj)?;
                        acc.add_lm_ms(t_lm.elapsed().as_secs_f64() * 1000.0);

                        if self.use_offline_idle_compact() {
                            let ac = self.acoustic.acoustic_state();
                            if !ac.has_had_speech && ac.last_snr_db < 6.0 {
                                self.pure_silent_listen_chunks += 1;
                            } else {
                                self.pure_silent_listen_chunks = 0;
                            }

                            if self.pure_silent_listen_chunks
                                >= self.gates.config().idle_compact_silent_chunks
                                && self.bc_pending_chunks_left == 0
                            {
                                let t_kv = Instant::now();
                                let _ = self
                                    .front
                                    .apply_checkpoint(FrontCheckpointOp::ResetPrefill)?;
                                acc.add_kv_ms(t_kv.elapsed().as_secs_f64() * 1000.0);
                                self.pure_silent_listen_chunks = 0;
                                self.listen_state.fill(0.0);
                                self.listen_sm.reset_turn();
                                acc.events.push(json!({
                                    "chunk": chunk_index,
                                    "ms": chunk_index * u64::from(CHUNK_MS),
                                    "event": "IDLE_COMPACT_RESET",
                                }));
                            }
                        }

                        let t_g0 = Instant::now();
                        let (_l_logits, [p_bc, p_spk]) =
                            self.gates
                                .score_listen(&h_vec, &a_feat, &mut self.listen_state)?;
                        gate_latency_ms = Some(t_g0.elapsed().as_secs_f64() * 1000.0);
                        p_bc_out = p_bc;
                        p_spk_out = p_spk;

                        let action = self.listen_sm.step(
                            self.gates.config(),
                            self.acoustic.acoustic_state(),
                            p_bc,
                            p_spk,
                            self.bc_pending_chunks_left,
                        );

                        match action {
                            P1aListenAction::SpeakOnset { post_bc_upgrade } => {
                                if self.pre_speak_intercept {
                                    self.continuous_idle_ms = 0;
                                    self.bc_pending_chunks_left = 0;
                                    self.bc_pending_frames.clear();
                                    self.bc_pending_pcm.clear();
                                    let _ = self.reset_to_listening();
                                    let _ = self
                                        .front
                                        .apply_checkpoint(FrontCheckpointOp::StashPreSpeakAudio)?;
                                    if let Some(ref mut lt) = self.live_turn {
                                        lt.on_pre_speak_intercept();
                                    }
                                    pre_speak_onset_h_t = Some(h_vec);
                                    acc.events.push(json!({
                                        "chunk": chunk_index,
                                        "ms": chunk_index * u64::from(CHUNK_MS),
                                        "event": "PRE_SPEAK_ROUTE_ONSET",
                                        "speak_mode": self.speak_mode.as_str(),
                                        "p_spk": (f64::from(p_spk) * 10000.0).round() / 10000.0,
                                        "p_bc": (f64::from(p_bc) * 10000.0).round() / 10000.0,
                                        "post_bc_upgrade": post_bc_upgrade,
                                    }));
                                } else {
                                    self.enter_speaking_mode(ActiveSpeakKind::Model, 0);
                                    if let Some(ref mut lt) = self.live_turn {
                                        lt.on_speaking_started(SpeakStartContext::ModelTurn);
                                    }

                                    let t_onset0 = Instant::now();
                                    let _ = self.front.begin_speak(SpeakTurnRequest::Model {
                                        speak_mode: self.speak_mode,
                                        clause_cfg: self.clause_audio_cfg,
                                    })?;
                                    acc.add_lm_ms(t_onset0.elapsed().as_secs_f64() * 1000.0);
                                    acc.events.push(json!({
                                        "chunk": chunk_index,
                                        "ms": chunk_index * u64::from(CHUNK_MS),
                                        "event": "SPEAK_ONSET",
                                        "speak_mode": self.speak_mode.as_str(),
                                        "p_spk": (f64::from(p_spk) * 10000.0).round() / 10000.0,
                                        "p_bc": (f64::from(p_bc) * 10000.0).round() / 10000.0,
                                        "post_bc_upgrade": post_bc_upgrade,
                                    }));

                                    playback_gain = self.advance_speaking_and_maybe_finish(
                                        chunk_index,
                                        Some(t_onset0),
                                        SoftDuckState::Normal,
                                        &mut acc,
                                    )?;
                                }
                            }
                            P1aListenAction::Backchannel => {
                                self.continuous_idle_ms = 0;
                                if let Some(clip) = self
                                    .front
                                    .next_backchannel_clip(self.bc_clip_cursor, self.speak_mode)
                                {
                                    self.bc_clip_cursor = self.bc_clip_cursor.wrapping_add(1);
                                    let bc_text = clip.text.to_string();
                                    acc.is_silent = false;
                                    acc.decision_kind = ChunkDecisionKind::SpeechText;
                                    acc.spoken_text = bc_text.clone();
                                    let use_pcm_bc = self.speak_mode == SpeakMode::ClauseAudio
                                        || self.emit_live_backchannel_pcm();
                                    if use_pcm_bc {
                                        if let Some((first, rest)) = clip.pcm_chunks.split_first() {
                                            acc.audio_pcm_24k = Some(first.clone());
                                            self.bc_pending_pcm.clear();
                                            for c in rest {
                                                self.bc_pending_pcm.push_back(c.clone());
                                            }
                                            self.bc_pending_chunks_left = self.bc_pending_pcm.len();
                                        }
                                    } else {
                                        let take =
                                            AUDIO_OUT_FRAMES_PER_CHUNK.min(clip.frames.len());
                                        acc.audio_frames = clip.frames[..take].to_vec();
                                        acc.audio_frame_count = acc.audio_frames.len();
                                        self.bc_pending_frames = clip.frames[take..].to_vec();
                                        self.bc_pending_chunks_left = self
                                            .bc_pending_frames
                                            .len()
                                            .div_ceil(AUDIO_OUT_FRAMES_PER_CHUNK);
                                    }
                                    acc.events.push(json!({
                                        "chunk": chunk_index,
                                        "ms": chunk_index * u64::from(CHUNK_MS),
                                        "event": "BACKCHANNEL",
                                        "text": bc_text,
                                        "p_bc": (f64::from(p_bc) * 10000.0).round() / 10000.0,
                                        "p_spk": (f64::from(p_spk) * 10000.0).round() / 10000.0,
                                        "kv_polluted": false,
                                    }));
                                }
                            }
                            P1aListenAction::Silent => {
                                let use_pcm_bc = self.speak_mode == SpeakMode::ClauseAudio
                                    || self.emit_live_backchannel_pcm();
                                if use_pcm_bc {
                                    if let Some(next_bc) = self.bc_pending_pcm.pop_front() {
                                        acc.is_silent = false;
                                        acc.decision_kind = ChunkDecisionKind::SpeechCont;
                                        acc.audio_pcm_24k = Some(next_bc);
                                        self.bc_pending_chunks_left = self.bc_pending_pcm.len();
                                    } else {
                                        acc.is_silent = true;
                                        acc.decision_kind = ChunkDecisionKind::Silent;
                                    }
                                } else if self.bc_pending_chunks_left > 0 {
                                    acc.is_silent = false;
                                    acc.decision_kind = ChunkDecisionKind::SpeechCont;
                                    let take = AUDIO_OUT_FRAMES_PER_CHUNK
                                        .min(self.bc_pending_frames.len());
                                    acc.audio_frames =
                                        self.bc_pending_frames.drain(..take).collect();
                                    acc.audio_frame_count = acc.audio_frames.len();
                                    self.bc_pending_chunks_left -= 1;
                                } else {
                                    acc.is_silent = true;
                                    acc.decision_kind = ChunkDecisionKind::Silent;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            self.continuous_idle_ms = 0;
            // SPEAKING: maintain dynamically sized ring buffer (`3` chunks default, `>= 6` chunks
            // when `Speaker gate` Soft-Duck is enabled) & monitor post-projector `BargeInGateV2`.
            let t_enc = Instant::now();
            let encoded = self
                .front
                .encode_audio_chunk(&prepared.pcm_16k, is_last, true)?;
            encode_ms = Some(round3(t_enc.elapsed().as_secs_f64() * 1000.0));
            let cur_proj = encoded.embed;
            let ring_cap = self.barge_ring_capacity();
            while self.pending_user_audio.len() >= ring_cap {
                self.pending_user_audio.pop_front();
                self.pending_user_ac.pop_front();
            }
            self.pending_user_audio.push_back(cur_proj);
            self.pending_user_ac.push_back(a_feat);
            if let Some(ref mut lt) = self.live_turn {
                lt.on_speaking_user_pcm(&prepared.pcm_16k, ring_cap);
            }

            let e_vec = encoded.mean_f32.unwrap_or_default();
            let extra: [f32; BARGE_EXTRA_DIM] = [
                ((self.speaking_elapsed_chunks as f32) / 40.0).min(3.0),
                if self.speaking_elapsed_chunks >= self.gates.config().barge_min_speaking_chunks {
                    1.0
                } else {
                    0.0
                },
            ];

            let t_g0 = Instant::now();
            let (_b_logits, [_p_cont, p_barge]) =
                self.gates
                    .score_barge(&e_vec, &a_feat, &extra, &mut self.barge_state)?;
            gate_latency_ms = Some(t_g0.elapsed().as_secs_f64() * 1000.0);
            p_barge_out = p_barge;

            let raw_barge_hit = self.barge_sm.should_yield(
                self.gates.config(),
                self.speaking_elapsed_chunks,
                self.acoustic.acoustic_state().last_snr_db,
                p_barge,
            );

            // Hot-path step 2: AcousticFrontEnd::resolve_barge_in (DualRefEchoGuard + Soft-Duck Speaker gate).
            let barge_plan = self
                .acoustic
                .resolve_barge_in(&prepared, raw_barge_hit, p_barge);
            echo_corr = barge_plan.echo_corr;
            echo_resid_rms_db = barge_plan.echo_resid_rms_db;
            echo_suppressed = barge_plan.echo_suppressed;
            acoustic_trace = barge_plan.trace;

            match barge_plan.disposition {
                BargeDisposition::CommitBargeIn {
                    replay_chunks,
                    gain,
                    speaker_score,
                } => {
                    playback_gain = gain;
                    acc.is_silent = true;
                    acc.decision_kind = ChunkDecisionKind::Silent;
                    flush_playback = true;
                    let requested_replay = if replay_chunks > 0 {
                        replay_chunks.max(self.gates.config().barge_replay_chunks)
                    } else {
                        self.gates.config().barge_replay_chunks
                    };
                    let replay_n = self.pending_user_audio.len().min(requested_replay);
                    let prev_kind = std::mem::replace(&mut self.speak_kind, ActiveSpeakKind::Model);
                    let (
                        flushed_samples,
                        ext_cancel,
                        filler_interrupted,
                        interrupted_source,
                        spoken_prefix,
                    ) = match prev_kind {
                        ActiveSpeakKind::Model => {
                            let outcome = self
                                .live_turn
                                .as_mut()
                                .map(|lt| lt.on_barge_in_yield(BargeInTarget::Model, replay_n))
                                .unwrap_or(BargeInYieldOutcome {
                                    kv_action: TurnEndKvAction::CloseSpeakingTurn,
                                    spoken_prefix: String::new(),
                                    interrupted_source: "model",
                                });
                            let payload = match outcome.kv_action {
                                TurnEndKvAction::CompactNow { .. } => {
                                    Some(self.compacted_history_payload())
                                }
                                _ => None,
                            };
                            let kv_action = match outcome.kv_action {
                                TurnEndKvAction::CloseSpeakingTurn => {
                                    SpeakEndKvAction::ReopenListening
                                }
                                TurnEndKvAction::DeferCompaction => {
                                    SpeakEndKvAction::DeferCompaction
                                }
                                TurnEndKvAction::CompactNow {
                                    reprime_audio_encoder,
                                } => SpeakEndKvAction::CompactNow {
                                    payload: payload.as_ref().expect("compacted payload prepared"),
                                    reprime_audio_encoder,
                                },
                            };
                            let t_kv = Instant::now();
                            let end =
                                self.front
                                    .finish_speak(SpeakEndDisposition::CommitBargeIn {
                                        speak_mode: self.speak_mode,
                                        kv_action,
                                    })?;
                            if !matches!(outcome.kv_action, TurnEndKvAction::DeferCompaction) {
                                acc.add_kv_ms(t_kv.elapsed().as_secs_f64() * 1000.0);
                            }
                            if matches!(outcome.kv_action, TurnEndKvAction::CompactNow { .. }) {
                                acc.kv_compacted = true;
                                acc.kv_compaction = end.kv_compaction;
                            }
                            let prefix = if !outcome.spoken_prefix.is_empty() {
                                outcome.spoken_prefix
                            } else {
                                end.spoken_prefix
                            };
                            (
                                end.flushed_samples,
                                None,
                                false,
                                outcome.interrupted_source,
                                prefix,
                            )
                        }
                        ActiveSpeakKind::ExternalStream { turn_epoch, source } => {
                            let outcome = self
                                .live_turn
                                .as_mut()
                                .map(|lt| {
                                    lt.on_barge_in_yield(
                                        BargeInTarget::ExternalStream {
                                            turn_epoch,
                                            source: &source,
                                        },
                                        replay_n,
                                    )
                                })
                                .unwrap_or(BargeInYieldOutcome {
                                    kv_action: TurnEndKvAction::DeferCompaction,
                                    spoken_prefix: String::new(),
                                    interrupted_source: "external_stream",
                                });
                            let payload = match outcome.kv_action {
                                TurnEndKvAction::CompactNow { .. } => {
                                    Some(self.compacted_history_payload())
                                }
                                _ => None,
                            };
                            let kv_action = match outcome.kv_action {
                                TurnEndKvAction::CompactNow {
                                    reprime_audio_encoder,
                                } => SpeakEndKvAction::CompactNow {
                                    payload: payload.as_ref().expect("compacted payload prepared"),
                                    reprime_audio_encoder,
                                },
                                _ => SpeakEndKvAction::DeferCompaction,
                            };
                            let t_kv = Instant::now();
                            let end =
                                self.front
                                    .finish_speak(SpeakEndDisposition::CommitBargeIn {
                                        speak_mode: SpeakMode::ClauseAudio,
                                        kv_action,
                                    })?;
                            if matches!(outcome.kv_action, TurnEndKvAction::CompactNow { .. }) {
                                acc.add_kv_ms(t_kv.elapsed().as_secs_f64() * 1000.0);
                                acc.kv_compacted = true;
                                acc.kv_compaction = end.kv_compaction;
                            }
                            let prefix = if !outcome.spoken_prefix.is_empty() {
                                outcome.spoken_prefix
                            } else {
                                end.spoken_prefix
                            };
                            let prefix_copy = prefix.clone();
                            (
                                end.flushed_samples,
                                Some(ExternalSpeakCancellation {
                                    turn_epoch,
                                    source,
                                    spoken_prefix: prefix,
                                }),
                                false,
                                outcome.interrupted_source,
                                prefix_copy,
                            )
                        }
                        ActiveSpeakKind::Filler { pending_chunks, .. } => {
                            let flushed: usize = pending_chunks.iter().map(Vec::len).sum();
                            let outcome = self
                                .live_turn
                                .as_mut()
                                .map(|lt| lt.on_barge_in_yield(BargeInTarget::Filler, replay_n))
                                .unwrap_or(BargeInYieldOutcome {
                                    kv_action: TurnEndKvAction::CloseSpeakingTurn,
                                    spoken_prefix: String::new(),
                                    interrupted_source: "filler",
                                });
                            if let TurnEndKvAction::CompactNow {
                                reprime_audio_encoder,
                            } = outcome.kv_action
                            {
                                let payload = self.compacted_history_payload();
                                let t_kv = Instant::now();
                                let stats =
                                    self.front.apply_checkpoint(FrontCheckpointOp::Compact {
                                        payload: &payload,
                                        reprime_audio_encoder,
                                    })?;
                                acc.add_kv_ms(t_kv.elapsed().as_secs_f64() * 1000.0);
                                acc.kv_compacted = true;
                                acc.kv_compaction = stats;
                            }
                            (
                                flushed,
                                None,
                                true,
                                outcome.interrupted_source,
                                outcome.spoken_prefix,
                            )
                        }
                    };
                    barge_in_flushed_samples = flushed_samples;
                    barge_in_interrupted_source = Some(interrupted_source);
                    barge_in_spoken_prefix = (!spoken_prefix.is_empty()).then_some(spoken_prefix);

                    // Losslessly replay all `replay_n` user chunks chronologically into KV-cache + ListenGate.
                    let skip = self.pending_user_audio.len() - replay_n;
                    self.listen_state.fill(0.0);
                    self.listen_sm.reset_turn();
                    if let Some(restore) = self.acoustic.reset_turn(true)
                        && playback_gain.is_none()
                    {
                        playback_gain = Some(restore);
                    }
                    for (r_emb, r_ac) in self
                        .pending_user_audio
                        .iter()
                        .skip(skip)
                        .zip(self.pending_user_ac.iter().skip(skip))
                    {
                        let t_lm = Instant::now();
                        let h_r_vec = self.front.step_listening_audio(r_emb)?;
                        acc.add_lm_ms(t_lm.elapsed().as_secs_f64() * 1000.0);
                        let _ = self
                            .gates
                            .score_listen(&h_r_vec, r_ac, &mut self.listen_state)?;
                    }

                    self.mode = P1aCoreMode::Listening;
                    self.speaking_elapsed_chunks = 0;
                    self.barge_sm.reset();
                    self.barge_state.fill(0.0);
                    self.pending_user_audio.clear();
                    self.pending_user_ac.clear();
                    self.idle_pre_roll.clear();
                    let mut ev = json!({
                        "chunk": chunk_index,
                        "ms": chunk_index * u64::from(CHUNK_MS),
                        "event": "YIELD_BARGE_IN",
                        "p_barge": (f64::from(p_barge) * 10000.0).round() / 10000.0,
                        "replayed_chunks": replay_n,
                        "flushed_samples": flushed_samples,
                    });
                    if let Some(score) = speaker_score {
                        ev["speaker_score"] = json!((f64::from(score) * 10000.0).round() / 10000.0);
                    }
                    if let Some(ref cancel) = ext_cancel {
                        ev["external_speak_cancelled"] = json!(true);
                        ev["external_turn_epoch"] = json!(cancel.turn_epoch);
                        ev["external_source"] = json!(cancel.source);
                    }
                    if filler_interrupted {
                        ev["filler_interrupted"] = json!(true);
                    }
                    cancelled_external_speak = ext_cancel;
                    acc.events.push(ev);
                }
                BargeDisposition::SoftDuckPending {
                    ticket_id,
                    gain,
                    chunks_collected,
                } => {
                    // Never flush TTS, never mutate KV, never bump turn_epoch during Soft-Duck!
                    playback_gain = gain;
                    if gain.is_some() {
                        acc.events.push(json!({
                            "chunk": chunk_index,
                            "ms": chunk_index * u64::from(CHUNK_MS),
                            "event": "SOFT_DUCK_START",
                            "ticket_id": ticket_id,
                            "chunks_collected": chunks_collected,
                        }));
                    }
                    if let Some(turn_end_restore) =
                        self.continue_speaking_step(chunk_index, SoftDuckState::Ducked, &mut acc)?
                    {
                        playback_gain = Some(turn_end_restore);
                    }
                }
                BargeDisposition::ResumePlayback {
                    gain,
                    speaker_score,
                    reason,
                } => {
                    // Non-owner / video / transient noise / timeout: restore 0 dB smoothly, zero KV change.
                    playback_gain = Some(gain);
                    let mut ev = json!({
                        "chunk": chunk_index,
                        "ms": chunk_index * u64::from(CHUNK_MS),
                        "event": "SOFT_DUCK_RESUME",
                        "reason": reason,
                        "ramp_ms": gain.ramp_ms(),
                    });
                    if let Some(score) = speaker_score {
                        ev["speaker_score"] = json!((f64::from(score) * 10000.0).round() / 10000.0);
                    }
                    acc.events.push(ev);
                    if let Some(turn_end_restore) =
                        self.continue_speaking_step(chunk_index, SoftDuckState::Resuming, &mut acc)?
                    {
                        playback_gain = Some(turn_end_restore);
                    }
                }
                BargeDisposition::Continue | BargeDisposition::SuppressedEcho { .. } => {
                    if let Some(turn_end_restore) =
                        self.continue_speaking_step(chunk_index, SoftDuckState::Normal, &mut acc)?
                    {
                        playback_gain = Some(turn_end_restore);
                    }
                }
            }
        }

        // Hot-path step 3: commit playback reference (automatically scaled by active Soft-Duck gain).
        self.commit_step_audio_reference(flush_playback, acc.audio_pcm_24k.as_deref());

        self.front.sync_device()?;
        let latency_ms = round3(t_chunk0.elapsed().as_secs_f64() * 1000.0);
        let stage_timings = acc.to_stage_timings(encode_ms);

        Ok(P1aStepOutput {
            chunk_index,
            was_listening,
            mode_after: self.mode,
            is_silent: acc.is_silent,
            decision_kind: acc.decision_kind,
            spoken_text: acc.spoken_text,
            audio_frames: acc.audio_frames,
            audio_pcm_24k: acc.audio_pcm_24k,
            audio_frame_count: acc.audio_frame_count,
            flush_playback,
            events: acc.events,
            ttfa: acc.ttfa,
            p_bc: p_bc_out,
            p_spk: p_spk_out,
            p_barge: p_barge_out,
            rms_db,
            snr_db,
            is_speech,
            echo_corr,
            echo_resid_rms_db,
            echo_suppressed,
            kv_compacted: acc.kv_compacted,
            kv_compaction: acc.kv_compaction,
            gate_latency_ms,
            latency_ms,
            stage_timings,
            tool_call_xml: acc.tool_call_xml,
            cancelled_external_speak,
            pre_speak_onset_h_t,
            completed_clauses: acc.completed_clauses,
            is_clause_audio_chunk: acc.is_clause_audio_chunk,
            barge_in_flushed_samples,
            barge_in_interrupted_source,
            barge_in_spoken_prefix,
            playback_gain,
            acoustic_trace,
        })
    }

    fn continue_speaking_step(
        &mut self,
        chunk_index: u64,
        soft_duck: SoftDuckState,
        acc: &mut StepAccum,
    ) -> Result<Option<PlaybackGainDirective>> {
        if matches!(self.speak_kind, ActiveSpeakKind::Filler { .. }) {
            let next_chunk = match &mut self.speak_kind {
                ActiveSpeakKind::Filler { pending_chunks, .. } => pending_chunks.pop_front(),
                _ => None,
            };
            if let Some(chunk_pcm) = next_chunk {
                acc.is_silent = false;
                acc.decision_kind = ChunkDecisionKind::SpeechCont;
                acc.audio_pcm_24k = Some(chunk_pcm);
                self.speaking_elapsed_chunks += 1;
                Ok(None)
            } else {
                let gain_restore = self.reset_to_listening();
                if let Some(ref mut lt) = self.live_turn {
                    lt.on_filler_speak_finished();
                }
                acc.events.push(json!({
                    "chunk": chunk_index,
                    "ms": chunk_index * u64::from(CHUNK_MS),
                    "event": "FILLER_END",
                }));
                Ok(gain_restore)
            }
        } else {
            self.advance_speaking_and_maybe_finish(chunk_index, None, soft_duck, acc)
        }
    }
}

// ============================================================================
// Weight-Free In-Memory Test Adapter (`InMemoryP1aFrontModel` + `DirectProbGateScorer`)
// ============================================================================

/// Scripted per-chunk gate signal attached to each encoded `InMemoryAudioEmbed`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScriptedChunkSignal {
    pub p_bc: f32,
    pub p_spk: f32,
    pub p_barge: f32,
}

/// One scripted speaking chunk emitted by `InMemoryP1aFrontModel`.
#[derive(Clone, Debug)]
pub struct ScriptedSpeakStep {
    pub text: String,
    pub frames: usize,
    pub pcm_amplitude: f32,
    pub custom_pcm_24k: Option<Vec<f32>>,
    pub turn_done: bool,
    pub hit_max_frames: bool,
    pub hit_im_end: bool,
    pub extra_buffered_clause_samples: usize,
    pub tool_call_xml: Option<String>,
    pub completed_clauses: Vec<CompletedClauseStats>,
}

impl ScriptedSpeakStep {
    pub fn chunk(text: impl Into<String>, frames: usize, turn_done: bool) -> Self {
        Self {
            text: text.into(),
            frames,
            pcm_amplitude: 0.2,
            custom_pcm_24k: None,
            turn_done,
            hit_max_frames: false,
            hit_im_end: turn_done,
            extra_buffered_clause_samples: 0,
            tool_call_xml: None,
            completed_clauses: Vec::new(),
        }
    }

    pub fn tool_call(raw_xml: impl Into<String>) -> Self {
        Self {
            text: String::new(),
            frames: 0,
            pcm_amplitude: 0.0,
            custom_pcm_24k: None,
            turn_done: true,
            hit_max_frames: false,
            hit_im_end: true,
            extra_buffered_clause_samples: 0,
            tool_call_xml: Some(raw_xml.into()),
            completed_clauses: Vec::new(),
        }
    }

    pub fn with_pcm_24k(mut self, pcm_24k: Vec<f32>) -> Self {
        self.custom_pcm_24k = Some(pcm_24k);
        self
    }

    pub fn with_hit_max_frames(mut self, hit_max_frames: bool) -> Self {
        self.hit_max_frames = hit_max_frames;
        self
    }

    pub fn with_completed_clauses(mut self, completed_clauses: Vec<CompletedClauseStats>) -> Self {
        self.completed_clauses = completed_clauses;
        self
    }
}

/// Scripted assistant utterance consumed across one `SPEAK_ONSET..UTTERANCE_EOS` (or barge-in) turn.
#[derive(Clone, Debug, Default)]
pub struct ScriptedUtterance {
    pub steps: VecDeque<ScriptedSpeakStep>,
}

impl ScriptedUtterance {
    pub fn from_steps(steps: impl IntoIterator<Item = ScriptedSpeakStep>) -> Self {
        Self {
            steps: steps.into_iter().collect(),
        }
    }
}

/// Causal 2-token audio embedding produced by `InMemoryP1aFrontModel`.
#[derive(Clone, Debug, PartialEq)]
pub struct InMemoryAudioEmbed {
    /// Zero-based encoding sequence number of the input chunk.
    pub seq: usize,
    pub signal: ScriptedChunkSignal,
}

/// Weight-free gate scorer that reads scripted `[p_bc, p_spk]` directly from `h_lm` and
/// `p_barge` from `e_enc` while leaving `CausalAcousticStateV2`, `P1aListenStateMachine`,
/// and `P1aBargeStateMachine` 100% real and unmodified.
#[derive(Clone, Debug)]
pub struct DirectProbGateScorer {
    pub config: P1aGateConfigV2,
    pub listen_state_dim: usize,
    pub barge_state_dim: usize,
}

impl DirectProbGateScorer {
    pub fn new(config: P1aGateConfigV2) -> Self {
        Self {
            listen_state_dim: config.listen_gru_dim.max(4),
            barge_state_dim: config.barge_gru_dim.max(4),
            config,
        }
    }
}

impl Default for DirectProbGateScorer {
    fn default() -> Self {
        Self::new(P1aGateConfigV2::default())
    }
}

impl P1aGateScorer for DirectProbGateScorer {
    fn config(&self) -> &P1aGateConfigV2 {
        &self.config
    }

    fn listen_state_dim(&self) -> usize {
        self.listen_state_dim
    }

    fn barge_state_dim(&self) -> usize {
        self.barge_state_dim
    }

    fn score_listen(
        &self,
        h_lm: &[f32],
        _a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        let p_bc = h_lm.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let p_spk = h_lm.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        if let Some(slot) = state.first_mut() {
            *slot += 1.0;
        }
        Ok(([p_bc, p_spk], [p_bc, p_spk]))
    }

    fn score_barge(
        &self,
        e_enc: &[f32],
        _a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        _extra: &[f32; BARGE_EXTRA_DIM],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        let p_barge = e_enc.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
        if let Some(slot) = state.first_mut() {
            *slot += 1.0;
        }
        Ok(([1.0 - p_barge, p_barge], [1.0 - p_barge, p_barge]))
    }
}

/// Owned side-chain backchannel clip stored by `InMemoryP1aFrontModel`.
#[derive(Clone, Debug)]
pub struct InMemoryBackchannelClip {
    pub text: String,
    pub pcm_chunks: Vec<Vec<f32>>,
    pub frames: Vec<Vec<u32>>,
}

/// Pure in-memory weight-free `P1aFrontModel` adapter for fast deterministic regression tests
/// of the full 160 ms `P1aContinuous` state machine without loading 2B weights or Metal.
#[derive(Debug)]
pub struct InMemoryP1aFrontModel {
    signals: VecDeque<ScriptedChunkSignal>,
    utterances: VecDeque<ScriptedUtterance>,
    asr_transcripts: VecDeque<String>,
    active_utterance: Option<ScriptedUtterance>,
    active_turn_frames: usize,
    active_hit_im_end: bool,
    clauses_started: usize,
    clause_queue: ClausePlaybackQueue,
    external_speaking: bool,
    external_chunks_per_clause: usize,
    external_active_chunks_left: usize,
    active_spoken_text: String,
    pub soft_duck_chunks_observed: usize,
    pub soft_duck_resumes_observed: usize,
    pub external_clauses_synthesized: Vec<String>,
    pub external_aborts: usize,
    bc_clips: Vec<InMemoryBackchannelClip>,
    next_seq: usize,
    pub session_reset_count: usize,
    pub primed_80ms_count: usize,
    pub prefill_reset_count: usize,
    pub encoded_pcm_chunks: Vec<Vec<f32>>,
    pub listening_seqs_fed: Vec<usize>,
    pub speaking_turns_opened: usize,
    pub speaking_turns_closed: Vec<bool>,
    pub barge_in_aborts: Vec<SpeakMode>,
    pub compacted_cache_payload_rebuilds: Vec<(CompactedHistoryPayload, bool)>,
    pub tool_response_speaking_turns: Vec<CompactedHistoryPayload>,
    pub direct_text_speaking_turns: Vec<(CompactedHistoryPayload, String)>,
    pub last_kv_compaction: Option<KvCompactionStats>,
    pub asr_calls: Vec<(usize, usize)>,
    pub pre_speak_stash_count: usize,
    pub kv_ops: Vec<String>,
    next_encode_error: Option<String>,
    harness: Arc<ExecutionHarness>,
    prefix_revision: u64,
    pub reload_count: usize,
    next_reload_error: Option<String>,
}

impl InMemoryP1aFrontModel {
    /// Creates an in-memory front model seeded with scripted per-chunk gate signals and
    /// assistant utterances, plus default `"嗯"` (1 chunk) and `"对"` (2 chunks) backchannels.
    pub fn new(
        signals: impl IntoIterator<Item = ScriptedChunkSignal>,
        utterances: impl IntoIterator<Item = ScriptedUtterance>,
    ) -> Self {
        let bc_clips = vec![
            InMemoryBackchannelClip {
                text: "嗯".to_string(),
                pcm_chunks: vec![vec![0.15_f32; AUDIO_OUT_SAMPLES_PER_CHUNK]],
                frames: vec![vec![11u32; CODEBOOKS_PER_FRAME]; AUDIO_OUT_FRAMES_PER_CHUNK],
            },
            InMemoryBackchannelClip {
                text: "对".to_string(),
                pcm_chunks: vec![
                    vec![0.18_f32; AUDIO_OUT_SAMPLES_PER_CHUNK],
                    vec![0.12_f32; AUDIO_OUT_SAMPLES_PER_CHUNK],
                ],
                frames: vec![vec![22u32; CODEBOOKS_PER_FRAME]; AUDIO_OUT_FRAMES_PER_CHUNK * 2],
            },
        ];
        Self {
            signals: signals.into_iter().collect(),
            utterances: utterances.into_iter().collect(),
            asr_transcripts: VecDeque::new(),
            active_utterance: None,
            active_turn_frames: 0,
            active_hit_im_end: false,
            clauses_started: 0,
            clause_queue: ClausePlaybackQueue::new(),
            external_speaking: false,
            external_chunks_per_clause: 2,
            external_active_chunks_left: 0,
            active_spoken_text: String::new(),
            soft_duck_chunks_observed: 0,
            soft_duck_resumes_observed: 0,
            external_clauses_synthesized: Vec::new(),
            external_aborts: 0,
            bc_clips,
            next_seq: 0,
            session_reset_count: 0,
            primed_80ms_count: 0,
            prefill_reset_count: 0,
            encoded_pcm_chunks: Vec::new(),
            listening_seqs_fed: Vec::new(),
            speaking_turns_opened: 0,
            speaking_turns_closed: Vec::new(),
            barge_in_aborts: Vec::new(),
            compacted_cache_payload_rebuilds: Vec::new(),
            tool_response_speaking_turns: Vec::new(),
            direct_text_speaking_turns: Vec::new(),
            last_kv_compaction: None,
            asr_calls: Vec::new(),
            pre_speak_stash_count: 0,
            kv_ops: Vec::new(),
            next_encode_error: None,
            harness: ExecutionHarness::shared_default(),
            prefix_revision: 1,
            reload_count: 0,
            next_reload_error: None,
        }
    }

    /// Binds an initial [`ExecutionHarness`] to this in-memory front model and seeds its
    /// backchannel clips from `harness.backchannel().phrases`.
    pub fn with_harness(mut self, harness: Arc<ExecutionHarness>) -> Self {
        self.bc_clips = Self::build_bc_clips_from_harness(&harness);
        self.harness = harness;
        self
    }

    /// Returns the currently active [`ExecutionHarness`] on this in-memory front model.
    pub fn harness(&self) -> &Arc<ExecutionHarness> {
        &self.harness
    }

    /// Schedules a one-shot error returned by the next [`P1aFrontModel::reload_execution_harness`]
    /// call so tests can verify complete rollback on warmup/prewarm failure.
    pub fn set_next_reload_error(&mut self, msg: impl Into<String>) {
        self.next_reload_error = Some(msg.into());
    }

    fn build_bc_clips_from_harness(harness: &ExecutionHarness) -> Vec<InMemoryBackchannelClip> {
        harness
            .backchannel()
            .phrases
            .iter()
            .enumerate()
            .map(|(idx, phrase)| InMemoryBackchannelClip {
                text: phrase.clone(),
                pcm_chunks: vec![vec![
                    0.15_f32 + (idx as f32) * 0.01;
                    AUDIO_OUT_SAMPLES_PER_CHUNK
                ]],
                frames: vec![
                    vec![11u32 + (idx as u32); CODEBOOKS_PER_FRAME];
                    AUDIO_OUT_FRAMES_PER_CHUNK
                ],
            })
            .collect()
    }

    /// Schedules a one-shot error returned by the next [`P1aFrontModel::encode_user_audio_chunk`]
    /// call (used to test real error propagation through `LiveP1aSession` without dropping the
    /// session).
    pub fn set_next_encode_error(&mut self, msg: impl Into<String>) {
        self.next_encode_error = Some(msg.into());
    }

    pub fn set_backchannel_clips(&mut self, clips: Vec<InMemoryBackchannelClip>) {
        self.bc_clips = clips;
    }

    pub fn set_asr_transcripts(
        &mut self,
        transcripts: impl IntoIterator<Item = impl Into<String>>,
    ) {
        self.asr_transcripts = transcripts.into_iter().map(Into::into).collect();
    }

    pub fn set_external_chunks_per_clause(&mut self, chunks: usize) {
        self.external_chunks_per_clause = chunks.max(1);
    }

    fn apply_compact_internal(
        &mut self,
        payload: &CompactedHistoryPayload,
        reprime_audio_encoder: bool,
    ) -> KvCompactionStats {
        if reprime_audio_encoder {
            self.primed_80ms_count += 1;
        }
        let mode = match self.compacted_cache_payload_rebuilds.last() {
            Some((prev, _))
                if prev.history_revision == payload.history_revision
                    && prev.summary_revision == payload.summary_revision
                    && prev.entries == payload.entries =>
            {
                KvRebuildMode::CheckpointRestore
            }
            Some((prev, _))
                if prev.summary_revision == payload.summary_revision
                    && payload.entries.len() > prev.entries.len()
                    && payload.entries.starts_with(&prev.entries) =>
            {
                KvRebuildMode::Incremental
            }
            None if payload.entries.is_empty() && payload.session_summary.is_none() => {
                KvRebuildMode::CheckpointRestore
            }
            _ => KvRebuildMode::PrefixRebuild,
        };
        self.compacted_cache_payload_rebuilds
            .push((payload.clone(), reprime_audio_encoder));
        self.kv_ops.push(format!(
            "compact(turns={},reprime={reprime_audio_encoder})",
            payload.entries.len()
        ));
        let stats = KvCompactionStats {
            rebuild_mode: mode,
            prefill_tokens: match mode {
                KvRebuildMode::CheckpointRestore => 4,
                KvRebuildMode::Incremental => 24,
                KvRebuildMode::PrefixRebuild => payload.entries.len() * 20 + 4,
                KvRebuildMode::Full => payload.entries.len() * 20 + 64,
            },
            rebuild_ms: 0.1,
            restore_ms: Some(0.02),
            prefill_ms: Some(0.05),
            snapshot_ms: Some(0.02),
            reprime_ms: Some(if reprime_audio_encoder { 0.01 } else { 0.0 }),
        };
        self.last_kv_compaction = Some(stats);
        stats
    }

    fn open_model_utterance_internal(&mut self) {
        self.speaking_turns_opened += 1;
        self.external_speaking = false;
        self.active_utterance = self.utterances.pop_front();
        self.active_turn_frames = 0;
        self.active_hit_im_end = false;
        self.clauses_started = 0;
        self.clause_queue = ClausePlaybackQueue::new();
        self.active_spoken_text.clear();
    }

    fn step_external_internal(
        &mut self,
        measure_ttfa_t0: Option<Instant>,
    ) -> Result<SpeakStepResult> {
        let mut emitted_text = String::new();
        let mut emitted_frames = 0usize;
        let pcm_out: Vec<f32>;

        if self.external_active_chunks_left == 0 {
            if let Some(clause) = self.clause_queue.pop_clause_text() {
                self.clauses_started += 1;
                self.external_clauses_synthesized.push(clause.clone());
                emitted_text = clause;
                let total_chunks = self.external_chunks_per_clause.max(1);
                self.external_active_chunks_left = total_chunks - 1;
                self.clause_queue.active_clause_open = self.external_active_chunks_left > 0;
                emitted_frames = AUDIO_OUT_FRAMES_PER_CHUNK;
                self.active_turn_frames += emitted_frames;
                let amp = 0.22_f32 + ((self.clauses_started % 4) as f32) * 0.02;
                pcm_out = vec![amp; AUDIO_OUT_SAMPLES_PER_CHUNK];
            } else if self.clause_queue.text_turn_done {
                self.clause_queue.active_clause_open = false;
                pcm_out = Vec::new();
            } else {
                // Underrun wait: keep SPEAKING alive with 160 ms silence chunk.
                self.clause_queue.active_clause_open = false;
                pcm_out = vec![0.0_f32; AUDIO_OUT_SAMPLES_PER_CHUNK];
            }
        } else {
            self.external_active_chunks_left -= 1;
            self.clause_queue.active_clause_open = self.external_active_chunks_left > 0;
            emitted_frames = AUDIO_OUT_FRAMES_PER_CHUNK;
            self.active_turn_frames += emitted_frames;
            let amp = 0.18_f32 + ((self.clauses_started % 4) as f32) * 0.02;
            pcm_out = vec![amp; AUDIO_OUT_SAMPLES_PER_CHUNK];
        }

        if !emitted_text.is_empty() {
            self.active_spoken_text.push_str(&emitted_text);
        }

        let turn_done = self.clause_queue.text_turn_done
            && self.external_active_chunks_left == 0
            && !self.clause_queue.has_pending_clauses()
            && self.clause_queue.queued_samples() == 0;
        let ttfa = measure_ttfa_t0.map(|t0| {
            let elapsed = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
            P1aTurnTtfa {
                chunk: 0,
                auto_mixed_start: true,
                ttfa_mixed_start_ms: Some(elapsed),
                ttfa_first_audio_ms: (emitted_frames > 0).then_some(elapsed),
            }
        });
        Ok(SpeakStepResult {
            text: emitted_text,
            pcm_24k: (!pcm_out.is_empty()).then_some(pcm_out),
            audio_frames: Vec::new(),
            audio_frame_count: emitted_frames,
            turn_audio_frames: self.active_turn_frames,
            turn_done,
            hit_max_frames: false,
            close_with_reopen: false,
            ttfa,
            tool_call_xml: None,
            completed_clauses: Vec::new(),
            is_clause_audio_chunk: false,
            clause_index: self.clauses_started,
        })
    }
}

impl P1aFrontModel for InMemoryP1aFrontModel {
    type AudioEmbed = InMemoryAudioEmbed;

    fn sync_device(&self) -> Result<()> {
        Ok(())
    }

    fn encode_audio_chunk(
        &mut self,
        pcm_16k: &[f32],
        _is_last: bool,
        include_barge_mean: bool,
    ) -> Result<EncodedAudioChunk<Self::AudioEmbed>> {
        if let Some(msg) = self.next_encode_error.take() {
            return Err(DuplexError::Protocol(msg));
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        self.encoded_pcm_chunks.push(pcm_16k.to_vec());
        let signal = self.signals.pop_front().unwrap_or_default();
        let mean_f32 = include_barge_mean.then(|| vec![signal.p_barge]);
        Ok(EncodedAudioChunk {
            embed: InMemoryAudioEmbed { seq, signal },
            mean_f32,
        })
    }

    fn step_listening_audio(&mut self, embed: &Self::AudioEmbed) -> Result<Vec<f32>> {
        self.listening_seqs_fed.push(embed.seq);
        self.kv_ops.push(format!("listen({})", embed.seq));
        Ok(vec![embed.signal.p_bc, embed.signal.p_spk])
    }

    fn apply_checkpoint(&mut self, op: FrontCheckpointOp<'_>) -> Result<Option<KvCompactionStats>> {
        match op {
            FrontCheckpointOp::ResetSession { .. } => {
                self.session_reset_count += 1;
                self.primed_80ms_count += 1;
                self.active_utterance = None;
                self.active_turn_frames = 0;
                self.active_hit_im_end = false;
                self.clauses_started = 0;
                self.clause_queue = ClausePlaybackQueue::new();
                self.external_speaking = false;
                self.external_active_chunks_left = 0;
                self.active_spoken_text.clear();
                self.next_seq = 0;
                Ok(None)
            }
            FrontCheckpointOp::ResetPrefill => {
                self.prefill_reset_count += 1;
                self.kv_ops.push("reset_prefill".to_string());
                Ok(None)
            }
            FrontCheckpointOp::Compact {
                payload,
                reprime_audio_encoder,
            } => Ok(Some(
                self.apply_compact_internal(payload, reprime_audio_encoder),
            )),
            FrontCheckpointOp::StashPreSpeakAudio => {
                self.pre_speak_stash_count += 1;
                Ok(None)
            }
        }
    }

    fn begin_speak(&mut self, request: SpeakTurnRequest<'_>) -> Result<Option<KvCompactionStats>> {
        match request {
            SpeakTurnRequest::Model { .. } => {
                self.open_model_utterance_internal();
                Ok(None)
            }
            SpeakTurnRequest::ToolResponse { payload, .. } => {
                self.tool_response_speaking_turns.push(payload.clone());
                let stats = KvCompactionStats {
                    rebuild_mode: KvRebuildMode::Incremental,
                    prefill_tokens: 24,
                    rebuild_ms: 0.1,
                    restore_ms: Some(0.02),
                    prefill_ms: Some(0.06),
                    snapshot_ms: Some(0.02),
                    reprime_ms: Some(0.0),
                };
                self.last_kv_compaction = Some(stats);
                self.open_model_utterance_internal();
                Ok(Some(stats))
            }
            SpeakTurnRequest::DirectText {
                payload, user_text, ..
            } => {
                self.direct_text_speaking_turns
                    .push((payload.clone(), user_text.to_string()));
                let stats = KvCompactionStats {
                    rebuild_mode: KvRebuildMode::PrefixRebuild,
                    prefill_tokens: payload.entries.len() * 20 + 16,
                    rebuild_ms: 0.1,
                    restore_ms: Some(0.02),
                    prefill_ms: Some(0.08),
                    snapshot_ms: Some(0.0),
                    reprime_ms: Some(0.0),
                };
                self.last_kv_compaction = Some(stats);
                self.open_model_utterance_internal();
                Ok(Some(stats))
            }
            SpeakTurnRequest::ExternalStream { initial_clause, .. } => {
                self.external_speaking = true;
                self.external_active_chunks_left = 0;
                self.active_turn_frames = 0;
                self.clauses_started = 0;
                self.clause_queue = ClausePlaybackQueue::new();
                self.active_spoken_text.clear();
                if let Some(clause) = initial_clause.map(str::trim).filter(|c| !c.is_empty()) {
                    self.clause_queue.push_clause_text(clause.to_string());
                }
                Ok(None)
            }
        }
    }

    fn feed_external_stream(&mut self, input: ExternalStreamInput<'_>) -> Result<bool> {
        match input {
            ExternalStreamInput::Clause(clause_text) => {
                if !self.external_speaking || self.clause_queue.text_turn_done {
                    return Ok(false);
                }
                let trimmed = clause_text.trim();
                if trimmed.is_empty() {
                    return Ok(false);
                }
                self.clause_queue.push_clause_text(trimmed.to_string());
                Ok(true)
            }
            ExternalStreamInput::Finish => {
                if !self.external_speaking {
                    return Ok(false);
                }
                self.clause_queue.text_turn_done = true;
                Ok(true)
            }
        }
    }

    fn advance_speak_chunk(&mut self, request: SpeakAdvanceRequest) -> Result<SpeakStepResult> {
        match request.soft_duck {
            SoftDuckState::Normal => {}
            SoftDuckState::Ducked => self.soft_duck_chunks_observed += 1,
            SoftDuckState::Resuming => self.soft_duck_resumes_observed += 1,
        }
        if self.external_speaking {
            return self.step_external_internal(request.measure_ttfa_t0);
        }

        let step = self
            .active_utterance
            .as_mut()
            .and_then(|u| u.steps.pop_front())
            .unwrap_or(ScriptedSpeakStep {
                text: String::new(),
                frames: 0,
                pcm_amplitude: 0.0,
                custom_pcm_24k: None,
                turn_done: true,
                hit_max_frames: false,
                hit_im_end: true,
                extra_buffered_clause_samples: 0,
                tool_call_xml: None,
                completed_clauses: Vec::new(),
            });

        if let Some(raw_xml) = step.tool_call_xml {
            return Ok(SpeakStepResult {
                turn_audio_frames: self.active_turn_frames,
                turn_done: true,
                close_with_reopen: step.hit_im_end,
                tool_call_xml: Some(raw_xml),
                clause_index: self.clauses_started,
                ..SpeakStepResult::default()
            });
        }

        let frames_left = request
            .max_asst_audio_frames_per_turn
            .saturating_sub(self.active_turn_frames);
        let emitted_frames = step.frames.min(frames_left);
        self.active_turn_frames += emitted_frames;
        if step.hit_im_end {
            self.active_hit_im_end = true;
        }
        if !step.text.is_empty() {
            self.clauses_started += 1;
            self.active_spoken_text.push_str(&step.text);
        }

        let ttfa = request.measure_ttfa_t0.map(|t0| {
            let elapsed = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
            P1aTurnTtfa {
                chunk: 0,
                auto_mixed_start: true,
                ttfa_mixed_start_ms: Some(elapsed),
                ttfa_first_audio_ms: (emitted_frames > 0).then_some(elapsed),
            }
        });

        match request.speak_mode {
            SpeakMode::ClauseAudio => {
                if let Some(custom) = step.custom_pcm_24k {
                    self.clause_queue.push_pcm(&custom);
                } else if emitted_frames > 0 {
                    let n_samples =
                        AUDIO_OUT_SAMPLES_PER_CHUNK + step.extra_buffered_clause_samples;
                    self.clause_queue
                        .push_pcm(&vec![step.pcm_amplitude; n_samples]);
                }
                if step.turn_done
                    || self.active_turn_frames >= request.max_asst_audio_frames_per_turn
                {
                    self.clause_queue.text_turn_done = true;
                    self.clause_queue.active_clause_open = false;
                } else {
                    self.clause_queue.active_clause_open = true;
                }
                let pcm_out = self.clause_queue.pop_chunk(AUDIO_OUT_SAMPLES_PER_CHUNK);
                let turn_done = self.clause_queue.is_turn_drained() && step.turn_done;
                let hit_max_frames = step.hit_max_frames
                    || (self.active_turn_frames >= request.max_asst_audio_frames_per_turn
                        && self.clause_queue.queued_samples() == 0);
                let has_completed = !step.completed_clauses.is_empty();
                Ok(SpeakStepResult {
                    text: step.text,
                    pcm_24k: (!pcm_out.is_empty()).then_some(pcm_out),
                    audio_frames: Vec::new(),
                    audio_frame_count: emitted_frames,
                    turn_audio_frames: self.active_turn_frames,
                    turn_done,
                    hit_max_frames,
                    close_with_reopen: self.active_hit_im_end,
                    ttfa,
                    tool_call_xml: None,
                    completed_clauses: step.completed_clauses,
                    is_clause_audio_chunk: has_completed,
                    clause_index: self.clauses_started,
                })
            }
            SpeakMode::Interleaved => {
                let frames: Vec<Vec<u32>> = (0..emitted_frames)
                    .map(|k| vec![(100 + self.active_turn_frames + k) as u32; CODEBOOKS_PER_FRAME])
                    .collect();
                let hit_max_frames = step.hit_max_frames
                    || self.active_turn_frames >= request.max_asst_audio_frames_per_turn;
                Ok(SpeakStepResult {
                    text: step.text,
                    pcm_24k: step.custom_pcm_24k,
                    audio_frames: frames,
                    audio_frame_count: emitted_frames,
                    turn_audio_frames: self.active_turn_frames,
                    turn_done: step.turn_done,
                    hit_max_frames,
                    close_with_reopen: step.turn_done,
                    ttfa,
                    tool_call_xml: None,
                    completed_clauses: Vec::new(),
                    is_clause_audio_chunk: false,
                    clause_index: self.clauses_started,
                })
            }
        }
    }

    fn finish_speak(&mut self, disposition: SpeakEndDisposition<'_>) -> Result<SpeakEndOutcome> {
        let spoken_prefix = std::mem::take(&mut self.active_spoken_text);
        match disposition {
            SpeakEndDisposition::NaturalEnd { kv_action } => {
                self.external_speaking = false;
                self.active_utterance = None;
                let kv_compaction = match kv_action {
                    SpeakEndKvAction::CloseSpeakingTurn { close_with_reopen } => {
                        self.speaking_turns_closed.push(close_with_reopen);
                        None
                    }
                    SpeakEndKvAction::ReopenListening => {
                        self.speaking_turns_closed.push(false);
                        None
                    }
                    SpeakEndKvAction::DeferCompaction => None,
                    SpeakEndKvAction::CompactNow {
                        payload,
                        reprime_audio_encoder,
                    } => Some(self.apply_compact_internal(payload, reprime_audio_encoder)),
                };
                Ok(SpeakEndOutcome {
                    flushed_samples: 0,
                    spoken_prefix,
                    kv_compaction,
                })
            }
            SpeakEndDisposition::CommitBargeIn {
                speak_mode,
                kv_action,
            } => {
                let flushed_samples = if self.external_speaking {
                    self.external_aborts += 1;
                    self.external_speaking = false;
                    let active_rem = self.external_active_chunks_left * AUDIO_OUT_SAMPLES_PER_CHUNK;
                    self.external_active_chunks_left = 0;
                    self.clause_queue.clear_on_barge_in() + active_rem
                } else {
                    self.barge_in_aborts.push(speak_mode);
                    self.active_utterance = None;
                    if speak_mode == SpeakMode::ClauseAudio {
                        self.clause_queue.clear_on_barge_in()
                    } else {
                        0
                    }
                };
                let kv_compaction = match kv_action {
                    SpeakEndKvAction::CompactNow {
                        payload,
                        reprime_audio_encoder,
                    } => Some(self.apply_compact_internal(payload, reprime_audio_encoder)),
                    SpeakEndKvAction::ReopenListening
                    | SpeakEndKvAction::CloseSpeakingTurn { .. }
                    | SpeakEndKvAction::DeferCompaction => None,
                };
                Ok(SpeakEndOutcome {
                    flushed_samples,
                    spoken_prefix,
                    kv_compaction,
                })
            }
        }
    }

    fn next_backchannel_clip(
        &self,
        cursor: usize,
        _speak_mode: SpeakMode,
    ) -> Option<BackchannelClipRef<'_>> {
        if self.bc_clips.is_empty() {
            return None;
        }
        let clip = &self.bc_clips[cursor % self.bc_clips.len()];
        Some(BackchannelClipRef {
            text: &clip.text,
            pcm_chunks: &clip.pcm_chunks,
            frames: &clip.frames,
        })
    }

    fn transcribe_user_turn(
        &mut self,
        pcm_16k: &[f32],
        max_tokens: usize,
    ) -> Result<AsrTranscriptionOutput> {
        self.asr_calls.push((pcm_16k.len(), max_tokens));
        let text = self.asr_transcripts.pop_front().unwrap_or_default();
        let audio_ms = ((pcm_16k.len() as u64) * 1000) / u64::from(AUDIO_IN_SAMPLE_RATE);
        let decode_steps = text.chars().count().min(max_tokens);
        Ok(AsrTranscriptionOutput {
            text,
            prepare_audio_ms: 0.0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decode_steps,
            audio_ms,
        })
    }

    fn reload_execution_harness(
        &mut self,
        harness: Arc<ExecutionHarness>,
        _tool_defs: Option<Vec<Value>>,
        prewarm_tool_fillers: bool,
        _seed: u64,
        run_spec: &P1aRunSpec,
    ) -> Result<HarnessReloadArtifacts> {
        if let Some(msg) = self.next_reload_error.take() {
            return Err(DuplexError::Protocol(msg));
        }
        let clause_audio_cfg = resolve_effective_clause_audio_config(&harness, run_spec);
        let new_bc_clips = Self::build_bc_clips_from_harness(&harness);
        let tool_filler_clips = if prewarm_tool_fillers {
            harness
                .fillers()
                .tool_phrases
                .iter()
                .enumerate()
                .map(|(idx, _)| vec![1200i16 + (idx as i16) * 50; AUDIO_OUT_SAMPLES_PER_CHUNK])
                .collect()
        } else {
            Vec::new()
        };
        let thinking_filler_clips = harness
            .fillers()
            .thinking_phrases
            .iter()
            .enumerate()
            .map(|(idx, _)| vec![900i16 + (idx as i16) * 50; AUDIO_OUT_SAMPLES_PER_CHUNK])
            .collect();
        self.bc_clips = new_bc_clips;
        self.prefix_revision = self.prefix_revision.saturating_add(1);
        self.reload_count += 1;
        self.harness = Arc::clone(&harness);
        self.kv_ops
            .push(format!("reload_harness({})", harness.short_fingerprint()));
        Ok(HarnessReloadArtifacts {
            harness,
            clause_audio_cfg,
            tool_filler_clips,
            thinking_filler_clips,
            prefix_revision: self.prefix_revision,
            backchannel_clip_count: self.bc_clips.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn silence_chunk() -> Vec<f32> {
        vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]
    }

    fn voiced_chunk(amp: f32) -> Vec<f32> {
        (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                amp * (0.60 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.30 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.10 * (2.0 * std::f32::consts::PI * 880.0 * t).sin())
            })
            .collect()
    }

    fn event_names(step: &P1aStepOutput) -> Vec<&str> {
        step.events
            .iter()
            .filter_map(|e| e.get("event").and_then(Value::as_str))
            .collect()
    }

    #[test]
    fn weight_free_stepper_idle_listening_triggers_idle_compact_reset_without_speaking() {
        let cfg = P1aGateConfigV2 {
            idle_compact_silent_chunks: 4,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal {
                p_bc: 0.9,
                p_spk: 0.95,
                p_barge: 0.0,
            };
            6
        ];
        let front = InMemoryP1aFrontModel::new(signals, []);
        let mut stepper = P1aCoreStepper::new(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            20_261_225,
            0.4,
        )
        .expect("create stepper");

        assert_eq!(stepper.front().primed_80ms_count, 1);

        let sil = silence_chunk();
        let mut compact_events = 0usize;
        for c in 0..6u64 {
            let out = stepper.step_chunk(c, &sil, c == 5).expect("step");
            assert!(out.is_silent, "pure silence must never speak (chunk {c})");
            assert_eq!(out.decision_kind, ChunkDecisionKind::Silent);
            assert_eq!(out.mode_after, P1aCoreMode::Listening);
            if event_names(&out).contains(&"IDLE_COMPACT_RESET") {
                compact_events += 1;
            }
        }
        assert_eq!(compact_events, 1);
        assert_eq!(stepper.front().prefill_reset_count, 1);
        assert_eq!(stepper.front().speaking_turns_opened, 0);
        assert_eq!(stepper.front().listening_seqs_fed, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn weight_free_stepper_sidechain_backchannel_post_bc_hold_and_upgrade_to_speak_onset() {
        let cfg = P1aGateConfigV2 {
            bc_min_turn_chunks: 4,
            bc_cooldown_chunks: 10,
            post_bc_hold_chunks: 3,
            post_bc_min_silence_chunks: 4,
            post_bc_window_chunks: 8,
            speak_confirm_chunks: 2,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };

        // Schedule:
        //  0..2: silence calibration (noise floor)
        //  2..6: voiced user narrative (4 chunks, turn_chunks reaches 6 >= 4)
        //  6:    1-chunk micro-pause with high p_bc -> BACKCHANNEL ("嗯", kv_polluted=false)
        //  7..9: 2-chunk pause (silence_run=2,3 < 4) with high p_spk=0.95 -> MUST stay silent due to post_bc_hold!
        //  9..11: sustained silence (silence_run=4,5 >= 4) with low p_spk=0.06 -> post_bc_upgrade confirms SPEAK_ONSET on chunk 10!
        let mut signals = vec![ScriptedChunkSignal::default(); 6];
        signals.push(ScriptedChunkSignal {
            p_bc: 0.80,
            p_spk: 0.50,
            p_barge: 0.0,
        }); // chunk 6: BC
        signals.push(ScriptedChunkSignal {
            p_bc: 0.10,
            p_spk: 0.95,
            p_barge: 0.0,
        }); // chunk 7: post_bc_hold blocks fast onset
        signals.push(ScriptedChunkSignal {
            p_bc: 0.10,
            p_spk: 0.95,
            p_barge: 0.0,
        }); // chunk 8: post_bc_hold blocks fast onset
        signals.push(ScriptedChunkSignal {
            p_bc: 0.05,
            p_spk: 0.08,
            p_barge: 0.0,
        }); // chunk 9: silence_run=4, streak=1
        signals.push(ScriptedChunkSignal {
            p_bc: 0.05,
            p_spk: 0.08,
            p_barge: 0.0,
        }); // chunk 10: silence_run=5, streak=2 -> SPEAK_ONSET { post_bc_upgrade: true }

        let utterance =
            ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("好的收到。", 2, true)]);
        let front = InMemoryP1aFrontModel::new(signals, [utterance]);
        let mut stepper = P1aCoreStepper::new(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .expect("create stepper");

        let sil = silence_chunk();
        let spk = voiced_chunk(0.20);

        for c in 0..6u64 {
            let pcm = if c < 2 { &sil } else { &spk };
            let out = stepper.step_chunk(c, pcm, false).expect("listen");
            assert!(out.is_silent);
            assert!(out.events.is_empty());
        }

        // Chunk 6: micro-pause -> side-chain BACKCHANNEL without closing user listening KV stream.
        let bc_out = stepper.step_chunk(6, &sil, false).expect("bc");
        assert!(!bc_out.is_silent);
        assert_eq!(bc_out.decision_kind, ChunkDecisionKind::SpeechText);
        assert_eq!(bc_out.spoken_text, "嗯");
        assert!(bc_out.audio_pcm_24k.is_some());
        assert_eq!(bc_out.mode_after, P1aCoreMode::Listening);
        assert_eq!(event_names(&bc_out), vec!["BACKCHANNEL"]);
        assert_eq!(bc_out.events[0]["kv_polluted"], false);
        assert_eq!(stepper.front().speaking_turns_opened, 0);

        // Chunks 7..8: post_bc_hold MUST prevent premature SPEAK_ONSET even with p_spk = 0.95.
        for c in 7..9u64 {
            let hold_out = stepper.step_chunk(c, &sil, false).expect("hold");
            assert!(hold_out.is_silent, "chunk {c} must be held by post_bc_hold");
            assert_eq!(hold_out.mode_after, P1aCoreMode::Listening);
            assert_eq!(stepper.front().speaking_turns_opened, 0);
        }

        // Chunk 9: silence_run=4 starts post_bc_upgrade confirmation streak (1/2).
        let c9 = stepper.step_chunk(9, &sil, false).expect("c9");
        assert!(c9.is_silent);
        assert_eq!(c9.mode_after, P1aCoreMode::Listening);

        // Chunk 10: silence_run=5 completes post_bc_upgrade -> SPEAK_ONSET + 1-chunk UTTERANCE_EOS!
        let c10 = stepper.step_chunk(10, &sil, true).expect("c10");
        assert!(!c10.is_silent);
        assert_eq!(c10.spoken_text, "好的收到。");
        assert_eq!(event_names(&c10), vec!["SPEAK_ONSET", "UTTERANCE_EOS"]);
        assert_eq!(c10.events[0]["post_bc_upgrade"], true);
        assert!(c10.ttfa.is_some());
        assert_eq!(c10.mode_after, P1aCoreMode::Listening);
        assert_eq!(stepper.front().speaking_turns_opened, 1);
        assert_eq!(stepper.front().speaking_turns_closed, vec![true]);
    }

    #[test]
    fn weight_free_stepper_clause_audio_and_interleaved_full_speak_to_utterance_eos() {
        for mode in [SpeakMode::ClauseAudio, SpeakMode::Interleaved] {
            let cfg = P1aGateConfigV2 {
                speak_confirm_chunks: 1,
                speak_min_speech_chunks: 2,
                ..P1aGateConfigV2::default()
            };
            let signals = vec![
                ScriptedChunkSignal::default(), // 0: sil
                ScriptedChunkSignal::default(), // 1: sil
                ScriptedChunkSignal::default(), // 2: user speech
                ScriptedChunkSignal::default(), // 3: user speech
                ScriptedChunkSignal {
                    p_bc: 0.0,
                    p_spk: 0.90,
                    p_barge: 0.0,
                }, // 4: SPEAK_ONSET
                ScriptedChunkSignal::default(), // 5: speaking chunk 2
                ScriptedChunkSignal::default(), // 6: speaking chunk 3 -> EOS
            ];
            let utterance = ScriptedUtterance::from_steps([
                ScriptedSpeakStep::chunk("今天天气晴朗，", 2, false),
                ScriptedSpeakStep::chunk("", 2, false),
                ScriptedSpeakStep::chunk("适合出门散步。", 2, true),
            ]);

            let front = InMemoryP1aFrontModel::new(signals, [utterance]);
            let mut stepper = P1aCoreStepper::new(
                front,
                DirectProbGateScorer::new(cfg),
                mode,
                ClauseAudioConfig::default(),
                1234,
                0.4,
            )
            .expect("create stepper");

            let sil = silence_chunk();
            let spk = voiced_chunk(0.20);
            for c in 0..4u64 {
                let pcm = if c < 2 { &sil } else { &spk };
                let out = stepper.step_chunk(c, pcm, false).unwrap();
                assert!(out.is_silent);
            }

            // Chunk 4: SPEAK_ONSET
            let s0 = stepper.step_chunk(4, &sil, false).unwrap();
            assert!(!s0.is_silent);
            assert_eq!(s0.decision_kind, ChunkDecisionKind::SpeechText);
            assert_eq!(s0.spoken_text, "今天天气晴朗，");
            assert_eq!(s0.mode_after, P1aCoreMode::Speaking);
            assert_eq!(event_names(&s0), vec!["SPEAK_ONSET"]);
            assert_eq!(s0.events[0]["speak_mode"], mode.as_str());
            assert!(s0.ttfa.as_ref().is_some_and(|t| t.chunk == 4));
            if mode == SpeakMode::ClauseAudio {
                assert!(s0.audio_pcm_24k.is_some());
                assert!(s0.audio_frames.is_empty());
            } else {
                assert!(s0.audio_pcm_24k.is_none());
                assert_eq!(s0.audio_frames.len(), 2);
            }

            // Chunk 5: SpeechCont (no text delta, 2 audio frames)
            let s1 = stepper.step_chunk(5, &sil, false).unwrap();
            assert!(!s1.is_silent);
            assert_eq!(s1.decision_kind, ChunkDecisionKind::SpeechCont);
            assert_eq!(s1.mode_after, P1aCoreMode::Speaking);
            assert!(s1.events.is_empty());

            // Chunk 6: final chunk -> UTTERANCE_EOS, back to Listening
            let s2 = stepper.step_chunk(6, &sil, true).unwrap();
            assert!(!s2.is_silent);
            assert_eq!(s2.decision_kind, ChunkDecisionKind::SpeechText);
            assert_eq!(s2.spoken_text, "适合出门散步。");
            assert_eq!(s2.mode_after, P1aCoreMode::Listening);
            assert_eq!(event_names(&s2), vec!["UTTERANCE_EOS"]);
            assert_eq!(s2.events[0]["turn_frames"], 6);
            assert_eq!(stepper.front().speaking_turns_opened, 1);
            assert_eq!(stepper.front().speaking_turns_closed, vec![true]);
            assert_eq!(stepper.pending_barge_ring_len(), 0);
        }
    }

    #[test]
    fn weight_free_stepper_barge_in_replays_3_chunk_ring_buffer_losslessly_and_flushes() {
        for mode in [SpeakMode::ClauseAudio, SpeakMode::Interleaved] {
            let cfg = P1aGateConfigV2 {
                speak_confirm_chunks: 1,
                speak_min_speech_chunks: 2,
                barge_min_speaking_chunks: 3,
                barge_confirm_chunks: 1,
                barge_min_snr_db: 4.0,
                tau_barge: 0.65,
                barge_replay_chunks: 3, // Exercise full 3-chunk lossless ring replay!
                ..P1aGateConfigV2::default()
            };

            // Chunks:
            //  0..2: silence calibration
            //  2..4: user speech -> chunk 4 triggers SPEAK_ONSET (speaking_elapsed becomes 1)
            //  5:    speaking (elapsed=1 -> 2), user starts talking (seq=5)
            //  6:    speaking (elapsed=2 -> 3), user talks (seq=6)
            //  7:    speaking (elapsed=3 >= 3), user talks loudly with p_barge=0.92 (seq=7) -> YIELD_BARGE_IN!
            //        Ring buffer holds exact [seq 5, seq 6, seq 7] -> all 3 replayed chronologically!
            //  8:    back in Listening; high p_spk triggers next turn cleanly!
            let signals = vec![
                ScriptedChunkSignal::default(), // 0
                ScriptedChunkSignal::default(), // 1
                ScriptedChunkSignal::default(), // 2
                ScriptedChunkSignal::default(), // 3
                ScriptedChunkSignal {
                    p_bc: 0.0,
                    p_spk: 0.90,
                    p_barge: 0.0,
                }, // 4: SPEAK_ONSET
                ScriptedChunkSignal {
                    p_bc: 0.0,
                    p_spk: 0.0,
                    p_barge: 0.20,
                }, // 5: ring[0]
                ScriptedChunkSignal {
                    p_bc: 0.0,
                    p_spk: 0.0,
                    p_barge: 0.40,
                }, // 6: ring[1]
                ScriptedChunkSignal {
                    p_bc: 0.0,
                    p_spk: 0.0,
                    p_barge: 0.92,
                }, // 7: ring[2] -> YIELD_BARGE_IN
                ScriptedChunkSignal {
                    p_bc: 0.0,
                    p_spk: 0.0,
                    p_barge: 0.0,
                }, // 8: Listening after replay (user continues interrupting utterance)
                ScriptedChunkSignal {
                    p_bc: 0.0,
                    p_spk: 0.95,
                    p_barge: 0.0,
                }, // 9: user finishes interrupting utterance -> next turn SPEAK_ONSET
            ];

            let mut step_with_extra = ScriptedSpeakStep::chunk("这是第一段", 2, false);
            step_with_extra.extra_buffered_clause_samples = 1920; // leaves buffered PCM in queue!
            let utt1 = ScriptedUtterance::from_steps([
                step_with_extra,
                ScriptedSpeakStep::chunk("继续讲第二段", 2, false),
                ScriptedSpeakStep::chunk("继续讲第三段", 2, false),
                ScriptedSpeakStep::chunk("永远不会被说完", 2, true),
            ]);
            let utt2 =
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("好的换话题。", 2, true)]);

            let front = InMemoryP1aFrontModel::new(signals, [utt1, utt2]);
            let mut stepper = P1aCoreStepper::new(
                front,
                DirectProbGateScorer::new(cfg),
                mode,
                ClauseAudioConfig::default(),
                99,
                0.4,
            )
            .expect("create stepper");

            let sil = silence_chunk();
            let spk = voiced_chunk(0.22);

            for c in 0..4u64 {
                let pcm = if c < 2 { &sil } else { &spk };
                stepper.step_chunk(c, pcm, false).unwrap();
            }
            // Chunk 4: SPEAK_ONSET
            let onset = stepper.step_chunk(4, &sil, false).unwrap();
            assert_eq!(onset.mode_after, P1aCoreMode::Speaking);
            assert_eq!(stepper.front().listening_seqs_fed, vec![0, 1, 2, 3, 4]);

            // Chunks 5..6: user begins barge-in while model still speaks (accumulating in ring buffer)
            let s5 = stepper.step_chunk(5, &spk, false).unwrap();
            assert_eq!(s5.mode_after, P1aCoreMode::Speaking);
            assert_eq!(stepper.pending_barge_ring_len(), 1);

            let s6 = stepper.step_chunk(6, &spk, false).unwrap();
            assert_eq!(s6.mode_after, P1aCoreMode::Speaking);
            assert_eq!(stepper.pending_barge_ring_len(), 2);

            // Chunk 7: barge-in confirms -> YIELD_BARGE_IN + lossless chronological replay of [5, 6, 7]!
            let barge = stepper.step_chunk(7, &spk, false).unwrap();
            assert!(barge.is_silent);
            assert!(barge.flush_playback);
            assert_eq!(barge.decision_kind, ChunkDecisionKind::Silent);
            assert_eq!(barge.mode_after, P1aCoreMode::Listening);
            assert_eq!(event_names(&barge), vec!["YIELD_BARGE_IN"]);
            assert_eq!(barge.events[0]["replayed_chunks"], 3);
            if mode == SpeakMode::ClauseAudio {
                assert_eq!(barge.events[0]["flushed_samples"], 1920);
            } else {
                assert_eq!(barge.events[0]["flushed_samples"], 0);
            }
            assert_eq!(stepper.pending_barge_ring_len(), 0);
            assert_eq!(stepper.front().barge_in_aborts, vec![mode]);
            // Exact chronological replay check: chunks 0..=4 during initial listen, then 5, 6, 7 replayed!
            assert_eq!(
                stepper.front().listening_seqs_fed,
                vec![0, 1, 2, 3, 4, 5, 6, 7]
            );

            // Chunks 8..9: user continues interrupting utterance and receives a clean new reply.
            let _ = stepper.step_chunk(8, &spk, false).unwrap();
            let next_reply = stepper.step_chunk(9, &spk, true).unwrap();
            assert_eq!(
                event_names(&next_reply),
                vec!["SPEAK_ONSET", "UTTERANCE_EOS"]
            );
            assert_eq!(next_reply.spoken_text, "好的换话题。");
            assert_eq!(stepper.front().speaking_turns_opened, 2);
        }
    }

    #[test]
    fn weight_free_stepper_enforces_max_asst_audio_frames_cap_with_maxlen_stop() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            max_asst_audio_frames_per_turn: 4,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.90,
                p_barge: 0.0,
            },
            ScriptedChunkSignal::default(),
        ];
        let utt = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("第一句", 2, false),
            ScriptedSpeakStep::chunk("第二句", 2, false),
            ScriptedSpeakStep::chunk("第三句不应触发", 2, true),
        ]);
        let front = InMemoryP1aFrontModel::new(signals, [utt]);
        let mut stepper = P1aCoreStepper::new(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::Interleaved,
            ClauseAudioConfig::default(),
            7,
            0.4,
        )
        .unwrap();

        let sil = silence_chunk();
        let spk = voiced_chunk(0.2);
        for c in 0..4u64 {
            stepper
                .step_chunk(c, if c < 2 { &sil } else { &spk }, false)
                .unwrap();
        }
        let s4 = stepper.step_chunk(4, &sil, false).unwrap();
        assert_eq!(s4.mode_after, P1aCoreMode::Speaking);

        let s5 = stepper.step_chunk(5, &sil, true).unwrap();
        assert_eq!(s5.mode_after, P1aCoreMode::Listening);
        assert_eq!(event_names(&s5), vec!["UTTERANCE_MAXLEN_STOP"]);
        assert_eq!(s5.events[0]["turn_frames"], 4);
        assert_eq!(stepper.front().speaking_turns_closed, vec![false]);
    }

    #[test]
    fn weight_free_offline_hooks_preserve_raw_pcm_bit_for_bit_without_live_preprocessing() {
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        // Include DC-offset quiet speech and low-level noise that LiveMicConditioner would alter
        // (DC high-pass + positive AGC) if live hooks were accidentally enabled in offline mode.
        let dc_quiet: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                0.025 + 0.008 * (2.0 * std::f32::consts::PI * 240.0 * t).sin()
            })
            .collect();
        let raw_chunks = [silence_chunk(), dc_quiet.clone(), voiced_chunk(0.18)];

        let front = InMemoryP1aFrontModel::new(vec![ScriptedChunkSignal::default(); 3], []);
        let mut stepper = P1aCoreStepper::new(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            20_261_225,
            0.4,
        )
        .unwrap();

        for (i, ch) in raw_chunks.iter().enumerate() {
            let out = stepper.step_chunk(i as u64, ch, i == 2).unwrap();
            assert!(!out.echo_suppressed);
            assert!(!out.kv_compacted);
        }

        assert_eq!(stepper.front().encoded_pcm_chunks.len(), raw_chunks.len());
        for (idx, (expected, actual)) in raw_chunks
            .iter()
            .zip(stepper.front().encoded_pcm_chunks.iter())
            .enumerate()
        {
            assert_eq!(expected.len(), actual.len(), "chunk {idx} len");
            for (s_i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
                assert_eq!(
                    e.to_bits(),
                    a.to_bits(),
                    "offline hooks must pass raw PCM bit-for-bit unchanged (chunk {idx}, sample {s_i})"
                );
            }
        }
        assert!(stepper.front().compacted_cache_payload_rebuilds.is_empty());
        assert!(stepper.front().asr_calls.is_empty());
    }

    #[test]
    fn narrowed_front_model_seam_contract_listen_speak_soft_duck_barge_in_and_compact() {
        // 1. Source-level guard: `pub trait P1aFrontModel` must stay strictly <= 12 methods.
        let src = include_str!("p1a_stepper.rs");
        let trait_start = src
            .find("pub trait P1aFrontModel {")
            .expect("P1aFrontModel trait present");
        let trait_body = &src[trait_start..];
        let trait_end = trait_body
            .find("\n}\n")
            .expect("P1aFrontModel closing brace");
        let method_count = trait_body[..trait_end]
            .lines()
            .filter(|line| line.trim_start().starts_with("fn "))
            .count();
        assert!(
            method_count <= 12,
            "P1aFrontModel must remain narrowed to <= 12 coarse-grained methods, got {method_count}"
        );
        assert_eq!(method_count, 11);

        // 2. Direct coarse-grained seam lifecycle:
        //    ResetSession -> encode_audio_chunk -> step_listening_audio -> begin_speak ->
        //    SoftDuckState::Ducked (zero flush, zero abort, zero KV mutation) ->
        //    SoftDuckState::Resuming (seamless clause continuity) ->
        //    CommitBargeIn (immediate TTS abort, exact flushed_samples + spoken_prefix) ->
        //    Compact checkpoint.
        let mut s1 = ScriptedSpeakStep::chunk("第一句，", 2, false);
        s1.extra_buffered_clause_samples = 1920;
        let utt = ScriptedUtterance::from_steps([
            s1,
            ScriptedSpeakStep::chunk("第二句，", 2, false),
            ScriptedSpeakStep::chunk("第三句，", 2, false),
            ScriptedSpeakStep::chunk("不会被说完。", 2, true),
        ]);
        let signals = vec![
            ScriptedChunkSignal {
                p_bc: 0.1,
                p_spk: 0.2,
                p_barge: 0.0,
            },
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.85,
            },
        ];
        let mut front = InMemoryP1aFrontModel::new(signals, [utt]);
        let _ = front
            .apply_checkpoint(FrontCheckpointOp::ResetSession {
                seed: 42,
                audio_temperature: 0.4,
            })
            .expect("reset session");
        assert_eq!(front.primed_80ms_count, 1);

        let enc_listen = front
            .encode_audio_chunk(&silence_chunk(), false, false)
            .expect("encode listen");
        assert!(enc_listen.mean_f32.is_none());
        let h_t = front
            .step_listening_audio(&enc_listen.embed)
            .expect("step listen");
        assert_eq!(h_t, vec![0.1, 0.2]);

        let _ = front
            .begin_speak(SpeakTurnRequest::Model {
                speak_mode: SpeakMode::ClauseAudio,
                clause_cfg: ClauseAudioConfig::default(),
            })
            .expect("begin speak");
        let step1 = front
            .advance_speak_chunk(SpeakAdvanceRequest {
                speak_mode: SpeakMode::ClauseAudio,
                clause_cfg: ClauseAudioConfig::default(),
                max_asst_audio_frames_per_turn: 20,
                audio_temperature: 0.4,
                measure_ttfa_t0: None,
                soft_duck: SoftDuckState::Normal,
            })
            .expect("step 1");
        assert_eq!(step1.text, "第一句，");
        assert_eq!(step1.clause_index, 1);

        // Soft-Duck observation chunk: MUST keep speaking state, buffered PCM, and KV intact!
        let enc_barge = front
            .encode_audio_chunk(&voiced_chunk(0.2), false, true)
            .expect("encode speaking chunk");
        assert_eq!(enc_barge.mean_f32, Some(vec![0.85]));
        let step_duck = front
            .advance_speak_chunk(SpeakAdvanceRequest {
                speak_mode: SpeakMode::ClauseAudio,
                clause_cfg: ClauseAudioConfig::default(),
                max_asst_audio_frames_per_turn: 20,
                audio_temperature: 0.4,
                measure_ttfa_t0: None,
                soft_duck: SoftDuckState::Ducked,
            })
            .expect("step ducked");
        assert_eq!(step_duck.text, "第二句，");
        assert_eq!(front.soft_duck_chunks_observed, 1);
        assert!(front.barge_in_aborts.is_empty());

        // Soft-Duck resume: continues seamlessly without destroying active speaking context.
        let step_resume = front
            .advance_speak_chunk(SpeakAdvanceRequest {
                speak_mode: SpeakMode::ClauseAudio,
                clause_cfg: ClauseAudioConfig::default(),
                max_asst_audio_frames_per_turn: 20,
                audio_temperature: 0.4,
                measure_ttfa_t0: None,
                soft_duck: SoftDuckState::Resuming,
            })
            .expect("step resuming");
        assert_eq!(step_resume.text, "第三句，");
        assert_eq!(front.soft_duck_resumes_observed, 1);
        assert!(front.barge_in_aborts.is_empty());

        // Hard CommitBargeIn: immediately aborts TTS, returns exact flushed samples + spoken prefix,
        // cleans speaking context, and compacts checkpoint atomically.
        let payload = CompactedHistoryPayload {
            entries: vec![LiveHistoryEntry::Qa {
                user_text: "测试".into(),
                assistant_text: "第一句，第二句，第三句，".into(),
            }],
            session_summary: None,
            history_revision: 1,
            summary_revision: 0,
        };
        let end = front
            .finish_speak(SpeakEndDisposition::CommitBargeIn {
                speak_mode: SpeakMode::ClauseAudio,
                kv_action: SpeakEndKvAction::CompactNow {
                    payload: &payload,
                    reprime_audio_encoder: false,
                },
            })
            .expect("commit barge-in");
        assert_eq!(end.flushed_samples, 1920);
        assert_eq!(end.spoken_prefix, "第一句，第二句，第三句，");
        assert!(end.kv_compaction.is_some());
        assert_eq!(front.barge_in_aborts, vec![SpeakMode::ClauseAudio]);
        assert_eq!(front.compacted_cache_payload_rebuilds.len(), 1);
    }

    #[test]
    fn clause_audio_stepper_exceeds_220_frames_without_maxlen_stop() {
        // Gate config retains legacy 220-frame cap for Interleaved; ClauseAudio must ignore 220
        // and use `CLAUSE_AUDIO_SOFT_MAX_TURN_FRAMES` (600) so a 260-frame turn completes cleanly.
        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        assert_eq!(cfg.max_asst_audio_frames_per_turn, 220);

        let mut signals = vec![ScriptedChunkSignal::default(); 4];
        signals.push(ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.90,
            p_barge: 0.0,
        });
        signals.extend(std::iter::repeat_n(ScriptedChunkSignal::default(), 140));

        // 130 chunks × 2 frames = 260 frames (> 220 legacy cap, < 600 soft cap).
        let mut steps: Vec<ScriptedSpeakStep> = (0..129)
            .map(|i| {
                let text = if i % 26 == 0 {
                    format!("第{}句，", (i / 26) + 1)
                } else {
                    String::new()
                };
                ScriptedSpeakStep::chunk(text, 2, false)
            })
            .collect();
        steps.push(ScriptedSpeakStep::chunk("最后完整收尾。", 2, true));
        let utt = ScriptedUtterance::from_steps(steps);

        let front = InMemoryP1aFrontModel::new(signals, [utt]);
        let mut stepper = P1aCoreStepper::new(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            17,
            0.4,
        )
        .unwrap();

        let sil = silence_chunk();
        let spk = voiced_chunk(0.2);
        for c in 0..4u64 {
            stepper
                .step_chunk(c, if c < 2 { &sil } else { &spk }, false)
                .unwrap();
        }
        let mut terminal_events: Vec<Value> = Vec::new();
        for c in 4..140u64 {
            let out = stepper.step_chunk(c, &sil, false).unwrap();
            for ev in out.events {
                if matches!(
                    ev.get("event").and_then(Value::as_str),
                    Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                ) {
                    terminal_events.push(ev);
                }
            }
            if !terminal_events.is_empty() {
                assert_eq!(out.mode_after, P1aCoreMode::Listening);
                break;
            }
        }
        assert_eq!(terminal_events.len(), 1);
        assert_eq!(terminal_events[0]["event"], "UTTERANCE_EOS");
        assert_eq!(terminal_events[0]["turn_frames"], 260);
    }

    #[test]
    fn stepper_prefers_utterance_maxlen_stop_when_hit_max_frames_and_turn_done_coincide() {
        use crate::{
            live_session::LiveP1aSession,
            turn_core::{DuplexEvent, ledger::chunk_output_to_duplex_events},
        };

        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal::default(),
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.90,
                p_barge: 0.0,
            },
            ScriptedChunkSignal::default(),
        ];
        // Reproduces the exact masked bug: `turn_done == true` AND `hit_max_frames == true`
        // alongside `CompletedClauseStats { hit_max_frames: true }`.
        let truncated_clause = CompletedClauseStats {
            clause_index: 1,
            text: "超长单句被硬保护截断。".into(),
            normalized_text: "超长单句被硬保护截断。".into(),
            clause_frames: 150,
            clause_total_audio_ms: 12_000,
            hit_max_frames: true,
            tts_gen_ms: 420.0,
            pause_after_ms: 0,
        };
        let utt = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("超长单句", 2, false),
            ScriptedSpeakStep::chunk("被硬保护截断。", 2, true)
                .with_hit_max_frames(true)
                .with_completed_clauses(vec![truncated_clause]),
        ]);
        let front = InMemoryP1aFrontModel::new(signals, [utt]);
        let mut session = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            19,
            0.4,
        )
        .unwrap();

        let sil = silence_chunk();
        let spk = voiced_chunk(0.2);
        for c in 0..4u64 {
            let _ = session.step_chunk(if c < 2 { &sil } else { &spk }).unwrap();
        }
        let onset = session.step_chunk(&sil).unwrap();
        assert_eq!(onset.event.as_deref(), Some("SPEAK_ONSET"));

        let terminal = session.step_chunk(&sil).unwrap();
        assert_eq!(
            terminal.event.as_deref(),
            Some("UTTERANCE_MAXLEN_STOP"),
            "hit_max_frames == true must never be masked as UTTERANCE_EOS"
        );

        let duplex_events = chunk_output_to_duplex_events(&terminal, None, |s| s.to_string());
        let speak_done_reason = duplex_events.iter().find_map(|ev| match ev {
            DuplexEvent::SpeakDone { reason, .. } => Some(reason.as_str()),
            _ => None,
        });
        let clause_hit_max = duplex_events.iter().find_map(|ev| match ev {
            DuplexEvent::ClauseEmitted { hit_max_frames, .. } => Some(*hit_max_frames),
            _ => None,
        });
        assert_eq!(speak_done_reason, Some("UTTERANCE_MAXLEN_STOP"));
        assert_eq!(clause_hit_max, Some(true));
    }
}
