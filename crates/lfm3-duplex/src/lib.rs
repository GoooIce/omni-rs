//! `lfm3-duplex`: 160 ms `P1aContinuous` full-duplex Chinese voice interaction runtime,
//! `lfm3-duplex-v1` protocol contract, and `omni-lfm3` `FrontModelGuard` boundary.
//!
//! Implements `docs/adr/0017-lfm3-duplex-time-sliced-architecture.md` and
//! `docs/adr/0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md` (including the
//! 2026-12-28 Path B amendment).

pub mod acoustic_frontend;
pub mod audio_transport;
mod background_tasks;
mod clause_audio;
mod error;
mod eval_io;
pub mod execution;
mod execution_harness;
mod harness_replay;
mod http_codec;
pub mod live_history;
// Minimal compatibility shim preserving untouched `execution/` imports after deleting `live_mic.rs`.
pub(crate) mod live_mic {
    pub use crate::live_history::LiveHistoryEntry;
}
mod live_session;
pub mod macos_vpio;
mod mcp_client;
mod model_escalation;
mod outbound_http;
mod p1a_engine;
mod p1a_eval;
mod p1a_event_log;
mod p1a_gate;
mod p1a_prompt;
mod p1a_protocol;
mod p1a_run_spec;
mod p1a_server;
pub mod p1a_stepper;
mod p1a_transport;
mod p1a_turn_orchestrator;
pub mod protocol;
mod runtime;
pub mod session_host;
pub mod spoken_surface;
mod tool_router;
mod tool_runtime;
pub mod transcriber;
pub mod turn_core;
pub mod vocos_sidecar;
pub mod voice_mem_hook;

pub use audio_transport::{
    DownlinkPacket, DuplexAudioTransport, InMemoryChannelTransportAdapter, InMemoryTransportPeer,
    TransportFuture, UplinkPacket, UplinkPushOutcome, WebSocketBrowserAdapter,
};

pub use acoustic_frontend::{
    ACOUSTIC_FEAT_DIM_V2, AcousticBargePlan, AcousticChunkInput, AcousticFrontEnd,
    AcousticReplayCase, AcousticReplayCaseReport, AcousticReplaySuite, AcousticReplaySuiteReport,
    AcousticTrace, BargeDisposition, BurnFlexSpeakerEmbedder, CaptureProfile,
    CausalAcousticStateV2, DeterministicFixtureEmbedder, DualEchoCheckResult, DualRefEchoGuard,
    ListenDisposition, LiveEchoGuardConfig, LiveMicConditioner, LiveMicConditionerConfig,
    MAX_RESUME_RAMP_MS, PlaybackGainDirective, PlaybackRefUpdate, PreparedChunk,
    SPEAKER_FBANK_MELS, SPEAKER_GATE_BARGE_RING_CAPACITY, SPEAKER_GATE_WORKER_THREAD_NAME,
    SpeakerGateConfig, SpeakerGateSettings, SpeakerGateTimeoutPolicy, SpeakerModelTopology,
    VOICEPRINT_SCHEMA_VERSION, VoiceprintProfile, encode_safetensors_f32, extract_log_mel_fbank_80,
    read_wav_mono_16k, read_wav_mono_resampled, sha256_hex, write_wav_mono_i16,
};
pub use background_tasks::{
    BackendDelegationConfig, DEFAULT_BACKEND_BASE_URL, DEFAULT_BACKEND_MODEL,
    DEFAULT_BACKEND_TIMEOUT_SECS, DELEGATE_ACP_TOOL_NAME, DelegateAcpTool, PendingAnnouncement,
};
pub use clause_audio::{
    CLAUSE_AUDIO_SOFT_MAX_TURN_FRAMES, ClauseAudioConfig, ClauseSplitPolicy,
    DEFAULT_CLAUSE_MAX_CHARS, DEFAULT_COMMA_PAUSE_MS, DEFAULT_ESCALATION_CLAUSE_MAX_CHARS,
    DEFAULT_ESCALATION_FIRST_CLAUSE_MAX_CHARS, DEFAULT_FILLER_CROSSFADE_MS,
    DEFAULT_FIRST_CLAUSE_MAX_CHARS, DEFAULT_SENTENCE_PAUSE_MS, MAX_INTER_CLAUSE_PAUSE_MS,
    SpeakMode, crossfade_pcm_transition, ends_with_prohibited_zh_boundary,
    ends_with_prohibited_zh_boundary_with_harness, find_clause_split_byte,
    find_clause_split_byte_with_harness, inter_clause_pause_samples_with_harness,
    should_cut_clause, should_cut_clause_for_harness, should_cut_clause_with_harness,
};
pub use error::{DuplexError, Result};
pub use eval_io::{
    ChunkDecisionKind, EpisodePrediction, EpisodeRecord, load_episodes_jsonl, percentile,
    transcribe_24k_batch_with_stock_lfm3,
};
pub use execution::{
    AcpConfig, AcpStreamConnection, AcpTransport, DEFAULT_ACP_TIMEOUT_SECS, ExecEventStream,
    ExecutionRuntime, ExecutionRuntimeBuilder, ExecutionRuntimeConfig, ExecutionRuntimeSnapshot,
    InMemoryAcpScriptAdapter, LlmToolCall, LlmTransport, LlmTurnRequest, LlmTurnResponse,
    ScriptedLlmAdapter,
};
pub use execution_harness::{
    BackchannelPolicy, BackendPolicy, ClauseAudioPolicy, ContextClassifierPolicy,
    ContextDirectives, DialoguePolicy, EXECUTION_HARNESS_SCHEMA_VERSION, ExecutionHarness,
    ExecutionHarnessError, ExecutionHarnessSnapshot, FillerPolicy, ModelEscalationPolicy,
    ToolRouterPolicy,
};
pub use harness_replay::{
    ClauseSplitReplayDiff, ContextReplayDiff, HARNESS_REPLAY_FORMAT, HARNESS_REPLAY_VERSION,
    HarnessIdentity, HarnessReplayOptions, HarnessReplayReport, HarnessReplaySummary,
    PronunciationClauseDiff, PronunciationReplayDiff, ReplayTurnRecord, ReplayViolation,
    ToolRouterReplayDiff, TurnReplayDiff, load_flywheel_turns_from_file,
    parse_flywheel_events_jsonl, replay_flywheel_path, replay_turns_with_harnesses,
    resolve_replay_events_path,
};
pub use live_history::{
    LiveHistoryEntry, LiveTextHistory, MAX_HISTORY_USER_TEXT_CHARS, NEAR_WINDOW_MAX_TOKENS,
    NEAR_WINDOW_MIN_ENTRIES, PLACEHOLDER_USER_TEXT, SESSION_SUMMARY_MAX_CHARS,
    SESSION_SUMMARY_MAX_TOKENS, SESSION_SUMMARY_TRIGGER_ENTRIES, SESSION_SUMMARY_TRIGGER_TOKENS,
    SessionSummaryJob, TokenCounter, estimate_entry_tokens_with, estimate_text_tokens,
    sanitize_history_user_text, truncate_session_summary,
};
pub use live_session::{
    ConversationContextSnapshot, DEFAULT_IDLE_LEAD_RESET_CHUNKS, DEFAULT_LISTEN_GUARDRAIL_CHUNKS,
    LiveIdleLeadAction, LiveIdleLeadTracker, LiveP1aChunkOutput, LiveP1aSession,
    LiveSessionRuntimeStats, LiveTurnAudioBuffer, LiveTurnController, LiveUserTranscript,
    P1aLiveState, PreSpeakRouteTrigger,
};
pub use macos_vpio::{
    AUVoiceIOOtherAudioDuckingConfiguration, AntiAliasingResampler, AudioObjectPropertyAddress,
    BoundedMediaRefRing, BoundedPlaybackRing, BoundedUplinkChunkRing,
    DEFAULT_VPIO_DEVICE_SAMPLE_RATE_HZ, DEFAULT_VPIO_PLAYBACK_BUFFER_MS,
    DEFAULT_VPIO_UPLINK_CAPACITY_CHUNKS, K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_DEFAULT,
    K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_MAX, K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_MID,
    K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_MIN,
    K_AU_VOICE_IO_PROPERTY_OTHER_AUDIO_DUCKING_CONFIGURATION, MacOsAecMode,
    MacOsCoreAudioVpioAdapter, MacOsVpioConfig, MacOsVpioInfo, VpioLoopbackDriver,
};
pub use model_escalation::{
    ConversationContext, EscalationRequest, EscalationStreamEvent, MODEL_ESCALATION_SYSTEM_PROMPT,
    MODEL_ESCALATION_SYSTEM_PROMPT_WITH_ACP, POST_BARGE_IN_CONTINUATION_DIRECTIVE,
    UserUtteranceSignals, build_escalation_chat_messages,
    build_escalation_chat_messages_with_context, build_escalation_chat_messages_with_harness,
    build_escalation_chat_messages_with_harness_and_acp, build_escalation_system_prompt,
    build_escalation_system_prompt_with_harness,
    build_escalation_system_prompt_with_harness_and_acp, classify_conversation_context,
    classify_conversation_context_with_harness, escalation_system_prompt,
};
pub use p1a_engine::P1aDuplexEngine;
pub use p1a_eval::{P1aEpisodeOutput, P1aEvalSummary, summarize_p1a_outputs};
pub use p1a_event_log::{InterfaceMismatchKind, InterfaceMismatchRecord, TimrBucket};
pub use p1a_gate::{
    DEFAULT_LIVE_BC_COOLDOWN_CHUNKS, DEFAULT_OFFLINE_BC_COOLDOWN_CHUNKS, MAX_BC_COOLDOWN_CHUNKS,
    P1aGateConfigV2, P1aGatesV2,
};
pub use p1a_prompt::{
    BACKCHANNEL_GAIN_DB, BACKCHANNEL_MAX_DURATION_MS, BACKCHANNEL_PHRASES, backchannel_gain_linear,
    postprocess_backchannel_pcm, postprocess_backchannel_pcm_with_harness,
};
pub use p1a_protocol::{
    AsyncTaskStatus, P1aClientControl, P1aHealthResponse, P1aServerMessage, ToolExecMode,
    ToolSideEffect,
};
pub use p1a_run_spec::{P1aBackend, P1aPrecision, P1aRunSpec};
pub use p1a_server::{
    DuplexRuntimeConfig, LiveNativeConfig, LiveNativeTransportConfig, P1aHostServices,
    P1aServerConfig, P1aServerMetadata, WebSocketServeConfig, WorkerSessionPort, live_native,
    run_live_native_session_with_transport, serve_p1a,
};
pub use p1a_stepper::{
    ChunkStageTimings, EncodedAudioChunk, ExternalStreamInput, FrontCheckpointOp, P1aCoreMode,
    P1aCoreStepper, P1aFrontModel, P1aGateScorer, SLOW_CHUNK_THRESHOLD_MS, SoftDuckState,
    SpeakAdvanceRequest, SpeakEndDisposition, SpeakEndKvAction, SpeakEndOutcome, SpeakTurnRequest,
};
pub use protocol::{
    AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_FRAMES_PER_CHUNK,
    AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK, CHUNK_MS, CODEBOOKS_PER_FRAME,
    DuplexContract, validate_audio_in_pcm, validate_audio_out_pcm,
};
pub use runtime::{
    FrontModelGuard, FrontModelPolicy, FrontModelSpec, validate_front_model,
    validate_front_model_spec, validate_front_model_spec_with_policy,
    validate_front_model_with_policy, validate_front_text_model,
    validate_front_text_model_with_policy,
};
pub use session_host::{
    AttachedSession, DuplexSessionHost, DuplexSessionHostHandle, HarnessReloadReport,
    HostHealthSnapshot, HostLifecycleState, HostReloadError, LiveNativeSessionReport,
    SessionAttachMeta,
};
pub use spoken_surface::{
    FillerAudioCache, FillerKind, PronunciationHit, PronunciationTable, SpokenClauseSplitter,
    THINKING_FILLER_PHRASES, TOOL_FILLER_PHRASES, ThinkingFillerBucket, normalize_for_spoken_tts,
    normalize_for_spoken_tts_with_harness, normalize_for_spoken_tts_with_table,
    sanitize_spoken_escalation_text_with_harness, trim_filler_tail_pcm,
    trim_filler_tail_pcm_with_harness,
};
pub use tool_router::{
    ToolCatalogEntry, ToolRouteDecision, ToolRouteRequest, ToolRoutingMode,
    classify_tool_router_interface_mismatch,
};
pub use tool_runtime::{
    AsyncToolExecutor, ForegroundToolTrigger, ParsedToolCall, SyncToolExecutor,
    ToolArgValidationError, ToolRegistry, ToolSpec, classify_tool_call_parse_error,
    validate_tool_call_arguments,
};
#[cfg(feature = "native")]
pub use transcriber::run_r2t2_sidecar_worker;
pub use transcriber::{
    DEFAULT_SIDECAR_ASR_TIMEOUT_MS, DEFAULT_SIDECAR_STARTUP_TIMEOUT, LegacyFrontModelAsrAdapter,
    MockSidecarOptions, ParallelR2t2AsrAdapter, R2T2_ASR_WORKER_THREAD_NAME, R2t2SidecarBackend,
    R2t2SidecarConfig, R2t2SidecarIsolation, R2t2SidecarStats, RecordedPcmPush,
    ScriptedTestTranscriberAdapter, ScriptedTurnBehavior, SubprocessR2t2AsrAdapter,
    TranscriptReadyEvent, TranscriptReceiver, TurnTranscriberPort,
    default_r2t2_sidecar_stream_config,
};
pub use turn_core::{
    ARTIFACT_FOLD_THRESHOLD_BYTES, ActionCap, ActiveHost, AnnouncementSpeak, ArtifactRef, CapKind,
    CapReceipt, CapStamp, ChunkObservation, ConfirmationOutcome, ContextPurpose, DuplexEvent,
    DuplexHost, ExecCommand, ExecEvent, ExecReject, ExecStart, ExecutionTier, ExternalStreamTicket,
    FillerPlay, FlywheelJsonlProjection, HarnessReload, HostHarnessSnapshot, HostState, IdleHost,
    InvariantAuditProjection, JobId, JobStartSpec, KvCompactionMeta, LedgerProjection,
    LedgerRecord, LedgerSeq, MAX_TIER1_SINGLE_TOOL_BUDGET_MS, MAX_TIER1_TOOL_ROUNDS,
    MAX_TIER1_TOTAL_TOOL_BUDGET_MS, MediaKind, MediaRef, MediaSlab, NoopPolicy, PermissionCommit,
    PermissionOrigin, PermissionScope, PromotionReason, ReplayTurnProjection, RouteContextAugment,
    RouteObservation, RunAsr, SessionAction, SessionFuture, SessionOutcome, SessionPort,
    SpeakCommit, StepAudio, StringCopyMode, SummaryCommit, TimrMetricsProjection,
    TimrMetricsSnapshot, ToolObservation, TranscriptSource, TransportEgress, TransportIngress,
    TurnCoreConfig, TurnDelta, TurnEffect, TurnEpoch, TurnEvent, TurnPolicyHook, TurnSnapshot,
    TurnStateCore, TurnTransitionEvent, fold_ledger, parse_flywheel_jsonl_to_records,
};
pub use vocos_sidecar::{
    DEFAULT_VOCOS_CHUNK_TIMEOUT, DEFAULT_VOCOS_SIDECAR_SCRIPT, DEFAULT_VOCOS_STARTUP_TIMEOUT,
    FailOpenWaveformAdapter, MockVocosWorkerOptions, SubprocessVocosV2Client,
    SubprocessVocosV2Stream, VocosSidecarConfig, VocosSidecarStats, run_mock_vocos_sidecar_worker,
};
pub use voice_mem_hook::{
    DEFAULT_MAX_ENTRIES_PER_HEMISPHERE, DEFAULT_VOICEMEM_MAX_TOTAL_CHARS, EntityFactEntry,
    HEMISPHERE_LEFT_ENTITY, HEMISPHERE_RIGHT_PERSONA, MAX_VOICEMEM_SNIPPET_CHARS,
    MAX_VOICEMEM_SNIPPETS, PersonaPreferenceEntry, RuntimePolicyHook, VOICEMEM_FILENAME,
    VOICEMEM_SCHEMA_VERSION, VoiceMemPolicyHook, VoiceMemRecall, VoiceMemRecallConfig,
    tokenize_bilingual,
};
