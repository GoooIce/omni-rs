//! `lfm3-duplex`: Time-sliced 160 ms full-duplex Chinese interaction protocol,
//! progressive compaction, async delegation, and `omni-lfm3` front-model boundary.
//!
//! Implements Phase 0 of `docs/adr/0017-lfm3-duplex-time-sliced-architecture.md`.

pub mod clause_audio;
pub mod compaction;
pub mod delegation;
pub mod demo;
pub mod engine;
pub mod error;
pub mod eval_io;
pub mod http_codec;
pub mod live_mic;
pub mod live_session;
pub mod p1a_engine;
pub mod p1a_gate;
pub mod p1a_protocol;
pub mod p1a_run_spec;
pub mod p1a_server;
pub mod p1a_stepper;
pub mod protocol;
pub mod runtime;
pub mod session;

pub use clause_audio::{
    ClauseAudioConfig, ClausePlaybackQueue, DEFAULT_CLAUSE_MAX_CHARS,
    DEFAULT_FIRST_CLAUSE_MAX_CHARS, MAX_CLAUSE_MAX_CHARS, MIN_CLAUSE_MAX_CHARS,
    MIN_FIRST_CLAUSE_MAX_CHARS, P1A_OFFICIAL_AUDIO_TTS_SYSTEM_PROMPT, SpeakMode,
    apply_cosine_fade_in, apply_cosine_fade_out, count_visible_chars, inter_clause_pause_samples,
    should_cut_clause, split_text_into_clauses, stitch_clause_pcms, trim_leading_silence,
    trim_trailing_silence,
};
pub use compaction::{
    CompactedSegment, CompactionConfig, CompactionPlan, CompactionTriggerReason,
    ProgressiveCompaction,
};
pub use delegation::{
    DelegationHub, DelegationProvider, DelegationRequest, OpenAiChatChoice, OpenAiChatMessage,
    OpenAiChatRequest, OpenAiChatResponse, OpenAiChatRole, OpenAiStreamChoice, OpenAiStreamChunk,
    OpenAiStreamDelta, ScheduledDelivery, ScriptedChunkReply, StubDelegationProvider,
    StubToolExecutor, ToolExecutionRequest, ToolExecutor,
};
pub use demo::{
    ChunkRequest, ChunkResponse, DemoExternalPayloadInput, DemoPreset, DemoPresetSummary,
    DemoServerConfig, PresetScheduledEvent, ResetRequest, load_demo_presets, serve_demo,
};
pub use engine::{
    DEFAULT_DUPLEX_SYSTEM_PROMPT, DecisionBreakdown, DuplexEngineConfig, DuplexLayout,
    DuplexTokenIds, EvalLatencySummary, Lfm3DuplexEngine, LiveChunkOutput, LiveDuplexSession,
    LiveSessionStats, parse_background_actions, summarize_eval_predictions,
};
pub use error::{DuplexError, Result};
pub use eval_io::{
    ChunkDecisionKind, ChunkPrediction, EpisodeCompactedSegment, EpisodePrediction, EpisodeRecord,
    LatencyStats, REALTIME_BUDGET_MS, load_episodes_jsonl, percentile, summarize_latencies,
    transcribe_24k_batch_with_stock_lfm3, write_wav_ieee_f32,
};
pub use http_codec::{
    HttpHead, HttpRequest, MAX_HTTP_BODY_BYTES, MAX_HTTP_HEADER_BYTES, base64_decode,
    base64_encode, pcm_f32_to_i16_b64, pcm_f32_to_le_i16_bytes, pcm_i16_b64_to_f32,
    pcm_le_i16_bytes_to_f32, read_http_head, read_http_request, write_http_response,
    write_json_response,
};
pub use live_mic::{
    DEFAULT_IDLE_LEAD_RESET_CHUNKS, EchoCheckResult, LiveEchoGuard, LiveEchoGuardConfig,
    LiveIdleLeadAction, LiveIdleLeadTracker, LiveMicConditioner, LiveMicConditionerConfig,
    LiveTextHistory, LiveTurnAudioBuffer,
};
pub use p1a_engine::{
    EngineGateScorer, LIVE_PURE_IDLE_MAX_RMS_DB, LiveP1aChunkOutput, LiveP1aSession,
    LiveP1aStepHooks, LiveSessionRuntimeStats, LiveUserTranscript, METAL_MAX_PREFILL_TOKENS,
    OmniP1aFrontModel, P1A_QA_SYSTEM_PROMPT, P1A_TTS_BC_SYSTEM_PROMPT, P1aDuplexEngine,
    P1aEpisodeOutput, P1aEvalSummary, P1aLiveState, P1aTemplateIds, P1aTurnTtfa, is_live_pure_idle,
    metal_prefill_chunk_ranges, should_skip_clause_tts, summarize_p1a_outputs,
};
pub use p1a_gate::{
    ACOUSTIC_FEAT_DIM_V2, BARGE_EXTRA_DIM, BargeInGateV2, CausalAcousticStateV2,
    DuplexListenGateV2, P1aBargeStateMachine, P1aGateConfigV2, P1aGatesV2, P1aListenAction,
    P1aListenStateMachine,
};
pub use p1a_protocol::{P1aClientControl, P1aHealthResponse, P1aServerMessage};
pub use p1a_run_spec::{
    DEFAULT_P1A_AUDIO_REP_PENALTY, DEFAULT_P1A_AUDIO_REP_WINDOW, DEFAULT_P1A_AUDIO_TEMPERATURE,
    DEFAULT_P1A_MAX_LOOP_PASSES, DEFAULT_P1A_SEED, DEFAULT_P1A_TEXT_REP_PENALTY,
    MAX_P1A_AUDIO_REP_WINDOW, MAX_P1A_AUDIO_TEMPERATURE, MAX_P1A_REP_PENALTY,
    MIN_P1A_AUDIO_REP_WINDOW, MIN_P1A_AUDIO_TEMPERATURE, MIN_P1A_REP_PENALTY, P1aBackend,
    P1aPrecision, P1aRunSpec,
};
pub use p1a_server::{
    InMemoryP1aSessionPort, P1aServerConfig, P1aServerMetadata, P1aSessionPort,
    WorkerP1aSessionPort, WsMessage, read_ws_message, serve_p1a, serve_p1a_listener, sha1_digest,
    write_ws_binary, write_ws_close, write_ws_pong, write_ws_text, ws_accept_key,
};
pub use p1a_stepper::{
    BARGE_RING_CAPACITY, BackchannelClipRef, BargeInFilterDecision, DirectProbGateScorer,
    InMemoryAudioEmbed, InMemoryBackchannelClip, InMemoryP1aFrontModel, ListeningPreAction,
    OfflineP1aHooks, P1aCoreMode, P1aCoreStepper, P1aFrontModel, P1aGateScorer, P1aStepHooks,
    P1aStepOutput, ScriptedChunkSignal, ScriptedSpeakStep, ScriptedUtterance, SpeakStepResult,
    TurnEndKvAction,
};
pub use protocol::{
    AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_IN_TOKENS_PER_CHUNK,
    AUDIO_OUT_FRAMES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK, AudioOutput,
    BackgroundAction, CHUNK_MS, CODEBOOKS_PER_FRAME, DEFAULT_CODEBOOK_SIZE,
    DEFAULT_RETENTION_WINDOW_CHUNKS, DuplexChunk, DuplexContract, DuplexControlTokens,
    ExternalPayload, FORMAT_NAME, FORMAT_VERSION, FRONT_MODEL_LOOP_DEPTH, InputSlot, OutputSlot,
    PayloadSource, PayloadStatus, SpeechFrame, validate_audio_in_pcm, validate_audio_out_pcm,
};
pub use runtime::{
    AudioChunkFeatures, CodecAudioSynthesizer, DuplexAudioFrontend, FrontModelGuard,
    FrontModelPolicy, FrontModelSpec, synthesize_audio_output, synthesize_silence_pcm,
    validate_front_model, validate_front_model_spec, validate_front_model_spec_with_policy,
    validate_front_model_with_policy, validate_front_text_model,
    validate_front_text_model_with_policy,
};
pub use session::{
    ChunkReport, ChunkTraceEntry, DemoScenario, DuplexSession, FrontModelStepInput,
    FrontModelStepper, IncomingChunkInput, MockSpeechSynthesizer, ScenarioSummary,
    SessionTelemetry, SpeechSynthesizer, run_demo_scenario,
};
