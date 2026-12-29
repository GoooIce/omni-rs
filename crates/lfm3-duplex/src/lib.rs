//! `lfm3-duplex`: 160 ms `P1aContinuous` full-duplex Chinese voice interaction runtime,
//! `lfm3-duplex-v1` protocol contract, and `omni-lfm3` `FrontModelGuard` boundary.
//!
//! Implements `docs/adr/0017-lfm3-duplex-time-sliced-architecture.md` and
//! `docs/adr/0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md` (including the
//! 2026-12-28 Path B amendment).

mod background_tasks;
mod clause_audio;
mod error;
mod eval_io;
mod http_codec;
mod live_mic;
mod live_session;
mod mcp_client;
mod model_escalation;
mod outbound_http;
mod p1a_engine;
mod p1a_event_log;
mod p1a_gate;
mod p1a_protocol;
mod p1a_run_spec;
mod p1a_server;
pub mod p1a_stepper;
mod p1a_transport;
mod p1a_turn_orchestrator;
pub mod protocol;
mod runtime;
mod tool_router;
mod tool_runtime;

pub use background_tasks::{
    BackendDelegationConfig, DEFAULT_BACKEND_BASE_URL, DEFAULT_BACKEND_MODEL,
    DEFAULT_BACKEND_TIMEOUT_SECS,
};
pub use clause_audio::{ClauseAudioConfig, SpeakMode};
pub use error::{DuplexError, Result};
pub use eval_io::{
    ChunkDecisionKind, EpisodePrediction, EpisodeRecord, load_episodes_jsonl, percentile,
    transcribe_24k_batch_with_stock_lfm3,
};
pub use live_mic::{LiveHistoryEntry, LiveMicConditionerConfig};
pub use live_session::{
    ConversationContextSnapshot, LiveP1aChunkOutput, LiveSessionRuntimeStats, LiveUserTranscript,
    P1aLiveState,
};
pub use p1a_engine::{P1aDuplexEngine, P1aEpisodeOutput, P1aEvalSummary, summarize_p1a_outputs};
pub use p1a_gate::{P1aGateConfigV2, P1aGatesV2};
pub use p1a_protocol::{
    AsyncTaskStatus, P1aClientControl, P1aHealthResponse, P1aServerMessage, ToolExecMode,
    ToolSideEffect,
};
pub use p1a_run_spec::{P1aBackend, P1aPrecision, P1aRunSpec};
pub use p1a_server::{
    P1aServerConfig, P1aSessionFuture, P1aSessionPort, WorkerP1aSessionPort, serve_p1a,
};
pub use p1a_stepper::{P1aCoreMode, P1aCoreStepper, P1aFrontModel, P1aGateScorer};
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
