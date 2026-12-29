//! `lfm3-duplex`: 160 ms `P1aContinuous` full-duplex Chinese voice interaction runtime,
//! `lfm3-duplex-v1` protocol contract, and `omni-lfm3` `FrontModelGuard` boundary.
//!
//! Implements `docs/adr/0017-lfm3-duplex-time-sliced-architecture.md` and
//! `docs/adr/0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md` (including the
//! 2026-12-28 Path B amendment).

pub mod background_tasks;
mod clause_audio;
mod error;
mod eval_io;
mod http_codec;
mod live_mic;
mod live_session;
pub mod mcp_client;
pub mod model_escalation;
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
pub mod tool_router;
pub mod tool_runtime;

pub use background_tasks::{
    BackendDelegationConfig, BackgroundTaskHub, CANCEL_BACKGROUND_TASK_TOOL_NAME,
    CancelBackgroundTaskTool, DEFAULT_BACKEND_BASE_URL, DEFAULT_BACKEND_MODEL,
    DEFAULT_BACKEND_TIMEOUT_SECS, DEFAULT_SESSION_SUMMARY_FAILURE_COOLDOWN_SECS,
    DEFAULT_SESSION_SUMMARY_TIMEOUT_SECS, DELEGATE_BACKGROUND_TOOL_NAME, DelegateBackgroundTool,
    MAX_BACKEND_HISTORY_TURNS, MAX_CONCURRENT_BACKGROUND_TASKS, PROACTIVE_ANNOUNCEMENT_IDLE_MS,
    PendingAnnouncement, PendingAnnouncementQueue, SessionSummaryCoordinator,
    build_backend_chat_messages, build_conversation_chat_messages, build_session_summary_messages,
    call_capability_provider, call_session_summary_provider,
};
pub use clause_audio::{ClauseAudioConfig, SpeakMode};
pub use error::{DuplexError, Result};
pub use eval_io::{
    ChunkDecisionKind, EpisodePrediction, EpisodeRecord, load_episodes_jsonl, percentile,
    transcribe_24k_batch_with_stock_lfm3,
};
pub use live_mic::{
    DEFAULT_LISTEN_GUARDRAIL_CHUNKS, LiveHistoryEntry, LiveMicConditionerConfig, LiveTextHistory,
    MAX_HISTORY_USER_TEXT_CHARS, NEAR_WINDOW_MAX_TOKENS, NEAR_WINDOW_MIN_ENTRIES,
    PLACEHOLDER_USER_TEXT, SESSION_SUMMARY_MAX_CHARS, SESSION_SUMMARY_MAX_TOKENS,
    SESSION_SUMMARY_TRIGGER_ENTRIES, SESSION_SUMMARY_TRIGGER_TOKENS, SessionSummaryJob,
    TokenCounter, estimate_entry_tokens_with, estimate_text_tokens, sanitize_history_user_text,
    truncate_session_summary,
};
pub use live_session::{
    ConversationContextSnapshot, IDLE_ASR_MIN_SILENT_CHUNKS, LiveP1aChunkOutput, LiveP1aSession,
    LiveSessionRuntimeStats, LiveUserTranscript, P1aLiveState, PreSpeakRouteTrigger,
};
pub use mcp_client::{
    DEFAULT_MCP_RPC_TIMEOUT_SECS, MCP_PROTOCOL_VERSION, McpClientManager, McpConfig,
    McpDiscoveredTool, McpHttpClient, McpServerConfig, McpStdioClient, McpToolAnnotations,
    McpToolExecutor, McpTransportKind, classify_mcp_side_effect, coerce_mcp_arguments,
    extract_mcp_call_content, load_mcp_config, parse_mcp_config_str, parse_sse_jsonrpc_response,
};
pub use model_escalation::{
    DEFAULT_ESCALATION_FILLER_GRACE_MS, DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS,
    DEFAULT_ESCALATION_MAX_CHARS, DEFAULT_ESCALATION_MODEL, DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS,
    EscalationRequest, EscalationStreamEvent, EscalationStreamProvider,
    MAX_ESCALATION_HISTORY_TURNS, MODEL_ESCALATION_SYSTEM_PROMPT, MagpieSseEscalationProvider,
    ModelEscalationConfig, SpokenClauseSplitter, SseLineAction, build_escalation_chat_messages,
    parse_sse_data_line, sanitize_spoken_escalation_text,
};
pub use p1a_engine::{
    ASR_PCM_BUCKET_SECS, DEFAULT_ASR_MAX_TOKENS, INTERRUPTED_ASR_MAX_TOKENS, P1A_QA_SYSTEM_PROMPT,
    P1A_QA_TOOLS_SYSTEM_PROMPT, P1aDuplexEngine, P1aEpisodeOutput, P1aEvalSummary,
    summarize_p1a_outputs,
};
pub use p1a_gate::{P1aGateConfigV2, P1aGatesV2};
pub use p1a_protocol::{
    AsyncTaskStatus, P1aClientControl, P1aHealthResponse, P1aServerMessage, ToolExecMode,
    ToolSideEffect,
};
pub use p1a_run_spec::{P1aBackend, P1aPrecision, P1aRunSpec};
pub use p1a_server::{
    InMemoryP1aSessionPort, P1aServerConfig, P1aServerMetadata, P1aServerPush, P1aSessionFuture,
    P1aSessionPort, P1aToolRuntimeHandle, WorkerP1aSessionPort, serve_p1a, serve_p1a_async,
    serve_p1a_async_with_tools, serve_p1a_listener,
};
pub use p1a_stepper::{
    AsrTranscriptionOutput, CompactedHistoryPayload, ExternalSpeakCancellation, KvCompactionStats,
    KvRebuildMode, P1aCoreMode, P1aCoreStepper, P1aFrontModel, P1aGateScorer,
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
pub use tool_router::{
    DEFAULT_DECISION_BASE_URL, DEFAULT_DECISION_CONFIDENCE_THRESHOLD, DEFAULT_DECISION_MODEL,
    DEFAULT_DECISION_TIMEOUT_MS, ESCALATE_FOREGROUND_CHOICE, FRONT_DIRECT_CHOICE,
    REQUEST_TOOL_TRIGGER_NAME, StaticToolRouter, SystemOneToolRouter, ToolCatalogEntry,
    ToolRouteDecision, ToolRouteFuture, ToolRouteRequest, ToolRouter, ToolRouterConfig,
    ToolRoutingMode, UnifiedRouteTarget, build_system_one_request_body,
    compact_post_arbitrate_tool_defs, format_lfm3_tool_call_xml, format_recent_history_snippets,
    is_empty_or_punctuation_only, l2_norm_f32, parse_system_one_choice_response,
    request_tool_chat_template_def, tool_spec_requires_arguments,
};
pub use tool_runtime::{
    AsyncToolExecutor, CANCELLED_BARGE_IN_TOOL_RESPONSE, CANCELLED_REJECTED_TOOL_RESPONSE,
    CANCELLED_TIMEOUT_TOOL_RESPONSE, ConfirmResolution, FOREGROUND_TOOL_FILLER_GRACE_MS,
    FillerAudioCache, FillerKind, ForegroundToolTrigger, GateDecision, GetCurrentTimeTool,
    LFM3_TOOL_CALL_END_TOKEN_ID, LFM3_TOOL_CALL_START_TOKEN_ID, LFM3_TOOL_XML_SPECIAL_TOKEN_RANGE,
    MAX_FRONT_MODEL_TOOLS, MAX_TOOL_RESPONSE_CHARS, ParsedToolCall, PendingToolConfirmation,
    SideEffectGate, SyncToolExecutor, THINKING_FILLER_PHRASES, TOOL_FILLER_PHRASES, ToolExecutor,
    ToolFuture, ToolRegistry, ToolSpec, build_effective_text_only_suppress_ids,
    builtin_tool_matches_user_intent, format_local_time_concise, format_local_time_with_offset,
    normalize_for_spoken_tts, parse_lfm3_tool_call, trim_tool_response,
};
