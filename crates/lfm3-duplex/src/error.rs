//! Error types for the `lfm3-duplex` time-sliced full-duplex runtime.

use thiserror::Error;

/// Unified error type across the duplex protocol, compaction, delegation,
/// scheduling, and `omni-lfm3` front-model boundaries.
#[derive(Debug, Error)]
pub enum DuplexError {
    /// Contract, control-token, or chunk-schema validation failure.
    #[error("duplex protocol error: {0}")]
    Protocol(String),

    /// Front-model invariant violation (for example `loop_depth > 1` or an active `LoopAdapter`).
    #[error("front-model invariant error: {0}")]
    FrontModel(String),

    /// Progressive compaction configuration or chunk-ordering error.
    #[error("progressive compaction error: {0}")]
    Compaction(String),

    /// Asynchronous tool execution or backend delegation error.
    #[error("delegation error: {0}")]
    Delegation(String),

    /// Audio PCM framing, sample-rate, or speech synthesis error.
    #[error("duplex audio error: {0}")]
    Audio(String),

    /// Error propagated from `omni-lfm3` or `omni-r2t2`.
    #[error("omni runtime error: {0}")]
    Runtime(#[from] omni_r2t2::Error),

    /// JSON serialization or deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Convenience result alias for `lfm3-duplex`.
pub type Result<T> = std::result::Result<T, DuplexError>;
