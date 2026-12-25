//! Cross-language `lfm3-duplex-v1` 160 ms `DuplexChunk` protocol contract.
//!
//! Aligns with `docs/adr/0017-lfm3-duplex-time-sliced-architecture.md`:
//! - Native 12.5 Hz causal audio input (`AudioEncoderStream`, 80 ms/token -> 2 tokens/chunk)
//!   and 12.5 Hz speech codec output (`LiquidCodec`, 80 ms/frame -> 2 frames/chunk).
//! - Text replaces video on both sides: incoming speech + ad-hoc user text + reserved
//!   periodic context slot + async `partial`/`final` external payloads; outgoing speech
//!   (or single silence control token skipping `DepthDecoder`) + synchronized spoken text
//!   + background tool/delegation actions.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{DuplexError, Result};

/// Canonical cross-language contract identifier shared with Python Phase 1 tooling.
pub const FORMAT_NAME: &str = "lfm3-duplex-v1";
/// Canonical schema version for `lfm3-duplex-v1`.
pub const FORMAT_VERSION: u32 = 1;

/// Fixed duration of one `DuplexChunk` in milliseconds (6.25 Hz chunk grid).
pub const CHUNK_MS: u32 = 160;
/// Native causal audio input sample rate (16 kHz mono PCM).
pub const AUDIO_IN_SAMPLE_RATE: u32 = 16_000;
/// Exact number of 16 kHz mono PCM samples per 160 ms chunk (`16_000 * 160 / 1000`).
pub const AUDIO_IN_SAMPLES_PER_CHUNK: usize = 2_560;
/// Exact number of 12.5 Hz `AudioEncoderStream` tokens per 160 ms chunk.
pub const AUDIO_IN_TOKENS_PER_CHUNK: usize = 2;

/// Native `LiquidCodec` speech output sample rate (24 kHz mono PCM).
pub const AUDIO_OUT_SAMPLE_RATE: u32 = 24_000;
/// Exact number of 24 kHz mono PCM samples per 160 ms chunk (`24_000 * 160 / 1000`).
pub const AUDIO_OUT_SAMPLES_PER_CHUNK: usize = 3_840;
/// Exact number of 12.5 Hz `LiquidCodec` frames per 160 ms chunk.
pub const AUDIO_OUT_FRAMES_PER_CHUNK: usize = 2;
/// Number of codebooks per `LiquidCodec` frame (`DepthDecoder` width).
pub const CODEBOOKS_PER_FRAME: usize = 12;
/// Default valid content-code cardinality per codebook (`LiquidCodec` FSQ levels).
pub const DEFAULT_CODEBOOK_SIZE: u32 = 2_048;

/// Required single-pass loop depth for the real-time `FrontModel` (`T = 1`).
pub const FRONT_MODEL_LOOP_DEPTH: usize = 1;
/// Default active retention window for `ProgressiveCompaction` (4 minutes = 1,500 chunks).
pub const DEFAULT_RETENTION_WINDOW_CHUNKS: usize = 1_500;
/// Minimum recommended active retention window (3 minutes = 1,125 chunks).
pub const MIN_RETENTION_WINDOW_CHUNKS: usize = 1_125;
/// Maximum recommended active retention window (5 minutes = 1,875 chunks).
pub const MAX_RETENTION_WINDOW_CHUNKS: usize = 1_875;

/// Canonical control token grammar shared between Rust runtime and Python training scripts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplexControlTokens {
    pub chunk_start: String,
    pub chunk_end: String,
    pub input_start: String,
    pub output_start: String,
    pub audio_in_placeholder: String,
    pub user_text_start: String,
    pub context_text_start: String,
    pub external_partial_start: String,
    pub external_final_start: String,
    pub silent_output: String,
    pub speech_start: String,
    pub background_action_start: String,
    pub compacted_summary_start: String,
}

impl Default for DuplexControlTokens {
    fn default() -> Self {
        Self {
            chunk_start: "<|duplex_chunk_start|>".into(),
            chunk_end: "<|duplex_chunk_end|>".into(),
            input_start: "<|duplex_in|>".into(),
            output_start: "<|duplex_out|>".into(),
            audio_in_placeholder: "<|duplex_audio_in|>".into(),
            user_text_start: "<|duplex_user_text|>".into(),
            context_text_start: "<|duplex_context|>".into(),
            external_partial_start: "<|duplex_ext_partial|>".into(),
            external_final_start: "<|duplex_ext_final|>".into(),
            silent_output: "<|duplex_silent|>".into(),
            speech_start: "<|duplex_speech|>".into(),
            background_action_start: "<|duplex_bg_action|>".into(),
            compacted_summary_start: "<|duplex_compacted|>".into(),
        }
    }
}

impl DuplexControlTokens {
    /// Returns every control token in canonical order.
    pub fn all_tokens(&self) -> [&str; 13] {
        [
            &self.chunk_start,
            &self.chunk_end,
            &self.input_start,
            &self.output_start,
            &self.audio_in_placeholder,
            &self.user_text_start,
            &self.context_text_start,
            &self.external_partial_start,
            &self.external_final_start,
            &self.silent_output,
            &self.speech_start,
            &self.background_action_start,
            &self.compacted_summary_start,
        ]
    }

    /// Validates that all control tokens are non-empty, trimmed, and mutually distinct.
    pub fn validate(&self) -> Result<()> {
        let mut seen = HashSet::with_capacity(13);
        for token in self.all_tokens() {
            if token.is_empty() || token.trim() != token {
                return Err(DuplexError::Protocol(format!(
                    "control token {token:?} must be non-empty with no surrounding whitespace"
                )));
            }
            if !seen.insert(token) {
                return Err(DuplexError::Protocol(format!(
                    "duplicate duplex control token {token:?}"
                )));
            }
        }
        Ok(())
    }
}

/// Versioned cross-language contract serialized to JSON for Phase 1 Python alignment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplexContract {
    pub format: String,
    pub version: u32,
    pub chunk_ms: u32,
    pub audio_in_sample_rate: u32,
    pub audio_in_samples_per_chunk: usize,
    pub audio_in_tokens_per_chunk: usize,
    pub audio_out_sample_rate: u32,
    pub audio_out_samples_per_chunk: usize,
    pub audio_out_frames_per_chunk: usize,
    pub codebooks_per_frame: usize,
    pub codebook_size: u32,
    pub front_model_loop_depth: usize,
    pub allow_loop_adapter: bool,
    pub default_retention_window_chunks: usize,
    pub control_tokens: DuplexControlTokens,
}

impl Default for DuplexContract {
    fn default() -> Self {
        Self::canonical()
    }
}

impl DuplexContract {
    /// Returns the locked ADR-0017 `lfm3-duplex-v1` contract.
    pub fn canonical() -> Self {
        Self {
            format: FORMAT_NAME.into(),
            version: FORMAT_VERSION,
            chunk_ms: CHUNK_MS,
            audio_in_sample_rate: AUDIO_IN_SAMPLE_RATE,
            audio_in_samples_per_chunk: AUDIO_IN_SAMPLES_PER_CHUNK,
            audio_in_tokens_per_chunk: AUDIO_IN_TOKENS_PER_CHUNK,
            audio_out_sample_rate: AUDIO_OUT_SAMPLE_RATE,
            audio_out_samples_per_chunk: AUDIO_OUT_SAMPLES_PER_CHUNK,
            audio_out_frames_per_chunk: AUDIO_OUT_FRAMES_PER_CHUNK,
            codebooks_per_frame: CODEBOOKS_PER_FRAME,
            codebook_size: DEFAULT_CODEBOOK_SIZE,
            front_model_loop_depth: FRONT_MODEL_LOOP_DEPTH,
            allow_loop_adapter: false,
            default_retention_window_chunks: DEFAULT_RETENTION_WINDOW_CHUNKS,
            control_tokens: DuplexControlTokens::default(),
        }
    }

    /// Validates all locked 12.5 Hz grid invariants, front-model `T=1` constraint, and tokens.
    pub fn validate(&self) -> Result<()> {
        if self.format != FORMAT_NAME || self.version != FORMAT_VERSION {
            return Err(DuplexError::Protocol(format!(
                "unsupported duplex contract format={:?} version={}; expected {FORMAT_NAME} v{FORMAT_VERSION}",
                self.format, self.version
            )));
        }
        if self.chunk_ms != CHUNK_MS {
            return Err(DuplexError::Protocol(format!(
                "chunk_ms must be {CHUNK_MS}, got {}",
                self.chunk_ms
            )));
        }
        if self.audio_in_sample_rate != AUDIO_IN_SAMPLE_RATE
            || self.audio_in_samples_per_chunk != AUDIO_IN_SAMPLES_PER_CHUNK
            || self.audio_in_tokens_per_chunk != AUDIO_IN_TOKENS_PER_CHUNK
        {
            return Err(DuplexError::Protocol(format!(
                "audio_in grid mismatch: expected {AUDIO_IN_SAMPLE_RATE} Hz / {AUDIO_IN_SAMPLES_PER_CHUNK} samples / {AUDIO_IN_TOKENS_PER_CHUNK} tokens"
            )));
        }
        if self.audio_out_sample_rate != AUDIO_OUT_SAMPLE_RATE
            || self.audio_out_samples_per_chunk != AUDIO_OUT_SAMPLES_PER_CHUNK
            || self.audio_out_frames_per_chunk != AUDIO_OUT_FRAMES_PER_CHUNK
        {
            return Err(DuplexError::Protocol(format!(
                "audio_out grid mismatch: expected {AUDIO_OUT_SAMPLE_RATE} Hz / {AUDIO_OUT_SAMPLES_PER_CHUNK} samples / {AUDIO_OUT_FRAMES_PER_CHUNK} frames"
            )));
        }
        if self.codebooks_per_frame != CODEBOOKS_PER_FRAME {
            return Err(DuplexError::Protocol(format!(
                "codebooks_per_frame must be {CODEBOOKS_PER_FRAME}, got {}",
                self.codebooks_per_frame
            )));
        }
        if self.codebook_size == 0 {
            return Err(DuplexError::Protocol(
                "codebook_size must be greater than zero".into(),
            ));
        }
        if self.front_model_loop_depth != FRONT_MODEL_LOOP_DEPTH || self.allow_loop_adapter {
            return Err(DuplexError::FrontModel(format!(
                "ADR-0017 requires single-pass front_model_loop_depth=1 and allow_loop_adapter=false, got depth={} allow_loop_adapter={}",
                self.front_model_loop_depth, self.allow_loop_adapter
            )));
        }
        if self.default_retention_window_chunks == 0 {
            return Err(DuplexError::Protocol(
                "default_retention_window_chunks must be greater than zero".into(),
            ));
        }
        self.control_tokens.validate()?;
        Ok(())
    }

    /// Serializes a validated contract to canonical pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserializes and validates a contract from JSON.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let contract: Self = serde_json::from_str(json)?;
        contract.validate()?;
        Ok(contract)
    }
}

/// Validates one incoming 160 ms chunk of 16 kHz mono PCM samples.
pub fn validate_audio_in_pcm(samples: &[f32]) -> Result<()> {
    if samples.len() != AUDIO_IN_SAMPLES_PER_CHUNK {
        return Err(DuplexError::Audio(format!(
            "incoming 16 kHz PCM chunk must have exactly {AUDIO_IN_SAMPLES_PER_CHUNK} samples (160 ms), got {}",
            samples.len()
        )));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(DuplexError::Audio(
            "incoming 16 kHz PCM chunk contains NaN or infinity".into(),
        ));
    }
    Ok(())
}

/// Validates one outgoing 160 ms chunk of 24 kHz mono PCM samples.
pub fn validate_audio_out_pcm(samples: &[f32]) -> Result<()> {
    if samples.len() != AUDIO_OUT_SAMPLES_PER_CHUNK {
        return Err(DuplexError::Audio(format!(
            "outgoing 24 kHz PCM chunk must have exactly {AUDIO_OUT_SAMPLES_PER_CHUNK} samples (160 ms), got {}",
            samples.len()
        )));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(DuplexError::Audio(
            "outgoing 24 kHz PCM chunk contains NaN or infinity".into(),
        ));
    }
    Ok(())
}

/// One 80 ms (12.5 Hz) `LiquidCodec` frame consisting of 12 codebook indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechFrame {
    pub codes: [u32; CODEBOOKS_PER_FRAME],
}

impl SpeechFrame {
    /// Creates a frame from 12 codebook indices.
    pub const fn new(codes: [u32; CODEBOOKS_PER_FRAME]) -> Self {
        Self { codes }
    }

    /// Creates a deterministic synthetic frame for offline simulation and testing.
    pub const fn synthetic(seed: u32, codebook_size: u32) -> Self {
        let bound = if codebook_size == 0 { 1 } else { codebook_size };
        let mut codes = [0u32; CODEBOOKS_PER_FRAME];
        let mut idx = 0;
        while idx < CODEBOOKS_PER_FRAME {
            codes[idx] = (seed.wrapping_mul(31).wrapping_add(idx as u32 * 17)) % bound;
            idx += 1;
        }
        Self { codes }
    }

    /// Checks that every codebook entry lies strictly within `0..codebook_size`.
    pub fn validate(&self, codebook_size: u32) -> Result<()> {
        if codebook_size == 0 {
            return Err(DuplexError::Protocol(
                "codebook_size must be greater than zero".into(),
            ));
        }
        for (book, &code) in self.codes.iter().enumerate() {
            if code >= codebook_size {
                return Err(DuplexError::Protocol(format!(
                    "speech frame codebook {book} value {code} exceeds codebook_size {codebook_size}"
                )));
            }
        }
        Ok(())
    }
}

/// Streaming delivery status for async tool and backend-delegation payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PayloadStatus {
    Partial,
    Final,
}

/// Origin of an asynchronous payload injected into a subsequent chunk's `InputSlot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PayloadSource {
    Tool,
    BackendDelegation,
}

/// Asynchronous external result arriving into a chunk's `InputSlot`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExternalPayload {
    pub task_id: String,
    pub source: PayloadSource,
    pub status: PayloadStatus,
    pub sequence: u64,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured: Option<Value>,
}

impl ExternalPayload {
    /// Validates task identifier and non-empty payload content.
    pub fn validate(&self) -> Result<()> {
        if self.task_id.trim().is_empty() {
            return Err(DuplexError::Protocol(
                "external payload task_id must be non-empty".into(),
            ));
        }
        if self.content.trim().is_empty() && self.structured.is_none() {
            return Err(DuplexError::Protocol(format!(
                "external payload for task {:?} must provide non-empty content or structured JSON",
                self.task_id
            )));
        }
        Ok(())
    }

    pub(crate) fn estimated_tokens(&self) -> usize {
        let text_tokens = estimate_text_tokens(&self.content);
        let json_tokens = self
            .structured
            .as_ref()
            .map_or(0, |value| estimate_text_tokens(&value.to_string()));
        2 + text_tokens + json_tokens
    }
}

/// Input side of one 160 ms `DuplexChunk`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputSlot {
    /// Fixed 2 causal `audio_in` token IDs / slot indices from the 12.5 Hz frontend.
    pub audio_in_tokens: [u32; AUDIO_IN_TOKENS_PER_CHUNK],
    /// Optional ad-hoc user text event inserted without breaking the audio grid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_text: Option<String>,
    /// Reserved periodic context-text injection slot (replaces camera video channel).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_text: Option<String>,
    /// Arriving asynchronous `partial` / `final` tool and backend delegation payloads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external_payloads: Vec<ExternalPayload>,
}

impl InputSlot {
    /// Creates an audio-only `InputSlot` for a chunk with no text or external arrivals.
    pub fn audio_only(audio_in_tokens: [u32; AUDIO_IN_TOKENS_PER_CHUNK]) -> Self {
        Self {
            audio_in_tokens,
            user_text: None,
            context_text: None,
            external_payloads: Vec::new(),
        }
    }

    /// Validates all optional text fields and arriving external payloads.
    pub fn validate(&self) -> Result<()> {
        if let Some(text) = &self.user_text
            && text.trim().is_empty()
        {
            return Err(DuplexError::Protocol(
                "InputSlot.user_text must not be empty whitespace when present".into(),
            ));
        }
        if let Some(context) = &self.context_text
            && context.trim().is_empty()
        {
            return Err(DuplexError::Protocol(
                "InputSlot.context_text must not be empty whitespace when present".into(),
            ));
        }
        for payload in &self.external_payloads {
            payload.validate()?;
        }
        Ok(())
    }

    /// Conservative token estimate used by `ProgressiveCompaction` budget tracking.
    pub fn estimated_tokens(&self) -> usize {
        let mut total = AUDIO_IN_TOKENS_PER_CHUNK + 1;
        if let Some(text) = &self.user_text {
            total += 1 + estimate_text_tokens(text);
        }
        if let Some(context) = &self.context_text {
            total += 1 + estimate_text_tokens(context);
        }
        for payload in &self.external_payloads {
            total += payload.estimated_tokens();
        }
        total
    }
}

/// Speech output decision for one 160 ms `DuplexChunk`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AudioOutput {
    /// Emits one dedicated silence control token and skips `DepthDecoder` completely.
    Silent,
    /// Emits 2 frames of 12-codebook `LiquidCodec` speech tokens (160 ms at 12.5 Hz).
    Spoken {
        frames: [SpeechFrame; AUDIO_OUT_FRAMES_PER_CHUNK],
    },
}

impl AudioOutput {
    /// Returns `true` when this chunk skips `DepthDecoder` and synthesizes local silence.
    pub fn is_silent(&self) -> bool {
        matches!(self, Self::Silent)
    }

    /// Returns the 2 `SpeechFrame`s when spoken, or `None` when silent.
    pub fn frames(&self) -> Option<&[SpeechFrame; AUDIO_OUT_FRAMES_PER_CHUNK]> {
        match self {
            Self::Silent => None,
            Self::Spoken { frames } => Some(frames),
        }
    }

    /// Validates speech frame codebook bounds when spoken.
    pub fn validate(&self, codebook_size: u32) -> Result<()> {
        if let Self::Spoken { frames } = self {
            for frame in frames {
                frame.validate(codebook_size)?;
            }
        }
        Ok(())
    }
}

/// Asynchronous background work emitted by the `FrontModel` without pausing speech.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BackgroundAction {
    ToolCall {
        task_id: String,
        tool_name: String,
        arguments: Value,
    },
    BackendDelegation {
        task_id: String,
        instruction: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        context_summary: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_hint: Option<String>,
        #[serde(default)]
        stream_partial: bool,
    },
}

impl BackgroundAction {
    /// Returns the task correlation identifier.
    pub fn task_id(&self) -> &str {
        match self {
            Self::ToolCall { task_id, .. } | Self::BackendDelegation { task_id, .. } => task_id,
        }
    }

    /// Validates required identifiers and payloads.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::ToolCall {
                task_id, tool_name, ..
            } => {
                if task_id.trim().is_empty() {
                    return Err(DuplexError::Protocol(
                        "ToolCall.task_id must be non-empty".into(),
                    ));
                }
                if tool_name.trim().is_empty() {
                    return Err(DuplexError::Protocol(format!(
                        "ToolCall.tool_name for task {task_id:?} must be non-empty"
                    )));
                }
            }
            Self::BackendDelegation {
                task_id,
                instruction,
                ..
            } => {
                if task_id.trim().is_empty() {
                    return Err(DuplexError::Protocol(
                        "BackendDelegation.task_id must be non-empty".into(),
                    ));
                }
                if instruction.trim().is_empty() {
                    return Err(DuplexError::Protocol(format!(
                        "BackendDelegation.instruction for task {task_id:?} must be non-empty"
                    )));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn estimated_tokens(&self) -> usize {
        match self {
            Self::ToolCall {
                tool_name,
                arguments,
                ..
            } => 3 + estimate_text_tokens(tool_name) + estimate_text_tokens(&arguments.to_string()),
            Self::BackendDelegation {
                instruction,
                context_summary,
                ..
            } => {
                3 + estimate_text_tokens(instruction)
                    + context_summary.as_deref().map_or(0, estimate_text_tokens)
            }
        }
    }

    /// Compact one-line summary used when folding old chunks into `CompactedSegment`s.
    pub fn compact_summary(&self) -> String {
        match self {
            Self::ToolCall {
                task_id, tool_name, ..
            } => format!("tool[{task_id}]: {tool_name}"),
            Self::BackendDelegation {
                task_id,
                instruction,
                ..
            } => format!("delegate[{task_id}]: {}", instruction.trim()),
        }
    }
}

/// Output side of one 160 ms `DuplexChunk`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputSlot {
    pub audio: AudioOutput,
    /// Single-track spoken text synchronized with `AudioOutput::Spoken`.
    /// Must be empty when `audio` is `AudioOutput::Silent`.
    #[serde(default)]
    pub spoken_text: String,
    /// Non-blocking tool calls and `BackendDelegation` requests emitted in this chunk.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub background_actions: Vec<BackgroundAction>,
}

impl OutputSlot {
    /// Constructs a silent listening/thinking output slot with no background work.
    pub fn silent() -> Self {
        Self {
            audio: AudioOutput::Silent,
            spoken_text: String::new(),
            background_actions: Vec::new(),
        }
    }

    /// Constructs a silent output slot that still triggers background tool/delegation actions.
    pub fn silent_with_actions(background_actions: Vec<BackgroundAction>) -> Self {
        Self {
            audio: AudioOutput::Silent,
            spoken_text: String::new(),
            background_actions,
        }
    }

    /// Constructs a spoken output slot with 2 speech frames and synchronized spoken text.
    pub fn spoken(
        frames: [SpeechFrame; AUDIO_OUT_FRAMES_PER_CHUNK],
        spoken_text: impl Into<String>,
    ) -> Self {
        Self {
            audio: AudioOutput::Spoken { frames },
            spoken_text: spoken_text.into(),
            background_actions: Vec::new(),
        }
    }

    /// Validates audio/text synchronization, codebook bounds, and background actions.
    pub fn validate(&self, codebook_size: u32) -> Result<()> {
        self.audio.validate(codebook_size)?;
        if self.audio.is_silent() && !self.spoken_text.trim().is_empty() {
            return Err(DuplexError::Protocol(
                "OutputSlot.spoken_text must be empty when AudioOutput::Silent skips DepthDecoder"
                    .into(),
            ));
        }
        for action in &self.background_actions {
            action.validate()?;
        }
        Ok(())
    }

    /// Conservative token estimate used by `ProgressiveCompaction` budget tracking.
    pub fn estimated_tokens(&self) -> usize {
        let audio_tokens = match self.audio {
            AudioOutput::Silent => 1,
            AudioOutput::Spoken { .. } => 1 + AUDIO_OUT_FRAMES_PER_CHUNK,
        };
        let text_tokens = estimate_text_tokens(&self.spoken_text);
        let action_tokens: usize = self
            .background_actions
            .iter()
            .map(BackgroundAction::estimated_tokens)
            .sum();
        1 + audio_tokens + text_tokens + action_tokens
    }
}

/// Complete record of one 160 ms full-duplex time slice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplexChunk {
    pub chunk_index: u64,
    pub timestamp_ms: u64,
    pub input: InputSlot,
    pub output: OutputSlot,
}

impl DuplexChunk {
    /// Creates a chunk whose `timestamp_ms` is locked to `chunk_index * CHUNK_MS`.
    pub fn new(chunk_index: u64, input: InputSlot, output: OutputSlot) -> Self {
        Self {
            chunk_index,
            timestamp_ms: chunk_index.saturating_mul(u64::from(CHUNK_MS)),
            input,
            output,
        }
    }

    /// Validates timestamp alignment and both input/output slots against `contract`.
    pub fn validate(&self, contract: &DuplexContract) -> Result<()> {
        contract.validate()?;
        let expected_ts = self
            .chunk_index
            .checked_mul(u64::from(contract.chunk_ms))
            .ok_or_else(|| DuplexError::Protocol("chunk timestamp overflow".into()))?;
        if self.timestamp_ms != expected_ts {
            return Err(DuplexError::Protocol(format!(
                "chunk {} has timestamp_ms={}, expected {expected_ts}",
                self.chunk_index, self.timestamp_ms
            )));
        }
        self.input.validate()?;
        self.output.validate(contract.codebook_size)?;
        Ok(())
    }

    /// Conservative total token estimate for this chunk inside the active context window.
    pub fn estimated_tokens(&self) -> usize {
        2 + self.input.estimated_tokens() + self.output.estimated_tokens()
    }

    /// Renders this chunk into the canonical control-token text sequence for inspection
    /// and Python Phase 1 corpus alignment.
    pub fn render_control_sequence(&self, tokens: &DuplexControlTokens) -> String {
        let mut out = String::new();
        out.push_str(&tokens.chunk_start);
        out.push_str(&tokens.input_start);
        for _ in 0..AUDIO_IN_TOKENS_PER_CHUNK {
            out.push_str(&tokens.audio_in_placeholder);
        }
        if let Some(text) = &self.input.user_text {
            out.push_str(&tokens.user_text_start);
            out.push_str(text);
        }
        if let Some(context) = &self.input.context_text {
            out.push_str(&tokens.context_text_start);
            out.push_str(context);
        }
        for payload in &self.input.external_payloads {
            match payload.status {
                PayloadStatus::Partial => out.push_str(&tokens.external_partial_start),
                PayloadStatus::Final => out.push_str(&tokens.external_final_start),
            }
            out.push_str(&format!("[{}] {}", payload.task_id, payload.content));
        }
        out.push_str(&tokens.output_start);
        match self.output.audio {
            AudioOutput::Silent => out.push_str(&tokens.silent_output),
            AudioOutput::Spoken { .. } => {
                out.push_str(&tokens.speech_start);
                out.push_str(&self.output.spoken_text);
            }
        }
        for action in &self.output.background_actions {
            out.push_str(&tokens.background_action_start);
            out.push_str(&action.compact_summary());
        }
        out.push_str(&tokens.chunk_end);
        out
    }
}

/// Estimates token count for Chinese/mixed text without requiring a loaded tokenizer.
pub(crate) fn estimate_text_tokens(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let mut cjk_chars = 0usize;
    let mut other_chars = 0usize;
    for ch in trimmed.chars() {
        if ('\u{4E00}'..='\u{9FFF}').contains(&ch)
            || ('\u{3400}'..='\u{4DBF}').contains(&ch)
            || ('\u{3000}'..='\u{303F}').contains(&ch)
            || ('\u{FF00}'..='\u{FFEF}').contains(&ch)
        {
            cjk_chars += 1;
        } else if !ch.is_whitespace() {
            other_chars += 1;
        }
    }
    cjk_chars + other_chars.div_ceil(4)
}
