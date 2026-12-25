//! Real compiled `omni-lfm3` 160 ms full-duplex inference engine (`v6_onset_only` / `v4_compact` / `v3`).
//!
//! Runs chunk-by-chunk KV-cached `LFM3-Omni-2B` inference on Metal (or CPU) with:
//! - `FrontModelGuard` policy enforcement (`SinglePassOnly` by default, opt-in `ExperimentalLoop`),
//! - 80 ms silence priming on `AudioFeatureStream` + `AudioEncoderStream` so every 160 ms chunk emits
//!   exactly 2 causal audio tokens,
//! - exact native orthogonal control-token mapping matching `experiments/lfm3_duplex/train_zh_duplex.py`,
//! - 3-way `{silent, speech_text, speech_cont}` decisions using minimal GPU-to-CPU logit readbacks,
//! - `v6_onset_only` span-onset `<|audio_start|>` vs mid-span `<|mixed_end|>` boundary handling,
//! - 2-frame `DepthDecoder` sampling on spoken chunks and strictly 0 `DepthDecoder` calls on silent chunks,
//! - utterance-segmented 24 kHz `LiquidCodec` decoding with 3,840 zero samples per silent chunk.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::atomic::AtomicBool,
    time::Instant,
};

use burn::tensor::{Device, Int, Tensor, TensorData};
use omni_lfm3::{
    Precision, audio::AudioFeatureStream, audio_encoder::AudioEncoderStream, chat::Tokenizer,
    codec::CodecStream, media_io::decode_wav, model::OmniModel, sampling::AudioSampling,
    text::TextCache,
};
use omni_r2t2::audio::Resampler;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    error::{DuplexError, Result},
    protocol::{
        AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_FRAMES_PER_CHUNK,
        AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK, CODEBOOKS_PER_FRAME, DuplexChunk,
        ExternalPayload, InputSlot, OutputSlot, PayloadStatus,
    },
    runtime::{FrontModelGuard, FrontModelPolicy, validate_front_model_with_policy},
};

/// Default Chinese full-duplex system prompt used by `gate1_v6_t1_lora`.
pub const DEFAULT_DUPLEX_SYSTEM_PROMPT: &str =
    "Respond in interleaved text and audio. 中文全双工实时语音对话。";

/// Default real-time chunk latency budget in milliseconds (`160.0 ms`).
pub const REALTIME_BUDGET_MS: f64 = 160.0;

/// Verified orthogonal native LFM3-Omni special tokens mapped to canonical duplex control roles.
pub const NATIVE_CONTROL_CHUNK_START: &str = "<|mixed_start|>";
pub const NATIVE_CONTROL_CHUNK_END: &str = "<|mixed_end|>";
pub const NATIVE_CONTROL_INPUT_START: &str = "<|im_start|>";
pub const NATIVE_CONTROL_OUTPUT_START: &str = "<|im_end|>";
pub const NATIVE_CONTROL_AUDIO_IN: &str = "<|audio|>";
pub const NATIVE_CONTROL_USER_TEXT_START: &str = "<|vision_start|>";
pub const NATIVE_CONTROL_CONTEXT_TEXT_START: &str = "<tools>";
pub const NATIVE_CONTROL_COMPACTED_SUMMARY_START: &str = "</tools>";
pub const NATIVE_CONTROL_EXTERNAL_PARTIAL_START: &str = "<tool_response>";
pub const NATIVE_CONTROL_EXTERNAL_FINAL_START: &str = "</tool_response>";
pub const NATIVE_CONTROL_SILENT_OUTPUT: &str = "<|text_end|>";
pub const NATIVE_CONTROL_SPEECH_START: &str = "<|vision_end|>";
pub const NATIVE_CONTROL_BG_ACTION_START: &str = "<|tool_call_start|>";
pub const NATIVE_CONTROL_SPEECH_TEXT: &str = "<|mixed_start|>";
pub const NATIVE_CONTROL_SPEECH_CONT: &str = "<|vision_end|>";
pub const NATIVE_CONTROL_MID_TEXT_END: &str = "<|mixed_end|>";

/// Sequence layout mode for duplex token framing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DuplexLayout {
    #[serde(rename = "v3")]
    V3,
    #[serde(rename = "v4_compact")]
    V4Compact,
    #[default]
    #[serde(rename = "v6_onset_only")]
    V6OnsetOnly,
    #[serde(rename = "p1a_continuous")]
    P1aContinuous,
}

impl DuplexLayout {
    /// Parses a layout identifier string (`v3`, `v4_compact`, `v6_onset_only`, `p1a_continuous`).
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim() {
            "v3" => Ok(Self::V3),
            "v4_compact" => Ok(Self::V4Compact),
            "v6_onset_only" => Ok(Self::V6OnsetOnly),
            "p1a_continuous" => Ok(Self::P1aContinuous),
            other => Err(DuplexError::Protocol(format!(
                "unsupported duplex layout '{other}' (expected 'v3', 'v4_compact', 'v6_onset_only', or 'p1a_continuous')"
            ))),
        }
    }

    /// Canonical string identifier matching `duplex_adapter_config.json`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::V3 => "v3",
            Self::V4Compact => "v4_compact",
            Self::V6OnsetOnly => "v6_onset_only",
            Self::P1aContinuous => "p1a_continuous",
        }
    }

    /// Whether this layout uses the compact 3-way `{silent, speech_text, speech_cont}` protocol.
    pub fn is_compact(self) -> bool {
        matches!(self, Self::V4Compact | Self::V6OnsetOnly)
    }

    /// Whether `<|audio_start|>` is reserved strictly for span onset (with `<|mixed_end|>` mid-span).
    pub fn is_onset_only(self) -> bool {
        matches!(self, Self::V6OnsetOnly)
    }

    /// Whether this layout uses the continuous-audio `P1a` listening + gate-driven state machine.
    pub fn is_p1a_continuous(self) -> bool {
        matches!(self, Self::P1aContinuous)
    }

    /// Default per-chunk spoken text token cap matching `eval_zh_duplex.py`.
    pub fn default_max_text_tokens(self) -> usize {
        match self {
            Self::V6OnsetOnly => 7,
            Self::V4Compact | Self::P1aContinuous => 6,
            Self::V3 => 8,
        }
    }
}

/// 3-way per-chunk decision emitted by the duplex front model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkDecisionKind {
    Silent,
    SpeechText,
    SpeechCont,
}

impl ChunkDecisionKind {
    pub fn is_silent(self) -> bool {
        matches!(self, Self::Silent)
    }
}

/// Resolved native LFM3-Omni control token IDs and speech-code metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DuplexTokenIds {
    pub bos_id: u32,
    pub chunk_start_id: u32,
    pub chunk_end_id: u32,
    pub input_start_id: u32,
    pub output_start_id: u32,
    pub audio_in_id: u32,
    pub audio_start_id: u32,
    pub audio_out_id: u32,
    pub user_text_start_id: u32,
    pub context_text_start_id: u32,
    pub compacted_summary_start_id: u32,
    pub external_partial_start_id: u32,
    pub external_final_start_id: u32,
    pub silent_token_id: u32,
    pub speech_token_id: u32,
    pub speech_text_token_id: u32,
    pub speech_cont_token_id: u32,
    pub mid_text_end_token_id: u32,
    pub bg_action_id: u32,
    pub placeholder_ids: Vec<u32>,
    pub audio_eos_code: u32,
    pub codebook_size: usize,
    pub num_codebooks: usize,
    pub maskgit_schedule: Vec<usize>,
}

fn resolve_single_token(tokenizer: &Tokenizer, token_str: &str) -> Result<u32> {
    let ids = tokenizer.encode(token_str)?;
    if ids.len() != 1 {
        return Err(DuplexError::Protocol(format!(
            "native control token {token_str:?} encoded to {} tokens ({ids:?}), expected 1",
            ids.len()
        )));
    }
    Ok(ids[0])
}

fn required_u32(config: &Value, key: &str) -> Result<u32> {
    config
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| DuplexError::Protocol(format!("config.json missing integer '{key}'")))
}

impl DuplexTokenIds {
    /// Resolves all native LFM3-Omni control token IDs from a checkpoint's tokenizer and `config.json`.
    pub fn resolve(tokenizer: &Tokenizer, config_json: &Value) -> Result<Self> {
        let bos_id = config_json
            .get("text_config")
            .and_then(|t| t.get("bos_token_id"))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(124_894);
        let audio_in_id = required_u32(config_json, "audio_token_id")?;
        let audio_start_id = required_u32(config_json, "audio_start_token_id")?;
        let audio_out_id = required_u32(config_json, "audio_out_token_id")?;
        let audio_eos_code = required_u32(config_json, "audio_eos_code")?;
        let codebook_size = required_u32(config_json, "codebook_size")? as usize;
        let num_codebooks = required_u32(config_json, "num_codebooks")? as usize;
        let maskgit_schedule: Vec<usize> = config_json
            .get("maskgit_schedule")
            .and_then(Value::as_array)
            .ok_or_else(|| DuplexError::Protocol("config.json missing maskgit_schedule".into()))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| DuplexError::Protocol("invalid maskgit_schedule entry".into()))
            })
            .collect::<Result<_>>()?;

        let mut placeholder_ids = Vec::with_capacity(4);
        for key in [
            "audio_token_id",
            "audio_out_token_id",
            "image_token_id",
            "video_token_id",
        ] {
            if let Some(id) = config_json
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
            {
                placeholder_ids.push(id);
            }
        }

        let resolved = Self {
            bos_id,
            chunk_start_id: resolve_single_token(tokenizer, NATIVE_CONTROL_CHUNK_START)?,
            chunk_end_id: resolve_single_token(tokenizer, NATIVE_CONTROL_CHUNK_END)?,
            input_start_id: resolve_single_token(tokenizer, NATIVE_CONTROL_INPUT_START)?,
            output_start_id: resolve_single_token(tokenizer, NATIVE_CONTROL_OUTPUT_START)?,
            audio_in_id,
            audio_start_id,
            audio_out_id,
            user_text_start_id: resolve_single_token(tokenizer, NATIVE_CONTROL_USER_TEXT_START)?,
            context_text_start_id: resolve_single_token(
                tokenizer,
                NATIVE_CONTROL_CONTEXT_TEXT_START,
            )?,
            compacted_summary_start_id: resolve_single_token(
                tokenizer,
                NATIVE_CONTROL_COMPACTED_SUMMARY_START,
            )?,
            external_partial_start_id: resolve_single_token(
                tokenizer,
                NATIVE_CONTROL_EXTERNAL_PARTIAL_START,
            )?,
            external_final_start_id: resolve_single_token(
                tokenizer,
                NATIVE_CONTROL_EXTERNAL_FINAL_START,
            )?,
            silent_token_id: resolve_single_token(tokenizer, NATIVE_CONTROL_SILENT_OUTPUT)?,
            speech_token_id: resolve_single_token(tokenizer, NATIVE_CONTROL_SPEECH_START)?,
            speech_text_token_id: resolve_single_token(tokenizer, NATIVE_CONTROL_SPEECH_TEXT)?,
            speech_cont_token_id: resolve_single_token(tokenizer, NATIVE_CONTROL_SPEECH_CONT)?,
            mid_text_end_token_id: resolve_single_token(tokenizer, NATIVE_CONTROL_MID_TEXT_END)?,
            bg_action_id: resolve_single_token(tokenizer, NATIVE_CONTROL_BG_ACTION_START)?,
            placeholder_ids,
            audio_eos_code,
            codebook_size,
            num_codebooks,
            maskgit_schedule,
        };
        resolved.validate()?;
        Ok(resolved)
    }

    /// Validates structural invariants of the resolved control token map and MaskGIT schedule.
    pub fn validate(&self) -> Result<()> {
        if self.silent_token_id == self.speech_text_token_id
            || self.silent_token_id == self.speech_cont_token_id
            || self.speech_text_token_id == self.speech_cont_token_id
        {
            return Err(DuplexError::Protocol(
                "3-way decision tokens (silent, speech_text, speech_cont) must be pairwise distinct"
                    .into(),
            ));
        }
        if self.mid_text_end_token_id == self.audio_start_id {
            return Err(DuplexError::Protocol(
                "v6_onset_only mid_text_end_token_id must differ from audio_start_id".into(),
            ));
        }
        if self.bg_action_id == self.input_start_id || self.bg_action_id == self.chunk_end_id {
            return Err(DuplexError::Protocol(
                "bg_action_id must differ from chunk boundary stop tokens".into(),
            ));
        }
        if self.num_codebooks != CODEBOOKS_PER_FRAME {
            return Err(DuplexError::Protocol(format!(
                "expected {CODEBOOKS_PER_FRAME} codebooks per frame, got {}",
                self.num_codebooks
            )));
        }
        if self.audio_eos_code == 0 || self.audio_eos_code as usize >= self.codebook_size {
            return Err(DuplexError::Protocol(format!(
                "invalid audio_eos_code {} for codebook_size {}",
                self.audio_eos_code, self.codebook_size
            )));
        }
        let sched_sum: usize = self.maskgit_schedule.iter().sum();
        if self.maskgit_schedule.contains(&0) || sched_sum != self.num_codebooks {
            return Err(DuplexError::Protocol(format!(
                "maskgit_schedule {:?} must contain non-zero steps summing to {}",
                self.maskgit_schedule, self.num_codebooks
            )));
        }
        Ok(())
    }

    /// Computes the chunk-decision class given the three candidate logits.
    pub fn decide_chunk(
        &self,
        layout: DuplexLayout,
        sil_logit: f32,
        spk_text_logit: f32,
        spk_cont_logit: f32,
    ) -> ChunkDecisionKind {
        if layout.is_compact() {
            if sil_logit >= spk_text_logit && sil_logit >= spk_cont_logit {
                ChunkDecisionKind::Silent
            } else if spk_text_logit >= spk_cont_logit {
                ChunkDecisionKind::SpeechText
            } else {
                ChunkDecisionKind::SpeechCont
            }
        } else if sil_logit >= spk_cont_logit {
            ChunkDecisionKind::Silent
        } else {
            ChunkDecisionKind::SpeechText
        }
    }

    /// Returns `(text_end_delimiter_id, suppressed_token_ids)` for a spoken text-burst chunk.
    ///
    /// Under `v6_onset_only`, span onset (`!prev_was_spoken`) terminates on `<|audio_start|>`
    /// (priming `DepthDecoder` onset prosody), while mid-span phrase bursts (`prev_was_spoken`)
    /// terminate on `<|mixed_end|>` and suppress `<|audio_start|>` to prevent mid-sentence resets.
    pub fn text_burst_rules(
        &self,
        layout: DuplexLayout,
        prev_was_spoken: bool,
    ) -> (u32, HashSet<u32>) {
        let mut base: HashSet<u32> = self.placeholder_ids.iter().copied().collect();
        base.extend([
            self.chunk_start_id,
            self.chunk_end_id,
            self.input_start_id,
            self.output_start_id,
            self.silent_token_id,
            self.speech_token_id,
            self.speech_text_token_id,
            self.speech_cont_token_id,
            self.bg_action_id,
        ]);
        let is_mid_burst = layout.is_onset_only() && prev_was_spoken;
        if is_mid_burst {
            base.remove(&self.mid_text_end_token_id);
            base.insert(self.audio_start_id);
            (self.mid_text_end_token_id, base)
        } else {
            (self.audio_start_id, base)
        }
    }

    /// Stop IDs that terminate background action decoding and early-exit text bursts.
    pub fn action_stop_ids(&self, layout: DuplexLayout) -> [u32; 2] {
        if layout.is_compact() {
            [self.input_start_id, self.chunk_end_id]
        } else {
            [self.chunk_end_id, self.chunk_end_id]
        }
    }

    /// Negative-class boundary token compared against `bg_action_id` after 2 spoken audio frames.
    pub fn no_action_end_id(&self, layout: DuplexLayout) -> u32 {
        if layout.is_compact() {
            self.input_start_id
        } else {
            self.chunk_end_id
        }
    }

    /// Encodes one 160 ms chunk's input token IDs and returns `(ids, [audio_pos_0, audio_pos_1])`.
    pub fn encode_chunk_input_ids<F>(
        &self,
        layout: DuplexLayout,
        chunk: &DuplexChunk,
        pending_chunk_end: bool,
        mut encode_text: F,
    ) -> Result<(Vec<u32>, [usize; 2])>
    where
        F: FnMut(&str) -> Result<Vec<u32>>,
    {
        let mut ids = Vec::with_capacity(16);
        if pending_chunk_end {
            ids.push(self.chunk_end_id);
        }
        if !layout.is_compact() {
            ids.push(self.chunk_start_id);
        }
        ids.push(self.input_start_id);
        let p0 = ids.len();
        ids.push(self.audio_in_id);
        let p1 = ids.len();
        ids.push(self.audio_in_id);

        if let Some(ref user_text) = chunk.input.user_text
            && !user_text.is_empty()
        {
            ids.push(self.user_text_start_id);
            ids.extend(encode_text(user_text)?);
        }
        if let Some(ref context_text) = chunk.input.context_text
            && !context_text.is_empty()
        {
            ids.push(self.context_text_start_id);
            ids.extend(encode_text(context_text)?);
        }
        for payload in &chunk.input.external_payloads {
            let ptok = match payload.status {
                PayloadStatus::Partial => self.external_partial_start_id,
                PayloadStatus::Final => self.external_final_start_id,
            };
            ids.push(ptok);
            let formatted = format!("[{}] {}", payload.task_id, payload.content);
            ids.extend(encode_text(&formatted)?);
        }
        ids.push(self.output_start_id);
        Ok((ids, [p0, p1]))
    }
}

/// Optional metadata read from `duplex_adapter_config.json` inside a merged model directory.
#[derive(Clone, Debug, Deserialize)]
pub struct MergedAdapterMetadata {
    #[serde(default)]
    pub layout: Option<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
}

/// Configuration for `Lfm3DuplexEngine`.
#[derive(Clone, Debug)]
pub struct DuplexEngineConfig {
    pub layout: DuplexLayout,
    pub system_prompt: String,
    pub max_text_tokens_per_chunk: usize,
    pub max_action_tokens: usize,
    pub audio_temperature: f32,
    pub audio_repetition_penalty: f32,
    pub audio_repetition_window: usize,
    pub seed: u64,
    pub capture_parity: bool,
    pub policy: FrontModelPolicy,
}

impl Default for DuplexEngineConfig {
    fn default() -> Self {
        let layout = DuplexLayout::V6OnsetOnly;
        Self {
            layout,
            system_prompt: DEFAULT_DUPLEX_SYSTEM_PROMPT.into(),
            max_text_tokens_per_chunk: layout.default_max_text_tokens(),
            max_action_tokens: 28,
            audio_temperature: 0.4,
            audio_repetition_penalty: 1.2,
            audio_repetition_window: 64,
            seed: 20_261_218,
            capture_parity: false,
            policy: FrontModelPolicy::SinglePassOnly,
        }
    }
}

/// Compacted history segment record loaded from `test.jsonl`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EpisodeCompactedSegment {
    #[serde(default)]
    pub rendered_summary: String,
}

/// One held-out duplex evaluation episode loaded from `test.jsonl`.
#[derive(Clone, Debug, Deserialize)]
pub struct EpisodeRecord {
    pub episode_id: String,
    pub family: String,
    #[serde(default)]
    pub audio_in_wav: Option<String>,
    #[serde(default)]
    pub compacted_segments: Vec<EpisodeCompactedSegment>,
    pub chunks: Vec<DuplexChunk>,
}

/// Per-chunk prediction emitted to JSONL (1:1 compatible with `eval_zh_duplex.py`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChunkPrediction {
    pub chunk_index: u64,
    pub is_silent: bool,
    pub decision_kind: ChunkDecisionKind,
    pub spoken_text: String,
    pub background_actions: Vec<Value>,
    pub latency_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_logits: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_token_ids: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_top1_logits: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_bg_ce_logits: Option<[f32; 2]>,
}

/// Per-episode prediction record emitted to JSONL (1:1 compatible with `eval_zh_duplex.py`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodePrediction {
    pub episode_id: String,
    pub chunks: Vec<ChunkPrediction>,
    pub num_decoded_audio_frames: usize,
    pub num_spoken_spans: usize,
    pub decoded_audio_wav: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_transcript: Option<String>,
}

/// Distribution stats for a latency slice.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct LatencyStats {
    pub count: usize,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
}

/// Aggregated latency and 3-way decision summary across all evaluated episodes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalLatencySummary {
    pub precision: String,
    pub layout: String,
    pub episodes_evaluated: usize,
    pub total_chunks: usize,
    pub realtime_budget_ms: f64,
    pub meets_realtime_budget: bool,
    pub overall: LatencyStats,
    pub silent: LatencyStats,
    pub spoken: LatencyStats,
    pub speech_cont: LatencyStats,
    pub speech_text: LatencyStats,
    pub decision_breakdown: DecisionBreakdown,
    pub depth_decoder_calls: usize,
    pub depth_decoder_skips: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionBreakdown {
    pub silent_chunks: usize,
    pub speech_text_chunks: usize,
    pub speech_cont_chunks: usize,
    pub speech_text_frac_of_spoken: f64,
    pub speech_cont_to_text_ratio: f64,
}

/// Computes linear-interpolated percentile matching `eval_zh_duplex.py::percentile`.
pub fn percentile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = q.clamp(0.0, 100.0);
    let rank = (clamped / 100.0) * ((sorted.len() - 1) as f64);
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = rank - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn summarize_latencies(values: &[f64]) -> LatencyStats {
    if values.is_empty() {
        return LatencyStats {
            count: 0,
            mean_ms: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            max_ms: 0.0,
        };
    }
    let sum: f64 = values.iter().sum();
    let max_ms = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    LatencyStats {
        count: values.len(),
        mean_ms: round3(sum / values.len() as f64),
        p50_ms: round3(percentile(values, 50.0)),
        p95_ms: round3(percentile(values, 95.0)),
        max_ms: round3(max_ms),
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Computes `EvalLatencySummary` from collected `EpisodePrediction`s.
pub fn summarize_eval_predictions(
    preds: &[EpisodePrediction],
    precision: Precision,
    layout: DuplexLayout,
) -> EvalLatencySummary {
    let mut all_lat = Vec::new();
    let mut sil_lat = Vec::new();
    let mut spk_lat = Vec::new();
    let mut cont_lat = Vec::new();
    let mut txt_lat = Vec::new();
    let mut depth_calls = 0usize;
    let mut depth_skips = 0usize;

    for ep in preds {
        for ch in &ep.chunks {
            all_lat.push(ch.latency_ms);
            match ch.decision_kind {
                ChunkDecisionKind::Silent => {
                    sil_lat.push(ch.latency_ms);
                    depth_skips += 1;
                }
                ChunkDecisionKind::SpeechCont => {
                    spk_lat.push(ch.latency_ms);
                    cont_lat.push(ch.latency_ms);
                    depth_calls += 1;
                }
                ChunkDecisionKind::SpeechText => {
                    spk_lat.push(ch.latency_ms);
                    txt_lat.push(ch.latency_ms);
                    depth_calls += 1;
                }
            }
        }
    }

    let overall = summarize_latencies(&all_lat);
    let silent = summarize_latencies(&sil_lat);
    let spoken = summarize_latencies(&spk_lat);
    let speech_cont = summarize_latencies(&cont_lat);
    let speech_text = summarize_latencies(&txt_lat);

    let spoken_total = speech_text.count + speech_cont.count;
    let speech_text_frac = if spoken_total > 0 {
        speech_text.count as f64 / spoken_total as f64
    } else {
        0.0
    };
    let ratio = if speech_text.count > 0 {
        speech_cont.count as f64 / speech_text.count as f64
    } else {
        0.0
    };

    EvalLatencySummary {
        precision: format!("{precision:?}").to_lowercase(),
        layout: layout.as_str().to_string(),
        episodes_evaluated: preds.len(),
        total_chunks: all_lat.len(),
        realtime_budget_ms: REALTIME_BUDGET_MS,
        meets_realtime_budget: overall.p95_ms <= REALTIME_BUDGET_MS,
        overall,
        silent,
        spoken,
        speech_cont,
        speech_text,
        decision_breakdown: DecisionBreakdown {
            silent_chunks: silent.count,
            speech_text_chunks: speech_text.count,
            speech_cont_chunks: speech_cont.count,
            speech_text_frac_of_spoken: (speech_text_frac * 1_000_000.0).round() / 1_000_000.0,
            speech_cont_to_text_ratio: (ratio * 10_000.0).round() / 10_000.0,
        },
        depth_decoder_calls: depth_calls,
        depth_decoder_skips: depth_skips,
    }
}

/// Parses emitted `<|duplex_bg_action|>` compact summaries into structured action JSON dicts
/// matching `eval_zh_duplex.py::_parse_background_actions`.
pub fn parse_background_actions(raw_texts: &[String]) -> Vec<Value> {
    let mut actions = Vec::new();
    for raw in raw_texts {
        let s = raw.trim();
        if s.is_empty() {
            continue;
        }
        if let Some((task_id, rest)) = parse_bracket_prefix(s, "tool[") {
            actions.push(json!({
                "kind": "tool_call",
                "task_id": task_id,
                "tool_name": rest,
            }));
            continue;
        }
        if let Some((task_id, rest)) = parse_bracket_prefix(s, "delegate[") {
            actions.push(json!({
                "kind": "backend_delegation",
                "task_id": task_id,
                "instruction": rest,
            }));
            continue;
        }
        if s.contains("tool[") {
            actions.push(json!({
                "kind": "tool_call",
                "task_id": "parsed",
                "tool_name": s,
            }));
        } else if s.contains("delegate[") {
            actions.push(json!({
                "kind": "backend_delegation",
                "task_id": "parsed",
                "instruction": s,
            }));
        }
    }
    actions
}

fn parse_bracket_prefix<'a>(s: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let after_prefix = s.strip_prefix(prefix)?;
    let close_idx = after_prefix.find(']')?;
    let task_id = after_prefix[..close_idx].trim();
    if task_id.is_empty() {
        return None;
    }
    let after_close = after_prefix[close_idx + 1..].trim_start();
    let payload = after_close.strip_prefix(':')?.trim();
    if payload.is_empty() {
        return None;
    }
    Some((task_id, payload))
}

/// Deterministic zero-dependency SplitMix64 PRNG for reproducible MaskGIT order shuffles & draws.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1) with 53-bit mantissa precision.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Writes mono IEEE float32 WAV (format tag `3`, 32-bit float) readable by `hound`, `r2t2`, and Python.
pub fn write_wav_ieee_f32(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| DuplexError::Audio(format!("create wav dir {}: {e}", parent.display())))?;
    }
    let file = File::create(path)
        .map_err(|e| DuplexError::Audio(format!("create wav {}: {e}", path.display())))?;
    let mut w = BufWriter::new(file);
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 32;
    let byte_rate: u32 = sample_rate * u32::from(num_channels) * u32::from(bits_per_sample / 8);
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let data_bytes: u32 = u32::try_from(samples.len() * 4)
        .map_err(|_| DuplexError::Audio("WAV length exceeds 4 GiB RIFF limit".into()))?;
    let riff_size: u32 = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| DuplexError::Audio("WAV RIFF size overflow".into()))?;

    let mut write_all = |bytes: &[u8]| -> Result<()> {
        w.write_all(bytes)
            .map_err(|e| DuplexError::Audio(format!("write wav {}: {e}", path.display())))
    };
    write_all(b"RIFF")?;
    write_all(&riff_size.to_le_bytes())?;
    write_all(b"WAVE")?;
    write_all(b"fmt ")?;
    write_all(&16u32.to_le_bytes())?; // PCM/IEEE fmt chunk size
    write_all(&3u16.to_le_bytes())?; // WAVE_FORMAT_IEEE_FLOAT
    write_all(&num_channels.to_le_bytes())?;
    write_all(&sample_rate.to_le_bytes())?;
    write_all(&byte_rate.to_le_bytes())?;
    write_all(&block_align.to_le_bytes())?;
    write_all(&bits_per_sample.to_le_bytes())?;
    write_all(b"data")?;
    write_all(&data_bytes.to_le_bytes())?;
    for &sample in samples {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        write_all(&clamped.to_le_bytes())?;
    }
    w.flush()
        .map_err(|e| DuplexError::Audio(format!("flush wav {}: {e}", path.display())))?;
    Ok(())
}

/// Loads episodes from a `test.jsonl` file.
pub fn load_episodes_jsonl(path: &Path) -> Result<Vec<EpisodeRecord>> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| DuplexError::Protocol(format!("read {}: {e}", path.display())))?;
    let mut episodes = Vec::new();
    for (line_no, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ep: EpisodeRecord = serde_json::from_str(trimmed).map_err(|e| {
            DuplexError::Protocol(format!(
                "parse {} line {}: {e}",
                path.display(),
                line_no + 1
            ))
        })?;
        episodes.push(ep);
    }
    Ok(episodes)
}

/// Real compiled `LFM3-Omni-2B` 160 ms full-duplex inference engine.
pub struct Lfm3DuplexEngine {
    model: OmniModel,
    guard: FrontModelGuard,
    tokens: DuplexTokenIds,
    config: DuplexEngineConfig,
    device: Device,
    precision: Precision,
    ctrl_embeds: HashMap<u32, Tensor<3>>,
    decision_idx_gpu: Tensor<1, Int>,
    post_idx_gpu: Tensor<1, Int>,
    suppress_text_onset: HashSet<u32>,
    suppress_text_mid: HashSet<u32>,
    placeholder_set: HashSet<u32>,
}

enum EpisodeAudioSegment {
    Spoken(Vec<Vec<u32>>),
    Silent(usize),
}

impl Lfm3DuplexEngine {
    /// Loads a standalone or merged `LFM3-Omni-2B` checkpoint directory on `device` at `precision`,
    /// validates it against `config.policy`, and pre-caches control-token embeddings on device.
    pub fn load(
        model_dir: &Path,
        precision: Precision,
        device: &Device,
        mut config: DuplexEngineConfig,
    ) -> Result<Self> {
        let config_bytes = std::fs::read(model_dir.join("config.json"))
            .map_err(|e| DuplexError::Protocol(format!("read config.json: {e}")))?;
        let config_json: Value = serde_json::from_slice(&config_bytes)?;

        // Auto-pick layout & system_prompt from `duplex_adapter_config.json` when present.
        let adapter_meta_path = model_dir.join("duplex_adapter_config.json");
        if adapter_meta_path.is_file()
            && let Ok(meta_bytes) = std::fs::read(&adapter_meta_path)
            && let Ok(meta) = serde_json::from_slice::<MergedAdapterMetadata>(&meta_bytes)
        {
            if let Some(layout_str) = meta.layout {
                config.layout = DuplexLayout::from_name(&layout_str)?;
            }
            if let Some(prompt) = meta.system_prompt
                && !prompt.is_empty()
            {
                config.system_prompt = prompt;
            }
        }

        let model = OmniModel::load(model_dir, precision, device)?;
        let guard = validate_front_model_with_policy(&model, config.policy)?;
        let tokens = DuplexTokenIds::resolve(&model.tokenizer, &config_json)?;

        let mut ctrl_embeds = HashMap::new();
        for cid in [
            tokens.input_start_id,
            tokens.output_start_id,
            tokens.chunk_start_id,
            tokens.chunk_end_id,
            tokens.silent_token_id,
            tokens.speech_token_id,
            tokens.speech_text_token_id,
            tokens.speech_cont_token_id,
            tokens.audio_start_id,
            tokens.mid_text_end_token_id,
            tokens.bg_action_id,
        ] {
            if let std::collections::hash_map::Entry::Vacant(slot) = ctrl_embeds.entry(cid) {
                slot.insert(model.text.embed_tokens(&[cid])?);
            }
        }

        let decision_idx_gpu = Tensor::<1, Int>::from_data(
            TensorData::new(
                vec![
                    i64::from(tokens.silent_token_id),
                    i64::from(tokens.speech_text_token_id),
                    i64::from(tokens.speech_cont_token_id),
                ],
                [3],
            ),
            device,
        );
        let no_action_end_id = tokens.no_action_end_id(config.layout);
        let post_idx_gpu = Tensor::<1, Int>::from_data(
            TensorData::new(
                vec![i64::from(tokens.bg_action_id), i64::from(no_action_end_id)],
                [2],
            ),
            device,
        );
        let (_, suppress_text_onset) = tokens.text_burst_rules(config.layout, false);
        let (_, suppress_text_mid) = tokens.text_burst_rules(config.layout, true);
        let placeholder_set: HashSet<u32> = tokens.placeholder_ids.iter().copied().collect();

        device
            .sync()
            .map_err(|e| DuplexError::Audio(format!("device sync after load: {e:?}")))?;

        Ok(Self {
            model,
            guard,
            tokens,
            config,
            device: device.clone(),
            precision,
            ctrl_embeds,
            decision_idx_gpu,
            post_idx_gpu,
            suppress_text_onset,
            suppress_text_mid,
            placeholder_set,
        })
    }

    pub fn guard(&self) -> &FrontModelGuard {
        &self.guard
    }

    pub fn tokens(&self) -> &DuplexTokenIds {
        &self.tokens
    }

    pub fn config(&self) -> &DuplexEngineConfig {
        &self.config
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Runs a warmup covering steady-state AudioEncoder, TextModel (prefill + 4-token chunk +
    /// 1-token decode + select/argmax), speech_frame_embedding, and DepthDecoder shapes so Metal
    /// shaders and autotune caches are warm before timing real episodes.
    pub fn warmup(&self) -> Result<()> {
        let mut feat_stream = AudioFeatureStream::new();
        let mut enc_stream = self.model.audio.new_stream();
        let prime = feat_stream.push(&vec![0.0_f32; 1280], AUDIO_IN_SAMPLE_RATE, false)?;
        if prime.frames > 0 {
            let t = Tensor::from_data(
                TensorData::new(prime.values, [1, 128, prime.frames]),
                &self.device,
            );
            let _ = self
                .model
                .audio
                .encode_stream(Some(t), &mut enc_stream, false)?;
        }
        let mut a_emb_opt = None;
        for _ in 0..2 {
            let chunk = feat_stream.push(
                &vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
                AUDIO_IN_SAMPLE_RATE,
                false,
            )?;
            if chunk.frames > 0 {
                let t = Tensor::from_data(
                    TensorData::new(chunk.values, [1, 128, chunk.frames]),
                    &self.device,
                );
                a_emb_opt = self
                    .model
                    .audio
                    .encode_stream(Some(t), &mut enc_stream, false)?;
            }
        }

        let hidden_size = self.model.text.hidden_size();
        let chunk_a_emb = a_emb_opt
            .map(|t| {
                t.cast(self.precision.dtype())
                    .slice([0..1, 0..2, 0..hidden_size])
            })
            .unwrap_or_else(|| {
                Tensor::<3>::zeros([1, 2, hidden_size], &self.device).cast(self.precision.dtype())
            });

        let mut cache = self.model.new_text_cache();
        // 1. Prompt prefill shape (~20 tokens, matching BOS + system prompt)
        let mut prompt_ids = vec![self.tokens.bos_id];
        if !self.config.system_prompt.is_empty() {
            prompt_ids.extend(self.model.tokenizer.encode(&self.config.system_prompt)?);
        }
        let prompt_emb = self.model.text.embed_tokens(&prompt_ids)?;
        let _ = self.model.text.forward_embeddings(prompt_emb, &mut cache)?;

        // 2. Steady-state 4-token audio-only chunk prefill + variable-length (user_text/payload)
        // non-empty-cache prefill + 3-way decision select so Metal shaders are warm before live chunk #0.
        let chunk_in = Tensor::cat(
            vec![
                self.tok_embed(self.tokens.input_start_id)?,
                chunk_a_emb.clone(),
                self.tok_embed(self.tokens.output_start_id)?,
            ],
            1,
        );
        let _ = self.step_lm_last(chunk_in, &mut cache)?;
        let var_in = Tensor::cat(
            vec![
                self.tok_embed(self.tokens.input_start_id)?,
                chunk_a_emb,
                self.model
                    .text
                    .embed_tokens(&[self.tokens.user_text_start_id; 8])?,
                self.tok_embed(self.tokens.output_start_id)?,
            ],
            1,
        );
        let h_in = self.step_lm_last(var_in, &mut cache)?;
        let _ = self.select_logits(&h_in, &self.decision_idx_gpu)?;

        // 3. Steady-state 1-token decode + GPU argmax
        let h_dec = self.step_lm_last(
            self.tok_embed(self.tokens.speech_text_token_id)?,
            &mut cache,
        )?;
        let _ = self.argmax_token(&h_dec, &self.suppress_text_onset)?;

        // 4. DepthDecoder 2-frame sampling + speech_frame_embedding + post-frame select
        let order: Vec<usize> = (0..self.tokens.num_codebooks).collect();
        let sampling = AudioSampling {
            temperature: Some(self.config.audio_temperature),
            top_k: None,
            repetition_penalty: self.config.audio_repetition_penalty,
        };
        let mut rng = SplitMix64::new(self.config.seed);
        let mut h_cur = h_dec;
        let mut hist = Vec::new();
        for _ in 0..AUDIO_OUT_FRAMES_PER_CHUNK {
            let mut codes = self.model.depth.sample_frame_with_history(
                h_cur.clone().reshape([1, hidden_size]),
                &order,
                &self.tokens.maskgit_schedule,
                &hist,
                sampling,
                || rng.next_f64(),
            )?;
            let max_code = self.tokens.audio_eos_code - 1;
            for c in &mut codes {
                if *c > max_code {
                    *c = max_code;
                }
            }
            hist.push(codes.clone());
            let f_emb = self.model.speech_frame_embedding(&codes)?;
            h_cur = self.step_lm_last(f_emb, &mut cache)?;
        }
        let _ = self.select_logits(&h_cur, &self.post_idx_gpu)?;

        // 5. Streaming LiquidCodec 2-frame decode warmup across onset, continuation, and
        // sliding-window boundary (>30 STFT frames) for zero-hitch live 24 kHz output.
        let mut codec_stream = self.model.codec.new_stream();
        for _ in 0..4 {
            let _ = self
                .model
                .codec
                .decode_stream(&hist, &mut codec_stream, false)?;
        }
        let _ = self
            .model
            .codec
            .decode_stream(&[], &mut codec_stream, true)?;

        self.sync_device()
    }

    fn sync_device(&self) -> Result<()> {
        self.device
            .sync()
            .map_err(|e| DuplexError::Audio(format!("device sync failed: {e:?}")))
    }

    fn tok_embed(&self, id: u32) -> Result<Tensor<3>> {
        if let Some(cached) = self.ctrl_embeds.get(&id) {
            return Ok(cached.clone());
        }
        Ok(self.model.text.embed_tokens(&[id])?)
    }

    fn step_lm_last(&self, embeds: Tensor<3>, cache: &mut TextCache) -> Result<Tensor<3>> {
        let hidden = self.model.text.forward_embeddings(embeds, cache)?;
        let [_, n, width] = hidden.dims();
        if n == 1 {
            Ok(hidden)
        } else {
            Ok(hidden.slice([0..1, n - 1..n, 0..width]))
        }
    }

    /// Projects `[1, 1, H]` hidden state and reads back ONLY the requested token logits on GPU.
    fn select_logits(&self, hidden_last: &Tensor<3>, idx_gpu: &Tensor<1, Int>) -> Result<Vec<f32>> {
        let logits_2d = self
            .model
            .text
            .logits(hidden_last.clone())
            .reshape([1, self.model.text.vocab_size()]);
        logits_2d
            .select(1, idx_gpu.clone())
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| DuplexError::Audio(format!("read selected logits: {e}")))
    }

    /// Fast GPU argmax (4-byte readback) with automatic full-vocab fallback only if top-1 is suppressed
    /// or when `capture_parity` requests the top-1 logit value.
    fn argmax_token(
        &self,
        hidden_last: &Tensor<3>,
        suppress: &HashSet<u32>,
    ) -> Result<(u32, Option<f32>)> {
        let logits_2d = self
            .model
            .text
            .logits(hidden_last.clone())
            .reshape([1, self.model.text.vocab_size()]);
        let top_id = logits_2d
            .clone()
            .argmax(1)
            .into_data()
            .convert::<i32>()
            .try_to_vec::<i32>()
            .map_err(|e| DuplexError::Audio(format!("read argmax token: {e}")))?[0]
            as u32;

        if !suppress.contains(&top_id) {
            let top_logit = if self.config.capture_parity {
                let idx = Tensor::<1, Int>::from_data(
                    TensorData::new(vec![i64::from(top_id)], [1]),
                    &self.device,
                );
                let val = logits_2d
                    .select(1, idx)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .map_err(|e| DuplexError::Audio(format!("read top1 logit: {e}")))?[0];
                Some(val)
            } else {
                None
            };
            return Ok((top_id, top_logit));
        }

        let logits = logits_2d
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| DuplexError::Audio(format!("read fallback logits: {e}")))?;
        let (best_idx, best_val) = logits
            .iter()
            .enumerate()
            .filter(|(i, v)| v.is_finite() && !suppress.contains(&(*i as u32)))
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .ok_or_else(|| DuplexError::Audio("no finite unsuppressed logits".into()))?;
        Ok((best_idx as u32, Some(*best_val)))
    }

    fn encode_compacted_prefix(&self, ep: &EpisodeRecord) -> Result<Vec<u32>> {
        let mut ids = vec![self.tokens.bos_id];
        if !self.config.system_prompt.is_empty() {
            ids.extend(self.model.tokenizer.encode(&self.config.system_prompt)?);
        }
        for seg in &ep.compacted_segments {
            ids.push(self.tokens.compacted_summary_start_id);
            if !seg.rendered_summary.is_empty() {
                ids.extend(self.model.tokenizer.encode(&seg.rendered_summary)?);
            }
        }
        Ok(ids)
    }

    fn build_chunk_input_embeds(
        &self,
        in_ids: &[u32],
        rel_audio_pos: [usize; 2],
        chunk_a_emb: Tensor<3>,
    ) -> Result<Tensor<3>> {
        let p0 = rel_audio_pos[0];
        let p1 = rel_audio_pos[1];
        debug_assert_eq!(p1, p0 + 1);
        let prefix_ids = &in_ids[..p0];
        let tail_ids = &in_ids[p1 + 1..];

        let mut parts = Vec::with_capacity(3);
        if !prefix_ids.is_empty() {
            let prefix_emb = if prefix_ids.len() == 1 {
                self.tok_embed(prefix_ids[0])?
            } else {
                self.model.text.embed_tokens(prefix_ids)?
            };
            parts.push(prefix_emb);
        }
        parts.push(chunk_a_emb);
        if !tail_ids.is_empty() {
            let tail_emb = if tail_ids.len() == 1 {
                self.tok_embed(tail_ids[0])?
            } else {
                self.model.text.embed_tokens(tail_ids)?
            };
            parts.push(tail_emb);
        }
        Ok(Tensor::cat(parts, 1))
    }

    fn decode_background_action(
        &self,
        cache: &mut TextCache,
        action_stop_ids: [u32; 2],
    ) -> Result<String> {
        let mut act_ids = Vec::new();
        let mut h_a = self.step_lm_last(self.tok_embed(self.tokens.bg_action_id)?, cache)?;
        for _ in 0..self.config.max_action_tokens {
            let (aid, _) = self.argmax_token(&h_a, &self.placeholder_set)?;
            if aid == action_stop_ids[0] || aid == action_stop_ids[1] {
                break;
            }
            act_ids.push(aid);
            h_a = self.step_lm_last(self.tok_embed(aid)?, cache)?;
        }
        if act_ids.is_empty() {
            Ok(String::new())
        } else {
            Ok(self.model.tokenizer.decode(&act_ids, true)?)
        }
    }

    /// Executes one held-out episode chunk-by-chunk on the configured device and returns
    /// `(EpisodePrediction, optional_24k_pcm)`.
    pub fn run_episode(
        &self,
        ep: &EpisodeRecord,
        dataset_dir: &Path,
        wav_out_path: Option<&Path>,
        episode_index: usize,
        max_chunks: Option<usize>,
    ) -> Result<(EpisodePrediction, Option<Vec<f32>>)> {
        let wav_rel = ep.audio_in_wav.as_deref().ok_or_else(|| {
            DuplexError::Audio(format!("episode {} missing audio_in_wav", ep.episode_id))
        })?;
        let wav_path = dataset_dir.join(wav_rel);
        let wav_bytes = std::fs::read(&wav_path)
            .map_err(|e| DuplexError::Audio(format!("read {}: {e}", wav_path.display())))?;
        let cancelled = AtomicBool::new(false);
        let full_pcm = decode_wav(&wav_bytes, &cancelled)?;

        let mut rng = SplitMix64::new(
            self.config
                .seed
                .wrapping_add((episode_index as u64).wrapping_mul(997)),
        );
        let mut cache = self.model.new_text_cache();

        // Prefill BOS + system prompt + optional compacted summary prefix.
        let prefix_ids = self.encode_compacted_prefix(ep)?;
        let prefix_emb = self.model.text.embed_tokens(&prefix_ids)?;
        let _ = self.model.text.forward_embeddings(prefix_emb, &mut cache)?;

        // Prime streaming AudioEncoder with 80 ms (1,280 samples) silence so every 160 ms chunk
        // emits 2 causal audio tokens immediately.
        let mut feat_stream = AudioFeatureStream::new();
        let mut enc_stream = self.model.audio.new_stream();
        let prime_feats = feat_stream.push(&vec![0.0_f32; 1280], AUDIO_IN_SAMPLE_RATE, false)?;
        if prime_feats.frames > 0 {
            let prime_t = Tensor::from_data(
                TensorData::new(prime_feats.values, [1, 128, prime_feats.frames]),
                &self.device,
            );
            let _ = self
                .model
                .audio
                .encode_stream(Some(prime_t), &mut enc_stream, false)?;
        }

        let hidden_size = self.model.text.hidden_size();
        let mut last_audio_emb =
            Tensor::<3>::zeros([1, 2, hidden_size], &self.device).cast(self.precision.dtype());
        let mut segments: Vec<EpisodeAudioSegment> = Vec::new();
        let mut audio_history: VecDeque<Vec<u32>> = VecDeque::new();
        let mut total_audio_frames = 0usize;
        let mut pending_chunk_end = false;
        let mut prev_was_spoken = false;

        let layout = self.config.layout;
        let is_compact = layout.is_compact();
        let action_stop_ids = self.tokens.action_stop_ids(layout);
        let rep_window = self.config.audio_repetition_window.max(1);
        let audio_sampling = AudioSampling {
            temperature: Some(self.config.audio_temperature),
            top_k: None,
            repetition_penalty: self.config.audio_repetition_penalty,
        };
        let empty_suppress: HashSet<u32> = HashSet::new();

        let total_ep_chunks = ep.chunks.len();
        let limit_chunks = max_chunks
            .map(|m| m.min(total_ep_chunks))
            .unwrap_or(total_ep_chunks);
        let mut pred_chunks = Vec::with_capacity(limit_chunks);

        for (c_pos, ch) in ep.chunks.iter().take(limit_chunks).enumerate() {
            let start = c_pos * AUDIO_IN_SAMPLES_PER_CHUNK;
            let end = start + AUDIO_IN_SAMPLES_PER_CHUNK;
            let mut pcm_slice = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
            if start < full_pcm.len() {
                let copy_len = end.min(full_pcm.len()) - start;
                pcm_slice[..copy_len].copy_from_slice(&full_pcm[start..start + copy_len]);
            }

            self.sync_device()?;
            let t_chunk0 = Instant::now();

            // 1. Stream 160 ms 16 kHz PCM through real AudioFeatureStream + AudioEncoderStream.
            let is_last = c_pos + 1 == total_ep_chunks;
            let mbf = feat_stream.push(&pcm_slice, AUDIO_IN_SAMPLE_RATE, is_last)?;
            let chunk_a_emb = if mbf.frames > 0 {
                let feat_t = Tensor::from_data(
                    TensorData::new(mbf.values, [1, 128, mbf.frames]),
                    &self.device,
                );
                let encoded =
                    self.model
                        .audio
                        .encode_stream(Some(feat_t), &mut enc_stream, is_last)?;
                match encoded {
                    Some(a_emb) => {
                        let a_emb = a_emb.cast(self.precision.dtype());
                        let n_toks = a_emb.dims()[1];
                        if n_toks >= 2 {
                            a_emb.slice([0..1, 0..2, 0..hidden_size])
                        } else if n_toks == 1 {
                            Tensor::cat(
                                vec![
                                    last_audio_emb.clone().slice([0..1, 1..2, 0..hidden_size]),
                                    a_emb,
                                ],
                                1,
                            )
                        } else {
                            last_audio_emb.clone()
                        }
                    }
                    None => last_audio_emb.clone(),
                }
            } else {
                last_audio_emb.clone()
            };
            last_audio_emb = chunk_a_emb.clone();

            // 2. Assemble chunk input embeddings with spliced AudioEncoder vectors.
            let (in_ids, rel_audio_pos) =
                self.tokens
                    .encode_chunk_input_ids(layout, ch, pending_chunk_end, |text| {
                        Ok(self.model.tokenizer.encode(text)?)
                    })?;
            pending_chunk_end = false;
            let in_embeds = self.build_chunk_input_embeds(&in_ids, rel_audio_pos, chunk_a_emb)?;

            // 3. Single-pass LM prefill for the chunk input + 3-way decision (12-byte readback).
            let h_in = self.step_lm_last(in_embeds, &mut cache)?;
            let dec_vals = self.select_logits(&h_in, &self.decision_idx_gpu)?;
            let (sil_logit, spk_txt_logit, spk_cont_logit) =
                (dec_vals[0], dec_vals[1], dec_vals[2]);
            let decision =
                self.tokens
                    .decide_chunk(layout, sil_logit, spk_txt_logit, spk_cont_logit);

            let mut pred_text = String::new();
            let mut raw_actions: Vec<String> = Vec::new();
            let mut parity_text_ids: Option<Vec<u32>> = None;
            let mut parity_text_logits: Option<Vec<f32>> = None;
            let mut parity_post_logits: Option<[f32; 2]> = None;

            if decision.is_silent() {
                // Emit `<|duplex_silent|>`, check optional bg_action, 0 DepthDecoder calls!
                audio_history.clear();
                prev_was_spoken = false;
                if let Some(EpisodeAudioSegment::Silent(cnt)) = segments.last_mut() {
                    *cnt += 1;
                } else {
                    segments.push(EpisodeAudioSegment::Silent(1));
                }

                let h_s =
                    self.step_lm_last(self.tok_embed(self.tokens.silent_token_id)?, &mut cache)?;
                let (nxt_id, _) = self.argmax_token(&h_s, &empty_suppress)?;
                if nxt_id == self.tokens.bg_action_id {
                    raw_actions.push(self.decode_background_action(&mut cache, action_stop_ids)?);
                }
                if !is_compact {
                    pending_chunk_end = true;
                }
            } else {
                let mut h_cur = if is_compact && decision == ChunkDecisionKind::SpeechCont {
                    // Compact spoken continuation: `<|duplex_speech_cont|>` -> 2 audio frames directly.
                    self.step_lm_last(
                        self.tok_embed(self.tokens.speech_cont_token_id)?,
                        &mut cache,
                    )?
                } else {
                    // Spoken chunk with text burst: `<|duplex_speech_text|>` -> text -> delim -> 2 frames.
                    let spk_dec_id = if is_compact {
                        self.tokens.speech_text_token_id
                    } else {
                        self.tokens.speech_token_id
                    };
                    let is_mid_burst = layout.is_onset_only() && prev_was_spoken;
                    let end_delim_id = if is_mid_burst {
                        self.tokens.mid_text_end_token_id
                    } else {
                        self.tokens.audio_start_id
                    };
                    let cur_suppress = if is_mid_burst {
                        &self.suppress_text_mid
                    } else {
                        &self.suppress_text_onset
                    };

                    let mut h = self.step_lm_last(self.tok_embed(spk_dec_id)?, &mut cache)?;
                    let mut gen_text_ids = Vec::new();
                    let mut gen_top1_logits = Vec::new();
                    let mut hit_end_delim = false;

                    for _ in 0..self.config.max_text_tokens_per_chunk {
                        let (tid, top_logit) = self.argmax_token(&h, cur_suppress)?;
                        if self.config.capture_parity
                            && let Some(lv) = top_logit
                        {
                            gen_top1_logits.push(lv);
                        }
                        if tid == end_delim_id {
                            hit_end_delim = true;
                            h = self.step_lm_last(self.tok_embed(end_delim_id)?, &mut cache)?;
                            break;
                        }
                        if tid == action_stop_ids[0] || tid == action_stop_ids[1] {
                            break;
                        }
                        gen_text_ids.push(tid);
                        h = self.step_lm_last(self.tok_embed(tid)?, &mut cache)?;
                    }
                    if !hit_end_delim {
                        h = self.step_lm_last(self.tok_embed(end_delim_id)?, &mut cache)?;
                    }
                    if !gen_text_ids.is_empty() {
                        pred_text = self
                            .model
                            .tokenizer
                            .decode(&gen_text_ids, true)?
                            .trim()
                            .to_string();
                    }
                    if self.config.capture_parity {
                        parity_text_ids = Some(gen_text_ids);
                        parity_text_logits = Some(gen_top1_logits);
                    }
                    h
                };

                prev_was_spoken = true;
                if !matches!(segments.last(), Some(EpisodeAudioSegment::Spoken(_))) {
                    segments.push(EpisodeAudioSegment::Spoken(Vec::new()));
                }

                // Sample 2 real 12-codebook LiquidCodec frames (160 ms).
                for _ in 0..AUDIO_OUT_FRAMES_PER_CHUNK {
                    let mut order: Vec<usize> = (0..self.tokens.num_codebooks).collect();
                    rng.shuffle(&mut order);
                    let prior: Vec<Vec<u32>> = audio_history.iter().cloned().collect();
                    let mut codes = self.model.depth.sample_frame_with_history(
                        h_cur.clone().reshape([1, hidden_size]),
                        &order,
                        &self.tokens.maskgit_schedule,
                        &prior,
                        audio_sampling,
                        || rng.next_f64(),
                    )?;
                    let max_speech_code = self.tokens.audio_eos_code - 1;
                    for c in &mut codes {
                        if *c > max_speech_code {
                            *c = max_speech_code;
                        }
                    }
                    audio_history.push_back(codes.clone());
                    if audio_history.len() > rep_window {
                        audio_history.pop_front();
                    }
                    if let Some(EpisodeAudioSegment::Spoken(span_frames)) = segments.last_mut() {
                        span_frames.push(codes.clone());
                    }
                    total_audio_frames += 1;
                    let f_emb = self.model.speech_frame_embedding(&codes)?;
                    h_cur = self.step_lm_last(f_emb, &mut cache)?;
                }

                // Check optional background action after the 2 audio frames (8-byte readback).
                let post_vals = self.select_logits(&h_cur, &self.post_idx_gpu)?;
                let (bg_logit, ce_logit) = (post_vals[0], post_vals[1]);
                if self.config.capture_parity {
                    parity_post_logits = Some([bg_logit, ce_logit]);
                }
                if bg_logit >= ce_logit {
                    raw_actions.push(self.decode_background_action(&mut cache, action_stop_ids)?);
                }
                if !is_compact {
                    pending_chunk_end = true;
                }
            }

            self.sync_device()?;
            let chunk_ms = t_chunk0.elapsed().as_secs_f64() * 1000.0;

            pred_chunks.push(ChunkPrediction {
                chunk_index: ch.chunk_index,
                is_silent: decision.is_silent(),
                decision_kind: decision,
                spoken_text: pred_text,
                background_actions: parse_background_actions(&raw_actions),
                latency_ms: round3(chunk_ms),
                decision_logits: self.config.capture_parity.then_some([
                    sil_logit,
                    spk_txt_logit,
                    spk_cont_logit,
                ]),
                text_token_ids: parity_text_ids,
                text_top1_logits: parity_text_logits,
                post_bg_ce_logits: parity_post_logits,
            });
        }

        // Utterance-segmented 24 kHz LiquidCodec decoding: trim leading/trailing silence,
        // decode each contiguous spoken span via LiquidCodec, insert 3,840 zeros per silent chunk.
        let spoken_indices: Vec<usize> = segments
            .iter()
            .enumerate()
            .filter_map(|(i, s)| matches!(s, EpisodeAudioSegment::Spoken(_)).then_some(i))
            .collect();
        let mut decoded_wav_str: Option<String> = None;
        let mut pcm_24k_out: Option<Vec<f32>> = None;

        if let (Some(&first_sp), Some(&last_sp)) = (spoken_indices.first(), spoken_indices.last()) {
            let mut pcm_24k = Vec::new();
            for seg in &segments[first_sp..=last_sp] {
                match seg {
                    EpisodeAudioSegment::Spoken(frames) => {
                        let span_pcm = self.model.codec.decode(frames)?;
                        pcm_24k.extend_from_slice(&span_pcm);
                    }
                    EpisodeAudioSegment::Silent(silent_count) => {
                        pcm_24k.resize(
                            pcm_24k.len() + silent_count * AUDIO_OUT_SAMPLES_PER_CHUNK,
                            0.0_f32,
                        );
                    }
                }
            }
            if let Some(out_path) = wav_out_path {
                write_wav_ieee_f32(out_path, &pcm_24k, AUDIO_OUT_SAMPLE_RATE)?;
                decoded_wav_str = Some(out_path.display().to_string());
            }
            pcm_24k_out = Some(pcm_24k);
        }

        Ok((
            EpisodePrediction {
                episode_id: ep.episode_id.clone(),
                chunks: pred_chunks,
                num_decoded_audio_frames: total_audio_frames,
                num_spoken_spans: spoken_indices.len(),
                decoded_audio_wav: decoded_wav_str,
                asr_transcript: None,
            },
            pcm_24k_out,
        ))
    }

    fn encode_live_prefix(&self, compacted_summary: Option<&str>) -> Result<Vec<u32>> {
        let mut ids = vec![self.tokens.bos_id];
        if !self.config.system_prompt.is_empty() {
            ids.extend(self.model.tokenizer.encode(&self.config.system_prompt)?);
        }
        if let Some(summary) = compacted_summary {
            let trimmed = summary.trim();
            if !trimmed.is_empty() {
                ids.push(self.tokens.compacted_summary_start_id);
                ids.extend(self.model.tokenizer.encode(trimmed)?);
            }
        }
        Ok(ids)
    }
}

/// Cumulative latency and silence-skip telemetry for an active `LiveDuplexSession`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LiveSessionStats {
    pub total_chunks: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub last_ms: f64,
    pub silent_chunks: usize,
    pub spoken_chunks: usize,
    pub speech_text_chunks: usize,
    pub speech_cont_chunks: usize,
    pub depth_calls: usize,
    pub depth_skips: usize,
    pub total_audio_frames: usize,
}

/// Output produced by one 160 ms `LiveDuplexSession::step_live_chunk` call.
#[derive(Clone, Debug)]
pub struct LiveChunkOutput {
    pub chunk_index: u64,
    pub decision: ChunkDecisionKind,
    pub spoken_text: String,
    pub background_actions: Vec<Value>,
    pub latency_ms: f64,
    /// Click-free streaming 24 kHz mono PCM for spoken chunks (`None` on `Silent`).
    pub audio_pcm_24k: Option<Vec<f32>>,
    /// Final 20 ms LiquidCodec overlap-add release tail flushed on the first `Silent` chunk
    /// immediately following a spoken span so utterance endings never click.
    pub audio_tail_pcm_24k: Option<Vec<f32>>,
    pub stats: LiveSessionStats,
}

struct LiveSessionState {
    cache: TextCache,
    feat_stream: AudioFeatureStream,
    enc_stream: AudioEncoderStream,
    codec_stream: Option<CodecStream>,
    codec_span_chunks: usize,
    last_audio_emb: Tensor<3>,
    audio_history: VecDeque<Vec<u32>>,
    rng: SplitMix64,
    chunk_index: u64,
    pending_chunk_end: bool,
    prev_was_spoken: bool,
    latencies_ms: Vec<f64>,
    silent_chunks: usize,
    spoken_chunks: usize,
    speech_text_chunks: usize,
    speech_cont_chunks: usize,
    depth_calls: usize,
    depth_skips: usize,
    total_audio_frames: usize,
}

/// Single-owner stateful live 160 ms full-duplex session backed by `Lfm3DuplexEngine`.
///
/// Designed to live on a single dedicated GPU worker thread so Metal/WGPU command submission
/// stays strictly serialized while HTTP handlers stay responsive.
pub struct LiveDuplexSession {
    engine: Lfm3DuplexEngine,
    state: Option<LiveSessionState>,
}

impl LiveDuplexSession {
    /// Creates a new live session wrapper owning `engine`. Call `start_session` before stepping
    /// (or `step_live_chunk` will lazily initialize a default session with no compacted summary).
    pub fn new(engine: Lfm3DuplexEngine) -> Self {
        Self {
            engine,
            state: None,
        }
    }

    pub fn engine(&self) -> &Lfm3DuplexEngine {
        &self.engine
    }

    /// Resets KV cache, streaming audio encoder (80 ms silence priming), LiquidCodec streaming
    /// overlap state, repetition history, and telemetry for a fresh live conversation.
    pub fn start_session(&mut self, compacted_summary: Option<&str>) -> Result<()> {
        self.start_session_with_seed(compacted_summary, None)
    }

    /// Resets the live session with an optional explicit PRNG seed override.
    pub fn start_session_with_seed(
        &mut self,
        compacted_summary: Option<&str>,
        seed_override: Option<u64>,
    ) -> Result<()> {
        let mut cache = self.engine.model.new_text_cache();
        let prefix_ids = self.engine.encode_live_prefix(compacted_summary)?;
        let prefix_emb = self.engine.model.text.embed_tokens(&prefix_ids)?;
        let _ = self
            .engine
            .model
            .text
            .forward_embeddings(prefix_emb, &mut cache)?;

        // Prime AudioFeatureStream + AudioEncoderStream with 80 ms (1,280 samples) silence
        // so the very first 160 ms live chunk emits 2 causal audio tokens immediately.
        let mut feat_stream = AudioFeatureStream::new();
        let mut enc_stream = self.engine.model.audio.new_stream();
        let prime_feats = feat_stream.push(&vec![0.0_f32; 1280], AUDIO_IN_SAMPLE_RATE, false)?;
        if prime_feats.frames > 0 {
            let prime_t = Tensor::from_data(
                TensorData::new(prime_feats.values, [1, 128, prime_feats.frames]),
                &self.engine.device,
            );
            let _ = self
                .engine
                .model
                .audio
                .encode_stream(Some(prime_t), &mut enc_stream, false)?;
        }

        let hidden_size = self.engine.model.text.hidden_size();
        let last_audio_emb = Tensor::<3>::zeros([1, 2, hidden_size], &self.engine.device)
            .cast(self.engine.precision.dtype());

        self.engine.sync_device()?;

        self.state = Some(LiveSessionState {
            cache,
            feat_stream,
            enc_stream,
            codec_stream: None,
            codec_span_chunks: 0,
            last_audio_emb,
            audio_history: VecDeque::new(),
            rng: SplitMix64::new(seed_override.unwrap_or(self.engine.config.seed)),
            chunk_index: 0,
            pending_chunk_end: false,
            prev_was_spoken: false,
            latencies_ms: Vec::with_capacity(256),
            silent_chunks: 0,
            spoken_chunks: 0,
            speech_text_chunks: 0,
            speech_cont_chunks: 0,
            depth_calls: 0,
            depth_skips: 0,
            total_audio_frames: 0,
        });
        Ok(())
    }

    /// Steps one 160 ms live full-duplex chunk on the configured device.
    ///
    /// - Validates `pcm_16k` is finite and `<= 2,560` samples, zero-padding short/empty slices
    ///   to exactly `2,560` samples (160 ms @ 16 kHz).
    /// - On `Silent`, performs strictly 0 `DepthDecoder` calls, returns `audio_pcm_24k: None`,
    ///   and flushes any pending 20 ms `LiquidCodec` overlap-add tail from the ending spoken span.
    /// - On `SpeechText` / `SpeechCont`, samples 2 frames via `DepthDecoder` and streams them
    ///   through the span's stateful `CodecStream` for click-free 24 kHz playback.
    pub fn step_live_chunk(
        &mut self,
        pcm_16k: &[f32],
        user_text: Option<&str>,
        external_payloads: &[ExternalPayload],
    ) -> Result<LiveChunkOutput> {
        if pcm_16k.len() > AUDIO_IN_SAMPLES_PER_CHUNK {
            return Err(DuplexError::Audio(format!(
                "live 16 kHz PCM chunk has {} samples, exceeding 160 ms max ({AUDIO_IN_SAMPLES_PER_CHUNK})",
                pcm_16k.len()
            )));
        }
        if pcm_16k.iter().any(|sample| !sample.is_finite()) {
            return Err(DuplexError::Audio(
                "live 16 kHz PCM chunk contains NaN or infinity".into(),
            ));
        }

        if self.state.is_none() {
            self.start_session(None)?;
        }
        let state = self
            .state
            .as_mut()
            .expect("live session state initialized above");

        let mut pcm_slice = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        if !pcm_16k.is_empty() {
            pcm_slice[..pcm_16k.len()].copy_from_slice(pcm_16k);
        }

        let hidden_size = self.engine.model.text.hidden_size();
        let layout = self.engine.config.layout;
        let is_compact = layout.is_compact();
        let action_stop_ids = self.engine.tokens.action_stop_ids(layout);
        let rep_window = self.engine.config.audio_repetition_window.max(1);
        let audio_sampling = AudioSampling {
            temperature: Some(self.engine.config.audio_temperature),
            top_k: None,
            repetition_penalty: self.engine.config.audio_repetition_penalty,
        };
        let empty_suppress: HashSet<u32> = HashSet::new();

        let chunk = DuplexChunk::new(
            state.chunk_index,
            InputSlot {
                audio_in_tokens: [0, 0],
                user_text: user_text
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
                context_text: None,
                external_payloads: external_payloads.to_vec(),
            },
            OutputSlot::silent(),
        );

        self.engine.sync_device()?;
        let t_chunk0 = Instant::now();

        // 1. Stream 160 ms 16 kHz PCM through AudioFeatureStream + AudioEncoderStream.
        let mbf = state
            .feat_stream
            .push(&pcm_slice, AUDIO_IN_SAMPLE_RATE, false)?;
        let chunk_a_emb = if mbf.frames > 0 {
            let feat_t = Tensor::from_data(
                TensorData::new(mbf.values, [1, 128, mbf.frames]),
                &self.engine.device,
            );
            let encoded = self.engine.model.audio.encode_stream(
                Some(feat_t),
                &mut state.enc_stream,
                false,
            )?;
            match encoded {
                Some(a_emb) => {
                    let a_emb = a_emb.cast(self.engine.precision.dtype());
                    let n_toks = a_emb.dims()[1];
                    if n_toks >= 2 {
                        a_emb.slice([0..1, 0..2, 0..hidden_size])
                    } else if n_toks == 1 {
                        Tensor::cat(
                            vec![
                                state
                                    .last_audio_emb
                                    .clone()
                                    .slice([0..1, 1..2, 0..hidden_size]),
                                a_emb,
                            ],
                            1,
                        )
                    } else {
                        state.last_audio_emb.clone()
                    }
                }
                None => state.last_audio_emb.clone(),
            }
        } else {
            state.last_audio_emb.clone()
        };
        state.last_audio_emb = chunk_a_emb.clone();

        // 2. Assemble chunk input embeddings with spliced AudioEncoder vectors.
        let (in_ids, rel_audio_pos) = self.engine.tokens.encode_chunk_input_ids(
            layout,
            &chunk,
            state.pending_chunk_end,
            |text| Ok(self.engine.model.tokenizer.encode(text)?),
        )?;
        state.pending_chunk_end = false;
        let in_embeds =
            self.engine
                .build_chunk_input_embeds(&in_ids, rel_audio_pos, chunk_a_emb)?;

        // 3. Single-pass LM prefill + 3-way decision (12-byte GPU readback).
        let h_in = self.engine.step_lm_last(in_embeds, &mut state.cache)?;
        let dec_vals = self
            .engine
            .select_logits(&h_in, &self.engine.decision_idx_gpu)?;
        let decision =
            self.engine
                .tokens
                .decide_chunk(layout, dec_vals[0], dec_vals[1], dec_vals[2]);

        let mut spoken_text = String::new();
        let mut raw_actions: Vec<String> = Vec::new();
        let mut audio_pcm_24k: Option<Vec<f32>> = None;
        let mut audio_tail_pcm_24k: Option<Vec<f32>> = None;

        if decision.is_silent() {
            state.audio_history.clear();
            state.prev_was_spoken = false;
            state.silent_chunks += 1;
            state.depth_skips += 1;

            // Flush any trailing 20 ms overlap-add tail from the just-finished spoken span.
            if let Some(mut codec_stream) = state.codec_stream.take() {
                let tail = self
                    .engine
                    .model
                    .codec
                    .decode_stream(&[], &mut codec_stream, true)?;
                if !tail.is_empty() {
                    audio_tail_pcm_24k = Some(tail);
                }
                state.codec_span_chunks = 0;
            }

            let h_s = self.engine.step_lm_last(
                self.engine.tok_embed(self.engine.tokens.silent_token_id)?,
                &mut state.cache,
            )?;
            let (nxt_id, _) = self.engine.argmax_token(&h_s, &empty_suppress)?;
            if nxt_id == self.engine.tokens.bg_action_id {
                raw_actions.push(
                    self.engine
                        .decode_background_action(&mut state.cache, action_stop_ids)?,
                );
            }
            if !is_compact {
                state.pending_chunk_end = true;
            }
        } else {
            state.spoken_chunks += 1;
            state.depth_calls += 1;
            match decision {
                ChunkDecisionKind::SpeechText => state.speech_text_chunks += 1,
                ChunkDecisionKind::SpeechCont => state.speech_cont_chunks += 1,
                ChunkDecisionKind::Silent => {}
            }

            let mut h_cur = if is_compact && decision == ChunkDecisionKind::SpeechCont {
                self.engine.step_lm_last(
                    self.engine
                        .tok_embed(self.engine.tokens.speech_cont_token_id)?,
                    &mut state.cache,
                )?
            } else {
                let spk_dec_id = if is_compact {
                    self.engine.tokens.speech_text_token_id
                } else {
                    self.engine.tokens.speech_token_id
                };
                let is_mid_burst = layout.is_onset_only() && state.prev_was_spoken;
                let end_delim_id = if is_mid_burst {
                    self.engine.tokens.mid_text_end_token_id
                } else {
                    self.engine.tokens.audio_start_id
                };
                let cur_suppress = if is_mid_burst {
                    &self.engine.suppress_text_mid
                } else {
                    &self.engine.suppress_text_onset
                };

                let mut h = self
                    .engine
                    .step_lm_last(self.engine.tok_embed(spk_dec_id)?, &mut state.cache)?;
                let mut gen_text_ids = Vec::new();
                let mut hit_end_delim = false;

                for _ in 0..self.engine.config.max_text_tokens_per_chunk {
                    let (tid, _) = self.engine.argmax_token(&h, cur_suppress)?;
                    if tid == end_delim_id {
                        hit_end_delim = true;
                        h = self
                            .engine
                            .step_lm_last(self.engine.tok_embed(end_delim_id)?, &mut state.cache)?;
                        break;
                    }
                    if tid == action_stop_ids[0] || tid == action_stop_ids[1] {
                        break;
                    }
                    gen_text_ids.push(tid);
                    h = self
                        .engine
                        .step_lm_last(self.engine.tok_embed(tid)?, &mut state.cache)?;
                }
                if !hit_end_delim {
                    h = self
                        .engine
                        .step_lm_last(self.engine.tok_embed(end_delim_id)?, &mut state.cache)?;
                }
                if !gen_text_ids.is_empty() {
                    spoken_text = self
                        .engine
                        .model
                        .tokenizer
                        .decode(&gen_text_ids, true)?
                        .trim()
                        .to_string();
                }
                h
            };

            state.prev_was_spoken = true;

            // Sample 2 real 12-codebook LiquidCodec frames (160 ms).
            let mut chunk_frames: Vec<Vec<u32>> = Vec::with_capacity(AUDIO_OUT_FRAMES_PER_CHUNK);
            for _ in 0..AUDIO_OUT_FRAMES_PER_CHUNK {
                let mut order: Vec<usize> = (0..self.engine.tokens.num_codebooks).collect();
                state.rng.shuffle(&mut order);
                let prior: Vec<Vec<u32>> = state.audio_history.iter().cloned().collect();
                let mut codes = self.engine.model.depth.sample_frame_with_history(
                    h_cur.clone().reshape([1, hidden_size]),
                    &order,
                    &self.engine.tokens.maskgit_schedule,
                    &prior,
                    audio_sampling,
                    || state.rng.next_f64(),
                )?;
                let max_speech_code = self.engine.tokens.audio_eos_code - 1;
                for c in &mut codes {
                    if *c > max_speech_code {
                        *c = max_speech_code;
                    }
                }
                state.audio_history.push_back(codes.clone());
                if state.audio_history.len() > rep_window {
                    state.audio_history.pop_front();
                }
                state.total_audio_frames += 1;
                let f_emb = self.engine.model.speech_frame_embedding(&codes)?;
                h_cur = self.engine.step_lm_last(f_emb, &mut state.cache)?;
                chunk_frames.push(codes);
            }

            // Check optional background action after the 2 audio frames.
            let post_vals = self
                .engine
                .select_logits(&h_cur, &self.engine.post_idx_gpu)?;
            if post_vals[0] >= post_vals[1] {
                raw_actions.push(
                    self.engine
                        .decode_background_action(&mut state.cache, action_stop_ids)?,
                );
            }
            if !is_compact {
                state.pending_chunk_end = true;
            }

            // Stream the 2 new frames through stateful LiquidCodec decoder (causal LFM layers +
            // exact Hann-squared STFT overlap-add across consecutive spoken chunks = zero clicks).
            if state.codec_span_chunks >= 2_000 {
                state.codec_stream = None;
                state.codec_span_chunks = 0;
            }
            let codec_stream = state
                .codec_stream
                .get_or_insert_with(|| self.engine.model.codec.new_stream());
            let pcm = self
                .engine
                .model
                .codec
                .decode_stream(&chunk_frames, codec_stream, false)?;
            state.codec_span_chunks += 1;
            audio_pcm_24k = Some(pcm);
        }

        self.engine.sync_device()?;
        let latency_ms = round3(t_chunk0.elapsed().as_secs_f64() * 1000.0);
        state.latencies_ms.push(latency_ms);

        let chunk_index = state.chunk_index;
        state.chunk_index += 1;

        let stats = LiveSessionStats {
            total_chunks: state.latencies_ms.len(),
            p50_ms: round3(percentile(&state.latencies_ms, 50.0)),
            p95_ms: round3(percentile(&state.latencies_ms, 95.0)),
            last_ms: latency_ms,
            silent_chunks: state.silent_chunks,
            spoken_chunks: state.spoken_chunks,
            speech_text_chunks: state.speech_text_chunks,
            speech_cont_chunks: state.speech_cont_chunks,
            depth_calls: state.depth_calls,
            depth_skips: state.depth_skips,
            total_audio_frames: state.total_audio_frames,
        };

        Ok(LiveChunkOutput {
            chunk_index,
            decision,
            spoken_text,
            background_actions: parse_background_actions(&raw_actions),
            latency_ms,
            audio_pcm_24k,
            audio_tail_pcm_24k,
            stats,
        })
    }
}

/// Transcribes a slice of `(episode_index, pcm_24k)` recordings using a freshly loaded,
/// unmodified frozen stock `LFM3-Omni-2B` checkpoint (`Perform ASR in Chinese.`).
pub fn transcribe_24k_batch_with_stock_lfm3(
    stock_model_dir: &Path,
    precision: Precision,
    device: &Device,
    recordings: &[(usize, Vec<f32>)],
    max_tokens: usize,
) -> Result<Vec<(usize, String)>> {
    if recordings.is_empty() {
        return Ok(Vec::new());
    }
    let stock_model = OmniModel::load(stock_model_dir, precision, device)?;
    let cancelled = AtomicBool::new(false);
    let mut results = Vec::with_capacity(recordings.len());
    for (ep_idx, pcm_24k) in recordings {
        let mut resampler = Resampler::new(AUDIO_OUT_SAMPLE_RATE, AUDIO_IN_SAMPLE_RATE)
            .map_err(|e| DuplexError::Audio(e.into()))?;
        let mut pcm_16k = resampler
            .push(pcm_24k, false)
            .map_err(|e| DuplexError::Audio(e.into()))?;
        pcm_16k.extend(
            resampler
                .push(&[], true)
                .map_err(|e| DuplexError::Audio(e.into()))?,
        );
        if pcm_16k.len() < 1600 {
            results.push((*ep_idx, String::new()));
            continue;
        }
        let prepared = stock_model.prepare_audio(&pcm_16k, AUDIO_IN_SAMPLE_RATE)?;
        let generated =
            stock_model.transcribe_audio(prepared, "Chinese", max_tokens, &cancelled, |_| true)?;
        let text = stock_model
            .tokenizer
            .decode(&generated.tokens, true)?
            .trim()
            .to_string();
        results.push((*ep_idx, text));
    }
    Ok(results)
}
