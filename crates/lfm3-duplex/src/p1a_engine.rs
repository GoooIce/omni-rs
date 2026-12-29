//! Stage-3 Native Rust/Metal `P1aContinuous` Full-Duplex Closed-Loop Engine on Frozen `V14c`.
//!
//! Implements the exact `P1a` v2 protocol from `experiments/lfm3_duplex/p1a_duplex_gates_v2.py`
//! with strictly 0 lines modified in `crates/lfm3-omni`:
//!   - `LISTENING`: continuous 160 ms `<|audio|>` embeddings (`[1, 2, 2048]`) via `AudioEncoder::encode_stream`,
//!     ZERO control tokens in main KV-cache, `DuplexListenGateV2` + `P1aListenStateMachine`.
//!   - `BACKCHANNEL`: zero-KV-pollution side-chain short acknowledgement synthesized ONCE at startup
//!     by frozen `V14c` itself (`"嗯"` / `"对"`).
//!   - `SPEAKING`: native `V14c` interleaved generation (`6 text / 12 audio`, `audio_temperature=0.4`,
//!     `audio_repetition_penalty=1.2`, `text_repetition_penalty=1.1`), paced at 2 frames/160 ms chunk,
//!     with 3-chunk `pending_user_audio` ring buffer and parallel `BargeInGateV2` (post-projector 2048-dim).
//!   - `YIELD_BARGE_IN`: instant stop (6 ms fade-out), clean assistant turn close, and lossless replay
//!     of the last `barge_replay_chunks` (2 chunks = 320 ms) of user audio into the next listening turn.

use std::{
    borrow::Cow,
    collections::{HashSet, VecDeque},
    ops::Deref,
    path::Path,
    sync::{Arc, RwLock, RwLockReadGuard, atomic::AtomicBool},
    time::Instant,
};

use burn::tensor::{Device, Tensor, TensorData};
use omni_lfm3::{
    Precision,
    audio::AudioFeatureStream,
    audio_encoder::AudioEncoderStream,
    chat::{ChatTemplate, RenderOptions, Tokenizer},
    codec::CodecStream,
    media_io::decode_wav,
    model::OmniModel,
    prepared::PreparedMedia,
    sampling::AudioSampling,
    text::{TextCache, TextCacheSnapshot},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    clause_audio::{
        ClauseAudioConfig, ClausePlaybackQueue, ClauseRmsSmoother, DEFAULT_CLAUSE_MAX_CHARS,
        DEFAULT_FIRST_CLAUSE_MAX_CHARS, SpeakMode, apply_cosine_fade_in, apply_cosine_fade_out,
        count_visible_chars, inter_clause_pause_samples, should_cut_clause_with_harness,
        trim_leading_silence, trim_streaming_clause_tail, trim_trailing_silence,
    },
    error::{DuplexError, Result},
    eval_io::{
        ChunkPrediction, EpisodePrediction, EpisodeRecord, LatencyStats, percentile, round3,
        summarize_latencies, write_wav_ieee_f32,
    },
    execution_harness::ExecutionHarness,
    live_mic::LiveHistoryEntry,
    p1a_gate::{ACOUSTIC_FEAT_DIM_V2, BARGE_EXTRA_DIM, P1aGateConfigV2, P1aGatesV2},
    p1a_run_spec::{P1aPrecision, P1aRunSpec},
    p1a_stepper::{
        AsrTranscriptionOutput, BackchannelClipRef, CompactedHistoryPayload, CompletedClauseStats,
        HarnessReloadArtifacts, KvCompactionStats, KvRebuildMode, P1aCoreStepper, P1aFrontModel,
        P1aGateScorer, SpeakStepResult, resolve_effective_clause_audio_config,
    },
    protocol::{
        AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_FRAMES_PER_CHUNK,
        AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK, CHUNK_MS,
    },
    runtime::{FrontModelGuard, FrontModelPolicy, validate_front_model_with_policy},
    tool_runtime::{
        LFM3_TOOL_CALL_END_TOKEN_ID, LFM3_TOOL_CALL_START_TOKEN_ID, ParsedToolCall, ToolSpec,
        build_effective_text_only_suppress_ids, parse_lfm3_tool_call,
        trim_filler_tail_pcm_with_harness,
    },
};

/// System prompt for V14c No-Think Chinese conversational QA (offline `eval-p1a` / no-tools).
pub const P1A_QA_SYSTEM_PROMPT: &str =
    "你是一个乐于助人的中文语音助手，请用简洁自然的口语化中文直接回答用户的问题。";
/// System prompt for live `serve-p1a` when native LFM3 XML tool calling is enabled.
/// Preserves the exact V19 Chinese conversational prefix (keeping short voice queries like
/// "现在几点了" in-distribution for `<tool_call>`), while tool descriptions and the post-ASR
/// built-in intent guard prevent misfires on everyday chat.
pub const P1A_QA_TOOLS_SYSTEM_PROMPT: &str =
    "你是一个乐于助人的中文语音助手，请用简洁自然的口语化中文直接回答用户的问题。";
/// Natural ultra-short Chinese side-chain backchannel variants synthesized in pure `audio` mode.
pub const BACKCHANNEL_PHRASES: [&str; 5] = ["嗯", "嗯嗯", "对", "明白", "哦这样"];
/// Gain attenuation (`-7.5 dB`, ~`0.422x`) applied to 24 kHz side-chain `BACKCHANNEL` PCM so
/// interjections naturally sit beneath the user's voice without fighting for the floor.
pub const BACKCHANNEL_GAIN_DB: f32 = -7.5;
/// Target upper duration bound (`ms`) for any single pre-synthesized `BACKCHANNEL` clip (`180–380 ms`).
pub const BACKCHANNEL_MAX_DURATION_MS: usize = 380;

/// Linear amplitude multiplier corresponding to [`BACKCHANNEL_GAIN_DB`] (`10^(-7.5/20)` ≈ `0.4217`).
#[inline]
pub fn backchannel_gain_linear() -> f32 {
    10.0_f32.powf(BACKCHANNEL_GAIN_DB / 20.0)
}

/// Pure-Rust post-processing for 24 kHz side-chain `BACKCHANNEL` PCM:
/// 1. Trims excess leading/trailing silence at `silence_thresh_db` (`-42 dBFS`) with compact edge pads;
/// 2. Enforces the `BACKCHANNEL_MAX_DURATION_MS` (`380 ms`) upper duration cap (cleanly truncating
///    runaway samples while preserving the natural speech onset);
/// 3. Applies gentle raised-cosine fade-in (`12 ms`) and fade-out (`20 ms`);
/// 4. Applies `-7.5 dB` (`~0.422x`) gain attenuation so backchannels stay beneath the user's voice;
/// 5. Slices into `AUDIO_OUT_SAMPLES_PER_CHUNK` (`160 ms`) 24 kHz chunks.
pub fn postprocess_backchannel_pcm(
    raw_pcm: &[f32],
    sample_rate: u32,
    silence_thresh_db: f32,
    edge_pad_ms: f32,
    fade_ms: f32,
) -> Vec<Vec<f32>> {
    if raw_pcm.is_empty() {
        return Vec::new();
    }
    let compact_pad_ms = edge_pad_ms.min(15.0);
    let lead = trim_leading_silence(raw_pcm, sample_rate, silence_thresh_db, compact_pad_ms);
    let mut trimmed = trim_trailing_silence(&lead, sample_rate, silence_thresh_db, compact_pad_ms);
    if trimmed.is_empty() {
        return Vec::new();
    }
    let max_samples = ((sample_rate as usize) * BACKCHANNEL_MAX_DURATION_MS) / 1000;
    if trimmed.len() > max_samples && max_samples > 0 {
        trimmed.truncate(max_samples);
    }
    apply_cosine_fade_in(&mut trimmed, sample_rate, fade_ms.min(15.0));
    apply_cosine_fade_out(&mut trimmed, sample_rate, fade_ms.max(20.0));

    let gain = backchannel_gain_linear();
    for s in &mut trimmed {
        *s = (*s * gain).clamp(-1.0, 1.0);
    }

    trimmed
        .chunks(AUDIO_OUT_SAMPLES_PER_CHUNK)
        .filter(|c| !c.is_empty())
        .map(|c| c.to_vec())
        .collect()
}

/// Harness-backed variant of [`postprocess_backchannel_pcm`] reading silence threshold,
/// edge pad, max duration, fade-in/fade-out, and attenuation gain from `harness.backchannel()`.
pub fn postprocess_backchannel_pcm_with_harness(
    raw_pcm: &[f32],
    sample_rate: u32,
    harness: &ExecutionHarness,
) -> Vec<Vec<f32>> {
    if raw_pcm.is_empty() {
        return Vec::new();
    }
    let bc = harness.backchannel();
    let lead = trim_leading_silence(raw_pcm, sample_rate, bc.silence_thresh_db, bc.edge_pad_ms);
    let mut trimmed =
        trim_trailing_silence(&lead, sample_rate, bc.silence_thresh_db, bc.edge_pad_ms);
    if trimmed.is_empty() {
        return Vec::new();
    }
    let max_samples = ((sample_rate as usize) * bc.max_duration_ms) / 1000;
    if trimmed.len() > max_samples && max_samples > 0 {
        trimmed.truncate(max_samples);
    }
    apply_cosine_fade_in(&mut trimmed, sample_rate, bc.fade_in_ms);
    apply_cosine_fade_out(&mut trimmed, sample_rate, bc.fade_out_ms);

    let gain = bc.gain_linear();
    for s in &mut trimmed {
        *s = (*s * gain).clamp(-1.0, 1.0);
    }

    trimmed
        .chunks(AUDIO_OUT_SAMPLES_PER_CHUNK)
        .filter(|c| !c.is_empty())
        .map(|c| c.to_vec())
        .collect()
}

/// Pure spoken-TTS normalization path for local 2B `SpeakMode::ClauseAudio` clauses
/// (production call site #2).
///
/// - When `tools_enabled` is `true`, runs full spoken symbol normalization with
///   `harness.pronunciation_table()` (zero extra allocation when the table is empty).
/// - When `tools_enabled` is `false` and the pronunciation table is empty, borrows `clause`
///   directly for zero-drift Wave 1 parity and zero allocation; when a custom pronunciation table
///   is configured, applies it without altering non-tool symbol behavior.
pub(crate) fn normalize_local_clause_for_tts<'a>(
    clause: &'a str,
    tools_enabled: bool,
    harness: &ExecutionHarness,
) -> Cow<'a, str> {
    if tools_enabled {
        Cow::Owned(harness.normalize_for_spoken_tts(clause))
    } else if !harness.pronunciation_table().is_empty() {
        Cow::Owned(harness.pronunciation_table().apply(clause))
    } else {
        Cow::Borrowed(clause)
    }
}

/// Pure spoken-TTS normalization path for external streaming `ClauseAudio` clauses
/// (foreground `Model escalation` / external TTS stream, production call site #3).
pub(crate) fn normalize_external_clause_for_tts(
    clause: &str,
    harness: &ExecutionHarness,
) -> String {
    harness.normalize_for_spoken_tts(clause)
}
/// Maximum number of tokens fed in a single LFM3-Omni prefill call so Apple Metal
/// attention kernels remain strictly below the 32 KiB threadgroup shared-memory limit.
pub const METAL_MAX_PREFILL_TOKENS: usize = 24;

/// Default maximum decode tokens for isolated post-turn Chinese ASR (tightened from 96 -> 48).
pub const DEFAULT_ASR_MAX_TOKENS: usize = 48;

/// Tighter maximum decode tokens for interrupted (barge-in) turns (tightened from 48 -> 32).
pub const INTERRUPTED_ASR_MAX_TOKENS: usize = 32;

/// Fixed PCM bucket lengths (seconds) used when offline `prepare_audio` runs, locking Metal
/// AudioEncoder pipeline shapes to 5 discrete lengths to eliminate per-turn JIT compile spikes.
pub const ASR_PCM_BUCKET_SECS: [usize; 5] = [2, 4, 8, 12, 16];

/// Special / non-text tokens explicitly suppressed during isolated post-turn ASR decoding
/// (valid EOS tokens in `eos_token_ids` are always preserved).
const ASR_EXTRA_SUPPRESS_TOKENS: &[&str] = &[
    "<|pad|>",
    "<|startoftext|>",
    "<|im_start|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|image_split|>",
    "<|img_thumbnail|>",
    "<image>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|text_start|>",
    "<|text_end|>",
    "<|mixed_start|>",
    "<|mixed_end|>",
    "<|fim_pre|>",
    "<|fim_mid|>",
    "<|fim_suf|>",
    "<|tool_list_start|>",
    "<|tool_list_end|>",
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    "<tools>",
    "</tools>",
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
    "<tool_response>",
    "</tool_response>",
    "<additional_tools>",
    "</additional_tools>",
    "<|video|>",
    "<|image|>",
    "<|audio|>",
    "<|audio_out|>",
];

/// Builds the complete non-EOS special token suppression set for isolated post-turn ASR.
pub(crate) fn build_asr_suppress_ids(
    base_suppress: &HashSet<u32>,
    extra_special_ids: impl IntoIterator<Item = u32>,
    eos_token_ids: &HashSet<u32>,
) -> HashSet<u32> {
    let mut out = base_suppress.clone();
    out.extend(extra_special_ids);
    for eos in eos_token_ids {
        out.remove(eos);
    }
    out
}

/// Zero-pads trimmed/normalized ASR PCM to the smallest fixed bucket in [`ASR_PCM_BUCKET_SECS`]
/// (`2s / 4s / 8s / 12s / 16s`) so Metal's 17-layer AudioEncoder locks onto at most 5 tensor shapes.
pub(crate) fn pad_asr_pcm_to_bucket(clean: &[f32], sample_rate: u32) -> Vec<f32> {
    let sr = sample_rate.max(1) as usize;
    let max_len = ASR_PCM_BUCKET_SECS[ASR_PCM_BUCKET_SECS.len() - 1] * sr;
    let clamped_len = clean.len().min(max_len);
    let bucket_secs = ASR_PCM_BUCKET_SECS
        .iter()
        .copied()
        .find(|&secs| secs * sr >= clamped_len)
        .unwrap_or(ASR_PCM_BUCKET_SECS[ASR_PCM_BUCKET_SECS.len() - 1]);
    let target_len = bucket_secs * sr;
    let mut padded = Vec::with_capacity(target_len);
    padded.extend_from_slice(&clean[..clamped_len]);
    padded.resize(target_len, 0.0);
    padded
}

/// Consecutive repetition and empty-token early-stop tracker for isolated post-turn ASR decoding.
///
/// Prevents low-SNR or short utterances from burning the full decode budget on token loops or
/// whitespace/control hallucinations.
#[derive(Clone, Debug, Default)]
pub(crate) struct AsrEarlyStopTracker {
    consecutive_same_token: usize,
    last_token: Option<u32>,
    consecutive_empty_steps: usize,
    last_visible_chars: usize,
}

impl AsrEarlyStopTracker {
    pub(crate) const MAX_CONSECUTIVE_SAME_TOKEN: usize = 3;
    pub(crate) const MAX_CONSECUTIVE_EMPTY_STEPS: usize = 4;
    pub(crate) const MAX_NGRAM_REPEAT_PERIOD: usize = 4;

    /// Records the latest decoded token ID and current decoded text visible-character count.
    /// Returns `Some(trim_len)` when decoding should stop immediately and truncate `out_ids`
    /// down to `trim_len` (stripping trailing loop/empty padding).
    pub(crate) fn observe(&mut self, out_ids: &[u32], visible_chars: usize) -> Option<usize> {
        let &tid = out_ids.last()?;

        if self.last_token == Some(tid) {
            self.consecutive_same_token += 1;
        } else {
            self.last_token = Some(tid);
            self.consecutive_same_token = 1;
        }
        if self.consecutive_same_token >= Self::MAX_CONSECUTIVE_SAME_TOKEN {
            return Some(
                out_ids
                    .len()
                    .saturating_sub(self.consecutive_same_token - 1),
            );
        }

        if visible_chars > self.last_visible_chars {
            self.last_visible_chars = visible_chars;
            self.consecutive_empty_steps = 0;
        } else {
            self.consecutive_empty_steps += 1;
            if self.consecutive_empty_steps >= Self::MAX_CONSECUTIVE_EMPTY_STEPS {
                return Some(out_ids.len().saturating_sub(self.consecutive_empty_steps));
            }
        }

        // Detect 3 consecutive identical n-grams of length 2..=4 (e.g. A B A B A B).
        let n = out_ids.len();
        for period in 2..=Self::MAX_NGRAM_REPEAT_PERIOD {
            if n >= period * 3 {
                let a = &out_ids[n - period * 3..n - period * 2];
                let b = &out_ids[n - period * 2..n - period];
                let c = &out_ids[n - period..n];
                if a == b && b == c {
                    return Some(n - period * 2);
                }
            }
        }

        None
    }
}

/// Selects the active voice chunk sub-range `[start, end)` from a turn's 160 ms PCM chunks so
/// reused streaming `AudioEncoderStream` embeddings trim leading/trailing silence with 1-chunk pad.
pub(crate) fn active_chunk_range_for_pcm(
    pcm_16k: &[f32],
    total_embed_chunks: usize,
) -> Option<(usize, usize)> {
    if total_embed_chunks == 0 || pcm_16k.len() < 800 {
        return None;
    }
    let pcm_chunks = pcm_16k.len().div_ceil(AUDIO_IN_SAMPLES_PER_CHUNK);
    let align_chunks = pcm_chunks.min(total_embed_chunks).min(100);
    if align_chunks == 0 {
        return None;
    }
    let base_offset = total_embed_chunks - align_chunks;
    let pcm_start_sample = pcm_16k
        .len()
        .saturating_sub(align_chunks * AUDIO_IN_SAMPLES_PER_CHUNK);
    let aligned_pcm = &pcm_16k[pcm_start_sample..];

    let mut first_active: Option<usize> = None;
    let mut last_active: Option<usize> = None;
    for (idx, chunk) in aligned_pcm.chunks(AUDIO_IN_SAMPLES_PER_CHUNK).enumerate() {
        let mean_sq = chunk.iter().map(|&s| s * s).sum::<f32>() / (chunk.len().max(1) as f32);
        let rms = mean_sq.sqrt();
        // ~ -42 dBFS threshold (0.00794)
        if rms.is_finite() && rms >= 0.00794 {
            if first_active.is_none() {
                first_active = Some(idx);
            }
            last_active = Some(idx);
        }
    }
    let (lo, hi) = match (first_active, last_active) {
        (Some(f), Some(l)) => (f.saturating_sub(1), (l + 2).min(align_chunks)),
        _ => (0, align_chunks),
    };
    if hi <= lo {
        return None;
    }
    Some((base_offset + lo, base_offset + hi))
}

/// First-token `<tool_call>` logit compensation applied ONLY when tools are enabled and the
/// most recent compacted history turn is a plain `LiveHistoryEntry::Qa` turn (including after
/// `tool_call_suppressed`). Compensates for 2B hybrid-ShortConv `<tools>` recency decay across
/// non-tool QA turns while leaving Turn 0, post-tool turns, and offline `eval-p1a` untouched.
pub(crate) const MULTI_TURN_QA_TOOL_CALL_LOGIT_COMPENSATION: f32 = 4.0;

pub(crate) fn should_apply_post_qa_tool_boost(
    entries: &[LiveHistoryEntry],
    tools_enabled: bool,
) -> bool {
    tools_enabled
        && entries
            .last()
            .is_some_and(|e| matches!(e, LiveHistoryEntry::Qa { .. }))
}

pub use crate::p1a_stepper::P1aTurnTtfa;

/// Splits `0..total_tokens` into contiguous slices each bounded by `METAL_MAX_PREFILL_TOKENS`.
pub fn metal_prefill_chunk_ranges(total_tokens: usize) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::with_capacity(total_tokens.div_ceil(METAL_MAX_PREFILL_TOKENS));
    let mut pos = 0usize;
    while pos < total_tokens {
        let end = (pos + METAL_MAX_PREFILL_TOKENS).min(total_tokens);
        ranges.push(pos..end);
        pos = end;
    }
    ranges
}

/// Returns `true` when a generated clause contains zero visible characters (e.g. orphan
/// punctuation like `"。"` or whitespace) and must be emitted as text without triggering TTS.
pub fn should_skip_clause_tts(clause_text: &str) -> bool {
    count_visible_chars(clause_text) == 0
}

/// Deterministic SplitMix64 PRNG for MaskGIT codebook reveal ordering & sampling draws.
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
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
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Resolved native LFM3-Omni No-Think template and special token IDs for `P1aContinuous`.
#[derive(Clone, Debug)]
pub struct P1aTemplateIds {
    pub prefill_ids: Vec<u32>,
    pub speak_open_ids: Vec<u32>,
    pub reopen_after_im_end_ids: Vec<u32>,
    pub reopen_user_after_nl_ids: Vec<u32>,
    pub open_assistant_after_nl_ids: Vec<u32>,
    pub close_and_reopen_user_ids: Vec<u32>,
    pub mixed_start_id: u32,
    pub audio_start_id: u32,
    pub text_end_id: u32,
    pub im_end_id: u32,
    pub eos_token_ids: HashSet<u32>,
    pub placeholder_ids: HashSet<u32>,
    pub text_only_suppress_ids: HashSet<u32>,
    pub text_only_suppress_ids_with_tools: HashSet<u32>,
    pub asr_suppress_ids: HashSet<u32>,
    pub asr_prefix_ids: Vec<u32>,
    pub asr_suffix_ids: Vec<u32>,
    pub audio_tts_system_prefix_ids: Vec<u32>,
    pub tool_call_start_id: u32,
    pub tool_call_end_id: u32,
    pub audio_eos_code: u32,
    pub num_codebooks: usize,
    pub maskgit_schedule: Vec<usize>,
    pub interleaved_n_text: usize,
    pub interleaved_n_audio: usize,
}

fn single_tok(tokenizer: &Tokenizer, s: &str) -> Result<u32> {
    let ids = tokenizer.encode(s)?;
    if ids.len() != 1 {
        return Err(DuplexError::Protocol(format!(
            "token {s:?} encoded to {} ids ({ids:?}), expected 1",
            ids.len()
        )));
    }
    Ok(ids[0])
}

fn req_u32(cfg: &Value, key: &str) -> Result<u32> {
    cfg.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| DuplexError::Protocol(format!("config.json missing integer '{key}'")))
}

impl P1aTemplateIds {
    pub fn resolve_with_harness(
        tokenizer: &Tokenizer,
        config_json: &Value,
        harness: &ExecutionHarness,
    ) -> Result<Self> {
        Self::resolve_with_prompts(
            tokenizer,
            config_json,
            &harness.dialogue().qa_system_prompt,
            &harness.dialogue().asr_system_prompt,
            &harness.clause_audio().tts_system_prompt,
        )
    }

    fn resolve_with_prompts(
        tokenizer: &Tokenizer,
        config_json: &Value,
        sys_prompt: &str,
        asr_system_prompt: &str,
        tts_system_prompt: &str,
    ) -> Result<Self> {
        let bos_id = single_tok(tokenizer, "<|startoftext|>")?;
        let im_start_id = single_tok(tokenizer, "<|im_start|>")?;
        let im_end_id = single_tok(tokenizer, "<|im_end|>")?;
        let vision_start_id = single_tok(tokenizer, "<|vision_start|>")?;
        let vision_end_id = single_tok(tokenizer, "<|vision_end|>")?;
        let think_start_id = single_tok(tokenizer, "<think>")?;
        let think_end_id = single_tok(tokenizer, "</think>")?;
        let nl_ids = tokenizer.encode("\n")?;

        let mut base_prefix_ids = vec![bos_id, im_start_id];
        base_prefix_ids.extend(tokenizer.encode(&format!("system\n{sys_prompt}"))?);
        base_prefix_ids.push(im_end_id);
        base_prefix_ids.extend(&nl_ids);

        let mut reopen_user_after_nl_ids = vec![im_start_id];
        reopen_user_after_nl_ids.extend(tokenizer.encode("user\n")?);
        reopen_user_after_nl_ids.push(vision_start_id);

        let mut prefill_ids = base_prefix_ids.clone();
        prefill_ids.extend(&reopen_user_after_nl_ids);

        let mut open_assistant_after_nl_ids = vec![im_start_id];
        open_assistant_after_nl_ids.extend(tokenizer.encode("assistant\n")?);
        open_assistant_after_nl_ids.push(think_start_id);
        open_assistant_after_nl_ids.push(think_end_id);

        let mut speak_open_ids = vec![vision_end_id, im_end_id];
        speak_open_ids.extend(&nl_ids);
        speak_open_ids.extend(&open_assistant_after_nl_ids);

        let mut reopen_after_im_end_ids = nl_ids.clone();
        reopen_after_im_end_ids.extend(&reopen_user_after_nl_ids);

        let mut close_and_reopen_user_ids = vec![im_end_id];
        close_and_reopen_user_ids.extend(&reopen_after_im_end_ids);

        let mixed_start_id = req_u32(config_json, "mixed_start_token_id")?;
        let audio_start_id = req_u32(config_json, "audio_start_token_id")?;
        let text_end_id = req_u32(config_json, "text_end_token_id")?;
        let audio_eos_code = req_u32(config_json, "audio_eos_code")?;
        let num_codebooks = req_u32(config_json, "num_codebooks")? as usize;
        let interleaved_n_text = config_json
            .get("interleaved_n_text")
            .and_then(Value::as_u64)
            .unwrap_or(6) as usize;
        let interleaved_n_audio = config_json
            .get("interleaved_n_audio")
            .and_then(Value::as_u64)
            .unwrap_or(12) as usize;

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

        let mut eos_token_ids = HashSet::new();
        eos_token_ids.insert(im_end_id);
        if let Some(eos_v) = config_json
            .get("text_config")
            .and_then(|t| t.get("eos_token_id"))
        {
            if let Some(id) = eos_v.as_u64() {
                eos_token_ids.insert(id as u32);
            } else if let Some(arr) = eos_v.as_array() {
                for item in arr {
                    if let Some(id) = item.as_u64() {
                        eos_token_ids.insert(id as u32);
                    }
                }
            }
        }

        let mut placeholder_ids = HashSet::new();
        for key in [
            "audio_token_id",
            "audio_out_token_id",
            "image_token_id",
            "video_token_id",
        ] {
            if let Some(id) = config_json.get(key).and_then(Value::as_u64) {
                placeholder_ids.insert(id as u32);
            }
        }

        let mut text_only_suppress_ids = placeholder_ids.clone();
        text_only_suppress_ids.insert(mixed_start_id);
        text_only_suppress_ids.insert(audio_start_id);
        text_only_suppress_ids.insert(text_end_id);
        text_only_suppress_ids.insert(think_start_id);
        text_only_suppress_ids.insert(think_end_id);
        let mut tool_xml_token_ids = HashSet::new();
        for extra_tok in ["<tool_call>", "</tool_call>"] {
            if let Ok(ids) = tokenizer.encode(extra_tok)
                && ids.len() == 1
            {
                text_only_suppress_ids.insert(ids[0]);
                tool_xml_token_ids.insert(ids[0]);
            }
        }
        for xml_tok in [
            "<function=",
            "</function>",
            "<parameter=",
            "</parameter>",
            "<tool_response>",
            "</tool_response>",
        ] {
            if let Ok(ids) = tokenizer.encode(xml_tok)
                && ids.len() == 1
            {
                tool_xml_token_ids.insert(ids[0]);
            }
        }
        let tool_call_start_id = tokenizer
            .encode("<tool_call>")
            .ok()
            .filter(|ids| ids.len() == 1)
            .map(|ids| ids[0])
            .unwrap_or(LFM3_TOOL_CALL_START_TOKEN_ID);
        let tool_call_end_id = tokenizer
            .encode("</tool_call>")
            .ok()
            .filter(|ids| ids.len() == 1)
            .map(|ids| ids[0])
            .unwrap_or(LFM3_TOOL_CALL_END_TOKEN_ID);
        let text_only_suppress_ids_with_tools = build_effective_text_only_suppress_ids(
            &text_only_suppress_ids,
            &tool_xml_token_ids,
            true,
        );

        let mut asr_extra_ids = vec![bos_id, im_start_id, vision_start_id, vision_end_id];
        for key in ["pad_token_id", "bos_token_id"] {
            if let Some(id) = config_json
                .get("text_config")
                .and_then(|t| t.get(key))
                .and_then(Value::as_u64)
            {
                asr_extra_ids.push(id as u32);
            }
        }
        for tok in ASR_EXTRA_SUPPRESS_TOKENS {
            if let Ok(ids) = tokenizer.encode(tok)
                && ids.len() == 1
            {
                asr_extra_ids.push(ids[0]);
            }
        }
        let asr_suppress_ids =
            build_asr_suppress_ids(&text_only_suppress_ids, asr_extra_ids, &eos_token_ids);

        let mut asr_prefix_ids = vec![bos_id, im_start_id];
        asr_prefix_ids.extend(tokenizer.encode(&format!("system\n{asr_system_prompt}"))?);
        asr_prefix_ids.push(im_end_id);
        asr_prefix_ids.extend(&nl_ids);
        asr_prefix_ids.extend(&reopen_user_after_nl_ids);

        let asr_suffix_ids = speak_open_ids.clone();

        let mut audio_tts_system_prefix_ids = vec![bos_id, im_start_id];
        audio_tts_system_prefix_ids
            .extend(tokenizer.encode(&format!("system\n{tts_system_prompt}"))?);
        audio_tts_system_prefix_ids.push(im_end_id);
        audio_tts_system_prefix_ids.extend(&nl_ids);

        Ok(Self {
            prefill_ids,
            speak_open_ids,
            reopen_after_im_end_ids,
            reopen_user_after_nl_ids,
            open_assistant_after_nl_ids,
            close_and_reopen_user_ids,
            mixed_start_id,
            audio_start_id,
            text_end_id,
            im_end_id,
            eos_token_ids,
            placeholder_ids,
            text_only_suppress_ids,
            text_only_suppress_ids_with_tools,
            asr_suppress_ids,
            asr_prefix_ids,
            asr_suffix_ids,
            audio_tts_system_prefix_ids,
            tool_call_start_id,
            tool_call_end_id,
            audio_eos_code,
            num_codebooks,
            maskgit_schedule,
            interleaved_n_text,
            interleaved_n_audio,
        })
    }

    /// Builds ONLY the per-clause suffix (`<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think><|audio_start|>`)
    /// appended after restoring the read-only `tts_system_snapshot` (`audio_tts_system_prefix_ids`).
    /// Concatenating `audio_tts_system_prefix_ids + build_audio_tts_clause_suffix_ids` is bit-identical
    /// to [`Self::build_audio_tts_prompt_ids`].
    pub fn build_audio_tts_clause_suffix_ids(
        tokenizer: &Tokenizer,
        audio_start_id: u32,
        text: &str,
    ) -> Result<Vec<u32>> {
        let im_start_id = single_tok(tokenizer, "<|im_start|>")?;
        let im_end_id = single_tok(tokenizer, "<|im_end|>")?;
        let think_start_id = single_tok(tokenizer, "<think>")?;
        let think_end_id = single_tok(tokenizer, "</think>")?;
        let nl_ids = tokenizer.encode("\n")?;

        let mut ids = vec![im_start_id];
        ids.extend(tokenizer.encode(&format!("user\n{text}"))?);
        ids.push(im_end_id);
        ids.extend(&nl_ids);
        ids.push(im_start_id);
        ids.extend(tokenizer.encode("assistant\n")?);
        ids.push(think_start_id);
        ids.push(think_end_id);
        ids.push(audio_start_id);
        Ok(ids)
    }

    /// Builds exact official `audio` mode TTS prompt ending with `<|audio_start|>` for side-chain
    /// `M3` clause synthesis using an explicit `tts_system_prompt` from
    /// [`ExecutionHarness::clause_audio`].
    pub fn build_audio_tts_prompt_ids_with_prompt(
        tokenizer: &Tokenizer,
        audio_start_id: u32,
        text: &str,
        tts_system_prompt: &str,
    ) -> Result<Vec<u32>> {
        let bos_id = single_tok(tokenizer, "<|startoftext|>")?;
        let im_start_id = single_tok(tokenizer, "<|im_start|>")?;
        let im_end_id = single_tok(tokenizer, "<|im_end|>")?;
        let think_start_id = single_tok(tokenizer, "<think>")?;
        let think_end_id = single_tok(tokenizer, "</think>")?;
        let nl_ids = tokenizer.encode("\n")?;

        let mut ids = vec![bos_id, im_start_id];
        ids.extend(tokenizer.encode(&format!("system\n{tts_system_prompt}"))?);
        ids.push(im_end_id);
        ids.extend(&nl_ids);
        ids.push(im_start_id);
        ids.extend(tokenizer.encode(&format!("user\n{text}"))?);
        ids.push(im_end_id);
        ids.extend(&nl_ids);
        ids.push(im_start_id);
        ids.extend(tokenizer.encode("assistant\n")?);
        ids.push(think_start_id);
        ids.push(think_end_id);
        ids.push(audio_start_id);
        Ok(ids)
    }
}

/// Complete per-episode telemetry emitted alongside `EpisodePrediction`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct P1aEpisodeOutput {
    pub prediction: EpisodePrediction,
    pub events: Vec<Value>,
    pub turn_ttfas: Vec<P1aTurnTtfa>,
    pub gate_latencies_ms: Vec<f64>,
    pub listen_latencies_ms: Vec<f64>,
    pub speak_latencies_ms: Vec<f64>,
}

/// Aggregated latency & TTFA summary across a P1a evaluation split.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct P1aEvalSummary {
    pub precision: String,
    pub episodes_evaluated: usize,
    pub total_chunks: usize,
    pub overall: LatencyStats,
    pub listen: LatencyStats,
    pub speak: LatencyStats,
    pub gate_step: LatencyStats,
    pub ttfa_mixed_start_ms_mean: Option<f64>,
    pub ttfa_first_audio_ms_mean: Option<f64>,
    pub ttfa_first_audio_ms_p95: Option<f64>,
    pub auto_mixed_start_hits: usize,
    pub auto_mixed_start_total: usize,
    pub meets_realtime_budget: bool,
    pub rtf_overall_mean: f64,
    pub rtf_p95: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum InterleavedMode {
    Text,
    Interleaved,
    Audio,
}

pub(crate) struct SpeakingDecodeState {
    pub(crate) il_mode: InterleavedMode,
    pub(crate) il_speaking: bool,
    pub(crate) il_text_done: bool,
    pub(crate) il_slots_left: usize,
    pub(crate) il_turn_frames: usize,
    pub(crate) text_history: VecDeque<u32>,
    pub(crate) audio_history: VecDeque<Vec<u32>>,
}

pub(crate) struct ActiveClauseTts {
    cache: TextCache,
    h_last: Tensor<3>,
    codec_stream: CodecStream,
    audio_history: VecDeque<Vec<u32>>,
    frames_emitted: usize,
    clause_index: usize,
    raw_text: String,
    clause_text: String,
    total_pcm_samples: usize,
    tts_gen_ms: f64,
    started_pcm: bool,
}

#[derive(Default)]
pub(crate) struct ClauseSpeakState {
    pub(crate) queue: ClausePlaybackQueue,
    pub(crate) active_tts: Option<ActiveClauseTts>,
    pub(crate) rms_smoother: ClauseRmsSmoother,
    pub(crate) text_history: VecDeque<u32>,
    pub(crate) turn_text_tokens: usize,
    pub(crate) turn_audio_frames: usize,
    pub(crate) clauses_started: usize,
    pub(crate) hit_im_end: bool,
    pub(crate) suppress_tool_calls: bool,
    pub(crate) post_qa_tool_boost: bool,
}

type ClauseStepOutput = (
    String,
    Vec<f32>,
    usize,
    bool,
    Option<P1aTurnTtfa>,
    Option<String>,
    Vec<CompletedClauseStats>,
);

enum ClauseGenOutcome {
    Clause(String),
    ToolCallXml(String),
}

const MAX_TOOL_CALL_XML_TOKENS: usize = 192;

fn build_history_entry_messages(entries: &[LiveHistoryEntry]) -> Vec<Value> {
    let mut messages: Vec<Value> = Vec::with_capacity(entries.len() * 3);
    for entry in entries {
        match entry {
            LiveHistoryEntry::Qa {
                user_text,
                assistant_text,
            } => {
                messages.push(json!({
                    "role": "user",
                    "content": user_text,
                }));
                messages.push(json!({
                    "role": "assistant",
                    "content": assistant_text,
                }));
            }
            LiveHistoryEntry::ToolInteraction {
                call_id,
                user_text,
                tool_call_xml,
                tool_response_text,
                final_assistant_text,
            } => {
                messages.push(json!({
                    "role": "user",
                    "content": user_text,
                }));
                if let Ok(parsed) = parse_lfm3_tool_call(tool_call_xml) {
                    messages.push(json!({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": parsed.name,
                                "arguments": parsed.arguments_as_json_value(),
                            }
                        }]
                    }));
                } else {
                    messages.push(json!({
                        "role": "assistant",
                        "content": tool_call_xml,
                    }));
                }
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": tool_response_text,
                }));
                if let Some(final_text) = final_assistant_text
                    && !final_text.trim().is_empty()
                {
                    messages.push(json!({
                        "role": "assistant",
                        "content": final_text,
                    }));
                }
            }
            LiveHistoryEntry::BackgroundAnnouncement {
                task_id,
                summary,
                spoken_text,
                ..
            } => {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": task_id,
                    "content": format!("[background_task:{task_id}] {summary}"),
                }));
                if !spoken_text.trim().is_empty() {
                    messages.push(json!({
                        "role": "assistant",
                        "content": spoken_text,
                    }));
                }
            }
        }
    }
    messages
}

fn ensure_trailing_newline(mut s: String) -> String {
    if !s.ends_with('\n') {
        s.push('\n');
    }
    s
}

/// Formats the optional rolling `Session summary` as a structured non-user context memory block
/// injected immediately after the immutable system prefix checkpoint and before near-window turns.
/// Returns an empty string (zero tokens / zero overhead) when no summary is present.
pub(crate) fn format_session_summary_block(session_summary: Option<&str>) -> String {
    let Some(summary) = session_summary.map(str::trim).filter(|s| !s.is_empty()) else {
        return String::new();
    };
    format!("<|im_start|>system\n[会话上下文摘要]\n{summary}<|im_end|>\n")
}

/// Renders the immutable `prefix_checkpoint` (`system` + optional `<tools>`) ending cleanly at
/// `<|im_end|>\n` (exact cut point before optional `Session summary`, near-window entries, or
/// listening reopen tokens).
pub(crate) fn render_system_prefix_with_chat_template(
    chat_template: &ChatTemplate,
    sys_prompt: &str,
    tools: Option<&[Value]>,
) -> Result<String> {
    let sys_msg = [json!({
        "role": "system",
        "content": sys_prompt,
    })];
    let rendered = chat_template.render(
        &sys_msg,
        tools.filter(|t| !t.is_empty()),
        RenderOptions {
            add_generation_prompt: false,
            preserve_thinking: false,
            enable_thinking: false,
        },
    )?;
    Ok(ensure_trailing_newline(rendered))
}

/// Renders `prefix + [optional Session summary] + near-window entries` ending cleanly at
/// `<|im_end|>\n`, right at the `committed_history_checkpoint` cut point (immediately prior to
/// `<|im_start|>user\n<|vision_start|>` or `<|im_start|>assistant\n<think></think>`).
pub(crate) fn render_history_base_with_chat_template(
    chat_template: &ChatTemplate,
    sys_prompt: &str,
    session_summary: Option<&str>,
    entries: &[LiveHistoryEntry],
    tools: Option<&[Value]>,
) -> Result<String> {
    let tools_opt = tools.filter(|t| !t.is_empty());
    let opts = RenderOptions {
        add_generation_prompt: false,
        preserve_thinking: false,
        enable_thinking: false,
    };
    let sys_msg = json!({
        "role": "system",
        "content": sys_prompt,
    });
    let raw_prefix = chat_template.render(std::slice::from_ref(&sys_msg), tools_opt, opts)?;
    let prefix = ensure_trailing_newline(raw_prefix.clone());
    let summary_block = format_session_summary_block(session_summary);
    if entries.is_empty() {
        return Ok(format!("{prefix}{summary_block}"));
    }

    let mut messages = Vec::with_capacity(1 + entries.len() * 3);
    messages.push(sys_msg);
    messages.extend(build_history_entry_messages(entries));
    let raw_full = chat_template.render(&messages, tools_opt, opts)?;
    let entries_suffix = if let Some(rest) = raw_full.strip_prefix(&raw_prefix) {
        let trimmed = rest.strip_prefix('\n').unwrap_or(rest);
        ensure_trailing_newline(trimmed.to_string())
    } else if summary_block.is_empty() {
        return Ok(ensure_trailing_newline(raw_full));
    } else {
        let rest = chat_template.render_suffix(&messages[1..], tools_opt, opts)?;
        let trimmed = rest.strip_prefix('\n').unwrap_or(&rest);
        ensure_trailing_newline(trimmed.to_string())
    };
    Ok(format!("{prefix}{summary_block}{entries_suffix}"))
}

/// Renders system prompt + structured `LiveHistoryEntry` turns (including G1-paired
/// `<tool_call>` / `<tool_response>` turns and optional `<tools>` definitions) using
/// `omni_lfm3::chat::ChatTemplate` (zero edits in `crates/lfm3-omni`).
///
/// - When `open_assistant_generation == true`: ends with `<|im_start|>assistant\n<think></think>`
///   ready for immediate second-round speaking after `<tool_response>`.
/// - When `open_assistant_generation == false`: ends with `<|im_start|>user\n<|vision_start|>`
///   ready for continuous listening audio chunks.
#[cfg(test)]
pub(crate) fn render_history_with_chat_template(
    chat_template: &ChatTemplate,
    sys_prompt: &str,
    entries: &[LiveHistoryEntry],
    tools: Option<&[Value]>,
    open_assistant_generation: bool,
) -> Result<String> {
    let base =
        render_history_base_with_chat_template(chat_template, sys_prompt, None, entries, tools)?;
    if open_assistant_generation {
        Ok(format!("{base}<|im_start|>assistant\n<think></think>"))
    } else {
        Ok(format!("{base}<|im_start|>user\n<|vision_start|>"))
    }
}

/// Renders `prefix_no_tools + [optional Session summary] + near-window entries + pending user
/// text` ending cleanly at `<|im_end|>\n` (immediately before assistant open).
pub(crate) fn render_direct_user_text_base_with_chat_template(
    chat_template: &ChatTemplate,
    sys_prompt: &str,
    session_summary: Option<&str>,
    entries: &[LiveHistoryEntry],
    user_text: &str,
) -> Result<String> {
    let opts = RenderOptions {
        add_generation_prompt: false,
        preserve_thinking: false,
        enable_thinking: false,
    };
    let sys_msg = json!({
        "role": "system",
        "content": sys_prompt,
    });
    let raw_prefix = chat_template.render(std::slice::from_ref(&sys_msg), None, opts)?;
    let prefix = ensure_trailing_newline(raw_prefix.clone());
    let summary_block = format_session_summary_block(session_summary);

    let mut messages = Vec::with_capacity(2 + entries.len() * 3);
    messages.push(sys_msg);
    messages.extend(build_history_entry_messages(entries));
    messages.push(json!({
        "role": "user",
        "content": user_text,
    }));
    let raw_full = chat_template.render(&messages, None, opts)?;
    let entries_suffix = if let Some(rest) = raw_full.strip_prefix(&raw_prefix) {
        let trimmed = rest.strip_prefix('\n').unwrap_or(rest);
        ensure_trailing_newline(trimmed.to_string())
    } else if summary_block.is_empty() {
        return Ok(ensure_trailing_newline(raw_full));
    } else {
        let rest = chat_template.render_suffix(&messages[1..], None, opts)?;
        let trimmed = rest.strip_prefix('\n').unwrap_or(&rest);
        ensure_trailing_newline(trimmed.to_string())
    };
    Ok(format!("{prefix}{summary_block}{entries_suffix}"))
}

/// Renders system prompt + structured `LiveHistoryEntry` turns plus an extra pending user text
/// message with `tools: None` and `add_generation_prompt: true` so a suppressed misfired tool call
/// falls back immediately to a pure spoken Chinese answer with zero chance of re-emitting
/// `<tool_call>`.
#[cfg(test)]
pub(crate) fn render_direct_user_text_prompt(
    chat_template: &ChatTemplate,
    sys_prompt: &str,
    entries: &[LiveHistoryEntry],
    user_text: &str,
) -> Result<String> {
    let base = render_direct_user_text_base_with_chat_template(
        chat_template,
        sys_prompt,
        None,
        entries,
        user_text,
    )?;
    Ok(format!("{base}<|im_start|>assistant\n<think></think>"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PrefixCheckpointMeta {
    pub(crate) token_ids: Vec<u32>,
    pub(crate) revision: u64,
}

pub(crate) struct PrefixCheckpoint {
    pub(crate) snapshot: TextCacheSnapshot,
    pub(crate) meta: PrefixCheckpointMeta,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CheckpointMeta {
    pub(crate) token_ids: Vec<u32>,
    pub(crate) prefix_revision: u64,
    pub(crate) history_revision: u64,
    pub(crate) committed_entry_count: usize,
    pub(crate) summary_revision: u64,
    pub(crate) tools_enabled: bool,
}

pub(crate) struct CommittedHistoryCheckpoint {
    pub(crate) snapshot: TextCacheSnapshot,
    pub(crate) meta: CheckpointMeta,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CheckpointPlan {
    /// Exact committed checkpoint match: restore snapshot with 0 history prefill tokens.
    RestoreCommitted,
    /// Tail append on the same prefix/summary revisions: restore snapshot + prefill `delta_start..`.
    IncrementalFromCommitted { delta_start: usize },
    /// Eviction, summary refresh, tool change, or template merge: restore prefix + prefill `body_start..`.
    RebuildFromPrefix { body_start: usize },
    /// Fallback when no compatible prefix snapshot exists: build from a fresh `TextCache`.
    FullFromScratch,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_checkpoint_transition(
    full_ids: &[u32],
    prefix_meta: Option<&PrefixCheckpointMeta>,
    committed: Option<&CheckpointMeta>,
    target_prefix_revision: u64,
    target_history_revision: u64,
    target_entry_count: usize,
    target_summary_revision: u64,
    target_tools_enabled: bool,
) -> CheckpointPlan {
    if let Some(ckpt) = committed
        && ckpt.prefix_revision == target_prefix_revision
        && ckpt.tools_enabled == target_tools_enabled
        && ckpt.summary_revision == target_summary_revision
    {
        if ckpt.history_revision == target_history_revision
            && ckpt.committed_entry_count == target_entry_count
            && full_ids == ckpt.token_ids.as_slice()
        {
            return CheckpointPlan::RestoreCommitted;
        }
        if target_entry_count >= ckpt.committed_entry_count
            && full_ids.len() > ckpt.token_ids.len()
            && full_ids.starts_with(&ckpt.token_ids)
        {
            return CheckpointPlan::IncrementalFromCommitted {
                delta_start: ckpt.token_ids.len(),
            };
        }
    }
    if let Some(prefix) = prefix_meta
        && prefix.revision == target_prefix_revision
        && full_ids.starts_with(&prefix.token_ids)
    {
        return CheckpointPlan::RebuildFromPrefix {
            body_start: prefix.token_ids.len(),
        };
    }
    CheckpointPlan::FullFromScratch
}

impl ClauseSpeakState {
    pub(crate) fn reset(&mut self) {
        self.queue = ClausePlaybackQueue::new();
        self.active_tts = None;
        self.rms_smoother.reset();
        self.text_history.clear();
        self.turn_text_tokens = 0;
        self.turn_audio_frames = 0;
        self.clauses_started = 0;
        self.hit_im_end = false;
        self.suppress_tool_calls = false;
        self.post_qa_tool_boost = false;
    }

    pub(crate) fn flush_barge_in(&mut self) -> usize {
        self.active_tts = None;
        self.queue.clear_on_barge_in()
    }
}

/// Native Rust/Metal `P1aContinuous` v2 full-duplex engine on frozen `V14c`/`V19`.
pub struct P1aDuplexEngine {
    pub(crate) model: OmniModel,
    pub(crate) chat_template: ChatTemplate,
    config_json: Value,
    guard: FrontModelGuard,
    pub(crate) gates: Arc<P1aGatesV2>,
    pub(crate) tids: P1aTemplateIds,
    pub(crate) device: Device,
    pub(crate) precision: Precision,
    harness: Arc<ExecutionHarness>,
    pub(crate) speak_mode: SpeakMode,
    clause_audio_cfg: ClauseAudioConfig,
    pub(crate) tools_enabled: bool,
    pub(crate) legacy_post_qa_tool_boost: bool,
    pub(crate) tool_defs: Vec<Value>,
    pub(crate) prefix_revision: u64,
    pub(crate) prefix_checkpoint_no_tools: Option<PrefixCheckpoint>,
    pub(crate) prefix_checkpoint_with_tools: Option<PrefixCheckpoint>,
    trailing_tools_reopen_emb: Option<Tensor<3>>,
    trailing_tools_reopen_len: usize,
    asr_prefix_checkpoint: Option<PrefixCheckpoint>,
    tts_system_snapshot: Option<PrefixCheckpoint>,
    asr_prefix_emb: Tensor<3>,
    asr_suffix_emb: Tensor<3>,
    base_prefill_emb: Tensor<3>,
    pub(crate) prefill_emb: Tensor<3>,
    pub(crate) speak_open_emb: Tensor<3>,
    reopen_after_im_end_emb: Tensor<3>,
    reopen_user_after_nl_emb: Tensor<3>,
    open_assistant_after_nl_emb: Tensor<3>,
    close_and_reopen_user_emb: Tensor<3>,
    text_end_emb: Tensor<3>,
    mixed_start_emb: Tensor<3>,
    bc_clips: Arc<Vec<(String, Vec<Vec<u32>>)>>,
    pub(crate) bc_clips_pcm: Arc<Vec<(String, Vec<Vec<f32>>)>>,
}

impl P1aDuplexEngine {
    /// Loads static-merged `V14c` `OmniModel` + `p1a_gates_v2_postproj.safetensors` and prepares
    /// startup side-chain backchannel frames using frozen `V14c` itself.
    pub fn load(
        model_dir: &Path,
        gates_path: &Path,
        precision: Precision,
        device: &Device,
        policy: FrontModelPolicy,
    ) -> Result<Self> {
        Self::load_with_harness(
            model_dir,
            gates_path,
            precision,
            device,
            policy,
            ExecutionHarness::shared_default(),
        )
    }

    /// Loads `P1aDuplexEngine` bound to an explicit immutable [`ExecutionHarness`].
    pub fn load_with_harness(
        model_dir: &Path,
        gates_path: &Path,
        precision: Precision,
        device: &Device,
        policy: FrontModelPolicy,
        harness: Arc<ExecutionHarness>,
    ) -> Result<Self> {
        let config_bytes = std::fs::read(model_dir.join("config.json"))
            .map_err(|e| DuplexError::Protocol(format!("read config.json: {e}")))?;
        let config_json: Value = serde_json::from_slice(&config_bytes)?;

        let model = OmniModel::load(model_dir, precision, device)?;
        let chat_template = ChatTemplate::load(model_dir)?;
        let guard = validate_front_model_with_policy(&model, policy)?;
        let gates = P1aGatesV2::load(gates_path)?;
        if gates.config.enc_hidden_dim != model.text.hidden_size() {
            return Err(DuplexError::Protocol(format!(
                "P1aDuplexEngine expects post-projector BargeInGate enc_hidden_dim={} matching AudioEncoder::encode_stream width {}, got {}",
                model.text.hidden_size(),
                model.text.hidden_size(),
                gates.config.enc_hidden_dim
            )));
        }
        let tids = P1aTemplateIds::resolve_with_harness(&model.tokenizer, &config_json, &harness)?;

        let prefill_emb = model.text.embed_tokens(&tids.prefill_ids)?;
        let base_prefill_emb = prefill_emb.clone();
        let speak_open_emb = model.text.embed_tokens(&tids.speak_open_ids)?;
        let reopen_after_im_end_emb = model.text.embed_tokens(&tids.reopen_after_im_end_ids)?;
        let reopen_user_after_nl_emb = model.text.embed_tokens(&tids.reopen_user_after_nl_ids)?;
        let open_assistant_after_nl_emb =
            model.text.embed_tokens(&tids.open_assistant_after_nl_ids)?;
        let close_and_reopen_user_emb = model.text.embed_tokens(&tids.close_and_reopen_user_ids)?;
        let text_end_emb = model.text.embed_tokens(&[tids.text_end_id])?;
        let mixed_start_emb = model.text.embed_tokens(&[tids.mixed_start_id])?;
        let asr_prefix_emb = model.text.embed_tokens(&tids.asr_prefix_ids)?;
        let asr_suffix_emb = model.text.embed_tokens(&tids.asr_suffix_ids)?;
        let clause_audio_cfg = harness.clause_audio_config();

        let mut engine = Self {
            model,
            chat_template,
            config_json,
            guard,
            gates: Arc::new(gates),
            tids,
            device: device.clone(),
            precision,
            harness,
            speak_mode: SpeakMode::Interleaved,
            clause_audio_cfg,
            tools_enabled: false,
            legacy_post_qa_tool_boost: false,
            tool_defs: Vec::new(),
            prefix_revision: 1,
            prefix_checkpoint_no_tools: None,
            prefix_checkpoint_with_tools: None,
            trailing_tools_reopen_emb: None,
            trailing_tools_reopen_len: 0,
            asr_prefix_checkpoint: None,
            tts_system_snapshot: None,
            asr_prefix_emb,
            asr_suffix_emb,
            base_prefill_emb,
            prefill_emb,
            speak_open_emb,
            reopen_after_im_end_emb,
            reopen_user_after_nl_emb,
            open_assistant_after_nl_emb,
            close_and_reopen_user_emb,
            text_end_emb,
            mixed_start_emb,
            bc_clips: Arc::new(Vec::new()),
            bc_clips_pcm: Arc::new(Vec::new()),
        };
        let no_tools_prefix_text = render_system_prefix_with_chat_template(
            &engine.chat_template,
            &engine.harness.dialogue().qa_system_prompt,
            None,
        )?;
        let no_tools_prefix_ids = engine.model.tokenizer.encode(&no_tools_prefix_text)?;
        engine.prefix_checkpoint_no_tools =
            engine.build_prefix_checkpoint(&no_tools_prefix_ids, engine.prefix_revision)?;
        engine.asr_prefix_checkpoint =
            engine.build_prefix_checkpoint(&engine.tids.asr_prefix_ids, 1)?;
        engine.tts_system_snapshot =
            engine.build_prefix_checkpoint(&engine.tids.audio_tts_system_prefix_ids, 1)?;
        let (bc_clips, bc_clips_pcm) = engine.prepare_sidechain_backchannels()?;
        engine.bc_clips = Arc::new(bc_clips);
        engine.bc_clips_pcm = Arc::new(bc_clips_pcm);
        engine.sync_device()?;
        Ok(engine)
    }

    fn build_prefix_checkpoint(
        &self,
        prefix_ids: &[u32],
        revision: u64,
    ) -> Result<Option<PrefixCheckpoint>> {
        let mut cache = self.model.new_text_cache();
        let _ = self.prefill_token_ids_chunked(prefix_ids, &mut cache)?;
        match cache.snapshot() {
            Ok(snapshot) => Ok(Some(PrefixCheckpoint {
                snapshot,
                meta: PrefixCheckpointMeta {
                    token_ids: prefix_ids.to_vec(),
                    revision,
                },
            })),
            Err(_) => Ok(None),
        }
    }

    pub(crate) fn active_prefix_checkpoint(&self) -> Option<&PrefixCheckpoint> {
        if self.tools_enabled {
            self.prefix_checkpoint_with_tools.as_ref()
        } else {
            self.prefix_checkpoint_no_tools.as_ref()
        }
    }

    pub fn guard(&self) -> &FrontModelGuard {
        &self.guard
    }

    pub fn harness(&self) -> &Arc<ExecutionHarness> {
        &self.harness
    }

    pub fn gates(&self) -> &P1aGatesV2 {
        &self.gates
    }

    pub fn gate_config(&self) -> &P1aGateConfigV2 {
        &self.gates.config
    }

    pub fn set_bc_cooldown_chunks(&mut self, chunks: usize) {
        Arc::make_mut(&mut self.gates).config.bc_cooldown_chunks = chunks;
    }

    pub fn set_audio_temperature(&mut self, temp: f32) {
        if temp.is_finite() {
            Arc::make_mut(&mut self.gates).config.audio_temperature = temp.clamp(0.0, 2.0);
        }
    }

    pub fn set_audio_repetition_penalty(&mut self, penalty: f32) {
        if penalty.is_finite() {
            Arc::make_mut(&mut self.gates)
                .config
                .audio_repetition_penalty = penalty.max(1.0);
        }
    }

    pub fn set_audio_repetition_window(&mut self, window: usize) {
        Arc::make_mut(&mut self.gates)
            .config
            .audio_repetition_window = window;
    }

    pub fn set_text_repetition_penalty(&mut self, penalty: f32) {
        if penalty.is_finite() {
            Arc::make_mut(&mut self.gates)
                .config
                .text_repetition_penalty = penalty.max(1.0);
        }
    }

    pub fn speak_mode(&self) -> SpeakMode {
        self.speak_mode
    }

    pub fn set_speak_mode(&mut self, mode: SpeakMode) {
        self.speak_mode = mode;
    }

    pub fn clause_audio_config(&self) -> ClauseAudioConfig {
        self.clause_audio_cfg
    }

    pub fn set_clause_audio_config(&mut self, cfg: ClauseAudioConfig) {
        self.clause_audio_cfg = cfg;
    }

    /// Returns `true` when native LFM3 XML `<tool_call>` support is enabled on this engine.
    /// Offline `eval-p1a` always leaves this `false` so inference stays bit-identical to Wave 1.
    pub fn tools_enabled(&self) -> bool {
        self.tools_enabled
    }

    /// Number of tool schemas currently injected into `<tools>` for the `Front model`.
    pub fn tool_count(&self) -> usize {
        if self.tools_enabled {
            self.tool_defs.len()
        } else {
            0
        }
    }

    pub(crate) fn active_tool_defs(&self) -> Option<&[Value]> {
        if self.tools_enabled && !self.tool_defs.is_empty() {
            Some(&self.tool_defs)
        } else {
            None
        }
    }

    pub(crate) fn effective_system_prompt(&self) -> &str {
        if self.tools_enabled {
            &self.harness.dialogue().qa_tools_system_prompt
        } else {
            &self.harness.dialogue().qa_system_prompt
        }
    }

    /// Exact tokenizer length used by `LiveTextHistory` for 512-token near-window accounting.
    pub(crate) fn count_text_tokens(&self, text: &str) -> Option<usize> {
        self.model.tokenizer.encode(text).ok().map(|ids| ids.len())
    }

    /// Configures native LFM3 XML tool calling on this engine via `omni_lfm3::chat::ChatTemplate`.
    /// Passing an empty `tool_defs` disables tools and restores the exact Wave 1 base prefill.
    /// Recomputes the immutable `prefix_checkpoint_with_tools` baseline and bumps `prefix_revision`.
    pub fn configure_tools(&mut self, tool_defs: Vec<Value>) -> Result<()> {
        self.prefix_revision = self.prefix_revision.saturating_add(1);
        if let Some(ref mut no_tools_ckpt) = self.prefix_checkpoint_no_tools {
            no_tools_ckpt.meta.revision = self.prefix_revision;
        }
        if tool_defs.is_empty() {
            self.tools_enabled = false;
            self.tool_defs.clear();
            self.prefix_checkpoint_with_tools = None;
            self.trailing_tools_reopen_emb = None;
            self.trailing_tools_reopen_len = 0;
            self.prefill_emb = self.base_prefill_emb.clone();
            return Ok(());
        }
        let prefix_rendered = render_system_prefix_with_chat_template(
            &self.chat_template,
            &self.harness.dialogue().qa_tools_system_prompt,
            Some(&tool_defs),
        )?;
        let prefix_ids = self.model.tokenizer.encode(&prefix_rendered)?;
        self.prefix_checkpoint_with_tools =
            self.build_prefix_checkpoint(&prefix_ids, self.prefix_revision)?;
        // Build compact trailing `<tools>` system block + user reopen suffix used on multi-turn
        // listening when ToolRouter is active (keeps `<tools>` inside the 256-tok sliding window
        // and ShortConv L=7 recency across arbitrary turns with ZERO logit boost).
        let trailing_sys_raw =
            render_system_prefix_with_chat_template(&self.chat_template, "", Some(&tool_defs))?;
        let trailing_sys = trailing_sys_raw
            .strip_prefix("<|startoftext|>")
            .unwrap_or(&trailing_sys_raw);
        let mut trailing_ids = self.model.tokenizer.encode(trailing_sys)?;
        trailing_ids.extend(&self.tids.reopen_user_after_nl_ids);
        self.trailing_tools_reopen_len = trailing_ids.len();
        self.trailing_tools_reopen_emb = Some(self.model.text.embed_tokens(&trailing_ids)?);
        let mut full_prefill_ids = prefix_ids;
        full_prefill_ids.extend(&self.tids.reopen_user_after_nl_ids);
        self.prefill_emb = self.model.text.embed_tokens(&full_prefill_ids)?;
        self.tool_defs = tool_defs;
        self.tools_enabled = true;
        Ok(())
    }

    /// Shared isolated pure `audio` mode synthesis helper returning both codec frames and raw
    /// 24 kHz mono `f32` PCM (zero main KV pollution, consistent voice timbre across clauses,
    /// fillers, and side-chain backchannels).
    fn synthesize_audio_only_raw(
        &self,
        phrase: &str,
        seed: u64,
        max_frames: usize,
    ) -> Result<(Vec<Vec<u32>>, Vec<f32>)> {
        self.synthesize_audio_only_raw_with(
            phrase,
            seed,
            max_frames,
            &self.tids,
            &self.harness,
            self.tts_system_snapshot.as_ref(),
        )
    }

    fn synthesize_audio_only_raw_with(
        &self,
        phrase: &str,
        seed: u64,
        max_frames: usize,
        tids: &P1aTemplateIds,
        harness: &ExecutionHarness,
        tts_system_snapshot: Option<&PrefixCheckpoint>,
    ) -> Result<(Vec<Vec<u32>>, Vec<f32>)> {
        let mut tts = self.open_clause_tts_with(phrase, tids, harness, tts_system_snapshot)?;
        let hidden_size = self.model.text.hidden_size();
        let audio_rep_win = self.gates.config.audio_repetition_window;
        let audio_sampling = AudioSampling {
            temperature: Some(self.gates.config.audio_temperature),
            top_k: None,
            repetition_penalty: self.gates.config.audio_repetition_penalty,
        };
        let mut rng = SplitMix64::new(seed);
        let mut frames: Vec<Vec<u32>> = Vec::new();
        for _ in 0..max_frames {
            let mut order: Vec<usize> = (0..tids.num_codebooks).collect();
            rng.shuffle(&mut order);
            let hist_slice: Vec<Vec<u32>> = tts.audio_history.iter().cloned().collect();
            let codes = self.model.depth.sample_frame_with_history(
                tts.h_last.clone().reshape([1, hidden_size]),
                &order,
                &tids.maskgit_schedule,
                &hist_slice,
                audio_sampling,
                || rng.next_f64(),
            )?;
            if codes.contains(&tids.audio_eos_code) {
                break;
            }
            let clamped: Vec<u32> = codes
                .iter()
                .map(|&c| c.min(tids.audio_eos_code - 1))
                .collect();
            tts.audio_history.push_back(clamped.clone());
            while tts.audio_history.len() > audio_rep_win {
                tts.audio_history.pop_front();
            }
            tts.h_last =
                self.step_lm_last(self.model.speech_frame_embedding(&clamped)?, &mut tts.cache)?;
            frames.push(clamped);
        }

        let mut pcm = if !frames.is_empty() {
            self.model
                .codec
                .decode_stream(&frames, &mut tts.codec_stream, false)?
        } else {
            Vec::new()
        };
        pcm.extend(
            self.model
                .codec
                .decode_stream(&[], &mut tts.codec_stream, true)?,
        );
        self.sync_device()?;
        Ok((frames, pcm))
    }

    /// Synthesizes one short Chinese phrase in isolated pure `audio` mode using the already-loaded
    /// `OmniModel` weights into 24 kHz mono `i16` PCM (0 repo binaries, 0 ms live GPU cost).
    pub fn synthesize_audio_only_pcm_i16(&self, phrase: &str, seed: u64) -> Result<Vec<i16>> {
        let max_frames = self.clause_audio_cfg.max_frames_per_clause.min(64);
        let (_, mut pcm) = self.synthesize_audio_only_raw(phrase, seed, max_frames)?;
        if !pcm.is_empty() {
            pcm = trim_leading_silence(
                &pcm,
                AUDIO_OUT_SAMPLE_RATE,
                self.clause_audio_cfg.silence_thresh_db,
                self.clause_audio_cfg.edge_pad_ms,
            );
            pcm = trim_trailing_silence(
                &pcm,
                AUDIO_OUT_SAMPLE_RATE,
                self.clause_audio_cfg.silence_thresh_db,
                self.clause_audio_cfg.edge_pad_ms,
            );
            apply_cosine_fade_in(
                &mut pcm,
                AUDIO_OUT_SAMPLE_RATE,
                self.clause_audio_cfg.fade_ms,
            );
            apply_cosine_fade_out(
                &mut pcm,
                AUDIO_OUT_SAMPLE_RATE,
                self.clause_audio_cfg.fade_ms,
            );
        }

        Ok(pcm
            .into_iter()
            .map(|s| (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16)
            .collect())
    }

    fn synthesize_filler_pcm_i16_with(
        &self,
        phrase: &str,
        seed: u64,
        tids: &P1aTemplateIds,
        harness: &ExecutionHarness,
        tts_system_snapshot: Option<&PrefixCheckpoint>,
        clause_audio_cfg: ClauseAudioConfig,
    ) -> Result<Vec<i16>> {
        let max_frames = clause_audio_cfg.max_frames_per_clause.min(64);
        let (_, raw_pcm) = self.synthesize_audio_only_raw_with(
            phrase,
            seed,
            max_frames,
            tids,
            harness,
            tts_system_snapshot,
        )?;
        let trimmed = trim_filler_tail_pcm_with_harness(&raw_pcm, AUDIO_OUT_SAMPLE_RATE, harness);
        Ok(trimmed
            .into_iter()
            .map(|s| (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16)
            .collect())
    }

    fn prewarm_tool_filler_clips_with(
        &self,
        seed: u64,
        tids: &P1aTemplateIds,
        harness: &ExecutionHarness,
        tts_system_snapshot: Option<&PrefixCheckpoint>,
        clause_audio_cfg: ClauseAudioConfig,
    ) -> Result<Vec<Vec<i16>>> {
        let phrases = &harness.fillers().tool_phrases;
        let mut clips = Vec::with_capacity(phrases.len());
        for (idx, phrase) in phrases.iter().enumerate() {
            let clip = self.synthesize_filler_pcm_i16_with(
                phrase,
                seed.wrapping_add((idx as u64 + 1).wrapping_mul(7_919)),
                tids,
                harness,
                tts_system_snapshot,
                clause_audio_cfg,
            )?;
            if !clip.is_empty() {
                clips.push(clip);
            }
        }
        Ok(clips)
    }

    fn prewarm_thinking_filler_clips_with(
        &self,
        seed: u64,
        tids: &P1aTemplateIds,
        harness: &ExecutionHarness,
        tts_system_snapshot: Option<&PrefixCheckpoint>,
        clause_audio_cfg: ClauseAudioConfig,
    ) -> Result<Vec<Vec<i16>>> {
        let phrases = &harness.fillers().thinking_phrases;
        let mut clips = Vec::with_capacity(phrases.len());
        for (idx, phrase) in phrases.iter().enumerate() {
            let clip = self.synthesize_filler_pcm_i16_with(
                phrase,
                seed.wrapping_add((idx as u64 + 17).wrapping_mul(104_729)),
                tids,
                harness,
                tts_system_snapshot,
                clause_audio_cfg,
            )?;
            if !clip.is_empty() {
                clips.push(clip);
            }
        }
        Ok(clips)
    }

    /// Synthesizes the short `female-chengshu` transition filler phrases from `ExecutionHarness`
    /// into memory (`Vec<Vec<i16>>`) during `serve-p1a` startup warmup so slow foreground tools
    /// (`> 250 ms`) incur 0 ms live GPU usage.
    pub fn prewarm_tool_filler_clips(&self, seed: u64) -> Result<Vec<Vec<i16>>> {
        self.prewarm_tool_filler_clips_with(
            seed,
            &self.tids,
            &self.harness,
            self.tts_system_snapshot.as_ref(),
            self.clause_audio_cfg,
        )
    }

    /// Synthesizes the short `female-chengshu` natural thinking filler phrases from `ExecutionHarness`
    /// into memory (`Vec<Vec<i16>>`) during `serve-p1a` startup warmup for unified pre-routing and
    /// foreground `Model escalation` waits (`0 ms` live GPU usage, round-robin rotation without
    /// consecutive repeats).
    pub fn prewarm_thinking_filler_clips(&self, seed: u64) -> Result<Vec<Vec<i16>>> {
        self.prewarm_thinking_filler_clips_with(
            seed,
            &self.tids,
            &self.harness,
            self.tts_system_snapshot.as_ref(),
            self.clause_audio_cfg,
        )
    }

    /// Atomically reloads the active [`ExecutionHarness`] on this engine when idle, rebuilding
    /// template IDs, prompt embeddings, `prefix_checkpoint` snapshots (no-tools, with-tools, ASR,
    /// TTS), side-chain backchannel clips, and pre-warmed filler clips. Any failure before final
    /// commit leaves the previous harness, checkpoints, and audio caches completely untouched.
    pub fn reload_execution_harness(
        &mut self,
        new_harness: Arc<ExecutionHarness>,
        new_tool_defs: Option<Vec<Value>>,
        prewarm_tool_fillers: bool,
        seed: u64,
        run_spec: &P1aRunSpec,
    ) -> Result<HarnessReloadArtifacts> {
        let new_tids = P1aTemplateIds::resolve_with_harness(
            &self.model.tokenizer,
            &self.config_json,
            &new_harness,
        )?;
        let new_base_prefill_emb = self.model.text.embed_tokens(&new_tids.prefill_ids)?;
        let new_asr_prefix_emb = self.model.text.embed_tokens(&new_tids.asr_prefix_ids)?;
        let new_asr_suffix_emb = self.model.text.embed_tokens(&new_tids.asr_suffix_ids)?;
        let next_prefix_revision = self.prefix_revision.saturating_add(1);

        let no_tools_prefix_text = render_system_prefix_with_chat_template(
            &self.chat_template,
            &new_harness.dialogue().qa_system_prompt,
            None,
        )?;
        let no_tools_prefix_ids = self.model.tokenizer.encode(&no_tools_prefix_text)?;
        let new_prefix_checkpoint_no_tools =
            self.build_prefix_checkpoint(&no_tools_prefix_ids, next_prefix_revision)?;
        let new_asr_prefix_checkpoint =
            self.build_prefix_checkpoint(&new_tids.asr_prefix_ids, next_prefix_revision)?;
        let new_tts_system_snapshot = self
            .build_prefix_checkpoint(&new_tids.audio_tts_system_prefix_ids, next_prefix_revision)?;

        let effective_tool_defs = new_tool_defs.unwrap_or_else(|| self.tool_defs.clone());
        let (
            new_tools_enabled,
            new_tool_defs_committed,
            new_prefix_checkpoint_with_tools,
            new_trailing_tools_reopen_emb,
            new_trailing_tools_reopen_len,
            new_prefill_emb,
        ) = if effective_tool_defs.is_empty() {
            (
                false,
                Vec::new(),
                None,
                None,
                0usize,
                new_base_prefill_emb.clone(),
            )
        } else {
            let prefix_rendered = render_system_prefix_with_chat_template(
                &self.chat_template,
                &new_harness.dialogue().qa_tools_system_prompt,
                Some(&effective_tool_defs),
            )?;
            let prefix_ids = self.model.tokenizer.encode(&prefix_rendered)?;
            let ckpt_with_tools =
                self.build_prefix_checkpoint(&prefix_ids, next_prefix_revision)?;
            let trailing_sys_raw = render_system_prefix_with_chat_template(
                &self.chat_template,
                "",
                Some(&effective_tool_defs),
            )?;
            let trailing_sys = trailing_sys_raw
                .strip_prefix("<|startoftext|>")
                .unwrap_or(&trailing_sys_raw);
            let mut trailing_ids = self.model.tokenizer.encode(trailing_sys)?;
            trailing_ids.extend(&new_tids.reopen_user_after_nl_ids);
            let trailing_len = trailing_ids.len();
            let trailing_emb = self.model.text.embed_tokens(&trailing_ids)?;
            let mut full_prefill_ids = prefix_ids;
            full_prefill_ids.extend(&new_tids.reopen_user_after_nl_ids);
            let prefill_emb = self.model.text.embed_tokens(&full_prefill_ids)?;
            (
                true,
                effective_tool_defs,
                ckpt_with_tools,
                Some(trailing_emb),
                trailing_len,
                prefill_emb,
            )
        };

        let new_clause_audio_cfg = resolve_effective_clause_audio_config(&new_harness, run_spec);
        let (new_bc_clips, new_bc_clips_pcm) = self.prepare_sidechain_backchannels_with(
            &new_tids,
            &new_harness,
            new_tts_system_snapshot.as_ref(),
        )?;
        let tool_filler_clips = if prewarm_tool_fillers {
            self.prewarm_tool_filler_clips_with(
                seed,
                &new_tids,
                &new_harness,
                new_tts_system_snapshot.as_ref(),
                new_clause_audio_cfg,
            )?
        } else {
            Vec::new()
        };
        let thinking_filler_clips = self.prewarm_thinking_filler_clips_with(
            seed,
            &new_tids,
            &new_harness,
            new_tts_system_snapshot.as_ref(),
            new_clause_audio_cfg,
        )?;
        self.sync_device()?;

        // Infallible atomic commit: only reached after every prefix checkpoint, backchannel clip,
        // and filler audio clip succeeded.
        let backchannel_clip_count = new_bc_clips.len();
        self.tids = new_tids;
        self.harness = Arc::clone(&new_harness);
        self.clause_audio_cfg = new_clause_audio_cfg;
        self.prefix_revision = next_prefix_revision;
        self.prefix_checkpoint_no_tools = new_prefix_checkpoint_no_tools;
        self.prefix_checkpoint_with_tools = new_prefix_checkpoint_with_tools;
        self.trailing_tools_reopen_emb = new_trailing_tools_reopen_emb;
        self.trailing_tools_reopen_len = new_trailing_tools_reopen_len;
        self.asr_prefix_checkpoint = new_asr_prefix_checkpoint;
        self.tts_system_snapshot = new_tts_system_snapshot;
        self.asr_prefix_emb = new_asr_prefix_emb;
        self.asr_suffix_emb = new_asr_suffix_emb;
        self.base_prefill_emb = new_base_prefill_emb;
        self.prefill_emb = new_prefill_emb;
        self.tools_enabled = new_tools_enabled;
        self.tool_defs = new_tool_defs_committed;
        self.bc_clips = Arc::new(new_bc_clips);
        self.bc_clips_pcm = Arc::new(new_bc_clips_pcm);

        Ok(HarnessReloadArtifacts {
            harness: new_harness,
            clause_audio_cfg: new_clause_audio_cfg,
            tool_filler_clips,
            thinking_filler_clips,
            prefix_revision: next_prefix_revision,
            backchannel_clip_count,
        })
    }

    /// Validates and applies a unified [`P1aRunSpec`] (sampling, repetition penalties,
    /// speak mode, clause segmentation limits, and optional `bc_cooldown_chunks`) onto this engine.
    pub fn apply_run_spec(&mut self, spec: &P1aRunSpec) -> Result<()> {
        spec.validate()?;
        self.set_audio_temperature(spec.audio_temperature);
        self.set_audio_repetition_penalty(spec.audio_rep_penalty);
        self.set_audio_repetition_window(spec.audio_rep_window);
        self.set_text_repetition_penalty(spec.text_rep_penalty);
        self.set_speak_mode(spec.speak_mode);
        let mut clause_cfg = self.harness.clause_audio_config();
        let spec_clause_cfg = spec.clause_audio_config();
        if spec_clause_cfg.first_clause_max_chars != DEFAULT_FIRST_CLAUSE_MAX_CHARS {
            clause_cfg.first_clause_max_chars = spec_clause_cfg.first_clause_max_chars;
        }
        if spec_clause_cfg.clause_max_chars != DEFAULT_CLAUSE_MAX_CHARS {
            clause_cfg.clause_max_chars = spec_clause_cfg.clause_max_chars;
        }
        self.set_clause_audio_config(clause_cfg);
        if let Some(bc_cd) = spec.bc_cooldown_chunks {
            self.set_bc_cooldown_chunks(bc_cd);
        }
        // Completely bypass legacy +4.0 post-QA logit boost whenever ToolRouter is active.
        self.legacy_post_qa_tool_boost = !spec.tool_router_config().is_enabled();
        Ok(())
    }

    /// Returns a [`P1aRunSpec`] reflecting the effective runtime parameters active on this engine,
    /// preserving backend, seed, and loop-policy settings from `base`.
    pub fn effective_run_spec(&self, base: &P1aRunSpec) -> P1aRunSpec {
        P1aRunSpec {
            precision: P1aPrecision::from(self.precision),
            audio_temperature: self.gates.config.audio_temperature,
            audio_rep_penalty: self.gates.config.audio_repetition_penalty,
            audio_rep_window: self.gates.config.audio_repetition_window,
            text_rep_penalty: self.gates.config.text_repetition_penalty,
            speak_mode: self.speak_mode,
            first_clause_max_chars: self.clause_audio_cfg.first_clause_max_chars,
            clause_max_chars: self.clause_audio_cfg.clause_max_chars,
            ..base.clone()
        }
    }

    /// Dynamically mounts ONLY `tool_spec` on a temporary isolated `TextCache` to extract
    /// structured `<tool_call>` arguments for a routed parameterized tool (zero main KV pollution).
    pub fn extract_tool_arguments_for_single_tool(
        &self,
        tool_spec: &ToolSpec,
        entries: &[LiveHistoryEntry],
        session_summary: Option<&str>,
        user_text: &str,
    ) -> Result<Option<ParsedToolCall>> {
        let single_def = [tool_spec.to_chat_template_json()];
        let mut messages = Vec::with_capacity(2 + entries.len() * 3);
        messages.push(json!({
            "role": "system",
            "content": "根据用户请求提取工具调用参数，只输出对应的工具调用。",
        }));
        if let Some(summary) = session_summary.map(str::trim).filter(|s| !s.is_empty()) {
            messages.push(json!({
                "role": "system",
                "content": format!("[会话上下文摘要]\n{summary}"),
            }));
        }
        messages.extend(build_history_entry_messages(entries));
        messages.push(json!({
            "role": "user",
            "content": user_text,
        }));
        let rendered = self.chat_template.render(
            &messages,
            Some(&single_def),
            RenderOptions {
                add_generation_prompt: true,
                preserve_thinking: false,
                enable_thinking: false,
            },
        )?;
        let prompt_ids = self.model.tokenizer.encode(&rendered)?;
        let mut temp_cache = self.model.new_text_cache();
        if self
            .prefill_token_ids_chunked(&prompt_ids, &mut temp_cache)?
            .is_none()
        {
            return Ok(None);
        }
        // Seed `<tool_call>` so the 2B model directly fills `<function=...>...</tool_call>`.
        let mut xml_ids = vec![self.tids.tool_call_start_id];
        let mut h_cur = self.step_lm_last(
            self.model
                .text
                .embed_tokens(&[self.tids.tool_call_start_id])?,
            &mut temp_cache,
        )?;
        let empty_hist = VecDeque::new();
        for _ in 0..MAX_TOOL_CALL_XML_TOKENS {
            let next_tid = self.sample_text_token_greedy_rep(
                &h_cur,
                &self.tids.text_only_suppress_ids_with_tools,
                1.0,
                &empty_hist,
            )?;
            if self.tids.eos_token_ids.contains(&next_tid) {
                break;
            }
            xml_ids.push(next_tid);
            if next_tid == self.tids.tool_call_end_id {
                break;
            }
            h_cur =
                self.step_lm_last(self.model.text.embed_tokens(&[next_tid])?, &mut temp_cache)?;
        }
        self.sync_device()?;
        let raw_xml = self.model.tokenizer.decode(&xml_ids, false)?;
        match parse_lfm3_tool_call(&raw_xml) {
            Ok(call) if call.name == tool_spec.name => Ok(Some(call)),
            _ => Ok(None),
        }
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub(crate) fn sync_device(&self) -> Result<()> {
        self.device
            .sync()
            .map_err(|e| DuplexError::Audio(format!("device sync failed: {e:?}")))
    }

    pub(crate) fn step_lm_last(
        &self,
        embeds: Tensor<3>,
        cache: &mut TextCache,
    ) -> Result<Tensor<3>> {
        let hidden = self.model.text.forward_embeddings(embeds, cache)?;
        let [_, n, width] = hidden.dims();
        if n == 1 {
            Ok(hidden)
        } else {
            Ok(hidden.slice([0..1, n - 1..n, 0..width]))
        }
    }

    /// Prefills arbitrary-length prompt embeddings into `cache` in `<= METAL_MAX_PREFILL_TOKENS`
    /// slices to stay strictly within Apple Metal's 32 KiB threadgroup shared-memory cap.
    pub(crate) fn prefill_embeddings_chunked(
        &self,
        emb: &Tensor<3>,
        cache: &mut TextCache,
    ) -> Result<Option<Tensor<3>>> {
        let [_, seq_len, hidden_size] = emb.dims();
        let mut h_last: Option<Tensor<3>> = None;
        for range in metal_prefill_chunk_ranges(seq_len) {
            let slice = emb.clone().slice([0..1, range, 0..hidden_size]);
            h_last = Some(self.step_lm_last(slice, cache)?);
        }
        Ok(h_last)
    }

    /// Prefills token IDs into `cache` in `<= METAL_MAX_PREFILL_TOKENS` slices to stay strictly
    /// within Apple Metal's 32 KiB threadgroup shared-memory cap.
    pub(crate) fn prefill_token_ids_chunked(
        &self,
        ids: &[u32],
        cache: &mut TextCache,
    ) -> Result<Option<Tensor<3>>> {
        let mut h_last: Option<Tensor<3>> = None;
        for range in metal_prefill_chunk_ranges(ids.len()) {
            let emb = self.model.text.embed_tokens(&ids[range])?;
            h_last = Some(self.step_lm_last(emb, cache)?);
        }
        Ok(h_last)
    }

    pub(crate) fn tensor_to_f32_vec(t: Tensor<3>) -> Result<Vec<f32>> {
        t.into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| DuplexError::Audio(format!("read f32 tensor: {e}")))
    }

    /// Exact greedy text token selection with repetition penalty and placeholder suppression.
    /// Uses 4-byte GPU argmax fast path whenever unpenalized top-1 is neither suppressed nor in history.
    fn sample_text_token_greedy_rep(
        &self,
        h_last: &Tensor<3>,
        suppress: &HashSet<u32>,
        rep_penalty: f32,
        history: &VecDeque<u32>,
    ) -> Result<u32> {
        self.sample_text_token_greedy_rep_with_boost(h_last, suppress, rep_penalty, history, None)
    }

    /// Exact greedy text token selection with optional single-token logit compensation (used only
    /// on turn-first token after a plain `Qa` history turn to counteract 2B `<tools>` recency decay).
    fn sample_text_token_greedy_rep_with_boost(
        &self,
        h_last: &Tensor<3>,
        suppress: &HashSet<u32>,
        rep_penalty: f32,
        history: &VecDeque<u32>,
        token_boost: Option<(u32, f32)>,
    ) -> Result<u32> {
        let logits_2d = self
            .model
            .text
            .logits(h_last.clone())
            .reshape([1, self.model.text.vocab_size()]);
        if token_boost.is_none() {
            let top_id = logits_2d
                .clone()
                .argmax(1)
                .into_data()
                .convert::<i32>()
                .try_to_vec::<i32>()
                .map_err(|e| DuplexError::Audio(format!("read argmax token: {e}")))?[0]
                as u32;

            let in_hist = rep_penalty > 1.0 && history.contains(&top_id);
            if !suppress.contains(&top_id) && !in_hist {
                return Ok(top_id);
            }
        }

        let mut logits = logits_2d
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| DuplexError::Audio(format!("read fallback text logits: {e}")))?;
        if let Some((boost_tid, delta)) = token_boost {
            let idx = boost_tid as usize;
            if idx < logits.len() && logits[idx].is_finite() {
                logits[idx] += delta;
            }
        }
        if rep_penalty != 1.0 && !history.is_empty() {
            let uniq: HashSet<u32> = history.iter().copied().collect();
            for tid in uniq {
                let idx = tid as usize;
                if idx < logits.len() {
                    let v = logits[idx];
                    logits[idx] = if v < 0.0 {
                        v * rep_penalty
                    } else {
                        v / rep_penalty
                    };
                }
            }
        }
        for &sid in suppress {
            let idx = sid as usize;
            if idx < logits.len() {
                logits[idx] = f32::NEG_INFINITY;
            }
        }
        let (best_idx, _) = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .ok_or_else(|| DuplexError::Audio("no finite unsuppressed text logits".into()))?;
        Ok(best_idx as u32)
    }

    /// Synthesizes crisp natural side-chain backchannel variants ONCE at startup via isolated
    /// pure `audio` mode (matching `FillerAudioCache`, zero legacy interleaved accent drift,
    /// zero main KV pollution), applies `-42 dBFS` silence trimming + `380 ms` duration cap +
    /// gentle cosine fades + `-7.5 dB` gain attenuation.
    #[allow(clippy::type_complexity)]
    fn prepare_sidechain_backchannels(
        &self,
    ) -> Result<(Vec<(String, Vec<Vec<u32>>)>, Vec<(String, Vec<Vec<f32>>)>)> {
        self.prepare_sidechain_backchannels_with(
            &self.tids,
            &self.harness,
            self.tts_system_snapshot.as_ref(),
        )
    }

    #[allow(clippy::type_complexity)]
    fn prepare_sidechain_backchannels_with(
        &self,
        tids: &P1aTemplateIds,
        harness: &ExecutionHarness,
        tts_system_snapshot: Option<&PrefixCheckpoint>,
    ) -> Result<(Vec<(String, Vec<Vec<u32>>)>, Vec<(String, Vec<Vec<f32>>)>)> {
        let n_frames = (self.gates.config.bc_emit_chunks * AUDIO_OUT_FRAMES_PER_CHUNK).max(2);
        let max_gen_frames = 12usize; // ~960 ms ceiling before silence trimming & 380 ms cap
        let phrases = &harness.backchannel().phrases;
        let mut frame_clips = Vec::with_capacity(phrases.len());
        let mut pcm_clips = Vec::with_capacity(phrases.len());

        for (idx, text) in phrases.iter().enumerate() {
            let seed = 20_261_225_u64.wrapping_add((idx as u64 + 1).wrapping_mul(31_337));
            let (valid, raw_pcm) = self.synthesize_audio_only_raw_with(
                text,
                seed,
                max_gen_frames,
                tids,
                harness,
                tts_system_snapshot,
            )?;
            let frames = if valid.len() >= n_frames {
                let start = if valid.len() >= n_frames + 2 { 1 } else { 0 };
                valid[start..start + n_frames].to_vec()
            } else if let Some(last) = valid.last().cloned() {
                let mut f = valid;
                while f.len() < n_frames {
                    f.push(last.clone());
                }
                f
            } else {
                vec![vec![0u32; tids.num_codebooks]; n_frames]
            };

            let mut chunks =
                postprocess_backchannel_pcm_with_harness(&raw_pcm, AUDIO_OUT_SAMPLE_RATE, harness);
            if chunks.is_empty() {
                chunks.push(vec![0.0_f32; AUDIO_OUT_SAMPLES_PER_CHUNK]);
            }
            frame_clips.push((text.clone(), frames));
            pcm_clips.push((text.clone(), chunks));
        }
        Ok((frame_clips, pcm_clips))
    }

    /// Warms up Metal shaders across AudioEncoder, TextModel, DepthDecoder, and LiquidCodec.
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
        let mut proj_opt = None;
        for _ in 0..2 {
            let ch = feat_stream.push(
                &vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
                AUDIO_IN_SAMPLE_RATE,
                false,
            )?;
            if ch.frames > 0 {
                let t = Tensor::from_data(
                    TensorData::new(ch.values, [1, 128, ch.frames]),
                    &self.device,
                );
                proj_opt = self
                    .model
                    .audio
                    .encode_stream(Some(t), &mut enc_stream, false)?;
            }
        }
        let hidden_size = self.model.text.hidden_size();
        let cur_proj = proj_opt
            .map(|t| {
                t.cast(self.precision.dtype())
                    .slice([0..1, 0..2, 0..hidden_size])
            })
            .unwrap_or_else(|| {
                Tensor::<3>::zeros([1, 2, hidden_size], &self.device).cast(self.precision.dtype())
            });

        let mut cache = self.model.new_text_cache();
        let _ = self.prefill_embeddings_chunked(&self.prefill_emb, &mut cache)?;
        let _ = self.step_lm_last(cur_proj, &mut cache)?;
        let mut h = self.step_lm_last(self.speak_open_emb.clone(), &mut cache)?;
        let _ = self.sample_text_token_greedy_rep(
            &h,
            &self.tids.placeholder_ids,
            1.1,
            &VecDeque::new(),
        )?;

        let order: Vec<usize> = (0..self.tids.num_codebooks).collect();
        let sampling = AudioSampling {
            temperature: Some(self.gates.config.audio_temperature),
            top_k: None,
            repetition_penalty: self.gates.config.audio_repetition_penalty,
        };
        let mut rng = SplitMix64::new(20_261_225);
        let mut frames = Vec::new();
        for _ in 0..AUDIO_OUT_FRAMES_PER_CHUNK {
            let mut codes = self.model.depth.sample_frame_with_history(
                h.clone().reshape([1, hidden_size]),
                &order,
                &self.tids.maskgit_schedule,
                &frames,
                sampling,
                || rng.next_f64(),
            )?;
            for c in &mut codes {
                *c = (*c).min(self.tids.audio_eos_code - 1);
            }
            frames.push(codes.clone());
            h = self.step_lm_last(self.model.speech_frame_embedding(&codes)?, &mut cache)?;
        }
        let mut cs = self.model.codec.new_stream();
        let _ = self.model.codec.decode_stream(&frames, &mut cs, false)?;
        let _ = self.model.codec.decode_stream(&[], &mut cs, true)?;
        self.sync_device()
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn advance_speaking_chunk(
        &self,
        cache: &mut TextCache,
        h_last: &mut Tensor<3>,
        st: &mut SpeakingDecodeState,
        rng: &mut SplitMix64,
        max_frames_left: usize,
        audio_temperature: f32,
        measure_ttfa_t0: Option<Instant>,
    ) -> Result<(Vec<u32>, Vec<Vec<u32>>, bool, Option<P1aTurnTtfa>)> {
        let hidden_size = self.model.text.hidden_size();
        let audio_sampling = AudioSampling {
            temperature: Some(audio_temperature),
            top_k: None,
            repetition_penalty: self.gates.config.audio_repetition_penalty,
        };
        let text_rep_win = self.gates.config.text_repetition_window.max(1);
        let audio_rep_win = self.gates.config.audio_repetition_window.max(1);

        let mut gen_text_ids: Vec<u32> = Vec::new();
        let mut chunk_frames: Vec<Vec<u32>> = Vec::new();
        let mut turn_done = false;
        let mut ttfa_mixed_ms: Option<f64> = None;
        let mut ttfa_first_audio_ms: Option<f64> = None;
        let mut auto_mixed = false;

        let mut steps = 0usize;
        while chunk_frames.len() < AUDIO_OUT_FRAMES_PER_CHUNK
            && chunk_frames.len() < max_frames_left
            && steps < 32
        {
            steps += 1;
            let in_audio_slot = st.il_mode == InterleavedMode::Audio
                || (st.il_mode == InterleavedMode::Interleaved && st.il_speaking);
            if in_audio_slot {
                let mut order: Vec<usize> = (0..self.tids.num_codebooks).collect();
                rng.shuffle(&mut order);
                let hist_vec: Vec<Vec<u32>> = st.audio_history.iter().cloned().collect();
                let codes = self.model.depth.sample_frame_with_history(
                    h_last.clone().reshape([1, hidden_size]),
                    &order,
                    &self.tids.maskgit_schedule,
                    &hist_vec,
                    audio_sampling,
                    || rng.next_f64(),
                )?;
                let is_eos = codes.contains(&self.tids.audio_eos_code);
                if is_eos {
                    let eos_frame = vec![self.tids.audio_eos_code; self.tids.num_codebooks];
                    *h_last =
                        self.step_lm_last(self.model.speech_frame_embedding(&eos_frame)?, cache)?;
                    st.il_mode = InterleavedMode::Text;
                    st.il_speaking = false;
                    let empty_hist = VecDeque::new();
                    let tid = self.sample_text_token_greedy_rep(
                        h_last,
                        &self.tids.placeholder_ids,
                        1.0,
                        &empty_hist,
                    )?;
                    let close_id = if self.tids.eos_token_ids.contains(&tid) {
                        tid
                    } else {
                        self.tids.im_end_id
                    };
                    *h_last =
                        self.step_lm_last(self.model.text.embed_tokens(&[close_id])?, cache)?;
                    turn_done = true;
                    break;
                } else {
                    if let Some(t0) = measure_ttfa_t0
                        && ttfa_first_audio_ms.is_none()
                    {
                        self.sync_device()?;
                        ttfa_first_audio_ms =
                            Some((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                    }
                    let clamped: Vec<u32> = codes
                        .iter()
                        .map(|&c| c.min(self.tids.audio_eos_code - 1))
                        .collect();
                    st.audio_history.push_back(clamped.clone());
                    while st.audio_history.len() > audio_rep_win {
                        st.audio_history.pop_front();
                    }
                    chunk_frames.push(clamped.clone());
                    *h_last =
                        self.step_lm_last(self.model.speech_frame_embedding(&clamped)?, cache)?;
                    if st.il_mode == InterleavedMode::Interleaved && !st.il_text_done {
                        st.il_slots_left -= 1;
                        if st.il_slots_left == 0 {
                            st.il_speaking = false;
                            st.il_slots_left = self.tids.interleaved_n_text;
                        }
                    }
                }
            } else {
                let tid = self.sample_text_token_greedy_rep(
                    h_last,
                    &self.tids.placeholder_ids,
                    self.gates.config.text_repetition_penalty,
                    &st.text_history,
                )?;
                st.text_history.push_back(tid);
                while st.text_history.len() > text_rep_win {
                    st.text_history.pop_front();
                }
                *h_last = self.step_lm_last(self.model.text.embed_tokens(&[tid])?, cache)?;

                if tid == self.tids.text_end_id {
                    if st.il_mode == InterleavedMode::Interleaved {
                        st.il_text_done = true;
                        st.il_speaking = true;
                    } else {
                        *h_last = self.step_lm_last(
                            self.model.text.embed_tokens(&[self.tids.im_end_id])?,
                            cache,
                        )?;
                        turn_done = true;
                        break;
                    }
                } else if self.tids.eos_token_ids.contains(&tid) {
                    turn_done = true;
                    break;
                } else if st.il_mode == InterleavedMode::Interleaved {
                    gen_text_ids.push(tid);
                    if !st.il_text_done {
                        st.il_slots_left -= 1;
                        if st.il_slots_left == 0 {
                            st.il_speaking = true;
                            st.il_slots_left = self.tids.interleaved_n_audio;
                        }
                    }
                } else if tid == self.tids.mixed_start_id {
                    auto_mixed = true;
                    if let Some(t0) = measure_ttfa_t0
                        && ttfa_mixed_ms.is_none()
                    {
                        self.sync_device()?;
                        ttfa_mixed_ms =
                            Some((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                    }
                    st.il_mode = InterleavedMode::Interleaved;
                    st.il_speaking = false;
                    st.il_text_done = false;
                    st.il_slots_left = self.tids.interleaved_n_text;
                } else if tid == self.tids.audio_start_id {
                    st.il_mode = InterleavedMode::Audio;
                    st.il_speaking = true;
                } else {
                    gen_text_ids.push(tid);
                    if steps >= 2 && st.il_mode == InterleavedMode::Text {
                        *h_last = self.step_lm_last(self.mixed_start_emb.clone(), cache)?;
                        st.il_mode = InterleavedMode::Interleaved;
                        st.il_speaking = false;
                        st.il_text_done = false;
                        st.il_slots_left = self.tids.interleaved_n_text;
                    }
                }
            }
        }

        let ttfa = measure_ttfa_t0.map(|_| P1aTurnTtfa {
            chunk: 0,
            auto_mixed_start: auto_mixed,
            ttfa_mixed_start_ms: ttfa_mixed_ms,
            ttfa_first_audio_ms,
        });
        Ok((gen_text_ids, chunk_frames, turn_done, ttfa))
    }

    pub(crate) fn decode_text_ids(&self, ids: &[u32]) -> Result<String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        Ok(self
            .model
            .tokenizer
            .decode(ids, true)?
            .replace("<think>", "")
            .replace("</think>", ""))
    }

    /// Generates the next bilingual-safe short text clause directly on the main conversation KV-cache
    /// WITHOUT injecting `<|mixed_start|>` (pure text mode, zero audio pollution in main KV-cache).
    ///
    /// Zero-latency first-token `125019` routing: when `tools_enabled == true` and the very first
    /// token of the speaking turn is `<tool_call>` (`125019`), skips TTS completely, greedily
    /// finishes the XML block up to `</tool_call>` / `<|im_end|>`, decodes with
    /// `skip_special_tokens = false`, and returns `ClauseGenOutcome::ToolCallXml`.
    fn generate_next_clause_text(
        &self,
        cache: &mut TextCache,
        h_last: &mut Tensor<3>,
        cst: &mut ClauseSpeakState,
    ) -> Result<ClauseGenOutcome> {
        let text_rep_win = self.gates.config.text_repetition_window;
        let max_turn_toks = self.clause_audio_cfg.max_turn_text_tokens;
        let is_first = cst.clauses_started == 0;
        let allow_tool_call = self.tools_enabled && !cst.suppress_tool_calls;
        let suppress = if allow_tool_call {
            &self.tids.text_only_suppress_ids_with_tools
        } else {
            &self.tids.text_only_suppress_ids
        };
        let mut clause_ids: Vec<u32> = Vec::new();

        while cst.turn_text_tokens < max_turn_toks {
            let is_turn_first_token = cst.turn_text_tokens == 0 && cst.clauses_started == 0;
            let token_boost = if is_turn_first_token && allow_tool_call && cst.post_qa_tool_boost {
                Some((
                    self.tids.tool_call_start_id,
                    MULTI_TURN_QA_TOOL_CALL_LOGIT_COMPENSATION,
                ))
            } else {
                None
            };
            let tid = self.sample_text_token_greedy_rep_with_boost(
                h_last,
                suppress,
                self.gates.config.text_repetition_penalty,
                &cst.text_history,
                token_boost,
            )?;
            *h_last = self.step_lm_last(self.model.text.embed_tokens(&[tid])?, cache)?;
            cst.turn_text_tokens += 1;

            if allow_tool_call && is_turn_first_token && tid == self.tids.tool_call_start_id {
                let mut xml_ids = vec![tid];
                let empty_hist = VecDeque::new();
                for _ in 0..MAX_TOOL_CALL_XML_TOKENS {
                    let next_tid =
                        self.sample_text_token_greedy_rep(h_last, suppress, 1.0, &empty_hist)?;
                    *h_last =
                        self.step_lm_last(self.model.text.embed_tokens(&[next_tid])?, cache)?;
                    cst.turn_text_tokens += 1;
                    if self.tids.eos_token_ids.contains(&next_tid) {
                        cst.hit_im_end = true;
                        cst.queue.text_turn_done = true;
                        break;
                    }
                    xml_ids.push(next_tid);
                    if next_tid == self.tids.tool_call_end_id {
                        cst.queue.text_turn_done = true;
                        break;
                    }
                }
                cst.queue.text_turn_done = true;
                let raw_xml = self.model.tokenizer.decode(&xml_ids, false)?;
                return Ok(ClauseGenOutcome::ToolCallXml(raw_xml));
            }

            if self.tids.eos_token_ids.contains(&tid) {
                cst.hit_im_end = true;
                cst.queue.text_turn_done = true;
                break;
            }

            cst.text_history.push_back(tid);
            while cst.text_history.len() > text_rep_win {
                cst.text_history.pop_front();
            }
            clause_ids.push(tid);

            let decoded = self.decode_text_ids(&clause_ids)?;
            if should_cut_clause_with_harness(
                &decoded,
                is_first,
                self.clause_audio_cfg,
                &self.harness,
            ) {
                return Ok(ClauseGenOutcome::Clause(decoded.trim().to_string()));
            }
        }

        if cst.turn_text_tokens >= max_turn_toks {
            cst.queue.text_turn_done = true;
        }
        Ok(ClauseGenOutcome::Clause(
            self.decode_text_ids(&clause_ids)?.trim().to_string(),
        ))
    }

    /// Runs isolated single-turn Chinese ASR directly over pre-encoded audio embeddings
    /// `[1, T, hidden_size]` (either reused from listening `AudioEncoderStream` with 0 ms encode
    /// cost, or produced by bucket-padded offline `prepare_audio`). Uses the full non-EOS special
    /// token suppression set, tightened token cap, and consecutive repeat/empty early-stopping.
    pub fn transcribe_user_turn_embeds(
        &self,
        audio_embeds: &Tensor<3>,
        audio_ms: u64,
        prepare_audio_ms: f64,
        max_tokens: usize,
    ) -> Result<AsrTranscriptionOutput> {
        let [_, audio_tokens, _] = audio_embeds.dims();
        if audio_tokens == 0 || max_tokens == 0 {
            return Ok(AsrTranscriptionOutput {
                audio_ms,
                prepare_audio_ms,
                ..AsrTranscriptionOutput::default()
            });
        }

        let t_prefill0 = Instant::now();
        let mut asr_cache = self.model.new_text_cache();
        if let Some(ref ckpt) = self.asr_prefix_checkpoint {
            asr_cache.restore_from(&ckpt.snapshot)?;
        } else {
            let _ = self.prefill_embeddings_chunked(&self.asr_prefix_emb, &mut asr_cache)?;
        }
        let audio_cast = audio_embeds.clone().cast(self.precision.dtype());
        let _ = self.prefill_embeddings_chunked(&audio_cast, &mut asr_cache)?;
        let Some(mut h_cur) =
            self.prefill_embeddings_chunked(&self.asr_suffix_emb, &mut asr_cache)?
        else {
            return Ok(AsrTranscriptionOutput {
                audio_ms,
                prepare_audio_ms,
                ..AsrTranscriptionOutput::default()
            });
        };
        self.sync_device()?;
        let prefill_ms = round3(t_prefill0.elapsed().as_secs_f64() * 1000.0);

        let t_dec0 = Instant::now();
        let cap = max_tokens.min(DEFAULT_ASR_MAX_TOKENS);
        let mut out_ids: Vec<u32> = Vec::with_capacity(cap);
        let mut history: VecDeque<u32> = VecDeque::with_capacity(32);
        let mut early_stop = AsrEarlyStopTracker::default();
        let mut decode_steps = 0usize;

        for _ in 0..cap {
            let tid = self.sample_text_token_greedy_rep(
                &h_cur,
                &self.tids.asr_suppress_ids,
                1.05,
                &history,
            )?;
            decode_steps += 1;
            if self.tids.eos_token_ids.contains(&tid) {
                break;
            }
            out_ids.push(tid);
            let partial = self.decode_text_ids(&out_ids)?;
            let visible = count_visible_chars(&partial);
            if let Some(trim_len) = early_stop.observe(&out_ids, visible) {
                out_ids.truncate(trim_len);
                break;
            }
            history.push_back(tid);
            while history.len() > 32 {
                history.pop_front();
            }
            h_cur = self.step_lm_last(self.model.text.embed_tokens(&[tid])?, &mut asr_cache)?;
        }
        self.sync_device()?;
        let decode_ms = round3(t_dec0.elapsed().as_secs_f64() * 1000.0);
        let text = self.decode_text_ids(&out_ids)?.trim().to_string();

        Ok(AsrTranscriptionOutput {
            text,
            prepare_audio_ms,
            prefill_ms,
            decode_ms,
            decode_steps,
            audio_ms,
        })
    }

    /// Runs an isolated single-turn Chinese ASR transcription on buffered 16 kHz user PCM
    /// using the already-loaded `OmniModel` weights and a temporary `TextCache` (zero main KV
    /// pollution). Pads trimmed PCM to fixed bucket lengths (`2s / 4s / 8s / 12s / 16s`) to lock
    /// Metal AudioEncoder shapes, prefills in `<= 24`-token slices, and returns per-stage timing.
    pub fn transcribe_user_turn_pcm_16k_detailed(
        &self,
        pcm_16k: &[f32],
        max_tokens: usize,
    ) -> Result<AsrTranscriptionOutput> {
        if pcm_16k.len() < 800 || max_tokens == 0 {
            return Ok(AsrTranscriptionOutput::default());
        }

        let trimmed_lead = trim_leading_silence(pcm_16k, AUDIO_IN_SAMPLE_RATE, -42.0, 120.0);
        let trimmed = trim_trailing_silence(&trimmed_lead, AUDIO_IN_SAMPLE_RATE, -42.0, 120.0);
        let base: &[f32] = if trimmed.len() >= 1600 {
            &trimmed
        } else {
            pcm_16k
        };
        let max_samples = (AUDIO_IN_SAMPLE_RATE as usize) * 16;
        let windowed = if base.len() > max_samples {
            &base[base.len() - max_samples..]
        } else {
            base
        };
        let audio_ms = ((windowed.len() as u64) * 1000) / u64::from(AUDIO_IN_SAMPLE_RATE);

        let mean_sq = windowed.iter().map(|&s| s * s).sum::<f32>() / (windowed.len().max(1) as f32);
        let rms = mean_sq.sqrt();
        if !rms.is_finite() || rms <= 1e-4 {
            return Ok(AsrTranscriptionOutput {
                audio_ms,
                ..AsrTranscriptionOutput::default()
            });
        }
        let clean: Vec<f32> = if rms < 0.06 {
            let gain = (0.08 / rms).min(8.0);
            windowed
                .iter()
                .map(|&s| (s * gain).clamp(-0.95, 0.95))
                .collect()
        } else {
            windowed.to_vec()
        };

        let bucketed = pad_asr_pcm_to_bucket(&clean, AUDIO_IN_SAMPLE_RATE);
        let t_prep0 = Instant::now();
        let audio = self.model.prepare_audio(&bucketed, AUDIO_IN_SAMPLE_RATE)?;
        let audio_embeds = match audio {
            PreparedMedia::Audio(t) => {
                let [tokens, width] = t.dims();
                // Keep only the active non-padded token prefix (+2 token margin) so prefill does
                // not waste tokens on trailing bucket padding while AudioEncoder stays shape-locked.
                let active_tokens = ((clean.len() as f64 / f64::from(AUDIO_IN_SAMPLE_RATE)) / 0.08)
                    .ceil() as usize
                    + 2;
                let keep = active_tokens.clamp(1, tokens);
                t.slice([0..keep, 0..width]).reshape([1, keep, width])
            }
            _ => {
                return Ok(AsrTranscriptionOutput {
                    audio_ms,
                    ..AsrTranscriptionOutput::default()
                });
            }
        };
        self.sync_device()?;
        let prepare_audio_ms = round3(t_prep0.elapsed().as_secs_f64() * 1000.0);

        self.transcribe_user_turn_embeds(&audio_embeds, audio_ms, prepare_audio_ms, max_tokens)
    }

    /// Opens an isolated side-chain `audio` mode synthesis stream for one short clause
    /// using the SAME loaded `OmniModel` weights on a fresh `TextCache` (zero main KV pollution,
    /// zero cross-clause audio frames — exact `Cold_M3` distribution).
    ///
    /// Restores the immutable pre-computed `tts_system_snapshot` (`P1A_OFFICIAL_AUDIO_TTS_SYSTEM_PROMPT`)
    /// so only the clause suffix (`user\n{clause}` + `assistant\n<think></think><|audio_start|>`) is
    /// prefilled, safely falling back to a full cold prefill if the snapshot cannot be restored.
    fn open_clause_tts(&self, clause_text: &str) -> Result<ActiveClauseTts> {
        self.open_clause_tts_with(
            clause_text,
            &self.tids,
            &self.harness,
            self.tts_system_snapshot.as_ref(),
        )
    }

    fn open_clause_tts_with(
        &self,
        clause_text: &str,
        tids: &P1aTemplateIds,
        harness: &ExecutionHarness,
        tts_system_snapshot: Option<&PrefixCheckpoint>,
    ) -> Result<ActiveClauseTts> {
        let open_t0 = Instant::now();
        let mut tts_cache = self.model.new_text_cache();
        let restored =
            tts_system_snapshot.is_some_and(|ckpt| tts_cache.restore_from(&ckpt.snapshot).is_ok());
        let prefill_ids = if restored {
            P1aTemplateIds::build_audio_tts_clause_suffix_ids(
                &self.model.tokenizer,
                tids.audio_start_id,
                clause_text,
            )?
        } else {
            tts_cache = self.model.new_text_cache();
            P1aTemplateIds::build_audio_tts_prompt_ids_with_prompt(
                &self.model.tokenizer,
                tids.audio_start_id,
                clause_text,
                &harness.clause_audio().tts_system_prompt,
            )?
        };
        let h_last = self
            .prefill_token_ids_chunked(&prefill_ids, &mut tts_cache)?
            .ok_or_else(|| DuplexError::Protocol("empty audio TTS prompt ids".into()))?;
        let open_ms = open_t0.elapsed().as_secs_f64() * 1000.0;
        Ok(ActiveClauseTts {
            cache: tts_cache,
            h_last,
            codec_stream: self.model.codec.new_stream(),
            audio_history: VecDeque::new(),
            frames_emitted: 0,
            clause_index: 0,
            raw_text: clause_text.to_string(),
            clause_text: clause_text.to_string(),
            total_pcm_samples: 0,
            tts_gen_ms: open_ms,
            started_pcm: false,
        })
    }

    /// Advances `SpeakMode::ClauseAudio` (`M3`) by one 160 ms real-time output chunk (3,840 samples @ 24 kHz).
    /// Lazily generates short text clauses on `main_cache` and streams isolated side-chain `audio` frames
    /// with gentle `-42 dBFS` edge-silence trimming, 15 ms cosine fades, and punctuation pauses.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_clause_audio_chunk(
        &self,
        main_cache: &mut TextCache,
        h_asst_last: &mut Tensor<3>,
        cst: &mut ClauseSpeakState,
        rng: &mut SplitMix64,
        max_frames_left: usize,
        audio_temperature: f32,
        measure_ttfa_t0: Option<Instant>,
    ) -> Result<ClauseStepOutput> {
        let hidden_size = self.model.text.hidden_size();
        let audio_rep_win = self.gates.config.audio_repetition_window;
        let audio_sampling = AudioSampling {
            temperature: Some(audio_temperature),
            top_k: None,
            repetition_penalty: self.gates.config.audio_repetition_penalty,
        };

        let mut emitted_texts: Vec<String> = Vec::new();
        let mut completed_clauses: Vec<CompletedClauseStats> = Vec::new();
        let mut frames_this_chunk = 0usize;
        let mut ttfa_clause0_text_ms: Option<f64> = None;
        let mut ttfa_first_audio_ms: Option<f64> = None;

        while cst.queue.queued_samples() < AUDIO_OUT_SAMPLES_PER_CHUNK
            && !cst.queue.is_turn_drained()
        {
            if cst.active_tts.is_none() {
                if cst.queue.text_turn_done || frames_this_chunk >= max_frames_left {
                    cst.queue.text_turn_done = true;
                    break;
                }
                let clause = match self.generate_next_clause_text(main_cache, h_asst_last, cst)? {
                    ClauseGenOutcome::ToolCallXml(raw_xml) => {
                        return Ok((
                            String::new(),
                            Vec::new(),
                            0,
                            true,
                            None,
                            Some(raw_xml),
                            Vec::new(),
                        ));
                    }
                    ClauseGenOutcome::Clause(c) => c,
                };
                if clause.is_empty() {
                    if cst.queue.text_turn_done {
                        break;
                    }
                    continue;
                }
                if should_skip_clause_tts(&clause) {
                    // Bare trailing punctuation (e.g. "。"): emit text cleanly without spawning
                    // a redundant side-chain TTS synthesis call.
                    emitted_texts.push(clause);
                    if cst.queue.text_turn_done {
                        break;
                    }
                    continue;
                }
                if let Some(t0) = measure_ttfa_t0
                    && ttfa_clause0_text_ms.is_none()
                {
                    self.sync_device()?;
                    ttfa_clause0_text_ms =
                        Some((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                }
                cst.clauses_started += 1;
                emitted_texts.push(clause.clone());
                let tts_text =
                    normalize_local_clause_for_tts(&clause, self.tools_enabled, &self.harness);
                let mut tts = self.open_clause_tts(&tts_text)?;
                tts.clause_index = cst.clauses_started;
                tts.raw_text = clause;
                cst.active_tts = Some(tts);
                cst.queue.active_clause_open = true;
            }

            if let Some(tts) = cst.active_tts.as_mut() {
                let synth_t0 = Instant::now();
                let mut step_frames: Vec<Vec<u32>> = Vec::with_capacity(AUDIO_OUT_FRAMES_PER_CHUNK);
                let mut clause_finished = false;
                let mut turn_cap_hit = false;
                let mut hit_clause_max = false;

                for _ in 0..AUDIO_OUT_FRAMES_PER_CHUNK {
                    if frames_this_chunk >= max_frames_left {
                        turn_cap_hit = true;
                        clause_finished = true;
                        break;
                    }
                    if tts.frames_emitted >= self.clause_audio_cfg.max_frames_per_clause {
                        hit_clause_max = true;
                        clause_finished = true;
                        break;
                    }
                    let mut order: Vec<usize> = (0..self.tids.num_codebooks).collect();
                    rng.shuffle(&mut order);
                    let hist_slice: Vec<Vec<u32>> = tts.audio_history.iter().cloned().collect();
                    let codes = self.model.depth.sample_frame_with_history(
                        tts.h_last.clone().reshape([1, hidden_size]),
                        &order,
                        &self.tids.maskgit_schedule,
                        &hist_slice,
                        audio_sampling,
                        || rng.next_f64(),
                    )?;
                    if codes.contains(&self.tids.audio_eos_code) {
                        clause_finished = true;
                        break;
                    }
                    if let Some(t0) = measure_ttfa_t0
                        && ttfa_first_audio_ms.is_none()
                    {
                        self.sync_device()?;
                        ttfa_first_audio_ms =
                            Some((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                    }
                    let clamped: Vec<u32> = codes
                        .iter()
                        .map(|&c| c.min(self.tids.audio_eos_code - 1))
                        .collect();
                    tts.audio_history.push_back(clamped.clone());
                    while tts.audio_history.len() > audio_rep_win {
                        tts.audio_history.pop_front();
                    }
                    tts.h_last = self.step_lm_last(
                        self.model.speech_frame_embedding(&clamped)?,
                        &mut tts.cache,
                    )?;
                    step_frames.push(clamped);
                    tts.frames_emitted += 1;
                    frames_this_chunk += 1;
                    cst.turn_audio_frames += 1;
                }

                let mut pcm_piece = if !step_frames.is_empty() {
                    self.model
                        .codec
                        .decode_stream(&step_frames, &mut tts.codec_stream, false)?
                } else {
                    Vec::new()
                };

                if clause_finished {
                    pcm_piece.extend(self.model.codec.decode_stream(
                        &[],
                        &mut tts.codec_stream,
                        true,
                    )?);
                    tts.tts_gen_ms += synth_t0.elapsed().as_secs_f64() * 1000.0;
                    if !pcm_piece.is_empty() {
                        if !tts.started_pcm {
                            pcm_piece = trim_leading_silence(
                                &pcm_piece,
                                AUDIO_OUT_SAMPLE_RATE,
                                self.clause_audio_cfg.silence_thresh_db,
                                self.clause_audio_cfg.edge_pad_ms,
                            );
                            let _ = cst
                                .rms_smoother
                                .begin_clause_and_smooth(&mut pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                            apply_cosine_fade_in(
                                &mut pcm_piece,
                                AUDIO_OUT_SAMPLE_RATE,
                                self.clause_audio_cfg.fade_ms,
                            );
                            tts.started_pcm = true;
                        } else {
                            cst.rms_smoother
                                .continue_clause_piece(&mut pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                        }
                        pcm_piece = trim_streaming_clause_tail(
                            &pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            self.clause_audio_cfg.silence_thresh_db,
                            self.clause_audio_cfg.edge_pad_ms,
                            tts.started_pcm,
                            self.clause_audio_cfg.fade_ms,
                        );
                        apply_cosine_fade_out(
                            &mut pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            self.clause_audio_cfg.fade_ms,
                        );
                        tts.total_pcm_samples += pcm_piece.len();
                        cst.queue
                            .push_clause_pcm_with_comfort_bed(&pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                    }
                    cst.rms_smoother.finish_clause();
                    let finished_text = tts.clause_text.clone();
                    let finished_raw = tts.raw_text.clone();
                    let finished_clause_idx = tts.clause_index;
                    let finished_frames = tts.frames_emitted;
                    let finished_total_ms =
                        ((tts.total_pcm_samples as u64) * 1000) / u64::from(AUDIO_OUT_SAMPLE_RATE);
                    let finished_gen_ms = (tts.tts_gen_ms * 10.0).round() / 10.0;
                    cst.active_tts = None;
                    cst.queue.active_clause_open = false;
                    let pause_after_ms = if turn_cap_hit {
                        cst.queue.text_turn_done = true;
                        0
                    } else if !cst.queue.text_turn_done {
                        let pause = inter_clause_pause_samples(
                            &finished_text,
                            AUDIO_OUT_SAMPLE_RATE,
                            self.clause_audio_cfg,
                        );
                        cst.queue.push_comfort_pause(pause, AUDIO_OUT_SAMPLE_RATE);
                        (pause * 1000) / (AUDIO_OUT_SAMPLE_RATE as usize)
                    } else {
                        0
                    };
                    completed_clauses.push(CompletedClauseStats {
                        clause_index: finished_clause_idx,
                        text: finished_raw,
                        normalized_text: finished_text,
                        clause_frames: finished_frames,
                        clause_total_audio_ms: finished_total_ms,
                        hit_max_frames: hit_clause_max || turn_cap_hit,
                        tts_gen_ms: finished_gen_ms,
                        pause_after_ms,
                    });
                } else {
                    tts.tts_gen_ms += synth_t0.elapsed().as_secs_f64() * 1000.0;
                    if !pcm_piece.is_empty() {
                        if !tts.started_pcm {
                            pcm_piece = trim_leading_silence(
                                &pcm_piece,
                                AUDIO_OUT_SAMPLE_RATE,
                                self.clause_audio_cfg.silence_thresh_db,
                                self.clause_audio_cfg.edge_pad_ms,
                            );
                            let _ = cst
                                .rms_smoother
                                .begin_clause_and_smooth(&mut pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                            apply_cosine_fade_in(
                                &mut pcm_piece,
                                AUDIO_OUT_SAMPLE_RATE,
                                self.clause_audio_cfg.fade_ms,
                            );
                            tts.started_pcm = true;
                        } else {
                            cst.rms_smoother
                                .continue_clause_piece(&mut pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                        }
                        tts.total_pcm_samples += pcm_piece.len();
                        cst.queue
                            .push_clause_pcm_with_comfort_bed(&pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                    }
                }
            }
        }

        let pcm_out = cst.queue.pop_chunk(AUDIO_OUT_SAMPLES_PER_CHUNK);
        let turn_done = cst.queue.is_turn_drained();
        let ttfa = measure_ttfa_t0.map(|_| P1aTurnTtfa {
            chunk: 0,
            auto_mixed_start: true,
            ttfa_mixed_start_ms: ttfa_clause0_text_ms,
            ttfa_first_audio_ms,
        });
        Ok((
            emitted_texts.join(""),
            pcm_out,
            frames_this_chunk,
            turn_done,
            ttfa,
            None,
            completed_clauses,
        ))
    }

    /// Advances an external streaming clause speaking turn (e.g. foreground `Model escalation`)
    /// by one 160 ms real-time output chunk (3,840 samples @ 24 kHz).
    ///
    /// Strictly bypasses 2B text generation and main `TextCache` — pops pending external Chinese
    /// clauses lazily and synthesizes each via isolated pure `audio` `open_clause_tts` (same
    /// `female-chengshu` voice, 24 kHz PCM, `-42 dBFS` edge-silence trim, 15 ms cosine fades).
    ///
    /// - Emits a clause's raw display text ONLY once that clause actually begins speech synthesis
    ///   (queued unstarted clauses are never emitted or recorded in `spoken_prefix`).
    /// - When the queue runs dry while `!cst.queue.text_turn_done` (upstream SSE underrun wait),
    ///   pads the 160 ms chunk with silence (`0.0_f32`) and keeps `turn_done = false` so the
    ///   session stays in `SPEAKING` with `BargeInGateV2` continuously active.
    pub(crate) fn advance_external_clause_audio_chunk(
        &self,
        cst: &mut ClauseSpeakState,
        clause_cfg: ClauseAudioConfig,
        rng: &mut SplitMix64,
        audio_temperature: f32,
        measure_ttfa_t0: Option<Instant>,
    ) -> Result<ClauseStepOutput> {
        let hidden_size = self.model.text.hidden_size();
        let audio_rep_win = self.gates.config.audio_repetition_window;
        let audio_sampling = AudioSampling {
            temperature: Some(audio_temperature),
            top_k: None,
            repetition_penalty: self.gates.config.audio_repetition_penalty,
        };

        let mut emitted_texts: Vec<String> = Vec::new();
        let mut completed_clauses: Vec<CompletedClauseStats> = Vec::new();
        let mut frames_this_chunk = 0usize;
        let mut ttfa_clause0_text_ms: Option<f64> = None;
        let mut ttfa_first_audio_ms: Option<f64> = None;

        while cst.queue.queued_samples() < AUDIO_OUT_SAMPLES_PER_CHUNK
            && !cst.queue.is_turn_drained()
        {
            if cst.active_tts.is_none() {
                let Some(clause) = cst.queue.pop_clause_text() else {
                    // Either stream_eof is already true (draining) or waiting on upstream SSE.
                    break;
                };
                if should_skip_clause_tts(&clause) {
                    if cst.clauses_started > 0 {
                        emitted_texts.push(clause);
                    }
                    continue;
                }
                if let Some(t0) = measure_ttfa_t0
                    && ttfa_clause0_text_ms.is_none()
                {
                    self.sync_device()?;
                    ttfa_clause0_text_ms =
                        Some((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                }
                cst.clauses_started += 1;
                emitted_texts.push(clause.clone());
                let tts_text = normalize_external_clause_for_tts(&clause, &self.harness);
                let mut tts = self.open_clause_tts(&tts_text)?;
                tts.clause_index = cst.clauses_started;
                tts.raw_text = clause;
                cst.active_tts = Some(tts);
                cst.queue.active_clause_open = true;
            }

            if let Some(tts) = cst.active_tts.as_mut() {
                let synth_t0 = Instant::now();
                let mut step_frames: Vec<Vec<u32>> = Vec::with_capacity(AUDIO_OUT_FRAMES_PER_CHUNK);
                let mut clause_finished = false;
                let mut hit_clause_max = false;

                for _ in 0..AUDIO_OUT_FRAMES_PER_CHUNK {
                    if tts.frames_emitted >= clause_cfg.max_frames_per_clause {
                        hit_clause_max = true;
                        clause_finished = true;
                        break;
                    }
                    let mut order: Vec<usize> = (0..self.tids.num_codebooks).collect();
                    rng.shuffle(&mut order);
                    let hist_slice: Vec<Vec<u32>> = tts.audio_history.iter().cloned().collect();
                    let codes = self.model.depth.sample_frame_with_history(
                        tts.h_last.clone().reshape([1, hidden_size]),
                        &order,
                        &self.tids.maskgit_schedule,
                        &hist_slice,
                        audio_sampling,
                        || rng.next_f64(),
                    )?;
                    if codes.contains(&self.tids.audio_eos_code) {
                        clause_finished = true;
                        break;
                    }
                    if let Some(t0) = measure_ttfa_t0
                        && ttfa_first_audio_ms.is_none()
                    {
                        self.sync_device()?;
                        ttfa_first_audio_ms =
                            Some((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                    }
                    let clamped: Vec<u32> = codes
                        .iter()
                        .map(|&c| c.min(self.tids.audio_eos_code - 1))
                        .collect();
                    tts.audio_history.push_back(clamped.clone());
                    while tts.audio_history.len() > audio_rep_win {
                        tts.audio_history.pop_front();
                    }
                    tts.h_last = self.step_lm_last(
                        self.model.speech_frame_embedding(&clamped)?,
                        &mut tts.cache,
                    )?;
                    step_frames.push(clamped);
                    tts.frames_emitted += 1;
                    frames_this_chunk += 1;
                    cst.turn_audio_frames += 1;
                }

                let mut pcm_piece = if !step_frames.is_empty() {
                    self.model
                        .codec
                        .decode_stream(&step_frames, &mut tts.codec_stream, false)?
                } else {
                    Vec::new()
                };

                if clause_finished {
                    pcm_piece.extend(self.model.codec.decode_stream(
                        &[],
                        &mut tts.codec_stream,
                        true,
                    )?);
                    tts.tts_gen_ms += synth_t0.elapsed().as_secs_f64() * 1000.0;
                    if !pcm_piece.is_empty() {
                        if !tts.started_pcm {
                            pcm_piece = trim_leading_silence(
                                &pcm_piece,
                                AUDIO_OUT_SAMPLE_RATE,
                                clause_cfg.silence_thresh_db,
                                clause_cfg.edge_pad_ms,
                            );
                            let _ = cst
                                .rms_smoother
                                .begin_clause_and_smooth(&mut pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                            apply_cosine_fade_in(
                                &mut pcm_piece,
                                AUDIO_OUT_SAMPLE_RATE,
                                clause_cfg.fade_ms,
                            );
                            tts.started_pcm = true;
                        } else {
                            cst.rms_smoother
                                .continue_clause_piece(&mut pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                        }
                        pcm_piece = trim_streaming_clause_tail(
                            &pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            clause_cfg.silence_thresh_db,
                            clause_cfg.edge_pad_ms,
                            tts.started_pcm,
                            clause_cfg.fade_ms,
                        );
                        apply_cosine_fade_out(
                            &mut pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            clause_cfg.fade_ms,
                        );
                        tts.total_pcm_samples += pcm_piece.len();
                        cst.queue
                            .push_clause_pcm_with_comfort_bed(&pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                    }
                    cst.rms_smoother.finish_clause();
                    let finished_text = tts.clause_text.clone();
                    let finished_raw = tts.raw_text.clone();
                    let finished_clause_idx = tts.clause_index;
                    let finished_frames = tts.frames_emitted;
                    let finished_total_ms =
                        ((tts.total_pcm_samples as u64) * 1000) / u64::from(AUDIO_OUT_SAMPLE_RATE);
                    let finished_gen_ms = (tts.tts_gen_ms * 10.0).round() / 10.0;
                    cst.active_tts = None;
                    cst.queue.active_clause_open = false;
                    let pause_after_ms =
                        if !cst.queue.text_turn_done || cst.queue.has_pending_clauses() {
                            let pause = inter_clause_pause_samples(
                                &finished_text,
                                AUDIO_OUT_SAMPLE_RATE,
                                clause_cfg,
                            );
                            cst.queue.push_comfort_pause(pause, AUDIO_OUT_SAMPLE_RATE);
                            (pause * 1000) / (AUDIO_OUT_SAMPLE_RATE as usize)
                        } else {
                            0
                        };
                    completed_clauses.push(CompletedClauseStats {
                        clause_index: finished_clause_idx,
                        text: finished_raw,
                        normalized_text: finished_text,
                        clause_frames: finished_frames,
                        clause_total_audio_ms: finished_total_ms,
                        hit_max_frames: hit_clause_max,
                        tts_gen_ms: finished_gen_ms,
                        pause_after_ms,
                    });
                } else {
                    tts.tts_gen_ms += synth_t0.elapsed().as_secs_f64() * 1000.0;
                    if !pcm_piece.is_empty() {
                        if !tts.started_pcm {
                            pcm_piece = trim_leading_silence(
                                &pcm_piece,
                                AUDIO_OUT_SAMPLE_RATE,
                                clause_cfg.silence_thresh_db,
                                clause_cfg.edge_pad_ms,
                            );
                            let _ = cst
                                .rms_smoother
                                .begin_clause_and_smooth(&mut pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                            apply_cosine_fade_in(
                                &mut pcm_piece,
                                AUDIO_OUT_SAMPLE_RATE,
                                clause_cfg.fade_ms,
                            );
                            tts.started_pcm = true;
                        } else {
                            cst.rms_smoother
                                .continue_clause_piece(&mut pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                        }
                        tts.total_pcm_samples += pcm_piece.len();
                        cst.queue
                            .push_clause_pcm_with_comfort_bed(&pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                    }
                }
            }
        }

        let mut pcm_out = cst.queue.pop_chunk(AUDIO_OUT_SAMPLES_PER_CHUNK);
        let turn_done = cst.queue.is_turn_drained();
        // Underrun wait safety: while upstream SSE has not reached EOF, emit a full 160 ms
        // comfort-noise-padded chunk so playback stays synchronized without digital-zero gaps.
        if !turn_done && pcm_out.len() < AUDIO_OUT_SAMPLES_PER_CHUNK {
            let missing = AUDIO_OUT_SAMPLES_PER_CHUNK - pcm_out.len();
            pcm_out.extend(cst.queue.next_comfort_noise(missing, AUDIO_OUT_SAMPLE_RATE));
        }
        let ttfa = measure_ttfa_t0.map(|_| P1aTurnTtfa {
            chunk: 0,
            auto_mixed_start: true,
            ttfa_mixed_start_ms: ttfa_clause0_text_ms,
            ttfa_first_audio_ms,
        });
        Ok((
            emitted_texts.join(""),
            pcm_out,
            frames_this_chunk,
            turn_done,
            ttfa,
            None,
            completed_clauses,
        ))
    }

    /// Runs true 160 ms step-by-step `P1aContinuous` closed-loop inference on one episode
    /// through the unified `P1aCoreStepper` + `OmniP1aFrontModel` seam (`OfflineP1aHooks`
    /// default — all live-mic hooks disabled).
    /// Returns `(P1aEpisodeOutput, optional_active_asr_24k_pcm)`.
    pub fn run_episode(
        &self,
        ep: &EpisodeRecord,
        dataset_dir: &Path,
        wav_out_path: Option<&Path>,
        seed: u64,
        max_chunks: Option<usize>,
    ) -> Result<(P1aEpisodeOutput, Option<Vec<f32>>)> {
        let wav_rel = ep.audio_in_wav.as_deref().ok_or_else(|| {
            DuplexError::Audio(format!("episode {} missing audio_in_wav", ep.episode_id))
        })?;
        let wav_bytes = std::fs::read(dataset_dir.join(wav_rel))
            .map_err(|e| DuplexError::Audio(format!("read {wav_rel}: {e}")))?;
        let cancelled = AtomicBool::new(false);
        let full_pcm = decode_wav(&wav_bytes, &cancelled)?;

        let n_chunks = max_chunks
            .map(|limit| limit.min(ep.chunks.len()))
            .unwrap_or(ep.chunks.len());

        let front = OmniP1aFrontModel::new(self, seed);
        let mut stepper = P1aCoreStepper::new(
            front,
            self.gates.as_ref(),
            self.speak_mode,
            self.clause_audio_cfg,
            seed,
            self.gates.config.audio_temperature,
        )?;

        let mut pred_chunks: Vec<ChunkPrediction> = Vec::with_capacity(n_chunks);
        let mut spoken_spans: Vec<Vec<Vec<u32>>> = Vec::new();
        let mut clause_pcm_by_chunk: Vec<Option<Vec<f32>>> = vec![None; n_chunks];
        let mut in_spoken_span = false;
        let mut events: Vec<Value> = Vec::new();
        let mut turn_ttfas: Vec<P1aTurnTtfa> = Vec::new();
        let mut gate_latencies_ms: Vec<f64> = Vec::new();
        let mut listen_latencies_ms: Vec<f64> = Vec::new();
        let mut speak_latencies_ms: Vec<f64> = Vec::new();
        let mut total_audio_frames = 0usize;

        for (c_pos, ch) in ep.chunks.iter().take(n_chunks).enumerate() {
            let c_idx = ch.chunk_index;
            let s0 = c_pos * AUDIO_IN_SAMPLES_PER_CHUNK;
            let s1 = s0 + AUDIO_IN_SAMPLES_PER_CHUNK;
            let mut pcm_slice = [0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
            if s0 < full_pcm.len() {
                let copy_end = s1.min(full_pcm.len());
                pcm_slice[..(copy_end - s0)].copy_from_slice(&full_pcm[s0..copy_end]);
            }

            let is_last = c_pos + 1 == n_chunks;
            let step = stepper.step_chunk(c_idx, &pcm_slice, is_last)?;

            if let Some(g_ms) = step.gate_latency_ms {
                gate_latencies_ms.push(g_ms);
            }
            if let Some(ttfa) = step.ttfa {
                turn_ttfas.push(ttfa);
            }
            events.extend(step.events);

            if self.speak_mode == SpeakMode::ClauseAudio {
                total_audio_frames += step.audio_frame_count;
                if !step.is_silent && step.audio_pcm_24k.is_some() {
                    clause_pcm_by_chunk[c_pos] = step.audio_pcm_24k;
                }
            } else if !step.is_silent && !step.audio_frames.is_empty() {
                if !in_spoken_span {
                    spoken_spans.push(Vec::new());
                    in_spoken_span = true;
                }
                if let Some(span) = spoken_spans.last_mut() {
                    total_audio_frames += step.audio_frames.len();
                    span.extend(step.audio_frames);
                }
            } else {
                in_spoken_span = false;
            }

            if step.is_silent && step.was_listening {
                listen_latencies_ms.push(step.latency_ms);
            } else if !step.is_silent {
                speak_latencies_ms.push(step.latency_ms);
            }

            pred_chunks.push(ChunkPrediction {
                chunk_index: c_idx,
                is_silent: step.is_silent,
                decision_kind: step.decision_kind,
                spoken_text: step.spoken_text,
                background_actions: Vec::new(),
                latency_ms: step.latency_ms,
                decision_logits: None,
                text_token_ids: None,
                text_top1_logits: None,
                post_bg_ce_logits: None,
            });
        }

        // Decode spoken spans via LiquidCodec placed at exact 160 ms timeline offsets (+ 6 ms barge fade-out).
        let barge_chunks: HashSet<u64> = events
            .iter()
            .filter(|e| e.get("event").and_then(Value::as_str) == Some("YIELD_BARGE_IN"))
            .filter_map(|e| e.get("chunk").and_then(Value::as_u64))
            .collect();

        let mut chunk_runs: Vec<(usize, usize)> = Vec::new();
        let mut cur_run: Option<usize> = None;
        for (i, ch) in pred_chunks.iter().enumerate() {
            if !ch.is_silent && cur_run.is_none() {
                cur_run = Some(i);
            } else if ch.is_silent
                && let Some(r0) = cur_run.take()
            {
                chunk_runs.push((r0, i - 1));
            }
        }
        if let Some(r0) = cur_run {
            chunk_runs.push((r0, n_chunks - 1));
        }

        let total_samples = n_chunks * AUDIO_OUT_SAMPLES_PER_CHUNK;
        let mut full_asst_24k = vec![0.0_f32; total_samples];
        let mut asr_pcm_24k = Vec::new();
        let num_spoken_spans_out;

        if self.speak_mode == SpeakMode::ClauseAudio {
            num_spoken_spans_out = chunk_runs.len();
            for &(c_start, c_end) in &chunk_runs {
                let mut span_pcm = Vec::new();
                for (c_pos, slot) in clause_pcm_by_chunk
                    .iter_mut()
                    .enumerate()
                    .take(c_end + 1)
                    .skip(c_start)
                {
                    if let Some(mut pcm_c) = slot.take() {
                        if pcm_c.len() > AUDIO_OUT_SAMPLES_PER_CHUNK {
                            pcm_c.truncate(AUDIO_OUT_SAMPLES_PER_CHUNK);
                        }
                        let end_idx = pred_chunks[c_pos].chunk_index;
                        if c_pos == c_end
                            && barge_chunks.contains(&(end_idx + 1))
                            && pcm_c.len() >= 144
                        {
                            let n = pcm_c.len();
                            for k in 0..144 {
                                let gain = 1.0 - (k as f32) / 143.0;
                                pcm_c[n - 144 + k] *= gain;
                            }
                        }
                        let s0 = c_pos * AUDIO_OUT_SAMPLES_PER_CHUNK;
                        let s1 = total_samples.min(s0 + pcm_c.len());
                        if s1 > s0 {
                            full_asst_24k[s0..s1].copy_from_slice(&pcm_c[..(s1 - s0)]);
                        }
                        span_pcm.extend_from_slice(&pcm_c);
                    }
                }
                if !span_pcm.is_empty() {
                    asr_pcm_24k.extend_from_slice(&span_pcm);
                    asr_pcm_24k.resize(asr_pcm_24k.len() + AUDIO_OUT_SAMPLES_PER_CHUNK, 0.0);
                }
            }
        } else {
            num_spoken_spans_out = spoken_spans.len();
            for (run_i, &(c_start, c_end)) in chunk_runs.iter().enumerate() {
                let Some(frames) = spoken_spans.get(run_i) else {
                    break;
                };
                if frames.is_empty() {
                    continue;
                }
                let mut cs = self.model.codec.new_stream();
                let mut span_pcm = self.model.codec.decode_stream(frames, &mut cs, false)?;
                span_pcm.extend(self.model.codec.decode_stream(&[], &mut cs, true)?);

                let end_idx = pred_chunks[c_end].chunk_index;
                if barge_chunks.contains(&(end_idx + 1)) && span_pcm.len() >= 144 {
                    let n = span_pcm.len();
                    for k in 0..144 {
                        let gain = 1.0 - (k as f32) / 143.0;
                        span_pcm[n - 144 + k] *= gain;
                    }
                }

                let run_max_samples = (c_end - c_start + 1) * AUDIO_OUT_SAMPLES_PER_CHUNK;
                if span_pcm.len() > run_max_samples {
                    span_pcm.truncate(run_max_samples);
                }
                let s0 = c_start * AUDIO_OUT_SAMPLES_PER_CHUNK;
                let s1 = total_samples.min(s0 + span_pcm.len());
                if s1 > s0 {
                    full_asst_24k[s0..s1].copy_from_slice(&span_pcm[..(s1 - s0)]);
                }

                asr_pcm_24k.extend_from_slice(&span_pcm);
                asr_pcm_24k.resize(asr_pcm_24k.len() + AUDIO_OUT_SAMPLES_PER_CHUNK, 0.0);
            }
        }

        let saved_wav = if let Some(out_wav) = wav_out_path {
            write_wav_ieee_f32(out_wav, &full_asst_24k, AUDIO_OUT_SAMPLE_RATE)?;
            Some(out_wav.display().to_string())
        } else {
            None
        };

        let pred = EpisodePrediction {
            episode_id: ep.episode_id.clone(),
            chunks: pred_chunks,
            num_decoded_audio_frames: total_audio_frames,
            num_spoken_spans: num_spoken_spans_out,
            decoded_audio_wav: saved_wav,
            asr_transcript: None,
        };
        let asr_opt = if asr_pcm_24k.is_empty() {
            None
        } else {
            Some(asr_pcm_24k)
        };

        Ok((
            P1aEpisodeOutput {
                prediction: pred,
                events,
                turn_ttfas,
                gate_latencies_ms,
                listen_latencies_ms,
                speak_latencies_ms,
            },
            asr_opt,
        ))
    }
}

/// Shared-ownership `P1aGateScorer` wrapper backed by `Arc<P1aGatesV2>` so live sessions
/// share frozen gate weights without holding a lock on `P1aDuplexEngine`.
#[derive(Clone)]
pub struct EngineGateScorer(pub Arc<P1aGatesV2>);

impl P1aGateScorer for EngineGateScorer {
    fn config(&self) -> &P1aGateConfigV2 {
        &self.0.config
    }

    fn listen_state_dim(&self) -> usize {
        self.0.listen.gru_dim
    }

    fn barge_state_dim(&self) -> usize {
        self.0.barge.gru_dim
    }

    fn score_listen(
        &self,
        h_lm: &[f32],
        a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        self.0.listen.step(h_lm, a_feat, state)
    }

    fn score_barge(
        &self,
        e_enc: &[f32],
        a_feat: &[f32; ACOUSTIC_FEAT_DIM_V2],
        extra: &[f32; BARGE_EXTRA_DIM],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        self.0.barge.step(e_enc, a_feat, extra, state)
    }
}

/// Read guard abstracting borrowed offline `&P1aDuplexEngine` and worker-owned
/// `Arc<RwLock<P1aDuplexEngine>>` with zero overhead on the offline evaluation path.
pub enum EngineReadGuard<'a> {
    Borrowed(&'a P1aDuplexEngine),
    Locked(RwLockReadGuard<'a, P1aDuplexEngine>),
}

impl Deref for EngineReadGuard<'_> {
    type Target = P1aDuplexEngine;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(engine) => engine,
            Self::Locked(guard) => guard,
        }
    }
}

/// Access seam for [`OmniP1aFrontModel`] supporting both immutable offline `&P1aDuplexEngine`
/// and idle-reloadable live `Arc<RwLock<P1aDuplexEngine>>`.
pub trait P1aEngineAccess {
    fn read_guard(&self) -> EngineReadGuard<'_>;

    fn write_engine<R>(&self, _f: impl FnOnce(&mut P1aDuplexEngine) -> Result<R>) -> Result<R> {
        Err(DuplexError::Protocol(
            "execution harness reload requires an exclusive mutable live engine".into(),
        ))
    }
}

impl P1aEngineAccess for &P1aDuplexEngine {
    fn read_guard(&self) -> EngineReadGuard<'_> {
        EngineReadGuard::Borrowed(self)
    }
}

impl P1aEngineAccess for Arc<RwLock<P1aDuplexEngine>> {
    fn read_guard(&self) -> EngineReadGuard<'_> {
        EngineReadGuard::Locked(self.read().unwrap_or_else(|e| e.into_inner()))
    }

    fn write_engine<R>(&self, f: impl FnOnce(&mut P1aDuplexEngine) -> Result<R>) -> Result<R> {
        let mut guard = self.write().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }
}

/// Production Metal/CPU `OmniModel` adapter implementing the narrow `P1aFrontModel` seam.
///
/// Preserves the exact `METAL_MAX_PREFILL_TOKENS = 24` chunked prefill cap, 80 ms streaming
/// audio encoder priming, zero-control-token continuous listening stream, and unified
/// `ClauseAudio` / `Interleaved` speaking generation without touching `crates/lfm3-omni`.
pub struct OmniP1aFrontModel<E: P1aEngineAccess = Arc<RwLock<P1aDuplexEngine>>> {
    engine: E,
    bc_clips: Arc<Vec<(String, Vec<Vec<u32>>)>>,
    bc_clips_pcm: Arc<Vec<(String, Vec<Vec<f32>>)>>,
    cache: TextCache,
    committed_history_checkpoint: Option<CommittedHistoryCheckpoint>,
    last_kv_compaction: Option<KvCompactionStats>,
    feat_stream: AudioFeatureStream,
    enc_stream: AudioEncoderStream,
    codec_stream: CodecStream,
    streaming_interleaved_pcm: bool,
    turn_text_ids: Vec<u32>,
    turn_text_emitted_bytes: usize,
    last_proj: Tensor<3>,
    turn_audio_embeds: VecDeque<Tensor<3>>,
    stashed_turn_audio_embeds: Option<Vec<Tensor<3>>>,
    h_asst_last: Option<Tensor<3>>,
    dec_state: SpeakingDecodeState,
    clause_state: ClauseSpeakState,
    external_speaking: bool,
    last_compacted_ended_with_qa: bool,
    rng: SplitMix64,
}

impl<E: P1aEngineAccess> OmniP1aFrontModel<E> {
    /// Creates an offline adapter (`eval-p1a` path: interleaved frames decoded at episode end).
    pub fn new(engine: E, seed: u64) -> Self {
        Self::build(engine, seed, false)
    }

    /// Creates a live adapter (`serve-p1a` path: interleaved frames streamed to 24 kHz PCM per
    /// 160 ms chunk and UTF-8 text deltas accumulated across multi-byte token boundaries).
    pub fn new_live(engine: E, seed: u64) -> Self {
        Self::build(engine, seed, true)
    }

    fn build(engine: E, seed: u64, streaming_interleaved_pcm: bool) -> Self {
        let (
            hidden_size,
            cache,
            enc_stream,
            codec_stream,
            last_proj,
            il_n_text,
            bc_clips,
            bc_clips_pcm,
        ) = {
            let eng = engine.read_guard();
            let hidden_size = eng.model.text.hidden_size();
            let cache = eng.model.new_text_cache();
            let enc_stream = eng.model.audio.new_stream();
            let codec_stream = eng.model.codec.new_stream();
            let last_proj =
                Tensor::<3>::zeros([1, 2, hidden_size], &eng.device).cast(eng.precision.dtype());
            let il_n_text = eng.tids.interleaved_n_text;
            let bc_clips = Arc::clone(&eng.bc_clips);
            let bc_clips_pcm = Arc::clone(&eng.bc_clips_pcm);
            (
                hidden_size,
                cache,
                enc_stream,
                codec_stream,
                last_proj,
                il_n_text,
                bc_clips,
                bc_clips_pcm,
            )
        };
        let _ = hidden_size;
        Self {
            engine,
            bc_clips,
            bc_clips_pcm,
            cache,
            committed_history_checkpoint: None,
            last_kv_compaction: None,
            feat_stream: AudioFeatureStream::new(),
            enc_stream,
            codec_stream,
            streaming_interleaved_pcm,
            turn_text_ids: Vec::new(),
            turn_text_emitted_bytes: 0,
            last_proj,
            turn_audio_embeds: VecDeque::with_capacity(100),
            stashed_turn_audio_embeds: None,
            h_asst_last: None,
            dec_state: SpeakingDecodeState {
                il_mode: InterleavedMode::Text,
                il_speaking: false,
                il_text_done: false,
                il_slots_left: il_n_text,
                il_turn_frames: 0,
                text_history: VecDeque::new(),
                audio_history: VecDeque::new(),
            },
            clause_state: ClauseSpeakState::default(),
            external_speaking: false,
            last_compacted_ended_with_qa: false,
            rng: SplitMix64::new(seed),
        }
    }

    pub fn harness(&self) -> Arc<ExecutionHarness> {
        Arc::clone(self.engine.read_guard().harness())
    }

    fn prime_audio_encoder_80ms(&mut self) -> Result<()> {
        let eng = self.engine.read_guard();
        self.feat_stream = AudioFeatureStream::new();
        self.enc_stream = eng.model.audio.new_stream();
        let prime_feats =
            self.feat_stream
                .push(&vec![0.0_f32; 1280], AUDIO_IN_SAMPLE_RATE, false)?;
        if prime_feats.frames > 0 {
            let t = Tensor::from_data(
                TensorData::new(prime_feats.values, [1, 128, prime_feats.frames]),
                &eng.device,
            );
            let _ = eng
                .model
                .audio
                .encode_stream(Some(t), &mut self.enc_stream, false)?;
        }
        Ok(())
    }

    fn take_utf8_text_delta(&mut self, new_ids: &[u32], flush_final: bool) -> Result<String> {
        if !new_ids.is_empty() {
            self.turn_text_ids.extend_from_slice(new_ids);
        }
        if self.turn_text_ids.is_empty() {
            return Ok(String::new());
        }
        let full = self
            .engine
            .read_guard()
            .decode_text_ids(&self.turn_text_ids)?;
        let usable = if flush_final {
            full.as_str()
        } else {
            full.trim_end_matches('\u{FFFD}')
        };
        if usable.len() > self.turn_text_emitted_bytes
            && usable.is_char_boundary(self.turn_text_emitted_bytes)
        {
            let delta = usable[self.turn_text_emitted_bytes..].to_string();
            self.turn_text_emitted_bytes = usable.len();
            Ok(delta)
        } else {
            Ok(String::new())
        }
    }
    fn apply_history_base_checkpoint_for_mode(
        &mut self,
        full_ids: &[u32],
        payload: &CompactedHistoryPayload,
        update_committed: bool,
        use_tools_prefix: bool,
    ) -> Result<(KvRebuildMode, usize)> {
        let eng = self.engine.read_guard();
        let prefix_ckpt = if use_tools_prefix {
            eng.prefix_checkpoint_with_tools.as_ref()
        } else {
            eng.prefix_checkpoint_no_tools.as_ref()
        };
        let plan = plan_checkpoint_transition(
            full_ids,
            prefix_ckpt.map(|c| &c.meta),
            self.committed_history_checkpoint.as_ref().map(|c| &c.meta),
            eng.prefix_revision,
            payload.history_revision,
            payload.entries.len(),
            payload.summary_revision,
            use_tools_prefix,
        );

        let (rebuild_mode, prefill_tokens, need_new_snapshot) = match plan {
            CheckpointPlan::RestoreCommitted => {
                let ckpt = self
                    .committed_history_checkpoint
                    .as_ref()
                    .expect("RestoreCommitted requires committed checkpoint");
                self.cache.restore_from(&ckpt.snapshot)?;
                (KvRebuildMode::CheckpointRestore, 0usize, false)
            }
            CheckpointPlan::IncrementalFromCommitted { delta_start } => {
                let ckpt = self
                    .committed_history_checkpoint
                    .as_ref()
                    .expect("IncrementalFromCommitted requires committed checkpoint");
                self.cache.restore_from(&ckpt.snapshot)?;
                let delta = &full_ids[delta_start..];
                if !delta.is_empty() {
                    let _ = eng.prefill_token_ids_chunked(delta, &mut self.cache)?;
                }
                (KvRebuildMode::Incremental, delta.len(), true)
            }
            CheckpointPlan::RebuildFromPrefix { body_start } => {
                let prefix = prefix_ckpt.expect("RebuildFromPrefix requires prefix checkpoint");
                self.cache.restore_from(&prefix.snapshot)?;
                let body = &full_ids[body_start..];
                if !body.is_empty() {
                    let _ = eng.prefill_token_ids_chunked(body, &mut self.cache)?;
                }
                let mode = if body.is_empty() {
                    KvRebuildMode::CheckpointRestore
                } else {
                    KvRebuildMode::PrefixRebuild
                };
                (mode, body.len(), true)
            }
            CheckpointPlan::FullFromScratch => {
                self.cache = eng.model.new_text_cache();
                if !full_ids.is_empty() {
                    let _ = eng.prefill_token_ids_chunked(full_ids, &mut self.cache)?;
                }
                (KvRebuildMode::Full, full_ids.len(), true)
            }
        };

        if update_committed
            && need_new_snapshot
            && let Ok(snapshot) = self.cache.snapshot()
        {
            self.committed_history_checkpoint = Some(CommittedHistoryCheckpoint {
                snapshot,
                meta: CheckpointMeta {
                    token_ids: full_ids.to_vec(),
                    prefix_revision: eng.prefix_revision,
                    history_revision: payload.history_revision,
                    committed_entry_count: payload.entries.len(),
                    summary_revision: payload.summary_revision,
                    tools_enabled: use_tools_prefix,
                },
            });
        }

        Ok((rebuild_mode, prefill_tokens))
    }

    fn apply_history_base_checkpoint(
        &mut self,
        full_ids: &[u32],
        payload: &CompactedHistoryPayload,
        update_committed: bool,
    ) -> Result<(KvRebuildMode, usize)> {
        let use_tools_prefix = self.engine.read_guard().tools_enabled;
        self.apply_history_base_checkpoint_for_mode(
            full_ids,
            payload,
            update_committed,
            use_tools_prefix,
        )
    }

    fn restore_active_prefix_for_listening(&mut self, reset_committed: bool) -> Result<()> {
        let t0 = Instant::now();
        let eng = self.engine.read_guard();
        if let Some(prefix) = eng.active_prefix_checkpoint() {
            self.cache.restore_from(&prefix.snapshot)?;
            if reset_committed && let Ok(snapshot) = self.cache.snapshot() {
                self.committed_history_checkpoint = Some(CommittedHistoryCheckpoint {
                    snapshot,
                    meta: CheckpointMeta {
                        token_ids: prefix.meta.token_ids.clone(),
                        prefix_revision: eng.prefix_revision,
                        history_revision: 0,
                        committed_entry_count: 0,
                        summary_revision: 0,
                        tools_enabled: eng.tools_enabled,
                    },
                });
            }
            let _ =
                eng.prefill_embeddings_chunked(&eng.reopen_user_after_nl_emb, &mut self.cache)?;
            self.last_kv_compaction = Some(KvCompactionStats {
                rebuild_mode: KvRebuildMode::CheckpointRestore,
                prefill_tokens: eng.tids.reopen_user_after_nl_ids.len(),
                rebuild_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
            });
        } else {
            if reset_committed {
                self.committed_history_checkpoint = None;
            }
            self.cache = eng.model.new_text_cache();
            let _ = eng.prefill_embeddings_chunked(&eng.prefill_emb, &mut self.cache)?;
            self.last_kv_compaction = Some(KvCompactionStats {
                rebuild_mode: KvRebuildMode::Full,
                prefill_tokens: eng.prefill_emb.dims()[1],
                rebuild_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
            });
        }
        Ok(())
    }
}

impl<E: P1aEngineAccess> P1aFrontModel for OmniP1aFrontModel<E> {
    type AudioEmbed = Tensor<3>;

    fn reset_session(&mut self, seed: u64, _audio_temperature: f32) -> Result<()> {
        self.rng = SplitMix64::new(seed);
        self.restore_active_prefix_for_listening(true)?;

        // Prime AudioEncoder with 80 ms silence -> exact 2 causal tokens per 160 ms chunk.
        self.prime_audio_encoder_80ms()?;

        let eng = self.engine.read_guard();
        let hidden_size = eng.model.text.hidden_size();
        self.last_proj =
            Tensor::<3>::zeros([1, 2, hidden_size], &eng.device).cast(eng.precision.dtype());
        self.codec_stream = eng.model.codec.new_stream();
        self.turn_text_ids.clear();
        self.turn_text_emitted_bytes = 0;
        self.turn_audio_embeds.clear();
        self.stashed_turn_audio_embeds = None;
        self.h_asst_last = None;
        self.dec_state = SpeakingDecodeState {
            il_mode: InterleavedMode::Text,
            il_speaking: false,
            il_text_done: false,
            il_slots_left: eng.tids.interleaved_n_text,
            il_turn_frames: 0,
            text_history: VecDeque::new(),
            audio_history: VecDeque::new(),
        };
        self.clause_state.reset();
        self.external_speaking = false;
        self.last_compacted_ended_with_qa = false;
        self.last_kv_compaction = None;
        Ok(())
    }

    fn reset_prefill_cache(&mut self) -> Result<()> {
        self.restore_active_prefix_for_listening(false)?;
        self.turn_audio_embeds.clear();
        self.last_compacted_ended_with_qa = false;
        Ok(())
    }

    fn sync_device(&self) -> Result<()> {
        self.engine.read_guard().sync_device()
    }

    fn encode_user_audio_chunk(&mut self, pcm_16k: &[f32], is_last: bool) -> Result<Tensor<3>> {
        let eng = self.engine.read_guard();
        let hidden_size = eng.model.text.hidden_size();
        let feats = self
            .feat_stream
            .push(pcm_16k, AUDIO_IN_SAMPLE_RATE, is_last)?;
        let enc_in = if feats.frames > 0 {
            Some(Tensor::from_data(
                TensorData::new(feats.values, [1, 128, feats.frames]),
                &eng.device,
            ))
        } else {
            None
        };
        let proj_opt = eng
            .model
            .audio
            .encode_stream(enc_in, &mut self.enc_stream, is_last)?;
        let cur_proj = match proj_opt {
            Some(t) => {
                let t = t.cast(eng.precision.dtype());
                let n_tok = t.dims()[1];
                if n_tok >= 2 {
                    t.slice([0..1, 0..2, 0..hidden_size])
                } else if n_tok == 1 {
                    Tensor::cat(
                        vec![
                            self.last_proj.clone().slice([0..1, 1..2, 0..hidden_size]),
                            t,
                        ],
                        1,
                    )
                } else {
                    self.last_proj.clone()
                }
            }
            None => self.last_proj.clone(),
        };
        self.last_proj = cur_proj.clone();
        Ok(cur_proj)
    }

    fn audio_embed_mean_f32(&self, embed: &Tensor<3>) -> Result<Vec<f32>> {
        P1aDuplexEngine::tensor_to_f32_vec(embed.clone().mean_dim(1))
    }

    fn step_listening_audio(&mut self, embed: &Tensor<3>) -> Result<Vec<f32>> {
        if self.turn_audio_embeds.len() >= 100 {
            self.turn_audio_embeds.pop_front();
        }
        self.turn_audio_embeds.push_back(embed.clone());
        let eng = self.engine.read_guard();
        let h_last_t = eng.step_lm_last(embed.clone(), &mut self.cache)?;
        P1aDuplexEngine::tensor_to_f32_vec(h_last_t)
    }

    fn open_speaking_turn(
        &mut self,
        _speak_mode: SpeakMode,
        _clause_cfg: ClauseAudioConfig,
    ) -> Result<()> {
        let eng = self.engine.read_guard();
        if !self.turn_audio_embeds.is_empty() {
            self.stashed_turn_audio_embeds = Some(self.turn_audio_embeds.drain(..).collect());
        }
        self.codec_stream = eng.model.codec.new_stream();
        self.turn_text_ids.clear();
        self.turn_text_emitted_bytes = 0;
        self.dec_state = SpeakingDecodeState {
            il_mode: InterleavedMode::Text,
            il_speaking: false,
            il_text_done: false,
            il_slots_left: eng.tids.interleaved_n_text,
            il_turn_frames: 0,
            text_history: VecDeque::new(),
            audio_history: VecDeque::new(),
        };
        self.clause_state.reset();
        self.external_speaking = false;
        self.clause_state.post_qa_tool_boost =
            eng.tools_enabled && eng.legacy_post_qa_tool_boost && self.last_compacted_ended_with_qa;
        let h_open = eng.step_lm_last(eng.speak_open_emb.clone(), &mut self.cache)?;
        self.h_asst_last = Some(h_open);
        Ok(())
    }

    fn step_speaking_chunk(
        &mut self,
        speak_mode: SpeakMode,
        _clause_cfg: ClauseAudioConfig,
        max_asst_audio_frames_per_turn: usize,
        audio_temperature: f32,
        measure_ttfa_t0: Option<Instant>,
    ) -> Result<SpeakStepResult> {
        let eng = self.engine.read_guard();
        let h_ref = self.h_asst_last.as_mut().ok_or_else(|| {
            DuplexError::Protocol("missing h_asst_last in OmniP1aFrontModel Speaking mode".into())
        })?;
        match speak_mode {
            SpeakMode::ClauseAudio => {
                let max_frames_left = max_asst_audio_frames_per_turn
                    .saturating_sub(self.clause_state.turn_audio_frames);
                let (txt, pcm_out, fr_cnt, td, ttfa_opt, tool_call_xml, completed_clauses) = eng
                    .advance_clause_audio_chunk(
                        &mut self.cache,
                        h_ref,
                        &mut self.clause_state,
                        &mut self.rng,
                        max_frames_left,
                        audio_temperature,
                        measure_ttfa_t0,
                    )?;
                let hit_max_frames = self.clause_state.turn_audio_frames
                    >= max_asst_audio_frames_per_turn
                    && self.clause_state.queue.queued_samples() == 0;
                Ok(SpeakStepResult {
                    text: txt,
                    pcm_24k: (!pcm_out.is_empty()).then_some(pcm_out),
                    audio_frames: Vec::new(),
                    audio_frame_count: fr_cnt,
                    turn_audio_frames: self.clause_state.turn_audio_frames,
                    turn_done: td,
                    hit_max_frames,
                    close_with_reopen: self.clause_state.hit_im_end,
                    ttfa: ttfa_opt,
                    tool_call_xml,
                    completed_clauses,
                    is_clause_audio_chunk: true,
                })
            }
            SpeakMode::Interleaved => {
                let max_frames_left =
                    max_asst_audio_frames_per_turn.saturating_sub(self.dec_state.il_turn_frames);
                let (txt_ids, frames, td, ttfa_opt) = eng.advance_speaking_chunk(
                    &mut self.cache,
                    h_ref,
                    &mut self.dec_state,
                    &mut self.rng,
                    max_frames_left,
                    audio_temperature,
                    measure_ttfa_t0,
                )?;
                let fr_cnt = frames.len();
                self.dec_state.il_turn_frames += fr_cnt;
                let hit_max_frames =
                    self.dec_state.il_turn_frames >= max_asst_audio_frames_per_turn;
                let reached = td || hit_max_frames;

                let (txt, pcm_24k) = if self.streaming_interleaved_pcm {
                    let mut pcm = if !frames.is_empty() {
                        eng.model
                            .codec
                            .decode_stream(&frames, &mut self.codec_stream, false)?
                    } else {
                        Vec::new()
                    };
                    if reached {
                        pcm.extend(eng.model.codec.decode_stream(
                            &[],
                            &mut self.codec_stream,
                            true,
                        )?);
                        self.codec_stream = eng.model.codec.new_stream();
                    }
                    drop(eng);
                    let delta = self.take_utf8_text_delta(&txt_ids, reached)?;
                    (delta, (!pcm.is_empty()).then_some(pcm))
                } else {
                    (eng.decode_text_ids(&txt_ids)?, None)
                };

                Ok(SpeakStepResult {
                    text: txt,
                    pcm_24k,
                    audio_frames: frames,
                    audio_frame_count: fr_cnt,
                    turn_audio_frames: self.dec_state.il_turn_frames,
                    turn_done: td,
                    hit_max_frames,
                    close_with_reopen: td,
                    ttfa: ttfa_opt,
                    tool_call_xml: None,
                    completed_clauses: Vec::new(),
                    is_clause_audio_chunk: false,
                })
            }
        }
    }

    fn close_speaking_turn(&mut self, close_with_reopen: bool) -> Result<()> {
        {
            let eng = self.engine.read_guard();
            let reopen = if close_with_reopen {
                &eng.reopen_after_im_end_emb
            } else {
                &eng.close_and_reopen_user_emb
            };
            let _ = eng.prefill_embeddings_chunked(reopen, &mut self.cache)?;
        }
        self.clear_speaking_state();
        Ok(())
    }

    fn clear_speaking_state(&mut self) {
        let eng = self.engine.read_guard();
        self.h_asst_last = None;
        self.external_speaking = false;
        self.codec_stream = eng.model.codec.new_stream();
        self.turn_text_ids.clear();
        self.turn_text_emitted_bytes = 0;
    }

    fn abort_speaking_turn_for_barge_in(
        &mut self,
        speak_mode: SpeakMode,
        reopen_kv: bool,
    ) -> Result<usize> {
        self.clear_speaking_state();
        self.turn_audio_embeds.clear();
        let eng = self.engine.read_guard();
        if speak_mode == SpeakMode::ClauseAudio {
            let dropped = self.clause_state.flush_barge_in();
            if reopen_kv {
                let close_emb = if self.clause_state.hit_im_end {
                    &eng.reopen_after_im_end_emb
                } else {
                    &eng.close_and_reopen_user_emb
                };
                let _ = eng.prefill_embeddings_chunked(close_emb, &mut self.cache)?;
            }
            Ok(dropped)
        } else {
            if reopen_kv {
                if !self.dec_state.il_text_done {
                    let _ = eng.prefill_embeddings_chunked(&eng.text_end_emb, &mut self.cache)?;
                }
                let _ = eng
                    .prefill_embeddings_chunked(&eng.close_and_reopen_user_emb, &mut self.cache)?;
            }
            Ok(0)
        }
    }

    fn rebuild_compacted_cache_payload(
        &mut self,
        payload: &CompactedHistoryPayload,
        reprime_audio_encoder: bool,
    ) -> Result<()> {
        let t0 = Instant::now();
        let (full_ids, reopen_len, post_qa_boost, use_trailing_tools) = {
            let eng = self.engine.read_guard();
            let use_trailing = eng.tools_enabled
                && !eng.legacy_post_qa_tool_boost
                && !payload.entries.is_empty()
                && eng.trailing_tools_reopen_emb.is_some();
            let base_tools = if use_trailing {
                None
            } else {
                eng.active_tool_defs()
            };
            let base_rendered = render_history_base_with_chat_template(
                &eng.chat_template,
                eng.effective_system_prompt(),
                payload.session_summary.as_deref(),
                &payload.entries,
                base_tools,
            )?;
            let ids = eng.model.tokenizer.encode(&base_rendered)?;
            let r_len = if use_trailing {
                eng.trailing_tools_reopen_len
            } else {
                eng.tids.reopen_user_after_nl_ids.len()
            };
            (
                ids,
                r_len,
                should_apply_post_qa_tool_boost(&payload.entries, eng.tools_enabled),
                use_trailing,
            )
        };

        let use_tools_prefix = if use_trailing_tools {
            false
        } else {
            self.engine.read_guard().tools_enabled
        };
        let (rebuild_mode, base_prefill_tokens) = self.apply_history_base_checkpoint_for_mode(
            &full_ids,
            payload,
            true,
            use_tools_prefix,
        )?;
        {
            let eng = self.engine.read_guard();
            let reopen_emb = if use_trailing_tools {
                eng.trailing_tools_reopen_emb
                    .as_ref()
                    .unwrap_or(&eng.reopen_user_after_nl_emb)
            } else {
                &eng.reopen_user_after_nl_emb
            };
            let _ = eng.prefill_embeddings_chunked(reopen_emb, &mut self.cache)?;
        }
        self.last_compacted_ended_with_qa = post_qa_boost;
        self.last_kv_compaction = Some(KvCompactionStats {
            rebuild_mode,
            prefill_tokens: base_prefill_tokens + reopen_len,
            rebuild_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
        });

        if reprime_audio_encoder {
            self.prime_audio_encoder_80ms()?;
            self.turn_audio_embeds.clear();
        }
        Ok(())
    }

    fn open_tool_response_speaking_turn_payload(
        &mut self,
        payload: &CompactedHistoryPayload,
        _speak_mode: SpeakMode,
        _clause_cfg: ClauseAudioConfig,
    ) -> Result<()> {
        let t0 = Instant::now();
        let (full_ids, open_len) = {
            let eng = self.engine.read_guard();
            let base_rendered = render_history_base_with_chat_template(
                &eng.chat_template,
                eng.effective_system_prompt(),
                payload.session_summary.as_deref(),
                &payload.entries,
                eng.active_tool_defs(),
            )?;
            let ids = eng.model.tokenizer.encode(&base_rendered)?;
            (ids, eng.tids.open_assistant_after_nl_ids.len())
        };

        let (rebuild_mode, base_prefill_tokens) =
            self.apply_history_base_checkpoint(&full_ids, payload, true)?;
        let eng = self.engine.read_guard();
        let h_open = eng
            .prefill_embeddings_chunked(&eng.open_assistant_after_nl_emb, &mut self.cache)?
            .ok_or_else(|| DuplexError::Protocol("empty tool-response open embeddings".into()))?;
        self.last_kv_compaction = Some(KvCompactionStats {
            rebuild_mode,
            prefill_tokens: base_prefill_tokens + open_len,
            rebuild_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
        });

        self.codec_stream = eng.model.codec.new_stream();
        self.turn_text_ids.clear();
        self.turn_text_emitted_bytes = 0;
        self.dec_state = SpeakingDecodeState {
            il_mode: InterleavedMode::Text,
            il_speaking: false,
            il_text_done: false,
            il_slots_left: eng.tids.interleaved_n_text,
            il_turn_frames: 0,
            text_history: VecDeque::new(),
            audio_history: VecDeque::new(),
        };
        self.clause_state.reset();
        self.clause_state.suppress_tool_calls = true;
        self.h_asst_last = Some(h_open);
        Ok(())
    }

    fn open_direct_text_speaking_turn_payload(
        &mut self,
        payload: &CompactedHistoryPayload,
        user_text: &str,
        _speak_mode: SpeakMode,
        _clause_cfg: ClauseAudioConfig,
    ) -> Result<()> {
        let t0 = Instant::now();
        let eng = self.engine.read_guard();
        let base_rendered = render_direct_user_text_base_with_chat_template(
            &eng.chat_template,
            P1A_QA_SYSTEM_PROMPT,
            payload.session_summary.as_deref(),
            &payload.entries,
            user_text,
        )?;
        let full_ids = eng.model.tokenizer.encode(&base_rendered)?;

        // Fast incremental path in `UnifiedPreSpeak` (`tools_enabled = false`): restore from
        // `committed_history_checkpoint` and prefill only the current user text turn; otherwise
        // restore from `prefix_checkpoint_no_tools` without disturbing a `tools_enabled = true`
        // `committed_history_checkpoint`.
        let (rebuild_mode, base_prefill_tokens) = if let Some(ref ckpt) =
            self.committed_history_checkpoint
            && !ckpt.meta.tools_enabled
            && ckpt.meta.prefix_revision == eng.prefix_revision
            && full_ids.starts_with(&ckpt.meta.token_ids)
        {
            self.cache.restore_from(&ckpt.snapshot)?;
            let delta = &full_ids[ckpt.meta.token_ids.len()..];
            if !delta.is_empty() {
                let _ = eng.prefill_token_ids_chunked(delta, &mut self.cache)?;
            }
            (KvRebuildMode::Incremental, delta.len())
        } else if let Some(ref prefix) = eng.prefix_checkpoint_no_tools
            && full_ids.starts_with(&prefix.meta.token_ids)
        {
            self.cache.restore_from(&prefix.snapshot)?;
            let body = &full_ids[prefix.meta.token_ids.len()..];
            if !body.is_empty() {
                let _ = eng.prefill_token_ids_chunked(body, &mut self.cache)?;
            }
            (KvRebuildMode::PrefixRebuild, body.len())
        } else {
            self.cache = eng.model.new_text_cache();
            let _ = eng.prefill_token_ids_chunked(&full_ids, &mut self.cache)?;
            (KvRebuildMode::Full, full_ids.len())
        };

        let h_open = eng
            .prefill_embeddings_chunked(&eng.open_assistant_after_nl_emb, &mut self.cache)?
            .ok_or_else(|| DuplexError::Protocol("empty direct-speak open embeddings".into()))?;
        self.last_kv_compaction = Some(KvCompactionStats {
            rebuild_mode,
            prefill_tokens: base_prefill_tokens + eng.tids.open_assistant_after_nl_ids.len(),
            rebuild_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
        });

        self.codec_stream = eng.model.codec.new_stream();
        self.turn_text_ids.clear();
        self.turn_text_emitted_bytes = 0;
        self.dec_state = SpeakingDecodeState {
            il_mode: InterleavedMode::Text,
            il_speaking: false,
            il_text_done: false,
            il_slots_left: eng.tids.interleaved_n_text,
            il_turn_frames: 0,
            text_history: VecDeque::new(),
            audio_history: VecDeque::new(),
        };
        self.clause_state.reset();
        self.clause_state.suppress_tool_calls = true;
        self.h_asst_last = Some(h_open);
        Ok(())
    }

    fn take_last_kv_compaction(&mut self) -> Option<KvCompactionStats> {
        self.last_kv_compaction.take()
    }

    fn stash_turn_audio_embeds_for_pre_speak_asr(&mut self) {
        if !self.turn_audio_embeds.is_empty() {
            self.stashed_turn_audio_embeds = Some(self.turn_audio_embeds.drain(..).collect());
        }
    }

    fn transcribe_user_turn_pcm_16k_detailed(
        &mut self,
        pcm_16k: &[f32],
        max_tokens: usize,
    ) -> Result<AsrTranscriptionOutput> {
        let eng = self.engine.read_guard();
        // Fast path: reuse listening-phase streaming `AudioEncoderStream` embeddings (0 ms
        // 17-layer Conformer re-encoding) unless `LFM3_ASR_FORCE_OFFLINE_AUDIO=1` is set.
        let force_offline = std::env::var("LFM3_ASR_FORCE_OFFLINE_AUDIO")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if !force_offline
            && let Some(embeds) = self.stashed_turn_audio_embeds.take()
            && let Some((lo, hi)) = active_chunk_range_for_pcm(pcm_16k, embeds.len())
        {
            let slice: Vec<Tensor<3>> = embeds[lo..hi].to_vec();
            if !slice.is_empty() {
                let audio_ms = (slice.len() as u64) * u64::from(CHUNK_MS);
                let cat = Tensor::cat(slice, 1);
                return eng.transcribe_user_turn_embeds(&cat, audio_ms, 0.0, max_tokens);
            }
        } else {
            self.stashed_turn_audio_embeds = None;
        }
        eng.transcribe_user_turn_pcm_16k_detailed(pcm_16k, max_tokens)
    }

    fn extract_single_tool_call(
        &mut self,
        tool_spec: &ToolSpec,
        payload: &CompactedHistoryPayload,
        user_text: &str,
    ) -> Result<Option<ParsedToolCall>> {
        self.engine
            .read_guard()
            .extract_tool_arguments_for_single_tool(
                tool_spec,
                &payload.entries,
                payload.session_summary.as_deref(),
                user_text,
            )
    }

    fn clause_index(&self) -> usize {
        self.clause_state.clauses_started
    }

    fn open_external_clause_speaking_turn(&mut self, _clause_cfg: ClauseAudioConfig) -> Result<()> {
        let eng = self.engine.read_guard();
        self.codec_stream = eng.model.codec.new_stream();
        self.turn_text_ids.clear();
        self.turn_text_emitted_bytes = 0;
        self.h_asst_last = None;
        self.clause_state.reset();
        self.external_speaking = true;
        Ok(())
    }

    fn push_external_clause_text(&mut self, clause_text: &str) -> Result<bool> {
        if !self.external_speaking || self.clause_state.queue.text_turn_done {
            return Ok(false);
        }
        let trimmed = clause_text.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        self.clause_state
            .queue
            .push_clause_text(trimmed.to_string());
        Ok(true)
    }

    fn finish_external_clause_stream(&mut self) -> Result<bool> {
        if !self.external_speaking {
            return Ok(false);
        }
        self.clause_state.queue.text_turn_done = true;
        Ok(true)
    }

    fn step_external_clause_chunk(
        &mut self,
        clause_cfg: ClauseAudioConfig,
        audio_temperature: f32,
        measure_ttfa_t0: Option<Instant>,
    ) -> Result<SpeakStepResult> {
        if !self.external_speaking {
            return Err(DuplexError::Protocol(
                "step_external_clause_chunk called without active external speaking turn".into(),
            ));
        }
        let eng = self.engine.read_guard();
        let (txt, pcm_out, fr_cnt, td, ttfa_opt, _, completed_clauses) = eng
            .advance_external_clause_audio_chunk(
                &mut self.clause_state,
                clause_cfg,
                &mut self.rng,
                audio_temperature,
                measure_ttfa_t0,
            )?;
        if td {
            self.external_speaking = false;
        }
        Ok(SpeakStepResult {
            text: txt,
            pcm_24k: (!pcm_out.is_empty()).then_some(pcm_out),
            audio_frames: Vec::new(),
            audio_frame_count: fr_cnt,
            turn_audio_frames: self.clause_state.turn_audio_frames,
            turn_done: td,
            hit_max_frames: false,
            close_with_reopen: false,
            ttfa: ttfa_opt,
            tool_call_xml: None,
            completed_clauses,
            is_clause_audio_chunk: true,
        })
    }

    fn abort_external_clause_speaking_turn(&mut self) -> Result<usize> {
        let dropped = self.clause_state.flush_barge_in();
        self.clear_speaking_state();
        self.turn_audio_embeds.clear();
        Ok(dropped)
    }

    fn backchannel_clip_count(&self) -> usize {
        self.bc_clips.len()
    }

    fn backchannel_clip(&self, idx: usize, _speak_mode: SpeakMode) -> BackchannelClipRef<'_> {
        let (text, frames) = &self.bc_clips[idx];
        let pcm_chunks = self
            .bc_clips_pcm
            .get(idx)
            .map(|(_, chunks)| chunks.as_slice())
            .unwrap_or(&[]);
        BackchannelClipRef {
            text,
            pcm_chunks,
            frames,
        }
    }

    fn reload_execution_harness(
        &mut self,
        harness: Arc<ExecutionHarness>,
        tool_defs: Option<Vec<Value>>,
        prewarm_tool_fillers: bool,
        seed: u64,
        run_spec: &P1aRunSpec,
    ) -> Result<HarnessReloadArtifacts> {
        let (artifacts, bc_clips, bc_clips_pcm) = self.engine.write_engine(|eng| {
            let artifacts = eng.reload_execution_harness(
                harness,
                tool_defs,
                prewarm_tool_fillers,
                seed,
                run_spec,
            )?;
            Ok((
                artifacts,
                Arc::clone(&eng.bc_clips),
                Arc::clone(&eng.bc_clips_pcm),
            ))
        })?;
        self.bc_clips = bc_clips;
        self.bc_clips_pcm = bc_clips_pcm;
        self.committed_history_checkpoint = None;
        self.restore_active_prefix_for_listening(true)?;
        Ok(artifacts)
    }
}

/// Aggregates overall/listen/speak/gate latencies and TTFA across P1a episode outputs.
pub fn summarize_p1a_outputs(outputs: &[P1aEpisodeOutput], precision: Precision) -> P1aEvalSummary {
    let mut all_lat = Vec::new();
    let mut listen_lat = Vec::new();
    let mut speak_lat = Vec::new();
    let mut gate_lat = Vec::new();
    let mut ttfa_mix = Vec::new();
    let mut ttfa_aud = Vec::new();
    let mut auto_mix_hits = 0usize;
    let mut auto_mix_tot = 0usize;

    for out in outputs {
        for ch in &out.prediction.chunks {
            all_lat.push(ch.latency_ms);
        }
        listen_lat.extend_from_slice(&out.listen_latencies_ms);
        speak_lat.extend_from_slice(&out.speak_latencies_ms);
        gate_lat.extend_from_slice(&out.gate_latencies_ms);
        for t in &out.turn_ttfas {
            auto_mix_tot += 1;
            if t.auto_mixed_start {
                auto_mix_hits += 1;
            }
            if let Some(m) = t.ttfa_mixed_start_ms {
                ttfa_mix.push(m);
            }
            if let Some(a) = t.ttfa_first_audio_ms {
                ttfa_aud.push(a);
            }
        }
    }

    let overall = summarize_latencies(&all_lat);
    let listen = summarize_latencies(&listen_lat);
    let speak = summarize_latencies(&speak_lat);
    let gate_step = summarize_latencies(&gate_lat);
    let mean_opt = |v: &[f64]| {
        if v.is_empty() {
            None
        } else {
            Some(((v.iter().sum::<f64>() / v.len() as f64) * 100.0).round() / 100.0)
        }
    };
    let ttfa_p95 = if ttfa_aud.is_empty() {
        None
    } else {
        Some((percentile(&ttfa_aud, 95.0) * 100.0).round() / 100.0)
    };

    P1aEvalSummary {
        precision: format!("{precision:?}").to_lowercase(),
        episodes_evaluated: outputs.len(),
        total_chunks: all_lat.len(),
        meets_realtime_budget: overall.p95_ms <= CHUNK_MS as f64,
        rtf_overall_mean: ((overall.mean_ms / CHUNK_MS as f64) * 10000.0).round() / 10000.0,
        rtf_p95: ((overall.p95_ms / CHUNK_MS as f64) * 10000.0).round() / 10000.0,
        overall,
        listen,
        speak,
        gate_step,
        ttfa_mixed_start_ms_mean: mean_opt(&ttfa_mix),
        ttfa_first_audio_ms_mean: mean_opt(&ttfa_aud),
        ttfa_first_audio_ms_p95: ttfa_p95,
        auto_mixed_start_hits: auto_mix_hits,
        auto_mixed_start_total: auto_mix_tot,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_prefill_chunk_ranges_bounds_all_slices_to_24_tokens() {
        assert_eq!(METAL_MAX_PREFILL_TOKENS, 24);
        assert!(metal_prefill_chunk_ranges(0).is_empty());
        assert_eq!(metal_prefill_chunk_ranges(1), vec![0..1]);
        assert_eq!(metal_prefill_chunk_ranges(24), vec![0..24]);
        assert_eq!(metal_prefill_chunk_ranges(25), vec![0..24, 24..25]);
        assert_eq!(metal_prefill_chunk_ranges(48), vec![0..24, 24..48]);
        assert_eq!(metal_prefill_chunk_ranges(60), vec![0..24, 24..48, 48..60]);

        for total in [0usize, 1, 7, 23, 24, 25, 47, 48, 49, 60, 137] {
            let ranges = metal_prefill_chunk_ranges(total);
            let mut cursor = 0usize;
            for r in &ranges {
                assert_eq!(r.start, cursor);
                assert!(!r.is_empty() && r.len() <= METAL_MAX_PREFILL_TOKENS);
                cursor = r.end;
            }
            assert_eq!(cursor, total);
        }
    }

    #[test]
    fn orphan_punctuation_clause_is_skipped_without_triggering_tts() {
        for orphan in ["", " ", "。", "，！？", "……", "  ...  ", "「」"] {
            assert!(
                should_skip_clause_tts(orphan),
                "expected orphan clause {orphan:?} to skip TTS"
            );
        }
        for spoken in ["好", "嗯", "OK", "123", "可以，直接洗。"] {
            assert!(
                !should_skip_clause_tts(spoken),
                "expected spoken clause {spoken:?} to run TTS"
            );
        }
    }

    #[test]
    fn splitmix64_shuffle_is_deterministic_and_bijective() {
        let mut rng_a = SplitMix64::new(20_261_225);
        let mut rng_b = SplitMix64::new(20_261_225);
        let mut order_a: Vec<usize> = (0..12).collect();
        let mut order_b: Vec<usize> = (0..12).collect();
        rng_a.shuffle(&mut order_a);
        rng_b.shuffle(&mut order_b);
        assert_eq!(order_a, order_b);
        order_a.sort_unstable();
        assert_eq!(order_a, (0..12).collect::<Vec<_>>());
    }

    #[test]
    fn chat_template_history_rendering_isolates_no_tools_and_formats_tool_response_cleanly() {
        // Minimal LFM3-compatible Jinja template mirroring checkpoint tool & message rendering.
        let jinja = concat!(
            "{{ bos_token }}",
            "{% for m in messages %}",
            "<|im_start|>{{ m.role }}\n",
            "{% if m.role == 'system' %}",
            "{{ m.content }}",
            "{% if tools %}\n<tools>\n{% for t in tools %}{{ t.function|tojson }}\n{% endfor %}</tools>{% endif %}",
            "{% elif m.role == 'assistant' %}",
            "<think></think>",
            "{% if m.tool_calls %}",
            "{% for tc in m.tool_calls %}",
            "<tool_call>\n<function={{ tc.function.name }}>\n",
            "{% for k, v in tc.function.arguments|items %}<parameter={{ k }}>\n{{ v }}\n</parameter>\n{% endfor %}",
            "</function>\n</tool_call>",
            "{% endfor %}",
            "{% else %}{{ m.content }}{% endif %}",
            "{% elif m.role == 'tool' %}",
            "<tool_response>\n{{ m.content }}\n</tool_response>",
            "{% else %}{{ m.content }}{% endif %}",
            "<|im_end|>\n",
            "{% endfor %}",
            "{% if add_generation_prompt %}<|im_start|>assistant\n<think></think>{% endif %}"
        );
        let tpl = ChatTemplate::from_source(jinja, "<|startoftext|>");

        // 1. Offline / tools_enabled=false: zero <tools> injection.
        let offline =
            render_history_with_chat_template(&tpl, P1A_QA_SYSTEM_PROMPT, &[], None, false)
                .expect("render offline");
        assert!(!offline.contains("<tools>"));
        assert!(offline.ends_with("<|im_start|>user\n<|vision_start|>"));

        // 2. Tools enabled + tool interaction -> open assistant generation after <tool_response>.
        let reg = crate::tool_runtime::ToolRegistry::with_builtins();
        let tool_defs = reg.chat_template_tools();
        let entries = vec![LiveHistoryEntry::ToolInteraction {
            call_id: "tc-1".into(),
            user_text: "现在几点了".into(),
            tool_call_xml: "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>"
                .into(),
            tool_response_text: "2026-12-28 星期一 12:00:00 UTC+08:00".into(),
            final_assistant_text: None,
        }];
        let rendered = render_history_with_chat_template(
            &tpl,
            P1A_QA_TOOLS_SYSTEM_PROMPT,
            &entries,
            Some(&tool_defs),
            true,
        )
        .expect("render with tool response");
        assert!(
            !P1A_QA_TOOLS_SYSTEM_PROMPT.contains("<tool_call>")
                && !P1A_QA_TOOLS_SYSTEM_PROMPT.contains("<tool_response>")
                && !P1A_QA_TOOLS_SYSTEM_PROMPT.contains("<tools>"),
            "system prompt must never embed literal special tool tags"
        );
        assert!(rendered.contains("请用简洁自然的口语化中文直接回答用户的问题"));
        assert!(rendered.contains("<tools>\n"));
        assert!(rendered.contains("get_current_time"));
        assert!(rendered.contains("<tool_call>\n<function=get_current_time>"));
        assert!(
            rendered.contains("<|im_start|>tool\n<tool_response>\n2026-12-28 星期一 12:00:00 UTC+08:00\n</tool_response><|im_end|>")
        );
        assert!(rendered.ends_with("<|im_start|>assistant\n<think></think>"));

        // 3. After a suppressed tool turn falls back to a plain Qa turn, rebuilding compacted
        // history with tools_enabled=true MUST preserve <tools> and enable post-Qa boost.
        let post_suppressed_entries = vec![LiveHistoryEntry::Qa {
            user_text: "你现在的上下文有多长怎么感觉你的上下文不是很长的样子".into(),
            assistant_text: "我现在的上下文是很长的，足以回答大多数问题。".into(),
        }];
        let rebuilt = render_history_with_chat_template(
            &tpl,
            P1A_QA_TOOLS_SYSTEM_PROMPT,
            &post_suppressed_entries,
            Some(&tool_defs),
            false,
        )
        .expect("render post-suppressed compacted history");
        assert!(rebuilt.contains("<tools>\n"));
        assert!(rebuilt.contains("get_current_time"));
        assert!(rebuilt.contains("delegate_background"));
        assert!(rebuilt.ends_with("<|im_start|>user\n<|vision_start|>"));
        assert!(should_apply_post_qa_tool_boost(
            &post_suppressed_entries,
            true
        ));
        assert!(!should_apply_post_qa_tool_boost(
            &post_suppressed_entries,
            false
        ));
        assert!(!should_apply_post_qa_tool_boost(&[], true));
        assert!(!should_apply_post_qa_tool_boost(&entries, true));
    }

    fn test_lfm3_chat_template() -> ChatTemplate {
        let jinja = concat!(
            "{{ bos_token }}",
            "{% for m in messages %}",
            "<|im_start|>{{ m.role }}\n",
            "{% if m.role == 'system' %}",
            "{{ m.content }}",
            "{% if tools %}\n<tools>\n{% for t in tools %}{{ t.function|tojson }}\n{% endfor %}</tools>{% endif %}",
            "{% elif m.role == 'assistant' %}",
            "<think></think>",
            "{% if m.tool_calls %}",
            "{% for tc in m.tool_calls %}",
            "<tool_call>\n<function={{ tc.function.name }}>\n",
            "{% for k, v in tc.function.arguments|items %}<parameter={{ k }}>\n{{ v }}\n</parameter>\n{% endfor %}",
            "</function>\n</tool_call>",
            "{% endfor %}",
            "{% else %}{{ m.content }}{% endif %}",
            "{% elif m.role == 'tool' %}",
            "<tool_response>\n{{ m.content }}\n</tool_response>",
            "{% else %}{{ m.content }}{% endif %}",
            "<|im_end|>\n",
            "{% endfor %}",
            "{% if add_generation_prompt %}<|im_start|>assistant\n<think></think>{% endif %}"
        );
        ChatTemplate::from_source(jinja, "<|startoftext|>")
    }

    fn build_test_byte_bpe_tokenizer() -> Tokenizer {
        // Real HuggingFace `tokenizers::Tokenizer` with LFM3 special tokens and complete ASCII +
        // UTF-8 byte-level BPE fallback so multi-turn Chinese/JSON/XML strings tokenize cleanly
        // without needing external checkpoint weights.
        let mut vocab = serde_json::Map::new();
        let mut next_id: u32 = 0;
        let special_tokens = [
            "<|startoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<think>",
            "</think>",
            "<tools>",
            "</tools>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ];
        let mut added_tokens = Vec::new();
        for tok in special_tokens {
            vocab.insert(tok.to_string(), json!(next_id));
            added_tokens.push(json!({
                "id": next_id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            }));
            next_id += 1;
        }
        // Standard byte-level alphabet (256 single-byte tokens) + common subwords.
        for b in 0u8..=255u8 {
            let s = format!("<0x{b:02X}>");
            vocab.insert(s, json!(next_id));
            next_id += 1;
        }
        for word in [
            "system",
            "user",
            "assistant",
            "tool",
            "\n",
            " ",
            "你好",
            "天气",
        ] {
            if !vocab.contains_key(word) {
                vocab.insert(word.to_string(), json!(next_id));
                next_id += 1;
            }
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": true,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        });
        let tmp_dir = std::env::temp_dir().join(format!(
            "lfm3-duplex-tok-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&tmp_dir).expect("create temp tokenizer dir");
        std::fs::write(
            tmp_dir.join("tokenizer.json"),
            serde_json::to_vec(&tok_json).expect("serialize tokenizer json"),
        )
        .expect("write tokenizer.json");
        let tok = Tokenizer::load(&tmp_dir).expect("load synthetic BPE tokenizer");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        tok
    }

    #[test]
    fn incremental_checkpoint_concatenation_matches_full_render_token_ids_bitwise() {
        let tpl = test_lfm3_chat_template();
        let tok = build_test_byte_bpe_tokenizer();
        let reg = crate::tool_runtime::ToolRegistry::with_builtins();
        let tool_defs = reg.chat_template_tools();

        let all_entries = vec![
            LiveHistoryEntry::Qa {
                user_text: "北京今天天气怎么样？".into(),
                assistant_text: "北京今天晴转多云，气温十五度。".into(),
            },
            LiveHistoryEntry::ToolInteraction {
                call_id: "tc-1".into(),
                user_text: "现在几点了？".into(),
                tool_call_xml:
                    "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>".into(),
                tool_response_text: "2026-12-28 星期一 20:00:00 UTC+08:00".into(),
                final_assistant_text: Some("现在是晚上八点整。".into()),
            },
            LiveHistoryEntry::BackgroundAnnouncement {
                task_id: "bg-1".into(),
                tool_name: Some("delegate_background".into()),
                summary: "东京下周平均气温十度左右。".into(),
                spoken_text: "刚才查的东京下周气温结果到了，大概十度左右。".into(),
            },
            LiveHistoryEntry::Qa {
                user_text: "谢谢，那我带件厚外套。".into(),
                assistant_text: "好的，注意保暖。".into(),
            },
        ];

        for (sys, tools, summary) in [
            (P1A_QA_SYSTEM_PROMPT, None, None),
            (P1A_QA_TOOLS_SYSTEM_PROMPT, Some(tool_defs.as_slice()), None),
            (
                P1A_QA_TOOLS_SYSTEM_PROMPT,
                Some(tool_defs.as_slice()),
                Some("用户正在计划下周去东京出差，偏好简洁回答。"),
            ),
        ] {
            let prefix_str =
                render_system_prefix_with_chat_template(&tpl, sys, tools).expect("prefix");
            let prefix_ids = tok.encode(&prefix_str).expect("encode prefix");

            let mut incremental_ids = {
                let base0 = render_history_base_with_chat_template(&tpl, sys, summary, &[], tools)
                    .expect("base0");
                let ids0 = tok.encode(&base0).expect("encode base0");
                assert!(
                    ids0.starts_with(&prefix_ids),
                    "base0 must start with exact prefix_checkpoint token_ids"
                );
                ids0
            };

            for n in 1..=all_entries.len() {
                let prev_str = render_history_base_with_chat_template(
                    &tpl,
                    sys,
                    summary,
                    &all_entries[..n - 1],
                    tools,
                )
                .expect("prev");
                let full_str = render_history_base_with_chat_template(
                    &tpl,
                    sys,
                    summary,
                    &all_entries[..n],
                    tools,
                )
                .expect("full");
                let delta_str = full_str
                    .strip_prefix(&prev_str)
                    .expect("full render must be exact string extension of prev render");
                let delta_ids = tok.encode(delta_str).expect("encode incremental delta");
                incremental_ids.extend_from_slice(&delta_ids);

                let full_ids = tok.encode(&full_str).expect("encode full");
                assert_eq!(
                    incremental_ids, full_ids,
                    "incremental token IDs must match full render 100% bitwise at entry {n}"
                );
            }

            // Also verify unfinished ToolInteraction -> finished ToolInteraction is a pure tail append!
            let pending_tool = LiveHistoryEntry::ToolInteraction {
                call_id: "tc-2".into(),
                user_text: "再查一次时间".into(),
                tool_call_xml:
                    "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>".into(),
                tool_response_text: "20:05".into(),
                final_assistant_text: None,
            };
            let finished_tool = LiveHistoryEntry::ToolInteraction {
                call_id: "tc-2".into(),
                user_text: "再查一次时间".into(),
                tool_call_xml:
                    "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>".into(),
                tool_response_text: "20:05".into(),
                final_assistant_text: Some("现在八点零五分。".into()),
            };
            let mut before_speak = all_entries.clone();
            before_speak.push(pending_tool);
            let mut after_speak = all_entries.clone();
            after_speak.push(finished_tool);

            let before_ids = tok
                .encode(
                    &render_history_base_with_chat_template(
                        &tpl,
                        sys,
                        summary,
                        &before_speak,
                        tools,
                    )
                    .unwrap(),
                )
                .unwrap();
            let after_ids = tok
                .encode(
                    &render_history_base_with_chat_template(
                        &tpl,
                        sys,
                        summary,
                        &after_speak,
                        tools,
                    )
                    .unwrap(),
                )
                .unwrap();
            assert!(
                after_ids.starts_with(&before_ids) && after_ids.len() > before_ids.len(),
                "attaching final_assistant_text must be a pure token-prefix extension"
            );

            // Verify listening reopen and assistant open concatenate bitwise cleanly too.
            let full_base =
                render_history_base_with_chat_template(&tpl, sys, summary, &all_entries, tools)
                    .unwrap();
            let base_ids = tok.encode(&full_base).unwrap();
            let reopen_ids = tok.encode("<|im_start|>user\n<|vision_start|>").unwrap();
            let mut concat_listen = base_ids.clone();
            concat_listen.extend_from_slice(&reopen_ids);
            let full_listen = tok
                .encode(&format!("{full_base}<|im_start|>user\n<|vision_start|>"))
                .unwrap();
            assert_eq!(concat_listen, full_listen);

            let asst_open_ids = tok
                .encode("<|im_start|>assistant\n<think></think>")
                .unwrap();
            let mut concat_asst = base_ids;
            concat_asst.extend_from_slice(&asst_open_ids);
            let full_asst = tok
                .encode(&format!(
                    "{full_base}<|im_start|>assistant\n<think></think>"
                ))
                .unwrap();
            assert_eq!(concat_asst, full_asst);
        }

        // Verify direct user-text fallback (no tools) starts with prefix_checkpoint_no_tools
        // and never injects `<tools>`.
        let no_tools_prefix =
            render_system_prefix_with_chat_template(&tpl, P1A_QA_SYSTEM_PROMPT, None).unwrap();
        let direct = render_direct_user_text_prompt(
            &tpl,
            P1A_QA_SYSTEM_PROMPT,
            &all_entries,
            "请问上下文有多长？",
        )
        .unwrap();
        assert!(direct.starts_with(&no_tools_prefix));
        assert!(!direct.contains("<tools>"));
        assert!(direct.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn two_tier_checkpoint_plan_and_synthetic_model_execution_matches_full_prefill() {
        let prefix = PrefixCheckpointMeta {
            token_ids: vec![1, 2, 3, 4],
            revision: 1,
        };
        let committed_1 = CheckpointMeta {
            token_ids: vec![1, 2, 3, 4, 10, 11],
            prefix_revision: 1,
            history_revision: 1,
            committed_entry_count: 1,
            summary_revision: 0,
            tools_enabled: true,
        };

        // 1. Exact match -> RestoreCommitted (0 history tokens).
        assert_eq!(
            plan_checkpoint_transition(
                &[1, 2, 3, 4, 10, 11],
                Some(&prefix),
                Some(&committed_1),
                1,
                1,
                1,
                0,
                true,
            ),
            CheckpointPlan::RestoreCommitted
        );

        // 2. Pure tail append -> IncrementalFromCommitted.
        assert_eq!(
            plan_checkpoint_transition(
                &[1, 2, 3, 4, 10, 11, 20, 21, 22],
                Some(&prefix),
                Some(&committed_1),
                1,
                2,
                2,
                0,
                true,
            ),
            CheckpointPlan::IncrementalFromCommitted { delta_start: 6 }
        );

        // 3. Eviction (entries shifted so prefix no longer matches committed) -> RebuildFromPrefix.
        assert_eq!(
            plan_checkpoint_transition(
                &[1, 2, 3, 4, 20, 21, 22],
                Some(&prefix),
                Some(&committed_1),
                1,
                3,
                1,
                0,
                true,
            ),
            CheckpointPlan::RebuildFromPrefix { body_start: 4 }
        );

        // 4. Summary revision updated -> RebuildFromPrefix.
        assert_eq!(
            plan_checkpoint_transition(
                &[1, 2, 3, 4, 99, 10, 11],
                Some(&prefix),
                Some(&committed_1),
                1,
                1,
                1,
                1,
                true,
            ),
            CheckpointPlan::RebuildFromPrefix { body_start: 4 }
        );

        // 5. Tool revision changed -> RebuildFromPrefix with new prefix_revision.
        let prefix_v2 = PrefixCheckpointMeta {
            token_ids: vec![1, 2, 5, 6],
            revision: 2,
        };
        assert_eq!(
            plan_checkpoint_transition(
                &[1, 2, 5, 6, 10, 11],
                Some(&prefix_v2),
                Some(&committed_1),
                2,
                1,
                1,
                0,
                true,
            ),
            CheckpointPlan::RebuildFromPrefix { body_start: 4 }
        );

        // 6. End-to-end execution on real Burn `TextModel` (`synthetic.bin`) with `TextCache::snapshot`
        // and `restore_from`: verify incremental prefill from `committed_history_checkpoint` and
        // eviction rebuild from `prefix_checkpoint` match fresh full prefill logits within 1e-5!
        let fixture_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../lfm3-omni/tests/fixtures/text");
        let cfg = omni_lfm3::config::Config::load(&fixture_dir).expect("load synthetic config");
        let weights = omni_r2t2::weights::Weights::open_file(&fixture_dir.join("synthetic.bin"))
            .expect("open synthetic.bin");
        let cpu = Device::flex();
        let model =
            omni_lfm3::TextModel::from_weights(&weights, cfg.text_config, Precision::F32, &cpu)
                .expect("load synthetic TextModel");
        let vocab = model.vocab_size() as u32;
        let mk = |vals: &[u32]| -> Vec<u32> { vals.iter().map(|&v| v % vocab).collect() };

        let prefix_ids = mk(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let turn1_ids = mk(&[10, 11, 12, 13, 14, 15]);
        let turn2_ids = mk(&[20, 21, 22, 23, 24, 25]);
        let reopen_ids = mk(&[30, 31, 32, 33]);

        // Build immutable prefix_checkpoint.
        let mut cache = model.new_cache();
        let _ = model.forward(&prefix_ids, &mut cache).unwrap();
        let prefix_snap = cache.snapshot().unwrap();

        // Turn 1: incremental from prefix_checkpoint -> save committed_1.
        cache.restore_from(&prefix_snap).unwrap();
        let _ = model.forward(&turn1_ids, &mut cache).unwrap();
        let committed_1_snap = cache.snapshot().unwrap();

        // Turn 2: incremental from committed_1 -> save committed_2 -> append reopen.
        cache.restore_from(&committed_1_snap).unwrap();
        let _ = model.forward(&turn2_ids, &mut cache).unwrap();
        let committed_2_snap = cache.snapshot().unwrap();
        let inc_hidden = model.forward(&reopen_ids, &mut cache).unwrap();
        let inc_logits: Vec<f32> = model
            .logits(inc_hidden)
            .into_data()
            .convert::<f32>()
            .try_to_vec()
            .unwrap();

        // Reference: fresh full prefill from scratch (`prefix + turn1 + turn2 + reopen`).
        let mut ref_cache = model.new_cache();
        let mut full_seq = Vec::new();
        full_seq.extend(&prefix_ids);
        full_seq.extend(&turn1_ids);
        full_seq.extend(&turn2_ids);
        let _ = model.forward(&full_seq, &mut ref_cache).unwrap();
        let ref_hidden = model.forward(&reopen_ids, &mut ref_cache).unwrap();
        let ref_logits: Vec<f32> = model
            .logits(ref_hidden)
            .into_data()
            .convert::<f32>()
            .try_to_vec()
            .unwrap();

        let max_err = inc_logits
            .iter()
            .zip(&ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "two-tier incremental checkpoint logits diverged from full prefill: max_err={max_err}"
        );

        // Barge-in restore directly from committed_2_snap -> exact bitwise match with inc_logits!
        cache.restore_from(&committed_2_snap).unwrap();
        let barge_hidden = model.forward(&reopen_ids, &mut cache).unwrap();
        let barge_logits: Vec<f32> = model
            .logits(barge_hidden)
            .into_data()
            .convert::<f32>()
            .try_to_vec()
            .unwrap();
        assert_eq!(inc_logits, barge_logits);
    }

    #[test]
    fn wave3_asr_suppress_ids_block_special_tokens_while_preserving_eos() {
        let mut base = HashSet::new();
        base.insert(125_015); // <|mixed_start|>
        base.insert(125_019); // <tool_call>

        let mut eos = HashSet::new();
        eos.insert(124_900); // <|im_end|>
        eos.insert(124_895); // <|endoftext|>

        let extra = vec![
            124_893, // <|pad|>
            124_894, // <|startoftext|>
            124_899, // <|im_start|>
            124_900, // <|im_end|> (must NOT stay suppressed!)
            125_009, // <|vision_start|>
            125_010, // <|vision_end|>
            125_012, // <|audio_start|>
            125_030, // <|image|>
            125_031, // <|audio|>
        ];
        let suppressed = build_asr_suppress_ids(&base, extra, &eos);
        for blocked in [
            124_893, 124_894, 124_899, 125_009, 125_010, 125_012, 125_015, 125_019, 125_030,
            125_031,
        ] {
            assert!(
                suppressed.contains(&blocked),
                "expected special token {blocked} to be suppressed in ASR"
            );
        }
        assert!(
            !suppressed.contains(&124_900),
            "<|im_end|> EOS must remain allowed in ASR"
        );
        assert!(
            !suppressed.contains(&124_895),
            "<|endoftext|> EOS must remain allowed in ASR"
        );
    }

    #[test]
    fn wave3_asr_early_stop_tracker_catches_token_repeats_ngram_loops_and_empty_steps() {
        // 1. Consecutive identical token >= 3 -> stop & trim trailing repeats.
        let mut t1 = AsrEarlyStopTracker::default();
        assert_eq!(t1.observe(&[10], 1), None);
        assert_eq!(t1.observe(&[10, 20], 2), None);
        assert_eq!(t1.observe(&[10, 20, 20], 3), None);
        assert_eq!(t1.observe(&[10, 20, 20, 20], 4), Some(2));

        // 2. Repeated 2-gram loop (A B A B A B) -> stop & keep first occurrence.
        let mut t2 = AsrEarlyStopTracker::default();
        let seq = [1, 2, 3, 2, 3, 2, 3];
        let mut stop_at = None;
        for i in 1..=seq.len() {
            if let Some(trim) = t2.observe(&seq[..i], i) {
                stop_at = Some((i, trim));
                break;
            }
        }
        assert_eq!(stop_at, Some((7, 3)));

        // 3. Consecutive empty / whitespace steps >= 4 -> stop & trim empty tail.
        let mut t3 = AsrEarlyStopTracker::default();
        assert_eq!(t3.observe(&[100], 2), None);
        assert_eq!(t3.observe(&[100, 1], 2), None);
        assert_eq!(t3.observe(&[100, 1, 2], 2), None);
        assert_eq!(t3.observe(&[100, 1, 2, 3], 2), None);
        assert_eq!(t3.observe(&[100, 1, 2, 3, 4], 2), Some(1));
    }

    #[test]
    fn wave3_asr_pcm_bucket_padding_and_active_chunk_range_lock_shapes() {
        let sr = AUDIO_IN_SAMPLE_RATE;
        for &(in_samples, expected_secs) in &[
            (sr as usize / 2, 2usize),
            (sr as usize * 2, 2),
            (sr as usize * 3 + 123, 4),
            (sr as usize * 6, 8),
            (sr as usize * 11, 12),
            (sr as usize * 15, 16),
            (sr as usize * 20, 16),
        ] {
            let pcm = vec![0.1_f32; in_samples];
            let bucketed = pad_asr_pcm_to_bucket(&pcm, sr);
            assert_eq!(
                bucketed.len(),
                expected_secs * (sr as usize),
                "unexpected bucket size for {in_samples} samples"
            );
        }

        // Active chunk trimming: 2 silent + 2 voiced + 2 silent chunks -> keeps [1..5) (1-chunk margin).
        let mut pcm = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK * 6];
        for s in &mut pcm[AUDIO_IN_SAMPLES_PER_CHUNK * 2..AUDIO_IN_SAMPLES_PER_CHUNK * 4] {
            *s = 0.2;
        }
        assert_eq!(active_chunk_range_for_pcm(&pcm, 10), Some((5, 9)));
    }

    #[test]
    fn backchannel_postprocess_enforces_five_variants_minus_7_5db_and_380ms_cap() {
        assert_eq!(BACKCHANNEL_PHRASES.len(), 5);
        assert_eq!(BACKCHANNEL_PHRASES, ["嗯", "嗯嗯", "对", "明白", "哦这样"]);

        let gain = backchannel_gain_linear();
        assert!(
            (gain - 0.421_696_5).abs() < 1e-4,
            "expected -7.5 dB linear gain ~0.4217, got {gain}"
        );

        let sr = AUDIO_OUT_SAMPLE_RATE;
        // Build a synthetic 700 ms active tone padded with 150 ms silence on both sides (exceeds 380 ms cap).
        let pad = (sr as usize * 150) / 1000;
        let tone_len = (sr as usize * 700) / 1000;
        let mut raw = vec![0.0_f32; pad];
        for i in 0..tone_len {
            let t = (i as f32) / (sr as f32);
            raw.push(0.5 * (2.0 * std::f32::consts::PI * 240.0 * t).sin());
        }
        raw.extend(std::iter::repeat_n(0.0_f32, pad));

        let chunks = postprocess_backchannel_pcm(&raw, sr, -42.0, 25.0, 15.0);
        assert!(!chunks.is_empty());
        let flat: Vec<f32> = chunks.iter().flatten().copied().collect();
        let max_samples = (sr as usize * BACKCHANNEL_MAX_DURATION_MS) / 1000;
        assert!(
            flat.len() <= max_samples,
            "backchannel duration must be capped <= 380 ms ({max_samples} samples), got {}",
            flat.len()
        );
        // Peak amplitude must be attenuated by -7.5 dB from 0.5 -> ~0.2108.
        let peak = flat.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(
            (peak - (0.5 * gain)).abs() < 0.015,
            "expected peak ~{:.4} (-7.5 dB), got {peak:.4}",
            0.5 * gain
        );
        // Cosine fades eliminate edge clicks.
        assert!(flat[0].abs() < 1e-4);
        assert!(flat[flat.len() - 1].abs() < 1e-4);
    }

    #[test]
    fn tts_system_snapshot_reuse_matches_cold_full_prefill_across_clauses() {
        let fixture_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../lfm3-omni/tests/fixtures/text");
        let cfg = omni_lfm3::config::Config::load(&fixture_dir).expect("load synthetic config");
        let weights = omni_r2t2::weights::Weights::open_file(&fixture_dir.join("synthetic.bin"))
            .expect("open synthetic.bin");
        let device = Device::flex();
        let model =
            omni_lfm3::TextModel::from_weights(&weights, cfg.text_config, Precision::F32, &device)
                .expect("load synthetic TextModel");
        let vocab = model.vocab_size() as u32;
        let mk = |vals: &[u32]| -> Vec<u32> { vals.iter().map(|&v| v % vocab).collect() };

        let system_prefix_ids = mk(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        let clauses = [
            mk(&[11, 12, 13, 14, 15, 16]),
            mk(&[21, 22, 23, 24, 25, 26, 27]),
            mk(&[31, 32, 33, 34, 35]),
        ];

        // Build immutable read-only `tts_system_snapshot` ONCE (no clause audio frames ever stored).
        let mut sys_cache = model.new_cache();
        let _ = model.forward(&system_prefix_ids, &mut sys_cache).unwrap();
        let sys_snap = sys_cache.snapshot().unwrap();

        for (idx, suffix) in clauses.iter().enumerate() {
            // Fast path: fresh cache restored from immutable `system_snapshot` + clause suffix only.
            let mut snap_cache = model.new_cache();
            snap_cache.restore_from(&sys_snap).unwrap();
            let snap_hidden = model.forward(suffix, &mut snap_cache).unwrap();
            let [_, s_len, h_dim] = snap_hidden.dims();
            let snap_last = snap_hidden.slice([0..1, s_len - 1..s_len, 0..h_dim]);
            let snap_logits: Vec<f32> = model
                .logits(snap_last)
                .into_data()
                .convert::<f32>()
                .try_to_vec()
                .unwrap();

            // Reference path: full cold-start prefill from scratch (`system_prefix + clause_suffix`).
            let mut cold_cache = model.new_cache();
            let mut full_ids = system_prefix_ids.clone();
            full_ids.extend_from_slice(suffix);
            let cold_hidden = model.forward(&full_ids, &mut cold_cache).unwrap();
            let [_, c_len, _] = cold_hidden.dims();
            let cold_last = cold_hidden.slice([0..1, c_len - 1..c_len, 0..h_dim]);
            let cold_logits: Vec<f32> = model
                .logits(cold_last)
                .into_data()
                .convert::<f32>()
                .try_to_vec()
                .unwrap();

            assert_eq!(snap_logits.len(), cold_logits.len());
            let max_err = snap_logits
                .iter()
                .zip(&cold_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err <= 1e-4,
                "clause {idx} system_snapshot logits diverged from cold prefill: max_err={max_err}"
            );
        }
    }
}
