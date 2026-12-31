//! Prompt templates, audio/TTS text normalization, isolated ASR helpers, and two-tier
//! `Conversation checkpoint` planning for `P1aContinuous` (`ADR-0022`, `ADR-0025 #04`).
//!
//! Physically separated from the real-time `Front model` inference adapter (`p1a_engine.rs`)
//! so template resolution, chat-template history rendering, checkpoint diffing, and
//! deterministic audio post-processing stay self-contained and weight-free testable.

use std::{borrow::Cow, collections::HashSet};

use omni_lfm3::{
    chat::{ChatTemplate, RenderOptions, Tokenizer},
    text::TextCacheSnapshot,
};
use serde_json::{Value, json};

use crate::{
    clause_audio::{
        apply_cosine_fade_in, apply_cosine_fade_out, count_visible_chars, trim_leading_silence,
        trim_trailing_silence,
    },
    error::{DuplexError, Result},
    execution_harness::ExecutionHarness,
    live_history::LiveHistoryEntry,
    protocol::{AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLES_PER_CHUNK},
    tool_runtime::{
        LFM3_TOOL_CALL_END_TOKEN_ID, LFM3_TOOL_CALL_START_TOKEN_ID,
        build_effective_text_only_suppress_ids, parse_lfm3_tool_call,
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

/// Default maximum decode tokens for isolated post-turn Chinese ASR (tightened from 96 -> 48).
pub const DEFAULT_ASR_MAX_TOKENS: usize = 48;

/// Tighter maximum decode tokens for interrupted (barge-in) turns (tightened from 48 -> 32).
pub const INTERRUPTED_ASR_MAX_TOKENS: usize = 32;

/// Fixed PCM bucket lengths (seconds) used when offline `prepare_audio` runs, locking Metal
/// AudioEncoder pipeline shapes to 5 discrete lengths to eliminate per-turn JIT compile spikes.
pub const ASR_PCM_BUCKET_SECS: [usize; 5] = [2, 4, 8, 12, 16];

/// First-token `<tool_call>` logit compensation applied ONLY when tools are enabled and the
/// most recent compacted history turn is a plain `LiveHistoryEntry::Qa` turn (including after
/// `tool_call_suppressed`). Compensates for 2B hybrid-ShortConv `<tools>` recency decay across
/// non-tool QA turns while leaving Turn 0, post-tool turns, and offline `eval-p1a` untouched.
pub(crate) const MULTI_TURN_QA_TOOL_CALL_LOGIT_COMPENSATION: f32 = 4.0;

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

/// Returns `true` when a generated clause contains zero visible characters (e.g. orphan
/// punctuation like `"。"` or whitespace) and must be emitted as text without triggering TTS.
pub fn should_skip_clause_tts(clause_text: &str) -> bool {
    count_visible_chars(clause_text) == 0
}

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

pub(crate) fn should_apply_post_qa_tool_boost(
    entries: &[LiveHistoryEntry],
    tools_enabled: bool,
) -> bool {
    tools_enabled
        && entries
            .last()
            .is_some_and(|e| matches!(e, LiveHistoryEntry::Qa { .. }))
}

/// Deterministic SplitMix64 PRNG for MaskGIT codebook reveal ordering & sampling draws.
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    #[cfg(test)]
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
    pub num_codebooks: usize,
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
        let _audio_eos_code = req_u32(config_json, "audio_eos_code")?;
        let num_codebooks = req_u32(config_json, "num_codebooks")? as usize;
        let interleaved_n_text = config_json
            .get("interleaved_n_text")
            .and_then(Value::as_u64)
            .unwrap_or(6) as usize;
        let interleaved_n_audio = config_json
            .get("interleaved_n_audio")
            .and_then(Value::as_u64)
            .unwrap_or(12) as usize;

        let _maskgit_schedule: Vec<usize> = config_json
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
            num_codebooks,
            interleaved_n_text,
            interleaved_n_audio,
        })
    }

    /// Builds ONLY the per-clause suffix (`<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think><|audio_start|>`)
    /// appended after restoring the read-only `tts_system_snapshot` (`audio_tts_system_prefix_ids`).
    /// Concatenating `audio_tts_system_prefix_ids + build_audio_tts_clause_suffix_ids` is bit-identical
    /// to [`Self::build_audio_tts_prompt_ids_with_prompt`].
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

pub(crate) fn build_history_entry_messages(entries: &[LiveHistoryEntry]) -> Vec<Value> {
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

#[cfg(test)]
mod tests {
    use std::path::Path;

    use burn::tensor::Device;
    use omni_lfm3::Precision;

    use super::*;
    use crate::protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_OUT_SAMPLE_RATE};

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

    #[test]
    fn chat_template_history_rendering_isolates_no_tools_and_formats_tool_response_cleanly() {
        let tpl = test_lfm3_chat_template();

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

    fn build_test_byte_bpe_tokenizer() -> Tokenizer {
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

        let mut cache = model.new_cache();
        let _ = model.forward(&prefix_ids, &mut cache).unwrap();
        let prefix_snap = cache.snapshot().unwrap();

        cache.restore_from(&prefix_snap).unwrap();
        let _ = model.forward(&turn1_ids, &mut cache).unwrap();
        let committed_1_snap = cache.snapshot().unwrap();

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
        base.insert(125_015);
        base.insert(125_019);

        let mut eos = HashSet::new();
        eos.insert(124_900);
        eos.insert(124_895);

        let extra = vec![
            124_893, 124_894, 124_899, 124_900, 125_009, 125_010, 125_012, 125_030, 125_031,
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
        assert!(!suppressed.contains(&124_900));
        assert!(!suppressed.contains(&124_895));
    }

    #[test]
    fn wave3_asr_early_stop_tracker_catches_token_repeats_ngram_loops_and_empty_steps() {
        let mut t1 = AsrEarlyStopTracker::default();
        assert_eq!(t1.observe(&[10], 1), None);
        assert_eq!(t1.observe(&[10, 20], 2), None);
        assert_eq!(t1.observe(&[10, 20, 20], 3), None);
        assert_eq!(t1.observe(&[10, 20, 20, 20], 4), Some(2));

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
        let peak = flat.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(
            (peak - (0.5 * gain)).abs() < 0.015,
            "expected peak ~{:.4} (-7.5 dB), got {peak:.4}",
            0.5 * gain
        );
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

        let mut sys_cache = model.new_cache();
        let _ = model.forward(&system_prefix_ids, &mut sys_cache).unwrap();
        let sys_snap = sys_cache.snapshot().unwrap();

        for (idx, suffix) in clauses.iter().enumerate() {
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
