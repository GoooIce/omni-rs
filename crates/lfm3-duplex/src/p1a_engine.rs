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
    collections::{HashSet, VecDeque},
    path::Path,
    sync::atomic::AtomicBool,
    time::Instant,
};

use burn::tensor::{Device, Tensor, TensorData};
use omni_lfm3::{
    Precision, audio::AudioFeatureStream, audio_encoder::AudioEncoderStream, chat::Tokenizer,
    codec::CodecStream, media_io::decode_wav, model::OmniModel, sampling::AudioSampling,
    text::TextCache,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    clause_audio::{
        ClauseAudioConfig, ClausePlaybackQueue, P1A_OFFICIAL_AUDIO_TTS_SYSTEM_PROMPT, SpeakMode,
        apply_cosine_fade_in, apply_cosine_fade_out, count_visible_chars,
        inter_clause_pause_samples, should_cut_clause, trim_leading_silence, trim_trailing_silence,
    },
    engine::{
        ChunkDecisionKind, ChunkPrediction, EpisodePrediction, EpisodeRecord, LatencyStats,
        percentile, write_wav_ieee_f32,
    },
    error::{DuplexError, Result},
    live_mic::{
        LiveEchoGuard, LiveEchoGuardConfig, LiveIdleLeadAction, LiveIdleLeadTracker,
        LiveMicConditioner, LiveMicConditionerConfig, LiveTextHistory, LiveTurnAudioBuffer,
    },
    p1a_gate::{
        ACOUSTIC_FEAT_DIM_V2, BARGE_EXTRA_DIM, CausalAcousticStateV2, P1aBargeStateMachine,
        P1aGateConfigV2, P1aGatesV2, P1aListenAction, P1aListenStateMachine,
    },
    protocol::{
        AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_FRAMES_PER_CHUNK,
        AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK, CHUNK_MS,
    },
    runtime::{FrontModelGuard, FrontModelPolicy, validate_front_model_with_policy},
};

/// System prompt for V14c No-Think Chinese conversational QA.
pub const P1A_QA_SYSTEM_PROMPT: &str =
    "你是一个乐于助人的中文语音助手，请用简洁自然的口语化中文直接回答用户的问题。";
/// System prompt for startup side-chain backchannel synthesis on frozen V14c.
pub const P1A_TTS_BC_SYSTEM_PROMPT: &str = "请用自然清晰的中文逐字朗读以下内容。";

/// Deterministic SplitMix64 PRNG for MaskGIT codebook reveal ordering & sampling draws.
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
    pub bos_id: u32,
    pub im_start_id: u32,
    pub think_start_id: u32,
    pub think_end_id: u32,
    pub prefill_ids: Vec<u32>,
    pub speak_open_ids: Vec<u32>,
    pub reopen_after_im_end_ids: Vec<u32>,
    pub close_and_reopen_user_ids: Vec<u32>,
    pub mixed_start_id: u32,
    pub audio_start_id: u32,
    pub text_end_id: u32,
    pub im_end_id: u32,
    pub eos_token_ids: HashSet<u32>,
    pub placeholder_ids: HashSet<u32>,
    pub text_only_suppress_ids: HashSet<u32>,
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
    pub fn resolve(tokenizer: &Tokenizer, config_json: &Value, sys_prompt: &str) -> Result<Self> {
        let bos_id = single_tok(tokenizer, "<|startoftext|>")?;
        let im_start_id = single_tok(tokenizer, "<|im_start|>")?;
        let im_end_id = single_tok(tokenizer, "<|im_end|>")?;
        let vision_start_id = single_tok(tokenizer, "<|vision_start|>")?;
        let vision_end_id = single_tok(tokenizer, "<|vision_end|>")?;
        let think_start_id = single_tok(tokenizer, "<think>")?;
        let think_end_id = single_tok(tokenizer, "</think>")?;
        let nl_ids = tokenizer.encode("\n")?;

        let mut prefill_ids = vec![bos_id, im_start_id];
        prefill_ids.extend(tokenizer.encode(&format!("system\n{sys_prompt}"))?);
        prefill_ids.push(im_end_id);
        prefill_ids.extend(&nl_ids);
        prefill_ids.push(im_start_id);
        prefill_ids.extend(tokenizer.encode("user\n")?);
        prefill_ids.push(vision_start_id);

        let mut speak_open_ids = vec![vision_end_id, im_end_id];
        speak_open_ids.extend(&nl_ids);
        speak_open_ids.push(im_start_id);
        speak_open_ids.extend(tokenizer.encode("assistant\n")?);
        speak_open_ids.push(think_start_id);
        speak_open_ids.push(think_end_id);

        let mut reopen_after_im_end_ids = Vec::new();
        reopen_after_im_end_ids.extend(&nl_ids);
        reopen_after_im_end_ids.push(im_start_id);
        reopen_after_im_end_ids.extend(tokenizer.encode("user\n")?);
        reopen_after_im_end_ids.push(vision_start_id);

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
        for extra_tok in ["<tool_call>", "</tool_call>"] {
            if let Ok(ids) = tokenizer.encode(extra_tok)
                && ids.len() == 1
            {
                text_only_suppress_ids.insert(ids[0]);
            }
        }

        Ok(Self {
            bos_id,
            im_start_id,
            think_start_id,
            think_end_id,
            prefill_ids,
            speak_open_ids,
            reopen_after_im_end_ids,
            close_and_reopen_user_ids,
            mixed_start_id,
            audio_start_id,
            text_end_id,
            im_end_id,
            eos_token_ids,
            placeholder_ids,
            text_only_suppress_ids,
            audio_eos_code,
            num_codebooks,
            maskgit_schedule,
            interleaved_n_text,
            interleaved_n_audio,
        })
    }

    pub fn build_tts_prompt_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
        let bos_id = single_tok(tokenizer, "<|startoftext|>")?;
        let im_start_id = single_tok(tokenizer, "<|im_start|>")?;
        let im_end_id = single_tok(tokenizer, "<|im_end|>")?;
        let think_start_id = single_tok(tokenizer, "<think>")?;
        let think_end_id = single_tok(tokenizer, "</think>")?;
        let nl_ids = tokenizer.encode("\n")?;

        let mut ids = vec![bos_id, im_start_id];
        ids.extend(tokenizer.encode(&format!("system\n{P1A_TTS_BC_SYSTEM_PROMPT}"))?);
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
        Ok(ids)
    }

    /// Builds exact official `audio` mode TTS prompt ending with `<|audio_start|>` for side-chain `M3` clause synthesis.
    pub fn build_audio_tts_prompt_ids(
        tokenizer: &Tokenizer,
        audio_start_id: u32,
        text: &str,
    ) -> Result<Vec<u32>> {
        let bos_id = single_tok(tokenizer, "<|startoftext|>")?;
        let im_start_id = single_tok(tokenizer, "<|im_start|>")?;
        let im_end_id = single_tok(tokenizer, "<|im_end|>")?;
        let think_start_id = single_tok(tokenizer, "<think>")?;
        let think_end_id = single_tok(tokenizer, "</think>")?;
        let nl_ids = tokenizer.encode("\n")?;

        let mut ids = vec![bos_id, im_start_id];
        ids.extend(tokenizer.encode(&format!("system\n{P1A_OFFICIAL_AUDIO_TTS_SYSTEM_PROMPT}"))?);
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

/// Per-turn TTFA telemetry recorded on each `SPEAK_ONSET`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct P1aTurnTtfa {
    pub chunk: u64,
    pub auto_mixed_start: bool,
    pub ttfa_mixed_start_ms: Option<f64>,
    pub ttfa_first_audio_ms: Option<f64>,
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
enum DuplexMode {
    Listening,
    Speaking,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InterleavedMode {
    Text,
    Interleaved,
    Audio,
}

struct SpeakingDecodeState {
    il_mode: InterleavedMode,
    il_speaking: bool,
    il_text_done: bool,
    il_slots_left: usize,
    il_turn_frames: usize,
    text_history: VecDeque<u32>,
    audio_history: VecDeque<Vec<u32>>,
}

struct ActiveClauseTts {
    cache: TextCache,
    h_last: Tensor<3>,
    codec_stream: CodecStream,
    audio_history: VecDeque<Vec<u32>>,
    frames_emitted: usize,
    clause_text: String,
    started_pcm: bool,
}

#[derive(Default)]
struct ClauseSpeakState {
    queue: ClausePlaybackQueue,
    active_tts: Option<ActiveClauseTts>,
    text_history: VecDeque<u32>,
    turn_text_tokens: usize,
    turn_audio_frames: usize,
    clauses_started: usize,
    hit_im_end: bool,
}

type ClauseStepOutput = (String, Vec<f32>, usize, bool, Option<P1aTurnTtfa>);

impl ClauseSpeakState {
    fn reset(&mut self) {
        self.queue = ClausePlaybackQueue::new();
        self.active_tts = None;
        self.text_history.clear();
        self.turn_text_tokens = 0;
        self.turn_audio_frames = 0;
        self.clauses_started = 0;
        self.hit_im_end = false;
    }

    fn flush_barge_in(&mut self) -> usize {
        self.active_tts = None;
        self.queue.clear_on_barge_in()
    }
}

/// Native Rust/Metal `P1aContinuous` v2 full-duplex engine on frozen `V14c`/`V19`.
pub struct P1aDuplexEngine {
    model: OmniModel,
    guard: FrontModelGuard,
    gates: P1aGatesV2,
    tids: P1aTemplateIds,
    device: Device,
    precision: Precision,
    speak_mode: SpeakMode,
    clause_audio_cfg: ClauseAudioConfig,
    prefill_emb: Tensor<3>,
    speak_open_emb: Tensor<3>,
    reopen_after_im_end_emb: Tensor<3>,
    close_and_reopen_user_emb: Tensor<3>,
    text_end_emb: Tensor<3>,
    mixed_start_emb: Tensor<3>,
    bc_clips: Vec<(String, Vec<Vec<u32>>)>,
    bc_clips_pcm: Vec<(String, Vec<Vec<f32>>)>,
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
        let config_bytes = std::fs::read(model_dir.join("config.json"))
            .map_err(|e| DuplexError::Protocol(format!("read config.json: {e}")))?;
        let config_json: Value = serde_json::from_slice(&config_bytes)?;

        let model = OmniModel::load(model_dir, precision, device)?;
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
        let tids = P1aTemplateIds::resolve(&model.tokenizer, &config_json, P1A_QA_SYSTEM_PROMPT)?;

        let prefill_emb = model.text.embed_tokens(&tids.prefill_ids)?;
        let speak_open_emb = model.text.embed_tokens(&tids.speak_open_ids)?;
        let reopen_after_im_end_emb = model.text.embed_tokens(&tids.reopen_after_im_end_ids)?;
        let close_and_reopen_user_emb = model.text.embed_tokens(&tids.close_and_reopen_user_ids)?;
        let text_end_emb = model.text.embed_tokens(&[tids.text_end_id])?;
        let mixed_start_emb = model.text.embed_tokens(&[tids.mixed_start_id])?;

        let mut engine = Self {
            model,
            guard,
            gates,
            tids,
            device: device.clone(),
            precision,
            speak_mode: SpeakMode::Interleaved,
            clause_audio_cfg: ClauseAudioConfig::default(),
            prefill_emb,
            speak_open_emb,
            reopen_after_im_end_emb,
            close_and_reopen_user_emb,
            text_end_emb,
            mixed_start_emb,
            bc_clips: Vec::new(),
            bc_clips_pcm: Vec::new(),
        };
        engine.bc_clips = engine.prepare_sidechain_backchannels()?;
        engine.bc_clips_pcm = engine.predecode_backchannels(&engine.bc_clips)?;
        engine.sync_device()?;
        Ok(engine)
    }

    fn predecode_backchannels(
        &self,
        clips: &[(String, Vec<Vec<u32>>)],
    ) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
        let mut out = Vec::with_capacity(clips.len());
        for (text, frames) in clips {
            let mut cs = self.model.codec.new_stream();
            let mut pcm = self.model.codec.decode_stream(frames, &mut cs, false)?;
            pcm.extend(self.model.codec.decode_stream(&[], &mut cs, true)?);
            let mut chunks = Vec::new();
            for slice in pcm.chunks(AUDIO_OUT_SAMPLES_PER_CHUNK) {
                if !slice.is_empty() {
                    chunks.push(slice.to_vec());
                }
            }
            if chunks.is_empty() {
                chunks.push(vec![0.0_f32; AUDIO_OUT_SAMPLES_PER_CHUNK]);
            }
            out.push((text.clone(), chunks));
        }
        Ok(out)
    }

    pub fn guard(&self) -> &FrontModelGuard {
        &self.guard
    }

    pub fn gates(&self) -> &P1aGatesV2 {
        &self.gates
    }

    pub fn gate_config(&self) -> &P1aGateConfigV2 {
        &self.gates.config
    }

    pub fn set_audio_temperature(&mut self, temp: f32) {
        if temp.is_finite() {
            self.gates.config.audio_temperature = temp.clamp(0.0, 2.0);
        }
    }

    pub fn set_audio_repetition_penalty(&mut self, penalty: f32) {
        if penalty.is_finite() {
            self.gates.config.audio_repetition_penalty = penalty.max(1.0);
        }
    }

    pub fn set_audio_repetition_window(&mut self, window: usize) {
        self.gates.config.audio_repetition_window = window;
    }

    pub fn set_text_repetition_penalty(&mut self, penalty: f32) {
        if penalty.is_finite() {
            self.gates.config.text_repetition_penalty = penalty.max(1.0);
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

    pub fn precision(&self) -> Precision {
        self.precision
    }

    fn sync_device(&self) -> Result<()> {
        self.device
            .sync()
            .map_err(|e| DuplexError::Audio(format!("device sync failed: {e:?}")))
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

    fn tensor_to_f32_vec(t: Tensor<3>) -> Result<Vec<f32>> {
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
        let logits_2d = self
            .model
            .text
            .logits(h_last.clone())
            .reshape([1, self.model.text.vocab_size()]);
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

        let mut logits = logits_2d
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| DuplexError::Audio(format!("read fallback text logits: {e}")))?;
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

    /// Synthesizes crisp 160 ms side-chain backchannel frames ONCE at startup via frozen `V14c`.
    fn prepare_sidechain_backchannels(&self) -> Result<Vec<(String, Vec<Vec<u32>>)>> {
        let n_frames = (self.gates.config.bc_emit_chunks * AUDIO_OUT_FRAMES_PER_CHUNK).max(2);
        let hidden_size = self.model.text.hidden_size();
        let audio_sampling = AudioSampling {
            temperature: Some(self.gates.config.audio_temperature),
            top_k: None,
            repetition_penalty: self.gates.config.audio_repetition_penalty,
        };
        let mut clips = Vec::new();
        for text in ["嗯", "对"] {
            let prompt_ids = P1aTemplateIds::build_tts_prompt_ids(&self.model.tokenizer, text)?;
            let mut cache = self.model.new_text_cache();
            let mut h_last =
                self.step_lm_last(self.model.text.embed_tokens(&prompt_ids)?, &mut cache)?;
            let mut rng = SplitMix64::new(20_261_225);
            let mut il_mode = InterleavedMode::Text;
            let mut il_speaking = false;
            let mut il_text_done = false;
            let mut il_slots_left = self.tids.interleaved_n_text;
            let mut valid: Vec<Vec<u32>> = Vec::new();
            let empty_hist = VecDeque::new();
            let mut audio_hist: Vec<Vec<u32>> = Vec::new();

            for _ in 0..48 {
                let in_audio = il_mode == InterleavedMode::Audio
                    || (il_mode == InterleavedMode::Interleaved && il_speaking);
                if in_audio {
                    let mut order: Vec<usize> = (0..self.tids.num_codebooks).collect();
                    rng.shuffle(&mut order);
                    let codes = self.model.depth.sample_frame_with_history(
                        h_last.clone().reshape([1, hidden_size]),
                        &order,
                        &self.tids.maskgit_schedule,
                        &audio_hist,
                        audio_sampling,
                        || rng.next_f64(),
                    )?;
                    if codes.contains(&self.tids.audio_eos_code) {
                        break;
                    }
                    let clamped: Vec<u32> = codes
                        .iter()
                        .map(|&c| c.min(self.tids.audio_eos_code - 1))
                        .collect();
                    valid.push(clamped.clone());
                    audio_hist.push(clamped.clone());
                    h_last = self
                        .step_lm_last(self.model.speech_frame_embedding(&clamped)?, &mut cache)?;
                    if valid.len() >= n_frames + 3 {
                        break;
                    }
                    if il_mode == InterleavedMode::Interleaved && !il_text_done {
                        il_slots_left -= 1;
                        if il_slots_left == 0 {
                            il_speaking = false;
                            il_slots_left = self.tids.interleaved_n_text;
                        }
                    }
                } else {
                    let tid = self.sample_text_token_greedy_rep(
                        &h_last,
                        &self.tids.placeholder_ids,
                        1.0,
                        &empty_hist,
                    )?;
                    h_last =
                        self.step_lm_last(self.model.text.embed_tokens(&[tid])?, &mut cache)?;
                    if tid == self.tids.text_end_id {
                        if il_mode == InterleavedMode::Interleaved {
                            il_text_done = true;
                            il_speaking = true;
                        } else {
                            break;
                        }
                    } else if self.tids.eos_token_ids.contains(&tid) {
                        break;
                    } else if il_mode == InterleavedMode::Interleaved {
                        if !il_text_done {
                            il_slots_left -= 1;
                            if il_slots_left == 0 {
                                il_speaking = true;
                                il_slots_left = self.tids.interleaved_n_audio;
                            }
                        }
                    } else if tid == self.tids.mixed_start_id {
                        il_mode = InterleavedMode::Interleaved;
                        il_speaking = false;
                        il_text_done = false;
                        il_slots_left = self.tids.interleaved_n_text;
                    } else if tid == self.tids.audio_start_id {
                        il_mode = InterleavedMode::Audio;
                        il_speaking = true;
                    }
                }
            }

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
                vec![vec![0u32; self.tids.num_codebooks]; n_frames]
            };
            clips.push((text.to_string(), frames));
        }
        Ok(clips)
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
        let _ = self
            .model
            .text
            .forward_embeddings(self.prefill_emb.clone(), &mut cache)?;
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
    fn advance_speaking_chunk(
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

    fn decode_text_ids(&self, ids: &[u32]) -> Result<String> {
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
    fn generate_next_clause_text(
        &self,
        cache: &mut TextCache,
        h_last: &mut Tensor<3>,
        cst: &mut ClauseSpeakState,
    ) -> Result<String> {
        let text_rep_win = self.gates.config.text_repetition_window;
        let max_turn_toks = self.clause_audio_cfg.max_turn_text_tokens;
        let is_first = cst.clauses_started == 0;
        let mut clause_ids: Vec<u32> = Vec::new();

        while cst.turn_text_tokens < max_turn_toks {
            let tid = self.sample_text_token_greedy_rep(
                h_last,
                &self.tids.text_only_suppress_ids,
                self.gates.config.text_repetition_penalty,
                &cst.text_history,
            )?;
            *h_last = self.step_lm_last(self.model.text.embed_tokens(&[tid])?, cache)?;
            cst.turn_text_tokens += 1;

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
            if should_cut_clause(&decoded, is_first, self.clause_audio_cfg) {
                return Ok(decoded.trim().to_string());
            }
        }

        if cst.turn_text_tokens >= max_turn_toks {
            cst.queue.text_turn_done = true;
        }
        Ok(self.decode_text_ids(&clause_ids)?.trim().to_string())
    }

    /// Runs an isolated single-turn Chinese ASR transcription on buffered 16 kHz user PCM
    /// using the already-loaded `OmniModel` weights and a temporary `TextCache` (zero main KV
    /// pollution). Prefills prompt embeddings in `<= 24`-token slices to stay safely within
    /// Apple Metal's 32 KiB threadgroup shared-memory limit.
    pub fn transcribe_user_turn_pcm_16k(
        &self,
        pcm_16k: &[f32],
        max_tokens: usize,
    ) -> Result<String> {
        const ASR_PREFILL_CHUNK: usize = 24;
        if pcm_16k.len() < 800 || max_tokens == 0 {
            return Ok(String::new());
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

        let mean_sq = windowed.iter().map(|&s| s * s).sum::<f32>() / (windowed.len().max(1) as f32);
        let rms = mean_sq.sqrt();
        if !rms.is_finite() || rms <= 1e-4 {
            return Ok(String::new());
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

        let audio = self.model.prepare_audio(&clean, AUDIO_IN_SAMPLE_RATE)?;
        let messages = [
            json!({"role": "system", "content": "Perform ASR in Chinese."}),
            json!({"role": "user", "content": [{"type": "audio"}]}),
        ];
        let prompt = self.model.prepare_prompt(&messages, None, &[audio])?;
        let emb = prompt.embeddings.cast(self.precision.dtype());
        let [_, seq_len, hidden_size] = emb.dims();

        let mut asr_cache = self.model.new_text_cache();
        let mut h_last: Option<Tensor<3>> = None;
        let mut pos = 0usize;
        while pos < seq_len {
            let end = (pos + ASR_PREFILL_CHUNK).min(seq_len);
            let slice = emb.clone().slice([0..1, pos..end, 0..hidden_size]);
            h_last = Some(self.step_lm_last(slice, &mut asr_cache)?);
            pos = end;
        }
        let Some(mut h_cur) = h_last else {
            return Ok(String::new());
        };

        let mut out_ids: Vec<u32> = Vec::with_capacity(max_tokens.min(96));
        let mut history: VecDeque<u32> = VecDeque::with_capacity(32);
        for _ in 0..max_tokens {
            let tid = self.sample_text_token_greedy_rep(
                &h_cur,
                &self.tids.text_only_suppress_ids,
                1.05,
                &history,
            )?;
            if self.tids.eos_token_ids.contains(&tid) {
                break;
            }
            out_ids.push(tid);
            history.push_back(tid);
            while history.len() > 32 {
                history.pop_front();
            }
            h_cur = self.step_lm_last(self.model.text.embed_tokens(&[tid])?, &mut asr_cache)?;
        }

        Ok(self.decode_text_ids(&out_ids)?.trim().to_string())
    }

    /// Opens an isolated side-chain `audio` mode synthesis stream for one short clause
    /// using the SAME loaded `OmniModel` weights on a temporary `TextCache` (zero main KV pollution).
    /// Prefills in bounded `<= 24`-token slices to stay strictly below Apple Metal's 32 KiB
    /// threadgroup shared-memory limit even on long unpunctuated or formatted clauses.
    fn open_clause_tts(&self, clause_text: &str) -> Result<ActiveClauseTts> {
        const TTS_PREFILL_CHUNK: usize = 24;
        let prompt_ids = P1aTemplateIds::build_audio_tts_prompt_ids(
            &self.model.tokenizer,
            self.tids.audio_start_id,
            clause_text,
        )?;
        let mut tts_cache = self.model.new_text_cache();
        let mut h_last: Option<Tensor<3>> = None;
        for chunk in prompt_ids.chunks(TTS_PREFILL_CHUNK) {
            h_last = Some(self.step_lm_last(self.model.text.embed_tokens(chunk)?, &mut tts_cache)?);
        }
        let h_last =
            h_last.ok_or_else(|| DuplexError::Protocol("empty audio TTS prompt ids".into()))?;
        Ok(ActiveClauseTts {
            cache: tts_cache,
            h_last,
            codec_stream: self.model.codec.new_stream(),
            audio_history: VecDeque::new(),
            frames_emitted: 0,
            clause_text: clause_text.to_string(),
            started_pcm: false,
        })
    }

    /// Advances `SpeakMode::ClauseAudio` (`M3`) by one 160 ms real-time output chunk (3,840 samples @ 24 kHz).
    /// Lazily generates short text clauses on `main_cache` and streams isolated side-chain `audio` frames
    /// with gentle `-42 dBFS` edge-silence trimming, 15 ms cosine fades, and punctuation pauses.
    #[allow(clippy::too_many_arguments)]
    fn advance_clause_audio_chunk(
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
                let clause = self.generate_next_clause_text(main_cache, h_asst_last, cst)?;
                if clause.is_empty() {
                    if cst.queue.text_turn_done {
                        break;
                    }
                    continue;
                }
                if count_visible_chars(&clause) == 0 {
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
                let tts = self.open_clause_tts(&clause)?;
                cst.active_tts = Some(tts);
                cst.queue.active_clause_open = true;
            }

            if let Some(tts) = cst.active_tts.as_mut() {
                let mut step_frames: Vec<Vec<u32>> = Vec::with_capacity(AUDIO_OUT_FRAMES_PER_CHUNK);
                let mut clause_finished = false;
                let mut turn_cap_hit = false;

                for _ in 0..AUDIO_OUT_FRAMES_PER_CHUNK {
                    if frames_this_chunk >= max_frames_left {
                        turn_cap_hit = true;
                        clause_finished = true;
                        break;
                    }
                    if tts.frames_emitted >= self.clause_audio_cfg.max_frames_per_clause {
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
                    if !pcm_piece.is_empty() {
                        if !tts.started_pcm {
                            pcm_piece = trim_leading_silence(
                                &pcm_piece,
                                AUDIO_OUT_SAMPLE_RATE,
                                self.clause_audio_cfg.silence_thresh_db,
                                self.clause_audio_cfg.edge_pad_ms,
                            );
                            apply_cosine_fade_in(
                                &mut pcm_piece,
                                AUDIO_OUT_SAMPLE_RATE,
                                self.clause_audio_cfg.fade_ms,
                            );
                            tts.started_pcm = true;
                        }
                        pcm_piece = trim_trailing_silence(
                            &pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            self.clause_audio_cfg.silence_thresh_db,
                            self.clause_audio_cfg.edge_pad_ms,
                        );
                        apply_cosine_fade_out(
                            &mut pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            self.clause_audio_cfg.fade_ms,
                        );
                        cst.queue.push_pcm(&pcm_piece);
                    }
                    let finished_text = tts.clause_text.clone();
                    cst.active_tts = None;
                    cst.queue.active_clause_open = false;
                    if turn_cap_hit {
                        cst.queue.text_turn_done = true;
                    } else if !cst.queue.text_turn_done {
                        let pause = inter_clause_pause_samples(
                            &finished_text,
                            AUDIO_OUT_SAMPLE_RATE,
                            self.clause_audio_cfg,
                        );
                        cst.queue.push_silence(pause);
                    }
                } else if !pcm_piece.is_empty() {
                    if !tts.started_pcm {
                        pcm_piece = trim_leading_silence(
                            &pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            self.clause_audio_cfg.silence_thresh_db,
                            self.clause_audio_cfg.edge_pad_ms,
                        );
                        apply_cosine_fade_in(
                            &mut pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            self.clause_audio_cfg.fade_ms,
                        );
                        tts.started_pcm = true;
                    }
                    cst.queue.push_pcm(&pcm_piece);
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
        ))
    }

    /// Runs true 160 ms step-by-step `P1aContinuous` closed-loop inference on one episode.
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

        let mut rng = SplitMix64::new(seed);
        let n_chunks = max_chunks
            .map(|limit| limit.min(ep.chunks.len()))
            .unwrap_or(ep.chunks.len());
        let hidden_size = self.model.text.hidden_size();

        let mut cache = self.model.new_text_cache();
        let _ = self
            .model
            .text
            .forward_embeddings(self.prefill_emb.clone(), &mut cache)?;

        // Prime AudioEncoder with 80 ms silence -> exact 2 causal tokens per 160 ms chunk.
        let mut feat_stream = AudioFeatureStream::new();
        let mut enc_stream = self.model.audio.new_stream();
        let prime_feats = feat_stream.push(&vec![0.0_f32; 1280], AUDIO_IN_SAMPLE_RATE, false)?;
        if prime_feats.frames > 0 {
            let t = Tensor::from_data(
                TensorData::new(prime_feats.values, [1, 128, prime_feats.frames]),
                &self.device,
            );
            let _ = self
                .model
                .audio
                .encode_stream(Some(t), &mut enc_stream, false)?;
        }

        let mut last_proj =
            Tensor::<3>::zeros([1, 2, hidden_size], &self.device).cast(self.precision.dtype());
        let mut ac_state = CausalAcousticStateV2::new(AUDIO_IN_SAMPLE_RATE);
        let mut listen_state = self.gates.listen.new_state();
        let mut barge_state = self.gates.barge.new_state();
        let mut listen_sm = P1aListenStateMachine::default();
        let mut barge_sm = P1aBargeStateMachine::default();

        let mut mode = DuplexMode::Listening;
        let mut pending_user_audio: VecDeque<Tensor<3>> = VecDeque::with_capacity(4);
        let mut pending_user_ac: VecDeque<[f32; ACOUSTIC_FEAT_DIM_V2]> = VecDeque::with_capacity(4);

        let mut bc_pending_chunks_left = 0usize;
        let mut bc_pending_frames: Vec<Vec<u32>> = Vec::new();
        let mut bc_pending_pcm: VecDeque<Vec<f32>> = VecDeque::new();
        let mut bc_clip_cursor = 0usize;
        let mut pure_silent_listen_chunks = 0usize;

        let mut speaking_elapsed_chunks = 0usize;
        let mut h_asst_last: Option<Tensor<3>> = None;
        let mut dec_state = SpeakingDecodeState {
            il_mode: InterleavedMode::Text,
            il_speaking: false,
            il_text_done: false,
            il_slots_left: self.tids.interleaved_n_text,
            il_turn_frames: 0,
            text_history: VecDeque::new(),
            audio_history: VecDeque::new(),
        };
        let mut clause_state = ClauseSpeakState::default();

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

        let cfg = &self.gates.config;

        for (c_pos, ch) in ep.chunks.iter().enumerate() {
            let c_idx = ch.chunk_index;
            let s0 = c_pos * AUDIO_IN_SAMPLES_PER_CHUNK;
            let s1 = s0 + AUDIO_IN_SAMPLES_PER_CHUNK;
            let mut pcm_slice = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
            if s0 < full_pcm.len() {
                let copy_end = s1.min(full_pcm.len());
                pcm_slice[..(copy_end - s0)].copy_from_slice(&full_pcm[s0..copy_end]);
            }

            self.sync_device()?;
            let t_chunk0 = Instant::now();

            // 1. Always advance causal 160 ms user AudioEncoderStream + 14-dim acoustic state.
            let is_last = c_pos + 1 == n_chunks;
            let feats = feat_stream.push(&pcm_slice, AUDIO_IN_SAMPLE_RATE, is_last)?;
            let enc_in = if feats.frames > 0 {
                Some(Tensor::from_data(
                    TensorData::new(feats.values, [1, 128, feats.frames]),
                    &self.device,
                ))
            } else {
                None
            };
            let proj_opt = self
                .model
                .audio
                .encode_stream(enc_in, &mut enc_stream, is_last)?;
            let cur_proj = match proj_opt {
                Some(t) => {
                    let t = t.cast(self.precision.dtype());
                    let n_tok = t.dims()[1];
                    if n_tok >= 2 {
                        t.slice([0..1, 0..2, 0..hidden_size])
                    } else if n_tok == 1 {
                        Tensor::cat(
                            vec![last_proj.clone().slice([0..1, 1..2, 0..hidden_size]), t],
                            1,
                        )
                    } else {
                        last_proj.clone()
                    }
                }
                None => last_proj.clone(),
            };
            last_proj = cur_proj.clone();

            let a_feat = ac_state.step(&pcm_slice);

            let mut is_silent = true;
            let mut decision_kind = ChunkDecisionKind::Silent;
            let mut pred_text = String::new();
            let mut chunk_frames: Vec<Vec<u32>> = Vec::new();
            let mut chunk_pcm_opt: Option<Vec<f32>> = None;
            let was_listening = mode == DuplexMode::Listening;

            if mode == DuplexMode::Listening {
                let h_last_t = self.step_lm_last(cur_proj, &mut cache)?;

                if !ac_state.has_had_speech && ac_state.last_snr_db < 6.0 {
                    pure_silent_listen_chunks += 1;
                } else {
                    pure_silent_listen_chunks = 0;
                }

                if pure_silent_listen_chunks >= cfg.idle_compact_silent_chunks
                    && bc_pending_chunks_left == 0
                {
                    cache = self.model.new_text_cache();
                    let _ = self
                        .model
                        .text
                        .forward_embeddings(self.prefill_emb.clone(), &mut cache)?;
                    pure_silent_listen_chunks = 0;
                    listen_state.fill(0.0);
                    listen_sm.reset_turn();
                    events.push(json!({"chunk": c_idx, "ms": c_idx * u64::from(CHUNK_MS), "event": "IDLE_COMPACT_RESET"}));
                }

                let h_vec = Self::tensor_to_f32_vec(h_last_t)?;
                let t_g0 = Instant::now();
                let (_l_logits, [p_bc, p_spk]) =
                    self.gates.listen.step(&h_vec, &a_feat, &mut listen_state)?;
                gate_latencies_ms.push(t_g0.elapsed().as_secs_f64() * 1000.0);

                let action = listen_sm.step(cfg, &ac_state, p_bc, p_spk, bc_pending_chunks_left);

                match action {
                    P1aListenAction::SpeakOnset { post_bc_upgrade } => {
                        bc_pending_chunks_left = 0;
                        bc_pending_frames.clear();
                        bc_pending_pcm.clear();
                        mode = DuplexMode::Speaking;
                        speaking_elapsed_chunks = 0;
                        barge_sm.reset();
                        barge_state.fill(0.0);
                        pending_user_audio.clear();
                        pending_user_ac.clear();
                        dec_state = SpeakingDecodeState {
                            il_mode: InterleavedMode::Text,
                            il_speaking: false,
                            il_text_done: false,
                            il_slots_left: self.tids.interleaved_n_text,
                            il_turn_frames: 0,
                            text_history: VecDeque::new(),
                            audio_history: VecDeque::new(),
                        };
                        clause_state.reset();

                        let t_onset0 = Instant::now();
                        let mut h_open =
                            self.step_lm_last(self.speak_open_emb.clone(), &mut cache)?;
                        events.push(json!({
                            "chunk": c_idx,
                            "ms": c_idx * u64::from(CHUNK_MS),
                            "event": "SPEAK_ONSET",
                            "speak_mode": self.speak_mode.as_str(),
                            "p_spk": (f64::from(p_spk) * 10000.0).round() / 10000.0,
                            "p_bc": (f64::from(p_bc) * 10000.0).round() / 10000.0,
                            "post_bc_upgrade": post_bc_upgrade,
                        }));

                        let (turn_done, hit_max_frames, close_with_reopen) = if self.speak_mode
                            == SpeakMode::ClauseAudio
                        {
                            let max_frames_left = cfg
                                .max_asst_audio_frames_per_turn
                                .saturating_sub(clause_state.turn_audio_frames);
                            let (txt, pcm_out, fr_cnt, td, ttfa_opt) = self
                                .advance_clause_audio_chunk(
                                    &mut cache,
                                    &mut h_open,
                                    &mut clause_state,
                                    &mut rng,
                                    max_frames_left,
                                    cfg.audio_temperature,
                                    Some(t_onset0),
                                )?;
                            h_asst_last = Some(h_open);
                            total_audio_frames += fr_cnt;
                            if let Some(mut ttfa) = ttfa_opt {
                                ttfa.chunk = c_idx;
                                turn_ttfas.push(ttfa);
                            }
                            if !pcm_out.is_empty() || !txt.is_empty() {
                                is_silent = false;
                                decision_kind = if txt.is_empty() {
                                    ChunkDecisionKind::SpeechCont
                                } else {
                                    ChunkDecisionKind::SpeechText
                                };
                            }
                            pred_text = txt;
                            if !pcm_out.is_empty() {
                                chunk_pcm_opt = Some(pcm_out);
                            }
                            speaking_elapsed_chunks += 1;
                            let hm = clause_state.turn_audio_frames
                                >= cfg.max_asst_audio_frames_per_turn
                                && clause_state.queue.queued_samples() == 0;
                            (td, hm, clause_state.hit_im_end)
                        } else {
                            let max_frames_left = cfg
                                .max_asst_audio_frames_per_turn
                                .saturating_sub(dec_state.il_turn_frames);
                            let (txt_ids, frames, td, ttfa_opt) = self.advance_speaking_chunk(
                                &mut cache,
                                &mut h_open,
                                &mut dec_state,
                                &mut rng,
                                max_frames_left,
                                cfg.audio_temperature,
                                Some(t_onset0),
                            )?;
                            let txt = self.decode_text_ids(&txt_ids)?;
                            h_asst_last = Some(h_open);
                            dec_state.il_turn_frames += frames.len();
                            if let Some(mut ttfa) = ttfa_opt {
                                ttfa.chunk = c_idx;
                                turn_ttfas.push(ttfa);
                            }
                            if !frames.is_empty() || !txt.is_empty() {
                                is_silent = false;
                                decision_kind = if txt.is_empty() {
                                    ChunkDecisionKind::SpeechCont
                                } else {
                                    ChunkDecisionKind::SpeechText
                                };
                            }
                            pred_text = txt;
                            chunk_frames = frames;
                            speaking_elapsed_chunks += 1;
                            let hm = dec_state.il_turn_frames >= cfg.max_asst_audio_frames_per_turn;
                            (td, hm, td)
                        };

                        if turn_done || hit_max_frames {
                            let reopen = if close_with_reopen {
                                self.reopen_after_im_end_emb.clone()
                            } else {
                                self.close_and_reopen_user_emb.clone()
                            };
                            let _ = self.model.text.forward_embeddings(reopen, &mut cache)?;
                            mode = DuplexMode::Listening;
                            listen_state.fill(0.0);
                            listen_sm.reset_turn();
                            ac_state.reset_turn(false);
                            events.push(json!({"chunk": c_idx, "ms": c_idx * u64::from(CHUNK_MS), "event": "UTTERANCE_EOS"}));
                        }
                    }
                    P1aListenAction::Backchannel => {
                        let idx = bc_clip_cursor % self.bc_clips.len();
                        bc_clip_cursor += 1;
                        let (bc_text, bc_frames_all) = &self.bc_clips[idx];
                        is_silent = false;
                        decision_kind = ChunkDecisionKind::SpeechText;
                        pred_text = bc_text.clone();
                        if self.speak_mode == SpeakMode::ClauseAudio {
                            if let Some((_, bc_chunks)) = self.bc_clips_pcm.get(idx)
                                && let Some((first, rest)) = bc_chunks.split_first()
                            {
                                chunk_pcm_opt = Some(first.clone());
                                bc_pending_pcm.clear();
                                for c in rest {
                                    bc_pending_pcm.push_back(c.clone());
                                }
                                bc_pending_chunks_left = bc_pending_pcm.len();
                            }
                        } else {
                            let take = AUDIO_OUT_FRAMES_PER_CHUNK.min(bc_frames_all.len());
                            chunk_frames = bc_frames_all[..take].to_vec();
                            bc_pending_frames = bc_frames_all[take..].to_vec();
                            bc_pending_chunks_left =
                                bc_pending_frames.len().div_ceil(AUDIO_OUT_FRAMES_PER_CHUNK);
                        }
                        events.push(json!({
                            "chunk": c_idx,
                            "ms": c_idx * u64::from(CHUNK_MS),
                            "event": "BACKCHANNEL",
                            "text": bc_text,
                            "p_bc": (f64::from(p_bc) * 10000.0).round() / 10000.0,
                            "p_spk": (f64::from(p_spk) * 10000.0).round() / 10000.0,
                            "kv_polluted": false,
                        }));
                    }
                    P1aListenAction::Silent => {
                        if self.speak_mode == SpeakMode::ClauseAudio {
                            if let Some(next_bc) = bc_pending_pcm.pop_front() {
                                is_silent = false;
                                decision_kind = ChunkDecisionKind::SpeechCont;
                                chunk_pcm_opt = Some(next_bc);
                                bc_pending_chunks_left = bc_pending_pcm.len();
                            } else {
                                is_silent = true;
                                decision_kind = ChunkDecisionKind::Silent;
                            }
                        } else if bc_pending_chunks_left > 0 {
                            is_silent = false;
                            decision_kind = ChunkDecisionKind::SpeechCont;
                            let take = AUDIO_OUT_FRAMES_PER_CHUNK.min(bc_pending_frames.len());
                            chunk_frames = bc_pending_frames.drain(..take).collect();
                            bc_pending_chunks_left -= 1;
                        } else {
                            is_silent = true;
                            decision_kind = ChunkDecisionKind::Silent;
                        }
                    }
                }
            } else {
                // SPEAKING: push into 3-chunk ring buffer & monitor post-projector BargeInGateV2.
                if pending_user_audio.len() == 3 {
                    pending_user_audio.pop_front();
                    pending_user_ac.pop_front();
                }
                pending_user_audio.push_back(cur_proj.clone());
                pending_user_ac.push_back(a_feat);

                let e_mean_t = cur_proj.mean_dim(1);
                let e_vec = Self::tensor_to_f32_vec(e_mean_t)?;
                let extra: [f32; BARGE_EXTRA_DIM] = [
                    ((speaking_elapsed_chunks as f32) / 40.0).min(3.0),
                    if speaking_elapsed_chunks >= cfg.barge_min_speaking_chunks {
                        1.0
                    } else {
                        0.0
                    },
                ];

                let t_g0 = Instant::now();
                let (_b_logits, [_p_cont, p_barge]) =
                    self.gates
                        .barge
                        .step(&e_vec, &a_feat, &extra, &mut barge_state)?;
                gate_latencies_ms.push(t_g0.elapsed().as_secs_f64() * 1000.0);

                if barge_sm.should_yield(
                    cfg,
                    speaking_elapsed_chunks,
                    ac_state.last_snr_db,
                    p_barge,
                ) {
                    is_silent = true;
                    decision_kind = ChunkDecisionKind::Silent;
                    let flushed_samples = if self.speak_mode == SpeakMode::ClauseAudio {
                        let dropped = clause_state.flush_barge_in();
                        let close_emb = if clause_state.hit_im_end {
                            self.reopen_after_im_end_emb.clone()
                        } else {
                            self.close_and_reopen_user_emb.clone()
                        };
                        let _ = self.model.text.forward_embeddings(close_emb, &mut cache)?;
                        dropped
                    } else {
                        if !dec_state.il_text_done {
                            let _ = self
                                .model
                                .text
                                .forward_embeddings(self.text_end_emb.clone(), &mut cache)?;
                        }
                        let _ = self.model.text.forward_embeddings(
                            self.close_and_reopen_user_emb.clone(),
                            &mut cache,
                        )?;
                        0
                    };

                    // Losslessly replay last `barge_replay_chunks` user chunks into KV-cache + ListenGate.
                    let replay_n = pending_user_audio.len().min(cfg.barge_replay_chunks);
                    let skip = pending_user_audio.len() - replay_n;
                    listen_state.fill(0.0);
                    listen_sm.reset_turn();
                    ac_state.reset_turn(true);
                    for (r_emb, r_ac) in pending_user_audio
                        .iter()
                        .skip(skip)
                        .zip(pending_user_ac.iter().skip(skip))
                    {
                        let h_r = self.step_lm_last(r_emb.clone(), &mut cache)?;
                        let h_r_vec = Self::tensor_to_f32_vec(h_r)?;
                        let _ = self.gates.listen.step(&h_r_vec, r_ac, &mut listen_state)?;
                    }

                    mode = DuplexMode::Listening;
                    speaking_elapsed_chunks = 0;
                    barge_sm.reset();
                    barge_state.fill(0.0);
                    pending_user_audio.clear();
                    pending_user_ac.clear();
                    events.push(json!({
                        "chunk": c_idx,
                        "ms": c_idx * u64::from(CHUNK_MS),
                        "event": "YIELD_BARGE_IN",
                        "p_barge": (f64::from(p_barge) * 10000.0).round() / 10000.0,
                        "replayed_chunks": replay_n,
                        "flushed_samples": flushed_samples,
                    }));
                } else {
                    let h_ref = h_asst_last.as_mut().ok_or_else(|| {
                        DuplexError::Protocol("missing h_asst_last in Speaking mode".into())
                    })?;
                    let (turn_done, hit_max_frames, close_with_reopen, turn_frames_out) =
                        if self.speak_mode == SpeakMode::ClauseAudio {
                            let max_frames_left = cfg
                                .max_asst_audio_frames_per_turn
                                .saturating_sub(clause_state.turn_audio_frames);
                            let (txt, pcm_out, fr_cnt, td, _) = self.advance_clause_audio_chunk(
                                &mut cache,
                                h_ref,
                                &mut clause_state,
                                &mut rng,
                                max_frames_left,
                                cfg.audio_temperature,
                                None,
                            )?;
                            total_audio_frames += fr_cnt;
                            if !pcm_out.is_empty() || !txt.is_empty() {
                                is_silent = false;
                                decision_kind = if txt.is_empty() {
                                    ChunkDecisionKind::SpeechCont
                                } else {
                                    ChunkDecisionKind::SpeechText
                                };
                            }
                            pred_text = txt;
                            if !pcm_out.is_empty() {
                                chunk_pcm_opt = Some(pcm_out);
                            }
                            speaking_elapsed_chunks += 1;
                            let hm = clause_state.turn_audio_frames
                                >= cfg.max_asst_audio_frames_per_turn
                                && clause_state.queue.queued_samples() == 0;
                            (
                                td,
                                hm,
                                clause_state.hit_im_end,
                                clause_state.turn_audio_frames,
                            )
                        } else {
                            let max_frames_left = cfg
                                .max_asst_audio_frames_per_turn
                                .saturating_sub(dec_state.il_turn_frames);
                            let (txt_ids, frames, td, _) = self.advance_speaking_chunk(
                                &mut cache,
                                h_ref,
                                &mut dec_state,
                                &mut rng,
                                max_frames_left,
                                cfg.audio_temperature,
                                None,
                            )?;
                            let txt = self.decode_text_ids(&txt_ids)?;
                            dec_state.il_turn_frames += frames.len();
                            if !frames.is_empty() || !txt.is_empty() {
                                is_silent = false;
                                decision_kind = if txt.is_empty() {
                                    ChunkDecisionKind::SpeechCont
                                } else {
                                    ChunkDecisionKind::SpeechText
                                };
                            }
                            pred_text = txt;
                            chunk_frames = frames;
                            speaking_elapsed_chunks += 1;
                            let hm = dec_state.il_turn_frames >= cfg.max_asst_audio_frames_per_turn;
                            (td, hm, td, dec_state.il_turn_frames)
                        };

                    if turn_done || hit_max_frames {
                        let reopen = if close_with_reopen {
                            self.reopen_after_im_end_emb.clone()
                        } else {
                            self.close_and_reopen_user_emb.clone()
                        };
                        let _ = self.model.text.forward_embeddings(reopen, &mut cache)?;
                        mode = DuplexMode::Listening;
                        speaking_elapsed_chunks = 0;
                        barge_sm.reset();
                        barge_state.fill(0.0);
                        listen_state.fill(0.0);
                        listen_sm.reset_turn();
                        pending_user_audio.clear();
                        pending_user_ac.clear();
                        ac_state.reset_turn(false);
                        events.push(json!({
                            "chunk": c_idx,
                            "ms": c_idx * u64::from(CHUNK_MS),
                            "event": if turn_done { "UTTERANCE_EOS" } else { "UTTERANCE_MAXLEN_STOP" },
                            "turn_frames": turn_frames_out,
                        }));
                    }
                }
            }

            if self.speak_mode == SpeakMode::ClauseAudio {
                if !is_silent && chunk_pcm_opt.is_some() {
                    clause_pcm_by_chunk[c_pos] = chunk_pcm_opt;
                }
            } else if !is_silent && !chunk_frames.is_empty() {
                if !in_spoken_span {
                    spoken_spans.push(Vec::new());
                    in_spoken_span = true;
                }
                if let Some(span) = spoken_spans.last_mut() {
                    total_audio_frames += chunk_frames.len();
                    span.extend(chunk_frames);
                }
            } else {
                in_spoken_span = false;
            }

            self.sync_device()?;
            let chunk_ms = (t_chunk0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
            if is_silent && was_listening {
                listen_latencies_ms.push(chunk_ms);
            } else if !is_silent {
                speak_latencies_ms.push(chunk_ms);
            }

            pred_chunks.push(ChunkPrediction {
                chunk_index: c_idx,
                is_silent,
                decision_kind,
                spoken_text: pred_text,
                background_actions: Vec::new(),
                latency_ms: chunk_ms,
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

fn stats_of(values: &[f64]) -> LatencyStats {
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
    let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
    LatencyStats {
        count: values.len(),
        mean_ms: r3(sum / values.len() as f64),
        p50_ms: r3(percentile(values, 50.0)),
        p95_ms: r3(percentile(values, 95.0)),
        max_ms: r3(max_ms),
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

    let overall = stats_of(&all_lat);
    let listen = stats_of(&listen_lat);
    let speak = stats_of(&speak_lat);
    let gate_step = stats_of(&gate_lat);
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

/// Real-time finite-state indicator reported for every 160 ms chunk in `LiveP1aSession`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum P1aLiveState {
    Listening,
    Backchannel,
    Speaking,
    BargeIn,
}

impl P1aLiveState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Listening => "LISTENING",
            Self::Backchannel => "BACKCHANNEL",
            Self::Speaking => "SPEAKING",
            Self::BargeIn => "BARGE_IN",
        }
    }
}

/// Isolated post-turn Chinese ASR result for one live user utterance (`serve-p1a` UI).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveUserTranscript {
    pub turn_id: u64,
    pub text: String,
    pub asr_ms: f64,
    pub interrupted: bool,
}

/// Output produced by one 160 ms step of `LiveP1aSession`.
#[derive(Clone, Debug)]
pub struct LiveP1aChunkOutput {
    pub chunk_index: u64,
    pub turn_id: u64,
    pub state: P1aLiveState,
    pub event: Option<String>,
    pub flush_playback: bool,
    pub text_delta: String,
    pub audio_pcm_24k: Option<Vec<f32>>,
    pub p_spk: f32,
    pub p_bc: f32,
    pub p_barge: f32,
    pub rms_db: f32,
    pub snr_db: f32,
    pub is_speech: bool,
    pub latency_ms: f64,
    pub gate_ms: f64,
    pub ttfa_mixed_ms: Option<f64>,
    pub ttfa_first_audio_ms: Option<f64>,
    pub audio_temperature: f32,
    pub clause_index: usize,
    pub turn_audio_ms: u64,
    pub echo_corr: f32,
    pub echo_resid_rms_db: f32,
    pub echo_suppressed: bool,
    pub needs_post_turn_asr: bool,
}

struct PendingPostTurnAsr {
    turn_id: u64,
    pcm_16k: Vec<f32>,
    asst_text: String,
    interrupted: bool,
}

/// Stateful real-time 160 ms `P1aContinuous` session for WebSocket / microphone streaming.
pub struct LiveP1aSession {
    engine: P1aDuplexEngine,
    cache: TextCache,
    feat_stream: AudioFeatureStream,
    enc_stream: AudioEncoderStream,
    codec_stream: CodecStream,
    last_proj: Tensor<3>,
    ac_state: CausalAcousticStateV2,
    listen_state: Vec<f32>,
    barge_state: Vec<f32>,
    listen_sm: P1aListenStateMachine,
    barge_sm: P1aBargeStateMachine,
    mode: DuplexMode,
    pending_user_audio: VecDeque<Tensor<3>>,
    pending_user_ac: VecDeque<[f32; ACOUSTIC_FEAT_DIM_V2]>,
    pending_user_pcm: VecDeque<Vec<f32>>,
    bc_pending_pcm: VecDeque<Vec<f32>>,
    bc_clip_cursor: usize,
    mic_conditioner: LiveMicConditioner,
    echo_guard: LiveEchoGuard,
    idle_tracker: LiveIdleLeadTracker,
    idle_pre_roll: VecDeque<(Tensor<3>, [f32; ACOUSTIC_FEAT_DIM_V2])>,
    turn_audio_buf: LiveTurnAudioBuffer,
    pending_asr_turn: Option<(u64, Vec<f32>)>,
    pending_post_turn: Option<PendingPostTurnAsr>,
    current_turn_id: u64,
    current_turn_asst_text: String,
    live_text_history: LiveTextHistory,
    completed_turns: usize,
    speaking_elapsed_chunks: usize,
    turn_audio_samples_emitted: usize,
    h_asst_last: Option<Tensor<3>>,
    dec_state: SpeakingDecodeState,
    clause_state: ClauseSpeakState,
    turn_text_ids: Vec<u32>,
    turn_text_emitted_bytes: usize,
    rng: SplitMix64,
    seed: u64,
    audio_temperature: f32,
    chunk_index: u64,
}

impl LiveP1aSession {
    /// Initializes a live session primed with 80 ms silence on `AudioEncoderStream` and
    /// ready to accept continuous 160 ms 16 kHz microphone PCM chunks.
    pub fn new(engine: P1aDuplexEngine, seed: u64, audio_temperature: f32) -> Result<Self> {
        let hidden_size = engine.model.text.hidden_size();
        let cache = engine.model.new_text_cache();
        let feat_stream = AudioFeatureStream::new();
        let enc_stream = engine.model.audio.new_stream();
        let codec_stream = engine.model.codec.new_stream();
        let last_proj =
            Tensor::<3>::zeros([1, 2, hidden_size], &engine.device).cast(engine.precision.dtype());
        let listen_state = engine.gates.listen.new_state();
        let barge_state = engine.gates.barge.new_state();
        let il_n_text = engine.tids.interleaved_n_text;

        let mut session = Self {
            engine,
            cache,
            feat_stream,
            enc_stream,
            codec_stream,
            last_proj,
            ac_state: CausalAcousticStateV2::new(AUDIO_IN_SAMPLE_RATE),
            listen_state,
            barge_state,
            listen_sm: P1aListenStateMachine::default(),
            barge_sm: P1aBargeStateMachine::default(),
            mode: DuplexMode::Listening,
            pending_user_audio: VecDeque::with_capacity(4),
            pending_user_ac: VecDeque::with_capacity(4),
            pending_user_pcm: VecDeque::with_capacity(4),
            bc_pending_pcm: VecDeque::new(),
            bc_clip_cursor: 0,
            mic_conditioner: LiveMicConditioner::default(),
            echo_guard: LiveEchoGuard::default(),
            idle_tracker: LiveIdleLeadTracker::default(),
            idle_pre_roll: VecDeque::with_capacity(3),
            turn_audio_buf: LiveTurnAudioBuffer::default(),
            pending_asr_turn: None,
            pending_post_turn: None,
            current_turn_id: 0,
            current_turn_asst_text: String::new(),
            live_text_history: LiveTextHistory::default(),
            completed_turns: 0,
            speaking_elapsed_chunks: 0,
            turn_audio_samples_emitted: 0,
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
            turn_text_ids: Vec::new(),
            turn_text_emitted_bytes: 0,
            rng: SplitMix64::new(seed),
            seed,
            audio_temperature: audio_temperature.clamp(0.0, 2.0),
            chunk_index: 0,
        };
        session.reset(Some(seed), Some(audio_temperature))?;
        Ok(session)
    }

    pub fn engine(&self) -> &P1aDuplexEngine {
        &self.engine
    }

    pub fn audio_temperature(&self) -> f32 {
        self.audio_temperature
    }

    pub fn set_audio_temperature(&mut self, temp: f32) {
        if temp.is_finite() {
            self.audio_temperature = temp.clamp(0.0, 2.0);
        }
    }

    pub fn set_live_mic_conditioner_config(&mut self, cfg: LiveMicConditionerConfig) {
        self.mic_conditioner = LiveMicConditioner::new(AUDIO_IN_SAMPLE_RATE, cfg);
    }

    pub fn set_live_echo_guard_config(&mut self, cfg: LiveEchoGuardConfig) {
        self.echo_guard = LiveEchoGuard::new(cfg);
    }

    /// Resets KV-cache, streaming encoders, acoustic frontend, and gate state machines.
    pub fn reset(&mut self, seed: Option<u64>, audio_temperature: Option<f32>) -> Result<()> {
        if let Some(s) = seed {
            self.seed = s;
        }
        if let Some(t) = audio_temperature {
            self.set_audio_temperature(t);
        }
        self.rng = SplitMix64::new(self.seed);
        self.chunk_index = 0;

        self.cache = self.engine.model.new_text_cache();
        let _ = self
            .engine
            .model
            .text
            .forward_embeddings(self.engine.prefill_emb.clone(), &mut self.cache)?;

        self.feat_stream = AudioFeatureStream::new();
        self.enc_stream = self.engine.model.audio.new_stream();
        let prime_feats =
            self.feat_stream
                .push(&vec![0.0_f32; 1280], AUDIO_IN_SAMPLE_RATE, false)?;
        if prime_feats.frames > 0 {
            let t = Tensor::from_data(
                TensorData::new(prime_feats.values, [1, 128, prime_feats.frames]),
                &self.engine.device,
            );
            let _ = self
                .engine
                .model
                .audio
                .encode_stream(Some(t), &mut self.enc_stream, false)?;
        }

        let hidden_size = self.engine.model.text.hidden_size();
        self.last_proj = Tensor::<3>::zeros([1, 2, hidden_size], &self.engine.device)
            .cast(self.engine.precision.dtype());
        self.codec_stream = self.engine.model.codec.new_stream();
        self.ac_state = CausalAcousticStateV2::new(AUDIO_IN_SAMPLE_RATE);
        self.listen_state.fill(0.0);
        self.barge_state.fill(0.0);
        self.listen_sm = P1aListenStateMachine::default();
        self.barge_sm = P1aBargeStateMachine::default();
        self.mode = DuplexMode::Listening;
        self.pending_user_audio.clear();
        self.pending_user_ac.clear();
        self.pending_user_pcm.clear();
        self.bc_pending_pcm.clear();
        self.mic_conditioner.reset();
        self.echo_guard.reset();
        self.idle_tracker.reset_session();
        self.idle_pre_roll.clear();
        self.turn_audio_buf.clear_all();
        self.pending_asr_turn = None;
        self.pending_post_turn = None;
        self.current_turn_id = 0;
        self.current_turn_asst_text.clear();
        self.live_text_history.clear();
        self.completed_turns = 0;
        self.speaking_elapsed_chunks = 0;
        self.turn_audio_samples_emitted = 0;
        self.h_asst_last = None;
        self.dec_state = SpeakingDecodeState {
            il_mode: InterleavedMode::Text,
            il_speaking: false,
            il_text_done: false,
            il_slots_left: self.engine.tids.interleaved_n_text,
            il_turn_frames: 0,
            text_history: VecDeque::new(),
            audio_history: VecDeque::new(),
        };
        self.clause_state.reset();
        self.turn_text_ids.clear();
        self.turn_text_emitted_bytes = 0;
        self.engine.sync_device()
    }

    fn take_utf8_text_delta(&mut self, new_ids: &[u32], flush_final: bool) -> Result<String> {
        if !new_ids.is_empty() {
            self.turn_text_ids.extend_from_slice(new_ids);
        }
        if self.turn_text_ids.is_empty() {
            return Ok(String::new());
        }
        let full = self.engine.decode_text_ids(&self.turn_text_ids)?;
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

    /// Rebuilds the live main `TextCache` from the system prompt plus compact text history
    /// (`<= 24`-token Metal-safe slices), eliminating multi-turn raw `<|audio|>` KV bloat and
    /// repetition attractors while preserving multi-turn conversational context.
    fn rebuild_compacted_cache(&mut self, reprime_audio_encoder: bool) -> Result<()> {
        const COMPACT_PREFILL_CHUNK: usize = 24;
        let tids = &self.engine.tids;
        let tok = &self.engine.model.tokenizer;
        let nl_ids = tok.encode("\n")?;

        let mut ids = vec![tids.bos_id, tids.im_start_id];
        ids.extend(tok.encode(&format!("system\n{P1A_QA_SYSTEM_PROMPT}"))?);
        ids.push(tids.im_end_id);

        for (user_text, asst_text) in self.live_text_history.turns() {
            ids.extend(&nl_ids);
            ids.push(tids.im_start_id);
            ids.extend(tok.encode(&format!("user\n{user_text}"))?);
            ids.push(tids.im_end_id);
            ids.extend(&nl_ids);
            ids.push(tids.im_start_id);
            ids.extend(tok.encode("assistant\n")?);
            ids.push(tids.think_start_id);
            ids.push(tids.think_end_id);
            ids.extend(tok.encode(asst_text)?);
            ids.push(tids.im_end_id);
        }
        ids.extend(&tids.reopen_after_im_end_ids);

        self.cache = self.engine.model.new_text_cache();
        for chunk in ids.chunks(COMPACT_PREFILL_CHUNK) {
            let emb = self.engine.model.text.embed_tokens(chunk)?;
            let _ = self
                .engine
                .model
                .text
                .forward_embeddings(emb, &mut self.cache)?;
        }

        if reprime_audio_encoder {
            self.feat_stream = AudioFeatureStream::new();
            self.enc_stream = self.engine.model.audio.new_stream();
            let prime_feats =
                self.feat_stream
                    .push(&vec![0.0_f32; 1280], AUDIO_IN_SAMPLE_RATE, false)?;
            if prime_feats.frames > 0 {
                let t = Tensor::from_data(
                    TensorData::new(prime_feats.values, [1, 128, prime_feats.frames]),
                    &self.engine.device,
                );
                let _ =
                    self.engine
                        .model
                        .audio
                        .encode_stream(Some(t), &mut self.enc_stream, false)?;
            }
        }
        Ok(())
    }

    /// Runs deferred post-turn isolated Chinese ASR and (for normal turn completion) compacts
    /// the main KV-cache with the completed `(user_asr, assistant_text)` pair.
    /// Called by `p1a_server.rs` right AFTER sending `SPEAK_DONE` / `BARGE_IN` frames so TTFA
    /// and instant barge-in playback flush incur zero ASR delay.
    pub fn run_post_turn_asr(&mut self) -> Result<Option<LiveUserTranscript>> {
        let Some(pending) = self.pending_post_turn.take() else {
            return Ok(None);
        };
        let max_tokens = if pending.interrupted { 48 } else { 96 };
        let t0 = Instant::now();
        let text = self
            .engine
            .transcribe_user_turn_pcm_16k(&pending.pcm_16k, max_tokens)
            .unwrap_or_default();
        self.engine.sync_device()?;
        let asr_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;

        if !pending.interrupted {
            self.live_text_history.push_turn(&text, &pending.asst_text);
            self.rebuild_compacted_cache(true)?;
        }

        Ok(Some(LiveUserTranscript {
            turn_id: pending.turn_id,
            text,
            asr_ms,
            interrupted: pending.interrupted,
        }))
    }

    /// Processes exactly one 160 ms (2,560-sample @ 16 kHz) chunk and returns telemetry +
    /// optional 24 kHz assistant PCM for immediate WebSocket playback.
    pub fn step_chunk(&mut self, pcm_16k: &[f32]) -> Result<LiveP1aChunkOutput> {
        // Safety fallback if a direct caller stepped without calling `run_post_turn_asr()`.
        if self.pending_post_turn.is_some() {
            let _ = self.run_post_turn_asr()?;
        }

        let mut pcm_slice = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        let copy_len = pcm_16k.len().min(AUDIO_IN_SAMPLES_PER_CHUNK);
        pcm_slice[..copy_len].copy_from_slice(&pcm_16k[..copy_len]);
        // Freeze positive AGC during SPEAKING so speaker residual echo is never amplified.
        let allow_positive_agc = self.mode == DuplexMode::Listening;
        let pcm_cond = self
            .mic_conditioner
            .process_chunk_with_mode(&pcm_slice, allow_positive_agc);

        let c_idx = self.chunk_index;
        self.chunk_index += 1;
        let hidden_size = self.engine.model.text.hidden_size();

        self.engine.sync_device()?;
        let t_chunk0 = Instant::now();

        let feats = self
            .feat_stream
            .push(&pcm_cond, AUDIO_IN_SAMPLE_RATE, false)?;
        let enc_in = if feats.frames > 0 {
            Some(Tensor::from_data(
                TensorData::new(feats.values, [1, 128, feats.frames]),
                &self.engine.device,
            ))
        } else {
            None
        };
        let proj_opt =
            self.engine
                .model
                .audio
                .encode_stream(enc_in, &mut self.enc_stream, false)?;
        let cur_proj = match proj_opt {
            Some(t) => {
                let t = t.cast(self.engine.precision.dtype());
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

        let a_feat = self.ac_state.step(&pcm_cond);
        let rms_db = self.ac_state.prev_rms_db;
        let snr_db = self.ac_state.last_snr_db;
        let is_speech = self.ac_state.speech_run > 0;

        let live_state;
        let mut event: Option<String> = None;
        let mut flush_playback = false;
        let mut text_delta = String::new();
        let mut audio_pcm_24k: Option<Vec<f32>> = None;
        let mut p_spk_out = 0.0_f32;
        let mut p_bc_out = 0.0_f32;
        let mut p_barge_out = 0.0_f32;
        let mut echo_corr_out = 0.0_f32;
        let mut echo_resid_rms_db_out = rms_db;
        let mut echo_suppressed_out = false;
        let mut needs_post_turn_asr = false;
        let gate_ms;
        let mut ttfa_mixed_ms = None;
        let mut ttfa_first_audio_ms = None;

        if self.mode == DuplexMode::Listening {
            // Treat WebRTC NS comfort noise (rms <= -48 dBFS even when snr spikes) AND
            // low-SNR room noise as pure idle so silent multi-turn gaps never flood KV.
            let is_pure_idle = !self.ac_state.has_had_speech
                && (rms_db <= -48.0 || self.ac_state.last_snr_db < 6.0)
                && !is_speech
                && self.bc_pending_pcm.is_empty();
            let voice_active = is_speech || (rms_db > -46.0 && snr_db > 6.0);
            self.turn_audio_buf
                .push_listening_chunk(&pcm_cond, voice_active);
            let idle_action = self.idle_tracker.step(is_pure_idle, self.completed_turns);

            if idle_action == LiveIdleLeadAction::PauseKvWrites {
                if self.idle_pre_roll.len() == 2 {
                    self.idle_pre_roll.pop_front();
                }
                self.idle_pre_roll.push_back((cur_proj, a_feat));
                live_state = P1aLiveState::Listening;
                gate_ms = 0.0;
            } else {
                match idle_action {
                    LiveIdleLeadAction::ResetPrefillCache => {
                        self.cache = self.engine.model.new_text_cache();
                        let _ = self
                            .engine
                            .model
                            .text
                            .forward_embeddings(self.engine.prefill_emb.clone(), &mut self.cache)?;
                        self.listen_state.fill(0.0);
                        self.listen_sm.reset_turn();
                        // Preserve learned noise_floor_db while clearing turn counters.
                        self.ac_state.reset_turn(false);
                        self.mic_conditioner.reset_turn_keep_noise_floor();
                        self.turn_audio_buf.clear_turn_keep_pre_roll();
                        event = Some("IDLE_LEAD_RESET".to_string());
                    }
                    LiveIdleLeadAction::ResumeWithPreRoll => {
                        self.listen_state.fill(0.0);
                        self.listen_sm.reset_turn();
                        while let Some((pre_proj, pre_ac)) = self.idle_pre_roll.pop_front() {
                            let h_pre = self.engine.step_lm_last(pre_proj, &mut self.cache)?;
                            let h_pre_vec = P1aDuplexEngine::tensor_to_f32_vec(h_pre)?;
                            let _ = self.engine.gates.listen.step(
                                &h_pre_vec,
                                &pre_ac,
                                &mut self.listen_state,
                            )?;
                        }
                    }
                    LiveIdleLeadAction::Normal | LiveIdleLeadAction::PauseKvWrites => {}
                }

                let h_last_t = self.engine.step_lm_last(cur_proj, &mut self.cache)?;
                let h_vec = P1aDuplexEngine::tensor_to_f32_vec(h_last_t)?;
                let t_g0 = Instant::now();
                let (_l_logits, [p_bc, p_spk]) =
                    self.engine
                        .gates
                        .listen
                        .step(&h_vec, &a_feat, &mut self.listen_state)?;
                gate_ms = (t_g0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
                p_bc_out = p_bc;
                p_spk_out = p_spk;

                let action = self.listen_sm.step(
                    &self.engine.gates.config,
                    &self.ac_state,
                    p_bc,
                    p_spk,
                    self.bc_pending_pcm.len(),
                );

                match action {
                    P1aListenAction::SpeakOnset { .. } => {
                        self.bc_pending_pcm.clear();
                        self.mode = DuplexMode::Speaking;
                        live_state = P1aLiveState::Speaking;
                        event = Some("SPEAK_ONSET".to_string());
                        self.current_turn_id += 1;
                        let turn_pcm = self.turn_audio_buf.take_turn_pcm();
                        self.pending_asr_turn = Some((self.current_turn_id, turn_pcm));
                        self.current_turn_asst_text.clear();
                        self.speaking_elapsed_chunks = 0;
                        self.turn_audio_samples_emitted = 0;
                        self.barge_sm.reset();
                        self.barge_state.fill(0.0);
                        self.echo_guard.reset_barge_streak();
                        self.pending_user_audio.clear();
                        self.pending_user_ac.clear();
                        self.pending_user_pcm.clear();
                        self.codec_stream = self.engine.model.codec.new_stream();
                        self.turn_text_ids.clear();
                        self.turn_text_emitted_bytes = 0;
                        self.dec_state = SpeakingDecodeState {
                            il_mode: InterleavedMode::Text,
                            il_speaking: false,
                            il_text_done: false,
                            il_slots_left: self.engine.tids.interleaved_n_text,
                            il_turn_frames: 0,
                            text_history: VecDeque::new(),
                            audio_history: VecDeque::new(),
                        };
                        self.clause_state.reset();

                        let t_onset0 = Instant::now();
                        let mut h_open = self
                            .engine
                            .step_lm_last(self.engine.speak_open_emb.clone(), &mut self.cache)?;

                        let (reached_end, turn_done_clean, close_with_reopen, mut pcm_out) =
                            if self.engine.speak_mode == SpeakMode::ClauseAudio {
                                let max_frames_left = self
                                    .engine
                                    .gates
                                    .config
                                    .max_asst_audio_frames_per_turn
                                    .saturating_sub(self.clause_state.turn_audio_frames);
                                let (txt, pcm, _fr_cnt, td, ttfa_opt) =
                                    self.engine.advance_clause_audio_chunk(
                                        &mut self.cache,
                                        &mut h_open,
                                        &mut self.clause_state,
                                        &mut self.rng,
                                        max_frames_left,
                                        self.audio_temperature,
                                        Some(t_onset0),
                                    )?;
                                self.h_asst_last = Some(h_open);
                                self.speaking_elapsed_chunks += 1;
                                if let Some(ttfa) = ttfa_opt {
                                    ttfa_mixed_ms = ttfa.ttfa_mixed_start_ms;
                                    ttfa_first_audio_ms = ttfa.ttfa_first_audio_ms;
                                }
                                text_delta = txt;
                                let reached = td
                                    || (self.clause_state.turn_audio_frames
                                        >= self.engine.gates.config.max_asst_audio_frames_per_turn
                                        && self.clause_state.queue.queued_samples() == 0);
                                (reached, td, self.clause_state.hit_im_end, pcm)
                            } else {
                                let max_frames_left = self
                                    .engine
                                    .gates
                                    .config
                                    .max_asst_audio_frames_per_turn
                                    .saturating_sub(self.dec_state.il_turn_frames);
                                let (txt_ids, frames, td, ttfa_opt) =
                                    self.engine.advance_speaking_chunk(
                                        &mut self.cache,
                                        &mut h_open,
                                        &mut self.dec_state,
                                        &mut self.rng,
                                        max_frames_left,
                                        self.audio_temperature,
                                        Some(t_onset0),
                                    )?;
                                self.h_asst_last = Some(h_open);
                                self.dec_state.il_turn_frames += frames.len();
                                self.speaking_elapsed_chunks += 1;

                                if let Some(ttfa) = ttfa_opt {
                                    ttfa_mixed_ms = ttfa.ttfa_mixed_start_ms;
                                    ttfa_first_audio_ms = ttfa.ttfa_first_audio_ms;
                                }

                                let reached = td
                                    || self.dec_state.il_turn_frames
                                        >= self.engine.gates.config.max_asst_audio_frames_per_turn;
                                text_delta = self.take_utf8_text_delta(&txt_ids, reached)?;

                                let pcm = if !frames.is_empty() {
                                    self.engine.model.codec.decode_stream(
                                        &frames,
                                        &mut self.codec_stream,
                                        false,
                                    )?
                                } else {
                                    Vec::new()
                                };
                                (reached, td, td, pcm)
                            };

                        if !text_delta.is_empty() {
                            self.current_turn_asst_text.push_str(&text_delta);
                        }

                        if reached_end {
                            if self.engine.speak_mode == SpeakMode::Interleaved {
                                pcm_out.extend(self.engine.model.codec.decode_stream(
                                    &[],
                                    &mut self.codec_stream,
                                    true,
                                )?);
                                self.codec_stream = self.engine.model.codec.new_stream();
                            }
                            let _ = close_with_reopen;
                            if let Some((turn_id, pcm_16k)) = self.pending_asr_turn.take() {
                                self.pending_post_turn = Some(PendingPostTurnAsr {
                                    turn_id,
                                    pcm_16k,
                                    asst_text: std::mem::take(&mut self.current_turn_asst_text),
                                    interrupted: false,
                                });
                                needs_post_turn_asr = true;
                            } else {
                                self.current_turn_asst_text.clear();
                                self.rebuild_compacted_cache(true)?;
                            }
                            self.mode = DuplexMode::Listening;
                            self.speaking_elapsed_chunks = 0;
                            self.completed_turns += 1;
                            self.idle_tracker.reset_turn();
                            self.idle_pre_roll.clear();
                            self.mic_conditioner.reset_turn_keep_noise_floor();
                            self.listen_state.fill(0.0);
                            self.listen_sm.reset_turn();
                            self.ac_state.reset_turn(false);
                            event = Some(if turn_done_clean {
                                "UTTERANCE_EOS".to_string()
                            } else {
                                "UTTERANCE_MAXLEN_STOP".to_string()
                            });
                        }
                        if !pcm_out.is_empty() {
                            audio_pcm_24k = Some(pcm_out);
                        }
                    }
                    P1aListenAction::Backchannel => {
                        live_state = P1aLiveState::Backchannel;
                        event = Some("BACKCHANNEL".to_string());
                        if !self.engine.bc_clips_pcm.is_empty() {
                            let idx = self.bc_clip_cursor % self.engine.bc_clips_pcm.len();
                            self.bc_clip_cursor += 1;
                            let (bc_text, bc_chunks) = &self.engine.bc_clips_pcm[idx];
                            text_delta = bc_text.clone();
                            if let Some((first, rest)) = bc_chunks.split_first() {
                                audio_pcm_24k = Some(first.clone());
                                self.bc_pending_pcm.clear();
                                for c in rest {
                                    self.bc_pending_pcm.push_back(c.clone());
                                }
                            }
                        }
                    }
                    P1aListenAction::Silent => {
                        if let Some(next_bc_pcm) = self.bc_pending_pcm.pop_front() {
                            live_state = P1aLiveState::Backchannel;
                            audio_pcm_24k = Some(next_bc_pcm);
                        } else {
                            live_state = P1aLiveState::Listening;
                        }
                    }
                }
            }
        } else {
            // SPEAKING: buffer user audio in 3-chunk ring buffer & monitor post-projector BargeInGateV2.
            if self.pending_user_audio.len() == 3 {
                self.pending_user_audio.pop_front();
                self.pending_user_ac.pop_front();
                self.pending_user_pcm.pop_front();
            }
            self.pending_user_audio.push_back(cur_proj.clone());
            self.pending_user_ac.push_back(a_feat);
            self.pending_user_pcm.push_back(pcm_cond.clone());

            let e_mean_t = cur_proj.mean_dim(1);
            let e_vec = P1aDuplexEngine::tensor_to_f32_vec(e_mean_t)?;
            let extra: [f32; BARGE_EXTRA_DIM] = [
                ((self.speaking_elapsed_chunks as f32) / 40.0).min(3.0),
                if self.speaking_elapsed_chunks
                    >= self.engine.gates.config.barge_min_speaking_chunks
                {
                    1.0
                } else {
                    0.0
                },
            ];

            let t_g0 = Instant::now();
            let (_b_logits, [_p_cont, p_barge]) =
                self.engine
                    .gates
                    .barge
                    .step(&e_vec, &a_feat, &extra, &mut self.barge_state)?;
            gate_ms = (t_g0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
            p_barge_out = p_barge;

            let echo_chk = self.echo_guard.analyze_near_end_16k(&pcm_cond);
            echo_corr_out = echo_chk.waveform_corr;
            echo_resid_rms_db_out = echo_chk.resid_rms_db;
            let raw_barge_hit = self.barge_sm.should_yield(
                &self.engine.gates.config,
                self.speaking_elapsed_chunks,
                self.ac_state.last_snr_db,
                p_barge,
            );
            let (yield_now, suppressed) =
                self.echo_guard
                    .evaluate_live_barge_in(raw_barge_hit, p_barge, echo_chk);
            echo_suppressed_out = suppressed;

            if yield_now {
                live_state = P1aLiveState::BargeIn;
                event = Some("YIELD_BARGE_IN".to_string());
                flush_playback = true;
                self.codec_stream = self.engine.model.codec.new_stream();
                self.turn_text_ids.clear();
                self.turn_text_emitted_bytes = 0;
                self.current_turn_asst_text.clear();

                if self.engine.speak_mode == SpeakMode::ClauseAudio {
                    let _ = self.clause_state.flush_barge_in();
                }

                // Defer bounded ASR of the interrupted turn so `flush_playback=true` reaches the
                // browser immediately; drop the half-cut assistant turn from `live_text_history`
                // and rebuild a clean compacted KV-cache right away before replaying barge-in audio.
                if let Some((turn_id, pcm_16k)) = self.pending_asr_turn.take() {
                    self.pending_post_turn = Some(PendingPostTurnAsr {
                        turn_id,
                        pcm_16k,
                        asst_text: String::new(),
                        interrupted: true,
                    });
                    needs_post_turn_asr = true;
                }
                self.rebuild_compacted_cache(false)?;

                // Losslessly replay last `barge_replay_chunks` user chunks into KV-cache + ListenGate
                // and seed the next turn's ASR buffer with the interrupting audio.
                let replay_n = self
                    .pending_user_audio
                    .len()
                    .min(self.engine.gates.config.barge_replay_chunks);
                let skip = self.pending_user_audio.len() - replay_n;
                self.listen_state.fill(0.0);
                self.listen_sm.reset_turn();
                self.ac_state.reset_turn(true);
                for (r_emb, r_ac) in self
                    .pending_user_audio
                    .iter()
                    .skip(skip)
                    .zip(self.pending_user_ac.iter().skip(skip))
                {
                    let h_r = self.engine.step_lm_last(r_emb.clone(), &mut self.cache)?;
                    let h_r_vec = P1aDuplexEngine::tensor_to_f32_vec(h_r)?;
                    let _ =
                        self.engine
                            .gates
                            .listen
                            .step(&h_r_vec, r_ac, &mut self.listen_state)?;
                }
                let pcm_skip = self.pending_user_pcm.len().saturating_sub(replay_n);
                self.turn_audio_buf.seed_from_chunks(
                    self.pending_user_pcm
                        .iter()
                        .skip(pcm_skip)
                        .map(Vec::as_slice),
                );

                self.mode = DuplexMode::Listening;
                self.speaking_elapsed_chunks = 0;
                self.completed_turns += 1;
                self.idle_tracker.reset_turn();
                self.idle_pre_roll.clear();
                self.mic_conditioner.reset_turn_keep_noise_floor();
                self.barge_sm.reset();
                self.barge_state.fill(0.0);
                self.pending_user_audio.clear();
                self.pending_user_ac.clear();
                self.pending_user_pcm.clear();
            } else {
                live_state = P1aLiveState::Speaking;
                let mut h_curr = self.h_asst_last.take().ok_or_else(|| {
                    DuplexError::Protocol("missing h_asst_last in Speaking mode".into())
                })?;
                let (reached_end, turn_done_clean, close_with_reopen, mut pcm_out) =
                    if self.engine.speak_mode == SpeakMode::ClauseAudio {
                        let max_frames_left = self
                            .engine
                            .gates
                            .config
                            .max_asst_audio_frames_per_turn
                            .saturating_sub(self.clause_state.turn_audio_frames);
                        let (txt, pcm, _fr_cnt, td, _) = self.engine.advance_clause_audio_chunk(
                            &mut self.cache,
                            &mut h_curr,
                            &mut self.clause_state,
                            &mut self.rng,
                            max_frames_left,
                            self.audio_temperature,
                            None,
                        )?;
                        self.h_asst_last = Some(h_curr);
                        self.speaking_elapsed_chunks += 1;
                        text_delta = txt;
                        let reached = td
                            || (self.clause_state.turn_audio_frames
                                >= self.engine.gates.config.max_asst_audio_frames_per_turn
                                && self.clause_state.queue.queued_samples() == 0);
                        (reached, td, self.clause_state.hit_im_end, pcm)
                    } else {
                        let max_frames_left = self
                            .engine
                            .gates
                            .config
                            .max_asst_audio_frames_per_turn
                            .saturating_sub(self.dec_state.il_turn_frames);
                        let (txt_ids, frames, td, _) = self.engine.advance_speaking_chunk(
                            &mut self.cache,
                            &mut h_curr,
                            &mut self.dec_state,
                            &mut self.rng,
                            max_frames_left,
                            self.audio_temperature,
                            None,
                        )?;
                        self.h_asst_last = Some(h_curr);
                        self.dec_state.il_turn_frames += frames.len();
                        self.speaking_elapsed_chunks += 1;

                        let reached = td
                            || self.dec_state.il_turn_frames
                                >= self.engine.gates.config.max_asst_audio_frames_per_turn;
                        text_delta = self.take_utf8_text_delta(&txt_ids, reached)?;

                        let pcm = if !frames.is_empty() {
                            self.engine.model.codec.decode_stream(
                                &frames,
                                &mut self.codec_stream,
                                false,
                            )?
                        } else {
                            Vec::new()
                        };
                        (reached, td, td, pcm)
                    };

                if !text_delta.is_empty() {
                    self.current_turn_asst_text.push_str(&text_delta);
                }

                if reached_end {
                    if self.engine.speak_mode == SpeakMode::Interleaved {
                        pcm_out.extend(self.engine.model.codec.decode_stream(
                            &[],
                            &mut self.codec_stream,
                            true,
                        )?);
                        self.codec_stream = self.engine.model.codec.new_stream();
                    }
                    let _ = close_with_reopen;
                    if let Some((turn_id, pcm_16k)) = self.pending_asr_turn.take() {
                        self.pending_post_turn = Some(PendingPostTurnAsr {
                            turn_id,
                            pcm_16k,
                            asst_text: std::mem::take(&mut self.current_turn_asst_text),
                            interrupted: false,
                        });
                        needs_post_turn_asr = true;
                    } else {
                        self.current_turn_asst_text.clear();
                        self.rebuild_compacted_cache(true)?;
                    }
                    self.mode = DuplexMode::Listening;
                    self.speaking_elapsed_chunks = 0;
                    self.completed_turns += 1;
                    self.idle_tracker.reset_turn();
                    self.idle_pre_roll.clear();
                    self.mic_conditioner.reset_turn_keep_noise_floor();
                    self.barge_sm.reset();
                    self.barge_state.fill(0.0);
                    self.listen_state.fill(0.0);
                    self.listen_sm.reset_turn();
                    self.pending_user_audio.clear();
                    self.pending_user_ac.clear();
                    self.pending_user_pcm.clear();
                    self.ac_state.reset_turn(false);
                    event = Some(if turn_done_clean {
                        "UTTERANCE_EOS".to_string()
                    } else {
                        "UTTERANCE_MAXLEN_STOP".to_string()
                    });
                }
                if !pcm_out.is_empty() {
                    audio_pcm_24k = Some(pcm_out);
                }
            }
        }

        if let Some(ref pcm_24k) = audio_pcm_24k {
            self.turn_audio_samples_emitted += pcm_24k.len();
        }
        if flush_playback {
            self.echo_guard.reset();
        } else if let Some(ref pcm_24k) = audio_pcm_24k
            && !pcm_24k.is_empty()
        {
            self.echo_guard.push_far_end_24k(pcm_24k);
        } else {
            self.echo_guard
                .push_far_end_silence(AUDIO_IN_SAMPLES_PER_CHUNK);
        }

        let clause_index = self.clause_state.clauses_started;
        let turn_audio_ms =
            ((self.turn_audio_samples_emitted as u64) * 1000) / u64::from(AUDIO_OUT_SAMPLE_RATE);

        self.engine.sync_device()?;
        let latency_ms = (t_chunk0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;

        Ok(LiveP1aChunkOutput {
            chunk_index: c_idx,
            turn_id: self.current_turn_id,
            state: live_state,
            event,
            flush_playback,
            text_delta,
            audio_pcm_24k,
            p_spk: p_spk_out,
            p_bc: p_bc_out,
            p_barge: p_barge_out,
            rms_db,
            snr_db,
            is_speech,
            latency_ms,
            gate_ms,
            ttfa_mixed_ms,
            ttfa_first_audio_ms,
            audio_temperature: self.audio_temperature,
            clause_index,
            turn_audio_ms,
            echo_corr: echo_corr_out,
            echo_resid_rms_db: echo_resid_rms_db_out,
            echo_suppressed: echo_suppressed_out,
            needs_post_turn_asr,
        })
    }
}
