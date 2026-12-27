//! Real-time 160 ms `P1aContinuous` live session (`LiveP1aSession`) split from offline
//! `P1aDuplexEngine` evaluation (`p1a_engine.rs`).
//!
//! Keeps `crates/lfm3-omni` strictly untouched while adding live microphone conditioning,
//! speaker echo guard, idle-lead KV pause/reset, multi-turn compacted text history, and
//! deferred post-turn isolated Chinese ASR.

use std::{collections::VecDeque, time::Instant};

use burn::tensor::{Tensor, TensorData};
use omni_lfm3::{
    audio::AudioFeatureStream, audio_encoder::AudioEncoderStream, codec::CodecStream,
    text::TextCache,
};
use serde::{Deserialize, Serialize};

use crate::{
    clause_audio::SpeakMode,
    error::{DuplexError, Result},
    live_mic::{
        LiveEchoGuard, LiveEchoGuardConfig, LiveIdleLeadAction, LiveIdleLeadTracker,
        LiveMicConditioner, LiveMicConditionerConfig, LiveTextHistory, LiveTurnAudioBuffer,
    },
    p1a_engine::{
        ClauseSpeakState, DuplexMode, InterleavedMode, P1A_QA_SYSTEM_PROMPT, P1aDuplexEngine,
        SpeakingDecodeState, SplitMix64,
    },
    p1a_gate::{
        ACOUSTIC_FEAT_DIM_V2, BARGE_EXTRA_DIM, CausalAcousticStateV2, P1aBargeStateMachine,
        P1aListenAction, P1aListenStateMachine,
    },
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE},
};

/// Absolute level threshold (dBFS) below which a listening chunk with no active speech is
/// treated as pure idle even when WebRTC NS creates large relative SNR spikes (`-82..-66 dBFS`).
pub const LIVE_PURE_IDLE_MAX_RMS_DB: f32 = -48.0;

/// Evaluates whether a live listening chunk should be treated as pure idle for KV pause/reset.
///
/// Treats WebRTC NS comfort noise (`rms_db <= -48.0`, even when `snr_db` spikes) AND low-SNR
/// room noise (`snr_db < 6.0`) as pure idle once no turn speech or backchannel playback is active.
pub fn is_live_pure_idle(
    has_had_speech: bool,
    rms_db: f32,
    snr_db: f32,
    is_speech: bool,
    bc_pending_empty: bool,
) -> bool {
    !has_had_speech
        && (rms_db <= LIVE_PURE_IDLE_MAX_RMS_DB || snr_db < 6.0)
        && !is_speech
        && bc_pending_empty
}

/// Real-time finite-state indicator reported for every 160 ms chunk in `LiveP1aSession`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum P1aLiveState {
    #[default]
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

/// Runtime observability counters maintained by `LiveP1aSession` and surfaced by `/api/health`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveSessionRuntimeStats {
    pub session_state: P1aLiveState,
    pub completed_turns: usize,
    pub echo_suppressed_total: u64,
    pub barge_in_total: u64,
    pub kv_compacted_total: u64,
}

impl LiveSessionRuntimeStats {
    pub fn reset(&mut self) {
        self.session_state = P1aLiveState::Listening;
        self.completed_turns = 0;
        self.echo_suppressed_total = 0;
        self.barge_in_total = 0;
        self.kv_compacted_total = 0;
    }

    pub fn record_chunk_outcome(
        &mut self,
        state: P1aLiveState,
        event: Option<&str>,
        echo_suppressed: bool,
        kv_compacted: bool,
    ) {
        self.session_state = state;
        if echo_suppressed {
            self.echo_suppressed_total += 1;
        }
        if kv_compacted {
            self.kv_compacted_total += 1;
        }
        match event {
            Some("YIELD_BARGE_IN") => {
                self.barge_in_total += 1;
                self.completed_turns += 1;
            }
            Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP") => {
                self.completed_turns += 1;
            }
            _ => {}
        }
    }

    pub fn record_kv_compacted(&mut self) {
        self.kv_compacted_total += 1;
    }
}

/// Isolated post-turn Chinese ASR result for one live user utterance (`serve-p1a` UI).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveUserTranscript {
    pub turn_id: u64,
    pub text: String,
    pub asr_ms: f64,
    pub interrupted: bool,
    pub kv_compacted: bool,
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
    pub kv_compacted: bool,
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
    runtime_stats: LiveSessionRuntimeStats,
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
            runtime_stats: LiveSessionRuntimeStats::default(),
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

    pub fn runtime_stats(&self) -> LiveSessionRuntimeStats {
        self.runtime_stats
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
        self.runtime_stats.reset();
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
    /// (`<= METAL_MAX_PREFILL_TOKENS`-token Metal-safe slices), eliminating multi-turn raw
    /// `<|audio|>` KV bloat and repetition attractors while preserving multi-turn context.
    fn rebuild_compacted_cache(&mut self, reprime_audio_encoder: bool) -> Result<()> {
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
        let _ = self
            .engine
            .prefill_token_ids_chunked(&ids, &mut self.cache)?;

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

        let mut kv_compacted = false;
        if !pending.interrupted {
            self.live_text_history.push_turn(&text, &pending.asst_text);
            self.rebuild_compacted_cache(true)?;
            self.runtime_stats.record_kv_compacted();
            kv_compacted = true;
        }

        Ok(Some(LiveUserTranscript {
            turn_id: pending.turn_id,
            text,
            asr_ms,
            interrupted: pending.interrupted,
            kv_compacted,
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
        let mut kv_compacted = false;
        let gate_ms;
        let mut ttfa_mixed_ms = None;
        let mut ttfa_first_audio_ms = None;

        if self.mode == DuplexMode::Listening {
            let is_pure_idle = is_live_pure_idle(
                self.ac_state.has_had_speech,
                rms_db,
                snr_db,
                is_speech,
                self.bc_pending_pcm.is_empty(),
            );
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
                                kv_compacted = true;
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
                kv_compacted = true;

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
                        kv_compacted = true;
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

        let health_state = match self.mode {
            DuplexMode::Listening if live_state == P1aLiveState::BargeIn => P1aLiveState::Listening,
            _ => live_state,
        };
        self.runtime_stats.record_chunk_outcome(
            health_state,
            event.as_deref(),
            echo_suppressed_out,
            kv_compacted,
        );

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
            kv_compacted,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK;

    #[test]
    fn is_pure_idle_treats_webrtc_ns_silence_floor_with_high_snr_as_idle_and_speech_as_active() {
        // WebRTC NS pulls silence floor down to -82..-66 dBFS where minor noise fluctuations
        // produce high relative SNR (+15..+30 dB). The absolute level guard must classify
        // these chunks as pure idle.
        for &(rms_db, snr_db) in &[(-82.0, 22.0), (-74.0, 18.0), (-66.0, 15.0), (-48.0, 12.0)] {
            assert!(
                is_live_pure_idle(false, rms_db, snr_db, false, true),
                "expected idle at rms={rms_db} dBFS, snr={snr_db} dB"
            );
        }

        // Low-SNR room noise above -48 dBFS without speech is also pure idle.
        assert!(is_live_pure_idle(false, -40.0, 3.5, false, true));

        // Normal human voice above -48 dBFS with strong SNR must never be misclassified as idle.
        assert!(!is_live_pure_idle(false, -30.0, 14.0, false, true));
        assert!(!is_live_pure_idle(false, -24.0, 18.0, true, true));

        // Already-started turn speech or pending backchannel audio must never be idle.
        assert!(!is_live_pure_idle(true, -70.0, 2.0, false, true));
        assert!(!is_live_pure_idle(false, -70.0, 2.0, false, false));
    }

    #[test]
    fn live_echo_guard_wiring_suppresses_loopback_and_passes_real_barge_in() {
        let mut guard = LiveEchoGuard::default();

        // Feed 24 kHz assistant playback into far-end reference buffer.
        let far_24k: Vec<f32> = (0..AUDIO_OUT_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_OUT_SAMPLE_RATE as f32);
                0.35 * (2.0 * std::f32::consts::PI * 320.0 * t).sin()
                    + 0.20 * (2.0 * std::f32::consts::PI * 690.0 * t).sin()
            })
            .collect();
        guard.push_far_end_24k(&far_24k);

        // Construct attenuated, slightly delayed speaker echo at 16 kHz (same frequencies).
        let delay_samples = 48usize;
        let near_echo: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                if i < delay_samples {
                    0.0
                } else {
                    let t = ((i - delay_samples) as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                    0.08 * (2.0 * std::f32::consts::PI * 320.0 * t).sin()
                        + 0.045 * (2.0 * std::f32::consts::PI * 690.0 * t).sin()
                }
            })
            .collect();

        let echo_chk = guard.analyze_near_end_16k(&near_echo);
        let (yield_echo, suppressed_echo) = guard.evaluate_live_barge_in(true, 0.72, echo_chk);
        assert!(
            !yield_echo && suppressed_echo,
            "correlated speaker echo must be suppressed (chk={echo_chk:?})"
        );

        // Now present strong uncorrelated near-end human speech on two consecutive chunks.
        let near_human: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                0.28 * (2.0 * std::f32::consts::PI * 515.0 * t + 0.7).sin()
                    + 0.16 * (2.0 * std::f32::consts::PI * 1180.0 * t).sin()
            })
            .collect();
        let mut yielded = false;
        for _ in 0..3 {
            guard.push_far_end_24k(&far_24k);
            let chk = guard.analyze_near_end_16k(&near_human);
            let (y, _sup) = guard.evaluate_live_barge_in(true, 0.94, chk);
            if y {
                yielded = true;
                break;
            }
        }
        assert!(
            yielded,
            "strong uncorrelated user barge-in must yield cleanly"
        );
    }

    #[test]
    fn live_text_history_compacts_multiturn_context_and_drops_adjacent_duplicates() {
        let mut history = LiveTextHistory::new(3);
        history.push_turn("今天北京天气怎么样？", "今天北京晴转多云，最高二十二度。");
        // Identical adjacent assistant reply should be deduplicated rather than reinforcing loops.
        history.push_turn("今天北京天气怎么样？", "今天北京晴转多云，最高二十二度。");
        assert_eq!(history.turns().len(), 1);

        history.push_turn("明天需要带伞吗？", "明天下午有小雨，建议带一把折叠伞。");
        history.push_turn("那周末呢？", "周末转晴，气温会回升到二十五度。");
        history.push_turn("帮我定个七点闹钟", "好的，已经记下明天早上七点的提醒。");

        // Rolling capacity of 3 drops the oldest turn while preserving exact order.
        let turns = history.turns();
        assert_eq!(turns.len(), 3);
        assert_eq!(turns[0].0, "明天需要带伞吗？");
        assert_eq!(turns[2].0, "帮我定个七点闹钟");
        assert!(turns[2].1.contains("七点"));
    }

    #[test]
    fn live_session_runtime_stats_tracks_turns_barge_ins_echo_suppression_and_compaction() {
        let mut stats = LiveSessionRuntimeStats::default();
        assert_eq!(stats.session_state, P1aLiveState::Listening);
        assert_eq!(stats.completed_turns, 0);

        stats.record_chunk_outcome(P1aLiveState::Speaking, Some("SPEAK_ONSET"), false, false);
        assert_eq!(stats.session_state, P1aLiveState::Speaking);
        assert_eq!(stats.completed_turns, 0);

        stats.record_chunk_outcome(P1aLiveState::Speaking, None, true, false);
        stats.record_chunk_outcome(P1aLiveState::Speaking, None, true, false);
        assert_eq!(stats.echo_suppressed_total, 2);

        stats.record_chunk_outcome(P1aLiveState::Listening, Some("UTTERANCE_EOS"), false, false);
        stats.record_kv_compacted();
        assert_eq!(stats.completed_turns, 1);
        assert_eq!(stats.kv_compacted_total, 1);

        stats.record_chunk_outcome(P1aLiveState::Listening, Some("YIELD_BARGE_IN"), false, true);
        assert_eq!(stats.completed_turns, 2);
        assert_eq!(stats.barge_in_total, 1);
        assert_eq!(stats.kv_compacted_total, 2);

        stats.reset();
        assert_eq!(stats, LiveSessionRuntimeStats::default());
    }
}
