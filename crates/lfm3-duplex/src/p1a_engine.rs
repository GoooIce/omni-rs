//! Real-time `Front model` and `ClauseAudio` speech inference adapter (`P1aDuplexEngine` and
//! `OmniP1aFrontModel`) on frozen `V14c`/`V19` (`ADR-0020`, `ADR-0025 #04`).
//!
//! Responsibilities after `#04` deepening:
//! - Delegates GPU-safe prefill slicing exclusively to `crates/lfm3-omni`
//!   (`TextModel::prefill_embeddings` / `TextModel::forward` / `METAL_SAFE_PREFILL_CHUNK = 24`)
//!   as the single source of truth;
//! - Prompt/audio template construction and `Conversation checkpoint` planning live in
//!   [`crate::p1a_prompt`];
//! - Offline `eval-p1a` episode execution and summary aggregation live in [`crate::p1a_eval`];
//! - Implements the narrowed 11-method [`P1aFrontModel`] domain seam via [`OmniP1aFrontModel`].

use std::{
    collections::{HashSet, VecDeque},
    ops::Deref,
    path::Path,
    sync::{Arc, RwLock, RwLockReadGuard},
    time::Instant,
};

use burn::tensor::{Device, Tensor, TensorData};
use omni_lfm3::{
    PcmMode, Precision, SpeechSynthStream, SynthStreamConfig, WaveformPort,
    audio::AudioFeatureStream,
    audio_encoder::AudioEncoderStream,
    chat::{ChatTemplate, RenderOptions},
    model::OmniModel,
    prepared::PreparedMedia,
    sampling::AudioSampling,
    text::TextCache,
};
use serde_json::{Value, json};

use crate::{
    clause_audio::{
        CLAUSE_AUDIO_SOFT_MAX_TURN_FRAMES, ClauseAudioConfig, ClauseSourceItem,
        DEFAULT_CLAUSE_MAX_CHARS, DEFAULT_FIRST_CLAUSE_MAX_CHARS, DuplexClauseSpeaker,
        DuplexClauseStep, DuplexClauseStepConfig, SpeakMode, apply_cosine_fade_in,
        apply_cosine_fade_out, count_visible_chars, should_cut_clause_with_harness,
        trim_leading_silence, trim_trailing_silence,
    },
    error::{DuplexError, Result},
    eval_io::round3,
    execution_harness::ExecutionHarness,
    live_history::LiveHistoryEntry,
    p1a_gate::{P1aGateConfigV2, P1aGatesV2},
    p1a_prompt::{
        AsrEarlyStopTracker, CheckpointMeta, CheckpointPlan, CommittedHistoryCheckpoint,
        DEFAULT_ASR_MAX_TOKENS, MULTI_TURN_QA_TOOL_CALL_LOGIT_COMPENSATION, P1A_QA_SYSTEM_PROMPT,
        P1aTemplateIds, PrefixCheckpoint, PrefixCheckpointMeta, SplitMix64,
        active_chunk_range_for_pcm, build_history_entry_messages,
        normalize_external_clause_for_tts, normalize_local_clause_for_tts, pad_asr_pcm_to_bucket,
        plan_checkpoint_transition, postprocess_backchannel_pcm_with_harness,
        render_direct_user_text_base_with_chat_template, render_history_base_with_chat_template,
        render_system_prefix_with_chat_template, should_apply_post_qa_tool_boost,
        should_skip_clause_tts,
    },
    p1a_run_spec::{P1aPrecision, P1aRunSpec},
    p1a_stepper::{
        AsrTranscriptionOutput, BackchannelClipRef, CompactedHistoryPayload, EncodedAudioChunk,
        ExternalStreamInput, FrontCheckpointOp, HarnessReloadArtifacts, KvCompactionStats,
        KvRebuildMode, P1aFrontModel, P1aTurnTtfa, SpeakAdvanceRequest, SpeakEndDisposition,
        SpeakEndKvAction, SpeakEndOutcome, SpeakStepResult, SpeakTurnRequest,
        resolve_effective_clause_audio_config,
    },
    protocol::{
        AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_FRAMES_PER_CHUNK,
        AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK, CHUNK_MS,
    },
    runtime::{FrontModelGuard, FrontModelPolicy, validate_front_model_with_policy},
    spoken_surface::trim_filler_tail_pcm_with_harness,
    tool_runtime::{ParsedToolCall, ToolSpec, parse_lfm3_tool_call},
    vocos_sidecar::{FailOpenWaveformAdapter, SubprocessVocosV2Client},
};

pub(crate) enum DuplexWaveformBackend {
    LiquidCodec,
    VocosV2Sidecar(Arc<SubprocessVocosV2Client>),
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
}

#[derive(Default)]
pub(crate) struct ClauseTextGenState {
    pub(crate) text_history: VecDeque<u32>,
    pub(crate) turn_text_tokens: usize,
    pub(crate) hit_im_end: bool,
    pub(crate) suppress_tool_calls: bool,
    pub(crate) post_qa_tool_boost: bool,
}

#[derive(Default)]
pub(crate) struct ClauseSpeakState {
    pub(crate) speaker: DuplexClauseSpeaker,
    pub(crate) text_gen: ClauseTextGenState,
}

impl ClauseSpeakState {
    pub(crate) fn reset(&mut self) {
        self.speaker.reset();
        self.text_gen.text_history.clear();
        self.text_gen.turn_text_tokens = 0;
        self.text_gen.hit_im_end = false;
        self.text_gen.suppress_tool_calls = false;
        self.text_gen.post_qa_tool_boost = false;
    }

    pub(crate) fn flush_barge_in(&mut self) -> usize {
        self.speaker.flush_barge_in()
    }
}

enum ClauseGenOutcome {
    Clause(String),
    ToolCallXml(String),
}

const MAX_TOOL_CALL_XML_TOKENS: usize = 192;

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
    waveform_backend: DuplexWaveformBackend,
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
        Self::load_with_harness_and_vocoder(
            model_dir, gates_path, precision, device, policy, harness, None,
        )
    }

    /// Loads `P1aDuplexEngine` bound to an explicit [`ExecutionHarness`] and optional resident
    /// [`SubprocessVocosV2Client`] waveform sidecar (defaults to native `LiquidCodec` when `None`).
    pub fn load_with_harness_and_vocoder(
        model_dir: &Path,
        gates_path: &Path,
        precision: Precision,
        device: &Device,
        policy: FrontModelPolicy,
        harness: Arc<ExecutionHarness>,
        vocoder_sidecar: Option<Arc<SubprocessVocosV2Client>>,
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
            waveform_backend: match vocoder_sidecar {
                Some(client) => DuplexWaveformBackend::VocosV2Sidecar(client),
                None => DuplexWaveformBackend::LiquidCodec,
            },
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
        let _ = self.prefill_token_ids(prefix_ids, &mut cache)?;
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

    pub fn vocoder_backend_name(&self) -> &'static str {
        match &self.waveform_backend {
            DuplexWaveformBackend::LiquidCodec => "liquid_codec",
            DuplexWaveformBackend::VocosV2Sidecar(_) => "vocos_v2_sidecar",
        }
    }

    pub fn vocoder_degraded(&self) -> bool {
        match &self.waveform_backend {
            DuplexWaveformBackend::LiquidCodec => false,
            DuplexWaveformBackend::VocosV2Sidecar(client) => client.is_degraded(),
        }
    }

    /// Single locality helper routing warmup, `ClauseAudio`, `ExternalStream`, side-chain
    /// backchannels/fillers, and `Interleaved` speech synthesis through the configured
    /// [`WaveformPort`] (with automatic `FailOpenWaveformAdapter` fallback when the Vocos V2
    /// sidecar is enabled).
    pub(crate) fn open_speech_synth(&self, cfg: SynthStreamConfig) -> Result<SpeechSynthStream> {
        let waveform: Box<dyn WaveformPort> = match &self.waveform_backend {
            DuplexWaveformBackend::LiquidCodec => self.model.liquid_codec_waveform()?,
            DuplexWaveformBackend::VocosV2Sidecar(client) => {
                Box::new(FailOpenWaveformAdapter::with_client(
                    client.open_stream(),
                    self.model.liquid_codec_waveform()?,
                    Arc::clone(client),
                ))
            }
        };
        Ok(self.model.speech_synth_stream_with(cfg, waveform)?)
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
        let synth_cfg = SynthStreamConfig {
            sampling: AudioSampling {
                temperature: Some(self.gates.config.audio_temperature),
                top_k: None,
                repetition_penalty: self.gates.config.audio_repetition_penalty,
            },
            repetition_window: self.gates.config.audio_repetition_window,
            seed,
            reveal_order: None,
            pcm_mode: PcmMode::Deferred,
            emit_codes: true,
            ..SynthStreamConfig::default()
        };
        let (mut tts_cache, mut h_last, mut synth, _) =
            self.open_clause_tts_with(phrase, tids, harness, tts_system_snapshot, synth_cfg)?;
        let mut frames: Vec<Vec<u32>> = Vec::new();
        for chunk_start in (0..max_frames).step_by(AUDIO_OUT_FRAMES_PER_CHUNK) {
            let take = (max_frames - chunk_start).min(AUDIO_OUT_FRAMES_PER_CHUNK);
            for _ in 0..take {
                let next_emb = synth.push_hidden(h_last.clone())?;
                h_last = self.step_lm_last(next_emb, &mut tts_cache)?;
            }
            let step = synth.flush(false)?;
            frames.extend(step.codes.into_iter().take(step.content_frames));
            if step.hit_eos {
                break;
            }
        }
        let done = synth.flush(true)?;
        Ok((frames, done.pcm_24k))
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
            .prefill_token_ids(&prompt_ids, &mut temp_cache)?
            .is_none()
        {
            return Ok(None);
        }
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

    /// Advances the language backbone via `omni_lfm3::TextModel::prefill_embeddings`, delegating
    /// GPU-safe prefill slicing (`METAL_SAFE_PREFILL_CHUNK = 24`) solely to `crates/lfm3-omni`.
    pub(crate) fn step_lm_last(
        &self,
        embeds: Tensor<3>,
        cache: &mut TextCache,
    ) -> Result<Tensor<3>> {
        let hidden = self.model.text.prefill_embeddings(embeds, cache)?;
        let [_, n, width] = hidden.dims();
        if n == 1 {
            Ok(hidden)
        } else {
            Ok(hidden.slice([0..1, n - 1..n, 0..width]))
        }
    }

    /// Prefills arbitrary-length prompt embeddings into `cache` through `lfm3-omni`'s built-in
    /// GPU-safe prefill chunking (`TextModel::prefill_embeddings`).
    pub(crate) fn prefill_embeddings(
        &self,
        emb: &Tensor<3>,
        cache: &mut TextCache,
    ) -> Result<Option<Tensor<3>>> {
        if emb.dims()[1] == 0 {
            return Ok(None);
        }
        Ok(Some(self.step_lm_last(emb.clone(), cache)?))
    }

    /// Prefills arbitrary-length token IDs into `cache` through `lfm3-omni`'s built-in
    /// GPU-safe prefill chunking (`TextModel::forward` / `TextModel::prefill_embeddings`).
    pub(crate) fn prefill_token_ids(
        &self,
        ids: &[u32],
        cache: &mut TextCache,
    ) -> Result<Option<Tensor<3>>> {
        if ids.is_empty() {
            return Ok(None);
        }
        let emb = self.model.text.embed_tokens(ids)?;
        Ok(Some(self.step_lm_last(emb, cache)?))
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
        let max_gen_frames = 12usize;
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
        // Stream 20 x 160 ms chunks (> AudioEncoder sliding_window = 32 tokens @ 2 tokens/chunk)
        // so both the len=16 attention tile bucket (ch=#7) and sliding-window retain_last(31)
        // boundary (ch=#16) compile their Metal F16 Conformer PSOs before Cold Turn 1.
        let mut proj_opt = None;
        for _ in 0..20 {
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
        let _ = self.prefill_embeddings(&self.prefill_emb, &mut cache)?;
        let _ = self.step_lm_last(cur_proj, &mut cache)?;
        let mut h = self.step_lm_last(self.speak_open_emb.clone(), &mut cache)?;
        let _ = self.sample_text_token_greedy_rep(
            &h,
            &self.tids.placeholder_ids,
            1.1,
            &VecDeque::new(),
        )?;

        let mut warm_synth = self.open_speech_synth(SynthStreamConfig {
            sampling: AudioSampling {
                temperature: Some(self.gates.config.audio_temperature),
                top_k: None,
                repetition_penalty: self.gates.config.audio_repetition_penalty,
            },
            repetition_window: self.gates.config.audio_repetition_window,
            seed: 20_261_225,
            reveal_order: Some((0..self.tids.num_codebooks).collect()),
            pcm_mode: PcmMode::Streaming,
            emit_codes: false,
            ..SynthStreamConfig::default()
        })?;
        for _ in 0..AUDIO_OUT_FRAMES_PER_CHUNK {
            let next_emb = warm_synth.push_hidden(h.clone())?;
            h = self.step_lm_last(next_emb, &mut cache)?;
        }
        let _ = warm_synth.flush(true)?;
        self.sync_device()
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn advance_speaking_chunk(
        &self,
        cache: &mut TextCache,
        h_last: &mut Tensor<3>,
        st: &mut SpeakingDecodeState,
        synth: &mut SpeechSynthStream,
        max_frames_left: usize,
        measure_ttfa_t0: Option<Instant>,
    ) -> Result<(
        Vec<u32>,
        Vec<Vec<u32>>,
        Vec<f32>,
        usize,
        bool,
        Option<P1aTurnTtfa>,
    )> {
        let text_rep_win = self.gates.config.text_repetition_window.max(1);

        let mut gen_text_ids: Vec<u32> = Vec::new();
        let mut chunk_frames: Vec<Vec<u32>> = Vec::new();
        let mut chunk_pcm: Vec<f32> = Vec::new();
        let mut audio_frame_count = 0usize;
        let mut turn_done = false;
        let mut ttfa_mixed_ms: Option<f64> = None;
        let mut ttfa_first_audio_ms: Option<f64> = None;
        let mut auto_mixed = false;

        let mut steps = 0usize;
        while audio_frame_count < AUDIO_OUT_FRAMES_PER_CHUNK
            && audio_frame_count < max_frames_left
            && steps < 32
        {
            steps += 1;
            let in_audio_slot = st.il_mode == InterleavedMode::Audio
                || (st.il_mode == InterleavedMode::Interleaved && st.il_speaking);
            if in_audio_slot {
                let next_emb = synth.push_hidden(h_last.clone())?;
                let step = synth.flush(false)?;
                *h_last = self.step_lm_last(next_emb, cache)?;
                if !step.pcm_24k.is_empty() {
                    chunk_pcm.extend_from_slice(&step.pcm_24k);
                }
                if step.hit_eos {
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
                        ttfa_first_audio_ms =
                            Some((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                    }
                    audio_frame_count += step.content_frames;
                    chunk_frames.extend(step.codes.into_iter().take(step.content_frames));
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
        Ok((
            gen_text_ids,
            chunk_frames,
            chunk_pcm,
            audio_frame_count,
            turn_done,
            ttfa,
        ))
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

    fn generate_next_clause_text(
        &self,
        cache: &mut TextCache,
        h_last: &mut Tensor<3>,
        queue: &mut crate::clause_audio::ClausePlaybackQueue,
        clauses_started: usize,
        text_gen: &mut ClauseTextGenState,
    ) -> Result<ClauseGenOutcome> {
        let text_rep_win = self.gates.config.text_repetition_window;
        let max_turn_toks = self.clause_audio_cfg.max_turn_text_tokens;
        let is_first = clauses_started == 0;
        let allow_tool_call = self.tools_enabled && !text_gen.suppress_tool_calls;
        let suppress = if allow_tool_call {
            &self.tids.text_only_suppress_ids_with_tools
        } else {
            &self.tids.text_only_suppress_ids
        };
        let mut clause_ids: Vec<u32> = Vec::new();

        while text_gen.turn_text_tokens < max_turn_toks {
            let is_turn_first_token = text_gen.turn_text_tokens == 0 && clauses_started == 0;
            let token_boost =
                if is_turn_first_token && allow_tool_call && text_gen.post_qa_tool_boost {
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
                &text_gen.text_history,
                token_boost,
            )?;
            *h_last = self.step_lm_last(self.model.text.embed_tokens(&[tid])?, cache)?;
            text_gen.turn_text_tokens += 1;

            if allow_tool_call && is_turn_first_token && tid == self.tids.tool_call_start_id {
                let mut xml_ids = vec![tid];
                let empty_hist = VecDeque::new();
                for _ in 0..MAX_TOOL_CALL_XML_TOKENS {
                    let next_tid =
                        self.sample_text_token_greedy_rep(h_last, suppress, 1.0, &empty_hist)?;
                    *h_last =
                        self.step_lm_last(self.model.text.embed_tokens(&[next_tid])?, cache)?;
                    text_gen.turn_text_tokens += 1;
                    if self.tids.eos_token_ids.contains(&next_tid) {
                        text_gen.hit_im_end = true;
                        queue.text_turn_done = true;
                        break;
                    }
                    xml_ids.push(next_tid);
                    if next_tid == self.tids.tool_call_end_id {
                        queue.text_turn_done = true;
                        break;
                    }
                }
                queue.text_turn_done = true;
                let raw_xml = self.model.tokenizer.decode(&xml_ids, false)?;
                return Ok(ClauseGenOutcome::ToolCallXml(raw_xml));
            }

            if self.tids.eos_token_ids.contains(&tid) {
                text_gen.hit_im_end = true;
                queue.text_turn_done = true;
                break;
            }

            text_gen.text_history.push_back(tid);
            while text_gen.text_history.len() > text_rep_win {
                text_gen.text_history.pop_front();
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

        if text_gen.turn_text_tokens >= max_turn_toks {
            queue.text_turn_done = true;
        }
        Ok(ClauseGenOutcome::Clause(
            self.decode_text_ids(&clause_ids)?.trim().to_string(),
        ))
    }

    /// Runs isolated single-turn Chinese ASR directly over pre-encoded audio embeddings
    /// `[1, T, hidden_size]` (zero main KV pollution).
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
            let _ = self.prefill_embeddings(&self.asr_prefix_emb, &mut asr_cache)?;
        }
        let audio_cast = audio_embeds.clone().cast(self.precision.dtype());
        let _ = self.prefill_embeddings(&audio_cast, &mut asr_cache)?;
        let Some(mut h_cur) = self.prefill_embeddings(&self.asr_suffix_emb, &mut asr_cache)? else {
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
    /// Metal AudioEncoder shapes and returns per-stage timing.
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

    fn open_clause_tts(
        &self,
        clause_text: &str,
        synth_cfg: SynthStreamConfig,
    ) -> Result<(TextCache, Tensor<3>, SpeechSynthStream, f64)> {
        self.open_clause_tts_with(
            clause_text,
            &self.tids,
            &self.harness,
            self.tts_system_snapshot.as_ref(),
            synth_cfg,
        )
    }

    fn open_clause_tts_with(
        &self,
        clause_text: &str,
        tids: &P1aTemplateIds,
        harness: &ExecutionHarness,
        tts_system_snapshot: Option<&PrefixCheckpoint>,
        synth_cfg: SynthStreamConfig,
    ) -> Result<(TextCache, Tensor<3>, SpeechSynthStream, f64)> {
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
            .prefill_token_ids(&prefill_ids, &mut tts_cache)?
            .ok_or_else(|| DuplexError::Protocol("empty audio TTS prompt ids".into()))?;
        let synth = self.open_speech_synth(synth_cfg)?;
        let open_ms = open_t0.elapsed().as_secs_f64() * 1000.0;
        Ok((tts_cache, h_last, synth, open_ms))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_clause_audio_chunk(
        &self,
        main_cache: &mut TextCache,
        h_asst_last: &mut Tensor<3>,
        cst: &mut ClauseSpeakState,
        rng: &mut SplitMix64,
        soft_max_turn_frames: usize,
        audio_temperature: f32,
        measure_ttfa_t0: Option<Instant>,
    ) -> Result<DuplexClauseStep> {
        let base_cfg = SynthStreamConfig {
            sampling: AudioSampling {
                temperature: Some(audio_temperature),
                top_k: None,
                repetition_penalty: self.gates.config.audio_repetition_penalty,
            },
            repetition_window: self.gates.config.audio_repetition_window,
            seed: 0,
            reveal_order: None,
            pcm_mode: PcmMode::Streaming,
            emit_codes: false,
            ..SynthStreamConfig::default()
        };
        let step_cfg = DuplexClauseStepConfig {
            clause_cfg: self.clause_audio_cfg,
            soft_max_turn_frames: Some(soft_max_turn_frames),
            pad_underrun_comfort_noise: false,
            measure_ttfa_t0,
        };
        let text_gen = &mut cst.text_gen;
        cst.speaker.advance_chunk(
            step_cfg,
            |queue, clauses_started, _| {
                let clause = match self.generate_next_clause_text(
                    main_cache,
                    h_asst_last,
                    queue,
                    clauses_started,
                    text_gen,
                )? {
                    ClauseGenOutcome::ToolCallXml(raw_xml) => {
                        return Ok(ClauseSourceItem::ToolCallXml(raw_xml));
                    }
                    ClauseGenOutcome::Clause(c) => c,
                };
                if clause.is_empty() {
                    return Ok(if queue.text_turn_done {
                        ClauseSourceItem::NoneAvailable
                    } else {
                        ClauseSourceItem::SkipDisplay(String::new())
                    });
                }
                if should_skip_clause_tts(&clause) {
                    return Ok(ClauseSourceItem::SkipDisplay(clause));
                }
                let tts_text =
                    normalize_local_clause_for_tts(&clause, self.tools_enabled, &self.harness)
                        .into_owned();
                Ok(ClauseSourceItem::Ready {
                    raw_text: clause,
                    tts_text,
                })
            },
            |tts_text| {
                let cfg = SynthStreamConfig {
                    seed: rng.next_u64(),
                    ..base_cfg.clone()
                };
                self.open_clause_tts(tts_text, cfg)
            },
            |emb, cache| self.step_lm_last(emb, cache),
            || self.sync_device(),
        )
    }

    pub(crate) fn advance_external_clause_audio_chunk(
        &self,
        cst: &mut ClauseSpeakState,
        clause_cfg: ClauseAudioConfig,
        rng: &mut SplitMix64,
        audio_temperature: f32,
        measure_ttfa_t0: Option<Instant>,
    ) -> Result<DuplexClauseStep> {
        let base_cfg = SynthStreamConfig {
            sampling: AudioSampling {
                temperature: Some(audio_temperature),
                top_k: None,
                repetition_penalty: self.gates.config.audio_repetition_penalty,
            },
            repetition_window: self.gates.config.audio_repetition_window,
            seed: 0,
            reveal_order: None,
            pcm_mode: PcmMode::Streaming,
            emit_codes: false,
            ..SynthStreamConfig::default()
        };
        let step_cfg = DuplexClauseStepConfig {
            clause_cfg,
            soft_max_turn_frames: None,
            pad_underrun_comfort_noise: true,
            measure_ttfa_t0,
        };
        cst.speaker.advance_chunk(
            step_cfg,
            |queue, clauses_started, _| {
                let Some(clause) = queue.pop_clause_text() else {
                    return Ok(ClauseSourceItem::NoneAvailable);
                };
                if should_skip_clause_tts(&clause) {
                    return Ok(ClauseSourceItem::SkipDisplay(if clauses_started > 0 {
                        clause
                    } else {
                        String::new()
                    }));
                }
                let tts_text = normalize_external_clause_for_tts(&clause, &self.harness);
                Ok(ClauseSourceItem::Ready {
                    raw_text: clause,
                    tts_text,
                })
            },
            |tts_text| {
                let cfg = SynthStreamConfig {
                    seed: rng.next_u64(),
                    ..base_cfg.clone()
                };
                self.open_clause_tts(tts_text, cfg)
            },
            |emb, cache| self.step_lm_last(emb, cache),
            || self.sync_device(),
        )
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveFrontTurnKind {
    Model,
    ExternalStream,
}

/// Production Metal/CPU `OmniModel` adapter implementing the narrowed 11-method
/// [`P1aFrontModel`] seam (`ADR-0025 #04`).
///
/// Relies on `crates/lfm3-omni` as the single source of truth for GPU-safe prefill chunking,
/// preserves 80 ms causal audio encoder priming and zero-control-token `P1aContinuous` listening,
/// keeps active speaking state & KV intact across Soft-Duck, and flushes/cleans atomically on
/// `CommitBargeIn`.
pub struct OmniP1aFrontModel<E: P1aEngineAccess = Arc<RwLock<P1aDuplexEngine>>> {
    engine: E,
    bc_clips: Arc<Vec<(String, Vec<Vec<u32>>)>>,
    bc_clips_pcm: Arc<Vec<(String, Vec<Vec<f32>>)>>,
    cache: TextCache,
    committed_history_checkpoint: Option<CommittedHistoryCheckpoint>,
    feat_stream: AudioFeatureStream,
    enc_stream: AudioEncoderStream,
    interleaved_synth: SpeechSynthStream,
    interleaved_temp: f32,
    streaming_interleaved_pcm: bool,
    turn_text_ids: Vec<u32>,
    turn_text_emitted_bytes: usize,
    active_spoken_text: String,
    last_proj: Tensor<3>,
    turn_audio_embeds: VecDeque<Tensor<3>>,
    stashed_turn_audio_embeds: Option<Vec<Tensor<3>>>,
    h_asst_last: Option<Tensor<3>>,
    dec_state: SpeakingDecodeState,
    clause_state: ClauseSpeakState,
    active_turn_kind: Option<ActiveFrontTurnKind>,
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
            cache,
            enc_stream,
            interleaved_synth,
            interleaved_temp,
            last_proj,
            il_n_text,
            bc_clips,
            bc_clips_pcm,
        ) = {
            let eng = engine.read_guard();
            let hidden_size = eng.model.text.hidden_size();
            let cache = eng.model.new_text_cache();
            let enc_stream = eng.model.audio.new_stream();
            let interleaved_temp = eng.gates.config.audio_temperature;
            let interleaved_synth = eng
                .open_speech_synth(SynthStreamConfig {
                    sampling: AudioSampling {
                        temperature: Some(interleaved_temp),
                        top_k: None,
                        repetition_penalty: eng.gates.config.audio_repetition_penalty,
                    },
                    repetition_window: eng.gates.config.audio_repetition_window,
                    seed,
                    reveal_order: None,
                    pcm_mode: if streaming_interleaved_pcm {
                        PcmMode::Streaming
                    } else {
                        PcmMode::Deferred
                    },
                    emit_codes: !streaming_interleaved_pcm,
                    ..SynthStreamConfig::default()
                })
                .expect("valid default SpeechSynthStream config");
            let last_proj =
                Tensor::<3>::zeros([1, 2, hidden_size], &eng.device).cast(eng.precision.dtype());
            let il_n_text = eng.tids.interleaved_n_text;
            let bc_clips = Arc::clone(&eng.bc_clips);
            let bc_clips_pcm = Arc::clone(&eng.bc_clips_pcm);
            (
                cache,
                enc_stream,
                interleaved_synth,
                interleaved_temp,
                last_proj,
                il_n_text,
                bc_clips,
                bc_clips_pcm,
            )
        };
        Self {
            engine,
            bc_clips,
            bc_clips_pcm,
            cache,
            committed_history_checkpoint: None,
            feat_stream: AudioFeatureStream::new(),
            enc_stream,
            interleaved_synth,
            interleaved_temp,
            streaming_interleaved_pcm,
            turn_text_ids: Vec::new(),
            turn_text_emitted_bytes: 0,
            active_spoken_text: String::new(),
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
            },
            clause_state: ClauseSpeakState::default(),
            active_turn_kind: None,
            last_compacted_ended_with_qa: false,
            rng: SplitMix64::new(seed),
        }
    }

    fn reset_interleaved_synth(&mut self, audio_temperature: Option<f32>) -> Result<()> {
        let (rep_pen, rep_win) = {
            let eng = self.engine.read_guard();
            (
                eng.gates.config.audio_repetition_penalty,
                eng.gates.config.audio_repetition_window,
            )
        };
        let temp = audio_temperature.unwrap_or(self.interleaved_temp);
        let seed = self.rng.next_u64();
        self.interleaved_temp = temp;
        self.interleaved_synth.reset(Some(SynthStreamConfig {
            sampling: AudioSampling {
                temperature: Some(temp),
                top_k: None,
                repetition_penalty: rep_pen,
            },
            repetition_window: rep_win,
            seed,
            reveal_order: None,
            pcm_mode: if self.streaming_interleaved_pcm {
                PcmMode::Streaming
            } else {
                PcmMode::Deferred
            },
            emit_codes: !self.streaming_interleaved_pcm,
            ..SynthStreamConfig::default()
        }))?;
        Ok(())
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

    fn clear_speaking_state_internal(&mut self) {
        self.h_asst_last = None;
        self.active_turn_kind = None;
        let _ = self.interleaved_synth.reset(None);
        self.turn_text_ids.clear();
        self.turn_text_emitted_bytes = 0;
    }

    fn apply_history_base_checkpoint_for_mode(
        &mut self,
        full_ids: &[u32],
        payload: &CompactedHistoryPayload,
        update_committed: bool,
        use_tools_prefix: bool,
    ) -> Result<(KvRebuildMode, usize, f64, f64, f64)> {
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

        let (rebuild_mode, prefill_tokens, need_new_snapshot, restore_ms, prefill_ms) = match plan {
            CheckpointPlan::RestoreCommitted => {
                let ckpt = self
                    .committed_history_checkpoint
                    .as_ref()
                    .expect("RestoreCommitted requires committed checkpoint");
                let t_restore = Instant::now();
                self.cache.restore_from(&ckpt.snapshot)?;
                let restore_ms = round3(t_restore.elapsed().as_secs_f64() * 1000.0);
                (
                    KvRebuildMode::CheckpointRestore,
                    0usize,
                    false,
                    restore_ms,
                    0.0,
                )
            }
            CheckpointPlan::IncrementalFromCommitted { delta_start } => {
                let ckpt = self
                    .committed_history_checkpoint
                    .as_ref()
                    .expect("IncrementalFromCommitted requires committed checkpoint");
                let t_restore = Instant::now();
                self.cache.restore_from(&ckpt.snapshot)?;
                let restore_ms = round3(t_restore.elapsed().as_secs_f64() * 1000.0);
                let delta = &full_ids[delta_start..];
                let t_prefill = Instant::now();
                if !delta.is_empty() {
                    let _ = eng.prefill_token_ids(delta, &mut self.cache)?;
                }
                let prefill_ms = round3(t_prefill.elapsed().as_secs_f64() * 1000.0);
                (
                    KvRebuildMode::Incremental,
                    delta.len(),
                    true,
                    restore_ms,
                    prefill_ms,
                )
            }
            CheckpointPlan::RebuildFromPrefix { body_start } => {
                let prefix = prefix_ckpt.expect("RebuildFromPrefix requires prefix checkpoint");
                let t_restore = Instant::now();
                self.cache.restore_from(&prefix.snapshot)?;
                let restore_ms = round3(t_restore.elapsed().as_secs_f64() * 1000.0);
                let body = &full_ids[body_start..];
                let t_prefill = Instant::now();
                if !body.is_empty() {
                    let _ = eng.prefill_token_ids(body, &mut self.cache)?;
                }
                let prefill_ms = round3(t_prefill.elapsed().as_secs_f64() * 1000.0);
                let mode = if body.is_empty() {
                    KvRebuildMode::CheckpointRestore
                } else {
                    KvRebuildMode::PrefixRebuild
                };
                (mode, body.len(), true, restore_ms, prefill_ms)
            }
            CheckpointPlan::FullFromScratch => {
                self.cache = eng.model.new_text_cache();
                let t_prefill = Instant::now();
                if !full_ids.is_empty() {
                    let _ = eng.prefill_token_ids(full_ids, &mut self.cache)?;
                }
                let prefill_ms = round3(t_prefill.elapsed().as_secs_f64() * 1000.0);
                (KvRebuildMode::Full, full_ids.len(), true, 0.0, prefill_ms)
            }
        };

        let snapshot_ms = if update_committed && need_new_snapshot {
            let t_snap = Instant::now();
            if let Ok(snapshot) = self.cache.snapshot() {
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
            round3(t_snap.elapsed().as_secs_f64() * 1000.0)
        } else {
            0.0
        };

        Ok((
            rebuild_mode,
            prefill_tokens,
            restore_ms,
            prefill_ms,
            snapshot_ms,
        ))
    }

    fn apply_history_base_checkpoint(
        &mut self,
        full_ids: &[u32],
        payload: &CompactedHistoryPayload,
        update_committed: bool,
    ) -> Result<(KvRebuildMode, usize, f64, f64, f64)> {
        let use_tools_prefix = self.engine.read_guard().tools_enabled;
        self.apply_history_base_checkpoint_for_mode(
            full_ids,
            payload,
            update_committed,
            use_tools_prefix,
        )
    }

    fn restore_active_prefix_for_listening(
        &mut self,
        reset_committed: bool,
    ) -> Result<KvCompactionStats> {
        let t0 = Instant::now();
        let eng = self.engine.read_guard();
        if let Some(prefix) = eng.active_prefix_checkpoint() {
            let t_restore = Instant::now();
            self.cache.restore_from(&prefix.snapshot)?;
            let restore_ms = round3(t_restore.elapsed().as_secs_f64() * 1000.0);
            let snapshot_ms = if reset_committed {
                let t_snap = Instant::now();
                if let Ok(snapshot) = self.cache.snapshot() {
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
                round3(t_snap.elapsed().as_secs_f64() * 1000.0)
            } else {
                0.0
            };
            let t_prefill = Instant::now();
            let _ = eng.prefill_embeddings(&eng.reopen_user_after_nl_emb, &mut self.cache)?;
            let prefill_ms = round3(t_prefill.elapsed().as_secs_f64() * 1000.0);
            Ok(KvCompactionStats {
                rebuild_mode: KvRebuildMode::CheckpointRestore,
                prefill_tokens: eng.tids.reopen_user_after_nl_ids.len(),
                rebuild_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
                restore_ms: Some(restore_ms),
                prefill_ms: Some(prefill_ms),
                snapshot_ms: Some(snapshot_ms),
                reprime_ms: Some(0.0),
            })
        } else {
            if reset_committed {
                self.committed_history_checkpoint = None;
            }
            self.cache = eng.model.new_text_cache();
            let t_prefill = Instant::now();
            let _ = eng.prefill_embeddings(&eng.prefill_emb, &mut self.cache)?;
            let prefill_ms = round3(t_prefill.elapsed().as_secs_f64() * 1000.0);
            Ok(KvCompactionStats {
                rebuild_mode: KvRebuildMode::Full,
                prefill_tokens: eng.prefill_emb.dims()[1],
                rebuild_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
                restore_ms: Some(0.0),
                prefill_ms: Some(prefill_ms),
                snapshot_ms: Some(0.0),
                reprime_ms: Some(0.0),
            })
        }
    }

    fn rebuild_compacted_cache_internal(
        &mut self,
        payload: &CompactedHistoryPayload,
        reprime_audio_encoder: bool,
    ) -> Result<KvCompactionStats> {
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
        let (rebuild_mode, base_prefill_tokens, restore_ms, base_prefill_ms, snapshot_ms) = self
            .apply_history_base_checkpoint_for_mode(&full_ids, payload, true, use_tools_prefix)?;
        let reopen_prefill_ms = {
            let eng = self.engine.read_guard();
            let reopen_emb = if use_trailing_tools {
                eng.trailing_tools_reopen_emb
                    .as_ref()
                    .unwrap_or(&eng.reopen_user_after_nl_emb)
            } else {
                &eng.reopen_user_after_nl_emb
            };
            let t_reopen = Instant::now();
            let _ = eng.prefill_embeddings(reopen_emb, &mut self.cache)?;
            round3(t_reopen.elapsed().as_secs_f64() * 1000.0)
        };
        self.last_compacted_ended_with_qa = post_qa_boost;
        let rebuild_ms = round3(t0.elapsed().as_secs_f64() * 1000.0);

        let reprime_ms = if reprime_audio_encoder {
            let t_reprime = Instant::now();
            self.prime_audio_encoder_80ms()?;
            self.turn_audio_embeds.clear();
            round3(t_reprime.elapsed().as_secs_f64() * 1000.0)
        } else {
            0.0
        };
        let stats = KvCompactionStats {
            rebuild_mode,
            prefill_tokens: base_prefill_tokens + reopen_len,
            rebuild_ms,
            restore_ms: Some(restore_ms),
            prefill_ms: Some(round3(base_prefill_ms + reopen_prefill_ms)),
            snapshot_ms: Some(snapshot_ms),
            reprime_ms: Some(reprime_ms),
        };
        Ok(stats)
    }

    fn init_speaking_turn_state(
        &mut self,
        il_n_text: usize,
        h_open: Tensor<3>,
        suppress_tool_calls: bool,
        post_qa_tool_boost: bool,
    ) {
        self.turn_text_ids.clear();
        self.turn_text_emitted_bytes = 0;
        self.active_spoken_text.clear();
        self.dec_state = SpeakingDecodeState {
            il_mode: InterleavedMode::Text,
            il_speaking: false,
            il_text_done: false,
            il_slots_left: il_n_text,
            il_turn_frames: 0,
            text_history: VecDeque::new(),
        };
        self.clause_state.reset();
        self.clause_state.text_gen.suppress_tool_calls = suppress_tool_calls;
        self.clause_state.text_gen.post_qa_tool_boost = post_qa_tool_boost;
        self.active_turn_kind = Some(ActiveFrontTurnKind::Model);
        self.h_asst_last = Some(h_open);
    }
}

impl<E: P1aEngineAccess> P1aFrontModel for OmniP1aFrontModel<E> {
    type AudioEmbed = Tensor<3>;

    fn sync_device(&self) -> Result<()> {
        self.engine.read_guard().sync_device()
    }

    fn encode_audio_chunk(
        &mut self,
        pcm_16k: &[f32],
        is_last: bool,
        include_barge_mean: bool,
    ) -> Result<EncodedAudioChunk<Tensor<3>>> {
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
        let mean_f32 = if include_barge_mean {
            Some(P1aDuplexEngine::tensor_to_f32_vec(
                cur_proj.clone().mean_dim(1),
            )?)
        } else {
            None
        };
        Ok(EncodedAudioChunk {
            embed: cur_proj,
            mean_f32,
        })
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

    fn apply_checkpoint(&mut self, op: FrontCheckpointOp<'_>) -> Result<Option<KvCompactionStats>> {
        match op {
            FrontCheckpointOp::ResetSession {
                seed,
                audio_temperature,
            } => {
                self.rng = SplitMix64::new(seed);
                let _ = self.restore_active_prefix_for_listening(true)?;
                self.prime_audio_encoder_80ms()?;

                let eng = self.engine.read_guard();
                let hidden_size = eng.model.text.hidden_size();
                self.last_proj = Tensor::<3>::zeros([1, 2, hidden_size], &eng.device)
                    .cast(eng.precision.dtype());
                let il_n_text = eng.tids.interleaved_n_text;
                let rep_pen = eng.gates.config.audio_repetition_penalty;
                let rep_win = eng.gates.config.audio_repetition_window;
                drop(eng);
                self.interleaved_temp = audio_temperature;
                self.interleaved_synth.reset(Some(SynthStreamConfig {
                    sampling: AudioSampling {
                        temperature: Some(audio_temperature),
                        top_k: None,
                        repetition_penalty: rep_pen,
                    },
                    repetition_window: rep_win,
                    seed: self.rng.next_u64(),
                    reveal_order: None,
                    pcm_mode: if self.streaming_interleaved_pcm {
                        PcmMode::Streaming
                    } else {
                        PcmMode::Deferred
                    },
                    emit_codes: !self.streaming_interleaved_pcm,
                    ..SynthStreamConfig::default()
                }))?;
                self.turn_text_ids.clear();
                self.turn_text_emitted_bytes = 0;
                self.active_spoken_text.clear();
                self.turn_audio_embeds.clear();
                self.stashed_turn_audio_embeds = None;
                self.h_asst_last = None;
                self.dec_state = SpeakingDecodeState {
                    il_mode: InterleavedMode::Text,
                    il_speaking: false,
                    il_text_done: false,
                    il_slots_left: il_n_text,
                    il_turn_frames: 0,
                    text_history: VecDeque::new(),
                };
                self.clause_state.reset();
                self.active_turn_kind = None;
                self.last_compacted_ended_with_qa = false;
                Ok(None)
            }
            FrontCheckpointOp::ResetPrefill => {
                let stats = self.restore_active_prefix_for_listening(false)?;
                self.turn_audio_embeds.clear();
                self.last_compacted_ended_with_qa = false;
                Ok(Some(stats))
            }
            FrontCheckpointOp::Compact {
                payload,
                reprime_audio_encoder,
            } => self
                .rebuild_compacted_cache_internal(payload, reprime_audio_encoder)
                .map(Some),
            FrontCheckpointOp::StashPreSpeakAudio => {
                if !self.turn_audio_embeds.is_empty() {
                    self.stashed_turn_audio_embeds =
                        Some(self.turn_audio_embeds.drain(..).collect());
                }
                Ok(None)
            }
        }
    }

    fn begin_speak(&mut self, request: SpeakTurnRequest<'_>) -> Result<Option<KvCompactionStats>> {
        match request {
            SpeakTurnRequest::Model { .. } => {
                self.reset_interleaved_synth(None)?;
                let (il_n_text, post_qa_boost, h_open) = {
                    let eng = self.engine.read_guard();
                    if !self.turn_audio_embeds.is_empty() {
                        self.stashed_turn_audio_embeds =
                            Some(self.turn_audio_embeds.drain(..).collect());
                    }
                    let post_qa_boost = eng.tools_enabled
                        && eng.legacy_post_qa_tool_boost
                        && self.last_compacted_ended_with_qa;
                    let h_open = eng.step_lm_last(eng.speak_open_emb.clone(), &mut self.cache)?;
                    (eng.tids.interleaved_n_text, post_qa_boost, h_open)
                };
                self.init_speaking_turn_state(il_n_text, h_open, false, post_qa_boost);
                Ok(None)
            }
            SpeakTurnRequest::ToolResponse { payload, .. } => {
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

                let (rebuild_mode, base_prefill_tokens, restore_ms, base_prefill_ms, snapshot_ms) =
                    self.apply_history_base_checkpoint(&full_ids, payload, true)?;
                let (il_n_text, h_open, open_prefill_ms) = {
                    let eng = self.engine.read_guard();
                    let t_open = Instant::now();
                    let h_open = eng
                        .prefill_embeddings(&eng.open_assistant_after_nl_emb, &mut self.cache)?
                        .ok_or_else(|| {
                            DuplexError::Protocol("empty tool-response open embeddings".into())
                        })?;
                    (
                        eng.tids.interleaved_n_text,
                        h_open,
                        round3(t_open.elapsed().as_secs_f64() * 1000.0),
                    )
                };
                self.reset_interleaved_synth(None)?;
                self.init_speaking_turn_state(il_n_text, h_open, true, false);
                Ok(Some(KvCompactionStats {
                    rebuild_mode,
                    prefill_tokens: base_prefill_tokens + open_len,
                    rebuild_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
                    restore_ms: Some(restore_ms),
                    prefill_ms: Some(round3(base_prefill_ms + open_prefill_ms)),
                    snapshot_ms: Some(snapshot_ms),
                    reprime_ms: Some(0.0),
                }))
            }
            SpeakTurnRequest::DirectText {
                payload, user_text, ..
            } => {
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

                let (rebuild_mode, base_prefill_tokens, restore_ms, base_prefill_ms) =
                    if let Some(ref ckpt) = self.committed_history_checkpoint
                        && !ckpt.meta.tools_enabled
                        && ckpt.meta.prefix_revision == eng.prefix_revision
                        && full_ids.starts_with(&ckpt.meta.token_ids)
                    {
                        let t_restore = Instant::now();
                        self.cache.restore_from(&ckpt.snapshot)?;
                        let restore_ms = round3(t_restore.elapsed().as_secs_f64() * 1000.0);
                        let delta = &full_ids[ckpt.meta.token_ids.len()..];
                        let t_prefill = Instant::now();
                        if !delta.is_empty() {
                            let _ = eng.prefill_token_ids(delta, &mut self.cache)?;
                        }
                        let prefill_ms = round3(t_prefill.elapsed().as_secs_f64() * 1000.0);
                        (
                            KvRebuildMode::Incremental,
                            delta.len(),
                            restore_ms,
                            prefill_ms,
                        )
                    } else if let Some(ref prefix) = eng.prefix_checkpoint_no_tools
                        && full_ids.starts_with(&prefix.meta.token_ids)
                    {
                        let t_restore = Instant::now();
                        self.cache.restore_from(&prefix.snapshot)?;
                        let restore_ms = round3(t_restore.elapsed().as_secs_f64() * 1000.0);
                        let body = &full_ids[prefix.meta.token_ids.len()..];
                        let t_prefill = Instant::now();
                        if !body.is_empty() {
                            let _ = eng.prefill_token_ids(body, &mut self.cache)?;
                        }
                        let prefill_ms = round3(t_prefill.elapsed().as_secs_f64() * 1000.0);
                        (
                            KvRebuildMode::PrefixRebuild,
                            body.len(),
                            restore_ms,
                            prefill_ms,
                        )
                    } else {
                        self.cache = eng.model.new_text_cache();
                        let t_prefill = Instant::now();
                        let _ = eng.prefill_token_ids(&full_ids, &mut self.cache)?;
                        let prefill_ms = round3(t_prefill.elapsed().as_secs_f64() * 1000.0);
                        (KvRebuildMode::Full, full_ids.len(), 0.0, prefill_ms)
                    };

                let t_open = Instant::now();
                let h_open = eng
                    .prefill_embeddings(&eng.open_assistant_after_nl_emb, &mut self.cache)?
                    .ok_or_else(|| {
                        DuplexError::Protocol("empty direct-speak open embeddings".into())
                    })?;
                let open_prefill_ms = round3(t_open.elapsed().as_secs_f64() * 1000.0);
                let il_n_text = eng.tids.interleaved_n_text;
                let open_len = eng.tids.open_assistant_after_nl_ids.len();
                drop(eng);

                self.reset_interleaved_synth(None)?;
                self.init_speaking_turn_state(il_n_text, h_open, true, false);
                Ok(Some(KvCompactionStats {
                    rebuild_mode,
                    prefill_tokens: base_prefill_tokens + open_len,
                    rebuild_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
                    restore_ms: Some(restore_ms),
                    prefill_ms: Some(round3(base_prefill_ms + open_prefill_ms)),
                    snapshot_ms: Some(0.0),
                    reprime_ms: Some(0.0),
                }))
            }
            SpeakTurnRequest::ExternalStream { initial_clause, .. } => {
                self.interleaved_synth.reset(None)?;
                self.turn_text_ids.clear();
                self.turn_text_emitted_bytes = 0;
                self.active_spoken_text.clear();
                self.h_asst_last = None;
                self.clause_state.reset();
                self.active_turn_kind = Some(ActiveFrontTurnKind::ExternalStream);
                if let Some(clause) = initial_clause.map(str::trim).filter(|c| !c.is_empty()) {
                    self.clause_state
                        .speaker
                        .queue
                        .push_clause_text(clause.to_string());
                }
                Ok(None)
            }
        }
    }

    fn feed_external_stream(&mut self, input: ExternalStreamInput<'_>) -> Result<bool> {
        if self.active_turn_kind != Some(ActiveFrontTurnKind::ExternalStream) {
            return Ok(false);
        }
        match input {
            ExternalStreamInput::Clause(clause_text) => {
                if self.clause_state.speaker.queue.text_turn_done {
                    return Ok(false);
                }
                let trimmed = clause_text.trim();
                if trimmed.is_empty() {
                    return Ok(false);
                }
                self.clause_state
                    .speaker
                    .queue
                    .push_clause_text(trimmed.to_string());
                Ok(true)
            }
            ExternalStreamInput::Finish => {
                self.clause_state.speaker.queue.text_turn_done = true;
                Ok(true)
            }
        }
    }

    fn advance_speak_chunk(&mut self, request: SpeakAdvanceRequest) -> Result<SpeakStepResult> {
        // Explicit Soft-Duck invariant: `SoftDuckState::Ducked` and `SoftDuckState::Resuming`
        // MUST keep active speaking state, clause queue, and main KV-cache completely intact.
        let _soft_duck = request.soft_duck;

        if self.active_turn_kind == Some(ActiveFrontTurnKind::ExternalStream) {
            let eng = self.engine.read_guard();
            let step = eng.advance_external_clause_audio_chunk(
                &mut self.clause_state,
                request.clause_cfg,
                &mut self.rng,
                request.audio_temperature,
                request.measure_ttfa_t0,
            )?;
            if !step.text.is_empty() {
                self.active_spoken_text.push_str(&step.text);
            }
            return Ok(SpeakStepResult {
                text: step.text,
                pcm_24k: (!step.pcm_24k.is_empty()).then_some(step.pcm_24k),
                audio_frames: Vec::new(),
                audio_frame_count: step.frames_this_chunk,
                turn_audio_frames: self.clause_state.speaker.turn_audio_frames,
                turn_done: step.turn_done,
                hit_max_frames: step.hit_max_frames,
                close_with_reopen: false,
                ttfa: step.ttfa,
                tool_call_xml: None,
                completed_clauses: step.completed_clauses,
                is_clause_audio_chunk: true,
                clause_index: self.clause_state.speaker.clauses_started,
            });
        }

        let eng = self.engine.read_guard();
        match request.speak_mode {
            SpeakMode::ClauseAudio => {
                let h_ref = self.h_asst_last.as_mut().ok_or_else(|| {
                    DuplexError::Protocol(
                        "missing h_asst_last in OmniP1aFrontModel Speaking mode".into(),
                    )
                })?;
                // Local 2B `ClauseAudio` uses a generous sentence-end soft turn cap (`600` frames
                // = 48.0 s) rather than the legacy 220-frame `Interleaved` hard cutoff.
                let soft_max_turn_frames = CLAUSE_AUDIO_SOFT_MAX_TURN_FRAMES;
                let step = eng.advance_clause_audio_chunk(
                    &mut self.cache,
                    h_ref,
                    &mut self.clause_state,
                    &mut self.rng,
                    soft_max_turn_frames,
                    request.audio_temperature,
                    request.measure_ttfa_t0,
                )?;
                if !step.text.is_empty() {
                    self.active_spoken_text.push_str(&step.text);
                }
                Ok(SpeakStepResult {
                    text: step.text,
                    pcm_24k: (!step.pcm_24k.is_empty()).then_some(step.pcm_24k),
                    audio_frames: Vec::new(),
                    audio_frame_count: step.frames_this_chunk,
                    turn_audio_frames: self.clause_state.speaker.turn_audio_frames,
                    turn_done: step.turn_done,
                    hit_max_frames: step.hit_max_frames,
                    close_with_reopen: self.clause_state.text_gen.hit_im_end,
                    ttfa: step.ttfa,
                    tool_call_xml: step.tool_call_xml,
                    completed_clauses: step.completed_clauses,
                    is_clause_audio_chunk: true,
                    clause_index: self.clause_state.speaker.clauses_started,
                })
            }
            SpeakMode::Interleaved => {
                if self.dec_state.il_turn_frames == 0
                    && (self.interleaved_temp - request.audio_temperature).abs() > 1e-6
                {
                    drop(eng);
                    self.reset_interleaved_synth(Some(request.audio_temperature))?;
                } else {
                    drop(eng);
                }
                let eng = self.engine.read_guard();
                let h_ref = self.h_asst_last.as_mut().ok_or_else(|| {
                    DuplexError::Protocol(
                        "missing h_asst_last in OmniP1aFrontModel Speaking mode".into(),
                    )
                })?;
                let max_frames_left = request
                    .max_asst_audio_frames_per_turn
                    .saturating_sub(self.dec_state.il_turn_frames);
                let (txt_ids, frames, mut pcm, fr_cnt, td, ttfa_opt) = eng.advance_speaking_chunk(
                    &mut self.cache,
                    h_ref,
                    &mut self.dec_state,
                    &mut self.interleaved_synth,
                    max_frames_left,
                    request.measure_ttfa_t0,
                )?;
                self.dec_state.il_turn_frames += fr_cnt;
                let hit_max_frames =
                    self.dec_state.il_turn_frames >= request.max_asst_audio_frames_per_turn;
                let reached = td || hit_max_frames;

                let (txt, pcm_24k) = if self.streaming_interleaved_pcm {
                    if reached {
                        let tail = self.interleaved_synth.flush(true)?;
                        if !tail.pcm_24k.is_empty() {
                            pcm.extend_from_slice(&tail.pcm_24k);
                        }
                        self.interleaved_synth.reset(None)?;
                    }
                    drop(eng);
                    let delta = self.take_utf8_text_delta(&txt_ids, reached)?;
                    (delta, (!pcm.is_empty()).then_some(pcm))
                } else {
                    if reached {
                        self.interleaved_synth.reset(None)?;
                    }
                    (eng.decode_text_ids(&txt_ids)?, None)
                };
                if !txt.is_empty() {
                    self.active_spoken_text.push_str(&txt);
                }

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
                    clause_index: self.clause_state.speaker.clauses_started,
                })
            }
        }
    }

    fn finish_speak(&mut self, disposition: SpeakEndDisposition<'_>) -> Result<SpeakEndOutcome> {
        let was_external = self.active_turn_kind == Some(ActiveFrontTurnKind::ExternalStream);
        let spoken_prefix = std::mem::take(&mut self.active_spoken_text);
        match disposition {
            SpeakEndDisposition::NaturalEnd { kv_action } => {
                let kv_compaction = match kv_action {
                    SpeakEndKvAction::CloseSpeakingTurn { close_with_reopen } => {
                        if !was_external {
                            let eng = self.engine.read_guard();
                            let reopen = if close_with_reopen {
                                &eng.reopen_after_im_end_emb
                            } else {
                                &eng.close_and_reopen_user_emb
                            };
                            let _ = eng.prefill_embeddings(reopen, &mut self.cache)?;
                        }
                        self.clear_speaking_state_internal();
                        None
                    }
                    SpeakEndKvAction::ReopenListening => {
                        if !was_external {
                            let eng = self.engine.read_guard();
                            let _ = eng.prefill_embeddings(
                                &eng.close_and_reopen_user_emb,
                                &mut self.cache,
                            )?;
                        }
                        self.clear_speaking_state_internal();
                        None
                    }
                    SpeakEndKvAction::DeferCompaction => {
                        self.clear_speaking_state_internal();
                        None
                    }
                    SpeakEndKvAction::CompactNow {
                        payload,
                        reprime_audio_encoder,
                    } => {
                        self.clear_speaking_state_internal();
                        Some(self.rebuild_compacted_cache_internal(payload, reprime_audio_encoder)?)
                    }
                };
                Ok(SpeakEndOutcome {
                    flushed_samples: 0,
                    spoken_prefix,
                    kv_compaction,
                })
            }
            SpeakEndDisposition::CommitBargeIn {
                speak_mode,
                kv_action,
            } => {
                let flushed_samples = if was_external || speak_mode == SpeakMode::ClauseAudio {
                    self.clause_state.flush_barge_in()
                } else {
                    0
                };
                self.clear_speaking_state_internal();
                self.turn_audio_embeds.clear();

                let kv_compaction = match kv_action {
                    SpeakEndKvAction::ReopenListening => {
                        if !was_external {
                            let eng = self.engine.read_guard();
                            if speak_mode == SpeakMode::ClauseAudio {
                                let close_emb = if self.clause_state.text_gen.hit_im_end {
                                    &eng.reopen_after_im_end_emb
                                } else {
                                    &eng.close_and_reopen_user_emb
                                };
                                let _ = eng.prefill_embeddings(close_emb, &mut self.cache)?;
                            } else {
                                if !self.dec_state.il_text_done {
                                    let _ =
                                        eng.prefill_embeddings(&eng.text_end_emb, &mut self.cache)?;
                                }
                                let _ = eng.prefill_embeddings(
                                    &eng.close_and_reopen_user_emb,
                                    &mut self.cache,
                                )?;
                            }
                        }
                        None
                    }
                    SpeakEndKvAction::CloseSpeakingTurn { close_with_reopen } => {
                        if !was_external {
                            let eng = self.engine.read_guard();
                            let reopen = if close_with_reopen {
                                &eng.reopen_after_im_end_emb
                            } else {
                                &eng.close_and_reopen_user_emb
                            };
                            let _ = eng.prefill_embeddings(reopen, &mut self.cache)?;
                        }
                        None
                    }
                    SpeakEndKvAction::DeferCompaction => None,
                    SpeakEndKvAction::CompactNow {
                        payload,
                        reprime_audio_encoder,
                    } => {
                        Some(self.rebuild_compacted_cache_internal(payload, reprime_audio_encoder)?)
                    }
                };

                Ok(SpeakEndOutcome {
                    flushed_samples,
                    spoken_prefix,
                    kv_compaction,
                })
            }
        }
    }

    fn next_backchannel_clip(
        &self,
        cursor: usize,
        _speak_mode: SpeakMode,
    ) -> Option<BackchannelClipRef<'_>> {
        if self.bc_clips.is_empty() {
            return None;
        }
        let idx = cursor % self.bc_clips.len();
        let (text, frames) = &self.bc_clips[idx];
        let pcm_chunks = self
            .bc_clips_pcm
            .get(idx)
            .map(|(_, chunks)| chunks.as_slice())
            .unwrap_or(&[]);
        Some(BackchannelClipRef {
            text,
            pcm_chunks,
            frames,
        })
    }

    fn transcribe_user_turn(
        &mut self,
        pcm_16k: &[f32],
        max_tokens: usize,
    ) -> Result<AsrTranscriptionOutput> {
        let eng = self.engine.read_guard();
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
        let _ = self.restore_active_prefix_for_listening(true)?;
        Ok(artifacts)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use burn::tensor::Device;
    use omni_lfm3::Precision;

    #[test]
    fn p1a_engine_has_zero_manual_prefill_chunk_cap_or_gate_wrapper_residue() {
        let src = include_str!("p1a_engine.rs");
        let banned_cap = concat!("METAL_MAX_", "PREFILL_TOKENS");
        let banned_ranges = concat!("metal_prefill_", "chunk_ranges");
        let banned_wrapper = concat!("EngineGate", "Scorer");
        assert!(
            !src.contains(banned_cap),
            "p1a_engine.rs must not duplicate {banned_cap} (delegated to lfm3-omni)"
        );
        assert!(
            !src.contains(banned_ranges),
            "p1a_engine.rs must not keep manual {banned_ranges} slicing"
        );
        assert!(
            !src.contains(banned_wrapper),
            "p1a_engine.rs must not keep single-adapter {banned_wrapper} wrapper"
        );
    }

    fn verify_long_prefill_on_device(device: &Device) {
        let fixture_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../lfm3-omni/tests/fixtures/text");
        let cfg = omni_lfm3::config::Config::load(&fixture_dir).expect("load synthetic config");
        let weights = omni_r2t2::weights::Weights::open_file(&fixture_dir.join("synthetic.bin"))
            .expect("open synthetic.bin");
        let model =
            omni_lfm3::TextModel::from_weights(&weights, cfg.text_config, Precision::F32, device)
                .expect("load synthetic TextModel");

        let vocab = model.vocab_size() as u32;
        // n = 64 > METAL_SAFE_PREFILL_CHUNK (24): exercises lfm3-omni internal chunking directly.
        let ids: Vec<u32> = (0..64u32).map(|i| (i * 7 + 3) % vocab).collect();
        let embeds = model.embed_tokens(&ids).expect("embed 64 tokens");

        let mut single_cache = model.new_cache();
        let hidden_direct = model
            .prefill_embeddings(embeds.clone(), &mut single_cache)
            .expect("direct n=64 prefill_embeddings");
        assert_eq!(hidden_direct.dims()[1], 64);

        let mut chunked_cache = model.new_cache();
        let mut ref_last = None;
        for chunk in ids.chunks(24) {
            let h = model.forward(chunk, &mut chunked_cache).expect("chunk ref");
            let [_, n, w] = h.dims();
            ref_last = Some(h.slice([0..1, n - 1..n, 0..w]));
        }
        let [_, n, w] = hidden_direct.dims();
        let direct_last = hidden_direct.slice([0..1, n - 1..n, 0..w]);
        let direct_logits: Vec<f32> = model
            .logits(direct_last)
            .into_data()
            .convert::<f32>()
            .try_to_vec()
            .expect("read direct logits");
        let ref_logits: Vec<f32> = model
            .logits(ref_last.expect("ref last"))
            .into_data()
            .convert::<f32>()
            .try_to_vec()
            .expect("read ref logits");

        let max_err = direct_logits
            .iter()
            .zip(&ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "n=64 prefill_embeddings diverged from 24-token reference: max_err={max_err}"
        );
    }

    #[test]
    fn long_prefill_n64_succeeds_via_lfm3_omni_internal_chunking_cpu() {
        verify_long_prefill_on_device(&Device::flex());
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn long_prefill_n64_succeeds_via_lfm3_omni_internal_chunking_metal() {
        let device = omni_r2t2::metal_device();
        verify_long_prefill_on_device(&device);
    }
}
