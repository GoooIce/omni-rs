//! Deep 3-entry-point speech synthesis stream (`push_hidden` / `flush` / `reset`)
//! hiding `DepthDecoder` 3-pass MaskGIT and `LiquidCodec` iDFT/OLA behind one seam.
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::text::LayerState;
use crate::{
    codec::{Codec, CodecStream},
    depth::DepthDecoder,
    sampling::AudioSampling,
};
use burn::tensor::{Device, Tensor};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use burn::tensor::{FloatDType, TensorData};
use omni_r2t2::{Error, Result, tensor::Embedding};
use std::{cell::Cell, collections::VecDeque, sync::Arc};

#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::speech_synth_metal;

thread_local! {
    static GPU_READBACK_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// Returns total GPU->CPU readback syncs performed by `SpeechSynthStream` GPU adapter on this thread.
#[doc(hidden)]
pub fn gpu_readback_counter() -> u64 {
    GPU_READBACK_COUNT.with(Cell::get)
}

/// Resets the diagnostic GPU->CPU readback counter for the current thread.
#[doc(hidden)]
pub fn reset_gpu_readback_counter() {
    GPU_READBACK_COUNT.with(|c| c.set(0));
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[inline]
fn record_gpu_readback() {
    GPU_READBACK_COUNT.with(|c| c.set(c.get() + 1));
}

/// Deterministic SplitMix64 PRNG shared across CPU and GPU adapters.
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        let upper = self.next_u64() >> 11;
        (upper as f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// PCM decoding schedule for [`SpeechSynthStream`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcmMode {
    /// Real-time streaming: `flush(false)` immediately decodes pending frames into 24 kHz PCM;
    /// EOS or `flush(true)` automatically drains and trims the overlap-add tail in the same pass.
    Streaming,
    /// Deferred/offline batch: `flush(false)` skips `LiquidCodec`; `flush(true)` decodes all
    /// accumulated valid frames in one batched pass.
    Deferred,
}

/// Immutable configuration snapshot for [`SpeechSynthStream`]; updated atomically via `reset`.
#[derive(Clone, Debug, PartialEq)]
pub struct SynthStreamConfig {
    /// Official speech-code sampling settings (`temperature`, `top_k`, `repetition_penalty`).
    pub sampling: AudioSampling,
    /// Sliding repetition-penalty window in frames (`0` disables history tracking; default `64`).
    pub repetition_window: usize,
    /// Deterministic PRNG seed driving reveal order shuffling and categorical draws.
    pub seed: u64,
    /// Optional fixed codebook reveal permutation (length must equal `num_codebooks`).
    pub reveal_order: Option<Vec<usize>>,
    /// Streaming vs deferred PCM decoding mode.
    pub pcm_mode: PcmMode,
    /// Whether `SynthChunk::codes` is populated (set `false` on PCM-only hot paths to save work).
    pub emit_codes: bool,
}

impl Default for SynthStreamConfig {
    fn default() -> Self {
        Self {
            sampling: AudioSampling {
                temperature: Some(0.4),
                top_k: None,
                repetition_penalty: 1.2,
            },
            repetition_window: 64,
            seed: 0,
            reveal_order: None,
            pcm_mode: PcmMode::Streaming,
            emit_codes: false,
        }
    }
}

/// Output batch returned by [`SpeechSynthStream::flush`] via a single GPU->CPU synchronization.
#[derive(Clone, Debug)]
pub struct SynthChunk {
    /// 24 kHz mono PCM waveform (`Vec::new()` when deferred before finalize or no valid frames).
    pub pcm_24k: Vec<f32>,
    /// Output PCM sample rate (typically `24_000` Hz).
    pub sample_rate: u32,
    /// Number of valid content frames emitted in this `flush` (excludes any EOS frame).
    pub content_frames: usize,
    /// True once any pushed frame hits `audio_eos_code`. In `Streaming` mode, the overlap-add
    /// tail is already normalized and included in `pcm_24k`.
    pub hit_eos: bool,
    /// Populated only when `emit_codes == true`: valid content frames followed by one canonical
    /// all-EOS frame if `hit_eos == true`.
    pub codes: Vec<Vec<u32>>,
}

/// Shared immutable synthesis weights and precomputed tables (`Arc`-shared, `'static`).
pub(crate) struct SpeechSynthCore {
    depth: DepthDecoder,
    codec: Codec,
    codebook_embedding: Embedding,
    maskgit_schedule: Vec<usize>,
    num_codebooks: usize,
    codebook_size: usize,
    audio_eos_code: u32,
    max_valid_codec_code: u32,
    text_hidden_size: usize,
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    device: Device,
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    packed_depth_embs: Option<Tensor<3>>,
}

impl SpeechSynthCore {
    pub(crate) fn new(
        depth: &DepthDecoder,
        codec: &Codec,
        codebook_embedding: Embedding,
        maskgit_schedule: Vec<usize>,
        audio_eos_code: u32,
        device: Device,
    ) -> Result<Self> {
        let num_codebooks = depth.num_codebooks();
        let codebook_size = depth.codebook_size();
        if num_codebooks == 0
            || codebook_size == 0
            || audio_eos_code as usize >= codebook_size
            || codec.n_q() != num_codebooks
            || maskgit_schedule.is_empty()
            || maskgit_schedule.contains(&0)
            || maskgit_schedule
                .iter()
                .try_fold(0usize, |a, &b| a.checked_add(b))
                != Some(num_codebooks)
        {
            return Err(Error::Config(
                "invalid SpeechSynthCore configuration".into(),
            ));
        }
        let codec_vocab = codec.codebook_size();
        if codec_vocab == 0 {
            return Err(Error::Config("invalid LiquidCodec codebook size".into()));
        }
        let max_valid_codec_code = (codec_vocab - 1).min(codebook_size - 1) as u32;
        let text_hidden_size = depth.text_hidden_size();

        #[cfg(any(feature = "wgpu", feature = "metal"))]
        let packed_depth_embs = if Self::supports_gpu_fused(
            &device,
            depth,
            codec,
            &codebook_embedding,
            num_codebooks,
            codebook_size,
        ) {
            Some(depth.pack_codebook_embeddings())
        } else {
            None
        };

        #[cfg(not(any(feature = "wgpu", feature = "metal")))]
        let _ = &device;

        Ok(Self {
            depth: depth.clone_handle(),
            codec: codec.clone_handle(),
            codebook_embedding,
            maskgit_schedule,
            num_codebooks,
            codebook_size,
            audio_eos_code,
            max_valid_codec_code,
            text_hidden_size,
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            device,
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            packed_depth_embs,
        })
    }

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    fn supports_gpu_fused(
        device: &Device,
        depth: &DepthDecoder,
        codec: &Codec,
        codebook_embedding: &Embedding,
        num_codebooks: usize,
        codebook_size: usize,
    ) -> bool {
        let _ = depth;
        omni_kernel::device(device).is_some()
            && codec.idft_basis().is_some()
            && num_codebooks <= 32
            && codebook_size <= speech_synth_metal::MAX_GPU_CODEBOOK_SIZE
            && !codebook_embedding.shards().is_empty()
            && codebook_embedding.shards().len() <= 4
    }

    fn use_gpu_adapter(&self) -> bool {
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        {
            self.packed_depth_embs.is_some()
        }
        #[cfg(not(any(feature = "wgpu", feature = "metal")))]
        {
            false
        }
    }

    fn validate_config(&self, cfg: &SynthStreamConfig) -> Result<()> {
        cfg.sampling.validate()?;
        if let Some(order) = &cfg.reveal_order {
            let mut seen = vec![false; self.num_codebooks];
            if order.len() != self.num_codebooks
                || order
                    .iter()
                    .any(|&i| i >= self.num_codebooks || std::mem::replace(&mut seen[i], true))
            {
                return Err(Error::Inference(
                    "invalid speech codebook reveal order".into(),
                ));
            }
        }
        Ok(())
    }

    fn speech_frame_embedding_cpu(&self, codes: &[u32]) -> Result<Tensor<3>> {
        let ids: Vec<u32> = codes
            .iter()
            .enumerate()
            .map(|(i, &id)| (i * self.codebook_size + id as usize) as u32)
            .collect();
        Ok(self
            .codebook_embedding
            .embed(&ids)?
            .sum_dim(0)
            .reshape([1, 1, self.text_hidden_size]))
    }
}

/// Portable CPU reference adapter (`Device::flex()` and fallback).
struct CpuSynthState {
    history: VecDeque<Vec<u32>>,
    eos_latched: bool,
    pending_frames: Vec<Vec<u32>>,
    deferred_frames: Vec<Vec<u32>>,
    codec_stream: CodecStream,
}

impl CpuSynthState {
    fn new(core: &SpeechSynthCore) -> Self {
        Self {
            history: VecDeque::new(),
            eos_latched: false,
            pending_frames: Vec::new(),
            deferred_frames: Vec::new(),
            codec_stream: core.codec.new_stream(),
        }
    }

    fn reset(&mut self, core: &SpeechSynthCore) {
        self.history.clear();
        self.eos_latched = false;
        self.pending_frames.clear();
        self.deferred_frames.clear();
        self.codec_stream = core.codec.new_stream();
    }
}

/// GPU-resident fused MaskGIT + iDFT/OLA state (`Metal` / `Wgpu`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
struct GpuSynthState {
    rep_counts: Tensor<2>,
    rep_ring: Tensor<2>,
    stream_flags: Tensor<1>,
    ola_state: Tensor<2>,
    codec_layers: Vec<LayerState>,
    codec_position: usize,
    pending_gpu_codes: Vec<Tensor<1>>,
    deferred_gpu_codes: Vec<Tensor<1>>,
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
impl GpuSynthState {
    fn new(core: &SpeechSynthCore, rep_window: usize) -> Self {
        let (_, hop, win, _) = core.codec.stft_params();
        let tail = win - hop;
        let ring_rows = rep_window.max(1);
        Self {
            rep_counts: Tensor::<2>::zeros([core.num_codebooks, core.codebook_size], &core.device)
                .cast(FloatDType::F32),
            rep_ring: Tensor::<2>::zeros([ring_rows, core.num_codebooks], &core.device)
                .cast(FloatDType::F32),
            stream_flags: Tensor::<1>::zeros([speech_synth_metal::STREAM_FLAGS_LEN], &core.device)
                .cast(FloatDType::F32),
            ola_state: Tensor::<2>::zeros([2, tail], &core.device).cast(FloatDType::F32),
            codec_layers: core.codec.new_layer_states(),
            codec_position: 0,
            pending_gpu_codes: Vec::new(),
            deferred_gpu_codes: Vec::new(),
        }
    }

    fn reset(&mut self, core: &SpeechSynthCore, rep_window: usize) {
        *self = Self::new(core, rep_window);
    }
}

enum AdapterState {
    Cpu(CpuSynthState),
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    Gpu(Box<GpuSynthState>),
}

/// Deep 3-entry-point speech synthesis stream (`'static`, zero duplex coupling).
///
/// Runtime interface:
/// - [`Self::push_hidden`]: GPU 3-pass MaskGIT + codebook feedback embedding (0 GPU->CPU syncs)
/// - [`Self::flush`]: LiquidCodec + windowed iDFT + auto-tail OLA (1 GPU->CPU sync)
/// - [`Self::reset`]: instant state clear / config update (0 GPU->CPU syncs)
pub struct SpeechSynthStream {
    core: Arc<SpeechSynthCore>,
    cfg: SynthStreamConfig,
    rng: SplitMix64,
    adapter: AdapterState,
    codec_started: bool,
    finished: bool,
    known_eos: bool,
    deferred_undecoded: bool,
}

impl SpeechSynthStream {
    pub(crate) fn from_core(core: Arc<SpeechSynthCore>, cfg: SynthStreamConfig) -> Result<Self> {
        core.validate_config(&cfg)?;
        let rng = SplitMix64::new(cfg.seed);
        let adapter = if core.use_gpu_adapter() {
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            {
                AdapterState::Gpu(Box::new(GpuSynthState::new(&core, cfg.repetition_window)))
            }
            #[cfg(not(any(feature = "wgpu", feature = "metal")))]
            {
                AdapterState::Cpu(CpuSynthState::new(&core))
            }
        } else {
            AdapterState::Cpu(CpuSynthState::new(&core))
        };
        Ok(Self {
            core,
            cfg,
            rng,
            adapter,
            codec_started: false,
            finished: false,
            known_eos: false,
            deferred_undecoded: false,
        })
    }

    /// Construct a standalone `SpeechSynthStream` directly from `DepthDecoder`, `Codec`, and
    /// `codebook_embedding` (useful for synthetic fixtures and cross-adapter parity tests).
    pub fn from_parts(
        depth: &DepthDecoder,
        codec: &Codec,
        codebook_embedding: Embedding,
        maskgit_schedule: Vec<usize>,
        audio_eos_code: u32,
        cfg: SynthStreamConfig,
    ) -> Result<Self> {
        let device = codec.device().clone();
        let core = Arc::new(SpeechSynthCore::new(
            depth,
            codec,
            codebook_embedding,
            maskgit_schedule,
            audio_eos_code,
            device,
        )?);
        Self::from_core(core, cfg)
    }

    /// Entry point 1: push one language backbone hidden state `[1, 1, text_hidden]`, execute
    /// 3-pass MaskGIT with hoisted `depth_linear` and selective codebook projections, and return
    /// the summed codebook embedding `[1, 1, text_hidden]` for the next language step.
    ///
    /// Performs strictly **0 GPU->CPU synchronizations** on the GPU adapter.
    pub fn push_hidden(&mut self, hidden: Tensor<3>) -> Result<Tensor<3>> {
        if self.finished {
            return Err(Error::Finished);
        }
        let expected = [1, 1, self.core.text_hidden_size];
        if hidden.dims() != expected {
            return Err(Error::Inference(format!(
                "invalid speech synth hidden shape {:?}, expected {:?}",
                hidden.dims(),
                expected
            )));
        }
        let hidden_2d = hidden.reshape([1, self.core.text_hidden_size]);

        let mut order: Vec<usize> = (0..self.core.num_codebooks).collect();
        if let Some(fixed) = &self.cfg.reveal_order {
            order.clone_from(fixed);
        } else {
            self.rng.shuffle(&mut order);
        }
        let is_sampling = self.cfg.sampling.is_sampling();
        let mut draws = Vec::with_capacity(self.core.num_codebooks);
        for _ in 0..self.core.num_codebooks {
            draws.push(if is_sampling {
                self.rng.next_f64()
            } else {
                0.0
            });
        }

        match &mut self.adapter {
            AdapterState::Cpu(cpu) => {
                Self::push_hidden_cpu(&self.core, &self.cfg, cpu, hidden_2d, &order, &draws)
            }
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            AdapterState::Gpu(gpu) => {
                Self::push_hidden_gpu(&self.core, &self.cfg, gpu, hidden_2d, &order, &draws)
            }
        }
    }

    /// Entry point 2: flush all pending frames since the previous `flush`, decoding PCM via
    /// `LiquidCodec` + precomputed windowed iDFT + fused OLA auto-tail drain in **1 GPU->CPU sync**.
    ///
    /// If `finalize == true` or any pushed frame hit `audio_eos_code`, the overlap-add tail is
    /// automatically normalized and included in `pcm_24k`, transitioning the stream to `Finished`.
    /// Subsequent `flush(true)` calls are idempotent no-ops.
    pub fn flush(&mut self, finalize: bool) -> Result<SynthChunk> {
        let sample_rate = self.core.codec.sample_rate();
        if self.finished {
            if finalize && self.deferred_undecoded {
                return self.flush_deferred_only();
            }
            return Ok(SynthChunk {
                pcm_24k: Vec::new(),
                sample_rate,
                content_frames: 0,
                hit_eos: self.known_eos,
                codes: Vec::new(),
            });
        }

        match &mut self.adapter {
            AdapterState::Cpu(_) => self.flush_cpu(finalize),
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            AdapterState::Gpu(_) => self.flush_gpu(finalize),
        }
    }

    /// Entry point 3: immediately clear all synthesis state (repetition history, LiquidCodec
    /// 8-layer states, OLA tail, pending frames, EOS latch) with **0 GPU->CPU syncs** and no
    /// weight reallocation. Optionally atomically updates configuration.
    pub fn reset(&mut self, next_config: Option<SynthStreamConfig>) -> Result<()> {
        if let Some(cfg) = next_config {
            self.core.validate_config(&cfg)?;
            self.cfg = cfg;
        }
        self.rng = SplitMix64::new(self.cfg.seed);
        self.codec_started = false;
        self.finished = false;
        self.known_eos = false;
        self.deferred_undecoded = false;
        match &mut self.adapter {
            AdapterState::Cpu(cpu) => cpu.reset(&self.core),
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            AdapterState::Gpu(gpu) => gpu.reset(&self.core, self.cfg.repetition_window),
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Portable CPU Reference Adapter (`Device::flex()`)
    // -----------------------------------------------------------------------

    fn push_hidden_cpu(
        core: &SpeechSynthCore,
        cfg: &SynthStreamConfig,
        cpu: &mut CpuSynthState,
        hidden: Tensor<2>,
        order: &[usize],
        draws: &[f64],
    ) -> Result<Tensor<3>> {
        if cpu.eos_latched {
            let eos = vec![core.audio_eos_code; core.num_codebooks];
            return core.speech_frame_embedding_cpu(&eos);
        }
        let h_proj = core.depth.project_hidden(hidden)?;
        let n = core.num_codebooks;
        let vocab = core.codebook_size;
        let mut codes = vec![0u32; n];
        let mut masked = vec![true; n];
        let mut offset = 0usize;
        let mut draw_idx = 0usize;
        for &take in &core.maskgit_schedule {
            let reveal_books = &order[offset..offset + take];
            let logits = core
                .depth
                .pass_logits_selected(&h_proj, &codes, &masked, reveal_books)?
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("speech code logits: {e}")))?;
            for (slot, &book) in reveal_books.iter().enumerate() {
                let row = &logits[slot * vocab..(slot + 1) * vocab];
                let book_history: Vec<u32> = cpu.history.iter().map(|f| f[book]).collect();
                let draw = draws[draw_idx];
                draw_idx += 1;
                codes[book] = cfg.sampling.sample_with_draw(row, &book_history, draw)?;
            }
            for &book in reveal_books {
                masked[book] = false;
            }
            offset += take;
        }

        if codes.contains(&core.audio_eos_code) {
            cpu.eos_latched = true;
            codes.fill(core.audio_eos_code);
            return core.speech_frame_embedding_cpu(&codes);
        }

        for c in &mut codes {
            *c = (*c).min(core.max_valid_codec_code);
        }
        if cfg.repetition_window > 0 {
            cpu.history.push_back(codes.clone());
            while cpu.history.len() > cfg.repetition_window {
                cpu.history.pop_front();
            }
        }
        cpu.pending_frames.push(codes.clone());
        core.speech_frame_embedding_cpu(&codes)
    }

    fn flush_cpu(&mut self, finalize: bool) -> Result<SynthChunk> {
        let sample_rate = self.core.codec.sample_rate();
        let cpu = match &mut self.adapter {
            AdapterState::Cpu(cpu) => cpu,
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            AdapterState::Gpu(_) => unreachable!("flush_cpu called on non-CPU adapter"),
        };
        let hit_eos = cpu.eos_latched;
        let frames = std::mem::take(&mut cpu.pending_frames);
        let content_frames = frames.len();
        let mut codes_out = if self.cfg.emit_codes {
            let mut out = frames.clone();
            if hit_eos {
                out.push(vec![self.core.audio_eos_code; self.core.num_codebooks]);
            }
            out
        } else {
            Vec::new()
        };

        if content_frames == 0 && !hit_eos && !finalize {
            return Ok(SynthChunk {
                pcm_24k: Vec::new(),
                sample_rate,
                content_frames: 0,
                hit_eos: false,
                codes: codes_out,
            });
        }

        match self.cfg.pcm_mode {
            PcmMode::Streaming => {
                let should_finalize = finalize || hit_eos;
                let pcm_24k = if !frames.is_empty() || (should_finalize && self.codec_started) {
                    let decode_res = self.core.codec.decode_stream(
                        &frames,
                        &mut cpu.codec_stream,
                        should_finalize,
                    );
                    match decode_res {
                        Ok(pcm) => pcm,
                        Err(e) => {
                            self.finished = true;
                            return Err(e);
                        }
                    }
                } else {
                    Vec::new()
                };
                if !frames.is_empty() {
                    self.codec_started = true;
                }
                if should_finalize {
                    self.finished = true;
                    self.known_eos = hit_eos;
                }
                Ok(SynthChunk {
                    pcm_24k,
                    sample_rate,
                    content_frames,
                    hit_eos,
                    codes: codes_out,
                })
            }
            PcmMode::Deferred => {
                cpu.deferred_frames.extend(frames);
                if finalize {
                    let all_frames = std::mem::take(&mut cpu.deferred_frames);
                    let pcm_24k = if !all_frames.is_empty() {
                        match self.core.codec.decode(&all_frames) {
                            Ok(pcm) => pcm,
                            Err(e) => {
                                self.finished = true;
                                self.deferred_undecoded = false;
                                return Err(e);
                            }
                        }
                    } else {
                        Vec::new()
                    };
                    self.finished = true;
                    self.known_eos = hit_eos;
                    self.deferred_undecoded = false;
                    Ok(SynthChunk {
                        pcm_24k,
                        sample_rate,
                        content_frames,
                        hit_eos,
                        codes: codes_out,
                    })
                } else {
                    if hit_eos {
                        self.finished = true;
                        self.known_eos = true;
                        self.deferred_undecoded = !cpu.deferred_frames.is_empty();
                    }
                    // Ensure codes_out stays accurate when hit_eos == false and content_frames == 0.
                    if !self.cfg.emit_codes {
                        codes_out.clear();
                    }
                    Ok(SynthChunk {
                        pcm_24k: Vec::new(),
                        sample_rate,
                        content_frames,
                        hit_eos,
                        codes: codes_out,
                    })
                }
            }
        }
    }

    fn flush_deferred_only(&mut self) -> Result<SynthChunk> {
        let sample_rate = self.core.codec.sample_rate();
        self.deferred_undecoded = false;
        match &mut self.adapter {
            AdapterState::Cpu(cpu) => {
                let all_frames = std::mem::take(&mut cpu.deferred_frames);
                let pcm_24k = if !all_frames.is_empty() {
                    self.core.codec.decode(&all_frames)?
                } else {
                    Vec::new()
                };
                Ok(SynthChunk {
                    pcm_24k,
                    sample_rate,
                    content_frames: 0,
                    hit_eos: self.known_eos,
                    codes: Vec::new(),
                })
            }
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            AdapterState::Gpu(_) => self.flush_gpu_deferred_batch(),
        }
    }

    // -----------------------------------------------------------------------
    // GPU Fused Adapter (`Metal` / `Wgpu` CubeCL)
    // -----------------------------------------------------------------------

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    fn push_hidden_gpu(
        core: &SpeechSynthCore,
        cfg: &SynthStreamConfig,
        gpu: &mut GpuSynthState,
        hidden: Tensor<2>,
        order: &[usize],
        draws: &[f64],
    ) -> Result<Tensor<3>> {
        let n = core.num_codebooks;
        let h_depth = core.depth.hidden_size();
        let packed_embs = core
            .packed_depth_embs
            .as_ref()
            .expect("GPU adapter requires packed_depth_embs");
        let mask = core.depth.mask_embedding();

        // Optimization (a): hoist depth_linear to 1x per frame (was 3x).
        let h_proj = core.depth.project_hidden(hidden)?;

        // Initial codes_state: [-1.0; n] (all masked) + 0.0 error flag.
        let mut init_state = vec![-1.0_f32; n + 1];
        init_state[n] = 0.0;
        let mut codes_state =
            Tensor::<1>::from_data(TensorData::new(init_state, [n + 1]), &core.device)
                .cast(FloatDType::F32);

        let is_sampling = cfg.sampling.is_sampling();
        let top_k = cfg.sampling.top_k.unwrap_or(0);
        let mut offset = 0usize;
        let mut draw_idx = 0usize;
        for (pass_idx, &take) in core.maskgit_schedule.iter().enumerate() {
            let reveal_books = &order[offset..offset + take];
            let x = if pass_idx == 0 {
                h_proj.clone() + mask.clone().reshape([1, 1, h_depth]).repeat_dim(1, n)
            } else {
                speech_synth_metal::try_depth_gather_tokens(
                    &h_proj,
                    packed_embs,
                    &mask,
                    &codes_state,
                )
                .ok_or_else(|| Error::Inference("GPU depth_gather_tokens unavailable".into()))?
            };

            // Optimization (b): project ONLY the `take` codebooks revealed on this pass (4/12).
            let logits = core.depth.forward_selected_logits(x, reveal_books);

            let reveal_u32: Vec<u32> = reveal_books.iter().map(|&b| b as u32).collect();
            let mut pass_draws = Vec::with_capacity(take);
            for _ in 0..take {
                let d = (draws[draw_idx] as f32).clamp(0.0, 1.0 - f32::EPSILON);
                pass_draws.push(d);
                draw_idx += 1;
            }
            codes_state = speech_synth_metal::try_sample_pass(
                &logits,
                &gpu.rep_counts,
                &codes_state,
                &reveal_u32,
                &pass_draws,
                cfg.sampling.repetition_penalty,
                cfg.sampling.temperature,
                is_sampling,
                top_k,
            )
            .ok_or_else(|| Error::Inference("GPU sample_pass unavailable".into()))?;
            offset += take;
        }

        // Sticky EOS latch + clamping + ring metadata update (0 sync).
        let prev_flags = gpu.stream_flags.clone();
        let (out_codes, next_flags) = speech_synth_metal::try_commit_codes_and_flags(
            &codes_state,
            &prev_flags,
            core.audio_eos_code,
            core.max_valid_codec_code,
            cfg.repetition_window,
        )
        .ok_or_else(|| Error::Inference("GPU commit_codes_and_flags unavailable".into()))?;

        // O(1) GPU repetition penalty ring/counts update (0 sync).
        if cfg.repetition_window > 0 {
            let dummy_counts = Tensor::<2>::zeros([1, 1], &core.device).cast(FloatDType::F32);
            let dummy_ring = Tensor::<2>::zeros([1, 1], &core.device).cast(FloatDType::F32);
            let old_counts = std::mem::replace(&mut gpu.rep_counts, dummy_counts);
            let old_ring = std::mem::replace(&mut gpu.rep_ring, dummy_ring);
            let (new_counts, new_ring) = speech_synth_metal::try_update_rep_window(
                &out_codes,
                &prev_flags,
                &next_flags,
                old_counts,
                old_ring,
            )
            .ok_or_else(|| Error::Inference("GPU update_rep_window unavailable".into()))?;
            gpu.rep_counts = new_counts;
            gpu.rep_ring = new_ring;
        }
        gpu.stream_flags = next_flags;

        // GPU codebook_embedding sum -> [1, 1, text_hidden] (0 sync).
        let next_emb = speech_synth_metal::try_codebook_embed_sum(
            &out_codes,
            &core.codebook_embedding,
            core.codebook_size,
            core.text_hidden_size,
        )
        .ok_or_else(|| Error::Inference("GPU codebook_embed_sum unavailable".into()))?;

        gpu.pending_gpu_codes.push(out_codes);
        Ok(next_emb)
    }

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    fn flush_gpu(&mut self, finalize: bool) -> Result<SynthChunk> {
        let sample_rate = self.core.codec.sample_rate();
        let (n_fft, hop, win, frame_stack) = self.core.codec.stft_params();
        let n = self.core.num_codebooks;
        let emit_codes = self.cfg.emit_codes;

        let k_frames = match &self.adapter {
            AdapterState::Gpu(gpu) => gpu.pending_gpu_codes.len(),
            AdapterState::Cpu(_) => unreachable!(),
        };

        if k_frames == 0 && !finalize {
            return Ok(SynthChunk {
                pcm_24k: Vec::new(),
                sample_rate,
                content_frames: 0,
                hit_eos: false,
                codes: Vec::new(),
            });
        }

        if self.cfg.pcm_mode == PcmMode::Deferred {
            return self.flush_gpu_deferred(finalize);
        }

        // Streaming mode with k_frames == 0 && finalize == true:
        if k_frames == 0 && !self.codec_started {
            self.finished = true;
            return Ok(SynthChunk {
                pcm_24k: Vec::new(),
                sample_rate,
                content_frames: 0,
                hit_eos: self.known_eos,
                codes: Vec::new(),
            });
        }

        let AdapterState::Gpu(gpu) = &mut self.adapter else {
            unreachable!()
        };

        let pending_list = std::mem::take(&mut gpu.pending_gpu_codes);
        let (batch_codes, windowed_frames, spec_err) = if k_frames > 0 {
            let batch_codes = Tensor::stack::<2>(pending_list, 0);
            let latents = speech_synth_metal::try_fsq_dequant(
                &batch_codes,
                self.core.codec.fsq_levels(),
                self.core.codec.precision().dtype(),
            )
            .ok_or_else(|| Error::Inference("GPU fsq_dequant unavailable".into()))?;
            let spec = self.core.codec.forward_latents_to_spec(
                latents,
                k_frames,
                &mut gpu.codec_layers,
                &mut gpu.codec_position,
            )?;
            let (rect, spec_err) = speech_synth_metal::try_polar_to_rect(&spec)
                .ok_or_else(|| Error::Inference("GPU polar_to_rect unavailable".into()))?;
            let idft_basis = self
                .core
                .codec
                .idft_basis()
                .expect("GPU adapter requires precomputed idft_basis");
            let windowed_frames = rect.matmul(idft_basis.clone());
            (batch_codes, windowed_frames, spec_err)
        } else {
            // Pure OLA tail drain (k_frames == 0 && finalize && self.codec_started).
            (
                Tensor::<2>::zeros([1, n], &self.core.device).cast(FloatDType::F32),
                Tensor::<2>::zeros([1, n_fft], &self.core.device).cast(FloatDType::F32),
                Tensor::<1>::zeros([1], &self.core.device).cast(FloatDType::F32),
            )
        };

        let (packed_t, next_ola_state) = speech_synth_metal::try_ola_pack(
            &windowed_frames,
            self.core.codec.window_sq(),
            &gpu.ola_state,
            &gpu.stream_flags,
            &batch_codes,
            &spec_err,
            k_frames,
            n,
            win,
            hop,
            frame_stack,
            emit_codes,
            self.codec_started,
            finalize,
        )
        .ok_or_else(|| Error::Inference("GPU ola_pack unavailable".into()))?;

        gpu.ola_state = next_ola_state;
        gpu.stream_flags = speech_synth_metal::try_reset_pending_count(&gpu.stream_flags)
            .ok_or_else(|| Error::Inference("GPU reset_pending_count unavailable".into()))?;

        // SINGLE GPU->CPU synchronization for the entire flush!
        record_gpu_readback();
        let packed = packed_t
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read packed speech synth chunk: {e}")))?;

        let hit_eos = packed[0] > 0.5;
        let content_frames = (packed[1].round() as usize).min(k_frames);
        let pcm_len = packed[2].round() as usize;
        let depth_err = packed[3] > 0.5;
        let spec_non_finite = packed[4] > 0.5;

        if depth_err {
            self.finished = true;
            return Err(Error::Inference(
                "invalid speech code logits or sampling probabilities".into(),
            ));
        }
        if spec_non_finite {
            self.finished = true;
            return Err(Error::Audio("non-finite codec spectrum".into()));
        }

        let codes_len = if emit_codes { k_frames * n } else { 0 };
        let pcm_offset = speech_synth_metal::PACKED_HEADER_LEN + codes_len;
        let pcm_slice = &packed[pcm_offset..pcm_offset + pcm_len];
        if pcm_slice.iter().any(|v| !v.is_finite()) {
            self.finished = true;
            return Err(Error::Audio("non-finite codec waveform".into()));
        }
        let pcm_24k = pcm_slice.to_vec();

        let codes = if emit_codes {
            let mut out = Vec::with_capacity(content_frames + usize::from(hit_eos));
            for f in 0..content_frames {
                let row_base = speech_synth_metal::PACKED_HEADER_LEN + f * n;
                let row: Vec<u32> = packed[row_base..row_base + n]
                    .iter()
                    .map(|&v| v.round() as u32)
                    .collect();
                out.push(row);
            }
            if hit_eos {
                out.push(vec![self.core.audio_eos_code; n]);
            }
            out
        } else {
            Vec::new()
        };

        if content_frames > 0 {
            self.codec_started = true;
        }
        if finalize || hit_eos {
            self.finished = true;
            self.known_eos = hit_eos;
        }

        Ok(SynthChunk {
            pcm_24k,
            sample_rate,
            content_frames,
            hit_eos,
            codes,
        })
    }

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    fn flush_gpu_deferred(&mut self, finalize: bool) -> Result<SynthChunk> {
        let sample_rate = self.core.codec.sample_rate();
        let n = self.core.num_codebooks;
        let emit_codes = self.cfg.emit_codes;

        let AdapterState::Gpu(gpu) = &mut self.adapter else {
            unreachable!()
        };
        let pending_list = std::mem::take(&mut gpu.pending_gpu_codes);
        let k_frames = pending_list.len();

        let (hit_eos, content_frames, codes) = if k_frames > 0 {
            let batch_codes = Tensor::stack::<2>(pending_list.clone(), 0);
            let packed_t = speech_synth_metal::try_pack_deferred_header(
                &gpu.stream_flags,
                &batch_codes,
                k_frames,
                n,
                emit_codes,
            )
            .ok_or_else(|| Error::Inference("GPU pack_deferred_header unavailable".into()))?;
            gpu.stream_flags = speech_synth_metal::try_reset_pending_count(&gpu.stream_flags)
                .ok_or_else(|| Error::Inference("GPU reset_pending_count unavailable".into()))?;

            record_gpu_readback();
            let packed = packed_t
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("read deferred header: {e}")))?;

            let hit_eos = packed[0] > 0.5;
            let content_frames = (packed[1].round() as usize).min(k_frames);
            let depth_err = packed[3] > 0.5;
            if depth_err {
                self.finished = true;
                return Err(Error::Inference(
                    "invalid speech code logits or sampling probabilities".into(),
                ));
            }
            for frame_t in pending_list.into_iter().take(content_frames) {
                gpu.deferred_gpu_codes.push(frame_t);
            }
            let codes = if emit_codes {
                let mut out = Vec::with_capacity(content_frames + usize::from(hit_eos));
                for f in 0..content_frames {
                    let row_base = speech_synth_metal::PACKED_HEADER_LEN + f * n;
                    let row: Vec<u32> = packed[row_base..row_base + n]
                        .iter()
                        .map(|&v| v.round() as u32)
                        .collect();
                    out.push(row);
                }
                if hit_eos {
                    out.push(vec![self.core.audio_eos_code; n]);
                }
                out
            } else {
                Vec::new()
            };
            (hit_eos, content_frames, codes)
        } else {
            (self.known_eos, 0, Vec::new())
        };

        if !finalize {
            if hit_eos {
                self.finished = true;
                self.known_eos = true;
                if let AdapterState::Gpu(gpu) = &self.adapter {
                    self.deferred_undecoded = !gpu.deferred_gpu_codes.is_empty();
                }
            }
            return Ok(SynthChunk {
                pcm_24k: Vec::new(),
                sample_rate,
                content_frames,
                hit_eos,
                codes,
            });
        }

        // Finalize: decode all accumulated deferred frames in ONE GPU LiquidCodec pass.
        self.finished = true;
        self.known_eos = hit_eos;
        self.deferred_undecoded = false;
        let mut batch_chunk = self.flush_gpu_deferred_batch()?;
        batch_chunk.content_frames = content_frames;
        batch_chunk.hit_eos = hit_eos;
        batch_chunk.codes = codes;
        Ok(batch_chunk)
    }

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    fn flush_gpu_deferred_batch(&mut self) -> Result<SynthChunk> {
        let sample_rate = self.core.codec.sample_rate();
        let (_, hop, win, frame_stack) = self.core.codec.stft_params();
        let n = self.core.num_codebooks;
        let AdapterState::Gpu(gpu) = &mut self.adapter else {
            unreachable!()
        };
        let all_gpu_frames = std::mem::take(&mut gpu.deferred_gpu_codes);
        let total_frames = all_gpu_frames.len();
        if total_frames == 0 {
            return Ok(SynthChunk {
                pcm_24k: Vec::new(),
                sample_rate,
                content_frames: 0,
                hit_eos: self.known_eos,
                codes: Vec::new(),
            });
        }
        let batch_codes = Tensor::stack::<2>(all_gpu_frames, 0);
        let latents = speech_synth_metal::try_fsq_dequant(
            &batch_codes,
            self.core.codec.fsq_levels(),
            self.core.codec.precision().dtype(),
        )
        .ok_or_else(|| Error::Inference("GPU deferred fsq_dequant unavailable".into()))?;
        let mut layers = self.core.codec.new_layer_states();
        let mut position = 0usize;
        let spec = self.core.codec.forward_latents_to_spec(
            latents,
            total_frames,
            &mut layers,
            &mut position,
        )?;
        let (rect, spec_err) = speech_synth_metal::try_polar_to_rect(&spec)
            .ok_or_else(|| Error::Inference("GPU deferred polar_to_rect unavailable".into()))?;
        let idft_basis = self
            .core
            .codec
            .idft_basis()
            .expect("GPU adapter requires precomputed idft_basis");
        let windowed_frames = rect.matmul(idft_basis.clone());
        let tail = win - hop;
        let zero_ola = Tensor::<2>::zeros([2, tail], &self.core.device).cast(FloatDType::F32);
        let batch_flags = Tensor::<1>::from_data(
            TensorData::new(
                vec![0.0_f32, total_frames as f32, 0.0, 0.0, 0.0],
                [speech_synth_metal::STREAM_FLAGS_LEN],
            ),
            &self.core.device,
        )
        .cast(FloatDType::F32);
        let (packed_t, _) = speech_synth_metal::try_ola_pack(
            &windowed_frames,
            self.core.codec.window_sq(),
            &zero_ola,
            &batch_flags,
            &batch_codes,
            &spec_err,
            total_frames,
            n,
            win,
            hop,
            frame_stack,
            false,
            false,
            true,
        )
        .ok_or_else(|| Error::Inference("GPU deferred ola_pack unavailable".into()))?;

        record_gpu_readback();
        let packed = packed_t
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read deferred packed pcm: {e}")))?;

        let pcm_len = packed[2].round() as usize;
        let spec_non_finite = packed[4] > 0.5;
        if spec_non_finite {
            return Err(Error::Audio("non-finite codec spectrum".into()));
        }
        let pcm_offset = speech_synth_metal::PACKED_HEADER_LEN;
        let pcm_slice = &packed[pcm_offset..pcm_offset + pcm_len];
        if pcm_slice.iter().any(|v| !v.is_finite()) {
            return Err(Error::Audio("non-finite codec waveform".into()));
        }
        Ok(SynthChunk {
            pcm_24k: pcm_slice.to_vec(),
            sample_rate,
            content_frames: 0,
            hit_eos: self.known_eos,
            codes: Vec::new(),
        })
    }
}
