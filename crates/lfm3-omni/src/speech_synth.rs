//! Deep 3-entry-point speech synthesis stream (`push_hidden` / `flush` / `reset`)
//! hiding `DepthDecoder` 3-pass MaskGIT, optional exit-side [`LatentSteering`],
//! optional white-box [`HiddenProbeMode`], centralized [`PcmMode::Deferred`] batching,
//! RAII `Drop` abort safety, and the single [`WaveformPort`] synthesis seam.

#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::text::LayerState;
use crate::{
    codec::{Codec, CodecStream},
    depth::DepthDecoder,
    sampling::AudioSampling,
};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use burn::tensor::TensorData;
use burn::tensor::{DType, Device, FloatDType, Tensor};
use omni_r2t2::{Error, Result, tensor::Embedding};
use std::{cell::Cell, collections::VecDeque, fmt, sync::Arc};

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

#[inline]
fn dtype_to_float_dtype(dtype: DType) -> FloatDType {
    match dtype {
        DType::F16 => FloatDType::F16,
        DType::BF16 => FloatDType::BF16,
        _ => FloatDType::F32,
    }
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

/// Monotonic stream epoch scoping causal vocoder & OLA state across clauses, resets, and barge-ins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamEpoch(pub u64);

/// Frame representation demanded by a [`WaveformPort`] adapter (0 syncs; checked per push/flush).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveformInputKind {
    /// 12-codebook FSQ indices only (`LiquidCodec`).
    Codes,
    /// 12.5 Hz hidden states `h_t'` only (`CausalVocosIstftHeadV2` sidecar or future Burn/Metal).
    Hidden,
    /// Both codes and hidden states (`FailOpenWaveformAdapter` while primary sidecar is healthy).
    CodesAndHidden,
}

/// Static/live capability descriptor reported by a [`WaveformPort`] adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaveformCapabilities {
    pub input_kind: WaveformInputKind,
    pub sample_rate: u32,
}

/// Typed error separating fatal `DepthDecoder` faults from fail-openable waveform adapter faults.
#[derive(Debug)]
pub enum WaveformError {
    /// Upstream `DepthDecoder` NaN logits / invalid sampling — MUST NOT trigger sidecar failover.
    Depth(Error),
    /// Sidecar crash, EOF, timeout, or protocol corruption — triggers fail-open degradation.
    AdapterUnavailable(String),
    /// Non-finite spectrum/waveform or codec runtime error — triggers fail-open if wrapped.
    Synthesis(String),
}

impl fmt::Display for WaveformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Depth(err) => write!(f, "depth decoder error: {err}"),
            Self::AdapterUnavailable(msg) => write!(f, "waveform adapter unavailable: {msg}"),
            Self::Synthesis(msg) => write!(f, "waveform synthesis error: {msg}"),
        }
    }
}

impl std::error::Error for WaveformError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Depth(err) => Some(err),
            Self::AdapterUnavailable(_) | Self::Synthesis(_) => None,
        }
    }
}

impl From<WaveformError> for Error {
    fn from(value: WaveformError) -> Self {
        match value {
            WaveformError::Depth(err) => err,
            WaveformError::AdapterUnavailable(msg) | WaveformError::Synthesis(msg) => {
                Error::Audio(msg)
            }
        }
    }
}

/// Pure in-process exit-side latent steering (`h_t -> h_t'`, `< 0.05 ms`, 0 GPU->CPU syncs).
/// Held as `Option<Arc<LatentSteering>>` on [`SynthStreamConfig`]; `None` incurs zero cost.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum LatentSteering {
    /// `h' = h + delta` (pre-placed `[1, hidden_dim]` tensor on active `Device`).
    ResidualAdd {
        delta: Tensor<2>,
        apply_to_depth: bool,
    },
    /// `h' = h * scale + bias` (diagonal affine transform, pre-placed `[1, hidden_dim]` tensors).
    DiagonalAffine {
        scale: Tensor<2>,
        bias: Tensor<2>,
        apply_to_depth: bool,
    },
}

impl LatentSteering {
    /// Whether steered `h_t'` is also fed into `DepthDecoder` (default `false`: waveform exit only).
    #[inline]
    pub fn apply_to_depth(&self) -> bool {
        match self {
            Self::ResidualAdd { apply_to_depth, .. }
            | Self::DiagonalAffine { apply_to_depth, .. } => *apply_to_depth,
        }
    }

    #[inline]
    fn apply(&self, hidden: Tensor<2>) -> Tensor<2> {
        let fdt = dtype_to_float_dtype(hidden.dtype());
        match self {
            Self::ResidualAdd { delta, .. } => hidden + delta.clone().cast(fdt),
            Self::DiagonalAffine { scale, bias, .. } => {
                hidden * scale.clone().cast(fdt) + bias.clone().cast(fdt)
            }
        }
    }
}

/// Optional offline white-box `h_t` probe capture returned via [`SynthChunk::hiddens_f32`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HiddenProbeMode {
    /// Disabled (default): zero tensor retention, zero readback overhead on hot paths.
    #[default]
    Off,
    /// Capture unsteered `h_t` (`content_frames * text_hidden_size`, strictly pre-EOS).
    Raw,
    /// Capture exit-side steered `h_t'` (`content_frames * text_hidden_size`, strictly pre-EOS).
    Steered,
}

/// PCM decoding schedule for [`SpeechSynthStream`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcmMode {
    /// Real-time streaming: `flush(false)` immediately decodes pending frames into 24 kHz PCM;
    /// EOS or `flush(true)` automatically drains and trims the overlap-add tail in the same pass.
    Streaming,
    /// Deferred/offline batch: `flush(false)` latches EOS via header without invoking waveform
    /// synthesis; `flush(true)` delivers all accumulated valid pre-EOS frames in one finalized batch.
    Deferred,
}

/// Immutable configuration snapshot for [`SpeechSynthStream`]; updated atomically via `reset`.
#[derive(Clone, Debug)]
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
    /// Optional exit-side latent steering (`None` = zero overhead).
    pub steering: Option<Arc<LatentSteering>>,
    /// Optional white-box `h_t` probe mode (`Off` = zero overhead).
    pub hidden_probe: HiddenProbeMode,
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
            steering: None,
            hidden_probe: HiddenProbeMode::Off,
        }
    }
}

/// Output batch returned by [`SpeechSynthStream::flush`] via at most one GPU->CPU sync.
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
    /// Populated only when `hidden_probe != HiddenProbeMode::Off`: flattened row-major
    /// `[content_frames * text_hidden_size]` strictly pre-EOS hidden states.
    pub hiddens_f32: Vec<f32>,
}

/// Host-materialized view of one `flush` batch, produced lazily by
/// [`WaveformBatch::materialize_host`] in at most 1 GPU->CPU sync and cached so fail-open
/// fallback never re-syncs headers.
#[derive(Clone, Debug)]
pub struct HostWaveformBatch {
    pub epoch: StreamEpoch,
    pub finalize: bool,
    pub hit_eos: bool,
    pub content_frames: usize,
    pub hidden_dim: usize,
    /// Strictly pre-EOS steered `h_t'` rows (`content_frames * hidden_dim`), if demanded.
    pub hiddens_f32: Vec<f32>,
    /// Strictly pre-EOS 12-codebook FSQ codes (`content_frames` rows), if demanded/emitted.
    pub codes: Vec<Vec<u32>>,
}

/// Rendered waveform returned by [`WaveformPort::render_batch`].
#[derive(Clone, Debug)]
pub struct RenderedWaveform {
    pub pcm_24k: Vec<f32>,
    pub sample_rate: u32,
    pub content_frames: usize,
    pub hit_eos: bool,
    /// Strictly pre-EOS content frames (`content_frames` rows). `SpeechSynthStream` appends the
    /// canonical EOS row to [`SynthChunk::codes`] when `emit_codes && hit_eos`.
    pub codes: Vec<Vec<u32>>,
    /// Optional probe hiddens populated on GPU fused fast-paths (`content_frames * hidden_dim`).
    pub hiddens_f32: Vec<f32>,
}

pub(crate) struct CpuBatchPayload<'a> {
    pub(crate) pending_codes: &'a [Vec<u32>],
    pub(crate) pending_steered_hiddens: &'a [Tensor<2>],
    pub(crate) pending_probe_hiddens: &'a [Tensor<2>],
    pub(crate) hit_eos: bool,
    pub(crate) text_hidden_size: usize,
    pub(crate) probe_mode: HiddenProbeMode,
    pub(crate) want_hiddens_for_host: bool,
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
pub(crate) struct GpuBatchPayload<'a> {
    pub(crate) pending_codes: &'a [Tensor<1>],
    pub(crate) pending_steered_hiddens: &'a [Tensor<2>],
    pub(crate) pending_probe_hiddens: &'a [Tensor<2>],
    pub(crate) stream_flags: &'a Tensor<1>,
    pub(crate) num_codebooks: usize,
    pub(crate) text_hidden_size: usize,
    pub(crate) emit_codes: bool,
    pub(crate) want_codes_for_host: bool,
    pub(crate) want_hiddens_for_host: bool,
    pub(crate) probe_mode: HiddenProbeMode,
    pub(crate) probe_matches_steered: bool,
}

pub(crate) enum BatchPayload<'a> {
    Cpu(CpuBatchPayload<'a>),
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    Gpu(GpuBatchPayload<'a>),
}

/// Opaque per-flush batch crossing the [`WaveformPort`] seam.
///
/// External crates (`lfm3-duplex`, tests) call [`Self::materialize_host`] (zero Burn/Metal/CubeCL
/// leakage; <= 1 GPU->CPU sync, lazily cached for fail-open fallback).
/// Crate-internal GPU adapters ([`LiquidCodecWaveformAdapter`], future `BurnVocosV2WaveformAdapter`)
/// read `pub(crate)` GPU tensors to fuse `stream_flags` + waveform decode + OLA into 1 single sync.
pub struct WaveformBatch<'a> {
    pub(crate) epoch: StreamEpoch,
    pub(crate) finalize: bool,
    pub(crate) known_eos: bool,
    pub(crate) payload: BatchPayload<'a>,
    pub(crate) host_cache: Option<HostWaveformBatch>,
    pub(crate) probe_hiddens_host: Option<Vec<f32>>,
}

impl WaveformBatch<'_> {
    #[inline]
    pub fn epoch(&self) -> StreamEpoch {
        self.epoch
    }

    #[inline]
    pub fn finalize(&self) -> bool {
        self.finalize
    }

    /// Number of pushed frames queued in this batch prior to EOS truncation.
    pub fn requested_frames(&self) -> usize {
        match &self.payload {
            BatchPayload::Cpu(cpu) => cpu.pending_codes.len(),
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            BatchPayload::Gpu(gpu) => gpu.pending_codes.len(),
        }
    }

    /// Lazily materializes a host-readable [`HostWaveformBatch`] in at most **1 GPU->CPU sync**.
    /// Subsequent calls return the cached batch with **0 GPU->CPU syncs**.
    pub fn materialize_host(&mut self) -> std::result::Result<&HostWaveformBatch, WaveformError> {
        if self.host_cache.is_none() {
            let (host, probe) = match &self.payload {
                BatchPayload::Cpu(cpu) => {
                    let content_frames = cpu.pending_codes.len();
                    let hiddens_f32 = if cpu.want_hiddens_for_host && content_frames > 0 {
                        flatten_host_tensors(
                            cpu.pending_steered_hiddens,
                            content_frames,
                            cpu.text_hidden_size,
                        )?
                    } else {
                        Vec::new()
                    };
                    let probe_hiddens = match cpu.probe_mode {
                        HiddenProbeMode::Off => None,
                        HiddenProbeMode::Steered if cpu.want_hiddens_for_host => {
                            Some(hiddens_f32.clone())
                        }
                        HiddenProbeMode::Steered => Some(if content_frames > 0 {
                            flatten_host_tensors(
                                cpu.pending_steered_hiddens,
                                content_frames,
                                cpu.text_hidden_size,
                            )?
                        } else {
                            Vec::new()
                        }),
                        HiddenProbeMode::Raw => Some(if content_frames > 0 {
                            flatten_host_tensors(
                                cpu.pending_probe_hiddens,
                                content_frames,
                                cpu.text_hidden_size,
                            )?
                        } else {
                            Vec::new()
                        }),
                    };
                    let host = HostWaveformBatch {
                        epoch: self.epoch,
                        finalize: self.finalize,
                        hit_eos: cpu.hit_eos || self.known_eos,
                        content_frames,
                        hidden_dim: cpu.text_hidden_size,
                        hiddens_f32,
                        codes: cpu.pending_codes.to_vec(),
                    };
                    (host, probe_hiddens)
                }
                #[cfg(any(feature = "wgpu", feature = "metal"))]
                BatchPayload::Gpu(gpu) => {
                    let k_frames = gpu.pending_codes.len();
                    if k_frames == 0 {
                        let host = HostWaveformBatch {
                            epoch: self.epoch,
                            finalize: self.finalize,
                            hit_eos: self.known_eos,
                            content_frames: 0,
                            hidden_dim: gpu.text_hidden_size,
                            hiddens_f32: Vec::new(),
                            codes: Vec::new(),
                        };
                        let probe = (gpu.probe_mode != HiddenProbeMode::Off).then(Vec::new);
                        (host, probe)
                    } else {
                        let need_codes = gpu.emit_codes || gpu.want_codes_for_host;
                        let need_steered =
                            gpu.want_hiddens_for_host && !gpu.pending_steered_hiddens.is_empty();
                        let need_probe_extra = gpu.probe_mode != HiddenProbeMode::Off
                            && !gpu.pending_probe_hiddens.is_empty()
                            && !(gpu.probe_matches_steered && need_steered);

                        let batch_codes = Tensor::stack::<2>(gpu.pending_codes.to_vec(), 0);
                        let header_t = speech_synth_metal::try_pack_deferred_header(
                            gpu.stream_flags,
                            &batch_codes,
                            k_frames,
                            gpu.num_codebooks,
                            need_codes,
                        )
                        .ok_or_else(|| {
                            WaveformError::Depth(Error::Inference(
                                "GPU pack_deferred_header unavailable".into(),
                            ))
                        })?;

                        let codes_len = if need_codes {
                            k_frames * gpu.num_codebooks
                        } else {
                            0
                        };
                        let steered_len = if need_steered {
                            k_frames * gpu.text_hidden_size
                        } else {
                            0
                        };
                        let probe_extra_len = if need_probe_extra {
                            k_frames * gpu.text_hidden_size
                        } else {
                            0
                        };

                        let mut parts = Vec::with_capacity(3);
                        parts.push(header_t);
                        if need_steered {
                            let flat = Tensor::cat(gpu.pending_steered_hiddens.to_vec(), 0)
                                .cast(FloatDType::F32)
                                .reshape([steered_len]);
                            parts.push(flat);
                        }
                        if need_probe_extra {
                            let flat = Tensor::cat(gpu.pending_probe_hiddens.to_vec(), 0)
                                .cast(FloatDType::F32)
                                .reshape([probe_extra_len]);
                            parts.push(flat);
                        }
                        let full_t = if parts.len() == 1 {
                            parts.pop().unwrap()
                        } else {
                            Tensor::cat(parts, 0)
                        };

                        // SINGLE GPU->CPU synchronization for header + codes + hiddens (+ probe)!
                        record_gpu_readback();
                        let packed = full_t
                            .into_data()
                            .convert::<f32>()
                            .try_to_vec::<f32>()
                            .map_err(|e| {
                                WaveformError::Depth(Error::Inference(format!(
                                    "read packed host waveform batch: {e}"
                                )))
                            })?;

                        let hit_eos = packed[0] > 0.5 || self.known_eos;
                        let content_frames = (packed[1].round() as usize).min(k_frames);
                        let depth_err = packed[3] > 0.5;
                        if depth_err {
                            return Err(WaveformError::Depth(Error::Inference(
                                "invalid speech code logits or sampling probabilities".into(),
                            )));
                        }

                        let codes = if need_codes {
                            let mut out = Vec::with_capacity(content_frames);
                            for f in 0..content_frames {
                                let row_base =
                                    speech_synth_metal::PACKED_HEADER_LEN + f * gpu.num_codebooks;
                                let row: Vec<u32> = packed[row_base..row_base + gpu.num_codebooks]
                                    .iter()
                                    .map(|&v| v.round() as u32)
                                    .collect();
                                out.push(row);
                            }
                            out
                        } else {
                            Vec::new()
                        };

                        let steered_offset = speech_synth_metal::PACKED_HEADER_LEN + codes_len;
                        let valid_hidden_elems = content_frames * gpu.text_hidden_size;
                        let hiddens_f32 = if need_steered {
                            packed[steered_offset..steered_offset + valid_hidden_elems].to_vec()
                        } else {
                            Vec::new()
                        };

                        let probe_hiddens = match gpu.probe_mode {
                            HiddenProbeMode::Off => None,
                            _ if gpu.probe_matches_steered && need_steered => {
                                Some(hiddens_f32.clone())
                            }
                            _ if need_probe_extra => {
                                let probe_offset = steered_offset + steered_len;
                                Some(
                                    packed[probe_offset..probe_offset + valid_hidden_elems]
                                        .to_vec(),
                                )
                            }
                            _ => Some(Vec::new()),
                        };

                        let host = HostWaveformBatch {
                            epoch: self.epoch,
                            finalize: self.finalize,
                            hit_eos,
                            content_frames,
                            hidden_dim: gpu.text_hidden_size,
                            hiddens_f32,
                            codes,
                        };
                        (host, probe_hiddens)
                    }
                }
            };
            self.host_cache = Some(host);
            self.probe_hiddens_host = probe;
        }
        Ok(self.host_cache.as_ref().expect("populated above"))
    }

    pub(crate) fn take_probe_hiddens(&mut self) -> Vec<f32> {
        self.probe_hiddens_host.take().unwrap_or_default()
    }
}

fn flatten_host_tensors(
    tensors: &[Tensor<2>],
    content_frames: usize,
    hidden_dim: usize,
) -> std::result::Result<Vec<f32>, WaveformError> {
    let take = content_frames.min(tensors.len());
    let mut out = Vec::with_capacity(take * hidden_dim);
    for t in tensors.iter().take(take) {
        let row = t
            .clone()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| {
                WaveformError::Depth(Error::Inference(format!("read host hidden state: {e}")))
            })?;
        out.extend_from_slice(&row);
    }
    Ok(out)
}

/// Narrow 3-method port (+ defaulted infallible `abort`) at the waveform synthesis seam.
pub trait WaveformPort: Send {
    /// Capabilities demanded by this adapter (`Codes`, `Hidden`, or `CodesAndHidden`) and sample rate.
    fn capabilities(&self) -> WaveformCapabilities;

    /// Render one flushed batch into mono `f32` PCM. When `batch.finalize()` or `hit_eos`, drain
    /// causal/OLA tail state and finalize the utterance.
    fn render_batch(
        &mut self,
        batch: &mut WaveformBatch<'_>,
    ) -> std::result::Result<RenderedWaveform, WaveformError>;

    /// Immediately clear per-utterance causal/OLA state for `next_epoch` without tearing down
    /// shared weights or resident sidecar processes.
    fn reset(&mut self, next_epoch: StreamEpoch) -> std::result::Result<(), WaveformError>;

    /// Infallible cancellation invoked automatically on `SpeechSynthStream::drop` when an
    /// utterance is interrupted before finalization. MUST NEVER panic or kill resident sidecars.
    fn abort(&mut self, through_epoch: StreamEpoch) {
        let _ = self.reset(StreamEpoch(through_epoch.0.saturating_add(1)));
    }
}

impl WaveformPort for Box<dyn WaveformPort> {
    fn capabilities(&self) -> WaveformCapabilities {
        (**self).capabilities()
    }

    fn render_batch(
        &mut self,
        batch: &mut WaveformBatch<'_>,
    ) -> std::result::Result<RenderedWaveform, WaveformError> {
        (**self).render_batch(batch)
    }

    fn reset(&mut self, next_epoch: StreamEpoch) -> std::result::Result<(), WaveformError> {
        (**self).reset(next_epoch)
    }

    fn abort(&mut self, through_epoch: StreamEpoch) {
        (**self).abort(through_epoch);
    }
}

// ---------------------------------------------------------------------------
// Native In-Process Adapter: `LiquidCodecWaveformAdapter`
// ---------------------------------------------------------------------------

#[cfg(any(feature = "wgpu", feature = "metal"))]
struct GpuLiquidCodecState {
    device: Device,
    ola_state: Tensor<2>,
    codec_layers: Vec<LayerState>,
    codec_position: usize,
    codec_started: bool,
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
impl GpuLiquidCodecState {
    fn new(codec: &Codec, device: Device) -> Self {
        let (_, hop, win, _) = codec.stft_params();
        let tail = win - hop;
        Self {
            ola_state: Tensor::<2>::zeros([2, tail], &device).cast(FloatDType::F32),
            codec_layers: codec.new_layer_states(),
            codec_position: 0,
            codec_started: false,
            device,
        }
    }

    fn reset(&mut self, codec: &Codec) {
        let device = self.device.clone();
        *self = Self::new(codec, device);
    }
}

/// Built-in portable `LiquidCodec` adapter implementing [`WaveformPort`].
///
/// Preserves the exact **0-sync `push_hidden` / 1-sync `flush`** fused GPU `ola_pack` fast path
/// on `metal` / `wgpu` and portable `Codec::decode_stream` on `cpu` (`flex`).
pub struct LiquidCodecWaveformAdapter {
    codec: Codec,
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    num_codebooks: usize,
    sample_rate: u32,
    cpu_stream: CodecStream,
    cpu_started: bool,
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    gpu_state: Option<Box<GpuLiquidCodecState>>,
}

impl LiquidCodecWaveformAdapter {
    pub fn new(codec: &Codec, num_codebooks: usize, device: Device) -> Self {
        let sample_rate = codec.sample_rate();
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        let gpu_state = if omni_kernel::device(&device).is_some() && codec.idft_basis().is_some() {
            Some(Box::new(GpuLiquidCodecState::new(codec, device)))
        } else {
            None
        };
        #[cfg(not(any(feature = "wgpu", feature = "metal")))]
        let _ = (num_codebooks, device);
        Self {
            codec: codec.clone_handle(),
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            num_codebooks,
            sample_rate,
            cpu_stream: codec.new_stream(),
            cpu_started: false,
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            gpu_state,
        }
    }

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    fn render_gpu_fused(
        &mut self,
        batch: &mut WaveformBatch<'_>,
    ) -> std::result::Result<RenderedWaveform, WaveformError> {
        let gpu_codec = self
            .gpu_state
            .as_mut()
            .expect("render_gpu_fused requires gpu_state");
        let BatchPayload::Gpu(gpu_batch) = &batch.payload else {
            unreachable!("render_gpu_fused requires Gpu batch payload");
        };

        let (n_fft, hop, win, frame_stack) = self.codec.stft_params();
        let n = self.num_codebooks;
        let k_frames = gpu_batch.pending_codes.len();
        let emit_codes = gpu_batch.emit_codes;
        let finalize = batch.finalize;

        if k_frames == 0 && !(finalize && gpu_codec.codec_started) {
            return Ok(RenderedWaveform {
                pcm_24k: Vec::new(),
                sample_rate: self.sample_rate,
                content_frames: 0,
                hit_eos: batch.known_eos,
                codes: Vec::new(),
                hiddens_f32: Vec::new(),
            });
        }

        let (batch_codes, windowed_frames, spec_err) = if k_frames > 0 {
            let batch_codes = Tensor::stack::<2>(gpu_batch.pending_codes.to_vec(), 0);
            let latents = speech_synth_metal::try_fsq_dequant(
                &batch_codes,
                self.codec.fsq_levels(),
                self.codec.precision().dtype(),
            )
            .ok_or_else(|| WaveformError::Synthesis("GPU fsq_dequant unavailable".into()))?;
            let spec = self
                .codec
                .forward_latents_to_spec(
                    latents,
                    k_frames,
                    &mut gpu_codec.codec_layers,
                    &mut gpu_codec.codec_position,
                )
                .map_err(|e| WaveformError::Synthesis(e.to_string()))?;
            let (rect, spec_err) = speech_synth_metal::try_polar_to_rect(&spec)
                .ok_or_else(|| WaveformError::Synthesis("GPU polar_to_rect unavailable".into()))?;
            let idft_basis = self
                .codec
                .idft_basis()
                .expect("GPU adapter requires precomputed idft_basis");
            let windowed_frames = rect.matmul(idft_basis.clone());
            (batch_codes, windowed_frames, spec_err)
        } else {
            (
                Tensor::<2>::zeros([1, n], &gpu_codec.device).cast(FloatDType::F32),
                Tensor::<2>::zeros([1, n_fft], &gpu_codec.device).cast(FloatDType::F32),
                Tensor::<1>::zeros([1], &gpu_codec.device).cast(FloatDType::F32),
            )
        };

        let (packed_t, next_ola_state) = speech_synth_metal::try_ola_pack(
            &windowed_frames,
            self.codec.window_sq(),
            &gpu_codec.ola_state,
            gpu_batch.stream_flags,
            &batch_codes,
            &spec_err,
            k_frames,
            n,
            win,
            hop,
            frame_stack,
            emit_codes,
            gpu_codec.codec_started,
            finalize,
        )
        .ok_or_else(|| WaveformError::Synthesis("GPU ola_pack unavailable".into()))?;

        let want_probe_cat = k_frames > 0
            && gpu_batch.probe_mode != HiddenProbeMode::Off
            && batch.probe_hiddens_host.is_none()
            && !gpu_batch.pending_probe_hiddens.is_empty();
        let packed_base_len = packed_t.dims()[0];
        let full_t = if want_probe_cat {
            let probe_flat = Tensor::cat(gpu_batch.pending_probe_hiddens.to_vec(), 0)
                .cast(FloatDType::F32)
                .reshape([k_frames * gpu_batch.text_hidden_size]);
            Tensor::cat(vec![packed_t, probe_flat], 0)
        } else {
            packed_t
        };

        // SINGLE GPU->CPU synchronization for the entire LiquidCodec flush (+ optional probe)!
        record_gpu_readback();
        let packed = full_t
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| {
                WaveformError::Synthesis(format!("read packed speech synth chunk: {e}"))
            })?;

        let hit_eos = packed[0] > 0.5 || batch.known_eos;
        let content_frames = (packed[1].round() as usize).min(k_frames);
        let pcm_len = packed[2].round() as usize;
        let depth_err = packed[3] > 0.5;
        let spec_non_finite = packed[4] > 0.5;

        if depth_err {
            return Err(WaveformError::Depth(Error::Inference(
                "invalid speech code logits or sampling probabilities".into(),
            )));
        }
        if spec_non_finite {
            return Err(WaveformError::Synthesis("non-finite codec spectrum".into()));
        }

        let codes_len = if emit_codes { k_frames * n } else { 0 };
        let pcm_offset = speech_synth_metal::PACKED_HEADER_LEN + codes_len;
        let pcm_slice = &packed[pcm_offset..pcm_offset + pcm_len];
        if pcm_slice.iter().any(|v| !v.is_finite()) {
            return Err(WaveformError::Synthesis("non-finite codec waveform".into()));
        }
        let pcm_24k = pcm_slice.to_vec();

        let codes = if emit_codes {
            let mut out = Vec::with_capacity(content_frames);
            for f in 0..content_frames {
                let row_base = speech_synth_metal::PACKED_HEADER_LEN + f * n;
                let row: Vec<u32> = packed[row_base..row_base + n]
                    .iter()
                    .map(|&v| v.round() as u32)
                    .collect();
                out.push(row);
            }
            out
        } else {
            Vec::new()
        };

        let hiddens_f32 = if want_probe_cat {
            let elems = content_frames * gpu_batch.text_hidden_size;
            packed[packed_base_len..packed_base_len + elems].to_vec()
        } else {
            Vec::new()
        };

        gpu_codec.ola_state = next_ola_state;
        if content_frames > 0 {
            gpu_codec.codec_started = true;
        }
        if finalize || hit_eos {
            gpu_codec.codec_started = false;
        }

        Ok(RenderedWaveform {
            pcm_24k,
            sample_rate: self.sample_rate,
            content_frames,
            hit_eos,
            codes,
            hiddens_f32,
        })
    }
}

impl WaveformPort for LiquidCodecWaveformAdapter {
    fn capabilities(&self) -> WaveformCapabilities {
        WaveformCapabilities {
            input_kind: WaveformInputKind::Codes,
            sample_rate: self.sample_rate,
        }
    }

    fn render_batch(
        &mut self,
        batch: &mut WaveformBatch<'_>,
    ) -> std::result::Result<RenderedWaveform, WaveformError> {
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if self.gpu_state.is_some() && matches!(batch.payload, BatchPayload::Gpu(_)) {
            return self.render_gpu_fused(batch);
        }

        let host = batch.materialize_host()?;
        let should_finalize = host.finalize || host.hit_eos;
        let pcm_24k = if !host.codes.is_empty() || (should_finalize && self.cpu_started) {
            self.codec
                .decode_stream(&host.codes, &mut self.cpu_stream, should_finalize)
                .map_err(|e| WaveformError::Synthesis(e.to_string()))?
        } else {
            Vec::new()
        };
        if !host.codes.is_empty() {
            self.cpu_started = true;
        }
        if should_finalize {
            self.cpu_started = false;
        }
        Ok(RenderedWaveform {
            pcm_24k,
            sample_rate: self.sample_rate,
            content_frames: host.content_frames,
            hit_eos: host.hit_eos,
            codes: host.codes.clone(),
            hiddens_f32: Vec::new(),
        })
    }

    fn reset(&mut self, _next_epoch: StreamEpoch) -> std::result::Result<(), WaveformError> {
        self.cpu_stream = self.codec.new_stream();
        self.cpu_started = false;
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if let Some(gpu) = &mut self.gpu_state {
            gpu.reset(&self.codec);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Shared Core Weights (`SpeechSynthCore`)
// ---------------------------------------------------------------------------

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
            device,
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            packed_depth_embs,
        })
    }

    pub(crate) fn liquid_codec_waveform(&self) -> LiquidCodecWaveformAdapter {
        LiquidCodecWaveformAdapter::new(&self.codec, self.num_codebooks, self.device.clone())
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

    fn validate_steering(&self, steering: &LatentSteering) -> Result<()> {
        let check_tensor = |t: &Tensor<2>, label: &str| -> Result<()> {
            if t.dims() != [1, self.text_hidden_size] {
                return Err(Error::Config(format!(
                    "invalid LatentSteering {label} shape {:?}, expected [1, {}]",
                    t.dims(),
                    self.text_hidden_size
                )));
            }
            if t.device() != self.device {
                return Err(Error::Config(format!(
                    "LatentSteering {label} device mismatch: got {:?}, expected {:?}",
                    t.device(),
                    self.device
                )));
            }
            let vals = t
                .clone()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Config(format!("read LatentSteering {label}: {e}")))?;
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(Error::Config(format!(
                    "LatentSteering {label} contains non-finite values"
                )));
            }
            Ok(())
        };
        match steering {
            LatentSteering::ResidualAdd { delta, .. } => check_tensor(delta, "delta"),
            LatentSteering::DiagonalAffine { scale, bias, .. } => {
                check_tensor(scale, "scale")?;
                check_tensor(bias, "bias")
            }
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
        if let Some(steering) = &cfg.steering {
            self.validate_steering(steering)?;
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

// ---------------------------------------------------------------------------
// DepthDecoder State (`Cpu` / `Gpu`)
// ---------------------------------------------------------------------------

/// Portable CPU reference DepthDecoder + pending/deferred frame state (`Device::flex()`).
struct CpuDepthState {
    history: VecDeque<Vec<u32>>,
    eos_latched: bool,
    pending_codes: Vec<Vec<u32>>,
    pending_steered_hiddens: Vec<Tensor<2>>,
    pending_raw_hiddens: Vec<Tensor<2>>,
    deferred_codes: Vec<Vec<u32>>,
    deferred_steered_hiddens: Vec<Tensor<2>>,
}

impl CpuDepthState {
    fn new() -> Self {
        Self {
            history: VecDeque::new(),
            eos_latched: false,
            pending_codes: Vec::new(),
            pending_steered_hiddens: Vec::new(),
            pending_raw_hiddens: Vec::new(),
            deferred_codes: Vec::new(),
            deferred_steered_hiddens: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.history.clear();
        self.eos_latched = false;
        self.pending_codes.clear();
        self.pending_steered_hiddens.clear();
        self.pending_raw_hiddens.clear();
        self.deferred_codes.clear();
        self.deferred_steered_hiddens.clear();
    }
}

/// GPU-resident fused MaskGIT + pending/deferred handle state (`Metal` / `Wgpu`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
struct GpuDepthState {
    rep_counts: Tensor<2>,
    rep_ring: Tensor<2>,
    stream_flags: Tensor<1>,
    pending_gpu_codes: Vec<Tensor<1>>,
    pending_steered_hiddens: Vec<Tensor<2>>,
    pending_raw_hiddens: Vec<Tensor<2>>,
    deferred_gpu_codes: Vec<Tensor<1>>,
    deferred_steered_hiddens: Vec<Tensor<2>>,
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
impl GpuDepthState {
    fn new(core: &SpeechSynthCore, rep_window: usize) -> Self {
        let ring_rows = rep_window.max(1);
        Self {
            rep_counts: Tensor::<2>::zeros([core.num_codebooks, core.codebook_size], &core.device)
                .cast(FloatDType::F32),
            rep_ring: Tensor::<2>::zeros([ring_rows, core.num_codebooks], &core.device)
                .cast(FloatDType::F32),
            stream_flags: Tensor::<1>::zeros([speech_synth_metal::STREAM_FLAGS_LEN], &core.device)
                .cast(FloatDType::F32),
            pending_gpu_codes: Vec::new(),
            pending_steered_hiddens: Vec::new(),
            pending_raw_hiddens: Vec::new(),
            deferred_gpu_codes: Vec::new(),
            deferred_steered_hiddens: Vec::new(),
        }
    }

    fn reset(&mut self, core: &SpeechSynthCore, rep_window: usize) {
        *self = Self::new(core, rep_window);
    }
}

enum DepthAdapterState {
    Cpu(CpuDepthState),
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    Gpu(Box<GpuDepthState>),
}

struct DeferredDrain {
    hit_eos: bool,
    content_frames: usize,
    codes: Vec<Vec<u32>>,
    hiddens_f32: Vec<f32>,
}

/// Deep 3-entry-point speech synthesis stream (`'static`, zero duplex coupling).
///
/// Runtime interface:
/// - [`Self::push_hidden`]: GPU 3-pass MaskGIT + optional [`LatentSteering`] + codebook feedback
///   embedding (**0 GPU->CPU syncs** across all adapters)
/// - [`Self::flush`]: waveform synthesis via [`WaveformPort`] with centralized
///   [`PcmMode::Deferred`] accumulation and finite-PCM validation (**<= 1 GPU->CPU sync**)
/// - [`Self::reset`]: instant state clear / config update (**0 GPU->CPU syncs**)
/// - `Drop`: infallibly calls [`WaveformPort::abort`] if frames were pushed/rendered and the
///   utterance was not finalized (barge-in safe by construction).
pub struct SpeechSynthStream {
    core: Arc<SpeechSynthCore>,
    cfg: SynthStreamConfig,
    rng: SplitMix64,
    depth_state: DepthAdapterState,
    waveform: Box<dyn WaveformPort>,
    epoch: StreamEpoch,
    codec_started: bool,
    finished: bool,
    known_eos: bool,
    deferred_undecoded: bool,
    has_pushed_or_rendered: bool,
    utterance_finalized: bool,
}

impl Drop for SpeechSynthStream {
    fn drop(&mut self) {
        if self.has_pushed_or_rendered && !self.utterance_finalized {
            self.waveform.abort(self.epoch);
        }
    }
}

impl SpeechSynthStream {
    pub(crate) fn from_core(core: Arc<SpeechSynthCore>, cfg: SynthStreamConfig) -> Result<Self> {
        let waveform = Box::new(core.liquid_codec_waveform());
        Self::from_core_with(core, cfg, waveform)
    }

    pub(crate) fn from_core_with(
        core: Arc<SpeechSynthCore>,
        cfg: SynthStreamConfig,
        waveform: Box<dyn WaveformPort>,
    ) -> Result<Self> {
        core.validate_config(&cfg)?;
        let rng = SplitMix64::new(cfg.seed);
        let depth_state = if core.use_gpu_adapter() {
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            {
                DepthAdapterState::Gpu(Box::new(GpuDepthState::new(&core, cfg.repetition_window)))
            }
            #[cfg(not(any(feature = "wgpu", feature = "metal")))]
            {
                DepthAdapterState::Cpu(CpuDepthState::new())
            }
        } else {
            DepthAdapterState::Cpu(CpuDepthState::new())
        };
        Ok(Self {
            core,
            cfg,
            rng,
            depth_state,
            waveform,
            epoch: StreamEpoch(0),
            codec_started: false,
            finished: false,
            known_eos: false,
            deferred_undecoded: false,
            has_pushed_or_rendered: false,
            utterance_finalized: false,
        })
    }

    /// Construct a standalone `SpeechSynthStream` directly from `DepthDecoder`, `Codec`, and
    /// `codebook_embedding` using the default in-process [`LiquidCodecWaveformAdapter`].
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

    /// Construct a standalone `SpeechSynthStream` backed by a custom [`WaveformPort`] adapter
    /// (useful for synthetic fixtures, `FailOpenWaveformAdapter`, and cross-adapter contract tests).
    pub fn from_parts_with(
        depth: &DepthDecoder,
        codec: &Codec,
        codebook_embedding: Embedding,
        maskgit_schedule: Vec<usize>,
        audio_eos_code: u32,
        cfg: SynthStreamConfig,
        waveform: Box<dyn WaveformPort>,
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
        Self::from_core_with(core, cfg, waveform)
    }

    /// Current monotonic stream epoch scoped to this stream instance.
    pub fn epoch(&self) -> StreamEpoch {
        self.epoch
    }

    /// Entry point 1: push one language backbone hidden state `[1, 1, text_hidden]`, execute
    /// 3-pass MaskGIT with hoisted `depth_linear` and selective codebook projections, apply
    /// optional exit-side [`LatentSteering`], and return the summed codebook embedding
    /// `[1, 1, text_hidden]` for the next language step.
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
        let hidden_raw = hidden.reshape([1, self.core.text_hidden_size]);

        let caps = self.waveform.capabilities();
        let need_waveform_hidden = matches!(
            caps.input_kind,
            WaveformInputKind::Hidden | WaveformInputKind::CodesAndHidden
        );
        let need_steered_buf =
            need_waveform_hidden || self.cfg.hidden_probe == HiddenProbeMode::Steered;
        let need_raw_buf = self.cfg.hidden_probe == HiddenProbeMode::Raw;

        let (depth_hidden, waveform_hidden_opt, raw_hidden_opt) =
            if let Some(steering) = &self.cfg.steering {
                let steered = steering.apply(hidden_raw.clone());
                let depth_h = if steering.apply_to_depth() {
                    steered.clone()
                } else {
                    hidden_raw.clone()
                };
                (
                    depth_h,
                    need_steered_buf.then_some(steered),
                    need_raw_buf.then_some(hidden_raw),
                )
            } else {
                let steered_opt = need_steered_buf.then(|| hidden_raw.clone());
                let raw_opt = need_raw_buf.then(|| hidden_raw.clone());
                (hidden_raw, steered_opt, raw_opt)
            };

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

        self.has_pushed_or_rendered = true;
        self.utterance_finalized = false;

        match &mut self.depth_state {
            DepthAdapterState::Cpu(cpu) => Self::push_hidden_cpu(
                &self.core,
                &self.cfg,
                cpu,
                depth_hidden,
                waveform_hidden_opt,
                raw_hidden_opt,
                &order,
                &draws,
            ),
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            DepthAdapterState::Gpu(gpu) => Self::push_hidden_gpu(
                &self.core,
                &self.cfg,
                gpu,
                depth_hidden,
                waveform_hidden_opt,
                raw_hidden_opt,
                &order,
                &draws,
            ),
        }
    }

    /// Entry point 2: flush all pending frames since the previous `flush`, delegating waveform
    /// rendering to [`WaveformPort`] (with centralized [`PcmMode::Deferred`] accumulation and
    /// finite-PCM validation) in at most **1 GPU->CPU sync** in `Streaming` mode.
    pub fn flush(&mut self, finalize: bool) -> Result<SynthChunk> {
        let sample_rate = self.waveform.capabilities().sample_rate;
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
                hiddens_f32: Vec::new(),
            });
        }

        match self.cfg.pcm_mode {
            PcmMode::Streaming => self.flush_streaming(finalize),
            PcmMode::Deferred => self.flush_deferred(finalize),
        }
    }

    /// Entry point 3: immediately clear all synthesis state (repetition history, pending/deferred
    /// buffers, EOS latch, and [`WaveformPort`] causal/OLA state) with **0 GPU->CPU syncs** (when
    /// `next_config` has `steering: None`) and no weight reallocation.
    pub fn reset(&mut self, next_config: Option<SynthStreamConfig>) -> Result<()> {
        if let Some(cfg) = next_config {
            self.core.validate_config(&cfg)?;
            self.cfg = cfg;
        }
        self.rng = SplitMix64::new(self.cfg.seed);
        self.epoch = StreamEpoch(self.epoch.0.saturating_add(1));
        self.codec_started = false;
        self.finished = false;
        self.known_eos = false;
        self.deferred_undecoded = false;
        self.has_pushed_or_rendered = false;
        self.utterance_finalized = false;
        match &mut self.depth_state {
            DepthAdapterState::Cpu(cpu) => cpu.reset(),
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            DepthAdapterState::Gpu(gpu) => gpu.reset(&self.core, self.cfg.repetition_window),
        }
        self.waveform.reset(self.epoch).map_err(Error::from)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Streaming Flush (Non-destructive commit ordering for FailOpen retry)
    // -----------------------------------------------------------------------

    fn flush_streaming(&mut self, finalize: bool) -> Result<SynthChunk> {
        let caps = self.waveform.capabilities();
        let sample_rate = caps.sample_rate;
        let k_frames = self.pending_len();
        let cpu_hit_eos = match &self.depth_state {
            DepthAdapterState::Cpu(cpu) => cpu.eos_latched,
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            DepthAdapterState::Gpu(_) => false,
        };

        if k_frames == 0 && !cpu_hit_eos && !finalize {
            return Ok(SynthChunk {
                pcm_24k: Vec::new(),
                sample_rate,
                content_frames: 0,
                hit_eos: false,
                codes: Vec::new(),
                hiddens_f32: Vec::new(),
            });
        }
        if k_frames == 0 && finalize && !self.codec_started && !cpu_hit_eos {
            self.finished = true;
            self.utterance_finalized = true;
            return Ok(SynthChunk {
                pcm_24k: Vec::new(),
                sample_rate,
                content_frames: 0,
                hit_eos: self.known_eos,
                codes: Vec::new(),
                hiddens_f32: Vec::new(),
            });
        }

        #[cfg(any(feature = "wgpu", feature = "metal"))]
        let want_codes_for_host = matches!(
            caps.input_kind,
            WaveformInputKind::Codes | WaveformInputKind::CodesAndHidden
        );
        let want_hiddens_for_host = matches!(
            caps.input_kind,
            WaveformInputKind::Hidden | WaveformInputKind::CodesAndHidden
        );
        let probe_mode = self.cfg.hidden_probe;
        let emit_codes = self.cfg.emit_codes;
        let epoch = self.epoch;
        let known_eos = self.known_eos;
        let num_codebooks = self.core.num_codebooks;
        let text_hidden_size = self.core.text_hidden_size;

        // Build non-destructive batch borrowing pending GPU/CPU buffers + un-reset stream_flags.
        let (render_res, probe_from_batch) = {
            let mut batch = match &self.depth_state {
                DepthAdapterState::Cpu(cpu) => {
                    let probe_slice = match probe_mode {
                        HiddenProbeMode::Off => &[][..],
                        HiddenProbeMode::Raw => cpu.pending_raw_hiddens.as_slice(),
                        HiddenProbeMode::Steered => cpu.pending_steered_hiddens.as_slice(),
                    };
                    WaveformBatch {
                        epoch,
                        finalize,
                        known_eos,
                        payload: BatchPayload::Cpu(CpuBatchPayload {
                            pending_codes: cpu.pending_codes.as_slice(),
                            pending_steered_hiddens: cpu.pending_steered_hiddens.as_slice(),
                            pending_probe_hiddens: probe_slice,
                            hit_eos: cpu.eos_latched,
                            text_hidden_size,
                            probe_mode,
                            want_hiddens_for_host,
                        }),
                        host_cache: None,
                        probe_hiddens_host: None,
                    }
                }
                #[cfg(any(feature = "wgpu", feature = "metal"))]
                DepthAdapterState::Gpu(gpu) => {
                    let (probe_slice, probe_matches_steered) = match probe_mode {
                        HiddenProbeMode::Off => (&[][..], false),
                        HiddenProbeMode::Raw => (gpu.pending_raw_hiddens.as_slice(), false),
                        HiddenProbeMode::Steered => (gpu.pending_steered_hiddens.as_slice(), true),
                    };
                    WaveformBatch {
                        epoch,
                        finalize,
                        known_eos,
                        payload: BatchPayload::Gpu(GpuBatchPayload {
                            pending_codes: gpu.pending_gpu_codes.as_slice(),
                            pending_steered_hiddens: gpu.pending_steered_hiddens.as_slice(),
                            pending_probe_hiddens: probe_slice,
                            stream_flags: &gpu.stream_flags,
                            num_codebooks,
                            text_hidden_size,
                            emit_codes,
                            want_codes_for_host,
                            want_hiddens_for_host,
                            probe_mode,
                            probe_matches_steered,
                        }),
                        host_cache: None,
                        probe_hiddens_host: None,
                    }
                }
            };

            let res = self.waveform.render_batch(&mut batch);
            let probe = batch.take_probe_hiddens();
            (res, probe)
        };

        // Match render_res FIRST so GPU stream_flags is reset ONLY on Ok and terminal errors are
        // never masked by a secondary commit error.
        let rendered = match render_res {
            Ok(r) => {
                self.clear_pending_and_commit_flags()?;
                r
            }
            Err(err) => {
                self.clear_pending_buffers_only();
                self.finished = true;
                self.utterance_finalized = true;
                if !matches!(err, WaveformError::Depth(_)) {
                    self.waveform.abort(self.epoch);
                }
                return Err(err.into());
            }
        };

        // Central finite-PCM validation across ALL adapters.
        if rendered.pcm_24k.iter().any(|v| !v.is_finite()) {
            self.finished = true;
            self.utterance_finalized = true;
            self.waveform.abort(self.epoch);
            return Err(Error::Audio("non-finite codec waveform".into()));
        }

        let hit_eos = rendered.hit_eos;
        let content_frames = rendered.content_frames;

        if content_frames > 0 {
            self.codec_started = true;
            self.has_pushed_or_rendered = true;
        }
        if finalize || hit_eos {
            self.finished = true;
            self.known_eos = hit_eos;
            self.utterance_finalized = true;
        }

        let codes = if emit_codes {
            let mut out = rendered.codes;
            out.truncate(content_frames);
            if hit_eos {
                out.push(vec![self.core.audio_eos_code; num_codebooks]);
            }
            out
        } else {
            Vec::new()
        };

        let hiddens_f32 = if probe_mode != HiddenProbeMode::Off {
            let mut h = if !rendered.hiddens_f32.is_empty() {
                rendered.hiddens_f32
            } else {
                probe_from_batch
            };
            h.truncate(content_frames * text_hidden_size);
            h
        } else {
            Vec::new()
        };

        Ok(SynthChunk {
            pcm_24k: rendered.pcm_24k,
            sample_rate: rendered.sample_rate,
            content_frames,
            hit_eos,
            codes,
            hiddens_f32,
        })
    }

    // -----------------------------------------------------------------------
    // Centralized `PcmMode::Deferred` Buffering (shared by ALL WaveformPorts!)
    // -----------------------------------------------------------------------

    fn flush_deferred(&mut self, finalize: bool) -> Result<SynthChunk> {
        let sample_rate = self.waveform.capabilities().sample_rate;
        let drained = self.drain_pending_into_deferred()?;

        if !finalize {
            if drained.hit_eos {
                self.finished = true;
                self.known_eos = true;
                self.deferred_undecoded = !self.deferred_is_empty();
                if !self.deferred_undecoded {
                    self.utterance_finalized = true;
                }
            }
            return Ok(SynthChunk {
                pcm_24k: Vec::new(),
                sample_rate,
                content_frames: drained.content_frames,
                hit_eos: drained.hit_eos,
                codes: drained.codes,
                hiddens_f32: drained.hiddens_f32,
            });
        }

        // Finalize: deliver all accumulated valid pre-EOS frames to WaveformPort in ONE batch!
        self.finished = true;
        self.known_eos = drained.hit_eos;
        self.deferred_undecoded = false;
        let mut batch_chunk = self.render_deferred_batch()?;
        batch_chunk.content_frames = drained.content_frames;
        batch_chunk.hit_eos = drained.hit_eos;
        batch_chunk.codes = drained.codes;
        batch_chunk.hiddens_f32 = drained.hiddens_f32;
        Ok(batch_chunk)
    }

    fn flush_deferred_only(&mut self) -> Result<SynthChunk> {
        self.deferred_undecoded = false;
        self.render_deferred_batch()
    }

    fn drain_pending_into_deferred(&mut self) -> Result<DeferredDrain> {
        let emit_codes = self.cfg.emit_codes;
        let probe_mode = self.cfg.hidden_probe;
        let n = self.core.num_codebooks;
        let hidden_dim = self.core.text_hidden_size;

        match &mut self.depth_state {
            DepthAdapterState::Cpu(cpu) => {
                let hit_eos = cpu.eos_latched;
                let frames = std::mem::take(&mut cpu.pending_codes);
                let steered = std::mem::take(&mut cpu.pending_steered_hiddens);
                let raw = std::mem::take(&mut cpu.pending_raw_hiddens);
                let content_frames = frames.len();

                let hiddens_f32 = match probe_mode {
                    HiddenProbeMode::Off => Vec::new(),
                    HiddenProbeMode::Raw => flatten_host_tensors(&raw, content_frames, hidden_dim)
                        .map_err(Error::from)?,
                    HiddenProbeMode::Steered => {
                        flatten_host_tensors(&steered, content_frames, hidden_dim)
                            .map_err(Error::from)?
                    }
                };
                let codes = if emit_codes {
                    let mut out = frames.clone();
                    if hit_eos {
                        out.push(vec![self.core.audio_eos_code; n]);
                    }
                    out
                } else {
                    Vec::new()
                };

                cpu.deferred_codes.extend(frames);
                cpu.deferred_steered_hiddens.extend(steered);
                Ok(DeferredDrain {
                    hit_eos,
                    content_frames,
                    codes,
                    hiddens_f32,
                })
            }
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            DepthAdapterState::Gpu(gpu) => {
                let pending_codes = std::mem::take(&mut gpu.pending_gpu_codes);
                let pending_steered = std::mem::take(&mut gpu.pending_steered_hiddens);
                let pending_raw = std::mem::take(&mut gpu.pending_raw_hiddens);
                let k_frames = pending_codes.len();
                if k_frames == 0 {
                    return Ok(DeferredDrain {
                        hit_eos: self.known_eos,
                        content_frames: 0,
                        codes: Vec::new(),
                        hiddens_f32: Vec::new(),
                    });
                }

                let batch_codes = Tensor::stack::<2>(pending_codes.clone(), 0);
                let header_t = speech_synth_metal::try_pack_deferred_header(
                    &gpu.stream_flags,
                    &batch_codes,
                    k_frames,
                    n,
                    emit_codes,
                )
                .ok_or_else(|| Error::Inference("GPU pack_deferred_header unavailable".into()))?;

                let probe_tensors = match probe_mode {
                    HiddenProbeMode::Off => &[][..],
                    HiddenProbeMode::Raw => pending_raw.as_slice(),
                    HiddenProbeMode::Steered => pending_steered.as_slice(),
                };
                let want_probe = probe_mode != HiddenProbeMode::Off && !probe_tensors.is_empty();
                let header_len = header_t.dims()[0];
                let full_t = if want_probe {
                    let flat = Tensor::cat(probe_tensors.to_vec(), 0)
                        .cast(FloatDType::F32)
                        .reshape([k_frames * hidden_dim]);
                    Tensor::cat(vec![header_t, flat], 0)
                } else {
                    header_t
                };

                record_gpu_readback();
                let packed = full_t
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .map_err(|e| Error::Inference(format!("read deferred header: {e}")))?;

                gpu.stream_flags = speech_synth_metal::try_reset_pending_count(&gpu.stream_flags)
                    .ok_or_else(|| {
                    Error::Inference("GPU reset_pending_count unavailable".into())
                })?;

                let hit_eos = packed[0] > 0.5;
                let content_frames = (packed[1].round() as usize).min(k_frames);
                let depth_err = packed[3] > 0.5;
                if depth_err {
                    self.finished = true;
                    self.utterance_finalized = true;
                    return Err(Error::Inference(
                        "invalid speech code logits or sampling probabilities".into(),
                    ));
                }

                for frame_t in pending_codes.into_iter().take(content_frames) {
                    gpu.deferred_gpu_codes.push(frame_t);
                }
                for h_t in pending_steered.into_iter().take(content_frames) {
                    gpu.deferred_steered_hiddens.push(h_t);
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

                let hiddens_f32 = if want_probe {
                    let elems = content_frames * hidden_dim;
                    packed[header_len..header_len + elems].to_vec()
                } else {
                    Vec::new()
                };

                Ok(DeferredDrain {
                    hit_eos,
                    content_frames,
                    codes,
                    hiddens_f32,
                })
            }
        }
    }

    fn render_deferred_batch(&mut self) -> Result<SynthChunk> {
        let caps = self.waveform.capabilities();
        let sample_rate = caps.sample_rate;
        if self.deferred_is_empty() {
            self.utterance_finalized = true;
            return Ok(SynthChunk {
                pcm_24k: Vec::new(),
                sample_rate,
                content_frames: 0,
                hit_eos: self.known_eos,
                codes: Vec::new(),
                hiddens_f32: Vec::new(),
            });
        }

        #[cfg(any(feature = "wgpu", feature = "metal"))]
        let want_codes_for_host = matches!(
            caps.input_kind,
            WaveformInputKind::Codes | WaveformInputKind::CodesAndHidden
        );
        let want_hiddens_for_host = matches!(
            caps.input_kind,
            WaveformInputKind::Hidden | WaveformInputKind::CodesAndHidden
        );
        let epoch = self.epoch;
        let known_eos = self.known_eos;
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        let num_codebooks = self.core.num_codebooks;
        let text_hidden_size = self.core.text_hidden_size;

        let render_res = match &mut self.depth_state {
            DepthAdapterState::Cpu(cpu) => {
                let all_codes = std::mem::take(&mut cpu.deferred_codes);
                let all_hiddens = std::mem::take(&mut cpu.deferred_steered_hiddens);
                let mut batch = WaveformBatch {
                    epoch,
                    finalize: true,
                    known_eos,
                    payload: BatchPayload::Cpu(CpuBatchPayload {
                        pending_codes: all_codes.as_slice(),
                        pending_steered_hiddens: all_hiddens.as_slice(),
                        pending_probe_hiddens: &[],
                        hit_eos: known_eos,
                        text_hidden_size,
                        probe_mode: HiddenProbeMode::Off,
                        want_hiddens_for_host,
                    }),
                    host_cache: None,
                    probe_hiddens_host: None,
                };
                self.waveform.render_batch(&mut batch)
            }
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            DepthAdapterState::Gpu(gpu) => {
                let all_codes = std::mem::take(&mut gpu.deferred_gpu_codes);
                let all_hiddens = std::mem::take(&mut gpu.deferred_steered_hiddens);
                let total_frames = all_codes.len();
                let batch_flags = Tensor::<1>::from_data(
                    TensorData::new(
                        vec![0.0_f32, total_frames as f32, 0.0, 0.0, 0.0],
                        [speech_synth_metal::STREAM_FLAGS_LEN],
                    ),
                    &self.core.device,
                )
                .cast(FloatDType::F32);
                let mut batch = WaveformBatch {
                    epoch,
                    finalize: true,
                    known_eos,
                    payload: BatchPayload::Gpu(GpuBatchPayload {
                        pending_codes: all_codes.as_slice(),
                        pending_steered_hiddens: all_hiddens.as_slice(),
                        pending_probe_hiddens: &[],
                        stream_flags: &batch_flags,
                        num_codebooks,
                        text_hidden_size,
                        emit_codes: false,
                        want_codes_for_host,
                        want_hiddens_for_host,
                        probe_mode: HiddenProbeMode::Off,
                        probe_matches_steered: false,
                    }),
                    host_cache: None,
                    probe_hiddens_host: None,
                };
                self.waveform.render_batch(&mut batch)
            }
        };

        self.utterance_finalized = true;
        let rendered = match render_res {
            Ok(r) => r,
            Err(err) => {
                if !matches!(err, WaveformError::Depth(_)) {
                    self.waveform.abort(self.epoch);
                }
                return Err(err.into());
            }
        };
        if rendered.pcm_24k.iter().any(|v| !v.is_finite()) {
            self.waveform.abort(self.epoch);
            return Err(Error::Audio("non-finite codec waveform".into()));
        }
        Ok(SynthChunk {
            pcm_24k: rendered.pcm_24k,
            sample_rate: rendered.sample_rate,
            content_frames: 0,
            hit_eos: self.known_eos,
            codes: Vec::new(),
            hiddens_f32: Vec::new(),
        })
    }

    fn pending_len(&self) -> usize {
        match &self.depth_state {
            DepthAdapterState::Cpu(cpu) => cpu.pending_codes.len(),
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            DepthAdapterState::Gpu(gpu) => gpu.pending_gpu_codes.len(),
        }
    }

    fn deferred_is_empty(&self) -> bool {
        match &self.depth_state {
            DepthAdapterState::Cpu(cpu) => cpu.deferred_codes.is_empty(),
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            DepthAdapterState::Gpu(gpu) => gpu.deferred_gpu_codes.is_empty(),
        }
    }

    fn clear_pending_buffers_only(&mut self) {
        match &mut self.depth_state {
            DepthAdapterState::Cpu(cpu) => {
                cpu.pending_codes.clear();
                cpu.pending_steered_hiddens.clear();
                cpu.pending_raw_hiddens.clear();
            }
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            DepthAdapterState::Gpu(gpu) => {
                gpu.pending_gpu_codes.clear();
                gpu.pending_steered_hiddens.clear();
                gpu.pending_raw_hiddens.clear();
            }
        }
    }

    fn clear_pending_and_commit_flags(&mut self) -> Result<()> {
        match &mut self.depth_state {
            DepthAdapterState::Cpu(cpu) => {
                cpu.pending_codes.clear();
                cpu.pending_steered_hiddens.clear();
                cpu.pending_raw_hiddens.clear();
            }
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            DepthAdapterState::Gpu(gpu) => {
                let had_pending = !gpu.pending_gpu_codes.is_empty();
                gpu.pending_gpu_codes.clear();
                gpu.pending_steered_hiddens.clear();
                gpu.pending_raw_hiddens.clear();
                if had_pending {
                    gpu.stream_flags =
                        speech_synth_metal::try_reset_pending_count(&gpu.stream_flags).ok_or_else(
                            || Error::Inference("GPU reset_pending_count unavailable".into()),
                        )?;
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Portable CPU Reference Depth Stage (`Device::flex()`)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn push_hidden_cpu(
        core: &SpeechSynthCore,
        cfg: &SynthStreamConfig,
        cpu: &mut CpuDepthState,
        depth_hidden: Tensor<2>,
        waveform_hidden: Option<Tensor<2>>,
        raw_hidden: Option<Tensor<2>>,
        order: &[usize],
        draws: &[f64],
    ) -> Result<Tensor<3>> {
        if cpu.eos_latched {
            let eos = vec![core.audio_eos_code; core.num_codebooks];
            return core.speech_frame_embedding_cpu(&eos);
        }
        let h_proj = core.depth.project_hidden(depth_hidden)?;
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
        cpu.pending_codes.push(codes.clone());
        if let Some(wh) = waveform_hidden {
            cpu.pending_steered_hiddens.push(wh);
        }
        if let Some(rh) = raw_hidden {
            cpu.pending_raw_hiddens.push(rh);
        }
        core.speech_frame_embedding_cpu(&codes)
    }

    // -----------------------------------------------------------------------
    // GPU Fused Depth Stage (`Metal` / `Wgpu` CubeCL)
    // -----------------------------------------------------------------------

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    #[allow(clippy::too_many_arguments)]
    fn push_hidden_gpu(
        core: &SpeechSynthCore,
        cfg: &SynthStreamConfig,
        gpu: &mut GpuDepthState,
        depth_hidden: Tensor<2>,
        waveform_hidden: Option<Tensor<2>>,
        raw_hidden: Option<Tensor<2>>,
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
        let h_proj = core.depth.project_hidden(depth_hidden)?;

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
        if let Some(wh) = waveform_hidden {
            gpu.pending_steered_hiddens.push(wh);
        }
        if let Some(rh) = raw_hidden {
            gpu.pending_raw_hiddens.push(rh);
        }
        Ok(next_emb)
    }
}
