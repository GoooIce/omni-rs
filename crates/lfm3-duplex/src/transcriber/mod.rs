//! Wave 2B M4 parallel streaming ASR sidecar deep module (`TurnTranscriberPort`).
//!
//! Narrow 3-entry-point port isolating real-time user speech transcription from the 2B
//! `lfm3-duplex-p1a-gpu` front-model worker thread:
//! 1. [`TurnTranscriberPort::push_user_pcm`] — stream 16 kHz mono PCM during `LISTENING` and
//!    finalize at `SPEAK_ONSET` / `PRE_SPEAK_ROUTE_ONSET` (`is_utterance_end = true`).
//! 2. [`TurnTranscriberPort::cancel_epoch`] — immediately drop/interrupt any in-flight or queued
//!    work at or before `turn_epoch` on hard barge-in or session reset.
//! 3. [`TurnTranscriberPort::subscribe`] — subscribe to partial and final
//!    [`TranscriptReadyEvent`] notifications routed into [`crate::turn_core::TurnStateCore`].
//!
//! Four production/test adapters implement this seam:
//! - [`SubprocessR2t2AsrAdapter`]: runs `omni-r2t2` (Confucius4-R2T2) in a dedicated OS child
//!   process (`lfm3-duplex asr-sidecar-worker`) with its own independent Metal `MTLCommandQueue`
//!   and Burn/CubeCL client, eliminating shared-GPU queue contention (default on Metal/WGPU).
//! - [`ParallelR2t2AsrAdapter`]: runs `omni-r2t2` (Confucius4-R2T2) on a dedicated background
//!   OS thread (`lfm3-duplex-r2t2-asr`) using CPU (`burn/flex`, zero Metal GPU contention) or an
//!   in-process compiled backend.
//! - [`LegacyFrontModelAsrAdapter`]: zero-configuration fallback keeping existing
//!   `SessionAction::RunPostTurnAsr` behavior with zero overhead.
//! - [`ScriptedTestTranscriberAdapter`]: deterministic in-memory adapter supporting both
//!   synchronous (`try_recv`) and asynchronous (`recv().await`) contract tests with identical
//!   epoch-cancellation semantics.

pub mod subprocess;
pub mod wire;

use std::{
    collections::{BTreeMap, VecDeque},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc as std_mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use burn::tensor::Device;
use omni_r2t2::{
    Model as R2t2Model, Precision as R2t2Precision, Session as R2t2Session, StreamConfig,
    TextPostprocess,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc as tokio_mpsc;

use crate::{
    error::{DuplexError, Result},
    live_session::LiveUserTranscript,
    protocol::AUDIO_IN_SAMPLE_RATE,
    turn_core::{TranscriptSource, TurnEpoch},
};

#[cfg(feature = "native")]
pub use subprocess::run_r2t2_sidecar_worker;
pub use subprocess::{MockSidecarOptions, SubprocessR2t2AsrAdapter};

/// Dedicated background OS thread name for [`ParallelR2t2AsrAdapter`] and the child worker loop.
/// Strictly distinct from `lfm3-duplex-p1a-gpu` so R2T2 never blocks the 2B GPU loop.
pub const R2T2_ASR_WORKER_THREAD_NAME: &str = "lfm3-duplex-r2t2-asr";

/// Default bounded wait (ms) before [`crate::turn_core::TurnStateCore`] fails open from the
/// parallel ASR sidecar back to front-model `RunPostTurnAsr`.
pub const DEFAULT_SIDECAR_ASR_TIMEOUT_MS: u64 = 250;

/// Default bounded startup timeout for the `Init -> Ready` handshake of
/// [`SubprocessR2t2AsrAdapter`] (generous enough for cold Metal F16 model load + real-speech
/// shader compilation warmup while guaranteeing startup never hangs indefinitely).
pub const DEFAULT_SIDECAR_STARTUP_TIMEOUT: Duration = Duration::from_secs(120);

/// Receiver type returned by [`TurnTranscriberPort::subscribe`].
///
/// Supports both async `.recv().await` inside `tokio::select!` and synchronous `.try_recv()`
/// inside deterministic `TurnStateCore` tests without losing bursts to ring-buffer lag.
pub type TranscriptReceiver = tokio_mpsc::UnboundedReceiver<TranscriptReadyEvent>;

/// Streaming partial or final user transcript event emitted by a [`TurnTranscriberPort`].
#[derive(Clone, Debug)]
pub struct TranscriptReadyEvent {
    pub turn_id: u64,
    pub turn_epoch: TurnEpoch,
    pub source: TranscriptSource,
    pub transcript: LiveUserTranscript,
}

/// Narrow 3-entry-point seam for parallel user speech transcription.
pub trait TurnTranscriberPort: Send + Sync {
    /// Entry point 1: Feeds 16 kHz mono PCM samples for `(turn_id, turn_epoch)` during
    /// `LISTENING`. Setting `is_utterance_end = true` finalizes the current utterance and
    /// triggers emission of a final [`TranscriptReadyEvent`].
    fn push_user_pcm(
        &self,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        pcm_16k: &[f32],
        is_utterance_end: bool,
    );

    /// Entry point 2: Cancels all queued or in-flight transcription work with epoch
    /// `<= turn_epoch` (hard barge-in and session reset isolation).
    fn cancel_epoch(&self, turn_epoch: TurnEpoch);

    /// Entry point 3: Subscribes to [`TranscriptReadyEvent`] emissions.
    fn subscribe(&self) -> TranscriptReceiver;

    /// Reports whether the sidecar transport is healthy (defaults to `true`; degraded subprocess
    /// adapters return `false` so new sessions fail open immediately to front-model 2B ASR).
    fn is_healthy(&self) -> bool {
        true
    }
}

/// Shared subscriber fan-out helper pruning closed session receivers automatically.
#[derive(Default)]
pub(super) struct SubscriberHub {
    senders: Mutex<Vec<tokio_mpsc::UnboundedSender<TranscriptReadyEvent>>>,
}

impl SubscriberHub {
    pub(super) fn subscribe(&self) -> TranscriptReceiver {
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        if let Ok(mut guard) = self.senders.lock() {
            guard.retain(|s| !s.is_closed());
            guard.push(tx);
        }
        rx
    }

    pub(super) fn publish(&self, event: TranscriptReadyEvent) {
        if let Ok(mut guard) = self.senders.lock() {
            guard.retain(|tx| tx.send(event.clone()).is_ok());
        }
    }

    pub(super) fn close_all(&self) {
        if let Ok(mut guard) = self.senders.lock() {
            guard.clear();
        }
    }
}

/// Monotonic atomic epoch cancellation watermark (`0` = no epoch cancelled; `k` = epochs `< k`
/// i.e. `<= k - 1` are cancelled).
#[derive(Default)]
pub(super) struct EpochCancelWatermark {
    /// Stores `cancelled_through_epoch + 1`, or `0` when nothing has been cancelled yet.
    exclusive_floor: AtomicU64,
}

impl EpochCancelWatermark {
    pub(super) fn cancel_through(&self, epoch: TurnEpoch) {
        let next_floor = epoch.0.saturating_add(1);
        self.exclusive_floor.fetch_max(next_floor, Ordering::AcqRel);
    }

    #[inline]
    pub(super) fn is_cancelled(&self, epoch: TurnEpoch) -> bool {
        let floor = self.exclusive_floor.load(Ordering::Acquire);
        floor > 0 && epoch.0 < floor
    }

    #[inline]
    pub(super) fn cancelled_through(&self) -> Option<TurnEpoch> {
        let floor = self.exclusive_floor.load(Ordering::Acquire);
        floor.checked_sub(1).map(TurnEpoch)
    }
}

// ============================================================================
// Backend, Isolation Policy & Shared R2T2 Model Load / Warmup / Streaming Loop
// ============================================================================

/// Compute backend selection for R2T2 parallel streaming ASR sidecars.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "native", derive(clap::ValueEnum))]
pub enum R2t2SidecarBackend {
    /// Prefers CPU (`burn/flex`) whenever compiled so R2T2 never contends with the 2B Metal GPU
    /// queue; falls back to the compiled GPU backend.
    #[default]
    Auto,
    Cpu,
    Metal,
    Wgpu,
}

impl R2t2SidecarBackend {
    /// Resolves `(device, default_precision, backend_label)` for the compiled feature set.
    pub fn resolve(self) -> Result<(Device, R2t2Precision, &'static str)> {
        match self {
            Self::Auto => {
                #[cfg(feature = "cpu")]
                {
                    Ok((Device::flex(), R2t2Precision::F32, "cpu"))
                }
                #[cfg(all(not(feature = "cpu"), feature = "metal"))]
                {
                    Ok((omni_r2t2::metal_device(), R2t2Precision::F16, "metal"))
                }
                #[cfg(all(not(feature = "cpu"), not(feature = "metal"), feature = "wgpu"))]
                {
                    Ok((Device::wgpu(Default::default()), R2t2Precision::F16, "wgpu"))
                }
                #[cfg(all(not(feature = "cpu"), not(feature = "metal"), not(feature = "wgpu")))]
                {
                    Err(DuplexError::Protocol(
                        "no compute backend compiled for ParallelR2t2AsrAdapter".into(),
                    ))
                }
            }
            Self::Cpu => {
                #[cfg(feature = "cpu")]
                {
                    Ok((Device::flex(), R2t2Precision::F32, "cpu"))
                }
                #[cfg(not(feature = "cpu"))]
                {
                    Err(DuplexError::Protocol(
                        "R2T2 CPU sidecar requires the `cpu` feature (burn/flex)".into(),
                    ))
                }
            }
            Self::Metal => {
                #[cfg(feature = "metal")]
                {
                    Ok((omni_r2t2::metal_device(), R2t2Precision::F16, "metal"))
                }
                #[cfg(not(feature = "metal"))]
                {
                    Err(DuplexError::Protocol(
                        "R2T2 Metal sidecar requires the `metal` feature".into(),
                    ))
                }
            }
            Self::Wgpu => {
                #[cfg(any(feature = "wgpu", feature = "metal"))]
                {
                    Ok((Device::wgpu(Default::default()), R2t2Precision::F16, "wgpu"))
                }
                #[cfg(not(any(feature = "wgpu", feature = "metal")))]
                {
                    Err(DuplexError::Protocol(
                        "R2T2 WGPU sidecar requires the `wgpu` feature".into(),
                    ))
                }
            }
        }
    }

    /// Returns the default startup warmup policy (`true` on GPU backends so Metal/WGPU shaders
    /// compile before Turn 1; `false` on CPU where JIT warmup is unnecessary).
    pub fn default_warmup(self) -> bool {
        match self {
            Self::Cpu => false,
            Self::Metal | Self::Wgpu => true,
            Self::Auto => self
                .resolve()
                .map(|(_, _, label)| label != "cpu")
                .unwrap_or(false),
        }
    }
}

/// Process-isolation policy for `--asr-sidecar-model`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "native", derive(clap::ValueEnum))]
pub enum R2t2SidecarIsolation {
    /// Automatically isolates GPU backends (`metal` / `wgpu`) into a dedicated OS subprocess
    /// (`asr-sidecar-worker`) to eliminate shared CubeCL/Metal queue contention, while keeping
    /// `cpu` (`burn/flex`) in-process.
    #[default]
    Auto,
    /// Always run Confucius4-R2T2 inside a dedicated OS child process.
    Subprocess,
    /// Always run Confucius4-R2T2 in-process on a dedicated background OS thread.
    InProcess,
}

impl R2t2SidecarIsolation {
    /// Returns `true` when `self` resolves to [`SubprocessR2t2AsrAdapter`] for `backend`.
    pub fn resolves_to_subprocess(self, backend: R2t2SidecarBackend) -> bool {
        match self {
            Self::Subprocess => true,
            Self::InProcess => false,
            Self::Auto => match backend {
                R2t2SidecarBackend::Cpu => false,
                R2t2SidecarBackend::Metal | R2t2SidecarBackend::Wgpu => true,
                R2t2SidecarBackend::Auto => backend
                    .resolve()
                    .map(|(_, _, label)| label != "cpu")
                    .unwrap_or(false),
            },
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Subprocess => "subprocess",
            Self::InProcess => "in-process",
        }
    }
}

/// Configuration for loading [`ParallelR2t2AsrAdapter`] or [`SubprocessR2t2AsrAdapter`] from a
/// local Confucius4-R2T2 directory.
#[derive(Clone, Debug)]
pub struct R2t2SidecarConfig {
    pub model_dir: PathBuf,
    pub backend: R2t2SidecarBackend,
    pub precision: Option<R2t2Precision>,
    pub stream_config: StreamConfig,
    /// Run a throwaway `R2t2Session` warmup pass during load before advertising ready (defaults
    /// to `true` on GPU backends, `false` on CPU).
    pub warmup: bool,
    /// Optional 16 kHz mono speech PCM used for startup warmup so R2T2 exercises real
    /// autoregressive streaming decode + KV-cache truncation + `seq_q >= 128` Metal kernels
    /// before Cold Turn 1. When `None`, falls back to a deterministic speech-band synthetic signal.
    pub warmup_pcm_16k: Option<Vec<f32>>,
    /// Bounded wall-clock deadline for [`SubprocessR2t2AsrAdapter`] `Init -> Ready` handshake.
    pub startup_timeout: Duration,
}

impl R2t2SidecarConfig {
    /// Builds a low-latency 160 ms Chinese/English streaming configuration aligned with
    /// `lfm3-duplex`'s 160 ms chunk cadence.
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        let backend = R2t2SidecarBackend::Auto;
        Self {
            model_dir: model_dir.into(),
            backend,
            precision: None,
            stream_config: default_r2t2_sidecar_stream_config(),
            warmup: backend.default_warmup(),
            warmup_pcm_16k: None,
            startup_timeout: DEFAULT_SIDECAR_STARTUP_TIMEOUT,
        }
    }

    /// Selects the compute backend and updates `warmup` to that backend's default policy
    /// (`true` for GPU, `false` for CPU).
    pub fn with_backend(mut self, backend: R2t2SidecarBackend) -> Self {
        self.backend = backend;
        self.warmup = backend.default_warmup();
        self
    }

    /// Overrides the bounded `Init -> Ready` startup handshake timeout for
    /// [`SubprocessR2t2AsrAdapter`].
    pub fn with_startup_timeout(mut self, timeout: Duration) -> Self {
        self.startup_timeout = timeout;
        self
    }
}

/// Default streaming parameters for Confucius4-R2T2 parallel sidecar transcription.
///
/// Uses `language: Some("Chinese")` (aligned with `omni_r2t2::StreamConfig::default()`, supporting
/// Chinese/English code-switching without false non-Chinese language drift), `chunk_ms: 160`,
/// `lookahead_ms: 160`, `TextPostprocess::Official`, and `final_padding_ms: 160` for crisp
/// end-of-utterance finalization.
pub fn default_r2t2_sidecar_stream_config() -> StreamConfig {
    StreamConfig {
        chunk_ms: 160,
        lookahead_ms: 160,
        language: Some("Chinese".into()),
        context: String::new(),
        unfixed_tokens: 1,
        max_new_tokens: 4,
        final_max_tokens: 96,
        window_seconds: 16,
        max_context_tokens: 4096,
        reuse_cache: true,
        paged_attention: false,
        text_postprocess: TextPostprocess::Official,
        stable_tail_ms: 0,
        final_padding_ms: 160,
    }
}

/// Startup and observability metadata for R2T2 ASR sidecar adapters.
#[derive(Clone, Debug)]
pub struct R2t2SidecarStats {
    pub backend_label: &'static str,
    pub precision: R2t2Precision,
    pub load_ms: f64,
    pub warmup_ms: f64,
    pub warmup_tokens: usize,
    pub worker_thread_name: &'static str,
    pub isolation_label: &'static str,
    pub child_pid: Option<u32>,
}

pub(super) enum R2t2WorkerCmd {
    Push {
        turn_id: u64,
        turn_epoch: TurnEpoch,
        pcm_16k: Vec<f32>,
        is_utterance_end: bool,
    },
    CancelEpoch {
        turn_epoch: TurnEpoch,
    },
    Shutdown,
}

struct ActiveR2t2Turn {
    turn_id: u64,
    turn_epoch: TurnEpoch,
    session: R2t2Session,
    total_samples: usize,
    total_compute_ms: f64,
    total_generated_tokens: usize,
    captured_pcm_16k: Vec<f32>,
    last_partial_text: String,
    started_at: Instant,
}

pub(super) type ActiveStopSlot = Arc<Mutex<Option<(TurnEpoch, Arc<AtomicBool>)>>>;

#[cfg(feature = "native")]
pub(super) struct LoadedR2t2Model {
    pub model: Arc<R2t2Model>,
    pub backend_label: &'static str,
    pub precision: R2t2Precision,
    pub load_ms: f64,
    pub warmup_ms: f64,
    pub warmup_tokens: usize,
}

/// Shared Confucius4-R2T2 model loader + real-speech/synthetic warmup helper used identically by
/// in-process [`ParallelR2t2AsrAdapter`] and the isolated `asr-sidecar-worker` subprocess.
#[cfg(feature = "native")]
pub(super) fn load_and_warmup_r2t2(
    model_dir: &Path,
    backend: R2t2SidecarBackend,
    precision_override: Option<R2t2Precision>,
    stream_config: &StreamConfig,
    run_warmup: bool,
    warmup_pcm_16k: Option<Vec<f32>>,
) -> Result<LoadedR2t2Model> {
    let (device, default_precision, backend_label) = backend.resolve()?;
    let precision = match backend_label {
        "cpu" => R2t2Precision::F32,
        _ => precision_override.unwrap_or(default_precision),
    };
    precision
        .validate_device(&device)
        .map_err(|e| DuplexError::Protocol(format!("R2T2 sidecar device validation: {e}")))?;

    let t0 = Instant::now();
    let loaded = Arc::new(
        R2t2Model::from_directory(model_dir, precision, &device).map_err(|e| {
            DuplexError::Protocol(format!(
                "load Confucius4-R2T2 from {}: {e}",
                model_dir.display()
            ))
        })?,
    );
    device
        .sync()
        .map_err(|e| DuplexError::Protocol(format!("sync Confucius4-R2T2 device: {e:?}")))?;
    stream_config
        .validate(loaded.config())
        .map_err(|e| DuplexError::Protocol(format!("invalid R2T2 stream config: {e}")))?;
    let load_ms = round1(t0.elapsed().as_secs_f64() * 1000.0);

    let (warmup_ms, warmup_tokens) = if run_warmup {
        let wt0 = Instant::now();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .map_err(|e| {
                DuplexError::Protocol(format!(
                    "build warmup tokio runtime for Confucius4-R2T2 failed: {e}"
                ))
            })?;
        let mut session = R2t2Session::new(Arc::clone(&loaded), stream_config.clone())
            .map_err(|e| DuplexError::Protocol(format!("create R2T2 warmup session: {e}")))?;

        // Stream >= 8.32 s (52 x 160 ms chunks) of real speech PCM (when provided, e.g. V19
        // pre-warmed Mandarin clips resampled to 16 kHz) + finish() so the Conformer encoder,
        // >= 128-query Metal F16 attention bucket, autoregressive multi-token streaming decoder,
        // and KV-cache truncation kernels all compile before Turn 1 without publishing events.
        const WARMUP_CHUNKS: usize = 52;
        let n = crate::protocol::AUDIO_IN_SAMPLES_PER_CHUNK;
        let target_samples = WARMUP_CHUNKS * n;
        let warmup_signal: Vec<f32> = match warmup_pcm_16k {
            Some(src) if !src.is_empty() => {
                let mut tiled = Vec::with_capacity(target_samples);
                while tiled.len() < target_samples {
                    let rem = target_samples - tiled.len();
                    let take = rem.min(src.len());
                    tiled.extend_from_slice(&src[..take]);
                }
                tiled
            }
            _ => {
                let mut synth = vec![0.0_f32; target_samples];
                for (idx, sample) in synth.iter_mut().enumerate() {
                    let t = (idx as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                    let env = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
                    let carrier = 0.55 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
                        + 0.30 * (2.0 * std::f32::consts::PI * 540.0 * t).sin()
                        + 0.15 * (2.0 * std::f32::consts::PI * 1200.0 * t).sin();
                    *sample = 0.08 * env * carrier;
                }
                synth
            }
        };
        let mut total_tokens = 0usize;
        for chunk in warmup_signal.chunks(n) {
            let evs = rt
                .block_on(session.push(chunk))
                .map_err(|e| DuplexError::Protocol(format!("R2T2 warmup push failed: {e}")))?;
            for ev in evs {
                total_tokens = total_tokens.saturating_add(ev.generated_tokens);
            }
        }
        let final_ev = rt
            .block_on(session.finish())
            .map_err(|e| DuplexError::Protocol(format!("R2T2 warmup finish failed: {e}")))?;
        total_tokens = total_tokens.saturating_add(final_ev.generated_tokens);
        device.sync().map_err(|e| {
            DuplexError::Protocol(format!("sync Confucius4-R2T2 device after warmup: {e:?}"))
        })?;
        (round1(wt0.elapsed().as_secs_f64() * 1000.0), total_tokens)
    } else {
        (0.0, 0)
    };

    Ok(LoadedR2t2Model {
        model: loaded,
        backend_label,
        precision,
        load_ms,
        warmup_ms,
        warmup_tokens,
    })
}

// ============================================================================
// Adapter (a): ParallelR2t2AsrAdapter (Confucius4-R2T2 dedicated worker thread)
// ============================================================================

/// Production in-process parallel streaming ASR adapter running `omni-r2t2` (Confucius4-R2T2) on
/// a dedicated background OS thread (`lfm3-duplex-r2t2-asr`) strictly isolated from
/// `lfm3-duplex-p1a-gpu`.
pub struct ParallelR2t2AsrAdapter {
    cmd_tx: Mutex<Option<std_mpsc::Sender<R2t2WorkerCmd>>>,
    hub: Arc<SubscriberHub>,
    cancel_watermark: Arc<EpochCancelWatermark>,
    active_stop_handle: ActiveStopSlot,
    stats: R2t2SidecarStats,
    worker_thread: Mutex<Option<JoinHandle<()>>>,
}

impl ParallelR2t2AsrAdapter {
    /// Loads Confucius4-R2T2 weights from `config.model_dir` on the dedicated background OS
    /// thread (`lfm3-duplex-r2t2-asr`) using CPU (`burn/flex`) or the selected independent
    /// backend, returning once weights are initialized and ready to stream.
    #[cfg(feature = "native")]
    pub fn load(config: R2t2SidecarConfig) -> Result<Self> {
        let model_dir = config.model_dir.clone();
        let backend = config.backend;
        let precision_override = config.precision;
        let stream_config = config.stream_config.clone();
        let run_warmup = config.warmup;
        let warmup_pcm_16k = config.warmup_pcm_16k;
        let (ready_tx, ready_rx) =
            std_mpsc::sync_channel::<Result<(&'static str, R2t2Precision, f64, f64, usize)>>(1);
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<R2t2WorkerCmd>();
        let hub = Arc::new(SubscriberHub::default());
        let cancel_watermark = Arc::new(EpochCancelWatermark::default());
        let active_stop_handle = Arc::new(Mutex::new(None));

        let worker_hub = Arc::clone(&hub);
        let worker_watermark = Arc::clone(&cancel_watermark);
        let worker_stop = Arc::clone(&active_stop_handle);

        let handle = thread::Builder::new()
            .name(R2T2_ASR_WORKER_THREAD_NAME.into())
            .spawn(move || {
                let loaded = match load_and_warmup_r2t2(
                    &model_dir,
                    backend,
                    precision_override,
                    &stream_config,
                    run_warmup,
                    warmup_pcm_16k,
                ) {
                    Ok(res) => res,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                if ready_tx
                    .send(Ok((
                        loaded.backend_label,
                        loaded.precision,
                        loaded.load_ms,
                        loaded.warmup_ms,
                        loaded.warmup_tokens,
                    )))
                    .is_err()
                {
                    return;
                }
                run_r2t2_worker_loop(
                    loaded.model,
                    stream_config,
                    cmd_rx,
                    worker_watermark,
                    worker_stop,
                    true,
                    |ev| worker_hub.publish(ev),
                );
            })
            .map_err(|e| {
                DuplexError::Protocol(format!(
                    "spawn {R2T2_ASR_WORKER_THREAD_NAME} thread failed: {e}"
                ))
            })?;

        let (backend_label, precision, load_ms, warmup_ms, warmup_tokens) =
            ready_rx.recv().map_err(|_| {
                DuplexError::Protocol(format!(
                    "{R2T2_ASR_WORKER_THREAD_NAME} exited before completing model load"
                ))
            })??;

        Ok(Self {
            cmd_tx: Mutex::new(Some(cmd_tx)),
            hub,
            cancel_watermark,
            active_stop_handle,
            stats: R2t2SidecarStats {
                backend_label,
                precision,
                load_ms,
                warmup_ms,
                warmup_tokens,
                worker_thread_name: R2T2_ASR_WORKER_THREAD_NAME,
                isolation_label: "in-process",
                child_pid: None,
            },
            worker_thread: Mutex::new(Some(handle)),
        })
    }

    /// Spawns the dedicated `lfm3-duplex-r2t2-asr` worker thread around an already-loaded
    /// `Arc<omni_r2t2::Model>`.
    pub fn from_model(
        model: Arc<R2t2Model>,
        stream_config: StreamConfig,
        backend_label: &'static str,
    ) -> Result<Self> {
        stream_config
            .validate(model.config())
            .map_err(|e| DuplexError::Protocol(format!("invalid R2T2 stream config: {e}")))?;
        let precision = model.precision();
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<R2t2WorkerCmd>();
        let hub = Arc::new(SubscriberHub::default());
        let cancel_watermark = Arc::new(EpochCancelWatermark::default());
        let active_stop_handle = Arc::new(Mutex::new(None));

        let worker_hub = Arc::clone(&hub);
        let worker_watermark = Arc::clone(&cancel_watermark);
        let worker_stop = Arc::clone(&active_stop_handle);

        let handle = thread::Builder::new()
            .name(R2T2_ASR_WORKER_THREAD_NAME.into())
            .spawn(move || {
                run_r2t2_worker_loop(
                    model,
                    stream_config,
                    cmd_rx,
                    worker_watermark,
                    worker_stop,
                    true,
                    |ev| worker_hub.publish(ev),
                );
            })
            .map_err(|e| {
                DuplexError::Protocol(format!(
                    "spawn {R2T2_ASR_WORKER_THREAD_NAME} thread failed: {e}"
                ))
            })?;

        Ok(Self {
            cmd_tx: Mutex::new(Some(cmd_tx)),
            hub,
            cancel_watermark,
            active_stop_handle,
            stats: R2t2SidecarStats {
                backend_label,
                precision,
                load_ms: 0.0,
                warmup_ms: 0.0,
                warmup_tokens: 0,
                worker_thread_name: R2T2_ASR_WORKER_THREAD_NAME,
                isolation_label: "in-process",
                child_pid: None,
            },
            worker_thread: Mutex::new(Some(handle)),
        })
    }

    pub fn stats(&self) -> &R2t2SidecarStats {
        &self.stats
    }
}

impl TurnTranscriberPort for ParallelR2t2AsrAdapter {
    fn push_user_pcm(
        &self,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        pcm_16k: &[f32],
        is_utterance_end: bool,
    ) {
        if self.cancel_watermark.is_cancelled(turn_epoch) {
            return;
        }
        if let Ok(guard) = self.cmd_tx.lock()
            && let Some(ref tx) = *guard
        {
            let _ = tx.send(R2t2WorkerCmd::Push {
                turn_id,
                turn_epoch,
                pcm_16k: pcm_16k.to_vec(),
                is_utterance_end,
            });
        }
    }

    fn cancel_epoch(&self, turn_epoch: TurnEpoch) {
        self.cancel_watermark.cancel_through(turn_epoch);
        // Immediately trip the active R2T2 Session stop handle so an in-progress decode
        // interrupts cooperatively without waiting for the command channel to drain.
        if let Ok(guard) = self.active_stop_handle.lock()
            && let Some((active_ep, ref stop)) = *guard
            && active_ep <= turn_epoch
        {
            stop.store(true, Ordering::Release);
        }
        if let Ok(guard) = self.cmd_tx.lock()
            && let Some(ref tx) = *guard
        {
            let _ = tx.send(R2t2WorkerCmd::CancelEpoch { turn_epoch });
        }
    }

    fn subscribe(&self) -> TranscriptReceiver {
        self.hub.subscribe()
    }
}

impl Drop for ParallelR2t2AsrAdapter {
    fn drop(&mut self) {
        if let Ok(guard) = self.active_stop_handle.lock()
            && let Some((_, ref stop)) = *guard
        {
            stop.store(true, Ordering::Release);
        }
        if let Ok(mut tx_guard) = self.cmd_tx.lock()
            && let Some(tx) = tx_guard.take()
        {
            let _ = tx.send(R2t2WorkerCmd::Shutdown);
        }
        if let Ok(mut handle_guard) = self.worker_thread.lock()
            && let Some(handle) = handle_guard.take()
        {
            let _ = handle.join();
        }
    }
}

pub(super) fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub(super) fn build_sidecar_transcript(
    turn_id: u64,
    text: String,
    compute_ms: f64,
    eou_ms: Option<f64>,
    decode_steps: usize,
    total_samples: usize,
    captured_pcm_16k: Option<Vec<f32>>,
) -> LiveUserTranscript {
    let audio_ms = ((total_samples as u64) * 1000) / u64::from(AUDIO_IN_SAMPLE_RATE);
    build_sidecar_transcript_with_audio_ms(
        turn_id,
        text,
        compute_ms,
        eou_ms,
        decode_steps,
        audio_ms,
        captured_pcm_16k,
    )
}

pub(super) fn build_sidecar_transcript_with_audio_ms(
    turn_id: u64,
    text: String,
    compute_ms: f64,
    eou_ms: Option<f64>,
    decode_steps: usize,
    audio_ms: u64,
    captured_pcm_16k: Option<Vec<f32>>,
) -> LiveUserTranscript {
    LiveUserTranscript {
        turn_id,
        text,
        asr_ms: round1(compute_ms),
        eou_ms: eou_ms.map(round1),
        interrupted: false,
        skipped: false,
        prepare_audio_ms: 0.0,
        prefill_ms: 0.0,
        decode_ms: round1(compute_ms),
        decode_steps,
        audio_ms,
        kv_compacted: false,
        kv_compaction: None,
        captured_pcm_16k,
    }
}

pub(super) fn run_r2t2_worker_loop<F>(
    model: Arc<R2t2Model>,
    stream_config: StreamConfig,
    cmd_rx: std_mpsc::Receiver<R2t2WorkerCmd>,
    cancel_watermark: Arc<EpochCancelWatermark>,
    active_stop_handle: ActiveStopSlot,
    capture_pcm: bool,
    mut emit: F,
) where
    F: FnMut(TranscriptReadyEvent),
{
    let Ok(rt) = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
    else {
        return;
    };

    let mut active: Option<ActiveR2t2Turn> = None;

    let clear_active = |active: &mut Option<ActiveR2t2Turn>, stop_slot: &ActiveStopSlot| {
        if let Some(mut old) = active.take() {
            let _ = old.session.interrupt();
        }
        if let Ok(mut g) = stop_slot.lock() {
            *g = None;
        }
    };

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            R2t2WorkerCmd::Shutdown => {
                clear_active(&mut active, &active_stop_handle);
                break;
            }
            R2t2WorkerCmd::CancelEpoch { turn_epoch } => {
                if active
                    .as_ref()
                    .is_some_and(|cur| cur.turn_epoch <= turn_epoch)
                {
                    clear_active(&mut active, &active_stop_handle);
                }
            }
            R2t2WorkerCmd::Push {
                turn_id,
                turn_epoch,
                pcm_16k,
                is_utterance_end,
            } => {
                if cancel_watermark.is_cancelled(turn_epoch) {
                    continue;
                }

                // Switch streaming session if a newer turn started.
                if active.as_ref().is_some_and(|cur| cur.turn_id != turn_id) {
                    clear_active(&mut active, &active_stop_handle);
                }

                // If `is_utterance_end` arrived with zero prior audio and empty PCM, emit an
                // empty final transcript immediately without spinning up encoder/decoder caches.
                if active.is_none() && pcm_16k.is_empty() && is_utterance_end {
                    let tr = build_sidecar_transcript(
                        turn_id,
                        String::new(),
                        0.0,
                        Some(0.0),
                        0,
                        0,
                        None,
                    );
                    emit(TranscriptReadyEvent {
                        turn_id,
                        turn_epoch,
                        source: TranscriptSource::ParallelSidecarAsr { is_final: true },
                        transcript: tr,
                    });
                    continue;
                }

                if active.is_none() {
                    let Ok(session) = R2t2Session::new(Arc::clone(&model), stream_config.clone())
                    else {
                        continue;
                    };
                    let stop = session.stop_handle();
                    if let Ok(mut g) = active_stop_handle.lock() {
                        *g = Some((turn_epoch, stop));
                    }
                    active = Some(ActiveR2t2Turn {
                        turn_id,
                        turn_epoch,
                        session,
                        total_samples: 0,
                        total_compute_ms: 0.0,
                        total_generated_tokens: 0,
                        captured_pcm_16k: Vec::new(),
                        last_partial_text: String::new(),
                        started_at: Instant::now(),
                    });
                }

                let Some(cur) = active.as_mut() else {
                    continue;
                };
                if turn_epoch > cur.turn_epoch {
                    cur.turn_epoch = turn_epoch;
                    if let Ok(mut g) = active_stop_handle.lock()
                        && let Some((ref mut ep, _)) = *g
                    {
                        *ep = turn_epoch;
                    }
                }

                if !pcm_16k.is_empty() {
                    cur.total_samples = cur.total_samples.saturating_add(pcm_16k.len());
                    if capture_pcm {
                        // Bound captured PCM to <= 30 s @ 16 kHz for flywheel audit hygiene.
                        const MAX_CAPTURED_SAMPLES: usize = 16_000 * 30;
                        if cur.captured_pcm_16k.len() < MAX_CAPTURED_SAMPLES {
                            let remain = MAX_CAPTURED_SAMPLES - cur.captured_pcm_16k.len();
                            let take = remain.min(pcm_16k.len());
                            cur.captured_pcm_16k.extend_from_slice(&pcm_16k[..take]);
                        }
                    }
                    match rt.block_on(cur.session.push(&pcm_16k)) {
                        Ok(events) => {
                            for ev in events {
                                cur.total_compute_ms += ev.compute_ms;
                                cur.total_generated_tokens = cur
                                    .total_generated_tokens
                                    .saturating_add(ev.generated_tokens);
                                let text = ev.text.trim().to_string();
                                if !cancel_watermark.is_cancelled(cur.turn_epoch)
                                    && !text.is_empty()
                                    && text != cur.last_partial_text
                                {
                                    cur.last_partial_text = text.clone();
                                    let tr = build_sidecar_transcript(
                                        cur.turn_id,
                                        text,
                                        cur.total_compute_ms,
                                        None,
                                        cur.total_generated_tokens,
                                        cur.total_samples,
                                        None,
                                    );
                                    emit(TranscriptReadyEvent {
                                        turn_id: cur.turn_id,
                                        turn_epoch: cur.turn_epoch,
                                        source: TranscriptSource::ParallelSidecarAsr {
                                            is_final: false,
                                        },
                                        transcript: tr,
                                    });
                                }
                            }
                        }
                        Err(_) => {
                            clear_active(&mut active, &active_stop_handle);
                            continue;
                        }
                    }
                }

                if is_utterance_end {
                    let Some(mut finishing) = active.take() else {
                        continue;
                    };
                    if cancel_watermark.is_cancelled(finishing.turn_epoch) {
                        let _ = finishing.session.interrupt();
                        if let Ok(mut g) = active_stop_handle.lock() {
                            *g = None;
                        }
                        continue;
                    }
                    let eou_t0 = Instant::now();
                    let final_res = rt.block_on(finishing.session.finish());
                    let eou_wall_ms = round1(eou_t0.elapsed().as_secs_f64() * 1000.0);
                    if let Ok(mut g) = active_stop_handle.lock() {
                        *g = None;
                    }
                    if cancel_watermark.is_cancelled(finishing.turn_epoch) {
                        continue;
                    }
                    if let Ok(ev) = final_res {
                        finishing.total_compute_ms += ev.compute_ms;
                        finishing.total_generated_tokens = finishing
                            .total_generated_tokens
                            .saturating_add(ev.generated_tokens);
                        let wall_ms = finishing.started_at.elapsed().as_secs_f64() * 1000.0;
                        let report_ms = if finishing.total_compute_ms > 0.0 {
                            finishing.total_compute_ms
                        } else {
                            wall_ms
                        };
                        let captured = (!finishing.captured_pcm_16k.is_empty())
                            .then_some(finishing.captured_pcm_16k);
                        let tr = build_sidecar_transcript(
                            finishing.turn_id,
                            ev.text.trim().to_string(),
                            report_ms,
                            Some(eou_wall_ms),
                            finishing.total_generated_tokens,
                            finishing.total_samples,
                            captured,
                        );
                        emit(TranscriptReadyEvent {
                            turn_id: finishing.turn_id,
                            turn_epoch: finishing.turn_epoch,
                            source: TranscriptSource::ParallelSidecarAsr { is_final: true },
                            transcript: tr,
                        });
                    }
                }
            }
        }
    }
}

// ============================================================================
// Adapter (b): LegacyFrontModelAsrAdapter (zero-config fallback)
// ============================================================================

/// Zero-configuration fallback adapter delegating transcription back to the existing
/// front-model `SessionAction::RunPostTurnAsr` path with zero background threads or overhead.
#[derive(Default)]
pub struct LegacyFrontModelAsrAdapter {
    hub: SubscriberHub,
    cancel_watermark: EpochCancelWatermark,
    pushed_chunks: AtomicU64,
}

impl LegacyFrontModelAsrAdapter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pushed_chunks(&self) -> u64 {
        self.pushed_chunks.load(Ordering::Acquire)
    }

    pub fn cancelled_through(&self) -> Option<TurnEpoch> {
        self.cancel_watermark.cancelled_through()
    }
}

impl TurnTranscriberPort for LegacyFrontModelAsrAdapter {
    fn push_user_pcm(
        &self,
        _turn_id: u64,
        turn_epoch: TurnEpoch,
        _pcm_16k: &[f32],
        _is_utterance_end: bool,
    ) {
        if !self.cancel_watermark.is_cancelled(turn_epoch) {
            self.pushed_chunks.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn cancel_epoch(&self, turn_epoch: TurnEpoch) {
        self.cancel_watermark.cancel_through(turn_epoch);
    }

    fn subscribe(&self) -> TranscriptReceiver {
        self.hub.subscribe()
    }
}

// ============================================================================
// Adapter (c): ScriptedTestTranscriberAdapter (deterministic contract tests)
// ============================================================================

/// Recorded call to [`TurnTranscriberPort::push_user_pcm`] captured by
/// [`ScriptedTestTranscriberAdapter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedPcmPush {
    pub turn_id: u64,
    pub turn_epoch: TurnEpoch,
    pub sample_count: usize,
    pub is_utterance_end: bool,
}

/// Deterministic scripted behavior for one `turn_id` in [`ScriptedTestTranscriberAdapter`].
#[derive(Clone, Debug, Default)]
pub struct ScriptedTurnBehavior {
    /// Partial texts emitted sequentially on each non-empty listening chunk push.
    pub partials: VecDeque<String>,
    /// Final text emitted automatically when `is_utterance_end = true` arrives (set `None` to
    /// simulate a stalled/timed-out sidecar for fail-open fallback tests).
    pub final_text: Option<String>,
    /// Simulated ASR compute latency (ms) recorded on emitted transcripts.
    pub asr_ms: f64,
}

impl ScriptedTurnBehavior {
    /// Emits `partials` incrementally on listening chunks and `final_text` on utterance end.
    pub fn streaming<I, S>(partials: I, final_text: impl Into<String>) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            partials: partials.into_iter().map(Into::into).collect(),
            final_text: Some(final_text.into()),
            asr_ms: 8.5,
        }
    }

    /// Emits only `final_text` on utterance end.
    pub fn final_only(final_text: impl Into<String>) -> Self {
        Self {
            partials: VecDeque::new(),
            final_text: Some(final_text.into()),
            asr_ms: 6.0,
        }
    }

    /// Never emits a final transcript on utterance end (used to verify fail-open timeout fallback).
    pub fn stall_final() -> Self {
        Self {
            partials: VecDeque::new(),
            final_text: None,
            asr_ms: 0.0,
        }
    }
}

#[derive(Default)]
struct ScriptedState {
    turns: BTreeMap<u64, ScriptedTurnBehavior>,
    samples_by_turn: BTreeMap<u64, usize>,
    pushes: Vec<RecordedPcmPush>,
    cancelled_epochs: Vec<TurnEpoch>,
}

/// Deterministic in-memory [`TurnTranscriberPort`] adapter for synchronous and asynchronous
/// [`crate::turn_core::TurnStateCore`] contract tests.
///
/// Enforces the exact same monotonic `cancel_epoch` watermark as [`ParallelR2t2AsrAdapter`].
#[derive(Default)]
pub struct ScriptedTestTranscriberAdapter {
    hub: SubscriberHub,
    cancel_watermark: EpochCancelWatermark,
    state: Mutex<ScriptedState>,
}

impl ScriptedTestTranscriberAdapter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers scripted streaming/final behavior for `turn_id`.
    pub fn script_turn(&self, turn_id: u64, behavior: ScriptedTurnBehavior) {
        if let Ok(mut guard) = self.state.lock() {
            guard.turns.insert(turn_id, behavior);
        }
    }

    /// Directly injects an event onto all subscribers (unless suppressed by `cancel_epoch`).
    /// Pass `bypass_cancel_check = true` to simulate an in-flight race arriving late at
    /// `TurnStateCore::reduce` so core-side epoch fencing can also be exercised.
    pub fn inject_event(&self, event: TranscriptReadyEvent, bypass_cancel_check: bool) {
        if !bypass_cancel_check && self.cancel_watermark.is_cancelled(event.turn_epoch) {
            return;
        }
        self.hub.publish(event);
    }

    /// Returns all recorded [`TurnTranscriberPort::push_user_pcm`] invocations.
    pub fn recorded_pushes(&self) -> Vec<RecordedPcmPush> {
        self.state
            .lock()
            .map(|g| g.pushes.clone())
            .unwrap_or_default()
    }

    /// Returns all recorded [`TurnTranscriberPort::cancel_epoch`] invocations.
    pub fn recorded_cancellations(&self) -> Vec<TurnEpoch> {
        self.state
            .lock()
            .map(|g| g.cancelled_epochs.clone())
            .unwrap_or_default()
    }

    /// Returns total 16 kHz samples pushed for `turn_id`.
    pub fn pushed_samples_for_turn(&self, turn_id: u64) -> usize {
        self.state
            .lock()
            .ok()
            .and_then(|g| g.samples_by_turn.get(&turn_id).copied())
            .unwrap_or(0)
    }
}

impl TurnTranscriberPort for ScriptedTestTranscriberAdapter {
    fn push_user_pcm(
        &self,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        pcm_16k: &[f32],
        is_utterance_end: bool,
    ) {
        let mut to_emit = Vec::new();
        {
            let Ok(mut guard) = self.state.lock() else {
                return;
            };
            guard.pushes.push(RecordedPcmPush {
                turn_id,
                turn_epoch,
                sample_count: pcm_16k.len(),
                is_utterance_end,
            });
            if self.cancel_watermark.is_cancelled(turn_epoch) {
                return;
            }
            let total_samples = {
                let entry = guard.samples_by_turn.entry(turn_id).or_insert(0);
                *entry = entry.saturating_add(pcm_16k.len());
                *entry
            };
            if let Some(script) = guard.turns.get_mut(&turn_id) {
                if !pcm_16k.is_empty()
                    && let Some(partial_text) = script.partials.pop_front()
                {
                    let tr = build_sidecar_transcript(
                        turn_id,
                        partial_text,
                        script.asr_ms,
                        None,
                        1,
                        total_samples,
                        None,
                    );
                    to_emit.push(TranscriptReadyEvent {
                        turn_id,
                        turn_epoch,
                        source: TranscriptSource::ParallelSidecarAsr { is_final: false },
                        transcript: tr,
                    });
                }
                if is_utterance_end && let Some(final_text) = script.final_text.take() {
                    let decode_steps = final_text.chars().count().max(1);
                    let tr = build_sidecar_transcript(
                        turn_id,
                        final_text,
                        script.asr_ms,
                        Some(script.asr_ms),
                        decode_steps,
                        total_samples,
                        None,
                    );
                    to_emit.push(TranscriptReadyEvent {
                        turn_id,
                        turn_epoch,
                        source: TranscriptSource::ParallelSidecarAsr { is_final: true },
                        transcript: tr,
                    });
                }
            }
        }
        for ev in to_emit {
            self.hub.publish(ev);
        }
    }

    fn cancel_epoch(&self, turn_epoch: TurnEpoch) {
        self.cancel_watermark.cancel_through(turn_epoch);
        if let Ok(mut guard) = self.state.lock() {
            guard.cancelled_epochs.push(turn_epoch);
        }
    }

    fn subscribe(&self) -> TranscriptReceiver {
        self.hub.subscribe()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_adapter_tracks_pushes_and_epoch_cancellation_without_emitting() {
        let adapter = LegacyFrontModelAsrAdapter::new();
        let mut rx = adapter.subscribe();

        adapter.push_user_pcm(1, TurnEpoch(0), &[0.1; 160], false);
        assert_eq!(adapter.pushed_chunks(), 1);
        assert!(rx.try_recv().is_err());

        adapter.cancel_epoch(TurnEpoch(1));
        assert_eq!(adapter.cancelled_through(), Some(TurnEpoch(1)));
        // Cancelled epoch push is ignored.
        adapter.push_user_pcm(1, TurnEpoch(1), &[0.1; 160], true);
        assert_eq!(adapter.pushed_chunks(), 1);
        // Newer epoch push is accepted.
        adapter.push_user_pcm(2, TurnEpoch(2), &[0.1; 160], false);
        assert_eq!(adapter.pushed_chunks(), 2);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn scripted_adapter_streams_partials_finals_and_enforces_epoch_isolation() {
        let adapter = ScriptedTestTranscriberAdapter::new();
        adapter.script_turn(
            1,
            ScriptedTurnBehavior::streaming(["你好", "你好今天"], "你好今天天气怎么样"),
        );
        adapter.script_turn(2, ScriptedTurnBehavior::final_only("第二轮问题"));
        let mut rx = adapter.subscribe();

        // Streaming partial 1 & 2 during LISTENING.
        adapter.push_user_pcm(1, TurnEpoch(0), &[0.2; 2560], false);
        adapter.push_user_pcm(1, TurnEpoch(0), &[0.2; 2560], false);
        let p1 = rx.try_recv().expect("partial 1");
        let p2 = rx.try_recv().expect("partial 2");
        assert_eq!(
            p1.source,
            TranscriptSource::ParallelSidecarAsr { is_final: false }
        );
        assert_eq!(p1.transcript.text, "你好");
        assert_eq!(p2.transcript.text, "你好今天");
        assert_eq!(p2.transcript.audio_ms, 320);

        // Cancel epoch 0 before utterance end -> final for epoch 0 is suppressed!
        adapter.cancel_epoch(TurnEpoch(0));
        adapter.push_user_pcm(1, TurnEpoch(0), &[], true);
        assert!(
            rx.try_recv().is_err(),
            "cancelled epoch must not emit final transcript"
        );

        // Turn 2 at epoch 1 succeeds cleanly.
        adapter.push_user_pcm(2, TurnEpoch(1), &[0.1; 2560], false);
        adapter.push_user_pcm(2, TurnEpoch(1), &[], true);
        let f2 = rx.try_recv().expect("final turn 2");
        assert_eq!(f2.turn_id, 2);
        assert_eq!(f2.turn_epoch, TurnEpoch(1));
        assert_eq!(
            f2.source,
            TranscriptSource::ParallelSidecarAsr { is_final: true }
        );
        assert_eq!(f2.transcript.text, "第二轮问题");
        assert_eq!(adapter.recorded_cancellations(), vec![TurnEpoch(0)]);
    }

    #[test]
    fn r2t2_sidecar_config_and_isolation_policy_defaults_are_consistent() {
        assert!(!R2t2SidecarBackend::Cpu.default_warmup());
        assert!(R2t2SidecarBackend::Metal.default_warmup());
        assert!(R2t2SidecarBackend::Wgpu.default_warmup());

        assert!(
            !R2t2SidecarIsolation::Auto.resolves_to_subprocess(R2t2SidecarBackend::Cpu),
            "Auto isolation must keep CPU in-process"
        );
        assert!(
            R2t2SidecarIsolation::Auto.resolves_to_subprocess(R2t2SidecarBackend::Metal),
            "Auto isolation must isolate Metal into a subprocess"
        );
        assert!(
            R2t2SidecarIsolation::Auto.resolves_to_subprocess(R2t2SidecarBackend::Wgpu),
            "Auto isolation must isolate WGPU into a subprocess"
        );
        assert!(R2t2SidecarIsolation::Subprocess.resolves_to_subprocess(R2t2SidecarBackend::Cpu));
        assert!(!R2t2SidecarIsolation::InProcess.resolves_to_subprocess(R2t2SidecarBackend::Metal));

        let cpu_cfg = R2t2SidecarConfig::new("models/r2t2").with_backend(R2t2SidecarBackend::Cpu);
        assert!(!cpu_cfg.warmup, "CPU sidecar must default warmup=false");

        let metal_cfg =
            R2t2SidecarConfig::new("models/r2t2").with_backend(R2t2SidecarBackend::Metal);
        assert!(metal_cfg.warmup, "Metal sidecar must default warmup=true");

        let wgpu_cfg = R2t2SidecarConfig::new("models/r2t2").with_backend(R2t2SidecarBackend::Wgpu);
        assert!(wgpu_cfg.warmup, "WGPU sidecar must default warmup=true");

        let auto_cfg = R2t2SidecarConfig::new("models/r2t2");
        let expected_auto_warmup = R2t2SidecarBackend::Auto
            .resolve()
            .map(|(_, _, label)| label != "cpu")
            .unwrap_or(false);
        assert_eq!(auto_cfg.warmup, expected_auto_warmup);
        assert_eq!(
            R2t2SidecarIsolation::Auto.resolves_to_subprocess(R2t2SidecarBackend::Auto),
            expected_auto_warmup
        );

        let stats = R2t2SidecarStats {
            backend_label: "metal",
            precision: R2t2Precision::F16,
            load_ms: 1200.5,
            warmup_ms: 8500.2,
            warmup_tokens: 42,
            worker_thread_name: R2T2_ASR_WORKER_THREAD_NAME,
            isolation_label: "subprocess",
            child_pid: Some(12345),
        };
        assert!((stats.warmup_ms - 8500.2).abs() < 1e-6);
        assert_eq!(stats.warmup_tokens, 42);
        assert_eq!(stats.isolation_label, "subprocess");
        assert_eq!(stats.child_pid, Some(12345));
    }
}
