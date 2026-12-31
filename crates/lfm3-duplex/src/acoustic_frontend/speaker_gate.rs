//! Defense Line 2: Pure-Rust streaming `Speaker gate` over Burn CPU `flex` + `.safetensors`
//! with non-blocking bounded worker thread (`lfm3-duplex-speaker-gate`) and local voiceprint
//! enrollment (`VoiceprintProfile`).
//!
//! Architecture & invariants:
//! - Private internal seam `pub(crate) trait SpeakerEmbedder: Send` (never exported publicly),
//!   with 2 concrete adapters:
//!   1. [`BurnFlexSpeakerEmbedder`]: pure-Rust 80-dim log-Mel Fbank + `burn::backend::Flex`
//!      CPU tensor inference loading `.safetensors` weights (supporting `CAM++` / `WeSpeaker
//!      ECAPA-TDNN` / compact TDNN+StatsPool+FC topologies, zero ONNX/C++ dependencies);
//!   2. [`DeterministicFixtureEmbedder`]: zero-weight deterministic test double.
//! - Zero-overhead transparent passthrough when `SpeakerGateConfig::Disabled` (spawns no thread,
//!   allocates no model buffers).
//! - Non-blocking 160 ms hot path: main thread only uses `try_send` / `try_recv` against a
//!   bounded `sync_channel`; monotonic `ticket_id` discards any late/stale worker results.
//! - Strong construction invariant: `resume_ramp_ms <= 40`.

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError},
    thread::{self, JoinHandle},
    time::Duration,
};

#[cfg(feature = "cpu")]
use burn::tensor::{Device, Tensor, TensorData, activation, module, ops::ConvOptions};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::{DuplexError, Result},
    macos_vpio::AntiAliasingResampler,
    protocol::AUDIO_IN_SAMPLE_RATE,
};

use super::causal_state::fft_radix2_inplace;

/// Schema version for persisted local `VoiceprintProfile` JSON files.
pub const VOICEPRINT_SCHEMA_VERSION: u32 = 1;
/// Hard ceiling on `ResumePlayback` ramp duration in milliseconds (`<= 40 ms`).
pub const MAX_RESUME_RAMP_MS: u16 = 40;
/// Number of log-Mel filterbank bins extracted for speaker verification (`CAM++` / `WeSpeaker`).
pub const SPEAKER_FBANK_MELS: usize = 80;
/// Worker thread name for non-blocking CPU speaker verification.
pub const SPEAKER_GATE_WORKER_THREAD_NAME: &str = "lfm3-duplex-speaker-gate";

/// Private internal speaker-embedding seam (`ADR-0025`: never exposed publicly; optional future
/// CoreML accelerator attaches behind this exact seam only if measured latency exceeds 20 ms).
pub(crate) trait SpeakerEmbedder: Send {
    fn embedding_dim(&self) -> usize;
    fn embed_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<f32>>;
    fn model_sha256(&self) -> &str;
}

/// Timeout policy when CPU speaker verification does not finish within `timeout_chunks`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerGateTimeoutPolicy {
    /// Default for watching video: resume assistant playback (`0 dB`) if verification times out.
    #[default]
    ResumePlayback,
    /// Fail-open: commit barge-in if verification times out.
    CommitFailOpen,
}

/// Validated tuning parameters for the two-stage `Soft-Duck -> Commit/Resume` speaker gate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeakerGateSettings {
    /// Soft-duck target attenuation in dB (negative, default `-18.0 dB`).
    pub soft_duck_db: f32,
    /// Soft-duck attack ramp in milliseconds (`15..=20 ms`, default `18 ms`).
    pub soft_duck_ramp_ms: u16,
    /// Playback recovery ramp in milliseconds (validated `<= 40 ms`, default `35 ms`).
    pub resume_ramp_ms: u16,
    /// Minimum 160 ms chunks buffered before submitting to speaker embedder (`2` = `320 ms`).
    pub min_verify_chunks: usize,
    /// Maximum 160 ms chunks collected during Soft-Duck (`4` = `640 ms`).
    pub max_verify_chunks: usize,
    /// Maximum 160 ms chunks before applying [`SpeakerGateTimeoutPolicy`] (`5` = `800 ms`).
    pub timeout_chunks: usize,
    /// Action taken if worker inference has not replied by `timeout_chunks`.
    pub timeout_policy: SpeakerGateTimeoutPolicy,
}

impl Default for SpeakerGateSettings {
    fn default() -> Self {
        Self {
            soft_duck_db: -18.0,
            soft_duck_ramp_ms: 18,
            resume_ramp_ms: 35,
            min_verify_chunks: 2,
            max_verify_chunks: 4,
            timeout_chunks: 5,
            timeout_policy: SpeakerGateTimeoutPolicy::ResumePlayback,
        }
    }
}

impl SpeakerGateSettings {
    /// Enforces construction-time invariants (`resume_ramp_ms <= 40`, bounded ramp/window ranges).
    pub fn validate(&self) -> Result<()> {
        if !self.soft_duck_db.is_finite() || self.soft_duck_db > 0.0 || self.soft_duck_db < -60.0 {
            return Err(DuplexError::Protocol(format!(
                "invalid soft_duck_db {}: expected -60.0..=0.0",
                self.soft_duck_db
            )));
        }
        if self.soft_duck_ramp_ms == 0 || self.soft_duck_ramp_ms > MAX_RESUME_RAMP_MS {
            return Err(DuplexError::Protocol(format!(
                "invalid soft_duck_ramp_ms {}: expected 1..={MAX_RESUME_RAMP_MS}",
                self.soft_duck_ramp_ms
            )));
        }
        if self.resume_ramp_ms == 0 || self.resume_ramp_ms > MAX_RESUME_RAMP_MS {
            return Err(DuplexError::Protocol(format!(
                "invalid resume_ramp_ms {}: expected 1..={MAX_RESUME_RAMP_MS}",
                self.resume_ramp_ms
            )));
        }
        if self.min_verify_chunks == 0 || self.max_verify_chunks < self.min_verify_chunks {
            return Err(DuplexError::Protocol(format!(
                "invalid verify chunk window [{}, {}]: require 1 <= min <= max",
                self.min_verify_chunks, self.max_verify_chunks
            )));
        }
        if self.timeout_chunks < self.min_verify_chunks {
            return Err(DuplexError::Protocol(format!(
                "invalid timeout_chunks {} < min_verify_chunks {}",
                self.timeout_chunks, self.min_verify_chunks
            )));
        }
        Ok(())
    }

    pub fn soft_duck_linear(&self) -> f32 {
        10.0_f32.powf(self.soft_duck_db / 20.0).clamp(0.0, 1.0)
    }
}

/// Persisted local owner voiceprint JSON artifact produced by `lfm3-duplex enroll-voice`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoiceprintProfile {
    pub schema_version: u32,
    pub model_sha256: String,
    pub embedding_dim: usize,
    pub centroid_l2: Vec<f32>,
    pub cosine_threshold: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default)]
    pub enrolled_utterances: usize,
}

impl VoiceprintProfile {
    /// Validates schema version, embedding dimension, non-zero unit-norm centroid, and threshold.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != VOICEPRINT_SCHEMA_VERSION {
            return Err(DuplexError::Protocol(format!(
                "unsupported voiceprint schema_version {}, expected {VOICEPRINT_SCHEMA_VERSION}",
                self.schema_version
            )));
        }
        if self.model_sha256.trim().is_empty() {
            return Err(DuplexError::Protocol(
                "voiceprint model_sha256 must not be empty".into(),
            ));
        }
        if self.embedding_dim == 0 || self.centroid_l2.len() != self.embedding_dim {
            return Err(DuplexError::Protocol(format!(
                "voiceprint centroid length {} != embedding_dim {}",
                self.centroid_l2.len(),
                self.embedding_dim
            )));
        }
        if !self.cosine_threshold.is_finite()
            || self.cosine_threshold < -1.0
            || self.cosine_threshold > 1.0
        {
            return Err(DuplexError::Protocol(format!(
                "invalid voiceprint cosine_threshold {}",
                self.cosine_threshold
            )));
        }
        let norm = l2_norm(&self.centroid_l2);
        if !norm.is_finite() || (norm - 1.0).abs() > 1e-2 {
            return Err(DuplexError::Protocol(format!(
                "voiceprint centroid_l2 must be unit-normalized (norm={norm:.4})"
            )));
        }
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path).map_err(|e| {
            DuplexError::Protocol(format!("read voiceprint {}: {e}", path.display()))
        })?;
        let profile: Self = serde_json::from_str(&raw)?;
        profile.validate()?;
        Ok(profile)
    }

    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        self.validate()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                DuplexError::Protocol(format!("create voiceprint dir {}: {e}", parent.display()))
            })?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, format!("{json}\n"))
            .map_err(|e| DuplexError::Protocol(format!("write voiceprint {}: {e}", path.display())))
    }

    /// Computes cosine similarity against an L2-normalized candidate speaker embedding.
    pub fn cosine_similarity(&self, embedding: &[f32]) -> f32 {
        if embedding.len() != self.centroid_l2.len() || embedding.is_empty() {
            return -1.0;
        }
        let dot: f64 = self
            .centroid_l2
            .iter()
            .zip(embedding.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let n_a = f64::from(l2_norm(&self.centroid_l2));
        let n_b = f64::from(l2_norm(embedding));
        if n_a <= 1e-9 || n_b <= 1e-9 {
            return -1.0;
        }
        (dot / (n_a * n_b)).clamp(-1.0, 1.0) as f32
    }

    /// Enrolls a `VoiceprintProfile` from one or more 16 kHz mono PCM utterances using a
    /// [`BurnFlexSpeakerEmbedder`] loaded from `speaker_model_path`.
    pub fn enroll_from_pcm_utterances(
        speaker_model_path: &Path,
        utterances_16k: &[Vec<f32>],
        cosine_threshold: f32,
        label: Option<String>,
    ) -> Result<Self> {
        let mut embedder = BurnFlexSpeakerEmbedder::load(speaker_model_path)?;
        Self::enroll_with_embedder(&mut embedder, utterances_16k, cosine_threshold, label)
    }

    /// Enrolls a `VoiceprintProfile` from one or more WAV files (PCM16 or IEEE float32;
    /// automatically downmixed to mono and resampled to 16 kHz).
    pub fn enroll_from_wav_paths(
        speaker_model_path: &Path,
        wav_paths: &[PathBuf],
        cosine_threshold: f32,
        label: Option<String>,
    ) -> Result<Self> {
        if wav_paths.is_empty() {
            return Err(DuplexError::Protocol(
                "enroll-voice requires at least one --wav file".into(),
            ));
        }
        let mut utterances = Vec::with_capacity(wav_paths.len());
        for path in wav_paths {
            let pcm_16k = read_wav_mono_16k(path)?;
            if pcm_16k.len() < 1600 {
                return Err(DuplexError::Protocol(format!(
                    "enrollment WAV {} is too short ({} samples @ 16 kHz; need >= 100 ms)",
                    path.display(),
                    pcm_16k.len()
                )));
            }
            utterances.push(pcm_16k);
        }
        Self::enroll_from_pcm_utterances(speaker_model_path, &utterances, cosine_threshold, label)
    }

    pub(crate) fn enroll_with_embedder(
        embedder: &mut dyn SpeakerEmbedder,
        utterances_16k: &[Vec<f32>],
        cosine_threshold: f32,
        label: Option<String>,
    ) -> Result<Self> {
        if utterances_16k.is_empty() {
            return Err(DuplexError::Protocol(
                "enrollment requires at least one audio utterance".into(),
            ));
        }
        let dim = embedder.embedding_dim();
        let mut centroid = vec![0.0_f64; dim];
        for utt in utterances_16k {
            let emb = embedder.embed_pcm_16k(utt)?;
            if emb.len() != dim {
                return Err(DuplexError::Protocol(format!(
                    "embedder returned dim {} != expected {dim}",
                    emb.len()
                )));
            }
            for (acc, &v) in centroid.iter_mut().zip(emb.iter()) {
                *acc += f64::from(v);
            }
        }
        let centroid_f32 = normalize_l2_f64(&centroid)?;
        let profile = Self {
            schema_version: VOICEPRINT_SCHEMA_VERSION,
            model_sha256: embedder.model_sha256().to_string(),
            embedding_dim: dim,
            centroid_l2: centroid_f32,
            cosine_threshold,
            label,
            enrolled_utterances: utterances_16k.len(),
        };
        profile.validate()?;
        Ok(profile)
    }
}

/// Public configuration for the streaming `Speaker gate` attached to `AcousticFrontEnd`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum SpeakerGateConfig {
    /// Disabled: transparent zero-latency passthrough, zero worker threads, zero extra RAM.
    #[default]
    Disabled,
    /// Enabled: verifies suspect barge-in utterances against `profile` using the Burn CPU `flex`
    /// speaker encoder loaded from `model_path`.
    Enabled {
        profile: VoiceprintProfile,
        model_path: PathBuf,
        settings: SpeakerGateSettings,
    },
}

impl SpeakerGateConfig {
    /// Loads a `VoiceprintProfile` from disk and builds an enabled `SpeakerGateConfig`.
    /// Returns `Disabled` when either path is `None` (unless only one is passed, which errors).
    pub fn from_optional_paths(
        voiceprint_path: Option<&Path>,
        speaker_model_path: Option<&Path>,
        settings: SpeakerGateSettings,
    ) -> Result<Self> {
        match (voiceprint_path, speaker_model_path) {
            (None, None) => Ok(Self::Disabled),
            (Some(_), None) | (None, Some(_)) => Err(DuplexError::Protocol(
                "both --voiceprint and --speaker-model must be provided together to enable Speaker gate"
                    .into(),
            )),
            (Some(vp), Some(model)) => {
                settings.validate()?;
                let profile = VoiceprintProfile::load_from_file(vp)?;
                Ok(Self::Enabled {
                    profile,
                    model_path: model.to_path_buf(),
                    settings,
                })
            }
        }
    }

    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }
}

// ============================================================================
// Pure-Rust 80-dim Log-Mel Fbank (16 kHz, 25 ms window, 10 ms hop, 512 FFT)
// ============================================================================

/// Extracts Kaldi/WeSpeaker-compatible 80-dim log-Mel filterbank features `[num_frames, 80]`
/// with per-utterance mean normalization (CMVN) from 16 kHz mono PCM.
pub fn extract_log_mel_fbank_80(pcm_16k: &[f32]) -> Vec<[f32; SPEAKER_FBANK_MELS]> {
    const WIN_LEN: usize = 400; // 25 ms @ 16 kHz
    const HOP_LEN: usize = 160; // 10 ms @ 16 kHz
    const N_FFT: usize = 512;
    const N_BINS: usize = N_FFT / 2 + 1;

    if pcm_16k.len() < HOP_LEN {
        return vec![[0.0_f32; SPEAKER_FBANK_MELS]];
    }

    let padded: Vec<f32> = if pcm_16k.len() < WIN_LEN {
        let mut p = vec![0.0_f32; WIN_LEN];
        p[..pcm_16k.len()].copy_from_slice(pcm_16k);
        p
    } else {
        pcm_16k.to_vec()
    };

    let num_frames = (padded.len() - WIN_LEN) / HOP_LEN + 1;
    let hann: Vec<f64> = (0..WIN_LEN)
        .map(|i| {
            0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64) / ((WIN_LEN - 1) as f64)).cos()
        })
        .collect();
    let mel_fb = build_mel_filterbank_80(AUDIO_IN_SAMPLE_RATE, N_FFT);

    let mut frames = Vec::with_capacity(num_frames);
    let mut re = [0.0_f64; N_FFT];
    let mut im = [0.0_f64; N_FFT];
    let mut power = [0.0_f64; N_BINS];

    for f_idx in 0..num_frames {
        let start = f_idx * HOP_LEN;
        re.fill(0.0);
        im.fill(0.0);
        // Pre-emphasis (0.97) + Hann window
        let mut prev = if start > 0 {
            f64::from(padded[start - 1])
        } else {
            f64::from(padded[start])
        };
        for i in 0..WIN_LEN {
            let cur = f64::from(padded[start + i]);
            let pre = cur - 0.97 * prev;
            prev = cur;
            re[i] = pre * hann[i];
        }
        fft_radix2_inplace(&mut re, &mut im);
        for k in 0..N_BINS {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        let mut mel_vec = [0.0_f32; SPEAKER_FBANK_MELS];
        for (m, weights) in mel_fb.iter().enumerate() {
            let mut e = 0.0_f64;
            for &(bin, w) in weights {
                e += power[bin] * w;
            }
            mel_vec[m] = (e + 1e-6_f64).ln() as f32;
        }
        frames.push(mel_vec);
    }

    // Utterance-level CMVN (zero-mean per Mel bin, standard for CAM++ & WeSpeaker ECAPA-TDNN).
    if frames.len() > 1 {
        let inv_t = 1.0_f32 / (frames.len() as f32);
        let mut mean = [0.0_f32; SPEAKER_FBANK_MELS];
        for fr in &frames {
            for (m, &v) in fr.iter().enumerate() {
                mean[m] += v;
            }
        }
        for m in &mut mean {
            *m *= inv_t;
        }
        for fr in &mut frames {
            for (slot, &mu) in fr.iter_mut().zip(mean.iter()) {
                *slot -= mu;
            }
        }
    }
    frames
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank_80(sr: u32, n_fft: usize) -> Vec<Vec<(usize, f64)>> {
    let n_bins = n_fft / 2 + 1;
    let f_min = 20.0_f64;
    let f_max = (f64::from(sr) * 0.5).min(7600.0);
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let n_points = SPEAKER_FBANK_MELS + 2;
    let bin_freqs: Vec<f64> = (0..n_points)
        .map(|i| {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / ((n_points - 1) as f64);
            mel_to_hz(mel)
        })
        .collect();

    let df = f64::from(sr) / (n_fft as f64);
    let mut bank = Vec::with_capacity(SPEAKER_FBANK_MELS);
    for m in 0..SPEAKER_FBANK_MELS {
        let f_left = bin_freqs[m];
        let f_center = bin_freqs[m + 1];
        let f_right = bin_freqs[m + 2];
        let mut weights = Vec::new();
        for bin in 0..n_bins {
            let f = (bin as f64) * df;
            let w = if f >= f_left && f <= f_center && f_center > f_left {
                (f - f_left) / (f_center - f_left)
            } else if f > f_center && f <= f_right && f_right > f_center {
                (f_right - f) / (f_right - f_center)
            } else {
                0.0
            };
            if w > 0.0 {
                weights.push((bin, w));
            }
        }
        bank.push(weights);
    }
    bank
}

// ============================================================================
// Adapter 1: BurnFlexSpeakerEmbedder (Pure-Rust Burn CPU `flex` + `.safetensors`)
// ============================================================================

/// Supported `.safetensors` speaker-encoder topologies executed on `burn::backend::Flex`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeakerModelTopology {
    /// WeSpeaker ECAPA-TDNN / TDNN + Attentive/MeanStd Stats Pooling + Embedding FC.
    EcapaTdnn,
    /// CAM++ Context-Aware Masking TDNN + MeanStd Stats Pooling + Embedding FC.
    CamPlusPlus,
}

#[derive(Clone)]
struct CpuConv1dBlock {
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    weight: Vec<f32>, // [out_ch, in_ch, kernel_size]
    bias: Option<Vec<f32>>,
}

impl CpuConv1dBlock {
    fn from_raw(key: &str, t: &RawTensorF32, bias: Option<&RawTensorF32>) -> Result<Self> {
        if t.shape.len() != 3 {
            return Err(DuplexError::Protocol(format!(
                "speaker Conv1d tensor '{key}' expected 3D [out, in, k], got {:?}",
                t.shape
            )));
        }
        let [out_ch, in_ch, kernel_size] = [t.shape[0], t.shape[1], t.shape[2]];
        let bias_vec = if let Some(b) = bias {
            if b.shape.as_slice() != [out_ch] {
                return Err(DuplexError::Protocol(format!(
                    "speaker Conv1d bias for '{key}' shape {:?} != [{out_ch}]",
                    b.shape
                )));
            }
            Some(b.data.clone())
        } else {
            None
        };
        Ok(Self {
            out_ch,
            in_ch,
            kernel_size,
            stride: 1,
            padding: kernel_size / 2,
            dilation: 1,
            weight: t.data.clone(),
            bias: bias_vec,
        })
    }

    fn forward(&self, x: &[f32], t_in: usize) -> (Vec<f32>, usize) {
        let eff_k = self.dilation * (self.kernel_size.saturating_sub(1)) + 1;
        let t_out = (t_in + 2 * self.padding).saturating_sub(eff_k) / self.stride + 1;
        let mut out = vec![0.0_f32; self.out_ch * t_out];
        let k = self.kernel_size;
        let in_ch = self.in_ch;
        let pad = self.padding as isize;
        let stride = self.stride as isize;
        let dilation = self.dilation as isize;
        let t_in_i = t_in as isize;

        for oc in 0..self.out_ch {
            let b_val = self.bias.as_ref().map_or(0.0_f32, |b| b[oc]);
            let w_oc = oc * in_ch * k;
            let out_row = oc * t_out;
            for ot in 0..t_out {
                let mut acc = f64::from(b_val);
                let base_it = (ot as isize) * stride - pad;
                for ic in 0..in_ch {
                    let x_row = ic * t_in;
                    let w_ic = w_oc + ic * k;
                    for ki in 0..k {
                        let it = base_it + (ki as isize) * dilation;
                        if it >= 0 && it < t_in_i {
                            acc += f64::from(x[x_row + it as usize])
                                * f64::from(self.weight[w_ic + ki]);
                        }
                    }
                }
                out[out_row + ot] = acc as f32;
            }
        }
        (out, t_out)
    }
}

#[derive(Clone)]
struct CpuLinearBlock {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>, // [out_dim, in_dim]
    bias: Option<Vec<f32>>,
}

impl CpuLinearBlock {
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.out_dim];
        for (o, slot) in out.iter_mut().enumerate() {
            let mut acc = self.bias.as_ref().map_or(0.0_f64, |b| f64::from(b[o]));
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            for (&xi, &wi) in x.iter().zip(row.iter()) {
                acc += f64::from(xi) * f64::from(wi);
            }
            *slot = acc as f32;
        }
        out
    }
}

#[derive(Clone)]
struct CpuCamBlock {
    local_conv: CpuConv1dBlock,
    gate_fc1: CpuConv1dBlock,
    gate_fc2: CpuConv1dBlock,
    proj: CpuConv1dBlock,
}

impl CpuCamBlock {
    fn forward(&self, x: &[f32], in_ch: usize, t_in: usize) -> (Vec<f32>, usize, usize) {
        let (mut h, t_h) = self.local_conv.forward(x, t_in);
        for v in &mut h {
            *v = v.max(0.0);
        }
        let h_ch = self.local_conv.out_ch;

        // Context-aware global mean pooling gate (CAM++ core primitive).
        let mut ctx = vec![0.0_f32; h_ch];
        let denom = t_h.max(1) as f64;
        for c in 0..h_ch {
            let row = &h[c * t_h..(c + 1) * t_h];
            let sum: f64 = row.iter().map(|&v| f64::from(v)).sum();
            ctx[c] = (sum / denom) as f32;
        }

        let (mut g1, t_g1) = self.gate_fc1.forward(&ctx, 1);
        for v in &mut g1 {
            *v = v.max(0.0);
        }
        let (mut mask, t_m) = self.gate_fc2.forward(&g1, t_g1);
        for v in &mut mask {
            *v = 1.0_f32 / (1.0_f32 + (-*v).exp());
        }

        let mut masked = vec![0.0_f32; h_ch * t_h];
        for c in 0..h_ch {
            let m_row = c * t_m;
            let h_row = c * t_h;
            for t in 0..t_h {
                let m_val = mask[m_row + (t % t_m.max(1))];
                masked[h_row + t] = h[h_row + t] * m_val;
            }
        }

        let (mut out, t_out) = self.proj.forward(&masked, t_h);
        let out_ch = self.proj.out_ch;
        if out_ch == in_ch && t_out == t_in {
            for (o, &xi) in out.iter_mut().zip(x.iter()) {
                *o = (*o + xi).max(0.0);
            }
        } else {
            for o in &mut out {
                *o = o.max(0.0);
            }
        }
        (out, out_ch, t_out)
    }
}

#[derive(Clone)]
struct PureCpuSpeakerModel {
    tdnn_layers: Vec<CpuConv1dBlock>,
    cam_blocks: Vec<CpuCamBlock>,
    asp_conv: Option<CpuConv1dBlock>,
    fc: CpuLinearBlock,
}

impl PureCpuSpeakerModel {
    fn forward_chw(&self, chw: &[f32], t_frames: usize) -> Result<Vec<f32>> {
        let mut x = chw.to_vec();
        let mut cur_ch = SPEAKER_FBANK_MELS;
        let mut t_cur = t_frames;

        for layer in &self.tdnn_layers {
            let (mut next, t_next) = layer.forward(&x, t_cur);
            for v in &mut next {
                *v = v.max(0.0);
            }
            x = next;
            cur_ch = layer.out_ch;
            t_cur = t_next;
        }
        for cam in &self.cam_blocks {
            let (next, next_ch, t_next) = cam.forward(&x, cur_ch, t_cur);
            x = next;
            cur_ch = next_ch;
            t_cur = t_next;
        }

        let mut mean = vec![0.0_f32; cur_ch];
        let mut std = vec![0.0_f32; cur_ch];

        if let Some(ref asp) = self.asp_conv {
            let (attn_logits, t_a) = asp.forward(&x, t_cur);
            let a_ch = asp.out_ch;
            let mut weights = vec![0.0_f32; a_ch * t_a];
            for ac in 0..a_ch {
                let row = &attn_logits[ac * t_a..(ac + 1) * t_a];
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0_f64;
                let mut exps = Vec::with_capacity(t_a);
                for &v in row {
                    let e = f64::from((v - max_v).exp());
                    sum_e += e;
                    exps.push(e);
                }
                let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                for (t, e) in exps.into_iter().enumerate() {
                    weights[ac * t_a + t] = (e * inv) as f32;
                }
            }
            for c in 0..cur_ch {
                let ac = if a_ch == 1 { 0 } else { c };
                let x_row = &x[c * t_cur..(c + 1) * t_cur];
                let w_row = &weights[ac * t_a..(ac + 1) * t_a];
                let m: f64 = x_row
                    .iter()
                    .zip(w_row.iter())
                    .map(|(&xv, &wv)| f64::from(xv) * f64::from(wv))
                    .sum();
                let var: f64 = x_row
                    .iter()
                    .zip(w_row.iter())
                    .map(|(&xv, &wv)| {
                        let d = f64::from(xv) - m;
                        d * d * f64::from(wv)
                    })
                    .sum();
                mean[c] = m as f32;
                std[c] = var.max(1e-6_f64).sqrt() as f32;
            }
        } else {
            let denom = t_cur.max(1) as f64;
            for c in 0..cur_ch {
                let x_row = &x[c * t_cur..(c + 1) * t_cur];
                let m: f64 = x_row.iter().map(|&xv| f64::from(xv)).sum::<f64>() / denom;
                let var = if t_cur > 1 {
                    let s2: f64 = x_row
                        .iter()
                        .map(|&xv| {
                            let d = f64::from(xv) - m;
                            d * d
                        })
                        .sum();
                    (s2 / denom).max(1e-6_f64)
                } else {
                    1e-3_f64
                };
                mean[c] = m as f32;
                std[c] = var.sqrt() as f32;
            }
        }

        let mut stats = Vec::with_capacity(cur_ch * 2);
        stats.extend_from_slice(&mean);
        stats.extend_from_slice(&std);
        let logits = self.fc.forward(&stats);
        let raw_f64: Vec<f64> = logits.into_iter().map(f64::from).collect();
        normalize_l2_f64(&raw_f64)
    }
}

#[cfg(feature = "cpu")]
#[derive(Clone)]
struct FlexConv1dBlock {
    weight: Tensor<3>, // [out_ch, in_ch, kernel_size]
    bias: Option<Tensor<1>>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
}

#[cfg(feature = "cpu")]
impl FlexConv1dBlock {
    fn from_cpu(src: &CpuConv1dBlock, device: &Device) -> Self {
        let weight = Tensor::<3>::from_data(
            TensorData::new(src.weight.clone(), [src.out_ch, src.in_ch, src.kernel_size]),
            device,
        );
        let bias = src
            .bias
            .as_ref()
            .map(|b| Tensor::<1>::from_data(TensorData::new(b.clone(), [src.out_ch]), device));
        Self {
            weight,
            bias,
            stride: src.stride,
            padding: src.padding,
            dilation: src.dilation,
            groups: 1,
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        module::conv1d(
            x,
            self.weight.clone(),
            self.bias.clone(),
            ConvOptions::new([self.stride], [self.padding], [self.dilation], self.groups),
        )
    }
}

#[cfg(feature = "cpu")]
#[derive(Clone)]
struct FlexLinearBlock {
    weight_t: Tensor<2>, // [in_dim, out_dim]
    bias: Option<Tensor<1>>,
}

#[cfg(feature = "cpu")]
impl FlexLinearBlock {
    fn from_cpu(src: &CpuLinearBlock, device: &Device) -> Self {
        let mut w_t = vec![0.0_f32; src.in_dim * src.out_dim];
        for o in 0..src.out_dim {
            for i in 0..src.in_dim {
                w_t[i * src.out_dim + o] = src.weight[o * src.in_dim + i];
            }
        }
        let weight_t =
            Tensor::<2>::from_data(TensorData::new(w_t, [src.in_dim, src.out_dim]), device);
        let bias = src
            .bias
            .as_ref()
            .map(|b| Tensor::<1>::from_data(TensorData::new(b.clone(), [src.out_dim]), device));
        Self { weight_t, bias }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let out = x.matmul(self.weight_t.clone());
        match &self.bias {
            Some(b) => out + b.clone().unsqueeze_dim(0),
            None => out,
        }
    }
}

#[cfg(feature = "cpu")]
#[derive(Clone)]
struct FlexCamBlock {
    local_conv: FlexConv1dBlock,
    gate_fc1: FlexConv1dBlock,
    gate_fc2: FlexConv1dBlock,
    proj: FlexConv1dBlock,
}

#[cfg(feature = "cpu")]
impl FlexCamBlock {
    fn from_cpu(src: &CpuCamBlock, device: &Device) -> Self {
        Self {
            local_conv: FlexConv1dBlock::from_cpu(&src.local_conv, device),
            gate_fc1: FlexConv1dBlock::from_cpu(&src.gate_fc1, device),
            gate_fc2: FlexConv1dBlock::from_cpu(&src.gate_fc2, device),
            proj: FlexConv1dBlock::from_cpu(&src.proj, device),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = activation::relu(self.local_conv.forward(x.clone()));
        // Context-aware global mean pooling gate (CAM++ core primitive).
        let ctx = h.clone().mean_dim(2);
        let g1 = activation::relu(self.gate_fc1.forward(ctx));
        let mask = activation::sigmoid(self.gate_fc2.forward(g1));
        let masked = h * mask;
        let out = self.proj.forward(masked);
        if out.dims() == x.dims() {
            activation::relu(out + x)
        } else {
            activation::relu(out)
        }
    }
}

#[cfg(feature = "cpu")]
struct FlexSpeakerModel {
    device: Device,
    tdnn_layers: Vec<FlexConv1dBlock>,
    cam_blocks: Vec<FlexCamBlock>,
    asp_conv: Option<FlexConv1dBlock>,
    fc: FlexLinearBlock,
}

#[cfg(feature = "cpu")]
impl FlexSpeakerModel {
    fn from_cpu(cpu: &PureCpuSpeakerModel) -> Self {
        let device = Device::flex();
        let tdnn_layers = cpu
            .tdnn_layers
            .iter()
            .map(|l| FlexConv1dBlock::from_cpu(l, &device))
            .collect();
        let cam_blocks = cpu
            .cam_blocks
            .iter()
            .map(|b| FlexCamBlock::from_cpu(b, &device))
            .collect();
        let asp_conv = cpu
            .asp_conv
            .as_ref()
            .map(|a| FlexConv1dBlock::from_cpu(a, &device));
        let fc = FlexLinearBlock::from_cpu(&cpu.fc, &device);
        Self {
            device,
            tdnn_layers,
            cam_blocks,
            asp_conv,
            fc,
        }
    }

    fn forward_chw(&self, chw: Vec<f32>, t_frames: usize) -> Result<Vec<f32>> {
        let mut x = Tensor::<3>::from_data(
            TensorData::new(chw, [1, SPEAKER_FBANK_MELS, t_frames]),
            &self.device,
        );
        for layer in &self.tdnn_layers {
            x = activation::relu(layer.forward(x));
        }
        for cam in &self.cam_blocks {
            x = cam.forward(x);
        }

        // Attentive or uniform mean + std statistics pooling across time dimension 2.
        let [b, c, t_out] = x.dims();
        let (mean, std) = if let Some(ref asp) = self.asp_conv {
            let attn_logits = asp.forward(x.clone());
            let weights = activation::softmax(attn_logits, 2); // [1, 1 or C, T]
            let mean = (x.clone() * weights.clone()).sum_dim(2); // [1, C, 1]
            let centered = x - mean.clone();
            let var = (centered.clone() * centered * weights)
                .sum_dim(2)
                .clamp_min(1e-6);
            (mean.reshape([b, c]), var.sqrt().reshape([b, c]))
        } else {
            let mean = x.clone().mean_dim(2); // [1, C, 1]
            let centered = x - mean.clone();
            let var = if t_out > 1 {
                (centered.clone() * centered).mean_dim(2).clamp_min(1e-6)
            } else {
                Tensor::<3>::zeros([b, c, 1], &self.device) + 1e-3
            };
            (mean.reshape([b, c]), var.sqrt().reshape([b, c]))
        };

        let stats = Tensor::cat(vec![mean, std], 1); // [1, 2*C]
        let logits = self.fc.forward(stats); // [1, embedding_dim]
        let raw = logits
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| DuplexError::Protocol(format!("read Flex speaker embedding: {e:?}")))?;
        let raw_f64: Vec<f64> = raw.into_iter().map(f64::from).collect();
        normalize_l2_f64(&raw_f64)
    }
}

/// Pure-CPU speaker embedding extractor loading `.safetensors` (strictly isolated from Metal/WGPU).
///
/// Uses Burn `Device::flex()` when compiled with `feature = "cpu"`, and an equivalent pure-Rust
/// CPU `f32` `Conv1d`/`CAM++`/`StatsPool`/`Linear` forward pass on the dedicated
/// `lfm3-duplex-speaker-gate` CPU thread when compiled without `feature = "cpu"`.
pub struct BurnFlexSpeakerEmbedder {
    topology: SpeakerModelTopology,
    model_sha256: String,
    embedding_dim: usize,
    cpu_model: PureCpuSpeakerModel,
    #[cfg(feature = "cpu")]
    flex_model: FlexSpeakerModel,
}

impl BurnFlexSpeakerEmbedder {
    /// Loads a speaker encoder `.safetensors` file onto CPU (Burn `Device::flex()` when
    /// `feature = "cpu"` is enabled, pure-Rust CPU `f32` otherwise; never touches Metal/WGPU).
    ///
    /// Supported tensor conventions:
    /// - `tdnn.{i}.weight` (`[out, in, k]`) / optional `tdnn.{i}.bias` (`[out]`): sequential
    ///   TDNN / ECAPA-TDNN Conv1d front-end layers (`i = 0, 1, ...`, or `tdnn1.weight` legacy).
    /// - Optional `cam.{i}.{local_conv,gate_fc1,gate_fc2,proj}.weight` for `CAM++` blocks.
    /// - Optional `asp.weight` (`[1, hidden, 1]` or `[hidden, hidden, 1]`) for attentive stats pooling.
    /// - Final projection `fc.weight` (or `embedding.weight`) `[embedding_dim, 2 * hidden]` + optional bias.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| {
            DuplexError::Protocol(format!("read speaker model {}: {e}", path.display()))
        })?;
        Self::from_safetensors_bytes(&bytes)
    }

    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self> {
        let model_sha256 = sha256_hex(bytes);
        let parsed = parse_safetensors_f32_bytes(bytes)?;

        // Collect TDNN layers in index order: `tdnn.0.weight`, `tdnn.1.weight`, ... or `tdnn1.weight`
        let mut tdnn_layers = Vec::new();
        for idx in 0..32usize {
            let key_dot = format!("tdnn.{idx}.weight");
            if let Some(t) = parsed.tensors.get(&key_dot) {
                let bias = parsed.tensors.get(&format!("tdnn.{idx}.bias"));
                tdnn_layers.push(CpuConv1dBlock::from_raw(&key_dot, t, bias)?);
            } else if idx > 0 {
                break;
            }
        }
        if tdnn_layers.is_empty() {
            for idx in 1..32usize {
                let key = format!("tdnn{idx}.weight");
                if let Some(t) = parsed.tensors.get(&key) {
                    let bias = parsed.tensors.get(&format!("tdnn{idx}.bias"));
                    tdnn_layers.push(CpuConv1dBlock::from_raw(&key, t, bias)?);
                } else {
                    break;
                }
            }
        }
        if tdnn_layers.is_empty() {
            return Err(DuplexError::Protocol(
                "speaker safetensors missing tdnn.0.weight / tdnn1.weight layer".into(),
            ));
        }
        let first_in_ch = tdnn_layers[0].in_ch;
        if first_in_ch != SPEAKER_FBANK_MELS {
            return Err(DuplexError::Protocol(format!(
                "speaker model first TDNN input channels {first_in_ch} != {SPEAKER_FBANK_MELS} Mel bins"
            )));
        }

        // Optional CAM++ context-aware masking blocks: `cam.{i}.*`
        let mut cam_blocks = Vec::new();
        for idx in 0..32usize {
            let local_key = format!("cam.{idx}.local_conv.weight");
            let Some(local_t) = parsed.tensors.get(&local_key) else {
                break;
            };
            let local_conv = CpuConv1dBlock::from_raw(
                &local_key,
                local_t,
                parsed.tensors.get(&format!("cam.{idx}.local_conv.bias")),
            )?;
            let g1_key = format!("cam.{idx}.gate_fc1.weight");
            let g1_t = parsed
                .tensors
                .get(&g1_key)
                .ok_or_else(|| DuplexError::Protocol(format!("missing CAM++ tensor '{g1_key}'")))?;
            let gate_fc1 = CpuConv1dBlock::from_raw(
                &g1_key,
                g1_t,
                parsed.tensors.get(&format!("cam.{idx}.gate_fc1.bias")),
            )?;
            let g2_key = format!("cam.{idx}.gate_fc2.weight");
            let g2_t = parsed
                .tensors
                .get(&g2_key)
                .ok_or_else(|| DuplexError::Protocol(format!("missing CAM++ tensor '{g2_key}'")))?;
            let gate_fc2 = CpuConv1dBlock::from_raw(
                &g2_key,
                g2_t,
                parsed.tensors.get(&format!("cam.{idx}.gate_fc2.bias")),
            )?;
            let proj_key = format!("cam.{idx}.proj.weight");
            let proj_t = parsed.tensors.get(&proj_key).ok_or_else(|| {
                DuplexError::Protocol(format!("missing CAM++ tensor '{proj_key}'"))
            })?;
            let proj = CpuConv1dBlock::from_raw(
                &proj_key,
                proj_t,
                parsed.tensors.get(&format!("cam.{idx}.proj.bias")),
            )?;
            cam_blocks.push(CpuCamBlock {
                local_conv,
                gate_fc1,
                gate_fc2,
                proj,
            });
        }

        let asp_conv = if let Some(asp_t) = parsed.tensors.get("asp.weight") {
            Some(CpuConv1dBlock::from_raw(
                "asp.weight",
                asp_t,
                parsed.tensors.get("asp.bias"),
            )?)
        } else {
            None
        };

        let (fc_key, fc_t, fc_bias) = if let Some(t) = parsed.tensors.get("fc.weight") {
            ("fc.weight", t, parsed.tensors.get("fc.bias"))
        } else if let Some(t) = parsed.tensors.get("embedding.weight") {
            ("embedding.weight", t, parsed.tensors.get("embedding.bias"))
        } else {
            return Err(DuplexError::Protocol(
                "speaker safetensors missing fc.weight / embedding.weight".into(),
            ));
        };
        if fc_t.shape.len() != 2 {
            return Err(DuplexError::Protocol(format!(
                "speaker tensor '{fc_key}' expected 2D [embed_dim, 2*hidden], got {:?}",
                fc_t.shape
            )));
        }
        let embedding_dim = fc_t.shape[0];
        let fc_in = fc_t.shape[1];
        let last_ch = if let Some(last_cam) = cam_blocks.last() {
            last_cam.proj.out_ch
        } else {
            tdnn_layers.last().unwrap().out_ch
        };
        if fc_in != last_ch * 2 {
            return Err(DuplexError::Protocol(format!(
                "speaker '{fc_key}' in_dim {fc_in} != 2 * last_ch ({})",
                last_ch * 2
            )));
        }
        let fc_bias_vec = if let Some(b) = fc_bias {
            if b.shape.as_slice() != [embedding_dim] {
                return Err(DuplexError::Protocol(format!(
                    "speaker fc bias shape {:?} != [{embedding_dim}]",
                    b.shape
                )));
            }
            Some(b.data.clone())
        } else {
            None
        };

        let topology = if !cam_blocks.is_empty()
            || parsed
                .metadata
                .get("arch")
                .is_some_and(|a| a.to_ascii_lowercase().contains("cam"))
        {
            SpeakerModelTopology::CamPlusPlus
        } else {
            SpeakerModelTopology::EcapaTdnn
        };

        let cpu_model = PureCpuSpeakerModel {
            tdnn_layers,
            cam_blocks,
            asp_conv,
            fc: CpuLinearBlock {
                in_dim: fc_in,
                out_dim: embedding_dim,
                weight: fc_t.data.clone(),
                bias: fc_bias_vec,
            },
        };
        #[cfg(feature = "cpu")]
        let flex_model = FlexSpeakerModel::from_cpu(&cpu_model);

        Ok(Self {
            topology,
            model_sha256,
            embedding_dim,
            cpu_model,
            #[cfg(feature = "cpu")]
            flex_model,
        })
    }

    pub fn topology(&self) -> SpeakerModelTopology {
        self.topology
    }

    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    pub fn model_sha256(&self) -> &str {
        &self.model_sha256
    }

    /// Identifies the active CPU compute backend (`"burn_flex_cpu"` or `"pure_rust_cpu_f32"`).
    /// Guaranteed never to return or touch Metal/WGPU in any build configuration.
    pub const fn cpu_backend_label(&self) -> &'static str {
        #[cfg(feature = "cpu")]
        {
            "burn_flex_cpu"
        }
        #[cfg(not(feature = "cpu"))]
        {
            "pure_rust_cpu_f32"
        }
    }

    fn pack_fbank_chw(pcm_16k: &[f32]) -> (Vec<f32>, usize) {
        let fbank = extract_log_mel_fbank_80(pcm_16k);
        let t_frames = fbank.len();
        let mut chw = vec![0.0_f32; SPEAKER_FBANK_MELS * t_frames];
        for (t, fr) in fbank.iter().enumerate() {
            for (m, &val) in fr.iter().enumerate() {
                chw[m * t_frames + t] = val;
            }
        }
        (chw, t_frames)
    }

    /// Runs 80-dim log-Mel Fbank + pure-Rust CPU `f32` forward pass and returns an L2-normalized
    /// speaker embedding (always callable in every feature configuration, including parity tests
    /// under `feature = "cpu"`).
    pub fn embed_pcm_16k_pure_cpu(&self, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        let (chw, t_frames) = Self::pack_fbank_chw(pcm_16k);
        self.cpu_model.forward_chw(&chw, t_frames)
    }

    /// Runs 80-dim log-Mel Fbank + CPU forward pass (`Device::flex()` under `feature = "cpu"`,
    /// pure-Rust CPU `f32` otherwise; strictly never touches Metal/WGPU) and returns an
    /// L2-normalized speaker embedding.
    pub fn embed_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        let (chw, t_frames) = Self::pack_fbank_chw(pcm_16k);
        #[cfg(feature = "cpu")]
        {
            self.flex_model.forward_chw(chw, t_frames)
        }
        #[cfg(not(feature = "cpu"))]
        {
            self.cpu_model.forward_chw(&chw, t_frames)
        }
    }
}

impl SpeakerEmbedder for BurnFlexSpeakerEmbedder {
    fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    fn embed_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        BurnFlexSpeakerEmbedder::embed_pcm_16k(self, pcm_16k)
    }

    fn model_sha256(&self) -> &str {
        &self.model_sha256
    }
}

// ============================================================================
// Adapter 2: DeterministicFixtureEmbedder (Zero-Weight Test Double)
// ============================================================================

/// Zero-weight deterministic test double implementing the private `SpeakerEmbedder` seam.
///
/// Maps acoustic energy distribution (low-band 80–550 Hz vs mid/high-band 550–3400 Hz) into a
/// clean L2-normalized embedding, with optional simulated latency for timeout/stale-ticket tests.
#[derive(Clone, Debug)]
pub struct DeterministicFixtureEmbedder {
    dim: usize,
    model_sha256: String,
    simulated_delay: Duration,
}

impl DeterministicFixtureEmbedder {
    pub fn new(dim: usize) -> Self {
        Self {
            dim: dim.max(4),
            model_sha256: "deterministic-fixture-embedder-v1".to_string(),
            simulated_delay: Duration::ZERO,
        }
    }

    pub fn with_simulated_delay(mut self, delay: Duration) -> Self {
        self.simulated_delay = delay;
        self
    }

    /// Computes a deterministic L2-normalized embedding from 16 kHz PCM based on zero-crossing
    /// rate and low/mid/high spectral balance (distinguishes low-F0 owner tones from high-F0
    /// bystander/video tones reliably with zero weights).
    pub fn compute_embedding(dim: usize, pcm_16k: &[f32]) -> Vec<f32> {
        let d = dim.max(4);
        if pcm_16k.is_empty() {
            let mut v = vec![0.0_f32; d];
            v[0] = 1.0;
            return v;
        }
        let mut zcr = 0usize;
        for i in 0..pcm_16k.len().saturating_sub(1) {
            if pcm_16k[i] * pcm_16k[i + 1] < 0.0 {
                zcr += 1;
            }
        }
        let zcr_ratio = (zcr as f64) / (pcm_16k.len().max(1) as f64);
        // Estimated dominant frequency in Hz from ZCR: f ≈ zcr_ratio * sr / 2.
        let est_hz = zcr_ratio * (f64::from(AUDIO_IN_SAMPLE_RATE) * 0.5);
        // Smooth orthogonal angular encoding over [100 Hz .. 1800 Hz] -> [0 .. pi/2]
        let theta = ((est_hz - 200.0) / 800.0).clamp(0.0, 1.0) * std::f64::consts::FRAC_PI_2;
        let mut emb = vec![0.0_f32; d];
        emb[0] = theta.cos() as f32;
        emb[1] = theta.sin() as f32;
        let norm = l2_norm(&emb).max(1e-6);
        for slot in &mut emb {
            *slot /= norm;
        }
        emb
    }
}

impl SpeakerEmbedder for DeterministicFixtureEmbedder {
    fn embedding_dim(&self) -> usize {
        self.dim
    }

    fn embed_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        if !self.simulated_delay.is_zero() {
            thread::sleep(self.simulated_delay);
        }
        Ok(Self::compute_embedding(self.dim, pcm_16k))
    }

    fn model_sha256(&self) -> &str {
        &self.model_sha256
    }
}

// ============================================================================
// Non-Blocking Bounded Worker Thread (`lfm3-duplex-speaker-gate`)
// ============================================================================

struct SpeakerVerifyJob {
    ticket_id: u64,
    pcm_16k: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SpeakerVerifyResult {
    pub ticket_id: u64,
    pub score: f32,
    pub is_owner: bool,
}

/// Non-blocking handle to the dedicated CPU speaker-verification worker thread.
pub(crate) struct SpeakerGateWorker {
    job_tx: Option<SyncSender<SpeakerVerifyJob>>,
    res_rx: Receiver<SpeakerVerifyResult>,
    join_handle: Option<JoinHandle<()>>,
    profile: VoiceprintProfile,
    settings: SpeakerGateSettings,
}

impl SpeakerGateWorker {
    pub(crate) fn spawn(
        embedder: Box<dyn SpeakerEmbedder>,
        profile: VoiceprintProfile,
        settings: SpeakerGateSettings,
    ) -> Result<Self> {
        settings.validate()?;
        profile.validate()?;
        if embedder.embedding_dim() != profile.embedding_dim {
            return Err(DuplexError::Protocol(format!(
                "speaker embedder dim {} != voiceprint embedding_dim {}",
                embedder.embedding_dim(),
                profile.embedding_dim
            )));
        }
        if embedder.model_sha256() != profile.model_sha256 {
            return Err(DuplexError::Protocol(format!(
                "voiceprint model_sha256 '{}' does not match loaded speaker model '{}'",
                profile.model_sha256,
                embedder.model_sha256()
            )));
        }

        let (job_tx, job_rx) = mpsc::sync_channel::<SpeakerVerifyJob>(2);
        let (res_tx, res_rx) = mpsc::channel::<SpeakerVerifyResult>();
        let worker_profile = profile.clone();
        let mut worker_embedder = embedder;

        let handle = thread::Builder::new()
            .name(SPEAKER_GATE_WORKER_THREAD_NAME.to_string())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    if let Ok(emb) = worker_embedder.embed_pcm_16k(&job.pcm_16k) {
                        let score = worker_profile.cosine_similarity(&emb);
                        let is_owner = score >= worker_profile.cosine_threshold;
                        if res_tx
                            .send(SpeakerVerifyResult {
                                ticket_id: job.ticket_id,
                                score,
                                is_owner,
                            })
                            .is_err()
                        {
                            break;
                        }
                    }
                }
            })
            .map_err(|e| DuplexError::Protocol(format!("spawn speaker-gate worker: {e}")))?;

        Ok(Self {
            job_tx: Some(job_tx),
            res_rx,
            join_handle: Some(handle),
            profile,
            settings,
        })
    }

    pub(crate) fn settings(&self) -> &SpeakerGateSettings {
        &self.settings
    }

    #[allow(dead_code)]
    pub(crate) fn profile(&self) -> &VoiceprintProfile {
        &self.profile
    }

    /// Non-blocking submission (`try_send` on bounded channel; never blocks 160 ms GPU thread).
    pub(crate) fn try_submit(&self, ticket_id: u64, pcm_16k: Vec<f32>) -> bool {
        let Some(ref tx) = self.job_tx else {
            return false;
        };
        match tx.try_send(SpeakerVerifyJob { ticket_id, pcm_16k }) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => false,
        }
    }

    /// Non-blocking poll discarding any stale results with `ticket_id < expected_ticket_id`.
    pub(crate) fn try_poll_for_ticket(
        &self,
        expected_ticket_id: u64,
    ) -> Option<SpeakerVerifyResult> {
        loop {
            match self.res_rx.try_recv() {
                Ok(res) if res.ticket_id == expected_ticket_id => return Some(res),
                Ok(_) => {
                    // Stale/late result from an earlier ticket -> discard cleanly.
                    continue;
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => return None,
            }
        }
    }

    /// Drains any pending results left in the channel (called on turn/session reset).
    pub(crate) fn drain_stale_results(&self) {
        while self.res_rx.try_recv().is_ok() {}
    }
}

impl Drop for SpeakerGateWorker {
    fn drop(&mut self) {
        self.job_tx.take();
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// Pure-Rust Utilities: Minimal Safetensors F32 Loader, SHA-256, & WAV 16 kHz Reader
// ============================================================================

#[derive(Clone, Debug)]
struct RawTensorF32 {
    shape: Vec<usize>,
    data: Vec<f32>,
}

struct ParsedSafetensors {
    metadata: HashMap<String, String>,
    tensors: HashMap<String, RawTensorF32>,
}

fn parse_safetensors_f32_bytes(bytes: &[u8]) -> Result<ParsedSafetensors> {
    if bytes.len() < 8 {
        return Err(DuplexError::Protocol(
            "safetensors buffer shorter than 8 bytes".into(),
        ));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| DuplexError::Protocol("safetensors header length overflow".into()))?;
    if data_start > bytes.len() {
        return Err(DuplexError::Protocol(format!(
            "safetensors header_len {header_len} exceeds file length {}",
            bytes.len()
        )));
    }
    let header: Value = serde_json::from_slice(&bytes[8..data_start])?;
    let obj = header
        .as_object()
        .ok_or_else(|| DuplexError::Protocol("safetensors header is not a JSON object".into()))?;

    let mut metadata = HashMap::new();
    let mut tensors = HashMap::new();
    let raw_data = &bytes[data_start..];

    for (k, v) in obj {
        if k == "__metadata__" {
            if let Some(m) = v.as_object() {
                for (mk, mv) in m {
                    if let Some(s) = mv.as_str() {
                        metadata.insert(mk.clone(), s.to_string());
                    }
                }
            }
            continue;
        }
        let dtype = v.get("dtype").and_then(Value::as_str).unwrap_or("");
        if dtype != "F32" {
            return Err(DuplexError::Protocol(format!(
                "speaker tensor '{k}' has dtype '{dtype}', expected 'F32'"
            )));
        }
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| DuplexError::Protocol(format!("tensor '{k}' missing shape")))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| DuplexError::Protocol(format!("invalid dim in '{k}'")))
            })
            .collect::<Result<_>>()?;
        let offsets = v
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| DuplexError::Protocol(format!("tensor '{k}' missing data_offsets")))?;
        if offsets.len() != 2 {
            return Err(DuplexError::Protocol(format!(
                "tensor '{k}' data_offsets must have len 2"
            )));
        }
        let s0 = offsets[0].as_u64().unwrap_or(0) as usize;
        let s1 = offsets[1].as_u64().unwrap_or(0) as usize;
        if s1 < s0 || s1 > raw_data.len() || !(s1 - s0).is_multiple_of(4) {
            return Err(DuplexError::Protocol(format!(
                "invalid byte range [{s0}, {s1}) for tensor '{k}'"
            )));
        }
        let expected_elems: usize = shape.iter().copied().product();
        let actual_elems = (s1 - s0) / 4;
        if actual_elems != expected_elems {
            return Err(DuplexError::Protocol(format!(
                "tensor '{k}' elem count {actual_elems} != shape product {expected_elems}"
            )));
        }
        let mut data = Vec::with_capacity(actual_elems);
        for &chunk in raw_data[s0..s1].as_chunks::<4>().0 {
            data.push(f32::from_le_bytes(chunk));
        }
        tensors.insert(k.clone(), RawTensorF32 { shape, data });
    }
    Ok(ParsedSafetensors { metadata, tensors })
}

/// Serializes F32 tensors + optional string metadata into a valid `.safetensors` byte buffer.
pub fn encode_safetensors_f32(
    tensors: &[(&str, &[usize], &[f32])],
    metadata: Option<&HashMap<String, String>>,
) -> Result<Vec<u8>> {
    let mut header = serde_json::Map::new();
    if let Some(meta) = metadata {
        let mut meta_obj = serde_json::Map::new();
        for (k, v) in meta {
            meta_obj.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), Value::Object(meta_obj));
    }
    let mut data_buf = Vec::new();
    for &(name, shape, values) in tensors {
        let expected: usize = shape.iter().copied().product();
        if values.len() != expected {
            return Err(DuplexError::Protocol(format!(
                "encode_safetensors_f32: tensor '{name}' len {} != shape product {expected}",
                values.len()
            )));
        }
        let start = data_buf.len();
        for &v in values {
            data_buf.extend_from_slice(&v.to_le_bytes());
        }
        let end = data_buf.len();
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header))?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data_buf);
    Ok(out)
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest (zero external crates).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

fn l2_norm(v: &[f32]) -> f32 {
    let s: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    s.sqrt() as f32
}

fn normalize_l2_f64(v: &[f64]) -> Result<Vec<f32>> {
    let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err(DuplexError::Protocol(
            "cannot L2-normalize zero speaker embedding".into(),
        ));
    }
    Ok(v.iter().map(|&x| (x / norm) as f32).collect())
}

/// Pure-Rust RIFF/WAVE reader returning mono PCM resampled to `target_sr` Hz (PCM16 or F32).
pub fn read_wav_mono_resampled(path: &Path, target_sr: u32) -> Result<Vec<f32>> {
    let bytes = fs::read(path)
        .map_err(|e| DuplexError::Protocol(format!("read WAV {}: {e}", path.display())))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(DuplexError::Protocol(format!(
            "invalid RIFF/WAVE header in {}",
            path.display()
        )));
    }
    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(bytes.len());
        let body = &bytes[body_start..body_end];
        if id == b"fmt " && body.len() >= 16 {
            audio_fmt = u16::from_le_bytes(body[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(body[14..16].try_into().unwrap());
        } else if id == b"data" {
            data_slice = Some(body);
        }
        pos = body_start + size + (size & 1);
    }

    let raw = data_slice.ok_or_else(|| {
        DuplexError::Protocol(format!("WAV {} missing data chunk", path.display()))
    })?;
    if channels == 0 || sample_rate == 0 {
        return Err(DuplexError::Protocol(format!(
            "WAV {} missing fmt metadata",
            path.display()
        )));
    }
    let ch = channels as usize;
    let samples_interleaved: Vec<f32> = match (audio_fmt, bits_per_sample) {
        (1, 16) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
            .collect(),
        (3, 32) => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        _ => {
            return Err(DuplexError::Protocol(format!(
                "unsupported WAV format={} bits={} in {} (expected PCM16 or IEEE F32)",
                audio_fmt,
                bits_per_sample,
                path.display()
            )));
        }
    };

    let frames = samples_interleaved.len() / ch;
    let mut mono = Vec::with_capacity(frames);
    let inv_ch = 1.0_f32 / (ch as f32);
    for f in 0..frames {
        let mut s = 0.0_f32;
        for c in 0..ch {
            s += samples_interleaved[f * ch + c];
        }
        mono.push(s * inv_ch);
    }

    if sample_rate == target_sr {
        Ok(mono)
    } else {
        let mut resampler = AntiAliasingResampler::new(sample_rate, target_sr)?;
        Ok(resampler.process_vec(&mono))
    }
}

/// Reads a WAV file into mono 16 kHz `f32` PCM.
pub fn read_wav_mono_16k(path: &Path) -> Result<Vec<f32>> {
    read_wav_mono_resampled(path, AUDIO_IN_SAMPLE_RATE)
}

/// Writes mono `f32` PCM as a standard 16-bit signed PCM RIFF/WAVE file.
pub fn write_wav_mono_i16(path: &Path, sample_rate: u32, pcm: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            DuplexError::Protocol(format!("create WAV parent dir {}: {e}", parent.display()))
        })?;
    }
    let data_bytes = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, out)
        .map_err(|e| DuplexError::Protocol(format!("write WAV {}: {e}", path.display())))
}
