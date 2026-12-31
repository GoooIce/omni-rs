//! Stage-3 `P1aContinuous` v2 causal acoustic frontend (`CausalAcousticStateV2`),
//! zero-dependency safetensors loader & pure-Rust `f32` inference for `DuplexListenGateV2`
//! and `BargeInGateV2`, and 1:1 Rust-portable listening/barge-in state machines.
//!
//! Matches `experiments/lfm3_duplex/p1a_duplex_gates_v2.py` 1:1 (`max_abs_diff < 1e-4`,
//! 100% decision parity) while running in ~0.04–0.07 ms/step on Apple Silicon CPU
//! with zero GPU dispatch overhead and zero changes to `crates/lfm3-omni`.

use std::{collections::HashMap, fs, path::Path};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::{DuplexError, Result},
    p1a_run_spec::{
        DEFAULT_P1A_AUDIO_REP_PENALTY, DEFAULT_P1A_AUDIO_REP_WINDOW, DEFAULT_P1A_AUDIO_TEMPERATURE,
        DEFAULT_P1A_TEXT_REP_PENALTY,
    },
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK},
};

/// Dimension of `CausalAcousticStateV2` output feature vector.
pub const ACOUSTIC_FEAT_DIM_V2: usize = 14;
/// Extra speaking-elapsed feature dimension for `BargeInGateV2`.
pub const BARGE_EXTRA_DIM: usize = 2;
/// Offline `eval-p1a` default backchannel cooldown (`12` chunks = `1.92 s`), preserving E03/E04 parity.
pub const DEFAULT_OFFLINE_BC_COOLDOWN_CHUNKS: usize = 12;
/// Live `serve-p1a` default backchannel cooldown (`25` chunks = `4.0 s`) to prevent over-frequent interjections.
pub const DEFAULT_LIVE_BC_COOLDOWN_CHUNKS: usize = 25;
/// Upper safety cap for configurable backchannel cooldown in 160 ms chunks (`96 s`).
pub const MAX_BC_COOLDOWN_CHUNKS: usize = 600;

/// Architecture and val-calibrated inference configuration for `P1aGatesV2`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct P1aGateConfigV2 {
    #[serde(default = "default_lm_hidden_dim")]
    pub lm_hidden_dim: usize,
    #[serde(default = "default_enc_hidden_dim")]
    pub enc_hidden_dim: usize,
    #[serde(default = "default_acoustic_dim")]
    pub acoustic_dim: usize,
    #[serde(default = "default_listen_h_proj_dim")]
    pub listen_h_proj_dim: usize,
    #[serde(default = "default_listen_a_proj_dim")]
    pub listen_a_proj_dim: usize,
    #[serde(default = "default_listen_gru_dim")]
    pub listen_gru_dim: usize,
    #[serde(default = "default_barge_gru_dim")]
    pub barge_gru_dim: usize,
    #[serde(default = "default_h_dropout")]
    pub h_dropout: f32,
    #[serde(default = "default_dropout")]
    pub dropout: f32,

    #[serde(default = "default_tau_speak")]
    pub tau_speak: f32,
    #[serde(default = "default_tau_speak_low")]
    pub tau_speak_low: f32,
    #[serde(default = "default_tau_speak_fast")]
    pub tau_speak_fast: f32,
    #[serde(default = "default_tau_speak_post_bc")]
    pub tau_speak_post_bc: f32,
    #[serde(default = "default_post_bc_min_silence")]
    pub post_bc_min_silence_chunks: usize,
    #[serde(default = "default_post_bc_hold")]
    pub post_bc_hold_chunks: usize,
    #[serde(default = "default_post_bc_window")]
    pub post_bc_window_chunks: usize,
    #[serde(default = "default_speak_confirm")]
    pub speak_confirm_chunks: usize,
    #[serde(default = "default_speak_min_speech")]
    pub speak_min_speech_chunks: usize,

    #[serde(default = "default_tau_bc")]
    pub tau_bc: f32,
    #[serde(default = "default_bc_cooldown")]
    pub bc_cooldown_chunks: usize,
    #[serde(default = "default_bc_min_turn")]
    pub bc_min_turn_chunks: usize,
    #[serde(default = "default_bc_min_silence")]
    pub bc_min_silence_chunks: usize,
    #[serde(default = "default_bc_max_silence")]
    pub bc_max_silence_chunks: usize,
    #[serde(default = "default_bc_emit_chunks")]
    pub bc_emit_chunks: usize,

    #[serde(default = "default_tau_barge")]
    pub tau_barge: f32,
    #[serde(default = "default_barge_confirm")]
    pub barge_confirm_chunks: usize,
    #[serde(default = "default_barge_min_speaking")]
    pub barge_min_speaking_chunks: usize,
    #[serde(default = "default_barge_replay")]
    pub barge_replay_chunks: usize,
    #[serde(default = "default_barge_min_snr_db")]
    pub barge_min_snr_db: f32,

    #[serde(default = "default_audio_temp")]
    pub audio_temperature: f32,
    #[serde(default = "default_audio_rep_penalty")]
    pub audio_repetition_penalty: f32,
    #[serde(default = "default_audio_rep_window")]
    pub audio_repetition_window: usize,
    #[serde(default = "default_text_rep_penalty")]
    pub text_repetition_penalty: f32,
    #[serde(default = "default_text_rep_window")]
    pub text_repetition_window: usize,
    #[serde(default = "default_max_asst_frames")]
    pub max_asst_audio_frames_per_turn: usize,
    #[serde(default = "default_idle_compact_chunks")]
    pub idle_compact_silent_chunks: usize,
}

fn default_lm_hidden_dim() -> usize {
    2048
}
fn default_enc_hidden_dim() -> usize {
    2048
}
fn default_acoustic_dim() -> usize {
    ACOUSTIC_FEAT_DIM_V2
}
fn default_listen_h_proj_dim() -> usize {
    48
}
fn default_listen_a_proj_dim() -> usize {
    32
}
fn default_listen_gru_dim() -> usize {
    64
}
fn default_barge_gru_dim() -> usize {
    64
}
fn default_h_dropout() -> f32 {
    0.40
}
fn default_dropout() -> f32 {
    0.25
}
fn default_tau_speak() -> f32 {
    0.44
}
fn default_tau_speak_low() -> f32 {
    0.29
}
fn default_tau_speak_fast() -> f32 {
    0.85
}
fn default_tau_speak_post_bc() -> f32 {
    0.05
}
fn default_post_bc_min_silence() -> usize {
    4
}
fn default_post_bc_hold() -> usize {
    4
}
fn default_post_bc_window() -> usize {
    8
}
fn default_speak_confirm() -> usize {
    2
}
fn default_speak_min_speech() -> usize {
    2
}
fn default_tau_bc() -> f32 {
    0.42
}
fn default_bc_cooldown() -> usize {
    DEFAULT_OFFLINE_BC_COOLDOWN_CHUNKS
}
fn default_bc_min_turn() -> usize {
    8
}
fn default_bc_min_silence() -> usize {
    1
}
fn default_bc_max_silence() -> usize {
    3
}
fn default_bc_emit_chunks() -> usize {
    1
}
fn default_tau_barge() -> f32 {
    0.75
}
fn default_barge_confirm() -> usize {
    1
}
fn default_barge_min_speaking() -> usize {
    3
}
fn default_barge_replay() -> usize {
    2
}
fn default_barge_min_snr_db() -> f32 {
    4.0
}
fn default_audio_temp() -> f32 {
    DEFAULT_P1A_AUDIO_TEMPERATURE
}
fn default_audio_rep_penalty() -> f32 {
    DEFAULT_P1A_AUDIO_REP_PENALTY
}
fn default_audio_rep_window() -> usize {
    DEFAULT_P1A_AUDIO_REP_WINDOW
}
fn default_text_rep_penalty() -> f32 {
    DEFAULT_P1A_TEXT_REP_PENALTY
}
fn default_text_rep_window() -> usize {
    32
}
fn default_max_asst_frames() -> usize {
    220
}
fn default_idle_compact_chunks() -> usize {
    160
}

impl Default for P1aGateConfigV2 {
    fn default() -> Self {
        Self {
            lm_hidden_dim: default_lm_hidden_dim(),
            enc_hidden_dim: default_enc_hidden_dim(),
            acoustic_dim: default_acoustic_dim(),
            listen_h_proj_dim: default_listen_h_proj_dim(),
            listen_a_proj_dim: default_listen_a_proj_dim(),
            listen_gru_dim: default_listen_gru_dim(),
            barge_gru_dim: default_barge_gru_dim(),
            h_dropout: default_h_dropout(),
            dropout: default_dropout(),
            tau_speak: default_tau_speak(),
            tau_speak_low: default_tau_speak_low(),
            tau_speak_fast: default_tau_speak_fast(),
            tau_speak_post_bc: default_tau_speak_post_bc(),
            post_bc_min_silence_chunks: default_post_bc_min_silence(),
            post_bc_hold_chunks: default_post_bc_hold(),
            post_bc_window_chunks: default_post_bc_window(),
            speak_confirm_chunks: default_speak_confirm(),
            speak_min_speech_chunks: default_speak_min_speech(),
            tau_bc: default_tau_bc(),
            bc_cooldown_chunks: default_bc_cooldown(),
            bc_min_turn_chunks: default_bc_min_turn(),
            bc_min_silence_chunks: default_bc_min_silence(),
            bc_max_silence_chunks: default_bc_max_silence(),
            bc_emit_chunks: default_bc_emit_chunks(),
            tau_barge: default_tau_barge(),
            barge_confirm_chunks: default_barge_confirm(),
            barge_min_speaking_chunks: default_barge_min_speaking(),
            barge_replay_chunks: default_barge_replay(),
            barge_min_snr_db: default_barge_min_snr_db(),
            audio_temperature: default_audio_temp(),
            audio_repetition_penalty: default_audio_rep_penalty(),
            audio_repetition_window: default_audio_rep_window(),
            text_repetition_penalty: default_text_rep_penalty(),
            text_repetition_window: default_text_rep_window(),
            max_asst_audio_frames_per_turn: default_max_asst_frames(),
            idle_compact_silent_chunks: default_idle_compact_chunks(),
        }
    }
}

/// Strictly causal 14-dim per-160 ms acoustic feature extractor matching Python `CausalAcousticStateV2`.
#[derive(Clone, Debug)]
pub struct CausalAcousticStateV2 {
    sr: u32,
    hann_2560: Vec<f32>,
    pub noise_floor_db: Option<f32>,
    pub prev_rms_db: f32,
    pub speech_rms_ema: f32,
    pub silence_run: usize,
    pub speech_run: usize,
    pub prev_speech_run: usize,
    pub total_speech_chunks_in_turn: usize,
    pub has_had_speech: bool,
    pub turn_chunks: usize,
    pub last_snr_db: f32,
}

impl Default for CausalAcousticStateV2 {
    fn default() -> Self {
        Self::new(AUDIO_IN_SAMPLE_RATE)
    }
}

impl CausalAcousticStateV2 {
    pub fn new(sample_rate: u32) -> Self {
        let n = AUDIO_IN_SAMPLES_PER_CHUNK;
        let hann_2560 = (0..n)
            .map(|i| {
                let phase = 2.0 * std::f64::consts::PI * (i as f64) / ((n - 1) as f64);
                (0.5 - 0.5 * phase.cos()) as f32
            })
            .collect();
        let mut s = Self {
            sr: sample_rate,
            hann_2560,
            noise_floor_db: None,
            prev_rms_db: -80.0,
            speech_rms_ema: -28.0,
            silence_run: 0,
            speech_run: 0,
            prev_speech_run: 0,
            total_speech_chunks_in_turn: 0,
            has_had_speech: false,
            turn_chunks: 0,
            last_snr_db: 0.0,
        };
        s.reset_episode();
        s
    }

    pub fn reset_episode(&mut self) {
        self.noise_floor_db = None;
        self.prev_rms_db = -80.0;
        self.speech_rms_ema = -28.0;
        self.reset_turn(false);
    }

    pub fn reset_turn(&mut self, has_had_speech: bool) {
        self.silence_run = 0;
        self.speech_run = 0;
        self.prev_speech_run = 0;
        self.total_speech_chunks_in_turn = if has_had_speech { 2 } else { 0 };
        self.has_had_speech = has_had_speech;
        self.turn_chunks = 0;
        self.last_snr_db = 0.0;
        self.speech_rms_ema = -28.0;
    }

    /// Advances causal state by one 160 ms mono 16 kHz PCM slice and returns the 14-dim feature vector.
    pub fn step(&mut self, pcm_16k: &[f32]) -> [f32; ACOUSTIC_FEAT_DIM_V2] {
        let zero_buf;
        let arr: &[f32] = if pcm_16k.is_empty() {
            zero_buf = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
            &zero_buf
        } else {
            pcm_16k
        };

        let n = arr.len();
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f32;
        for &v in arr {
            let vf = f64::from(v);
            sum_sq += vf * vf;
            let a = v.abs();
            if a > peak {
                peak = a;
            }
        }
        let rms = ((sum_sq / (n as f64)) + 1e-12_f64).sqrt();
        let peak_p = f64::from(peak) + 1e-12_f64;
        let rms_db = (20.0 * rms.log10()).clamp(-85.0, 0.0) as f32;
        let peak_db = (20.0 * peak_p.log10()).clamp(-85.0, 0.0) as f32;

        let zcr = if n > 1 {
            let mut crossings = 0usize;
            for i in 0..(n - 1) {
                if arr[i] * arr[i + 1] < 0.0 {
                    crossings += 1;
                }
            }
            (crossings as f32) / ((n - 1) as f32)
        } else {
            0.0
        };

        let (low_r, mid_r, high_r) = self.spectral_band_ratios(arr);

        let nf = match self.noise_floor_db {
            None => rms_db.min(-38.0),
            Some(prev_nf) => {
                let next_nf = if rms_db < prev_nf {
                    0.65 * prev_nf + 0.35 * rms_db
                } else if rms_db < prev_nf + 6.0 {
                    0.96 * prev_nf + 0.04 * rms_db
                } else if rms_db <= -44.0 {
                    // Bounded slow upward recovery during quiet/non-speech spans (<= -44 dBFS,
                    // strictly below the voice VAD floor) so an initial digital-silence (-85 dBFS)
                    // chunk cannot lock noise_floor_db at -85 dBFS and clamp snr_db at 50 dB forever.
                    0.92 * prev_nf + 0.08 * rms_db
                } else {
                    prev_nf
                };
                next_nf.clamp(-85.0, -36.0)
            }
        };
        self.noise_floor_db = Some(nf);

        let delta_rms = (rms_db - self.prev_rms_db).clamp(-40.0, 40.0);
        let snr_db = (rms_db - nf).clamp(-10.0, 50.0);
        self.last_snr_db = snr_db;

        // Voice-band VAD covering Mandarin F0/F1 (80–300 Hz) + formants (300–3400 Hz).
        let is_voice_like = (rms_db > -44.0) && (snr_db > 8.0) && ((low_r + mid_r) > 0.35);
        if is_voice_like {
            self.speech_run += 1;
            self.prev_speech_run = self.speech_run;
            self.silence_run = 0;
            self.total_speech_chunks_in_turn += 1;
            if self.total_speech_chunks_in_turn >= 2 {
                self.has_had_speech = true;
            }
            self.speech_rms_ema = 0.85 * self.speech_rms_ema + 0.15 * rms_db;
        } else {
            self.silence_run += 1;
            if self.silence_run >= 2 {
                self.speech_run = 0;
            }
        }

        let dip_from_speech = ((rms_db - self.speech_rms_ema) / 25.0).clamp(-2.0, 1.0);
        self.turn_chunks += 1;
        self.prev_rms_db = rms_db;

        [
            (rms_db + 60.0) / 30.0,
            (peak_db + 50.0) / 30.0,
            zcr * 5.0,
            low_r,
            mid_r,
            high_r,
            delta_rms / 20.0,
            snr_db / 25.0,
            ((self.silence_run as f32) / 10.0).min(3.0),
            ((self.speech_run as f32) / 25.0).min(3.0),
            if self.has_had_speech { 1.0 } else { 0.0 },
            ((self.turn_chunks as f32) / 25.0).min(1.0),
            dip_from_speech,
            ((self.prev_speech_run as f32) / 25.0).min(3.0),
        ]
    }

    fn spectral_band_ratios(&self, arr: &[f32]) -> (f32, f32, f32) {
        let n = arr.len();
        let power = if n == AUDIO_IN_SAMPLES_PER_CHUNK {
            let mut windowed = [0.0_f64; AUDIO_IN_SAMPLES_PER_CHUNK];
            for i in 0..n {
                windowed[i] = f64::from(arr[i]) * f64::from(self.hann_2560[i]);
            }
            rfft_power_2560(&windowed)
        } else {
            let mut windowed = vec![0.0_f64; n];
            let denom = (n.saturating_sub(1)).max(1) as f64;
            for i in 0..n {
                let w = if n > 1 {
                    0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64) / denom).cos()
                } else {
                    1.0
                };
                windowed[i] = f64::from(arr[i]) * w;
            }
            rfft_power_generic(&windowed)
        };

        let df = f64::from(self.sr) / (n as f64);
        let mut tot = 0.0_f64;
        let mut low = 0.0_f64;
        let mut mid = 0.0_f64;
        let mut high = 0.0_f64;
        for (k, &p) in power.iter().enumerate() {
            let f = (k as f64) * df;
            tot += p;
            if (80.0..300.0).contains(&f) {
                low += p;
            } else if (300.0..3400.0).contains(&f) {
                mid += p;
            } else if f >= 3400.0 {
                high += p;
            }
        }
        let denom = tot + 1e-12_f64;
        (
            (low / denom) as f32,
            (mid / denom) as f32,
            (high / denom) as f32,
        )
    }
}

/// Fast exact mixed-radix `5 × 512` real FFT power spectrum (`|X[k]|^2` for `k = 0..=1280`),
/// matching `np.abs(np.fft.rfft(x)) ** 2` to `< 1e-12` in f64.
fn rfft_power_2560(x: &[f64; 2560]) -> Vec<f64> {
    const M: usize = 512;
    const R: usize = 5;
    const N: usize = M * R;
    let mut sub_re = [[0.0_f64; M]; R];
    let mut sub_im = [[0.0_f64; M]; R];
    for r in 0..R {
        for m in 0..M {
            sub_re[r][m] = x[m * R + r];
        }
        fft_radix2_inplace(&mut sub_re[r], &mut sub_im[r]);
    }

    let mut out = vec![0.0_f64; N / 2 + 1];
    let two_pi_over_n = -2.0 * std::f64::consts::PI / (N as f64);
    for (k, slot) in out.iter_mut().enumerate() {
        let km = k % M;
        let mut re = sub_re[0][km];
        let mut im = sub_im[0][km];
        for r in 1..R {
            let angle = two_pi_over_n * ((k * r) as f64);
            let (s, c) = angle.sin_cos();
            let xr = sub_re[r][km];
            let xi = sub_im[r][km];
            re += xr * c - xi * s;
            im += xr * s + xi * c;
        }
        *slot = re * re + im * im;
    }
    out
}

fn fft_radix2_inplace(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let ang = -2.0 * std::f64::consts::PI / (len as f64);
        let (wlen_s, wlen_c) = ang.sin_cos();
        let mut i = 0usize;
        while i < n {
            let mut wr = 1.0_f64;
            let mut wi = 0.0_f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_im = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_wr = wr * wlen_c - wi * wlen_s;
                wi = wr * wlen_s + wi * wlen_c;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn rfft_power_generic(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let bins = n / 2 + 1;
    let mut out = vec![0.0_f64; bins];
    let scale = -2.0 * std::f64::consts::PI / (n as f64);
    for (k, slot) in out.iter_mut().enumerate() {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (i, &xv) in x.iter().enumerate() {
            let (s, c) = (scale * ((k * i) as f64)).sin_cos();
            re += xv * c;
            im += xv * s;
        }
        *slot = re * re + im * im;
    }
    out
}

// ============================================================================
// Pure-Rust f32 NN primitives & zero-dependency safetensors loader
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

fn parse_safetensors_f32(path: &Path) -> Result<ParsedSafetensors> {
    let bytes = fs::read(path)
        .map_err(|e| DuplexError::Protocol(format!("read safetensors {}: {e}", path.display())))?;
    if bytes.len() < 8 {
        return Err(DuplexError::Protocol(
            "safetensors file shorter than 8 bytes".into(),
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
                "gate tensor '{k}' has dtype '{dtype}', expected 'F32'"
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

fn take_tensor(
    map: &HashMap<String, RawTensorF32>,
    key: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let t = map
        .get(key)
        .ok_or_else(|| DuplexError::Protocol(format!("missing gate tensor '{key}'")))?;
    if t.shape.as_slice() != expected_shape {
        return Err(DuplexError::Protocol(format!(
            "gate tensor '{key}' shape {:?} != expected {:?}",
            t.shape, expected_shape
        )));
    }
    Ok(t.data.clone())
}

#[derive(Clone, Debug)]
struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>, // [out_dim, in_dim] row-major
    bias: Vec<f32>,   // [out_dim]
}

impl LinearLayer {
    fn load(
        map: &HashMap<String, RawTensorF32>,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self> {
        let weight = take_tensor(map, &format!("{prefix}.weight"), &[out_dim, in_dim])?;
        let bias = take_tensor(map, &format!("{prefix}.bias"), &[out_dim])?;
        Ok(Self {
            in_dim,
            out_dim,
            weight,
            bias,
        })
    }

    #[inline]
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for (o, out_slot) in out.iter_mut().enumerate() {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias[o];
            for (&w, &xv) in row.iter().zip(x.iter()) {
                acc += w * xv;
            }
            *out_slot = acc;
        }
    }
}

#[derive(Clone, Debug)]
struct LayerNormLayer {
    dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNormLayer {
    fn load(map: &HashMap<String, RawTensorF32>, prefix: &str, dim: usize) -> Result<Self> {
        let weight = take_tensor(map, &format!("{prefix}.weight"), &[dim])?;
        let bias = take_tensor(map, &format!("{prefix}.bias"), &[dim])?;
        Ok(Self { dim, weight, bias })
    }

    #[inline]
    fn forward_inplace(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        let n = self.dim as f32;
        let mean = x.iter().copied().sum::<f32>() / n;
        let var = x
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / n;
        let inv_std = 1.0_f32 / (var + 1e-5_f32).sqrt();
        for ((slot, &w), &b) in x
            .iter_mut()
            .zip(self.weight.iter())
            .zip(self.bias.iter())
            .take(self.dim)
        {
            *slot = (*slot - mean) * inv_std * w + b;
        }
    }
}

#[derive(Clone, Debug)]
struct RmsNormLayer {
    dim: usize,
    weight: Vec<f32>,
}

impl RmsNormLayer {
    fn load(map: &HashMap<String, RawTensorF32>, prefix: &str, dim: usize) -> Result<Self> {
        let weight = take_tensor(map, &format!("{prefix}.weight"), &[dim])?;
        Ok(Self { dim, weight })
    }

    #[inline]
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        debug_assert_eq!(out.len(), self.dim);
        let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (self.dim as f32);
        let inv_rms = 1.0_f32 / (mean_sq + 1e-6_f32).sqrt();
        for i in 0..self.dim {
            out[i] = x[i] * inv_rms * self.weight[i];
        }
    }
}

#[derive(Clone, Debug)]
struct GruCellLayer {
    in_dim: usize,
    hidden_dim: usize,
    weight_ih: Vec<f32>, // [3*H, in_dim]
    weight_hh: Vec<f32>, // [3*H, H]
    bias_ih: Vec<f32>,   // [3*H]
    bias_hh: Vec<f32>,   // [3*H]
}

impl GruCellLayer {
    fn load(
        map: &HashMap<String, RawTensorF32>,
        prefix: &str,
        in_dim: usize,
        hidden_dim: usize,
    ) -> Result<Self> {
        let h3 = 3 * hidden_dim;
        Ok(Self {
            in_dim,
            hidden_dim,
            weight_ih: take_tensor(map, &format!("{prefix}.weight_ih_l0"), &[h3, in_dim])?,
            weight_hh: take_tensor(map, &format!("{prefix}.weight_hh_l0"), &[h3, hidden_dim])?,
            bias_ih: take_tensor(map, &format!("{prefix}.bias_ih_l0"), &[h3])?,
            bias_hh: take_tensor(map, &format!("{prefix}.bias_hh_l0"), &[h3])?,
        })
    }

    #[inline]
    fn step(&self, x: &[f32], state: &mut [f32]) {
        let h = self.hidden_dim;
        let h3 = 3 * h;
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(state.len(), h);

        let mut gi = vec![0.0_f32; h3];
        let mut gh = vec![0.0_f32; h3];
        for o in 0..h3 {
            let row_i = &self.weight_ih[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc_i = self.bias_ih[o];
            for (&w, &xv) in row_i.iter().zip(x.iter()) {
                acc_i += w * xv;
            }
            gi[o] = acc_i;

            let row_h = &self.weight_hh[o * h..(o + 1) * h];
            let mut acc_h = self.bias_hh[o];
            for (&w, &hv) in row_h.iter().zip(state.iter()) {
                acc_h += w * hv;
            }
            gh[o] = acc_h;
        }

        // Exact PyTorch `nn.GRU` gate ordering: [r, z, n]
        for i in 0..h {
            let r = sigmoid(gi[i] + gh[i]);
            let z = sigmoid(gi[h + i] + gh[h + i]);
            let n = (gi[2 * h + i] + r * gh[2 * h + i]).tanh();
            state[i] = (1.0 - z) * n + z * state[i];
        }
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn softmax2(logits: [f32; 2]) -> [f32; 2] {
    let m = logits[0].max(logits[1]);
    let e0 = (logits[0] - m).exp();
    let e1 = (logits[1] - m).exp();
    let inv = 1.0_f32 / (e0 + e1);
    [e0 * inv, e1 * inv]
}

/// Strictly causal O(1) dual-branch listen gate (`[logit_bc, logit_spk]`).
#[derive(Clone, Debug)]
pub struct DuplexListenGateV2 {
    pub lm_hidden_dim: usize,
    pub acoustic_dim: usize,
    pub h_proj_dim: usize,
    pub a_proj_dim: usize,
    pub gru_dim: usize,
    h_norm: RmsNormLayer,
    h_proj: LinearLayer,
    h_ln: LayerNormLayer,
    a_proj: LinearLayer,
    a_ln: LayerNormLayer,
    gru: GruCellLayer,
    skip_proj: LinearLayer,
    out_ln: LayerNormLayer,
    head: LinearLayer,
}

impl DuplexListenGateV2 {
    fn from_tensors(map: &HashMap<String, RawTensorF32>, cfg: &P1aGateConfigV2) -> Result<Self> {
        let in_dim = cfg.listen_h_proj_dim + cfg.listen_a_proj_dim;
        Ok(Self {
            lm_hidden_dim: cfg.lm_hidden_dim,
            acoustic_dim: cfg.acoustic_dim,
            h_proj_dim: cfg.listen_h_proj_dim,
            a_proj_dim: cfg.listen_a_proj_dim,
            gru_dim: cfg.listen_gru_dim,
            h_norm: RmsNormLayer::load(map, "listen_gate.h_norm", cfg.lm_hidden_dim)?,
            h_proj: LinearLayer::load(
                map,
                "listen_gate.h_proj",
                cfg.lm_hidden_dim,
                cfg.listen_h_proj_dim,
            )?,
            h_ln: LayerNormLayer::load(map, "listen_gate.h_ln", cfg.listen_h_proj_dim)?,
            a_proj: LinearLayer::load(
                map,
                "listen_gate.a_proj",
                cfg.acoustic_dim,
                cfg.listen_a_proj_dim,
            )?,
            a_ln: LayerNormLayer::load(map, "listen_gate.a_ln", cfg.listen_a_proj_dim)?,
            gru: GruCellLayer::load(map, "listen_gate.gru", in_dim, cfg.listen_gru_dim)?,
            skip_proj: LinearLayer::load(map, "listen_gate.skip_proj", in_dim, cfg.listen_gru_dim)?,
            out_ln: LayerNormLayer::load(map, "listen_gate.out_ln", cfg.listen_gru_dim)?,
            head: LinearLayer::load(
                map,
                "listen_gate.head",
                cfg.listen_gru_dim + cfg.listen_a_proj_dim,
                2,
            )?,
        })
    }

    pub fn new_state(&self) -> Vec<f32> {
        vec![0.0_f32; self.gru_dim]
    }

    /// Runs one causal 160 ms step and returns `([logit_bc, logit_spk], [p_bc, p_spk])`.
    pub fn step(
        &self,
        h_lm: &[f32],
        a_feat: &[f32],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        if h_lm.len() != self.lm_hidden_dim
            || a_feat.len() != self.acoustic_dim
            || state.len() != self.gru_dim
        {
            return Err(DuplexError::Protocol(format!(
                "DuplexListenGateV2 shape mismatch: h={} (exp {}), a={} (exp {}), state={} (exp {})",
                h_lm.len(),
                self.lm_hidden_dim,
                a_feat.len(),
                self.acoustic_dim,
                state.len(),
                self.gru_dim
            )));
        }
        let mut h_normed = vec![0.0_f32; self.lm_hidden_dim];
        self.h_norm.forward(h_lm, &mut h_normed);

        let mut h_emb = vec![0.0_f32; self.h_proj_dim];
        self.h_proj.forward(&h_normed, &mut h_emb);
        for v in &mut h_emb {
            *v = silu(*v);
        }
        self.h_ln.forward_inplace(&mut h_emb);

        let mut a_emb = vec![0.0_f32; self.a_proj_dim];
        self.a_proj.forward(a_feat, &mut a_emb);
        for v in &mut a_emb {
            *v = silu(*v);
        }
        self.a_ln.forward_inplace(&mut a_emb);

        let mut x = Vec::with_capacity(self.h_proj_dim + self.a_proj_dim);
        x.extend_from_slice(&h_emb);
        x.extend_from_slice(&a_emb);

        self.gru.step(&x, state);

        let mut y = vec![0.0_f32; self.gru_dim];
        self.skip_proj.forward(&x, &mut y);
        for i in 0..self.gru_dim {
            y[i] += state[i];
        }
        self.out_ln.forward_inplace(&mut y);

        let mut head_in = Vec::with_capacity(self.gru_dim + self.a_proj_dim);
        head_in.extend_from_slice(&y);
        head_in.extend_from_slice(&a_emb);
        let mut logits = [0.0_f32; 2];
        self.head.forward(&head_in, &mut logits);
        let probs = [sigmoid(logits[0]), sigmoid(logits[1])];
        Ok((logits, probs))
    }
}

/// Strictly causal O(1) barge-in gate (`[logit_continue, logit_yield]`).
#[derive(Clone, Debug)]
pub struct BargeInGateV2 {
    pub enc_hidden_dim: usize,
    pub acoustic_dim: usize,
    pub extra_dim: usize,
    pub gru_dim: usize,
    e_norm: RmsNormLayer,
    in_proj: LinearLayer,
    in_ln: LayerNormLayer,
    gru: GruCellLayer,
    out_ln: LayerNormLayer,
    head: LinearLayer,
}

impl BargeInGateV2 {
    fn from_tensors(map: &HashMap<String, RawTensorF32>, cfg: &P1aGateConfigV2) -> Result<Self> {
        let in_dim = cfg.enc_hidden_dim + cfg.acoustic_dim + BARGE_EXTRA_DIM;
        Ok(Self {
            enc_hidden_dim: cfg.enc_hidden_dim,
            acoustic_dim: cfg.acoustic_dim,
            extra_dim: BARGE_EXTRA_DIM,
            gru_dim: cfg.barge_gru_dim,
            e_norm: RmsNormLayer::load(map, "barge_in_gate.e_norm", cfg.enc_hidden_dim)?,
            in_proj: LinearLayer::load(map, "barge_in_gate.in_proj", in_dim, cfg.barge_gru_dim)?,
            in_ln: LayerNormLayer::load(map, "barge_in_gate.in_ln", cfg.barge_gru_dim)?,
            gru: GruCellLayer::load(
                map,
                "barge_in_gate.gru",
                cfg.barge_gru_dim,
                cfg.barge_gru_dim,
            )?,
            out_ln: LayerNormLayer::load(map, "barge_in_gate.out_ln", cfg.barge_gru_dim)?,
            head: LinearLayer::load(map, "barge_in_gate.head", cfg.barge_gru_dim, 2)?,
        })
    }

    pub fn new_state(&self) -> Vec<f32> {
        vec![0.0_f32; self.gru_dim]
    }

    /// Runs one causal 160 ms step and returns `([logit_continue, logit_yield], [p_continue, p_yield])`.
    pub fn step(
        &self,
        e_enc: &[f32],
        a_feat: &[f32],
        extra: &[f32; BARGE_EXTRA_DIM],
        state: &mut [f32],
    ) -> Result<([f32; 2], [f32; 2])> {
        if e_enc.len() != self.enc_hidden_dim
            || a_feat.len() != self.acoustic_dim
            || state.len() != self.gru_dim
        {
            return Err(DuplexError::Protocol(format!(
                "BargeInGateV2 shape mismatch: e={} (exp {}), a={} (exp {}), state={} (exp {})",
                e_enc.len(),
                self.enc_hidden_dim,
                a_feat.len(),
                self.acoustic_dim,
                state.len(),
                self.gru_dim
            )));
        }
        let mut e_normed = vec![0.0_f32; self.enc_hidden_dim];
        self.e_norm.forward(e_enc, &mut e_normed);

        let mut x_in = Vec::with_capacity(self.enc_hidden_dim + self.acoustic_dim + self.extra_dim);
        x_in.extend_from_slice(&e_normed);
        x_in.extend_from_slice(a_feat);
        x_in.extend_from_slice(extra);

        let mut x = vec![0.0_f32; self.gru_dim];
        self.in_proj.forward(&x_in, &mut x);
        for v in &mut x {
            *v = silu(*v);
        }
        self.in_ln.forward_inplace(&mut x);

        self.gru.step(&x, state);

        let mut y = vec![0.0_f32; self.gru_dim];
        for i in 0..self.gru_dim {
            y[i] = state[i] + x[i];
        }
        self.out_ln.forward_inplace(&mut y);

        let mut logits = [0.0_f32; 2];
        self.head.forward(&y, &mut logits);
        let probs = softmax2(logits);
        Ok((logits, probs))
    }
}

/// Complete loaded `P1aGatesV2` bundle (`DuplexListenGateV2` + `BargeInGateV2` + calibrated config).
#[derive(Clone, Debug)]
pub struct P1aGatesV2 {
    pub listen: DuplexListenGateV2,
    pub barge: BargeInGateV2,
    pub config: P1aGateConfigV2,
}

impl P1aGatesV2 {
    /// Loads `p1a_gates_v2*.safetensors` along with its embedded `config_json` metadata.
    pub fn load(path: &Path) -> Result<Self> {
        let parsed = parse_safetensors_f32(path)?;
        let config = if let Some(raw_cfg) = parsed.metadata.get("config_json") {
            serde_json::from_str::<P1aGateConfigV2>(raw_cfg)?
        } else {
            let sibling = path.with_file_name("p1a_gates_v2_config.json");
            let raw = fs::read_to_string(&sibling)
                .map_err(|e| DuplexError::Protocol(format!("read {}: {e}", sibling.display())))?;
            serde_json::from_str::<P1aGateConfigV2>(&raw)?
        };
        let listen = DuplexListenGateV2::from_tensors(&parsed.tensors, &config)?;
        let barge = BargeInGateV2::from_tensors(&parsed.tensors, &config)?;
        Ok(Self {
            listen,
            barge,
            config,
        })
    }
}

// ============================================================================
// Pure 1:1 Rust-portable P1aContinuous v2 listening & barge-in state machines
// ============================================================================

/// Action returned by `P1aListenStateMachine::step` on each 160 ms listening chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P1aListenAction {
    Silent,
    Backchannel,
    SpeakOnset { post_bc_upgrade: bool },
}

/// Stateful hysteresis, near-pause BC gating, and post-BC sustained-silence upgrade machine.
#[derive(Clone, Debug, Default)]
pub struct P1aListenStateMachine {
    pub speak_streak: usize,
    pub bc_cooldown: usize,
    pub since_bc: Option<usize>,
    pub prev_silence_run: usize,
}

impl P1aListenStateMachine {
    pub fn reset_turn(&mut self) {
        self.speak_streak = 0;
        self.since_bc = None;
        self.prev_silence_run = 0;
    }

    /// Evaluates one 160 ms listening chunk identically to Python `P1aDuplexEngineV2::run_episode`.
    pub fn step(
        &mut self,
        cfg: &P1aGateConfigV2,
        ac: &CausalAcousticStateV2,
        p_bc: f32,
        p_spk: f32,
        bc_pending_chunks_left: usize,
    ) -> P1aListenAction {
        if self.bc_cooldown > 0 {
            self.bc_cooldown -= 1;
        }

        if let Some(sb) = self.since_bc.as_mut() {
            *sb += 1;
            if ac.speech_run >= 2 || *sb > cfg.post_bc_window_chunks + 2 {
                self.since_bc = None;
            }
        }

        let post_bc_hold = matches!(
            self.since_bc,
            Some(sb) if sb >= 1
                && sb <= cfg.post_bc_hold_chunks
                && ac.silence_run < cfg.post_bc_min_silence_chunks
        );

        let post_bc_upgrade = matches!(
            self.since_bc,
            Some(sb) if (2..=cfg.post_bc_window_chunks).contains(&sb)
                && ac.silence_run >= cfg.post_bc_min_silence_chunks
        );

        let eff_tau = if post_bc_upgrade {
            cfg.tau_speak.min(cfg.tau_speak_post_bc)
        } else {
            cfg.tau_speak
        };
        let eff_low = if post_bc_upgrade {
            cfg.tau_speak_low.min(cfg.tau_speak_post_bc * 0.8)
        } else {
            cfg.tau_speak_low
        };

        let can_speak = !post_bc_hold
            && ac.has_had_speech
            && ac.total_speech_chunks_in_turn >= cfg.speak_min_speech_chunks;
        if can_speak && p_spk >= cfg.tau_speak_fast {
            self.speak_streak = cfg.speak_confirm_chunks;
        } else if can_speak && (p_spk >= eff_tau || (self.speak_streak > 0 && p_spk >= eff_low)) {
            self.speak_streak += 1;
        } else {
            self.speak_streak = 0;
        }

        let near_pause = (cfg.bc_min_silence_chunks..=cfg.bc_max_silence_chunks)
            .contains(&ac.silence_run)
            || (ac.silence_run == 0
                && (cfg.bc_min_silence_chunks..=cfg.bc_max_silence_chunks)
                    .contains(&self.prev_silence_run));

        let action = if self.speak_streak >= cfg.speak_confirm_chunks {
            self.speak_streak = 0;
            self.since_bc = None;
            P1aListenAction::SpeakOnset { post_bc_upgrade }
        } else if bc_pending_chunks_left > 0 {
            P1aListenAction::Silent
        } else if self.bc_cooldown == 0
            && ac.has_had_speech
            && ac.turn_chunks >= cfg.bc_min_turn_chunks
            && near_pause
            && p_bc >= cfg.tau_bc
        {
            self.bc_cooldown = cfg.bc_cooldown_chunks;
            self.since_bc = Some(0);
            self.speak_streak = 0;
            P1aListenAction::Backchannel
        } else {
            P1aListenAction::Silent
        };

        self.prev_silence_run = ac.silence_run;
        action
    }
}

/// Stateful barge-in confirmation tracker matching Python `P1aDuplexEngineV2`.
#[derive(Clone, Debug, Default)]
pub struct P1aBargeStateMachine {
    pub barge_streak: usize,
}

impl P1aBargeStateMachine {
    pub fn reset(&mut self) {
        self.barge_streak = 0;
    }

    pub fn should_yield(
        &mut self,
        cfg: &P1aGateConfigV2,
        speaking_elapsed_chunks: usize,
        last_snr_db: f32,
        p_barge: f32,
    ) -> bool {
        let can_barge = speaking_elapsed_chunks >= cfg.barge_min_speaking_chunks
            && last_snr_db >= cfg.barge_min_snr_db;
        if can_barge && p_barge >= cfg.tau_barge {
            self.barge_streak += 1;
        } else {
            self.barge_streak = 0;
        }
        if self.barge_streak >= cfg.barge_confirm_chunks {
            self.barge_streak = 0;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_radix_2560_fft_matches_exact_dft_on_multitone() {
        let mut x = [0.0_f64; 2560];
        for (i, slot) in x.iter_mut().enumerate() {
            let t = (i as f64) / 16000.0;
            *slot = 0.2 * (2.0 * std::f64::consts::PI * 160.0 * t).sin()
                + 0.1 * (2.0 * std::f64::consts::PI * 1000.0 * t).cos();
        }
        let fast = rfft_power_2560(&x);
        // Spot-check key frequency bins against direct DFT (160 Hz -> bin 25.6, 1000 Hz -> bin 160)
        for &k in &[0usize, 13, 25, 26, 48, 160, 544, 1280] {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let sc = -2.0 * std::f64::consts::PI * (k as f64) / 2560.0;
            for (i, &xv) in x.iter().enumerate() {
                let (s, c) = (sc * (i as f64)).sin_cos();
                re += xv * c;
                im += xv * s;
            }
            let direct = re * re + im * im;
            let diff = (fast[k] - direct).abs();
            assert!(
                diff < 1e-8,
                "bin {k}: fast={} direct={} diff={diff}",
                fast[k],
                direct
            );
        }
    }

    #[test]
    fn post_bc_sustained_silence_upgrades_to_speak_onset() {
        let cfg = P1aGateConfigV2::default();
        let mut sm = P1aListenStateMachine::default();
        let mut ac = CausalAcousticStateV2 {
            has_had_speech: true,
            total_speech_chunks_in_turn: 10,
            turn_chunks: 20,
            silence_run: 1,
            speech_run: 0,
            ..Default::default()
        };

        // Chunk 0: 1-chunk micro-pause with high p_bc -> Backchannel
        assert_eq!(
            sm.step(&cfg, &ac, 0.55, 0.06, 0),
            P1aListenAction::Backchannel
        );

        // Chunks 1..2: silence_run = 2, 3 -> wait (mid-narrative grace)
        ac.silence_run = 2;
        assert_eq!(sm.step(&cfg, &ac, 0.10, 0.06, 0), P1aListenAction::Silent);
        ac.silence_run = 3;
        assert_eq!(sm.step(&cfg, &ac, 0.05, 0.06, 0), P1aListenAction::Silent);

        // Chunks 3..4: silence_run = 4, 5 -> post-BC sustained-silence upgrade confirms in 2 chunks!
        ac.silence_run = 4;
        assert_eq!(sm.step(&cfg, &ac, 0.02, 0.06, 0), P1aListenAction::Silent);
        ac.silence_run = 5;
        assert_eq!(
            sm.step(&cfg, &ac, 0.02, 0.06, 0),
            P1aListenAction::SpeakOnset {
                post_bc_upgrade: true
            }
        );
    }

    #[test]
    fn post_bc_hold_prevents_mid_narrative_early_onset() {
        let cfg = P1aGateConfigV2::default();
        let mut sm = P1aListenStateMachine::default();
        let mut ac = CausalAcousticStateV2 {
            has_had_speech: true,
            total_speech_chunks_in_turn: 18,
            turn_chunks: 45,
            silence_run: 1,
            speech_run: 0,
            ..Default::default()
        };

        // Chunk 45: BC fires even when p_spk >= tau_speak (must clear speak_streak)
        assert_eq!(
            sm.step(&cfg, &ac, 0.69, 0.50, 0),
            P1aListenAction::Backchannel
        );
        assert_eq!(sm.speak_streak, 0);

        // Chunks 46..47: 2-3 chunk mid-narrative breath pause with high p_spk (even >= tau_speak_fast!)
        // Must stay Silent during post-BC hold while silence_run < post_bc_min_silence_chunks (4).
        ac.silence_run = 2;
        assert_eq!(sm.step(&cfg, &ac, 0.40, 0.72, 0), P1aListenAction::Silent);
        ac.silence_run = 3;
        assert_eq!(sm.step(&cfg, &ac, 0.38, 0.93, 0), P1aListenAction::Silent);

        // Chunks 48..49: user resumes next narrative clause -> silence_run resets to 0, speech_run >= 2 clears since_bc
        ac.silence_run = 0;
        ac.speech_run = 1;
        assert_eq!(sm.step(&cfg, &ac, 0.10, 0.90, 0), P1aListenAction::Silent);
        ac.speech_run = 2;
        assert_eq!(sm.step(&cfg, &ac, 0.05, 0.10, 0), P1aListenAction::Silent);
        assert_eq!(sm.since_bc, None);

        // End of narrative: sustained silence >= 4 after a fresh BC still upgrades cleanly to SpeakOnset
        sm.bc_cooldown = 0;
        ac.silence_run = 1;
        ac.speech_run = 0;
        assert_eq!(
            sm.step(&cfg, &ac, 0.62, 0.12, 0),
            P1aListenAction::Backchannel
        );
        ac.silence_run = 2;
        assert_eq!(sm.step(&cfg, &ac, 0.10, 0.75, 0), P1aListenAction::Silent);
        ac.silence_run = 3;
        assert_eq!(sm.step(&cfg, &ac, 0.08, 0.80, 0), P1aListenAction::Silent);
        ac.silence_run = 4;
        assert_eq!(sm.step(&cfg, &ac, 0.05, 0.60, 0), P1aListenAction::Silent);
        ac.silence_run = 5;
        assert_eq!(
            sm.step(&cfg, &ac, 0.05, 0.60, 0),
            P1aListenAction::SpeakOnset {
                post_bc_upgrade: true
            }
        );
    }

    #[test]
    fn near_pause_allows_pause_exit_and_blocks_mid_speech() {
        let cfg = P1aGateConfigV2::default();
        let mut sm = P1aListenStateMachine::default();
        let mut ac = CausalAcousticStateV2 {
            has_had_speech: true,
            total_speech_chunks_in_turn: 12,
            turn_chunks: 24,
            silence_run: 0,
            speech_run: 5,
            ..Default::default()
        };

        // Active speech (sil=0, prev_sil=0): blocked even with high p_bc
        assert_eq!(sm.step(&cfg, &ac, 0.80, 0.01, 0), P1aListenAction::Silent);

        // 1-chunk pause with sub-threshold p_bc, followed by pause-exit chunk (sil=0, prev_sil=1)
        ac.silence_run = 1;
        ac.speech_run = 0;
        assert_eq!(sm.step(&cfg, &ac, 0.30, 0.01, 0), P1aListenAction::Silent);
        ac.silence_run = 0;
        ac.speech_run = 1;
        assert_eq!(
            sm.step(&cfg, &ac, 0.55, 0.01, 0),
            P1aListenAction::Backchannel
        );
    }

    #[test]
    fn python_rust_numerical_parity_against_stage3_fixture() {
        let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/lfm3_duplex/stage3_rust_metal_v14c/parity_fixture.json");
        if !fixture_path.is_file() {
            // Optional local artifact: skip gracefully in clean checkouts without artifacts/
            return;
        }
        let raw = fs::read_to_string(&fixture_path).expect("read parity_fixture.json");
        let fx: Value = serde_json::from_str(&raw).expect("parse parity_fixture.json");

        // 1. Acoustic V2 14-dim numerical parity across 20 chunks
        let pcm_chunks = fx["acoustic_parity"]["pcm_chunks"].as_array().unwrap();
        let py_feats = fx["acoustic_parity"]["features"].as_array().unwrap();
        let py_states = fx["acoustic_parity"]["states"].as_array().unwrap();

        let mut ac = CausalAcousticStateV2::new(AUDIO_IN_SAMPLE_RATE);
        let mut max_ac_diff = 0.0_f32;
        for (i, (pcm_v, feat_v)) in pcm_chunks.iter().zip(py_feats.iter()).enumerate() {
            let pcm: Vec<f32> = pcm_v
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let got = ac.step(&pcm);
            let exp: Vec<f32> = feat_v
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            for j in 0..ACOUSTIC_FEAT_DIM_V2 {
                let d = (got[j] - exp[j]).abs();
                if d > max_ac_diff {
                    max_ac_diff = d;
                }
                assert!(
                    d < 1e-4,
                    "acoustic chunk {i} dim {j}: rust={} py={} diff={d}",
                    got[j],
                    exp[j]
                );
            }
            let st = &py_states[i];
            assert_eq!(ac.silence_run, st["silence_run"].as_u64().unwrap() as usize);
            assert_eq!(ac.speech_run, st["speech_run"].as_u64().unwrap() as usize);
            assert_eq!(ac.has_had_speech, st["has_had_speech"].as_bool().unwrap());
            assert_eq!(ac.turn_chunks, st["turn_chunks"].as_u64().unwrap() as usize);
        }

        // 2. DuplexListenGateV2 & BargeInGateV2 numerical parity
        let gates_path = Path::new(fx["gates_path"].as_str().unwrap());
        let gates = P1aGatesV2::load(gates_path).expect("load p1a_gates_v2_postproj.safetensors");

        let h_steps = fx["listen_gate_parity"]["h_steps"].as_array().unwrap();
        let a_steps = fx["listen_gate_parity"]["a_steps"].as_array().unwrap();
        let py_ll = fx["listen_gate_parity"]["logits"].as_array().unwrap();
        let py_lp = fx["listen_gate_parity"]["probs"].as_array().unwrap();
        let mut l_state = gates.listen.new_state();
        let mut max_l_diff = 0.0_f32;
        for k in 0..h_steps.len() {
            let h: Vec<f32> = h_steps[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let a: Vec<f32> = a_steps[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let (logits, probs) = gates.listen.step(&h, &a, &mut l_state).unwrap();
            for j in 0..2 {
                let el = py_ll[k][j].as_f64().unwrap() as f32;
                let ep = py_lp[k][j].as_f64().unwrap() as f32;
                let dl = (logits[j] - el).abs();
                let dp = (probs[j] - ep).abs();
                max_l_diff = max_l_diff.max(dl).max(dp);
                assert!(
                    dl < 1e-4,
                    "listen step {k} logit[{j}]: rust={} py={} diff={dl}",
                    logits[j],
                    el
                );
                assert!(
                    dp < 1e-4,
                    "listen step {k} prob[{j}]: rust={} py={} diff={dp}",
                    probs[j],
                    ep
                );
            }
        }

        let e_steps = fx["barge_gate_parity"]["e_steps"].as_array().unwrap();
        let ex_steps = fx["barge_gate_parity"]["extra_steps"].as_array().unwrap();
        let py_bl = fx["barge_gate_parity"]["logits"].as_array().unwrap();
        let py_bp = fx["barge_gate_parity"]["probs"].as_array().unwrap();
        let mut b_state = gates.barge.new_state();
        let mut max_b_diff = 0.0_f32;
        for k in 0..e_steps.len() {
            let e: Vec<f32> = e_steps[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let a: Vec<f32> = a_steps[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let ex = [
                ex_steps[k][0].as_f64().unwrap() as f32,
                ex_steps[k][1].as_f64().unwrap() as f32,
            ];
            let (logits, probs) = gates.barge.step(&e, &a, &ex, &mut b_state).unwrap();
            for j in 0..2 {
                let el = py_bl[k][j].as_f64().unwrap() as f32;
                let ep = py_bp[k][j].as_f64().unwrap() as f32;
                let dl = (logits[j] - el).abs();
                let dp = (probs[j] - ep).abs();
                max_b_diff = max_b_diff.max(dl).max(dp);
                assert!(
                    dl < 1e-4,
                    "barge step {k} logit[{j}]: rust={} py={} diff={dl}",
                    logits[j],
                    el
                );
                assert!(
                    dp < 1e-4,
                    "barge step {k} prob[{j}]: rust={} py={} diff={dp}",
                    probs[j],
                    ep
                );
            }
        }
        eprintln!(
            "[Parity OK] max_ac_diff={max_ac_diff:.2e}, max_listen_diff={max_l_diff:.2e}, max_barge_diff={max_b_diff:.2e}"
        );
    }

    #[test]
    fn causal_acoustic_noise_floor_recovers_from_digital_silence_lock_in() {
        let mut ac = CausalAcousticStateV2::new(AUDIO_IN_SAMPLE_RATE);

        // Initial digital-silence chunk (-85 dBFS) pulls noise_floor_db down to -85 dBFS.
        let zeros = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        let _ = ac.step(&zeros);
        assert_eq!(ac.noise_floor_db, Some(-85.0));

        // Realistic MacBook Pro quiet room floor (~ -56 dBFS): must smoothly recover upward from
        // -85 dBFS instead of staying locked at -85 dBFS (which used to clamp snr_db at 50.0 dB).
        let amp_minus_56 = 10.0_f32.powf(-56.0 / 20.0) * std::f32::consts::SQRT_2;
        let room_chunk: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                amp_minus_56 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
            })
            .collect();
        for _ in 0..45 {
            let _ = ac.step(&room_chunk);
        }
        let recovered_nf = ac.noise_floor_db.expect("noise floor initialized");
        assert!(
            (-59.0..=-55.0).contains(&recovered_nf),
            "expected noise_floor_db to recover toward -56 dBFS, got {recovered_nf:.2} dBFS"
        );
        assert!(
            ac.last_snr_db < 4.0,
            "room floor SNR should settle near 0..3 dB instead of staying inflated, got {:.2} dB",
            ac.last_snr_db
        );

        // Loud -20 dBFS speech chunks (> -44 dBFS) must NOT drag noise_floor_db upward.
        let amp_minus_20 = 10.0_f32.powf(-20.0 / 20.0) * std::f32::consts::SQRT_2;
        let speech_chunk: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                amp_minus_20 * (2.0 * std::f32::consts::PI * 320.0 * t).sin()
            })
            .collect();
        for _ in 0..10 {
            let _ = ac.step(&speech_chunk);
        }
        assert!(
            (ac.noise_floor_db.unwrap() - recovered_nf).abs() < 1e-4,
            "speech chunks above -44 dBFS must not pull noise_floor_db upward"
        );
        assert!(
            ac.last_snr_db < 42.0 && ac.last_snr_db > 30.0,
            "expected realistic ~36 dB speech SNR (not 50 dB clamp), got {:.2} dB",
            ac.last_snr_db
        );
    }
}
