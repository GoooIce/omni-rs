//! Strictly causal 14-dim per-160 ms acoustic feature state (`CausalAcousticStateV2`) unified
//! inside `acoustic_frontend` (`ADR-0025`).
//!
//! Bit-exact parity with `experiments/lfm3_duplex/p1a_duplex_gates_v2.py` (`max_abs_diff < 1e-4`),
//! including the bounded `-85 dBFS` slow upward noise-floor recovery calibrated in PR #164.

use crate::protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK};

/// Dimension of `CausalAcousticStateV2` output feature vector.
pub const ACOUSTIC_FEAT_DIM_V2: usize = 14;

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

    /// Advances causal state for a listening chunk suppressed as pure system-media echo without
    /// counting video audio as user speech or collapsing `noise_floor_db`.
    pub fn step_suppressed_media_echo(&mut self, resid_rms_db: f32) -> [f32; ACOUSTIC_FEAT_DIM_V2] {
        let clamped_rms = resid_rms_db.clamp(-85.0, -45.0);
        let nf = self.noise_floor_db.unwrap_or(-52.0);
        let delta_rms = (clamped_rms - self.prev_rms_db).clamp(-40.0, 40.0);
        let snr_db = (clamped_rms - nf).clamp(-10.0, 6.0);
        self.last_snr_db = snr_db;
        self.silence_run += 1;
        if self.silence_run >= 2 {
            self.speech_run = 0;
        }
        let dip_from_speech = ((clamped_rms - self.speech_rms_ema) / 25.0).clamp(-2.0, 1.0);
        self.turn_chunks += 1;
        self.prev_rms_db = clamped_rms;
        [
            (clamped_rms + 60.0) / 30.0,
            (clamped_rms + 50.0) / 30.0,
            0.0,
            0.0,
            0.0,
            0.0,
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
pub(crate) fn rfft_power_2560(x: &[f64; 2560]) -> Vec<f64> {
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

pub(crate) fn fft_radix2_inplace(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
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
