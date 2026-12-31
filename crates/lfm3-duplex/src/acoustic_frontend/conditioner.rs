//! Capture-profile-driven strictly causal 16 kHz microphone conditioner:
//! 30 Hz DC/rumble high-pass filter + conservative speech-only AGC with read-only `SPEAKING`
//! gain hold (`<= +8.0 dB`) and `-85 dBFS` slow noise-floor recovery.
//!
//! Profile invariants enforced by construction:
//! - `OfflineBypass`: disabled (`Cow::Borrowed` zero-copy passthrough).
//! - `BrowserWebRtcAec` / `NativeHalZeroDucking`: 30 Hz HPF + speech-only AGC (`<= +14 dB`,
//!   `SPEAKING` frozen read-only hold `<= +8 dB`).
//! - `NativeVpioHardwareAec`: 30 Hz HPF only (`max_gain_db = 0.0`, `speaking_held_gain_max_db = 0.0`),
//!   eliminating VPIO double conditioning at construction time.

use std::borrow::Cow;
use std::f32::consts::PI;

use crate::protocol::AUDIO_IN_SAMPLE_RATE;

/// Configuration for conservative real-time microphone conditioning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveMicConditionerConfig {
    /// Master switch for live-mic conditioning (HPF + optional speech-only AGC).
    pub enabled: bool,
    /// First-order high-pass filter cutoff frequency in Hz (removes DC & subsonic rumble).
    pub hpf_cutoff_hz: f32,
    /// Target RMS level (dBFS) for detected low-volume speech segments.
    pub target_speech_rms_db: f32,
    /// Hard upper bound on positive AGC gain in dB (`<= 14.0 dB`, `0.0` for VPIO HPF-only).
    pub max_gain_db: f32,
    /// Minimum chunk RMS (dBFS) required to consider a chunk speech for AGC adaptation.
    pub min_speech_rms_db: f32,
    /// Minimum SNR above causal noise floor (dB) required to engage speech-only AGC.
    pub min_speech_snr_db: f32,
    /// Safety ceiling on estimated post-gain noise floor (dBFS) so ambient noise is never over-boosted.
    pub max_post_noise_floor_db: f32,
    /// Optional downward-expander attenuation (dB, `<= 0.0`). Defaults to `0.0` (disabled).
    pub noise_expander_atten_db: f32,
    /// Maximum read-only positive gain (dB) held during `SPEAKING` from the level already learned
    /// during `LISTENING` (`<= 8.0 dB`, `0.0` for VPIO HPF-only).
    pub speaking_held_gain_max_db: f32,
}

impl Default for LiveMicConditionerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            hpf_cutoff_hz: 30.0,
            target_speech_rms_db: -20.0,
            max_gain_db: 14.0,
            min_speech_rms_db: -44.0,
            min_speech_snr_db: 8.0,
            max_post_noise_floor_db: -34.0,
            noise_expander_atten_db: 0.0,
            speaking_held_gain_max_db: 8.0,
        }
    }
}

impl LiveMicConditionerConfig {
    /// Disabled zero-copy passthrough for `CaptureProfile::OfflineBypass`.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            max_gain_db: 0.0,
            speaking_held_gain_max_db: 0.0,
            ..Self::default()
        }
    }

    /// 30 Hz HPF-only DC removal for `CaptureProfile::NativeVpioHardwareAec` (`max_gain_db = 0.0`),
    /// preventing double conditioning on top of CoreAudio VoiceProcessingIO.
    pub fn hpf_only_vpio() -> Self {
        Self {
            enabled: true,
            hpf_cutoff_hz: 30.0,
            max_gain_db: 0.0,
            speaking_held_gain_max_db: 0.0,
            ..Self::default()
        }
    }
}

/// Strictly causal 16 kHz live-mic conditioner: 30 Hz HPF + conservative speech-only AGC.
#[derive(Clone, Debug)]
pub struct LiveMicConditioner {
    cfg: LiveMicConditionerConfig,
    hpf_alpha: f32,
    hpf_prev_x: f32,
    hpf_prev_y: f32,
    noise_floor_db: Option<f32>,
    speech_rms_ema: f32,
    applied_gain_db: f32,
    learned_speech_gain_db: f32,
    speech_streak: usize,
    has_seen_speech: bool,
}

impl LiveMicConditioner {
    pub fn new(sample_rate: u32, cfg: LiveMicConditionerConfig) -> Self {
        let rc = 1.0_f32 / (2.0 * PI * cfg.hpf_cutoff_hz.max(1.0));
        let dt = 1.0_f32 / (sample_rate.max(1) as f32);
        let hpf_alpha = rc / (rc + dt);
        Self {
            cfg,
            hpf_alpha,
            hpf_prev_x: 0.0,
            hpf_prev_y: 0.0,
            noise_floor_db: None,
            speech_rms_ema: cfg.target_speech_rms_db,
            applied_gain_db: 0.0,
            learned_speech_gain_db: 0.0,
            speech_streak: 0,
            has_seen_speech: false,
        }
    }

    pub fn config(&self) -> LiveMicConditionerConfig {
        self.cfg
    }

    pub fn enabled(&self) -> bool {
        self.cfg.enabled
    }

    pub fn applied_gain_db(&self) -> f32 {
        self.applied_gain_db
    }

    pub fn learned_speech_gain_db(&self) -> f32 {
        self.learned_speech_gain_db
    }

    pub fn noise_floor_db(&self) -> Option<f32> {
        self.noise_floor_db
    }

    /// Resets all filter and AGC state for a brand-new session.
    pub fn reset(&mut self) {
        self.hpf_prev_x = 0.0;
        self.hpf_prev_y = 0.0;
        self.noise_floor_db = None;
        self.speech_rms_ema = self.cfg.target_speech_rms_db;
        self.applied_gain_db = 0.0;
        self.learned_speech_gain_db = 0.0;
        self.speech_streak = 0;
        self.has_seen_speech = false;
    }

    /// Resets per-turn AGC speech tracking while preserving HPF continuity, learned room floor,
    /// and the read-only `learned_speech_gain_db` held during `SPEAKING`.
    pub fn reset_turn_keep_noise_floor(&mut self) {
        self.speech_rms_ema = self.cfg.target_speech_rms_db;
        self.applied_gain_db = 0.0;
        self.speech_streak = 0;
        self.has_seen_speech = false;
    }

    fn apply_gain_and_soft_limit(mut hpf: Vec<f32>, gain_db: f32) -> Vec<f32> {
        if gain_db.abs() <= 1e-3 {
            return hpf;
        }
        let gain = 10.0_f32.powf(gain_db / 20.0);
        for sample in &mut hpf {
            let scaled = *sample * gain;
            *sample = if scaled.abs() <= 0.90 {
                scaled
            } else {
                let sign = scaled.signum();
                let excess = scaled.abs() - 0.90;
                sign * (0.90 + 0.08 * (excess / 0.08).tanh())
            };
        }
        hpf
    }

    /// Processes one 160 ms 16 kHz mono PCM chunk in strictly causal order.
    ///
    /// Returns `Cow::Borrowed(pcm_16k)` when disabled (zero-copy `OfflineBypass`).
    pub fn process_chunk_cow<'a>(
        &mut self,
        pcm_16k: &'a [f32],
        allow_positive_agc: bool,
    ) -> Cow<'a, [f32]> {
        if !self.cfg.enabled || pcm_16k.is_empty() {
            self.applied_gain_db = 0.0;
            return Cow::Borrowed(pcm_16k);
        }

        // 1. Continuous 1st-order high-pass filter removing DC offset & subsonic rumble.
        let mut hpf = Vec::with_capacity(pcm_16k.len());
        let a = self.hpf_alpha;
        let mut px = self.hpf_prev_x;
        let mut py = self.hpf_prev_y;
        let mut sum_sq = 0.0_f64;
        for &raw in pcm_16k {
            let x = if raw.is_finite() { raw } else { 0.0 };
            let y = a * (py + x - px);
            px = x;
            py = y;
            hpf.push(y);
            let yf = f64::from(y);
            sum_sq += yf * yf;
        }
        self.hpf_prev_x = px;
        self.hpf_prev_y = py;

        // HPF-only profile (e.g. `NativeVpioHardwareAec`): strictly 0.0 dB AGC gain.
        if self.cfg.max_gain_db <= 0.0 && self.cfg.noise_expander_atten_db >= -0.5 {
            self.speech_streak = 0;
            self.applied_gain_db = 0.0;
            self.learned_speech_gain_db = 0.0;
            return Cow::Owned(hpf);
        }

        if !allow_positive_agc {
            self.speech_streak = 0;
            let held_gain_db = self
                .learned_speech_gain_db
                .clamp(0.0, self.cfg.speaking_held_gain_max_db.max(0.0));
            self.applied_gain_db = held_gain_db;
            return Cow::Owned(Self::apply_gain_and_soft_limit(hpf, held_gain_db));
        }

        // 2. Causal RMS & noise floor estimation with bounded -85 dBFS upward recovery.
        let rms = ((sum_sq / (hpf.len() as f64)) + 1e-12_f64).sqrt();
        let rms_db = (20.0 * rms.log10()).clamp(-85.0, 0.0) as f32;
        let nf = match self.noise_floor_db {
            None => rms_db.min(-38.0),
            Some(prev_nf) => {
                let next_nf = if rms_db < prev_nf {
                    0.65 * prev_nf + 0.35 * rms_db
                } else if rms_db < prev_nf + 6.0 {
                    0.96 * prev_nf + 0.04 * rms_db
                } else if rms_db <= self.cfg.min_speech_rms_db {
                    0.92 * prev_nf + 0.08 * rms_db
                } else {
                    prev_nf
                };
                next_nf.clamp(-85.0, -34.0)
            }
        };
        self.noise_floor_db = Some(nf);
        let snr_db = rms_db - nf;

        // 3. Conservative speech-only AGC + optional ambient floor expander.
        let is_speech_chunk =
            rms_db > self.cfg.min_speech_rms_db && snr_db > self.cfg.min_speech_snr_db;
        let is_pure_ambient_floor = !is_speech_chunk && snr_db < 4.5 && rms_db < -30.0;

        if is_speech_chunk {
            if self.speech_streak == 0 {
                self.speech_rms_ema = rms_db;
            } else {
                self.speech_rms_ema = 0.70 * self.speech_rms_ema + 0.30 * rms_db;
            }
            self.speech_streak += 1;
            self.has_seen_speech = true;

            let raw_desired = (self.cfg.target_speech_rms_db - self.speech_rms_ema)
                .clamp(0.0, self.cfg.max_gain_db.max(0.0));
            let noise_headroom = (self.cfg.max_post_noise_floor_db - nf).max(0.0);
            let desired_gain_db = raw_desired.min(noise_headroom);
            let prev_pos = self.applied_gain_db.max(0.0);
            self.applied_gain_db = 0.40 * prev_pos + 0.60 * desired_gain_db;
            self.learned_speech_gain_db = self
                .applied_gain_db
                .clamp(0.0, self.cfg.speaking_held_gain_max_db.max(0.0));
        } else {
            self.speech_streak = 0;
            if is_pure_ambient_floor && self.cfg.noise_expander_atten_db < -0.5 {
                let target_atten = self.cfg.noise_expander_atten_db.clamp(-24.0, 0.0);
                let base = self.applied_gain_db.min(0.0);
                self.applied_gain_db = 0.35 * base + 0.65 * target_atten;
            } else if !self.has_seen_speech {
                self.applied_gain_db = 0.0;
            } else {
                self.applied_gain_db *= 0.25;
                if self.applied_gain_db.abs() < 0.25 {
                    self.applied_gain_db = 0.0;
                }
            }
        }

        Cow::Owned(Self::apply_gain_and_soft_limit(hpf, self.applied_gain_db))
    }
}

impl Default for LiveMicConditioner {
    fn default() -> Self {
        Self::new(AUDIO_IN_SAMPLE_RATE, LiveMicConditionerConfig::default())
    }
}
