//! Defense Line 1: Dual-reference causal acoustic echo guard (`DualRefEchoGuard`).
//!
//! Maintains two independent 16 kHz causal delay rings:
//! 1. `assistant_ref_16k`: the assistant's own 24->16 kHz TTS playback stream (automatically
//!    attenuated by the active `SoftDuck` linear gain `10^(target_db / 20)` so residual
//!    thresholds never drift during Soft-Duck, and cleared cleanly on `Flushed`).
//! 2. `media_ref_16k`: continuous external system media playback (e.g., macOS 14.2+ CoreAudio
//!    ProcessTap zero-ducking video/music stream), NEVER cleared by assistant `Flushed`.
//!
//! Capabilities:
//! - **Listening phase**: detects and suppresses pure loudspeaker system-media playback
//!   (`ListenDisposition::SuppressMediaEcho`), preventing false turn wakes (T1–T9) while
//!   passing concurrent uncorrelated near-end human speech.
//! - **Speaking phase**: when both `assistant_ref` and `media_ref` are active, performs exact
//!   2-tap Gram-Schmidt orthogonal residual projection (`near - α_tts·tts - α_media·media`)
//!   to reject simultaneous TTS + video playback without suppressing low-correlation human speech.

use std::collections::VecDeque;

use crate::protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE};

/// Listening-phase disposition produced by `AcousticFrontEnd::prepare_chunk`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ListenDisposition {
    /// Normal continuous listening (real user speech or quiet room floor).
    #[default]
    Normal,
    /// Pure external system-media loudspeaker playback detected while listening;
    /// suppress wake/onset so background video cannot trigger false assistant turns.
    SuppressMediaEcho {
        media_corr: f32,
        media_resid_rms_db: f32,
    },
}

/// Configuration for [`DualRefEchoGuard`] (preserving PR #164 real-device calibration).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveEchoGuardConfig {
    /// Master switch for acoustic echo protection.
    pub enabled: bool,
    /// Maximum acoustic round-trip delay searched in milliseconds (`560 ms`).
    pub max_delay_ms: usize,
    /// Minimum far-end reference RMS (dBFS) over the recent window to treat playback as active.
    pub active_far_end_rms_db: f32,
    /// Waveform normalized cross-correlation threshold flagging linear speaker echo.
    pub waveform_corr_thresh: f32,
    /// Envelope normalized cross-correlation threshold flagging filtered/reverberant echo.
    pub envelope_corr_thresh: f32,
    /// Minimum near-end echo-subtracted residual RMS (dBFS) required to allow live barge-in
    /// when correlation evidence is present.
    pub min_live_barge_resid_rms_db: f32,
    /// Maximum residual RMS (dBFS) below which moderate linear correlation is classified as echo.
    pub linear_echo_max_resid_rms_db: f32,
    /// High-correlation loudspeaker echo threshold (`0.42`, PR #164 HAL calibration).
    pub strong_corr_echo_thresh: f32,
    /// Maximum residual RMS (dBFS) below which strong-correlation loudspeaker echo is suppressed.
    pub strong_corr_echo_max_resid_rms_db: f32,
    /// Minimum waveform NCC required before `faint_aec_residual` suppresses a quiet chunk (`0.22`).
    pub faint_residual_min_waveform_corr: f32,
    /// Minimum 10 ms envelope NCC required before `faint_aec_residual` suppresses a quiet chunk (`0.65`).
    pub faint_residual_min_envelope_corr: f32,
    /// Fast 1-chunk barge-in threshold when near-end residual voice is strong and uncorrelated.
    pub fast_barge_resid_rms_db: f32,
    /// Minimum `p_barge` for 1-chunk fast-path barge-in while speaker is active.
    pub fast_barge_prob: f32,
    /// Maximum waveform correlation allowed for 1-chunk fast-path barge-in.
    pub fast_barge_max_corr: f32,
    /// Consecutive chunks required for borderline live barge-in while speaker is active (`2` = `320 ms`).
    pub borderline_confirm_chunks: usize,
}

impl Default for LiveEchoGuardConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_delay_ms: 560,
            active_far_end_rms_db: -45.0,
            waveform_corr_thresh: 0.35,
            envelope_corr_thresh: 0.85,
            min_live_barge_resid_rms_db: -34.0,
            linear_echo_max_resid_rms_db: -34.0,
            strong_corr_echo_thresh: 0.42,
            strong_corr_echo_max_resid_rms_db: -26.0,
            faint_residual_min_waveform_corr: 0.22,
            faint_residual_min_envelope_corr: 0.65,
            fast_barge_resid_rms_db: -26.0,
            fast_barge_prob: 0.75,
            fast_barge_max_corr: 0.25,
            borderline_confirm_chunks: 2,
        }
    }
}

impl LiveEchoGuardConfig {
    /// Disabled echo guard for `CaptureProfile::OfflineBypass`.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    /// Calibrated defaults for `CaptureProfile::NativeHalZeroDucking` (PR #164 real-device tuning).
    pub fn for_hal_no_aec() -> Self {
        Self {
            min_live_barge_resid_rms_db: -42.0,
            fast_barge_resid_rms_db: -32.0,
            fast_barge_max_corr: 0.35,
            ..Self::default()
        }
    }
}

/// Per-chunk dual-reference acoustic echo diagnostic.
#[derive(Clone, Copy, Debug)]
pub struct DualEchoCheckResult {
    pub assistant_ref_active: bool,
    pub media_ref_active: bool,
    pub far_end_active: bool,
    pub far_end_rms_db: f32,
    pub near_rms_db: f32,
    pub resid_rms_db: f32,
    pub assistant_corr: f32,
    pub media_corr: f32,
    pub waveform_corr: f32,
    pub envelope_corr: f32,
    pub is_likely_echo: bool,
}

#[derive(Clone, Debug)]
struct SingleRefMatch {
    active: bool,
    ref_rms_db: f32,
    waveform_corr: f32,
    envelope_corr: f32,
    matched_far_rms_db: f32,
    resid_rms_db: f32,
    aligned_4k: Option<Vec<f32>>,
}

/// Dual-reference causal echo guard (`AssistantTts` + `SystemMedia`).
#[derive(Clone, Debug)]
pub struct DualRefEchoGuard {
    cfg: LiveEchoGuardConfig,
    assistant_ref_16k: VecDeque<f32>,
    media_ref_16k: VecDeque<f32>,
    max_ref_samples: usize,
    barge_streak: usize,
}

impl DualRefEchoGuard {
    pub fn new(cfg: LiveEchoGuardConfig) -> Self {
        let max_delay_samples = (AUDIO_IN_SAMPLE_RATE as usize * cfg.max_delay_ms) / 1000;
        let max_ref_samples = max_delay_samples + AUDIO_IN_SAMPLES_PER_CHUNK * 2;
        let mut assistant_ref_16k = VecDeque::with_capacity(max_ref_samples);
        assistant_ref_16k.resize(max_ref_samples, 0.0);
        let mut media_ref_16k = VecDeque::with_capacity(max_ref_samples);
        media_ref_16k.resize(max_ref_samples, 0.0);
        Self {
            cfg,
            assistant_ref_16k,
            media_ref_16k,
            max_ref_samples,
            barge_streak: 0,
        }
    }

    pub fn config(&self) -> LiveEchoGuardConfig {
        self.cfg
    }

    pub fn enabled(&self) -> bool {
        self.cfg.enabled
    }

    /// Resets both reference rings and streak (full session reset).
    pub fn reset_all(&mut self) {
        self.flush_assistant_ref();
        self.media_ref_16k.clear();
        self.media_ref_16k.resize(self.max_ref_samples, 0.0);
    }

    /// Clears ONLY the assistant TTS reference ring (preserving ongoing system media playback).
    pub fn flush_assistant_ref(&mut self) {
        self.assistant_ref_16k.clear();
        self.assistant_ref_16k.resize(self.max_ref_samples, 0.0);
        self.barge_streak = 0;
    }

    pub fn reset_barge_streak(&mut self) {
        self.barge_streak = 0;
    }

    /// Returns the most recent RMS (dBFS) of the assistant reference ring (for invariants/telemetry).
    pub fn assistant_ref_rms_db(&self) -> f32 {
        let tail_start = self
            .assistant_ref_16k
            .len()
            .saturating_sub(AUDIO_IN_SAMPLES_PER_CHUNK);
        let tail: Vec<f32> = self
            .assistant_ref_16k
            .iter()
            .skip(tail_start)
            .copied()
            .collect();
        Self::rms_db_slice(&tail)
    }

    /// Returns the most recent RMS (dBFS) of the system media reference ring.
    pub fn media_ref_rms_db(&self) -> f32 {
        let tail_start = self
            .media_ref_16k
            .len()
            .saturating_sub(AUDIO_IN_SAMPLES_PER_CHUNK);
        let tail: Vec<f32> = self
            .media_ref_16k
            .iter()
            .skip(tail_start)
            .copied()
            .collect();
        Self::rms_db_slice(&tail)
    }

    /// Appends one chunk of assistant 24 kHz playback PCM into the 16 kHz assistant reference ring,
    /// scaled by `effective_gain_linear` (`1.0` at unity, `10^(target_db/20)` during `SoftDuck`).
    pub fn push_assistant_ref_24k(&mut self, pcm_24k: &[f32], effective_gain_linear: f32) {
        if pcm_24k.is_empty() {
            self.push_assistant_ref_silence(AUDIO_IN_SAMPLES_PER_CHUNK);
            return;
        }
        let gain = if effective_gain_linear.is_finite() {
            effective_gain_linear.clamp(0.0, 2.0)
        } else {
            1.0
        };
        let out_len = (pcm_24k.len() * AUDIO_IN_SAMPLE_RATE as usize)
            / (AUDIO_OUT_SAMPLE_RATE as usize).max(1);
        let n = pcm_24k.len();
        for i in 0..out_len {
            let pos = (i as f32) * 1.5;
            let i0 = (pos as usize).min(n - 1);
            let i1 = (i0 + 1).min(n - 1);
            let frac = pos - (i0 as f32);
            let s = (pcm_24k[i0] * (1.0 - frac) + pcm_24k[i1] * frac) * gain;
            self.assistant_ref_16k
                .push_back(if s.is_finite() { s } else { 0.0 });
        }
        while self.assistant_ref_16k.len() > self.max_ref_samples {
            self.assistant_ref_16k.pop_front();
        }
    }

    /// Advances the assistant TTS reference ring with silence.
    pub fn push_assistant_ref_silence(&mut self, n_samples_16k: usize) {
        for _ in 0..n_samples_16k {
            self.assistant_ref_16k.push_back(0.0);
        }
        while self.assistant_ref_16k.len() > self.max_ref_samples {
            self.assistant_ref_16k.pop_front();
        }
    }

    /// Appends one chunk of 16 kHz external system-media playback (from ProcessTap or loopback)
    /// into the independent `media_ref_16k` delay ring.
    pub fn push_media_ref_16k(&mut self, media_16k: &[f32]) {
        if media_16k.is_empty() {
            self.push_media_ref_silence(AUDIO_IN_SAMPLES_PER_CHUNK);
            return;
        }
        for &s in media_16k {
            self.media_ref_16k
                .push_back(if s.is_finite() { s } else { 0.0 });
        }
        while self.media_ref_16k.len() > self.max_ref_samples {
            self.media_ref_16k.pop_front();
        }
    }

    /// Advances the system media reference ring with silence when no media chunk arrived.
    pub fn push_media_ref_silence(&mut self, n_samples_16k: usize) {
        for _ in 0..n_samples_16k {
            self.media_ref_16k.push_back(0.0);
        }
        while self.media_ref_16k.len() > self.max_ref_samples {
            self.media_ref_16k.pop_front();
        }
    }

    pub(crate) fn rms_db_slice(xs: &[f32]) -> f32 {
        if xs.is_empty() {
            return -85.0;
        }
        let s2: f64 = xs.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let rms = ((s2 / (xs.len() as f64)) + 1e-12_f64).sqrt();
        (20.0 * rms.log10()).clamp(-85.0, 0.0) as f32
    }

    fn downsample_4x(xs: &[f32]) -> Vec<f32> {
        let n = xs.len() / 4;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let base = i * 4;
            out.push(0.25 * (xs[base] + xs[base + 1] + xs[base + 2] + xs[base + 3]));
        }
        out
    }

    fn rms_envelope_10ms(xs: &[f32]) -> Vec<f32> {
        const WIN: usize = 160; // 10 ms @ 16 kHz
        let n = xs.len() / WIN;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let base = i * WIN;
            let mut s2 = 0.0_f64;
            for &v in &xs[base..base + WIN] {
                s2 += f64::from(v) * f64::from(v);
            }
            out.push(((s2 / (WIN as f64)) + 1e-12_f64).sqrt() as f32);
        }
        out
    }

    fn analyze_single_ref(
        &self,
        near_16k: &[f32],
        near_4k: &[f32],
        near_env: &[f32],
        near_rms_db: f32,
        ring: &VecDeque<f32>,
    ) -> SingleRefMatch {
        if ring.len() < near_16k.len() {
            return SingleRefMatch {
                active: false,
                ref_rms_db: -85.0,
                waveform_corr: 0.0,
                envelope_corr: 0.0,
                matched_far_rms_db: -85.0,
                resid_rms_db: near_rms_db,
                aligned_4k: None,
            };
        }

        let far_vec: Vec<f32> = ring.iter().copied().collect();
        let ref_rms_db = Self::rms_db_slice(&far_vec);
        let active = ref_rms_db > self.cfg.active_far_end_rms_db;
        if !active {
            return SingleRefMatch {
                active: false,
                ref_rms_db,
                waveform_corr: 0.0,
                envelope_corr: 0.0,
                matched_far_rms_db: ref_rms_db,
                resid_rms_db: near_rms_db,
                aligned_4k: None,
            };
        }

        let far_4k = Self::downsample_4x(&far_vec);
        let m = near_4k.len();
        let max_lag_4k = far_4k.len().saturating_sub(m);
        let near_e: f64 = near_4k.iter().map(|&v| f64::from(v) * f64::from(v)).sum();

        let mut best_corr = 0.0_f64;
        let mut best_lag = 0usize;
        let mut best_dot = 0.0_f64;
        let mut best_ref_e = 1.0_f64;

        if near_e > 1e-10 && max_lag_4k > 0 {
            let eval_lag = |lag: usize| -> (f64, f64, f64) {
                let start = far_4k.len() - m - lag;
                let r = &far_4k[start..start + m];
                let mut dot = 0.0_f64;
                let mut re = 0.0_f64;
                for i in 0..m {
                    let rv = f64::from(r[i]);
                    dot += f64::from(near_4k[i]) * rv;
                    re += rv * rv;
                }
                let corr = if re > 1e-10 {
                    dot.abs() / (near_e * re + 1e-12_f64).sqrt()
                } else {
                    0.0
                };
                (corr, dot, re)
            };

            let mut lag = 0usize;
            while lag <= max_lag_4k {
                let (c, dot, re) = eval_lag(lag);
                if c > best_corr {
                    best_corr = c;
                    best_lag = lag;
                    best_dot = dot;
                    best_ref_e = re;
                }
                lag += 4;
            }
            let fine_lo = best_lag.saturating_sub(4);
            let fine_hi = (best_lag + 4).min(max_lag_4k);
            for fl in fine_lo..=fine_hi {
                let (c, dot, re) = eval_lag(fl);
                if c > best_corr {
                    best_corr = c;
                    best_lag = fl;
                    best_dot = dot;
                    best_ref_e = re;
                }
            }
        }

        let start_best = far_4k.len() - m - best_lag;
        let aligned_slice = &far_4k[start_best..start_best + m];
        let resid_rms_db = if best_corr >= 0.20 && best_ref_e > 1e-10 {
            let alpha = best_dot / (best_ref_e + 1e-12_f64);
            let mut res_e = 0.0_f64;
            for i in 0..m {
                let diff = f64::from(near_4k[i]) - alpha * f64::from(aligned_slice[i]);
                res_e += diff * diff;
            }
            let rms = ((res_e / (m as f64)) + 1e-12_f64).sqrt();
            (20.0 * rms.log10()).clamp(-85.0, 0.0) as f32
        } else {
            near_rms_db
        };

        // 10 ms RMS envelope NCC (immune to speaker EQ, phase shifts, and room reverb).
        let far_env = Self::rms_envelope_10ms(&far_vec);
        let em = near_env.len();
        let mut best_env_corr = 0.0_f64;
        let mut matched_far_rms_db = ref_rms_db;
        if em >= 4 && far_env.len() >= em {
            let n_mean = near_env.iter().copied().sum::<f32>() / (em as f32);
            let n_var: f64 = near_env
                .iter()
                .map(|&v| {
                    let d = f64::from(v - n_mean);
                    d * d
                })
                .sum();
            if n_var > 1e-12 {
                let max_elag = far_env.len() - em;
                for elag in 0..=max_elag {
                    let start = far_env.len() - em - elag;
                    let fslice = &far_env[start..start + em];
                    let f_mean = fslice.iter().copied().sum::<f32>() / (em as f32);
                    let mut cov = 0.0_f64;
                    let mut f_var = 0.0_f64;
                    let mut f_e = 0.0_f64;
                    for i in 0..em {
                        let nd = f64::from(near_env[i] - n_mean);
                        let fd = f64::from(fslice[i] - f_mean);
                        cov += nd * fd;
                        f_var += fd * fd;
                        f_e += f64::from(fslice[i]) * f64::from(fslice[i]);
                    }
                    if f_var > 1e-12 && cov > 0.0 {
                        let ec = cov / (n_var * f_var + 1e-12_f64).sqrt();
                        if ec > best_env_corr {
                            best_env_corr = ec;
                            matched_far_rms_db =
                                (20.0 * ((f_e / (em as f64)) + 1e-12_f64).sqrt().log10())
                                    .clamp(-85.0, 0.0) as f32;
                        }
                    }
                }
            }
        }

        SingleRefMatch {
            active: true,
            ref_rms_db,
            waveform_corr: best_corr as f32,
            envelope_corr: best_env_corr as f32,
            matched_far_rms_db,
            resid_rms_db,
            aligned_4k: Some(aligned_slice.to_vec()),
        }
    }

    /// Evaluates whether a `Listening`-mode microphone chunk is pure loudspeaker system-media
    /// playback (preventing false turn wakes while watching video) vs independent near-end speech.
    pub fn analyze_listening_media_echo(
        &self,
        near_16k: &[f32],
    ) -> (ListenDisposition, bool, f32, f32) {
        let near_rms_db = Self::rms_db_slice(near_16k);
        if !self.cfg.enabled || near_16k.len() < 320 {
            return (ListenDisposition::Normal, false, 0.0, near_rms_db);
        }
        let near_4k = Self::downsample_4x(near_16k);
        let near_env = Self::rms_envelope_10ms(near_16k);
        let m = self.analyze_single_ref(
            near_16k,
            &near_4k,
            &near_env,
            near_rms_db,
            &self.media_ref_16k,
        );
        if !m.active {
            return (ListenDisposition::Normal, false, 0.0, near_rms_db);
        }

        // Only suppress listening audio when it is actually explained by system media playback
        // (i.e. near-end energy above quiet floor AND high media correlation leaving quiet residual,
        // or dominant linear waveform match explaining >50% of mic energy on loud loudspeaker video
        // where acoustic speaker/HPF phase shift leaves residual slightly above -26 dBFS).
        let linear_media = (m.waveform_corr >= self.cfg.waveform_corr_thresh
            && m.resid_rms_db < self.cfg.linear_echo_max_resid_rms_db)
            || (m.waveform_corr >= self.cfg.strong_corr_echo_thresh
                && m.resid_rms_db < self.cfg.strong_corr_echo_max_resid_rms_db);
        let dominant_media = m.waveform_corr >= 0.72 && m.resid_rms_db <= near_rms_db - 4.0;
        let reverb_media = m.envelope_corr >= self.cfg.envelope_corr_thresh
            && near_rms_db <= m.matched_far_rms_db - 10.0
            && m.resid_rms_db < self.cfg.strong_corr_echo_max_resid_rms_db;
        let faint_media = m.resid_rms_db < self.cfg.min_live_barge_resid_rms_db
            && (m.waveform_corr >= self.cfg.faint_residual_min_waveform_corr
                || m.envelope_corr >= self.cfg.faint_residual_min_envelope_corr);

        // If the chunk is already silent room floor (<= -44 dBFS), keep Normal so idle tracking works.
        if near_rms_db > -44.0 && (linear_media || dominant_media || reverb_media || faint_media) {
            (
                ListenDisposition::SuppressMediaEcho {
                    media_corr: m.waveform_corr,
                    media_resid_rms_db: m.resid_rms_db,
                },
                true,
                m.waveform_corr,
                m.resid_rms_db,
            )
        } else {
            (
                ListenDisposition::Normal,
                true,
                m.waveform_corr,
                m.resid_rms_db,
            )
        }
    }

    /// Dual-reference `Speaking`-mode analysis combining `assistant_ref_16k` and `media_ref_16k`
    /// with 2-tap Gram-Schmidt orthogonal residual projection (`near - α_tts·tts - α_media·media`)
    /// when both references are simultaneously active.
    pub fn analyze_near_end_16k(&self, near_16k: &[f32]) -> DualEchoCheckResult {
        let near_rms_db = Self::rms_db_slice(near_16k);
        if !self.cfg.enabled || near_16k.len() < 320 {
            return DualEchoCheckResult {
                assistant_ref_active: false,
                media_ref_active: false,
                far_end_active: false,
                far_end_rms_db: -85.0,
                near_rms_db,
                resid_rms_db: near_rms_db,
                assistant_corr: 0.0,
                media_corr: 0.0,
                waveform_corr: 0.0,
                envelope_corr: 0.0,
                is_likely_echo: false,
            };
        }

        let near_4k = Self::downsample_4x(near_16k);
        let near_env = Self::rms_envelope_10ms(near_16k);

        let a = self.analyze_single_ref(
            near_16k,
            &near_4k,
            &near_env,
            near_rms_db,
            &self.assistant_ref_16k,
        );
        let m = self.analyze_single_ref(
            near_16k,
            &near_4k,
            &near_env,
            near_rms_db,
            &self.media_ref_16k,
        );

        let far_end_active = a.active || m.active;
        if !far_end_active {
            return DualEchoCheckResult {
                assistant_ref_active: false,
                media_ref_active: false,
                far_end_active: false,
                far_end_rms_db: a.ref_rms_db.max(m.ref_rms_db),
                near_rms_db,
                resid_rms_db: near_rms_db,
                assistant_corr: 0.0,
                media_corr: 0.0,
                waveform_corr: 0.0,
                envelope_corr: 0.0,
                is_likely_echo: false,
            };
        }

        // Exact 2-tap Gram-Schmidt orthogonal residual projection when BOTH TTS and system media
        // are active simultaneously: `r = near - α_a·a - α_m_perp·m_perp`.
        let (resid_rms_db, waveform_corr) = if a.active && m.active {
            if let (Some(ref a_4k), Some(ref m_4k)) = (a.aligned_4k, m.aligned_4k) {
                Self::orthogonal_dual_projection(&near_4k, a_4k, m_4k, near_rms_db)
            } else {
                (
                    a.resid_rms_db.min(m.resid_rms_db),
                    a.waveform_corr.max(m.waveform_corr),
                )
            }
        } else if a.active {
            (a.resid_rms_db, a.waveform_corr)
        } else {
            (m.resid_rms_db, m.waveform_corr)
        };

        let envelope_corr = a.envelope_corr.max(m.envelope_corr);
        let far_end_rms_db = a.ref_rms_db.max(m.ref_rms_db);
        let matched_far_rms_db = if a.envelope_corr >= m.envelope_corr {
            a.matched_far_rms_db
        } else {
            m.matched_far_rms_db
        };

        let linear_echo = (waveform_corr >= self.cfg.waveform_corr_thresh
            && resid_rms_db < self.cfg.linear_echo_max_resid_rms_db)
            || (waveform_corr >= self.cfg.strong_corr_echo_thresh
                && resid_rms_db < self.cfg.strong_corr_echo_max_resid_rms_db);
        let filtered_reverb_echo = envelope_corr >= self.cfg.envelope_corr_thresh
            && near_rms_db <= matched_far_rms_db - 12.0;
        let has_echo_corr_evidence = waveform_corr >= self.cfg.faint_residual_min_waveform_corr
            || envelope_corr >= self.cfg.faint_residual_min_envelope_corr;
        let faint_aec_residual =
            resid_rms_db < self.cfg.min_live_barge_resid_rms_db && has_echo_corr_evidence;
        let is_likely_echo = linear_echo || filtered_reverb_echo || faint_aec_residual;

        DualEchoCheckResult {
            assistant_ref_active: a.active,
            media_ref_active: m.active,
            far_end_active,
            far_end_rms_db,
            near_rms_db,
            resid_rms_db,
            assistant_corr: a.waveform_corr,
            media_corr: m.waveform_corr,
            waveform_corr,
            envelope_corr,
            is_likely_echo,
        }
    }

    /// Exact 2-tap Gram-Schmidt orthogonal projection of `near` onto `span(a, b)`.
    /// Returns `(resid_rms_db, joint_correlation)`.
    fn orthogonal_dual_projection(
        near: &[f32],
        a: &[f32],
        b: &[f32],
        near_rms_db: f32,
    ) -> (f32, f32) {
        let n = near.len().min(a.len()).min(b.len());
        if n == 0 {
            return (near_rms_db, 0.0);
        }
        let mut near_e = 0.0_f64;
        let mut aa = 0.0_f64;
        let mut ab = 0.0_f64;
        let mut na = 0.0_f64;
        for i in 0..n {
            let nv = f64::from(near[i]);
            let av = f64::from(a[i]);
            let bv = f64::from(b[i]);
            near_e += nv * nv;
            aa += av * av;
            ab += av * bv;
            na += nv * av;
        }
        if near_e <= 1e-12 {
            return (near_rms_db, 0.0);
        }

        let alpha_a = if aa > 1e-12 { na / aa } else { 0.0 };
        let proj_b_on_a = if aa > 1e-12 { ab / aa } else { 0.0 };

        // b_perp = b - proj_b_on_a * a
        let mut bp_bp = 0.0_f64;
        let mut n_bp = 0.0_f64;
        for i in 0..n {
            let bp = f64::from(b[i]) - proj_b_on_a * f64::from(a[i]);
            bp_bp += bp * bp;
            n_bp += f64::from(near[i]) * bp;
        }
        let alpha_bp = if bp_bp > 1e-12 { n_bp / bp_bp } else { 0.0 };

        let mut res_e = 0.0_f64;
        for i in 0..n {
            let av = f64::from(a[i]);
            let bp = f64::from(b[i]) - proj_b_on_a * av;
            let diff = f64::from(near[i]) - alpha_a * av - alpha_bp * bp;
            res_e += diff * diff;
        }
        let explained = (1.0 - (res_e / (near_e + 1e-12_f64))).clamp(0.0, 1.0);
        let joint_corr = explained.sqrt() as f32;

        // Only subtract projection when correlation is meaningful (>= 0.20), matching single-ref behavior.
        let resid_rms_db = if joint_corr >= 0.20 {
            let rms = ((res_e / (n as f64)) + 1e-12_f64).sqrt();
            (20.0 * rms.log10()).clamp(-85.0, 0.0) as f32
        } else {
            near_rms_db
        };
        (resid_rms_db, joint_corr)
    }

    /// Evaluates whether a raw `BargeInGateV2` hit passes Defense Line 1 (`DualRefEchoGuard`).
    /// Returns `(passed_echo_guard, suppressed_as_echo)`.
    pub fn evaluate_live_barge_in(
        &mut self,
        raw_gate_hit: bool,
        p_barge: f32,
        echo: DualEchoCheckResult,
    ) -> (bool, bool) {
        if !self.cfg.enabled || !echo.far_end_active {
            self.barge_streak = 0;
            return (raw_gate_hit, false);
        }

        let clear_low_corr_speech = raw_gate_hit
            && p_barge >= 0.70
            && echo.waveform_corr < self.cfg.faint_residual_min_waveform_corr
            && echo.envelope_corr < self.cfg.envelope_corr_thresh;

        if echo.is_likely_echo && !clear_low_corr_speech {
            self.barge_streak = 0;
            return (false, raw_gate_hit);
        }

        if !raw_gate_hit {
            self.barge_streak = 0;
            return (false, false);
        }

        // Strong, clearly independent near-end voice -> immediate 1-chunk pass (<= 160 ms).
        if echo.resid_rms_db >= self.cfg.fast_barge_resid_rms_db
            && p_barge >= self.cfg.fast_barge_prob
            && echo.waveform_corr < self.cfg.fast_barge_max_corr
        {
            self.barge_streak = 0;
            return (true, false);
        }

        // Borderline / quieter near-end barge-in -> confirm over `borderline_confirm_chunks`.
        self.barge_streak += 1;
        if self.barge_streak >= self.cfg.borderline_confirm_chunks.max(1) {
            self.barge_streak = 0;
            (true, false)
        } else {
            (false, true)
        }
    }
}

impl Default for DualRefEchoGuard {
    fn default() -> Self {
        Self::new(LiveEchoGuardConfig::default())
    }
}
