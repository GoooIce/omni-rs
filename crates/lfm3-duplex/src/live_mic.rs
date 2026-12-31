//! Real-time microphone conditioning and pre-speech idle KV compaction for `serve-p1a`.
//!
//! Strictly scoped to `LiveP1aSession` (`serve-p1a` WebSocket mic stream) so offline
//! `eval-p1a` (`P1aDuplexEngine::run_episode`) remains bit-for-bit unaffected.

use std::collections::VecDeque;
use std::f32::consts::PI;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE};

/// Default number of consecutive pure-idle listening chunks before rolling lead reset (~2.88 s).
pub const DEFAULT_IDLE_LEAD_RESET_CHUNKS: usize = 18;

/// Soft guardrail for continuous single-turn `LISTENING` KV writes (`375 * 160 ms = 60.0 s`,
/// `750` audio tokens) even when `has_had_speech == true` prevents the 2.88 s idle reset.
pub const DEFAULT_LISTEN_GUARDRAIL_CHUNKS: usize = 375;

/// Near-window token budget ceiling for `Progressive compaction` (`ADR-0022`).
pub const NEAR_WINDOW_MAX_TOKENS: usize = 512;

/// Hard minimum number of recent complete entries always retained in the near window.
pub const NEAR_WINDOW_MIN_ENTRIES: usize = 2;

/// Maximum Unicode character length retained for a single entry's `user_text` transcript.
pub const MAX_HISTORY_USER_TEXT_CHARS: usize = 240;

/// Lightweight placeholder stored immediately on `UTTERANCE_EOS` while idle `post_turn_asr`
/// waits for a `>= 320 ms` silence window (Wave 3, ADR-0022).
pub const PLACEHOLDER_USER_TEXT: &str = "（口语输入）";

/// Minimum evicted entries accumulated before triggering an async `Session summary` refresh.
pub const SESSION_SUMMARY_TRIGGER_ENTRIES: usize = 2;

/// Minimum evicted tokens accumulated before triggering an async `Session summary` refresh.
pub const SESSION_SUMMARY_TRIGGER_TOKENS: usize = 120;

/// Hard token ceiling for the rolling `Session summary` slot (`ADR-0022`).
pub const SESSION_SUMMARY_MAX_TOKENS: usize = 200;

/// Hard Unicode character ceiling for the rolling `Session summary` slot (~150–180 Chinese chars).
pub const SESSION_SUMMARY_MAX_CHARS: usize = 180;

const MAX_PENDING_SUMMARY_ENTRIES: usize = 32;

/// Shared token-counting callback (`Arc` so `LiveTextHistory` stays `Clone + Send + Sync`).
pub type TokenCounter = Arc<dyn Fn(&str) -> usize + Send + Sync>;

/// Configuration for conservative real-time microphone conditioning (`serve-p1a`).
#[derive(Clone, Copy, Debug)]
pub struct LiveMicConditionerConfig {
    /// Master switch for live-mic conditioning (HPF + speech-only AGC).
    pub enabled: bool,
    /// First-order high-pass filter cutoff frequency in Hz (removes DC & subsonic rumble
    /// without altering speech or room-noise spectral tilt above 80 Hz).
    pub hpf_cutoff_hz: f32,
    /// Target RMS level (dBFS) for detected low-volume speech segments.
    pub target_speech_rms_db: f32,
    /// Hard upper bound on positive AGC gain in dB (`<= 14.0 dB`).
    pub max_gain_db: f32,
    /// Minimum chunk RMS (dBFS) required to consider a chunk speech for AGC adaptation.
    pub min_speech_rms_db: f32,
    /// Minimum SNR above causal noise floor (dB) required to engage speech-only AGC.
    pub min_speech_snr_db: f32,
    /// Safety ceiling on estimated post-gain noise floor (dBFS) so ambient noise is never over-boosted.
    pub max_post_noise_floor_db: f32,
    /// Optional downward-expander attenuation (dB, `<= 0.0`). Defaults to `0.0` (disabled)
    /// because the live-mic gate is trained directly on realistic `-55..-32 dBFS` room noise;
    /// keeping stationary room floor untouched avoids pushing noise into an out-of-distribution
    /// `-62 dBFS` gap or introducing onset/offset pumping artifacts.
    pub noise_expander_atten_db: f32,
    /// Maximum read-only positive gain (dB) held during `SPEAKING` from the level already learned
    /// during `LISTENING` (`<= 8.0 dB`). Prevents the 10–14 dB `SPEAKING` gain cliff on raw
    /// macOS `HALOutput` microphones without ever adapting or pumping gain on speaker echo.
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

/// Strictly causal 16 kHz live-mic conditioner: 30 Hz HPF + conservative speech-only AGC.
///
/// Guarantees:
/// - Pure ambient noise (any level, before speech) receives strictly `0.0 dB` gain (never amplified).
/// - Already-loud speech (`>= target_speech_rms_db`) receives strictly `0.0 dB` gain.
/// - Low-volume speech (`-36` to `-22 dBFS`) is smoothly lifted toward `-20 dBFS` (capped at `<= +14 dB`
///   and capped by noise-floor headroom) with soft peak limiting to prevent clipping.
/// - During `SPEAKING`, positive AGC adaptation is frozen and the gain already learned during
///   `LISTENING` is held read-only up to `speaking_held_gain_max_db` (`+8.0 dB`), eliminating the
///   10–14 dB raw-mic gain cliff while never pumping on speaker echo.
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
            // Linear below 0.90, smooth soft-knee limiting above 0.90 to prevent harsh clipping.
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

    /// Processes one 160 ms 16 kHz mono PCM chunk in strictly causal order (positive AGC enabled).
    pub fn process_chunk(&mut self, pcm_16k: &[f32]) -> Vec<f32> {
        self.process_chunk_with_mode(pcm_16k, true)
    }

    /// Processes one 160 ms 16 kHz mono PCM chunk in strictly causal order.
    ///
    /// When `allow_positive_agc` is `false` (e.g. during `DuplexMode::Speaking`), the 30 Hz
    /// DC/rumble high-pass filter still runs continuously, while AGC adaptation and noise-floor
    /// tracking are frozen and the previously learned positive `LISTENING` gain is held read-only
    /// (capped at `speaking_held_gain_max_db`, default `+8.0 dB`) with soft peak limiting so raw
    /// microphones do not suffer a 10–14 dB gain cliff and speaker echo never pumps AGC.
    pub fn process_chunk_with_mode(
        &mut self,
        pcm_16k: &[f32],
        allow_positive_agc: bool,
    ) -> Vec<f32> {
        if !self.cfg.enabled || pcm_16k.is_empty() {
            return pcm_16k.to_vec();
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

        if !allow_positive_agc {
            // Freeze AGC adaptation during SPEAKING: hold only the read-only gain already learned
            // from real user speech during LISTENING (capped at <= speaking_held_gain_max_db).
            self.speech_streak = 0;
            let held_gain_db = self
                .learned_speech_gain_db
                .clamp(0.0, self.cfg.speaking_held_gain_max_db.max(0.0));
            self.applied_gain_db = held_gain_db;
            return Self::apply_gain_and_soft_limit(hpf, held_gain_db);
        }

        // 2. Causal RMS & noise floor estimation.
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
                    // Slow upward recovery on quiet non-speech chunks so startup digital silence
                    // (-85 dBFS) cannot lock the noise floor forever.
                    0.92 * prev_nf + 0.08 * rms_db
                } else {
                    prev_nf
                };
                next_nf.clamp(-85.0, -34.0)
            }
        };
        self.noise_floor_db = Some(nf);
        let snr_db = rms_db - nf;

        // 3. Conservative speech-only AGC + gentle non-speech ambient floor expander.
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
                .clamp(0.0, self.cfg.max_gain_db);
            let noise_headroom = (self.cfg.max_post_noise_floor_db - nf).max(0.0);
            let desired_gain_db = raw_desired.min(noise_headroom);
            // Fast release out of any negative expander attenuation back into positive speech gain.
            let prev_pos = self.applied_gain_db.max(0.0);
            self.applied_gain_db = 0.40 * prev_pos + 0.60 * desired_gain_db;
            self.learned_speech_gain_db = self
                .applied_gain_db
                .clamp(0.0, self.cfg.speaking_held_gain_max_db.max(0.0));
        } else {
            self.speech_streak = 0;
            if is_pure_ambient_floor && self.cfg.noise_expander_atten_db < -0.5 {
                let target_atten = self.cfg.noise_expander_atten_db.clamp(-24.0, 0.0);
                // Smoothly step down into gentle attenuation on stationary room floor.
                let base = self.applied_gain_db.min(0.0);
                self.applied_gain_db = 0.35 * base + 0.65 * target_atten;
            } else if !self.has_seen_speech {
                self.applied_gain_db = 0.0;
            } else {
                // Fast release back to 0 dB on ambiguous/transitional non-speech chunks.
                self.applied_gain_db *= 0.25;
                if self.applied_gain_db.abs() < 0.25 {
                    self.applied_gain_db = 0.0;
                }
            }
        }

        Self::apply_gain_and_soft_limit(hpf, self.applied_gain_db)
    }
}

impl Default for LiveMicConditioner {
    fn default() -> Self {
        Self::new(AUDIO_IN_SAMPLE_RATE, LiveMicConditionerConfig::default())
    }
}

/// Decision returned by `LiveIdleLeadTracker::step` on each listening chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveIdleLeadAction {
    /// Normal continuous listening (feed `cur_proj` into KV-cache and run `ListenGate`).
    Normal,
    /// Turn 0 only (zero prior multi-turn history): rebuild `TextCache` from `prefill_emb`,
    /// preserving learned acoustic noise floor, so pre-speech leading silence never dilutes KV.
    ResetPrefillCache,
    /// Multi-turn (`completed_turns > 0`): preserve `TextCache` verbatim and pause appending
    /// redundant pure-silence audio tokens until user speech activity resumes.
    PauseKvWrites,
    /// Multi-turn (`completed_turns > 0`): user activity resumed after `PauseKvWrites`;
    /// replay buffered pre-roll chunks into preserved `TextCache` before stepping current chunk.
    ResumeWithPreRoll,
    /// Single-turn continuous listening reached `listen_guardrail_chunks` (`375` chunks = `60.0 s`
    /// = `750` audio tokens) without triggering `SPEAK_ONSET`: losslessly restore from
    /// `committed_history_checkpoint` + listening reopen while preserving committed history and
    /// `Session summary`.
    ListenGuardrailReset,
}

/// Pure, unit-testable pre-speech idle rolling tracker + 60 s listening guardrail for `LiveP1aSession`.
#[derive(Clone, Debug)]
pub struct LiveIdleLeadTracker {
    threshold_chunks: usize,
    listen_guardrail_chunks: usize,
    pure_silent_chunks: usize,
    listening_kv_chunks_written: usize,
    kv_paused: bool,
}

impl LiveIdleLeadTracker {
    pub fn new(threshold_chunks: usize) -> Self {
        Self::with_guardrail(threshold_chunks, DEFAULT_LISTEN_GUARDRAIL_CHUNKS)
    }

    pub fn with_guardrail(threshold_chunks: usize, listen_guardrail_chunks: usize) -> Self {
        Self {
            threshold_chunks: threshold_chunks.max(4),
            listen_guardrail_chunks: listen_guardrail_chunks.max(4),
            pure_silent_chunks: 0,
            listening_kv_chunks_written: 0,
            kv_paused: false,
        }
    }

    pub fn threshold_chunks(&self) -> usize {
        self.threshold_chunks
    }

    pub fn listen_guardrail_chunks(&self) -> usize {
        self.listen_guardrail_chunks
    }

    pub fn set_listen_guardrail_chunks(&mut self, chunks: usize) {
        self.listen_guardrail_chunks = chunks.max(4);
    }

    pub fn listening_kv_chunks_written(&self) -> usize {
        self.listening_kv_chunks_written
    }

    pub fn is_kv_paused(&self) -> bool {
        self.kv_paused
    }

    pub fn pure_silent_chunks(&self) -> usize {
        self.pure_silent_chunks
    }

    pub fn reset_session(&mut self) {
        self.pure_silent_chunks = 0;
        self.listening_kv_chunks_written = 0;
        self.kv_paused = false;
    }

    pub fn reset_turn(&mut self) {
        self.pure_silent_chunks = 0;
        self.listening_kv_chunks_written = 0;
        self.kv_paused = false;
    }

    /// Evaluates one listening chunk given whether it is pure pre-speech idle and how many
    /// assistant turns have already completed in the current session.
    pub fn step(&mut self, is_pure_idle: bool, completed_turns: usize) -> LiveIdleLeadAction {
        if !is_pure_idle {
            self.pure_silent_chunks = 0;
            if self.kv_paused {
                self.kv_paused = false;
                self.listening_kv_chunks_written =
                    self.listening_kv_chunks_written.saturating_add(1);
                if self.listening_kv_chunks_written >= self.listen_guardrail_chunks {
                    self.listening_kv_chunks_written = 1;
                    return LiveIdleLeadAction::ListenGuardrailReset;
                }
                return LiveIdleLeadAction::ResumeWithPreRoll;
            }
            self.listening_kv_chunks_written = self.listening_kv_chunks_written.saturating_add(1);
            if self.listening_kv_chunks_written >= self.listen_guardrail_chunks {
                self.listening_kv_chunks_written = 1;
                return LiveIdleLeadAction::ListenGuardrailReset;
            }
            return LiveIdleLeadAction::Normal;
        }

        if self.kv_paused {
            return LiveIdleLeadAction::PauseKvWrites;
        }

        self.pure_silent_chunks += 1;
        if self.pure_silent_chunks >= self.threshold_chunks {
            self.pure_silent_chunks = 0;
            if completed_turns == 0 {
                self.listening_kv_chunks_written = 1;
                return LiveIdleLeadAction::ResetPrefillCache;
            }
            self.kv_paused = true;
            return LiveIdleLeadAction::PauseKvWrites;
        }

        self.listening_kv_chunks_written = self.listening_kv_chunks_written.saturating_add(1);
        if self.listening_kv_chunks_written >= self.listen_guardrail_chunks {
            self.pure_silent_chunks = 0;
            self.listening_kv_chunks_written = 1;
            return LiveIdleLeadAction::ListenGuardrailReset;
        }
        LiveIdleLeadAction::Normal
    }
}

impl Default for LiveIdleLeadTracker {
    fn default() -> Self {
        Self::new(DEFAULT_IDLE_LEAD_RESET_CHUNKS)
    }
}

/// Configuration for the live `serve-p1a` acoustic echo self-barge-in guard.
///
/// Strictly scoped to `LiveP1aSession` (`serve-p1a`), never used in offline `eval-p1a`.
#[derive(Clone, Copy, Debug)]
pub struct LiveEchoGuardConfig {
    /// Master switch for acoustic echo protection during `SPEAKING`.
    pub enabled: bool,
    /// Maximum acoustic round-trip delay searched in milliseconds (`560 ms` covers WebAudio
    /// jitter buffer + OS audio output + room propagation + mic ADC + WS loopback).
    pub max_delay_ms: usize,
    /// Minimum far-end speaker RMS (dBFS) over the recent window to treat playback as active.
    pub active_far_end_rms_db: f32,
    /// Waveform normalized cross-correlation threshold flagging linear speaker echo.
    pub waveform_corr_thresh: f32,
    /// Envelope normalized cross-correlation threshold flagging filtered/reverberant echo.
    pub envelope_corr_thresh: f32,
    /// Minimum near-end echo-subtracted residual RMS (dBFS) required to allow live barge-in
    /// when correlation evidence (`faint_residual_min_waveform_corr` / `faint_residual_min_envelope_corr`)
    /// is present.
    pub min_live_barge_resid_rms_db: f32,
    /// Maximum echo-subtracted residual RMS (dBFS) below which moderate linear correlation
    /// (`waveform_corr >= waveform_corr_thresh`) is classified as speaker echo (`-34.0 dBFS`).
    pub linear_echo_max_resid_rms_db: f32,
    /// High-correlation loudspeaker echo threshold (`0.42`, e.g. uncancelled room reverb in
    /// `--aec-mode hal`) suppressed up to `strong_corr_echo_max_resid_rms_db`.
    pub strong_corr_echo_thresh: f32,
    /// Maximum residual RMS (dBFS) below which strong-correlation loudspeaker echo
    /// (`waveform_corr >= strong_corr_echo_thresh`) is suppressed (`-26.0 dBFS`).
    pub strong_corr_echo_max_resid_rms_db: f32,
    /// Minimum waveform cross-correlation required before `faint_aec_residual` suppresses a quiet
    /// chunk (`0.22`). Never kills clear low-correlation speech (`corr < 0.22`).
    pub faint_residual_min_waveform_corr: f32,
    /// Minimum 10 ms envelope cross-correlation required before `faint_aec_residual` suppresses a
    /// quiet chunk (`0.65`).
    pub faint_residual_min_envelope_corr: f32,
    /// Fast 1-chunk barge-in threshold when near-end residual voice is strong and uncorrelated.
    pub fast_barge_resid_rms_db: f32,
    /// Minimum `p_barge` for 1-chunk fast-path barge-in while speaker is active.
    pub fast_barge_prob: f32,
    /// Maximum waveform correlation allowed for 1-chunk fast-path barge-in.
    pub fast_barge_max_corr: f32,
    /// Consecutive chunks required for borderline (`tau_barge <= p_barge < fast_barge_prob`)
    /// live barge-in while speaker is active (`2` chunks = `320 ms`).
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
    /// Calibrated defaults for macOS `--aec-mode hal` (dual `HALOutput`, no hardware AEC and no
    /// browser WebRTC AGC): allows quiet raw-mic user barge-in while still suppressing
    /// high-correlation loudspeaker echo (`waveform_corr >= 0.42..0.90`).
    pub fn for_hal_no_aec() -> Self {
        Self {
            min_live_barge_resid_rms_db: -42.0,
            fast_barge_resid_rms_db: -32.0,
            fast_barge_max_corr: 0.35,
            ..Self::default()
        }
    }
}

/// Per-chunk acoustic echo diagnostic returned by `LiveEchoGuard::analyze_near_end_16k`.
#[derive(Clone, Copy, Debug)]
pub struct EchoCheckResult {
    pub far_end_active: bool,
    pub far_end_rms_db: f32,
    pub near_rms_db: f32,
    pub resid_rms_db: f32,
    pub waveform_corr: f32,
    pub envelope_corr: f32,
    pub is_likely_echo: bool,
}

/// Causal reference-playback acoustic echo guard for `serve-p1a` (`LiveP1aSession`).
///
/// Tracks the assistant's own recently emitted 24 kHz PCM (downsampled to 16 kHz / 4 kHz)
/// and compares incoming `SPEAKING`-mode mic chunks against `0..560 ms` causal lags using:
/// 1. 4 kHz band-limited waveform normalized cross-correlation + 1-tap linear projection residual;
/// 2. 10 ms RMS envelope cross-correlation (invariant to speaker EQ, phase, and room reverb);
/// 3. Minimum residual energy floor (`-34 dBFS`) to block faint non-linear WebRTC-AEC leakage
///    when browser `noiseSuppression: true` pulls the silence floor down to `-70 dBFS`.
#[derive(Clone, Debug)]
pub struct LiveEchoGuard {
    cfg: LiveEchoGuardConfig,
    /// Rolling 16 kHz mono reference playback buffer (~800 ms = 5 chunks).
    far_16k: VecDeque<f32>,
    max_far_samples: usize,
    barge_streak: usize,
}

impl LiveEchoGuard {
    pub fn new(cfg: LiveEchoGuardConfig) -> Self {
        let max_delay_samples = (AUDIO_IN_SAMPLE_RATE as usize * cfg.max_delay_ms) / 1000;
        let max_far_samples = max_delay_samples + AUDIO_IN_SAMPLES_PER_CHUNK * 2;
        let mut far_16k = VecDeque::with_capacity(max_far_samples);
        far_16k.resize(max_far_samples, 0.0);
        Self {
            cfg,
            far_16k,
            max_far_samples,
            barge_streak: 0,
        }
    }

    pub fn enabled(&self) -> bool {
        self.cfg.enabled
    }

    pub fn reset(&mut self) {
        self.far_16k.clear();
        self.far_16k.resize(self.max_far_samples, 0.0);
        self.barge_streak = 0;
    }

    pub fn reset_barge_streak(&mut self) {
        self.barge_streak = 0;
    }

    /// Appends one chunk of assistant 24 kHz playback PCM into the 16 kHz reference ring buffer.
    pub fn push_far_end_24k(&mut self, pcm_24k: &[f32]) {
        if pcm_24k.is_empty() {
            self.push_far_end_silence(AUDIO_IN_SAMPLES_PER_CHUNK);
            return;
        }
        // Exact 3:2 linear downsample (24 kHz -> 16 kHz)
        let out_len = (pcm_24k.len() * AUDIO_IN_SAMPLE_RATE as usize)
            / (AUDIO_OUT_SAMPLE_RATE as usize).max(1);
        let n = pcm_24k.len();
        for i in 0..out_len {
            let pos = (i as f32) * 1.5;
            let i0 = (pos as usize).min(n - 1);
            let i1 = (i0 + 1).min(n - 1);
            let frac = pos - (i0 as f32);
            let s = pcm_24k[i0] * (1.0 - frac) + pcm_24k[i1] * frac;
            self.far_16k.push_back(if s.is_finite() { s } else { 0.0 });
        }
        while self.far_16k.len() > self.max_far_samples {
            self.far_16k.pop_front();
        }
    }

    /// Advances the reference ring buffer with silence (when no playback PCM was emitted).
    pub fn push_far_end_silence(&mut self, n_samples_16k: usize) {
        for _ in 0..n_samples_16k {
            self.far_16k.push_back(0.0);
        }
        while self.far_16k.len() > self.max_far_samples {
            self.far_16k.pop_front();
        }
    }

    fn rms_db_slice(xs: &[f32]) -> f32 {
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

    /// Compares one incoming 160 ms 16 kHz mic chunk against recent far-end playback audio.
    pub fn analyze_near_end_16k(&self, near_16k: &[f32]) -> EchoCheckResult {
        let near_rms_db = Self::rms_db_slice(near_16k);
        if !self.cfg.enabled || near_16k.len() < 320 || self.far_16k.len() < near_16k.len() {
            return EchoCheckResult {
                far_end_active: false,
                far_end_rms_db: -85.0,
                near_rms_db,
                resid_rms_db: near_rms_db,
                waveform_corr: 0.0,
                envelope_corr: 0.0,
                is_likely_echo: false,
            };
        }

        let far_vec: Vec<f32> = self.far_16k.iter().copied().collect();
        let far_end_rms_db = Self::rms_db_slice(&far_vec);
        let far_end_active = far_end_rms_db > self.cfg.active_far_end_rms_db;
        if !far_end_active {
            return EchoCheckResult {
                far_end_active: false,
                far_end_rms_db,
                near_rms_db,
                resid_rms_db: near_rms_db,
                waveform_corr: 0.0,
                envelope_corr: 0.0,
                is_likely_echo: false,
            };
        }

        // 1. Fast coarse-to-fine 4 kHz waveform NCC + 1-tap echo projection residual.
        let near_4k = Self::downsample_4x(near_16k);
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

        // Compute echo-subtracted residual RMS at best lag (using 1-tap optimal projection alpha).
        let resid_rms_db = if best_corr >= 0.20 && best_ref_e > 1e-10 {
            let alpha = best_dot / (best_ref_e + 1e-12_f64);
            let start = far_4k.len() - m - best_lag;
            let r = &far_4k[start..start + m];
            let mut res_e = 0.0_f64;
            for i in 0..m {
                let diff = f64::from(near_4k[i]) - alpha * f64::from(r[i]);
                res_e += diff * diff;
            }
            let rms = ((res_e / (m as f64)) + 1e-12_f64).sqrt();
            (20.0 * rms.log10()).clamp(-85.0, 0.0) as f32
        } else {
            near_rms_db
        };

        // 2. 10 ms RMS envelope NCC (immune to MacBook speaker EQ, phase shifts, and room reverb).
        let near_env = Self::rms_envelope_10ms(near_16k);
        let far_env = Self::rms_envelope_10ms(&far_vec);
        let em = near_env.len();
        let mut best_env_corr = 0.0_f64;
        let mut matched_far_rms_db = far_end_rms_db;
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

        let waveform_corr = best_corr as f32;
        let envelope_corr = best_env_corr as f32;

        // Classify echo across all 3 real-world speakerphone modes:
        // (a) Linear delayed speaker echo (high waveform corr + bounded echo-subtracted residual,
        //     including high-corr >= 0.42 room-reverb loudspeaker echo in no-AEC HAL mode);
        // (b) Speaker-EQ / reverberant echo (very high envelope corr AND attenuated >= 12 dB below speaker);
        // (c) Correlated faint residual below `min_live_barge_resid_rms_db` (requires correlation
        //     evidence `waveform_corr >= 0.22 || envelope_corr >= 0.65` so low-correlation user
        //     barge-in is never killed purely by level).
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

        EchoCheckResult {
            far_end_active,
            far_end_rms_db,
            near_rms_db,
            resid_rms_db,
            waveform_corr,
            envelope_corr,
            is_likely_echo,
        }
    }

    /// Live `serve-p1a` barge-in decision wrapper around `BargeInGateV2`.
    ///
    /// Returns `(should_yield, suppressed_as_echo)`:
    /// - When `far_end_active` and `echo.is_likely_echo`, suppresses self-barge-in (`(false, true)`
    ///   when raw gate would have fired), while never killing clear low-correlation speech
    ///   (`p_barge >= 0.70` and `waveform_corr < 0.22`, unless strong reverberant envelope echo).
    /// - When near-end voice is clearly independent and strong (`resid >= fast_barge_resid_rms_db`,
    ///   `p_barge >= fast_barge_prob`, `waveform_corr < fast_barge_max_corr`), yields immediately
    ///   in 1 chunk (`0..160 ms`).
    /// - For quieter/borderline near-end interruptions, requires `borderline_confirm_chunks`
    ///   (`2` chunks = `320 ms`) to avoid single-chunk residual spikes cutting off mid-sentence.
    pub fn evaluate_live_barge_in(
        &mut self,
        raw_gate_hit: bool,
        p_barge: f32,
        echo: EchoCheckResult,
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

        // Strong, clearly independent near-end voice -> immediate 1-chunk yield (<= 160 ms).
        if echo.resid_rms_db >= self.cfg.fast_barge_resid_rms_db
            && p_barge >= self.cfg.fast_barge_prob
            && echo.waveform_corr < self.cfg.fast_barge_max_corr
        {
            self.barge_streak = 0;
            return (true, false);
        }

        // Borderline / quieter near-end barge-in -> confirm over 2 chunks (<= 320 ms).
        self.barge_streak += 1;
        if self.barge_streak >= self.cfg.borderline_confirm_chunks.max(1) {
            self.barge_streak = 0;
            (true, false)
        } else {
            (false, true)
        }
    }
}

impl Default for LiveEchoGuard {
    fn default() -> Self {
        Self::new(LiveEchoGuardConfig::default())
    }
}

/// Bounded user-turn 16 kHz PCM capture buffer for zero-TTFA post-turn ASR (`serve-p1a`).
///
/// Captures a 3-chunk (`480 ms`) pre-roll before voice activity begins, retains all speech and
/// mid-turn pauses (including across `BACKCHANNEL` acknowledgements) up to `max_seconds` (`18 s`),
/// and can be seeded with `BARGE_IN` replay chunks so interrupting utterances are captured whole.
#[derive(Clone, Debug)]
pub struct LiveTurnAudioBuffer {
    pre_roll: VecDeque<Vec<f32>>,
    pre_roll_chunks: usize,
    captured: Vec<f32>,
    max_samples: usize,
    recording: bool,
}

impl LiveTurnAudioBuffer {
    pub fn new(pre_roll_chunks: usize, max_seconds: usize) -> Self {
        let pr = pre_roll_chunks.max(1);
        Self {
            pre_roll: VecDeque::with_capacity(pr + 1),
            pre_roll_chunks: pr,
            captured: Vec::new(),
            max_samples: (AUDIO_IN_SAMPLE_RATE as usize) * max_seconds.max(4),
            recording: false,
        }
    }

    pub fn clear_all(&mut self) {
        self.pre_roll.clear();
        self.captured.clear();
        self.recording = false;
    }

    pub fn clear_turn_keep_pre_roll(&mut self) {
        self.captured.clear();
        self.recording = false;
    }

    /// Resets the current turn recording while retaining only the latest `pre_roll_chunks` (3)
    /// audio chunks as pre-roll (used by the 60 s continuous listening soft guardrail even when
    /// `recording == true`).
    pub fn reset_turn_keep_recent_pre_roll(&mut self) {
        if self.recording && !self.captured.is_empty() {
            let max_keep_samples = self.pre_roll_chunks * AUDIO_IN_SAMPLES_PER_CHUNK;
            let keep_start = self.captured.len().saturating_sub(max_keep_samples);
            let tail = self.captured[keep_start..].to_vec();
            self.pre_roll.clear();
            for chunk in tail.chunks(AUDIO_IN_SAMPLES_PER_CHUNK) {
                if !chunk.is_empty() {
                    if self.pre_roll.len() == self.pre_roll_chunks {
                        self.pre_roll.pop_front();
                    }
                    self.pre_roll.push_back(chunk.to_vec());
                }
            }
        }
        self.captured.clear();
        self.recording = false;
    }

    #[cfg(test)]
    pub fn pre_roll_len(&self) -> usize {
        self.pre_roll.len()
    }

    pub fn seed_from_chunks<'a>(&mut self, chunks: impl IntoIterator<Item = &'a [f32]>) {
        self.pre_roll.clear();
        self.captured.clear();
        for ch in chunks {
            self.captured.extend_from_slice(ch);
        }
        self.enforce_cap();
        self.recording = !self.captured.is_empty();
    }

    pub fn push_listening_chunk(&mut self, pcm_16k: &[f32], voice_active: bool) {
        if !self.recording {
            if voice_active {
                while let Some(pre) = self.pre_roll.pop_front() {
                    self.captured.extend_from_slice(&pre);
                }
                self.captured.extend_from_slice(pcm_16k);
                self.recording = true;
                self.enforce_cap();
            } else {
                if self.pre_roll.len() == self.pre_roll_chunks {
                    self.pre_roll.pop_front();
                }
                self.pre_roll.push_back(pcm_16k.to_vec());
            }
        } else {
            self.captured.extend_from_slice(pcm_16k);
            self.enforce_cap();
        }
    }

    pub fn take_turn_pcm(&mut self) -> Vec<f32> {
        self.recording = false;
        if self.captured.is_empty() {
            let mut fallback = Vec::new();
            while let Some(pre) = self.pre_roll.pop_front() {
                fallback.extend_from_slice(&pre);
            }
            return fallback;
        }
        self.pre_roll.clear();
        std::mem::take(&mut self.captured)
    }

    #[cfg(test)]
    pub fn len_samples(&self) -> usize {
        self.captured.len()
    }

    fn enforce_cap(&mut self) {
        if self.captured.len() > self.max_samples {
            let drop_n = self.captured.len() - self.max_samples;
            self.captured.drain(0..drop_n);
        }
    }
}

impl Default for LiveTurnAudioBuffer {
    fn default() -> Self {
        Self::new(3, 18)
    }
}

/// Structured multi-turn entry stored in [`LiveTextHistory`].
///
/// Enforces **G1 prompt integrity**: every persisted `ToolInteraction` carries a non-empty
/// `<tool_call>` XML block paired with a non-empty real or cancelled `<tool_response>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiveHistoryEntry {
    /// Standard `(user, assistant)` QA turn.
    Qa {
        user_text: String,
        assistant_text: String,
    },
    /// Foreground tool-calling turn with mandatory G1 `<tool_call>` / `<tool_response>` pairing.
    ToolInteraction {
        call_id: String,
        user_text: String,
        tool_call_xml: String,
        tool_response_text: String,
        final_assistant_text: Option<String>,
    },
    /// Reserved for Wave 3 proactive background delegation announcements.
    BackgroundAnnouncement {
        task_id: String,
        tool_name: Option<String>,
        summary: String,
        spoken_text: String,
    },
}

impl LiveHistoryEntry {
    fn last_assistant_text(&self) -> Option<&str> {
        match self {
            Self::Qa { assistant_text, .. } => Some(assistant_text.as_str()),
            Self::ToolInteraction {
                final_assistant_text,
                ..
            } => final_assistant_text.as_deref(),
            Self::BackgroundAnnouncement { spoken_text, .. } => {
                (!spoken_text.is_empty()).then_some(spoken_text.as_str())
            }
        }
    }
}

/// Lightweight conservative token estimator used in weight-free tests or when no real
/// tokenizer callback is attached. Counts non-ASCII characters (CJK) as ~1 token each and
/// ASCII runs at ~4 chars/token (always `>= 1` for non-empty text).
pub fn estimate_text_tokens(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let mut non_ascii = 0usize;
    let mut ascii = 0usize;
    for ch in trimmed.chars() {
        if ch.is_ascii() {
            ascii += 1;
        } else {
            non_ascii += 1;
        }
    }
    (non_ascii + ascii.div_ceil(4)).max(1)
}

/// Estimates total prompt tokens occupied by one [`LiveHistoryEntry`] (including ChatML role
/// headers / `<think></think>` / tool framing overhead).
pub fn estimate_entry_tokens_with<F: Fn(&str) -> usize>(
    entry: &LiveHistoryEntry,
    count_fn: &F,
) -> usize {
    match entry {
        LiveHistoryEntry::Qa {
            user_text,
            assistant_text,
        } => 12 + count_fn(user_text) + count_fn(assistant_text),
        LiveHistoryEntry::ToolInteraction {
            user_text,
            tool_call_xml,
            tool_response_text,
            final_assistant_text,
            ..
        } => {
            let mut total =
                24 + count_fn(user_text) + count_fn(tool_call_xml) + count_fn(tool_response_text);
            if let Some(final_text) = final_assistant_text
                && !final_text.trim().is_empty()
            {
                total += 8 + count_fn(final_text);
            }
            total
        }
        LiveHistoryEntry::BackgroundAnnouncement {
            task_id,
            summary,
            spoken_text,
            ..
        } => {
            let mut total = 14 + count_fn(task_id) + count_fn(summary);
            if !spoken_text.trim().is_empty() {
                total += 8 + count_fn(spoken_text);
            }
            total
        }
    }
}

/// Truncates a single entry's `user_text` safely to `<= MAX_HISTORY_USER_TEXT_CHARS` Unicode
/// characters so an anomalously long ASR transcript cannot blow out the near-window budget.
pub fn sanitize_history_user_text(user_text: &str) -> String {
    let trimmed = user_text.trim();
    if trimmed.is_empty() {
        return "（语音提问）".to_string();
    }
    let count = trimmed.chars().count();
    if count <= MAX_HISTORY_USER_TEXT_CHARS {
        return trimmed.to_string();
    }
    let keep = MAX_HISTORY_USER_TEXT_CHARS.saturating_sub(1);
    let mut out: String = trimmed.chars().take(keep).collect();
    out.push('…');
    out
}

/// Sanitizes and hard-truncates a rolling `Session summary` to both `<= max_chars` Unicode
/// characters and `<= max_tokens` tokens, stripping any stray ChatML or tool XML control tags.
pub fn truncate_session_summary(
    raw: &str,
    max_chars: usize,
    max_tokens: usize,
    counter: Option<&TokenCounter>,
) -> String {
    let mut cleaned = raw.trim().to_string();
    for marker in [
        "<|startoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tools>",
        "</tools>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ] {
        cleaned = cleaned.replace(marker, "");
    }
    let compact: String = cleaned
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if compact.is_empty() || max_chars == 0 || max_tokens == 0 {
        return String::new();
    }

    let count_toks = |s: &str| -> usize {
        if let Some(c) = counter {
            c(s)
        } else {
            estimate_text_tokens(s)
        }
    };

    let chars: Vec<char> = compact.chars().collect();
    let mut end = chars.len().min(max_chars);
    let mut candidate: String = chars[..end].iter().collect();
    while end > 0 && count_toks(&candidate) > max_tokens {
        end -= 1;
        candidate = chars[..end].iter().collect();
    }
    candidate.trim().to_string()
}

/// One evicted near-window entry queued for asynchronous rolling merge into `Session summary`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingSummaryItem {
    seq: u64,
    entry: LiveHistoryEntry,
    tokens: usize,
}

/// Snapshot payload handed to the async background `Session summary` task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionSummaryJob {
    pub existing_summary: Option<String>,
    pub evicted_entries: Vec<LiveHistoryEntry>,
    pub up_to_seq: u64,
    pub pending_tokens: usize,
}

/// Token-budget-driven `Progressive compaction` text history for `LiveP1aSession` (`ADR-0022`).
///
/// Retains the recent near window within `NEAR_WINDOW_MAX_TOKENS (512)` while guaranteeing at
/// least `NEAR_WINDOW_MIN_ENTRIES (2)` complete entries, queues evicted turns in
/// `pending_summary_entries` for asynchronous `Session summary` rolling compression, and tracks
/// monotonic `history_revision` / `summary_revision` for two-tier `Conversation checkpoint`.
#[derive(Clone)]
pub struct LiveTextHistory {
    entries: VecDeque<LiveHistoryEntry>,
    entry_tokens: VecDeque<usize>,
    entry_turn_ids: VecDeque<Option<u64>>,
    total_tokens: usize,
    max_tokens: usize,
    min_entries: usize,
    max_turns: Option<usize>,
    token_counter: Option<TokenCounter>,
    pending_summary_entries: VecDeque<PendingSummaryItem>,
    pending_summary_tokens: usize,
    next_evict_seq: u64,
    session_summary: Option<String>,
    history_revision: u64,
    summary_revision: u64,
}

impl fmt::Debug for LiveTextHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveTextHistory")
            .field("entries_len", &self.entries.len())
            .field("total_tokens", &self.total_tokens)
            .field("max_tokens", &self.max_tokens)
            .field("min_entries", &self.min_entries)
            .field("max_turns", &self.max_turns)
            .field("pending_summary_len", &self.pending_summary_entries.len())
            .field("pending_summary_tokens", &self.pending_summary_tokens)
            .field("has_session_summary", &self.session_summary.is_some())
            .field("history_revision", &self.history_revision)
            .field("summary_revision", &self.summary_revision)
            .finish()
    }
}

impl LiveTextHistory {
    /// Creates a count-capped history (backward-compatible constructor used by explicit-cap tests)
    /// while still enforcing `NEAR_WINDOW_MAX_TOKENS`.
    pub fn new(max_turns: usize) -> Self {
        let cap = max_turns.max(1);
        Self {
            entries: VecDeque::with_capacity(cap + 1),
            entry_tokens: VecDeque::with_capacity(cap + 1),
            entry_turn_ids: VecDeque::with_capacity(cap + 1),
            total_tokens: 0,
            max_tokens: NEAR_WINDOW_MAX_TOKENS,
            min_entries: cap.min(NEAR_WINDOW_MIN_ENTRIES),
            max_turns: Some(cap),
            token_counter: None,
            pending_summary_entries: VecDeque::new(),
            pending_summary_tokens: 0,
            next_evict_seq: 0,
            session_summary: None,
            history_revision: 0,
            summary_revision: 0,
        }
    }

    /// Creates a pure token-budget-driven near-window history (`ADR-0022`).
    pub fn with_token_budget(max_tokens: usize, min_entries: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(8),
            entry_tokens: VecDeque::with_capacity(8),
            entry_turn_ids: VecDeque::with_capacity(8),
            total_tokens: 0,
            max_tokens: max_tokens.max(32),
            min_entries: min_entries.max(1),
            max_turns: None,
            token_counter: None,
            pending_summary_entries: VecDeque::new(),
            pending_summary_tokens: 0,
            next_evict_seq: 0,
            session_summary: None,
            history_revision: 0,
            summary_revision: 0,
        }
    }

    /// Attaches a real tokenizer callback (or test estimator) and recounts cached entry lengths.
    pub fn set_token_counter(&mut self, counter: TokenCounter) {
        self.token_counter = Some(counter);
        let mut total = 0usize;
        self.entry_tokens.clear();
        for entry in &self.entries {
            let toks = self.count_entry_tokens(entry);
            self.entry_tokens.push_back(toks);
            total = total.saturating_add(toks);
        }
        self.total_tokens = total;
        self.evict_to_budget();
    }

    fn count_entry_tokens(&self, entry: &LiveHistoryEntry) -> usize {
        if let Some(ref counter) = self.token_counter {
            estimate_entry_tokens_with(entry, &|s| counter(s))
        } else {
            estimate_entry_tokens_with(entry, &estimate_text_tokens)
        }
    }

    pub fn history_revision(&self) -> u64 {
        self.history_revision
    }

    pub fn summary_revision(&self) -> u64 {
        self.summary_revision
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn min_entries(&self) -> usize {
        self.min_entries
    }

    pub fn pending_summary_len(&self) -> usize {
        self.pending_summary_entries.len()
    }

    pub fn pending_summary_tokens(&self) -> usize {
        self.pending_summary_tokens
    }

    pub fn session_summary(&self) -> Option<&str> {
        self.session_summary.as_deref()
    }

    /// Returns `true` when evicted entries have accumulated enough volume to trigger an async
    /// `Session summary` refresh (`>= 2` entries OR `>= 120` evicted tokens).
    pub fn should_trigger_summary(&self) -> bool {
        self.pending_summary_entries.len() >= SESSION_SUMMARY_TRIGGER_ENTRIES
            || self.pending_summary_tokens >= SESSION_SUMMARY_TRIGGER_TOKENS
    }

    /// Captures a read-only [`SessionSummaryJob`] if the trigger threshold is met.
    pub fn snapshot_summary_job(&self) -> Option<SessionSummaryJob> {
        if !self.should_trigger_summary() {
            return None;
        }
        let up_to_seq = self.pending_summary_entries.back()?.seq;
        let evicted_entries = self
            .pending_summary_entries
            .iter()
            .map(|item| item.entry.clone())
            .collect();
        Some(SessionSummaryJob {
            existing_summary: self.session_summary.clone(),
            evicted_entries,
            up_to_seq,
            pending_tokens: self.pending_summary_tokens,
        })
    }

    /// Applies an asynchronously computed rolling `Session summary`, hard-truncating it to
    /// `<= SESSION_SUMMARY_MAX_CHARS (180)` chars and `<= SESSION_SUMMARY_MAX_TOKENS (200)` tokens,
    /// draining merged `pending_summary_entries` up to `up_to_seq`, and bumping `summary_revision`.
    pub fn apply_session_summary(&mut self, raw_summary: &str, up_to_seq: u64) -> bool {
        let clean = truncate_session_summary(
            raw_summary,
            SESSION_SUMMARY_MAX_CHARS,
            SESSION_SUMMARY_MAX_TOKENS,
            self.token_counter.as_ref(),
        );
        if clean.is_empty() {
            return false;
        }
        while let Some(front) = self.pending_summary_entries.front() {
            if front.seq <= up_to_seq {
                if let Some(removed) = self.pending_summary_entries.pop_front() {
                    self.pending_summary_tokens =
                        self.pending_summary_tokens.saturating_sub(removed.tokens);
                }
            } else {
                break;
            }
        }
        self.session_summary = Some(clean);
        self.summary_revision = self.summary_revision.saturating_add(1);
        true
    }

    pub fn clear(&mut self) {
        let had_entries = !self.entries.is_empty();
        let had_summary = self.session_summary.is_some();
        self.entries.clear();
        self.entry_tokens.clear();
        self.entry_turn_ids.clear();
        self.total_tokens = 0;
        self.pending_summary_entries.clear();
        self.pending_summary_tokens = 0;
        self.session_summary = None;
        if had_entries {
            self.history_revision = self.history_revision.saturating_add(1);
        }
        if had_summary {
            self.summary_revision = self.summary_revision.saturating_add(1);
        }
    }

    /// Returns the full structured history entries in chronological order.
    pub fn entries(&self) -> &VecDeque<LiveHistoryEntry> {
        &self.entries
    }

    /// Returns up to the latest `limit` structured history entries in chronological order.
    pub fn recent_entries(&self, limit: usize) -> Vec<LiveHistoryEntry> {
        let skip = self.entries.len().saturating_sub(limit);
        self.entries.iter().skip(skip).cloned().collect()
    }

    /// Backward-compatible projection of QA / completed tool turns as `(user, assistant)` pairs.
    pub fn turns(&self) -> Vec<(String, String)> {
        self.entries
            .iter()
            .filter_map(|e| match e {
                LiveHistoryEntry::Qa {
                    user_text,
                    assistant_text,
                } => Some((user_text.clone(), assistant_text.clone())),
                LiveHistoryEntry::ToolInteraction {
                    user_text,
                    final_assistant_text: Some(asst),
                    ..
                } => Some((user_text.clone(), asst.clone())),
                _ => None,
            })
            .collect()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn clean_user_text(user_text: &str) -> String {
        sanitize_history_user_text(user_text)
    }

    fn evict_to_budget(&mut self) -> bool {
        let mut evicted_any = false;
        while self.entries.len() > 1
            && ((self.entries.len() > self.min_entries && self.total_tokens > self.max_tokens)
                || self.max_turns.is_some_and(|cap| self.entries.len() > cap))
        {
            if let (Some(entry), Some(toks)) =
                (self.entries.pop_front(), self.entry_tokens.pop_front())
            {
                let _ = self.entry_turn_ids.pop_front();
                self.total_tokens = self.total_tokens.saturating_sub(toks);
                self.next_evict_seq = self.next_evict_seq.saturating_add(1);
                if self.pending_summary_entries.len() >= MAX_PENDING_SUMMARY_ENTRIES
                    && let Some(dropped) = self.pending_summary_entries.pop_front()
                {
                    self.pending_summary_tokens =
                        self.pending_summary_tokens.saturating_sub(dropped.tokens);
                }
                self.pending_summary_tokens = self.pending_summary_tokens.saturating_add(toks);
                self.pending_summary_entries.push_back(PendingSummaryItem {
                    seq: self.next_evict_seq,
                    entry,
                    tokens: toks,
                });
                evicted_any = true;
            } else {
                break;
            }
        }
        evicted_any
    }

    fn push_entry_bounded(&mut self, entry: LiveHistoryEntry) {
        self.push_entry_bounded_with_turn_id(entry, None);
    }

    fn push_entry_bounded_with_turn_id(&mut self, entry: LiveHistoryEntry, turn_id: Option<u64>) {
        let toks = self.count_entry_tokens(&entry);
        self.entries.push_back(entry);
        self.entry_tokens.push_back(toks);
        self.entry_turn_ids.push_back(turn_id);
        self.total_tokens = self.total_tokens.saturating_add(toks);
        let _ = self.evict_to_budget();
        self.history_revision = self.history_revision.saturating_add(1);
    }

    fn recount_entry_at(&mut self, idx: usize) {
        if let Some(entry) = self.entries.get(idx) {
            let new_toks = self.count_entry_tokens(entry);
            if let Some(old_toks) = self.entry_tokens.get_mut(idx) {
                self.total_tokens = self
                    .total_tokens
                    .saturating_sub(*old_toks)
                    .saturating_add(new_toks);
                *old_toks = new_toks;
            }
        }
        let _ = self.evict_to_budget();
    }

    /// Appends a completed QA turn, skipping empty assistant replies and deduplicating consecutive
    /// identical assistant texts so an accidental fallback can never become a multi-copy attractor.
    pub fn push_turn(&mut self, user_text: &str, assistant_text: &str) -> bool {
        self.push_turn_inner(None, user_text, assistant_text)
    }

    /// Appends a completed QA turn tagged with `turn_id` so deferred idle `post_turn_asr` can
    /// backfill the real transcript later and bump `history_revision`.
    pub fn push_turn_with_id(
        &mut self,
        turn_id: u64,
        user_text: &str,
        assistant_text: &str,
    ) -> bool {
        self.push_turn_inner(Some(turn_id), user_text, assistant_text)
    }

    fn push_turn_inner(
        &mut self,
        turn_id: Option<u64>,
        user_text: &str,
        assistant_text: &str,
    ) -> bool {
        let a = assistant_text.trim();
        if a.is_empty() {
            return false;
        }
        if self
            .entries
            .back()
            .and_then(LiveHistoryEntry::last_assistant_text)
            .is_some_and(|prev_a| prev_a == a)
        {
            return false;
        }
        self.push_entry_bounded_with_turn_id(
            LiveHistoryEntry::Qa {
                user_text: Self::clean_user_text(user_text),
                assistant_text: a.to_string(),
            },
            turn_id,
        );
        true
    }

    /// Backfills the user ASR transcript on an existing `Qa` turn identified by `turn_id` and
    /// increments `history_revision` so Wave 2 `plan_checkpoint_transition` refreshes
    /// `committed_history_checkpoint` automatically on the next turn transition.
    pub fn update_qa_user_text(&mut self, turn_id: u64, user_text: &str) -> bool {
        let trimmed = user_text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let clean = sanitize_history_user_text(trimmed);
        let mut updated_idx = None;
        for idx in (0..self.entries.len()).rev() {
            if self.entry_turn_ids.get(idx).copied().flatten() == Some(turn_id)
                && let Some(LiveHistoryEntry::Qa {
                    user_text: slot, ..
                }) = self.entries.get_mut(idx)
            {
                if *slot == clean {
                    return false;
                }
                *slot = clean;
                updated_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = updated_idx {
            self.recount_entry_at(idx);
            self.history_revision = self.history_revision.saturating_add(1);
            return true;
        }
        false
    }

    /// Returns `true` if a `ToolInteraction` for `call_id` has already been recorded.
    pub fn has_tool_call(&self, call_id: &str) -> bool {
        self.entries.iter().any(|e| {
            matches!(
                e,
                LiveHistoryEntry::ToolInteraction { call_id: id, .. } if id == call_id
            )
        })
    }

    /// Records a G1-complete tool interaction (`<tool_call>` paired with real or cancelled
    /// `<tool_response>`). Idempotent on `call_id`: if `call_id` already exists (e.g., already
    /// cancelled on barge-in), returns `false` without overwriting the recorded `<tool_response>`.
    pub fn push_tool_interaction(
        &mut self,
        call_id: &str,
        user_text: &str,
        tool_call_xml: &str,
        tool_response_text: &str,
        final_assistant_text: Option<&str>,
    ) -> bool {
        let xml = tool_call_xml.trim();
        let resp = tool_response_text.trim();
        if call_id.trim().is_empty() || xml.is_empty() || resp.is_empty() {
            return false;
        }
        if self.has_tool_call(call_id) {
            return false;
        }
        let final_asst = final_assistant_text
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        self.push_entry_bounded(LiveHistoryEntry::ToolInteraction {
            call_id: call_id.to_string(),
            user_text: Self::clean_user_text(user_text),
            tool_call_xml: xml.to_string(),
            tool_response_text: resp.to_string(),
            final_assistant_text: final_asst,
        });
        true
    }

    /// Attaches or updates the spoken second-round assistant reply on an existing `ToolInteraction`.
    pub fn update_tool_final_assistant_text(
        &mut self,
        call_id: &str,
        final_assistant_text: &str,
    ) -> bool {
        let trimmed = final_assistant_text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let mut updated_idx = None;
        for (idx, entry) in self.entries.iter_mut().enumerate().rev() {
            if let LiveHistoryEntry::ToolInteraction {
                call_id: id,
                final_assistant_text: slot,
                ..
            } = entry
                && id == call_id
            {
                *slot = Some(trimmed.to_string());
                updated_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = updated_idx {
            self.recount_entry_at(idx);
            self.history_revision = self.history_revision.saturating_add(1);
            return true;
        }
        false
    }

    /// Updates the user ASR transcript on an existing `ToolInteraction` once deferred ASR completes.
    pub fn update_tool_user_text(&mut self, call_id: &str, user_text: &str) -> bool {
        let trimmed = user_text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let clean = sanitize_history_user_text(trimmed);
        let mut updated_idx = None;
        for (idx, entry) in self.entries.iter_mut().enumerate().rev() {
            if let LiveHistoryEntry::ToolInteraction {
                call_id: id,
                user_text: slot,
                ..
            } = entry
                && id == call_id
            {
                *slot = clean;
                updated_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = updated_idx {
            self.recount_entry_at(idx);
            self.history_revision = self.history_revision.saturating_add(1);
            return true;
        }
        false
    }

    /// Reserved Wave 3 entry point for recording proactive background delegation announcements.
    pub fn push_background_announcement(
        &mut self,
        task_id: &str,
        tool_name: Option<&str>,
        summary: &str,
        spoken_text: &str,
    ) -> bool {
        let sum = summary.trim();
        let spk = spoken_text.trim();
        if task_id.trim().is_empty() || sum.is_empty() {
            return false;
        }
        self.push_entry_bounded(LiveHistoryEntry::BackgroundAnnouncement {
            task_id: task_id.to_string(),
            tool_name: tool_name.map(ToString::to_string),
            summary: sum.to_string(),
            spoken_text: spk.to_string(),
        });
        true
    }

    /// Attaches the spoken assistant announcement text to the most recent matching
    /// `BackgroundAnnouncement` entry once proactive speaking finishes.
    pub fn update_background_announcement_spoken_text(
        &mut self,
        task_id: &str,
        spoken_text: &str,
    ) -> bool {
        let trimmed = spoken_text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let mut updated_idx = None;
        for (idx, entry) in self.entries.iter_mut().enumerate().rev() {
            if let LiveHistoryEntry::BackgroundAnnouncement {
                task_id: id,
                spoken_text: slot,
                ..
            } = entry
                && id == task_id
            {
                *slot = trimmed.to_string();
                updated_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = updated_idx {
            self.recount_entry_at(idx);
            self.history_revision = self.history_revision.saturating_add(1);
            return true;
        }
        false
    }

    /// Verifies G1 prompt integrity across all stored entries: every `<tool_call>` has a
    /// non-empty paired `<tool_response>`.
    pub fn validate_g1_integrity(&self) -> bool {
        self.entries.iter().all(|e| match e {
            LiveHistoryEntry::ToolInteraction {
                tool_call_xml,
                tool_response_text,
                ..
            } => !tool_call_xml.trim().is_empty() && !tool_response_text.trim().is_empty(),
            _ => true,
        })
    }
}

impl Default for LiveTextHistory {
    fn default() -> Self {
        Self::with_token_budget(NEAR_WINDOW_MAX_TOKENS, NEAR_WINDOW_MIN_ENTRIES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::AUDIO_IN_SAMPLES_PER_CHUNK;

    fn rms_db(samples: &[f32]) -> f32 {
        let s2: f64 = samples
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>();
        let rms = ((s2 / (samples.len().max(1) as f64)) + 1e-12).sqrt();
        (20.0 * rms.log10()) as f32
    }

    fn make_sine_chunk(freq_hz: f32, target_db: f32, chunk_idx: usize) -> Vec<f32> {
        let amp = 10.0_f32.powf(target_db / 20.0) * std::f32::consts::SQRT_2;
        (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = ((chunk_idx * AUDIO_IN_SAMPLES_PER_CHUNK + i) as f32)
                    / (AUDIO_IN_SAMPLE_RATE as f32);
                amp * (2.0 * PI * freq_hz * t).sin()
            })
            .collect()
    }

    fn make_pseudo_noise_chunk(target_db: f32, seed: u64) -> Vec<f32> {
        let mut st = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut raw = Vec::with_capacity(AUDIO_IN_SAMPLES_PER_CHUNK);
        let mut acc = 0.0_f32;
        for _ in 0..AUDIO_IN_SAMPLES_PER_CHUNK {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (((st >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
            acc = 0.85 * acc + 0.15 * u;
            raw.push(acc);
        }
        let cur = rms_db(&raw);
        let gain = 10.0_f32.powf((target_db - cur) / 20.0);
        raw.into_iter().map(|x| x * gain).collect()
    }

    #[test]
    fn conditioner_boosts_quiet_speech_without_clipping() {
        let mut cond = LiveMicConditioner::default();
        // 5 chunks of -52 dBFS ambient room floor
        for i in 0..5 {
            let n = make_pseudo_noise_chunk(-52.0, 100 + i as u64);
            let _ = cond.process_chunk(&n);
            assert!(
                cond.applied_gain_db() <= 0.0,
                "noise before speech must never receive positive gain, got {}",
                cond.applied_gain_db()
            );
        }
        // 6 chunks of quiet -32 dBFS voice (400 Hz) + -52 dBFS floor
        let mut last_out_db = -85.0_f32;
        let mut peak = 0.0_f32;
        for i in 0..6 {
            let s = make_sine_chunk(400.0, -32.0, i);
            let n = make_pseudo_noise_chunk(-52.0, 200 + i as u64);
            let mixed: Vec<f32> = s.iter().zip(n.iter()).map(|(a, b)| a + b).collect();
            let out = cond.process_chunk(&mixed);
            last_out_db = rms_db(&out);
            peak = out.iter().fold(peak, |m, &x| m.max(x.abs()));
        }
        assert!(
            (8.0..=14.0).contains(&cond.applied_gain_db()),
            "expected +8..+14 dB smooth gain on -32 dB speech, got {}",
            cond.applied_gain_db()
        );
        assert!(
            (-24.0..=-18.5).contains(&last_out_db),
            "expected lifted speech near -20 dB, got {last_out_db:.1} dB"
        );
        assert!(
            peak < 0.98,
            "soft limiter must prevent clipping, peak={peak}"
        );
    }

    #[test]
    fn conditioner_never_amplifies_pure_room_noise_for_15_seconds() {
        for &noise_db in &[-45.0_f32, -35.0_f32] {
            let mut cond = LiveMicConditioner::default();
            for i in 0..95 {
                let n = make_pseudo_noise_chunk(noise_db, 1000 + i as u64);
                let out = cond.process_chunk(&n);
                assert!(
                    cond.applied_gain_db() <= 0.0,
                    "pure {noise_db} dB noise at chunk {i} must never receive positive gain, got {}",
                    cond.applied_gain_db()
                );
                assert!(
                    rms_db(&out) <= noise_db + 0.5,
                    "conditioned room noise must stay at or below input level: in={noise_db}, out={:.1}",
                    rms_db(&out)
                );
            }
        }
    }

    #[test]
    fn conditioner_is_transparent_on_loud_speech_and_strips_dc_rumble() {
        let mut cond = LiveMicConditioner::default();
        // Loud -18 dBFS 500 Hz speech + large 0.25 DC offset
        let mut out_last = Vec::new();
        for i in 0..5 {
            let s: Vec<f32> = make_sine_chunk(500.0, -18.0, i)
                .into_iter()
                .map(|x| x + 0.25)
                .collect();
            out_last = cond.process_chunk(&s);
        }
        assert_eq!(
            cond.applied_gain_db(),
            0.0,
            "speech already at -18 dBFS must not be boosted"
        );
        let dc_mean = out_last.iter().sum::<f32>() / (out_last.len() as f32);
        assert!(
            dc_mean.abs() < 1e-3,
            "80 Hz HPF must eliminate DC offset, residual={dc_mean}"
        );
    }

    #[test]
    fn idle_lead_tracker_resets_turn0_and_preserves_multiturn_context() {
        let mut tr = LiveIdleLeadTracker::new(18);

        // Turn 0: 17 pure idle chunks -> Normal; 18th chunk -> ResetPrefillCache
        for _ in 0..17 {
            assert_eq!(tr.step(true, 0), LiveIdleLeadAction::Normal);
        }
        assert_eq!(tr.step(true, 0), LiveIdleLeadAction::ResetPrefillCache);
        assert!(!tr.is_kv_paused());

        // Turn 0 speech interrupts idle counter cleanly
        for _ in 0..10 {
            assert_eq!(tr.step(true, 0), LiveIdleLeadAction::Normal);
        }
        assert_eq!(tr.step(false, 0), LiveIdleLeadAction::Normal);
        assert_eq!(tr.pure_silent_chunks(), 0);

        // Turn 1 (multi-turn history exists!): NEVER resets prefill cache; pauses KV writes at chunk 18
        tr.reset_turn();
        for _ in 0..17 {
            assert_eq!(tr.step(true, 1), LiveIdleLeadAction::Normal);
        }
        assert_eq!(tr.step(true, 1), LiveIdleLeadAction::PauseKvWrites);
        assert!(tr.is_kv_paused());
        // Additional idle chunks stay paused without resetting history
        for _ in 0..40 {
            assert_eq!(tr.step(true, 1), LiveIdleLeadAction::PauseKvWrites);
        }
        // User resumes speaking -> ResumeWithPreRoll once, then Normal
        assert_eq!(tr.step(false, 1), LiveIdleLeadAction::ResumeWithPreRoll);
        assert!(!tr.is_kv_paused());
        assert_eq!(tr.step(false, 1), LiveIdleLeadAction::Normal);
    }

    #[test]
    fn conditioner_disables_positive_agc_during_speaking() {
        let mut cond = LiveMicConditioner::default();
        // Establish quiet -68 dBFS NS silence floor
        for i in 0..5 {
            let n = make_pseudo_noise_chunk(-68.0, 500 + i as u64);
            let _ = cond.process_chunk_with_mode(&n, true);
        }
        // Feed -32 dBFS residual speaker echo while SPEAKING (`allow_positive_agc = false`)
        for i in 0..5 {
            let echo = make_sine_chunk(520.0, -32.0, i);
            let out = cond.process_chunk_with_mode(&echo, false);
            assert_eq!(
                cond.applied_gain_db(),
                0.0,
                "SPEAKING mode must never apply positive AGC to echo"
            );
            assert!(
                rms_db(&out) <= -31.5,
                "SPEAKING echo must not be boosted, got {:.1} dB",
                rms_db(&out)
            );
        }
    }

    #[test]
    fn conditioner_holds_learned_speaking_gain_capped_at_8db_without_pumping_on_echo() {
        let mut cond = LiveMicConditioner::default();
        // 5 chunks of -55 dBFS raw MacBook room floor -> 0 dB gain
        for i in 0..5 {
            let n = make_pseudo_noise_chunk(-55.0, 700 + i as u64);
            let _ = cond.process_chunk_with_mode(&n, true);
        }
        assert_eq!(cond.learned_speech_gain_db(), 0.0);

        // 6 chunks of quiet -35 dBFS user speech in LISTENING -> learns +11..+14 dB gain,
        // capped at +8.0 dB for read-only SPEAKING hold.
        for i in 0..6 {
            let s = make_sine_chunk(340.0, -35.0, i);
            let n = make_pseudo_noise_chunk(-55.0, 800 + i as u64);
            let mixed: Vec<f32> = s.iter().zip(n.iter()).map(|(a, b)| a + b).collect();
            let _ = cond.process_chunk_with_mode(&mixed, true);
        }
        assert!(
            cond.applied_gain_db() > 9.0,
            "LISTENING should learn >9 dB on -35 dBFS speech, got {}",
            cond.applied_gain_db()
        );
        assert!(
            (cond.learned_speech_gain_db() - 8.0).abs() < 1e-4,
            "held speaking gain must be capped at +8.0 dB, got {}",
            cond.learned_speech_gain_db()
        );

        // Pause + reset_turn_keep_noise_floor() right before SPEAK_ONSET must keep learned hold.
        for i in 0..3 {
            let n = make_pseudo_noise_chunk(-55.0, 850 + i as u64);
            let _ = cond.process_chunk_with_mode(&n, true);
        }
        cond.reset_turn_keep_noise_floor();
        assert!((cond.learned_speech_gain_db() - 8.0).abs() < 1e-4);

        // Enter SPEAKING: gain stays frozen at +8.0 dB (never snaps to 0 dB, never pumps higher),
        // lifting a -36 dBFS user barge-in to ~ -28 dBFS while soft-limiting peaks < 0.98.
        let mut peak = 0.0_f32;
        for i in 0..6 {
            let voice = make_sine_chunk(410.0, -36.0, i);
            let out = cond.process_chunk_with_mode(&voice, false);
            assert!(
                (cond.applied_gain_db() - 8.0).abs() < 1e-4,
                "SPEAKING must hold frozen +8.0 dB gain without pumping, got {}",
                cond.applied_gain_db()
            );
            let out_db = rms_db(&out);
            assert!(
                (-29.5..=-26.5).contains(&out_db),
                "expected -36 dBFS lifted by +8 dB to ~-28 dBFS, got {out_db:.1} dB"
            );
            peak = out.iter().fold(peak, |m, &x| m.max(x.abs()));
        }
        assert!(peak < 0.98);

        // Loud -10 dBFS burst in SPEAKING must still be soft-limited cleanly without pumping gain.
        let loud = make_sine_chunk(410.0, -10.0, 9);
        let out_loud = cond.process_chunk_with_mode(&loud, false);
        let loud_peak = out_loud.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        assert!(
            loud_peak < 0.99,
            "soft limiter must cap peak, got {loud_peak}"
        );
        assert!((cond.applied_gain_db() - 8.0).abs() < 1e-4);
    }

    fn make_speech_like_24k(chunk_idx: usize, target_db: f32) -> Vec<f32> {
        let n = 3840usize; // 160 ms @ 24 kHz
        let mut raw = Vec::with_capacity(n);
        for i in 0..n {
            let t = ((chunk_idx * n + i) as f32) / 24000.0;
            // Amplitude-modulated multi-harmonic speech-like waveform
            let env = 0.55 + 0.45 * (2.0 * PI * 4.2 * t).sin();
            let sig = env
                * (0.55 * (2.0 * PI * 210.0 * t).sin()
                    + 0.30 * (2.0 * PI * 485.0 * t).sin()
                    + 0.15 * (2.0 * PI * 1120.0 * t).sin());
            raw.push(sig);
        }
        let cur = rms_db(&raw);
        let gain = 10.0_f32.powf((target_db - cur) / 20.0);
        raw.into_iter().map(|x| x * gain).collect()
    }

    #[test]
    fn echo_guard_suppresses_delayed_filtered_and_faint_speaker_echo() {
        let mut guard = LiveEchoGuard::default();
        // Push 4 chunks of -18 dBFS assistant speech into far-end playback buffer
        let mut far_chunks_16k = Vec::new();
        for c in 0..4 {
            let p24 = make_speech_like_24k(c, -18.0);
            guard.push_far_end_24k(&p24);
            // Matching 16 kHz version for constructing delayed echo
            let mut p16 = Vec::with_capacity(AUDIO_IN_SAMPLES_PER_CHUNK);
            for i in 0..AUDIO_IN_SAMPLES_PER_CHUNK {
                let pos = (i as f32) * 1.5;
                let i0 = (pos as usize).min(p24.len() - 1);
                let i1 = (i0 + 1).min(p24.len() - 1);
                let frac = pos - (i0 as f32);
                p16.push(p24[i0] * (1.0 - frac) + p24[i1] * frac);
            }
            far_chunks_16k.push(p16);
        }

        // Case 1: Linear delayed echo at -12 / -18 / -24 / -30 dB (160 ms delay) + -68 dB NS floor
        for &atten_db in &[-12.0_f32, -18.0, -24.0, -30.0] {
            let g = 10.0_f32.powf(atten_db / 20.0);
            let noise = make_pseudo_noise_chunk(-68.0, 900 + atten_db.abs() as u64);
            let mic: Vec<f32> = far_chunks_16k[2]
                .iter()
                .zip(noise.iter())
                .map(|(&s, &n)| s * g + n)
                .collect();
            let chk = guard.analyze_near_end_16k(&mic);
            assert!(chk.far_end_active);
            assert!(
                chk.is_likely_echo,
                "delayed echo {atten_db} dB must be flagged as echo: {chk:?}"
            );
            let (yield_now, suppressed) = guard.evaluate_live_barge_in(true, 0.75, chk);
            assert!(!yield_now, "echo {atten_db} dB must NEVER trigger barge-in");
            assert!(suppressed);
        }

        // Case 2: Faint correlated residual (-38 dBFS attenuated speaker echo + noise, corr >= 0.22)
        // must still be suppressed as echo.
        let faint_g = 10.0_f32.powf(-22.0 / 20.0);
        let faint_noise = make_pseudo_noise_chunk(-41.0, 955);
        let faint_correlated_residual: Vec<f32> = far_chunks_16k[2]
            .iter()
            .zip(faint_noise.iter())
            .map(|(&s, &n)| s * faint_g + n)
            .collect();
        let chk_faint = guard.analyze_near_end_16k(&faint_correlated_residual);
        assert!(
            chk_faint.waveform_corr >= 0.22 && chk_faint.resid_rms_db < -34.0,
            "expected correlated faint echo fixture (corr>=0.22, resid<-34), got {chk_faint:?}"
        );
        assert!(
            chk_faint.is_likely_echo,
            "correlated faint residual while speaking must be suppressed: {chk_faint:?}"
        );
        let (yield_faint, _) = guard.evaluate_live_barge_in(true, 0.72, chk_faint);
        assert!(!yield_faint);
    }

    #[test]
    fn echo_guard_allows_low_correlation_quiet_user_barge_in_and_suppresses_hal_loudspeaker_echo() {
        let cfg = LiveEchoGuardConfig::for_hal_no_aec();
        assert_eq!(cfg.min_live_barge_resid_rms_db, -42.0);
        assert_eq!(cfg.fast_barge_resid_rms_db, -32.0);
        assert_eq!(cfg.fast_barge_max_corr, 0.35);

        let mut guard = LiveEchoGuard::new(cfg);
        let mut far_chunks_16k = Vec::new();
        for c in 0..4 {
            let p24 = make_speech_like_24k(c, -18.0);
            guard.push_far_end_24k(&p24);
            let mut p16 = Vec::with_capacity(AUDIO_IN_SAMPLES_PER_CHUNK);
            for i in 0..AUDIO_IN_SAMPLES_PER_CHUNK {
                let pos = (i as f32) * 1.5;
                let i0 = (pos as usize).min(p24.len() - 1);
                let i1 = (i0 + 1).min(p24.len() - 1);
                let frac = pos - (i0 as f32);
                p16.push(p24[i0] * (1.0 - frac) + p24[i1] * frac);
            }
            far_chunks_16k.push(p16);
        }

        // 1. Reproduce real trace low-corr (-36..-40 dBFS, corr < 0.22, p_barge >= 0.70) user barge-in:
        //    must NEVER be killed as `is_likely_echo`, and must yield within borderline_confirm_chunks!
        for &target_db in &[-36.0_f32, -40.0] {
            guard.reset_barge_streak();
            let low_corr_voice = make_sine_chunk(733.0, target_db, 11);
            let chk = guard.analyze_near_end_16k(&low_corr_voice);
            assert!(
                chk.waveform_corr < 0.22 && !chk.is_likely_echo,
                "low-corr {target_db} dBFS speech must not be flagged as echo: {chk:?}"
            );
            let (y1, _) = guard.evaluate_live_barge_in(true, 0.82, chk);
            let (y2, s2) = guard.evaluate_live_barge_in(true, 0.82, chk);
            assert!(
                y1 || (y2 && !s2),
                "low-corr {target_db} dBFS speech with p_barge=0.82 must yield cleanly: {chk:?}"
            );
        }

        // 2. Moderate HAL user speech (-30 dBFS, e.g. -38 dBFS lifted by +8 dB held gain) with
        //    moderate room echo leakage (corr ~ 0.25..0.32 < 0.35) yields immediately in 1 chunk!
        guard.reset_barge_streak();
        let fast_chk = EchoCheckResult {
            far_end_active: true,
            far_end_rms_db: -18.0,
            near_rms_db: -29.5,
            resid_rms_db: -30.5,
            waveform_corr: 0.31,
            envelope_corr: 0.25,
            is_likely_echo: false,
        };
        let (yield_fast, supp_fast) = guard.evaluate_live_barge_in(true, 0.80, fast_chk);
        assert!(
            yield_fast && !supp_fast,
            "HAL -30.5 dBFS resid with corr=0.31 < 0.35 must trigger 1-chunk fast barge-in"
        );

        // 3. Reproduce real T10 high-correlation loudspeaker echo (corr 0.43..0.90, resid -43..-35 dBFS
        //    raw and -35..-27 dBFS even under +8 dB held gain): MUST be cleanly suppressed!
        for &(corr_target, resid_db, p_barge) in &[
            (0.44_f32, -35.5_f32, 0.86_f32),
            (0.61, -36.6, 0.68),
            (0.71, -38.1, 0.83),
            (0.90, -43.8, 0.84),
            // Same T10 echo if boosted by +8 dB held SPEAKING gain
            (0.44, -27.5, 0.86),
            (0.71, -30.1, 0.83),
        ] {
            guard.reset_barge_streak();
            // Also verify direct real-signal high-corr suppression via analyze_near_end_16k:
            let linear_echo = (corr_target >= cfg.waveform_corr_thresh
                && resid_db < cfg.linear_echo_max_resid_rms_db)
                || (corr_target >= cfg.strong_corr_echo_thresh
                    && resid_db < cfg.strong_corr_echo_max_resid_rms_db);
            assert!(
                linear_echo,
                "T10-like echo corr={corr_target} resid={resid_db} must classify as linear_echo"
            );
            let chk = EchoCheckResult {
                far_end_active: true,
                far_end_rms_db: -18.0,
                near_rms_db: resid_db + 3.0,
                resid_rms_db: resid_db,
                waveform_corr: corr_target,
                envelope_corr: 0.55,
                is_likely_echo: linear_echo,
            };
            let (y, supp) = guard.evaluate_live_barge_in(true, p_barge, chk);
            assert!(
                !y && supp,
                "T10-like loudspeaker echo corr={corr_target} resid={resid_db} must be suppressed"
            );
        }

        // Real waveform check: delayed speaker echo mixed with uncorrelated room reverb giving
        // corr in 0.50..0.90 and resid around -36 dBFS must be flagged & suppressed by analyze_near_end_16k.
        let echo_g = 10.0_f32.powf(-14.0 / 20.0);
        let reverb_noise = make_pseudo_noise_chunk(-37.0, 1234);
        let t10_like_mic: Vec<f32> = far_chunks_16k[2]
            .iter()
            .zip(reverb_noise.iter())
            .map(|(&s, &n)| s * echo_g + n)
            .collect();
        let chk_t10 = guard.analyze_near_end_16k(&t10_like_mic);
        assert!(
            chk_t10.waveform_corr >= 0.43 && chk_t10.is_likely_echo,
            "real high-corr T10-like loudspeaker echo must be flagged as echo: {chk_t10:?}"
        );
        let (y_t10, s_t10) = guard.evaluate_live_barge_in(true, 0.86, chk_t10);
        assert!(!y_t10 && s_t10);
    }

    #[test]
    fn echo_guard_passes_true_user_barge_in_even_with_concurrent_echo() {
        let mut guard = LiveEchoGuard::default();
        let mut last_far_16k = Vec::new();
        for c in 0..4 {
            let p24 = make_speech_like_24k(c, -18.0);
            guard.push_far_end_24k(&p24);
            if c == 2 {
                for i in 0..AUDIO_IN_SAMPLES_PER_CHUNK {
                    let pos = (i as f32) * 1.5;
                    let i0 = (pos as usize).min(p24.len() - 1);
                    let i1 = (i0 + 1).min(p24.len() - 1);
                    let frac = pos - (i0 as f32);
                    last_far_16k.push(p24[i0] * (1.0 - frac) + p24[i1] * frac);
                }
            }
        }

        // True user barge-in (-21 dBFS unrelated speech) mixed with -18 dB speaker echo
        let echo_g = 10.0_f32.powf(-18.0 / 20.0);
        let user_voice: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / 16000.0;
                let s = 0.6 * (2.0 * PI * 337.0 * t).sin() + 0.4 * (2.0 * PI * 811.0 * t).sin();
                s * 0.16
            })
            .collect();
        let double_talk: Vec<f32> = user_voice
            .iter()
            .zip(last_far_16k.iter())
            .map(|(&u, &e)| u + e * echo_g)
            .collect();

        let chk = guard.analyze_near_end_16k(&double_talk);
        assert!(chk.far_end_active);
        assert!(
            !chk.is_likely_echo,
            "true -21 dBFS double-talk must NOT be flagged as echo: {chk:?}"
        );
        let (yield_fast, suppressed) = guard.evaluate_live_barge_in(true, 0.92, chk);
        assert!(
            yield_fast && !suppressed,
            "strong true user barge-in must yield immediately in 1 chunk: {chk:?}"
        );
    }

    #[test]
    fn turn_audio_buffer_captures_preroll_across_pauses_and_enforces_cap() {
        let mut buf = LiveTurnAudioBuffer::new(2, 4);
        let sil = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        let speech = vec![0.1_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        // 3 silent chunks -> retains only last 2 pre-roll chunks
        for _ in 0..3 {
            buf.push_listening_chunk(&sil, false);
        }
        assert_eq!(buf.len_samples(), 0);
        // Speech starts -> flushes 2 pre-roll chunks + 1 speech chunk = 3 chunks
        buf.push_listening_chunk(&speech, true);
        assert_eq!(buf.len_samples(), 3 * AUDIO_IN_SAMPLES_PER_CHUNK);
        // Mid-turn pause (e.g., around backchannel) is preserved once recording started
        buf.push_listening_chunk(&sil, false);
        buf.push_listening_chunk(&speech, true);
        assert_eq!(buf.len_samples(), 5 * AUDIO_IN_SAMPLES_PER_CHUNK);
        // Pushing 30 more chunks respects 4s cap (64,000 samples)
        for _ in 0..30 {
            buf.push_listening_chunk(&speech, true);
        }
        assert_eq!(buf.len_samples(), 4 * (AUDIO_IN_SAMPLE_RATE as usize));
        let taken = buf.take_turn_pcm();
        assert_eq!(taken.len(), 4 * (AUDIO_IN_SAMPLE_RATE as usize));
        assert_eq!(buf.len_samples(), 0);
    }

    #[test]
    fn live_text_history_bounds_turns_and_blocks_repetition_attractor() {
        let mut hist = LiveTextHistory::new(3);
        assert!(hist.push_turn("你是谁？", "我是LFM，由Liquid AI构建。"));
        // Consecutive identical reply must NOT stack a 2nd copy into history
        assert!(!hist.push_turn("今天天气怎么样？", "我是LFM，由Liquid AI构建。"));
        assert_eq!(hist.len(), 1);
        assert!(hist.push_turn("讲个笑话", "好的，给你讲个笑话。"));
        assert!(hist.push_turn("杭州景点", "推荐西湖和灵隐寺。"));
        assert!(hist.push_turn("推荐书籍", "推荐三本科普书。"));
        // Max 3 turns retained (oldest evicted)
        assert_eq!(hist.len(), 3);
        assert_eq!(hist.turns()[0].0, "讲个笑话");
        assert_eq!(hist.turns()[2].0, "推荐书籍");
    }

    #[test]
    fn live_text_history_enforces_g1_tool_pairing_and_supports_background_variant() {
        let mut hist = LiveTextHistory::new(5);
        // Empty tool_response is rejected to enforce G1 integrity.
        assert!(!hist.push_tool_interaction(
            "tc-empty",
            "几点了",
            "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>",
            "   ",
            None,
        ));
        assert!(hist.is_empty());

        // Valid paired tool interaction accepted; duplicate call_id is idempotent (no overwrite).
        assert!(hist.push_tool_interaction(
            "tc-1",
            "现在几点了",
            "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>",
            "2026-12-28 星期一 12:00:00 UTC+08:00",
            None,
        ));
        assert!(!hist.push_tool_interaction(
            "tc-1",
            "现在几点了",
            "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>",
            r#"{"status":"cancelled","reason":"user_barge_in"}"#,
            None,
        ));
        assert!(hist.update_tool_final_assistant_text("tc-1", "现在是中午12点整。"));

        // Wave 3 background announcement variant.
        assert!(hist.push_background_announcement(
            "bg-1",
            Some("delegate_background"),
            "已汇总三条结论",
            "刚刚后台任务已经完成了。",
        ));

        assert_eq!(hist.len(), 2);
        assert!(hist.validate_g1_integrity());
        assert_eq!(
            hist.turns(),
            vec![("现在几点了".to_string(), "现在是中午12点整。".to_string())]
        );
    }

    #[test]
    fn token_budget_near_window_evicts_to_512_tokens_and_enforces_2_entry_floor() {
        let mut hist = LiveTextHistory::default();
        assert_eq!(hist.max_tokens(), NEAR_WINDOW_MAX_TOKENS);
        assert_eq!(hist.min_entries(), NEAR_WINDOW_MIN_ENTRIES);
        // Deterministic 1-char = 1-token counter for exact boundary checks.
        hist.set_token_counter(Arc::new(|s: &str| s.chars().count()));

        // 1. Two huge entries (> 512 tokens combined) MUST BOTH stay due to >=2 hard floor!
        let long_u1 = "问".repeat(180);
        let long_a1 = "答".repeat(180);
        let long_u2 = "再".repeat(180);
        let long_a2 = "回".repeat(180);
        assert!(hist.push_turn(&long_u1, &long_a1));
        assert!(hist.push_turn(&long_u2, &long_a2));
        assert_eq!(
            hist.len(),
            2,
            "must retain at least 2 entries even over 512 tok"
        );
        assert!(hist.total_tokens() > NEAR_WINDOW_MAX_TOKENS);
        assert_eq!(hist.pending_summary_len(), 0);
        assert!(!hist.should_trigger_summary());

        // 2. Pushing a 3rd entry evicts entry #1 into pending_summary_entries and bumps history_revision!
        let rev_before = hist.history_revision();
        assert!(hist.push_turn("第三个问题", "第三个简短回答。"));
        assert_eq!(
            hist.len(),
            2,
            "must evict oldest down to 2-entry floor when over 512 tok"
        );
        assert!(hist.history_revision() > rev_before);
        assert_eq!(hist.pending_summary_len(), 1);
        assert!(
            hist.pending_summary_tokens() >= SESSION_SUMMARY_TRIGGER_TOKENS,
            "single large evicted turn (>=120 tok) must cross token trigger threshold"
        );
        assert!(hist.should_trigger_summary());

        // 3. Two small evicted entries (< 120 tok total) cross the >=2 entries threshold!
        let mut small = LiveTextHistory::with_token_budget(80, NEAR_WINDOW_MIN_ENTRIES);
        small.set_token_counter(Arc::new(|s: &str| s.chars().count()));
        assert!(small.push_turn("问题一", "回答一")); // ~18 tok
        assert!(small.push_turn("问题二", "回答二")); // ~18 tok
        assert!(small.push_turn("问题三", "回答三")); // ~18 tok
        assert!(small.push_turn("问题四", "回答四")); // ~18 tok (72 <= 80)
        assert_eq!(small.pending_summary_len(), 0);
        assert!(small.push_turn("问题五", "回答五")); // 90 > 80 -> evicts 1
        assert_eq!(small.pending_summary_len(), 1);
        assert!(!small.should_trigger_summary());
        assert!(small.push_turn("问题六", "回答六")); // evicts 2nd -> crosses >=2 entries!
        assert_eq!(small.pending_summary_len(), 2);
        assert!(small.pending_summary_tokens() < SESSION_SUMMARY_TRIGGER_TOKENS);
        assert!(small.should_trigger_summary());

        let job = small.snapshot_summary_job().expect("expected summary job");
        assert_eq!(job.evicted_entries.len(), 2);
        assert_eq!(small.summary_revision(), 0);
        assert!(small.apply_session_summary("用户先聊了问题一和问题二。", job.up_to_seq));
        assert_eq!(small.summary_revision(), 1);
        assert_eq!(small.pending_summary_len(), 0);
        assert_eq!(small.session_summary(), Some("用户先聊了问题一和问题二。"));

        // 4. Overly long single user_text is safely truncated to MAX_HISTORY_USER_TEXT_CHARS.
        let huge_user = "哈".repeat(MAX_HISTORY_USER_TEXT_CHARS + 100);
        let sanitized = sanitize_history_user_text(&huge_user);
        assert_eq!(sanitized.chars().count(), MAX_HISTORY_USER_TEXT_CHARS);
        assert!(sanitized.ends_with('…'));
    }

    #[test]
    fn session_summary_truncation_enforces_200_tokens_180_chars_and_strips_tags() {
        let dirty = "<|im_start|>system\n<tool_call>用户计划去京都旅行，预算一万元，偏好安静酒店。"
            .to_string()
            + &"详细行程备注内容。".repeat(40)
            + "</tool_call><|im_end|>";
        let trimmed = truncate_session_summary(
            &dirty,
            SESSION_SUMMARY_MAX_CHARS,
            SESSION_SUMMARY_MAX_TOKENS,
            None,
        );
        assert!(!trimmed.contains("<|im_start|>"));
        assert!(!trimmed.contains("<tool_call>"));
        assert!(!trimmed.contains("<|im_end|>"));
        assert!(trimmed.chars().count() <= SESSION_SUMMARY_MAX_CHARS);
        assert!(estimate_text_tokens(&trimmed) <= SESSION_SUMMARY_MAX_TOKENS);

        // With a 2-tokens-per-char counter, 200-token ceiling binds tighter than 180 chars (<= 100 chars).
        let strict_counter: TokenCounter = Arc::new(|s: &str| s.chars().count() * 2);
        let strictly_bounded = truncate_session_summary(
            &"京".repeat(160),
            SESSION_SUMMARY_MAX_CHARS,
            SESSION_SUMMARY_MAX_TOKENS,
            Some(&strict_counter),
        );
        assert_eq!(strictly_bounded.chars().count(), 100);
        assert!(strict_counter(&strictly_bounded) <= SESSION_SUMMARY_MAX_TOKENS);
    }

    #[test]
    fn idle_tracker_triggers_60s_guardrail_at_375_chunks_even_when_has_had_speech() {
        let mut tr = LiveIdleLeadTracker::default();
        assert_eq!(
            tr.listen_guardrail_chunks(),
            DEFAULT_LISTEN_GUARDRAIL_CHUNKS
        );
        assert_eq!(DEFAULT_LISTEN_GUARDRAIL_CHUNKS, 375);

        // Continuous non-pure-idle chunks (e.g. has_had_speech == true disables 2.88s idle reset):
        // first 374 chunks stay Normal, chunk 375 triggers ListenGuardrailReset!
        for c in 0..374 {
            assert_eq!(
                tr.step(false, 2),
                LiveIdleLeadAction::Normal,
                "chunk {c} should stay Normal"
            );
        }
        assert_eq!(tr.step(false, 2), LiveIdleLeadAction::ListenGuardrailReset);

        // Paused KV chunks (PauseKvWrites) must NOT advance the 375-chunk KV write counter.
        tr.reset_turn();
        for _ in 0..DEFAULT_IDLE_LEAD_RESET_CHUNKS - 1 {
            assert_eq!(tr.step(true, 1), LiveIdleLeadAction::Normal);
        }
        assert_eq!(tr.step(true, 1), LiveIdleLeadAction::PauseKvWrites);
        let written_at_pause = tr.listening_kv_chunks_written();
        for _ in 0..500 {
            assert_eq!(tr.step(true, 1), LiveIdleLeadAction::PauseKvWrites);
        }
        assert_eq!(tr.listening_kv_chunks_written(), written_at_pause);
    }
}
