//! Deep Module #02: `AcousticFrontEnd` — unified causal acoustic front-end with explicit
//! `CaptureProfile`, dual-reference echo suppression (`DualRefEchoGuard`), and two-stage
//! `Soft-Duck -> Commit/Resume` Burn CPU `flex` `Speaker gate` (`ADR-0025`).
//!
//! Strict domain boundaries:
//! - Zero dialogue text, zero ChatML, zero `TokenCounter`, zero `LiveTextHistory` dependencies.
//! - Explicit 4-profile single source of truth ([`CaptureProfile`]):
//!   1. `OfflineBypass`: zero-copy `Cow::Borrowed`, bit-exact parity with offline `eval-p1a`;
//!   2. `BrowserWebRtcAec`: 30 Hz HPF + speech-only AGC (`<= +14 dB`, `SPEAKING` frozen `<= +8 dB`)
//!      + echo guard `[-34 / -26 / <0.25]` + `-85 dBFS` slow recovery;
//!   3. `NativeVpioHardwareAec`: 30 Hz HPF only (`max_gain_db = 0.0`, eliminates VPIO double
//!      conditioning at construction) + echo guard `[-34 / -26 / <0.25]`;
//!   4. `NativeHalZeroDucking`: PR #164 full 4-point real-device calibration + ProcessTap dual-ref.
//! - Mistake-proof 3-step causal hot path:
//!   1. [`AcousticFrontEnd::prepare_chunk`]
//!   2. [`AcousticFrontEnd::resolve_barge_in`]
//!   3. [`AcousticFrontEnd::commit_playback_reference`]
//! - Gain-must-restore invariant: `UTTERANCE_EOS` / `reset_turn` / `reset_session` always emit
//!   `RestoreUnity` (`0 dB`) whenever Soft-Duck is active, making permanent `-18 dB` lock-in
//!   impossible.

pub mod causal_state;
pub mod conditioner;
pub mod echo_guard;
pub mod replay_suite;
pub mod speaker_gate;

use std::{borrow::Cow, collections::VecDeque};

use serde::{Deserialize, Serialize};

use crate::{
    error::Result,
    macos_vpio::MacOsAecMode,
    p1a_stepper::{BARGE_RING_CAPACITY, P1aCoreMode},
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK},
};

pub use causal_state::{ACOUSTIC_FEAT_DIM_V2, CausalAcousticStateV2};
pub use conditioner::{LiveMicConditioner, LiveMicConditionerConfig};
pub use echo_guard::{
    DualEchoCheckResult, DualRefEchoGuard, ListenDisposition, LiveEchoGuardConfig,
};
pub use replay_suite::{
    AcousticReplayCase, AcousticReplayCaseReport, AcousticReplaySuite, AcousticReplaySuiteReport,
};
pub use speaker_gate::{
    BurnFlexSpeakerEmbedder, DeterministicFixtureEmbedder, MAX_RESUME_RAMP_MS, SPEAKER_FBANK_MELS,
    SPEAKER_GATE_WORKER_THREAD_NAME, SpeakerGateConfig, SpeakerGateSettings,
    SpeakerGateTimeoutPolicy, SpeakerModelTopology, VOICEPRINT_SCHEMA_VERSION, VoiceprintProfile,
    encode_safetensors_f32, extract_log_mel_fbank_80, read_wav_mono_16k, read_wav_mono_resampled,
    sha256_hex, write_wav_mono_i16,
};

use speaker_gate::SpeakerGateWorker;

/// Minimum barge-in replay ring capacity when `Speaker gate` Soft-Duck is enabled (`6` chunks = `960 ms`).
pub const SPEAKER_GATE_BARGE_RING_CAPACITY: usize = 6;

/// Explicit four-profile acoustic capture environment (single source of truth for conditioner
/// and dual-reference echo guard assembly; replaces scattered boolean/config flags).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureProfile {
    /// Offline `eval-p1a` zero-copy passthrough (`Cow::Borrowed`, all conditioning/guards off).
    OfflineBypass,
    /// Browser WebSocket + WebRTC AEC (`serve-p1a`).
    #[default]
    BrowserWebRtcAec,
    /// Native macOS CoreAudio `VoiceProcessingIO` (hardware AEC; 30 Hz HPF-only, zero AGC).
    NativeVpioHardwareAec,
    /// Native macOS dual `HALOutput` (0 dB zero-ducking, PR #164 full calibration + ProcessTap).
    NativeHalZeroDucking,
}

impl CaptureProfile {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OfflineBypass => "offline_bypass",
            Self::BrowserWebRtcAec => "browser_webrtc_aec",
            Self::NativeVpioHardwareAec => "native_vpio_hardware_aec",
            Self::NativeHalZeroDucking => "native_hal_zero_ducking",
        }
    }

    pub const fn from_native_aec_mode(mode: MacOsAecMode) -> Self {
        match mode {
            MacOsAecMode::Vpio => Self::NativeVpioHardwareAec,
            MacOsAecMode::Hal => Self::NativeHalZeroDucking,
        }
    }

    /// Deterministic microphone conditioner configuration derived solely from this profile.
    pub fn conditioner_config(self) -> LiveMicConditionerConfig {
        match self {
            Self::OfflineBypass => LiveMicConditionerConfig::disabled(),
            Self::BrowserWebRtcAec | Self::NativeHalZeroDucking => {
                LiveMicConditionerConfig::default()
            }
            Self::NativeVpioHardwareAec => LiveMicConditionerConfig::hpf_only_vpio(),
        }
    }

    /// Deterministic dual-reference echo guard configuration derived solely from this profile.
    pub fn echo_guard_config(self) -> LiveEchoGuardConfig {
        match self {
            Self::OfflineBypass => LiveEchoGuardConfig::disabled(),
            Self::BrowserWebRtcAec | Self::NativeVpioHardwareAec => LiveEchoGuardConfig::default(),
            Self::NativeHalZeroDucking => LiveEchoGuardConfig::for_hal_no_aec(),
        }
    }
}

/// Playback gain directive sent across transport (`DownlinkPacket::PlaybackGain` /
/// `TransportEgress::PlaybackGain` / `P1aServerMessage::PlaybackGain`) to drive lock-free
/// CoreAudio `AtomicGainRamp` and browser `masterGain.linearRampToValueAtTime`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlaybackGainDirective {
    /// Smoothly duck assistant output during suspect barge-in verification (`-18 dB`, `15..=20 ms`).
    SoftDuck { target_db: f32, ramp_ms: u16 },
    /// Smoothly restore unity gain (`0 dB`) after non-owner / transient noise / timeout (`<= 40 ms`).
    Resume { ramp_ms: u16 },
    /// Restore unity gain (`0 dB`) on `CommitBargeIn`, `UTTERANCE_EOS`, or session/turn reset.
    RestoreUnity,
}

impl PlaybackGainDirective {
    pub fn linear_gain(self) -> f32 {
        match self {
            Self::SoftDuck { target_db, .. } => 10.0_f32.powf(target_db / 20.0).clamp(0.0, 1.0),
            Self::Resume { .. } | Self::RestoreUnity => 1.0,
        }
    }

    pub fn target_db(self) -> f32 {
        match self {
            Self::SoftDuck { target_db, .. } => target_db,
            Self::Resume { .. } | Self::RestoreUnity => 0.0,
        }
    }

    pub fn ramp_ms(self) -> u16 {
        match self {
            Self::SoftDuck { ramp_ms, .. } => ramp_ms,
            Self::Resume { ramp_ms } => ramp_ms.min(MAX_RESUME_RAMP_MS),
            Self::RestoreUnity => 0,
        }
    }
}

/// Per-160 ms input bundle passed to [`AcousticFrontEnd::prepare_chunk`].
#[derive(Clone, Copy, Debug)]
pub struct AcousticChunkInput<'a> {
    pub chunk_index: u64,
    pub mode: P1aCoreMode,
    pub raw_pcm_16k: &'a [f32],
    pub media_ref_16k: Option<&'a [f32]>,
}

/// Causal per-chunk prepared acoustic slice produced by [`AcousticFrontEnd::prepare_chunk`].
#[derive(Clone, Debug)]
pub struct PreparedChunk<'a> {
    pub chunk_index: u64,
    pub profile: CaptureProfile,
    pub pcm_16k: Cow<'a, [f32]>,
    pub a_feat: [f32; ACOUSTIC_FEAT_DIM_V2],
    pub rms_db: f32,
    pub snr_db: f32,
    pub is_speech: bool,
    pub applied_gain_db: f32,
    pub listen_disposition: ListenDisposition,
    pub media_ref_active: bool,
    pub media_corr: f32,
    pub media_resid_rms_db: f32,
}

impl<'a> PreparedChunk<'a> {
    /// Builds an immutable [`AcousticTrace`] for `Listening`-phase telemetry and replay logs.
    pub fn to_listening_trace(&self) -> AcousticTrace {
        let listen_media_suppressed = matches!(
            self.listen_disposition,
            ListenDisposition::SuppressMediaEcho { .. }
        );
        AcousticTrace {
            profile: self.profile,
            rms_db: self.rms_db,
            snr_db: self.snr_db,
            applied_gain_db: self.applied_gain_db,
            is_speech: self.is_speech,
            assistant_ref_active: false,
            media_ref_active: self.media_ref_active,
            echo_corr: 0.0,
            media_corr: self.media_corr,
            echo_resid_rms_db: self.media_resid_rms_db,
            echo_suppressed: false,
            listen_media_suppressed,
            soft_duck_active: false,
            playback_gain_db: 0.0,
            speaker_score: None,
            speaker_decision: None,
        }
    }
}

/// Causal playback reference update fed at the end of every 160 ms chunk.
#[derive(Clone, Copy, Debug)]
pub enum PlaybackRefUpdate<'a> {
    /// Assistant emitted 24 kHz TTS PCM during this chunk (automatically scaled by active Soft-Duck gain).
    PlayedPcm24k(&'a [f32]),
    /// Assistant emitted silence during this chunk.
    Silence { samples_16k: usize },
    /// Assistant playback was flushed (clears ONLY `AssistantTts` ring; preserves `SystemMedia` ring).
    Flushed,
}

/// Two-stage barge-in decision returned by [`AcousticFrontEnd::resolve_barge_in`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BargeDisposition {
    /// Continue assistant playback normally.
    Continue,
    /// Raw gate fired but was suppressed by Defense Line 1 (`DualRefEchoGuard`).
    SuppressedEcho { echo_corr: f32, resid_rms_db: f32 },
    /// Defense Line 2 entered or held `SoftDuck` (-18 dB); DO NOT flush TTS, DO NOT touch KV,
    /// DO NOT increment `turn_epoch`.
    SoftDuckPending {
        ticket_id: u64,
        gain: Option<PlaybackGainDirective>,
        chunks_collected: usize,
    },
    /// Confirmed genuine owner interruption (or transparent passthrough when `Speaker gate` disabled).
    CommitBargeIn {
        replay_chunks: usize,
        gain: Option<PlaybackGainDirective>,
        speaker_score: Option<f32>,
    },
    /// Non-owner / video / transient noise / timeout during Soft-Duck: smoothly restore 0 dB
    /// without mutating KV or incrementing `turn_epoch`.
    ResumePlayback {
        gain: PlaybackGainDirective,
        speaker_score: Option<f32>,
        reason: &'static str,
    },
}

/// Full structured barge-in resolution output + immutable [`AcousticTrace`].
#[derive(Clone, Debug, PartialEq)]
pub struct AcousticBargePlan {
    pub disposition: BargeDisposition,
    pub echo_corr: f32,
    pub echo_resid_rms_db: f32,
    pub echo_suppressed: bool,
    pub media_corr: f32,
    pub speaker_score: Option<f32>,
    pub trace: AcousticTrace,
}

/// Immutable per-chunk acoustic front-end diagnostic trace wired into `FlywheelJsonlProjection`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticTrace {
    pub profile: CaptureProfile,
    pub rms_db: f32,
    pub snr_db: f32,
    pub applied_gain_db: f32,
    pub is_speech: bool,
    pub assistant_ref_active: bool,
    pub media_ref_active: bool,
    pub echo_corr: f32,
    pub media_corr: f32,
    pub echo_resid_rms_db: f32,
    pub echo_suppressed: bool,
    pub listen_media_suppressed: bool,
    pub soft_duck_active: bool,
    pub playback_gain_db: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_decision: Option<String>,
}

impl Default for AcousticTrace {
    fn default() -> Self {
        Self {
            profile: CaptureProfile::OfflineBypass,
            rms_db: -85.0,
            snr_db: 0.0,
            applied_gain_db: 0.0,
            is_speech: false,
            assistant_ref_active: false,
            media_ref_active: false,
            echo_corr: 0.0,
            media_corr: 0.0,
            echo_resid_rms_db: -85.0,
            echo_suppressed: false,
            listen_media_suppressed: false,
            soft_duck_active: false,
            playback_gain_db: 0.0,
            speaker_score: None,
            speaker_decision: None,
        }
    }
}

#[derive(Clone, Debug)]
struct SoftDuckObservation {
    ticket_id: u64,
    buffered_pcm: VecDeque<Vec<f32>>,
    chunks_elapsed: usize,
    quiet_chunks: usize,
    job_submitted: bool,
}

/// Deep Module #02: Unified causal acoustic front-end owned directly by `P1aCoreStepper`.
pub struct AcousticFrontEnd {
    profile: CaptureProfile,
    conditioner: LiveMicConditioner,
    echo_guard: DualRefEchoGuard,
    ac_state: CausalAcousticStateV2,
    speaker_worker: Option<SpeakerGateWorker>,
    soft_duck: Option<SoftDuckObservation>,
    next_ticket_id: u64,
    active_playback_gain_db: f32,
    active_playback_gain_linear: f32,
}

impl AcousticFrontEnd {
    /// Creates an `AcousticFrontEnd` assembled deterministically from `profile` with `Speaker gate`
    /// disabled (transparent zero-latency passthrough, zero extra threads).
    pub fn new(profile: CaptureProfile) -> Self {
        Self {
            profile,
            conditioner: LiveMicConditioner::new(
                AUDIO_IN_SAMPLE_RATE,
                profile.conditioner_config(),
            ),
            echo_guard: DualRefEchoGuard::new(profile.echo_guard_config()),
            ac_state: CausalAcousticStateV2::new(AUDIO_IN_SAMPLE_RATE),
            speaker_worker: None,
            soft_duck: None,
            next_ticket_id: 0,
            active_playback_gain_db: 0.0,
            active_playback_gain_linear: 1.0,
        }
    }

    /// Creates an `AcousticFrontEnd` from `profile` + optional Burn CPU `flex` `Speaker gate`.
    pub fn with_speaker_gate(
        profile: CaptureProfile,
        speaker_gate: SpeakerGateConfig,
    ) -> Result<Self> {
        let mut fe = Self::new(profile);
        if let SpeakerGateConfig::Enabled {
            profile: vp,
            model_path,
            settings,
        } = speaker_gate
        {
            settings.validate()?;
            let embedder = BurnFlexSpeakerEmbedder::load(&model_path)?;
            let worker = SpeakerGateWorker::spawn(Box::new(embedder), vp, settings)?;
            fe.speaker_worker = Some(worker);
        }
        Ok(fe)
    }

    /// Creates an `AcousticFrontEnd` backed by a deterministic zero-weight `SpeakerEmbedder`
    /// test double (used by unit & integration suites to test Soft-Duck without model files).
    pub fn with_fixture_speaker_gate(
        profile: CaptureProfile,
        embedder: DeterministicFixtureEmbedder,
        voiceprint: VoiceprintProfile,
        settings: SpeakerGateSettings,
    ) -> Result<Self> {
        let mut fe = Self::new(profile);
        let worker = SpeakerGateWorker::spawn(Box::new(embedder), voiceprint, settings)?;
        fe.speaker_worker = Some(worker);
        Ok(fe)
    }

    pub fn profile(&self) -> CaptureProfile {
        self.profile
    }

    pub fn conditioner_enabled(&self) -> bool {
        self.conditioner.enabled()
    }

    /// Overrides the microphone conditioner configuration (e.g. CLI `--no-live-mic-conditioner`
    /// backward-compatibility toggle).
    pub fn set_conditioner_config(&mut self, cfg: LiveMicConditionerConfig) {
        self.conditioner = LiveMicConditioner::new(AUDIO_IN_SAMPLE_RATE, cfg);
    }

    pub fn set_echo_guard_config(&mut self, cfg: LiveEchoGuardConfig) {
        self.echo_guard = DualRefEchoGuard::new(cfg);
    }

    pub fn conditioner(&self) -> &LiveMicConditioner {
        &self.conditioner
    }

    pub fn echo_guard(&self) -> &DualRefEchoGuard {
        &self.echo_guard
    }

    pub fn acoustic_state(&self) -> &CausalAcousticStateV2 {
        &self.ac_state
    }

    pub fn acoustic_state_mut(&mut self) -> &mut CausalAcousticStateV2 {
        &mut self.ac_state
    }

    pub fn speaker_gate_enabled(&self) -> bool {
        self.speaker_worker.is_some()
    }

    /// Dynamic barge-in replay ring capacity required by `P1aCoreStepper`:
    /// - `3` chunks (`480 ms`) when `Speaker gate` is disabled;
    /// - `>= 6` chunks (`>= 960 ms`, or `timeout_chunks + 2`) when `Speaker gate` is enabled,
    ///   guaranteeing zero first-word loss across `320–640 ms` Soft-Duck verification + pre-roll.
    pub fn required_barge_ring_capacity(&self) -> usize {
        match self.speaker_worker.as_ref() {
            None => BARGE_RING_CAPACITY,
            Some(worker) => {
                let needed = worker.settings().timeout_chunks.saturating_add(2);
                needed.max(SPEAKER_GATE_BARGE_RING_CAPACITY)
            }
        }
    }

    pub fn is_soft_duck_active(&self) -> bool {
        self.soft_duck.is_some()
    }

    pub fn active_playback_gain_db(&self) -> f32 {
        self.active_playback_gain_db
    }

    pub fn active_playback_gain_linear(&self) -> f32 {
        self.active_playback_gain_linear
    }

    pub fn applied_gain_db(&self) -> f32 {
        self.conditioner.applied_gain_db()
    }

    /// Hot-path step 1: applies capture-profile conditioning, updates `SystemMedia` delay ring,
    /// checks `Listening`-phase pure media echo suppression, and computes 14-dim `CausalAcousticStateV2`.
    pub fn prepare_chunk<'a>(&mut self, input: AcousticChunkInput<'a>) -> PreparedChunk<'a> {
        // 1. Update SystemMedia reference ring (if provided; otherwise advance silence when enabled).
        if self.echo_guard.enabled() {
            if let Some(media) = input.media_ref_16k {
                self.echo_guard.push_media_ref_16k(media);
            } else {
                self.echo_guard
                    .push_media_ref_silence(AUDIO_IN_SAMPLES_PER_CHUNK);
            }
        }

        // 2. Capture-profile microphone conditioning (zero-copy `Cow::Borrowed` for OfflineBypass).
        let allow_positive_agc = input.mode == P1aCoreMode::Listening;
        let pcm_16k = self
            .conditioner
            .process_chunk_cow(input.raw_pcm_16k, allow_positive_agc);
        let applied_gain_db = self.conditioner.applied_gain_db();

        // 3. Listening-phase pure system-media echo suppression (prevents video T1-T9 false wakes).
        let (listen_disposition, media_ref_active, media_corr, media_resid_rms_db) =
            if input.mode == P1aCoreMode::Listening && self.echo_guard.enabled() {
                self.echo_guard.analyze_listening_media_echo(&pcm_16k)
            } else {
                (
                    ListenDisposition::Normal,
                    self.echo_guard.enabled()
                        && self.echo_guard.media_ref_rms_db()
                            > self.echo_guard.config().active_far_end_rms_db,
                    0.0,
                    DualRefEchoGuard::rms_db_slice(&pcm_16k),
                )
            };

        // 4. Advance 14-dim `CausalAcousticStateV2` (without counting suppressed video as user speech).
        let a_feat = match listen_disposition {
            ListenDisposition::SuppressMediaEcho {
                media_resid_rms_db: resid,
                ..
            } => self.ac_state.step_suppressed_media_echo(resid),
            ListenDisposition::Normal => self.ac_state.step(&pcm_16k),
        };

        PreparedChunk {
            chunk_index: input.chunk_index,
            profile: self.profile,
            pcm_16k,
            a_feat,
            rms_db: self.ac_state.prev_rms_db,
            snr_db: self.ac_state.last_snr_db,
            is_speech: self.ac_state.speech_run > 0,
            applied_gain_db,
            listen_disposition,
            media_ref_active,
            media_corr,
            media_resid_rms_db,
        }
    }

    /// Hot-path step 2: evaluates `DualRefEchoGuard` (Defense Line 1) and two-stage
    /// `Soft-Duck -> CommitBargeIn / ResumePlayback` `Speaker gate` (Defense Line 2).
    pub fn resolve_barge_in(
        &mut self,
        prepared: &PreparedChunk<'_>,
        raw_barge_hit: bool,
        p_barge: f32,
    ) -> AcousticBargePlan {
        let echo_chk = self.echo_guard.analyze_near_end_16k(&prepared.pcm_16k);
        let (echo_passed, echo_suppressed) =
            self.echo_guard
                .evaluate_live_barge_in(raw_barge_hit, p_barge, echo_chk);

        // If already in Soft-Duck observation window, drive non-blocking verification state machine.
        if self.soft_duck.is_some() {
            return self.step_soft_duck_observation(prepared, raw_barge_hit, echo_chk);
        }

        if !echo_passed {
            let disposition = if echo_suppressed {
                BargeDisposition::SuppressedEcho {
                    echo_corr: echo_chk.waveform_corr,
                    resid_rms_db: echo_chk.resid_rms_db,
                }
            } else {
                BargeDisposition::Continue
            };
            return self.build_barge_plan(
                prepared,
                echo_chk,
                echo_suppressed,
                disposition,
                None,
                None,
            );
        }

        // Defense Line 1 passed! If Speaker gate is disabled, commit immediately (zero latency).
        let Some(ref worker) = self.speaker_worker else {
            return self.build_barge_plan(
                prepared,
                echo_chk,
                false,
                BargeDisposition::CommitBargeIn {
                    replay_chunks: 0, // caller uses `barge_replay_chunks`
                    gain: None,
                    speaker_score: None,
                },
                None,
                None,
            );
        };

        // Defense Line 2 enabled: enter 160 ms Soft-Duck (-18 dB) without flushing TTS or KV!
        let settings = worker.settings().clone();
        self.next_ticket_id = self.next_ticket_id.saturating_add(1);
        let ticket_id = self.next_ticket_id;
        worker.drain_stale_results();

        let mut buffered_pcm = VecDeque::with_capacity(settings.max_verify_chunks + 1);
        buffered_pcm.push_back(prepared.pcm_16k.to_vec());
        let mut job_submitted = false;
        if settings.min_verify_chunks <= 1 {
            let concat: Vec<f32> = buffered_pcm.iter().flatten().copied().collect();
            job_submitted = worker.try_submit(ticket_id, concat);
        }

        let gain_directive = PlaybackGainDirective::SoftDuck {
            target_db: settings.soft_duck_db,
            ramp_ms: settings.soft_duck_ramp_ms,
        };
        self.active_playback_gain_db = settings.soft_duck_db;
        self.active_playback_gain_linear = gain_directive.linear_gain();
        self.soft_duck = Some(SoftDuckObservation {
            ticket_id,
            buffered_pcm,
            chunks_elapsed: 1,
            quiet_chunks: 0,
            job_submitted,
        });

        self.build_barge_plan(
            prepared,
            echo_chk,
            false,
            BargeDisposition::SoftDuckPending {
                ticket_id,
                gain: Some(gain_directive),
                chunks_collected: 1,
            },
            None,
            Some("soft_duck_start"),
        )
    }

    fn step_soft_duck_observation(
        &mut self,
        prepared: &PreparedChunk<'_>,
        raw_barge_hit: bool,
        echo_chk: DualEchoCheckResult,
    ) -> AcousticBargePlan {
        let Some(worker) = self.speaker_worker.as_ref() else {
            self.clear_soft_duck_state();
            return self.build_barge_plan(
                prepared,
                echo_chk,
                false,
                BargeDisposition::ResumePlayback {
                    gain: PlaybackGainDirective::RestoreUnity,
                    speaker_score: None,
                    reason: "worker_unavailable",
                },
                None,
                Some("resume_worker_unavailable"),
            );
        };
        let settings = worker.settings().clone();
        let obs = self.soft_duck.as_mut().expect("soft_duck checked Some");

        // 1. Poll non-blockingly for matching ticket result first.
        if let Some(res) = worker.try_poll_for_ticket(obs.ticket_id) {
            let buffered_chunks = obs.buffered_pcm.len().saturating_add(1);
            self.clear_soft_duck_state();
            if res.is_owner {
                // Replay all buffered Soft-Duck chunks + 1 pre-roll chunk so zero opening syllables drop.
                let replay_chunks = buffered_chunks.saturating_add(1);
                return self.build_barge_plan(
                    prepared,
                    echo_chk,
                    false,
                    BargeDisposition::CommitBargeIn {
                        replay_chunks,
                        gain: Some(PlaybackGainDirective::RestoreUnity),
                        speaker_score: Some(res.score),
                    },
                    Some(res.score),
                    Some("owner_commit"),
                );
            } else {
                let gain = PlaybackGainDirective::Resume {
                    ramp_ms: settings.resume_ramp_ms,
                };
                return self.build_barge_plan(
                    prepared,
                    echo_chk,
                    true,
                    BargeDisposition::ResumePlayback {
                        gain,
                        speaker_score: Some(res.score),
                        reason: "non_owner_speaker",
                    },
                    Some(res.score),
                    Some("non_owner_resume"),
                );
            }
        }

        // 2. Accumulate current chunk into Soft-Duck observation buffer.
        obs.chunks_elapsed += 1;
        if obs.buffered_pcm.len() < settings.max_verify_chunks {
            obs.buffered_pcm.push_back(prepared.pcm_16k.to_vec());
        }
        let voice_present = raw_barge_hit || prepared.is_speech || prepared.rms_db > -42.0;
        if voice_present {
            obs.quiet_chunks = 0;
        } else {
            obs.quiet_chunks += 1;
        }

        // Abort Soft-Duck early on transient click/cough if no job was submitted yet and 2 quiet chunks arrive.
        if !obs.job_submitted && obs.quiet_chunks >= 2 {
            self.clear_soft_duck_state();
            let gain = PlaybackGainDirective::Resume {
                ramp_ms: settings.resume_ramp_ms,
            };
            return self.build_barge_plan(
                prepared,
                echo_chk,
                true,
                BargeDisposition::ResumePlayback {
                    gain,
                    speaker_score: None,
                    reason: "transient_noise",
                },
                None,
                Some("transient_resume"),
            );
        }

        // 3. Submit concatenated 320–640 ms audio once `min_verify_chunks` collected (non-blocking).
        if !obs.job_submitted && obs.buffered_pcm.len() >= settings.min_verify_chunks {
            let concat: Vec<f32> = obs.buffered_pcm.iter().flatten().copied().collect();
            obs.job_submitted = worker.try_submit(obs.ticket_id, concat);
        }

        // 4. Enforce bounded timeout so Soft-Duck can NEVER hang or lock output at -18 dB.
        if obs.chunks_elapsed >= settings.timeout_chunks {
            let buffered_chunks = obs.buffered_pcm.len();
            self.clear_soft_duck_state();
            return match settings.timeout_policy {
                SpeakerGateTimeoutPolicy::ResumePlayback => {
                    let gain = PlaybackGainDirective::Resume {
                        ramp_ms: settings.resume_ramp_ms,
                    };
                    self.build_barge_plan(
                        prepared,
                        echo_chk,
                        true,
                        BargeDisposition::ResumePlayback {
                            gain,
                            speaker_score: None,
                            reason: "speaker_gate_timeout",
                        },
                        None,
                        Some("timeout_resume"),
                    )
                }
                SpeakerGateTimeoutPolicy::CommitFailOpen => {
                    let replay_chunks = buffered_chunks.saturating_add(1);
                    self.build_barge_plan(
                        prepared,
                        echo_chk,
                        false,
                        BargeDisposition::CommitBargeIn {
                            replay_chunks,
                            gain: Some(PlaybackGainDirective::RestoreUnity),
                            speaker_score: None,
                        },
                        None,
                        Some("timeout_commit_fail_open"),
                    )
                }
            };
        }

        let ticket_id = obs.ticket_id;
        let chunks_collected = obs.buffered_pcm.len();
        self.build_barge_plan(
            prepared,
            echo_chk,
            false,
            BargeDisposition::SoftDuckPending {
                ticket_id,
                gain: None,
                chunks_collected,
            },
            None,
            Some("soft_duck_hold"),
        )
    }

    fn build_barge_plan(
        &self,
        prepared: &PreparedChunk<'_>,
        echo_chk: DualEchoCheckResult,
        echo_suppressed: bool,
        disposition: BargeDisposition,
        speaker_score: Option<f32>,
        speaker_decision: Option<&str>,
    ) -> AcousticBargePlan {
        let trace = AcousticTrace {
            profile: self.profile,
            rms_db: prepared.rms_db,
            snr_db: prepared.snr_db,
            applied_gain_db: prepared.applied_gain_db,
            is_speech: prepared.is_speech,
            assistant_ref_active: echo_chk.assistant_ref_active,
            media_ref_active: echo_chk.media_ref_active,
            echo_corr: echo_chk.waveform_corr,
            media_corr: echo_chk.media_corr,
            echo_resid_rms_db: echo_chk.resid_rms_db,
            echo_suppressed,
            listen_media_suppressed: false,
            soft_duck_active: self.soft_duck.is_some(),
            playback_gain_db: self.active_playback_gain_db,
            speaker_score,
            speaker_decision: speaker_decision.map(ToString::to_string),
        };
        AcousticBargePlan {
            disposition,
            echo_corr: echo_chk.waveform_corr,
            echo_resid_rms_db: echo_chk.resid_rms_db,
            echo_suppressed,
            media_corr: echo_chk.media_corr,
            speaker_score,
            trace,
        }
    }

    fn clear_soft_duck_state(&mut self) {
        self.soft_duck = None;
        self.active_playback_gain_db = 0.0;
        self.active_playback_gain_linear = 1.0;
        self.next_ticket_id = self.next_ticket_id.saturating_add(1);
        if let Some(ref worker) = self.speaker_worker {
            worker.drain_stale_results();
        }
    }

    /// Hot-path step 3: feeds assistant 24 kHz TTS reference (automatically attenuated by
    /// `active_playback_gain_linear` during Soft-Duck!) or flushes ONLY `AssistantTts` ring.
    pub fn commit_playback_reference(&mut self, update: PlaybackRefUpdate<'_>) {
        if !self.echo_guard.enabled() {
            return;
        }
        match update {
            PlaybackRefUpdate::Flushed => {
                // Critical dual-ref invariant: clear assistant TTS ring ONLY, preserve ongoing SystemMedia!
                self.echo_guard.flush_assistant_ref();
            }
            PlaybackRefUpdate::PlayedPcm24k(pcm_24k) => {
                // Critical Soft-Duck acoustic invariant: scale TTS ref by active linear gain `10^(db/20)`.
                self.echo_guard
                    .push_assistant_ref_24k(pcm_24k, self.active_playback_gain_linear);
            }
            PlaybackRefUpdate::Silence { samples_16k } => {
                self.echo_guard.push_assistant_ref_silence(samples_16k);
            }
        }
    }

    /// Gain-must-restore invariant: called when a speaking turn ends naturally (`UTTERANCE_EOS` /
    /// `UTTERANCE_MAXLEN_STOP` / `FILLER_END`) or is cancelled, guaranteeing unity `0 dB` restoration
    /// if `SoftDuck` was active.
    pub fn take_pending_gain_restore_on_turn_end(&mut self) -> Option<PlaybackGainDirective> {
        self.echo_guard.reset_barge_streak();
        if self.soft_duck.is_some() || self.active_playback_gain_db.abs() > 1e-3 {
            self.clear_soft_duck_state();
            Some(PlaybackGainDirective::RestoreUnity)
        } else {
            None
        }
    }

    /// Resets per-turn acoustic & Soft-Duck state; returns `Some(RestoreUnity)` if gain was ducked.
    pub fn reset_turn(&mut self, has_had_speech: bool) -> Option<PlaybackGainDirective> {
        self.ac_state.reset_turn(has_had_speech);
        self.conditioner.reset_turn_keep_noise_floor();
        self.take_pending_gain_restore_on_turn_end()
    }

    /// Resets conditioner speech state while keeping learned noise floor (idle-lead / guardrail).
    pub fn reset_turn_keep_noise_floor(&mut self) {
        self.conditioner.reset_turn_keep_noise_floor();
    }

    /// Resets all acoustic state, dual-ref rings, and Soft-Duck state for a new session;
    /// returns `Some(RestoreUnity)` if gain was ducked (always guarantees unity gain on reset).
    pub fn reset_session(&mut self) -> Option<PlaybackGainDirective> {
        let restore = if self.soft_duck.is_some() || self.active_playback_gain_db.abs() > 1e-3 {
            Some(PlaybackGainDirective::RestoreUnity)
        } else {
            None
        };
        self.clear_soft_duck_state();
        self.conditioner.reset();
        self.echo_guard.reset_all();
        self.ac_state = CausalAcousticStateV2::new(AUDIO_IN_SAMPLE_RATE);
        restore
    }
}
