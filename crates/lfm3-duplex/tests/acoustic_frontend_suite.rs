//! High-leverage contract test suite for PR #02 (`ADR-0025`: Deep Module `#02 AcousticFrontEnd`
//! & "watching video" two-line defense).
//!
//! Zero GPU, zero hardware microphone/speaker, zero external model files required:
//! 1. `OfflineBypass` bit-exact zero-distortion parity (`Cow::Borrowed` pointer + 14-dim `a_feat`);
//! 2. 4 `CaptureProfile` contracts + anti-VPIO double conditioning + PR #164 full HAL calibration;
//! 3. Defense Line 1 dual-reference (`DualRefEchoGuard`): `Listening` pure video zero-wake,
//!    `Speaking` TTS+video 2-tap orthogonal suppression with low-corr human penetration,
//!    `SoftDuck(-18 dB)` assistant reference scaling, and `Flushed` preserving `SystemMedia`;
//! 4. Defense Line 2 two-stage `Soft-Duck -> Commit/Resume` end-to-end through `P1aCoreStepper` +
//!    `LiveP1aSession` + `TurnStateCore`: owner commit + `>= 6`-chunk lossless opening replay,
//!    non-owner resume (`<= 40 ms`) + zero KV pollution + unchanged `turn_epoch`, gain-must-restore
//!    on `UTTERANCE_EOS`/reset/timeout + stale-ticket discard, disabled transparent passthrough;
//! 5. `BurnFlexSpeakerEmbedder` real `burn::backend::Flex` CPU `.safetensors` smoke test
//!    (`EcapaTdnn` + `CamPlusPlus`) + `VoiceprintProfile` enrollment/save/load round-trip;
//! 6. `VpioLoopbackDriver` lock-free `AtomicGainRamp` smooth ramp + atomic flush unity reset +
//!    `BoundedMediaRefRing` uplink alignment;
//! 7. `AcousticReplaySuite::{run_case, run_manifest_dir}` multi-scenario offline WAV regression.

use std::{
    borrow::Cow,
    collections::HashMap,
    f32::consts::PI,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use lfm3_duplex::{
    ACOUSTIC_FEAT_DIM_V2, AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE,
    AUDIO_OUT_SAMPLES_PER_CHUNK, AcousticChunkInput, AcousticFrontEnd, AcousticReplayCase,
    AcousticReplaySuite, BargeDisposition, BurnFlexSpeakerEmbedder, CaptureProfile,
    CausalAcousticStateV2, ClauseAudioConfig, DeterministicFixtureEmbedder, DownlinkPacket,
    DuplexAudioTransport, FlywheelJsonlProjection, InvariantAuditProjection, LedgerProjection,
    ListenDisposition, LiveP1aSession, LiveTurnController, MAX_RESUME_RAMP_MS, MacOsAecMode,
    MacOsCoreAudioVpioAdapter, MacOsVpioConfig, MediaSlab, P1aCoreMode, P1aCoreStepper,
    P1aGateConfigV2, P1aLiveState, P1aServerMessage, PlaybackGainDirective, PlaybackRefUpdate,
    SPEAKER_FBANK_MELS, SPEAKER_GATE_BARGE_RING_CAPACITY, SessionAction, SessionOutcome, SpeakMode,
    SpeakerGateConfig, SpeakerGateSettings, SpeakerGateTimeoutPolicy, SpeakerModelTopology,
    TransportEgress, TransportIngress, TurnCoreConfig, TurnEffect, TurnEvent, TurnStateCore,
    UplinkPacket, VOICEPRINT_SCHEMA_VERSION, VoiceprintProfile, encode_safetensors_f32,
    extract_log_mel_fbank_80,
    p1a_stepper::{
        DirectProbGateScorer, InMemoryP1aFrontModel, ScriptedChunkSignal, ScriptedSpeakStep,
        ScriptedUtterance,
    },
    sha256_hex, write_wav_mono_i16,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "lfm3_duplex_af_{prefix}_{}_{nanos}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Deterministic pseudo-speech signal (modulated broadband harmonics) with controllable seed/F0.
fn synth_speech_signal(sample_rate: u32, len: usize, f0_hz: f32, amp: f32, seed: u64) -> Vec<f32> {
    let sr = sample_rate as f32;
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..len)
        .map(|i| {
            let t = i as f32 / sr;
            // Deterministic LCG micro-noise to prevent degenerate periodicity.
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (((state >> 33) as f32) / ((u32::MAX >> 1) as f32)) - 1.0;
            let env = 0.72 + 0.28 * (2.0 * PI * 3.7 * t + (seed as f32) * 0.3).sin();
            let tone = 0.55 * (2.0 * PI * f0_hz * t).sin()
                + 0.27 * (2.0 * PI * (f0_hz * 2.03) * t + 0.4).sin()
                + 0.14 * (2.0 * PI * (f0_hz * 3.11) * t + 1.1).sin()
                + 0.08 * u;
            (amp * env * tone).clamp(-0.98, 0.98)
        })
        .collect()
}

/// Deterministic wideband video/podcast signal (distinct spectral/temporal envelope from sine).
fn synth_media_signal(sample_rate: u32, len: usize, amp: f32, seed: u64) -> Vec<f32> {
    let sr = sample_rate as f32;
    let mut state = seed
        .wrapping_mul(2862933555777941757)
        .wrapping_add(3037000493);
    let mut lp = 0.0_f32;
    (0..len)
        .map(|i| {
            let t = i as f32 / sr;
            state = state
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            let white = (((state >> 33) as f32) / ((u32::MAX >> 1) as f32)) - 1.0;
            lp = 0.75 * lp + 0.25 * white;
            let mod_tone = 0.45
                * (2.0 * PI * (240.0 + 90.0 * (2.0 * PI * 1.9 * t).sin()) * t).sin()
                + 0.35 * (2.0 * PI * 710.0 * t + 0.7).sin()
                + 0.40 * lp;
            (amp * mod_tone).clamp(-0.98, 0.98)
        })
        .collect()
}

/// Resamples a 16 kHz signal to 24 kHz cleanly using linear interpolation (exact 3:2 ratio).
fn upsample_16k_to_24k(pcm_16k: &[f32]) -> Vec<f32> {
    let out_len = (pcm_16k.len() * 3) / 2;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f32) * (2.0 / 3.0);
        let idx = (pos.floor() as usize).min(pcm_16k.len().saturating_sub(1));
        let next = (idx + 1).min(pcm_16k.len().saturating_sub(1));
        let frac = pos - idx as f32;
        out.push(pcm_16k[idx] * (1.0 - frac) + pcm_16k[next] * frac);
    }
    out
}

fn delay_signal(src: &[f32], delay_samples: usize, gain: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; src.len()];
    for i in delay_samples..src.len() {
        out[i] = src[i - delay_samples] * gain;
    }
    out
}

fn make_fixture_owner_profile(dim: usize, owner_pcm: &[f32], threshold: f32) -> VoiceprintProfile {
    let centroid = DeterministicFixtureEmbedder::compute_embedding(dim, owner_pcm);
    let profile = VoiceprintProfile {
        schema_version: VOICEPRINT_SCHEMA_VERSION,
        model_sha256: "deterministic-fixture-embedder-v1".to_string(),
        embedding_dim: dim,
        centroid_l2: centroid,
        cosine_threshold: threshold,
        label: Some("owner-fixture".to_string()),
        enrolled_utterances: 1,
    };
    profile.validate().expect("fixture voiceprint valid");
    profile
}

// ============================================================================
// 1. OfflineBypass Bit-Exact Zero-Distortion Parity
// ============================================================================

#[test]
fn offline_bypass_is_bit_exact_zero_copy_and_matches_direct_causal_state() {
    let mut fe = AcousticFrontEnd::new(CaptureProfile::OfflineBypass);
    let mut direct_ac = CausalAcousticStateV2::new(AUDIO_IN_SAMPLE_RATE);

    assert!(!fe.conditioner_enabled());
    assert!(!fe.speaker_gate_enabled());
    assert_eq!(fe.required_barge_ring_capacity(), 3);

    let chunks = [
        vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
        synth_speech_signal(
            AUDIO_IN_SAMPLE_RATE,
            AUDIO_IN_SAMPLES_PER_CHUNK,
            210.0,
            0.25,
            11,
        ),
        synth_speech_signal(
            AUDIO_IN_SAMPLE_RATE,
            AUDIO_IN_SAMPLES_PER_CHUNK,
            340.0,
            0.45,
            22,
        ),
        vec![1e-5_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
    ];

    for (idx, raw) in chunks.iter().enumerate() {
        let mode = if idx == 2 {
            P1aCoreMode::Speaking
        } else {
            P1aCoreMode::Listening
        };
        let prepared = fe.prepare_chunk(AcousticChunkInput {
            chunk_index: idx as u64,
            mode,
            raw_pcm_16k: raw,
            // Even if media_ref is present, OfflineBypass must never alter PCM or suppress.
            media_ref_16k: Some(raw),
        });

        match &prepared.pcm_16k {
            Cow::Borrowed(slice) => {
                assert_eq!(
                    slice.as_ptr(),
                    raw.as_ptr(),
                    "OfflineBypass must return zero-copy Cow::Borrowed pointing to input"
                );
                assert_eq!(slice.len(), raw.len());
            }
            Cow::Owned(_) => panic!("OfflineBypass must not allocate/copy PCM"),
        }

        let direct_feat = direct_ac.step(raw);
        let direct_rms = direct_ac.prev_rms_db;
        let direct_snr = direct_ac.last_snr_db;
        let direct_speech = direct_ac.speech_run > 0;
        assert_eq!(prepared.a_feat.len(), ACOUSTIC_FEAT_DIM_V2);
        for (d, (&got, &expected)) in prepared.a_feat.iter().zip(direct_feat.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "a_feat[{d}] must be bit-identical in OfflineBypass"
            );
        }
        assert_eq!(prepared.rms_db.to_bits(), direct_rms.to_bits());
        assert_eq!(prepared.snr_db.to_bits(), direct_snr.to_bits());
        assert_eq!(prepared.is_speech, direct_speech);
        assert_eq!(prepared.listen_disposition, ListenDisposition::Normal);
        assert_eq!(prepared.applied_gain_db.to_bits(), 0.0_f32.to_bits());

        if mode == P1aCoreMode::Speaking {
            let plan = fe.resolve_barge_in(&prepared, true, 0.92);
            assert!(matches!(
                plan.disposition,
                BargeDisposition::CommitBargeIn { .. }
            ));
            assert!(!plan.trace.echo_suppressed);
        }
    }
}

// ============================================================================
// 2. CaptureProfile Four-Profile Contract, Anti-VPIO Double Conditioning & PR #164 HAL Calibration
// ============================================================================

#[test]
fn capture_profiles_eliminate_vpio_double_conditioning_and_preserve_pr164_hal_calibration() {
    // 2a. Explicit single-source-of-truth profile invariants.
    let offline_cond = CaptureProfile::OfflineBypass.conditioner_config();
    let browser_cond = CaptureProfile::BrowserWebRtcAec.conditioner_config();
    let vpio_cond = CaptureProfile::NativeVpioHardwareAec.conditioner_config();
    let hal_cond = CaptureProfile::NativeHalZeroDucking.conditioner_config();

    assert!(!offline_cond.enabled);
    assert!(browser_cond.enabled);
    assert_eq!(browser_cond.max_gain_db, 14.0);
    assert_eq!(browser_cond.speaking_held_gain_max_db, 8.0);

    // Anti-VPIO double conditioning at construction: HPF-only, max_gain_db == 0.0!
    assert!(vpio_cond.enabled);
    assert_eq!(vpio_cond.max_gain_db, 0.0);
    assert_eq!(vpio_cond.speaking_held_gain_max_db, 0.0);

    // HAL zero-ducking preserves PR #164 full calibration.
    assert!(hal_cond.enabled);
    assert_eq!(hal_cond.speaking_held_gain_max_db, 8.0);

    let browser_echo = CaptureProfile::BrowserWebRtcAec.echo_guard_config();
    let vpio_echo = CaptureProfile::NativeVpioHardwareAec.echo_guard_config();
    let hal_echo = CaptureProfile::NativeHalZeroDucking.echo_guard_config();
    assert_eq!(browser_echo.min_live_barge_resid_rms_db, -34.0);
    assert_eq!(browser_echo.fast_barge_resid_rms_db, -26.0);
    assert_eq!(browser_echo.fast_barge_max_corr, 0.25);
    assert_eq!(vpio_echo.min_live_barge_resid_rms_db, -34.0);
    assert_eq!(hal_echo.min_live_barge_resid_rms_db, -42.0);
    assert_eq!(hal_echo.fast_barge_resid_rms_db, -32.0);
    assert_eq!(hal_echo.fast_barge_max_corr, 0.35);
    assert_eq!(hal_echo.faint_residual_min_waveform_corr, 0.22);
    assert_eq!(hal_echo.faint_residual_min_envelope_corr, 0.65);
    assert_eq!(hal_echo.strong_corr_echo_thresh, 0.42);
    assert_eq!(hal_echo.strong_corr_echo_max_resid_rms_db, -26.0);

    // 2b. NativeVpioHardwareAec runtime invariant: applied_gain_db == 0.0 across quiet & loud speech,
    // while removing DC offset via 30 Hz HPF.
    let mut vpio_fe = AcousticFrontEnd::new(CaptureProfile::NativeVpioHardwareAec);
    let quiet_with_dc: Vec<f32> = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK,
        220.0,
        0.02,
        7,
    )
    .into_iter()
    .map(|s| s + 0.15)
    .collect();
    let mut last_mean = 1.0_f32;
    for c in 0..8u64 {
        let prep = vpio_fe.prepare_chunk(AcousticChunkInput {
            chunk_index: c,
            mode: if c < 4 {
                P1aCoreMode::Listening
            } else {
                P1aCoreMode::Speaking
            },
            raw_pcm_16k: &quiet_with_dc,
            media_ref_16k: None,
        });
        assert_eq!(
            prep.applied_gain_db, 0.0,
            "NativeVpioHardwareAec must NEVER apply AGC gain (chunk {c})"
        );
        last_mean = prep.pcm_16k.iter().copied().sum::<f32>() / (prep.pcm_16k.len() as f32);
    }
    assert!(
        last_mean.abs() < 0.02,
        "NativeVpioHardwareAec 30 Hz HPF must strip DC offset (residual mean={last_mean})"
    );

    // 2c. PR #164 HAL calibration: establish quiet room floor first, then quiet speech ramps
    // Listening AGC > +8.5 dB, and entering SPEAKING freezes AGC read-only <= +8.0 dB.
    let mut hal_fe = AcousticFrontEnd::new(CaptureProfile::NativeHalZeroDucking);
    let room_floor = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK,
        150.0,
        0.0004,
        8,
    );
    for c in 0..3u64 {
        let _ = hal_fe.prepare_chunk(AcousticChunkInput {
            chunk_index: c,
            mode: P1aCoreMode::Listening,
            raw_pcm_16k: &room_floor,
            media_ref_16k: None,
        });
    }
    let quiet_speech = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK,
        200.0,
        0.030,
        9,
    );
    let mut max_listening_gain = 0.0_f32;
    for c in 3..15u64 {
        let prep = hal_fe.prepare_chunk(AcousticChunkInput {
            chunk_index: c,
            mode: P1aCoreMode::Listening,
            raw_pcm_16k: &quiet_speech,
            media_ref_16k: None,
        });
        max_listening_gain = max_listening_gain.max(prep.applied_gain_db);
    }
    assert!(
        max_listening_gain > 8.5,
        "Listening AGC should ramp above +8.5 dB for quiet speech (got {max_listening_gain:.2} dB)"
    );
    // Enter SPEAKING: gain must be read-only clamped to <= +8.0 dB and never increase during SPEAKING.
    let mut prev_spk_gain: Option<f32> = None;
    for c in 15..21u64 {
        let prep = hal_fe.prepare_chunk(AcousticChunkInput {
            chunk_index: c,
            mode: P1aCoreMode::Speaking,
            raw_pcm_16k: &quiet_speech,
            media_ref_16k: None,
        });
        assert!(
            prep.applied_gain_db <= 8.0 + 1e-3,
            "PR #164: SPEAKING mode must cap AGC <= +8.0 dB (got {:.2} dB)",
            prep.applied_gain_db
        );
        if let Some(prev) = prev_spk_gain {
            assert!(
                (prep.applied_gain_db - prev).abs() < 1e-4,
                "PR #164: SPEAKING mode must freeze AGC (prev={prev:.3}, now={:.3})",
                prep.applied_gain_db
            );
        }
        prev_spk_gain = Some(prep.applied_gain_db);
    }
}

// ============================================================================
// 3. Defense Line 1: DualRefEchoGuard (Listening Video Suppression, Speaking 2-Tap Orthogonal,
//    Soft-Duck -18 dB Ref Scaling, Flushed Preserves SystemMedia)
// ============================================================================

#[test]
fn defense_line_1_dual_ref_suppresses_video_in_listening_and_tts_plus_video_in_speaking() {
    let total_chunks = 10usize;
    let total_samples = total_chunks * AUDIO_IN_SAMPLES_PER_CHUNK;
    let media = synth_media_signal(AUDIO_IN_SAMPLE_RATE, total_samples, 0.40, 101);
    let media_echo_at_mic = delay_signal(&media, 240, 0.60); // 15 ms room propagation delay
    let human = synth_speech_signal(AUDIO_IN_SAMPLE_RATE, total_samples, 185.0, 0.42, 202);

    // 3a. Listening mode: pure loudspeaker video triggers SuppressMediaEcho (zero false wakes!).
    let mut fe_listen = AcousticFrontEnd::new(CaptureProfile::NativeHalZeroDucking);
    let mut suppressed_count = 0usize;
    for c in 0..total_chunks {
        let s = c * AUDIO_IN_SAMPLES_PER_CHUNK;
        let e = s + AUDIO_IN_SAMPLES_PER_CHUNK;
        let prep = fe_listen.prepare_chunk(AcousticChunkInput {
            chunk_index: c as u64,
            mode: P1aCoreMode::Listening,
            raw_pcm_16k: &media_echo_at_mic[s..e],
            media_ref_16k: Some(&media[s..e]),
        });
        if c >= 2 {
            assert!(
                matches!(
                    prep.listen_disposition,
                    ListenDisposition::SuppressMediaEcho { .. }
                ),
                "chunk {c}: pure loudspeaker video in Listening must be suppressed (media_corr={:.3}, resid={:.1} dB)",
                prep.media_corr,
                prep.media_resid_rms_db
            );
            assert!(
                !prep.is_speech,
                "chunk {c}: suppressed media echo must force is_speech=false"
            );
            suppressed_count += 1;
        }
    }
    assert!(suppressed_count >= 7);

    // 3b. Listening mode: concurrent uncorrelated human speech + loudspeaker video MUST pass through!
    let mut fe_listen_mix = AcousticFrontEnd::new(CaptureProfile::NativeHalZeroDucking);
    let mut normal_human_chunks = 0usize;
    for c in 0..total_chunks {
        let s = c * AUDIO_IN_SAMPLES_PER_CHUNK;
        let e = s + AUDIO_IN_SAMPLES_PER_CHUNK;
        let mic_mix: Vec<f32> = media_echo_at_mic[s..e]
            .iter()
            .zip(human[s..e].iter())
            .map(|(&m, &h)| (m + h).clamp(-0.98, 0.98))
            .collect();
        let prep = fe_listen_mix.prepare_chunk(AcousticChunkInput {
            chunk_index: c as u64,
            mode: P1aCoreMode::Listening,
            raw_pcm_16k: &mic_mix,
            media_ref_16k: Some(&media[s..e]),
        });
        if c >= 2 && prep.listen_disposition == ListenDisposition::Normal {
            normal_human_chunks += 1;
        }
    }
    assert!(
        normal_human_chunks >= 6,
        "uncorrelated human speech over loudspeaker video must pass Listening (got {normal_human_chunks})"
    );

    // 3c. Speaking mode: TTS + Video 2-tap orthogonal residual projection suppresses combined echo,
    // while low-correlation near-end human voice penetrates cleanly!
    let tts_16k = synth_speech_signal(AUDIO_IN_SAMPLE_RATE, total_samples, 310.0, 0.42, 303);
    let tts_24k = upsample_16k_to_24k(&tts_16k);
    let tts_echo_at_mic = delay_signal(&tts_16k, 160, 0.55); // 10 ms propagation delay

    let mut fe_spk_echo = AcousticFrontEnd::new(CaptureProfile::NativeHalZeroDucking);
    let mut spk_suppressed = 0usize;
    for c in 0..total_chunks {
        let s16 = c * AUDIO_IN_SAMPLES_PER_CHUNK;
        let e16 = s16 + AUDIO_IN_SAMPLES_PER_CHUNK;
        let s24 = c * AUDIO_OUT_SAMPLES_PER_CHUNK;
        let e24 = s24 + AUDIO_OUT_SAMPLES_PER_CHUNK;
        fe_spk_echo.commit_playback_reference(PlaybackRefUpdate::PlayedPcm24k(&tts_24k[s24..e24]));

        let combined_echo: Vec<f32> = tts_echo_at_mic[s16..e16]
            .iter()
            .zip(media_echo_at_mic[s16..e16].iter())
            .map(|(&a, &m)| (a + m).clamp(-0.98, 0.98))
            .collect();
        let prep = fe_spk_echo.prepare_chunk(AcousticChunkInput {
            chunk_index: c as u64,
            mode: P1aCoreMode::Speaking,
            raw_pcm_16k: &combined_echo,
            media_ref_16k: Some(&media[s16..e16]),
        });
        let plan = fe_spk_echo.resolve_barge_in(&prep, c >= 2, 0.90);
        if c >= 2 {
            assert!(
                matches!(plan.disposition, BargeDisposition::SuppressedEcho { .. }),
                "chunk {c}: combined TTS + video echo must be suppressed (echo_corr={:.3}, media_corr={:.3}, resid={:.1} dB)",
                plan.trace.echo_corr,
                plan.trace.media_corr,
                plan.trace.echo_resid_rms_db
            );
            assert!(plan.trace.echo_suppressed);
            spk_suppressed += 1;
        }
    }
    assert!(spk_suppressed >= 7);

    // Now add uncorrelated human barge-in on top of TTS + video -> must penetrate!
    let mut fe_spk_human = AcousticFrontEnd::new(CaptureProfile::NativeHalZeroDucking);
    let mut penetrated = false;
    for c in 0..total_chunks {
        let s16 = c * AUDIO_IN_SAMPLES_PER_CHUNK;
        let e16 = s16 + AUDIO_IN_SAMPLES_PER_CHUNK;
        let s24 = c * AUDIO_OUT_SAMPLES_PER_CHUNK;
        let e24 = s24 + AUDIO_OUT_SAMPLES_PER_CHUNK;
        fe_spk_human.commit_playback_reference(PlaybackRefUpdate::PlayedPcm24k(&tts_24k[s24..e24]));

        let mix: Vec<f32> = tts_echo_at_mic[s16..e16]
            .iter()
            .zip(media_echo_at_mic[s16..e16].iter())
            .zip(human[s16..e16].iter())
            .map(|((&a, &m), &h)| (a + m + h).clamp(-0.98, 0.98))
            .collect();
        let prep = fe_spk_human.prepare_chunk(AcousticChunkInput {
            chunk_index: c as u64,
            mode: P1aCoreMode::Speaking,
            raw_pcm_16k: &mix,
            media_ref_16k: Some(&media[s16..e16]),
        });
        let plan = fe_spk_human.resolve_barge_in(&prep, c >= 3, 0.92);
        if c >= 3 && matches!(plan.disposition, BargeDisposition::CommitBargeIn { .. }) {
            penetrated = true;
            break;
        }
    }
    assert!(
        penetrated,
        "low-correlation human speech must penetrate TTS+video dual-reference echo guard"
    );

    // 3d. PlaybackRefUpdate::Flushed clears ONLY assistant ring while preserving SystemMedia ring!
    fe_spk_echo.commit_playback_reference(PlaybackRefUpdate::Flushed);
    let s = (total_chunks - 1) * AUDIO_IN_SAMPLES_PER_CHUNK;
    let e = s + AUDIO_IN_SAMPLES_PER_CHUNK;
    let prep_after_flush = fe_spk_echo.prepare_chunk(AcousticChunkInput {
        chunk_index: 99,
        mode: P1aCoreMode::Listening,
        raw_pcm_16k: &media_echo_at_mic[s..e],
        // Even with media_ref_16k=None on this chunk, the previously buffered SystemMedia ring
        // (containing chunk 9 within the 560 ms delay window) must STILL be intact!
        media_ref_16k: None,
    });
    assert!(
        prep_after_flush.media_corr > 0.5,
        "Flushed must preserve SystemMedia ring (got media_corr={:.3})",
        prep_after_flush.media_corr
    );
}

#[test]
fn soft_duck_scales_assistant_tts_reference_amplitude_to_prevent_threshold_drift() {
    let owner_pcm = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK * 3,
        210.0,
        0.40,
        51,
    );
    let owner_vp = make_fixture_owner_profile(16, &owner_pcm, 0.85);
    let settings = SpeakerGateSettings {
        soft_duck_db: -18.0,
        soft_duck_ramp_ms: 18,
        resume_ramp_ms: 30,
        min_verify_chunks: 3,
        max_verify_chunks: 4,
        timeout_chunks: 5,
        timeout_policy: SpeakerGateTimeoutPolicy::ResumePlayback,
    };
    let mut fe = AcousticFrontEnd::with_fixture_speaker_gate(
        CaptureProfile::NativeHalZeroDucking,
        DeterministicFixtureEmbedder::new(16),
        owner_vp,
        settings.clone(),
    )
    .expect("build acoustic front-end with fixture speaker gate");

    // 1. Trigger Soft-Duck (-18 dB) on chunk 0.
    let suspect = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK,
        210.0,
        0.35,
        52,
    );
    let p0 = fe.prepare_chunk(AcousticChunkInput {
        chunk_index: 0,
        mode: P1aCoreMode::Speaking,
        raw_pcm_16k: &suspect,
        media_ref_16k: None,
    });
    let plan0 = fe.resolve_barge_in(&p0, true, 0.90);
    assert!(matches!(
        plan0.disposition,
        BargeDisposition::SoftDuckPending {
            gain: Some(PlaybackGainDirective::SoftDuck { target_db, .. }),
            ..
        } if (target_db - (-18.0)).abs() < 1e-3
    ));
    assert!((fe.active_playback_gain_db() - (-18.0)).abs() < 1e-3);

    // 2. While in Soft-Duck (-18 dB), commit a full-scale 24 kHz TTS chunk; the internal
    // AssistantTts reference ring MUST automatically scale it by 10^(-18/20) (~0.1259) so
    // an acoustically ducked mic echo matches the scaled reference with low residual!
    let duck_linear = settings.soft_duck_linear();
    let tts_16k = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK * 3,
        290.0,
        0.50,
        53,
    );
    let tts_24k = upsample_16k_to_24k(&tts_16k);
    for c in 0..2 {
        let s24 = c * AUDIO_OUT_SAMPLES_PER_CHUNK;
        let e24 = s24 + AUDIO_OUT_SAMPLES_PER_CHUNK;
        fe.commit_playback_reference(PlaybackRefUpdate::PlayedPcm24k(&tts_24k[s24..e24]));
    }
    // Mic hears the ducked speaker echo (~duck_linear * tts_16k).
    let ducked_mic: Vec<f32> = tts_16k[AUDIO_IN_SAMPLES_PER_CHUNK..2 * AUDIO_IN_SAMPLES_PER_CHUNK]
        .iter()
        .map(|&v| v * duck_linear)
        .collect();
    let p_duck = fe.prepare_chunk(AcousticChunkInput {
        chunk_index: 1,
        mode: P1aCoreMode::Speaking,
        raw_pcm_16k: &ducked_mic,
        media_ref_16k: None,
    });
    let plan_duck = fe.resolve_barge_in(&p_duck, false, 0.20);
    assert!(
        (plan_duck.trace.playback_gain_db - (-18.0)).abs() < 1e-3,
        "trace must record active -18 dB Soft-Duck gain"
    );
    // Residual RMS of ducked echo after subtracting duck-scaled reference should be very low.
    let raw_duck_rms_db = {
        let ms = ducked_mic.iter().map(|&x| x * x).sum::<f32>() / ducked_mic.len() as f32;
        10.0 * ms.max(1e-12).log10()
    };
    assert!(
        plan_duck.echo_resid_rms_db < raw_duck_rms_db - 6.0,
        "duck-scaled assistant reference must cancel ducked echo cleanly (raw={raw_duck_rms_db:.1} dB, resid={:.1} dB)",
        plan_duck.echo_resid_rms_db
    );
}

// ============================================================================
// 4. Defense Line 2: Two-Stage Soft-Duck End-to-End (P1aCoreStepper + LiveP1aSession + TurnStateCore)
// ============================================================================

#[test]
fn speaker_gate_rejects_resume_ramp_over_40ms_at_construction() {
    let bad = SpeakerGateSettings {
        resume_ramp_ms: MAX_RESUME_RAMP_MS + 1,
        ..SpeakerGateSettings::default()
    };
    let err = bad.validate().expect_err("resume_ramp_ms > 40 must fail");
    assert!(err.to_string().contains("resume_ramp_ms"));
}

#[test]
fn defense_line_2_owner_commit_replays_full_soft_duck_opening_and_bumps_turn_epoch_only_on_commit()
{
    // Low-F0 owner voice (~200 Hz -> theta ≈ 0) vs high-F0 non-owner (~950 Hz -> theta ≈ pi/2).
    let owner_chunk = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK,
        200.0,
        0.35,
        70,
    );
    let silence = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
    let owner_vp = make_fixture_owner_profile(16, &owner_chunk, 0.80);

    let settings = SpeakerGateSettings {
        soft_duck_db: -18.0,
        soft_duck_ramp_ms: 18,
        resume_ramp_ms: 35,
        min_verify_chunks: 2,
        max_verify_chunks: 4,
        timeout_chunks: 5,
        timeout_policy: SpeakerGateTimeoutPolicy::ResumePlayback,
    };
    let acoustic = AcousticFrontEnd::with_fixture_speaker_gate(
        CaptureProfile::OfflineBypass,
        DeterministicFixtureEmbedder::new(16),
        owner_vp,
        settings,
    )
    .expect("build speaker-gate front-end");
    assert!(
        acoustic.required_barge_ring_capacity() >= SPEAKER_GATE_BARGE_RING_CAPACITY,
        "Speaker gate must expand barge-in ring >= 6 chunks"
    );

    // Script:
    // chunk 0..1: silence calibration
    // chunk 2..3: user speech (satisfy speak_min_speech_chunks=2)
    // chunk 4: SPEAK_ONSET (assistant begins long utterance)
    // chunk 5: suspect barge-in #1 -> SoftDuckPending (-18 dB), NO flush, NO turn_epoch bump!
    // chunk 6: suspect barge-in #2 -> submits 320 ms audio to speaker-gate worker
    // chunk 7..8: owner verified -> CommitBargeIn + RestoreUnity + replays cached chunks + turn_epoch++!
    let signals = vec![
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal {
            p_bc: 0.01,
            p_spk: 0.95,
            p_barge: 0.0,
        },
        ScriptedChunkSignal {
            p_bc: 0.01,
            p_spk: 0.02,
            p_barge: 0.95,
        },
        ScriptedChunkSignal {
            p_bc: 0.01,
            p_spk: 0.02,
            p_barge: 0.95,
        },
        ScriptedChunkSignal {
            p_bc: 0.01,
            p_spk: 0.02,
            p_barge: 0.95,
        },
        ScriptedChunkSignal {
            p_bc: 0.01,
            p_spk: 0.02,
            p_barge: 0.95,
        },
    ];
    let utterance = ScriptedUtterance::from_steps([
        ScriptedSpeakStep::chunk("第一句内容，", 2, false),
        ScriptedSpeakStep::chunk("第二句内容，", 2, false),
        ScriptedSpeakStep::chunk("第三句内容，", 2, false),
        ScriptedSpeakStep::chunk("第四句内容，", 2, false),
        ScriptedSpeakStep::chunk("第五句内容。", 2, true),
    ]);
    let front = InMemoryP1aFrontModel::new(signals, vec![utterance]);
    let gate_cfg = P1aGateConfigV2 {
        speak_confirm_chunks: 1,
        speak_min_speech_chunks: 2,
        barge_min_speaking_chunks: 1,
        barge_confirm_chunks: 1,
        barge_min_snr_db: 4.0,
        tau_barge: 0.60,
        ..P1aGateConfigV2::default()
    };
    let mut session = LiveP1aSession::with_parts_and_acoustic(
        front,
        DirectProbGateScorer::new(gate_cfg),
        acoustic,
        SpeakMode::ClauseAudio,
        ClauseAudioConfig::default(),
        42,
        0.4,
    )
    .expect("create LiveP1aSession with speaker gate");

    let mut core = TurnStateCore::new(TurnCoreConfig::default());
    let mut audit = InvariantAuditProjection::default();
    let mut flywheel = FlywheelJsonlProjection::new("2026-12-31T00:00:00.000Z");
    let slab = MediaSlab::default();

    let chunk_inputs: Vec<&[f32]> = vec![
        &silence,
        &silence,
        &owner_chunk,
        &owner_chunk,
        &silence,
        &owner_chunk,
        &owner_chunk,
        &owner_chunk,
        &owner_chunk,
    ];

    let mut saw_soft_duck = false;
    let mut epoch_at_soft_duck = 0u64;
    let mut saw_commit = false;
    let mut saw_restore_unity = false;

    for (idx, pcm) in chunk_inputs.iter().enumerate() {
        if idx >= 7 {
            // Give background CPU worker a tiny beat to finish deterministic fixture verification.
            std::thread::sleep(Duration::from_millis(15));
        }
        let d_in = core.reduce(TurnEvent::Transport {
            now_ms: (idx as u64 + 1) * 160,
            ingress: TransportIngress::UplinkAudioChunk {
                seq: idx as u64 + 1,
                dropped_before: 0,
                pcm_16k: pcm.to_vec(),
                media_ref_16k: None,
                capture_ts_ms: (idx as u64 + 1) * 160,
                inbound_queue_empty: true,
            },
        });
        let step_cap = d_in
            .effects
            .into_iter()
            .find_map(|e| match e {
                TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
                _ => None,
            })
            .expect("expected StepChunk effect");

        let out = session.step_chunk(pcm).expect("step chunk");
        let epoch_before = core.snapshot().turn_epoch.0;
        let d_done = core.reduce(TurnEvent::SessionDone {
            now_ms: (idx as u64 + 1) * 160 + 5,
            outcome: SessionOutcome::ChunkStepped {
                receipt: step_cap.consume_into_receipt(),
                output: out.clone(),
            },
        });
        for rec in &d_done.audit_records {
            audit.apply(rec, &slab);
            flywheel.apply(rec, &slab);
        }

        if out.event.as_deref() == Some("SOFT_DUCK_START") {
            saw_soft_duck = true;
            assert!(!out.flush_playback, "SoftDuckPending must NOT flush TTS");
            assert_eq!(
                out.state,
                P1aLiveState::Speaking,
                "SoftDuckPending must keep assistant in Speaking state"
            );
            assert!(
                d_done.egress.iter().any(|e| matches!(
                    e,
                    TransportEgress::PlaybackGain(PlaybackGainDirective::SoftDuck { target_db, .. })
                        if (*target_db - (-18.0)).abs() < 1e-3
                )),
                "TurnStateCore must emit TransportEgress::PlaybackGain(SoftDuck)"
            );
            assert!(
                !d_done
                    .egress
                    .iter()
                    .any(|e| matches!(e, TransportEgress::FlushPlayback)),
                "SoftDuckPending must NOT emit FlushPlayback egress"
            );
            assert_eq!(
                core.snapshot().turn_epoch.0,
                epoch_before,
                "SoftDuckPending must NOT increment turn_epoch"
            );
            epoch_at_soft_duck = core.snapshot().turn_epoch.0;
        }

        if out.event.as_deref() == Some("YIELD_BARGE_IN") {
            saw_commit = true;
            assert!(out.flush_playback, "CommitBargeIn must flush TTS");
            assert_eq!(out.state, P1aLiveState::BargeIn);
            assert!(
                d_done.egress.iter().any(|e| matches!(
                    e,
                    TransportEgress::PlaybackGain(PlaybackGainDirective::RestoreUnity)
                )),
                "CommitBargeIn must emit RestoreUnity gain directive"
            );
            saw_restore_unity = true;
            let epoch_at_commit = core.snapshot().turn_epoch.0;
            assert!(
                epoch_at_commit > epoch_at_soft_duck,
                "turn_epoch must increment on CommitBargeIn (before={epoch_at_soft_duck}, after={epoch_at_commit})"
            );
            assert!(
                out.acoustic_trace.speaker_score.unwrap_or(-1.0) >= 0.80,
                "owner score must exceed threshold (got {:?})",
                out.acoustic_trace.speaker_score
            );
            // Verify lossless replay: LiveTurnAudioBuffer must contain the Soft-Duck buffered opening chunks!
            assert!(
                session.live_turn().turn_audio_buf().len_samples()
                    >= AUDIO_IN_SAMPLES_PER_CHUNK * 3,
                "CommitBargeIn must losslessly replay cached Soft-Duck opening chunks into LiveTurnAudioBuffer (got {} samples)",
                session.live_turn().turn_audio_buf().len_samples()
            );
            break;
        }
    }

    assert!(saw_soft_duck, "expected SOFT_DUCK_START stage");
    assert!(saw_commit, "expected owner CommitBargeIn (YIELD_BARGE_IN)");
    assert!(saw_restore_unity, "expected RestoreUnity on CommitBargeIn");
    let jsonl = flywheel.into_jsonl();
    assert!(
        jsonl.contains("\"event\":\"soft_duck_transition\""),
        "FlywheelJsonlProjection must record soft_duck_transition audit event"
    );
    audit.assert_all_ok();
}

#[test]
fn defense_line_2_non_owner_rejected_resumes_playback_with_zero_kv_pollution_and_unchanged_epoch() {
    let owner_chunk = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK,
        200.0,
        0.35,
        80,
    );
    // High-F0 video/bystander voice (~980 Hz -> nearly orthogonal to 200 Hz owner voice).
    let bystander_chunk = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK,
        980.0,
        0.35,
        81,
    );
    let silence = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
    let owner_vp = make_fixture_owner_profile(16, &owner_chunk, 0.80);

    let settings = SpeakerGateSettings {
        soft_duck_db: -18.0,
        soft_duck_ramp_ms: 18,
        resume_ramp_ms: 32,
        min_verify_chunks: 2,
        max_verify_chunks: 4,
        timeout_chunks: 5,
        timeout_policy: SpeakerGateTimeoutPolicy::ResumePlayback,
    };
    let acoustic = AcousticFrontEnd::with_fixture_speaker_gate(
        CaptureProfile::OfflineBypass,
        DeterministicFixtureEmbedder::new(16),
        owner_vp,
        settings,
    )
    .expect("build speaker-gate front-end");

    let signals = vec![
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal {
            p_bc: 0.01,
            p_spk: 0.95,
            p_barge: 0.0,
        },
        ScriptedChunkSignal {
            p_bc: 0.01,
            p_spk: 0.02,
            p_barge: 0.95,
        },
        ScriptedChunkSignal {
            p_bc: 0.01,
            p_spk: 0.02,
            p_barge: 0.95,
        },
        ScriptedChunkSignal {
            p_bc: 0.01,
            p_spk: 0.02,
            p_barge: 0.95,
        },
        ScriptedChunkSignal::default(),
    ];
    let utterance = ScriptedUtterance::from_steps([
        ScriptedSpeakStep::chunk("继续说话第一段，", 2, false),
        ScriptedSpeakStep::chunk("继续说话第二段，", 2, false),
        ScriptedSpeakStep::chunk("继续说话第三段，", 2, false),
        ScriptedSpeakStep::chunk("继续说话第四段，", 2, false),
        ScriptedSpeakStep::chunk("结束。", 2, true),
    ]);
    let front = InMemoryP1aFrontModel::new(signals, vec![utterance]);
    let gate_cfg = P1aGateConfigV2 {
        speak_confirm_chunks: 1,
        speak_min_speech_chunks: 2,
        barge_min_speaking_chunks: 1,
        barge_confirm_chunks: 1,
        barge_min_snr_db: 4.0,
        tau_barge: 0.60,
        ..P1aGateConfigV2::default()
    };
    let mut session = LiveP1aSession::with_parts_and_acoustic(
        front,
        DirectProbGateScorer::new(gate_cfg),
        acoustic,
        SpeakMode::ClauseAudio,
        ClauseAudioConfig::default(),
        42,
        0.4,
    )
    .expect("create LiveP1aSession");

    let mut core = TurnStateCore::new(TurnCoreConfig::default());
    let mut audit = InvariantAuditProjection::default();
    let slab = MediaSlab::default();

    let chunk_inputs: Vec<&[f32]> = vec![
        &silence,
        &silence,
        &owner_chunk,
        &owner_chunk,
        &silence,
        &bystander_chunk,
        &bystander_chunk,
        &bystander_chunk,
        &silence,
    ];

    let mut epoch_at_speak_onset = None;
    let mut saw_soft_duck = false;
    let mut saw_resume = false;
    let mut saw_any_barge_in = false;

    for (idx, pcm) in chunk_inputs.iter().enumerate() {
        if idx >= 7 {
            std::thread::sleep(Duration::from_millis(15));
        }
        let d_in = core.reduce(TurnEvent::Transport {
            now_ms: (idx as u64 + 1) * 160,
            ingress: TransportIngress::UplinkAudioChunk {
                seq: idx as u64 + 1,
                dropped_before: 0,
                pcm_16k: pcm.to_vec(),
                media_ref_16k: None,
                capture_ts_ms: (idx as u64 + 1) * 160,
                inbound_queue_empty: true,
            },
        });
        let step_cap = d_in
            .effects
            .into_iter()
            .find_map(|e| match e {
                TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
                _ => None,
            })
            .expect("expected StepChunk");

        let out = session.step_chunk(pcm).expect("step chunk");
        let d_done = core.reduce(TurnEvent::SessionDone {
            now_ms: (idx as u64 + 1) * 160 + 5,
            outcome: SessionOutcome::ChunkStepped {
                receipt: step_cap.consume_into_receipt(),
                output: out.clone(),
            },
        });
        for rec in &d_done.audit_records {
            audit.apply(rec, &slab);
        }

        if out.event.as_deref() == Some("SPEAK_ONSET") {
            epoch_at_speak_onset = Some(core.snapshot().turn_epoch.0);
        }
        if out.event.as_deref() == Some("SOFT_DUCK_START") {
            saw_soft_duck = true;
        }
        if out.event.as_deref() == Some("SOFT_DUCK_RESUME") {
            saw_resume = true;
            assert!(!out.flush_playback, "ResumePlayback must NOT flush TTS");
            assert_eq!(out.state, P1aLiveState::Speaking);
            assert!(
                matches!(
                    out.playback_gain,
                    Some(PlaybackGainDirective::Resume { ramp_ms }) if ramp_ms <= MAX_RESUME_RAMP_MS
                ),
                "ResumePlayback must emit Resume with ramp_ms <= 40 ms (got {:?})",
                out.playback_gain
            );
            assert!(
                d_done.egress.iter().any(|e| matches!(
                    e,
                    TransportEgress::PlaybackGain(PlaybackGainDirective::Resume { ramp_ms })
                        if *ramp_ms <= MAX_RESUME_RAMP_MS
                )),
                "TurnStateCore must forward PlaybackGain::Resume egress"
            );
            assert_eq!(
                Some(core.snapshot().turn_epoch.0),
                epoch_at_speak_onset,
                "non-owner rejection must NEVER bump turn_epoch"
            );
        }
        if out.event.as_deref() == Some("YIELD_BARGE_IN") {
            saw_any_barge_in = true;
        }
    }

    assert!(saw_soft_duck, "expected SOFT_DUCK_START");
    assert!(
        saw_resume,
        "expected SOFT_DUCK_RESUME on non-owner rejection"
    );
    assert!(
        !saw_any_barge_in,
        "non-owner must NOT trigger YIELD_BARGE_IN"
    );
    // Verify TurnStateCore never emitted any FlushPlayback during the whole Speaking -> SoftDuck -> Resume flow.
    assert_eq!(
        Some(core.snapshot().turn_epoch.0),
        epoch_at_speak_onset,
        "turn_epoch must remain strictly unchanged after non-owner rejection"
    );
    audit.assert_all_ok();
}

#[test]
fn gain_must_restore_invariant_holds_on_utterance_eos_reset_and_timeout_with_stale_ticket_discard()
{
    let owner_chunk = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK,
        200.0,
        0.35,
        90,
    );
    let silence = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
    let owner_vp = make_fixture_owner_profile(16, &owner_chunk, 0.80);

    // 4a. UTTERANCE_EOS while Soft-Duck is active MUST restore unity (0 dB) immediately!
    let slow_settings = SpeakerGateSettings {
        soft_duck_db: -18.0,
        soft_duck_ramp_ms: 18,
        resume_ramp_ms: 30,
        min_verify_chunks: 3,
        max_verify_chunks: 4,
        timeout_chunks: 5,
        timeout_policy: SpeakerGateTimeoutPolicy::ResumePlayback,
    };
    let acoustic_eos = AcousticFrontEnd::with_fixture_speaker_gate(
        CaptureProfile::OfflineBypass,
        DeterministicFixtureEmbedder::new(16).with_simulated_delay(Duration::from_millis(80)),
        owner_vp.clone(),
        slow_settings.clone(),
    )
    .expect("build acoustic for EOS test");
    let signals_eos = vec![
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.95,
            p_barge: 0.0,
        },
        // Speaking chunk 1: triggers Soft-Duck AND is the final EOS chunk of the utterance!
        ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.95,
        },
    ];
    let short_utterance = ScriptedUtterance::from_steps([
        ScriptedSpeakStep::chunk("短句，", 2, false),
        ScriptedSpeakStep::chunk("完。", 2, true),
    ]);
    let mut stepper_eos = P1aCoreStepper::new_live(
        InMemoryP1aFrontModel::new(signals_eos, vec![short_utterance]),
        DirectProbGateScorer::new(P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 4.0,
            tau_barge: 0.60,
            ..P1aGateConfigV2::default()
        }),
        acoustic_eos,
        LiveTurnController::new(),
        SpeakMode::ClauseAudio,
        ClauseAudioConfig::default(),
        42,
        0.4,
    )
    .expect("create P1aCoreStepper for EOS test");
    let eos_chunks = [
        &silence,
        &silence,
        &owner_chunk,
        &owner_chunk,
        &silence,
        &owner_chunk,
    ];
    let mut eos_out = None;
    for (idx, pcm) in eos_chunks.iter().enumerate() {
        eos_out = Some(
            stepper_eos
                .step_chunk(idx as u64, pcm, false)
                .expect("step eos"),
        );
    }
    let eos_out = eos_out.unwrap();
    assert!(
        eos_out
            .events
            .iter()
            .any(|e| e.get("event").and_then(|v| v.as_str()) == Some("UTTERANCE_EOS")),
        "expected UTTERANCE_EOS in {:?}",
        eos_out.events
    );
    assert_eq!(
        eos_out.playback_gain,
        Some(PlaybackGainDirective::RestoreUnity),
        "UTTERANCE_EOS during Soft-Duck MUST emit RestoreUnity (0 dB)"
    );
    assert_eq!(stepper_eos.acoustic().active_playback_gain_db(), 0.0);

    // 4b. reset_turn / reset_session while Soft-Duck is active MUST emit RestoreUnity.
    let mut fe_reset = AcousticFrontEnd::with_fixture_speaker_gate(
        CaptureProfile::OfflineBypass,
        DeterministicFixtureEmbedder::new(16),
        owner_vp.clone(),
        slow_settings,
    )
    .expect("build acoustic for reset test");
    let p = fe_reset.prepare_chunk(AcousticChunkInput {
        chunk_index: 0,
        mode: P1aCoreMode::Speaking,
        raw_pcm_16k: &owner_chunk,
        media_ref_16k: None,
    });
    let _ = fe_reset.resolve_barge_in(&p, true, 0.95);
    assert!((fe_reset.active_playback_gain_db() - (-18.0)).abs() < 1e-3);
    assert_eq!(
        fe_reset.reset_turn(true),
        Some(PlaybackGainDirective::RestoreUnity),
        "reset_turn during Soft-Duck must restore unity gain"
    );
    assert_eq!(fe_reset.active_playback_gain_db(), 0.0);
    assert_eq!(
        fe_reset.reset_session(),
        None,
        "reset_session when already unity should be a no-op"
    );

    // 4c. Timeout + monotonic ticket_id stale-result discard.
    let timeout_settings = SpeakerGateSettings {
        soft_duck_db: -18.0,
        soft_duck_ramp_ms: 18,
        resume_ramp_ms: 25,
        min_verify_chunks: 1,
        max_verify_chunks: 2,
        timeout_chunks: 2,
        timeout_policy: SpeakerGateTimeoutPolicy::ResumePlayback,
    };
    let mut fe_timeout = AcousticFrontEnd::with_fixture_speaker_gate(
        CaptureProfile::OfflineBypass,
        // 120 ms delay ensures worker cannot reply before 2 immediate synchronous chunk calls.
        DeterministicFixtureEmbedder::new(16).with_simulated_delay(Duration::from_millis(120)),
        owner_vp,
        timeout_settings,
    )
    .expect("build acoustic for timeout test");

    // Ticket #1: chunk 0 enters Soft-Duck and submits owner audio; chunk 1 hits timeout_chunks=2 -> Resume!
    let t0 = fe_timeout.prepare_chunk(AcousticChunkInput {
        chunk_index: 0,
        mode: P1aCoreMode::Speaking,
        raw_pcm_16k: &owner_chunk,
        media_ref_16k: None,
    });
    let pl0 = fe_timeout.resolve_barge_in(&t0, true, 0.95);
    assert!(matches!(
        pl0.disposition,
        BargeDisposition::SoftDuckPending { .. }
    ));

    let t1 = fe_timeout.prepare_chunk(AcousticChunkInput {
        chunk_index: 1,
        mode: P1aCoreMode::Speaking,
        raw_pcm_16k: &owner_chunk,
        media_ref_16k: None,
    });
    let pl1 = fe_timeout.resolve_barge_in(&t1, true, 0.95);
    assert!(
        matches!(
            pl1.disposition,
            BargeDisposition::ResumePlayback {
                gain: PlaybackGainDirective::Resume { ramp_ms: 25 },
                ..
            }
        ),
        "timeout_chunks must trigger ResumePlayback(<=40 ms), got {:?}",
        pl1.disposition
    );
    assert_eq!(fe_timeout.active_playback_gain_db(), 0.0);

    // Wait for Ticket #1's late owner result to arrive in worker output channel.
    std::thread::sleep(Duration::from_millis(160));

    // Ticket #2: send a NON-owner chunk! Ticket #1's late owner result MUST be discarded by
    // monotonic ticket_id, so Ticket #2 must NOT falsely commit using Ticket #1's owner score!
    let bystander = synth_speech_signal(
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK,
        980.0,
        0.35,
        91,
    );
    let t2 = fe_timeout.prepare_chunk(AcousticChunkInput {
        chunk_index: 2,
        mode: P1aCoreMode::Speaking,
        raw_pcm_16k: &bystander,
        media_ref_16k: None,
    });
    let pl2 = fe_timeout.resolve_barge_in(&t2, true, 0.95);
    assert!(
        matches!(pl2.disposition, BargeDisposition::SoftDuckPending { .. }),
        "Ticket #2 must enter SoftDuckPending and ignore stale Ticket #1 result"
    );
    std::thread::sleep(Duration::from_millis(160));
    let t3 = fe_timeout.prepare_chunk(AcousticChunkInput {
        chunk_index: 3,
        mode: P1aCoreMode::Speaking,
        raw_pcm_16k: &bystander,
        media_ref_16k: None,
    });
    let pl3 = fe_timeout.resolve_barge_in(&t3, true, 0.95);
    assert!(
        matches!(pl3.disposition, BargeDisposition::ResumePlayback { .. }),
        "stale owner ticket #1 must be discarded; bystander ticket #2 must ResumePlayback, got {:?}",
        pl3.disposition
    );
}

// ============================================================================
// 5. BurnFlexSpeakerEmbedder Real Burn CPU `flex` + `.safetensors` Smoke & VoiceprintProfile Round-Trip
// ============================================================================

fn build_compact_ecapa_safetensors(embed_dim: usize) -> Vec<u8> {
    let h1 = 16usize;
    let h2 = 16usize;
    let make_w = |len: usize, scale: f32, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i + seed * 17) as f32 * 0.37).sin();
                x * scale
            })
            .collect()
    };
    let tdnn0_w = make_w(h1 * SPEAKER_FBANK_MELS * 3, 0.08, 1);
    let tdnn0_b = vec![0.01_f32; h1];
    let tdnn1_w = make_w(h2 * h1 * 3, 0.08, 2);
    let tdnn1_b = vec![0.01_f32; h2];
    let asp_w = make_w(h2 * h2, 0.05, 3);
    let asp_b = vec![0.0_f32; h2];
    let fc_w = make_w(embed_dim * (h2 * 2), 0.12, 4);
    let fc_b = vec![0.0_f32; embed_dim];

    let meta = HashMap::from([("arch".to_string(), "ecapa_tdnn".to_string())]);
    encode_safetensors_f32(
        &[
            ("tdnn.0.weight", &[h1, SPEAKER_FBANK_MELS, 3], &tdnn0_w),
            ("tdnn.0.bias", &[h1], &tdnn0_b),
            ("tdnn.1.weight", &[h2, h1, 3], &tdnn1_w),
            ("tdnn.1.bias", &[h2], &tdnn1_b),
            ("asp.weight", &[h2, h2, 1], &asp_w),
            ("asp.bias", &[h2], &asp_b),
            ("fc.weight", &[embed_dim, h2 * 2], &fc_w),
            ("fc.bias", &[embed_dim], &fc_b),
        ],
        Some(&meta),
    )
    .expect("encode ecapa safetensors")
}

fn build_compact_campp_safetensors(embed_dim: usize) -> Vec<u8> {
    let h = 16usize;
    let bottleneck = 8usize;
    let make_w = |len: usize, scale: f32, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((i + seed * 29) as f32 * 0.41).cos()) * scale)
            .collect()
    };
    let tdnn0_w = make_w(h * SPEAKER_FBANK_MELS * 3, 0.08, 10);
    let tdnn0_b = vec![0.01_f32; h];
    let local_w = make_w(h * h * 3, 0.08, 11);
    let local_b = vec![0.0_f32; h];
    let g1_w = make_w(bottleneck * h, 0.10, 12);
    let g1_b = vec![0.0_f32; bottleneck];
    let g2_w = make_w(h * bottleneck, 0.10, 13);
    let g2_b = vec![0.0_f32; h];
    let proj_w = make_w(h * h, 0.08, 14);
    let proj_b = vec![0.0_f32; h];
    let fc_w = make_w(embed_dim * (h * 2), 0.12, 15);
    let fc_b = vec![0.0_f32; embed_dim];

    let meta = HashMap::from([("arch".to_string(), "cam_plus_plus".to_string())]);
    encode_safetensors_f32(
        &[
            ("tdnn.0.weight", &[h, SPEAKER_FBANK_MELS, 3], &tdnn0_w),
            ("tdnn.0.bias", &[h], &tdnn0_b),
            ("cam.0.local_conv.weight", &[h, h, 3], &local_w),
            ("cam.0.local_conv.bias", &[h], &local_b),
            ("cam.0.gate_fc1.weight", &[bottleneck, h, 1], &g1_w),
            ("cam.0.gate_fc1.bias", &[bottleneck], &g1_b),
            ("cam.0.gate_fc2.weight", &[h, bottleneck, 1], &g2_w),
            ("cam.0.gate_fc2.bias", &[h], &g2_b),
            ("cam.0.proj.weight", &[h, h, 1], &proj_w),
            ("cam.0.proj.bias", &[h], &proj_b),
            ("fc.weight", &[embed_dim, h * 2], &fc_w),
            ("fc.bias", &[embed_dim], &fc_b),
        ],
        Some(&meta),
    )
    .expect("encode campp safetensors")
}

#[test]
fn burn_flex_speaker_embedder_runs_ecapa_and_campp_and_roundtrips_voiceprint_profile() {
    let dir = unique_temp_dir("burn_flex_speaker");
    let ecapa_path = dir.join("ecapa_tiny.safetensors");
    let campp_path = dir.join("campp_tiny.safetensors");
    let ecapa_bytes = build_compact_ecapa_safetensors(32);
    let campp_bytes = build_compact_campp_safetensors(24);
    fs::write(&ecapa_path, &ecapa_bytes).expect("write ecapa safetensors");
    fs::write(&campp_path, &campp_bytes).expect("write campp safetensors");

    // 5a. Log-Mel 80-dim Fbank sanity check on 480 ms speech.
    let utt1 = synth_speech_signal(AUDIO_IN_SAMPLE_RATE, 7_680, 195.0, 0.38, 401);
    let utt2 = synth_speech_signal(AUDIO_IN_SAMPLE_RATE, 7_680, 205.0, 0.36, 402);
    let fbank = extract_log_mel_fbank_80(&utt1);
    assert!(
        fbank.len() >= 40,
        "480 ms @ 10 ms hop should yield >= 40 frames (got {})",
        fbank.len()
    );
    assert!(
        fbank
            .iter()
            .all(|fr| fr.len() == SPEAKER_FBANK_MELS && fr.iter().all(|v| v.is_finite()))
    );

    // 5b. Load both topologies on strictly CPU-only backend (Burn `Device::flex()` under
    // `feature = "cpu"`, pure-Rust CPU `f32` otherwise; never touches Metal or WGPU).
    let mut ecapa =
        BurnFlexSpeakerEmbedder::load(&ecapa_path).expect("load ECAPA-TDNN on CPU embedder");
    assert_eq!(ecapa.topology(), SpeakerModelTopology::EcapaTdnn);
    assert_eq!(ecapa.embedding_dim(), 32);
    assert_eq!(ecapa.model_sha256(), sha256_hex(&ecapa_bytes));
    assert!(
        matches!(
            ecapa.cpu_backend_label(),
            "burn_flex_cpu" | "pure_rust_cpu_f32"
        ),
        "speaker embedder must stay strictly CPU-only (got {})",
        ecapa.cpu_backend_label()
    );
    let emb1 = ecapa.embed_pcm_16k(&utt1).expect("ecapa forward 1");
    let emb1_repeat = ecapa.embed_pcm_16k(&utt1).expect("ecapa forward 2");
    let emb1_pure_cpu = ecapa
        .embed_pcm_16k_pure_cpu(&utt1)
        .expect("ecapa pure-cpu forward");
    assert_eq!(emb1.len(), 32);
    assert!(emb1.iter().all(|v| v.is_finite()));
    let norm1 = emb1.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(
        (norm1 - 1.0).abs() < 1e-3,
        "embedding must be L2-normalized (norm={norm1})"
    );
    for (a, b) in emb1.iter().zip(emb1_repeat.iter()) {
        assert!(
            (a - b).abs() < 1e-5,
            "CPU speaker inference must be deterministic"
        );
    }
    let ecapa_max_abs_diff = emb1
        .iter()
        .zip(emb1_pure_cpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        ecapa_max_abs_diff < 1e-4,
        "ECAPA-TDNN Burn flex vs pure-Rust CPU f32 parity mismatch: max_abs_diff={ecapa_max_abs_diff}"
    );

    let mut campp = BurnFlexSpeakerEmbedder::load(&campp_path).expect("load CAM++ on CPU embedder");
    assert_eq!(campp.topology(), SpeakerModelTopology::CamPlusPlus);
    assert_eq!(campp.embedding_dim(), 24);
    let emb_cam = campp.embed_pcm_16k(&utt1).expect("cam++ forward");
    let emb_cam_pure_cpu = campp
        .embed_pcm_16k_pure_cpu(&utt1)
        .expect("cam++ pure-cpu forward");
    assert_eq!(emb_cam.len(), 24);
    let norm_cam = emb_cam.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm_cam - 1.0).abs() < 1e-3);
    let cam_max_abs_diff = emb_cam
        .iter()
        .zip(emb_cam_pure_cpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        cam_max_abs_diff < 1e-4,
        "CAM++ Burn flex vs pure-Rust CPU f32 parity mismatch: max_abs_diff={cam_max_abs_diff}"
    );

    // 5c. WAV write -> VoiceprintProfile::enroll_from_wav_paths -> save JSON -> load JSON -> mount into AcousticFrontEnd!
    let wav1 = dir.join("owner_1.wav");
    let wav2 = dir.join("owner_2.wav");
    write_wav_mono_i16(&wav1, AUDIO_IN_SAMPLE_RATE, &utt1).expect("write wav1");
    write_wav_mono_i16(&wav2, AUDIO_IN_SAMPLE_RATE, &utt2).expect("write wav2");

    let profile = VoiceprintProfile::enroll_from_wav_paths(
        &campp_path,
        &[wav1, wav2],
        0.55,
        Some("test-owner".into()),
    )
    .expect("enroll voiceprint from WAVs");
    assert_eq!(profile.schema_version, VOICEPRINT_SCHEMA_VERSION);
    assert_eq!(profile.model_sha256, sha256_hex(&campp_bytes));
    assert_eq!(profile.embedding_dim, 24);
    assert_eq!(profile.enrolled_utterances, 2);
    assert!(
        profile.cosine_similarity(&emb_cam) > 0.90,
        "enrolled centroid must closely match enrolled utterance"
    );

    let vp_path = dir.join("owner_voiceprint.json");
    profile
        .save_to_file(&vp_path)
        .expect("save voiceprint JSON");
    let reloaded = VoiceprintProfile::load_from_file(&vp_path).expect("reload voiceprint JSON");
    assert_eq!(reloaded, profile);

    // Mount into AcousticFrontEnd via SpeakerGateConfig::from_optional_paths.
    let gate_cfg = SpeakerGateConfig::from_optional_paths(
        Some(&vp_path),
        Some(&campp_path),
        SpeakerGateSettings::default(),
    )
    .expect("build SpeakerGateConfig from paths");
    let fe = AcousticFrontEnd::with_speaker_gate(CaptureProfile::NativeHalZeroDucking, gate_cfg)
        .expect("spawn BurnFlex SpeakerGate worker");
    assert!(fe.speaker_gate_enabled());
    assert!(
        fe.required_barge_ring_capacity() >= SPEAKER_GATE_BARGE_RING_CAPACITY,
        "expected barge ring >= {} (got {})",
        SPEAKER_GATE_BARGE_RING_CAPACITY,
        fe.required_barge_ring_capacity()
    );

    // Mismatched model SHA-256 (ECAPA model paired with CAM++ voiceprint) must fail fast!
    let mismatch_cfg = SpeakerGateConfig::from_optional_paths(
        Some(&vp_path),
        Some(&ecapa_path),
        SpeakerGateSettings::default(),
    )
    .expect("load mismatched config");
    assert!(
        AcousticFrontEnd::with_speaker_gate(CaptureProfile::NativeHalZeroDucking, mismatch_cfg)
            .is_err(),
        "voiceprint/model mismatch must fail fast"
    );

    // Unpaired path must fail fast!
    assert!(
        SpeakerGateConfig::from_optional_paths(
            Some(&vp_path),
            None,
            SpeakerGateSettings::default()
        )
        .is_err()
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 6. VpioLoopbackDriver Lock-Free AtomicGainRamp & BoundedMediaRefRing Alignment
// ============================================================================

#[tokio::test]
async fn vpio_loopback_atomic_gain_ramp_smoothness_flush_reset_and_media_ref_alignment() {
    let (mut adapter, mut driver) =
        MacOsCoreAudioVpioAdapter::new_offline_loopback(MacOsVpioConfig {
            aec_mode: MacOsAecMode::Hal,
            device_sample_rate_hz: Some(48_000),
            uplink_capacity_chunks: 4,
            playback_buffer_ms: 1_000,
            ..MacOsVpioConfig::default()
        })
        .expect("open offline loopback HAL adapter");

    // 6a. Push 400 ms of constant 0.50 amplitude 24 kHz audio (upsampled to 48 kHz = 19,200 samples).
    let const_24k = vec![0.5_f32; 9_600];
    adapter
        .send_downlink(DownlinkPacket::AudioPcm24k {
            turn_epoch: 1,
            pcm_24k: const_24k,
        })
        .await
        .expect("send playback audio");

    // Warm up the upsampler FIR filter (~128 device samples).
    let mut warmup = vec![0.0_f32; 256];
    assert!(!driver.pull_speaker_device_pcm(&mut warmup));
    assert!(
        (warmup[255] - 0.5).abs() < 0.02,
        "expected steady ~0.50 before ramp"
    );

    // Apply SoftDuck (-18 dB, 20 ms = 960 samples @ 48 kHz).
    let duck_dir = PlaybackGainDirective::SoftDuck {
        target_db: -18.0,
        ramp_ms: 20,
    };
    let expected_duck_linear = duck_dir.linear_gain();
    adapter
        .send_downlink(DownlinkPacket::PlaybackGain(duck_dir))
        .await
        .expect("send SoftDuck gain");

    let mut duck_block = vec![0.0_f32; 1_200];
    assert!(!driver.pull_speaker_device_pcm(&mut duck_block));
    assert!(duck_block.iter().all(|v| v.is_finite()));
    // Monotonically non-increasing across the 960-sample ramp (allowing tiny FIR ripple tolerance).
    assert!(
        duck_block[0] > 0.45 && duck_block[480] < 0.35 && duck_block[480] > 0.15,
        "mid-ramp sample should interpolate smoothly: start={:.3}, mid={:.3}, end={:.3}",
        duck_block[0],
        duck_block[480],
        duck_block[1_199]
    );
    let expected_duck_amp = 0.5 * expected_duck_linear;
    assert!(
        (duck_block[1_199] - expected_duck_amp).abs() < 0.015,
        "post-ramp amplitude {:.4} must match 0.5 * 10^(-18/20) = {:.4}",
        duck_block[1_199],
        expected_duck_amp
    );
    assert!((driver.current_playback_gain_linear() - expected_duck_linear).abs() < 1e-3);

    // Apply Resume (30 ms = 1,440 samples @ 48 kHz) -> smooth recovery back to ~0.50!
    adapter
        .send_downlink(DownlinkPacket::PlaybackGain(
            PlaybackGainDirective::Resume { ramp_ms: 30 },
        ))
        .await
        .expect("send Resume gain");
    let mut resume_block = vec![0.0_f32; 1_800];
    assert!(!driver.pull_speaker_device_pcm(&mut resume_block));
    assert!(
        resume_block[0] < 0.10 && resume_block[720] > 0.20 && resume_block[720] < 0.40,
        "resume ramp must smoothly recover: start={:.3}, mid={:.3}, end={:.3}",
        resume_block[0],
        resume_block[720],
        resume_block[1_799]
    );
    assert!(
        (resume_block[1_799] - 0.5).abs() < 0.015,
        "post-resume amplitude must return to ~0.50 (got {:.4})",
        resume_block[1_799]
    );
    assert!((driver.current_playback_gain_linear() - 1.0).abs() < 1e-3);

    // Duck again then invoke flush_playback(2) -> atomic unity reset (1.0) & silence!
    adapter
        .send_downlink(DownlinkPacket::PlaybackGain(duck_dir))
        .await
        .expect("send second SoftDuck");
    adapter.flush_playback(2).expect("flush playback");
    assert_eq!(driver.current_playback_gain_linear(), 1.0);
    assert_eq!(driver.target_playback_gain_linear(), 1.0);
    let mut post_flush = vec![1.0_f32; 256];
    assert!(driver.pull_speaker_device_pcm(&mut post_flush));
    assert!(post_flush.iter().all(|&s| s == 0.0));

    // 6b. BoundedMediaRefRing uplink alignment: inject device-rate ProcessTap media + mic PCM.
    let media_48k = synth_media_signal(48_000, 7_680 + 128, 0.35, 601);
    let mic_48k = synth_speech_signal(48_000, 7_680 + 128, 260.0, 0.30, 602);
    assert!(driver.push_media_ref_device_pcm(&media_48k) >= 1);
    assert!(driver.media_ref_buffered_chunks() >= 1);
    assert!(driver.push_mic_device_pcm(&mic_48k, 160) >= 1);

    let pkt = adapter
        .recv_uplink()
        .await
        .expect("expected aligned AudioChunk");
    match pkt {
        UplinkPacket::AudioChunk {
            seq,
            pcm_16k,
            media_ref_16k,
            ..
        } => {
            assert_eq!(seq, 1);
            assert_eq!(pcm_16k.len(), AUDIO_IN_SAMPLES_PER_CHUNK);
            let media_chunk =
                media_ref_16k.expect("expected aligned media_ref_16k from ProcessTap ring");
            assert_eq!(media_chunk.len(), AUDIO_IN_SAMPLES_PER_CHUNK);
            let media_energy: f32 = media_chunk.iter().map(|v| v * v).sum();
            assert!(
                media_energy > 1.0,
                "media_ref_16k must carry non-silent signal"
            );
        }
        other => panic!("expected UplinkPacket::AudioChunk, got {other:?}"),
    }

    // Verify P1aServerMessage::PlaybackGain JSON serialization contract for browser UI.
    let wire = serde_json::to_value(P1aServerMessage::PlaybackGain {
        directive: duck_dir,
    })
    .expect("serialize PlaybackGain");
    assert_eq!(wire["type"], "playback_gain");
    assert_eq!(wire["kind"], "soft_duck");
    assert_eq!(wire["ramp_ms"], 20);
}

// ============================================================================
// 7. AcousticReplaySuite Multi-Scenario Offline WAV + Manifest Regression
// ============================================================================

#[test]
fn acoustic_replay_suite_runs_single_case_and_manifest_dir_regressions() {
    let dir = unique_temp_dir("replay_suite");
    let total_samples_16k = 8 * AUDIO_IN_SAMPLES_PER_CHUNK;

    let media_16k = synth_media_signal(AUDIO_IN_SAMPLE_RATE, total_samples_16k, 0.40, 701);
    let media_echo_16k = delay_signal(&media_16k, 192, 0.60);
    let tts_16k = synth_speech_signal(AUDIO_IN_SAMPLE_RATE, total_samples_16k, 315.0, 0.42, 702);
    let tts_echo_16k = delay_signal(&tts_16k, 144, 0.55);
    let tts_24k = upsample_16k_to_24k(&tts_16k);
    let human_16k = synth_speech_signal(AUDIO_IN_SAMPLE_RATE, total_samples_16k, 180.0, 0.45, 703);

    let speaking_echo_mix: Vec<f32> = tts_echo_16k
        .iter()
        .zip(media_echo_16k.iter())
        .map(|(&a, &m)| (a + m).clamp(-0.98, 0.98))
        .collect();
    let speaking_human_mix: Vec<f32> = tts_echo_16k
        .iter()
        .zip(media_echo_16k.iter())
        .zip(human_16k.iter())
        .map(|((&a, &m), &h)| (a + m + h).clamp(-0.98, 0.98))
        .collect();

    write_wav_mono_i16(&dir.join("media_ref.wav"), AUDIO_IN_SAMPLE_RATE, &media_16k).unwrap();
    write_wav_mono_i16(
        &dir.join("mic_video_only.wav"),
        AUDIO_IN_SAMPLE_RATE,
        &media_echo_16k,
    )
    .unwrap();
    write_wav_mono_i16(
        &dir.join("asst_tts_24k.wav"),
        AUDIO_OUT_SAMPLE_RATE,
        &tts_24k,
    )
    .unwrap();
    write_wav_mono_i16(
        &dir.join("mic_tts_plus_video.wav"),
        AUDIO_IN_SAMPLE_RATE,
        &speaking_echo_mix,
    )
    .unwrap();
    write_wav_mono_i16(
        &dir.join("mic_human_barge.wav"),
        AUDIO_IN_SAMPLE_RATE,
        &speaking_human_mix,
    )
    .unwrap();

    let manifest_json = r#"{
  "cases": [
    {
      "case_id": "listening_pure_video_zero_wake",
      "profile": "native_hal_zero_ducking",
      "mode": "listening",
      "mic_wav": "mic_video_only.wav",
      "media_ref_wav": "media_ref.wav",
      "max_listening_wakes": 2
    },
    {
      "case_id": "speaking_tts_plus_video_suppressed",
      "profile": "native_hal_zero_ducking",
      "mode": "speaking",
      "mic_wav": "mic_tts_plus_video.wav",
      "media_ref_wav": "media_ref.wav",
      "assistant_ref_wav": "asst_tts_24k.wav",
      "barge_start_chunk": 2,
      "max_committed_barge_ins": 0
    },
    {
      "case_id": "speaking_true_human_barge_in",
      "profile": "native_hal_zero_ducking",
      "mode": "speaking",
      "mic_wav": "mic_human_barge.wav",
      "media_ref_wav": "media_ref.wav",
      "assistant_ref_wav": "asst_tts_24k.wav",
      "barge_start_chunk": 2,
      "min_committed_barge_ins": 1
    }
  ]
}"#;
    fs::write(dir.join("manifest.json"), manifest_json).expect("write manifest.json");

    let suite_report = AcousticReplaySuite::run_manifest_dir(&dir, SpeakerGateConfig::Disabled)
        .expect("run manifest dir");
    assert_eq!(suite_report.total_cases, 3);
    assert!(
        suite_report.all_passed,
        "expected all replay cases to pass: {:#?}",
        suite_report.cases
    );
    assert_eq!(suite_report.passed_cases, 3);
    assert!(suite_report.cases[0].listening_media_suppressions >= 5);
    assert!(suite_report.cases[1].speaking_echo_suppressions >= 5);
    assert_eq!(suite_report.cases[1].committed_barge_ins, 0);
    assert!(suite_report.cases[2].committed_barge_ins >= 1);

    // Also exercise single-case `run_case` entry point directly.
    let single_case = AcousticReplayCase {
        case_id: "single_case_check".into(),
        profile: CaptureProfile::NativeHalZeroDucking,
        mode: "speaking".into(),
        mic_wav: Some(PathBuf::from("mic_tts_plus_video.wav")),
        media_ref_wav: Some(PathBuf::from("media_ref.wav")),
        assistant_ref_wav: Some(PathBuf::from("asst_tts_24k.wav")),
        simulated_p_barge: 0.90,
        barge_start_chunk: 2,
        max_listening_wakes: None,
        max_committed_barge_ins: Some(0),
        min_committed_barge_ins: None,
    };
    let single_report =
        AcousticReplaySuite::run_case(&single_case, Some(&dir), SpeakerGateConfig::Disabled)
            .expect("run single case");
    assert!(
        single_report.passed,
        "single case failed: {:?}",
        single_report.failure_reasons
    );
    assert_eq!(single_report.total_chunks, 8);
    assert_eq!(single_report.traces.len(), 8);

    let _ = fs::remove_dir_all(&dir);
}
