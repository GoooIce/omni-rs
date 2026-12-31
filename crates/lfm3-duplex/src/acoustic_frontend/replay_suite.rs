//! One-click zero-GPU, zero-hardware offline acoustic regression suite (`AcousticReplaySuite`)
//! replaying multi-scenario WAV + optional system-media & assistant-playback references through
//! [`AcousticFrontEnd`] (`ADR-0025`).

use std::{
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    error::{DuplexError, Result},
    p1a_stepper::P1aCoreMode,
    protocol::{AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK},
};

use super::{
    AcousticChunkInput, AcousticFrontEnd, AcousticTrace, BargeDisposition, CaptureProfile,
    ListenDisposition, PlaybackRefUpdate, SpeakerGateConfig,
    speaker_gate::{read_wav_mono_16k, read_wav_mono_resampled},
};

/// Single offline replay scenario (either file-backed WAV paths or direct in-memory PCM).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcousticReplayCase {
    pub case_id: String,
    pub profile: CaptureProfile,
    /// Stepper mode under test (`"listening"` or `"speaking"`).
    #[serde(default = "default_replay_mode")]
    pub mode: String,
    /// Relative or absolute 16 kHz (auto-resampled) microphone WAV path.
    #[serde(default)]
    pub mic_wav: Option<PathBuf>,
    /// Optional system-media reference WAV path (ProcessTap playback).
    #[serde(default)]
    pub media_ref_wav: Option<PathBuf>,
    /// Optional assistant 24 kHz TTS reference WAV path (used in `"speaking"` mode).
    #[serde(default)]
    pub assistant_ref_wav: Option<PathBuf>,
    /// Simulated raw `BargeInGateV2` probability when `mode == "speaking"` (default `0.85`).
    #[serde(default = "default_simulated_p_barge")]
    pub simulated_p_barge: f32,
    /// Chunk index (0-based) at which `raw_barge_hit` begins in `"speaking"` mode (default `2`).
    #[serde(default = "default_barge_start_chunk")]
    pub barge_start_chunk: usize,
    /// Optional upper bound on false listening wakes (speech chunks not suppressed as media echo).
    #[serde(default)]
    pub max_listening_wakes: Option<usize>,
    /// Optional upper bound on committed barge-ins (e.g. `Some(0)` for pure echo/video tests).
    #[serde(default)]
    pub max_committed_barge_ins: Option<usize>,
    /// Optional lower bound on committed barge-ins (e.g. `Some(1)` for true user interruption).
    #[serde(default)]
    pub min_committed_barge_ins: Option<usize>,
}

fn default_replay_mode() -> String {
    "speaking".to_string()
}

fn default_simulated_p_barge() -> f32 {
    0.85
}

fn default_barge_start_chunk() -> usize {
    2
}

/// Deterministic summary produced for one replayed [`AcousticReplayCase`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcousticReplayCaseReport {
    pub case_id: String,
    pub profile: CaptureProfile,
    pub total_chunks: usize,
    pub listening_wakes: usize,
    pub listening_media_suppressions: usize,
    pub speaking_echo_suppressions: usize,
    pub soft_duck_starts: usize,
    pub committed_barge_ins: usize,
    pub resumed_playbacks: usize,
    pub passed: bool,
    pub failure_reasons: Vec<String>,
    pub traces: Vec<AcousticTrace>,
}

/// Aggregate report returned by [`AcousticReplaySuite::run_manifest_dir`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcousticReplaySuiteReport {
    pub total_cases: usize,
    pub passed_cases: usize,
    pub all_passed: bool,
    pub cases: Vec<AcousticReplayCaseReport>,
}

#[derive(Clone, Debug, Deserialize)]
struct ReplayManifestFile {
    cases: Vec<AcousticReplayCase>,
}

/// Zero-GPU, zero-hardware offline regression runner over [`AcousticFrontEnd`].
pub struct AcousticReplaySuite;

impl AcousticReplaySuite {
    /// Runs a single [`AcousticReplayCase`], resolving any relative WAV paths against `base_dir`.
    pub fn run_case(
        case: &AcousticReplayCase,
        base_dir: Option<&Path>,
        speaker_gate: SpeakerGateConfig,
    ) -> Result<AcousticReplayCaseReport> {
        let resolve = |p: &Path| -> PathBuf {
            if p.is_absolute() {
                p.to_path_buf()
            } else if let Some(base) = base_dir {
                base.join(p)
            } else {
                p.to_path_buf()
            }
        };

        let mic_path = case.mic_wav.as_ref().ok_or_else(|| {
            DuplexError::Protocol(format!("replay case '{}' missing mic_wav", case.case_id))
        })?;
        let mic_16k = read_wav_mono_16k(&resolve(mic_path))?;
        let media_16k = match case.media_ref_wav.as_ref() {
            Some(p) => Some(read_wav_mono_16k(&resolve(p))?),
            None => None,
        };
        let asst_24k = match case.assistant_ref_wav.as_ref() {
            Some(p) => Some(read_wav_mono_resampled(&resolve(p), AUDIO_OUT_SAMPLE_RATE)?),
            None => None,
        };

        Self::run_pcm_case(
            case,
            &mic_16k,
            media_16k.as_deref(),
            asst_24k.as_deref(),
            speaker_gate,
        )
    }

    /// Runs a single replay case directly over in-memory PCM slices (zero filesystem overhead).
    pub fn run_pcm_case(
        case: &AcousticReplayCase,
        mic_16k: &[f32],
        media_ref_16k: Option<&[f32]>,
        assistant_ref_24k: Option<&[f32]>,
        speaker_gate: SpeakerGateConfig,
    ) -> Result<AcousticReplayCaseReport> {
        let mode = if case.mode.eq_ignore_ascii_case("listening") {
            P1aCoreMode::Listening
        } else {
            P1aCoreMode::Speaking
        };
        let mut fe = AcousticFrontEnd::with_speaker_gate(case.profile, speaker_gate)?;
        let n_chunks = mic_16k.len() / AUDIO_IN_SAMPLES_PER_CHUNK;

        let mut listening_wakes = 0usize;
        let mut listening_media_suppressions = 0usize;
        let mut speaking_echo_suppressions = 0usize;
        let mut soft_duck_starts = 0usize;
        let mut committed_barge_ins = 0usize;
        let mut resumed_playbacks = 0usize;
        let mut traces = Vec::with_capacity(n_chunks);

        for c in 0..n_chunks {
            let start_16k = c * AUDIO_IN_SAMPLES_PER_CHUNK;
            let mic_slice = &mic_16k[start_16k..start_16k + AUDIO_IN_SAMPLES_PER_CHUNK];
            let media_slice = media_ref_16k.and_then(|m| {
                let end = start_16k + AUDIO_IN_SAMPLES_PER_CHUNK;
                (end <= m.len()).then(|| &m[start_16k..end])
            });

            // Feed assistant playback reference ahead of near-end analysis (causal speaker output).
            if mode == P1aCoreMode::Speaking
                && let Some(asst) = assistant_ref_24k
            {
                let start_24k = c * AUDIO_OUT_SAMPLES_PER_CHUNK;
                let end_24k = start_24k + AUDIO_OUT_SAMPLES_PER_CHUNK;
                if end_24k <= asst.len() {
                    fe.commit_playback_reference(PlaybackRefUpdate::PlayedPcm24k(
                        &asst[start_24k..end_24k],
                    ));
                }
            }

            let prepared = fe.prepare_chunk(AcousticChunkInput {
                chunk_index: c as u64,
                mode,
                raw_pcm_16k: mic_slice,
                media_ref_16k: media_slice,
            });

            if mode == P1aCoreMode::Listening {
                match prepared.listen_disposition {
                    ListenDisposition::SuppressMediaEcho { .. } => {
                        listening_media_suppressions += 1;
                    }
                    ListenDisposition::Normal => {
                        if prepared.is_speech {
                            listening_wakes += 1;
                        }
                    }
                }
                traces.push(prepared.to_listening_trace());
            } else {
                let raw_hit = c >= case.barge_start_chunk && prepared.rms_db > -44.0;
                let plan = fe.resolve_barge_in(&prepared, raw_hit, case.simulated_p_barge);
                match plan.disposition {
                    BargeDisposition::Continue => {}
                    BargeDisposition::SuppressedEcho { .. } => {
                        speaking_echo_suppressions += 1;
                    }
                    BargeDisposition::SoftDuckPending { gain, .. } => {
                        if gain.is_some() {
                            soft_duck_starts += 1;
                        }
                    }
                    BargeDisposition::CommitBargeIn { .. } => {
                        committed_barge_ins += 1;
                    }
                    BargeDisposition::ResumePlayback { .. } => {
                        resumed_playbacks += 1;
                    }
                }
                traces.push(plan.trace);
            }
        }

        let mut failure_reasons = Vec::new();
        if let Some(max_w) = case.max_listening_wakes
            && listening_wakes > max_w
        {
            failure_reasons.push(format!(
                "listening_wakes ({listening_wakes}) exceeded max_listening_wakes ({max_w})"
            ));
        }
        if let Some(max_b) = case.max_committed_barge_ins
            && committed_barge_ins > max_b
        {
            failure_reasons.push(format!(
                "committed_barge_ins ({committed_barge_ins}) exceeded max_committed_barge_ins ({max_b})"
            ));
        }
        if let Some(min_b) = case.min_committed_barge_ins
            && committed_barge_ins < min_b
        {
            failure_reasons.push(format!(
                "committed_barge_ins ({committed_barge_ins}) below min_committed_barge_ins ({min_b})"
            ));
        }

        Ok(AcousticReplayCaseReport {
            case_id: case.case_id.clone(),
            profile: case.profile,
            total_chunks: n_chunks,
            listening_wakes,
            listening_media_suppressions,
            speaking_echo_suppressions,
            soft_duck_starts,
            committed_barge_ins,
            resumed_playbacks,
            passed: failure_reasons.is_empty(),
            failure_reasons,
            traces,
        })
    }

    /// Loads `manifest.json` from `dir` and replays every declared case without GPU or hardware.
    pub fn run_manifest_dir(
        dir: &Path,
        speaker_gate: SpeakerGateConfig,
    ) -> Result<AcousticReplaySuiteReport> {
        let manifest_path = dir.join("manifest.json");
        let raw = fs::read_to_string(&manifest_path).map_err(|e| {
            DuplexError::Protocol(format!(
                "read replay manifest {}: {e}",
                manifest_path.display()
            ))
        })?;
        let manifest: ReplayManifestFile = serde_json::from_str(&raw)?;
        let mut cases = Vec::with_capacity(manifest.cases.len());
        let mut passed_cases = 0usize;
        for case in &manifest.cases {
            let report = Self::run_case(case, Some(dir), speaker_gate.clone())?;
            if report.passed {
                passed_cases += 1;
            }
            cases.push(report);
        }
        let total_cases = cases.len();
        Ok(AcousticReplaySuiteReport {
            total_cases,
            passed_cases,
            all_passed: passed_cases == total_cases,
            cases,
        })
    }
}
