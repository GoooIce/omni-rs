//! Offline `eval-p1a` batch episode execution and summary statistics (`ADR-0025 #04`).
//!
//! Physically separated from the real-time `Front model` engine (`p1a_engine.rs`) while
//! driving the exact same `P1aCoreStepper` under `CaptureProfile::OfflineBypass` for
//! bit-identical offline evaluation behavior.

use std::{collections::HashSet, path::Path, sync::atomic::AtomicBool};

use omni_lfm3::{Precision, media_io::decode_wav};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    clause_audio::{ClauseAudioConfig, SpeakMode},
    error::{DuplexError, Result},
    eval_io::{
        ChunkPrediction, EpisodePrediction, EpisodeRecord, LatencyStats, percentile,
        summarize_latencies, write_wav_ieee_f32,
    },
    p1a_engine::{OmniP1aFrontModel, P1aDuplexEngine},
    p1a_stepper::{P1aCoreStepper, P1aFrontModel, P1aGateScorer, P1aTurnTtfa},
    protocol::{
        AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK, CHUNK_MS,
    },
};

/// Complete per-episode telemetry emitted alongside `EpisodePrediction`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct P1aEpisodeOutput {
    pub prediction: EpisodePrediction,
    pub events: Vec<Value>,
    pub turn_ttfas: Vec<P1aTurnTtfa>,
    pub gate_latencies_ms: Vec<f64>,
    pub listen_latencies_ms: Vec<f64>,
    pub speak_latencies_ms: Vec<f64>,
}

/// Aggregated latency & TTFA summary across a P1a evaluation split.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct P1aEvalSummary {
    pub precision: String,
    pub episodes_evaluated: usize,
    pub total_chunks: usize,
    pub overall: LatencyStats,
    pub listen: LatencyStats,
    pub speak: LatencyStats,
    pub gate_step: LatencyStats,
    pub ttfa_mixed_start_ms_mean: Option<f64>,
    pub ttfa_first_audio_ms_mean: Option<f64>,
    pub ttfa_first_audio_ms_p95: Option<f64>,
    pub auto_mixed_start_hits: usize,
    pub auto_mixed_start_total: usize,
    pub meets_realtime_budget: bool,
    pub rtf_overall_mean: f64,
    pub rtf_p95: f64,
}

/// Runs one offline `OfflineBypass` episode over any [`P1aFrontModel`] + [`P1aGateScorer`] pair,
/// decoding interleaved codec frames with `decode_interleaved_span` when `speak_mode == Interleaved`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_p1a_episode_with_front<M, G, F>(
    front: M,
    gates: G,
    speak_mode: SpeakMode,
    clause_audio_cfg: ClauseAudioConfig,
    audio_temperature: f32,
    ep: &EpisodeRecord,
    full_pcm: &[f32],
    wav_out_path: Option<&Path>,
    seed: u64,
    max_chunks: Option<usize>,
    mut decode_interleaved_span: F,
) -> Result<(P1aEpisodeOutput, Option<Vec<f32>>)>
where
    M: P1aFrontModel,
    G: P1aGateScorer,
    F: FnMut(&[Vec<u32>]) -> Result<Vec<f32>>,
{
    let n_chunks = max_chunks
        .map(|limit| limit.min(ep.chunks.len()))
        .unwrap_or(ep.chunks.len());

    let mut stepper = P1aCoreStepper::new(
        front,
        gates,
        speak_mode,
        clause_audio_cfg,
        seed,
        audio_temperature,
    )?;

    let mut pred_chunks: Vec<ChunkPrediction> = Vec::with_capacity(n_chunks);
    let mut spoken_spans: Vec<Vec<Vec<u32>>> = Vec::new();
    let mut clause_pcm_by_chunk: Vec<Option<Vec<f32>>> = vec![None; n_chunks];
    let mut in_spoken_span = false;
    let mut events: Vec<Value> = Vec::new();
    let mut turn_ttfas: Vec<P1aTurnTtfa> = Vec::new();
    let mut gate_latencies_ms: Vec<f64> = Vec::new();
    let mut listen_latencies_ms: Vec<f64> = Vec::new();
    let mut speak_latencies_ms: Vec<f64> = Vec::new();
    let mut total_audio_frames = 0usize;

    for (c_pos, ch) in ep.chunks.iter().take(n_chunks).enumerate() {
        let c_idx = ch.chunk_index;
        let s0 = c_pos * AUDIO_IN_SAMPLES_PER_CHUNK;
        let s1 = s0 + AUDIO_IN_SAMPLES_PER_CHUNK;
        let mut pcm_slice = [0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        if s0 < full_pcm.len() {
            let copy_end = s1.min(full_pcm.len());
            pcm_slice[..(copy_end - s0)].copy_from_slice(&full_pcm[s0..copy_end]);
        }

        let is_last = c_pos + 1 == n_chunks;
        let step = stepper.step_chunk(c_idx, &pcm_slice, is_last)?;

        if let Some(g_ms) = step.gate_latency_ms {
            gate_latencies_ms.push(g_ms);
        }
        if let Some(ttfa) = step.ttfa {
            turn_ttfas.push(ttfa);
        }
        events.extend(step.events);

        if speak_mode == SpeakMode::ClauseAudio {
            total_audio_frames += step.audio_frame_count;
            if !step.is_silent && step.audio_pcm_24k.is_some() {
                clause_pcm_by_chunk[c_pos] = step.audio_pcm_24k;
            }
        } else if !step.is_silent && !step.audio_frames.is_empty() {
            if !in_spoken_span {
                spoken_spans.push(Vec::new());
                in_spoken_span = true;
            }
            if let Some(span) = spoken_spans.last_mut() {
                total_audio_frames += step.audio_frames.len();
                span.extend(step.audio_frames);
            }
        } else {
            in_spoken_span = false;
        }

        if step.is_silent && step.was_listening {
            listen_latencies_ms.push(step.latency_ms);
        } else if !step.is_silent {
            speak_latencies_ms.push(step.latency_ms);
        }

        pred_chunks.push(ChunkPrediction {
            chunk_index: c_idx,
            is_silent: step.is_silent,
            decision_kind: step.decision_kind,
            spoken_text: step.spoken_text,
            background_actions: Vec::new(),
            latency_ms: step.latency_ms,
            decision_logits: None,
            text_token_ids: None,
            text_top1_logits: None,
            post_bg_ce_logits: None,
        });
    }

    // Place spoken spans at exact 160 ms timeline offsets (+ 6 ms barge fade-out).
    let barge_chunks: HashSet<u64> = events
        .iter()
        .filter(|e| e.get("event").and_then(Value::as_str) == Some("YIELD_BARGE_IN"))
        .filter_map(|e| e.get("chunk").and_then(Value::as_u64))
        .collect();

    let mut chunk_runs: Vec<(usize, usize)> = Vec::new();
    let mut cur_run: Option<usize> = None;
    for (i, ch) in pred_chunks.iter().enumerate() {
        if !ch.is_silent && cur_run.is_none() {
            cur_run = Some(i);
        } else if ch.is_silent
            && let Some(r0) = cur_run.take()
        {
            chunk_runs.push((r0, i - 1));
        }
    }
    if let Some(r0) = cur_run {
        chunk_runs.push((r0, n_chunks - 1));
    }

    let total_samples = n_chunks * AUDIO_OUT_SAMPLES_PER_CHUNK;
    let mut full_asst_24k = vec![0.0_f32; total_samples];
    let mut asr_pcm_24k = Vec::new();
    let num_spoken_spans_out;

    if speak_mode == SpeakMode::ClauseAudio {
        num_spoken_spans_out = chunk_runs.len();
        for &(c_start, c_end) in &chunk_runs {
            let mut span_pcm = Vec::new();
            for (c_pos, slot) in clause_pcm_by_chunk
                .iter_mut()
                .enumerate()
                .take(c_end + 1)
                .skip(c_start)
            {
                if let Some(mut pcm_c) = slot.take() {
                    if pcm_c.len() > AUDIO_OUT_SAMPLES_PER_CHUNK {
                        pcm_c.truncate(AUDIO_OUT_SAMPLES_PER_CHUNK);
                    }
                    let end_idx = pred_chunks[c_pos].chunk_index;
                    if c_pos == c_end && barge_chunks.contains(&(end_idx + 1)) && pcm_c.len() >= 144
                    {
                        let n = pcm_c.len();
                        for k in 0..144 {
                            let gain = 1.0 - (k as f32) / 143.0;
                            pcm_c[n - 144 + k] *= gain;
                        }
                    }
                    let s0 = c_pos * AUDIO_OUT_SAMPLES_PER_CHUNK;
                    let s1 = total_samples.min(s0 + pcm_c.len());
                    if s1 > s0 {
                        full_asst_24k[s0..s1].copy_from_slice(&pcm_c[..(s1 - s0)]);
                    }
                    span_pcm.extend_from_slice(&pcm_c);
                }
            }
            if !span_pcm.is_empty() {
                asr_pcm_24k.extend_from_slice(&span_pcm);
                asr_pcm_24k.resize(asr_pcm_24k.len() + AUDIO_OUT_SAMPLES_PER_CHUNK, 0.0);
            }
        }
    } else {
        num_spoken_spans_out = spoken_spans.len();
        for (run_i, &(c_start, c_end)) in chunk_runs.iter().enumerate() {
            let Some(frames) = spoken_spans.get(run_i) else {
                break;
            };
            if frames.is_empty() {
                continue;
            }
            let mut span_pcm = decode_interleaved_span(frames)?;

            let end_idx = pred_chunks[c_end].chunk_index;
            if barge_chunks.contains(&(end_idx + 1)) && span_pcm.len() >= 144 {
                let n = span_pcm.len();
                for k in 0..144 {
                    let gain = 1.0 - (k as f32) / 143.0;
                    span_pcm[n - 144 + k] *= gain;
                }
            }

            let run_max_samples = (c_end - c_start + 1) * AUDIO_OUT_SAMPLES_PER_CHUNK;
            if span_pcm.len() > run_max_samples {
                span_pcm.truncate(run_max_samples);
            }
            let s0 = c_start * AUDIO_OUT_SAMPLES_PER_CHUNK;
            let s1 = total_samples.min(s0 + span_pcm.len());
            if s1 > s0 {
                full_asst_24k[s0..s1].copy_from_slice(&span_pcm[..(s1 - s0)]);
            }

            asr_pcm_24k.extend_from_slice(&span_pcm);
            asr_pcm_24k.resize(asr_pcm_24k.len() + AUDIO_OUT_SAMPLES_PER_CHUNK, 0.0);
        }
    }

    let saved_wav = if let Some(out_wav) = wav_out_path {
        write_wav_ieee_f32(out_wav, &full_asst_24k, AUDIO_OUT_SAMPLE_RATE)?;
        Some(out_wav.display().to_string())
    } else {
        None
    };

    let pred = EpisodePrediction {
        episode_id: ep.episode_id.clone(),
        chunks: pred_chunks,
        num_decoded_audio_frames: total_audio_frames,
        num_spoken_spans: num_spoken_spans_out,
        decoded_audio_wav: saved_wav,
        asr_transcript: None,
    };
    let asr_opt = if asr_pcm_24k.is_empty() {
        None
    } else {
        Some(asr_pcm_24k)
    };

    Ok((
        P1aEpisodeOutput {
            prediction: pred,
            events,
            turn_ttfas,
            gate_latencies_ms,
            listen_latencies_ms,
            speak_latencies_ms,
        },
        asr_opt,
    ))
}

impl P1aDuplexEngine {
    /// Runs true 160 ms step-by-step `P1aContinuous` closed-loop inference on one episode
    /// through the unified `P1aCoreStepper` + `OmniP1aFrontModel` seam (`CaptureProfile::OfflineBypass`,
    /// zero live-session hooks).
    /// Returns `(P1aEpisodeOutput, optional_active_asr_24k_pcm)`.
    pub fn run_episode(
        &self,
        ep: &EpisodeRecord,
        dataset_dir: &Path,
        wav_out_path: Option<&Path>,
        seed: u64,
        max_chunks: Option<usize>,
    ) -> Result<(P1aEpisodeOutput, Option<Vec<f32>>)> {
        let wav_rel = ep.audio_in_wav.as_deref().ok_or_else(|| {
            DuplexError::Audio(format!("episode {} missing audio_in_wav", ep.episode_id))
        })?;
        let wav_bytes = std::fs::read(dataset_dir.join(wav_rel))
            .map_err(|e| DuplexError::Audio(format!("read {wav_rel}: {e}")))?;
        let cancelled = AtomicBool::new(false);
        let full_pcm = decode_wav(&wav_bytes, &cancelled)?;

        let front = OmniP1aFrontModel::new(self, seed);
        run_p1a_episode_with_front(
            front,
            self.gates.as_ref(),
            self.speak_mode,
            self.clause_audio_config(),
            self.gates.config.audio_temperature,
            ep,
            &full_pcm,
            wav_out_path,
            seed,
            max_chunks,
            |frames| Ok(self.model.codec.decode(frames)?),
        )
    }
}

/// Aggregates overall/listen/speak/gate latencies and TTFA across P1a episode outputs.
pub fn summarize_p1a_outputs(outputs: &[P1aEpisodeOutput], precision: Precision) -> P1aEvalSummary {
    let mut all_lat = Vec::new();
    let mut listen_lat = Vec::new();
    let mut speak_lat = Vec::new();
    let mut gate_lat = Vec::new();
    let mut ttfa_mix = Vec::new();
    let mut ttfa_aud = Vec::new();
    let mut auto_mix_hits = 0usize;
    let mut auto_mix_tot = 0usize;

    for out in outputs {
        for ch in &out.prediction.chunks {
            all_lat.push(ch.latency_ms);
        }
        listen_lat.extend_from_slice(&out.listen_latencies_ms);
        speak_lat.extend_from_slice(&out.speak_latencies_ms);
        gate_lat.extend_from_slice(&out.gate_latencies_ms);
        for t in &out.turn_ttfas {
            auto_mix_tot += 1;
            if t.auto_mixed_start {
                auto_mix_hits += 1;
            }
            if let Some(m) = t.ttfa_mixed_start_ms {
                ttfa_mix.push(m);
            }
            if let Some(a) = t.ttfa_first_audio_ms {
                ttfa_aud.push(a);
            }
        }
    }

    let overall = summarize_latencies(&all_lat);
    let listen = summarize_latencies(&listen_lat);
    let speak = summarize_latencies(&speak_lat);
    let gate_step = summarize_latencies(&gate_lat);
    let mean_opt = |v: &[f64]| {
        if v.is_empty() {
            None
        } else {
            Some(((v.iter().sum::<f64>() / v.len() as f64) * 100.0).round() / 100.0)
        }
    };
    let ttfa_p95 = if ttfa_aud.is_empty() {
        None
    } else {
        Some((percentile(&ttfa_aud, 95.0) * 100.0).round() / 100.0)
    };

    P1aEvalSummary {
        precision: format!("{precision:?}").to_lowercase(),
        episodes_evaluated: outputs.len(),
        total_chunks: all_lat.len(),
        meets_realtime_budget: overall.p95_ms <= CHUNK_MS as f64,
        rtf_overall_mean: ((overall.mean_ms / CHUNK_MS as f64) * 10000.0).round() / 10000.0,
        rtf_p95: ((overall.p95_ms / CHUNK_MS as f64) * 10000.0).round() / 10000.0,
        overall,
        listen,
        speak,
        gate_step,
        ttfa_mixed_start_ms_mean: mean_opt(&ttfa_mix),
        ttfa_first_audio_ms_mean: mean_opt(&ttfa_aud),
        ttfa_first_audio_ms_p95: ttfa_p95,
        auto_mixed_start_hits: auto_mix_hits,
        auto_mixed_start_total: auto_mix_tot,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        eval_io::ChunkDecisionKind,
        p1a_gate::P1aGateConfigV2,
        p1a_stepper::{
            DirectProbGateScorer, InMemoryP1aFrontModel, ScriptedChunkSignal, ScriptedSpeakStep,
            ScriptedUtterance,
        },
        protocol::{AUDIO_IN_SAMPLE_RATE, DuplexChunk, InputSlot, OutputSlot},
    };

    fn voiced_16k(amp: f32) -> Vec<f32> {
        (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                amp * (0.60 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.30 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.10 * (2.0 * std::f32::consts::PI * 880.0 * t).sin())
            })
            .collect()
    }

    fn make_episode(id: &str, n_chunks: usize) -> EpisodeRecord {
        EpisodeRecord {
            episode_id: id.to_string(),
            family: "qa_barge_in".to_string(),
            audio_in_wav: None,
            compacted_segments: Vec::new(),
            chunks: (0..n_chunks)
                .map(|idx| {
                    DuplexChunk::new(
                        idx as u64,
                        InputSlot::audio_only([0, 0]),
                        OutputSlot::silent(),
                    )
                })
                .collect(),
        }
    }

    #[test]
    fn offline_bypass_eval_runner_produces_exact_event_sequence_and_summary() {
        let ep = make_episode("ep_offline_parity", 10);
        let sil = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        let spk = voiced_16k(0.22);

        // Chunks: 0..2 silence, 2..4 user speech, 4 SPEAK_ONSET, 5..7 user barges in -> chunk 7 YIELD_BARGE_IN,
        // 8 listening continuation, 9 second turn SPEAK_ONSET -> UTTERANCE_EOS.
        let mut full_pcm = Vec::with_capacity(10 * AUDIO_IN_SAMPLES_PER_CHUNK);
        for c in 0..10 {
            if matches!(c, 2 | 3 | 5 | 6 | 7 | 8) {
                full_pcm.extend_from_slice(&spk);
            } else {
                full_pcm.extend_from_slice(&sil);
            }
        }

        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 3,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 4.0,
            tau_barge: 0.65,
            barge_replay_chunks: 2,
            ..P1aGateConfigV2::default()
        };

        let signals = vec![
            ScriptedChunkSignal::default(), // 0
            ScriptedChunkSignal::default(), // 1
            ScriptedChunkSignal::default(), // 2
            ScriptedChunkSignal::default(), // 3
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.90,
                p_barge: 0.0,
            }, // 4: SPEAK_ONSET
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.20,
            }, // 5: speaking
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.40,
            }, // 6: speaking
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.92,
            }, // 7: YIELD_BARGE_IN
            ScriptedChunkSignal::default(), // 8: listening
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.95,
                p_barge: 0.0,
            }, // 9: second SPEAK_ONSET -> UTTERANCE_EOS
        ];
        let utt1 = ScriptedUtterance::from_steps([
            ScriptedSpeakStep::chunk("第一句，", 2, false),
            ScriptedSpeakStep::chunk("第二句，", 2, false),
            ScriptedSpeakStep::chunk("第三句。", 2, false),
            ScriptedSpeakStep::chunk("被打断尾句。", 2, true),
        ]);
        let utt2 = ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("好的收到。", 2, true)]);

        let front = InMemoryP1aFrontModel::new(signals, [utt1, utt2]);
        let (out, asr_pcm) = run_p1a_episode_with_front(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            0.4,
            &ep,
            &full_pcm,
            None,
            20_261_225,
            None,
            |_frames| Ok(vec![0.1_f32; AUDIO_OUT_SAMPLES_PER_CHUNK]),
        )
        .expect("run offline episode");

        let ev_pairs: Vec<(u64, &str)> = out
            .events
            .iter()
            .filter_map(|e| Some((e.get("chunk")?.as_u64()?, e.get("event")?.as_str()?)))
            .collect();
        assert_eq!(
            ev_pairs,
            vec![
                (4, "SPEAK_ONSET"),
                (7, "YIELD_BARGE_IN"),
                (9, "SPEAK_ONSET"),
                (9, "UTTERANCE_EOS"),
            ],
            "OfflineBypass eval event sequence must remain exact"
        );
        assert_eq!(out.prediction.chunks.len(), 10);
        assert_eq!(out.prediction.num_spoken_spans, 2);
        assert_eq!(out.prediction.num_decoded_audio_frames, 8);
        assert_eq!(
            out.prediction.chunks[4].decision_kind,
            ChunkDecisionKind::SpeechText
        );
        assert_eq!(
            out.prediction.chunks[7].decision_kind,
            ChunkDecisionKind::Silent
        );
        assert_eq!(out.prediction.chunks[9].spoken_text, "好的收到。");
        assert!(asr_pcm.is_some_and(|p| !p.is_empty()));

        let summary = summarize_p1a_outputs(&[out], Precision::F16);
        assert_eq!(summary.precision, "f16");
        assert_eq!(summary.episodes_evaluated, 1);
        assert_eq!(summary.total_chunks, 10);
        assert_eq!(summary.auto_mixed_start_total, 2);
        assert_eq!(summary.auto_mixed_start_hits, 2);
        assert!(summary.ttfa_first_audio_ms_mean.is_some());
    }
}
