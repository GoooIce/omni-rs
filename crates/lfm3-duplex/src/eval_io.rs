//! Neutral evaluation I/O, latency statistics, IEEE float32 WAV export, and post-run
//! stock-model ASR helpers shared by `P1aContinuous` and legacy duplex evaluation paths.
//!
//! Kept free of any dependency on legacy `v6` engine (`crate::engine`) or legacy HTTP demo
//! (`crate::demo`) internals so active `P1aContinuous` modules depend only on neutral primitives.

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::atomic::AtomicBool,
};

use burn::tensor::Device;
use omni_lfm3::{Precision, model::OmniModel};
use omni_r2t2::audio::Resampler;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::{DuplexError, Result},
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_OUT_SAMPLE_RATE, DuplexChunk},
};

/// Default real-time chunk latency budget in milliseconds (`160.0 ms`).
pub const REALTIME_BUDGET_MS: f64 = 160.0;

/// 3-way per-chunk decision emitted by a duplex front model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkDecisionKind {
    Silent,
    SpeechText,
    SpeechCont,
}

impl ChunkDecisionKind {
    pub fn is_silent(self) -> bool {
        matches!(self, Self::Silent)
    }
}

/// Compacted history segment record loaded from `test.jsonl`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EpisodeCompactedSegment {
    #[serde(default)]
    pub rendered_summary: String,
}

/// One held-out duplex evaluation episode loaded from `test.jsonl`.
#[derive(Clone, Debug, Deserialize)]
pub struct EpisodeRecord {
    pub episode_id: String,
    pub family: String,
    #[serde(default)]
    pub audio_in_wav: Option<String>,
    #[serde(default)]
    pub compacted_segments: Vec<EpisodeCompactedSegment>,
    pub chunks: Vec<DuplexChunk>,
}

/// Per-chunk prediction emitted to JSONL (1:1 compatible with `eval_zh_duplex.py`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChunkPrediction {
    pub chunk_index: u64,
    pub is_silent: bool,
    pub decision_kind: ChunkDecisionKind,
    pub spoken_text: String,
    pub background_actions: Vec<Value>,
    pub latency_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_logits: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_token_ids: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_top1_logits: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_bg_ce_logits: Option<[f32; 2]>,
}

/// Per-episode prediction record emitted to JSONL (1:1 compatible with `eval_zh_duplex.py`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodePrediction {
    pub episode_id: String,
    pub chunks: Vec<ChunkPrediction>,
    pub num_decoded_audio_frames: usize,
    pub num_spoken_spans: usize,
    pub decoded_audio_wav: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_transcript: Option<String>,
}

/// Distribution stats for a latency slice.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatencyStats {
    pub count: usize,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
}

#[inline]
pub(crate) fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Computes linear-interpolated percentile matching `eval_zh_duplex.py::percentile`.
pub fn percentile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = q.clamp(0.0, 100.0);
    let rank = (clamped / 100.0) * ((sorted.len() - 1) as f64);
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = rank - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Summarizes a latency sample slice into count, mean, p50, p95, and max (rounded to 3 decimals).
pub fn summarize_latencies(values: &[f64]) -> LatencyStats {
    if values.is_empty() {
        return LatencyStats {
            count: 0,
            mean_ms: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            max_ms: 0.0,
        };
    }
    let sum: f64 = values.iter().sum();
    let max_ms = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    LatencyStats {
        count: values.len(),
        mean_ms: round3(sum / values.len() as f64),
        p50_ms: round3(percentile(values, 50.0)),
        p95_ms: round3(percentile(values, 95.0)),
        max_ms: round3(max_ms),
    }
}

/// Writes mono IEEE float32 WAV (format tag `3`, 32-bit float) readable by `hound`, `r2t2`, and Python.
pub fn write_wav_ieee_f32(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| DuplexError::Audio(format!("create wav dir {}: {e}", parent.display())))?;
    }
    let file = File::create(path)
        .map_err(|e| DuplexError::Audio(format!("create wav {}: {e}", path.display())))?;
    let mut w = BufWriter::new(file);
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 32;
    let byte_rate: u32 = sample_rate * u32::from(num_channels) * u32::from(bits_per_sample / 8);
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let data_bytes: u32 = u32::try_from(samples.len() * 4)
        .map_err(|_| DuplexError::Audio("WAV length exceeds 4 GiB RIFF limit".into()))?;
    let riff_size: u32 = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| DuplexError::Audio("WAV RIFF size overflow".into()))?;

    let mut write_all = |bytes: &[u8]| -> Result<()> {
        w.write_all(bytes)
            .map_err(|e| DuplexError::Audio(format!("write wav {}: {e}", path.display())))
    };
    write_all(b"RIFF")?;
    write_all(&riff_size.to_le_bytes())?;
    write_all(b"WAVE")?;
    write_all(b"fmt ")?;
    write_all(&16u32.to_le_bytes())?; // PCM/IEEE fmt chunk size
    write_all(&3u16.to_le_bytes())?; // WAVE_FORMAT_IEEE_FLOAT
    write_all(&num_channels.to_le_bytes())?;
    write_all(&sample_rate.to_le_bytes())?;
    write_all(&byte_rate.to_le_bytes())?;
    write_all(&block_align.to_le_bytes())?;
    write_all(&bits_per_sample.to_le_bytes())?;
    write_all(b"data")?;
    write_all(&data_bytes.to_le_bytes())?;
    for &sample in samples {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        write_all(&clamped.to_le_bytes())?;
    }
    w.flush()
        .map_err(|e| DuplexError::Audio(format!("flush wav {}: {e}", path.display())))?;
    Ok(())
}

/// Loads episodes from a `test.jsonl` file.
pub fn load_episodes_jsonl(path: &Path) -> Result<Vec<EpisodeRecord>> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| DuplexError::Protocol(format!("read {}: {e}", path.display())))?;
    let mut episodes = Vec::new();
    for (line_no, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ep: EpisodeRecord = serde_json::from_str(trimmed).map_err(|e| {
            DuplexError::Protocol(format!(
                "parse {} line {}: {e}",
                path.display(),
                line_no + 1
            ))
        })?;
        episodes.push(ep);
    }
    Ok(episodes)
}

/// Transcribes a slice of `(episode_index, pcm_24k)` recordings using a freshly loaded,
/// unmodified frozen stock `LFM3-Omni-2B` checkpoint (`Perform ASR in Chinese.`).
pub fn transcribe_24k_batch_with_stock_lfm3(
    stock_model_dir: &Path,
    precision: Precision,
    device: &Device,
    recordings: &[(usize, Vec<f32>)],
    max_tokens: usize,
) -> Result<Vec<(usize, String)>> {
    if recordings.is_empty() {
        return Ok(Vec::new());
    }
    let stock_model = OmniModel::load(stock_model_dir, precision, device)?;
    let cancelled = AtomicBool::new(false);
    let mut results = Vec::with_capacity(recordings.len());
    for (ep_idx, pcm_24k) in recordings {
        let mut resampler = Resampler::new(AUDIO_OUT_SAMPLE_RATE, AUDIO_IN_SAMPLE_RATE)
            .map_err(|e| DuplexError::Audio(e.into()))?;
        let mut pcm_16k = resampler
            .push(pcm_24k, false)
            .map_err(|e| DuplexError::Audio(e.into()))?;
        pcm_16k.extend(
            resampler
                .push(&[], true)
                .map_err(|e| DuplexError::Audio(e.into()))?,
        );
        if pcm_16k.len() < 1600 {
            results.push((*ep_idx, String::new()));
            continue;
        }
        let prepared = stock_model.prepare_audio(&pcm_16k, AUDIO_IN_SAMPLE_RATE)?;
        let generated =
            stock_model.transcribe_audio(prepared, "Chinese", max_tokens, &cancelled, |_| true)?;
        let text = stock_model
            .tokenizer
            .decode(&generated.tokens, true)?
            .trim()
            .to_string();
        results.push((*ep_idx, text));
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{DuplexChunk, InputSlot, OutputSlot};

    #[test]
    fn percentile_and_summarize_latencies_handle_empty_single_and_unsorted_slices() {
        assert_eq!(percentile(&[], 50.0), 0.0);
        assert_eq!(percentile(&[42.5], 95.0), 42.5);
        assert!((percentile(&[40.0, 10.0, 30.0, 20.0], 50.0) - 25.0).abs() < 1e-6);
        assert!((percentile(&[40.0, 10.0, 30.0, 20.0], 95.0) - 38.5).abs() < 1e-6);
        assert!((percentile(&[10.0, 20.0], -5.0) - 10.0).abs() < 1e-6);
        assert!((percentile(&[10.0, 20.0], 150.0) - 20.0).abs() < 1e-6);

        let empty = summarize_latencies(&[]);
        assert_eq!(empty.count, 0);
        assert_eq!(empty.mean_ms, 0.0);
        assert_eq!(empty.max_ms, 0.0);

        let stats = summarize_latencies(&[12.3456, 30.0, 18.0]);
        assert_eq!(stats.count, 3);
        assert!((stats.mean_ms - 20.115).abs() < 1e-6);
        assert!((stats.p50_ms - 18.0).abs() < 1e-6);
        assert!((stats.max_ms - 30.0).abs() < 1e-6);
    }

    #[test]
    fn write_wav_ieee_f32_sanitizes_non_finite_and_roundtrips() {
        let tmp = std::env::temp_dir().join(format!(
            "lfm3_duplex_eval_io_wav_{}.wav",
            std::process::id()
        ));
        let samples = vec![-1.5_f32, -0.5, 0.0, f32::NAN, f32::INFINITY, 0.25, 1.5];
        write_wav_ieee_f32(&tmp, &samples, 16_000).expect("write wav");
        let bytes = std::fs::read(&tmp).expect("read wav");
        let _ = std::fs::remove_file(&tmp);

        let decoded =
            omni_lfm3::media_io::decode_wav(&bytes, &AtomicBool::new(false)).expect("decode wav");
        let expected = [-1.0_f32, -0.5, 0.0, 0.0, 0.0, 0.25, 1.0];
        assert_eq!(decoded.len(), expected.len());
        for (a, b) in decoded.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "got {a} expected {b}");
        }
    }

    #[test]
    fn load_episodes_jsonl_parses_records_skips_blank_lines_and_reports_errors() {
        let tmp = std::env::temp_dir().join(format!(
            "lfm3_duplex_eval_io_eps_{}.jsonl",
            std::process::id()
        ));
        let chunk = DuplexChunk::new(0, InputSlot::audio_only([1, 2]), OutputSlot::silent());
        let line1 = serde_json::json!({
            "episode_id": "ep_a",
            "family": "qa",
            "audio_in_wav": "audio/ep_a.wav",
            "compacted_segments": [{"rendered_summary": "summary"}],
            "chunks": [chunk],
        });
        let content = format!("\n{line1}\n   \n");
        std::fs::write(&tmp, content).expect("write jsonl");
        let loaded = load_episodes_jsonl(&tmp).expect("load jsonl");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].episode_id, "ep_a");
        assert_eq!(loaded[0].compacted_segments.len(), 1);
        assert_eq!(loaded[0].chunks.len(), 1);

        std::fs::write(&tmp, "{not valid json}\n").expect("write bad jsonl");
        let err = load_episodes_jsonl(&tmp).unwrap_err();
        assert!(err.to_string().contains("line 1"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn chunk_decision_kind_helpers_and_serde_match_snake_case() {
        assert!(ChunkDecisionKind::Silent.is_silent());
        assert!(!ChunkDecisionKind::SpeechText.is_silent());
        assert!(!ChunkDecisionKind::SpeechCont.is_silent());
        assert_eq!(
            serde_json::to_string(&ChunkDecisionKind::SpeechText).unwrap(),
            "\"speech_text\""
        );
        assert_eq!(
            serde_json::to_string(&ChunkDecisionKind::SpeechCont).unwrap(),
            "\"speech_cont\""
        );
    }
}
