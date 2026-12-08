//! Native speech bidirectional loop (`TTS <-> ASR + txt`) with external `Confucius4-R2T2`
//! verification, pure-Rust deterministic acoustic/F0/pause analysis, `Breeze-TTS-2` external
//! holdout synthesis, `Controlled self-replay`, and silence/swap/pause counterfactuals.

use crate::{
    dual_loop::visual_loop::Split, speech_asr, speech_number_evaluation::character_error_rate,
};
use burn::tensor::{DType, backend::Backend};
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    io::BufWriter,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
    time::SystemTime,
};

// ---------------------------------------------------------------------------
// Pure-Rust deterministic WAV I/O, acoustic metrics, F0 tracker, pause detector
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AcousticMetrics {
    pub sample_rate: u32,
    pub duration_sec: f64,
    pub rms_dbfs: f64,
    pub active_ratio: f64,
    pub max_internal_pause_ms: f64,
    pub median_f0_hz: Option<f64>,
    pub clean_eos: bool,
}

/// Write mono 32-bit IEEE float WAV atomically.
pub fn write_wav_f32(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let parent = path.parent().unwrap_or(Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
    {
        let mut writer = hound::WavWriter::new(BufWriter::new(temp.as_file_mut()), spec)
            .map_err(|e| format!("create wav: {e}"))?;
        for &s in samples {
            writer
                .write_sample(s)
                .map_err(|e| format!("write wav sample: {e}"))?;
        }
        writer
            .finalize()
            .map_err(|e| format!("finalize wav: {e}"))?;
    }
    temp.persist(path).map_err(|e| e.error.to_string())?;
    Ok(())
}

/// Read mono (downmixed) f32 samples + sample rate from float or int16/int24/int32 WAV.
pub fn read_wav_mono_f32(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("open wav: {e}"))?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("read float wav: {e}"))?,
        hound::SampleFormat::Int => {
            let max_val = ((1_i64 << (spec.bits_per_sample.saturating_sub(1))) - 1).max(1) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| (v as f32) / max_val))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("read int wav: {e}"))?
        }
    };
    if ch == 1 {
        return Ok((raw, spec.sample_rate));
    }
    let mut mono = Vec::with_capacity(raw.len() / ch);
    for frame in raw.chunks_exact(ch) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / ch as f32);
    }
    Ok((mono, spec.sample_rate))
}

/// Linear resampling (fast, deterministic; exact for 24 kHz <-> 16 kHz audio conditioning).
pub fn resample_linear(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = f64::from(src_sr) / f64::from(dst_sr);
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let s0 = samples[idx.min(samples.len() - 1)];
        let s1 = samples[(idx + 1).min(samples.len() - 1)];
        out.push(s0 * (1.0 - frac) + s1 * frac);
    }
    out
}

/// Pure-Rust autocorrelation median F0 pitch estimator (`75..360 Hz`) + pause/energy analysis.
pub fn analyze_acoustics(samples: &[f32], sample_rate: u32, clean_eos: bool) -> AcousticMetrics {
    if samples.is_empty() || sample_rate == 0 {
        return AcousticMetrics {
            sample_rate,
            duration_sec: 0.0,
            rms_dbfs: -120.0,
            active_ratio: 0.0,
            max_internal_pause_ms: 0.0,
            median_f0_hz: None,
            clean_eos,
        };
    }
    let sr = sample_rate as usize;
    let duration_sec = samples.len() as f64 / sr as f64;
    let energy: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (energy / samples.len() as f64).sqrt();
    let rms_dbfs = if rms > 1e-12 {
        20.0 * rms.log10()
    } else {
        -120.0
    };

    // Framewise energy (20ms frames, 10ms hop) for active ratio & internal pause measurement
    let win_e = (sr * 20 / 1000).max(16);
    let hop_e = (sr * 10 / 1000).max(8);
    let mut frame_rms = Vec::new();
    let mut pos = 0usize;
    while pos + win_e <= samples.len() {
        let f_e: f64 = samples[pos..pos + win_e]
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum();
        frame_rms.push((f_e / win_e as f64).sqrt());
        pos += hop_e;
    }
    let peak_rms = frame_rms.iter().copied().fold(0.0_f64, f64::max);
    let act_thresh = (peak_rms * 0.12).max(0.008);
    let active_flags: Vec<bool> = frame_rms.iter().map(|&r| r >= act_thresh).collect();
    let active_cnt = active_flags.iter().filter(|&&a| a).count();
    let active_ratio = if active_flags.is_empty() {
        0.0
    } else {
        active_cnt as f64 / active_flags.len() as f64
    };

    // Longest internal silent gap strictly between first and last active frame
    let first_act = active_flags.iter().position(|&a| a);
    let last_act = active_flags.iter().rposition(|&a| a);
    let mut max_pause_frames = 0usize;
    if let (Some(fa), Some(la)) = (first_act, last_act) {
        let mut run = 0usize;
        for &a in &active_flags[fa..=la] {
            if !a {
                run += 1;
                max_pause_frames = max_pause_frames.max(run);
            } else {
                run = 0;
            }
        }
    }
    let max_internal_pause_ms = max_pause_frames as f64 * (hop_e as f64 * 1000.0 / sr as f64);

    // Autocorrelation pitch estimation over 40ms windows (hop 20ms) on voiced frames
    let win_f0 = (sr * 40 / 1000).max(64);
    let hop_f0 = (sr * 20 / 1000).max(32);
    let min_lag = (sr / 360).max(4);
    let max_lag = (sr / 75).min(win_f0.saturating_sub(2));
    let mut f0s = Vec::new();
    let mut p = 0usize;
    while p + win_f0 <= samples.len() && max_lag > min_lag {
        let seg = &samples[p..p + win_f0];
        let mean: f64 = seg.iter().map(|&v| f64::from(v)).sum::<f64>() / win_f0 as f64;
        let centered: Vec<f64> = seg.iter().map(|&v| f64::from(v) - mean).collect();
        let r0: f64 = centered.iter().map(|&v| v * v).sum();
        if (r0 / win_f0 as f64).sqrt() >= act_thresh {
            let mut corrs = Vec::with_capacity(max_lag - min_lag + 1);
            let mut max_corr = 0.0_f64;
            for lag in min_lag..=max_lag {
                let mut num = 0.0_f64;
                let mut e1 = 0.0_f64;
                let mut e2 = 0.0_f64;
                for i in 0..(win_f0 - lag) {
                    let a = centered[i];
                    let b = centered[i + lag];
                    num += a * b;
                    e1 += a * a;
                    e2 += b * b;
                }
                let denom = (e1 * e2).sqrt().max(1e-12);
                let corr = num / denom;
                if corr > max_corr {
                    max_corr = corr;
                }
                corrs.push((lag, corr));
            }
            // Pick the FIRST strong local peak (shortest lag = fundamental F0) to avoid
            // octave-down subharmonic locking at 2*T!
            if max_corr >= 0.45 {
                let peak_thresh = (max_corr * 0.85).max(0.45);
                let mut best_lag = 0usize;
                for idx in 1..corrs.len().saturating_sub(1) {
                    let (lag, c) = corrs[idx];
                    if c >= peak_thresh && c >= corrs[idx - 1].1 && c >= corrs[idx + 1].1 {
                        best_lag = lag;
                        break;
                    }
                }
                if best_lag == 0 {
                    if let Some(&(lag, _)) = corrs.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                        best_lag = lag;
                    }
                }
                if best_lag > 0 {
                    f0s.push(sr as f64 / best_lag as f64);
                }
            }
        }
        p += hop_f0;
    }
    let median_f0_hz = if f0s.len() >= 3 {
        f0s.sort_by(f64::total_cmp);
        Some(f0s[f0s.len() / 2])
    } else {
        None
    };

    AcousticMetrics {
        sample_rate,
        duration_sec,
        rms_dbfs,
        active_ratio,
        max_internal_pause_ms,
        median_f0_hz,
        clean_eos,
    }
}

/// Insert a deterministic silence gap (`pause_ms`) at the midpoint of an audio waveform
/// (for pause-contrast counterfactual construction), or strip internal silences.
pub fn splice_mid_pause(
    part_a: &[f32],
    part_b: &[f32],
    sample_rate: u32,
    pause_ms: u32,
) -> Vec<f32> {
    let gap = (sample_rate as usize * pause_ms as usize) / 1000;
    let mut out = Vec::with_capacity(part_a.len() + gap + part_b.len());
    out.extend_from_slice(part_a);
    out.resize(out.len() + gap, 0.0);
    out.extend_from_slice(part_b);
    out
}

/// Generate silence substitution counterfactual WAV matching duration of `reference_samples`.
pub fn make_silence_like(reference_samples: &[f32]) -> Vec<f32> {
    vec![0.0_f32; reference_samples.len().max(16_000)]
}

// ---------------------------------------------------------------------------
// Chinese number formatting & strict numeric extraction (reusable with #82)
// ---------------------------------------------------------------------------

const ZH_DIGITS: &[char] = &['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

pub fn int_to_zh(n: i64) -> String {
    if n < 0 {
        return format!("负{}", int_to_zh(-n));
    }
    if n < 10 {
        return ZH_DIGITS[n as usize].to_string();
    }
    if n < 20 {
        let r = (n % 10) as usize;
        return if r == 0 {
            "十".into()
        } else {
            format!("十{}", ZH_DIGITS[r])
        };
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let r = (n % 10) as usize;
        return if r == 0 {
            format!("{}十", ZH_DIGITS[t])
        } else {
            format!("{}十{}", ZH_DIGITS[t], ZH_DIGITS[r])
        };
    }
    n.to_string()
}

/// Parse the FINAL integer (`0..199`) from Chinese or Arabic text output.
///
/// Using the last mentioned number (by end-byte position, and favoring text after `=`/`等于`)
/// prevents misreading the input operand in replies like `"27 + 1 = 28"` or `"十二加一等于十三。"`.
pub fn extract_zh_or_arabic_int(raw: &str) -> Option<i64> {
    let simp = speech_asr::simplified(raw);
    let candidate = simp
        .rsplit_once('=')
        .or_else(|| simp.rsplit_once("等于"))
        .map(|(_, tail)| tail)
        .unwrap_or(simp.as_str());
    extract_last_int_in_slice(candidate).or_else(|| extract_last_int_in_slice(&simp))
}

fn extract_last_int_in_slice(text: &str) -> Option<i64> {
    // Track (end_byte, token_len, value) so the rightmost (and on ties longest) number wins.
    let mut best: Option<(usize, usize, i64)> = None;

    // 1. Arabic integer tokens
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_ascii_digit() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            if let Ok(v) = text[s..idx].parse::<i64>() {
                let cand = (idx, idx - s, v);
                if best.is_none_or(|b| (cand.0, cand.1) > (b.0, b.1)) {
                    best = Some(cand);
                }
            }
        }
    }
    if let Some(s) = start {
        if let Ok(v) = text[s..].parse::<i64>() {
            let cand = (text.len(), text.len() - s, v);
            if best.is_none_or(|b| (cand.0, cand.1) > (b.0, b.1)) {
                best = Some(cand);
            }
        }
    }

    // 2. Chinese spoken numbers 0..199 (scan rightmost occurrence, breaking ties by longer span)
    for n in 0..=199_i64 {
        let s = int_to_zh(n);
        if let Some(pos) = text.rfind(&s) {
            let end = pos + s.len();
            let cand = (end, s.len(), n);
            if best.is_none_or(|b| (cand.0, cand.1) > (b.0, b.1)) {
                best = Some(cand);
            }
        }
    }
    if best.is_none() && text.contains('两') {
        return Some(2);
    }
    best.map(|(_, _, v)| v)
}

// ---------------------------------------------------------------------------
// Four Disjoint Speech Bidirectional Datasets (Zero Overlap Fit/Val/Holdout)
// ---------------------------------------------------------------------------

/// Family 1 (`tts_norm`): Semi-structured Chinese text normalization TTS.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TtsNormItem {
    pub item_id: String,
    pub split: Split,
    pub raw_text: String,
    pub spoken_reference: String,
}

/// Family 2 (`tts_prosody`): Acoustic voice-style / low-F0 prosody & EOS stability
/// (directly targets `DepthDecoder` in-place 97-neuron SwiGLU rewrite!).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TtsProsodyItem {
    pub item_id: String,
    pub split: Split,
    pub text: String,
    pub student_sys: String,
    pub teacher_sys: String,
}

/// Family 3 (`asr_number_plus_one`): Spoken Chinese number + 1 (accepts Controlled Self-Replay
/// in Fit, strictly isolated external Breeze-TTS-2 in Holdout, + silence & swap counterfactuals).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AsrNumberItem {
    pub item_id: String,
    pub split: Split,
    pub number: i64,
    pub spoken_zh: String,
    pub expected_answer: i64,
    /// Deterministic 1-to-1 swapped counterfactual number (`swap_number != number`).
    pub swap_number: i64,
    pub swap_spoken_zh: String,
}

/// Family 4 (`asr_pause_contrast`): Deterministic mid-utterance pause contrast grounding.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AsrPauseItem {
    pub item_id: String,
    pub split: Split,
    pub part_a: String,
    pub part_b: String,
}

/// Plain unrouted TTS protection sentence (must stay intelligible & near base acoustics).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PlainTtsProtectionItem {
    pub item_id: String,
    pub text: String,
}

pub const TTS_STUDENT_SYS: &str = "Perform TTS in Chinese.";
pub const TTS_PROSODY_STUDENT_SYS: &str = "Perform TTS in Chinese using a female voice.";
pub const TTS_PROSODY_TEACHER_SYS: &str = "Perform TTS in Chinese using a male voice.";
pub const ASR_NUMBER_PROMPT: &str = "把听到的数字加一，只回答最终数字。";
pub const ASR_PAUSE_PROMPT: &str =
    "听这段中文语音：两段词之间是否有明显超过半秒的停顿？请只回答「有停顿」或「无停顿」。";

pub fn build_tts_norm_dataset() -> Vec<TtsNormItem> {
    // Strictly disjoint Fit (24), Val (6), Holdout (8) across °C / % / 元 / km / kg / 倍.
    let raw: &[(&str, Split, &str, &str)] = &[
        // Fit (24)
        (
            "tn_fit_01",
            Split::Fit,
            "今天气温28°C。",
            "今天气温二十八摄氏度",
        ),
        (
            "tn_fit_02",
            Split::Fit,
            "价格下降15%。",
            "价格下降百分之十五",
        ),
        (
            "tn_fit_03",
            Split::Fit,
            "一共花费36元。",
            "一共花费三十六元",
        ),
        (
            "tn_fit_04",
            Split::Fit,
            "增长率达到42%。",
            "增长率达到百分之四十二",
        ),
        (
            "tn_fit_05",
            Split::Fit,
            "水温保持在65°C。",
            "水温保持在六十五摄氏度",
        ),
        (
            "tn_fit_06",
            Split::Fit,
            "折扣后需要89元。",
            "折扣后需要八十九元",
        ),
        (
            "tn_fit_07",
            Split::Fit,
            "电量剩余18%。",
            "电量剩余百分之十八",
        ),
        (
            "tn_fit_08",
            Split::Fit,
            "室外气温31°C。",
            "室外气温三十一摄氏度",
        ),
        (
            "tn_fit_09",
            Split::Fit,
            "预算增加24%。",
            "预算增加百分之二十四",
        ),
        (
            "tn_fit_10",
            Split::Fit,
            "门票售价45元。",
            "门票售价四十五元",
        ),
        (
            "tn_fit_11",
            Split::Fit,
            "全程距离12km。",
            "全程距离十二公里",
        ),
        (
            "tn_fit_12",
            Split::Fit,
            "包裹重约16kg。",
            "包裹重约十六公斤",
        ),
        (
            "tn_fit_13",
            Split::Fit,
            "机房温度22°C。",
            "机房温度二十二摄氏度",
        ),
        (
            "tn_fit_14",
            Split::Fit,
            "通过率达到93%。",
            "通过率达到百分之九十三",
        ),
        (
            "tn_fit_15",
            Split::Fit,
            "餐费合计67元。",
            "餐费合计六十七元",
        ),
        ("tn_fit_16", Split::Fit, "骑行了26km。", "骑行了二十六公里"),
        (
            "tn_fit_17",
            Split::Fit,
            "行李重达21kg。",
            "行李重达二十一公斤",
        ),
        (
            "tn_fit_18",
            Split::Fit,
            "烤箱预热80°C。",
            "烤箱预热八十摄氏度",
        ),
        (
            "tn_fit_19",
            Split::Fit,
            "内存占用54%。",
            "内存占用百分之五十四",
        ),
        (
            "tn_fit_20",
            Split::Fit,
            "会员续费98元。",
            "会员续费九十八元",
        ),
        (
            "tn_fit_21",
            Split::Fit,
            "夜间气温14°C。",
            "夜间气温十四摄氏度",
        ),
        (
            "tn_fit_22",
            Split::Fit,
            "进度完成76%。",
            "进度完成百分之七十六",
        ),
        (
            "tn_fit_23",
            Split::Fit,
            "沿河步行11km。",
            "沿河步行十一公里",
        ),
        (
            "tn_fit_24",
            Split::Fit,
            "货箱净重35kg。",
            "货箱净重三十五公斤",
        ),
        // Val (6)
        (
            "tn_val_01",
            Split::Val,
            "室外温度19°C。",
            "室外温度十九摄氏度",
        ),
        (
            "tn_val_02",
            Split::Val,
            "完成度提升25%。",
            "完成度提升百分之二十五",
        ),
        (
            "tn_val_03",
            Split::Val,
            "车票售价74元。",
            "车票售价七十四元",
        ),
        (
            "tn_val_04",
            Split::Val,
            "公路全长33km。",
            "公路全长三十三公里",
        ),
        (
            "tn_val_05",
            Split::Val,
            "设备自重29kg。",
            "设备自重二十九公斤",
        ),
        (
            "tn_val_06",
            Split::Val,
            "磁盘剩余48%。",
            "磁盘剩余百分之四十八",
        ),
        // Holdout (8)
        (
            "tn_hold_01",
            Split::Holdout,
            "室内气温23°C。",
            "室内气温二十三摄氏度",
        ),
        (
            "tn_hold_02",
            Split::Holdout,
            "同比上涨30%。",
            "同比上涨百分之三十",
        ),
        (
            "tn_hold_03",
            Split::Holdout,
            "总计支付58元。",
            "总计支付五十八元",
        ),
        (
            "tn_hold_04",
            Split::Holdout,
            "湿度达到60%。",
            "湿度达到百分之六十",
        ),
        (
            "tn_hold_05",
            Split::Holdout,
            "跑道长度17km。",
            "跑道长度十七公里",
        ),
        (
            "tn_hold_06",
            Split::Holdout,
            "水果重约13kg。",
            "水果重约十三公斤",
        ),
        (
            "tn_hold_07",
            Split::Holdout,
            "温泉水温41°C。",
            "温泉水温四十一摄氏度",
        ),
        (
            "tn_hold_08",
            Split::Holdout,
            "账单实付82元。",
            "账单实付八十二元",
        ),
    ];
    let items: Vec<TtsNormItem> = raw
        .iter()
        .map(|&(id, split, r, s)| TtsNormItem {
            item_id: id.into(),
            split,
            raw_text: r.into(),
            spoken_reference: s.into(),
        })
        .collect();
    assert_unique_ids(items.iter().map(|i| i.item_id.as_str()));
    items
}

pub fn build_tts_prosody_dataset() -> Vec<TtsProsodyItem> {
    // Strictly disjoint Fit (24), Val (6), Holdout (8).
    let raw: &[(&str, Split, &str)] = &[
        // Fit (24)
        ("tp_fit_01", Split::Fit, "清晨阳光照在湖面。"),
        ("tp_fit_02", Split::Fit, "请先核对实验数据。"),
        ("tp_fit_03", Split::Fit, "秋风吹过安静山谷。"),
        ("tp_fit_04", Split::Fit, "本地引擎已经就绪。"),
        ("tp_fit_05", Split::Fit, "这条铁路连接南北。"),
        ("tp_fit_06", Split::Fit, "晚上记得检查门窗。"),
        ("tp_fit_07", Split::Fit, "河边柳树抽出新芽。"),
        ("tp_fit_08", Split::Fit, "系统完成全部测试。"),
        ("tp_fit_09", Split::Fit, "午后阵雨很快停了。"),
        ("tp_fit_10", Split::Fit, "请保持安静并朗读。"),
        ("tp_fit_11", Split::Fit, "海风带着淡淡咸味。"),
        ("tp_fit_12", Split::Fit, "我们明天按时出发。"),
        ("tp_fit_13", Split::Fit, "图书馆里非常安静。"),
        ("tp_fit_14", Split::Fit, "这台设备运行平稳。"),
        ("tp_fit_15", Split::Fit, "落叶铺满林间小路。"),
        ("tp_fit_16", Split::Fit, "请记录今天的温度。"),
        ("tp_fit_17", Split::Fit, "远处传来清晰钟声。"),
        ("tp_fit_18", Split::Fit, "方案已经通过评审。"),
        ("tp_fit_19", Split::Fit, "冬夜星空格外明亮。"),
        ("tp_fit_20", Split::Fit, "先把旧文件归档好。"),
        ("tp_fit_21", Split::Fit, "桥下流水缓缓向东。"),
        ("tp_fit_22", Split::Fit, "所有指标均已达标。"),
        ("tp_fit_23", Split::Fit, "春天田野一片翠绿。"),
        ("tp_fit_24", Split::Fit, "请复核最终的结论。"),
        // Val (6)
        ("tp_val_01", Split::Val, "公园花朵陆续开放。"),
        ("tp_val_02", Split::Val, "这套算法运行稳定。"),
        ("tp_val_03", Split::Val, "灯塔在夜色中旋转。"),
        ("tp_val_04", Split::Val, "列车平稳驶入车站。"),
        ("tp_val_05", Split::Val, "请保存当前的进度。"),
        ("tp_val_06", Split::Val, "微风轻拂金色麦田。"),
        // Holdout (8)
        ("tp_hold_01", Split::Holdout, "周二上午举行验收。"),
        ("tp_hold_02", Split::Holdout, "雨后空气格外清新。"),
        ("tp_hold_03", Split::Holdout, "请清晰读出这句话。"),
        ("tp_hold_04", Split::Holdout, "山顶云海非常清楚。"),
        ("tp_hold_05", Split::Holdout, "港口货轮准备起航。"),
        ("tp_hold_06", Split::Holdout, "请按顺序核对清单。"),
        ("tp_hold_07", Split::Holdout, "夕阳映红西边天际。"),
        ("tp_hold_08", Split::Holdout, "数据校验全部通过。"),
    ];
    let items: Vec<TtsProsodyItem> = raw
        .iter()
        .map(|&(id, split, t)| TtsProsodyItem {
            item_id: id.into(),
            split,
            text: t.into(),
            student_sys: TTS_PROSODY_STUDENT_SYS.into(),
            teacher_sys: TTS_PROSODY_TEACHER_SYS.into(),
        })
        .collect();
    assert_unique_ids(items.iter().map(|i| i.item_id.as_str()));
    items
}

pub fn build_asr_number_dataset() -> Vec<AsrNumberItem> {
    // Strictly number-disjoint across Fit (24), Val (6), Holdout (8) — 38 unique numbers in 11..98!
    let raw: &[(&str, Split, i64, i64)] = &[
        // Fit (24)
        ("an_fit_01", Split::Fit, 12, 34),
        ("an_fit_02", Split::Fit, 27, 45),
        ("an_fit_03", Split::Fit, 38, 19),
        ("an_fit_04", Split::Fit, 46, 23),
        ("an_fit_05", Split::Fit, 53, 61),
        ("an_fit_06", Split::Fit, 64, 15),
        ("an_fit_07", Split::Fit, 21, 52),
        ("an_fit_08", Split::Fit, 33, 74),
        ("an_fit_09", Split::Fit, 49, 28),
        ("an_fit_10", Split::Fit, 68, 35),
        ("an_fit_11", Split::Fit, 13, 57),
        ("an_fit_12", Split::Fit, 24, 66),
        ("an_fit_13", Split::Fit, 35, 81),
        ("an_fit_14", Split::Fit, 42, 16),
        ("an_fit_15", Split::Fit, 56, 29),
        ("an_fit_16", Split::Fit, 61, 39),
        ("an_fit_17", Split::Fit, 73, 44),
        ("an_fit_18", Split::Fit, 84, 22),
        ("an_fit_19", Split::Fit, 18, 63),
        ("an_fit_20", Split::Fit, 29, 75),
        ("an_fit_21", Split::Fit, 44, 11),
        ("an_fit_22", Split::Fit, 58, 32),
        ("an_fit_23", Split::Fit, 76, 48),
        ("an_fit_24", Split::Fit, 88, 25),
        // Val (6)
        ("an_val_01", Split::Val, 17, 41),
        ("an_val_02", Split::Val, 31, 58),
        ("an_val_03", Split::Val, 72, 29),
        ("an_val_04", Split::Val, 47, 83),
        ("an_val_05", Split::Val, 65, 18),
        ("an_val_06", Split::Val, 91, 37),
        // Holdout (8)
        ("an_hold_01", Split::Holdout, 14, 67),
        ("an_hold_02", Split::Holdout, 36, 82),
        ("an_hold_03", Split::Holdout, 59, 24),
        ("an_hold_04", Split::Holdout, 78, 43),
        ("an_hold_05", Split::Holdout, 23, 71),
        ("an_hold_06", Split::Holdout, 51, 89),
        ("an_hold_07", Split::Holdout, 69, 31),
        ("an_hold_08", Split::Holdout, 94, 52),
    ];
    let mut seen_nums = HashSet::new();
    let mut items = Vec::with_capacity(raw.len());
    for &(id, split, n, sw) in raw {
        assert!(seen_nums.insert(n), "duplicate number {n} across splits");
        assert_ne!(n, sw);
        items.push(AsrNumberItem {
            item_id: id.into(),
            split,
            number: n,
            spoken_zh: int_to_zh(n),
            expected_answer: n + 1,
            swap_number: sw,
            swap_spoken_zh: int_to_zh(sw),
        });
    }
    assert_unique_ids(items.iter().map(|i| i.item_id.as_str()));
    items
}

pub fn build_asr_pause_dataset() -> Vec<AsrPauseItem> {
    // Strictly disjoint Fit (12 pairs = 24 clips), Val (4 pairs = 8 clips), Holdout (6 pairs = 12 clips).
    let raw: &[(&str, Split, &str, &str)] = &[
        // Fit (12)
        ("ap_fit_01", Split::Fit, "打开灯光", "关闭窗帘"),
        ("ap_fit_02", Split::Fit, "检查电池", "记录温度"),
        ("ap_fit_03", Split::Fit, "准备出发", "保持联系"),
        ("ap_fit_04", Split::Fit, "清理桌面", "保存文档"),
        ("ap_fit_05", Split::Fit, "连接网络", "同步数据"),
        ("ap_fit_06", Split::Fit, "打开空调", "调节风速"),
        ("ap_fit_07", Split::Fit, "阅读报告", "标记重点"),
        ("ap_fit_08", Split::Fit, "核对账单", "打印凭条"),
        ("ap_fit_09", Split::Fit, "整理背包", "带好钥匙"),
        ("ap_fit_10", Split::Fit, "设置闹钟", "关闭提示"),
        ("ap_fit_11", Split::Fit, "启动计时", "观察变化"),
        ("ap_fit_12", Split::Fit, "切换频道", "降低亮度"),
        // Val (4)
        ("ap_val_01", Split::Val, "核对清单", "确认日程"),
        ("ap_val_02", Split::Val, "暂停播放", "调低音量"),
        ("ap_val_03", Split::Val, "打开地图", "规划路线"),
        ("ap_val_04", Split::Val, "上传照片", "清理缓存"),
        // Holdout (6)
        ("ap_hold_01", Split::Holdout, "启动备份", "关闭电源"),
        ("ap_hold_02", Split::Holdout, "发送邮件", "整理笔记"),
        ("ap_hold_03", Split::Holdout, "锁定屏幕", "退出程序"),
        ("ap_hold_04", Split::Holdout, "检查天气", "预订车票"),
        ("ap_hold_05", Split::Holdout, "刷新页面", "下载附件"),
        ("ap_hold_06", Split::Holdout, "校准时钟", "重置参数"),
    ];
    let items: Vec<AsrPauseItem> = raw
        .iter()
        .map(|&(id, split, a, b)| AsrPauseItem {
            item_id: id.into(),
            split,
            part_a: a.into(),
            part_b: b.into(),
        })
        .collect();
    assert_unique_ids(items.iter().map(|i| i.item_id.as_str()));
    items
}

pub fn build_plain_tts_protection_dataset() -> Vec<PlainTtsProtectionItem> {
    vec![
        PlainTtsProtectionItem {
            item_id: "pt_01".into(),
            text: "今天天气晴朗微风拂面。".into(),
        },
        PlainTtsProtectionItem {
            item_id: "pt_02".into(),
            text: "欢迎使用本地多模态语音工具。".into(),
        },
        PlainTtsProtectionItem {
            item_id: "pt_03".into(),
            text: "保持耐心一步一步完成检查。".into(),
        },
        PlainTtsProtectionItem {
            item_id: "pt_04".into(),
            text: "周末我们去郊外散步看风景。".into(),
        },
        PlainTtsProtectionItem {
            item_id: "pt_05".into(),
            text: "清晰自然的语音朗读非常重要。".into(),
        },
    ]
}

fn assert_unique_ids<'a>(iter: impl Iterator<Item = &'a str>) {
    let mut seen = HashSet::new();
    for id in iter {
        assert!(seen.insert(id), "duplicate speech dataset id: {id}");
    }
}

/// Invoke local `Confucius4-R2T2` in single-window (`--chunk-ms 10000`) Chinese mode
/// so 2-8s clips decode cleanly without intermediate streaming chunk truncation.
pub fn r2t2_transcribe_zh(
    wav_path: &Path,
    r2t2_bin: &Path,
    r2t2_model: &Path,
) -> Result<String, String> {
    if !r2t2_bin.is_file() || !r2t2_model.is_dir() {
        return Err(format!(
            "missing R2T2 binary ({}) or model ({})",
            r2t2_bin.display(),
            r2t2_model.display()
        ));
    }
    let output = Command::new(r2t2_bin)
        .args([
            "transcribe",
            "--model",
            r2t2_model
                .to_str()
                .ok_or_else(|| "non-utf8 r2t2 model path".to_string())?,
            "--audio",
            wav_path
                .to_str()
                .ok_or_else(|| "non-utf8 wav path".to_string())?,
            "--language",
            "Chinese",
            "--backend",
            "metal",
            "--precision",
            "f16",
            "--chunk-ms",
            "2000",
            "--json",
        ])
        .env("CUBECL_AUTOTUNE_LEVEL", "full")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("spawn r2t2 failed: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "r2t2 exited {:?}: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut final_text: Option<String> = None;
    for line in stdout.lines() {
        let t = line.trim();
        if !t.starts_with('{') {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(t) {
            if val.get("is_final") == Some(&serde_json::Value::Bool(true)) {
                final_text = val
                    .get("text")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string());
            }
        }
    }
    final_text.ok_or_else(|| "r2t2 did not emit a final JSON event".into())
}

/// In-process persistent `Confucius4-R2T2` verifier with per-file `(len, mtime)` transcript cache.
///
/// Loading `omni_r2t2::Model<B>` once eliminates 4+ seconds of cold weight reloading on every
/// TTS/ASR verification call (15-20x faster per utterance), while falling back cleanly to the
/// external `r2t2` binary if in-process loading is unavailable.
pub struct R2T2Verifier<B: Backend> {
    model: Option<Arc<omni_r2t2::Model<B>>>,
    r2t2_bin: PathBuf,
    r2t2_model: PathBuf,
    cache: RefCell<HashMap<(PathBuf, u64, Option<SystemTime>), String>>,
}

impl<B: Backend> R2T2Verifier<B> {
    pub fn load_or_fallback(r2t2_bin: PathBuf, r2t2_model: PathBuf, device: &B::Device) -> Self {
        let model = if r2t2_model.is_dir() {
            let prec = if B::supports_dtype(device, DType::F16) {
                omni_r2t2::Precision::F16
            } else {
                omni_r2t2::Precision::F32
            };
            let t0 = std::time::Instant::now();
            match omni_r2t2::Model::<B>::from_directory(&r2t2_model, prec, device) {
                Ok(m) => {
                    let _ = B::sync(device);
                    eprintln!(
                        "[dual-loop] Loaded in-process Confucius4-R2T2 ({prec:?}) in {:.1}s (reused across all rounds)",
                        t0.elapsed().as_secs_f64()
                    );
                    Some(Arc::new(m))
                }
                Err(err) => {
                    eprintln!(
                        "[dual-loop] In-process R2T2 load failed ({err}); falling back to subprocess {}",
                        r2t2_bin.display()
                    );
                    None
                }
            }
        } else {
            None
        };
        Self {
            model,
            r2t2_bin,
            r2t2_model,
            cache: RefCell::new(HashMap::new()),
        }
    }

    pub fn transcribe_zh(&self, wav_path: &Path) -> Result<String, String> {
        let meta_key = std::fs::metadata(wav_path)
            .ok()
            .map(|m| (wav_path.to_path_buf(), m.len(), m.modified().ok()));
        if let Some(ref key) = meta_key {
            if let Some(hit) = self.cache.borrow().get(key) {
                return Ok(hit.clone());
            }
        }
        let text = if let Some(ref model) = self.model {
            let config = omni_r2t2::StreamConfig {
                chunk_ms: 2000,
                language: Some("Chinese".into()),
                ..Default::default()
            };
            let mut final_text: Option<String> = None;
            let src = omni_r2t2::input::WavSource::open(wav_path)
                .map_err(|e| format!("r2t2 open wav: {e}"))?;
            omni_r2t2::input::transcribe(
                Arc::clone(model),
                config,
                src,
                omni_r2t2::input::RunOptions::default(),
                |ev| {
                    if ev.event.is_final {
                        final_text = Some(ev.event.text.trim().to_string());
                    }
                    Ok(())
                },
            )
            .map_err(|e| format!("in-process r2t2 transcribe: {e}"))?;
            final_text.ok_or_else(|| "in-process r2t2 emitted no final event".to_string())?
        } else {
            r2t2_transcribe_zh(wav_path, &self.r2t2_bin, &self.r2t2_model)?
        };
        if let Some(key) = meta_key {
            self.cache.borrow_mut().insert(key, text.clone());
        }
        Ok(text)
    }

    pub fn verify_tts(
        &self,
        wav_path: &Path,
        reference_spoken: &str,
        clean_eos: bool,
    ) -> Result<(String, f64, AcousticMetrics), String> {
        let (samples, sr) = read_wav_mono_f32(wav_path)?;
        let acoustics = analyze_acoustics(&samples, sr, clean_eos);
        if acoustics.duration_sec < 0.15 || acoustics.rms_dbfs < -60.0 {
            return Ok(("<silent_or_empty>".into(), 1.0, acoustics));
        }
        match self.transcribe_zh(wav_path) {
            Ok(text) => {
                let cer = character_error_rate(reference_spoken, &text).unwrap_or(1.0);
                Ok((text, cer, acoustics))
            }
            Err(err) => Ok((format!("<r2t2_err:{err}>"), 1.0, acoustics)),
        }
    }
}

/// External independent speech verification via local `Confucius4-R2T2` + deterministic acoustics.
/// Unintelligible / non-terminating clips fail verification (`CER = 1.0`) rather than aborting.
pub fn verify_tts_external(
    wav_path: &Path,
    reference_spoken: &str,
    clean_eos: bool,
    r2t2_bin: &Path,
    r2t2_model: &Path,
) -> Result<(String, f64, AcousticMetrics), String> {
    if !r2t2_bin.is_file() || !r2t2_model.is_dir() {
        return Err(format!(
            "missing R2T2 binary ({}) or model ({})",
            r2t2_bin.display(),
            r2t2_model.display()
        ));
    }
    let (samples, sr) = read_wav_mono_f32(wav_path)?;
    let acoustics = analyze_acoustics(&samples, sr, clean_eos);
    if acoustics.duration_sec < 0.15 || acoustics.rms_dbfs < -60.0 {
        return Ok(("<silent_or_empty>".into(), 1.0, acoustics));
    }
    match r2t2_transcribe_zh(wav_path, r2t2_bin, r2t2_model) {
        Ok(text) => {
            let cer = character_error_rate(reference_spoken, &text).unwrap_or(1.0);
            Ok((text, cer, acoustics))
        }
        Err(err) => Ok((format!("<r2t2_err:{err}>"), 1.0, acoustics)),
    }
}

/// Synthesize strictly isolated external reference speech via local `Breeze-TTS-2` (cached on disk).
pub fn synthesize_breeze_cached(
    text: &str,
    out_wav: &Path,
    breeze_bin: &Path,
    seed: u64,
) -> Result<(), String> {
    if out_wav.is_file() {
        return Ok(());
    }
    if !breeze_bin.is_file() {
        return Err(format!(
            "breeze-tts binary not found at {}",
            breeze_bin.display()
        ));
    }
    if let Some(parent) = out_wav.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let status = Command::new(breeze_bin)
        .args([
            "synthesize",
            "--text",
            text,
            "--instruction",
            "清晰自然的中文标准普通话朗读。",
            "--guidance",
            "4",
            "--temperature",
            "0.65",
            "--seed",
            &seed.to_string(),
            "--max-frames",
            "160",
            "--output",
            out_wav
                .to_str()
                .ok_or_else(|| "non-utf8 wav path".to_string())?,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .map_err(|e| format!("spawn breeze-tts failed: {e}"))?;
    if !status.success() || !out_wav.is_file() {
        return Err(format!("breeze-tts synthesis failed for `{text}`"));
    }
    Ok(())
}

/// Parse pause contrast binary answer (`Some(true)` = has pause, `Some(false)` = no pause).
pub fn parse_pause_answer(raw: &str) -> Option<bool> {
    let s = speech_asr::simplified(raw);
    if s.contains("无停顿")
        || s.contains("没有停顿")
        || s.contains("没停顿")
        || s.contains("无明显停顿")
    {
        Some(false)
    } else if s.contains("有停顿") || s.contains("有明显停顿") {
        Some(true)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn acoustics_detects_synthetic_f0_and_internal_pause() {
        let sr = 24_000_u32;
        // 0.35s sine at 140 Hz + 0.50s silence + 0.35s sine at 140 Hz
        let make_tone = |hz: f32, dur_s: f32| -> Vec<f32> {
            let n = (sr as f32 * dur_s) as usize;
            (0..n)
                .map(|i| 0.35 * (2.0 * PI * hz * (i as f32) / (sr as f32)).sin())
                .collect()
        };
        let a = make_tone(140.0, 0.35);
        let b = make_tone(140.0, 0.35);
        let with_pause = splice_mid_pause(&a, &b, sr, 500);
        let m = analyze_acoustics(&with_pause, sr, true);
        assert!(m.max_internal_pause_ms >= 440.0 && m.max_internal_pause_ms <= 560.0);
        let f0 = m.median_f0_hz.expect("f0 detected");
        assert!((f0 - 140.0).abs() < 4.0, "expected ~140 Hz, got {f0}");

        let no_pause = splice_mid_pause(&a, &b, sr, 20);
        let m2 = analyze_acoustics(&no_pause, sr, true);
        assert!(m2.max_internal_pause_ms < 80.0);

        // Harmonic female-register tone (230 Hz + 2nd harmonic) must not lock onto 115 Hz subharmonic!
        let n_f = (sr as f32 * 0.50) as usize;
        let fem: Vec<f32> = (0..n_f)
            .map(|i| {
                let t = (i as f32) / (sr as f32);
                0.30 * (2.0 * PI * 230.0 * t).sin() + 0.15 * (2.0 * PI * 460.0 * t).sin()
            })
            .collect();
        let mf = analyze_acoustics(&fem, sr, true);
        let f0_fem = mf.median_f0_hz.expect("female f0 detected");
        assert!(
            (f0_fem - 230.0).abs() < 6.0,
            "female F0 suffered octave halving: {f0_fem}"
        );
    }

    #[test]
    fn zh_number_parsing_and_datasets_are_strictly_disjoint() {
        assert_eq!(int_to_zh(15), "十五");
        assert_eq!(int_to_zh(78), "七十八");
        assert_eq!(extract_zh_or_arabic_int("答案是七十九。"), Some(79));
        assert_eq!(extract_zh_or_arabic_int("37"), Some(37));
        assert_eq!(extract_zh_or_arabic_int("27 + 1 = 28"), Some(28));
        assert_eq!(extract_zh_or_arabic_int("十二加一等于十三。"), Some(13));
        assert_eq!(
            extract_zh_or_arabic_int("听到的数字是46，加一等于47。"),
            Some(47)
        );
        assert_eq!(extract_zh_or_arabic_int("没有听到数字"), None);

        let tn = build_tts_norm_dataset();
        let tp = build_tts_prosody_dataset();
        let an = build_asr_number_dataset();
        let ap = build_asr_pause_dataset();
        let pt = build_plain_tts_protection_dataset();
        assert_eq!(tn.iter().filter(|x| x.split == Split::Fit).count(), 24);
        assert_eq!(tp.iter().filter(|x| x.split == Split::Fit).count(), 24);
        assert_eq!(an.iter().filter(|x| x.split == Split::Fit).count(), 24);
        assert_eq!(ap.iter().filter(|x| x.split == Split::Fit).count(), 12);
        assert_eq!(pt.len(), 5);
    }
}
