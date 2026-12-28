//! Bilingual-safe short-clause splitter, smooth silence-trimmed PCM stitching,
//! and streaming playback queue for `SpeakMode::ClauseAudio` (`M3` single-weight dual-mode).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::error::{DuplexError, Result};

/// Official LFM3-Omni single-speaker Chinese female `audio` mode TTS prompt.
pub const P1A_OFFICIAL_AUDIO_TTS_SYSTEM_PROMPT: &str =
    "Perform TTS in Chinese using a female voice.";
/// Default soft visible-character budget for the first clause (`ClauseAudio` TTFA).
pub const DEFAULT_FIRST_CLAUSE_MAX_CHARS: usize = 16;
/// Default soft visible-character budget for subsequent clauses.
pub const DEFAULT_CLAUSE_MAX_CHARS: usize = 24;
/// Minimum allowed visible-character budget for the first clause.
pub const MIN_FIRST_CLAUSE_MAX_CHARS: usize = 6;
/// Minimum allowed visible-character budget for subsequent clauses.
pub const MIN_CLAUSE_MAX_CHARS: usize = 8;
/// Upper safety cap for clause visible-character budgets.
pub const MAX_CLAUSE_MAX_CHARS: usize = 256;

/// Speaking generation strategy used by `P1aDuplexEngine` and `LiveP1aSession`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "native", derive(clap::ValueEnum))]
#[serde(rename_all = "kebab-case")]
pub enum SpeakMode {
    /// Legacy native `6 text / 12 audio` interleaved generation inside the main KV-cache.
    #[default]
    Interleaved,
    /// `M3` single-weight dual-mode: pure-text short clauses on main KV-cache + isolated
    /// side-chain official `audio` mode synthesis per clause (zero main KV audio pollution).
    #[cfg_attr(feature = "native", value(name = "clause-audio"))]
    ClauseAudio,
}

impl SpeakMode {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "interleaved" | "m1" => Ok(Self::Interleaved),
            "clause-audio" | "clause_audio" | "m3" => Ok(Self::ClauseAudio),
            other => Err(DuplexError::Protocol(format!(
                "unsupported speak mode {other:?}; expected 'interleaved' or 'clause-audio'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Interleaved => "interleaved",
            Self::ClauseAudio => "clause-audio",
        }
    }
}

/// Clause segmentation and PCM stitching configuration for `SpeakMode::ClauseAudio`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ClauseAudioConfig {
    /// Soft visible-character budget for the first clause (controls TTFA).
    pub first_clause_max_chars: usize,
    /// Soft visible-character budget for subsequent clauses.
    pub clause_max_chars: usize,
    /// Minimum visible characters before punctuation triggers a clause flush.
    pub min_clause_chars: usize,
    /// Maximum text tokens generated per assistant turn in `ClauseAudio` mode.
    pub max_turn_text_tokens: usize,
    /// Safety cap on DepthDecoder frames synthesized for any single clause.
    pub max_frames_per_clause: usize,
    /// RMS threshold (dBFS) used for gentle leading/trailing silence trimming.
    pub silence_thresh_db: f32,
    /// Safety margin (ms) retained around speech onset/offset when trimming silence.
    pub edge_pad_ms: f32,
    /// Raised-cosine fade-in / fade-out duration (ms) applied to clause boundaries.
    pub fade_ms: f32,
    /// Natural pause inserted after comma-like clause breaks (ms).
    pub comma_pause_ms: usize,
    /// Natural pause inserted after sentence-ending punctuation (ms).
    pub sentence_pause_ms: usize,
}

impl Default for ClauseAudioConfig {
    fn default() -> Self {
        Self {
            first_clause_max_chars: DEFAULT_FIRST_CLAUSE_MAX_CHARS,
            clause_max_chars: DEFAULT_CLAUSE_MAX_CHARS,
            min_clause_chars: MIN_FIRST_CLAUSE_MAX_CHARS,
            max_turn_text_tokens: 128,
            max_frames_per_clause: 150,
            silence_thresh_db: -42.0,
            edge_pad_ms: 25.0,
            fade_ms: 15.0,
            comma_pause_ms: 115,
            sentence_pause_ms: 180,
        }
    }
}

#[inline]
fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF
    )
}

#[inline]
fn is_ascii_word_interior(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '/' | '.' | ':' | '+' | '#' | '@' | '~')
}

#[inline]
fn is_zh_clause_punct(c: char) -> bool {
    matches!(c, '，' | '。' | '！' | '？' | '；')
}

#[inline]
fn is_sentence_end_punct(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '；' | '.' | '!' | '?' | ';')
}

/// Counts visible content characters (Hanzi + ASCII alphanumerics), ignoring whitespace and punctuation.
pub fn count_visible_chars(text: &str) -> usize {
    text.chars()
        .filter(|&c| is_cjk(c) || c.is_ascii_alphanumeric())
        .count()
}

/// Returns `true` when `accumulated` has reached a bilingual-safe clause boundary
/// without splitting English words, numbers, versions, file paths, or `host:port`.
pub fn should_cut_clause(accumulated: &str, is_first_clause: bool, cfg: ClauseAudioConfig) -> bool {
    if accumulated.contains('\u{FFFD}') {
        return false;
    }
    let trimmed = accumulated.trim_end();
    if trimmed.is_empty() {
        return false;
    }
    let vis = count_visible_chars(trimmed);
    let mut chars = trimmed.chars().rev();
    let Some(last) = chars.next() else {
        return false;
    };
    let prev = chars.next();

    // 1. Natural Chinese or safe Western punctuation once minimum visible length is reached.
    if vis >= cfg.min_clause_chars {
        if is_zh_clause_punct(last) {
            return true;
        }
        if matches!(last, ',' | '!' | '?' | ';') {
            // Avoid splitting numeric thousands like "1,000" if a digit precedes ','.
            if !(last == ',' && prev.is_some_and(|p| p.is_ascii_digit())) {
                return true;
            }
        }
        if last == '.' {
            // Never split on '.' inside filenames (`README.md`), versions (`3.12`), or decimals.
            if prev.is_some_and(is_cjk) {
                return true;
            }
        }
    }

    // 2. Soft character cap — prefer clean whitespace boundaries near the cap and avoid cutting
    // right after the first Hanzi of a new Chinese word (e.g. "2026-12-28 星 | 期一").
    let soft_cap = if is_first_clause {
        cfg.first_clause_max_chars
    } else {
        cfg.clause_max_chars
    };
    let ends_with_ws = accumulated.chars().last().is_some_and(char::is_whitespace);
    if ends_with_ws && vis >= cfg.min_clause_chars && vis >= soft_cap.saturating_sub(3) {
        return true;
    }
    if vis >= soft_cap {
        if ends_with_ws {
            return true;
        }
        if !is_ascii_word_interior(last) {
            let starts_new_cjk_word = is_cjk(last) && prev.is_some_and(|p| !is_cjk(p));
            let mid_weekday_word = trimmed.ends_with('星') || trimmed.ends_with("星期");
            if (!starts_new_cjk_word && !mid_weekday_word) || vis >= soft_cap.saturating_add(4) {
                return true;
            }
        }
        // Hard safety valve so an unpunctuated huge ASCII token cannot buffer indefinitely.
        if vis >= soft_cap.saturating_add(16) {
            return true;
        }
    }
    false
}

/// Splits a complete string into bilingual-safe clauses using the exact streaming boundary rule,
/// merging any tiny trailing fragment (`< min_clause_chars`) into the previous clause.
#[cfg(test)]
pub fn split_text_into_clauses(text: &str, cfg: ClauseAudioConfig) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut buf = String::new();
    let mut is_first = true;
    for ch in text.chars() {
        buf.push(ch);
        if should_cut_clause(&buf, is_first, cfg) {
            let s = buf.trim().to_string();
            if !s.is_empty() {
                out.push(s);
                is_first = false;
            }
            buf.clear();
        }
    }
    let rem = buf.trim().to_string();
    if !rem.is_empty() {
        if let Some(last) = out.last_mut()
            && count_visible_chars(&rem) < cfg.min_clause_chars
        {
            last.push_str(&rem);
        } else {
            out.push(rem);
        }
    }
    out
}

/// Computes natural inter-clause silence pause length in samples at `sample_rate`.
pub fn inter_clause_pause_samples(
    clause_text: &str,
    sample_rate: u32,
    cfg: ClauseAudioConfig,
) -> usize {
    let last = clause_text.trim_end().chars().last().unwrap_or('，');
    let ms = if is_sentence_end_punct(last) {
        cfg.sentence_pause_ms
    } else {
        cfg.comma_pause_ms
    };
    ((sample_rate as usize) * ms) / 1000
}

fn find_active_bounds(pcm: &[f32], sample_rate: u32, thresh_db: f32) -> Option<(usize, usize)> {
    let win = ((sample_rate as usize) / 100).max(16); // 10 ms RMS window
    if pcm.len() < win {
        return None;
    }
    let hop = (win / 2).max(1);
    let thresh_sq = 10.0_f32.powf(thresh_db / 10.0);
    let n_steps = (pcm.len() - win) / hop + 1;
    let mut first_active: Option<usize> = None;
    let mut last_active: Option<usize> = None;
    for i in 0..n_steps {
        let s = i * hop;
        let e = s + win;
        let energy: f32 = pcm[s..e].iter().map(|&x| x * x).sum::<f32>() / (win as f32);
        if energy > thresh_sq {
            if first_active.is_none() {
                first_active = Some(s);
            }
            last_active = Some(e);
        }
    }
    match (first_active, last_active) {
        (Some(a), Some(b)) if b > a => Some((a, b)),
        _ => None,
    }
}

/// Gently trims excess leading silence above `thresh_db`, preserving `pad_ms` safety margin.
pub fn trim_leading_silence(
    pcm: &[f32],
    sample_rate: u32,
    thresh_db: f32,
    pad_ms: f32,
) -> Vec<f32> {
    let pad = (((sample_rate as f32) * pad_ms) / 1000.0).round() as usize;
    if let Some((start, _)) = find_active_bounds(pcm, sample_rate, thresh_db) {
        let keep_from = start.saturating_sub(pad);
        pcm[keep_from..].to_vec()
    } else {
        pcm.to_vec()
    }
}

/// Gently trims excess trailing silence above `thresh_db`, preserving `pad_ms` safety margin.
pub fn trim_trailing_silence(
    pcm: &[f32],
    sample_rate: u32,
    thresh_db: f32,
    pad_ms: f32,
) -> Vec<f32> {
    let pad = (((sample_rate as f32) * pad_ms) / 1000.0).round() as usize;
    if let Some((_, end)) = find_active_bounds(pcm, sample_rate, thresh_db) {
        let keep_until = (end + pad).min(pcm.len());
        pcm[..keep_until].to_vec()
    } else {
        pcm.to_vec()
    }
}

/// Applies raised-cosine fade-in at the start of `pcm` (`fade_ms`, capped at 1/4 buffer length).
pub fn apply_cosine_fade_in(pcm: &mut [f32], sample_rate: u32, fade_ms: f32) {
    let n = ((((sample_rate as f32) * fade_ms) / 1000.0).round() as usize).min(pcm.len() / 4);
    if n <= 1 {
        return;
    }
    let denom = (n - 1) as f32;
    for (i, sample) in pcm.iter_mut().take(n).enumerate() {
        let t = (i as f32) / denom;
        let gain = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        *sample *= gain;
    }
}

/// Applies raised-cosine fade-out at the end of `pcm` (`fade_ms`, capped at 1/4 buffer length).
pub fn apply_cosine_fade_out(pcm: &mut [f32], sample_rate: u32, fade_ms: f32) {
    let len = pcm.len();
    let n = ((((sample_rate as f32) * fade_ms) / 1000.0).round() as usize).min(len / 4);
    if n <= 1 {
        return;
    }
    let denom = (n - 1) as f32;
    let start = len - n;
    for i in 0..n {
        let t = (i as f32) / denom;
        let gain = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
        pcm[start + i] *= gain;
    }
}

/// Applies complete clause post-processing (leading+trailing silence trim + cosine fades)
/// and stitches multiple clause PCM clips with natural punctuation pauses.
#[cfg(test)]
pub fn stitch_clause_pcms(
    clauses: &[String],
    pcms: &[Vec<f32>],
    sample_rate: u32,
    cfg: ClauseAudioConfig,
) -> Vec<f32> {
    let mut out = Vec::new();
    for (idx, (clause, raw)) in clauses.iter().zip(pcms.iter()).enumerate() {
        if raw.is_empty() {
            continue;
        }
        let lead = trim_leading_silence(raw, sample_rate, cfg.silence_thresh_db, cfg.edge_pad_ms);
        let mut trimmed =
            trim_trailing_silence(&lead, sample_rate, cfg.silence_thresh_db, cfg.edge_pad_ms);
        apply_cosine_fade_in(&mut trimmed, sample_rate, cfg.fade_ms);
        apply_cosine_fade_out(&mut trimmed, sample_rate, cfg.fade_ms);
        out.extend_from_slice(&trimmed);
        if idx + 1 < clauses.len() {
            let pause = inter_clause_pause_samples(clause, sample_rate, cfg);
            out.resize(out.len() + pause, 0.0);
        }
    }
    out
}

/// Streaming playback & barge-in flush queue for `SpeakMode::ClauseAudio`.
#[derive(Debug, Default)]
pub struct ClausePlaybackQueue {
    pcm_queue: VecDeque<f32>,
    pending_clauses: VecDeque<String>,
    pub text_turn_done: bool,
    pub active_clause_open: bool,
    pub emitted_clauses: usize,
    pub flushed_samples_total: usize,
}

impl ClausePlaybackQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_clause_text(&mut self, clause: String) {
        if !clause.is_empty() {
            self.pending_clauses.push_back(clause);
        }
    }

    pub fn pop_clause_text(&mut self) -> Option<String> {
        let c = self.pending_clauses.pop_front()?;
        self.emitted_clauses += 1;
        Some(c)
    }

    pub fn has_pending_clauses(&self) -> bool {
        !self.pending_clauses.is_empty()
    }

    pub fn push_pcm(&mut self, samples: &[f32]) {
        self.pcm_queue.extend(samples.iter().copied());
    }

    pub fn push_silence(&mut self, n_samples: usize) {
        self.pcm_queue
            .extend(std::iter::repeat_n(0.0_f32, n_samples));
    }

    pub fn queued_samples(&self) -> usize {
        self.pcm_queue.len()
    }

    pub fn pop_chunk(&mut self, max_samples: usize) -> Vec<f32> {
        let take = max_samples.min(self.pcm_queue.len());
        let mut out = Vec::with_capacity(take);
        for _ in 0..take {
            if let Some(s) = self.pcm_queue.pop_front() {
                out.push(s);
            }
        }
        out
    }

    pub fn is_turn_drained(&self) -> bool {
        self.text_turn_done
            && !self.active_clause_open
            && self.pending_clauses.is_empty()
            && self.pcm_queue.is_empty()
    }

    /// Immediately clears all unplayed PCM and pending clauses on `YIELD_BARGE_IN`.
    pub fn clear_on_barge_in(&mut self) -> usize {
        let dropped = self.pcm_queue.len();
        self.flushed_samples_total += dropped;
        self.pcm_queue.clear();
        self.pending_clauses.clear();
        self.active_clause_open = false;
        self.text_turn_done = true;
        dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilingual_clause_splitter_preserves_english_words_numbers_and_paths() {
        let cfg = ClauseAudioConfig::default();
        let cases = [
            // S01-S10 pure Chinese
            "嗯，明白啦！周末北京大概二十度左右，白天晒着太阳挺舒服的，晚上记得多带件薄外套哦。",
            "冲锋衣脏了最好别直接扔洗衣机强力甩干，容易把表面的防水涂层搓坏，用温水轻揉更稳妥。",
            // CS01-CS08 code-switching with tokens that must NEVER be split mid-word
            "请先用 git status 检查工作区，再把 README.md 提交到 main 分支。",
            "本地服务已经跑在 localhost:8765，用 curl 测试一下 /health 返回 200 就行。",
            "在 Python 3.12 里建议用 uv venv 创建独立环境，不要改系统 site-packages。",
            "先把 Docker 容器 logs 导出来，排查 503 错误是不是 upstream 超时导致的。",
            "按 Command+C 复制路径，再打开 pyproject.toml 把依赖版本升到 0.12.4。",
        ];
        let protected = [
            "git",
            "status",
            "README.md",
            "main",
            "localhost:8765",
            "curl",
            "/health",
            "Python",
            "3.12",
            "uv",
            "venv",
            "site-packages",
            "Docker",
            "logs",
            "503",
            "upstream",
            "Command+C",
            "pyproject.toml",
            "0.12.4",
        ];

        for text in cases {
            let clauses = split_text_into_clauses(text, cfg);
            assert!(!clauses.is_empty(), "empty clauses for {text}");
            let rejoined: String = clauses.join("");
            // Every protected token present in `text` must appear intact inside a single clause!
            for tok in protected {
                if text.contains(tok) {
                    assert!(
                        clauses.iter().any(|c| c.contains(tok)),
                        "protected token {tok:?} was split across clauses: {clauses:?}"
                    );
                }
            }
            assert_eq!(
                count_visible_chars(&rejoined),
                count_visible_chars(text),
                "visible character mismatch after split: {clauses:?}"
            );
        }
    }

    #[test]
    fn silence_trim_and_cosine_stitching_has_zero_clicks() {
        let sr = 24_000_u32;
        let cfg = ClauseAudioConfig::default();
        let make_tone = |freq: f32, dur_ms: usize| -> Vec<f32> {
            let n_pad = (sr as usize * 250) / 1000; // 250 ms leading/trailing silence
            let n_tone = (sr as usize * dur_ms) / 1000;
            let mut v = vec![0.0_f32; n_pad];
            for i in 0..n_tone {
                let t = (i as f32) / (sr as f32);
                v.push(0.25 * (2.0 * std::f32::consts::PI * freq * t).sin());
            }
            v.extend(std::iter::repeat_n(0.0_f32, n_pad));
            v
        };

        let clauses = vec!["第一句先讲重点，".to_string(), "第二句收尾。".to_string()];
        let pcms = vec![make_tone(220.0, 400), make_tone(330.0, 400)];
        let stitched = stitch_clause_pcms(&clauses, &pcms, sr, cfg);

        // Excess 250ms*4 = 1000ms silence trimmed down to ~25ms margins + 115ms pause
        let expected_max = (sr as usize * 1150) / 1000;
        let expected_min = (sr as usize * 850) / 1000;
        assert!(
            stitched.len() >= expected_min && stitched.len() <= expected_max,
            "unexpected stitched len {} (expected {}..={})",
            stitched.len(),
            expected_min,
            expected_max
        );
        // Smooth start and end (cosine fade -> ~0.0 at edges, no pop)
        assert!(stitched[0].abs() < 1e-4);
        assert!(stitched[stitched.len() - 1].abs() < 1e-4);
    }

    #[test]
    fn barge_in_flushes_clause_queue_immediately() {
        let mut q = ClausePlaybackQueue::new();
        q.push_clause_text("第一分句，".to_string());
        q.push_clause_text("第二分句。".to_string());
        q.active_clause_open = true;
        q.push_pcm(&vec![0.1_f32; 7680]); // 320 ms queued

        let chunk0 = q.pop_chunk(3840);
        assert_eq!(chunk0.len(), 3840);
        assert_eq!(q.queued_samples(), 3840);
        assert!(!q.is_turn_drained());

        let dropped = q.clear_on_barge_in();
        assert_eq!(dropped, 3840);
        assert_eq!(q.queued_samples(), 0);
        assert!(q.pop_clause_text().is_none());
        assert!(q.is_turn_drained());
    }

    #[test]
    fn clause_splitter_prefers_whitespace_near_cap_and_avoids_splitting_cjk_word_start() {
        let cfg = ClauseAudioConfig::default();
        for text in [
            "你好！当前时间是 2026-12-28 星期一 15:26。",
            "当前是2026年12月28日星期一，时间15:57。",
            "今天是 2026 年 12 月 28 日，星期一。",
            "今天是2026年12月28日星期一。",
        ] {
            let clauses = split_text_into_clauses(text, cfg);
            assert!(
                clauses.iter().any(|c| c.contains("星期一")),
                "must not split 星期一 across clauses for {text:?}: {clauses:?}"
            );
            assert!(
                clauses.iter().any(|c| c.contains("2026")),
                "must not split year 2026 across clauses for {text:?}: {clauses:?}"
            );
            assert!(
                !clauses
                    .iter()
                    .any(|c| c.ends_with('星') || c.ends_with("星期")),
                "must not cut mid-weekday in {text:?}: {clauses:?}"
            );
        }
    }
}
