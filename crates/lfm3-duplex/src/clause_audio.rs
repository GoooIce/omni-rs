//! Bilingual-safe short-clause splitter, smooth silence-trimmed PCM stitching,
//! and streaming playback queue for `SpeakMode::ClauseAudio` (`M3` single-weight dual-mode).

use std::{collections::VecDeque, time::Instant};

use burn::tensor::Tensor;
use omni_lfm3::{SpeechSynthStream, TextCache};
use serde::{Deserialize, Serialize};

use crate::{
    error::{DuplexError, Result},
    execution_harness::ExecutionHarness,
    p1a_stepper::{CompletedClauseStats, P1aTurnTtfa},
    protocol::{AUDIO_OUT_FRAMES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK},
};

/// Official LFM3-Omni single-speaker Chinese female `audio` mode TTS prompt.
pub const P1A_OFFICIAL_AUDIO_TTS_SYSTEM_PROMPT: &str =
    "Perform TTS in Chinese using a female voice.";
/// Default soft visible-character budget for the first clause (`ClauseAudio` TTFA: `10–14` chars).
pub const DEFAULT_FIRST_CLAUSE_MAX_CHARS: usize = 12;
/// Default soft visible-character budget for subsequent clauses (local 2B prosodic phrase: `24–30` chars).
pub const DEFAULT_CLAUSE_MAX_CHARS: usize = 28;
/// Default soft visible-character budget for the first clause in foreground `Model escalation`.
pub const DEFAULT_ESCALATION_FIRST_CLAUSE_MAX_CHARS: usize = 14;
/// Default soft visible-character budget for subsequent clauses in foreground `Model escalation` (`28–36` chars).
pub const DEFAULT_ESCALATION_CLAUSE_MAX_CHARS: usize = 32;
/// Minimum visible characters before punctuation triggers the first clause (prevents 2-char micro-cuts).
pub const DEFAULT_MIN_FIRST_CLAUSE_CHARS: usize = 4;
/// Minimum visible characters before punctuation triggers subsequent clauses.
pub const DEFAULT_MIN_CLAUSE_CHARS: usize = 6;
/// Minimum allowed visible-character budget for the first clause.
pub const MIN_FIRST_CLAUSE_MAX_CHARS: usize = 6;
/// Minimum allowed visible-character budget for subsequent clauses.
pub const MIN_CLAUSE_MAX_CHARS: usize = 8;
/// Upper safety cap for clause visible-character budgets.
pub const MAX_CLAUSE_MAX_CHARS: usize = 256;
/// Default natural intra-sentence comma pause (`95–115 ms`).
pub const DEFAULT_COMMA_PAUSE_MS: usize = 105;
/// Default natural sentence-ending breath pause (`240–280 ms`).
pub const DEFAULT_SENTENCE_PAUSE_MS: usize = 260;
/// Configurable upper safety cap for inter-clause pauses (`ms`).
pub const MAX_INTER_CLAUSE_PAUSE_MS: usize = 600;
/// Default raised-cosine crossfade duration (`ms`) when handing off filler audio into first reply clause.
pub const DEFAULT_FILLER_CROSSFADE_MS: f32 = 40.0;
/// Target RMS level (`dBFS`) for low-level comfort noise replacing digital-zero inter-clause gaps.
pub(crate) const COMFORT_NOISE_TARGET_DBFS: f32 = -60.0;
/// Raised-cosine edge fade duration (`ms`) on each comfort-noise pause boundary.
pub(crate) const COMFORT_NOISE_EDGE_FADE_MS: f32 = 10.0;
/// Maximum per-clause RMS alignment gain magnitude (`±3.0 dB`) to preserve natural prosody.
pub(crate) const MAX_CLAUSE_RMS_GAIN_DB: f32 = 3.0;
/// Safe peak amplitude ceiling after per-clause RMS smoothing to prevent clipping.
pub(crate) const CLAUSE_RMS_PEAK_CEILING: f32 = 0.96;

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
    /// Configurable upper bound applied to inter-clause pauses (ms).
    #[serde(default = "default_max_pause_ms")]
    pub max_pause_ms: usize,
}

fn default_max_pause_ms() -> usize {
    MAX_INTER_CLAUSE_PAUSE_MS
}

impl Default for ClauseAudioConfig {
    fn default() -> Self {
        Self {
            first_clause_max_chars: DEFAULT_FIRST_CLAUSE_MAX_CHARS,
            clause_max_chars: DEFAULT_CLAUSE_MAX_CHARS,
            min_clause_chars: DEFAULT_MIN_CLAUSE_CHARS,
            max_turn_text_tokens: 128,
            max_frames_per_clause: 150,
            silence_thresh_db: -42.0,
            edge_pad_ms: 25.0,
            fade_ms: 15.0,
            comma_pause_ms: DEFAULT_COMMA_PAUSE_MS,
            sentence_pause_ms: DEFAULT_SENTENCE_PAUSE_MS,
            max_pause_ms: MAX_INTER_CLAUSE_PAUSE_MS,
        }
    }
}

/// Shared pure-function clause-splitting policy unifying `ClauseAudio` (local 2B) and
/// `SpokenClauseSplitter` (foreground `Model escalation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClauseSplitPolicy {
    pub first_clause_max_chars: usize,
    pub clause_max_chars: usize,
    pub min_first_clause_chars: usize,
    pub min_clause_chars: usize,
    pub allow_newline_strong_break: bool,
}

impl ClauseSplitPolicy {
    pub fn from_clause_audio_config(cfg: ClauseAudioConfig) -> Self {
        Self {
            first_clause_max_chars: cfg.first_clause_max_chars.max(MIN_FIRST_CLAUSE_MAX_CHARS),
            clause_max_chars: cfg.clause_max_chars.max(MIN_CLAUSE_MAX_CHARS),
            min_first_clause_chars: cfg
                .min_clause_chars
                .clamp(4, DEFAULT_MIN_FIRST_CLAUSE_CHARS),
            min_clause_chars: cfg.min_clause_chars.max(4),
            allow_newline_strong_break: false,
        }
    }

    pub fn escalation_default() -> Self {
        Self {
            first_clause_max_chars: DEFAULT_ESCALATION_FIRST_CLAUSE_MAX_CHARS,
            clause_max_chars: DEFAULT_ESCALATION_CLAUSE_MAX_CHARS,
            min_first_clause_chars: DEFAULT_MIN_FIRST_CLAUSE_CHARS,
            min_clause_chars: DEFAULT_MIN_CLAUSE_CHARS,
            allow_newline_strong_break: true,
        }
    }

    /// Minimum visible chars before a comma triggers a flush on subsequent clauses,
    /// allowing short comma-separated sub-clauses to merge into one natural breath group.
    #[inline]
    pub fn subsequent_comma_min_chars(self) -> usize {
        (self.clause_max_chars / 2).max(self.min_clause_chars)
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
fn is_zh_strong_punct(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '；')
}

#[inline]
fn is_zh_soft_punct(c: char) -> bool {
    matches!(c, '，' | '：')
}

#[inline]
fn is_sentence_end_punct(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '；' | '.' | '!' | '?' | ';')
}

/// Returns `true` if `trimmed` ends with a Chinese function word, preposition, conjunction,
/// or incomplete weekday prefix where cutting would break prosody.
pub fn ends_with_prohibited_zh_boundary(trimmed: &str) -> bool {
    ends_with_prohibited_zh_boundary_with_harness(trimmed, &ExecutionHarness::shared_default())
}

/// Harness-backed variant of [`ends_with_prohibited_zh_boundary`].
pub fn ends_with_prohibited_zh_boundary_with_harness(
    trimmed: &str,
    harness: &ExecutionHarness,
) -> bool {
    harness.ends_with_prohibited_zh_boundary(trimmed)
}

#[inline]
fn is_zh_unit_first_char(c: char) -> bool {
    matches!(
        c,
        '度' | '年'
            | '月'
            | '日'
            | '号'
            | '点'
            | '分'
            | '秒'
            | '时'
            | '天'
            | '周'
            | '岁'
            | '元'
            | '块'
            | '角'
            | '毛'
            | '米'
            | '厘'
            | '毫'
            | '千'
            | '百'
            | '万'
            | '亿'
            | '克'
            | '斤'
            | '两'
            | '吨'
            | '升'
            | '个'
            | '次'
            | '倍'
            | '成'
            | '折'
            | '条'
            | '步'
            | '种'
            | '套'
            | '件'
            | '份'
            | '家'
            | '名'
            | '位'
            | '人'
            | '台'
            | '辆'
            | '页'
            | '行'
            | '字'
            | '句'
            | '层'
            | '楼'
            | '级'
            | '届'
            | '期'
            | '轮'
            | '组'
            | '项'
            | '张'
            | '本'
            | '支'
            | '根'
            | '颗'
            | '粒'
            | '杯'
            | '瓶'
            | '碗'
            | '盘'
            | '盒'
            | '袋'
            | '箱'
            | '包'
            | '小'
            | '公'
            | '摄'
            | '华'
            | '平'
            | '立'
            | '兆'
            | '吉'
            | '赫'
            | '帧'
            | '瓦'
            | '伏'
            | '安'
    )
}

#[inline]
fn is_zh_two_char_unit_lead(c: char) -> bool {
    matches!(
        c,
        '分' | '小' | '公' | '厘' | '毫' | '摄' | '华' | '平' | '立'
    )
}

/// Returns `true` when cutting between `prev` and `next` would tear apart a number+unit pair
/// (e.g. `160ms`, `24kHz`, `20°C`, `85%`, `20度`, `30分钟`, `100元`) or an ASCII token.
pub fn is_unbreakable_token_pair(prev: char, next: char) -> bool {
    if is_ascii_word_interior(prev) && is_ascii_word_interior(next) {
        return true;
    }
    if (prev.is_ascii_digit() || prev == '.')
        && (matches!(next, '%' | '％' | '°' | '℃' | '℉') || is_zh_unit_first_char(next))
    {
        return true;
    }
    if prev == '°' && matches!(next, 'C' | 'c' | 'F' | 'f') {
        return true;
    }
    false
}

/// Counts visible content characters (Hanzi + ASCII alphanumerics), ignoring whitespace and punctuation.
pub fn count_visible_chars(text: &str) -> usize {
    text.chars()
        .filter(|&c| is_cjk(c) || c.is_ascii_alphanumeric())
        .count()
}

fn is_safe_soft_cap_prefix(
    trimmed: &str,
    next_char: Option<char>,
    harness: &ExecutionHarness,
) -> bool {
    let mut chars = trimmed.chars().rev();
    let Some(last) = chars.next() else {
        return false;
    };
    let prev = chars.next();

    if harness.ends_with_prohibited_zh_boundary(trimmed) {
        return false;
    }
    if let Some(next) = next_char {
        if is_unbreakable_token_pair(last, next) {
            return false;
        }
        // Keep two-character Chinese units following digits intact (e.g. "30分|钟", "2小|时").
        if prev.is_some_and(|p| p.is_ascii_digit())
            && is_zh_two_char_unit_lead(last)
            && is_cjk(next)
        {
            return false;
        }
        return true;
    }

    // No lookahead available (token-by-token streaming): avoid ending on any ASCII token interior
    // (including digits that might precede a unit), avoid cutting right after the first char of
    // a new CJK word or a 2-char Chinese unit after digits.
    if is_ascii_word_interior(last) {
        return false;
    }
    if prev.is_some_and(|p| p.is_ascii_digit()) && is_zh_two_char_unit_lead(last) {
        return false;
    }
    let starts_new_cjk_word = is_cjk(last) && prev.is_some_and(|p| !is_cjk(p));
    !starts_new_cjk_word
}

/// Shared pure-function streaming split finder used by `SpokenClauseSplitter` (and aligned with
/// `should_cut_clause`). Returns the byte offset of the earliest clean clause boundary in `text`,
/// respecting:
/// - Compact first clause (`first_clause_max_chars`, no `< 4`-char micro-cuts on strong punct);
/// - Prosodic phrase merging on subsequent clauses (delaying comma cuts until half the phrase budget);
/// - Hard bans on splitting Chinese function words/conjunctions, English/code-switching tokens,
///   number+unit pairs, and unclosed inline Markdown/LaTeX markup.
pub fn find_clause_split_byte(
    text: &str,
    is_first_clause: bool,
    policy: ClauseSplitPolicy,
) -> Option<usize> {
    find_clause_split_byte_with_harness(
        text,
        is_first_clause,
        policy,
        &ExecutionHarness::shared_default(),
    )
}

/// Harness-backed variant of [`find_clause_split_byte`], applying `harness`'s Chinese
/// prohibited boundary suffixes while evaluating `policy`.
pub fn find_clause_split_byte_with_harness(
    text: &str,
    is_first_clause: bool,
    policy: ClauseSplitPolicy,
    harness: &ExecutionHarness,
) -> Option<usize> {
    if text.contains('\u{FFFD}') {
        return None;
    }

    let min_strong = if is_first_clause {
        policy.min_first_clause_chars
    } else {
        policy.min_clause_chars
    };
    let min_soft = if is_first_clause {
        policy.min_first_clause_chars
    } else {
        policy.subsequent_comma_min_chars()
    };
    let soft_max = if is_first_clause {
        policy.first_clause_max_chars
    } else {
        policy.clause_max_chars
    };

    let mut visible = 0usize;
    let mut last_soft_break: Option<usize> = None;
    let mut last_space_break: Option<usize> = None;
    let mut last_safe_cjk_break: Option<usize> = None;
    let mut dollar_count = 0usize;
    let mut open_bracket = false;
    let mut prev_char: Option<char> = None;

    let mut iter = text.char_indices().peekable();
    while let Some((byte_idx, ch)) = iter.next() {
        let end_idx = byte_idx + ch.len_utf8();
        let next_char = iter.peek().map(|&(_, c)| c);

        if ch == '$' {
            dollar_count += 1;
        } else if ch == '[' {
            open_bracket = true;
        } else if ch == ')' && open_bracket {
            open_bracket = false;
        }
        let inside_unclosed_markup = (dollar_count % 2 == 1) || open_bracket;

        if is_cjk(ch) || ch.is_ascii_alphanumeric() {
            visible += 1;
        }

        if !inside_unclosed_markup {
            let is_strong = is_zh_strong_punct(ch)
                || matches!(ch, '!' | '?' | ';')
                || (ch == '.' && prev_char.is_some_and(is_cjk))
                || (policy.allow_newline_strong_break && ch == '\n');
            if is_strong && visible >= min_strong {
                return Some(end_idx);
            }

            let is_comma_like = is_zh_soft_punct(ch)
                || (ch == ',' && !prev_char.is_some_and(|p| p.is_ascii_digit()))
                || (ch == ':'
                    && !prev_char.is_some_and(|p| p.is_ascii_alphanumeric())
                    && !next_char.is_some_and(|n| n.is_ascii_alphanumeric()));
            if is_comma_like {
                if visible >= min_soft {
                    return Some(end_idx);
                }
                if visible >= policy.min_first_clause_chars {
                    last_soft_break = Some(end_idx);
                }
            } else if ch == '、' && visible >= policy.min_first_clause_chars {
                last_soft_break = Some(end_idx);
            }

            if ch == ' ' && visible >= soft_max / 2 {
                let prefix = text[..byte_idx].trim_end();
                if !prefix.is_empty()
                    && !harness.ends_with_prohibited_zh_boundary(prefix)
                    && !prefix
                        .chars()
                        .last()
                        .is_some_and(|p| next_char.is_some_and(|n| is_unbreakable_token_pair(p, n)))
                {
                    last_space_break = Some(end_idx);
                }
            }

            if visible >= soft_max.saturating_sub(4) && is_cjk(ch) {
                let prefix = text[..end_idx].trim_end();
                if is_safe_soft_cap_prefix(prefix, next_char, harness) {
                    last_safe_cjk_break = Some(end_idx);
                }
            }
        }

        if visible >= soft_max {
            if let Some(sb) = last_soft_break {
                return Some(sb);
            }
            if let Some(sp) = last_space_break {
                return Some(sp);
            }
            if !inside_unclosed_markup {
                let prefix = text[..end_idx].trim_end();
                if is_safe_soft_cap_prefix(prefix, next_char, harness) {
                    return Some(end_idx);
                }
                if visible >= soft_max.saturating_add(6)
                    && let Some(cb) = last_safe_cjk_break
                {
                    return Some(cb);
                }
            }
            if visible >= soft_max.saturating_add(if inside_unclosed_markup { 24 } else { 16 }) {
                return Some(end_idx);
            }
        }

        prev_char = Some(ch);
    }
    None
}

/// Returns `true` when `accumulated` has reached a bilingual-safe clause boundary
/// without splitting Chinese function words/conjunctions, English words, numbers+units,
/// versions, file paths, or `host:port`.
pub fn should_cut_clause(accumulated: &str, is_first_clause: bool, cfg: ClauseAudioConfig) -> bool {
    should_cut_clause_with_harness(
        accumulated,
        is_first_clause,
        cfg,
        &ExecutionHarness::shared_default(),
    )
}

/// Harness-backed variant of [`should_cut_clause`], evaluating Chinese prohibited boundary
/// suffixes from `harness` alongside `cfg`.
pub fn should_cut_clause_with_harness(
    accumulated: &str,
    is_first_clause: bool,
    cfg: ClauseAudioConfig,
    harness: &ExecutionHarness,
) -> bool {
    if accumulated.contains('\u{FFFD}') {
        return false;
    }
    let trimmed = accumulated.trim_end();
    if trimmed.is_empty() {
        return false;
    }
    let mut policy = ClauseSplitPolicy::from_clause_audio_config(cfg);
    policy.min_first_clause_chars = harness
        .clause_audio()
        .min_first_clause_chars
        .min(policy.first_clause_max_chars);
    let vis = count_visible_chars(trimmed);
    let mut chars = trimmed.chars().rev();
    let Some(last) = chars.next() else {
        return false;
    };
    let prev = chars.next();

    let min_strong = if is_first_clause {
        policy.min_first_clause_chars
    } else {
        policy.min_clause_chars
    };
    let min_soft = if is_first_clause {
        policy.min_first_clause_chars
    } else {
        policy.subsequent_comma_min_chars()
    };

    // 1. Natural strong sentence punctuation once minimum visible length is reached.
    if vis >= min_strong {
        if is_zh_strong_punct(last) || matches!(last, '!' | '?' | ';') {
            return true;
        }
        if last == '.' && prev.is_some_and(is_cjk) {
            return true;
        }
    }

    // 2. Soft comma/colon breaks: fast on first clause for TTFA, merged into full prosodic
    //    phrases on subsequent clauses (`vis >= clause_max_chars / 2`).
    if vis >= min_soft {
        if is_zh_soft_punct(last) {
            return true;
        }
        if last == ',' && !prev.is_some_and(|p| p.is_ascii_digit()) {
            return true;
        }
        if last == ':' && !prev.is_some_and(|p| p.is_ascii_alphanumeric()) {
            return true;
        }
    }

    // 3. Soft character cap — prefer clean whitespace boundaries near the cap while respecting
    //    prohibited Chinese function-word endings, ASCII tokens, and number+unit boundaries.
    let soft_cap = if is_first_clause {
        policy.first_clause_max_chars
    } else {
        policy.clause_max_chars
    };
    let ends_with_ws = accumulated.chars().last().is_some_and(char::is_whitespace);
    if ends_with_ws
        && vis >= policy.min_first_clause_chars
        && vis >= soft_cap.saturating_sub(3)
        && !harness.ends_with_prohibited_zh_boundary(trimmed)
        && !last.is_ascii_digit()
    {
        return true;
    }
    if vis >= soft_cap {
        if ends_with_ws
            && !harness.ends_with_prohibited_zh_boundary(trimmed)
            && !last.is_ascii_digit()
        {
            return true;
        }
        if is_safe_soft_cap_prefix(trimmed, None, harness) {
            return true;
        }
        // Gentle overflow valve if a prohibited word or CJK word start sits right at soft_cap.
        if !is_ascii_word_interior(last)
            && !harness.ends_with_prohibited_zh_boundary(trimmed)
            && vis >= soft_cap.saturating_add(4)
        {
            return true;
        }
        // Hard safety valve so an unpunctuated huge ASCII token cannot buffer indefinitely.
        if vis >= soft_cap.saturating_add(16) {
            return true;
        }
    }
    false
}

/// Pure-function convenience wrapper driving [`should_cut_clause_with_harness`] directly from
/// a single `&ExecutionHarness` reference.
pub fn should_cut_clause_for_harness(
    accumulated: &str,
    is_first_clause: bool,
    harness: &ExecutionHarness,
) -> bool {
    should_cut_clause_with_harness(
        accumulated,
        is_first_clause,
        harness.clause_audio_config(),
        harness,
    )
}

/// Harness-backed variant of [`inter_clause_pause_samples`].
pub fn inter_clause_pause_samples_with_harness(
    clause_text: &str,
    sample_rate: u32,
    harness: &ExecutionHarness,
) -> usize {
    inter_clause_pause_samples(clause_text, sample_rate, harness.clause_audio_config())
}

/// Splits a complete string into bilingual-safe clauses using the exact streaming boundary rule
/// governed by `harness`, merging any tiny trailing fragment (`< min_clause_chars`) into the
/// previous clause.
pub fn split_text_into_clauses_with_harness(
    text: &str,
    cfg: ClauseAudioConfig,
    harness: &ExecutionHarness,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut buf = String::new();
    let mut is_first = true;
    for ch in text.chars() {
        buf.push(ch);
        if should_cut_clause_with_harness(&buf, is_first, cfg, harness) {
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

/// Splits a complete string into bilingual-safe clauses using the exact streaming boundary rule,
/// merging any tiny trailing fragment (`< min_clause_chars`) into the previous clause.
#[cfg(test)]
pub fn split_text_into_clauses(text: &str, cfg: ClauseAudioConfig) -> Vec<String> {
    split_text_into_clauses_with_harness(text, cfg, &ExecutionHarness::shared_default())
}

/// Computes natural inter-clause silence pause length in samples at `sample_rate`,
/// distinguishing light intra-sentence comma breaks (`comma_pause_ms`, default `105 ms`) from
/// full sentence-ending breath pauses (`sentence_pause_ms`, default `260 ms`), clamped by
/// `cfg.max_pause_ms`.
pub fn inter_clause_pause_samples(
    clause_text: &str,
    sample_rate: u32,
    cfg: ClauseAudioConfig,
) -> usize {
    let last = clause_text.trim_end().chars().last().unwrap_or('，');
    let raw_ms = if is_sentence_end_punct(last) {
        cfg.sentence_pause_ms
    } else {
        cfg.comma_pause_ms
    };
    let cap = if cfg.max_pause_ms == 0 {
        MAX_INTER_CLAUSE_PAUSE_MS
    } else {
        cfg.max_pause_ms
    };
    let ms = raw_ms.min(cap);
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

/// Trims trailing silence on the final flushed piece of a streaming clause.
///
/// When `started_pcm` is `true` (active speech was already emitted in earlier streaming chunks)
/// and the final codec flush contains no active speech above `thresh_db`, keeps at most
/// `fade_ms` samples for a click-free fade-out instead of dumping ~140 ms of digital zeros.
pub(crate) fn trim_streaming_clause_tail(
    pcm: &[f32],
    sample_rate: u32,
    thresh_db: f32,
    pad_ms: f32,
    started_pcm: bool,
    fade_ms: f32,
) -> Vec<f32> {
    let pad = (((sample_rate as f32) * pad_ms) / 1000.0).round() as usize;
    if let Some((_, end)) = find_active_bounds(pcm, sample_rate, thresh_db) {
        let keep_until = (end + pad).min(pcm.len());
        pcm[..keep_until].to_vec()
    } else if started_pcm {
        let keep = ((((sample_rate as f32) * fade_ms) / 1000.0).round() as usize)
            .max(16)
            .min(pcm.len());
        pcm[..keep].to_vec()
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

/// Blends the trailing `crossfade_ms` window of `tail` (e.g. a preempted filler chunk) into the
/// opening of `head` (e.g. the first real reply clause) with complementary raised-cosine gains so
/// the filler-to-reply handoff has zero silence cliff or click. Returns the number of samples
/// crossfaded.
pub fn crossfade_pcm_transition(
    tail: &[f32],
    head: &mut [f32],
    sample_rate: u32,
    crossfade_ms: f32,
) -> usize {
    if head.is_empty() {
        return 0;
    }
    let requested = (((sample_rate as f32) * crossfade_ms) / 1000.0).round() as usize;
    let n = requested.min(tail.len()).min(head.len());
    if n <= 1 {
        apply_cosine_fade_in(head, sample_rate, crossfade_ms.min(20.0));
        return 0;
    }
    let tail_slice = &tail[tail.len() - n..];
    let denom = (n - 1) as f32;
    for i in 0..n {
        let t = (i as f32) / denom;
        let fade_out = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
        let fade_in = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        head[i] = (tail_slice[i] * fade_out + head[i] * fade_in).clamp(-1.0, 1.0);
    }
    n
}

/// Deterministic SplitMix64 PRNG for zero-dependency comfort-noise generation.
#[inline]
fn next_splitmix64_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Map upper 24 bits into [-1.0, 1.0].
    let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

/// Generates a deterministic low-level comfort-noise pause (`~-60 dBFS`, gentle 1st-order low-pass
/// smoothing, `10 ms` cosine edge fades) to replace digital-zero inter-clause silence gaps.
///
/// Guarantees:
/// - No interior `>= 30 ms` run of exact `0.0_f32` samples (`zero_gap_count -> 0`);
/// - Overall RMS `~ -60 dBFS` (strictly well below the `-42 dBFS` silence threshold so it never
///   triggers VAD, barge-in, or `LiveEchoGuard` artifacts);
/// - Smooth zero-crossing endpoints with zero clicks or clipping.
pub(crate) fn generate_comfort_noise_pause(
    n_samples: usize,
    sample_rate: u32,
    seed: u64,
) -> Vec<f32> {
    if n_samples == 0 {
        return Vec::new();
    }
    let mut rng_state = seed ^ 0xA076_1D64_78BD_642F;
    let mut buf = Vec::with_capacity(n_samples);
    let alpha = 0.28_f32;
    let mut lp = 0.0_f32;
    let mut mean = 0.0_f64;
    for _ in 0..n_samples {
        let white = next_splitmix64_f32(&mut rng_state);
        lp = alpha * white + (1.0 - alpha) * lp;
        buf.push(lp);
        mean += f64::from(lp);
    }
    let dc = (mean / (n_samples as f64)) as f32;
    let mut energy = 0.0_f64;
    for s in &mut buf {
        *s -= dc;
        energy += f64::from(*s) * f64::from(*s);
    }
    let rms = ((energy / (n_samples as f64)).sqrt() as f32).max(1e-9);
    let target_rms = 10.0_f32.powf(COMFORT_NOISE_TARGET_DBFS / 20.0); // ~0.001 (-60 dBFS)
    let scale = target_rms / rms;
    let peak_cap = target_rms * 3.5; // ~-49 dBFS ceiling, strictly below -42 dBFS
    for s in &mut buf {
        *s = (*s * scale).clamp(-peak_cap, peak_cap);
    }
    apply_cosine_fade_in(&mut buf, sample_rate, COMFORT_NOISE_EDGE_FADE_MS);
    apply_cosine_fade_out(&mut buf, sample_rate, COMFORT_NOISE_EDGE_FADE_MS);
    buf
}

/// Computes active speech RMS over 10 ms windows above `thresh_db`, falling back to overall RMS
/// if speech energy is faint but non-silent (`> -50 dBFS`).
pub(crate) fn active_speech_rms(pcm: &[f32], sample_rate: u32, thresh_db: f32) -> Option<f32> {
    if pcm.is_empty() {
        return None;
    }
    let win = ((sample_rate as usize) / 100).max(16);
    let thresh_sq = 10.0_f32.powf(thresh_db / 10.0);
    let mut active_energy = 0.0_f64;
    let mut active_count = 0usize;
    if pcm.len() >= win {
        let hop = (win / 2).max(1);
        let n_steps = (pcm.len() - win) / hop + 1;
        for i in 0..n_steps {
            let s = i * hop;
            let e = s + win;
            let sum_sq: f64 = pcm[s..e].iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let mean_sq = (sum_sq / (win as f64)) as f32;
            if mean_sq > thresh_sq {
                active_energy += sum_sq;
                active_count += win;
            }
        }
    }
    if active_count > 0 {
        return Some((active_energy / (active_count as f64)).sqrt() as f32);
    }
    let total_sq: f64 = pcm.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let overall_rms = (total_sq / (pcm.len() as f64)).sqrt() as f32;
    let floor = 10.0_f32.powf(-50.0 / 20.0);
    (overall_rms > floor).then_some(overall_rms)
}

/// Applies a bounded gain to `pcm` while enforcing a smooth safe peak ceiling (`<= 0.96`).
fn apply_gain_with_peak_ceiling(pcm: &mut [f32], gain: f32) -> f32 {
    if pcm.is_empty() {
        return gain;
    }
    let peak = pcm.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    let effective_gain = if peak > 1e-6 && peak * gain > CLAUSE_RMS_PEAK_CEILING {
        CLAUSE_RMS_PEAK_CEILING / peak
    } else {
        gain
    };
    if (effective_gain - 1.0).abs() > 1e-4 {
        for s in pcm.iter_mut() {
            *s = (*s * effective_gain).clamp(-CLAUSE_RMS_PEAK_CEILING, CLAUSE_RMS_PEAK_CEILING);
        }
    } else if peak > CLAUSE_RMS_PEAK_CEILING {
        let cap_scale = CLAUSE_RMS_PEAK_CEILING / peak;
        for s in pcm.iter_mut() {
            *s = (*s * cap_scale).clamp(-CLAUSE_RMS_PEAK_CEILING, CLAUSE_RMS_PEAK_CEILING);
        }
    }
    effective_gain
}

/// Per-turn gentle clause-level RMS smoother.
///
/// Anchors to the first clause's active speech RMS (with gentle sliding EMA update across clauses),
/// softly pulls subsequent clauses toward the turn target RMS within a strict `±3.0 dB` bound,
/// locks gain per clause so loudness never steps mid-clause, and enforces a `<= 0.96` peak ceiling.
#[derive(Clone, Debug)]
pub(crate) struct ClauseRmsSmoother {
    turn_target_rms: Option<f32>,
    active_clause_gain: f32,
    active_clause_sq_sum: f64,
    active_clause_samples: usize,
}

impl Default for ClauseRmsSmoother {
    fn default() -> Self {
        Self {
            turn_target_rms: None,
            active_clause_gain: 1.0,
            active_clause_sq_sum: 0.0,
            active_clause_samples: 0,
        }
    }
}

impl ClauseRmsSmoother {
    pub(crate) fn reset(&mut self) {
        self.turn_target_rms = None;
        self.active_clause_gain = 1.0;
        self.active_clause_sq_sum = 0.0;
        self.active_clause_samples = 0;
    }

    fn accumulate_active_energy(&mut self, pcm: &[f32], sample_rate: u32) {
        if let Some(rms) = active_speech_rms(pcm, sample_rate, -42.0) {
            let n = pcm.len();
            self.active_clause_sq_sum += f64::from(rms) * f64::from(rms) * (n as f64);
            self.active_clause_samples += n;
        }
    }

    /// Starts a new clause using its initial active PCM piece, locking a bounded `±3.0 dB` gain
    /// for the entire clause and returning the applied linear gain.
    pub(crate) fn begin_clause_and_smooth(&mut self, pcm: &mut [f32], sample_rate: u32) -> f32 {
        self.active_clause_sq_sum = 0.0;
        self.active_clause_samples = 0;
        let measured = active_speech_rms(pcm, sample_rate, -42.0);
        let desired_gain = match (self.turn_target_rms, measured) {
            (None, Some(rms)) => {
                self.turn_target_rms = Some(rms);
                1.0
            }
            (Some(target), Some(rms)) if rms > 1e-6 => {
                let delta_db = 20.0 * (target / rms).log10();
                // Pull 75% of deviation toward the turn reference while clamping to ±3.0 dB.
                let applied_db =
                    (delta_db * 0.75).clamp(-MAX_CLAUSE_RMS_GAIN_DB, MAX_CLAUSE_RMS_GAIN_DB);
                10.0_f32.powf(applied_db / 20.0)
            }
            _ => 1.0,
        };
        self.active_clause_gain = desired_gain;
        let applied = apply_gain_with_peak_ceiling(pcm, desired_gain);
        self.accumulate_active_energy(pcm, sample_rate);
        applied
    }

    /// Applies the locked per-clause gain to subsequent streaming pieces of the same clause.
    pub(crate) fn continue_clause_piece(&mut self, pcm: &mut [f32], sample_rate: u32) {
        let _ = apply_gain_with_peak_ceiling(pcm, self.active_clause_gain);
        self.accumulate_active_energy(pcm, sample_rate);
    }

    /// Commits the finished clause's post-smoothed active RMS into the turn sliding target.
    pub(crate) fn finish_clause(&mut self) {
        if self.active_clause_samples > 0 {
            let clause_rms =
                (self.active_clause_sq_sum / (self.active_clause_samples as f64)).sqrt() as f32;
            if clause_rms > 1e-6 {
                self.turn_target_rms = Some(match self.turn_target_rms {
                    Some(prev) => prev * 0.75 + clause_rms * 0.25,
                    None => clause_rms,
                });
            }
        }
        self.active_clause_gain = 1.0;
        self.active_clause_sq_sum = 0.0;
        self.active_clause_samples = 0;
    }

    /// Convenience helper for full-clause offline stitching and deterministic unit tests.
    #[cfg(test)]
    pub(crate) fn smooth_full_clause(&mut self, pcm: &mut [f32], sample_rate: u32) -> f32 {
        let gain = self.begin_clause_and_smooth(pcm, sample_rate);
        self.finish_clause();
        gain
    }
}

/// Applies complete clause post-processing (leading+trailing silence trim + cosine fades +
/// gentle per-clause RMS smoothing) and stitches multiple clause PCM clips with comfort-noise
/// natural punctuation pauses.
#[cfg(test)]
pub fn stitch_clause_pcms(
    clauses: &[String],
    pcms: &[Vec<f32>],
    sample_rate: u32,
    cfg: ClauseAudioConfig,
) -> Vec<f32> {
    let mut out = Vec::new();
    let mut smoother = ClauseRmsSmoother::default();
    for (idx, (clause, raw)) in clauses.iter().zip(pcms.iter()).enumerate() {
        if raw.is_empty() {
            continue;
        }
        let lead = trim_leading_silence(raw, sample_rate, cfg.silence_thresh_db, cfg.edge_pad_ms);
        let mut trimmed =
            trim_trailing_silence(&lead, sample_rate, cfg.silence_thresh_db, cfg.edge_pad_ms);
        let _ = smoother.smooth_full_clause(&mut trimmed, sample_rate);
        apply_cosine_fade_in(&mut trimmed, sample_rate, cfg.fade_ms);
        apply_cosine_fade_out(&mut trimmed, sample_rate, cfg.fade_ms);
        out.extend_from_slice(&trimmed);
        if idx + 1 < clauses.len() {
            let pause = inter_clause_pause_samples(clause, sample_rate, cfg);
            let noise = generate_comfort_noise_pause(
                pause,
                sample_rate,
                0xC0FF_EE01_u64.wrapping_add((idx as u64 + 1).wrapping_mul(1_000_003)),
            );
            out.extend_from_slice(&noise);
        }
    }
    out
}

/// Streaming playback & barge-in flush queue for `SpeakMode::ClauseAudio`.
#[derive(Debug, Default)]
pub struct ClausePlaybackQueue {
    pcm_queue: VecDeque<f32>,
    pending_clauses: VecDeque<String>,
    comfort_noise_seq: u64,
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

    /// Generates `n_samples` of deterministic `-60 dBFS` low-passed comfort noise.
    pub(crate) fn next_comfort_noise(&mut self, n_samples: usize, sample_rate: u32) -> Vec<f32> {
        if n_samples == 0 {
            return Vec::new();
        }
        self.comfort_noise_seq = self.comfort_noise_seq.wrapping_add(1);
        let seed = 0x51A7_E200_u64
            .wrapping_add(self.comfort_noise_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        generate_comfort_noise_pause(n_samples, sample_rate, seed)
    }

    /// Pushes streaming clause PCM blended with a continuous `-62 dBFS` room-tone comfort bed so
    /// Mimi codec digital-zero frames never create `>= 30 ms` `< 1e-6` blackout gaps.
    pub(crate) fn push_clause_pcm_with_comfort_bed(&mut self, samples: &[f32], sample_rate: u32) {
        if samples.is_empty() {
            return;
        }
        let mut bed = self.next_comfort_noise(samples.len(), sample_rate);
        let bed_scale = 0.794_328_2_f32; // -2 dB relative to -60 dBFS -> -62 dBFS
        for (b, &s) in bed.iter_mut().zip(samples.iter()) {
            *b = (s + *b * bed_scale).clamp(-CLAUSE_RMS_PEAK_CEILING, CLAUSE_RMS_PEAK_CEILING);
        }
        self.pcm_queue.extend(bed);
    }

    /// Pushes a deterministic `-60 dBFS` comfort-noise inter-clause pause instead of digital zeros.
    pub(crate) fn push_comfort_pause(&mut self, n_samples: usize, sample_rate: u32) {
        let pause = self.next_comfort_noise(n_samples, sample_rate);
        self.pcm_queue.extend(pause);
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

/// Active isolated side-chain clause synthesis state driven by `omni_lfm3::SpeechSynthStream`.
pub(crate) struct ActiveClauseStream {
    pub(crate) cache: TextCache,
    pub(crate) h_last: Tensor<3>,
    pub(crate) synth: SpeechSynthStream,
    pub(crate) frames_emitted: usize,
    pub(crate) clause_index: usize,
    pub(crate) raw_text: String,
    pub(crate) clause_text: String,
    pub(crate) total_pcm_samples: usize,
    pub(crate) tts_gen_ms: f64,
    pub(crate) started_pcm: bool,
}

/// Next clause pulled into [`DuplexClauseSpeaker::advance_chunk`].
pub(crate) enum ClauseSourceItem {
    /// Ready clause to synthesize in isolated `audio` mode.
    Ready { raw_text: String, tts_text: String },
    /// Bare punctuation or display-only text emitted without spawning TTS.
    SkipDisplay(String),
    /// No clause available right now (either end of input or upstream SSE underrun wait).
    NoneAvailable,
    /// Immediately suspend speaking and return a native `<tool_call>` XML payload.
    ToolCallXml(String),
}

/// Per-chunk pacing and boundary options for [`DuplexClauseSpeaker::advance_chunk`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DuplexClauseStepConfig {
    pub(crate) clause_cfg: ClauseAudioConfig,
    /// Remaining turn-wide frame budget (`Some(n)` for local 2B ClauseAudio; `None` for external).
    pub(crate) max_turn_frames_left: Option<usize>,
    /// When `true` and upstream has not finished, pads short chunks with `-60 dBFS` comfort noise.
    pub(crate) pad_underrun_comfort_noise: bool,
    pub(crate) measure_ttfa_t0: Option<Instant>,
}

/// Result of one 160 ms chunk step from [`DuplexClauseSpeaker::advance_chunk`].
pub(crate) struct DuplexClauseStep {
    pub(crate) text: String,
    pub(crate) pcm_24k: Vec<f32>,
    pub(crate) frames_this_chunk: usize,
    pub(crate) turn_done: bool,
    pub(crate) ttfa: Option<P1aTurnTtfa>,
    pub(crate) tool_call_xml: Option<String>,
    pub(crate) completed_clauses: Vec<CompletedClauseStats>,
}

/// Unified clause-level speaker collapsing local 2B `ClauseAudio` (Site 4) and foreground
/// `Model escalation` external streaming TTS (Site 5) into one streaming orchestration engine:
/// clause queueing, `SpeechSynthStream` 2-frame batched GPU push + single-sync flush,
/// `-42 dBFS` edge-silence trimming, per-clause `±3.0 dB` RMS smoothing, 15 ms cosine fades,
/// `-62/-60 dBFS` comfort-noise bed & pauses, and cap/EOS auto-tail drainage.
#[derive(Default)]
pub(crate) struct DuplexClauseSpeaker {
    pub(crate) queue: ClausePlaybackQueue,
    pub(crate) active_tts: Option<ActiveClauseStream>,
    pub(crate) rms_smoother: ClauseRmsSmoother,
    pub(crate) turn_audio_frames: usize,
    pub(crate) clauses_started: usize,
}

impl DuplexClauseSpeaker {
    pub(crate) fn reset(&mut self) {
        self.queue = ClausePlaybackQueue::new();
        self.active_tts = None;
        self.rms_smoother.reset();
        self.turn_audio_frames = 0;
        self.clauses_started = 0;
    }

    pub(crate) fn flush_barge_in(&mut self) -> usize {
        self.active_tts = None;
        self.queue.clear_on_barge_in()
    }

    pub(crate) fn advance_chunk<FPull, FOpen, FStep, FSync>(
        &mut self,
        cfg: DuplexClauseStepConfig,
        mut pull_clause: FPull,
        mut open_clause: FOpen,
        mut step_lm_last: FStep,
        mut sync_device: FSync,
    ) -> Result<DuplexClauseStep>
    where
        FPull: FnMut(&mut ClausePlaybackQueue, usize, usize) -> Result<ClauseSourceItem>,
        FOpen: FnMut(&str) -> Result<(TextCache, Tensor<3>, SpeechSynthStream, f64)>,
        FStep: FnMut(Tensor<3>, &mut TextCache) -> Result<Tensor<3>>,
        FSync: FnMut() -> Result<()>,
    {
        let max_frames_left = cfg.max_turn_frames_left.unwrap_or(usize::MAX);
        let mut emitted_texts: Vec<String> = Vec::new();
        let mut completed_clauses: Vec<CompletedClauseStats> = Vec::new();
        let mut frames_this_chunk = 0usize;
        let mut ttfa_clause0_text_ms: Option<f64> = None;
        let mut ttfa_first_audio_ms: Option<f64> = None;

        while self.queue.queued_samples() < AUDIO_OUT_SAMPLES_PER_CHUNK
            && !self.queue.is_turn_drained()
        {
            if self.active_tts.is_none() {
                if cfg.max_turn_frames_left.is_some()
                    && (self.queue.text_turn_done || frames_this_chunk >= max_frames_left)
                {
                    self.queue.text_turn_done = true;
                    break;
                }
                match pull_clause(&mut self.queue, self.clauses_started, frames_this_chunk)? {
                    ClauseSourceItem::ToolCallXml(raw_xml) => {
                        return Ok(DuplexClauseStep {
                            text: String::new(),
                            pcm_24k: Vec::new(),
                            frames_this_chunk: 0,
                            turn_done: true,
                            ttfa: None,
                            tool_call_xml: Some(raw_xml),
                            completed_clauses: Vec::new(),
                        });
                    }
                    ClauseSourceItem::NoneAvailable => break,
                    ClauseSourceItem::SkipDisplay(display) => {
                        if !display.is_empty() {
                            emitted_texts.push(display);
                        }
                        if self.queue.text_turn_done {
                            break;
                        }
                        continue;
                    }
                    ClauseSourceItem::Ready { raw_text, tts_text } => {
                        if let Some(t0) = cfg.measure_ttfa_t0
                            && ttfa_clause0_text_ms.is_none()
                        {
                            sync_device()?;
                            ttfa_clause0_text_ms =
                                Some((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                        }
                        self.clauses_started += 1;
                        emitted_texts.push(raw_text.clone());
                        let (cache, h_last, synth, open_ms) = open_clause(&tts_text)?;
                        self.active_tts = Some(ActiveClauseStream {
                            cache,
                            h_last,
                            synth,
                            frames_emitted: 0,
                            clause_index: self.clauses_started,
                            raw_text,
                            clause_text: tts_text,
                            total_pcm_samples: 0,
                            tts_gen_ms: open_ms,
                            started_pcm: false,
                        });
                        self.queue.active_clause_open = true;
                    }
                }
            }

            if let Some(tts) = self.active_tts.as_mut() {
                let synth_t0 = Instant::now();
                let clause_rem = cfg
                    .clause_cfg
                    .max_frames_per_clause
                    .saturating_sub(tts.frames_emitted);
                let turn_rem = max_frames_left.saturating_sub(frames_this_chunk);
                let budget = AUDIO_OUT_FRAMES_PER_CHUNK.min(clause_rem).min(turn_rem);

                let will_hit_turn_cap = cfg.max_turn_frames_left.is_some()
                    && frames_this_chunk + budget >= max_frames_left;
                let will_hit_clause_max = !will_hit_turn_cap
                    && tts.frames_emitted + budget >= cfg.clause_cfg.max_frames_per_clause;
                let hit_cap = will_hit_turn_cap || will_hit_clause_max;

                // Push `budget` frames continuously on GPU with 0 GPU->CPU syncs.
                for _ in 0..budget {
                    let next_emb = tts.synth.push_hidden(tts.h_last.clone())?;
                    tts.h_last = step_lm_last(next_emb, &mut tts.cache)?;
                }

                // Single GPU->CPU sync for the entire 160 ms chunk (auto-drains OLA tail on EOS/cap).
                let chunk = tts.synth.flush(hit_cap)?;
                tts.frames_emitted += chunk.content_frames;
                frames_this_chunk += chunk.content_frames;
                self.turn_audio_frames += chunk.content_frames;

                if chunk.content_frames > 0
                    && let Some(t0) = cfg.measure_ttfa_t0
                    && ttfa_first_audio_ms.is_none()
                {
                    ttfa_first_audio_ms =
                        Some((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                }

                let hit_clause_max = !chunk.hit_eos && will_hit_clause_max;
                let turn_cap_hit = !chunk.hit_eos && will_hit_turn_cap;
                let clause_finished = chunk.hit_eos || hit_cap;
                let mut pcm_piece = chunk.pcm_24k;

                tts.tts_gen_ms += synth_t0.elapsed().as_secs_f64() * 1000.0;

                if !pcm_piece.is_empty() {
                    if !tts.started_pcm {
                        pcm_piece = trim_leading_silence(
                            &pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            cfg.clause_cfg.silence_thresh_db,
                            cfg.clause_cfg.edge_pad_ms,
                        );
                        let _ = self
                            .rms_smoother
                            .begin_clause_and_smooth(&mut pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                        apply_cosine_fade_in(
                            &mut pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            cfg.clause_cfg.fade_ms,
                        );
                        tts.started_pcm = true;
                    } else {
                        self.rms_smoother
                            .continue_clause_piece(&mut pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                    }
                    if clause_finished {
                        pcm_piece = trim_streaming_clause_tail(
                            &pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            cfg.clause_cfg.silence_thresh_db,
                            cfg.clause_cfg.edge_pad_ms,
                            tts.started_pcm,
                            cfg.clause_cfg.fade_ms,
                        );
                        apply_cosine_fade_out(
                            &mut pcm_piece,
                            AUDIO_OUT_SAMPLE_RATE,
                            cfg.clause_cfg.fade_ms,
                        );
                    }
                    tts.total_pcm_samples += pcm_piece.len();
                    self.queue
                        .push_clause_pcm_with_comfort_bed(&pcm_piece, AUDIO_OUT_SAMPLE_RATE);
                }

                if clause_finished {
                    self.rms_smoother.finish_clause();
                    let finished_text = tts.clause_text.clone();
                    let finished_raw = tts.raw_text.clone();
                    let finished_clause_idx = tts.clause_index;
                    let finished_frames = tts.frames_emitted;
                    let finished_total_ms =
                        ((tts.total_pcm_samples as u64) * 1000) / u64::from(AUDIO_OUT_SAMPLE_RATE);
                    let finished_gen_ms = (tts.tts_gen_ms * 10.0).round() / 10.0;
                    self.active_tts = None;
                    self.queue.active_clause_open = false;
                    let pause_after_ms = if turn_cap_hit {
                        self.queue.text_turn_done = true;
                        0
                    } else if !self.queue.text_turn_done || self.queue.has_pending_clauses() {
                        let pause = inter_clause_pause_samples(
                            &finished_text,
                            AUDIO_OUT_SAMPLE_RATE,
                            cfg.clause_cfg,
                        );
                        self.queue.push_comfort_pause(pause, AUDIO_OUT_SAMPLE_RATE);
                        (pause * 1000) / (AUDIO_OUT_SAMPLE_RATE as usize)
                    } else {
                        0
                    };
                    completed_clauses.push(CompletedClauseStats {
                        clause_index: finished_clause_idx,
                        text: finished_raw,
                        normalized_text: finished_text,
                        clause_frames: finished_frames,
                        clause_total_audio_ms: finished_total_ms,
                        hit_max_frames: hit_clause_max || turn_cap_hit,
                        tts_gen_ms: finished_gen_ms,
                        pause_after_ms,
                    });
                }
            }
        }

        let mut pcm_out = self.queue.pop_chunk(AUDIO_OUT_SAMPLES_PER_CHUNK);
        let turn_done = self.queue.is_turn_drained();
        if cfg.pad_underrun_comfort_noise
            && !turn_done
            && pcm_out.len() < AUDIO_OUT_SAMPLES_PER_CHUNK
        {
            let missing = AUDIO_OUT_SAMPLES_PER_CHUNK - pcm_out.len();
            pcm_out.extend(
                self.queue
                    .next_comfort_noise(missing, AUDIO_OUT_SAMPLE_RATE),
            );
        }
        let ttfa = cfg.measure_ttfa_t0.map(|_| P1aTurnTtfa {
            chunk: 0,
            auto_mixed_start: true,
            ttfa_mixed_start_ms: ttfa_clause0_text_ms,
            ttfa_first_audio_ms,
        });
        Ok(DuplexClauseStep {
            text: emitted_texts.join(""),
            pcm_24k: pcm_out,
            frames_this_chunk,
            turn_done,
            ttfa,
            tool_call_xml: None,
            completed_clauses,
        })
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

    #[test]
    fn unified_splitter_enforces_first_short_subsequent_merged_and_prohibited_zh_boundaries() {
        let cfg = ClauseAudioConfig::default();
        assert_eq!(cfg.first_clause_max_chars, DEFAULT_FIRST_CLAUSE_MAX_CHARS);
        assert_eq!(cfg.clause_max_chars, DEFAULT_CLAUSE_MAX_CHARS);
        assert!((10..=14).contains(&cfg.first_clause_max_chars));
        assert!((24..=30).contains(&cfg.clause_max_chars));

        // 1. No isolated cut after prohibited Chinese function words / conjunctions.
        for bad in [
            "系统默认的",
            "快速地",
            "跑得",
            "我们在",
            "你把",
            "任务被",
            "苹果和",
            "理论与",
            "开源或",
            "如果你",
            "其实如果",
            "主要因为",
            "不过但是",
            "最后所以",
        ] {
            let is_bad = ends_with_prohibited_zh_boundary(bad);
            if bad == "如果你" {
                assert!(!is_bad);
            } else {
                assert!(is_bad, "expected prohibited boundary for {bad:?}");
            }
        }

        // Long unpunctuated sentence containing prohibited words right around soft_cap.
        let unpunctuated = "今天早上我们在会议室讨论了关于全双工语音和音频延迟如果因为网络波动但是所以结果还是稳定的";
        let clauses = split_text_into_clauses(unpunctuated, cfg);
        assert!(clauses.len() >= 2);
        assert!(
            count_visible_chars(&clauses[0]) <= cfg.first_clause_max_chars + 4,
            "first clause should stay compact for TTFA: {:?}",
            clauses[0]
        );
        for c in &clauses[..clauses.len().saturating_sub(1)] {
            assert!(
                !ends_with_prohibited_zh_boundary(c.trim_end()),
                "clause ended on prohibited Chinese function word/conjunction: {clauses:?}"
            );
        }

        // 2. Number + unit pairs must never be split across clauses.
        let with_units = "这套流式链路每帧大约160ms，采样率保持在24kHz，室温大概20°C，跑完大概需要30分钟左右，预算不超过100元。";
        let unit_clauses = split_text_into_clauses(with_units, cfg);
        for tok in ["160ms", "24kHz", "20°C", "30分钟", "100元"] {
            assert!(
                unit_clauses.iter().any(|c| c.contains(tok)),
                "number+unit {tok:?} split across clauses: {unit_clauses:?}"
            );
        }

        // 3. No 2-char strong-punct micro-cutting.
        let short_exclaim = "好！我们先把核心配置检查一遍，确认没有报错再继续部署。";
        let exclaim_clauses = split_text_into_clauses(short_exclaim, cfg);
        assert!(
            !exclaim_clauses.iter().any(|c| count_visible_chars(c) <= 2),
            "must not emit <=2-char micro-clause: {exclaim_clauses:?}"
        );

        // 4. Subsequent short comma sub-clauses merge into one prosodic phrase instead of
        //    cutting at every 6-8 char comma.
        let multi = "先把结论告诉你，白天温度大概二十度，晚上稍微有点凉，出门带件薄外套就行。";
        let multi_clauses = split_text_into_clauses(multi, cfg);
        assert_eq!(multi_clauses[0], "先把结论告诉你，");
        assert!(
            multi_clauses.len() <= 3,
            "subsequent comma sub-clauses should merge naturally: {multi_clauses:?}"
        );
    }

    #[test]
    fn inter_clause_pause_tiers_and_filler_crossfade_transition_are_bounded_and_smooth() {
        let sr = 24_000_u32;
        let cfg = ClauseAudioConfig::default();
        assert!((95..=115).contains(&cfg.comma_pause_ms));
        assert!((240..=280).contains(&cfg.sentence_pause_ms));

        let comma_samples = inter_clause_pause_samples("先说第一点，", sr, cfg);
        let sent_samples = inter_clause_pause_samples("这里先讲完。", sr, cfg);
        assert_eq!(comma_samples, (sr as usize * cfg.comma_pause_ms) / 1000);
        assert_eq!(sent_samples, (sr as usize * cfg.sentence_pause_ms) / 1000);
        assert!(sent_samples > comma_samples * 2);

        // Configurable upper cap clamps oversized pauses cleanly.
        let capped_cfg = ClauseAudioConfig {
            sentence_pause_ms: 2_000,
            max_pause_ms: 300,
            ..cfg
        };
        assert_eq!(
            inter_clause_pause_samples("结尾。", sr, capped_cfg),
            (sr as usize * 300) / 1000
        );

        // 40 ms crossfade blends tail -> head seamlessly without clipping or hard jump.
        let tail = vec![0.4_f32; 1200];
        let mut head = vec![-0.4_f32; 2400];
        let xfade_n = crossfade_pcm_transition(&tail, &mut head, sr, DEFAULT_FILLER_CROSSFADE_MS);
        assert_eq!(xfade_n, 960);
        assert!(
            (head[0] - 0.4).abs() < 1e-4,
            "must start seamlessly at tail level"
        );
        assert!(
            (head[xfade_n - 1] - (-0.4)).abs() < 1e-4,
            "must end seamlessly at head level"
        );
        assert!(
            head[xfade_n / 2].abs() < 0.05,
            "midpoint cancels symmetrically"
        );
    }

    #[test]
    fn comfort_noise_pause_eliminates_digital_zero_gaps_and_stays_below_minus_55_dbfs() {
        let sr = 24_000_u32;
        let pause_samples = (sr as usize * DEFAULT_SENTENCE_PAUSE_MS) / 1000; // 260 ms = 6240 samples
        let pause = generate_comfort_noise_pause(pause_samples, sr, 20_261_229);
        assert_eq!(pause.len(), pause_samples);

        // 1. No continuous >= 30 ms run of exact digital 0.0_f32 samples.
        let thirty_ms = (sr as usize * 30) / 1000;
        let mut max_zero_run = 0usize;
        let mut cur_zero_run = 0usize;
        for &s in &pause {
            if s == 0.0 {
                cur_zero_run += 1;
                max_zero_run = max_zero_run.max(cur_zero_run);
            } else {
                cur_zero_run = 0;
            }
        }
        assert!(
            max_zero_run < thirty_ms,
            "comfort noise pause must not contain >=30ms ({thirty_ms}) pure-zero gap, got {max_zero_run}"
        );

        // 2. Overall RMS must stay softly around -60 dBFS and strictly <= -55 dBFS (well below -42 dBFS VAD/echo gate).
        let rms = (pause
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            / (pause.len() as f64))
            .sqrt() as f32;
        let rms_db = 20.0 * rms.max(1e-12).log10();
        assert!(
            (-68.0..=-55.0).contains(&rms_db),
            "comfort noise RMS expected in [-68, -55] dBFS, got {rms_db:.2} dBFS"
        );
        // 3. Smooth fade edges (zero click) and no clipping.
        assert!(pause[0].abs() < 1e-6);
        assert!(pause[pause.len() - 1].abs() < 1e-6);
        let peak = pause.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(peak < 0.005, "comfort noise peak too loud: {peak}");

        // 4. Stitched multi-clause audio must have zero >= 30 ms digital-zero gaps between clauses.
        let make_tone = |amp: f32, dur_ms: usize| -> Vec<f32> {
            let n = (sr as usize * dur_ms) / 1000;
            (0..n)
                .map(|i| {
                    amp * (2.0 * std::f32::consts::PI * 260.0 * (i as f32) / (sr as f32)).sin()
                })
                .collect()
        };
        let stitched = stitch_clause_pcms(
            &["第一句结束。".into(), "第二句继续。".into()],
            &[make_tone(0.2, 220), make_tone(0.2, 220)],
            sr,
            ClauseAudioConfig::default(),
        );
        let mut max_stitched_zero_run = 0usize;
        let mut run = 0usize;
        for &s in &stitched {
            if s == 0.0 {
                run += 1;
                max_stitched_zero_run = max_stitched_zero_run.max(run);
            } else {
                run = 0;
            }
        }
        assert!(
            max_stitched_zero_run < thirty_ms,
            "stitched clauses had {max_stitched_zero_run}-sample digital-zero gap (>= {thirty_ms})"
        );
    }

    #[test]
    fn clause_rms_smoother_converges_6db_step_within_3db_bound_with_zero_clipping() {
        let sr = 24_000_u32;
        let make_sine = |amp: f32| -> Vec<f32> {
            let n = (sr as usize * 300) / 1000;
            (0..n)
                .map(|i| {
                    amp * (2.0 * std::f32::consts::PI * 300.0 * (i as f32) / (sr as f32)).sin()
                })
                .collect()
        };

        let mut smoother = ClauseRmsSmoother::default();
        // Clause 1 sets turn reference level (amp = 0.20).
        let mut c1 = make_sine(0.20);
        let g1 = smoother.smooth_full_clause(&mut c1, sr);
        assert!((g1 - 1.0).abs() < 1e-4);
        let rms1 = active_speech_rms(&c1, sr, -42.0).unwrap();

        // Clause 2 is +6 dB louder (amp = 0.40) -> smoothed down by ~3 dB (strictly within ±3 dB).
        let mut c2 = make_sine(0.40);
        let g2 = smoother.smooth_full_clause(&mut c2, sr);
        let g2_db = 20.0 * g2.log10();
        assert!(
            (-3.01..=-2.9).contains(&g2_db),
            "expected ~-3.0 dB clamped attenuation for +6 dB jump, got {g2_db:.2} dB"
        );
        let rms2 = active_speech_rms(&c2, sr, -42.0).unwrap();
        let residual_step_db = (20.0 * (rms2 / rms1).log10()).abs();
        assert!(
            residual_step_db < 3.2,
            "6 dB step should converge significantly below 3.2 dB, got {residual_step_db:.2} dB"
        );

        // Clause 3 is -6 dB quieter (amp = 0.10) -> boosted within +3 dB bound.
        let mut c3 = make_sine(0.10);
        let g3 = smoother.smooth_full_clause(&mut c3, sr);
        let g3_db = 20.0 * g3.log10();
        assert!(
            (2.8..=3.01).contains(&g3_db),
            "expected ~+3.0 dB clamped boost for -6 dB drop, got {g3_db:.2} dB"
        );

        // Peak safety ceiling: high-amplitude transient must never clip above 0.96 even when boosted.
        let mut loud_smoother = ClauseRmsSmoother::default();
        let mut ref_loud = make_sine(0.85);
        let _ = loud_smoother.smooth_full_clause(&mut ref_loud, sr);
        let mut spiky = make_sine(0.30);
        spiky[500] = 0.90; // transient spike that would exceed 1.0 if boosted by +3 dB
        let _ = loud_smoother.smooth_full_clause(&mut spiky, sr);
        let max_peak = spiky.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(
            max_peak <= CLAUSE_RMS_PEAK_CEILING + 1e-5,
            "peak exceeded safety ceiling {CLAUSE_RMS_PEAK_CEILING}: {max_peak}"
        );
    }

    #[test]
    fn streaming_clause_tail_trim_and_comfort_bed_eliminate_codec_flush_zero_gaps() {
        let sr = 24_000_u32;
        let pure_zero_flush = vec![0.0_f32; 3_360];
        let trimmed = trim_streaming_clause_tail(&pure_zero_flush, sr, -45.0, 25.0, true, 12.0);
        assert_eq!(
            trimmed.len(),
            288,
            "pure-silence streaming flush tail should trim to ~12 ms fade window"
        );

        let mut q = ClausePlaybackQueue::new();
        let mut piece = Vec::with_capacity(5_760);
        for i in 0..3_840 {
            let t = (i as f32) / (sr as f32);
            piece.push(0.20 * (2.0 * std::f32::consts::PI * 240.0 * t).sin());
        }
        piece.extend(std::iter::repeat_n(0.0_f32, 1_920));
        q.push_clause_pcm_with_comfort_bed(&piece, sr);
        q.push_clause_pcm_with_comfort_bed(&trimmed, sr);
        q.push_comfort_pause(2_520, sr);
        let all = q.pop_chunk(q.queued_samples());

        let mut max_zero_run = 0usize;
        let mut cur = 0usize;
        for &s in &all[240..all.len() - 240] {
            let q16 = ((s.clamp(-1.0, 1.0) * 32_767.0).round() as i16) as f32 / 32_768.0;
            if q16.abs() < 1e-6 {
                cur += 1;
                max_zero_run = max_zero_run.max(cur);
            } else {
                cur = 0;
            }
        }
        assert!(
            max_zero_run < 720,
            "PCM16 quantized stream still had a {max_zero_run}-sample zero gap"
        );
    }
}
