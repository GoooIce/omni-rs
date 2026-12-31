//! Spoken surface domain for Chinese TTS rendering (`ClauseAudio` normalization, pronunciation
//! replacement tables, streaming Markdown/LaTeX sanitization + clause splitting, and pre-warmed
//! memory-resident filler PCM clip cache).
//!
//! Physically separated from execution orchestration (`execution/`, `tool_runtime.rs`,
//! `model_escalation.rs`) per ADR-0025: execution adapters invoke pure functions here for text
//! sanitization and clause splitting without ever owning filler PCM buffers or pronunciation
//! dictionaries.

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use serde::{Deserialize, Serialize};

use crate::{
    clause_audio::{
        apply_cosine_fade_in, apply_cosine_fade_out, find_clause_split_byte_with_harness,
        trim_leading_silence, trim_trailing_silence,
    },
    error::Result,
    execution_harness::ExecutionHarness,
    protocol::AUDIO_OUT_SAMPLES_PER_CHUNK,
};

/// Two short Chinese transition phrases synthesized into memory during `serve-p1a` startup
/// warmup using the already-loaded `v19_merged_model` in pure `audio` mode (0 repo binaries).
pub const TOOL_FILLER_PHRASES: [&str; 2] = ["好的，我帮你查一下。", "稍等，我看一下。"];

/// Short natural Chinese thinking fillers pre-warmed in pure `audio` mode for unified
/// pre-routing / foreground `Model escalation` waits (`0 ms` live GPU usage, round-robin
/// rotation with zero consecutive repeats).
///
/// Layout supports lightweight context bucketing without extra startup synthesis:
/// - `[0..2]` (`Soft` bucket): relaxed everyday / low-energy utterances
/// - `[2..4]` (`Analytical` bucket): analytical / technical reasoning utterances
pub const THINKING_FILLER_PHRASES: [&str; 4] = [
    "嗯，让我想想。",
    "稍等一下。",
    "嗯，我理一下。",
    "好，我想一下。",
];

/// Category of pre-cached memory-resident filler clip selected from [`FillerAudioCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FillerKind {
    /// Slow foreground tool lookup transition phrases (`TOOL_FILLER_PHRASES`).
    #[default]
    Tool,
    /// Pre-routing / foreground `Model escalation` thinking phrases (`THINKING_FILLER_PHRASES`).
    Thinking,
}

/// Lightweight conversation-context bucket controlling whether and which thinking filler plays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThinkingFillerBucket {
    /// Urgent follow-up / post-barge-in: skip thinking filler and wait silently for clause 1.
    Skip,
    /// Analytical / technical reasoning: prefer crisp analytical thinking fillers.
    Analytical,
    /// Everyday casual or low-energy speech: prefer soft conversational thinking fillers.
    #[default]
    Soft,
}

/// Tightly trims filler leading/trailing silence (`10 ms` tail pad) and applies a smooth
/// `35 ms` raised-cosine fade-out so the handoff into the first real reply clause has no
/// abrupt silence cliff.
pub fn trim_filler_tail_pcm(pcm: &[f32], sample_rate: u32) -> Vec<f32> {
    trim_filler_tail_pcm_with_harness(pcm, sample_rate, &ExecutionHarness::shared_default())
}

/// Harness-backed variant of [`trim_filler_tail_pcm`].
pub fn trim_filler_tail_pcm_with_harness(
    pcm: &[f32],
    sample_rate: u32,
    harness: &ExecutionHarness,
) -> Vec<f32> {
    if pcm.is_empty() {
        return Vec::new();
    }
    let fl = harness.fillers();
    let lead = trim_leading_silence(
        pcm,
        sample_rate,
        fl.trim_leading_thresh_db,
        fl.trim_leading_pad_ms,
    );
    let mut trimmed = trim_trailing_silence(
        &lead,
        sample_rate,
        fl.trim_trailing_thresh_db,
        fl.trim_trailing_pad_ms,
    );
    apply_cosine_fade_in(&mut trimmed, sample_rate, fl.fade_in_ms);
    apply_cosine_fade_out(&mut trimmed, sample_rate, fl.fade_out_ms);
    trimmed
}

/// One deterministic replacement match recorded by [`PronunciationTable::apply_with_hits`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PronunciationHit {
    pub source: String,
    pub spoken: String,
    pub count: usize,
}

/// Optional deterministic personal pronunciation replacement table (`key -> spoken`).
///
/// Empty by default (zero runtime overhead on the hot path); entries are matched longest-key-first
/// and ASCII keys respect word boundaries so ordinary English words are never partially corrupted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PronunciationTable {
    entries: Vec<(String, String)>,
}

impl PronunciationTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Builds a table from `(source, spoken)` pairs, ignoring empty keys and sorting longest-first.
    pub fn from_pairs<I, K, V>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let mut map: BTreeMap<String, String> = BTreeMap::new();
        for (k, v) in pairs {
            let key = k.into().trim().to_string();
            let val = v.into().trim().to_string();
            if !key.is_empty() && !val.is_empty() {
                map.insert(key, val);
            }
        }
        let mut entries: Vec<(String, String)> = map.into_iter().collect();
        entries.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        Self { entries }
    }

    /// Parses simple `key=value` lines (ignoring blank lines and `#` comments).
    pub fn from_key_value_lines(raw: &str) -> Self {
        let pairs = raw.lines().filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                return None;
            }
            let (k, v) = trimmed.split_once('=')?;
            Some((k.trim().to_string(), v.trim().to_string()))
        });
        Self::from_pairs(pairs)
    }

    /// Parses a JSON string object (`{"key": "spoken"}`) into a [`PronunciationTable`].
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let map: BTreeMap<String, String> = serde_json::from_str(raw)?;
        Ok(Self::from_pairs(map))
    }

    /// Applies deterministic longest-first replacements, honoring ASCII token boundaries for ASCII keys.
    pub fn apply(&self, text: &str) -> String {
        self.apply_with_hits(text).0
    }

    /// Applies deterministic longest-first replacements and returns both the rewritten text and
    /// deterministic per-entry hit counts.
    pub fn apply_with_hits(&self, text: &str) -> (String, Vec<PronunciationHit>) {
        if self.entries.is_empty() || text.is_empty() {
            return (text.to_string(), Vec::new());
        }
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len() + 16);
        let mut hit_counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        let mut i = 0usize;
        while i < bytes.len() {
            let rest = &text[i..];
            let mut matched = None;
            for (k, v) in &self.entries {
                if rest.starts_with(k.as_str()) {
                    let key_is_ascii = k.is_ascii();
                    if key_is_ascii {
                        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
                        let end = i + k.len();
                        let next_ok = end >= bytes.len() || !bytes[end].is_ascii_alphanumeric();
                        if !prev_ok || !next_ok {
                            continue;
                        }
                    }
                    matched = Some((k.as_str(), v.as_str()));
                    break;
                }
            }
            if let Some((source, replacement)) = matched {
                *hit_counts.entry((source, replacement)).or_insert(0) += 1;
                out.push_str(replacement);
                i += source.len();
            } else {
                let ch = rest.chars().next().expect("valid utf8 boundary");
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        let hits = hit_counts
            .into_iter()
            .map(|((source, spoken), count)| PronunciationHit {
                source: source.to_string(),
                spoken: spoken.to_string(),
                count,
            })
            .collect();
        (out, hits)
    }
}

/// Deterministic spoken symbol normalizer applied ONLY to M3 `clause-audio` TTS input
/// (never mutates UI `text_delta` or `LiveTextHistory`):
/// - Temperature ranges: `12-20°C` / `12~20℃` -> `12到20摄氏度`, `-5~10°C` -> `零下5到10摄氏度`
/// - Single temperatures: `-5°C` / `-5℃` -> `零下5摄氏度`, `23.5°C` -> `23.5摄氏度`
/// - Percentages: `85%` -> `百分之85`, `-12.5%` -> `负百分之12.5`
/// - ISO dates: `2026-12-28` -> `2026年12月28日`
/// - 24-hour times: `14:30` -> `14点30分`, `14:30:05` -> `14点30分05秒`
/// - Currency, version numbers (`v1.2.3`), numeric units (`ms`/`kHz`/`dB`/`GB`/`km/h`/etc.),
///   common tech/mixed-language terms (`C++`/`C#`/`CI/CD`/`UI/UX`/`Q&A`/`vs.`/`>=`/`->`),
///   and CJK slash pairs (`开启/关闭` -> `开启或关闭`).
pub fn normalize_for_spoken_tts(text: &str) -> String {
    normalize_for_spoken_tts_with_table(text, None)
}

/// Harness-backed spoken normalizer applying `harness.pronunciation_table()` (zero extra
/// allocation when the table is empty) before built-in deterministic normalization.
pub fn normalize_for_spoken_tts_with_harness(text: &str, harness: &ExecutionHarness) -> String {
    harness.normalize_for_spoken_tts(text)
}

/// Same as [`normalize_for_spoken_tts`], optionally applying a custom [`PronunciationTable`]
/// before built-in deterministic normalization (`None` or empty table incurs zero overhead).
pub fn normalize_for_spoken_tts_with_table(
    text: &str,
    table: Option<&PronunciationTable>,
) -> String {
    let owned_pre;
    let src = match table {
        Some(t) if !t.is_empty() => {
            owned_pre = t.apply(text);
            owned_pre.as_str()
        }
        _ => text,
    };

    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len() + 24);
    let mut i = 0usize;

    while i < bytes.len() {
        let prev_byte = if i > 0 { Some(bytes[i - 1]) } else { None };
        let prev_is_ident = prev_byte.is_some_and(|b| b.is_ascii_alphanumeric() || b == b'.');
        let rest = &src[i..];

        // 1. ISO date: YYYY-MM-DD (only when not preceded by ASCII alphanumeric/dot).
        if !prev_is_ident && let Some((consumed, formatted)) = try_parse_iso_date(rest) {
            out.push_str(&formatted);
            i += consumed;
            continue;
        }

        // 2. 24-hour time: HH:MM or HH:MM:SS (guard against host:port and paths).
        if !prev_is_ident
            && prev_byte != Some(b':')
            && let Some((consumed, formatted)) = try_parse_24h_time(rest)
        {
            out.push_str(&formatted);
            i += consumed;
            continue;
        }

        // 3. Temperature range or single temperature (handles optional leading '-').
        if !prev_is_ident && let Some((consumed, formatted)) = try_parse_temperature(rest) {
            out.push_str(&formatted);
            i += consumed;
            continue;
        }

        // 4. Percentage: optional '-' + number + '%'/'％'.
        if !prev_is_ident && let Some((consumed, formatted)) = try_parse_percentage(rest) {
            out.push_str(&formatted);
            i += consumed;
            continue;
        }

        // 5. Currency symbols before numbers (`¥100` / `￥100` / `$50` / `€30`).
        if !prev_is_ident && let Some((consumed, formatted)) = try_parse_currency(rest) {
            out.push_str(&formatted);
            i += consumed;
            continue;
        }

        // 6. Semantic version prefix (`v1.2.3` -> `版本1点2点3`).
        if !prev_is_ident && let Some((consumed, formatted)) = try_parse_version_tag(rest) {
            out.push_str(&formatted);
            i += consumed;
            continue;
        }

        // 7. Number + common technical/physical unit (`160ms` -> `160毫秒`, `24kHz` -> `24千赫兹`, etc.).
        if !prev_is_ident && let Some((consumed, formatted)) = try_parse_number_with_unit(rest) {
            out.push_str(&formatted);
            i += consumed;
            continue;
        }

        // 8. Unambiguous mixed-language / technical abbreviations and comparison/math symbols.
        if let Some((consumed, formatted)) = try_parse_spoken_term_or_symbol(src, i) {
            out.push_str(formatted);
            i += consumed;
            continue;
        }

        // Default: copy next UTF-8 char unchanged.
        let ch = rest.chars().next().expect("valid utf8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn scan_unsigned_number(s: &str) -> Option<(usize, &str)> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 {
        return None;
    }
    if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }
    Some((i, &s[..i]))
}

fn scan_signed_number(s: &str) -> Option<(usize, bool, &str)> {
    if let Some(rest) = s.strip_prefix('-') {
        let (n, num) = scan_unsigned_number(rest)?;
        Some((1 + n, true, num))
    } else {
        let (n, num) = scan_unsigned_number(s)?;
        Some((n, false, num))
    }
}

fn scan_temp_unit(s: &str) -> Option<(usize, &'static str)> {
    if let Some(rest) = s.strip_prefix("°C").or_else(|| s.strip_prefix("°c")) {
        let consumed = s.len() - rest.len();
        return Some((consumed, "摄氏度"));
    }
    if let Some(rest) = s.strip_prefix('℃') {
        let consumed = s.len() - rest.len();
        return Some((consumed, "摄氏度"));
    }
    if let Some(rest) = s.strip_prefix("°F").or_else(|| s.strip_prefix("°f")) {
        let consumed = s.len() - rest.len();
        return Some((consumed, "华氏度"));
    }
    if let Some(rest) = s.strip_prefix('℉') {
        let consumed = s.len() - rest.len();
        return Some((consumed, "华氏度"));
    }
    None
}

fn format_spoken_temp_num(neg: bool, num: &str) -> String {
    if neg {
        format!("零下{num}")
    } else {
        num.to_string()
    }
}

fn try_parse_temperature(s: &str) -> Option<(usize, String)> {
    let (n1, neg1, num1) = scan_signed_number(s)?;
    let rest1 = &s[n1..];

    let sep_len = if rest1.starts_with('-') || rest1.starts_with('~') {
        1
    } else if rest1.starts_with('～') || rest1.starts_with('—') || rest1.starts_with('–') {
        rest1.chars().next()?.len_utf8()
    } else {
        0
    };

    if sep_len > 0 {
        let rest_after_sep = &rest1[sep_len..];
        if let Some((n2, neg2, num2)) = scan_signed_number(rest_after_sep) {
            let rest2 = &rest_after_sep[n2..];
            if let Some((u_len, unit)) = scan_temp_unit(rest2) {
                let consumed = n1 + sep_len + n2 + u_len;
                let spoken = format!(
                    "{}到{}{}",
                    format_spoken_temp_num(neg1, num1),
                    format_spoken_temp_num(neg2, num2),
                    unit
                );
                return Some((consumed, spoken));
            }
        }
    }

    if let Some((u_len, unit)) = scan_temp_unit(rest1) {
        let consumed = n1 + u_len;
        let spoken = format!("{}{}", format_spoken_temp_num(neg1, num1), unit);
        return Some((consumed, spoken));
    }

    None
}

fn try_parse_percentage(s: &str) -> Option<(usize, String)> {
    let (n, neg, num) = scan_signed_number(s)?;
    let rest = &s[n..];
    let pct_len = if rest.starts_with('%') {
        1
    } else if rest.starts_with('％') {
        '％'.len_utf8()
    } else {
        return None;
    };
    let spoken = if neg {
        format!("负百分之{num}")
    } else {
        format!("百分之{num}")
    };
    Some((n + pct_len, spoken))
}

fn try_parse_iso_date(s: &str) -> Option<(usize, String)> {
    let b = s.as_bytes();
    if b.len() < 8 {
        return None;
    }
    if !(b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[2].is_ascii_digit()
        && b[3].is_ascii_digit()
        && b[4] == b'-')
    {
        return None;
    }
    let year = &s[0..4];
    let mut idx = 5;
    let m_start = idx;
    while idx < b.len() && b[idx].is_ascii_digit() && idx - m_start < 2 {
        idx += 1;
    }
    if idx == m_start || idx >= b.len() || b[idx] != b'-' {
        return None;
    }
    let month_str = &s[m_start..idx];
    let month: u32 = month_str.parse().ok()?;
    if !(1..=12).contains(&month) {
        return None;
    }
    idx += 1;
    let d_start = idx;
    while idx < b.len() && b[idx].is_ascii_digit() && idx - d_start < 2 {
        idx += 1;
    }
    if idx == d_start {
        return None;
    }
    if idx < b.len() && (b[idx].is_ascii_digit() || b[idx] == b'-') {
        return None;
    }
    let day_str = &s[d_start..idx];
    let day: u32 = day_str.parse().ok()?;
    if !(1..=31).contains(&day) {
        return None;
    }
    Some((idx, format!("{year}年{month}月{day}日")))
}

fn try_parse_24h_time(s: &str) -> Option<(usize, String)> {
    let b = s.as_bytes();
    let mut idx = 0;
    while idx < b.len() && b[idx].is_ascii_digit() && idx < 2 {
        idx += 1;
    }
    if idx == 0 || idx >= b.len() || b[idx] != b':' {
        return None;
    }
    let hour_str = &s[..idx];
    let hour: u32 = hour_str.parse().ok()?;
    if hour > 23 {
        return None;
    }
    idx += 1;
    if idx + 2 > b.len() || !b[idx].is_ascii_digit() || !b[idx + 1].is_ascii_digit() {
        return None;
    }
    let min_str = &s[idx..idx + 2];
    let min: u32 = min_str.parse().ok()?;
    if min > 59 {
        return None;
    }
    idx += 2;

    let mut sec_str_opt: Option<&str> = None;
    if idx < b.len() && b[idx] == b':' {
        if idx + 3 <= b.len() && b[idx + 1].is_ascii_digit() && b[idx + 2].is_ascii_digit() {
            let ss = &s[idx + 1..idx + 3];
            let sec: u32 = ss.parse().ok()?;
            if sec <= 59 {
                sec_str_opt = Some(ss);
                idx += 3;
            }
        } else {
            return None;
        }
    }

    if idx < b.len() && (b[idx].is_ascii_digit() || b[idx] == b':' || b[idx] == b'.') {
        return None;
    }

    let formatted = if let Some(sec_str) = sec_str_opt {
        format!("{hour}点{min_str}分{sec_str}秒")
    } else {
        format!("{hour}点{min_str}分")
    };
    Some((idx, formatted))
}

#[inline]
fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF
    )
}

fn try_parse_currency(s: &str) -> Option<(usize, String)> {
    let (sym_len, unit) = if let Some(rest) = s.strip_prefix('￥').or_else(|| s.strip_prefix('¥'))
    {
        (s.len() - rest.len(), "元")
    } else if let Some(rest) = s.strip_prefix('$') {
        (s.len() - rest.len(), "美元")
    } else {
        let rest = s.strip_prefix('€')?;
        (s.len() - rest.len(), "欧元")
    };
    let (n, num) = scan_unsigned_number(&s[sym_len..])?;
    let end = sym_len + n;
    if end < s.len() && s.as_bytes()[end].is_ascii_alphabetic() {
        return None;
    }
    Some((end, format!("{num}{unit}")))
}

fn try_parse_version_tag(s: &str) -> Option<(usize, String)> {
    let b = s.as_bytes();
    if b.len() < 4 || !matches!(b[0], b'v' | b'V') || !b[1].is_ascii_digit() {
        return None;
    }
    let mut idx = 1usize;
    let mut dot_count = 0usize;
    while idx < b.len() {
        if b[idx].is_ascii_digit() {
            idx += 1;
        } else if b[idx] == b'.' && idx + 1 < b.len() && b[idx + 1].is_ascii_digit() {
            dot_count += 1;
            idx += 1;
        } else {
            break;
        }
    }
    if dot_count == 0 {
        return None;
    }
    if idx < b.len() && (b[idx].is_ascii_alphanumeric() || b[idx] == b'.') {
        return None;
    }
    let ver = s[1..idx].replace('.', "点");
    Some((idx, format!("版本{ver}")))
}

fn try_parse_number_with_unit(s: &str) -> Option<(usize, String)> {
    let (n, neg, num) = scan_signed_number(s)?;
    let after_num = &s[n..];
    let space_len = if after_num.starts_with(' ') { 1 } else { 0 };
    let unit_str = &after_num[space_len..];

    const UNITS: [(&str, &str); 18] = [
        ("km/h", "公里每小时"),
        ("Mbps", "兆比特每秒"),
        ("dBFS", "分贝"),
        ("dbfs", "分贝"),
        ("kHz", "千赫兹"),
        ("khz", "千赫兹"),
        ("MHz", "兆赫兹"),
        ("mhz", "兆赫兹"),
        ("GHz", "吉赫兹"),
        ("ghz", "吉赫兹"),
        ("fps", "帧每秒"),
        ("FPS", "帧每秒"),
        ("ms", "毫秒"),
        ("Hz", "赫兹"),
        ("hz", "赫兹"),
        ("dB", "分贝"),
        ("km", "公里"),
        ("cm", "厘米"),
    ];
    const EXTRA_UNITS: [(&str, &str); 6] = [
        ("mm", "毫米"),
        ("kg", "公斤"),
        ("GB", "吉字节"),
        ("MB", "兆字节"),
        ("KB", "千字节"),
        ("TB", "太字节"),
    ];

    for (raw_unit, spoken_unit) in UNITS.iter().chain(EXTRA_UNITS.iter()) {
        if let Some(tail) = unit_str.strip_prefix(raw_unit) {
            if tail
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
            {
                continue;
            }
            let consumed = n + space_len + raw_unit.len();
            let spoken = if neg {
                format!("负{num}{spoken_unit}")
            } else {
                format!("{num}{spoken_unit}")
            };
            return Some((consumed, spoken));
        }
    }
    None
}

fn try_parse_spoken_term_or_symbol(full: &str, idx: usize) -> Option<(usize, &'static str)> {
    let rest = &full[idx..];
    let prev_char = full[..idx].chars().next_back();
    let prev_is_ascii_ident = prev_char.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');

    const MULTI_SYMBOLS: [(&str, &str); 11] = [
        (">=", "大于等于"),
        ("<=", "小于等于"),
        ("!=", "不等于"),
        ("->", "到"),
        ("=>", "到"),
        ("≥", "大于等于"),
        ("≤", "小于等于"),
        ("≠", "不等于"),
        ("≈", "约等于"),
        ("±", "正负"),
        ("→", "到"),
    ];
    for &(sym, spoken) in &MULTI_SYMBOLS {
        if rest.starts_with(sym) {
            return Some((sym.len(), spoken));
        }
    }
    if rest.starts_with('×') {
        return Some(('×'.len_utf8(), "乘以"));
    }
    if rest.starts_with('÷') {
        return Some(('÷'.len_utf8(), "除以"));
    }

    if let Some(after_slash) = rest.strip_prefix('/') {
        let next_char = after_slash.chars().next();
        if prev_char.is_some_and(is_cjk_char) && next_char.is_some_and(is_cjk_char) {
            return Some((1, "或"));
        }
        return None;
    }

    if let Some(after_amp) = rest.strip_prefix('&') {
        let next_char = after_amp.chars().next();
        let left_ok = prev_char.is_some_and(|c| c.is_whitespace() || is_cjk_char(c));
        let right_ok = next_char.is_some_and(|c| c.is_whitespace() || is_cjk_char(c));
        if left_ok && right_ok {
            return Some((1, "和"));
        }
        return None;
    }

    if prev_is_ascii_ident {
        return None;
    }
    const TERMS: [(&str, &str); 16] = [
        ("CI/CD", "持续集成和部署"),
        ("UI/UX", "界面和体验"),
        ("C++", "C加加"),
        ("C#", "C夏普"),
        ("Q&A", "问答"),
        ("R&D", "研发"),
        ("I/O", "输入输出"),
        ("24/7", "全天候"),
        ("i18n", "国际化"),
        ("l10n", "本地化"),
        ("e.g.", "比如"),
        ("i.e.", "也就是"),
        ("etc.", "等等"),
        ("vs.", "对比"),
        ("VS", "对比"),
        ("vs", "对比"),
    ];
    for &(term, spoken) in &TERMS {
        if let Some(tail) = rest.strip_prefix(term) {
            let next_bad = tail
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
            if !next_bad {
                return Some((term.len(), spoken));
            }
        }
    }
    None
}

/// Memory-resident 24 kHz mono `i16` PCM filler clip cache populated once during `serve-p1a`
/// startup warmup (`Vec<Vec<i16>>`, 0 repository binary files, 0 ms live GPU usage).
///
/// Maintains separate round-robin pools for slow foreground tool transitions (`FillerKind::Tool`)
/// and foreground `Model escalation` / routing thinking pauses (`FillerKind::Thinking`) so clips
/// rotate cleanly without consecutive repeats whenever a pool has `>= 2` entries.
#[derive(Clone, Debug)]
pub struct FillerAudioCache {
    tool_clips: Vec<Vec<i16>>,
    tool_phrases: Vec<String>,
    tool_cursor: Arc<AtomicUsize>,
    thinking_clips: Vec<Vec<i16>>,
    thinking_phrases: Vec<String>,
    thinking_cursor: Arc<AtomicUsize>,
    soft_thinking_cursor: Arc<AtomicUsize>,
    analytical_thinking_cursor: Arc<AtomicUsize>,
}

impl Default for FillerAudioCache {
    fn default() -> Self {
        Self::from_tool_and_thinking_clips(Vec::new(), Vec::new())
    }
}

/// Pre-cached filler selection carrying its pool index and phrase text for L1 `filler_emit` telemetry.
#[derive(Clone, Debug)]
pub(crate) struct SelectedFillerClip {
    pub(crate) chunks_i16: Vec<Vec<i16>>,
    pub(crate) phrase_index: usize,
    pub(crate) phrase_text: String,
}

impl FillerAudioCache {
    #[cfg(test)]
    pub fn from_i16_clips(clips: Vec<Vec<i16>>) -> Self {
        Self::from_tool_and_thinking_clips(clips, Vec::new())
    }

    #[cfg(test)]
    pub fn from_thinking_i16_clips(clips: Vec<Vec<i16>>) -> Self {
        Self::from_tool_and_thinking_clips(Vec::new(), clips)
    }

    pub fn from_tool_and_thinking_clips(
        tool_clips: Vec<Vec<i16>>,
        thinking_clips: Vec<Vec<i16>>,
    ) -> Self {
        Self::from_tool_and_thinking_clips_with_harness(
            tool_clips,
            thinking_clips,
            &ExecutionHarness::shared_default(),
        )
    }

    pub fn from_tool_and_thinking_clips_with_harness(
        tool_clips: Vec<Vec<i16>>,
        thinking_clips: Vec<Vec<i16>>,
        harness: &ExecutionHarness,
    ) -> Self {
        let non_empty_tool: Vec<Vec<i16>> =
            tool_clips.into_iter().filter(|c| !c.is_empty()).collect();
        let non_empty_thinking: Vec<Vec<i16>> = thinking_clips
            .into_iter()
            .filter(|c| !c.is_empty())
            .collect();
        let fl = harness.fillers();
        Self {
            tool_clips: non_empty_tool,
            tool_phrases: fl.tool_phrases.clone(),
            tool_cursor: Arc::new(AtomicUsize::new(0)),
            thinking_clips: non_empty_thinking,
            thinking_phrases: fl.thinking_phrases.clone(),
            thinking_cursor: Arc::new(AtomicUsize::new(0)),
            soft_thinking_cursor: Arc::new(AtomicUsize::new(0)),
            analytical_thinking_cursor: Arc::new(AtomicUsize::new(0)),
        }
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.tool_clips.is_empty() && self.thinking_clips.is_empty()
    }

    #[cfg(test)]
    pub fn tool_len(&self) -> usize {
        self.tool_clips.len()
    }

    #[cfg(test)]
    pub fn thinking_len(&self) -> usize {
        self.thinking_clips.len()
    }

    /// Selects the next pre-cached tool filler clip in round-robin order and slices it into
    /// 160 ms (3,840-sample @ 24 kHz) `i16` PCM chunks for smooth browser playback.
    pub fn next_clip_i16_chunks(&self) -> Vec<Vec<i16>> {
        self.next_clip_i16_chunks_for(FillerKind::Tool)
    }

    /// Selects the next pre-cached filler clip for `kind` with phrase metadata (`phrase_index`,
    /// `phrase_text`) for L1 `filler_emit` telemetry.
    pub(crate) fn next_clip_with_meta(&self, kind: FillerKind) -> Option<SelectedFillerClip> {
        let (clips, cursor, phrases): (&[Vec<i16>], &AtomicUsize, &[String]) = match kind {
            FillerKind::Tool if !self.tool_clips.is_empty() => {
                (&self.tool_clips, &self.tool_cursor, &self.tool_phrases)
            }
            FillerKind::Thinking if !self.thinking_clips.is_empty() => (
                &self.thinking_clips,
                &self.thinking_cursor,
                &self.thinking_phrases,
            ),
            FillerKind::Tool => (
                &self.thinking_clips,
                &self.thinking_cursor,
                &self.thinking_phrases,
            ),
            FillerKind::Thinking => (&self.tool_clips, &self.tool_cursor, &self.tool_phrases),
        };
        if clips.is_empty() {
            return None;
        }
        let idx = cursor.fetch_add(1, Ordering::Relaxed) % clips.len();
        let chunks_i16: Vec<Vec<i16>> = clips[idx]
            .chunks(AUDIO_OUT_SAMPLES_PER_CHUNK)
            .filter(|c| !c.is_empty())
            .map(|c| c.to_vec())
            .collect();
        if chunks_i16.is_empty() {
            return None;
        }
        let phrase_text = phrases.get(idx).cloned().unwrap_or_default();
        Some(SelectedFillerClip {
            chunks_i16,
            phrase_index: idx,
            phrase_text,
        })
    }

    /// Selects the next pre-cached filler clip for `kind` in strict round-robin order (never
    /// repeating consecutively when the selected pool has `>= 2` clips) and slices it into 160 ms
    /// (3,840-sample @ 24 kHz) `i16` PCM chunks. Falls back to the other pool if `kind` is empty.
    pub fn next_clip_i16_chunks_for(&self, kind: FillerKind) -> Vec<Vec<i16>> {
        self.next_clip_with_meta(kind)
            .map(|s| s.chunks_i16)
            .unwrap_or_default()
    }

    /// Context-bucketed thinking filler selection carrying exact `phrase_index` and `phrase_text`
    /// for L1 `filler_emit` telemetry.
    pub(crate) fn next_thinking_clip_with_meta_for_bucket(
        &self,
        bucket: ThinkingFillerBucket,
    ) -> Option<SelectedFillerClip> {
        if bucket == ThinkingFillerBucket::Skip {
            return None;
        }
        if self.thinking_clips.len() < 4 {
            return self.next_clip_with_meta(FillerKind::Thinking);
        }
        let mid = self.thinking_clips.len() / 2;
        let (offset, slice, cursor) = match bucket {
            ThinkingFillerBucket::Soft => {
                (0, &self.thinking_clips[..mid], &self.soft_thinking_cursor)
            }
            ThinkingFillerBucket::Analytical => (
                mid,
                &self.thinking_clips[mid..],
                &self.analytical_thinking_cursor,
            ),
            ThinkingFillerBucket::Skip => unreachable!(),
        };
        if slice.is_empty() {
            return None;
        }
        let rel_idx = cursor.fetch_add(1, Ordering::Relaxed) % slice.len();
        let phrase_index = offset + rel_idx;
        let chunks_i16: Vec<Vec<i16>> = slice[rel_idx]
            .chunks(AUDIO_OUT_SAMPLES_PER_CHUNK)
            .filter(|c| !c.is_empty())
            .map(|c| c.to_vec())
            .collect();
        if chunks_i16.is_empty() {
            return None;
        }
        let phrase_text = self
            .thinking_phrases
            .get(phrase_index)
            .cloned()
            .unwrap_or_default();
        Some(SelectedFillerClip {
            chunks_i16,
            phrase_index,
            phrase_text,
        })
    }

    /// Selects a thinking filler clip according to the lightweight conversation-context bucket:
    /// - [`ThinkingFillerBucket::Skip`]: returns empty `Vec` (urgent follow-up / post-barge-in);
    /// - [`ThinkingFillerBucket::Soft`]: rotates over `[0..mid]` (casual / low-energy fillers);
    /// - [`ThinkingFillerBucket::Analytical`]: rotates over `[mid..]` (reasoning fillers).
    ///
    /// Guarantees zero consecutive repeats whenever the bucket contains `>= 2` clips.
    pub fn next_thinking_clip_i16_chunks_for_bucket(
        &self,
        bucket: ThinkingFillerBucket,
    ) -> Vec<Vec<i16>> {
        self.next_thinking_clip_with_meta_for_bucket(bucket)
            .map(|s| s.chunks_i16)
            .unwrap_or_default()
    }

    /// Selects the next pre-cached filler clip for `kind` as normalized `[-1.0, 1.0]` `f32`
    /// 160 ms chunks ready for `LiveEchoGuard` reference tracking and `P1aCoreStepper` playback.
    #[cfg(test)]
    pub fn next_clip_f32_chunks_for(&self, kind: FillerKind) -> Vec<Vec<f32>> {
        self.next_clip_i16_chunks_for(kind)
            .into_iter()
            .map(|chunk| chunk.into_iter().map(|s| (s as f32) / 32_768.0).collect())
            .collect()
    }
}

/// Strips Markdown formatting, fenced/inline code markers, list numbering, URL links, and common
/// LaTeX commands from text and applies [`ExecutionHarness::normalize_for_spoken_tts`] for natural
/// Chinese speech.
#[cfg(test)]
pub fn sanitize_spoken_escalation_text(raw: &str) -> String {
    sanitize_spoken_escalation_text_with_harness(raw, &ExecutionHarness::shared_default())
}

/// Harness-backed variant of [`sanitize_spoken_escalation_text`], wiring the harness's
/// [`PronunciationTable`] directly into foreground `Model escalation` spoken output.
pub fn sanitize_spoken_escalation_text_with_harness(
    raw: &str,
    harness: &ExecutionHarness,
) -> String {
    let mut s = raw.replace("\r\n", "\n").replace('\r', "\n");

    // 1. Strip fenced code block markers (` ```lang ` -> newline) without losing explanatory prose.
    s = strip_fenced_code_markers(&s);

    // 2. Replace Markdown links `[label](url)` -> `label`.
    s = strip_markdown_links(&s);

    // 3. Simplify common LaTeX constructs & strip `$` / `$$` math delimiters.
    s = sanitize_latex_inline(&s);

    // 4. Clean line-leading Markdown headings, blockquotes, bullet markers, and numbered lists.
    let mut cleaned_lines: Vec<String> = Vec::new();
    for line in s.lines() {
        let mut t = line.trim();
        loop {
            let next = t
                .trim_start_matches('#')
                .trim_start_matches('>')
                .trim_start();
            if next.len() != t.len() {
                t = next;
                continue;
            }
            if let Some(rest) = t
                .strip_prefix("- ")
                .or_else(|| t.strip_prefix("* "))
                .or_else(|| t.strip_prefix("+ "))
                .or_else(|| t.strip_prefix("• "))
                .or_else(|| t.strip_prefix("· "))
            {
                t = rest.trim_start();
                continue;
            }
            if let Some(rest) = strip_leading_list_number(t) {
                t = rest.trim_start();
                continue;
            }
            break;
        }
        if t.starts_with('|') && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' ')) {
            continue;
        }
        if !t.is_empty() {
            cleaned_lines.push(t.to_string());
        }
    }

    let mut joined = String::with_capacity(s.len());
    for line in cleaned_lines {
        if !joined.is_empty() {
            let last = joined.chars().last();
            if last.is_some_and(|c| !is_any_clause_punct(c)) {
                joined.push('，');
            }
        }
        joined.push_str(&line);
    }

    // 5. Strip residual inline Markdown emphasis/code/table characters (`**`, `__`, `` ` ``, `*`, `~`, `|`).
    let mut out = String::with_capacity(joined.len());
    let mut prev_space = false;
    for ch in joined.chars() {
        match ch {
            '*' | '`' | '~' | '|' => {}
            '_' => {
                if !prev_space && !out.is_empty() {
                    // Drop underscore for spoken TTS fluency.
                }
            }
            ' ' | '\t' => {
                if !prev_space && !out.is_empty() {
                    out.push(' ');
                    prev_space = true;
                }
            }
            _ => {
                out.push(ch);
                prev_space = false;
            }
        }
    }

    let collapsed = collapse_redundant_punct(out.trim());
    harness.normalize_for_spoken_tts(&collapsed)
}

fn strip_fenced_code_markers(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for line in input.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn strip_markdown_links(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(open_b) = rest.find('[') {
        out.push_str(&rest[..open_b]);
        let after_open = &rest[open_b + 1..];
        if let Some(close_b) = after_open.find("](") {
            let label = &after_open[..close_b];
            let after_mid = &after_open[close_b + 2..];
            if let Some(close_p) = after_mid.find(')') {
                if out.ends_with('!') {
                    out.pop();
                }
                out.push_str(label);
                rest = &after_mid[close_p + 1..];
                continue;
            }
        }
        out.push('[');
        rest = after_open;
    }
    out.push_str(rest);
    out
}

fn sanitize_latex_inline(input: &str) -> String {
    let mut s = input
        .replace("$$", "")
        .replace('$', "")
        .replace("\\(", "")
        .replace("\\)", "")
        .replace("\\[", "")
        .replace("\\]", "");

    while let Some(idx) = s.find("\\frac{") {
        let after = &s[idx + 6..];
        if let Some(close1) = after.find('}') {
            let num = &after[..close1];
            let rest1 = &after[close1 + 1..];
            if let Some(rest2) = rest1.strip_prefix('{')
                && let Some(close2) = rest2.find('}')
            {
                let den = &rest2[..close2];
                let replacement = format!("{num}除以{den}");
                let end = idx + 6 + close1 + 1 + 1 + close2 + 1;
                s.replace_range(idx..end, &replacement);
                continue;
            }
        }
        break;
    }

    for (cmd, spoken) in [
        ("\\times", "乘以"),
        ("\\cdot", "乘以"),
        ("\\div", "除以"),
        ("\\pm", "正负"),
        ("\\approx", "约等于"),
        ("\\neq", "不等于"),
        ("\\leq", "小于等于"),
        ("\\le", "小于等于"),
        ("\\geq", "大于等于"),
        ("\\ge", "大于等于"),
        ("\\sqrt", "根号"),
        ("\\infty", "无穷大"),
        ("\\pi", "派"),
        ("\\alpha", "阿尔法"),
        ("\\beta", "贝塔"),
        ("\\gamma", "伽马"),
        ("\\theta", "西塔"),
        ("\\lambda", "拉姆达"),
        ("\\sum", "求和"),
    ] {
        s = s.replace(cmd, spoken);
    }

    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    chars.next();
                }
            }
            '{' | '}' => {}
            '^' => out.push_str("的次方"),
            _ => out.push(ch),
        }
    }
    out
}

fn strip_leading_list_number(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i > 3 {
        return None;
    }
    let rest = &s[i..];
    if let Some(after) = rest
        .strip_prefix(". ")
        .or_else(|| rest.strip_prefix(") "))
        .or_else(|| rest.strip_prefix('、'))
        .or_else(|| rest.strip_prefix('．'))
    {
        return Some(after);
    }
    None
}

fn is_strong_sentence_punct(ch: char) -> bool {
    matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n')
}

fn is_soft_clause_punct(ch: char) -> bool {
    matches!(ch, '，' | '；' | '：' | ',' | ';' | ':')
}

fn is_any_clause_punct(ch: char) -> bool {
    is_strong_sentence_punct(ch) || is_soft_clause_punct(ch)
}

fn collapse_redundant_punct(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_punct: Option<char> = None;
    for ch in s.chars() {
        if is_any_clause_punct(ch) {
            if prev_punct.is_some() {
                if is_strong_sentence_punct(ch) && prev_punct.is_some_and(is_soft_clause_punct) {
                    out.pop();
                    out.push(ch);
                    prev_punct = Some(ch);
                }
                continue;
            }
            out.push(ch);
            prev_punct = Some(ch);
        } else {
            out.push(ch);
            prev_punct = None;
        }
    }
    out
}

/// Incremental streaming clause splitter with spoken sanitization and a hard `max_chars` cap.
///
/// Emits the first spoken clause as soon as the first natural break (or soft char bound) arrives
/// so `ClauseAudio` TTS starts speaking immediately, and closes naturally at the nearest sentence
/// end before exceeding `max_chars` (default `450`).
#[derive(Clone, Debug)]
pub struct SpokenClauseSplitter {
    max_chars: usize,
    harness: Arc<ExecutionHarness>,
    raw_buf: String,
    in_code_fence: bool,
    emitted_chars: usize,
    emitted_clauses: usize,
    reached_limit: bool,
}

impl SpokenClauseSplitter {
    pub fn new(max_chars: usize) -> Self {
        Self::with_harness(max_chars, ExecutionHarness::shared_default())
    }

    pub fn with_harness(max_chars: usize, harness: Arc<ExecutionHarness>) -> Self {
        Self {
            max_chars: max_chars.max(16),
            harness,
            raw_buf: String::new(),
            in_code_fence: false,
            emitted_chars: 0,
            emitted_clauses: 0,
            reached_limit: false,
        }
    }

    pub fn emitted_chars(&self) -> usize {
        self.emitted_chars
    }

    pub fn reached_limit(&self) -> bool {
        self.reached_limit
    }

    /// Feeds one raw `delta.content` chunk and returns zero or more ready spoken clauses.
    pub fn push_delta(&mut self, delta: &str) -> Vec<String> {
        if self.reached_limit || delta.is_empty() {
            return Vec::new();
        }
        self.raw_buf.push_str(delta);
        self.drain_ready(false)
    }

    /// Flushes any trailing buffered text at stream EOF.
    pub fn finish(&mut self) -> Vec<String> {
        if self.reached_limit {
            self.raw_buf.clear();
            return Vec::new();
        }
        self.drain_ready(true)
    }

    fn drain_ready(&mut self, flush_all: bool) -> Vec<String> {
        let mut ready = Vec::new();
        loop {
            if self.reached_limit {
                self.raw_buf.clear();
                break;
            }
            if self.consume_leading_fence_if_present(flush_all) {
                continue;
            }
            if !flush_all && self.raw_buf.trim_start().starts_with("``") {
                break;
            }

            let split_byte = if flush_all {
                if self.raw_buf.trim().is_empty() {
                    self.raw_buf.clear();
                    break;
                }
                self.raw_buf.len()
            } else {
                match self.find_streaming_split_byte() {
                    Some(idx) => idx,
                    None => break,
                }
            };

            let piece: String = self.raw_buf.drain(..split_byte).collect();
            let clean = sanitize_spoken_escalation_text_with_harness(&piece, &self.harness);
            if clean.is_empty() {
                if flush_all {
                    break;
                }
                continue;
            }
            if let Some(bounded) = self.accept_bounded_clause(clean) {
                ready.push(bounded);
            }
            if flush_all || self.reached_limit {
                break;
            }
        }
        ready
    }

    fn consume_leading_fence_if_present(&mut self, flush_all: bool) -> bool {
        let trimmed_offset = self.raw_buf.len() - self.raw_buf.trim_start().len();
        let rest = &self.raw_buf[trimmed_offset..];
        if rest.starts_with("```") {
            if let Some(nl) = rest.find('\n') {
                self.raw_buf.drain(..trimmed_offset + nl + 1);
                self.in_code_fence = !self.in_code_fence;
                return true;
            } else if flush_all {
                self.raw_buf.drain(..trimmed_offset + 3);
                self.in_code_fence = !self.in_code_fence;
                return true;
            }
        }
        false
    }

    fn find_streaming_split_byte(&self) -> Option<usize> {
        find_clause_split_byte_with_harness(
            &self.raw_buf,
            self.emitted_clauses == 0,
            self.harness.escalation_clause_split_policy(),
            &self.harness,
        )
    }

    fn accept_bounded_clause(&mut self, clause: String) -> Option<String> {
        let remaining = self.max_chars.saturating_sub(self.emitted_chars);
        if remaining == 0 {
            self.reached_limit = true;
            return None;
        }
        let len = clause.chars().count();
        if len <= remaining {
            self.emitted_chars += len;
            self.emitted_clauses += 1;
            if self.emitted_chars >= self.max_chars {
                self.reached_limit = true;
            }
            return Some(clause);
        }

        self.reached_limit = true;
        let truncated = truncate_at_natural_boundary(&clause, remaining);
        if truncated.is_empty() {
            return None;
        }
        self.emitted_chars += truncated.chars().count();
        self.emitted_clauses += 1;
        Some(truncated)
    }
}

pub(crate) fn truncate_at_natural_boundary(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return text.to_string();
    }

    let limit = max_chars.min(chars.len());
    if let Some(pos) = (0..limit)
        .rev()
        .find(|&i| is_strong_sentence_punct(chars[i]) && chars[i] != '\n')
    {
        return chars[..=pos].iter().collect();
    }

    if let Some(pos) = (0..limit).rev().find(|&i| is_soft_clause_punct(chars[i])) {
        let mut s: String = chars[..pos].iter().collect();
        let trimmed = s.trim_end();
        if !trimmed.is_empty() {
            s = trimmed.to_string();
            s.push('。');
            return s;
        }
    }

    if max_chars <= 2 {
        return chars[..limit].iter().collect();
    }
    let s: String = chars[..max_chars - 1].iter().collect();
    let trimmed = s.trim_end().to_string();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = trimmed;
    if !out.chars().last().is_some_and(is_strong_sentence_punct) {
        out.push('。');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        clause_audio::count_visible_chars, model_escalation::DEFAULT_ESCALATION_MAX_CHARS,
    };

    #[test]
    fn spoken_symbol_normalization_covers_temperatures_negatives_percents_dates_and_times() {
        assert_eq!(normalize_for_spoken_tts("今天12-20°C"), "今天12到20摄氏度");
        assert_eq!(normalize_for_spoken_tts("气温12~20℃"), "气温12到20摄氏度");
        assert_eq!(normalize_for_spoken_tts("最低-5°C"), "最低零下5摄氏度");
        assert_eq!(normalize_for_spoken_tts("-10~-2℃"), "零下10到零下2摄氏度");
        assert_eq!(normalize_for_spoken_tts("湿度85%"), "湿度百分之85");
        assert_eq!(normalize_for_spoken_tts("降幅-12.5%"), "降幅负百分之12.5");
        assert_eq!(
            normalize_for_spoken_tts("日期是2026-12-28，时间14:30"),
            "日期是2026年12月28日，时间14点30分"
        );
        assert_eq!(
            normalize_for_spoken_tts("精确时间14:30:05"),
            "精确时间14点30分05秒"
        );
        assert_eq!(
            normalize_for_spoken_tts("访问 127.0.0.1:8765 查看状态"),
            "访问 127.0.0.1:8765 查看状态"
        );
    }

    #[test]
    fn filler_audio_cache_rotates_thinking_and_tool_fillers_without_consecutive_repeats() {
        assert!(
            THINKING_FILLER_PHRASES.len() >= 3 && THINKING_FILLER_PHRASES.len() <= 4,
            "expected 3..=4 natural thinking filler phrases, got {}",
            THINKING_FILLER_PHRASES.len()
        );
        let tool_clips = vec![vec![100i16; 320], vec![200i16; 320]];
        let thinking_clips = vec![
            vec![1_000i16; 320],
            vec![2_000i16; 320],
            vec![3_000i16; 320],
            vec![4_000i16; 320],
        ];
        let cache = FillerAudioCache::from_tool_and_thinking_clips(tool_clips, thinking_clips);
        assert_eq!(cache.tool_len(), 2);
        assert_eq!(cache.thinking_len(), 4);
        assert!(!cache.is_empty());

        let mut prev_thinking: Option<i16> = None;
        let mut seen_thinking = Vec::new();
        for _ in 0..8 {
            let chunks = cache.next_clip_i16_chunks_for(FillerKind::Thinking);
            assert_eq!(chunks.len(), 1);
            let marker = chunks[0][0];
            if let Some(prev) = prev_thinking {
                assert_ne!(
                    marker, prev,
                    "thinking filler must never repeat consecutively"
                );
            }
            prev_thinking = Some(marker);
            seen_thinking.push(marker);
        }
        assert_eq!(
            seen_thinking,
            vec![1_000, 2_000, 3_000, 4_000, 1_000, 2_000, 3_000, 4_000]
        );

        let t0 = cache.next_clip_i16_chunks()[0][0];
        let t1 = cache.next_clip_i16_chunks_for(FillerKind::Tool)[0][0];
        assert_eq!((t0, t1), (100, 200));

        let f32_chunks = cache.next_clip_f32_chunks_for(FillerKind::Thinking);
        assert_eq!(f32_chunks.len(), 1);
        assert!((f32_chunks[0][0] - (1_000.0 / 32_768.0)).abs() < 1e-6);

        let thinking_only = FillerAudioCache::from_thinking_i16_clips(vec![vec![5_000i16; 160]]);
        assert_eq!(thinking_only.next_clip_i16_chunks()[0][0], 5_000);

        assert!(
            cache
                .next_thinking_clip_i16_chunks_for_bucket(ThinkingFillerBucket::Skip)
                .is_empty(),
            "Skip bucket (UrgentFollowUp) must emit zero thinking filler chunks"
        );
        let soft_seq: Vec<i16> = (0..4)
            .map(|_| {
                cache.next_thinking_clip_i16_chunks_for_bucket(ThinkingFillerBucket::Soft)[0][0]
            })
            .collect();
        let ana_seq: Vec<i16> = (0..4)
            .map(|_| {
                cache.next_thinking_clip_i16_chunks_for_bucket(ThinkingFillerBucket::Analytical)[0]
                    [0]
            })
            .collect();
        assert_eq!(soft_seq, vec![1_000, 2_000, 1_000, 2_000]);
        assert_eq!(ana_seq, vec![3_000, 4_000, 3_000, 4_000]);
    }

    #[test]
    fn spoken_tts_normalization_expands_units_tech_terms_symbols_and_custom_pronunciation_table() {
        assert_eq!(
            normalize_for_spoken_tts("延迟160ms，采样率24kHz，增益-7.5dB，内存16GB"),
            "延迟160毫秒，采样率24千赫兹，增益负7.5分贝，内存16吉字节"
        );
        assert_eq!(
            normalize_for_spoken_tts("车速120km/h，画面60fps，价格￥199或$29.5"),
            "车速120公里每小时，画面60帧每秒，价格199元或29.5美元"
        );
        assert_eq!(
            normalize_for_spoken_tts("升级到v1.2.3后支持C++和C#以及CI/CD与UI/UX"),
            "升级到版本1点2点3后支持C加加和C夏普以及持续集成和部署与界面和体验"
        );
        assert_eq!(
            normalize_for_spoken_tts("Rust vs Go：阈值>=0.85，误差±0.02，支持开启/关闭和研发&测试"),
            "Rust 对比 Go：阈值大于等于0.85，误差正负0.02，支持开启或关闭和研发和测试"
        );
        assert_eq!(
            normalize_for_spoken_tts("访问 127.0.0.1:8765 的 /health 接口查看状态"),
            "访问 127.0.0.1:8765 的 /health 接口查看状态"
        );

        let empty = PronunciationTable::new();
        assert!(empty.is_empty());
        assert_eq!(
            normalize_for_spoken_tts_with_table("这是 good 项目", Some(&empty)),
            "这是 good 项目"
        );

        let kv = PronunciationTable::from_key_value_lines(
            "# personal dictionary\nLFM3=液体模型三代\ngo=构语言\n",
        );
        assert_eq!(kv.len(), 2);
        assert_eq!(
            normalize_for_spoken_tts_with_table("LFM3 在 good 场景里用 go 跑 160ms", Some(&kv)),
            "液体模型三代 在 good 场景里用 构语言 跑 160毫秒"
        );

        let from_json =
            PronunciationTable::from_json_str(r#"{"omni-rs":"全模态引擎","omni":"全模态"}"#)
                .unwrap();
        assert_eq!(
            normalize_for_spoken_tts_with_table("omni-rs 比 omni 更快", Some(&from_json)),
            "全模态引擎 比 全模态 更快"
        );
    }

    #[test]
    fn trim_filler_tail_pcm_removes_trailing_silence_cliff_and_fades_edges() {
        let sr = 24_000_u32;
        let mut raw = vec![0.0_f32; 4_800];
        raw.extend(std::iter::repeat_n(0.25_f32, 7_200));
        raw.extend(std::iter::repeat_n(0.0_f32, 9_600));
        let trimmed = trim_filler_tail_pcm(&raw, sr);
        assert!(
            trimmed.len() < 9_600,
            "trailing silence cliff must be tightly trimmed, got {} samples",
            trimmed.len()
        );
        assert!(trimmed[0].abs() < 1e-4);
        assert!(trimmed[trimmed.len() - 1].abs() < 1e-4);
    }

    #[test]
    fn splitter_strips_markdown_latex_and_truncates_1000_char_output_at_sentence_end() {
        let mut splitter = SpokenClauseSplitter::new(DEFAULT_ESCALATION_MAX_CHARS);
        let md_intro = "## **结论**\n1. 量子纠缠满足公式 $\\frac{1}{2} \\times 100\\%$，详见 [资料](https://example.com)。\n```python\nprint('hi')\n```\n";
        let mut clauses = splitter.push_delta(md_intro);

        for idx in 0..45 {
            let sentence = format!(
                "第{idx}句解释两个纠缠粒子在测量时会呈现瞬时强关联，但无法超光速传递信息。"
            );
            clauses.extend(splitter.push_delta(&sentence));
        }
        clauses.extend(splitter.finish());

        assert!(splitter.reached_limit());
        assert!(!clauses.is_empty());
        let joined = clauses.join("");
        let total_chars = joined.chars().count();
        assert!(
            total_chars <= DEFAULT_ESCALATION_MAX_CHARS,
            "expected <= 450 chars, got {total_chars}: {joined}"
        );
        assert!(
            joined.ends_with('。') || joined.ends_with('！') || joined.ends_with('？'),
            "truncated output must close naturally at sentence end: {joined}"
        );
        for forbidden in [
            "##", "**", "```", "$", "\\frac", "\\times", "https://", "[", "]",
        ] {
            assert!(
                !joined.contains(forbidden),
                "sanitized spoken text must strip {forbidden:?}: {joined}"
            );
        }
        assert!(
            joined.contains("1除以2") && joined.contains("百分之100"),
            "LaTeX and percentage should normalize for Chinese TTS: {joined}"
        );
    }

    #[test]
    fn spoken_clause_splitter_avoids_two_char_micro_cuts_and_merges_subsequent_phrases() {
        let mut splitter = SpokenClauseSplitter::new(DEFAULT_ESCALATION_MAX_CHARS);
        let mut clauses = splitter.push_delta("好！我们先看核心原因，");
        clauses.extend(
            splitter.push_delta("第一步把日志导出来，第二步看超时配置，最后重启服务就行了。"),
        );
        clauses.extend(splitter.finish());

        assert!(
            !clauses.iter().any(|c| count_visible_chars(c) <= 2),
            "must never emit <=2-char micro-clauses: {clauses:?}"
        );
        assert!(
            clauses[0].starts_with("好！"),
            "short 1-char exclamation must stay attached to first clause: {clauses:?}"
        );
        assert!(
            clauses.len() <= 3,
            "subsequent clauses should merge into prosodic breath groups: {clauses:?}"
        );
    }
}
