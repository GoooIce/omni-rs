//! Streaming foreground `Model escalation` client backed by OpenAI-compatible SSE
//! (`POST /v1/chat/completions` with `"stream": true`, ADR-0023).
//!
//! Deep module encapsulating:
//! - Spoken Chinese system prompt & shared pure-text context construction via
//!   [`build_conversation_chat_messages`] (`[optional Session summary]` + near-window
//!   `LiveTextHistory` + current `user_text`, zero raw audio);
//! - SSE line parsing that strictly ignores `delta.reasoning_content` / `delta.reasoning`;
//! - Incremental Markdown / LaTeX / code-block stripping, spoken symbol normalization
//!   ([`normalize_for_spoken_tts`]), natural punctuation clause splitting, and hard `max_chars`
//!   (`450` char) natural sentence-end truncation with immediate upstream stream termination;
//! - Pluggable [`EscalationStreamProvider`] trait (`MagpieSseEscalationProvider` reusing
//!   `ureq 2.12.1` `into_reader()` inside `tokio::task::spawn_blocking` for production;
//!   deterministic zero-network providers for unit & loopback tests) with cooperative instant
//!   cancellation via `Arc<AtomicBool>` on `YIELD_BARGE_IN`.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::{
    sync::mpsc as tokio_mpsc,
    time::{Instant as TokioInstant, MissedTickBehavior},
};

use crate::{
    background_tasks::{DEFAULT_BACKEND_BASE_URL, build_conversation_chat_messages},
    live_mic::LiveHistoryEntry,
    outbound_http::{
        JsonPostRequest, OutboundHttpClient, OutboundHttpError, normalize_chat_completions_url,
        resolve_bearer_api_key,
    },
    tool_runtime::normalize_for_spoken_tts,
};

/// Default low-TTFT foreground `Model escalation` model (ADR-0023: measured 1.29 s first clause).
pub const DEFAULT_ESCALATION_MODEL: &str = "auto/deepseek-flash";

/// Default maximum wait (ms) for the first spoken clause before fail-open fallback to local 2B.
pub const DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS: u64 = 6_000;

/// Default end-to-end streaming timeout (ms) for one foreground escalation turn.
pub const DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS: u64 = 30_000;

/// Default hard spoken character ceiling (`450` chars, closed naturally at nearest sentence end).
pub const DEFAULT_ESCALATION_MAX_CHARS: usize = 450;

/// Default grace period (ms) before playing a pre-cached thinking filler clip.
pub const DEFAULT_ESCALATION_FILLER_GRACE_MS: u64 = 250;

/// Maximum near-window `LiveTextHistory` entries forwarded to foreground `Model escalation`.
pub const MAX_ESCALATION_HISTORY_TURNS: usize = 5;

const MIN_ESCALATION_FIRST_CLAUSE_CHARS: usize = 4;
const MIN_ESCALATION_CLAUSE_CHARS: usize = 6;
const FIRST_CLAUSE_SOFT_MAX_CHARS: usize = 26;
const SUBSEQUENT_CLAUSE_SOFT_MAX_CHARS: usize = 36;

/// Spoken-first Chinese system prompt for foreground `Model escalation` (ADR-0023).
pub const MODEL_ESCALATION_SYSTEM_PROMPT: &str = "\
你正在参与实时中文语音对话，你的回答会直接交给语音合成逐句朗读。\
请严格遵守以下要求：\
1. 使用自然、简洁、口语化的中文表达，先直接给出结论，再用两到四句话把核心原因或步骤讲清楚，总体控制在三到五句以内。\
2. 严禁输出任何 Markdown 标记、项目符号、列表编号、代码块、表格、网址链接或 LaTeX 数学公式；遇到数学符号或英文缩写请直接用自然中文口语念出来。\
3. 严禁编造实时或无法确认的信息：如果用户询问当前或未来天气、实时股价、新闻、或要求你直接操作本地软件和智能设备而当前没有对应工具，请诚实直接地说明你暂时无法直接查询或操作，并给出简短替代建议。";

/// Runtime configuration for foreground streaming `Model escalation`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelEscalationConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub first_clause_timeout_ms: u64,
    pub total_timeout_ms: u64,
    pub max_chars: usize,
    pub filler_enabled: bool,
    pub filler_grace_ms: u64,
}

impl Default for ModelEscalationConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_BACKEND_BASE_URL.to_string(),
            model: DEFAULT_ESCALATION_MODEL.to_string(),
            api_key: None,
            first_clause_timeout_ms: DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS,
            total_timeout_ms: DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS,
            max_chars: DEFAULT_ESCALATION_MAX_CHARS,
            filler_enabled: true,
            filler_grace_ms: DEFAULT_ESCALATION_FILLER_GRACE_MS,
        }
    }
}

impl ModelEscalationConfig {
    /// Returns a disabled escalation configuration (`model = "off"`).
    pub fn disabled() -> Self {
        Self {
            model: "off".to_string(),
            ..Self::default()
        }
    }

    /// Returns `true` when foreground `Model escalation` is configured and enabled.
    pub fn is_enabled(&self) -> bool {
        let model = self.model.trim();
        !model.is_empty() && !model.eq_ignore_ascii_case("off") && !self.base_url.trim().is_empty()
    }

    /// Resolves the OpenAI-compatible `/chat/completions` URL.
    pub fn chat_completions_url(&self) -> String {
        normalize_chat_completions_url(&self.base_url)
    }

    /// Resolves the optional Bearer API key from config or environment (`LFM3_BACKEND_API_KEY` /
    /// `MAGPIE_API_KEY` / `OPENAI_API_KEY`), matching
    /// [`crate::BackendDelegationConfig::effective_api_key`].
    pub fn effective_api_key(&self) -> Option<String> {
        resolve_bearer_api_key(self.api_key.as_deref())
    }
}

/// Request payload dispatched to [`EscalationStreamProvider::start_stream`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EscalationRequest {
    pub turn_epoch: u64,
    pub user_text: String,
    pub session_summary: Option<String>,
    pub recent_entries: Vec<LiveHistoryEntry>,
    pub max_chars: usize,
}

/// Incremental events emitted by an [`EscalationStreamProvider`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EscalationStreamEvent {
    /// One spoken-ready Chinese clause ready for immediate `ClauseAudio` TTS playback.
    Clause(String),
    /// Upstream stream completed cleanly (or stopped naturally at `max_chars`).
    Done {
        total_chars: usize,
        truncated_at_limit: bool,
    },
    /// Upstream transport/HTTP/timeout/parse failure.
    Error(String),
}

/// Pluggable streaming foreground `Model escalation` seam.
///
/// Production mounts [`MagpieSseEscalationProvider`]; weight-free / zero-network tests mount
/// deterministic mock providers without touching TCP sockets.
pub trait EscalationStreamProvider: Send + Sync {
    fn config(&self) -> &ModelEscalationConfig;

    fn is_enabled(&self) -> bool {
        self.config().is_enabled()
    }

    /// Starts streaming foreground escalation for `request`. Setting `cancel_flag` to `true`
    /// (or dropping the returned receiver) cooperatively aborts the upstream SSE request.
    fn start_stream(
        &self,
        request: EscalationRequest,
        cancel_flag: Arc<AtomicBool>,
    ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent>;
}

/// Builds the pure-text OpenAI `/chat/completions` `messages` list for foreground `Model escalation`
/// using the shared [`build_conversation_chat_messages`] constructor (`[optional Session summary]`
/// + up to `MAX_ESCALATION_HISTORY_TURNS` near-window turns + current `user_text`).
pub fn build_escalation_chat_messages(
    session_summary: Option<&str>,
    history_entries: &[LiveHistoryEntry],
    user_text: &str,
) -> Vec<Value> {
    build_conversation_chat_messages(
        MODEL_ESCALATION_SYSTEM_PROMPT,
        session_summary,
        history_entries,
        MAX_ESCALATION_HISTORY_TURNS,
        user_text.trim(),
    )
}

/// Action decoded from a single Server-Sent Events (`text/event-stream`) line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SseLineAction {
    Ignore,
    ContentDelta(String),
    Done,
}

/// Parses one raw SSE line from an OpenAI-compatible streaming `/chat/completions` response.
/// Strictly ignores `delta.reasoning_content` / `delta.reasoning` so chain-of-thought never leaks
/// into spoken TTS.
pub fn parse_sse_data_line(raw_line: &str) -> SseLineAction {
    let line = raw_line.trim();
    if line.is_empty() || line.starts_with(':') {
        return SseLineAction::Ignore;
    }
    let Some(rest) = line.strip_prefix("data:") else {
        return SseLineAction::Ignore;
    };
    let payload = rest.trim();
    if payload.is_empty() {
        return SseLineAction::Ignore;
    }
    if payload == "[DONE]" {
        return SseLineAction::Done;
    }
    let Ok(parsed) = serde_json::from_str::<Value>(payload) else {
        return SseLineAction::Ignore;
    };
    let Some(choice) = parsed
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
    else {
        return SseLineAction::Ignore;
    };
    let content = choice
        .get("delta")
        .and_then(|d| d.get("content"))
        .or_else(|| choice.get("text"));
    match content {
        Some(Value::String(s)) if !s.is_empty() => SseLineAction::ContentDelta(s.clone()),
        Some(Value::Array(parts)) => {
            let joined: String = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect();
            if joined.is_empty() {
                SseLineAction::Ignore
            } else {
                SseLineAction::ContentDelta(joined)
            }
        }
        _ => SseLineAction::Ignore,
    }
}

/// Strips Markdown formatting, fenced/inline code markers, list numbering, URL links, and common
/// LaTeX commands from text and applies [`normalize_for_spoken_tts`] for natural Chinese speech.
pub fn sanitize_spoken_escalation_text(raw: &str) -> String {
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
        // Strip leading headings (`#`, `##`, ...), blockquotes (`>`), and bullets (`-`, `*`, `•`).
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
        // Skip Markdown table separator rows like `|---|---|`.
        if t.starts_with('|') && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' ')) {
            continue;
        }
        if !t.is_empty() {
            cleaned_lines.push(t.to_string());
        }
    }

    // Join lines cleanly with natural comma pause if previous line lacks terminal punctuation.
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
                    // Preserve single underscore only inside identifiers? For spoken TTS, drop `_`.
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

    // Collapse duplicate punctuation like `，，` or `。，`.
    let collapsed = collapse_redundant_punct(out.trim());
    normalize_for_spoken_tts(&collapsed)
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
                // Remove leading `!` for Markdown images `![alt](url)`.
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

    // Expand `\frac{a}{b}` -> `a除以b`.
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

    // Strip any remaining unknown `\command` names and braces `{}` / `^`.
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
                // Keep stronger punctuation if replacing a soft one.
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
    raw_buf: String,
    in_code_fence: bool,
    emitted_chars: usize,
    emitted_clauses: usize,
    reached_limit: bool,
}

impl SpokenClauseSplitter {
    pub fn new(max_chars: usize) -> Self {
        Self {
            max_chars: max_chars.max(16),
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

    pub fn emitted_clauses(&self) -> usize {
        self.emitted_clauses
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
            // Strip complete fenced code block markers incrementally (` ```lang\n `).
            if self.consume_leading_fence_if_present(flush_all) {
                continue;
            }
            if !flush_all && self.raw_buf.trim_start().starts_with("``") {
                // Wait for a possible 3rd backtick of a code fence before flushing.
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
            let clean = sanitize_spoken_escalation_text(&piece);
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
        // Avoid splitting inside an unclosed inline `$...$` or `[label](url)` token if short.
        let min_soft = if self.emitted_clauses == 0 {
            MIN_ESCALATION_FIRST_CLAUSE_CHARS
        } else {
            MIN_ESCALATION_CLAUSE_CHARS
        };
        let soft_max = if self.emitted_clauses == 0 {
            FIRST_CLAUSE_SOFT_MAX_CHARS
        } else {
            SUBSEQUENT_CLAUSE_SOFT_MAX_CHARS
        };

        let mut visible = 0usize;
        let mut last_soft_break: Option<usize> = None;
        let mut last_space_break: Option<usize> = None;
        let mut dollar_count = 0usize;
        let mut open_bracket = false;

        for (byte_idx, ch) in self.raw_buf.char_indices() {
            let end_idx = byte_idx + ch.len_utf8();
            if ch == '$' {
                dollar_count += 1;
            } else if ch == '[' {
                open_bracket = true;
            } else if ch == ')' && open_bracket {
                open_bracket = false;
            }
            let inside_unclosed_markup = (dollar_count % 2 == 1) || open_bracket;

            if ch.is_alphanumeric() {
                visible += 1;
            }

            if !inside_unclosed_markup {
                if is_strong_sentence_punct(ch) && visible >= 2 {
                    return Some(end_idx);
                }
                if is_soft_clause_punct(ch) && visible >= min_soft {
                    return Some(end_idx);
                }
                if is_soft_clause_punct(ch) || ch == '、' {
                    last_soft_break = Some(end_idx);
                }
                if ch == ' ' && visible >= soft_max / 2 {
                    last_space_break = Some(end_idx);
                }
            }

            if visible >= soft_max {
                if let Some(sb) = last_soft_break {
                    return Some(sb);
                }
                if let Some(sp) = last_space_break {
                    return Some(sp);
                }
                if !inside_unclosed_markup || visible >= soft_max + 24 {
                    return Some(end_idx);
                }
            }
        }
        None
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

        // Exceeds hard cap: close naturally at the last sentence/clause boundary within `remaining`.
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

fn truncate_at_natural_boundary(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return text.to_string();
    }

    // 1. Prefer the last strong sentence ender (`。！？!?`) inside `max_chars`.
    let limit = max_chars.min(chars.len());
    if let Some(pos) = (0..limit)
        .rev()
        .find(|&i| is_strong_sentence_punct(chars[i]) && chars[i] != '\n')
    {
        return chars[..=pos].iter().collect();
    }

    // 2. Next prefer the last soft clause break (`，；：,;:`), turning it into a clean `。`.
    if let Some(pos) = (0..limit).rev().find(|&i| is_soft_clause_punct(chars[i])) {
        let mut s: String = chars[..pos].iter().collect();
        let trimmed = s.trim_end();
        if !trimmed.is_empty() {
            s = trimmed.to_string();
            s.push('。');
            return s;
        }
    }

    // 3. Fallback: cut cleanly at `max_chars - 1` and append `。` so total <= `max_chars`.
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

/// Production streaming [`EscalationStreamProvider`] calling local Magpie OpenAI-compatible SSE
/// (`POST /v1/chat/completions`, `"stream": true`) via `ureq 2.12.1` `resp.into_reader()` inside
/// `tokio::task::spawn_blocking`.
pub struct MagpieSseEscalationProvider {
    config: ModelEscalationConfig,
}

impl MagpieSseEscalationProvider {
    pub fn new(config: ModelEscalationConfig) -> Self {
        Self { config }
    }
}

impl EscalationStreamProvider for MagpieSseEscalationProvider {
    fn config(&self) -> &ModelEscalationConfig {
        &self.config
    }

    fn start_stream(
        &self,
        request: EscalationRequest,
        cancel_flag: Arc<AtomicBool>,
    ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        let cfg = self.config.clone();
        if !cfg.is_enabled() {
            let _ = tx.send(EscalationStreamEvent::Error(
                "model_escalation_disabled".into(),
            ));
            return rx;
        }

        tokio::spawn(async move {
            stream_magpie_sse(&cfg, &request, cancel_flag, tx).await;
        });
        rx
    }
}

async fn stream_magpie_sse(
    cfg: &ModelEscalationConfig,
    request: &EscalationRequest,
    cancel_flag: Arc<AtomicBool>,
    tx: tokio_mpsc::UnboundedSender<EscalationStreamEvent>,
) {
    if cancel_flag.load(Ordering::Acquire) || tx.is_closed() {
        return;
    }

    let started_at = TokioInstant::now();
    let first_timeout = Duration::from_millis(cfg.first_clause_timeout_ms.max(100));
    let total_timeout = Duration::from_millis(
        cfg.total_timeout_ms
            .max(cfg.first_clause_timeout_ms.max(100)),
    );
    let first_deadline = started_at + first_timeout;
    let total_deadline = started_at + total_timeout;

    let url = cfg.chat_completions_url();
    let api_key = cfg.effective_api_key();
    let messages = build_escalation_chat_messages(
        request.session_summary.as_deref(),
        &request.recent_entries,
        &request.user_text,
    );
    let body = json!({
        "model": cfg.model,
        "messages": messages,
        "stream": true,
        "reasoning_effort": "none",
    });

    let mut line_rx = OutboundHttpClient::shared().post_sse_lines(
        JsonPostRequest::new(url, body, total_timeout)
            .with_bearer_token(api_key)
            .with_header("Accept", "text/event-stream"),
        Arc::clone(&cancel_flag),
    );

    let max_chars = request.max_chars.min(cfg.max_chars).max(16);
    let mut splitter = SpokenClauseSplitter::new(max_chars);
    let mut emitted_any = false;
    let mut cancel_poll = tokio::time::interval(Duration::from_millis(25));
    cancel_poll.set_missed_tick_behavior(MissedTickBehavior::Skip);

    loop {
        if cancel_flag.load(Ordering::Acquire) || tx.is_closed() {
            return;
        }
        tokio::select! {
            biased;
            _ = tx.closed() => {
                cancel_flag.store(true, Ordering::Release);
                return;
            }
            _ = tokio::time::sleep_until(total_deadline) => {
                cancel_flag.store(true, Ordering::Release);
                let _ = tx.send(EscalationStreamEvent::Error(
                    "escalation_total_timeout".into(),
                ));
                return;
            }
            _ = tokio::time::sleep_until(first_deadline), if !emitted_any => {
                cancel_flag.store(true, Ordering::Release);
                let _ = tx.send(EscalationStreamEvent::Error(
                    "escalation_first_clause_timeout".into(),
                ));
                return;
            }
            _ = cancel_poll.tick() => {
                if cancel_flag.load(Ordering::Acquire) || tx.is_closed() {
                    return;
                }
            }
            maybe_item = line_rx.recv() => {
                let Some(item) = maybe_item else {
                    break;
                };
                if cancel_flag.load(Ordering::Acquire) || tx.is_closed() {
                    return;
                }
                match item {
                    Ok(line) => match parse_sse_data_line(&line) {
                        SseLineAction::Ignore => {}
                        SseLineAction::Done => break,
                        SseLineAction::ContentDelta(delta) => {
                            for clause in splitter.push_delta(&delta) {
                                emitted_any = true;
                                if tx.send(EscalationStreamEvent::Clause(clause)).is_err() {
                                    cancel_flag.store(true, Ordering::Release);
                                    return;
                                }
                            }
                            if splitter.reached_limit() {
                                cancel_flag.store(true, Ordering::Release);
                                let _ = tx.send(EscalationStreamEvent::Done {
                                    total_chars: splitter.emitted_chars(),
                                    truncated_at_limit: true,
                                });
                                return;
                            }
                        }
                    },
                    Err(err) => {
                        if !cancel_flag.load(Ordering::Acquire) {
                            let msg = match err {
                                OutboundHttpError::Status { status, body } => {
                                    let snippet: String = body.trim().chars().take(180).collect();
                                    format!("escalation_http_{status}: {snippet}")
                                }
                                OutboundHttpError::Timeout { .. } => {
                                    if !emitted_any {
                                        "escalation_first_clause_timeout".to_string()
                                    } else {
                                        "escalation_total_timeout".to_string()
                                    }
                                }
                                OutboundHttpError::Transport(t) => {
                                    format!("escalation_transport_error: {t}")
                                }
                                OutboundHttpError::ReadBody(e)
                                | OutboundHttpError::InvalidJson(e)
                                | OutboundHttpError::WorkerJoin(e) => {
                                    format!("escalation_stream_read_error: {e}")
                                }
                            };
                            let _ = tx.send(EscalationStreamEvent::Error(msg));
                        }
                        return;
                    }
                }
            }
        }
    }

    if cancel_flag.load(Ordering::Acquire) || tx.is_closed() {
        return;
    }
    for clause in splitter.finish() {
        if tx.send(EscalationStreamEvent::Clause(clause)).is_err() {
            return;
        }
    }
    let _ = tx.send(EscalationStreamEvent::Done {
        total_chars: splitter.emitted_chars(),
        truncated_at_limit: splitter.reached_limit(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn config_enabled_off_and_url_normalization() {
        let def = ModelEscalationConfig::default();
        assert!(def.is_enabled());
        assert_eq!(def.model, DEFAULT_ESCALATION_MODEL);
        assert_eq!(
            def.chat_completions_url(),
            "http://127.0.0.1:3425/v1/chat/completions"
        );
        assert_eq!(
            def.first_clause_timeout_ms,
            DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS
        );
        assert_eq!(def.total_timeout_ms, DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS);
        assert_eq!(def.max_chars, DEFAULT_ESCALATION_MAX_CHARS);
        assert!(def.filler_enabled);

        for off in ["off", "OFF", "", "   "] {
            let cfg = ModelEscalationConfig {
                model: off.into(),
                ..ModelEscalationConfig::default()
            };
            assert!(!cfg.is_enabled(), "model={off:?} must disable escalation");
        }
    }

    #[test]
    fn sse_parser_ignores_reasoning_content_and_extracts_content_deltas() {
        let reasoning_line =
            r#"data: {"choices":[{"delta":{"reasoning_content":"先思考一下量子力学"}}]}"#;
        assert_eq!(parse_sse_data_line(reasoning_line), SseLineAction::Ignore);

        let content_line = r#"data: {"choices":[{"delta":{"reasoning_content":"内部思路","content":"量子纠缠的核心是"}}]}"#;
        assert_eq!(
            parse_sse_data_line(content_line),
            SseLineAction::ContentDelta("量子纠缠的核心是".into())
        );

        assert_eq!(parse_sse_data_line("data: [DONE]"), SseLineAction::Done);
        assert_eq!(parse_sse_data_line(": keepalive"), SseLineAction::Ignore);
        assert_eq!(parse_sse_data_line(""), SseLineAction::Ignore);
    }

    #[test]
    fn splitter_strips_markdown_latex_and_truncates_1000_char_output_at_sentence_end() {
        let mut splitter = SpokenClauseSplitter::new(DEFAULT_ESCALATION_MAX_CHARS);
        let md_intro = "## **结论**\n1. 量子纠缠满足公式 $\\frac{1}{2} \\times 100\\%$，详见 [资料](https://example.com)。\n```python\nprint('hi')\n```\n";
        let mut clauses = splitter.push_delta(md_intro);

        // Push >1000 chars of repetitive Chinese sentences to test hard 450-char sentence-end cap.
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
    fn build_escalation_chat_messages_reuses_session_summary_and_near_window_history() {
        let hist = vec![LiveHistoryEntry::Qa {
            user_text: "我叫小明".into(),
            assistant_text: "你好小明。".into(),
        }];
        let msgs = build_escalation_chat_messages(
            Some("用户偏好简洁技术解释。"),
            &hist,
            "解释一下 Rust 的所有权",
        );
        assert_eq!(msgs[0]["role"], "system");
        assert!(
            msgs[0]["content"]
                .as_str()
                .unwrap()
                .contains("严禁输出任何 Markdown")
        );
        assert_eq!(msgs[1]["role"], "system");
        assert!(
            msgs[1]["content"]
                .as_str()
                .unwrap()
                .contains("用户偏好简洁技术解释")
        );
        assert_eq!(msgs[2]["content"], "我叫小明");
        assert_eq!(msgs[3]["content"], "你好小明。");
        assert_eq!(msgs[4]["content"], "解释一下 Rust 的所有权");
    }

    #[tokio::test]
    async fn magpie_sse_provider_parses_loopback_sse_filters_reasoning_and_cancels_cooperatively() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        fn read_full_http_request(stream: &mut std::net::TcpStream) -> String {
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 1024];
            let mut header_end = None;
            while header_end.is_none() {
                let n = stream.read(&mut tmp).unwrap_or(0);
                if n == 0 {
                    break;
                }
                req_buf.extend_from_slice(&tmp[..n]);
                header_end = req_buf.windows(4).position(|w| w == b"\r\n\r\n");
            }
            if let Some(end) = header_end {
                let headers = String::from_utf8_lossy(&req_buf[..end]);
                let content_len = headers
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while req_buf.len() < end + 4 + content_len {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                }
            }
            String::from_utf8_lossy(&req_buf).into_owned()
        }

        let server_thread = std::thread::spawn(move || {
            // Request 1: normal multi-chunk SSE with reasoning_content + content + [DONE].
            {
                let (mut stream, _) = listener.accept().unwrap();
                let req_raw = read_full_http_request(&mut stream);
                assert!(
                    req_raw.contains("\"reasoning_effort\":\"none\""),
                    "SSE escalation request must disable reasoning for low-TTFT voice playback: {req_raw}"
                );
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
                );
                let chunks = [
                    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"秘密推理过程不应朗读\"}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"**Rust** 所有权的核心是\"}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"每个值同一时刻只有一个所有者。\"}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"离开作用域就会自动释放内存，不需要垃圾回收。\"}}]}\n\n",
                    "data: [DONE]\n\n",
                ];
                for c in chunks {
                    let _ = stream.write_all(c.as_bytes());
                    let _ = stream.flush();
                }
                let _ = stream.shutdown(std::net::Shutdown::Write);
            }

            // Request 2: slow multi-chunk SSE cancelled cooperatively right after clause 1.
            {
                let (mut stream, _) = listener.accept().unwrap();
                let req_raw = read_full_http_request(&mut stream);
                assert!(
                    req_raw.contains("\"reasoning_effort\":\"none\""),
                    "SSE escalation request must disable reasoning for low-TTFT voice playback: {req_raw}"
                );
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                );
                let _ = stream.write_all(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"\xe7\xac\xac\xe4\xb8\x80\xe5\x8f\xa5\xe5\x85\x88\xe5\x88\xb0\xe8\xbe\xbe\xe3\x80\x82\"}}]}\n\n",
                );
                let _ = stream.flush();
                for i in 0..20 {
                    std::thread::sleep(Duration::from_millis(25));
                    let line = format!(
                        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"后续分句{i}。\"}}}}]}}\n\n"
                    );
                    if stream.write_all(line.as_bytes()).is_err() {
                        break;
                    }
                    let _ = stream.flush();
                }
            }
        });

        let provider = MagpieSseEscalationProvider::new(ModelEscalationConfig {
            base_url: format!("http://{addr}/v1"),
            model: DEFAULT_ESCALATION_MODEL.into(),
            first_clause_timeout_ms: 2_000,
            total_timeout_ms: 5_000,
            max_chars: DEFAULT_ESCALATION_MAX_CHARS,
            ..ModelEscalationConfig::default()
        });

        // Test 1: normal SSE streaming + reasoning_content filtered + Markdown stripped.
        let cancel1 = Arc::new(AtomicBool::new(false));
        let mut rx1 = provider.start_stream(
            EscalationRequest {
                turn_epoch: 1,
                user_text: "解释 Rust 所有权".into(),
                session_summary: None,
                recent_entries: Vec::new(),
                max_chars: DEFAULT_ESCALATION_MAX_CHARS,
            },
            Arc::clone(&cancel1),
        );
        let mut clauses1 = Vec::new();
        let mut saw_done1 = false;
        while let Some(ev) = rx1.recv().await {
            match ev {
                EscalationStreamEvent::Clause(c) => clauses1.push(c),
                EscalationStreamEvent::Done {
                    truncated_at_limit, ..
                } => {
                    assert!(!truncated_at_limit);
                    saw_done1 = true;
                    break;
                }
                EscalationStreamEvent::Error(e) => panic!("unexpected SSE error: {e}"),
            }
        }
        assert!(saw_done1);
        assert!(
            clauses1.len() >= 2,
            "expected incremental clauses: {clauses1:?}"
        );
        let joined1 = clauses1.join("");
        assert!(!joined1.contains("秘密推理"), "reasoning_content leaked!");
        assert!(!joined1.contains("**"), "Markdown markers leaked!");
        assert!(joined1.contains("Rust 所有权的核心是每个值同一时刻只有一个所有者。"));

        // Test 2: cooperative cancellation immediately stops reading after clause 1.
        let cancel2 = Arc::new(AtomicBool::new(false));
        let mut rx2 = provider.start_stream(
            EscalationRequest {
                turn_epoch: 2,
                user_text: "长解答".into(),
                session_summary: None,
                recent_entries: Vec::new(),
                max_chars: DEFAULT_ESCALATION_MAX_CHARS,
            },
            Arc::clone(&cancel2),
        );
        let first = rx2.recv().await.expect("first clause");
        assert_eq!(
            first,
            EscalationStreamEvent::Clause("第一句先到达。".into())
        );
        cancel2.store(true, Ordering::Release);
        // Channel closes promptly without streaming all 20 follow-up clauses.
        let mut extra_clauses = 0usize;
        while let Some(ev) = rx2.recv().await {
            if matches!(ev, EscalationStreamEvent::Clause(_)) {
                extra_clauses += 1;
            }
        }
        assert!(
            extra_clauses <= 1,
            "cooperative cancellation must stop stream immediately, got {extra_clauses} extra clauses"
        );

        server_thread.join().unwrap();
    }

    #[tokio::test]
    async fn magpie_sse_provider_enforces_first_clause_timeout_and_sends_bearer_auth() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server_thread = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).unwrap_or(0);
            let head = String::from_utf8_lossy(&buf[..n]);
            assert!(
                head.contains("Authorization: Bearer escalation-secret"),
                "SSE escalation request must forward Bearer header: {head}"
            );
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            );
            let _ = stream.flush();
            // Stall longer than `first_clause_timeout_ms` without emitting any spoken clause.
            std::thread::sleep(Duration::from_millis(600));
        });

        let provider = MagpieSseEscalationProvider::new(ModelEscalationConfig {
            base_url: format!("http://{addr}/v1"),
            model: DEFAULT_ESCALATION_MODEL.into(),
            api_key: Some("escalation-secret".into()),
            first_clause_timeout_ms: 150,
            total_timeout_ms: 3_000,
            max_chars: DEFAULT_ESCALATION_MAX_CHARS,
            ..ModelEscalationConfig::default()
        });

        let t0 = std::time::Instant::now();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut rx = provider.start_stream(
            EscalationRequest {
                turn_epoch: 3,
                user_text: "超时测试".into(),
                session_summary: None,
                recent_entries: Vec::new(),
                max_chars: DEFAULT_ESCALATION_MAX_CHARS,
            },
            Arc::clone(&cancel),
        );
        let ev = rx
            .recv()
            .await
            .expect("expected first-clause timeout event");
        assert_eq!(
            ev,
            EscalationStreamEvent::Error("escalation_first_clause_timeout".into())
        );
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "first_clause_timeout must fire promptly, elapsed={:?}",
            t0.elapsed()
        );
        assert!(cancel.load(Ordering::Acquire));

        server_thread.join().unwrap();
    }
}
