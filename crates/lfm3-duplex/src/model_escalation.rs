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
    clause_audio::{count_visible_chars, find_clause_split_byte_with_harness},
    execution_harness::ExecutionHarness,
    live_mic::LiveHistoryEntry,
    outbound_http::{
        JsonPostRequest, OutboundHttpClient, OutboundHttpError, normalize_chat_completions_url,
        resolve_bearer_api_key,
    },
    tool_runtime::ThinkingFillerBucket,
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

/// Spoken-first Chinese system prompt for foreground `Model escalation` (ADR-0023 + L0 voice polish).
pub const MODEL_ESCALATION_SYSTEM_PROMPT: &str = "\
你正在参与实时中文语音对话，你的回答会直接交给语音合成逐句朗读。\
请严格遵守以下要求：\
1. 使用自然、简洁、口语化的中文表达，先直接给出结论，再用两到四句话把核心原因或步骤讲清楚，总体控制在三到五句以内。\
2. 严禁播音腔和书面报告腔：不要使用「综上所述」「值得注意的是」「总而言之」「首先、其次、最后」「一方面、另一方面」「需要指出的是」等套话，改用自然口语顺着往下说，不要重复复述用户的问题或说空洞客套话。\
3. 严禁输出任何 Markdown 标记、项目符号、列表编号、代码块、表格、网址链接或 LaTeX 数学公式；遇到数学符号或英文缩写请直接用自然中文口语念出来。\
4. 严禁编造实时或无法确认的信息：如果用户询问当前或未来天气、实时股价、新闻、或要求你直接操作本地软件和智能设备而当前没有对应工具，请诚实直接地说明你暂时无法直接查询或操作，并给出简短替代建议。";

/// Post-barge-in natural continuation guidance appended when the user interrupted the previous turn.
pub const POST_BARGE_IN_CONTINUATION_DIRECTIVE: &str = "\
补充提示：上一轮你刚被用户打断，请不要生硬重念刚才被打断的内容，也不要道歉或说多余客套话，直接自然轻承接用户的新问题或纠正。";

/// Zero-LLM-overhead 4-state conversation context inferred from fast pre-speak ASR text,
/// user speech duration/rate, vocal RMS energy, and recent barge-in state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConversationContext {
    /// Rapid follow-up or immediately after a user barge-in: skip thinking filler, answer concisely.
    UrgentFollowUp,
    /// Longer question or technical/code reasoning query: steady, clear, step-by-step spoken answer.
    Analytical,
    /// Everyday conversational chat: relaxed natural phrasing.
    #[default]
    Casual,
    /// Quiet and slower speech: unhurried, gentle, warm tone.
    LowEnergy,
}

impl ConversationContext {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UrgentFollowUp => "urgent_follow_up",
            Self::Analytical => "analytical",
            Self::Casual => "casual",
            Self::LowEnergy => "low_energy",
        }
    }

    /// Returns `false` for [`ConversationContext::UrgentFollowUp`] so urgent follow-ups skip the
    /// thinking filler and wait silently for the first spoken clause.
    pub fn should_play_thinking_filler(self) -> bool {
        !matches!(self, Self::UrgentFollowUp)
    }

    /// Maps the 4-state context onto the lightweight [`ThinkingFillerBucket`] pool.
    pub fn filler_bucket(self) -> ThinkingFillerBucket {
        match self {
            Self::UrgentFollowUp => ThinkingFillerBucket::Skip,
            Self::Analytical => ThinkingFillerBucket::Analytical,
            Self::Casual | Self::LowEnergy => ThinkingFillerBucket::Soft,
        }
    }

    /// Lightweight spoken-style directive appended to the foreground escalation system prompt.
    pub fn system_prompt_directive(self) -> &'static str {
        match self {
            Self::UrgentFollowUp => {
                "当前语境：用户正在急促追问或刚打断你。请省略铺垫，第一句直接给结论，控制在两到三句短句内，自然承接不要重念废话。"
            }
            Self::Analytical => {
                "当前语境：用户在咨询较复杂或偏技术推理的问题。请保持清晰平稳、分步直说，先给核心结论再顺着讲清关键原因。"
            }
            Self::Casual => {
                "当前语境：轻松日常聊天。请用自然松弛、像熟人聊天一样的口语顺着接话，简短有亲和力。"
            }
            Self::LowEnergy => {
                "当前语境：用户声音偏轻、语速偏慢。请放缓节奏、语气柔和温和、不生硬说教，用简短温暖的口语回应。"
            }
        }
    }
}

/// Zero-overhead acoustic + lexical signals already available before foreground escalation starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UserUtteranceSignals<'a> {
    pub text: &'a str,
    pub audio_ms: u64,
    pub mean_rms_db: Option<f32>,
    pub just_barged_in: bool,
}

fn contains_urgent_followup_cue(text: &str, harness: &ExecutionHarness) -> bool {
    harness
        .model_escalation()
        .context_classifier
        .urgent_followup_cues
        .iter()
        .any(|c| text.contains(c.as_str()))
}

fn contains_analytical_cue(text: &str, harness: &ExecutionHarness) -> bool {
    let cc = &harness.model_escalation().context_classifier;
    if cc
        .analytical_zh_cues
        .iter()
        .any(|c| text.contains(c.as_str()))
    {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    harness
        .analytical_en_cues_lower()
        .iter()
        .any(|c| lower.contains(c.as_str()))
}

/// Deterministic, zero-LLM-overhead 4-state conversation context classifier.
pub fn classify_conversation_context(signals: &UserUtteranceSignals<'_>) -> ConversationContext {
    classify_conversation_context_with_harness(signals, &ExecutionHarness::shared_default())
}

/// Harness-backed variant of [`classify_conversation_context`].
pub fn classify_conversation_context_with_harness(
    signals: &UserUtteranceSignals<'_>,
    harness: &ExecutionHarness,
) -> ConversationContext {
    let cc = &harness.model_escalation().context_classifier;
    let text = signals.text.trim();
    let vis = count_visible_chars(text);
    let audio_sec = (signals.audio_ms as f32) / 1000.0;
    let cps = if audio_sec >= cc.min_audio_sec_for_cps {
        (vis as f32) / audio_sec
    } else {
        0.0
    };
    let rms_db = signals.mean_rms_db;
    let is_analytical =
        vis >= cc.analytical_min_visible_chars || contains_analytical_cue(text, harness);

    // 1. UrgentFollowUp: just barged in, short urgent follow-up cue, or rapid high-energy non-analytical burst.
    if signals.just_barged_in {
        return ConversationContext::UrgentFollowUp;
    }
    if vis > 0
        && vis <= cc.urgent_cue_max_visible_chars
        && contains_urgent_followup_cue(text, harness)
    {
        return ConversationContext::UrgentFollowUp;
    }
    if !is_analytical
        && vis >= cc.urgent_burst_min_visible_chars
        && vis <= cc.urgent_burst_max_visible_chars
        && signals.audio_ms >= cc.urgent_burst_min_audio_ms
        && cps >= cc.urgent_burst_min_cps
        && rms_db.is_some_and(|db| db.is_finite() && db >= cc.urgent_burst_min_rms_db)
    {
        return ConversationContext::UrgentFollowUp;
    }

    // 2. LowEnergy: soft vocal energy + slow speaking rate (or very soft voice) on non-technical speech.
    if !is_analytical
        && let Some(db) = rms_db
        && db.is_finite()
        && ((db <= cc.low_energy_slow_max_rms_db
            && signals.audio_ms >= cc.low_energy_slow_min_audio_ms
            && cps > 0.0
            && cps <= cc.low_energy_slow_max_cps)
            || db <= cc.low_energy_very_soft_max_rms_db)
    {
        return ConversationContext::LowEnergy;
    }

    // 3. Analytical: long question or technical / code / reasoning cues.
    if is_analytical {
        return ConversationContext::Analytical;
    }

    // 4. Casual: relaxed everyday short/medium conversation.
    ConversationContext::Casual
}

/// Composes the foreground escalation system prompt with the active 4-state context directive
/// and optional post-barge-in continuation guidance.
pub fn build_escalation_system_prompt(
    context: ConversationContext,
    just_barged_in: bool,
) -> String {
    build_escalation_system_prompt_with_harness(
        context,
        just_barged_in,
        &ExecutionHarness::shared_default(),
    )
}

/// Harness-backed variant of [`build_escalation_system_prompt`].
pub fn build_escalation_system_prompt_with_harness(
    context: ConversationContext,
    just_barged_in: bool,
    harness: &ExecutionHarness,
) -> String {
    let me = harness.model_escalation();
    let mut prompt = String::with_capacity(me.system_prompt.len() + 192);
    prompt.push_str(&me.system_prompt);
    prompt.push('\n');
    prompt.push_str(me.context_directives.for_context(context));
    if just_barged_in {
        prompt.push('\n');
        prompt.push_str(&me.post_barge_in_directive);
    }
    prompt
}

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
    pub context: ConversationContext,
    pub just_barged_in: bool,
}

/// Incremental events emitted by an [`EscalationStreamProvider`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EscalationStreamEvent {
    /// One spoken-ready Chinese clause ready for immediate `ClauseAudio` TTS playback.
    Clause(String),
    /// Non-fatal upstream SSE payload parse/schema anomaly (logged as TIMR `interface_mismatch`).
    ParseError(&'static str),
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

    /// Atomically updates the active [`ExecutionHarness`] during an idle-only reload.
    fn update_harness(&self, _harness: Arc<ExecutionHarness>) {}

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
    build_escalation_chat_messages_with_context(
        session_summary,
        history_entries,
        user_text,
        ConversationContext::Casual,
        false,
    )
}

/// Context-aware variant of [`build_escalation_chat_messages`] appending the lightweight 4-state
/// [`ConversationContext`] directive and optional post-barge-in continuation guidance.
pub fn build_escalation_chat_messages_with_context(
    session_summary: Option<&str>,
    history_entries: &[LiveHistoryEntry],
    user_text: &str,
    context: ConversationContext,
    just_barged_in: bool,
) -> Vec<Value> {
    build_escalation_chat_messages_with_harness(
        session_summary,
        history_entries,
        user_text,
        context,
        just_barged_in,
        &ExecutionHarness::shared_default(),
    )
}

/// Harness-backed variant of [`build_escalation_chat_messages_with_context`].
pub fn build_escalation_chat_messages_with_harness(
    session_summary: Option<&str>,
    history_entries: &[LiveHistoryEntry],
    user_text: &str,
    context: ConversationContext,
    just_barged_in: bool,
    harness: &ExecutionHarness,
) -> Vec<Value> {
    let system_prompt =
        build_escalation_system_prompt_with_harness(context, just_barged_in, harness);
    build_conversation_chat_messages(
        &system_prompt,
        session_summary,
        history_entries,
        harness.model_escalation().max_history_turns,
        user_text.trim(),
    )
}

/// Action decoded from a single Server-Sent Events (`text/event-stream`) line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SseLineAction {
    Ignore,
    ContentDelta(String),
    Done,
    ParseError(&'static str),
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
        return SseLineAction::ParseError("sse_invalid_json");
    };
    if parsed.get("error").is_some() {
        return SseLineAction::ParseError("sse_error_payload");
    }
    let Some(choices) = parsed.get("choices").and_then(Value::as_array) else {
        if parsed.get("usage").is_some() {
            return SseLineAction::Ignore;
        }
        return SseLineAction::ParseError("sse_missing_choices");
    };
    let Some(choice) = choices.first() else {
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
/// LaTeX commands from text and applies [`ExecutionHarness::normalize_for_spoken_tts`] for natural
/// Chinese speech.
#[cfg(test)]
pub fn sanitize_spoken_escalation_text(raw: &str) -> String {
    sanitize_spoken_escalation_text_with_harness(raw, &ExecutionHarness::shared_default())
}

/// Harness-backed variant of [`sanitize_spoken_escalation_text`], wiring the harness's
/// [`crate::PronunciationTable`] directly into foreground `Model escalation` spoken output.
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
    harness: std::sync::RwLock<Arc<ExecutionHarness>>,
}

impl MagpieSseEscalationProvider {
    pub fn new(config: ModelEscalationConfig) -> Self {
        Self::with_harness(config, ExecutionHarness::shared_default())
    }

    pub fn with_harness(config: ModelEscalationConfig, harness: Arc<ExecutionHarness>) -> Self {
        Self {
            config,
            harness: std::sync::RwLock::new(harness),
        }
    }

    pub fn harness(&self) -> Arc<ExecutionHarness> {
        self.harness
            .read()
            .map(|g| Arc::clone(&g))
            .unwrap_or_else(|e| Arc::clone(&e.into_inner()))
    }

    pub fn set_harness(&self, harness: Arc<ExecutionHarness>) {
        if let Ok(mut g) = self.harness.write() {
            *g = harness;
        }
    }
}

impl EscalationStreamProvider for MagpieSseEscalationProvider {
    fn config(&self) -> &ModelEscalationConfig {
        &self.config
    }

    fn update_harness(&self, harness: Arc<ExecutionHarness>) {
        self.set_harness(harness);
    }

    fn start_stream(
        &self,
        request: EscalationRequest,
        cancel_flag: Arc<AtomicBool>,
    ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        let cfg = self.config.clone();
        let harness = self.harness();
        if !cfg.is_enabled() {
            let _ = tx.send(EscalationStreamEvent::Error(
                "model_escalation_disabled".into(),
            ));
            return rx;
        }

        tokio::spawn(async move {
            stream_magpie_sse(&cfg, &harness, &request, cancel_flag, tx).await;
        });
        rx
    }
}

async fn stream_magpie_sse(
    cfg: &ModelEscalationConfig,
    harness: &Arc<ExecutionHarness>,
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
    let messages = build_escalation_chat_messages_with_harness(
        request.session_summary.as_deref(),
        &request.recent_entries,
        &request.user_text,
        request.context,
        request.just_barged_in,
        harness,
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
    let mut splitter = SpokenClauseSplitter::with_harness(max_chars, Arc::clone(harness));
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
                        SseLineAction::ParseError(code) => {
                            let _ = tx.send(EscalationStreamEvent::ParseError(code));
                        }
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
        assert_eq!(
            parse_sse_data_line(r#"data: {"choices":[]}"#),
            SseLineAction::Ignore
        );
        assert_eq!(
            parse_sse_data_line(r#"data: {"usage":{"total_tokens":42}}"#),
            SseLineAction::Ignore
        );
        assert_eq!(
            parse_sse_data_line("data: {broken_json"),
            SseLineAction::ParseError("sse_invalid_json")
        );
        assert_eq!(
            parse_sse_data_line(r#"data: {"error":{"message":"rate limit"}}"#),
            SseLineAction::ParseError("sse_error_payload")
        );
        assert_eq!(
            parse_sse_data_line(r#"data: {"id":"cmpl_1"}"#),
            SseLineAction::ParseError("sse_missing_choices")
        );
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
                context: ConversationContext::Analytical,
                just_barged_in: false,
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
                EscalationStreamEvent::ParseError(code) => {
                    panic!("unexpected SSE parse error: {code}")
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
                context: ConversationContext::Casual,
                just_barged_in: false,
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
                context: ConversationContext::Casual,
                just_barged_in: false,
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

    #[test]
    fn conversation_context_classifier_covers_all_four_states_and_prompt_directives() {
        // 1. UrgentFollowUp via barge-in, urgent cue, and loud rapid follow-up.
        let barge = classify_conversation_context(&UserUtteranceSignals {
            text: "等等先说结论",
            audio_ms: 900,
            mean_rms_db: Some(-20.0),
            just_barged_in: true,
        });
        assert_eq!(barge, ConversationContext::UrgentFollowUp);
        assert!(!barge.should_play_thinking_filler());
        assert_eq!(barge.filler_bucket(), ThinkingFillerBucket::Skip);

        let cue = classify_conversation_context(&UserUtteranceSignals {
            text: "不对，直接说重点",
            audio_ms: 1_200,
            mean_rms_db: Some(-26.0),
            just_barged_in: false,
        });
        assert_eq!(cue, ConversationContext::UrgentFollowUp);

        let fast_loud = classify_conversation_context(&UserUtteranceSignals {
            text: "那明天早上几点出发",
            audio_ms: 1_100,
            mean_rms_db: Some(-18.0),
            just_barged_in: false,
        });
        assert_eq!(fast_loud, ConversationContext::UrgentFollowUp);

        // 2. Analytical via technical/code query or long question.
        let tech = classify_conversation_context(&UserUtteranceSignals {
            text: "解释一下 Rust 的异步并发原理",
            audio_ms: 2_400,
            mean_rms_db: Some(-24.0),
            just_barged_in: false,
        });
        assert_eq!(tech, ConversationContext::Analytical);
        assert!(tech.should_play_thinking_filler());
        assert_eq!(tech.filler_bucket(), ThinkingFillerBucket::Analytical);

        let long_q = classify_conversation_context(&UserUtteranceSignals {
            text: "如果我下周去成都出差三天并且顺便想逛一下宽窄巷子应该怎么安排路线比较合理",
            audio_ms: 5_200,
            mean_rms_db: Some(-25.0),
            just_barged_in: false,
        });
        assert_eq!(long_q, ConversationContext::Analytical);

        // 3. LowEnergy via quiet + slow non-technical speech.
        let low = classify_conversation_context(&UserUtteranceSignals {
            text: "今天有点累啊",
            audio_ms: 3_000,
            mean_rms_db: Some(-36.5),
            just_barged_in: false,
        });
        assert_eq!(low, ConversationContext::LowEnergy);
        assert!(low.should_play_thinking_filler());
        assert_eq!(low.filler_bucket(), ThinkingFillerBucket::Soft);

        // 4. Casual everyday short chat.
        let casual = classify_conversation_context(&UserUtteranceSignals {
            text: "周末打算吃点啥",
            audio_ms: 1_800,
            mean_rms_db: Some(-24.0),
            just_barged_in: false,
        });
        assert_eq!(casual, ConversationContext::Casual);
        assert!(casual.should_play_thinking_filler());
        assert_eq!(casual.filler_bucket(), ThinkingFillerBucket::Soft);

        // Verify system prompt contains anti-announcer rules, context directive, and post-barge-in hint.
        let msgs = build_escalation_chat_messages_with_context(
            None,
            &[],
            "不对，说重点",
            ConversationContext::UrgentFollowUp,
            true,
        );
        let sys = msgs[0]["content"].as_str().unwrap();
        assert!(
            sys.contains("综上所述"),
            "missing anti-announcer constraint"
        );
        assert!(
            sys.contains(ConversationContext::UrgentFollowUp.system_prompt_directive()),
            "missing context directive"
        );
        assert!(
            sys.contains(POST_BARGE_IN_CONTINUATION_DIRECTIVE),
            "missing post-barge-in continuation directive"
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
        // Subsequent short comma clauses ("第一步把日志导出来，" + "第二步看超时配置，") merge
        // into a longer prosodic phrase instead of fragmenting at every 8-char comma.
        assert!(
            clauses.len() <= 3,
            "subsequent clauses should merge into prosodic breath groups: {clauses:?}"
        );
    }
}
