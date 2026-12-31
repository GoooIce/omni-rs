//! Pluggable async tool runtime, native LFM3-Omni XML `<tool_call>` parser,
//! `Side-effect gate`, built-in `get_current_time`, spoken symbol normalization for M3 TTS,
//! and startup pre-warmed memory filler audio cache (ADR-0021 Wave 2).
//!
//! Designed to stay 100% weight-free and zero-external-dependency (`--offline --locked`) while
//! exposing clean async seams for Wave 3 MCP tools and `Backend delegation`.

#[cfg(test)]
use std::time::{Duration, Instant};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    future::Future,
    ops::RangeInclusive,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    clause_audio::{
        apply_cosine_fade_in, apply_cosine_fade_out, trim_leading_silence, trim_trailing_silence,
    },
    error::{DuplexError, Result},
    execution_harness::ExecutionHarness,
    p1a_protocol::{ToolExecMode, ToolSideEffect},
    protocol::AUDIO_OUT_SAMPLES_PER_CHUNK,
};

/// Soft upper bound on tools rendered into `<tools>` for the `Front model` (ADR-0021).
pub const MAX_FRONT_MODEL_TOOLS: usize = 12;

/// Maximum characters injected into `<tool_response>` to protect the 256-token sliding window
/// and 32K context budget.
pub const MAX_TOOL_RESPONSE_CHARS: usize = 200;

/// LFM3-Omni native `<tool_call>` opening special token ID.
pub const LFM3_TOOL_CALL_START_TOKEN_ID: u32 = 125_019;

/// LFM3-Omni native `</tool_call>` closing special token ID.
pub const LFM3_TOOL_CALL_END_TOKEN_ID: u32 = 125_020;

/// LFM3-Omni native XML tool-calling special token ID range (`<tool_call>` through
/// `</tool_response>`: `125019..=125026`).
pub const LFM3_TOOL_XML_SPECIAL_TOKEN_RANGE: RangeInclusive<u32> = 125_019..=125_026;

/// Silent grace period (ms) before emitting a pre-cached filler phrase for a foreground tool.
pub const FOREGROUND_TOOL_FILLER_GRACE_MS: u64 = 250;

/// Default single-use confirmation timeout (seconds) for `Mutating` tools.
pub const DEFAULT_CONFIRMATION_TIMEOUT_SECS: u64 = 30;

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

/// Deterministic G1 cancelled `<tool_response>` written when the user hard-barges in.
pub const CANCELLED_BARGE_IN_TOOL_RESPONSE: &str =
    r#"{"status":"cancelled","reason":"user_barge_in"}"#;

/// Deterministic G1 cancelled `<tool_response>` written when the user rejects confirmation.
pub const CANCELLED_REJECTED_TOOL_RESPONSE: &str =
    r#"{"status":"cancelled","reason":"user_rejected"}"#;

/// Deterministic G1 cancelled `<tool_response>` written when a pending confirmation times out.
pub const CANCELLED_TIMEOUT_TOOL_RESPONSE: &str =
    r#"{"status":"cancelled","reason":"confirmation_timeout"}"#;

/// Declarative tool metadata exposed to the `Front model` and enforced by `SideEffectGate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters_schema: Value,
    pub side_effect: ToolSideEffect,
    pub mode: ToolExecMode,
}

impl ToolSpec {
    /// Converts this spec into the OpenAI / LFM3-Omni `ChatTemplate` function tool schema.
    pub fn to_chat_template_json(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            }
        })
    }

    /// Converts this spec into the compact inner JSON object rendered inside `<tools>...</tools>`.
    pub fn to_inner_tool_json(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema,
        })
    }
}

/// Parsed native LFM3-Omni XML `<tool_call>` payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: BTreeMap<String, String>,
    pub raw_xml: String,
}

impl ParsedToolCall {
    /// Converts string parameter values into a JSON object (parsing JSON primitives when valid,
    /// falling back to raw strings) for `ChatTemplate` rendering.
    pub fn arguments_as_json_value(&self) -> Value {
        let mut map = serde_json::Map::new();
        for (k, v) in &self.arguments {
            let val = match serde_json::from_str::<Value>(v) {
                Ok(
                    parsed @ (Value::Bool(_)
                    | Value::Number(_)
                    | Value::Null
                    | Value::Array(_)
                    | Value::Object(_)),
                ) => parsed,
                _ => Value::String(v.clone()),
            };
            map.insert(k.clone(), val);
        }
        Value::Object(map)
    }

    /// Builds a concise single-line summary suitable for `ToolCallEvent.summary`.
    pub fn concise_summary(&self) -> String {
        if self.arguments.is_empty() {
            return format!("{}()", self.name);
        }
        let args: Vec<String> = self
            .arguments
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        trim_tool_response(&format!("{}({})", self.name, args.join(", ")))
    }
}

/// Foreground tool invocation emitted by `LiveP1aSession` when the first generated assistant
/// token hits `<tool_call>` (`125019`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForegroundToolTrigger {
    pub call_id: String,
    pub turn_epoch: u64,
    pub turn_id: u64,
    pub user_text: String,
    pub call: ParsedToolCall,
}

/// Boxed `Send` future alias keeping [`ToolExecutor`] dyn-compatible (`Arc<dyn ToolExecutor>`).
pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = Result<String>> + Send + 'a>>;

/// Pluggable async tool execution seam shared by built-in primitives (`get_current_time`)
/// and Wave 3 MCP / `Backend delegation` executors.
pub trait ToolExecutor: Send + Sync {
    fn spec(&self) -> &ToolSpec;
    fn invoke<'a>(&'a self, arguments: BTreeMap<String, String>) -> ToolFuture<'a>;
}

/// Convenience adapter wrapping a synchronous closure as an async [`ToolExecutor`].
#[cfg(test)]
pub struct SyncToolExecutor<F>
where
    F: Fn(BTreeMap<String, String>) -> Result<String> + Send + Sync,
{
    spec: ToolSpec,
    handler: F,
}

#[cfg(test)]
impl<F> SyncToolExecutor<F>
where
    F: Fn(BTreeMap<String, String>) -> Result<String> + Send + Sync,
{
    pub fn new(spec: ToolSpec, handler: F) -> Self {
        Self { spec, handler }
    }
}

#[cfg(test)]
impl<F> ToolExecutor for SyncToolExecutor<F>
where
    F: Fn(BTreeMap<String, String>) -> Result<String> + Send + Sync,
{
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn invoke<'a>(&'a self, arguments: BTreeMap<String, String>) -> ToolFuture<'a> {
        let res = (self.handler)(arguments);
        Box::pin(async move { res })
    }
}

/// Convenience adapter wrapping an async closure as a [`ToolExecutor`].
#[cfg(test)]
pub struct AsyncToolExecutor<F, Fut>
where
    F: Fn(BTreeMap<String, String>) -> Fut + Send + Sync,
    Fut: Future<Output = Result<String>> + Send + 'static,
{
    spec: ToolSpec,
    handler: F,
}

#[cfg(test)]
impl<F, Fut> AsyncToolExecutor<F, Fut>
where
    F: Fn(BTreeMap<String, String>) -> Fut + Send + Sync,
    Fut: Future<Output = Result<String>> + Send + 'static,
{
    pub fn new(spec: ToolSpec, handler: F) -> Self {
        Self { spec, handler }
    }
}

#[cfg(test)]
impl<F, Fut> ToolExecutor for AsyncToolExecutor<F, Fut>
where
    F: Fn(BTreeMap<String, String>) -> Fut + Send + Sync,
    Fut: Future<Output = Result<String>> + Send + 'static,
{
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn invoke<'a>(&'a self, arguments: BTreeMap<String, String>) -> ToolFuture<'a> {
        Box::pin((self.handler)(arguments))
    }
}

/// Deterministic pluggable async tool registry enforcing the `<= 12` `Front model` tool cap.
#[derive(Default)]
pub struct ToolRegistry {
    tools: Vec<Arc<dyn ToolExecutor>>,
    by_name: HashMap<String, usize>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a registry pre-populated with the 3 core built-in primitives (ADR-0021):
    /// `get_current_time`, `delegate_background`, and `cancel_background_task`.
    pub fn with_builtins() -> Self {
        let mut reg = Self::new();
        reg.register(Arc::new(GetCurrentTimeTool::new()));
        reg.register(Arc::new(
            crate::background_tasks::DelegateBackgroundTool::new(),
        ));
        reg.register(Arc::new(
            crate::background_tasks::CancelBackgroundTaskTool::new(),
        ));
        reg
    }

    /// Registers a tool executor (replacing an existing tool with the same name in place while
    /// preserving deterministic registration order).
    pub fn register(&mut self, tool: Arc<dyn ToolExecutor>) {
        let name = tool.spec().name.clone();
        if let Some(&idx) = self.by_name.get(&name) {
            self.tools[idx] = tool;
        } else {
            let idx = self.tools.len();
            self.tools.push(tool);
            self.by_name.insert(name, idx);
        }
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn ToolExecutor>> {
        self.by_name
            .get(name)
            .map(|&idx| Arc::clone(&self.tools[idx]))
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Returns the number of tools exposed to the `Front model` after the `<= 12` soft cap.
    pub fn front_model_tool_count(&self) -> usize {
        self.tools.len().min(MAX_FRONT_MODEL_TOOLS)
    }

    /// Returns deterministic tool specs exposed to the `Front model`, truncating at
    /// `MAX_FRONT_MODEL_TOOLS (12)` and emitting a clear warning on overflow.
    pub fn specs_for_front_model(&self) -> Vec<ToolSpec> {
        let mut specs = Vec::with_capacity(self.front_model_tool_count());
        for tool in self.tools.iter().take(MAX_FRONT_MODEL_TOOLS) {
            specs.push(tool.spec().clone());
        }
        if self.tools.len() > MAX_FRONT_MODEL_TOOLS {
            let dropped: Vec<&str> = self
                .tools
                .iter()
                .skip(MAX_FRONT_MODEL_TOOLS)
                .map(|t| t.spec().name.as_str())
                .collect();
            eprintln!(
                "[lfm3-duplex/tools] WARN: registered {} tools exceeds Front model soft cap ({}); deterministically truncating {} tool(s): {}",
                self.tools.len(),
                MAX_FRONT_MODEL_TOOLS,
                dropped.len(),
                dropped.join(", "),
            );
        }
        specs
    }

    /// Returns OpenAI / LFM3-Omni `ChatTemplate` tool definitions bounded by `<= 12`.
    pub fn chat_template_tools(&self) -> Vec<Value> {
        self.specs_for_front_model()
            .into_iter()
            .map(|s| s.to_chat_template_json())
            .collect()
    }

    /// Renders a `<tools>\n...\n</tools>` block matching LFM3-Omni's native prompt layout,
    /// enforcing the `<= 12` soft cap. Returns `None` if no tools are registered.
    #[cfg(test)]
    pub fn render_tools_block(&self) -> Option<String> {
        let specs = self.specs_for_front_model();
        if specs.is_empty() {
            return None;
        }
        let mut out = String::from("<tools>\n");
        for spec in specs {
            if let Ok(line) = serde_json::to_string(&spec.to_inner_tool_json()) {
                out.push_str(&line);
                out.push('\n');
            }
        }
        out.push_str("</tools>");
        Some(out)
    }
}

/// Lightweight post-ASR intent guard for built-in tools (`get_current_time`,
/// `delegate_background`, `cancel_background_task`) to prevent 2B audio-token misfires on
/// everyday speech (e.g. calling `get_current_time` merely because the user said "现在").
///
/// External MCP tools and turns with empty ASR transcripts always pass through untouched.
pub fn builtin_tool_matches_user_intent(tool_name: &str, user_text: &str) -> bool {
    let trimmed = user_text.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    match tool_name {
        GetCurrentTimeTool::NAME => {
            const TIME_AND_CALENDAR_SIGNALS: &[&str] = &[
                // Clock / time
                "几点",
                "几时",
                "时间",
                "钟点",
                "时刻",
                "时辰",
                // Date / day / month / year / weekday / calendar
                "日期",
                "几号",
                "多少号",
                "哪号",
                "什么日子",
                "啥日子",
                "什么节",
                "啥节",
                "哪天",
                "哪一天",
                "几月",
                "哪月",
                "哪年",
                "几年",
                "今年",
                "星期",
                "周几",
                "礼拜",
                "日历",
                "农历",
                "阴历",
                "阳历",
                "公历",
                // Holidays / vacations that depend on today's date
                "节假日",
                "假日",
                "假期",
                "长假",
                "放假",
                "节日",
                "过节",
                "元旦",
                "春节",
                "清明",
                "劳动节",
                "五一",
                "端午",
                "中秋",
                "国庆",
                // English equivalents
                "what time",
                "current time",
                "what date",
                "today's date",
                "what day",
                "which day",
                "weekday",
                "clock",
                "calendar",
                "holiday",
                "vacation",
                "date",
            ];
            if TIME_AND_CALENDAR_SIGNALS
                .iter()
                .any(|sig| trimmed.contains(sig) || lower.contains(sig))
            {
                return true;
            }
            // Contextual "今天/今日/明天/昨天/today" when paired with an explicit query cue.
            const DAY_REFS: &[&str] = &["今天", "今日", "明天", "昨天", "today"];
            const QUERY_CUES: &[&str] = &[
                "几", "多少", "什么", "啥", "哪", "查", "看", "问", "what", "which",
            ];
            DAY_REFS
                .iter()
                .any(|d| trimmed.contains(d) || lower.contains(d))
                && QUERY_CUES
                    .iter()
                    .any(|q| trimmed.contains(q) || lower.contains(q))
        }
        crate::background_tasks::DELEGATE_BACKGROUND_TOOL_NAME => {
            const BG_SIGNALS: &[&str] = &[
                "后台",
                "异步",
                "稍后",
                "做好了",
                "查完",
                "算完",
                "写完",
                "完成后",
                "回头",
                "深度",
                "调研",
                "研究",
                "对比",
                "比较",
                "分析",
                "报告",
                "总结",
                "整理",
                "详细",
                "方案",
                "攻略",
                "规划",
                "查一下",
                "算一下",
                "查询",
                "计算",
                "节假日",
                "假日",
                "假期",
                "长假",
                "放假",
                "background",
                "async",
                "research",
                "compare",
                "analyze",
                "analysis",
                "report",
                "calculate",
                "holiday",
            ];
            BG_SIGNALS
                .iter()
                .any(|sig| trimmed.contains(sig) || lower.contains(sig))
        }
        crate::background_tasks::CANCEL_BACKGROUND_TASK_TOOL_NAME => {
            const CANCEL_SIGNALS: &[&str] = &[
                "取消",
                "停止",
                "停掉",
                "中止",
                "中断",
                "别查",
                "别做",
                "不用查",
                "不用做",
                "算了",
                "cancel",
                "stop",
                "abort",
            ];
            CANCEL_SIGNALS
                .iter()
                .any(|sig| trimmed.contains(sig) || lower.contains(sig))
        }
        _ => true,
    }
}

/// Built-in read-only foreground primitive returning concise local date, Chinese weekday, and
/// 24-hour HH:MM time JSON in `< 1 ms` with zero external crate dependencies.
pub struct GetCurrentTimeTool {
    spec: ToolSpec,
}

impl Default for GetCurrentTimeTool {
    fn default() -> Self {
        Self::new()
    }
}

impl GetCurrentTimeTool {
    pub const NAME: &'static str = "get_current_time";

    pub fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: Self::NAME.to_string(),
                description: concat!(
                    "Get the current local date, weekday, and 24-hour clock time. ",
                    "Call when the user asks what time it is, today's date, the day of the week, or upcoming holidays."
                )
                .to_string(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {},
                    "required": []
                }),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            },
        }
    }

    /// Formats the current system time in the host's local timezone as concise spoken-friendly JSON
    /// (`{"date":"YYYY年MM月DD日","weekday":"星期X","time":"HH:MM"}`, without seconds or UTC suffix).
    pub fn format_now() -> String {
        let now = SystemTime::now();
        let unix_secs = unix_seconds(now);
        let offset_secs = local_utc_offset_seconds(unix_secs);
        format_local_time_concise(unix_secs, offset_secs)
    }
}

impl ToolExecutor for GetCurrentTimeTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn invoke<'a>(&'a self, _arguments: BTreeMap<String, String>) -> ToolFuture<'a> {
        let formatted = Self::format_now();
        Box::pin(async move { Ok(formatted) })
    }
}

fn unix_seconds(time: SystemTime) -> i64 {
    match time.duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs() as i64,
        Err(e) => -(e.duration().as_secs() as i64),
    }
}

fn civil_from_local_secs(
    unix_secs: i64,
    offset_secs: i32,
) -> (i64, u64, u64, &'static str, i64, i64, i64) {
    let local_secs = unix_secs + i64::from(offset_secs);
    let days = local_secs.div_euclid(86_400);
    let rem = local_secs.rem_euclid(86_400);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant civil-from-days algorithm (exact proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    let weekday_idx = (days + 4).rem_euclid(7) as usize;
    const ZH_WEEKDAYS: [&str; 7] = [
        "星期日",
        "星期一",
        "星期二",
        "星期三",
        "星期四",
        "星期五",
        "星期六",
    ];
    (
        year,
        month,
        day,
        ZH_WEEKDAYS[weekday_idx],
        hour,
        minute,
        second,
    )
}

/// Formats `unix_secs` with `offset_secs` east of UTC into concise spoken-friendly JSON
/// (`{"date":"YYYY年MM月DD日 星期X","weekday":"星期X","time":"HH:MM"}`), omitting noisy seconds
/// and `UTC±HH:MM` suffixes for natural Chinese voice readback.
pub fn format_local_time_concise(unix_secs: i64, offset_secs: i32) -> String {
    let (year, month, day, weekday, hour, minute, _second) =
        civil_from_local_secs(unix_secs, offset_secs);
    format!(
        r#"{{"date":"{year:04}年{month:02}月{day:02}日 {weekday}","weekday":"{weekday}","time":"{hour:02}:{minute:02}"}}"#
    )
}

/// Formats `unix_secs` with `offset_secs` east of UTC into local date, Chinese weekday,
/// 24-hour time, and ISO timezone offset (`YYYY-MM-DD 星期X HH:MM:SS ±HH:MM`).
#[cfg(test)]
pub fn format_local_time_with_offset(unix_secs: i64, offset_secs: i32) -> String {
    let (year, month, day, weekday, hour, minute, second) =
        civil_from_local_secs(unix_secs, offset_secs);

    let sign = if offset_secs >= 0 { '+' } else { '-' };
    let abs_off = offset_secs.unsigned_abs();
    let off_h = abs_off / 3_600;
    let off_m = (abs_off % 3_600) / 60;

    format!(
        "{year:04}-{month:02}-{day:02} {weekday} {hour:02}:{minute:02}:{second:02} UTC{sign}{off_h:02}:{off_m:02}"
    )
}

/// Resolves local UTC offset in seconds purely in safe Rust in `< 0.1 ms` by reading RFC 8536
/// TZif data from `/etc/localtime` (or `TZ` environment variable), falling back to UTC (`0`).
pub fn local_utc_offset_seconds(unix_secs: i64) -> i32 {
    if let Ok(tz) = std::env::var("TZ") {
        let trimmed = tz.trim();
        if let Some(off) = parse_fixed_posix_tz(trimmed) {
            return off;
        }
        let path = trimmed.strip_prefix(':').unwrap_or(trimmed);
        if path.starts_with('/')
            && let Ok(bytes) = std::fs::read(path)
            && let Some(off) = parse_tzif_offset(&bytes, unix_secs)
        {
            return off;
        }
        for base in ["/var/db/timezone/zoneinfo", "/usr/share/zoneinfo"] {
            let candidate = std::path::Path::new(base).join(path);
            if let Ok(bytes) = std::fs::read(candidate)
                && let Some(off) = parse_tzif_offset(&bytes, unix_secs)
            {
                return off;
            }
        }
    }
    if let Ok(bytes) = std::fs::read("/etc/localtime")
        && let Some(off) = parse_tzif_offset(&bytes, unix_secs)
    {
        return off;
    }
    0
}

fn parse_fixed_posix_tz(tz: &str) -> Option<i32> {
    if tz.eq_ignore_ascii_case("UTC") || tz.eq_ignore_ascii_case("GMT") || tz == "Z" {
        return Some(0);
    }
    // POSIX TZ format: STDoffset (note: POSIX sign is inverted vs ISO; e.g. CST-8 means UTC+08:00).
    let bytes = tz.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
        i += 1;
    }
    if i == 0 || i >= bytes.len() {
        return None;
    }
    let rest = &tz[i..];
    if rest.contains(',') {
        return None;
    }
    let (sign, digits) = if let Some(r) = rest.strip_prefix('+') {
        (-1i32, r)
    } else if let Some(r) = rest.strip_prefix('-') {
        (1i32, r)
    } else {
        (-1i32, rest)
    };
    let mut parts = digits.split(':');
    let h: i32 = parts.next()?.parse().ok()?;
    let m: i32 = match parts.next() {
        Some(ms) => ms.parse().ok()?,
        None => 0,
    };
    let s: i32 = match parts.next() {
        Some(ss) => ss.parse().ok()?,
        None => 0,
    };
    if parts.next().is_some()
        || !(0..=24).contains(&h)
        || !(0..60).contains(&m)
        || !(0..60).contains(&s)
    {
        return None;
    }
    Some(sign * (h * 3_600 + m * 60 + s))
}

/// Pure safe Rust RFC 8536 TZif (v1/v2/v3) offset extractor.
fn parse_tzif_offset(data: &[u8], unix_secs: i64) -> Option<i32> {
    if data.len() < 44 || &data[0..4] != b"TZif" {
        return None;
    }
    let version = data[4];
    let read_u32 = |off: usize| -> Option<usize> {
        let slice: [u8; 4] = data.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_be_bytes(slice) as usize)
    };
    let isutcnt = read_u32(20)?;
    let isstdcnt = read_u32(24)?;
    let leapcnt = read_u32(28)?;
    let timecnt = read_u32(32)?;
    let typecnt = read_u32(36)?;
    let charcnt = read_u32(40)?;

    let v1_body_len = timecnt
        .checked_mul(4)?
        .checked_add(timecnt)?
        .checked_add(typecnt.checked_mul(6)?)?
        .checked_add(charcnt)?
        .checked_add(leapcnt.checked_mul(8)?)?
        .checked_add(isstdcnt)?
        .checked_add(isutcnt)?;

    if (version == b'2' || version == b'3')
        && let Some(v2_start) = 44usize.checked_add(v1_body_len)
        && data.get(v2_start..v2_start + 4) == Some(b"TZif")
        && let Some(off) = parse_tzif_block(data, v2_start, true, unix_secs)
    {
        return Some(off);
    }

    parse_tzif_block(data, 0, false, unix_secs)
}

fn parse_tzif_block(
    data: &[u8],
    header_start: usize,
    is_64bit: bool,
    unix_secs: i64,
) -> Option<i32> {
    if data.len() < header_start + 44 || data.get(header_start..header_start + 4) != Some(b"TZif") {
        return None;
    }
    let read_u32 = |off: usize| -> Option<usize> {
        let slice: [u8; 4] = data.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_be_bytes(slice) as usize)
    };
    let timecnt = read_u32(header_start + 32)?;
    let typecnt = read_u32(header_start + 36)?;
    if typecnt == 0 {
        return None;
    }
    let time_size = if is_64bit { 8 } else { 4 };
    let times_start = header_start + 44;
    let types_start = times_start.checked_add(timecnt.checked_mul(time_size)?)?;
    let ttinfo_start = types_start.checked_add(timecnt)?;
    let ttinfo_end = ttinfo_start.checked_add(typecnt.checked_mul(6)?)?;
    if ttinfo_end > data.len() {
        return None;
    }

    let read_ttinfo_utoff = |idx: usize| -> Option<i32> {
        if idx >= typecnt {
            return None;
        }
        let pos = ttinfo_start + idx * 6;
        let bytes: [u8; 4] = data.get(pos..pos + 4)?.try_into().ok()?;
        Some(i32::from_be_bytes(bytes))
    };

    if timecnt == 0 {
        return read_ttinfo_utoff(0);
    }

    let mut chosen_transition: Option<usize> = None;
    for i in 0..timecnt {
        let pos = times_start + i * time_size;
        let t = if is_64bit {
            let b: [u8; 8] = data.get(pos..pos + 8)?.try_into().ok()?;
            i64::from_be_bytes(b)
        } else {
            let b: [u8; 4] = data.get(pos..pos + 4)?.try_into().ok()?;
            i64::from(i32::from_be_bytes(b))
        };
        if t <= unix_secs {
            chosen_transition = Some(i);
        } else {
            break;
        }
    }

    let type_idx = match chosen_transition {
        Some(i) => usize::from(*data.get(types_start + i)?),
        None => 0,
    };
    read_ttinfo_utoff(type_idx)
}

/// Parses an LFM3-Omni native XML `<tool_call>` block decoded with `skip_special_tokens=false`:
/// ```xml
/// <tool_call>
/// <function=NAME>
/// <parameter=K>
/// V
/// </parameter>
/// </function>
/// </tool_call>
/// ```
/// Tolerates leading/trailing whitespace, zero/multiple parameters, and multi-line / JSON /
/// punctuation parameter values. Never panics on malformed input.
pub fn parse_lfm3_tool_call(raw: &str) -> Result<ParsedToolCall> {
    let trimmed = raw.trim();
    let open_tc = trimmed
        .find("<tool_call>")
        .ok_or_else(|| DuplexError::Protocol("missing <tool_call> opening tag".into()))?;
    let after_open_tc = open_tc + "<tool_call>".len();
    let close_tc = trimmed[after_open_tc..]
        .find("</tool_call>")
        .map(|rel| after_open_tc + rel)
        .ok_or_else(|| DuplexError::Protocol("missing </tool_call> closing tag".into()))?;
    let raw_xml = trimmed[open_tc..close_tc + "</tool_call>".len()].to_string();

    let inner_tc = trimmed[after_open_tc..close_tc].trim();
    let fn_open = inner_tc.strip_prefix("<function=").ok_or_else(|| {
        DuplexError::Protocol("missing <function=NAME> tag inside <tool_call>".into())
    })?;
    let fn_name_end = fn_open
        .find('>')
        .ok_or_else(|| DuplexError::Protocol("unterminated <function=NAME> tag".into()))?;
    let name = fn_open[..fn_name_end].trim().to_string();
    if name.is_empty()
        || name.contains('<')
        || name.contains('>')
        || name.chars().any(char::is_whitespace)
    {
        return Err(DuplexError::Protocol(format!(
            "invalid function name {name:?} in <tool_call>"
        )));
    }

    let after_fn_tag = &fn_open[fn_name_end + 1..];
    let fn_close = after_fn_tag
        .rfind("</function>")
        .ok_or_else(|| DuplexError::Protocol("missing </function> closing tag".into()))?;
    let trailing_after_fn = after_fn_tag[fn_close + "</function>".len()..].trim();
    if !trailing_after_fn.is_empty() {
        return Err(DuplexError::Protocol(format!(
            "unexpected trailing content after </function>: {trailing_after_fn:?}"
        )));
    }

    let mut params_rest = after_fn_tag[..fn_close].trim();
    let mut arguments = BTreeMap::new();

    while !params_rest.is_empty() {
        let p_open = params_rest.strip_prefix("<parameter=").ok_or_else(|| {
            DuplexError::Protocol(format!(
                "expected <parameter=KEY> inside <function={name}>, got {params_rest:?}"
            ))
        })?;
        let key_end = p_open
            .find('>')
            .ok_or_else(|| DuplexError::Protocol("unterminated <parameter=KEY> tag".into()))?;
        let key = p_open[..key_end].trim().to_string();
        if key.is_empty()
            || key.contains('<')
            || key.contains('>')
            || key.chars().any(char::is_whitespace)
        {
            return Err(DuplexError::Protocol(format!(
                "invalid parameter key {key:?} in <function={name}>"
            )));
        }
        let after_key = &p_open[key_end + 1..];
        let val_end = after_key.find("</parameter>").ok_or_else(|| {
            DuplexError::Protocol(format!("missing </parameter> for key {key:?}"))
        })?;
        let raw_val = &after_key[..val_end];
        let val = strip_single_edge_newline(raw_val).to_string();
        arguments.insert(key, val);
        params_rest = after_key[val_end + "</parameter>".len()..].trim();
    }

    Ok(ParsedToolCall {
        name,
        arguments,
        raw_xml,
    })
}

/// Classifies a `<tool_call>` XML parse error into a bounded, privacy-safe snake_case
/// `detail_code` for structured TIMR telemetry (never leaks raw XML or user prompts).
pub fn classify_tool_call_parse_error(err: &DuplexError) -> &'static str {
    let msg = err.to_string();
    if msg.contains("missing <tool_call>") {
        "missing_open_tag"
    } else if msg.contains("missing </tool_call>") {
        "missing_close_tag"
    } else if msg.contains("missing <function=") {
        "missing_function_tag"
    } else if msg.contains("unterminated <function=") {
        "unterminated_function_tag"
    } else if msg.contains("invalid function name") {
        "invalid_function_name"
    } else if msg.contains("missing </function>") {
        "missing_function_close_tag"
    } else if msg.contains("unexpected trailing content") {
        "unexpected_trailing_content"
    } else if msg.contains("expected <parameter=") {
        "missing_parameter_tag"
    } else if msg.contains("unterminated <parameter=") {
        "unterminated_parameter_tag"
    } else if msg.contains("invalid parameter key") {
        "invalid_parameter_key"
    } else if msg.contains("missing </parameter>") {
        "missing_parameter_close_tag"
    } else {
        "malformed_xml"
    }
}

/// Privacy-safe structured failure category returned by [`validate_tool_call_arguments`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolArgValidationError {
    MissingRequiredParam,
    UnexpectedParam,
    InvalidParamTypeInteger,
    InvalidParamTypeNumber,
    InvalidParamTypeBoolean,
    InvalidParamTypeArray,
    InvalidParamTypeObject,
    InvalidParamEnum,
}

impl ToolArgValidationError {
    pub fn detail_code(self) -> &'static str {
        match self {
            Self::MissingRequiredParam => "missing_required_param",
            Self::UnexpectedParam => "unexpected_param",
            Self::InvalidParamTypeInteger => "invalid_param_type_integer",
            Self::InvalidParamTypeNumber => "invalid_param_type_number",
            Self::InvalidParamTypeBoolean => "invalid_param_type_boolean",
            Self::InvalidParamTypeArray => "invalid_param_type_array",
            Self::InvalidParamTypeObject => "invalid_param_type_object",
            Self::InvalidParamEnum => "invalid_param_enum",
        }
    }
}

/// Validates extracted tool arguments against `spec.parameters_schema` (`required`,
/// `additionalProperties: false`, primitive/JSON `type`, and `enum`).
pub fn validate_tool_call_arguments(
    spec: &ToolSpec,
    arguments: &BTreeMap<String, String>,
) -> std::result::Result<(), ToolArgValidationError> {
    let Some(schema_obj) = spec.parameters_schema.as_object() else {
        return Ok(());
    };
    if let Some(required) = schema_obj.get("required").and_then(Value::as_array) {
        for req_key in required.iter().filter_map(Value::as_str) {
            let present = arguments.get(req_key).is_some_and(|v| !v.trim().is_empty());
            if !present {
                return Err(ToolArgValidationError::MissingRequiredParam);
            }
        }
    }

    let props = schema_obj.get("properties").and_then(Value::as_object);
    let forbid_additional = schema_obj
        .get("additionalProperties")
        .and_then(Value::as_bool)
        == Some(false);

    for (key, raw_val) in arguments {
        let trimmed = raw_val.trim();
        let Some(prop_schema) = props.and_then(|p| p.get(key)) else {
            if forbid_additional {
                return Err(ToolArgValidationError::UnexpectedParam);
            }
            continue;
        };

        let expected_type = prop_schema.get("type").and_then(Value::as_str);
        let coerced = match expected_type {
            Some("integer") => {
                let parsed = trimmed
                    .parse::<i64>()
                    .map_err(|_| ToolArgValidationError::InvalidParamTypeInteger)?;
                Value::Number(parsed.into())
            }
            Some("number") => {
                let parsed = trimmed
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or(ToolArgValidationError::InvalidParamTypeNumber)?;
                serde_json::Number::from_f64(parsed)
                    .map(Value::Number)
                    .ok_or(ToolArgValidationError::InvalidParamTypeNumber)?
            }
            Some("boolean") => match trimmed.to_ascii_lowercase().as_str() {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                _ => return Err(ToolArgValidationError::InvalidParamTypeBoolean),
            },
            Some("array") => match serde_json::from_str::<Value>(trimmed) {
                Ok(v @ Value::Array(_)) => v,
                _ => return Err(ToolArgValidationError::InvalidParamTypeArray),
            },
            Some("object") => match serde_json::from_str::<Value>(trimmed) {
                Ok(v @ Value::Object(_)) => v,
                _ => return Err(ToolArgValidationError::InvalidParamTypeObject),
            },
            _ => Value::String(trimmed.to_string()),
        };

        if let Some(allowed) = prop_schema.get("enum").and_then(Value::as_array)
            && !allowed.is_empty()
            && !allowed.contains(&coerced)
        {
            return Err(ToolArgValidationError::InvalidParamEnum);
        }
    }

    Ok(())
}

fn strip_single_edge_newline(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

/// Truncates a tool result string to at most `MAX_TOOL_RESPONSE_CHARS` (200) Unicode scalar
/// characters before injecting into `<tool_response>` so the 256-token sliding window stays safe.
pub fn trim_tool_response(raw: &str) -> String {
    let trimmed = raw.trim();
    let count = trimmed.chars().count();
    if count <= MAX_TOOL_RESPONSE_CHARS {
        return trimmed.to_string();
    }
    let keep = MAX_TOOL_RESPONSE_CHARS.saturating_sub(1);
    let mut out: String = trimmed.chars().take(keep).collect();
    out.push('…');
    out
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

    // Check temperature range separator: '-', '~', '～', '—', '–'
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
    // Reject if immediately followed by another digit or hyphen (e.g. phone/ID/range).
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

    // Optional `:SS` seconds component.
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

    // Reject if followed by digit/colon/dot (e.g. port number `12:345` or version/IP).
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
            // Require strict boundary after ASCII unit so e.g. `10msx` or `5mm/bar` is untouched.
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

    // 1. Multi-char math / comparison / arrow symbols.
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

    // 2. CJK-bounded slash (`开启/关闭` -> `开启或关闭`), preserving paths/URLs (`/health`).
    if let Some(after_slash) = rest.strip_prefix('/') {
        let next_char = after_slash.chars().next();
        if prev_char.is_some_and(is_cjk_char) && next_char.is_some_and(is_cjk_char) {
            return Some((1, "或"));
        }
        return None;
    }

    // 3. Space- or CJK-bounded ampersand (`研发&测试` / `A & B` -> `和`).
    if let Some(after_amp) = rest.strip_prefix('&') {
        let next_char = after_amp.chars().next();
        let left_ok = prev_char.is_some_and(|c| c.is_whitespace() || is_cjk_char(c));
        let right_ok = next_char.is_some_and(|c| c.is_whitespace() || is_cjk_char(c));
        if left_ok && right_ok {
            return Some((1, "和"));
        }
        return None;
    }

    // 4. Whole-token technical abbreviations & mixed-language idioms.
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

/// Pending single-use confirmation slot tracked by [`SideEffectGate`] for a `Mutating` tool.
#[cfg(test)]
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct PendingToolConfirmation {
    pub call_id: String,
    pub turn_epoch: u64,
    pub user_text: String,
    pub tool_spec: ToolSpec,
    pub call: ParsedToolCall,
    pub created_at: Instant,
    pub timeout: Duration,
}

/// Hard gate decision returned by [`SideEffectGate::evaluate`].
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateDecision {
    AllowImmediate,
    RequireConfirmation {
        call_id: String,
        tool_name: String,
        summary: String,
    },
}

/// Resolution returned when a `ConfirmTool` command arrives at [`SideEffectGate`].
#[cfg(test)]
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub enum ConfirmResolution {
    /// Approved once; the single-use confirmation slot has been permanently destroyed.
    Approved(PendingToolConfirmation),
    /// Rejected by user; returns deterministic cancelled `<tool_response>`.
    Rejected {
        pending: PendingToolConfirmation,
        cancelled_response: String,
    },
    /// Confirmation slot expired before approval; returns deterministic cancelled `<tool_response>`.
    TimedOut {
        pending: PendingToolConfirmation,
        cancelled_response: String,
    },
    /// Attempted replay of an already-consumed `call_id` (rejected to prevent double execution).
    AlreadyConsumed { call_id: String },
    /// Unknown `call_id` (not registered in this `SideEffectGate`).
    NotFound { call_id: String },
}

/// Hard executor-side `Side-effect gate` enforcing single-use confirmation for `Mutating` tools
/// and zero-friction pass-through for `ReadOnly` tools (ADR-0021).
#[cfg(test)]
#[derive(Debug)]
pub struct SideEffectGate {
    pending: HashMap<String, PendingToolConfirmation>,
    consumed: HashSet<String>,
    confirmation_timeout: Duration,
}

#[cfg(test)]
impl Default for SideEffectGate {
    fn default() -> Self {
        Self::new(Duration::from_secs(DEFAULT_CONFIRMATION_TIMEOUT_SECS))
    }
}

#[cfg(test)]
#[allow(dead_code)]
impl SideEffectGate {
    pub fn new(confirmation_timeout: Duration) -> Self {
        Self {
            pending: HashMap::new(),
            consumed: HashSet::new(),
            confirmation_timeout,
        }
    }

    #[cfg(test)]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Evaluates whether `spec` may run immediately (`ReadOnly`) or must block in a single-use
    /// confirmation slot (`Mutating`).
    pub fn evaluate(
        &mut self,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        spec: &ToolSpec,
        call: ParsedToolCall,
        now: Instant,
    ) -> GateDecision {
        match spec.side_effect {
            ToolSideEffect::ReadOnly => GateDecision::AllowImmediate,
            ToolSideEffect::Mutating => {
                let summary = call.concise_summary();
                let tool_name = spec.name.clone();
                self.pending.insert(
                    call_id.clone(),
                    PendingToolConfirmation {
                        call_id: call_id.clone(),
                        turn_epoch,
                        user_text,
                        tool_spec: spec.clone(),
                        call,
                        created_at: now,
                        timeout: self.confirmation_timeout,
                    },
                );
                GateDecision::RequireConfirmation {
                    call_id,
                    tool_name,
                    summary,
                }
            }
        }
    }

    /// Consumes a pending confirmation slot at most once. Any replay with the same `call_id`
    /// returns `ConfirmResolution::AlreadyConsumed`.
    pub fn resolve_confirmation(
        &mut self,
        call_id: &str,
        approved: bool,
        now: Instant,
    ) -> ConfirmResolution {
        let Some(entry) = self.pending.remove(call_id) else {
            if self.consumed.contains(call_id) {
                return ConfirmResolution::AlreadyConsumed {
                    call_id: call_id.to_string(),
                };
            }
            return ConfirmResolution::NotFound {
                call_id: call_id.to_string(),
            };
        };
        self.consumed.insert(entry.call_id.clone());

        if now.saturating_duration_since(entry.created_at) >= entry.timeout {
            return ConfirmResolution::TimedOut {
                pending: entry,
                cancelled_response: CANCELLED_TIMEOUT_TOOL_RESPONSE.to_string(),
            };
        }

        if approved {
            ConfirmResolution::Approved(entry)
        } else {
            ConfirmResolution::Rejected {
                pending: entry,
                cancelled_response: CANCELLED_REJECTED_TOOL_RESPONSE.to_string(),
            }
        }
    }

    /// Cancels all pending confirmations tied to an earlier `turn_epoch < new_turn_epoch`.
    pub fn cancel_for_turn_epoch_before(
        &mut self,
        new_turn_epoch: u64,
    ) -> Vec<(PendingToolConfirmation, String)> {
        let stale_ids: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, p)| p.turn_epoch < new_turn_epoch)
            .map(|(id, _)| id.clone())
            .collect();
        let mut out = Vec::with_capacity(stale_ids.len());
        for id in stale_ids {
            if let Some(entry) = self.pending.remove(&id) {
                self.consumed.insert(entry.call_id.clone());
                out.push((entry, CANCELLED_BARGE_IN_TOOL_RESPONSE.to_string()));
            }
        }
        out
    }

    /// Expires all pending confirmations whose timeout has elapsed.
    pub fn expire_timed_out(&mut self, now: Instant) -> Vec<(PendingToolConfirmation, String)> {
        let expired_ids: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, p)| now.saturating_duration_since(p.created_at) >= p.timeout)
            .map(|(id, _)| id.clone())
            .collect();
        let mut out = Vec::with_capacity(expired_ids.len());
        for id in expired_ids {
            if let Some(entry) = self.pending.remove(&id) {
                self.consumed.insert(entry.call_id.clone());
                out.push((entry, CANCELLED_TIMEOUT_TOOL_RESPONSE.to_string()));
            }
        }
        out
    }

    /// Cancels and clears all pending confirmation slots (e.g., on `Reset` or disconnect).
    pub fn cancel_all(
        &mut self,
        cancelled_response: &str,
    ) -> Vec<(PendingToolConfirmation, String)> {
        let drained: Vec<PendingToolConfirmation> = self.pending.drain().map(|(_, v)| v).collect();
        let mut out = Vec::with_capacity(drained.len());
        for entry in drained {
            self.consumed.insert(entry.call_id.clone());
            out.push((entry, cancelled_response.to_string()));
        }
        out
    }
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

/// Helper to build the exact effective `text_only_suppress_ids` set for `P1aDuplexEngine`,
/// guaranteeing that when `tools_enabled == false` (offline `eval-p1a`), `<tool_call>` and
/// `</tool_call>` remain suppressed identically to Wave 1, while `tools_enabled == true`
/// releases the native LFM3 XML special token range (`125019..=125026`).
pub fn build_effective_text_only_suppress_ids(
    base_suppress_ids: &HashSet<u32>,
    tool_xml_token_ids: &HashSet<u32>,
    tools_enabled: bool,
) -> HashSet<u32> {
    if !tools_enabled {
        return base_suppress_ids.clone();
    }
    base_suppress_ids
        .iter()
        .copied()
        .filter(|id| {
            !LFM3_TOOL_XML_SPECIAL_TOKEN_RANGE.contains(id) && !tool_xml_token_ids.contains(id)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfm3_xml_parser_handles_zero_single_multi_multiline_and_malformed_inputs() {
        // 0 parameters (e.g. get_current_time) with surrounding whitespace.
        let zero_param =
            "  \n<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>\n ";
        let parsed = parse_lfm3_tool_call(zero_param).expect("parse zero-param tool call");
        assert_eq!(parsed.name, "get_current_time");
        assert!(parsed.arguments.is_empty());
        assert_eq!(
            parsed.raw_xml,
            "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>"
        );

        // Single parameter.
        let single_param = "<tool_call>\n<function=weather>\n<parameter=city>\n成都\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_lfm3_tool_call(single_param).expect("parse single-param tool call");
        assert_eq!(parsed.name, "weather");
        assert_eq!(
            parsed.arguments.get("city").map(String::as_str),
            Some("成都")
        );

        // Multi-parameter with multiline + JSON + punctuation value.
        let multi_param = r#"<tool_call>
<function=send_note>
<parameter=title>
周报: 2026-12-28 (v2)
</parameter>
<parameter=payload>
{"tags": ["a", "b"], "score": 98.5}
第二行：包含，标点！和 12~20°C
</parameter>
</function>
</tool_call>"#;
        let parsed = parse_lfm3_tool_call(multi_param).expect("parse multi-param tool call");
        assert_eq!(parsed.name, "send_note");
        assert_eq!(
            parsed.arguments.get("title").map(String::as_str),
            Some("周报: 2026-12-28 (v2)")
        );
        assert_eq!(
            parsed.arguments.get("payload").map(String::as_str),
            Some("{\"tags\": [\"a\", \"b\"], \"score\": 98.5}\n第二行：包含，标点！和 12~20°C")
        );

        // Malformed inputs degrade gracefully to Err (never panic).
        for malformed in [
            "",
            "<tool_call><function=foo></function>",
            "<tool_call><function=></function></tool_call>",
            "<tool_call><function=foo><parameter=k>unclosed</function></tool_call>",
            "<tool_call><function=foo><parameter=>v</parameter></function></tool_call>",
            "<tool_call><function=foo>stray text</function></tool_call>",
            "<tool_call><function=foo></function>junk</tool_call>",
            "<tool_call>no function</tool_call>",
        ] {
            assert!(
                parse_lfm3_tool_call(malformed).is_err(),
                "expected malformed XML to fail cleanly: {malformed:?}"
            );
        }
    }

    #[test]
    fn tool_registry_enforces_12_tool_soft_cap_deterministically() {
        let mut reg = ToolRegistry::with_builtins();
        for i in 1..=15 {
            let name = format!("mcp_tool_{i:02}");
            let spec = ToolSpec {
                name: name.clone(),
                description: format!("Tool {i}"),
                parameters_schema: json!({"type": "object", "properties": {}}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            };
            reg.register(Arc::new(SyncToolExecutor::new(spec, move |_| {
                Ok(format!("ok:{name}"))
            })));
        }
        assert_eq!(reg.len(), 18);
        assert_eq!(reg.front_model_tool_count(), MAX_FRONT_MODEL_TOOLS);

        let specs = reg.specs_for_front_model();
        assert_eq!(specs.len(), 12);
        assert_eq!(specs[0].name, "get_current_time");
        assert_eq!(specs[1].name, "delegate_background");
        assert_eq!(specs[2].name, "cancel_background_task");
        assert_eq!(specs[3].name, "mcp_tool_01");
        assert_eq!(specs[11].name, "mcp_tool_09");

        let block = reg.render_tools_block().expect("tools block");
        assert!(block.starts_with("<tools>\n"));
        assert!(block.ends_with("\n</tools>"));
        assert!(block.contains("mcp_tool_09"));
        assert!(!block.contains("mcp_tool_10"));
        assert!(!block.contains("mcp_tool_15"));
    }

    #[test]
    fn tool_response_trimming_enforces_200_char_cap_for_utf8_and_cjk() {
        let short = "  今天北京晴，12到20摄氏度。  ";
        assert_eq!(trim_tool_response(short), "今天北京晴，12到20摄氏度。");

        let exact_200: String = "中".repeat(MAX_TOOL_RESPONSE_CHARS);
        assert_eq!(trim_tool_response(&exact_200).chars().count(), 200);
        assert_eq!(trim_tool_response(&exact_200), exact_200);

        let long_250: String = "天".repeat(250);
        let trimmed = trim_tool_response(&long_250);
        assert_eq!(trimmed.chars().count(), MAX_TOOL_RESPONSE_CHARS);
        assert!(trimmed.ends_with('…'));
    }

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
        // Must not mangle host:port or plain text.
        assert_eq!(
            normalize_for_spoken_tts("访问 127.0.0.1:8765 查看状态"),
            "访问 127.0.0.1:8765 查看状态"
        );
    }

    #[tokio::test]
    async fn builtin_get_current_time_formats_local_date_weekday_24h_time_and_offset_sub_ms() {
        // Deterministic civil-from-days + Chinese weekday + offset check.
        // 2026-12-28 03:59:15 UTC == 2026-12-28 11:59:15 +08:00 (Monday / 星期一)
        let formatted = format_local_time_with_offset(1_798_430_355, 8 * 3_600);
        assert_eq!(formatted, "2026-12-28 星期一 11:59:15 UTC+08:00");
        let concise = format_local_time_concise(1_798_430_355, 8 * 3_600);
        assert_eq!(
            concise,
            r#"{"date":"2026年12月28日 星期一","weekday":"星期一","time":"11:59"}"#
        );

        let reg = ToolRegistry::with_builtins();
        let tool = reg.get(GetCurrentTimeTool::NAME).expect("builtin tool");
        assert_eq!(tool.spec().side_effect, ToolSideEffect::ReadOnly);
        assert_eq!(tool.spec().mode, ToolExecMode::Foreground);

        // Warm one call then verify steady-state latency and concise JSON structure.
        let _ = tool.invoke(BTreeMap::new()).await.unwrap();
        let t0 = Instant::now();
        let out = tool.invoke(BTreeMap::new()).await.unwrap();
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(5),
            "get_current_time took too long: {elapsed:?}"
        );
        let parsed: Value = serde_json::from_str(&out).expect("concise JSON");
        assert!(
            parsed["date"].as_str().unwrap_or_default().contains('年'),
            "missing Chinese date in {out:?}"
        );
        assert!(
            parsed["weekday"]
                .as_str()
                .unwrap_or_default()
                .starts_with("星期"),
            "missing weekday in {out:?}"
        );
        assert_eq!(
            parsed["time"].as_str().unwrap_or_default().len(),
            5,
            "expected HH:MM without seconds in {out:?}"
        );
        assert!(!out.contains("UTC"), "must omit noisy UTC suffix: {out:?}");
    }

    #[test]
    fn builtin_tool_intent_guard_blocks_everyday_misfires_and_passes_genuine_and_mcp_calls() {
        // Genuine time / date / calendar / holiday queries pass.
        for q in [
            "现在几点了",
            "现在几点了？",
            "今天是什么日子？",
            "今天是多少号？",
            "今天星期几",
            "今天几号？",
            "现在是什么时间",
            "最近有什么节假日吗？",
            "可以查一下现在今天是多少号，然后算一下最近的节假日是什么时候。",
            "今年农历几月几号",
            "下一个长假是什么时候",
            "what time is it",
            "what date is today",
            "any upcoming holiday",
        ] {
            assert!(
                builtin_tool_matches_user_intent(GetCurrentTimeTool::NAME, q),
                "expected get_current_time to pass for {q:?}"
            );
        }
        // Everyday utterances merely containing "现在"/"当前" must be blocked.
        for q in [
            "你现在的上下文有多长怎么感觉你的上下文不是很长的样子",
            "你现在的上下文有多长，怎么感觉你的上下文不是很长的样子",
            "你现在能干嘛？",
            "你当前支持什么功能",
            "那你能做什么？",
            "一加一等于几？",
            "给我讲个简短的笑话",
        ] {
            assert!(
                !builtin_tool_matches_user_intent(GetCurrentTimeTool::NAME, q),
                "expected get_current_time to be suppressed for {q:?}"
            );
        }
        // Background delegation: explicit deep/background/holiday lookup requests pass; simple QA/math blocked.
        for q in [
            "帮我放后台深度对比一下 Rust 的 tokio 和 async-std，做好了再告诉我",
            "帮我查一下最近有什么节假日",
            "可以查一下现在今天是多少号，然后算一下最近的节假日是什么时候。",
        ] {
            assert!(
                builtin_tool_matches_user_intent(
                    crate::background_tasks::DELEGATE_BACKGROUND_TOOL_NAME,
                    q
                ),
                "expected delegate_background to pass for {q:?}"
            );
        }
        for q in [
            "一加一等于几？",
            "你现在的上下文有多长怎么感觉你的上下文不是很长的样子",
            "你现在能干嘛？",
            "给我讲个简短的笑话",
            "现在几点了",
            "今天是什么日子？",
        ] {
            assert!(
                !builtin_tool_matches_user_intent(
                    crate::background_tasks::DELEGATE_BACKGROUND_TOOL_NAME,
                    q
                ),
                "expected delegate_background to be suppressed for {q:?}"
            );
        }
        // Cancel background task.
        assert!(builtin_tool_matches_user_intent(
            crate::background_tasks::CANCEL_BACKGROUND_TASK_TOOL_NAME,
            "取消刚才那个后台任务"
        ));
        assert!(!builtin_tool_matches_user_intent(
            crate::background_tasks::CANCEL_BACKGROUND_TASK_TOOL_NAME,
            "一加一等于几？"
        ));
        // Empty ASR or external MCP tools always pass through untouched.
        assert!(builtin_tool_matches_user_intent(
            GetCurrentTimeTool::NAME,
            ""
        ));
        assert!(builtin_tool_matches_user_intent(
            "mcp_custom_weather",
            "你现在的上下文有多长"
        ));
    }

    #[test]
    fn side_effect_gate_enforces_readonly_passthrough_and_single_use_mutating_confirmation() {
        let mut gate = SideEffectGate::new(Duration::from_secs(10));
        let t0 = Instant::now();

        let ro_spec = ToolSpec {
            name: "get_current_time".into(),
            description: "time".into(),
            parameters_schema: json!({"type": "object"}),
            side_effect: ToolSideEffect::ReadOnly,
            mode: ToolExecMode::Foreground,
        };
        let ro_call = ParsedToolCall {
            name: "get_current_time".into(),
            arguments: BTreeMap::new(),
            raw_xml: "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>".into(),
        };
        assert_eq!(
            gate.evaluate("tc-ro".into(), 1, "几点了".into(), &ro_spec, ro_call, t0),
            GateDecision::AllowImmediate
        );
        assert_eq!(gate.pending_len(), 0);

        let mut_spec = ToolSpec {
            name: "delete_event".into(),
            description: "delete".into(),
            parameters_schema: json!({"type": "object"}),
            side_effect: ToolSideEffect::Mutating,
            mode: ToolExecMode::Foreground,
        };
        let mut args = BTreeMap::new();
        args.insert("id".into(), "42".into());
        let mut_call = ParsedToolCall {
            name: "delete_event".into(),
            arguments: args,
            raw_xml: "<tool_call>\n<function=delete_event>\n<parameter=id>\n42\n</parameter>\n</function>\n</tool_call>".into(),
        };

        // 1. Mutating blocked -> rejected.
        let decision = gate.evaluate(
            "tc-m1".into(),
            2,
            "删掉日程42".into(),
            &mut_spec,
            mut_call.clone(),
            t0,
        );
        assert!(matches!(decision, GateDecision::RequireConfirmation { .. }));
        assert!(matches!(
            gate.resolve_confirmation("tc-m1", false, t0 + Duration::from_secs(1)),
            ConfirmResolution::Rejected { ref cancelled_response, .. }
                if cancelled_response == CANCELLED_REJECTED_TOOL_RESPONSE
        ));
        assert!(matches!(
            gate.resolve_confirmation("tc-m1", true, t0 + Duration::from_secs(2)),
            ConfirmResolution::AlreadyConsumed { .. }
        ));

        // 2. Mutating blocked -> approved once -> replay rejected.
        let _ = gate.evaluate(
            "tc-m2".into(),
            3,
            "删掉日程42".into(),
            &mut_spec,
            mut_call.clone(),
            t0,
        );
        assert!(matches!(
            gate.resolve_confirmation("tc-m2", true, t0 + Duration::from_secs(1)),
            ConfirmResolution::Approved(ref p) if p.call_id == "tc-m2"
        ));
        assert!(matches!(
            gate.resolve_confirmation("tc-m2", true, t0 + Duration::from_secs(2)),
            ConfirmResolution::AlreadyConsumed { .. }
        ));

        // 3. Timeout rejection.
        let _ = gate.evaluate("tc-m3".into(), 4, "删掉".into(), &mut_spec, mut_call, t0);
        assert!(matches!(
            gate.resolve_confirmation("tc-m3", true, t0 + Duration::from_secs(15)),
            ConfirmResolution::TimedOut { ref cancelled_response, .. }
                if cancelled_response == CANCELLED_TIMEOUT_TOOL_RESPONSE
        ));
    }

    #[test]
    fn effective_text_only_suppress_ids_keeps_tool_tokens_suppressed_when_tools_disabled() {
        let base: HashSet<u32> = [100, 101, 125_019, 125_020, 125_021, 125_023].into();
        let tool_ids: HashSet<u32> = [125_019, 125_020, 125_021, 125_023].into();

        // Offline eval-p1a (`tools_enabled = false`) MUST remain bit-identical.
        let off = build_effective_text_only_suppress_ids(&base, &tool_ids, false);
        assert_eq!(off, base);
        assert!(off.contains(&LFM3_TOOL_CALL_START_TOKEN_ID));
        assert!(off.contains(&LFM3_TOOL_CALL_END_TOKEN_ID));

        // Tools enabled releases 125019..=125026 while preserving non-tool control suppressions.
        let on = build_effective_text_only_suppress_ids(&base, &tool_ids, true);
        assert!(on.contains(&100));
        assert!(on.contains(&101));
        assert!(!on.contains(&125_019));
        assert!(!on.contains(&125_020));
        assert!(!on.contains(&125_021));
        assert!(!on.contains(&125_023));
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

        // 8 consecutive thinking picks cycle [1000, 2000, 3000, 4000, 1000, ...] with zero adjacent repeats.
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

        // Tool pool stays completely independent of thinking cursor.
        let t0 = cache.next_clip_i16_chunks()[0][0];
        let t1 = cache.next_clip_i16_chunks_for(FillerKind::Tool)[0][0];
        assert_eq!((t0, t1), (100, 200));

        // f32 helper normalizes cleanly into [-1, 1].
        let f32_chunks = cache.next_clip_f32_chunks_for(FillerKind::Thinking);
        assert_eq!(f32_chunks.len(), 1);
        assert!((f32_chunks[0][0] - (1_000.0 / 32_768.0)).abs() < 1e-6);

        // Fallback when only thinking pool is populated.
        let thinking_only = FillerAudioCache::from_thinking_i16_clips(vec![vec![5_000i16; 160]]);
        assert_eq!(thinking_only.next_clip_i16_chunks()[0][0], 5_000);

        // Context-bucketed selection: Skip returns empty; Soft & Analytical rotate independently
        // without consecutive repeats.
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
        // Must preserve ordinary Chinese, English words, paths, and host:port untouched.
        assert_eq!(
            normalize_for_spoken_tts("访问 127.0.0.1:8765 的 /health 接口查看状态"),
            "访问 127.0.0.1:8765 的 /health 接口查看状态"
        );

        // Optional personal PronunciationTable: empty is zero-overhead passthrough.
        let empty = PronunciationTable::new();
        assert!(empty.is_empty());
        assert_eq!(
            normalize_for_spoken_tts_with_table("这是 good 项目", Some(&empty)),
            "这是 good 项目"
        );

        // Key=value and JSON loaders + longest-first + ASCII word boundary safety.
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
        let mut raw = vec![0.0_f32; 4_800]; // 200 ms leading silence
        raw.extend(std::iter::repeat_n(0.25_f32, 7_200)); // 300 ms voice
        raw.extend(std::iter::repeat_n(0.0_f32, 9_600)); // 400 ms dead-air tail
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
    fn classify_tool_call_parse_error_and_validate_arguments_return_privacy_safe_codes() {
        let missing_close = parse_lfm3_tool_call("<tool_call><function=get_time>").unwrap_err();
        assert_eq!(
            classify_tool_call_parse_error(&missing_close),
            "missing_close_tag"
        );
        let bad_fn = parse_lfm3_tool_call("<tool_call><function=bad name></function></tool_call>")
            .unwrap_err();
        assert_eq!(
            classify_tool_call_parse_error(&bad_fn),
            "invalid_function_name"
        );

        let spec = ToolSpec {
            name: "search_docs".into(),
            description: "search".into(),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "limit": { "type": "integer" },
                    "threshold": { "type": "number" },
                    "strict": { "type": "boolean" },
                    "mode": { "type": "string", "enum": ["fast", "deep"] }
                },
                "required": ["query"],
                "additionalProperties": false
            }),
            side_effect: ToolSideEffect::ReadOnly,
            mode: ToolExecMode::Foreground,
        };

        assert_eq!(
            validate_tool_call_arguments(&spec, &BTreeMap::new()),
            Err(ToolArgValidationError::MissingRequiredParam)
        );
        assert_eq!(
            validate_tool_call_arguments(
                &spec,
                &BTreeMap::from([
                    ("query".into(), "rust".into()),
                    ("limit".into(), "abc".into())
                ])
            ),
            Err(ToolArgValidationError::InvalidParamTypeInteger)
        );
        assert_eq!(
            validate_tool_call_arguments(
                &spec,
                &BTreeMap::from([
                    ("query".into(), "rust".into()),
                    ("threshold".into(), "NaN".into())
                ])
            ),
            Err(ToolArgValidationError::InvalidParamTypeNumber)
        );
        assert_eq!(
            validate_tool_call_arguments(
                &spec,
                &BTreeMap::from([
                    ("query".into(), "rust".into()),
                    ("strict".into(), "maybe".into())
                ])
            ),
            Err(ToolArgValidationError::InvalidParamTypeBoolean)
        );
        assert_eq!(
            validate_tool_call_arguments(
                &spec,
                &BTreeMap::from([
                    ("query".into(), "rust".into()),
                    ("mode".into(), "turbo".into())
                ])
            ),
            Err(ToolArgValidationError::InvalidParamEnum)
        );
        assert_eq!(
            validate_tool_call_arguments(
                &spec,
                &BTreeMap::from([
                    ("query".into(), "rust".into()),
                    ("extra".into(), "1".into())
                ])
            ),
            Err(ToolArgValidationError::UnexpectedParam)
        );
        assert_eq!(
            validate_tool_call_arguments(
                &spec,
                &BTreeMap::from([
                    ("query".into(), "rust".into()),
                    ("limit".into(), "5".into()),
                    ("threshold".into(), "0.75".into()),
                    ("strict".into(), "true".into()),
                    ("mode".into(), "deep".into())
                ])
            ),
            Ok(())
        );
    }
}
