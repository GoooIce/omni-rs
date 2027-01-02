//! Shared `Backend delegation` configuration, pure-text prompt/message builders, OpenAI
//! `Capability provider` HTTP helpers, `SessionSummaryCoordinator`, and built-in
//! `delegate_background` / `cancel_background_task` tool descriptors.
//!
//! Runtime scheduling, concurrency caps, Tier 2A/2B execution, and `Pending announcement`
//! emission are owned exclusively by [`crate::execution::ExecutionRuntime`] and
//! [`crate::turn_core::TurnStateCore`]'s embedded `JobLedger` (`ADR-0025`).

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    error::{DuplexError, Result},
    execution_harness::ExecutionHarness,
    live_history::{
        LiveHistoryEntry, SESSION_SUMMARY_MAX_CHARS, SESSION_SUMMARY_MAX_TOKENS, SessionSummaryJob,
        truncate_session_summary,
    },
    outbound_http::{
        JsonPostRequest, OutboundHttpClient, normalize_chat_completions_url, resolve_bearer_api_key,
    },
    p1a_protocol::{AsyncTaskStatus, ToolExecMode, ToolSideEffect},
    tool_runtime::{ToolExecutor, ToolFuture, ToolSpec, trim_tool_response},
};

/// Default local OpenAI-compatible Magpie `Capability provider` endpoint.
pub const DEFAULT_BACKEND_BASE_URL: &str = "http://127.0.0.1:3425/v1";

/// Default Magpie backend model identifier.
pub const DEFAULT_BACKEND_MODEL: &str = "group/never-stuck";

/// Default per-background-task timeout in seconds.
pub const DEFAULT_BACKEND_TIMEOUT_SECS: u64 = 90;

/// Maximum concurrent in-flight background tasks per session (ADR-0021).
pub const MAX_CONCURRENT_BACKGROUND_TASKS: usize = 2;

/// Maximum recent pure-text history turns forwarded to the `Capability provider`.
pub const MAX_BACKEND_HISTORY_TURNS: usize = 5;

/// Minimum continuous user silence (ms) before speaking a `Pending announcement`.
pub const PROACTIVE_ANNOUNCEMENT_IDLE_MS: u64 = 1_000;

/// Built-in background delegation tool name.
pub const DELEGATE_BACKGROUND_TOOL_NAME: &str = "delegate_background";

/// Built-in opt-in Tier 2B ACP background delegation tool name (registered only when ACP is enabled).
pub const DELEGATE_ACP_TOOL_NAME: &str = "delegate_acp";

/// Built-in foreground cancellation tool name.
pub const CANCEL_BACKGROUND_TASK_TOOL_NAME: &str = "cancel_background_task";

pub(crate) const BACKEND_DELEGATION_SYSTEM_PROMPT: &str = "你是全双工语音助手的后台研究与推理能力提供者。\
请基于提供的纯文本对话历史和委派目标，直接给出准确、自然、适合中文语音播报的简明结论。\
严格控制在 200 字以内，不要使用 Markdown 标题、代码块或多余客套。";

pub(crate) const SESSION_SUMMARY_SYSTEM_PROMPT: &str = "你是全双工中文语音对话的上下文摘要压缩器。\
请将已有会话摘要与新移出近窗的早期对话合并为一条紧凑、客观的中文背景记忆。\
保留用户身份/偏好/核心诉求/已确认结论，去掉寒暄与冗余细节，严格控制在 150 字以内，\
不使用 Markdown、项目符号或角色标签，直接输出摘要正文。";

/// Default timeout ceiling (seconds) for an asynchronous background `Session summary` call.
pub const DEFAULT_SESSION_SUMMARY_TIMEOUT_SECS: u64 = 30;

/// Default cooldown (seconds) after a failed `Session summary` request before retrying.
pub const DEFAULT_SESSION_SUMMARY_FAILURE_COOLDOWN_SECS: u64 = 30;

/// Configuration for the OpenAI-compatible `Capability provider` and `BackgroundTaskHub`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendDelegationConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout: Duration,
    pub max_concurrent: usize,
}

impl Default for BackendDelegationConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_BACKEND_BASE_URL.to_string(),
            model: DEFAULT_BACKEND_MODEL.to_string(),
            api_key: None,
            timeout: Duration::from_secs(DEFAULT_BACKEND_TIMEOUT_SECS),
            max_concurrent: MAX_CONCURRENT_BACKGROUND_TASKS,
        }
    }
}

impl BackendDelegationConfig {
    /// Resolves the Bearer API key from explicit config first, falling back to standard env vars
    /// (`LFM3_BACKEND_API_KEY` -> `MAGPIE_API_KEY` -> `OPENAI_API_KEY`).
    pub fn effective_api_key(&self) -> Option<String> {
        resolve_bearer_api_key(self.api_key.as_deref())
    }

    pub fn chat_completions_url(&self) -> String {
        normalize_chat_completions_url(&self.base_url)
    }
}

/// Completed / failed / timed-out background task result queued for polite proactive speaking
/// once the user has been continuously idle for `>= 1.0 s`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingAnnouncement {
    pub task_id: String,
    pub tool_name: Option<String>,
    pub summary: String,
    pub status: AsyncTaskStatus,
    pub elapsed_ms: u64,
}

/// Shared pure-text OpenAI `/chat/completions` `messages` builder combining:
/// 1. `system_prompt` (`role: "system"`);
/// 2. optional non-empty rolling `Session summary` placed immediately BEFORE near-window history
///    (completely omitted when `None` or whitespace-only);
/// 3. up to the latest `max_history_turns` entries from near-window `LiveTextHistory`;
/// 4. final current-turn `user_message` (`role: "user"`).
///
/// Reused by both asynchronous `Backend delegation` and Wave 2 foreground `Model escalation`
/// (zero raw audio / binary data).
pub fn build_conversation_chat_messages(
    system_prompt: &str,
    session_summary: Option<&str>,
    history_entries: &[LiveHistoryEntry],
    max_history_turns: usize,
    user_message: &str,
) -> Vec<Value> {
    let mut messages = Vec::with_capacity(3 + max_history_turns * 2);
    messages.push(json!({
        "role": "system",
        "content": system_prompt,
    }));

    if let Some(summary) = session_summary.map(str::trim).filter(|s| !s.is_empty()) {
        messages.push(json!({
            "role": "system",
            "content": format!("[会话上下文摘要]\n{summary}"),
        }));
    }

    let skip = history_entries.len().saturating_sub(max_history_turns);
    for entry in history_entries.iter().skip(skip) {
        match entry {
            LiveHistoryEntry::Qa {
                user_text: u,
                assistant_text: a,
            } => {
                if !u.trim().is_empty() {
                    messages.push(json!({ "role": "user", "content": u.trim() }));
                }
                if !a.trim().is_empty() {
                    messages.push(json!({ "role": "assistant", "content": a.trim() }));
                }
            }
            LiveHistoryEntry::ToolInteraction {
                user_text: u,
                tool_response_text,
                final_assistant_text,
                ..
            } => {
                if !u.trim().is_empty() {
                    messages.push(json!({ "role": "user", "content": u.trim() }));
                }
                let reply = final_assistant_text
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| tool_response_text.trim());
                if !reply.is_empty() {
                    messages.push(json!({ "role": "assistant", "content": reply }));
                }
            }
            LiveHistoryEntry::BackgroundAnnouncement {
                summary,
                spoken_text,
                ..
            } => {
                let text = if !spoken_text.trim().is_empty() {
                    spoken_text.trim()
                } else {
                    summary.trim()
                };
                if !text.is_empty() {
                    messages.push(json!({ "role": "assistant", "content": text }));
                }
            }
        }
    }

    messages.push(json!({
        "role": "user",
        "content": user_message,
    }));
    messages
}

/// Builds the pure-text OpenAI `/chat/completions` `messages` payload for `delegate_background`.
/// Strictly includes the optional rolling `Session summary` (before near-window turns, omitted when
/// empty), at most the latest `MAX_BACKEND_HISTORY_TURNS (5)` text entries, and the current turn
/// user transcript / delegation goal (zero raw audio / binary data).
#[cfg(test)]
pub fn build_backend_chat_messages(
    session_summary: Option<&str>,
    history_entries: &[LiveHistoryEntry],
    user_text: &str,
    goal: &str,
) -> Vec<Value> {
    build_backend_chat_messages_with_harness(
        session_summary,
        history_entries,
        user_text,
        goal,
        &ExecutionHarness::shared_default(),
    )
}

/// Harness-backed variant of [`build_backend_chat_messages`].
pub fn build_backend_chat_messages_with_harness(
    session_summary: Option<&str>,
    history_entries: &[LiveHistoryEntry],
    user_text: &str,
    goal: &str,
    harness: &ExecutionHarness,
) -> Vec<Value> {
    let u_clean = user_text.trim();
    let g_clean = goal.trim();
    let final_user = match (u_clean.is_empty(), g_clean.is_empty()) {
        (false, false) if u_clean != g_clean => {
            format!("本轮用户原话：{u_clean}\n委派任务目标：{g_clean}")
        }
        (false, _) => u_clean.to_string(),
        (true, false) => g_clean.to_string(),
        (true, true) => "请协助处理用户的最新请求。".to_string(),
    };
    let be = harness.backend();
    build_conversation_chat_messages(
        &be.delegation_system_prompt,
        session_summary,
        history_entries,
        be.max_history_turns,
        &final_user,
    )
}

fn extract_openai_message_content(resp_json: &Value) -> Result<String> {
    let choice = resp_json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| DuplexError::Protocol("backend response missing choices[0]".into()))?;
    let content = choice
        .get("message")
        .and_then(|m| m.get("content"))
        .or_else(|| choice.get("text"))
        .ok_or_else(|| {
            DuplexError::Protocol("backend response missing choices[0].message.content".into())
        })?;

    let raw = match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        other => other.to_string(),
    };
    let trimmed = trim_tool_response(&raw);
    if trimmed.is_empty() {
        return Err(DuplexError::Protocol(
            "backend capability provider returned empty content".into(),
        ));
    }
    Ok(trimmed)
}

/// Builds the pure-text OpenAI `/chat/completions` `messages` payload for rolling
/// `Session summary` compression of evicted near-window turns.
#[cfg(test)]
pub fn build_session_summary_messages(
    existing_summary: Option<&str>,
    evicted_entries: &[LiveHistoryEntry],
) -> Vec<Value> {
    build_session_summary_messages_with_harness(
        existing_summary,
        evicted_entries,
        &ExecutionHarness::shared_default(),
    )
}

/// Harness-backed variant of [`build_session_summary_messages`].
pub fn build_session_summary_messages_with_harness(
    existing_summary: Option<&str>,
    evicted_entries: &[LiveHistoryEntry],
    harness: &ExecutionHarness,
) -> Vec<Value> {
    let mut lines = Vec::new();
    if let Some(prev) = existing_summary.map(str::trim).filter(|s| !s.is_empty()) {
        lines.push(format!("【已有摘要】\n{prev}"));
    }
    lines.push("【新移出近窗的早期对话】".to_string());
    for entry in evicted_entries {
        match entry {
            LiveHistoryEntry::Qa {
                user_text,
                assistant_text,
            } => {
                lines.push(format!("用户：{}", user_text.trim()));
                lines.push(format!("助手：{}", assistant_text.trim()));
            }
            LiveHistoryEntry::ToolInteraction {
                user_text,
                tool_response_text,
                final_assistant_text,
                ..
            } => {
                lines.push(format!("用户：{}", user_text.trim()));
                let reply = final_assistant_text
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| tool_response_text.trim());
                lines.push(format!("助手（工具结果）：{reply}"));
            }
            LiveHistoryEntry::BackgroundAnnouncement {
                summary,
                spoken_text,
                ..
            } => {
                let text = if !spoken_text.trim().is_empty() {
                    spoken_text.trim()
                } else {
                    summary.trim()
                };
                lines.push(format!("后台播报：{text}"));
            }
        }
    }
    vec![
        json!({
            "role": "system",
            "content": harness.backend().session_summary_system_prompt,
        }),
        json!({
            "role": "user",
            "content": lines.join("\n"),
        }),
    ]
}

fn extract_openai_message_raw(resp_json: &Value) -> Result<String> {
    let choice = resp_json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| DuplexError::Protocol("backend response missing choices[0]".into()))?;
    let content = choice
        .get("message")
        .and_then(|m| m.get("content"))
        .or_else(|| choice.get("text"))
        .ok_or_else(|| {
            DuplexError::Protocol("backend response missing choices[0].message.content".into())
        })?;

    let raw = match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        other => other.to_string(),
    };
    Ok(raw)
}

/// Calls the configured OpenAI-compatible `Capability provider` asynchronously inside
/// `tokio::task::spawn_blocking` to merge evicted near-window turns into a bounded
/// `Session summary` (`<= 180` chars / `<= 200` tokens). Never blocks the GPU or audio thread.
pub async fn call_session_summary_provider_with_harness(
    config: &BackendDelegationConfig,
    existing_summary: Option<&str>,
    evicted_entries: &[LiveHistoryEntry],
    harness: &ExecutionHarness,
) -> Result<String> {
    if config.base_url.trim().is_empty() || config.model.trim().is_empty() {
        return Err(DuplexError::Protocol(
            "session summary backend is not configured".into(),
        ));
    }
    if evicted_entries.is_empty() {
        return Err(DuplexError::Protocol(
            "session summary called with zero evicted entries".into(),
        ));
    }
    let url = config.chat_completions_url();
    let model = config.model.clone();
    let api_key = config.effective_api_key();
    let timeout = config
        .timeout
        .min(Duration::from_secs(DEFAULT_SESSION_SUMMARY_TIMEOUT_SECS));
    let messages =
        build_session_summary_messages_with_harness(existing_summary, evicted_entries, harness);
    // Omit `max_tokens` (matching `call_capability_provider`) so reasoning-capable providers such
    // as `group/never-stuck` do not exhaust a small token cap inside `reasoning_content` and emit
    // empty `content`; `truncate_session_summary` strictly enforces `<= 180` chars / `<= 200` tok.
    let body = json!({
        "model": model,
        "messages": messages,
        "stream": false,
    });

    let parsed = OutboundHttpClient::shared()
        .post_json(
            JsonPostRequest::new(url, body, timeout)
                .with_bearer_token(api_key)
                .with_socket_grace(Duration::from_secs(2)),
        )
        .await
        .map_err(|err| err.into_duplex_error("session summary"))?;

    let raw = extract_openai_message_raw(&parsed)?;
    let clean = truncate_session_summary(
        &raw,
        SESSION_SUMMARY_MAX_CHARS,
        SESSION_SUMMARY_MAX_TOKENS,
        None,
    );
    if clean.is_empty() {
        return Err(DuplexError::Protocol(
            "session summary provider returned empty content".into(),
        ));
    }
    Ok(clean)
}

struct SummaryCoordinatorInner {
    in_flight: bool,
    active_ws_epoch: u64,
    active_summary_epoch: u64,
    abort_handle: Option<tokio::task::AbortHandle>,
    cooldown_until: Option<Instant>,
}

/// Single-flight asynchronous coordinator for rolling `Session summary` updates (`ADR-0022`).
///
/// Guarantees:
/// - At most 1 in-flight summarization task per session;
/// - Bound to `(ws_epoch, summary_epoch)`: reset or connection preemption immediately aborts any
///   in-flight task and silently discards stale completions;
/// - Fail-open degradation: unconfigured backend, HTTP errors, or timeouts silently preserve the
///   previous summary and enter a short cooldown without ever disrupting live audio.
pub struct SessionSummaryCoordinator {
    config: Option<BackendDelegationConfig>,
    harness: std::sync::RwLock<Arc<ExecutionHarness>>,
    failure_cooldown: Duration,
    inner: Arc<Mutex<SummaryCoordinatorInner>>,
}

impl Default for SessionSummaryCoordinator {
    fn default() -> Self {
        Self::disabled()
    }
}

impl SessionSummaryCoordinator {
    /// Creates a disabled coordinator (pure token-budget FIFO with zero background HTTP calls).
    pub fn disabled() -> Self {
        Self::new(None)
    }

    /// Creates a coordinator backed by `config` (treated as disabled when `base_url` or `model` is empty).
    pub fn new(config: Option<BackendDelegationConfig>) -> Self {
        Self::with_harness(config, ExecutionHarness::shared_default())
    }

    /// Creates a coordinator backed by `config` and an explicit immutable [`ExecutionHarness`].
    pub fn with_harness(
        config: Option<BackendDelegationConfig>,
        harness: Arc<ExecutionHarness>,
    ) -> Self {
        let effective =
            config.filter(|c| !c.base_url.trim().is_empty() && !c.model.trim().is_empty());
        Self {
            config: effective,
            harness: std::sync::RwLock::new(harness),
            failure_cooldown: Duration::from_secs(DEFAULT_SESSION_SUMMARY_FAILURE_COOLDOWN_SECS),
            inner: Arc::new(Mutex::new(SummaryCoordinatorInner {
                in_flight: false,
                active_ws_epoch: 0,
                active_summary_epoch: 0,
                abort_handle: None,
                cooldown_until: None,
            })),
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

    #[cfg(test)]
    pub fn with_failure_cooldown(mut self, cooldown: Duration) -> Self {
        self.failure_cooldown = cooldown;
        self
    }

    pub fn is_enabled(&self) -> bool {
        self.config.is_some()
    }

    pub fn is_in_flight(&self) -> bool {
        self.inner.lock().map(|g| g.in_flight).unwrap_or(false)
    }

    /// Aborts any in-flight summary task and binds the coordinator to a new `(ws_epoch, summary_epoch)`.
    pub fn reset_epoch(&self, ws_epoch: u64, summary_epoch: u64) {
        if let Ok(mut g) = self.inner.lock() {
            if let Some(handle) = g.abort_handle.take() {
                handle.abort();
            }
            g.in_flight = false;
            g.active_ws_epoch = ws_epoch;
            g.active_summary_epoch = summary_epoch;
            g.cooldown_until = None;
        }
    }

    /// Spawns at most one in-flight summarization task using a custom async `provider` closure
    /// (used directly by both production HTTP calls and fast deterministic unit tests).
    pub fn maybe_spawn_with<F, Fut, C, CFut>(
        &self,
        ws_epoch: u64,
        summary_epoch: u64,
        job: SessionSummaryJob,
        provider: F,
        on_complete: C,
    ) -> bool
    where
        F: FnOnce(SessionSummaryJob) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = Result<String>> + Send + 'static,
        C: FnOnce(u64, u64, Result<String>) -> CFut + Send + 'static,
        CFut: std::future::Future<Output = ()> + Send + 'static,
    {
        if !self.is_enabled() {
            return false;
        }
        let now = Instant::now();
        {
            let Ok(mut g) = self.inner.lock() else {
                return false;
            };
            if g.in_flight {
                return false;
            }
            if g.cooldown_until.is_some_and(|until| now < until) {
                return false;
            }
            g.in_flight = true;
            g.active_ws_epoch = ws_epoch;
            g.active_summary_epoch = summary_epoch;
        }

        let inner = Arc::clone(&self.inner);
        let failure_cooldown = self.failure_cooldown;
        let up_to_seq = job.up_to_seq;

        let handle = tokio::spawn(async move {
            let res = provider(job).await;
            let still_current = {
                if let Ok(mut g) = inner.lock() {
                    let current =
                        g.active_ws_epoch == ws_epoch && g.active_summary_epoch == summary_epoch;
                    if current {
                        g.in_flight = false;
                        g.abort_handle = None;
                        if res.is_err() {
                            g.cooldown_until = Some(Instant::now() + failure_cooldown);
                        } else {
                            g.cooldown_until = None;
                        }
                    }
                    current
                } else {
                    false
                }
            };
            if still_current {
                on_complete(summary_epoch, up_to_seq, res).await;
            }
        });

        if let Ok(mut g) = self.inner.lock() {
            if g.active_ws_epoch == ws_epoch
                && g.active_summary_epoch == summary_epoch
                && g.in_flight
            {
                g.abort_handle = Some(handle.abort_handle());
            } else {
                handle.abort();
                return false;
            }
        }
        true
    }

    /// Spawns a single-flight HTTP `Session summary` refresh against the configured Magpie
    /// `Capability provider` inside `tokio::task::spawn_blocking`.
    pub fn maybe_spawn_http<C, CFut>(
        &self,
        ws_epoch: u64,
        summary_epoch: u64,
        job: SessionSummaryJob,
        on_complete: C,
    ) -> bool
    where
        C: FnOnce(u64, u64, Result<String>) -> CFut + Send + 'static,
        CFut: std::future::Future<Output = ()> + Send + 'static,
    {
        let Some(cfg) = self.config.clone() else {
            return false;
        };
        let harness = self.harness();
        self.maybe_spawn_with(
            ws_epoch,
            summary_epoch,
            job,
            move |job| {
                let harness = Arc::clone(&harness);
                async move {
                    call_session_summary_provider_with_harness(
                        &cfg,
                        job.existing_summary.as_deref(),
                        &job.evicted_entries,
                        &harness,
                    )
                    .await
                }
            },
            on_complete,
        )
    }
}

/// Invokes the configured OpenAI-compatible `Capability provider` asynchronously using `ureq 2.12`
/// inside `tokio::task::spawn_blocking`, trimming the response to `<= 200` Unicode characters.
pub async fn call_capability_provider_with_harness(
    config: &BackendDelegationConfig,
    session_summary: Option<&str>,
    history_entries: &[LiveHistoryEntry],
    user_text: &str,
    goal: &str,
    harness: &ExecutionHarness,
) -> Result<String> {
    let url = config.chat_completions_url();
    let model = config.model.clone();
    let api_key = config.effective_api_key();
    let timeout = config.timeout;
    let messages = build_backend_chat_messages_with_harness(
        session_summary,
        history_entries,
        user_text,
        goal,
        harness,
    );
    let body = json!({
        "model": model,
        "messages": messages,
        "stream": false,
    });

    // Give ureq a small grace margin over the async timeout so `BackgroundTaskHub` and direct
    // callers classify deadline expiry deterministically as `TimedOut` while reaping the socket.
    let parsed = OutboundHttpClient::shared()
        .post_json(
            JsonPostRequest::new(url, body, timeout)
                .with_bearer_token(api_key)
                .with_socket_grace(Duration::from_secs(2)),
        )
        .await
        .map_err(|err| err.into_duplex_error("backend"))?;
    extract_openai_message_content(&parsed)
}

/// Extracts the primary delegation goal from standard argument keys (`goal`, `query`, `prompt`,
/// `task`), falling back to `fallback` when none are provided.
pub(crate) fn extract_delegation_goal(
    arguments: &BTreeMap<String, String>,
    fallback: &str,
) -> String {
    arguments
        .get("goal")
        .or_else(|| arguments.get("query"))
        .or_else(|| arguments.get("prompt"))
        .or_else(|| arguments.get("task"))
        .cloned()
        .unwrap_or_else(|| fallback.to_string())
}

/// Built-in `delegate_background` tool descriptor (`ReadOnly`, `Background`).
pub struct DelegateBackgroundTool {
    spec: ToolSpec,
}

impl Default for DelegateBackgroundTool {
    fn default() -> Self {
        Self::new()
    }
}

impl DelegateBackgroundTool {
    pub const NAME: &'static str = DELEGATE_BACKGROUND_TOOL_NAME;

    pub fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: Self::NAME.to_string(),
                description: concat!(
                    "将需要深度对比、调研或长文本分析的任务放到后台异步执行并在完成后汇报。",
                    "仅当用户明确要求放到后台或做好了再告诉我时调用；",
                    "普通问答、闲聊和简单算术（如一加一等于几）不要调用。"
                )
                .to_string(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "goal": {
                            "type": "string",
                            "description": "要放到后台异步执行的深度对比、调研或长任务目标"
                        }
                    },
                    "required": ["goal"]
                }),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Background,
            },
        }
    }
}

impl ToolExecutor for DelegateBackgroundTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn invoke<'a>(&'a self, arguments: BTreeMap<String, String>) -> ToolFuture<'a> {
        let goal = extract_delegation_goal(&arguments, "");
        Box::pin(async move { Ok(trim_tool_response(&format!("已提交后台委派任务：{goal}"))) })
    }
}

/// Built-in opt-in `delegate_acp` tool descriptor (`ReadOnly`, `Background`).
///
/// Registered in `ToolRegistry` ONLY when Tier 2B ACP is enabled (`--acp-command`), keeping zero
/// prompt/token overhead when ACP is disabled. Launching perception/planning is `ReadOnly`; every
/// real desktop/external mutation inside the ACP worker is gated via `session/request_permission`.
pub struct DelegateAcpTool {
    spec: ToolSpec,
}

impl Default for DelegateAcpTool {
    fn default() -> Self {
        Self::new()
    }
}

impl DelegateAcpTool {
    pub const NAME: &'static str = DELEGATE_ACP_TOOL_NAME;

    pub fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: Self::NAME.to_string(),
                description: concat!(
                    "Control macOS desktop or browser GUI: open, launch, switch to, or close apps ",
                    "(e.g. Music, Safari, Finder, Settings), inspect the current computer screen, ",
                    "click buttons, type text, scroll, or toggle settings."
                )
                .to_string(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "goal": {
                            "type": "string",
                            "description": "Concrete macOS desktop/browser app or screen GUI action to perform"
                        }
                    },
                    "required": ["goal"]
                }),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Background,
            },
        }
    }
}

impl ToolExecutor for DelegateAcpTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn invoke<'a>(&'a self, arguments: BTreeMap<String, String>) -> ToolFuture<'a> {
        let goal = extract_delegation_goal(&arguments, "");
        Box::pin(async move { Ok(trim_tool_response(&format!("已提交 ACP 后台任务：{goal}"))) })
    }
}

/// Built-in `cancel_background_task` tool descriptor (`ReadOnly`, `Foreground`, `< 1 ms`).
pub struct CancelBackgroundTaskTool {
    spec: ToolSpec,
}

impl Default for CancelBackgroundTaskTool {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelBackgroundTaskTool {
    pub const NAME: &'static str = CANCEL_BACKGROUND_TASK_TOOL_NAME;

    pub fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: Self::NAME.to_string(),
                description: concat!(
                    "取消正在运行的后台任务；仅当用户明确要求取消后台任务时调用，",
                    "不传 task_id 时默认取消最近启动的一个后台任务。"
                )
                .to_string(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "task_id": {
                            "type": "string",
                            "description": "可选，要取消的后台任务编号（如 bg-1）"
                        }
                    },
                    "required": []
                }),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            },
        }
    }
}

impl ToolExecutor for CancelBackgroundTaskTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn invoke<'a>(&'a self, arguments: BTreeMap<String, String>) -> ToolFuture<'a> {
        let task_id = arguments.get("task_id").cloned().unwrap_or_default();
        Box::pin(async move {
            if task_id.trim().is_empty() {
                Ok("已请求取消最近的后台任务。".to_string())
            } else {
                Ok(format!("已请求取消后台任务 {task_id}。"))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_codec::{read_http_head_async, write_json_response_async};
    use tokio::{
        io::{AsyncReadExt, BufReader as TokioBufReader},
        net::TcpListener as TokioTcpListener,
        sync::Notify,
    };

    #[test]
    fn backend_chat_messages_keep_only_last_5_text_turns_with_zero_audio_and_omit_empty_summary() {
        let mut entries = Vec::new();
        for i in 1..=8 {
            entries.push(LiveHistoryEntry::Qa {
                user_text: format!("用户第{i}轮"),
                assistant_text: format!("助手第{i}轮"),
            });
        }
        for empty_summary in [None, Some(""), Some("   \n\t ")] {
            let msgs = build_backend_chat_messages(
                empty_summary,
                &entries,
                "请帮我查资料",
                "对比 Rust 和 Go 的异步模型",
            );
            let serialized = serde_json::to_string(&msgs).unwrap();
            // Only turns 4..=8 kept (5 turns), turns 1..=3 excluded.
            assert!(!serialized.contains("用户第1轮"));
            assert!(!serialized.contains("用户第3轮"));
            assert!(serialized.contains("用户第4轮"));
            assert!(serialized.contains("用户第8轮"));
            assert!(serialized.contains("对比 Rust 和 Go 的异步模型"));
            assert!(!serialized.contains("会话上下文摘要"));
            // Zero audio fields anywhere in payload.
            assert!(!serialized.contains("audio"));
            assert!(!serialized.contains("pcm"));
            // 1 system + 5*2 history + 1 final user = 12 messages (no summary slot when empty).
            assert_eq!(msgs.len(), 12);
        }
    }

    #[test]
    fn backend_chat_messages_and_shared_builder_place_non_empty_session_summary_before_near_window()
    {
        let entries = vec![
            LiveHistoryEntry::Qa {
                user_text: "我们之前定下用 Rust".into(),
                assistant_text: "好的，已记住采用 Rust。".into(),
            },
            LiveHistoryEntry::Qa {
                user_text: "还要支持 macOS Metal".into(),
                assistant_text: "明白，优先适配 Apple Silicon Metal。".into(),
            },
        ];
        let summary = "用户在构建全双工语音助手，偏好 Rust 与本地 Metal 推理。";

        let backend_msgs = build_backend_chat_messages(
            Some(summary),
            &entries,
            "帮我对比并发模型",
            "对比 Rust tokio 与 Go goroutine",
        );
        // 1 main system + 1 summary system + 2*2 near-window + 1 current user = 7 messages.
        assert_eq!(backend_msgs.len(), 7);
        assert_eq!(backend_msgs[0]["role"], "system");
        assert_eq!(backend_msgs[1]["role"], "system");
        let summary_content = backend_msgs[1]["content"].as_str().unwrap();
        assert!(summary_content.contains("会话上下文摘要"));
        assert!(summary_content.contains(summary));
        // Near-window history strictly follows Session summary.
        assert_eq!(backend_msgs[2]["role"], "user");
        assert_eq!(backend_msgs[2]["content"], "我们之前定下用 Rust");
        assert_eq!(backend_msgs[6]["role"], "user");
        assert!(
            backend_msgs[6]["content"]
                .as_str()
                .unwrap()
                .contains("对比 Rust tokio 与 Go goroutine")
        );

        // Shared conversation builder directly serves foreground Model escalation with custom prompt.
        let esc_msgs = build_conversation_chat_messages(
            "你是简洁中文语音助手。",
            Some(summary),
            &entries,
            4,
            "为什么短期记忆不能直接用 KV 截断？",
        );
        assert_eq!(esc_msgs.len(), 7);
        assert_eq!(esc_msgs[0]["content"], "你是简洁中文语音助手。");
        assert!(esc_msgs[1]["content"].as_str().unwrap().contains(summary));
        assert_eq!(esc_msgs[2]["content"], "我们之前定下用 Rust");
        assert_eq!(esc_msgs[6]["content"], "为什么短期记忆不能直接用 KV 截断？");
    }

    #[tokio::test]
    async fn session_summary_coordinator_enforces_single_flight_epoch_fencing_and_graceful_degradation()
     {
        let make_job = |seq: u64| SessionSummaryJob {
            existing_summary: None,
            evicted_entries: vec![
                LiveHistoryEntry::Qa {
                    user_text: "我下周去东京".into(),
                    assistant_text: "好的，注意天气。".into(),
                },
                LiveHistoryEntry::Qa {
                    user_text: "推荐一家酒店".into(),
                    assistant_text: "可以考虑新宿附近。".into(),
                },
            ],
            up_to_seq: seq,
            pending_tokens: 140,
        };

        // 1. Disabled / empty backend degrades cleanly to no-op.
        let disabled = SessionSummaryCoordinator::disabled();
        assert!(!disabled.is_enabled());
        assert!(!disabled.maybe_spawn_with(
            1,
            0,
            make_job(2),
            |_job| async { Ok("ignored".to_string()) },
            |_e, _s, _r| async {},
        ));

        let empty_cfg = SessionSummaryCoordinator::new(Some(BackendDelegationConfig {
            base_url: "   ".into(),
            ..BackendDelegationConfig::default()
        }));
        assert!(!empty_cfg.is_enabled());

        // 2. Single-flight + reset epoch fencing: second spawn while in-flight is rejected, and
        // reset_epoch drops the stale completion without invoking on_complete.
        let coord = SessionSummaryCoordinator::new(Some(BackendDelegationConfig::default()))
            .with_failure_cooldown(Duration::from_millis(50));
        let applied = Arc::new(Mutex::new(Vec::<(u64, u64, String)>::new()));
        let gate = Arc::new(Notify::new());

        let gate_task = Arc::clone(&gate);
        let applied_cb = Arc::clone(&applied);
        assert!(coord.maybe_spawn_with(
            1,
            0,
            make_job(2),
            move |_job| async move {
                gate_task.notified().await;
                Ok("过期摘要".to_string())
            },
            move |epoch, seq, res| {
                let applied_cb = Arc::clone(&applied_cb);
                async move {
                    if let Ok(s) = res {
                        applied_cb.lock().unwrap().push((epoch, seq, s));
                    }
                }
            },
        ));
        assert!(coord.is_in_flight());
        // Concurrent second spawn must be rejected (single-flight).
        assert!(!coord.maybe_spawn_with(
            1,
            0,
            make_job(3),
            |_job| async { Ok("second".to_string()) },
            |_e, _s, _r| async {},
        ));
        // Reset session before task 1 finishes -> aborts & fences stale result!
        coord.reset_epoch(1, 1);
        gate.notify_waiters();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!coord.is_in_flight());
        assert!(
            applied.lock().unwrap().is_empty(),
            "stale pre-reset summary must be silently dropped"
        );

        // 3. Failure sets cooldown and does not panic; after cooldown, live mock HTTP succeeds
        // and enforces <= 180 chars / <= 200 tokens truncation!
        let (err_tx, err_rx) = tokio::sync::oneshot::channel();
        assert!(coord.maybe_spawn_with(
            1,
            1,
            make_job(4),
            |_job| async { Err(DuplexError::Protocol("simulated backend down".into())) },
            move |_e, _s, res| async move {
                let _ = err_tx.send(res.is_err());
            },
        ));
        assert!(err_rx.await.unwrap());
        // Immediately during cooldown -> skipped gracefully.
        assert!(!coord.maybe_spawn_with(
            1,
            1,
            make_job(4),
            |_job| async { Ok("blocked by cooldown".to_string()) },
            |_e, _s, _r| async {},
        ));
        tokio::time::sleep(Duration::from_millis(65)).await;

        // Spawn local mock OpenAI HTTP server returning an oversized summary (>220 chars)
        // alongside `reasoning_content`, and verify `max_tokens` is omitted from the request.
        assert_eq!(DEFAULT_SESSION_SUMMARY_TIMEOUT_SECS, 30);
        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (req_tx, req_rx) = tokio::sync::oneshot::channel::<Value>();
        let server_task = tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                let (read_half, mut write_half) = stream.into_split();
                let mut reader = TokioBufReader::new(read_half);
                if let Ok(Some(head)) = read_http_head_async(&mut reader, 16 * 1024).await {
                    let content_len: usize = head
                        .headers
                        .get("content-length")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    let mut body = vec![0u8; content_len];
                    if content_len > 0 {
                        let _ = reader.read_exact(&mut body).await;
                    }
                    if let Ok(parsed_req) = serde_json::from_slice::<Value>(&body) {
                        let _ = req_tx.send(parsed_req);
                    }
                    let resp = json!({
                        "choices": [{
                            "message": {
                                "reasoning_content": "先梳理用户诉求与已确认住宿偏好，再压缩成不超过150字的中文记忆。",
                                "content": format!("用户下周去东京出差，偏好新宿附近酒店。{}", "补充背景信息。".repeat(30))
                            }
                        }]
                    });
                    let _ = write_json_response_async(&mut write_half, 200, "OK", &resp).await;
                }
            }
        });
        let http_coord = SessionSummaryCoordinator::new(Some(BackendDelegationConfig {
            base_url: format!("http://{addr}/v1"),
            model: "group/never-stuck".into(),
            api_key: None,
            timeout: Duration::from_secs(5),
            max_concurrent: 2,
        }));
        let (ok_tx, ok_rx) = tokio::sync::oneshot::channel();
        assert!(http_coord.maybe_spawn_http(
            2,
            0,
            make_job(5),
            move |epoch, up_to_seq, res| async move {
                let _ = ok_tx.send((epoch, up_to_seq, res));
            },
        ));
        let (epoch, up_to_seq, summary_res) = tokio::time::timeout(Duration::from_secs(3), ok_rx)
            .await
            .unwrap()
            .unwrap();
        let captured_req = tokio::time::timeout(Duration::from_secs(3), req_rx)
            .await
            .unwrap()
            .unwrap();
        assert!(
            captured_req.get("max_tokens").is_none(),
            "session summary request must omit max_tokens for reasoning backends: {captured_req}"
        );
        assert_eq!(captured_req["stream"], json!(false));
        assert_eq!(captured_req["model"], json!("group/never-stuck"));
        assert_eq!(epoch, 0);
        assert_eq!(up_to_seq, 5);
        let summary = summary_res.expect("mock HTTP summary must succeed");
        assert!(summary.contains("东京"));
        assert!(summary.chars().count() <= SESSION_SUMMARY_MAX_CHARS);
        assert!(crate::live_history::estimate_text_tokens(&summary) <= SESSION_SUMMARY_MAX_TOKENS);
        server_task.abort();
    }
}
