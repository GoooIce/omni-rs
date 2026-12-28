//! Cross-turn `Backend delegation` scheduler (`BackgroundTaskHub`), OpenAI-compatible
//! `Capability provider` HTTP client (reusing workspace-locked `ureq 2.12` on `spawn_blocking`),
//! built-in `delegate_background` / `cancel_background_task` primitives, and the
//! `Pending announcement` FIFO queue (ADR-0021 Wave 3).
//!
//! Design invariants:
//! - Background tasks are keyed by independent `task_id` (`bg-1`, `bg-2`, ...) and are
//!   completely isolated from the foreground `turn_epoch` fence: ordinary chat turns and
//!   `YIELD_BARGE_IN` interruptions never cancel in-flight background tasks.
//! - Concurrency is strictly capped at `MAX_CONCURRENT_BACKGROUND_TASKS (2)` per session.
//! - Backend LLM delegation transmits ONLY the most recent `<= 5` pure-text history entries +
//!   current turn text + delegation goal (zero raw audio / binary blobs).
//! - Unreachable backends, non-2xx HTTP statuses, and timeouts gracefully emit typed
//!   `BackgroundTaskEvent(Failed | TimedOut)` notifications and enqueue a polite spoken summary
//!   without ever crashing or blocking the 160 ms full-duplex loop.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc as tokio_mpsc};

use crate::{
    error::{DuplexError, Result},
    live_mic::{
        LiveHistoryEntry, SESSION_SUMMARY_MAX_CHARS, SESSION_SUMMARY_MAX_TOKENS, SessionSummaryJob,
        truncate_session_summary,
    },
    p1a_protocol::{AsyncTaskStatus, P1aServerMessage, ToolExecMode, ToolSideEffect},
    p1a_server::P1aServerPush,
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

/// Built-in foreground cancellation tool name.
pub const CANCEL_BACKGROUND_TASK_TOOL_NAME: &str = "cancel_background_task";

const MAX_PENDING_ANNOUNCEMENTS: usize = 16;

const BACKEND_DELEGATION_SYSTEM_PROMPT: &str = "你是全双工语音助手的后台研究与推理能力提供者。\
请基于提供的纯文本对话历史和委派目标，直接给出准确、自然、适合中文语音播报的简明结论。\
严格控制在 200 字以内，不要使用 Markdown 标题、代码块或多余客套。";

const SESSION_SUMMARY_SYSTEM_PROMPT: &str = "你是全双工中文语音对话的上下文摘要压缩器。\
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
    /// Resolves the Bearer API key from explicit config first, falling back to standard env vars.
    pub fn effective_api_key(&self) -> Option<String> {
        if let Some(ref key) = self.api_key
            && !key.trim().is_empty()
        {
            return Some(key.trim().to_string());
        }
        for var in ["LFM3_BACKEND_API_KEY", "MAGPIE_API_KEY", "OPENAI_API_KEY"] {
            if let Ok(val) = std::env::var(var)
                && !val.trim().is_empty()
            {
                return Some(val.trim().to_string());
            }
        }
        None
    }

    pub fn chat_completions_url(&self) -> String {
        let base = self.base_url.trim().trim_end_matches('/');
        if base.ends_with("/chat/completions") {
            base.to_string()
        } else {
            format!("{base}/chat/completions")
        }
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

/// Thread-safe FIFO queue of [`PendingAnnouncement`] items shared between [`BackgroundTaskHub`],
/// `LiveP1aSession` / `P1aCoreStepper`, and `serve-p1a`'s `tokio::select!` idle timer.
#[derive(Clone, Default)]
pub struct PendingAnnouncementQueue {
    inner: Arc<Mutex<VecDeque<PendingAnnouncement>>>,
    notify: Arc<Notify>,
}

impl PendingAnnouncementQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn enqueue(&self, item: PendingAnnouncement) {
        if let Ok(mut guard) = self.inner.lock() {
            if guard.len() >= MAX_PENDING_ANNOUNCEMENTS {
                guard.pop_front();
            }
            guard.push_back(item);
        }
        self.notify.notify_waiters();
    }

    pub fn pop_front(&self) -> Option<PendingAnnouncement> {
        self.inner.lock().ok().and_then(|mut g| g.pop_front())
    }

    pub fn requeue_front(&self, item: PendingAnnouncement) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.push_front(item);
        }
        self.notify.notify_waiters();
    }

    pub fn remove_task(&self, task_id: &str) -> bool {
        let Ok(mut guard) = self.inner.lock() else {
            return false;
        };
        let before = guard.len();
        guard.retain(|item| item.task_id != task_id);
        guard.len() != before
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.clear();
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn notify_handle(&self) -> Arc<Notify> {
        Arc::clone(&self.notify)
    }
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
pub fn build_backend_chat_messages(
    session_summary: Option<&str>,
    history_entries: &[LiveHistoryEntry],
    user_text: &str,
    goal: &str,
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
    build_conversation_chat_messages(
        BACKEND_DELEGATION_SYSTEM_PROMPT,
        session_summary,
        history_entries,
        MAX_BACKEND_HISTORY_TURNS,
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
pub fn build_session_summary_messages(
    existing_summary: Option<&str>,
    evicted_entries: &[LiveHistoryEntry],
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
            "content": SESSION_SUMMARY_SYSTEM_PROMPT,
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
pub async fn call_session_summary_provider(
    config: &BackendDelegationConfig,
    existing_summary: Option<&str>,
    evicted_entries: &[LiveHistoryEntry],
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
    let messages = build_session_summary_messages(existing_summary, evicted_entries);
    // Omit `max_tokens` (matching `call_capability_provider`) so reasoning-capable providers such
    // as `group/never-stuck` do not exhaust a small token cap inside `reasoning_content` and emit
    // empty `content`; `truncate_session_summary` strictly enforces `<= 180` chars / `<= 200` tok.
    let body = json!({
        "model": model,
        "messages": messages,
        "stream": false,
    });

    let fut = tokio::task::spawn_blocking(move || -> Result<String> {
        let agent = ureq::AgentBuilder::new()
            .timeout(timeout.saturating_add(Duration::from_secs(2)))
            .build();
        let mut req = agent.post(&url).set("Content-Type", "application/json");
        if let Some(ref key) = api_key {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        let resp = match req.send_json(body) {
            Ok(r) => r,
            Err(ureq::Error::Status(code, r)) => {
                let err_body = r.into_string().unwrap_or_default();
                return Err(DuplexError::Protocol(format!(
                    "session summary HTTP {code}: {}",
                    trim_tool_response(&err_body)
                )));
            }
            Err(ureq::Error::Transport(t)) => {
                return Err(DuplexError::Protocol(format!(
                    "session summary transport error: {t}"
                )));
            }
        };
        let text = resp
            .into_string()
            .map_err(|e| DuplexError::Protocol(format!("session summary read body failed: {e}")))?;
        let parsed: Value = serde_json::from_str(&text)
            .map_err(|e| DuplexError::Protocol(format!("session summary invalid JSON: {e}")))?;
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
    });

    match tokio::time::timeout(timeout, fut).await {
        Ok(Ok(res)) => res,
        Ok(Err(join_err)) => Err(DuplexError::Protocol(format!(
            "session summary worker join error: {join_err}"
        ))),
        Err(_) => Err(DuplexError::Protocol(format!(
            "session summary timed out after {}ms",
            timeout.as_millis()
        ))),
    }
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
        let effective =
            config.filter(|c| !c.base_url.trim().is_empty() && !c.model.trim().is_empty());
        Self {
            config: effective,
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
        self.maybe_spawn_with(
            ws_epoch,
            summary_epoch,
            job,
            move |job| async move {
                call_session_summary_provider(
                    &cfg,
                    job.existing_summary.as_deref(),
                    &job.evicted_entries,
                )
                .await
            },
            on_complete,
        )
    }
}

/// Invokes the configured OpenAI-compatible `Capability provider` asynchronously using `ureq 2.12`
/// inside `tokio::task::spawn_blocking`, trimming the response to `<= 200` Unicode characters.
pub async fn call_capability_provider(
    config: &BackendDelegationConfig,
    session_summary: Option<&str>,
    history_entries: &[LiveHistoryEntry],
    user_text: &str,
    goal: &str,
) -> Result<String> {
    let url = config.chat_completions_url();
    let model = config.model.clone();
    let api_key = config.effective_api_key();
    let timeout = config.timeout;
    let messages = build_backend_chat_messages(session_summary, history_entries, user_text, goal);
    let body = json!({
        "model": model,
        "messages": messages,
        "stream": false,
    });

    tokio::task::spawn_blocking(move || -> Result<String> {
        // Give ureq a small grace margin over the outer `tokio::time::timeout` so `BackgroundTaskHub`
        // classifies deadline expiry deterministically as `TimedOut` while still reaping the socket.
        let agent = ureq::AgentBuilder::new()
            .timeout(timeout.saturating_add(Duration::from_secs(2)))
            .build();
        let mut req = agent.post(&url).set("Content-Type", "application/json");
        if let Some(ref key) = api_key {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        let resp = match req.send_json(body) {
            Ok(r) => r,
            Err(ureq::Error::Status(code, r)) => {
                let err_body = r.into_string().unwrap_or_default();
                return Err(DuplexError::Protocol(format!(
                    "backend HTTP {code}: {}",
                    trim_tool_response(&err_body)
                )));
            }
            Err(ureq::Error::Transport(t)) => {
                return Err(DuplexError::Protocol(format!(
                    "backend transport error: {t}"
                )));
            }
        };
        let text = resp
            .into_string()
            .map_err(|e| DuplexError::Protocol(format!("backend read body failed: {e}")))?;
        let parsed: Value = serde_json::from_str(&text)
            .map_err(|e| DuplexError::Protocol(format!("backend invalid JSON: {e}")))?;
        extract_openai_message_content(&parsed)
    })
    .await
    .map_err(|e| DuplexError::Protocol(format!("backend worker join error: {e}")))?
}

struct RunningBackgroundTask {
    task_id: String,
    tool_name: String,
    started_at: Instant,
    abort_handle: tokio::task::AbortHandle,
}

/// Independent cross-turn background task scheduler managing both built-in `delegate_background`
/// LLM delegations and slow MCP tools configured with `mode: "background"`.
pub struct BackgroundTaskHub {
    config: BackendDelegationConfig,
    next_seq: AtomicU64,
    running: Arc<Mutex<Vec<RunningBackgroundTask>>>,
    announcements: PendingAnnouncementQueue,
}

impl Default for BackgroundTaskHub {
    fn default() -> Self {
        Self::new(BackendDelegationConfig::default())
    }
}

impl BackgroundTaskHub {
    pub fn new(config: BackendDelegationConfig) -> Self {
        Self::with_queue(config, PendingAnnouncementQueue::new())
    }

    pub fn with_queue(
        config: BackendDelegationConfig,
        announcements: PendingAnnouncementQueue,
    ) -> Self {
        Self {
            config,
            next_seq: AtomicU64::new(0),
            running: Arc::new(Mutex::new(Vec::new())),
            announcements,
        }
    }

    pub fn config(&self) -> &BackendDelegationConfig {
        &self.config
    }

    pub fn announcements(&self) -> &PendingAnnouncementQueue {
        &self.announcements
    }

    pub fn running_count(&self) -> usize {
        self.running.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn running_task_ids(&self) -> Vec<String> {
        self.running
            .lock()
            .map(|g| g.iter().map(|t| t.task_id.clone()).collect())
            .unwrap_or_default()
    }

    pub fn pending_announcement_count(&self) -> usize {
        self.announcements.len()
    }

    /// Submits a `delegate_background` task to the configured OpenAI-compatible
    /// `Capability provider`. Returns `Ok((task_id, immediate_spoken_ack))` on acceptance, or
    /// `Err(polite_cap_message)` when the per-session concurrency cap (`2`) is already reached.
    pub fn submit_delegation(
        &self,
        goal: String,
        user_text: String,
        session_summary: Option<String>,
        history_entries: Vec<LiveHistoryEntry>,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) -> std::result::Result<(String, String), String> {
        let cfg = self.config.clone();
        let goal_summary = trim_tool_response(if goal.trim().is_empty() {
            &user_text
        } else {
            &goal
        });
        self.submit_future(
            DELEGATE_BACKGROUND_TOOL_NAME.to_string(),
            goal_summary,
            push_tx,
            async move {
                call_capability_provider(
                    &cfg,
                    session_summary.as_deref(),
                    &history_entries,
                    &user_text,
                    &goal,
                )
                .await
            },
        )
    }

    /// Submits a slow MCP tool configured with `mode: "background"` onto the same scheduler,
    /// concurrency cap, timeout, cancellation handle, and `Pending announcement` queue.
    pub fn submit_background_tool(
        &self,
        tool: Arc<dyn ToolExecutor>,
        arguments: BTreeMap<String, String>,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) -> std::result::Result<(String, String), String> {
        let tool_name = tool.spec().name.clone();
        let arg_summary = if arguments.is_empty() {
            format!("{tool_name}()")
        } else {
            let pairs: Vec<String> = arguments.iter().map(|(k, v)| format!("{k}={v}")).collect();
            trim_tool_response(&format!("{tool_name}({})", pairs.join(", ")))
        };
        self.submit_future(tool_name, arg_summary, push_tx, async move {
            let raw = tool.invoke(arguments).await?;
            Ok(trim_tool_response(&raw))
        })
    }

    fn submit_future<Fut>(
        &self,
        tool_name: String,
        initial_summary: String,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
        fut: Fut,
    ) -> std::result::Result<(String, String), String>
    where
        Fut: std::future::Future<Output = Result<String>> + Send + 'static,
    {
        let cap = self.config.max_concurrent.max(1);
        let mut guard = self
            .running
            .lock()
            .map_err(|_| "后台任务调度器暂时不可用，请稍后再试。".to_string())?;
        if guard.len() >= cap {
            return Err(format!(
                "当前已有 {cap} 个后台任务正在运行，请稍候或先取消一个再提交。"
            ));
        }

        let seq = self.next_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let task_id = format!("bg-{seq}");
        let started_at = Instant::now();
        let timeout = self.config.timeout;

        let _ = push_tx.send(P1aServerPush::Message(
            P1aServerMessage::BackgroundTaskEvent {
                task_id: task_id.clone(),
                tool_name: Some(tool_name.clone()),
                status: AsyncTaskStatus::Running,
                elapsed_ms: Some(0),
                summary: Some(initial_summary),
                error: None,
                queued_for_announcement: false,
            },
        ));

        let running_ref = Arc::clone(&self.running);
        let announcements = self.announcements.clone();
        let task_id_bg = task_id.clone();
        let tool_name_bg = tool_name.clone();

        let join_handle = tokio::spawn(async move {
            let outcome = tokio::time::timeout(timeout, fut).await;
            let elapsed_ms = started_at.elapsed().as_millis() as u64;

            // Remove from running table before publishing completion.
            if let Ok(mut g) = running_ref.lock() {
                g.retain(|t| t.task_id != task_id_bg);
            }

            let (status, summary, error_opt) = match outcome {
                Ok(Ok(text)) => {
                    let clean = trim_tool_response(&text);
                    (AsyncTaskStatus::Completed, clean, None)
                }
                Ok(Err(err)) => {
                    let err_msg = trim_tool_response(&err.to_string());
                    let is_timeout = err_msg.to_ascii_lowercase().contains("timed out");
                    if is_timeout {
                        let polite = format!(
                            "后台任务 {task_id_bg} 已超时（超过 {} 秒），未能按时完成。",
                            timeout.as_secs()
                        );
                        (
                            AsyncTaskStatus::TimedOut,
                            trim_tool_response(&polite),
                            Some("background_task_timeout".to_string()),
                        )
                    } else {
                        let polite = trim_tool_response(&format!(
                            "后台任务 {task_id_bg} 执行失败，原因：{err_msg}"
                        ));
                        (AsyncTaskStatus::Failed, polite, Some(err_msg))
                    }
                }
                Err(_) => {
                    let polite = format!(
                        "后台任务 {task_id_bg} 已超时（超过 {} 秒），未能按时完成。",
                        timeout.as_secs()
                    );
                    (
                        AsyncTaskStatus::TimedOut,
                        trim_tool_response(&polite),
                        Some("background_task_timeout".to_string()),
                    )
                }
            };

            announcements.enqueue(PendingAnnouncement {
                task_id: task_id_bg.clone(),
                tool_name: Some(tool_name_bg.clone()),
                summary: summary.clone(),
                status,
                elapsed_ms,
            });

            let _ = push_tx.send(P1aServerPush::Message(
                P1aServerMessage::BackgroundTaskEvent {
                    task_id: task_id_bg,
                    tool_name: Some(tool_name_bg),
                    status,
                    elapsed_ms: Some(elapsed_ms),
                    summary: Some(summary),
                    error: error_opt,
                    queued_for_announcement: true,
                },
            ));
        });

        guard.push(RunningBackgroundTask {
            task_id: task_id.clone(),
            tool_name,
            started_at,
            abort_handle: join_handle.abort_handle(),
        });

        let ack = format!("已提交后台任务 {task_id}，完成后会自动告诉你。");
        Ok((task_id, ack))
    }

    /// Cancels a running background task immediately via `AbortHandle::abort()`.
    /// When `task_id` is `None` or blank, cancels the most recently started running task.
    /// Shared entry point for both spoken `cancel_background_task` and UI `CancelTask`.
    pub fn cancel_task(
        &self,
        task_id: Option<&str>,
        push_tx: Option<&tokio_mpsc::UnboundedSender<P1aServerPush>>,
    ) -> Option<P1aServerMessage> {
        let target = task_id.map(str::trim).filter(|s| !s.is_empty());
        let removed = {
            let mut guard = self.running.lock().ok()?;
            match target {
                Some(id) => {
                    let pos = guard.iter().position(|t| t.task_id == id)?;
                    Some(guard.remove(pos))
                }
                None => guard.pop(),
            }
        };

        let task = removed?;
        task.abort_handle.abort();
        let _ = self.announcements.remove_task(&task.task_id);
        let elapsed_ms = task.started_at.elapsed().as_millis() as u64;
        let event = P1aServerMessage::BackgroundTaskEvent {
            task_id: task.task_id,
            tool_name: Some(task.tool_name),
            status: AsyncTaskStatus::Cancelled,
            elapsed_ms: Some(elapsed_ms),
            summary: Some("已取消后台任务".into()),
            error: None,
            queued_for_announcement: false,
        };
        if let Some(tx) = push_tx {
            let _ = tx.send(P1aServerPush::Message(event.clone()));
        }
        Some(event)
    }

    /// Cancels all running background tasks, clears queued announcements, and resets the
    /// per-session task sequence counter (used on full session `reset` or disconnect; never
    /// called on ordinary `turn_epoch` barge-in).
    pub fn cancel_all(&self) {
        if let Ok(mut guard) = self.running.lock() {
            for task in guard.drain(..) {
                task.abort_handle.abort();
            }
        }
        self.announcements.clear();
        self.next_seq.store(0, Ordering::Release);
    }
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
        let goal = arguments
            .get("goal")
            .or_else(|| arguments.get("query"))
            .or_else(|| arguments.get("prompt"))
            .cloned()
            .unwrap_or_default();
        Box::pin(async move { Ok(trim_tool_response(&format!("已提交后台委派任务：{goal}"))) })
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
    use crate::{
        http_codec::{read_http_head_async, write_json_response_async},
        tool_runtime::{AsyncToolExecutor, MAX_TOOL_RESPONSE_CHARS},
    };
    use tokio::{
        io::{AsyncReadExt, BufReader as TokioBufReader},
        net::TcpListener as TokioTcpListener,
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
    async fn real_local_openai_capability_provider_loopback_enforces_5_turn_text_cap_concurrency_2_timeout_and_cancel()
     {
        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_clone = Arc::clone(&captured_bodies);

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let captured = Arc::clone(&captured_clone);
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = TokioBufReader::new(read_half);
                    let Ok(Some(head)) = read_http_head_async(&mut reader, 16 * 1024).await else {
                        return;
                    };
                    let content_len: usize = head
                        .headers
                        .get("content-length")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    let mut body = vec![0u8; content_len];
                    if content_len > 0 && reader.read_exact(&mut body).await.is_err() {
                        return;
                    }
                    let Ok(req) = serde_json::from_slice::<Value>(&body) else {
                        return;
                    };
                    if let Ok(mut g) = captured.lock() {
                        g.push(req.clone());
                    }
                    let last_prompt = req["messages"]
                        .as_array()
                        .and_then(|a| a.last())
                        .and_then(|m| m["content"].as_str())
                        .unwrap_or("");
                    if last_prompt.contains("SLOW_TASK") {
                        tokio::time::sleep(Duration::from_millis(600)).await;
                    } else if last_prompt.contains("TIMEOUT_TASK") {
                        tokio::time::sleep(Duration::from_secs(3)).await;
                    } else {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                    }
                    let long_answer =
                        format!("后端结论：{} {}", last_prompt, "细节补充".repeat(80));
                    let resp = json!({
                        "id": "chatcmpl-wave3",
                        "object": "chat.completion",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": long_answer },
                            "finish_reason": "stop"
                        }]
                    });
                    let _ = write_json_response_async(&mut write_half, 200, "OK", &resp).await;
                });
            }
        });

        let hub = BackgroundTaskHub::new(BackendDelegationConfig {
            base_url: format!("http://{addr}/v1"),
            model: "group/never-stuck".into(),
            api_key: Some("test-key".into()),
            timeout: Duration::from_millis(350),
            max_concurrent: 2,
        });

        let (push_tx, mut push_rx) = tokio_mpsc::unbounded_channel();

        // 1. Fast delegation with 7-turn history -> verifies <= 5 turns sent, <= 200 char trim,
        //    Running -> Completed(queued_for_announcement=true) events, and announcement queued.
        let history: Vec<LiveHistoryEntry> = (1..=7)
            .map(|i| LiveHistoryEntry::Qa {
                user_text: format!("问{i}"),
                assistant_text: format!("答{i}"),
            })
            .collect();
        let (id1, ack1) = hub
            .submit_delegation(
                "总结本周计划".into(),
                "帮我总结一下".into(),
                Some("早期讨论过 Q4 路线图。".into()),
                history.clone(),
                push_tx.clone(),
            )
            .expect("submit task 1");
        assert_eq!(id1, "bg-1");
        assert!(ack1.contains("bg-1"));

        let ev_run = tokio::time::timeout(Duration::from_secs(2), push_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            ev_run,
            P1aServerPush::Message(P1aServerMessage::BackgroundTaskEvent {
                ref task_id,
                status: AsyncTaskStatus::Running,
                queued_for_announcement: false,
                ..
            }) if task_id == "bg-1"
        ));

        let ev_done = tokio::time::timeout(Duration::from_secs(2), push_rx.recv())
            .await
            .unwrap()
            .unwrap();
        match ev_done {
            P1aServerPush::Message(P1aServerMessage::BackgroundTaskEvent {
                task_id,
                status,
                summary,
                queued_for_announcement,
                ..
            }) => {
                assert_eq!(task_id, "bg-1");
                assert_eq!(status, AsyncTaskStatus::Completed);
                assert!(queued_for_announcement);
                let s = summary.unwrap();
                assert!(s.starts_with("后端结论："));
                assert_eq!(s.chars().count(), MAX_TOOL_RESPONSE_CHARS);
            }
            other => panic!("expected Completed BackgroundTaskEvent, got {other:?}"),
        }
        assert_eq!(hub.pending_announcement_count(), 1);
        let ann = hub.announcements().pop_front().unwrap();
        assert_eq!(ann.task_id, "bg-1");

        // Verify captured OpenAI request only sent last 5 turns (问3..=问7) and zero audio.
        {
            let guard = captured_bodies.lock().unwrap();
            let req0 = &guard[0];
            assert_eq!(req0["model"], "group/never-stuck");
            let wire = serde_json::to_string(req0).unwrap();
            assert!(!wire.contains("问1"));
            assert!(!wire.contains("问2"));
            assert!(wire.contains("问3"));
            assert!(wire.contains("问7"));
            assert!(wire.contains("早期讨论过 Q4 路线图"));
            assert!(!wire.contains("audio"));
        }

        // 2. Concurrency cap = 2 rejects 3rd task politely, and cancel_task(None) aborts most recent.
        let (id2, _) = hub
            .submit_delegation(
                "SLOW_TASK_A".into(),
                String::new(),
                None,
                vec![],
                push_tx.clone(),
            )
            .expect("submit slow task 2");
        let (id3, _) = hub
            .submit_delegation(
                "SLOW_TASK_B".into(),
                String::new(),
                None,
                vec![],
                push_tx.clone(),
            )
            .expect("submit slow task 3");
        assert_eq!(hub.running_count(), 2);
        let cap_err = hub
            .submit_delegation("THIRD".into(), String::new(), None, vec![], push_tx.clone())
            .unwrap_err();
        assert!(cap_err.contains("2 个后台任务"));

        // Cancel default (most recent -> id3) then specific id2.
        let c_recent = hub
            .cancel_task(None, Some(&push_tx))
            .expect("cancel recent");
        assert!(matches!(
            c_recent,
            P1aServerMessage::BackgroundTaskEvent {
                ref task_id,
                status: AsyncTaskStatus::Cancelled,
                ..
            } if task_id == &id3
        ));
        let c_specific = hub
            .cancel_task(Some(&id2), Some(&push_tx))
            .expect("cancel specific");
        assert!(matches!(
            c_specific,
            P1aServerMessage::BackgroundTaskEvent {
                ref task_id,
                status: AsyncTaskStatus::Cancelled,
                ..
            } if task_id == &id2
        ));
        assert_eq!(hub.running_count(), 0);
        while push_rx.try_recv().is_ok() {}

        // 3. Timeout transitions to TimedOut cleanly without crashing.
        let (id4, _) = hub
            .submit_delegation(
                "TIMEOUT_TASK".into(),
                String::new(),
                None,
                vec![],
                push_tx.clone(),
            )
            .expect("submit timeout task");
        let _ = push_rx.recv().await; // Running
        let ev_to = tokio::time::timeout(Duration::from_secs(2), push_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            ev_to,
            P1aServerPush::Message(P1aServerMessage::BackgroundTaskEvent {
                ref task_id,
                status: AsyncTaskStatus::TimedOut,
                queued_for_announcement: true,
                ..
            }) if task_id == &id4
        ));

        // 4. Slow MCP background tool reuses the exact same hub & announcement queue.
        let slow_mcp = Arc::new(AsyncToolExecutor::new(
            ToolSpec {
                name: "mcp_slow_audit".into(),
                description: "Slow background MCP tool".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Background,
            },
            |_args| async move {
                tokio::time::sleep(Duration::from_millis(30)).await;
                Ok("MCP后台分析完成：3处待优化".to_string())
            },
        ));
        let (id5, _) = hub
            .submit_background_tool(slow_mcp, BTreeMap::new(), push_tx.clone())
            .expect("submit slow mcp tool");
        let _ = push_rx.recv().await; // Running
        let ev_mcp = tokio::time::timeout(Duration::from_secs(2), push_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            ev_mcp,
            P1aServerPush::Message(P1aServerMessage::BackgroundTaskEvent {
                ref task_id,
                tool_name: Some(ref name),
                status: AsyncTaskStatus::Completed,
                queued_for_announcement: true,
                ..
            }) if task_id == &id5 && name == "mcp_slow_audit"
        ));

        server_task.abort();
    }

    #[tokio::test]
    async fn unreachable_capability_provider_emits_failed_event_and_polite_notice_without_panicking()
     {
        // Bind then immediately drop a loopback listener to obtain a guaranteed closed port.
        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_addr = listener.local_addr().unwrap();
        drop(listener);

        let hub = BackgroundTaskHub::new(BackendDelegationConfig {
            base_url: format!("http://{closed_addr}/v1"),
            model: "group/never-stuck".into(),
            api_key: None,
            timeout: Duration::from_secs(2),
            max_concurrent: 2,
        });
        let (push_tx, mut push_rx) = tokio_mpsc::unbounded_channel();
        let (id, _) = hub
            .submit_delegation("离线容错测试".into(), String::new(), None, vec![], push_tx)
            .expect("submit task");
        let _ = push_rx.recv().await; // Running
        let ev = tokio::time::timeout(Duration::from_secs(3), push_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            ev,
            P1aServerPush::Message(P1aServerMessage::BackgroundTaskEvent {
                ref task_id,
                status: AsyncTaskStatus::Failed,
                queued_for_announcement: true,
                error: Some(_),
                ..
            }) if task_id == &id
        ));
        assert_eq!(hub.running_count(), 0);
        assert_eq!(hub.pending_announcement_count(), 1);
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
        assert!(crate::live_mic::estimate_text_tokens(&summary) <= SESSION_SUMMARY_MAX_TOKENS);
        server_task.abort();
    }
}
