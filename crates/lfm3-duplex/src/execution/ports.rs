//! Private internal ports (`LlmTransportPort`, `AcpTransportPort`, `ToolProvider`) powering
//! [`crate::execution::ExecutionRuntime`] without leaking external runtime seams (`ADR-0025`).
//!
//! Includes production adapters (`HttpLlmTransportAdapter`, `StdioAcpTransportAdapter`,
//! `RegistryToolProvider`) and deterministic zero-network / zero-subprocess test doubles
//! (`ScriptedLlmAdapter`, `InMemoryAcpScriptAdapter`).

use std::{
    collections::{BTreeMap, VecDeque},
    future::Future,
    path::PathBuf,
    pin::Pin,
    process::Stdio,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader as TokioBufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::mpsc as tokio_mpsc,
};

use crate::{
    error::{DuplexError, Result},
    outbound_http::{
        JsonPostRequest, OutboundHttpClient, normalize_chat_completions_url, resolve_bearer_api_key,
    },
    tool_runtime::{ToolExecutor, ToolRegistry, ToolSpec},
};

pub(crate) type ExecFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

// ============================================================================
// Internal Port 1: LlmTransportPort (OpenAI /chat/completions + native tools)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlmToolCall {
    pub id: String,
    pub name: String,
    pub arguments: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LlmTurnResponse {
    pub text: String,
    pub tool_calls: Vec<LlmToolCall>,
    pub parse_errors: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct LlmTurnRequest {
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    pub model: String,
    pub timeout: Duration,
}

/// Private LLM completion port supporting OpenAI-compatible `tools` function calling.
pub trait LlmTransportPort: Send + Sync {
    fn complete_turn<'a>(
        &'a self,
        req: LlmTurnRequest,
        cancel: Arc<AtomicBool>,
    ) -> ExecFuture<'a, Result<LlmTurnResponse>>;
}

/// Production HTTP adapter reusing `OutboundHttpClient::shared()` (`ureq 2.12`).
pub(crate) struct HttpLlmTransportAdapter {
    base_url: String,
    api_key: Option<String>,
}

impl HttpLlmTransportAdapter {
    pub(crate) fn new(base_url: String, api_key: Option<String>) -> Self {
        Self { base_url, api_key }
    }
}

impl LlmTransportPort for HttpLlmTransportAdapter {
    fn complete_turn<'a>(
        &'a self,
        req: LlmTurnRequest,
        cancel: Arc<AtomicBool>,
    ) -> ExecFuture<'a, Result<LlmTurnResponse>> {
        let base_url = self.base_url.clone();
        let api_key = resolve_bearer_api_key(self.api_key.as_deref());
        Box::pin(async move {
            if cancel.load(Ordering::Acquire) {
                return Err(DuplexError::Protocol("llm turn cancelled".into()));
            }
            if base_url.trim().is_empty() || req.model.trim().is_empty() {
                return Err(DuplexError::Protocol(
                    "llm transport is not configured".into(),
                ));
            }
            let url = normalize_chat_completions_url(&base_url);
            let mut body = json!({
                "model": req.model,
                "messages": req.messages,
                "stream": false,
            });
            if !req.tools.is_empty() {
                body["tools"] = Value::Array(req.tools);
                body["tool_choice"] = json!("auto");
            }
            let parsed = OutboundHttpClient::shared()
                .post_json(
                    JsonPostRequest::new(url, body, req.timeout)
                        .with_bearer_token(api_key)
                        .with_socket_grace(Duration::from_secs(2)),
                )
                .await
                .map_err(|err| err.into_duplex_error("execution_llm"))?;
            parse_openai_turn_response(&parsed)
        })
    }
}

pub(crate) fn parse_openai_turn_response(resp_json: &Value) -> Result<LlmTurnResponse> {
    let choice = resp_json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| DuplexError::Protocol("llm response missing choices[0]".into()))?;
    let message = choice
        .get("message")
        .ok_or_else(|| DuplexError::Protocol("llm response missing choices[0].message".into()))?;

    let text = match message.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    };

    let mut tool_calls = Vec::new();
    let mut parse_errors = Vec::new();
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for (idx, tc) in calls.iter().enumerate() {
            let id = tc
                .get("id")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("call_{idx}"));
            let Some(func) = tc.get("function") else {
                parse_errors.push("missing_function_object".to_string());
                continue;
            };
            let Some(name) = func.get("name").and_then(Value::as_str) else {
                parse_errors.push("missing_function_name".to_string());
                continue;
            };
            let mut arguments = BTreeMap::new();
            match func.get("arguments") {
                Some(Value::String(raw_args)) if !raw_args.trim().is_empty() => {
                    match serde_json::from_str::<Value>(raw_args) {
                        Ok(Value::Object(map)) => {
                            for (k, v) in map {
                                let val_str = match v {
                                    Value::String(s) => s,
                                    other => other.to_string(),
                                };
                                arguments.insert(k, val_str);
                            }
                        }
                        Ok(_) => parse_errors.push("tool_args_not_object".to_string()),
                        Err(_) => parse_errors.push("tool_args_invalid_json".to_string()),
                    }
                }
                Some(Value::Object(map)) => {
                    for (k, v) in map {
                        let val_str = match v {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        arguments.insert(k.clone(), val_str);
                    }
                }
                _ => {}
            }
            tool_calls.push(LlmToolCall {
                id,
                name: name.to_string(),
                arguments,
            });
        }
    }

    Ok(LlmTurnResponse {
        text,
        tool_calls,
        parse_errors,
    })
}

/// Deterministic zero-network scripted LLM adapter for Tier 1 and Tier 2A tests.
#[derive(Default)]
pub struct ScriptedLlmAdapter {
    steps: Mutex<VecDeque<Result<LlmTurnResponse>>>,
    captured_requests: Mutex<Vec<LlmTurnRequest>>,
}

impl ScriptedLlmAdapter {
    pub fn from_responses(responses: Vec<Result<LlmTurnResponse>>) -> Self {
        Self {
            steps: Mutex::new(responses.into_iter().collect()),
            captured_requests: Mutex::new(Vec::new()),
        }
    }

    pub fn captured_requests(&self) -> Vec<LlmTurnRequest> {
        self.captured_requests
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl LlmTransportPort for ScriptedLlmAdapter {
    fn complete_turn<'a>(
        &'a self,
        req: LlmTurnRequest,
        cancel: Arc<AtomicBool>,
    ) -> ExecFuture<'a, Result<LlmTurnResponse>> {
        Box::pin(async move {
            if cancel.load(Ordering::Acquire) {
                return Err(DuplexError::Protocol("scripted llm cancelled".into()));
            }
            if let Ok(mut g) = self.captured_requests.lock() {
                g.push(req);
            }
            let next = self.steps.lock().ok().and_then(|mut g| g.pop_front());
            match next {
                Some(res) => res,
                None => Ok(LlmTurnResponse {
                    text: "已完成处理。".to_string(),
                    tool_calls: Vec::new(),
                    parse_errors: Vec::new(),
                }),
            }
        })
    }
}

// ============================================================================
// Internal Port 2: AcpTransportPort (Thin JSON-RPC 2.0 over stdio)
// ============================================================================

/// Default per-session timeout (seconds) for Tier 2B thin ACP `stdio` workers.
pub const DEFAULT_ACP_TIMEOUT_SECS: u64 = 120;

/// Configuration for the thin ACP JSON-RPC 2.0 stdio client (strictly protocol transport only;
/// zero git worktree / rollback / sandbox concerns per `ADR-0025`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcpSessionConfig {
    pub command: String,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub timeout: Duration,
    /// When `true` (default), reuses a healthy resident subprocess across clean `session/prompt`
    /// runs via idempotent `initialize` → `session/new` → `session/prompt`, and reaps/respawns
    /// lazily on cancel, protocol error, RPC error, or timeout drop.
    pub persistent: bool,
}

impl Default for AcpSessionConfig {
    fn default() -> Self {
        Self {
            command: String::new(),
            args: Vec::new(),
            cwd: None,
            timeout: Duration::from_secs(DEFAULT_ACP_TIMEOUT_SECS),
            persistent: true,
        }
    }
}

/// Closed 3-state runtime execution mode for Tier 2B ACP desktop control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcpMode {
    Off,
    DryRun,
    Live,
}

impl AcpMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::DryRun => "dry_run",
            Self::Live => "live",
        }
    }
}

impl AcpSessionConfig {
    pub fn is_enabled(&self) -> bool {
        !self.command.trim().is_empty()
    }

    /// Derives the runtime ACP execution mode (`Live`, `DryRun`, or `Off`), matching
    /// `experiments/lfm3_duplex/acp_vl_worker.py` where `--dry-run` is the safe default and live
    /// OS input requires explicit `--execute-live` without `--dry-run`.
    pub fn acp_mode(&self) -> AcpMode {
        if !self.is_enabled() {
            return AcpMode::Off;
        }
        let has_execute_live = self.args.iter().any(|arg| arg.trim() == "--execute-live");
        let has_dry_run = self.args.iter().any(|arg| arg.trim() == "--dry-run");
        if has_execute_live && !has_dry_run {
            AcpMode::Live
        } else {
            AcpMode::DryRun
        }
    }
}

/// Line-delimited bidirectional JSON-RPC 2.0 connection over stdio (or in-memory channel).
pub trait AcpStreamConnection: Send {
    fn send_line<'a>(&'a mut self, json_line: String) -> ExecFuture<'a, Result<()>>;
    fn recv_line<'a>(&'a mut self) -> ExecFuture<'a, Result<Option<String>>>;
    fn terminate<'a>(&'a mut self) -> ExecFuture<'a, ()>;
    /// Marks this connection unhealthy so `terminate()` tears down and reaps the underlying
    /// subprocess instead of returning it to a resident pool.
    fn mark_unhealthy(&mut self) {}
}

/// Private factory spawning or opening one ACP JSON-RPC 2.0 session connection.
pub trait AcpTransportPort: Send + Sync {
    fn start_session<'a>(
        &'a self,
        cfg: &'a AcpSessionConfig,
    ) -> ExecFuture<'a, Result<Box<dyn AcpStreamConnection>>>;
}

type ResidentChildKey = (String, Vec<String>, Option<PathBuf>);

struct ResidentStdioChild {
    key: ResidentChildKey,
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: TokioBufReader<ChildStdout>,
    stderr_task: Option<tokio::task::JoinHandle<()>>,
}

impl ResidentStdioChild {
    fn spawn(cfg: &AcpSessionConfig) -> Result<Self> {
        if cfg.command.trim().is_empty() {
            return Err(DuplexError::Protocol("acp command is empty".into()));
        }
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(ref cwd) = cfg.cwd {
            cmd.current_dir(cwd);
        }
        let mut child = cmd.spawn().map_err(|e| {
            DuplexError::Protocol(format!("spawn acp command {:?}: {e}", cfg.command))
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| DuplexError::Protocol("acp child missing stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| DuplexError::Protocol("acp child missing stdout".into()))?;
        let stderr_task = child.stderr.take().map(|stderr| {
            tokio::spawn(async move {
                let mut reader = TokioBufReader::new(stderr);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line).await {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                            if !trimmed.is_empty() {
                                eprintln!("[acp-stderr] {trimmed}");
                            }
                        }
                    }
                }
            })
        });
        Ok(Self {
            key: (cfg.command.clone(), cfg.args.clone(), cfg.cwd.clone()),
            child,
            stdin: Some(stdin),
            stdout: TokioBufReader::new(stdout),
            stderr_task,
        })
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    async fn kill_and_reap(mut self) {
        let _ = self.stdin.take();
        if tokio::time::timeout(Duration::from_millis(250), self.child.wait())
            .await
            .is_err()
        {
            let _ = self.child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(250), self.child.wait()).await;
        }
        if let Some(task) = self.stderr_task.take() {
            task.abort();
        }
    }

    fn kill_now(&mut self) {
        let _ = self.child.start_kill();
        if let Some(task) = self.stderr_task.take() {
            task.abort();
        }
    }
}

impl Drop for ResidentStdioChild {
    fn drop(&mut self) {
        if let Some(task) = self.stderr_task.take() {
            task.abort();
        }
    }
}

/// Production `stdio` subprocess adapter using `tokio::process::Command` with serialized
/// resident child reuse (when `AcpSessionConfig::persistent == true`), clean `stderr` forwarding,
/// and graceful child reaping (zero zombie processes).
#[derive(Default)]
pub(crate) struct StdioAcpTransportAdapter {
    resident: Arc<tokio::sync::Mutex<Option<ResidentStdioChild>>>,
}

impl Drop for StdioAcpTransportAdapter {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.resident.try_lock()
            && let Some(mut active) = guard.take()
        {
            active.kill_now();
        }
    }
}

struct StdioAcpConnection {
    lease: Option<tokio::sync::OwnedMutexGuard<Option<ResidentStdioChild>>>,
    active: Option<ResidentStdioChild>,
    persistent: bool,
    healthy: bool,
}

impl Drop for StdioAcpConnection {
    fn drop(&mut self) {
        // Any connection dropped without clean `terminate()` (e.g., outer timeout cancellation)
        // is treated as unhealthy and killed immediately so stale stdout frames never leak.
        if let Some(mut active) = self.active.take() {
            active.kill_now();
        }
        self.lease = None;
    }
}

impl AcpStreamConnection for StdioAcpConnection {
    fn mark_unhealthy(&mut self) {
        self.healthy = false;
    }

    fn send_line<'a>(&'a mut self, json_line: String) -> ExecFuture<'a, Result<()>> {
        Box::pin(async move {
            let Some(active) = self.active.as_mut() else {
                self.healthy = false;
                return Err(DuplexError::Protocol("acp stdin closed".into()));
            };
            let Some(stdin) = active.stdin.as_mut() else {
                self.healthy = false;
                return Err(DuplexError::Protocol("acp stdin closed".into()));
            };
            let line = if json_line.ends_with('\n') {
                json_line
            } else {
                format!("{json_line}\n")
            };
            if let Err(e) = stdin.write_all(line.as_bytes()).await {
                self.healthy = false;
                return Err(DuplexError::Protocol(format!(
                    "acp stdin write failed: {e}"
                )));
            }
            if let Err(e) = stdin.flush().await {
                self.healthy = false;
                return Err(DuplexError::Protocol(format!(
                    "acp stdin flush failed: {e}"
                )));
            }
            Ok(())
        })
    }

    fn recv_line<'a>(&'a mut self) -> ExecFuture<'a, Result<Option<String>>> {
        Box::pin(async move {
            let Some(active) = self.active.as_mut() else {
                self.healthy = false;
                return Ok(None);
            };
            let mut buf = String::new();
            let n = match active.stdout.read_line(&mut buf).await {
                Ok(n) => n,
                Err(e) => {
                    self.healthy = false;
                    return Err(DuplexError::Protocol(format!(
                        "acp stdout read failed: {e}"
                    )));
                }
            };
            if n == 0 {
                self.healthy = false;
                return Ok(None);
            }
            Ok(Some(buf.trim_end_matches(&['\r', '\n'][..]).to_string()))
        })
    }

    fn terminate<'a>(&'a mut self) -> ExecFuture<'a, ()> {
        Box::pin(async move {
            let Some(mut active) = self.active.take() else {
                self.lease = None;
                return;
            };
            if self.persistent
                && self.healthy
                && active.is_alive()
                && let Some(mut guard) = self.lease.take()
            {
                *guard = Some(active);
                return;
            }
            active.kill_and_reap().await;
            self.lease = None;
        })
    }
}

impl AcpTransportPort for StdioAcpTransportAdapter {
    fn start_session<'a>(
        &'a self,
        cfg: &'a AcpSessionConfig,
    ) -> ExecFuture<'a, Result<Box<dyn AcpStreamConnection>>> {
        let resident = Arc::clone(&self.resident);
        Box::pin(async move {
            if cfg.command.trim().is_empty() {
                return Err(DuplexError::Protocol("acp command is empty".into()));
            }
            if !cfg.persistent {
                let spawned = ResidentStdioChild::spawn(cfg)?;
                return Ok(Box::new(StdioAcpConnection {
                    lease: None,
                    active: Some(spawned),
                    persistent: false,
                    healthy: true,
                }) as Box<dyn AcpStreamConnection>);
            }

            let mut guard = resident.lock_owned().await;
            let wanted_key = (cfg.command.clone(), cfg.args.clone(), cfg.cwd.clone());
            let active = match guard.take() {
                Some(mut existing) => {
                    if existing.key == wanted_key && existing.is_alive() {
                        existing
                    } else {
                        existing.kill_and_reap().await;
                        ResidentStdioChild::spawn(cfg)?
                    }
                }
                None => ResidentStdioChild::spawn(cfg)?,
            };
            Ok(Box::new(StdioAcpConnection {
                lease: Some(guard),
                active: Some(active),
                persistent: true,
                healthy: true,
            }) as Box<dyn AcpStreamConnection>)
        })
    }
}

type AcpScriptHandler = Arc<
    dyn Fn(
            tokio_mpsc::UnboundedReceiver<String>,
            tokio_mpsc::UnboundedSender<String>,
        ) -> Pin<Box<dyn Future<Output = ()> + Send>>
        + Send
        + Sync,
>;

/// Deterministic zero-subprocess in-memory ACP JSON-RPC 2.0 transport double for integration tests.
pub struct InMemoryAcpScriptAdapter {
    /// Callback spawned on each `start_session`, receiving `(client_to_agent_rx, agent_to_client_tx)`.
    handler: AcpScriptHandler,
    terminated_count: Arc<Mutex<usize>>,
}

impl InMemoryAcpScriptAdapter {
    pub fn new<F, Fut>(handler: F) -> Self
    where
        F: Fn(tokio_mpsc::UnboundedReceiver<String>, tokio_mpsc::UnboundedSender<String>) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        Self {
            handler: Arc::new(move |rx, tx| Box::pin(handler(rx, tx))),
            terminated_count: Arc::new(Mutex::new(0)),
        }
    }

    pub fn terminated_count(&self) -> usize {
        self.terminated_count.lock().map(|g| *g).unwrap_or(0)
    }
}

struct InMemoryAcpConnection {
    to_agent_tx: Option<tokio_mpsc::UnboundedSender<String>>,
    from_agent_rx: tokio_mpsc::UnboundedReceiver<String>,
    task: Option<tokio::task::JoinHandle<()>>,
    terminated_count: Arc<Mutex<usize>>,
}

impl AcpStreamConnection for InMemoryAcpConnection {
    fn send_line<'a>(&'a mut self, json_line: String) -> ExecFuture<'a, Result<()>> {
        Box::pin(async move {
            let tx = self
                .to_agent_tx
                .as_ref()
                .ok_or_else(|| DuplexError::Protocol("in-memory acp channel closed".into()))?;
            tx.send(json_line)
                .map_err(|_| DuplexError::Protocol("in-memory acp agent disconnected".into()))
        })
    }

    fn recv_line<'a>(&'a mut self) -> ExecFuture<'a, Result<Option<String>>> {
        Box::pin(async move { Ok(self.from_agent_rx.recv().await) })
    }

    fn terminate<'a>(&'a mut self) -> ExecFuture<'a, ()> {
        Box::pin(async move {
            // Mirror StdioAcpConnection::terminate: close stdin (EOF), wait briefly for graceful
            // drain (e.g. processing `session/cancel`), then abort if still running.
            self.to_agent_tx = None;
            if let Some(mut handle) = self.task.take()
                && tokio::time::timeout(Duration::from_millis(200), &mut handle)
                    .await
                    .is_err()
            {
                handle.abort();
            }
            if let Ok(mut g) = self.terminated_count.lock() {
                *g += 1;
            }
        })
    }
}

impl AcpTransportPort for InMemoryAcpScriptAdapter {
    fn start_session<'a>(
        &'a self,
        _cfg: &'a AcpSessionConfig,
    ) -> ExecFuture<'a, Result<Box<dyn AcpStreamConnection>>> {
        let handler = Arc::clone(&self.handler);
        let terminated_count = Arc::clone(&self.terminated_count);
        Box::pin(async move {
            let (to_agent_tx, to_agent_rx) = tokio_mpsc::unbounded_channel();
            let (from_agent_tx, from_agent_rx) = tokio_mpsc::unbounded_channel();
            let handle = tokio::spawn(handler(to_agent_rx, from_agent_tx));
            Ok(Box::new(InMemoryAcpConnection {
                to_agent_tx: Some(to_agent_tx),
                from_agent_rx,
                task: Some(handle),
                terminated_count,
            }) as Box<dyn AcpStreamConnection>)
        })
    }
}

// ============================================================================
// Internal Port 3: ToolProvider (Builtin + MCP tools unified)
// ============================================================================

/// Private tool provider unifying deterministic builtin tools and `mcp_client.rs` tools.
pub(crate) trait ToolProvider: Send + Sync {
    fn specs_for_front_model(&self) -> Vec<ToolSpec>;
    fn openai_tool_defs(&self, read_only_only: bool) -> Vec<Value>;
    fn get(&self, name: &str) -> Option<Arc<dyn ToolExecutor>>;
}

pub(crate) struct RegistryToolProvider {
    registry: Arc<ToolRegistry>,
}

impl RegistryToolProvider {
    pub(crate) fn new(registry: Arc<ToolRegistry>) -> Self {
        Self { registry }
    }
}

impl ToolProvider for RegistryToolProvider {
    fn specs_for_front_model(&self) -> Vec<ToolSpec> {
        self.registry.specs_for_front_model()
    }

    fn openai_tool_defs(&self, read_only_only: bool) -> Vec<Value> {
        self.registry
            .specs_for_front_model()
            .into_iter()
            .filter(|s| {
                !read_only_only
                    || (s.side_effect == crate::p1a_protocol::ToolSideEffect::ReadOnly
                        && s.mode == crate::p1a_protocol::ToolExecMode::Foreground)
            })
            .map(|s| {
                json!({
                    "type": "function",
                    "function": {
                        "name": s.name,
                        "description": s.description,
                        "parameters": s.parameters_schema,
                    }
                })
            })
            .collect()
    }

    fn get(&self, name: &str) -> Option<Arc<dyn ToolExecutor>> {
        self.registry.get(name)
    }
}
