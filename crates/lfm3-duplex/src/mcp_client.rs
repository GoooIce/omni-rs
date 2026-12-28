//! Standard MCP (Model Context Protocol) JSON-RPC 2.0 client supporting both `stdio` child
//! processes and Streamable HTTP (`application/json` + `text/event-stream` SSE with
//! `Mcp-Session-Id` propagation) for `lfm3-duplex serve-p1a` (ADR-0021 Wave 3).
//!
//! Enforces conservative `Side-effect gate` defaults: unless explicitly overridden in
//! `--mcp-config`, an MCP tool is classified as `ToolSideEffect::ReadOnly` ONLY when its
//! `tools/list` metadata declares `annotations.readOnlyHint == true` AND
//! `annotations.destructiveHint != true`. Missing or `false` hints default to `Mutating`.

use std::{
    collections::{BTreeMap, HashSet},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::Mutex as TokioMutex,
};

use crate::{
    error::{DuplexError, Result},
    p1a_protocol::{ToolExecMode, ToolSideEffect},
    tool_runtime::{
        MAX_FRONT_MODEL_TOOLS, ToolExecutor, ToolFuture, ToolRegistry, ToolSpec, trim_tool_response,
    },
};

/// MCP JSON-RPC protocol revision advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

/// Default per-RPC timeout in seconds when not specified on an MCP server entry.
pub const DEFAULT_MCP_RPC_TIMEOUT_SECS: u64 = 30;

const MAX_LIST_TOOLS_PAGES: usize = 16;

/// Root `--mcp-config` JSON shape compatible with standard `mcpServers` definitions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpConfig {
    #[serde(rename = "mcpServers", default)]
    pub mcp_servers: BTreeMap<String, McpServerConfig>,
}

/// Per-server transport, whitelist, execution mode, and side-effect policy configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    /// Executable path or name for `stdio` transport.
    #[serde(default)]
    pub command: Option<String>,
    /// Command-line arguments for `stdio` transport.
    #[serde(default)]
    pub args: Vec<String>,
    /// Extra environment variables injected into the `stdio` child process.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Optional working directory for the `stdio` child process.
    #[serde(default)]
    pub cwd: Option<PathBuf>,

    /// Endpoint URL for Streamable HTTP transport.
    #[serde(default)]
    pub url: Option<String>,
    /// Static HTTP headers sent with every Streamable HTTP JSON-RPC request.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,

    /// Optional per-server tool whitelist (`None` exposes all discovered tools).
    #[serde(default, alias = "allowedTools")]
    pub allowed_tools: Option<Vec<String>>,
    /// Server-wide default execution mode (`foreground` if omitted).
    #[serde(default)]
    pub mode: Option<ToolExecMode>,
    /// Per-tool execution mode overrides (`foreground` / `background`).
    #[serde(default, alias = "toolModes")]
    pub tool_modes: BTreeMap<String, ToolExecMode>,
    /// Server-wide explicit side-effect override.
    #[serde(default, alias = "sideEffect")]
    pub side_effect: Option<ToolSideEffect>,
    /// Per-tool explicit side-effect overrides.
    #[serde(default, alias = "toolSideEffects")]
    pub tool_side_effects: BTreeMap<String, ToolSideEffect>,
    /// Whether this server entry is enabled (defaults to `true`).
    #[serde(default)]
    pub enabled: Option<bool>,
    /// Optional RPC timeout in seconds (defaults to `30`).
    #[serde(default, alias = "timeoutSecs")]
    pub timeout_secs: Option<u64>,
}

impl McpServerConfig {
    pub fn is_enabled(&self) -> bool {
        self.enabled.unwrap_or(true)
    }

    pub fn effective_timeout(&self) -> Duration {
        Duration::from_secs(
            self.timeout_secs
                .unwrap_or(DEFAULT_MCP_RPC_TIMEOUT_SECS)
                .max(1),
        )
    }

    pub fn effective_mode(&self, tool_name: &str) -> ToolExecMode {
        self.tool_modes
            .get(tool_name)
            .copied()
            .or(self.mode)
            .unwrap_or(ToolExecMode::Foreground)
    }

    pub fn is_tool_allowed(&self, tool_name: &str) -> bool {
        match &self.allowed_tools {
            None => true,
            Some(list) => list.iter().any(|allowed| allowed == tool_name),
        }
    }

    /// Validates that exactly one transport (`command` for stdio OR `url` for Streamable HTTP)
    /// is configured.
    pub fn validate_transport(&self, server_name: &str) -> Result<McpTransportKind> {
        let has_cmd = self
            .command
            .as_deref()
            .is_some_and(|c| !c.trim().is_empty());
        let has_url = self.url.as_deref().is_some_and(|u| !u.trim().is_empty());
        match (has_cmd, has_url) {
            (true, false) => Ok(McpTransportKind::Stdio),
            (false, true) => Ok(McpTransportKind::StreamableHttp),
            (true, true) => Err(DuplexError::Protocol(format!(
                "MCP server {server_name:?} cannot specify both `command` and `url`"
            ))),
            (false, false) => Err(DuplexError::Protocol(format!(
                "MCP server {server_name:?} must specify either `command` (stdio) or `url` (Streamable HTTP)"
            ))),
        }
    }
}

/// Discriminated transport kind inferred from [`McpServerConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McpTransportKind {
    Stdio,
    StreamableHttp,
}

/// MCP `tools/list` tool annotations used for conservative `Side-effect gate` classification.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolAnnotations {
    #[serde(rename = "readOnlyHint", default)]
    pub read_only_hint: Option<bool>,
    #[serde(rename = "destructiveHint", default)]
    pub destructive_hint: Option<bool>,
    #[serde(rename = "idempotentHint", default)]
    pub idempotent_hint: Option<bool>,
    #[serde(rename = "openWorldHint", default)]
    pub open_world_hint: Option<bool>,
}

/// Raw tool entry returned by MCP `tools/list`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McpDiscoveredTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(rename = "inputSchema", default)]
    pub input_schema: Option<Value>,
    #[serde(default)]
    pub annotations: Option<McpToolAnnotations>,
}

/// Parses an `--mcp-config` JSON string into [`McpConfig`].
pub fn parse_mcp_config_str(raw: &str) -> Result<McpConfig> {
    let cfg: McpConfig = serde_json::from_str(raw)
        .map_err(|e| DuplexError::Protocol(format!("invalid MCP config JSON: {e}")))?;
    for (name, server) in &cfg.mcp_servers {
        if server.is_enabled() {
            let _ = server.validate_transport(name)?;
        }
    }
    Ok(cfg)
}

/// Loads and validates an `--mcp-config` JSON file from disk.
pub fn load_mcp_config(path: &Path) -> Result<McpConfig> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| DuplexError::Protocol(format!("read MCP config {}: {e}", path.display())))?;
    parse_mcp_config_str(&raw)
}

/// Conservatively classifies an MCP tool's side-effect level for `SideEffectGate`:
/// 1. Per-tool explicit `tool_side_effects` override;
/// 2. Server-wide explicit `side_effect` override;
/// 3. MCP `tools/list` annotations: ONLY `readOnlyHint == Some(true)` AND
///    `destructiveHint != Some(true)` maps to `ToolSideEffect::ReadOnly`;
/// 4. Everything else (missing or `false`) conservatively maps to `ToolSideEffect::Mutating`.
pub fn classify_mcp_side_effect(
    tool_name: &str,
    server_cfg: &McpServerConfig,
    annotations: Option<&McpToolAnnotations>,
) -> ToolSideEffect {
    if let Some(&override_se) = server_cfg.tool_side_effects.get(tool_name) {
        return override_se;
    }
    if let Some(override_se) = server_cfg.side_effect {
        return override_se;
    }
    if let Some(ann) = annotations
        && ann.read_only_hint == Some(true)
        && ann.destructive_hint != Some(true)
    {
        return ToolSideEffect::ReadOnly;
    }
    ToolSideEffect::Mutating
}

/// Converts XML `<parameter=K>V</parameter>` string arguments into a JSON object guided by the
/// tool's `inputSchema` (preserving strings when the schema explicitly specifies `"type": "string"`
/// and decoding JSON primitives/objects/arrays otherwise).
pub fn coerce_mcp_arguments(arguments: &BTreeMap<String, String>, schema: &Value) -> Value {
    let props = schema.get("properties").and_then(Value::as_object);
    let mut map = serde_json::Map::with_capacity(arguments.len());
    for (k, v) in arguments {
        let expects_string = props
            .and_then(|p| p.get(k))
            .and_then(|prop| prop.get("type"))
            .and_then(Value::as_str)
            == Some("string");
        let val = if expects_string {
            Value::String(v.clone())
        } else {
            match serde_json::from_str::<Value>(v) {
                Ok(
                    parsed @ (Value::Bool(_)
                    | Value::Number(_)
                    | Value::Null
                    | Value::Array(_)
                    | Value::Object(_)),
                ) => parsed,
                _ => Value::String(v.clone()),
            }
        };
        map.insert(k.clone(), val);
    }
    Value::Object(map)
}

/// Extracts and concatenates text blocks from an MCP `tools/call` result, enforcing the host-side
/// `<= 200` char cap via [`trim_tool_response`].
pub fn extract_mcp_call_content(result: &Value) -> Result<String> {
    let is_error = result
        .get("isError")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut text_parts: Vec<String> = Vec::new();
    let mut fallback_parts: Vec<String> = Vec::new();

    if let Some(items) = result.get("content").and_then(Value::as_array) {
        for item in items {
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            if item_type == "text"
                && let Some(t) = item.get("text").and_then(Value::as_str)
            {
                let trimmed = t.trim();
                if !trimmed.is_empty() {
                    text_parts.push(trimmed.to_string());
                }
            } else if let Some(t) = item.get("text").and_then(Value::as_str) {
                let trimmed = t.trim();
                if !trimmed.is_empty() {
                    text_parts.push(trimmed.to_string());
                }
            } else if let Ok(serialized) = serde_json::to_string(item) {
                fallback_parts.push(serialized);
            }
        }
    } else if let Some(text) = result.get("text").and_then(Value::as_str) {
        text_parts.push(text.trim().to_string());
    } else if !result.is_null()
        && let Ok(serialized) = serde_json::to_string(result)
    {
        fallback_parts.push(serialized);
    }

    let raw = if !text_parts.is_empty() {
        text_parts.join("\n")
    } else {
        fallback_parts.join("\n")
    };
    let trimmed = trim_tool_response(&raw);

    if is_error {
        Err(DuplexError::Protocol(if trimmed.is_empty() {
            "MCP tool returned isError=true".into()
        } else {
            trimmed
        }))
    } else {
        Ok(trimmed)
    }
}

fn unwrap_jsonrpc_result(msg: &Value, method: &str) -> Result<Value> {
    if let Some(err) = msg.get("error") {
        let code = err.get("code").and_then(Value::as_i64).unwrap_or(-32000);
        let message = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown JSON-RPC error");
        return Err(DuplexError::Protocol(format!(
            "MCP {method} JSON-RPC error {code}: {message}"
        )));
    }
    msg.get("result").cloned().ok_or_else(|| {
        DuplexError::Protocol(format!("MCP {method} response missing `result` field"))
    })
}

/// Parses a `text/event-stream` (SSE) payload from a Streamable HTTP MCP server, extracting the
/// JSON-RPC response matching `expected_id` (or the last response carrying `result` / `error`).
pub fn parse_sse_jsonrpc_response(body: &str, expected_id: u64) -> Result<Value> {
    let mut data_lines: Vec<&str> = Vec::new();
    let mut fallback: Option<Value> = None;

    let mut flush_event = |lines: &mut Vec<&str>| -> Option<Value> {
        if lines.is_empty() {
            return None;
        }
        let joined = lines.join("\n");
        lines.clear();
        let trimmed = joined.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return None;
        }
        let parsed: Value = serde_json::from_str(trimmed).ok()?;
        let matches_id = parsed
            .get("id")
            .and_then(Value::as_u64)
            .is_some_and(|id| id == expected_id);
        if matches_id && (parsed.get("result").is_some() || parsed.get("error").is_some()) {
            return Some(parsed);
        }
        if parsed.get("result").is_some() || parsed.get("error").is_some() {
            fallback = Some(parsed);
        }
        None
    };

    for raw_line in body.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            if let Some(matched) = flush_event(&mut data_lines) {
                return Ok(matched);
            }
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        }
    }
    if let Some(matched) = flush_event(&mut data_lines) {
        return Ok(matched);
    }

    fallback.ok_or_else(|| {
        DuplexError::Protocol(format!(
            "MCP SSE stream did not contain a JSON-RPC response for id={expected_id}"
        ))
    })
}

// ============================================================================
// Stdio JSON-RPC 2.0 MCP Client
// ============================================================================

struct StdioSessionState {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    closed: bool,
}

/// Persistent line-delimited JSON-RPC 2.0 `stdio` MCP client backed by `tokio::process::Command`.
pub struct McpStdioClient {
    server_name: String,
    state: TokioMutex<StdioSessionState>,
    next_id: AtomicU64,
    timeout: Duration,
}

impl McpStdioClient {
    /// Spawns the configured child process and runs the MCP `initialize` ->
    /// `notifications/initialized` handshake.
    pub async fn connect(server_name: impl Into<String>, cfg: &McpServerConfig) -> Result<Self> {
        let server_name = server_name.into();
        let command = cfg
            .command
            .as_deref()
            .filter(|c| !c.trim().is_empty())
            .ok_or_else(|| {
                DuplexError::Protocol(format!("MCP stdio server {server_name:?} missing command"))
            })?;

        let mut cmd = Command::new(command);
        cmd.args(&cfg.args)
            .envs(&cfg.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if let Some(ref cwd) = cfg.cwd {
            cmd.current_dir(cwd);
        }

        let mut child = cmd.spawn().map_err(|e| {
            DuplexError::Protocol(format!(
                "spawn MCP stdio server {server_name:?} ({command}): {e}"
            ))
        })?;
        let stdin = child.stdin.take().ok_or_else(|| {
            DuplexError::Protocol(format!("MCP stdio server {server_name:?} missing stdin"))
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            DuplexError::Protocol(format!("MCP stdio server {server_name:?} missing stdout"))
        })?;

        let client = Self {
            server_name,
            state: TokioMutex::new(StdioSessionState {
                child,
                stdin: Some(stdin),
                stdout: BufReader::new(stdout),
                closed: false,
            }),
            next_id: AtomicU64::new(1),
            timeout: cfg.effective_timeout(),
        };
        if let Err(err) = client.handshake().await {
            client.shutdown().await;
            return Err(err);
        }
        Ok(client)
    }

    async fn handshake(&self) -> Result<()> {
        let _ = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "lfm3-duplex",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                }),
            )
            .await?;
        self.notify("notifications/initialized", json!({})).await?;
        Ok(())
    }

    async fn notify(&self, method: &str, params: Value) -> Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        let mut wire = serde_json::to_string(&payload)
            .map_err(|e| DuplexError::Protocol(format!("encode MCP notification: {e}")))?;
        wire.push('\n');

        let mut guard = self.state.lock().await;
        if guard.closed {
            return Err(DuplexError::Protocol(format!(
                "MCP stdio server {:?} is shut down",
                self.server_name
            )));
        }
        let stdin = guard.stdin.as_mut().ok_or_else(|| {
            DuplexError::Protocol(format!(
                "MCP stdio server {:?} stdin closed",
                self.server_name
            ))
        })?;
        tokio::time::timeout(self.timeout, async {
            stdin.write_all(wire.as_bytes()).await?;
            stdin.flush().await
        })
        .await
        .map_err(|_| {
            DuplexError::Protocol(format!(
                "MCP stdio server {:?} notification {method} timed out",
                self.server_name
            ))
        })?
        .map_err(|e| {
            DuplexError::Protocol(format!(
                "MCP stdio server {:?} write {method}: {e}",
                self.server_name
            ))
        })?;
        Ok(())
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value> {
        let req_id = self.next_id.fetch_add(1, Ordering::AcqRel);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        });
        let mut wire = serde_json::to_string(&payload)
            .map_err(|e| DuplexError::Protocol(format!("encode MCP request {method}: {e}")))?;
        wire.push('\n');

        let mut guard = self.state.lock().await;
        if guard.closed {
            return Err(DuplexError::Protocol(format!(
                "MCP stdio server {:?} is shut down",
                self.server_name
            )));
        }

        let server_name = self.server_name.clone();
        let timeout = self.timeout;
        let response = tokio::time::timeout(timeout, async {
            {
                let stdin = guard.stdin.as_mut().ok_or_else(|| {
                    DuplexError::Protocol(format!("MCP stdio server {server_name:?} stdin closed"))
                })?;
                stdin.write_all(wire.as_bytes()).await.map_err(|e| {
                    DuplexError::Protocol(format!(
                        "MCP stdio server {server_name:?} write {method}: {e}"
                    ))
                })?;
                stdin.flush().await.map_err(|e| {
                    DuplexError::Protocol(format!(
                        "MCP stdio server {server_name:?} flush {method}: {e}"
                    ))
                })?;
            }

            let mut line = String::new();
            loop {
                line.clear();
                let n = guard.stdout.read_line(&mut line).await.map_err(|e| {
                    DuplexError::Protocol(format!(
                        "MCP stdio server {server_name:?} read {method}: {e}"
                    ))
                })?;
                if n == 0 {
                    return Err(DuplexError::Protocol(format!(
                        "MCP stdio server {server_name:?} closed stdout while awaiting {method}"
                    )));
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };
                if val.get("id").and_then(Value::as_u64) == Some(req_id) {
                    return Ok(val);
                }
            }
        })
        .await
        .map_err(|_| {
            DuplexError::Protocol(format!(
                "MCP stdio server {:?} request {method} timed out after {:?}",
                self.server_name, self.timeout
            ))
        })??;

        unwrap_jsonrpc_result(&response, method)
    }

    pub async fn list_tools(&self) -> Result<Vec<McpDiscoveredTool>> {
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_LIST_TOOLS_PAGES {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let result = self.request("tools/list", params).await?;
            let page_tools = result
                .get("tools")
                .cloned()
                .unwrap_or_else(|| Value::Array(Vec::new()));
            let parsed: Vec<McpDiscoveredTool> =
                serde_json::from_value(page_tools).map_err(|e| {
                    DuplexError::Protocol(format!(
                        "MCP stdio server {:?} invalid tools/list response: {e}",
                        self.server_name
                    ))
                })?;
            all.extend(parsed);
            cursor = result
                .get("nextCursor")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            if cursor.is_none() {
                break;
            }
        }
        Ok(all)
    }

    pub async fn call_tool(&self, tool_name: &str, arguments: Value) -> Result<String> {
        let result = self
            .request(
                "tools/call",
                json!({
                    "name": tool_name,
                    "arguments": arguments,
                }),
            )
            .await?;
        extract_mcp_call_content(&result)
    }

    /// Gracefully shuts down the child process by closing stdin, awaiting clean exit, and
    /// force-killing + reaping if it does not exit promptly (prevents zombie processes).
    pub async fn shutdown(&self) {
        let mut guard = self.state.lock().await;
        if guard.closed {
            return;
        }
        guard.closed = true;
        drop(guard.stdin.take());
        if tokio::time::timeout(Duration::from_millis(1500), guard.child.wait())
            .await
            .is_err()
        {
            let _ = guard.child.kill().await;
            let _ = guard.child.wait().await;
        }
    }

    /// Returns `true` when the underlying child process has exited and been reaped.
    pub async fn child_has_exited(&self) -> bool {
        let mut guard = self.state.lock().await;
        if guard.closed {
            return true;
        }
        matches!(guard.child.try_wait(), Ok(Some(_)))
    }
}

// ============================================================================
// Streamable HTTP JSON-RPC 2.0 MCP Client (`ureq 2.12` on `spawn_blocking`)
// ============================================================================

/// Streamable HTTP JSON-RPC 2.0 MCP client reusing workspace-locked `ureq 2.12` inside
/// `tokio::task::spawn_blocking` so the `tokio` executor is never blocked.
pub struct McpHttpClient {
    server_name: String,
    url: String,
    headers: BTreeMap<String, String>,
    session_id: Arc<Mutex<Option<String>>>,
    agent: ureq::Agent,
    next_id: AtomicU64,
    timeout: Duration,
}

impl McpHttpClient {
    /// Connects to a Streamable HTTP MCP endpoint and performs `initialize` ->
    /// `notifications/initialized`, persisting any returned `Mcp-Session-Id`.
    pub async fn connect(server_name: impl Into<String>, cfg: &McpServerConfig) -> Result<Self> {
        let server_name = server_name.into();
        let url = cfg
            .url
            .as_deref()
            .filter(|u| !u.trim().is_empty())
            .ok_or_else(|| {
                DuplexError::Protocol(format!("MCP HTTP server {server_name:?} missing url"))
            })?
            .to_string();
        let timeout = cfg.effective_timeout();
        let agent = ureq::AgentBuilder::new().timeout(timeout).build();
        let client = Self {
            server_name,
            url,
            headers: cfg.headers.clone(),
            session_id: Arc::new(Mutex::new(None)),
            agent,
            next_id: AtomicU64::new(1),
            timeout,
        };
        client.handshake().await?;
        Ok(client)
    }

    pub fn session_id(&self) -> Option<String> {
        self.session_id.lock().ok().and_then(|g| g.clone())
    }

    async fn handshake(&self) -> Result<()> {
        let _ = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "lfm3-duplex",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                }),
            )
            .await?;
        let _ = self
            .post_jsonrpc(
                json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                    "params": {},
                }),
                None,
            )
            .await?;
        Ok(())
    }

    async fn post_jsonrpc(
        &self,
        payload: Value,
        expected_id: Option<u64>,
    ) -> Result<Option<Value>> {
        let agent = self.agent.clone();
        let url = self.url.clone();
        let headers = self.headers.clone();
        let session_slot = Arc::clone(&self.session_id);
        let server_name = self.server_name.clone();
        let timeout = self.timeout;

        let fut = tokio::task::spawn_blocking(move || -> Result<Option<Value>> {
            let mut req = agent
                .post(&url)
                .set("Content-Type", "application/json")
                .set("Accept", "application/json, text/event-stream");
            for (k, v) in &headers {
                req = req.set(k, v);
            }
            if let Ok(guard) = session_slot.lock()
                && let Some(ref sid) = *guard
            {
                req = req.set("Mcp-Session-Id", sid);
            }

            let resp = match req.send_json(payload) {
                Ok(r) => r,
                Err(ureq::Error::Status(code, r)) => {
                    let body = r.into_string().unwrap_or_default();
                    return Err(DuplexError::Protocol(format!(
                        "MCP HTTP server {server_name:?} returned HTTP {code}: {}",
                        trim_tool_response(&body)
                    )));
                }
                Err(ureq::Error::Transport(t)) => {
                    return Err(DuplexError::Protocol(format!(
                        "MCP HTTP server {server_name:?} transport error: {t}"
                    )));
                }
            };

            if let Some(new_sid) = resp.header("Mcp-Session-Id")
                && !new_sid.trim().is_empty()
                && let Ok(mut guard) = session_slot.lock()
            {
                *guard = Some(new_sid.trim().to_string());
            }

            let content_type = resp
                .header("Content-Type")
                .unwrap_or("")
                .to_ascii_lowercase();
            let status = resp.status();
            let body = resp.into_string().map_err(|e| {
                DuplexError::Protocol(format!(
                    "MCP HTTP server {server_name:?} read body error: {e}"
                ))
            })?;

            let Some(req_id) = expected_id else {
                return Ok(None);
            };
            if status == 202 || status == 204 || body.trim().is_empty() {
                return Err(DuplexError::Protocol(format!(
                    "MCP HTTP server {server_name:?} returned empty body (HTTP {status}) for request id={req_id}"
                )));
            }

            if content_type.contains("text/event-stream")
                || body.trim_start().starts_with("data:")
                || body.trim_start().starts_with("event:")
            {
                let parsed = parse_sse_jsonrpc_response(&body, req_id)?;
                Ok(Some(parsed))
            } else {
                let parsed: Value = serde_json::from_str(&body).map_err(|e| {
                    DuplexError::Protocol(format!(
                        "MCP HTTP server {server_name:?} invalid JSON response: {e}"
                    ))
                })?;
                Ok(Some(parsed))
            }
        });

        tokio::time::timeout(timeout, fut)
            .await
            .map_err(|_| {
                DuplexError::Protocol(format!(
                    "MCP HTTP server {:?} request timed out after {:?}",
                    self.server_name, self.timeout
                ))
            })?
            .map_err(|e| {
                DuplexError::Protocol(format!(
                    "MCP HTTP server {:?} worker join error: {e}",
                    self.server_name
                ))
            })?
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value> {
        let req_id = self.next_id.fetch_add(1, Ordering::AcqRel);
        let msg = self
            .post_jsonrpc(
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": method,
                    "params": params,
                }),
                Some(req_id),
            )
            .await?
            .ok_or_else(|| {
                DuplexError::Protocol(format!(
                    "MCP HTTP server {:?} returned no response for {method}",
                    self.server_name
                ))
            })?;
        unwrap_jsonrpc_result(&msg, method)
    }

    pub async fn list_tools(&self) -> Result<Vec<McpDiscoveredTool>> {
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_LIST_TOOLS_PAGES {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let result = self.request("tools/list", params).await?;
            let page_tools = result
                .get("tools")
                .cloned()
                .unwrap_or_else(|| Value::Array(Vec::new()));
            let parsed: Vec<McpDiscoveredTool> =
                serde_json::from_value(page_tools).map_err(|e| {
                    DuplexError::Protocol(format!(
                        "MCP HTTP server {:?} invalid tools/list response: {e}",
                        self.server_name
                    ))
                })?;
            all.extend(parsed);
            cursor = result
                .get("nextCursor")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            if cursor.is_none() {
                break;
            }
        }
        Ok(all)
    }

    pub async fn call_tool(&self, tool_name: &str, arguments: Value) -> Result<String> {
        let result = self
            .request(
                "tools/call",
                json!({
                    "name": tool_name,
                    "arguments": arguments,
                }),
            )
            .await?;
        extract_mcp_call_content(&result)
    }
}

// ============================================================================
// Unified MCP Transport + `ToolExecutor` Adapter + Manager
// ============================================================================

enum McpTransportClient {
    Stdio(Box<McpStdioClient>),
    Http(McpHttpClient),
}

impl McpTransportClient {
    async fn list_tools(&self) -> Result<Vec<McpDiscoveredTool>> {
        match self {
            Self::Stdio(c) => c.list_tools().await,
            Self::Http(c) => c.list_tools().await,
        }
    }

    async fn call_tool(&self, tool_name: &str, arguments: Value) -> Result<String> {
        match self {
            Self::Stdio(c) => c.call_tool(tool_name, arguments).await,
            Self::Http(c) => c.call_tool(tool_name, arguments).await,
        }
    }

    async fn shutdown(&self) {
        if let Self::Stdio(c) = self {
            c.shutdown().await;
        }
    }
}

/// [`ToolExecutor`] wrapper forwarding invocations to a connected MCP server (`stdio` or
/// Streamable HTTP) and enforcing `<= 200` char host-side trimming.
pub struct McpToolExecutor {
    server_name: String,
    remote_name: String,
    spec: ToolSpec,
    client: Arc<McpTransportClient>,
}

impl McpToolExecutor {
    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    pub fn remote_name(&self) -> &str {
        &self.remote_name
    }
}

impl ToolExecutor for McpToolExecutor {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn invoke<'a>(&'a self, arguments: BTreeMap<String, String>) -> ToolFuture<'a> {
        let client = Arc::clone(&self.client);
        let remote_name = self.remote_name.clone();
        let json_args = coerce_mcp_arguments(&arguments, &self.spec.parameters_schema);
        Box::pin(async move { client.call_tool(&remote_name, json_args).await })
    }
}

/// Manages all connected MCP servers from `--mcp-config`, discovers and filters their tools,
/// registers them into [`ToolRegistry`], and cleanly shuts down `stdio` child processes.
#[derive(Default)]
pub struct McpClientManager {
    servers: Vec<(String, Arc<McpTransportClient>)>,
    tools: Vec<Arc<McpToolExecutor>>,
}

impl McpClientManager {
    /// Connects to all enabled MCP servers in `config`, discovers tools, applies per-server
    /// `allowed_tools` whitelists, and applies conservative `Side-effect gate` defaults.
    pub async fn connect_from_config(config: &McpConfig) -> Result<Self> {
        let mut manager = Self::default();
        let mut seen_names: HashSet<String> = HashSet::new();

        for (server_name, server_cfg) in &config.mcp_servers {
            if !server_cfg.is_enabled() {
                continue;
            }
            let kind = server_cfg.validate_transport(server_name)?;
            let client = match kind {
                McpTransportKind::Stdio => Arc::new(McpTransportClient::Stdio(Box::new(
                    McpStdioClient::connect(server_name.clone(), server_cfg).await?,
                ))),
                McpTransportKind::StreamableHttp => Arc::new(McpTransportClient::Http(
                    McpHttpClient::connect(server_name.clone(), server_cfg).await?,
                )),
            };

            let discovered = match client.list_tools().await {
                Ok(list) => list,
                Err(err) => {
                    client.shutdown().await;
                    manager.shutdown().await;
                    return Err(err);
                }
            };

            for tool in discovered {
                if !server_cfg.is_tool_allowed(&tool.name) {
                    continue;
                }
                if !seen_names.insert(tool.name.clone()) {
                    eprintln!(
                        "[lfm3-duplex/mcp] WARN: duplicate MCP tool name {:?} from server {:?}; overriding earlier registration",
                        tool.name, server_name
                    );
                }
                let side_effect =
                    classify_mcp_side_effect(&tool.name, server_cfg, tool.annotations.as_ref());
                let mode = server_cfg.effective_mode(&tool.name);
                let parameters_schema = tool
                    .input_schema
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                let spec = ToolSpec {
                    name: tool.name.clone(),
                    description: tool
                        .description
                        .filter(|d| !d.trim().is_empty())
                        .unwrap_or_else(|| format!("MCP tool {} ({})", tool.name, server_name)),
                    parameters_schema,
                    side_effect,
                    mode,
                };
                manager.tools.push(Arc::new(McpToolExecutor {
                    server_name: server_name.clone(),
                    remote_name: tool.name,
                    spec,
                    client: Arc::clone(&client),
                }));
            }

            manager.servers.push((server_name.clone(), client));
        }

        Ok(manager)
    }

    /// Loads `--mcp-config` from `path` and connects all enabled MCP servers.
    pub async fn connect_from_path(path: &Path) -> Result<Self> {
        let cfg = load_mcp_config(path)?;
        Self::connect_from_config(&cfg).await
    }

    pub fn server_count(&self) -> usize {
        self.servers.len()
    }

    pub fn discovered_tool_count(&self) -> usize {
        self.tools.len()
    }

    pub fn tools(&self) -> &[Arc<McpToolExecutor>] {
        &self.tools
    }

    /// Registers all discovered MCP tools into `registry`, returning the number of tools
    /// registered and warning if the total exceeds `MAX_FRONT_MODEL_TOOLS (12)`.
    pub fn register_into(&self, registry: &mut ToolRegistry) -> usize {
        for tool in &self.tools {
            registry.register(Arc::clone(tool) as Arc<dyn ToolExecutor>);
        }
        if registry.len() > MAX_FRONT_MODEL_TOOLS {
            eprintln!(
                "[lfm3-duplex/mcp] WARN: total tools ({}) after loading {} MCP server(s) exceeds Front model soft cap ({}); excess tools will be truncated",
                registry.len(),
                self.servers.len(),
                MAX_FRONT_MODEL_TOOLS,
            );
        }
        self.tools.len()
    }

    /// Gracefully shuts down all connected `stdio` MCP child processes to prevent zombies.
    pub async fn shutdown(&self) {
        for (_, client) in &self.servers {
            client.shutdown().await;
        }
    }

    /// Returns `true` when every managed `stdio` server child process has exited cleanly.
    pub async fn all_stdio_children_exited(&self) -> bool {
        for (_, client) in &self.servers {
            if let McpTransportClient::Stdio(stdio) = client.as_ref()
                && !stdio.child_has_exited().await
            {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        http_codec::{read_http_head_async, write_http_response_async},
        tool_runtime::MAX_TOOL_RESPONSE_CHARS,
    };
    use std::sync::atomic::AtomicUsize;
    use tokio::{
        io::{AsyncReadExt, BufReader as TokioBufReader},
        net::TcpListener as TokioTcpListener,
    };

    #[test]
    fn mcp_config_and_conservative_side_effect_classification_enforce_policy_precedence() {
        let raw = r#"{
            "mcpServers": {
                "local_stdio": {
                    "command": "python3",
                    "args": ["-u", "server.py"],
                    "allowed_tools": ["read_notes", "delete_note", "slow_report"],
                    "mode": "foreground",
                    "tool_modes": { "slow_report": "background" },
                    "tool_side_effects": { "slow_report": "read_only" }
                },
                "remote_http": {
                    "url": "http://127.0.0.1:9999/mcp",
                    "headers": { "X-Api-Key": "secret" },
                    "side_effect": "mutating"
                }
            }
        }"#;
        let cfg = parse_mcp_config_str(raw).expect("parse MCP config");
        assert_eq!(cfg.mcp_servers.len(), 2);

        let stdio = &cfg.mcp_servers["local_stdio"];
        assert_eq!(
            stdio.validate_transport("local_stdio").unwrap(),
            McpTransportKind::Stdio
        );
        assert!(stdio.is_tool_allowed("read_notes"));
        assert!(!stdio.is_tool_allowed("unlisted_tool"));
        assert_eq!(stdio.effective_mode("read_notes"), ToolExecMode::Foreground);
        assert_eq!(
            stdio.effective_mode("slow_report"),
            ToolExecMode::Background
        );

        // Conservative Side-effect gate mapping:
        // 1. readOnlyHint=true, destructiveHint=None -> ReadOnly
        assert_eq!(
            classify_mcp_side_effect(
                "read_notes",
                stdio,
                Some(&McpToolAnnotations {
                    read_only_hint: Some(true),
                    destructive_hint: None,
                    ..McpToolAnnotations::default()
                })
            ),
            ToolSideEffect::ReadOnly
        );
        // 2. readOnlyHint=true, destructiveHint=true -> conservatively Mutating!
        assert_eq!(
            classify_mcp_side_effect(
                "read_notes",
                stdio,
                Some(&McpToolAnnotations {
                    read_only_hint: Some(true),
                    destructive_hint: Some(true),
                    ..McpToolAnnotations::default()
                })
            ),
            ToolSideEffect::Mutating
        );
        // 3. Missing annotations or readOnlyHint=false -> conservatively Mutating!
        assert_eq!(
            classify_mcp_side_effect("delete_note", stdio, None),
            ToolSideEffect::Mutating
        );
        assert_eq!(
            classify_mcp_side_effect(
                "delete_note",
                stdio,
                Some(&McpToolAnnotations {
                    read_only_hint: Some(false),
                    destructive_hint: Some(false),
                    ..McpToolAnnotations::default()
                })
            ),
            ToolSideEffect::Mutating
        );
        // 4. Explicit tool_side_effects override wins over missing annotations.
        assert_eq!(
            classify_mcp_side_effect("slow_report", stdio, None),
            ToolSideEffect::ReadOnly
        );
        // 5. Server-wide explicit side_effect override wins over readOnlyHint=true.
        let http = &cfg.mcp_servers["remote_http"];
        assert_eq!(
            classify_mcp_side_effect(
                "any_tool",
                http,
                Some(&McpToolAnnotations {
                    read_only_hint: Some(true),
                    destructive_hint: Some(false),
                    ..McpToolAnnotations::default()
                })
            ),
            ToolSideEffect::Mutating
        );
    }

    #[tokio::test]
    async fn real_local_stdio_mcp_server_loopback_verifies_handshake_gate_modes_and_clean_exit() {
        let mock_py = r#"
import json, sys

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method")
    req_id = req.get("id")
    if method == "notifications/initialized":
        continue
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-stdio", "version": "1.0"}
            }
        }
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "stdio_lookup",
                        "description": "Fast read-only lookup",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"]
                        },
                        "annotations": {"readOnlyHint": True, "destructiveHint": False}
                    },
                    {
                        "name": "stdio_mutate",
                        "description": "Unannotated mutating tool",
                        "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}
                    },
                    {
                        "name": "stdio_deep_scan",
                        "description": "Slow background MCP tool",
                        "inputSchema": {"type": "object", "properties": {"topic": {"type": "string"}}},
                        "annotations": {"readOnlyHint": True}
                    }
                ]
            }
        }
    elif method == "tools/call":
        params = req.get("params", {})
        name = params.get("name")
        args = params.get("arguments", {})
        if name == "stdio_lookup":
            city = args.get("city", "")
            text = f"城市={city} 晴朗 22°C " + ("详细播报" * 70)
        elif name == "stdio_deep_scan":
            text = f"深度扫描完成:{args.get('topic', '')}"
        else:
            text = f"mutated:{args.get('id', '')}"
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": text}],
                "isError": False
            }
        }
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "not found"}}
    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
    sys.stdout.flush()
"#;

        let mut tool_modes = BTreeMap::new();
        tool_modes.insert("stdio_deep_scan".to_string(), ToolExecMode::Background);
        let mut servers = BTreeMap::new();
        servers.insert(
            "mock_stdio".to_string(),
            McpServerConfig {
                command: Some("python3".to_string()),
                args: vec!["-u".to_string(), "-c".to_string(), mock_py.to_string()],
                tool_modes,
                ..McpServerConfig::default()
            },
        );
        let cfg = McpConfig {
            mcp_servers: servers,
        };

        let manager = McpClientManager::connect_from_config(&cfg)
            .await
            .expect("connect mock stdio MCP server");
        assert_eq!(manager.server_count(), 1);
        assert_eq!(manager.discovered_tool_count(), 3);

        let mut registry = ToolRegistry::with_builtins();
        let added = manager.register_into(&mut registry);
        assert_eq!(added, 3);

        // Verify conservative Side-effect gate classification & modes.
        let lookup = registry.get("stdio_lookup").expect("stdio_lookup");
        assert_eq!(lookup.spec().side_effect, ToolSideEffect::ReadOnly);
        assert_eq!(lookup.spec().mode, ToolExecMode::Foreground);

        let mutate = registry.get("stdio_mutate").expect("stdio_mutate");
        assert_eq!(mutate.spec().side_effect, ToolSideEffect::Mutating);
        assert_eq!(mutate.spec().mode, ToolExecMode::Foreground);

        let deep = registry.get("stdio_deep_scan").expect("stdio_deep_scan");
        assert_eq!(deep.spec().side_effect, ToolSideEffect::ReadOnly);
        assert_eq!(deep.spec().mode, ToolExecMode::Background);

        // Foreground call + <= 200 char host-side trimming.
        let mut args = BTreeMap::new();
        args.insert("city".into(), "成都".into());
        let out = lookup.invoke(args).await.expect("invoke stdio_lookup");
        assert!(out.starts_with("城市=成都 晴朗 22°C"));
        assert_eq!(out.chars().count(), MAX_TOOL_RESPONSE_CHARS);
        assert!(out.ends_with('…'));

        // Background-configured tool executes cleanly when invoked.
        let mut bg_args = BTreeMap::new();
        bg_args.insert("topic".into(), "全双工架构".into());
        let bg_out = deep.invoke(bg_args).await.expect("invoke stdio_deep_scan");
        assert_eq!(bg_out, "深度扫描完成:全双工架构");

        // Graceful shutdown guarantees child process exits with zero zombies.
        manager.shutdown().await;
        assert!(
            manager.all_stdio_children_exited().await,
            "stdio MCP child process must exit cleanly without leaving zombies"
        );
    }

    #[tokio::test]
    async fn real_local_streamable_http_mcp_loopback_verifies_json_sse_session_id_whitelist_and_12_cap()
     {
        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_session_headers = Arc::new(AtomicUsize::new(0));
        let seen_custom_headers = Arc::new(AtomicUsize::new(0));
        let seen_sid_clone = Arc::clone(&seen_session_headers);
        let seen_custom_clone = Arc::clone(&seen_custom_headers);

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let seen_sid = Arc::clone(&seen_sid_clone);
                let seen_custom = Arc::clone(&seen_custom_clone);
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = TokioBufReader::new(read_half);
                    let Ok(Some(head)) = read_http_head_async(&mut reader, 16 * 1024).await else {
                        return;
                    };
                    if head.headers.get("x-test-token").map(String::as_str) == Some("wave3-ok") {
                        seen_custom.fetch_add(1, Ordering::AcqRel);
                    }
                    let got_sid = head.headers.get("mcp-session-id").map(String::as_str);
                    if got_sid == Some("sess-wave3-42") {
                        seen_sid.fetch_add(1, Ordering::AcqRel);
                    }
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
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    let req_id = req.get("id").and_then(Value::as_u64);

                    match method {
                        "initialize" => {
                            let resp = json!({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "protocolVersion": "2025-03-26",
                                    "capabilities": {"tools": {}},
                                    "serverInfo": {"name": "mock-http", "version": "1.0"}
                                }
                            });
                            let body_bytes = serde_json::to_vec(&resp).unwrap();
                            let raw_http = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-wave3-42\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body_bytes.len()
                            );
                            let _ = write_half.write_all(raw_http.as_bytes()).await;
                            let _ = write_half.write_all(&body_bytes).await;
                            let _ = write_half.flush().await;
                        }
                        "notifications/initialized" => {
                            let _ = write_http_response_async(
                                &mut write_half,
                                202,
                                "Accepted",
                                "text/plain",
                                "no-store",
                                b"",
                            )
                            .await;
                        }
                        "tools/list" => {
                            let mut tools = Vec::new();
                            for i in 1..=15 {
                                tools.push(json!({
                                    "name": format!("http_tool_{i:02}"),
                                    "description": format!("HTTP tool {i}"),
                                    "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}},
                                    "annotations": {"readOnlyHint": true, "destructiveHint": false}
                                }));
                            }
                            tools.push(json!({
                                "name": "blocked_tool",
                                "description": "Must be filtered by allowed_tools",
                                "inputSchema": {"type": "object", "properties": {}},
                                "annotations": {"readOnlyHint": true}
                            }));
                            let resp = json!({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": { "tools": tools }
                            });
                            let body_bytes = serde_json::to_vec(&resp).unwrap();
                            let _ = write_http_response_async(
                                &mut write_half,
                                200,
                                "OK",
                                "application/json",
                                "no-store",
                                &body_bytes,
                            )
                            .await;
                        }
                        "tools/call" => {
                            let params = req.get("params").cloned().unwrap_or(Value::Null);
                            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                            let q = params
                                .get("arguments")
                                .and_then(|a| a.get("q"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if name == "http_tool_02" {
                                // Return Streamable HTTP `text/event-stream` (SSE) response!
                                let sse = format!(
                                    ": keepalive\n\nevent: message\ndata: {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{{\"progress\":50}}}}\n\nevent: message\ndata: {{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"SSE结果:{q}\"}}],\"isError\":false}}}}\n\n",
                                    req_id.unwrap_or(0)
                                );
                                let _ = write_http_response_async(
                                    &mut write_half,
                                    200,
                                    "OK",
                                    "text/event-stream",
                                    "no-store",
                                    sse.as_bytes(),
                                )
                                .await;
                            } else {
                                // Return direct `application/json` response.
                                let resp = json!({
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "result": {
                                        "content": [{"type": "text", "text": format!("JSON结果:{q}")}],
                                        "isError": false
                                    }
                                });
                                let body_bytes = serde_json::to_vec(&resp).unwrap();
                                let _ = write_http_response_async(
                                    &mut write_half,
                                    200,
                                    "OK",
                                    "application/json",
                                    "no-store",
                                    &body_bytes,
                                )
                                .await;
                            }
                        }
                        _ => {}
                    }
                });
            }
        });

        let allowed: Vec<String> = (1..=14).map(|i| format!("http_tool_{i:02}")).collect();
        let mut headers = BTreeMap::new();
        headers.insert("X-Test-Token".to_string(), "wave3-ok".to_string());
        let mut servers = BTreeMap::new();
        servers.insert(
            "mock_http".to_string(),
            McpServerConfig {
                url: Some(format!("http://{addr}/mcp")),
                headers,
                allowed_tools: Some(allowed),
                ..McpServerConfig::default()
            },
        );
        let cfg = McpConfig {
            mcp_servers: servers,
        };

        let manager = McpClientManager::connect_from_config(&cfg)
            .await
            .expect("connect mock HTTP MCP server");
        assert_eq!(manager.server_count(), 1);
        // 16 advertised -> filtered by allowed_tools (14 allowed, blocked_tool & http_tool_15 excluded).
        assert_eq!(manager.discovered_tool_count(), 14);

        let mut registry = ToolRegistry::with_builtins();
        manager.register_into(&mut registry);
        assert!(registry.get("blocked_tool").is_none());
        assert!(registry.get("http_tool_15").is_none());
        assert!(registry.get("http_tool_01").is_some());
        assert!(registry.get("http_tool_02").is_some());
        // <= 12 soft cap for Front model strictly enforced!
        assert_eq!(registry.front_model_tool_count(), MAX_FRONT_MODEL_TOOLS);
        assert_eq!(registry.specs_for_front_model().len(), 12);

        // 1. Direct `application/json` call.
        let mut args1 = BTreeMap::new();
        args1.insert("q".into(), "天气".into());
        let json_out = registry
            .get("http_tool_01")
            .unwrap()
            .invoke(args1)
            .await
            .expect("JSON tool call");
        assert_eq!(json_out, "JSON结果:天气");

        // 2. `text/event-stream` (SSE) call.
        let mut args2 = BTreeMap::new();
        args2.insert("q".into(), "股票".into());
        let sse_out = registry
            .get("http_tool_02")
            .unwrap()
            .invoke(args2)
            .await
            .expect("SSE tool call");
        assert_eq!(sse_out, "SSE结果:股票");

        // Verify `Mcp-Session-Id` was propagated on notifications/initialized, tools/list, and both tools/call (>= 4 requests).
        assert!(
            seen_session_headers.load(Ordering::Acquire) >= 4,
            "expected Mcp-Session-Id propagated on post-initialize requests, got {}",
            seen_session_headers.load(Ordering::Acquire)
        );
        // Verify custom header propagated on all requests (>= 5).
        assert!(
            seen_custom_headers.load(Ordering::Acquire) >= 5,
            "expected custom header propagated on all requests"
        );

        server_task.abort();
    }

    #[test]
    fn mcp_sse_parser_argument_coercion_and_invalid_transport_errors_behave_deterministically() {
        // Multi-line SSE data payload with comment and unrelated id before matching id=7.
        let sse = ": ping\n\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"ignored\":true}}\n\ndata: {\"jsonrpc\":\"2.0\",\ndata: \"id\":7,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"分段1\"},{\"type\":\"text\",\"text\":\"分段2\"}]}}\n\n";
        let msg = parse_sse_jsonrpc_response(sse, 7).expect("parse multi-line SSE");
        let res = unwrap_jsonrpc_result(&msg, "tools/call").unwrap();
        assert_eq!(extract_mcp_call_content(&res).unwrap(), "分段1\n分段2");

        // isError=true surfaces clean Err.
        let err_val = json!({"content": [{"type": "text", "text": "权限不足"}], "isError": true});
        let err = extract_mcp_call_content(&err_val).unwrap_err();
        assert!(err.to_string().contains("权限不足"));

        // Argument coercion respects schema string type vs JSON number/bool.
        let schema = json!({
            "type": "object",
            "properties": {
                "zip": {"type": "string"},
                "limit": {"type": "integer"},
                "dry_run": {"type": "boolean"}
            }
        });
        let mut args = BTreeMap::new();
        args.insert("zip".into(), "010000".into());
        args.insert("limit".into(), "15".into());
        args.insert("dry_run".into(), "true".into());
        let coerced = coerce_mcp_arguments(&args, &schema);
        assert_eq!(coerced["zip"], json!("010000"));
        assert_eq!(coerced["limit"], json!(15));
        assert_eq!(coerced["dry_run"], json!(true));

        // Invalid transport configs (both or neither) fail cleanly.
        assert!(parse_mcp_config_str(r#"{"mcpServers":{"bad":{}}}"#).is_err());
        assert!(
            parse_mcp_config_str(
                r#"{"mcpServers":{"both":{"command":"python3","url":"http://127.0.0.1:9999"}}}"#
            )
            .is_err()
        );
    }
}
