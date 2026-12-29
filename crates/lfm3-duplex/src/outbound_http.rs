//! Crate-private outbound HTTP transport deep module for `lfm3-duplex` (Issue #140).
//!
//! Centralizes all outbound `ureq 2.12` traffic behind one shared persistent connection pool so
//! local Magpie (`127.0.0.1:3425`) and Streamable HTTP MCP servers reuse HTTP/1.1 keep-alive
//! sockets instead of constructing a fresh `ureq::AgentBuilder` per request:
//! - Shared persistent [`OutboundHttpClient`] (`OnceLock<OutboundHttpClient>`) with raised
//!   per-host idle connection capacity and bounded connect timeout;
//! - Single Bearer API key resolution chain: explicit config -> `LFM3_BACKEND_API_KEY` ->
//!   `MAGPIE_API_KEY` -> `OPENAI_API_KEY`;
//! - Single `/chat/completions` URL normalizer;
//! - Unified non-streaming JSON (`post_json`), raw status/header/body (`post_json_raw`, e.g. for
//!   MCP `Mcp-Session-Id` & `Content-Type` inspection), and streaming SSE (`post_sse_lines`)
//!   execution inside `tokio::task::spawn_blocking` with consistent timeout, status, and transport
//!   error mapping.

use std::{
    collections::BTreeMap,
    fmt,
    io::{BufRead, BufReader, ErrorKind},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use serde_json::Value;
use tokio::sync::mpsc as tokio_mpsc;

use crate::{error::DuplexError, tool_runtime::trim_tool_response};

/// Canonical environment-variable fallback order for OpenAI-compatible Bearer credentials.
pub(crate) const BEARER_API_KEY_ENV_VARS: [&str; 3] =
    ["LFM3_BACKEND_API_KEY", "MAGPIE_API_KEY", "OPENAI_API_KEY"];

const SHARED_MAX_IDLE_CONNECTIONS: usize = 64;
const SHARED_MAX_IDLE_CONNECTIONS_PER_HOST: usize = 16;
const SHARED_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

static SHARED_CLIENT: OnceLock<OutboundHttpClient> = OnceLock::new();

/// Resolves an optional Bearer API key from explicit config first, falling back to
/// `LFM3_BACKEND_API_KEY` -> `MAGPIE_API_KEY` -> `OPENAI_API_KEY`.
pub(crate) fn resolve_bearer_api_key(explicit: Option<&str>) -> Option<String> {
    resolve_bearer_api_key_with(explicit, |var| std::env::var(var).ok())
}

/// Pure env-lookup seam for deterministic verification of the Bearer credential precedence chain.
pub(crate) fn resolve_bearer_api_key_with<F>(
    explicit: Option<&str>,
    mut lookup_env: F,
) -> Option<String>
where
    F: FnMut(&str) -> Option<String>,
{
    if let Some(key) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(key.to_string());
    }
    for var in BEARER_API_KEY_ENV_VARS {
        if let Some(val) = lookup_env(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Normalizes an OpenAI-compatible base URL into its `/chat/completions` endpoint URL.
pub(crate) fn normalize_chat_completions_url(base_url: &str) -> String {
    let base = base_url.trim().trim_end_matches('/');
    if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    }
}

/// Outbound JSON POST request specification shared by non-streaming, raw, and SSE calls.
#[derive(Clone, Debug)]
pub(crate) struct JsonPostRequest {
    pub(crate) url: String,
    pub(crate) body: Value,
    pub(crate) bearer_token: Option<String>,
    pub(crate) headers: BTreeMap<String, String>,
    pub(crate) timeout: Duration,
    /// Optional grace margin added to the underlying `ureq` socket deadline so outer async
    /// timeout enforcement classifies deadline expiry deterministically while `ureq` still reaps
    /// the socket.
    pub(crate) socket_grace: Duration,
}

impl JsonPostRequest {
    pub(crate) fn new(url: impl Into<String>, body: Value, timeout: Duration) -> Self {
        Self {
            url: url.into(),
            body,
            bearer_token: None,
            headers: BTreeMap::new(),
            timeout,
            socket_grace: Duration::ZERO,
        }
    }

    pub(crate) fn with_bearer_token(mut self, token: Option<String>) -> Self {
        self.bearer_token = token
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        self
    }

    pub(crate) fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    pub(crate) fn with_headers(
        mut self,
        headers: impl IntoIterator<Item = (String, String)>,
    ) -> Self {
        self.headers.extend(headers);
        self
    }

    pub(crate) fn with_socket_grace(mut self, grace: Duration) -> Self {
        self.socket_grace = grace;
        self
    }

    fn has_header_ignore_ascii_case(&self, target: &str) -> bool {
        self.headers
            .keys()
            .any(|name| name.eq_ignore_ascii_case(target))
    }

    fn build_ureq_request(
        &self,
        agent: &ureq::Agent,
        default_accept: Option<&str>,
    ) -> ureq::Request {
        let mut req = agent
            .post(&self.url)
            .timeout(self.timeout.saturating_add(self.socket_grace));

        if !self.has_header_ignore_ascii_case("content-type") {
            req = req.set("Content-Type", "application/json");
        }
        if let Some(accept) = default_accept
            && !self.has_header_ignore_ascii_case("accept")
        {
            req = req.set("Accept", accept);
        }
        if let Some(ref token) = self.bearer_token
            && !self.has_header_ignore_ascii_case("authorization")
        {
            req = req.set("Authorization", &format!("Bearer {token}"));
        }
        for (name, value) in &self.headers {
            req = req.set(name, value);
        }
        req
    }
}

/// Captured HTTP response metadata and body returned by [`OutboundHttpClient::post_json_raw`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawHttpResponse {
    pub(crate) status: u16,
    headers: BTreeMap<String, String>,
    pub(crate) body: String,
}

impl RawHttpResponse {
    /// Performs a case-insensitive header lookup on the captured HTTP response headers.
    pub(crate) fn header(&self, name: &str) -> Option<&str> {
        let needle = name.to_ascii_lowercase();
        self.headers.get(&needle).map(String::as_str)
    }

    /// Parses the captured response body as JSON.
    pub(crate) fn parse_json(&self) -> std::result::Result<Value, OutboundHttpError> {
        serde_json::from_str(&self.body).map_err(|e| OutboundHttpError::InvalidJson(e.to_string()))
    }
}

/// Structured outbound HTTP failure produced by [`OutboundHttpClient`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OutboundHttpError {
    Status { status: u16, body: String },
    Timeout { timeout_ms: u64, detail: String },
    Transport(String),
    ReadBody(String),
    InvalidJson(String),
    WorkerJoin(String),
}

impl OutboundHttpError {
    /// Maps this structured transport error into a contextual [`DuplexError::Protocol`].
    pub(crate) fn into_duplex_error(self, context: &str) -> DuplexError {
        match self {
            Self::Status { status, body } => DuplexError::Protocol(format!(
                "{context} HTTP {status}: {}",
                trim_tool_response(&body)
            )),
            Self::Timeout { timeout_ms, .. } => {
                DuplexError::Protocol(format!("{context} timed out after {timeout_ms}ms"))
            }
            Self::Transport(msg) => {
                DuplexError::Protocol(format!("{context} transport error: {msg}"))
            }
            Self::ReadBody(msg) => {
                DuplexError::Protocol(format!("{context} read body failed: {msg}"))
            }
            Self::InvalidJson(msg) => {
                DuplexError::Protocol(format!("{context} invalid JSON: {msg}"))
            }
            Self::WorkerJoin(msg) => {
                DuplexError::Protocol(format!("{context} worker join error: {msg}"))
            }
        }
    }
}

impl fmt::Display for OutboundHttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Status { status, body } => {
                write!(f, "HTTP {status}: {}", trim_tool_response(body))
            }
            Self::Timeout { timeout_ms, detail } => {
                write!(f, "timed out after {timeout_ms}ms ({detail})")
            }
            Self::Transport(msg) => write!(f, "transport error: {msg}"),
            Self::ReadBody(msg) => write!(f, "read body failed: {msg}"),
            Self::InvalidJson(msg) => write!(f, "invalid JSON: {msg}"),
            Self::WorkerJoin(msg) => write!(f, "worker join error: {msg}"),
        }
    }
}

impl std::error::Error for OutboundHttpError {}

fn is_ureq_transport_timeout(transport: &ureq::Transport) -> bool {
    if transport.kind() == ureq::ErrorKind::Io
        && let Some(io_err) = std::error::Error::source(transport)
            .and_then(|src| src.downcast_ref::<std::io::Error>())
        && matches!(io_err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock)
    {
        return true;
    }
    let msg = transport.to_string().to_ascii_lowercase();
    msg.contains("timed out") || msg.contains("timeout")
}

fn map_ureq_error(err: ureq::Error, timeout: Duration) -> OutboundHttpError {
    match err {
        ureq::Error::Status(status, resp) => {
            let body = resp.into_string().unwrap_or_default();
            OutboundHttpError::Status { status, body }
        }
        ureq::Error::Transport(transport) => {
            if is_ureq_transport_timeout(&transport) {
                OutboundHttpError::Timeout {
                    timeout_ms: timeout.as_millis() as u64,
                    detail: transport.to_string(),
                }
            } else {
                OutboundHttpError::Transport(transport.to_string())
            }
        }
    }
}

/// Shared persistent outbound HTTP client backed by a single pooled `ureq::Agent`.
///
/// Cloning is cheap (`Arc` inside `ureq::Agent`) and preserves the shared connection pool.
#[derive(Clone, Debug)]
pub(crate) struct OutboundHttpClient {
    agent: ureq::Agent,
}

impl OutboundHttpClient {
    /// Returns the process-wide shared outbound HTTP client and persistent connection pool.
    pub(crate) fn shared() -> &'static Self {
        SHARED_CLIENT.get_or_init(Self::new)
    }

    /// Creates a new pooled `ureq::Agent` client with the standard `lfm3-duplex` pool settings.
    pub(crate) fn new() -> Self {
        let agent = ureq::AgentBuilder::new()
            .max_idle_connections(SHARED_MAX_IDLE_CONNECTIONS)
            .max_idle_connections_per_host(SHARED_MAX_IDLE_CONNECTIONS_PER_HOST)
            .timeout_connect(SHARED_CONNECT_TIMEOUT)
            .build();
        Self { agent }
    }

    /// Sends a JSON POST request inside `tokio::task::spawn_blocking` and returns the status,
    /// response headers, and raw UTF-8 body while enforcing `request.timeout`.
    pub(crate) async fn post_json_raw(
        &self,
        request: JsonPostRequest,
    ) -> std::result::Result<RawHttpResponse, OutboundHttpError> {
        let agent = self.agent.clone();
        let timeout = request.timeout;

        let blocking = tokio::task::spawn_blocking(move || {
            let ureq_req = request.build_ureq_request(&agent, None);
            let resp = ureq_req
                .send_json(request.body)
                .map_err(|err| map_ureq_error(err, timeout))?;

            let status = resp.status();
            let mut headers = BTreeMap::new();
            for name in resp.headers_names() {
                if let Some(val) = resp.header(&name) {
                    headers.insert(name.to_ascii_lowercase(), val.to_string());
                }
            }
            let body = resp.into_string().map_err(|err| {
                if matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
                    OutboundHttpError::Timeout {
                        timeout_ms: timeout.as_millis() as u64,
                        detail: err.to_string(),
                    }
                } else {
                    OutboundHttpError::ReadBody(err.to_string())
                }
            })?;

            Ok(RawHttpResponse {
                status,
                headers,
                body,
            })
        });

        match tokio::time::timeout(timeout, blocking).await {
            Ok(Ok(res)) => res,
            Ok(Err(join_err)) => Err(OutboundHttpError::WorkerJoin(join_err.to_string())),
            Err(_) => Err(OutboundHttpError::Timeout {
                timeout_ms: timeout.as_millis() as u64,
                detail: "request deadline elapsed".to_string(),
            }),
        }
    }

    /// Sends a JSON POST request and parses the UTF-8 response body as JSON.
    pub(crate) async fn post_json(
        &self,
        request: JsonPostRequest,
    ) -> std::result::Result<Value, OutboundHttpError> {
        self.post_json_raw(request).await?.parse_json()
    }

    /// Starts a streaming SSE POST request inside `tokio::task::spawn_blocking`, forwarding raw
    /// lines over an unbounded channel until EOF, error, receiver drop, or `cancel_flag`.
    pub(crate) fn post_sse_lines(
        &self,
        request: JsonPostRequest,
        cancel_flag: Arc<AtomicBool>,
    ) -> tokio_mpsc::UnboundedReceiver<std::result::Result<String, OutboundHttpError>> {
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        let agent = self.agent.clone();

        tokio::task::spawn_blocking(move || {
            if cancel_flag.load(Ordering::Acquire) || tx.is_closed() {
                return;
            }
            let timeout = request.timeout;
            let ureq_req = request.build_ureq_request(&agent, Some("text/event-stream"));
            let resp = match ureq_req.send_json(request.body) {
                Ok(r) => r,
                Err(err) => {
                    if !cancel_flag.load(Ordering::Acquire) && !tx.is_closed() {
                        let _ = tx.send(Err(map_ureq_error(err, timeout)));
                    }
                    return;
                }
            };

            if cancel_flag.load(Ordering::Acquire) || tx.is_closed() {
                return;
            }

            let mut reader = BufReader::new(resp.into_reader());
            let mut line_buf = String::new();
            loop {
                if cancel_flag.load(Ordering::Acquire) || tx.is_closed() {
                    return;
                }
                line_buf.clear();
                match reader.read_line(&mut line_buf) {
                    Ok(0) => return,
                    Ok(_) => {
                        if cancel_flag.load(Ordering::Acquire) || tx.is_closed() {
                            return;
                        }
                        if tx.send(Ok(std::mem::take(&mut line_buf))).is_err() {
                            return;
                        }
                    }
                    Err(err) => {
                        if cancel_flag.load(Ordering::Acquire) || tx.is_closed() {
                            return;
                        }
                        let mapped =
                            if matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
                                OutboundHttpError::Timeout {
                                    timeout_ms: timeout.as_millis() as u64,
                                    detail: err.to_string(),
                                }
                            } else {
                                OutboundHttpError::ReadBody(err.to_string())
                            };
                        let _ = tx.send(Err(mapped));
                        return;
                    }
                }
            }
        });

        rx
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::{Mutex, atomic::AtomicUsize},
    };

    use serde_json::json;

    use crate::{
        background_tasks::BackendDelegationConfig, model_escalation::ModelEscalationConfig,
    };

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvGuard {
        saved: Vec<(&'static str, Option<String>)>,
    }

    impl EnvGuard {
        fn set(entries: &[(&'static str, Option<&str>)]) -> Self {
            let mut saved = Vec::with_capacity(entries.len());
            for &(key, val) in entries {
                saved.push((key, std::env::var(key).ok()));
                // SAFETY: serialized across tests in this process via `ENV_LOCK`.
                unsafe {
                    match val {
                        Some(v) => std::env::set_var(key, v),
                        None => std::env::remove_var(key),
                    }
                }
            }
            Self { saved }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (key, prev) in self.saved.drain(..) {
                // SAFETY: serialized across tests in this process via `ENV_LOCK`.
                unsafe {
                    match prev {
                        Some(v) => std::env::set_var(key, v),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    fn read_one_http_request(stream: &mut std::net::TcpStream) -> Option<(String, String)> {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 1024];
        let mut header_end = None;
        while header_end.is_none() {
            let n = stream.read(&mut tmp).ok()?;
            if n == 0 {
                return None;
            }
            buf.extend_from_slice(&tmp[..n]);
            header_end = buf.windows(4).position(|w| w == b"\r\n\r\n");
        }
        let end = header_end?;
        let head = String::from_utf8_lossy(&buf[..end]).into_owned();
        let content_len = head
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                k.eq_ignore_ascii_case("content-length")
                    .then(|| v.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        while buf.len() < end + 4 + content_len {
            let n = stream.read(&mut tmp).ok()?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let body = String::from_utf8_lossy(&buf[end + 4..end + 4 + content_len]).into_owned();
        Some((head, body))
    }

    #[test]
    fn bearer_api_key_precedence_chain_and_config_parity_for_lfm3_backend_key() {
        // 1. Pure lookup seam tests complete precedence order without touching process env.
        let env_all = |k: &str| match k {
            "LFM3_BACKEND_API_KEY" => Some("  lfm3-key  ".to_string()),
            "MAGPIE_API_KEY" => Some("magpie-key".to_string()),
            "OPENAI_API_KEY" => Some("openai-key".to_string()),
            _ => None,
        };
        assert_eq!(
            resolve_bearer_api_key_with(Some(" explicit-key "), env_all).as_deref(),
            Some("explicit-key")
        );
        assert_eq!(
            resolve_bearer_api_key_with(Some("   "), env_all).as_deref(),
            Some("lfm3-key")
        );
        assert_eq!(
            resolve_bearer_api_key_with(None, |k| match k {
                "LFM3_BACKEND_API_KEY" => Some("   ".to_string()),
                "MAGPIE_API_KEY" => Some("magpie-only".to_string()),
                "OPENAI_API_KEY" => Some("openai-key".to_string()),
                _ => None,
            })
            .as_deref(),
            Some("magpie-only")
        );
        assert_eq!(
            resolve_bearer_api_key_with(None, |k| match k {
                "OPENAI_API_KEY" => Some("openai-fallback".to_string()),
                _ => None,
            })
            .as_deref(),
            Some("openai-fallback")
        );
        assert_eq!(resolve_bearer_api_key_with(None, |_| None), None);

        // 2. End-to-end process-env regression: when ONLY `LFM3_BACKEND_API_KEY` is set,
        //    both `ModelEscalationConfig` and `BackendDelegationConfig` resolve the exact same key.
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = EnvGuard::set(&[
            ("LFM3_BACKEND_API_KEY", Some("lfm3-shared-secret")),
            ("MAGPIE_API_KEY", None),
            ("OPENAI_API_KEY", None),
        ]);
        let backend_cfg = BackendDelegationConfig::default();
        let escalation_cfg = ModelEscalationConfig::default();
        assert_eq!(
            backend_cfg.effective_api_key().as_deref(),
            Some("lfm3-shared-secret")
        );
        assert_eq!(
            escalation_cfg.effective_api_key().as_deref(),
            Some("lfm3-shared-secret")
        );
        assert_eq!(
            backend_cfg.effective_api_key(),
            escalation_cfg.effective_api_key()
        );
    }

    #[test]
    fn chat_completions_url_normalization_is_consistent_across_configs() {
        assert_eq!(
            normalize_chat_completions_url("http://127.0.0.1:3425/v1"),
            "http://127.0.0.1:3425/v1/chat/completions"
        );
        assert_eq!(
            normalize_chat_completions_url("  http://127.0.0.1:3425/v1///  "),
            "http://127.0.0.1:3425/v1/chat/completions"
        );
        assert_eq!(
            normalize_chat_completions_url("http://127.0.0.1:3425/v1/chat/completions/"),
            "http://127.0.0.1:3425/v1/chat/completions"
        );

        let backend = BackendDelegationConfig {
            base_url: "http://127.0.0.1:3425/v1/".into(),
            ..BackendDelegationConfig::default()
        };
        let escalation = ModelEscalationConfig {
            base_url: "http://127.0.0.1:3425/v1/".into(),
            ..ModelEscalationConfig::default()
        };
        assert_eq!(
            backend.chat_completions_url(),
            escalation.chat_completions_url()
        );
    }

    #[tokio::test]
    async fn loopback_post_json_reuses_keepalive_connection_and_maps_status_and_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let accept_count = Arc::new(AtomicUsize::new(0));
        let accept_count_srv = Arc::clone(&accept_count);

        let server = std::thread::spawn(move || {
            // Connection 1: serve 3 keep-alive JSON requests on the SAME TCP socket.
            {
                let (mut stream, _) = listener.accept().unwrap();
                accept_count_srv.fetch_add(1, Ordering::AcqRel);
                for seq in 1..=3usize {
                    let (head, body) = read_one_http_request(&mut stream)
                        .expect("expected pipelined/reused HTTP request");
                    assert!(
                        head.contains("Authorization: Bearer pool-secret"),
                        "missing Bearer token on request {seq}: {head}"
                    );
                    let req_json: Value = serde_json::from_str(&body).unwrap();
                    let reply = json!({"ok": true, "seq": seq, "echo": req_json["seq"]});
                    let reply_bytes = serde_json::to_vec(&reply).unwrap();
                    let raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: keep-alive\r\nContent-Length: {}\r\n\r\n",
                        reply_bytes.len()
                    );
                    stream.write_all(raw.as_bytes()).unwrap();
                    stream.write_all(&reply_bytes).unwrap();
                    stream.flush().unwrap();
                }
                // Request 4 on the same keep-alive socket returns HTTP 502.
                let _ = read_one_http_request(&mut stream).expect("expected 4th request");
                let err_body = b"upstream bad gateway";
                let raw = format!(
                    "HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                    err_body.len()
                );
                stream.write_all(raw.as_bytes()).unwrap();
                stream.write_all(err_body).unwrap();
                stream.flush().unwrap();
            }

            // Connection 2: intentionally stalls longer than client timeout.
            {
                let (mut stream, _) = listener.accept().unwrap();
                accept_count_srv.fetch_add(1, Ordering::AcqRel);
                let _ = read_one_http_request(&mut stream);
                std::thread::sleep(Duration::from_millis(600));
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                );
            }
        });

        let client = OutboundHttpClient::new();
        let url = format!("http://{addr}/v1/chat/completions");

        // 1. Three sequential JSON POSTs reuse the exact same keep-alive TCP connection.
        for seq in 1..=3usize {
            let resp = client
                .post_json(
                    JsonPostRequest::new(&url, json!({"seq": seq}), Duration::from_secs(2))
                        .with_bearer_token(Some("pool-secret".to_string())),
                )
                .await
                .expect("pooled JSON request should succeed");
            assert_eq!(resp["ok"], json!(true));
            assert_eq!(resp["seq"], json!(seq));
            assert_eq!(resp["echo"], json!(seq));
        }
        assert_eq!(
            accept_count.load(Ordering::Acquire),
            1,
            "all 3 sequential requests must reuse 1 pooled TCP connection"
        );

        // 2. Non-2xx status maps to `OutboundHttpError::Status` and contextual `DuplexError`.
        let status_err = client
            .post_json(
                JsonPostRequest::new(&url, json!({"seq": 4}), Duration::from_secs(2))
                    .with_bearer_token(Some("pool-secret".to_string())),
            )
            .await
            .unwrap_err();
        assert!(matches!(
            status_err,
            OutboundHttpError::Status { status: 502, ref body } if body.contains("bad gateway")
        ));
        let duplex_msg = status_err.into_duplex_error("backend").to_string();
        assert!(duplex_msg.contains("backend HTTP 502"));

        // 3. Stalled server maps to `OutboundHttpError::Timeout` within bounded deadline.
        let t0 = std::time::Instant::now();
        let timeout_err = client
            .post_json(JsonPostRequest::new(
                &url,
                json!({"slow": true}),
                Duration::from_millis(120),
            ))
            .await
            .unwrap_err();
        assert!(
            matches!(timeout_err, OutboundHttpError::Timeout { .. }),
            "expected Timeout error, got {timeout_err:?}"
        );
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "timeout must return promptly, elapsed={:?}",
            t0.elapsed()
        );

        // 4. Unreachable closed port maps to `OutboundHttpError::Transport`.
        let dead_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_addr = dead_listener.local_addr().unwrap();
        drop(dead_listener);
        let transport_err = client
            .post_json(JsonPostRequest::new(
                format!("http://{dead_addr}/v1/chat/completions"),
                json!({"ping": true}),
                Duration::from_secs(1),
            ))
            .await
            .unwrap_err();
        assert!(
            matches!(transport_err, OutboundHttpError::Transport(_)),
            "expected Transport error for closed port, got {transport_err:?}"
        );

        server.join().unwrap();
    }

    #[tokio::test]
    async fn loopback_post_json_raw_preserves_custom_headers_and_mcp_session_id() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let (head1, _) = read_one_http_request(&mut stream).unwrap();
            assert!(head1.contains("X-Custom-Header: custom-val"));
            assert!(head1.contains("Accept: application/json, text/event-stream"));
            let b1 = br#"{"jsonrpc":"2.0","id":1,"result":{"ok":true}}"#;
            let raw1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-abc-99\r\nConnection: keep-alive\r\nContent-Length: {}\r\n\r\n",
                b1.len()
            );
            stream.write_all(raw1.as_bytes()).unwrap();
            stream.write_all(b1).unwrap();
            stream.flush().unwrap();

            let (head2, _) = read_one_http_request(&mut stream).unwrap();
            assert!(
                head2.contains("Mcp-Session-Id: sess-abc-99"),
                "second request must echo Mcp-Session-Id: {head2}"
            );
            let b2 = br#"{"jsonrpc":"2.0","id":2,"result":{"session":"kept"}}"#;
            let raw2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                b2.len()
            );
            stream.write_all(raw2.as_bytes()).unwrap();
            stream.write_all(b2).unwrap();
            stream.flush().unwrap();
        });

        let client = OutboundHttpClient::new();
        let url = format!("http://{addr}/mcp");

        let resp1 = client
            .post_json_raw(
                JsonPostRequest::new(&url, json!({"id": 1}), Duration::from_secs(2))
                    .with_header("Accept", "application/json, text/event-stream")
                    .with_header("X-Custom-Header", "custom-val"),
            )
            .await
            .unwrap();
        assert_eq!(resp1.status, 200);
        assert_eq!(resp1.header("Mcp-Session-Id"), Some("sess-abc-99"));
        assert_eq!(resp1.header("mcp-session-id"), Some("sess-abc-99"));
        assert_eq!(resp1.header("content-type"), Some("application/json"));

        let sid = resp1.header("Mcp-Session-Id").unwrap().to_string();
        let resp2 = client
            .post_json_raw(
                JsonPostRequest::new(&url, json!({"id": 2}), Duration::from_secs(2))
                    .with_header("Mcp-Session-Id", sid),
            )
            .await
            .unwrap();
        assert_eq!(resp2.parse_json().unwrap()["result"]["session"], "kept");

        server.join().unwrap();
    }

    #[tokio::test]
    async fn loopback_post_sse_lines_streams_cancels_and_maps_http_status() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            // 1. Streaming SSE response interrupted mid-flight by cooperative cancel.
            {
                let (mut stream, _) = listener.accept().unwrap();
                let (head, _) = read_one_http_request(&mut stream).unwrap();
                assert!(head.contains("Accept: text/event-stream"));
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                );
                let _ = stream.write_all(b"data: line-1\n\n");
                let _ = stream.flush();
                for i in 2..=15 {
                    std::thread::sleep(Duration::from_millis(20));
                    let chunk = format!("data: line-{i}\n\n");
                    if stream.write_all(chunk.as_bytes()).is_err() {
                        break;
                    }
                    let _ = stream.flush();
                }
            }

            // 2. Non-2xx SSE error.
            {
                let (mut stream, _) = listener.accept().unwrap();
                let _ = read_one_http_request(&mut stream);
                let _ = stream.write_all(
                    b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy",
                );
                let _ = stream.flush();
            }
        });

        let client = OutboundHttpClient::new();
        let url = format!("http://{addr}/v1/chat/completions");

        let cancel = Arc::new(AtomicBool::new(false));
        let mut rx = client.post_sse_lines(
            JsonPostRequest::new(&url, json!({"stream": true}), Duration::from_secs(3)),
            Arc::clone(&cancel),
        );
        let first = rx.recv().await.unwrap().unwrap();
        assert_eq!(first.trim(), "data: line-1");
        cancel.store(true, Ordering::Release);
        let mut remaining_data_lines = 0usize;
        while let Some(item) = rx.recv().await {
            if let Ok(line) = item
                && line.starts_with("data:")
            {
                remaining_data_lines += 1;
            }
        }
        assert!(
            remaining_data_lines <= 1,
            "SSE cancel should stop reading promptly, got {remaining_data_lines} extra data lines"
        );

        let mut err_rx = client.post_sse_lines(
            JsonPostRequest::new(&url, json!({"stream": true}), Duration::from_secs(2)),
            Arc::new(AtomicBool::new(false)),
        );
        let err = err_rx.recv().await.unwrap().unwrap_err();
        assert!(matches!(
            err,
            OutboundHttpError::Status { status: 503, ref body } if body == "busy"
        ));

        server.join().unwrap();
    }
}
