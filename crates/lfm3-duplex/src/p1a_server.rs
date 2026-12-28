//! Local HTTP/1.1 + RFC 6455 WebSocket server running on `tokio` for real-time 160 ms
//! `P1aContinuous` Chinese full-duplex voice interaction (`lfm3-duplex serve-p1a`, ADR-0021).
//!
//! Architecture:
//! - One dedicated blocking Metal/CPU worker thread (`lfm3-duplex-p1a-gpu`) owns `LiveP1aSession`
//!   so all GPU inference is strictly serialized and never blocks the `tokio` executor.
//! - `tokio` async tasks serve HTTP `/`, `/api/health`, and RFC 6455 `GET /ws` sessions with a
//!   `tokio::select!` loop concurrently multiplexing client uplink frames, server-initiated
//!   asynchronous pushes (tool events, background task updates, proactive announcement audio),
//!   and immediate session-takeover (`superseded`) notifications.
//! - Browser clients connect via `GET /ws` (RFC 6455 WebSocket):
//!   - Client -> Server: binary frames carrying little-endian `i16` 16 kHz mono PCM
//!     (typically 2,560 samples = 5,120 bytes = 160 ms), or JSON text control commands
//!     (`reset`, `config`, `ping`, `cancel_task`, `confirm_tool`).
//!   - Server -> Client: for each processed 160 ms chunk, sends a JSON `telemetry` text frame
//!     followed immediately by a binary frame of little-endian `i16` 24 kHz mono PCM whenever
//!     assistant speech or side-chain backchannel audio was produced, plus asynchronous
//!     `tool_call_event` / `background_task_event` and audio pushes even while the client is idle.

use std::{
    collections::{BTreeMap, VecDeque},
    fs::{File, OpenOptions},
    future::Future,
    io::{BufWriter, Write},
    net::TcpListener,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc as std_mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use burn::tensor::Device;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader as TokioBufReader},
    net::{
        TcpListener as TokioTcpListener, TcpStream as TokioTcpStream,
        tcp::{OwnedReadHalf, OwnedWriteHalf},
    },
    sync::{mpsc as tokio_mpsc, oneshot, watch},
};

pub use crate::http_codec::{pcm_f32_to_le_i16_bytes, pcm_le_i16_bytes_to_f32};
use crate::{
    background_tasks::{
        BackendDelegationConfig, BackgroundTaskHub, CANCEL_BACKGROUND_TASK_TOOL_NAME,
        DELEGATE_BACKGROUND_TOOL_NAME, MAX_BACKEND_HISTORY_TURNS, PROACTIVE_ANNOUNCEMENT_IDLE_MS,
        PendingAnnouncementQueue, SessionSummaryCoordinator,
    },
    error::{DuplexError, Result},
    eval_io::round3,
    http_codec::{
        base64_encode, read_http_head_async, write_http_response_async, write_json_response_async,
    },
    live_mic::{LiveHistoryEntry, LiveMicConditionerConfig, LiveTextHistory, SessionSummaryJob},
    live_session::{
        ConversationContextSnapshot, LiveP1aChunkOutput, LiveP1aSession, LiveSessionRuntimeStats,
        LiveUserTranscript, P1aLiveState,
    },
    mcp_client::McpClientManager,
    model_escalation::{
        EscalationRequest, EscalationStreamEvent, EscalationStreamProvider,
        MAX_ESCALATION_HISTORY_TURNS, MagpieSseEscalationProvider, ModelEscalationConfig,
    },
    p1a_engine::P1aDuplexEngine,
    p1a_protocol::{
        AsyncTaskStatus, P1aClientControl, P1aHealthResponse, P1aServerMessage, ToolExecMode,
        ToolSideEffect,
    },
    p1a_run_spec::P1aRunSpec,
    p1a_stepper::ExternalSpeakCancellation,
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, CHUNK_MS},
    tool_router::{
        REQUEST_TOOL_TRIGGER_NAME, SystemOneToolRouter, ToolCatalogEntry, ToolRouteRequest,
        ToolRouter, ToolRouterConfig, ToolRoutingMode, UnifiedRouteTarget,
        compact_post_arbitrate_tool_defs, format_lfm3_tool_call_xml,
        format_recent_history_snippets, is_empty_or_punctuation_only, l2_norm_f32,
        request_tool_chat_template_def, tool_spec_requires_arguments,
    },
    tool_runtime::{
        CANCELLED_BARGE_IN_TOOL_RESPONSE, ConfirmResolution, DEFAULT_CONFIRMATION_TIMEOUT_SECS,
        FOREGROUND_TOOL_FILLER_GRACE_MS, FillerAudioCache, FillerKind, ForegroundToolTrigger,
        GateDecision, ParsedToolCall, SideEffectGate, ToolRegistry, ToolSpec,
        builtin_tool_matches_user_intent, trim_tool_response,
    },
};

const P1A_UI_HTML: &str = include_str!("p1a_ui.html");
const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_HTTP_HEADER_BYTES: usize = 32 * 1024;
const MAX_WS_PAYLOAD_BYTES: usize = 256 * 1024;
const MAX_CONCURRENT_CONNS: usize = 32;
const HTTP_TIMEOUT: Duration = Duration::from_secs(15);
const WS_WRITE_TIMEOUT: Duration = Duration::from_secs(15);
const WS_INBOUND_CHANNEL_CAP: usize = 64;
const IDLE_ASR_WALL_CLOCK_MS: u64 = 320;

/// Configuration for launching the live `P1aContinuous` WebSocket + Browser AEC server.
#[derive(Clone, Debug)]
pub struct P1aServerConfig {
    pub model_dir: PathBuf,
    pub gates_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub device: Device,
    pub run_spec: P1aRunSpec,
    pub live_mic_conditioner: LiveMicConditionerConfig,
    pub tools_enabled: bool,
    pub mcp_config: Option<PathBuf>,
    pub backend_delegation: BackendDelegationConfig,
    pub log_file: Option<PathBuf>,
    pub dump_route_features: Option<PathBuf>,
}

/// Pluggable async tool runtime configuration injected into `serve_p1a_async_with_tools`.
#[derive(Clone)]
pub struct P1aToolRuntimeHandle {
    pub registry: Arc<ToolRegistry>,
    pub tool_router: Arc<dyn ToolRouter>,
    pub escalation_provider: Arc<dyn EscalationStreamProvider>,
    pub filler_cache: Arc<FillerAudioCache>,
    pub filler_grace_ms: u64,
    pub confirmation_timeout: Duration,
    pub background_hub: Arc<BackgroundTaskHub>,
    pub summary_coordinator: Arc<SessionSummaryCoordinator>,
    pub mcp_server_count: usize,
    pub announcement_idle_ms: u64,
    pub dump_route_features: Option<PathBuf>,
}

impl Default for P1aToolRuntimeHandle {
    fn default() -> Self {
        Self {
            registry: Arc::new(ToolRegistry::with_builtins()),
            tool_router: Arc::new(SystemOneToolRouter::new(ToolRouterConfig::disabled())),
            escalation_provider: Arc::new(MagpieSseEscalationProvider::new(
                ModelEscalationConfig::disabled(),
            )),
            filler_cache: Arc::new(FillerAudioCache::default()),
            filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            confirmation_timeout: Duration::from_secs(DEFAULT_CONFIRMATION_TIMEOUT_SECS),
            background_hub: Arc::new(BackgroundTaskHub::default()),
            summary_coordinator: Arc::new(SessionSummaryCoordinator::disabled()),
            mcp_server_count: 0,
            announcement_idle_ms: PROACTIVE_ANNOUNCEMENT_IDLE_MS,
            dump_route_features: None,
        }
    }
}

/// Formats a `SystemTime` as a UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`)
/// using Howard Hinnant's civil-from-days conversion (zero external dependencies).
pub fn format_utc_iso8601(time: SystemTime) -> String {
    let dur = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let total_secs = dur.as_secs();
    let millis = dur.subsec_millis();
    let days = (total_secs / 86_400) as i64;
    let rem = total_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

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

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

struct EventLogger {
    path: Option<PathBuf>,
    writer: Mutex<Option<BufWriter<File>>>,
}

impl EventLogger {
    fn open(path: Option<PathBuf>) -> Result<Self> {
        let writer = if let Some(ref p) = path {
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    DuplexError::Protocol(format!(
                        "create log-file parent dir {}: {e}",
                        parent.display()
                    ))
                })?;
            }
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .map_err(|e| {
                    DuplexError::Protocol(format!("open log-file {}: {e}", p.display()))
                })?;
            Some(BufWriter::new(file))
        } else {
            None
        };
        Ok(Self {
            path,
            writer: Mutex::new(writer),
        })
    }

    fn path_string(&self) -> Option<String> {
        self.path.as_ref().map(|p| p.display().to_string())
    }

    fn log(&self, ws_epoch: u64, event: &str, data: Value) {
        let Ok(mut guard) = self.writer.lock() else {
            return;
        };
        let Some(writer) = guard.as_mut() else {
            return;
        };
        let record = json!({
            "ts": format_utc_iso8601(SystemTime::now()),
            "ws_epoch": ws_epoch,
            "event": event,
            "data": data,
        });
        if let Ok(line) = serde_json::to_string(&record) {
            let _ = writeln!(writer, "{line}");
            let _ = writer.flush();
        }
    }

    fn log_raw(&self, record: Value) {
        let Ok(mut guard) = self.writer.lock() else {
            return;
        };
        let Some(writer) = guard.as_mut() else {
            return;
        };
        if let Ok(line) = serde_json::to_string(&record) {
            let _ = writeln!(writer, "{line}");
            let _ = writer.flush();
        }
    }
}

/// Pure-Rust SHA-1 (RFC 3174) used exclusively for the RFC 6455 `Sec-WebSocket-Accept` handshake.
pub fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    let (blocks, _) = msg.as_chunks::<64>();
    for chunk in blocks {
        let (words, _) = chunk.as_chunks::<4>();
        for (i, word) in words.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Computes the RFC 6455 `Sec-WebSocket-Accept` header value from a client `Sec-WebSocket-Key`.
pub fn ws_accept_key(client_key: &str) -> String {
    let mut combined = String::with_capacity(client_key.len() + WS_GUID.len());
    combined.push_str(client_key.trim());
    combined.push_str(WS_GUID);
    let digest = sha1_digest(combined.as_bytes());
    base64_encode(&digest)
}

/// Decoded RFC 6455 WebSocket message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WsMessage {
    Text(String),
    Binary(Vec<u8>),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close,
}

async fn read_single_ws_frame_async<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> std::io::Result<Option<(bool, u8, Vec<u8>)>> {
    let mut hdr = [0u8; 2];
    match reader.read_exact(&mut hdr).await {
        Ok(_) => {}
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::UnexpectedEof
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::BrokenPipe
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e),
    }

    let fin = (hdr[0] & 0x80) != 0;
    let opcode = hdr[0] & 0x0F;
    let masked = (hdr[1] & 0x80) != 0;
    let len7 = hdr[1] & 0x7F;
    let payload_len: usize = match len7 {
        0..=125 => usize::from(len7),
        126 => {
            let mut ext = [0u8; 2];
            reader.read_exact(&mut ext).await?;
            usize::from(u16::from_be_bytes(ext))
        }
        127 => {
            let mut ext = [0u8; 8];
            reader.read_exact(&mut ext).await?;
            let raw = u64::from_be_bytes(ext);
            usize::try_from(raw).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "ws frame length overflow")
            })?
        }
        _ => unreachable!(),
    };
    if payload_len > MAX_WS_PAYLOAD_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("ws payload {payload_len} exceeds cap {MAX_WS_PAYLOAD_BYTES}"),
        ));
    }

    let mask_key = if masked {
        let mut mk = [0u8; 4];
        reader.read_exact(&mut mk).await?;
        Some(mk)
    } else {
        None
    };

    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        reader.read_exact(&mut payload).await?;
    }
    if let Some(mk) = mask_key {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mk[i & 3];
        }
    }
    Ok(Some((fin, opcode, payload)))
}

/// Asynchronous counterpart to [`read_ws_message`] operating over `tokio::io::AsyncRead`.
pub async fn read_ws_message_async<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> std::io::Result<Option<WsMessage>> {
    let mut frag_opcode: Option<u8> = None;
    let mut frag_buf: Vec<u8> = Vec::new();

    loop {
        let Some((fin, opcode, payload)) = read_single_ws_frame_async(reader).await? else {
            return Ok(None);
        };
        match opcode {
            0x8 => return Ok(Some(WsMessage::Close)),
            0x9 => return Ok(Some(WsMessage::Ping(payload))),
            0xA => return Ok(Some(WsMessage::Pong(payload))),
            0x1 | 0x2 => {
                if fin {
                    return match opcode {
                        0x1 => {
                            let s = String::from_utf8(payload).map_err(|e| {
                                std::io::Error::new(std::io::ErrorKind::InvalidData, e)
                            })?;
                            Ok(Some(WsMessage::Text(s)))
                        }
                        _ => Ok(Some(WsMessage::Binary(payload))),
                    };
                }
                frag_opcode = Some(opcode);
                frag_buf = payload;
            }
            0x0 => {
                let Some(orig_op) = frag_opcode else {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "unexpected continuation frame",
                    ));
                };
                if frag_buf.len() + payload.len() > MAX_WS_PAYLOAD_BYTES {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "fragmented ws message exceeds cap",
                    ));
                }
                frag_buf.extend_from_slice(&payload);
                if fin {
                    return match orig_op {
                        0x1 => {
                            let s = String::from_utf8(frag_buf).map_err(|e| {
                                std::io::Error::new(std::io::ErrorKind::InvalidData, e)
                            })?;
                            Ok(Some(WsMessage::Text(s)))
                        }
                        _ => Ok(Some(WsMessage::Binary(frag_buf))),
                    };
                }
            }
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unsupported ws opcode 0x{other:x}"),
                ));
            }
        }
    }
}

/// Asynchronous counterpart to [`write_ws_frame`] operating over `tokio::io::AsyncWrite`.
pub async fn write_ws_frame_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    opcode: u8,
    payload: &[u8],
) -> std::io::Result<()> {
    let mut header = [0u8; 10];
    header[0] = 0x80 | (opcode & 0x0F);
    let len = payload.len();
    let hdr_len = if len <= 125 {
        header[1] = len as u8;
        2
    } else if len <= u16::MAX as usize {
        header[1] = 126;
        header[2..4].copy_from_slice(&(len as u16).to_be_bytes());
        4
    } else {
        header[1] = 127;
        header[2..10].copy_from_slice(&(len as u64).to_be_bytes());
        10
    };
    writer.write_all(&header[..hdr_len]).await?;
    if !payload.is_empty() {
        writer.write_all(payload).await?;
    }
    writer.flush().await
}

pub async fn write_ws_text_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    text: &str,
) -> std::io::Result<()> {
    write_ws_frame_async(writer, 0x1, text.as_bytes()).await
}

pub async fn write_ws_binary_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    data: &[u8],
) -> std::io::Result<()> {
    write_ws_frame_async(writer, 0x2, data).await
}

pub async fn write_ws_pong_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    payload: &[u8],
) -> std::io::Result<()> {
    write_ws_frame_async(writer, 0xA, payload).await
}

pub async fn write_ws_close_async<W: AsyncWrite + Unpin>(writer: &mut W) -> std::io::Result<()> {
    write_ws_frame_async(writer, 0x8, &1000u16.to_be_bytes()).await
}

async fn write_ws_with_timeout<F>(fut: F) -> std::io::Result<()>
where
    F: Future<Output = std::io::Result<()>>,
{
    tokio::time::timeout(WS_WRITE_TIMEOUT, fut)
        .await
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "ws write timed out"))?
}

async fn write_ws_server_msg_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    msg: &P1aServerMessage,
) -> std::io::Result<()> {
    let text = msg
        .to_json_string()
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    write_ws_with_timeout(write_ws_text_async(writer, &text)).await
}

/// Asynchronous server-initiated WebSocket push event (tool status, background task updates,
/// or proactive announcement audio) delivered via `tokio::select!` even while the client is idle.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum P1aServerPush {
    /// Structured JSON downlink message (e.g. `ToolCallEvent`, `BackgroundTaskEvent`,
    /// or proactive `Telemetry`).
    Message(P1aServerMessage),
    /// Synthesized 24 kHz mono `f32` PCM audio encoded as a binary i16 LE frame.
    AudioPcm24k(Vec<f32>),
    /// Pre-cached 24 kHz mono `i16` PCM audio (e.g. startup-warmed filler clip) encoded
    /// directly as a binary i16 LE frame with zero GPU overhead.
    AudioPcm24kI16(Vec<i16>),
}

fn pcm_i16_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

async fn write_server_push_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    push: &P1aServerPush,
) -> std::io::Result<()> {
    match push {
        P1aServerPush::Message(msg) => write_ws_server_msg_async(writer, msg).await,
        P1aServerPush::AudioPcm24k(pcm_24k) => {
            if pcm_24k.is_empty() {
                return Ok(());
            }
            let raw = pcm_f32_to_le_i16_bytes(pcm_24k);
            write_ws_with_timeout(write_ws_binary_async(writer, &raw)).await
        }
        P1aServerPush::AudioPcm24kI16(pcm_i16) => {
            if pcm_i16.is_empty() {
                return Ok(());
            }
            let raw = pcm_i16_to_le_bytes(pcm_i16);
            write_ws_with_timeout(write_ws_binary_async(writer, &raw)).await
        }
    }
}

/// Boxed `Send` future alias keeping [`P1aSessionPort`] dyn-compatible (`Arc<dyn P1aSessionPort>`).
pub type P1aSessionFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Narrow async session port decoupling `tokio` RFC 6455 WebSocket & HTTP handling from the
/// underlying inference execution model so the `tokio` executor is never blocked by Metal GPU work.
///
/// Production uses [`WorkerP1aSessionPort`] (forwarding over `tokio::sync::mpsc` + `oneshot` to
/// the dedicated blocking `lfm3-duplex-p1a-gpu` thread owning `LiveP1aSession`); weight-free
/// end-to-end loopback tests use [`InMemoryP1aSessionPort`].
pub trait P1aSessionPort: Send + Sync {
    /// Resets the live session to listening state and returns the active `audio_temperature`.
    fn reset<'a>(
        &'a self,
        seed: Option<u64>,
        audio_temperature: Option<f32>,
    ) -> P1aSessionFuture<'a, Result<f32>>;

    /// Updates `audio_temperature` live and returns the applied clamped value.
    fn set_audio_temperature<'a>(
        &'a self,
        audio_temperature: f32,
    ) -> P1aSessionFuture<'a, Result<f32>>;

    /// Processes one 160 ms 16 kHz mono PCM chunk.
    fn step_chunk<'a>(
        &'a self,
        pcm_16k: Vec<f32>,
    ) -> P1aSessionFuture<'a, Result<LiveP1aChunkOutput>>;

    /// Runs deferred post-turn ASR and optional KV compaction when requested by `step_chunk`.
    fn run_post_turn_asr<'a>(&'a self) -> P1aSessionFuture<'a, Result<Option<LiveUserTranscript>>>;

    /// Handles a client `cancel_task` control command (Wave 3 connects this to the background
    /// delegation scheduler) and optionally returns an immediate downlink status event.
    fn cancel_task<'a>(
        &'a self,
        task_id: String,
    ) -> P1aSessionFuture<'a, Result<Option<P1aServerMessage>>> {
        let _ = task_id;
        Box::pin(async { Ok(None) })
    }

    /// Handles a client `confirm_tool` control command (Wave 2/3 connects this to the
    /// `Side-effect gate`) and optionally returns an immediate downlink status event.
    fn confirm_tool<'a>(
        &'a self,
        call_id: String,
        approved: bool,
    ) -> P1aSessionFuture<'a, Result<Option<P1aServerMessage>>> {
        let _ = (call_id, approved);
        Box::pin(async { Ok(None) })
    }

    /// Registers the active WebSocket connection's server-push sender for `ws_epoch` so
    /// asynchronous tool events, background task updates, and announcements can be pushed to an
    /// idle client.
    fn attach_push_channel(&self, _ws_epoch: u64, _tx: tokio_mpsc::UnboundedSender<P1aServerPush>) {
    }

    /// Detaches the registered server-push sender when `ws_epoch` disconnects.
    fn detach_push_channel(&self, _ws_epoch: u64) {}

    /// Injects a completed foreground tool response into `LiveP1aSession` under the `turn_epoch`
    /// fence, rebuilds compacted `TextCache`, and immediately returns the first M3 spoken chunk
    /// (or `Ok(None)` if `turn_epoch` is already stale due to user barge-in).
    fn inject_tool_response_and_speak<'a>(
        &'a self,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        tool_call_xml: String,
        response_text: String,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        let _ = (call_id, turn_epoch, user_text, tool_call_xml, response_text);
        Box::pin(async { Ok(None) })
    }

    /// Fallback direct spoken reply when the post-ASR built-in tool intent guard suppresses a
    /// misfired `<tool_call>` without emitting any tool event.
    fn speak_direct_for_suppressed_tool<'a>(
        &'a self,
        turn_epoch: u64,
        user_text: String,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        let _ = (turn_epoch, user_text);
        Box::pin(async { Ok(None) })
    }

    /// Idempotently records a G1 cancelled `<tool_response>` into `LiveTextHistory` when a
    /// foreground tool is aborted on barge-in, rejected by user, or timed out.
    fn record_cancelled_tool_response<'a>(
        &'a self,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        tool_call_xml: String,
        cancelled_response: String,
    ) -> P1aSessionFuture<'a, Result<()>> {
        let _ = (
            call_id,
            turn_epoch,
            user_text,
            tool_call_xml,
            cancelled_response,
        );
        Box::pin(async { Ok(()) })
    }

    /// Advances the session's `turn_epoch` fence (e.g. on barge-in) and returns the new epoch.
    fn bump_turn_epoch<'a>(&'a self) -> P1aSessionFuture<'a, Result<u64>> {
        Box::pin(async { Ok(0) })
    }

    /// Attaches the shared [`PendingAnnouncementQueue`] so both streaming PCM `step_chunk` and
    /// idle-timer polling share one atomic announcement queue without double-popping.
    fn attach_pending_announcements(&self, _queue: PendingAnnouncementQueue) {}

    /// Returns up to the latest `max_turns` pure-text [`LiveHistoryEntry`] items for
    /// `Backend delegation` (never includes raw audio).
    fn recent_text_history<'a>(
        &'a self,
        _max_turns: usize,
    ) -> P1aSessionFuture<'a, Result<Vec<LiveHistoryEntry>>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    /// Returns the pure-text conversation context snapshot (optional rolling `Session summary` +
    /// up to `max_turns` near-window `LiveHistoryEntry` items) shared by `Backend delegation` and
    /// foreground `Model escalation`.
    fn recent_conversation_context<'a>(
        &'a self,
        max_turns: usize,
    ) -> P1aSessionFuture<'a, Result<ConversationContextSnapshot>> {
        Box::pin(async move {
            let recent_entries = self.recent_text_history(max_turns).await?;
            Ok(ConversationContextSnapshot {
                session_summary: None,
                recent_entries,
            })
        })
    }

    /// Opens an external streaming `ClauseAudio` pure `audio` TTS turn fenced by `turn_epoch`
    /// (used by Wave 2 foreground `Model escalation` without 2B text generation or KV pollution).
    fn begin_external_speak<'a>(
        &'a self,
        _turn_epoch: u64,
        _user_text: String,
        _source: String,
        _initial_clause: Option<String>,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        Box::pin(async { Ok(None) })
    }

    /// Appends one external Chinese clause to the active external speaking turn iff `turn_epoch`
    /// matches the live session; stale epochs return `Ok(false)`.
    fn push_external_clause<'a>(
        &'a self,
        _turn_epoch: u64,
        _clause_text: String,
    ) -> P1aSessionFuture<'a, Result<bool>> {
        Box::pin(async { Ok(false) })
    }

    /// Marks upstream external SSE stream EOF iff `turn_epoch` matches the active turn.
    fn finish_external_stream<'a>(
        &'a self,
        _turn_epoch: u64,
    ) -> P1aSessionFuture<'a, Result<bool>> {
        Box::pin(async { Ok(false) })
    }

    /// Explicitly cancels an active external speaking turn for `turn_epoch`, flushing buffered
    /// audio and committing any already-spoken prefix to `LiveTextHistory`.
    fn cancel_external_speak<'a>(
        &'a self,
        _turn_epoch: u64,
    ) -> P1aSessionFuture<'a, Result<Option<ExternalSpeakCancellation>>> {
        Box::pin(async { Ok(None) })
    }

    /// Starts echo-guarded and barge-in-controlled playback of a pre-cached filler clip iff
    /// `turn_epoch` matches and the session is `Listening`. Returns the first 160 ms `i16` chunk
    /// to push immediately over WebSocket.
    fn play_filler_clip<'a>(
        &'a self,
        _turn_epoch: u64,
        chunks_i16: Vec<Vec<i16>>,
    ) -> P1aSessionFuture<'a, Result<Option<Vec<i16>>>> {
        let first = chunks_i16.into_iter().find(|c| !c.is_empty());
        Box::pin(async move { Ok(first) })
    }

    /// Non-blocking FIFO enqueue registering a filler clip whose first chunk was already sent
    /// while the GPU worker thread was busy (e.g. during `run_post_turn_asr`), so `LiveEchoGuard`
    /// and `ActiveSpeakKind::Filler` activate before any subsequent `step_chunk`.
    fn register_external_filler_playback(
        &self,
        _turn_epoch: u64,
        _emitted_first_chunk_i16: Vec<i16>,
        _remaining_chunks_i16: Vec<Vec<i16>>,
    ) {
    }

    /// Checks whether the session is idle (`Listening && !is_speech && bc_pending == 0 &&
    /// idle >= 1.0 s`) and, if a `PendingAnnouncement` is queued, speaks its first chunk.
    fn poll_pending_announcement<'a>(
        &'a self,
        _external_idle_ms: u64,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        Box::pin(async { Ok(None) })
    }

    /// Returns a pending asynchronous `Session summary` job paired with its `summary_epoch` once
    /// evicted near-window turns cross the summary trigger threshold.
    fn poll_summary_job<'a>(
        &'a self,
    ) -> P1aSessionFuture<'a, Result<Option<(u64, SessionSummaryJob)>>> {
        Box::pin(async { Ok(None) })
    }

    /// Applies an asynchronously computed rolling `Session summary` iff `summary_epoch` matches.
    fn apply_session_summary<'a>(
        &'a self,
        _summary_epoch: u64,
        _up_to_seq: u64,
        _summary: String,
    ) -> P1aSessionFuture<'a, Result<bool>> {
        Box::pin(async { Ok(false) })
    }

    /// Dynamically mounts ONLY `tool_spec` on a temporary isolated `TextCache` to extract
    /// structured arguments for a routed parameterized tool.
    fn extract_single_tool_call<'a>(
        &'a self,
        _tool_spec: ToolSpec,
        _user_text: String,
    ) -> P1aSessionFuture<'a, Result<Option<ParsedToolCall>>> {
        Box::pin(async { Ok(None) })
    }

    /// Snapshot of runtime observability counters surfaced by `GET /api/health`.
    fn runtime_stats(&self) -> LiveSessionRuntimeStats;
}

enum WorkerCmd {
    Reset {
        seed: Option<u64>,
        audio_temperature: Option<f32>,
        reply: oneshot::Sender<Result<f32>>,
    },
    SetConfig {
        audio_temperature: f32,
        reply: oneshot::Sender<Result<f32>>,
    },
    StepChunk {
        pcm_16k: Vec<f32>,
        reply: oneshot::Sender<Result<LiveP1aChunkOutput>>,
    },
    RunPostTurnAsr {
        reply: oneshot::Sender<Result<Option<LiveUserTranscript>>>,
    },
    InjectToolResponseAndSpeak {
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        tool_call_xml: String,
        response_text: String,
        reply: oneshot::Sender<Result<Option<LiveP1aChunkOutput>>>,
    },
    SpeakDirectForSuppressedTool {
        turn_epoch: u64,
        user_text: String,
        reply: oneshot::Sender<Result<Option<LiveP1aChunkOutput>>>,
    },
    RecordCancelledToolResponse {
        call_id: String,
        user_text: String,
        tool_call_xml: String,
        cancelled_response: String,
        reply: oneshot::Sender<Result<()>>,
    },
    BumpTurnEpoch {
        reply: oneshot::Sender<Result<u64>>,
    },
    AttachPendingAnnouncements {
        queue: PendingAnnouncementQueue,
    },
    RecentTextHistory {
        max_turns: usize,
        reply: oneshot::Sender<Result<Vec<LiveHistoryEntry>>>,
    },
    RecentConversationContext {
        max_turns: usize,
        reply: oneshot::Sender<Result<ConversationContextSnapshot>>,
    },
    BeginExternalSpeak {
        turn_epoch: u64,
        user_text: String,
        source: String,
        initial_clause: Option<String>,
        reply: oneshot::Sender<Result<Option<LiveP1aChunkOutput>>>,
    },
    PushExternalClause {
        turn_epoch: u64,
        clause_text: String,
        reply: oneshot::Sender<Result<bool>>,
    },
    FinishExternalStream {
        turn_epoch: u64,
        reply: oneshot::Sender<Result<bool>>,
    },
    CancelExternalSpeak {
        turn_epoch: u64,
        reply: oneshot::Sender<Result<Option<ExternalSpeakCancellation>>>,
    },
    PlayFillerClip {
        turn_epoch: u64,
        chunks_i16: Vec<Vec<i16>>,
        reply: oneshot::Sender<Result<Option<Vec<i16>>>>,
    },
    RegisterExternalFillerPlayback {
        turn_epoch: u64,
        emitted_first_chunk_i16: Vec<i16>,
        remaining_chunks_i16: Vec<Vec<i16>>,
    },
    PollPendingAnnouncement {
        external_idle_ms: u64,
        reply: oneshot::Sender<Result<Option<LiveP1aChunkOutput>>>,
    },
    PollSummaryJob {
        reply: oneshot::Sender<Result<Option<(u64, SessionSummaryJob)>>>,
    },
    ApplySessionSummary {
        summary_epoch: u64,
        up_to_seq: u64,
        summary: String,
        reply: oneshot::Sender<Result<bool>>,
    },
    ExtractSingleToolCall {
        tool_spec: ToolSpec,
        user_text: String,
        reply: oneshot::Sender<Result<Option<ParsedToolCall>>>,
    },
}

/// Production [`P1aSessionPort`] adapter forwarding commands asynchronously over
/// `tokio::sync::mpsc` + `tokio::sync::oneshot` to the dedicated serialized blocking GPU thread
/// (`lfm3-duplex-p1a-gpu`) that owns `LiveP1aSession`.
pub struct WorkerP1aSessionPort {
    worker_tx: tokio_mpsc::UnboundedSender<WorkerCmd>,
    runtime_stats: Arc<Mutex<LiveSessionRuntimeStats>>,
    active_push: Mutex<Option<(u64, tokio_mpsc::UnboundedSender<P1aServerPush>)>>,
}

impl WorkerP1aSessionPort {
    fn new(
        worker_tx: tokio_mpsc::UnboundedSender<WorkerCmd>,
        runtime_stats: Arc<Mutex<LiveSessionRuntimeStats>>,
    ) -> Self {
        Self {
            worker_tx,
            runtime_stats,
            active_push: Mutex::new(None),
        }
    }

    fn send_cmd(&self, cmd: WorkerCmd) -> Result<()> {
        self.worker_tx
            .send(cmd)
            .map_err(|_| DuplexError::Protocol("worker_channel_closed".into()))
    }

    /// Pushes an asynchronous server event (tool status, background task update, or announcement
    /// audio) to the currently attached WebSocket connection without touching the GPU thread.
    pub fn push_server_event(&self, event: P1aServerPush) -> bool {
        let Ok(guard) = self.active_push.lock() else {
            return false;
        };
        guard.as_ref().is_some_and(|(_, tx)| tx.send(event).is_ok())
    }
}

fn default_cancel_task_ack(task_id: String) -> P1aServerMessage {
    P1aServerMessage::BackgroundTaskEvent {
        task_id,
        tool_name: None,
        status: AsyncTaskStatus::Cancelled,
        elapsed_ms: Some(0),
        summary: Some("task cancellation acknowledged".into()),
        error: None,
        queued_for_announcement: false,
    }
}

fn default_confirm_tool_ack(call_id: String, approved: bool) -> P1aServerMessage {
    P1aServerMessage::ToolCallEvent {
        call_id,
        tool_name: String::new(),
        mode: ToolExecMode::Foreground,
        side_effect: ToolSideEffect::Mutating,
        status: if approved {
            AsyncTaskStatus::Running
        } else {
            AsyncTaskStatus::Cancelled
        },
        turn_epoch: None,
        task_id: None,
        elapsed_ms: Some(0),
        summary: Some(if approved {
            "tool confirmation approved".into()
        } else {
            "tool confirmation rejected".into()
        }),
        error: None,
        awaiting_confirmation: false,
    }
}

impl P1aSessionPort for WorkerP1aSessionPort {
    fn reset<'a>(
        &'a self,
        seed: Option<u64>,
        audio_temperature: Option<f32>,
    ) -> P1aSessionFuture<'a, Result<f32>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::Reset {
                seed,
                audio_temperature,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn set_audio_temperature<'a>(
        &'a self,
        audio_temperature: f32,
    ) -> P1aSessionFuture<'a, Result<f32>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::SetConfig {
                audio_temperature,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn step_chunk<'a>(
        &'a self,
        pcm_16k: Vec<f32>,
    ) -> P1aSessionFuture<'a, Result<LiveP1aChunkOutput>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::StepChunk { pcm_16k, reply })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn run_post_turn_asr<'a>(&'a self) -> P1aSessionFuture<'a, Result<Option<LiveUserTranscript>>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::RunPostTurnAsr { reply })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn cancel_task<'a>(
        &'a self,
        task_id: String,
    ) -> P1aSessionFuture<'a, Result<Option<P1aServerMessage>>> {
        Box::pin(async move { Ok(Some(default_cancel_task_ack(task_id))) })
    }

    fn confirm_tool<'a>(
        &'a self,
        call_id: String,
        approved: bool,
    ) -> P1aSessionFuture<'a, Result<Option<P1aServerMessage>>> {
        Box::pin(async move { Ok(Some(default_confirm_tool_ack(call_id, approved))) })
    }

    fn attach_push_channel(&self, ws_epoch: u64, tx: tokio_mpsc::UnboundedSender<P1aServerPush>) {
        if let Ok(mut guard) = self.active_push.lock()
            && guard.as_ref().is_none_or(|(cur, _)| *cur <= ws_epoch)
        {
            *guard = Some((ws_epoch, tx));
        }
    }

    fn detach_push_channel(&self, ws_epoch: u64) {
        if let Ok(mut guard) = self.active_push.lock()
            && guard.as_ref().is_some_and(|(cur, _)| *cur == ws_epoch)
        {
            *guard = None;
        }
    }

    fn inject_tool_response_and_speak<'a>(
        &'a self,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        tool_call_xml: String,
        response_text: String,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::InjectToolResponseAndSpeak {
                call_id,
                turn_epoch,
                user_text,
                tool_call_xml,
                response_text,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn speak_direct_for_suppressed_tool<'a>(
        &'a self,
        turn_epoch: u64,
        user_text: String,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::SpeakDirectForSuppressedTool {
                turn_epoch,
                user_text,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn record_cancelled_tool_response<'a>(
        &'a self,
        call_id: String,
        _turn_epoch: u64,
        user_text: String,
        tool_call_xml: String,
        cancelled_response: String,
    ) -> P1aSessionFuture<'a, Result<()>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::RecordCancelledToolResponse {
                call_id,
                user_text,
                tool_call_xml,
                cancelled_response,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn bump_turn_epoch<'a>(&'a self) -> P1aSessionFuture<'a, Result<u64>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::BumpTurnEpoch { reply })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn attach_pending_announcements(&self, queue: PendingAnnouncementQueue) {
        let _ = self.send_cmd(WorkerCmd::AttachPendingAnnouncements { queue });
    }

    fn recent_text_history<'a>(
        &'a self,
        max_turns: usize,
    ) -> P1aSessionFuture<'a, Result<Vec<LiveHistoryEntry>>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::RecentTextHistory { max_turns, reply })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn recent_conversation_context<'a>(
        &'a self,
        max_turns: usize,
    ) -> P1aSessionFuture<'a, Result<ConversationContextSnapshot>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::RecentConversationContext { max_turns, reply })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn begin_external_speak<'a>(
        &'a self,
        turn_epoch: u64,
        user_text: String,
        source: String,
        initial_clause: Option<String>,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::BeginExternalSpeak {
                turn_epoch,
                user_text,
                source,
                initial_clause,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn push_external_clause<'a>(
        &'a self,
        turn_epoch: u64,
        clause_text: String,
    ) -> P1aSessionFuture<'a, Result<bool>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::PushExternalClause {
                turn_epoch,
                clause_text,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn finish_external_stream<'a>(&'a self, turn_epoch: u64) -> P1aSessionFuture<'a, Result<bool>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::FinishExternalStream { turn_epoch, reply })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn cancel_external_speak<'a>(
        &'a self,
        turn_epoch: u64,
    ) -> P1aSessionFuture<'a, Result<Option<ExternalSpeakCancellation>>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::CancelExternalSpeak { turn_epoch, reply })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn play_filler_clip<'a>(
        &'a self,
        turn_epoch: u64,
        chunks_i16: Vec<Vec<i16>>,
    ) -> P1aSessionFuture<'a, Result<Option<Vec<i16>>>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::PlayFillerClip {
                turn_epoch,
                chunks_i16,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn register_external_filler_playback(
        &self,
        turn_epoch: u64,
        emitted_first_chunk_i16: Vec<i16>,
        remaining_chunks_i16: Vec<Vec<i16>>,
    ) {
        let _ = self.send_cmd(WorkerCmd::RegisterExternalFillerPlayback {
            turn_epoch,
            emitted_first_chunk_i16,
            remaining_chunks_i16,
        });
    }

    fn poll_pending_announcement<'a>(
        &'a self,
        external_idle_ms: u64,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::PollPendingAnnouncement {
                external_idle_ms,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn poll_summary_job<'a>(
        &'a self,
    ) -> P1aSessionFuture<'a, Result<Option<(u64, SessionSummaryJob)>>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::PollSummaryJob { reply })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn apply_session_summary<'a>(
        &'a self,
        summary_epoch: u64,
        up_to_seq: u64,
        summary: String,
    ) -> P1aSessionFuture<'a, Result<bool>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::ApplySessionSummary {
                summary_epoch,
                up_to_seq,
                summary,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn extract_single_tool_call<'a>(
        &'a self,
        tool_spec: ToolSpec,
        user_text: String,
    ) -> P1aSessionFuture<'a, Result<Option<ParsedToolCall>>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.send_cmd(WorkerCmd::ExtractSingleToolCall {
                tool_spec,
                user_text,
                reply,
            })?;
            rx.await
                .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
        })
    }

    fn runtime_stats(&self) -> LiveSessionRuntimeStats {
        self.runtime_stats.lock().map(|s| *s).unwrap_or_default()
    }
}

#[derive(Default)]
struct InMemorySessionInner {
    audio_temperature: f32,
    next_chunk_index: u64,
    turn_epoch: u64,
    summary_epoch: u64,
    continuous_idle_ms: u64,
    last_chunk_is_speech: bool,
    pending_announcements: PendingAnnouncementQueue,
    text_history: LiveTextHistory,
    scripted_chunks: VecDeque<Result<LiveP1aChunkOutput>>,
    scripted_asrs: VecDeque<Result<Option<LiveUserTranscript>>>,
    scripted_tool_speaks: VecDeque<Result<Option<LiveP1aChunkOutput>>>,
    scripted_announcement_speaks: VecDeque<Result<Option<LiveP1aChunkOutput>>>,
    scripted_cancel_outcomes: VecDeque<Result<Option<P1aServerMessage>>>,
    scripted_confirm_outcomes: VecDeque<Result<Option<P1aServerMessage>>>,
    next_reset_error: Option<String>,
    runtime_stats: LiveSessionRuntimeStats,
    reset_calls: Vec<(Option<u64>, Option<f32>)>,
    config_calls: Vec<f32>,
    step_chunk_lens: Vec<usize>,
    asr_call_count: usize,
    cancel_task_calls: Vec<String>,
    confirm_tool_calls: Vec<(String, bool)>,
    injected_tool_responses: Vec<(String, u64, String)>,
    suppressed_tool_direct_speaks: Vec<(u64, String)>,
    cancelled_tool_responses: Vec<(String, u64, String)>,
    played_fillers: Vec<(u64, usize)>,
    active_external_speak: Option<(u64, String, String, Vec<String>, bool)>,
    active_push: Option<(u64, tokio_mpsc::UnboundedSender<P1aServerPush>)>,
}

/// Pure in-memory weight-free [`P1aSessionPort`] adapter for deterministic end-to-end loopback
/// tests of the `tokio` RFC 6455 WebSocket + HTTP `/api/health` protocol without Metal or 2B weights.
pub struct InMemoryP1aSessionPort {
    inner: Mutex<InMemorySessionInner>,
}

impl InMemoryP1aSessionPort {
    pub fn new(default_audio_temperature: f32) -> Self {
        Self {
            inner: Mutex::new(InMemorySessionInner {
                audio_temperature: default_audio_temperature.clamp(0.0, 2.0),
                ..InMemorySessionInner::default()
            }),
        }
    }

    pub fn push_chunk_outcome(&self, outcome: Result<LiveP1aChunkOutput>) {
        if let Ok(mut g) = self.inner.lock() {
            g.scripted_chunks.push_back(outcome);
        }
    }

    pub fn push_asr_outcome(&self, outcome: Result<Option<LiveUserTranscript>>) {
        if let Ok(mut g) = self.inner.lock() {
            g.scripted_asrs.push_back(outcome);
        }
    }

    pub fn push_cancel_task_outcome(&self, outcome: Result<Option<P1aServerMessage>>) {
        if let Ok(mut g) = self.inner.lock() {
            g.scripted_cancel_outcomes.push_back(outcome);
        }
    }

    pub fn push_confirm_tool_outcome(&self, outcome: Result<Option<P1aServerMessage>>) {
        if let Ok(mut g) = self.inner.lock() {
            g.scripted_confirm_outcomes.push_back(outcome);
        }
    }

    pub fn push_tool_speak_outcome(&self, outcome: Result<Option<LiveP1aChunkOutput>>) {
        if let Ok(mut g) = self.inner.lock() {
            g.scripted_tool_speaks.push_back(outcome);
        }
    }

    pub fn push_announcement_speak_outcome(&self, outcome: Result<Option<LiveP1aChunkOutput>>) {
        if let Ok(mut g) = self.inner.lock() {
            g.scripted_announcement_speaks.push_back(outcome);
        }
    }

    pub fn seed_qa_history(&self, user_text: &str, assistant_text: &str) {
        if let Ok(mut g) = self.inner.lock() {
            let _ = g.text_history.push_turn(user_text, assistant_text);
        }
    }

    pub fn text_history(&self) -> LiveTextHistory {
        self.inner
            .lock()
            .map(|g| g.text_history.clone())
            .unwrap_or_default()
    }

    pub fn injected_tool_responses(&self) -> Vec<(String, u64, String)> {
        self.inner
            .lock()
            .map(|g| g.injected_tool_responses.clone())
            .unwrap_or_default()
    }

    pub fn suppressed_tool_direct_speaks(&self) -> Vec<(u64, String)> {
        self.inner
            .lock()
            .map(|g| g.suppressed_tool_direct_speaks.clone())
            .unwrap_or_default()
    }

    pub fn cancelled_tool_responses(&self) -> Vec<(String, u64, String)> {
        self.inner
            .lock()
            .map(|g| g.cancelled_tool_responses.clone())
            .unwrap_or_default()
    }

    pub fn played_fillers(&self) -> Vec<(u64, usize)> {
        self.inner
            .lock()
            .map(|g| g.played_fillers.clone())
            .unwrap_or_default()
    }

    /// Pushes a server-initiated event directly into the currently attached WebSocket session.
    pub fn push_server_event(&self, event: P1aServerPush) -> bool {
        let Ok(g) = self.inner.lock() else {
            return false;
        };
        g.active_push
            .as_ref()
            .is_some_and(|(_, tx)| tx.send(event).is_ok())
    }

    /// Convenience wrapper around [`Self::push_server_event`] for JSON downlink messages.
    pub fn push_server_message(&self, msg: P1aServerMessage) -> bool {
        self.push_server_event(P1aServerPush::Message(msg))
    }

    pub fn has_attached_push_channel(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.active_push.is_some())
            .unwrap_or(false)
    }

    pub fn set_next_reset_error(&self, message: Option<String>) {
        if let Ok(mut g) = self.inner.lock() {
            g.next_reset_error = message;
        }
    }

    pub fn set_runtime_stats(&self, stats: LiveSessionRuntimeStats) {
        if let Ok(mut g) = self.inner.lock() {
            g.runtime_stats = stats;
        }
    }

    pub fn reset_calls(&self) -> Vec<(Option<u64>, Option<f32>)> {
        self.inner
            .lock()
            .map(|g| g.reset_calls.clone())
            .unwrap_or_default()
    }

    pub fn config_calls(&self) -> Vec<f32> {
        self.inner
            .lock()
            .map(|g| g.config_calls.clone())
            .unwrap_or_default()
    }

    pub fn step_chunk_lens(&self) -> Vec<usize> {
        self.inner
            .lock()
            .map(|g| g.step_chunk_lens.clone())
            .unwrap_or_default()
    }

    pub fn asr_call_count(&self) -> usize {
        self.inner.lock().map(|g| g.asr_call_count).unwrap_or(0)
    }

    pub fn cancel_task_calls(&self) -> Vec<String> {
        self.inner
            .lock()
            .map(|g| g.cancel_task_calls.clone())
            .unwrap_or_default()
    }

    pub fn confirm_tool_calls(&self) -> Vec<(String, bool)> {
        self.inner
            .lock()
            .map(|g| g.confirm_tool_calls.clone())
            .unwrap_or_default()
    }
}

impl P1aSessionPort for InMemoryP1aSessionPort {
    fn reset<'a>(
        &'a self,
        seed: Option<u64>,
        audio_temperature: Option<f32>,
    ) -> P1aSessionFuture<'a, Result<f32>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            g.reset_calls.push((seed, audio_temperature));
            if let Some(msg) = g.next_reset_error.take() {
                return Err(DuplexError::Protocol(msg));
            }
            if let Some(t) = audio_temperature
                && t.is_finite()
            {
                g.audio_temperature = t.clamp(0.0, 2.0);
            }
            g.next_chunk_index = 0;
            g.turn_epoch = 0;
            g.summary_epoch = g.summary_epoch.saturating_add(1);
            g.continuous_idle_ms = 0;
            g.last_chunk_is_speech = false;
            g.text_history.clear();
            g.runtime_stats.reset();
            Ok(g.audio_temperature)
        })();
        Box::pin(async move { res })
    }

    fn set_audio_temperature<'a>(
        &'a self,
        audio_temperature: f32,
    ) -> P1aSessionFuture<'a, Result<f32>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            g.config_calls.push(audio_temperature);
            if audio_temperature.is_finite() {
                g.audio_temperature = audio_temperature.clamp(0.0, 2.0);
            }
            Ok(g.audio_temperature)
        })();
        Box::pin(async move { res })
    }

    fn step_chunk<'a>(
        &'a self,
        pcm_16k: Vec<f32>,
    ) -> P1aSessionFuture<'a, Result<LiveP1aChunkOutput>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            g.step_chunk_lens.push(pcm_16k.len());
            let outcome = if let Some(scripted) = g.scripted_chunks.pop_front() {
                scripted
            } else {
                let chunk_index = g.next_chunk_index;
                g.next_chunk_index += 1;
                Ok(LiveP1aChunkOutput {
                    chunk_index,
                    turn_id: 0,
                    state: P1aLiveState::Listening,
                    event: None,
                    flush_playback: false,
                    text_delta: String::new(),
                    audio_pcm_24k: None,
                    p_spk: 0.05,
                    p_bc: 0.02,
                    p_barge: 0.0,
                    rms_db: -60.0,
                    snr_db: 0.0,
                    is_speech: false,
                    latency_ms: 1.25,
                    gate_ms: 0.125,
                    ttfa_mixed_ms: None,
                    ttfa_first_audio_ms: None,
                    audio_temperature: g.audio_temperature,
                    clause_index: 0,
                    turn_audio_ms: 0,
                    echo_corr: 0.0,
                    echo_resid_rms_db: -60.0,
                    echo_suppressed: false,
                    needs_post_turn_asr: false,
                    has_pending_idle_asr: false,
                    ready_for_idle_asr: false,
                    skipped_user_transcripts: Vec::new(),
                    kv_compacted: false,
                    kv_compaction: None,
                    tool_trigger: None,
                    pre_speak_trigger: None,
                    cancelled_external_speak: None,
                    response_source: None,
                })
            };
            if let Ok(ref out) = outcome {
                if let Some(ref trig) = out.tool_trigger {
                    g.turn_epoch = g.turn_epoch.max(trig.turn_epoch);
                } else if let Some(ref pre) = out.pre_speak_trigger {
                    g.turn_epoch = g.turn_epoch.max(pre.turn_epoch);
                } else if out.flush_playback
                    || out.state == P1aLiveState::BargeIn
                    || matches!(out.event.as_deref(), Some("YIELD_BARGE_IN" | "SPEAK_ONSET"))
                {
                    g.turn_epoch += 1;
                }
                let health_state = if out.state == P1aLiveState::BargeIn {
                    P1aLiveState::Listening
                } else {
                    out.state
                };
                g.last_chunk_is_speech = out.is_speech;
                if health_state == P1aLiveState::Listening && !out.is_speech {
                    g.continuous_idle_ms = g.continuous_idle_ms.saturating_add(u64::from(CHUNK_MS));
                } else {
                    g.continuous_idle_ms = 0;
                }
                g.runtime_stats.record_chunk_outcome(
                    health_state,
                    out.event.as_deref(),
                    out.echo_suppressed,
                    out.kv_compacted,
                );
            }
            outcome
        })();
        Box::pin(async move { res })
    }

    fn run_post_turn_asr<'a>(&'a self) -> P1aSessionFuture<'a, Result<Option<LiveUserTranscript>>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            g.asr_call_count += 1;
            let outcome = g.scripted_asrs.pop_front().unwrap_or(Ok(None));
            if let Ok(Some(ref tr)) = outcome
                && tr.kv_compacted
            {
                g.runtime_stats.record_kv_compacted();
            }
            outcome
        })();
        Box::pin(async move { res })
    }

    fn cancel_task<'a>(
        &'a self,
        task_id: String,
    ) -> P1aSessionFuture<'a, Result<Option<P1aServerMessage>>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            g.cancel_task_calls.push(task_id.clone());
            if let Some(scripted) = g.scripted_cancel_outcomes.pop_front() {
                scripted
            } else {
                Ok(Some(default_cancel_task_ack(task_id)))
            }
        })();
        Box::pin(async move { res })
    }

    fn confirm_tool<'a>(
        &'a self,
        call_id: String,
        approved: bool,
    ) -> P1aSessionFuture<'a, Result<Option<P1aServerMessage>>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            g.confirm_tool_calls.push((call_id.clone(), approved));
            if let Some(scripted) = g.scripted_confirm_outcomes.pop_front() {
                scripted
            } else {
                Ok(Some(default_confirm_tool_ack(call_id, approved)))
            }
        })();
        Box::pin(async move { res })
    }

    fn attach_push_channel(&self, ws_epoch: u64, tx: tokio_mpsc::UnboundedSender<P1aServerPush>) {
        if let Ok(mut g) = self.inner.lock()
            && g.active_push
                .as_ref()
                .is_none_or(|(cur, _)| *cur <= ws_epoch)
        {
            g.active_push = Some((ws_epoch, tx));
        }
    }

    fn detach_push_channel(&self, ws_epoch: u64) {
        if let Ok(mut g) = self.inner.lock()
            && g.active_push
                .as_ref()
                .is_some_and(|(cur, _)| *cur == ws_epoch)
        {
            g.active_push = None;
        }
    }

    fn speak_direct_for_suppressed_tool<'a>(
        &'a self,
        turn_epoch: u64,
        user_text: String,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            g.suppressed_tool_direct_speaks
                .push((turn_epoch, user_text.clone()));
            let c_idx = g.next_chunk_index;
            g.next_chunk_index += 1;
            Ok(Some(LiveP1aChunkOutput {
                chunk_index: c_idx,
                turn_id: turn_epoch,
                state: P1aLiveState::Speaking,
                event: Some("UTTERANCE_EOS".into()),
                flush_playback: false,
                text_delta: format!("直接回答：{user_text}"),
                audio_pcm_24k: Some(vec![0.05_f32; crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK]),
                p_spk: 0.0,
                p_bc: 0.0,
                p_barge: 0.0,
                rms_db: -40.0,
                snr_db: 0.0,
                is_speech: false,
                latency_ms: 8.0,
                gate_ms: 0.0,
                ttfa_mixed_ms: Some(12.0),
                ttfa_first_audio_ms: Some(16.0),
                audio_temperature: g.audio_temperature,
                clause_index: 1,
                turn_audio_ms: 160,
                echo_corr: 0.0,
                echo_resid_rms_db: -40.0,
                echo_suppressed: false,
                needs_post_turn_asr: false,
                has_pending_idle_asr: false,
                ready_for_idle_asr: false,
                skipped_user_transcripts: Vec::new(),
                kv_compacted: true,
                kv_compaction: None,
                tool_trigger: None,
                pre_speak_trigger: None,
                cancelled_external_speak: None,
                response_source: Some("front_2b".into()),
            }))
        })();
        Box::pin(async move { res })
    }

    fn inject_tool_response_and_speak<'a>(
        &'a self,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        tool_call_xml: String,
        response_text: String,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            if turn_epoch != g.turn_epoch {
                let _ = g.text_history.push_tool_interaction(
                    &call_id,
                    &user_text,
                    &tool_call_xml,
                    CANCELLED_BARGE_IN_TOOL_RESPONSE,
                    None,
                );
                return Ok(None);
            }
            let trimmed = trim_tool_response(&response_text);
            g.injected_tool_responses
                .push((call_id.clone(), turn_epoch, trimmed.clone()));
            let _ = g.text_history.push_tool_interaction(
                &call_id,
                &user_text,
                &tool_call_xml,
                &trimmed,
                None,
            );
            let spoken = if let Some(scripted) = g.scripted_tool_speaks.pop_front() {
                scripted?
            } else {
                let chunk_index = g.next_chunk_index;
                g.next_chunk_index += 1;
                Some(LiveP1aChunkOutput {
                    chunk_index,
                    turn_id: 1,
                    state: P1aLiveState::Speaking,
                    event: Some("UTTERANCE_EOS".into()),
                    flush_playback: false,
                    text_delta: format!("结果是：{trimmed}"),
                    audio_pcm_24k: Some(vec![0.12_f32; 480]),
                    p_spk: 0.0,
                    p_bc: 0.0,
                    p_barge: 0.0,
                    rms_db: -40.0,
                    snr_db: 0.0,
                    is_speech: false,
                    latency_ms: 3.5,
                    gate_ms: 0.0,
                    ttfa_mixed_ms: Some(3.5),
                    ttfa_first_audio_ms: Some(5.0),
                    audio_temperature: g.audio_temperature,
                    clause_index: 1,
                    turn_audio_ms: 20,
                    echo_corr: 0.0,
                    echo_resid_rms_db: -40.0,
                    echo_suppressed: false,
                    needs_post_turn_asr: false,
                    has_pending_idle_asr: false,
                    ready_for_idle_asr: false,
                    skipped_user_transcripts: Vec::new(),
                    kv_compacted: true,
                    kv_compaction: None,
                    tool_trigger: None,
                    pre_speak_trigger: None,
                    cancelled_external_speak: None,
                    response_source: Some("tool".into()),
                })
            };
            if let Some(ref out) = spoken
                && !out.text_delta.trim().is_empty()
            {
                let _ = g
                    .text_history
                    .update_tool_final_assistant_text(&call_id, &out.text_delta);
            }
            Ok(spoken)
        })();
        Box::pin(async move { res })
    }

    fn record_cancelled_tool_response<'a>(
        &'a self,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        tool_call_xml: String,
        cancelled_response: String,
    ) -> P1aSessionFuture<'a, Result<()>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            let trimmed = trim_tool_response(&cancelled_response);
            g.cancelled_tool_responses
                .push((call_id.clone(), turn_epoch, trimmed.clone()));
            let _ = g.text_history.push_tool_interaction(
                &call_id,
                &user_text,
                &tool_call_xml,
                &trimmed,
                None,
            );
            Ok(())
        })();
        Box::pin(async move { res })
    }

    fn bump_turn_epoch<'a>(&'a self) -> P1aSessionFuture<'a, Result<u64>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            g.turn_epoch += 1;
            Ok(g.turn_epoch)
        })();
        Box::pin(async move { res })
    }

    fn attach_pending_announcements(&self, queue: PendingAnnouncementQueue) {
        if let Ok(mut g) = self.inner.lock() {
            g.pending_announcements = queue;
        }
    }

    fn recent_text_history<'a>(
        &'a self,
        max_turns: usize,
    ) -> P1aSessionFuture<'a, Result<Vec<LiveHistoryEntry>>> {
        let res = (|| {
            let g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            Ok(g.text_history.recent_entries(max_turns))
        })();
        Box::pin(async move { res })
    }

    fn recent_conversation_context<'a>(
        &'a self,
        max_turns: usize,
    ) -> P1aSessionFuture<'a, Result<ConversationContextSnapshot>> {
        let res = (|| {
            let g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            Ok(ConversationContextSnapshot {
                session_summary: g.text_history.session_summary().map(ToString::to_string),
                recent_entries: g.text_history.recent_entries(max_turns),
            })
        })();
        Box::pin(async move { res })
    }

    fn begin_external_speak<'a>(
        &'a self,
        turn_epoch: u64,
        user_text: String,
        source: String,
        initial_clause: Option<String>,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            if turn_epoch != g.turn_epoch {
                return Ok(None);
            }
            let mut clauses = Vec::new();
            let text_delta = initial_clause
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| {
                    clauses.push(s.to_string());
                    s.to_string()
                })
                .unwrap_or_default();
            let source_label = source.clone();
            g.active_external_speak = Some((turn_epoch, user_text, source, clauses, false));
            let chunk_index = g.next_chunk_index;
            g.next_chunk_index += 1;
            let pcm = if text_delta.is_empty() {
                vec![0.0_f32; crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK]
            } else {
                vec![0.15_f32; crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK]
            };
            let out = LiveP1aChunkOutput {
                chunk_index,
                turn_id: turn_epoch,
                state: P1aLiveState::Speaking,
                event: Some("EXTERNAL_SPEAK_ONSET".into()),
                flush_playback: false,
                text_delta,
                audio_pcm_24k: Some(pcm),
                p_spk: 0.0,
                p_bc: 0.0,
                p_barge: 0.0,
                rms_db: -40.0,
                snr_db: 0.0,
                is_speech: false,
                latency_ms: 4.0,
                gate_ms: 0.0,
                ttfa_mixed_ms: Some(4.0),
                ttfa_first_audio_ms: Some(6.0),
                audio_temperature: g.audio_temperature,
                clause_index: 1,
                turn_audio_ms: 160,
                echo_corr: 0.0,
                echo_resid_rms_db: -40.0,
                echo_suppressed: false,
                needs_post_turn_asr: false,
                has_pending_idle_asr: false,
                ready_for_idle_asr: false,
                skipped_user_transcripts: Vec::new(),
                kv_compacted: false,
                kv_compaction: None,
                tool_trigger: None,
                pre_speak_trigger: None,
                cancelled_external_speak: None,
                response_source: Some(source_label),
            };
            g.runtime_stats.record_chunk_outcome(
                P1aLiveState::Speaking,
                out.event.as_deref(),
                false,
                false,
            );
            Ok(Some(out))
        })();
        Box::pin(async move { res })
    }

    fn push_external_clause<'a>(
        &'a self,
        turn_epoch: u64,
        clause_text: String,
    ) -> P1aSessionFuture<'a, Result<bool>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            if turn_epoch != g.turn_epoch {
                return Ok(false);
            }
            let Some((ep, _, _, clauses, eof)) = g.active_external_speak.as_mut() else {
                return Ok(false);
            };
            if *ep != turn_epoch || *eof || clause_text.trim().is_empty() {
                return Ok(false);
            }
            clauses.push(clause_text.trim().to_string());
            Ok(true)
        })();
        Box::pin(async move { res })
    }

    fn finish_external_stream<'a>(&'a self, turn_epoch: u64) -> P1aSessionFuture<'a, Result<bool>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            if turn_epoch != g.turn_epoch {
                return Ok(false);
            }
            let Some((ep, _, _, _, eof)) = g.active_external_speak.as_mut() else {
                return Ok(false);
            };
            if *ep != turn_epoch {
                return Ok(false);
            }
            *eof = true;
            Ok(true)
        })();
        Box::pin(async move { res })
    }

    fn cancel_external_speak<'a>(
        &'a self,
        turn_epoch: u64,
    ) -> P1aSessionFuture<'a, Result<Option<ExternalSpeakCancellation>>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            let matches = g
                .active_external_speak
                .as_ref()
                .is_some_and(|(ep, _, _, _, _)| *ep == turn_epoch);
            if !matches {
                return Ok(None);
            }
            let (ep, user_text, source, clauses, _) = g.active_external_speak.take().unwrap();
            let spoken_prefix = clauses.join("");
            if !spoken_prefix.trim().is_empty() {
                g.text_history.push_turn(&user_text, &spoken_prefix);
            }
            Ok(Some(ExternalSpeakCancellation {
                turn_epoch: ep,
                source,
                spoken_prefix,
            }))
        })();
        Box::pin(async move { res })
    }

    fn play_filler_clip<'a>(
        &'a self,
        turn_epoch: u64,
        chunks_i16: Vec<Vec<i16>>,
    ) -> P1aSessionFuture<'a, Result<Option<Vec<i16>>>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            if turn_epoch != g.turn_epoch {
                return Ok(None);
            }
            let first = chunks_i16.into_iter().find(|c| !c.is_empty());
            if let Some(ref c) = first {
                g.played_fillers.push((turn_epoch, c.len()));
            }
            Ok(first)
        })();
        Box::pin(async move { res })
    }

    fn register_external_filler_playback(
        &self,
        turn_epoch: u64,
        emitted_first_chunk_i16: Vec<i16>,
        _remaining_chunks_i16: Vec<Vec<i16>>,
    ) {
        if let Ok(mut g) = self.inner.lock()
            && turn_epoch == g.turn_epoch
            && !emitted_first_chunk_i16.is_empty()
        {
            g.played_fillers
                .push((turn_epoch, emitted_first_chunk_i16.len()));
        }
    }

    fn poll_pending_announcement<'a>(
        &'a self,
        external_idle_ms: u64,
    ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            if g.runtime_stats.session_state != P1aLiveState::Listening
                || g.last_chunk_is_speech
                || g.continuous_idle_ms.max(external_idle_ms) < PROACTIVE_ANNOUNCEMENT_IDLE_MS
            {
                return Ok(None);
            }
            let Some(ann) = g.pending_announcements.pop_front() else {
                return Ok(None);
            };
            g.continuous_idle_ms = 0;
            let spoken = if let Some(scripted) = g.scripted_announcement_speaks.pop_front() {
                scripted?
            } else {
                let chunk_index = g.next_chunk_index;
                g.next_chunk_index += 1;
                Some(LiveP1aChunkOutput {
                    chunk_index,
                    turn_id: 0,
                    state: P1aLiveState::Speaking,
                    event: Some("BACKGROUND_ANNOUNCEMENT_ONSET".into()),
                    flush_playback: false,
                    text_delta: format!("刚才后台任务{}有结果了：{}", ann.task_id, ann.summary),
                    audio_pcm_24k: Some(vec![0.11_f32; 480]),
                    p_spk: 0.0,
                    p_bc: 0.0,
                    p_barge: 0.0,
                    rms_db: -50.0,
                    snr_db: 0.0,
                    is_speech: false,
                    latency_ms: 4.0,
                    gate_ms: 0.0,
                    ttfa_mixed_ms: Some(4.0),
                    ttfa_first_audio_ms: Some(6.0),
                    audio_temperature: g.audio_temperature,
                    clause_index: 1,
                    turn_audio_ms: 20,
                    echo_corr: 0.0,
                    echo_resid_rms_db: -50.0,
                    echo_suppressed: false,
                    needs_post_turn_asr: false,
                    has_pending_idle_asr: false,
                    ready_for_idle_asr: false,
                    skipped_user_transcripts: Vec::new(),
                    kv_compacted: true,
                    kv_compaction: None,
                    tool_trigger: None,
                    pre_speak_trigger: None,
                    cancelled_external_speak: None,
                    response_source: Some("background_announcement".into()),
                })
            };
            if let Some(ref out) = spoken {
                let _ = g.text_history.push_background_announcement(
                    &ann.task_id,
                    ann.tool_name.as_deref(),
                    &ann.summary,
                    &out.text_delta,
                );
                let next_state = if matches!(
                    out.event.as_deref(),
                    Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                ) {
                    P1aLiveState::Listening
                } else {
                    out.state
                };
                g.runtime_stats.record_chunk_outcome(
                    next_state,
                    out.event.as_deref(),
                    false,
                    out.kv_compacted,
                );
            }
            Ok(spoken)
        })();
        Box::pin(async move { res })
    }

    fn poll_summary_job<'a>(
        &'a self,
    ) -> P1aSessionFuture<'a, Result<Option<(u64, SessionSummaryJob)>>> {
        let res = (|| {
            let g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            Ok(g.text_history
                .snapshot_summary_job()
                .map(|job| (g.summary_epoch, job)))
        })();
        Box::pin(async move { res })
    }

    fn apply_session_summary<'a>(
        &'a self,
        summary_epoch: u64,
        up_to_seq: u64,
        summary: String,
    ) -> P1aSessionFuture<'a, Result<bool>> {
        let res = (|| {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
            if summary_epoch != g.summary_epoch {
                return Ok(false);
            }
            Ok(g.text_history.apply_session_summary(&summary, up_to_seq))
        })();
        Box::pin(async move { res })
    }

    fn runtime_stats(&self) -> LiveSessionRuntimeStats {
        self.inner
            .lock()
            .map(|g| g.runtime_stats)
            .unwrap_or_default()
    }
}

struct ReadyMetadata {
    loop_depth: usize,
    barge_enc_dim: usize,
    tau_speak: f32,
    tau_bc: f32,
    tau_barge: f32,
    run_spec: P1aRunSpec,
    tools_enabled: bool,
    tool_count: usize,
    filler_clips: Vec<Vec<i16>>,
    thinking_filler_clips: Vec<Vec<i16>>,
}

/// Static server metadata advertised by `GET /api/health` and the WebSocket `ready` frame.
#[derive(Clone, Debug)]
pub struct P1aServerMetadata {
    pub model_name: String,
    pub gates_name: String,
    pub loop_depth: usize,
    pub barge_enc_dim: usize,
    pub tau_speak: f32,
    pub tau_bc: f32,
    pub tau_barge: f32,
    pub run_spec: P1aRunSpec,
    pub live_mic_conditioner_enabled: bool,
    pub tools_enabled: bool,
    pub tool_count: usize,
}

struct P1aServerState {
    meta: P1aServerMetadata,
    active_ws_epoch: AtomicU64,
    epoch_tx: watch::Sender<u64>,
    active_connections: Arc<AtomicUsize>,
    event_logger: Arc<EventLogger>,
    route_feature_dumper: Arc<EventLogger>,
    session: Arc<dyn P1aSessionPort>,
    tool_runtime: P1aToolRuntimeHandle,
}

struct ActiveForegroundTool {
    call_id: String,
    tool_name: String,
    side_effect: ToolSideEffect,
    turn_epoch: u64,
    user_text: String,
    raw_xml: String,
    started_at: Instant,
    abort_handle: tokio::task::AbortHandle,
}

/// Per-connection asynchronous foreground tool orchestrator implementing:
/// - `250 ms` silent grace timer before streaming pre-cached 24 kHz filler PCM;
/// - `turn_epoch` barge-in fence aborting stale in-flight tools and writing G1 cancelled
///   `<tool_response>` entries;
/// - `Side-effect gate` hard confirmation enforcement for `Mutating` tools.
struct ForegroundToolCoordinator {
    ws_epoch: u64,
    current_turn_epoch: AtomicU64,
    in_flight: Mutex<Option<ActiveForegroundTool>>,
    side_effect_gate: Mutex<SideEffectGate>,
    session: Arc<dyn P1aSessionPort>,
    tool_runtime: P1aToolRuntimeHandle,
    event_logger: Arc<EventLogger>,
}

impl ForegroundToolCoordinator {
    fn new(
        ws_epoch: u64,
        session: Arc<dyn P1aSessionPort>,
        tool_runtime: P1aToolRuntimeHandle,
        event_logger: Arc<EventLogger>,
    ) -> Self {
        let timeout = tool_runtime.confirmation_timeout;
        Self {
            ws_epoch,
            current_turn_epoch: AtomicU64::new(0),
            in_flight: Mutex::new(None),
            side_effect_gate: Mutex::new(SideEffectGate::new(timeout)),
            session,
            tool_runtime,
            event_logger,
        }
    }

    fn cancel_all_silent(&self, reset_epoch: bool) {
        if let Ok(mut guard) = self.in_flight.lock()
            && let Some(active) = guard.take()
        {
            active.abort_handle.abort();
        }
        if let Ok(mut gate) = self.side_effect_gate.lock() {
            let _ = gate.cancel_all(CANCELLED_BARGE_IN_TOOL_RESPONSE);
        }
        if reset_epoch {
            self.current_turn_epoch.store(0, Ordering::Release);
        }
    }

    async fn cancel_active_for_barge_in(
        &self,
        push_tx: &tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) {
        let new_epoch = self.current_turn_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        if let Ok(session_epoch) = self.session.bump_turn_epoch().await
            && session_epoch > new_epoch
        {
            self.current_turn_epoch
                .store(session_epoch, Ordering::Release);
        }
        let effective_epoch = self.current_turn_epoch.load(Ordering::Acquire);

        let aborted = self.in_flight.lock().ok().and_then(|mut g| g.take());
        if let Some(active) = aborted {
            active.abort_handle.abort();
            let elapsed_ms = active.started_at.elapsed().as_millis() as u64;
            let ev = P1aServerMessage::ToolCallEvent {
                call_id: active.call_id.clone(),
                tool_name: active.tool_name.clone(),
                mode: ToolExecMode::Foreground,
                side_effect: active.side_effect,
                status: AsyncTaskStatus::Cancelled,
                turn_epoch: Some(active.turn_epoch),
                task_id: None,
                elapsed_ms: Some(elapsed_ms),
                summary: Some("cancelled due to user barge-in".into()),
                error: None,
                awaiting_confirmation: false,
            };
            let _ = push_tx.send(P1aServerPush::Message(ev));
            self.event_logger.log(
                self.ws_epoch,
                "tool_call_cancelled",
                json!({
                    "call_id": active.call_id,
                    "tool_name": active.tool_name,
                    "turn_epoch": active.turn_epoch,
                    "reason": "user_barge_in",
                }),
            );
            let _ = self
                .session
                .record_cancelled_tool_response(
                    active.call_id,
                    active.turn_epoch,
                    active.user_text,
                    active.raw_xml,
                    CANCELLED_BARGE_IN_TOOL_RESPONSE.to_string(),
                )
                .await;
        }

        let cancelled_pending = self
            .side_effect_gate
            .lock()
            .map(|mut gate| gate.cancel_for_turn_epoch_before(effective_epoch))
            .unwrap_or_default();
        for (pending, cancelled_resp) in cancelled_pending {
            let ev = P1aServerMessage::ToolCallEvent {
                call_id: pending.call_id.clone(),
                tool_name: pending.tool_spec.name.clone(),
                mode: pending.tool_spec.mode,
                side_effect: pending.tool_spec.side_effect,
                status: AsyncTaskStatus::Cancelled,
                turn_epoch: Some(pending.turn_epoch),
                task_id: None,
                elapsed_ms: Some(pending.created_at.elapsed().as_millis() as u64),
                summary: Some("confirmation cancelled due to user barge-in".into()),
                error: None,
                awaiting_confirmation: false,
            };
            let _ = push_tx.send(P1aServerPush::Message(ev));
            let _ = self
                .session
                .record_cancelled_tool_response(
                    pending.call_id,
                    pending.turn_epoch,
                    pending.user_text,
                    pending.call.raw_xml,
                    cancelled_resp,
                )
                .await;
        }
    }

    async fn handle_tool_trigger(
        self: &Arc<Self>,
        trigger: ForegroundToolTrigger,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) {
        // Sync epoch monotonically and drop any older in-flight tool from an earlier turn.
        let prev_epoch = self.current_turn_epoch.load(Ordering::Acquire);
        if trigger.turn_epoch > prev_epoch {
            self.current_turn_epoch
                .store(trigger.turn_epoch, Ordering::Release);
            if let Ok(mut g) = self.in_flight.lock()
                && let Some(active) = g.take()
            {
                active.abort_handle.abort();
            }
        } else {
            self.current_turn_epoch
                .store(prev_epoch.max(trigger.turn_epoch), Ordering::Release);
        }

        let Some(tool) = self.tool_runtime.registry.get(&trigger.call.name) else {
            let err_text = format!("unknown tool: {}", trigger.call.name);
            let _ = push_tx.send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                call_id: trigger.call_id.clone(),
                tool_name: trigger.call.name.clone(),
                mode: ToolExecMode::Foreground,
                side_effect: ToolSideEffect::ReadOnly,
                status: AsyncTaskStatus::Failed,
                turn_epoch: Some(trigger.turn_epoch),
                task_id: None,
                elapsed_ms: Some(0),
                summary: None,
                error: Some(err_text.clone()),
                awaiting_confirmation: false,
            }));
            let _ = self
                .session
                .inject_tool_response_and_speak(
                    trigger.call_id,
                    trigger.turn_epoch,
                    trigger.user_text,
                    trigger.call.raw_xml,
                    format!(r#"{{"error":"{err_text}"}}"#),
                )
                .await;
            return;
        };

        let spec = tool.spec().clone();
        let decision = self
            .side_effect_gate
            .lock()
            .map(|mut gate| {
                gate.evaluate(
                    trigger.call_id.clone(),
                    trigger.turn_epoch,
                    trigger.user_text.clone(),
                    &spec,
                    trigger.call.clone(),
                    Instant::now(),
                )
            })
            .unwrap_or(GateDecision::AllowImmediate);

        match decision {
            GateDecision::AllowImmediate => {
                self.dispatch_approved_tool(
                    trigger.call_id,
                    trigger.turn_epoch,
                    trigger.user_text,
                    trigger.call,
                    tool,
                    push_tx,
                )
                .await;
            }
            GateDecision::RequireConfirmation {
                call_id,
                tool_name,
                summary,
            } => {
                let _ = push_tx.send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                    call_id: call_id.clone(),
                    tool_name: tool_name.clone(),
                    mode: spec.mode,
                    side_effect: spec.side_effect,
                    status: AsyncTaskStatus::AwaitingConfirmation,
                    turn_epoch: Some(trigger.turn_epoch),
                    task_id: None,
                    elapsed_ms: Some(0),
                    summary: Some(summary.clone()),
                    error: None,
                    awaiting_confirmation: true,
                }));
                self.event_logger.log(
                    self.ws_epoch,
                    "tool_call_awaiting_confirmation",
                    json!({
                        "call_id": call_id,
                        "tool_name": tool_name,
                        "turn_epoch": trigger.turn_epoch,
                        "summary": summary,
                    }),
                );

                // Spawn single-shot confirmation expiration watcher.
                let coord = Arc::clone(self);
                let timeout = self.tool_runtime.confirmation_timeout;
                tokio::spawn(async move {
                    tokio::time::sleep(timeout).await;
                    let expired = coord
                        .side_effect_gate
                        .lock()
                        .map(|mut gate| gate.expire_timed_out(Instant::now()))
                        .unwrap_or_default();
                    for (pending, cancelled_resp) in expired {
                        let _ =
                            push_tx.send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                                call_id: pending.call_id.clone(),
                                tool_name: pending.tool_spec.name.clone(),
                                mode: pending.tool_spec.mode,
                                side_effect: pending.tool_spec.side_effect,
                                status: AsyncTaskStatus::TimedOut,
                                turn_epoch: Some(pending.turn_epoch),
                                task_id: None,
                                elapsed_ms: Some(pending.created_at.elapsed().as_millis() as u64),
                                summary: Some(cancelled_resp.clone()),
                                error: Some("confirmation_timeout".into()),
                                awaiting_confirmation: false,
                            }));
                        let _ = coord
                            .session
                            .record_cancelled_tool_response(
                                pending.call_id,
                                pending.turn_epoch,
                                pending.user_text,
                                pending.call.raw_xml,
                                cancelled_resp,
                            )
                            .await;
                    }
                });
            }
        }
    }

    /// Resolves a client `ConfirmTool` command through `SideEffectGate`.
    /// Returns `Ok(None)` when handled directly by `SideEffectGate` (pushing events via `push_tx`),
    /// `Ok(Some(msg))` when an immediate synchronous response message should be written, or
    /// `Err(())` when `call_id` was never tracked by `SideEffectGate` (allowing Wave 1 fallback).
    async fn handle_confirm_tool(
        self: &Arc<Self>,
        call_id: &str,
        approved: bool,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) -> std::result::Result<Option<P1aServerMessage>, ()> {
        let resolution = self
            .side_effect_gate
            .lock()
            .map(|mut gate| gate.resolve_confirmation(call_id, approved, Instant::now()))
            .unwrap_or_else(|_| ConfirmResolution::NotFound {
                call_id: call_id.to_string(),
            });

        match resolution {
            ConfirmResolution::Approved(pending) => {
                if pending.turn_epoch != self.current_turn_epoch.load(Ordering::Acquire) {
                    let _ = self
                        .session
                        .record_cancelled_tool_response(
                            pending.call_id.clone(),
                            pending.turn_epoch,
                            pending.user_text,
                            pending.call.raw_xml,
                            CANCELLED_BARGE_IN_TOOL_RESPONSE.to_string(),
                        )
                        .await;
                    return Ok(Some(P1aServerMessage::ToolCallEvent {
                        call_id: pending.call_id,
                        tool_name: pending.tool_spec.name,
                        mode: pending.tool_spec.mode,
                        side_effect: pending.tool_spec.side_effect,
                        status: AsyncTaskStatus::Cancelled,
                        turn_epoch: Some(pending.turn_epoch),
                        task_id: None,
                        elapsed_ms: Some(pending.created_at.elapsed().as_millis() as u64),
                        summary: Some("confirmation arrived after turn epoch changed".into()),
                        error: None,
                        awaiting_confirmation: false,
                    }));
                }
                if let Some(tool) = self.tool_runtime.registry.get(&pending.tool_spec.name) {
                    self.dispatch_approved_tool(
                        pending.call_id,
                        pending.turn_epoch,
                        pending.user_text,
                        pending.call,
                        tool,
                        push_tx,
                    )
                    .await;
                    Ok(None)
                } else {
                    Ok(Some(P1aServerMessage::error(format!(
                        "confirmed tool {:?} is no longer registered",
                        pending.tool_spec.name
                    ))))
                }
            }
            ConfirmResolution::Rejected {
                pending,
                cancelled_response,
            } => {
                let _ = self
                    .session
                    .record_cancelled_tool_response(
                        pending.call_id.clone(),
                        pending.turn_epoch,
                        pending.user_text,
                        pending.call.raw_xml,
                        cancelled_response.clone(),
                    )
                    .await;
                Ok(Some(P1aServerMessage::ToolCallEvent {
                    call_id: pending.call_id,
                    tool_name: pending.tool_spec.name,
                    mode: pending.tool_spec.mode,
                    side_effect: pending.tool_spec.side_effect,
                    status: AsyncTaskStatus::Cancelled,
                    turn_epoch: Some(pending.turn_epoch),
                    task_id: None,
                    elapsed_ms: Some(pending.created_at.elapsed().as_millis() as u64),
                    summary: Some(cancelled_response),
                    error: None,
                    awaiting_confirmation: false,
                }))
            }
            ConfirmResolution::TimedOut {
                pending,
                cancelled_response,
            } => {
                let _ = self
                    .session
                    .record_cancelled_tool_response(
                        pending.call_id.clone(),
                        pending.turn_epoch,
                        pending.user_text,
                        pending.call.raw_xml,
                        cancelled_response.clone(),
                    )
                    .await;
                Ok(Some(P1aServerMessage::ToolCallEvent {
                    call_id: pending.call_id,
                    tool_name: pending.tool_spec.name,
                    mode: pending.tool_spec.mode,
                    side_effect: pending.tool_spec.side_effect,
                    status: AsyncTaskStatus::TimedOut,
                    turn_epoch: Some(pending.turn_epoch),
                    task_id: None,
                    elapsed_ms: Some(pending.created_at.elapsed().as_millis() as u64),
                    summary: Some(cancelled_response),
                    error: Some("confirmation_timeout".into()),
                    awaiting_confirmation: false,
                }))
            }
            ConfirmResolution::AlreadyConsumed { call_id } => Ok(Some(P1aServerMessage::error(
                format!("tool confirmation {call_id} already consumed"),
            ))),
            ConfirmResolution::NotFound { .. } => Err(()),
        }
    }

    /// Routes an already `Side-effect gate`-approved tool call across the 3 execution paths:
    /// 1. Built-in `cancel_background_task` (`< 1 ms`, foreground, aborts `BackgroundTaskHub`);
    /// 2. Built-in `delegate_background` or any MCP tool configured with `mode: "background"`
    ///    (submits to `BackgroundTaskHub`, immediately speaks 1-sentence confirmation);
    /// 3. Standard `Foreground` tool (`250 ms` silent grace + pre-cached filler + `turn_epoch`).
    async fn dispatch_approved_tool(
        self: &Arc<Self>,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        call: crate::tool_runtime::ParsedToolCall,
        tool: Arc<dyn crate::tool_runtime::ToolExecutor>,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) {
        let spec = tool.spec().clone();
        let started_at = Instant::now();

        if call.name == CANCEL_BACKGROUND_TASK_TOOL_NAME {
            let target_id = call
                .arguments
                .get("task_id")
                .map(String::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let cancelled = self
                .tool_runtime
                .background_hub
                .cancel_task(target_id, Some(&push_tx));
            let resp_text = match &cancelled {
                Some(P1aServerMessage::BackgroundTaskEvent { task_id, .. }) => {
                    format!("已取消后台任务 {task_id}。")
                }
                _ => match target_id {
                    Some(id) => format!("没有找到正在运行的后台任务 {id}。"),
                    None => "当前没有正在运行的后台任务。".to_string(),
                },
            };
            let elapsed_ms = started_at.elapsed().as_millis() as u64;
            let _ = push_tx.send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                call_id: call_id.clone(),
                tool_name: spec.name.clone(),
                mode: ToolExecMode::Foreground,
                side_effect: spec.side_effect,
                status: AsyncTaskStatus::Completed,
                turn_epoch: Some(turn_epoch),
                task_id: match &cancelled {
                    Some(P1aServerMessage::BackgroundTaskEvent { task_id, .. }) => {
                        Some(task_id.clone())
                    }
                    _ => target_id.map(ToString::to_string),
                },
                elapsed_ms: Some(elapsed_ms),
                summary: Some(resp_text.clone()),
                error: None,
                awaiting_confirmation: false,
            }));
            self.inject_and_push_immediate_reply(
                call_id,
                turn_epoch,
                user_text,
                call.raw_xml,
                resp_text,
                &push_tx,
            )
            .await;
            return;
        }

        if call.name == DELEGATE_BACKGROUND_TOOL_NAME || spec.mode == ToolExecMode::Background {
            let submit_res = if call.name == DELEGATE_BACKGROUND_TOOL_NAME {
                let goal = call
                    .arguments
                    .get("goal")
                    .or_else(|| call.arguments.get("query"))
                    .or_else(|| call.arguments.get("prompt"))
                    .or_else(|| call.arguments.get("task"))
                    .cloned()
                    .unwrap_or_else(|| user_text.clone());
                let ctx = self
                    .session
                    .recent_conversation_context(MAX_BACKEND_HISTORY_TURNS)
                    .await
                    .unwrap_or_default();
                self.tool_runtime.background_hub.submit_delegation(
                    goal,
                    user_text.clone(),
                    ctx.session_summary,
                    ctx.recent_entries,
                    push_tx.clone(),
                )
            } else {
                self.tool_runtime.background_hub.submit_background_tool(
                    tool,
                    call.arguments.clone(),
                    push_tx.clone(),
                )
            };

            let elapsed_ms = started_at.elapsed().as_millis() as u64;
            match submit_res {
                Ok((task_id, ack_text)) => {
                    let _ = push_tx.send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                        call_id: call_id.clone(),
                        tool_name: spec.name.clone(),
                        mode: ToolExecMode::Background,
                        side_effect: spec.side_effect,
                        status: AsyncTaskStatus::Completed,
                        turn_epoch: Some(turn_epoch),
                        task_id: Some(task_id.clone()),
                        elapsed_ms: Some(elapsed_ms),
                        summary: Some(ack_text.clone()),
                        error: None,
                        awaiting_confirmation: false,
                    }));
                    self.event_logger.log(
                        self.ws_epoch,
                        "background_task_submitted",
                        json!({
                            "call_id": call_id,
                            "task_id": task_id,
                            "tool_name": spec.name,
                            "turn_epoch": turn_epoch,
                        }),
                    );
                    self.inject_and_push_immediate_reply(
                        call_id,
                        turn_epoch,
                        user_text,
                        call.raw_xml,
                        ack_text,
                        &push_tx,
                    )
                    .await;
                }
                Err(cap_msg) => {
                    let _ = push_tx.send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                        call_id: call_id.clone(),
                        tool_name: spec.name.clone(),
                        mode: ToolExecMode::Background,
                        side_effect: spec.side_effect,
                        status: AsyncTaskStatus::Failed,
                        turn_epoch: Some(turn_epoch),
                        task_id: None,
                        elapsed_ms: Some(elapsed_ms),
                        summary: Some(cap_msg.clone()),
                        error: Some(cap_msg.clone()),
                        awaiting_confirmation: false,
                    }));
                    self.inject_and_push_immediate_reply(
                        call_id,
                        turn_epoch,
                        user_text,
                        call.raw_xml,
                        cap_msg,
                        &push_tx,
                    )
                    .await;
                }
            }
            return;
        }

        self.spawn_foreground_execution(call_id, turn_epoch, user_text, call, tool, push_tx);
    }

    async fn inject_and_push_immediate_reply(
        &self,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        raw_xml: String,
        response_text: String,
        push_tx: &tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) {
        if let Ok(Some(spoken_out)) = self
            .session
            .inject_tool_response_and_speak(
                call_id,
                turn_epoch,
                user_text,
                raw_xml,
                trim_tool_response(&response_text),
            )
            .await
        {
            if self.current_turn_epoch.load(Ordering::Acquire) != turn_epoch {
                return;
            }
            if spoken_out.kv_compacted {
                let mut payload = json!({
                    "chunk_index": spoken_out.chunk_index,
                    "turn_id": spoken_out.turn_id,
                    "trigger": "tool_response_speak",
                });
                if let Some(stats) = spoken_out.kv_compaction {
                    payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
                    payload["prefill_tokens"] = json!(stats.prefill_tokens);
                    payload["rebuild_ms"] = json!(stats.rebuild_ms);
                }
                self.event_logger
                    .log(self.ws_epoch, "kv_compacted", payload);
            }
            let _ = push_tx.send(P1aServerPush::Message(P1aServerMessage::from_chunk_output(
                &spoken_out,
            )));
            if let Some(pcm) = spoken_out.audio_pcm_24k
                && !pcm.is_empty()
            {
                let _ = push_tx.send(P1aServerPush::AudioPcm24k(pcm));
            }
        }
    }

    fn spawn_foreground_execution(
        self: &Arc<Self>,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        call: crate::tool_runtime::ParsedToolCall,
        tool: Arc<dyn crate::tool_runtime::ToolExecutor>,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) {
        let spec = tool.spec().clone();
        let started_at = Instant::now();
        let _ = push_tx.send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
            call_id: call_id.clone(),
            tool_name: spec.name.clone(),
            mode: ToolExecMode::Foreground,
            side_effect: spec.side_effect,
            status: AsyncTaskStatus::Running,
            turn_epoch: Some(turn_epoch),
            task_id: None,
            elapsed_ms: Some(0),
            summary: Some(call.concise_summary()),
            error: None,
            awaiting_confirmation: false,
        }));
        self.event_logger.log(
            self.ws_epoch,
            "tool_call_running",
            json!({
                "call_id": call_id,
                "tool_name": spec.name,
                "turn_epoch": turn_epoch,
            }),
        );

        let coord = Arc::clone(self);
        let call_id_task = call_id.clone();
        let user_text_task = user_text.clone();
        let raw_xml_task = call.raw_xml.clone();
        let spec_task = spec.clone();

        let handle = tokio::spawn(async move {
            let grace_ms = coord.tool_runtime.filler_grace_ms;
            let mut exec_fut = std::pin::pin!(tool.invoke(call.arguments));
            let filler_sleep = tokio::time::sleep(Duration::from_millis(grace_ms));
            tokio::pin!(filler_sleep);
            let mut filler_sent = false;

            let exec_result = loop {
                tokio::select! {
                    biased;
                    res = &mut exec_fut => break res,
                    _ = &mut filler_sleep, if !filler_sent => {
                        filler_sent = true;
                        if coord.current_turn_epoch.load(Ordering::Acquire) == turn_epoch {
                            let chunks_i16 = coord.tool_runtime.filler_cache.next_clip_i16_chunks();
                            if !chunks_i16.is_empty()
                                && let Ok(Some(first_chunk_i16)) =
                                    coord.session.play_filler_clip(turn_epoch, chunks_i16).await
                                && coord.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                            {
                                let _ = push_tx.send(P1aServerPush::AudioPcm24kI16(first_chunk_i16));
                            }
                        }
                    }
                }
            };

            // Clear in-flight slot if it still points to this call.
            if let Ok(mut guard) = coord.in_flight.lock()
                && guard.as_ref().is_some_and(|a| a.call_id == call_id_task)
            {
                *guard = None;
            }

            // Turn epoch fence: if user already barged in / switched turns, silently drop.
            if coord.current_turn_epoch.load(Ordering::Acquire) != turn_epoch {
                let _ = coord
                    .session
                    .record_cancelled_tool_response(
                        call_id_task,
                        turn_epoch,
                        user_text_task,
                        raw_xml_task,
                        CANCELLED_BARGE_IN_TOOL_RESPONSE.to_string(),
                    )
                    .await;
                return;
            }

            let elapsed_ms = started_at.elapsed().as_millis() as u64;
            let (status, trimmed_resp, error_opt) = match exec_result {
                Ok(raw) => (AsyncTaskStatus::Completed, trim_tool_response(&raw), None),
                Err(err) => {
                    let msg = err.to_string();
                    (
                        AsyncTaskStatus::Failed,
                        trim_tool_response(&format!(r#"{{"error":"{msg}"}}"#)),
                        Some(msg),
                    )
                }
            };

            match coord
                .session
                .inject_tool_response_and_speak(
                    call_id_task.clone(),
                    turn_epoch,
                    user_text_task,
                    raw_xml_task,
                    trimmed_resp.clone(),
                )
                .await
            {
                Ok(Some(spoken_out)) => {
                    if coord.current_turn_epoch.load(Ordering::Acquire) != turn_epoch {
                        return;
                    }
                    let _ = push_tx.send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                        call_id: call_id_task.clone(),
                        tool_name: spec_task.name.clone(),
                        mode: ToolExecMode::Foreground,
                        side_effect: spec_task.side_effect,
                        status,
                        turn_epoch: Some(turn_epoch),
                        task_id: None,
                        elapsed_ms: Some(elapsed_ms),
                        summary: Some(trimmed_resp),
                        error: error_opt,
                        awaiting_confirmation: false,
                    }));
                    let _ = push_tx.send(P1aServerPush::Message(
                        P1aServerMessage::from_chunk_output(&spoken_out),
                    ));
                    if let Some(pcm) = spoken_out.audio_pcm_24k
                        && !pcm.is_empty()
                    {
                        let _ = push_tx.send(P1aServerPush::AudioPcm24k(pcm));
                    }
                    coord.event_logger.log(
                        coord.ws_epoch,
                        "tool_call_completed",
                        json!({
                            "call_id": call_id_task,
                            "tool_name": spec_task.name,
                            "turn_epoch": turn_epoch,
                            "elapsed_ms": elapsed_ms,
                            "filler_sent": filler_sent,
                        }),
                    );
                    if spoken_out.kv_compacted {
                        let mut payload = json!({
                            "chunk_index": spoken_out.chunk_index,
                            "turn_id": spoken_out.turn_id,
                            "trigger": "tool_response_speak",
                        });
                        if let Some(stats) = spoken_out.kv_compaction {
                            payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
                            payload["prefill_tokens"] = json!(stats.prefill_tokens);
                            payload["rebuild_ms"] = json!(stats.rebuild_ms);
                        }
                        coord
                            .event_logger
                            .log(coord.ws_epoch, "kv_compacted", payload);
                    }
                }
                Ok(None) => {
                    // Session rejected stale turn_epoch silently; G1 cancelled response already recorded.
                }
                Err(err) => {
                    let _ = push_tx.send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                        call_id: call_id_task,
                        tool_name: spec_task.name,
                        mode: ToolExecMode::Foreground,
                        side_effect: spec_task.side_effect,
                        status: AsyncTaskStatus::Failed,
                        turn_epoch: Some(turn_epoch),
                        task_id: None,
                        elapsed_ms: Some(elapsed_ms),
                        summary: None,
                        error: Some(err.to_string()),
                        awaiting_confirmation: false,
                    }));
                }
            }
        });

        if let Ok(mut guard) = self.in_flight.lock()
            && let Some(prev) = guard.replace(ActiveForegroundTool {
                call_id,
                tool_name: spec.name,
                side_effect: spec.side_effect,
                turn_epoch,
                user_text,
                raw_xml: call.raw_xml,
                started_at,
                abort_handle: handle.abort_handle(),
            })
        {
            prev.abort_handle.abort();
        }
    }
}

struct ActiveForegroundEscalation {
    turn_epoch: u64,
    cancel_flag: Arc<AtomicBool>,
    abort_handle: tokio::task::AbortHandle,
}

/// Per-connection asynchronous foreground `Model escalation` orchestrator implementing:
/// - `250 ms` grace timer before playing a rotating pre-cached `FillerKind::Thinking` clip
///   through `play_filler_clip` (`LiveEchoGuard` + barge-in controlled);
/// - `6 s` first-clause timeout & upstream error fail-open fallback to local 2B direct speak;
/// - `30 s` total streaming timeout & `turn_epoch`-fenced incremental `ClauseAudio` TTS pushes;
/// - Instant cooperative upstream SSE cancellation via `Arc<AtomicBool>` on `YIELD_BARGE_IN`,
///   `reset`, or disconnect.
struct ForegroundEscalationCoordinator {
    ws_epoch: u64,
    current_turn_epoch: AtomicU64,
    in_flight: Mutex<Option<ActiveForegroundEscalation>>,
    session: Arc<dyn P1aSessionPort>,
    tool_runtime: P1aToolRuntimeHandle,
    event_logger: Arc<EventLogger>,
}

impl ForegroundEscalationCoordinator {
    fn new(
        ws_epoch: u64,
        session: Arc<dyn P1aSessionPort>,
        tool_runtime: P1aToolRuntimeHandle,
        event_logger: Arc<EventLogger>,
    ) -> Self {
        Self {
            ws_epoch,
            current_turn_epoch: AtomicU64::new(0),
            in_flight: Mutex::new(None),
            session,
            tool_runtime,
            event_logger,
        }
    }

    fn sync_turn_epoch(&self, turn_epoch: u64) {
        let prev = self.current_turn_epoch.load(Ordering::Acquire);
        if turn_epoch > prev {
            self.current_turn_epoch.store(turn_epoch, Ordering::Release);
        }
    }

    fn cancel_all_silent(&self, reset_epoch: bool) {
        if let Ok(mut guard) = self.in_flight.lock()
            && let Some(active) = guard.take()
        {
            active.cancel_flag.store(true, Ordering::Release);
            active.abort_handle.abort();
        }
        if reset_epoch {
            self.current_turn_epoch.store(0, Ordering::Release);
        }
    }

    fn cancel_active_for_barge_in(&self) {
        self.current_turn_epoch.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.in_flight.lock()
            && let Some(active) = guard.take()
        {
            active.cancel_flag.store(true, Ordering::Release);
            active.abort_handle.abort();
        }
    }

    fn start_escalation(
        self: &Arc<Self>,
        turn_epoch: u64,
        user_text: String,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) {
        self.cancel_all_silent(false);
        self.sync_turn_epoch(turn_epoch);

        let coord = Arc::clone(self);
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_task = Arc::clone(&cancel_flag);
        let started_at = Instant::now();

        let handle = tokio::spawn(async move {
            let cfg = coord.tool_runtime.escalation_provider.config().clone();
            let ctx = coord
                .session
                .recent_conversation_context(MAX_ESCALATION_HISTORY_TURNS)
                .await
                .unwrap_or_default();
            if cancel_task.load(Ordering::Acquire)
                || coord.current_turn_epoch.load(Ordering::Acquire) != turn_epoch
            {
                cancel_task.store(true, Ordering::Release);
                return;
            }

            let req = EscalationRequest {
                turn_epoch,
                user_text: user_text.clone(),
                session_summary: ctx.session_summary,
                recent_entries: ctx.recent_entries,
                max_chars: cfg.max_chars,
            };
            let mut rx = coord
                .tool_runtime
                .escalation_provider
                .start_stream(req, Arc::clone(&cancel_task));

            let first_timeout_dur = Duration::from_millis(cfg.first_clause_timeout_ms.max(100));
            let total_timeout_dur = Duration::from_millis(
                cfg.total_timeout_ms
                    .max(cfg.first_clause_timeout_ms.max(100)),
            );
            let filler_sleep = tokio::time::sleep(Duration::from_millis(cfg.filler_grace_ms));
            tokio::pin!(filler_sleep);
            let first_timeout = tokio::time::sleep(first_timeout_dur);
            tokio::pin!(first_timeout);
            let total_timeout = tokio::time::sleep(total_timeout_dur);
            tokio::pin!(total_timeout);

            let mut filler_sent = false;
            let mut first_clause_opt: Option<String> = None;
            let mut fallback_reason: Option<String> = None;

            // Phase 1: wait for 1st clause with 250 ms thinking filler & 6 s first-clause timeout.
            loop {
                tokio::select! {
                    biased;
                    ev = rx.recv() => {
                        match ev {
                            Some(EscalationStreamEvent::Clause(clause)) => {
                                let trimmed = clause.trim().to_string();
                                if !trimmed.is_empty() {
                                    first_clause_opt = Some(trimmed);
                                    break;
                                }
                            }
                            Some(EscalationStreamEvent::Done { .. }) | None => {
                                fallback_reason = Some("empty_stream".into());
                                break;
                            }
                            Some(EscalationStreamEvent::Error(err)) => {
                                fallback_reason = Some(err);
                                break;
                            }
                        }
                    }
                    _ = &mut filler_sleep, if cfg.filler_enabled && !filler_sent => {
                        filler_sent = true;
                        if !cancel_task.load(Ordering::Acquire)
                            && coord.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                        {
                            let chunks_i16 = coord
                                .tool_runtime
                                .filler_cache
                                .next_clip_i16_chunks_for(FillerKind::Thinking);
                            if !chunks_i16.is_empty()
                                && let Ok(Some(first_chunk_i16)) =
                                    coord.session.play_filler_clip(turn_epoch, chunks_i16).await
                                && !cancel_task.load(Ordering::Acquire)
                                && coord.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                            {
                                let _ = push_tx.send(P1aServerPush::AudioPcm24kI16(first_chunk_i16));
                                coord.event_logger.log(
                                    coord.ws_epoch,
                                    "escalation_thinking_filler",
                                    json!({
                                        "turn_epoch": turn_epoch,
                                        "elapsed_ms": started_at.elapsed().as_millis() as u64,
                                    }),
                                );
                            }
                        }
                    }
                    _ = &mut first_timeout => {
                        fallback_reason = Some("first_clause_timeout".into());
                        break;
                    }
                }
            }

            if cancel_task.load(Ordering::Acquire)
                || coord.current_turn_epoch.load(Ordering::Acquire) != turn_epoch
            {
                cancel_task.store(true, Ordering::Release);
                return;
            }

            // Fail-open fallback to local 2B if no first clause arrived before error/EOF/6s timeout.
            let Some(first_clause) = first_clause_opt else {
                cancel_task.store(true, Ordering::Release);
                let reason = fallback_reason.unwrap_or_else(|| "escalation_unavailable".into());
                let elapsed_ms = started_at.elapsed().as_millis() as u64;
                eprintln!(
                    "[serve-p1a ws#{}] ESCALATION_FALLBACK_LOCAL epoch={} ms={} filler={} reason={} user={:?}",
                    coord.ws_epoch, turn_epoch, elapsed_ms, filler_sent, reason, user_text,
                );
                coord.event_logger.log(
                    coord.ws_epoch,
                    "escalation_fallback_local",
                    json!({
                        "turn_epoch": turn_epoch,
                        "model": cfg.model,
                        "reason": reason,
                        "elapsed_ms": elapsed_ms,
                        "filler_sent": filler_sent,
                        "user_text": user_text,
                    }),
                );
                if let Ok(Some(direct_out)) = coord
                    .session
                    .speak_direct_for_suppressed_tool(turn_epoch, user_text)
                    .await
                    && coord.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                {
                    let _ = push_tx.send(P1aServerPush::Message(
                        P1aServerMessage::from_chunk_output(&direct_out),
                    ));
                    if let Some(pcm) = direct_out.audio_pcm_24k
                        && !pcm.is_empty()
                    {
                        let _ = push_tx.send(P1aServerPush::AudioPcm24k(pcm));
                    }
                }
                if let Ok(mut guard) = coord.in_flight.lock()
                    && guard.as_ref().is_some_and(|a| a.turn_epoch == turn_epoch)
                {
                    *guard = None;
                }
                return;
            };

            // Phase 2: 1st clause arrived -> open external ClauseAudio TTS & stream remaining clauses.
            let first_clause_ms = started_at.elapsed().as_millis() as u64;
            match coord
                .session
                .begin_external_speak(
                    turn_epoch,
                    user_text.clone(),
                    "model_escalation".into(),
                    Some(first_clause.clone()),
                )
                .await
            {
                Ok(Some(onset_out)) => {
                    if cancel_task.load(Ordering::Acquire)
                        || coord.current_turn_epoch.load(Ordering::Acquire) != turn_epoch
                    {
                        cancel_task.store(true, Ordering::Release);
                        return;
                    }
                    eprintln!(
                        "[serve-p1a ws#{}] ESCALATION_ONSET epoch={} model={} first_clause_ms={} filler={} text={:?}",
                        coord.ws_epoch,
                        turn_epoch,
                        cfg.model,
                        first_clause_ms,
                        filler_sent,
                        first_clause,
                    );
                    coord.event_logger.log(
                        coord.ws_epoch,
                        "escalation_speak_onset",
                        json!({
                            "turn_epoch": turn_epoch,
                            "model": cfg.model,
                            "first_clause_ms": first_clause_ms,
                            "filler_sent": filler_sent,
                            "first_clause": first_clause,
                            "user_text": user_text,
                        }),
                    );
                    let _ = push_tx.send(P1aServerPush::Message(
                        P1aServerMessage::from_chunk_output(&onset_out),
                    ));
                    if let Some(pcm) = onset_out.audio_pcm_24k
                        && !pcm.is_empty()
                    {
                        let _ = push_tx.send(P1aServerPush::AudioPcm24k(pcm));
                    }
                }
                Ok(None) | Err(_) => {
                    cancel_task.store(true, Ordering::Release);
                    return;
                }
            }

            let mut pushed_clauses = 1usize;
            let mut total_chars = first_clause.chars().count();
            let mut truncated_at_limit = false;
            loop {
                tokio::select! {
                    biased;
                    ev = rx.recv() => {
                        if cancel_task.load(Ordering::Acquire)
                            || coord.current_turn_epoch.load(Ordering::Acquire) != turn_epoch
                        {
                            cancel_task.store(true, Ordering::Release);
                            break;
                        }
                        match ev {
                            Some(EscalationStreamEvent::Clause(clause)) => {
                                total_chars += clause.chars().count();
                                match coord.session.push_external_clause(turn_epoch, clause).await {
                                    Ok(true) => pushed_clauses += 1,
                                    Ok(false) | Err(_) => {
                                        cancel_task.store(true, Ordering::Release);
                                        break;
                                    }
                                }
                            }
                            Some(EscalationStreamEvent::Done { total_chars: tc, truncated_at_limit: trunc }) => {
                                total_chars = total_chars.max(tc);
                                truncated_at_limit = trunc;
                                let _ = coord.session.finish_external_stream(turn_epoch).await;
                                break;
                            }
                            None => {
                                let _ = coord.session.finish_external_stream(turn_epoch).await;
                                break;
                            }
                            Some(EscalationStreamEvent::Error(err)) => {
                                coord.event_logger.log(
                                    coord.ws_epoch,
                                    "escalation_stream_error_after_onset",
                                    json!({
                                        "turn_epoch": turn_epoch,
                                        "error": err,
                                        "pushed_clauses": pushed_clauses,
                                    }),
                                );
                                let _ = coord.session.finish_external_stream(turn_epoch).await;
                                break;
                            }
                        }
                    }
                    _ = &mut total_timeout => {
                        cancel_task.store(true, Ordering::Release);
                        coord.event_logger.log(
                            coord.ws_epoch,
                            "escalation_total_timeout",
                            json!({
                                "turn_epoch": turn_epoch,
                                "elapsed_ms": started_at.elapsed().as_millis() as u64,
                                "pushed_clauses": pushed_clauses,
                            }),
                        );
                        let _ = coord.session.finish_external_stream(turn_epoch).await;
                        break;
                    }
                }
            }

            coord.event_logger.log(
                coord.ws_epoch,
                "escalation_stream_done",
                json!({
                    "turn_epoch": turn_epoch,
                    "model": cfg.model,
                    "elapsed_ms": started_at.elapsed().as_millis() as u64,
                    "clauses": pushed_clauses,
                    "total_chars": total_chars,
                    "truncated_at_limit": truncated_at_limit,
                    "cancelled": cancel_task.load(Ordering::Acquire),
                }),
            );

            if let Ok(mut guard) = coord.in_flight.lock()
                && guard.as_ref().is_some_and(|a| a.turn_epoch == turn_epoch)
            {
                *guard = None;
            }
        });

        if let Ok(mut guard) = self.in_flight.lock()
            && let Some(prev) = guard.replace(ActiveForegroundEscalation {
                turn_epoch,
                cancel_flag,
                abort_handle: handle.abort_handle(),
            })
        {
            prev.cancel_flag.store(true, Ordering::Release);
            prev.abort_handle.abort();
        }
    }
}

fn build_ready_message(
    meta: &P1aServerMetadata,
    active_audio_temperature: f32,
    session_epoch: u64,
) -> P1aServerMessage {
    P1aServerMessage::Ready {
        protocol: "p1a_continuous".into(),
        model: meta.model_name.clone(),
        gates: meta.gates_name.clone(),
        backend: meta.run_spec.resolved_backend_label().into(),
        precision: meta.run_spec.precision.as_str().into(),
        audio_in_hz: AUDIO_IN_SAMPLE_RATE,
        audio_out_hz: AUDIO_OUT_SAMPLE_RATE,
        chunk_ms: CHUNK_MS,
        in_samples_per_chunk: AUDIO_IN_SAMPLES_PER_CHUNK,
        audio_temperature: active_audio_temperature,
        speak_mode: meta.run_spec.speak_mode.as_str().into(),
        live_mic_conditioner: meta.live_mic_conditioner_enabled,
        tau_speak: meta.tau_speak,
        tau_bc: meta.tau_bc,
        tau_barge: meta.tau_barge,
        session_epoch,
    }
}

fn build_health_response(state: &P1aServerState) -> P1aHealthResponse {
    let stats = state.session.runtime_stats();
    let spec = &state.meta.run_spec;
    P1aHealthResponse {
        ok: true,
        protocol: "p1a_continuous".into(),
        model: state.meta.model_name.clone(),
        gates: state.meta.gates_name.clone(),
        backend: spec.resolved_backend_label().into(),
        precision: spec.precision.as_str().into(),
        loop_depth: state.meta.loop_depth,
        barge_enc_dim: state.meta.barge_enc_dim,
        audio_in_sample_rate: AUDIO_IN_SAMPLE_RATE,
        audio_out_sample_rate: AUDIO_OUT_SAMPLE_RATE,
        chunk_ms: CHUNK_MS,
        audio_temperature: spec.audio_temperature,
        audio_rep_penalty: spec.audio_rep_penalty,
        audio_rep_window: spec.audio_rep_window,
        text_rep_penalty: spec.text_rep_penalty,
        first_clause_max_chars: spec.first_clause_max_chars,
        clause_max_chars: spec.clause_max_chars,
        speak_mode: spec.speak_mode.as_str().into(),
        live_mic_conditioner: state.meta.live_mic_conditioner_enabled,
        tau_speak: state.meta.tau_speak,
        tau_bc: state.meta.tau_bc,
        tau_barge: state.meta.tau_barge,
        ws_path: "/ws".into(),
        active_connections: state.active_connections.load(Ordering::Acquire),
        session_state: stats.session_state.as_str().into(),
        completed_turns: stats.completed_turns,
        echo_suppressed_total: stats.echo_suppressed_total,
        barge_in_total: stats.barge_in_total,
        log_file: state.event_logger.path_string(),
        tools_enabled: state.meta.tools_enabled,
        tool_count: state.meta.tool_count,
        mcp_server_count: state.tool_runtime.mcp_server_count,
        background_tasks_running: state.tool_runtime.background_hub.running_count(),
        pending_announcements: state
            .tool_runtime
            .background_hub
            .pending_announcement_count(),
        tool_router_enabled: state.tool_runtime.tool_router.is_enabled(),
        tool_routing_mode: state
            .tool_runtime
            .tool_router
            .routing_mode()
            .as_str()
            .into(),
        escalation_enabled: state.tool_runtime.escalation_provider.is_enabled(),
        escalation_model: state
            .tool_runtime
            .escalation_provider
            .config()
            .model
            .clone(),
    }
}

fn build_health_payload(state: &P1aServerState) -> Value {
    serde_json::to_value(build_health_response(state)).unwrap_or_else(|_| json!({ "ok": false }))
}

struct ActiveConnGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

struct PushChannelGuard {
    session: Arc<dyn P1aSessionPort>,
    ws_epoch: u64,
}

impl Drop for PushChannelGuard {
    fn drop(&mut self) {
        self.session.detach_push_channel(self.ws_epoch);
    }
}

async fn send_superseded_and_close_async<W: AsyncWrite + Unpin>(writer: &mut W) {
    let notice = P1aServerMessage::superseded(
        "A newer WebSocket session took ownership of the live P1a engine.",
    );
    let _ = write_ws_server_msg_async(writer, &notice).await;
    let _ = write_ws_with_timeout(write_ws_close_async(writer)).await;
}

async fn handle_ws_session_async(
    mut reader: TokioBufReader<OwnedReadHalf>,
    mut writer: OwnedWriteHalf,
    state: Arc<P1aServerState>,
    client_key: &str,
) {
    let accept = ws_accept_key(client_key);
    let handshake = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    if write_ws_with_timeout(async {
        writer.write_all(handshake.as_bytes()).await?;
        writer.flush().await
    })
    .await
    .is_err()
    {
        return;
    }

    let my_epoch = state.active_ws_epoch.fetch_add(1, Ordering::AcqRel) + 1;
    let mut epoch_rx = state.epoch_tx.subscribe();
    let _ = state.epoch_tx.send(my_epoch);
    let observed_epoch = *epoch_rx.borrow_and_update();
    if observed_epoch != my_epoch || state.active_ws_epoch.load(Ordering::Acquire) != my_epoch {
        send_superseded_and_close_async(&mut writer).await;
        return;
    }

    // Fresh connection cleanly cancels any lingering background tasks/announcements from a prior
    // (possibly superseded) connection and resets the live P1a session to a known listening state.
    state.tool_runtime.background_hub.cancel_all();
    state
        .tool_runtime
        .summary_coordinator
        .reset_epoch(my_epoch, 0);
    let active_temp = match state
        .session
        .reset(
            Some(state.meta.run_spec.seed),
            Some(state.meta.run_spec.audio_temperature),
        )
        .await
    {
        Ok(t) => t,
        Err(err) => {
            let _ =
                write_ws_server_msg_async(&mut writer, &P1aServerMessage::error(err.to_string()))
                    .await;
            let _ = write_ws_with_timeout(write_ws_close_async(&mut writer)).await;
            return;
        }
    };

    if state.active_ws_epoch.load(Ordering::Acquire) != my_epoch {
        send_superseded_and_close_async(&mut writer).await;
        return;
    }

    let ready_msg = build_ready_message(&state.meta, active_temp, my_epoch);
    if let Err(err) = write_ws_server_msg_async(&mut writer, &ready_msg).await {
        eprintln!("[serve-p1a ws#{my_epoch}] DISCONNECTED reason=write_ready_error:{err}");
        state.event_logger.log(
            my_epoch,
            "disconnected",
            json!({"reason": format!("write_ready_error: {err}")}),
        );
        return;
    }

    let (push_tx, mut push_rx) = tokio_mpsc::unbounded_channel::<P1aServerPush>();
    state.session.attach_push_channel(my_epoch, push_tx.clone());
    let _push_guard = PushChannelGuard {
        session: Arc::clone(&state.session),
        ws_epoch: my_epoch,
    };
    let tool_coordinator = Arc::new(ForegroundToolCoordinator::new(
        my_epoch,
        Arc::clone(&state.session),
        state.tool_runtime.clone(),
        Arc::clone(&state.event_logger),
    ));
    let escalation_coordinator = Arc::new(ForegroundEscalationCoordinator::new(
        my_epoch,
        Arc::clone(&state.session),
        state.tool_runtime.clone(),
        Arc::clone(&state.event_logger),
    ));

    eprintln!(
        "[serve-p1a ws#{my_epoch}] CONNECTED speak_mode={} live_mic_conditioner={} tau_speak={:.2} tau_barge={:.2}",
        state.meta.run_spec.speak_mode.as_str(),
        state.meta.live_mic_conditioner_enabled,
        state.meta.tau_speak,
        state.meta.tau_barge,
    );
    state.event_logger.log(
        my_epoch,
        "connected",
        json!({
            "speak_mode": state.meta.run_spec.speak_mode.as_str(),
            "live_mic_conditioner": state.meta.live_mic_conditioner_enabled,
            "audio_temperature": active_temp,
            "tau_speak": state.meta.tau_speak,
            "tau_bc": state.meta.tau_bc,
            "tau_barge": state.meta.tau_barge,
        }),
    );

    // Dedicated cancellation-safe WS frame reader task feeding `ws_in_rx` so `tokio::select!`
    // never drops a partially read RFC 6455 frame when a push event or supersede fires.
    let (ws_in_tx, mut ws_in_rx) =
        tokio_mpsc::channel::<std::io::Result<Option<WsMessage>>>(WS_INBOUND_CHANNEL_CAP);
    let reader_task = tokio::spawn(async move {
        loop {
            let res = read_ws_message_async(&mut reader).await;
            let stop = matches!(res, Ok(None) | Ok(Some(WsMessage::Close)) | Err(_));
            if ws_in_tx.send(res).await.is_err() || stop {
                break;
            }
        }
    });

    let mut push_open = true;
    let mut idle_since: Option<Instant> = Some(Instant::now());
    let mut pending_idle_asr_since: Option<Instant> = None;
    let mut proactive_speaking_active = false;
    let announce_notify = state
        .tool_runtime
        .background_hub
        .announcements()
        .notify_handle();
    let announce_idle_dur = Duration::from_millis(state.tool_runtime.announcement_idle_ms);
    let idle_asr_dur = Duration::from_millis(IDLE_ASR_WALL_CLOCK_MS);
    let mut disconnect_reason = String::new();
    loop {
        if state.active_ws_epoch.load(Ordering::Acquire) != my_epoch {
            send_superseded_and_close_async(&mut writer).await;
            disconnect_reason = "superseded".to_string();
            break;
        }

        let has_pending_announcement = state.meta.tools_enabled
            && state
                .tool_runtime
                .background_hub
                .pending_announcement_count()
                > 0;
        let idle_wait_dur = if has_pending_announcement && !proactive_speaking_active {
            idle_since.map(|since| announce_idle_dur.saturating_sub(since.elapsed()))
        } else {
            None
        };
        let idle_asr_wait_dur = if !proactive_speaking_active {
            pending_idle_asr_since.map(|since| idle_asr_dur.saturating_sub(since.elapsed()))
        } else {
            None
        };

        let msg = tokio::select! {
            biased;
            changed = epoch_rx.changed() => {
                if changed.is_err() || *epoch_rx.borrow_and_update() != my_epoch {
                    send_superseded_and_close_async(&mut writer).await;
                    disconnect_reason = "superseded".to_string();
                    break;
                }
                continue;
            }
            push_opt = push_rx.recv(), if push_open => {
                if state.active_ws_epoch.load(Ordering::Acquire) != my_epoch {
                    send_superseded_and_close_async(&mut writer).await;
                    disconnect_reason = "superseded".to_string();
                    break;
                }
                match push_opt {
                    Some(push) => {
                        if let Err(e) = write_server_push_async(&mut writer, &push).await {
                            disconnect_reason = format!("write_push_error: {e}");
                            break;
                        }
                    }
                    None => {
                        push_open = false;
                    }
                }
                continue;
            }
            ws_opt = ws_in_rx.recv() => {
                if state.active_ws_epoch.load(Ordering::Acquire) != my_epoch {
                    send_superseded_and_close_async(&mut writer).await;
                    disconnect_reason = "superseded".to_string();
                    break;
                }
                match ws_opt {
                    Some(Ok(Some(m))) => m,
                    Some(Ok(None)) | None => {
                        disconnect_reason = "client_eof".to_string();
                        break;
                    }
                    Some(Err(e)) => {
                        disconnect_reason = format!("read_error: {e}");
                        break;
                    }
                }
            }
            // Preemptible >= 320 ms idle ASR wall-clock fallback (handles muted / paused mic after
            // speak_done; lower priority than `ws_in_rx` so any arriving user speech preempts).
            _ = async {
                match idle_asr_wait_dur {
                    Some(wait) => tokio::time::sleep(wait).await,
                    None => std::future::pending::<()>().await,
                }
            }, if idle_asr_wait_dur.is_some() => {
                pending_idle_asr_since = None;
                if ws_in_rx.is_empty()
                    && let Ok(Some(tr)) = state.session.run_post_turn_asr().await
                    && let Err(e) =
                        emit_user_transcript_and_log(&state, my_epoch, &mut writer, &tr).await
                {
                    disconnect_reason = format!("write_idle_user_asr_error: {e}");
                    break;
                }
                continue;
            }
            // Proactive `Pending announcement` idle timer: fires once user has been silent >= 1.0 s
            // even when mic streaming is paused / muted (no PCM frames arriving).
            _ = async {
                match idle_wait_dur {
                    Some(wait) => tokio::time::sleep(wait).await,
                    None => std::future::pending::<()>().await,
                }
            }, if idle_wait_dur.is_some() => {
                let elapsed_ms = idle_since
                    .map(|since| since.elapsed().as_millis() as u64)
                    .unwrap_or(0)
                    .max(state.tool_runtime.announcement_idle_ms);
                match state.session.poll_pending_announcement(elapsed_ms).await {
                    Ok(Some(out)) => {
                        state.event_logger.log(
                            my_epoch,
                            "background_announcement_speak",
                            json!({
                                "chunk_index": out.chunk_index,
                                "event": out.event,
                                "text_delta": out.text_delta,
                            }),
                        );
                        if out.kv_compacted {
                            let mut payload = json!({
                                "chunk_index": out.chunk_index,
                                "turn_id": out.turn_id,
                                "trigger": "background_announcement_speak",
                            });
                            if let Some(stats) = out.kv_compaction {
                                payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
                                payload["prefill_tokens"] = json!(stats.prefill_tokens);
                                payload["rebuild_ms"] = json!(stats.rebuild_ms);
                            }
                            state.event_logger.log(my_epoch, "kv_compacted", payload);
                        }
                        let telemetry = P1aServerMessage::from_chunk_output(&out);
                        if let Err(e) = write_ws_server_msg_async(&mut writer, &telemetry).await {
                            disconnect_reason = format!("write_announcement_telemetry_error: {e}");
                            break;
                        }
                        if let Some(ref pcm_24k) = out.audio_pcm_24k
                            && !pcm_24k.is_empty()
                        {
                            let raw = pcm_f32_to_le_i16_bytes(pcm_24k);
                            if let Err(e) =
                                write_ws_with_timeout(write_ws_binary_async(&mut writer, &raw))
                                    .await
                            {
                                disconnect_reason = format!("write_announcement_audio_error: {e}");
                                break;
                            }
                        }
                        let still_speaking = out.state == P1aLiveState::Speaking
                            && !matches!(
                                out.event.as_deref(),
                                Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                            );
                        if still_speaking {
                            proactive_speaking_active = true;
                            idle_since = None;
                        } else {
                            proactive_speaking_active = false;
                            idle_since = Some(Instant::now());
                        }
                    }
                    Ok(None) => {
                        // Session is busy or has not met the idle threshold yet; re-check briefly.
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                    Err(err) => {
                        let _ = write_ws_server_msg_async(
                            &mut writer,
                            &P1aServerMessage::error(err.to_string()),
                        )
                        .await;
                        idle_since = Some(Instant::now());
                    }
                }
                continue;
            }
            // Wake immediately when a background task completes and enqueues an announcement.
            _ = announce_notify.notified(),
                if state.meta.tools_enabled && !has_pending_announcement && !proactive_speaking_active => {
                continue;
            }
            // Continue multi-chunk proactive announcement smoothly even if client mic is paused.
            _ = tokio::time::sleep(Duration::from_millis(u64::from(CHUNK_MS))),
                if proactive_speaking_active => {
                let silent_pcm = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
                match state.session.step_chunk(silent_pcm).await {
                    Ok(out) => {
                        let telemetry = P1aServerMessage::from_chunk_output(&out);
                        if let Err(e) = write_ws_server_msg_async(&mut writer, &telemetry).await {
                            disconnect_reason = format!("write_proactive_cont_error: {e}");
                            break;
                        }
                        if let Some(ref pcm_24k) = out.audio_pcm_24k
                            && !pcm_24k.is_empty()
                        {
                            let raw = pcm_f32_to_le_i16_bytes(pcm_24k);
                            if let Err(e) =
                                write_ws_with_timeout(write_ws_binary_async(&mut writer, &raw))
                                    .await
                            {
                                disconnect_reason = format!("write_proactive_audio_error: {e}");
                                break;
                            }
                        }
                        if out.state != P1aLiveState::Speaking
                            || matches!(
                                out.event.as_deref(),
                                Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                            )
                        {
                            proactive_speaking_active = false;
                            idle_since = Some(Instant::now());
                        }
                    }
                    Err(_) => {
                        proactive_speaking_active = false;
                        idle_since = Some(Instant::now());
                    }
                }
                continue;
            }
        };

        match msg {
            WsMessage::Close => {
                let _ = write_ws_with_timeout(write_ws_close_async(&mut writer)).await;
                disconnect_reason = "client_close".to_string();
                break;
            }
            WsMessage::Ping(payload) => {
                if let Err(e) =
                    write_ws_with_timeout(write_ws_pong_async(&mut writer, &payload)).await
                {
                    disconnect_reason = format!("write_pong_error: {e}");
                    break;
                }
            }
            WsMessage::Pong(_) => {}
            WsMessage::Text(text) => {
                let parsed: P1aClientControl = match serde_json::from_str(&text) {
                    Ok(v) => v,
                    Err(e) => {
                        let err_msg = P1aServerMessage::error(format!("invalid control JSON: {e}"));
                        if let Err(we) = write_ws_server_msg_async(&mut writer, &err_msg).await {
                            disconnect_reason = format!("write_error_msg: {we}");
                            break;
                        }
                        continue;
                    }
                };
                match parsed {
                    P1aClientControl::Ping { ts } => {
                        if let Err(e) =
                            write_ws_server_msg_async(&mut writer, &P1aServerMessage::pong(ts))
                                .await
                        {
                            disconnect_reason = format!("write_pong_json_error: {e}");
                            break;
                        }
                    }
                    P1aClientControl::Reset {
                        seed,
                        audio_temperature,
                    } => {
                        tool_coordinator.cancel_all_silent(true);
                        escalation_coordinator.cancel_all_silent(true);
                        state.tool_runtime.background_hub.cancel_all();
                        state
                            .tool_runtime
                            .summary_coordinator
                            .reset_epoch(my_epoch, u64::MAX);
                        idle_since = Some(Instant::now());
                        pending_idle_asr_since = None;
                        proactive_speaking_active = false;
                        match state.session.reset(seed, audio_temperature).await {
                            Ok(temp) => {
                                if let Err(e) = write_ws_server_msg_async(
                                    &mut writer,
                                    &P1aServerMessage::reset_ok(temp),
                                )
                                .await
                                {
                                    disconnect_reason = format!("write_reset_ok_error: {e}");
                                    break;
                                }
                            }
                            Err(err) => {
                                if let Err(e) = write_ws_server_msg_async(
                                    &mut writer,
                                    &P1aServerMessage::error(err.to_string()),
                                )
                                .await
                                {
                                    disconnect_reason = format!("write_reset_err_error: {e}");
                                    break;
                                }
                            }
                        }
                    }
                    P1aClientControl::Config { audio_temperature } => {
                        if let Some(temp) = audio_temperature {
                            match state.session.set_audio_temperature(temp).await {
                                Ok(applied) => {
                                    if let Err(e) = write_ws_server_msg_async(
                                        &mut writer,
                                        &P1aServerMessage::config_ok(applied),
                                    )
                                    .await
                                    {
                                        disconnect_reason = format!("write_config_ok_error: {e}");
                                        break;
                                    }
                                }
                                Err(err) => {
                                    if let Err(e) = write_ws_server_msg_async(
                                        &mut writer,
                                        &P1aServerMessage::error(err.to_string()),
                                    )
                                    .await
                                    {
                                        disconnect_reason = format!("write_config_err_error: {e}");
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    P1aClientControl::CancelTask { task_id } => {
                        state.event_logger.log(
                            my_epoch,
                            "cancel_task",
                            json!({ "task_id": task_id }),
                        );
                        if let Some(cancelled_ev) = state
                            .tool_runtime
                            .background_hub
                            .cancel_task(Some(&task_id), None)
                        {
                            if let Err(e) =
                                write_ws_server_msg_async(&mut writer, &cancelled_ev).await
                            {
                                disconnect_reason = format!("write_cancel_task_error: {e}");
                                break;
                            }
                        } else {
                            match state.session.cancel_task(task_id).await {
                                Ok(Some(ack)) => {
                                    if let Err(e) =
                                        write_ws_server_msg_async(&mut writer, &ack).await
                                    {
                                        disconnect_reason = format!("write_cancel_task_error: {e}");
                                        break;
                                    }
                                }
                                Ok(None) => {}
                                Err(err) => {
                                    if let Err(e) = write_ws_server_msg_async(
                                        &mut writer,
                                        &P1aServerMessage::error(err.to_string()),
                                    )
                                    .await
                                    {
                                        disconnect_reason = format!("write_cancel_err_error: {e}");
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    P1aClientControl::ConfirmTool { call_id, approved } => {
                        state.event_logger.log(
                            my_epoch,
                            "confirm_tool",
                            json!({ "call_id": call_id, "approved": approved }),
                        );
                        match tool_coordinator
                            .handle_confirm_tool(&call_id, approved, push_tx.clone())
                            .await
                        {
                            Ok(Some(msg)) => {
                                if let Err(e) = write_ws_server_msg_async(&mut writer, &msg).await {
                                    disconnect_reason = format!("write_confirm_tool_error: {e}");
                                    break;
                                }
                            }
                            Ok(None) => {}
                            Err(()) => match state.session.confirm_tool(call_id, approved).await {
                                Ok(Some(ack)) => {
                                    if let Err(e) =
                                        write_ws_server_msg_async(&mut writer, &ack).await
                                    {
                                        disconnect_reason =
                                            format!("write_confirm_tool_error: {e}");
                                        break;
                                    }
                                }
                                Ok(None) => {}
                                Err(err) => {
                                    if let Err(e) = write_ws_server_msg_async(
                                        &mut writer,
                                        &P1aServerMessage::error(err.to_string()),
                                    )
                                    .await
                                    {
                                        disconnect_reason = format!("write_confirm_err_error: {e}");
                                        break;
                                    }
                                }
                            },
                        }
                    }
                }
            }
            WsMessage::Binary(bytes) => {
                let pcm_16k = match pcm_le_i16_bytes_to_f32(&bytes) {
                    Ok(v) => v,
                    Err(e) => {
                        if let Err(we) = write_ws_server_msg_async(
                            &mut writer,
                            &P1aServerMessage::error(e.to_string()),
                        )
                        .await
                        {
                            disconnect_reason = format!("write_pcm_err_error: {we}");
                            break;
                        }
                        continue;
                    }
                };
                if pcm_16k.len() > AUDIO_IN_SAMPLES_PER_CHUNK * 2 {
                    let err_msg = P1aServerMessage::error(format!(
                        "audio frame has {} samples, expected <= {} (160 ms @ 16 kHz)",
                        pcm_16k.len(),
                        AUDIO_IN_SAMPLES_PER_CHUNK
                    ));
                    if let Err(we) = write_ws_server_msg_async(&mut writer, &err_msg).await {
                        disconnect_reason = format!("write_frame_len_err_error: {we}");
                        break;
                    }
                    continue;
                }

                match state.session.step_chunk(pcm_16k).await {
                    Ok(out) => {
                        if out.state == P1aLiveState::Listening && !out.is_speech {
                            if idle_since.is_none() {
                                idle_since = Some(Instant::now());
                            }
                            proactive_speaking_active = false;
                        } else {
                            idle_since = None;
                            if out.flush_playback
                                || out.state == P1aLiveState::BargeIn
                                || matches!(
                                    out.event.as_deref(),
                                    Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                                )
                            {
                                proactive_speaking_active = false;
                            }
                        }
                        let audio_samples = out.audio_pcm_24k.as_ref().map_or(0, Vec::len);
                        let chunk_audio_ms =
                            ((audio_samples as u64) * 1000) / u64::from(AUDIO_OUT_SAMPLE_RATE);
                        if let Some(ref ev_name) = out.event {
                            match ev_name.as_str() {
                                "SPEAK_ONSET" => {
                                    eprintln!(
                                        "[serve-p1a ws#{my_epoch}] SPEAK_ONSET ch=#{} p_spk={:.3} rms={:.1}dB snr={:+.1}dB ttfa={:.1}ms",
                                        out.chunk_index,
                                        out.p_spk,
                                        out.rms_db,
                                        out.snr_db,
                                        out.ttfa_first_audio_ms.unwrap_or(0.0),
                                    );
                                    state.event_logger.log(
                                        my_epoch,
                                        "speak_onset",
                                        json!({
                                            "chunk_index": out.chunk_index,
                                            "turn_id": out.turn_id,
                                            "p_spk": out.p_spk,
                                            "rms_db": out.rms_db,
                                            "snr_db": out.snr_db,
                                            "ttfa_first_audio_ms": out.ttfa_first_audio_ms,
                                        }),
                                    );
                                }
                                "YIELD_BARGE_IN" => {
                                    eprintln!(
                                        "[serve-p1a ws#{my_epoch}] BARGE_IN ch=#{} clause=#{} p_barge={:.3} rms={:.1}dB snr={:+.1}dB resid={:.1}dB corr={:.2} flush={}",
                                        out.chunk_index,
                                        out.clause_index,
                                        out.p_barge,
                                        out.rms_db,
                                        out.snr_db,
                                        out.echo_resid_rms_db,
                                        out.echo_corr,
                                        out.flush_playback,
                                    );
                                    state.event_logger.log(
                                        my_epoch,
                                        "barge_in",
                                        json!({
                                            "chunk_index": out.chunk_index,
                                            "turn_id": out.turn_id,
                                            "clause_index": out.clause_index,
                                            "p_barge": out.p_barge,
                                            "rms_db": out.rms_db,
                                            "snr_db": out.snr_db,
                                            "echo_resid_rms_db": out.echo_resid_rms_db,
                                            "echo_corr": out.echo_corr,
                                            "flush_playback": out.flush_playback,
                                        }),
                                    );
                                }
                                "UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP" => {
                                    eprintln!(
                                        "[serve-p1a ws#{my_epoch}] SPEAK_DONE ch=#{} event={} clauses={} total_audio_ms={}",
                                        out.chunk_index,
                                        ev_name,
                                        out.clause_index,
                                        out.turn_audio_ms,
                                    );
                                    state.event_logger.log(
                                        my_epoch,
                                        "speak_done",
                                        json!({
                                            "chunk_index": out.chunk_index,
                                            "turn_id": out.turn_id,
                                            "reason": ev_name,
                                            "clauses": out.clause_index,
                                            "total_audio_ms": out.turn_audio_ms,
                                        }),
                                    );
                                }
                                "BACKCHANNEL" => {
                                    eprintln!(
                                        "[serve-p1a ws#{my_epoch}] BACKCHANNEL ch=#{} p_bc={:.3} text={:?}",
                                        out.chunk_index, out.p_bc, out.text_delta,
                                    );
                                    state.event_logger.log(
                                        my_epoch,
                                        "backchannel",
                                        json!({
                                            "chunk_index": out.chunk_index,
                                            "p_bc": out.p_bc,
                                            "text": out.text_delta,
                                        }),
                                    );
                                }
                                "IDLE_LEAD_RESET" => {
                                    eprintln!(
                                        "[serve-p1a ws#{my_epoch}] IDLE_LEAD_RESET ch=#{} rms={:.1}dB",
                                        out.chunk_index, out.rms_db,
                                    );
                                    state.event_logger.log(
                                        my_epoch,
                                        "idle_lead_reset",
                                        json!({
                                            "chunk_index": out.chunk_index,
                                            "rms_db": out.rms_db,
                                        }),
                                    );
                                }
                                "LISTEN_GUARDRAIL_RESET" => {
                                    eprintln!(
                                        "[serve-p1a ws#{my_epoch}] LISTEN_GUARDRAIL_RESET ch=#{} rms={:.1}dB",
                                        out.chunk_index, out.rms_db,
                                    );
                                    let mut payload = json!({
                                        "chunk_index": out.chunk_index,
                                        "rms_db": out.rms_db,
                                    });
                                    if let Some(stats) = out.kv_compaction {
                                        payload["rebuild_mode"] =
                                            json!(stats.rebuild_mode.as_str());
                                        payload["prefill_tokens"] = json!(stats.prefill_tokens);
                                        payload["rebuild_ms"] = json!(stats.rebuild_ms);
                                    }
                                    state.event_logger.log(
                                        my_epoch,
                                        "listen_guardrail_reset",
                                        payload,
                                    );
                                }
                                _ => {}
                            }
                        }
                        if out.kv_compacted {
                            if let Some(stats) = out.kv_compaction {
                                eprintln!(
                                    "[serve-p1a ws#{my_epoch}] KV_COMPACTED ch=#{} turn=#{} event={:?} mode={} prefill_tokens={} rebuild_ms={:.3}",
                                    out.chunk_index,
                                    out.turn_id,
                                    out.event,
                                    stats.rebuild_mode.as_str(),
                                    stats.prefill_tokens,
                                    stats.rebuild_ms,
                                );
                            } else {
                                eprintln!(
                                    "[serve-p1a ws#{my_epoch}] KV_COMPACTED ch=#{} turn=#{} event={:?}",
                                    out.chunk_index, out.turn_id, out.event,
                                );
                            }
                            let mut payload = json!({
                                "chunk_index": out.chunk_index,
                                "turn_id": out.turn_id,
                                "trigger": out.event.as_deref().unwrap_or("step_chunk"),
                            });
                            if let Some(stats) = out.kv_compaction {
                                payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
                                payload["prefill_tokens"] = json!(stats.prefill_tokens);
                                payload["rebuild_ms"] = json!(stats.rebuild_ms);
                            }
                            state.event_logger.log(my_epoch, "kv_compacted", payload);
                            maybe_spawn_session_summary(&state, my_epoch).await;
                        }
                        if !out.text_delta.is_empty()
                            && out.event.as_deref() != Some("BACKCHANNEL")
                            && crate::clause_audio::count_visible_chars(&out.text_delta) > 0
                        {
                            eprintln!(
                                "[serve-p1a ws#{my_epoch}] CLAUSE_EMIT ch=#{} clause=#{} chars={} audio_ms={} text={:?}",
                                out.chunk_index,
                                out.clause_index,
                                out.text_delta.chars().count(),
                                chunk_audio_ms,
                                out.text_delta,
                            );
                            state.event_logger.log(
                                my_epoch,
                                "clause_emit",
                                json!({
                                    "chunk_index": out.chunk_index,
                                    "turn_id": out.turn_id,
                                    "clause_index": out.clause_index,
                                    "chars": out.text_delta.chars().count(),
                                    "audio_ms": chunk_audio_ms,
                                    "text": out.text_delta,
                                }),
                            );
                        }
                        if out.echo_suppressed {
                            eprintln!(
                                "[serve-p1a ws#{my_epoch}] ECHO_SUPPRESSED ch=#{} clause=#{} p_barge={:.3} rms={:.1}dB resid={:.1}dB corr={:.2}",
                                out.chunk_index,
                                out.clause_index,
                                out.p_barge,
                                out.rms_db,
                                out.echo_resid_rms_db,
                                out.echo_corr,
                            );
                            state.event_logger.log(
                                my_epoch,
                                "echo_suppressed",
                                json!({
                                    "chunk_index": out.chunk_index,
                                    "turn_id": out.turn_id,
                                    "clause_index": out.clause_index,
                                    "p_barge": out.p_barge,
                                    "rms_db": out.rms_db,
                                    "echo_resid_rms_db": out.echo_resid_rms_db,
                                    "echo_corr": out.echo_corr,
                                }),
                            );
                        }
                        let telemetry = P1aServerMessage::from_chunk_output(&out);
                        if let Err(e) = write_ws_server_msg_async(&mut writer, &telemetry).await {
                            disconnect_reason = format!("write_telemetry_error: {e}");
                            break;
                        }
                        if let Some(ref pcm_24k) = out.audio_pcm_24k
                            && !pcm_24k.is_empty()
                        {
                            let raw = pcm_f32_to_le_i16_bytes(pcm_24k);
                            if let Err(e) =
                                write_ws_with_timeout(write_ws_binary_async(&mut writer, &raw))
                                    .await
                            {
                                disconnect_reason = format!("write_audio_error: {e}");
                                break;
                            }
                        }
                        let mut write_failed = false;
                        for skipped_tr in &out.skipped_user_transcripts {
                            if let Err(e) = emit_user_transcript_and_log(
                                &state,
                                my_epoch,
                                &mut writer,
                                skipped_tr,
                            )
                            .await
                            {
                                disconnect_reason = format!("write_skipped_user_asr_error: {e}");
                                write_failed = true;
                                break;
                            }
                        }
                        if write_failed {
                            break;
                        }
                        let mut post_turn_asr_text: Option<String> = None;
                        let mut routing_filler_sent = false;
                        let tool_grace_start = out.tool_trigger.as_ref().map(|_| Instant::now());
                        if let Some(pre) = out.pre_speak_trigger {
                            pending_idle_asr_since = None;
                            escalation_coordinator.cancel_all_silent(false);
                            escalation_coordinator.sync_turn_epoch(pre.turn_epoch);
                            let asr_tr = state.session.run_post_turn_asr().await.ok().flatten();
                            let (user_text, asr_ms) = match asr_tr.as_ref() {
                                Some(tr) => (tr.text.clone(), tr.asr_ms),
                                None => (String::new(), 0.0),
                            };
                            let h_t_dim = pre.onset_h_t.len();
                            let h_t_l2_norm = round3(l2_norm_f32(&pre.onset_h_t));

                            if is_empty_or_punctuation_only(&user_text) {
                                eprintln!(
                                    "[serve-p1a ws#{my_epoch}] UNIFIED_ROUTE turn=#{} ch=#{} asr_ms={:.1} empty_asr={:?} -> resume_listening (h_dim={} l2={:.3})",
                                    pre.turn_id,
                                    pre.chunk_index,
                                    asr_ms,
                                    user_text,
                                    h_t_dim,
                                    h_t_l2_norm,
                                );
                                state.event_logger.log(
                                    my_epoch,
                                    "unified_route_trace",
                                    json!({
                                        "turn_id": pre.turn_id,
                                        "turn_epoch": pre.turn_epoch,
                                        "chunk_index": pre.chunk_index,
                                        "user_text": user_text,
                                        "asr_ms": asr_ms,
                                        "raw_choice": "empty_asr_resume_listening",
                                        "resolved_route": "resume_listening",
                                        "confidence": 1.0,
                                        "probabilities": {},
                                        "router_latency_ms": 0.0,
                                        "h_t_dim": h_t_dim,
                                        "h_t_l2_norm": h_t_l2_norm,
                                    }),
                                );
                                state.route_feature_dumper.log_raw(json!({
                                    "ts": format_utc_iso8601(SystemTime::now()),
                                    "ws_epoch": my_epoch,
                                    "turn_id": pre.turn_id,
                                    "turn_epoch": pre.turn_epoch,
                                    "chunk_index": pre.chunk_index,
                                    "user_text": user_text,
                                    "asr_ms": asr_ms,
                                    "raw_choice": "empty_asr_resume_listening",
                                    "resolved_route": "resume_listening",
                                    "confidence": 1.0,
                                    "probabilities": {},
                                    "router_latency_ms": 0.0,
                                    "h_t_dim": h_t_dim,
                                    "h_t_l2_norm": h_t_l2_norm,
                                    "h_t": pre.onset_h_t,
                                }));
                            } else {
                                if let Some(ref tr) = asr_tr
                                    && let Err(e) = emit_user_transcript_and_log(
                                        &state,
                                        my_epoch,
                                        &mut writer,
                                        tr,
                                    )
                                    .await
                                {
                                    disconnect_reason = format!("write_pre_speak_asr_error: {e}");
                                    break;
                                }

                                let history_entries = state
                                    .session
                                    .recent_text_history(2)
                                    .await
                                    .unwrap_or_default();
                                let catalog: Vec<ToolCatalogEntry> = if state.meta.tools_enabled {
                                    state
                                        .tool_runtime
                                        .registry
                                        .specs_for_front_model()
                                        .iter()
                                        .map(ToolCatalogEntry::from_spec)
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                                let bg_cfg = state.tool_runtime.background_hub.config();
                                let allow_background_delegation = state.meta.tools_enabled
                                    && !bg_cfg.base_url.trim().is_empty()
                                    && !bg_cfg.model.trim().is_empty()
                                    && !bg_cfg.model.trim().eq_ignore_ascii_case("off");
                                let route_req = ToolRouteRequest {
                                    user_text: user_text.clone(),
                                    recent_history: format_recent_history_snippets(
                                        &history_entries,
                                    ),
                                    candidate_tool: None,
                                    catalog,
                                    unified_mode: true,
                                    allow_escalation: state
                                        .tool_runtime
                                        .escalation_provider
                                        .is_enabled(),
                                    allow_background_delegation,
                                };
                                let decision = if state.tool_runtime.tool_router.is_enabled() {
                                    state.tool_runtime.tool_router.route(route_req).await
                                } else {
                                    crate::tool_router::ToolRouteDecision {
                                        selected_tool: None,
                                        escalate_foreground: false,
                                        raw_choice: "disabled".into(),
                                        confidence: 0.0,
                                        probabilities: BTreeMap::new(),
                                        latency_ms: 0.0,
                                        fallback_reason: Some("router_disabled".into()),
                                    }
                                };
                                let target = decision.unified_target();
                                let resolved_route = match &target {
                                    UnifiedRouteTarget::FrontDirect => "front_direct".to_string(),
                                    UnifiedRouteTarget::EscalateForeground => {
                                        "escalate_foreground".to_string()
                                    }
                                    UnifiedRouteTarget::Tool(name) => format!("tool:{name}"),
                                };
                                eprintln!(
                                    "[serve-p1a ws#{my_epoch}] UNIFIED_ROUTE turn=#{} ch=#{} asr_ms={:.1} choice={} -> {} conf={:.3} router_ms={:.1} fallback={:?} h_dim={} l2={:.3} user={:?}",
                                    pre.turn_id,
                                    pre.chunk_index,
                                    asr_ms,
                                    decision.raw_choice,
                                    resolved_route,
                                    decision.confidence,
                                    decision.latency_ms,
                                    decision.fallback_reason,
                                    h_t_dim,
                                    h_t_l2_norm,
                                    user_text,
                                );
                                state.event_logger.log(
                                    my_epoch,
                                    "unified_route_trace",
                                    json!({
                                        "turn_id": pre.turn_id,
                                        "turn_epoch": pre.turn_epoch,
                                        "chunk_index": pre.chunk_index,
                                        "user_text": user_text,
                                        "asr_ms": asr_ms,
                                        "raw_choice": decision.raw_choice,
                                        "resolved_route": resolved_route,
                                        "selected_tool": decision.selected_tool,
                                        "escalate_foreground": decision.escalate_foreground,
                                        "confidence": decision.confidence,
                                        "probabilities": decision.probabilities,
                                        "router_latency_ms": decision.latency_ms,
                                        "fallback_reason": decision.fallback_reason,
                                        "h_t_dim": h_t_dim,
                                        "h_t_l2_norm": h_t_l2_norm,
                                    }),
                                );
                                state.route_feature_dumper.log_raw(json!({
                                    "ts": format_utc_iso8601(SystemTime::now()),
                                    "ws_epoch": my_epoch,
                                    "turn_id": pre.turn_id,
                                    "turn_epoch": pre.turn_epoch,
                                    "chunk_index": pre.chunk_index,
                                    "user_text": user_text,
                                    "asr_ms": asr_ms,
                                    "raw_choice": decision.raw_choice,
                                    "resolved_route": resolved_route,
                                    "selected_tool": decision.selected_tool,
                                    "escalate_foreground": decision.escalate_foreground,
                                    "confidence": decision.confidence,
                                    "probabilities": decision.probabilities,
                                    "router_latency_ms": decision.latency_ms,
                                    "fallback_reason": decision.fallback_reason,
                                    "h_t_dim": h_t_dim,
                                    "h_t_l2_norm": h_t_l2_norm,
                                    "h_t": pre.onset_h_t,
                                }));

                                match target {
                                    UnifiedRouteTarget::EscalateForeground
                                        if state.tool_runtime.escalation_provider.is_enabled() =>
                                    {
                                        escalation_coordinator.start_escalation(
                                            pre.turn_epoch,
                                            user_text,
                                            push_tx.clone(),
                                        );
                                    }
                                    UnifiedRouteTarget::Tool(selected_name)
                                        if state.meta.tools_enabled
                                            && state
                                                .tool_runtime
                                                .registry
                                                .get(&selected_name)
                                                .is_some() =>
                                    {
                                        let call = build_routed_tool_call(
                                            &state,
                                            &selected_name,
                                            &user_text,
                                        )
                                        .await;
                                        let trigger = ForegroundToolTrigger {
                                            call_id: format!(
                                                "tc-{}-{}",
                                                pre.turn_epoch, pre.turn_id
                                            ),
                                            turn_epoch: pre.turn_epoch,
                                            turn_id: pre.turn_id,
                                            user_text,
                                            call,
                                        };
                                        tool_coordinator
                                            .handle_tool_trigger(trigger, push_tx.clone())
                                            .await;
                                    }
                                    UnifiedRouteTarget::FrontDirect
                                    | UnifiedRouteTarget::EscalateForeground
                                    | UnifiedRouteTarget::Tool(_) => {
                                        if let Err(e) = emit_direct_speak_and_log(
                                            &state,
                                            my_epoch,
                                            &mut writer,
                                            pre.turn_epoch,
                                            user_text,
                                            "unified_pre_speak_front_direct",
                                        )
                                        .await
                                        {
                                            disconnect_reason =
                                                format!("write_unified_direct_error: {e}");
                                            break;
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        if out.needs_post_turn_asr && out.tool_trigger.is_some() {
                            pending_idle_asr_since = None;
                            let grace_ms = state.tool_runtime.filler_grace_ms;
                            let asr_fut = state.session.run_post_turn_asr();
                            tokio::pin!(asr_fut);
                            let filler_timer = tokio::time::sleep(Duration::from_millis(grace_ms));
                            tokio::pin!(filler_timer);
                            let asr_res = loop {
                                tokio::select! {
                                    biased;
                                    res = &mut asr_fut => break res,
                                    _ = &mut filler_timer, if !routing_filler_sent => {
                                        routing_filler_sent = true;
                                        let mut chunks_i16 = state.tool_runtime.filler_cache.next_clip_i16_chunks();
                                        if !chunks_i16.is_empty() {
                                            let first = chunks_i16.remove(0);
                                            let turn_ep = out.tool_trigger.as_ref().map(|t| t.turn_epoch).unwrap_or(0);
                                            let _ = push_tx.send(P1aServerPush::AudioPcm24kI16(first.clone()));
                                            state.session.register_external_filler_playback(turn_ep, first, chunks_i16);
                                        }
                                    }
                                }
                            };
                            if let Ok(Some(tr)) = asr_res {
                                post_turn_asr_text = Some(tr.text.clone());
                                if let Err(e) =
                                    emit_user_transcript_and_log(&state, my_epoch, &mut writer, &tr)
                                        .await
                                {
                                    disconnect_reason = format!("write_user_asr_error: {e}");
                                    break;
                                }
                            }
                        } else if out.ready_for_idle_asr && ws_in_rx.is_empty() {
                            pending_idle_asr_since = None;
                            if let Ok(Some(tr)) = state.session.run_post_turn_asr().await {
                                post_turn_asr_text = Some(tr.text.clone());
                                if let Err(e) =
                                    emit_user_transcript_and_log(&state, my_epoch, &mut writer, &tr)
                                        .await
                                {
                                    disconnect_reason = format!("write_idle_user_asr_error: {e}");
                                    break;
                                }
                            }
                        } else if out.has_pending_idle_asr
                            || (out.needs_post_turn_asr && out.tool_trigger.is_none())
                        {
                            let can_arm_idle_asr = (out.needs_post_turn_asr
                                && out.tool_trigger.is_none())
                                || (out.state == P1aLiveState::Listening && !out.is_speech)
                                || matches!(
                                    out.event.as_deref(),
                                    Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                                );
                            if can_arm_idle_asr {
                                if pending_idle_asr_since.is_none() {
                                    pending_idle_asr_since = Some(Instant::now());
                                }
                            } else {
                                pending_idle_asr_since = None;
                            }
                        } else {
                            pending_idle_asr_since = None;
                        }
                        if let Some(ref cancel) = out.cancelled_external_speak {
                            escalation_coordinator.cancel_active_for_barge_in();
                            state.event_logger.log(
                                my_epoch,
                                "external_speak_cancelled",
                                json!({
                                    "turn_epoch": cancel.turn_epoch,
                                    "source": cancel.source,
                                    "spoken_prefix": cancel.spoken_prefix,
                                    "reason": "user_barge_in",
                                }),
                            );
                        } else if out.flush_playback
                            || out.state == P1aLiveState::BargeIn
                            || matches!(
                                out.event.as_deref(),
                                Some("YIELD_BARGE_IN" | "SPEAK_ONSET")
                            )
                        {
                            escalation_coordinator.cancel_active_for_barge_in();
                        }
                        if state.meta.tools_enabled {
                            if let Some(mut trigger) = out.tool_trigger {
                                if trigger.user_text.trim().is_empty()
                                    && let Some(ref text) = post_turn_asr_text
                                {
                                    trigger.user_text = text.clone();
                                }
                                let mut suppress_reason: Option<String> = None;
                                if state.tool_runtime.tool_router.is_enabled() {
                                    let routing_mode =
                                        state.tool_runtime.tool_router.routing_mode();
                                    let history_entries = state
                                        .session
                                        .recent_text_history(2)
                                        .await
                                        .unwrap_or_default();
                                    let catalog: Vec<ToolCatalogEntry> = state
                                        .tool_runtime
                                        .registry
                                        .specs_for_front_model()
                                        .iter()
                                        .map(ToolCatalogEntry::from_spec)
                                        .collect();
                                    let route_req = ToolRouteRequest {
                                        user_text: trigger.user_text.clone(),
                                        recent_history: format_recent_history_snippets(
                                            &history_entries,
                                        ),
                                        candidate_tool: Some(trigger.call.name.clone()),
                                        catalog,
                                        ..ToolRouteRequest::default()
                                    };
                                    let remaining_grace_ms = tool_grace_start
                                        .map(|t0| {
                                            state
                                                .tool_runtime
                                                .filler_grace_ms
                                                .saturating_sub(t0.elapsed().as_millis() as u64)
                                        })
                                        .unwrap_or(state.tool_runtime.filler_grace_ms);
                                    let route_fut = state.tool_runtime.tool_router.route(route_req);
                                    tokio::pin!(route_fut);
                                    let route_timer = tokio::time::sleep(Duration::from_millis(
                                        remaining_grace_ms,
                                    ));
                                    tokio::pin!(route_timer);
                                    let decision = loop {
                                        tokio::select! {
                                            biased;
                                            dec = &mut route_fut => break dec,
                                            _ = &mut route_timer, if !routing_filler_sent => {
                                                routing_filler_sent = true;
                                                let chunks_i16 = state.tool_runtime.filler_cache.next_clip_i16_chunks();
                                                if !chunks_i16.is_empty()
                                                    && let Ok(Some(first_chunk_i16)) = state
                                                        .session
                                                        .play_filler_clip(trigger.turn_epoch, chunks_i16)
                                                        .await
                                                {
                                                    let _ = push_tx.send(P1aServerPush::AudioPcm24kI16(first_chunk_i16));
                                                }
                                            }
                                        }
                                    };
                                    eprintln!(
                                        "[serve-p1a ws#{my_epoch}] TOOL_ROUTER mode={} candidate={} -> selected={:?} raw={} conf={:.3} ms={:.1} fallback={:?} user={:?}",
                                        routing_mode.as_str(),
                                        trigger.call.name,
                                        decision.selected_tool,
                                        decision.raw_choice,
                                        decision.confidence,
                                        decision.latency_ms,
                                        decision.fallback_reason,
                                        trigger.user_text,
                                    );
                                    state.event_logger.log(
                                        my_epoch,
                                        "tool_router_decision",
                                        json!({
                                            "call_id": trigger.call_id,
                                            "routing_mode": routing_mode.as_str(),
                                            "candidate_tool": trigger.call.name,
                                            "selected_tool": decision.selected_tool,
                                            "raw_choice": decision.raw_choice,
                                            "confidence": decision.confidence,
                                            "probabilities": decision.probabilities,
                                            "latency_ms": decision.latency_ms,
                                            "fallback_reason": decision.fallback_reason,
                                            "user_text": trigger.user_text,
                                        }),
                                    );
                                    if let Some(selected_name) = decision.selected_tool {
                                        if selected_name != trigger.call.name
                                            && state
                                                .tool_runtime
                                                .registry
                                                .get(&selected_name)
                                                .is_some()
                                        {
                                            trigger.call = build_routed_tool_call(
                                                &state,
                                                &selected_name,
                                                &trigger.user_text,
                                            )
                                            .await;
                                        }
                                    } else if decision.is_fail_open()
                                        && routing_mode == ToolRoutingMode::PostArbitrate
                                        && trigger.call.name != REQUEST_TOOL_TRIGGER_NAME
                                    {
                                        // Fail-open degradation in post-arbitrate mode: keep the
                                        // front model's concrete tool guarded by the legacy matcher.
                                        if !builtin_tool_matches_user_intent(
                                            &trigger.call.name,
                                            &trigger.user_text,
                                        ) {
                                            suppress_reason = Some("fail_open_legacy_guard".into());
                                        }
                                    } else {
                                        suppress_reason = Some(
                                            decision
                                                .fallback_reason
                                                .unwrap_or_else(|| "tool_router_none".into()),
                                        );
                                    }
                                } else if trigger.call.name == REQUEST_TOOL_TRIGGER_NAME
                                    || !builtin_tool_matches_user_intent(
                                        &trigger.call.name,
                                        &trigger.user_text,
                                    )
                                {
                                    suppress_reason = Some("legacy_intent_guard".into());
                                }

                                if let Some(reason) = suppress_reason {
                                    eprintln!(
                                        "[serve-p1a ws#{my_epoch}] TOOL_CALL_SUPPRESSED tool={} reason={} user_text={:?}",
                                        trigger.call.name, reason, trigger.user_text,
                                    );
                                    state.event_logger.log(
                                        my_epoch,
                                        "tool_call_suppressed",
                                        json!({
                                            "call_id": trigger.call_id,
                                            "tool_name": trigger.call.name,
                                            "turn_epoch": trigger.turn_epoch,
                                            "reason": reason,
                                            "user_text": trigger.user_text,
                                        }),
                                    );
                                    if let Err(e) = emit_direct_speak_and_log(
                                        &state,
                                        my_epoch,
                                        &mut writer,
                                        trigger.turn_epoch,
                                        trigger.user_text,
                                        "suppressed_tool_direct_speak",
                                    )
                                    .await
                                    {
                                        disconnect_reason =
                                            format!("write_direct_telemetry_error: {e}");
                                        break;
                                    }
                                } else {
                                    tool_coordinator
                                        .handle_tool_trigger(trigger, push_tx.clone())
                                        .await;
                                }
                            } else if out.flush_playback
                                || out.state == P1aLiveState::BargeIn
                                || matches!(
                                    out.event.as_deref(),
                                    Some("YIELD_BARGE_IN" | "SPEAK_ONSET")
                                )
                            {
                                tool_coordinator.cancel_active_for_barge_in(&push_tx).await;
                            }
                        }
                    }
                    Err(err) => {
                        if let Err(e) = write_ws_server_msg_async(
                            &mut writer,
                            &P1aServerMessage::error(err.to_string()),
                        )
                        .await
                        {
                            disconnect_reason = format!("write_step_err_error: {e}");
                            break;
                        }
                    }
                }
            }
        }
    }

    tool_coordinator.cancel_all_silent(false);
    escalation_coordinator.cancel_all_silent(false);
    // Only clear shared BackgroundTaskHub when this connection is still the active owner so a
    // superseded connection exiting late cannot cancel tasks spawned by the newer ws_epoch.
    if state.active_ws_epoch.load(Ordering::Acquire) == my_epoch {
        state.tool_runtime.background_hub.cancel_all();
        state
            .tool_runtime
            .summary_coordinator
            .reset_epoch(my_epoch, u64::MAX);
    }
    reader_task.abort();
    eprintln!("[serve-p1a ws#{my_epoch}] DISCONNECTED reason={disconnect_reason}");
    state.event_logger.log(
        my_epoch,
        "disconnected",
        json!({"reason": disconnect_reason}),
    );
}

async fn build_routed_tool_call(
    state: &Arc<P1aServerState>,
    selected_name: &str,
    user_text: &str,
) -> ParsedToolCall {
    let spec_opt = state
        .tool_runtime
        .registry
        .get(selected_name)
        .map(|exec| exec.spec().clone());
    if selected_name == DELEGATE_BACKGROUND_TOOL_NAME {
        let mut args = BTreeMap::new();
        args.insert("goal".to_string(), user_text.to_string());
        ParsedToolCall {
            raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
            name: selected_name.to_string(),
            arguments: args,
        }
    } else if selected_name == CANCEL_BACKGROUND_TASK_TOOL_NAME
        || spec_opt
            .as_ref()
            .is_none_or(|spec| !tool_spec_requires_arguments(spec))
    {
        let args = BTreeMap::new();
        ParsedToolCall {
            raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
            name: selected_name.to_string(),
            arguments: args,
        }
    } else if let Some(spec) = spec_opt {
        match state
            .session
            .extract_single_tool_call(spec, user_text.to_string())
            .await
        {
            Ok(Some(extracted)) => extracted,
            _ => {
                let args = BTreeMap::new();
                ParsedToolCall {
                    raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
                    name: selected_name.to_string(),
                    arguments: args,
                }
            }
        }
    } else {
        let args = BTreeMap::new();
        ParsedToolCall {
            raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
            name: selected_name.to_string(),
            arguments: args,
        }
    }
}

async fn emit_direct_speak_and_log<W: AsyncWrite + Unpin>(
    state: &Arc<P1aServerState>,
    my_epoch: u64,
    writer: &mut W,
    turn_epoch: u64,
    user_text: String,
    trigger_label: &str,
) -> std::io::Result<()> {
    if let Ok(Some(direct_out)) = state
        .session
        .speak_direct_for_suppressed_tool(turn_epoch, user_text)
        .await
    {
        if direct_out.kv_compacted {
            let mut payload = json!({
                "chunk_index": direct_out.chunk_index,
                "turn_id": direct_out.turn_id,
                "trigger": trigger_label,
            });
            if let Some(stats) = direct_out.kv_compaction {
                payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
                payload["prefill_tokens"] = json!(stats.prefill_tokens);
                payload["rebuild_ms"] = json!(stats.rebuild_ms);
            }
            state.event_logger.log(my_epoch, "kv_compacted", payload);
        }
        let tel = P1aServerMessage::from_chunk_output(&direct_out);
        write_ws_server_msg_async(writer, &tel).await?;
        if let Some(ref pcm_24k) = direct_out.audio_pcm_24k
            && !pcm_24k.is_empty()
        {
            let raw = pcm_f32_to_le_i16_bytes(pcm_24k);
            write_ws_with_timeout(write_ws_binary_async(writer, &raw)).await?;
        }
    }
    Ok(())
}

async fn emit_user_transcript_and_log<W: AsyncWrite + Unpin>(
    state: &Arc<P1aServerState>,
    my_epoch: u64,
    writer: &mut W,
    tr: &LiveUserTranscript,
) -> std::io::Result<()> {
    eprintln!(
        "[serve-p1a ws#{my_epoch}] USER_ASR turn=#{} ms={:.1} (prep={:.1} prefill={:.1} dec={:.1} steps={} audio={}ms) interrupted={} skipped={} kv_compacted={} text={:?}",
        tr.turn_id,
        tr.asr_ms,
        tr.prepare_audio_ms,
        tr.prefill_ms,
        tr.decode_ms,
        tr.decode_steps,
        tr.audio_ms,
        tr.interrupted,
        tr.skipped,
        tr.kv_compacted,
        tr.text,
    );
    state.event_logger.log(
        my_epoch,
        "user_asr",
        json!({
            "turn_id": tr.turn_id,
            "asr_ms": tr.asr_ms,
            "prepare_audio_ms": tr.prepare_audio_ms,
            "prefill_ms": tr.prefill_ms,
            "decode_ms": tr.decode_ms,
            "decode_steps": tr.decode_steps,
            "audio_ms": tr.audio_ms,
            "interrupted": tr.interrupted,
            "skipped": tr.skipped,
            "text": tr.text,
        }),
    );
    if tr.kv_compacted {
        if let Some(stats) = tr.kv_compaction {
            eprintln!(
                "[serve-p1a ws#{my_epoch}] KV_COMPACTED turn=#{} trigger=post_turn_asr mode={} prefill_tokens={} rebuild_ms={:.3}",
                tr.turn_id,
                stats.rebuild_mode.as_str(),
                stats.prefill_tokens,
                stats.rebuild_ms,
            );
        } else {
            eprintln!(
                "[serve-p1a ws#{my_epoch}] KV_COMPACTED turn=#{} trigger=post_turn_asr",
                tr.turn_id,
            );
        }
        let mut payload = json!({
            "turn_id": tr.turn_id,
            "trigger": "post_turn_asr",
        });
        if let Some(stats) = tr.kv_compaction {
            payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
            payload["prefill_tokens"] = json!(stats.prefill_tokens);
            payload["rebuild_ms"] = json!(stats.rebuild_ms);
        }
        state.event_logger.log(my_epoch, "kv_compacted", payload);
        maybe_spawn_session_summary(state, my_epoch).await;
    }
    let tr_msg = P1aServerMessage::from_user_transcript(tr);
    write_ws_server_msg_async(writer, &tr_msg).await
}

async fn maybe_spawn_session_summary(state: &Arc<P1aServerState>, my_epoch: u64) {
    if !state.tool_runtime.summary_coordinator.is_enabled()
        || state.tool_runtime.summary_coordinator.is_in_flight()
    {
        return;
    }
    let Ok(Some((summary_epoch, job))) = state.session.poll_summary_job().await else {
        return;
    };
    let evicted_count = job.evicted_entries.len();
    let pending_tokens = job.pending_tokens;
    let state_cb = Arc::clone(state);
    let _ = state.tool_runtime.summary_coordinator.maybe_spawn_http(
        my_epoch,
        summary_epoch,
        job,
        move |epoch, up_to_seq, res| async move {
            if state_cb.active_ws_epoch.load(Ordering::Acquire) != my_epoch {
                return;
            }
            match res {
                Ok(summary) => {
                    let chars = summary.chars().count();
                    if let Ok(true) = state_cb
                        .session
                        .apply_session_summary(epoch, up_to_seq, summary)
                        .await
                    {
                        state_cb.event_logger.log(
                            my_epoch,
                            "session_summary_updated",
                            json!({
                                "summary_epoch": epoch,
                                "up_to_seq": up_to_seq,
                                "evicted_count": evicted_count,
                                "pending_tokens": pending_tokens,
                                "summary_chars": chars,
                            }),
                        );
                    }
                }
                Err(err) => {
                    state_cb.event_logger.log(
                        my_epoch,
                        "session_summary_failed",
                        json!({
                            "summary_epoch": epoch,
                            "error": err.to_string(),
                        }),
                    );
                }
            }
        },
    );
}

async fn handle_client_async(stream: TokioTcpStream, state: Arc<P1aServerState>) {
    let _ = stream.set_nodelay(true);
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = TokioBufReader::new(read_half);

    let req = match tokio::time::timeout(
        HTTP_TIMEOUT,
        read_http_head_async(&mut reader, MAX_HTTP_HEADER_BYTES),
    )
    .await
    {
        Ok(Ok(Some(req))) => req,
        Ok(Ok(None)) | Err(_) => return,
        Ok(Err(err)) => {
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_json_response_async(
                    &mut write_half,
                    400,
                    "Bad Request",
                    &json!({ "ok": false, "error": err.to_string() }),
                ),
            )
            .await;
            return;
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_http_response_async(
                    &mut write_half,
                    200,
                    "OK",
                    "text/html; charset=utf-8",
                    "no-cache",
                    P1A_UI_HTML.as_bytes(),
                ),
            )
            .await;
        }
        ("GET", "/api/health") => {
            let payload = build_health_payload(&state);
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_json_response_async(&mut write_half, 200, "OK", &payload),
            )
            .await;
        }
        ("GET", "/ws") => {
            let is_ws = req
                .headers
                .get("upgrade")
                .map(|v| v.eq_ignore_ascii_case("websocket"))
                .unwrap_or(false);
            let Some(ws_key) = req.headers.get("sec-websocket-key").cloned() else {
                let _ = tokio::time::timeout(
                    HTTP_TIMEOUT,
                    write_json_response_async(
                        &mut write_half,
                        400,
                        "Bad Request",
                        &json!({ "ok": false, "error": "missing Sec-WebSocket-Key header" }),
                    ),
                )
                .await;
                return;
            };
            if !is_ws {
                let _ = tokio::time::timeout(
                    HTTP_TIMEOUT,
                    write_json_response_async(
                        &mut write_half,
                        426,
                        "Upgrade Required",
                        &json!({ "ok": false, "error": "expected Upgrade: websocket" }),
                    ),
                )
                .await;
                return;
            }
            handle_ws_session_async(reader, write_half, state, &ws_key).await;
        }
        ("OPTIONS", _) => {
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_http_response_async(
                    &mut write_half,
                    204,
                    "No Content",
                    "text/plain",
                    "no-store",
                    b"",
                ),
            )
            .await;
        }
        _ => {
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_json_response_async(
                    &mut write_half,
                    404,
                    "Not Found",
                    &json!({ "ok": false, "error": format!("route not found: {} {}", req.method, req.path) }),
                ),
            )
            .await;
        }
    }
}

/// Runs the `tokio` HTTP/1.1 + RFC 6455 WebSocket accept loop on a bound `tokio::net::TcpListener`
/// over any async [`P1aSessionPort`] implementation (production GPU worker or in-memory test adapter).
pub async fn serve_p1a_async(
    listener: TokioTcpListener,
    meta: P1aServerMetadata,
    session: Arc<dyn P1aSessionPort>,
    log_file: Option<PathBuf>,
    shutdown: Option<watch::Receiver<bool>>,
) -> Result<()> {
    serve_p1a_async_with_tools(
        listener,
        meta,
        session,
        P1aToolRuntimeHandle::default(),
        log_file,
        shutdown,
    )
    .await
}

/// Runs the `tokio` HTTP/1.1 + RFC 6455 WebSocket accept loop with an explicit
/// [`P1aToolRuntimeHandle`] (custom `ToolRegistry`, pre-warmed `FillerAudioCache`, and timers).
pub async fn serve_p1a_async_with_tools(
    listener: TokioTcpListener,
    meta: P1aServerMetadata,
    session: Arc<dyn P1aSessionPort>,
    tool_runtime: P1aToolRuntimeHandle,
    log_file: Option<PathBuf>,
    mut shutdown: Option<watch::Receiver<bool>>,
) -> Result<()> {
    session.attach_pending_announcements(tool_runtime.background_hub.announcements().clone());
    let event_logger = Arc::new(EventLogger::open(log_file)?);
    let route_feature_dumper =
        Arc::new(EventLogger::open(tool_runtime.dump_route_features.clone())?);
    let active_conns = Arc::new(AtomicUsize::new(0));
    let (epoch_tx, _epoch_rx) = watch::channel(0u64);
    let state = Arc::new(P1aServerState {
        meta,
        active_ws_epoch: AtomicU64::new(0),
        epoch_tx,
        active_connections: Arc::clone(&active_conns),
        event_logger,
        route_feature_dumper,
        session,
        tool_runtime,
    });

    loop {
        if shutdown.as_ref().is_some_and(|rx| *rx.borrow()) {
            break;
        }
        let accept_res = tokio::select! {
            biased;
            _ = async {
                if let Some(rx) = shutdown.as_mut() {
                    while !*rx.borrow_and_update() {
                        if rx.changed().await.is_err() {
                            break;
                        }
                    }
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                break;
            }
            res = listener.accept() => res,
        };
        let (mut stream, _) = match accept_res {
            Ok(conn) => conn,
            Err(err) => {
                eprintln!("[lfm3-duplex serve-p1a] accept error: {err}");
                continue;
            }
        };
        if shutdown.as_ref().is_some_and(|rx| *rx.borrow()) {
            break;
        }
        let prev = active_conns.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_CONCURRENT_CONNS {
            active_conns.fetch_sub(1, Ordering::AcqRel);
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_json_response_async(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    &json!({ "ok": false, "error": "too many concurrent connections" }),
                ),
            )
            .await;
            continue;
        }
        let conn_guard = ActiveConnGuard {
            counter: Arc::clone(&active_conns),
        };
        let state_clone = Arc::clone(&state);
        tokio::spawn(async move {
            let _guard = conn_guard;
            handle_client_async(stream, state_clone).await;
        });
    }
    Ok(())
}

fn build_p1a_tokio_runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .thread_name("lfm3-duplex-p1a-rt")
        .enable_all()
        .build()
        .map_err(|e| DuplexError::Protocol(format!("build tokio runtime: {e}")))
}

/// Runs the `tokio` HTTP/1.1 + RFC 6455 WebSocket accept loop on a standard `std::net::TcpListener`
/// over any [`P1aSessionPort`] implementation (production GPU worker or in-memory test adapter).
pub fn serve_p1a_listener(
    listener: TcpListener,
    meta: P1aServerMetadata,
    session: Arc<dyn P1aSessionPort>,
    log_file: Option<PathBuf>,
    shutdown: Option<Arc<AtomicBool>>,
) -> Result<()> {
    listener
        .set_nonblocking(true)
        .map_err(|e| DuplexError::Protocol(format!("set listener nonblocking: {e}")))?;
    let rt = build_p1a_tokio_runtime()?;
    rt.block_on(async move {
        let tokio_listener = TokioTcpListener::from_std(listener)
            .map_err(|e| DuplexError::Protocol(format!("adopt std TcpListener into tokio: {e}")))?;
        let shutdown_rx = shutdown.map(|flag| {
            let (tx, rx) = watch::channel(flag.load(Ordering::Acquire));
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(Duration::from_millis(10));
                loop {
                    tick.tick().await;
                    if flag.load(Ordering::Acquire) {
                        let _ = tx.send(true);
                        break;
                    }
                    if tx.is_closed() {
                        break;
                    }
                }
            });
            rx
        });
        serve_p1a_async(tokio_listener, meta, session, log_file, shutdown_rx).await
    })
}

/// Loads static-merged `V14c` + `P1aGatesV2` on a dedicated serialized blocking GPU worker thread,
/// runs Metal/Codec warmup, prints `READY http://<host>:<port>`, and serves the real-time
/// `tokio` WebSocket + Browser AEC voice console indefinitely.
pub fn serve_p1a(config: P1aServerConfig) -> Result<()> {
    config.run_spec.validate()?;
    let worker_policy = config.run_spec.front_model_policy()?;

    let rt = build_p1a_tokio_runtime()?;
    let mut tool_registry = if config.tools_enabled {
        ToolRegistry::with_builtins()
    } else {
        ToolRegistry::new()
    };
    let mcp_manager = if config.tools_enabled
        && let Some(ref mcp_path) = config.mcp_config
    {
        let mgr = rt.block_on(McpClientManager::connect_from_path(mcp_path))?;
        let added = mgr.register_into(&mut tool_registry);
        eprintln!(
            "[lfm3-duplex serve-p1a] Connected {} MCP server(s) from {} ({added} tool(s), total={})",
            mgr.server_count(),
            mcp_path.display(),
            tool_registry.len(),
        );
        Some(mgr)
    } else {
        None
    };
    let mcp_server_count = mcp_manager
        .as_ref()
        .map_or(0, McpClientManager::server_count);
    let tool_registry = Arc::new(tool_registry);
    let background_hub = Arc::new(BackgroundTaskHub::new(config.backend_delegation.clone()));
    let worker_announcements = background_hub.announcements().clone();

    let runtime_stats = Arc::new(Mutex::new(LiveSessionRuntimeStats::default()));
    let worker_stats = Arc::clone(&runtime_stats);

    let (cmd_tx, mut cmd_rx) = tokio_mpsc::unbounded_channel::<WorkerCmd>();
    let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<ReadyMetadata>>(1);

    let tool_router_cfg = config.run_spec.tool_router_config();
    let tool_router_enabled = config.tools_enabled && tool_router_cfg.is_enabled();
    let unified_pre_speak_active =
        tool_router_enabled && tool_router_cfg.routing_mode == ToolRoutingMode::UnifiedPreSpeak;
    let worker_tools_enabled = config.tools_enabled;
    // In `UnifiedPreSpeak` mode, 2B main KV completely removes `<tools>` (clean 36-tok no-tool
    // system prompt) so 2B never hallucinates `<tool_call>` XML; routing happens before speaking.
    let worker_tool_defs = if !config.tools_enabled || unified_pre_speak_active {
        Vec::new()
    } else if tool_router_enabled && tool_router_cfg.routing_mode == ToolRoutingMode::TwoStage {
        vec![request_tool_chat_template_def()]
    } else if tool_router_enabled {
        compact_post_arbitrate_tool_defs(&tool_registry.specs_for_front_model())
    } else {
        tool_registry.chat_template_tools()
    };

    let worker_model_dir = config.model_dir.clone();
    let worker_gates_path = config.gates_path.clone();
    let worker_device = config.device.clone();
    let worker_run_spec = config.run_spec.clone();
    let worker_mic_cfg = config.live_mic_conditioner;

    thread::Builder::new()
        .name("lfm3-duplex-p1a-gpu".into())
        .spawn(move || {
            let worker_precision = worker_run_spec.precision_value();
            let load_t0 = Instant::now();
            eprintln!(
                "[lfm3-duplex serve-p1a] Loading model={} gates={} ({worker_precision:?}, device={worker_device:?}, policy={worker_policy}, tools_enabled={worker_tools_enabled})",
                worker_model_dir.display(),
                worker_gates_path.display(),
            );
            let mut engine = match P1aDuplexEngine::load(
                &worker_model_dir,
                &worker_gates_path,
                worker_precision,
                &worker_device,
                worker_policy,
            ) {
                Ok(engine) => engine,
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            if let Err(err) = engine.apply_run_spec(&worker_run_spec) {
                let _ = ready_tx.send(Err(err));
                return;
            }
            if worker_tools_enabled
                && !worker_tool_defs.is_empty()
                && let Err(err) = engine.configure_tools(worker_tool_defs)
            {
                let _ = ready_tx.send(Err(err));
                return;
            }
            eprintln!(
                "[lfm3-duplex serve-p1a] Loaded in {:.2}s (speak_mode={}, tools_enabled={}, kv_tools_mounted={}, unified_pre_speak={}, tool_count={}, barge_enc_dim={}, tau_speak={:.2}, tau_bc={:.2}, tau_barge={:.2}, audio_rep={:.2}/{}, text_rep={:.2})",
                load_t0.elapsed().as_secs_f64(),
                engine.speak_mode().as_str(),
                worker_tools_enabled,
                engine.tools_enabled(),
                unified_pre_speak_active,
                engine.tool_count(),
                engine.gate_config().enc_hidden_dim,
                engine.gate_config().tau_speak,
                engine.gate_config().tau_bc,
                engine.gate_config().tau_barge,
                engine.gate_config().audio_repetition_penalty,
                engine.gate_config().audio_repetition_window,
                engine.gate_config().text_repetition_penalty,
            );

            let warm_t0 = Instant::now();
            if let Err(err) = engine.warmup() {
                let _ = ready_tx.send(Err(err));
                return;
            }
            let effective_spec = engine.effective_run_spec(&worker_run_spec);
            let filler_clips = if worker_tools_enabled {
                match engine.prewarm_tool_filler_clips(effective_spec.seed) {
                    Ok(clips) => {
                        eprintln!(
                            "[lfm3-duplex serve-p1a] Pre-warmed {} memory tool filler clip(s) in pure audio mode",
                            clips.len()
                        );
                        clips
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                }
            } else {
                Vec::new()
            };
            let thinking_filler_clips = match engine
                .prewarm_thinking_filler_clips(effective_spec.seed)
            {
                Ok(clips) => {
                    eprintln!(
                        "[lfm3-duplex serve-p1a] Pre-warmed {} memory thinking filler clip(s) in pure audio mode",
                        clips.len()
                    );
                    clips
                }
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            eprintln!(
                "[lfm3-duplex serve-p1a] Metal/Codec warmup complete in {:.2}s",
                warm_t0.elapsed().as_secs_f64()
            );

            let meta = ReadyMetadata {
                loop_depth: engine.guard().loop_depth,
                barge_enc_dim: engine.gate_config().enc_hidden_dim,
                tau_speak: engine.gate_config().tau_speak,
                tau_bc: engine.gate_config().tau_bc,
                tau_barge: engine.gate_config().tau_barge,
                run_spec: effective_spec.clone(),
                tools_enabled: worker_tools_enabled,
                tool_count: engine.tool_count(),
                filler_clips,
                thinking_filler_clips,
            };

            let mut session = match LiveP1aSession::new(
                engine,
                effective_spec.seed,
                effective_spec.audio_temperature,
            ) {
                Ok(mut s) => {
                    s.set_live_mic_conditioner_config(worker_mic_cfg);
                    s.set_pre_speak_intercept(unified_pre_speak_active);
                    s.attach_pending_announcements(worker_announcements);
                    s
                }
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };

            if ready_tx.send(Ok(meta)).is_err() {
                return;
            }

            while let Some(cmd) = cmd_rx.blocking_recv() {
                match cmd {
                    WorkerCmd::Reset {
                        seed,
                        audio_temperature,
                        reply,
                    } => {
                        let res = session
                            .reset(seed, audio_temperature)
                            .map(|()| session.audio_temperature());
                        if let Ok(mut guard) = worker_stats.lock() {
                            *guard = session.runtime_stats();
                        }
                        let _ = reply.send(res);
                    }
                    WorkerCmd::SetConfig {
                        audio_temperature,
                        reply,
                    } => {
                        session.set_audio_temperature(audio_temperature);
                        let _ = reply.send(Ok(session.audio_temperature()));
                    }
                    WorkerCmd::StepChunk { pcm_16k, reply } => {
                        let res = session.step_chunk(&pcm_16k);
                        if let Ok(mut guard) = worker_stats.lock() {
                            *guard = session.runtime_stats();
                        }
                        let _ = reply.send(res);
                    }
                    WorkerCmd::RunPostTurnAsr { reply } => {
                        let res = session.run_post_turn_asr();
                        if let Ok(mut guard) = worker_stats.lock() {
                            *guard = session.runtime_stats();
                        }
                        let _ = reply.send(res);
                    }
                    WorkerCmd::InjectToolResponseAndSpeak {
                        call_id,
                        turn_epoch,
                        user_text,
                        tool_call_xml,
                        response_text,
                        reply,
                    } => {
                        let res = session.inject_tool_response_and_speak(
                            &call_id,
                            turn_epoch,
                            &user_text,
                            &tool_call_xml,
                            &response_text,
                        );
                        if let Ok(mut guard) = worker_stats.lock() {
                            *guard = session.runtime_stats();
                        }
                        let _ = reply.send(res);
                    }
                    WorkerCmd::SpeakDirectForSuppressedTool {
                        turn_epoch,
                        user_text,
                        reply,
                    } => {
                        let res =
                            session.speak_direct_for_suppressed_tool(turn_epoch, &user_text);
                        if let Ok(mut guard) = worker_stats.lock() {
                            *guard = session.runtime_stats();
                        }
                        let _ = reply.send(res);
                    }
                    WorkerCmd::RecordCancelledToolResponse {
                        call_id,
                        user_text,
                        tool_call_xml,
                        cancelled_response,
                        reply,
                    } => {
                        let _ = session.record_cancelled_tool_response(
                            &call_id,
                            &user_text,
                            &tool_call_xml,
                            &cancelled_response,
                        );
                        let _ = reply.send(Ok(()));
                    }
                    WorkerCmd::BumpTurnEpoch { reply } => {
                        let new_epoch = session.bump_turn_epoch();
                        let _ = reply.send(Ok(new_epoch));
                    }
                    WorkerCmd::AttachPendingAnnouncements { queue } => {
                        session.attach_pending_announcements(queue);
                    }
                    WorkerCmd::RecentTextHistory { max_turns, reply } => {
                        let entries = session.recent_text_history(max_turns);
                        let _ = reply.send(Ok(entries));
                    }
                    WorkerCmd::RecentConversationContext { max_turns, reply } => {
                        let ctx = session.recent_conversation_context(max_turns);
                        let _ = reply.send(Ok(ctx));
                    }
                    WorkerCmd::BeginExternalSpeak {
                        turn_epoch,
                        user_text,
                        source,
                        initial_clause,
                        reply,
                    } => {
                        let res = session.begin_external_speak(
                            turn_epoch,
                            &user_text,
                            &source,
                            initial_clause.as_deref(),
                        );
                        if let Ok(mut guard) = worker_stats.lock() {
                            *guard = session.runtime_stats();
                        }
                        let _ = reply.send(res);
                    }
                    WorkerCmd::PushExternalClause {
                        turn_epoch,
                        clause_text,
                        reply,
                    } => {
                        let res = session.push_external_clause(turn_epoch, &clause_text);
                        let _ = reply.send(res);
                    }
                    WorkerCmd::FinishExternalStream { turn_epoch, reply } => {
                        let res = session.finish_external_stream(turn_epoch);
                        let _ = reply.send(res);
                    }
                    WorkerCmd::CancelExternalSpeak { turn_epoch, reply } => {
                        let res = session.cancel_external_speak(turn_epoch);
                        if let Ok(mut guard) = worker_stats.lock() {
                            *guard = session.runtime_stats();
                        }
                        let _ = reply.send(res);
                    }
                    WorkerCmd::PlayFillerClip {
                        turn_epoch,
                        chunks_i16,
                        reply,
                    } => {
                        let res = session.play_filler_clip(turn_epoch, chunks_i16);
                        let _ = reply.send(res);
                    }
                    WorkerCmd::RegisterExternalFillerPlayback {
                        turn_epoch,
                        emitted_first_chunk_i16,
                        remaining_chunks_i16,
                    } => {
                        let _ = session.register_external_filler_playback(
                            turn_epoch,
                            &emitted_first_chunk_i16,
                            remaining_chunks_i16,
                        );
                    }
                    WorkerCmd::PollPendingAnnouncement {
                        external_idle_ms,
                        reply,
                    } => {
                        let res = session.try_speak_pending_announcement(external_idle_ms);
                        if let Ok(mut guard) = worker_stats.lock() {
                            *guard = session.runtime_stats();
                        }
                        let _ = reply.send(res);
                    }
                    WorkerCmd::PollSummaryJob { reply } => {
                        let _ = reply.send(Ok(session.poll_pending_summary_job()));
                    }
                    WorkerCmd::ApplySessionSummary {
                        summary_epoch,
                        up_to_seq,
                        summary,
                        reply,
                    } => {
                        let applied =
                            session.apply_session_summary(summary_epoch, up_to_seq, &summary);
                        let _ = reply.send(Ok(applied));
                    }
                    WorkerCmd::ExtractSingleToolCall {
                        tool_spec,
                        user_text,
                        reply,
                    } => {
                        let res = session.extract_single_tool_call(&tool_spec, &user_text);
                        let _ = reply.send(res);
                    }
                }
            }
        })
        .map_err(|e| DuplexError::Protocol(format!("spawn P1a GPU worker thread: {e}")))?;

    let ready = ready_rx.recv().map_err(|_| {
        DuplexError::Protocol("P1a GPU worker exited before becoming ready".into())
    })??;

    let model_name = config
        .model_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| config.model_dir.display().to_string());
    let gates_name = config
        .gates_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| config.gates_path.display().to_string());

    let meta = P1aServerMetadata {
        model_name,
        gates_name,
        loop_depth: ready.loop_depth,
        barge_enc_dim: ready.barge_enc_dim,
        tau_speak: ready.tau_speak,
        tau_bc: ready.tau_bc,
        tau_barge: ready.tau_barge,
        run_spec: ready.run_spec.clone(),
        live_mic_conditioner_enabled: config.live_mic_conditioner.enabled,
        tools_enabled: ready.tools_enabled,
        tool_count: tool_registry.front_model_tool_count(),
    };
    let summary_coordinator = Arc::new(SessionSummaryCoordinator::new(Some(
        config.backend_delegation.clone(),
    )));
    let tool_router: Arc<dyn ToolRouter> = if config.tools_enabled {
        Arc::new(SystemOneToolRouter::new(tool_router_cfg.clone()))
    } else {
        Arc::new(SystemOneToolRouter::new(ToolRouterConfig::disabled()))
    };
    let escalation_cfg = config.run_spec.model_escalation_config(
        &config.backend_delegation.base_url,
        config.backend_delegation.api_key.clone(),
    );
    let escalation_provider: Arc<dyn EscalationStreamProvider> =
        Arc::new(MagpieSseEscalationProvider::new(escalation_cfg));
    let tool_runtime = P1aToolRuntimeHandle {
        registry: tool_registry,
        tool_router,
        escalation_provider,
        filler_cache: Arc::new(FillerAudioCache::from_tool_and_thinking_clips(
            ready.filler_clips,
            ready.thinking_filler_clips,
        )),
        filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
        confirmation_timeout: Duration::from_secs(DEFAULT_CONFIRMATION_TIMEOUT_SECS),
        background_hub,
        summary_coordinator,
        mcp_server_count,
        announcement_idle_ms: PROACTIVE_ANNOUNCEMENT_IDLE_MS,
        dump_route_features: config.dump_route_features,
    };
    let session: Arc<dyn P1aSessionPort> =
        Arc::new(WorkerP1aSessionPort::new(cmd_tx, runtime_stats));

    let bind_addr = format!("{}:{}", config.host, config.port);
    let log_file_for_msg = config.log_file.as_ref().map(|p| p.display().to_string());
    let host = config.host;
    let port = config.port;
    let log_file = config.log_file;
    rt.block_on(async move {
        let listener = TokioTcpListener::bind(&bind_addr)
            .await
            .map_err(|e| DuplexError::Protocol(format!("bind {bind_addr}: {e}")))?;
        eprintln!(
            "[lfm3-duplex serve-p1a] Ready (tokio runtime, loop_depth={}, tools_enabled={}, tool_count={}, mcp_servers={}, audio_temperature={:.2}, log_file={:?}, ws=ws://{host}:{port}/ws)",
            ready.loop_depth,
            ready.tools_enabled,
            ready.tool_count,
            mcp_server_count,
            ready.run_spec.audio_temperature,
            log_file_for_msg,
        );
        println!("READY http://{host}:{port}");
        let _ = std::io::stdout().flush();

        let res =
            serve_p1a_async_with_tools(listener, meta, session, tool_runtime, log_file, None).await;
        if let Some(mgr) = mcp_manager {
            mgr.shutdown().await;
        }
        res
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        clause_audio::SpeakMode,
        p1a_run_spec::{P1aBackend, P1aPrecision},
    };
    use std::{
        collections::BTreeSet,
        io::{BufReader, Cursor, Read},
        net::TcpStream,
    };

    fn read_ws_message_sync<R: Read>(reader: &mut R) -> std::io::Result<Option<WsMessage>> {
        let mut frag_opcode: Option<u8> = None;
        let mut frag_buf: Vec<u8> = Vec::new();
        loop {
            let mut hdr = [0u8; 2];
            match reader.read_exact(&mut hdr) {
                Ok(()) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::UnexpectedEof
                            | std::io::ErrorKind::ConnectionReset
                            | std::io::ErrorKind::BrokenPipe
                    ) =>
                {
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
            let fin = (hdr[0] & 0x80) != 0;
            let opcode = hdr[0] & 0x0F;
            let masked = (hdr[1] & 0x80) != 0;
            let len7 = hdr[1] & 0x7F;
            let payload_len: usize = match len7 {
                0..=125 => usize::from(len7),
                126 => {
                    let mut ext = [0u8; 2];
                    reader.read_exact(&mut ext)?;
                    usize::from(u16::from_be_bytes(ext))
                }
                127 => {
                    let mut ext = [0u8; 8];
                    reader.read_exact(&mut ext)?;
                    usize::try_from(u64::from_be_bytes(ext)).unwrap()
                }
                _ => unreachable!(),
            };
            let mask_key = if masked {
                let mut mk = [0u8; 4];
                reader.read_exact(&mut mk)?;
                Some(mk)
            } else {
                None
            };
            let mut payload = vec![0u8; payload_len];
            if payload_len > 0 {
                reader.read_exact(&mut payload)?;
            }
            if let Some(mk) = mask_key {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= mk[i & 3];
                }
            }
            match opcode {
                0x8 => return Ok(Some(WsMessage::Close)),
                0x9 => return Ok(Some(WsMessage::Ping(payload))),
                0xA => return Ok(Some(WsMessage::Pong(payload))),
                0x1 | 0x2 if fin => {
                    return Ok(Some(if opcode == 0x1 {
                        WsMessage::Text(String::from_utf8(payload).unwrap())
                    } else {
                        WsMessage::Binary(payload)
                    }));
                }
                0x1 | 0x2 => {
                    frag_opcode = Some(opcode);
                    frag_buf = payload;
                }
                0x0 => {
                    frag_buf.extend_from_slice(&payload);
                    if fin {
                        return Ok(Some(if frag_opcode == Some(0x1) {
                            WsMessage::Text(String::from_utf8(frag_buf).unwrap())
                        } else {
                            WsMessage::Binary(frag_buf)
                        }));
                    }
                }
                other => panic!("unexpected opcode 0x{other:x}"),
            }
        }
    }

    #[test]
    fn rfc6455_websocket_accept_key_matches_official_vector() {
        // RFC 6455 Section 1.3 official example vector.
        assert_eq!(
            ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[tokio::test]
    async fn ws_frame_roundtrip_handles_masked_client_and_server_frames() {
        // 1. Server-to-client unmasked text + 16-bit binary frame (5,120 bytes = 160 ms PCM)
        let mut wire = Vec::new();
        write_ws_text_async(&mut wire, "{\"type\":\"ready\"}")
            .await
            .unwrap();
        let pcm_bytes = vec![0x2Au8; 5120];
        write_ws_binary_async(&mut wire, &pcm_bytes).await.unwrap();
        write_ws_pong_async(&mut wire, b"ok").await.unwrap();
        write_ws_close_async(&mut wire).await.unwrap();

        let mut cur = Cursor::new(wire);
        assert_eq!(
            read_ws_message_async(&mut cur).await.unwrap(),
            Some(WsMessage::Text("{\"type\":\"ready\"}".into()))
        );
        assert_eq!(
            read_ws_message_async(&mut cur).await.unwrap(),
            Some(WsMessage::Binary(pcm_bytes))
        );
        assert_eq!(
            read_ws_message_async(&mut cur).await.unwrap(),
            Some(WsMessage::Pong(b"ok".to_vec()))
        );
        assert_eq!(
            read_ws_message_async(&mut cur).await.unwrap(),
            Some(WsMessage::Close)
        );

        // 2. Masked fragmented client text frame
        let mask = [0x37u8, 0xFA, 0x21, 0x3D];
        let part1 = b"{\"type\":";
        let part2 = b"\"reset\"}";
        let mut masked_wire = Vec::new();
        // Fragment 1: FIN=0, opcode=0x1, MASK=1
        masked_wire.push(0x01);
        masked_wire.push(0x80 | (part1.len() as u8));
        masked_wire.extend_from_slice(&mask);
        for (i, &b) in part1.iter().enumerate() {
            masked_wire.push(b ^ mask[i & 3]);
        }
        // Fragment 2: FIN=1, opcode=0x0, MASK=1
        masked_wire.push(0x80);
        masked_wire.push(0x80 | (part2.len() as u8));
        masked_wire.extend_from_slice(&mask);
        for (i, &b) in part2.iter().enumerate() {
            masked_wire.push(b ^ mask[i & 3]);
        }
        let mut cur2 = Cursor::new(masked_wire);
        assert_eq!(
            read_ws_message_async(&mut cur2).await.unwrap(),
            Some(WsMessage::Text("{\"type\":\"reset\"}".into()))
        );
    }

    #[test]
    fn pcm_le_i16_roundtrip_preserves_range_and_rejects_odd_bytes() {
        let src = [-1.0_f32, -0.5, 0.0, 0.25, 0.9999];
        let raw = pcm_f32_to_le_i16_bytes(&src);
        assert_eq!(raw.len(), src.len() * 2);
        let decoded = pcm_le_i16_bytes_to_f32(&raw).unwrap();
        for (a, b) in src.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 2e-4, "mismatch: {a} vs {b}");
        }
        assert!(pcm_le_i16_bytes_to_f32(&[1, 2, 3]).is_err());
    }

    #[test]
    fn utc_iso8601_formats_epoch_and_known_date_accurately() {
        assert_eq!(format_utc_iso8601(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
        // 2026-12-27T15:30:45.123Z = 20814 days * 86400 + 15*3600 + 30*60 + 45 = 1_798_385_445s
        let ts = UNIX_EPOCH + Duration::from_secs(1_798_385_445) + Duration::from_millis(123);
        assert_eq!(format_utc_iso8601(ts), "2026-12-27T15:30:45.123Z");
    }

    #[test]
    fn event_logger_and_health_payload_expose_observability_fields() {
        let log_path = std::env::temp_dir().join(format!(
            "lfm3_duplex_p1a_server_test_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&log_path);

        let logger = Arc::new(EventLogger::open(Some(log_path.clone())).unwrap());
        logger.log(1, "connected", json!({"speak_mode": "clause-audio"}));
        logger.log(1, "disconnected", json!({"reason": "client_close"}));

        let lines: Vec<String> = std::fs::read_to_string(&log_path)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(lines.len(), 2);
        let first: Value = serde_json::from_str(&lines[0]).unwrap();
        let second: Value = serde_json::from_str(&lines[1]).unwrap();
        assert_eq!(first["event"], "connected");
        assert!(first["ts"].as_str().unwrap().ends_with('Z'));
        assert_eq!(second["event"], "disconnected");
        assert_eq!(second["data"]["reason"], "client_close");

        let session = Arc::new(InMemoryP1aSessionPort::new(0.4));
        session.set_runtime_stats(LiveSessionRuntimeStats {
            session_state: P1aLiveState::Speaking,
            completed_turns: 3,
            echo_suppressed_total: 4,
            barge_in_total: 1,
            kv_compacted_total: 2,
        });
        let (epoch_tx, _epoch_rx) = watch::channel(1u64);
        let state = P1aServerState {
            meta: P1aServerMetadata {
                model_name: "v19_merged_model".into(),
                gates_name: "gates.safetensors".into(),
                loop_depth: 1,
                barge_enc_dim: 2048,
                tau_speak: 0.48,
                tau_bc: 0.52,
                tau_barge: 0.60,
                run_spec: P1aRunSpec {
                    backend: P1aBackend::Metal,
                    precision: P1aPrecision::F16,
                    speak_mode: SpeakMode::ClauseAudio,
                    ..P1aRunSpec::default()
                },
                live_mic_conditioner_enabled: true,
                tools_enabled: true,
                tool_count: 1,
            },
            active_ws_epoch: AtomicU64::new(1),
            epoch_tx,
            active_connections: Arc::new(AtomicUsize::new(2)),
            event_logger: logger,
            route_feature_dumper: Arc::new(EventLogger::open(None).unwrap()),
            session,
            tool_runtime: P1aToolRuntimeHandle::default(),
        };
        let health = build_health_payload(&state);
        assert_eq!(health["ok"], true);
        assert_eq!(health["active_connections"], 2);
        assert_eq!(health["session_state"], "SPEAKING");
        assert_eq!(health["completed_turns"], 3);
        assert_eq!(health["echo_suppressed_total"], 4);
        assert_eq!(health["barge_in_total"], 1);
        assert_eq!(health["audio_rep_penalty"], json!(1.2f32));
        assert_eq!(health["audio_rep_window"], 64);
        assert_eq!(health["text_rep_penalty"], json!(1.1f32));
        assert_eq!(health["first_clause_max_chars"], 16);
        assert_eq!(health["clause_max_chars"], 24);
        assert_eq!(health["log_file"], log_path.display().to_string());

        let _ = std::fs::remove_file(&log_path);
    }

    #[test]
    fn health_and_ready_wire_json_preserve_exact_keys_and_values() {
        let meta = P1aServerMetadata {
            model_name: "v19_merged_model".into(),
            gates_name: "gates.safetensors".into(),
            loop_depth: 1,
            barge_enc_dim: 2048,
            tau_speak: 0.48,
            tau_bc: 0.52,
            tau_barge: 0.60,
            run_spec: P1aRunSpec {
                backend: P1aBackend::Metal,
                precision: P1aPrecision::F16,
                audio_temperature: 0.45,
                audio_rep_penalty: 1.25,
                audio_rep_window: 48,
                text_rep_penalty: 1.15,
                speak_mode: SpeakMode::ClauseAudio,
                first_clause_max_chars: 14,
                clause_max_chars: 22,
                seed: 77,
                allow_experimental_loop: false,
                max_loop_passes: 2,
                ..P1aRunSpec::default()
            },
            live_mic_conditioner_enabled: true,
            tools_enabled: true,
            tool_count: 1,
        };
        let (epoch_tx, _epoch_rx) = watch::channel(1u64);
        let state = P1aServerState {
            meta: meta.clone(),
            active_ws_epoch: AtomicU64::new(1),
            epoch_tx,
            active_connections: Arc::new(AtomicUsize::new(1)),
            event_logger: Arc::new(EventLogger::open(None).unwrap()),
            route_feature_dumper: Arc::new(EventLogger::open(None).unwrap()),
            session: Arc::new(InMemoryP1aSessionPort::new(0.45)),
            tool_runtime: P1aToolRuntimeHandle::default(),
        };

        let health = build_health_payload(&state);
        let health_keys: BTreeSet<&str> = health
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let expected_health_keys: BTreeSet<&str> = [
            "ok",
            "protocol",
            "model",
            "gates",
            "backend",
            "precision",
            "loop_depth",
            "barge_enc_dim",
            "audio_in_sample_rate",
            "audio_out_sample_rate",
            "chunk_ms",
            "audio_temperature",
            "audio_rep_penalty",
            "audio_rep_window",
            "text_rep_penalty",
            "first_clause_max_chars",
            "clause_max_chars",
            "speak_mode",
            "live_mic_conditioner",
            "tau_speak",
            "tau_bc",
            "tau_barge",
            "ws_path",
            "active_connections",
            "session_state",
            "completed_turns",
            "echo_suppressed_total",
            "barge_in_total",
            "log_file",
            "tools_enabled",
            "tool_count",
            "mcp_server_count",
            "background_tasks_running",
            "pending_announcements",
            "tool_router_enabled",
            "tool_routing_mode",
            "escalation_enabled",
            "escalation_model",
        ]
        .into_iter()
        .collect();
        assert_eq!(health_keys, expected_health_keys);
        assert_eq!(health["tools_enabled"], true);
        assert_eq!(health["tool_count"], 1);
        assert_eq!(health["mcp_server_count"], 0);
        assert_eq!(health["background_tasks_running"], 0);
        assert_eq!(health["pending_announcements"], 0);
        assert_eq!(health["backend"], "metal");
        assert_eq!(health["precision"], "f16");
        assert_eq!(health["audio_temperature"], json!(0.45f32));
        assert_eq!(health["audio_rep_penalty"], json!(1.25f32));
        assert_eq!(health["audio_rep_window"], 48);
        assert_eq!(health["text_rep_penalty"], json!(1.15f32));
        assert_eq!(health["first_clause_max_chars"], 14);
        assert_eq!(health["clause_max_chars"], 22);
        assert_eq!(health["speak_mode"], "clause-audio");

        let ready = build_ready_message(&meta, 0.45, 3);
        let ready_val: Value = serde_json::to_value(&ready).unwrap();
        let ready_keys: BTreeSet<&str> = ready_val
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let expected_ready_keys: BTreeSet<&str> = [
            "type",
            "protocol",
            "model",
            "gates",
            "backend",
            "precision",
            "audio_in_hz",
            "audio_out_hz",
            "chunk_ms",
            "in_samples_per_chunk",
            "audio_temperature",
            "speak_mode",
            "live_mic_conditioner",
            "tau_speak",
            "tau_bc",
            "tau_barge",
            "session_epoch",
        ]
        .into_iter()
        .collect();
        assert_eq!(ready_keys, expected_ready_keys);
        assert_eq!(ready_val["type"], "ready");
        assert_eq!(ready_val["backend"], "metal");
        assert_eq!(ready_val["precision"], "f16");
        assert_eq!(ready_val["speak_mode"], "clause-audio");
        assert_eq!(ready_val["audio_temperature"], json!(0.45f32));
        assert_eq!(ready_val["session_epoch"], 3);
    }

    #[test]
    fn serve_p1a_rejects_invalid_run_spec_before_loading_model() {
        let cfg = P1aServerConfig {
            model_dir: PathBuf::from("/nonexistent/model"),
            gates_path: PathBuf::from("/nonexistent/gates.safetensors"),
            host: "127.0.0.1".into(),
            port: 0,
            device: Device::flex(),
            run_spec: P1aRunSpec {
                audio_temperature: 5.0,
                ..P1aRunSpec::default()
            },
            live_mic_conditioner: LiveMicConditionerConfig::default(),
            tools_enabled: true,
            mcp_config: None,
            backend_delegation: BackendDelegationConfig::default(),
            log_file: None,
            dump_route_features: None,
        };
        let err = serve_p1a(cfg).unwrap_err();
        assert!(
            err.to_string().contains("invalid audio_temperature"),
            "unexpected error: {err}"
        );
    }

    fn test_metadata() -> P1aServerMetadata {
        P1aServerMetadata {
            model_name: "v19_in_memory_test".into(),
            gates_name: "gates_test.safetensors".into(),
            loop_depth: 1,
            barge_enc_dim: 2048,
            tau_speak: 0.48,
            tau_bc: 0.52,
            tau_barge: 0.60,
            run_spec: P1aRunSpec {
                backend: P1aBackend::Cpu,
                precision: P1aPrecision::F32,
                speak_mode: SpeakMode::ClauseAudio,
                ..P1aRunSpec::default()
            },
            live_mic_conditioner_enabled: true,
            tools_enabled: true,
            tool_count: 1,
        }
    }

    struct LoopbackServer {
        addr: std::net::SocketAddr,
        shutdown: Arc<AtomicBool>,
        join: Option<thread::JoinHandle<()>>,
    }

    impl LoopbackServer {
        fn start(session: Arc<dyn P1aSessionPort>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback 127.0.0.1:0");
            let addr = listener.local_addr().expect("local_addr");
            let shutdown = Arc::new(AtomicBool::new(false));
            let shutdown_bg = Arc::clone(&shutdown);
            let meta = test_metadata();
            let join = thread::spawn(move || {
                let _ = serve_p1a_listener(listener, meta, session, None, Some(shutdown_bg));
            });
            Self {
                addr,
                shutdown,
                join: Some(join),
            }
        }
    }

    impl Drop for LoopbackServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Release);
            let _ = TcpStream::connect(self.addr);
            if let Some(handle) = self.join.take() {
                let _ = handle.join();
            }
        }
    }

    struct TestWsClient {
        reader: BufReader<TcpStream>,
    }

    impl TestWsClient {
        fn connect(addr: std::net::SocketAddr, key: &str) -> Self {
            let mut stream = TcpStream::connect(addr).expect("connect ws");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let req = format!(
                "GET /ws HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            );
            stream.write_all(req.as_bytes()).unwrap();
            stream.flush().unwrap();

            let mut reader = BufReader::new(stream);
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                reader.read_exact(&mut byte).unwrap();
                head.push(byte[0]);
            }
            let head_str = String::from_utf8(head).unwrap();
            assert!(
                head_str.starts_with("HTTP/1.1 101 Switching Protocols"),
                "unexpected handshake: {head_str}"
            );
            let expected_accept = ws_accept_key(key);
            assert!(
                head_str.contains(&format!("Sec-WebSocket-Accept: {expected_accept}")),
                "missing accept key {expected_accept} in {head_str}"
            );
            Self { reader }
        }

        fn send_masked_frame(&mut self, opcode: u8, payload: &[u8]) {
            let mask = [0x12u8, 0x34, 0x56, 0x78];
            let mut hdr = Vec::with_capacity(14 + payload.len());
            hdr.push(0x80 | (opcode & 0x0F));
            let len = payload.len();
            if len <= 125 {
                hdr.push(0x80 | (len as u8));
            } else if len <= u16::MAX as usize {
                hdr.push(0x80 | 126);
                hdr.extend_from_slice(&(len as u16).to_be_bytes());
            } else {
                hdr.push(0x80 | 127);
                hdr.extend_from_slice(&(len as u64).to_be_bytes());
            }
            hdr.extend_from_slice(&mask);
            for (i, &b) in payload.iter().enumerate() {
                hdr.push(b ^ mask[i & 3]);
            }
            let stream = self.reader.get_mut();
            stream.write_all(&hdr).unwrap();
            stream.flush().unwrap();
        }

        fn send_text(&mut self, text: &str) {
            self.send_masked_frame(0x1, text.as_bytes());
        }

        fn send_control(&mut self, ctrl: &P1aClientControl) {
            let json = serde_json::to_string(ctrl).unwrap();
            self.send_text(&json);
        }

        fn send_binary(&mut self, data: &[u8]) {
            self.send_masked_frame(0x2, data);
        }

        fn send_ping(&mut self, data: &[u8]) {
            self.send_masked_frame(0x9, data);
        }

        fn send_close(&mut self) {
            self.send_masked_frame(0x8, &1000u16.to_be_bytes());
        }

        fn recv_raw(&mut self) -> Option<WsMessage> {
            read_ws_message_sync(&mut self.reader).unwrap()
        }

        fn recv_server_msg(&mut self) -> P1aServerMessage {
            match self.recv_raw() {
                Some(WsMessage::Text(text)) => serde_json::from_str(&text).unwrap_or_else(|e| {
                    panic!("failed to parse P1aServerMessage from {text:?}: {e}")
                }),
                other => panic!("expected text P1aServerMessage, got {other:?}"),
            }
        }
    }

    #[test]
    fn loopback_ws_protocol_flow_covers_ready_audio_telemetry_transcript_and_controls() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let out_pcm_24k: Vec<f32> = (0..crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK)
            .map(|i| ((i as f32) * 0.05).sin() * 0.25)
            .collect();
        port.push_chunk_outcome(Ok(LiveP1aChunkOutput {
            chunk_index: 0,
            turn_id: 1,
            state: P1aLiveState::Speaking,
            event: Some("UTTERANCE_EOS".into()),
            flush_playback: false,
            text_delta: "你好！".into(),
            audio_pcm_24k: Some(out_pcm_24k.clone()),
            p_spk: 0.91,
            p_bc: 0.03,
            p_barge: 0.01,
            rms_db: -22.5,
            snr_db: 15.0,
            is_speech: true,
            latency_ms: 14.5,
            gate_ms: 0.25,
            ttfa_mixed_ms: Some(12.0),
            ttfa_first_audio_ms: Some(14.5),
            audio_temperature: 0.4,
            clause_index: 1,
            turn_audio_ms: 160,
            echo_corr: 0.02,
            echo_resid_rms_db: -22.5,
            echo_suppressed: false,
            needs_post_turn_asr: true,
            has_pending_idle_asr: false,
            ready_for_idle_asr: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
        }));
        port.push_asr_outcome(Ok(Some(LiveUserTranscript {
            turn_id: 1,
            text: "请问今天天气".into(),
            asr_ms: 62.5,
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 0.0,
            prefill_ms: 12.0,
            decode_ms: 50.5,
            decode_steps: 6,
            audio_ms: 960,
            kv_compacted: true,
            kv_compaction: None,
        })));

        let server = LoopbackServer::start(Arc::clone(&port) as Arc<dyn P1aSessionPort>);

        // 1. Verify GET /api/health returns typed P1aHealthResponse.
        {
            let mut http = TcpStream::connect(server.addr).unwrap();
            http.write_all(
                b"GET /api/health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
            let mut resp = String::new();
            http.read_to_string(&mut resp).unwrap();
            assert!(resp.starts_with("HTTP/1.1 200 OK"));
            let body = resp.split("\r\n\r\n").nth(1).unwrap();
            let health: P1aHealthResponse = serde_json::from_str(body).unwrap();
            assert!(health.ok);
            assert_eq!(health.ws_path, "/ws");
            assert_eq!(health.model, "v19_in_memory_test");
        }

        // 2. Connect WS and verify `ready`.
        let mut ws = TestWsClient::connect(server.addr, "dGhlIHNhbXBsZSBub25jZQ==");
        match ws.recv_server_msg() {
            P1aServerMessage::Ready {
                model,
                audio_in_hz,
                audio_out_hz,
                chunk_ms,
                in_samples_per_chunk,
                audio_temperature,
                session_epoch,
                ..
            } => {
                assert_eq!(model, "v19_in_memory_test");
                assert_eq!(audio_in_hz, AUDIO_IN_SAMPLE_RATE);
                assert_eq!(audio_out_hz, AUDIO_OUT_SAMPLE_RATE);
                assert_eq!(chunk_ms, CHUNK_MS);
                assert_eq!(in_samples_per_chunk, AUDIO_IN_SAMPLES_PER_CHUNK);
                assert!((audio_temperature - 0.4).abs() < 1e-5);
                assert_eq!(session_epoch, 1);
            }
            other => panic!("expected Ready, got {other:?}"),
        }

        // 3. Stream one 160 ms 16 kHz i16 LE PCM chunk -> telemetry + binary 24 kHz PCM + user_transcript.
        let in_pcm = vec![0.1_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        ws.send_binary(&pcm_f32_to_le_i16_bytes(&in_pcm));

        match ws.recv_server_msg() {
            P1aServerMessage::Telemetry {
                chunk_index,
                turn_id,
                state,
                event,
                text_delta,
                audio_samples,
                ..
            } => {
                assert_eq!(chunk_index, 0);
                assert_eq!(turn_id, 1);
                assert_eq!(state, "SPEAKING");
                assert_eq!(event.as_deref(), Some("UTTERANCE_EOS"));
                assert_eq!(text_delta, "你好！");
                assert_eq!(audio_samples, out_pcm_24k.len());
            }
            other => panic!("expected Telemetry, got {other:?}"),
        }

        match ws.recv_raw() {
            Some(WsMessage::Binary(raw_audio)) => {
                assert_eq!(raw_audio.len(), out_pcm_24k.len() * 2);
                let decoded = pcm_le_i16_bytes_to_f32(&raw_audio).unwrap();
                assert_eq!(decoded.len(), out_pcm_24k.len());
                assert!((decoded[10] - out_pcm_24k[10]).abs() < 2e-4);
            }
            other => panic!("expected binary 24 kHz audio frame, got {other:?}"),
        }

        match ws.recv_server_msg() {
            P1aServerMessage::UserTranscript {
                turn_id,
                text,
                asr_ms,
                interrupted,
                skipped,
            } => {
                assert_eq!(turn_id, 1);
                assert_eq!(text, "请问今天天气");
                assert!((asr_ms - 62.5).abs() < 1e-6);
                assert!(!interrupted);
                assert!(!skipped);
            }
            other => panic!("expected UserTranscript, got {other:?}"),
        }

        // 4. Control frames: ping -> pong, config -> config_ok, reset -> reset_ok, RFC 6455 Ping -> Pong.
        ws.send_control(&P1aClientControl::Ping {
            ts: Some(json!(98765)),
        });
        assert_eq!(
            ws.recv_server_msg(),
            P1aServerMessage::pong(Some(json!(98765)))
        );

        ws.send_control(&P1aClientControl::Config {
            audio_temperature: Some(0.75),
        });
        assert_eq!(ws.recv_server_msg(), P1aServerMessage::config_ok(0.75));

        ws.send_control(&P1aClientControl::Reset {
            seed: Some(99),
            audio_temperature: Some(0.35),
        });
        assert_eq!(ws.recv_server_msg(), P1aServerMessage::reset_ok(0.35));

        ws.send_ping(b"hb");
        assert_eq!(ws.recv_raw(), Some(WsMessage::Pong(b"hb".to_vec())));

        ws.send_close();
        assert_eq!(ws.recv_raw(), Some(WsMessage::Close));

        assert_eq!(port.step_chunk_lens(), vec![AUDIO_IN_SAMPLES_PER_CHUNK]);
        assert_eq!(port.asr_call_count(), 1);
        assert_eq!(port.config_calls(), vec![0.75]);
        assert_eq!(
            port.reset_calls(),
            vec![(Some(20_261_225), Some(0.4)), (Some(99), Some(0.35))]
        );
    }

    #[test]
    fn loopback_ws_new_connection_supersedes_previous_session_with_superseded_frame() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let server = LoopbackServer::start(Arc::clone(&port) as Arc<dyn P1aSessionPort>);

        let mut client1 = TestWsClient::connect(server.addr, "AAAAAAAAAAAAAAAAAAAAAA==");
        match client1.recv_server_msg() {
            P1aServerMessage::Ready { session_epoch, .. } => assert_eq!(session_epoch, 1),
            other => panic!("expected client1 Ready, got {other:?}"),
        }

        // Client 2 takes ownership of the live session (epoch -> 2), immediately pushing
        // `superseded` + WS Close to Client 1 via `tokio::sync::watch` without Client 1
        // having to send another frame.
        let mut client2 = TestWsClient::connect(server.addr, "BBBBBBBBBBBBBBBBBBBBBB==");
        match client2.recv_server_msg() {
            P1aServerMessage::Ready { session_epoch, .. } => assert_eq!(session_epoch, 2),
            other => panic!("expected client2 Ready, got {other:?}"),
        }

        match client1.recv_server_msg() {
            P1aServerMessage::Superseded { message } => {
                assert!(message.contains("newer WebSocket session"));
            }
            other => panic!("expected Superseded on client1, got {other:?}"),
        }
        assert_eq!(client1.recv_raw(), Some(WsMessage::Close));

        // Client 2 continues working cleanly.
        client2.send_control(&P1aClientControl::Ping { ts: Some(json!(2)) });
        assert_eq!(
            client2.recv_server_msg(),
            P1aServerMessage::pong(Some(json!(2)))
        );
        client2.send_close();
        assert_eq!(client2.recv_raw(), Some(WsMessage::Close));
    }

    #[test]
    fn loopback_ws_invalid_payloads_and_backend_errors_emit_typed_error_without_dropping_session() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        port.push_chunk_outcome(Err(DuplexError::Protocol("simulated gpu fault".into())));
        let server = LoopbackServer::start(Arc::clone(&port) as Arc<dyn P1aSessionPort>);

        let mut ws = TestWsClient::connect(server.addr, "CCCCCCCCCCCCCCCCCCCCCC==");
        assert!(matches!(
            ws.recv_server_msg(),
            P1aServerMessage::Ready { .. }
        ));

        // 1. Malformed JSON control message.
        ws.send_text("{not-valid-json");
        match ws.recv_server_msg() {
            P1aServerMessage::Error { message } => {
                assert!(message.contains("invalid control JSON"));
            }
            other => panic!("expected Error for malformed JSON, got {other:?}"),
        }

        // 2. Unknown control type.
        ws.send_text(r#"{"type":"unknown_cmd"}"#);
        match ws.recv_server_msg() {
            P1aServerMessage::Error { message } => {
                assert!(message.contains("invalid control JSON"));
            }
            other => panic!("expected Error for unknown control type, got {other:?}"),
        }

        // 3. Odd-byte binary PCM payload.
        ws.send_binary(&[1u8, 2, 3]);
        assert!(matches!(
            ws.recv_server_msg(),
            P1aServerMessage::Error { .. }
        ));

        // 4. Oversized binary PCM frame (> 2 * 2560 samples).
        let oversized = vec![0u8; (AUDIO_IN_SAMPLES_PER_CHUNK * 2 + 1) * 2];
        ws.send_binary(&oversized);
        match ws.recv_server_msg() {
            P1aServerMessage::Error { message } => {
                assert!(message.contains("audio frame has"));
            }
            other => panic!("expected Error for oversized frame, got {other:?}"),
        }

        // 5. Backend inference error on a valid 160 ms chunk.
        let valid_pcm = pcm_f32_to_le_i16_bytes(&vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        ws.send_binary(&valid_pcm);
        match ws.recv_server_msg() {
            P1aServerMessage::Error { message } => {
                assert!(message.contains("simulated gpu fault"));
            }
            other => panic!("expected backend Error, got {other:?}"),
        }

        // 6. Session stays alive and handles subsequent valid commands cleanly.
        ws.send_control(&P1aClientControl::Ping {
            ts: Some(json!("still-alive")),
        });
        assert_eq!(
            ws.recv_server_msg(),
            P1aServerMessage::pong(Some(json!("still-alive")))
        );

        ws.send_close();
        assert_eq!(ws.recv_raw(), Some(WsMessage::Close));
    }

    struct AsyncLoopbackServer {
        addr: std::net::SocketAddr,
        shutdown_tx: watch::Sender<bool>,
        task: Option<tokio::task::JoinHandle<()>>,
    }

    impl AsyncLoopbackServer {
        async fn start(session: Arc<dyn P1aSessionPort>) -> Self {
            Self::start_with_tools(session, P1aToolRuntimeHandle::default()).await
        }

        async fn start_with_tools(
            session: Arc<dyn P1aSessionPort>,
            tool_runtime: P1aToolRuntimeHandle,
        ) -> Self {
            let listener = TokioTcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind async loopback 127.0.0.1:0");
            let addr = listener.local_addr().expect("local_addr");
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let mut meta = test_metadata();
            meta.tool_count = tool_runtime.registry.front_model_tool_count();
            let task = tokio::spawn(async move {
                let _ = serve_p1a_async_with_tools(
                    listener,
                    meta,
                    session,
                    tool_runtime,
                    None,
                    Some(shutdown_rx),
                )
                .await;
            });
            Self {
                addr,
                shutdown_tx,
                task: Some(task),
            }
        }

        async fn stop(mut self) {
            let _ = self.shutdown_tx.send(true);
            if let Some(task) = self.task.take() {
                let _ = task.await;
            }
        }
    }

    impl Drop for AsyncLoopbackServer {
        fn drop(&mut self) {
            let _ = self.shutdown_tx.send(true);
            if let Some(task) = self.task.take() {
                task.abort();
            }
        }
    }

    struct AsyncTestWsClient {
        reader: TokioBufReader<OwnedReadHalf>,
        writer: OwnedWriteHalf,
    }

    impl AsyncTestWsClient {
        async fn connect(addr: std::net::SocketAddr, key: &str) -> Self {
            let mut stream = TokioTcpStream::connect(addr)
                .await
                .expect("async connect ws");
            let req = format!(
                "GET /ws HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            );
            stream.write_all(req.as_bytes()).await.unwrap();
            stream.flush().await.unwrap();

            let (read_half, writer) = stream.into_split();
            let mut reader = TokioBufReader::new(read_half);
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                reader.read_exact(&mut byte).await.unwrap();
                head.push(byte[0]);
            }
            let head_str = String::from_utf8(head).unwrap();
            assert!(
                head_str.starts_with("HTTP/1.1 101 Switching Protocols"),
                "unexpected handshake: {head_str}"
            );
            let expected_accept = ws_accept_key(key);
            assert!(
                head_str.contains(&format!("Sec-WebSocket-Accept: {expected_accept}")),
                "missing accept key {expected_accept} in {head_str}"
            );
            Self { reader, writer }
        }

        async fn send_masked_frame(&mut self, opcode: u8, payload: &[u8]) {
            let mask = [0x12u8, 0x34, 0x56, 0x78];
            let mut hdr = Vec::with_capacity(14 + payload.len());
            hdr.push(0x80 | (opcode & 0x0F));
            let len = payload.len();
            if len <= 125 {
                hdr.push(0x80 | (len as u8));
            } else if len <= u16::MAX as usize {
                hdr.push(0x80 | 126);
                hdr.extend_from_slice(&(len as u16).to_be_bytes());
            } else {
                hdr.push(0x80 | 127);
                hdr.extend_from_slice(&(len as u64).to_be_bytes());
            }
            hdr.extend_from_slice(&mask);
            for (i, &b) in payload.iter().enumerate() {
                hdr.push(b ^ mask[i & 3]);
            }
            self.writer.write_all(&hdr).await.unwrap();
            self.writer.flush().await.unwrap();
        }

        async fn send_control(&mut self, ctrl: &P1aClientControl) {
            let json = serde_json::to_string(ctrl).unwrap();
            self.send_masked_frame(0x1, json.as_bytes()).await;
        }

        async fn send_binary(&mut self, data: &[u8]) {
            self.send_masked_frame(0x2, data).await;
        }

        async fn send_ping(&mut self, data: &[u8]) {
            self.send_masked_frame(0x9, data).await;
        }

        async fn send_close(&mut self) {
            self.send_masked_frame(0x8, &1000u16.to_be_bytes()).await;
        }

        async fn recv_raw(&mut self) -> Option<WsMessage> {
            tokio::time::timeout(
                Duration::from_secs(2),
                read_ws_message_async(&mut self.reader),
            )
            .await
            .expect("ws recv timed out")
            .expect("ws recv io error")
        }

        async fn recv_server_msg(&mut self) -> P1aServerMessage {
            match self.recv_raw().await {
                Some(WsMessage::Text(text)) => serde_json::from_str(&text).unwrap_or_else(|e| {
                    panic!("failed to parse P1aServerMessage from {text:?}: {e}")
                }),
                other => panic!("expected text P1aServerMessage, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn async_loopback_server_pushes_tool_and_background_events_while_client_is_silent() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let server = AsyncLoopbackServer::start(Arc::clone(&port) as Arc<dyn P1aSessionPort>).await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "DDDDDDDDDDDDDDDDDDDDDD==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 1,
                ..
            }
        ));

        // Wait briefly for `attach_push_channel` to settle (runs right after `Ready` send).
        for _ in 0..50 {
            if port.has_attached_push_channel() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(port.has_attached_push_channel());

        // Client sends ZERO PCM frames and ZERO control messages; server asynchronously pushes
        // ToolCallEvent, BackgroundTaskEvent, and 24 kHz announcement audio in real time.
        let tool_ev = P1aServerMessage::ToolCallEvent {
            call_id: "tc-101".into(),
            tool_name: "get_current_time".into(),
            mode: ToolExecMode::Foreground,
            side_effect: ToolSideEffect::ReadOnly,
            status: AsyncTaskStatus::Completed,
            turn_epoch: Some(1),
            task_id: None,
            elapsed_ms: Some(4),
            summary: Some("2026-12-28 11:45".into()),
            error: None,
            awaiting_confirmation: false,
        };
        let bg_ev = P1aServerMessage::BackgroundTaskEvent {
            task_id: "bg-202".into(),
            tool_name: Some("delegate_background".into()),
            status: AsyncTaskStatus::Completed,
            elapsed_ms: Some(3_420),
            summary: Some("报告已整理完成".into()),
            error: None,
            queued_for_announcement: true,
        };
        let announce_pcm: Vec<f32> = (0..480).map(|i| ((i as f32) * 0.1).sin() * 0.2).collect();

        assert!(port.push_server_message(tool_ev.clone()));
        assert!(port.push_server_message(bg_ev.clone()));
        assert!(port.push_server_event(P1aServerPush::AudioPcm24k(announce_pcm.clone())));

        assert_eq!(ws.recv_server_msg().await, tool_ev);
        assert_eq!(ws.recv_server_msg().await, bg_ev);
        match ws.recv_raw().await {
            Some(WsMessage::Binary(raw)) => {
                let decoded = pcm_le_i16_bytes_to_f32(&raw).unwrap();
                assert_eq!(decoded.len(), announce_pcm.len());
                assert!((decoded[10] - announce_pcm[10]).abs() < 2e-4);
            }
            other => panic!("expected pushed binary 24 kHz audio frame, got {other:?}"),
        }

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_new_connection_immediately_supersedes_idle_previous_client() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let server = AsyncLoopbackServer::start(Arc::clone(&port) as Arc<dyn P1aSessionPort>).await;

        let mut client1 = AsyncTestWsClient::connect(server.addr, "EEEEEEEEEEEEEEEEEEEEEE==").await;
        assert!(matches!(
            client1.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 1,
                ..
            }
        ));

        // Client 1 stays completely silent while Client 2 connects and takes over.
        let t0 = Instant::now();
        let mut client2 = AsyncTestWsClient::connect(server.addr, "FFFFFFFFFFFFFFFFFFFFFF==").await;
        assert!(matches!(
            client2.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 2,
                ..
            }
        ));

        // Client 1 must be woken immediately by `tokio::sync::watch` without sending any frame.
        match client1.recv_server_msg().await {
            P1aServerMessage::Superseded { message } => {
                assert!(message.contains("newer WebSocket session"));
            }
            other => panic!("expected immediate Superseded on idle client1, got {other:?}"),
        }
        assert_eq!(client1.recv_raw().await, Some(WsMessage::Close));
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "supersede took too long: {:?}",
            t0.elapsed()
        );

        client2.send_close().await;
        assert_eq!(client2.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_cancel_task_and_confirm_tool_controls_roundtrip_and_dispatch() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let server = AsyncLoopbackServer::start(Arc::clone(&port) as Arc<dyn P1aSessionPort>).await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "GGGGGGGGGGGGGGGGGGGGGG==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        // 1. Uplink cancel_task -> dispatched and acknowledged with BackgroundTaskEvent(Cancelled).
        ws.send_control(&P1aClientControl::CancelTask {
            task_id: "bg-77".into(),
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::BackgroundTaskEvent {
                task_id,
                status,
                queued_for_announcement,
                ..
            } => {
                assert_eq!(task_id, "bg-77");
                assert_eq!(status, AsyncTaskStatus::Cancelled);
                assert!(!queued_for_announcement);
            }
            other => panic!("expected BackgroundTaskEvent ack, got {other:?}"),
        }

        // 2. Uplink confirm_tool (approved=true and approved=false) -> dispatched with exact args.
        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: "tc-approve".into(),
            approved: true,
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                status,
                side_effect,
                awaiting_confirmation,
                ..
            } => {
                assert_eq!(call_id, "tc-approve");
                assert_eq!(status, AsyncTaskStatus::Running);
                assert_eq!(side_effect, ToolSideEffect::Mutating);
                assert!(!awaiting_confirmation);
            }
            other => panic!("expected ToolCallEvent approved ack, got {other:?}"),
        }

        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: "tc-deny".into(),
            approved: false,
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                status,
                awaiting_confirmation,
                ..
            } => {
                assert_eq!(call_id, "tc-deny");
                assert_eq!(status, AsyncTaskStatus::Cancelled);
                assert!(!awaiting_confirmation);
            }
            other => panic!("expected ToolCallEvent denied ack, got {other:?}"),
        }

        assert_eq!(port.cancel_task_calls(), vec!["bg-77".to_string()]);
        assert_eq!(
            port.confirm_tool_calls(),
            vec![("tc-approve".into(), true), ("tc-deny".into(), false)]
        );

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_full_legacy_protocol_and_worker_thread_isolation_work_end_to_end() {
        // Verify WorkerP1aSessionPort bridges tokio async calls to a dedicated blocking std::thread
        // without blocking the tokio executor.
        let (cmd_tx, mut cmd_rx) = tokio_mpsc::unbounded_channel::<WorkerCmd>();
        let worker_stats = Arc::new(Mutex::new(LiveSessionRuntimeStats::default()));
        let worker_thread = thread::spawn(move || {
            let mut temp = 0.4_f32;
            while let Some(cmd) = cmd_rx.blocking_recv() {
                match cmd {
                    WorkerCmd::Reset {
                        audio_temperature,
                        reply,
                        ..
                    } => {
                        if let Some(t) = audio_temperature {
                            temp = t;
                        }
                        let _ = reply.send(Ok(temp));
                    }
                    WorkerCmd::SetConfig {
                        audio_temperature,
                        reply,
                    } => {
                        temp = audio_temperature;
                        let _ = reply.send(Ok(temp));
                    }
                    WorkerCmd::StepChunk { reply, .. } => {
                        let _ = reply.send(Ok(LiveP1aChunkOutput {
                            chunk_index: 0,
                            turn_id: 1,
                            state: P1aLiveState::Speaking,
                            event: Some("SPEAK_ONSET".into()),
                            flush_playback: false,
                            text_delta: "好的".into(),
                            audio_pcm_24k: Some(vec![0.15_f32; 320]),
                            p_spk: 0.9,
                            p_bc: 0.02,
                            p_barge: 0.0,
                            rms_db: -25.0,
                            snr_db: 12.0,
                            is_speech: true,
                            latency_ms: 8.0,
                            gate_ms: 0.1,
                            ttfa_mixed_ms: Some(8.0),
                            ttfa_first_audio_ms: Some(12.0),
                            audio_temperature: temp,
                            clause_index: 1,
                            turn_audio_ms: 160,
                            echo_corr: 0.0,
                            echo_resid_rms_db: -25.0,
                            echo_suppressed: false,
                            needs_post_turn_asr: true,
                            has_pending_idle_asr: false,
                            ready_for_idle_asr: false,
                            skipped_user_transcripts: Vec::new(),
                            kv_compacted: false,
                            kv_compaction: None,
                            tool_trigger: None,
                            pre_speak_trigger: None,
                            cancelled_external_speak: None,
                            response_source: Some("front_2b".into()),
                        }));
                    }
                    WorkerCmd::RunPostTurnAsr { reply } => {
                        let _ = reply.send(Ok(Some(LiveUserTranscript {
                            turn_id: 1,
                            text: "现在几点了".into(),
                            asr_ms: 40.0,
                            interrupted: false,
                            skipped: false,
                            prepare_audio_ms: 0.0,
                            prefill_ms: 10.0,
                            decode_ms: 30.0,
                            decode_steps: 5,
                            audio_ms: 800,
                            kv_compacted: false,
                            kv_compaction: None,
                        })));
                    }
                    WorkerCmd::InjectToolResponseAndSpeak { reply, .. } => {
                        let _ = reply.send(Ok(None));
                    }
                    WorkerCmd::SpeakDirectForSuppressedTool { reply, .. } => {
                        let _ = reply.send(Ok(None));
                    }
                    WorkerCmd::RecordCancelledToolResponse { reply, .. } => {
                        let _ = reply.send(Ok(()));
                    }
                    WorkerCmd::BumpTurnEpoch { reply } => {
                        let _ = reply.send(Ok(1));
                    }
                    WorkerCmd::AttachPendingAnnouncements { .. } => {}
                    WorkerCmd::RecentTextHistory { reply, .. } => {
                        let _ = reply.send(Ok(Vec::new()));
                    }
                    WorkerCmd::RecentConversationContext { reply, .. } => {
                        let _ = reply.send(Ok(ConversationContextSnapshot::default()));
                    }
                    WorkerCmd::BeginExternalSpeak { reply, .. } => {
                        let _ = reply.send(Ok(None));
                    }
                    WorkerCmd::PushExternalClause { reply, .. } => {
                        let _ = reply.send(Ok(false));
                    }
                    WorkerCmd::FinishExternalStream { reply, .. } => {
                        let _ = reply.send(Ok(false));
                    }
                    WorkerCmd::CancelExternalSpeak { reply, .. } => {
                        let _ = reply.send(Ok(None));
                    }
                    WorkerCmd::PlayFillerClip { reply, .. } => {
                        let _ = reply.send(Ok(None));
                    }
                    WorkerCmd::RegisterExternalFillerPlayback { .. } => {}
                    WorkerCmd::PollPendingAnnouncement { reply, .. } => {
                        let _ = reply.send(Ok(None));
                    }
                    WorkerCmd::PollSummaryJob { reply } => {
                        let _ = reply.send(Ok(None));
                    }
                    WorkerCmd::ApplySessionSummary { reply, .. } => {
                        let _ = reply.send(Ok(false));
                    }
                    WorkerCmd::ExtractSingleToolCall { reply, .. } => {
                        let _ = reply.send(Ok(None));
                    }
                }
            }
        });

        let worker_port = Arc::new(WorkerP1aSessionPort::new(cmd_tx, worker_stats));
        let server =
            AsyncLoopbackServer::start(Arc::clone(&worker_port) as Arc<dyn P1aSessionPort>).await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "HHHHHHHHHHHHHHHHHHHHHH==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 1,
                ..
            }
        ));

        // 160 ms PCM -> telemetry + binary 24 kHz audio + user_transcript via dedicated blocking thread.
        let in_pcm = pcm_f32_to_le_i16_bytes(&vec![0.05_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        ws.send_binary(&in_pcm).await;
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                text_delta,
                audio_samples,
                ..
            } => {
                assert_eq!(text_delta, "好的");
                assert_eq!(audio_samples, 320);
            }
            other => panic!("expected Telemetry, got {other:?}"),
        }
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(b)) if b.len() == 640));
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript { text, .. } => assert_eq!(text, "现在几点了"),
            other => panic!("expected UserTranscript, got {other:?}"),
        }

        // Legacy controls + RFC 6455 ping still work seamlessly.
        ws.send_control(&P1aClientControl::Config {
            audio_temperature: Some(0.55),
        })
        .await;
        assert_eq!(
            ws.recv_server_msg().await,
            P1aServerMessage::config_ok(0.55)
        );

        ws.send_control(&P1aClientControl::Reset {
            seed: Some(7),
            audio_temperature: Some(0.3),
        })
        .await;
        assert_eq!(ws.recv_server_msg().await, P1aServerMessage::reset_ok(0.3));

        ws.send_control(&P1aClientControl::Ping {
            ts: Some(json!(42)),
        })
        .await;
        assert_eq!(
            ws.recv_server_msg().await,
            P1aServerMessage::pong(Some(json!(42)))
        );

        ws.send_ping(b"ok").await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Pong(b"ok".to_vec())));

        // Server push also works on WorkerP1aSessionPort without touching GPU thread.
        let push_msg = P1aServerMessage::BackgroundTaskEvent {
            task_id: "bg-worker-1".into(),
            tool_name: Some("delegate_background".into()),
            status: AsyncTaskStatus::Running,
            elapsed_ms: Some(250),
            summary: Some("正在后台整理".into()),
            error: None,
            queued_for_announcement: false,
        };
        assert!(worker_port.push_server_event(P1aServerPush::Message(push_msg.clone())));
        assert_eq!(ws.recv_server_msg().await, push_msg);

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
        drop(worker_port);
        worker_thread.join().expect("worker thread exited cleanly");
    }

    fn make_tool_trigger_chunk(
        chunk_index: u64,
        call_id: &str,
        turn_epoch: u64,
        user_text: &str,
        tool_name: &str,
        raw_xml: &str,
    ) -> LiveP1aChunkOutput {
        let call = crate::tool_runtime::parse_lfm3_tool_call(raw_xml).expect("valid test xml");
        assert_eq!(call.name, tool_name);
        LiveP1aChunkOutput {
            chunk_index,
            turn_id: turn_epoch,
            state: P1aLiveState::Listening,
            event: Some("TOOL_CALL_TRIGGERED".into()),
            flush_playback: false,
            text_delta: String::new(),
            audio_pcm_24k: None,
            p_spk: 0.94,
            p_bc: 0.02,
            p_barge: 0.0,
            rms_db: -24.0,
            snr_db: 14.0,
            is_speech: true,
            latency_ms: 12.0,
            gate_ms: 0.1,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 0,
            turn_audio_ms: 0,
            echo_corr: 0.0,
            echo_resid_rms_db: -24.0,
            echo_suppressed: false,
            needs_post_turn_asr: false,
            has_pending_idle_asr: false,
            ready_for_idle_asr: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: Some(ForegroundToolTrigger {
                call_id: call_id.to_string(),
                turn_epoch,
                turn_id: turn_epoch,
                user_text: user_text.to_string(),
                call,
            }),
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
        }
    }

    #[tokio::test]
    async fn async_loopback_fast_get_current_time_under_250ms_skips_filler_and_speaks_result() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let xml = "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>";
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            0,
            "tc-fast-1",
            1,
            "现在几点了",
            "get_current_time",
            xml,
        )));

        // Inject a pre-warmed filler clip — fast < 250 ms tool must NEVER emit it.
        let filler_clip = vec![12_345i16; crate::protocol::AUDIO_OUT_SAMPLES_PER_CHUNK];
        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(ToolRegistry::with_builtins()),
            filler_cache: Arc::new(FillerAudioCache::from_i16_clips(vec![filler_clip])),
            filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            confirmation_timeout: Duration::from_secs(30),
            ..P1aToolRuntimeHandle::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "IIIIIIIIIIIIIIIIIIIIII==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let in_pcm = pcm_f32_to_le_i16_bytes(&vec![0.05_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        ws.send_binary(&in_pcm).await;

        // 1. Trigger telemetry (silent, LISTENING).
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                state,
                event,
                audio_samples,
                ..
            } => {
                assert_eq!(state, "LISTENING");
                assert_eq!(event.as_deref(), Some("TOOL_CALL_TRIGGERED"));
                assert_eq!(audio_samples, 0);
            }
            other => panic!("expected trigger Telemetry, got {other:?}"),
        }

        // 2. Running -> Completed (zero filler binary frames in between!).
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                tool_name,
                status,
                ..
            } => {
                assert_eq!(call_id, "tc-fast-1");
                assert_eq!(tool_name, "get_current_time");
                assert_eq!(status, AsyncTaskStatus::Running);
            }
            other => panic!("expected Running ToolCallEvent, got {other:?}"),
        }

        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                tool_name,
                status,
                summary,
                elapsed_ms,
                ..
            } => {
                assert_eq!(call_id, "tc-fast-1");
                assert_eq!(tool_name, "get_current_time");
                assert_eq!(status, AsyncTaskStatus::Completed);
                assert!(elapsed_ms.unwrap_or(999) < 250);
                let s = summary.expect("summary");
                assert!(
                    s.contains("星期") && s.contains("time") && !s.contains("UTC"),
                    "unexpected time summary: {s}"
                );
            }
            other => panic!("expected Completed ToolCallEvent without filler, got {other:?}"),
        }

        // 3. Second-round spoken telemetry + spoken 24 kHz audio (NOT filler).
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                state, text_delta, ..
            } => {
                assert_eq!(state, "SPEAKING");
                assert!(text_delta.contains("结果是："));
            }
            other => panic!("expected second-round Telemetry, got {other:?}"),
        }
        match ws.recv_raw().await {
            Some(WsMessage::Binary(raw)) => {
                // Default spoken audio is 480 samples (960 bytes), NOT 3840-sample filler (7680 bytes).
                assert_eq!(raw.len(), 480 * 2);
            }
            other => panic!("expected second-round binary audio, got {other:?}"),
        }

        assert!(port.text_history().validate_g1_integrity());
        assert!(port.text_history().has_tool_call("tc-fast-1"));

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_slow_400ms_tool_emits_250ms_precached_filler_pcm_then_speaks_result() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let xml = "<tool_call>\n<function=slow_weather>\n<parameter=city>\n上海\n</parameter>\n</function>\n</tool_call>";
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            0,
            "tc-slow-1",
            1,
            "上海天气怎么样",
            "slow_weather",
            xml,
        )));

        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "slow_weather".into(),
                description: "模拟 400ms 慢前台工具".into(),
                parameters_schema: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            },
            |args| async move {
                tokio::time::sleep(Duration::from_millis(400)).await;
                let city = args.get("city").cloned().unwrap_or_default();
                Ok(format!("{city}晴，12-20°C，湿度85%"))
            },
        )));

        let filler_marker: i16 = 7_777;
        let filler_clip = vec![filler_marker; 640];
        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(registry),
            filler_cache: Arc::new(FillerAudioCache::from_i16_clips(vec![filler_clip])),
            filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            confirmation_timeout: Duration::from_secs(30),
            ..P1aToolRuntimeHandle::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "JJJJJJJJJJJJJJJJJJJJJJ==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let t0 = Instant::now();
        let in_pcm = pcm_f32_to_le_i16_bytes(&vec![0.05_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        ws.send_binary(&in_pcm).await;

        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::ToolCallEvent {
                status: AsyncTaskStatus::Running,
                ..
            }
        ));

        // After 250 ms grace timer, pre-cached filler PCM arrives BEFORE Completed!
        match ws.recv_raw().await {
            Some(WsMessage::Binary(raw_filler)) => {
                let elapsed = t0.elapsed();
                assert!(
                    elapsed >= Duration::from_millis(200),
                    "filler arrived too early: {elapsed:?}"
                );
                assert_eq!(raw_filler.len(), 640 * 2);
                let first_sample = i16::from_le_bytes([raw_filler[0], raw_filler[1]]);
                assert_eq!(first_sample, filler_marker);
            }
            other => panic!("expected pre-cached filler binary PCM at 250ms, got {other:?}"),
        }

        // Then at ~400 ms, Completed + second-round spoken Telemetry & Binary PCM arrive.
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                status,
                summary,
                ..
            } => {
                assert_eq!(call_id, "tc-slow-1");
                assert_eq!(status, AsyncTaskStatus::Completed);
                assert_eq!(summary.as_deref(), Some("上海晴，12-20°C，湿度85%"));
            }
            other => panic!("expected Completed after filler, got {other:?}"),
        }
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { state, .. } if state == "SPEAKING"
        ));
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_barge_in_cancels_in_flight_slow_tool_and_records_g1_cancelled_response()
    {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let xml = "<tool_call>\n<function=slow_lookup>\n</function>\n</tool_call>";
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            0,
            "tc-barge-1",
            1,
            "帮我查一下航班",
            "slow_lookup",
            xml,
        )));
        // Second chunk: user hard-barges in!
        port.push_chunk_outcome(Ok(LiveP1aChunkOutput {
            chunk_index: 1,
            turn_id: 2,
            state: P1aLiveState::BargeIn,
            event: Some("YIELD_BARGE_IN".into()),
            flush_playback: true,
            text_delta: String::new(),
            audio_pcm_24k: None,
            p_spk: 0.0,
            p_bc: 0.0,
            p_barge: 0.95,
            rms_db: -18.0,
            snr_db: 18.0,
            is_speech: true,
            latency_ms: 5.0,
            gate_ms: 0.1,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 0,
            turn_audio_ms: 0,
            echo_corr: 0.0,
            echo_resid_rms_db: -18.0,
            echo_suppressed: false,
            needs_post_turn_asr: false,
            has_pending_idle_asr: false,
            ready_for_idle_asr: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: true,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
        }));

        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "slow_lookup".into(),
                description: "模拟 400ms 可打断工具".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            },
            |_| async move {
                tokio::time::sleep(Duration::from_millis(400)).await;
                Ok("late-result-that-must-be-dropped".to_string())
            },
        )));

        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(registry),
            filler_cache: Arc::new(FillerAudioCache::from_i16_clips(vec![vec![999i16; 320]])),
            filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            confirmation_timeout: Duration::from_secs(30),
            ..P1aToolRuntimeHandle::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "KKKKKKKKKKKKKKKKKKKKKK==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let in_pcm = pcm_f32_to_le_i16_bytes(&vec![0.05_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        ws.send_binary(&in_pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::Running,
                ..
            } if call_id == "tc-barge-1"
        ));

        // Hard barge-in after 50 ms (before filler & before slow tool completes).
        tokio::time::sleep(Duration::from_millis(50)).await;
        ws.send_binary(&in_pcm).await;

        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry {
                event: Some(ref e),
                flush_playback: true,
                ..
            } if e == "YIELD_BARGE_IN"
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::Cancelled,
                ..
            } if call_id == "tc-barge-1"
        ));

        // Wait past 450 ms and verify NO late Completed/filler/audio arrives.
        let late = tokio::time::timeout(
            Duration::from_millis(450),
            read_ws_message_async(&mut ws.reader),
        )
        .await;
        assert!(
            late.is_err(),
            "stale tool emitted unexpected message after barge-in: {late:?}"
        );

        // Verify G1 cancelled <tool_response> was written into LiveTextHistory and no result injected.
        assert!(port.injected_tool_responses().is_empty());
        let hist = port.text_history();
        assert!(hist.validate_g1_integrity());
        assert!(hist.has_tool_call("tc-barge-1"));
        assert!(hist.entries().iter().any(|e| matches!(
            e,
            crate::live_mic::LiveHistoryEntry::ToolInteraction {
                call_id,
                tool_response_text,
                ..
            } if call_id == "tc-barge-1" && tool_response_text == CANCELLED_BARGE_IN_TOOL_RESPONSE
        )));

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_side_effect_gate_blocks_mutating_tool_handles_reject_approve_and_anti_replay()
     {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let xml = "<tool_call>\n<function=delete_note>\n<parameter=id>\n42\n</parameter>\n</function>\n</tool_call>";
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            0,
            "tc-mut-1",
            1,
            "帮我删掉笔记42",
            "delete_note",
            xml,
        )));
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            1,
            "tc-mut-2",
            2,
            "再删一次笔记42",
            "delete_note",
            xml,
        )));

        let exec_count = Arc::new(AtomicUsize::new(0));
        let exec_count_tool = Arc::clone(&exec_count);
        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::SyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "delete_note".into(),
                description: "删除一条笔记（有副作用）".into(),
                parameters_schema: json!({"type": "object", "properties": {"id": {"type": "string"}}}),
                side_effect: ToolSideEffect::Mutating,
                mode: ToolExecMode::Foreground,
            },
            move |args| {
                exec_count_tool.fetch_add(1, Ordering::AcqRel);
                let id = args.get("id").cloned().unwrap_or_default();
                Ok(format!("已删除笔记{id}"))
            },
        )));

        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(registry),
            filler_cache: Arc::new(FillerAudioCache::default()),
            filler_grace_ms: FOREGROUND_TOOL_FILLER_GRACE_MS,
            confirmation_timeout: Duration::from_secs(30),
            ..P1aToolRuntimeHandle::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "LLLLLLLLLLLLLLLLLLLLLL==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let in_pcm = pcm_f32_to_le_i16_bytes(&vec![0.05_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);

        // 1. First trigger -> AwaitingConfirmation -> Reject -> Cancelled + G1 rejected response.
        ws.send_binary(&in_pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                side_effect,
                status,
                awaiting_confirmation,
                ..
            } => {
                assert_eq!(call_id, "tc-mut-1");
                assert_eq!(side_effect, ToolSideEffect::Mutating);
                assert_eq!(status, AsyncTaskStatus::AwaitingConfirmation);
                assert!(awaiting_confirmation);
            }
            other => panic!("expected AwaitingConfirmation, got {other:?}"),
        }
        assert_eq!(exec_count.load(Ordering::Acquire), 0);

        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: "tc-mut-1".into(),
            approved: false,
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                status,
                awaiting_confirmation,
                ..
            } => {
                assert_eq!(call_id, "tc-mut-1");
                assert_eq!(status, AsyncTaskStatus::Cancelled);
                assert!(!awaiting_confirmation);
            }
            other => panic!("expected Cancelled on reject, got {other:?}"),
        }
        assert_eq!(exec_count.load(Ordering::Acquire), 0);
        assert!(port.text_history().entries().iter().any(|e| matches!(
            e,
            crate::live_mic::LiveHistoryEntry::ToolInteraction {
                call_id,
                tool_response_text,
                ..
            } if call_id == "tc-mut-1"
                && tool_response_text == crate::tool_runtime::CANCELLED_REJECTED_TOOL_RESPONSE
        )));

        // 2. Second trigger -> AwaitingConfirmation -> Approve -> Running -> Completed -> Spoken.
        ws.send_binary(&in_pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::AwaitingConfirmation,
                awaiting_confirmation: true,
                ..
            } if call_id == "tc-mut-2"
        ));

        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: "tc-mut-2".into(),
            approved: true,
        })
        .await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::Running,
                ..
            } if call_id == "tc-mut-2"
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                status,
                summary,
                ..
            } => {
                assert_eq!(call_id, "tc-mut-2");
                assert_eq!(status, AsyncTaskStatus::Completed);
                assert_eq!(summary.as_deref(), Some("已删除笔记42"));
            }
            other => panic!("expected Completed after approval, got {other:?}"),
        }
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { state, .. } if state == "SPEAKING"
        ));
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));
        assert_eq!(exec_count.load(Ordering::Acquire), 1);

        // 3. Replay attack on same call_id -> rejected without re-executing!
        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: "tc-mut-2".into(),
            approved: true,
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::Error { message } => {
                assert!(
                    message.contains("already consumed"),
                    "unexpected error: {message}"
                );
            }
            other => panic!("expected anti-replay Error, got {other:?}"),
        }
        assert_eq!(exec_count.load(Ordering::Acquire), 1);
        assert!(port.text_history().validate_g1_integrity());

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_delegate_background_survives_chat_and_barge_in_then_announces_on_mic_idle()
     {
        // Local OpenAI-compatible mock Capability provider on 127.0.0.1:0.
        let llm_listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let llm_addr = llm_listener.local_addr().unwrap();
        let llm_requests: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let llm_req_clone = Arc::clone(&llm_requests);
        let llm_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = llm_listener.accept().await else {
                    break;
                };
                let captured = Arc::clone(&llm_req_clone);
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = TokioBufReader::new(read_half);
                    let Ok(Some(head)) = read_http_head_async(&mut reader, 16 * 1024).await else {
                        return;
                    };
                    let len: usize = head
                        .headers
                        .get("content-length")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    let mut body = vec![0u8; len];
                    if len > 0 && reader.read_exact(&mut body).await.is_err() {
                        return;
                    }
                    if let Ok(req) = serde_json::from_slice::<Value>(&body)
                        && let Ok(mut g) = captured.lock()
                    {
                        g.push(req);
                    }
                    // Delay long enough to overlap with ordinary chat + hard barge-in.
                    tokio::time::sleep(Duration::from_millis(260)).await;
                    let resp = json!({
                        "choices": [{
                            "message": { "role": "assistant", "content": "后台研究完成：推荐采用双生命周期异步架构。" }
                        }]
                    });
                    let _ = write_json_response_async(&mut write_half, 200, "OK", &resp).await;
                });
            }
        });

        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        // Seed 6 QA history turns so we verify only last 5 turns are sent (zero audio).
        for i in 1..=6 {
            port.seed_qa_history(&format!("历史问{i}"), &format!("历史答{i}"));
        }

        // Chunk 0: trigger delegate_background.
        let xml = "<tool_call>\n<function=delegate_background>\n<parameter=goal>\n调研异步双工架构\n</parameter>\n</function>\n</tool_call>";
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            0,
            "tc-bg-submit",
            1,
            "帮我后台调研一下",
            "delegate_background",
            xml,
        )));
        // Chunk 1: ordinary user speech while bg-1 is running (must NOT cancel bg-1!).
        port.push_chunk_outcome(Ok(LiveP1aChunkOutput {
            chunk_index: 1,
            turn_id: 2,
            state: P1aLiveState::Listening,
            event: None,
            flush_playback: false,
            text_delta: String::new(),
            audio_pcm_24k: None,
            p_spk: 0.1,
            p_bc: 0.0,
            p_barge: 0.0,
            rms_db: -20.0,
            snr_db: 16.0,
            is_speech: true,
            latency_ms: 2.0,
            gate_ms: 0.1,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 0,
            turn_audio_ms: 0,
            echo_corr: 0.0,
            echo_resid_rms_db: -20.0,
            echo_suppressed: false,
            needs_post_turn_asr: false,
            has_pending_idle_asr: false,
            ready_for_idle_asr: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
        }));
        // Chunk 2: hard barge-in bumping turn_epoch while bg-1 is STILL running (must NOT cancel bg-1!).
        port.push_chunk_outcome(Ok(LiveP1aChunkOutput {
            chunk_index: 2,
            turn_id: 3,
            state: P1aLiveState::BargeIn,
            event: Some("YIELD_BARGE_IN".into()),
            flush_playback: true,
            text_delta: String::new(),
            audio_pcm_24k: None,
            p_spk: 0.0,
            p_bc: 0.0,
            p_barge: 0.97,
            rms_db: -18.0,
            snr_db: 18.0,
            is_speech: true,
            latency_ms: 2.0,
            gate_ms: 0.1,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 0,
            turn_audio_ms: 0,
            echo_corr: 0.0,
            echo_resid_rms_db: -18.0,
            echo_suppressed: false,
            needs_post_turn_asr: false,
            has_pending_idle_asr: false,
            ready_for_idle_asr: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: true,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
        }));
        // Chunk 3: user goes silent (Listening, is_speech=false), then STOPS sending PCM (mic paused!).
        port.push_chunk_outcome(Ok(LiveP1aChunkOutput {
            chunk_index: 3,
            turn_id: 3,
            state: P1aLiveState::Listening,
            event: None,
            flush_playback: false,
            text_delta: String::new(),
            audio_pcm_24k: None,
            p_spk: 0.0,
            p_bc: 0.0,
            p_barge: 0.0,
            rms_db: -70.0,
            snr_db: 0.0,
            is_speech: false,
            latency_ms: 1.5,
            gate_ms: 0.1,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 0,
            turn_audio_ms: 0,
            echo_corr: 0.0,
            echo_resid_rms_db: -70.0,
            echo_suppressed: false,
            needs_post_turn_asr: false,
            has_pending_idle_asr: false,
            ready_for_idle_asr: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
        }));

        let bg_hub = Arc::new(BackgroundTaskHub::new(BackendDelegationConfig {
            base_url: format!("http://{llm_addr}/v1"),
            model: "group/never-stuck".into(),
            api_key: None,
            timeout: Duration::from_secs(5),
            max_concurrent: 2,
        }));
        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(ToolRegistry::with_builtins()),
            background_hub: Arc::clone(&bg_hub),
            announcement_idle_ms: PROACTIVE_ANNOUNCEMENT_IDLE_MS,
            ..P1aToolRuntimeHandle::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "MMMMMMMMMMMMMMMMMMMMMM==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));
        // Re-seed history after initial WS connect reset!
        for i in 1..=6 {
            port.seed_qa_history(&format!("历史问{i}"), &format!("历史答{i}"));
        }

        let pcm = pcm_f32_to_le_i16_bytes(&vec![0.02_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        ws.send_binary(&pcm).await;

        // Expect: trigger Telemetry, BackgroundTaskEvent(Running), ToolCallEvent(Completed, Background),
        // immediate 1-sentence spoken confirmation Telemetry + Binary PCM.
        let mut saw_bg_running = false;
        let mut saw_tool_bg_done = false;
        let mut saw_immediate_speak = false;
        for _ in 0..8 {
            match ws.recv_raw().await {
                Some(WsMessage::Text(txt)) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    match msg {
                        P1aServerMessage::BackgroundTaskEvent {
                            task_id,
                            status: AsyncTaskStatus::Running,
                            ..
                        } if task_id == "bg-1" => saw_bg_running = true,
                        P1aServerMessage::ToolCallEvent {
                            mode: ToolExecMode::Background,
                            task_id: Some(ref tid),
                            status: AsyncTaskStatus::Completed,
                            ..
                        } if tid == "bg-1" => saw_tool_bg_done = true,
                        P1aServerMessage::Telemetry {
                            state, text_delta, ..
                        } if state == "SPEAKING" && text_delta.contains("bg-1") => {
                            saw_immediate_speak = true;
                        }
                        _ => {}
                    }
                }
                Some(WsMessage::Binary(_)) if saw_immediate_speak => break,
                _ => {}
            }
        }
        assert!(saw_bg_running);
        assert!(saw_tool_bg_done);
        assert!(saw_immediate_speak);

        // Send chunk 1 (user talking) + chunk 2 (YIELD_BARGE_IN) while bg-1 is in-flight!
        ws.send_binary(&pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry {
                is_speech: true,
                ..
            }
        ));
        ws.send_binary(&pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry {
                flush_playback: true,
                ..
            }
        ));
        assert_eq!(
            bg_hub.running_count(),
            1,
            "bg-1 MUST survive ordinary chat and turn_epoch barge-in!"
        );

        // Wait for bg-1 to complete while user is STILL active (last chunk had is_speech=true).
        // Server immediately pushes BackgroundTaskEvent(Completed, queued_for_announcement=true)
        // WITHOUT interrupting the user!
        match ws.recv_server_msg().await {
            P1aServerMessage::BackgroundTaskEvent {
                task_id,
                status,
                summary,
                queued_for_announcement,
                ..
            } => {
                assert_eq!(task_id, "bg-1");
                assert_eq!(status, AsyncTaskStatus::Completed);
                assert!(queued_for_announcement);
                assert!(summary.unwrap().contains("双生命周期异步架构"));
            }
            other => panic!("expected Completed BackgroundTaskEvent, got {other:?}"),
        }
        // Confirm no proactive speech interrupts while user was talking.
        let premature = tokio::time::timeout(
            Duration::from_millis(250),
            read_ws_message_async(&mut ws.reader),
        )
        .await;
        assert!(
            premature.is_err(),
            "must NOT proactively speak while user is active"
        );

        // Now send chunk 3 (Listening, silent) and STOP sending PCM (mic paused!).
        let t_idle0 = Instant::now();
        ws.send_binary(&pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry {
                state,
                is_speech: false,
                ..
            } if state == "LISTENING"
        ));

        // With ZERO further PCM frames sent, once >= 1.0 s idle elapses, tokio::select! idle timer
        // MUST proactively speak the queued announcement!
        let ann_msg = tokio::time::timeout(Duration::from_secs(3), ws.recv_server_msg())
            .await
            .expect("proactive announcement should fire after >= 1.0s mic pause");
        let idle_elapsed = t_idle0.elapsed();
        assert!(
            idle_elapsed >= Duration::from_millis(900),
            "proactive announcement fired too early: {idle_elapsed:?}"
        );
        match ann_msg {
            P1aServerMessage::Telemetry {
                state,
                event,
                text_delta,
                ..
            } => {
                assert_eq!(state, "SPEAKING");
                assert_eq!(event.as_deref(), Some("BACKGROUND_ANNOUNCEMENT_ONSET"));
                assert!(text_delta.contains("bg-1"));
                assert!(text_delta.contains("双生命周期异步架构"));
            }
            other => panic!("expected proactive announcement Telemetry, got {other:?}"),
        }
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));

        // Verify Capability provider received ONLY last 5 turns (历史问2..=历史问6) and zero audio.
        {
            let guard = llm_requests.lock().unwrap();
            assert_eq!(guard.len(), 1);
            let wire = serde_json::to_string(&guard[0]).unwrap();
            assert!(!wire.contains("历史问1"));
            assert!(wire.contains("历史问2"));
            assert!(wire.contains("历史问6"));
            assert!(!wire.contains("audio"));
        }

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
        llm_task.abort();
    }

    #[tokio::test]
    async fn async_loopback_background_task_dual_cancel_via_voice_tool_and_ui_control() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "mcp_slow_job".into(),
                description: "Slow background MCP tool".into(),
                parameters_schema: json!({"type": "object", "properties": {"id": {"type": "string"}}}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Background,
            },
            |_args| async move {
                tokio::time::sleep(Duration::from_secs(10)).await;
                Ok("never finishes".to_string())
            },
        )));

        let bg_hub = Arc::new(BackgroundTaskHub::new(BackendDelegationConfig {
            timeout: Duration::from_secs(30),
            max_concurrent: 2,
            ..BackendDelegationConfig::default()
        }));

        // Chunk 0: submit bg-1 via mcp_slow_job.
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            0,
            "tc-bg-1",
            1,
            "启动任务1",
            "mcp_slow_job",
            "<tool_call>\n<function=mcp_slow_job>\n<parameter=id>\n1\n</parameter>\n</function>\n</tool_call>",
        )));
        // Chunk 1: submit bg-2 via mcp_slow_job.
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            1,
            "tc-bg-2",
            2,
            "启动任务2",
            "mcp_slow_job",
            "<tool_call>\n<function=mcp_slow_job>\n<parameter=id>\n2\n</parameter>\n</function>\n</tool_call>",
        )));
        // Chunk 2: submit 3rd task -> blocked by concurrency cap = 2!
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            2,
            "tc-bg-3",
            3,
            "启动任务3",
            "mcp_slow_job",
            "<tool_call>\n<function=mcp_slow_job>\n<parameter=id>\n3\n</parameter>\n</function>\n</tool_call>",
        )));
        // Chunk 3: voice cancel_background_task without task_id -> cancels most recent (bg-2)!
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            3,
            "tc-cancel-voice",
            4,
            "取消刚才那个后台任务",
            "cancel_background_task",
            "<tool_call>\n<function=cancel_background_task>\n</function>\n</tool_call>",
        )));

        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(registry),
            background_hub: Arc::clone(&bg_hub),
            mcp_server_count: 1,
            ..P1aToolRuntimeHandle::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "NNNNNNNNNNNNNNNNNNNNNN==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));
        let pcm = pcm_f32_to_le_i16_bytes(&vec![0.02_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);

        // Submit bg-1 and bg-2.
        for expected_tid in ["bg-1", "bg-2"] {
            ws.send_binary(&pcm).await;
            let mut saw_tid = false;
            for _ in 0..8 {
                match ws.recv_raw().await {
                    Some(WsMessage::Text(txt)) => {
                        if let Ok(P1aServerMessage::BackgroundTaskEvent {
                            task_id,
                            status: AsyncTaskStatus::Running,
                            ..
                        }) = serde_json::from_str::<P1aServerMessage>(&txt)
                            && task_id == expected_tid
                        {
                            saw_tid = true;
                        }
                    }
                    Some(WsMessage::Binary(_)) if saw_tid => break,
                    _ => {}
                }
            }
            assert!(saw_tid, "expected {expected_tid} Running");
        }
        assert_eq!(bg_hub.running_count(), 2);

        // Verify /api/health reports mcp_server_count=1 and background_tasks_running=2!
        {
            let mut http = TokioTcpStream::connect(server.addr).await.unwrap();
            http.write_all(
                b"GET /api/health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
            let mut raw = String::new();
            http.read_to_string(&mut raw).await.unwrap();
            let (_, health_body) = raw.split_once("\r\n\r\n").expect("HTTP response body");
            let health: P1aHealthResponse = serde_json::from_str(health_body).unwrap();
            assert_eq!(health.mcp_server_count, 1);
            assert_eq!(health.background_tasks_running, 2);
        }

        // 3rd background submission hits concurrency cap = 2 without starting a 3rd task.
        ws.send_binary(&pcm).await;
        let mut saw_cap_error = false;
        for _ in 0..8 {
            match ws.recv_raw().await {
                Some(WsMessage::Text(txt)) => {
                    if let Ok(P1aServerMessage::ToolCallEvent {
                        status: AsyncTaskStatus::Failed,
                        error: Some(err),
                        ..
                    }) = serde_json::from_str::<P1aServerMessage>(&txt)
                        && err.contains("2 个后台任务")
                    {
                        saw_cap_error = true;
                    }
                }
                Some(WsMessage::Binary(_)) if saw_cap_error => break,
                _ => {}
            }
        }
        assert!(
            saw_cap_error,
            "3rd background task must be rejected by cap=2"
        );
        assert_eq!(bg_hub.running_count(), 2);

        // 1. Voice cancel_background_task (no task_id -> cancels most recent bg-2).
        ws.send_binary(&pcm).await;
        let mut saw_voice_cancel = false;
        for _ in 0..8 {
            match ws.recv_raw().await {
                Some(WsMessage::Text(txt)) => {
                    if let Ok(P1aServerMessage::BackgroundTaskEvent {
                        task_id,
                        status: AsyncTaskStatus::Cancelled,
                        ..
                    }) = serde_json::from_str::<P1aServerMessage>(&txt)
                        && task_id == "bg-2"
                    {
                        saw_voice_cancel = true;
                    }
                }
                Some(WsMessage::Binary(_)) if saw_voice_cancel => break,
                _ => {}
            }
        }
        assert!(saw_voice_cancel, "voice cancel must abort bg-2");
        assert_eq!(bg_hub.running_count(), 1);

        // 2. UI CancelTask control cancels remaining bg-1 through the exact same hub entry point.
        ws.send_control(&P1aClientControl::CancelTask {
            task_id: "bg-1".into(),
        })
        .await;
        match ws.recv_server_msg().await {
            P1aServerMessage::BackgroundTaskEvent {
                task_id, status, ..
            } => {
                assert_eq!(task_id, "bg-1");
                assert_eq!(status, AsyncTaskStatus::Cancelled);
            }
            other => panic!("expected UI cancel BackgroundTaskEvent for bg-1, got {other:?}"),
        }
        assert_eq!(bg_hub.running_count(), 0);

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn async_loopback_mutating_background_mcp_tool_requires_side_effect_gate_approval() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let mut registry = ToolRegistry::with_builtins();
        let ran = Arc::new(AtomicUsize::new(0));
        let ran_clone = Arc::clone(&ran);
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "mcp_deploy_staging".into(),
                description: "Mutating background MCP tool".into(),
                parameters_schema: json!({"type": "object", "properties": {"env": {"type": "string"}}}),
                side_effect: ToolSideEffect::Mutating,
                mode: ToolExecMode::Background,
            },
            move |args| {
                let ran_inner = Arc::clone(&ran_clone);
                async move {
                    ran_inner.fetch_add(1, Ordering::AcqRel);
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    Ok(format!("部署完成：{}", args.get("env").cloned().unwrap_or_default()))
                }
            },
        )));

        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            0,
            "tc-mut-bg",
            1,
            "帮我部署到预发环境",
            "mcp_deploy_staging",
            "<tool_call>\n<function=mcp_deploy_staging>\n<parameter=env>\nstaging\n</parameter>\n</function>\n</tool_call>",
        )));

        let bg_hub = Arc::new(BackgroundTaskHub::default());
        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(registry),
            background_hub: Arc::clone(&bg_hub),
            ..P1aToolRuntimeHandle::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "OOOOOOOOOOOOOOOOOOOOOO==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let pcm = pcm_f32_to_le_i16_bytes(&vec![0.02_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        ws.send_binary(&pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::ToolCallEvent {
                call_id,
                mode,
                side_effect,
                status,
                awaiting_confirmation,
                ..
            } => {
                assert_eq!(call_id, "tc-mut-bg");
                assert_eq!(mode, ToolExecMode::Background);
                assert_eq!(side_effect, ToolSideEffect::Mutating);
                assert_eq!(status, AsyncTaskStatus::AwaitingConfirmation);
                assert!(awaiting_confirmation);
            }
            other => panic!("expected AwaitingConfirmation, got {other:?}"),
        }
        assert_eq!(ran.load(Ordering::Acquire), 0);
        assert_eq!(bg_hub.running_count(), 0);

        // Approve once -> submits to BackgroundTaskHub and completes with queued announcement.
        ws.send_control(&P1aClientControl::ConfirmTool {
            call_id: "tc-mut-bg".into(),
            approved: true,
        })
        .await;

        let mut saw_bg_completed = false;
        for _ in 0..10 {
            if let Some(WsMessage::Text(txt)) = ws.recv_raw().await
                && let Ok(P1aServerMessage::BackgroundTaskEvent {
                    task_id,
                    tool_name: Some(name),
                    status: AsyncTaskStatus::Completed,
                    summary: Some(sum),
                    queued_for_announcement: true,
                    ..
                }) = serde_json::from_str::<P1aServerMessage>(&txt)
            {
                assert_eq!(task_id, "bg-1");
                assert_eq!(name, "mcp_deploy_staging");
                assert_eq!(sum, "部署完成：staging");
                saw_bg_completed = true;
                break;
            }
        }
        assert!(saw_bg_completed);
        assert_eq!(ran.load(Ordering::Acquire), 1);

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn ws_reconnect_and_supersede_cleanly_reset_session_and_background_hub() {
        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(crate::tool_runtime::AsyncToolExecutor::new(
            crate::tool_runtime::ToolSpec {
                name: "mcp_long_job".into(),
                description: "slow background job".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Background,
            },
            |_args| async move {
                tokio::time::sleep(Duration::from_secs(30)).await;
                Ok("never finishes".to_string())
            },
        )));

        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        // ws#1 chunk 0 triggers a long-running background task (bg-1).
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            0,
            "tc-ws1-bg",
            1,
            "帮我放后台慢慢查",
            "mcp_long_job",
            "<tool_call>\n<function=mcp_long_job>\n</function>\n</tool_call>",
        )));
        // ws#2 chunk 0 triggers another background task; its id must restart at bg-1 and survive
        // ws#1's late disconnect cleanup.
        port.push_chunk_outcome(Ok(make_tool_trigger_chunk(
            0,
            "tc-ws2-bg",
            1,
            "新会话后台任务",
            "mcp_long_job",
            "<tool_call>\n<function=mcp_long_job>\n</function>\n</tool_call>",
        )));

        let bg_hub = Arc::new(BackgroundTaskHub::default());
        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(registry),
            background_hub: Arc::clone(&bg_hub),
            ..P1aToolRuntimeHandle::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
        )
        .await;

        let mut ws1 = AsyncTestWsClient::connect(server.addr, "PPPPPPPPPPPPPPPPPPPPPP==").await;
        assert!(matches!(
            ws1.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 1,
                ..
            }
        ));
        let pcm = pcm_f32_to_le_i16_bytes(&vec![0.02_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        ws1.send_binary(&pcm).await;
        assert!(matches!(
            ws1.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        let mut ws1_started_bg1 = false;
        for _ in 0..8 {
            if let Some(WsMessage::Text(txt)) = ws1.recv_raw().await
                && let Ok(P1aServerMessage::BackgroundTaskEvent {
                    task_id,
                    status: AsyncTaskStatus::Running,
                    ..
                }) = serde_json::from_str::<P1aServerMessage>(&txt)
            {
                assert_eq!(task_id, "bg-1");
                ws1_started_bg1 = true;
                break;
            }
        }
        assert!(ws1_started_bg1);
        assert_eq!(bg_hub.running_count(), 1);

        // Supersede ws#1 with ws#2 without closing ws#1 first: ws#2 must cancel ws#1's bg-1,
        // reset the session, and reset task numbering back to bg-1.
        let mut ws2 = AsyncTestWsClient::connect(server.addr, "QQQQQQQQQQQQQQQQQQQQQQ==").await;
        assert!(matches!(
            ws2.recv_server_msg().await,
            P1aServerMessage::Ready {
                session_epoch: 2,
                ..
            }
        ));
        assert_eq!(port.reset_calls().len(), 2);
        assert_eq!(bg_hub.running_count(), 0);
        assert_eq!(bg_hub.pending_announcement_count(), 0);

        // Start a fresh background task on ws#2; ws#1's superseded teardown must NOT cancel it.
        ws2.send_binary(&pcm).await;
        assert!(matches!(
            ws2.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        let mut ws2_started_bg1 = false;
        for _ in 0..8 {
            if let Some(WsMessage::Text(txt)) = ws2.recv_raw().await
                && let Ok(P1aServerMessage::BackgroundTaskEvent {
                    task_id,
                    status: AsyncTaskStatus::Running,
                    ..
                }) = serde_json::from_str::<P1aServerMessage>(&txt)
            {
                assert_eq!(task_id, "bg-1", "task_id must restart at bg-1 after reset");
                ws2_started_bg1 = true;
                break;
            }
        }
        assert!(ws2_started_bg1);
        // Drain ws#1 superseded notice and confirm ws#2's task stays alive.
        let _ = ws1.recv_raw().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(bg_hub.running_count(), 1);

        // Clean client_close on ws#2 must cancel its own background task.
        ws2.send_close().await;
        let mut saw_close = false;
        for _ in 0..8 {
            if ws2.recv_raw().await == Some(WsMessage::Close) {
                saw_close = true;
                break;
            }
        }
        assert!(saw_close, "expected WS Close frame on ws2");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(bg_hub.running_count(), 0);
        server.stop().await;
    }

    #[tokio::test]
    async fn misfired_builtin_get_current_time_on_context_question_is_suppressed_with_zero_tool_events()
     {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let mut trig = make_tool_trigger_chunk(
            0,
            "tc-misfire-1",
            1,
            "",
            "get_current_time",
            "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>",
        );
        trig.needs_post_turn_asr = true;
        port.push_chunk_outcome(Ok(trig));
        port.push_asr_outcome(Ok(Some(LiveUserTranscript {
            turn_id: 1,
            text: "你现在的上下文有多长怎么感觉你的上下文不是很长的样子".into(),
            asr_ms: 22.0,
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 0.0,
            prefill_ms: 6.0,
            decode_ms: 16.0,
            decode_steps: 24,
            audio_ms: 2400,
            kv_compacted: false,
            kv_compaction: None,
        })));

        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            P1aToolRuntimeHandle::default(),
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "RRRRRRRRRRRRRRRRRRRRRR==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let pcm = pcm_f32_to_le_i16_bytes(&vec![0.02_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        ws.send_binary(&pcm).await;
        // 1. Trigger telemetry
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        // 2. Post-turn ASR
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::UserTranscript { .. }
        ));
        // 3. Immediate direct spoken reply (NO ToolCallEvent at all!)
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                state, text_delta, ..
            } => {
                assert_eq!(state, "SPEAKING");
                assert!(text_delta.contains("直接回答：你现在的上下文有多长"));
            }
            other => {
                panic!("expected direct spoken Telemetry without ToolCallEvent, got {other:?}")
            }
        }
        assert!(matches!(ws.recv_raw().await, Some(WsMessage::Binary(_))));
        assert!(port.injected_tool_responses().is_empty());
        assert_eq!(port.suppressed_tool_direct_speaks().len(), 1);

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn wave3_ws_non_tool_turn_never_blocks_mic_and_logs_skipped_and_320ms_idle_asr_breakdown()
    {
        let log_path = std::env::temp_dir().join(format!(
            "lfm3-duplex-wave3-asr-{}-{}.jsonl",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        // Chunk 0: Turn 1 EOS -> non-blocking (needs_post_turn_asr=false, has_pending_idle_asr=true).
        port.push_chunk_outcome(Ok(LiveP1aChunkOutput {
            chunk_index: 0,
            turn_id: 1,
            state: P1aLiveState::Speaking,
            event: Some("UTTERANCE_EOS".into()),
            flush_playback: false,
            text_delta: "第一轮回复".into(),
            audio_pcm_24k: None,
            p_spk: 0.9,
            p_bc: 0.0,
            p_barge: 0.0,
            rms_db: -25.0,
            snr_db: 12.0,
            is_speech: false,
            latency_ms: 8.0,
            gate_ms: 0.2,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 1,
            turn_audio_ms: 160,
            echo_corr: 0.0,
            echo_resid_rms_db: -25.0,
            echo_suppressed: false,
            needs_post_turn_asr: false,
            has_pending_idle_asr: true,
            ready_for_idle_asr: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: true,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
        }));
        // Chunk 1: Fast back-to-back Turn 2 EOS overwrites Turn 1 -> emits skipped turn 1 immediately.
        port.push_chunk_outcome(Ok(LiveP1aChunkOutput {
            chunk_index: 1,
            turn_id: 2,
            state: P1aLiveState::Speaking,
            event: Some("UTTERANCE_EOS".into()),
            flush_playback: false,
            text_delta: "第二轮回复".into(),
            audio_pcm_24k: None,
            p_spk: 0.9,
            p_bc: 0.0,
            p_barge: 0.0,
            rms_db: -24.0,
            snr_db: 14.0,
            is_speech: false,
            latency_ms: 9.0,
            gate_ms: 0.2,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 1,
            turn_audio_ms: 160,
            echo_corr: 0.0,
            echo_resid_rms_db: -24.0,
            echo_suppressed: false,
            needs_post_turn_asr: false,
            has_pending_idle_asr: true,
            ready_for_idle_asr: false,
            skipped_user_transcripts: vec![LiveUserTranscript::skipped(1, false)],
            kv_compacted: true,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
        }));
        // Chunk 2: 2nd silent listening chunk -> ready_for_idle_asr = true!
        port.push_chunk_outcome(Ok(LiveP1aChunkOutput {
            chunk_index: 2,
            turn_id: 2,
            state: P1aLiveState::Listening,
            event: None,
            flush_playback: false,
            text_delta: String::new(),
            audio_pcm_24k: None,
            p_spk: 0.02,
            p_bc: 0.01,
            p_barge: 0.0,
            rms_db: -60.0,
            snr_db: 0.0,
            is_speech: false,
            latency_ms: 4.0,
            gate_ms: 0.1,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 0,
            turn_audio_ms: 0,
            echo_corr: 0.0,
            echo_resid_rms_db: -60.0,
            echo_suppressed: false,
            needs_post_turn_asr: false,
            has_pending_idle_asr: true,
            ready_for_idle_asr: true,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
        }));
        port.push_asr_outcome(Ok(Some(LiveUserTranscript {
            turn_id: 2,
            text: "你好啊".into(),
            asr_ms: 120.5,
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 0.0,
            prefill_ms: 28.4,
            decode_ms: 92.1,
            decode_steps: 4,
            audio_ms: 1120,
            kv_compacted: false,
            kv_compaction: None,
        })));

        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut meta = test_metadata();
        meta.tools_enabled = false;
        let log_for_server = log_path.clone();
        let port_for_server = Arc::clone(&port) as Arc<dyn P1aSessionPort>;
        let handle = tokio::spawn(async move {
            serve_p1a_async_with_tools(
                listener,
                meta,
                port_for_server,
                P1aToolRuntimeHandle::default(),
                Some(log_for_server),
                Some(shutdown_rx),
            )
            .await
            .unwrap();
        });

        let mut ws = AsyncTestWsClient::connect(addr, "WWWWWWWWWWWWWWWWWWWWWW==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let pcm = pcm_f32_to_le_i16_bytes(&vec![0.02_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        // Chunk 0 -> immediate telemetry, 0 synchronous ASR call!
        ws.send_binary(&pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { chunk_index: 0, .. }
        ));
        assert_eq!(port.asr_call_count(), 0);

        // Chunk 1 -> Turn 2 telemetry + skipped UserTranscript for Turn 1 (still 0 ASR calls!).
        ws.send_binary(&pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { chunk_index: 1, .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript {
                turn_id, skipped, ..
            } => {
                assert_eq!(turn_id, 1);
                assert!(skipped);
            }
            other => panic!("expected skipped UserTranscript for turn 1, got {other:?}"),
        }
        assert_eq!(port.asr_call_count(), 0);

        // Chunk 2 (ready_for_idle_asr = true) -> telemetry + idle ASR UserTranscript for Turn 2!
        ws.send_binary(&pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { chunk_index: 2, .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript {
                turn_id,
                text,
                skipped,
                ..
            } => {
                assert_eq!(turn_id, 2);
                assert_eq!(text, "你好啊");
                assert!(!skipped);
            }
            other => panic!("expected backfilled UserTranscript for turn 2, got {other:?}"),
        }
        assert_eq!(port.asr_call_count(), 1);

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        let _ = shutdown_tx.send(true);
        handle.await.unwrap();

        let log_text = std::fs::read_to_string(&log_path).unwrap();
        let _ = std::fs::remove_file(&log_path);
        let asr_lines: Vec<Value> = log_text
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v.get("event").and_then(Value::as_str) == Some("user_asr"))
            .collect();
        assert_eq!(asr_lines.len(), 2);
        assert_eq!(asr_lines[0]["data"]["turn_id"], 1);
        assert_eq!(asr_lines[0]["data"]["skipped"], true);
        let d = &asr_lines[1]["data"];
        assert_eq!(d["turn_id"], 2);
        assert_eq!(d["skipped"], false);
        assert_eq!(d["prepare_audio_ms"], 0.0);
        assert_eq!(d["prefill_ms"], 28.4);
        assert_eq!(d["decode_ms"], 92.1);
        assert_eq!(d["decode_steps"], 4);
        assert_eq!(d["audio_ms"], 1120);
    }

    #[tokio::test]
    async fn wave3_tool_router_two_stage_and_post_arbitrate_reroute_suppress_and_fail_open() {
        use crate::tool_router::{StaticToolRouter, ToolRouteDecision};

        // --- Part A: two-stage routes `request_tool` -> `get_current_time` and suppresses `none`.
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let mut trig_time = make_tool_trigger_chunk(
            0,
            "tc-ts-1",
            1,
            "",
            REQUEST_TOOL_TRIGGER_NAME,
            "<tool_call>\n<function=request_tool>\n</function>\n</tool_call>",
        );
        trig_time.needs_post_turn_asr = true;
        port.push_chunk_outcome(Ok(trig_time));
        port.push_asr_outcome(Ok(Some(LiveUserTranscript {
            turn_id: 1,
            text: "现在几点了".into(),
            asr_ms: 85.0,
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 0.0,
            prefill_ms: 25.0,
            decode_ms: 60.0,
            decode_steps: 5,
            audio_ms: 1280,
            kv_compacted: false,
            kv_compaction: None,
        })));

        let mut trig_chat = make_tool_trigger_chunk(
            1,
            "tc-ts-2",
            2,
            "",
            REQUEST_TOOL_TRIGGER_NAME,
            "<tool_call>\n<function=request_tool>\n</function>\n</tool_call>",
        );
        trig_chat.needs_post_turn_asr = true;
        port.push_chunk_outcome(Ok(trig_chat));
        port.push_asr_outcome(Ok(Some(LiveUserTranscript {
            turn_id: 2,
            text: "给我讲个笑话".into(),
            asr_ms: 75.0,
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 0.0,
            prefill_ms: 20.0,
            decode_ms: 55.0,
            decode_steps: 6,
            audio_ms: 1120,
            kv_compacted: false,
            kv_compaction: None,
        })));

        let router_ts = Arc::new(StaticToolRouter::new(ToolRoutingMode::TwoStage, |req| {
            if req.user_text.contains("几点") {
                ToolRouteDecision {
                    selected_tool: Some("get_current_time".into()),
                    escalate_foreground: false,
                    raw_choice: "get_current_time".into(),
                    confidence: 0.996,
                    probabilities: BTreeMap::new(),
                    latency_ms: 12.0,
                    fallback_reason: None,
                }
            } else {
                ToolRouteDecision {
                    selected_tool: None,
                    escalate_foreground: false,
                    raw_choice: "none".into(),
                    confidence: 0.995,
                    probabilities: BTreeMap::new(),
                    latency_ms: 11.0,
                    fallback_reason: None,
                }
            }
        }));
        let runtime_ts = P1aToolRuntimeHandle {
            tool_router: router_ts,
            ..P1aToolRuntimeHandle::default()
        };
        let server_ts = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            runtime_ts,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server_ts.addr, "TTTTTTTTTTTTTTTTTTTTTT==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));
        let pcm = pcm_f32_to_le_i16_bytes(&vec![0.02_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);

        // Turn 1: request_tool -> routed to get_current_time -> tool executes & speaks result.
        ws.send_binary(&pcm).await;
        let mut saw_time_tool = false;
        for _ in 0..8 {
            match ws.recv_server_msg().await {
                P1aServerMessage::ToolCallEvent {
                    tool_name, status, ..
                } if tool_name == "get_current_time" && status == AsyncTaskStatus::Completed => {
                    saw_time_tool = true;
                }
                P1aServerMessage::Telemetry { text_delta, .. }
                    if text_delta.contains("结果是：") =>
                {
                    break;
                }
                _ => {}
            }
        }
        assert!(
            saw_time_tool,
            "two-stage request_tool must dispatch get_current_time"
        );
        // Drain trailing binary audio from tool reply.
        let _ = ws.recv_raw().await;

        // Turn 2: request_tool -> router returns `none` -> direct spoken reply, 0 tool events.
        ws.send_binary(&pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::UserTranscript { .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry { text_delta, .. } => {
                assert!(text_delta.contains("直接回答：给我讲个笑话"));
            }
            other => panic!("expected direct answer on two-stage none, got {other:?}"),
        }
        let _ = ws.recv_raw().await;
        assert_eq!(port.suppressed_tool_direct_speaks().len(), 1);
        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server_ts.stop().await;

        // --- Part B: post-arbitrate corrects misselected `delegate_background` -> `get_current_time`
        // and fails open cleanly on router errors without hanging.
        let port_pa = Arc::new(InMemoryP1aSessionPort::new(0.4));
        let mut trig_wrong = make_tool_trigger_chunk(
            0,
            "tc-pa-1",
            1,
            "",
            DELEGATE_BACKGROUND_TOOL_NAME,
            "<tool_call>\n<function=delegate_background>\n<parameter=goal>现在几点了</parameter>\n</function>\n</tool_call>",
        );
        trig_wrong.needs_post_turn_asr = true;
        port_pa.push_chunk_outcome(Ok(trig_wrong));
        port_pa.push_asr_outcome(Ok(Some(LiveUserTranscript {
            turn_id: 1,
            text: "现在几点了".into(),
            asr_ms: 80.0,
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 0.0,
            prefill_ms: 20.0,
            decode_ms: 60.0,
            decode_steps: 5,
            audio_ms: 1280,
            kv_compacted: false,
            kv_compaction: None,
        })));

        let router_pa = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::PostArbitrate,
            |req| {
                assert_eq!(
                    req.candidate_tool.as_deref(),
                    Some(DELEGATE_BACKGROUND_TOOL_NAME)
                );
                ToolRouteDecision {
                    selected_tool: Some("get_current_time".into()),
                    escalate_foreground: false,
                    raw_choice: "get_current_time".into(),
                    confidence: 0.997,
                    probabilities: BTreeMap::new(),
                    latency_ms: 15.0,
                    fallback_reason: None,
                }
            },
        ));
        let runtime_pa = P1aToolRuntimeHandle {
            tool_router: router_pa,
            ..P1aToolRuntimeHandle::default()
        };
        let server_pa = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port_pa) as Arc<dyn P1aSessionPort>,
            runtime_pa,
        )
        .await;

        let mut ws2 = AsyncTestWsClient::connect(server_pa.addr, "PPPPPPPPPPPPPPPPPPPPPP==").await;
        assert!(matches!(
            ws2.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));
        ws2.send_binary(&pcm).await;
        let mut saw_corrected_time = false;
        let mut saw_delegate = false;
        for _ in 0..8 {
            match ws2.recv_server_msg().await {
                P1aServerMessage::ToolCallEvent {
                    tool_name, status, ..
                } => {
                    if tool_name == DELEGATE_BACKGROUND_TOOL_NAME {
                        saw_delegate = true;
                    }
                    if tool_name == "get_current_time" && status == AsyncTaskStatus::Completed {
                        saw_corrected_time = true;
                    }
                }
                P1aServerMessage::Telemetry { text_delta, .. }
                    if text_delta.contains("结果是：") =>
                {
                    break;
                }
                _ => {}
            }
        }
        assert!(
            saw_corrected_time && !saw_delegate,
            "post-arbitrate must correct misselected delegate_background to get_current_time"
        );
        let _ = ws2.recv_raw().await;
        ws2.send_close().await;
        assert_eq!(ws2.recv_raw().await, Some(WsMessage::Close));
        server_pa.stop().await;
    }

    #[tokio::test]
    async fn session_port_exposes_external_speak_filler_and_session_summary_context() {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        port.seed_qa_history("第一轮问候", "你好，有什么可以帮你？");
        // Apply a Session summary and verify `recent_conversation_context` carries it.
        assert!(
            port.apply_session_summary(0, 1, "用户正在设计 Rust 全双工语音系统。".into())
                .await
                .unwrap()
        );
        let ctx = port.recent_conversation_context(5).await.unwrap();
        assert_eq!(
            ctx.session_summary.as_deref(),
            Some("用户正在设计 Rust 全双工语音系统。")
        );
        assert_eq!(ctx.recent_entries.len(), 1);

        // External speak lifecycle on P1aSessionPort with turn_epoch fencing.
        let epoch = port.bump_turn_epoch().await.unwrap();
        assert_eq!(epoch, 1);
        let onset = port
            .begin_external_speak(
                epoch,
                "解释分布式共识".into(),
                "model_escalation".into(),
                Some("分布式共识的核心是容错。".into()),
            )
            .await
            .unwrap()
            .expect("onset");
        assert_eq!(onset.event.as_deref(), Some("EXTERNAL_SPEAK_ONSET"));
        assert_eq!(onset.text_delta, "分布式共识的核心是容错。");

        // Stale epoch push is rejected; active epoch push succeeds.
        assert!(
            !port
                .push_external_clause(epoch - 1, "过期分句".into())
                .await
                .unwrap()
        );
        assert!(
            port.push_external_clause(epoch, "常见算法包括 Raft。".into())
                .await
                .unwrap()
        );
        let cancelled = port
            .cancel_external_speak(epoch)
            .await
            .unwrap()
            .expect("cancelled");
        assert_eq!(cancelled.turn_epoch, epoch);
        assert_eq!(cancelled.source, "model_escalation");
        assert_eq!(
            cancelled.spoken_prefix,
            "分布式共识的核心是容错。常见算法包括 Raft。"
        );

        // Pre-cached filler playback enforces turn_epoch fence.
        assert!(
            port.play_filler_clip(epoch - 1, vec![vec![555i16; 320]])
                .await
                .unwrap()
                .is_none()
        );
        let first = port
            .play_filler_clip(epoch, vec![vec![555i16; 320]])
            .await
            .unwrap()
            .expect("filler chunk 0");
        assert_eq!(first.len(), 320);
        assert_eq!(port.played_fillers(), vec![(epoch, 320)]);
    }

    #[tokio::test]
    async fn unified_pre_speak_routes_front_direct_tools_empty_asr_fail_open_and_dumps_features() {
        use crate::live_session::PreSpeakRouteTrigger;
        use crate::tool_router::{FRONT_DIRECT_CHOICE, StaticToolRouter, ToolRouteDecision};
        use std::sync::atomic::AtomicUsize;

        let tmp_dir = std::env::temp_dir().join(format!(
            "lfm3_duplex_unified_route_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let log_path = tmp_dir.join("events.jsonl");
        let feat_path = tmp_dir.join("route_features.jsonl");

        let make_pre_speak_chunk =
            |chunk_index: u64, turn_id: u64, turn_epoch: u64| LiveP1aChunkOutput {
                chunk_index,
                turn_id,
                state: P1aLiveState::Listening,
                event: Some("PRE_SPEAK_ROUTE_ONSET".into()),
                flush_playback: false,
                text_delta: String::new(),
                audio_pcm_24k: None,
                p_spk: 0.92,
                p_bc: 0.04,
                p_barge: 0.0,
                rms_db: -24.0,
                snr_db: 12.0,
                is_speech: false,
                latency_ms: 4.0,
                gate_ms: 0.2,
                ttfa_mixed_ms: None,
                ttfa_first_audio_ms: None,
                audio_temperature: 0.4,
                clause_index: 0,
                turn_audio_ms: 0,
                echo_corr: 0.0,
                echo_resid_rms_db: -24.0,
                echo_suppressed: false,
                needs_post_turn_asr: true,
                has_pending_idle_asr: false,
                ready_for_idle_asr: false,
                skipped_user_transcripts: Vec::new(),
                kv_compacted: false,
                kv_compaction: None,
                tool_trigger: None,
                pre_speak_trigger: Some(PreSpeakRouteTrigger {
                    turn_epoch,
                    turn_id,
                    chunk_index,
                    p_spk: 0.92,
                    p_bc: 0.04,
                    onset_h_t: vec![3.0, 4.0],
                }),
                cancelled_external_speak: None,
                response_source: None,
            };
        let make_asr = |turn_id: u64, text: &str| LiveUserTranscript {
            turn_id,
            text: text.into(),
            asr_ms: 95.0,
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 0.0,
            prefill_ms: 25.0,
            decode_ms: 70.0,
            decode_steps: text.chars().count(),
            audio_ms: 1120,
            kv_compacted: false,
            kv_compaction: None,
        };

        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        // Turn 1: front_direct ("你好")
        port.push_chunk_outcome(Ok(make_pre_speak_chunk(0, 1, 1)));
        port.push_asr_outcome(Ok(Some(make_asr(1, "你好"))));
        // Turn 2: get_current_time ("现在几点了")
        port.push_chunk_outcome(Ok(make_pre_speak_chunk(1, 2, 2)));
        port.push_asr_outcome(Ok(Some(make_asr(2, "现在几点了"))));
        // Turn 3: empty/punctuation noise ("。。。") -> skip router, resume listening
        port.push_chunk_outcome(Ok(make_pre_speak_chunk(2, 3, 3)));
        port.push_asr_outcome(Ok(Some(make_asr(3, "。。。"))));
        // Turn 4: router timeout / fail-open -> fallback to front_direct
        port.push_chunk_outcome(Ok(make_pre_speak_chunk(3, 4, 4)));
        port.push_asr_outcome(Ok(Some(make_asr(4, "我叫什么名字"))));

        let router_calls = Arc::new(AtomicUsize::new(0));
        let router_calls_clone = Arc::clone(&router_calls);
        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            move |req| {
                router_calls_clone.fetch_add(1, Ordering::AcqRel);
                assert!(
                    req.unified_mode,
                    "UnifiedPreSpeak must set unified_mode=true"
                );
                if req.user_text.contains("几点") {
                    ToolRouteDecision {
                        selected_tool: Some("get_current_time".into()),
                        escalate_foreground: false,
                        raw_choice: "get_current_time".into(),
                        confidence: 0.99,
                        probabilities: BTreeMap::from([("get_current_time".into(), 0.99)]),
                        latency_ms: 14.0,
                        fallback_reason: None,
                    }
                } else if req.user_text.contains("名字") {
                    ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: false,
                        raw_choice: "fail_open".into(),
                        confidence: 0.0,
                        probabilities: BTreeMap::new(),
                        latency_ms: 1500.0,
                        fallback_reason: Some("systemone_http_error: timeout".into()),
                    }
                } else {
                    ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: false,
                        raw_choice: FRONT_DIRECT_CHOICE.into(),
                        confidence: 0.98,
                        probabilities: BTreeMap::from([(FRONT_DIRECT_CHOICE.into(), 0.98)]),
                        latency_ms: 12.0,
                        fallback_reason: None,
                    }
                }
            },
        ));

        let runtime = P1aToolRuntimeHandle {
            tool_router: router,
            dump_route_features: Some(feat_path.clone()),
            ..P1aToolRuntimeHandle::default()
        };
        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server_task = tokio::spawn(serve_p1a_async_with_tools(
            listener,
            test_metadata(),
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            runtime,
            Some(log_path.clone()),
            Some(shutdown_rx),
        ));

        let mut ws = AsyncTestWsClient::connect(addr, "UUUUUUUUUUUUUUUUUUUUUU==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));
        let pcm = pcm_f32_to_le_i16_bytes(&vec![0.02_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);

        // Turn 1: front_direct -> telemetry(PRE_SPEAK_ROUTE_ONSET), user_transcript, direct telemetry + audio
        ws.send_binary(&pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript { text, .. } => assert_eq!(text, "你好"),
            other => panic!("expected UserTranscript for turn 1, got {other:?}"),
        }
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry { text_delta, .. } => {
                assert!(text_delta.contains("直接回答：你好"));
            }
            other => panic!("expected direct speak telemetry for turn 1, got {other:?}"),
        }
        let _ = ws.recv_raw().await; // binary audio

        // Turn 2: get_current_time -> tool executes & speaks result
        ws.send_binary(&pcm).await;
        let mut saw_time_tool = false;
        for _ in 0..8 {
            match ws.recv_server_msg().await {
                P1aServerMessage::ToolCallEvent {
                    tool_name, status, ..
                } if tool_name == "get_current_time" && status == AsyncTaskStatus::Completed => {
                    saw_time_tool = true;
                }
                P1aServerMessage::Telemetry { text_delta, .. }
                    if text_delta.contains("结果是：") =>
                {
                    break;
                }
                _ => {}
            }
        }
        assert!(
            saw_time_tool,
            "UnifiedPreSpeak must dispatch get_current_time"
        );
        let _ = ws.recv_raw().await; // binary audio

        // Turn 3: punctuation-only ASR ("。。。") -> only PRE_SPEAK_ROUTE_ONSET telemetry, 0 router calls
        ws.send_binary(&pcm).await;
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry { event, .. } => {
                assert_eq!(event.as_deref(), Some("PRE_SPEAK_ROUTE_ONSET"));
            }
            other => panic!("expected PRE_SPEAK_ROUTE_ONSET telemetry, got {other:?}"),
        }

        // Turn 4: router fail-open -> direct speak fallback
        ws.send_binary(&pcm).await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Telemetry { .. }
        ));
        match ws.recv_server_msg().await {
            P1aServerMessage::UserTranscript { text, .. } => assert_eq!(text, "我叫什么名字"),
            other => panic!("expected UserTranscript for turn 4, got {other:?}"),
        }
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry { text_delta, .. } => {
                assert!(text_delta.contains("直接回答：我叫什么名字"));
            }
            other => panic!("expected fail-open direct speak for turn 4, got {other:?}"),
        }
        let _ = ws.recv_raw().await; // binary audio

        // Router was called exactly 3 times (turn 3 empty/punctuation skipped router!).
        assert_eq!(router_calls.load(Ordering::Acquire), 3);
        assert_eq!(port.suppressed_tool_direct_speaks().len(), 2);

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        let _ = shutdown_tx.send(true);
        let _ = server_task.await;

        // Verify lightweight `unified_route_trace` in default JSONL (no full h_t array)
        // AND full `h_t` vector in `--dump-route-features` JSONL.
        let events_txt = std::fs::read_to_string(&log_path).unwrap();
        let traces: Vec<Value> = events_txt
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["event"] == "unified_route_trace")
            .collect();
        assert_eq!(traces.len(), 4);
        assert_eq!(traces[0]["data"]["h_t_dim"], 2);
        assert_eq!(traces[0]["data"]["h_t_l2_norm"], 5.0);
        assert!(
            traces[0]["data"].get("h_t").is_none(),
            "default unified_route_trace must stay lightweight without full h_t array"
        );
        assert_eq!(
            traces[2]["data"]["raw_choice"],
            "empty_asr_resume_listening"
        );

        let feat_txt = std::fs::read_to_string(&feat_path).unwrap();
        let feats: Vec<Value> = feat_txt
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .collect();
        assert_eq!(feats.len(), 4);
        assert_eq!(feats[0]["h_t"], json!([3.0, 4.0]));
        assert_eq!(feats[0]["resolved_route"], "front_direct");
        assert_eq!(feats[1]["resolved_route"], "tool:get_current_time");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn model_escalation_streams_with_thinking_filler_and_fails_open_on_timeout_or_error() {
        use crate::live_session::PreSpeakRouteTrigger;
        use crate::tool_router::{ESCALATE_FOREGROUND_CHOICE, StaticToolRouter, ToolRouteDecision};

        #[derive(Clone)]
        enum ScriptedEscBehavior {
            SlowMultiClause { delay_ms: u64, clauses: Vec<String> },
            TimeoutHang,
            UpstreamError(String),
        }

        struct ScriptedEscalationProvider {
            cfg: ModelEscalationConfig,
            behaviors: Mutex<VecDeque<ScriptedEscBehavior>>,
            cancel_flags: Mutex<Vec<Arc<AtomicBool>>>,
        }

        impl EscalationStreamProvider for ScriptedEscalationProvider {
            fn config(&self) -> &ModelEscalationConfig {
                &self.cfg
            }

            fn start_stream(
                &self,
                _request: EscalationRequest,
                cancel_flag: Arc<AtomicBool>,
            ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
                if let Ok(mut g) = self.cancel_flags.lock() {
                    g.push(Arc::clone(&cancel_flag));
                }
                let behavior = self
                    .behaviors
                    .lock()
                    .ok()
                    .and_then(|mut g| g.pop_front())
                    .unwrap_or(ScriptedEscBehavior::UpstreamError("exhausted".into()));
                let (tx, rx) = tokio_mpsc::unbounded_channel();
                tokio::spawn(async move {
                    match behavior {
                        ScriptedEscBehavior::SlowMultiClause { delay_ms, clauses } => {
                            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                            let mut total = 0usize;
                            for c in clauses {
                                if cancel_flag.load(Ordering::Acquire) {
                                    return;
                                }
                                total += c.chars().count();
                                let _ = tx.send(EscalationStreamEvent::Clause(c));
                                tokio::time::sleep(Duration::from_millis(20)).await;
                            }
                            let _ = tx.send(EscalationStreamEvent::Done {
                                total_chars: total,
                                truncated_at_limit: false,
                            });
                        }
                        ScriptedEscBehavior::TimeoutHang => {
                            tokio::time::sleep(Duration::from_secs(5)).await;
                        }
                        ScriptedEscBehavior::UpstreamError(msg) => {
                            let _ = tx.send(EscalationStreamEvent::Error(msg));
                        }
                    }
                });
                rx
            }
        }

        let make_pre = |chunk_index: u64, turn_id: u64, turn_epoch: u64| LiveP1aChunkOutput {
            chunk_index,
            turn_id,
            state: P1aLiveState::Listening,
            event: Some("PRE_SPEAK_ROUTE_ONSET".into()),
            flush_playback: false,
            text_delta: String::new(),
            audio_pcm_24k: None,
            p_spk: 0.94,
            p_bc: 0.02,
            p_barge: 0.0,
            rms_db: -22.0,
            snr_db: 14.0,
            is_speech: false,
            latency_ms: 4.0,
            gate_ms: 0.2,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 0,
            turn_audio_ms: 0,
            echo_corr: 0.0,
            echo_resid_rms_db: -22.0,
            echo_suppressed: false,
            needs_post_turn_asr: true,
            has_pending_idle_asr: false,
            ready_for_idle_asr: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: Some(PreSpeakRouteTrigger {
                turn_epoch,
                turn_id,
                chunk_index,
                p_spk: 0.94,
                p_bc: 0.02,
                onset_h_t: vec![1.0, 2.0],
            }),
            cancelled_external_speak: None,
            response_source: None,
        };
        let make_asr = |turn_id: u64, text: &str| LiveUserTranscript {
            turn_id,
            text: text.into(),
            asr_ms: 90.0,
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 0.0,
            prefill_ms: 20.0,
            decode_ms: 70.0,
            decode_steps: text.chars().count(),
            audio_ms: 1120,
            kv_compacted: false,
            kv_compaction: None,
        };

        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        // Turn 1: slow multi-clause (>45 ms grace -> plays thinking filler, then speaks clauses)
        port.push_chunk_outcome(Ok(make_pre(0, 1, 1)));
        port.push_asr_outcome(Ok(Some(make_asr(1, "解释量子纠缠"))));
        // Turn 2: first-clause timeout -> fail-open to local 2B
        port.push_chunk_outcome(Ok(make_pre(1, 2, 2)));
        port.push_asr_outcome(Ok(Some(make_asr(2, "超时问题"))));
        // Turn 3: upstream HTTP error -> immediate fail-open to local 2B
        port.push_chunk_outcome(Ok(make_pre(2, 3, 3)));
        port.push_asr_outcome(Ok(Some(make_asr(3, "报错问题"))));

        let provider = Arc::new(ScriptedEscalationProvider {
            cfg: ModelEscalationConfig {
                model: "auto/deepseek-flash".into(),
                first_clause_timeout_ms: 140,
                total_timeout_ms: 1_000,
                filler_enabled: true,
                filler_grace_ms: 40,
                ..ModelEscalationConfig::default()
            },
            behaviors: Mutex::new(VecDeque::from([
                ScriptedEscBehavior::SlowMultiClause {
                    delay_ms: 75,
                    clauses: vec![
                        "量子纠缠的核心是非定域关联。".into(),
                        "测量其中一个粒子会立刻确定另一个的状态。".into(),
                    ],
                },
                ScriptedEscBehavior::TimeoutHang,
                ScriptedEscBehavior::UpstreamError("escalation_http_502".into()),
            ])),
            cancel_flags: Mutex::new(Vec::new()),
        });

        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            |req| {
                assert!(req.allow_escalation);
                ToolRouteDecision {
                    selected_tool: None,
                    escalate_foreground: true,
                    raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                    confidence: 0.96,
                    probabilities: BTreeMap::from([(ESCALATE_FOREGROUND_CHOICE.into(), 0.96)]),
                    latency_ms: 10.0,
                    fallback_reason: None,
                }
            },
        ));
        let runtime = P1aToolRuntimeHandle {
            tool_router: router,
            escalation_provider: Arc::clone(&provider) as Arc<dyn EscalationStreamProvider>,
            filler_cache: Arc::new(FillerAudioCache::from_tool_and_thinking_clips(
                vec![vec![111i16; 320]],
                vec![vec![777i16; 320]],
            )),
            ..P1aToolRuntimeHandle::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            runtime,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "EEEEEEEEEEEEEEEEEEEEEE==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));
        let pcm = pcm_f32_to_le_i16_bytes(&vec![0.02_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);

        // Turn 1: expect PRE_SPEAK_ROUTE_ONSET, UserTranscript, thinking filler binary audio,
        // then EXTERNAL_SPEAK_ONSET with response_source == Some("model_escalation") + audio.
        ws.send_binary(&pcm).await;
        let mut saw_filler_bin = false;
        let mut saw_ext_onset = false;
        for _ in 0..8 {
            match ws.recv_raw().await.expect("ws frame") {
                WsMessage::Binary(raw) => {
                    if !saw_ext_onset && raw.len() == 320 * 2 {
                        saw_filler_bin = true;
                    } else if saw_ext_onset {
                        break;
                    }
                }
                WsMessage::Text(txt) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    if let P1aServerMessage::Telemetry {
                        event,
                        text_delta,
                        response_source,
                        ..
                    } = msg
                        && event.as_deref() == Some("EXTERNAL_SPEAK_ONSET")
                    {
                        assert_eq!(text_delta, "量子纠缠的核心是非定域关联。");
                        assert_eq!(response_source.as_deref(), Some("model_escalation"));
                        saw_ext_onset = true;
                    }
                }
                _ => {}
            }
        }
        assert!(
            saw_filler_bin,
            "thinking filler must fire when 1st clause exceeds grace window"
        );
        assert!(
            saw_ext_onset,
            "must emit EXTERNAL_SPEAK_ONSET for escalation"
        );
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!port.played_fillers().is_empty());

        // Turn 2: first-clause timeout (>140ms) -> fails open to local 2B direct speak.
        ws.send_binary(&pcm).await;
        let mut saw_timeout_fallback = false;
        for _ in 0..10 {
            match ws.recv_raw().await.expect("ws frame") {
                WsMessage::Text(txt) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    if let P1aServerMessage::Telemetry {
                        text_delta,
                        response_source,
                        ..
                    } = msg
                        && text_delta.contains("直接回答：超时问题")
                    {
                        assert_eq!(response_source.as_deref(), Some("front_2b"));
                        saw_timeout_fallback = true;
                        break;
                    }
                }
                WsMessage::Binary(_) => {}
                _ => {}
            }
        }
        assert!(
            saw_timeout_fallback,
            "first-clause timeout must fail-open to local 2B"
        );
        let _ = ws.recv_raw().await; // audio frame of direct speak

        // Turn 3: upstream HTTP error -> immediate fail-open to local 2B direct speak.
        ws.send_binary(&pcm).await;
        let mut saw_err_fallback = false;
        for _ in 0..10 {
            match ws.recv_raw().await.expect("ws frame") {
                WsMessage::Text(txt) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    if let P1aServerMessage::Telemetry {
                        text_delta,
                        response_source,
                        ..
                    } = msg
                        && text_delta.contains("直接回答：报错问题")
                    {
                        assert_eq!(response_source.as_deref(), Some("front_2b"));
                        saw_err_fallback = true;
                        break;
                    }
                }
                WsMessage::Binary(_) => {}
                _ => {}
            }
        }
        assert!(
            saw_err_fallback,
            "upstream error must fail-open to local 2B"
        );
        let _ = ws.recv_raw().await; // audio frame of direct speak

        // Turn 2's timed-out stream had its cancel_flag immediately set to true.
        let flags = provider.cancel_flags.lock().unwrap().clone();
        assert_eq!(flags.len(), 3);
        assert!(
            flags[1].load(Ordering::Acquire),
            "timed-out escalation stream must set cancel_flag=true"
        );

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }

    #[tokio::test]
    async fn model_escalation_barge_in_sets_upstream_cancel_flag_and_commits_only_spoken_clause() {
        use crate::clause_audio::{ClauseAudioConfig, SpeakMode};
        use crate::p1a_gate::P1aGateConfigV2;
        use crate::p1a_stepper::{
            DirectProbGateScorer, InMemoryP1aFrontModel, ScriptedChunkSignal,
        };
        use crate::tool_router::{ESCALATE_FOREGROUND_CHOICE, StaticToolRouter, ToolRouteDecision};

        // Wrap a real `LiveP1aSession::with_parts` in `P1aSessionPort` so the WebSocket server
        // exercises the exact Wave 1 `P1aCoreStepper` + `LiveP1aStepHooks` barge-in & prefix commit!
        struct LiveTestSessionPort {
            session: Mutex<LiveP1aSession<InMemoryP1aFrontModel, DirectProbGateScorer>>,
        }

        impl P1aSessionPort for LiveTestSessionPort {
            fn reset<'a>(
                &'a self,
                seed: Option<u64>,
                audio_temperature: Option<f32>,
            ) -> P1aSessionFuture<'a, Result<f32>> {
                let res = (|| {
                    let mut s = self.session.lock().unwrap();
                    s.reset(seed, audio_temperature)?;
                    Ok(s.audio_temperature())
                })();
                Box::pin(async move { res })
            }

            fn set_audio_temperature<'a>(
                &'a self,
                audio_temperature: f32,
            ) -> P1aSessionFuture<'a, Result<f32>> {
                let mut s = self.session.lock().unwrap();
                s.set_audio_temperature(audio_temperature);
                let t = s.audio_temperature();
                Box::pin(async move { Ok(t) })
            }

            fn step_chunk<'a>(
                &'a self,
                pcm_16k: Vec<f32>,
            ) -> P1aSessionFuture<'a, Result<LiveP1aChunkOutput>> {
                let res = self.session.lock().unwrap().step_chunk(&pcm_16k);
                Box::pin(async move { res })
            }

            fn run_post_turn_asr<'a>(
                &'a self,
            ) -> P1aSessionFuture<'a, Result<Option<LiveUserTranscript>>> {
                let res = self.session.lock().unwrap().run_post_turn_asr();
                Box::pin(async move { res })
            }

            fn runtime_stats(&self) -> LiveSessionRuntimeStats {
                self.session.lock().unwrap().runtime_stats()
            }

            fn recent_conversation_context<'a>(
                &'a self,
                max_turns: usize,
            ) -> P1aSessionFuture<'a, Result<ConversationContextSnapshot>> {
                let ctx = self
                    .session
                    .lock()
                    .unwrap()
                    .recent_conversation_context(max_turns);
                Box::pin(async move { Ok(ctx) })
            }

            fn begin_external_speak<'a>(
                &'a self,
                turn_epoch: u64,
                user_text: String,
                source: String,
                initial_clause: Option<String>,
            ) -> P1aSessionFuture<'a, Result<Option<LiveP1aChunkOutput>>> {
                let res = self.session.lock().unwrap().begin_external_speak(
                    turn_epoch,
                    &user_text,
                    &source,
                    initial_clause.as_deref(),
                );
                Box::pin(async move { res })
            }

            fn push_external_clause<'a>(
                &'a self,
                turn_epoch: u64,
                clause_text: String,
            ) -> P1aSessionFuture<'a, Result<bool>> {
                let res = self
                    .session
                    .lock()
                    .unwrap()
                    .push_external_clause(turn_epoch, &clause_text);
                Box::pin(async move { res })
            }

            fn finish_external_stream<'a>(
                &'a self,
                turn_epoch: u64,
            ) -> P1aSessionFuture<'a, Result<bool>> {
                let res = self
                    .session
                    .lock()
                    .unwrap()
                    .finish_external_stream(turn_epoch);
                Box::pin(async move { res })
            }

            fn cancel_external_speak<'a>(
                &'a self,
                turn_epoch: u64,
            ) -> P1aSessionFuture<'a, Result<Option<ExternalSpeakCancellation>>> {
                let res = self
                    .session
                    .lock()
                    .unwrap()
                    .cancel_external_speak(turn_epoch);
                Box::pin(async move { res })
            }

            fn bump_turn_epoch<'a>(&'a self) -> P1aSessionFuture<'a, Result<u64>> {
                let ep = self.session.lock().unwrap().bump_turn_epoch();
                Box::pin(async move { Ok(ep) })
            }
        }

        struct HangingSecondClauseProvider {
            cfg: ModelEscalationConfig,
            captured_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
        }

        impl EscalationStreamProvider for HangingSecondClauseProvider {
            fn config(&self) -> &ModelEscalationConfig {
                &self.cfg
            }

            fn start_stream(
                &self,
                _request: EscalationRequest,
                cancel_flag: Arc<AtomicBool>,
            ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
                *self.captured_cancel.lock().unwrap() = Some(Arc::clone(&cancel_flag));
                let (tx, rx) = tokio_mpsc::unbounded_channel();
                tokio::spawn(async move {
                    // Clause 1 arrives immediately; clause 2 is queued; then stream stays open
                    // so we can verify YIELD_BARGE_IN sets cancel_flag=true mid-clause-1!
                    let _ = tx.send(EscalationStreamEvent::Clause("第一句先讲核心概念，".into()));
                    tokio::time::sleep(Duration::from_millis(15)).await;
                    let _ = tx.send(EscalationStreamEvent::Clause("第二句不应写入历史。".into()));
                    tokio::time::sleep(Duration::from_secs(5)).await;
                });
                rx
            }
        }

        let cfg = P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 4.0,
            tau_barge: 0.60,
            ..P1aGateConfigV2::default()
        };
        let signals = vec![
            ScriptedChunkSignal::default(), // 0: sil
            ScriptedChunkSignal::default(), // 1: sil
            ScriptedChunkSignal::default(), // 2: speech
            ScriptedChunkSignal::default(), // 3: speech
            ScriptedChunkSignal {
                p_bc: 0.05,
                p_spk: 0.93,
                p_barge: 0.0,
            }, // 4: PRE_SPEAK_ROUTE_ONSET
            ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.0,
                p_barge: 0.96,
            }, // 5: YIELD_BARGE_IN mid-clause-1!
        ];
        let mut front = InMemoryP1aFrontModel::new(signals, []);
        front.set_external_chunks_per_clause(2);
        front.set_asr_transcripts(["讲一下 Rust 异步原理"]);

        let mut live = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(cfg),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .unwrap();
        live.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });
        live.set_pre_speak_intercept(true);

        let port = Arc::new(LiveTestSessionPort {
            session: Mutex::new(live),
        });
        let captured_cancel = Arc::new(Mutex::new(None));
        let provider = Arc::new(HangingSecondClauseProvider {
            cfg: ModelEscalationConfig {
                model: "auto/deepseek-flash".into(),
                filler_enabled: false,
                ..ModelEscalationConfig::default()
            },
            captured_cancel: Arc::clone(&captured_cancel),
        });
        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            |_| ToolRouteDecision {
                selected_tool: None,
                escalate_foreground: true,
                raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                confidence: 0.97,
                probabilities: BTreeMap::new(),
                latency_ms: 8.0,
                fallback_reason: None,
            },
        ));
        let runtime = P1aToolRuntimeHandle {
            tool_router: router,
            escalation_provider: provider,
            ..P1aToolRuntimeHandle::default()
        };
        let server = AsyncLoopbackServer::start_with_tools(
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            runtime,
        )
        .await;

        let mut ws = AsyncTestWsClient::connect(server.addr, "BBBBBBBBBBBBBBBBBBBBBB==").await;
        assert!(matches!(
            ws.recv_server_msg().await,
            P1aServerMessage::Ready { .. }
        ));

        let sil = pcm_f32_to_le_i16_bytes(&vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]);
        let voiced_f32: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                0.30 * (2.0 * std::f32::consts::PI * (240.0 + 420.0 * t) * t).sin()
            })
            .collect();
        let voiced = pcm_f32_to_le_i16_bytes(&voiced_f32);

        // Chunks 0..=3: listening speech
        for c in 0..4 {
            ws.send_binary(if c < 2 { &sil } else { &voiced }).await;
            let _ = ws.recv_server_msg().await;
        }

        // Chunk 4: triggers PRE_SPEAK_ROUTE_ONSET -> escalation opens clause 1!
        ws.send_binary(&sil).await;
        let mut saw_ext_onset = false;
        for _ in 0..8 {
            match ws.recv_raw().await.expect("ws frame") {
                WsMessage::Text(txt) => {
                    let msg: P1aServerMessage = serde_json::from_str(&txt).unwrap();
                    if let P1aServerMessage::Telemetry {
                        event,
                        text_delta,
                        response_source,
                        ..
                    } = msg
                        && event.as_deref() == Some("EXTERNAL_SPEAK_ONSET")
                    {
                        assert_eq!(text_delta, "第一句先讲核心概念，");
                        assert_eq!(response_source.as_deref(), Some("model_escalation"));
                        saw_ext_onset = true;
                    }
                }
                WsMessage::Binary(_) if saw_ext_onset => break,
                _ => {}
            }
        }
        assert!(saw_ext_onset);

        // Give clause 2 time to be queued in the stepper (not yet spoken!).
        tokio::time::sleep(Duration::from_millis(40)).await;
        let cancel_flag = captured_cancel
            .lock()
            .unwrap()
            .clone()
            .expect("provider cancel_flag captured");
        assert!(
            !cancel_flag.load(Ordering::Acquire),
            "cancel_flag should still be false before barge-in"
        );

        // Chunk 5: user hard barges in mid-clause-1!
        ws.send_binary(&voiced).await;
        match ws.recv_server_msg().await {
            P1aServerMessage::Telemetry {
                event,
                flush_playback,
                ..
            } => {
                assert_eq!(event.as_deref(), Some("YIELD_BARGE_IN"));
                assert!(flush_playback);
            }
            other => panic!("expected YIELD_BARGE_IN telemetry, got {other:?}"),
        }

        // Upstream SSE cancel_flag MUST immediately flip to true!
        assert!(
            cancel_flag.load(Ordering::Acquire),
            "YIELD_BARGE_IN must immediately set upstream SSE cancel_flag=true"
        );

        // LiveTextHistory MUST contain ONLY the spoken clause 1 prefix — NEVER queued clause 2!
        let turns = port.session.lock().unwrap().text_history().turns();
        assert_eq!(
            turns,
            vec![(
                "讲一下 Rust 异步原理".to_string(),
                "第一句先讲核心概念，".to_string()
            )]
        );

        ws.send_close().await;
        assert_eq!(ws.recv_raw().await, Some(WsMessage::Close));
        server.stop().await;
    }
}
