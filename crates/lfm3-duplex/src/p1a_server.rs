//! Zero-dependency local HTTP/1.1 + RFC 6455 WebSocket server for real-time 160 ms
//! `P1aContinuous` Chinese full-duplex voice interaction (`lfm3-duplex serve-p1a`).
//!
//! Architecture:
//! - One dedicated Metal/CPU worker thread (`lfm3-duplex-p1a-gpu`) owns `LiveP1aSession`
//!   so all GPU inference is strictly serialized without lock contention.
//! - Browser clients connect via `GET /ws` (RFC 6455 WebSocket):
//!   - Client -> Server: binary frames carrying little-endian `i16` 16 kHz mono PCM
//!     (typically 2,560 samples = 5,120 bytes = 160 ms), or JSON text control commands
//!     (`{"type":"reset"}`, `{"type":"config","audio_temperature":0.4}`, `{"type":"ping"}`).
//!   - Server -> Client: for each processed 160 ms chunk, sends a JSON `telemetry` text frame
//!     (state, event, `flush_playback`, `text_delta`, gate probabilities, acoustic level,
//!     latency & TTFA), followed immediately by a binary frame of little-endian `i16` 24 kHz
//!     mono PCM whenever assistant speech or side-chain backchannel audio was produced.

use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use burn::tensor::Device;
use omni_lfm3::Precision;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    clause_audio::{ClauseAudioConfig, SpeakMode},
    demo::base64_encode,
    error::{DuplexError, Result},
    live_mic::LiveMicConditionerConfig,
    live_session::{
        LiveP1aChunkOutput, LiveP1aSession, LiveSessionRuntimeStats, LiveUserTranscript,
    },
    p1a_engine::P1aDuplexEngine,
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, CHUNK_MS},
    runtime::FrontModelPolicy,
};

const P1A_UI_HTML: &str = include_str!("p1a_ui.html");
const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_HTTP_HEADER_BYTES: usize = 32 * 1024;
const MAX_WS_PAYLOAD_BYTES: usize = 256 * 1024;
const MAX_CONCURRENT_CONNS: usize = 32;
const HTTP_TIMEOUT: Duration = Duration::from_secs(15);
const WS_READ_TIMEOUT: Duration = Duration::from_secs(60);
const WS_WRITE_TIMEOUT: Duration = Duration::from_secs(15);

/// Configuration for launching the live `P1aContinuous` WebSocket + Browser AEC server.
#[derive(Clone, Debug)]
pub struct P1aServerConfig {
    pub model_dir: PathBuf,
    pub gates_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub backend_label: String,
    pub precision: Precision,
    pub device: Device,
    pub policy: FrontModelPolicy,
    pub audio_temperature: f32,
    pub audio_repetition_penalty: f32,
    pub audio_repetition_window: usize,
    pub text_repetition_penalty: f32,
    pub speak_mode: SpeakMode,
    pub clause_audio_config: ClauseAudioConfig,
    pub live_mic_conditioner: LiveMicConditionerConfig,
    pub log_file: Option<PathBuf>,
    pub seed: u64,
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

/// Encodes `f32` PCM (`[-1.0, 1.0]`) as little-endian signed 16-bit PCM bytes.
pub fn pcm_f32_to_le_i16_bytes(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32_767.0).round() as i16;
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    bytes
}

/// Decodes little-endian signed 16-bit PCM bytes into normalized `f32` samples (`[-1.0, 1.0]`).
pub fn pcm_le_i16_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(DuplexError::Audio(format!(
            "binary PCM payload must have an even byte length, got {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let (pairs, _) = bytes.as_chunks::<2>();
    for pair in pairs {
        out.push(f32::from(i16::from_le_bytes(*pair)) / 32_768.0);
    }
    Ok(out)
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

fn read_single_ws_frame<R: Read>(reader: &mut R) -> std::io::Result<Option<(bool, u8, Vec<u8>)>> {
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
    Ok(Some((fin, opcode, payload)))
}

/// Reads one complete (possibly fragmented) RFC 6455 WebSocket message.
pub fn read_ws_message<R: Read>(reader: &mut R) -> std::io::Result<Option<WsMessage>> {
    let mut frag_opcode: Option<u8> = None;
    let mut frag_buf: Vec<u8> = Vec::new();

    loop {
        let Some((fin, opcode, payload)) = read_single_ws_frame(reader)? else {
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

/// Writes a single unmasked server-to-client RFC 6455 WebSocket frame.
pub fn write_ws_frame<W: Write>(writer: &mut W, opcode: u8, payload: &[u8]) -> std::io::Result<()> {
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
    writer.write_all(&header[..hdr_len])?;
    if !payload.is_empty() {
        writer.write_all(payload)?;
    }
    writer.flush()
}

pub fn write_ws_text<W: Write>(writer: &mut W, text: &str) -> std::io::Result<()> {
    write_ws_frame(writer, 0x1, text.as_bytes())
}

pub fn write_ws_binary<W: Write>(writer: &mut W, data: &[u8]) -> std::io::Result<()> {
    write_ws_frame(writer, 0x2, data)
}

pub fn write_ws_pong<W: Write>(writer: &mut W, payload: &[u8]) -> std::io::Result<()> {
    write_ws_frame(writer, 0xA, payload)
}

pub fn write_ws_close<W: Write>(writer: &mut W) -> std::io::Result<()> {
    write_ws_frame(writer, 0x8, &1000u16.to_be_bytes())
}

struct ParsedHttpHead {
    method: String,
    path: String,
    headers: HashMap<String, String>,
}

fn read_http_head(reader: &mut BufReader<TcpStream>) -> Result<Option<ParsedHttpHead>> {
    let mut request_line = String::new();
    let n = reader
        .read_line(&mut request_line)
        .map_err(|e| DuplexError::Protocol(format!("read HTTP request line: {e}")))?;
    if n == 0 {
        return Ok(None);
    }
    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| DuplexError::Protocol("missing HTTP method".into()))?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| DuplexError::Protocol("missing HTTP target".into()))?;
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = HashMap::new();
    let mut total_bytes = request_line.len();
    loop {
        let mut line = String::new();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|e| DuplexError::Protocol(format!("read HTTP header: {e}")))?;
        if bytes == 0 {
            return Err(DuplexError::Protocol(
                "unexpected EOF while reading HTTP headers".into(),
            ));
        }
        total_bytes += bytes;
        if total_bytes > MAX_HTTP_HEADER_BYTES {
            return Err(DuplexError::Protocol(
                "HTTP headers exceed 32 KiB limit".into(),
            ));
        }
        let t = line.trim_end_matches(['\r', '\n']);
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    Ok(Some(ParsedHttpHead {
        method,
        path,
        headers,
    }))
}

fn write_http_response<W: Write>(
    writer: &mut W,
    status: u16,
    reason: &str,
    content_type: &str,
    cache_control: &str,
    body: &[u8],
) -> std::io::Result<()> {
    write!(
        writer,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: {cache_control}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    writer.write_all(body)?;
    writer.flush()
}

fn write_json_response<W: Write>(
    writer: &mut W,
    status: u16,
    reason: &str,
    payload: &Value,
) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    write_http_response(
        writer,
        status,
        reason,
        "application/json; charset=utf-8",
        "no-store",
        &bytes,
    )
}

#[derive(Deserialize)]
struct WsControlMsg {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    audio_temperature: Option<f32>,
    #[serde(default)]
    ts: Option<Value>,
}

enum WorkerCmd {
    Reset {
        seed: Option<u64>,
        audio_temperature: Option<f32>,
        reply: mpsc::SyncSender<Result<f32>>,
    },
    SetConfig {
        audio_temperature: f32,
        reply: mpsc::SyncSender<Result<f32>>,
    },
    StepChunk {
        pcm_16k: Vec<f32>,
        reply: mpsc::SyncSender<Result<LiveP1aChunkOutput>>,
    },
    RunPostTurnAsr {
        reply: mpsc::SyncSender<Result<Option<LiveUserTranscript>>>,
    },
}

struct ReadyMetadata {
    loop_depth: usize,
    barge_enc_dim: usize,
    tau_speak: f32,
    tau_bc: f32,
    tau_barge: f32,
    audio_temperature: f32,
    audio_rep_penalty: f32,
    audio_rep_window: usize,
    text_rep_penalty: f32,
    first_clause_max_chars: usize,
    clause_max_chars: usize,
    speak_mode: SpeakMode,
}

struct P1aServerState {
    model_name: String,
    gates_name: String,
    backend_label: String,
    precision_label: String,
    loop_depth: usize,
    barge_enc_dim: usize,
    tau_speak: f32,
    tau_bc: f32,
    tau_barge: f32,
    default_audio_temperature: f32,
    audio_rep_penalty: f32,
    audio_rep_window: usize,
    text_rep_penalty: f32,
    first_clause_max_chars: usize,
    clause_max_chars: usize,
    speak_mode: SpeakMode,
    live_mic_conditioner_enabled: bool,
    default_seed: u64,
    active_ws_epoch: AtomicU64,
    active_connections: Arc<AtomicUsize>,
    runtime_stats: Arc<Mutex<LiveSessionRuntimeStats>>,
    event_logger: Arc<EventLogger>,
    worker_tx: mpsc::Sender<WorkerCmd>,
}

fn build_health_payload(state: &P1aServerState) -> Value {
    let stats = state.runtime_stats.lock().map(|s| *s).unwrap_or_default();
    json!({
        "ok": true,
        "protocol": "p1a_continuous",
        "model": state.model_name,
        "gates": state.gates_name,
        "backend": state.backend_label,
        "precision": state.precision_label,
        "loop_depth": state.loop_depth,
        "barge_enc_dim": state.barge_enc_dim,
        "audio_in_sample_rate": AUDIO_IN_SAMPLE_RATE,
        "audio_out_sample_rate": AUDIO_OUT_SAMPLE_RATE,
        "chunk_ms": CHUNK_MS,
        "audio_temperature": state.default_audio_temperature,
        "audio_rep_penalty": state.audio_rep_penalty,
        "audio_rep_window": state.audio_rep_window,
        "text_rep_penalty": state.text_rep_penalty,
        "first_clause_max_chars": state.first_clause_max_chars,
        "clause_max_chars": state.clause_max_chars,
        "speak_mode": state.speak_mode.as_str(),
        "live_mic_conditioner": state.live_mic_conditioner_enabled,
        "tau_speak": state.tau_speak,
        "tau_bc": state.tau_bc,
        "tau_barge": state.tau_barge,
        "ws_path": "/ws",
        "active_connections": state.active_connections.load(Ordering::Acquire),
        "session_state": stats.session_state.as_str(),
        "completed_turns": stats.completed_turns,
        "echo_suppressed_total": stats.echo_suppressed_total,
        "barge_in_total": stats.barge_in_total,
        "log_file": state.event_logger.path_string(),
    })
}

struct ActiveConnGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn handle_ws_session(
    mut reader: BufReader<TcpStream>,
    state: Arc<P1aServerState>,
    client_key: &str,
) {
    let accept = ws_accept_key(client_key);
    {
        let stream = reader.get_mut();
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(WS_READ_TIMEOUT));
        let _ = stream.set_write_timeout(Some(WS_WRITE_TIMEOUT));
        let handshake = format!(
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
        );
        if stream.write_all(handshake.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
    }

    let my_epoch = state.active_ws_epoch.fetch_add(1, Ordering::AcqRel) + 1;

    // Fresh connection cleanly resets the live P1a session to a known listening state.
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    if state
        .worker_tx
        .send(WorkerCmd::Reset {
            seed: Some(state.default_seed),
            audio_temperature: Some(state.default_audio_temperature),
            reply: reply_tx,
        })
        .is_err()
    {
        let _ = write_ws_close(reader.get_mut());
        return;
    }
    let active_temp = match reply_rx.recv() {
        Ok(Ok(t)) => t,
        Ok(Err(err)) => {
            let msg = json!({"type": "error", "message": err.to_string()}).to_string();
            let _ = write_ws_text(reader.get_mut(), &msg);
            let _ = write_ws_close(reader.get_mut());
            return;
        }
        Err(_) => {
            let _ = write_ws_close(reader.get_mut());
            return;
        }
    };

    let ready_msg = json!({
        "type": "ready",
        "protocol": "p1a_continuous",
        "model": state.model_name,
        "gates": state.gates_name,
        "backend": state.backend_label,
        "precision": state.precision_label,
        "audio_in_hz": AUDIO_IN_SAMPLE_RATE,
        "audio_out_hz": AUDIO_OUT_SAMPLE_RATE,
        "chunk_ms": CHUNK_MS,
        "in_samples_per_chunk": AUDIO_IN_SAMPLES_PER_CHUNK,
        "audio_temperature": active_temp,
        "speak_mode": state.speak_mode.as_str(),
        "live_mic_conditioner": state.live_mic_conditioner_enabled,
        "tau_speak": state.tau_speak,
        "tau_bc": state.tau_bc,
        "tau_barge": state.tau_barge,
        "session_epoch": my_epoch,
    })
    .to_string();
    if let Err(err) = write_ws_text(reader.get_mut(), &ready_msg) {
        eprintln!("[serve-p1a ws#{my_epoch}] DISCONNECTED reason=write_ready_error:{err}");
        state.event_logger.log(
            my_epoch,
            "disconnected",
            json!({"reason": format!("write_ready_error: {err}")}),
        );
        return;
    }
    eprintln!(
        "[serve-p1a ws#{my_epoch}] CONNECTED speak_mode={} live_mic_conditioner={} tau_speak={:.2} tau_barge={:.2}",
        state.speak_mode.as_str(),
        state.live_mic_conditioner_enabled,
        state.tau_speak,
        state.tau_barge,
    );
    state.event_logger.log(
        my_epoch,
        "connected",
        json!({
            "speak_mode": state.speak_mode.as_str(),
            "live_mic_conditioner": state.live_mic_conditioner_enabled,
            "audio_temperature": active_temp,
            "tau_speak": state.tau_speak,
            "tau_bc": state.tau_bc,
            "tau_barge": state.tau_barge,
        }),
    );

    let disconnect_reason: String;
    loop {
        if state.active_ws_epoch.load(Ordering::Acquire) != my_epoch {
            let notice = json!({
                "type": "superseded",
                "message": "A newer WebSocket session took ownership of the live P1a engine."
            })
            .to_string();
            let _ = write_ws_text(reader.get_mut(), &notice);
            let _ = write_ws_close(reader.get_mut());
            disconnect_reason = "superseded".to_string();
            break;
        }

        let msg = match read_ws_message(&mut reader) {
            Ok(Some(m)) => m,
            Ok(None) => {
                disconnect_reason = "client_eof".to_string();
                break;
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                // Keep idle WebSocket alive; re-check epoch and keep waiting.
                continue;
            }
            Err(e) => {
                disconnect_reason = format!("read_error: {e}");
                break;
            }
        };

        if state.active_ws_epoch.load(Ordering::Acquire) != my_epoch {
            let _ = write_ws_close(reader.get_mut());
            disconnect_reason = "superseded".to_string();
            break;
        }

        match msg {
            WsMessage::Close => {
                let _ = write_ws_close(reader.get_mut());
                disconnect_reason = "client_close".to_string();
                break;
            }
            WsMessage::Ping(payload) => {
                if let Err(e) = write_ws_pong(reader.get_mut(), &payload) {
                    disconnect_reason = format!("write_pong_error: {e}");
                    break;
                }
            }
            WsMessage::Pong(_) => {}
            WsMessage::Text(text) => {
                let parsed: WsControlMsg = match serde_json::from_str(&text) {
                    Ok(v) => v,
                    Err(e) => {
                        let err_msg = json!({
                            "type": "error",
                            "message": format!("invalid control JSON: {e}"),
                        })
                        .to_string();
                        if let Err(we) = write_ws_text(reader.get_mut(), &err_msg) {
                            disconnect_reason = format!("write_error_msg: {we}");
                            break;
                        }
                        continue;
                    }
                };
                match parsed.kind.as_str() {
                    "ping" => {
                        let pong = json!({"type": "pong", "ts": parsed.ts}).to_string();
                        if let Err(e) = write_ws_text(reader.get_mut(), &pong) {
                            disconnect_reason = format!("write_pong_json_error: {e}");
                            break;
                        }
                    }
                    "reset" => {
                        let (tx, rx) = mpsc::sync_channel(1);
                        if state
                            .worker_tx
                            .send(WorkerCmd::Reset {
                                seed: parsed.seed,
                                audio_temperature: parsed.audio_temperature,
                                reply: tx,
                            })
                            .is_err()
                        {
                            disconnect_reason = "worker_channel_closed".to_string();
                            break;
                        }
                        match rx.recv() {
                            Ok(Ok(temp)) => {
                                let ack = json!({
                                    "type": "reset_ok",
                                    "audio_temperature": temp,
                                })
                                .to_string();
                                if let Err(e) = write_ws_text(reader.get_mut(), &ack) {
                                    disconnect_reason = format!("write_reset_ok_error: {e}");
                                    break;
                                }
                            }
                            Ok(Err(err)) => {
                                let err_msg = json!({"type": "error", "message": err.to_string()})
                                    .to_string();
                                if let Err(e) = write_ws_text(reader.get_mut(), &err_msg) {
                                    disconnect_reason = format!("write_reset_err_error: {e}");
                                    break;
                                }
                            }
                            Err(_) => {
                                disconnect_reason = "worker_reply_closed".to_string();
                                break;
                            }
                        }
                    }
                    "config" => {
                        if let Some(temp) = parsed.audio_temperature {
                            let (tx, rx) = mpsc::sync_channel(1);
                            if state
                                .worker_tx
                                .send(WorkerCmd::SetConfig {
                                    audio_temperature: temp,
                                    reply: tx,
                                })
                                .is_err()
                            {
                                disconnect_reason = "worker_channel_closed".to_string();
                                break;
                            }
                            match rx.recv() {
                                Ok(Ok(applied)) => {
                                    let ack = json!({
                                        "type": "config_ok",
                                        "audio_temperature": applied,
                                    })
                                    .to_string();
                                    if let Err(e) = write_ws_text(reader.get_mut(), &ack) {
                                        disconnect_reason = format!("write_config_ok_error: {e}");
                                        break;
                                    }
                                }
                                Ok(Err(err)) => {
                                    let err_msg =
                                        json!({"type": "error", "message": err.to_string()})
                                            .to_string();
                                    if let Err(e) = write_ws_text(reader.get_mut(), &err_msg) {
                                        disconnect_reason = format!("write_config_err_error: {e}");
                                        break;
                                    }
                                }
                                Err(_) => {
                                    disconnect_reason = "worker_reply_closed".to_string();
                                    break;
                                }
                            }
                        }
                    }
                    other => {
                        let err_msg = json!({
                            "type": "error",
                            "message": format!("unknown control message type '{other}'"),
                        })
                        .to_string();
                        if let Err(e) = write_ws_text(reader.get_mut(), &err_msg) {
                            disconnect_reason = format!("write_unknown_ctrl_error: {e}");
                            break;
                        }
                    }
                }
            }
            WsMessage::Binary(bytes) => {
                let pcm_16k = match pcm_le_i16_bytes_to_f32(&bytes) {
                    Ok(v) => v,
                    Err(e) => {
                        let err_msg =
                            json!({"type": "error", "message": e.to_string()}).to_string();
                        if let Err(we) = write_ws_text(reader.get_mut(), &err_msg) {
                            disconnect_reason = format!("write_pcm_err_error: {we}");
                            break;
                        }
                        continue;
                    }
                };
                if pcm_16k.len() > AUDIO_IN_SAMPLES_PER_CHUNK * 2 {
                    let err_msg = json!({
                        "type": "error",
                        "message": format!(
                            "audio frame has {} samples, expected <= {} (160 ms @ 16 kHz)",
                            pcm_16k.len(),
                            AUDIO_IN_SAMPLES_PER_CHUNK
                        )
                    })
                    .to_string();
                    if let Err(we) = write_ws_text(reader.get_mut(), &err_msg) {
                        disconnect_reason = format!("write_frame_len_err_error: {we}");
                        break;
                    }
                    continue;
                }

                let (tx, rx) = mpsc::sync_channel(1);
                if state
                    .worker_tx
                    .send(WorkerCmd::StepChunk { pcm_16k, reply: tx })
                    .is_err()
                {
                    disconnect_reason = "worker_channel_closed".to_string();
                    break;
                }
                match rx.recv() {
                    Ok(Ok(out)) => {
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
                                _ => {}
                            }
                        }
                        if out.kv_compacted {
                            eprintln!(
                                "[serve-p1a ws#{my_epoch}] KV_COMPACTED ch=#{} turn=#{} event={:?}",
                                out.chunk_index, out.turn_id, out.event,
                            );
                            state.event_logger.log(
                                my_epoch,
                                "kv_compacted",
                                json!({
                                    "chunk_index": out.chunk_index,
                                    "turn_id": out.turn_id,
                                    "trigger": out.event.as_deref().unwrap_or("step_chunk"),
                                }),
                            );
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
                        let telemetry = json!({
                            "type": "telemetry",
                            "chunk_index": out.chunk_index,
                            "turn_id": out.turn_id,
                            "state": out.state.as_str(),
                            "event": out.event,
                            "flush_playback": out.flush_playback,
                            "text_delta": out.text_delta,
                            "audio_samples": audio_samples,
                            "clause_index": out.clause_index,
                            "p_spk": (f64::from(out.p_spk) * 10000.0).round() / 10000.0,
                            "p_bc": (f64::from(out.p_bc) * 10000.0).round() / 10000.0,
                            "p_barge": (f64::from(out.p_barge) * 10000.0).round() / 10000.0,
                            "echo_corr": (f64::from(out.echo_corr) * 1000.0).round() / 1000.0,
                            "echo_suppressed": out.echo_suppressed,
                            "rms_db": (f64::from(out.rms_db) * 10.0).round() / 10.0,
                            "snr_db": (f64::from(out.snr_db) * 10.0).round() / 10.0,
                            "is_speech": out.is_speech,
                            "latency_ms": out.latency_ms,
                            "gate_ms": out.gate_ms,
                            "ttfa_mixed_ms": out.ttfa_mixed_ms,
                            "ttfa_first_audio_ms": out.ttfa_first_audio_ms,
                            "audio_temperature": out.audio_temperature,
                        })
                        .to_string();
                        if let Err(e) = write_ws_text(reader.get_mut(), &telemetry) {
                            disconnect_reason = format!("write_telemetry_error: {e}");
                            break;
                        }
                        if let Some(ref pcm_24k) = out.audio_pcm_24k
                            && !pcm_24k.is_empty()
                        {
                            let raw = pcm_f32_to_le_i16_bytes(pcm_24k);
                            if let Err(e) = write_ws_binary(reader.get_mut(), &raw) {
                                disconnect_reason = format!("write_audio_error: {e}");
                                break;
                            }
                        }
                        if out.needs_post_turn_asr {
                            let (asr_tx, asr_rx) = mpsc::sync_channel(1);
                            if state
                                .worker_tx
                                .send(WorkerCmd::RunPostTurnAsr { reply: asr_tx })
                                .is_err()
                            {
                                disconnect_reason = "worker_channel_closed".to_string();
                                break;
                            }
                            if let Ok(Ok(Some(tr))) = asr_rx.recv() {
                                eprintln!(
                                    "[serve-p1a ws#{my_epoch}] USER_ASR turn=#{} ms={:.1} interrupted={} kv_compacted={} text={:?}",
                                    tr.turn_id, tr.asr_ms, tr.interrupted, tr.kv_compacted, tr.text,
                                );
                                state.event_logger.log(
                                    my_epoch,
                                    "user_asr",
                                    json!({
                                        "turn_id": tr.turn_id,
                                        "asr_ms": tr.asr_ms,
                                        "interrupted": tr.interrupted,
                                        "text": tr.text,
                                    }),
                                );
                                if tr.kv_compacted {
                                    eprintln!(
                                        "[serve-p1a ws#{my_epoch}] KV_COMPACTED turn=#{} trigger=post_turn_asr",
                                        tr.turn_id,
                                    );
                                    state.event_logger.log(
                                        my_epoch,
                                        "kv_compacted",
                                        json!({
                                            "turn_id": tr.turn_id,
                                            "trigger": "post_turn_asr",
                                        }),
                                    );
                                }
                                let tr_msg = json!({
                                    "type": "user_transcript",
                                    "turn_id": tr.turn_id,
                                    "text": tr.text,
                                    "asr_ms": tr.asr_ms,
                                    "interrupted": tr.interrupted,
                                })
                                .to_string();
                                if let Err(e) = write_ws_text(reader.get_mut(), &tr_msg) {
                                    disconnect_reason = format!("write_user_asr_error: {e}");
                                    break;
                                }
                            }
                        }
                    }
                    Ok(Err(err)) => {
                        let err_msg =
                            json!({"type": "error", "message": err.to_string()}).to_string();
                        if let Err(e) = write_ws_text(reader.get_mut(), &err_msg) {
                            disconnect_reason = format!("write_step_err_error: {e}");
                            break;
                        }
                    }
                    Err(_) => {
                        disconnect_reason = "worker_reply_closed".to_string();
                        break;
                    }
                }
            }
        }
    }

    eprintln!("[serve-p1a ws#{my_epoch}] DISCONNECTED reason={disconnect_reason}");
    state.event_logger.log(
        my_epoch,
        "disconnected",
        json!({"reason": disconnect_reason}),
    );
}

fn handle_client(stream: TcpStream, state: Arc<P1aServerState>) {
    let _ = stream.set_read_timeout(Some(HTTP_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HTTP_TIMEOUT));
    let mut reader = BufReader::new(stream);

    let req = match read_http_head(&mut reader) {
        Ok(Some(req)) => req,
        Ok(None) => return,
        Err(err) => {
            let _ = write_json_response(
                reader.get_mut(),
                400,
                "Bad Request",
                &json!({ "ok": false, "error": err.to_string() }),
            );
            return;
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            let _ = write_http_response(
                reader.get_mut(),
                200,
                "OK",
                "text/html; charset=utf-8",
                "no-cache",
                P1A_UI_HTML.as_bytes(),
            );
        }
        ("GET", "/api/health") => {
            let payload = build_health_payload(&state);
            let _ = write_json_response(reader.get_mut(), 200, "OK", &payload);
        }
        ("GET", "/ws") => {
            let is_ws = req
                .headers
                .get("upgrade")
                .map(|v| v.eq_ignore_ascii_case("websocket"))
                .unwrap_or(false);
            let Some(ws_key) = req.headers.get("sec-websocket-key").cloned() else {
                let _ = write_json_response(
                    reader.get_mut(),
                    400,
                    "Bad Request",
                    &json!({ "ok": false, "error": "missing Sec-WebSocket-Key header" }),
                );
                return;
            };
            if !is_ws {
                let _ = write_json_response(
                    reader.get_mut(),
                    426,
                    "Upgrade Required",
                    &json!({ "ok": false, "error": "expected Upgrade: websocket" }),
                );
                return;
            }
            handle_ws_session(reader, state, &ws_key);
        }
        ("OPTIONS", _) => {
            let _ = write_http_response(
                reader.get_mut(),
                204,
                "No Content",
                "text/plain",
                "no-store",
                b"",
            );
        }
        _ => {
            let _ = write_json_response(
                reader.get_mut(),
                404,
                "Not Found",
                &json!({ "ok": false, "error": format!("route not found: {} {}", req.method, req.path) }),
            );
        }
    }
}

/// Loads static-merged `V14c` + `P1aGatesV2` on a dedicated serialized GPU worker thread,
/// runs Metal/Codec warmup, prints `READY http://<host>:<port>`, and serves the real-time
/// WebSocket + Browser AEC voice console indefinitely.
pub fn serve_p1a(config: P1aServerConfig) -> Result<()> {
    let event_logger = Arc::new(EventLogger::open(config.log_file.clone())?);
    let runtime_stats = Arc::new(Mutex::new(LiveSessionRuntimeStats::default()));
    let worker_stats = Arc::clone(&runtime_stats);

    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<ReadyMetadata>>(1);

    let worker_model_dir = config.model_dir.clone();
    let worker_gates_path = config.gates_path.clone();
    let worker_precision = config.precision;
    let worker_device = config.device.clone();
    let worker_policy = config.policy;
    let worker_temp = config.audio_temperature;
    let worker_audio_rep_penalty = config.audio_repetition_penalty;
    let worker_audio_rep_window = config.audio_repetition_window;
    let worker_text_rep_penalty = config.text_repetition_penalty;
    let worker_speak_mode = config.speak_mode;
    let worker_clause_cfg = config.clause_audio_config;
    let worker_mic_cfg = config.live_mic_conditioner;
    let worker_seed = config.seed;

    thread::Builder::new()
        .name("lfm3-duplex-p1a-gpu".into())
        .spawn(move || {
            let load_t0 = Instant::now();
            eprintln!(
                "[lfm3-duplex serve-p1a] Loading model={} gates={} ({worker_precision:?}, device={worker_device:?}, policy={worker_policy})",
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
            engine.set_audio_temperature(worker_temp);
            engine.set_audio_repetition_penalty(worker_audio_rep_penalty);
            engine.set_audio_repetition_window(worker_audio_rep_window);
            engine.set_text_repetition_penalty(worker_text_rep_penalty);
            engine.set_speak_mode(worker_speak_mode);
            engine.set_clause_audio_config(worker_clause_cfg);
            eprintln!(
                "[lfm3-duplex serve-p1a] Loaded in {:.2}s (speak_mode={}, barge_enc_dim={}, tau_speak={:.2}, tau_bc={:.2}, tau_barge={:.2}, audio_rep={:.2}/{}, text_rep={:.2})",
                load_t0.elapsed().as_secs_f64(),
                engine.speak_mode().as_str(),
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
                audio_temperature: worker_temp,
                audio_rep_penalty: engine.gate_config().audio_repetition_penalty,
                audio_rep_window: engine.gate_config().audio_repetition_window,
                text_rep_penalty: engine.gate_config().text_repetition_penalty,
                first_clause_max_chars: engine.clause_audio_config().first_clause_max_chars,
                clause_max_chars: engine.clause_audio_config().clause_max_chars,
                speak_mode: engine.speak_mode(),
            };

            let mut session = match LiveP1aSession::new(engine, worker_seed, worker_temp) {
                Ok(mut s) => {
                    s.set_live_mic_conditioner_config(worker_mic_cfg);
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

            while let Ok(cmd) = cmd_rx.recv() {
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
                }
            }
        })
        .map_err(|e| DuplexError::Protocol(format!("spawn P1a GPU worker thread: {e}")))?;

    let ready = ready_rx.recv().map_err(|_| {
        DuplexError::Protocol("P1a GPU worker exited before becoming ready".into())
    })??;

    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| DuplexError::Protocol(format!("bind {bind_addr}: {e}")))?;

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

    let active_conns = Arc::new(AtomicUsize::new(0));
    let state = Arc::new(P1aServerState {
        model_name,
        gates_name,
        backend_label: config.backend_label,
        precision_label: format!("{:?}", config.precision).to_lowercase(),
        loop_depth: ready.loop_depth,
        barge_enc_dim: ready.barge_enc_dim,
        tau_speak: ready.tau_speak,
        tau_bc: ready.tau_bc,
        tau_barge: ready.tau_barge,
        default_audio_temperature: ready.audio_temperature,
        audio_rep_penalty: ready.audio_rep_penalty,
        audio_rep_window: ready.audio_rep_window,
        text_rep_penalty: ready.text_rep_penalty,
        first_clause_max_chars: ready.first_clause_max_chars,
        clause_max_chars: ready.clause_max_chars,
        speak_mode: ready.speak_mode,
        live_mic_conditioner_enabled: config.live_mic_conditioner.enabled,
        default_seed: config.seed,
        active_ws_epoch: AtomicU64::new(0),
        active_connections: Arc::clone(&active_conns),
        runtime_stats,
        event_logger,
        worker_tx: cmd_tx,
    });

    eprintln!(
        "[lfm3-duplex serve-p1a] Ready (loop_depth={}, audio_temperature={:.2}, log_file={:?}, ws=ws://{}:{}/ws)",
        ready.loop_depth,
        ready.audio_temperature,
        state.event_logger.path_string(),
        config.host,
        config.port,
    );
    println!("READY http://{}:{}", config.host, config.port);
    let _ = std::io::stdout().flush();

    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[lfm3-duplex serve-p1a] accept error: {err}");
                continue;
            }
        };
        let prev = active_conns.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_CONCURRENT_CONNS {
            active_conns.fetch_sub(1, Ordering::AcqRel);
            let mut s = stream;
            let _ = write_json_response(
                &mut s,
                503,
                "Service Unavailable",
                &json!({ "ok": false, "error": "too many concurrent connections" }),
            );
            continue;
        }
        let conn_guard = ActiveConnGuard {
            counter: Arc::clone(&active_conns),
        };
        let state_clone = Arc::clone(&state);
        thread::spawn(move || {
            let _guard = conn_guard;
            handle_client(stream, state_clone);
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn rfc6455_websocket_accept_key_matches_official_vector() {
        // RFC 6455 Section 1.3 official example vector.
        assert_eq!(
            ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn ws_frame_roundtrip_handles_masked_client_and_server_frames() {
        // 1. Server-to-client unmasked text + 16-bit binary frame (5,120 bytes = 160 ms PCM)
        let mut wire = Vec::new();
        write_ws_text(&mut wire, "{\"type\":\"ready\"}").unwrap();
        let pcm_bytes = vec![0x2Au8; 5120];
        write_ws_binary(&mut wire, &pcm_bytes).unwrap();
        write_ws_pong(&mut wire, b"ok").unwrap();
        write_ws_close(&mut wire).unwrap();

        let mut cur = Cursor::new(wire);
        assert_eq!(
            read_ws_message(&mut cur).unwrap(),
            Some(WsMessage::Text("{\"type\":\"ready\"}".into()))
        );
        assert_eq!(
            read_ws_message(&mut cur).unwrap(),
            Some(WsMessage::Binary(pcm_bytes))
        );
        assert_eq!(
            read_ws_message(&mut cur).unwrap(),
            Some(WsMessage::Pong(b"ok".to_vec()))
        );
        assert_eq!(read_ws_message(&mut cur).unwrap(), Some(WsMessage::Close));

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
            read_ws_message(&mut cur2).unwrap(),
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

        let (tx, _rx) = mpsc::channel();
        let stats = Arc::new(Mutex::new(LiveSessionRuntimeStats {
            session_state: crate::live_session::P1aLiveState::Speaking,
            completed_turns: 3,
            echo_suppressed_total: 4,
            barge_in_total: 1,
            kv_compacted_total: 2,
        }));
        let state = P1aServerState {
            model_name: "v19_merged_model".into(),
            gates_name: "gates.safetensors".into(),
            backend_label: "metal".into(),
            precision_label: "f16".into(),
            loop_depth: 1,
            barge_enc_dim: 2048,
            tau_speak: 0.48,
            tau_bc: 0.52,
            tau_barge: 0.60,
            default_audio_temperature: 0.4,
            audio_rep_penalty: 1.2,
            audio_rep_window: 64,
            text_rep_penalty: 1.1,
            first_clause_max_chars: 16,
            clause_max_chars: 24,
            speak_mode: SpeakMode::ClauseAudio,
            live_mic_conditioner_enabled: true,
            default_seed: 20_261_225,
            active_ws_epoch: AtomicU64::new(1),
            active_connections: Arc::new(AtomicUsize::new(2)),
            runtime_stats: stats,
            event_logger: logger,
            worker_tx: tx,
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
}
