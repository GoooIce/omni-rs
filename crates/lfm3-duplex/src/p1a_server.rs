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
    collections::VecDeque,
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use burn::tensor::Device;
use serde_json::{Value, json};

pub use crate::http_codec::{pcm_f32_to_le_i16_bytes, pcm_le_i16_bytes_to_f32};
use crate::{
    error::{DuplexError, Result},
    http_codec::{base64_encode, read_http_head, write_http_response, write_json_response},
    live_mic::LiveMicConditionerConfig,
    live_session::{
        LiveP1aChunkOutput, LiveP1aSession, LiveSessionRuntimeStats, LiveUserTranscript,
        P1aLiveState,
    },
    p1a_engine::P1aDuplexEngine,
    p1a_protocol::{P1aClientControl, P1aHealthResponse, P1aServerMessage},
    p1a_run_spec::P1aRunSpec,
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, CHUNK_MS},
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
    pub device: Device,
    pub run_spec: P1aRunSpec,
    pub live_mic_conditioner: LiveMicConditionerConfig,
    pub log_file: Option<PathBuf>,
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

fn write_ws_server_msg<W: Write>(writer: &mut W, msg: &P1aServerMessage) -> std::io::Result<()> {
    let text = msg
        .to_json_string()
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    write_ws_text(writer, &text)
}

/// Narrow session port decoupling RFC 6455 WebSocket & HTTP handling from the underlying
/// inference execution model.
///
/// Production uses [`WorkerP1aSessionPort`] (wrapping the dedicated `lfm3-duplex-p1a-gpu` worker
/// thread and `LiveP1aSession`); weight-free end-to-end protocol tests use
/// [`InMemoryP1aSessionPort`].
pub trait P1aSessionPort: Send + Sync {
    /// Resets the live session to listening state and returns the active `audio_temperature`.
    fn reset(&self, seed: Option<u64>, audio_temperature: Option<f32>) -> Result<f32>;

    /// Updates `audio_temperature` live and returns the applied clamped value.
    fn set_audio_temperature(&self, audio_temperature: f32) -> Result<f32>;

    /// Processes one 160 ms 16 kHz mono PCM chunk.
    fn step_chunk(&self, pcm_16k: Vec<f32>) -> Result<LiveP1aChunkOutput>;

    /// Runs deferred post-turn ASR and optional KV compaction when requested by `step_chunk`.
    fn run_post_turn_asr(&self) -> Result<Option<LiveUserTranscript>>;

    /// Snapshot of runtime observability counters surfaced by `GET /api/health`.
    fn runtime_stats(&self) -> LiveSessionRuntimeStats;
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

/// Production [`P1aSessionPort`] adapter forwarding commands to the serialized GPU worker thread
/// that owns `LiveP1aSession`.
pub struct WorkerP1aSessionPort {
    worker_tx: Mutex<mpsc::Sender<WorkerCmd>>,
    runtime_stats: Arc<Mutex<LiveSessionRuntimeStats>>,
}

impl WorkerP1aSessionPort {
    fn new(
        worker_tx: mpsc::Sender<WorkerCmd>,
        runtime_stats: Arc<Mutex<LiveSessionRuntimeStats>>,
    ) -> Self {
        Self {
            worker_tx: Mutex::new(worker_tx),
            runtime_stats,
        }
    }

    fn send_cmd(&self, cmd: WorkerCmd) -> Result<()> {
        let tx = self
            .worker_tx
            .lock()
            .map_err(|_| DuplexError::Protocol("P1a worker channel lock poisoned".into()))?;
        tx.send(cmd)
            .map_err(|_| DuplexError::Protocol("worker_channel_closed".into()))
    }
}

impl P1aSessionPort for WorkerP1aSessionPort {
    fn reset(&self, seed: Option<u64>, audio_temperature: Option<f32>) -> Result<f32> {
        let (reply, rx) = mpsc::sync_channel(1);
        self.send_cmd(WorkerCmd::Reset {
            seed,
            audio_temperature,
            reply,
        })?;
        rx.recv()
            .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
    }

    fn set_audio_temperature(&self, audio_temperature: f32) -> Result<f32> {
        let (reply, rx) = mpsc::sync_channel(1);
        self.send_cmd(WorkerCmd::SetConfig {
            audio_temperature,
            reply,
        })?;
        rx.recv()
            .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
    }

    fn step_chunk(&self, pcm_16k: Vec<f32>) -> Result<LiveP1aChunkOutput> {
        let (reply, rx) = mpsc::sync_channel(1);
        self.send_cmd(WorkerCmd::StepChunk { pcm_16k, reply })?;
        rx.recv()
            .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
    }

    fn run_post_turn_asr(&self) -> Result<Option<LiveUserTranscript>> {
        let (reply, rx) = mpsc::sync_channel(1);
        self.send_cmd(WorkerCmd::RunPostTurnAsr { reply })?;
        rx.recv()
            .map_err(|_| DuplexError::Protocol("worker_reply_closed".into()))?
    }

    fn runtime_stats(&self) -> LiveSessionRuntimeStats {
        self.runtime_stats.lock().map(|s| *s).unwrap_or_default()
    }
}

#[derive(Default)]
struct InMemorySessionInner {
    audio_temperature: f32,
    next_chunk_index: u64,
    scripted_chunks: VecDeque<Result<LiveP1aChunkOutput>>,
    scripted_asrs: VecDeque<Result<Option<LiveUserTranscript>>>,
    next_reset_error: Option<String>,
    runtime_stats: LiveSessionRuntimeStats,
    reset_calls: Vec<(Option<u64>, Option<f32>)>,
    config_calls: Vec<f32>,
    step_chunk_lens: Vec<usize>,
    asr_call_count: usize,
}

/// Pure in-memory weight-free [`P1aSessionPort`] adapter for deterministic end-to-end loopback
/// tests of the RFC 6455 WebSocket + HTTP `/api/health` protocol without Metal or 2B weights.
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
}

impl P1aSessionPort for InMemoryP1aSessionPort {
    fn reset(&self, seed: Option<u64>, audio_temperature: Option<f32>) -> Result<f32> {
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
        g.runtime_stats.reset();
        Ok(g.audio_temperature)
    }

    fn set_audio_temperature(&self, audio_temperature: f32) -> Result<f32> {
        let mut g = self
            .inner
            .lock()
            .map_err(|_| DuplexError::Protocol("in-memory session mutex poisoned".into()))?;
        g.config_calls.push(audio_temperature);
        if audio_temperature.is_finite() {
            g.audio_temperature = audio_temperature.clamp(0.0, 2.0);
        }
        Ok(g.audio_temperature)
    }

    fn step_chunk(&self, pcm_16k: Vec<f32>) -> Result<LiveP1aChunkOutput> {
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
                kv_compacted: false,
            })
        };
        if let Ok(ref out) = outcome {
            let health_state = if out.state == P1aLiveState::BargeIn {
                P1aLiveState::Listening
            } else {
                out.state
            };
            g.runtime_stats.record_chunk_outcome(
                health_state,
                out.event.as_deref(),
                out.echo_suppressed,
                out.kv_compacted,
            );
        }
        outcome
    }

    fn run_post_turn_asr(&self) -> Result<Option<LiveUserTranscript>> {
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
}

struct P1aServerState {
    meta: P1aServerMetadata,
    active_ws_epoch: AtomicU64,
    active_connections: Arc<AtomicUsize>,
    event_logger: Arc<EventLogger>,
    session: Arc<dyn P1aSessionPort>,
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

fn send_superseded_and_close<W: Write>(writer: &mut W) {
    let notice = P1aServerMessage::superseded(
        "A newer WebSocket session took ownership of the live P1a engine.",
    );
    let _ = write_ws_server_msg(writer, &notice);
    let _ = write_ws_close(writer);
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
    let active_temp = match state.session.reset(
        Some(state.meta.run_spec.seed),
        Some(state.meta.run_spec.audio_temperature),
    ) {
        Ok(t) => t,
        Err(err) => {
            let _ =
                write_ws_server_msg(reader.get_mut(), &P1aServerMessage::error(err.to_string()));
            let _ = write_ws_close(reader.get_mut());
            return;
        }
    };

    let ready_msg = build_ready_message(&state.meta, active_temp, my_epoch);
    if let Err(err) = write_ws_server_msg(reader.get_mut(), &ready_msg) {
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

    let disconnect_reason: String;
    loop {
        if state.active_ws_epoch.load(Ordering::Acquire) != my_epoch {
            send_superseded_and_close(reader.get_mut());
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
            send_superseded_and_close(reader.get_mut());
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
                let parsed: P1aClientControl = match serde_json::from_str(&text) {
                    Ok(v) => v,
                    Err(e) => {
                        let err_msg = P1aServerMessage::error(format!("invalid control JSON: {e}"));
                        if let Err(we) = write_ws_server_msg(reader.get_mut(), &err_msg) {
                            disconnect_reason = format!("write_error_msg: {we}");
                            break;
                        }
                        continue;
                    }
                };
                match parsed {
                    P1aClientControl::Ping { ts } => {
                        if let Err(e) =
                            write_ws_server_msg(reader.get_mut(), &P1aServerMessage::pong(ts))
                        {
                            disconnect_reason = format!("write_pong_json_error: {e}");
                            break;
                        }
                    }
                    P1aClientControl::Reset {
                        seed,
                        audio_temperature,
                    } => match state.session.reset(seed, audio_temperature) {
                        Ok(temp) => {
                            if let Err(e) = write_ws_server_msg(
                                reader.get_mut(),
                                &P1aServerMessage::reset_ok(temp),
                            ) {
                                disconnect_reason = format!("write_reset_ok_error: {e}");
                                break;
                            }
                        }
                        Err(err) => {
                            if let Err(e) = write_ws_server_msg(
                                reader.get_mut(),
                                &P1aServerMessage::error(err.to_string()),
                            ) {
                                disconnect_reason = format!("write_reset_err_error: {e}");
                                break;
                            }
                        }
                    },
                    P1aClientControl::Config { audio_temperature } => {
                        if let Some(temp) = audio_temperature {
                            match state.session.set_audio_temperature(temp) {
                                Ok(applied) => {
                                    if let Err(e) = write_ws_server_msg(
                                        reader.get_mut(),
                                        &P1aServerMessage::config_ok(applied),
                                    ) {
                                        disconnect_reason = format!("write_config_ok_error: {e}");
                                        break;
                                    }
                                }
                                Err(err) => {
                                    if let Err(e) = write_ws_server_msg(
                                        reader.get_mut(),
                                        &P1aServerMessage::error(err.to_string()),
                                    ) {
                                        disconnect_reason = format!("write_config_err_error: {e}");
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            WsMessage::Binary(bytes) => {
                let pcm_16k = match pcm_le_i16_bytes_to_f32(&bytes) {
                    Ok(v) => v,
                    Err(e) => {
                        if let Err(we) = write_ws_server_msg(
                            reader.get_mut(),
                            &P1aServerMessage::error(e.to_string()),
                        ) {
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
                    if let Err(we) = write_ws_server_msg(reader.get_mut(), &err_msg) {
                        disconnect_reason = format!("write_frame_len_err_error: {we}");
                        break;
                    }
                    continue;
                }

                match state.session.step_chunk(pcm_16k) {
                    Ok(out) => {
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
                        let telemetry = P1aServerMessage::from_chunk_output(&out);
                        if let Err(e) = write_ws_server_msg(reader.get_mut(), &telemetry) {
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
                        if out.needs_post_turn_asr
                            && let Ok(Some(tr)) = state.session.run_post_turn_asr()
                        {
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
                            let tr_msg = P1aServerMessage::from_user_transcript(&tr);
                            if let Err(e) = write_ws_server_msg(reader.get_mut(), &tr_msg) {
                                disconnect_reason = format!("write_user_asr_error: {e}");
                                break;
                            }
                        }
                    }
                    Err(err) => {
                        if let Err(e) = write_ws_server_msg(
                            reader.get_mut(),
                            &P1aServerMessage::error(err.to_string()),
                        ) {
                            disconnect_reason = format!("write_step_err_error: {e}");
                            break;
                        }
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

    let req = match read_http_head(&mut reader, MAX_HTTP_HEADER_BYTES) {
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

/// Runs the zero-dependency HTTP/1.1 + RFC 6455 WebSocket accept loop on a bound `TcpListener`
/// over any [`P1aSessionPort`] implementation (production GPU worker or in-memory test adapter).
pub fn serve_p1a_listener(
    listener: TcpListener,
    meta: P1aServerMetadata,
    session: Arc<dyn P1aSessionPort>,
    log_file: Option<PathBuf>,
    shutdown: Option<Arc<AtomicBool>>,
) -> Result<()> {
    let event_logger = Arc::new(EventLogger::open(log_file)?);
    let active_conns = Arc::new(AtomicUsize::new(0));
    let state = Arc::new(P1aServerState {
        meta,
        active_ws_epoch: AtomicU64::new(0),
        active_connections: Arc::clone(&active_conns),
        event_logger,
        session,
    });

    for incoming in listener.incoming() {
        if shutdown
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            break;
        }
        let stream = match incoming {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[lfm3-duplex serve-p1a] accept error: {err}");
                continue;
            }
        };
        if shutdown
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            break;
        }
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

/// Loads static-merged `V14c` + `P1aGatesV2` on a dedicated serialized GPU worker thread,
/// runs Metal/Codec warmup, prints `READY http://<host>:<port>`, and serves the real-time
/// WebSocket + Browser AEC voice console indefinitely.
pub fn serve_p1a(config: P1aServerConfig) -> Result<()> {
    config.run_spec.validate()?;
    let worker_policy = config.run_spec.front_model_policy()?;

    let runtime_stats = Arc::new(Mutex::new(LiveSessionRuntimeStats::default()));
    let worker_stats = Arc::clone(&runtime_stats);

    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<ReadyMetadata>>(1);

    let worker_model_dir = config.model_dir.clone();
    let worker_gates_path = config.gates_path.clone();
    let worker_device = config.device.clone();
    let worker_run_spec = config.run_spec;
    let worker_mic_cfg = config.live_mic_conditioner;

    thread::Builder::new()
        .name("lfm3-duplex-p1a-gpu".into())
        .spawn(move || {
            let worker_precision = worker_run_spec.precision_value();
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
            if let Err(err) = engine.apply_run_spec(&worker_run_spec) {
                let _ = ready_tx.send(Err(err));
                return;
            }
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

            let effective_spec = engine.effective_run_spec(&worker_run_spec);
            let meta = ReadyMetadata {
                loop_depth: engine.guard().loop_depth,
                barge_enc_dim: engine.gate_config().enc_hidden_dim,
                tau_speak: engine.gate_config().tau_speak,
                tau_bc: engine.gate_config().tau_bc,
                tau_barge: engine.gate_config().tau_barge,
                run_spec: effective_spec,
            };

            let mut session = match LiveP1aSession::new(
                engine,
                effective_spec.seed,
                effective_spec.audio_temperature,
            ) {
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

    let meta = P1aServerMetadata {
        model_name,
        gates_name,
        loop_depth: ready.loop_depth,
        barge_enc_dim: ready.barge_enc_dim,
        tau_speak: ready.tau_speak,
        tau_bc: ready.tau_bc,
        tau_barge: ready.tau_barge,
        run_spec: ready.run_spec,
        live_mic_conditioner_enabled: config.live_mic_conditioner.enabled,
    };
    let session: Arc<dyn P1aSessionPort> =
        Arc::new(WorkerP1aSessionPort::new(cmd_tx, runtime_stats));

    eprintln!(
        "[lfm3-duplex serve-p1a] Ready (loop_depth={}, audio_temperature={:.2}, log_file={:?}, ws=ws://{}:{}/ws)",
        ready.loop_depth,
        ready.run_spec.audio_temperature,
        config.log_file.as_ref().map(|p| p.display().to_string()),
        config.host,
        config.port,
    );
    println!("READY http://{}:{}", config.host, config.port);
    let _ = std::io::stdout().flush();

    serve_p1a_listener(listener, meta, session, config.log_file, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        clause_audio::SpeakMode,
        p1a_run_spec::{P1aBackend, P1aPrecision},
    };
    use std::{collections::BTreeSet, io::Cursor};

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

        let session = Arc::new(InMemoryP1aSessionPort::new(0.4));
        session.set_runtime_stats(LiveSessionRuntimeStats {
            session_state: P1aLiveState::Speaking,
            completed_turns: 3,
            echo_suppressed_total: 4,
            barge_in_total: 1,
            kv_compacted_total: 2,
        });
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
            },
            active_ws_epoch: AtomicU64::new(1),
            active_connections: Arc::new(AtomicUsize::new(2)),
            event_logger: logger,
            session,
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
            },
            live_mic_conditioner_enabled: true,
        };
        let state = P1aServerState {
            meta: meta.clone(),
            active_ws_epoch: AtomicU64::new(1),
            active_connections: Arc::new(AtomicUsize::new(1)),
            event_logger: Arc::new(EventLogger::open(None).unwrap()),
            session: Arc::new(InMemoryP1aSessionPort::new(0.45)),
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
        ]
        .into_iter()
        .collect();
        assert_eq!(health_keys, expected_health_keys);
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
            log_file: None,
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
            read_ws_message(&mut self.reader).unwrap()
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
            kv_compacted: false,
        }));
        port.push_asr_outcome(Ok(Some(LiveUserTranscript {
            turn_id: 1,
            text: "请问今天天气".into(),
            asr_ms: 62.5,
            interrupted: false,
            kv_compacted: true,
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
            } => {
                assert_eq!(turn_id, 1);
                assert_eq!(text, "请问今天天气");
                assert!((asr_ms - 62.5).abs() < 1e-6);
                assert!(!interrupted);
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

        // Client 2 takes ownership of the live session (epoch -> 2).
        let mut client2 = TestWsClient::connect(server.addr, "BBBBBBBBBBBBBBBBBBBBBB==");
        match client2.recv_server_msg() {
            P1aServerMessage::Ready { session_epoch, .. } => assert_eq!(session_epoch, 2),
            other => panic!("expected client2 Ready, got {other:?}"),
        }

        // Any subsequent activity on Client 1 immediately yields `superseded` + WS Close.
        client1.send_control(&P1aClientControl::Ping { ts: Some(json!(1)) });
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
}
