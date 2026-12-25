//! Zero-dependency local HTTP/1.1 demo server for interactive real-time 160 ms Chinese
//! full-duplex `LFM3-Omni-2B` inference (`lfm3-duplex demo`).
//!
//! All Metal/CPU inference runs strictly serialized on one dedicated worker thread owning a
//! single `LiveDuplexSession`, while lightweight HTTP handler threads parse requests, serve
//! static HTML/preset WAVs, and forward chunk/reset commands over `std::sync::mpsc`.

use std::{
    collections::HashMap,
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use burn::tensor::Device;
use omni_lfm3::Precision;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    engine::{
        ChunkDecisionKind, DuplexEngineConfig, Lfm3DuplexEngine, LiveChunkOutput,
        LiveDuplexSession, LiveSessionStats, load_episodes_jsonl,
    },
    error::{DuplexError, Result},
    protocol::{
        AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, CHUNK_MS,
        ExternalPayload, PayloadSource, PayloadStatus,
    },
};

const DEMO_HTML: &str = include_str!("demo.html");
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONCURRENT_CONNS: usize = 32;
const IO_TIMEOUT: Duration = Duration::from_secs(15);

/// Curated held-out scenarios exposed for one-click real-audio replay when `--dataset-dir`
/// contains `test.jsonl`.
const CURATED_PRESETS: [(&str, &str, &str); 4] = [
    (
        "test_compaction_resume_000",
        "记忆召回（门锁密码）",
        "预载压缩上下文，实时语音追问门锁临时密码与退房时间",
    ),
    (
        "test_barge_in_000",
        "插话打断",
        "助手回答千兆宽带布网途中，用户实时插话改问无线中继位置",
    ),
    (
        "test_async_delegation_000",
        "异步委托（查酒店）",
        "边聊边触发后台检索，动态回注 Partial 初筛与 Final 最终结论",
    ),
    (
        "test_backchannel_000",
        "自然附和",
        "用户连续讲述环太湖骑行准备，模型在倾听中插入自然短附和",
    ),
];

/// Configuration for launching the local live duplex demo server.
#[derive(Clone, Debug)]
pub struct DemoServerConfig {
    pub model_dir: PathBuf,
    pub host: String,
    pub port: u16,
    pub backend_label: String,
    pub precision: Precision,
    pub device: Device,
    pub engine_config: DuplexEngineConfig,
    pub dataset_dir: Option<PathBuf>,
}

/// Scheduled per-chunk input injection attached to a real held-out replay preset.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PresetScheduledEvent {
    /// 0-based chunk position aligned to `wav[chunk_pos * 2560 .. (chunk_pos + 1) * 2560]`.
    pub chunk_pos: usize,
    pub chunk_index: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_text: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external_payloads: Vec<ExternalPayload>,
}

/// Public summary metadata returned in `/api/health`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DemoPresetSummary {
    pub id: String,
    pub label: String,
    pub subtitle: String,
    pub family: String,
    pub num_chunks: usize,
    pub duration_ms: usize,
    pub has_compacted_summary: bool,
    pub scheduled_payload_count: usize,
    pub wav_url: String,
}

/// Full replay metadata returned by `/api/presets` and `/api/preset/:id`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DemoPreset {
    pub id: String,
    pub label: String,
    pub subtitle: String,
    pub family: String,
    pub num_chunks: usize,
    pub duration_ms: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compacted_summary: Option<String>,
    pub scheduled_events: Vec<PresetScheduledEvent>,
    pub wav_url: String,
    #[serde(skip)]
    pub wav_path: PathBuf,
}

impl DemoPreset {
    pub fn summary(&self) -> DemoPresetSummary {
        let scheduled_payload_count = self
            .scheduled_events
            .iter()
            .map(|e| e.external_payloads.len())
            .sum();
        DemoPresetSummary {
            id: self.id.clone(),
            label: self.label.clone(),
            subtitle: self.subtitle.clone(),
            family: self.family.clone(),
            num_chunks: self.num_chunks,
            duration_ms: self.duration_ms,
            has_compacted_summary: self.compacted_summary.is_some(),
            scheduled_payload_count,
            wav_url: self.wav_url.clone(),
        }
    }
}

/// Loads up to 4 curated held-out presets from `<dataset_dir>/test.jsonl` when present.
pub fn load_demo_presets(dataset_dir: &Path) -> Result<Vec<DemoPreset>> {
    let jsonl_path = dataset_dir.join("test.jsonl");
    if !jsonl_path.is_file() {
        return Ok(Vec::new());
    }
    let episodes = load_episodes_jsonl(&jsonl_path)?;
    let by_id: HashMap<&str, _> = episodes
        .iter()
        .map(|ep| (ep.episode_id.as_str(), ep))
        .collect();

    let mut presets = Vec::new();
    for (id, label, subtitle) in CURATED_PRESETS {
        let Some(ep) = by_id.get(id) else {
            continue;
        };
        let Some(wav_rel) = ep.audio_in_wav.as_deref() else {
            continue;
        };
        let wav_path = dataset_dir.join(wav_rel);
        if !wav_path.is_file() {
            continue;
        }
        let compacted_joined = ep
            .compacted_segments
            .iter()
            .map(|s| s.rendered_summary.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        let compacted_summary = (!compacted_joined.is_empty()).then_some(compacted_joined);

        let mut scheduled_events = Vec::new();
        for (chunk_pos, ch) in ep.chunks.iter().enumerate() {
            let user_text = ch
                .input
                .user_text
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let external_payloads = ch.input.external_payloads.clone();
            if user_text.is_some() || !external_payloads.is_empty() {
                scheduled_events.push(PresetScheduledEvent {
                    chunk_pos,
                    chunk_index: ch.chunk_index,
                    user_text,
                    external_payloads,
                });
            }
        }

        let num_chunks = ep.chunks.len();
        presets.push(DemoPreset {
            id: ep.episode_id.clone(),
            label: label.to_string(),
            subtitle: subtitle.to_string(),
            family: ep.family.clone(),
            num_chunks,
            duration_ms: num_chunks * (CHUNK_MS as usize),
            compacted_summary,
            scheduled_events,
            wav_url: format!("/api/preset/{}/wav", ep.episode_id),
            wav_path,
        });
    }
    Ok(presets)
}

/// Request payload for `POST /api/session/reset`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ResetRequest {
    #[serde(default)]
    pub compacted_summary: Option<String>,
    #[serde(default)]
    pub seed: Option<u64>,
}

/// Ergonomic JSON DTO for an external payload injected via `POST /api/chunk`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DemoExternalPayloadInput {
    pub task_id: String,
    #[serde(default = "default_payload_source")]
    pub source: PayloadSource,
    pub status: PayloadStatus,
    #[serde(default = "default_payload_sequence")]
    pub sequence: u64,
    pub content: String,
    #[serde(default)]
    pub structured: Option<Value>,
}

fn default_payload_source() -> PayloadSource {
    PayloadSource::Tool
}

fn default_payload_sequence() -> u64 {
    1
}

impl From<DemoExternalPayloadInput> for ExternalPayload {
    fn from(value: DemoExternalPayloadInput) -> Self {
        Self {
            task_id: value.task_id,
            source: value.source,
            status: value.status,
            sequence: value.sequence,
            content: value.content,
            structured: value.structured,
        }
    }
}

/// Request payload for `POST /api/chunk`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ChunkRequest {
    #[serde(default)]
    pub pcm_i16_b64: Option<String>,
    #[serde(default)]
    pub user_text: Option<String>,
    #[serde(default)]
    pub external_payloads: Vec<DemoExternalPayloadInput>,
}

/// Response payload for `POST /api/chunk`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChunkResponse {
    pub chunk_index: u64,
    pub decision: ChunkDecisionKind,
    pub spoken_text: String,
    pub background_actions: Vec<Value>,
    pub latency_ms: f64,
    pub audio_i16_b64: Option<String>,
    pub audio_tail_i16_b64: Option<String>,
    pub audio_samples: usize,
    pub stats: LiveSessionStats,
}

/// Parsed HTTP/1.1 request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard RFC 4648 base64 encoder with `=` padding (zero external dependencies).
pub fn base64_encode(input: &[u8]) -> String {
    if input.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(B64_TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn b64_val(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Standard RFC 4648 base64 decoder (ignores ASCII whitespace, rejects invalid bytes/lengths).
pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err(DuplexError::Protocol(format!(
            "invalid base64 length {} (must be a multiple of 4)",
            clean.len()
        )));
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    let (quads, _) = clean.as_chunks::<4>();
    for (idx, quad) in quads.iter().enumerate() {
        let is_last = (idx + 1) * 4 == clean.len();
        let pad = quad.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || (pad > 0 && !is_last) {
            return Err(DuplexError::Protocol("invalid base64 padding".into()));
        }
        let a = b64_val(quad[0])
            .ok_or_else(|| DuplexError::Protocol("invalid base64 character".into()))?;
        let b = b64_val(quad[1])
            .ok_or_else(|| DuplexError::Protocol("invalid base64 character".into()))?;
        let c = if quad[2] == b'=' {
            0
        } else {
            b64_val(quad[2])
                .ok_or_else(|| DuplexError::Protocol("invalid base64 character".into()))?
        };
        let d = if quad[3] == b'=' {
            0
        } else {
            b64_val(quad[3])
                .ok_or_else(|| DuplexError::Protocol("invalid base64 character".into()))?
        };
        let triple =
            (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
        out.push(((triple >> 16) & 0xFF) as u8);
        if pad < 2 {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if pad == 0 {
            out.push((triple & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Quantizes mono `f32` PCM (`[-1.0, 1.0]`) into little-endian signed 16-bit PCM base64.
pub fn pcm_f32_to_i16_b64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32_767.0).round() as i16;
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    base64_encode(&bytes)
}

/// Decodes little-endian signed 16-bit PCM base64 into normalized `f32` samples (`[-1.0, 1.0]`).
pub fn pcm_i16_b64_to_f32(b64: &str) -> Result<Vec<f32>> {
    let bytes = base64_decode(b64)?;
    if !bytes.len().is_multiple_of(2) {
        return Err(DuplexError::Audio(format!(
            "PCM int16 payload must have an even byte count, got {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let (pairs, _) = bytes.as_chunks::<2>();
    for pair in pairs {
        let v = i16::from_le_bytes(*pair);
        out.push(f32::from(v) / 32_768.0);
    }
    Ok(out)
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// Parses one HTTP/1.1 request (request line, headers, and exact `Content-Length` body).
/// Returns `Ok(None)` when the peer cleanly closes before sending any bytes.
pub fn read_http_request<R: Read>(reader: &mut R) -> Result<Option<HttpRequest>> {
    let mut raw = Vec::with_capacity(1024);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_header_end(&raw) {
            break pos;
        }
        if raw.len() > MAX_HEADER_BYTES {
            return Err(DuplexError::Protocol(
                "HTTP headers exceed 64 KiB cap".into(),
            ));
        }
        let n = reader
            .read(&mut chunk)
            .map_err(|e| DuplexError::Protocol(format!("HTTP read failed: {e}")))?;
        if n == 0 {
            if raw.is_empty() {
                return Ok(None);
            }
            return Err(DuplexError::Protocol(
                "unexpected EOF while reading HTTP headers".into(),
            ));
        }
        raw.extend_from_slice(&chunk[..n]);
    };

    let header_str = std::str::from_utf8(&raw[..header_end])
        .map_err(|e| DuplexError::Protocol(format!("non-UTF-8 HTTP headers: {e}")))?;
    let mut lines = header_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| DuplexError::Protocol("missing HTTP request line".into()))?;
    let mut req_parts = request_line.split_whitespace();
    let method = req_parts
        .next()
        .ok_or_else(|| DuplexError::Protocol("missing HTTP method".into()))?
        .to_string();
    let raw_target = req_parts
        .next()
        .ok_or_else(|| DuplexError::Protocol("missing HTTP path".into()))?;
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_length: usize = match headers.get("content-length") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|e| DuplexError::Protocol(format!("invalid Content-Length '{v}': {e}")))?,
        None => 0,
    };
    if content_length > MAX_BODY_BYTES {
        return Err(DuplexError::Protocol(format!(
            "HTTP body length {content_length} exceeds {} byte cap",
            MAX_BODY_BYTES
        )));
    }

    let body_start = header_end + 4;
    let mut body = Vec::with_capacity(content_length);
    let already = raw.len().saturating_sub(body_start);
    let take_prefix = already.min(content_length);
    body.extend_from_slice(&raw[body_start..body_start + take_prefix]);
    if body.len() < content_length {
        let remaining = content_length - body.len();
        let prev_len = body.len();
        body.resize(prev_len + remaining, 0);
        reader
            .read_exact(&mut body[prev_len..])
            .map_err(|e| DuplexError::Protocol(format!("read HTTP body: {e}")))?;
    }

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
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

enum WorkerCmd {
    Reset {
        compacted_summary: Option<String>,
        seed: Option<u64>,
        reply: mpsc::SyncSender<Result<()>>,
    },
    StepChunk {
        pcm_16k: Vec<f32>,
        user_text: Option<String>,
        external_payloads: Vec<ExternalPayload>,
        reply: mpsc::SyncSender<Result<LiveChunkOutput>>,
    },
}

struct ReadyMetadata {
    layout: String,
    max_text_tokens: usize,
    loop_depth: usize,
}

struct ServerState {
    model_name: String,
    backend_label: String,
    precision_label: String,
    layout: String,
    max_text_tokens: usize,
    presets: Vec<DemoPreset>,
    presets_by_id: HashMap<String, usize>,
    worker_tx: mpsc::Sender<WorkerCmd>,
}

struct ActiveConnGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn handle_client(mut stream: TcpStream, state: Arc<ServerState>) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

    let req = match read_http_request(&mut stream) {
        Ok(Some(req)) => req,
        Ok(None) => return,
        Err(err) => {
            let _ = write_json_response(
                &mut stream,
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
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                "no-cache",
                DEMO_HTML.as_bytes(),
            );
        }
        ("GET", "/api/health") => {
            let preset_summaries: Vec<DemoPresetSummary> =
                state.presets.iter().map(DemoPreset::summary).collect();
            let _ = write_json_response(
                &mut stream,
                200,
                "OK",
                &json!({
                    "ok": true,
                    "model": state.model_name,
                    "backend": state.backend_label,
                    "precision": state.precision_label,
                    "layout": state.layout,
                    "max_text_tokens": state.max_text_tokens,
                    "chunk_ms": CHUNK_MS,
                    "audio_in_rate": AUDIO_IN_SAMPLE_RATE,
                    "audio_out_rate": AUDIO_OUT_SAMPLE_RATE,
                    "audio_in_samples_per_chunk": AUDIO_IN_SAMPLES_PER_CHUNK,
                    "presets": preset_summaries,
                }),
            );
        }
        ("GET", "/api/presets") => {
            let _ = write_json_response(
                &mut stream,
                200,
                "OK",
                &json!({ "ok": true, "presets": state.presets }),
            );
        }
        ("GET", path) if path.starts_with("/api/preset/") => {
            let rest = &path["/api/preset/".len()..];
            if let Some(id) = rest.strip_suffix("/wav") {
                if let Some(&idx) = state.presets_by_id.get(id) {
                    match fs::read(&state.presets[idx].wav_path) {
                        Ok(bytes) => {
                            let _ = write_http_response(
                                &mut stream,
                                200,
                                "OK",
                                "audio/wav",
                                "no-cache",
                                &bytes,
                            );
                        }
                        Err(err) => {
                            let _ = write_json_response(
                                &mut stream,
                                500,
                                "Internal Server Error",
                                &json!({ "ok": false, "error": format!("read wav failed: {err}") }),
                            );
                        }
                    }
                } else {
                    let _ = write_json_response(
                        &mut stream,
                        404,
                        "Not Found",
                        &json!({ "ok": false, "error": format!("unknown preset '{id}'") }),
                    );
                }
            } else if let Some(&idx) = state.presets_by_id.get(rest) {
                let payload = serde_json::to_value(&state.presets[idx]).unwrap_or(Value::Null);
                let _ = write_json_response(&mut stream, 200, "OK", &payload);
            } else {
                let _ = write_json_response(
                    &mut stream,
                    404,
                    "Not Found",
                    &json!({ "ok": false, "error": format!("unknown preset '{rest}'") }),
                );
            }
        }
        ("POST", "/api/session/reset") => {
            let parsed: ResetRequest = if req.body.is_empty() {
                ResetRequest::default()
            } else {
                match serde_json::from_slice(&req.body) {
                    Ok(v) => v,
                    Err(err) => {
                        let _ = write_json_response(
                            &mut stream,
                            400,
                            "Bad Request",
                            &json!({ "ok": false, "error": format!("invalid JSON: {err}") }),
                        );
                        return;
                    }
                }
            };
            let summary_echo = parsed
                .compacted_summary
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if state
                .worker_tx
                .send(WorkerCmd::Reset {
                    compacted_summary: summary_echo.clone(),
                    seed: parsed.seed,
                    reply: reply_tx,
                })
                .is_err()
            {
                let _ = write_json_response(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    &json!({ "ok": false, "error": "GPU worker offline" }),
                );
                return;
            }
            match reply_rx.recv() {
                Ok(Ok(())) => {
                    let _ = write_json_response(
                        &mut stream,
                        200,
                        "OK",
                        &json!({ "ok": true, "compacted_summary": summary_echo }),
                    );
                }
                Ok(Err(err)) => {
                    let _ = write_json_response(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &json!({ "ok": false, "error": err.to_string() }),
                    );
                }
                Err(_) => {
                    let _ = write_json_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        &json!({ "ok": false, "error": "GPU worker dropped reply" }),
                    );
                }
            }
        }
        ("POST", "/api/chunk") => {
            let parsed: ChunkRequest = if req.body.is_empty() {
                ChunkRequest::default()
            } else {
                match serde_json::from_slice(&req.body) {
                    Ok(v) => v,
                    Err(err) => {
                        let _ = write_json_response(
                            &mut stream,
                            400,
                            "Bad Request",
                            &json!({ "ok": false, "error": format!("invalid JSON: {err}") }),
                        );
                        return;
                    }
                }
            };
            let pcm_16k = match parsed.pcm_i16_b64.as_deref() {
                Some(b64) if !b64.trim().is_empty() => match pcm_i16_b64_to_f32(b64) {
                    Ok(pcm) => pcm,
                    Err(err) => {
                        let _ = write_json_response(
                            &mut stream,
                            400,
                            "Bad Request",
                            &json!({ "ok": false, "error": err.to_string() }),
                        );
                        return;
                    }
                },
                _ => vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
            };
            if pcm_16k.len() > AUDIO_IN_SAMPLES_PER_CHUNK {
                let _ = write_json_response(
                    &mut stream,
                    400,
                    "Bad Request",
                    &json!({
                        "ok": false,
                        "error": format!(
                            "pcm_i16_b64 decoded {} samples, exceeding 160 ms max ({})",
                            pcm_16k.len(),
                            AUDIO_IN_SAMPLES_PER_CHUNK
                        )
                    }),
                );
                return;
            }
            let external_payloads: Vec<ExternalPayload> = parsed
                .external_payloads
                .into_iter()
                .map(ExternalPayload::from)
                .collect();

            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if state
                .worker_tx
                .send(WorkerCmd::StepChunk {
                    pcm_16k,
                    user_text: parsed.user_text,
                    external_payloads,
                    reply: reply_tx,
                })
                .is_err()
            {
                let _ = write_json_response(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    &json!({ "ok": false, "error": "GPU worker offline" }),
                );
                return;
            }
            match reply_rx.recv() {
                Ok(Ok(out)) => {
                    let audio_samples = out.audio_pcm_24k.as_ref().map_or(0, Vec::len);
                    let resp = ChunkResponse {
                        chunk_index: out.chunk_index,
                        decision: out.decision,
                        spoken_text: out.spoken_text,
                        background_actions: out.background_actions,
                        latency_ms: out.latency_ms,
                        audio_i16_b64: out.audio_pcm_24k.as_deref().map(pcm_f32_to_i16_b64),
                        audio_tail_i16_b64: out
                            .audio_tail_pcm_24k
                            .as_deref()
                            .map(pcm_f32_to_i16_b64),
                        audio_samples,
                        stats: out.stats,
                    };
                    let payload = serde_json::to_value(&resp).unwrap_or(Value::Null);
                    let _ = write_json_response(&mut stream, 200, "OK", &payload);
                }
                Ok(Err(err)) => {
                    let _ = write_json_response(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &json!({ "ok": false, "error": err.to_string() }),
                    );
                }
                Err(_) => {
                    let _ = write_json_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        &json!({ "ok": false, "error": "GPU worker dropped reply" }),
                    );
                }
            }
        }
        ("OPTIONS", _) => {
            let _ = write_http_response(
                &mut stream,
                204,
                "No Content",
                "text/plain",
                "no-store",
                b"",
            );
        }
        _ => {
            let _ = write_json_response(
                &mut stream,
                404,
                "Not Found",
                &json!({ "ok": false, "error": format!("route not found: {} {}", req.method, req.path) }),
            );
        }
    }
}

/// Loads the model on a dedicated GPU worker thread, runs warmup, prints `READY http://<host>:<port>`,
/// and serves the interactive live duplex web demo indefinitely.
pub fn serve_demo(config: DemoServerConfig) -> Result<()> {
    let presets = match config.dataset_dir.as_deref() {
        Some(dir) => load_demo_presets(dir)?,
        None => Vec::new(),
    };
    let presets_by_id: HashMap<String, usize> = presets
        .iter()
        .enumerate()
        .map(|(idx, preset)| (preset.id.clone(), idx))
        .collect();

    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<ReadyMetadata>>(1);

    let worker_model_dir = config.model_dir.clone();
    let worker_precision = config.precision;
    let worker_device = config.device.clone();
    let worker_engine_cfg = config.engine_config.clone();

    thread::Builder::new()
        .name("lfm3-duplex-gpu".into())
        .spawn(move || {
            let load_t0 = Instant::now();
            eprintln!(
                "[lfm3-duplex demo] Loading {} ({worker_precision:?}, device={worker_device:?}, policy={})",
                worker_model_dir.display(),
                worker_engine_cfg.policy,
            );
            let engine = match Lfm3DuplexEngine::load(
                &worker_model_dir,
                worker_precision,
                &worker_device,
                worker_engine_cfg,
            ) {
                Ok(engine) => engine,
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            eprintln!(
                "[lfm3-duplex demo] Loaded in {:.2}s (layout={}, max_text_tokens={})",
                load_t0.elapsed().as_secs_f64(),
                engine.config().layout.as_str(),
                engine.config().max_text_tokens_per_chunk,
            );

            let warm_t0 = Instant::now();
            if let Err(err) = engine.warmup() {
                let _ = ready_tx.send(Err(err));
                return;
            }
            eprintln!(
                "[lfm3-duplex demo] Metal/Codec warmup complete in {:.2}s",
                warm_t0.elapsed().as_secs_f64()
            );

            let meta = ReadyMetadata {
                layout: engine.config().layout.as_str().to_string(),
                max_text_tokens: engine.config().max_text_tokens_per_chunk,
                loop_depth: engine.guard().loop_depth,
            };

            let mut session = LiveDuplexSession::new(engine);
            if let Err(err) = session.start_session(None) {
                let _ = ready_tx.send(Err(err));
                return;
            }
            if ready_tx.send(Ok(meta)).is_err() {
                return;
            }

            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Reset {
                        compacted_summary,
                        seed,
                        reply,
                    } => {
                        let res =
                            session.start_session_with_seed(compacted_summary.as_deref(), seed);
                        let _ = reply.send(res);
                    }
                    WorkerCmd::StepChunk {
                        pcm_16k,
                        user_text,
                        external_payloads,
                        reply,
                    } => {
                        let res = session.step_live_chunk(
                            &pcm_16k,
                            user_text.as_deref(),
                            &external_payloads,
                        );
                        let _ = reply.send(res);
                    }
                }
            }
        })
        .map_err(|e| DuplexError::Protocol(format!("spawn GPU worker thread: {e}")))?;

    let ready = ready_rx
        .recv()
        .map_err(|_| DuplexError::Protocol("GPU worker exited before becoming ready".into()))??;

    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| DuplexError::Protocol(format!("bind {bind_addr}: {e}")))?;

    let model_name = config
        .model_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| config.model_dir.display().to_string());

    let state = Arc::new(ServerState {
        model_name,
        backend_label: config.backend_label,
        precision_label: format!("{:?}", config.precision).to_lowercase(),
        layout: ready.layout,
        max_text_tokens: ready.max_text_tokens,
        presets,
        presets_by_id,
        worker_tx: cmd_tx,
    });

    eprintln!(
        "[lfm3-duplex demo] Ready (loop_depth={}, presets={})",
        ready.loop_depth,
        state.presets.len(),
    );
    println!("READY http://{}:{}", config.host, config.port);
    let _ = std::io::stdout().flush();

    let active_conns = Arc::new(AtomicUsize::new(0));
    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[lfm3-duplex demo] accept error: {err}");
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
