//! Crate-private structured JSONL observability logger and canonical payload builders for
//! `serve-p1a` (UTC ISO-8601 timestamps, `kv_compacted`, chunk telemetry, user ASR, and route
//! feature traces).

use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, SyncSender, TrySendError},
    },
    thread::{self, JoinHandle},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
#[cfg(test)]
use serde_json::{Value, json};

use crate::{
    error::{DuplexError, Result},
    execution_harness::ExecutionHarness,
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_OUT_SAMPLE_RATE},
    turn_core::ledger::{
        DuplexEvent, FlywheelJsonlProjection, LedgerProjection, LedgerRecord, MediaKind, MediaSlab,
    },
};
#[cfg(test)]
use crate::{live_session::LiveP1aChunkOutput, p1a_stepper::KvCompactionStats};

/// Default FIFO ring-buffer storage quota (MB) for asynchronous flywheel audio capture.
pub(crate) const DEFAULT_FLYWHEEL_AUDIO_MAX_MB: u64 = 512;
const FLYWHEEL_AUDIO_QUEUE_CAPACITY: usize = 64;

/// Canonical 4-bucket CoEvo-RSI TIMR taxonomy aligned with the 4-tier `Execution runtime`
/// (`ADR-0025`). Every [`InterfaceMismatchKind`] maps exhaustively at compile time to one bucket
/// so bucket counts strictly conserve total `interface_mismatch` events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimrBucket {
    RoutingAndTier0,
    Tier1Foreground,
    Tier2aBuiltin,
    Tier2bAcpAndGate,
}

impl TimrBucket {
    pub const ALL: [Self; 4] = [
        Self::RoutingAndTier0,
        Self::Tier1Foreground,
        Self::Tier2aBuiltin,
        Self::Tier2bAcpAndGate,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RoutingAndTier0 => "routing_and_tier0",
            Self::Tier1Foreground => "tier1_foreground",
            Self::Tier2aBuiltin => "tier2a_builtin",
            Self::Tier2bAcpAndGate => "tier2b_acp_and_gate",
        }
    }
}

/// Canonical turn-level interface mismatch categories for CoEvo-RSI TIMR telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterfaceMismatchKind {
    ToolCallXmlParseError,
    UnknownToolName,
    ToolArgSchemaMismatch,
    ToolRouterParseError,
    MagpieSseParseError,
    Tier2aReflectorMismatch,
    Tier2bAcpProtocolError,
    SideEffectGateViolation,
}

impl InterfaceMismatchKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ToolCallXmlParseError => "tool_call_xml_parse_error",
            Self::UnknownToolName => "unknown_tool_name",
            Self::ToolArgSchemaMismatch => "tool_arg_schema_mismatch",
            Self::ToolRouterParseError => "tool_router_parse_error",
            Self::MagpieSseParseError => "magpie_sse_parse_error",
            Self::Tier2aReflectorMismatch => "tier2a_reflector_mismatch",
            Self::Tier2bAcpProtocolError => "tier2b_acp_protocol_error",
            Self::SideEffectGateViolation => "side_effect_gate_violation",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "tool_call_xml_parse_error" => Some(Self::ToolCallXmlParseError),
            "unknown_tool_name" => Some(Self::UnknownToolName),
            "tool_arg_schema_mismatch" => Some(Self::ToolArgSchemaMismatch),
            "tool_router_parse_error" => Some(Self::ToolRouterParseError),
            "magpie_sse_parse_error" => Some(Self::MagpieSseParseError),
            "tier2a_reflector_mismatch" => Some(Self::Tier2aReflectorMismatch),
            "tier2b_acp_protocol_error" => Some(Self::Tier2bAcpProtocolError),
            "side_effect_gate_violation" => Some(Self::SideEffectGateViolation),
            _ => None,
        }
    }

    /// Compile-time exhaustive mapping into the 4-bucket TIMR taxonomy (`ADR-0025`).
    pub const fn timr_bucket(self) -> TimrBucket {
        match self {
            Self::ToolCallXmlParseError
            | Self::UnknownToolName
            | Self::ToolArgSchemaMismatch
            | Self::ToolRouterParseError => TimrBucket::RoutingAndTier0,
            Self::MagpieSseParseError => TimrBucket::Tier1Foreground,
            Self::Tier2aReflectorMismatch => TimrBucket::Tier2aBuiltin,
            Self::Tier2bAcpProtocolError | Self::SideEffectGateViolation => {
                TimrBucket::Tier2bAcpAndGate
            }
        }
    }
}

/// Privacy-safe structured interface mismatch record attached to a step or logged directly.
/// Contains only canonical enum/code metadata (never raw XML, prompts, or response bodies).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterfaceMismatchRecord {
    pub mismatch_kind: InterfaceMismatchKind,
    pub detail_code: String,
}

/// Resolves effective `(events_log_file, route_features_file, flywheel_audio_dir)` from CLI/server
/// config without altering default behavior when `flywheel_dir` is `None`.
pub(crate) fn resolve_flywheel_paths(
    flywheel_dir: Option<&Path>,
    explicit_log_file: Option<PathBuf>,
    explicit_route_features: Option<PathBuf>,
    no_flywheel_audio: bool,
) -> (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) {
    let log_file = explicit_log_file.or_else(|| flywheel_dir.map(|d| d.join("events.jsonl")));
    let route_features =
        explicit_route_features.or_else(|| flywheel_dir.map(|d| d.join("route_features.jsonl")));
    let audio_dir = if no_flywheel_audio {
        None
    } else {
        flywheel_dir.map(|d| d.join("audio"))
    };
    (log_file, route_features, audio_dir)
}

/// Encodes mono `f32` PCM (`[-1.0, 1.0]`) into a canonical 16-bit PCM RIFF/WAVE byte buffer.
pub(crate) fn encode_pcm16_wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len().saturating_mul(2)).min(u32::MAX as usize) as u32;
    let chunk_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate.saturating_mul(2);
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&chunk_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // audio_format = 1 (PCM)
    buf.extend_from_slice(&1u16.to_le_bytes()); // num_channels = 1 (mono)
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes()); // block_align = 2 bytes
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits_per_sample = 16
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples.iter().take((data_bytes / 2) as usize) {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let i16_val = (clamped * 32_767.0).round() as i16;
        buf.extend_from_slice(&i16_val.to_le_bytes());
    }
    buf
}

fn enforce_wav_ring_quota(audio_dir: &Path, max_bytes: u64, keep_filename: &str) {
    if max_bytes == 0 {
        return;
    }
    let Ok(rd) = fs::read_dir(audio_dir) else {
        return;
    };
    let mut entries: Vec<(SystemTime, String, PathBuf, u64)> = Vec::new();
    let mut total_bytes: u64 = 0;
    for item in rd.flatten() {
        let path = item.path();
        if path.extension().and_then(|e| e.to_str()) != Some("wav") {
            continue;
        }
        let Ok(meta) = item.metadata() else {
            continue;
        };
        let len = meta.len();
        let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
        let name = item.file_name().to_string_lossy().into_owned();
        total_bytes = total_bytes.saturating_add(len);
        entries.push((mtime, name, path, len));
    }
    if total_bytes <= max_bytes {
        return;
    }
    // Oldest first by (modified timestamp, filename) for deterministic FIFO ring eviction.
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, name, path, len) in entries {
        if total_bytes <= max_bytes {
            break;
        }
        if name == keep_filename {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            total_bytes = total_bytes.saturating_sub(len);
        }
    }
}

struct FlywheelAudioJob {
    filename: String,
    sample_rate: u32,
    samples: Vec<f32>,
}

/// Non-blocking asynchronous ring-buffered PCM16 WAV recorder for `--flywheel-dir`.
///
/// Uses a bounded `sync_channel` feeding a single background writer thread so the 160 ms
/// real-time audio loop NEVER performs synchronous file I/O or blocks on disk backpressure.
pub(crate) struct FlywheelAudioRecorder {
    tx: Mutex<Option<SyncSender<FlywheelAudioJob>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    dropped_jobs: Arc<AtomicU64>,
    #[cfg_attr(not(test), allow(dead_code))]
    written_jobs: Arc<AtomicU64>,
}

impl FlywheelAudioRecorder {
    /// Returns a no-op disabled recorder (zero threads, zero memory).
    pub(crate) fn disabled() -> Self {
        Self {
            tx: Mutex::new(None),
            worker: Mutex::new(None),
            dropped_jobs: Arc::new(AtomicU64::new(0)),
            written_jobs: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Opens `<audio_dir>` and spawns the single background writer thread with `max_mb` FIFO quota.
    pub(crate) fn open(audio_dir: Option<PathBuf>, max_mb: u64) -> Result<Self> {
        let Some(dir) = audio_dir else {
            return Ok(Self::disabled());
        };
        let max_bytes = max_mb.max(1).saturating_mul(1024 * 1024);
        Self::open_with_max_bytes(dir, max_bytes)
    }

    pub(crate) fn open_with_max_bytes(audio_dir: PathBuf, max_bytes: u64) -> Result<Self> {
        fs::create_dir_all(&audio_dir).map_err(|e| {
            DuplexError::Protocol(format!(
                "create flywheel audio dir {}: {e}",
                audio_dir.display()
            ))
        })?;
        let (tx, rx) = mpsc::sync_channel::<FlywheelAudioJob>(FLYWHEEL_AUDIO_QUEUE_CAPACITY);
        let written_jobs = Arc::new(AtomicU64::new(0));
        let written_worker = Arc::clone(&written_jobs);
        let handle = thread::Builder::new()
            .name("lfm3-flywheel-audio".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let full_path = audio_dir.join(&job.filename);
                    let wav_bytes = encode_pcm16_wav_bytes(&job.samples, job.sample_rate);
                    if fs::write(&full_path, wav_bytes).is_ok() {
                        written_worker.fetch_add(1, Ordering::Relaxed);
                        enforce_wav_ring_quota(&audio_dir, max_bytes, &job.filename);
                    }
                }
            })
            .map_err(|e| DuplexError::Protocol(format!("spawn flywheel audio worker: {e}")))?;

        Ok(Self {
            tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(handle)),
            dropped_jobs: Arc::new(AtomicU64::new(0)),
            written_jobs,
        })
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.tx.lock().ok().is_some_and(|g| g.is_some())
    }

    #[cfg(test)]
    pub(crate) fn dropped_count(&self) -> u64 {
        self.dropped_jobs.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn written_count(&self) -> u64 {
        self.written_jobs.load(Ordering::Relaxed)
    }

    fn try_enqueue(&self, filename: String, sample_rate: u32, samples: Vec<f32>) -> Option<String> {
        if samples.is_empty() {
            return None;
        }
        let guard = self.tx.lock().ok()?;
        let tx = guard.as_ref()?;
        let rel = format!("audio/{filename}");
        match tx.try_send(FlywheelAudioJob {
            filename,
            sample_rate,
            samples,
        }) {
            Ok(()) => Some(rel),
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped_jobs.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Non-blockingly queues a 16 kHz user turn WAV (`audio/ws{ws}_turn{turn}_ep{ep}_user.wav`).
    pub(crate) fn try_enqueue_user_wav(
        &self,
        ws_epoch: u64,
        turn_id: u64,
        turn_epoch: u64,
        pcm_16k: Vec<f32>,
    ) -> Option<String> {
        let filename = format!("ws{ws_epoch}_turn{turn_id}_ep{turn_epoch}_user.wav");
        self.try_enqueue(filename, AUDIO_IN_SAMPLE_RATE, pcm_16k)
    }

    /// Non-blockingly queues a 24 kHz assistant turn WAV (`audio/ws{ws}_turn{turn}_ep{ep}_asst.wav`).
    pub(crate) fn try_enqueue_asst_wav(
        &self,
        ws_epoch: u64,
        turn_id: u64,
        turn_epoch: u64,
        pcm_24k: Vec<f32>,
    ) -> Option<String> {
        let filename = format!("ws{ws_epoch}_turn{turn_id}_ep{turn_epoch}_asst.wav");
        self.try_enqueue(filename, AUDIO_OUT_SAMPLE_RATE, pcm_24k)
    }

    /// Closes the channel and joins the background writer thread (deterministic teardown for tests).
    #[cfg(test)]
    pub(crate) fn finish_and_join(&self) {
        if let Ok(mut tx) = self.tx.lock() {
            *tx = None;
        }
        if let Ok(mut worker) = self.worker.lock()
            && let Some(h) = worker.take()
        {
            let _ = h.join();
        }
    }
}

impl Drop for FlywheelAudioRecorder {
    fn drop(&mut self) {
        if let Ok(mut tx) = self.tx.lock() {
            *tx = None;
        }
        if let Ok(mut worker) = self.worker.lock()
            && let Some(h) = worker.take()
        {
            let _ = h.join();
        }
    }
}

/// Formats a `SystemTime` as a UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`)
/// using Howard Hinnant's civil-from-days conversion (zero external dependencies).
pub(crate) fn format_utc_iso8601(time: SystemTime) -> String {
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

/// Constructs the canonical `kv_compacted` JSON payload shared across all compaction sites
/// (`step_chunk`, `post_turn_asr`, `tool_response_speak`, `background_announcement_speak`,
/// and direct-speak fallbacks).
#[cfg(test)]
pub(crate) fn build_kv_compacted_payload(
    chunk_index: Option<u64>,
    turn_id: u64,
    trigger: &str,
    stats: Option<KvCompactionStats>,
) -> Value {
    let mut payload = match chunk_index {
        Some(chunk_index) => json!({
            "chunk_index": chunk_index,
            "turn_id": turn_id,
            "trigger": trigger,
        }),
        None => json!({
            "turn_id": turn_id,
            "trigger": trigger,
        }),
    };
    if let Some(stats) = stats {
        payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
        payload["prefill_tokens"] = json!(stats.prefill_tokens);
        payload["rebuild_ms"] = json!(stats.rebuild_ms);
        if let Some(v) = stats.restore_ms {
            payload["restore_ms"] = json!(v);
        }
        if let Some(v) = stats.prefill_ms {
            payload["prefill_ms"] = json!(v);
        }
        if let Some(v) = stats.snapshot_ms {
            payload["snapshot_ms"] = json!(v);
        }
        if let Some(v) = stats.reprime_ms {
            payload["reprime_ms"] = json!(v);
        }
    }
    payload
}

/// Thread-safe append-only JSONL structured event logger for `serve-p1a` sessions and route
/// feature dumps.
pub(crate) struct EventLogger {
    path: Option<PathBuf>,
    writer: Mutex<Option<BufWriter<File>>>,
    harness: std::sync::RwLock<Arc<ExecutionHarness>>,
}

impl EventLogger {
    pub(crate) fn open(path: Option<PathBuf>) -> Result<Self> {
        Self::open_with_harness(path, ExecutionHarness::shared_default())
    }

    pub(crate) fn open_with_harness(
        path: Option<PathBuf>,
        harness: Arc<ExecutionHarness>,
    ) -> Result<Self> {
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
            harness: std::sync::RwLock::new(harness),
        })
    }

    #[cfg(test)]
    pub(crate) fn harness(&self) -> Arc<ExecutionHarness> {
        self.harness
            .read()
            .map(|g| Arc::clone(&g))
            .unwrap_or_else(|e| Arc::clone(&e.into_inner()))
    }

    pub(crate) fn set_harness(&self, harness: Arc<ExecutionHarness>) {
        if let Ok(mut g) = self.harness.write() {
            *g = harness;
        }
    }

    pub(crate) fn path_string(&self) -> Option<String> {
        self.path.as_ref().map(|p| p.display().to_string())
    }

    #[cfg(test)]
    pub(crate) fn log(&self, ws_epoch: u64, event: &str, data: Value) {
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

    pub(crate) fn write_jsonl_line(&self, line: &str) {
        let Ok(mut guard) = self.writer.lock() else {
            return;
        };
        let Some(writer) = guard.as_mut() else {
            return;
        };
        let _ = writeln!(writer, "{line}");
        let _ = writer.flush();
    }

    /// Persists strongly-typed [`LedgerRecord<DuplexEvent>`] audit records emitted by
    /// `TurnStateCore::reduce` through [`FlywheelJsonlProjection`], attaching optional async
    /// flywheel WAV paths (`audio_file`) and writing `route_features.jsonl` records when present.
    pub(crate) fn persist_ledger_records(
        &self,
        route_feature_dumper: &EventLogger,
        flywheel_audio: &FlywheelAudioRecorder,
        records: &[LedgerRecord<DuplexEvent>],
        media: &MediaSlab,
    ) {
        if records.is_empty() {
            return;
        }
        let now_ts = format_utc_iso8601(SystemTime::now());
        let mut proj = FlywheelJsonlProjection::new(now_ts);
        for rec in records {
            let mut enriched = rec.clone();
            if flywheel_audio.is_enabled()
                && let Some(mref) = rec.media
                && let Some(pcm) = media.get_f32(mref)
            {
                match (&mut enriched.event, mref.kind) {
                    (
                        DuplexEvent::UserAsrCompleted {
                            turn_id,
                            turn_epoch,
                            skipped,
                            audio_file,
                            ..
                        },
                        MediaKind::UserPcm16k,
                    ) if !*skipped => {
                        *audio_file = flywheel_audio.try_enqueue_user_wav(
                            rec.ws_epoch,
                            *turn_id,
                            *turn_epoch,
                            pcm.to_vec(),
                        );
                    }
                    (
                        DuplexEvent::SpeakDone {
                            turn_id,
                            turn_epoch,
                            audio_file,
                            ..
                        }
                        | DuplexEvent::BargeInYielded {
                            turn_id,
                            turn_epoch,
                            audio_file,
                            ..
                        },
                        MediaKind::AsstPcm24k,
                    ) => {
                        *audio_file = flywheel_audio.try_enqueue_asst_wav(
                            rec.ws_epoch,
                            *turn_id,
                            *turn_epoch,
                            pcm.to_vec(),
                        );
                    }
                    _ => {}
                }
            }
            match &enriched.event {
                DuplexEvent::UplinkDroppedChunks {
                    turn_id,
                    turn_epoch,
                    dropped_chunks,
                    session_dropped_chunks_total,
                    ..
                } => {
                    eprintln!(
                        "[serve-p1a ws#{}] UPLINK_DROPPED_CHUNKS dropped={dropped_chunks} total={session_dropped_chunks_total} turn=#{turn_id} ep={turn_epoch}",
                        rec.ws_epoch,
                    );
                }
                DuplexEvent::InterfaceMismatch {
                    turn_id,
                    turn_epoch,
                    mismatch_kind,
                    detail_code,
                } => {
                    eprintln!(
                        "[serve-p1a ws#{}] INTERFACE_MISMATCH turn=#{turn_id} ep={turn_epoch} kind={} code={detail_code}",
                        rec.ws_epoch,
                        mismatch_kind.as_str(),
                    );
                }
                DuplexEvent::SlowChunk {
                    chunk_index,
                    mode,
                    step_ms,
                    encode_ms,
                    lm_ms,
                    kv_ms,
                    event,
                    ..
                } => {
                    eprintln!(
                        "[serve-p1a ws#{}] SLOW_CHUNK ch=#{chunk_index} mode={mode} step_ms={step_ms:.1} encode_ms={encode_ms:?} lm_ms={lm_ms:?} kv_ms={kv_ms:?} event={event:?}",
                        rec.ws_epoch,
                    );
                }
                DuplexEvent::UnifiedRouteResolved {
                    turn_id,
                    turn_epoch,
                    raw_choice,
                    resolved_route,
                    selected_tool,
                    confidence,
                    router_latency_ms,
                    fallback_reason,
                    ..
                } => {
                    let tool = selected_tool.as_deref().unwrap_or("-");
                    let fallback = fallback_reason.as_deref().unwrap_or("none");
                    eprintln!(
                        "[lfm3-duplex route] ws#{} turn=#{turn_id} ep={turn_epoch} choice={raw_choice} route={resolved_route} tool={tool} conf={confidence:.3} lat_ms={router_latency_ms:.1} fallback={fallback}",
                        rec.ws_epoch,
                    );
                }
                _ => {}
            }
            proj.apply(&enriched, media);
        }
        for line in proj.drain_event_lines() {
            self.write_jsonl_line(&line);
        }
        for line in proj.drain_route_feature_lines() {
            route_feature_dumper.write_jsonl_line(&line);
        }
    }

    /// Emits a unified `kv_compacted` event using [`build_kv_compacted_payload`].
    #[cfg(test)]
    pub(crate) fn log_kv_compacted(
        &self,
        ws_epoch: u64,
        chunk_index: Option<u64>,
        turn_id: u64,
        trigger: &str,
        stats: Option<KvCompactionStats>,
    ) {
        let payload = build_kv_compacted_payload(chunk_index, turn_id, trigger, stats);
        self.log(ws_epoch, "kv_compacted", payload);
    }

    /// Logs all high-frequency per-chunk observability events (`speak_onset`, `barge_in`,
    /// `speak_done`, `backchannel`, `idle_lead_reset`, `listen_guardrail_reset`, `kv_compacted`,
    /// `clause_emit`, `echo_suppressed`) and mirrors concise diagnostics to `stderr`, attaching
    /// optional flywheel `audio_file` path to terminal `speak_done` / `barge_in` events.
    #[cfg(test)]
    pub(crate) fn log_chunk_observability_with_audio(
        &self,
        ws_epoch: u64,
        out: &LiveP1aChunkOutput,
        asst_audio_file: Option<&str>,
    ) {
        let audio_samples = out.audio_pcm_24k.as_ref().map_or(0, Vec::len);
        let chunk_audio_ms = ((audio_samples as u64) * 1000) / u64::from(AUDIO_OUT_SAMPLE_RATE);
        let response_source = out.response_source.as_deref().unwrap_or("front_2b");
        if let Some(ref ev_name) = out.event {
            match ev_name.as_str() {
                "SPEAK_ONSET"
                | "EXTERNAL_SPEAK_ONSET"
                | "TOOL_RESPONSE_SPEAK_ONSET"
                | "BACKGROUND_ANNOUNCEMENT_ONSET" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] {ev_name} ch=#{} ep={} src={} p_spk={:.3} rms={:.1}dB snr={:+.1}dB ttfa={:.1}ms",
                        out.chunk_index,
                        out.turn_epoch,
                        response_source,
                        out.p_spk,
                        out.rms_db,
                        out.snr_db,
                        out.ttfa_first_audio_ms.unwrap_or(0.0),
                    );
                    self.log(
                        ws_epoch,
                        "speak_onset",
                        json!({
                            "chunk_index": out.chunk_index,
                            "turn_id": out.turn_id,
                            "turn_epoch": out.turn_epoch,
                            "response_source": response_source,
                            "onset_event": ev_name,
                            "p_spk": out.p_spk,
                            "rms_db": out.rms_db,
                            "snr_db": out.snr_db,
                            "ttfa_first_audio_ms": out.ttfa_first_audio_ms,
                        }),
                    );
                }
                "YIELD_BARGE_IN" => {
                    let interrupted_source = out.barge_in_interrupted_source.unwrap_or("model");
                    let spoken_prefix = out.barge_in_spoken_prefix.as_deref().unwrap_or("");
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] BARGE_IN ch=#{} ep={} clause=#{} src={} int_src={} flushed={} turn_ms={} p_barge={:.3} rms={:.1}dB snr={:+.1}dB resid={:.1}dB corr={:.2} flush={}",
                        out.chunk_index,
                        out.turn_epoch,
                        out.clause_index,
                        response_source,
                        interrupted_source,
                        out.barge_in_flushed_samples,
                        out.turn_audio_ms,
                        out.p_barge,
                        out.rms_db,
                        out.snr_db,
                        out.echo_resid_rms_db,
                        out.echo_corr,
                        out.flush_playback,
                    );
                    let mut payload = json!({
                        "chunk_index": out.chunk_index,
                        "turn_id": out.turn_id,
                        "turn_epoch": out.turn_epoch,
                        "response_source": response_source,
                        "clause_index": out.clause_index,
                        "flushed_samples": out.barge_in_flushed_samples,
                        "turn_audio_ms": out.turn_audio_ms,
                        "interrupted_source": interrupted_source,
                        "spoken_prefix": spoken_prefix,
                        "p_barge": out.p_barge,
                        "rms_db": out.rms_db,
                        "snr_db": out.snr_db,
                        "echo_resid_rms_db": out.echo_resid_rms_db,
                        "echo_corr": out.echo_corr,
                        "flush_playback": out.flush_playback,
                    });
                    if let Some(af) = asst_audio_file {
                        payload["audio_file"] = json!(af);
                    }
                    self.log(ws_epoch, "barge_in", payload);
                }
                "UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] SPEAK_DONE ch=#{} ep={} src={} event={} clauses={} total_audio_ms={}",
                        out.chunk_index,
                        out.turn_epoch,
                        response_source,
                        ev_name,
                        out.clause_index,
                        out.turn_audio_ms,
                    );
                    let mut payload = json!({
                        "chunk_index": out.chunk_index,
                        "turn_id": out.turn_id,
                        "turn_epoch": out.turn_epoch,
                        "response_source": response_source,
                        "reason": ev_name,
                        "clauses": out.clause_index,
                        "total_audio_ms": out.turn_audio_ms,
                    });
                    if let Some(af) = asst_audio_file {
                        payload["audio_file"] = json!(af);
                    }
                    self.log(ws_epoch, "speak_done", payload);
                }
                "BACKCHANNEL" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] BACKCHANNEL ch=#{} p_bc={:.3} text={:?}",
                        out.chunk_index, out.p_bc, out.text_delta,
                    );
                    self.log(
                        ws_epoch,
                        "backchannel",
                        json!({
                            "chunk_index": out.chunk_index,
                            "turn_id": out.turn_id,
                            "turn_epoch": out.turn_epoch,
                            "p_bc": out.p_bc,
                            "text": out.text_delta,
                        }),
                    );
                }
                "IDLE_LEAD_RESET" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] IDLE_LEAD_RESET ch=#{} rms={:.1}dB",
                        out.chunk_index, out.rms_db,
                    );
                    self.log(
                        ws_epoch,
                        "idle_lead_reset",
                        json!({
                            "chunk_index": out.chunk_index,
                            "rms_db": out.rms_db,
                        }),
                    );
                }
                "LISTEN_GUARDRAIL_RESET" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] LISTEN_GUARDRAIL_RESET ch=#{} rms={:.1}dB",
                        out.chunk_index, out.rms_db,
                    );
                    let mut payload = json!({
                        "chunk_index": out.chunk_index,
                        "rms_db": out.rms_db,
                    });
                    if let Some(stats) = out.kv_compaction {
                        payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
                        payload["prefill_tokens"] = json!(stats.prefill_tokens);
                        payload["rebuild_ms"] = json!(stats.rebuild_ms);
                    }
                    self.log(ws_epoch, "listen_guardrail_reset", payload);
                }
                _ => {}
            }
        }
        if out.kv_compacted {
            if let Some(stats) = out.kv_compaction {
                eprintln!(
                    "[serve-p1a ws#{ws_epoch}] KV_COMPACTED ch=#{} turn=#{} event={:?} mode={} prefill_tokens={} rebuild_ms={:.3}",
                    out.chunk_index,
                    out.turn_id,
                    out.event,
                    stats.rebuild_mode.as_str(),
                    stats.prefill_tokens,
                    stats.rebuild_ms,
                );
            } else {
                eprintln!(
                    "[serve-p1a ws#{ws_epoch}] KV_COMPACTED ch=#{} turn=#{} event={:?}",
                    out.chunk_index, out.turn_id, out.event,
                );
            }
            self.log_kv_compacted(
                ws_epoch,
                Some(out.chunk_index),
                out.turn_id,
                out.event.as_deref().unwrap_or("step_chunk"),
                out.kv_compaction,
            );
        }
        if !out.completed_clauses.is_empty() {
            for c in &out.completed_clauses {
                eprintln!(
                    "[serve-p1a ws#{ws_epoch}] CLAUSE_EMIT ch=#{} ep={} src={} clause=#{} chars={} frames={} total_ms={} pause_ms={} gen_ms={:.1} text={:?}",
                    out.chunk_index,
                    out.turn_epoch,
                    response_source,
                    c.clause_index,
                    c.text.chars().count(),
                    c.clause_frames,
                    c.clause_total_audio_ms,
                    c.pause_after_ms,
                    c.tts_gen_ms,
                    c.text,
                );
                self.log(
                    ws_epoch,
                    "clause_emit",
                    json!({
                        "chunk_index": out.chunk_index,
                        "turn_id": out.turn_id,
                        "turn_epoch": out.turn_epoch,
                        "response_source": response_source,
                        "clause_index": c.clause_index,
                        "chars": c.text.chars().count(),
                        "audio_ms": chunk_audio_ms,
                        "clause_frames": c.clause_frames,
                        "clause_total_audio_ms": c.clause_total_audio_ms,
                        "hit_max_frames": c.hit_max_frames,
                        "tts_gen_ms": c.tts_gen_ms,
                        "pause_after_ms": c.pause_after_ms,
                        "text": c.text,
                        "normalized_text": c.normalized_text,
                    }),
                );
            }
        } else if !out.is_clause_audio_chunk
            && !out.text_delta.is_empty()
            && out.event.as_deref() != Some("BACKCHANNEL")
            && crate::clause_audio::count_visible_chars(&out.text_delta) > 0
        {
            let normalized = self.harness().normalize_for_spoken_tts(&out.text_delta);
            eprintln!(
                "[serve-p1a ws#{ws_epoch}] CLAUSE_EMIT ch=#{} ep={} src={} clause=#{} chars={} audio_ms={} text={:?}",
                out.chunk_index,
                out.turn_epoch,
                response_source,
                out.clause_index,
                out.text_delta.chars().count(),
                chunk_audio_ms,
                out.text_delta,
            );
            self.log(
                ws_epoch,
                "clause_emit",
                json!({
                    "chunk_index": out.chunk_index,
                    "turn_id": out.turn_id,
                    "turn_epoch": out.turn_epoch,
                    "response_source": response_source,
                    "clause_index": out.clause_index,
                    "chars": out.text_delta.chars().count(),
                    "audio_ms": chunk_audio_ms,
                    "clause_frames": out.audio_frame_count,
                    "clause_total_audio_ms": chunk_audio_ms,
                    "hit_max_frames": false,
                    "tts_gen_ms": out.latency_ms,
                    "pause_after_ms": 0,
                    "text": out.text_delta,
                    "normalized_text": normalized,
                }),
            );
        }
        if out.echo_suppressed {
            eprintln!(
                "[serve-p1a ws#{ws_epoch}] ECHO_SUPPRESSED ch=#{} clause=#{} p_barge={:.3} rms={:.1}dB resid={:.1}dB corr={:.2}",
                out.chunk_index,
                out.clause_index,
                out.p_barge,
                out.rms_db,
                out.echo_resid_rms_db,
                out.echo_corr,
            );
            self.log(
                ws_epoch,
                "echo_suppressed",
                json!({
                    "chunk_index": out.chunk_index,
                    "turn_id": out.turn_id,
                    "turn_epoch": out.turn_epoch,
                    "clause_index": out.clause_index,
                    "p_barge": out.p_barge,
                    "rms_db": out.rms_db,
                    "echo_resid_rms_db": out.echo_resid_rms_db,
                    "echo_corr": out.echo_corr,
                }),
            );
        }
        if let Some(ref mismatch) = out.interface_mismatch {
            self.log_interface_mismatch(
                ws_epoch,
                out.turn_id,
                out.turn_epoch,
                mismatch.mismatch_kind,
                &mismatch.detail_code,
            );
        }
        if out.latency_ms > crate::p1a_stepper::SLOW_CHUNK_THRESHOLD_MS {
            let mut payload = json!({
                "chunk_index": out.chunk_index,
                "turn_id": out.turn_id,
                "turn_epoch": out.turn_epoch,
                "mode": out.state.as_str(),
                "step_ms": out.latency_ms,
            });
            if let Some(v) = out.stage_timings.encode_ms {
                payload["encode_ms"] = json!(v);
            }
            if let Some(v) = out.stage_timings.lm_ms {
                payload["lm_ms"] = json!(v);
            }
            if let Some(v) = out.stage_timings.kv_ms {
                payload["kv_ms"] = json!(v);
            }
            if let Some(ref ev) = out.event {
                payload["event"] = json!(ev);
            }
            self.log(ws_epoch, "slow_chunk", payload);
        }
    }

    /// Logs a structured `uplink_dropped_chunks` event reported by the browser client when
    /// bounded backpressure (`inFlightChunks >= MAX_IN_FLIGHT_CHUNKS (12)`) drops microphone frames.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn log_uplink_dropped_chunks(
        &self,
        ws_epoch: u64,
        turn_id: u64,
        turn_epoch: u64,
        dropped_chunks: u64,
        session_dropped_chunks_total: u64,
        in_flight_chunks: Option<u32>,
        client_ts_ms: Option<u64>,
    ) {
        if dropped_chunks == 0 {
            return;
        }
        eprintln!(
            "[serve-p1a ws#{ws_epoch}] UPLINK_DROPPED_CHUNKS dropped={dropped_chunks} total={session_dropped_chunks_total} turn=#{} ep={turn_epoch}",
            turn_id,
        );
        let mut payload = json!({
            "turn_id": turn_id,
            "turn_epoch": turn_epoch,
            "dropped_chunks": dropped_chunks,
            "session_dropped_chunks_total": session_dropped_chunks_total,
        });
        if let Some(in_flight) = in_flight_chunks {
            payload["in_flight_chunks"] = json!(in_flight);
        }
        if let Some(ts_ms) = client_ts_ms {
            payload["client_ts_ms"] = json!(ts_ms);
        }
        self.log(ws_epoch, "uplink_dropped_chunks", payload);
    }

    /// Logs a privacy-safe structured CoEvo-RSI TIMR `interface_mismatch` event into `events.jsonl`.
    #[cfg(test)]
    pub(crate) fn log_interface_mismatch(
        &self,
        ws_epoch: u64,
        turn_id: u64,
        turn_epoch: u64,
        mismatch_kind: InterfaceMismatchKind,
        detail_code: &str,
    ) {
        eprintln!(
            "[serve-p1a ws#{ws_epoch}] INTERFACE_MISMATCH turn=#{} ep={} kind={} code={}",
            turn_id,
            turn_epoch,
            mismatch_kind.as_str(),
            detail_code,
        );
        self.log(
            ws_epoch,
            "interface_mismatch",
            json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "mismatch_kind": mismatch_kind.as_str(),
                "detail_code": detail_code,
            }),
        );
    }

    /// Logs a `config_updated` event when runtime WS `Config` updates `audio_temperature`.
    #[cfg(test)]
    pub(crate) fn log_config_updated(&self, ws_epoch: u64, audio_temperature: f32) {
        self.log(
            ws_epoch,
            "config_updated",
            json!({
                "audio_temperature": audio_temperature,
            }),
        );
    }

    /// Logs a `filler_emit` event when a pre-cached thinking or tool filler clip is played.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn log_filler_emit(
        &self,
        ws_epoch: u64,
        turn_id: u64,
        turn_epoch: u64,
        filler_kind: &str,
        phrase_index: usize,
        phrase_text: &str,
        context_state: &str,
    ) {
        self.log(
            ws_epoch,
            "filler_emit",
            json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "filler_kind": filler_kind,
                "phrase_index": phrase_index,
                "phrase_text": phrase_text,
                "context_state": context_state,
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p1a_stepper::KvRebuildMode;
    use std::time::Duration;

    #[test]
    fn kv_compacted_payload_matches_chunk_and_asr_schemas() {
        let stats = KvCompactionStats {
            rebuild_mode: KvRebuildMode::PrefixRebuild,
            prefill_tokens: 42,
            rebuild_ms: 12.5,
            restore_ms: Some(1.2),
            prefill_ms: Some(9.8),
            snapshot_ms: Some(1.5),
            reprime_ms: Some(0.0),
        };
        let with_chunk = build_kv_compacted_payload(Some(7), 3, "tool_response_speak", Some(stats));
        assert_eq!(with_chunk["chunk_index"], 7);
        assert_eq!(with_chunk["turn_id"], 3);
        assert_eq!(with_chunk["trigger"], "tool_response_speak");
        assert_eq!(with_chunk["rebuild_mode"], "prefix_rebuild");
        assert_eq!(with_chunk["prefill_tokens"], 42);
        assert_eq!(with_chunk["rebuild_ms"], 12.5);

        let without_chunk = build_kv_compacted_payload(None, 4, "post_turn_asr", None);
        assert!(without_chunk.get("chunk_index").is_none());
        assert_eq!(without_chunk["turn_id"], 4);
        assert_eq!(without_chunk["trigger"], "post_turn_asr");
        assert!(without_chunk.get("rebuild_mode").is_none());
    }

    #[test]
    fn event_logger_writes_kv_compacted_jsonl_line() {
        let log_path = std::env::temp_dir().join(format!(
            "lfm3_duplex_event_log_test_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&log_path);

        let logger = EventLogger::open(Some(log_path.clone())).unwrap();
        logger.log_kv_compacted(
            2,
            Some(9),
            1,
            "step_chunk",
            Some(KvCompactionStats {
                rebuild_mode: KvRebuildMode::CheckpointRestore,
                prefill_tokens: 16,
                rebuild_ms: 3.25,
                restore_ms: Some(1.1),
                prefill_ms: Some(2.15),
                snapshot_ms: Some(0.0),
                reprime_ms: Some(0.0),
            }),
        );

        let raw = std::fs::read_to_string(&log_path).unwrap();
        let rec: Value = serde_json::from_str(raw.trim()).unwrap();
        assert_eq!(rec["ws_epoch"], 2);
        assert_eq!(rec["event"], "kv_compacted");
        assert_eq!(rec["data"]["chunk_index"], 9);
        assert_eq!(rec["data"]["turn_id"], 1);
        assert_eq!(rec["data"]["trigger"], "step_chunk");
        assert_eq!(rec["data"]["rebuild_mode"], "checkpoint_restore");
        assert_eq!(rec["data"]["prefill_tokens"], 16);
        assert!(rec["ts"].as_str().unwrap().ends_with('Z'));

        let _ = std::fs::remove_file(&log_path);
    }

    #[test]
    fn utc_iso8601_handles_epoch_and_leap_day() {
        assert_eq!(format_utc_iso8601(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
        // 2024-02-29T23:59:59.999Z
        let leap = UNIX_EPOCH + Duration::from_secs(1_709_251_199) + Duration::from_millis(999);
        assert_eq!(format_utc_iso8601(leap), "2024-02-29T23:59:59.999Z");
    }

    #[test]
    fn l1_events_carry_cross_turn_keys_barge_in_attribution_and_true_clause_stats() {
        use crate::{live_session::P1aLiveState, p1a_stepper::CompletedClauseStats};

        let log_path = std::env::temp_dir().join(format!(
            "lfm3_duplex_l1_events_test_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&log_path);
        let logger = EventLogger::open(Some(log_path.clone())).unwrap();

        let base_out = LiveP1aChunkOutput {
            chunk_index: 5,
            turn_id: 2,
            turn_epoch: 4,
            state: P1aLiveState::Speaking,
            event: Some("SPEAK_ONSET".into()),
            flush_playback: false,
            text_delta: "今天160ms，".into(),
            audio_pcm_24k: Some(vec![0.1_f32; 3_840]),
            audio_frame_count: 2,
            p_spk: 0.91,
            p_bc: 0.02,
            p_barge: 0.0,
            rms_db: -24.0,
            snr_db: 12.0,
            is_speech: false,
            latency_ms: 42.5,
            stage_timings: Default::default(),
            gate_ms: 0.05,
            ttfa_mixed_ms: Some(30.0),
            ttfa_first_audio_ms: Some(42.5),
            audio_temperature: 0.4,
            clause_index: 1,
            turn_audio_ms: 160,
            echo_corr: 0.0,
            echo_resid_rms_db: -24.0,
            echo_suppressed: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: Some("front_2b".into()),
            completed_clauses: vec![CompletedClauseStats {
                clause_index: 1,
                text: "今天160ms，".into(),
                normalized_text: "今天160毫秒，".into(),
                clause_frames: 6,
                clause_total_audio_ms: 470,
                hit_max_frames: false,
                tts_gen_ms: 38.4,
                pause_after_ms: 105,
            }],
            is_clause_audio_chunk: true,
            barge_in_flushed_samples: 0,
            barge_in_interrupted_source: None,
            barge_in_spoken_prefix: None,
            interface_mismatch: None,
            playback_gain: None,
            acoustic_trace: Default::default(),
        };
        logger.log_chunk_observability_with_audio(1, &base_out, None);

        let barge_out = LiveP1aChunkOutput {
            chunk_index: 8,
            turn_id: 2,
            turn_epoch: 5,
            state: P1aLiveState::BargeIn,
            event: Some("YIELD_BARGE_IN".into()),
            flush_playback: true,
            text_delta: String::new(),
            audio_pcm_24k: None,
            turn_audio_ms: 480,
            completed_clauses: Vec::new(),
            is_clause_audio_chunk: false,
            barge_in_flushed_samples: 1_920,
            barge_in_interrupted_source: Some("model"),
            barge_in_spoken_prefix: Some("今天160ms，".into()),
            ..base_out.clone()
        };
        logger.log_chunk_observability_with_audio(
            1,
            &barge_out,
            Some("audio/ws1_turn2_ep5_asst.wav"),
        );

        let done_out = LiveP1aChunkOutput {
            chunk_index: 12,
            turn_id: 3,
            turn_epoch: 6,
            state: P1aLiveState::Listening,
            event: Some("UTTERANCE_EOS".into()),
            text_delta: String::new(),
            audio_pcm_24k: None,
            turn_audio_ms: 920,
            response_source: Some("model_escalation".into()),
            completed_clauses: Vec::new(),
            is_clause_audio_chunk: true,
            ..base_out
        };
        logger.log_chunk_observability_with_audio(
            1,
            &done_out,
            Some("audio/ws1_turn3_ep6_asst.wav"),
        );
        logger.log_config_updated(1, 0.55);
        logger.log_filler_emit(1, 3, 6, "thinking", 2, "嗯，我理一下。", "analytical");

        let raw = std::fs::read_to_string(&log_path).unwrap();
        let records: Vec<Value> = raw
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .collect();

        let onset = records
            .iter()
            .find(|r| r["event"] == "speak_onset")
            .unwrap();
        assert_eq!(onset["data"]["turn_epoch"], 4);
        assert_eq!(onset["data"]["response_source"], "front_2b");

        let clause = records
            .iter()
            .find(|r| r["event"] == "clause_emit")
            .unwrap();
        assert_eq!(clause["data"]["turn_epoch"], 4);
        assert_eq!(clause["data"]["response_source"], "front_2b");
        assert_eq!(clause["data"]["audio_ms"], 160);
        assert_eq!(clause["data"]["clause_frames"], 6);
        assert_eq!(clause["data"]["clause_total_audio_ms"], 470);
        assert_eq!(clause["data"]["hit_max_frames"], false);
        assert_eq!(clause["data"]["tts_gen_ms"], 38.4);
        assert_eq!(clause["data"]["pause_after_ms"], 105);
        assert_eq!(clause["data"]["normalized_text"], "今天160毫秒，");

        let barge = records.iter().find(|r| r["event"] == "barge_in").unwrap();
        assert_eq!(barge["data"]["turn_epoch"], 5);
        assert_eq!(barge["data"]["response_source"], "front_2b");
        assert_eq!(barge["data"]["flushed_samples"], 1_920);
        assert_eq!(barge["data"]["turn_audio_ms"], 480);
        assert_eq!(barge["data"]["interrupted_source"], "model");
        assert_eq!(barge["data"]["spoken_prefix"], "今天160ms，");
        assert_eq!(barge["data"]["audio_file"], "audio/ws1_turn2_ep5_asst.wav");

        let done = records.iter().find(|r| r["event"] == "speak_done").unwrap();
        assert_eq!(done["data"]["turn_epoch"], 6);
        assert_eq!(done["data"]["response_source"], "model_escalation");
        assert_eq!(done["data"]["audio_file"], "audio/ws1_turn3_ep6_asst.wav");

        let cfg_ev = records
            .iter()
            .find(|r| r["event"] == "config_updated")
            .unwrap();
        assert_eq!(cfg_ev["data"]["audio_temperature"], json!(0.55f32));

        let filler = records
            .iter()
            .find(|r| r["event"] == "filler_emit")
            .unwrap();
        assert_eq!(filler["data"]["turn_id"], 3);
        assert_eq!(filler["data"]["turn_epoch"], 6);
        assert_eq!(filler["data"]["filler_kind"], "thinking");
        assert_eq!(filler["data"]["phrase_index"], 2);
        assert_eq!(filler["data"]["phrase_text"], "嗯，我理一下。");
        assert_eq!(filler["data"]["context_state"], "analytical");

        let _ = std::fs::remove_file(&log_path);
    }

    #[test]
    fn event_logger_writes_uplink_dropped_chunks_and_privacy_safe_interface_mismatch() {
        let log_path = std::env::temp_dir().join(format!(
            "lfm3_duplex_wave0c_events_test_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&log_path);
        let logger = EventLogger::open(Some(log_path.clone())).unwrap();

        logger.log_uplink_dropped_chunks(3, 2, 5, 4, 7, Some(3), Some(1_735_000_000_123));
        logger.log_uplink_dropped_chunks(3, 2, 5, 0, 7, Some(0), None); // zero-drop is a no-op
        logger.log_interface_mismatch(
            3,
            2,
            5,
            InterfaceMismatchKind::ToolCallXmlParseError,
            "missing_close_tag",
        );

        let raw = std::fs::read_to_string(&log_path).unwrap();
        let records: Vec<Value> = raw
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .collect();
        assert_eq!(records.len(), 2);

        let drop_ev = &records[0];
        assert_eq!(drop_ev["ws_epoch"], 3);
        assert_eq!(drop_ev["event"], "uplink_dropped_chunks");
        assert!(drop_ev["ts"].as_str().unwrap().ends_with('Z'));
        assert_eq!(drop_ev["data"]["turn_id"], 2);
        assert_eq!(drop_ev["data"]["turn_epoch"], 5);
        assert_eq!(drop_ev["data"]["dropped_chunks"], 4);
        assert_eq!(drop_ev["data"]["session_dropped_chunks_total"], 7);
        assert_eq!(drop_ev["data"]["in_flight_chunks"], 3);
        assert_eq!(drop_ev["data"]["client_ts_ms"], 1_735_000_000_123u64);

        let mm_ev = &records[1];
        assert_eq!(mm_ev["ws_epoch"], 3);
        assert_eq!(mm_ev["event"], "interface_mismatch");
        assert_eq!(mm_ev["data"]["turn_id"], 2);
        assert_eq!(mm_ev["data"]["turn_epoch"], 5);
        assert_eq!(mm_ev["data"]["mismatch_kind"], "tool_call_xml_parse_error");
        assert_eq!(mm_ev["data"]["detail_code"], "missing_close_tag");
        // Strictly bounded schema: only 4 privacy-safe keys in `data`.
        assert_eq!(mm_ev["data"].as_object().unwrap().len(), 4);

        let _ = std::fs::remove_file(&log_path);
    }

    #[test]
    fn flywheel_audio_recorder_writes_valid_pcm16_wav_and_enforces_fifo_ring_quota() {
        let base_dir = std::env::temp_dir().join(format!(
            "lfm3_duplex_flywheel_ring_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);

        // 1. Path resolution respects explicit overrides & --no-flywheel-audio.
        let (ev, rf, aud) = resolve_flywheel_paths(Some(&base_dir), None, None, false);
        assert_eq!(ev, Some(base_dir.join("events.jsonl")));
        assert_eq!(rf, Some(base_dir.join("route_features.jsonl")));
        assert_eq!(aud, Some(base_dir.join("audio")));

        let (ev2, rf2, aud2) = resolve_flywheel_paths(
            Some(&base_dir),
            Some(PathBuf::from("/tmp/custom_events.jsonl")),
            None,
            true,
        );
        assert_eq!(ev2, Some(PathBuf::from("/tmp/custom_events.jsonl")));
        assert_eq!(rf2, Some(base_dir.join("route_features.jsonl")));
        assert!(aud2.is_none());

        // 2. Async WAV writing & FIFO ring quota: each 800-sample WAV is 44 + 1600 = 1644 bytes.
        //    Quota = 3_600 bytes -> holds at most 2 WAV files; writing 4 evicts oldest 2.
        let audio_dir = aud.unwrap();
        let recorder = FlywheelAudioRecorder::open_with_max_bytes(audio_dir.clone(), 3_600)
            .expect("open flywheel recorder");
        assert!(recorder.is_enabled());

        let r1 = recorder
            .try_enqueue_user_wav(1, 1, 1, vec![0.25_f32; 800])
            .expect("enqueue user 1");
        let r2 = recorder
            .try_enqueue_asst_wav(1, 1, 1, vec![-0.25_f32; 800])
            .expect("enqueue asst 1");
        let r3 = recorder
            .try_enqueue_user_wav(1, 2, 2, vec![0.5_f32; 800])
            .expect("enqueue user 2");
        let r4 = recorder
            .try_enqueue_asst_wav(1, 2, 2, vec![-0.5_f32; 800])
            .expect("enqueue asst 2");
        assert_eq!(r1, "audio/ws1_turn1_ep1_user.wav");
        assert_eq!(r2, "audio/ws1_turn1_ep1_asst.wav");
        assert_eq!(r3, "audio/ws1_turn2_ep2_user.wav");
        assert_eq!(r4, "audio/ws1_turn2_ep2_asst.wav");

        recorder.finish_and_join();
        assert_eq!(recorder.written_count(), 4);
        assert_eq!(recorder.dropped_count(), 0);

        let mut remaining: Vec<(String, u64)> = fs::read_dir(&audio_dir)
            .unwrap()
            .flatten()
            .map(|e| {
                (
                    e.file_name().to_string_lossy().into_owned(),
                    e.metadata().unwrap().len(),
                )
            })
            .collect();
        remaining.sort_by(|a, b| a.0.cmp(&b.0));
        let total_bytes: u64 = remaining.iter().map(|(_, len)| *len).sum();
        assert!(
            total_bytes <= 3_600,
            "FIFO ring quota violated: {total_bytes} > 3600 ({remaining:?})"
        );
        assert_eq!(
            remaining.len(),
            2,
            "expected oldest 2 WAVs evicted: {remaining:?}"
        );

        // Verify valid RIFF/WAVE PCM16 headers on both remaining 16k user & 24k asst WAVs.
        let user_bytes = fs::read(audio_dir.join("ws1_turn2_ep2_user.wav")).unwrap();
        assert_eq!(&user_bytes[0..4], b"RIFF");
        assert_eq!(&user_bytes[8..12], b"WAVE");
        assert_eq!(&user_bytes[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([user_bytes[20], user_bytes[21]]), 1); // PCM
        assert_eq!(u16::from_le_bytes([user_bytes[22], user_bytes[23]]), 1); // mono
        assert_eq!(
            u32::from_le_bytes([
                user_bytes[24],
                user_bytes[25],
                user_bytes[26],
                user_bytes[27]
            ]),
            16_000
        );
        assert_eq!(u16::from_le_bytes([user_bytes[34], user_bytes[35]]), 16);
        assert_eq!(&user_bytes[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes([
                user_bytes[40],
                user_bytes[41],
                user_bytes[42],
                user_bytes[43]
            ]),
            1_600
        );

        let asst_bytes = fs::read(audio_dir.join("ws1_turn2_ep2_asst.wav")).unwrap();
        assert_eq!(&asst_bytes[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes([
                asst_bytes[24],
                asst_bytes[25],
                asst_bytes[26],
                asst_bytes[27]
            ]),
            24_000
        );

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn slow_chunk_and_kv_compacted_stage_timings_serialize_and_roundtrip_compatibly() {
        use crate::{
            live_session::P1aLiveState,
            p1a_stepper::{ChunkStageTimings, KvRebuildMode},
            turn_core::{
                DuplexEvent, FlywheelJsonlProjection, LedgerProjection, LedgerRecord, MediaSlab,
                ledger::chunk_output_to_duplex_events, parse_flywheel_jsonl_to_records,
            },
        };

        // 1. Additive kv_compacted stage timings serialize without breaking existing keys.
        let stats = KvCompactionStats {
            rebuild_mode: KvRebuildMode::Incremental,
            prefill_tokens: 14,
            rebuild_ms: 1055.014,
            restore_ms: Some(12.345),
            prefill_ms: Some(980.123),
            snapshot_ms: Some(61.546),
            reprime_ms: Some(1.0),
        };
        let payload = build_kv_compacted_payload(Some(756), 4, "SPEAK_ONSET", Some(stats));
        assert_eq!(payload["chunk_index"], 756);
        assert_eq!(payload["turn_id"], 4);
        assert_eq!(payload["trigger"], "SPEAK_ONSET");
        assert_eq!(payload["rebuild_mode"], "incremental");
        assert_eq!(payload["prefill_tokens"], 14);
        assert_eq!(payload["rebuild_ms"], 1055.014);
        assert_eq!(payload["restore_ms"], 12.345);
        assert_eq!(payload["prefill_ms"], 980.123);
        assert_eq!(payload["snapshot_ms"], 61.546);
        assert_eq!(payload["reprime_ms"], 1.0);

        // 2. Fast chunk (latency_ms <= 160.0) emits NO slow_chunk; slow chunk (> 160.0) DOES emit
        //    slow_chunk with mode, step_ms, encode_ms, lm_ms, kv_ms + kv_compacted stage timings.
        let fast_out = LiveP1aChunkOutput {
            chunk_index: 10,
            turn_id: 1,
            turn_epoch: 1,
            state: P1aLiveState::Listening,
            event: None,
            flush_playback: false,
            text_delta: String::new(),
            audio_pcm_24k: None,
            audio_frame_count: 0,
            p_spk: 0.05,
            p_bc: 0.01,
            p_barge: 0.0,
            rms_db: -42.0,
            snr_db: 1.0,
            is_speech: false,
            latency_ms: 160.0,
            stage_timings: ChunkStageTimings {
                encode_ms: Some(12.0),
                lm_ms: Some(25.0),
                kv_ms: None,
            },
            gate_ms: 0.1,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 0,
            turn_audio_ms: 0,
            echo_corr: 0.0,
            echo_resid_rms_db: -42.0,
            echo_suppressed: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
            completed_clauses: Vec::new(),
            is_clause_audio_chunk: false,
            barge_in_flushed_samples: 0,
            barge_in_interrupted_source: None,
            barge_in_spoken_prefix: None,
            interface_mismatch: None,
            playback_gain: None,
            acoustic_trace: Default::default(),
        };
        let fast_events = chunk_output_to_duplex_events(&fast_out, None, |s| s.to_string());
        assert!(
            !fast_events
                .iter()
                .any(|e| matches!(e, DuplexEvent::SlowChunk { .. })),
            "chunk at exact 160.0 ms boundary must not emit slow_chunk"
        );

        let slow_out = LiveP1aChunkOutput {
            chunk_index: 756,
            turn_id: 4,
            turn_epoch: 4,
            state: P1aLiveState::Speaking,
            event: Some("UTTERANCE_EOS".into()),
            latency_ms: 1_089.5,
            stage_timings: ChunkStageTimings {
                encode_ms: Some(14.2),
                lm_ms: Some(31.8),
                kv_ms: Some(1_043.25),
            },
            kv_compacted: true,
            kv_compaction: Some(stats),
            ..fast_out
        };
        let slow_events = chunk_output_to_duplex_events(&slow_out, None, |s| s.to_string());
        assert!(
            slow_events
                .iter()
                .any(|e| matches!(e, DuplexEvent::SlowChunk { .. })),
            "chunk > 160.0 ms must emit SlowChunk"
        );

        let mut proj = FlywheelJsonlProjection::new("2026-12-31T13:44:01.000Z".to_string());
        let slab = MediaSlab::default();
        for (i, ev) in slow_events.into_iter().enumerate() {
            proj.apply(
                &LedgerRecord {
                    seq: (i + 1) as u64,
                    ws_epoch: 2,
                    mono_ms: 1000,
                    utc_ts: None,
                    turn_id: 4,
                    turn_epoch: 4,
                    event: ev,
                    media: None,
                },
                &slab,
            );
        }
        let jsonl = proj.drain_event_lines().join("\n");
        let parsed = parse_flywheel_jsonl_to_records(&jsonl).expect("roundtrip parse events.jsonl");

        let slow_rec = parsed
            .iter()
            .find_map(|r| match &r.event {
                DuplexEvent::SlowChunk {
                    chunk_index,
                    mode,
                    step_ms,
                    encode_ms,
                    lm_ms,
                    kv_ms,
                    event,
                    ..
                } => Some((
                    *chunk_index,
                    mode.as_str(),
                    *step_ms,
                    *encode_ms,
                    *lm_ms,
                    *kv_ms,
                    event.as_deref(),
                )),
                _ => None,
            })
            .expect("slow_chunk parsed back");
        assert_eq!(
            slow_rec,
            (
                756,
                "SPEAKING",
                1_089.5,
                Some(14.2),
                Some(31.8),
                Some(1_043.25),
                Some("UTTERANCE_EOS"),
            )
        );

        let kv_meta = parsed
            .iter()
            .find_map(|r| match &r.event {
                DuplexEvent::KvCompacted { kv_compaction, .. } => *kv_compaction,
                _ => None,
            })
            .expect("kv_compacted parsed back");
        assert_eq!(kv_meta.prefill_tokens, 14);
        assert_eq!(kv_meta.rebuild_ms, 1055.014);
        assert_eq!(kv_meta.restore_ms, Some(12.345));
        assert_eq!(kv_meta.prefill_ms, Some(980.123));
        assert_eq!(kv_meta.snapshot_ms, Some(61.546));
        assert_eq!(kv_meta.reprime_ms, Some(1.0));

        // 3. Backward compatibility: legacy kv_compacted line without stage timings parses cleanly.
        let legacy_line = r#"{"ts":"2026-12-31T13:41:46.318Z","ws_epoch":2,"event":"kv_compacted","data":{"chunk_index":18,"turn_id":1,"trigger":"SPEAK_ONSET","rebuild_mode":"incremental","prefill_tokens":13,"rebuild_ms":34.538}}"#;
        let legacy_recs = parse_flywheel_jsonl_to_records(legacy_line).expect("legacy parse");
        match &legacy_recs[0].event {
            DuplexEvent::KvCompacted {
                kv_compaction: Some(meta),
                ..
            } => {
                assert_eq!(meta.prefill_tokens, 13);
                assert_eq!(meta.rebuild_ms, 34.538);
                assert_eq!(meta.restore_ms, None);
                assert_eq!(meta.prefill_ms, None);
                assert_eq!(meta.snapshot_ms, None);
                assert_eq!(meta.reprime_ms, None);
            }
            other => panic!("expected KvCompacted, got {other:?}"),
        }
    }
}
