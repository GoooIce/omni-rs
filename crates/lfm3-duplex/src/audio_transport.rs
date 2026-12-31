//! M5 `DuplexAudioTransport` 3-entry-point transport seam decoupling full-duplex audio I/O from
//! `TurnStateCore` and `TurnSessionShell`.
//!
//! Strictly 3 trait entry points:
//! 1. [`DuplexAudioTransport::recv_uplink`] -> `Option<UplinkPacket>`
//! 2. [`DuplexAudioTransport::send_downlink`] -> `Result<()>`
//! 3. [`DuplexAudioTransport::flush_playback`] -> `Result<()>`
//!
//! Hard transport invariants enforced across all 3 adapters (`WebSocketBrowserAdapter`,
//! `InMemoryChannelTransportAdapter`, and `MacOsCoreAudioVpioAdapter`):
//! - **Zero silent frame drops**: any backpressure discard increments `dropped_before` on the
//!   subsequent delivered `UplinkPacket::AudioChunk` and surfaces into `TurnStateCore` +
//!   `events.jsonl` (`uplink_dropped_chunks`).
//! - **Strict monotonic sequence numbers**: `seq` starts at 1 and strictly increases on every
//!   delivered `UplinkPacket::AudioChunk` (`seq_n > seq_{n-1}`).
//! - **Atomic playback flush with zero residue**: `flush_playback(turn_epoch)` atomically clears
//!   all buffered playback audio and rejects any late-arriving audio frames from epochs `<
//!   turn_epoch`.

use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

use tokio::{
    io::{AsyncRead, AsyncWrite},
    sync::{Notify, mpsc as tokio_mpsc, oneshot},
};

use crate::{
    acoustic_frontend::PlaybackGainDirective,
    error::{DuplexError, Result},
    http_codec::pcm_le_i16_bytes_to_f32,
    p1a_protocol::{P1aClientControl, P1aServerMessage},
    p1a_transport::{
        WsMessage, pcm_i16_to_le_bytes, send_superseded_and_close_async,
        spawn_ws_reader_task_generic, write_chunk_audio_async, write_ws_binary_async,
        write_ws_close_async, write_ws_pong_async, write_ws_server_msg_async,
        write_ws_with_timeout,
    },
    protocol::AUDIO_IN_SAMPLES_PER_CHUNK,
};

/// Borrowed `Send` future alias keeping [`DuplexAudioTransport`] dyn-compatible and `select!`-ready.
pub type TransportFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Uplink packet delivered from a client or local audio hardware into the duplex session loop.
#[derive(Clone, Debug, PartialEq)]
pub enum UplinkPacket {
    AudioChunk {
        /// Strictly monotonically increasing 1-based sequence number (`seq_n > seq_{n-1}`).
        seq: u64,
        /// Exact count of uplink audio chunks dropped due to backpressure immediately before this
        /// chunk (0 when no frames were dropped; never silently discards audio).
        dropped_before: u64,
        /// 16 kHz mono `f32` PCM samples (typically 2,560 samples = 160 ms).
        pcm_16k: Vec<f32>,
        /// Optional 16 kHz mono system-media reference chunk (macOS 14.2+ ProcessTap / loopback).
        media_ref_16k: Option<Vec<f32>>,
        /// Monotonic capture timestamp in milliseconds.
        capture_ts_ms: u64,
    },
    Control(P1aClientControl),
}

/// Downlink packet dispatched from the duplex session loop to a client or local playback hardware.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum DownlinkPacket {
    Control(P1aServerMessage),
    AudioPcm24k {
        turn_epoch: u64,
        pcm_24k: Vec<f32>,
    },
    AudioPcm24kI16 {
        turn_epoch: u64,
        pcm_24k_i16: Vec<i16>,
    },
    /// Smooth playback gain ramp directive (`SoftDuck` / `Resume` / `RestoreUnity`).
    PlaybackGain(PlaybackGainDirective),
    CloseSuperseded,
}

/// Narrow 3-entry-point full-duplex audio + control transport seam.
pub trait DuplexAudioTransport: Send {
    /// Entry point 1: Receive the next uplink audio chunk or control command.
    ///
    /// Returns `None` once the transport closes cleanly or hits a fatal read error.
    /// Implementations MUST be cancellation-safe when polled inside `tokio::select!`.
    fn recv_uplink(&mut self) -> TransportFuture<'_, Option<UplinkPacket>>;

    /// Entry point 2: Send a downlink control message or 24 kHz playback audio chunk.
    fn send_downlink(&mut self, packet: DownlinkPacket) -> TransportFuture<'_, Result<()>>;

    /// Entry point 3: Atomically flush all pending playback audio and fence out stale epochs
    /// `< turn_epoch`, guaranteeing zero audio residue on barge-in.
    fn flush_playback(&mut self, turn_epoch: u64) -> Result<()>;
}

// ============================================================================
// Adapter (a): WebSocketBrowserAdapter (RFC 6455 over p1a_transport.rs)
// ============================================================================

enum WsOutCmd {
    Control {
        msg: P1aServerMessage,
        ack: Option<oneshot::Sender<std::io::Result<()>>>,
    },
    AudioPcm24k {
        turn_epoch: u64,
        enqueued_flush_gen: u64,
        pcm_24k: Vec<f32>,
        ack: oneshot::Sender<std::io::Result<()>>,
    },
    AudioPcm24kI16 {
        turn_epoch: u64,
        enqueued_flush_gen: u64,
        pcm_24k_i16: Vec<i16>,
        ack: oneshot::Sender<std::io::Result<()>>,
    },
    Pong(Vec<u8>),
    Close {
        ack: oneshot::Sender<std::io::Result<()>>,
    },
    SupersededAndClose {
        ack: oneshot::Sender<std::io::Result<()>>,
    },
}

/// RFC 6455 WebSocket browser adapter wrapping `p1a_transport.rs`.
///
/// Preserves 100% wire compatibility with `p1a_ui.html` (binary i16 LE 16 kHz uplink / 24 kHz
/// downlink, JSON control frames, `Ping`/`Pong`, `superseded` takeover close, and frontend
/// `client_telemetry.dropped_chunks` reporting) while keeping `recv_uplink` strictly
/// cancellation-safe inside `tokio::select!`.
pub struct WebSocketBrowserAdapter {
    t0: Instant,
    next_seq: u64,
    ws_in_rx: tokio_mpsc::Receiver<std::io::Result<Option<WsMessage>>>,
    ws_out_tx: tokio_mpsc::UnboundedSender<WsOutCmd>,
    reader_task: tokio::task::JoinHandle<()>,
    writer_task: tokio::task::JoinHandle<()>,
    flush_gen: Arc<AtomicU64>,
    min_playable_epoch: Arc<AtomicU64>,
    flush_count: u64,
    disconnect_reason: Option<String>,
    pending_close_ack: Option<oneshot::Receiver<std::io::Result<()>>>,
    closed: bool,
}

impl WebSocketBrowserAdapter {
    /// Constructs a cancellation-safe RFC 6455 WebSocket transport over any async read/write pair
    /// (production `OwnedReadHalf`/`OwnedWriteHalf` or in-memory `tokio::io::duplex`).
    pub fn new<R, W>(reader: R, mut writer: W) -> Self
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let (ws_in_rx, reader_task) = spawn_ws_reader_task_generic(reader);
        let (ws_out_tx, mut ws_out_rx) = tokio_mpsc::unbounded_channel::<WsOutCmd>();
        let flush_gen = Arc::new(AtomicU64::new(0));
        let min_playable_epoch = Arc::new(AtomicU64::new(0));
        let flush_gen_w = Arc::clone(&flush_gen);
        let min_epoch_w = Arc::clone(&min_playable_epoch);

        let writer_task = tokio::spawn(async move {
            while let Some(cmd) = ws_out_rx.recv().await {
                match cmd {
                    WsOutCmd::Control { msg, ack } => {
                        let res = write_ws_server_msg_async(&mut writer, &msg).await;
                        if let Some(tx) = ack {
                            let _ = tx.send(res);
                        }
                    }
                    WsOutCmd::AudioPcm24k {
                        turn_epoch,
                        enqueued_flush_gen,
                        pcm_24k,
                        ack,
                    } => {
                        let stale = enqueued_flush_gen < flush_gen_w.load(Ordering::Acquire)
                            || turn_epoch < min_epoch_w.load(Ordering::Acquire);
                        let res = if stale {
                            Ok(())
                        } else {
                            write_chunk_audio_async(&mut writer, Some(pcm_24k.as_slice())).await
                        };
                        let _ = ack.send(res);
                    }
                    WsOutCmd::AudioPcm24kI16 {
                        turn_epoch,
                        enqueued_flush_gen,
                        pcm_24k_i16,
                        ack,
                    } => {
                        let stale = enqueued_flush_gen < flush_gen_w.load(Ordering::Acquire)
                            || turn_epoch < min_epoch_w.load(Ordering::Acquire);
                        let res = if stale || pcm_24k_i16.is_empty() {
                            Ok(())
                        } else {
                            let raw = pcm_i16_to_le_bytes(&pcm_24k_i16);
                            write_ws_with_timeout(write_ws_binary_async(&mut writer, &raw)).await
                        };
                        let _ = ack.send(res);
                    }
                    WsOutCmd::Pong(payload) => {
                        let _ =
                            write_ws_with_timeout(write_ws_pong_async(&mut writer, &payload)).await;
                    }
                    WsOutCmd::Close { ack } => {
                        let res = write_ws_with_timeout(write_ws_close_async(&mut writer)).await;
                        let _ = ack.send(res);
                        break;
                    }
                    WsOutCmd::SupersededAndClose { ack } => {
                        send_superseded_and_close_async(&mut writer).await;
                        let _ = ack.send(Ok(()));
                        break;
                    }
                }
            }
        });

        Self {
            t0: Instant::now(),
            next_seq: 0,
            ws_in_rx,
            ws_out_tx,
            reader_task,
            writer_task,
            flush_gen,
            min_playable_epoch,
            flush_count: 0,
            disconnect_reason: None,
            pending_close_ack: None,
            closed: false,
        }
    }

    pub fn is_uplink_empty(&self) -> bool {
        self.ws_in_rx.is_empty()
    }

    pub fn disconnect_reason(&self) -> Option<&str> {
        self.disconnect_reason.as_deref()
    }

    pub fn flush_count(&self) -> u64 {
        self.flush_count
    }

    pub fn min_playable_epoch(&self) -> u64 {
        self.min_playable_epoch.load(Ordering::Acquire)
    }

    fn send_protocol_error(&self, message: String) {
        let _ = self.ws_out_tx.send(WsOutCmd::Control {
            msg: P1aServerMessage::error(message),
            ack: None,
        });
    }
}

impl DuplexAudioTransport for WebSocketBrowserAdapter {
    fn recv_uplink(&mut self) -> TransportFuture<'_, Option<UplinkPacket>> {
        Box::pin(async move {
            if self.closed {
                return None;
            }
            if let Some(rx) = self.pending_close_ack.as_mut() {
                let _ = rx.await;
                self.pending_close_ack = None;
                self.disconnect_reason = Some("client_close".to_string());
                self.closed = true;
                return None;
            }
            loop {
                let msg = match self.ws_in_rx.recv().await {
                    Some(Ok(Some(m))) => m,
                    Some(Ok(None)) | None => {
                        self.disconnect_reason = Some("client_eof".to_string());
                        self.closed = true;
                        return None;
                    }
                    Some(Err(e)) => {
                        self.disconnect_reason = Some(format!("read_error: {e}"));
                        self.closed = true;
                        return None;
                    }
                };
                match msg {
                    WsMessage::Close => {
                        let (ack_tx, ack_rx) = oneshot::channel();
                        if self.ws_out_tx.send(WsOutCmd::Close { ack: ack_tx }).is_ok() {
                            self.pending_close_ack = Some(ack_rx);
                            if let Some(rx) = self.pending_close_ack.as_mut() {
                                let _ = rx.await;
                            }
                            self.pending_close_ack = None;
                        }
                        self.disconnect_reason = Some("client_close".to_string());
                        self.closed = true;
                        return None;
                    }
                    WsMessage::Ping(payload) => {
                        if self.ws_out_tx.send(WsOutCmd::Pong(payload)).is_err() {
                            self.disconnect_reason = Some("write_pong_error: writer_closed".into());
                            self.closed = true;
                            return None;
                        }
                    }
                    WsMessage::Pong(_) => {}
                    WsMessage::Text(text) => {
                        match serde_json::from_str::<P1aClientControl>(&text) {
                            Ok(parsed) => return Some(UplinkPacket::Control(parsed)),
                            Err(e) => {
                                self.send_protocol_error(format!("invalid control JSON: {e}"));
                            }
                        }
                    }
                    WsMessage::Binary(bytes) => {
                        let pcm_16k = match pcm_le_i16_bytes_to_f32(&bytes) {
                            Ok(v) => v,
                            Err(e) => {
                                self.send_protocol_error(e.to_string());
                                continue;
                            }
                        };
                        if pcm_16k.len() > AUDIO_IN_SAMPLES_PER_CHUNK * 2 {
                            self.send_protocol_error(format!(
                                "audio frame has {} samples, expected <= {} (160 ms @ 16 kHz)",
                                pcm_16k.len(),
                                AUDIO_IN_SAMPLES_PER_CHUNK
                            ));
                            continue;
                        }
                        self.next_seq = self.next_seq.saturating_add(1);
                        let capture_ts_ms = self.t0.elapsed().as_millis() as u64;
                        return Some(UplinkPacket::AudioChunk {
                            seq: self.next_seq,
                            dropped_before: 0,
                            pcm_16k,
                            media_ref_16k: None,
                            capture_ts_ms,
                        });
                    }
                }
            }
        })
    }

    fn send_downlink(&mut self, packet: DownlinkPacket) -> TransportFuture<'_, Result<()>> {
        Box::pin(async move {
            let (ack_tx, ack_rx) = oneshot::channel();
            let flush_gen = self.flush_gen.load(Ordering::Acquire);
            let cmd = match packet {
                DownlinkPacket::Control(msg) => WsOutCmd::Control {
                    msg,
                    ack: Some(ack_tx),
                },
                DownlinkPacket::AudioPcm24k {
                    turn_epoch,
                    pcm_24k,
                } => WsOutCmd::AudioPcm24k {
                    turn_epoch,
                    enqueued_flush_gen: flush_gen,
                    pcm_24k,
                    ack: ack_tx,
                },
                DownlinkPacket::AudioPcm24kI16 {
                    turn_epoch,
                    pcm_24k_i16,
                } => WsOutCmd::AudioPcm24kI16 {
                    turn_epoch,
                    enqueued_flush_gen: flush_gen,
                    pcm_24k_i16,
                    ack: ack_tx,
                },
                DownlinkPacket::PlaybackGain(directive) => WsOutCmd::Control {
                    msg: P1aServerMessage::playback_gain(directive),
                    ack: Some(ack_tx),
                },
                DownlinkPacket::CloseSuperseded => {
                    self.closed = true;
                    WsOutCmd::SupersededAndClose { ack: ack_tx }
                }
            };
            self.ws_out_tx
                .send(cmd)
                .map_err(|_| DuplexError::Protocol("ws_writer_closed".into()))?;
            ack_rx
                .await
                .map_err(|_| DuplexError::Protocol("ws_writer_dropped".into()))?
                .map_err(|e| DuplexError::Protocol(format!("ws_write_error: {e}")))
        })
    }

    fn flush_playback(&mut self, turn_epoch: u64) -> Result<()> {
        self.flush_gen.fetch_add(1, Ordering::AcqRel);
        self.min_playable_epoch
            .fetch_max(turn_epoch, Ordering::AcqRel);
        self.flush_count = self.flush_count.saturating_add(1);
        Ok(())
    }
}

impl Drop for WebSocketBrowserAdapter {
    fn drop(&mut self) {
        self.reader_task.abort();
        self.writer_task.abort();
    }
}

// ============================================================================
// Adapter (b): InMemoryChannelTransportAdapter (Zero-Socket Full-Duplex Seam)
// ============================================================================

/// Result of pushing one uplink audio chunk into [`InMemoryTransportPeer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UplinkPushOutcome {
    /// Whether the queue was already full and evicted the oldest stale chunk.
    pub evicted_oldest: bool,
    /// Cumulative uplink chunks dropped so far across the channel lifetime.
    pub total_dropped: u64,
}

struct QueuedUplinkAudio {
    dropped_before: u64,
    pcm_16k: Vec<f32>,
    media_ref_16k: Option<Vec<f32>>,
    capture_ts_ms: u64,
}

struct InMemoryChannelShared {
    uplink_cap: usize,
    downlink_audio_cap_samples: usize,
    uplink_controls: VecDeque<P1aClientControl>,
    uplink_audio: VecDeque<QueuedUplinkAudio>,
    pending_dropped_before: u64,
    total_uplink_dropped: u64,
    uplink_closed: bool,

    downlink_controls: VecDeque<P1aServerMessage>,
    downlink_playback_gains: VecDeque<PlaybackGainDirective>,
    downlink_playback_pcm: VecDeque<f32>,
    downlink_audio_dropped_samples: u64,
    min_playable_epoch: u64,
    flush_count: u64,
    last_flushed_epoch: Option<u64>,
    superseded: bool,
}

/// Zero-socket in-memory [`DuplexAudioTransport`] adapter for deterministic integration tests,
/// backpressure accounting verification, and atomic `flush_playback` contract checks.
pub struct InMemoryChannelTransportAdapter {
    shared: Arc<Mutex<InMemoryChannelShared>>,
    uplink_notify: Arc<Notify>,
    downlink_notify: Arc<Notify>,
    next_seq: u64,
    closed_flag: Arc<AtomicBool>,
}

/// Peer handle paired with [`InMemoryChannelTransportAdapter`] simulating a client or audio device.
#[derive(Clone)]
pub struct InMemoryTransportPeer {
    shared: Arc<Mutex<InMemoryChannelShared>>,
    uplink_notify: Arc<Notify>,
    downlink_notify: Arc<Notify>,
    closed_flag: Arc<AtomicBool>,
}

impl InMemoryChannelTransportAdapter {
    /// Creates a connected `(adapter, peer)` pair with explicit bounded capacities.
    ///
    /// - `uplink_audio_cap_chunks`: fixed chunk capacity of the uplink audio ring (`>= 1`).
    ///   When full, the oldest unconsumed audio chunk is evicted and its drop count is folded
    ///   into `dropped_before` on the next delivered chunk (zero silent frame drops).
    /// - `downlink_audio_cap_samples`: fixed sample capacity of the 24 kHz playback buffer.
    pub fn pair(
        uplink_audio_cap_chunks: usize,
        downlink_audio_cap_samples: usize,
    ) -> (Self, InMemoryTransportPeer) {
        let shared = Arc::new(Mutex::new(InMemoryChannelShared {
            uplink_cap: uplink_audio_cap_chunks.max(1),
            downlink_audio_cap_samples: downlink_audio_cap_samples.max(3840),
            uplink_controls: VecDeque::new(),
            uplink_audio: VecDeque::with_capacity(uplink_audio_cap_chunks.max(1)),
            pending_dropped_before: 0,
            total_uplink_dropped: 0,
            uplink_closed: false,
            downlink_controls: VecDeque::new(),
            downlink_playback_gains: VecDeque::new(),
            downlink_playback_pcm: VecDeque::new(),
            downlink_audio_dropped_samples: 0,
            min_playable_epoch: 0,
            flush_count: 0,
            last_flushed_epoch: None,
            superseded: false,
        }));
        let uplink_notify = Arc::new(Notify::new());
        let downlink_notify = Arc::new(Notify::new());
        let closed_flag = Arc::new(AtomicBool::new(false));
        let adapter = Self {
            shared: Arc::clone(&shared),
            uplink_notify: Arc::clone(&uplink_notify),
            downlink_notify: Arc::clone(&downlink_notify),
            next_seq: 0,
            closed_flag: Arc::clone(&closed_flag),
        };
        let peer = InMemoryTransportPeer {
            shared,
            uplink_notify,
            downlink_notify,
            closed_flag,
        };
        (adapter, peer)
    }

    /// Creates a connected pair with standard defaults (8 uplink chunks = 1.28 s, 4 s playback).
    pub fn with_defaults() -> (Self, InMemoryTransportPeer) {
        Self::pair(8, 24_000 * 4)
    }

    /// Returns `true` when no queued uplink control or audio chunks are waiting.
    pub fn is_uplink_empty(&self) -> bool {
        let guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        guard.uplink_controls.is_empty() && guard.uplink_audio.is_empty()
    }
}

impl DuplexAudioTransport for InMemoryChannelTransportAdapter {
    fn recv_uplink(&mut self) -> TransportFuture<'_, Option<UplinkPacket>> {
        Box::pin(async move {
            loop {
                let notified = self.uplink_notify.notified();
                {
                    let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(ctrl) = guard.uplink_controls.pop_front() {
                        return Some(UplinkPacket::Control(ctrl));
                    }
                    if let Some(chunk) = guard.uplink_audio.pop_front() {
                        self.next_seq = self.next_seq.saturating_add(1);
                        return Some(UplinkPacket::AudioChunk {
                            seq: self.next_seq,
                            dropped_before: chunk.dropped_before,
                            pcm_16k: chunk.pcm_16k,
                            media_ref_16k: chunk.media_ref_16k,
                            capture_ts_ms: chunk.capture_ts_ms,
                        });
                    }
                    if guard.uplink_closed {
                        return None;
                    }
                }
                notified.await;
            }
        })
    }

    fn send_downlink(&mut self, packet: DownlinkPacket) -> TransportFuture<'_, Result<()>> {
        Box::pin(async move {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            match packet {
                DownlinkPacket::Control(msg) => {
                    guard.downlink_controls.push_back(msg);
                }
                DownlinkPacket::AudioPcm24k {
                    turn_epoch,
                    pcm_24k,
                } => {
                    if turn_epoch >= guard.min_playable_epoch {
                        push_bounded_playback_samples(&mut guard, &pcm_24k);
                    }
                }
                DownlinkPacket::AudioPcm24kI16 {
                    turn_epoch,
                    pcm_24k_i16,
                } => {
                    if turn_epoch >= guard.min_playable_epoch {
                        let pcm_f32: Vec<f32> = pcm_24k_i16
                            .iter()
                            .map(|&s| f32::from(s) / 32768.0)
                            .collect();
                        push_bounded_playback_samples(&mut guard, &pcm_f32);
                    }
                }
                DownlinkPacket::PlaybackGain(directive) => {
                    guard.downlink_playback_gains.push_back(directive);
                    guard
                        .downlink_controls
                        .push_back(P1aServerMessage::playback_gain(directive));
                }
                DownlinkPacket::CloseSuperseded => {
                    guard.superseded = true;
                    guard.uplink_closed = true;
                    self.closed_flag.store(true, Ordering::Release);
                    self.uplink_notify.notify_waiters();
                }
            }
            drop(guard);
            self.downlink_notify.notify_waiters();
            Ok(())
        })
    }

    fn flush_playback(&mut self, turn_epoch: u64) -> Result<()> {
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        guard.downlink_playback_pcm.clear();
        guard.min_playable_epoch = guard.min_playable_epoch.max(turn_epoch);
        guard.flush_count = guard.flush_count.saturating_add(1);
        guard.last_flushed_epoch = Some(turn_epoch);
        drop(guard);
        self.downlink_notify.notify_waiters();
        Ok(())
    }
}

fn push_bounded_playback_samples(guard: &mut InMemoryChannelShared, samples: &[f32]) {
    let cap = guard.downlink_audio_cap_samples;
    if samples.len() >= cap {
        let dropped = guard
            .downlink_playback_pcm
            .len()
            .saturating_add(samples.len() - cap) as u64;
        guard.downlink_audio_dropped_samples =
            guard.downlink_audio_dropped_samples.saturating_add(dropped);
        guard.downlink_playback_pcm.clear();
        guard
            .downlink_playback_pcm
            .extend(&samples[samples.len() - cap..]);
        return;
    }
    let excess = guard
        .downlink_playback_pcm
        .len()
        .saturating_add(samples.len())
        .saturating_sub(cap);
    if excess > 0 {
        guard.downlink_playback_pcm.drain(..excess);
        guard.downlink_audio_dropped_samples = guard
            .downlink_audio_dropped_samples
            .saturating_add(excess as u64);
    }
    guard.downlink_playback_pcm.extend(samples.iter().copied());
}

impl InMemoryTransportPeer {
    /// Non-blocking uplink audio push enforcing the zero-silent-drop backpressure invariant.
    ///
    /// When the bounded uplink queue is full, evicts the oldest queued chunk and folds `1 +
    /// evicted.dropped_before` into the next surviving chunk's `dropped_before` field so
    /// `delivered + sum(dropped_before) == total_pushed` holds identically.
    pub fn push_audio_chunk(&self, pcm_16k: Vec<f32>, capture_ts_ms: u64) -> UplinkPushOutcome {
        self.push_audio_chunk_with_media_ref(pcm_16k, None, capture_ts_ms)
    }

    pub fn push_audio_chunk_with_media_ref(
        &self,
        pcm_16k: Vec<f32>,
        media_ref_16k: Option<Vec<f32>>,
        capture_ts_ms: u64,
    ) -> UplinkPushOutcome {
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let mut evicted_oldest = false;
        if guard.uplink_audio.len() >= guard.uplink_cap {
            evicted_oldest = true;
            guard.total_uplink_dropped = guard.total_uplink_dropped.saturating_add(1);
            if let Some(evicted) = guard.uplink_audio.pop_front() {
                let carry = evicted.dropped_before.saturating_add(1);
                if let Some(front) = guard.uplink_audio.front_mut() {
                    front.dropped_before = front.dropped_before.saturating_add(carry);
                } else {
                    guard.pending_dropped_before =
                        guard.pending_dropped_before.saturating_add(carry);
                }
            }
        }
        let dropped_before = guard.pending_dropped_before;
        guard.pending_dropped_before = 0;
        guard.uplink_audio.push_back(QueuedUplinkAudio {
            dropped_before,
            pcm_16k,
            media_ref_16k,
            capture_ts_ms,
        });
        let total_dropped = guard.total_uplink_dropped;
        drop(guard);
        self.uplink_notify.notify_one();
        UplinkPushOutcome {
            evicted_oldest,
            total_dropped,
        }
    }

    /// Enqueues a client control command without silently dropping it.
    pub fn push_control(&self, control: P1aClientControl) {
        {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            guard.uplink_controls.push_back(control);
        }
        self.uplink_notify.notify_one();
    }

    /// Signals EOF on the uplink side once all buffered packets are drained.
    pub fn close(&self) {
        {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            guard.uplink_closed = true;
        }
        self.closed_flag.store(true, Ordering::Release);
        self.uplink_notify.notify_waiters();
    }

    pub fn is_closed(&self) -> bool {
        self.closed_flag.load(Ordering::Acquire)
    }

    pub fn total_uplink_dropped(&self) -> u64 {
        self.shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_uplink_dropped
    }

    pub fn playback_buffered_samples(&self) -> usize {
        self.shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .downlink_playback_pcm
            .len()
    }

    pub fn drain_playback_pcm(&self) -> Vec<f32> {
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        guard.downlink_playback_pcm.drain(..).collect()
    }

    pub fn drain_controls(&self) -> Vec<P1aServerMessage> {
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        guard.downlink_controls.drain(..).collect()
    }

    pub fn drain_playback_gains(&self) -> Vec<PlaybackGainDirective> {
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        guard.downlink_playback_gains.drain(..).collect()
    }

    pub async fn recv_control(&self) -> Option<P1aServerMessage> {
        loop {
            let notified = self.downlink_notify.notified();
            {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(msg) = guard.downlink_controls.pop_front() {
                    return Some(msg);
                }
                if guard.superseded {
                    return None;
                }
            }
            notified.await;
        }
    }

    pub fn flush_count(&self) -> u64 {
        self.shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .flush_count
    }

    pub fn last_flushed_epoch(&self) -> Option<u64> {
        self.shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_flushed_epoch
    }

    pub fn is_superseded(&self) -> bool {
        self.shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .superseded
    }
}
