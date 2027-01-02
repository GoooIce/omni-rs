//! Resident Python MPS `60.31M Causal Vocos V2` waveform synthesis sidecar client,
//! per-stream [`WaveformPort`] handle, and [`FailOpenWaveformAdapter`] resilience decorator.
//!
//! Mirrors the battle-tested OS subprocess lifecycle patterns of [`crate::transcriber::SubprocessR2t2AsrAdapter`]:
//! - Spawned once per [`crate::P1aDuplexEngine`] startup (zero per-clause fork/spawn).
//! - Dedicated lossy-UTF-8 stderr drain thread (`lfm3-duplex-vocos-stderr`, never SIGPIPEs).
//! - Dedicated I/O worker thread (`lfm3-duplex-vocos-io`) enforcing bounded `chunk_timeout` so a
//!   wedged child never blocks the `160 ms` GPU thread.
//! - Monotonic global `StreamEpoch` allocator across concurrent/sequential logical streams.
//! - Immediate `kill + wait` zombie reaping on crash, timeout, protocol error, or `Drop`.
//! - [`FailOpenWaveformAdapter`] degrades atomically on primary failure and renders the **exact
//!   same current batch** on `LiquidCodec`, while propagating `WaveformError::Depth` untouched.

pub mod wire;

use std::{
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self as std_mpsc, RecvTimeoutError, TrySendError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use omni_lfm3::{
    RenderedWaveform, StreamEpoch, WaveformBatch, WaveformCapabilities, WaveformError,
    WaveformInputKind, WaveformPort,
};

use crate::{
    error::{DuplexError, Result},
    protocol::AUDIO_OUT_SAMPLE_RATE,
};

use self::wire::{
    VocosInitRequest, VocosReadyResponse, VocosRequest, VocosResponse, read_response, write_request,
};

/// Default repository-relative worker script path for the Python MPS `Vocos V2` sidecar.
pub const DEFAULT_VOCOS_SIDECAR_SCRIPT: &str = "experiments/lfm3_duplex/vocos_v2_sidecar_worker.py";
/// Default startup handshake deadline (`60 s`).
pub const DEFAULT_VOCOS_STARTUP_TIMEOUT: Duration = Duration::from_secs(60);
/// Default per-flush RPC deadline (`500 ms`) protecting the `160 ms` duplex GPU loop.
pub const DEFAULT_VOCOS_CHUNK_TIMEOUT: Duration = Duration::from_millis(500);

const CHILD_GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(500);
const CRASH_REAP_POLL_WINDOW: Duration = Duration::from_millis(100);
const IO_QUEUE_CAPACITY: usize = 64;

/// Configuration for launching the resident Python MPS `Vocos V2` sidecar worker.
#[derive(Clone, Debug)]
pub struct VocosSidecarConfig {
    /// Executable path (e.g. `python3`, `.venv/bin/python`, or a standalone mock worker binary).
    pub command: PathBuf,
    /// Optional worker script passed as first argument when invoking Python.
    pub script_path: Option<PathBuf>,
    /// Optional `.safetensors` weights file (`best_post_gan.safetensors`).
    pub weights_path: Option<PathBuf>,
    /// Optional extra CLI arguments forwarded to the child process.
    pub extra_args: Vec<String>,
    /// Target compute device (`"auto"`, `"mps"`, `"cuda"`, `"cpu"`).
    pub device: String,
    /// Compute precision (`"bf16"` or `"fp32"`).
    pub dtype: String,
    /// Expected output PCM sample rate (`24_000` Hz).
    pub sample_rate: u32,
    /// Number of 160 ms chunks to warm up during `Init -> Ready` handshake.
    pub warmup_chunks: usize,
    /// Bounded startup handshake deadline.
    pub startup_timeout: Duration,
    /// Bounded per-chunk synthesis RPC deadline.
    pub chunk_timeout: Duration,
}

impl Default for VocosSidecarConfig {
    fn default() -> Self {
        Self {
            command: PathBuf::from("python3"),
            script_path: Some(PathBuf::from(DEFAULT_VOCOS_SIDECAR_SCRIPT)),
            weights_path: None,
            extra_args: Vec::new(),
            device: "auto".into(),
            dtype: "bf16".into(),
            sample_rate: AUDIO_OUT_SAMPLE_RATE,
            warmup_chunks: 2,
            startup_timeout: DEFAULT_VOCOS_STARTUP_TIMEOUT,
            chunk_timeout: DEFAULT_VOCOS_CHUNK_TIMEOUT,
        }
    }
}

/// Startup metadata returned by the child worker in [`VocosResponse::Ready`].
#[derive(Clone, Debug, PartialEq)]
pub struct VocosSidecarStats {
    pub child_pid: u32,
    pub sample_rate: u32,
    pub hidden_dim: usize,
    pub device: String,
    pub params_m: f64,
    pub warmup_ms: f64,
}

enum VocosIoCmd {
    Render {
        epoch: StreamEpoch,
        finalize: bool,
        num_frames: u32,
        hidden_dim: u32,
        hiddens_f32: Vec<f32>,
        reply: std_mpsc::SyncSender<std::result::Result<Vec<f32>, WaveformError>>,
    },
    Reset {
        through_epoch: StreamEpoch,
    },
    Shutdown,
}

struct VocosLifecycle {
    child: Mutex<Option<Child>>,
    cmd_tx: Mutex<Option<std_mpsc::SyncSender<VocosIoCmd>>>,
    degraded: Arc<AtomicBool>,
    shutting_down: AtomicBool,
}

impl VocosLifecycle {
    fn new(child: Child, cmd_tx: std_mpsc::SyncSender<VocosIoCmd>) -> Self {
        Self {
            child: Mutex::new(Some(child)),
            cmd_tx: Mutex::new(Some(cmd_tx)),
            degraded: Arc::new(AtomicBool::new(false)),
            shutting_down: AtomicBool::new(false),
        }
    }

    fn mark_degraded(&self, reason: &str, kill_if_alive: bool) {
        if self.shutting_down.load(Ordering::Acquire) {
            return;
        }
        let was_degraded = self.degraded.swap(true, Ordering::AcqRel);
        if let Ok(mut tx_guard) = self.cmd_tx.lock() {
            let _ = tx_guard.take();
        }
        self.reap_child_after_failure(kill_if_alive);
        if !was_degraded {
            eprintln!(
                "[vocos-sidecar] sidecar degraded ({reason}); failing open immediately to LiquidCodec"
            );
        }
    }

    fn reap_child_after_failure(&self, kill_if_alive: bool) {
        let Ok(mut child_guard) = self.child.lock() else {
            return;
        };
        let Some(ref mut child) = *child_guard else {
            return;
        };
        if kill_if_alive {
            let _ = child.kill();
            let _ = child.wait();
            *child_guard = None;
            return;
        }
        let deadline = Instant::now() + CRASH_REAP_POLL_WINDOW;
        loop {
            match child.try_wait() {
                Ok(Some(_)) | Err(_) => {
                    *child_guard = None;
                    return;
                }
                Ok(None) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(5));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    *child_guard = None;
                    return;
                }
            }
        }
    }
}

type HandshakeOutcome = (
    Result<VocosReadyResponse>,
    BufWriter<ChildStdin>,
    BufReader<ChildStdout>,
);

/// Persistent resident OS subprocess client for `60.31M Causal Vocos V2` (`Send + Sync`).
pub struct SubprocessVocosV2Client {
    lifecycle: Arc<VocosLifecycle>,
    child_pid: u32,
    stats: VocosSidecarStats,
    chunk_timeout: Duration,
    next_epoch: AtomicU64,
    io_thread: Mutex<Option<JoinHandle<()>>>,
    stderr_thread: Mutex<Option<JoinHandle<()>>>,
}

impl SubprocessVocosV2Client {
    /// Spawns the configured Python `Vocos V2` sidecar worker and runs the bounded `Init -> Ready`
    /// handshake.
    pub fn spawn(config: VocosSidecarConfig) -> Result<Self> {
        let exe = config.command.clone();
        let mut owned_args: Vec<String> = Vec::new();
        if let Some(ref script) = config.script_path {
            owned_args.push(script.to_string_lossy().into_owned());
        }
        if let Some(ref weights) = config.weights_path {
            owned_args.push("--weights".into());
            owned_args.push(weights.to_string_lossy().into_owned());
        }
        owned_args.push("--device".into());
        owned_args.push(config.device.clone());
        owned_args.push("--dtype".into());
        owned_args.push(config.dtype.clone());
        owned_args.extend(config.extra_args.iter().cloned());
        let arg_refs: Vec<&str> = owned_args.iter().map(String::as_str).collect();
        Self::spawn_with_command(exe, &arg_refs, config)
    }

    /// Spawns an arbitrary sidecar executable/args (used by [`Self::spawn`] and deterministic
    /// zero-Python OS-pipe lifecycle integration tests).
    pub fn spawn_with_command(
        exe: impl AsRef<Path>,
        args: &[&str],
        config: VocosSidecarConfig,
    ) -> Result<Self> {
        let exe_ref = exe.as_ref();
        let mut child = Command::new(exe_ref)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                DuplexError::Protocol(format!(
                    "spawn Vocos V2 sidecar subprocess {}: {e}",
                    exe_ref.display()
                ))
            })?;

        let child_pid = child.id();
        let child_stdin = child.stdin.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            DuplexError::Protocol("Vocos V2 sidecar child missing piped stdin".into())
        })?;
        let child_stdout = child.stdout.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            DuplexError::Protocol("Vocos V2 sidecar child missing piped stdout".into())
        })?;
        let child_stderr = child.stderr.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            DuplexError::Protocol("Vocos V2 sidecar child missing piped stderr".into())
        })?;

        // Drain stderr continuously (lossy UTF-8 so native Metal/MPS/PyTorch logs never SIGPIPE).
        let stderr_thread = thread::Builder::new()
            .name("lfm3-duplex-vocos-stderr".into())
            .spawn(move || {
                let mut reader = BufReader::new(child_stderr);
                let mut line_buf = Vec::new();
                loop {
                    line_buf.clear();
                    match reader.read_until(b'\n', &mut line_buf) {
                        Ok(0) => break,
                        Ok(_) => {
                            while matches!(line_buf.last(), Some(b'\n' | b'\r')) {
                                line_buf.pop();
                            }
                            let text = String::from_utf8_lossy(&line_buf);
                            eprintln!("[vocos-sidecar] {text}");
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            })
            .map_err(|e| {
                let _ = child.kill();
                let _ = child.wait();
                DuplexError::Protocol(format!("spawn Vocos stderr drain thread: {e}"))
            })?;

        let init_req = VocosInitRequest {
            model_path: config
                .weights_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            device: config.device.clone(),
            dtype: config.dtype.clone(),
            sample_rate: config.sample_rate,
            warmup_chunks: config.warmup_chunks,
        };
        let startup_timeout = config.startup_timeout.max(Duration::from_millis(10));
        let chunk_timeout = config.chunk_timeout.max(Duration::from_millis(10));

        let (hs_tx, hs_rx) = std_mpsc::sync_channel::<HandshakeOutcome>(1);
        let handshake_thread = match thread::Builder::new()
            .name("lfm3-duplex-vocos-handshake".into())
            .spawn(move || {
                let mut stdin_writer = BufWriter::new(child_stdin);
                let mut stdout_reader = BufReader::new(child_stdout);
                let res: Result<VocosReadyResponse> = (|| {
                    write_request(&mut stdin_writer, &VocosRequest::Init(init_req)).map_err(
                        |e| DuplexError::Protocol(format!("write Vocos sidecar Init frame: {e}")),
                    )?;
                    stdin_writer.flush().map_err(|e| {
                        DuplexError::Protocol(format!("flush Vocos sidecar Init frame: {e}"))
                    })?;

                    match read_response(&mut stdout_reader) {
                        Ok(Some(VocosResponse::Ready(ready))) => Ok(ready),
                        Ok(Some(VocosResponse::Error(err))) => Err(DuplexError::Protocol(format!(
                            "Vocos V2 sidecar init failed: {}",
                            err.message
                        ))),
                        Ok(Some(other)) => Err(DuplexError::Protocol(format!(
                            "unexpected frame during Vocos sidecar init handshake: {other:?}"
                        ))),
                        Ok(None) => Err(DuplexError::Protocol(
                            "Vocos V2 sidecar exited before sending Ready".into(),
                        )),
                        Err(e) => Err(DuplexError::Protocol(format!(
                            "read Vocos V2 sidecar Ready frame failed: {e}"
                        ))),
                    }
                })();
                let _ = hs_tx.send((res, stdin_writer, stdout_reader));
            }) {
            Ok(handle) => handle,
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stderr_thread.join();
                return Err(DuplexError::Protocol(format!(
                    "spawn Vocos handshake thread: {e}"
                )));
            }
        };

        let (ready, mut stdin_writer, mut stdout_reader) = match hs_rx.recv_timeout(startup_timeout)
        {
            Ok((Ok(ready), stdin_writer, stdout_reader)) => {
                let _ = handshake_thread.join();
                (ready, stdin_writer, stdout_reader)
            }
            Ok((Err(err), stdin_writer, stdout_reader)) => {
                drop(stdin_writer);
                drop(stdout_reader);
                let _ = child.kill();
                let _ = child.wait();
                let _ = handshake_thread.join();
                let _ = stderr_thread.join();
                return Err(err);
            }
            Err(RecvTimeoutError::Timeout) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = handshake_thread.join();
                let _ = stderr_thread.join();
                return Err(DuplexError::Protocol(format!(
                    "Vocos V2 sidecar startup handshake timed out after {}ms (pid={child_pid})",
                    startup_timeout.as_millis()
                )));
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = handshake_thread.join();
                let _ = stderr_thread.join();
                return Err(DuplexError::Protocol(
                    "Vocos V2 sidecar handshake thread exited unexpectedly".into(),
                ));
            }
        };

        let (cmd_tx, cmd_rx) = std_mpsc::sync_channel::<VocosIoCmd>(IO_QUEUE_CAPACITY);
        let lifecycle = Arc::new(VocosLifecycle::new(child, cmd_tx));

        let io_lifecycle = Arc::clone(&lifecycle);
        let io_thread = match thread::Builder::new()
            .name("lfm3-duplex-vocos-io".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        VocosIoCmd::Shutdown => {
                            let _ = write_request(&mut stdin_writer, &VocosRequest::Shutdown);
                            let _ = stdin_writer.flush();
                            break;
                        }
                        VocosIoCmd::Reset { through_epoch } => {
                            if io_lifecycle.degraded.load(Ordering::Acquire) {
                                break;
                            }
                            if let Err(e) = write_request(
                                &mut stdin_writer,
                                &VocosRequest::Reset {
                                    through_epoch: through_epoch.0,
                                },
                            )
                            .and_then(|()| stdin_writer.flush())
                            {
                                io_lifecycle.mark_degraded(
                                    &format!("write Reset frame failed: {e}"),
                                    false,
                                );
                                break;
                            }
                        }
                        VocosIoCmd::Render {
                            epoch,
                            finalize,
                            num_frames,
                            hidden_dim,
                            hiddens_f32,
                            reply,
                        } => {
                            if io_lifecycle.degraded.load(Ordering::Acquire) {
                                let _ = reply.send(Err(WaveformError::AdapterUnavailable(
                                    "Vocos V2 sidecar already degraded".into(),
                                )));
                                break;
                            }
                            if let Err(e) = write_request(
                                &mut stdin_writer,
                                &VocosRequest::Render {
                                    epoch: epoch.0,
                                    finalize,
                                    num_frames,
                                    hidden_dim,
                                    hiddens_f32,
                                },
                            )
                            .and_then(|()| stdin_writer.flush())
                            {
                                let reason = format!("write Render frame failed: {e}");
                                io_lifecycle.mark_degraded(&reason, false);
                                let _ = reply.send(Err(WaveformError::AdapterUnavailable(reason)));
                                break;
                            }
                            match read_response(&mut stdout_reader) {
                                Ok(Some(VocosResponse::Pcm {
                                    epoch: got_epoch,
                                    pcm_24k,
                                })) => {
                                    if got_epoch != epoch.0 {
                                        let reason = format!(
                                            "Vocos V2 sidecar epoch mismatch: expected {}, got {got_epoch}",
                                            epoch.0
                                        );
                                        io_lifecycle.mark_degraded(&reason, true);
                                        let _ = reply
                                            .send(Err(WaveformError::AdapterUnavailable(reason)));
                                        break;
                                    }
                                    let _ = reply.send(Ok(pcm_24k));
                                }
                                Ok(Some(VocosResponse::Error(err))) => {
                                    let _ = reply.send(Err(WaveformError::Synthesis(format!(
                                        "Vocos V2 sidecar worker error (epoch={:?}): {}",
                                        err.epoch, err.message
                                    ))));
                                }
                                Ok(Some(other)) => {
                                    let reason = format!(
                                        "unexpected Vocos V2 sidecar response frame: {other:?}"
                                    );
                                    io_lifecycle.mark_degraded(&reason, true);
                                    let _ =
                                        reply.send(Err(WaveformError::AdapterUnavailable(reason)));
                                    break;
                                }
                                Ok(None) => {
                                    let reason = "Vocos V2 sidecar stdout closed unexpectedly (EOF)"
                                        .to_string();
                                    io_lifecycle.mark_degraded(&reason, false);
                                    let _ =
                                        reply.send(Err(WaveformError::AdapterUnavailable(reason)));
                                    break;
                                }
                                Err(e) => {
                                    let reason = format!("read Vocos V2 sidecar response: {e}");
                                    io_lifecycle.mark_degraded(&reason, true);
                                    let _ =
                                        reply.send(Err(WaveformError::AdapterUnavailable(reason)));
                                    break;
                                }
                            }
                        }
                    }
                }
            }) {
            Ok(handle) => handle,
            Err(e) => {
                lifecycle.shutting_down.store(true, Ordering::Release);
                lifecycle.reap_child_after_failure(true);
                let _ = stderr_thread.join();
                return Err(DuplexError::Protocol(format!(
                    "spawn Vocos I/O thread: {e}"
                )));
            }
        };

        let stats = VocosSidecarStats {
            child_pid: if ready.pid != 0 { ready.pid } else { child_pid },
            sample_rate: ready.sample_rate,
            hidden_dim: ready.hidden_dim,
            device: ready.device,
            params_m: ready.params_m,
            warmup_ms: ready.warmup_ms,
        };

        Ok(Self {
            lifecycle,
            child_pid,
            stats,
            chunk_timeout,
            next_epoch: AtomicU64::new(1),
            io_thread: Mutex::new(Some(io_thread)),
            stderr_thread: Mutex::new(Some(stderr_thread)),
        })
    }

    pub fn stats(&self) -> &VocosSidecarStats {
        &self.stats
    }

    pub fn child_pid(&self) -> u32 {
        self.child_pid
    }

    pub fn is_healthy(&self) -> bool {
        !self.lifecycle.degraded.load(Ordering::Acquire)
    }

    pub fn is_degraded(&self) -> bool {
        self.lifecycle.degraded.load(Ordering::Acquire)
    }

    pub fn degraded_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.lifecycle.degraded)
    }

    pub fn allocate_epoch(&self) -> StreamEpoch {
        StreamEpoch(self.next_epoch.fetch_add(1, Ordering::Relaxed))
    }

    /// Opens a lightweight logical [`SubprocessVocosV2Stream`] handle sharing this resident
    /// child process with a unique monotonic [`StreamEpoch`].
    pub fn open_stream(self: &Arc<Self>) -> SubprocessVocosV2Stream {
        SubprocessVocosV2Stream {
            wire_epoch: self.allocate_epoch(),
            sample_rate: self.stats.sample_rate,
            client: Arc::clone(self),
            dirty: false,
        }
    }

    pub fn mark_degraded(&self, reason: &str, kill_if_alive: bool) {
        self.lifecycle.mark_degraded(reason, kill_if_alive);
    }

    pub fn render_epoch(
        &self,
        epoch: StreamEpoch,
        finalize: bool,
        num_frames: usize,
        hidden_dim: usize,
        hiddens_f32: &[f32],
    ) -> std::result::Result<Vec<f32>, WaveformError> {
        if self.is_degraded() {
            return Err(WaveformError::AdapterUnavailable(
                "Vocos V2 sidecar already degraded".into(),
            ));
        }
        let k_u32 = u32::try_from(num_frames).map_err(|_| {
            WaveformError::Synthesis(format!("Vocos Render K overflow: {num_frames}"))
        })?;
        let d_u32 = u32::try_from(hidden_dim).map_err(|_| {
            WaveformError::Synthesis(format!("Vocos Render D overflow: {hidden_dim}"))
        })?;
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        let send_outcome = self.lifecycle.cmd_tx.lock().ok().and_then(|guard| {
            guard.as_ref().map(|tx| {
                tx.try_send(VocosIoCmd::Render {
                    epoch,
                    finalize,
                    num_frames: k_u32,
                    hidden_dim: d_u32,
                    hiddens_f32: hiddens_f32.to_vec(),
                    reply: reply_tx,
                })
            })
        });
        match send_outcome {
            Some(Ok(())) => {}
            Some(Err(TrySendError::Full(_))) => {
                let reason = "Vocos V2 sidecar I/O queue full (stalled)".to_string();
                self.lifecycle.mark_degraded(&reason, true);
                return Err(WaveformError::AdapterUnavailable(reason));
            }
            Some(Err(TrySendError::Disconnected(_))) | None => {
                let reason = "Vocos V2 sidecar I/O channel disconnected".to_string();
                self.lifecycle.mark_degraded(&reason, false);
                return Err(WaveformError::AdapterUnavailable(reason));
            }
        }

        match reply_rx.recv_timeout(self.chunk_timeout) {
            Ok(res) => res,
            Err(RecvTimeoutError::Timeout) => {
                let reason = format!(
                    "Vocos V2 sidecar Render timed out after {}ms (epoch={})",
                    self.chunk_timeout.as_millis(),
                    epoch.0
                );
                self.lifecycle.mark_degraded(&reason, true);
                Err(WaveformError::AdapterUnavailable(reason))
            }
            Err(RecvTimeoutError::Disconnected) => {
                let reason = "Vocos V2 sidecar I/O thread disconnected during Render".to_string();
                self.lifecycle.mark_degraded(&reason, false);
                Err(WaveformError::AdapterUnavailable(reason))
            }
        }
    }

    pub fn send_reset(&self, through_epoch: StreamEpoch) {
        if self.is_degraded() {
            return;
        }
        let send_outcome = self.lifecycle.cmd_tx.lock().ok().and_then(|guard| {
            guard
                .as_ref()
                .map(|tx| tx.try_send(VocosIoCmd::Reset { through_epoch }))
        });
        match send_outcome {
            Some(Ok(())) | None => {}
            Some(Err(TrySendError::Full(_))) => {
                self.lifecycle
                    .mark_degraded("Vocos V2 sidecar I/O queue full on Reset", true);
            }
            Some(Err(TrySendError::Disconnected(_))) => {
                self.lifecycle
                    .mark_degraded("Vocos V2 sidecar I/O channel disconnected on Reset", false);
            }
        }
    }
}

impl Drop for SubprocessVocosV2Client {
    fn drop(&mut self) {
        self.lifecycle.shutting_down.store(true, Ordering::Release);
        if let Ok(mut tx_guard) = self.lifecycle.cmd_tx.lock()
            && let Some(tx) = tx_guard.take()
        {
            let _ = tx.try_send(VocosIoCmd::Shutdown);
        }

        if let Ok(mut child_guard) = self.lifecycle.child.lock()
            && let Some(mut child) = child_guard.take()
        {
            let deadline = Instant::now() + CHILD_GRACEFUL_SHUTDOWN_TIMEOUT;
            let mut exited = false;
            while Instant::now() < deadline {
                match child.try_wait() {
                    Ok(Some(_)) => {
                        exited = true;
                        break;
                    }
                    Ok(None) => thread::sleep(Duration::from_millis(10)),
                    Err(_) => {
                        exited = true;
                        break;
                    }
                }
            }
            if !exited {
                let _ = child.kill();
                let _ = child.wait();
            }
        }

        if let Ok(mut guard) = self.io_thread.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
        if let Ok(mut guard) = self.stderr_thread.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

/// Lightweight per-utterance [`WaveformPort`] handle sharing one resident
/// [`SubprocessVocosV2Client`] across clauses, turns, and barge-ins.
pub struct SubprocessVocosV2Stream {
    client: Arc<SubprocessVocosV2Client>,
    wire_epoch: StreamEpoch,
    sample_rate: u32,
    dirty: bool,
}

impl SubprocessVocosV2Stream {
    pub fn wire_epoch(&self) -> StreamEpoch {
        self.wire_epoch
    }

    pub fn client(&self) -> &Arc<SubprocessVocosV2Client> {
        &self.client
    }
}

impl WaveformPort for SubprocessVocosV2Stream {
    fn capabilities(&self) -> WaveformCapabilities {
        WaveformCapabilities {
            input_kind: WaveformInputKind::Hidden,
            sample_rate: self.sample_rate,
        }
    }

    fn render_batch(
        &mut self,
        batch: &mut WaveformBatch<'_>,
    ) -> std::result::Result<RenderedWaveform, WaveformError> {
        if self.client.is_degraded() {
            return Err(WaveformError::AdapterUnavailable(
                "Vocos V2 sidecar already degraded".into(),
            ));
        }
        let host = batch.materialize_host()?;
        let should_finalize = host.finalize || host.hit_eos;
        if host.content_frames == 0 && !(should_finalize && self.dirty) {
            return Ok(RenderedWaveform {
                pcm_24k: Vec::new(),
                sample_rate: self.sample_rate,
                content_frames: 0,
                hit_eos: host.hit_eos,
                codes: Vec::new(),
                hiddens_f32: Vec::new(),
            });
        }
        let pcm_24k = self.client.render_epoch(
            self.wire_epoch,
            should_finalize,
            host.content_frames,
            host.hidden_dim,
            &host.hiddens_f32,
        )?;
        self.dirty = !should_finalize;
        Ok(RenderedWaveform {
            pcm_24k,
            sample_rate: self.sample_rate,
            content_frames: host.content_frames,
            hit_eos: host.hit_eos,
            codes: host.codes.clone(),
            hiddens_f32: Vec::new(),
        })
    }

    fn reset(&mut self, _next_epoch: StreamEpoch) -> std::result::Result<(), WaveformError> {
        if self.dirty {
            self.client.send_reset(self.wire_epoch);
            self.dirty = false;
        }
        self.wire_epoch = self.client.allocate_epoch();
        Ok(())
    }

    fn abort(&mut self, _through_epoch: StreamEpoch) {
        if self.dirty {
            self.client.send_reset(self.wire_epoch);
            self.dirty = false;
        }
        self.wire_epoch = self.client.allocate_epoch();
    }
}

impl Drop for SubprocessVocosV2Stream {
    fn drop(&mut self) {
        if self.dirty {
            self.client.send_reset(self.wire_epoch);
            self.dirty = false;
        }
    }
}

/// Fail-open resilience decorator wrapping `(primary: P, fallback: F)` behind [`WaveformPort`].
///
/// - While healthy, reports [`WaveformInputKind::CodesAndHidden`] so `SpeechSynthStream` retains
///   both hidden states and FSQ codes with 0 syncs during `push_hidden`.
/// - On `WaveformError::AdapterUnavailable | Synthesis` (or non-finite primary PCM), atomically
///   flips `degraded = true`, kills/reaps the resident sidecar (if attached), resets `fallback`,
///   and renders **the exact same current batch** via `fallback` seamlessly.
/// - Subsequent calls report `fallback.capabilities()` (`WaveformInputKind::Codes`) and bypass
///   primary IPC with zero overhead.
/// - `WaveformError::Depth` propagates untouched without degrading a healthy primary adapter.
pub struct FailOpenWaveformAdapter<P: WaveformPort, F: WaveformPort> {
    primary: P,
    fallback: F,
    local_degraded: AtomicBool,
    client: Option<Arc<SubprocessVocosV2Client>>,
}

impl<P: WaveformPort, F: WaveformPort> FailOpenWaveformAdapter<P, F> {
    pub fn new(primary: P, fallback: F) -> Self {
        Self {
            primary,
            fallback,
            local_degraded: AtomicBool::new(false),
            client: None,
        }
    }

    pub fn with_client(primary: P, fallback: F, client: Arc<SubprocessVocosV2Client>) -> Self {
        let already = client.is_degraded();
        Self {
            primary,
            fallback,
            local_degraded: AtomicBool::new(already),
            client: Some(client),
        }
    }

    pub fn is_degraded(&self) -> bool {
        self.local_degraded.load(Ordering::Acquire)
            || self.client.as_ref().is_some_and(|c| c.is_degraded())
    }

    fn trigger_degrade(&self, reason: &str) {
        self.local_degraded.store(true, Ordering::Release);
        if let Some(ref client) = self.client {
            client.mark_degraded(reason, true);
        }
    }
}

impl<P: WaveformPort, F: WaveformPort> WaveformPort for FailOpenWaveformAdapter<P, F> {
    fn capabilities(&self) -> WaveformCapabilities {
        if self.is_degraded() {
            self.fallback.capabilities()
        } else {
            WaveformCapabilities {
                input_kind: WaveformInputKind::CodesAndHidden,
                sample_rate: self.primary.capabilities().sample_rate,
            }
        }
    }

    fn render_batch(
        &mut self,
        batch: &mut WaveformBatch<'_>,
    ) -> std::result::Result<RenderedWaveform, WaveformError> {
        if self.is_degraded() {
            return self.fallback.render_batch(batch);
        }

        let primary_err = match self.primary.render_batch(batch) {
            Ok(rendered) if rendered.pcm_24k.iter().all(|v| v.is_finite()) => {
                return Ok(rendered);
            }
            Ok(_) => WaveformError::Synthesis("primary vocoder returned non-finite PCM".into()),
            Err(err) => err,
        };

        match primary_err {
            WaveformError::Depth(err) => Err(WaveformError::Depth(err)),
            WaveformError::AdapterUnavailable(msg) | WaveformError::Synthesis(msg) => {
                self.trigger_degrade(&msg);
                let _ = self.fallback.reset(batch.epoch());
                self.fallback.render_batch(batch)
            }
        }
    }

    fn reset(&mut self, next_epoch: StreamEpoch) -> std::result::Result<(), WaveformError> {
        if !self.is_degraded()
            && let Err(err) = self.primary.reset(next_epoch)
        {
            match err {
                WaveformError::Depth(e) => return Err(WaveformError::Depth(e)),
                WaveformError::AdapterUnavailable(msg) | WaveformError::Synthesis(msg) => {
                    self.trigger_degrade(&msg);
                }
            }
        }
        self.fallback.reset(next_epoch)
    }

    fn abort(&mut self, through_epoch: StreamEpoch) {
        if !self.is_degraded() {
            self.primary.abort(through_epoch);
        }
        self.fallback.abort(through_epoch);
    }
}

/// Deterministic zero-Python mock options for `lfm3-duplex vocos-mock-worker`.
#[derive(Clone, Debug, Default)]
pub struct MockVocosWorkerOptions {
    /// Deliberately writes garbage text to OS `fd 1` before `Ready` and during `Render`.
    pub pollute_stdout: bool,
    /// Exits abruptly with exit code 42 on the N-th `Render` frame (1-indexed).
    pub crash_after_renders: Option<usize>,
    /// Sleeps indefinitely on the N-th `Render` frame (1-indexed) to test `chunk_timeout`.
    pub hang_on_render: Option<usize>,
    /// Sleeps indefinitely before sending `Ready` to test `startup_timeout`.
    pub hang_startup: bool,
    /// Replies with a mismatched `epoch` on the N-th `Render` frame to test epoch-mismatch fail-open.
    pub bad_epoch_on_render: Option<usize>,
}

/// Entry point for the internal zero-Python OS-pipe mock worker (`lfm3-duplex vocos-mock-worker`).
/// Uses the exact same OS `fd 1 -> fd 2` isolation and binary/JSON wire framing as production.
pub fn run_mock_vocos_sidecar_worker(opts: MockVocosWorkerOptions) -> Result<()> {
    use self::wire::{
        VocosErrorPayload, VocosReadyResponse, VocosRequest, VocosResponse, read_request,
        write_response,
    };
    use crate::transcriber::wire::isolate_protocol_stdout;

    let proto_file = isolate_protocol_stdout()
        .map_err(|e| DuplexError::Protocol(format!("isolate Vocos protocol stdout fd: {e}")))?;
    let mut proto_out = BufWriter::new(proto_file);
    let stdin = io::stdin();
    let mut stdin_reader = BufReader::new(stdin.lock());

    if opts.pollute_stdout {
        println!("MOCK_VOCOS_FD1_POLLUTION_BEFORE_INIT");
        let _ = io::stdout().flush();
    }

    let Some(VocosRequest::Init(init)) = read_request(&mut stdin_reader)
        .map_err(|e| DuplexError::Protocol(format!("mock vocos read Init: {e}")))?
    else {
        return Ok(());
    };

    if opts.hang_startup {
        thread::sleep(Duration::from_secs(60));
        return Ok(());
    }

    if opts.pollute_stdout {
        println!("MOCK_VOCOS_FD1_POLLUTION_BEFORE_READY");
        let _ = io::stdout().flush();
    }

    let ready = VocosReadyResponse {
        sample_rate: init.sample_rate,
        hidden_dim: 32,
        device: "mock".into(),
        params_m: 0.0,
        warmup_ms: 0.5,
        pid: std::process::id(),
    };
    write_response(&mut proto_out, &VocosResponse::Ready(ready))
        .and_then(|()| proto_out.flush())
        .map_err(|e| DuplexError::Protocol(format!("mock vocos write Ready: {e}")))?;

    let mut active_epoch: Option<u64> = None;
    let mut epoch_chunks: usize = 0;
    let mut render_count: usize = 0;

    while let Some(req) = read_request(&mut stdin_reader)
        .map_err(|e| DuplexError::Protocol(format!("mock vocos read req: {e}")))?
    {
        match req {
            VocosRequest::Shutdown => break,
            VocosRequest::Reset { through_epoch } => {
                if active_epoch.is_some_and(|e| e <= through_epoch) {
                    active_epoch = None;
                    epoch_chunks = 0;
                }
            }
            VocosRequest::Render {
                epoch,
                finalize,
                num_frames,
                hidden_dim: _,
                hiddens_f32: _,
            } => {
                render_count += 1;
                if opts.pollute_stdout {
                    println!("MOCK_VOCOS_FD1_POLLUTION_RENDER_{render_count}");
                    let _ = io::stdout().flush();
                }
                if opts.crash_after_renders == Some(render_count) {
                    std::process::exit(42);
                }
                if opts.hang_on_render == Some(render_count) {
                    thread::sleep(Duration::from_secs(60));
                    break;
                }
                if active_epoch != Some(epoch) {
                    active_epoch = Some(epoch);
                    epoch_chunks = 0;
                }
                epoch_chunks += 1;
                let resp_epoch = if opts.bad_epoch_on_render == Some(render_count) {
                    epoch.wrapping_add(999)
                } else {
                    epoch
                };
                // Encode deterministic marker samples carrying `(epoch, chunk_idx, finalize)` so
                // integration tests can prove epoch isolation & barge-in reset without killing child.
                let n_samples = (num_frames as usize) * 8 + usize::from(finalize) * 4;
                let marker = 0.01 * (epoch as f32) + 0.001 * (epoch_chunks as f32);
                let pcm_24k = vec![marker; n_samples];
                if finalize {
                    active_epoch = None;
                    epoch_chunks = 0;
                }
                write_response(
                    &mut proto_out,
                    &VocosResponse::Pcm {
                        epoch: resp_epoch,
                        pcm_24k,
                    },
                )
                .and_then(|()| proto_out.flush())
                .map_err(|e| DuplexError::Protocol(format!("mock vocos write Pcm: {e}")))?;
            }
            VocosRequest::Init(_) => {
                let _ = write_response(
                    &mut proto_out,
                    &VocosResponse::Error(VocosErrorPayload {
                        epoch: None,
                        message: "unexpected duplicate Init".into(),
                    }),
                )
                .and_then(|()| proto_out.flush());
            }
        }
    }
    Ok(())
}
