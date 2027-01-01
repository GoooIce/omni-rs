//! Dedicated OS subprocess adapter ([`SubprocessR2t2AsrAdapter`]) and child worker entrypoint
//! (`run_r2t2_sidecar_worker`) isolating `Confucius4-R2T2` Metal `F16` into its own OS process
//! (independent Metal `MTLCommandQueue` / Burn CubeCL client) cleanly behind
//! [`TurnTranscriberPort`].

use std::{
    collections::BTreeMap,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self as std_mpsc, RecvTimeoutError, TrySendError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use tokio::sync::mpsc as tokio_mpsc;

use crate::{
    error::{DuplexError, Result},
    protocol::AUDIO_IN_SAMPLE_RATE,
    turn_core::{TranscriptSource, TurnEpoch},
};

use super::{
    EpochCancelWatermark, R2T2_ASR_WORKER_THREAD_NAME, R2t2SidecarConfig, R2t2SidecarStats,
    SubscriberHub, TranscriptReadyEvent, TranscriptReceiver, TurnTranscriberPort,
    build_sidecar_transcript_with_audio_ms, round1,
    wire::{
        MAX_WARMUP_CLIP_TOTAL_SAMPLES, SidecarErrorPayload, SidecarInitRequest,
        SidecarReadyResponse, SidecarRequest, SidecarResponse, SidecarTranscriptPayload,
        WARMUP_CLIP_CHUNK_SAMPLES, read_request, read_response, write_request, write_response,
    },
};

#[cfg(feature = "native")]
use super::{
    ActiveStopSlot, R2t2WorkerCmd, load_and_warmup_r2t2, run_r2t2_worker_loop,
    wire::isolate_protocol_stdout,
};

const CHILD_GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(500);
const CRASH_REAP_POLL_WINDOW: Duration = Duration::from_millis(100);
const MAX_CAPTURED_SAMPLES_PER_TURN: usize = 16_000 * 30;
const MAX_PARENT_CAPTURED_TURNS: usize = 4;
/// Bounded writer command queue capacity (~20 s of 160 ms chunks; ~1.3 MiB worst-case memory
/// if a sidecar child silently hangs without draining stdin before tripping fail-open degradation).
const WRITER_QUEUE_CAPACITY: usize = 128;

enum SubprocessWriterCmd {
    Push {
        turn_id: u64,
        turn_epoch: TurnEpoch,
        pcm_16k: Vec<f32>,
        is_utterance_end: bool,
    },
    CancelEpoch {
        turn_epoch: TurnEpoch,
    },
    Shutdown,
}

#[derive(Default)]
struct ParentCapturedPcm {
    turns: BTreeMap<u64, (TurnEpoch, Vec<f32>)>,
}

impl ParentCapturedPcm {
    fn append(&mut self, turn_id: u64, turn_epoch: TurnEpoch, pcm_16k: &[f32]) {
        if pcm_16k.is_empty() {
            return;
        }
        while self.turns.len() >= MAX_PARENT_CAPTURED_TURNS && !self.turns.contains_key(&turn_id) {
            if let Some(oldest) = self.turns.keys().next().copied() {
                self.turns.remove(&oldest);
            } else {
                break;
            }
        }
        let entry = self
            .turns
            .entry(turn_id)
            .or_insert_with(|| (turn_epoch, Vec::new()));
        if turn_epoch < entry.0 {
            return;
        }
        if turn_epoch > entry.0 {
            entry.0 = turn_epoch;
            entry.1.clear();
        }
        if entry.1.len() < MAX_CAPTURED_SAMPLES_PER_TURN {
            let remain = MAX_CAPTURED_SAMPLES_PER_TURN - entry.1.len();
            let take = remain.min(pcm_16k.len());
            entry.1.extend_from_slice(&pcm_16k[..take]);
        }
    }

    fn cancel_through(&mut self, turn_epoch: TurnEpoch) {
        self.turns.retain(|_, (ep, _)| *ep > turn_epoch);
    }

    fn take(&mut self, turn_id: u64, turn_epoch: TurnEpoch) -> Option<Vec<f32>> {
        match self.turns.get(&turn_id) {
            Some((stored_epoch, _)) if *stored_epoch == turn_epoch => self
                .turns
                .remove(&turn_id)
                .and_then(|(_, pcm)| (!pcm.is_empty()).then_some(pcm)),
            Some((stored_epoch, _)) if *stored_epoch < turn_epoch => {
                self.turns.remove(&turn_id);
                None
            }
            _ => None,
        }
    }

    fn clear(&mut self) {
        self.turns.clear();
    }
}

fn static_backend_label(label: &str) -> &'static str {
    match label {
        "cpu" => "cpu",
        "metal" => "metal",
        "wgpu" => "wgpu",
        "mock" => "mock",
        _ => "auto",
    }
}

struct SubprocessLifecycle {
    child: Mutex<Option<Child>>,
    cmd_tx: Mutex<Option<std_mpsc::SyncSender<SubprocessWriterCmd>>>,
    hub: SubscriberHub,
    cancel_watermark: EpochCancelWatermark,
    captured_pcm: Mutex<ParentCapturedPcm>,
    degraded: AtomicBool,
    shutting_down: AtomicBool,
}

impl SubprocessLifecycle {
    fn new(child: Child, cmd_tx: std_mpsc::SyncSender<SubprocessWriterCmd>) -> Self {
        Self {
            child: Mutex::new(Some(child)),
            cmd_tx: Mutex::new(Some(cmd_tx)),
            hub: SubscriberHub::default(),
            cancel_watermark: EpochCancelWatermark::default(),
            captured_pcm: Mutex::new(ParentCapturedPcm::default()),
            degraded: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
        }
    }

    /// Marks the subprocess sidecar degraded, closes all subscriber channels immediately so
    /// active sessions fail open in 0 ms, drops the writer channel so `writer_thread` exits,
    /// frees captured PCM buffers, and immediately reaps the exited/stalled child process so
    /// zero `<defunct>` zombies linger until `Drop`.
    fn mark_degraded(&self, reason: &str, kill_if_alive: bool) {
        if self.shutting_down.load(Ordering::Acquire) {
            return;
        }
        let was_degraded = self.degraded.swap(true, Ordering::AcqRel);
        self.hub.close_all();
        if let Ok(mut tx_guard) = self.cmd_tx.lock() {
            let _ = tx_guard.take();
        }
        if let Ok(mut pcm_guard) = self.captured_pcm.lock() {
            pcm_guard.clear();
        }
        self.reap_child_after_failure(kill_if_alive);
        if !was_degraded {
            eprintln!(
                "[r2t2-sidecar] sidecar degraded ({reason}); failing open immediately to front-model 2B ASR"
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
                    // Child closed stdout without exiting cleanly: terminate and reap to avoid
                    // leaking an orphaned/wedged child process.
                    let _ = child.kill();
                    let _ = child.wait();
                    *child_guard = None;
                    return;
                }
            }
        }
    }
}

/// Production parallel streaming ASR adapter isolating `Confucius4-R2T2` in a dedicated OS child
/// process (`lfm3-duplex asr-sidecar-worker`) so it owns an independent Metal `MTLCommandQueue`
/// and Burn/CubeCL client without contending with the parent `lfm3-duplex` Metal GPU loop.
pub struct SubprocessR2t2AsrAdapter {
    lifecycle: Arc<SubprocessLifecycle>,
    child_pid: u32,
    stats: R2t2SidecarStats,
    writer_thread: Mutex<Option<JoinHandle<()>>>,
    reader_thread: Mutex<Option<JoinHandle<()>>>,
    stderr_thread: Mutex<Option<JoinHandle<()>>>,
}

type HandshakeOutcome = (
    Result<SidecarReadyResponse>,
    BufWriter<ChildStdin>,
    BufReader<ChildStdout>,
);

impl SubprocessR2t2AsrAdapter {
    /// Self-spawns `std::env::current_exe() asr-sidecar-worker`, runs the bounded `Init` +
    /// optional `WarmupClip` + `InitComplete` -> `Ready` handshake, and starts non-blocking I/O
    /// threads.
    #[cfg(feature = "native")]
    pub fn load(config: R2t2SidecarConfig) -> Result<Self> {
        let exe = std::env::current_exe().map_err(|e| {
            DuplexError::Protocol(format!(
                "resolve current_exe for R2T2 subprocess sidecar: {e}"
            ))
        })?;
        Self::spawn_with_command(exe, &["asr-sidecar-worker"], config)
    }

    /// Spawns a specified sidecar worker executable/args (used by [`Self::load`] and deterministic
    /// subprocess lifecycle integration tests).
    pub fn spawn_with_command(
        exe: impl AsRef<Path>,
        args: &[&str],
        config: R2t2SidecarConfig,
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
                    "spawn R2T2 sidecar subprocess {}: {e}",
                    exe_ref.display()
                ))
            })?;

        let child_pid = child.id();
        let child_stdin = child.stdin.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            DuplexError::Protocol("R2T2 sidecar child missing piped stdin".into())
        })?;
        let child_stdout = child.stdout.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            DuplexError::Protocol("R2T2 sidecar child missing piped stdout".into())
        })?;
        let child_stderr = child.stderr.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            DuplexError::Protocol("R2T2 sidecar child missing piped stderr".into())
        })?;

        // Drain child stderr continuously from the start (lossy UTF-8 so binary bytes from native
        // libraries never close the stderr pipe and kill the child with SIGPIPE).
        let stderr_thread = thread::Builder::new()
            .name("lfm3-duplex-r2t2-stderr".into())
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
                            eprintln!("[r2t2-sidecar] {text}");
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            })
            .map_err(|e| {
                let _ = child.kill();
                let _ = child.wait();
                DuplexError::Protocol(format!("spawn R2T2 stderr forwarding thread: {e}"))
            })?;

        let init_req = SidecarInitRequest {
            model_dir: config.model_dir.to_string_lossy().into_owned(),
            backend: config.backend,
            precision: config.precision,
            warmup: config.warmup,
            stream_config: config.stream_config.clone(),
        };
        let warmup_pcm = config.warmup_pcm_16k;
        let startup_timeout = config.startup_timeout.max(Duration::from_millis(10));

        // Run the synchronous `Init -> WarmupClip* -> InitComplete -> Ready` pipe handshake on a
        // helper thread bounded by `startup_timeout`; on timeout or error, kill + reap the child
        // first so any blocked pipe read/write unblocks immediately before joining.
        let (hs_tx, hs_rx) = std_mpsc::sync_channel::<HandshakeOutcome>(1);
        let handshake_thread = match thread::Builder::new()
            .name("lfm3-duplex-r2t2-handshake".into())
            .spawn(move || {
                let mut stdin_writer = BufWriter::new(child_stdin);
                let mut stdout_reader = BufReader::new(child_stdout);
                let res: Result<SidecarReadyResponse> = (|| {
                    write_request(&mut stdin_writer, &SidecarRequest::Init(init_req)).map_err(
                        |e| DuplexError::Protocol(format!("write R2T2 sidecar Init frame: {e}")),
                    )?;
                    if let Some(ref pcm) = warmup_pcm {
                        for chunk in pcm.chunks(WARMUP_CLIP_CHUNK_SAMPLES) {
                            if !chunk.is_empty() {
                                write_request(
                                    &mut stdin_writer,
                                    &SidecarRequest::WarmupClip(chunk.to_vec()),
                                )
                                .map_err(|e| {
                                    DuplexError::Protocol(format!(
                                        "write R2T2 sidecar WarmupClip frame: {e}"
                                    ))
                                })?;
                            }
                        }
                    }
                    write_request(&mut stdin_writer, &SidecarRequest::InitComplete).map_err(
                        |e| {
                            DuplexError::Protocol(format!(
                                "write R2T2 sidecar InitComplete frame: {e}"
                            ))
                        },
                    )?;
                    stdin_writer.flush().map_err(|e| {
                        DuplexError::Protocol(format!("flush R2T2 sidecar Init handshake: {e}"))
                    })?;

                    match read_response(&mut stdout_reader) {
                        Ok(Some(SidecarResponse::Ready(ready))) => Ok(ready),
                        Ok(Some(SidecarResponse::Error(err))) => Err(DuplexError::Protocol(
                            format!("R2T2 sidecar init failed: {}", err.message),
                        )),
                        Ok(Some(other)) => Err(DuplexError::Protocol(format!(
                            "unexpected frame during R2T2 sidecar init handshake: {other:?}"
                        ))),
                        Ok(None) => Err(DuplexError::Protocol(
                            "R2T2 sidecar exited before sending Ready".into(),
                        )),
                        Err(e) => Err(DuplexError::Protocol(format!(
                            "read R2T2 sidecar Ready frame failed: {e}"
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
                    "spawn R2T2 handshake thread: {e}"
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
                    "R2T2 sidecar startup handshake timed out after {}ms (pid={child_pid})",
                    startup_timeout.as_millis()
                )));
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = handshake_thread.join();
                let _ = stderr_thread.join();
                return Err(DuplexError::Protocol(
                    "R2T2 sidecar handshake thread exited unexpectedly".into(),
                ));
            }
        };

        let (cmd_tx, cmd_rx) = std_mpsc::sync_channel::<SubprocessWriterCmd>(WRITER_QUEUE_CAPACITY);
        let lifecycle = Arc::new(SubprocessLifecycle::new(child, cmd_tx));

        let writer_lifecycle = Arc::clone(&lifecycle);
        let writer_thread = match thread::Builder::new()
            .name("lfm3-duplex-r2t2-writer".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        SubprocessWriterCmd::Shutdown => {
                            let _ = write_request(&mut stdin_writer, &SidecarRequest::Shutdown);
                            let _ = stdin_writer.flush();
                            break;
                        }
                        SubprocessWriterCmd::CancelEpoch { turn_epoch } => {
                            if writer_lifecycle.degraded.load(Ordering::Acquire) {
                                break;
                            }
                            if let Err(e) = write_request(
                                &mut stdin_writer,
                                &SidecarRequest::Reset {
                                    turn_epoch: turn_epoch.0,
                                },
                            )
                            .and_then(|()| stdin_writer.flush())
                            {
                                writer_lifecycle
                                    .mark_degraded(&format!("writer Reset failed: {e}"), false);
                                break;
                            }
                        }
                        SubprocessWriterCmd::Push {
                            turn_id,
                            turn_epoch,
                            pcm_16k,
                            is_utterance_end,
                        } => {
                            if writer_lifecycle.degraded.load(Ordering::Acquire) {
                                break;
                            }
                            let mut io_res = Ok(());
                            if !pcm_16k.is_empty() {
                                io_res = write_request(
                                    &mut stdin_writer,
                                    &SidecarRequest::Push {
                                        turn_id,
                                        turn_epoch: turn_epoch.0,
                                        pcm_16k,
                                    },
                                );
                            }
                            if io_res.is_ok() && is_utterance_end {
                                io_res = write_request(
                                    &mut stdin_writer,
                                    &SidecarRequest::Finish {
                                        turn_id,
                                        turn_epoch: turn_epoch.0,
                                    },
                                );
                            }
                            if io_res.is_ok() {
                                io_res = stdin_writer.flush();
                            }
                            if let Err(e) = io_res {
                                writer_lifecycle.mark_degraded(
                                    &format!("writer Push/Finish failed: {e}"),
                                    false,
                                );
                                break;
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
                    "spawn R2T2 writer thread: {e}"
                )));
            }
        };

        let reader_lifecycle = Arc::clone(&lifecycle);
        let reader_thread = match thread::Builder::new()
            .name("lfm3-duplex-r2t2-reader".into())
            .spawn(move || {
                loop {
                    match read_response(&mut stdout_reader) {
                        Ok(Some(SidecarResponse::Transcript(payload))) => {
                            let epoch = TurnEpoch(payload.turn_epoch);
                            if reader_lifecycle.cancel_watermark.is_cancelled(epoch) {
                                continue;
                            }
                            let captured = if payload.is_final {
                                reader_lifecycle
                                    .captured_pcm
                                    .lock()
                                    .ok()
                                    .and_then(|mut g| g.take(payload.turn_id, epoch))
                            } else {
                                None
                            };
                            let tr = build_sidecar_transcript_with_audio_ms(
                                payload.turn_id,
                                payload.text,
                                payload.elapsed_ms,
                                payload.eou_ms,
                                payload.decode_steps,
                                payload.audio_ms,
                                captured,
                            );
                            reader_lifecycle.hub.publish(TranscriptReadyEvent {
                                turn_id: payload.turn_id,
                                turn_epoch: epoch,
                                source: TranscriptSource::ParallelSidecarAsr {
                                    is_final: payload.is_final,
                                },
                                transcript: tr,
                            });
                        }
                        Ok(Some(SidecarResponse::Error(err))) => {
                            eprintln!(
                                "[r2t2-sidecar] worker error (turn={:?}): {}",
                                err.turn_id, err.message
                            );
                        }
                        Ok(Some(SidecarResponse::Ready(_))) => {}
                        Ok(None) => {
                            reader_lifecycle
                                .mark_degraded("child stdout closed unexpectedly (EOF)", false);
                            break;
                        }
                        Err(e) => {
                            reader_lifecycle
                                .mark_degraded(&format!("reader protocol/IO error: {e}"), false);
                            break;
                        }
                    }
                }
            }) {
            Ok(handle) => handle,
            Err(e) => {
                lifecycle.shutting_down.store(true, Ordering::Release);
                if let Ok(mut tx_g) = lifecycle.cmd_tx.lock()
                    && let Some(tx) = tx_g.take()
                {
                    let _ = tx.try_send(SubprocessWriterCmd::Shutdown);
                }
                lifecycle.reap_child_after_failure(true);
                let _ = writer_thread.join();
                let _ = stderr_thread.join();
                return Err(DuplexError::Protocol(format!(
                    "spawn R2T2 reader thread: {e}"
                )));
            }
        };

        let stats = R2t2SidecarStats {
            backend_label: static_backend_label(&ready.backend_label),
            precision: ready.precision,
            load_ms: ready.load_ms,
            warmup_ms: ready.warmup_ms,
            warmup_tokens: ready.warmup_tokens,
            worker_thread_name: R2T2_ASR_WORKER_THREAD_NAME,
            isolation_label: "subprocess",
            child_pid: Some(child_pid),
        };

        Ok(Self {
            lifecycle,
            child_pid,
            stats,
            writer_thread: Mutex::new(Some(writer_thread)),
            reader_thread: Mutex::new(Some(reader_thread)),
            stderr_thread: Mutex::new(Some(stderr_thread)),
        })
    }

    pub fn stats(&self) -> &R2t2SidecarStats {
        &self.stats
    }

    pub fn child_pid(&self) -> u32 {
        self.child_pid
    }
}

impl TurnTranscriberPort for SubprocessR2t2AsrAdapter {
    fn push_user_pcm(
        &self,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        pcm_16k: &[f32],
        is_utterance_end: bool,
    ) {
        if self.lifecycle.degraded.load(Ordering::Acquire)
            || self.lifecycle.cancel_watermark.is_cancelled(turn_epoch)
        {
            return;
        }
        if !pcm_16k.is_empty()
            && let Ok(mut guard) = self.lifecycle.captured_pcm.lock()
        {
            guard.append(turn_id, turn_epoch, pcm_16k);
        }
        let send_outcome = self.lifecycle.cmd_tx.lock().ok().and_then(|guard| {
            guard.as_ref().map(|tx| {
                tx.try_send(SubprocessWriterCmd::Push {
                    turn_id,
                    turn_epoch,
                    pcm_16k: pcm_16k.to_vec(),
                    is_utterance_end,
                })
            })
        });
        match send_outcome {
            Some(Ok(())) | None => {}
            Some(Err(TrySendError::Full(_))) => {
                self.lifecycle
                    .mark_degraded("writer queue full (sidecar stalled)", true);
            }
            Some(Err(TrySendError::Disconnected(_))) => {
                self.lifecycle
                    .mark_degraded("writer channel disconnected", false);
            }
        }
    }

    fn cancel_epoch(&self, turn_epoch: TurnEpoch) {
        self.lifecycle.cancel_watermark.cancel_through(turn_epoch);
        if let Ok(mut guard) = self.lifecycle.captured_pcm.lock() {
            guard.cancel_through(turn_epoch);
        }
        if self.lifecycle.degraded.load(Ordering::Acquire) {
            return;
        }
        let send_outcome = self.lifecycle.cmd_tx.lock().ok().and_then(|guard| {
            guard
                .as_ref()
                .map(|tx| tx.try_send(SubprocessWriterCmd::CancelEpoch { turn_epoch }))
        });
        match send_outcome {
            Some(Ok(())) | None => {}
            Some(Err(TrySendError::Full(_))) => {
                self.lifecycle
                    .mark_degraded("writer queue full on cancel (sidecar stalled)", true);
            }
            Some(Err(TrySendError::Disconnected(_))) => {
                self.lifecycle
                    .mark_degraded("writer channel disconnected on cancel", false);
            }
        }
    }

    fn subscribe(&self) -> TranscriptReceiver {
        if self.lifecycle.degraded.load(Ordering::Acquire) {
            let (_tx, rx) = tokio_mpsc::unbounded_channel();
            return rx;
        }
        self.lifecycle.hub.subscribe()
    }

    fn is_healthy(&self) -> bool {
        !self.lifecycle.degraded.load(Ordering::Acquire)
    }
}

impl Drop for SubprocessR2t2AsrAdapter {
    fn drop(&mut self) {
        self.lifecycle.shutting_down.store(true, Ordering::Release);
        self.lifecycle.hub.close_all();
        if let Ok(mut tx_guard) = self.lifecycle.cmd_tx.lock()
            && let Some(tx) = tx_guard.take()
        {
            let _ = tx.try_send(SubprocessWriterCmd::Shutdown);
        }
        if let Ok(mut pcm_guard) = self.lifecycle.captured_pcm.lock() {
            pcm_guard.clear();
        }

        // Wait briefly for graceful shutdown first; if still alive (or stalled on pipe),
        // kill + reap BEFORE joining I/O threads so blocked pipe reads/writes unblock cleanly.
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

        if let Ok(mut guard) = self.writer_thread.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
        if let Ok(mut guard) = self.reader_thread.lock()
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

/// Deterministic weight-free mock options for `lfm3-duplex asr-sidecar-worker --mock-sidecar`.
#[derive(Clone, Debug, Default)]
pub struct MockSidecarOptions {
    /// Deliberately prints garbage text directly to OS `fd 1` before `Ready` and during
    /// streaming to verify OS `fd 1 -> fd 2` protocol wire purity.
    pub pollute_stdout: bool,
    /// Exits abruptly after receiving this many `Push` frames to test unexpected child crash
    /// fail-open behavior.
    pub crash_after_pushes: Option<usize>,
    /// Hangs silently before sending `Ready` to test bounded startup handshake timeout.
    pub hang_startup: bool,
}

/// Entry point for the internal `lfm3-duplex asr-sidecar-worker` child process.
///
/// Immediately isolates OS `fd 1` via [`isolate_protocol_stdout`] before Burn/CubeCL/Metal or
/// any Rust/C printing runs, performs the `Init` + `WarmupClip*` + `InitComplete` -> `Ready`
/// handshake, and streams utterances using the exact same R2T2 session loop as
/// [`super::ParallelR2t2AsrAdapter`].
#[cfg(feature = "native")]
pub fn run_r2t2_sidecar_worker(mock: Option<MockSidecarOptions>) -> Result<()> {
    let proto_file = isolate_protocol_stdout()
        .map_err(|e| DuplexError::Protocol(format!("isolate R2T2 protocol stdout fd: {e}")))?;
    let proto_out = Arc::new(Mutex::new(BufWriter::new(proto_file)));
    let stdin = io::stdin();
    let mut stdin_reader = BufReader::new(stdin.lock());

    if let Some(opts) = mock {
        return run_mock_worker_loop(&mut stdin_reader, &proto_out, opts);
    }

    let (init_req, warmup_pcm) = read_init_handshake(&mut stdin_reader)?;

    let warmup_opt = (!warmup_pcm.is_empty()).then_some(warmup_pcm);
    let loaded = match load_and_warmup_r2t2(
        Path::new(&init_req.model_dir),
        init_req.backend,
        init_req.precision,
        &init_req.stream_config,
        init_req.warmup,
        warmup_opt,
    ) {
        Ok(res) => res,
        Err(e) => {
            send_error_frame(&proto_out, None, e.to_string());
            return Err(e);
        }
    };

    let ready = SidecarReadyResponse {
        load_ms: loaded.load_ms,
        warmup_ms: loaded.warmup_ms,
        warmup_tokens: loaded.warmup_tokens,
        backend_label: loaded.backend_label.to_string(),
        precision: loaded.precision,
        pid: std::process::id(),
    };
    send_response_frame(&proto_out, &SidecarResponse::Ready(ready))?;

    let (cmd_tx, cmd_rx) = std_mpsc::channel::<R2t2WorkerCmd>();
    let cancel_watermark = Arc::new(EpochCancelWatermark::default());
    let active_stop_handle: ActiveStopSlot = Arc::new(Mutex::new(None));

    let worker_watermark = Arc::clone(&cancel_watermark);
    let worker_stop = Arc::clone(&active_stop_handle);
    let worker_out = Arc::clone(&proto_out);
    let stream_config = init_req.stream_config;
    let model = loaded.model;

    let worker_handle = thread::Builder::new()
        .name(R2T2_ASR_WORKER_THREAD_NAME.into())
        .spawn(move || {
            run_r2t2_worker_loop(
                model,
                stream_config,
                cmd_rx,
                worker_watermark,
                worker_stop,
                false,
                |ev| {
                    let is_final = matches!(
                        ev.source,
                        TranscriptSource::ParallelSidecarAsr { is_final: true }
                    );
                    let payload = SidecarTranscriptPayload {
                        turn_id: ev.turn_id,
                        turn_epoch: ev.turn_epoch.0,
                        text: ev.transcript.text,
                        is_final,
                        audio_ms: ev.transcript.audio_ms,
                        elapsed_ms: ev.transcript.asr_ms,
                        eou_ms: ev.transcript.eou_ms,
                        decode_steps: ev.transcript.decode_steps,
                    };
                    let _ = send_response_frame(&worker_out, &SidecarResponse::Transcript(payload));
                },
            );
        })
        .map_err(|e| DuplexError::Protocol(format!("spawn R2T2 worker loop thread: {e}")))?;

    loop {
        match read_request(&mut stdin_reader) {
            Ok(Some(SidecarRequest::Push {
                turn_id,
                turn_epoch,
                pcm_16k,
            })) => {
                let epoch = TurnEpoch(turn_epoch);
                if cancel_watermark.is_cancelled(epoch) {
                    continue;
                }
                if cmd_tx
                    .send(R2t2WorkerCmd::Push {
                        turn_id,
                        turn_epoch: epoch,
                        pcm_16k,
                        is_utterance_end: false,
                    })
                    .is_err()
                {
                    break;
                }
            }
            Ok(Some(SidecarRequest::Finish {
                turn_id,
                turn_epoch,
            })) => {
                let epoch = TurnEpoch(turn_epoch);
                if cancel_watermark.is_cancelled(epoch) {
                    continue;
                }
                if cmd_tx
                    .send(R2t2WorkerCmd::Push {
                        turn_id,
                        turn_epoch: epoch,
                        pcm_16k: Vec::new(),
                        is_utterance_end: true,
                    })
                    .is_err()
                {
                    break;
                }
            }
            Ok(Some(SidecarRequest::Reset { turn_epoch })) => {
                let epoch = TurnEpoch(turn_epoch);
                cancel_watermark.cancel_through(epoch);
                if let Ok(guard) = active_stop_handle.lock()
                    && let Some((active_ep, ref stop)) = *guard
                    && active_ep <= epoch
                {
                    stop.store(true, Ordering::Release);
                }
                let _ = cmd_tx.send(R2t2WorkerCmd::CancelEpoch { turn_epoch: epoch });
            }
            Ok(Some(SidecarRequest::Shutdown)) | Ok(None) => {
                if let Ok(guard) = active_stop_handle.lock()
                    && let Some((_, ref stop)) = *guard
                {
                    stop.store(true, Ordering::Release);
                }
                let _ = cmd_tx.send(R2t2WorkerCmd::Shutdown);
                break;
            }
            Ok(Some(
                SidecarRequest::Init(_)
                | SidecarRequest::WarmupClip(_)
                | SidecarRequest::InitComplete,
            )) => {
                send_error_frame(
                    &proto_out,
                    None,
                    "unexpected Init handshake frame after Ready".into(),
                );
            }
            Err(e) => {
                send_error_frame(&proto_out, None, format!("read request failed: {e}"));
                if let Ok(guard) = active_stop_handle.lock()
                    && let Some((_, ref stop)) = *guard
                {
                    stop.store(true, Ordering::Release);
                }
                let _ = cmd_tx.send(R2t2WorkerCmd::Shutdown);
                break;
            }
        }
    }

    drop(cmd_tx);
    let _ = worker_handle.join();
    if let Ok(mut w) = proto_out.lock() {
        let _ = w.flush();
    }
    Ok(())
}

#[cfg(feature = "native")]
fn read_init_handshake<R: io::Read>(r: &mut R) -> Result<(SidecarInitRequest, Vec<f32>)> {
    let init_req = match read_request(r) {
        Ok(Some(SidecarRequest::Init(req))) => req,
        Ok(Some(other)) => {
            return Err(DuplexError::Protocol(format!(
                "expected Init as first R2T2 sidecar frame, got {other:?}"
            )));
        }
        Ok(None) => {
            return Err(DuplexError::Protocol(
                "R2T2 sidecar stdin closed before Init frame".into(),
            ));
        }
        Err(e) => {
            return Err(DuplexError::Protocol(format!(
                "read R2T2 sidecar Init frame: {e}"
            )));
        }
    };

    let mut warmup_pcm = Vec::new();
    loop {
        match read_request(r) {
            Ok(Some(SidecarRequest::WarmupClip(samples))) => {
                let next_len = warmup_pcm.len().saturating_add(samples.len());
                if next_len > MAX_WARMUP_CLIP_TOTAL_SAMPLES {
                    return Err(DuplexError::Protocol(format!(
                        "R2T2 sidecar cumulative WarmupClip samples {next_len} exceeds limit {MAX_WARMUP_CLIP_TOTAL_SAMPLES}"
                    )));
                }
                warmup_pcm.extend_from_slice(&samples);
            }
            Ok(Some(SidecarRequest::InitComplete)) => break,
            Ok(Some(other)) => {
                return Err(DuplexError::Protocol(format!(
                    "expected WarmupClip or InitComplete before Ready, got {other:?}"
                )));
            }
            Ok(None) => {
                return Err(DuplexError::Protocol(
                    "R2T2 sidecar stdin closed before InitComplete".into(),
                ));
            }
            Err(e) => {
                return Err(DuplexError::Protocol(format!(
                    "read R2T2 sidecar handshake frame: {e}"
                )));
            }
        }
    }
    Ok((init_req, warmup_pcm))
}

#[cfg(feature = "native")]
fn send_response_frame<W: Write>(
    out: &Arc<Mutex<BufWriter<W>>>,
    resp: &SidecarResponse,
) -> Result<()> {
    let mut guard = out
        .lock()
        .map_err(|_| DuplexError::Protocol("R2T2 sidecar protocol writer lock poisoned".into()))?;
    write_response(&mut *guard, resp)
        .and_then(|()| guard.flush())
        .map_err(|e| DuplexError::Protocol(format!("write R2T2 sidecar response frame: {e}")))
}

#[cfg(feature = "native")]
fn send_error_frame<W: Write>(
    out: &Arc<Mutex<BufWriter<W>>>,
    turn_id: Option<u64>,
    message: String,
) {
    let _ = send_response_frame(
        out,
        &SidecarResponse::Error(SidecarErrorPayload { turn_id, message }),
    );
}

#[cfg(feature = "native")]
fn run_mock_worker_loop<R: io::Read, W: Write>(
    r: &mut R,
    out: &Arc<Mutex<BufWriter<W>>>,
    opts: MockSidecarOptions,
) -> Result<()> {
    if opts.pollute_stdout {
        println!("MOCK_FD1_POLLUTION_BEFORE_INIT");
        let _ = io::stdout().write_all(b"\x00\xffRAW_FD1_GARBAGE_BEFORE_INIT\n");
        let _ = io::stdout().flush();
    }

    let (init_req, warmup_pcm) = read_init_handshake(r)?;

    if opts.hang_startup {
        eprintln!("[mock-sidecar] simulating startup handshake hang");
        // Block silently until killed by parent timeout.
        loop {
            thread::sleep(Duration::from_secs(60));
        }
    }

    if opts.pollute_stdout {
        println!("MOCK_FD1_POLLUTION_BEFORE_READY");
        let _ = io::stdout().flush();
    }

    let ready = SidecarReadyResponse {
        load_ms: 1.5,
        warmup_ms: if init_req.warmup { 2.5 } else { 0.0 },
        warmup_tokens: if warmup_pcm.is_empty() {
            0
        } else {
            warmup_pcm.len() / 160
        },
        backend_label: "mock".into(),
        precision: init_req.precision.unwrap_or(omni_r2t2::Precision::F16),
        pid: std::process::id(),
    };
    send_response_frame(out, &SidecarResponse::Ready(ready))?;

    let cancel_watermark = EpochCancelWatermark::default();
    let mut active_turn: Option<(u64, u64, usize, usize, Instant)> = None;
    let mut total_pushes: usize = 0;

    loop {
        match read_request(r) {
            Ok(Some(SidecarRequest::Push {
                turn_id,
                turn_epoch,
                pcm_16k,
            })) => {
                total_pushes = total_pushes.saturating_add(1);
                if opts
                    .crash_after_pushes
                    .is_some_and(|limit| total_pushes >= limit)
                {
                    eprintln!("[mock-sidecar] simulating abrupt crash after push #{total_pushes}");
                    std::process::exit(42);
                }
                if opts.pollute_stdout {
                    println!("MOCK_FD1_POLLUTION_DURING_PUSH turn={turn_id}");
                    let _ = io::stdout().flush();
                }
                let epoch = TurnEpoch(turn_epoch);
                if cancel_watermark.is_cancelled(epoch) {
                    continue;
                }
                let (chunks, samples) = match active_turn.as_mut() {
                    Some((tid, ep, chunks, samples, _)) if *tid == turn_id => {
                        *ep = (*ep).max(turn_epoch);
                        *chunks += 1;
                        *samples += pcm_16k.len();
                        (*chunks, *samples)
                    }
                    _ => {
                        active_turn = Some((turn_id, turn_epoch, 1, pcm_16k.len(), Instant::now()));
                        (1, pcm_16k.len())
                    }
                };
                let audio_ms = ((samples as u64) * 1000) / u64::from(AUDIO_IN_SAMPLE_RATE);
                send_response_frame(
                    out,
                    &SidecarResponse::Transcript(SidecarTranscriptPayload {
                        turn_id,
                        turn_epoch,
                        text: format!("mock-partial-t{turn_id}-c{chunks}"),
                        is_final: false,
                        audio_ms,
                        elapsed_ms: 1.0,
                        eou_ms: None,
                        decode_steps: chunks,
                    }),
                )?;
            }
            Ok(Some(SidecarRequest::Finish {
                turn_id,
                turn_epoch,
            })) => {
                if opts.pollute_stdout {
                    println!("MOCK_FD1_POLLUTION_DURING_FINISH turn={turn_id}");
                    let _ = io::stdout().flush();
                }
                let epoch = TurnEpoch(turn_epoch);
                if cancel_watermark.is_cancelled(epoch) {
                    continue;
                }
                let t0 = Instant::now();
                let (chunks, samples) = match active_turn.take() {
                    Some((tid, _, chunks, samples, _)) if tid == turn_id => (chunks, samples),
                    _ => (0, 0),
                };
                let eou_ms = round1(t0.elapsed().as_secs_f64() * 1000.0 + 3.2);
                let audio_ms = ((samples as u64) * 1000) / u64::from(AUDIO_IN_SAMPLE_RATE);
                send_response_frame(
                    out,
                    &SidecarResponse::Transcript(SidecarTranscriptPayload {
                        turn_id,
                        turn_epoch,
                        text: format!("mock-final-t{turn_id}-c{chunks}-s{samples}"),
                        is_final: true,
                        audio_ms,
                        elapsed_ms: 5.5,
                        eou_ms: Some(eou_ms),
                        decode_steps: chunks.max(1),
                    }),
                )?;
            }
            Ok(Some(SidecarRequest::Reset { turn_epoch })) => {
                let epoch = TurnEpoch(turn_epoch);
                cancel_watermark.cancel_through(epoch);
                if active_turn.is_some_and(|(_, ep, _, _, _)| TurnEpoch(ep) <= epoch) {
                    active_turn = None;
                }
            }
            Ok(Some(SidecarRequest::Shutdown)) | Ok(None) => break,
            Ok(Some(_)) => {}
            Err(e) => {
                send_error_frame(out, None, format!("mock read failed: {e}"));
                break;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_captured_pcm_resets_across_epochs_and_enforces_epoch_on_take() {
        let mut cap = ParentCapturedPcm::default();
        cap.append(1, TurnEpoch(0), &[0.1, 0.2]);
        // Newer epoch for same turn_id=1 must reset, never concatenate epoch 0 samples.
        cap.append(1, TurnEpoch(2), &[0.9, 0.8, 0.7]);
        // Stale epoch push is ignored.
        cap.append(1, TurnEpoch(1), &[0.5, 0.5]);
        // Stale epoch take returns None without consuming epoch 2.
        assert!(cap.take(1, TurnEpoch(0)).is_none());
        // Matching epoch take returns only epoch 2 samples.
        assert_eq!(cap.take(1, TurnEpoch(2)), Some(vec![0.9, 0.8, 0.7]));
        assert!(cap.take(1, TurnEpoch(2)).is_none());
    }
}
