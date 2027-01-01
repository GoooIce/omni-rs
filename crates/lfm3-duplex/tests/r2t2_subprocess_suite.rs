//! Weight-free deterministic integration tests for [`SubprocessR2t2AsrAdapter`], the
//! `lfm3-duplex asr-sidecar-worker` child process wire protocol, OS `fd 1` isolation,
//! startup handshake timeout, immediate crash zombie reaping, and active-session 0 ms
//! `TurnSessionShell` / `TurnStateCore` fail-open to front-model 2B ASR.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use lfm3_duplex::{
    AUDIO_IN_SAMPLES_PER_CHUNK, AcousticTrace, ConversationContextSnapshot, DuplexSessionHost,
    ExecutionRuntime, InMemoryChannelTransportAdapter, LiveP1aChunkOutput, LiveSessionRuntimeStats,
    LiveUserTranscript, P1aHostServices, P1aLiveState, P1aRunSpec, P1aServerMetadata,
    PreSpeakRouteTrigger, R2t2SidecarBackend, R2t2SidecarConfig, Result, SessionAction,
    SessionAttachMeta, SessionFuture, SessionOutcome, SessionPort, SpeakMode,
    SubprocessR2t2AsrAdapter, ToolRoutingMode, TranscriptSource, TransportIngress, TurnCoreConfig,
    TurnEffect, TurnEpoch, TurnEvent, TurnStateCore, TurnTranscriberPort,
};
use tokio::sync::Notify;

fn lfm3_duplex_bin() -> &'static str {
    env!("CARGO_BIN_EXE_lfm3-duplex")
}

#[cfg(unix)]
fn pid_exists(pid: u32) -> bool {
    unsafe extern "C" {
        fn kill(pid: std::ffi::c_int, sig: std::ffi::c_int) -> std::ffi::c_int;
    }
    // SAFETY: `kill(pid, 0)` performs an existence/permission probe without delivering a signal.
    let rc = unsafe { kill(pid as std::ffi::c_int, 0) };
    if rc == 0 {
        return true;
    }
    let err = std::io::Error::last_os_error();
    // EPERM (1) means the process exists (owned by another user); ESRCH (3) means reaped/gone.
    err.raw_os_error() == Some(1)
}

#[tokio::test]
async fn subprocess_mock_worker_handshake_streaming_eou_reset_fd1_purity_and_clean_reap() {
    let mut cfg = R2t2SidecarConfig::new("unused/mock").with_backend(R2t2SidecarBackend::Metal);
    cfg.warmup = true;
    cfg.warmup_pcm_16k = Some(vec![0.1_f32; 1600]);

    let adapter = SubprocessR2t2AsrAdapter::spawn_with_command(
        lfm3_duplex_bin(),
        &[
            "asr-sidecar-worker",
            "--mock-sidecar",
            "--mock-pollute-stdout",
        ],
        cfg,
    )
    .expect("spawn mock sidecar with OS fd 1 pollution");

    let child_pid = adapter.child_pid();
    assert!(child_pid > 0);
    assert!(adapter.is_healthy());
    assert_eq!(adapter.stats().isolation_label, "subprocess");
    assert_eq!(adapter.stats().child_pid, Some(child_pid));
    assert_eq!(adapter.stats().backend_label, "mock");
    assert_eq!(adapter.stats().warmup_tokens, 10);
    assert!(adapter.stats().warmup_ms > 0.0);

    #[cfg(unix)]
    assert!(
        pid_exists(child_pid),
        "child pid {child_pid} must be alive before Drop"
    );

    let mut rx = adapter.subscribe();

    // Turn 1: two 160 ms chunks + Finish -> 2 partials + 1 final with eou_ms & captured PCM.
    adapter.push_user_pcm(1, TurnEpoch(0), &[0.25_f32; 2560], false);
    adapter.push_user_pcm(1, TurnEpoch(0), &[-0.25_f32; 2560], true);

    let p1 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("partial 1 timeout")
        .expect("partial 1 event");
    assert_eq!(p1.turn_id, 1);
    assert_eq!(p1.turn_epoch, TurnEpoch(0));
    assert_eq!(
        p1.source,
        TranscriptSource::ParallelSidecarAsr { is_final: false }
    );
    assert_eq!(p1.transcript.text, "mock-partial-t1-c1");
    assert_eq!(p1.transcript.audio_ms, 160);
    assert!(p1.transcript.eou_ms.is_none());

    let p2 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("partial 2 timeout")
        .expect("partial 2 event");
    assert_eq!(p2.transcript.text, "mock-partial-t1-c2");
    assert_eq!(p2.transcript.audio_ms, 320);

    let f1 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("final 1 timeout")
        .expect("final 1 event");
    assert_eq!(f1.turn_id, 1);
    assert_eq!(f1.turn_epoch, TurnEpoch(0));
    assert_eq!(
        f1.source,
        TranscriptSource::ParallelSidecarAsr { is_final: true }
    );
    assert_eq!(f1.transcript.text, "mock-final-t1-c2-s5120");
    assert_eq!(f1.transcript.audio_ms, 320);
    assert!(
        f1.transcript.eou_ms.is_some_and(|ms| ms > 0.0),
        "eou_ms must be populated on final transcript: {:?}",
        f1.transcript.eou_ms
    );
    assert_eq!(
        f1.transcript
            .captured_pcm_16k
            .as_ref()
            .map(std::vec::Vec::len),
        Some(5120),
        "parent-buffered captured_pcm_16k must preserve utterance PCM"
    );

    // Turn 2: start streaming, then cancel_epoch(1) (barge-in / reset) -> stale Finish suppressed.
    adapter.push_user_pcm(2, TurnEpoch(1), &[0.1_f32; 2560], false);
    let _p_t2 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("turn 2 partial timeout")
        .expect("turn 2 partial event");
    adapter.cancel_epoch(TurnEpoch(1));
    adapter.push_user_pcm(2, TurnEpoch(1), &[], true);

    // Turn 3 on newer epoch 2 must arrive cleanly without any stale Turn 2 final.
    adapter.push_user_pcm(3, TurnEpoch(2), &[0.3_f32; 1600], true);
    let p_t3 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("turn 3 partial timeout")
        .expect("turn 3 partial event");
    assert_eq!(p_t3.turn_id, 3);
    assert_eq!(p_t3.turn_epoch, TurnEpoch(2));
    assert_eq!(p_t3.transcript.text, "mock-partial-t3-c1");

    let f_t3 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("turn 3 final timeout")
        .expect("turn 3 final event");
    assert_eq!(f_t3.turn_id, 3);
    assert_eq!(f_t3.turn_epoch, TurnEpoch(2));
    assert_eq!(f_t3.transcript.text, "mock-final-t3-c1-s1600");

    // Drop must gracefully stop and reap the child with zero zombies.
    drop(adapter);

    #[cfg(unix)]
    {
        let deadline = Instant::now() + Duration::from_secs(2);
        while pid_exists(child_pid) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !pid_exists(child_pid),
            "child pid {child_pid} must be completely reaped after Drop (zero zombies)"
        );
    }
}

#[tokio::test]
async fn subprocess_startup_handshake_timeout_kills_and_reaps_hung_child() {
    let cfg = R2t2SidecarConfig::new("unused/mock")
        .with_backend(R2t2SidecarBackend::Cpu)
        .with_startup_timeout(Duration::from_millis(150));

    let t0 = Instant::now();
    let err = match SubprocessR2t2AsrAdapter::spawn_with_command(
        lfm3_duplex_bin(),
        &[
            "asr-sidecar-worker",
            "--mock-sidecar",
            "--mock-hang-startup",
        ],
        cfg,
    ) {
        Ok(_) => panic!("hung startup child must fail with timeout error"),
        Err(err) => err,
    };
    let elapsed = t0.elapsed();
    let msg = err.to_string();
    assert!(
        msg.contains("timed out"),
        "expected startup timeout error, got: {msg}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "startup timeout must return promptly without hanging, elapsed={elapsed:?}"
    );

    // Extract child pid from error message `(pid=...)` and verify zero lingering zombie/process.
    #[cfg(unix)]
    if let Some(rest) = msg.split("pid=").nth(1)
        && let Some(pid_str) = rest.split(')').next()
        && let Ok(hung_pid) = pid_str.parse::<u32>()
    {
        let deadline = Instant::now() + Duration::from_secs(2);
        while pid_exists(hung_pid) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !pid_exists(hung_pid),
            "timed-out child pid {hung_pid} must be killed and reaped immediately"
        );
    }
}

#[tokio::test]
async fn subprocess_unexpected_crash_marks_degraded_reaps_zombie_and_fails_open_immediately() {
    let cfg = R2t2SidecarConfig::new("unused/mock").with_backend(R2t2SidecarBackend::Cpu);
    let adapter = SubprocessR2t2AsrAdapter::spawn_with_command(
        lfm3_duplex_bin(),
        &[
            "asr-sidecar-worker",
            "--mock-sidecar",
            "--mock-crash-after-pushes",
            "1",
        ],
        cfg,
    )
    .expect("spawn crash-testing mock sidecar");

    let child_pid = adapter.child_pid();
    assert!(adapter.is_healthy());
    let mut rx = adapter.subscribe();

    // First push triggers child abrupt exit(42).
    let t0 = Instant::now();
    adapter.push_user_pcm(1, TurnEpoch(0), &[0.2_f32; 1600], true);

    // Subscriber must receive None (closed channel) promptly without hanging for 250 ms+.
    let closed = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .expect("subscriber must unblock immediately on child crash");
    assert!(
        closed.is_none(),
        "crashed sidecar must close subscriber channel (never emit fake empty final)"
    );
    assert!(
        !adapter.is_healthy(),
        "adapter must transition to degraded/unhealthy after unexpected child exit"
    );
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "fail-open detection must be prompt"
    );

    // Crashed child must be reaped immediately on degradation (zero `<defunct>` zombie before Drop!).
    #[cfg(unix)]
    {
        let deadline = Instant::now() + Duration::from_secs(2);
        while pid_exists(child_pid) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !pid_exists(child_pid),
            "crashed child pid {child_pid} must be reaped immediately before Drop"
        );
    }

    // Subsequent pushes, cancels, and new subscriptions must be non-blocking no-ops / closed.
    let push_t0 = Instant::now();
    for i in 0..8 {
        adapter.push_user_pcm(2 + i, TurnEpoch(1), &[0.1_f32; 2560], false);
    }
    adapter.cancel_epoch(TurnEpoch(1));
    assert!(
        push_t0.elapsed() < Duration::from_millis(50),
        "degraded sidecar pushes must never block the 160 ms listen loop"
    );

    let mut rx2 = adapter.subscribe();
    assert!(
        rx2.recv().await.is_none(),
        "new subscribers on a degraded sidecar must immediately observe closed channel"
    );

    drop(adapter);
}

fn make_listening_chunk(
    chunk_index: u64,
    turn_id: u64,
    pre_speak_trigger: Option<PreSpeakRouteTrigger>,
) -> LiveP1aChunkOutput {
    LiveP1aChunkOutput {
        chunk_index,
        turn_id,
        turn_epoch: 0,
        state: P1aLiveState::Listening,
        event: pre_speak_trigger
            .as_ref()
            .map(|_| "PRE_SPEAK_ROUTE_ONSET".to_string()),
        flush_playback: false,
        text_delta: String::new(),
        audio_pcm_24k: None,
        audio_frame_count: 0,
        p_spk: if pre_speak_trigger.is_some() {
            0.9
        } else {
            0.05
        },
        p_bc: 0.0,
        p_barge: 0.0,
        rms_db: -22.0,
        snr_db: 18.0,
        is_speech: true,
        latency_ms: 1.0,
        stage_timings: Default::default(),
        gate_ms: 0.2,
        ttfa_mixed_ms: None,
        ttfa_first_audio_ms: None,
        audio_temperature: 0.4,
        clause_index: 0,
        turn_audio_ms: 160,
        echo_corr: 0.0,
        echo_resid_rms_db: -50.0,
        echo_suppressed: false,
        skipped_user_transcripts: Vec::new(),
        kv_compacted: false,
        kv_compaction: None,
        tool_trigger: None,
        pre_speak_trigger,
        cancelled_external_speak: None,
        response_source: None,
        completed_clauses: Vec::new(),
        is_clause_audio_chunk: false,
        barge_in_flushed_samples: 0,
        barge_in_interrupted_source: None,
        barge_in_spoken_prefix: None,
        interface_mismatch: None,
        playback_gain: None,
        acoustic_trace: AcousticTrace::default(),
    }
}

#[test]
fn turn_state_core_sidecar_degraded_event_fails_open_in_0ms_on_armed_and_next_turn() {
    let cfg = TurnCoreConfig {
        tools_enabled: true,
        tool_router_enabled: true,
        tool_routing_mode: ToolRoutingMode::UnifiedPreSpeak,
        sidecar_asr_enabled: true,
        sidecar_asr_timeout_ms: 5_000,
        ..TurnCoreConfig::default()
    };

    let mut core = TurnStateCore::new(cfg);
    let _ = core.reduce(TurnEvent::Transport {
        now_ms: 0,
        ingress: TransportIngress::Connected { ws_epoch: 1 },
    });

    // Turn 1: StepChunk completes with PRE_SPEAK_ROUTE_ONSET -> arms 5,000 ms sidecar deadline.
    let d_in = core.reduce(TurnEvent::Transport {
        now_ms: 100,
        ingress: TransportIngress::UplinkAudioChunk {
            seq: 1,
            dropped_before: 0,
            pcm_16k: vec![0.1_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
            media_ref_16k: None,
            capture_ts_ms: 100,
            inbound_queue_empty: true,
        },
    });
    let step_cap = d_in
        .effects
        .into_iter()
        .find_map(|eff| match eff {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
            _ => None,
        })
        .expect("StepChunk cap");

    let onset_1 = make_listening_chunk(
        1,
        1,
        Some(PreSpeakRouteTrigger {
            turn_epoch: 0,
            turn_id: 1,
            chunk_index: 1,
            p_spk: 0.9,
            p_bc: 0.0,
            onset_h_t: vec![0.25_f32; 4],
        }),
    );
    let d_onset = core.reduce(TurnEvent::SessionDone {
        now_ms: 110,
        outcome: SessionOutcome::ChunkStepped {
            receipt: step_cap.consume_into_receipt(),
            output: onset_1,
        },
    });
    assert_eq!(
        d_onset.next_deadline_ms,
        Some(5_110),
        "Turn 1 must arm the 5,000 ms sidecar deadline before degradation"
    );
    assert!(
        !d_onset
            .effects
            .iter()
            .any(|e| matches!(e, TurnEffect::Session(SessionAction::RunPostTurnAsr { .. }))),
        "2B ASR must not run before sidecar degrades"
    );

    // Sidecar degrades at the exact same logical timestamp (0 ms wait!) -> immediate RunPostTurnAsr.
    let d_deg = core.reduce(TurnEvent::SidecarAsrDegraded { now_ms: 110 });
    let asr_cap_1 = d_deg
        .effects
        .into_iter()
        .find_map(|eff| match eff {
            TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }) => Some(cap),
            _ => None,
        })
        .expect("SidecarAsrDegraded must immediately trigger RunPostTurnAsr with 0 ms wait");
    assert_ne!(
        d_deg.next_deadline_ms,
        Some(5_110),
        "5,000 ms sidecar deadline must be cleared on degradation"
    );

    // Complete Turn 1 PostTurnAsr cleanly (empty transcript resumes listening for Turn 2).
    let _ = core.reduce(TurnEvent::SessionDone {
        now_ms: 120,
        outcome: SessionOutcome::PostTurnAsrDone {
            receipt: asr_cap_1.consume_into_receipt(),
            transcript: Some(LiveUserTranscript {
                turn_id: 1,
                text: String::new(),
                asr_ms: 10.0,
                eou_ms: None,
                interrupted: false,
                skipped: false,
                prepare_audio_ms: 0.0,
                prefill_ms: 0.0,
                decode_ms: 10.0,
                decode_steps: 0,
                audio_ms: 160,
                kv_compacted: false,
                kv_compaction: None,
                captured_pcm_16k: None,
            }),
        },
    });

    // Turn 2 in the SAME session: zero PushTranscriberPcm, zero sidecar deadline, immediate 2B ASR!
    let d_in2 = core.reduce(TurnEvent::Transport {
        now_ms: 200,
        ingress: TransportIngress::UplinkAudioChunk {
            seq: 2,
            dropped_before: 0,
            pcm_16k: vec![0.1_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
            media_ref_16k: None,
            capture_ts_ms: 200,
            inbound_queue_empty: true,
        },
    });
    assert!(
        !d_in2
            .effects
            .iter()
            .any(|e| matches!(e, TurnEffect::PushTranscriberPcm { .. })),
        "degraded sidecar must receive zero PushTranscriberPcm on subsequent turns"
    );
    let step_cap_2 = d_in2
        .effects
        .into_iter()
        .find_map(|eff| match eff {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
            _ => None,
        })
        .expect("Turn 2 StepChunk cap");

    let onset_2 = make_listening_chunk(
        2,
        2,
        Some(PreSpeakRouteTrigger {
            turn_epoch: 0,
            turn_id: 2,
            chunk_index: 2,
            p_spk: 0.9,
            p_bc: 0.0,
            onset_h_t: vec![0.25_f32; 4],
        }),
    );
    let d_onset2 = core.reduce(TurnEvent::SessionDone {
        now_ms: 210,
        outcome: SessionOutcome::ChunkStepped {
            receipt: step_cap_2.consume_into_receipt(),
            output: onset_2,
        },
    });
    let asr_cap_2 = d_onset2
        .effects
        .into_iter()
        .find_map(|eff| match eff {
            TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }) => Some(cap),
            _ => None,
        })
        .expect("Turn 2 must immediately fall back to 2B RunPostTurnAsr with 0 ms sidecar wait");
    asr_cap_2.surrender();
    assert_ne!(
        d_onset2.next_deadline_ms,
        Some(5_210),
        "Turn 2 must never arm sidecar_deadline_ms after degradation"
    );
}

struct FailOpenSessionPort {
    chunk_script: Mutex<VecDeque<LiveP1aChunkOutput>>,
    asr_calls: AtomicUsize,
    asr_notify: Notify,
}

impl FailOpenSessionPort {
    fn new(chunks: impl IntoIterator<Item = LiveP1aChunkOutput>) -> Self {
        Self {
            chunk_script: Mutex::new(chunks.into_iter().collect()),
            asr_calls: AtomicUsize::new(0),
            asr_notify: Notify::new(),
        }
    }
}

impl SessionPort for FailOpenSessionPort {
    fn execute(&self, action: SessionAction) -> SessionFuture<Result<SessionOutcome>> {
        match action {
            SessionAction::Reset {
                audio_temperature, ..
            } => Box::pin(async move {
                Ok(SessionOutcome::ResetDone {
                    audio_temperature: audio_temperature.unwrap_or(0.4),
                })
            }),
            SessionAction::SetAudioTemperature { audio_temperature } => Box::pin(async move {
                Ok(SessionOutcome::AudioTemperatureSet {
                    applied: audio_temperature,
                })
            }),
            SessionAction::StepChunk { cap, .. } => {
                let receipt = cap.consume_into_receipt();
                let mut out = self
                    .chunk_script
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| make_listening_chunk(99, 1, None));
                out.turn_epoch = receipt.stamp().turn_epoch.0;
                Box::pin(async move {
                    Ok(SessionOutcome::ChunkStepped {
                        receipt,
                        output: out,
                    })
                })
            }
            SessionAction::RunPostTurnAsr { cap } => {
                let receipt = cap.consume_into_receipt();
                let call_num = self.asr_calls.fetch_add(1, Ordering::AcqRel) + 1;
                self.asr_notify.notify_waiters();
                Box::pin(async move {
                    Ok(SessionOutcome::PostTurnAsrDone {
                        receipt,
                        transcript: Some(LiveUserTranscript {
                            turn_id: call_num as u64,
                            text: String::new(),
                            asr_ms: 5.0,
                            eou_ms: None,
                            interrupted: false,
                            skipped: false,
                            prepare_audio_ms: 0.0,
                            prefill_ms: 0.0,
                            decode_ms: 5.0,
                            decode_steps: 0,
                            audio_ms: 160,
                            kv_compacted: false,
                            kv_compaction: None,
                            captured_pcm_16k: None,
                        }),
                    })
                })
            }
            SessionAction::CommitExternalTranscript { turn_id, .. } => {
                Box::pin(async move { Ok(SessionOutcome::ExternalTranscriptCommitted { turn_id }) })
            }
            SessionAction::FetchConversationContext { purpose, .. } => Box::pin(async move {
                Ok(SessionOutcome::ConversationContextFetched {
                    purpose,
                    snapshot: ConversationContextSnapshot::default(),
                })
            }),
            SessionAction::PollSummaryJob => {
                Box::pin(async move { Ok(SessionOutcome::SummaryJobPolled { job: None }) })
            }
            SessionAction::SpeakDirectFallback { cap, .. } => {
                let receipt = cap.consume_into_receipt();
                Box::pin(async move {
                    Ok(SessionOutcome::DirectSpeakOnset {
                        receipt,
                        output: None,
                    })
                })
            }
            _ => panic!("unexpected SessionAction in fail-open test"),
        }
    }

    fn runtime_stats(&self) -> LiveSessionRuntimeStats {
        LiveSessionRuntimeStats::default()
    }
}

#[tokio::test]
async fn active_session_subprocess_crash_fails_open_immediately_without_250ms_wait() {
    let cfg = R2t2SidecarConfig::new("unused/mock").with_backend(R2t2SidecarBackend::Cpu);
    let sidecar = Arc::new(
        SubprocessR2t2AsrAdapter::spawn_with_command(
            lfm3_duplex_bin(),
            &[
                "asr-sidecar-worker",
                "--mock-sidecar",
                "--mock-crash-after-pushes",
                "2",
            ],
            cfg,
        )
        .expect("spawn crash-after-2-pushes mock sidecar"),
    );
    let child_pid = sidecar.child_pid();

    let session_port = Arc::new(FailOpenSessionPort::new([
        // Chunk 1: normal listening (push #1 succeeds, sidecar alive).
        make_listening_chunk(1, 1, None),
        // Chunk 2: PRE_SPEAK_ROUTE_ONSET while push #2 crashes the sidecar child!
        make_listening_chunk(
            2,
            1,
            Some(PreSpeakRouteTrigger {
                turn_epoch: 0,
                turn_id: 1,
                chunk_index: 2,
                p_spk: 0.9,
                p_bc: 0.0,
                onset_h_t: vec![0.1_f32; 4],
            }),
        ),
        // Chunk 3: Turn 2 in the SAME active session -> must bypass 5,000 ms timeout immediately.
        make_listening_chunk(
            3,
            2,
            Some(PreSpeakRouteTrigger {
                turn_epoch: 0,
                turn_id: 2,
                chunk_index: 3,
                p_spk: 0.9,
                p_bc: 0.0,
                onset_h_t: vec![0.1_f32; 4],
            }),
        ),
    ]));

    // Set an unmistakable 5,000 ms deadline so waiting on timeout would definitely fail our
    // 500 ms wall-clock budget.
    let host_services = P1aHostServices {
        transcriber: Arc::clone(&sidecar) as Arc<dyn TurnTranscriberPort>,
        sidecar_asr_enabled: true,
        sidecar_asr_timeout_ms: 5_000,
        ..P1aHostServices::default()
    };

    let meta = P1aServerMetadata {
        model_name: "fake_v19".into(),
        gates_name: "fake_gates".into(),
        loop_depth: 1,
        barge_enc_dim: 2048,
        tau_speak: 0.48,
        tau_bc: 0.52,
        tau_barge: 0.60,
        run_spec: P1aRunSpec {
            speak_mode: SpeakMode::ClauseAudio,
            ..P1aRunSpec::default()
        },
        live_mic_conditioner_enabled: false,
        tools_enabled: true,
        tool_count: 1,
    };

    let (host, host_task) = DuplexSessionHost::spawn(
        meta,
        Arc::clone(&session_port) as Arc<dyn SessionPort>,
        Arc::new(ExecutionRuntime::default()),
        host_services,
        None,
    )
    .expect("spawn DuplexSessionHost");

    let (transport, peer) = InMemoryChannelTransportAdapter::with_defaults();
    let _attached = host
        .attach_session(
            Box::new(transport),
            SessionAttachMeta::in_memory("fail-open-test"),
        )
        .await
        .expect("attach session");

    // Chunk 1: sidecar healthy.
    peer.push_audio_chunk_with_media_ref(vec![0.15_f32; AUDIO_IN_SAMPLES_PER_CHUNK], None, 160);
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(sidecar.is_healthy());
    assert_eq!(session_port.asr_calls.load(Ordering::Acquire), 0);

    // Chunk 2 (Turn 1 crash): push #2 crashes child; active session must fail open to 2B ASR
    // immediately (< 500 ms, NOT 5,000 ms and NOT 250 ms!).
    let t1 = Instant::now();
    let wait_asr1 = session_port.asr_notify.notified();
    peer.push_audio_chunk_with_media_ref(vec![0.15_f32; AUDIO_IN_SAMPLES_PER_CHUNK], None, 320);
    if session_port.asr_calls.load(Ordering::Acquire) < 1 {
        tokio::time::timeout(Duration::from_millis(500), wait_asr1)
            .await
            .expect(
                "Turn 1 must fail open to 2B RunPostTurnAsr without waiting for sidecar timeout",
            );
    }
    let turn1_failover_ms = t1.elapsed();
    assert_eq!(session_port.asr_calls.load(Ordering::Acquire), 1);
    assert!(
        turn1_failover_ms < Duration::from_millis(500),
        "Turn 1 active-session failover took {turn1_failover_ms:?} (expected immediate fail-open)"
    );
    assert!(!sidecar.is_healthy());

    // Turn 2 in the SAME active session (zero reconnect!): must immediately invoke 2B ASR!
    let t2 = Instant::now();
    let wait_asr2 = session_port.asr_notify.notified();
    peer.push_audio_chunk_with_media_ref(vec![0.15_f32; AUDIO_IN_SAMPLES_PER_CHUNK], None, 480);
    if session_port.asr_calls.load(Ordering::Acquire) < 2 {
        tokio::time::timeout(Duration::from_millis(500), wait_asr2)
            .await
            .expect("Turn 2 in same session must immediately invoke 2B RunPostTurnAsr");
    }
    let turn2_failover_ms = t2.elapsed();
    assert_eq!(session_port.asr_calls.load(Ordering::Acquire), 2);
    assert!(
        turn2_failover_ms < Duration::from_millis(500),
        "Turn 2 same-session fallback took {turn2_failover_ms:?} (expected immediate 0 ms fallback)"
    );

    // Verify crashed child was reaped immediately while host is still running (zero zombies).
    #[cfg(unix)]
    {
        let deadline = Instant::now() + Duration::from_secs(2);
        while pid_exists(child_pid) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !pid_exists(child_pid),
            "crashed sidecar pid {child_pid} must already be reaped before host shutdown"
        );
    }

    drop(peer);
    host.shutdown().await.expect("shutdown host");
    host_task.await.expect("join host task");
}
